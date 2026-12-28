// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests;

/// <summary>The shared-prefix checkpoint contract of a model that serves requests from slots: a
/// checkpoint taken after a prompt, cloned into a new request (or written to a file and read back
/// by another instance), continues exactly as a fresh run of the same tokens.</summary>
internal static class CheckpointChecks
{
    /// <param name="deviceCopies">The model runs on a GGML backend: the checks run once as loaded, once with every
    /// slot copy made by the device copy program, which must then have been used, and once with slots that served a
    /// request waiting in the pool (the checkpoint is copied into one on the device, its buffers already bound). On ggml_metal, whose
    /// device copies slots without a program, also through the host, and with the device copying the small tensors too.</param>
    /// <param name="prefix">The checkpoint's tokens (default: 23 of them).</param>
    public static void AssertCheckpointsContinueExactly(Func<ModelBase> create, double tolerance, string label, bool deviceCopies = false,
        int[] prefix = null)
    {
        bool ownPrefix = prefix != null;
        prefix ??= Enumerable.Range(0, 23).Select(i => 40 + (i * 7) % 60).ToArray();
        int[] tail = { 71, 72, 73 };

        var expected = new List<float[]>();
        using (ModelBase reference = create())
        {
            reference.ForwardRefill(prefix);
            foreach (int t in tail) expected.Add((float[])reference.Forward(new[] { t }).Clone());
        }

        string[] modes = !deviceCopies ? new[] { "" }
            : TestGates.PinnedGgmlBackend == BackendType.GgmlMetal ? new[] { "", "device copies", "pooled slots", "through the host", "whole on the device" }
            : new[] { "", "device copies", "pooled slots" };
        foreach (string mode in modes)
        {
            string run = mode.Length > 0 ? $"{label} {mode}" : label;
            byte[] file;
            using (ModelBase model = create())
            {
                var slots = Assert.IsAssignableFrom<IBatchedPagedModel>(model);
                Assert.True(slots.SupportsPrefixCheckpoints, $"{run}: no checkpoints");
                var runtime = model as StandardDecoderModel;
                if (mode == "device copies") runtime!.ForceDeviceSlotCopies = true;
                if (mode == "through the host") runtime!.DirectSlotCopiesDisabledForTests = true;
                if (mode is "pooled slots" or "whole on the device" && runtime != null) runtime.HostCopiedTensorBytes = 0;
                int copiesBefore = runtime?.DeviceSlotCopies ?? 0;
                if (mode == "pooled slots")
                {
                    // Two slots run a request each and wait in the pool: "a" takes one, the checkpoint the other (a caller's
                    // longer checkpoint: each made to hold it).
                    foreach (string id in new[] { "w1", "w2" })
                    {
                        if (ownPrefix && model is IUnifiedBatchModel unified) unified.EnsureSequenceSlot(id, prefix.Length + tail.Length + 1);
                        slots.BindSequenceCache(id);
                        model.ForwardRefill(new[] { 11, 12, 13 });
                    }
                    slots.RestorePrimaryCache();
                    slots.OnSequenceReleased("w1");
                    slots.OnSequenceReleased("w2");
                }
                slots.BindSequenceCache("a");
                model.ForwardRefill(prefix);
                Assert.True(slots.TryCheckpointActiveCache("shared"), $"{run}: checkpoint refused");
                model.Forward(new[] { 99 });   // the source request moves on; the checkpoint must not

                Assert.True(slots.TryCloneRetainedCache("shared", "b"));
                Assert.False(slots.BindSequenceCache("b"), "the clone is the request's slot, not a fresh one");
                Compare(model, tail, expected, tolerance, $"{run} clone");
                // Where graphs left the rows on the device, the checkpoint and the clone never went through the host.
                if (runtime != null && runtime.GraphRuns > 0 && runtime.SlotCopiesStayOnDevice)
                    Assert.True(runtime.DeviceSlotCopies >= 2, $"{run}: {runtime.DeviceSlotCopies} slot copies on the device");
                if (mode == "pooled slots" && runtime != null && runtime.GraphRuns > 0)
                    Assert.True(runtime.DeviceSlotCopies > copiesBefore, $"{run}: the checkpoint into a bound pooled slot went through the host");
                if (runtime is { CopiesSlotsDirectly: true })
                    Assert.True(runtime.DirectSlotCopies >= 2, $"{run}: {runtime.DirectSlotCopies} slot copies without the host");

                // A clone whose request reserves more than it holds grows before its first step: the rows go along.
                if (model is IUnifiedBatchModel reserving)
                {
                    Assert.True(slots.TryCloneRetainedCache("shared", "g"));
                    int direct = runtime?.DirectSlotCopies ?? 0, cells = runtime?.SlotCapacityForTests("g") ?? 0;
                    Assert.Equal(prefix.Length, reserving.EnsureSequenceSlot("g", prefix.Length + 1500));
                    if (runtime is { CopiesSlotsDirectly: true } && runtime.SlotCapacityForTests("g") > cells)
                        Assert.True(runtime.DirectSlotCopies > direct, $"{run}: the clone grew through the host");
                    slots.BindSequenceCache("g");
                    Compare(model, tail, expected, tolerance, $"{run} grown clone");
                }

                using var stream = new MemoryStream();
                Assert.True(slots.TryExportRetainedCache("shared", stream));
                file = stream.ToArray();
                // Writing the file synced the checkpoint to the host and left its device copies as they were: a clone
                // still copies on the device (a server exports every shared-prefix checkpoint it keeps).
                if (runtime != null && runtime.GraphRuns > 0 && runtime.SlotCopiesStayOnDevice && runtime.KeepsDeviceCopies)
                {
                    int beforeClone = runtime.DeviceSlotCopies;
                    Assert.True(slots.TryCloneRetainedCache("shared", "d"));
                    Assert.True(runtime.DeviceSlotCopies > beforeClone, $"{run}: a clone of an exported checkpoint went through the host");
                    slots.BindSequenceCache("d");
                    Compare(model, tail, expected, tolerance, $"{run} clone after export");
                }

                // Written a cache at a time, as an idle engine does, the file is the same; a checkpoint released between two
                // pieces ends it.
                if (runtime != null)
                {
                    var cache = (IPrefixCacheModel)runtime;
                    using var pieced = new MemoryStream();
                    int pieces = 0;
                    using (IEnumerator<bool> export = cache.ExportInPieces("shared", pieced))
                        while (export.MoveNext())
                        {
                            Assert.True(export.Current, $"{run}: piece {pieces}");
                            pieces++;
                        }
                    Assert.True(pieces > 1, $"{run}: {pieces} pieces");
                    Assert.True(file.AsSpan().SequenceEqual(pieced.ToArray()), $"{run}: the pieces are not the file");
                    using IEnumerator<bool> cut = cache.ExportInPieces("shared", new MemoryStream());
                    Assert.True(cut.MoveNext() && cut.Current);
                    slots.DiscardRetainedCache("shared");
                    Assert.True(cut.MoveNext() && !cut.Current, $"{run}: exported on after its release");
                    Assert.False(cut.MoveNext());
                }
            }

            using ModelBase other = create();
            var otherSlots = (IBatchedPagedModel)other;
            Assert.True(otherSlots.TryImportRetainedCache("restored", new MemoryStream(file)), $"{run}: import refused");
            Assert.True(otherSlots.TryCloneRetainedCache("restored", "c"));
            otherSlots.BindSequenceCache("c");
            Compare(other, tail, expected, tolerance, $"{run} file");
        }
    }

    private static void Compare(ModelBase model, int[] tail, List<float[]> expected, double tolerance, string label)
    {
        for (int i = 0; i < tail.Length; i++)
        {
            float[] actual = model.Forward(new[] { tail[i] });
            double num = 0, den = 0;
            for (int v = 0; v < actual.Length; v++)
            {
                double d = actual[v] - expected[i][v];
                num += d * d;
                den += (double)expected[i][v] * expected[i][v];
            }
            double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
            Assert.True(rel <= tolerance, $"{label} row {i}: relL2 {rel:E2}");
        }
    }
}
