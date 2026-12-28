// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A request that goes on from the first part of a kept state copies that part alone. Where conversations share what they hold, a new
/// chat's first tokens are those of some long one's, and its slot had been as large as that one's whole state for them.
/// </summary>
public sealed class CloneOfAPartTests : IDisposable
{
    private const int Told = 1100, Common = 40;

    private readonly string _dir = Directory.CreateTempSubdirectory("ts-clone-part-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public CloneOfAPartTests() => KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);

    public void Dispose()
    {
        StandardDecoderModel.RingGeometryForTests.Value = null;
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private StandardDecoderModel Open(string executor, string family, int tp = 1, int stages = 1)
    {
        string path = Path.Combine(_dir, family + ".gguf");
        BackendType backend = executor == "managed" ? BackendType.Cpu : TestGates.PinnedGgmlBackend;
        ITensorParallelGroup group = tp > 1 ? new SimulatedDeviceGroup(tp * stages) : null;
        return family switch
        {
            "mistral3" => new Mistral3Model(File.Exists(path) ? path
                : new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 4 }.Write(path), backend, tp, group, stages),
            "gemma4" => new Gemma4RuntimeModel(File.Exists(path) ? path
                : new Gemma4DenseSyntheticModelBuilder { Window = 8 }.Write(path), backend, tp, group, stages),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }

    private static int[] Text(int count, int salt = 0) => Enumerable.Range(0, count).Select(i => 5 + (i * 37 + i / 5 + salt * 11) % 230).ToArray();

    private static float[] Run(StandardDecoderModel model, string id, int[] tokens, int start)
    {
        var logits = new float[1][];
        if (start == 0) Assert.Equal(0, model.EnsureSequenceSlot(id, tokens.Length));
        Assert.True(model.TryForwardUnified(new[] { id }, new[] { tokens }, new[] { start }, logits));
        return (float[])logits[0].Clone();
    }

    /// <summary>What a state answers from its first rows on: a question of 30 tokens and then ten more, one at a time.</summary>
    private static float[] GoesOn(StandardDecoderModel model, string id, int start)
    {
        Assert.True(model.TryRewindSequenceState(id, start));   // (as the executor does before the request's first step)
        float[] all = Run(model, id, Text(30, salt: 3), start);
        for (int i = 0; i < 10; i++) all = all.Concat(Run(model, id, new[] { 9 + 7 * i }, start + 30 + i)).ToArray();
        return all;
    }

    /// <summary>40 of 1,100 tokens in common: the copy is a slot of the request's size, not of the state's, answers bit for bit as a whole copy
    /// that was cut back, and the state it was taken from stays as it is. (Rings: of 1,216 cells, where every position is still in a cell of
    /// its own, and which the copy's 512 cells hold a part of.)</summary>
    [Theory]
    [InlineData("managed", "mistral3", 1, 1)]
    [InlineData("managed", "mistral3", 2, 1)]
    [InlineData("managed", "mistral3", 1, 2)]
    [InlineData("managed", "gemma4", 1, 1)]
    [InlineData("ggml", "mistral3", 1, 1)]
    [InlineData("ggml", "gemma4", 1, 1)]
    [InlineData("ggml, by a graph", "mistral3", 1, 1)]
    [InlineData("ggml, by a graph", "gemma4", 1, 1)]
    public void ACopyHoldsTheRowsItsRequestGoesOnFrom(string executor, string family, int tp, int stages)
    {
        StandardDecoderModel.RingGeometryForTests.Value = (1200, 16);
        using StandardDecoderModel model = Open(executor, family, tp, stages);
        model.ForceDeviceSlotCopies = executor == "ggml, by a graph";
        var cache = (IPrefixCacheModel)model;
        Run(model, "told", Text(Told), 0);
        Assert.True(model.RetainSequenceCacheAs("told", "kept"));
        Assert.True(model.TryCloneRetainedCache("kept", "whole", int.MaxValue, 0));
        Assert.Equal(1280, model.SlotCapacityForTests("whole"));

        int cells = cache.ResolveCloneReservationTokens("kept", Common, 100);
        Assert.InRange(cells, 100, 1024);
        Assert.True(cache.ResolveCloneReservationTokens("kept", Told, 100) > Told);
        long all = cache.EstimateCloneBytes("kept", Told, 0).TotalBytes, part = cache.EstimateCloneBytes("kept", Common, 0).TotalBytes;
        Assert.True(cache.TryMaterialize(new MaterializeRequest(MaterializeOp.Clone, "kept", "part", Told, Common, 0)));
        Assert.Equal(512, model.SlotCapacityForTests("part"));
        foreach ((string id, long estimate) in new[] { ("whole", all), ("part", part) })
            Assert.Equal(estimate, model.SlotCacheTensorsForTests(id).Sum(t => t.Storage.ByteLength));
        if (model.ForceDeviceSlotCopies) Assert.Equal(2, model.DeviceSlotCopies);
        Assert.Equal(GoesOn(model, "whole", Common), GoesOn(model, "part", Common));

        // (Nothing went on from the kept state itself.)
        Assert.Equal(all, cache.EstimateCloneBytes("kept", Told, 0).TotalBytes);
        Assert.True(model.TryCloneRetainedCache("kept", "again", int.MaxValue, 0));
        Assert.True(cache.TryMaterialize(new MaterializeRequest(MaterializeOp.Donate, "kept", "next", Told, Told)));
        Assert.Equal(GoesOn(model, "next", Told), GoesOn(model, "again", Told));
    }

    /// <summary>A checkpoint over the rows of a slot that goes on (the CUDA executor's slot policies) is copied likewise.</summary>
    [Fact]
    public void ACopyOfASharedRowCheckpointHoldsTheRowsItsRequestGoesOnFrom()
    {
        using StandardDecoderModel model = Open("managed", "mistral3");
        model.SlotBoundPoliciesForTests = true;
        var cache = (IPrefixCacheModel)model;
        Run(model, "told", Text(Told), 0);
        Assert.True(cache.CheckpointsShareRows);
        Assert.True(cache.TryCaptureCheckpoint("told", "kept", mayShareRows: true, out _));
        Run(model, "told", new[] { 7 }, Told);
        foreach (var (id, target) in new[] { ("whole", Told), ("part", Common) })
            Assert.True(cache.TryMaterialize(new MaterializeRequest(MaterializeOp.Clone, "kept", id, Told, target)));
        Assert.True(model.SlotCapacityForTests("whole") >= Told);
        Assert.True(model.SlotCapacityForTests("part") < Told);
        Assert.Equal(GoesOn(model, "whole", Common), GoesOn(model, "part", Common));
    }
}
