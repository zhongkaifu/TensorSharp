// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Runtime.InteropServices;

using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A batched verify's sequences' gated delta-net scans in one launch a layer (GraphFusion.DeltaNetScans, the direct CUDA
/// executor's multi-sequence scan), their delta-rule preps with their conv histories' copies and their gated norms with the
/// rows' concatenation (GraphFusion.DeltaNetPreps, GraphFusion.GatedRmsNorms) and their F16 cache writes and attention windows
/// in one launch a layer each (GraphFusion.SequenceAttentions, the multi-sequence write and window kernels): the same math as each sequence's own launches, so every row's logits, and every row after
/// the commits (which re-step each sequence's kept rows on its state), are the bits of the step that launches them a sequence
/// at a time, and those of each sequence run alone.
/// </summary>
public sealed class BatchedVerifyScanRegionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-scan-region-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public BatchedVerifyScanRegionTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static readonly int[] Prompts = { 21, 30, 14, 9 };
    private static readonly int[][] Kept = { new[] { 3, 8, 1, 5 }, new[] { 6, 2, 8, 4 } };
    private const int Window = 8;

    private static int ArgMax(ReadOnlySpan<float> row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
            if (row[i] > row[best]) best = i;
        return best;
    }

    private static int[] Prompt(int r, int length) => Enumerable.Range(0, length).Select(i => 3 + (i * 37 + r * 11 + i / 7) % 250).ToArray();

    /// <summary>
    /// Requests <paramref name="lanes"/> on one model: each prompt alone, then two verify windows of all of them in one step
    /// each (window tokens fixed by the request and the step, the kept counts of <see cref="Kept"/>), then two decode rows of
    /// each alone. Every row's logits, per request in order.
    /// </summary>
    private static List<float[]>[] Run(StandardDecoderModel model, int[] lanes)
    {
        var unified = (IUnifiedBatchModel)model;
        var batched = (IBatchedSpeculativeTarget)model;
        int vocab = model.Config.VocabSize;
        var rows = lanes.Select(_ => new List<float[]>()).ToArray();
        var ids = lanes.Select(r => $"r{r}").ToArray();
        var length = new int[lanes.Length];
        var next = new int[lanes.Length];
        var logits = new float[1][];
        for (int j = 0; j < lanes.Length; j++)
        {
            int r = lanes[j];
            Assert.Equal(0, unified.EnsureSequenceSlot(ids[j], 256));
            Assert.True(unified.TryForwardUnified(new[] { ids[j] }, new[] { Prompt(r, Prompts[r]) }, new[] { 0 }, logits));
            rows[j].Add((float[])logits[0].Clone());
            length[j] = Prompts[r];
            next[j] = ArgMax(logits[0]);
        }
        for (int step = 0; step < Kept.Length; step++)
        {
            var tokens = new int[lanes.Length * Window];
            for (int j = 0; j < lanes.Length; j++)
                for (int i = 0; i < Window; i++)
                    tokens[j * Window + i] = i == 0 ? next[j] : 3 + (next[j] * 13 + i * 29 + lanes[j] * 7 + step) % 250;
            var windowRows = new float[lanes.Length * Window * vocab];
            Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), Window, tokens, windowRows, null));
            var kept = lanes.Select(r => Kept[step][r]).ToArray();
            batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept);
            for (int j = 0; j < lanes.Length; j++)
            {
                for (int i = 0; i < Window; i++) rows[j].Add(windowRows.AsSpan((j * Window + i) * vocab, vocab).ToArray());
                next[j] = ArgMax(windowRows.AsSpan((j * Window + kept[j] - 1) * vocab, vocab));
                length[j] += kept[j];
            }
        }
        for (int t = 0; t < 2; t++)
            for (int j = 0; j < lanes.Length; j++)
            {
                Assert.True(unified.TryForwardUnified(new[] { ids[j] }, new[] { new[] { next[j] } }, new[] { length[j] }, logits));
                rows[j].Add((float[])logits[0].Clone());
                next[j] = ArgMax(logits[0]);
                length[j]++;
            }
        foreach (string id in ids) model.OnSequenceReleased(id);
        return rows;
    }

    private int Apart(List<float[]> a, List<float[]> b)
    {
        Assert.Equal(a.Count, b.Count);
        int apart = 0;
        for (int i = 0; i < a.Count; i++)
            if (!a[i].AsSpan().SequenceEqual(b[i])) apart++;
        return apart;
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaStridedQsaVerifyPreservesRejectedAndKeptRows() => CheckStridedQsaVerify(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalStridedQsaVerifyPreservesRejectedAndKeptRows() => CheckStridedQsaVerify(BackendType.GgmlMetal);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void PackedQ8HyperConnectionVerifyPreservesMixedKeptRows(int window)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        using var env = new EnvScope();
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-packed-hc-verify.gguf"),
            indexerTopK: 8, indexerHeads: 4, packedHcInputs: true);
        const string packedProduct = "blk.0.hc_attn_down_inject.weight";
        string[] ids = ["first", "second"];
        List<float[]> Measure(bool packed)
        {
            env.Set("TS_Q4E_CUDA_PACKED_HC_VERIFY", packed ? "1" : "0");
            // The decode packing (on by default) stays off: the arms differ by the verify packing alone.
            env.Set("TS_Q4E_CUDA_PACKED_HC_DECODE", "0");
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda)
            {
                CaptureLayersForTests = [],
                ProductTapPrefixesForTests = [packedProduct],
            };
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            var output = new float[1][];
            var rows = new List<float[]>();
            int[] lengths = [21, 30];
            for (int lane = 0; lane < ids.Length; lane++)
            {
                Assert.Equal(0, unified.EnsureSequenceSlot(ids[lane], 256));
                Assert.True(unified.TryForwardUnified([ids[lane]], [Prompt(lane, lengths[lane])], [0], output));
                Assert.DoesNotContain(packedProduct, model.ProductCapturesForTests.Keys);
                rows.Add((float[])output[0].Clone());
            }
            var solo = new float[window * model.Config.VocabSize];
            Assert.True(batched.TryBatchedSpecVerifyLogits([ids[0]], [lengths[0]], window, Prompt(0, window), solo, null));
            Assert.DoesNotContain(packedProduct, model.ProductCapturesForTests.Keys);
            batched.CommitBatchedSpecVerify([ids[0]], [lengths[0]], [1]);
            lengths[0]++;
            rows.Add(solo);
            for (int replay = 0; replay < 2; replay++)
            {
                int[] first = [8 + replay, 13, 18, 23];
                int[] second = [25 + replay, 42, 55, 61];
                int[] tokens = first.Take(window).Concat(second.Take(window)).ToArray();
                var verify = new float[tokens.Length * model.Config.VocabSize];
                Assert.True(batched.TryBatchedSpecVerifyLogits(ids, lengths, window, tokens, verify, null));
                Assert.Equal(packed, model.ProductCapturesForTests.ContainsKey(packedProduct));
                rows.Add(verify);
                int[] kept = replay == 0 ? [1, window] : [window, 1];
                batched.CommitBatchedSpecVerify(ids, lengths, kept);
                for (int lane = 0; lane < ids.Length; lane++) lengths[lane] += kept[lane];
            }
            for (int lane = 0; lane < ids.Length; lane++)
            {
                Assert.True(unified.TryForwardUnified([ids[lane]], [[46 + lane]], [lengths[lane]], output));
                rows.Add((float[])output[0].Clone());
            }
            return rows;
        }
        Assert.Equal(0, Apart(Measure(packed: false), Measure(packed: true)));
    }

    /// <summary>Qwen3.5's verify commits take the resident copy too (Qwen35RuntimeModel.UsesResidentStateCommit): the bytes of
    /// the per-slot commit graphs, a lone request's windows (the speculating server's) and four requests' together.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(4)]
    public void Qwen35ResidentSnapshotCommitMatchesThePerSlotGraphs(int requests)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, Width = 1024 }
            .Write(Path.Combine(_dir, "q35-resident-commit.gguf"));
        int[] lanes = Enumerable.Range(0, requests).ToArray();
        List<float[]>[] perSlot;
        using (var model = new Qwen35RuntimeModel(path, BackendType.GgmlCuda) { ResidentStateCommitDisabledForTests = true })
        {
            perSlot = Run(model, lanes);
            Assert.Equal(0, model.ResidentStateCommitBatches);
        }
        using (var model = new Qwen35RuntimeModel(path, BackendType.GgmlCuda))
        {
            var batched = Run(model, lanes);
            Assert.Equal(Kept.Length, model.ResidentStateCommitBatches);
            for (int i = 0; i < lanes.Length; i++) Assert.Equal(0, Apart(perSlot[i], batched[i]));
        }
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void ResidentSnapshotCommitMatchesThePerSlotGraphs()
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-resident-commit.gguf"),
            indexerTopK: 8, indexerHeads: 4);
        int[] lanes = [0, 1, 2, 3];
        List<float[]>[] perSlot;
        using (var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda) { ResidentStateCommitDisabledForTests = true })
        {
            perSlot = Run(model, lanes);
            Assert.Equal(0, model.ResidentStateCommitBatches);
        }
        using (var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda))
        {
            var batched = Run(model, lanes);
            Assert.Equal(Kept.Length, model.ResidentStateCommitBatches);
            for (int i = 0; i < lanes.Length; i++) Assert.Equal(0, Apart(perSlot[i], batched[i]));
        }
    }

    [Theory]
    [InlineData(1, 65535, 2051, false)]
    [InlineData(1, 65536, 2051, true)]
    [InlineData(1, 65536, 66000, false)]
    [InlineData(2, 65536, 2051, false)]
    public void AutomaticVerifyPlansRequireASingleLongSparseWindow(int sequences, int position, int qsaBudget, bool expected)
        => Assert.Equal(expected, Qwen4ExpRuntimeModel.UsesLongVerifyPlans(sequences, position, qsaBudget));

    [Fact]
    public void ALoneDFlash2RequestsVerifyWindows_AreFiveWidths_EachWideEnough()
    {
        int[] widths = Enumerable.Range(2, 15).Select(Qwen4ExpRuntimeModel.VerifyWindowClass).ToArray();
        Assert.Equal(new[] { 2, 3, 5, 8, 16 }, widths.Distinct().ToArray());
        for (int rows = 1; rows <= 20; rows++)
            Assert.True(Qwen4ExpRuntimeModel.VerifyWindowClass(rows) >= rows);
        Assert.Equal(1, Qwen4ExpRuntimeModel.VerifyWindowClass(1));
        Assert.Equal(20, Qwen4ExpRuntimeModel.VerifyWindowClass(20));
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    public void CudaReplayOfAcceptedPrefixMatchesRecurrentSnapshots(int sequences)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-verify-replay.gguf"),
            indexerTopK: 8, indexerHeads: 4);
        (int Width, int Keep)[] windows = [(3, 1), (5, 5), (9, 4), (16, 1), (16, 12), (16, 16), (3, 2)];

        (List<float[]> Logits, long StateBytes) Run(bool replay)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda) { ReplayVerifyPrefixForTests = replay };
            var unified = (IUnifiedBatchModel)model;
            var verifier = (IBatchedSpeculativeTarget)model;
            string[] ids = Enumerable.Range(0, sequences).Select(lane => $"r{lane}").ToArray();
            int[] positions = Enumerable.Range(0, sequences).Select(lane => Prompts[lane]).ToArray();
            var last = new float[sequences][];
            foreach (string id in ids) Assert.Equal(0, unified.EnsureSequenceSlot(id, 256));
            Assert.True(unified.TryForwardUnified(ids, positions.Select((count, lane) => Prompt(lane, count)).ToArray(), new int[sequences], last));
            int vocab = model.Config.VocabSize;
            var logits = new List<float[]>();
            for (int step = 0; step < windows.Length; step++)
            {
                var (width, keep) = windows[step];
                int[] tokens = Enumerable.Range(0, sequences).SelectMany(lane => Prompt(lane + step, width)).ToArray();
                int[] kept = Enumerable.Range(0, sequences).Select(lane => lane == 0 ? keep : width + 1 - keep).ToArray();
                var rows = new float[sequences * width * vocab];
                Assert.True(verifier.TryBatchedSpecVerifyLogits(ids, positions, width, tokens, rows, null));
                verifier.CommitBatchedSpecVerify(ids, positions, kept);
                for (int lane = 0; lane < sequences; lane++) positions[lane] += kept[lane];
                logits.Add(rows);
            }
            Assert.True(unified.TryForwardUnified(ids, ids.Select((_, lane) => Prompt(lane + 1, 1)).ToArray(), positions, last));
            logits.AddRange(last.Select(row => (float[])row.Clone()));
            Assert.False(model.BindSequenceCache(ids[0]));
            long bytes = model.VerifyStateBytesForTests();
            Assert.All(model.VerifySnapshotBuffersForTests(), buffer => Assert.Equal(replay, buffer.Verify == null));
            model.RestorePrimaryCache();
            foreach (string id in ids) unified.ReleaseSequenceState(id);
            return (logits, bytes);
        }

        var baseline = Run(false);
        var candidate = Run(true);
        Assert.True(candidate.StateBytes < baseline.StateBytes, $"{candidate.StateBytes} vs. {baseline.StateBytes} bytes");
        for (int step = 0; step < baseline.Logits.Count; step++)
            Assert.True(MemoryMarshal.Cast<float, int>(baseline.Logits[step].AsSpan())
                .SequenceEqual(MemoryMarshal.Cast<float, int>(candidate.Logits[step].AsSpan())),
                $"verify/commit changed the bits of logits at step {step}");
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(2, false)]
    public void CudaContiguousVerifyConvPreservesRowsAndContinuation(int sequences, bool greedy)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-verify-contiguous-conv.gguf"),
            indexerTopK: 8, indexerHeads: 4);

        (List<float[]> Logits, List<int[]> Drawn) Run(bool contiguous)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda)
            {
                CudaVerifyContiguousConvForTests = contiguous,
            };
            var unified = (IUnifiedBatchModel)model;
            var verifier = (IBatchedSpeculativeTarget)model;
            string[] ids = Enumerable.Range(0, sequences).Select(s => $"r{s}").ToArray();
            int[] positions = Prompts[..sequences];
            var last = new float[sequences][];
            foreach (string id in ids) Assert.Equal(0, unified.EnsureSequenceSlot(id, 256));
            Assert.True(unified.TryForwardUnified(ids, positions.Select((count, s) => Prompt(s, count)).ToArray(), new int[sequences], last));
            Assert.Equal(0, model.VerifyContiguousConvLayersForTests);
            if (greedy) Assert.True(unified.SupportsUnifiedGreedyIds);

            int vocab = model.Config.VocabSize;
            var logits = new List<float[]>();
            var drawn = new List<int[]>();
            (int Width, int Keep)[] windows = [(3, 2), (5, 5)];
            foreach (var (width, keep) in windows)
            {
                int[] tokens = Enumerable.Range(0, sequences).SelectMany(s => Prompt(s + width, width)).ToArray();
                int[] kept = Enumerable.Range(0, sequences).Select(s => s == 0 ? keep : width + 1 - keep).ToArray();
                for (int s = 0; s < sequences; s++) tokens[s * width] = ArgMax(last[s]);

                int before = model.VerifyContiguousConvLayersForTests;
                int[] targetIds = new int[sequences * width];
                if (greedy)
                    Assert.True(verifier.TryBatchedSpecVerify(ids, positions, width, tokens, targetIds, null));
                else
                {
                    var rows = new float[sequences * width * vocab];
                    Assert.True(verifier.TryBatchedSpecVerifyLogits(ids, positions, width, tokens, rows, null));
                    logits.Add(rows);
                    for (int row = 0; row < targetIds.Length; row++) targetIds[row] = ArgMax(rows.AsSpan(row * vocab, vocab));
                }
                int afterVerify = model.VerifyContiguousConvLayersForTests;
                if (contiguous && sequences == 1) Assert.True(afterVerify > before, $"W{width} used the original convolution layout");
                else Assert.Equal(0, afterVerify);
                drawn.Add(targetIds);

                verifier.CommitBatchedSpecVerify(ids, positions, kept);
                var next = new int[sequences][];
                for (int s = 0; s < sequences; s++)
                {
                    next[s] = [targetIds[s * width + kept[s] - 1]];
                    positions[s] += kept[s];
                }
                Assert.True(unified.TryForwardUnified(ids, next, positions, last));
                Assert.Equal(afterVerify, model.VerifyContiguousConvLayersForTests);
                for (int s = 0; s < sequences; s++) positions[s]++;
                logits.AddRange(last.Select(row => (float[])row.Clone()));
            }
            foreach (string id in ids) unified.ReleaseSequenceState(id);
            return (logits, drawn);
        }

        var baseline = Run(false);
        var candidate = Run(true);
        for (int i = 0; i < baseline.Drawn.Count; i++) Assert.Equal(baseline.Drawn[i], candidate.Drawn[i]);
        for (int i = 0; i < baseline.Logits.Count; i++)
            Assert.True(MemoryMarshal.Cast<float, int>(baseline.Logits[i].AsSpan())
                .SequenceEqual(MemoryMarshal.Cast<float, int>(candidate.Logits[i].AsSpan())),
                $"verify/commit changed the bits of logits at output {i}");
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaReservedVerifyWindowReusesSnapshotsAcrossWidths()
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-reserved-verify.gguf"),
            indexerTopK: 8, indexerHeads: 4);
        (int Width, int Keep)[] windows = [(3, 2), (5, 3), (3, 1), (6, 4)];

        List<float[]> RunWindows(int reserve, int[] capacities, bool reuseAtFive)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda)
            {
                InitialVerifySnapshotCapacityForTests = reserve,
            };
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            string[] ids = ["r0"];
            int position = Prompts[0];
            int vocab = model.Config.VocabSize;
            var logits = new float[1][];
            Assert.Equal(0, unified.EnsureSequenceSlot(ids[0], 256));
            Assert.True(unified.TryForwardUnified(ids, [Prompt(0, position)], [0], logits));

            (int Capacity, Tensor Verify, Tensor ConvHistory, Tensor PleHistory)[] Snapshots()
            {
                Assert.False(model.BindSequenceCache(ids[0])); // Bind the existing slot to inspect its owned buffers.
                try { return model.VerifySnapshotBuffersForTests(); }
                finally { model.RestorePrimaryCache(); }
            }

            var snapshots = Snapshots();
            Assert.NotEmpty(snapshots);
            Assert.All(snapshots, s =>
            {
                Assert.Equal(0, s.Capacity);
                Assert.Null(s.Verify);
                Assert.Null(s.ConvHistory);
                Assert.Null(s.PleHistory);
            });

            var outputs = new List<float[]> { (float[])logits[0].Clone() };
            int next = ArgMax(logits[0]);
            for (int step = 0; step < windows.Length; step++)
            {
                var (width, keep) = windows[step];
                int[] tokens = Prompt(step, width);
                tokens[0] = next;
                var rows = new float[width * vocab];
                Assert.True(batched.TryBatchedSpecVerifyLogits(ids, [position], width, tokens, rows, null));
                batched.CommitBatchedSpecVerify(ids, [position], [keep]);

                var current = Snapshots();
                Assert.Equal(snapshots.Length, current.Length);
                Assert.Single(current, s => s.PleHistory != null);
                Assert.All(current, s =>
                {
                    Assert.Equal(capacities[step], s.Capacity);
                    Assert.NotNull(s.Verify);
                    Assert.NotNull(s.ConvHistory);
                });
                if (step == 1)
                    for (int layer = 0; layer < current.Length; layer++)
                    {
                        Assert.Equal(reuseAtFive, ReferenceEquals(snapshots[layer].Verify, current[layer].Verify));
                        Assert.Equal(reuseAtFive, ReferenceEquals(snapshots[layer].ConvHistory, current[layer].ConvHistory));
                        if (current[layer].PleHistory != null)
                            Assert.Equal(reuseAtFive, ReferenceEquals(snapshots[layer].PleHistory, current[layer].PleHistory));
                    }
                snapshots = current;
                outputs.Add(rows);
                next = ArgMax(rows.AsSpan((keep - 1) * vocab, vocab));
                position += keep;
            }
            Assert.True(unified.TryForwardUnified(ids, [new[] { next }], [position], logits));
            outputs.Add((float[])logits[0].Clone());
            model.OnSequenceReleased(ids[0]);
            return outputs;
        }

        var geometric = RunWindows(0, [4, 8, 8, 8], reuseAtFive: false);
        var reserved = RunWindows(5, [5, 5, 5, 8], reuseAtFive: true);
        Assert.Equal(geometric.Count, reserved.Count);
        for (int i = 0; i < geometric.Count; i++)
            Assert.True(MemoryMarshal.Cast<float, int>(geometric[i].AsSpan())
                .SequenceEqual(MemoryMarshal.Cast<float, int>(reserved[i].AsSpan())),
                $"verify/commit changed the bits of logits at step {i}");
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(4, false, false)]
    [InlineData(5, false, false)]
    [InlineData(6, false, false)]
    [InlineData(5, true, false)]
    [InlineData(16, false, false)]
    [InlineData(5, false, true)]
    public void CudaEffectiveMtpVerifyWindowReservesSnapshotsAcrossWidths(int reservedRows, bool greedyFirst, bool retrySmaller)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-effective-mtp-verify.gguf"),
            indexerTopK: 8, indexerHeads: 4);
        int wideWindow = Math.Min(reservedRows, 9);
        (int Width, int Keep)[] windows = [(2, 1), (2, 1), (wideWindow, wideWindow - 1), (3, 1), (2, 2)];

        List<int[]> RunWindows(bool useReservation)
        {
            using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlCuda)
            {
                MtpVerifySnapshotReservationForTests = true,
            };
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            string[] ids = ["r0"];
            int position = Prompts[0];
            int vocab = model.Config.VocabSize;
            var logits = new float[1][];
            float[]? scratch = null;
            Assert.Equal(0, unified.EnsureSequenceSlot(ids[0], 256));
            Assert.True(unified.TryForwardUnified(ids, [Prompt(0, position)], [0], logits));

            (int Capacity, Tensor Verify, Tensor ConvHistory, Tensor PleHistory)[] Snapshots()
            {
                Assert.False(model.BindSequenceCache(ids[0]));
                try { return model.VerifySnapshotBuffersForTests(); }
                finally { model.RestorePrimaryCache(); }
            }

            var snapshots = Snapshots();
            Assert.NotEmpty(snapshots);
            Assert.All(snapshots, state => Assert.Equal(0, state.Capacity));
            var outputs = new List<int[]> { MemoryMarshal.Cast<float, int>(logits[0].AsSpan()).ToArray() };
            int next = ArgMax(logits[0]);
            int capacity = useReservation ? Math.Min(reservedRows, 8) : 4;
            for (int step = 0; step < windows.Length; step++)
            {
                var (width, keep) = windows[step];
                int[] positions = [position];
                int[] tokens = Prompt(step, width);
                tokens[0] = next;
                // A failed second W2 already has larger buffers from the first W2. The retry can release them.
                bool retry = useReservation && retrySmaller && step == 1;
                if (retry) model.InjectedVerifyAllocationFailures = 1;
                if (greedyFirst && step == 0)
                {
                    var drawn = new int[width];
                    Assert.True(useReservation
                        ? batched.TryBatchedSpecVerify(ids, positions, width, tokens, drawn, null, reservedRows)
                        : batched.TryBatchedSpecVerify(ids, positions, width, tokens, drawn, null));
                    outputs.Add(drawn);
                    next = drawn[keep - 1];
                }
                else
                {
                    int logitCount = width * vocab;
                    float[] rows;
                    Assert.True(useReservation
                        ? batched.TryBatchedSpecVerifyLogits(ids, positions, width, tokens, null, ref scratch, logitCount, out rows, reservedRows)
                        : batched.TryBatchedSpecVerifyLogits(ids, positions, width, tokens, null, ref scratch, logitCount, out rows));
                    Assert.Null(scratch);
                    // Borrowed logits may be overwritten by the next graph run.
                    outputs.Add(MemoryMarshal.Cast<float, int>(rows.AsSpan(0, logitCount)).ToArray());
                    next = ArgMax(rows.AsSpan((keep - 1) * vocab, vocab));
                }

                Assert.Equal(0, model.InjectedVerifyAllocationFailures);
                Assert.Equal(position + width, batched.FusedCacheSeqLen(ids[0]));
                if (step == 0)
                    Assert.Throws<ArgumentOutOfRangeException>(() => batched.CommitBatchedSpecVerify(ids, positions, [width + 1]));
                batched.CommitBatchedSpecVerify(ids, positions, [keep]);
                position += keep;
                Assert.Equal(position, batched.FusedCacheSeqLen(ids[0]));

                var current = Snapshots();
                Assert.Equal(snapshots.Length, current.Length);
                Assert.Single(current, state => state.PleHistory != null);
                bool grew = width > capacity;
                if (retry) capacity = width;
                else if (grew) capacity = width <= 8 ? 8 : 16;
                for (int layer = 0; layer < current.Length; layer++)
                {
                    Assert.Equal(capacity, current[layer].Capacity);
                    Assert.NotNull(current[layer].Verify);
                    Assert.NotNull(current[layer].ConvHistory);
                    if (step == 0) continue;
                    bool reuse = !grew && !retry;
                    Assert.Equal(reuse, ReferenceEquals(snapshots[layer].Verify, current[layer].Verify));
                    Assert.Equal(reuse, ReferenceEquals(snapshots[layer].ConvHistory, current[layer].ConvHistory));
                    if (current[layer].PleHistory != null)
                        Assert.Equal(reuse, ReferenceEquals(snapshots[layer].PleHistory, current[layer].PleHistory));
                }
                snapshots = current;
            }

            Assert.True(unified.TryForwardUnified(ids, [new[] { next }], [position], logits));
            outputs.Add(MemoryMarshal.Cast<float, int>(logits[0].AsSpan()).ToArray());
            model.OnSequenceReleased(ids[0]);
            return outputs;
        }

        var baseline = RunWindows(useReservation: false);
        var reserved = RunWindows(useReservation: true);
        Assert.Equal(baseline.Count, reserved.Count);
        for (int i = 0; i < baseline.Count; i++) Assert.Equal(baseline[i], reserved[i]);
    }

    private void CheckStridedQsaVerify(BackendType backend)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-strided-verify.gguf"),
            indexerTopK: 8, indexerHeads: 4);
        int[] lanes = [0, 1, 3];
        (List<float[]>[] Rows, long Bytes) Measure(bool strided)
        {
            // TensorSharp's step attention on ggml_metal selects inside its kernel, so it has no indices either way.
            using var model = new Qwen4ExpRuntimeModel(path, backend) { StridedVerifyIndexKeysDisabledForTests = !strided, StepAttentionRegionDisabledForTests = true };
            var rows = Run(model, lanes);
            Assert.Equal(Kept.Length, model.BatchedSpecVerifySteps);
            return (rows, model.Census.InputBytes);
        }

        var gathered = Measure(strided: false);
        var strided = Measure(strided: true);
        Assert.True(strided.Bytes < gathered.Bytes, $"expected fewer pooled-key indices, saw {strided.Bytes} vs {gathered.Bytes} bytes");
        for (int i = 0; i < lanes.Length; i++) Assert.Equal(0, Apart(gathered.Rows[i], strided.Rows[i]));
    }

    /// <summary>Over an F16 cache and a q8_0 one, which the flash window kernels read (an F32 cache takes the generic attention).</summary>
    [CudaTheory]
    [InlineData(KvCacheDtype.F16)]
    [InlineData(KvCacheDtype.Q8_0)]
    public void SequencesScannedAndAttendedInOneLaunchAreEachSequencesOwnBits(KvCacheDtype kv)
    {
        using var dtype = KvCacheDtypeConfig.ForCurrentFlowInTests(kv);
        string path = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "q35.gguf"));
        int[] all = Enumerable.Range(0, Prompts.Length).ToArray();
        List<float[]>[] together, apart;
        long regions, windows, preps, norms, writes, planes, blockRows, attentionPreps;
        using (var model = (StandardDecoderModel)ModelBase.Create(path, BackendType.Cuda))
        {
            together = Run(model, all);
            var executor = (CudaGraphExecutor)model.GraphExecutorForTests;
            (regions, windows, preps, norms, writes) = (executor.DeltaNetScanRegions, executor.SequenceWindowLaunches, executor.PrepSequenceLaunches,
                executor.GatedNormSequenceLaunches, executor.SequenceWriteLaunches);
            (planes, blockRows, attentionPreps) = (executor.PrepIntoSavedInputs, executor.PrepSequence2Launches, executor.AttentionPrepSequenceRegions);
        }
        using (var model = (StandardDecoderModel)ModelBase.Create(path, BackendType.Cuda))
        {
            ((Qwen35RuntimeModel)model).DeltaNetScanRegionsDisabledForTests = true;
            ((Qwen35RuntimeModel)model).SequencePrepRegionsDisabledForTests = true;
            model.SequenceAttentionRegionsDisabledForTests = true;
            apart = Run(model, all);
            var executor = (CudaGraphExecutor)model.GraphExecutorForTests;
            Assert.Equal(0, executor.DeltaNetScanRegions);
            Assert.Equal(0, executor.SequenceWindowLaunches);
            Assert.Equal(0, executor.PrepSequenceLaunches);
            Assert.Equal(0, executor.GatedNormSequenceLaunches);
            Assert.Equal(0, executor.SequenceWriteLaunches);
            Assert.Equal(0, executor.AttentionPrepSequenceRegions);
        }
        Assert.True(regions > 0, "no verify step scanned its sequences in one launch");
        Assert.True(windows > 0, "no verify step attended its sequences' windows in one launch");
        Assert.True(preps > 0, "no verify step prepared its sequences' delta-rule inputs in one launch");
        Assert.True(norms > 0, "no verify step normed its sequences' outputs in one launch");
        // The preps wrote their q, k, v and gates into the windows' saved-input planes (the scans saved nothing), a block a head
        // over every row.
        Assert.True(planes > 0, "no verify step's preps wrote the windows' saved inputs");
        Assert.True(blockRows > 0, "no verify step's preps ran a block a head over its rows");
        // Every sequence's query/key prep and cache writes ran in one launch a layer (the family's attention prep region over
        // the sequences' rows), so no cache write was left for the attention region to hold.
        Assert.True(attentionPreps > 0, "no verify step prepared its sequences' queries and keys in one launch");
        // Without the family's attention prep the attention region holds the sequences' F16 cache writes and makes them in one
        // launch: the same bits again.
        List<float[]>[] heldWrites;
        long held;
        using (var model = (StandardDecoderModel)ModelBase.Create(path, BackendType.Cuda))
        {
            ((Qwen35RuntimeModel)model).AttentionPrepRegionDisabledForTests = true;
            heldWrites = Run(model, all);
            var executor = (CudaGraphExecutor)model.GraphExecutorForTests;
            held = executor.SequenceWriteLaunches;
            Assert.Equal(0, executor.AttentionPrepSequenceRegions);
        }
        if (kv == KvCacheDtype.F16) Assert.True(held > 0, "no verify step wrote its sequences' cache rows in one launch");
        var alone = new List<float[]>[Prompts.Length];
        for (int r = 0; r < Prompts.Length; r++)
            using (var model = (StandardDecoderModel)ModelBase.Create(path, BackendType.Cuda))
                alone[r] = Run(model, new[] { r })[0];
        for (int r = 0; r < Prompts.Length; r++)
        {
            int vsOps = Apart(together[r], apart[r]), vsAlone = Apart(together[r], alone[r]), vsHeld = Apart(together[r], heldWrites[r]);
            _output.WriteLine($"request {r}: {together[r].Count} rows; {vsOps} apart from the preps, scans, norms and windows launched a sequence each, " +
                $"{vsAlone} from it alone, {vsHeld} from the held cache writes");
            Assert.Equal(0, vsOps);
            Assert.Equal(0, vsAlone);
            Assert.Equal(0, vsHeld);
        }
        _output.WriteLine($"{regions} scan regions, {preps} prep regions ({planes} into the saved inputs), {norms} norm regions, {attentionPreps} attention prep regions, {held} held write launches, {windows} window regions");
    }
}
