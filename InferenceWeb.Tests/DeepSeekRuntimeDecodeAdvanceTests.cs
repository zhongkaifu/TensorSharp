// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// DeepSeek V4 and V4.1 decode steps without a trace (stage S5 of docs/design/deepseek-unified.md): a decode step runs as the
// previous one advanced a position (StandardDecoderModel.DecodeStepsAdvance), its family inputs rewritten for the new positions
// (the compressors' block rows, ring reads and position embeddings, the raw and compressed masks, the hash routes, V4.1's cache
// rows, candidate pins, Engram rows and stage extras), and a step whose graph would differ there is traced. The logits must be
// the traced steps' bit for bit, across block boundaries, raw-extent and compressed-row buckets, the selections and the candidate
// filter turning on, batched sequences at different positions and whole-layer stages.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class DeepSeekRuntimeDecodeAdvanceTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-dsv4-advance-" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, string> _fixtures = new();

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Fixture(string fixture)
    {
        if (_fixtures.TryGetValue(fixture, out string path)) return path;
        Directory.CreateDirectory(_dir);
        return _fixtures[fixture] = DeepSeekGoldens.WriteFixture(fixture, _dir);
    }

    private StandardDecoderModel Create(string fixture, BackendType backend, int stages, bool? engramOnHost)
    {
        string path = Fixture(fixture);
        if (!DeepSeekGoldens.IsV41(fixture))
            return (StandardDecoderModel)DeepSeek4Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: stages);
        DeepSeek41RuntimeModel.EngramOnHostForTests.Value = engramOnHost;
        try { return (StandardDecoderModel)DeepSeek41Architecture.CreateRuntimeModel(path, backend, layerSplitDegree: stages); }
        finally { DeepSeek41RuntimeModel.EngramOnHostForTests.Value = null; }
    }

    private static BackendType BackendOf(string executor) => executor switch
    {
        "managed" => BackendType.Cpu,
        "ggml" => TestGates.PinnedGgmlBackend,
        "ggml_cpu" => BackendType.GgmlCpu,
        "mlx" => BackendType.Mlx,
        _ => throw new ArgumentOutOfRangeException(nameof(executor)),
    };

    private static int ArgMax(float[] row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++) if (row[i] > row[best]) best = i;
        return best;
    }

    /// <summary>
    /// Two requests: "a" alone from a short prompt past the window, the raw cells' 256-cell buckets, the compressors' block
    /// boundaries, the compressed rows' 16-row buckets and the selections' budgets (V4's CSA past 128 positions; V4.1's ratio-1
    /// sources past 512 and the candidate filter past 520); then "a" and "b" batched at different positions; then "b" alone. The
    /// logits of every step with the advance on equal those with every step traced, bit for bit, and most steps advance.
    /// </summary>
    [Theory]
    [InlineData("v4", "managed", 1, null)]
    [InlineData("v41", "managed", 1, null)]
    [InlineData("v4", "ggml", 1, null)]
    [InlineData("v41", "ggml", 1, null)]
    [InlineData("v41", "ggml", 1, true)]
    [InlineData("v4", "managed", 2, null)]
    [InlineData("v41", "managed", 2, null)]
    [InlineData("v41", "managed", 3, true)]
    [InlineData("v41", "managed", 5, null)]
    public void AdvancedDecodeStepsAreTheTracedSteps(string fixture, string executor, int stages, bool? engramOnHost)
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        BackendType backend = BackendOf(executor);
        bool v41 = DeepSeekGoldens.IsV41(fixture);
        int promptA = v41 ? 470 : 90, promptB = v41 ? 30 : 140, alone = v41 ? 80 : 190, together = 24, tail = 40;

        List<float[]> Run(bool advance, out int advances, out int builds)
        {
            using StandardDecoderModel model = Create(fixture, backend, stages, engramOnHost);
            if (stages > 1) Assert.Equal(stages, model.Mesh.Stages);
            model.DecodeAdvanceDisabled = !advance;
            var unified = (IUnifiedBatchModel)model;
            string[] ids = { "a", "b" };
            int[][] prompts = { DeepSeekGoldens.Tokens(promptA, 0x7F4A7C15u), DeepSeekGoldens.Tokens(promptB, 0x94D049BBu) };
            var next = new int[2];
            var lengths = new int[2];
            var trace = new List<float[]>();
            for (int s = 0; s < 2; s++)
            {
                unified.EnsureSequenceSlot(ids[s], prompts[s].Length + alone + together + tail + 8);
                var logits = new float[1][];
                Assert.True(unified.TryForwardUnified(new[] { ids[s] }, new[] { prompts[s] }, new[] { 0 }, logits));
                next[s] = ArgMax(logits[0]);
                lengths[s] = prompts[s].Length;
            }
            void Decode(string[] which, int steps)
            {
                for (int t = 0; t < steps; t++)
                {
                    int[] seqs = which.Select(id => Array.IndexOf(ids, id)).ToArray();
                    var logits = new float[seqs.Length][];
                    Assert.True(unified.TryForwardUnified(which, seqs.Select(s => new[] { next[s] }).ToArray(),
                        seqs.Select(s => lengths[s]).ToArray(), logits));
                    for (int i = 0; i < seqs.Length; i++)
                    {
                        trace.Add((float[])logits[i].Clone());
                        next[seqs[i]] = ArgMax(logits[i]);
                        lengths[seqs[i]]++;
                    }
                }
            }
            Decode(new[] { "a" }, alone);
            Decode(new[] { "a", "b" }, together);
            Decode(new[] { "b" }, tail);
            advances = model.DecodeAdvances;
            builds = model.GraphBuilds;
            foreach (string id in ids) unified.ReleaseSequenceState(id);
            return trace;
        }

        List<float[]> traced = Run(advance: false, out int none, out int tracedBuilds);
        List<float[]> advanced = Run(advance: true, out int advances, out int advancedBuilds);
        int steps = alone + together + tail;
        output.WriteLine($"{fixture} {backend}, {stages} stage(s){(engramOnHost == true ? ", Engram on the host" : "")}: {advances} of {steps} " +
            $"decode steps advanced (graph builds {advancedBuilds}; every step traced: {tracedBuilds})");
        Assert.Equal(0, none);
        Assert.True(advances >= steps * stages / 2, $"{advances} decode steps advanced of {steps} x {stages} stage(s)");
        Assert.Equal(traced.Count, advanced.Count);
        for (int i = 0; i < traced.Count; i++)
            Assert.True(traced[i].AsSpan().SequenceEqual(advanced[i]),
                $"{fixture} {backend}: row {i}: the advanced step's logits differ from the traced step's (relL2 {MuseGlimmerGoldens.Distance(advanced[i], traced[i]).RelL2:E2})");
    }

    /// <summary>Eight requests at eight positions decoded together (each its own selection, candidate filter, compressor blocks
    /// and Engram history): every row of every advanced step equals the traced step's, bit for bit.</summary>
    [Theory]
    [InlineData("v4", "managed")]
    [InlineData("v41", "managed")]
    [InlineData("v4", "ggml")]
    [InlineData("v41", "ggml")]
    public void EightSequencesAtTheirOwnPositionsAdvanceAsTraced(string fixture, string executor)
    {
        using var _ = KvCacheDtypeConfig.ForCurrentFlowInTests(DeepSeekGoldens.CaseKvDtype);
        BackendType backend = BackendOf(executor);
        bool v41 = DeepSeekGoldens.IsV41(fixture);
        int promptLength = v41 ? 560 : 300;
        const int width = 8, steps = 12;
        int[][] prompts = Enumerable.Range(0, width).Select(r => DeepSeekGoldens.Tokens(promptLength + 3 * r, 0x7F4A7C15u + (uint)r * 31u)).ToArray();
        int[][] fed = Enumerable.Range(0, width).Select(r => DeepSeekGoldens.Tokens(steps, 0x165667B1u + (uint)r * 131u)).ToArray();
        List<float[]> Run(bool advance, out int advances)
        {
            using StandardDecoderModel model = Create(fixture, backend, 1, null);
            model.DecodeAdvanceDisabled = !advance;
            string[] ids = Enumerable.Range(0, width).Select(i => $"s{i}").ToArray();
            foreach (string id in ids) model.EnsureSequenceSlot(id, promptLength + 3 * width + steps + 1);
            var logits = new float[width][];
            var rows = new List<float[]>();
            Assert.True(model.TryForwardUnified(ids, prompts, new int[width], logits));
            for (int k = 0; k < steps; k++)
            {
                Assert.True(model.TryForwardUnified(ids, Enumerable.Range(0, width).Select(m => new[] { fed[m][k] }).ToArray(),
                    Enumerable.Range(0, width).Select(m => prompts[m].Length + k).ToArray(), logits));
                rows.AddRange(logits.Select(l => (float[])l.Clone()));
            }
            advances = model.DecodeAdvances;
            return rows;
        }
        List<float[]> traced = Run(false, out int none), advanced = Run(true, out int advances);
        Assert.Equal(0, none);
        output.WriteLine($"{fixture} {backend}: {advances} of {steps} batched decode steps advanced");
        for (int i = 0; i < traced.Count; i++)
            Assert.True(traced[i].AsSpan().SequenceEqual(advanced[i]),
                $"{fixture} {backend}: step {i / width} sequence {i % width}: advanced logits differ (relL2 {MuseGlimmerGoldens.Distance(advanced[i], traced[i]).RelL2:E2})");
        Assert.True(advances > 0, $"{advances} batched decode steps advanced");
    }
}
