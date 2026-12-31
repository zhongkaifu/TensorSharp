// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Steps that run without a whole trace of their own (StandardDecoderModel.TryAdvanceDecode, RunTraced): the widest verify windows as their
// kept step moved on, the tokens of one draft that all stand at the trunk's length, and a trace for its signature alone where the last of its
// kind found its plan. Each answers as the step traced whole does, bit for bit.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class KeptStepAdvanceTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-kept-steps-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        Directory.Delete(_dir, recursive: true);
    }

    private StandardDecoderModel Open(string family, BackendType backend) => OpenAsServed(family, backend).WithNarrowWindows(backend);

    private StandardDecoderModel OpenAsServed(string family, BackendType backend)
    {
        string path = Path.Combine(_dir, family.Replace(' ', '-') + ".gguf");
        bool write = !File.Exists(path);
        switch (family)
        {
            case "dense":
                if (write) new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path);
                return new Qwen35RuntimeModel(path, backend, 1, null, 1);
            case "qwen4exp 512" or "qwen4exp 16":   // attends everything, and selected cells from 16 on
                if (write) Qwen4ExpSyntheticModelBuilder.Write(path, indexerTopK: int.Parse(family.Split(' ')[1]));
                return new Qwen4ExpRuntimeModel(path, backend);
            case "gemma4":
                if (write) new Gemma4DenseSyntheticModelBuilder().Write(path);
                return new Gemma4RuntimeModel(path, backend);
            default: throw new ArgumentOutOfRangeException(nameof(family));
        }
    }

    private static BackendType Backend(string executor) => executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Cpu;

    private static int[] Tokens(int from, int count) => Enumerable.Range(from, count).Select(i => 40 + (i * 7 + i / 5) % 90).ToArray();

    private static void AssertSameRows(List<float[]> expected, List<float[]> actual, string what)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++) Assert.True(expected[i].AsSpan().SequenceEqual(actual[i]), $"{what}: result {i} of {expected.Count} differs");
    }

    /// <summary>Verify windows of 9 to 16 rows, as prompt lookups propose them, run as their width's kept step where a kept step is its plan
    /// alone, over a cache's window buckets and with rows given back between them.</summary>
    [Theory]
    [InlineData("dense", "managed")]
    [InlineData("dense", "ggml")]
    [InlineData("qwen4exp 512", "managed")]
    [InlineData("qwen4exp 512", "ggml")]
    [InlineData("qwen4exp 16", "managed")]
    [InlineData("qwen4exp 16", "ggml")]
    public void WideWindowsRunAsTheirKeptStep(string family, string executor)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        (int Window, int Kept)[] windows = [(16, 16), (16, 3), (16, 16), (12, 12), (12, 1), (9, 9), (9, 5), (12, 12), (16, 9), (16, 16), (16, 16), (16, 16), (9, 9), (16, 16)];
        foreach (int sequences in new[] { 1, 2 })
        {
            (List<float[]> traced, int none) = Run(sequences, advance: false);
            (List<float[]> kept, int advances) = Run(sequences, advance: true);
            output.WriteLine($"{family} on {Backend(executor)}, {sequences} sequences: {advances} of {windows.Length} windows ran as their kept step");
            Assert.Equal(0, none);
            Assert.True(advances >= windows.Length / 2, $"{advances} of {windows.Length} windows advanced");
            AssertSameRows(traced, kept, $"{family}, {sequences} sequences");
        }

        (List<float[]> Rows, int Advances) Run(int sequences, bool advance)
        {
            using StandardDecoderModel model = Open(family, Backend(executor));
            model.DecodeAdvanceDisabled = !advance;
            var unified = (IUnifiedBatchModel)model;
            var verifier = (IBatchedSpeculativeTarget)model;
            string[] ids = Enumerable.Range(0, sequences).Select(s => "r" + s).ToArray();
            int[] lengths = ids.Select((_, s) => 20 + 3 * s).ToArray();
            for (int s = 0; s < sequences; s++)
            {
                unified.EnsureSequenceSlot(ids[s], 512);
                Assert.True(unified.TryForwardUnified([ids[s]], [Tokens(s, lengths[s])], [0], new float[1][]));
            }
            List<float[]> rows = [];
            foreach ((int window, int kept) in windows)
            {
                int[] tokens = ids.SelectMany((_, s) => Tokens(lengths[s] + s, window)).ToArray();
                var logits = new float[tokens.Length * model.Config.VocabSize];
                Assert.True(verifier.TryBatchedSpecVerifyLogits(ids, lengths, window, tokens, logits, null));
                // (Every sequence keeps rows of its own, so that they move on by different counts.)
                int[] keeps = ids.Select((_, s) => Math.Max(1, kept - s)).ToArray();
                verifier.CommitBatchedSpecVerify(ids, lengths, keeps);
                rows.Add(logits);
                for (int s = 0; s < sequences; s++) lengths[s] += keeps[s];
            }
            return (rows, model.WindowAdvances);
        }
    }

    /// <summary>A kept step is traced again where a window of 256 cells ends (GraphCapabilities.DecodeWindowRows), on ggml_metal too: every
    /// width had been traced and built again each 64 cells there. (An F32 cache, as a halves one of these heads goes to a node of
    /// TensorSharp's own, which reads the whole cache.)</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void AKeptStepServesAWindowOf256CellsOnMetal()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using StandardDecoderModel model = OpenAsServed("dense", BackendType.GgmlMetal);
        var unified = (IUnifiedBatchModel)model;
        unified.EnsureSequenceSlot("a", 768);
        Assert.True(unified.TryForwardUnified(["a"], [Tokens(0, 20)], [0], new float[1][]));
        for (int at = 20; at < 600; at++) Assert.True(unified.TryForwardUnified(["a"], [Tokens(at, 1)], [at], new float[1][]));
        // The steps to 20, 256 and 512 are traced.
        Assert.Equal(580 - 3, model.DecodeAdvances);
    }

    /// <summary>The tokens of a draft of Gemma 4's assistant all stand at the trunk's length: only the first of a request is traced, the others,
    /// and those of the drafts after it, run as that step with other rows.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TokensOfOneDraftRunAsTheKeptStep(string executor)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        (List<float[]> traced, int none) = Run(advance: false);
        (List<float[]> kept, int advances) = Run(advance: true);
        output.WriteLine($"{Backend(executor)}: {advances} of 20 draft steps ran as the kept one");
        Assert.Equal(0, none);
        Assert.Equal(19, advances);
        AssertSameRows(traced, kept, "assistant");

        (List<float[]> Rows, int Advances) Run(bool advance)
        {
            using var model = (Gemma4RuntimeModel)Open("gemma4", Backend(executor));
            model.LoadMtpDraftWeights(new Gemma4AssistantSyntheticModelBuilder().Write(Path.Combine(_dir, "assistant.gguf")));
            model.DecodeAdvanceDisabled = !advance;
            int hidden = model.Config.HiddenSize;
            model.ForwardRefill(Tokens(0, 21));
            List<float[]> rows = [];
            for (int draft = 0; draft < 4; draft++)
            {
                float[] row = Enumerable.Range(0, hidden).Select(i => MathF.Sin(i * 0.37f + draft)).ToArray();
                for (int t = 0; t < 5; t++)
                {
                    float[] logits = new float[model.Config.VocabSize], next = new float[hidden];
                    ((IDraftHead)model).DraftStep(50 + t, row, model.CacheSeqLen, logits, next);
                    rows.Add(logits);
                    rows.Add(row = next);
                }
                foreach (int token in Tokens(21 + draft * 3, draft + 1)) model.Forward([token]);   // the trunk goes on by 1, 2, 3 rows
            }
            return (rows, model.DraftAdvances);
        }
    }

    /// <summary>A step whose kind found its plan the last time is traced for its signature alone, and again with its program where the plan is
    /// not there (here once the caches have grown and no plan may move to them); one whose kind found none is traced once. (The managed executor
    /// runs such a step as it is traced and keeps no plan.)</summary>
    [Fact]
    public void ATraceForTheSignatureAloneIsRepeatedWhereItFindsNoPlan()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        (List<float[]> kept, _) = Run(advance: true);
        (List<float[]> traced, List<(int Builds, int Found, int Repeated)> counts) = Run(advance: false);
        output.WriteLine($"{TestGates.PinnedGgmlBackend}: plans built, found and traced twice {string.Join(", ", counts)}");
        Assert.Equal([(1, 11, 0), (1, 0, 1), (0, 11, 0)], counts);
        AssertSameRows(kept, traced, "dense");

        (List<float[]> Rows, List<(int, int, int)> Counts) Run(bool advance)
        {
            using StandardDecoderModel model = Open("dense", TestGates.PinnedGgmlBackend);
            model.DecodeAdvanceDisabled = !advance;
            var unified = (IUnifiedBatchModel)model;
            unified.EnsureSequenceSlot("a", 256);
            Assert.True(unified.TryForwardUnified(["a"], [Tokens(0, 20)], [0], new float[1][]));
            int length = 20;
            List<float[]> rows = [];
            List<(int, int, int)> counts = [];
            void Steps(int count)
            {
                (int builds, int found, int repeated) = (model.GraphBuilds, model.GraphReplays + model.GraphMoves, model.SignatureTracesRepeated);
                for (int t = 0; t < count; t++)
                {
                    var logits = new float[1][];
                    Assert.True(unified.TryForwardUnified(["a"], [Tokens(length, 1)], [length], logits));
                    rows.Add((float[])logits[0].Clone());
                    length++;
                }
                counts.Add((model.GraphBuilds - builds, model.GraphReplays + model.GraphMoves - found, model.SignatureTracesRepeated - repeated));
            }
            Steps(12);
            Assert.Equal(length, unified.EnsureSequenceSlot("a", 1024));
            model.GraphMovesDisabled = true;
            Steps(1);
            model.GraphMovesDisabled = false;
            Steps(11);
            return (rows, counts);
        }
    }
}
