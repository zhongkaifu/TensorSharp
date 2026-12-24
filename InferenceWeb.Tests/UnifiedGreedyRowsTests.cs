// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A unified decode step whose requests draw differently - greedy requests beside one that samples, greedy requests that
// suppress different tokens - keeps its one forward and chooses each request's output there: the device's greedy id where
// the request draws greedily, its logits where it does not (IUnifiedBatchModel.TryForwardUnifiedGreedyRows). Every request's
// tokens are those it draws from its own logits on the host, and only the logits the step's host draws need are read back.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class UnifiedGreedyRowsTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-greedy-rows-" + Guid.NewGuid().ToString("N"));
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public UnifiedGreedyRowsTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const int Requests = 8;

    /// <summary>The step's traffic: every request greedy, every request sampling, seven greedy and one sampling, greedy
    /// requests in three groups of suppressed tokens, and greedy requests one of which opens a tool call on its way.</summary>
    public static TheoryData<string> Traffic => new() { "all-greedy", "all-sampling", "seven-plus-one", "suppression-groups", "one-opens-a-call" };

    private const int SampledRequest = 3;

    /// <summary>The token of <see cref="SampledRequest"/>'s reply that opens the call: the grammar holds the ones after it.</summary>
    private const int CallOpensAt = 3;

    private static SamplingConfig Sampling(string traffic, int i, int vocab = 0)
    {
        bool sampled = traffic == "all-sampling" || (traffic == "seven-plus-one" && i == SampledRequest);
        var config = sampled
            ? new SamplingConfig { Temperature = 0.9f, TopK = 40, TopP = 0.95f, RepetitionPenalty = 1f, Seed = 1234 + i, IgnoreEos = true, StopRepetition = false }
            : new SamplingConfig { Temperature = 0f, TopK = 0, TopP = 1f, RepetitionPenalty = 1f, IgnoreEos = true, StopRepetition = false };
        if (traffic == "one-opens-a-call" && i == SampledRequest)
        {
            // Token id is the text (id), so the third ")" ends the third token; from there on, even ids alone.
            var tokens = new SpeculativeRuntimeChecks.IdTokenizer(vocab);
            var cache = new GrammarMaskCache(Grammar.Parse("root ::= (\"(\" [0-9]* [02468] \")\")*"), GrammarTokenVocabulary.ForTokenizer(tokens));
            config.Grammar = GrammarConstraint.OnDemand(Task.FromResult<GrammarMaskCache?>(cache), tokens, Enumerable.Repeat(")", CallOpensAt).ToArray());
        }
        return config;
    }

    /// <summary>The suppression groups: five requests suppress the vocabulary's first third, two the second third, one nothing
    /// (in no contiguous order); every other traffic suppresses nothing.</summary>
    private static IReadOnlyList<int>? Suppressed(string traffic, int i, int vocab)
    {
        if (traffic != "suppression-groups") return null;
        if (i is 1 or 6) return Enumerable.Range(vocab / 3, vocab / 3).ToArray();
        if (i == SampledRequest) return null;
        return Enumerable.Range(0, vocab / 3).ToArray();
    }

    /// <summary>The requests that draw from the device in a greedy-rows step of <paramref name="traffic"/> (the largest group).</summary>
    private static string[] DeviceRequests(string traffic) => traffic switch
    {
        "seven-plus-one" or "one-opens-a-call" => Enumerable.Range(0, Requests).Where(i => i != SampledRequest).Select(i => "r" + i).ToArray(),
        "suppression-groups" => new[] { "r0", "r2", "r4", "r5", "r7" },
        _ => Array.Empty<string>(),
    };

    private static SchedulerConfig Configuration(bool greedyRows, bool splitMixedSteps = true, bool greedyPrefill = false,
        int chunkSize = 64, bool prefixCache = false) => new()
    {
        BlockSize = 16, NumBlocks = 256, MaxNumBatchedTokens = 256, MaxNumRunningSequences = Requests,
        MaxPrefillChunkSize = chunkSize, SoloPrefillChunkSize = chunkSize, EnablePrefixCaching = prefixCache, StopRepetition = false,
        ExecutionOptions = ExecutionOptions.Default with
        {
            UnifiedGreedyRows = greedyRows, UnifiedSplitsMixedSteps = splitMixedSteps, UnifiedGreedyPrefill = greedyPrefill,
        },
    };

    private static int[] Prompt(int i, int vocab)
        => Enumerable.Range(0, 9 + 2 * i).Select(t => 3 + (t * 7 + i * 13) % (vocab - 3)).ToArray();

    /// <summary>Serve <see cref="Requests"/> requests of <paramref name="traffic"/> together (admitted in one step), each its
    /// <paramref name="maxNew"/> tokens; the requests in submission order, after <paramref name="inspect"/> saw the engine.</summary>
    private static async Task<SequenceState[]> Serve(IModelArchitecture model, string traffic, int maxNew, SchedulerConfig cfg,
        Action<InferenceEngine>? inspect = null)
    {
        int vocab = model.Config.VocabSize;
        var gate = new ComputeGate();
        gate.Close();
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance) { ComputeGate = gate };
        var requests = new SequenceState[Requests];
        for (int i = 0; i < Requests; i++)
        {
            requests[i] = new SequenceState("r" + i, Prompt(i, vocab), maxNew, cfg.BlockSize, Sampling(traffic, i, vocab));
            requests[i].SuppressedTokens = Suppressed(traffic, i, vocab);
        }
        var handles = requests.Select(r => engine.SubmitRequest(r)).ToArray();
        gate.Open();
        await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(TimeSpan.FromMinutes(3));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
        foreach (SequenceState r in requests)
        {
            Assert.Null(r.Error);
            Assert.Equal(maxNew, r.OutputTokens.Count);
        }
        if (traffic == "one-opens-a-call")
            Assert.All(requests[SampledRequest].OutputTokens.Skip(CallOpensAt), id => Assert.Equal(0, id % 2));
        inspect?.Invoke(engine);
        return requests;
    }

    private static void AssertSameTokens(SequenceState[] expected, SequenceState[] actual, string label)
    {
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i].OutputTokens.SequenceEqual(actual[i].OutputTokens),
                $"{label}: r{i} gave [{string.Join(",", actual[i].OutputTokens)}] where the host's draws gave [{string.Join(",", expected[i].OutputTokens)}]");
    }

    // ------------------------------------------------------------------ the engine's choice (a model that draws on the host)

    /// <summary>The engine asks the model for greedy ids exactly where requests draw greedily and the others read their logits:
    /// in a greedy-rows step, the largest group of requests that suppress the same tokens takes ids and every other request
    /// draws from its own logits; an all-greedy step stays the all-greedy forward; a step with no greedy request reads logits.
    /// Every request's tokens are those it draws from its logits with the device's picks off, and with greedy rows off.</summary>
    [Theory]
    [MemberData(nameof(Traffic))]
    public async Task EachRequestTakesTheOutputItDrawsFrom(string traffic)
    {
        const int maxNew = 10;
        SequenceState[] host = await Serve(new UnifiedOnlyOracle(), traffic, maxNew, Configuration(greedyRows: true));
        var off = new UnifiedOnlyOracle { GreedyIds = true };
        SequenceState[] rowsOff = await Serve(off, traffic, maxNew, Configuration(greedyRows: false),
            engine => Assert.Equal(0, engine.ExecutorForTests.GreedyRowStepsForTests));
        var on = new UnifiedOnlyOracle { GreedyIds = true };
        long rowSteps = 0;
        SequenceState[] rowsOn = await Serve(on, traffic, maxNew, Configuration(greedyRows: true),
            engine => rowSteps = engine.ExecutorForTests.GreedyRowStepsForTests);
        AssertSameTokens(host, rowsOff, "greedy rows off");
        AssertSameTokens(host, rowsOn, "greedy rows on");

        string[] device = DeviceRequests(traffic);
        List<string> rowForwards = on.GreedyForwards.Where(f => !f.StartsWith("all|", StringComparison.Ordinal)).ToList();
        Assert.Equal(rowSteps, rowForwards.Count);
        Assert.DoesNotContain(off.GreedyForwards, f => !f.StartsWith("all|", StringComparison.Ordinal));
        if (device.Length == 0)
        {
            Assert.Empty(rowForwards);
            Assert.Equal(traffic == "all-greedy", on.GreedyForwards.Count > 0);
            return;
        }
        // Every decode step runs as one greedy-rows forward of all eight requests (they decode in lock step); where one of them
        // opens a call, from the step that forwards the marker's last token, and every step before it picks all on the device.
        int apart = maxNew - (traffic == "one-opens-a-call" ? CallOpensAt : 1);
        Assert.True(rowForwards.Count >= apart, $"{rowForwards.Count} greedy-rows forwards for {maxNew} tokens");
        if (traffic == "one-opens-a-call")
        {
            Assert.Equal(CallOpensAt - 1, on.GreedyForwards.Count - rowForwards.Count);
            SequenceState[] free = await Serve(new UnifiedOnlyOracle { GreedyIds = true }, "all-greedy", maxNew, Configuration(greedyRows: true));
            Assert.Equal(free[SampledRequest].OutputTokens.Take(CallOpensAt), rowsOn[SampledRequest].OutputTokens.Take(CallOpensAt));
            Assert.NotEqual(free[SampledRequest].OutputTokens, rowsOn[SampledRequest].OutputTokens);
        }
        string suppressed = traffic == "suppression-groups" ? string.Join(",", Suppressed(traffic, 0, on.Config.VocabSize)!) : "";
        Assert.All(rowForwards, f => Assert.Equal(string.Join(",", device) + "|" + suppressed, f));
    }

    /// <summary>A prompt admitted beside decoding requests in one forward (TS_UNIFIED_MIXED_FORWARD=1) reads its logits: such a
    /// step is not a greedy-rows step (its prompt's last row gives the first token, which a first-token constraint may narrow),
    /// and the steps around it are. Every request's tokens are those it draws from its logits.</summary>
    [Fact]
    public async Task APromptBesideMixedDecodesReadsEveryRowsLogits()
    {
        async Task<(SequenceState[] Requests, UnifiedOnlyOracle Model, long RowSteps)> Run(bool greedyIds)
        {
            var model = new UnifiedOnlyOracle { GreedyIds = greedyIds };
            SchedulerConfig cfg = Configuration(greedyRows: true, splitMixedSteps: false);
            var gate = new ComputeGate();
            gate.Close();
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance) { ComputeGate = gate };
            int vocab = model.Config.VocabSize;
            var decoding = Enumerable.Range(0, 3).Select(i => new SequenceState("d" + i, Prompt(i, vocab), 16, cfg.BlockSize,
                Sampling("seven-plus-one", i == 1 ? SampledRequest : 0))).ToArray();
            var newcomer = new SequenceState("late", Enumerable.Range(0, 30).Select(t => 5 + t * 3 % 200).ToArray(), 4, cfg.BlockSize,
                Sampling("seven-plus-one", 0));
            InferenceRequestHandle? late = null;
            model.BeforeForward = ids =>
            {
                if (late == null && model.UnifiedForwards == 4) late = engine.SubmitRequest(newcomer);
            };
            var handles = decoding.Select(r => engine.SubmitRequest(r)).ToArray();
            gate.Open();
            await Task.WhenAll(handles.Select(h => h.Completion)).WaitAsync(TimeSpan.FromSeconds(30));
            Assert.NotNull(late);
            await late!.Completion.WaitAsync(TimeSpan.FromSeconds(30));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
            foreach (SequenceState r in decoding.Append(newcomer)) Assert.Null(r.Error);
            return (decoding.Append(newcomer).ToArray(), model, engine.ExecutorForTests.GreedyRowStepsForTests);
        }
        var host = await Run(greedyIds: false);
        var rows = await Run(greedyIds: true);
        AssertSameTokens(host.Requests, rows.Requests, "greedy rows");
        Assert.True(rows.RowSteps > 0, "no step ran as greedy rows");
        // The newcomer's prompt forwarded beside decode rows, in a forward that read every row's logits, never as greedy rows.
        Assert.True(rows.Model.ChunkBesideDecodeForwards > 0, "the prompt never forwarded beside the decode rows");
        Assert.Equal(0, rows.Model.GreedyForwardsWithChunks);
    }

    [Theory]
    [InlineData(false, false, 1)]
    [InlineData(true, false, 0)]
    [InlineData(false, true, 0)]
    public async Task OnlyAnUnconstrainedFinalPromptChunkCanTakeTheDeviceGreedyId(
        bool firstTokenConstraint, bool prefixCache, int greedyPromptChunks)
    {
        async Task<(int[] Output, int GreedyChunks)> Run(bool enabled)
        {
            var model = new UnifiedOnlyOracle { GreedyIds = true, GreedyPrefill = true };
            SchedulerConfig cfg = Configuration(greedyRows: true, greedyPrefill: enabled, chunkSize: 16, prefixCache: prefixCache);
            using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
            var sampling = Sampling("all-greedy", 0);
            if (firstTokenConstraint) sampling.FirstTokenAllowList = new[] { 3 };
            var seq = new SequenceState("prompt", Enumerable.Range(7, 21).ToArray(), 4, cfg.BlockSize, sampling);
            var handle = engine.SubmitRequest(seq);
            await handle.Completion.WaitAsync(TimeSpan.FromSeconds(30));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
            Assert.Null(seq.Error);
            Assert.Equal(4, seq.OutputTokens.Count);
            Assert.Equal(seq.OutputTokens[0], seq.EarlyFirstToken);
            if (firstTokenConstraint) Assert.Equal(3, seq.OutputTokens[0]);
            return (seq.OutputTokens.ToArray(), model.GreedyForwardsWithChunks);
        }

        var reference = await Run(enabled: false);
        var candidate = await Run(enabled: true);
        Assert.Equal(0, reference.GreedyChunks);
        Assert.Equal(greedyPromptChunks, candidate.GreedyChunks);
        Assert.Equal(reference.Output, candidate.Output);
    }

    // ------------------------------------------------------------------ a shared-runtime model's head

    private string Fixture() => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 4 }
        .Write(Path.Combine(_dir, "mistral3.gguf"));

    private static Mistral3Model Create(string path, BackendType backend, bool greedyHeads)
        => new(path, backend) { GreedyIdHeadsForTests = greedyHeads };

    private static int Argmax(float[] row, IReadOnlyList<int>? suppressed = null)
    {
        float[] v = (float[])row.Clone();
        if (suppressed != null) foreach (int id in suppressed) v[id] = float.NegativeInfinity;
        int best = 0;
        for (int i = 1; i < v.Length; i++)
            if (v[i] > v[best]) best = i;
        return best;
    }

    /// <summary>Which sequences of four take ids, step by step: the same pattern while it advances in place, others between
    /// (a sampled request moving to another row), every sequence an id (the all-greedy head) and none (the logits head), then
    /// the first pattern again (its kept step, whose rows' ids are a constant input, must not serve another pattern).</summary>
    private static readonly bool[][] Patterns =
    {
        new[] { true, true, true, false }, new[] { true, true, true, false }, new[] { true, true, true, false },
        new[] { false, true, true, true }, new[] { true, false, true, false }, new[] { true, true, true, true },
        new[] { false, false, false, false }, new[] { true, true, true, false }, new[] { true, true, true, false },
        new[] { false, true, true, true },
    };

    /// <summary>
    /// A greedy-rows step over four slots on <paramref name="backend"/> gives what the logits step over four other slots of the
    /// same tokens gives: each greedy row's id is the host's argmax of that step's logits (over the suppressed tokens'
    /// -inf), each other row's logits are its logits bit for bit, and only those rows' logits are read back (the step's
    /// census). The decode steps replay or advance their kept plans across the patterns.
    /// </summary>
    private void AssertGreedyRowsMatchTheLogitsStep(BackendType backend, bool greedyHeads, bool suppress)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using Mistral3Model model = Create(Fixture(), backend, greedyHeads);
        var unified = (IUnifiedBatchModel)model;
        Assert.True(unified.SupportsUnifiedGreedyRows, $"{backend}: no greedy-rows steps");
        int vocab = model.Config.VocabSize;
        int[]? suppressed = suppress ? Enumerable.Range(0, vocab).Where(t => t % 3 == 1).ToArray() : null;
        string[] reference = { "a0", "a1", "a2", "a3" }, rows = { "b0", "b1", "b2", "b3" };
        foreach (string id in reference.Concat(rows)) unified.EnsureSequenceSlot(id, 128);
        int[][] tokens = Enumerable.Range(0, 4).Select(s => Prompt(s, vocab)).ToArray();
        var starts = new int[4];
        var logits = new float[4][];
        Assert.True(unified.TryForwardUnified(reference, tokens, (int[])starts.Clone(), logits));
        Assert.True(unified.TryForwardUnified(rows, tokens, (int[])starts.Clone(), new float[4][]));
        int[] next = logits.Select(l => Argmax(l, suppressed)).ToArray();
        for (int s = 0; s < 4; s++) starts[s] += tokens[s].Length;
        if (suppress && !unified.SupportsUnifiedGreedySuppression)
        {
            // An executor whose greedy head takes no mask declines the step, nothing run.
            long runs = model.Census.Runs;
            Assert.False(unified.TryForwardUnifiedGreedyRows(rows, next.Select(t => new[] { t }).ToArray(), (int[])starts.Clone(),
                Patterns[0], new int[4], new float[4][], suppressed));
            Assert.Equal(runs, model.Census.Runs);
            Assert.True(unified.TryForwardUnified(rows, next.Select(t => new[] { t }).ToArray(), (int[])starts.Clone(), new float[4][]));
            return;
        }
        // Replays (a kept decode plan advanced, or a recording relaunched) of the plain logits steps and of the greedy-rows
        // steps, counted apart: a greedy-rows step replays wherever the plain step does on this executor.
        int referenceReplays = 0, rowReplays = 0;
        int Replays() => model.DecodeAdvances + model.GraphReplays;
        foreach (bool[] pattern in Patterns)
        {
            tokens = next.Select(t => new[] { t }).ToArray();
            int before = Replays();
            Assert.True(unified.TryForwardUnified(reference, tokens, (int[])starts.Clone(), logits));
            referenceReplays += Replays() - before;
            float[][] expected = logits.Select(l => (float[])l.Clone()).ToArray();
            int[] ids = expected.Select(l => Argmax(l, suppressed)).ToArray();

            var picked = new int[4];
            var rowLogits = new float[4][];
            long outputBytes = model.Census.OutputBytes, runs = model.Census.Runs;
            before = Replays();
            Assert.True(unified.TryForwardUnifiedGreedyRows(rows, tokens, (int[])starts.Clone(), pattern, picked, rowLogits, suppressed));
            rowReplays += Replays() - before;
            long read = model.Census.OutputBytes - outputBytes;
            int logitRows = pattern.Count(g => !g);
            string label = $"{backend} pattern {string.Join("", pattern.Select(g => g ? 'g' : 'l'))}";
            for (int s = 0; s < 4; s++)
            {
                if (pattern[s])
                {
                    Assert.True(ids[s] == picked[s], $"{label}: row {s} took id {picked[s]} where the logits' argmax is {ids[s]}");
                    Assert.Null(rowLogits[s]);
                }
                else
                {
                    Assert.NotNull(rowLogits[s]);
                    Assert.True(expected[s].AsSpan().SequenceEqual(rowLogits[s]), $"{label}: row {s}'s logits are not the logits step's");
                }
            }
            // One run a step; a step with a greedy row reads its ids and its other rows' logits, one without reads every row's.
            Assert.Equal(1, model.Census.Runs - runs);
            long expectedBytes = logitRows == 4 ? 4L * vocab * 4 : 4L * 4 + 4L * vocab * logitRows;
            Assert.True(expectedBytes == read, $"{label}: {read} bytes read back, {expectedBytes} expected");
            for (int s = 0; s < 4; s++) starts[s]++;
            next = ids;
        }
        _output.WriteLine($"{backend}: replays over {Patterns.Length} plain logits steps {referenceReplays}, over {Patterns.Length} " +
            "greedy-rows steps " + rowReplays);
        // (The managed executor streams every step's ops as they are emitted, and an executor may run a step of several
        // sequences unrecorded: nothing to replay. What matters is that the row pattern does not cost a replay the plain step gets.)
        Assert.True(referenceReplays == 0 || rowReplays > 0, $"{backend}: the plain steps replayed {referenceReplays} times, the greedy-rows steps never");
    }

    /// <summary>On the pinned GGML backend (its greedy head lowered where the executor does not declare it: CPU, Metal).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GreedyRowsMatchTheLogitsStepOnThePinnedGgmlBackend(bool suppress)
        => AssertGreedyRowsMatchTheLogitsStep(TestGates.PinnedGgmlBackend, greedyHeads: true, suppress);

    /// <summary>On the managed executor (its top-1 takes no mask: a step with suppressed tokens is declined).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GreedyRowsMatchTheLogitsStepOnTheManagedExecutor(bool suppress)
        => AssertGreedyRowsMatchTheLogitsStep(BackendType.Cpu, greedyHeads: true, suppress);

    /// <summary>On the CUDA executor, which declares its greedy heads (no mask: a step with suppressed tokens is declined).</summary>
    [CudaTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void GreedyRowsMatchTheLogitsStepOnDirectCuda(bool suppress)
        => AssertGreedyRowsMatchTheLogitsStep(BackendType.Cuda, greedyHeads: false, suppress);

    [MlxTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void GreedyRowsMatchTheLogitsStepOnMlx(bool suppress)
    {
        using var env = new NativeEnvScope();
        env.Set("TS_MLX_DEVICE_GREEDY", "1");
        AssertGreedyRowsMatchTheLogitsStep(BackendType.Mlx, greedyHeads: false, suppress);
    }

    /// <summary>
    /// Eight requests of each traffic served by a shared-runtime model on <paramref name="backend"/>: with its greedy heads off
    /// (every token drawn from the logits on the host: the reference), with them on and greedy rows off (an all-greedy step's
    /// ids, every other step's logits: as before), and with greedy rows on. Every request's tokens are the reference's; a
    /// traffic of greedy requests beside others runs its decode steps as greedy rows and reads back less.
    /// </summary>
    private async Task AssertTrafficServesTheHostsTokens(string traffic, BackendType backend, bool greedyHeads)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = Fixture();
        const int maxNew = 8;
        async Task<(SequenceState[] Requests, long RowSteps, long OutputBytes)> Run(bool heads, bool greedyRows)
        {
            using Mistral3Model model = Create(path, backend, heads);
            long rowSteps = 0;
            SequenceState[] requests = await Serve(model, traffic, maxNew, Configuration(greedyRows),
                engine => rowSteps = engine.ExecutorForTests.GreedyRowStepsForTests);
            return (requests, rowSteps, model.Census.OutputBytes);
        }
        var host = backend == BackendType.Cuda ? default : await Run(heads: false, greedyRows: true);
        var before = await Run(greedyHeads, greedyRows: false);
        var after = await Run(greedyHeads, greedyRows: true);
        _output.WriteLine($"{backend} {traffic}: read back {before.OutputBytes:N0} -> {after.OutputBytes:N0} bytes; " +
            $"{after.RowSteps} greedy-rows steps");
        if (host.Requests != null) AssertSameTokens(host.Requests, before.Requests, "greedy rows off");
        AssertSameTokens(before.Requests, after.Requests, "greedy rows on");
        Assert.Equal(0, before.RowSteps);
        bool mixed = DeviceRequests(traffic).Length > 0;
        Assert.Equal(mixed, after.RowSteps > 0);
        if (mixed) Assert.True(after.OutputBytes < before.OutputBytes, $"{traffic}: read back {after.OutputBytes} bytes, before {before.OutputBytes}");
        else Assert.Equal(before.OutputBytes, after.OutputBytes);
    }

    [Theory]
    [MemberData(nameof(Traffic))]
    public Task TrafficOnThePinnedGgmlBackendServesTheHostsTokens(string traffic)
        => AssertTrafficServesTheHostsTokens(traffic, TestGates.PinnedGgmlBackend, greedyHeads: true);

    [Theory]
    [MemberData(nameof(Traffic))]
    public Task TrafficOnTheManagedExecutorServesTheHostsTokens(string traffic)
        => AssertTrafficServesTheHostsTokens(traffic, BackendType.Cpu, greedyHeads: true);

    /// <summary>On the CUDA executor: its greedy heads always on, so the reference is greedy rows off.</summary>
    [CudaTheory]
    [MemberData(nameof(Traffic))]
    public Task TrafficOnDirectCudaServesTheHostsTokens(string traffic)
        => AssertTrafficServesTheHostsTokens(traffic, BackendType.Cuda, greedyHeads: false);
}
