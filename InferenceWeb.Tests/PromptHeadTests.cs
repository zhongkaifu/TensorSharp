// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A lone prompt's first part ahead of the scheduler's steps (ISoloPrefillBudgetModel.PromptHeadTokens): where the scheduler plans one, beside the
// boundaries of checkpoints too, what the executor names to the model as the step to come, and Qwen4's rule for the n-gram rows it reads from
// its file.
using InferenceWeb.Tests.PrefixCache.Fakes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests;

public sealed class PromptHeadTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-prompt-head-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        Directory.Delete(_dir, recursive: true);
    }

    private sealed class Policy(int head, int step = 0) : ISoloPrefillBudgetModel
    {
        public List<(int Tokens, int Start, int First, int Step)> Asked { get; } = [];

        public int PreferredSoloPrefillTokens(int start, int remaining) => Math.Min(step, remaining);

        public bool TakesPromptHeads => head > 0;

        public int PromptHeadTokens(IReadOnlyList<int> prompt, int start, int first, int ownStep)
        {
            Asked.Add((prompt.Count, start, first, ownStep));
            return head;
        }
    }

    private static SchedulerConfig Configuration(int step) => new()
    {
        MaxNumBatchedTokens = step, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 512, BlockSize = 8, EnablePrefixCaching = false,
    };

    private static ContinuousBatchScheduler Scheduler(ISoloPrefillBudgetModel policy, int step = 64)
    {
        SchedulerConfig cfg = Configuration(step);
        var scheduler = new ContinuousBatchScheduler(cfg, new BlockPool(cfg.NumBlocks, cfg.BlockSize, 64), NullLogger.Instance);
        scheduler.SetSoloPrefillPolicy(policy);
        return scheduler;
    }

    private static SequenceState Request(string id, int prompt, params PromptMediaSpan[] media)
        => new(id, Enumerable.Range(1, prompt).ToList(), 4, 8, SamplingConfig.Greedy, mediaSpans: media);

    /// <summary>The prompt steps of <paramref name="sequence"/> until its prompt has run, and what each says of the one after it.</summary>
    private static List<(int Tokens, int Next)> PromptSteps(ContinuousBatchScheduler scheduler, SequenceState sequence)
    {
        List<(int, int)> steps = [];
        while (sequence.NumComputedTokens < sequence.PromptTokens.Count)
        {
            SchedulerOutput plan = scheduler.Schedule();
            foreach (ScheduledSequenceWork work in plan.ScheduledWork)
            {
                if (work.Sequence == sequence) steps.Add((work.NumScheduledTokens, sequence.NextPromptStep));
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            }
        }
        return steps;
    }

    [Fact]
    public void ALonePromptsFirstPartRunsAheadOfTheSchedulersSteps()
    {
        var policy = new Policy(head: 24);
        ContinuousBatchScheduler scheduler = Scheduler(policy);
        SequenceState lone = Request("lone", 200);
        scheduler.Submit(lone);
        Assert.Equal([(24, 64), (64, 64), (64, 64), (48, 64)], PromptSteps(scheduler, lone));
        Assert.Equal([(200, 0, 64, 64)], policy.Asked);   // once, for its first step
    }

    [Theory]
    [InlineData(0, 100, new[] { 64, 36 })]      // the model asks for none
    [InlineData(64, 100, new[] { 64, 36 })]     // no less than a step
    [InlineData(90, 100, new[] { 64, 36 })]     // more than the step has room for
    [InlineData(24, 24, new[] { 24 })]          // the whole prompt
    [InlineData(24, 25, new[] { 24, 1 })]
    public void APartThatIsNoneLeavesTheSchedulersSteps(int head, int prompt, int[] steps)
    {
        ContinuousBatchScheduler scheduler = Scheduler(new Policy(head));
        SequenceState lone = Request("lone", prompt);
        scheduler.Submit(lone);
        Assert.Equal(steps, PromptSteps(scheduler, lone).Select(s => s.Tokens));
    }

    [Fact]
    public void PromptsTogetherHaveNoFirstPart()
    {
        var policy = new Policy(head: 24);
        ContinuousBatchScheduler scheduler = Scheduler(policy);
        SequenceState first = Request("first", 100), second = Request("second", 100);
        scheduler.Submit(first);
        scheduler.Submit(second);
        // The second, once it runs alone, has had its first step.
        List<(int Tokens, int Next)> steps = PromptSteps(scheduler, second);
        Assert.Empty(policy.Asked);
        Assert.Equal(0, steps[0].Next);
    }

    [Fact]
    public void NoFirstPartWhereItWouldHoldPicturesOrCutCanonicalChunksOrTheModelsOwnStep()
    {
        ContinuousBatchScheduler scheduler = Scheduler(new Policy(head: 24));
        SequenceState picture = Request("picture", 100, new PromptMediaSpan(20, 40, "image"));
        scheduler.Submit(picture);
        Assert.Equal([(64, 64), (36, 64)], PromptSteps(scheduler, picture));

        scheduler = Scheduler(new Policy(head: 24));
        SequenceState behind = Request("picture behind it", 100, new PromptMediaSpan(24, 40, "image"));
        scheduler.Submit(behind);
        Assert.Equal([(24, 64), (64, 64), (12, 64)], PromptSteps(scheduler, behind));

        scheduler = Scheduler(new Policy(head: 24));
        scheduler.SetCanonicalPrefillChunk(32);
        SequenceState canonical = Request("canonical", 64);
        scheduler.Submit(canonical);
        Assert.Equal([(32, 32), (32, 32)], PromptSteps(scheduler, canonical));

        var own = new Policy(head: 24, step: 80);
        scheduler = Scheduler(own);
        SequenceState pipelined = Request("the model's step", 100);
        scheduler.Submit(pipelined);
        Assert.Equal([(80, 64), (20, 64)], PromptSteps(scheduler, pipelined));
        Assert.Empty(own.Asked);
    }

    [Fact]
    public void TheEngineAsksAModelThatHasOnlyAFirstPart()
    {
        SchedulerConfig cfg = Configuration(64);
        ContinuousBatchScheduler scheduler = Scheduler(null);
        var policy = new Policy(head: 24);
        Assert.Same(policy, InferenceEngine.AttachSoloPrefillPolicy(policy, cfg, scheduler, NullLogger.Instance));
        SequenceState lone = Request("lone", 100);
        scheduler.Submit(lone);
        Assert.Equal([24, 64, 12], PromptSteps(scheduler, lone).Select(s => s.Tokens));
        Assert.Null(InferenceEngine.AttachSoloPrefillPolicy(new Policy(head: 0), cfg, scheduler, NullLogger.Instance));
        // A chosen step is the whole of it.
        Assert.Null(InferenceEngine.AttachSoloPrefillPolicy(policy, cfg.WithSoloPrefillChunkSize(64), scheduler, NullLogger.Instance));
    }

    /// <summary>What the model is told before each of its steps, and the steps. It asks for a first part of a first step of half a step or more.</summary>
    private sealed class Listener(int head, OracleTraits traits) : OracleModel(traits, 8), IModelArchitecture, ISoloPrefillBudgetModel
    {
        public List<(int Start, int[] Tokens)> Named { get; } = [];

        public int PreferredSoloPrefillTokens(int start, int remaining) => 0;

        public bool TakesPromptHeads => true;

        public int PromptHeadTokens(IReadOnlyList<int> prompt, int start, int first, int step) => first < step / 2 ? 0 : head;

        void IModelArchitecture.PrepareNextPrefillChunk(int[] tokens, int startPos) => Named.Add((startPos, tokens));
    }

    /// <summary>Behind a first part the whole next step is named.</summary>
    [Fact]
    public async Task TheStepBehindTheFirstPartIsNamedWhole()
    {
        var model = new Listener(24, OracleFakes.P(8).Traits with { Pages = PageSupport.A1HostSlab });
        using var engine = new InferenceEngine(model, Configuration(64), NullLogger.Instance);
        SequenceState lone = Request("lone", 200);
        await engine.SubmitRequest(lone).Completion.WaitAsync(TimeSpan.FromSeconds(30));
        await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Equal([24, 64, 64, 48], model.ForwardLengths.Take(4));
        Assert.Equal([(24, 64), (88, 64), (152, 48)], model.Named.DistinctBy(n => n.Start).Select(n => (n.Start, n.Tokens.Length)));
        Assert.All(model.Named, named => Assert.Equal(Enumerable.Range(named.Start + 1, named.Tokens.Length), named.Tokens));
    }

    /// <summary>A checkpoint's boundary ends the first step: one that leaves it short is the first part itself, and one farther on has the first
    /// part ahead of it. What is named behind either is the scheduler's whole step. A request that starts behind such a checkpoint has a first
    /// part of its own.</summary>
    [Theory]
    [InlineData(20, new[] { 20, 64, 64, 52 }, new[] { 24, 64, 64, 28 })]
    [InlineData(28, new[] { 28, 64, 64, 44 }, new[] { 24, 64, 64, 20 })]
    [InlineData(40, new[] { 24, 16, 64, 64, 32 }, new[] { 24, 64, 64, 8 })]
    public async Task ACheckpointsBoundaryAndTheFirstPart(int shared, int[] first, int[] behindIt)
    {
        var model = new Listener(24, OracleFakes.R(8).Traits);
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            MaxNumBatchedTokens = 64, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 512, BlockSize = 8, EnablePrefixCaching = true,
        }, NullLogger.Instance);
        for (int turn = 0; turn < 2; turn++)
        {
            model.Named.Clear();
            int before = model.ForwardLengths.Count, start = turn * shared;
            int[] steps = turn == 0 ? first : behindIt;
            int[] prompt = [.. Enumerable.Range(1, shared), .. Enumerable.Range(turn * 7, 200 - shared).Select(i => 100 + i % 140)];
            var lone = new SequenceState("lone-" + turn, prompt, 4, 8, SamplingConfig.Greedy, sharedPrefixTokens: shared, cacheScope: "scope-" + turn);
            await engine.SubmitRequest(lone).Completion.WaitAsync(TimeSpan.FromSeconds(30));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
            Assert.Equal(start, lone.PrefixCacheReusedTokens);
            Assert.Equal(steps, model.ForwardLengths.Skip(before).Take(steps.Length));
            var named = new List<(int, int)>();
            for (int i = 0, at = start; i + 1 < steps.Length; i++)
            {
                at += steps[i];
                named.Add((at, Math.Min(64, 200 - at)));
            }
            Assert.Equal(named, model.Named.DistinctBy(n => n.Start).Select(n => (n.Start, n.Tokens.Length)));
        }
    }

    /// <summary>Qwen4 on ggml_metal reads the n-gram rows of its prompt's second step while the first part computes, and answers with
    /// the bits of the same steps forwarded one by one. Tokens that would have a step of their own at the prompt's end go first, a prompt
    /// of less than half a step keeps its one.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(1300, 0, new[] { 276, 1024 })]
    [InlineData(1100, 0, new[] { 128, 972 })]
    [InlineData(1500, 0, new[] { 128, 1024, 348 })]
    [InlineData(700, 0, new[] { 64, 636 })]
    [InlineData(500, 0, new[] { 500 })]
    [InlineData(1500, 300, new[] { 300, 1024, 176 })]        // a checkpoint at 300 tokens
    [InlineData(1500, 700, new[] { 64, 636, 800 })]
    [InlineData(1174, 700, new[] { 64, 636, 474 })]          // (150 tokens past a whole step: the steps begin anew behind the checkpoint)
    public async Task Qwen4ReadsTheRowsBehindTheFirstPart(int prompt, int shared, int[] steps)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "qwen4exp.gguf"), indexerTopK: 16);
        int[] tokens = Enumerable.Range(0, prompt).Select(i => 40 + (i * 7 + i * i / 11) % 180).ToArray();
        const int answer = 6;

        var expected = new List<int>();
        using (var reference = new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal))
        {
            IUnifiedBatchModel unified = reference;
            unified.EnsureSequenceSlot("r", prompt + answer);
            var logits = new float[1][];
            int at = 0;
            foreach (int count in steps)
            {
                Assert.True(unified.TryForwardUnified(["r"], [tokens[at..(at + count)]], [at], logits));
                at += count;
            }
            for (int i = 0; i < answer; i++)
            {
                expected.Add(Array.IndexOf(logits[0], logits[0].AsSpan(0, reference.Config.VocabSize).ToArray().Max()));
                if (i + 1 < answer) Assert.True(unified.TryForwardUnified(["r"], [[expected[^1]]], [at++], logits));
            }
        }

        using var model = new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal);
        List<int> widths = [];
        model.ForwardAllocationFailureForTests = (_, rows) =>
        {
            widths.AddRange(rows);
            return false;
        };
        using var engine = new InferenceEngine(model, new SchedulerConfig
        {
            MaxNumBatchedTokens = 1024, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 16, NumBlocks = 512, BlockSize = 8, EnablePrefixCaching = shared > 0,
        }, NullLogger.Instance);
        async Task<List<int>> Answer(string id)
        {
            widths.Clear();
            var lone = new SequenceState(id, tokens.ToList(), answer, 8, SamplingConfig.Greedy, sharedPrefixTokens: shared, cacheScope: shared > 0 ? id : null);
            await engine.SubmitRequest(lone).Completion.WaitAsync(TimeSpan.FromMinutes(2));
            await engine.WhenStepSettledAsync().WaitAsync(TimeSpan.FromSeconds(30));
            return lone.OutputTokens;
        }
        Assert.Equal(expected, await Answer("new text"));
        Assert.Equal(steps, widths.Take(steps.Length));
        Assert.Equal(steps.Length - 1, model.PlePrefetchHitsForTests);

        if (shared > 0) return;
        // The text's rows are in memory now: no part of it goes ahead.
        await Answer("again");
        int[] whole = [.. Enumerable.Range(0, (prompt + 1023) / 1024).Select(i => Math.Min(1024, prompt - i * 1024))];
        Assert.Equal(whole, widths.Take(whole.Length));
    }
}
