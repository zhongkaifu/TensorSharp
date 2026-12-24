// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests;

/// <summary>
/// Unit tests for the paged KV block pool, the continuous-batching scheduler,
/// the executor and the engine glue. They use a deterministic
/// <see cref="StubModel"/> that produces predictable logits and supports the
/// KV-snapshot contract, so we can drive the engine without loading a real
/// LLM.
/// </summary>
public class ContinuousBatchSchedulerTests
{
    private const int BlockSize = 8;
    private const int VocabSize = 16;
    private const int NumLayers = 2;
    private const int NumKVHeads = 2;
    private const int HeadDim = 4;

    [Fact]
    public void BlockPool_AllocateAndFree_RoundTrips()
    {
        var pool = NewPool(numBlocks: 4);
        var blocks = pool.AllocateNew(2);
        Assert.NotNull(blocks);
        Assert.Equal(2, blocks.Length);
        Assert.Equal(2, pool.NumFreeBlocks);

        foreach (var b in blocks)
            Assert.Equal(1, b.RefCount);

        pool.Free(blocks);
        Assert.Equal(4, pool.NumFreeBlocks);
        foreach (var b in blocks)
            Assert.Equal(0, b.RefCount);
    }

    [Fact]
    public void BlockPool_RefCountedShare_IsThreadSafeInSerial()
    {
        var pool = NewPool(numBlocks: 2);
        var b = pool.AllocateNew(1)[0];
        Assert.Equal(1, b.RefCount);
        pool.Touch(b);
        Assert.Equal(2, b.RefCount);
        pool.Free(b);
        Assert.Equal(1, b.RefCount);
        Assert.Equal(1, pool.NumFreeBlocks);
        pool.Free(b);
        Assert.Equal(0, b.RefCount);
        Assert.Equal(2, pool.NumFreeBlocks);
    }

    [Fact]
    public void BlockTable_AdvanceTokens_TracksUsedBlocks()
    {
        var pool = NewPool(numBlocks: 4);
        var seq = new SequenceState("r0", new[] { 1, 2, 3, 4, 5 }, maxNewTokens: 5, BlockSize, SamplingConfig.Default);
        var blocks = pool.AllocateNew(1);
        seq.BlockTable.AppendBlock(blocks[0]);
        seq.AdvanceComputedTokens(5);
        Assert.Equal(5, seq.NumComputedTokens);
        Assert.Equal(BlockSize, seq.BlockTable.CapacityTokens);
        Assert.Equal(BlockSize - 5, seq.BlockTable.FreeSlotsInCurrentBlocks);
    }

    [Fact]
    public void Scheduler_AdmitsWaitingSequence_AllocatesBlocks()
    {
        var pool = NewPool(numBlocks: 4);
        var sched = NewScheduler(pool, "fp");
        var seq = NewSequence("r0", promptLen: 12, maxNew: 4);
        sched.Submit(seq);

        var step = sched.Schedule();
        Assert.Single(step.ScheduledWork);
        Assert.Equal(seq, step.ScheduledWork[0].Sequence);
        Assert.True(step.ScheduledWork[0].IsPrefill);
        Assert.True(step.ScheduledWork[0].NumScheduledTokens > 0);
        Assert.Equal(SequenceStatus.Running, seq.Status);
        Assert.True(seq.BlockTable.NumBlocks >= 2);
    }

    [Fact]
    public void Scheduler_MultipleSequences_RunConcurrently()
    {
        var pool = NewPool(numBlocks: 16);
        var sched = NewScheduler(pool, "fp");

        var seqs = new List<SequenceState>();
        for (int i = 0; i < 3; i++)
        {
            var s = NewSequence($"r{i}", promptLen: 5 + i, maxNew: 4);
            sched.Submit(s);
            seqs.Add(s);
        }

        var step = sched.Schedule();
        Assert.Equal(3, step.ScheduledWork.Count);
        Assert.All(seqs, s => Assert.Equal(SequenceStatus.Running, s.Status));
    }

    /// <summary>The prompt-order tests' configuration: 32 tokens a step, 8 a prompt beside decodes.</summary>
    private static SchedulerConfig PromptOrderConfig(int batched = 32, int mixedBudget = 0) => new()
    {
        MaxNumBatchedTokens = batched,
        MaxNumRunningSequences = 4,
        MaxPrefillChunkSize = 8,
        SoloPrefillChunkSize = 32,
        NumBlocks = 256,
        BlockSize = BlockSize,
        EnablePrefixCaching = false,
        DecodeQuantumTokens = 1,
        MixedStepPrefillBudget = mixedBudget,
    };

    /// <summary>What the executor does with a step: every prompt advances by its tokens, every decoder by the one it drew.</summary>
    private static void Advance(SchedulerOutput step)
    {
        foreach (var work in step.ScheduledWork)
        {
            if (!work.IsPrefill) work.Sequence.AppendOutputToken(1);
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
        }
    }

    private static (string Id, int Tokens)[] PromptWorkOf(SchedulerOutput step)
        => step.ScheduledWork.Where(w => w.IsPrefill).Select(w => (w.Sequence.RequestId, w.NumScheduledTokens)).ToArray();

    [Fact]
    public void Scheduler_PromptsThatArriveTogetherTakeTheWholeBudgetInTurn()
    {
        // Two long prompts are the shape of parallel research/document requests. With no decode in flight each step's whole
        // budget goes to them, the first one until it is done: it is answered after its own tokens instead of after both
        // prompts', and the second one no later than an even share would have answered it.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        var first = NewSequence("a", promptLen: 48, maxNew: 4);
        var second = NewSequence("b", promptLen: 48, maxNew: 4);
        sched.Submit(first);
        sched.Submit(second);

        var step = sched.Schedule();
        Assert.Equal(new[] { ("a", 32) }, PromptWorkOf(step));
        // The second prompt holds no blocks before its turn.
        Assert.Equal(1, sched.WaitingCount);
        Advance(step);
        // The step that finishes the first takes no part of the second, which would hold back the first one's token.
        step = sched.Schedule();
        Assert.Equal(new[] { ("a", 16) }, PromptWorkOf(step));
        Advance(step);
        Assert.Equal(48, first.NumComputedTokens);
        step = sched.Schedule();
        Assert.Same(first, step.ScheduledWork[0].Sequence);
        Assert.Equal(new[] { ("b", 8) }, PromptWorkOf(step));
    }

    [Fact]
    public void Scheduler_AStepFinishesAsManyPromptsAsItCan()
    {
        // Short prompts that arrive together share one step, whatever a longer one before them in the queue still needs.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        sched.Submit(NewSequence("long", promptLen: 200, maxNew: 4));
        foreach (string id in new[] { "a", "b", "c" }) sched.Submit(NewSequence(id, promptLen: 10, maxNew: 4));
        Assert.Equal(new[] { ("a", 10), ("b", 10), ("c", 10) }, PromptWorkOf(sched.Schedule()));
    }

    [Fact]
    public void Scheduler_TheShortestRemainingPromptGoesFirst()
    {
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        sched.Submit(NewSequence("long", promptLen: 100, maxNew: 4));
        sched.Submit(NewSequence("short", promptLen: 12, maxNew: 4));
        sched.Submit(NewSequence("middle", promptLen: 30, maxNew: 4));

        var step = sched.Schedule();
        Assert.Equal(new[] { ("short", 12) }, PromptWorkOf(step));
        Advance(step);

        // "short" decodes from here on. The step beside it carries 8 tokens a prompt in flight, 16 in all, and the prompt
        // with the least left takes them first.
        step = sched.Schedule();
        Assert.False(step.ScheduledWork[0].IsPrefill);
        Assert.Equal(new[] { ("middle", 16) }, PromptWorkOf(step));
        Advance(step);
        step = sched.Schedule();
        Assert.Equal(new[] { ("middle", 14), ("long", 2) }, PromptWorkOf(step));
        Advance(step);

        // A prompt that arrives later and is shorter than what is left of the long one goes before it.
        sched.Submit(NewSequence("later", promptLen: 9, maxNew: 4));
        step = sched.Schedule();
        Assert.Equal(2, step.ScheduledWork.Count(w => !w.IsPrefill));
        Assert.Equal(new[] { ("later", 9), ("long", 7) }, PromptWorkOf(step));
    }

    [Fact]
    public void Scheduler_APromptThatHasBegunIsNotStoppedForOneItPassedOver()
    {
        // Four prompts of one length, give or take a token, arrive together. The shortest goes first, though it arrived last,
        // and keeps its place to its end (its last tokens past a checkpoint boundary, say), however many tokens it passes the
        // others over by. The next shortest follows; the first one to arrive, passed over by both, goes before the last.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        foreach (var (id, length) in new[] { ("first", 103), ("b", 101), ("c", 102), ("shortest", 100) })
            sched.Submit(NewSequence(id, promptLen: length, maxNew: 4));
        var order = new List<string>();
        for (int i = 0; i < 40 && order.Distinct().Count() < 4; i++)
        {
            var step = sched.Schedule();
            order.AddRange(PromptWorkOf(step).Select(w => w.Id));
            Advance(step);
            foreach (var work in step.ScheduledWork)
                if (work.Sequence.NumComputedTokens >= work.Sequence.PromptTokens.Count)
                    sched.NotifyStop(work.Sequence, SequenceStatus.FinishedStopped, "stop", step);
        }
        Assert.Equal(new[] { "shortest", "b", "first", "c" }, order.Distinct());
        // Each in one run of its own: 32 tokens a step, the last step what is left.
        Assert.Equal(new[] { 4, 4, 4, 1 }, order.GroupBy(id => id).Select(g => g.Count()));
        Assert.Equal(order, order.OrderBy(id => order.IndexOf(id)));
    }

    /// <summary>
    /// A stream of short prompts passes a long one over by no more than twice its own tokens (and the step they came in): then
    /// it goes first until it is done, and the later arrivals wait. Without a decode in flight and beside one alike.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Scheduler_ShorterArrivalsDelayALongPromptByNoMoreThanTwiceItsLength(bool besideADecode)
    {
        SchedulerConfig cfg = PromptOrderConfig(batched: 16);
        var sched = new ContinuousBatchScheduler(cfg, NewPool(256), NullLogger.Instance);
        if (besideADecode)
        {
            sched.Submit(NewSequence("decoder", promptLen: 2, maxNew: 500));
            Advance(sched.Schedule());
        }
        var longPrompt = NewSequence("long", promptLen: 60, maxNew: 4);
        sched.Submit(longPrompt);
        int arrivals = 0, passed = 0, steps = 0;
        while (longPrompt.NumComputedTokens < 60)
        {
            Assert.True(++steps < 200, $"the long prompt starves: {longPrompt.NumComputedTokens} of 60 tokens after {passed} of later prompts");
            // Two more short prompts at every step: more than a step computes, so the short ones never run out.
            for (int i = 0; i < 2; i++) sched.Submit(NewSequence($"short-{arrivals++}", promptLen: 10, maxNew: 1));
            var step = sched.Schedule();
            if (besideADecode) Assert.Contains(step.ScheduledWork, w => w.Sequence.RequestId == "decoder" && w.NumScheduledTokens == 1);
            passed += step.ScheduledWork.Where(w => w.IsPrefill && w.Sequence != longPrompt).Sum(w => w.NumScheduledTokens);
            Advance(step);
            foreach (var work in step.ScheduledWork)
                if (work.Sequence.RequestId.StartsWith("short-", StringComparison.Ordinal) && work.Sequence.NumComputedTokens >= 10)
                    sched.NotifyStop(work.Sequence, SequenceStatus.FinishedStopped, "stop", step);
        }
        Assert.InRange(passed, 60, 2 * 60 + cfg.MaxNumBatchedTokens);
    }

    [Fact]
    public void Scheduler_AStepBesideDecodesCarriesAsManyPromptTokensHoweverManyPromptsTakeThem()
    {
        // Every decoding request waits for the whole step: three prompts beside it add 8 tokens each, as when every one of
        // them ran its own 8, and the first one takes them all until it is done.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        var decoder = NewSequence("decoder", promptLen: 4, maxNew: 64);
        sched.Submit(decoder);
        Advance(sched.Schedule());
        foreach (string id in new[] { "a", "b", "c" }) sched.Submit(NewSequence(id, promptLen: 48, maxNew: 64));

        var expected = new[]
        {
            new[] { ("a", 24) }, new[] { ("a", 24) },              // three prompts in flight: 24 tokens a step
            new[] { ("b", 16) }, new[] { ("b", 16) }, new[] { ("b", 16) },   // two: 16
            new[] { ("c", 8) },                                    // one: 8
        };
        foreach (var prompts in expected)
        {
            var step = sched.Schedule();
            Assert.Same(decoder, step.ScheduledWork[0].Sequence);
            Assert.All(step.ScheduledWork.Where(w => !w.IsPrefill), w => Assert.Equal(1, w.NumScheduledTokens));
            Assert.Equal(prompts, PromptWorkOf(step));
            Advance(step);
        }
    }

    [Fact]
    public void Scheduler_AHigherPriorityPromptGoesFirst()
    {
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        sched.Submit(NewSequence("short", promptLen: 10, maxNew: 4));
        var urgent = NewSequence("urgent", promptLen: 40, maxNew: 4);
        urgent.Priority = 1;
        sched.Submit(urgent);
        Assert.Equal(new[] { ("urgent", 32) }, PromptWorkOf(sched.Schedule()));
    }

    [Fact]
    public void Scheduler_ActiveDecodeKeepsNewLongPrefillAtFairnessChunk()
    {
        // The prefill-only optimisation above must switch off as soon as a decode
        // is active.  Otherwise a newly-arrived long research prompt can monopolise
        // a large Metal forward and inflate an existing stream's inter-token latency.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 32,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 8,
            SoloPrefillChunkSize = 32,
            NumBlocks = 32,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            DecodeQuantumTokens = 1,
        };
        var pool = NewPool(cfg.NumBlocks);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var decoder = NewSequence("decoding", promptLen: 4, maxNew: 16);
        sched.Submit(decoder);

        // Model the executor completing the decoder's initial solo prefill so its
        // next scheduled unit is one decode token.
        var initial = sched.Schedule();
        Assert.Single(initial.ScheduledWork);
        decoder.AdvanceComputedTokens(initial.ScheduledWork[0].NumScheduledTokens);

        var longPrefill = NewSequence("long-prefill", promptLen: 64, maxNew: 4);
        sched.Submit(longPrefill);
        var mixed = sched.Schedule();

        Assert.Equal(2, mixed.ScheduledWork.Count);
        Assert.Same(decoder, mixed.ScheduledWork[0].Sequence);
        Assert.False(mixed.ScheduledWork[0].IsPrefill);
        Assert.Equal(1, mixed.ScheduledWork[0].NumScheduledTokens);
        Assert.Same(longPrefill, mixed.ScheduledWork[1].Sequence);
        Assert.True(mixed.ScheduledWork[1].IsPrefill);
        Assert.Equal(cfg.MaxPrefillChunkSize, mixed.ScheduledWork[1].NumScheduledTokens);
    }

    [Fact]
    public void Scheduler_DecodeRunsBeforeAnEarlierSubmittedPrefill()
    {
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 32,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 8,
            SoloPrefillChunkSize = 32,
            NumBlocks = 32,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            DecodeQuantumTokens = 1,
        };
        var pool = NewPool(cfg.NumBlocks);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var earlierLongPrefill = NewSequence("prefill-first", promptLen: 64, maxNew: 4);
        var laterShortPrompt = NewSequence("decode-second", promptLen: 4, maxNew: 16);
        sched.Submit(earlierLongPrefill);
        sched.Submit(laterShortPrompt);

        var initial = sched.Schedule();
        foreach (var work in initial.ScheduledWork)
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
        Assert.True(earlierLongPrefill.NumComputedTokens < earlierLongPrefill.PromptTokens.Count);
        Assert.Equal(laterShortPrompt.PromptTokens.Count, laterShortPrompt.NumComputedTokens);

        var mixed = sched.Schedule();

        Assert.Equal(2, mixed.ScheduledWork.Count);
        Assert.Same(laterShortPrompt, mixed.ScheduledWork[0].Sequence);
        Assert.False(mixed.ScheduledWork[0].IsPrefill);
        Assert.Same(earlierLongPrefill, mixed.ScheduledWork[1].Sequence);
        Assert.True(mixed.ScheduledWork[1].IsPrefill);
        Assert.Equal(cfg.MaxPrefillChunkSize, mixed.ScheduledWork[1].NumScheduledTokens);
    }

    [Fact]
    public void Scheduler_MixedStepPrefillBudget_RunsATinyRemainderNow()
    {
        // A prompt 4 tokens past the mixed budget finishes in this step rather than taking a step
        // (a whole forward pass) of its own for those 4 tokens; one 40 past it is cut at the budget.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 512,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 256,
            SoloPrefillChunkSize = 512,
            NumBlocks = 64,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            DecodeQuantumTokens = 1,
            MixedStepPrefillBudget = 128,
        };
        foreach (var (extra, expected) in new[] { (4, 132), (40, 128) })
        {
            var sched = new ContinuousBatchScheduler(cfg, NewPool(cfg.NumBlocks), NullLogger.Instance);
            var decoder = NewSequence("decoding-" + extra, promptLen: 4, maxNew: 32);
            sched.Submit(decoder);
            var opening = sched.Schedule();
            foreach (var work in opening.ScheduledWork)
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            var prompt = NewSequence("prefill-" + extra, promptLen: 128 + extra, maxNew: 4);
            sched.Submit(prompt);
            var step = sched.Schedule();
            Assert.Contains(step.ScheduledWork, work => ReferenceEquals(work.Sequence, decoder) && !work.IsPrefill);
            var chunk = Assert.Single(step.ScheduledWork, work => work.IsPrefill);
            Assert.Equal(expected, chunk.NumScheduledTokens);
        }
    }

    [Fact]
    public void Scheduler_MixedStepPrefillBudget_BoundsAllPromptsBesideDecodes()
    {
        // Every decoding sequence waits for the whole step, so the mixed budget bounds the prompt tokens of ALL prompts
        // together; it stays with the prompt it served until that one is done.
        SchedulerConfig cfg = PromptOrderConfig(mixedBudget: 8);
        var sched = new ContinuousBatchScheduler(cfg, NewPool(256), NullLogger.Instance);
        var decoder = NewSequence("decoding", promptLen: 4, maxNew: 32);
        sched.Submit(decoder);
        Advance(sched.Schedule());
        sched.Submit(NewSequence("a", promptLen: 12, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 64, maxNew: 4));

        foreach (var prompts in new[] { new[] { ("a", 8) }, new[] { ("a", 4), ("b", 4) }, new[] { ("b", 8) } })
        {
            var step = sched.Schedule();
            Assert.Contains(step.ScheduledWork, work => ReferenceEquals(work.Sequence, decoder) && !work.IsPrefill);
            Assert.Equal(prompts, PromptWorkOf(step));
            Advance(step);
        }
    }

    [Fact]
    public void Scheduler_ActiveDecodeLeavesTheRestOfASmallBudgetToThePrompts()
    {
        // After reserving one token for an active decode, this configuration has nine prompt tokens for three prompts
        // whose chunks beside a decode would take twelve: the step carries nine, whoever takes them.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 10,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 4,
            SoloPrefillChunkSize = 10,
            NumBlocks = 64,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            DecodeQuantumTokens = 1,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(cfg.NumBlocks), NullLogger.Instance);
        var decoder = NewSequence("decoding", promptLen: 4, maxNew: 32);
        sched.Submit(decoder);
        Advance(sched.Schedule());
        var prompts = Enumerable.Range(0, 3).Select(i => NewSequence($"prompt-{i}", promptLen: 18, maxNew: 4)).ToArray();
        foreach (var prompt in prompts) sched.Submit(prompt);

        for (int round = 0; round < 6 && !prompts.All(p => p.NumComputedTokens >= 18); round++)
        {
            var step = sched.Schedule();
            Assert.Same(decoder, step.ScheduledWork[0].Sequence);
            Assert.False(step.ScheduledWork[0].IsPrefill);
            Assert.Equal(1, step.ScheduledWork[0].NumScheduledTokens);
            if (round < 2) Assert.Equal(new[] { ("prompt-0", 9) }, PromptWorkOf(step));
            Assert.True(step.ScheduledWork.Sum(work => work.NumScheduledTokens) <= cfg.MaxNumBatchedTokens);
            Advance(step);
        }
        Assert.True(prompts[0].NumComputedTokens >= 18);
        Assert.True(prompts[1].NumComputedTokens > prompts[2].NumComputedTokens);
    }

    [Fact]
    public void Scheduler_CanonicalPrefillWaitsForACompleteChunkBesideDecode()
    {
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 14,
            MaxNumRunningSequences = 3,
            MaxPrefillChunkSize = 2,
            SoloPrefillChunkSize = 12,
            NumBlocks = 64,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(cfg.NumBlocks), NullLogger.Instance);
        sched.SetCanonicalPrefillChunk(8);
        var decoder = NewSequence("decoder", promptLen: 4, maxNew: 32);
        sched.Submit(decoder);
        decoder.AdvanceComputedTokens(Assert.Single(sched.Schedule().ScheduledWork).NumScheduledTokens);

        var first = NewSequence("first", promptLen: 14, maxNew: 4);
        var second = NewSequence("second", promptLen: 14, maxNew: 4);
        sched.Submit(first);
        sched.Submit(second);
        for (int i = 0; i < 4; i++)
        {
            var step = sched.Schedule();
            var prefill = Assert.Single(step.ScheduledWork, work => work.IsPrefill);
            Assert.Equal(prefill.Sequence.NumComputedTokens == 0 ? 8 : 6, prefill.NumScheduledTokens);
            foreach (var work in step.ScheduledWork)
            {
                if (!work.IsPrefill) work.Sequence.AppendOutputToken(1);
                work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
            }
        }
        Assert.True(first.NumComputedTokens >= first.PromptTokens.Count);
        Assert.True(second.NumComputedTokens >= second.PromptTokens.Count);
    }

    [Fact]
    public void Scheduler_SoloPrefillPolicy_AppliesOnlyToALoneRequest()
    {
        // A model that pipelines its prefill across devices sizes a lone prompt's
        // steps itself, past the batched-token budget, from the prompt position;
        // the ordinary budget returns the moment a second request is in the system.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 16,
            MaxNumRunningSequences = 4,
            MaxPrefillChunkSize = 4,
            NumBlocks = 64,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
        };
        var pool = NewPool(cfg.NumBlocks);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var policy = new SoloPolicyStub(step: 64);
        sched.SetSoloPrefillPolicy(policy);
        var lone = NewSequence("lone", promptLen: 100, maxNew: 4);
        sched.Submit(lone);
        var first = Assert.Single(sched.Schedule().ScheduledWork);
        Assert.Equal(64, first.NumScheduledTokens);
        Assert.Equal((0, 100), policy.Calls[^1]);
        lone.AdvanceComputedTokens(first.NumScheduledTokens);

        // The next step asks again, from where the prompt now is.
        var second = Assert.Single(sched.Schedule().ScheduledWork);
        Assert.Equal(36, second.NumScheduledTokens);
        Assert.Equal((64, 36), policy.Calls[^1]);
        lone.AdvanceComputedTokens(second.NumScheduledTokens);

        sched.Submit(NewSequence("other", promptLen: 100, maxNew: 4));
        int asked = policy.Calls.Count;
        var shared = sched.Schedule();
        Assert.True(shared.ScheduledWork.Sum(w => w.NumScheduledTokens) <= cfg.MaxNumBatchedTokens);
        Assert.Equal(asked, policy.Calls.Count);
    }

    [Fact]
    public void Scheduler_SoloPrefillPolicy_WithoutAPreferenceKeepsTheScheduledStep()
    {
        // 0 means "the scheduler's own step" (e.g. a context too long to pipeline).
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 16, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 4,
            NumBlocks = 64, BlockSize = BlockSize, EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(cfg.NumBlocks), NullLogger.Instance);
        sched.SetSoloPrefillPolicy(new SoloPolicyStub(step: 0));
        sched.Submit(NewSequence("lone", promptLen: 100, maxNew: 4));
        Assert.Equal(16, Assert.Single(sched.Schedule().ScheduledWork).NumScheduledTokens);
    }

    [Fact]
    public void Scheduler_SoloPrefillPolicy_KeepsItsOwnStepForImageRows()
    {
        // A step carrying image rows runs one micro-batch at a time on a model that
        // pipelines text prefill, so it keeps the scheduler's budget-bounded size.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 16, MaxNumRunningSequences = 4, MaxPrefillChunkSize = 4,
            NumBlocks = 64, BlockSize = BlockSize, EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(cfg.NumBlocks), NullLogger.Instance);
        sched.SetSoloPrefillPolicy(new SoloPolicyStub(step: 64));
        var tokens = Enumerable.Range(1, 100).ToList();
        var image = new SequenceState("img", tokens, 4, BlockSize, SamplingConfig.Default,
            mediaSpans: new[] { new PromptMediaSpan(40, 50, "image-1") });
        sched.Submit(image);
        var first = Assert.Single(sched.Schedule().ScheduledWork);
        Assert.Equal(16, first.NumScheduledTokens);
    }

    [Fact]
    public void Engine_SoloPrefillPolicy_YieldsToAChosenSoloChunk()
    {
        var policy = new SoloPolicyStub(step: 16384);
        var defaults = new SchedulerConfig { MaxNumBatchedTokens = 4096, NumBlocks = 64, BlockSize = BlockSize };
        Assert.False(defaults.SoloPrefillChunkSizeChosen);
        var sched = new ContinuousBatchScheduler(defaults, NewPool(64), NullLogger.Instance);
        Assert.Same(policy, InferenceEngine.AttachSoloPrefillPolicy(policy, defaults, sched, NullLogger.Instance));
        // The model is told the scheduler's own step (the solo chunk bounded by the batched-token budget).
        Assert.Equal(4096, policy.SchedulerStep);

        // A chosen size, in code or from TS_SCHED_SOLO_PREFILL_CHUNK, applies as documented; it
        // survives the engine's own copies of the configuration.
        var chosen = new SchedulerConfig { MaxNumBatchedTokens = 4096, SoloPrefillChunkSize = 2048, NumBlocks = 64 }
            .WithBlockSize(BlockSize);
        Assert.True(chosen.SoloPrefillChunkSizeChosen);
        Assert.Equal(2048, chosen.SoloPrefillChunkSize);
        Assert.Null(InferenceEngine.AttachSoloPrefillPolicy(policy, chosen, sched, NullLogger.Instance));
        Assert.True(defaults.WithSoloPrefillChunkSize(4096).SoloPrefillChunkSizeChosen);
        Assert.False(defaults.WithBlockSize(BlockSize).SoloPrefillChunkSizeChosen);

        // A model with no preference at all (pipelined prefill off) attaches nothing.
        Assert.Null(InferenceEngine.AttachSoloPrefillPolicy(new SoloPolicyStub(step: 0), defaults, sched, NullLogger.Instance));
    }

    private sealed class SoloPolicyStub(int step) : ISoloPrefillBudgetModel
    {
        public List<(int Start, int Remaining)> Calls { get; } = new();

        public int SchedulerStep { get; private set; }

        public void UseSchedulerSoloStep(int tokens) => SchedulerStep = tokens;

        public int PreferredSoloPrefillTokens(int start, int remaining)
        {
            Calls.Add((start, remaining));
            return step <= 0 ? 0 : Math.Min(step, remaining);
        }
    }

    [Fact]
    public void Scheduler_PreemptedSequenceIsNotReadmittedInTheSameOutput()
    {
        // A/B/C initially occupy 1/1/2 blocks. At the next decode step A needs
        // a second block, so the latest sequence C is preempted and frees two.
        // A consumes one; the other must not immediately re-admit C because the
        // engine releases every PreemptedRequestId after executing this output.
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 32,
            MaxNumRunningSequences = 3,
            MaxPrefillChunkSize = 8,
            SoloPrefillChunkSize = 32,
            NumBlocks = 4,
            BlockSize = BlockSize,
            EnablePrefixCaching = false,
            DecodeQuantumTokens = 1,
        };
        var pool = NewPool(cfg.NumBlocks);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance);
        var a = NewSequence("a", promptLen: 8, maxNew: 8);
        var b = NewSequence("b", promptLen: 7, maxNew: 8);
        var c = NewSequence("c", promptLen: 16, maxNew: 8);
        sched.Submit(a);
        sched.Submit(b);
        sched.Submit(c);

        var initial = sched.Schedule();
        Assert.Equal(3, initial.ScheduledWork.Count);
        foreach (var work in initial.ScheduledWork)
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
        Assert.Equal(0, pool.NumFreeBlocks);

        var pressured = sched.Schedule();

        Assert.Equal(new[] { c.RequestId }, pressured.PreemptedRequestIds);
        Assert.DoesNotContain(
            pressured.ScheduledWork,
            work => ReferenceEquals(work.Sequence, c));
        Assert.Equal(SequenceStatus.Preempted, c.Status);
        Assert.Equal(1, sched.WaitingCount);
        Assert.Equal(2, sched.RunningCount);
        Assert.Equal(1, pool.NumFreeBlocks);
    }

    [Fact]
    public async Task Engine_DriveOneSequence_ProducesTokens()
    {
        var model = new StubModel("fp-x", peakToken: 7);
        using var engine = new InferenceEngine(model, SmallConfig(), NullLogger.Instance);

        var seq = NewSequence("r0", promptLen: 10, maxNew: 5);
        var handle = engine.SubmitRequest(seq);

        var tokens = ReadAll(handle, timeoutMs: 5000);
        Assert.True(tokens.Count > 0);
        // The stub model always picks token 7, so the output should contain 7s
        // (until EOS or max).
        Assert.Contains(7, tokens);

        var completion = await handle.Completion;
        Assert.True(completion.OutputTokenCount > 0);
    }

    [Fact]
    public async Task Engine_DuplicateRunningRequestId_IsRejectedWithoutOrphaningOriginalHandle()
    {
        using var forwardEntered = new ManualResetEventSlim();
        using var releaseForward = new ManualResetEventSlim();
        var model = new StubModel(
            "fp-duplicate-id",
            peakToken: 7,
            forwardEntered: forwardEntered,
            releaseForward: releaseForward);
        using var engine = new InferenceEngine(model, SmallConfig(), NullLogger.Instance);

        var original = engine.SubmitRequest(
            NewSequence("duplicate-id", promptLen: 4, maxNew: 2));
        try
        {
            Assert.True(
                forwardEntered.Wait(TimeSpan.FromSeconds(5)),
                "Original request never reached model execution.");

            var error = Assert.Throws<InvalidOperationException>(() =>
                engine.SubmitRequest(
                    NewSequence("duplicate-id", promptLen: 5, maxNew: 2)));

            Assert.Contains("already submitted", error.Message, StringComparison.Ordinal);
            Assert.False(original.Completion.IsCompleted);
            Assert.Equal(1, engine.TotalSubmitted);
        }
        finally
        {
            releaseForward.Set();
        }

        var completion = await original.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(SequenceStatus.FinishedLengthCapped, completion.Status);
        Assert.Equal(2, completion.OutputTokenCount);
    }

    [Fact]
    public async Task Engine_ParallelSequences_AllComplete()
    {
        var model = new StubModel("fp-par", peakToken: 7);
        using var engine = new InferenceEngine(model, SmallConfig(), NullLogger.Instance);

        var handles = new List<InferenceRequestHandle>();
        for (int i = 0; i < 4; i++)
        {
            var seq = NewSequence($"r{i}", promptLen: 6 + i, maxNew: 4);
            handles.Add(engine.SubmitRequest(seq));
        }

        foreach (var h in handles)
        {
            var completion = await h.Completion;
            Assert.True(completion.OutputTokenCount > 0,
                $"Sequence {h.RequestId} produced no tokens.");
        }
    }

    /// <summary>
    /// A model that emits the same token forever used to run to MaxTokens, which on a
    /// phone whose reply limit the user raised is hundreds of thousands of tokens of
    /// the same phrase. The guard ends it at the first provable loop and says so.
    /// </summary>
    [Fact]
    public async Task Engine_StopsARunawayLoopBeforeMaxTokens_AndSaysWhy()
    {
        var model = new StubModel("fp-loop", peakToken: 5);
        // A pool of 512 slots: room for the 400 tokens the request asks for, so the
        // guard -- not the pool -- is what ends the run, at 128.
        var config = new SchedulerConfig
        {
            MaxNumBatchedTokens = 256,
            MaxNumRunningSequences = 8,
            MaxPrefillChunkSize = 64,
            NumBlocks = 64,
            BlockSize = BlockSize,
            EnablePrefixCaching = true,
            DecodeQuantumTokens = BlockSize,
        };
        using var engine = new InferenceEngine(model, config, NullLogger.Instance);
        var seq = NewSequence("loop", promptLen: 4, maxNew: 400);
        var handle = engine.SubmitRequest(seq);

        var completion = await handle.Completion;
        Assert.Equal(SequenceStatus.FinishedStopped, completion.Status);
        Assert.Equal(RepetitionGuard.FinishReason, completion.FinishReason);
        Assert.Equal(RepetitionGuard.MinSpan, completion.OutputTokenCount);
        Assert.Equal(RepetitionGuard.MinSpan, seq.OutputTokens.Count);
        Assert.All(seq.OutputTokens, token => Assert.Equal(5, token));
    }

    [Fact]
    public async Task Engine_RespectsMaxTokens()
    {
        var model = new StubModel("fp-cap", peakToken: 5);
        using var engine = new InferenceEngine(model, SmallConfig(), NullLogger.Instance);
        var seq = NewSequence("r0", promptLen: 4, maxNew: 3);
        var handle = engine.SubmitRequest(seq);

        var completion = await handle.Completion;
        Assert.Equal(3, completion.OutputTokenCount);
        Assert.Equal(SequenceStatus.FinishedLengthCapped, completion.Status);
    }

    [Fact]
    public async Task Engine_StopsOnEos()
    {
        var model = new StubModel("fp-eos", peakToken: 0); // 0 is EOS
        model.SetEos(0);
        using var engine = new InferenceEngine(model, SmallConfig(), NullLogger.Instance);
        var seq = NewSequence("r0", promptLen: 4, maxNew: 10);
        var handle = engine.SubmitRequest(seq);

        var completion = await handle.Completion;
        Assert.Equal(SequenceStatus.FinishedStopped, completion.Status);
        Assert.Equal("eos", completion.FinishReason);
    }

    [Fact]
    public void Executor_RecurrentOwnerSwap_PreservesFullCheckpoints_AndRefreshesPartialTail()
    {
        var model = new RecurrentStubModel("fp-recurrent-swap", peakToken: 3);
        var cfg = RecurrentConfig();
        var pool = NewPool(numBlocks: cfg.NumBlocks);
        var sched = new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance,
            requiresPerBlockCapture: true);
        var executor = new BatchExecutor(model, pool, sched, NullLogger.Instance);
        executor.InitializeRadixCache(cfg);

        var owner = NewSequence("owner", promptLen: 5 * BlockSize + 5, maxNew: 8);
        sched.Submit(owner);
        for (int i = 0; i < 3; i++)
        {
            var step = sched.Schedule();
            var result = executor.ExecuteStep(step);
            Assert.Single(result);
            Assert.Same(owner, result[0].Sequence);
        }
        Assert.Equal(new[] { 4 * BlockSize, BlockSize, 5 }, model.ForwardChunkSizes);
        Assert.Equal(5, model.ExtractCalls.Count); // one call per newly-full block

        var newcomer = NewSequence("newcomer", promptLen: BlockSize, maxNew: 1);
        sched.Submit(newcomer);
        var swapStep = sched.Schedule();
        var swapResult = executor.ExecuteStep(swapStep);

        Assert.Single(swapResult);
        Assert.Same(newcomer, swapResult[0].Sequence);
        // Owner swap extracts only the live partial tail (40..45); the five
        // previously-captured full checkpoints are not overwritten.  The final
        // call is newcomer's own newly-full block capture.
        Assert.Equal(
            new[] { (5 * BlockSize, 5), (0, BlockSize) },
            model.ExtractCalls.Skip(5).ToArray());
    }

    [Fact]
    public void Executor_OwnerSwap_OutgoingOwnerSamplesFromItsOwnLogits()
    {
        // A step that forwards one sequence alone lets it borrow the model's
        // reusable logits buffer. When a newcomer takes ownership before the
        // owner samples again, the newcomer's Forward rewrites that buffer; the
        // owner then used to draw its next token from the newcomer's logits (on
        // Nemotron-H: the first request of a concurrent burst answered with
        // nothing, or with another prompt's content).
        var model = new SharedLogitsStubModel("fp-shared-logits");
        var pool = NewPool(numBlocks: 16);
        var sched = new ContinuousBatchScheduler(SmallConfig(), pool, NullLogger.Instance);
        var executor = new BatchExecutor(model, pool, sched, NullLogger.Instance);

        var owner = NewSequenceFromTokens("owner", new[] { 1, 2, 3 }, maxNew: 2);
        sched.Submit(owner);
        var first = executor.ExecuteStep(sched.Schedule());
        Assert.Same(owner, Assert.Single(first).Sequence); // owner prefilled alone

        var newcomer = NewSequenceFromTokens("newcomer", new[] { 9, 10, 11 }, maxNew: 2);
        sched.Submit(newcomer);
        for (int i = 0; i < 8 && owner.OutputTokens.Count == 0; i++)
        {
            foreach (var r in executor.ExecuteStep(sched.Schedule()))
                Assert.Null(r.Error);
        }

        Assert.True(model.ForwardedSequences.Contains(11), "the newcomer never forwarded before the owner sampled");
        Assert.NotEmpty(owner.OutputTokens);
        Assert.Equal(4, owner.OutputTokens[0]); // peak of the owner's own prompt (last token + 1)
    }

    [Fact]
    public void TrimComputedToTotalTokens_RestoresInvariantAfterTailTruncation()
    {
        // Mirrors what the engine does after a mid-batch speculative stop:
        // the step advanced the committed count over the whole forwarded
        // batch, then the output tail was truncated, leaving the committed
        // count ahead of the token list.
        var seq = NewSequence("r0", promptLen: BlockSize, maxNew: 64);
        var pool = NewPool(numBlocks: 4);
        var blocks = pool.AllocateNew(3);
        foreach (var b in blocks) seq.BlockTable.AppendBlock(b);

        seq.AdvanceComputedTokens(BlockSize);          // prompt committed (block 0 full)
        for (int i = 0; i < 4; i++) seq.AppendOutputToken(200 + i);
        seq.AdvanceComputedTokens(4);                  // speculative batch: computed=12, total=12

        // Engine truncates the output tail to a single surviving token.
        seq.OutputTokens.RemoveRange(seq.OutputTokens.Count - 3, 3); // total=9, computed=12
        Assert.True(seq.NumComputedTokens > seq.NumTotalTokens);

        seq.TrimComputedToTotalTokens();
        Assert.Equal(seq.NumTotalTokens, seq.NumComputedTokens);
    }

    [Fact]
    public void NotifyStop_AfterMidBatchSpeculativeStop_DoesNotThrow()
    {
        // Regression for the --mtp-spec crash: a speculative step advances
        // NumComputedTokens past a generated block boundary, then a mid-batch
        // EOS truncates the output tail so NumComputedTokens > NumTotalTokens.
        // FinishSequence -> CacheFullBlocksForSequence used to index TokenAt()
        // past the end of the (shortened) token list and throw
        // ArgumentOutOfRangeException(pos). This drives the scheduler's
        // defense-in-depth clamp WITHOUT the engine's trim to prove the
        // finish path is crash-safe on its own.
        var pool = NewPool(numBlocks: 8);
        var sched = NewScheduler(pool, "fp");

        var seq = NewSequence("r0", promptLen: BlockSize, maxNew: 64); // prompt fills block 0
        var blocks = pool.AllocateNew(3);                              // 24-token capacity
        foreach (var b in blocks) seq.BlockTable.AppendBlock(b);

        seq.AdvanceComputedTokens(BlockSize);          // prompt committed: computed=8, total=8
        for (int i = 0; i < 6; i++) seq.AppendOutputToken(100 + i);
        seq.AdvanceComputedTokens(6);                  // decode to position 14

        // Speculative step forwards [sampled, d1, d2, d3] (all 3 drafts
        // accepted): 4 output tokens appended, committed count advanced 4 ->
        // crosses the block-1 boundary at 16.
        for (int i = 0; i < 4; i++) seq.AppendOutputToken(200 + i);
        seq.AdvanceComputedTokens(4);                  // computed=18, total=18

        // The sampled (first) token was EOS: keep only it, drop the 3 drafts.
        seq.OutputTokens.RemoveRange(seq.OutputTokens.Count - 3, 3); // total=15, computed=18
        Assert.True(seq.NumComputedTokens > seq.NumTotalTokens);

        var output = new SchedulerOutput();
        var ex = Record.Exception(
            () => sched.NotifyStop(seq, SequenceStatus.FinishedStopped, "eos", output));
        Assert.Null(ex);
        Assert.Contains("r0", output.FinishedRequestIds);
        Assert.True(seq.Status.IsFinished());
    }

    [Fact]
    public void SequenceState_CopiesCacheBreakpoints_SoLaterCallerEditsCannotDrift()
    {
        var supplied = new List<int> { 2 * BlockSize };
        var seq = new SequenceState(
            "copy", Enumerable.Range(1, 4 * BlockSize).ToList(), maxNewTokens: 1,
            BlockSize, SamplingConfig.Default, cacheBreakpoints: supplied);

        // The pipeline hands over the same List it edited while truncating; a
        // later edit must not move the limit the scheduler already read.
        supplied.Clear();
        supplied.Add(99 * BlockSize);

        Assert.Equal(2 * BlockSize, seq.CacheBreakpointLimit);
        Assert.Equal(new[] { 2 * BlockSize }, seq.CacheBreakpoints);
    }

    // ----------------------- helpers -----------------------

    private static BlockPool NewPool(int numBlocks)
    {
        long blockBytes = 2L * NumLayers * NumKVHeads * BlockSize * HeadDim * sizeof(float);
        return new BlockPool(numBlocks, BlockSize, blockBytes);
    }

    private static ContinuousBatchScheduler NewScheduler(
        BlockPool pool,
        string fp,
        bool requiresPerBlockCapture = false)
    {
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 1024,
            MaxNumRunningSequences = 16,
            MaxPrefillChunkSize = 64,
            NumBlocks = pool.NumBlocks,
            BlockSize = BlockSize,
            EnablePrefixCaching = true,
            DecodeQuantumTokens = BlockSize,
        };
        return new ContinuousBatchScheduler(cfg, pool, NullLogger.Instance,
            requiresPerBlockCapture: requiresPerBlockCapture);
    }

    private static SchedulerConfig SmallConfig() => new()
    {
        MaxNumBatchedTokens = 256,
        MaxNumRunningSequences = 8,
        MaxPrefillChunkSize = 64,
        NumBlocks = 16,
        BlockSize = BlockSize,
        EnablePrefixCaching = true,
        DecodeQuantumTokens = BlockSize,
    };

    private static SchedulerConfig RecurrentConfig() => new()
    {
        MaxNumBatchedTokens = 4 * BlockSize,
        MaxNumRunningSequences = 8,
        MaxPrefillChunkSize = 4 * BlockSize,
        SoloPrefillChunkSize = 4 * BlockSize,
        NumBlocks = 32,
        BlockSize = BlockSize,
        EnablePrefixCaching = true,
        DecodeQuantumTokens = BlockSize,
    };

    private static SequenceState NewSequence(string id, int promptLen, int maxNew)
    {
        var tokens = Enumerable.Range(1, promptLen).ToList();
        return new SequenceState(id, tokens, maxNew, BlockSize, SamplingConfig.Default);
    }

    private static SequenceState NewSequenceFromTokens(string id, int[] tokens, int maxNew)
        => new(id, tokens.ToList(), maxNew, BlockSize, SamplingConfig.Default);

    private static List<int> ReadAll(InferenceRequestHandle handle, int timeoutMs)
    {
        var list = new List<int>();
        var deadline = DateTime.UtcNow.AddMilliseconds(timeoutMs);
        while (DateTime.UtcNow < deadline)
        {
            if (handle.Tokens.TryRead(out var t))
            {
                list.Add(t);
                continue;
            }
            if (handle.Completion.IsCompleted) break;
            handle.Tokens.WaitToReadAsync().AsTask().Wait(50);
        }
        return list;
    }

    /// <summary>
    /// Deterministic stub model used in the engine tests above. Returns logits
    /// that always peak at a configurable token id, supports the full
    /// KV-snapshot contract (so the executor can swap state between
    /// sequences), and exposes a no-op tokenizer that recognises a single EOS.
    /// </summary>
    private sealed class StubModel : IModelArchitecture
    {
        private readonly string _fp;
        private readonly int _peak;
        private byte[] _state = Array.Empty<byte>();
        private int _cacheSeqLen;
        private int _eos = -1;
        private readonly ManualResetEventSlim? _forwardEntered;
        private readonly ManualResetEventSlim? _releaseForward;

        public StubModel(
            string fingerprint,
            int peakToken,
            ManualResetEventSlim? forwardEntered = null,
            ManualResetEventSlim? releaseForward = null)
        {
            _fp = fingerprint;
            _peak = peakToken;
            _forwardEntered = forwardEntered;
            _releaseForward = releaseForward;
            Tokenizer = new StubTokenizer(VocabSize, this);
        }

        public ModelConfig Config { get; } = new ModelConfig { VocabSize = VocabSize };
        public ITokenizer Tokenizer { get; }
        public IMultimodalInjector MultimodalInjector => null;
        public IBackendExecutionPlan ExecutionPlan => null;
        public bool SupportsKVCacheTruncation => true;

        public void SetEos(int eosId) => _eos = eosId;
        public int CurrentSeqLen => _cacheSeqLen;

        public float[] Forward(int[] tokens)
        {
            _forwardEntered?.Set();
            if (_releaseForward != null
                && !_releaseForward.Wait(TimeSpan.FromSeconds(5)))
            {
                throw new TimeoutException("Test did not release the blocked model forward.");
            }

            // Pretend to write KV state for each input token.
            int newCount = _cacheSeqLen + tokens.Length;
            long needed = ComputeKVBlockByteSize(newCount);
            if (_state.Length < needed) Array.Resize(ref _state, (int)needed);
            for (int t = 0; t < tokens.Length; t++)
            {
                long start = ComputeKVBlockByteSize(_cacheSeqLen + t);
                long end = ComputeKVBlockByteSize(_cacheSeqLen + t + 1);
                byte v = (byte)(tokens[t] & 0xFF);
                for (long i = start; i < end; i++)
                    _state[i] = v;
            }
            _cacheSeqLen += tokens.Length;

            var logits = new float[VocabSize];
            logits[_peak] = 10.0f;
            return logits;
        }

        public void ResetKVCache() => _cacheSeqLen = 0;
        public void TruncateKVCache(int tokenCount) => _cacheSeqLen = Math.Min(_cacheSeqLen, tokenCount);
        public void Dispose() { }

        public bool SupportsKVStateSnapshot => true;
        public string KVStateFingerprint => _fp;

        public long ComputeKVBlockByteSize(int tokenCount)
            => 2L * NumLayers * NumKVHeads * tokenCount * HeadDim * sizeof(float);

        public bool TryExtractKVBlock(int startToken, int tokenCount, Span<byte> destination)
        {
            long expected = ComputeKVBlockByteSize(tokenCount);
            if (destination.Length != expected) return false;
            if (startToken < 0 || startToken + tokenCount > _cacheSeqLen) return false;
            long startByte = ComputeKVBlockByteSize(startToken);
            new ReadOnlySpan<byte>(_state, (int)startByte, (int)expected).CopyTo(destination);
            return true;
        }

        public bool TryInjectKVBlock(int destToken, int tokenCount, ReadOnlySpan<byte> source)
        {
            if (destToken != _cacheSeqLen) return false;
            long expected = ComputeKVBlockByteSize(tokenCount);
            if (source.Length != expected) return false;
            long needed = ComputeKVBlockByteSize(destToken + tokenCount);
            if (_state.Length < needed) Array.Resize(ref _state, (int)needed);
            long startByte = ComputeKVBlockByteSize(destToken);
            source.CopyTo(new Span<byte>(_state, (int)startByte, (int)expected));
            _cacheSeqLen = destToken + tokenCount;
            return true;
        }

        private sealed class StubTokenizer : ITokenizer
        {
            private readonly StubModel _owner;
            public StubTokenizer(int vocab, StubModel owner)
            {
                _owner = owner;
                Vocab = new string[vocab];
                for (int i = 0; i < vocab; i++) Vocab[i] = i.ToString();
            }
            public string[] Vocab { get; }
            public int BosTokenId => -1;
            public int[] EosTokenIds => _owner._eos >= 0 ? new[] { _owner._eos } : Array.Empty<int>();
            public int VocabSize => Vocab.Length;
            public List<int> Encode(string text, bool addSpecial = true) => new();
            public string Decode(List<int> ids) => string.Join(",", ids);
            public void AppendTokenBytes(int tokenId, List<byte> buffer)
            {
                foreach (var b in System.Text.Encoding.UTF8.GetBytes(tokenId.ToString()))
                    buffer.Add(b);
            }
            public bool IsEos(int tokenId) => _owner._eos == tokenId;
            public int LookupToken(string tokenStr) => -1;
        }
    }

    /// <summary>
    /// Snapshot stub whose Forward returns ONE reused logits buffer (as the real
    /// models do) peaking at the last input token + 1, so a sequence that samples
    /// from logits another sequence's Forward produced picks a detectably wrong token.
    /// </summary>
    private sealed class SharedLogitsStubModel : IModelArchitecture
    {
        private readonly string _fp;
        private readonly float[] _logits = new float[VocabSize];
        private readonly List<byte> _state = new();

        public SharedLogitsStubModel(string fingerprint)
        {
            _fp = fingerprint;
            Tokenizer = new SharedLogitsTokenizer();
        }

        /// <summary>Last input token of every Forward call, in order.</summary>
        public List<int> ForwardedSequences { get; } = new();
        public ModelConfig Config { get; } = new() { VocabSize = VocabSize };
        public ITokenizer Tokenizer { get; }
        public IMultimodalInjector MultimodalInjector => null;
        public IBackendExecutionPlan ExecutionPlan => null;
        public bool SupportsKVCacheTruncation => false;
        public bool SupportsKVStateSnapshot => true;
        public string KVStateFingerprint => _fp;

        public float[] Forward(int[] tokens)
        {
            foreach (int t in tokens)
                _state.Add((byte)t);
            int last = tokens[^1];
            ForwardedSequences.Add(last);
            Array.Clear(_logits);
            _logits[(last + 1) % VocabSize] = 10f;
            return _logits;
        }

        public void ResetKVCache() => _state.Clear();
        public void TruncateKVCache(int tokenCount) => throw new NotSupportedException();
        public void Dispose() { }
        public long ComputeKVBlockByteSize(int tokenCount) => tokenCount;

        public bool TryExtractKVBlock(int startToken, int tokenCount, Span<byte> destination)
        {
            if (destination.Length != tokenCount || startToken + tokenCount > _state.Count) return false;
            for (int i = 0; i < tokenCount; i++) destination[i] = _state[startToken + i];
            return true;
        }

        public bool TryInjectKVBlock(int destToken, int tokenCount, ReadOnlySpan<byte> source)
        {
            if (destToken != _state.Count || source.Length != tokenCount) return false;
            foreach (byte b in source) _state.Add(b);
            return true;
        }

        private sealed class SharedLogitsTokenizer : ITokenizer
        {
            public string[] Vocab { get; } = Enumerable.Range(0, ContinuousBatchSchedulerTests.VocabSize).Select(i => i.ToString()).ToArray();
            public int BosTokenId => -1;
            public int[] EosTokenIds => Array.Empty<int>();
            public int VocabSize => Vocab.Length;
            public List<int> Encode(string text, bool addSpecial = true) => new();
            public string Decode(List<int> ids) => string.Join(",", ids);
            public void AppendTokenBytes(int tokenId, List<byte> buffer) { }
            public bool IsEos(int tokenId) => false;
            public int LookupToken(string tokenStr) => -1;
        }
    }

    /// <summary>
    /// Snapshot model whose attention bytes are per-token but whose recurrent
    /// payload is one running-state position.  A large Forward therefore writes
    /// the same final recurrent position into every block extracted afterwards,
    /// reproducing the hybrid Qwen/Nemotron checkpoint constraint cheaply.
    /// </summary>
    private sealed class RecurrentStubModel : IModelArchitecture, IPageOnlyPrefixCacheModel
    {
        // A recurrent page family: host-slab pages restorable only where a forward ended.
        public PrefixCacheCapabilities GetPrefixCacheCapabilities() => new()
        {
            Class = FamilyClass.R,
            NamespaceFingerprint = KVStateFingerprint,
            EndState = EndStateSupport.None,
            PrimaryResident = true,
            Truncation = TruncationKind.None,
            Pages = PageSupport.A1HostSlab,
            PagesNeedStateAtEnd = true,
        };

        public long QuerySpareBytes(ResourceClass cls) => -1;

        private readonly string _fp;
        private readonly int _peak;
        private byte[] _tokenState = Array.Empty<byte>();
        private int _cacheSeqLen;
        private int _recurrentPosition;

        public RecurrentStubModel(string fingerprint, int peakToken)
        {
            _fp = fingerprint;
            _peak = peakToken;
            Tokenizer = new RecurrentStubTokenizer(VocabSize);
        }

        public List<int> ForwardChunkSizes { get; } = new();
        public List<(int StartToken, int TokenCount)> ExtractCalls { get; } = new();
        public ModelConfig Config { get; } = new() { VocabSize = VocabSize };
        public ITokenizer Tokenizer { get; }
        public IMultimodalInjector MultimodalInjector => null;
        public IBackendExecutionPlan ExecutionPlan => null;
        public bool SupportsKVCacheTruncation => false;
        public bool SupportsKVStateSnapshot => true;
        public bool RequiresPerBlockCapture => true;
        public string KVStateFingerprint => _fp;

        public float[] Forward(int[] tokens)
        {
            if (_recurrentPosition != _cacheSeqLen)
            {
                throw new InvalidOperationException(
                    $"Recurrent state is at {_recurrentPosition}, attention cache is at {_cacheSeqLen}.");
            }

            ForwardChunkSizes.Add(tokens.Length);
            int needed = _cacheSeqLen + tokens.Length;
            if (_tokenState.Length < needed)
                Array.Resize(ref _tokenState, needed);
            for (int i = 0; i < tokens.Length; i++)
                _tokenState[_cacheSeqLen + i] = (byte)(tokens[i] & 0xFF);
            _cacheSeqLen = needed;
            _recurrentPosition = needed;

            var logits = new float[VocabSize];
            logits[_peak] = 10.0f;
            return logits;
        }

        public void ResetKVCache()
        {
            _cacheSeqLen = 0;
            _recurrentPosition = 0;
        }

        public void TruncateKVCache(int tokenCount) => throw new NotSupportedException();
        public void Dispose() { }

        public long ComputeKVBlockByteSize(int tokenCount)
            => tokenCount + sizeof(int);

        public bool TryExtractKVBlock(int startToken, int tokenCount, Span<byte> destination)
        {
            ExtractCalls.Add((startToken, tokenCount));
            if (destination.Length != ComputeKVBlockByteSize(tokenCount)) return false;
            if (startToken < 0 || startToken + tokenCount > _cacheSeqLen) return false;

            _tokenState.AsSpan(startToken, tokenCount).CopyTo(destination);
            BitConverter.TryWriteBytes(destination[tokenCount..], _recurrentPosition);
            return true;
        }

        public bool TryInjectKVBlock(int destToken, int tokenCount, ReadOnlySpan<byte> source)
        {
            if (destToken != _cacheSeqLen) return false;
            if (source.Length != ComputeKVBlockByteSize(tokenCount)) return false;

            int needed = destToken + tokenCount;
            if (_tokenState.Length < needed)
                Array.Resize(ref _tokenState, needed);
            source[..tokenCount].CopyTo(_tokenState.AsSpan(destToken, tokenCount));
            _cacheSeqLen = needed;
            _recurrentPosition = BitConverter.ToInt32(source[tokenCount..]);
            return true;
        }

        private sealed class RecurrentStubTokenizer : ITokenizer
        {
            public RecurrentStubTokenizer(int vocab)
            {
                Vocab = Enumerable.Range(0, vocab).Select(i => i.ToString()).ToArray();
            }

            public string[] Vocab { get; }
            public int BosTokenId => -1;
            public int[] EosTokenIds => Array.Empty<int>();
            public int VocabSize => Vocab.Length;
            public List<int> Encode(string text, bool addSpecial = true) => new();
            public string Decode(List<int> ids) => string.Join(",", ids);
            public void AppendTokenBytes(int tokenId, List<byte> buffer) { }
            public bool IsEos(int tokenId) => false;
            public int LookupToken(string tokenStr) => -1;
        }
    }
}
