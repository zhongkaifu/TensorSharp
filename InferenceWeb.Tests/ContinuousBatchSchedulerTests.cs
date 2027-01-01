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

    /// <summary>The prompt-order tests' configuration: 32 tokens a step, a chosen 8 a prompt beside decodes.</summary>
    private static SchedulerConfig PromptOrderConfig(int batched = 32, int mixedBudget = 0, int places = 4) => new()
    {
        MaxNumBatchedTokens = batched,
        MaxNumRunningSequences = places,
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

    /// <summary>The prompt work of the next steps, each computed as the executor would.</summary>
    private static List<(string Id, int Tokens)[]> NextSteps(ContinuousBatchScheduler sched, int steps)
        => Enumerable.Range(0, steps).Select(_ =>
        {
            var step = sched.Schedule();
            var prompts = PromptWorkOf(step);
            Advance(step);
            return prompts;
        }).ToList();

    [Fact]
    public void Scheduler_PromptsThatArriveTogetherEndOneAfterAnother()
    {
        // Long prompts that arrive together are the shape of parallel research/document requests. The steps are as long as an
        // even share would make them, all 32 tokens while it had no answer to run, but the prompts take them one after another.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        foreach (string id in new[] { "a", "b", "c", "d" }) sched.Submit(NewSequence(id, promptLen: 64, maxNew: 64));
        Assert.Equal(new[] { ("a", 32) }, NextSteps(sched, 1)[0]);
        // The others hold no blocks before their turn.
        Assert.Equal(3, sched.WaitingCount);
        Assert.Equal(new[]
        {
            new[] { ("a", 32) },
            // "a" decodes from here on. An even share would have no answer yet, so the steps are the prompts' but for its token.
            new[] { ("b", 31) },
            new[] { ("b", 31) },
            new[] { ("b", 2), ("c", 29) },
            new[] { ("c", 30) },
            new[] { ("c", 5), ("d", 25) },
            new[] { ("d", 29) },
            new[] { ("d", 10) },
        }, NextSteps(sched, 8));
    }

    [Fact]
    public void Scheduler_AStepEndsAsManyPromptsAsItCan()
    {
        // Short prompts that arrive together share one step, whatever a longer one before them in the queue still needs. That
        // one gets the rest of the step an even share would have made of it next, beside the first answers, and from then on
        // its 8 tokens a step.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        sched.Submit(NewSequence("long", promptLen: 200, maxNew: 4));
        foreach (string id in new[] { "a", "b", "c" }) sched.Submit(NewSequence(id, promptLen: 10, maxNew: 64));
        Assert.Equal(new[] { new[] { ("a", 10), ("b", 10), ("c", 10) }, new[] { ("long", 29) }, new[] { ("long", 8) }, new[] { ("long", 8) } },
            NextSteps(sched, 4));
    }

    [Fact]
    public void Scheduler_ThePromptWithTheLeastLeftGoesFirst()
    {
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        sched.Submit(NewSequence("long", promptLen: 100, maxNew: 64));
        sched.Submit(NewSequence("short", promptLen: 12, maxNew: 64));
        sched.Submit(NewSequence("middle", promptLen: 30, maxNew: 64));
        Assert.Equal(new[] { new[] { ("short", 12) }, new[] { ("middle", 30), ("long", 1) }, new[] { ("long", 16) } }, NextSteps(sched, 3));
        // A prompt that arrives later and is shorter than what is left of the long one goes before it.
        sched.Submit(NewSequence("later", promptLen: 9, maxNew: 64));
        Assert.Equal(new[] { ("later", 9), ("long", 14) }, NextSteps(sched, 1)[0]);
    }

    [Fact]
    public void Scheduler_StepsBesideARunningAnswerAreAsLongAsAnEvenShareMakesThem()
    {
        // A running answer waits for the whole step: three prompts beside it add 8 tokens each, whoever takes them, until an
        // even share would have ended them all (6 steps). "a" and "b" end before that, and none later.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 4, maxNew: 64));
        Advance(sched.Schedule());
        foreach (string id in new[] { "a", "b", "c" }) sched.Submit(NewSequence(id, promptLen: 48, maxNew: 64));
        Assert.Equal(new[]
        {
            new[] { ("a", 24) }, new[] { ("a", 24) }, new[] { ("b", 24) },
            new[] { ("b", 24) }, new[] { ("c", 24) }, new[] { ("c", 24) }, Array.Empty<(string, int)>(),
        }, NextSteps(sched, 7));
    }

    [Fact]
    public void Scheduler_AnAnswerOfAHigherPriorityIsNotHeldByThePromptsItOutranks()
    {
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(batched: 128), NewPool(256), NullLogger.Instance);
        var urgent = NewSequence("urgent", promptLen: 100, maxNew: 64);
        urgent.Priority = 1;
        sched.Submit(NewSequence("waiting", promptLen: 60, maxNew: 4));
        sched.Submit(urgent);
        // As beside any running answer: 8 tokens for each of the two prompts an even share would still be computing.
        Assert.Equal(new[] { new[] { ("urgent", 100) }, new[] { ("waiting", 16) } }, NextSteps(sched, 2));
    }

    [Fact]
    public void Scheduler_ARequestThatWaitsForRoomMakesNoStepLonger()
    {
        // The pool holds one more prompt beside the running answer. The second one waits for room, and adds nothing to the
        // steps the running answer waits for.
        SchedulerConfig cfg = PromptOrderConfig();
        var sched = new ContinuousBatchScheduler(cfg, NewPool(9), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 4, maxNew: 8));
        Advance(sched.Schedule());
        foreach (string id in new[] { "a", "b" }) sched.Submit(NewSequence(id, promptLen: 6 * BlockSize, maxNew: 4));
        Assert.Equal(new[] { new[] { ("a", 8) }, new[] { ("a", 8) } }, NextSteps(sched, 2));
        Assert.Equal(1, sched.WaitingCount);
    }

    /// <summary>
    /// The even share is the reference: every prompt in flight gets as many tokens of a step as the others, 8 each beside an
    /// answer. Prompts of any lengths that arrive together are answered no later than there by more than a step (where the
    /// last tokens of one fall just past an even share's step), most of them earlier. A step takes the time of its prompt
    /// tokens and of 24 more.
    /// </summary>
    [Fact]
    public void Scheduler_NoPromptEndsLaterThanInAnEvenShare()
    {
        var random = new Random(7);
        SchedulerConfig cfg = PromptOrderConfig(batched: 256, places: 8);
        int earlier = 0, prompts = 0;
        for (int round = 0; round < 300; round++)
        {
            int[] lengths = Enumerable.Range(0, random.Next(2, 9)).Select(_ => (int)Math.Pow(10, 0.7 + 2.3 * random.NextDouble())).ToArray();
            var sched = new ContinuousBatchScheduler(cfg, NewPool(4096), NullLogger.Instance);
            var sequences = lengths.Select((length, i) => NewSequence($"p{i}", length, maxNew: 4096)).ToArray();
            foreach (var sequence in sequences) sched.Submit(sequence);
            int[] ends = new int[lengths.Length], even = EvenShareEnds(lengths, cfg);
            for (int time = 0, steps = 0; ends.Contains(0);)
            {
                Assert.True(++steps < 1000, $"round {round}: no end");
                var step = sched.Schedule();
                Advance(step);
                time += 24 + PromptWorkOf(step).Sum(work => work.Tokens);
                for (int i = 0; i < ends.Length; i++)
                    if (ends[i] == 0 && sequences[i].NumComputedTokens >= lengths[i]) ends[i] = time;
            }
            for (int i = 0; i < ends.Length; i++)
                Assert.True(ends[i] <= even[i] + cfg.MaxNumBatchedTokens,
                    $"round {round}, prompts of {string.Join(", ", lengths)}: prompt {i} ends at {ends[i]}, in an even share at {even[i]}");
            earlier += ends.Zip(even).Count(end => end.First < end.Second);
            prompts += ends.Length;
        }
        Assert.InRange(earlier, prompts / 2, prompts);
    }

    /// <summary>When an even share ends prompts of these <paramref name="lengths"/> that arrive together, their answers running
    /// on.</summary>
    private static int[] EvenShareEnds(int[] lengths, SchedulerConfig cfg)
    {
        int[] left = lengths.ToArray(), ends = new int[lengths.Length];
        for (int time = 0; ends.Contains(0);)
        {
            int budget = ends.Any(end => end > 0) ? left.Sum(tokens => Math.Min(cfg.MaxPrefillChunkSize, tokens)) : cfg.MaxNumBatchedTokens;
            budget = Math.Min(budget, left.Sum());
            time += 24 + budget;
            while (budget > 0)
            {
                int part = Math.Max(1, budget / left.Count(tokens => tokens > 0));
                for (int i = 0; i < left.Length; i++)
                {
                    int tokens = Math.Min(Math.Min(part, left[i]), budget);
                    left[i] -= tokens;
                    budget -= tokens;
                }
            }
            for (int i = 0; i < left.Length; i++)
                if (left[i] == 0 && ends[i] == 0) ends[i] = time;
        }
        return ends;
    }

    [Fact]
    public void Scheduler_PromptsAboutEquallyLongDoNotStopEachOther()
    {
        // Four prompts of one length, give or take a token. The shortest goes first, though it arrived last, and each keeps its
        // place to its end, however many tokens it passes the others over by.
        var sched = new ContinuousBatchScheduler(PromptOrderConfig(), NewPool(256), NullLogger.Instance);
        foreach (var (id, length) in new[] { ("first", 103), ("b", 101), ("c", 102), ("shortest", 100) })
            sched.Submit(NewSequence(id, promptLen: length, maxNew: 64));
        var steps = NextSteps(sched, 14);
        Assert.All(steps.Take(3), step => Assert.Equal(new[] { ("shortest", 32) }, step));
        // A step that ends a prompt with no answer running takes no part of one it cannot end, which would hold the token back.
        Assert.Equal(new[] { ("shortest", 4) }, steps[3]);
        Assert.Equal(new[] { "b", "b", "b", "b", "c", "c", "c", "c", "first", "first", "first", "first" },
            steps.Skip(4).SelectMany(step => step.Select(work => work.Id)).Distinct().SelectMany(id => Enumerable.Repeat(id, 4)));
    }

    /// <summary>
    /// A stream of short prompts passes a long one over no longer than it would have been in flight in an even share of the
    /// steps between the four requests that have a place: then it goes first. Without a decode in flight and beside one alike.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Scheduler_ShorterArrivalsDelayALongPromptNoMoreThanAnEvenShareWould(bool besideADecode)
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
        // Four in flight: 60 tokens for each of the others before an even share ends the long one, and then its own turn.
        Assert.InRange(passed, 60, 3 * 60 + 60 + cfg.MaxNumBatchedTokens);
    }

    /// <summary>The configuration a server has with nothing chosen: prompts and answers take turns.</summary>
    private static SchedulerConfig TurnsConfig(int blocks = 8192) => new()
    {
        SoloPrefillChunkSize = 4096, NumBlocks = blocks, BlockSize = BlockSize, EnablePrefixCaching = false, DecodeQuantumTokens = 1,
    };

    /// <summary>A step on a device whose prompt steps take <paramref name="fixedMs"/> and <paramref name="rowMs"/> a row and whose
    /// answers' steps take <paramref name="answersMs"/>: computed, and its time noted as the engine does.</summary>
    private static (SchedulerOutput Step, double Milliseconds) TimedStep(ContinuousBatchScheduler sched, double fixedMs, double rowMs, double answersMs)
    {
        var step = sched.Schedule();
        int rows = step.ScheduledWork.Where(work => work.IsPrefill).Sum(work => work.NumScheduledTokens);
        double ms = (rows > 0 ? fixedMs + rowMs * rows : 0) + (step.ScheduledWork.Exists(work => !work.IsPrefill) ? answersMs : 0);
        Advance(step);
        sched.NoteStepTime(step, ms);
        return (step, ms);
    }

    /// <summary>The prompt work of the next step that has any, those of the answers alone before it done (<see cref="TimedStep"/>).</summary>
    private static (string Id, int Tokens)[] NextPrompts(ContinuousBatchScheduler sched, double fixedMs = 38, double rowMs = 0.305)
    {
        for (int steps = 0; ; steps++)
        {
            Assert.True(steps < 1000, "the prompts get no turn");
            if (PromptWorkOf(TimedStep(sched, fixedMs, rowMs, 20).Step) is { Length: > 0 } work) return work;
        }
    }

    /// <summary>
    /// Beside a running answer a long prompt is computed in steps of its own, sized for a third of a second from what the steps
    /// before cost, and after each the answer has half as long for itself: it gets a third of the time, and no pause of its is
    /// longer than one such step.
    /// </summary>
    [Fact]
    public void Scheduler_PromptsAndRunningAnswersTakeTurns()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        var prompt = NewSequence("long", promptLen: 12_000, maxNew: 4);
        sched.Submit(prompt);
        var units = new List<int>();
        double prompts = 0, answers = 0;
        while (prompt.NumComputedTokens < 12_000)
        {
            Assert.True(units.Count < 100 && answers < 60_000, "the prompt does not end");
            var (step, ms) = TimedStep(sched, 38, 0.305, 20);
            var work = Assert.Single(step.ScheduledWork);
            if (work.IsPrefill)
            {
                units.Add(work.NumScheduledTokens);
                prompts += ms;
                Assert.InRange(ms, 0, 1.3 * ContinuousBatchScheduler.PromptStepMilliseconds);
            }
            else answers += ms;
        }
        // The first unit is sized from a 40-token step, which was mostly fixed cost; the next ones know the two apart.
        Assert.Equal(256, units[0]);
        Assert.All(units.Skip(1).SkipLast(1), rows => Assert.Equal(1024, rows));
        Assert.InRange(answers / (answers + prompts), 0.28, 0.36);
    }

    /// <summary>Somebody in a live conversation may finish speaking at any time, and the reply waits for the step that runs then. A lone prompt's
    /// steps are as short as beside an answer; once the conversation is over they are whole again.</summary>
    [Fact]
    public void Scheduler_NoStepIsLongWhileSomebodyIsInConversation()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance) { KeepsStepsShort = true };
        // Nothing has told what a step costs yet.
        sched.Submit(NewSequence("first", promptLen: 40, maxNew: 1));
        TimedStep(sched, 38, 0.305, 20);
        Assert.True(sched.Abort("first"));
        var both = new[] { NewSequence("a", promptLen: 6_000, maxNew: 1), NewSequence("b", promptLen: 6_000, maxNew: 1) };
        foreach (SequenceState prompt in both) sched.Submit(prompt);
        // To their last tokens.
        for (int step = 0; Array.Exists(both, prompt => prompt.NumComputedTokens < 6_000); step++)
        {
            Assert.True(step < 100, "the prompts do not end");
            Assert.InRange(TimedStep(sched, 38, 0.305, 20).Milliseconds, 1, 1.3 * ContinuousBatchScheduler.LivePromptStepMilliseconds);
        }
        foreach (SequenceState prompt in both) sched.Abort(prompt.RequestId);
        sched.KeepsStepsShort = false;
        sched.Submit(NewSequence("c", promptLen: 6_000, maxNew: 1));
        sched.Submit(NewSequence("d", promptLen: 6_000, maxNew: 1));
        Assert.InRange(TimedStep(sched, 38, 0.305, 20).Milliseconds, 1_000, 1_400);
    }

    /// <summary>So they are on a laptop, where the smallest step of other times takes more than half a second.</summary>
    [Fact]
    public void Scheduler_StepsAreSmallerThanAChunkWhereAChunkIsLong()
    {
        const double Fixed = 85, PerRow = 1.8;
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance) { KeepsStepsShort = true };
        foreach (int tokens in new[] { 40, 120 })
        {
            sched.Submit(NewSequence("first" + tokens, promptLen: tokens, maxNew: 1));
            TimedStep(sched, Fixed, PerRow, 62);
            Assert.True(sched.Abort("first" + tokens));
        }
        var prompt = NewSequence("a", promptLen: 1_500, maxNew: 1);
        sched.Submit(prompt);
        for (int step = 0; prompt.NumComputedTokens < 1_500; step++)
        {
            Assert.True(step < 40, "the prompt does not end");
            Assert.InRange(TimedStep(sched, Fixed, PerRow, 62).Milliseconds, 1, 1.6 * ContinuousBatchScheduler.LivePromptStepMilliseconds);
        }
        // Once the conversation is over a step beside an answer is a chunk again.
        sched.KeepsStepsShort = false;
        sched.Submit(NewSequence("b", promptLen: 3_000, maxNew: 1));
        TimedStep(sched, Fixed, PerRow, 62);
        while (PromptWorkOf(TimedStep(sched, Fixed, PerRow, 62).Step) is not { Length: > 0 }) { }
        Assert.InRange(Enumerable.Range(0, 40).Select(_ => TimedStep(sched, Fixed, PerRow, 62)).Where(step => PromptWorkOf(step.Step).Length > 0).Max(step => step.Milliseconds), 500, 3_000);
    }

    /// <summary>The words a voice begins to speak with are waited for: no other prompt goes on until they are there, and then the two take turns.</summary>
    [Fact]
    public void Scheduler_NoPromptHoldsUpTheFirstWordsOfAnUrgentAnswer()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance) { KeepsStepsShort = true };
        sched.Submit(NewSequence("first", promptLen: 40, maxNew: 1));
        TimedStep(sched, 38, 0.305, 20);
        Assert.True(sched.Abort("first"));
        var prompt = NewSequence("long", promptLen: 12_000, maxNew: 4);
        sched.Submit(prompt);
        TimedStep(sched, 38, 0.305, 20);
        var voice = new SequenceState("voice", Enumerable.Range(0, 30).ToList(), 512, BlockSize, SamplingConfig.Greedy) { Priority = 1, UrgentTokens = 24 };
        sched.Submit(voice);
        int before = prompt.NumComputedTokens;
        Assert.Equal(new[] { ("voice", 30) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        while (voice.OutputTokens.Count < 24) Assert.Empty(PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        Assert.Equal(before, prompt.NumComputedTokens);
        // Then they take turns, of which the voice has most: the prompt has a ninth of the time.
        double prompts = 0, answers = 0;
        while (voice.OutputTokens.Count < 480)
        {
            var (step, ms) = TimedStep(sched, 38, 0.305, 20);
            if (PromptWorkOf(step) is not { Length: > 0 } work) answers += ms;
            else
            {
                Assert.Equal("long", Assert.Single(work).Id);
                Assert.InRange(ms, 1, 1.3 * ContinuousBatchScheduler.LivePromptStepMilliseconds);
                prompts += ms;
            }
        }
        Assert.InRange(prompts / (answers + prompts), 0.09, 0.14);
        // An ordinary answer waits its turn as ever.
        Assert.False(NewSequence("other", promptLen: 4, maxNew: 4).IsUrgent);
    }

    /// <summary>So are the next ones of a voice that is about to have nothing left to say.</summary>
    [Fact]
    public void Scheduler_NoPromptGoesOnWhileAVoiceRunsShort()
    {
        bool runsShort = false;
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance) { KeepsStepsShort = true };
        var voice = new SequenceState("voice", Enumerable.Range(0, 30).ToList(), 512, BlockSize, SamplingConfig.Greedy) { Priority = 1, IsWaitedFor = () => runsShort };
        sched.Submit(voice);
        TimedStep(sched, 38, 0.305, 20);
        var prompt = NewSequence("long", promptLen: 12_000, maxNew: 4);
        sched.Submit(prompt);
        int Prompts(int steps) => Enumerable.Range(0, steps).Count(_ => PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step).Length > 0);
        Assert.InRange(Prompts(100), 1, 20);
        runsShort = true;
        Assert.Equal(0, Prompts(ContinuousBatchScheduler.MostStepsWithoutOthers));
        // It does not stand still for good.
        Assert.Equal(1, Prompts(1));
        Assert.Equal(1, Prompts(ContinuousBatchScheduler.MostStepsWithoutOthers + 2));
        runsShort = false;
        Assert.InRange(Prompts(100), 1, 20);
        // It holds up nothing of its own rank.
        runsShort = true;
        sched.Submit(new SequenceState("other", Enumerable.Range(0, 30).ToList(), 4, BlockSize, SamplingConfig.Greedy) { Priority = 1 });
        Assert.Equal(1, Prompts(20));
    }

    /// <summary>Neither does an answer that it outranks: a step that carries two takes longer than one, on a laptop by half.</summary>
    [Fact]
    public void Scheduler_AnswersWaitWhileAVoiceRunsShort()
    {
        bool runsShort = false;
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance) { KeepsStepsShort = true };
        SequenceState agent = NewSequence("agent", promptLen: 40, maxNew: 400), voice = new("voice", Enumerable.Range(0, 30).ToList(), 400, BlockSize,
            SamplingConfig.Greedy) { Priority = 1, IsWaitedFor = () => runsShort }, beside = new("beside", Enumerable.Range(0, 30).ToList(), 400, BlockSize,
            SamplingConfig.Greedy) { Priority = 1 };
        sched.Submit(agent);
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(voice);
        sched.Submit(beside);
        while (beside.OutputTokens.Count < 2) TimedStep(sched, 38, 0.305, 20);
        (int Agent, int Voice, int Beside) Written(int steps)
        {
            var before = (agent.OutputTokens.Count, voice.OutputTokens.Count, beside.OutputTokens.Count);
            for (int i = 0; i < steps; i++) TimedStep(sched, 38, 0.305, 20);
            return (agent.OutputTokens.Count - before.Item1, voice.OutputTokens.Count - before.Item2, beside.OutputTokens.Count - before.Item3);
        }
        Assert.Equal((10, 10, 10), Written(10));
        runsShort = true;
        Assert.Equal((0, 10, 10), Written(10));
        // Not for good, and with a prompt that waits, too, both go on.
        const int Most = ContinuousBatchScheduler.MostStepsWithoutOthers;
        Assert.Equal((1, Most, Most), Written(Most));
        SequenceState prompt = NewSequence("long", promptLen: 12_000, maxNew: 4);
        sched.Submit(prompt);
        Assert.Equal((1, Most + 2, Most + 2), Written(Most + 2));
        Assert.InRange(prompt.NumComputedTokens, 1, 1_000);
        Assert.True(sched.Abort("long"));
        runsShort = false;
        Assert.Equal((10, 10, 10), Written(10));
        // With its end the others go on.
        runsShort = true;
        Assert.True(sched.Abort("voice"));
        Assert.Equal((10, 0, 10), Written(10));
    }

    /// <summary>Those who outrank others do not queue behind them: one there is no room for holds up all that come after it.</summary>
    [Fact]
    public void Scheduler_AWaiterWithoutRoomHoldsUpNobodyWhoOutranksIt()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(4 * 1024 / BlockSize), NullLogger.Instance);
        SequenceState Voice(string id, int priority) => new(id, Enumerable.Range(0, 30).ToList(), 4, BlockSize, SamplingConfig.Greedy) { Priority = priority };
        sched.Submit(NewSequence("text", promptLen: 2_500, maxNew: 1_000));
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(NewSequence("large", promptLen: 2_500, maxNew: 4));
        sched.Submit(Voice("ahead", 1));
        sched.Submit(Voice("voice", 2));
        sched.Submit(Voice("ahead2", 1));
        Assert.Equal(new[] { ("voice", 30) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        Assert.Equal(new[] { ("ahead", 30), ("ahead2", 30) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        Assert.Equal(1, sched.WaitingCount);
    }

    /// <summary>Where a step's fixed cost is the most of its time (experts streamed from host memory), a short step would hold the
    /// answer up as long as a full one and compute a fraction of it: the prompt gets full steps.</summary>
    [Fact]
    public void Scheduler_PromptStepsThatCostAsMuchWhateverTheirRowsAreFull()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 4000, 0.4, 100);
        sched.Submit(NewSequence("long", promptLen: 16_000, maxNew: 4));
        var units = new List<int>();
        for (int steps = 0; units.Sum() < 16_000; steps++)
        {
            Assert.True(steps < 400, "the prompt does not end");
            var (step, _) = TimedStep(sched, 4000, 0.4, 100);
            units.AddRange(PromptWorkOf(step).Select(work => work.Tokens));
        }
        Assert.Equal(new[] { 256, 4096, 4096, 4096, 3456 }, units);
    }

    /// <summary>Each size of a step has compiled graphs of its own: a row that costs a fifth less leaves the size as it is, one that
    /// costs less than half changes it.</summary>
    [Fact]
    public void Scheduler_PromptStepsKeepTheirSizeWhileTheyCostAboutTheSame()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(NewSequence("long", promptLen: 60_000, maxNew: 4));
        Assert.Equal(new[] { 256, 1024, 1024, 1024 }, Units(4, 38, 0.305));
        Assert.All(Units(12, 38, 0.25), rows => Assert.Equal(1024, rows));
        Assert.InRange(Units(12, 38, 0.12)[^1], 2048, 2816);

        int[] Units(int count, double fixedMs, double rowMs)
        {
            var units = new List<int>();
            for (int steps = 0; units.Count < count; steps++)
            {
                Assert.True(steps < 1000, "the prompt gets no turn");
                units.AddRange(PromptWorkOf(TimedStep(sched, fixedMs, rowMs, 20).Step).Select(work => work.Tokens));
            }
            return units.ToArray();
        }
    }

    /// <summary>Prompts that arrive together have whole steps until the first of them would be answered in an even share, whatever has
    /// been answered here by then. Had the first answer called for turns, the last of sixteen would have waited half as long again.
    /// After each the answers that have begun run for a twentieth of its time, 46 ms here and five tokens: a short one ends there,
    /// not with the last prompt.</summary>
    [Fact]
    public void Scheduler_TheFirstAnswersOfABurstTakeNoTurnsWithItsOtherPrompts()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(16384), NewPool(16384), NullLogger.Instance);
        var burst = Enumerable.Range(0, 16).Select(i => NewSequence($"p{i}", promptLen: 4000, maxNew: 4096)).ToArray();
        foreach (var sequence in burst) sched.Submit(sequence);
        // (The first step ends a prompt, and takes no part of another.)
        Assert.Equal(new[] { ("p0", 4000) }, PromptWorkOf(TimedStep(sched, 78, 0.205, 10).Step));
        for (int steps = 1; burst.Any(sequence => sequence.NumComputedTokens < 4000); steps++)
        {
            Assert.True(steps < 17, "an even share answers them all in its 16th step");
            int begun = burst.Count(sequence => sequence.NumComputedTokens >= 4000);
            for (int token = 0; token < 5; token++)
            {
                var answers = TimedStep(sched, 78, 0.205, 10).Step.ScheduledWork;
                Assert.Equal(begun, answers.Count);
                Assert.All(answers, work => Assert.False(work.IsPrefill));
            }
            var step = TimedStep(sched, 78, 0.205, 10).Step;
            Assert.All(step.ScheduledWork, work => Assert.True(work.IsPrefill));
            if (burst.Any(sequence => sequence.NumComputedTokens < 4000))
                Assert.Equal(4096, step.ScheduledWork.Sum(work => work.NumScheduledTokens));
        }
    }

    /// <summary>A model that may run one sequence of a step alone gets a part of all of them in each, answers and prompts: the one whose
    /// state it holds is always among them.</summary>
    [Fact]
    public void Scheduler_AStepThatMayRunOneSequenceCarriesThemAll()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.SetStepsAreShared(() => false);
        sched.Submit(NewSequence("a", promptLen: 6000, maxNew: 4096));
        sched.Submit(NewSequence("b", promptLen: 3000, maxNew: 4096));
        Assert.Equal(new[] { ("b", 2048), ("a", 2048) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        Assert.Equal(new[] { ("b", 952), ("a", 3144) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        foreach (int rows in new[] { 256, 256, 256, 40 })
            Assert.Equal(new[] { ("b", 1), ("a", rows) },
                TimedStep(sched, 38, 0.305, 20).Step.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens)));
    }

    /// <summary>What a step may carry beside answers bounds those parts too, all prompts' together.</summary>
    [Fact]
    public void Scheduler_AStepThatMayRunOneSequenceKeepsToTheMixedStepsBudget()
    {
        var cfg = new SchedulerConfig
        {
            MixedStepPrefillBudget = 300, SoloPrefillChunkSize = 4096, NumBlocks = 8192, BlockSize = BlockSize, EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(8192), NullLogger.Instance);
        sched.SetStepsAreShared(() => false);
        sched.Submit(NewSequence("answer", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(NewSequence("a", promptLen: 3000, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 3000, maxNew: 4));
        Assert.Equal(new[] { ("a", 256), ("b", 44) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
    }

    /// <summary>
    /// A step that ends no prompt may return with its work queued for the device, and the next one that ends one waits for both:
    /// they are timed together, whosever prompts they are. What an aborted request left queued is not counted. (0.2 ms a row,
    /// each step of the first prompt returning after 4 ms: 1,750 rows take the third of a second.)
    /// </summary>
    [Theory]
    [InlineData("goes on")]
    [InlineData("is passed over")]
    [InlineData("is aborted")]
    public void Scheduler_StepsThatReturnEarlyAreTimedWithTheOneThatWaits(string first)
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(16384), NewPool(16384), NullLogger.Instance);
        sched.Submit(NewSequence("first", promptLen: first == "goes on" ? 10_000 : 30_000, maxNew: 4096));
        Step(("first", 4096), 4);
        if (first == "is passed over")
        {
            sched.Submit(NewSequence("short", promptLen: 1000, maxNew: 4096));
            Step(("short", 1000), 0.2 * 5096 - 4);
        }
        else
        {
            Step(("first", 4096), 4);
            if (first == "goes on") Step(("first", 1808), 0.2 * 10_000 - 8);
            else
            {
                Assert.True(sched.Abort("first"));
                sched.Submit(NewSequence("short", promptLen: 1000, maxNew: 4096));
                Step(("short", 1000), 200);
            }
            sched.Submit(NewSequence("next", promptLen: 30_000, maxNew: 4));
        }
        // (An even share is not done yet with the step that "short" ended in.)
        if (first == "is passed over") Assert.Equal(new[] { ("first", 3096) }, NextPrompts(sched, 0, 0.2));
        Assert.Equal(new[] { (first == "is passed over" ? "first" : "next", 1792) }, NextPrompts(sched, 0, 0.2));

        void Step((string, int) work, double milliseconds)
        {
            var step = sched.Schedule();
            Assert.Equal(new[] { work }, PromptWorkOf(step));
            Advance(step);
            sched.NoteStepTime(step, milliseconds);
        }
    }

    /// <summary>A model may take fewer rows in a step of several requests than the step's budget holds (the memory left on a GPU): none
    /// of their steps carries more, with an answer in flight or without, unless a chunk size was chosen. A lone prompt's step is
    /// sized for itself. A step asks once (reading a GPU's free memory takes milliseconds).</summary>
    [Theory]
    [InlineData(false, 512)]
    [InlineData(true, 1024)]
    public void Scheduler_ASharedStepCarriesNoMoreRowsThanTheModelTakes(bool chosen, int most)
    {
        var cfg = !chosen ? TurnsConfig() : new SchedulerConfig
        {
            MaxPrefillChunkSize = most, SoloPrefillChunkSize = 4096, NumBlocks = 8192, BlockSize = BlockSize, EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(8192), NullLogger.Instance);
        int asked = 0;
        sched.SetSharedPromptStepRows(() =>
        {
            asked++;
            return 512;
        });
        sched.Submit(NewSequence("a", promptLen: 4096 + 1500, maxNew: 4096));
        Assert.Equal(new[] { ("a", 4096) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        var late = NewSequence("b", promptLen: 6000, maxNew: 4);
        sched.Submit(late);
        Assert.Equal(new[] { ("a", most) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        int alone = 0, beside = 0;   // (of full steps)
        for (int steps = 0; late.NumComputedTokens < 6000; steps++)
        {
            Assert.True(steps < 400, "the prompt does not end");
            asked = 0;
            var step = TimedStep(sched, 38, 0.305, 20).Step;
            int rows = PromptWorkOf(step).Sum(work => work.Tokens);
            Assert.InRange(rows, 0, most);
            Assert.InRange(asked, 0, 1);
            if (rows == most && step.ScheduledWork.Exists(work => !work.IsPrefill)) beside++;
            else if (rows == most) alone++;
        }
        Assert.Equal((!chosen, chosen), (alone > 1, beside > 0));   // (turns, unless a chunk was chosen)
    }

    /// <summary>What short steps told of a step's fixed part (50 ms) stays known while longer ones follow, whose times are too long to
    /// tell it: the 300 rows after the first prompt take 90 ms, and another step costs three times 50. Of the eight latest steps,
    /// whatever their sizes, one that took 8 % longer made it 11 ms, and the first prompt had gone alone.</summary>
    [Fact]
    public void Scheduler_LongStepsLeaveWhatShortOnesToldOfTheFixedPart()
    {
        var sched = Timed(50, 0.3, 40, 100);
        foreach (int length in Enumerable.Repeat(1024, 8).Append(3000).Concat(Enumerable.Repeat(1024, 6)))
        {
            var request = NewSequence("long", length, maxNew: 4);
            sched.Submit(request);
            double slower = length == 3000 ? 1.08 : 1;
            sched.NotifyStop(request, SequenceStatus.FinishedStopped, "stop", TimedStep(sched, 50 * slower, 0.3 * slower, 20).Step);
        }
        sched.Submit(NewSequence("a", promptLen: 40, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 300, maxNew: 4));
        Assert.Equal(new[] { ("a", 40), ("b", 300) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>A server's first request waits for kernels to be compiled and pages to be read: its few tokens in seconds are no measure
    /// of a step. Taken for a fixed part, they had made every step after it a whole one, four times as long as asked for.</summary>
    [Fact]
    public void Scheduler_ASlowFirstStepMakesTheOnesAfterItNoLonger()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 2500, 0.305, 20);
        sched.Submit(NewSequence("long", promptLen: 12_000, maxNew: 4));
        var units = new List<int>();
        for (int steps = 0; units.Sum() < 12_000; steps++)
        {
            Assert.True(steps < 400, "the prompt does not end");
            units.AddRange(PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step).Select(work => work.Tokens));
        }
        Assert.Equal(new[] { 256, 768 }, units.Take(2));
        Assert.All(units.Skip(2).SkipLast(1), rows => Assert.Equal(1024, rows));
    }

    /// <summary>Prompts that take turns with an answer keep a long one waiting no longer either, however many shorter ones arrive.</summary>
    [Fact]
    public void Scheduler_ShorterArrivalsDoNotStarveALongPromptThatTakesTurns()
    {
        var cfg = new SchedulerConfig
        {
            MaxNumRunningSequences = 4, SoloPrefillChunkSize = 4096, NumBlocks = 8192, BlockSize = BlockSize, EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        var longPrompt = NewSequence("long", promptLen: 12_000, maxNew: 4);
        sched.Submit(longPrompt);
        int arrivals = 0, passed = 0, units = 0, steps = 0;
        while (longPrompt.NumComputedTokens < 12_000)
        {
            Assert.True(++steps < 2000, $"the long prompt starves: {longPrompt.NumComputedTokens} of 12,000 tokens after {passed} of later prompts");
            for (int i = 0; i < 2; i++) sched.Submit(NewSequence($"short-{arrivals++}", promptLen: 600, maxNew: 1));
            var step = TimedStep(sched, 38, 0.305, 20).Step;
            if (PromptWorkOf(step).Length > 0) units++;
            passed += step.ScheduledWork.Where(work => work.IsPrefill && work.Sequence != longPrompt).Sum(work => work.NumScheduledTokens);
            foreach (var work in step.ScheduledWork)
                if (work.Sequence.RequestId.StartsWith("short-", StringComparison.Ordinal) && work.Sequence.NumComputedTokens >= 600)
                    sched.NotifyStop(work.Sequence, SequenceStatus.FinishedStopped, "stop", step);
        }
        Assert.True(units < steps / 3, $"{units} of {steps} steps for prompts");
        // Four in flight: 12,000 tokens for each of the others before an even share ends the long one, and then its own turn.
        Assert.InRange(passed, 12_000, 3 * 12_000 + 12_000 + 1024);
    }

    /// <summary>
    /// Clients that each send a question, read its answer and send the next one: four with 300 tokens that read 15 beside a running
    /// answer, or six with 40 that want one token (a label for a short text). Every step of prompts could end with theirs. A long
    /// prompt among them has the rest of nearly every step all the same, and ends about when it would if no step ended early (before
    /// two sizes of steps were timed none does). Were each to end with the labels, that prompt would end after 22 s instead of 1.
    /// </summary>
    [Theory]
    [InlineData(12_000, 4, 300, 15)]
    [InlineData(3_000, 4, 300, 15)]
    [InlineData(3_000, 6, 40, 1)]
    public void Scheduler_StepsThatEndEarlyDoNotHoldALongPromptOff(int length, int clients, int question, int read)
    {
        double whole = TimeOf(cuts: false), early = TimeOf(cuts: true);
        Assert.True(early <= 1.3 * whole, $"the long prompt ends after {early:F0} ms, and after {whole:F0} with whole steps");

        double TimeOf(bool cuts)
        {
            var sched = Timed(38, 0.305, 200, 3000);
            sched.StepsEndEarlyForTests = cuts;
            if (read > 1)
            {
                sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
                TimedStep(sched, 38, 0.305, 20);
            }
            var longPrompt = NewSequence("long", length, maxNew: 4);
            sched.Submit(longPrompt);
            var questions = new SequenceState?[clients];
            double time = 0;
            for (int asked = 0; longPrompt.NumComputedTokens < length;)
            {
                for (int i = 0; i < questions.Length; i++)
                    if (questions[i] is null) sched.Submit(questions[i] = NewSequence($"question-{asked++}", promptLen: question, maxNew: 64));
                var (step, milliseconds) = TimedStep(sched, 38, 0.305, 20);
                time += milliseconds;
                Assert.True(time < 600_000, $"{longPrompt.NumComputedTokens} of {length} tokens after ten minutes");
                for (int i = 0; i < questions.Length; i++)
                    if (questions[i] is { } asker && asker.OutputTokens.Count >= read)
                    {
                        sched.NotifyStop(asker, SequenceStatus.FinishedStopped, "stop", step);
                        questions[i] = null;
                    }
            }
            return time;
        }
    }

    /// <summary>A prompt of at most one chunk does not wait for the turn of the prompts: it goes beside the answers.</summary>
    [Fact]
    public void Scheduler_AShortPromptGoesBesideTheAnswers()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(NewSequence("long", promptLen: 12_000, maxNew: 4));
        Assert.Equal(new[] { ("long", 256) }, NextPrompts(sched));
        // The answers are owed 58 ms.
        sched.Submit(NewSequence("chat", promptLen: 200, maxNew: 4096));
        sched.Submit(NewSequence("page", promptLen: 300, maxNew: 4096));
        var step = TimedStep(sched, 38, 0.305, 20).Step;
        Assert.Equal(new[] { ("running", 1, false), ("chat", 200, true) },
            step.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens, work.IsPrefill)));
        // Then the prompts' turn comes: the shorter one first. (724 tokens of the other after it take 221 ms: a step that ended before
        // them would cost the four requests as much.)
        for (int steps = 0; PromptWorkOf(step = TimedStep(sched, 38, 0.305, 20).Step).Length == 0; steps++) Assert.True(steps < 10, "no turn");
        Assert.Equal(new[] { ("page", 300), ("long", 724) }, PromptWorkOf(step));
        Assert.All(step.ScheduledWork, work => Assert.True(work.IsPrefill));
        Assert.Equal(new[] { ("long", 1024) }, NextPrompts(sched));
    }

    /// <summary>A scheduler that has timed steps of prompts of these <paramref name="sizes"/> on such a device, and has nothing to
    /// do.</summary>
    private static ContinuousBatchScheduler Timed(double fixedMs, double rowMs, params int[] sizes)
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        for (int i = 0; i < sizes.Length; i++)
        {
            var request = NewSequence($"timed-{i}", sizes[i], maxNew: 4);
            sched.Submit(request);
            sched.NotifyStop(request, SequenceStatus.FinishedStopped, "stop", TimedStep(sched, fixedMs, rowMs, 20).Step);
        }
        Assert.Equal((0, 0), (sched.RunningCount, sched.WaitingCount));
        return sched;
    }

    /// <summary>
    /// The prompts of a step have their first tokens together, when all of it is computed. It ends where those up to there gain more
    /// by the rows left out than the others lose by a further step: with the ten short ones here (1,500 rows, 0.45 s, for each of
    /// them), not with the first (nor with all it could hold). A step costs too much for that where the experts come from host memory,
    /// and before steps of two sizes were timed nobody knows.
    /// </summary>
    [Theory]
    [InlineData(38, 0.305, true, 10)]
    [InlineData(4000, 0.4, true, 11)]
    [InlineData(38, 0.305, false, 11)]
    public void Scheduler_AStepEndsWithTheFirstOfThePromptsItCouldEnd(double fixedMs, double rowMs, bool twoSizes, int ends)
    {
        var sched = Timed(fixedMs, rowMs, twoSizes ? new[] { 200, 3000 } : new[] { 200, 210 });
        for (int i = 0; i < 10; i++) sched.Submit(NewSequence($"short-{i}", promptLen: 80 + i, maxNew: 64));
        foreach (int length in new[] { 1500, 2200, 9000 }) sched.Submit(NewSequence($"p{length}", length, maxNew: 64));
        var first = PromptWorkOf(TimedStep(sched, fixedMs, rowMs, 60).Step);
        Assert.Equal(Enumerable.Range(0, 10).Select(i => ($"short-{i}", 80 + i)).Append(("p1500", 1500)).Take(ends), first);
    }

    /// <summary>An answer that opens with a header shows nothing at its prompt's end: no step ends early for it. Its client would have
    /// its first text behind the next step of prompts all the same, and everybody's end would be a step's fixed part later.</summary>
    [Theory]
    [InlineData(10, 11)]
    [InlineData(9, 11)]
    [InlineData(3, 10)]
    public void Scheduler_NoStepEndsEarlyForAnswersThatOpenUnseen(int unseen, int ends)
    {
        var sched = Timed(38, 0.305, 200, 3000);
        for (int i = 0; i < 10; i++)
            sched.Submit(new SequenceState($"short-{i}", Enumerable.Range(1, 80 + i).ToList(), 64, BlockSize, SamplingConfig.Default) { AnswerOpensUnseen = i < unseen });
        foreach (int length in new[] { 1500, 2200, 9000 }) sched.Submit(NewSequence($"p{length}", length, maxNew: 64));
        Assert.Equal(Enumerable.Range(0, 10).Select(i => ($"short-{i}", 80 + i)).Append(("p1500", 1500)).Take(ends), PromptWorkOf(sched.Schedule()));
    }

    /// <summary>A further step also puts off the end of every answer: eight short prompts behind a text the cache holds go in one step.
    /// Six of them would have their first tokens 60 rows (19 ms) earlier in one that ends there, which is more than a further step's
    /// 50 ms cost the other two, but all eight would end that much later. (For a long prompt of the same step they still do not
    /// wait.)</summary>
    [Theory]
    [InlineData(0, 8)]
    [InlineData(2400, 8)]
    public void Scheduler_PromptsThatNearlyEndTogetherAreNotTakenApart(int longOne, int together)
    {
        var sched = Timed(50, 0.32, 200, 3000);
        for (int i = 0; i < 8; i++) sched.Submit(NewSequence($"short-{i}", promptLen: 30, maxNew: 6));
        if (longOne > 0) sched.Submit(NewSequence("long", longOne, maxNew: 6));
        Assert.Equal(Enumerable.Range(0, together).Select(i => ($"short-{i}", 30)), PromptWorkOf(sched.Schedule()));
    }

    /// <summary>One step that took a quarter longer counts half beside the one of its size before it: a further step still costs three
    /// times 38 ms, 49 with a fifth of the first part's time, and the 340 rows after the first prompt take 128. Taken for itself it says
    /// 27 ms, 36 with that fifth, and 148 for the rows.</summary>
    [Fact]
    public void Scheduler_OneSlowStepCountsHalf()
    {
        var sched = Timed(50, 0.32, 200, 1000);
        var slow = NewSequence("slow", promptLen: 1000, maxNew: 4);
        sched.Submit(slow);
        sched.NotifyStop(slow, SequenceStatus.FinishedStopped, "stop", TimedStep(sched, 1.25 * 50, 1.25 * 0.32, 20).Step);
        sched.Submit(NewSequence("a", promptLen: 40, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 340, maxNew: 4));
        Assert.Equal(new[] { ("a", 40), ("b", 340) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>A first long prompt that waits for the disk says nothing of what a row costs: 3,000 rows in 3.3 seconds where they take 0.9. No
    /// step of as many was faster, but one of 1,000 rows took less than a third of it. A second one that takes as long is believed (rows
    /// behind a long context cost more): 50 ms and 0.3 a row would leave the 250 rows after the first prompt in the step, 1.1 a row do
    /// not.</summary>
    [Theory]
    [InlineData(1, true)]
    [InlineData(3, false)]
    public void Scheduler_ALongStepThatWaitedTellsNothingOfTheRows(int times, bool together)
    {
        var sched = Timed(50, 0.3, 40, 300, 1000);
        for (int i = 0; i < times; i++)
        {
            var slow = NewSequence($"slow-{i}", promptLen: 3000, maxNew: 4);
            sched.Submit(slow);
            sched.NotifyStop(slow, SequenceStatus.FinishedStopped, "stop", TimedStep(sched, 50, 1.1, 20).Step);
        }
        sched.Submit(NewSequence("a", promptLen: 40, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 250, maxNew: 4));
        Assert.Equal(together ? new[] { ("a", 40), ("b", 250) } : new[] { ("a", 40) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>A step's time is about as exact as it is short, so short ones say more of the fixed part: after one of 3,000 rows that took
    /// a tenth longer it is 45 ms, and the 470 rows after the first prompt, 164 ms, are not worth a further step to each of the two and
    /// to the one that waits (nor a fifth of the first part's time to each). Were all steps of one weight, it would be 36.</summary>
    [Fact]
    public void Scheduler_ShortStepsSayMoreOfTheFixedPart()
    {
        var sched = Timed(50, 0.32, 40, 300, 1000);
        var slow = NewSequence("slow", promptLen: 3000, maxNew: 4);
        sched.Submit(slow);
        sched.NotifyStop(slow, SequenceStatus.FinishedStopped, "stop", TimedStep(sched, 1.1 * 50, 1.1 * 0.32, 20).Step);
        sched.Submit(NewSequence("a", promptLen: 40, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 470, maxNew: 4));
        Assert.Equal(new[] { ("a", 40), ("b", 470) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>The whole steps that a burst's other prompts have while its first answers run already
    /// (<see cref="Scheduler_TheFirstAnswersOfABurstTakeNoTurnsWithItsOtherPrompts"/>) end with a prompt as well where that one gains by
    /// it: 853 ms here, for the 2,796 rows that another of 12,000 would have had. That one has its first token 58 ms later by it and ends
    /// 20 later still, and each of the three requests ends 38 later; each of these times may be a fifth of the first part's 435 ms
    /// longer.</summary>
    [Fact]
    public void Scheduler_AStepOfABurstWithAnswersEndsEarly()
    {
        var sched = Timed(38, 0.305, 200, 3000);
        foreach (var (id, length) in new[] { ("a", 100), ("b", 1300), ("c", 12_000) })
            sched.Submit(NewSequence(id, promptLen: length, maxNew: 4096));
        Assert.Equal(new[] { ("a", 100) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        Assert.Equal(new[] { ("b", 1300) }, NextPrompts(sched));
    }

    /// <summary>What a step takes is foretold from others, and not exactly. Four requests that arrive together, three of them short, have
    /// one step: the three would have their first tokens 86 ms earlier in one of their own, and the four end 43 later. On an A40
    /// those three alone took 118 ms and not 96, and the rest 130 of the 63 it had added to theirs.</summary>
    [Theory]
    [InlineData(343, 4)]
    [InlineData(1000, 3)]
    public void Scheduler_AStepEndsEarlyOnlyWhereItsTimeMayBeLonger(int last, int together)
    {
        var sched = Timed(43, 0.25, 40, 300, 1000);
        foreach (int length in new[] { 60, 69, 83, last }) sched.Submit(NewSequence($"p{length}", length, maxNew: 384));
        Assert.Equal(new[] { ("p60", 60), ("p69", 69), ("p83", 83), ($"p{last}", last) }.Take(together), PromptWorkOf(sched.Schedule()));
    }

    /// <summary>Where a step ended early the rest of it is not made up for at once: the answers that began would wait for it, 2,700 rows or
    /// 0.9 s here, behind their first tokens. They take turns with the other prompts as with any that arrive beside answers. Only where an
    /// even share would have none of them yet (each prompt would have had 36 rows of the 180) does the rest come whole: nothing ends
    /// later than it would have there.</summary>
    [Theory]
    [InlineData(20, false)]
    [InlineData(40, true)]
    public void Scheduler_AnswersThatBeganEarlyTakeTurnsWithTheOtherPrompts(int shortest, bool whole)
    {
        var sched = Timed(38, 0.305, 200, 3000);
        foreach (int length in new[] { shortest, 60, 80, 1300, 1400 }) sched.Submit(NewSequence($"p{length}", length, maxNew: 4096));
        Assert.Equal(new[] { ($"p{shortest}", shortest), ("p60", 60), ("p80", 80) }, PromptWorkOf(TimedStep(sched, 38, 0.305, 20).Step));
        Assert.Equal(whole ? new[] { ("p1300", 1300), ("p1400", 1400) } : new[] { ("p1300", 1024) }, NextPrompts(sched));
    }

    /// <summary>Where a step has no fixed part (four in five milliseconds here are its rows', and a longer one takes a little more a row)
    /// the last prompts of a burst are put off by its first ones all the same, and that was their one time: they end together. One by
    /// one the first of them had its first token 119 ms earlier, the other its own 31 later, and end, and every answer had
    /// waited for two steps.</summary>
    [Fact]
    public void Scheduler_PromptsPutOffAtNoCostArePutOffOnce()
    {
        var sched = Timed(0, 0.325, 200, 200, 400);
        for (int i = 0; i < 6; i++) sched.Submit(NewSequence($"short-{i}", promptLen: 60, maxNew: 4096));
        for (int i = 0; i < 2; i++) sched.Submit(NewSequence($"text-{i}", promptLen: 365, maxNew: 4096));
        Assert.Equal(Enumerable.Range(0, 6).Select(i => ($"short-{i}", 60)), PromptWorkOf(TimedStep(sched, 0, 0.325, 31).Step));
        (string, int)[] work;
        for (int steps = 0; (work = PromptWorkOf(TimedStep(sched, 0, 0.325, 31).Step)).Length == 0; steps++) Assert.True(steps < 10, "no turn");
        Assert.Equal(new[] { ("text-0", 365), ("text-1", 365) }, work);
    }

    /// <summary>A second time a prompt is put off by no more than a tenth of what its own tokens take. The 31 ms of the answers' turn are
    /// more than that for one of 700 tokens, which goes with the page before it though the page would gain by going alone, and less for
    /// one of 1,000. (The first time took nothing from either: that it was put off counts all the same.)</summary>
    [Theory]
    [InlineData(700, true)]
    [InlineData(1000, false)]
    public void Scheduler_APromptIsPutOffAgainOnlyByATenthOfItsTime(int length, bool together)
    {
        var sched = Timed(0, 0.325, 200, 200, 400);
        foreach (var (id, tokens) in new[] { ("a", 60), ("b", 60), ("page", 300), ("last", length) }) sched.Submit(NewSequence(id, tokens, maxNew: 4096));
        Assert.Equal(new[] { ("a", 60), ("b", 60) }, PromptWorkOf(TimedStep(sched, 0, 0.325, 31).Step));
        (string, int)[] work;
        for (int steps = 0; (work = PromptWorkOf(TimedStep(sched, 0, 0.325, 31).Step)).Length == 0; steps++) Assert.True(steps < 10, "no turn");
        Assert.Equal(together ? new[] { ("page", 300), ("last", length) } : new[] { ("page", 300) }, work);
    }

    /// <summary>Only a prompt that ends in a step can end it: of prompts that each get a part of the step's rounds none does.</summary>
    [Fact]
    public void Scheduler_AStepThatEndsNoPromptIsNotCut()
    {
        var sched = Timed(38, 0.305, 200, 3000);
        sched.SetSequenceRoundRows(() => 512);
        foreach (string id in new[] { "a", "b", "c", "d" }) sched.Submit(NewSequence(id, promptLen: 6000, maxNew: 4));
        Assert.Equal(new[] { ("a", 1024), ("b", 1024), ("c", 1024), ("d", 1024) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>What the answers' steps took is forgotten with the last answer: the prompts after them wait for nobody's turn.</summary>
    [Fact]
    public void Scheduler_AnswersThatAreOverPutNoPromptOff()
    {
        var sched = Timed(38, 0.305, 200, 3000);
        var answer = NewSequence("answer", promptLen: 40, maxNew: 4096);
        sched.Submit(answer);
        for (int steps = 0; steps < 3; steps++) TimedStep(sched, 38, 0.305, 400);
        sched.NotifyStop(answer, SequenceStatus.FinishedStopped, "stop", new SchedulerOutput());
        sched.Submit(NewSequence("a", promptLen: 40, maxNew: 4));
        sched.Submit(NewSequence("b", promptLen: 1000, maxNew: 4));
        Assert.Equal(new[] { ("a", 40) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>What a further step costs the others is also the turn of the answers before it: where that is long the prompt that ends
    /// waits for the rest of the step. (A third of a second is 1,024 rows; the 724 after the first prompt take 232 ms. A further step
    /// gives the other its first token 10 ms and the answers' turn later, each of the three requests ends 10 later, and the other one by
    /// that turn too; each of these times may be a fifth of the first part's 106 ms longer.)</summary>
    [Theory]
    [InlineData(20, false)]
    [InlineData(40, false)]
    [InlineData(47, true)]
    [InlineData(100, true)]
    public void Scheduler_AStepBetweenAnswersEndsEarlyWhereTheirTurnIsShort(double answersMs, bool whole)
    {
        var sched = Timed(10, 0.32, 200, 3000);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 10, 0.32, answersMs);
        TimedStep(sched, 10, 0.32, answersMs);
        sched.Submit(NewSequence("page", promptLen: 300, maxNew: 4096));
        sched.Submit(NewSequence("long", promptLen: 12_000, maxNew: 4));
        (string, int)[] work;
        for (int steps = 0; (work = PromptWorkOf(TimedStep(sched, 10, 0.32, answersMs).Step)).Length == 0; steps++) Assert.True(steps < 10, "no turn");
        Assert.Equal(whole ? new[] { ("page", 300), ("long", 724) } : new[] { ("page", 300) }, work);
    }

    /// <summary>Where a model takes its prompts in rounds, too: those that end in the step go without the rounds of the longer one
    /// between and after theirs.</summary>
    [Fact]
    public void Scheduler_AStepOfRoundsEndsEarly()
    {
        var sched = Timed(38, 0.305, 200, 3000);
        sched.SetSequenceRoundRows(() => 512);
        foreach (var (id, length) in new[] { ("long", 6000), ("a", 600), ("b", 700) }) sched.Submit(NewSequence(id, promptLen: length, maxNew: 4));
        Assert.Equal(new[] { ("a", 600), ("b", 700) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>The device had no memory for any of a step: the next one is the others', the answers' for as long as after a step of
    /// prompts, or the prompts'. The same one had come again, for as long as its kind had the turn.</summary>
    [Fact]
    public void Scheduler_AStepWithoutMemoryLeavesTheOthersTheirTurn()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("answer", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(NewSequence("long", promptLen: 12_000, maxNew: 4));
        Assert.Equal(new[] { ("long", 256) }, NextPrompts(sched));
        for (int turn = 0; turn < 3; turn++)
        {
            SchedulerOutput step;
            for (int steps = 0; PromptWorkOf(step = sched.Schedule()).Length == 0; steps++)
            {
                Assert.True(steps < 20, "the prompt gets no turn");
                Advance(step);
                sched.NoteStepTime(step, 20);
            }
            Assert.All(step.ScheduledWork, work => Assert.True(work.IsPrefill));
            sched.NoteStepTime(step, 3, stalled: true);
            // (175 ms, as after a prompt step of 350.)
            for (int answers = 0; answers < 9; answers++)
            {
                step = sched.Schedule();
                Assert.Equal(("answer", 1, false), step.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens, work.IsPrefill)).Single());
                if (turn == 1) break;
                Advance(step);
                sched.NoteStepTime(step, 20);
            }
            // The answer finds none either: the prompt's turn at once.
            if (turn != 1) continue;
            sched.NoteStepTime(step, 3, stalled: true);
            Assert.Equal(new[] { "long" }, PromptWorkOf(sched.Schedule()).Select(work => work.Id));
        }
    }

    /// <summary>A model that runs one sequence a step leaves the others' work undone: a step's time is that of the tokens it
    /// computed, and those are what the prompts have had.</summary>
    [Fact]
    public void Scheduler_PlannedPromptTokensThatWereNotComputedDoNotCount()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        SequenceState a = NewSequence("a", promptLen: 2000, maxNew: 4096), b = NewSequence("b", promptLen: 2000, maxNew: 4096);
        sched.Submit(a);
        sched.Submit(b);
        var step = sched.Schedule();
        Assert.Equal(new[] { ("a", 2000), ("b", 2000) }, PromptWorkOf(step));
        a.AdvanceComputedTokens(2000);
        sched.NoteStepTime(step, 38 + 0.305 * 2000);
        // An even share would have half of each by now, and no answer yet: "b" has its whole step.
        Assert.Equal(new[] { ("b", 2000) }, NextPrompts(sched));
        // A third of a second is 1,080 of these rows. (Twice as many, had the step computed both.)
        sched.Submit(NewSequence("long", promptLen: 12_000, maxNew: 4));
        Assert.Equal(new[] { ("long", 1024) }, NextPrompts(sched));
    }

    /// <summary>A chosen chunk size keeps every step's answers in it, whatever the steps cost.</summary>
    [Fact]
    public void Scheduler_AChosenChunkIsComputedBesideTheAnswers()
    {
        var cfg = new SchedulerConfig
        {
            MaxPrefillChunkSize = 256, SoloPrefillChunkSize = 4096, NumBlocks = 8192, BlockSize = BlockSize, EnablePrefixCaching = false,
        };
        var sched = new ContinuousBatchScheduler(cfg, NewPool(8192), NullLogger.Instance);
        sched.Submit(NewSequence("running", promptLen: 40, maxNew: 4096));
        TimedStep(sched, 38, 0.305, 20);
        sched.Submit(NewSequence("long", promptLen: 1024, maxNew: 4));
        for (int i = 0; i < 4; i++)
            Assert.Equal(new[] { ("running", 1), ("long", 256) },
                TimedStep(sched, 38, 0.305, 20).Step.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens)));
    }

    /// <summary>
    /// A step of prompts none of which can go on is never empty (an engine with running requests takes that for a stall and fails
    /// them): the answers run, and they are not preempted for a step that only makes them wait.
    /// </summary>
    [Fact]
    public void Scheduler_AStepOfPromptsWithoutRoomRunsTheAnswers()
    {
        // 80 blocks of 8: the answer has 5 of them and grows, and the prompt that outranks it needs 72.
        var sched = new ContinuousBatchScheduler(TurnsConfig(80), NewPool(80), NullLogger.Instance);
        var answer = NewSequence("answer", promptLen: 40, maxNew: 200);
        sched.Submit(answer);
        TimedStep(sched, 38, 0.305, 20);
        var prompt = NewSequence("prompt", promptLen: 576, maxNew: 4);
        prompt.Priority = 1;
        sched.Submit(prompt);
        // The answer runs for half the 4 s of the prompt's first 256 tokens, and grows into the 32 blocks of the next 256.
        Assert.Equal(new[] { ("prompt", 256) }, NextPrompts(sched, 4000));
        while (!answer.ShouldStopForLength())
        {
            var step = TimedStep(sched, 4000, 0.305, 20).Step;
            Assert.Empty(step.PreemptedRequestIds);
            Assert.Equal(("answer", 1), step.ScheduledWork.Select(work => (work.Sequence.RequestId, work.NumScheduledTokens)).Single());
        }
        Assert.Equal(256, prompt.NumComputedTokens);
        sched.NotifyStop(answer, SequenceStatus.FinishedLengthCapped, "length", new SchedulerOutput());
        Assert.Equal(new[] { ("prompt", 320) }, PromptWorkOf(sched.Schedule()));
    }

    /// <summary>A model whose prompts take a few rows a round shares a step's rounds among prompts of one priority: several
    /// prompts' rows of a round are computed together.</summary>
    [Fact]
    public void Scheduler_PromptsShareTheRoundsOfAModelThatSplitsThem()
    {
        var sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.SetSequenceRoundRows(() => 512);
        foreach (string id in new[] { "a", "b", "c", "d" }) sched.Submit(NewSequence(id, promptLen: 6000, maxNew: 4));
        Assert.Equal(new[] { ("a", 1024), ("b", 1024), ("c", 1024), ("d", 1024) }, PromptWorkOf(sched.Schedule()));
        // Those that end within a round go together, ahead of a longer one.
        sched = new ContinuousBatchScheduler(TurnsConfig(), NewPool(8192), NullLogger.Instance);
        sched.SetSequenceRoundRows(() => 512);
        foreach (var (id, length) in new[] { ("long", 6000), ("a", 400), ("b", 500) }) sched.Submit(NewSequence(id, promptLen: length, maxNew: 4));
        Assert.Equal(new[] { ("a", 400), ("b", 500) }, PromptWorkOf(sched.Schedule()));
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
        // An even share would have given it the rest of the first step: this one carries that beside the answer.
        Assert.Equal(cfg.MaxNumBatchedTokens - laterShortPrompt.PromptTokens.Count, mixed.ScheduledWork[1].NumScheduledTokens);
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
        // together, whoever takes them.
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
