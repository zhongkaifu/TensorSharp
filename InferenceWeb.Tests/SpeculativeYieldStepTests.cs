// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The yield policy inside the unified speculative step (BatchExecutor.TryBatchedSpeculativeDecode): the windows it
// verifies follow what a row is measured to cost and how often the drafter is right, and whatever it chooses the
// stream is the one plain decoding emits. A scripted clock and a scripted drafter; nothing here measures real time.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public partial class SpeculativeExecutionTests
{
    private const long YieldStep = 100_000;

    /// <summary>A drafter that is wrong at about <paramref name="wrongShare"/> of the positions past the prompt, the same
    /// positions whatever the steps are.</summary>
    private static void ScriptWrongDrafts(FakeSpeculativeModel model, int from, int count, double wrongShare)
    {
        for (int p = from; p < from + count; p++)
        {
            uint h = (uint)(p * 2654435761u);
            h ^= h >> 15; h *= 0x2c1b3c6du; h ^= h >> 12;
            if ((h % 10_000) / 10_000.0 < wrongShare) model.DraftWrongPositions.Add(p);
        }
    }

    private sealed record YieldRun(List<int> Windows, List<SequenceState> Sequences, FakeBatchedSpeculativeModel Model,
        long Ticks, int Tokens, BatchExecutor Executor, int PlainPathSteps);

    /// <summary>
    /// <paramref name="steps"/> unified speculative steps of <paramref name="lanes"/> greedy requests on a fake trunk whose
    /// verify costs <see cref="YieldStep"/> and <paramref name="rowCost"/> more for each row past a sequence's anchor.
    /// Checks every stream against plain decoding's and the trunk's protocol.
    /// </summary>
    private static YieldRun RunYieldSteps(SpeculationOptions options, Action<FakeBatchedSpeculativeModel> configure, long rowCost,
        double wrongShare, int steps, int lanes = 1, long plainCost = YieldStep)
    {
        const int prompt = 6;
        var clock = new SimulatedClock();
        var model = new FakeBatchedSpeculativeModel
        {
            ResumesAfterGap = true, Clock = clock, VerifyCost = YieldStep, VerifyRowCost = rowCost, ExactVerifyWindow = true,
            SoloVerifyRows = 9, CostsMeasured = true, PlainCost = plainCost,
        };
        configure(model);
        ScriptWrongDrafts(model, prompt, steps * 20, wrongShare);
        var pool = new BlockPool(lanes * 800, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options, StopRepetition = false }, pool);
        var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
        var work = new List<ScheduledSequenceWork>();
        for (int lane = 0; lane < lanes; lane++)
        {
            string id = $"yield-{lane}";
            var seq = new SequenceState(id, Enumerable.Range(1, prompt).ToList(), steps * 20, BlockSize, SamplingConfig.Greedy);
            foreach (var block in pool.AllocateNew(800)!) seq.BlockTable.AppendBlock(block);
            seq.AdvanceComputedTokens(prompt);
            seq.Status = SequenceStatus.Running;
            seq.PendingDeviceToken = model.ExpectedNext(prompt - 1);
            seq.PendingDevicePosition = prompt;
            model.Start(id, prompt);
            work.Add(new ScheduledSequenceWork(seq, 1, false, false));
        }
        var windows = new List<int>();
        executor.SpecVerifyObserverForTests = record => windows.Add(record.Window);
        var step = typeof(BatchExecutor).GetMethod("TryBatchedSpeculativeDecode", BindingFlags.Instance | BindingFlags.NonPublic)!;
        long t0 = clock.Now;
        int plainPathSteps = 0;
        for (int i = 0; i < steps; i++)
        {
            var results = new List<SequenceStepResult>();
            if (!(bool)step.Invoke(executor, new object[] { work, results })!)
            {
                // Declined with nothing consumed (a parked request whose drafter picks up after a gap): the step is the
                // plain decode the unified forward runs, at plain decoding's cost.
                Assert.Empty(results);
                plainPathSteps++;
                clock.Advance(plainCost);
                foreach (var item in work)
                {
                    SequenceState seq = item.Sequence;
                    int at = seq.NumComputedTokens;
                    seq.AppendOutputToken(seq.PendingDeviceToken ?? model.ExpectedNext(at - 1));
                    seq.AdvanceComputedTokens(1);
                    seq.PendingDeviceToken = model.ExpectedNext(at);
                    seq.PendingDevicePosition = at + 1;
                    model.Start(seq.RequestId, at + 1);
                    results.Add(new SequenceStepResult { Sequence = seq, TokensForwarded = 1, IsPrefill = false, ForwardElapsedTicks = plainCost / lanes });
                }
                executor.NoteParkedPlainSteps(results);
                continue;
            }
            Assert.Equal(lanes, results.Count);
            Assert.All(results, result => Assert.Null(result.Error));
        }
        int tokens = 0;
        foreach (var item in work)
        {
            SequenceState seq = item.Sequence;
            for (int t = 0; t < seq.OutputTokens.Count; t++)
                Assert.Equal(model.ExpectedNext(prompt - 1 + t), seq.OutputTokens[t]);
            Assert.Equal(seq.NumComputedTokens, model.Length(seq.RequestId));
            tokens += seq.OutputTokens.Count;
        }
        Assert.Empty(model.ProtocolViolations);
        return new YieldRun(windows, work.ConvertAll(w => w.Sequence), model, clock.Now - t0, tokens, executor, plainPathSteps);
    }

    // (The fake's stream repeats every 64 tokens: prompt lookup alone would serve it, so the drafter's tests leave it out.)
    private static SpeculationOptions YieldBlockOptions => new() { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, LookupDisabledForTests = true };
    private static SpeculationOptions YieldLookupOptions => new() { Enabled = true, SpeculatorName = SpeculatorRegistry.Block };

    private static double MeanWindow(List<int> windows, int skip)
        => windows.Skip(skip).Where(w => w > 1).DefaultIfEmpty(1).Average();

    /// <summary>
    /// A block drafter that is right half the time and says it is always right. Where a row costs 30% of a step the windows
    /// settle at one or two drafts; where it costs 2% they take most of the block. The gate and window are nobody's
    /// constants: the same code, the same drafter, two costs.
    /// </summary>
    [Fact]
    public void YieldPolicy_BlockDrafter_VerifiesNarrowWhereRowsAreDearAndWideWhereTheyAreCheap()
    {
        // (A block pass at 1% of a step: the pass is not what these two runs differ in.)
        static void Block(FakeBatchedSpeculativeModel m) { m.BlockDraftSize = 7; m.BlockDraftCost = 1_000; }
        var dear = RunYieldSteps(YieldBlockOptions, Block, rowCost: 30_000, wrongShare: 0.5, steps: 400);
        var cheap = RunYieldSteps(YieldBlockOptions, Block, rowCost: 2_000, wrongShare: 0.5, steps: 400);
        Assert.NotNull(dear.Sequences[0].SpecStats);
        Assert.InRange(MeanWindow(dear.Windows, skip: 150), 1.9, 3.1);
        Assert.InRange(MeanWindow(cheap.Windows, skip: 150), 4.0, 7.0);
        // Both decode faster than one token a step of YieldStep ticks, which is what plain decoding makes here.
        Assert.True(dear.Tokens * YieldStep > dear.Ticks, $"dear rows: {dear.Tokens} tokens in {dear.Ticks} ticks");
        Assert.True(cheap.Tokens * YieldStep > cheap.Ticks * 1.5, $"cheap rows: {cheap.Tokens} tokens in {cheap.Ticks} ticks");
    }

    /// <summary>Against the drafter's whole block every step (what a fixed window does), the measured windows decode more
    /// tokens a tick where rows are dear, and no fewer where they are cheap.</summary>
    [Theory]
    [InlineData(30_000, 0.5)]
    [InlineData(30_000, 0.8)]
    [InlineData(2_000, 0.5)]
    [InlineData(12_000, 0.2)]
    public void YieldPolicy_BlockDrafter_IsNoSlowerThanTheWholeBlockEveryStep(long rowCost, double wrongShare)
    {
        static void Block(FakeBatchedSpeculativeModel m) { m.BlockDraftSize = 7; m.BlockDraftCost = 1_000; }
        var measured = RunYieldSteps(YieldBlockOptions, Block, rowCost, wrongShare, steps: 400);
        var whole = RunYieldSteps(
            new SpeculationOptions
            {
                Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 7, MaxDraftTokensExplicit = true,
                MinDraftProb = 0f, GovernorDisabledForTests = true,
            },
            Block, rowCost, wrongShare, steps: 400);
        double measuredRate = (double)measured.Tokens / measured.Ticks, wholeRate = (double)whole.Tokens / whole.Ticks;
        Assert.True(measuredRate >= wholeRate * 0.97, $"measured {measuredRate * YieldStep:F3} tokens a step, whole block {wholeRate * YieldStep:F3}");
        // (The first dozen steps verify wide windows on the drafter's own word, before either the costs or its record are known.)
        Assert.True(measuredRate * YieldStep >= 0.95, $"measured {measuredRate * YieldStep:F3} tokens a step against plain decoding's 1");
    }

    /// <summary>
    /// A per-token head whose every drafted token costs a head pass of 13% of a step and a verify row of 13%, and is right
    /// 45% of the time (Gemma 4 E4B's assistant on a Blackwell GPU drafted eight tokens a step at 13% acceptance, 0.65x plain
    /// decoding): the chain is planned short and the request decodes faster than plain, where the eight-token chain loses.
    /// </summary>
    [Fact]
    public void YieldPolicy_PerTokenHead_PlansAShortChainWhereLongOnesLose()
    {
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, LookupDisabledForTests = true };
        void Head(FakeBatchedSpeculativeModel m) => m.DraftCost = 13_000;
        var measured = RunYieldSteps(options, Head, rowCost: 13_000, wrongShare: 0.55, steps: 500);
        var eight = RunYieldSteps(
            new SpeculationOptions
            {
                Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, MaxDraftTokens = 8, MaxDraftTokensExplicit = true,
                MinDraftProb = 0f, GovernorDisabledForTests = true,
            },
            Head, rowCost: 13_000, wrongShare: 0.55, steps: 500);
        double measuredRate = (double)measured.Tokens / measured.Ticks * YieldStep, eightRate = (double)eight.Tokens / eight.Ticks * YieldStep;
        Assert.True(eightRate < 0.95, $"the eight-token chain: {eightRate:F3} tokens a step");
        Assert.True(measuredRate > 1.03, $"measured: {measuredRate:F3} tokens a step against plain decoding's 1");
        Assert.InRange(MeanWindow(measured.Windows, skip: 250), 2.0, 3.0);
    }

    /// <summary>
    /// The same requests take the same windows at every launch: the choices read the cost table and the requests' own
    /// counters, never the clock. Here one run's verifies take what the table says, and the other's take twenty steps
    /// more on every width's first two runs (graphs being built) and a jitter of a third of a step on the rest: the
    /// windows, the drafter passes and the tokens of the two runs are the same.
    /// </summary>
    [Theory]
    [InlineData(1, 7)]
    [InlineData(2, 4)]
    [InlineData(4, 7)]
    public void YieldPolicy_TheSameRequestsTakeTheSameWindows_WhateverTheClockReads(int lanes, int block)
    {
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, LookupDisabledForTests = true, OfferTrunkWindow = lanes > 2 };
        YieldRun Run(long cold, long jitter) => RunYieldSteps(options, m =>
        {
            m.BlockDraftSize = block;
            m.BlockDraftCost = 20_000;
            m.ColdVerifyCost = cold;
            m.VerifyJitter = jitter;
            // Four requests: the table holds steps of several sequences, and they are offered the trunk's own window.
            if (lanes > 2) { m.MeasuredSequences = [2, 4]; m.TrunkVerifyRows = 9; }
        }, rowCost: lanes > 2 ? 3_000 : 12_000, wrongShare: 0.45, steps: 300, lanes: lanes);
        var quiet = Run(0, 0);
        var noisy = Run(20 * YieldStep, 7_000);
        Assert.Equal(quiet.Windows, noisy.Windows);
        Assert.Equal(quiet.Model.BlockDraftCalls, noisy.Model.BlockDraftCalls);
        Assert.Equal(quiet.Tokens, noisy.Tokens);
        Assert.True(noisy.Ticks > quiet.Ticks + 40 * YieldStep, "the two runs' clocks did differ");
        Assert.Contains(quiet.Windows, w => w > 2);
    }

    /// <summary>
    /// A per-token head that is always wrong, on a trunk whose one-row verify costs 1.6 times a plain decode step (Gemma 4
    /// E4B and 26B-A4B on an RTX PRO 4000). Parked as a one-row verify the request ran at 0.63 of plain decoding's speed
    /// and its governor priced plain decoding at that; parked on the plain step it runs within a few percent of plain
    /// decoding, and that is the price drafting is judged against.
    /// </summary>
    [Fact]
    public void Governor_AParkedHeadDecodesOnThePlainStep_WhichIsWhatPlainDecodingIsPricedAt()
    {
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, LookupDisabledForTests = true };
        var run = RunYieldSteps(options, m =>
        {
            m.DraftCost = 13_000;
            m.VerifyCost = YieldStep * 16 / 10;
        }, rowCost: 13_000, wrongShare: 1.0, steps: 600, plainCost: YieldStep);
        Assert.True(run.PlainPathSteps > 450, $"{run.PlainPathSteps} of 600 steps took the plain decode path");
        double tokensAStep = (double)run.Tokens * YieldStep / run.Ticks;
        Assert.True(tokensAStep > 0.9, $"{tokensAStep:F3} tokens a plain step's time");
        var stats = run.Sequences[0].SpecStats;
        Assert.InRange(stats.PlainMsPerToken * System.Diagnostics.Stopwatch.Frequency / 1000.0, YieldStep * 0.99, YieldStep * 1.06);
        Assert.True(stats.PlainSteps >= run.PlainPathSteps);
    }

    /// <summary>
    /// The fake trunk's stream repeats every 64 tokens, and its block drafter is always wrong. Once the reply has written
    /// a period, prompt lookup proposes what followed the same tokens before: the windows grow to the widest the trunk
    /// verifies, no drafter pass runs on those steps, and the request decodes several tokens a step where the drafter
    /// alone left it at plain speed. The stream is plain decoding's throughout.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void YieldPolicy_PromptLookupDraftsARepeatingReplyWithoutTheDrafter(int lanes)
    {
        var run = RunYieldSteps(YieldLookupOptions, m =>
        {
            m.BlockDraftSize = 4;
            m.BlockDraftCost = 20_000;
            m.SoloVerifyRows = 16;
        }, rowCost: 3_000, wrongShare: 1.0, steps: 160, lanes: lanes);
        // The last steps: every one a lookup window as wide as the trunk takes (16 rows alone, 5 for two requests here).
        int widest = lanes == 1 ? 16 : 5;
        var tail = run.Windows.Skip(run.Windows.Count - 20).ToList();
        Assert.All(tail, w => Assert.Equal(widest, w));
        double tokensAStep = (double)run.Tokens / lanes * YieldStep / run.Ticks;
        Assert.True(tokensAStep > (lanes == 1 ? 4.0 : 2.0), $"{tokensAStep:F2} tokens a sequence per plain step's time");
        // The drafter stopped being asked once the lookup served the steps.
        int passes = run.Model.BlockDraftCalls;
        Assert.True(passes < 100 * lanes, $"{passes} drafter passes over 160 steps");
        Assert.All(run.Sequences, seq => Assert.True(seq.SpecStats.TokensAccepted > 250, $"accepted {seq.SpecStats.TokensAccepted}"));
    }

    /// <summary>TS_SPEC_ADAPTIVE=0 and an explicit gate keep prompt lookup out with the policy: the speculator's drafts only.</summary>
    [Fact]
    public void PromptLookup_IsPartOfTheMeasuredPolicy_NotOfAnExplicitGate()
    {
        var gated = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MinDraftProb = 0f, GovernorDisabledForTests = true };
        var run = RunYieldSteps(gated, m => { m.BlockDraftSize = 4; m.SoloVerifyRows = 16; }, rowCost: 3_000, wrongShare: 1.0, steps: 120);
        Assert.True(run.Model.BlockDraftCalls >= 118, $"{run.Model.BlockDraftCalls} drafter passes over 120 steps");
        Assert.All(run.Windows.Skip(2), w => Assert.Equal(5, w));
        Assert.Equal(0L, run.Sequences[0].SpecStats.TokensAccepted);
    }

    /// <summary>Two requests in one step: one window for both, chosen from what both are expected to keep; each stream is its
    /// own plain stream.</summary>
    [Fact]
    public void YieldPolicy_TwoRequests_ShareAWindowAndKeepTheirStreams()
    {
        static void Block(FakeBatchedSpeculativeModel m) { m.BlockDraftSize = 4; m.BlockDraftCost = 1_000; }
        var dear = RunYieldSteps(YieldBlockOptions, Block, rowCost: 40_000, wrongShare: 0.6, steps: 300, lanes: 2);
        var cheap = RunYieldSteps(YieldBlockOptions, Block, rowCost: 1_000, wrongShare: 0.6, steps: 300, lanes: 2);
        Assert.True(MeanWindow(dear.Windows, skip: 100) < MeanWindow(cheap.Windows, skip: 100),
            $"dear {MeanWindow(dear.Windows, 100):F2} rows, cheap {MeanWindow(cheap.Windows, 100):F2}");
        Assert.InRange(MeanWindow(cheap.Windows, skip: 100), 3.5, 5.0);
    }

    /// <summary>
    /// Four requests in one step, on a trunk whose fixed row budget leaves several sequences five rows each. Under the
    /// measured-cost policy they are offered the trunk's own window, and the table's times for steps of four sequences
    /// decide what they verify: where a row is cheap the windows pass the budget's five rows, and every step drafts (the
    /// table holds the plain price of four sequences, so their governor takes no baseline steps); where a row costs more
    /// than the tokens it can yield nothing is verified past the anchors and the governor parks the drafters, so the
    /// four decode at the price of their one-row steps. Each stream is its plain stream (RunYieldSteps checks it).
    /// </summary>
    [Fact]
    public void YieldPolicy_FourRequests_TakeTheTrunksWindowWhereTheTablePricesItsRowsCheap()
    {
        const int lanes = 4, steps = 300;
        static void Trunk(FakeBatchedSpeculativeModel m)
        {
            m.BlockDraftSize = 7;
            m.BlockDraftCost = 2_000;
            m.MeasuredSequences = [2, 4];
            m.TrunkVerifyRows = 9;
        }
        var offered = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, LookupDisabledForTests = true, OfferTrunkWindow = true };
        var cheap = RunYieldSteps(offered, Trunk, rowCost: 500, wrongShare: 0.15, steps: steps, lanes: lanes);
        Assert.True(MeanWindow(cheap.Windows, skip: 100) > 5.5, $"cheap rows: {MeanWindow(cheap.Windows, 100):F2} rows a sequence");
        Assert.Contains(cheap.Windows, w => w > 5);
        Assert.Equal(0, cheap.PlainPathSteps);
        // No baseline steps: every step's drafters ran (but each request's first, which has no carry yet).
        Assert.True(cheap.Model.BlockDraftCalls >= lanes * (steps - 2), $"{cheap.Model.BlockDraftCalls} drafter passes over {steps} steps of {lanes}");
        double cheapTokens = (double)cheap.Tokens / lanes * YieldStep / cheap.Ticks;
        Assert.True(cheapTokens > 2.5, $"{cheapTokens:F2} tokens a sequence per plain step's time");

        // A row a sequence at 0.6 of the whole step: four rows cost 2.4 steps and yield under four tokens' worth.
        var dear = RunYieldSteps(offered, Trunk, rowCost: 60_000, wrongShare: 0.15, steps: steps, lanes: lanes);
        // Without the operator's switch the budget's five rows stay the cap, whatever the table says of the rows.
        var budget = RunYieldSteps(YieldBlockOptions, Trunk, rowCost: 500, wrongShare: 0.15, steps: steps, lanes: lanes);
        Assert.DoesNotContain(budget.Windows, w => w > 5);
        Assert.True(MeanWindow(dear.Windows, skip: 100) < 1.5, $"dear rows: {MeanWindow(dear.Windows, 100):F2} rows a sequence");
        Assert.True(dear.Model.BlockDraftCalls < lanes * steps / 3, $"{dear.Model.BlockDraftCalls} drafter passes over {steps} steps of {lanes}");
        double dearTokens = (double)dear.Tokens / lanes * YieldStep / dear.Ticks;
        Assert.True(dearTokens > 0.93, $"{dearTokens:F3} tokens a sequence per plain step's time");
    }

    /// <summary>
    /// Four requests whose per-token heads are always wrong, on a trunk whose one-row verify of four costs 1.6 times their
    /// plain decode step. Their governor parks them at the table's plain price for four sequences, and the parked steps
    /// are the plain decode step of the four together, as a lone parked request's are: they run within a few percent of
    /// plain decoding instead of at 0.63 of it. With prompt lookup on and rows too dear for any chain to pay (the fake's
    /// stream repeats, so every step past its first period has a lookup proposal), the parked steps whose proposals the
    /// policy verifies none of are the plain step too, not one-row verifies of the four.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Governor_FourParkedHeadsDecodeOnThePlainStepTogether(bool lookups)
    {
        const int lanes = 4, steps = 600;
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead, LookupDisabledForTests = !lookups };
        var run = RunYieldSteps(options, m =>
        {
            m.DraftCost = 13_000;
            m.VerifyCost = YieldStep * 16 / 10;
            m.MeasuredSequences = [2, 4];
        }, rowCost: lookups ? 60_000 : 13_000, wrongShare: 1.0, steps: steps, lanes: lanes, plainCost: YieldStep);
        Assert.True(run.PlainPathSteps > steps * 3 / 4, $"{run.PlainPathSteps} of {steps} steps took the plain decode path");
        double tokensAStep = (double)run.Tokens / lanes * YieldStep / run.Ticks;
        Assert.True(tokensAStep > 0.9, $"{tokensAStep:F3} tokens a sequence per plain step's time");
        Assert.All(run.Sequences, seq => Assert.True(seq.SpecStats.ParkedSteps > steps / 2, $"{seq.RequestId}: {seq.SpecStats.ParkedSteps} parked steps"));
    }

    /// <summary>An operator's own gate or TS_SPEC_ADAPTIVE=0 keeps the speculator's gate and window: no policy.</summary>
    [Fact]
    public void YieldPolicy_IsOffUnderAnExplicitGateAndWhereTheGovernorDoesNotMeasure()
    {
        var model = new FakeBatchedSpeculativeModel { BlockDraftSize = 7, ResumesAfterGap = true, CostsMeasured = true, VerifyCost = YieldStep };
        ISpeculator Block() => SpeculatorRegistry.Create(model, new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block }, out _)!;
        var on = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block };
        using (var exec = new SpeculativeExecution(model, Block(), null, new SpeculationCostGovernor { Enabled = true }, on))
        {
            Assert.NotNull(exec.Yield);
            Assert.Equal(7, exec.MaxDraftTokens);
            Assert.Equal(0f, exec.DraftGate);
        }
        using (var exec = new SpeculativeExecution(model, Block(), null, new SpeculationCostGovernor { Enabled = false }, on))
        {
            Assert.Null(exec.Yield);
            Assert.Equal(exec.MinDraftProb, exec.DraftGate);
        }
        var gated = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MinDraftProb = 0.35f };
        using (var exec = new SpeculativeExecution(model, Block(), null, new SpeculationCostGovernor { Enabled = true }, gated))
            Assert.Null(exec.Yield);
        // An explicit window stays the cap; the policy chooses inside it.
        var capped = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 3, MaxDraftTokensExplicit = true };
        using (var exec = new SpeculativeExecution(model, SpeculatorRegistry.Create(model, capped, out _)!, null, new SpeculationCostGovernor { Enabled = true }, capped))
        {
            Assert.NotNull(exec.Yield);
            Assert.Equal(3, exec.MaxDraftTokens);
        }
        // No options (a caller that built the execution itself): as before.
        using (var exec = new SpeculativeExecution(model, Block()))
            Assert.Null(exec.Yield);
        // A target whose costs were not measured (no table on disk, none calibrated): the speculator's own window and gate.
        var unmeasured = new FakeBatchedSpeculativeModel { BlockDraftSize = 7, ResumesAfterGap = true };
        using (var exec = new SpeculativeExecution(unmeasured, SpeculatorRegistry.Create(unmeasured, on, out _)!, null,
                   new SpeculationCostGovernor { Enabled = true }, on))
        {
            Assert.Null(exec.Yield);
            Assert.Equal(exec.MinDraftProb, exec.DraftGate);
        }
    }
}
