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
            SoloVerifyRows = 9,
        };
        configure(model);
        ScriptWrongDrafts(model, prompt, steps * 10, wrongShare);
        var pool = new BlockPool(lanes * 400, BlockSize, BlockSize * 4);
        var scheduler = new ContinuousBatchScheduler(new SchedulerConfig { Speculation = options, StopRepetition = false }, pool);
        var executor = new BatchExecutor(model, pool, scheduler) { Timestamp = clock.Read };
        var work = new List<ScheduledSequenceWork>();
        for (int lane = 0; lane < lanes; lane++)
        {
            string id = $"yield-{lane}";
            var seq = new SequenceState(id, Enumerable.Range(1, prompt).ToList(), steps * 10, BlockSize, SamplingConfig.Greedy);
            foreach (var block in pool.AllocateNew(400)!) seq.BlockTable.AppendBlock(block);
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

    private static SpeculationOptions YieldBlockOptions => new() { Enabled = true, SpeculatorName = SpeculatorRegistry.Block };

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
        var dear = RunYieldSteps(YieldBlockOptions, m => m.BlockDraftSize = 7, rowCost: 30_000, wrongShare: 0.5, steps: 400);
        var cheap = RunYieldSteps(YieldBlockOptions, m => m.BlockDraftSize = 7, rowCost: 2_000, wrongShare: 0.5, steps: 400);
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
        var measured = RunYieldSteps(YieldBlockOptions, m => m.BlockDraftSize = 7, rowCost, wrongShare, steps: 400);
        var whole = RunYieldSteps(
            new SpeculationOptions
            {
                Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 7, MaxDraftTokensExplicit = true,
                MinDraftProb = 0f, GovernorDisabledForTests = true,
            },
            m => m.BlockDraftSize = 7, rowCost, wrongShare, steps: 400);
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
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead };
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
    /// Every window width's first two verifies cost twenty steps (a graph built, then recorded), the one-row step's among
    /// them. Judged on those, plain decoding read several times its cost and any drafter "won"; a winning one's own cold
    /// windows read as losses. The governor judges what the widths usually cost: the drafter that loses is parked, the one
    /// that wins keeps drafting, and the reported plain cost is the step's.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void YieldPolicy_GovernorJudgesUsualStepCosts_NotTheStepsThatBuildGraphs(bool winning)
    {
        // A block whose pass costs 60% of a step. Right 9 times in 10 it pays; right 1 time in 10 it never does.
        var run = RunYieldSteps(YieldBlockOptions, m =>
        {
            m.BlockDraftSize = 7;
            m.BlockDraftCost = 60_000;
            m.ColdVerifyCost = 20 * YieldStep;
        }, rowCost: 5_000, wrongShare: winning ? 0.1 : 0.9, steps: 400);
        var stats = run.Sequences[0].SpecStats;
        int drafting = run.Windows.Skip(100).Count(w => w > 1);
        if (winning)
            Assert.True(drafting > 240, $"a winning drafter verified drafts on {drafting} of the last 300 steps");
        else
            Assert.True(run.Model.BlockDraftCalls < 120, $"a losing drafter ran {run.Model.BlockDraftCalls} passes in 400 steps");
        Assert.InRange(stats.PlainMsPerToken * System.Diagnostics.Stopwatch.Frequency / 1000.0, YieldStep * 0.95, YieldStep * 1.3);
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
        var options = new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.DraftHead };
        var run = RunYieldSteps(options, m =>
        {
            m.DraftCost = 13_000;
            m.VerifyCost = YieldStep * 16 / 10;
        }, rowCost: 13_000, wrongShare: 1.0, steps: 600);
        Assert.True(run.PlainPathSteps > 450, $"{run.PlainPathSteps} of 600 steps took the plain decode path");
        double tokensAStep = (double)run.Tokens * YieldStep / run.Ticks;
        Assert.True(tokensAStep > 0.9, $"{tokensAStep:F3} tokens a plain step's time");
        var stats = run.Sequences[0].SpecStats;
        Assert.InRange(stats.PlainMsPerToken * System.Diagnostics.Stopwatch.Frequency / 1000.0, YieldStep * 0.99, YieldStep * 1.06);
        Assert.True(stats.PlainSteps >= run.PlainPathSteps);
    }

    /// <summary>Two requests in one step: one window for both, chosen from what both are expected to keep; each stream is its
    /// own plain stream.</summary>
    [Fact]
    public void YieldPolicy_TwoRequests_ShareAWindowAndKeepTheirStreams()
    {
        var dear = RunYieldSteps(YieldBlockOptions, m => m.BlockDraftSize = 4, rowCost: 40_000, wrongShare: 0.6, steps: 300, lanes: 2);
        var cheap = RunYieldSteps(YieldBlockOptions, m => m.BlockDraftSize = 4, rowCost: 1_000, wrongShare: 0.6, steps: 300, lanes: 2);
        Assert.True(MeanWindow(dear.Windows, skip: 100) < MeanWindow(cheap.Windows, skip: 100),
            $"dear {MeanWindow(dear.Windows, 100):F2} rows, cheap {MeanWindow(cheap.Windows, 100):F2}");
        Assert.InRange(MeanWindow(cheap.Windows, skip: 100), 3.5, 5.0);
    }

    /// <summary>An operator's own gate or TS_SPEC_ADAPTIVE=0 keeps the speculator's gate and window: no policy.</summary>
    [Fact]
    public void YieldPolicy_IsOffUnderAnExplicitGateAndWhereTheGovernorDoesNotMeasure()
    {
        var model = new FakeSpeculativeModel { BlockDraftSize = 7, ResumesAfterGap = true };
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
    }
}
