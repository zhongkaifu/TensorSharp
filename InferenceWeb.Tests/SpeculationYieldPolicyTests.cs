// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The yield policy on its own: what it measures and what it then chooses. No model and no clock: the costs and the
// acceptance are scripted, so every expectation follows from the numbers in the test.
using System;
using System.Linq;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public class SpeculationYieldPolicyTests
{
    private const long Step = 100_000;

    /// <summary>Costs of a lone sequence's step: a one-row step of <see cref="Step"/> ticks and <paramref name="row"/> more a
    /// row, each width measured a few times (the first sample of a width is its graph build and is dropped).</summary>
    private static SpeculationYieldPolicy Measured(long row, int widest = 8, Func<int, long> cost = null)
    {
        var policy = new SpeculationYieldPolicy();
        for (int rows = 1; rows <= widest; rows++)
            for (int sample = 0; sample < 4; sample++)
                policy.RecordStepCost(1, rows, cost?.Invoke(rows) ?? Step + row * (rows - 1));
        return policy;
    }

    private static int Choose(SpeculationYieldPolicy policy, double perPosition, int proposals, int lanes = 1)
    {
        int[] candidates = Enumerable.Range(2, proposals).ToArray();
        return policy.ChooseWindow(lanes, candidates, w =>
        {
            double sum = 0, running = 1;
            for (int j = 1; j < w && j <= proposals; j++) sum += running *= perPosition;
            return sum * lanes;
        });
    }

    [Fact]
    public void Window_IsNarrowWhereARowIsDear_AndWideWhereItIsCheap()
    {
        // Each proposal is accepted half the time given the ones before it: 0.5, 0.25, 0.125 ... expected tokens a row.
        // A row at 30% of a step pays for the first only; a row at 2% pays for five (0.5^5 = 0.031 > 0.02 > 0.5^6).
        Assert.Equal(2, Choose(Measured(row: 30_000), 0.5, proposals: 7));
        Assert.Equal(6, Choose(Measured(row: 2_000), 0.5, proposals: 7));
        // Proposals that are nearly always right are all worth a cheap row, and none is worth a row that costs a step.
        Assert.Equal(8, Choose(Measured(row: 2_000), 0.98, proposals: 7));
        Assert.Equal(1, Choose(Measured(row: 110_000), 0.98, proposals: 7));
    }

    [Fact]
    public void Window_StopsBeforeAWidthThatFallsOffItsKernel_UnlessTheRowsPastItPay()
    {
        // Eight rows cost 3% of a step each; the ninth costs 60% more (a few-row kernel ends there), the rows past it 3%.
        long Cost(int rows) => Step + 3_000 * (rows - 1) + (rows >= 9 ? 60_000 : 0);
        var policy = Measured(0, widest: 16, Cost);
        // Seven likely proposals: the window stops at eight rows. Fifteen: 14 rows past the cliff earn more than it costs.
        Assert.Equal(8, Choose(policy, 0.9, proposals: 8));
        Assert.Equal(16, Choose(policy, 0.97, proposals: 15));
    }

    [Fact]
    public void Window_BeforeAnythingIsMeasured_TakesTheProposalsWorthAnEighthOfAStep()
    {
        var policy = new SpeculationYieldPolicy();
        // 0.5, 0.25, 0.125 (not above the prior's 0.125 a row): two proposals.
        Assert.Equal(3, Choose(policy, 0.5, proposals: 7));
        Assert.Equal(8, Choose(policy, 0.95, proposals: 7));
    }

    [Fact]
    public void TimeIsPricedAtTheRateSpeculationReaches_NotAtPlainDecodings()
    {
        // A row costs 20% of a step. At plain decoding's rate a proposal accepted 22% of the time pays for it...
        var policy = Measured(row: 20_000);
        Assert.Equal(2, Choose(policy, 0.22, proposals: 1));
        // ...but once steps yield three tokens for 1.4 steps of time, that time is worth 2.1 times as many tokens: the same
        // row now costs 0.43 tokens and only a likelier proposal is worth it.
        for (int i = 0; i < 200; i++) policy.RecordStep(1, 3, Step * 14 / 10);
        Assert.Equal(1, Choose(policy, 0.22, proposals: 1));
        Assert.Equal(2, Choose(policy, 0.5, proposals: 1));
        Assert.Equal(3.0 / (Step * 1.4), policy.TokensPerTick(1), 9);
    }

    [Fact]
    public void StepCost_DropsAWidthsFirstSample_CountsAStallAsAFewSteps_AndFollowsAChangeThatHolds()
    {
        var policy = new SpeculationYieldPolicy();
        policy.RecordStepCost(1, 4, 900_000);   // the graph build
        Assert.Equal(0, policy.StepCostSamples(1, 4));
        Assert.Equal(-1, policy.JudgedStepTicks(1, 4, 130_000));
        for (int i = 0; i < 5; i++) policy.RecordStepCost(1, 4, 130_000);
        Assert.Equal(130_000, policy.StepCost(1, 4), 3);
        Assert.Equal(130_000, policy.JudgedStepTicks(1, 4, 130_000));
        // One rebuilt graph: it counts, as four steps' worth at most.
        Assert.Equal(520_000, policy.JudgedStepTicks(1, 4, 7_000_000));
        policy.RecordStepCost(1, 4, 7_000_000);
        Assert.InRange(policy.StepCost(1, 4), 131_000, 200_000);
        for (int i = 0; i < 40; i++) policy.RecordStepCost(1, 4, 130_000);
        Assert.InRange(policy.StepCost(1, 4), 130_000, 136_000);
        // A cost that stays higher is followed.
        for (int i = 0; i < 60; i++) policy.RecordStepCost(1, 4, 300_000);
        Assert.InRange(policy.StepCost(1, 4), 290_000, 300_000);
        // A width whose second run was still dear (ggml-cuda records a graph on its second run) starts over at the third,
        // and is judged from two samples that agree.
        policy.RecordStepCost(1, 8, 2_000_000);
        policy.RecordStepCost(1, 8, 1_900_000);
        policy.RecordStepCost(1, 8, 150_000);
        Assert.Equal(150_000, policy.StepCost(1, 8), 3);
        Assert.Equal(-1, policy.JudgedStepTicks(1, 8, 150_000));
        policy.RecordStepCost(1, 8, 152_000);
        Assert.Equal(152_000, policy.JudgedStepTicks(1, 8, 152_000));
    }

    [Fact]
    public void StepCost_OfAWidthNotMeasured_IsReadOffTheMeasuredOnes()
    {
        var policy = new SpeculationYieldPolicy();
        Assert.Equal(0, policy.StepCost(1, 3));
        for (int i = 0; i < 3; i++) policy.RecordStepCost(1, 1, 100_000);
        // One width: a row past the first at the prior's share of it.
        Assert.Equal(100_000 * (1 + 3 * SpeculationYieldPolicy.PriorRowShare), policy.StepCost(1, 4), 3);
        for (int i = 0; i < 3; i++) policy.RecordStepCost(1, 5, 180_000);
        Assert.Equal(140_000, policy.StepCost(1, 3), 3);    // between two: on their line
        Assert.Equal(240_000, policy.StepCost(1, 8), 3);    // past the widest: on the slope of the two widest
        // Each number of sequences has its own costs.
        Assert.Equal(0, policy.StepCost(2, 3));
    }

    [Fact]
    public void Acceptance_ByConfidence_StartsFromTheDraftersOwnAndFollowsWhatIsObserved()
    {
        var policy = new SpeculationYieldPolicy();
        Assert.Equal(0.9, policy.Calibrated(DraftSource.Speculator, 0.9f), 6);
        // A drafter that says 0.9 and is right one time in five.
        var confidences = new[] { 0.9f, 0.9f, 0.9f, 0.9f, 0.9f };
        for (int i = 0; i < 400; i++)
            policy.RecordWindow(DraftSource.Speculator, confidences, drafted: 5, accepted: i % 5 == 0 ? 1 : 0);
        Assert.InRange(policy.Calibrated(DraftSource.Speculator, 0.9f), 0.12, 0.28);
        // Another bin, and the lookup's proposals, learned nothing from it.
        Assert.Equal(0.35, policy.Calibrated(DraftSource.Speculator, 0.35f), 6);
        Assert.Equal(0.9, policy.Calibrated(DraftSource.Lookup, 0.9f), 6);

        var survival = new double[3];
        policy.PrefixSurvival(DraftSource.Speculator, confidences, 3, survival);
        Assert.True(survival[0] > survival[1] && survival[1] > survival[2]);
        Assert.Equal(survival[0] * survival[0], survival[1], 9);
    }

    [Fact]
    public void Acceptance_ByPosition_ServesADrafterWithNoConfidence_AndAnUntriedPositionStartsFromTheOneBefore()
    {
        var policy = new SpeculationYieldPolicy();
        // Lookup chains of two: the first proposal always accepted, the second never; a third was never proposed.
        for (int i = 0; i < 300; i++)
            policy.RecordWindow(DraftSource.Lookup, null, drafted: 2, accepted: 1);
        Assert.InRange(policy.PositionRate(DraftSource.Lookup, 1), 0.95, 1.0);
        Assert.InRange(policy.PositionRate(DraftSource.Lookup, 2), 0.0, 0.1);
        Assert.Equal(policy.PositionRate(DraftSource.Lookup, 2), policy.PositionRate(DraftSource.Lookup, 3), 9);
        // Chains that then keep everything: the estimates follow within a few dozen windows.
        for (int i = 0; i < 120; i++)
            policy.RecordWindow(DraftSource.Lookup, null, drafted: 4, accepted: 4);
        Assert.InRange(policy.PositionRate(DraftSource.Lookup, 2), 0.85, 1.0);
        Assert.InRange(policy.PositionRate(DraftSource.Lookup, 6), 0.8, 1.0);
    }

    [Fact]
    public void Acceptance_AWindowAStopCutShort_DoesNotCountTheNextProposalAsRefused()
    {
        var refused = new SpeculationYieldPolicy();
        var stopped = new SpeculationYieldPolicy();
        for (int i = 0; i < 100; i++)
        {
            refused.RecordWindow(DraftSource.Lookup, null, drafted: 3, accepted: 1);
            stopped.RecordWindow(DraftSource.Lookup, null, drafted: 3, accepted: 1, cutShort: true);
        }
        Assert.InRange(refused.PositionRate(DraftSource.Lookup, 2), 0.0, 0.15);
        // Nothing was learned about position two: it starts from position one's rate.
        Assert.Equal(stopped.PositionRate(DraftSource.Lookup, 1), stopped.PositionRate(DraftSource.Lookup, 2), 9);
    }

    [Fact]
    public void DraftPlan_AChainStopsWhereItsStepsCostMoreThanTheyYield()
    {
        // A per-token head: each drafted token costs a head pass (13% of a step) and a verify row (13%). Acceptance by
        // position 0.4 each: the first token yields 0.4 for its row, the second 0.16 for a row and a head pass (0.26).
        var policy = Measured(row: 13_000);
        for (int k = 1; k <= 8; k++)
            for (int sample = 0; sample < 4; sample++)
                policy.RecordDraftCost(k, 13_000 * k);
        for (int i = 0; i < 400; i++)
            policy.RecordWindow(DraftSource.Speculator, null, drafted: 8, accepted: CountAccepted(i, 0.4));
        Assert.Equal(1, policy.PlanDraftTokens(DraftSource.Speculator, 1, maxTokens: 8, perToken: true));

        // The same head on text it predicts nine times in ten: every token of the chain pays.
        var easy = Measured(row: 13_000);
        for (int k = 1; k <= 8; k++)
            for (int sample = 0; sample < 4; sample++)
                easy.RecordDraftCost(k, 13_000 * k);
        for (int i = 0; i < 400; i++)
            easy.RecordWindow(DraftSource.Speculator, null, drafted: 8, accepted: CountAccepted(i, 0.93));
        Assert.InRange(easy.PlanDraftTokens(DraftSource.Speculator, 1, maxTokens: 8, perToken: true), 6, 8);
    }

    [Fact]
    public void DraftPlan_ABlockMadeInOnePassIsAskedForWhole_UnlessItsWidthIsMeasuredToCost()
    {
        var policy = Measured(row: 30_000);
        for (int i = 0; i < 200; i++)
            policy.RecordWindow(DraftSource.Speculator, null, drafted: 7, accepted: CountAccepted(i, 0.5));
        // Its tokens cost nothing more: all of them, whatever the windows turn out to verify.
        Assert.Equal(7, policy.PlanDraftTokens(DraftSource.Speculator, 1, maxTokens: 7, perToken: false));
        // A block whose pass is measured to cost 10% of a step more a token: only the tokens whose rows pay.
        for (int k = 1; k <= 7; k++)
            for (int sample = 0; sample < 4; sample++)
                policy.RecordDraftCost(k, 20_000 + 10_000 * k);
        Assert.InRange(policy.PlanDraftTokens(DraftSource.Speculator, 1, maxTokens: 7, perToken: false), 1, 2);
    }

    /// <summary>How many of a window's proposals are accepted when each is with probability <paramref name="p"/> given the
    /// ones before it: a fixed pseudo-random draw per (window, position).</summary>
    private static int CountAccepted(int window, double p)
    {
        int accepted = 0;
        for (int j = 0; j < 8; j++)
        {
            uint h = (uint)(window * 7919 + j * 104729 + 12345);
            h ^= h >> 13; h *= 0x5bd1e995; h ^= h >> 15;
            if ((h % 10_000) / 10_000.0 >= p) break;
            accepted++;
        }
        return accepted;
    }
}
