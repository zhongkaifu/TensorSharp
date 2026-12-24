// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The yield policy on its own: what it reads (a cost table and its own counters) and what it then chooses. No model and
// no clock: the costs and the acceptance are scripted, so every expectation follows from the numbers in the test.
using System;
using System.Linq;
using TensorSharp.Runtime.Speculative;
using Xunit;

namespace InferenceWeb.Tests;

public class SpeculationYieldPolicyTests
{
    private const long Step = 100_000;

    /// <summary>A policy over a table of a lone sequence's step: a one-row step of <see cref="Step"/> microseconds and
    /// <paramref name="row"/> more a row (or <paramref name="cost"/> of the rows), measured up to <paramref name="widest"/>.</summary>
    private static SpeculationYieldPolicy Measured(long row, int widest = 8, Func<int, long> cost = null,
        Action<SpeculationCostTable> more = null)
    {
        var table = new SpeculationCostTable { Identity = "test" };
        for (int rows = 1; rows <= widest; rows++)
            table.StepMicros[rows] = cost?.Invoke(rows) ?? Step + row * (rows - 1);
        more?.Invoke(table);
        return new SpeculationYieldPolicy { Costs = table };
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
    public void Window_NeverTakesAWidthTheDeviceCannotVerify()
    {
        var policy = Measured(row: 1_000, widest: 16, more: t => { for (int r = 9; r <= 16; r++) t.StepMicros[r] = SpeculationCostTable.Unavailable; });
        Assert.Equal(8, Choose(policy, 0.99, proposals: 15));
        Assert.False(policy.Costs.CanVerify(12));
        // Two sequences' windows are rows in all: four rows each is the most eight rows allow.
        Assert.Equal(4, Choose(policy, 0.99, proposals: 7, lanes: 2));
    }

    [Fact]
    public void TimeIsPricedAtTheRateSpeculationReaches_NotAtPlainDecodings()
    {
        // A row costs 20% of a step. At plain decoding's rate a proposal accepted 22% of the time pays for it...
        var policy = Measured(row: 20_000, more: t => t.StepMicros[3] = 140_000);
        Assert.Equal(2, Choose(policy, 0.22, proposals: 1));
        // ...but once steps yield three tokens for 1.4 steps of time, that time is worth 2.1 times as many tokens: the same
        // row now costs 0.43 tokens and only a likelier proposal is worth it.
        for (int i = 0; i < 200; i++) policy.RecordStep(1, tokens: 3, window: 3, draftTokens: 0);
        Assert.Equal(1, Choose(policy, 0.22, proposals: 1));
        Assert.Equal(2, Choose(policy, 0.5, proposals: 1));
        double ticksPerMicro = System.Diagnostics.Stopwatch.Frequency / 1e6;
        Assert.Equal(3.0 / (Step * 1.4 * ticksPerMicro), policy.TokensPerTick(1), 12);
    }

    [Fact]
    public void ACopysRate_PricesNeitherTheDraftersRows_NorTheCopysOwn()
    {
        // A row costs 10% of a step. The drafter's steps make 2 tokens in 1.3 steps of time, so a row is worth 0.15 tokens.
        var policy = Measured(row: 10_000, widest: 16);
        for (int i = 0; i < 100; i++) policy.RecordStep(1, tokens: 2, window: 4, draftTokens: 0);
        double drafting = policy.TokensPerTick(1);
        double ticksPerMicro = System.Diagnostics.Stopwatch.Frequency / 1e6;
        Assert.Equal(2.0 / (Step * 1.3 * ticksPerMicro), drafting, 12);
        // A copy then makes 16 tokens in 2.5 steps. At that rate a row would cost 0.64 tokens: the text after the copy would
        // verify none of the drafter's proposals until the copy had decayed out of the rate, and the copy itself would give
        // up its last rows for a chance of 3% a token that it ends.
        for (int i = 0; i < 100; i++) policy.RecordStep(1, tokens: 16, window: 16, draftTokens: 0, copied: true);
        Assert.Equal(drafting, policy.TokensPerTick(1));
        Assert.Equal(3, Choose(policy, 0.4, proposals: 7));      // 0.4 and 0.16 of a token pay, 0.064 does not
        Assert.Equal(16, Choose(policy, 0.97, proposals: 15));
        var charged = Measured(row: 10_000, widest: 16);
        for (int i = 0; i < 100; i++) charged.RecordStep(1, tokens: 16, window: 16, draftTokens: 0);
        Assert.Equal(1, Choose(charged, 0.4, proposals: 7));
        Assert.Equal(15, Choose(charged, 0.97, proposals: 15));
        // Of several sequences the copy's tokens are made in the same time as the others': the step counts whole.
        double before = policy.TokensPerTick(2);
        for (int i = 0; i < 100; i++) policy.RecordStep(2, tokens: 18, window: 16, draftTokens: 0, copied: true);
        Assert.True(policy.TokensPerTick(2) > before);
        Assert.Equal(drafting, policy.TokensPerTick(1));
    }

    [Fact]
    public void Costs_OfACountNotMeasured_AreReadOffTheMeasuredOnes()
    {
        var table = new SpeculationCostTable();
        Assert.Equal(0, table.StepTicks(3));
        double ticksPerMicro = System.Diagnostics.Stopwatch.Frequency / 1e6;
        table.StepMicros[1] = 100_000;
        table.StepMicros[5] = 180_000;
        Assert.Equal(140_000 * ticksPerMicro, table.StepTicks(3), 3);    // between two: on their line
        Assert.Equal(240_000 * ticksPerMicro, table.StepTicks(8), 3);    // past the widest: on the slope of the two widest
        table.StepMicros[9] = SpeculationCostTable.Unavailable;
        Assert.True(double.IsPositiveInfinity(table.StepTicks(9)));
        // A chain's passes are in proportion to their tokens, a block's pass the same at any width.
        table.DraftMicros[4] = 8_000;
        table.DraftsPerToken = true;
        Assert.Equal(4_000 * ticksPerMicro, table.DraftTicks(2), 3);
        Assert.Equal(12_000 * ticksPerMicro, table.DraftTicks(6), 3);
        table.DraftsPerToken = false;
        Assert.Equal(8_000 * ticksPerMicro, table.DraftTicks(2), 3);
        Assert.Equal(8_000 * ticksPerMicro, table.DraftTicks(7), 3);
        // The plain decode step, where it was measured apart from the one-row verify.
        Assert.Equal(table.StepTicks(1), table.PlainTicks, 3);
        table.PlainMicros = 60_000;
        Assert.Equal(60_000 * ticksPerMicro, table.PlainTicks, 3);
    }

    [Fact]
    public void CostTable_IsKeptOnDiskForItsIdentity_AndABuildNeverReadsAnothers()
    {
        string dir = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "ts-spec-costs-" + Guid.NewGuid().ToString("N"));
        try
        {
            var table = new SpeculationCostTable { Identity = "model.gguf|123|arch|block(7)x7|ggml_metal|host|build-a", DraftsPerToken = false, PlainMicros = 17_200 };
            table.StepMicros[1] = 17_500; table.StepMicros[2] = 22_900; table.StepMicros[5] = 29_600; table.StepMicros[9] = SpeculationCostTable.Unavailable;
            table.DraftMicros[7] = 5_200;
            string path = System.IO.Path.Combine(dir, "t.json");
            Assert.True(table.TrySave(path));
            SpeculationCostTable read = SpeculationCostTable.TryLoad(path, table.Identity);
            Assert.NotNull(read);
            Assert.Equal(table.StepMicros, read.StepMicros);
            Assert.Equal(table.DraftMicros, read.DraftMicros);
            Assert.Equal((17_200L, false, path), (read.PlainMicros, read.DraftsPerToken, read.Source));
            // Another build (or device, or drafter) is another identity: it measures its own.
            Assert.Null(SpeculationCostTable.TryLoad(path, table.Identity.Replace("build-a", "build-b")));
            Assert.Null(SpeculationCostTable.TryLoad(System.IO.Path.Combine(dir, "none.json"), table.Identity));
            System.IO.File.WriteAllText(path, "{ not json");
            Assert.Null(SpeculationCostTable.TryLoad(path, table.Identity));
            Assert.Equal(32, SpeculationCostTable.BuildId.Length);
            Assert.Contains("17.5", read.Describe());
        }
        finally
        {
            if (System.IO.Directory.Exists(dir)) System.IO.Directory.Delete(dir, recursive: true);
        }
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
        Assert.InRange(policy.Calibrated(DraftSource.Speculator, 0.9f), 0.12, 0.33);
        // A new request keeps half of what was counted: the estimate moves halfway back to the drafter's own word.
        double before = policy.Calibrated(DraftSource.Speculator, 0.9f);
        policy.NewRequest();
        Assert.InRange(policy.Calibrated(DraftSource.Speculator, 0.9f), before + 0.02, 0.6);
        // Another bin, and the lookup's proposals, learned nothing from it.
        Assert.Equal(0.35, policy.Calibrated(DraftSource.Speculator, 0.35f), 6);
        Assert.Equal(0.9, policy.Calibrated(DraftSource.Lookup, 0.9f), 6);

        var survival = new double[3];
        policy.PrefixSurvival(DraftSource.Speculator, confidences, 3, survival);
        Assert.True(survival[0] > survival[1] && survival[1] > survival[2]);
    }

    [Fact]
    public void Acceptance_AConfidenceThatHoldsEarlyAndNotLate_IsCorrectedByPosition()
    {
        // The drafter says 0.9 at every position; its first two proposals are always kept, its third never.
        var policy = new SpeculationYieldPolicy();
        var confidences = new[] { 0.9f, 0.9f, 0.9f, 0.9f };
        for (int i = 0; i < 200; i++)
            policy.RecordWindow(DraftSource.Speculator, confidences, drafted: 4, accepted: 2);
        var survival = new double[4];
        policy.PrefixSurvival(DraftSource.Speculator, confidences, 4, survival);
        Assert.InRange(survival[1], 0.8, 1.0);
        Assert.InRange(survival[2], 0.0, 0.12);
        Assert.InRange(policy.PositionCorrection(DraftSource.Speculator, 1), 1.0, 1.6);
        Assert.InRange(policy.PositionCorrection(DraftSource.Speculator, 3), 0.0, 0.15);
        // A window stops after the second proposal where a row costs a tenth of a step.
        Assert.Equal(3, Measured(row: 10_000).ChooseWindow(1, new[] { 2, 3, 4, 5 }, w => survival.Take(w - 1).Sum()));
    }

    [Fact]
    public void Acceptance_ByPosition_ServesADrafterWithNoConfidence_AndAnUntriedPositionStartsFromTheOneBefore()
    {
        var policy = new SpeculationYieldPolicy();
        // Lookup chains of two: the first proposal always accepted, the second never; a third was never proposed.
        for (int i = 0; i < 300; i++)
            policy.RecordWindow(DraftSource.Lookup, null, drafted: 2, accepted: 1);
        Assert.InRange(policy.PositionRate(DraftSource.Lookup, 1), 0.88, 1.0);
        Assert.InRange(policy.PositionRate(DraftSource.Lookup, 2), 0.0, 0.2);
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
        Assert.InRange(refused.PositionRate(DraftSource.Lookup, 2), 0.0, 0.2);
        // Nothing was learned about position two: it starts from position one's rate.
        Assert.Equal(stopped.PositionRate(DraftSource.Lookup, 1), stopped.PositionRate(DraftSource.Lookup, 2), 9);
    }

    [Fact]
    public void Acceptance_AnEstimateUnderARowsCostIsTriedAgainOnceItIsOld_AndAnHonestOneIsBelieved()
    {
        // A drafter that says it is sure and is right one time in four, where a row costs half a step.
        var policy = Measured(row: 50_000);
        var sure = new[] { 1f };
        for (int i = 0; i < 80; i++)
            policy.RecordWindow(DraftSource.Speculator, sure, drafted: 1, accepted: i % 4 == 0 ? 1 : 0);
        double known = policy.Calibrated(DraftSource.Speculator, 1f);
        Assert.InRange(known, 0.3, 0.45);
        // Fresh evidence: its first row does not pay, even a standard deviation above the estimate.
        Assert.False(policy.Pays(1, 2, policy.OptimisticFirst(DraftSource.Speculator, sure)));
        // Forty steps of proposals nobody verified: the evidence is old, the estimate is back near the drafter's word,
        // and one row is tried again.
        for (int i = 0; i < 40; i++) policy.RecordUnverified(DraftSource.Speculator);
        Assert.True(policy.Calibrated(DraftSource.Speculator, 1f) > known + 0.15);
        Assert.True(policy.Pays(1, 2, policy.OptimisticFirst(DraftSource.Speculator, sure)));

        // A drafter that says "one in ten" and is right one in ten is believed: nothing drifts, nothing is tried.
        var honest = Measured(row: 50_000);
        var doubtful = new[] { 0.1f };
        for (int i = 0; i < 80; i++)
            honest.RecordWindow(DraftSource.Speculator, doubtful, drafted: 1, accepted: i % 10 == 0 ? 1 : 0);
        for (int i = 0; i < 200; i++) honest.RecordUnverified(DraftSource.Speculator);
        Assert.False(honest.Pays(1, 2, honest.OptimisticFirst(DraftSource.Speculator, doubtful)));
    }

    [Fact]
    public void DraftPlan_AChainStopsWhereItsStepsCostMoreThanTheyYield()
    {
        // A per-token head: each drafted token costs a head pass (13% of a step) and a verify row (13%). Acceptance by
        // position 0.4 each: the first token yields 0.4 for its row, the second 0.16 for a row and a head pass (0.26).
        static void Chain(SpeculationCostTable t)
        {
            t.DraftsPerToken = true;
            for (int k = 1; k <= 8; k++) t.DraftMicros[k] = 13_000 * k;
        }
        var policy = Measured(row: 13_000, widest: 9, more: Chain);
        for (int i = 0; i < 400; i++)
            policy.RecordWindow(DraftSource.Speculator, null, drafted: 8, accepted: CountAccepted(i, 0.4));
        Assert.Equal(1, policy.PlanDraftTokens(DraftSource.Speculator, 1, maxTokens: 8, perToken: true));

        // The same head on text it predicts nine times in ten: every token of the chain pays.
        var easy = Measured(row: 13_000, widest: 9, more: Chain);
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
        var widthCosts = Measured(row: 30_000, more: t => { for (int k = 1; k <= 7; k++) t.DraftMicros[k] = 20_000 + 10_000 * k; });
        for (int i = 0; i < 200; i++)
            widthCosts.RecordWindow(DraftSource.Speculator, null, drafted: 7, accepted: CountAccepted(i, 0.5));
        Assert.InRange(widthCosts.PlanDraftTokens(DraftSource.Speculator, 1, maxTokens: 7, perToken: false), 1, 2);
    }

    [Fact]
    public void TheSameRequestsTakeTheSameChoices_WhateverTheClockReads()
    {
        // Two policies over one table, fed the same windows: nothing they are asked can differ, since no time is recorded.
        SpeculationYieldPolicy One() => Measured(row: 20_000, more: t => t.DraftMicros[7] = 30_000);
        var a = One();
        var b = One();
        var confidences = new[] { 0.9f, 0.8f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f };
        var sa = new double[7];
        var sb = new double[7];
        for (int i = 0; i < 300; i++)
        {
            int accepted = CountAccepted(i, 0.6);
            foreach (var p in new[] { a, b })
            {
                p.RecordWindow(DraftSource.Speculator, confidences, 7, Math.Min(7, accepted));
                p.RecordStep(1, 1 + Math.Min(7, accepted), window: 8, draftTokens: 7);
                p.RecordDrafterWorth(1, Math.Min(7, accepted), 8, 7);
            }
            a.PrefixSurvival(DraftSource.Speculator, confidences, 7, sa);
            b.PrefixSurvival(DraftSource.Speculator, confidences, 7, sb);
            Assert.Equal(sa, sb);
            Assert.Equal(Choose(a, 0.6, 7), Choose(b, 0.6, 7));
            Assert.Equal(a.DrafterWorth, b.DrafterWorth);
            Assert.Equal(a.ModeledStepTicks(1, 8, 7), b.ModeledStepTicks(1, 8, 7));
        }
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

    private static SpeculationCostTable LaneTable()
    {
        // One sequence: 10 ms and 1 ms a row more. Two sequences: 12 ms and 3 ms for a row each more; four: 16 ms and 4 ms.
        var table = new SpeculationCostTable { Identity = "lanes", PlainMicros = 9_000 };
        for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++)
            table.StepMicros[rows] = 10_000 + 1_000 * (rows - 1);
        table.DraftMicros[4] = 2_000;
        var two = new SpeculationCostTable.Batch(2) { PlainMicros = 11_000 };
        var four = new SpeculationCostTable.Batch(4) { PlainMicros = 13_000 };
        foreach (int rows in new[] { 1, 2, 4 })
        {
            two.StepMicros[rows] = 12_000 + 3_000 * (rows - 1);
            four.StepMicros[rows] = 16_000 + 4_000 * (rows - 1);
        }
        four.DraftMicros[4] = 5_000;
        table.Batches.Add(two);
        table.Batches.Add(four);
        return table;
    }

    private static double Ms(double ticks) => ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    /// <summary>A step of several sequences is priced at what was measured for that many: at a measured count its own
    /// times (by rows a sequence, read between and past the measured widths as one sequence's are), between two counts on
    /// their line, past the largest on the slope of the two largest. The plain step and the draft pass likewise.</summary>
    [Fact]
    public void CostTable_PricesAStepOfSeveralSequencesFromTheCountsItMeasured()
    {
        SpeculationCostTable table = LaneTable();
        Assert.Equal(13.0, Ms(table.StepTicks(1, 4)), 6);
        Assert.Equal(15.0, Ms(table.StepTicks(2, 2)), 6);
        Assert.Equal(18.0, Ms(table.StepTicks(2, 3)), 6);            // between the measured widths of two sequences
        Assert.Equal(27.0, Ms(table.StepTicks(2, 6)), 6);            // past the widest, on the slope of the widest two
        Assert.Equal(14.0, Ms(table.StepTicks(3, 1)), 6);            // between two and four sequences
        Assert.Equal(20.0, Ms(table.StepTicks(4, 2)), 6);
        Assert.Equal(24.0, Ms(table.StepTicks(8, 1)), 6);            // past four sequences: 2 ms a sequence, as from two to four
        Assert.Equal(30.0, Ms(table.StepTicks(8, 2)), 6);
        Assert.Equal(9.0, Ms(table.PlainStepTicks(1)), 6);
        Assert.Equal(12.0, Ms(table.PlainStepTicks(3)), 6);
        Assert.Equal(15.0, Ms(table.PlainStepTicks(6)), 6);
        // The pass that drafts for four was measured; for two it is read between one sequence's and four's.
        Assert.Equal(5.0, Ms(table.DraftTicks(4, 4)), 6);
        Assert.Equal(3.0, Ms(table.DraftTicks(2, 4)), 6);

        // A width the device could not verify for four sequences is never chosen for four or more, and is for fewer.
        table.Batches[1].StepMicros[4] = SpeculationCostTable.Unavailable;
        Assert.True(double.IsInfinity(table.StepTicks(4, 4)) && double.IsInfinity(table.StepTicks(4, 5)) && double.IsInfinity(table.StepTicks(6, 4)));
        Assert.False(double.IsInfinity(table.StepTicks(2, 4)));
        Assert.False(double.IsInfinity(table.StepTicks(4, 2)));

        // A table of one sequence's steps alone: that many rows in all of one sequence, a pass a sequence.
        var single = new SpeculationCostTable { Identity = "single" };
        for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++)
            single.StepMicros[rows] = 10_000 + 1_000 * (rows - 1);
        single.DraftMicros[4] = 2_000;
        Assert.Equal(17.0, Ms(single.StepTicks(4, 2)), 6);
        Assert.Equal(13.0, Ms(single.PlainStepTicks(4)), 6);
        Assert.Equal(8.0, Ms(single.DraftTicks(4, 4)), 6);
    }

    /// <summary>The measured counts of sequences are kept with the table: a later launch reads the same steps of several.</summary>
    [Fact]
    public void CostTable_KeepsItsStepsOfSeveralSequencesOnDisk()
    {
        string dir = Directory.CreateTempSubdirectory("ts-spec-lanes-").FullName;
        try
        {
            SpeculationCostTable table = LaneTable();
            string path = SpeculationCostTable.PathFor(dir, table.Identity)!;
            Assert.True(table.TrySave(path));
            SpeculationCostTable read = SpeculationCostTable.TryLoad(path, table.Identity)!;
            Assert.NotNull(read);
            Assert.Equal(2, read.Batches.Count);
            for (int b = 0; b < 2; b++)
            {
                Assert.Equal(table.Batches[b].Sequences, read.Batches[b].Sequences);
                Assert.Equal(table.Batches[b].PlainMicros, read.Batches[b].PlainMicros);
                Assert.Equal(table.Batches[b].StepMicros, read.Batches[b].StepMicros);
                Assert.Equal(table.Batches[b].DraftMicros, read.Batches[b].DraftMicros);
            }
            Assert.Contains("4 sequences", read.Describe());
            // A table written in the format before steps of several sequences were measured is measured again.
            File.WriteAllText(path, File.ReadAllText(path).Replace($"\"version\": {SpeculationCostTable.FormatVersion}", "\"version\": 1"));
            Assert.Null(SpeculationCostTable.TryLoad(path, table.Identity));
        }
        finally { Directory.Delete(dir, recursive: true); }
    }

    /// <summary>
    /// The policy's choices for a step of several sequences read the times measured for that many. Four sequences whose
    /// rows are cheap beside their step verify the wide window that one sequence's table, read as sixteen rows of one
    /// sequence, would have priced out; and one sequence's plan weighs its own drafts against its share of the rows.
    /// </summary>
    [Fact]
    public void Policy_SizesAStepOfSeveralSequencesFromTheirMeasuredSteps()
    {
        // One sequence: 10 ms, and 5 ms a row more (a row is half a step). Four sequences: 12 ms and 0.4 ms for a row each more.
        var table = new SpeculationCostTable { Identity = "cheap-batches" };
        for (int rows = 1; rows <= SpeculationCostTable.MaxRows; rows++)
            table.StepMicros[rows] = 10_000 + 5_000 * (rows - 1);
        var policy = new SpeculationYieldPolicy { Costs = table };
        int[] candidates = [2, 3, 4, 5];
        // Four sequences, each expected to keep 0.5 of a first draft, 0.25 of a second, ...
        double Expected(int window) => 4 * (1 - Math.Pow(0.5, window - 1));
        Assert.Equal(1, policy.ChooseWindow(4, candidates, Expected));     // sixteen rows of one sequence: nothing pays

        var four = new SpeculationCostTable.Batch(4) { PlainMicros = 11_000 };
        for (int rows = 1; rows <= 5; rows++)
            four.StepMicros[rows] = 12_000 + 400 * (rows - 1);
        table.Batches.Add(four);
        Assert.Equal(12.4, Ms(policy.StepCost(4, 2)), 6);
        Assert.Equal(11.0, Ms(policy.ModeledPlainStepTicks(4)), 3);
        Assert.True(policy.ChooseWindow(4, candidates, Expected) >= 4, "cheap measured rows: a wide window");
        // A per-token chain for four: its plan charges one sequence a quarter of the step's rows and of the pass.
        table.DraftsPerToken = true;
        table.DraftMicros[1] = 300;
        Assert.True(policy.PlanDraftTokens(DraftSource.Speculator, 4, 8, perToken: true) >= 2);
    }
}
