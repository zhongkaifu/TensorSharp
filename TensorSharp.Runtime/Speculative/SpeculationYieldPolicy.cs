// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>Where a step's proposals came from: the acceptance of each is learned apart.</summary>
    public enum DraftSource
    {
        /// <summary>The request's speculator (a draft head's chain, a block drafter's block, an n-gram lookup).</summary>
        Speculator = 0,
        /// <summary>A chain copied from the request's own context (the tokens that followed an earlier occurrence of its
        /// last tokens), proposed beside a learned drafter. Its acceptance is learned per class of match length
        /// (<see cref="SpeculationYieldPolicy.MatchClasses"/>).</summary>
        Lookup = 1,
    }

    /// <summary>
    /// How much to draft and how many rows to verify, from what this model, drafter and device MEASURE - the cost of a
    /// verify step at each width and the acceptance its proposals actually get - instead of a window and a confidence gate
    /// tuned on one machine.
    ///
    /// A verify row is worth taking while the tokens it is expected to yield exceed the tokens the time it costs would
    /// have yielded otherwise: a window of w rows is worth  sum of P(draft j accepted with all before it), j &lt; w,  minus
    /// rate x (cost(w) - cost(1)),  where rate is the tokens a tick this (model, drafter, device) decodes at (never under
    /// plain decoding's). The window with the largest worth is verified; when none is positive the step verifies its
    /// anchor alone. Where a row is expensive (few-row kernels that re-read the weights per row) the windows come out
    /// narrow, and they widen by themselves when the kernels under them get cheaper: nothing here names a model, a
    /// backend or a quantization.
    ///
    /// Costs are step times by window width, kept apart for each number of sequences a step serves: an average over a
    /// width's recent steps that drops its first (its graph is built then) and counts a stalled or rebuilt step as a few
    /// steps' worth. A graph rebuilt at every cache bucket therefore stays in its width's cost, and a width used only now
    /// and then is as dear as it really is: the windows settle on few widths where each one's graphs are dear to make. A
    /// width not measured yet is read off its measured neighbours, and before anything is measured a row is taken to cost
    /// <see cref="PriorRowShare"/> of a step, which the first verifies replace.
    ///
    /// Acceptance is the measured rate at which a proposal is accepted GIVEN that every proposal before it was: by the
    /// drafter's own confidence where it reports one (ten bins, each starting from the confidence itself), by position
    /// where it does not (each position starting from the rate of the one before it). Both decay, so the estimates follow
    /// the text being written.
    ///
    /// The policy changes which rows are computed, never what a row computes: every emitted token is still drawn from a
    /// trunk row, so the output is the one plain decoding gives. It is shared the way the cost governor is (one per
    /// executor and drafter profile) and lives on it (<see cref="SpeculationCostGovernor.Yield"/>): the governor still
    /// decides WHETHER to draft, against plain decoding, and this decides how much.
    /// </summary>
    public sealed class SpeculationYieldPolicy
    {
        /// <summary>The widest window: an anchor and <see cref="SpeculationOptions.MaxAllowedDraftTokens"/> drafts.</summary>
        public const int MaxRows = SpeculationOptions.MaxAllowedDraftTokens + 1;

        /// <summary>What a verify row is taken to cost, as a share of a one-row step, until a multi-row step has been
        /// measured: an eighth, about what a decode step that reads every weight once spends per further row on a GPU. Only
        /// the first few steps of a process read it.</summary>
        public const double PriorRowShare = 0.125;

        /// <summary>Weight of a new cost sample once a width has ten (the first ones are averaged).</summary>
        private const double CostBlend = 0.1;

        /// <summary>A sample counts as at most this many times its width's average (a stall, a rebuilt graph).</summary>
        private const double ClipFactor = 4.0;

        /// <summary>A sample under 1/this of its width's average starts the average over.</summary>
        private const double LowFactor = 2.0;

        /// <summary>Decay of the acceptance counts per recorded window (a half-life of ~34 windows).</summary>
        private const double AcceptanceDecay = 0.98;

        /// <summary>Decay of the realized rate per recorded step (a half-life of ~23 steps, the governor's evidence).</summary>
        private const double RateDecay = 0.97;

        /// <summary>How many observations a prior counts as: a bin starts from the drafter's own confidence, a position from
        /// the rate of the position before it.</summary>
        private const double PriorWeight = 4.0;

        /// <summary>The first position's acceptance before any is observed: even odds for a drafter's proposal and for a copy
        /// after the shortest match, and half as doubtful for each class of longer match (0.75, 0.875, ...): a match twice as
        /// long is that much less a coincidence. What is observed replaces it within a few windows.</summary>
        private static double FirstPositionPrior(int matchClass) => 1.0 - Math.Pow(0.5, 1 + Math.Max(0, matchClass));

        private const int ConfidenceBins = 10;

        /// <summary>How a cost that was not measured at a count is read off the counts that were.</summary>
        private enum Shape
        {
            /// <summary>A verify step by its rows: a row past the first costs <see cref="PriorRowShare"/> of the first.</summary>
            Step,
            /// <summary>A drafter that pays for each token: in proportion to the tokens.</summary>
            PerToken,
            /// <summary>A drafter that makes its tokens in one pass: the same at any count.</summary>
            Flat,
        }

        /// <summary>Measured ticks by a count (a step's rows, a draft's tokens).</summary>
        private sealed class CostCurve
        {
            public readonly double[] Mean = new double[MaxRows + 1];
            public readonly int[] Samples = new int[MaxRows + 1];
            private readonly bool[] _seen = new bool[MaxRows + 1];
            public double RateTokens, RateTicks;
            // The last one-row steps: the cheapest is what a step costs when one-row steps run steadily.
            private readonly double[] _oneRecent = new double[16];
            private int _oneCount, _oneHead;

            /// <summary>What a one-row step costs when such steps follow one another (plain decoding): the cheapest of the
            /// last sixteen. One taken between verify windows is dearer wherever a change of the step's shape costs
            /// something. 0 before any was measured.</summary>
            public double SteadyOne
            {
                get
                {
                    double floor = 0;
                    for (int i = 0; i < _oneCount; i++) floor = floor == 0 ? _oneRecent[i] : Math.Min(floor, _oneRecent[i]);
                    return floor;
                }
            }

            public void Record(int count, long ticks)
            {
                if (count < 1 || count > MaxRows || ticks <= 0)
                    return;
                if (!_seen[count])
                {
                    _seen[count] = true;   // the count's first run builds its graph
                    return;
                }
                if (count == 1)
                {
                    _oneRecent[_oneHead] = ticks;
                    _oneHead = (_oneHead + 1) % _oneRecent.Length;
                    if (_oneCount < _oneRecent.Length) _oneCount++;
                }
                if (Samples[count] >= 1 && ticks * LowFactor < Mean[count])
                {
                    // Far under what was kept: those runs were still building (ggml-cuda records a graph on its second run),
                    // or it has become that much cheaper.
                    Mean[count] = ticks;
                    Samples[count] = 1;
                    return;
                }
                // A stalled or rebuilt step counts, as the few steps' worth it can be: what recurs (a graph rebuilt at every
                // cache bucket) stays in the average, so a width used now and then costs what it really does.
                if (Samples[count] >= 2)
                    ticks = (long)Math.Min(ticks, Mean[count] * ClipFactor);
                int n = ++Samples[count];
                Mean[count] += (ticks - Mean[count]) * Math.Max(CostBlend, 1.0 / n);
            }

            /// <summary>Measured, or read off the measured counts: between two, on their line; past the largest, on the
            /// slope of the two largest (one alone: by <paramref name="shape"/>); under the smallest, by
            /// <paramref name="shape"/>. 0 when nothing was measured.</summary>
            public double Estimate(int count, Shape shape)
            {
                count = Math.Clamp(count, 1, MaxRows);
                if (Samples[count] > 0)
                    return Mean[count];
                int below = 0, above = 0;
                for (int r = count - 1; r >= 1 && below == 0; r--)
                    if (Samples[r] > 0) below = r;
                for (int r = count + 1; r <= MaxRows && above == 0; r++)
                    if (Samples[r] > 0) above = r;
                if (below == 0 && above == 0)
                    return 0;
                if (below != 0 && above != 0)
                    return Mean[below] + (Mean[above] - Mean[below]) * (count - below) / (above - below);
                if (below != 0)
                {
                    int second = 0;
                    for (int r = below - 1; r >= 1 && second == 0; r--)
                        if (Samples[r] > 0) second = r;
                    if (second != 0)
                        return Mean[below] + Math.Max(0, (Mean[below] - Mean[second]) / (below - second)) * (count - below);
                    return Mean[below] * Scale(count, shape) / Scale(below, shape);
                }
                return Mean[above] * Scale(count, shape) / Scale(above, shape);
            }

            private static double Scale(int count, Shape shape) => shape switch
            {
                Shape.Step => 1 + PriorRowShare * (count - 1),
                Shape.PerToken => count,
                _ => 1,
            };
        }

        private sealed class Acceptance
        {
            public readonly double[] BinTried = new double[ConfidenceBins], BinAccepted = new double[ConfidenceBins];
            public readonly double[] PositionTried = new double[MaxRows + 1], PositionAccepted = new double[MaxRows + 1];
        }

        private readonly Dictionary<int, CostCurve> _costs = new();
        /// <summary>Classes of a lookup's match length, each with its own acceptance: the longer the match, the surer the copy.</summary>
        public const int MatchClasses = 5;

        // The speculator's, then the lookup's by class of match length.
        private readonly Acceptance[] _acceptance = NewAcceptance();

        private static Acceptance[] NewAcceptance()
        {
            var tables = new Acceptance[1 + MatchClasses];
            for (int i = 0; i < tables.Length; i++) tables[i] = new Acceptance();
            return tables;
        }

        private Acceptance Table(DraftSource source, int matchClass)
            => _acceptance[source == DraftSource.Speculator ? 0 : 1 + Math.Clamp(matchClass, 0, MatchClasses - 1)];
        private readonly CostCurve _draft = new();

        /// <summary>The key of the single-sequence step's costs (<see cref="SpeculativeExecution.DecodeStep"/>: its own
        /// snapshot, forward and rollback), apart from the batched steps' keys (the sequences they serve, 1 and up).</summary>
        public const int SoloStep = -1;

        /// <summary>The sequences a step of cost key <paramref name="lanes"/> serves.</summary>
        private static int Sequences(int lanes) => Math.Max(1, Math.Abs(lanes));

        private CostCurve Costs(int lanes)
        {
            if (!_costs.TryGetValue(lanes, out CostCurve? table))
                _costs.Add(lanes, table = new CostCurve());
            return table;
        }

        /// <summary>A step of <paramref name="lanes"/> sequences verified <paramref name="rows"/> rows each (1: their
        /// anchors alone) in <paramref name="ticks"/>: the verify forward, its draws and its commit, without the draft.</summary>
        public void RecordStepCost(int lanes, int rows, long ticks) => Costs(lanes).Record(rows, ticks);

        /// <summary>Samples kept for a width (tests, logs).</summary>
        public int StepCostSamples(int lanes, int rows)
            => _costs.TryGetValue(lanes, out CostCurve? t) && rows >= 1 && rows <= MaxRows ? t.Samples[rows] : 0;

        /// <summary>
        /// The ticks a step of <paramref name="lanes"/> sequences takes to verify <paramref name="rows"/> rows each: measured,
        /// or read off the measured widths (between two, on their line; past the widest, on the slope of the two widest;
        /// else a row past the first at <see cref="PriorRowShare"/> of the first). 0 when no width of that many sequences
        /// has been measured.
        /// </summary>
        public double StepCost(int lanes, int rows)
            => _costs.TryGetValue(lanes, out CostCurve? t) ? t.Estimate(rows, Shape.Step) : 0;

        /// <summary>
        /// What a step that verified <paramref name="rows"/> rows in <paramref name="ticks"/> counts as for a judge of speed
        /// (the cost governor): the ticks, as at most a few times the width's average (a stalled step), and -1 until the
        /// width has two samples that agree (its graph is being built, or recorded on its second run: not samples of what
        /// a step costs).
        /// </summary>
        public long JudgedStepTicks(int lanes, int rows, long ticks)
        {
            if (!_costs.TryGetValue(lanes, out CostCurve? t) || rows < 1 || rows > MaxRows || t.Samples[rows] < 2)
                return -1;
            return (long)Math.Min(ticks, t.Mean[rows] * ClipFactor);
        }

        /// <summary>A step of <paramref name="lanes"/> sequences emitted <paramref name="tokens"/> tokens in
        /// <paramref name="ticks"/>, its draft included: the rate a window's time is priced at.</summary>
        public void RecordStep(int lanes, int tokens, long ticks)
        {
            if (tokens <= 0 || ticks <= 0)
                return;
            CostCurve t = Costs(lanes);
            t.RateTokens = t.RateTokens * RateDecay + tokens;
            t.RateTicks = t.RateTicks * RateDecay + ticks;
        }

        /// <summary>
        /// Tokens a tick: what a tick of a step of <paramref name="lanes"/> sequences is worth. The rate recent steps
        /// decoded at, and never less than plain decoding's (one token a sequence per one-row step), which is always to
        /// be had. 0 while neither is known.
        /// </summary>
        public double TokensPerTick(int lanes)
        {
            if (!_costs.TryGetValue(lanes, out CostCurve? t))
                return 0;
            // Plain decoding's rate is that of one-row steps run steadily, not of one between two windows.
            double plain = t.SteadyOne > 0 ? t.SteadyOne : StepCost(lanes, 1);
            double plainRate = plain > 0 ? Sequences(lanes) / plain : 0;
            double realized = t.RateTicks > 0 ? t.RateTokens / t.RateTicks : 0;
            return Math.Max(plainRate, realized);
        }

        /// <summary>A draft pass that was asked for <paramref name="tokens"/> tokens took <paramref name="ticks"/>.</summary>
        public void RecordDraftCost(int tokens, long ticks) => _draft.Record(tokens, ticks);

        /// <summary>The ticks a draft of <paramref name="tokens"/> tokens takes: measured, or read off the measured counts
        /// (in proportion to the tokens for a drafter that pays for each, <paramref name="perToken"/>; the same at any
        /// count for one pass). 0 when no draft has been measured.</summary>
        public double DraftCost(int tokens, bool perToken) => _draft.Estimate(tokens, perToken ? Shape.PerToken : Shape.Flat);

        /// <summary>
        /// A verified window: <paramref name="drafted"/> proposals of <paramref name="source"/>, the first
        /// <paramref name="accepted"/> of them accepted. <paramref name="confidences"/> holds the drafter's own estimate for
        /// each (NaN or missing: it gave none). <paramref name="cutShort"/>: acceptance ended at a stop (an end of
        /// sequence, the token budget), not at a mismatch, so the proposal after the accepted ones says nothing.
        /// <paramref name="matchClass"/>: a lookup's class of match length.
        /// </summary>
        public void RecordWindow(DraftSource source, IReadOnlyList<float>? confidences, int drafted, int accepted, bool cutShort = false,
            int matchClass = 0)
        {
            if (drafted <= 0 || accepted < 0 || accepted > drafted)
                return;
            Acceptance a = Table(source, matchClass);
            for (int b = 0; b < ConfidenceBins; b++)
            {
                a.BinTried[b] *= AcceptanceDecay;
                a.BinAccepted[b] *= AcceptanceDecay;
            }
            for (int p = 1; p <= MaxRows; p++)
            {
                a.PositionTried[p] *= AcceptanceDecay;
                a.PositionAccepted[p] *= AcceptanceDecay;
            }
            // Proposals 1..accepted were tried and accepted; the next was tried and refused (unless a stop ended the run).
            int tried = accepted < drafted && !cutShort ? accepted + 1 : accepted;
            for (int j = 1; j <= tried && j <= MaxRows; j++)
            {
                bool ok = j <= accepted;
                a.PositionTried[j] += 1;
                if (ok) a.PositionAccepted[j] += 1;
                if (confidences != null && j - 1 < confidences.Count && !float.IsNaN(confidences[j - 1]))
                {
                    int bin = Bin(confidences[j - 1]);
                    a.BinTried[bin] += 1;
                    if (ok) a.BinAccepted[bin] += 1;
                }
            }
        }

        private static int Bin(float confidence)
            => Math.Clamp((int)(confidence * ConfidenceBins), 0, ConfidenceBins - 1);

        /// <summary>The measured chance that a proposal the drafter gave <paramref name="confidence"/> is accepted, given
        /// that the ones before it were: its bin's rate, starting from the confidence itself.</summary>
        public double Calibrated(DraftSource source, float confidence)
        {
            Acceptance a = Table(source, 0);
            double c = Math.Clamp(confidence, 0f, 1f);
            int bin = Bin(confidence);
            return (a.BinAccepted[bin] + PriorWeight * c) / (a.BinTried[bin] + PriorWeight);
        }

        /// <summary>The measured chance that proposal <paramref name="position"/> (1-based) is accepted, given that the ones
        /// before it were: its position's rate, starting from the rate of the position before it.</summary>
        public double PositionRate(DraftSource source, int position, int matchClass = 0)
        {
            Acceptance a = Table(source, matchClass);
            double prior = source == DraftSource.Speculator ? FirstPositionPrior(0) : FirstPositionPrior(matchClass);
            double rate = prior;
            for (int j = 1; j <= Math.Min(position, MaxRows); j++)
            {
                rate = (a.PositionAccepted[j] + PriorWeight * prior) / (a.PositionTried[j] + PriorWeight);
                prior = rate;
            }
            return rate;
        }

        /// <summary>
        /// Fills <paramref name="survival"/>[j] with the chance that the first j + 1 of <paramref name="count"/> proposals
        /// are all accepted: the running product of each one's measured acceptance, by its confidence where
        /// <paramref name="confidences"/> has one, by its position otherwise.
        /// </summary>
        public void PrefixSurvival(DraftSource source, IReadOnlyList<float>? confidences, int count, Span<double> survival,
            int matchClass = 0)
        {
            double running = 1.0;
            for (int j = 0; j < count; j++)
            {
                double q = confidences != null && j < confidences.Count && !float.IsNaN(confidences[j])
                    ? Calibrated(source, confidences[j])
                    : PositionRate(source, j + 1, matchClass);
                running *= q;
                survival[j] = running;
            }
        }

        /// <summary>
        /// The window (rows a sequence, anchor included) a step of <paramref name="lanes"/> sequences should verify, among
        /// <paramref name="candidates"/> (ascending, the trunk's own widths for 1 + k drafts): the one whose expected
        /// accepted drafts (<paramref name="expectedAccepted"/>, over all sequences, for a window) exceed by most the tokens
        /// its extra time is worth; 1 when none does. Before any cost is known a row costs <see cref="PriorRowShare"/> of a
        /// step.
        /// </summary>
        public int ChooseWindow(int lanes, ReadOnlySpan<int> candidates, Func<int, double> expectedAccepted)
        {
            ArgumentNullException.ThrowIfNull(expectedAccepted);
            double plain = StepCost(lanes, 1);
            double rate = TokensPerTick(lanes);
            int best = 1;
            double bestWorth = 0;
            foreach (int window in candidates)
            {
                if (window <= 1 || window > MaxRows)
                    continue;
                // The window's extra time in tokens. Unmeasured: the prior's share of a plain step a row, at plain's rate
                // (a step's worth of time is one token a sequence).
                double extraTokens = plain > 0 && rate > 0
                    ? Math.Max(0, StepCost(lanes, window) - plain) * rate
                    : PriorRowShare * (window - 1) * Sequences(lanes);
                double worth = expectedAccepted(window) - extraTokens;
                if (worth > bestWorth)
                {
                    bestWorth = worth;
                    best = window;
                }
            }
            return best;
        }

        /// <summary>
        /// How many tokens to ask the drafter for this step, at most <paramref name="maxTokens"/>, where what it is asked
        /// for changes what the draft costs (a per-token head's chain, <paramref name="perToken"/>; a block as wide as its
        /// window): the count K whose best window (the expected accepted drafts of k &lt;= K proposals, by position, less
        /// the tokens that window's verify rows are worth) exceeds by most the tokens a draft of K is worth. At least 1:
        /// whether to draft at all is the governor's verdict. <paramref name="windowOf"/> maps 1 + k rows to the window
        /// the trunk would run for them.
        /// </summary>
        public int PlanDraftTokens(DraftSource source, int lanes, int maxTokens, bool perToken, Func<int, int>? windowOf = null)
        {
            if (maxTokens <= 1)
                return Math.Max(1, maxTokens);
            double plain = StepCost(lanes, 1);
            double rate = TokensPerTick(lanes);
            bool measured = plain > 0 && rate > 0;
            double draftOne = DraftCost(1, perToken);
            double running = 1.0, expected = 0, bestWindowWorth = 0, bestWorth = double.NegativeInfinity;
            int best = 1;
            for (int k = 1; k <= maxTokens && k < MaxRows; k++)
            {
                running *= PositionRate(source, k);
                expected += running;
                int window = windowOf?.Invoke(1 + k) ?? 1 + k;
                double rows = measured
                    ? Math.Max(0, StepCost(lanes, window) - plain) * rate
                    : PriorRowShare * (window - 1) * Sequences(lanes);
                bestWindowWorth = Math.Max(bestWindowWorth, expected - rows);
                // What asking for k costs past asking for one. Unmeasured, a chain step is taken to cost what a row does.
                double draft = measured && draftOne > 0
                    ? Math.Max(0, DraftCost(k, perToken) - draftOne) * rate
                    : perToken ? PriorRowShare * (k - 1) * Sequences(lanes) : 0;
                double worth = bestWindowWorth - draft;
                // Equal worth: a pass that makes its tokens at once asks for the more (they cost nothing, and this step's
                // confidences may make them worth verifying), a chain for the fewer.
                if (perToken ? worth > bestWorth + 1e-9 : worth >= bestWorth - 1e-9)
                {
                    bestWorth = worth;
                    best = k;
                }
            }
            return best;
        }
    }
}
