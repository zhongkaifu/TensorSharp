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
    /// How much to draft and how many rows to verify, from what this model, drafter and device were MEASURED to cost
    /// (<see cref="SpeculationCostTable"/>: a verify step's time by its rows, a draft pass's by its tokens) and from the
    /// acceptance the request's own proposals get - instead of a window and a confidence gate tuned on one machine.
    ///
    /// A verify row is worth taking while the tokens it is expected to yield exceed the tokens the time it costs would
    /// have yielded otherwise: a window of w rows is worth  sum of P(draft j accepted with all before it), j &lt; w,  minus
    /// rate x (cost(w) - cost(1)),  where rate is the tokens a tick this (model, drafter, device) decodes at (never under
    /// plain decoding's). The window with the largest worth is verified; when none is positive the step verifies its
    /// anchor alone. Where a row is expensive (few-row kernels that re-read the weights per row) the windows come out
    /// narrow, and where the device's kernels make rows cheap its table makes them wide: nothing here names a model, a
    /// backend or a quantization.
    ///
    /// Every input is the same from launch to launch: the costs are read from the table (measured once, kept on disk),
    /// and the acceptance, the rate and the plan are counters of the requests served so far. No clock is read. The same
    /// sequence of requests therefore takes the same windows, and writes the same text, at every launch - which matters
    /// wherever a multi-row verify rounds apart from the one-row step, so that a different window can end in a
    /// different token at a near-tie.
    ///
    /// Acceptance is the measured rate at which a proposal is accepted GIVEN that every proposal before it was: by the
    /// drafter's own confidence where it reports one (ten bins, each starting from the confidence itself, corrected by
    /// position), by position where it does not (each position starting from the rate of the one before it). Both
    /// decay, so the estimates follow the text being written. The proposals of a <see cref="DraftTree"/> are judged by a
    /// logistic fit of the same evidence (<see cref="NodeChance"/>): most of them are second and third candidates, whose
    /// confidences a bin shares with later positions of another meaning.
    ///
    /// The policy changes which rows are computed, never what a row computes: every emitted token is still drawn from a
    /// trunk row. It is shared the way the cost governor is (one per executor and drafter profile) and lives on it
    /// (<see cref="SpeculationCostGovernor.Yield"/>): the governor still decides WHETHER to draft, against plain
    /// decoding, on the same table's times, and this decides how much.
    /// </summary>
    public sealed class SpeculationYieldPolicy
    {
        /// <summary>The widest window: an anchor and <see cref="SpeculationOptions.MaxAllowedDraftTokens"/> drafts.</summary>
        public const int MaxRows = SpeculationCostTable.MaxRows;

        /// <summary>What a chain step is taken to cost, as a share of a one-row step, where the table holds no draft
        /// time (its calibration could not run the drafter): an eighth.</summary>
        public const double PriorRowShare = 0.125;

        /// <summary>Decay of the acceptance counts per recorded window (a half-life of ~14 windows): acceptance belongs to
        /// the text being written, and a reply moves between prose, code and copied spans within tens of tokens.</summary>
        private const double AcceptanceDecay = 0.95;

        /// <summary>Decay of the rate per recorded step (a half-life of ~23 steps, the governor's evidence).</summary>
        private const double RateDecay = 0.97;

        /// <summary>Weight of a new sample of what a drafter pass is worth once there are ten (the first are averaged).</summary>
        private const double WorthBlend = 0.1;

        /// <summary>What a new request keeps of the acceptance counted on the requests before it: half. Its text is another
        /// text (Gemma 4 E4B's head on an RTX PRO 4000: a request that copies its prompt, 88% accepted, after one of Chinese
        /// prose, 13%), while the costs, which belong to the device, carry over whole.</summary>
        private const double NewRequestKeep = 0.5;

        /// <summary>A new request starts on this (shared) policy.</summary>
        public void NewRequest()
        {
            foreach (Acceptance a in _acceptance)
            {
                for (int b = 0; b < ConfidenceBins; b++)
                {
                    a.BinTried[b] *= NewRequestKeep;
                    a.BinAccepted[b] *= NewRequestKeep;
                }
                for (int p = 1; p <= MaxRows; p++)
                {
                    a.PositionTried[p] *= NewRequestKeep;
                    a.PositionAccepted[p] *= NewRequestKeep;
                    a.PositionPredicted[p] *= NewRequestKeep;
                    a.PositionScored[p] *= NewRequestKeep;
                }
            }
            _nodes.Age(NewRequestKeep);
            _nodes.Solve();
            foreach (DepthYield d in _depths.Values) d.Age(NewRequestKeep);
        }

        /// <summary>How many observations a prior counts as: a bin starts from the drafter's own confidence, a position from
        /// the rate of the position before it.</summary>
        private const double PriorWeight = 4.0;

        /// <summary>The first position's acceptance before any is observed: even odds for a drafter's proposal and for a copy
        /// after the shortest match, and half as doubtful for each class of longer match (0.75, 0.875, ...): a match twice as
        /// long is that much less a coincidence. What is observed replaces it within a few windows.</summary>
        private static double FirstPositionPrior(int matchClass) => 1.0 - Math.Pow(0.5, 1 + Math.Max(0, matchClass));

        private const int ConfidenceBins = 10;

        private sealed class Acceptance
        {
            public readonly double[] BinTried = new double[ConfidenceBins], BinAccepted = new double[ConfidenceBins];
            public readonly double[] PositionTried = new double[MaxRows + 1], PositionAccepted = new double[MaxRows + 1];
            // Per position, over the proposals that came with a confidence: what their confidence bins predicted, and
            // what was accepted.
            public readonly double[] PositionPredicted = new double[MaxRows + 1], PositionScored = new double[MaxRows + 1];
        }

        /// <summary>
        /// The chance that a tree's proposal is accepted once its parent was: a logistic function of the drafter's own chance for
        /// it, its place among its siblings and its depth, starting from the drafter's word (slope 1, nothing else) and fitted to
        /// what the last windows showed, one Newton step a window over evidence that decays. On recorded drafts of Muse-Glimmer 1.5,
        /// Mistral 5 and Qwen4 it chose windows as good as a fit over the whole reply made beforehand (within 1%); the ten bins,
        /// which hold second candidates and late positions together, gave up to 2% less.
        /// </summary>
        private sealed class NodeFit
        {
            public const int Terms = 4;

            /// <summary>The weight of the starting point, a term: what some eight and four proposals in doubt weigh.</summary>
            private static readonly double[] s_prior = { 8, 4, 4, 4 };
            private static readonly double[] s_start = { 1, 0, 0, 0 };

            private readonly double[] _theta = (double[])s_start.Clone();
            private readonly double[] _curvature = new double[Terms * Terms], _pull = new double[Terms];

            /// <summary>The proposal's terms: the drafter's chance on the logistic scale, one, the rank and the depth.</summary>
            public static void Terms4(float confidence, int depth, int rank, Span<double> x)
            {
                double q = float.IsNaN(confidence) ? 0.5 : Math.Clamp((double)confidence, 1e-6, 1 - 1e-6);
                x[0] = Math.Log(q / (1 - q));
                x[1] = 1;
                x[2] = Math.Min(rank, 2);
                x[3] = Math.Min(depth - 1, 16) / 8.0;
            }

            public double Score(ReadOnlySpan<double> x) => _theta[0] * x[0] + _theta[1] * x[1] + _theta[2] * x[2] + _theta[3] * x[3];

            public static double Logistic(double score) => 1 / (1 + Math.Exp(-Math.Clamp(score, -30, 30)));

            public void Age(double keep)
            {
                for (int i = 0; i < _curvature.Length; i++) _curvature[i] *= keep;
                for (int i = 0; i < _pull.Length; i++) _pull[i] *= keep;
            }

            /// <summary>One proposal that was tried: the loss near the current fit, as a quadratic.</summary>
            public void See(ReadOnlySpan<double> x, bool accepted)
            {
                double score = Score(x), p = Logistic(score), weight = Math.Max(p * (1 - p), 1e-3);
                double target = score + ((accepted ? 1 : 0) - p) / weight;
                for (int i = 0; i < Terms; i++)
                {
                    _pull[i] += weight * x[i] * target;
                    for (int j = 0; j < Terms; j++) _curvature[i * Terms + j] += weight * x[i] * x[j];
                }
            }

            public void Solve()
            {
                Span<double> right = stackalloc double[Terms];
                for (int i = 0; i < Terms; i++) right[i] = _pull[i] + s_prior[i] * s_start[i];
                Against(right);
                for (int i = 0; i < Terms; i++) _theta[i] = right[i];
                _theta[0] = Math.Clamp(_theta[0], 0.2, 2.0);
            }

            /// <summary>What is not known of the proposal's score: its variance under the fit.</summary>
            public double Variance(ReadOnlySpan<double> x)
            {
                Span<double> right = stackalloc double[Terms];
                x[..Terms].CopyTo(right);
                Against(right);
                double sum = 0;
                for (int i = 0; i < Terms; i++) sum += x[i] * right[i];
                return Math.Max(0, sum);
            }

            /// <summary><paramref name="right"/> := (evidence + prior)^-1 right, by elimination (the matrix is positive definite).</summary>
            private void Against(Span<double> right)
            {
                Span<double> m = stackalloc double[Terms * Terms];
                for (int i = 0; i < m.Length; i++) m[i] = _curvature[i];
                for (int i = 0; i < Terms; i++) m[i * Terms + i] += s_prior[i];
                for (int i = 0; i < Terms; i++)
                    for (int r = i + 1; r < Terms; r++)
                    {
                        double by = m[r * Terms + i] / m[i * Terms + i];
                        for (int c = i; c < Terms; c++) m[r * Terms + c] -= by * m[i * Terms + c];
                        right[r] -= by * right[i];
                    }
                for (int i = Terms - 1; i >= 0; i--)
                {
                    for (int c = i + 1; c < Terms; c++) right[i] -= m[i * Terms + c] * right[c];
                    right[i] /= m[i * Terms + i];
                }
            }
        }

        private readonly NodeFit _nodes = new();

        /// <summary>Decay of a tree's evidence per window (a half-life of ~34 windows): four terms take longer to tell apart than a
        /// bin takes to fill.</summary>
        private const double NodeDecay = 0.98;

        /// <summary>The measured chance that a tree's proposal is accepted, given that the one it follows was: by the drafter's own
        /// chance for it, its depth (1 follows the anchor) and its rank among its siblings (<see cref="NodeFit"/>).</summary>
        public double NodeChance(float confidence, int depth, int rank)
        {
            Span<double> x = stackalloc double[NodeFit.Terms];
            NodeFit.Terms4(confidence, depth, rank, x);
            return NodeFit.Logistic(_nodes.Score(x));
        }

        /// <summary><see cref="NodeChance"/> one standard deviation of what is not known above the estimate: what a step that
        /// would verify nothing weighs one row against (<see cref="OptimisticFirst"/>).</summary>
        public double OptimisticNode(float confidence, int depth, int rank)
        {
            Span<double> x = stackalloc double[NodeFit.Terms];
            NodeFit.Terms4(confidence, depth, rank, x);
            return NodeFit.Logistic(_nodes.Score(x) + Math.Sqrt(_nodes.Variance(x)));
        }

        /// <summary>
        /// A verified <paramref name="tree"/> whose rows <paramref name="path"/> (in order from the anchor's child) were accepted:
        /// every proposal after a row of the path was tried, one of them accepted at most. <paramref name="cutShort"/>: the reply
        /// ended there, so what follows the path's last row says nothing. The depths count for the block's plan
        /// (<see cref="PlanTreeTokens"/>), a depth accepted when any of its proposals was, and the confidences for the bins a
        /// chain of the same drafter is judged by. <paramref name="drafted"/>: how deep the drafter's pass went in this step of
        /// <paramref name="lanes"/> sequences.
        /// </summary>
        public void RecordTree(DraftTree tree, IReadOnlyList<int> path, bool cutShort, int drafted = 0, int lanes = SoloStep)
        {
            ArgumentNullException.ThrowIfNull(tree);
            ArgumentNullException.ThrowIfNull(path);
            if (tree.Count == 0)
                return;
            RecordDepths(tree, drafted, lanes);
            Acceptance a = Table(DraftSource.Speculator, 0);
            Age(a);
            _nodes.Age(NodeDecay);
            Span<double> x = stackalloc double[NodeFit.Terms];
            int row = 0;
            for (int d = 1; d <= path.Count + 1; d++)
            {
                int next = d <= path.Count ? path[d - 1] : -1;
                if (next < 0 && cutShort) break;
                bool tried = false;
                for (int i = row; i < tree.Count; i++)
                {
                    if (tree.Parent(i) != row) continue;
                    tried = true;
                    bool ok = i + 1 == next;
                    float confidence = tree.Confidence(i);
                    if (float.IsNaN(confidence)) continue;
                    NodeFit.Terms4(confidence, d, tree.Rank(i), x);
                    _nodes.See(x, ok);
                    int bin = Bin(confidence);
                    if (d <= MaxRows)
                    {
                        // (What its bin predicted before this window is counted.)
                        a.PositionPredicted[d] += Calibrated(DraftSource.Speculator, confidence);
                        if (ok) a.PositionScored[d] += 1;
                    }
                    a.BinTried[bin] += 1;
                    if (ok) a.BinAccepted[bin] += 1;
                }
                if (tried && d <= MaxRows)
                {
                    a.PositionTried[d] += 1;
                    if (next >= 0) a.PositionAccepted[d] += 1;
                }
                if (next < 0) break;
                row = next;
            }
            _nodes.Solve();
        }

        /// <summary>What each depth of the drafter's passes brought the trees that were verified, over windows that decay.</summary>
        private sealed class DepthYield
        {
            public readonly double[] Drafted = new double[MaxRows + 1], Worth = new double[MaxRows + 1];
            public double RowPrice;   // what the last tree's rows cost, in tokens a row

            public void Age(double keep)
            {
                for (int d = 1; d <= MaxRows; d++)
                {
                    Drafted[d] *= keep;
                    Worth[d] *= keep;
                }
            }
        }

        private readonly Dictionary<int, DepthYield> _depths = new();   // by a step's cost key

        /// <summary>Counts what each depth of a pass <paramref name="drafted"/> positions deep was worth to the verified
        /// <paramref name="tree"/>: the chances of its proposals there, less the rows they took.</summary>
        private void RecordDepths(DraftTree tree, int drafted, int lanes)
        {
            if (Costs == null || drafted <= 0) return;
            if (!_depths.TryGetValue(lanes, out DepthYield? y)) _depths.Add(lanes, y = new DepthYield());
            y.Age(AcceptanceDecay);
            int rows = Math.Max(3, 1 + tree.Count), sequences = Sequences(lanes);
            double more = StepCost(lanes, rows) - StepCost(lanes, 2);   // (the first proposal's row pays for the pass itself)
            if (!double.IsFinite(more)) return;
            y.RowPrice = Math.Max(0, more) * TokensPerTick(lanes) / (sequences * (rows - 2));
            for (int d = 1; d <= Math.Min(drafted, MaxRows); d++) y.Drafted[d] += 1;
            for (int i = 0; i < tree.Count; i++)
                if (tree.Depth(i) <= MaxRows) y.Worth[tree.Depth(i)] += Math.Max(0, tree.Reach(i) - y.RowPrice);
        }

        /// <summary>
        /// How many tokens to ask a block drafter for this step whose proposals branch, at most <paramref name="maxTokens"/>: as
        /// deep as the last trees made use of for what the drafter's next position costs. A depth is worth the chances of the
        /// proposals that a tree verified there beyond what their rows cost, not what the reply was accepted to: a tree spends its
        /// rows on whichever depth is likeliest (<see cref="DraftTree.Grow"/>), and one of eight rows seldom reaches the tenth
        /// position (Mistral 5 on an M5 Pro: a pass of 15 positions takes 6.3 ms, one of seven 4.9, and the trees verified 7 rows).
        /// A depth not drafted of late is taken for what the reply was accepted to where it was tried, so it is tried again.
        /// </summary>
        public int PlanTreeTokens(int lanes, int maxTokens)
        {
            if (maxTokens <= 1) return Math.Max(1, maxTokens);
            int sequences = Sequences(lanes);
            double rate = TokensPerTick(lanes) / sequences, draftOne = DraftCost(sequences, 1);
            double running = 1.0, expected = 0, bestWorth = double.NegativeInfinity;
            _depths.TryGetValue(lanes, out DepthYield? seen);
            int best = 1;
            for (int k = 1; k <= maxTokens && k < MaxRows; k++)
            {
                running *= PositionRate(DraftSource.Speculator, k);
                double prior = Math.Max(0, running - (seen?.RowPrice ?? 0));
                expected += seen == null ? prior : (seen.Worth[k] + PriorWeight * prior) / (seen.Drafted[k] + PriorWeight);
                double worth = expected - Math.Max(0, DraftCost(sequences, k) - draftOne) * rate;
                if (worth >= bestWorth - 1e-9) (bestWorth, best) = (worth, k);
            }
            return best;
        }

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

        /// <summary>The costs the choices read. Null: the policy is not in use (its owner keeps the speculator's own
        /// window and gate).</summary>
        public SpeculationCostTable? Costs { get; set; }

        /// <summary>The key of the single-sequence step, as the batched steps' keys are the sequences they serve.</summary>
        public const int SoloStep = -1;

        /// <summary>The sequences a step of cost key <paramref name="lanes"/> serves.</summary>
        private static int Sequences(int lanes) => Math.Max(1, Math.Abs(lanes));

        /// <summary>The ticks a step of <paramref name="lanes"/> sequences takes to verify <paramref name="rows"/> rows each:
        /// the table's time for that count of sequences where it measured steps of several (read off the measured counts),
        /// else for that many rows in all of one sequence; infinite where the device cannot verify that many.</summary>
        public double StepCost(int lanes, int rows) => Costs == null ? 0 : Costs.StepTicks(Sequences(lanes), Math.Max(1, rows));

        /// <summary>The ticks a draft pass asked for <paramref name="tokens"/> tokens takes. Where the table holds no draft
        /// time, a per-token drafter's step is taken to cost <see cref="PriorRowShare"/> of a one-row step and a block
        /// nothing past its first token.</summary>
        public double DraftCost(int tokens) => DraftCost(1, tokens);

        /// <summary>The ticks the draft passes of <paramref name="sequences"/> sequences take, each asked for
        /// <paramref name="tokens"/> tokens: one pass for all of them where the table measured it, else a pass each.</summary>
        public double DraftCost(int sequences, int tokens)
        {
            if (Costs == null || tokens <= 0 || sequences <= 0)
                return 0;
            double measured = Costs.DraftTicks(sequences, tokens);
            if (measured > 0)
                return measured;
            double unit = Costs.StepTicks(1) * PriorRowShare;
            return (Costs.DraftsPerToken ? unit * tokens : unit) * sequences;
        }

        /// <summary>What a step that verified <paramref name="window"/> rows a sequence and asked the drafters of
        /// <paramref name="draftLanes"/> of its sequences for <paramref name="draftTokens"/> tokens (0: no pass ran) is
        /// priced at: the table's times, whatever the clock read. It is what the governor judges and what the rate is
        /// counted in.</summary>
        public long ModeledStepTicks(int lanes, int window, int draftTokens, int draftLanes = 1)
        {
            double step = StepCost(lanes, window);
            if (double.IsInfinity(step)) step = StepCost(lanes, 1) * Math.Max(1, window);
            return (long)Math.Round(step + DraftCost(draftLanes, draftTokens));
        }

        /// <summary>What a plain decode step of one sequence is priced at (the table's; the one-row verify step's where the
        /// plain step was not measured).</summary>
        public long ModeledPlainTicks => Costs == null ? 0 : (long)Math.Round(Costs.PlainTicks);

        /// <summary>What the plain decode step of <paramref name="sequences"/> sequences together is priced at.</summary>
        public long ModeledPlainStepTicks(int sequences) => Costs == null ? 0 : (long)Math.Round(Costs.PlainStepTicks(sequences));

        private sealed class Rate { public double Tokens, Ticks; }
        private readonly Dictionary<int, Rate> _rates = new();

        /// <summary>
        /// A step of <paramref name="lanes"/> sequences emitted <paramref name="tokens"/> tokens with a window of
        /// <paramref name="window"/> rows and a draft of <paramref name="draftTokens"/> tokens: the rate a window's time is
        /// priced at, in the table's time. A lone request's step that verified a copy of the context
        /// (<paramref name="copied"/>) is left out: the copy makes its tokens several times as fast as the drafter, only as
        /// long as it lasts, and what a row can save is a token that the drafter, or plain decoding, makes otherwise. Priced
        /// at the copy's rate, no proposal of the drafter was worth a row for a few dozen steps after a copy had ended:
        /// Qwen4's DFlash2 on an A40 made 18 passes in a row for nothing at the end of an edited file. The steps of several
        /// sequences count whole: a copy in one of them runs in the same time as the others' tokens.
        /// </summary>
        public void RecordStep(int lanes, int tokens, int window, int draftTokens, int draftLanes = 1, bool copied = false)
        {
            if (tokens <= 0 || copied && lanes == 1 || Costs == null)
                return;
            if (!_rates.TryGetValue(lanes, out Rate? r))
                _rates.Add(lanes, r = new Rate());
            r.Tokens = r.Tokens * RateDecay + tokens;
            r.Ticks = r.Ticks * RateDecay + ModeledStepTicks(lanes, window, draftTokens, draftLanes);
        }

        /// <summary>
        /// Tokens a tick: what a tick of a step of <paramref name="lanes"/> sequences is worth. The rate the recent steps
        /// decoded at (<see cref="RecordStep"/>: a lone request's without its copies), in the table's time, and never less than
        /// plain decoding's (one token a sequence per one-row step), which is always to be had.
        /// </summary>
        public double TokensPerTick(int lanes)
        {
            double plain = StepCost(lanes, 1);
            double plainRate = plain > 0 ? Sequences(lanes) / plain : 0;
            double realized = _rates.TryGetValue(lanes, out Rate? r) && r.Ticks > 0 ? r.Tokens / r.Ticks : 0;
            return Math.Max(plainRate, realized);
        }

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
            Age(a);
            // Proposals 1..accepted were tried and accepted; the next was tried and refused (unless a stop ended the run).
            int tried = accepted < drafted && !cutShort ? accepted + 1 : accepted;
            for (int j = 1; j <= tried && j <= MaxRows; j++)
            {
                bool ok = j <= accepted;
                a.PositionTried[j] += 1;
                if (ok) a.PositionAccepted[j] += 1;
                if (confidences != null && j - 1 < confidences.Count && !float.IsNaN(confidences[j - 1]))
                {
                    // (What its bin predicted before this window is counted.)
                    a.PositionPredicted[j] += Calibrated(source, confidences[j - 1]);
                    if (ok) a.PositionScored[j] += 1;
                    int bin = Bin(confidences[j - 1]);
                    a.BinTried[bin] += 1;
                    if (ok) a.BinAccepted[bin] += 1;
                }
            }
        }

        private static void Age(Acceptance a)
        {
            for (int b = 0; b < ConfidenceBins; b++)
            {
                a.BinTried[b] *= AcceptanceDecay;
                a.BinAccepted[b] *= AcceptanceDecay;
            }
            for (int p = 1; p <= MaxRows; p++)
            {
                a.PositionTried[p] *= AcceptanceDecay;
                a.PositionAccepted[p] *= AcceptanceDecay;
                a.PositionPredicted[p] *= AcceptanceDecay;
                a.PositionScored[p] *= AcceptanceDecay;
            }
        }

        /// <summary>
        /// A step whose proposals from <paramref name="source"/> went unverified (no window paid for them): what is known
        /// of their acceptance ages as it does over a verified window. An estimate that sank under what a row costs is
        /// then not kept for good by never being tried again: it drifts back to where it started (the drafter's own
        /// confidence, a match's prior), and <see cref="OptimisticFirst"/> tries one row once it could pay.
        /// </summary>
        public void RecordUnverified(DraftSource source, int matchClass = 0)
        {
            Age(Table(source, matchClass));
            if (source != DraftSource.Speculator) return;
            _nodes.Age(NodeDecay);
            _nodes.Solve();
        }

        /// <summary>
        /// The first proposal's chance of being accepted, taken one standard deviation of what is known above its estimate
        /// (the deviation of a Beta posterior over the decayed counts and the prior). A step that would verify nothing
        /// weighs a single row against this, so an estimate from few or old observations is tried rather than believed;
        /// where the evidence is fresh the deviation is small and the estimate decides.
        /// </summary>
        public double OptimisticFirst(DraftSource source, IReadOnlyList<float>? confidences, int matchClass = 0)
        {
            double mean, evidence;
            if (confidences != null && confidences.Count > 0 && !float.IsNaN(confidences[0]))
            {
                mean = Math.Min(1.0, Calibrated(source, confidences[0]) * PositionCorrection(source, 1));
                evidence = Table(source, 0).BinTried[Bin(confidences[0])] + PriorWeight;
            }
            else
            {
                mean = PositionRate(source, 1, matchClass);
                evidence = Table(source, matchClass).PositionTried[1] + PriorWeight;
            }
            return Math.Min(1.0, mean + Math.Sqrt(mean * (1.0 - mean) / (evidence + 1.0)));
        }

        /// <summary>Whether a window of <paramref name="window"/> rows a sequence pays in a step of <paramref name="lanes"/>
        /// sequences when its proposals are expected to yield <paramref name="expectedAccepted"/> tokens over all of them.</summary>
        public bool Pays(int lanes, int window, double expectedAccepted)
        {
            double cost = StepCost(lanes, window);
            return window > 1 && !double.IsInfinity(cost)
                && expectedAccepted - Math.Max(0, cost - StepCost(lanes, 1)) * TokensPerTick(lanes) > 0;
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

        /// <summary>
        /// How a drafter's confidence at <paramref name="position"/> (1-based) has held up there: the proposals accepted at
        /// that position over what their confidence bins predicted, starting from 1. A bin pools every position, and the
        /// first ones, tried the most, dominate it; where a drafter's later positions keep less than the same confidence
        /// keeps early (Qwen4's DFlash2 on an M5 Pro: its fifth to seventh proposals were verified on its word and 3% of
        /// them kept), the correction is what stops the window there. An untried position's evidence decays, so it is
        /// tried again after a few dozen windows.
        /// </summary>
        public double PositionCorrection(DraftSource source, int position)
        {
            Acceptance a = Table(source, 0);
            int p = Math.Clamp(position, 1, MaxRows);
            return (a.PositionScored[p] + 1.0) / (a.PositionPredicted[p] + 1.0);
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
                    ? Math.Min(1.0, Calibrated(source, confidences[j]) * PositionCorrection(source, j + 1))
                    : PositionRate(source, j + 1, matchClass);
                running *= q;
                survival[j] = running;
            }
        }

        /// <summary>
        /// The window (rows a sequence, anchor included) a step of <paramref name="lanes"/> sequences should verify, among
        /// <paramref name="candidates"/> (ascending, the trunk's own widths for 1 + k drafts): the one whose expected
        /// accepted drafts (<paramref name="expectedAccepted"/>, over all sequences, for a window) exceed by most the tokens
        /// its extra time is worth; 1 when none does.
        /// </summary>
        public int ChooseWindow(int lanes, ReadOnlySpan<int> candidates, Func<int, double> expectedAccepted)
        {
            BestWorth(lanes, candidates, expectedAccepted, 1.0, out int window);
            return window;
        }

        /// <summary>
        /// <see cref="ChooseWindow"/>'s window and what it is worth, in tokens: its expected accepted drafts less the tokens
        /// its extra time is worth (0 and a window of 1 when none pays). <paramref name="timeShare"/> is the share of a
        /// window's extra time charged (one sequence of several weighs its own proposals against its share of the rows).
        /// </summary>
        public double BestWorth(int lanes, ReadOnlySpan<int> candidates, Func<int, double> expectedAccepted, double timeShare, out int window)
        {
            ArgumentNullException.ThrowIfNull(expectedAccepted);
            double plain = StepCost(lanes, 1);
            double rate = TokensPerTick(lanes);
            int best = 1;
            double bestWorth = 0;
            foreach (int candidate in candidates)
            {
                if (candidate <= 1 || candidate > MaxRows)
                    continue;
                double cost = StepCost(lanes, candidate);
                if (double.IsInfinity(cost))
                    continue;   // the device cannot verify that many rows
                double worth = expectedAccepted(candidate) - Math.Max(0, cost - plain) * rate * timeShare;
                if (worth > bestWorth)
                {
                    bestWorth = worth;
                    best = candidate;
                }
            }
            window = best;
            return bestWorth;
        }

        private double _drafterWorth;
        private int _drafterWorthSamples;

        /// <summary>A step whose drafter was asked for <paramref name="draftTokens"/> tokens and whose window of
        /// <paramref name="window"/> rows kept <paramref name="accepted"/> of its proposals: what the pass was worth, in
        /// tokens (the table's times).</summary>
        public void RecordDrafterWorth(int lanes, int accepted, int window, int draftTokens)
        {
            double plain = StepCost(lanes, 1);
            double rate = TokensPerTick(lanes);
            double step = StepCost(lanes, window);
            if (plain <= 0 || rate <= 0 || window < 1 || double.IsInfinity(step))
                return;
            // (One sequence's proposals against its share of the step's rows and of the sequences' draft pass.)
            double worth = accepted - (Math.Max(0, step - plain) + DraftCost(Sequences(lanes), draftTokens)) / Sequences(lanes) * rate;
            int n = ++_drafterWorthSamples;
            _drafterWorth += (worth - _drafterWorth) * Math.Max(WorthBlend, 1.0 / n);
        }

        /// <summary>What a pass of the drafter has been worth lately, in tokens a step past the anchor (its accepted drafts
        /// less the tokens its pass and rows cost); 0 before any. A lookup proposal replaces the pass when it is expected
        /// to be worth more.</summary>
        public double DrafterWorth => _drafterWorth;

        /// <summary>
        /// How many tokens to ask the drafter for this step, at most <paramref name="maxTokens"/>, where what it is asked
        /// for changes what the draft costs (a per-token head's chain, <paramref name="perToken"/>; a block as wide as its
        /// window): the count K whose best window (the expected accepted drafts of k &lt;= K proposals, by position, less
        /// the tokens that window's verify rows are worth) exceeds by most the tokens a draft of K is worth. At least 1:
        /// whether to draft at all is the governor's verdict. <paramref name="windowOf"/> maps 1 + k rows to the window
        /// the trunk would run for them. In a step of several sequences it is one sequence's plan: its expected drafts
        /// against its share of the rows every sequence then verifies and of the pass that drafts for all of them.
        /// </summary>
        public int PlanDraftTokens(DraftSource source, int lanes, int maxTokens, bool perToken, Func<int, int>? windowOf = null)
        {
            if (maxTokens <= 1)
                return Math.Max(1, maxTokens);
            double plain = StepCost(lanes, 1);
            double rate = TokensPerTick(lanes);
            int sequences = Sequences(lanes);
            double share = 1.0 / sequences;
            double draftOne = DraftCost(sequences, 1);
            double running = 1.0, expected = 0, bestWindowWorth = 0, bestWorth = double.NegativeInfinity;
            int best = 1;
            for (int k = 1; k <= maxTokens && k < MaxRows; k++)
            {
                running *= PositionRate(source, k);
                expected += running;
                int window = windowOf?.Invoke(1 + k) ?? 1 + k;
                double step = StepCost(lanes, window);
                if (double.IsInfinity(step))
                    break;
                bestWindowWorth = Math.Max(bestWindowWorth, expected - Math.Max(0, step - plain) * share * rate);
                // What asking for k costs past asking for one.
                double worth = bestWindowWorth - Math.Max(0, DraftCost(sequences, k) - draftOne) * share * rate;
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
