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
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// The shared draft/verify core - the ONE place speculative decoding is
    /// implemented, for every algorithm and every model. Driven either by the
    /// engine's <c>BatchExecutor</c> (sampler-verified, one step per scheduler
    /// iteration) or by the standalone <c>SpeculativeDecoder</c> in
    /// TensorSharp.Models (which owns its own generate loop).
    ///
    /// Per step:
    ///   1. DRAFT: <see cref="ISpeculator.Propose"/> proposes up to
    ///      <see cref="MaxDraftTokens"/> tokens. This class does not know or
    ///      care how - a chained NextN head, a one-pass block drafter, an
    ///      n-gram lookup over the context, or something not written yet.
    ///   2. VERIFY: the trunk forwards [lastToken, d1..dK] as ONE batch with
    ///      per-row logits; the caller's <c>drawNext</c> draws each row with the
    ///      request's own sampler and drafts are accepted while the drawn token
    ///      matches; row m's drawn token is the corrected/bonus token for free.
    ///   3. ROLLBACK: on partial acceptance the recurrent (GDN) state is
    ///      restored from a pre-verify snapshot and re-advanced over the kept
    ///      prefix; attention KV only needs a position rewind. Trunks whose
    ///      verify already persisted usable KV skip the re-forward entirely.
    ///   4. COMMIT: kept tokens are handed back to the speculator with their
    ///      exact trunk hidden states, so a learned drafter's KV cache tracks
    ///      the real context and a lookup drafter's corpus tracks the real
    ///      output.
    ///
    /// WHY THE OUTPUT CANNOT CHANGE: every emitted token is drawn by the
    /// CALLER's sampler from a TRUNK row. The draft only decides whether that
    /// row had already been computed. A wrong draft costs a rollback, never a
    /// wrong token, which is why <see cref="ISpeculator"/> carries no
    /// correctness obligations at all.
    ///
    /// Single-sequence; the caller owns the model's KV cache lifecycle and the
    /// position bookkeeping (a step at <c>position</c> advances the trunk to
    /// <c>position + AcceptedCount + 1</c>).
    /// </summary>
    public sealed class SpeculativeExecution : IDisposable
    {
        /// <summary>How many of a step's proposals a verify that returns picks alone may forward (<see cref="DecodeStep"/>).</summary>
        public delegate int GreedyDraftLimit(ReadOnlySpan<int> drafts);

        private readonly ISpeculativeTarget _model;
        private readonly ISpeculator _speculator;
        private readonly ISpecTrunk _trunk;
        [MemberNotNullWhen(true, nameof(_pendingH), nameof(_verifyH), nameof(_catchUpH))]
        private bool NeedsHidden => _pendingH != null && _verifyH != null && _catchUpH != null;
        private readonly int _hidden;
        private readonly int _vocab;

        // Trunk hidden state of the token immediately BEFORE the next pending
        // token (llama.cpp's pending_h). Zeros before the first prompt token.
        // Null when the speculator needs no hidden state.
        private readonly float[]? _pendingH;

        // Reusable buffers (speculative windows are small; prefill chunk
        // buffers grow to the largest chunk seen).
        private readonly float[]? _verifyH;       // [(K+1) * hidden]
        private float[]? _catchUpH;               // [(K+1) * hidden]; grown for a window longer than the drafter's (a lookup's)

        // The serial steps' logits buffers, made on their first use: a request the batched executor drafts and verifies
        // (its own buffers) never reads them, and Qwen3.8-27B's (K+1) x 248,320 verify rows alone are 8.9 MB a request.
        private float[]? _verifyLogitsBuffer, _stepLogitsBuffer, _rowLogitsBuffer;
        private int[]? _verifyDrawnBuffer;
        private float[] VerifyLogits => _verifyLogitsBuffer ??= new float[(MaxDraftTokens + 1) * (long)_vocab];   // [(K+1) * vocab]
        private float[] StepLogits => _stepLogitsBuffer ??= new float[_vocab];   // [vocab] for plain/re-advance steps
        private float[] RowLogits => _rowLogitsBuffer ??= new float[_vocab];     // [vocab] scratch row handed to drawNext
        private int[] VerifyDrawn => _verifyDrawnBuffer ??= new int[MaxDraftTokens + 1];   // optional plain-greedy verify, one first-max id per row
        private readonly int[] _oneToken = new int[1];

        /// <summary>Logits handed back for a plain step; see the allocation note at
        /// its only assignment.</summary>
        private float[]? _plainOut;

        /// <summary>Consecutive decode steps on which the drafter proposed nothing.
        /// Reset by any verify.</summary>
        private int _plainRun;

        /// <summary>
        /// How long a run of plain steps has to get before it is worth changing
        /// graph family for. One switch amortized over this many tokens is a few
        /// percent; staying on the speculative family for an unbounded run is a
        /// multiple. Small, because the drafter re-arms on the very next verify.
        /// </summary>
        private const int PlainRunBeforeSwitch = 2;
        private readonly List<int> _draftTokens = new();
        private float[]? _chunkH;                 // [chunk * hidden] prefill h capture, shifted in place into (token k, h of k-1) pairs
        private float[]? _lastRowH;               // [hidden] the row the in-place shift would otherwise overwrite

        /// <summary>The algorithm doing the drafting. Exposed for logs and for
        /// callers that want to inspect or retune it mid-run.</summary>
        public ISpeculator Speculator => _speculator;

        /// <summary>The cost governor guarding this execution. Set
        /// <c>Enabled = false</c> to force drafting on for A/B measurement.</summary>
        public SpeculationCostGovernor Governor { get; }

        /// <summary>Maximum tokens drafted per step, bounded by the trunk's
        /// verification capacity even when the algorithm was constructed directly.</summary>
        public int MaxDraftTokens { get; }

        /// <summary>The drafter's confidence gate; see
        /// <see cref="ISpeculator.MinDraftProb"/> for what the number means for
        /// the algorithm in use.</summary>
        public float MinDraftProb
        {
            get => _speculator.MinDraftProb;
            set => _speculator.MinDraftProb = value;
        }

        private readonly SpeculationYieldPolicy? _yield;

        /// <summary>The measured-cost policy that sizes this request's drafts and verify windows; null where the
        /// speculator's own window and gate apply (see the constructor).</summary>
        public SpeculationYieldPolicy? Yield => _yield;

        /// <summary>The gate a draft pass run for this execution applies itself: none under <see cref="Yield"/> (the
        /// policy chooses from every proposal's confidence), else <see cref="MinDraftProb"/>.</summary>
        public float DraftGate => _yield != null ? 0f : MinDraftProb;

        // This step's proposals' confidences under Yield, aligned with the drafts handed out (NaN: the drafter gave none).
        private readonly List<float> _draftConf = new();

        /// <summary>The confidences of the proposals the last draft call of this execution handed out (under
        /// <see cref="Yield"/>; empty otherwise).</summary>
        public IReadOnlyList<float> LastDraftConfidences => _draftConf;

        private readonly DraftTree _tree = new();
        private bool _treeStep;

        /// <summary>This step's proposals where they were grown as a tree (<see cref="DraftTree"/>), in the order of the drafts handed
        /// out: proposal i is verified in row i + 1. Null where they are a chain.</summary>
        public DraftTree? Tree => _treeStep ? _tree : null;

        /// <summary>Forgets the proposals of the step before.</summary>
        private void ClearProposals()
        {
            _draftConf.Clear();
            _treeStep = false;
        }

        /// <summary>The proposals of a drafter pass as a tree of at most <paramref name="count"/>, the likeliest to be reached
        /// first (<see cref="SpeculationYieldPolicy.NodeChance"/>), none deeper than <paramref name="depth"/>.</summary>
        private void GrowTree(DraftLattice lattice, int count, int depth, List<int> draftsOut)
        {
            _tree.Grow(lattice, count, depth, _yield!.NodeChance);
            _treeStep = true;
            HandOutTree(draftsOut);
        }

        private void HandOutTree(List<int> drafts)
        {
            drafts.Clear();
            _draftConf.Clear();
            for (int i = 0; i < _tree.Count; i++)
            {
                drafts.Add(_tree.Token(i));
                _draftConf.Add(_tree.Confidence(i));
            }
        }

        /// <summary>Takes the proposals <paramref name="stays"/> refuses out of this step's tree, with what follows them.</summary>
        public void PruneTree(List<int> drafts, Func<int, bool> stays)
        {
            if (!_treeStep) return;
            _tree.Prune(stays);
            HandOutTree(drafts);
        }

        /// <summary>
        /// <see cref="PlanDraftTokens"/> where the proposals branch: how deep a drafter whose width changes its cost drafts, at most
        /// <paramref name="kMax"/>.
        /// </summary>
        private int PlanTreeTokens(int kMax, int lanes)
        {
            if (kMax <= 1 || !(_speculator is BlockDraftSpeculator { DraftsToWindow: true }))
                return kMax;
            if (_plannedDraftTokens == 0 || ++_planAge >= PlanPeriod)
            {
                _plannedDraftTokens = _yield!.PlanTreeTokens(lanes, MaxDraftTokens);
                _planAge = 0;
            }
            return Math.Min(kMax, _plannedDraftTokens);
        }

        // The draft width asked of a drafter whose width changes its cost, planned again every PlanPeriod steps and after
        // a window that kept all of its drafts or none (the text changed): each width is its own drafter graph, and a
        // block that attends both ways proposes differently at each, so it does not follow every step's noise.
        private int _plannedDraftTokens, _planAge;
        private const int PlanPeriod = 4;

        /// <summary>
        /// Under <see cref="Yield"/>, the tokens this step asks its drafter for, at most <paramref name="kMax"/>: planned
        /// from measured cost and acceptance by position where the count changes what the draft costs (a per-token head's
        /// chain, a block drafted as wide as its window), everything a pass makes otherwise.
        /// </summary>
        private int PlanDraftTokens(int kMax, int lanes, Func<int, int>? windowOf)
        {
            if (_yield == null || kMax <= 1)
                return kMax;
            bool perToken = _speculator.DraftsPerToken;
            if (!perToken && !(_speculator is BlockDraftSpeculator block && block.DraftsToWindow))
                return kMax;
            if (_plannedDraftTokens == 0 || ++_planAge >= PlanPeriod)
            {
                _plannedDraftTokens = _yield.PlanDraftTokens(DraftSource.Speculator, lanes, MaxDraftTokens, perToken, windowOf);
                _planAge = 0;
            }
            return Math.Min(kMax, _plannedDraftTokens);
        }

        private double[] _cumulative = Array.Empty<double>();
        private int[] _candidates = Array.Empty<int>();

        /// <summary>
        /// Under <see cref="Yield"/>, the window (anchor included) worth verifying of this step's <paramref name="count"/>
        /// proposals from <paramref name="source"/> in a step of <paramref name="lanes"/> sequences: their expected
        /// accepted prefix against the measured cost of each width (<see cref="SpeculationYieldPolicy.ChooseWindow"/>).
        /// <paramref name="windowOf"/> maps 1 + k rows to the window the trunk runs for them (its row classes).
        /// </summary>
        public int ChooseWindow(int lanes, int count, DraftSource source, Func<int, int>? windowOf)
        {
            if (_yield == null || count <= 0)
                return 1 + Math.Max(0, count);
            if (_cumulative.Length < count + 1)
            {
                _cumulative = new double[count + 1];
                _candidates = new int[count + 1];
            }
            Span<double> survival = count <= 64 ? stackalloc double[count] : new double[count];
            _yield.PrefixSurvival(source, source == DraftSource.Speculator ? _draftConf : null, count, survival);
            _cumulative[0] = 0;
            int candidates = 0;
            for (int j = 0; j < count; j++)
            {
                _cumulative[j + 1] = _cumulative[j] + survival[j];
                int window = windowOf?.Invoke(j + 2) ?? j + 2;
                if (candidates == 0 || _candidates[candidates - 1] != window)
                    _candidates[candidates++] = window;
            }
            double[] cumulative = _cumulative;
            return _yield.ChooseWindow(lanes, _candidates.AsSpan(0, candidates), w => cumulative[Math.Min(w - 1, count)]);
        }

        /// <summary>This step's proposals' chance of being accepted as a whole prefix, cumulative: entry j is the expected
        /// number of accepted drafts among the first j (0 .. <paramref name="count"/>), by <see cref="Yield"/>'s measure.</summary>
        public void ExpectedAccepted(int count, DraftSource source, Span<double> cumulativeOut, int matchClass = 0)
        {
            cumulativeOut[0] = 0;
            if (_treeStep && source == DraftSource.Speculator)
            {
                // (Every proposal counts by its own chance to be reached: one of a row's proposals at most is accepted, and the
                // reply's depth is as many accepted tokens.)
                for (int j = 0; j < count; j++) cumulativeOut[j + 1] = cumulativeOut[j] + _tree.Reach(j);
                return;
            }
            if (_yield == null || count <= 0)
            {
                for (int j = 1; j <= count; j++) cumulativeOut[j] = j;
                return;
            }
            Span<double> survival = count <= 64 ? stackalloc double[count] : new double[count];
            _yield.PrefixSurvival(source, source == DraftSource.Speculator ? _draftConf : null, count, survival, matchClass);
            for (int j = 0; j < count; j++)
                cumulativeOut[j + 1] = cumulativeOut[j] + survival[j];
        }

        /// <summary>
        /// Under <see cref="Yield"/>: whether a lookup proposal of <paramref name="count"/> tokens (a match of class
        /// <paramref name="matchClass"/>) should be this step's proposal instead of a drafter pass, in a step of
        /// <paramref name="lanes"/> sequences. It must pay for its own rows, and where the drafter may run
        /// (<paramref name="drafterAllowed"/>: the governor has not parked it) be expected to be worth more than a
        /// pass of it has been lately: a copy that follows a long match beats a draft, three matching tokens do not.
        /// </summary>
        public bool LookupBeatsDrafter(int lanes, int count, int matchClass, bool drafterAllowed, Func<int, int>? windowOf)
        {
            if (_yield == null || count <= 0)
                return false;
            double[] cumulative = new double[count + 1];
            ExpectedAccepted(count, DraftSource.Lookup, cumulative, matchClass);
            Span<int> candidates = count <= 64 ? stackalloc int[count] : new int[count];
            int n = 0;
            for (int k = 1; k <= count; k++)
            {
                int window = windowOf?.Invoke(1 + k) ?? 1 + k;
                if (n == 0 || candidates[n - 1] != window) candidates[n++] = window;
            }
            double worth = _yield.BestWorth(lanes, candidates[..n], w => cumulative[Math.Min(w - 1, count)],
                1.0 / Math.Max(1, lanes), out _);
            return worth > 0 && (!drafterAllowed || !NeedsHidden || worth > _yield.DrafterWorth);
        }

        /// <summary>This step's proposal is a lookup's (no drafter pass ran): <paramref name="ticks"/> is the lookup's time.</summary>
        public void NoteLookupProposal(long ticks)
        {
            ClearProposals();
            _batchStepDrafted = true;
            _stepDraftTokens = 0;
            Stats.DraftTicks += ticks;
        }

        // The tokens this step's drafter pass was asked for (0: no pass ran): what the pass is priced at.
        private int _stepDraftTokens;

        /// <summary>The tokens this step's drafter pass was asked for (0: none ran, or a lookup proposed).</summary>
        public int StepDraftTokens => _stepDraftTokens;

        /// <summary>Under <see cref="Yield"/>: this step's first proposal's chance of being accepted, one standard deviation
        /// of what is known above its estimate (<see cref="SpeculationYieldPolicy.OptimisticFirst"/>).</summary>
        public double OptimisticFirst(DraftSource source, int matchClass = 0)
            => _treeStep && source == DraftSource.Speculator && _tree.Count > 0
                ? _yield!.OptimisticNode(_tree.Confidence(0), _tree.Depth(0), _tree.Rank(0))
                : _yield?.OptimisticFirst(source, source == DraftSource.Speculator ? _draftConf : null, matchClass) ?? 1.0;

        /// <summary>Cut this step's proposals (and their confidences) to the first <paramref name="count"/>: the rows the
        /// policy chose to verify. A tree's are then put in their window's order (<see cref="DraftTree.Keep"/>).</summary>
        public void TrimDrafts(List<int> drafts, int count)
        {
            ArgumentNullException.ThrowIfNull(drafts);
            if (count < 0) count = 0;
            if (_treeStep)
            {
                _tree.Keep(count);
                HandOutTree(drafts);
                return;
            }
            if (drafts.Count > count)
                drafts.RemoveRange(count, drafts.Count - count);
            if (_draftConf.Count > count)
                _draftConf.RemoveRange(count, _draftConf.Count - count);
        }

        /// <summary>Measure speculation against plain decoding at runtime and
        /// skip drafting while it is measurably slower. On by default.</summary>
        public bool AdaptiveSpeculation
        {
            get => Governor.Enabled;
            set => Governor.Enabled = value;
        }

        /// <summary>True when the trunk keeps the speculator in sync itself, so
        /// prompt prefill needs neither per-row hidden states nor a commit.</summary>
        public bool PrefillSelfCatchUp => _speculator.HandlesOwnPrefill;

        public SpeculationStats Stats { get; } = new();

        /// <summary>The clock the phase timings read (<see cref="Stopwatch.GetTimestamp"/>; tests script it). The
        /// executor that arms this execution hands it its own, so a step's phases and the stats share one clock.</summary>
        internal Func<long> Timestamp { get; set; } = Stopwatch.GetTimestamp;

        // Tag of the process-wide drafted/accepted counters (TensorSharpMetrics), built once per
        // execution so a verify step records them without allocating. The counters add the same
        // deltas as Stats, here and not at completion: a preempted request that re-arms gets a
        // new execution, and work its earlier one did would otherwise go uncounted.
        private readonly KeyValuePair<string, object?> _architectureTag;
        // And the algorithm drafting (tensorsharp.speculative.speculator), so a model served with
        // MTP one day and a DFlash drafter the next reads as two series, not one.
        private readonly KeyValuePair<string, object?> _speculatorTag;

        public SpeculativeExecution(ISpeculativeTarget model, ISpeculator speculator, ISpecTrunk? trunk = null,
            SpeculationCostGovernor? governor = null, SpeculationOptions? options = null)
        {
            _model = model ?? throw new ArgumentNullException(nameof(model));
            _speculator = speculator ?? throw new ArgumentNullException(nameof(speculator));
            _trunk = trunk ?? new LinearSpecTrunk(model);
            // A governor handed in is SHARED: its verdict about this (model, drafter,
            // backend) carries from one request to the next, so a chat's short turns
            // do not each pay a fresh probe round to rediscover that drafting loses
            // on prose (it re-probes with backoff either way).
            // This constructor has no sampler context; its fallback cannot opt
            // into the measured greedy-only default. HTTP supplies that profile.
            Governor = governor ?? SpeculationGovernorFactory.CreateFor(model, speculator);
            Governor.NewSequence();   // a shared governor: this request starts fresh enough to re-probe
            _governorWinsAtStart = Governor.Wins;
            _governorLossesAtStart = Governor.Losses;
            _governorParkedAtStart = Governor.ParkedSteps;

            _hidden = model.SpecFeatureSize;
            _vocab = model.Config.VocabSize;
            string architecture = model.Config.Architecture;
            _architectureTag = new(Telemetry.TelemetryAttributes.ModelArchitecture,
                string.IsNullOrEmpty(architecture) ? "unknown" : architecture);

            _speculatorTag = new(Telemetry.TelemetryAttributes.Speculator, speculator.Name);

            // Measured-cost drafting (SpeculationYieldPolicy), decided once for the request: where the governor measures
            // (an operator's TS_SPEC_ADAPTIVE=0 and the timing-free profiles keep the speculator's window and gate), the
            // operator set no gate of their own (an explicit --spec-pmin is that gate, exactly) and the target has its
            // costs measured (a table on disk: the choices read no clock, so every launch takes the same windows). The
            // draft cap is then what the drafter makes in a pass rather than the window it was constructed for, within
            // what the operator asked for.
            int k = speculator.MaxDraftTokens;
            if (options != null && Governor.Enabled && !options.MinDraftProb.HasValue && model.SpecCostTable is { } costs)
            {
                Governor.Yield.Costs ??= costs;
                _yield = Governor.Yield;
                Stats.SizedFromCostTable = true;
                if (!options.MaxDraftTokensExplicit)
                {
                    k = speculator.ScoredDraftCapacity;
                    if (options.MaxDraftTokens != SpeculationOptions.DefaultMaxDraftTokens)
                        k = Math.Min(k, Math.Max(1, options.MaxDraftTokens));
                }
            }
            k = Math.Min(k, Math.Max(0, model.SpecMaxDraftTokens));
            MaxDraftTokens = k;
            Stats.Speculator = speculator.Name;
            Stats.DraftWindow = k;
            if (speculator.NeedsHiddenState)
            {
                _pendingH = new float[_hidden];
                _verifyH = new float[(k + 1) * _hidden];
                _catchUpH = new float[(k + 1) * _hidden];
            }
        }

        /// <summary>
        /// Start the statistics and the cost governor over WITHOUT touching the
        /// carry-in hidden state, for a caller that reports per turn while keeping
        /// the drafter aligned with a KV cache it is extending. Resetting the
        /// stats alone would leave the governor's round accumulators running behind
        /// zeroed counters - a per-turn log that reads 0.0 ms/token - and would
        /// carry a park decided on one turn's context into the next.
        /// </summary>
        public void ResetStatsAndGovernor()
        {
            Stats.Reset();
            Governor.Reset();
        }

        /// <summary>
        /// Arm over a context the trunk already holds: hand the speculator the
        /// <paramref name="committedTokens"/> that are in the cache (positions 0..n-1)
        /// so its own state - an n-gram corpus - covers them, without forwarding
        /// anything. For a request whose prefill ran on the plain path (a media turn,
        /// whose image/audio embeddings only that path can inject) and that would
        /// otherwise decode plainly to the end. Only a speculator that needs no
        /// hidden state can start this way: there is no trunk hidden state for the
        /// last committed token to chain a learned head from.
        /// </summary>
        public void SeedCommitted(int[] committedTokens)
        {
            ArgumentNullException.ThrowIfNull(committedTokens);
            if (!CanSeedCommitted)
                throw new InvalidOperationException(
                    $"{_speculator.Describe()} keeps per-position state it never replayed and cannot start mid-sequence.");
            if (committedTokens.Length > 0)
                _speculator.Commit(committedTokens, null, 0);
            // A learned head that resumes after a gap still needs the trunk hidden
            // state of the last committed token, which no plain prefill captured:
            // the first step runs plain and captures it, drafting starts at the second.
            _carryValid = !NeedsHidden;
        }

        /// <summary>
        /// The trunk advanced past this execution without it - a concurrent interlude
        /// served the request plainly on the batched or serial fused path. Hand the
        /// speculator those tokens (no hidden rows: a head that resumes after a gap
        /// accepts that and takes one plain step to recapture its carry) and let the
        /// governor count the steps, so the request resumes where it was instead of
        /// being re-armed from scratch: a re-arm re-indexed the whole context and
        /// re-ran the probe on every 1 -> N -> 1 transition. Requires
        /// <see cref="CanSeedCommitted"/>.
        /// </summary>
        public void CatchUp(int[] tokens, int startPos, long plainTicks = 0)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            if (!CanSeedCommitted)
                throw new InvalidOperationException(
                    $"{_speculator.Describe()} keeps per-position state it never replayed and cannot resume after a gap.");
            if (tokens.Length == 0)
                return;
            _speculator.Commit(tokens, null, startPos);
            _carryValid = !NeedsHidden;
            if (plainTicks > 0)
            {
                // Its own plain steps, taken while its drafter was parked (ParkedOnPlainDecode; BeginSoloBatchStep counted
                // them as parked).
                Stats.PlainSteps += tokens.Length;
                Stats.PlainTicks += plainTicks;
            }
            // (Under the policy the governor's plain steps are priced as its other steps are: the table's one-row step.)
            Governor.NoteExternalPlainSteps(tokens.Length,
                _yield != null && plainTicks > 0 ? tokens.Length * _yield.ModeledPlainTicks : plainTicks);
            if (plainTicks > 0)
            {
                Stats.PlainMsPerToken = Governor.PlainMsPerToken;
                Stats.GovernorParkedSteps = Governor.ParkedSteps - _governorParkedAtStart;
            }
        }

        /// <summary>
        /// Whether this request, served alone, should take its next step on the plain decode path rather than as a one-row
        /// verify: the governor has parked its drafter, and the drafter picks up after a gap by itself (a weight-free
        /// lookup, a per-token head that keeps no state of its own; a block drafter's ring is kept in step by the verify
        /// that writes it, so it stays there). The parked request then decodes exactly as an unspeculating one does
        /// - its plain steps are the plain baseline, not a dearer stand-in for it - and <see cref="CatchUp"/> hands the
        /// speculator the tokens when it is next asked.
        /// </summary>
        public bool ParkedOnPlainDecode => _yield != null && Governor.Enabled && Governor.IsParked && CanParkOnPlainDecode;

        /// <summary>Under <see cref="Yield"/>: whether this request can take a step on the plain decode path while its
        /// drafter is parked and be picked up afterwards (<see cref="CatchUp"/>). A step of several requests whose
        /// governor has parked them decodes there when every one of them can.</summary>
        public bool CanParkOnPlainStep => _yield != null && CanParkOnPlainDecode;

        /// <summary>A step of several requests ran with this request's drafter parked by their governor.</summary>
        internal void NoteBatchParkedStep() => Stats.ParkedSteps++;

        /// <summary>Whether this request's drafter loses nothing by plain decode steps it did not see: it reads tokens alone, and
        /// <see cref="CatchUp"/> hands it those. (A learned head needs the trunk's row of the last one: a step that only takes it.)</summary>
        internal bool ReadsTokensAlone => !NeedsHidden;

        /// <summary>Whether this request's drafter picks up after plain decode steps it did not see (so a park can run
        /// them): a lookup, or a per-token head without state of its own.</summary>
        internal bool CanParkOnPlainDecode
            => CanSeedCommitted && (!NeedsHidden || (_speculator.DraftsPerToken && _speculator.CanArmAfterPrefixReuse));

        /// <summary>
        /// Whether <see cref="SeedCommitted"/> can arm this execution over tokens the
        /// trunk already holds: a speculator with no hidden-state chain (n-gram), or a
        /// learned head that keeps no per-position state of its own
        /// (<see cref="ISpeculator.CanArmAfterPrefixReuse"/>).
        /// </summary>
        public bool CanSeedCommitted => !NeedsHidden || _speculator.CanArmAfterPrefixReuse;

        /// <summary>
        /// Whether a fresh prompt should prefill through this execution rather than the plain path, even when
        /// <see cref="CanSeedCommitted"/> would arm it afterwards: the speculator's proposals read the prompt's hidden
        /// rows (<see cref="ISpeculator.ConditionsOnPrompt"/>) and the target does not feed them during its own
        /// forward (<see cref="ISpeculator.HandlesOwnPrefill"/>).
        /// </summary>
        public bool PrefillsThroughContext => NeedsHidden && _speculator.ConditionsOnPrompt && !_speculator.HandlesOwnPrefill;

        /// <summary>
        /// How many trailing rows of a prompt chunk of <paramref name="count"/> tokens at <paramref name="startPos"/>
        /// <see cref="CommitPrefill"/> needs the features of: the rows the drafter's context holds at the prompt's end
        /// (<paramref name="promptEnd"/>), one before them (token k pairs with the row before it), and always the
        /// chunk's last row (it carries into the next chunk). DFlash2's context is 2,080 rows: a 16K-token prompt's
        /// earlier rows were captured and fed to it for nothing.
        /// </summary>
        public int PrefillFeatureRows(int startPos, int count, int promptEnd)
        {
            if (count <= 0) return 0;
            if (!NeedsHidden || _speculator.HandlesOwnPrefill) return 1;
            if (promptEnd <= 0 || _speculator.PrefillContextRows == int.MaxValue) return count;
            long firstNeeded = (long)promptEnd - _speculator.PrefillContextRows - 1;
            long skip = Math.Max(0, firstNeeded - startPos);
            return (int)Math.Max(1, count - Math.Min(count, skip));
        }

        // False until the trunk hidden state that drafting chains from has been
        // captured by a forward of this execution (see SeedCommitted).
        private bool _carryValid = true;

        // Always known when the model keeps it (ISpeculativeTarget.SpecCarryOnDevice).
        private bool CarryValid => _carryValid || _model.SpecCarryOnDevice;

        /// <summary>
        /// Whether a draft at <paramref name="position"/> has its carry: known already, or taken from the drafter that held
        /// it (<see cref="ISpeculator.TryTakeHeldCarry"/>: the last row of a prompt the target kept the drafter in step with
        /// on the plain path). Without the latter the first decode step after every such prompt ran plainly to capture the
        /// carry, where the direct engines, whose carry stays on the device, drafted.
        /// </summary>
        private bool EnsureCarry(int position)
        {
            if (CarryValid)
                return true;
            if (!NeedsHidden || !_speculator.TryTakeHeldCarry(position, _pendingH))
                return false;
            _carryValid = true;
            return true;
        }

        /// <summary>Reset speculative state and statistics. Does NOT touch the model's KV cache.</summary>
        public void Reset()
        {
            if (_pendingH != null)
                Array.Clear(_pendingH);
            _carryValid = true;   // the prefill that follows a reset produces the carry
            _speculator.Reset();
            Stats.Reset();
            Governor.Reset();
        }

        /// <summary>
        /// Forward one prompt chunk through the trunk (capturing hidden states
        /// where the speculator needs them) and hand the chunk to the
        /// speculator so its own state covers it.
        /// <paramref name="startPos"/> is the chunk's first trunk position
        /// (chunks are contiguous from position 0); the trunk must be
        /// positioned there. Returns a caller-owned copy of the last-position
        /// logits.
        /// </summary>
        public float[] PrefillStep(int[] chunk, int startPos, int promptEnd = -1)
        {
            if (chunk == null || chunk.Length == 0)
                throw new ArgumentException("Chunk must not be empty.", nameof(chunk));

            int n = chunk.Length;

            if (!NeedsHidden)
            {
                _trunk.ForwardPrompt(chunk, null, StepLogits);
                _speculator.Commit(chunk, null, startPos);
            }
            else if (_speculator.HandlesOwnPrefill)
            {
                // The trunk keeps the drafter in sync itself and only hands
                // back the last row's hidden state.
                _trunk.ForwardPrompt(chunk, _pendingH, StepLogits);
            }
            else if (promptEnd > 0 && _speculator.PrefillContextRows < int.MaxValue
                && (long)startPos + n <= (long)promptEnd - _speculator.PrefillContextRows)
            {
                // Every row of this chunk is older than the drafter's context at the
                // end of the prompt, so later rows overwrite whatever it would write.
                // Keep only the last row's hidden state: the next chunk's carry-in.
                // A null-row commit reports the gap.
                EnsureChunkBuffers(1);
                _trunk.ForwardPrompt(chunk, _lastRowH, StepLogits);
                _speculator.Commit(chunk, null, startPos);
                Array.Copy(_lastRowH, 0, _pendingH, 0, _hidden);
            }
            else
            {
                EnsureChunkBuffers(n);

                _trunk.ForwardPrompt(chunk, _chunkH, StepLogits);

                // Pair token k with the hidden state of the token before it. Done
                // IN PLACE: the only row still needed after the shift is the last
                // one (it becomes the next chunk's carry-in), so save that, slide
                // the block down a row and prepend the carried-in row. A second
                // chunk-sized buffer used to hold the result, which for a DFlash
                // feature row (33280 floats, 130 KB) is 130 MB at a 1024-row chunk
                // - and doubling the prefill chunk is worth far more than the
                // buffer it costs. Array.Copy is memmove-safe on overlap.
                Array.Copy(_chunkH, (long)(n - 1) * _hidden, _lastRowH, 0, _hidden);
                if (n > 1)
                    Array.Copy(_chunkH, 0, _chunkH, _hidden, (long)(n - 1) * _hidden);
                Array.Copy(_pendingH, 0, _chunkH, 0, _hidden);
                _speculator.Commit(chunk, _chunkH, startPos);

                Array.Copy(_lastRowH, 0, _pendingH, 0, _hidden);
            }
            // Every branch that needs a carry left the chunk's last row in it: the next chunk, or the first draft, chains
            // from it (an execution armed over a reused prefix, SeedCommitted, had none before this prompt).
            if (NeedsHidden)
                _carryValid = true;

            float[] logits = new float[_vocab];
            Array.Copy(StepLogits, logits, _vocab);
            return logits;
        }

        /// <summary>
        /// <see cref="PrefillStep"/> for a prompt chunk another forward ran: <paramref name="rows"/> holds the drafter
        /// features of its last c rows (c x <see cref="ISpeculativeTarget.SpecFeatureSize"/>, c from
        /// <see cref="PrefillFeatureRows"/>: every row, or those the drafter's context needs), captured by a forward of
        /// several requests' work (the unified step). The speculator's state then covers the chunk as if this
        /// execution had forwarded it (older tokens without features), and the last row's features carry into the next
        /// chunk or the first draft.
        /// </summary>
        public void CommitPrefill(int[] chunk, int startPos, float[] rows, int promptEnd = -1)
        {
            if (chunk == null || chunk.Length == 0)
                throw new ArgumentException("Chunk must not be empty.", nameof(chunk));
            int n = chunk.Length;
            if (!NeedsHidden)
            {
                _speculator.Commit(chunk, null, startPos);
                return;
            }
            // The rows hold the chunk's last c rows' features (PrefillFeatureRows): all of them, or those the drafter's
            // context needs and the one before them.
            long c = rows == null ? 0 : Math.Min(n, rows.LongLength / _hidden);
            if (c < 1)
                throw new ArgumentException($"A prompt chunk needs at least its last row's {_hidden} feature floats.", nameof(rows));
            EnsureChunkBuffers(n);
            Array.Copy(rows!, (c - 1) * _hidden, _lastRowH!, 0, _hidden);
            if (_speculator.HandlesOwnPrefill)
            {
                // A drafter the trunk keeps in sync itself needs only the carry.
            }
            else if (c < n)
            {
                // Tokens 0 .. n-c are older than the drafter's context at the prompt's end (their preceding rows were
                // not captured); the rest pair with the captured rows before them.
                int head = (int)(n - c + 1);
                _speculator.Commit(chunk[..head], null, startPos);
                if (head < n)
                {
                    var tailRows = new float[(n - head) * (long)_hidden];
                    Array.Copy(rows!, 0, tailRows, 0, tailRows.LongLength);
                    _speculator.Commit(chunk[head..], tailRows, startPos + head);
                }
            }
            else if (promptEnd > 0 && _speculator.PrefillContextRows < int.MaxValue
                && (long)startPos + n <= (long)promptEnd - _speculator.PrefillContextRows)
            {
                _speculator.Commit(chunk, null, startPos);   // older than the drafter's context at the prompt's end
            }
            else
            {
                // Token k pairs with the features of the token before it (see PrefillStep).
                Array.Copy(_pendingH!, 0, _chunkH!, 0, _hidden);
                if (n > 1)
                    Array.Copy(rows!, 0, _chunkH!, _hidden, (long)(n - 1) * _hidden);
                _speculator.Commit(chunk, _chunkH, startPos);
            }
            Array.Copy(_lastRowH!, 0, _pendingH!, 0, _hidden);
            _carryValid = true;
        }

        /// <summary>
        /// One speculative decode step for <paramref name="lastToken"/> at trunk
        /// position <paramref name="position"/> (== tokens already in the cache).
        /// <paramref name="kMax"/> additionally caps this step's draft window
        /// (token budget, KV block capacity); the effective window is
        /// min(kMax, <see cref="MaxDraftTokens"/>, context headroom) and a
        /// non-positive window degrades to a plain decode.
        /// <paramref name="drawNext"/> draws a token from a verify-row logits
        /// copy with the caller's sampler; <paramref name="onDraftAccepted"/>
        /// fires for each accepted draft BEFORE the next row is drawn so the
        /// caller can keep its penalty history exact;
        /// <paramref name="adjustDraftLogits"/> (optional) mutates draft logits
        /// in place given the drafts pending in this window;
        /// <paramref name="history"/> (optional) is the caller's emitted-token
        /// history, for algorithms that mine it.
        /// <paramref name="drawGreedy"/> explicitly authorizes token-only verify
        /// for a plain greedy sampler: it receives raw first-max ids and must apply
        /// the same forced-token and stop checks as drawNext. A successful token-only
        /// verify returns null NextLogits; the drawn NextToken must be retained.
        /// <paramref name="greedyDrafts"/> says how many of the proposals such a verify
        /// may forward (null: all of them): a row after one the caller must draw from
        /// logits has none. <paramref name="draws"/>: the noise of the reply's next draws
        /// (<see cref="DraftContext.Draws"/>).
        /// The trunk advances to <c>position + AcceptedCount + 1</c>.
        /// </summary>
        public SpeculativeStepOutcome DecodeStep(
            int lastToken,
            int position,
            int kMax,
            Func<float[], int> drawNext,
            Action<float[], IReadOnlyList<int>>? adjustDraftLogits = null,
            Action<int>? onDraftAccepted = null,
            IReadOnlyList<int>? history = null,
            Func<int, int>? drawGreedy = null,
            GreedyDraftLimit? greedyDrafts = null,
            NextDraws draws = default)
        {
            ArgumentNullException.ThrowIfNull(drawNext);

            long tStep0 = Timestamp();
            // Governor: a step it declines becomes a plain decode, which is the
            // same path an all-low-confidence draft window already takes (and so
            // keeps the drafter's own state in sync via the commit below).
            bool governorDeclined = false;
            if (!Governor.AllowsSpeculation())
            {
                governorDeclined = true;
                kMax = 0;
                // Only a genuine park counts. The calibration plain steps that a
                // round takes to establish its baseline also come through here, and
                // counting them made a perfectly healthy run report "parked 3",
                // which is indistinguishable from a short real park in a log.
                if (Governor.IsParked)
                    Stats.ParkedSteps++;
            }

            kMax = Math.Min(kMax, Math.Min(MaxDraftTokens, _model.SpecSoloMaxDraftTokens));
            // Verify needs position + K + 1 trunk slots; drafting writes drafter
            // rows up to position + K.
            kMax = Math.Min(kMax, _model.MaxContextLength - position - 2);
            // No carried hidden state yet (armed over a plain prefill) and none the
            // drafter held: this step runs plain and captures it.
            if (kMax > 0 && !EnsureCarry(position))
                kMax = 0;

            _draftTokens.Clear();
            if (kMax > 0)
            {
                long tDraft0 = Timestamp();
                _model.SpecEnsureCapacity(position + kMax + 1);
                _speculator.Propose(
                    new DraftContext
                    {
                        LastToken = lastToken,
                        Position = position,
                        MaxTokens = kMax,
                        CarryHidden = _pendingH,
                        History = history,
                        AdjustLogits = adjustDraftLogits,
                        Draws = draws,
                    },
                    _draftTokens);
                if (_draftTokens.Count > kMax)
                    throw new InvalidOperationException(
                        $"The {_speculator.Name} speculator proposed {_draftTokens.Count} tokens "
                        + $"for a verification window limited to {kMax} drafts.");
                if (drawGreedy != null && greedyDrafts?.Invoke(CollectionsMarshal.AsSpan(_draftTokens)) is { } forwardable
                    && forwardable < _draftTokens.Count)
                    TrimDrafts(_draftTokens, forwardable);
                Stats.DraftTicks += Timestamp() - tDraft0;
            }

            if (_draftTokens.Count == 0)
            {
                // Plain decode step (still captures h + keeps the drafter in sync).
                Stats.PlainSteps++;
                _plainRun++;
                long tPlain0 = Timestamp();
                _oneToken[0] = lastToken;
                // A seeded start has no carry for this token: hand the speculator the
                // token with no hidden row (a head that starts mid-sequence accepts
                // that, by contract) rather than a row of zeros dressed as one.
                bool carryKnown = CarryValid;
                // While the GOVERNOR has parked a learned head that can resume after
                // a gap, the hidden state is not needed - nothing will draft from it
                // until the park ends - so the step takes the model's own decode when
                // the trunk offers it, and the first step after the park captures the
                // carry again. Otherwise the park was measured against a plain step
                // that is itself dearer than the real one (a one-row speculative
                // forward with a per-op head), and the governor kept calling
                // speculation a win against that inflated baseline: E4B-IQ4_XS on the
                // host benchmark ran prose at 23-40 tok/s under it, against 65 plain.
                bool cheapPlain = !NeedsHidden
                    || (governorDeclined && _speculator.CanArmAfterPrefixReuse && _trunk.HasCheapPlainStep);
                // A model whose plain step costs a graph-family switch keeps
                // isolated plain steps in the speculative family, because paying the
                // switch twice for one token is dearer than the step it saves. That
                // reasoning stops holding once plain steps stop being isolated: a
                // drafter that proposes nothing for a long stretch was leaving every
                // one of those tokens on the dear family (93 of 101 steps on a
                // measured Qwen 3.5 run, 50 ms each against 9.2 ms for the model's
                // own decode). After PlainRunBeforeSwitch consecutive plain steps the
                // switch is amortized by the run itself, so take it and stay there
                // until something actually drafts.
                bool plainRunDominates = _plainRun > PlainRunBeforeSwitch;
                if (cheapPlain)
                    _trunk.ForwardPlain(lastToken, StepLogits,
                        parked: governorDeclined || plainRunDominates);   // the model's own decode step
                else
                    _trunk.Forward(_oneToken, _verifyH, StepLogits, allLogitsRows: false);
                if (NeedsHidden)
                    Array.Copy(_pendingH, 0, _catchUpH, 0, _hidden);
                _speculator.Commit(_oneToken, NeedsHidden && !carryKnown ? null : _catchUpH, position);
                if (NeedsHidden)
                {
                    if (cheapPlain)
                    {
                        _carryValid = false;   // captured again by the first step after the park
                    }
                    else
                    {
                        Array.Copy(_verifyH, 0, _pendingH, 0, _hidden);
                        _carryValid = true;
                    }
                }
                Stats.PlainTicks += Timestamp() - tPlain0;

                // Reused, not freshly allocated: a vocabulary row is 500-600 KB, so
                // one array per decoded token is a large-object allocation per token
                // on a path that is otherwise a few milliseconds. The non-speculative
                // route hands back the model's own buffer under the same
                // consume-before-the-next-forward contract; this buffer is written
                // only here, so it survives until the next plain step.
                _plainOut ??= new float[_vocab];
                Array.Copy(StepLogits, _plainOut, _vocab);
                float[] plainLogits = _plainOut;
                // A step whose DRAFT ran and proposed nothing (the head under its gate)
                // is speculation's cost - the head pass is in it - not the plain
                // baseline's: charged to plain it inflated the baseline every verdict
                // is measured against, and a head that stayed under its gate never
                // filled the probe's speculative quota, so the round never closed and
                // the head ran on every step unparked.
                // That holds for a matchless n-gram lookup too, although it paid no head
                // pass: its step still ran on the SPECULATIVE path's plain step, which on
                // a trunk whose families differ (Qwen 3.5) is the dearer one, and that is
                // exactly the cost a parked step would not pay. Counting such steps as
                // plain instead inflated the baseline with them and let n-gram run
                // through prose unparked: Qwen prose fell from 47 to 38 tok/s.
                RecordStep(speculated: kMax > 0, tokensEmitted: 1, tStep0);
                return new SpeculativeStepOutcome
                {
                    AcceptedCount = 0,
                    NextToken = -1,
                    NextLogits = plainLogits,
                    UsedSpeculation = false,
                };
            }

            // VERIFY: one batched trunk forward over [lastToken, d1..dK].
            Stats.VerifySteps++;
            _plainRun = 0;
            int k = _draftTokens.Count;
            int[] batch = new int[k + 1];
            batch[0] = lastToken;
            for (int i = 0; i < k; i++)
                batch[i + 1] = _draftTokens[i];

            long tSnap0 = Timestamp();
            _trunk.SnapshotRecurrentState();
            long tVerify0 = Timestamp();
            Stats.SnapshotTicks += tVerify0 - tSnap0;
            // Supplying drawGreedy is an explicit promise that each row reduces to
            // raw argmax after the caller's forced-token/stop checks. Legacy callers
            // always receive full logits, including when a target declines the hook.
            bool greedyVerify = drawGreedy != null && _trunk.TryForwardGreedyVerify(batch, _verifyH, VerifyDrawn);
            if (!greedyVerify)
                _trunk.Forward(batch, _verifyH, VerifyLogits, allLogitsRows: true);
            long tCommit0 = Timestamp();
            Stats.VerifyTicks += tCommit0 - tVerify0;

            int m = 0;
            int nextToken;
            while (true)
            {
                int drawn;
                if (greedyVerify)
                    drawn = drawGreedy!(VerifyDrawn[m]);
                else
                {
                    Array.Copy(VerifyLogits, (long)m * _vocab, RowLogits, 0, _vocab);
                    drawn = drawNext(RowLogits);
                }
                if (m < k && drawn == _draftTokens[m])
                {
                    onDraftAccepted?.Invoke(drawn);
                    m++;
                    continue;
                }
                nextToken = drawn;
                break;
            }

            Stats.TokensDrafted += k;
            Stats.TokensAccepted += m;
            Telemetry.TensorSharpMetrics.SpeculativeTokensDrafted.Add(k, _architectureTag, _speculatorTag);
            Telemetry.TensorSharpMetrics.SpeculativeTokensAccepted.Add(m, _architectureTag, _speculatorTag);
            RecordAcceptedLength(k, m);

            // Tell the trunk the accept count BEFORE deciding how to roll back: a
            // trunk that deferred post-verify state until this was known settles it
            // now, and that is what can turn the partial-acceptance branch below from
            // a whole second forward into a position rewind.
            _trunk.OnVerifyAccepted(m, k);

            // The tokens this step commits to the trunk: the verify batch's
            // accepted prefix plus the token it started from.
            int[] keep = new int[m + 1];
            Array.Copy(batch, keep, m + 1);

            // Partial acceptance. Fast path: if the verify already persisted
            // reusable KV for the accepted prefix (no recurrent state), just keep
            // those writes and advance the position - the kept-prefix re-forward
            // is redundant (it would recompute byte-identical KV). This is the
            // dominant rollback cost on long contexts. Otherwise roll back to the
            // pre-verify checkpoint and re-advance over the kept prefix.
            // The row draws, the accept count's settling and that fast path are the
            // step's commit; a rollback is the re-forward alone.
            bool keptInPlace = m == k || _trunk.TryCommitVerifiedPrefix(position + m + 1);
            Stats.CommitTicks += Timestamp() - tCommit0;
            if (m < k)
                Stats.RollbackSteps++;
            if (!keptInPlace)
            {
                long tRoll0 = Timestamp();
                _trunk.Rollback(position);
                _trunk.Forward(keep, null, StepLogits, allLogitsRows: false);
                Stats.RollbackTicks += Timestamp() - tRoll0;
            }

            // Hand the kept tokens to the speculator with their exact trunk
            // hidden states.
            {
                long tCatch0 = Timestamp();
                if (NeedsHidden)
                {
                    Array.Copy(_pendingH, 0, _catchUpH, 0, _hidden);
                    if (m > 0)
                        Array.Copy(_verifyH, 0, _catchUpH, _hidden, (long)m * _hidden);
                }
                _speculator.Commit(keep, _catchUpH, position);
                Stats.CatchUpTicks += Timestamp() - tCatch0;
            }

            if (NeedsHidden)
                Array.Copy(_verifyH, (long)m * _hidden, _pendingH, 0, _hidden);

            float[]? nextLogits = null;
            if (!greedyVerify)
            {
                nextLogits = new float[_vocab];
                Array.Copy(VerifyLogits, (long)m * _vocab, nextLogits, 0, _vocab);
            }
            // m accepted drafts plus the corrected/bonus token.
            RecordStep(speculated: true, tokensEmitted: m + 1, tStep0);
            return new SpeculativeStepOutcome
            {
                AcceptedCount = m,
                NextToken = nextToken,
                NextLogits = nextLogits,
                UsedSpeculation = true,
                VerifiedWindow = batch,
                VerifiedLogits = greedyVerify ? null : VerifyLogits,
                VerifiedDraws = greedyVerify ? VerifyDrawn : null,
            };
        }

        /// <summary>
        /// Batched step, first half: draft for this sequence ahead of a verify that
        /// serves several sequences at once (<see cref="IBatchedSpeculativeTarget"/>).
        /// The caller binds this sequence's drafter state first. Returns the number of
        /// drafts in <paramref name="draftsOut"/>; 0 (no carry yet, no room) means the
        /// sequence rides the verify with its anchor alone. The cost governor is not
        /// consulted here: beside other sequences a window costs a few columns of a shared
        /// sweep, and the plain alternative is a step of the same sweep. A step that serves
        /// the sequence alone asks it first (<see cref="BeginSoloBatchStep"/>).
        /// <paramref name="treeWindow"/>: the widest window whose proposals may branch (0: chains). Under <see cref="Yield"/> a
        /// block drafter that hands over its lattice then proposes a <see cref="Tree"/> of up to that many rows, no deeper than
        /// <paramref name="kMax"/>. <paramref name="draws"/>: the noise of the reply's next draws (<see cref="DraftContext.Draws"/>).
        /// </summary>
        public int ProposeForBatch(int lastToken, int position, int kMax, List<int> draftsOut,
            Action<float[], IReadOnlyList<int>>? adjustDraftLogits = null, int lanes = 1, Func<int, int>? windowOf = null, int treeWindow = 0,
            NextDraws draws = default)
        {
            ArgumentNullException.ThrowIfNull(draftsOut);
            draftsOut.Clear();
            ClearProposals();
            _stepDraftTokens = 0;
            (_speculator as BlockDraftSpeculator)?.ForgetLastBlock();
            kMax = Math.Min(kMax, MaxDraftTokens);
            kMax = Math.Min(kMax, _model.MaxContextLength - position - 2);
            if (kMax <= 0 || !EnsureCarry(position))
                return 0;
            long t0 = Timestamp();
            if (treeWindow > 1 && _yield != null && _speculator is BlockDraftSpeculator branching)
            {
                int depth = PlanTreeTokens(kMax, lanes);
                DraftLattice? lattice = branching.ProposeLattice(new DraftContext
                {
                    LastToken = lastToken, Position = position, MaxTokens = depth, CarryHidden = _pendingH, Draws = draws,
                });
                if (lattice != null)
                {
                    GrowTree(lattice, treeWindow - 1, depth, draftsOut);
                    Stats.DraftTicks += Timestamp() - t0;
                    _stepDraftTokens = depth;
                    _batchStepDrafted = true;
                    return draftsOut.Count;
                }
            }
            kMax = PlanDraftTokens(kMax, lanes, windowOf);
            var draft = new DraftContext
            {
                LastToken = lastToken,
                Position = position,
                MaxTokens = kMax,
                CarryHidden = _pendingH,
                AdjustLogits = adjustDraftLogits,
                Draws = draws,
            };
            // Under the yield policy every proposal comes back with its confidence, and the caller verifies as many as
            // their expected yield pays for (ChooseWindow); else the speculator's own gate has kept its drafts.
            if (_yield != null)
                _speculator.ProposeScored(draft, draftsOut, _draftConf);
            else
                _speculator.Propose(draft, draftsOut);
            if (draftsOut.Count > kMax)
                throw new InvalidOperationException(
                    $"The {_speculator.Name} speculator proposed {draftsOut.Count} tokens "
                    + $"for a verification window limited to {kMax} drafts.");
            Stats.DraftTicks += Timestamp() - t0;
            // What the pass is priced at (the table's time for a draft asked for this many tokens); a lookup has no pass.
            _stepDraftTokens = NeedsHidden ? kMax : 0;
            // The solo step's governor sample is speculative when the step paid for speculation: a learned drafter ran its
            // head, or there are drafts to verify. A weight-free drafter's matchless lookup paid nothing, and the step then
            // runs the batched verify with its anchor alone, which on the unified trunk is the plain decode step itself
            // (Muse-Glimmer-30B on ggml_cuda: 16.07 ms against plain decoding's 16.18). Counted as speculative, those steps
            // diluted every probe of free prose toward plain cost and won it: n-gram took 36 verify windows over a 512-token
            // answer (3% accepted, 8 wins and 8 losses) and ran 5% under plain.
            _batchStepDrafted = draftsOut.Count > 0 || NeedsHidden;
            return draftsOut.Count;
        }

        /// <summary>
        /// A batched step that serves this sequence alone is its solo decode step, and the cost governor judges it as it
        /// judges <see cref="DecodeStep"/>: whether this step may draft (a declined step rides the verify with its anchor
        /// alone, which keeps the drafter's state in step: the plain step the governor measures as its baseline, as a parked
        /// solo step runs one-row <see cref="ISpeculativeTarget.SpecForward"/>). Pair with <see cref="EndSoloBatchStep"/>.
        /// Ungoverned, a lone request on the unified step drafted every step whatever the drafts cost: Muse-Glimmer-30B's DFlash
        /// on an M5 Pro decoded an essay at 20.9 tok/s against 21.9 plain (governed 21.6), where its legacy model's governed solo
        /// step parked. Where drafting wins, the governor's calibration steps cost 1-2% (Qwen3.8-27B with DFlash2: 35.7 against
        /// 36.1 tok/s over five prompts). Several sequences' steps stay ungoverned (<see cref="ProposeForBatch"/>).
        /// </summary>
        public bool BeginSoloBatchStep()
        {
            ResetBatchStepDrafted();
            // The table holds what a plain step costs this request (the plain decode step where its drafter parks there,
            // else the one-row verify): the governor takes no baseline steps to measure it.
            if (_yield != null && Governor.KnownPlainTicksPerToken <= 0)
                Governor.KnownPlainTicksPerToken = CanParkOnPlainDecode ? _yield.ModeledPlainTicks : _yield.ModeledStepTicks(1, 1, 0);
            bool allows = Governor.AllowsSpeculation();
            if (!allows && Governor.IsParked)
                Stats.ParkedSteps++;
            return allows;
        }

        /// <summary>The solo batched step <see cref="BeginSoloBatchStep"/> began has emitted <paramref name="tokensEmitted"/>
        /// tokens in <paramref name="elapsedTicks"/>: a speculative sample when the drafter ran (whatever it proposed, as
        /// <see cref="DecodeStep"/> counts a draft under the gate), a plain one otherwise.</summary>
        public void EndSoloBatchStep(int tokensEmitted, long elapsedTicks)
            => RecordStepTicks(_batchStepDrafted, tokensEmitted, elapsedTicks);

        /// <summary>
        /// <see cref="EndSoloBatchStep(int, long)"/> for a step whose verify of <paramref name="window"/> rows took
        /// <paramref name="windowTicks"/> of its <paramref name="elapsedTicks"/>. Under <see cref="Yield"/> the governor
        /// judges the step at what its window and its draft pass cost in the table, not at what the clock read: its
        /// verdicts then follow the request alone, as the windows do, and a step that built a graph (a 256-token first
        /// request on an RTX PRO 4000 read plain decoding at 19.5 ms a token where it takes 10.2) weighs what its width
        /// costs.
        /// </summary>
        public void EndSoloBatchStep(int tokensEmitted, long elapsedTicks, int window, long windowTicks)
        {
            // A plain sample is what parking buys: the plain decode step where this request's drafter parks there
            // (CanParkOnPlainDecode), else the one-row verify that keeps its drafter in step.
            if (_yield != null && window > 0)
                elapsedTicks = !_batchStepDrafted && window == 1 && CanParkOnPlainDecode
                    ? _yield.ModeledPlainTicks : _yield.ModeledStepTicks(1, window, _stepDraftTokens);
            RecordStepTicks(_batchStepDrafted, tokensEmitted, elapsedTicks);
        }

        // Whether this step's drafter ran (ProposeForBatch, AcceptBatchDraft, AcceptBatchChain): a solo step's governor sample.
        private bool _batchStepDrafted;
        internal bool BatchStepDrafted => _batchStepDrafted;
        internal void ResetBatchStepDrafted() => _batchStepDrafted = false;

        /// <summary>A batched step begins: no drafter pass has been asked for yet (what the step is priced by).</summary>
        internal void ResetStepDraftTokens() => _stepDraftTokens = 0;

        internal void NoteBatchSuffixProbe(bool proposed, long ticks)
        {
            _batchStepDrafted |= proposed;
            Stats.DraftTicks += ticks;
        }

        /// <summary>True when this execution's drafts can come from a block drafted for
        /// several sequences in one pass (<see cref="IBatchedSpeculativeTarget.TryDraftBatch"/>).</summary>
        public bool SupportsBatchDraft => NeedsHidden && _speculator is BlockDraftSpeculator;

        /// <summary>
        /// Batched step, first half when drafting for several sequences in one pass:
        /// whether this sequence drafts at all this step and, if so, its carried
        /// feature row and draft cap. The same gates as <see cref="ProposeForBatch"/>, the
        /// carry the drafter holds taken as it takes it (the first draft after a prompt the
        /// trunk kept the drafter in step with); the caller binds this sequence's drafter
        /// state first. <paramref name="trees"/>: the pass will be asked for lattices.
        /// </summary>
        public bool TryPrepareBatchDraft(int position, int kMax, [NotNullWhen(true)] out float[]? carry, out int maxTokens,
            int lanes = 2, bool trees = false)
        {
            carry = null;
            ClearProposals();
            _stepDraftTokens = 0;
            (_speculator as BlockDraftSpeculator)?.ForgetLastBlock();
            maxTokens = Math.Min(Math.Min(kMax, MaxDraftTokens), _model.MaxContextLength - position - 2);
            if (!SupportsBatchDraft || maxTokens <= 0 || !EnsureCarry(position))
                return false;
            maxTokens = trees && _yield != null ? PlanTreeTokens(maxTokens, lanes) : PlanDraftTokens(maxTokens, lanes, windowOf: null);
            carry = _pendingH!;
            return true;
        }

        /// <summary>This sequence's <paramref name="lattice"/> of a pass over several sequences
        /// (<see cref="IBatchedSpeculativeTarget.TryDraftBatchLattices"/>) as its proposals, under the noise of its next
        /// <paramref name="draws"/>: a <see cref="Tree"/> of up to <paramref name="treeWindow"/> rows, no deeper than
        /// <paramref name="maxTokens"/>, or the lattice's chain where proposals do not branch (0).</summary>
        public int AcceptBatchLattice(DraftLattice lattice, int maxTokens, int treeWindow, List<int> draftsOut, long draftTicks,
            NextDraws draws = default)
        {
            ArgumentNullException.ThrowIfNull(lattice);
            ArgumentNullException.ThrowIfNull(draftsOut);
            lattice = lattice.Under(draws);
            if (treeWindow <= 1 || _yield == null)
            {
                var tokens = new int[lattice.Positions];
                var confidence = new float[lattice.Positions];
                lattice.Chain(tokens, confidence);
                return AcceptBatchDraft(tokens, confidence, maxTokens, draftsOut, draftTicks);
            }
            Stats.DraftTicks += draftTicks;
            _stepDraftTokens = Math.Max(1, Math.Min(lattice.Positions, MaxDraftTokens));
            _batchStepDrafted = true;
            GrowTree(lattice, treeWindow - 1, maxTokens, draftsOut);
            return draftsOut.Count;
        }

        /// <summary>This sequence's share of writing a batched step's catch-ups after the step (a model that writes every
        /// sequence's at once when the step ends, <see cref="IBatchedSpeculativeTarget.BeginBatchedSpeculation"/>): catch-up
        /// time of a step that verified drafts, plain time of one that drafted nothing, as <see cref="CommitBatch"/> counts
        /// its own.</summary>
        public void AddBatchCatchUp(long ticks, bool drafted)
        {
            if (drafted)
                Stats.CatchUpTicks += ticks;
            else
                Stats.PlainTicks += ticks;
        }

        /// <summary>Apply the drafter's gate to a block drafted for this sequence by a
        /// multi-sequence pass. Returns the number of drafts in
        /// <paramref name="draftsOut"/>.</summary>
        public int AcceptBatchDraft(int[] blockTokens, float[] blockConf, int maxTokens, List<int> draftsOut, long draftTicks)
        {
            ArgumentNullException.ThrowIfNull(draftsOut);
            draftsOut.Clear();
            ClearProposals();
            Stats.DraftTicks += draftTicks;
            _stepDraftTokens = Math.Max(1, Math.Min(blockTokens.Length, MaxDraftTokens));
            _batchStepDrafted = true;
            if (_speculator is not BlockDraftSpeculator block)
                return 0;
            int n = Math.Min(blockTokens.Length, blockConf.Length);
            return _yield != null
                ? block.TakeScored(blockTokens, blockConf, n, maxTokens, draftsOut, _draftConf)
                : block.SelectDrafts(blockTokens, blockConf, n, maxTokens, draftsOut);
        }

        /// <summary>
        /// Pads this step's drafts (the gated prefix of the block its drafter proposed this step) with the block's next
        /// proposals, up to <paramref name="maxTokens"/>: the rows a verify window rounded up to its row class
        /// (<see cref="IBatchedSpeculativeTarget.SelectBatchedVerifyWindow"/>) runs anyway take proposals that can still be
        /// accepted instead of copies of the last token that never are, and a step whose gate kept none of a block it paid for
        /// can verify its first proposal (<see cref="IBatchedSpeculativeTarget.BatchedSpecVerifiesSunkProposal"/>). Only a block
        /// drafter has them; returns how many were appended.
        /// </summary>
        public int AppendLookahead(List<int> drafts, int maxTokens)
        {
            ArgumentNullException.ThrowIfNull(drafts);
            // (A tree was cut to its window's rows: it has what a wider one could take.)
            if (_treeStep || _speculator is not BlockDraftSpeculator block)
                return 0;
            return block.AppendLookahead(drafts, Math.Min(maxTokens, MaxDraftTokens));
        }

        /// <summary>True when this execution's drafts can come from a per-token head's chain run for several
        /// sequences in one pass (<see cref="IBatchedSpeculativeTarget.TryDraftChainBatch"/>).</summary>
        public bool SupportsBatchChain => NeedsHidden && _speculator is DraftHeadSpeculator;

        /// <summary>
        /// Batched step, first half when several sequences' draft heads chain in one pass: whether this sequence drafts
        /// at all this step (the same gates as <see cref="ProposeForBatch"/>, the held carry taken as it takes it) and, if
        /// so, the rows its chain starts with (the stashed catch-up folded in front of <paramref name="lastToken"/>, see
        /// <see cref="DraftHeadSpeculator.PrepareChain"/>), where they start, and its draft cap. The caller binds this
        /// sequence's drafter state first; nothing is taken from the speculator until <see cref="AcceptBatchChain"/>.
        /// </summary>
        public bool TryPrepareBatchChain(int lastToken, int position, int kMax, [NotNullWhen(true)] out int[]? tokens,
            [NotNullWhen(true)] out float[]? hRows, out int start, out int maxTokens, int lanes = 2)
        {
            tokens = null;
            hRows = null;
            start = position;
            maxTokens = Math.Min(Math.Min(kMax, MaxDraftTokens), _model.MaxContextLength - position - 2);
            ClearProposals();
            _stepDraftTokens = 0;
            if (!SupportsBatchChain || maxTokens <= 0 || !EnsureCarry(position))
                return false;
            maxTokens = PlanDraftTokens(maxTokens, lanes, windowOf: null);
            ((DraftHeadSpeculator)_speculator).PrepareChain(lastToken, position, _pendingH!, out tokens, out hRows, out start);
            return true;
        }

        /// <summary>Batched step, second half: the pass ran this sequence's chain (<paramref name="steps"/> steps of
        /// <paramref name="ids"/> and <paramref name="probs"/>); the drafter's gate keeps its drafts. Returns the number of
        /// drafts in <paramref name="draftsOut"/>.</summary>
        public int AcceptBatchChain(int[] ids, float[] probs, int steps, List<int> draftsOut, long draftTicks)
        {
            ArgumentNullException.ThrowIfNull(draftsOut);
            draftsOut.Clear();
            ClearProposals();
            Stats.DraftTicks += draftTicks;
            _stepDraftTokens = Math.Max(1, steps);
            _batchStepDrafted = true;
            if (_speculator is not DraftHeadSpeculator head)
                return 0;
            int count = head.AcceptChain(ids, probs, steps, draftsOut, _yield != null ? _draftConf : null);
            if (count > MaxDraftTokens)
                throw new InvalidOperationException(
                    $"A batched draft chain proposed {count} tokens for a window limited to {MaxDraftTokens} drafts.");
            return count;
        }

        /// <summary>One verify window's accepted drafts, by how many it drafted
        /// (tensorsharp.speculative.accepted_length): the distribution behind the drafted and accepted totals.</summary>
        private void RecordAcceptedLength(int drafted, int accepted)
        {
            var histogram = Telemetry.TensorSharpMetrics.SpeculativeAcceptedLength;
            if (histogram.Enabled && drafted > 0)
                histogram.Record(accepted, _architectureTag, _speculatorTag,
                    new KeyValuePair<string, object?>(Telemetry.TelemetryAttributes.SpeculativeDrafted, drafted));
        }

        /// <summary>
        /// Batched step, second half: the trunk verified [<paramref name="lastToken"/>,
        /// drafts] at <paramref name="position"/> and kept the anchor plus
        /// <paramref name="accepted"/> drafts. Hands the kept tokens to the speculator
        /// with their trunk taps (<paramref name="rowFeatures"/> from
        /// <paramref name="rowOffset"/>, one SpecFeatureSize row per verify row) and
        /// carries the last kept row into the next draft. The caller binds this
        /// sequence's drafter state first and has already advanced the trunk.
        /// <paramref name="verifyTicks"/> is this sequence's share of the verify forward alone (its draft is counted
        /// where it ran), <paramref name="commitTicks"/> its share of the row draws and the trunk's commit; a step that
        /// drafted nothing is a plain step, charged both and its own catch-up, as the solo plain step is.
        /// Of a <see cref="Tree"/>, <paramref name="path"/> holds the accepted proposals' rows in the order of their text (row
        /// i + 1 is <paramref name="drafts"/>[i]).
        /// </summary>
        public void CommitBatch(int lastToken, int position, IReadOnlyList<int> drafts, int accepted,
            float[]? rowFeatures, long rowOffset, long verifyTicks, long commitTicks = 0,
            DraftSource source = DraftSource.Speculator, bool cutShort = false, int matchClass = 0, int lanes = 1, int window = 0,
            IReadOnlyList<int>? path = null)
        {
            ArgumentNullException.ThrowIfNull(drafts);
            if (accepted < 0 || accepted > drafts.Count || path != null && path.Count != accepted)
                throw new ArgumentOutOfRangeException(nameof(accepted));
            int k = drafts.Count;
            // What the policy learns its acceptance from: this window's proposals, by confidence where the drafter gave one,
            // by its class of match length for a lookup; and what a drafter pass was worth.
            bool tree = _treeStep && source == DraftSource.Speculator && path != null;
            if (tree)
                _yield?.RecordTree(_tree, path!, cutShort, _stepDraftTokens, lanes);
            else
                _yield?.RecordWindow(source, source == DraftSource.Speculator ? _draftConf : null, k, accepted, cutShort, matchClass);
            if (_yield != null && source == DraftSource.Speculator && window > 0 && _stepDraftTokens > 0)
                _yield.RecordDrafterWorth(lanes, accepted, window, _stepDraftTokens);
            int deepest = k;
            if (tree)
            {
                deepest = 0;
                for (int i = 0; i < k; i++) deepest = Math.Max(deepest, _tree.Depth(i));
            }
            if (source == DraftSource.Speculator && k > 0 && (accepted == deepest || accepted == 0))
                _planAge = PlanPeriod;
            if (k > 0)
            {
                Stats.VerifySteps++;
                if (tree && _tree.Branches) Stats.TreeSteps++;
                Stats.TokensDrafted += k;
                Stats.TokensAccepted += accepted;
                if (_yield != null && source == DraftSource.Lookup)
                {
                    Stats.LookupSteps++;
                    Stats.LookupAccepted += accepted;
                }
                Telemetry.TensorSharpMetrics.SpeculativeTokensDrafted.Add(k, _architectureTag, _speculatorTag);
                Telemetry.TensorSharpMetrics.SpeculativeTokensAccepted.Add(accepted, _architectureTag, _speculatorTag);
                RecordAcceptedLength(k, accepted);
                if (accepted < k)
                    Stats.RollbackSteps++;
                Stats.VerifyTicks += verifyTicks;
                Stats.CommitTicks += commitTicks;
                _plainRun = 0;
            }
            else
            {
                Stats.PlainSteps++;
                Stats.PlainTicks += verifyTicks + commitTicks;
            }

            int[] keep = new int[accepted + 1];
            keep[0] = lastToken;
            for (int i = 0; i < accepted; i++)
                keep[i + 1] = drafts[path == null ? i : path[i] - 1];
            // The kept rows' features side by side, as a chain's are (a proposal never stands before its depth's row).
            if (path != null && NeedsHidden && rowFeatures != null)
                for (int i = 0; i < accepted; i++)
                    if (path[i] != i + 1)
                        Array.Copy(rowFeatures, rowOffset + (long)path[i] * _hidden, rowFeatures, rowOffset + (long)(i + 1) * _hidden, _hidden);
            long tCatch0 = Timestamp();
            if (!NeedsHidden || rowFeatures == null)
            {
                _speculator.Commit(keep, null, position);
                _carryValid = !NeedsHidden;
            }
            else
            {
                // Row k pairs token k with the taps of the token before it: the carried
                // row for the anchor, then the verify rows of the kept prefix.
                bool carryKnown = CarryValid;
                // A lookup's chain can keep more rows than the drafter's window holds (the buffer's first size).
                if (_catchUpH.LongLength < (long)(accepted + 1) * _hidden)
                    _catchUpH = new float[(long)(accepted + 1) * _hidden];
                Array.Copy(_pendingH, 0, _catchUpH, 0, _hidden);
                if (accepted > 0)
                    Array.Copy(rowFeatures, rowOffset, _catchUpH, _hidden, (long)accepted * _hidden);
                _speculator.Commit(keep, carryKnown ? _catchUpH : null, position);
                Array.Copy(rowFeatures, rowOffset + (long)accepted * _hidden, _pendingH, 0, _hidden);
                _carryValid = true;
            }
            // A plain step's catch-up is the plain step's, as on the solo path (DecodeStep's plain branch times its
            // speculator commit as plain): counted as catch-up, it made perVerifyMs' catch-up hold steps that verified
            // nothing.
            long catchUpTicks = Timestamp() - tCatch0;
            if (k > 0)
                Stats.CatchUpTicks += catchUpTicks;
            else
                Stats.PlainTicks += catchUpTicks;
        }

        public void Dispose() => _speculator.Dispose();

        private readonly int _governorWinsAtStart, _governorLossesAtStart, _governorParkedAtStart;

        private void RecordStep(bool speculated, int tokensEmitted, long tStep0)
            => RecordStepTicks(speculated, tokensEmitted, Timestamp() - tStep0);

        private void RecordStepTicks(bool speculated, int tokensEmitted, long elapsedTicks)
        {
            Governor.Record(speculated, tokensEmitted, elapsedTicks);
            Stats.PlainMsPerToken = Governor.PlainMsPerToken;
            Stats.SpecMsPerToken = Governor.SpecMsPerToken;
            Stats.GovernorWins = Governor.Wins - _governorWinsAtStart;
            Stats.GovernorLosses = Governor.Losses - _governorLossesAtStart;
            Stats.GovernorParkedSteps = Governor.ParkedSteps - _governorParkedAtStart;
        }

        [MemberNotNull(nameof(_chunkH), nameof(_lastRowH))]
        private void EnsureChunkBuffers(int chunkLen)
        {
            long need = (long)chunkLen * _hidden;
            if (_chunkH == null || _chunkH.Length < need)
                _chunkH = new float[need];
            _lastRowH ??= new float[_hidden];
        }
    }
}
