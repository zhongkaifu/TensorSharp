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
using System.Diagnostics;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// Decides, at run time and from measurement alone, whether speculation is
    /// currently worth doing - and parks it when it is not.
    ///
    /// Speculation is only ever a SPEED optimization (the emitted stream is
    /// identical either way), so it must never make decoding slower. Whether it
    /// pays off is a property of the (model, drafter, backend) TRIPLE, not of
    /// the code: on Muse-Glimmer-30B (a sparse MoE where a decode step only
    /// touches the active experts) the 1.5 GB dense DFlash drafter costs roughly
    /// half a trunk step per drafted token, and measured end to end at every
    /// window size from 1 to 15 it ran 18-31% SLOWER than plain greedy despite a
    /// 70% acceptance rate. Acceptance rate alone cannot see that: it says
    /// nothing about what a draft COSTS relative to the trunk.
    ///
    /// So measure both and let the numbers decide. A round measures speculation
    /// first (so the very first decode step still speculates), then takes a
    /// short plain baseline, then judges. A win holds for
    /// <see cref="WinRecheckInterval"/> steps, a wide one longer each time it is
    /// confirmed (<see cref="WideWinFactor"/>); a loss parks drafting for a
    /// backed-off interval and re-probes, so a pair that becomes profitable
    /// later (longer context, different prompt) is picked back up. Overhead when
    /// speculation is a loss is bounded by one probe per park interval.
    ///
    /// Kept apart from <see cref="SpeculativeExecution"/> on purpose: this is a
    /// measurement POLICY, and it is the piece most likely to be tuned,
    /// replaced or switched off per deployment without touching the
    /// draft/verify protocol.
    /// </summary>
    public sealed class SpeculationCostGovernor
    {
        /// <summary>Speculative steps measured per round before judging speculation,
        /// on the first round and after a winning verdict.</summary>
        private const int ProbeSpecSteps = 8;
        /// <summary>
        /// Speculative steps a RE-PROBE takes after a losing verdict. A probe is paid
        /// in speculative steps, and on a pairing that loses those are the dear ones:
        /// Gemma 4 E4B-IQ4_XS with its draft head spends about four plain steps per
        /// speculative one, so an eight-step re-probe every park interval kept prose
        /// 30-50% slower than plain decoding while nominally parked. Three steps still
        /// see a repetitive stretch (an accepted window shows in one), and a win
        /// verdict restores the full probe the next time speculation is doubted.
        /// </summary>
        private const int ReprobeSpecSteps = 3;
        private int ProbeStepsThisRound => _consecutiveLosses > 0 ? ReprobeSpecSteps : _probeSpecSteps;

        /// <summary>Plain steps measured per round, for the baseline to compare against.</summary>
        private const int CalibrationPlainSteps = 3;

        /// <summary>
        /// Plain steps measured by a round that re-checks a WIDE win (<see cref="WideWinFactor"/>): one. Every plain step a
        /// winning round takes gives up the tokens a speculative step would have made in its time - about three where
        /// drafting wins threefold - and a round that re-checks a wide margin only needs to see it still there. Its verdict
        /// reads the long-run evidence as well, which holds every plain sample so far.
        /// </summary>
        private const int WideWinCalibrationPlainSteps = 1;
        private int PlainStepsThisRound => PlainKnown ? 0 : _wideWin ? WideWinCalibrationPlainSteps : CalibrationPlainSteps;

        /// <summary>
        /// What a plain decode step costs a token, in ticks, where the owner knows it without sampling: the cost table's
        /// plain step of the steps this governor judges (0: unknown, sampled). A round then takes no baseline steps.
        /// Every plain step a winning round runs gives up the tokens a speculative step would have made in its time, a
        /// plain step between speculative ones is the dearest kind there is (ggml-cuda records its graph again), and the
        /// table already holds what the step would measure.
        /// </summary>
        public double KnownPlainTicksPerToken { get; set; }

        private bool PlainKnown => Modeled && KnownPlainTicksPerToken > 0;
        private double KnownPlainMs => KnownPlainTicksPerToken * 1000.0 / Stopwatch.Frequency;

        /// <summary>
        /// A win is WIDE when speculation costs at most 1/this of plain decoding a token, on the round and on the long-run
        /// evidence alike. Such a win's hold grows by <see cref="WinHoldGrowth"/> each time it is confirmed, up to
        /// <see cref="MaxWinRecheckInterval"/>, and its re-check takes <see cref="WideWinCalibrationPlainSteps"/>; any other
        /// verdict - a narrow win, a loss, a hold that stops winning - starts the hold over at <see cref="WinRecheckInterval"/>.
        /// A hold is not blind (<see cref="WinWindow"/>): a wide win that stops winning parks within its window, whatever is left
        /// of the hold.
        /// </summary>
        private const double WideWinFactor = 1.5;
        private const int WinHoldGrowth = 4;
        private const int MaxWinRecheckInterval = 4096;
        private int _winHold = WinRecheckInterval;
        private bool _wideWin;

        /// <summary>
        /// A probe ends early, as a loss, when its first this-many measured
        /// speculative steps have all accepted nothing: every one of them cost a verify (2-4x a
        /// plain step) for a single token, and on free prose an n-gram drafter
        /// accepts nothing for whole turns (30 drafted, 0 accepted over 10 verifies
        /// on Qwen 3.5-9B). Half the probe, same verdict.
        /// </summary>
        private const int ZeroAcceptProbeSteps = 4;

        /// <summary>Longest a losing verdict may park drafting for. With a shared
        /// governor the park carries across a chat's turns, so a pairing that keeps
        /// losing settles at one three-step re-probe per 256 tokens (~3% on a trunk
        /// whose speculative step costs four plain ones) instead of one per 64.</summary>
        private const int ParkedProbeInterval = 256;

        /// <summary>
        /// Park length after the FIRST losing verdict. A verdict formed right after
        /// a prefill is the least trustworthy one the governor ever makes, so the
        /// penalty for getting it wrong is capped low and only backs off toward
        /// <see cref="ParkedProbeInterval"/> if speculation keeps losing.
        /// </summary>
        // 32 rather than 16: on a losing turn every re-probe is three dear
        // speculative steps, and 16/32/64/128 fitted four of them into a 160-token
        // prose turn (55 tok/s against 65 plain on E4B-IQ4_XS); 32/64/128 fits two.
        private const int FirstParkInterval = 32;

        /// <summary>
        /// Steps a winning verdict holds for before the next measuring round. Short,
        /// because a round taken while speculation WINS costs almost nothing - its
        /// speculative samples are productive steps and only the three plain
        /// baseline steps are overhead - while a wrong win (a probe that happened to
        /// land on a repetitive stretch, the thinking preamble say, ahead of free
        /// prose) used to hold for 512 steps: E4B-IQ4_XS with its draft head ran a
        /// prose turn at 24 tok/s against 65 plain under one.
        /// </summary>
        private const int WinRecheckInterval = 64;

        /// <summary>
        /// Speculative samples watched WHILE a winning verdict holds. A hold used to
        /// be blind: a probe that landed on the predictable thinking preamble
        /// ("The user is asking me to write three short paragraphs...") won
        /// honestly, and the hold then rode through 64 steps of free prose at 17%
        /// acceptance - E4B-IQ4_XS prose at 30 tok/s against 65 plain, twice in
        /// three runs. The hold now keeps timing its speculative steps against the
        /// plain baseline the round measured, and parks the moment the last
        /// <see cref="WinWindow"/> of them average a loss; a wrong win costs about
        /// eight steps instead of sixty-four.
        /// </summary>
        private const int WinWindow = 8;
        private readonly long[] _winTicks = new long[WinWindow];
        private readonly int[] _winTokens = new int[WinWindow];
        private int _winCount, _winHead;

        /// <summary>
        /// Speculation must not be more than this much slower to stay on. This is a
        /// tolerance on a NOISY estimator, not a precision knob: the sample is 8
        /// steps taken at the least predictable point of a response, so a few
        /// percent either way carries no information. It was 1.02, which let
        /// ordinary sampling noise park a drafter that was measurably 2.7x faster
        /// on the very next probe.
        /// </summary>
        private const double SpecWinMargin = 1.15;

        private readonly int _anchorTokens = 1;
        private readonly double _winMargin = SpecWinMargin;
        private readonly int _probeSpecSteps = ProbeSpecSteps;
        private readonly int _firstParkInterval = FirstParkInterval;

        public SpeculationCostGovernor() { }

        internal SpeculationCostGovernor(int batchWidth, double winMargin)
        {
            _anchorTokens = batchWidth;
            _winMargin = winMargin;
            // Three Qwen4 lanes have only a one-draft window each. On Metal,
            // a probe step costs over twice its anchor-only step and emits less than twice its tokens.
            if (batchWidth >= 3)
            {
                _probeSpecSteps = 4;
                _firstParkInterval = 64;
            }
        }

        // Ratio of SUMS, not a mean of per-step rates. A speculative step emits
        // between 1 and MaxDraftTokens+1 tokens; normalising each step to ms/token
        // BEFORE averaging weights a fully-rejected step (1 token, full step cost)
        // exactly as heavily as a fully-accepted one (16 tokens, barely more cost),
        // which over-states speculation's cost and only speculation's - plain steps
        // always emit one token, so their mean of rates already equals their
        // aggregate. On a realistic 8-step probe (4 steps x 16 tokens, 4 steps x 1)
        // the old estimator read 29.4 ms/token where the true figure was 6.8.
        private long _plainTicks, _specTicks;
        private long _plainTokens, _specTokens;
        private int _plainSamples, _specSamples;

        // The single most expensive speculative sample of the round (by ms/token),
        // kept as its raw (ticks, tokens) so the verdict can drop the WHOLE step.
        // The verify graph is rebuilt whenever the batch shape or the padded KV
        // window changes, and both happen DURING a probe (k varies per step, and 8
        // speculative steps can advance the position across a window boundary), so
        // one sample in a round routinely carries a graph build that never recurs.
        private long _specWorstTicks;
        private int _specWorstTokens;

        // Whether the first sample of each side has already been discarded this
        // round. The first speculative step after a prefill pays four one-off graph
        // builds (trunk verify shape, drafter inject at n_rows=1, the draft block,
        // and possibly a KV-capacity grow that drops every persistent graph); the
        // first plain step after a run of verify batches finds the 1-row trunk
        // graph cold for the same reason.
        private bool _specFirstSkipped, _plainFirstSkipped;

        private int _parkedRemaining;
        private int _recheckRemaining;
        private int _consecutiveLosses;
        private bool _specWins = true;

        /// <summary>
        /// Long-run evidence: every measured step's (ticks, tokens) on each side, token-weighted and decayed by this
        /// much per further step of the same side (a half-life of ~23 steps). Verdicts compare these, not the round
        /// alone: a speculative step emits between one token and a whole window, so eight steps - three on a re-probe -
        /// are a noisy sample, and on Qwen3.8 Flash Next (M5 Pro, DFlash2) single unlucky windows parked speculation
        /// for up to 371 steps of a request whose speculative steps cost 13-27 ms a token against 30-35 plain. Greedy
        /// long generation 40-43 -> 46-47 tok/s without that, sampled (temperature 1.0) decode after a 4K prompt
        /// 34.5 -> 45. A loss that holds still flips the evidence within a dozen steps: a drafter at a quarter of the
        /// acceptance and four times a plain step's cost parks after ~7, one barely over the margin after ~11.
        /// </summary>
        private const double EvidenceDecay = 0.97;
        private double _evSpecTicks, _evSpecTokens, _evPlainTicks, _evPlainTokens, _evSpecSteps;

        private void AddSpecEvidence(long ticks, int tokens)
        {
            _evSpecTicks = _evSpecTicks * EvidenceDecay + ticks;
            _evSpecTokens = _evSpecTokens * EvidenceDecay + tokens;
            _evSpecSteps = _evSpecSteps * EvidenceDecay + 1;
        }

        /// <summary>
        /// How much slower than plain decoding the long-run evidence may read before speculation is parked on it. The
        /// probe's margin (<see cref="SpecWinMargin"/>) is a tolerance for eight noisy steps; the evidence holds more, and
        /// an estimate's error shrinks with the square root of its samples, so its tolerance does too: 15% at eight steps,
        /// 7% at the thirty-three the decay keeps. A drafter that stays a tenth slower than plain decoding was inside the
        /// probe's margin for good.
        /// </summary>
        private double EvidenceMargin
            => !Modeled ? _winMargin
                : 1 + (_winMargin - 1) * Math.Sqrt(_probeSpecSteps / Math.Max(_probeSpecSteps, _evSpecSteps));

        /// <summary>
        /// Whether the steps recorded here are priced by the cost table (<see cref="Yield"/> has one: the unified step
        /// under the measured-cost policy) rather than timed. Only then do the narrower evidence tolerance and the steady
        /// plain price apply: on table time a verdict is the same at every launch, where on the clock a narrower margin
        /// would only flip more verdicts with the noise. Without a table the governor judges exactly as it did.
        /// </summary>
        private bool Modeled => Yield.Costs != null;

        private void AddPlainEvidence(long ticks, int tokens)
        {
            _evPlainTicks = _evPlainTicks * EvidenceDecay + ticks;
            _evPlainTokens = _evPlainTokens * EvidenceDecay + tokens;
        }

        private double EvidenceSpecMs => _evSpecTokens > 0 ? _evSpecTicks * 1000.0 / Stopwatch.Frequency / _evSpecTokens : 0;
        private double EvidencePlainMs
            => PlainKnown ? KnownPlainMs : _evPlainTokens > 0 ? Steady(_evPlainTicks * 1000.0 / Stopwatch.Frequency / _evPlainTokens) : 0;

        /// <summary>
        /// Measure speculation against plain decoding at runtime and skip drafting
        /// while it is measurably slower. On by default; set false to force the
        /// drafter on for A/B measurement (TS_SPEC_ADAPTIVE=0 does the same from
        /// the environment, which is how the plain-baseline cost itself is
        /// measured - a round's baseline steps are plain decodes, and they are not
        /// free).
        /// </summary>
        public bool Enabled { get; set; } = DefaultEnabled;

        /// <summary>
        /// The measured-cost policy that sizes the speculation this governor allows: how many tokens to draft and how many
        /// rows to verify, from the step costs and the acceptance it records (<see cref="SpeculationYieldPolicy"/>). It
        /// lives here because it is shared exactly as the governor is (one per executor and drafter profile) and is read
        /// only while the governor is <see cref="Enabled"/>: a profile that must not follow the clock (TS_SPEC_ADAPTIVE=0,
        /// a timing-free greedy schedule) keeps the speculator's own window and gate.
        /// </summary>
        public SpeculationYieldPolicy Yield { get; } = new();
        public string SelectionSource { get; internal set; } = "legacy-default";

        internal static readonly string? AdaptiveEnvironmentSnapshot = Environment.GetEnvironmentVariable("TS_SPEC_ADAPTIVE");
        private static readonly bool DefaultEnabled = AdaptiveEnvironmentSnapshot != "0";

        /// <summary>True while a losing verdict is actively suppressing drafting
        /// (as opposed to a round merely taking its plain baseline). Only these
        /// steps are reported as "parked".</summary>
        public bool IsParked => _parkedRemaining > 0;

        /// <summary>
        /// A new request is starting on this (shared) governor. The park carried
        /// over from the previous turn was earned on THAT turn's text; the next
        /// turn's may be nothing like it - a quote after prose reached 99%
        /// acceptance and still ran 122 of its 135 steps plain because a 128-step
        /// park was still counting down. Cap what is left at the first park
        /// interval so the new turn re-probes (three speculative steps) within its
        /// first park interval; the losses already counted keep the backoff, so a
        /// pairing that keeps losing still parks longer each time.
        /// </summary>
        public void NewSequence()
        {
            if (_parkedRemaining > _firstParkInterval)
                _parkedRemaining = _firstParkInterval;
            // The backoff was earned on the previous turn's text too. Kept at one
            // loss - so the re-probe stays the short one - it restarts at the first
            // interval: with it left at five, one noisy three-step re-probe on a quote
            // turn parked the remaining 200 steps of a turn that would have run 85
            // tok/s against 65.
            if (_consecutiveLosses > 1)
                _consecutiveLosses = 1;
            // Samples of the previous request's text say nothing about this one.
            ResetRound();
            _plainRecentCount = _plainRecentHead = 0;
            Yield.NewRequest();
        }

        /// <summary>
        /// Plain steps the request took OUTSIDE its speculative execution - a
        /// concurrent interlude serves it on the batched or serial fused path - still
        /// elapse a park or a hold, so a resumed context does not start a fresh round.
        /// </summary>
        public void NoteExternalPlainSteps(int steps, long elapsedTicks = 0)
        {
            if (!Enabled || steps <= 0)
                return;
            int parked = Math.Min(steps, _parkedRemaining);
            _parkedRemaining -= parked;
            ParkedSteps += parked;
            // Timed, they are what plain decoding costs: the baseline's best samples (a parked request's own decode steps).
            if (elapsedTicks > 0)
                for (int i = 0; i < steps; i++)
                    RecordPlainSample(elapsedTicks / steps, _anchorTokens);
            _recheckRemaining = Math.Max(0, _recheckRemaining - (steps - parked));
        }

        /// <summary>Verdicts so far: rounds (and held wins) that ended in a win / a loss,
        /// and steps spent parked - the per-turn stats line reports them.</summary>
        public int Wins { get; private set; }
        public int Losses { get; private set; }
        public int ParkedSteps { get; private set; }

        /// <summary>Measured ms per emitted token for the current round, plain
        /// side. 0 until the round has a sample.</summary>
        public double PlainMsPerToken => PlainKnown ? KnownPlainMs : _plainMsPerToken;
        private double _plainMsPerToken;

        /// <summary>Measured ms per emitted token for the current round,
        /// speculative side. 0 until the round has a sample.</summary>
        public double SpecMsPerToken { get; private set; }

        /// <summary>Whether this step may draft.</summary>
        public bool AllowsSpeculation()
        {
            if (!Enabled)
                return true;
            if (_parkedRemaining > 0)
                return false;
            if (_recheckRemaining > 0)
                return _specWins;
            if (_specSamples < ProbeStepsThisRound)
                return true;                        // measuring speculation
            if (_plainSamples < PlainStepsThisRound)
                return false;                       // measuring the plain baseline
            return _specWins;
        }

        /// <summary>Whether a round has measured speculation and waits for plain steps to hold against it. Nobody drafts until it has them, so a step
        /// that could be timed by itself has to be.</summary>
        internal bool AwaitsPlainSteps
            => Enabled && _parkedRemaining == 0 && _recheckRemaining == 0 && _specSamples >= ProbeStepsThisRound && _plainSamples < PlainStepsThisRound;

        /// <summary>Record one completed decode step.</summary>
        public void Record(bool speculated, int tokensEmitted, long elapsedTicks)
        {
            if (!Enabled || tokensEmitted <= 0)
                return;

            if (_parkedRemaining > 0)
            {
                _parkedRemaining--;
                ParkedSteps++;
                // A parked step IS the plain baseline: it runs the same decode the
                // non-speculative engine would have run for this token. Sampling it
                // costs nothing and is the only measurement of plain cost taken
                // outside a graph-family transition, so the next round starts with a
                // baseline drawn from 32-256 clean tokens instead of three dear
                // calibration steps. The first one after speculation is skipped:
                // that is the step that pays the transition.
                if (!speculated)
                    RecordPlainSample(elapsedTicks, tokensEmitted);
                return;
            }
            if (_recheckRemaining > 0)
            {
                _recheckRemaining--;
                if (speculated && PlainMsPerToken > 0)
                {
                    _winTicks[_winHead] = elapsedTicks;
                    _winTokens[_winHead] = tokensEmitted;
                    _winHead = (_winHead + 1) % WinWindow;
                    if (_winCount < WinWindow)
                        _winCount++;
                    AddSpecEvidence(elapsedTicks, tokensEmitted);
                    if (_winCount == WinWindow)
                    {
                        // Judged on the long-run evidence the window has just been added to, not on the window alone.
                        SpecMsPerToken = EvidenceSpecMs;
                        if (SpecMsPerToken > EvidencePlainMs * EvidenceMargin)
                        {
                            // The win stopped being one: park with the usual backoff.
                            _specWins = false;
                            _winHold = WinRecheckInterval;
                            _wideWin = false;
                            Losses++;
                            _consecutiveLosses++;
                            _parkedRemaining = Math.Min(ParkedProbeInterval, _firstParkInterval << Math.Min(_consecutiveLosses - 1, 5));
                            _recheckRemaining = 0;
                            ResetRound();
                        }
                    }
                }
                return;
            }

            if (speculated)
            {
                if (!_specFirstSkipped) { _specFirstSkipped = true; return; }
                _specTicks += elapsedTicks;
                _specTokens += tokensEmitted;
                _specSamples++;
                AddSpecEvidence(elapsedTicks, tokensEmitted);
                if (_specWorstTokens == 0 ||
                    MsPerToken(elapsedTicks, tokensEmitted) > MsPerToken(_specWorstTicks, _specWorstTokens))
                {
                    _specWorstTicks = elapsedTicks;
                    _specWorstTokens = tokensEmitted;
                }
                SpecMsPerToken = MsPerToken(_specTicks, _specTokens);
                // Nothing accepted in the first ZeroAcceptProbeSteps measured steps: a
                // loss, and the rest of the probe would only confirm it.
                if (_specSamples == ZeroAcceptProbeSteps && _specTokens == (long)_specSamples * _anchorTokens
                    && _specSamples < ProbeStepsThisRound)
                {
                    _specWins = false;
                    _winHold = WinRecheckInterval;
                    _wideWin = false;
                    Losses++;
                    _consecutiveLosses++;
                    _parkedRemaining = Math.Min(ParkedProbeInterval, _firstParkInterval << Math.Min(_consecutiveLosses - 1, 5));
                    _recheckRemaining = 0;
                    ResetRound();
                    return;
                }
            }
            else
            {
                RecordPlainSample(elapsedTicks, tokensEmitted);
            }

            if (_specSamples < ProbeStepsThisRound || _plainSamples < PlainStepsThisRound)
                return;

            // Trim the worst speculative sample (a graph rebuild that will not
            // recur) before comparing. Only when it leaves something to compare.
            double specMs = MsPerToken(_specTicks, _specTokens);
            if (_specSamples > 1)
            {
                long keptTicks = _specTicks - _specWorstTicks;
                long keptTokens = _specTokens - _specWorstTokens;
                if (keptTicks > 0 && keptTokens > 0)
                    specMs = Math.Min(specMs, MsPerToken(keptTicks, keptTokens));
            }

            // A win on either the round (worst sample trimmed) or the long-run evidence: a short re-probe that lands on
            // an unlucky stretch does not overrule the steps before it, and a real loss shows in both.
            double plainMs = PlainKnown ? KnownPlainMs : Steady(MsPerToken(_plainTicks, _plainTokens));
            _specWins = specMs <= plainMs * _winMargin
                || (EvidenceSpecMs > 0 && EvidencePlainMs > 0 && EvidenceSpecMs <= EvidencePlainMs * EvidenceMargin);
            if (_specWins) Wins++; else Losses++;
            _consecutiveLosses = _specWins ? 0 : _consecutiveLosses + 1;
            _parkedRemaining = _specWins
                ? 0
                : Math.Min(ParkedProbeInterval, _firstParkInterval << Math.Min(_consecutiveLosses - 1, 5));
            // A wide win (on the round and the evidence) holds longer each time it is confirmed; anything else starts over.
            _wideWin = _specWins && specMs * WideWinFactor <= plainMs
                && EvidenceSpecMs > 0 && EvidenceSpecMs * WideWinFactor <= EvidencePlainMs;
            _winHold = _wideWin ? Math.Min(MaxWinRecheckInterval, _winHold * WinHoldGrowth) : WinRecheckInterval;
            _recheckRemaining = _specWins ? _winHold : 0;
            ResetRound();
        }

        /// <summary>
        /// One plain-side sample. The first of a round is dropped: a plain step that
        /// follows a speculative one pays whatever the backend charges to change
        /// graph family, and charging a transition to the steady-state cost of plain
        /// decoding is what let a 5x regression read as a win.
        /// </summary>
        private void RecordPlainSample(long elapsedTicks, int tokensEmitted)
        {
            elapsedTicks = SteadyPlainTicks(elapsedTicks, tokensEmitted);
            if (!_plainFirstSkipped) { _plainFirstSkipped = true; return; }
            _plainTicks += elapsedTicks;
            _plainTokens += tokensEmitted;
            _plainSamples++;
            AddPlainEvidence(elapsedTicks, tokensEmitted);
            _plainMsPerToken = Steady(MsPerToken(_plainTicks, _plainTokens));
        }

        /// <summary>
        /// Plain decoding is priced at what it costs when it runs steadily, which is what parking buys: the cheapest of the
        /// last <see cref="PlainFloorWindow"/> plain steps (a token), with <see cref="PlainFloorSlack"/> of slack. A plain
        /// step taken between speculative ones is dearer than that wherever changing the step's shape costs something
        /// (ggml-cuda records a graph again from its second run in a row): Gemma 4 E4B and 26B-A4B on an RTX PRO 4000
        /// measured such steps at 19.5 and 8.4 ms a token where plain decoding takes 10.2 and 6.2, and against that price
        /// drafting that lost a third of the speed read as a win. A calibration run's last steps and every parked run are
        /// steady, so the price is found by the first verdict; a new request starts it over (its context is another length).
        /// </summary>
        private const int PlainFloorWindow = 16;
        private const double PlainFloorSlack = 1.05;
        private readonly double[] _plainRecent = new double[PlainFloorWindow];
        private int _plainRecentCount, _plainRecentHead;

        private long SteadyPlainTicks(long elapsedTicks, int tokensEmitted)
        {
            if (!Modeled)
                return elapsedTicks;
            _plainRecent[_plainRecentHead] = (double)elapsedTicks / tokensEmitted;
            _plainRecentHead = (_plainRecentHead + 1) % PlainFloorWindow;
            if (_plainRecentCount < PlainFloorWindow) _plainRecentCount++;
            return (long)Math.Min(elapsedTicks, Math.Ceiling(SteadyPlainTicksPerToken * PlainFloorSlack * tokensEmitted));
        }

        private double SteadyPlainTicksPerToken
        {
            get
            {
                double floor = double.MaxValue;
                for (int i = 0; i < _plainRecentCount; i++) floor = Math.Min(floor, _plainRecent[i]);
                return floor;
            }
        }

        /// <summary>A plain cost a token as verdicts read it: no more than steady plain decoding's (samples taken before
        /// the steady price was seen are in the sums it was averaged from).</summary>
        private double Steady(double plainMs)
            => !Modeled || _plainRecentCount == 0 ? plainMs
                : Math.Min(plainMs, SteadyPlainTicksPerToken * PlainFloorSlack * 1000.0 / Stopwatch.Frequency);

        /// <summary>
        /// Drop every verdict and start measuring from scratch. A park decided on
        /// one turn describes that turn's context length and prompt, and carrying
        /// it into the next request means a fresh generation can start with
        /// drafting disabled for no reason.
        /// </summary>
        public void Reset()
        {
            ResetRound();
            _parkedRemaining = _recheckRemaining = 0;
            _consecutiveLosses = 0;
            _specWins = true;
            _winHold = WinRecheckInterval;
            _wideWin = false;
            Wins = Losses = ParkedSteps = 0;
            _evSpecTicks = _evSpecTokens = _evPlainTicks = _evPlainTokens = _evSpecSteps = 0;
            _plainRecentCount = _plainRecentHead = 0;
            // A fresh governor has measured nothing; leaving the last run's
            // rates behind would make a per-turn log report numbers from the
            // previous turn's context length.
            _plainMsPerToken = SpecMsPerToken = 0;
        }

        private void ResetRound()
        {
            _specSamples = _plainSamples = 0;
            _specTicks = _plainTicks = 0;
            _specTokens = _plainTokens = 0;
            _specWorstTicks = 0;
            _specWorstTokens = 0;
            _specFirstSkipped = _plainFirstSkipped = false;
            _winCount = _winHead = 0;
        }

        private static double MsPerToken(long ticks, long tokens) =>
            tokens > 0 ? ticks * 1000.0 / Stopwatch.Frequency / tokens : 0.0;
    }
}
