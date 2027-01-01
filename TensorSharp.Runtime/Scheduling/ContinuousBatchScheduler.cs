// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// vLLM-style iteration-level (a.k.a. continuous) batching scheduler.
    /// Maintains a waiting queue (in submission order) and a running set. Each
    /// call to <see cref="Schedule"/> picks the work for the next forward pass,
    /// allocating KV blocks from the pool, exploiting prefix-cache hits, and
    /// preempting low-priority sequences when blocks are exhausted. Prompts go
    /// one before another, the one that needs least first (<see cref="OrderPrompts"/>),
    /// and take turns with the running answers (<see cref="DealPromptTokens"/>).
    ///
    /// Not thread-safe; <see cref="InferenceEngine"/> calls it from the engine
    /// worker thread under its own lock.
    /// </summary>
    public sealed class ContinuousBatchScheduler
    {
        private readonly SchedulerConfig _cfg;
        private readonly BlockPool _pool;

        // Hybrid recurrent models can only snapshot their running state at an
        // actual Forward boundary. Large fused prefill chunks still capture the
        // attention bytes for every covered block, but only the boundary block
        // is a valid prefix endpoint.
        private readonly bool _requiresPerBlockCapture;

        // The radix prefix cache and the executor's hooks into it (wired by the engine
        // when prefix caching is on): how many leading prompt tokens a new request can
        // resume from what the cache holds, and the adoption of that prefix. Null
        // when prefix caching is off; every request then prefills from scratch.
        private Func<SequenceState, int>? _prefixCacheLcp;
        private Func<SequenceState, int, bool>? _prefixCacheAdopt;
        private PrefixCacheCoordinator? _radixCache;

        private readonly LinkedList<SequenceState> _waiting = new();
        private readonly Dictionary<string, LinkedListNode<SequenceState>> _waitingIndex = new();

        // Running set: keyed by request id, ordered by sn for fairness.
        private readonly Dictionary<string, SequenceState> _running = new();
        private readonly List<SequenceState> _runningOrder = new();
        private readonly ILogger _logger;

        // The request adapter of the running set (SequenceState.Adapter). Admission keeps
        // the running set adapter-homogeneous ("adapter epochs"), so this is the adapter of
        // every running sequence, and it changes only once the running set has drained.
        private IRequestAdapter? _epochAdapter;
        private string? _adapterWaitLoggedFor;

        public ContinuousBatchScheduler(
            SchedulerConfig cfg,
            BlockPool pool,
            ILogger? logger = null,
            bool supportsCrossSequenceKvReuse = true,
            bool requiresPerBlockCapture = false)
        {
            _cfg = cfg ?? throw new ArgumentNullException(nameof(cfg));
            _pool = pool ?? throw new ArgumentNullException(nameof(pool));
            _logger = logger ?? NullLogger.Instance;
            // Per-boundary alignment only serves prefix pages that other sequences
            // restore. If cross-sequence reuse is disabled, those pages are never
            // consumed and splitting the prefill merely costs throughput.
            _requiresPerBlockCapture = requiresPerBlockCapture && supportsCrossSequenceKvReuse;
        }

        /// <summary>Whether this scheduler reuses prompt prefixes: prefix caching is on
        /// and the radix cache is attached.</summary>
        private bool PrefixCachingActive => _cfg.EnablePrefixCaching && _radixCache != null;

        // Whether prefill chunks should end exactly at a sequence's shared-prefix
        // boundary so the executor can checkpoint the model's state there. Set by
        // the engine when the model can take such checkpoints; otherwise the
        // boundary is ignored and chunks are sized for throughput alone.
        private bool _alignToSharedPrefix;

        /// <summary>Enable shared-prefix alignment (see <see cref="AlignSharedPrefixBoundary"/>).</summary>
        public void EnablePrefixCheckpoints() => _alignToSharedPrefix = true;

        // Public boundaries at most this many tokens past a request's reused prefix do not
        // end a prefill step (ISoloPrefillBudgetModel.CheckpointGapTokens); 0 cuts at every one.
        private int _checkpointGapTokens;

        /// <summary>Set the model's checkpoint gap (see <see cref="ISoloPrefillBudgetModel.CheckpointGapTokens"/>).</summary>
        public void SetCheckpointGapTokens(int tokens) => _checkpointGapTokens = Math.Max(0, tokens);

        // Whether a scheduled prefill step ends on a public boundary, the only place its
        // producer checkpoints; with a gap, a step may run past a boundary instead.
        private static bool EndsOnPublicBoundary(ScheduledSequenceWork work)
            => work.Sequence.IsPublicCheckpointBoundary(work.Sequence.NumComputedTokens + work.NumScheduledTokens);

        // The model's own step size for a lone prompt (ISoloPrefillBudgetModel), set by
        // the engine unless the configuration chose SoloPrefillChunkSize.
        private ISoloPrefillBudgetModel? _soloPrefillPolicy;

        /// <summary>Let <paramref name="policy"/> size a lone prompt's prefill steps.</summary>
        public void SetSoloPrefillPolicy(ISoloPrefillBudgetModel? policy) => _soloPrefillPolicy = policy;

        // The rows a decode step of a sequence may verify (its token and its drafts), asked at every plan; null: its token alone.
        private Func<SequenceState, int>? _verifyRows;

        /// <summary>
        /// Let <paramref name="rows"/> say how many rows a decode step of a sequence may verify: 1 for its token alone, more where
        /// drafts follow it. The scheduler takes the blocks of such a window ahead of time where some are free
        /// (<see cref="TakeVerifyBlocks"/>).
        /// </summary>
        public void SetVerifyRowsPolicy(Func<SequenceState, int>? rows) => _verifyRows = rows;

        // The model's media step policy (IModelArchitecture.MediaStepPolicy), read at every plan; null for a model that
        // was never asked (no group: a prompt is cut anywhere).
        private Func<MediaStepPolicy>? _mediaStepPolicy;

        /// <summary>
        /// Let <paramref name="policy"/> (the model's <see cref="IModelArchitecture.MediaStepPolicy"/>) bound where a
        /// prompt with media may be cut: no prefill step then ends inside a group of media rows that read one another,
        /// whatever cap, share or boundary sized the step (<see cref="KeepMediaGroupsWhole"/>). The rows such a group's
        /// first rows are computed with are then the same for a lone request (one large step) and for one prefilled in
        /// small steps beside other requests' decode steps.
        /// </summary>
        public void SetMediaStepPolicy(Func<MediaStepPolicy>? policy) => _mediaStepPolicy = policy;

        private MediaStepPolicy MediaStepPolicyInEffect => _mediaStepPolicy?.Invoke() ?? MediaStepPolicy.Any;

        // The most rows of one prompt the model computes in one round, read at every plan.
        private Func<int>? _sequenceRoundRows;

        /// <summary>Let the model say how many rows of one prompt a round of it takes (<see cref="IUnifiedBatchModel.SequenceRoundRows"/>)
        /// where prompts are to share the rounds of a step (<see cref="InOrder"/>).</summary>
        internal void SetSequenceRoundRows(Func<int>? rows) => _sequenceRoundRows = rows;

        private int SequenceRoundRows => Math.Max(1, _sequenceRoundRows?.Invoke() ?? int.MaxValue);

        // The most prompt rows the model takes in one step, all its requests' together; read where a step's prompts are dealt.
        private Func<int>? _sharedPromptStepRows;

        /// <summary>Let the model bound the prompt tokens of a step several requests are in flight for
        /// (<see cref="IUnifiedBatchModel.SharedPromptStepRows"/>). A lone request's prompt has a step of its own
        /// (<see cref="SetSoloPrefillPolicy"/>).</summary>
        internal void SetSharedPromptStepRows(Func<int>? rows) => _sharedPromptStepRows = rows;

        // That bound in the step being planned (0: not read yet).
        private int _mostPromptTokens;

        /// <summary>The most prompt tokens the step being planned carries: the step's budget, or the model's bound where that is less.
        /// A chosen <see cref="SchedulerConfig.MaxPrefillChunkSize"/> applies whatever the model's bound.</summary>
        private int MostPromptTokens
        {
            get
            {
                if (_mostPromptTokens > 0) return _mostPromptTokens;
                int most = Math.Max(1, _sharedPromptStepRows?.Invoke() ?? int.MaxValue);
                if (_cfg.MaxPrefillChunkSizeChosen) most = Math.Max(most, _cfg.MaxPrefillChunkSize);
                return _mostPromptTokens = Math.Min(most, _cfg.MaxNumBatchedTokens);
            }
        }

        // Whether every sequence of a step runs in it, read at every plan.
        private Func<bool>? _stepsAreShared;

        /// <summary>Let the engine say whether every sequence a step carries runs in it, in a state of its own
        /// (<see cref="AdmissionRoute.Slots"/>). Elsewhere a step may run one of them alone, and which one hangs on what the step
        /// carries (<see cref="InEqualParts"/>).</summary>
        internal void SetStepsAreShared(Func<bool>? shared) => _stepsAreShared = shared;

        internal int CanonicalPrefillChunk { get; private set; }

        internal void SetCanonicalPrefillChunk(int tokens)
        {
            int besideDecodes = Math.Max(1, _cfg.MaxNumBatchedTokens - _cfg.MaxNumRunningSequences);
            int mixedCap = _cfg.MixedStepPrefillBudget > 0 ? _cfg.MixedStepPrefillBudget : besideDecodes;
            CanonicalPrefillChunk = Math.Min(tokens, Math.Min(besideDecodes, mixedCap));
        }

        /// <summary>
        /// Cut a prefill chunk at the sequence's public checkpoint boundaries when the chunk
        /// would otherwise run past it, so the state the executor checkpoints is the
        /// state after exactly those tokens. Reused boundaries are already behind
        /// the sequence's computed position and need no additional forward pass.
        /// </summary>
        // A budget cut that leaves at most this many tokens (and an eighth of the step) before the
        // point the prompt stops at anyway - a checkpoint boundary, the prompt end, the chunk cap -
        // runs them in this step: the step of their own they would take costs a whole forward pass.
        private const int TinyPrefillRemainder = 64;

        private int RunTinyRemainder(SequenceState seq, int want, int desired, int tokenBudget)
        {
            if (want <= 0 || want >= desired)
                return want;
            int start = seq.NumComputedTokens, cut = start + want, stop = start + desired;
            bool cutIsBoundary = false;
            void Boundary(int b)
            {
                if (b == cut)
                    cutIsBoundary = true;
                else if (b > cut && b < stop)
                    stop = b;
            }
            if (_alignToSharedPrefix && _radixCache != null)
            {
                if (seq.CacheBreakpoints != null)
                    foreach (int breakpoint in seq.CacheBreakpoints)
                        Boundary(breakpoint);
                foreach (int boundary in seq.PublicCheckpointBoundaries)
                    if (seq.IsPublicCheckpointBoundary(boundary))
                        Boundary(boundary);
            }
            if (_radixCache != null)
                foreach (int boundary in _radixCache.PrivateCheckpointBoundaries(seq))
                    Boundary(boundary);
            int extended = stop - start;
            return !cutIsBoundary && extended - want <= Math.Min(TinyPrefillRemainder, want / 8) && extended <= tokenBudget
                ? extended : want;
        }

        private int AlignSharedPrefixBoundary(SequenceState seq, int want)
        {
            if (!_alignToSharedPrefix || want <= 0)
                return want;
            int start = seq.NumComputedTokens;
            if (_radixCache != null && seq.CacheBreakpoints != null)
            {
                foreach (int breakpoint in seq.CacheBreakpoints)
                    if (breakpoint > start && breakpoint <= seq.PromptTokens.Count && breakpoint < start + want
                        && (breakpoint != seq.KeptPrefixTokens || seq.KeepsPrefix))
                        want = breakpoint - start;
            }
            if (_radixCache != null && _radixCache.PublicCheckpointsSupported)
            {
                // A boundary just past the prefix this request reused gets no step of its own when
                // the model says so: the reused prefix already serves later requests to within the gap.
                int reused = seq.PrefixCacheReusedTokens;
                foreach (int boundary in seq.PublicCheckpointBoundaries)
                    if (boundary > start && boundary < start + want && seq.IsPublicCheckpointBoundary(boundary)
                        && !(reused > 0 && boundary - reused <= _checkpointGapTokens))
                        want = boundary - start;
            }
            if (_radixCache != null)
            {
                foreach (int boundary in _radixCache.PrivateCheckpointBoundaries(seq))
                    if (boundary > start && boundary < start + want)
                        want = boundary - start;
            }
            return want;
        }

        internal void AttachRadixCacheContinuation(
            PrefixCacheCoordinator coordinator,
            Func<SequenceState, int> computeLcp,
            Func<SequenceState, int, bool> adopt)
        {
            _radixCache = coordinator;
            _prefixCacheLcp = computeLcp;
            _prefixCacheAdopt = adopt;
        }

        // Why the executor's last prefix-cache lookup found nothing, for the
        // admission log line.
        private Func<string?>? _prefixCacheDeclineReason;

        /// <summary>So many tokens computed again although a cached prompt has them are worth a word in the log.</summary>
        private const int LostPrefixTokens = 32;

        /// <summary>Wire the executor's reuse diagnostics so admission can explain a
        /// turn that reused nothing. Optional: without it the admission line still
        /// reports what was reused.</summary>
        public void AttachReuseDiagnostics(Func<string?> declineReason)
        {
            _prefixCacheDeclineReason = declineReason;
        }

        public int WaitingCount => _waiting.Count;
        public int RunningCount => _running.Count;
        public BlockPool Pool => _pool;
        public SchedulerConfig Config => _cfg;

        /// <summary>Whether this scheduler reuses prompt prefixes (prefix caching is on
        /// and the radix cache is attached). The executor uses it to avoid capturing
        /// state nothing will read.</summary>
        public bool PrefixCachingEnabled => PrefixCachingActive;

        /// <summary>The operator's prefix-cache switch alone (TS_SCHED_PREFIX_CACHE).</summary>
        public bool PrefixCacheConfigured => _cfg.EnablePrefixCaching;

        /// <summary>Snapshot all requests currently owned by the scheduler.
        /// Used by the engine's failure path when scheduling itself throws and
        /// no per-step <see cref="SchedulerOutput"/> is available.</summary>
        public List<SequenceState> GetInFlightSequencesSnapshot()
        {
            var result = new List<SequenceState>(_runningOrder.Count + _waiting.Count);
            var seen = new HashSet<string>(StringComparer.Ordinal);

            foreach (var seq in _runningOrder)
            {
                if (seq == null || seq.Status.IsFinished()) continue;
                if (seen.Add(seq.RequestId)) result.Add(seq);
            }

            foreach (var seq in _waiting)
            {
                if (seq == null || seq.Status.IsFinished()) continue;
                if (seen.Add(seq.RequestId)) result.Add(seq);
            }

            return result;
        }

        /// <summary>The <c>tensorsharp.model.architecture</c> value the scheduler's own metrics carry
        /// (set by the engine that owns it).</summary>
        internal string? TelemetryArchitecture { get; set; }

        /// <summary>One <c>tensorsharp.prefix_cache.lookups</c> count for an admission's lookup: how
        /// much it reused and from where, or, for a miss, which source declined first. The source
        /// and reason are the coordinator's own words (LastSource, DescribeDecline), mapped here to
        /// a few fixed values so the metric stays low-cardinality.</summary>
        private void RecordPrefixLookup(int reused, int promptTokens, string? source, string? why)
        {
            var counter = Telemetry.TensorSharpMetrics.PrefixCacheLookups;
            if (!counter.Enabled)
                return;
            string outcome = reused <= 0 ? "miss" : reused >= promptTokens - 1 ? "full" : "partial";
            counter.Add(1,
                new KeyValuePair<string, object?>(Telemetry.TelemetryAttributes.ModelArchitecture, TelemetryArchitecture ?? "unknown"),
                new KeyValuePair<string, object?>(Telemetry.TelemetryAttributes.PrefixCacheOutcome, outcome),
                new KeyValuePair<string, object?>(Telemetry.TelemetryAttributes.PrefixCacheSource,
                    reused > 0 ? PrefixSourceCode(source) : PrefixDeclineCode(why)));
        }

        internal static string PrefixSourceCode(string? source) => source switch
        {
            "radix end state" => "end_state",
            "radix primary cache" => "primary",
            "radix pages" => "pages",
            "radix batched end state" => "batched_end_state",
            null => "unknown",
            _ => "other",
        };

        internal static string PrefixDeclineCode(string? why)
        {
            // The executor's words when nothing cached matched (BatchExecutor), as for no reason.
            if (string.IsNullOrEmpty(why) || why.StartsWith("no resumable radix prefix", StringComparison.Ordinal)) return "none";
            if (why.StartsWith("the prompt leaves every cached prefix", StringComparison.Ordinal)) return "shared_prefix";
            if (why.StartsWith("rewinding the cached conversation", StringComparison.Ordinal)) return "rewind";
            if (why.StartsWith("the live cache is not continued", StringComparison.Ordinal)) return "breakpoints";
            if (why.StartsWith("the live cache", StringComparison.Ordinal)) return "live_cache";
            if (why.StartsWith("the retained state", StringComparison.Ordinal)) return "retained_state";
            if (why.StartsWith("the cached pages", StringComparison.Ordinal)) return "pages";
            return "other";
        }

        /// <summary>Snapshot the currently-running sequences in fairness order.
        /// Used by the engine only after an empty schedule proves that none of
        /// them can make forward progress.</summary>
        public List<SequenceState> GetRunningSequencesSnapshot()
        {
            var result = new List<SequenceState>(_runningOrder.Count);
            foreach (var seq in _runningOrder)
            {
                if (seq == null || seq.Status.IsFinished()) continue;
                result.Add(seq);
            }
            return result;
        }

        /// <summary>Submit a sequence. It enters the waiting queue; the next
        /// <see cref="Schedule"/> call will try to admit it.</summary>
        public void Submit(SequenceState seq)
        {
            if (seq == null) throw new ArgumentNullException(nameof(seq));
            if (_waitingIndex.ContainsKey(seq.RequestId) || _running.ContainsKey(seq.RequestId))
                throw new InvalidOperationException($"Sequence {seq.RequestId} is already submitted.");

            // A single request can eventually reclaim blocks from other requests
            // through preemption, but it can never exceed the pool's physical
            // capacity. Reject an impossible reservation before spending time on
            // a partial prefill that is guaranteed to stall at the boundary.
            long capacityTokens = (long)_pool.NumBlocks * _cfg.BlockSize;
            // A request without an output limit asked for the room the window leaves, not for a number: a pool smaller than
            // the window (TS_SCHED_NUM_BLOCKS) bounds it rather than refusing it.
            seq.ClampOpenEndedGeneration(capacityTokens);
            long requestedTokens = (long)seq.PromptTokens.Count + seq.MaxNewTokens;
            if (requestedTokens > capacityTokens)
            {
                var ex = new InvalidOperationException(
                    $"KV cache capacity exceeded for request {seq.RequestId}: prompt " +
                    $"({seq.PromptTokens.Count} tokens) plus max output ({seq.MaxNewTokens} " +
                    $"tokens) requires {requestedTokens} token slots, but the configured " +
                    $"KV block pool holds {capacityTokens}. Shorten the request or enlarge " +
                    $"TS_SCHED_NUM_BLOCKS.");
                seq.Status = SequenceStatus.FinishedError;
                seq.FinishReason = "error";
                seq.Error = ex;
                throw ex;
            }

            // Ahead of those it outranks: one of them that there is no room for holds up all behind it.
            LinkedListNode<SequenceState>? before = _waiting.Last;
            while (before != null && before.Value.Priority < seq.Priority) before = before.Previous;
            _waitingIndex[seq.RequestId] = before == null ? _waiting.AddFirst(seq) : _waiting.AddAfter(before, seq);
            seq.Status = SequenceStatus.Waiting;
        }

        /// <summary>Abort a sequence by id. If running, frees its blocks. If
        /// waiting, just removes it. Idempotent.</summary>
        public bool Abort(string requestId)
        {
            if (_waitingIndex.TryGetValue(requestId, out var node))
            {
                return FinishSequence(node.Value, SequenceStatus.FinishedAborted, "aborted", cacheBlocks: false);
            }
            if (_running.TryGetValue(requestId, out var seq))
            {
                return FinishSequence(seq, SequenceStatus.FinishedAborted, "aborted", cacheBlocks: true);
            }
            return false;
        }

        /// <summary>
        /// Decide the work for the next forward pass.
        /// </summary>
        public SchedulerOutput Schedule()
        {
            AdvanceEvenShare();
            _mostPromptTokens = 0;
            var output = new SchedulerOutput();
            int tokenBudget = _cfg.MaxNumBatchedTokens;

            // When there's at most one sequence in the whole system there is no
            // concurrent decode to interleave with, so the small prefill chunk
            // (which exists only for fairness) just forces a long prompt onto the
            // slow per-op, GPU-syncs-every-op path for every chunk that crosses
            // the sliding-window boundary. Feed a lone prompt in one big chunk
            // (bounded by the batched-token budget) like the CLI does, keeping it
            // on the fused single-graph prefill path. A model with its
            // own solo step (SoloPrefillStep) may go past the batched-token budget;
            // a request that arrives meanwhile waits for that one step. A waiter the
            // adapter-epoch gate (TryAdmit) holds back is no contender this step.
            bool noContention = !StepsAreShort && (_running.Count + CountEpochWaiting(limit: 2)) <= 1;
            int soloPrefillCap = Math.Min(
                _cfg.SoloPrefillChunkSize, _cfg.MaxNumBatchedTokens);

            // Snapshot the order so block-pressure preemption may safely mutate
            // _runningOrder below. Split the snapshot by phase: like llama.cpp,
            // vLLM and SGLang, every runnable decoder gets its one-token slot
            // before any long prompt is allowed to consume the remaining budget.
            var runningSnapshot = new List<SequenceState>(_runningOrder);
            // Allocate in rank order (priority, then submission): a re-admitted
            // preemption victim is appended to _runningOrder, and visiting it first
            // would let it claim blocks an older sequence then cannot preempt back
            // from (work already planned this step is never a victim).
            runningSnapshot.Sort((a, b) => VictimRank(a).CompareTo(VictimRank(b)));
            var decodeSnapshot = new List<SequenceState>(runningSnapshot.Count);
            var prefillSnapshot = new List<SequenceState>(runningSnapshot.Count);
            foreach (var seq in runningSnapshot)
            {
                if (!_running.ContainsKey(seq.RequestId)) continue;
                int promptUncomputed = Math.Max(
                    0, seq.PrefillTarget - seq.NumComputedTokens);
                if (promptUncomputed == 0)
                    decodeSnapshot.Add(seq);
                else
                    prefillSnapshot.Add(seq);
            }

            // -------------------------------------------------------------- What the step carries.
            if (decodeSnapshot.Count == 0) _anAnswerLacksRoom = false;
            // An urgent answer that goes on has the step to itself and its like. (Where one has no room, the others have to end to give it theirs.)
            _urgent = int.MinValue;
            bool othersMayWait = _stepsWithoutOthers < MostStepsWithoutOthers;
            if (!_anAnswerLacksRoom)
                foreach (var seq in decodeSnapshot)
                    if (seq.IsUrgent) _urgent = Math.Max(_urgent, seq.Priority);
            List<PromptWork> prompts = OrderPrompts(prefillSnapshot, noContention);
            int[] dealt = DealPromptTokens(prompts, decodeSnapshot, noContention, out bool answersRun);

            // Prompts alone, while the answers wait; not where none of them can go on now.
            if (answersRun || !PlanPrompts(prompts, dealt, noContention, soloPrefillCap, output, ref tokenBudget))
            {
                _answersWaited = false;
                // Decode first. A fixed running-order traversal can otherwise let
                // enough prefills exhaust MaxNumBatchedTokens before a later decoder
                // is visited. Decode work is tiny and unlocks true token-batched
                // model paths.
                int least = int.MinValue;
                bool othersWait = othersMayWait && prompts.Count > 0 && prompts[0].Priority < _urgent;
                foreach (var seq in decodeSnapshot)
                {
                    if (tokenBudget <= 0) break;
                    // A prior allocation attempt may have preempted a later entry
                    // from this snapshot to recover KV blocks.
                    if (!_running.ContainsKey(seq.RequestId)) continue;
                    // (Rank order: the urgent one was visited before those that wait for it.)
                    if (seq.Priority < least)
                    {
                        othersWait = true;
                        continue;
                    }
                    int carried = output.ScheduledWork.Count;
                    TryScheduleRunningSequence(
                        seq, want: 1, isPrefill: false, output, ref tokenBudget);
                    if (othersMayWait && output.ScheduledWork.Count > carried && seq.Priority == _urgent) least = _urgent;
                }
                _stepsWithoutOthers = othersWait ? _stepsWithoutOthers + 1 : 0;
                PlanPrompts(prompts, dealt, noContention, soloPrefillCap, output, ref tokenBudget);
            }
            foreach (ScheduledSequenceWork planned in output.ScheduledWork)
                if (planned.IsPrefill) _lastPrompts.Add((planned.Sequence, planned.Sequence.NumComputedTokens));

            // Every running sequence carries the epoch's adapter, so this step's do too.
            // A drained running set ends the epoch (and its reference to the adapter).
            if (_running.Count == 0)
                _epochAdapter = null;
            output.Adapter = output.ScheduledWork.Count > 0 ? _epochAdapter : null;
            return output;
        }

        /// <summary>Whether a running or waiting sequence still runs with
        /// <paramref name="adapter"/>, so the model must keep its copy of the factors.</summary>
        internal bool ReferencesAdapter(IRequestAdapter adapter)
        {
            foreach (var seq in _runningOrder)
                if (ReferenceEquals(seq.Adapter, adapter)) return true;
            foreach (var seq in _waiting)
                if (ReferenceEquals(seq.Adapter, adapter)) return true;
            return false;
        }

        /// <summary>How many waiters, at most <paramref name="limit"/>, the adapter-epoch gate (<see cref="TryAdmit"/>) lets
        /// this step admit: the run at the head of the queue on the running set's adapter
        /// (or, with nothing running, on the head's). The rest wait for the epoch to drain, so
        /// a request beside them is still alone.</summary>
        private int CountEpochWaiting(int limit)
        {
            if (limit <= 0 || _waiting.First is not { } head)
                return 0;
            IRequestAdapter? epoch = _running.Count > 0 ? _epochAdapter : head.Value.Adapter;
            int count = 0;
            for (var node = head; node != null && count < limit && ReferenceEquals(node.Value.Adapter, epoch); node = node.Next)
                count++;
            return count;
        }

        private void LogAdapterWait(SequenceState seq)
        {
            if (string.Equals(_adapterWaitLoggedFor, seq.RequestId, StringComparison.Ordinal))
                return;
            _adapterWaitLoggedFor = seq.RequestId;
            _logger.LogInformation(
                "{EngineRequestId} (adapter {Adapter}) waits for the {Running} running request(s) of adapter {Epoch} " +
                "to finish: one step runs one LoRA adapter (or the base model), so requests of different " +
                "adapters take turns, in arrival order.",
                seq.RequestId, seq.Adapter?.Id ?? "none", _running.Count, _epochAdapter?.Id ?? "none");
        }

        /// <summary>
        /// What an even share of the steps would have computed of one request's prompt by now. With such a share every prompt in
        /// flight gets as many tokens of a step as the others, so prompts that arrive together are all answered at the end. Here
        /// few prompts at a time take the same tokens, in the order the even share would finish them: with the same steps each
        /// prompt then ends no later than it would there, most of them earlier ("fair sojourn protocol", Friedman and Henderson,
        /// SIGMETRICS 2003).
        /// </summary>
        private sealed class EvenShare(SequenceState sequence)
        {
            public SequenceState Sequence { get; } = sequence;

            /// <summary>The prompt's tokens to compute: without what it reused, or would reuse, of the prefix cache.</summary>
            public long Work { get; set; }

            /// <summary>Those an even share would have computed.</summary>
            public long Served { get; set; }

            public long Left => Math.Max(0, Work - Served);

            /// <summary>The steps that ended before this prompt, and the milliseconds they have put it off by (<see cref="EndedEarly"/>).</summary>
            public int TimesPutOff { get; set; }

            /// <inheritdoc cref="TimesPutOff"/>
            public double PutOff { get; set; }
        }

        // The requests with a prompt in flight, and those whose prompt has ended here but not yet in an even share, in the order
        // they came to have a place.
        private readonly List<EvenShare> _evenShares = new();

        // The prompt tokens left of the even share's present step, one without answers (0: it runs beside answers). An answer that
        // begins in it, here with a shorter step, holds the prompts only from its end.
        private long _evenStepLeft;

        // The prompts the last step planned, and where each stood before it.
        private readonly List<(SequenceState Sequence, int Start)> _lastPrompts = new();

        /// <summary>The prompt tokens the last step computed. (Not those it planned: a model that runs one sequence a step leaves the
        /// others' work undone.)</summary>
        private int LastPromptTokens()
        {
            int computed = 0;
            foreach ((SequenceState served, int start) in _lastPrompts)
                computed += Math.Max(0, served.NumComputedTokens - start);
            return computed;
        }

        /// <summary>Gives the prompt tokens the last step computed to the prompts in flight in equal parts, as an even share would
        /// have.</summary>
        private void AdvanceEvenShare()
        {
            long computed = LastPromptTokens();
            _lastPrompts.Clear();
            _evenStepLeft = Math.Max(0, _evenStepLeft - computed);
            for (var sharing = new List<EvenShare>(); ; sharing.Clear())
            {
                foreach (EvenShare share in _evenShares)
                    if (share.Left > 0 && sharing.Count < _cfg.MaxNumRunningSequences) sharing.Add(share);
                // Its step ends with its last prompt.
                if (sharing.Count == 0) _evenStepLeft = 0;
                if (sharing.Count == 0 || computed <= 0) return;
                long part = Math.Max(1, computed / sharing.Count);
                foreach (EvenShare share in sharing)
                {
                    long tokens = Math.Min(Math.Min(part, share.Left), computed);
                    share.Served += tokens;
                    computed -= tokens;
                }
            }
        }

        /// <summary>A prompt a step may forward: a running request's, or a waiting one's (its place in the queue).</summary>
        /// <param name="Tokens">What is left of it to compute.</param>
        /// <param name="Counted">What it counts for in the order (<see cref="OrderPrompts"/>): the tokens left of it, or left of it
        /// in an even share where that is ahead, because other prompts have passed it over.</param>
        /// <param name="Priority">Its request's, or that of one that waits for it (<see cref="HoldBackSharedPrefixes"/>).</param>
        /// <param name="Answered">The cache holds all of it: its first token is drawn before the step, which forwards that token.</param>
        private readonly record struct PromptWork(SequenceState Sequence, LinkedListNode<SequenceState>? Waiter, int Tokens, EvenShare Share,
            long Counted, int Priority, bool Answered);

        // How many requests ran when the device, or the pool, last had no room for another (int.MaxValue: none was refused since the
        // queue was last empty), whether a step had to be run to find that out, and whether one of them has ended or given its place
        // back since.
        private int _roomFor = int.MaxValue;
        private bool _aStepShowedIt, _roomCameFree;

        // Whether a running answer found no room in the last step that carried the answers: its slot could not grow, or its row had no
        // memory to run in.
        private bool _anAnswerLacksRoom;

        /// <summary>There was no room for a request beside those that run.</summary>
        /// <param name="aStepShowedIt">The model had no slot for it when its first rows came. Otherwise its admission failed.</param>
        private void NoRoomForAnother(bool aStepShowedIt)
        {
            _roomFor = Math.Max(1, _running.Count);
            _aStepShowedIt = aStepShowedIt;
            _roomCameFree = false;
        }

        /// <summary>Whether there may be room for a request beside those that run. A lone one always has it.</summary>
        private bool MayHaveRoom => _roomCameFree || _running.Count < _roomFor;

        /// <summary>
        /// How many waiters, in order of arrival, a step may look at: as many as there are places. Where there was no room for one
        /// (<see cref="NoRoomForAnother"/>) that is as many as ran then, not what the configuration allows. Once one of those has
        /// ended there may be room for more: all are looked at where admission finds out, which stops at the first without room, and
        /// one more than run where only a step does. So the request that was refused, at the front of the queue
        /// (<see cref="PreemptSequence"/>), is the next to run. With every place on offer again to all whenever a request ended,
        /// each time a shorter one that had come later took the only slot.
        /// <para>None while a running answer lacks room: what the others give back is that answer's. A waiter admitted into it held it to
        /// its own end, and the next one after it, while the answer stood still. (One that holds a slot already gives it back:
        /// <see cref="TakeBackWhatWaitersHold"/>.)</para>
        /// </summary>
        private int PlacesForWaiters()
        {
            if (_waiting.Count == 0) _roomFor = int.MaxValue;
            else if (_roomFor < _running.Count) _roomFor = _running.Count;
            if (_anAnswerLacksRoom) return 0;
            int places = !_roomCameFree ? _roomFor : _aStepShowedIt ? Math.Max(_roomFor, _running.Count + 1) : int.MaxValue;
            return Math.Min(_cfg.MaxNumRunningSequences, places) - _running.Count;
        }

        /// <summary>
        /// The prompts a step may forward, in the order they take its tokens: the running requests' and those of the waiting
        /// requests there is room for (in arrival order, up to <see cref="SchedulerConfig.MaxNumRunningSequences"/> at once:
        /// <see cref="PlacesForWaiters"/>).
        /// Of one priority, the prompt with the fewest tokens left goes first, the earlier arrival among equals: prompts that
        /// arrive together are then answered one after another instead of all at the end, and a short prompt does not wait for
        /// a long one. A prompt that others pass over counts for what an even share would have left of it by now
        /// (<see cref="EvenShare"/>), so no stream of shorter prompts keeps it from ending about when it would have there. Two
        /// go before all others of their priority: a waiter where the device holds fewer requests than the configuration allows (its
        /// place would stay empty until those with less left have ended), and one that continues the state the model computes
        /// in, where any other would take that state's place (<see cref="ContinuesTheLiveState"/>).
        /// </summary>
        /// <param name="alone">There is no other request: nothing is compared.</param>
        private List<PromptWork> OrderPrompts(List<SequenceState> running, bool alone)
        {
            _peeked.Clear();
            var prompts = new List<PromptWork>(running.Count + 1);
            foreach (var seq in running) Add(seq, null, 0);
            int places = PlacesForWaiters();
            bool scarce = _roomFor < _cfg.MaxNumRunningSequences;
            // One step runs one adapter (or none): only the waiters of the running set's, or with nothing running the first
            // waiter's, up to the first of another (adapter epochs: see TryAdmit).
            IRequestAdapter? epoch = _running.Count > 0 ? _epochAdapter : _waiting.First?.Value.Adapter;
            long promised = 0;
            for (LinkedListNode<SequenceState>? node = _waiting.First; node != null && places > 0; node = node.Next, places--)
            {
                SequenceState waiter = node.Value;
                // (It gave its slot back for one that has not had the room yet.)
                if (waiter.GaveRoomTo is var (served, tokens) && _running.TryGetValue(served.RequestId, out var runs) && ReferenceEquals(runs, served)
                    && served.NumComputedTokens < tokens) continue;
                waiter.GaveRoomTo = null;
                if (!ReferenceEquals(waiter.Adapter, epoch))
                {
                    if (_running.Count > 0) LogAdapterWait(waiter);
                    break;
                }
                // The blocks of those before it are spoken for, though they take them only with their first tokens. A lone
                // request always fits (Submit checks it).
                promised += PromptBlocksNeeded(waiter);
                if (_running.Count + prompts.Count > 0 && !HasPromptCapacityFor(promised, makeRoom: false))
                {
                    LogCapacityWait(waiter, _running.Count + prompts.Count);
                    break;
                }
                // What a waiter would reuse of the prefix cache is not left to compute (a long conversation's next turn is short).
                int reusable = alone || !PrefixCachingActive ? 0 : Peek(waiter);
                Add(waiter, node, reusable, first: scarce || ContinuesTheLiveState(waiter, reusable));
            }
            prompts = InTurn(prompts);
            if (HoldBackSharedPrefixes(prompts)) prompts = InTurn(prompts);
            // With no prompt in flight an even share has none either.
            if (prompts.Count == 0)
            {
                _evenShares.Clear();
                _evenStepLeft = 0;
            }
            // What is not in flight now stays only if its prompt has ended here and not yet there.
            else _evenShares.RemoveAll(share => !prompts.Exists(prompt => ReferenceEquals(prompt.Share, share))
                && (share.Left == 0 || share.Sequence.NumComputedTokens < share.Sequence.PrefillTarget));
            return prompts;

            void Add(SequenceState seq, LinkedListNode<SequenceState>? waiter, int reusable, bool first = false)
            {
                EvenShare? share = _evenShares.Find(known => ReferenceEquals(known.Sequence, seq));
                if (share == null) _evenShares.Add(share = new EvenShare(seq));
                int left = seq.PrefillTarget - Math.Max(seq.NumComputedTokens, reusable), tokens = Math.Max(1, left);
                share.Work = tokens + (long)Math.Max(0, seq.NumComputedTokens - seq.PrefixCacheReusedTokens);
                prompts.Add(new PromptWork(seq, waiter, tokens, share, first ? 0 : Math.Min(tokens, share.Left), seq.Priority, Answered: left <= 0));
            }

            // (Stable: equals stay as they came, the running ones first.)
            static List<PromptWork> InTurn(List<PromptWork> prompts)
                => prompts.OrderByDescending(prompt => prompt.Priority).ThenBy(prompt => prompt.Counted).ToList();
        }

        /// <summary>Whether a waiter would go on from the state the model computes in, which any other request takes the place of: a
        /// model that runs one sequence of a step alone (<see cref="SetStepsAreShared"/>) and keeps a finished conversation nowhere else
        /// (GLM-5.2 on the CPU). A shorter prompt before the conversation's next turn cost it the whole conversation.</summary>
        /// <param name="reusable">What the prefix cache serves of its prompt now.</param>
        private bool ContinuesTheLiveState(SequenceState waiter, int reusable)
            => reusable > 0 && _running.Count == 0 && _stepsAreShared?.Invoke() == false
                && reusable > _radixCache!.EstimateReusablePrefix(waiter, primaryAvailable: false);

        // What the prefix cache serves of the waiters a step looks at.
        private readonly Dictionary<SequenceState, int> _peeked = new();

        private int Peek(SequenceState seq)
            => _peeked.TryGetValue(seq, out int length) ? length
                : _peeked[seq] = _radixCache!.EstimateReusablePrefix(seq, primaryAvailable: _running.Count == 0);

        /// <summary>
        /// Requests that arrive together often have a long public prefix in common (sub-agents behind one set of tools, a burst of
        /// chats behind one system prompt) or, where conversations share their states, a document, and one of them is to compute it: a
        /// running prompt that has yet to, or the first of them in the order. The waiters among <paramref name="prompts"/> that start
        /// from what such a one computes are taken out until it has, and it learns the boundary where it did not declare it. Without
        /// this, four requests cut the step in four and computed the same thousand tokens twice, and sixteen would read a system prompt
        /// 256 tokens at a time. A running prompt others wait for goes where the first of them would (then true: the order has changed).
        /// </summary>
        private bool HoldBackSharedPrefixes(List<PromptWork> prompts)
        {
            if (prompts.Count < 2 || !PrefixCachingActive || !_alignToSharedPrefix || _checkpointGapTokens > 0)
                return false;
            bool related = CanonicalPrefillChunk <= 0 && _radixCache!.SharesPendingPrefixes, moved = false;
            int Start(SequenceState seq) => seq.BlockTable.NumBlocks > 0 ? seq.NumComputedTokens : Peek(seq);

            var producers = new List<SequenceState>();
            foreach (PromptWork prompt in prompts)
                if (prompt.Waiter == null) producers.Add(prompt.Sequence);
            for (int i = 0; i < prompts.Count; i++)
            {
                SequenceState seq = prompts[i].Sequence;
                if (prompts[i].Waiter == null) continue;
                SequenceState? producer = null;
                int length = 0;
                foreach (SequenceState candidate in producers)
                {
                    int pending = related ? _radixCache!.PendingSharedPrefix(seq, candidate, Start, Peek)
                        : _running.ContainsKey(candidate.RequestId) && _radixCache!.CanSharePendingPublicCheckpoint(seq, candidate, Peek(seq)) ? 1 : 0;
                    if (pending > length) (producer, length) = (candidate, pending);
                }
                if (producer == null)
                {
                    producers.Add(seq);
                    continue;
                }
                int ahead = prompts.FindIndex(prompt => ReferenceEquals(prompt.Sequence, producer));
                if (ahead > i)
                {
                    prompts[ahead] = prompts[ahead] with
                    {
                        Counted = Math.Min(prompts[ahead].Counted, prompts[i].Counted), Priority = prompts[i].Priority,
                    };
                    moved = true;
                }
                prompts.RemoveAt(i--);
                if (related && (length > producer.SharedPrefixTokens ? producer.LearnPrivateBoundary(length)
                        : producer.LearnPublicBoundary(length, related: length < seq.SharedPrefixTokens)))
                    _logger.LogInformation(
                        "{EngineRequestId} takes a checkpoint after the {Length} prompt tokens it has in common with {Waiting}, which waits for it.",
                        producer.RequestId, length, seq.RequestId);
            }
            return moved;
        }

        // Prompts and running answers take turns: a step of prompts about this long, then the answers alone for a part of its time.
        // Long enough that a step's fixed cost is small beside it (Qwen4-35B-A3B computes 1,024 rows in it on an M5 Pro, where a
        // step costs what 125 more rows do), short enough that a reader hardly sees an answer stop.
        internal const double PromptStepMilliseconds = 350, AnswersPart = 0.5;

        // While somebody speaks with the model (KeepsStepsShort): what they say waits for the step that runs, and an answer that outranks the
        // prompts has most of the time. With steps and turns as above, a spoken answer that is thought about while it is given was three times
        // as slow beside the prompts of others, and paused for words 1.5 s on average (Sophon-Realtime v2 on an A40). Others' prompts go on
        // at a ninth of their speed meanwhile, for the seconds that it takes to write one.
        internal const double LivePromptStepMilliseconds = 200, OutrankingAnswersPart = 8;

        // The priority of the answer whose next token somebody waits for (SequenceState.IsUrgent), so that nothing it outranks goes on, or the
        // least number. After so many steps in a row that others waited for, one carries everybody: where a voice hardly keeps up with its
        // listener, as on a laptop, they would have stood still for as long as it speaks.
        private int _urgent = int.MinValue, _stepsWithoutOthers;
        internal const int MostStepsWithoutOthers = 64;

        // The part for answers that began before an even share would have ended their prompts. It is the time of the prompts that
        // wait, so it is small, and yet a short answer ends in it. With a token beside each of their steps instead, the first of four
        // 16K-token prompts on that machine had six tokens to answer at 5.4 s and ended at 10.5.
        internal const double EarlyAnswersPart = 0.05;

        /// <summary>What a step of prompts costs on this device: a fixed part and one a row, least squares over steps of the sizes seen
        /// last. Steps of about one size say nothing of the two parts, which then keep their proportion.
        /// <para>A step is averaged with the one of its size, whose place it takes. Of the latest eight steps, whatever their sizes, a
        /// long prompt's soon were all, with no short one left to tell the fixed part: it went from 50 ms to 0 over 26 steps of 1,024
        /// tokens (Qwen4-35B-A3B on an M5 Pro). Steps count by one over their time, which is about how exact they are.</para>
        /// <para>One is left out while another of no fewer rows took at most two thirds of its time: something else held it up (a
        /// kernel's first use, pages read back). A server's first request, 17 tokens in 2.5 seconds, had passed for a fixed part no
        /// step gets below, and the steps after it took 4,096 rows, 1.3 seconds each, where 350 ms were asked for. So is one that a
        /// step of fewer rows says so of, by its time a row, until another of its size has taken as long (behind a long context rows
        /// do cost more): a first prompt of 10,000 tokens that waited 2.4 seconds for the disk had made 50 ms and 0.27 a row 8 and
        /// 0.51, for as long as no other of its length came.</para></summary>
        private sealed class PromptStepCost
        {
            private const int Sizes = 8;
            private const double SameSize = 0.8, HeldUp = 1.5;
            private readonly List<(double Rows, double Time, bool Confirmed)> _steps = new(Sizes);

            public double Fixed { get; private set; }

            /// <summary>0 before the first step.</summary>
            public double PerRow { get; private set; }

            /// <summary>Whether steps of different sizes have told the two parts from each other. (All of the time counts for the rows
            /// until then.)</summary>
            public bool PartsAreKnown { get; private set; }

            public void Note(double rows, double milliseconds)
            {
                int same = _steps.FindIndex(step => Math.Min(step.Rows, rows) >= SameSize * Math.Max(step.Rows, rows));
                bool confirmed = false;
                if (same >= 0)
                {
                    var (r, t, _) = _steps[same];
                    confirmed = t < HeldUp * milliseconds && milliseconds < HeldUp * t;
                    if (t < HeldUp * milliseconds) (rows, milliseconds) = ((r + rows) / 2, (t + milliseconds) / 2);
                }
                if (same >= 0 || _steps.Count == Sizes) _steps.RemoveAt(Math.Max(same, 0));
                _steps.Add((rows, milliseconds, confirmed));
                double sum = 0, sumRows = 0, sumTime = 0, rowsRows = 0, rowsTime = 0;
                foreach (var (r, t, known) in _steps)
                {
                    if (_steps.Exists(other => other.Rows >= r ? t >= HeldUp * other.Time : !known && t >= HeldUp * other.Time * r / other.Rows)) continue;
                    double weight = 1 / t;
                    sum += weight;
                    sumRows += weight * r;
                    sumTime += weight * t;
                    rowsRows += weight * r * r;
                    rowsTime += weight * r * t;
                }
                double meanRows = sumRows / sum, meanTime = sumTime / sum, spread = rowsRows / sum - meanRows * meanRows;
                if (spread > 0.04 * meanRows * meanRows)
                {
                    PerRow = Math.Clamp((rowsTime / sum - meanRows * meanTime) / spread, 0.02 * meanTime / meanRows, meanTime / meanRows);
                    Fixed = meanTime - PerRow * meanRows;
                    PartsAreKnown = true;
                    return;
                }
                if (PerRow == 0) PerRow = 1;
                double scale = meanTime / (Fixed + PerRow * meanRows);
                Fixed *= scale;
                PerRow *= scale;
            }

            /// <summary>The rows of a step of about <paramref name="milliseconds"/>. Where the fixed part is the most of that (experts
            /// streamed from host memory: seconds, whatever the rows), as many as cost the same again: fewer would hold the
            /// answers up about as long, for a fraction of the prompt.</summary>
            public double RowsIn(double milliseconds) => Math.Max(milliseconds - Fixed, Fixed) / PerRow;
        }

        private readonly PromptStepCost _promptStepCost = new();
        private int _promptStepTokens;

        // The time the running answers have before the next step of prompts, whether they waited for the step planned last, and the
        // part of its time they have after it.
        private double _owedToAnswers;
        private bool _answersWaited;
        private double _answersPart;

        // How many answers run, and what the last step of them alone took.
        private int _answersRunning;
        private double _answersStepTime;

        // The tokens of the step dealt last before it was ended early (EndedEarly); 0 where no step may be.
        private long _wholeStep;

        // The steps before the last one that nothing waited for (NoteStepTime), and a prompt that went on after them.
        private int _openSteps;
        private double _openRows, _openTime;
        private SequenceState? _openPrompt;

        private bool LastStepEndedAPrompt
            => _lastPrompts.Exists(prompt => prompt.Sequence.NumComputedTokens >= prompt.Sequence.PrefillTarget);

        /// <summary>The step planned last carried prompts, and nothing it computed was read, for none of them ended in it: the device may still be at
        /// work on it when it returns (kernels are queued). Where running answers waited for it their own time begins when the device is
        /// done, and somebody who speaks with the model (<see cref="KeepsStepsShort"/>) waits for one step at most, not for all that a long
        /// prompt has queued: 2.4 s on an A40.</summary>
        internal bool StepIsWaitedFor => (_answersWaited || KeepsStepsShort && _lastPrompts.Count > 0) && !LastStepEndedAPrompt;

        /// <summary>The step <paramref name="output"/> planned last has run, in <paramref name="milliseconds"/>. A step of prompts that
        /// ended none, and that no answer waited for, says little alone: it may have returned with its work queued. Its rows and its
        /// time are counted with those of the next step that was waited for, whosever prompt that ended, as steps of their
        /// average.</summary>
        /// <param name="stalled">The device had no memory for any of it. The next step is then the others': the answers', for as long
        /// as after a step of prompts, or the prompts'. (It took no time of the answers' own, so the same one would come again, and the
        /// device's memory is given back by requests that go on to their ends.)</param>
        /// <param name="answerLacksRoom">A running answer of the step waits for the device's memory.</param>
        internal void NoteStepTime(SchedulerOutput output, double milliseconds, bool stalled = false, bool answerLacksRoom = false)
        {
            // (A request resumed at its prompt's end decodes in a step the answers wait for, too.)
            bool answersRan = !_answersWaited && output.ScheduledWork.Exists(work => !work.IsPrefill);
            if (answersRan) _anAnswerLacksRoom = answerLacksRoom;
            if (stalled)
            {
                _owedToAnswers = _answersWaited ? AnswersPart * PromptStepMilliseconds : 0;
                return;
            }
            // (After an abort the device may have had any time to finish.)
            if (answersRan || _openPrompt is { } open && !(_running.TryGetValue(open.RequestId, out var running) && ReferenceEquals(running, open)))
                (_openSteps, _openRows, _openTime, _openPrompt) = (0, 0, 0, null);
            if (answersRan)
            {
                _owedToAnswers = Math.Max(0, _owedToAnswers - milliseconds);
                if (!output.ScheduledWork.Exists(work => work.IsPrefill)) _answersStepTime = milliseconds;
                return;
            }
            int tokens = LastPromptTokens();
            if (tokens == 0 || milliseconds <= 0) return;
            _openSteps++;
            _openRows += tokens;
            _openTime += milliseconds;
            if (!StepIsWaitedFor && !LastStepEndedAPrompt)
            {
                _openPrompt = _lastPrompts[^1].Sequence;
                return;
            }
            // (Its answer, where nothing waited, begins now.)
            _owedToAnswers += _answersPart * _openTime / _openSteps;
            _promptStepCost.Note(_openRows / _openSteps, _openTime / _openSteps);
            (_openSteps, _openRows, _openTime, _openPrompt) = (0, 0, 0, null);
        }

        /// <summary>Whether prompts and running answers take turns. Prompts are computed beside the answers where the configuration says
        /// how many tokens a step carries beside them, the model computes its prompts in canonical chunks, or no step has told what
        /// one costs yet.</summary>
        private bool PromptsTakeTurns
            => !_cfg.MaxPrefillChunkSizeChosen && _cfg.MixedStepPrefillBudget <= 0 && CanonicalPrefillChunk <= 0 && _promptStepCost.PerRow > 0;

        /// <summary>The tokens of a step of prompts that the running answers wait for.</summary>
        private int PromptStepTokens()
        {
            double rows = _promptStepCost.RowsIn(KeepsStepsShort ? LivePromptStepMilliseconds : PromptStepMilliseconds);
            int most = MostPromptTokens;
            // (A chunk takes more than half a second on a laptop, longer than a voice is ahead of its listener.)
            int unit = KeepsStepsShort ? 128 : 256, least = KeepsStepsShort ? Math.Min(_cfg.MaxPrefillChunkSize, unit) : _cfg.MaxPrefillChunkSize;
            // A size keeps its compiled graphs: another one only where it is well off.
            if (_promptStepTokens < Math.Min(least, most) || _promptStepTokens > most || rows < 0.75 * _promptStepTokens || rows > 1.25 * _promptStepTokens)
                _promptStepTokens = (int)Math.Clamp(Math.Round(Math.Min(rows, most) / unit) * unit, Math.Min(least, most), most);
            return _promptStepTokens;
        }

        /// <summary>Whether somebody is in a live conversation with the model, and may finish speaking at any time: the reply then waits for the step
        /// that runs. No step of prompts is longer than one that answers wait for then (<see cref="PromptStepTokens"/>), not even a lone one's: a
        /// whole one takes seconds.</summary>
        internal bool KeepsStepsShort { get; set; }

        private bool StepsAreShort => KeepsStepsShort && PromptsTakeTurns;

        /// <summary>
        /// The tokens each of <paramref name="prompts"/> (<see cref="OrderPrompts"/>) takes of the next step, and whether the running
        /// <paramref name="answers"/> take their next ones in it.
        /// <list type="bullet">
        /// <item>With no answer running, the whole step. If it can end prompts it carries those alone: a part of another one would
        /// hold back their first tokens.</item>
        /// <item>While an even share would have no answer to run yet, its whole step too: only the tokens' owner changes, so nothing
        /// ends later than it would have there but for the little time (<see cref="EarlyAnswersPart"/>) the answers that began
        /// here before have after each. Four 12K-token prompts with answers of 128 tokens took 19.6 s on an A40 when the first to
        /// end held the others to small steps, and 14.4 s with an even share. (A step that ended early for them is not made up for:
        /// they go on in turns with the prompts it left out.)</item>
        /// <item>With answers an even share would have, too, prompts and answers take turns (<see cref="PromptStepTokens"/>).</item>
        /// <item>In either case the answers have their time alone: a step beside a decode costs what the decode costs or a prompt
        /// step's fixed part (Qwen4-35B-A3B on an A40: 131 ms for 256 tokens, 918 for 4,096). A prompt of one chunk
        /// (<see cref="SchedulerConfig.MaxPrefillChunkSize"/>) goes beside them instead of waiting for its turn. Where the sizes
        /// are chosen, every step carries the answers, and a chunk for each prompt an even share would still be computing.</item>
        /// <item>A step of prompts alone may end before the last of those it could end (<see cref="EndedEarly"/>).</item>
        /// <item>It carries prompts of one priority. While somebody waits for the next words of an answer that outranks them all
        /// (<see cref="SequenceState.IsUrgent"/>) none goes on but in one step of many (<see cref="MostStepsWithoutOthers"/>).</item>
        /// </list>
        /// A model that may run one sequence of a step alone gets a part of every prompt in every step (<see cref="InEqualParts"/>).
        /// </summary>
        /// <param name="alone">There is no other request: its prompt's step is not shared (<see cref="PromptTokensForStep"/>).</param>
        private int[] DealPromptTokens(List<PromptWork> prompts, List<SequenceState> answers, bool alone, out bool answersRun)
        {
            answersRun = true;
            _answersWaited = false;
            _answersPart = EarlyAnswersPart;
            _wholeStep = 0;
            _answersRunning = answers.Count;
            if (answers.Count == 0) _owedToAnswers = _answersStepTime = 0;
            if (prompts.Count == 0) return [];
            if (alone)
            {
                _evenStepLeft = 0;
                return [prompts[0].Tokens];
            }
            if (_urgent > prompts[0].Priority)
                return _stepsWithoutOthers < MostStepsWithoutOthers ? new int[prompts.Count] : InOrder(prompts, PromptStepTokens());
            if (_stepsAreShared?.Invoke() == false) return InEqualParts(prompts, answers.Count > 0);
            // Those that go first do not wait for the rows of others in their step.
            int others = prompts.FindIndex(prompt => prompt.Priority < prompts[0].Priority);
            if (others > 0)
            {
                int[] first = DealPromptTokens(prompts.GetRange(0, others), answers, alone: false, out answersRun);
                Array.Resize(ref first, prompts.Count);
                return first;
            }

            long besideAnswers = 0;
            foreach (EvenShare share in _evenShares) besideAnswers += Math.Min(_cfg.MaxPrefillChunkSize, share.Left);
            besideAnswers = Math.Max(besideAnswers, Math.Min(_cfg.MaxPrefillChunkSize, prompts[0].Tokens));
            // The even share's next step. An answer that began here before its prompt would have ended there holds nothing, unless
            // its request outranks the prompts.
            if (StepsAreShort || answers.Exists(answer => answer.Priority > prompts[0].Priority)) _evenStepLeft = 0;
            else if (_evenStepLeft <= besideAnswers)
                _evenStepLeft = answers.TrueForAll(answer => _evenShares.Exists(share => ReferenceEquals(share.Sequence, answer) && share.Left > 0))
                    ? MostPromptTokens : 0;

            if (CanonicalPrefillChunk > 0)
                return InOrder(prompts, answers.Count > 0 && _cfg.MixedStepPrefillBudget > 0 ? _cfg.MixedStepPrefillBudget : _cfg.MaxNumBatchedTokens);
            if (answers.Count == 0)
                return EndedEarly(prompts, ToTheirEnds(prompts, SequenceRoundRows) is { } ending && ending[0] > 0 ? ending
                    : InOrder(prompts, StepsAreShort ? PromptStepTokens() : MostPromptTokens));
            long evenStep = Math.Min(Math.Max(_evenStepLeft, besideAnswers), MostPromptTokens);
            if (!PromptsTakeTurns)
                return InOrder(prompts, _cfg.MixedStepPrefillBudget > 0 ? Math.Min(evenStep, _cfg.MixedStepPrefillBudget) : evenStep);
            if (_owedToAnswers > 0) return ToTheirEnds(prompts, _cfg.MaxPrefillChunkSize);
            answersRun = false;
            _answersWaited = true;
            if (_evenStepLeft > 0) return EndedEarly(prompts, InOrder(prompts, evenStep));
            _answersPart = answers.Exists(answer => answer.Priority > prompts[0].Priority) ? OutrankingAnswersPart : AnswersPart;
            return EndedEarly(prompts, InOrder(prompts, PromptStepTokens()));
        }

        /// <summary>
        /// The step that computes the tokens <paramref name="dealt"/> to <paramref name="prompts"/>, or only the first part of it,
        /// up to one of the prompts it ends. Those up to that one have their first tokens earlier by the time of the rows left out,
        /// every other prompt later by what a further step costs: its fixed part, and the answers' turn before it. Every request,
        /// the ones that answer already too, also ends later by that fixed part, and those other prompts' by the answers' turn as well,
        /// in which they had no token. The step ends where the first ones gain the most more than all of that, if they do anywhere, and
        /// would also if it took a part longer than foretold (<see cref="Unforeseen"/>): a prompt more in it costs something, too, and
        /// the first rows of a mixture's step more than its later ones. (Four requests, a rewrite of 343 tokens behind three of 60 to 80,
        /// had their first tokens 17 ms earlier on average for ends 180 ms later: Qwen4-35B-A3B on an A40.)
        /// Of sixteen requests that arrived together the ten with at most 475 tokens had waited for all 2,200 of another in their
        /// step: 1.1 s for a first token instead of 0.4 (Qwen4-35B-A3B on an M5 Pro). Of eight with 31 tokens behind a cached text,
        /// six could have theirs 32 ms earlier, and all eight would end 50 to 75 ms later.
        /// The answers that begin with it take turns with the prompts it left out, unless an even share would have none of them yet.
        /// Sixteen mixed requests on that A40 ended 5% later where the rest came in one step, for which the eight that had begun waited
        /// 0.9 s behind their first tokens.
        /// A first token that is part of a header gains nothing (<see cref="SequenceState.AnswerOpensUnseen"/>): the first text comes some
        /// steps of the answers later, behind the step of the prompts left over. Every one of sixteen requests had it later, by 0.12 s
        /// of 0.93 (Muse Glimmer 1.5 on an A40).
        /// <para>That holds for each step alone. Where short prompts keep coming, every step could end with one of them, and a long
        /// prompt would pay the fixed part of a step more for each. So steps end before a prompt once, and again as long as that has
        /// put it off by no more than a tenth of what its own tokens take (<see cref="PutOffPart"/>). (Once whatever it cost: on an A40
        /// Gemma 4 12B's steps have next to no fixed part, and a burst's last prompts of 365 tokens had gone one by one, a turn of the
        /// answers between them, for no earlier first token on average.)</para>
        /// </summary>
        private int[] EndedEarly(List<PromptWork> prompts, int[] dealt)
        {
            _wholeStep = dealt.Sum(tokens => (long)tokens);
            if (!_promptStepCost.PartsAreKnown || !StepsEndEarlyForTests) return dealt;
            double further = _promptStepCost.Fixed + _answersStepTime, most = 0;
            long rest = _wholeStep;
            int end = dealt.Length, first = prompts.FindLastIndex(prompt => !MayBePutOff(prompt.Share));
            for (int i = 0, waited = 0; i < dealt.Length && dealt[i] >= prompts[i].Tokens; i++)
            {
                rest -= dealt[i];
                if (!prompts[i].Answered && !prompts[i].Sequence.AnswerOpensUnseen) waited++;
                double unforeseen = Unforeseen * (_promptStepCost.Fixed + _promptStepCost.PerRow * (_wholeStep - rest));
                double gain = waited * (_promptStepCost.PerRow * rest - unforeseen)
                    - (dealt.Length - i - 1) * (further + _answersStepTime + unforeseen)
                    - (prompts.Count + _answersRunning) * (_promptStepCost.Fixed + unforeseen);
                if (i >= first && gain > most) (most, end) = (gain, i + 1);
            }
            if (end < dealt.Length) _evenStepLeft = 0;
            for (int i = end; i < dealt.Length; i++)
            {
                dealt[i] = 0;
                prompts[i].Share.TimesPutOff++;
                prompts[i].Share.PutOff += further;
            }
            return dealt;

            bool MayBePutOff(EvenShare share)
                => share.TimesPutOff == 0 || share.PutOff + further <= PutOffPart * (_promptStepCost.Fixed + _promptStepCost.PerRow * share.Work);
        }

        // The part of a prompt's own time that steps which end before it may put it off by, and the part of a step's time by which it may
        // take longer than foretold (EndedEarly).
        private const double PutOffPart = 0.1, Unforeseen = 0.2;

        /// <summary>Tests: false leaves every step whole.</summary>
        internal bool StepsEndEarlyForTests { get; set; } = true;

        /// <summary>A part of every prompt: beside answers a chunk (<see cref="SchedulerConfig.MaxPrefillChunkSize"/>) of each, else equal
        /// parts of the whole step. Where a step runs one of its sequences alone (<see cref="AdmissionRoute.Primary"/>), it stays
        /// with the one whose state the model holds only while that one has a part in the step. Left out, it gave the model up,
        /// and a model that cannot save its state (GLM-5.2 on the CPU) computed the whole of it again when its turn came:
        /// an answer beside an 8K-token prompt that arrived later, 94 s instead of 26.</summary>
        private int[] InEqualParts(List<PromptWork> prompts, bool besideAnswers)
        {
            var dealt = new int[prompts.Count];
            int left = besideAnswers && _cfg.MixedStepPrefillBudget > 0 ? Math.Min(_cfg.MixedStepPrefillBudget, MostPromptTokens) : MostPromptTokens;
            for (int i = 0; i < dealt.Length && left > 0; i++)
            {
                int others = dealt.Length - i, part = besideAnswers ? _cfg.MaxPrefillChunkSize : (left + others - 1) / others;
                left -= dealt[i] = Math.Min(Math.Min(prompts[i].Tokens, part), left);
            }
            return dealt;
        }

        /// <summary>The whole of each prompt that has at most <paramref name="most"/> tokens left, as far as the step holds them.</summary>
        private int[] ToTheirEnds(List<PromptWork> prompts, int most)
        {
            var dealt = new int[prompts.Count];
            if (!prompts.Exists(prompt => prompt.Tokens <= most)) return dealt;
            for (int i = 0, left = StepsAreShort ? PromptStepTokens() : MostPromptTokens; i < dealt.Length; i++)
                if (prompts[i].Tokens <= Math.Min(most, left)) left -= dealt[i] = prompts[i].Tokens;
            return dealt;
        }

        /// <summary><paramref name="tokens"/> tokens for the first of <paramref name="prompts"/>, as many as it has, the rest for the
        /// next one. Where the model computes several prompts faster in rounds they share
        /// (<see cref="IUnifiedBatchModel.SequenceRoundRows"/>), each takes a round's rows in its turn, of one priority. A model that
        /// computes its prompts in canonical chunks (<see cref="SetCanonicalPrefillChunk"/>) forwards every chunk alone: one, and a
        /// whole one, for each prompt.</summary>
        private int[] InOrder(List<PromptWork> prompts, long tokens)
        {
            var dealt = new int[prompts.Count];
            if (CanonicalPrefillChunk > 0)
            {
                for (int i = 0; i < dealt.Length; i++)
                {
                    int chunk = Math.Min(prompts[i].Tokens, CanonicalPrefillChunk);
                    if (chunk > tokens && i > 0) break;
                    tokens -= dealt[i] = chunk;
                }
                return dealt;
            }
            int round = SequenceRoundRows;
            for (int first = 0, next; first < dealt.Length && tokens > 0; first = next)
            {
                for (next = first + 1; next < dealt.Length && prompts[next].Priority == prompts[first].Priority; next++) { }
                for (bool more = true; more && tokens > 0;)
                {
                    more = false;
                    for (int i = first; i < next && tokens > 0; i++)
                    {
                        int take = (int)Math.Min(Math.Min(prompts[i].Tokens - dealt[i], round), tokens);
                        dealt[i] += take;
                        tokens -= take;
                        more |= take > 0;
                    }
                }
            }
            return dealt;
        }

        /// <summary>Plans the tokens dealt to <paramref name="prompts"/> (<see cref="DealPromptTokens"/>). Where none of those that got any
        /// can take them now (the pool has no blocks for one, the model no room for another), the ones after them do: a whole step's if
        /// no answer waits for it, else as many as there were before it was ended early.</summary>
        /// <returns>Whether the step carries any prompt's.</returns>
        private bool PlanPrompts(List<PromptWork> prompts, int[] dealt, bool alone, int soloPrefillCap, SchedulerOutput output, ref int tokenBudget)
        {
            int planned = output.ScheduledWork.Count;
            bool admitting = true;
            for (long tokens = dealt.Sum(); ;)
            {
                int room = alone ? int.MaxValue : (int)tokens;
                var rest = new List<PromptWork>();
                for (int i = 0; i < prompts.Count; i++)
                {
                    PromptWork prompt = prompts[i];
                    int atMost = alone ? int.MaxValue : Math.Min(dealt[i], room);
                    if (atMost <= 0 || tokenBudget <= 0)
                        rest.Add(prompt);
                    else if (prompt.Waiter == null)
                    {
                        // (One may have been preempted for the blocks of one before it.)
                        if (!_running.ContainsKey(prompt.Sequence.RequestId)) continue;
                        int uncomputed = Math.Max(0, prompt.Sequence.PrefillTarget - prompt.Sequence.NumComputedTokens);
                        int take = PromptTokensForStep(prompt.Sequence, uncomputed, alone, soloPrefillCap, atMost, room, ref tokenBudget, output);
                        if (take > 0 && TryScheduleRunningSequence(prompt.Sequence, take, isPrefill: true, output, ref tokenBudget))
                            room -= take;
                    }
                    else if (admitting)
                    {
                        Admission admission = TryAdmit(prompt.Waiter, output, alone, soloPrefillCap, atMost, ref tokenBudget, ref room);
                        // The step carries this request alone (see TryAdmit).
                        if (admission == Admission.Sole) return true;
                        admitting = admission != Admission.Stop;
                    }
                }
                if (output.ScheduledWork.Count > planned) return true;
                if (!admitting) rest.RemoveAll(prompt => prompt.Waiter != null);
                tokens = Math.Max(tokens, _wholeStep);
                if (output.ScheduledWork.Count == 0 && (tokens == 0 || !_answersWaited)) tokens = MostPromptTokens;
                if (tokens == 0 || tokenBudget <= 0 || rest.Count == 0) return false;
                prompts = rest;
                dealt = InOrder(prompts, tokens);
            }
        }

        /// <summary>What became of a waiting request a step considered (<see cref="TryAdmit"/>).</summary>
        private enum Admission
        {
            /// <summary>It runs: the step forwards its first tokens.</summary>
            Admitted,
            /// <summary>It alone waits, for a prefix a request of this step is computing.</summary>
            Skipped,
            /// <summary>It waits for room, and every other waiter with it.</summary>
            Stop,
            /// <summary>It runs, and nothing after it may join the step.</summary>
            Sole,
        }

        /// <summary>
        /// Admits the waiting request at <paramref name="node"/> with up to <paramref name="atMost"/> tokens of its prompt, or says why it
        /// waits (<see cref="Admission"/>). A waiter held back keeps its place in the queue, so arrival order, and the
        /// adapter-epoch turns that follow it, outlast the hold.
        /// </summary>
        private Admission TryAdmit(LinkedListNode<SequenceState> node, SchedulerOutput output, bool noContention, int soloPrefillCap,
            int atMost, ref int tokenBudget, ref int room)
        {
            var seq = node.Value;

            // A sequence preempted earlier in this same output must stay
            // parked until the next iteration. Re-admitting it here would
            // put its id in both ScheduledWork and PreemptedRequestIds: the
            // engine would execute the new prefill and then release that
            // now-running request's model-owned cache after the step. It stands
            // first in the queue again, and nothing passes it.
            if (output.PreemptedRequestIds.Count > 0)
                return Admission.Stop;

            // Adapter epochs: one step runs one adapter (or none), so a request whose
            // adapter differs from the running set's waits until that set drains, and
            // so does everything queued behind it (OrderPrompts stops at it). Strict
            // first-come-first-served, so neither side can starve the other. Base-only
            // traffic never gets here.
            if (!ReferenceEquals(seq.Adapter, _epochAdapter))
            {
                if (_running.Count > 0)
                {
                    LogAdapterWait(seq);
                    return Admission.Stop;
                }
                _epochAdapter = seq.Adapter;
            }

            // Admit by capacity. A newcomer is admitted only when the free pool
            // can hold its whole prompt on top of what the prompts already
            // running still have to allocate. Admitting on the strength of its
            // FIRST chunk alone let four 20k-token prompts start against a pool
            // that holds three: they prefilled in parallel until the pool ran dry,
            // then preempted each other's nearly finished prefills over and over
            // (a request re-prefilled 15 times; waves took 700 s against 39 s
            // solo). Waiting in the queue costs nothing; a preempted prefill costs
            // all of its work. A lone request always fits (Submit checks it).
            if (!MayHaveRoom) return Admission.Stop;   // (this step has tried)
            if (_running.Count > 0 && !HasPromptCapacityFor(PromptBlocksNeeded(seq), makeRoom: true))
            {
                LogCapacityWait(seq, _running.Count);
                NoRoomForAnother(aStepShowedIt: false);
                return Admission.Stop;
            }

            // Try prefix cache lookup before allocating blocks (only for
            // brand-new sequences; preempted ones already had their blocks
            // freed and need a fresh re-prefill, no shortcut).
            bool soleAdmission = false;
            if (seq.BlockTable.NumBlocks == 0 && PrefixCachingActive)
            {
                _radixCache!.PrimaryAvailable = _running.Count == 0 && output.ScheduledWork.Count == 0;
                int length = _prefixCacheLcp?.Invoke(seq) ?? 0;
                // The producer is already scheduled to advance this step. Let its
                // prefill publish the longer common prefix before admitting a sibling
                // that would compute the same tokens. The walk moves on, so unrelated
                // requests behind it can still run and a stalled producer never blocks
                // work. (Moving it to the queue's tail put it behind later arrivals:
                // behind a later adapter request's whole epoch, too.)
                if (WaitForScheduledPublicCheckpoint(seq, output, length))
                    return Admission.Skipped;
                if (length > 0 && _prefixCacheAdopt?.Invoke(seq, length) == true)
                    soleAdmission = _radixCache.RequiresSoleAdmission;
                else if (length > 0 && _running.Count > 0 && _radixCache.LastAdoptDeclinedByModel)
                {
                    // The model has no memory for another clone of a cached prefix now; a full
                    // re-prefill beside the running requests would need more. Wait for one to finish.
                    LogCloneWait(seq, length);
                    NoRoomForAnother(aStepShowedIt: false);
                    return Admission.Stop;
                }
                string? why = seq.PrefixCacheReusedTokens == 0 ? _prefixCacheDeclineReason?.Invoke() : null;
                string? source = seq.PrefixCacheReusedTokens > 0 ? _radixCache.LastSource : null;
                RecordPrefixLookup(seq.PrefixCacheReusedTokens, seq.PromptTokens.Count, source, why);
                if (source != null && _radixCache.LastCommonTokens >= seq.PrefixCacheReusedTokens + LostPrefixTokens)
                    why = $"it agrees with a cached prompt for {_radixCache.LastCommonTokens} tokens, but no state was kept there";
                _logger.LogInformation(
                    "Radix prompt reuse for {EngineRequestId}: {Reused}/{PromptTokens} tokens{Source}; {Prefill} token(s) to prefill{Why}.",
                    seq.RequestId, seq.PrefixCacheReusedTokens, seq.PromptTokens.Count,
                    source == null ? string.Empty : $" from {source}",
                    seq.PromptTokens.Count - seq.PrefixCacheReusedTokens,
                    why == null ? string.Empty : $" ({why})");
            }

            int promptUncomputed = Math.Max(0, seq.PrefillTarget - seq.NumComputedTokens);
            // Resumed at the prompt's end from a checkpoint that kept the prompt's last logits:
            // nothing is left to prefill, so its first step is the decode that draws the first
            // token from those logits and forwards it.
            bool decodesFirst = promptUncomputed == 0 && seq.ResumedAtPromptEnd;
            // The whole prompt was a prefix-cache hit. Force a 1-token
            // forward to produce fresh logits.
            if (promptUncomputed <= 0 && !decodesFirst) promptUncomputed = 1;
            int want = decodesFirst ? 1
                : PromptTokensForStep(seq, promptUncomputed, noContention, soloPrefillCap, atMost, room, ref tokenBudget, output);
            if (want <= 0) return Admission.Stop;

            // Can't fit. Stop admitting; we'll retry next step.
            if (!TryEnsureBlocksForStep(seq, want)) return Admission.Stop;

            // What the cache served is known now. (A lone request's share had counted the whole prompt, and kept it once its last step
            // had been planned: the reply to a long conversation's short turn then passed for one that began early.)
            if (_evenShares.Find(share => ReferenceEquals(share.Sequence, seq)) is { } evenShare)
                evenShare.Work = Math.Max(0, seq.PrefillTarget - seq.NumComputedTokens);

            // Promote to running.
            _waiting.Remove(node);
            _waitingIndex.Remove(seq.RequestId);
            _running[seq.RequestId] = seq;
            _runningOrder.Add(seq);
            seq.Status = SequenceStatus.Running;
            // The FIRST admission: a preempted sequence comes back through here, and
            // overwriting the time put it after FirstTokenAt for a request preempted
            // while decoding (a negative prefill phase in its trace). Every other
            // reader only asks whether the sequence was ever scheduled.
            seq.FirstScheduledAt ??= DateTime.UtcNow;

            bool isPrefill = !decodesFirst;
            output.ScheduledWork.Add(new ScheduledSequenceWork(seq, want, true, isPrefill));
            tokenBudget -= want;
            if (isPrefill) room -= want;

            // A prefix the radix cache serves from the model's primary (live) cache
            // depends on that cache staying intact until this sequence runs. Don't
            // admit any other sequence this step (it could take ownership first and
            // reset the cache); the others wait one step.
            return soleAdmission ? Admission.Sole : Admission.Admitted;
        }

        private bool WaitForScheduledPublicCheckpoint(SequenceState sequence, SchedulerOutput output, int reusableLength)
        {
            if (_radixCache == null || !_alignToSharedPrefix) return false;
            foreach (ScheduledSequenceWork work in output.ScheduledWork)
                if (work.NumScheduledTokens > 0
                    && (_checkpointGapTokens == 0 || EndsOnPublicBoundary(work))
                    && _radixCache.CanSharePendingPublicCheckpoint(sequence, work.Sequence, reusableLength))
                    return true;
            return false;
        }

        /// <summary>
        /// Add one already-running sequence to this iteration after ensuring its
        /// KV allocation. Returns false when block pressure prevents progress.
        /// </summary>
        private bool TryScheduleRunningSequence(
            SequenceState seq,
            int want,
            bool isPrefill,
            SchedulerOutput output,
            ref int tokenBudget)
        {
            want = Math.Min(want, tokenBudget);
            if (want <= 0) return false;

            if (!TryEnsureBlocksForStep(seq, want)
                && !TryPreemptForBlocks(seq, want, output))
            {
                return false;
            }

            if (!isPrefill) TakeVerifyBlocks(seq);

            bool isFresh = seq.FirstScheduledAt == null;
            if (isFresh) seq.FirstScheduledAt = DateTime.UtcNow;
            output.ScheduledWork.Add(
                new ScheduledSequenceWork(seq, want, isFresh, isPrefill));
            tokenBudget -= want;
            return true;
        }

        /// <summary>A lone prompt's step from the model's policy, when it has one for this
        /// position: it replaces the cap and, for this one sequence, the token budget. Where it has none, the request's first step may
        /// be a part that runs ahead of the scheduler's own steps (<see cref="ISoloPrefillBudgetModel.PromptHeadTokens"/>).</summary>
        private void SoloPrefillStep(SequenceState seq, int promptUncomputed, ref int cap, ref int tokenBudget)
        {
            if (_soloPrefillPolicy == null || promptUncomputed <= 0) return;
            int step = _soloPrefillPolicy.PreferredSoloPrefillTokens(seq.NumComputedTokens, promptUncomputed);
            if (step <= 0)
            {
                if (seq.FirstScheduledAt != null || CanonicalPrefillChunk > 0 || !_soloPrefillPolicy.TakesPromptHeads) return;
                int own = Math.Min(cap, tokenBudget), first = AlignSharedPrefixBoundary(seq, Math.Min(own, promptUncomputed));
                step = first > 0 ? _soloPrefillPolicy.PromptHeadTokens(seq.PromptTokens, seq.NumComputedTokens, first, own) : 0;
                if (step <= 0 || step >= first) return;
            }
            // Image rows replace token embeddings inside the call, which a model
            // that pipelines its prefill runs one micro-batch at a time: such a
            // step keeps the scheduler's own, budget-bounded size.
            int s0 = seq.NumComputedTokens, s1 = s0 + step;
            foreach (var span in seq.MediaSpans)
                if (span.Start < s1 && span.End > s0) return;
            cap = step;
            tokenBudget = Math.Max(tokenBudget, step);
        }

        /// <summary>The tokens <paramref name="seq"/>'s prompt, with <paramref name="uncomputed"/> left, takes of a step: about
        /// <paramref name="atMost"/>, of the <paramref name="room"/> left of those the step has for prompts; 0 for none.</summary>
        private int PromptTokensForStep(SequenceState seq, int uncomputed, bool alone, int soloPrefillCap, int atMost, int room,
            ref int tokenBudget, SchedulerOutput output)
        {
            int cap = CanonicalPrefillChunk > 0 ? CanonicalPrefillChunk : alone ? soloPrefillCap : int.MaxValue;
            seq.NextPromptStep = alone ? Math.Min(cap, tokenBudget) : 0;
            if (alone) SoloPrefillStep(seq, uncomputed, ref cap, ref tokenBudget);
            int desired = Math.Min(uncomputed, cap), available = Math.Min(tokenBudget, atMost);
            int want;
            if (CanonicalPrefillChunk > 0)
                // (A whole chunk, though the tokens dealt counted on more of the prefix cache than the request then got: measured
                // against those, no step ever admitted it.)
                want = desired <= tokenBudget ? desired : 0;
            else
            {
                want = RunTinyRemainder(seq, Math.Min(desired, available), desired, tokenBudget);
                want = AlignRecurrentPrefillBoundary(seq, want, uncomputed);
                want = AlignSharedPrefixBoundary(seq, want);
            }
            // The step's own size chooses where a prompt is cut, not whether a group of media rows fits; a chosen bound on what the
            // answers wait for does.
            bool bounded = _cfg.MixedStepPrefillBudget > 0 && output.ScheduledWork.Exists(work => !work.IsPrefill);
            return KeepMediaGroupsWhole(seq, want, ref tokenBudget, bounded ? room : int.MaxValue, output);
        }

        /// <summary>
        /// The last word on a prefill step's size: a step of <paramref name="want"/> tokens that would end inside a group
        /// of media rows the model reads together (<see cref="SetMediaStepPolicy"/>) ends where the group starts, or runs
        /// on through it (<see cref="MediaStepPlanner.StepTokens"/>), whatever sized it before: the size of a step beside
        /// answers, its place in the order, a checkpoint boundary inside the group (no state is checkpointed there: the group's first
        /// rows depend on its last). A text-only prompt, and a model whose media rows are causal, keep
        /// <paramref name="want"/>.
        /// <para>A step that starts at a group takes it whole. One larger than what the step has left is given the room
        /// when the step carries no other prompt work yet: past the mixed-step bound, the rows the step's decodes took and,
        /// for a group no whole step's budget holds, <see cref="SchedulerConfig.MaxNumBatchedTokens"/> (the budget chooses a
        /// step's size, and a model declares only groups it runs in one forward; said once). Otherwise it waits for a step in
        /// which it goes first. It is never cut.</para>
        /// </summary>
        private int KeepMediaGroupsWhole(SequenceState seq, int want, ref int tokenBudget, int roomForPrompts, SchedulerOutput output)
        {
            if (want <= 0 || seq.MediaSpans.Count == 0) return want;
            MediaStepPolicy policy = MediaStepPolicyInEffect;
            if (policy.CutsAnywhere) return want;
            int room = Math.Max(want, Math.Min(tokenBudget, roomForPrompts));
            int tokens = MediaStepPlanner.StepTokens(seq.MediaSpans, policy, seq.NumComputedTokens, want, room, out int needed);
            if (needed == 0) return tokens;
            if (!output.ScheduledWork.Exists(work => work.IsPrefill))
            {
                if (needed > _cfg.MaxNumBatchedTokens) WarnMediaGroupPastBudgetOnce(seq, needed);
                tokenBudget = Math.Max(tokenBudget, needed);
                return needed;
            }
            LogMediaGroupWait(seq, needed, room);
            return 0;
        }

        private bool _mediaGroupPastBudgetWarned;

        private void WarnMediaGroupPastBudgetOnce(SequenceState seq, int needed)
        {
            if (_mediaGroupPastBudgetWarned)
                return;
            _mediaGroupPastBudgetWarned = true;
            _logger.LogWarning(
                "{EngineRequestId}: its next {Needed} prompt tokens are media rows the model reads together in one step, and " +
                "TS_SCHED_MAX_BATCHED_TOKENS allows a step {Budget}. They are computed in one step all the same, the only " +
                "prompt work of theirs: cut, they would be read wrong. (Said once; later ones run the same way.)",
                seq.RequestId, needed, _cfg.MaxNumBatchedTokens);
        }

        private string? _mediaGroupWaitLoggedFor;

        private void LogMediaGroupWait(SequenceState seq, int needed, int room)
        {
            if (string.Equals(_mediaGroupWaitLoggedFor, seq.RequestId, StringComparison.Ordinal))
                return;
            _mediaGroupWaitLoggedFor = seq.RequestId;
            _logger.LogInformation(
                "{EngineRequestId}: its next {Needed} prompt tokens are media rows the model reads together in one step; this " +
                "step has room for {Room} beside the prompt work it already carries, so they wait for a later step (never cut).",
                seq.RequestId, needed, room);
        }

        /// <summary>Called by the executor after the forward pass completes.
        /// Updates accounting and finishes sequences as needed.</summary>
        public void NotifyStepCompleted(SchedulerOutput output)
        {
            // The executor has already populated each scheduled seq's
            // LastLogits + advanced NumComputedTokens. We only finish sequences
            // that decided to stop (EOS / length cap) - those are reported back
            // to us via NotifyStop().
        }

        /// <summary>Mark a sequence as finished and release its blocks. The
        /// sequence id is added to <paramref name="output"/> so the executor
        /// can drop any per-step buffers.</summary>
        public void NotifyStop(SequenceState seq, SequenceStatus finalStatus, string reason, SchedulerOutput output)
        {
            if (seq == null) return;
            if (FinishSequence(seq, finalStatus, reason, cacheBlocks: true))
                output.FinishedRequestIds.Add(seq.RequestId);
        }

        /// <summary>Mark a sequence as errored and release any scheduler-owned
        /// blocks. Error paths deliberately skip prefix-cache registration
        /// because the model state for the failed step may be partial.</summary>
        public bool NotifyError(SequenceState seq, Exception error, SchedulerOutput? output = null)
        {
            if (seq == null) return false;
            bool finished = FinishSequence(seq, SequenceStatus.FinishedError, "error", cacheBlocks: false, error: error);
            if (finished && output != null)
                output.FinishedRequestIds.Add(seq.RequestId);
            return finished;
        }

        /// <summary>Free a finished sequence's blocks and remove from running.</summary>
        private bool FinishSequence(
            SequenceState seq,
            SequenceStatus finalStatus,
            string reason,
            bool cacheBlocks,
            Exception? error = null)
        {
            if (seq == null || seq.Status.IsFinished()) return false;
            // A finishing request frees a slot; let admission try again.
            _roomCameFree = true;

            // Cache the final partial trailing block into the prefix cache
            // (if there are any full blocks) before freeing.
            if (cacheBlocks)
                CacheFullBlocksForSequence(seq);

            // A family that serves concurrency on the batched route keeps a cleanly finished sequence's blocks
            // and its own state for the conversation's next turn; the prefix cache's references outlive the free.
            if (cacheBlocks && error == null && _radixCache != null
                && finalStatus is SequenceStatus.FinishedStopped or SequenceStatus.FinishedLengthCapped
                    or SequenceStatus.FinishedAborted)
                _radixCache.RetainPagedFinished(seq);

            var freed = seq.BlockTable.Clear();
            if (freed.Count > 0) _pool.Free(freed);

            seq.Status = finalStatus;
            seq.FinishReason = reason;
            seq.Error = error;
            seq.LastLogits = null;

            if (_waitingIndex.TryGetValue(seq.RequestId, out var waitingNode))
            {
                _waiting.Remove(waitingNode);
                _waitingIndex.Remove(seq.RequestId);
            }

            if (_running.Remove(seq.RequestId))
                _runningOrder.Remove(seq);
            // An idle scheduler keeps no request.
            if (_running.Count == 0 && _waiting.Count == 0)
            {
                _evenShares.Clear();
                _lastPrompts.Clear();
                _peeked.Clear();
            }

            return true;
        }

        /// <summary>Make sure the sequence has block table capacity for
        /// <paramref name="extraTokens"/> more tokens. Allocates new blocks
        /// from the pool as needed. Returns false when the pool can't
        /// satisfy the request.</summary>
        private bool TryEnsureBlocksForStep(SequenceState seq, int extraTokens)
        {
            int needed = seq.NumComputedTokens + extraTokens;
            int neededBlocks = (needed + _cfg.BlockSize - 1) / _cfg.BlockSize;
            int currentBlocks = seq.BlockTable.NumBlocks;
            int delta = neededBlocks - currentBlocks;
            if (delta <= 0) return true;

            _radixCache?.EnsureFreePages(delta);
            var newBlocks = _pool.AllocateNew(delta);
            if (newBlocks == null) return false;
            for (int i = 0; i < newBlocks.Length; i++)
                seq.BlockTable.AppendBlock(newBlocks[i]);
            return true;
        }

        /// <summary>
        /// The blocks a decode step's verify window may reach into, ahead of time: the ones the sequence would take next anyway, so
        /// only from what is free beside a block for every running sequence, and while no request waits for any. The executor
        /// ends a window where the sequence's blocks end: a copy of 64 rows was cut in one step of eight by blocks of 256
        /// tokens, and every window of 16 by a pool of 16-token blocks.
        /// </summary>
        private void TakeVerifyBlocks(SequenceState seq)
        {
            if (_verifyRows == null || _waiting.Count > 0) return;
            int rows = Math.Min(_verifyRows(seq), seq.MaxNewTokens - seq.OutputTokens.Count);
            int missing = BlocksFor(seq.NumComputedTokens + rows, _cfg.BlockSize) - seq.BlockTable.NumBlocks;
            if (missing <= 0 || _pool.NumFreeBlocks - missing < _running.Count) return;
            var blocks = _pool.AllocateNew(missing);
            if (blocks == null) return;
            foreach (var block in blocks)
                seq.BlockTable.AppendBlock(block);
        }

        /// <summary>
        /// Keep large fused chunks for throughput, but split the final prompt
        /// chunk at the preceding block boundary.  That produces a recent exact
        /// recurrent checkpoint (and, for a block-aligned prompt, leaves its last
        /// block for a separate forward because prefix adoption must retain one
        /// token for fresh logits).
        /// </summary>
        private int AlignRecurrentPrefillBoundary(
            SequenceState seq,
            int want,
            int promptUncomputed)
        {
            if (!_requiresPerBlockCapture || want <= 0)
                return want;

            int start = seq.NumComputedTokens;
            int end = start + want;

            // The prefix every conversation shares (SharedPrefixTokens), on a family that keeps it
            // across requests only as pages with the state at their end (no public checkpoint holds
            // it; PrefixCacheCoordinator.SharedPrefixPageBoundary). A lone prompt that runs past it
            // was split only at its own tail boundary - 2048 for a 2067-token prompt behind a
            // 1890-token system prompt - so every page of the shared prefix was cached without
            // state and no later request could resume from one: kvReused=0 on every request of an
            // A40 run whose first, lone request happened to be the long one. Snap the round to the
            // shared prefix's block boundary as well. It never lies past the marker's (the gate
            // checks the breakpoint limit), and a request that reused it starts at or past it.
            int sharedBoundary = _radixCache?.SharedPrefixPageBoundary(seq) ?? 0;
            if (sharedBoundary > start && sharedBoundary < end)
                return sharedBoundary - start;

            // An explicit client breakpoint (cache_control / prompt_cache_breakpoint)
            // caps both registration and adoption at its block boundary. For a
            // recurrent model the blocks inside a fused round are non-restorable
            // (they hold their K/V rows only, no recurrent state), so without a real
            // checkpoint at the marker the marked prefix stays in the index but is
            // never adoptable - every follow-up request matches it and re-prefills
            // it. Snap the round
            // so it ends exactly at the last block boundary the breakpoint admits;
            // the capture then records a genuine checkpoint there and the marked
            // prefix becomes fully restorable.
            int markerBoundary = (seq.CacheBreakpointLimit / _cfg.BlockSize) * _cfg.BlockSize;
            if (markerBoundary > start && markerBoundary < end)
                return markerBoundary - start;

            int tail = end % _cfg.BlockSize;
            bool reachesPromptEnd = want >= promptUncomputed;
            if (reachesPromptEnd && tail == 0)
                tail = _cfg.BlockSize;

            if (tail == 0)
                return want;

            int aligned = want - tail;
            return aligned > 0 ? aligned : want;
        }

        private static int BlocksFor(int tokens, int blockSize)
            => tokens <= 0 ? 0 : (tokens + blockSize - 1) / blockSize;

        /// <summary>
        /// Whether the free pool can hold the <paramref name="needed"/> blocks of prompts not yet
        /// admitted (<see cref="PromptBlocksNeeded"/>) after every running prompt has allocated the
        /// rest of its own. Decode growth is not reserved: it arrives one token at a time and is
        /// served by preempting the newest sequence, which re-prefills a prompt that was already admitted.
        /// </summary>
        /// <param name="makeRoom">Evict what the prefix cache holds for them (they are about to be taken); otherwise its
        /// blocks only count as free.</param>
        private bool HasPromptCapacityFor(long needed, bool makeRoom)
        {
            long outstanding = 0;
            foreach (var running in _runningOrder)
            {
                int missing = BlocksFor(running.PrefillTarget, _cfg.BlockSize) - running.BlockTable.NumBlocks;
                if (missing > 0) outstanding += missing;
            }
            if (makeRoom) _radixCache?.EnsureFreePages((int)Math.Min(_pool.NumBlocks, needed + outstanding));
            long free = _pool.NumFreeBlocks + (makeRoom ? 0 : _radixCache?.CachedPages ?? 0);
            return free - outstanding >= needed;
        }

        /// <summary>The blocks <paramref name="candidate"/>'s prompt still has to allocate.</summary>
        private int PromptBlocksNeeded(SequenceState candidate)
        {
            int need = BlocksFor(candidate.PrefillTarget, _cfg.BlockSize) - candidate.BlockTable.NumBlocks;
            // Blocks of a cached prefix a running request already holds through its own clone of it
            // are shared, not allocated (PrefixCacheCoordinator.SharedClones). What this counts is
            // checked only beside other requests, so the primary cache is not on offer.
            if (_radixCache != null && need > 0)
            {
                _radixCache.PrimaryAvailable = false;
                need -= _radixCache.ShareablePrefixBlocks(candidate);
            }
            return Math.Max(0, need);
        }

        private string? _cloneWaitLoggedFor;

        private void LogCloneWait(SequenceState seq, int length)
        {
            if (string.Equals(_cloneWaitLoggedFor, seq.RequestId, StringComparison.Ordinal))
                return;
            _cloneWaitLoggedFor = seq.RequestId;
            _logger.LogInformation(
                "Prefix cache: {EngineRequestId} waits to clone its {Length}-token cached prefix; the model has no memory for " +
                "another sequence beside the {Running} running request(s). It is admitted when one of them finishes.",
                seq.RequestId, length, _running.Count);
        }

        private string? _capacityWaitLoggedFor;

        /// <param name="before">How many requests take the blocks: those that run, and waiters ahead of it.</param>
        private void LogCapacityWait(SequenceState seq, int before)
        {
            if (string.Equals(_capacityWaitLoggedFor, seq.RequestId, StringComparison.Ordinal))
                return;
            _capacityWaitLoggedFor = seq.RequestId;
            _logger.LogInformation(
                "KV block pool: {EngineRequestId} ({PromptTokens} prompt tokens) waits for capacity; " +
                "the {Before} request(s) before it take the blocks ({Free}/{Total} free now). " +
                "It is admitted when one of them finishes. Raise TS_SCHED_NUM_BLOCKS to run more at once.",
                seq.RequestId, seq.PromptTokens.Count, before, _pool.NumFreeBlocks, _pool.NumBlocks);
        }

        /// <summary>Scheduling rank: higher priority first, then earlier submission.
        /// A larger value is a better preemption victim.</summary>
        internal static long VictimRank(SequenceState s) => -(long)s.Priority * (1L << 40) + s.Sn;

        /// <summary>Preempt the lowest-ranked running sequence that ranks BELOW
        /// <paramref name="needyForBlocks"/> (lower priority, or the same priority and
        /// submitted later) and free its blocks, then retry allocation. Returns true
        /// if successful. A sequence never preempts one that outranks it: when the
        /// needy sequence is itself the newest it simply waits a step with its blocks
        /// intact, and the older sequences finish and free theirs. Letting the newest
        /// preempt the oldest turned a full pool into a livelock of long prefills
        /// preempting each other at 14-20k computed tokens.
        /// One whose reply cannot be computed again (<see cref="SequenceState.ReplyCannotBeRecomputed"/>,
        /// speech) is never preempted and may preempt any other. An answer that only waits for a step
        /// of prompts is not preempted for one of these.</summary>
        private bool TryPreemptForBlocks(SequenceState needyForBlocks, int extraTokens, SchedulerOutput output)
        {
            SequenceState? victim = null;
            long victimRank = needyForBlocks.ReplyCannotBeRecomputed ? long.MinValue : VictimRank(needyForBlocks);
            foreach (var s in _runningOrder)
            {
                if (ReferenceEquals(s, needyForBlocks) || s.ReplyCannotBeRecomputed) continue;
                if (_answersWaited && s.NumComputedTokens >= s.PrefillTarget) continue;
                // Work already emitted for this iteration must retain its block
                // table until the executor consumes the plan. Preempting it here
                // would leave a stale ScheduledWork entry pointing at a reset
                // sequence and could forward the wrong token positions.
                if (output.ScheduledWork.Exists(
                        work => ReferenceEquals(work.Sequence, s)))
                    continue;
                long rank = VictimRank(s);
                if (rank > victimRank)
                {
                    victimRank = rank;
                    victim = s;
                }
            }
            if (victim == null) return false;

            // A preemption is a running request visibly stalling and later
            // re-prefilling; leaving it unlogged makes that look like a hang.
            _logger.LogWarning(
                "KV block pool pressure: preempting {VictimRequestId} ({VictimTokens} computed tokens) " +
                "to make room; it re-queues and re-prefills when capacity frees up. Raise " +
                "TS_SCHED_NUM_BLOCKS to avoid this.",
                victim.RequestId, victim.NumComputedTokens);
            PreemptSequence(victim);
            output.PreemptedRequestIds.Add(victim.RequestId);
            return TryEnsureBlocksForStep(needyForBlocks, extraTokens);
        }

        private bool _slotRefusalReported;

        /// <summary>
        /// The model had no device slot for <paramref name="seq"/> (<see cref="SequenceSlotUnavailableException"/>):
        /// park it back at the front of the waiting queue, and admit nothing past the requests that hold slots
        /// until one finishes (<see cref="PlacesForWaiters"/>). Otherwise it would be re-admitted, and fail to get a slot, every step.
        /// At least one request is always admissible: a lone request runs on the model's primary cache.
        /// </summary>
        public void DeferForSequenceSlot(SequenceState seq, SchedulerOutput output, int contextTokens)
        {
            if (seq == null || seq.Status.IsFinished() || !_running.ContainsKey(seq.RequestId)) return;
            PreemptSequence(seq);
            output.PreemptedRequestIds.Add(seq.RequestId);
            NoRoomForAnother(aStepShowedIt: true);
            // What ended in this very step held its slot while this one was refused, and gives it back now.
            _roomCameFree = output.FinishedRequestIds.Count > 0;
            if (!_slotRefusalReported)
            {
                _slotRefusalReported = true;
                _logger.LogInformation(
                    "The model has no device slot for another concurrent request: {Running} running request(s) hold " +
                    "every slot its memory fits, so {EngineRequestId} and later arrivals wait for one to finish. Each slot " +
                    "holds a whole context ({Context} tokens); a smaller MAX_CONTEXT fits more at once. Reported once.",
                    _running.Count, seq.RequestId, contextTokens);
            }
        }

        /// <summary>
        /// The device had no room for a request of the step that ran, so no waiting one keeps any. A waiter holds a slot when it adopted a
        /// cached prefix in a step that then had no tokens left for it: a chunk, or a group of media rows, that is not cut
        /// (<see cref="PromptTokensForStep"/>). What waits never ends, and no waiter runs while an answer lacks room
        /// (<see cref="PlacesForWaiters"/>): an answer whose slot had to grow waited for that one for ever, and every later request with it.
        /// The waiter keeps its place in the queue and adopts the prefix again.
        /// </summary>
        /// <param name="handBack">Gives a state that is no copy back to the prefix cache.</param>
        /// <param name="lacksRoom">The running request that found none (null: only one that was to join them did). The waiter is not looked at before
        /// that one has run, a prompt to its end: it would have its slot again at the next step, ahead of the prompt, and at every step
        /// the prompt stood still.</param>
        internal void TakeBackWhatWaitersHold(SchedulerOutput output, Action<SequenceState> handBack, SequenceState? lacksRoom)
        {
            foreach (SequenceState waiter in _waiting)
            {
                if (waiter.BlockTable.NumBlocks == 0) continue;
                handBack(waiter);
                var freed = waiter.BlockTable.Clear();
                if (freed.Count > 0) _pool.Free(freed);
                waiter.ResetForPreemption();
                waiter.PrefixCacheReusedTokens = 0;
                waiter.GaveRoomTo = lacksRoom == null ? null : (lacksRoom, Math.Max(lacksRoom.NumComputedTokens + 1, lacksRoom.PrefillTarget));
                output.PreemptedRequestIds.Add(waiter.RequestId);
                _roomCameFree = true;
            }
        }

        /// <summary>Take a running sequence's blocks back and re-park it in
        /// the waiting queue. Full blocks go to the prefix cache before freeing
        /// so its re-admission recovers most of the work.</summary>
        private void PreemptSequence(SequenceState victim)
        {
            CacheFullBlocksForSequence(victim);
            var freed = victim.BlockTable.Clear();
            if (freed.Count > 0) _pool.Free(freed);

            _roomCameFree = true;
            _running.Remove(victim.RequestId);
            _runningOrder.Remove(victim);
            victim.Status = SequenceStatus.Preempted;
            victim.ResetForPreemption();
            // On the request's span (tensorsharp.preemptions): its prefill phase then
            // includes the wait to be re-admitted and the re-prefill.
            victim.PreemptionCount++;

            // Re-park before the requests of its priority that have not run, so the victim
            // resumes soon - we don't want preemption to permanently demote a request - and
            // in order of arrival among those sent back like it: several the device had
            // no slot for in one step had come back last to first.
            LinkedListNode<SequenceState>? next = _waiting.First;
            while (next != null && (next.Value.Priority > victim.Priority
                || next.Value.Priority == victim.Priority && next.Value.PreemptionCount > 0 && next.Value.Sn < victim.Sn)) next = next.Next;
            _waitingIndex[victim.RequestId] = next == null ? _waiting.AddLast(victim) : _waiting.AddBefore(next, victim);
        }

        /// <summary>After advancing tokens or finishing, hand the sequence's newly
        /// full blocks to the prefix cache.</summary>
        public void OnBlocksCommitted(SequenceState seq, int previousTokens)
        {
            if (!PrefixCachingActive) return;
            int prevFull = previousTokens / _cfg.BlockSize;
            int curFull = seq.NumComputedTokens / _cfg.BlockSize;
            if (curFull > prevFull)
                _radixCache!.CapturePages(seq);
        }
        private void CacheFullBlocksForSequence(SequenceState seq)
        {
            // The sequence stops decoding here, so its newest decode restore point is
            // final and goes to the prefix cache with the rest (OnBlocksCommitted keeps it
            // back while a later one may still replace it).
            seq.HeldDecodeRestoreBlock = -1;
            if (PrefixCachingActive)
                _radixCache!.CapturePages(seq);
        }
    }
}
