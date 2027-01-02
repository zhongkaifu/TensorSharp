// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using Microsoft.Extensions.Logging;
using TensorSharp.Runtime.Paged;

namespace TensorSharp.Runtime.Scheduling.PrefixCache;

/// <summary>The engine worker's single owner of radix keys, reusable state and model payloads.</summary>
internal sealed partial class PrefixCacheCoordinator : IPrefixPayloadSink, IPayloadValidator
{
    private static long s_engineSerial;
    internal readonly PrefixTree _tree;
    private readonly BlockPool _pool;
    private readonly IModelArchitecture _model;
    private readonly ContinuousBatchScheduler _scheduler;
    private readonly IPrefixCacheModel _cacheModel;
    private readonly ILogger _logger;
    private readonly Dictionary<SequenceState, RequestKey> _requests = new();
    private readonly Queue<string> _invalidated = new();
    private readonly HashSet<long> _storeMisses = new();
    private readonly MatchPlan _plan = new();
    private string? _primaryKey;
    private IPrefixCheckpointStore? _checkpointStore;

    private sealed record RequestKey(KeyRope Key, int Scope, MediaSpanRecord[] Spans)
    {
        /// <summary>The last <see cref="EstimateReusablePrefix"/>, and the tree and the primary cache's state it was made for.</summary>
        public int Estimate { get; init; }
        public long EstimateVersion { get; init; }
        public bool EstimatePrimary { get; init; }
    }

    internal PrefixCacheCoordinator(IModelArchitecture model, BlockPool pool,
        ContinuousBatchScheduler scheduler, PrefixCacheCapabilities capabilities, ILogger logger,
        int promptTailCheckpointMinTokens = 0, Func<ExecutionOptions>? stepOptions = null)
    {
        // The engine step's options snapshot (BatchExecutor.OptionsSource: the same version the step's plan and executor
        // read); a coordinator built without an engine reads the environment.
        _options = stepOptions ?? ExecutionOptions.FromEnvironment;
        _promptTailCheckpointMinTokens = promptTailCheckpointMinTokens;
        _model = model;
        _pool = pool;
        _scheduler = scheduler;
        _cacheModel = (IPrefixCacheModel)model;
        _logger = logger;
        var options = _options();
        // A materialized holder is only readable through the fused per-request route, a paged end state only
        // through the batched route. Without that route (--no-continuous-batching, TS_PER_SEQ_FUSED=0, or a model
        // that lacks it) no placeholder blocks may be adopted for it. A unified model reads every request's slot. The
        // admission plan says which (ExecutionPlanner.PlanAdmission, the one place the routes are decided).
        bool endStateRoute = Admission(options).EndStatesReadable(capabilities.PagedEndStates);
        if (!endStateRoute)
            capabilities = capabilities with
            {
                EndState = EndStateSupport.None, CanCaptureCopy = false,
                AdoptPrimaryOnDisplacement = false, DeferPrimaryConversion = false, PagedEndStates = false,
            };
        int keptStates = capabilities.CountCapsByBytes && options.RetainedFusedCacheBudget is null
            ? 0 : options.RetainedFusedCacheBudgetFor(scheduler.Config.MaxNumRunningSequences);
        _tree = new PrefixTree(new PrefixTreeOptions
        {
            Capabilities = capabilities,
            EngineSerial = Interlocked.Increment(ref s_engineSerial),
            BlockSize = pool.BlockSize,
            ContextLength = model.MaxContextLength > 0 ? model.MaxContextLength : int.MaxValue,
            PublicMax = options.PrefixCheckpointBudget == 0 ? 0
                : (capabilities.CountCapsByBytes ? Math.Max(options.PrefixCheckpointBudget, ByteBoundPublicMax) : options.PrefixCheckpointBudget)
                    + capabilities.LivePublicStates,
            ScopedEndStateLeavesMax = keptStates,
            // (None beside three or fewer, where none is made for others: KeepsMoreThanAConversationLeaves.)
            StatesForOthersMax = keptStates / 4,
            LiveStatesMax = capabilities.LiveStates,
            PageHost = new PageHost(pool),
            PageHostBytes = InferenceEngine.ComputeBlockByteSize(model, pool.BlockSize),
            PoolPagesCap = pool.NumBlocks,
            // A state cut back to what is too short to keep is not worth its copy: the few template tokens a new chat has in common
            // with another. (A family that cannot cut one back has a state that short only where a caller asked for it.)
            MinCloneTokens = capabilities.Truncation == TruncationKind.None ? 0 : capabilities.MinRetainTokens,
            BatchedPagedEnabled = !options.BatchedPathDisabled,
            BranchSnapshots = true,
            PayloadValidator = this,
            QuerySpareBytes = _cacheModel.QuerySpareBytes,
            QueryAllSpareBytes = _cacheModel.QuerySpareBytes,
            HostRamBytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes,
        });
        _cacheModel.AttachPrefixCache(this);
        if (ConversationsShare && capabilities is { EndState: EndStateSupport.DonateOnly, Pages: PageSupport.None })
            _logger.LogInformation("Prefix cache: {Model} keeps no copies of a conversation's state, so each conversation starts from its own only.",
                model.GetType().Name);
    }

    /// <summary>Whether a request may start from what any conversation computed (<see cref="IsolationMode.Shared"/>). A state stays its
    /// conversation's all the same: its own next turn takes it, another's request copies it.</summary>
    internal bool ConversationsShare => _options().PrefixCacheIsolation == IsolationMode.Shared;

    internal PrefixTree Tree => _tree;
    internal int RequestCount => _requests.Count;
    internal bool PrimaryAvailable { get; set; }
    internal bool RequiresSoleAdmission { get; private set; }
    private readonly Func<ExecutionOptions> _options;
    private bool RetentionEnabled
        => _options() is { RetainedFusedCacheBudget: null or > 0 };
    private bool PublicCheckpointsEnabled
        => _options() is { PrefixCheckpointBudget: > 0 };
    /// <summary>Public checkpoints a <see cref="PrefixCacheCapabilities.CountCapsByBytes"/> family keeps
    /// at least.</summary>
    private const int ByteBoundPublicMax = 32;

    internal bool CheckpointsSupported => _tree.Caps.CanCaptureCopy && (PublicCheckpointsEnabled || RetentionEnabled);
    internal bool PublicCheckpointsSupported => PublicCheckpointsEnabled && CheckpointsSupported;
    internal string? LastSource { get; private set; }

    /// <summary>The last admission plan, for the TS_CB_DEBUG trace.</summary>
    internal string LastPlanDescription => _plan.ToString();
    internal int LastBlockedByScope { get; private set; }
    /// <summary>Why the last <see cref="ComputeReusablePrefix"/> reused nothing, in words, or null when it
    /// reused something or nothing cached matched at all.</summary>
    internal string? LastDeclineReason { get; private set; }

    /// <summary>For how many tokens the prompt last asked about (<see cref="ComputeReusablePrefix"/>) agrees with cached ones that it may continue. More
    /// than it reuses where no state was kept, or is left, at their end.</summary>
    internal int LastCommonTokens => _plan.Structural;

    /// <summary>The last <see cref="TryAdopt"/> found its prefix but the model could not clone it (no
    /// device memory for another sequence's state). Beside running requests admission waits for one to
    /// finish instead of prefilling the whole prompt again, which fits even less.</summary>
    internal bool LastAdoptDeclinedByModel { get; private set; }
    internal IPrefixCheckpointStore? CheckpointStore
    {
        get => Volatile.Read(ref _checkpointStore);
        set => Volatile.Write(ref _checkpointStore, value);
    }

    internal void EnsureRequest(SequenceState sequence)
    {
        if (_requests.ContainsKey(sequence)) return;
        // (Where media rows read the media after them, a span is named with it: its rows are shared with no other prompt's.)
        IReadOnlyList<PromptMediaSpan> media = MediaStepPlanner.CacheSpans(sequence.MediaSpans, _tree.Caps.MediaSteps);
        var spans = new MediaSpanRecord[media.Count];
        for (int i = 0; i < spans.Length; i++)
        {
            var span = media[i];
            spans[i] = MediaSpanRecord.FromContentId(span.Start, span.End, span.ContentId);
        }
        // Pages stay with the conversation that computed them, and one that goes on from them adds its own to its own path, where the
        // ones before are missing. Where pages are all there is and conversations share them, they are on one path for all. (A model
        // without either has its live cache, which goes on for a conversation only while no other request of its scope waits.)
        bool everyones = _tree.Caps.EndState == EndStateSupport.None && _tree.Caps.Pages != PageSupport.None && ConversationsShare;
        ScopeId scope = sequence.CacheScope is null ? ScopeId.NewFresh() : everyones ? s_everyone : ScopeOf(sequence.CacheScope);
        int scopeIx = _tree.InternScope(scope, sequence.CacheScope is null ? ScopeKind.Unscoped : everyones ? ScopeKind.Shared : ScopeKind.Session);
        var key = RadixKeyBuilder.BuildPrompt(sequence.PromptTokens, spans, _tree.KeyPool);
        _requests.Add(sequence, new RequestKey(key, scopeIx, spans));
        _tree.NoteRequests(scopeIx, 1, 0);
        _tree.Scopes[scopeIx].Ended = false;
        _tree.Scopes[scopeIx].IsSpoken = sequence.IsLive;
        NoteInFlight(_requests.Count);
    }

    internal KeyRope GetKey(SequenceState sequence)
    {
        EnsureRequest(sequence);
        KeyRope key = _requests[sequence].Key;
        if (sequence.StepDriver != null)
        {
            KeyDrivenOutput(sequence);
            return key;
        }
        for (int i = key.Length; i < sequence.NumTotalTokens; i++)
            key.Append(KeyElem.Text(sequence.TokenAt(i)), _tree.KeyPool);
        return key;
    }

    /// <summary>
    /// A driven request's output (an LFM3-Omni spoken reply) is keyed as the later prompt that carries the reply back keys
    /// it: each run of the rows it decoded is a media span named by their content (<see cref="IOutputMediaDriver"/>),
    /// added to the request's spans, so the next turn matches its end state through the reply. Keyed only as far as the
    /// output is settled (a run of rows still open is not), so the key may end before the output does; a driver that does
    /// not name its rows keys nothing past the prompt, and the request is then never retained.
    /// </summary>
    private void KeyDrivenOutput(SequenceState sequence)
    {
        RequestKey request = _requests[sequence];
        KeyRope key = request.Key;
        int promptCount = sequence.PromptTokens.Count;
        if (sequence.StepDriver is not IOutputMediaDriver media || key.Length >= sequence.NumTotalTokens) return;
        bool complete = sequence.Status is SequenceStatus.FinishedStopped or SequenceStatus.FinishedLengthCapped
            or SequenceStatus.FinishedAborted;
        IReadOnlyList<PromptMediaSpan>? spans = media.OutputMediaSpans(sequence.OutputTokens, promptCount, complete,
            out int keyedOutput);
        if (spans is null) return;
        int end = promptCount + Math.Clamp(keyedOutput, 0, sequence.OutputTokens.Count);
        if (end <= key.Length) return;
        var added = new List<MediaSpanRecord>();
        foreach (PromptMediaSpan span in spans)
        {
            if (span.Start < key.Length || span.End > end) continue;
            if (span.Start < promptCount || span.End <= span.Start
                || (added.Count > 0 && span.Start < added[^1].End))
                throw new InvalidOperationException(
                    $"Request {sequence.RequestId}'s driver named output media span [{span.Start}, {span.End}) that is not "
                    + $"inside its output [{promptCount}, {sequence.NumTotalTokens}) in order.");
            added.Add(MediaSpanRecord.FromContentId(span.Start, span.End, span.ContentId));
        }
        int next = 0;
        for (int i = key.Length; i < end; i++)
        {
            while (next < added.Count && added[next].End <= i) next++;
            key.Append(next < added.Count && added[next].Start <= i ? KeyElem.Media(added[next].Id)
                : KeyElem.Text(sequence.TokenAt(i)), _tree.KeyPool);
        }
        if (added.Count > 0)
        {
            var all = new MediaSpanRecord[request.Spans.Length + added.Count];
            request.Spans.CopyTo(all, 0);
            added.CopyTo(all, request.Spans.Length);
            _requests[sequence] = request with { Spans = all };
        }
    }

    internal int GetScope(SequenceState sequence) { EnsureRequest(sequence); return _requests[sequence].Scope; }
    internal MediaSpanRecord[] GetSpans(SequenceState sequence) { EnsureRequest(sequence); return _requests[sequence].Spans; }

    /// <param name="promptEnd">Match up to the prompt's very end, which only a checkpoint that kept the
    /// prompt's last logits serves (<see cref="TryPlanPromptEnd"/>).</param>
    internal MatchRequest BuildRequest(SequenceState sequence, ExpectedRoute route, bool promptEnd = false)
    {
        KeyRope key = GetKey(sequence);
        // At least one prompt token is always forwarded, for the logits (K6), unless a checkpoint kept them.
        // A family may need more: DeepSeek V4.1 records the rewind checkpoint its next thinking turn depends
        // on only at the end of a MULTI-token forward, so a regenerate that forwarded a single token left none behind.
        int limit = promptEnd ? sequence.PromptTokens.Count
            : sequence.PromptTokens.Count - Math.Max(1, _tree.Caps.MinTailPrefillTokens);
        if (sequence.CacheBreakpoints is not null) limit = Math.Min(limit, sequence.CacheBreakpointLimit);
        // (Once: a state that goes further, of a conversation that began today, says nothing of where tomorrow's part from it.)
        if (AwaitsItsFile(sequence)) limit = Math.Min(limit, sequence.SavedPrefixTokens);
        // Some vision encoders require the original prefill boundary to preserve positions.
        if (!_model.CanPrefillMediaAfterReusedPrefix(sequence.PromptTokens.Count) && sequence.MediaSpans.Count > 0)
            limit = Math.Min(limit, CheckpointsSupported ? sequence.SharedPrefixTokens : 0);
        return new MatchRequest(key, sequence.PromptTokens.Count, GetScope(sequence), sequence.SharedPrefixTokens,
            Math.Max(0, limit), GetSpans(sequence), route, PrimaryAvailable, promptEnd, ConversationsShare, sequence.KeptPrefixTokens);
    }

    /// <summary>The admission plan of the model's requests under <paramref name="options"/> (the executor's step plans run
    /// under it: <see cref="ExecutionPlanner.PlanAdmission"/>).</summary>
    private AdmissionPlan Admission(ExecutionOptions options)
        => ExecutionPlanner.PlanAdmission(ExecutionCapabilities.ForAdmission(_model), options);

    /// <summary>The route a request's reused state is read on: its slot or holder, or the primary cache.</summary>
    private ExpectedRoute PredictRoute()
        => Admission(_options()).Route == AdmissionRoute.Slots ? ExpectedRoute.PerSequenceFused : ExpectedRoute.Primary;

    /// <summary>Whether the model holds state for <paramref name="requestId"/> in its own store (a unified model's slot, a
    /// legacy model's per-request holder).</summary>
    private bool HoldsRequestState(string requestId)
        => _model is ISequenceStateStore store ? store.HasSequenceState(requestId)
            : _model is IBatchedPagedModel holder && holder.HasFusedSequenceCache(requestId);

    internal int ComputeReusablePrefix(SequenceState sequence)
    {
        Drain();
        int length = PlanReusablePrefix(sequence);
        // A request is planned before the machine's shortage of memory is relieved, and again after something went: what it
        // continues from stays. Relieved first, the oldest states went, and among conversations that take turns the oldest is the
        // next one's.
        return RelieveHostMemoryDeficit(_plan) ? PlanReusablePrefix(sequence) : length;
    }

    private int PlanReusablePrefix(SequenceState sequence)
    {
        RequiresSoleAdmission = false;
        LastSource = null;
        sequence.BranchBoundary = 0;
        TryRestoreCheckpoint(sequence);
        if (TryPlanPromptEnd(sequence, _plan))
        {
            LastBlockedByScope = _plan.BlockedByScope;
            LastDeclineReason = null;
            return _plan.Length;
        }
        // One admission plan for the whole decision (the options and capabilities of this moment).
        AdmissionPlan admission = Admission(_options());
        ExpectedRoute route = admission.Route == AdmissionRoute.Slots ? ExpectedRoute.PerSequenceFused : ExpectedRoute.Primary;
        var request = BuildRequest(sequence, route);
        _tree.Plan(request, _plan);
        if (request.Route == ExpectedRoute.Primary
            && _plan.Mode is MaterializeMode.CloneEndState or MaterializeMode.DonateEndState
                or MaterializeMode.ConvertPrimaryThenClone)
            _plan.Reset();
        if (!_plan.HasReuse && route == ExpectedRoute.Primary && admission.ReplansOnBatchedPaged(sequence.MediaSpans.Count > 0))
        {
            request = BuildRequest(sequence, ExpectedRoute.BatchedPaged);
            _tree.Plan(request, _plan);
        }
        // A holder is read by the per-request route only; a paged end state by the batched route only.
        if (route != ExpectedRoute.PerSequenceFused
            && _plan.Mode is MaterializeMode.CloneEndState or MaterializeMode.DonateEndState
                or MaterializeMode.ConvertPrimaryThenClone
            && !(request.Route == ExpectedRoute.BatchedPaged && IsPagedEndState(_plan)))
            _plan.Reset();
        LastBlockedByScope = _plan.BlockedByScope;
        LastDeclineReason = _plan.HasReuse ? null
            : DescribeDecline(_plan, request.PublicBoundary, _tree.Caps.RewindCapTokens);
        if (ReleaseDebug && !_plan.HasReuse)
            _logger.LogInformation("[prefix-plan] {EngineRequestId} {Plan} route={Route} candidates={Candidates} blockedByScope={Blocked} nodes={Nodes} scoped={Scoped} public={Public} primary={Primary} decline={Decline}",
                sequence.RequestId, _plan.ToString(), request.Route, _plan.CandidateCount, _plan.BlockedByScope, _tree.NodeCount,
                _tree.ScopedEndStateCount, _tree.PublicEndStateCount, _tree.PrimaryResidentCount,
                $"{_plan.EndStateDecline}/{_plan.PrimaryDecline}/{_plan.TruncationDecline}/{_plan.PageDecline}");
        // The executor never continues the live cache for a request with explicit cache breakpoints
        // (BatchExecutor.EnsureOwnership), so do not promise it one: admission announced the reuse and
        // execution took it back.
        if (_plan.Mode == MaterializeMode.KeepPrimary && sequence.CacheBreakpoints is not null)
        {
            _plan.Reset();
            LastDeclineReason = "the live cache is not continued for a request with explicit cache breakpoints";
        }
        sequence.BranchBoundary = BranchToKeep(sequence, _plan);
        return _plan.Length;
    }

    /// <summary>
    /// Where <paramref name="sequence"/>, looked up as <paramref name="plan"/>, keeps a state because its prompt leaves what was computed
    /// before it there. A state that resumes only where it was saved is of no use to a text two prompts have in common (a document with
    /// another question, a conversation whose last message was edited) unless one was saved at the end of that text: the first two
    /// compute it, those after them start behind it. 0 where <paramref name="sequence"/> starts nearly there, and inside its public
    /// prefix, where <see cref="SequenceState.LearnPublicBoundary"/> does the same.
    /// </summary>
    private int BranchToKeep(SequenceState sequence, MatchPlan plan)
        => plan.BranchPosition > sequence.SharedPrefixTokens && plan.BranchPosition >= _tree.Caps.MinRetainTokens
            && plan.BranchPosition - Math.Max(plan.Length, sequence.SharedPrefixTokens)
                >= Math.Max(SequenceState.MinRelatedPrefixTokens, _promptTailCheckpointMinTokens)
            && KeepsPrivateCheckpoints(sequence) && KeepsMoreThanAConversationLeaves
            ? plan.BranchPosition : 0;

    /// <summary>A conversation leaves up to three states behind (where its prompt parted from others, at its prompt's end and at its
    /// reply's). With room for no more in the whole cache, the first of them would be gone before anyone could read it.</summary>
    private bool KeepsMoreThanAConversationLeaves => _tree.Options.ScopedEndStateLeavesMax is 0 or > 3;

    /// <summary>
    /// Whether a checkpoint at the very end of <paramref name="sequence"/>'s prompt keeps the prompt's
    /// last logits (<see cref="EndStatePayload.PromptLogits"/>). A recurrent cache cannot rewind, so a
    /// state saved at the complete prompt serves the same prompt again only with the row the first
    /// token is drawn from; with it, the prompt takes its automatic checkpoint after its last step
    /// instead of one token short of it (which split every prompt's last step in two: a whole extra
    /// weight pass). Not for a family that must forward more than the last token on a reuse
    /// (<see cref="PrefixCacheCapabilities.MinTailPrefillTokens"/>), a prompt with media (its boundaries
    /// stay before its spans and its tail), an explicit cache policy, or a route that cannot resume a
    /// holder: those keep the checkpoint before the tail.
    /// </summary>
    private bool PromptEndKeepsLogits(SequenceState sequence)
        => _tree.Caps.Truncation == TruncationKind.None && _tree.Caps.MinTailPrefillTokens <= 1
           && sequence.MediaSpans.Count == 0 && sequence.CacheBreakpoints is null
           && PredictRoute() == ExpectedRoute.PerSequenceFused;

    /// <summary>
    /// Plans <paramref name="sequence"/> from a checkpoint at its prompt's very end that kept the
    /// prompt's last logits: the same prompt sent again resumes there with nothing to prefill, its
    /// first token drawn from those logits (<see cref="TryAdopt"/> hands them to the sequence). False,
    /// with the plan reset, when there is none to use; the prompt is then planned as any other.
    /// </summary>
    private bool TryPlanPromptEnd(SequenceState sequence, MatchPlan plan)
    {
        // A driven request (speech output) may need the prompt's last final hidden row, which no checkpoint keeps.
        if (!CheckpointsSupported || sequence.CacheScope is null || sequence.OutputTokens.Count != 0
            || !PromptEndKeepsLogits(sequence) || sequence.StepDriver != null)
            return false;
        _tree.Plan(BuildRequest(sequence, ExpectedRoute.PerSequenceFused, promptEnd: true), plan);
        if (plan.Kind == CandidateKind.EndState && plan.Length == sequence.PromptTokens.Count
            && plan.Mode is MaterializeMode.CloneEndState or MaterializeMode.DonateEndState
            && plan.PayloadNode?.EndState?.PromptLogits is not null && !IsPagedEndState(plan))
            return true;
        plan.Reset();
        return false;
    }

    /// <summary>The first specific reason a plan reused nothing: a rewind of the cached conversation, then
    /// the live cache, a retained state, pages. Sources that were simply absent or lost to a longer one say
    /// nothing. Before it existed the log said only "0/N tokens", which is all a user saw when every
    /// DeepSeek V4.1 thinking turn re-prefilled its whole prompt.
    /// <para>
    /// A prompt that leaves every cached prefix INSIDE its own shared prefix is reported as
    /// that, first: the part every conversation is meant to share is not the same as the
    /// cached one's, and no source could have helped. Live, an attachment's name in a tool
    /// declaration did exactly this -- and the line said "no resumable radix prefix" on
    /// Qwen3.8 27B, and on Gemma 4 E2B blamed "a media span, a breakpoint or the rewind
    /// cap" when no media span was involved. A clamp names the flags that cut THAT source
    /// (<see cref="MatchPlan.TruncationClamps"/> and its siblings), never another's.
    /// </para></summary>
    internal static string? DescribeDecline(MatchPlan plan, int publicBoundary, int rewindCapTokens)
    {
        if (plan.Structural > 0 && plan.Structural < publicBoundary)
            return $"the prompt leaves every cached prefix at token {plan.Structural}, "
                + $"inside its {publicBoundary}-token shared prefix";
        return Describe("rewinding the cached conversation", plan.TruncationDecline, plan.TruncationClamps, rewindCapTokens)
           ?? Describe("the live cache", plan.PrimaryDecline, plan.PrimaryClamps, rewindCapTokens)
           ?? Describe("the retained state", plan.EndStateDecline, plan.EndStateClamps, rewindCapTokens)
           ?? Describe("the cached pages", plan.PageDecline, plan.PageClamps, rewindCapTokens);
    }

    /// <summary>Clamp flags, in words; "a clamp" only for a cut no flag records (a family's
    /// own truncation rule, a page without recurrent state at its end).</summary>
    internal static string ClampWords(ClampReasons clamps, int rewindCapTokens)
    {
        var parts = new List<string>(2);
        if ((clamps & ClampReasons.RewindCap) != 0) parts.Add($"the {rewindCapTokens}-token rewind cap");
        if ((clamps & ClampReasons.MediaAcrossSpan) != 0) parts.Add("a media span this family cannot continue past");
        if ((clamps & ClampReasons.Media) != 0) parts.Add("a media span");
        if ((clamps & ClampReasons.Breakpoint) != 0) parts.Add("an explicit cache breakpoint");
        if ((clamps & ClampReasons.LeaveOne) != 0) parts.Add("the last prompt token, which is always forwarded");
        if ((clamps & ClampReasons.Window) != 0) parts.Add("the page window");
        if ((clamps & ClampReasons.Granularity) != 0) parts.Add("the rewind granularity");
        if ((clamps & ClampReasons.MmThreshold) != 0) parts.Add("the media reuse threshold");
        if ((clamps & ClampReasons.CloneCost) != 0) parts.Add("the minimum clone length");
        return parts.Count == 0 ? "a clamp" : string.Join(" and ", parts);
    }

    private static string? Describe(string source, SourceDecline decline, ClampReasons clamps, int rewindCapTokens)
    {
        string? why = decline switch
        {
            SourceDecline.NotPermitted => "belongs to another conversation",
            SourceDecline.Clamped => "is cut short by " + ClampWords(clamps, rewindCapTokens),
            SourceDecline.PrimaryBusy => "is busy with other requests",
            SourceDecline.PrimaryClaimed => "is already claimed this step",
            SourceDecline.ModelRefused => "is declined by the model",
            SourceDecline.DonateOnlyShared => "would give up a state kept for later requests",
            SourceDecline.RouteUnreadable => "is unreadable on this request's route",
            SourceDecline.CloneCost => "is too short to clone",
            SourceDecline.MmThreshold => "is below the media reuse threshold",
            _ => null,
        };
        return why == null ? null : $"{source} {why}";
    }

    /// <summary>A new request can wait for a longer exact public checkpoint that this step's
    /// producer is still computing. This is only a scheduling hint: admission must
    /// subsequently match and materialize the published payload through the tree.</summary>
    internal bool CanSharePendingPublicCheckpoint(SequenceState sequence, SequenceState producer, int reusableLength = 0)
    {
        if (!CheckpointsSupported || PredictRoute() != ExpectedRoute.PerSequenceFused
            || sequence.FirstScheduledAt is not null || sequence.NumComputedTokens != 0
            || sequence.PrefixCacheReusedTokens != 0 || ReferenceEquals(sequence, producer)
            || producer.Status != SequenceStatus.Running)
            return false;

        if (PublicCheckpointsEnabled && sequence.SharedPrefixTokens > 0)
            foreach (int length in producer.PublicCheckpointBoundaries)
            {
                if (length <= reusableLength || length <= producer.NumComputedTokens
                    || length > sequence.SharedPrefixTokens || !producer.IsPublicCheckpointBoundary(length)) continue;
                if (HaveInCommon(sequence, producer, length)) return true;
            }
        if (PendingKeptPrefix(sequence, producer, producer.NumComputedTokens, reusableLength) > 0) return true;
        if (MayReadPrivateStatesOf(sequence, producer))
            foreach (int length in PrivateCheckpointBoundaries(producer))
                if (length > reusableLength && length > producer.NumComputedTokens && length < sequence.PromptTokens.Count
                    && HaveInCommon(sequence, producer, length)) return true;
        return false;
    }

    /// <summary>
    /// Where the requests go together that one caller starts from the same place (<see cref="SequenceState.KeptPrefixTokens"/>), or that go on from what
    /// it has had read ahead: <paramref name="producer"/> computes the way there, and leaves its state for <paramref name="sequence"/>. 0 where it does
    /// not, or has not begun and is outranked by the second: that goes first then, and leaves its state for the other.
    /// </summary>
    /// <param name="start">How many leading tokens the producer has computed or finds in the cache.</param>
    /// <param name="reusable">How many of the second's the cache serves.</param>
    private int PendingKeptPrefix(SequenceState sequence, SequenceState producer, int start, int reusable)
    {
        int kept = producer.KeptPrefixTokens;
        if (kept <= Math.Max(start, reusable) || kept >= sequence.PromptTokens.Count || sequence.CacheScope is null
            || !string.Equals(sequence.CacheScope, producer.CacheScope, StringComparison.Ordinal)
            || producer.CacheBreakpoints is { } breakpoints && !breakpoints.Contains(kept)
            || (producer.FirstScheduledAt is null ? kept - start < producer.LeastKeptTokens : !producer.KeepsPrefix)) return 0;
        bool goesFirst = sequence.Priority > producer.Priority && (producer.FirstScheduledAt is null || start < reusable);
        return !goesFirst && HaveInCommon(sequence, producer, kept) ? kept : 0;
    }

    /// <summary>Whether <paramref name="sequence"/> could start from a state <paramref name="producer"/> keeps past its public prefix:
    /// both belong to one conversation (two branches of an agent's), or conversations share.</summary>
    private bool MayReadPrivateStatesOf(SequenceState sequence, SequenceState producer)
        => sequence.CacheScope is not null && sequence.CacheBreakpoints is null && KeepsPrivateCheckpoints(producer)
           && (ConversationsShare || string.Equals(sequence.CacheScope, producer.CacheScope, StringComparison.Ordinal));

    /// <summary>Whether a request can start from the checkpoint of a public prefix that another one is still computing.</summary>
    internal bool SharesPendingPrefixes => PublicCheckpointsEnabled && CheckpointsSupported && PredictRoute() == ExpectedRoute.PerSequenceFused;

    private readonly MatchPlan _estimatePlan = new();

    /// <summary>How many leading tokens of a waiting request's prompt the tree could serve now, on the route it would take. Only a
    /// look, for the order prompts are taken in: no file is read, no memory relieved, and the plan admission acts on
    /// (<see cref="ComputeReusablePrefix"/>) stays. <paramref name="primaryAvailable"/>: the model's primary cache is on offer.
    /// Matched again only once the tree has changed.</summary>
    internal int EstimateReusablePrefix(SequenceState sequence, bool primaryAvailable)
    {
        Drain();
        EnsureRequest(sequence);
        RequestKey known = _requests[sequence];
        if (known.EstimateVersion == _tree.Version && known.EstimatePrimary == primaryAvailable) return known.Estimate;
        bool primary = PrimaryAvailable;
        PrimaryAvailable = primaryAvailable;
        int length;
        try
        {
            // (In PlanReusablePrefix's order. The same prompt sent again resumes at its very end: looked for only before its last
            // token, it counted for the whole prompt, and shorter ones went before it.)
            if (TryPlanPromptEnd(sequence, _estimatePlan)) length = _estimatePlan.Length;
            else
            {
                ExpectedRoute route = PredictRoute();
                _tree.Plan(BuildRequest(sequence, route), _estimatePlan);
                // (The primary route reads no retained state, as there.)
                length = !_estimatePlan.HasReuse || (route == ExpectedRoute.Primary && _estimatePlan.Mode
                    is MaterializeMode.CloneEndState or MaterializeMode.DonateEndState or MaterializeMode.ConvertPrimaryThenClone)
                    ? 0 : _estimatePlan.Length;
            }
        }
        finally
        {
            PrimaryAvailable = primary;
            _estimatePlan.Reset();
        }
        _requests[sequence] = _requests[sequence] with { Estimate = length, EstimateVersion = _tree.Version, EstimatePrimary = primaryAvailable };
        return length;
    }

    /// <summary>
    /// The prefix that <paramref name="producer"/>, which runs or is admitted ahead of <paramref name="sequence"/>, computes
    /// for both of them in time for the second to start from its checkpoint (<see cref="SharesPendingPrefixes"/>); 0 where there is
    /// none. Either the longest boundary of the producer's that both prompts have in common or, where they agree for at least
    /// <see cref="SequenceState.MinRelatedPrefixTokens"/> tokens more, a boundary there, which the producer has yet to learn
    /// (<see cref="SequenceState.LearnPublicBoundary"/>, <see cref="SequenceState.LearnPrivateBoundary"/>):
    /// <paramref name="sequence"/>'s whole public prefix, or a multiple of <see cref="SequenceState.RelatedPrefixStep"/>. Of their
    /// public prefixes, or of the whole prompts where the second may read the first's own states. Or where one caller's requests go
    /// together (<see cref="PendingKeptPrefix"/>).
    /// </summary>
    /// <param name="start">How many leading tokens the producer has computed or finds in the cache.</param>
    /// <param name="reusable">How many leading tokens of <paramref name="sequence"/> the cache serves.</param>
    internal int PendingSharedPrefix(SequenceState sequence, SequenceState producer, Func<SequenceState, int> start, Func<SequenceState, int> reusable)
    {
        if (sequence.FirstScheduledAt is not null || sequence.NumComputedTokens != 0 || sequence.PrefixCacheReusedTokens != 0)
            return 0;
        int from = start(producer), have = reusable(sequence);
        if (PendingKeptPrefix(sequence, producer, from, have) is > 0 and var kept) return kept;
        bool whole = MayReadPrivateStatesOf(sequence, producer);
        int common = whole ? Math.Min(sequence.PromptTokens.Count, producer.PromptTokens.Count) - Math.Max(1, _tree.Caps.MinTailPrefillTokens)
            : Math.Min(sequence.SharedPrefixTokens, producer.SharedPrefixTokens);
        // (No boundary past a picture is looked for: HaveInCommon says when one there is the same.)
        foreach (MediaSpanRecord span in GetSpans(sequence)) common = Math.Min(common, span.Start);
        if (common <= producer.NumComputedTokens) return 0;
        common = KeyCompare.CommonPrefixLength(GetKey(sequence), GetKey(producer), common);

        int declared = 0;
        foreach (int length in producer.PublicCheckpointBoundaries)
            if (length <= common && producer.IsPublicCheckpointBoundary(length)) declared = length;
        if (whole)
            foreach (int length in PrivateCheckpointBoundaries(producer))
                if (length <= common) declared = Math.Max(declared, length);
        int further = producer.CacheBreakpoints is not null ? 0
            : common == sequence.SharedPrefixTokens ? common : common - common % SequenceState.RelatedPrefixStep;
        if (Math.Max(declared, further) <= producer.NumComputedTokens) return 0;

        int pending = further - Math.Max(declared, have) >= SequenceState.MinRelatedPrefixTokens && have <= from ? further : declared;
        // (What the producer keeps as public serves a request of another conversation only as far as that one's own public prefix goes.)
        if (pending <= producer.SharedPrefixTokens && !ConversationsShare) pending = Math.Min(pending, sequence.SharedPrefixTokens);
        return pending > Math.Max(from, have) && HaveInCommon(sequence, producer, pending) ? pending : 0;
    }

    /// <summary>Whether the two prompts are the same up to <paramref name="length"/>, their pictures and sounds too, and
    /// <paramref name="sequence"/> could start there.</summary>
    private bool HaveInCommon(SequenceState sequence, SequenceState producer, int length)
    {
        var request = BuildRequest(sequence, ExpectedRoute.PerSequenceFused);
        if (_tree.Rules.ClampLength(length, request) != length) return false;
        KeyRope source = GetKey(producer);
        for (int offset = 0; offset < length;)
        {
            ReadOnlySpan<long> part = request.Key.Segment(offset, length - offset);
            if (!part.SequenceEqual(source.Segment(offset, part.Length))) return false;
            offset += part.Length;
        }

        // Media key elements are abbreviated hashes. Compare full identities and
        // span boundaries as well; equal placeholder tokens alone are insufficient.
        MediaSpanRecord[] producerSpans = GetSpans(producer);
        int index = 0;
        foreach (MediaSpanRecord span in request.Spans)
        {
            if (span.Start >= length) break;
            if (span.End > length || index >= producerSpans.Length || producerSpans[index] != span)
                return false;
            index++;
        }
        return index >= producerSpans.Length || producerSpans[index].Start >= length;
    }

    internal bool TryAdopt(SequenceState sequence, int length, Action<SequenceState, int> pendingTruncation)
    {
        LastAdoptDeclinedByModel = false;
        if (length <= 0 || sequence.BlockTable.NumBlocks != 0 || ComputeReusablePrefix(sequence) != length)
            return false;
        LockReceipt receipt = _tree.Acquire(_plan);
        try
        {
            if (_plan.PayloadNode is { ScopeIx: not 0 } source && source.ScopeIx != GetScope(sequence)) _tree.NoteServesOthers(source);
            if (_plan.Kind == CandidateKind.Pages)
            {
                if (!TryAdoptPages(sequence, _plan, receipt)) return false;
                LastSource = "radix pages";
                return true;
            }
            RadixNode node = _plan.PayloadNode!;
            EndStatePayload payload = node.EndState!;
            if (_pagedEndStates.ContainsKey(payload.Key)) return TryAdoptPagedEndState(sequence, node, payload, length);
            int count = (int)(((long)length + _pool.BlockSize - 1) / _pool.BlockSize);
            // A clone whose K/V the model shares with the payload shares the full blocks of a
            // running request that cloned the same payload (see PrefixCacheCoordinator.SharedClones).
            bool sharesKv = _tree.Caps.ClonesShareKv && _plan.Mode == MaterializeMode.CloneEndState;
            KvBlock[] shared = sharesKv ? FindCloneSharer(payload.Key, sequence, length / _pool.BlockSize) : Array.Empty<KvBlock>();
            sequence.BlockTable.EnsureBlockCapacity(count);
            EnsureFreePages(count - shared.Length);
            KvBlock[]? blocks = _pool.AllocateNew(count - shared.Length);
            if (blocks is null)
            {
                LastDeclineReason = $"the block pool has no {count - shared.Length} free blocks for the {length}-token prefix";
                return false;
            }
            bool transferred = false;
            try
            {
                bool primary = _plan.Mode == MaterializeMode.KeepPrimary;
                if (primary)
                {
                    RequiresSoleAdmission = true;
                    sequence.UsesLiveCacheContinuation = true;
                    _tree.DetachEndState(node, ReleaseReason.Rollback, enqueue: false);
                    _primaryKey = null;
                }
                else
                {
                    bool donate = _plan.Mode == MaterializeMode.DonateEndState;
                    if (!donate && _plan.Mode != MaterializeMode.CloneEndState) return false;
                    int reservation = donate ? 0 : _cacheModel.ResolveCloneReservationTokens(payload.Key, length,
                        BatchExecutor.ResolvePrefillReservation(sequence.PromptTokens.Count, sequence.MaxNewTokens,
                            _model.MaxContextLength, BatchExecutor.GenerationReserveCap(sequence, _options().KvGenerationReserveMax)));
                    if (!donate && !ReserveClone(payload.Key, length, reservation)) return false;
                    var materialize = new MaterializeRequest(donate ? MaterializeOp.Donate : MaterializeOp.Clone,
                        payload.Key, sequence.RequestId, payload.Footprint.Tokens, length, reservation,
                        ConsumableSharers(payload.Key, sequence), EndsPrompt: length == sequence.PromptTokens.Count);
                    if (!_cacheModel.TryMaterialize(materialize))
                    {
                        LastDeclineReason = $"the model declined to {(donate ? "donate" : "clone")} the {length}-token end state";
                        // A donation the model declined for want of memory waits too (a checkpoint over rows another
                        // request holds, which only a copy serves).
                        LastAdoptDeclinedByModel = !donate || _cacheModel.LastMaterializeWantedRoom;
                        return false;
                    }
                    // The clone already took this request's fitted reservation.
                    // Re-fitting at its first prefill can undo a memory clamp and
                    // recreate the immediate allocate/copy cycle this avoids.
                    if (!donate && reservation > 0) sequence.PrefillReservationTaken = true;
                    if (donate) _tree.DetachEndState(node, ReleaseReason.Rollback, enqueue: false);
                    else if (_unsaved.Find(checkpoint => checkpoint.Key == payload.Key) is { } unsaved) unsaved.Reused = true;
                    sequence.HoldsDonatedState = donate;
                    if (length < payload.Footprint.Tokens) pendingTruncation(sequence, length);
                }
                foreach (KvBlock block in shared)
                {
                    _pool.Touch(block);
                    sequence.BlockTable.AppendBlock(block);
                }
                foreach (KvBlock block in blocks) sequence.BlockTable.AppendBlock(block);
                if (sharesKv) RecordCloneSharer(payload.Key, sequence, length / _pool.BlockSize);
                sequence.SetComputedTokensForPrefixAdoption(length);
                sequence.PrefixCacheReusedTokens = length;
                // Resumed at the prompt's end (TryPlanPromptEnd): the first token is drawn from the logits the
                // checkpoint kept, as from the row a prefill would compute. A copy: sampling rewrites them in place.
                if (length == sequence.PromptTokens.Count && payload.PromptLogits is { } promptLogits)
                    sequence.LastLogits = (float[])promptLogits.Clone();
                sequence.PrefixCheckpointTaken = length >= sequence.SharedPrefixTokens && sequence.SharedPrefixTokens > 0;
                transferred = true;
                LastSource = primary ? "radix primary cache" : "radix end state";
                return true;
            }
            finally { if (!transferred) _pool.Free(blocks); }
        }
        finally { _tree.Release(ref receipt); Drain(); }
    }

    /// <summary>
    /// Of the payloads adopting <paramref name="payloadKey"/> would use up (<see cref="IPrefixCacheModel.RowSharers"/>: a
    /// shared checkpoint's rows held by its conversation's end state), those the request may consume: in its own
    /// conversation's scope (never another's, nor a public prefix), not locked by a running request, pinned or being
    /// donated. Null when there are none: the model then copies the checkpoint instead of taking the rows over.
    /// </summary>
    private IReadOnlyList<string>? ConsumableSharers(string payloadKey, SequenceState sequence)
    {
        if (_cacheModel.RowSharers(payloadKey) is not { Count: > 0 } sharers) return null;
        int scope = GetScope(sequence);
        if (scope == 0) return null;
        List<string>? consumable = null;
        foreach (string key in sharers)
            if (_tree.TryGetNodeByKey(key, out RadixNode node) && node.ScopeIx == scope && node.LockRef == 0
                && node.StateLockRef == 0 && node.PinRef == 0 && !node.IsDonationPending)
                (consumable ??= new List<string>()).Add(key);
        return consumable;
    }

    private bool ReserveClone(string key, int tokens, int requiredContextTokens)
    {
        ResourceVector bytes = _cacheModel.EstimateCloneBytes(key, tokens, requiredContextTokens);
        for (int i = 1; i < ResourceVector.ClassCount; i++)
        {
            var cls = (ResourceClass)i;
            long spare = _cacheModel.QuerySpareBytes(cls);
            if (spare >= 0 && bytes[cls] > spare)
            {
                _logger.LogInformation("Prefix cache: a clone needs {Needed} MiB of {Class} with {Spare} MiB spare; evicting cached payloads.",
                    bytes[cls] >> 20, cls, spare >> 20);
                if (!_tree.Evict(cls, bytes[cls] - spare, ReleaseReason.Pressure, EvictionTier.ScopeNewest))
                {
                    LastDeclineReason = $"a clone needs {bytes[cls] >> 20} MiB of {cls} but {spare >> 20} MiB is spare";
                    return false;
                }
            }
        }
        Drain();
        return true;
    }

    /// <summary>The private checkpoint a later retry or branch can actually resume.
    /// A non-rewindable recurrent state saved at the complete prompt serves the same
    /// prompt again only with the logits of its last row, so the checkpoint at the
    /// prompt's end keeps them (<see cref="PromptEndKeepsLogits"/>) and the prompt runs
    /// its last step whole. Where it cannot keep them, admission must leave a tail to
    /// produce logits: save before that tail, or before the newest image/audio span when
    /// it can change between agent steps. The latter also avoids copying the media's K/V
    /// only to discard it on the next screenshot. Public and explicit boundaries retain
    /// their existing meaning.</summary>
    internal int AutomaticCheckpointBoundary(SequenceState sequence)
    {
        if (!KeepsPrivateCheckpoints(sequence))
            return 0;
        int length = sequence.PromptTokens.Count;
        if (_tree.Caps.Truncation == TruncationKind.None && !PromptEndKeepsLogits(sequence))
        {
            length -= Math.Max(1, _tree.Caps.MinTailPrefillTokens);
            // Only the latest span needs a branch checkpoint when prior media
            // can be resumed; otherwise the first span bounds every cache hit.
            if (!_tree.Caps.ReuseAcrossMediaSpan && sequence.MediaSpans.Count > 0)
                length = Math.Min(length, sequence.MediaSpans[0].Start);
            else
                for (int i = sequence.MediaSpans.Count - 1; i >= 0; i--)
                    if (sequence.MediaSpans[i].Start <= length)
                    {
                        length = sequence.MediaSpans[i].Start;
                        break;
                    }
        }
        if (length <= sequence.SharedPrefixTokens || length < _tree.Caps.MinRetainTokens)
            return 0;
        // The checkpoint copies the request's whole state (and, before a tail, splits the
        // prompt's last forward in two: a whole extra weight pass, ~19 ms on a 27B target).
        // It only pays back when a later request repeats this
        // exact prompt AND the tokens it protects - those no other checkpoint already covers
        // (the public shared prefix, or what this request itself resumed from) - would be
        // expensive to recompute. A continuing conversation whose reply is rendered back
        // verbatim resumes from the retained end state instead (PromptTailCheckpointOptional:
        // no reasoning is stripped from history), so its short unprotected tail takes no
        // checkpoint; a reasoning reply's next turn diverges right here and keeps it, and
        // media prompts keep theirs (their spans are the expensive part to recompute).
        // Where the checkpoint at the prompt's end shares the request's rows (CheckpointsShareRows)
        // it costs neither: it keeps a fixed set of recurrent states, after the first token
        // (CapturesUnboundRequests). Skipped there, a retry or a branch inside the reply prefilled
        // the tail again over the whole context and copied the older checkpoint's rows, which the
        // next turn had written past: issue #383's one-token turn B left C 969 tokens to prefill
        // at 6.6K-69K, and a copy of a 47K-69K checkpoint when device memory was fullest.
        if (sequence.MediaSpans.Count == 0 && sequence.PromptTailCheckpointOptional
            && !(length == sequence.PromptTokens.Count && _cacheModel.CheckpointsShareRows))
        {
            int covered = Math.Max(sequence.SharedPrefixTokens, sequence.PrefixCacheReusedTokens);
            if (length - covered < _promptTailCheckpointMinTokens)
                return 0;
        }
        return length;
    }

    /// <summary><see cref="SchedulerConfig.PromptTailCheckpointMinTokens"/>.</summary>
    private readonly int _promptTailCheckpointMinTokens;

    /// <summary>The second automatic checkpoint of a prompt with media
    /// (<see cref="PrefixCacheCapabilities.CheckpointPromptTailWithMedia"/>): before the
    /// non-rewindable tail, past every span, when that lies beyond the first boundary. 0 when
    /// none.</summary>
    internal int PromptTailCheckpointBoundary(SequenceState sequence)
    {
        if (!_tree.Caps.CheckpointPromptTailWithMedia || !_tree.Caps.ReuseAcrossMediaSpan
            || _tree.Caps.Truncation != TruncationKind.None || sequence.MediaSpans.Count == 0)
            return 0;
        int first = AutomaticCheckpointBoundary(sequence);
        if (first <= 0)
            return 0;
        int length = sequence.PromptTokens.Count - Math.Max(1, _tree.Caps.MinTailPrefillTokens);
        return length > first ? length : 0;
    }

    /// <summary>Whether <paramref name="sequence"/> leaves states of its own past its public prefix.</summary>
    private bool KeepsPrivateCheckpoints(SequenceState sequence)
        => CheckpointsSupported && RetentionEnabled && sequence.CacheScope is not null && sequence.CacheBreakpoints is null;

    /// <summary>
    /// The checkpoint before a prompt's question (<see cref="SequenceState.QuestionTokens"/>), where conversations share their states and
    /// the one at the prompt's end does not go back that far (a recurrence goes back nowhere, a sliding window as far as its ring has
    /// rows to spare): the next one to ask about the same document starts there. Kept behind <see cref="MinSharedTextTokens"/> tokens
    /// nothing else covers; it costs a step of its own and a copy of the state. 0 for none. (Without it the second question computes the
    /// document once more and leaves a state for the third: <see cref="BranchToKeep"/>.)
    /// </summary>
    internal int QuestionCheckpointBoundary(SequenceState sequence)
    {
        if (sequence.QuestionTokens == 0 || !ConversationsShare || !KeepsPrivateCheckpoints(sequence) || !KeepsMoreThanAConversationLeaves)
            return 0;
        int length = sequence.PromptTokens.Count - (sequence.QuestionTokens is { } question ? question + QuestionJoinTokens : UnknownQuestionTokens);
        length -= length % SequenceState.RelatedPrefixStep;
        int covered = Math.Max(Math.Max(sequence.SharedPrefixTokens, sequence.PrefixCacheReusedTokens), sequence.BranchBoundary);
        if (sequence.AwaitedBoundaries is { Count: > 0 } awaited) covered = Math.Max(covered, awaited[^1]);
        if (length - covered < MinSharedTextTokens) return 0;
        if (_tree.Caps.Truncation != TruncationKind.None && _model.CanTruncateKVCache(sequence.PromptTokens.Count, length)) return 0;
        if (sequence.MediaSpans.Count == 0) return length;
        if (!_tree.Caps.ReuseAcrossMediaSpan || !_model.CanPrefillMediaAfterReusedPrefix(sequence.PromptTokens.Count)) return 0;
        foreach (PromptMediaSpan span in sequence.MediaSpans)
            if (span.Start < length && length < span.End) return 0;
        return length;
    }

    /// <summary>What a text must have to be kept for other conversations. Qwen4-35B-A3B computes so much in 0.65 s on an M5 Pro, where the
    /// step of its own that a state behind it takes adds 0.05 s to the first prompt.</summary>
    internal const int MinSharedTextTokens = 2048;

    /// <summary>A question's length where the caller cannot tell: most are shorter, and computing so much of a document again takes less
    /// than 0.1 s there.</summary>
    internal const int UnknownQuestionTokens = 256;

    /// <summary>The words around the place where a text and a question meet become other tokens with another question.</summary>
    private const int QuestionJoinTokens = 4;

    /// <summary>Where past its public prefix <paramref name="sequence"/> leaves states of its own while its prompt is computed, in no
    /// order: a step has to end at each of them.</summary>
    internal IEnumerable<int> PrivateCheckpointBoundaries(SequenceState sequence)
    {
        if (AutomaticCheckpointBoundary(sequence) is > 0 and var end) yield return end;
        if (PromptTailCheckpointBoundary(sequence) is > 0 and var tail) yield return tail;
        if (QuestionCheckpointBoundary(sequence) is > 0 and var question) yield return question;
        if (sequence.BranchBoundary > 0) yield return sequence.BranchBoundary;
        foreach (int awaited in sequence.AwaitedBoundaries) yield return awaited;
    }

    /// <summary>Whether the state <paramref name="sequence"/> keeps at <paramref name="length"/> is there for other prompts than its
    /// conversation's next one.</summary>
    private bool IsForOthers(SequenceState sequence, int length)
        => length == sequence.BranchBoundary || sequence.AwaitedBoundaries.Contains(length) || length == QuestionCheckpointBoundary(sequence);

    /// <summary>Prompt-end checkpoints waiting for the step after their prompt's (<see cref="CapturePending"/>): the
    /// sequence, its length then and its prompt's last logits as they were.</summary>
    private readonly List<(SequenceState Sequence, int Length, float[]? Logits)> _pendingPromptEnds = new();

    /// <summary>Tests: a prompt's automatic end checkpoint is captured in the step that finished the prompt.</summary>
    internal bool PromptEndCapturesDeferred { get; set; } = true;

    /// <summary>
    /// The automatic checkpoints at prompts' ends that <see cref="CaptureCheckpoint"/> left for after their first token:
    /// a checkpoint copies the request's slot (its caches' rows and its recurrent states), which on Qwen3.8-27B took 12-13 ms
    /// of a short prompt's time to first token and 25-35 ms of a 4K one's, where the copy needs only the state the prompt
    /// left - still the slot's until the request's next step. Called before every step's work, under the step's GPU lock;
    /// a request that has moved on since gets none. A request that leaves cleanly before its next step (aborted after its
    /// first token went out: a client gone, a stop of the chat layer's own) still leaves that state: its retained end state
    /// is it and keeps the prompt's logits, or the checkpoint is taken as it leaves (<see cref="RetainFinished"/>). One that
    /// fails or is preempted drops it (<see cref="DropPending"/>).
    /// </summary>
    internal void CapturePending()
    {
        if (_pendingPromptEnds.Count == 0) return;
        var pending = _pendingPromptEnds.ToArray();
        _pendingPromptEnds.Clear();
        foreach (var (sequence, length, logits) in pending)
            if (sequence.NumComputedTokens == length && _requests.ContainsKey(sequence))
                CaptureAt(sequence, length, publicBoundary: false, explicitBoundary: false, automaticBoundary: true, logits);
    }

    /// <summary>Forget <paramref name="sequence"/>'s waiting prompt-end checkpoint (it leaves the scheduler with no state to
    /// keep: failed, preempted, or already handled by <see cref="RetainFinished"/>).</summary>
    private void DropPending(SequenceState sequence)
    {
        if (_pendingPromptEnds.Count > 0) _pendingPromptEnds.RemoveAll(p => ReferenceEquals(p.Sequence, sequence));
    }

    /// <summary>Removes and returns <paramref name="sequence"/>'s waiting prompt-end checkpoint when its state is still the
    /// one the prompt left (nothing was forwarded since), else forgets it and returns null.</summary>
    private (int Length, float[]? Logits)? TakePending(SequenceState sequence)
    {
        (int Length, float[]? Logits)? found = null;
        for (int i = _pendingPromptEnds.Count - 1; i >= 0; i--)
        {
            var (pendingSequence, length, logits) = _pendingPromptEnds[i];
            if (!ReferenceEquals(pendingSequence, sequence)) continue;
            _pendingPromptEnds.RemoveAt(i);
            if (sequence.NumComputedTokens == length) found = (length, logits);
        }
        return found;
    }

    /// <param name="deferPromptEnd">The sequence's state is its own slot's (not the executor's live primary cache, whose
    /// owner may change before the next step), so its prompt-end copy may wait for <see cref="CapturePending"/>.</param>
    internal void CaptureCheckpoint(SequenceState sequence, bool deferPromptEnd = false)
    {
        if (!CheckpointsSupported) return;
        int length = sequence.NumComputedTokens;
        bool publicBoundary = sequence.IsPublicCheckpointBoundary(length);
        bool automaticBoundary = false, explicitBoundary = false;
        foreach (int boundary in PrivateCheckpointBoundaries(sequence)) automaticBoundary |= boundary == length;
        if (sequence.CacheBreakpoints is not null)
        {
            foreach (int boundary in sequence.CacheBreakpoints)
                if (boundary == length) { explicitBoundary = true; break; }
            if (!explicitBoundary) return;
        }
        if (length <= 0 || (!publicBoundary && !explicitBoundary && !automaticBoundary)) return;
        if (length <= sequence.SharedPrefixTokens ? !PublicCheckpointsEnabled : !RetentionEnabled) return;
        float[]? promptLogits = automaticBoundary && !publicBoundary ? PromptEndLogits(sequence, length) : null;
        // The prompt's end (its first token is next): the copy waits for the next step.
        if (deferPromptEnd && PromptEndCapturesDeferred && _cacheModel.CapturesUnboundRequests && automaticBoundary && !publicBoundary
            && !explicitBoundary
            && length == sequence.PromptTokens.Count)
        {
            _pendingPromptEnds.Add((sequence, length, promptLogits));
            return;
        }
        CaptureAt(sequence, length, publicBoundary, explicitBoundary, automaticBoundary, promptLogits);
    }

    private void CaptureAt(SequenceState sequence, int length, bool publicBoundary, bool explicitBoundary, bool automaticBoundary,
        float[]? promptLogits)
    {
        if (publicBoundary && length == sequence.SharedPrefixTokens) sequence.PrefixCheckpointTaken = true;
        Drain();
        KeyRope captureKey = GetKey(sequence);
        // A driven request's key ends where its output is not settled yet (KeyDrivenOutput).
        if (length > captureKey.Length) return;
        RadixNode node = _tree.Insert(captureKey, length, GetScope(sequence),
            publicBoundary ? length : sequence.SharedPrefixTokens,
            explicitBoundary ? NodeFlags.EndsAtBreakpoint
                : length == sequence.PromptTokens.Count ? NodeFlags.PromptEnd
                : IsForOthers(sequence, length) ? NodeFlags.ForOthers : NodeFlags.None,
            GetSpans(sequence));
        if (node.EndState is not null) return;
        string key = _tree.MintKey();
        // The new node holds no payload yet. Freeing room below can evict a payload in its subtree, and that
        // eviction cascades through every childless payload-less parent: it returned this node to the pool,
        // whose parent-less husk then read as the root at Publish ("End states attach to non-root nodes").
        // The path lock keeps it in the tree until it is published; the release collects it if it was not.
        LockReceipt guard = _tree.AcquirePath(node);
        bool published;
        PayloadFootprint footprint;
        try
        {
            // An automatic checkpoint may share the request's rows (states only); a public or explicit one is exported
            // to a file or kept past its request whole, so it keeps its own.
            bool shareRows = !publicBoundary && !explicitBoundary, servesOthers = shareRows && IsForOthers(sequence, length);
            bool captured = _cacheModel.TryCaptureCheckpoint(sequence.RequestId, key, shareRows, out footprint, servesOthers);
            if (!captured && !_cacheModel.MakesRoomForCaptures && ReleaseOldestScopedPayload())
                captured = _cacheModel.TryCaptureCheckpoint(sequence.RequestId, key, shareRows, out footprint, servesOthers);
            if (!captured) return;
            published = Publish(node, key, footprint, length, PayloadOrigin.CaptureCopy, promptLogits);
        }
        finally
        {
            _tree.Release(ref guard);
        }
        if (published && (sequence.IsLive ? length == sequence.SavedPrefixTokens : publicBoundary && !sequence.IsRelatedPrefix(length)))
            SaveCheckpoint(sequence, key, length, footprint);
        Trim();
    }

    /// <summary>A copy of the logits of <paramref name="sequence"/>'s last prompt row, for its automatic
    /// checkpoint at the prompt's end (<see cref="PromptEndKeepsLogits"/>), taken right after the step
    /// that computed them and before anything samples (and so rewrites) them. Null when the checkpoint
    /// is anywhere else or the step left no logits on the host; such a checkpoint still serves every
    /// longer prompt, only not this one again.</summary>
    private float[]? PromptEndLogits(SequenceState sequence, int length)
    {
        if (length != sequence.PromptTokens.Count || sequence.OutputTokens.Count != 0
            || sequence.LastLogits is not { Length: > 0 } logits || !PromptEndKeepsLogits(sequence))
            return null;
        return (float[])logits.Clone();
    }

    private static readonly bool ReleaseDebug = Environment.GetEnvironmentVariable("TS_PREFIX_RELEASE_DEBUG") == "1";

    internal bool RetainFinished(SequenceState sequence, bool primary)
    {
        // A prompt-end checkpoint still waiting for the request's next step (CapturePending): the request leaves right after
        // its prompt, so the state it leaves is the prompt's end. Its end state keeps the prompt's logits, so the same prompt
        // sent again resumes there with nothing to prefill; where no end state is retained, the checkpoint is taken now (the
        // releases run under the steps' GPU lock and the request's slot is still its own).
        (int Length, float[]? Logits)? promptEnd = TakePending(sequence);
        Drain();
        bool retained = RetainEndState(sequence, primary, promptEnd?.Logits, out bool served);
        if (promptEnd is { } pending && !served && !primary && _requests.ContainsKey(sequence))
        {
            if (ReleaseDebug)
                _logger.LogInformation("[prefix-retain] {EngineRequestId} left before its next step: its prompt-end checkpoint of {Length} is taken now",
                    sequence.RequestId, pending.Length);
            CaptureAt(sequence, pending.Length, publicBoundary: false, explicitBoundary: false, automaticBoundary: true, pending.Logits);
        }
        return retained;
    }

    /// <param name="promptLogits">The prompt's last logits, for an end state at the prompt's very end (the request forwarded
    /// nothing past it); null otherwise.</param>
    /// <param name="served">An end state now sits where the request ended: retained, registered as the primary, or there
    /// already.</param>
    private bool RetainEndState(SequenceState sequence, bool primary, float[]? promptLogits, out bool served)
    {
        served = false;
        int length = Math.Min(sequence.NumComputedTokens, sequence.NumTotalTokens);
        if (length < _tree.Caps.MinRetainTokens || sequence.CacheBreakpoints is not null) return false;
        KeyRope key = GetKey(sequence);
        // A driven request's output holds one placeholder token for each embedding row it decoded: it is retained only
        // when its driver keyed those rows by their content (KeyDrivenOutput), through all it computed.
        if (length > key.Length) return false;
        RadixNode node = _tree.Insert(key, length, GetScope(sequence), sequence.SharedPrefixTokens,
            NodeFlags.None, GetSpans(sequence));
        if (node.EndState is not null)
        {
            served = true;
            return false;
        }
        string payloadKey = _tree.MintKey();
        if (primary && _tree.Caps.DeferPrimaryConversion)
        {
            if (ReleaseDebug)
                _logger.LogInformation("[prefix-retain] {EngineRequestId} length={Length} registered as the primary", sequence.RequestId, length);
            RegisterPrimary(node, payloadKey, length);
            served = node.EndState is not null;
            return false; // The live primary still belongs to the executor, not a retained holder.
        }
        // As in CaptureCheckpoint: an eviction below this payload-less node would return it to the pool.
        LockReceipt guard = _tree.AcquirePath(node);
        try
        {
            bool retained = RetainFinishedLocked(sequence, primary, node, payloadKey, length, promptLogits);
            served = retained || node.EndState is not null;
            return retained;
        }
        finally
        {
            _tree.Release(ref guard);
        }
    }

    private bool RetainFinishedLocked(SequenceState sequence, bool primary, RadixNode node, string payloadKey, int length,
        float[]? promptLogits)
    {
        bool captured = RetentionEnabled && _tree.Caps.EndState != EndStateSupport.None
            && _cacheModel.TryCaptureDonate(sequence.RequestId, payloadKey, length, out _);
        if (!captured && RetentionEnabled && _tree.Caps.EndState != EndStateSupport.None
            && HoldsRequestState(sequence.RequestId)
            && ReleaseOldestScopedPayload())
            captured = _cacheModel.TryCaptureDonate(sequence.RequestId, payloadKey, length, out _);
        // A model may keep a copy of the request's holder (the CUDA executor's short slots): the log says which.
        bool copied = captured && _cacheModel is IPrefixCacheModelDiagnostics { LastRetentionCopied: true };
        PayloadOrigin origin = PayloadOrigin.Donation;
        bool conversionFailed = false;
        if (!captured && RetentionEnabled && primary && _tree.Caps.AdoptPrimaryOnDisplacement)
        {
            captured = _cacheModel.TryConvertPrimary(payloadKey, length, out _);
            if (!captured && ReleaseOldestScopedPayload())
                captured = _cacheModel.TryConvertPrimary(payloadKey, length, out _);
            origin = PayloadOrigin.PrimaryConversion;
            conversionFailed = !captured;
        }
        if (ReleaseDebug)
        {
            // Whether the end state keeps the last row's logits (it ends where its request's input did): a fixed phrase.
            string keepsLogits = promptLogits is null ? "" : " (the input's end, with its last logits)";
            _logger.LogInformation("[prefix-retain] {EngineRequestId} length={Length} primary={Primary} captured={Captured} origin={Origin}{Logits}",
                sequence.RequestId, length, primary, captured, copied ? "Copy" : origin.ToString(), keepsLogits);
        }
        if (captured)
        {
            bool published = Publish(node, payloadKey, _cacheModel.MeasureEndState(payloadKey), length, origin, promptLogits);
            Trim();
            return published;
        }
        // A conversion can fail AFTER adopting the primary: the holder adapter then releases what it
        // adopted, and DeepSeek V4.1 resets a released slot to position 0. Advertising that primary let an
        // exact continuation keep it (no rewind, so nothing asks the model) and decode from an empty cache.
        // Keep it only while the model still reports this sequence's length.
        if (conversionFailed && _cacheModel is IPrefixCacheModelDiagnostics diagnostics
            && diagnostics.PrimaryCacheLength != length)
        {
            InvalidatePrimary();
            _tree.CollectIfEmpty(node);
            return false;
        }
        if (primary && _tree.Caps.PrimaryResident)
            RegisterPrimary(node, payloadKey, length);
        else _tree.CollectIfEmpty(node);
        return false;
    }

    private void RegisterPrimary(RadixNode node, string payloadKey, int length)
    {
        InvalidatePrimary();
        var attached = _tree.AttachEndState(node, new EndStatePayload
        {
            Key = payloadKey, Kind = EndStateKind.PrimaryResident,
            Footprint = new PayloadFootprint(length, length, default, 0),
        });
        if (attached is AttachResult.Attached or AttachResult.Revived) _primaryKey = payloadKey;
        else _tree.CollectIfEmpty(node);
    }

    /// <param name="promptLogits">The prompt's last logits a checkpoint at its end keeps
    /// (<see cref="EndStatePayload.PromptLogits"/>), charged with the model's bytes; null for none.</param>
    private bool Publish(RadixNode node, string key, PayloadFootprint footprint, int length, PayloadOrigin origin,
        float[]? promptLogits = null)
    {
        if (footprint.Tokens != length)
        {
            _tree.Reclaim.Enqueue(key, ReleaseReason.Invalidated, footprint.Bytes);
            _tree.CollectIfEmpty(node);
            return false;
        }
        var result = _tree.AttachEndState(node, new EndStatePayload
        {
            Key = key, Kind = _tree.Caps.Class == FamilyClass.N ? EndStateKind.NativeSlot : EndStateKind.Holder,
            Origin = origin, DeviceDirty = origin != PayloadOrigin.CaptureCopy,
            Footprint = promptLogits is null ? footprint
                : footprint with { Bytes = footprint.Bytes + EndStatePayload.PromptLogitsBytes(promptLogits) },
            PromptLogits = promptLogits,
        });
        if (result == AttachResult.Refused)
        {
            _tree.Reclaim.Enqueue(key, ReleaseReason.Invalidated, footprint.Bytes);
            _tree.CollectIfEmpty(node);
        }
        return result is AttachResult.Attached or AttachResult.Revived;
    }

    private bool ReleaseOldestScopedPayload()
    {
        RadixNode? victim = null;
        foreach (string key in _tree.PayloadKeys)
        {
            if (!_tree.TryGetNodeByKey(key, out var node) || node.ScopeIx == 0
                || node.EndState!.Kind == EndStateKind.PrimaryResident
                || node.StateLockRef != 0 || node.PinRef != 0 || node.IsDonationPending) continue;
            if (victim is null || node.LastAccess < victim.LastAccess) victim = node;
        }
        if (victim is null) return false;
        _tree.DetachEndState(victim, ReleaseReason.Evicted);
        _tree.CollectIfEmpty(victim);
        Drain();
        return true;
    }

    internal void InvalidatePrimary()
    {
        if (_primaryKey is null) return;
        _tree.InvalidatePayload(_primaryKey);
        _primaryKey = null;
        RetireEmptyScopes();
    }

    /// <summary>Before execution overwrites an idle live primary, preserve it as a retained holder if
    /// the family opted into deferred conversion. An exact continuation already claimed the primary
    /// during admission and removed its marker, so this operation leaves that live state untouched.</summary>
    internal bool DisplacePrimary()
    {
        Drain();
        if (_primaryKey is null) return false;
        string key = _primaryKey;
        if (!_tree.Caps.DeferPrimaryConversion || !RetentionEnabled
            || !_tree.Caps.AdoptPrimaryOnDisplacement || _tree.Caps.EndState == EndStateSupport.None
            || !_tree.TryGetNodeByKey(key, out var node) || node.EndState?.Kind != EndStateKind.PrimaryResident)
        {
            InvalidatePrimary();
            return false;
        }
        int length = node.EndState.Footprint.Tokens;
        bool converted;
        PayloadFootprint convertedFootprint;
        try
        {
            if (_cacheModel.TryMeasurePrimaryEndState(length, out var footprint))
                for (int i = 0; i < ResourceVector.ClassCount; i++)
                {
                    var cls = (ResourceClass)i;
                    if (footprint.Bytes[cls] <= _tree.AbsoluteCap(cls)) continue;
                    // Moving this holder would allocate a replacement, only for Trim to immediately
                    // discard it. The live primary remains intact for the ordinary owner reset.
                    InvalidatePrimary();
                    return false;
                }
            converted = _cacheModel.TryConvertPrimary(key, length, out convertedFootprint);
        }
        catch (Exception ex)
        {
            // Retention is optional. Allocating a replacement primary must not turn a new request
            // into a failed batch, and a conversion that threw may already have moved or freed state.
            InvalidatePrimary();
            _cacheModel.ReleasePayloads(new[] { key }, ReleaseReason.Invalidated);
            _logger.LogWarning(ex, "Could not preserve the displaced primary cache; this request prefills normally.");
            return true;
        }
        if (!converted)
        {
            // A refusal may have released the adopted primary. Its marker must disappear regardless
            // of whether the family left the old state intact; this step is about to overwrite it.
            InvalidatePrimary();
            return _cacheModel is IPrefixCacheModelDiagnostics diagnostics && diagnostics.PrimaryCacheLength != length;
        }
        _tree.DetachEndState(node, ReleaseReason.Rollback, enqueue: false);
        _primaryKey = null;
        Publish(node, key, convertedFootprint, length, PayloadOrigin.PrimaryConversion);
        Trim();
        return true;
    }

    internal void ReleaseRequest(SequenceState sequence)
    {
        DropPending(sequence);
        if (!_requests.Remove(sequence, out var request)) return;
        _tree.NoteRequests(request.Scope, -1, 0);
        _tree.ReleaseRopeOwner(request.Key);
        ScopeRecord scope = _tree.Scopes[request.Scope];
        if (sequence.CacheScope is null || (scope.Ended && !HasRequests(scope))) _tree.RetireScope(scope.Id);
        RetireEmptyScopes();
        Drain();
    }

    /// <summary>
    /// A conversation is over for good (a live session that closed). The states it left serve nobody else, and would push those of other
    /// conversations out of the budget until they are the oldest themselves: they are given up now, or with the last of its requests.
    /// What it shares with every conversation (public prefixes, pages) stays.
    /// </summary>
    internal void EndConversation(string cacheScope)
    {
        if (!_tree.Scopes.TryGetIndex(ScopeOf(cacheScope), out int index)) return;
        ScopeRecord scope = _tree.Scopes[index];
        scope.Ended = true;
        if (HasRequests(scope)) return;
        _tree.RetireScope(scope.Id);
        Drain();
    }

    private static bool HasRequests(ScopeRecord scope) => scope.RunningRequests + scope.WaitingRequests > 0;

    internal void ReleaseRequest(string requestId)
    {
        SequenceState? found = null;
        foreach (var sequence in _requests.Keys)
            if (sequence.RequestId == requestId) { found = sequence; break; }
        if (found is not null) ReleaseRequest(found);
    }

    public void OnPayloadInvalidated(string payloadKey, InvalidationReason reason) => _invalidated.Enqueue(payloadKey);
    public bool AwaitsFile(string payloadKey)
        => _saving?.Checkpoint.Key == payloadKey || _unsaved.Exists(checkpoint => (checkpoint.Reused || checkpoint.Prepared) && checkpoint.Key == payloadKey);
    public bool CanMaterialize(string payloadKey, int payloadTokens, int targetTokens)
        => _cacheModel.CanMaterialize(payloadKey, payloadTokens, targetTokens);
    public bool CanRewindPrimary(int payloadTokens, int targetTokens)
        => _cacheModel.CanRewindPrimary(payloadTokens, targetTokens);

    public bool IsStateOf(string payloadKey, string cacheScope)
    {
        if (!_tree.TryGetNodeByKey(payloadKey, out RadixNode node) || !_tree.Scopes.TryGetIndex(ScopeOf(cacheScope), out int scope)
            || node.ScopeIx != scope)
            return false;
        // (A scope that trusts its clients with each other's prefixes holds many conversations: its newest is the one kept.)
        for (RadixNode? n = _tree.Scopes[scope].NewestLeaf; n is not null && n.ScopeIx == scope; n = n.Parent)
            if (ReferenceEquals(n, node)) return true;
        return false;
    }

    /// <summary>The tree's id of a request's cache scope: its digest, never the session id or client key it names.</summary>
    private static ScopeId ScopeOf(string cacheScope)
        => ScopeId.FromHex(Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(cacheScope)).AsSpan(0, 16)));

    private static readonly ScopeId s_everyone = ScopeOf("every conversation");

    internal void Drain()
    {
        bool hadInvalidations = _invalidated.Count > 0;
        while (_invalidated.TryDequeue(out var key)) _tree.InvalidatePayload(key);
        int refused = _tree.FlushQueuedInvalidations();
        int released = _tree.Reclaim.Drain(ReleasePayloads);
        if (hadInvalidations || refused > 0 || released > 0) RetireEmptyScopes();
    }

    private void RetireEmptyScopes()
    {
        // A name may be interned again by a later request. Keeping empty, idle
        // scope records would otherwise retain every conversation ever served.
        // Scan only at request completion or a payload release, never per token.
        foreach (ScopeRecord scope in _tree.Scopes.LiveRecords())
            if (scope.Index != 0 && scope.NodeCount == 0
                && scope.WaitingRequests == 0 && scope.RunningRequests == 0)
                _tree.RetireScope(scope.Id);
    }

    private void Trim(RadixNode? requestedPublicState = null)
    {
        Drain();
        _tree.EnforceCountSubCaps(requestedPublicState);
        // Public prefixes have eviction priority, not an exemption from byte caps.
        _tree.EnforceCaps(EvictionTier.PublicTop);
        Drain();
        RelieveHostMemoryDeficit();
    }

    private static readonly ResourceClass[] s_deficitClasses =
        { ResourceClass.HostKv, ResourceClass.StateSnapshot, ResourceClass.DeviceKv, ResourceClass.NativeSlot };

    private long CachedDeficitBytes()
    {
        long total = 0;
        foreach (ResourceClass cls in s_deficitClasses) total += _tree.Cached[cls];
        return total;
    }

    /// <summary>Before a request is admitted (<paramref name="next"/>: what it continues from) and after a payload is kept: when
    /// the machine is short of memory (<see cref="IPrefixCacheModel.QueryHostMemoryDeficitBytes"/>), evict that many cached
    /// bytes, oldest first, short of the public prefixes and of what runs again within moments: what <paramref name="next"/>
    /// reads and, while the shortage is one the machine can stand
    /// (<see cref="IPrefixCacheModel.ToleratedMemoryDeficitBytes"/>), what the <see cref="LiveConversations"/> most recently
    /// used conversations continue from and as many states that others start from (<see cref="PrefixTree.CollectForOthers"/>: the
    /// document people ask about); past that, what <paramref name="next"/> goes on with, or where it starts a new
    /// conversation, what the most recently used one does (<see cref="PrefixTree.MostRecentScopeNewestLeaf"/>, which critical
    /// pressure keeps too). What a live conversation goes on from stays in either case (<see cref="PrefixTree.CollectLive"/>): its user hears the
    /// difference. The memory is the machine's, so every byte class counts: host K/V first, then recurrent state, device
    /// K/V and native slots. True when the tree changed.</summary>
    /// <remarks>Such a state frees nothing for long: its conversation's next turn computes it again, into memory of the same
    /// size. The last one was evicted too, as soon as each turn kept it: Qwen4-35B-A3B on a 48 GB Mac (31 GB wired, the machine
    /// 0.3-4 GB under the reserve all the time) reused only the 7-22K-token shared system prompt on every agent round,
    /// prefilling up to 44K tokens again (TTFT 25-32 s at 52-66K-token prompts), and the deficit stood unchanged at the next
    /// round. With that one kept, four agents at once still lost theirs in turn: 4-480 MiB short, 8 of their 32 later turns
    /// started over from the prefix they share.</remarks>
    private bool RelieveHostMemoryDeficit(MatchPlan? next = null, bool idle = false)
    {
        HoldsOverShortage = false;
        long deficit = _cacheModel.QueryHostMemoryDeficitBytes();
        if (deficit <= 0) return false;
        long start = CachedDeficitBytes();
        if (start <= 0) return false;
        long version = _tree.Version;
        long tolerated = idle ? 0 : _cacheModel.ToleratedMemoryDeficitBytes();
        if (tolerated > 0)
        {
            _keep.Clear();
            if (next is not null) PrefixTree.AddPlanned(next, _keep);
            int live = LiveConversations();
            _tree.CollectConversations(live, _keep);
            _tree.CollectForOthers(live, _keep);
            _tree.CollectLive(_keep);
        }
        // Where everything cached is about to be read again, idle scratch stays too: the next step would allocate it again.
        if (deficit > tolerated || _tree.HoldsBeyond(EvictionTier.ScopeNewest, _keep))
        {
            if (_cacheModel.TryReleaseIdleScratchForPrefixCache())
            {
                long remaining = _cacheModel.QueryHostMemoryDeficitBytes();
                if (remaining < deficit)
                    _logger.LogInformation("Prefix cache: releasing idle compute scratch reduced the memory deficit from {Before} MiB to {After} MiB.",
                        deficit >> 20, remaining >> 20);
                deficit = remaining;
                if (deficit <= 0) return false;
            }
            if (tolerated > 0) EvictForDeficit(deficit, start);
            if (deficit - (start - CachedDeficitBytes()) > tolerated)
            {
                _keep.Clear();
                if (next is not null) PrefixTree.AddPlanned(next, _keep);
                // (A new chat reads a public prefix, which stays in any case: that keeps no conversation.)
                if (!_keep.Exists(n => n.ScopeIx != 0) && _tree.MostRecentScopeNewestLeaf() is { } last) PrefixTree.AddConversation(last, _keep);
                if (!idle) _tree.CollectLive(_keep);
                EvictForDeficit(deficit - tolerated, start);
            }
            _relievesDeficit = true;
            try { Drain(); }
            finally { _relievesDeficit = false; }
        }
        long kept = CachedDeficitBytes();
        HoldsOverShortage = tolerated > 0 && kept > 0 && deficit > start - kept;
        if (kept != start)
            _logger.LogInformation("Prefix cache: the machine is {Deficit} MiB short of memory; evicted {Evicted} MiB of cached state, kept {Kept} MiB.",
                deficit >> 20, (start - kept) >> 20, kept >> 20);
        else if (ReleaseDebug)
            _logger.LogInformation("[prefix-short] {Deficit} MiB short; kept {Kept} MiB for {Live} conversations, {Leaves} states kept in all.",
                deficit >> 20, kept >> 20, LiveConversations(), _tree.PayloadKeys.Count);
        return _tree.Version != version;
    }

    // What is released now goes because the machine has less memory to spare than it should: there is some for a file (SaveEvicted).
    private bool _relievesDeficit;

    /// <summary>Evicts cached state outside <see cref="_keep"/> until <paramref name="need"/> bytes of the <paramref name="start"/>
    /// there were are gone.</summary>
    private void EvictForDeficit(long need, long start)
    {
        foreach (ResourceClass cls in s_deficitClasses)
        {
            // A payload or page evicted for one class frees its bytes of the others too.
            long remaining = need - (start - CachedDeficitBytes());
            if (remaining <= 0) break;
            if (_tree.Cached[cls] > 0)
                _tree.Evict(cls, remaining, ReleaseReason.Pressure, EvictionTier.ScopeNewest, _keep);
        }
    }

    private readonly List<RadixNode> _keep = new();

    /// <summary>Whether the last request left more cached than the machine has room for, for turns expected within moments
    /// (<see cref="IPrefixCacheModel.ToleratedMemoryDeficitBytes"/>): the engine gives it back
    /// (<see cref="ReleaseHeldOverShortage"/>) once none came for <see cref="LiveConversationMs"/>.</summary>
    internal bool HoldsOverShortage { get; private set; }

    /// <summary>Relieves the machine's shortage of memory with no more turns expected: the most recently used conversation alone
    /// keeps its state.</summary>
    internal void ReleaseHeldOverShortage()
    {
        Drain();
        RelieveHostMemoryDeficit(idle: true);
    }

    /// <summary>How many conversations are likely to go on within moments: as many as requests were in flight at once over the
    /// last one to two <see cref="LiveConversationMs"/>, and one that waits for them (an agent for its sub-agents).</summary>
    private int LiveConversations()
    {
        NoteInFlight(1);
        return Math.Max(_mostInFlight, _mostInFlightBefore) + 1;
    }

    private void NoteInFlight(int requests)
    {
        long now = Environment.TickCount64;
        long since = now - _inFlightSince;
        if (since >= LiveConversationMs)
        {
            _mostInFlightBefore = since < 2L * LiveConversationMs ? _mostInFlight : 0;
            _mostInFlight = 0;
            _inFlightSince = now;
        }
        _mostInFlight = Math.Max(_mostInFlight, requests);
    }

    private int _mostInFlight, _mostInFlightBefore;
    private long _inFlightSince;

    /// <summary>How long a conversation is expected to go on after a turn of it (tests set their own).</summary>
    internal int LiveConversationMs { get; set; } = 120_000;

    internal string TrimIdleMemory()
    {
        Drain();
        int before = _tree.PayloadKeys.Count;
        _tree.RelieveMemoryPressure(PressureLevel.Critical);
        Drain();
        _model.TrimIdleMemory();
        Drain();
        RetireEmptyScopes();
        return $"evicted {before - _tree.PayloadKeys.Count} radix payload(s); kept {_tree.PayloadKeys.Count} payload(s)";
    }

    internal void Reset()
    {
        FlushPendingSaves();
        foreach (var request in _requests.Values) _tree.ReleaseRopeOwner(request.Key);
        _requests.Clear();
        _tree.Reset();
        _primaryKey = null;
        _storeMisses.Clear();
        _noSavedPrefix.Clear();
        Drain();
    }

    internal void Detach()
    {
        FlushPendingSaves();
        _cacheModel.DetachPrefixCache();
    }

    private static int[] PrefixTokens(SequenceState sequence, int length)
    {
        var tokens = new int[length];
        for (int i = 0; i < length; i++) tokens[i] = sequence.TokenAt(i);
        return tokens;
    }

    private static long PrefixStoreHash(ReadOnlySpan<int> tokens)
    {
        long hash = 1469598103934665603L;
        foreach (int token in tokens) hash = unchecked((hash ^ token) * 1099511628211L);
        return hash;
    }

    private void TryRestoreCheckpoint(SequenceState sequence)
    {
        var store = CheckpointStore;
        if (store is null || !PublicCheckpointsEnabled || !CheckpointsSupported || !_tree.Caps.Persistable
            || (sequence.CacheBreakpoints is not null && !sequence.IsLive)) return;
        // Longest first: loading a shorter ancestor must not evict an already
        // usable descendant when the checkpoint budget is small.
        _tree.Plan(BuildRequest(sequence, PredictRoute()), _plan);
        int residentLength = _plan.Length;
        if (sequence.IsLive)
        {
            TryRestoreSavedPrefix(sequence, store, residentLength);
            return;
        }
        for (int i = sequence.PublicCheckpointBoundaries.Count - 1; i >= 0; i--)
        {
            int boundary = sequence.PublicCheckpointBoundaries[i];
            // The store is keyed by text tokens alone, so only a prefix that holds no
            // media is the stored one. A request whose image comes AFTER the boundary --
            // an image chat, whose picture is in the user turn behind the shared system
            // prompt -- restores exactly what a text chat does. This used to refuse every
            // request with any media, so an image sent as the first message after a
            // restart (or after the in-memory checkpoint was evicted) prefilled the whole
            // shared prompt again.
            if (boundary > residentLength && !sequence.IsRelatedPrefix(boundary) && !HasMediaBefore(sequence, boundary)
                && TryRestoreCheckpoint(sequence, store, boundary)) return;
        }
    }

    /// <summary>A live conversation starts from what was saved of the ones before (<see cref="SequenceState.SavedPrefixTokens"/>). It does not know where that
    /// ends: the instructions of each say something else at some place, when it began for one.</summary>
    private void TryRestoreSavedPrefix(SequenceState sequence, IPrefixCheckpointStore store, int residentLength)
    {
        int saves = sequence.SavedPrefixTokens, most = sequence.SharedPrefixTokens;
        foreach (PromptMediaSpan span in sequence.MediaSpans) most = Math.Min(most, span.Start);
        if (saves > 0 && saves <= residentLength && saves <= most) SaveResident(sequence, store, saves);
        // (A file for a few tokens more than are here already takes longer to read than those.)
        if (most - residentLength < SequenceState.MinRelatedPrefixTokens) return;
        int[] tokens = PrefixTokens(sequence, most);
        long hash = PrefixStoreHash(tokens);
        if (_noSavedPrefix.Contains(hash)) return;
        int length = store.LongestPrefix(_tree.Caps.NamespaceFingerprint, tokens);
        if (length == 0) _noSavedPrefix.Add(hash);
        else if (length - residentLength >= SequenceState.MinRelatedPrefixTokens) TryRestoreCheckpoint(sequence, store, length);
    }

    // What live conversations began with of which no file has anything, until one is written.
    private readonly HashSet<long> _noSavedPrefix = new();

    /// <summary>What a request is to save (<see cref="SequenceState.SavedPrefixTokens"/>) has no file yet.</summary>
    private bool AwaitsItsFile(SequenceState sequence)
        => sequence.SavedPrefixTokens is > 0 and var length && length <= sequence.SharedPrefixTokens && CheckpointStore is { } store && _tree.Caps.Persistable
            && store.LongestPrefix(_tree.Caps.NamespaceFingerprint, PrefixTokens(sequence, length)) != length;

    /// <summary>The state that is to be saved is here already, from a conversation that nobody had prepared: it gets its file now.</summary>
    private void SaveResident(SequenceState sequence, IPrefixCheckpointStore store, int length)
    {
        RadixNode node = _tree.Insert(GetKey(sequence), length, GetScope(sequence), length, NodeFlags.None, GetSpans(sequence));
        if (node.EndState is not { } state) _tree.CollectIfEmpty(node);
        else if (!state.Persisted)
        {
            // (Once: a request is planned again and again until it runs.)
            state.Persisted = true;
            if (store.LongestPrefix(_tree.Caps.NamespaceFingerprint, PrefixTokens(sequence, length)) != length) SaveCheckpoint(sequence, state.Key, length, state.Footprint);
        }
        Drain();
    }

    /// <summary>Whether a media span of <paramref name="sequence"/> starts before <paramref name="length"/>.</summary>
    private static bool HasMediaBefore(SequenceState sequence, int length)
    {
        foreach (PromptMediaSpan span in sequence.MediaSpans)
            if (span.Start < length) return true;
        return false;
    }

    private bool TryRestoreCheckpoint(SequenceState sequence, IPrefixCheckpointStore store, int length)
    {
        int[] tokens = PrefixTokens(sequence, length);
        long hash = PrefixStoreHash(tokens);
        if (_storeMisses.Contains(hash)) return false;
        RadixNode node = _tree.Insert(GetKey(sequence), length, GetScope(sequence), length,
            NodeFlags.None, GetSpans(sequence));
        // A resident state that could be materialized was accounted for by the
        // plan above. A non-materializable payload must not hide a shorter hit.
        if (node.EndState is not null) return false;
        string key = _tree.MintKey();
        try
        {
            if (store.TryOpen(_tree.Caps.NamespaceFingerprint, tokens, out var stream))
            {
                using (stream)
                    if (_cacheModel.TryImport(key, length, stream, out var footprint)
                        && Publish(node, key, footprint, length, PayloadOrigin.DiskImport))
                    {
                        // Said, because nothing else says it: the admission line only
                        // shows the reuse, and a restore and a resident hit look alike there.
                        _logger.LogInformation(
                            "Restored the {Length}-token public prefix checkpoint from disk for {EngineRequestId}.",
                            length, sequence.RequestId);
                        // This ancestor may serve a new branch beyond the two
                        // already resident endpoints. Prefer normal LRU for this
                        // import, without exempting it from any count or byte cap.
                        Trim(requestedPublicState: node);
                        _tree.Plan(BuildRequest(sequence, PredictRoute()), _plan);
                        return _plan.Length >= length;
                    }
            }
            _storeMisses.Add(hash);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Restoring radix prefix checkpoint failed; recomputing the prefix.");
            _storeMisses.Add(hash);
        }
        _tree.CollectIfEmpty(node);
        Drain();
        return false;
    }

    /// <summary>
    /// The public checkpoint's file is to be written, once no request runs (<see cref="SaveNextPiece"/>). Written here, a
    /// prompt's own first token and every request behind it waited until the checkpoint was read back and serialized: 0.2-0.3 s
    /// for 16K tokens of Gemma 4 E4B on an A40 (300 MB), an eighth of the time to the first tokens of eight such prompts.
    /// </summary>
    private void SaveCheckpoint(SequenceState sequence, string key, int length, PayloadFootprint footprint)
    {
        // The store key is the prefix's text tokens, which say nothing of an image's
        // pixels: a prefix that holds a media span is never saved, one that ends before
        // the first span is exactly the text prefix it is keyed by.
        if (CheckpointStore is null || !_tree.Caps.Persistable || HasMediaBefore(sequence, length)) return;
        // The serialized size is about the payload's K/V plus its state; leave room
        // for the format's headers. An estimate that falls short writes inline.
        long estimate = Math.Max(footprint.Bytes.HostKv, footprint.Bytes.DeviceKv)
            + footprint.Bytes.StateSnapshot + (16L << 20);
        _unsaved.RemoveAll(checkpoint => !_tree.TryGetNodeByKey(checkpoint.Key, out _));
        _unsaved.Add(new UnsavedCheckpoint(key, PrefixTokens(sequence, length), estimate) { Prepared = sequence.IsLive });
    }

    private sealed record UnsavedCheckpoint(string Key, int[] Tokens, long EstimatedBytes)
    {
        /// <summary>Another request started from it.</summary>
        public bool Reused { get; set; }

        /// <summary>A host prepared it for the live conversations to come (<see cref="SequenceState.SavedPrefixTokens"/>).</summary>
        public bool Prepared { get; init; }
    }

    // Public checkpoints whose files are not written yet, oldest first (only ones the tree holds: a server that is never idle
    // keeps as many as its public checkpoints), and the one being serialized.
    private readonly List<UnsavedCheckpoint> _unsaved = new();
    private (UnsavedCheckpoint Checkpoint, IEnumerator<bool> Pieces, System.IO.MemoryStream Payload)? _saving;

    /// <summary>A checkpoint evicted before its turn gets no file, unless another request started from it or a host prepared it for conversations to come:
    /// that one is written before the model lets it go. Of those that go for want of memory (<paramref name="forMemory"/>) only the prepared ones are:
    /// nobody waits while a host prepares. (A 48 GB Mac with a 22 GB model and a browser was short of memory all the time: each of the three states that a
    /// call starts from went as soon as the next was read, before any had a file, and the first answer after a start came 2.4 s later than the others.)</summary>
    private void SaveEvicted(ReadOnlySpan<string> evicted, bool forMemory)
    {
        foreach (string key in evicted)
        {
            bool IsWanted(UnsavedCheckpoint checkpoint) => (checkpoint.Prepared || checkpoint.Reused && !forMemory) && checkpoint.Key == key;
            if (_saving is { } begun && IsWanted(begun.Checkpoint))
            {
                while (_saving is not null) SaveNextPiece();
                continue;
            }
            int at = _unsaved.FindIndex(IsWanted);
            if (at < 0) continue;
            UnsavedCheckpoint checkpoint = _unsaved[at];
            _unsaved.RemoveAt(at);
            var interrupted = _saving;
            _saving = null;
            try { StartSave(checkpoint); }
            catch (Exception ex) { _logger.LogWarning(ex, "Saving radix prefix checkpoint failed."); }
            while (_saving is not null) SaveNextPiece();
            _saving = interrupted;
        }
    }

    /// <summary>
    /// Worker, with no request to run: the next piece of the public checkpoints' files, false when there is none.
    /// </summary>
    internal bool SaveNextPiece()
    {
        try
        {
            if (_saving is null)
            {
                if (_unsaved.Count == 0) return false;
                UnsavedCheckpoint next = _unsaved[0];
                _unsaved.RemoveAt(0);
                if (CheckpointStore is not null && _tree.TryGetNodeByKey(next.Key, out _)) StartSave(next);
                return true;
            }
            var (checkpoint, pieces, payload) = _saving.Value;
            bool written = true;
            try
            {
                if (pieces.MoveNext() && (written = pieces.Current)) return true;
            }
            catch (NotSupportedException)
            {
                // The estimate fell short.
                EndSave();
                SaveInline(checkpoint);
                return true;
            }
            EndSave();
            if (written) WriteInBackground(checkpoint, payload);
            else if (_tree.TryGetNodeByKey(checkpoint.Key, out _))
                _logger.LogWarning("Saving radix prefix checkpoint failed: the model declined its export.");
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Saving radix prefix checkpoint failed.");
            EndSave();
        }
        return true;

        void EndSave()
        {
            _saving?.Pieces.Dispose();
            _saving = null;
        }
    }

    private void StartSave(UnsavedCheckpoint checkpoint)
    {
        if (!SavesInBackground || checkpoint.EstimatedBytes > Array.MaxLength)
        {
            SaveInline(checkpoint);
            return;
        }
        // The payload is serialized on the worker, where the model's state is consistent, and
        // the file is written and flushed off it. Writing it inline held the
        // worker for the whole write and fsync of a Qwen3.8-27B shared-prefix
        // checkpoint (821 MB) - once per distinct system prompt, so four concurrent
        // agents with their own prompts stalled every request for about two seconds.
        // Uninitialized and fixed-size: a growing MemoryStream re-copied the
        // payload on every doubling and a zeroed buffer cleared it once more.
        byte[] buffer = GC.AllocateUninitializedArray<byte>((int)checkpoint.EstimatedBytes);
        var payload = new System.IO.MemoryStream(buffer, 0, buffer.Length, writable: true, publiclyVisible: true);
        _saving = (checkpoint, _cacheModel.ExportInPieces(checkpoint.Key, payload) ?? Whole(), payload);

        IEnumerator<bool> Whole() { yield return _cacheModel.TryExport(checkpoint.Key, payload); }
    }

    private void SaveInline(UnsavedCheckpoint checkpoint)
    {
        if (CheckpointStore?.Save(_tree.Caps.NamespaceFingerprint, checkpoint.Tokens, stream =>
            {
                if (!_cacheModel.TryExport(checkpoint.Key, stream)) throw new InvalidOperationException("The model declined prefix export.");
            }) == true)
            Saved(checkpoint);
    }

    private void Saved(UnsavedCheckpoint checkpoint)
    {
        _storeMisses.Remove(PrefixStoreHash(checkpoint.Tokens));
        _noSavedPrefix.Clear();
    }

    private void WriteInBackground(UnsavedCheckpoint checkpoint, System.IO.MemoryStream payload)
    {
        if (CheckpointStore is not { } store) return;
        string fingerprint = _tree.Caps.NamespaceFingerprint;
        payload.SetLength(payload.Position);
        payload.Position = 0;
        Saved(checkpoint);
        _pendingSave = _pendingSave.ContinueWith(_ =>
        {
            using (payload)
            {
                try
                {
                    if (!store.Save(fingerprint, checkpoint.Tokens, stream => payload.CopyTo(stream)))
                        _logger.LogWarning("Saving radix prefix checkpoint failed.");
                }
                catch (Exception ex) { _logger.LogWarning(ex, "Saving radix prefix checkpoint failed."); }
            }
        }, System.Threading.CancellationToken.None, System.Threading.Tasks.TaskContinuationOptions.None,
            System.Threading.Tasks.TaskScheduler.Default);
    }

    // Background checkpoint file writes, in submission order. Only on hosts with
    // memory to spare for one serialized checkpoint per pending write.
    private System.Threading.Tasks.Task _pendingSave = System.Threading.Tasks.Task.CompletedTask;
    internal bool SavesInBackground { get; set; } = AsyncCheckpointSaves;
    private static readonly bool AsyncCheckpointSaves =
        Environment.GetEnvironmentVariable("TS_PREFIX_ASYNC_SAVE") != "0"
        && GC.GetGCMemoryInfo().TotalAvailableMemoryBytes >= (32L << 30);

    /// <summary>Write the checkpoint files not written yet, and wait for them.</summary>
    internal void FlushPendingSaves()
    {
        while (SaveNextPiece()) { }
        try { _pendingSave.Wait(); }
        catch (Exception ex) { _logger.LogWarning(ex, "A background prefix checkpoint write failed."); }
    }
}
