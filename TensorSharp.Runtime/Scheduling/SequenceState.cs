// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;
using TensorSharp.Runtime.Paged;

using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// Per-request mutable state owned by the scheduler. Combines vLLM's
    /// <c>Request</c> + <c>SequenceData</c> + <c>BlockTable</c> entry into one
    /// object since TensorSharp does not split request and sequence the way
    /// vLLM does (we don't yet support n&gt;1 sampling per request).
    /// </summary>
    public sealed class SequenceState
    {
        private static long _counter;

        public SequenceState(
            string? requestId,
            IReadOnlyList<int> promptTokens,
            int maxNewTokens,
            int blockSize,
            SamplingConfig? samplingConfig,
            object? userTag = null,
            IReadOnlyList<PromptMediaSpan>? mediaSpans = null,
            IReadOnlyList<int>? cacheBreakpoints = null,
            int sharedPrefixTokens = 0,
            string? cacheScope = null,
            IReadOnlyList<int>? publicCheckpointBoundaries = null,
            IRequestAdapter? adapter = null,
            int relatedPrefixTokens = 0)
        {
            if (promptTokens == null) throw new ArgumentNullException(nameof(promptTokens));
            if (promptTokens.Count == 0) throw new ArgumentException("Prompt must be non-empty.", nameof(promptTokens));
            if (maxNewTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maxNewTokens));

            Sn = Interlocked.Increment(ref _counter);
            RequestId = requestId ?? $"seq-{Sn:X}";
            BlockTable = new BlockTable(blockSize);
            PromptTokens = new List<int>(promptTokens);
            Adapter = adapter;
            // State computed under an adapter is not the base model's, and the radix keys
            // are tokens only: an adapter sequence neither reads nor publishes anything
            // another request can see. The explicit empty-breakpoint policy is the existing
            // "no cross-request cache" contract every reuse path already honours.
            if (adapter != null)
            {
                cacheBreakpoints = Array.Empty<int>();
                sharedPrefixTokens = 0;
                publicCheckpointBoundaries = null;
                relatedPrefixTokens = 0;
            }
            // Snapshot rather than alias, exactly as PromptTokens does above. The
            // caller builds this as a mutable List and edits it in place while
            // truncating the prompt; keeping the reference would let a later edit
            // (or another thread) drift CacheBreakpoints away from the
            // CacheBreakpointLimit computed here and make caching nondeterministic.
            if (cacheBreakpoints != null)
            {
                var copy = new List<int>(cacheBreakpoints.Count);
                for (int i = 0; i < cacheBreakpoints.Count; i++)
                {
                    int bp = cacheBreakpoints[i];
                    copy.Add(bp);
                    if (bp > CacheBreakpointLimit)
                        CacheBreakpointLimit = bp;
                }
                CacheBreakpoints = copy;
            }
            OutputTokens = new List<int>(capacity: Math.Min(maxNewTokens, 256));
            MaxNewTokens = maxNewTokens;
            SamplingConfig = samplingConfig ?? SamplingConfig.Default;
            Reasoning = ReasoningPhase.For(SamplingConfig);
            Status = SequenceStatus.Waiting;
            SubmittedAt = DateTime.UtcNow;
            // TS_DUMP_LOGITS: a request created inside FirstTokenLogitsDump.Suppress() (a warm-up)
            // is never the dumped one, even if it samples after its caller's scope has ended.
            ExcludedFromFirstTokenDump = FirstTokenLogitsDump.DumpPath != null && FirstTokenLogitsDump.IsSuppressedHere;
            UserTag = userTag;
            MediaSpans = mediaSpans is { Count: > 0 }
                ? new List<PromptMediaSpan>(mediaSpans)
                : Array.Empty<PromptMediaSpan>();
            CacheScope = string.IsNullOrEmpty(cacheScope) ? null : cacheScope;
            // A startup warm-up may consist entirely of the public prefix. Its
            // checkpoint serves a later, longer chat prompt. Admission separately
            // leaves one token to forward when matching the current request.
            SharedPrefixTokens = Math.Clamp(sharedPrefixTokens, 0, promptTokens.Count);
            var boundaries = new SortedSet<int>();
            if (publicCheckpointBoundaries is not null)
                foreach (int boundary in publicCheckpointBoundaries)
                    if (boundary > 0 && boundary <= SharedPrefixTokens) boundaries.Add(boundary);
            if (relatedPrefixTokens > 0 && relatedPrefixTokens < SharedPrefixTokens && boundaries.Add(relatedPrefixTokens))
                RelatedPrefixTokens = relatedPrefixTokens;
            if (SharedPrefixTokens > 0) boundaries.Add(SharedPrefixTokens);
            var boundaryCopy = new int[boundaries.Count];
            boundaries.CopyTo(boundaryCopy);
            PublicCheckpointBoundaries = Array.AsReadOnly(boundaryCopy);
        }

        /// <summary>
        /// How many leading prompt tokens are the prefix every conversation on this
        /// host shares (system prompt, tool schemas, skill descriptions), or 0 when
        /// the caller did not say. The executor takes a checkpoint of the model's
        /// state at exactly this position and starts later requests with the same
        /// prefix from a clone of it. See <c>IBatchedPagedModel.SupportsPrefixCheckpoints</c>.
        /// </summary>
        /// <summary>The reply will be rendered back verbatim in the next turn (no reasoning is
        /// stripped), so the end state this request retains, not a checkpoint of its prompt, is what
        /// the next turn resumes from. The prefix cache then skips that prompt-tail checkpoint when it
        /// would protect fewer than <see cref="SchedulerConfig.PromptTailCheckpointMinTokens"/> tokens:
        /// it costs a copy of the request's state (and, where it has to stop short of the prompt's last
        /// token, an extra single-row forward) on every request. False (the default) always takes it.</summary>
        public bool PromptTailCheckpointOptional { get; init; }

        public int SharedPrefixTokens { get; }

        /// <summary>Exact state checkpoints within the declared public prefix, in
        /// ascending order. Earlier boundaries allow recurrent models to reuse a
        /// common ancestor of prompts whose later system instructions or tools differ.
        /// These hints never expand <see cref="SharedPrefixTokens"/> or override an
        /// explicit <see cref="CacheBreakpoints"/> policy.</summary>
        public IReadOnlyList<int> PublicCheckpointBoundaries { get; private set; }

        /// <summary>Below this many tokens in common with another request's public prefix a checkpoint there is not worth cutting
        /// the prompt in two.</summary>
        public const int MinRelatedPrefixTokens = 256;

        /// <summary>That checkpoint's length is a multiple of this. Texts that part at the same place seldom part at the same
        /// token ("You fix", "You are", "Your"), and one checkpoint is to serve them all: each such pair had left its own, a token
        /// or two apart, and four conversations starting at once had shared none of them.</summary>
        public const int RelatedPrefixStep = 32;

        /// <summary>Where a checkpoint serves two prompts that part inside the <paramref name="shared"/> first tokens of <paramref name="prompt"/>, or 0:
        /// they do not, or too soon.</summary>
        public static int RelatedPrefix(IReadOnlyList<int> prompt, IReadOnlyList<int> other, int shared)
        {
            int same = 0, limit = Math.Min(other.Count, shared);
            while (same < limit && other[same] == prompt[same]) same++;
            same = same < shared ? same - same % RelatedPrefixStep : 0;
            return same >= MinRelatedPrefixTokens ? same : 0;
        }

        /// <summary>The one of <see cref="PublicCheckpointBoundaries"/> that only this process knows: how many leading tokens of
        /// the public prefix another recent request's public prefix has too (0: none). Its checkpoint serves the next such
        /// request, not one after a restart, which has nothing to compare its prefix with, so it gets no file.</summary>
        public int RelatedPrefixTokens { get; }

        // The ones the scheduler added of that kind (LearnPublicBoundary).
        private List<int>? _learnedRelated;

        /// <summary>Whether <paramref name="length"/> is a boundary that only this process knows (<see cref="RelatedPrefixTokens"/>).</summary>
        internal bool IsRelatedPrefix(int length)
            => (length > 0 && length == RelatedPrefixTokens) || _learnedRelated?.Contains(length) == true;

        /// <summary>
        /// Adds a boundary for requests that wait beside this one and have the public prefix up to there in common with it: the
        /// first conversation of a kind had none before it to find that out from. False, and nothing added, where the boundary is
        /// declared already or the request has an explicit cache policy.
        /// </summary>
        /// <param name="related">No request declares it as its whole public prefix: it gets no file.</param>
        internal bool LearnPublicBoundary(int length, bool related)
        {
            if (CacheBreakpoints is not null || length <= 0 || length >= SharedPrefixTokens || IsPublicCheckpointBoundary(length))
                return false;
            var boundaries = new List<int>(PublicCheckpointBoundaries) { length };
            boundaries.Sort();
            PublicCheckpointBoundaries = boundaries.AsReadOnly();
            if (related) (_learnedRelated ??= []).Add(length);
            return true;
        }

        /// <summary>
        /// How many tokens at the prompt's end ask about the text before them: the user's words after an attached file and what the
        /// template puts after the message. Another request may bring the same text with other words there, so where conversations
        /// share their states one is kept before them (<see cref="PrefixCache.PrefixCacheCoordinator.QuestionCheckpointBoundary"/>).
        /// Null where the caller cannot tell; 0 where the prompt does not end with the user's words (a tool's result does).
        /// </summary>
        public int? QuestionTokens { get; init; }

        /// <summary>A state within the first so many tokens stays in the cache for the requests that its caller will start from it: this one
        /// gets a copy. (A conversation's next turn takes the state it goes on from, which nothing needs after it.)</summary>
        public int KeptPrefixTokens { get; init; }

        /// <summary>The fewest tokens that a state at <see cref="KeptPrefixTokens"/> must spare each of those requests, past what the cache holds for
        /// this one already, to be made: the prompt ends a step there for it, and a few more rows take a device no longer than fewer do.</summary>
        public int LeastKeptTokens { get; init; }

        /// <summary>Whether the prompt leaves a state at <see cref="KeptPrefixTokens"/> (known once it is admitted).</summary>
        internal bool KeepsPrefix => KeptPrefixTokens > 0 && KeptPrefixTokens - PrefixCacheReusedTokens >= LeastKeptTokens;

        /// <summary>The answer begins with tokens its client does not see (<see cref="ChatProtocol.ReplyOpensUnseen"/>): the prompt's end
        /// shows nothing yet, and the scheduler ends no step early for it.</summary>
        public bool AnswerOpensUnseen { get; init; }

        /// <summary>Where the prompt leaves what was computed before it, well past what it could start from: a state is kept there, and
        /// the next prompt that leaves at the same place starts from it. 0 for none. Set whenever admission looks the prompt up.</summary>
        internal int BranchBoundary { get; set; }

        private List<int>? _awaited;

        /// <summary>Where past the public prefix requests that wait beside this one start from its state, ascending
        /// (<see cref="LearnPrivateBoundary"/>).</summary>
        internal IReadOnlyList<int> AwaitedBoundaries => _awaited ?? (IReadOnlyList<int>)Array.Empty<int>();

        /// <summary><see cref="LearnPublicBoundary"/> past the public prefix, for requests that may read this one's own state there.</summary>
        internal bool LearnPrivateBoundary(int length)
        {
            if (CacheBreakpoints is not null || length <= SharedPrefixTokens || length >= PromptTokens.Count || _awaited?.Contains(length) == true)
                return false;
            (_awaited ??= []).Add(length);
            _awaited.Sort();
            return true;
        }

        internal bool IsPublicCheckpointBoundary(int length)
        {
            bool declared = false;
            foreach (int boundary in PublicCheckpointBoundaries)
                if (boundary == length) { declared = true; break; }
            if (!declared) return false;
            if (CacheBreakpoints is null) return true;
            foreach (int boundary in CacheBreakpoints)
                if (boundary == length) return true;
            return false;
        }

        /// <summary>
        /// The request adapter (a text LoRA) this sequence runs with, or null for the base
        /// model. Fixed for the sequence's life. The scheduler never runs sequences of two
        /// adapters in one step, and a sequence with an adapter is cache-isolated: its
        /// <see cref="CacheBreakpoints"/> is the explicit empty list, so it neither reuses
        /// nor publishes prefix-cache state, live-cache continuations or checkpoints.
        /// </summary>
        public IRequestAdapter? Adapter { get; }

        /// <summary>Set once the executor has taken (or found) a checkpoint for this
        /// sequence's shared prefix, so the prefill stops aligning to it.</summary>
        internal bool PrefixCheckpointTaken { get; set; }

        /// <summary>
        /// A recurrent (per-block-capture) model's newest restore point inside the generated
        /// text: the index of the block that carries the running state at its end, or -1.
        /// Decode fills a block every few hundred tokens and each one ends exactly at the
        /// forward that filled it, so each would be a restore point - ~99 MiB of Mamba2 state
        /// a block on Nemotron-H 8B. Only the newest is worth keeping (a resume lands on the
        /// last restore point before the next turn diverges, and a continuation of the whole
        /// reply takes the end state instead), so the executor drops the state from the one
        /// before when the next arrives, and the prefix cache takes this block only once the
        /// sequence stops (<see cref="ContinuousBatchScheduler"/>'s finish and preemption).
        /// </summary>
        internal int HeldDecodeRestoreBlock { get; set; } = -1;

        /// <summary>Monotonic submission sequence number. Used as FCFS tiebreaker
        /// when multiple sequences share the same priority.</summary>
        public long Sn { get; }

        public string RequestId { get; }
        public List<int> PromptTokens { get; }

        /// <summary>
        /// Explicit token-index breakpoints requested by the client for prompt caching.
        /// When present, the cache manager captures K/V state exactly up to these points
        /// (rounded down to the nearest block) instead of opportunistically capturing
        /// the entire prefix. <c>null</c> means the client supplied no explicit cache
        /// policy and the full prefix remains eligible; a non-null empty list explicitly
        /// disables prefix caching for this request, as does a sole breakpoint at zero.
        /// </summary>
        public IReadOnlyList<int>? CacheBreakpoints { get; }

        /// <summary>
        /// The furthest explicit breakpoint, or 0 when an explicit policy allows no
        /// cacheable prefix. Use <see cref="CacheBreakpoints"/> to distinguish that from
        /// the implicit cache-all policy, whose breakpoint list is <c>null</c>.
        /// Only the last one bounds what gets cached — the earlier ones mark
        /// segment boundaries inside a prefix that is cached in full anyway —
        /// so the capture path compares against this instead of rescanning
        /// <see cref="CacheBreakpoints"/> for every block.
        /// </summary>
        public int CacheBreakpointLimit { get; }

        public List<int> OutputTokens { get; }
        public int MaxNewTokens { get; private set; }
        public SamplingConfig SamplingConfig { get; }

        /// <summary>
        /// True when the request named no output limit and its host has none either, so <see cref="MaxNewTokens"/> is only
        /// the room the context window (and the KV block pool, <see cref="ClampOpenEndedGeneration"/>) leaves. Such a request
        /// reserves its K/V a step at a time as it generates (<c>BatchExecutor.ResolvePrefillReservation</c>), not its whole
        /// budget up front: reserved whole, every request without a limit would hold a whole context's K/V, and concurrent
        /// requests would run one at a time (five 20,000-token reservations on a 24 GB A5000 did, with a 20,000 default).
        /// </summary>
        public bool OpenEndedGeneration { get; init; }

        /// <summary>The share reservation (tokens) the device last refused this open-ended request's slot growth: later steps
        /// ask only for what they need (BatchExecutor) until their need passes it, then ask for the share again.</summary>
        internal int RefusedOpenEndedReserve { get; set; }

        /// <summary>An open-ended request's limit cut to <paramref name="capacityTokens"/> - its prompt (the KV block pool's
        /// capacity, <c>TS_SCHED_NUM_BLOCKS</c>): its limit was only the room the window left, not a number the client asked
        /// for, so a pool smaller than the window bounds it instead of refusing it. False when nothing changed.</summary>
        internal bool ClampOpenEndedGeneration(long capacityTokens)
        {
            if (!OpenEndedGeneration) return false;
            long room = capacityTokens - PromptTokens.Count;
            if (room < 1 || room >= MaxNewTokens) return false;
            MaxNewTokens = (int)room;
            return true;
        }

        /// <summary>Where this request's reasoning began and ended in its output, and what ended it, for its
        /// telemetry; null when its sampling follows no reasoning channel (<see cref="ReasoningPhase.For"/>).
        /// The engine feeds it committed tokens only; read it once the request has finished.</summary>
        public ReasoningPhase? Reasoning { get; }

        /// <summary>Cached sampler instance for this sequence. Avoids per-token
        /// <c>new TokenSampler()</c> allocations (~3 MB LOH at 262K vocab).
        /// Lazily initialized from <see cref="SamplingConfig"/>.</summary>
        internal TokenSampler? CachedSampler { get; private set; }
        /// <summary>The model reopened reasoning after the bounded sampler
        /// handoffs. The streaming host must end this request as thinking_budget.</summary>
        public bool MessageThinkingBudgetExhausted => CachedSampler?.MessageThinkingBudgetExhausted == true;
        /// <summary>Only report exhaustion after a streaming consumer has reached
        /// its committed position; the engine may have queued later tokens already.</summary>
        public bool MessageThinkingBudgetExhaustedAt(int observedOutputCount) =>
            CachedSampler?.MessageThinkingBudgetExhaustedAt(observedOutputCount) == true;

        internal TokenSampler GetOrCreateSampler()
        {
            if (CachedSampler == null)
                CachedSampler = new TokenSampler(SamplingConfig) { SuppressedTokens = SuppressedTokens };
            return CachedSampler;
        }

        /// <summary>Tokens this request's sampler never draws (their logits are -inf before every other stage): its host's, and
        /// those the engine adds at submission from the model's <see cref="IReplyTokenPolicy"/>; null for none.</summary>
        public IReadOnlyList<int>? SuppressedTokens { get; set; }

        /// <summary>
        /// The driver of a request whose decode slots are not all text tokens (speech output): the engine asks it for each
        /// slot's input (a drawn token or an embedding row) and gives it the last forward's logits or final hidden row, as it
        /// asks (<see cref="ISequenceStepDriver"/>). Null for an ordinary request. The creator disposes it after the request.
        /// </summary>
        public ISequenceStepDriver? StepDriver { get; init; }

        /// <summary>Whether what the request has said cannot be computed again from its tokens: its <see cref="StepDriver"/> chose the
        /// slots, whose rows are not kept. Such a request does not give its slot or its blocks back for others to run.</summary>
        internal bool ReplyCannotBeRecomputed => StepDriver != null && OutputTokens.Count > 0;

        /// <summary>The final hidden row (after the final norm) of the most recent forward's last row, when the request's
        /// <see cref="StepDriver"/> asked for it; null otherwise.</summary>
        public float[]? LastHidden { get; internal set; }

        /// <summary>Sticky reference the caller can use to associate a session,
        /// HTTP request, or telemetry context with this sequence.</summary>
        public object? UserTag { get; }

        /// <summary>
        /// Where the prompt's images, video frames and audio clips sit and what content
        /// each one is, in prompt order; empty for a text-only prompt. Placeholder token
        /// ids are identical for different media, so every prompt-reuse path compares
        /// these positionally over the prefix it reuses (see
        /// <see cref="PromptMediaSpans.ClampReusablePrefix"/>): text before the first
        /// media span is always reusable, identical media is reusable across turns, and
        /// a reused prefix never ends inside a span.
        /// </summary>
        public IReadOnlyList<PromptMediaSpan> MediaSpans { get; }

        /// <summary>
        /// The conversation this request belongs to, as an opaque hash (a Web UI session
        /// and its new-chat epoch, or the conversation lineage the chat layer proved for
        /// a stateless API request), or null for a caller that does not scope its
        /// requests. State another scope produced - a retained holder, the live cache,
        /// pooled blocks past the public prefix - is reused only up to
        /// <see cref="SharedPrefixTokens"/>, and never moved away from its owner.
        /// Radix gives a null scope a fresh identity for each request; callers that
        /// want continuation reuse pass a stable conversation scope.
        /// </summary>
        public string? CacheScope { get; }

        public SequenceStatus Status { get; internal set; }
        public DateTime SubmittedAt { get; }

        /// <summary>Which requests go first: a prompt of a higher one is computed before the others, whatever their lengths, and gives its room up after
        /// them. 0 for ordinary requests.</summary>
        public int Priority { get; set; } = 0;

        /// <summary>Somebody waits for this many first tokens of the answer (the words that a voice begins to speak with): until they are there nothing
        /// of a lower <see cref="Priority"/> goes on, neither prompts nor answers, for a step that carries them takes longer. For the same reason they
        /// come one by one, without drafts to verify.</summary>
        public int UrgentTokens { get; init; }

        /// <summary>Whether somebody waits for the answer's next token after those, too: the voice that speaks it is about to have nothing left to say.
        /// Asked between two steps. Null: nobody does.</summary>
        public Func<bool>? IsWaitedFor { get; init; }

        /// <summary>It is a request of a live conversation, several of which work on each spoken reply. What the next ones start from is kept beside the
        /// states of chats (<see cref="PrefixCache.PrefixCacheCapabilities.LiveStates"/>). None of its states goes to a file, but the one at
        /// <see cref="SavedPrefixTokens"/>: what the conversation begins with mostly says when that was, so no later one starts from it, and the files of
        /// chats would go for it. It starts from the longest saved one there is, wherever that ends.</summary>
        public bool IsLive { get; init; }

        /// <summary>How many leading tokens of the public prefix live conversations will have in common after a restart too (0: this request does not say):
        /// the state there goes to a file. Only a host that prepares such conversations before anybody has one says it, for those are the ones to come;
        /// one of <see cref="CacheBreakpoints"/>.</summary>
        public int SavedPrefixTokens { get; init; }

        /// <summary>Whether somebody waits for the answer's next token (<see cref="UrgentTokens"/>, <see cref="IsWaitedFor"/>).</summary>
        internal bool IsUrgent => OutputTokens.Count < UrgentTokens || IsWaitedFor?.Invoke() == true;

        /// <summary>The sequence's logical→physical block mapping.</summary>
        public BlockTable BlockTable { get; }

        /// <summary>Total tokens whose K/V is committed to the block table. After
        /// each step the executor calls <see cref="AdvanceComputedTokens"/>.</summary>
        public int NumComputedTokens { get; private set; }

        /// <summary>Total tokens in this sequence (prompt + generated so far).</summary>
        public int NumTotalTokens => PromptTokens.Count + OutputTokens.Count;

        /// <summary>Tokens that still need a forward pass to be committed
        /// (prefill + any not-yet-decoded generation).</summary>
        public int NumUncomputedTokens => NumTotalTokens - NumComputedTokens;

        /// <summary>Output tokens a preemption took the state of: generated before it, and computed again as prompt rows
        /// when the sequence is re-admitted (<see cref="PrefillTarget"/>). Zero for a sequence never preempted while it
        /// decoded.</summary>
        public int RecomputedOutputTokens { get; private set; }

        /// <summary>
        /// Where this sequence's prefill ends and its decode begins: its prompt, and after a preemption the output it had
        /// generated (<see cref="RecomputedOutputTokens"/>). The scheduler prefills up to here; the next token is drawn from
        /// the logits of the last row. Prefilling only the prompt again had a request preempted while it decoded draw its
        /// first token again from the prompt's last logits: it started its answer over after the tokens it had streamed,
        /// over a state that no longer held them.
        /// </summary>
        public int PrefillTarget => PromptTokens.Count + RecomputedOutputTokens;

        /// <summary>The logits produced by the most recent forward at the
        /// sequence's "current" position. Used by the next step's sampler.</summary>
        public float[]? LastLogits { get; internal set; }

        /// <summary>The last output token was drawn and committed for a decode step that then found no device memory and ran
        /// nothing (<see cref="DeviceMemoryExhaustedException"/>): the next decode step forwards it as it is, without drawing
        /// another (its grammar already took it, and it was never streamed).</summary>
        internal bool OutputTokenAwaitsForward { get; set; }

        /// <summary>Next output token sampled ON-DEVICE by the batched greedy
        /// fast path (argmax of the step's logits, which are never downloaded).
        /// Valid only while <see cref="PendingDevicePosition"/> equals
        /// <see cref="NumComputedTokens"/>; any recompute/preemption clears it.
        /// Greedy-deterministic, so consuming it is bit-equivalent to
        /// re-sampling from the logits it summarizes.</summary>
        internal int? PendingDeviceToken;
        internal int PendingDevicePosition;

        /// <summary>Templated-loop detection over this request's reasoning
        /// (<see cref="Scheduling.ReasoningLoopDetector"/>); null when its sampler has no
        /// reasoning channel it can close. Engine-owned, fed committed output only.</summary>
        internal ReasoningLoopDetector? ReasoningLoops
        {
            get
            {
                if (!_reasoningLoopsResolved)
                {
                    _reasoningLoopsResolved = true;
                    if (SamplingConfig?.ThinkingBudget?.CloseOnRepetition == true || SamplingConfig?.MessageThinkingBudget != null)
                        _reasoningLoops = new ReasoningLoopDetector();
                }
                return _reasoningLoops;
            }
        }
        private ReasoningLoopDetector? _reasoningLoops;
        private bool _reasoningLoopsResolved;

        /// <summary>Reasoning closes the engine has logged for stops the sampler turned
        /// into a close (<see cref="TokenSampler.StopsClosedInThinking"/>).</summary>
        internal int LoggedStopClosures;

        /// <summary>The first output token, drawn and streamed as soon as the prompt's last
        /// chunk produced its logits, before the step that forwards it (with speculation
        /// that step is a whole draft-and-verify). Fixed once streamed: every later draw of
        /// the first output token returns it, across preemption and recompute. -1: none.</summary>
        internal int EarlyFirstToken = -1;

        /// <summary><see cref="EarlyFirstToken"/> was already published to the consumer.</summary>
        internal bool EarlyFirstTokenPublished;

        /// <summary>The output tokens up to this many were streamed when they were drawn, before the steps that forward them
        /// (InferenceEngine.StreamAhead), or as the prompt ended: the results of those steps stream none of them again, a step
        /// that is made up for after a preemption or a shortage of memory included.</summary>
        internal int TokensStreamedAhead;

        /// <summary>The request's reply ended when its ending token was drawn, before the step that forwards that token
        /// (InferenceEngine.StreamAhead): the token is streamed and the handle's StreamCompletion set; the step's results
        /// finish the request as before (the retained state then holds the token), streaming nothing more.</summary>
        internal bool StreamEndedAhead;

        /// <summary>Reason the sequence finished, set when <see cref="Status"/>
        /// becomes one of the Finished* values.</summary>
        public string? FinishReason { get; internal set; }

        /// <summary>Optional exception when <see cref="Status"/> is FinishedError.</summary>
        public Exception? Error { get; internal set; }

        /// <summary>Per-step telemetry: when scheduling started for this seq. Its first
        /// admission: re-admission after a preemption leaves it as it was.</summary>
        public DateTime? FirstScheduledAt { get; internal set; }

        /// <summary>When the very first token of generation was produced.</summary>
        public DateTime? FirstTokenAt { get; internal set; }

        /// <summary>Stopwatch timestamp of this sequence's latest output token (0 before the first),
        /// for the inter-token latency metric.</summary>
        internal long LastTokenTimestamp { get; set; }

        /// <summary>
        /// Times the scheduler preempted this sequence: took its blocks back to make room for
        /// others, or parked it again because the model had no device slot for it
        /// (<see cref="ContinuousBatchScheduler.DeferForSequenceSlot"/>). Either way it re-queues
        /// and re-prefills; <see cref="FirstScheduledAt"/> keeps its first admission, so the
        /// trace's queue and prefill phases stay ordered. <see cref="ResetForPreemption"/> leaves
        /// it alone.
        /// </summary>
        public int PreemptionCount { get; internal set; }

        /// <summary>
        /// The span of the request this sequence belongs to, set by the submitter. The engine
        /// links its optional per-step spans (<c>TENSORSHARP_OTEL_TRACE_STEPS</c>) to it; it is
        /// never used as an implicit parent, since the engine thread serves many requests.
        /// </summary>
        public System.Diagnostics.ActivityContext TelemetryContext { get; set; }

        /// <summary>How many tokens were restored from prefix cache (block hash
        /// hits) at admission time. Diagnostic only.</summary>
        public int PrefixCacheReusedTokens { get; internal set; }

        /// <summary>Admission resumed this sequence at its prompt's very end, from a checkpoint
        /// that kept the logits of the prompt's last row (the prefix cache's prompt-end
        /// checkpoint): nothing is left to prefill, and <see cref="LastLogits"/> holds that row
        /// until the first token is drawn from it. Its first step is the decode that forwards
        /// that token.</summary>
        internal bool ResumedAtPromptEnd => OutputTokens.Count == 0 && NumComputedTokens == PromptTokens.Count
            && PrefixCacheReusedTokens == PromptTokens.Count && LastLogits != null;

        /// <summary>Whether the executor has reserved this request's K/V — prompt plus
        /// generation budget — on the cache it runs in. Set by the FIRST prefill chunk,
        /// which for a request continuing an adopted cache is not at token zero.</summary>
        internal bool PrefillReservationTaken { get; set; }

        /// <summary>The tokens a lone prompt's step after the planned one has: the scheduler's own, though the planned one ends at a
        /// checkpoint's boundary or is a first part (<see cref="ISoloPrefillBudgetModel.PromptHeadTokens"/>). 0 for a prompt beside
        /// others: about as many as the planned one's.</summary>
        internal int NextPromptStep { get; set; }

        /// <summary>The slot this request adopted at admission is its conversation's kept state itself, donated by the prefix
        /// cache, not a copy of it (until the executor hands it back, BatchExecutor.HandBackAdoptedState, or preempts it).</summary>
        internal bool HoldsDonatedState { get; set; }

        /// <summary>The running request this waiting one gave its slot back for, and how many tokens that one has to have computed before
        /// this one is looked at again (<see cref="ContinuousBatchScheduler.TakeBackWhatWaitersHold"/>).</summary>
        internal (SequenceState Request, int Tokens)? GaveRoomTo { get; set; }

        /// <summary>Cumulative NextN/MTP speculative-decoding counters for this
        /// request, attached by the executor when speculation arms. Null when
        /// the sequence never ran speculatively. Diagnostic only; the engine
        /// logs it when the request finishes.</summary>
        public SpeculationStats? SpecStats { get; internal set; }

        /// <summary>Why the latest step that could have speculated for this request
        /// did not (a <see cref="SpeculationDeclineReason"/>), while speculation is on.
        /// Read when the request finishes: a request that never speculated reports it
        /// on its <c>inference.speculation</c> span. Null when nothing declined.</summary>
        public string? SpeculationDeclined { get; internal set; }

        // Successful cache-recovery forwards run outside the scheduled step's
        // timer, sometimes while preparing a batch that later declines. Keep
        // their phase times on the request so completion includes them once even
        // if that preparation produces no result for this sequence. Worker-only
        // counters; cache resets and preemption must not erase performed work.
        internal long ReplayPrefillElapsedTicks { get; set; }
        internal long ReplayDecodeElapsedTicks { get; set; }

        /// <summary>TS_DUMP_LOGITS only (<see cref="FirstTokenLogitsDump"/>): every forward that ran
        /// part of this prompt, with the path that served it, so the dump's sidecar can say how the
        /// row it holds was produced. Null, and never allocated, while the dump is off.</summary>
        internal List<PrefillStepTrace>? DumpPrefillSteps { get; private set; }

        /// <summary>TS_DUMP_LOGITS only: this request was submitted inside
        /// <see cref="FirstTokenLogitsDump.Suppress"/> (a warm-up), so its first token is never dumped.
        /// Fixed at construction, on the submitting flow.</summary>
        internal bool ExcludedFromFirstTokenDump { get; }

        internal void NoteDumpPrefillStep(string path, int tokens)
            => (DumpPrefillSteps ??= new List<PrefillStepTrace>()).Add(new PrefillStepTrace(path, tokens));

        /// <summary>True when this sequence reuses the model's LIVE KV cache
        /// directly (its prompt extends exactly the tokens still resident in the
        /// model's cache from the previous request on the same session), instead of
        /// adopting K/V blocks from the prefix-cache pool. The executor keeps the
        /// live cache as-is rather than reset+inject, which is the only correct way
        /// to reuse a prefix longer than a sliding-window model's window (the pooled
        /// snapshot can't faithfully reconstruct the wrapped circular cache).</summary>
        public bool UsesLiveCacheContinuation { get; internal set; }

        /// <summary>True once this sequence's K/V state has been written into
        /// the model's paged storage (via <c>ForwardBatch</c>). Prevents the
        /// executor from later routing the same sequence back through a
        /// per-sequence <c>Forward()</c>, which would write into the disjoint
        /// linear KV cache and corrupt the sequence's attention.</summary>
        public bool KvStateInPagedStorage { get; internal set; }

        /// <summary>Returns the token at logical position <paramref name="pos"/>
        /// (prompt or generated).</summary>
        public int TokenAt(int pos)
        {
            if (pos < PromptTokens.Count) return PromptTokens[pos];
            int outIdx = pos - PromptTokens.Count;
            if (outIdx < OutputTokens.Count) return OutputTokens[outIdx];
            throw new ArgumentOutOfRangeException(nameof(pos));
        }

        public void AdvanceComputedTokens(int n)
        {
            int from = NumComputedTokens;
            NumComputedTokens += n;
            BlockTable.AdvanceTokens(n);
            // Whatever path wrote these positions, a block that holds them is no longer
            // known to be complete in the model's paged arrays; the batched path marks
            // its own writes again right after advancing (BatchExecutor).
            BlockTable.SetHoldsModelPagedKv(from, NumComputedTokens, false);
        }

        /// <summary>Set computed-token counter directly without touching the
        /// block table. Used by the scheduler when admitting a sequence that
        /// reused prefix-cache blocks - the blocks are already populated, so
        /// we mark them as committed without going through AdvanceTokens (which
        /// would double-count against the block table).</summary>
        internal void SetComputedTokensForPrefixAdoption(int n)
        {
            NumComputedTokens = n;
            BlockTable.AdvanceTokens(n);
        }

        /// <summary>Move the computed-token counter BACK to <paramref name="n"/>,
        /// keeping every allocated block. Used when a prefix the scheduler counted as
        /// computed turns out, at execution, to be only partly materialized in the
        /// model (a pooled inject that stopped at a block): the counter and the block
        /// table's token count must describe what the model actually holds before
        /// anything is forwarded on top of it.</summary>
        internal void RevokeComputedTokensTo(int n)
        {
            if (n < 0 || n > NumComputedTokens)
                throw new ArgumentOutOfRangeException(nameof(n));
            NumComputedTokens = n;
            BlockTable.ResetTokensKeepingBlocks();
            BlockTable.AdvanceTokens(n);
        }

        /// <summary>Reset computed-token counter to 0. Called when the
        /// sequence is preempted - its blocks were freed, the next admission
        /// re-prefills from scratch (with the help of the prefix cache): its prompt
        /// and the output it had generated (<see cref="PrefillTarget"/>).</summary>
        internal void ResetForPreemption()
        {
            // Every token a step forwarded is known: re-admission computes them with the prompt, and the next draw comes from the last
            // one's logits, as it would have without the preemption. One drawn for a step that ran nothing (OutputTokenAwaitsForward)
            // stays drawn, and the first decode step after them forwards it; that step's results stream it where it was not streamed
            // when it was drawn (TokensStreamedAhead). Computed again with the others, it was missing from the reply.
            RecomputedOutputTokens = OutputTokens.Count - (OutputTokenAwaitsForward ? 1 : 0);
            NumComputedTokens = 0;
            LastLogits = null;
            PendingDeviceToken = null;
            // A preempted sequence re-prefills on re-admission; any prior live-cache
            // continuation claim is stale (its blocks were freed and the model's live
            // cache has since moved on), so drop it and let admission re-decide.
            UsesLiveCacheContinuation = false;
            HoldsDonatedState = false;
            // And it reserves its K/V again on its first chunk back: the cache it ran in
            // may have been released with it.
            PrefillReservationTaken = false;
            HeldDecodeRestoreBlock = -1;
        }

        /// <summary>Abandon a planned live-cache continuation (see
        /// <see cref="UsesLiveCacheContinuation"/>) when the model's live cache is
        /// no longer usable at execution time. Drops the reused-prefix claim so the
        /// sequence re-prefills from position 0, but KEEPS the already-allocated
        /// blocks (their token counter is reset) so block-table accounting stays
        /// consistent through the re-prefill.</summary>
        internal void ClearLiveCacheContinuation()
        {
            UsesLiveCacheContinuation = false;
            NumComputedTokens = 0;
            PrefixCacheReusedTokens = 0;
            LastLogits = null;
            PendingDeviceToken = null;
            HeldDecodeRestoreBlock = -1;
            BlockTable.ResetTokensKeepingBlocks();
        }

        public void AppendOutputToken(int token)
        {
            OutputTokens.Add(token);
            // Advance the grammar here rather than at the sampler, because this
            // is the one place every committed token passes through: ordinary
            // decode, and each speculative draft the verifier accepts. Advancing
            // at sample time would double-count drafts that are later rejected.
            SamplingConfig?.Grammar?.Accept(token);
        }

        /// <summary>
        /// Shrink the committed-token accounting back to the current total
        /// token count. Called after a speculative step's output tail was
        /// truncated at a mid-batch stop (EOS / max-tokens landing before the
        /// step's last accepted token): the step advanced
        /// <see cref="NumComputedTokens"/> over the WHOLE forwarded batch, but
        /// the discarded tail tokens no longer exist in
        /// <see cref="OutputTokens"/>. Leaving the committed count ahead of
        /// <see cref="NumTotalTokens"/> makes prefix-cache block registration
        /// hash positions past the end of the token list (<see cref="TokenAt"/>
        /// throws <see cref="ArgumentOutOfRangeException"/>). The sequence is
        /// finishing, so the dropped tail's K/V (the model's live cache, or the
        /// about-to-be-freed paged blocks) is irrelevant; only the accounting
        /// must agree. The block table's token counter is left as-is because
        /// the finishing path frees its blocks wholesale via
        /// <see cref="Paged.BlockTable.Clear"/> and never reads the counter in
        /// between.
        /// </summary>
        internal void TrimComputedToTotalTokens()
        {
            int total = NumTotalTokens;
            if (NumComputedTokens > total)
                NumComputedTokens = total;
        }

        public bool ShouldStopForLength() => OutputTokens.Count >= MaxNewTokens;

        public override string ToString()
            => $"Seq({RequestId}, sn={Sn}, status={Status}, prompt={PromptTokens.Count}, out={OutputTokens.Count}, computed={NumComputedTokens})";
    }
}
