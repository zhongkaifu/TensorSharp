// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// The execution capability of the unified execution contract: a model whose every step is one batched forward over
    /// per-request device slots (the shared decoder runtime): prompt chunks and decode tokens of any number of requests run
    /// in the same forward, each request attending to its own slot. There is no shared primary cache, no ownership swap and
    /// no paged migration; the executor serves such a model on <see cref="ExecutionPathKind.Unified"/>. Its requests' state
    /// lives in the model's <see cref="ISequenceStateStore"/> (created, rewound and released through it alone); state reuse
    /// (<see cref="PrefixCache.IPrefixCacheModel"/>) and speculation
    /// (<see cref="TensorSharp.Runtime.Speculative.IBatchedSpeculativeTarget"/>) are optional capabilities beside it. A model
    /// that implements this contract needs neither <see cref="IBatchedPagedModel"/> nor KV state snapshots to be served
    /// (<see cref="EngineServability"/>).
    /// </summary>
    public interface IUnifiedBatchModel : ISequenceStateStore
    {
        /// <summary>False when this load cannot batch over slots (a multi-node pipeline).</summary>
        bool SupportsUnifiedBatching { get; }

        /// <summary>The request's slot, created empty when it has none (a restored prefix already made one), with room
        /// for <paramref name="reserveTokens"/> (its prompt and generation budget: no grow-and-copy mid-stream).
        /// Returns the tokens the slot holds.</summary>
        int EnsureSequenceSlot(string requestId, int reserveTokens);

        /// <summary><see cref="EnsureSequenceSlot(string, int)"/> where the step needs only <paramref name="requiredTokens"/>
        /// (its prompt, its first token and a verify window's slack): a model that sizes slots to the device's memory may hold
        /// less than the reservation and grow the slot when a later step needs it. Others hold the reservation.</summary>
        int ISequenceStateStore.EnsureSequenceSlot(string requestId, int reserveTokens, int requiredTokens) => EnsureSequenceSlot(requestId, reserveTokens);

        /// <summary>One forward: request s's <paramref name="tokens"/>[s] at positions <paramref name="starts"/>[s]
        /// onward, every request's rows together; <paramref name="lastRowLogits"/>[s] its last row's logits. Declines
        /// (false, nothing written) when a request's slot does not continue at its start.
        /// <paramref name="features"/>[s], when given for request s (a buffer of c x the drafter's feature width, c no
        /// more than its rows), receives the drafter features of its LAST c rows (a prompt-conditioned drafter's prefill
        /// needs only the rows its context holds); it is set to null when this forward could not capture them.
        /// A request's tokens are its prompt chunk or its one decode token: a model may attend a prompt chunk with
        /// arithmetic decode rows do not share (a plain and a speculating request prefill through it alike). A caller
        /// forwarding generated tokens as a chunk (a re-forward, a verify) must use another entry.</summary>
        bool TryForwardUnified(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, float[][] lastRowLogits,
            float[][]? features = null);

        /// <summary>
        /// Set by the engine around a step that forwards one request and nothing else. Until it is reset, a forward of that
        /// one request may return a buffer the model reuses for its later outputs (no copy), as its last logits: no other
        /// request's forward runs before the request draws from them, and the engine copies them before any step that
        /// forwards another request runs. Off, the default (another caller's forwards), each request's logits are its own
        /// until its own next forward: a step for another request (a prompt admitted while this one decodes, another
        /// prompt in the same step) must not overwrite logits a request has not drawn from yet.
        /// </summary>
        bool LendsLoneLogits { get => false; set { } }

        /// <summary>
        /// Above 0, a request's prompt is computed alone, in chunks of this many tokens whatever else is running: the engine
        /// forwards each prompt chunk in a step of its own (the step's decode tokens in another) and the scheduler cuts every
        /// prompt, a lone request's too, into chunks of this size (its canonical chunk). A prompt then rounds as it does when
        /// its request runs alone, so concurrent greedy requests answer as their lone runs where the decode steps do too (the
        /// GGML row-invariant steps, TS_GGML_ROW_INVARIANT_DECODE on ggml_cuda). 0 (default): prompts share steps.
        /// </summary>
        int PromptStepsAloneChunk => 0;

        /// <summary>
        /// The most rows of one request a round of a forward takes, for a model that splits a longer prompt chunk into rounds and
        /// computes several prompts faster in rounds they share than one after the other: the scheduler hands a step's tokens out
        /// by it. int.MaxValue (the default) elsewhere: one prompt after the other.
        /// </summary>
        int SequenceRoundRows => int.MaxValue;

        /// <summary>
        /// The most prompt rows a step takes while several requests are in flight, all of theirs together, for a model whose steps
        /// are bounded by the memory they hold until they end. The scheduler reads it where it deals a step's prompt tokens,
        /// beside answers or not. int.MaxValue (the default): the scheduler's own budget. (A lone request's prompt:
        /// <see cref="ISoloPrefillBudgetModel"/>.)
        /// </summary>
        int SharedPromptStepRows => int.MaxValue;

        /// <summary>Whether <see cref="TryForwardUnifiedGreedy"/> picks the tokens on the device (else it is not offered).</summary>
        bool SupportsUnifiedGreedyIds => false;

        /// <summary>Whether the model's greedy head also serves final prompt chunks.</summary>
        bool SupportsUnifiedGreedyPrefill => false;

        /// <summary><see cref="TryForwardUnified"/> for requests that all draw greedily: <paramref name="nextTokens"/>[s] is
        /// request s's last row's largest logit's id (a tie to the lower id), picked where the logits are, so the vocabulary's
        /// logits are not read back. Declines as <see cref="TryForwardUnified"/> does.</summary>
        bool TryForwardUnifiedGreedy(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, int[] nextTokens) => false;

        /// <summary>Whether <see cref="TryForwardUnifiedGreedy(IReadOnlyList{string}, IReadOnlyList{int[]}, int[], int[], IReadOnlyList{int})"/>
        /// takes suppressed tokens (a reply-token policy's) on the device.</summary>
        bool SupportsUnifiedGreedySuppression => false;

        /// <summary><see cref="TryForwardUnifiedGreedy(IReadOnlyList{string}, IReadOnlyList{int[]}, int[], int[])"/> with every
        /// request's <paramref name="suppressed"/> tokens never picked (their logits -inf, as TokenSampler sets them). A model
        /// without <see cref="SupportsUnifiedGreedySuppression"/> declines any.</summary>
        bool TryForwardUnifiedGreedy(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, int[] nextTokens,
            IReadOnlyList<int> suppressed)
            => suppressed is not { Count: > 0 } && TryForwardUnifiedGreedy(requestIds, tokens, starts, nextTokens);

        /// <summary>Whether <see cref="TryForwardUnifiedGreedyRows"/> picks some requests' tokens on the device in a forward that
        /// reads the other requests' logits back (else it is not offered).</summary>
        bool SupportsUnifiedGreedyRows => false;

        /// <summary>
        /// <see cref="TryForwardUnified"/> whose output each request chooses, in one forward: where <paramref name="greedy"/>[s],
        /// <paramref name="nextTokens"/>[s] is request s's last row's largest logit's id over <paramref name="suppressed"/>
        /// (their logits -inf, as TokenSampler sets them; null or empty for none), picked where the logits are as
        /// <see cref="TryForwardUnifiedGreedy(IReadOnlyList{string}, IReadOnlyList{int[]}, int[], int[], IReadOnlyList{int})"/>
        /// picks it, and <paramref name="lastRowLogits"/>[s] is left null; elsewhere <paramref name="lastRowLogits"/>[s] is the
        /// last row's logits, the request's own until its next forward, as <see cref="TryForwardUnified"/> gives them. Only those
        /// rows' logits are read back: seven greedy requests beside one that samples had read back all eight rows (4 MiB a step
        /// of a 131,072-token vocabulary, where one row is 512 KiB). A model without <see cref="SupportsUnifiedGreedySuppression"/>
        /// declines any suppressed tokens; otherwise it declines as <see cref="TryForwardUnified"/> does.
        /// </summary>
        bool TryForwardUnifiedGreedyRows(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts, bool[] greedy,
            int[] nextTokens, float[][] lastRowLogits, IReadOnlyList<int>? suppressed = null) => false;

        /// <summary>Whether <see cref="TryForwardUnifiedRows"/> serves (requests driven by an
        /// <see cref="ISequenceStepDriver"/> need it).</summary>
        bool SupportsUnifiedRowIO => false;

        /// <summary>Whether an intermediate plain-text prompt chunk can omit its head via
        /// <see cref="TryForwardUnifiedRows"/> with all logits and hidden outputs disabled, while retaining the
        /// model's prefill execution path. Requires <see cref="SupportsUnifiedRowIO"/>.</summary>
        bool SupportsUnifiedPrefillWithoutLogits => false;

        /// <summary>
        /// <see cref="TryForwardUnified"/> with per-request row input and output: <paramref name="inputRows"/>[s], when set,
        /// is decoded in place of the embedding of request s's LAST row (the model's embedding width, unscaled);
        /// <paramref name="lastRowLogits"/>[s] receives the last row's logits only where <paramref name="wantLogits"/>[s]
        /// (else it may stay null: a step no request wants logits from skips the LM head); <paramref name="lastHidden"/>[s],
        /// when given (a buffer of the embedding width), receives the last row's final hidden row (after the final norm,
        /// before the head). Declines as <see cref="TryForwardUnified"/> does.
        /// </summary>
        bool TryForwardUnifiedRows(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> tokens, int[] starts,
            float[]?[] inputRows, bool[] wantLogits, float[][] lastRowLogits, float[]?[] lastHidden) => false;

        /// <summary>A request with pending media embeddings runs its prompt chunk on its own slot through the model's
        /// media path; the last row's logits.</summary>
        float[] ForwardUnifiedMedia(string requestId, int[] tokens, int start);

        /// <summary><see cref="ForwardUnifiedMedia"/> that also writes the last row's final hidden row into
        /// <paramref name="lastHidden"/> (a buffer of the embedding width): a driven request's prompt with media
        /// (<see cref="SupportsUnifiedRowIO"/>).</summary>
        float[] ForwardUnifiedMediaRows(string requestId, int[] tokens, int start, float[] lastHidden)
            => throw new NotSupportedException("This model's media prompts do not return the final hidden row.");

        /// <summary>
        /// The media just queued on the model for request <paramref name="requestId"/>'s prompt chunk from position <paramref name="start"/> on
        /// (<see cref="IMultimodalInjector.QueuePromptEmbeddingsForSlice"/>) become the request's own until <see cref="DropMediaRows"/>: the forwards over
        /// several requests write them over the rows of the tokens they stand for, so the chunk runs in the step's one forward. False, everything still
        /// queued, where the chunk needs a forward of its own (<see cref="ForwardUnifiedMedia"/>): a position table drives its rows, its media read one
        /// another, or the model does not say that they may share a step (the default).
        /// </summary>
        bool TryTakeMediaRows(string requestId, int start) => false;

        /// <summary>The step is over: forgets the media of <see cref="TryTakeMediaRows"/>.</summary>
        void DropMediaRows() { }

        /// <summary>What the last step left queued for the device (a recurrent state's commit, held back for the next draft to go
        /// ahead of it) runs now, and has run when this returns: no step follows soon.</summary>
        void FinishQueuedWork() { }

        /// <summary>One short slice of work the model does while the engine has nothing to run (it prepares what the next
        /// requests would otherwise wait for); the engine calls again while it stays idle and this returns true.</summary>
        bool RunIdleSlice() => false;
    }
}
