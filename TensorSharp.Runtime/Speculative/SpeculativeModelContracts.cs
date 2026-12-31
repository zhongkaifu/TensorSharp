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
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Runtime.Speculative
{
    // ========================================================================
    // Speculative decoding is split into THREE independent layers. Keeping them
    // apart is what lets a new model reuse every algorithm, and a new algorithm
    // reuse every model:
    //
    //     Model architecture   !=   Speculation algorithm   !=   Speculator weights
    //     (ISpeculativeTarget)      (ISpeculator)                (IDraftHead impl)
    //
    //   1. MODEL ARCHITECTURE - what the trunk can do: forward several tokens
    //      at once with per-row logits, tap the hidden state of every row, and
    //      undo a rejected window. That is ISpeculativeTarget, and it is the
    //      only thing a model MUST implement to speculate at all (an n-gram
    //      drafter needs nothing else).
    //
    //   2. SPECULATION ALGORITHM - how the next few tokens are guessed:
    //      ISpeculator (see ISpeculator.cs). Model-agnostic by construction;
    //      the shared draft/verify/rollback loop in SpeculativeExecution never
    //      names an algorithm.
    //
    //   3. SPECULATOR WEIGHTS - the learned drafter a checkpoint happens to
    //      carry (a NextN/MTP block, a DSpark or DFlash block drafter, an
    //      EAGLE head). That is IDraftHead: a thin, model-specific adapter
    //      over weights that cannot transfer between target models.
    //
    // A model that ships its own drafter implements both role interfaces on the
    // same class (ISpeculativeModel is the convenience alias); a model with no
    // drafter implements only ISpeculativeTarget and still gets every
    // weight-free algorithm.
    // ========================================================================

    /// <summary>
    /// Layer 1 - the TARGET MODEL adapter. Everything the shared speculative
    /// loop needs from the trunk, and nothing about how tokens are drafted.
    ///
    /// Two capabilities together make verification possible:
    ///   * <see cref="SpecForward"/> verifies K+1 tokens and returns per-row
    ///     logits plus, optionally, the per-row hidden state a learned drafter
    ///     chains from. The target may divide the window into smaller batches
    ///     to preserve its decoding arithmetic; speed depends on that executor;
    ///   * the rollback trio (<see cref="SpecSnapshotRecurrentState"/> /
    ///     <see cref="SpecRestoreRecurrentState"/> / <see cref="SpecRewindCache"/>)
    ///     undoes the rejected tail of that batch.
    /// </summary>
    public interface ISpeculativeTarget : IModelArchitecture
    {
        /// <summary>
        /// True when speculation is expected to be PROFITABLE on the current
        /// backend - i.e. the model can drive its accelerated multi-token
        /// verify/draft kernels. When false the verify (seqLen=K+1) and the
        /// draft fall to the per-op fallback, which does not amortize the trunk
        /// over the speculative window and makes speculation net-negative; the
        /// executor then serves the sequence with the normal (fast) decode path
        /// instead of arming speculation. Default true (backends/models that
        /// always have their accelerated path, or where the per-op path still
        /// wins).
        /// </summary>
        bool SpeculationProfitable => true;

        /// <summary>Model/backend capability for the measured native fixed K7
        /// profile. False by default; the factory also requires the target's own
        /// block head, K7/pMin0 and a caller-qualified greedy request.</summary>
        bool SpecPrefersFixedCostGovernor => false;

        /// <summary>
        /// A plain-greedy request's text follows its speculation schedule on this target (its verify rows may round apart
        /// from its decode rows, so a near-tied argmax can flip with the step a row is computed in), so that schedule must
        /// not follow wall-clock measurements: the factory then runs a qualified greedy request's own block drafter without
        /// the cost governor (every step drafts; the drafter's confidence gate decides how far), and sends of the same
        /// request emit the same text. False by default: the governor's measured schedule (whose verdicts follow timing).
        /// </summary>
        bool SpecGreedyScheduleIsTimingFree => false;

        /// <summary>
        /// Non-null when this trunk must not speculate at all, with the reason in
        /// operator words. Unlike <see cref="SpeculationProfitable"/> (a speed
        /// judgment) this is a CORRECTNESS refusal: the trunk's multi-token verify
        /// cannot reproduce the logits its own single-token decode produces, so a
        /// speculative stream would diverge from plain greedy decoding. The engine
        /// then serves every request with plain decoding and says why, once.
        /// Default null (speculation allowed).
        /// </summary>
        string? SpeculationRefusal => null;

        /// <summary>Trunk tokens currently committed to the model's live KV cache.</summary>
        int CacheSeqLen { get; }

        /// <summary>Maximum trunk context length.</summary>
        new int MaxContextLength { get; }

        /// <summary>
        /// Width of one row of the hidden state the trunk taps for a learned
        /// drafter (<see cref="SpecForward"/>'s hAllOut). Defaults to the
        /// model's hidden size; block drafters that consume several
        /// concatenated layers (DeepSeek V4's DSpark, Muse-Glimmer's DFlash)
        /// report a wider row.
        /// </summary>
        int SpecFeatureSize => Config.HiddenSize;

        /// <summary>
        /// True when the drafter reads the taps of every committed row from the
        /// model's own state (prefill, plain steps and commits all write them), so
        /// the carried feature row is a placeholder: a plain prefill, a prefix
        /// reuse or a gap leaves no carry to recapture with a plain step first.
        /// </summary>
        bool SpecCarryOnDevice => false;

        /// <summary>
        /// What a speculative step costs on this model, drafter and device, measured once and kept on disk
        /// (<see cref="SpeculationCostTable"/>); null where none was measured (a target that cannot calibrate, a load
        /// without warm-up). With one, the unified step sizes its drafts and windows from it
        /// (<see cref="SpeculationYieldPolicy"/>); without, the speculator's own window and gate apply.
        /// </summary>
        SpeculationCostTable? SpecCostTable => null;

        /// <summary>Prompt-prefill chunk the model prefers for speculative
        /// prefill (0 = let the caller choose). Models whose trunk re-reads
        /// per-expert weights once per micro-batch want whole micro-batches.</summary>
        int SpecPrefillChunkSize => 0;

        /// <summary>
        /// Hard limit on drafted tokens in one verification window. Verification
        /// also forwards its pending anchor, so its width is this limit plus one.
        /// Unlike the preferred windows below, this cache/backend correctness
        /// bound also applies to explicit --spec-draft values and custom algorithms.
        /// Zero permits only plain steps; the default imposes no additional limit.
        /// Prompt prefill is governed separately by <see cref="SpecPrefillChunkSize"/>.
        /// </summary>
        int SpecMaxDraftTokens => int.MaxValue;

        /// <summary>
        /// Draft window this trunk would rather have by DEFAULT, or 0 for "no
        /// preference". It replaces the default, narrower or wider (Muse-Glimmer's
        /// MLX verify costs the same at 2 and 16 rows); an explicit
        /// <c>--spec-draft</c> overrides it within <see cref="SpecMaxDraftTokens"/>.
        ///
        /// This exists because the cost of a wide window is a property of the
        /// TRUNK, not of the drafter. On a model with recurrent state a verify
        /// over N rows runs the chunked recurrent scan instead of the single-token
        /// update, AND a partial rejection has to restore that state and re-advance
        /// over the accepted prefix - so the marginal token of window costs far
        /// more than it does on a dense-attention trunk, where the verify's own KV
        /// writes are reusable and the rollback is a position rewind. Measured on
        /// Qwen3.8-27B: the default window 8 gave 9.4 tok/s against 15.5 at 3,
        /// with the same drafter and the same acceptance per position.
        /// </summary>
        int SpecPreferredDraftWindow => 0;

        /// <summary>
        /// Cap on drafts for the SINGLE-sequence verify only, below the draft budget a
        /// batched verify (<see cref="IBatchedSpeculativeTarget"/>) may spend. On a
        /// recurrent trunk the single-sequence verify keeps one state snapshot per
        /// row, so its cost grows with the window, while the batched verify replays
        /// only the accepted prefix and costs about the same at 8 rows as at 4.
        /// Default: no extra cap.
        /// </summary>
        int SpecSoloMaxDraftTokens => int.MaxValue;

        /// <summary>
        /// Why <see cref="SpecSoloMaxDraftTokens"/> is below the requested draft count, and how to
        /// lift it, for the one warning the executor logs when it lowers a request (no silent caps).
        /// </summary>
        string? SpecSoloDraftCapReason => null;

        /// <summary>
        /// Optional default specifically for weight-free n-gram drafting. A positive
        /// value may exceed the shared default when a wider verification batch uses
        /// a faster backend kernel. Explicit --spec-draft still wins within
        /// <see cref="SpecMaxDraftTokens"/>; zero keeps
        /// the general trunk preference. Learned drafters keep their own policy.
        /// </summary>
        int SpecPreferredNGramDraftWindow => 0;

        /// <summary>
        /// Default cumulative confidence gate this trunk wants for a BLOCK drafter
        /// (<see cref="BlockDraftSpeculator.MinDraftProb"/>), or NaN for the
        /// algorithm's own default. Like the window preference it only replaces a
        /// default: an explicit <c>--spec-pmin</c> always wins. The block default is
        /// tuned where an extra verify row is expensive (a sparse-MoE trunk); where a
        /// verify row is nearly free, gating drafts away costs more than it saves.
        /// </summary>
        float SpecPreferredBlockGate => float.NaN;

        /// <summary>
        /// Default per-token confidence gate this trunk wants for a learned PER-TOKEN head
        /// (<see cref="DraftHeadSpeculator.MinDraftProb"/>), or NaN for the algorithm's own default
        /// (<see cref="DraftHeadSpeculator.DefaultGate"/>). Like the window preference it only replaces a
        /// default: an explicit <c>--spec-pmin</c> always wins. Where each verify row costs a sizeable share of a
        /// decode step (a sparse-MoE trunk whose rows each route their own experts), a draft the head is unsure of
        /// costs more than it saves.
        /// </summary>
        float SpecPreferredDraftGate => float.NaN;

        /// <summary>
        /// True when a verify batch has already written reusable attention KV for
        /// EVERY token it processed (so the accepted prefix's KV is correct in the
        /// live cache), and the model has no recurrent state that a re-forward would
        /// need to advance. When true the executor skips the redundant kept-prefix
        /// re-forward on partial acceptance and simply rewinds the cache position to
        /// keep the verify's writes - the dominant rollback cost on long contexts.
        /// Default false (the re-forward path) so recurrent models (e.g. Qwen 3.5
        /// GatedDeltaNet) are unaffected.
        /// </summary>
        bool SpecVerifyPersistsAcceptedKv => false;
        /// <summary>
        /// True when a plain single-token step inside a speculative session may run
        /// through the model's ordinary <see cref="IModelArchitecture.Forward"/>
        /// instead of a one-row <see cref="SpecForward"/>. Only a trunk whose two
        /// paths leave IDENTICAL state behind can say so - Gemma 4, where both run
        /// the same fused decode kernel over the same cache and differ only in
        /// whether the LM head is folded into the graph. A trunk with recurrent
        /// state that its verify graph and its decode graph keep in different
        /// device buffers (Qwen 3.5's GatedDeltaNet) must leave this false.
        /// </summary>
        bool SpecPlainStepUsesForward => false;

        /// <summary>
        /// The linear <see cref="SpecForward"/> path consumes queued image/audio
        /// embeddings and their position metadata exactly as ordinary Forward does.
        /// The scheduler may then capture the entire multimodal prefill for a learned
        /// head that cannot resume after a gap. Batched speculative trunks retain
        /// their separate multimodal restriction. Opt in only when both embedding
        /// injection and the draft head's positions are supported.
        /// </summary>
        bool SpecSupportsMultimodalPrefill => false;

        /// <summary>
        /// True when the model's own decode (<see cref="SpecPlainStepUsesForward"/>) and
        /// its speculative forward keep the recurrent state in different device
        /// families, so that alternating between them costs a state drain and re-seed
        /// each way (Qwen 3.5: the fused decode graph's resident slot against the
        /// verify graph's slices, ~50 MB per direction on the 9B, ~150 MB on the 27B). The trunk then takes
        /// the model's decode only for PARKED plain steps - a long run of them - and
        /// keeps an ordinary no-proposal plain step inside the speculative family.
        /// False (the default, Gemma 4) means both steps share one cache and the
        /// cheaper decode serves every plain step.
        /// </summary>
        bool SpecPlainStepCostsFamilySwitch => false;
        /// <summary>
        /// True when <see cref="SpecForward"/> operates on whatever cache the model has
        /// bound at the moment - a per-request fused holder included - rather than on
        /// the model's primary linear cache alone. Only such a trunk may speculate for
        /// a request served from a holder (a checkpoint clone, a retained
        /// conversation): Gemma 4's forward reads the active arrays, so it qualifies;
        /// Qwen 3.5's speculative session re-seats its recurrent state against the
        /// primary cache, and running it on a bound holder left the holder unbound and
        /// the request lost at position 0.
        /// </summary>
        bool SpecTrunkFollowsBoundCache => false;

        /// <summary>
        /// Trunk forward identical to <see cref="IModelArchitecture.Forward"/>
        /// but additionally captures the post-final-norm hidden state of every
        /// row into <paramref name="hAllOut"/> (n*<see cref="SpecFeatureSize"/>
        /// floats; may be null when the drafter needs no hidden state) and, when
        /// <paramref name="allLogitsRows"/> is set, LM-head logits for every
        /// row into <paramref name="logitsOut"/> (n*vocab floats) instead of
        /// only the last row. Advances the KV caches like Forward().
        /// </summary>
        void SpecForward(int[] tokens, float[]? hAllOut, float[] logitsOut, bool allLogitsRows);

        /// <summary>
        /// <see cref="SpecForward"/> of a prompt chunk (the last row's logits): the speculative prefill
        /// (<see cref="SpeculativeExecution.PrefillStep"/>). A model may attend a prompt chunk with arithmetic decode
        /// rows and verify windows do not share, as long as a plain request's prefill of the same chunk does too
        /// (the speculative contract compares the two); a verify, a re-forward of kept rows and a plain step stay on
        /// <see cref="SpecForward"/>.
        /// </summary>
        void SpecForwardPrompt(int[] tokens, float[]? hAllOut, float[] logitsOut)
            => SpecForward(tokens, hAllOut, logitsOut, allLogitsRows: false);

        /// <summary>Optional verify with the same state/hidden-row semantics as
        /// <see cref="SpecForward"/>, returning each raw row's first-max token instead
        /// of host logits. Only a caller whose sampler is plain greedy may use it;
        /// forced thinking tokens and stop checks remain the caller's responsibility.
        /// False MUST leave all model state and output buffers untouched. A failed
        /// forward throws and must never be retried as a full-logit forward.</summary>
        bool TrySpecForwardGreedyVerify(int[] tokens, float[]? hAllOut, int[] drawnOut) => false;

        /// <summary>Pre-grow the KV caches to cover a full speculative window
        /// (growing mid-draft would drop drafter rows written past the trunk
        /// position).</summary>
        void SpecEnsureCapacity(int requiredSeqLen);

        /// <summary>Snapshot the recurrent (GDN/SSM) state before a verify batch.</summary>
        void SpecSnapshotRecurrentState();

        /// <summary>
        /// How much of the verify that just ran was accepted, delivered on every
        /// speculative step (full acceptance included) before any rollback happens.
        /// A trunk that left post-verify state on the device until the accept count
        /// was known settles it here. Default: nothing to do.
        /// </summary>
        void SpecOnVerifyAccepted(int acceptedRows, int verifyRows) { }

        /// <summary>Restore the recurrent state captured by <see cref="SpecSnapshotRecurrentState"/>.</summary>
        void SpecRestoreRecurrentState();

        /// <summary>Rewind the attention KV position counter after rejected
        /// speculative tokens (no data movement needed).</summary>
        void SpecRewindCache(int length);
    }

    /// <summary>How a learned draft head proposes tokens - the one fact the
    /// factory needs to pick the matching <see cref="ISpeculator"/>.</summary>
    public enum DraftHeadKind
    {
        /// <summary>No usable drafter in the loaded weights. Weight-free
        /// algorithms (n-gram) still work.</summary>
        None,

        /// <summary>One token per pass, chaining its own hidden output into the
        /// next pass: a NextN/MTP block (Qwen 3.6, GLM-5.2, Gemma 4's separate
        /// assistant GGUF), or an EAGLE-style head.</summary>
        PerToken,

        /// <summary>A whole block per pass, semi-autoregressively, with a
        /// confidence head scoring each position: DeepSeek V4's DSpark,
        /// Muse-Glimmer's DFlash.</summary>
        Block,
    }

    /// <summary>
    /// Layer 3 - the SPECULATOR WEIGHTS a checkpoint carries, behind a thin
    /// model-specific adapter. These weights are trained against one target
    /// model and do not transfer (hidden-state distribution, tokenizer,
    /// embedding and LM head all differ), which is exactly why they sit behind
    /// their own interface instead of inside the algorithm.
    ///
    /// A model with no drafter simply reports <see cref="DraftHeadKind.None"/>;
    /// it can still be sped up by a weight-free speculator.
    /// </summary>
    public interface IDraftHead
    {
        /// <summary>How this head drafts, or <see cref="DraftHeadKind.None"/>
        /// when the loaded weights carry no usable drafter.</summary>
        DraftHeadKind DraftHeadKind { get; }

        /// <summary>True when the loaded weights contain a usable drafter.</summary>
        bool HasDraftHead => DraftHeadKind != DraftHeadKind.None;

        /// <summary>Tokens a <see cref="DraftHeadKind.Block"/> head emits per
        /// pass (its trained block size); 0 for a per-token head.</summary>
        int DraftBlockSize => 0;

        /// <summary>
        /// True when a <see cref="DraftHeadKind.Block"/> head's attention is causal inside
        /// the block (DSpine), so the first w rows of its block ARE a w-row block: the
        /// speculator then drafts only the rows a step can verify instead of the trained
        /// block. False for DFlash / DFlash2, whose block attention is non-causal - a
        /// narrower block drafts different tokens there, so they always draft the whole
        /// block and the speculator takes its prefix.
        /// </summary>
        bool DraftBlockIsCausal => false;

        /// <summary>
        /// True when a <see cref="DraftHeadKind.Block"/> head drafts only the rows its verify window can take, not its trained
        /// block: the anchor and one row a proposal (<see cref="BlockDraftSpeculator"/> hands it buffers that wide). A causal
        /// block (<see cref="DraftBlockIsCausal"/>) is sized to each step's own cap, its first w rows being a w-row block; a
        /// block whose layers attend inside it both ways to the execution's draft window (its MaxDraftTokens), the same width
        /// every step, so a request drafts the same block alone or beside others. It then drafts from fewer mask rows than it
        /// was trained on, which is how Magnitude serves its DFlash, DFlash2 and DSpark drafters
        /// (DraftDefinition::block_rows: the block through its last proposing row, as serving engines size it to the verify
        /// window).
        /// </summary>
        bool DraftBlockFitsWindow => DraftBlockIsCausal;

        /// <summary>
        /// True when <see cref="ISpeculativeTarget.SpecForward"/> replays this
        /// head's own state for every row it processes, so prompt prefill needs
        /// neither per-row hidden states nor a <see cref="DraftCatchUp"/> call.
        /// Prefill then runs as ONE call and keeps the trunk's micro-batch
        /// pipelining instead of stalling on a readback per chunk.
        ///
        /// Implementations must honour the buffer-size contract this implies:
        /// when <c>hAllOut</c> is too small to hold one row per token,
        /// <see cref="ISpeculativeTarget.SpecForward"/> fills only its first
        /// row, with the hidden state of the LAST token it processed.
        /// </summary>
        bool DraftSelfCatchUp => false;

        /// <summary>Trailing committed positions the head's private state keeps (a
        /// sliding KV ring); <see cref="int.MaxValue"/> when it keeps all of them.</summary>
        int DraftContextRows => int.MaxValue;
        /// <summary>
        /// True when this head can safely restart at any trunk position, including
        /// right after a request
        /// adopted a KV prefix it never saw (the previous turn of a chat, a shared
        /// system-prompt checkpoint, a prefix-cache hit). This includes stateless
        /// heads and heads that explicitly reset their private cache to a valid
        /// suffix. A stateful head must never read unwritten or stale prefix rows.
        /// A head that says true must accept a <see cref="DraftCatchUp"/> whose hidden
        /// rows are null: that reports a gap ending at startPos + tokens.Length.
        /// The executor captures a fresh trunk hidden row before proposing again.
        /// </summary>
        bool DraftHeadResumesAfterGap => false;

        /// <summary>
        /// True when the head's drafts condition on the prompt's rows, so a request whose
        /// prompt prefills from position 0 reads it through its speculative context (the
        /// head replays every prompt row) even when the head could restart after a gap
        /// (<see cref="DraftHeadResumesAfterGap"/>) at the first decode step instead.
        /// </summary>
        bool DraftHeadConditionsOnPrompt => false;

        /// <summary>
        /// A speculating request's prompt runs on the plain path (it does not read through the speculative context
        /// because the head keeps itself in step with the trunk, <see cref="DraftSelfCatchUp"/>): the head takes the
        /// request's next prompt chunk's rows as the trunk forwards them, so its drafts condition on the prompt. Called
        /// before each such chunk, with the request's id on a model that keeps a cache per request, or null for the
        /// model's primary cache; a head that follows every forward anyway ignores it.
        /// </summary>
        void FollowPlainPrompt(string? requestId) { }

        /// <summary>
        /// <see cref="FollowPlainPrompt(string?)"/> knowing the prompt's end (<paramref name="promptEnd"/>, the position after
        /// its last token): a head whose context keeps only the trailing positions (<see cref="DraftContextRows"/>, a block
        /// drafter's ring) takes only the chunk's rows it still holds when the prompt ends.
        /// </summary>
        void FollowPlainPrompt(string? requestId, int promptEnd) => FollowPlainPrompt(requestId);

        /// <summary>
        /// A prompt chunk of a request that does not speculate (one token to emit, or speculation declined for it), read on
        /// the plain path: a head that keeps itself in step with the trunk (<see cref="DraftSelfCatchUp"/>) and whose context
        /// outlives the request (<see cref="IPerRequestDraftState.KeepDraftState"/>) takes the chunk's rows as the trunk
        /// forwards them, over the request's own drafter state where one is free (a speculating request never loses its
        /// own), so that a later turn reusing this prompt's cache drafts over the conversation instead of over nothing. A
        /// head does so only where its context costs a bounded share of the forward (a block drafter's ring takes a prompt's
        /// last <see cref="DraftContextRows"/> rows). Called before each such chunk; default: nothing.
        /// </summary>
        void FollowUnspeculatedPrompt(string requestId, int promptEnd) { }

        /// <summary>
        /// The trunk's features of the row before <paramref name="position"/> (the carry a draft there chains from, as the
        /// speculator's catch-up pairs them) when the head took that row as the trunk forwarded it (<see cref="DraftSelfCatchUp"/>:
        /// the last row of a prompt read on the plain path) and nothing it holds was written since: copied into
        /// <paramref name="carry"/> (<see cref="ISpeculativeTarget.SpecFeatureSize"/> floats), and true. Over the bound drafter
        /// state (<see cref="IPerRequestDraftState.BindDraftState"/>). The first decode step after such a prompt then drafts
        /// instead of running plainly to capture its carry, while the prompt's steps stay the plain ones. Also true, with
        /// <paramref name="carry"/> left as it is, when the drafter's state holds the carried row itself (a batched verify kept
        /// it in step, <see cref="IBatchedSpeculativeTarget.BatchedSpecVerifyKeepsDrafter"/>). Default false.
        /// </summary>
        bool TryTakeHeldCarry(int position, float[] carry) => false;

        /// <summary>One per-token draft step at <paramref name="pos"/>: consume
        /// (token, previous hidden), fill next-token logits and the chained
        /// hidden state. Only called for <see cref="DraftHeadKind.PerToken"/>.</summary>
        void DraftStep(int token, float[] hPrev, int pos, float[] logitsOut, float[] hOut)
            => throw new NotSupportedException("This draft head does not draft one token at a time.");

        /// <summary>
        /// Drafts one block at <paramref name="position"/> (the position of
        /// <paramref name="lastToken"/>, which is not yet in the trunk cache),
        /// given the trunk hidden state of the position before it. Writes the
        /// drafted tokens to <paramref name="draftOut"/> and their predicted
        /// acceptance probabilities to <paramref name="confOut"/>, and returns
        /// how many it produced. Only called for <see cref="DraftHeadKind.Block"/>.
        /// </summary>
        int DraftBlock(int lastToken, float[]? hPrev, int position, int[] draftOut, float[] confOut) => 0;

        /// <summary>
        /// <see cref="DraftBlock"/> that hands over what its pass knows of every position instead of the chain it would propose
        /// (<see cref="DraftLattice"/>): at most <paramref name="width"/> positions, each with its candidates, for a tree of
        /// proposals to grow from (<see cref="DraftTree"/>). Null with nothing drafted where the head only makes chains, now or at
        /// all; the caller then asks for one.
        /// </summary>
        DraftLattice? DraftBlockLattice(int lastToken, float[]? hPrev, int position, int width) => null;

        /// <summary>Replay verified trunk tokens through the draft head so its
        /// KV cache tracks exact trunk hidden states (llama.cpp's draft-mtp
        /// process()). Row k of <paramref name="hRows"/> is the hidden state of
        /// the token PRECEDING tokens[k].</summary>
        void DraftCatchUp(int[] tokens, float[]? hRows, int startPos);

        /// <summary>
        /// True when this head can replay the verified tokens AND take the first
        /// draft step in ONE pass, via <see cref="DraftCatchUpAndStep"/>.
        ///
        /// This is what llama.cpp's draft-mtp does: it runs its block over
        /// <c>n_accepted + 1</c> rows rather than a catch-up pass followed by a
        /// separate first draft. On a head whose per-call cost is mostly fixed
        /// (a whole extra graph, its own launch and readback), that is one call
        /// saved per speculative step - measured at 6.4 ms of a 100 ms step on
        /// Qwen 3.8, i.e. the entire remaining gap to llama.cpp.
        /// </summary>
        bool SupportsFusedCatchUpStep => false;

        /// <summary>
        /// Replay verified trunk tokens and take the first draft step in one
        /// pass. <paramref name="tokens"/> is the verified run followed by the
        /// token the next draft starts from, so the last entry is NOT a replay;
        /// row k of <paramref name="hRows"/> is the hidden state of the token
        /// preceding tokens[k], as in <see cref="DraftCatchUp"/>. Fills
        /// <paramref name="logitsOut"/> and <paramref name="hOut"/> from the LAST
        /// row - byte-identical to what
        /// <c>DraftCatchUp(tokens[..^1], ...)</c> followed by
        /// <c>DraftStep(tokens[^1], ...)</c> would produce, because the block is
        /// causal over its own KV and the last row therefore sees exactly the
        /// replayed rows either way.
        /// Only called when <see cref="SupportsFusedCatchUpStep"/> is true.
        /// </summary>
        void DraftCatchUpAndStep(int[] tokens, float[] hRows, int startPos,
            float[] logitsOut, float[] hOut)
            => throw new NotSupportedException(
                "This draft head cannot fuse its catch-up with the first draft step.");

        /// <summary>
        /// True when this head can run a whole per-token draft chain on its device, via <see cref="DraftChain"/>: the
        /// speculator then makes one call per window instead of one per draft, and never reads draft logits. Used only
        /// when the draft distribution is not adjusted (no penalties), since the chain picks each step's first maximum.
        /// </summary>
        bool SupportsDraftChain => false;

        /// <summary>
        /// <see cref="DraftCatchUpAndStep"/> (or, for a single token, <see cref="DraftStep"/>) followed by up to
        /// <paramref name="maxTokens"/> - 1 further steps, each fed the previous step's first-max token and the head's own
        /// hidden output on the device. Writes each step's token to <paramref name="draftOut"/> and its confidence (the
        /// top-1 probability over the step's 10 largest logits, the per-token gate's measure) to
        /// <paramref name="probOut"/>, and returns the steps run (at most <paramref name="maxTokens"/>). A head may stop after
        /// the first step whose confidence is below <paramref name="stopBelow"/> (the speculator keeps no draft past it). The
        /// head's own state then covers every step's row; later calls start at or before positions it holds.
        /// </summary>
        int DraftChain(int[] tokens, float[] hRows, int startPos, int maxTokens, int[] draftOut, float[] probOut, float stopBelow = 0f) => 0;
    }

    /// <summary>Convenience alias for the common case: a model that is its own
    /// speculative target AND ships its own draft head.</summary>
    public interface ISpeculativeModel : ISpeculativeTarget, IDraftHead { }

    /// <summary>
    /// A drafter that keeps one state per request (a DFlash ring is the context of ONE sequence). Concurrent
    /// requests that speculate - in a batched verify, or taking turns at solo speculative steps - each bind their own
    /// before drafting, so one request's drafts never read another's context.
    ///
    /// The state is the context of a sequence, which outlives the request that wrote it: a finished request's state is
    /// kept (<see cref="KeepDraftState"/>) and a later request whose tokens begin with the ones it covers continues it
    /// (<see cref="ContinueDraftState"/>) - the next turn of a conversation, over the cache it reuses. The runtime matches
    /// the tokens (and media, and cache scopes) as its prefix reuse does; the drafter keeps the state.
    /// </summary>
    public interface IPerRequestDraftState
    {
        /// <summary>Point the drafter's per-sequence state at
        /// <paramref name="requestId"/> (created on first use); null selects the shared state.</summary>
        void BindDraftState(string? requestId);

        /// <summary>How many of a request's last tokens the drafter reads before it drafts (<see cref="NoteDraftText"/>); 0, the
        /// default: none.</summary>
        int DraftTextTokens => 0;

        /// <summary>
        /// The text a request's next draft goes on from ends with <paramref name="lastTokens"/>, the token it drafts after the
        /// last of them (at most <see cref="DraftTextTokens"/>). A drafter's head may score the part of the vocabulary such text stays in,
        /// in place of all of it: the verify scores every token, so only its proposals can differ. Over the bound state
        /// (<see cref="BindDraftState"/>); a request that gives none drafts from the whole vocabulary.
        /// </summary>
        void NoteDraftText(ReadOnlySpan<int> lastTokens) { }

        /// <summary>Return <paramref name="requestId"/>'s drafter state.</summary>
        void ReleaseDraftState(string requestId);

        /// <summary>
        /// <paramref name="requestId"/> is over: keep its drafter state as the context of its sequence's first positions,
        /// for a later request that continues the sequence (<see cref="ContinueDraftState"/>), until the drafter needs the
        /// storage for another request (the oldest kept first). Returns how many of the sequence's first positions the state
        /// covers, or 0 when it keeps none (the state is released as <see cref="ReleaseDraftState"/> releases it).
        /// </summary>
        int KeepDraftState(string requestId)
        {
            ReleaseDraftState(requestId);
            return 0;
        }

        /// <summary>
        /// <paramref name="requestId"/>, which has no drafter state yet, continues the state kept for
        /// <paramref name="keptRequestId"/> as the context of its own first <paramref name="tokens"/> positions: the two
        /// sequences hold the same tokens there. The state's rows past them are not context. False when that state is no
        /// longer kept (the request then gets a fresh one).
        /// </summary>
        bool ContinueDraftState(string requestId, string keptRequestId, int tokens) => false;
    }

    /// <summary>
    /// A trunk that verifies the draft windows of SEVERAL concurrent sequences, each
    /// in its own per-request cache, in one forward. Without it concurrent requests
    /// decode one token per step in a token-batched graph while a lone request
    /// verifies a whole window per step, so the second request in flight cut every
    /// request's rate to that of plain decoding.
    ///
    /// Greedy only: each verify row comes back as its argmax. The drafter keeps one
    /// state per request (<see cref="BindDraftState"/>), because several sequences
    /// now draft between the same pair of verifies.
    /// </summary>
    public interface IBatchedSpeculativeTarget : IPerRequestDraftState
    {
        /// <summary>Tokens per sequence (anchor plus drafts) one batched verify of
        /// <paramref name="sequences"/> sequences forwards, or 0 when the trunk cannot
        /// serve that many now.</summary>
        int BatchedSpecWindow(int sequences);

        /// <summary>
        /// Tokens per sequence one verify forwards where the proposals are a copy of the sequence's own context
        /// (<see cref="ContextLookup"/>): never fewer than <see cref="BatchedSpecWindow"/>. Once a reply repeats a long
        /// stretch of its context the trunk keeps nearly every token of the copy, and what a step then costs beside its rows
        /// (one pass over the weights, the hand-over between CPU and GPU) is paid once for as many tokens as the window holds.
        /// A window wider than <see cref="BatchedSpecWindow"/> is a multiple of <see cref="CopyWindowStep"/> rows.
        /// </summary>
        int BatchedCopyWindow(int sequences) => BatchedSpecWindow(sequences);

        /// <summary>The rows by which a copy's window grows past <see cref="BatchedSpecWindow"/>.</summary>
        const int CopyWindowStep = 16;

        /// <summary>Tokens committed to <paramref name="requestId"/>'s per-request
        /// cache, or -1 when it has none.</summary>
        int FusedCacheSeqLen(string requestId);

        /// <summary>Rows <paramref name="requestId"/>'s per-request cache can take past its
        /// committed tokens without growing, or 0 when it has none. A batched verify
        /// writes its whole window for every sequence, padding included, so the window
        /// must fit every sequence's free rows.</summary>
        int FusedCacheFreeRows(string requestId) => 0;

        /// <summary>Scope of one batched step: drafting inside it must not end or
        /// re-enter the trunk's single-sequence speculative session.</summary>
        IDisposable BeginBatchedSpeculation();

        /// <summary>
        /// Draft one block for each of several sequences in one pass, each over its
        /// own drafter state: <paramref name="anchors"/>[i] is sequence i's next token
        /// at <paramref name="positions"/>[i], <paramref name="carries"/>[i] its carried
        /// feature row. Fills each <paramref name="tokensOut"/>[i] / <paramref name="confOut"/>[i]
        /// with the drafter's proposal block, before any gate. If <see cref="BatchDraftTakesNarrowBlocks"/> is true,
        /// the caller can use the same shorter buffer length for every sequence. False when the
        /// drafter cannot batch; the caller then drafts per sequence.
        /// </summary>
        bool TryDraftBatch(IReadOnlyList<string> requestIds, int[] anchors, float[][] carries, int[] positions,
            int[][] tokensOut, float[][] confOut) => false;

        /// <summary><see cref="TryDraftBatch"/> with each sequence's lattice of <paramref name="width"/> positions
        /// (<see cref="IDraftHead.DraftBlockLattice"/>) instead of its chain. False, with nothing drafted, where the drafter makes
        /// chains only; the caller then asks for those.</summary>
        bool TryDraftBatchLattices(IReadOnlyList<string> requestIds, int[] anchors, float[][] carries, int[] positions, int width,
            DraftLattice[] latticesOut) => false;

        /// <summary>Width of the proposal block <see cref="TryDraftBatch"/> fills per sequence.</summary>
        int BatchDraftBlockWidth => 0;

        /// <summary>Whether <see cref="TryDraftBatch"/> takes blocks narrower than <see cref="BatchDraftBlockWidth"/> (the
        /// drafts the step's windows can verify) and drafts only that many.</summary>
        bool BatchDraftTakesNarrowBlocks => false;

        /// <summary>
        /// Whether a batched step verifies a block drafter's first proposal when the drafter's gate kept none of the block: the
        /// draft is paid before the gate, and where a two-row verify costs little more than the one-row step (the GPUs, where a
        /// decode step reads every weight once whatever its rows) its first proposal is accepted often enough to pay the
        /// row. Magnitude chooses the verified count from measured costs, its draft already paid (draft_control.rs).
        /// </summary>
        bool BatchedSpecVerifiesSunkProposal => false;

        /// <summary>With <see cref="BatchDraftTakesNarrowBlocks"/>: the block is as wide as the sequences' draft windows
        /// (their executions' MaxDraftTokens), not their step's caps: a block that attends inside itself both ways
        /// (<see cref="IDraftHead.DraftBlockFitsWindow"/>), which each sequence drafts at that width alone too.</summary>
        bool BatchDraftNarrowsToWindow => false;

        /// <summary>Whether <see cref="TryDraftChainBatch"/> runs the per-token draft head chains
        /// (<see cref="IDraftHead.DraftChain"/>) of several sequences in one pass.</summary>
        bool SupportsBatchedDraftChain => false;

        /// <summary>Whether <paramref name="requestId"/>'s draft head can join a <see cref="TryDraftChainBatch"/> pass now;
        /// a sequence that cannot drafts on its own.</summary>
        bool CanBatchDraftChain(string requestId) => false;

        /// <summary>
        /// The per-token draft chains of several sequences in one pass, each over its own drafter state: lane i runs
        /// <paramref name="tokens"/>[i] (the verified rows its head folds in, then its anchor; row k of
        /// <paramref name="hRows"/>[i] is the trunk row before token k) at <paramref name="starts"/>[i], and then one row a
        /// step for each lane still drafting, as <see cref="IDraftHead.DraftChain"/> chains one sequence: each step's
        /// first-max token and the head's own hidden output. Fills <paramref name="draftOut"/>[i] and
        /// <paramref name="probOut"/>[i] (the top-1 probability over the step's ten largest logits) with
        /// <paramref name="stepsOut"/>[i] steps, at most <paramref name="maxTokens"/>[i], a lane stopping after its first
        /// step below <paramref name="stopBelow"/>[i]. False when the head cannot batch these lanes; the caller then drafts
        /// each on its own from the same inputs (rows a declined pass wrote are past each lane's anchor or its own fold,
        /// which that draft writes again).
        /// </summary>
        bool TryDraftChainBatch(IReadOnlyList<string> requestIds, int[][] tokens, float[][] hRows, int[] starts, int[] maxTokens,
            float[] stopBelow, int[][] draftOut, float[][] probOut, int[] stepsOut) => false;

        /// <summary>The verify takes exactly the longest draft plus its anchor (one row when nothing was drafted),
        /// rather than a few fixed widths: a trunk whose graphs replay per width, where a padded row costs a row
        /// (Qwen3.8-Flash-Next MTP on ggml_metal: a 4-row window for a step that drafted nothing cost 100 ms, the
        /// one-row decode 40).</summary>
        bool BatchedSpecExactWindow => false;

        /// <summary>Select a reusable graph width for a multi-row verify. The scheduler limits padding to its
        /// reserved window and still accepts only the real proposals and their anchor.</summary>
        int SelectBatchedVerifyWindow(int requiredRows, int reservedRows, ReadOnlySpan<int> positions) => requiredRows;

        /// <summary>Width of a complete suffix proposal that can replace a single greedy request's learned block.</summary>
        int BatchedSpecSuffixDraftTokens => 0;

        /// <summary>Whether a suffix proposal also replaces the block of a request that samples: its rows are drawn with the
        /// request's sampler and a draft is kept while the draw equals it, as the block's drafts are.</summary>
        bool BatchedSpecSuffixDraftsSampled => false;

        /// <summary>Measure the entire multi-request step against verifying only its anchors. Requires exact windows.</summary>
        bool BatchedSpecCostGovernor => false;

        /// <summary>Use isolated, fixed-size prompt chunks and the ordinary one-row target arithmetic for greedy
        /// verification. Draft proposals can still be batched. Zero retains the model's fast serving paths.</summary>
        int CanonicalGreedyPrefillChunk => 0;

        /// <summary>
        /// Forward <paramref name="tokens"/> ([sequences * window], sequence-major:
        /// each sequence's anchor then its drafts, padded) at
        /// <paramref name="positions"/> (each sequence's cache length). Fills
        /// <paramref name="drawn"/> with each row's argmax and
        /// <paramref name="features"/> ([sequences * window * SpecFeatureSize]) with
        /// each row's drafter taps. Returns false, with every cache untouched, when
        /// the trunk declines; throws when it failed after writing.
        /// </summary>
        bool TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, int[] drawn, float[] features);

        /// <summary>The same forward with a capacity hint for the first verify buffers. Only <paramref name="window"/> rows execute.</summary>
        internal bool TryBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, int[] drawn, float[] features, int reservedRows)
            => TryBatchedSpecVerify(requestIds, positions, window, tokens, drawn, features);

        /// <summary>Advance sequence i of the last verify by <c>kept[i]</c> tokens
        /// (1 .. window). Throws when the caches may be partially advanced.</summary>
        void CommitBatchedSpecVerify(IReadOnlyList<string> requestIds, int[] positions, int[] kept);

        /// <summary>
        /// The widest window (the anchor included) of each of <paramref name="sequences"/> sequences whose proposals may branch
        /// (<see cref="DraftTree"/>): a row then sees its sequence's cache, the rows of its window it follows and itself, at the
        /// position after its parent's, and the commit moves the rows kept to where a chain would have written them. 0 where every
        /// window is a chain.
        /// </summary>
        int BatchedSpecTreeWindow(int sequences) => 0;

        /// <summary>
        /// The verify of windows whose proposals branch: <paramref name="parents"/> [sequences * window] is the row of its own
        /// window that each row follows (-1 for the anchor, the window's row 0; every other row stands behind what it follows).
        /// Each row's argmax into <paramref name="drawn"/>, or with none every row's logits, which stay where the model holds them
        /// or in <paramref name="scratch"/> as <see cref="TryBatchedSpecVerifyLogits(IReadOnlyList{string}, int[], int, int[], float[], ref float[], long, out float[])"/>'s
        /// do. False, with every cache untouched, when the trunk declines.
        /// </summary>
        bool TryBatchedSpecVerifyTree(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, int[] parents,
            int[]? drawn, float[]? features, ref float[]? scratch, long scratchLength, out float[]? logits)
        {
            logits = null;
            return false;
        }

        /// <summary><see cref="CommitBatchedSpecVerify"/> of a verify whose windows branched: <paramref name="paths"/>[i] holds the
        /// rows of sequence i's kept proposals in the order of their text, kept[i] - 1 of them (null: rows 1, 2, ..).</summary>
        void CommitBatchedSpecVerifyTree(IReadOnlyList<string> requestIds, int[] positions, int[] kept, int[]?[] paths)
            => throw new NotSupportedException("This trunk verifies chains only.");

        /// <summary>
        /// Whether the batched verify keeps every sequence's drafter in step itself: the caller then passes no features to
        /// <see cref="TryBatchedSpecVerify"/> / <see cref="TryBatchedSpecVerifyLogits(IReadOnlyList{string}, int[], int, int[], float[], ref float[], long, out float[])"/>
        /// and none to the speculative contexts' commits; <see cref="CommitBatchedSpecVerify"/> writes each sequence's kept
        /// rows into its drafter, which then holds the next draft's carry (<see cref="ISpeculator.TryTakeHeldCarry"/>
        /// finds it there). Read once a step, before the verify.
        /// </summary>
        bool BatchedSpecVerifyKeepsDrafter => false;

        /// <summary>Whether <see cref="TryBatchedSpecVerifyLogits"/> serves the batched verify of
        /// sequences that sample: each row's logits come back, and each sequence draws its rows
        /// with its own sampler exactly as its solo step does.</summary>
        bool SupportsBatchedSpecLogits => false;

        /// <summary>
        /// <see cref="TryBatchedSpecVerify"/> that fills <paramref name="logits"/>
        /// ([sequences * window * vocab]) with every row's logits instead of their argmax.
        /// </summary>
        bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, float[] logits, float[] features) => false;

        /// <summary>
        /// <see cref="TryBatchedSpecVerifyLogits(IReadOnlyList{string}, int[], int, int[], float[], float[])"/> whose rows
        /// may stay where the model holds them: <paramref name="logits"/> starts with the window's rows
        /// ([sequences * window * vocab]) and holds them until the model's next forward, and the caller may write them (each
        /// row is drawn once). A model without such a buffer copies them into <paramref name="scratch"/>, made
        /// <paramref name="scratchLength"/> floats long when it is shorter. A Qwen3.8-27B verify's rows are 8 x 248,320
        /// floats: copying them into the caller's array took about as long as their transfer from the device.
        /// </summary>
        bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, float[] features, ref float[]? scratch, long scratchLength, out float[] logits)
        {
            if (scratch == null || scratch.LongLength < scratchLength)
                scratch = new float[scratchLength];
            logits = scratch;
            return TryBatchedSpecVerifyLogits(requestIds, positions, window, tokens, scratch, features);
        }

        /// <summary>The held-logit forward with an initial buffer capacity hint. Zero keeps the target's usual allocation.</summary>
        internal bool TryBatchedSpecVerifyLogits(IReadOnlyList<string> requestIds, int[] positions, int window,
            int[] tokens, float[] features, ref float[]? scratch, long scratchLength, out float[] logits, int reservedRows)
            => TryBatchedSpecVerifyLogits(requestIds, positions, window, tokens, features, ref scratch, scratchLength, out logits);
    }
}
