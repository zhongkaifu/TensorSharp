# Speculative Decoding in TensorSharp

Speculative decoding is a **speed** optimization and nothing else. A drafter
guesses the next few tokens, the trunk verifies them all in one batched forward,
and every emitted token is still drawn from a trunk row — so the output is what
plain decoding would have produced. A wrong guess costs a rollback, never a
wrong token.

This document describes how that is *built* in TensorSharp, and what you have to
write to add a new model or a new algorithm.

## The three layers

The design rests on one distinction:

```
   Model architecture      !=      Speculation algorithm      !=      Speculator weights
   ISpeculativeTarget              ISpeculator                        IDraftHead implementation
```

Conflating these is what makes speculative decoding hard to extend. They have
genuinely different lifetimes:

| Layer | What it is | Transfers between models? |
| --- | --- | --- |
| **Algorithm** | MTP / EAGLE / DFlash / DSpark / n-gram, as *code* | Yes — write once |
| **Runtime** | draft → verify → accept → rollback → commit | Yes — write once |
| **Weights** | the trained drafter in a checkpoint | **No** — bound to one target model |

A learned drafter reads the target's hidden states, borrows its tokenizer,
embedding and LM head, and is trained against its representation space. Even
when two models happen to share a hidden size, `h_Qwen != h_Gemma`. So the
weights are a model-specific artifact behind a thin adapter, exactly like a LoRA
checkpoint — while the framework and the runtime around them are not.

## The pieces

Everything lives in `TensorSharp.Runtime/Speculative/`.

### Layer 1 — the target model adapter (`ISpeculativeTarget`)

What the shared loop needs from the trunk, and nothing about drafting:

```csharp
void SpecForward(int[] tokens, float[] hAllOut, float[] logitsOut, bool allLogitsRows);
void SpecEnsureCapacity(int requiredSeqLen);
void SpecSnapshotRecurrentState();
void SpecRestoreRecurrentState();
void SpecRewindCache(int length);
int  CacheSeqLen { get; }
int  MaxContextLength { get; }
```

Two capabilities together make verification possible: a multi-row forward with
per-row logits (so a whole draft window is checked for roughly the cost of one
decode step, optionally tapping each row's hidden state), and a way to undo the
rejected tail.

`ISpecTrunk` is the small seam the loop drives: `LinearSpecTrunk` forwards on the
model's live linear cache (a batched paged trunk was tried and removed: it ran the
per-op batched path, about half the speed of the fused linear verify).

### Layer 2 — the algorithm (`ISpeculator`)

```csharp
int  Propose(in DraftContext ctx, List<int> draftOut);
void Commit(int[] tokens, float[] hRows, int startPos);
void Reset();
```

`Propose` guesses; `Commit` tells the speculator what actually landed in the
trunk, with the exact hidden states, so a learned drafter's KV cache and a
lookup drafter's corpus both track reality. `DraftContext` is one struct rather
than a parameter list precisely so a future algorithm that needs a new signal
gets a new field instead of a new overload everywhere.

Shipped implementations:

| Name | Class | Weights | Notes |
| --- | --- | --- | --- |
| `draft-head` | `DraftHeadSpeculator` | required | One token per pass, chaining its own hidden output: NextN/MTP embedded in the trunk (Qwen 3.6, Qwen 3.8 27B, [Qwen4 Unsloth UD-Q4_K_XL](models/qwen4.md), GLM 5.2, GLM-5.3), Gemma 4's separate assistant GGUF, and Qwen 3.8 Flash Next's shared MTP head and [Mistral 5](models/mistral5.md#speculative-decoding)'s MTP head (each a separate GGUF on `--draft-model`). EAGLE-shaped heads fit here unchanged. |
| `block` | `BlockDraftSpeculator` | required | A whole block per pass with a confidence head: MiniMax-M3.1 DSpark (a `dflash` GGUF with a Markov head that its native executor loads with the target on a layer split; [card](models/minimax-m3.md#dspark-speculative-decoding)), DFlash and DFlash2 (Muse-Glimmer, Qwen 3.8), DFlash2 on [Mistral 5](models/mistral5.md#speculative-decoding) from the `.safetensors` file as published, Nemotron 3.5 Lightning's DFlash and DSpark drafters on Nemotron-H ([card](models/nemotron.md#block-drafters-dflash--dspark)), and the gpt-oss-20b DFlash drafter on GPT-OSS ([card](models/gptoss.md#8-serving-mechanisms)). [DeepSeek V4.1](models/deepseek41.md#speculation-n-gram-and-dspark) accepts a matching `deepseek41-dspark` or 1017 `dflash` companion on every backend. Multi-node TP excludes DSpark. |
| `ngram` | `NGramSpeculator` | **none** | Suffix matching over the sequence's own tokens (prompt-lookup decoding). [DeepSeek V4.1](models/deepseek41.md#speculation-n-gram-and-dspark) and [Muse-Glimmer](models/muse-glimmer.md#quick-start) both support `--spec --spec-type ngram` without a drafter. MiniMax-M3.1 requires a layer split for speculation. |
| `auto` | — | — | Default: use whatever drafter the checkpoint carries. A checkpoint without one declines, and the reason names `--spec-type ngram`. |

### Layer 3 — the weights (`IDraftHead`)

The model-specific adapter over a trained drafter:

```csharp
DraftHeadKind DraftHeadKind { get; }              // None | PerToken | Block
int  DraftBlockSize { get; }
void DraftStep(int token, float[] hPrev, int pos, float[] logitsOut, float[] hOut);
int  DraftBlock(int lastToken, float[] hPrev, int position, int[] draftOut, float[] confOut);
void DraftCatchUp(int[] tokens, float[] hRows, int startPos);
```

A model with no drafter reports `DraftHeadKind.None` and still gets every
weight-free algorithm.

### The shared runtime

`SpeculativeExecution` is the one implementation of the protocol, for every
algorithm and every model:

1. **Draft** — `ISpeculator.Propose`. The loop does not know or care how.
2. **Verify** — the trunk forwards `[lastToken, d1..dK]` as ONE batch with
   per-row logits; the caller's sampler draws each row and drafts are accepted
   while the drawn token matches. Row *m*'s drawn token is the corrected (or
   bonus) token for free.
3. **Rollback** — on partial acceptance, restore the recurrent snapshot and
   re-advance over the kept prefix. Trunks whose verify already persisted usable
   KV (`SpecVerifyPersistsAcceptedKv`) skip the re-forward and just rewind the
   position — the dominant rollback cost on long contexts.
4. **Commit** — kept tokens go back to the speculator with their exact hidden
   states.

`SpeculationCostGovernor` sits alongside it, not inside it: speculation must
never make decoding slower, so the governor measures speculative against plain
steps at runtime and parks drafting while it is losing, re-probing with backoff.
It is a measurement *policy*, kept separate because it is the piece most likely
to be tuned or switched off per deployment.

`SpeculatorRegistry` maps a name to a factory. It is the only place that knows
which algorithms exist.

### Arming after a reused KV prefix

A sequence can begin from a KV prefix it never processed itself — the prefix
cache (the Radix tree by default) handed it over, or it is simply the next turn of a chat. The executor
used to refuse to arm speculation on any such sequence, because a learned
per-position draft head (NextN/MTP) chains its state token by token and cannot
read an unwritten cache prefix safely. Without an explicit restart that is true, but it was applied to
every algorithm, and it cost the feature its whole point in ordinary use: from the
SECOND turn onward a Web UI conversation always adopts a prefix, so speculation
silently never armed and a DFlash drafter looked like it helped on turn one and did
nothing afterwards.

Which algorithms survive a gap is now the algorithm's own call —
`ISpeculator.CanArmAfterPrefixReuse`, default `false`. `BlockDraftSpeculator` and
`NGramSpeculator` opt in: n-gram mines the emitted token history, which is complete
whatever the KV cache did, and a block drafter reads its own sliding KV ring, which
refills from the freshly forwarded suffix and from every committed token. Every draft
is still verified by the trunk either way, so a stale speculator can only cost
throughput, never a wrong token. Measured in the server chat path: 1.02x → 1.85x.

The ring is the context of a sequence, not of the request that wrote it
(`IPerRequestDraftState.KeepDraftState` / `ContinueDraftState`). A finished request's
ring keeps its rows, and the runtime hands it to the next request whose tokens begin
with the ones it covers (matched as the prefix cache matches them: media spans, cache
scopes), over the positions that request reuses. A prompt read by a request that does
not speculate (one token to emit) still writes its ring where the trunk keeps the ring
in step itself (`IDraftHead.FollowUnspeculatedPrompt`: the prompt's last ring-length
rows, never a speculating request's ring). So a turn that reuses its conversation's
whole prompt drafts over the conversation from its first step. Before, such a turn
drafted over whatever ring the last speculating request had left - another
conversation's rows at the positions the two shared: Qwen3.8-27B NVFP4 with DFlash2 on
direct CUDA accepted 51-60% of its drafts in issue #376's long agent turns, against
93-98% for the deleted direct engine, whose ring lived in the sequence's slot. A ring
taken anew starts empty. A request takes the context it continues as it adopts the
cached prefix, before that prefix's copy or its slot asks the device for room. On one
direct-CUDA device (`--backend cuda`, whose room the model makes itself), a ring is made
to keep a context beside the kept ones where the device has room for it, and a device
short of memory gives kept rings back only after the conversations the prefix cache
keeps (an 81 MB ring is little room beside a conversation, and worth a reused turn's
drafts), the least recently kept first. Every other backend has no way to give a ring
back, so there a new request takes the context kept the longest ago instead, and a model
holds no more rings than requests held at once: conversations served one after another
share one ring, and only the most recent one's next turn finds its context.

A per-token head can opt in too, through its weights adapter:
`IDraftHead.DraftHeadResumesAfterGap`. Stateful heads without a suffix restart
keep it false. The shared decoder runtime's draft layer opts in
(`StandardDecoderModel.DraftHeadResumesAfterGap`, true for a NextN/MTP layer and
false for a DFlash drafter): that covers the embedded NextN block of Qwen
3.5/3.6/3.8 and Qwen 3.8 Flash Next's shared MTP head
(`--draft-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`; parity and throughput
are on the
[Qwen 3.8 Flash Next card](models/qwen38-flash-next.md#speculative-decoding-with-the-shared-mtp-head)).
The removed `Qwen4ExpModel` kept that head's K/V apart and drafted only for a
solo request that prefilled from position 0. The draft layer resumes by
restarting only its private attention rows at the end of a missing-hidden-state gap. Its compact KV indices
retain absolute rotary positions; the trunk's complete Radix KV/recurrent state
is unchanged. This covers startup-warmed and disk-restored shared prefixes,
retained chat turns, and plain steps while speculation is parked. Pending folded
catch-up rows from before a gap are discarded. The first decode step captures a
fresh trunk hidden row before drafting resumes, and subsequent verified tokens
rebuild the head's suffix history. Prefill can therefore use the normal fast
path, even with speculation enabled. Initial draft acceptance may be lower than
with a fully replayed head prefix; the adaptive governor can still park a
net-negative drafter. `--spec` does not disable Radix caching, and an explicit
`--no-prefix-cache` still disables it.

Gemma 4's assistant head keeps no state at all: every
draft step reads the trunk's donor KV and the hidden state it is handed, so it
drafts from any position and reports true. Without that, a Gemma 4 chat armed
its draft head on the first turn and never again.

**Not a reuse: the next chunk of the same prompt.** A prompt longer than one
prefill chunk arrives as several prefill steps, and every one of them satisfies
the executor's arming test (the trunk position always agrees with the scheduler
between chunks). The executor used to arm again on each chunk — an n-gram
drafter lost the tokens it had mined from chunk one, and from chunk two the arm
looked like a KV-prefix reuse at position 1024, so a per-token head was declined
for the rest of the request. With the phone's 1024-token chunk and a 5-7k-token
agent prompt that was every request TensorAgent made. The executor now keeps a
context that continues the sequence at the expected position
(`EngineSpec_PromptLongerThanOnePrefillChunk_StaysArmedAcrossTheChunks`).

**Arming after a plain prefill.** A turn that carries an image, audio or video
prefills on the plain path — only `Forward`'s inject hook can place the media
embeddings — and used to decode plainly to its last token, because nothing armed
once that prefill was done. A speculator that needs no hidden state now arms at
the first decode step, seeded with the tokens the trunk already holds
(`SpeculativeExecution.SeedCommitted`); a learned head is left alone, since no
trunk hidden state was captured for it to chain from
(`EngineSpec_MediaTurn_ArmsAHiddenFreeSpeculatorAfterThePlainPrefill`). The CLI's
single-shot path still declines `--spec` on a media turn.

**Arming on a per-request fused holder.** Every turn a real chat makes after its
first lives in a per-request fused holder — the clone of the shared-prefix
checkpoint that starts a new chat, the retained holder the previous turn left —
and the planner routes those to the per-sequence fused path, where the linear
speculative route was rejected ("sequence lives in a per-request fused cache").
A host that continues conversations from holders, TensorAgent, therefore never
speculated at all, whatever the setting said. The bound holder IS the model's
active cache (`BindSequenceCache` repoints the live arrays), so the linear trunk
runs on it unchanged; the fused path now keeps a speculative context per request
(`BatchExecutor.TrySpeculativeFusedDecode`), armed over the tokens the holder
already holds the way a plain prefill is, and disposed when the request leaves.

The linear path used to arm at the FIRST prefill chunk of every request and run
the whole prompt through the speculative context: the per-op speculative
forward, capturing a hidden row for every prompt token and catching the head up
over all of them. On a 1.2k-token first turn that cost 33% (E2B n-gram, 478
against 358 ms) to 36% (E4B with the draft head, 856 against 627 ms) of the
time to first token, and a request arriving behind it waited on that too. A
drafter that can be seeded from the trunk's tokens - n-gram, or a head that
resumes after a gap - now prefills plainly on the fused path and is armed by
the late-arming branch at the first decode step (`SeedCommitted`); only a head
that needs the prompt's hidden rows still prefills through the context.

One more gap sat on the linear path itself. When the executor armed at a prefill
chunk that started at a reused position (a follow-up turn continuing the live
cache), it never handed the reused tokens to the speculator: the n-gram
drafter's first commit then arrived at that position against an EMPTY corpus,
which it rightly treats as a gap it cannot account for, and it stayed silent for
the rest of the request. Every follow-up turn on the linear path drafted nothing
while the same turn on a holder drafted at 95%. The chunk arming now seeds the
execution with the reused prefix (`SeedCommitted`), the way the holder path and
the late-arming path already did; a learned head that cannot resume after a gap
declines there as before. `TS_NGRAM_DEBUG=1` prints the drafter's guard
decisions, which is how this was found.

## Adding a new speculation algorithm

Write the class and register it. No model, executor or scheduler code changes.

```csharp
public sealed class MedusaSpeculator : ISpeculator
{
    public string Name => "medusa";
    public int MaxDraftTokens { get; }
    public float MinDraftProb { get; set; }
    public float DefaultMinDraftProb => 0.6f;
    public bool NeedsHiddenState => true;
    public bool HandlesOwnPrefill => false;

    public int Propose(in DraftContext ctx, List<int> draftOut) { /* ... */ }
    public void Commit(int[] tokens, float[] hRows, int startPos) { /* ... */ }
    public void Reset() { }
    public void Dispose() { }
}

SpeculatorRegistry.Register("medusa",
    (target, options) => target is IDraftHead h && h.DraftHeadKind == DraftHeadKind.PerToken
        ? new MedusaSpeculator(h, target.Config.VocabSize, target.SpecFeatureSize, options.MaxDraftTokens)
        : null,
    requiresDraftHead: true);
```

Return `null` from the factory when the algorithm cannot serve that model; the
registry turns it into an operator-facing decline reason. `requiresDraftHead`
lets the execution planner explain "no draft head" up front instead of routing a
request onto a path that will bail.

Correctness is **not** the algorithm's responsibility. Whatever it proposes,
verification emits only tokens drawn from a trunk row. A speculator is free to
be wrong; it must not be slow.

## Adding a new model

Implement `ISpeculativeTarget` on the model — the multi-row forward plus the
rollback trio — and it can immediately be sped up by every weight-free
algorithm. If the checkpoint also ships a drafter, implement `IDraftHead` on the
same class (there is an `ISpeculativeModel` alias for the pair) and report the
matching `DraftHeadKind`.

Check each model's placement limits independently of its drafter. For example,
[Gemma 4](models/gemma4.md#123-the-drafter-on-the-runtime) can verify n-gram
proposals under tensor parallelism. Its separate assistant needs the full
KV cache, which the ranks shard by head, so the assistant cannot run there.
[GLM-5.3-Flash](models/glm.md#speculative-decoding-on-glm-53-flash) supports
both n-gram and its own NextN head. Across a layer split spanning multiple
nodes, the driver runs the last stage and drafts there.

A model can also refuse speculation outright. `ISpeculativeTarget.SpeculationRefusal`
is a correctness verdict, not a speed one: a non-null reason makes the planner,
`SpeculatorRegistry.Create`, the CLI and the draft-head loader all decline, the
engine logs the reason once, and every request decodes plainly. Use it when the
trunk's verify cannot reproduce its own decode (the legacy Nemotron-H model did, see
[Nemotron-H: from a refusal to the shared runtime](#nemotron-h-refuses-speculation)); use
`SpeculationProfitable` when it only would not pay.

## Operator surface

```
--spec | --no-spec              enable/disable speculative decoding
--spec-type <name>              auto (default) | draft-head | block | ngram
--spec-draft <N>                max tokens drafted per step (1-64, default 8)
--spec-pmin <f>                 confidence gate (default: per algorithm)
--draft-model <path>            a drafter that ships as its own GGUF: Gemma 4's
                                draft head, Qwen 3.8 Flash Next's shared MTP
                                head, or a block drafter resident before the
                                layer split; naming one enables speculation
                                unless --no-spec is given
```

`--spec-type`, `--spec-draft` and `--spec-pmin` only tune speculation. Given
without `--spec` or `--draft-model`, and with `TS_SPEC` unset, they leave it off,
and both hosts log one startup warning that says so (`Speculative decoding stays
OFF: …`) rather than leaving only the engine's "off (not requested)" plan line.

**Qwen4 embedded MTP.** The Unsloth `Qwen4-35B-A3B` `UD-Q4_K_XL` package at
revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` includes its NextN block
(41 blocks, `nextn_predict_layers = 1`). Keep both shards and point `--model`
at `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`; enable MTP
with `--spec --spec-type draft-head` and no `--draft-model`. The ggml-org
distribution has different files and uses a separate MTP sidecar.

The [NVIDIA base preset](../config/qwen4-35b-a3b-cuda.json) (`UD-IQ4_XS`) starts
with plain decoding. Add `--spec` for embedded MTP. The [Apple Silicon](../config/qwen4-35b-a3b.json)
and [agent](../config/agent-qwen4-35b-a3b.json) presets (`UD-Q4_K_XL`) select
the external DFlash2 drafter when available. Use `--no-spec` to skip the draft
download and decode normally. See the [Qwen4 model card](models/qwen4.md)
for pinned files, CLI/server commands and validation scope.

Measured on an RTX A5000 24 GB with `ggml_cuda` and the `UD-Q4_K_M` package,
the embedded head with `--spec` raised single-stream decode at temperature 0
from 96.6–97.4 to 111.1–112.5 tok/s (+15%, median of three runs over two
launches; 1,885-token prompt, 512 output tokens, every routed expert resident).
Prefill did not change beyond noise. Gains at temperature 1.0 are expected to
be smaller and were not measured. The head's weights are about 0.59 GB in that
package. The [Qwen4 model card](models/qwen4.md#speculative-decoding-and-validation-limits)
has the details and limits.

The historical `--mtp-spec`, `--no-mtp-spec`, `--mtp-draft`, `--mtp-pmin`,
`--mtp-type` and `--mtp-draft-model` spellings (and the old `--spec-draft-model`,
`--spec-draft-n-max` and `--spec-draft-conf-min` aliases) have been removed: each fails
with an error naming its replacement, never a silent ignore, because the CLI's
argument switch drops unknown flags and "speculation quietly off" is exactly the
failure that would produce. Environment variables likewise have one name each:
the older `TS_MTP_*` names fail the same way, naming their `TS_SPEC_*`
replacement. The glm-dsa **native** loader reads `TS_SPEC_DRAFT` from C++ while
the model is loading (it sizes its graph cache from it), and its managed half
reads `TS_SPEC` to decide whether to page a whole extra 256-expert decoder layer
into VRAM.

`--spec-pmin` means something different per algorithm, which is why each brings
its own default rather than sharing one: `0.15` for a per-token head (top-1
probability over its top-10 logits), `0.35` for a block drafter (the CUMULATIVE
prefix probability, so the same number is far stricter), `0` for n-gram (where it
scales the required match length instead).

### Startup verifier warmup

Set `TS_SPEC_VERIFY_WARMUP=prompt:reservation` to prime the singleton greedy
verifier for a representative prompt on a replay-capable tensor executor.
For a 4,119-token prompt with a 4,327-token total K/V reservation, set
`TS_SPEC_VERIFY_WARMUP=4119:4327`. The reservation includes scheduler slack.
The warmup follows the configured draft window and runs the normal verification
and commit for each width on a pooled slot. This supports MTP and block
drafters such as DFlash2 on the unified runtime.

The option is off by default. It adds a dummy prefill and keeps plans and
their buffers in memory at startup. A later request can reuse a plan when
its slot bindings and attention window match. A different shape, or a slot
reclaimed under memory pressure, builds its own plan. The
`Speculative verifier reused warmed N-row plan` log confirms actual reuse.
Measure startup duration separately from request latency.

On GGML CUDA, `TS_GGML_CUDA_FUSED_VERIFY_EXPERT_DOWN=1` allows verification
graphs to fuse the Q4_K expert down projection with its ordered, route-weighted
reduction. The runtime uses the existing on-device expert selection. The
executor checks the GPU, resident weight layout and row count before taking
this path. Unsupported quantizations, widths and expert placements use the
ordinary verifier graph.

### The per-request stats line

A request that speculated logs one line when it finishes:

```
Speculative decoding stats for chat-…: drafted=175 accepted=165 acceptance=94 % verifySteps=26 plainSteps=0 rollbacks=3
  | phaseMs draft=103 verify=749 commit=21 snapshot=0 rollback=0 catchUp=2 plain=0
  | perVerifyMs draft=4.0 verify=28.8 commit=0.8 catchUp=0.1 | governor plain=… spec=… wins=0 losses=0 parked=0
```

`phaseMs` are the request's wall-clock totals by phase, each counted once:

| Phase | What it holds |
| --- | --- |
| `draft` | the drafter proposing, including steps whose draft proposed nothing |
| `verify` | the trunk forward over the window and its readback, nothing else; where one forward verifies several requests (the unified runtime's batched step, which serves a lone request too), this request's share of it |
| `commit` | drawing the window's rows, accepting the drafts and the trunk's commit of the kept rows (a recurrent trunk's replay of them, or keeping the verify's own rows); a share on a batched step |
| `snapshot` | the recurrent-state snapshot before a solo verify |
| `rollback` | the re-forward of the kept rows where the trunk could not keep the verify's own |
| `catchUp` | handing a verify step's kept tokens to the drafter |
| `plain` | steps that verified no draft: their forward and the drafter's catch-up; on a batched step, the request's share of the forward and of the draws, and its catch-up |

`perVerifyMs` divides `draft`, `verify`, `commit` and `catchUp` by `verifySteps`: what one
verify step spent in each. `draft` also holds the drafts that proposed nothing (their steps
ran plain), so its per-step figure is drafting's whole cost per verify step. Until 2026-11 the batched step timed its verify from the start
of the step, so `verify` held the draft as well (also counted under `draft`), and nothing
counted the commit; per-step figures read off older logs overstate the verify by the
draft. `TS_BATCHED_SPEC_LOG=1` prints the same phases for every batched step.

## DFlash and DFlash2

A **DFlash** drafter is a small block-diffusion model that ships as its own GGUF
(`general.architecture = dflash`) and is bound to one target. It reads the
target's own residuals rather than only its tokens, and it proposes the whole
speculative window in ONE forward pass instead of one token at a time:

```
PASS A  encoder      feat = concat(target residual entering dflash.target_layers)
                     g    = rmsnorm(fc @ feat, enc.output_norm)
PASS B  KV inject    K = rope_neox(headnorm(attn_k @ g)) ; V = attn_v @ g
                     ring[pos % ringRows] <- K, V        (no Q, no attention, no FFN)
PASS C  block draft  ids = [anchor, MASK x (block_size-1)]
                     -> draft blocks -> the TARGET's LM head -> block_size-1 drafts
```

The drafter owns a small sliding-window KV ring of its own, sized from
`dflash.attention.sliding_window`; the target's KV cache is untouched. Everything
the drafter needs beyond its own blocks - the token embedding and the LM head -
is borrowed from the target, so the file is ~1-3 GB against a 27-30B trunk.

**DFlash2** is the same backbone with two additions, both keyed off the GGUF, so
one code path serves both generations:

* **A grouped dynamic depthwise convolution** around every attention and every
  FFN sublayer (`dflash.conv_kernel_size`, `dflash.conv_group_size`). One
  projection of the sublayer's INPUT produces both the filter applied to that
  input and the filter applied to the sublayer's OUTPUT. Tap *t* of channel *c*
  at block position *r* is `base[t][c] + delta[r][t][c / group_size]` - static
  per channel, dynamic per group - multiplying `x[r-t][c]`, and masked to zero
  for `r < t` so the filter never reaches across a block boundary. It is what
  gives a block-diffusion draft a local left-to-right signal without a second
  forward pass.

* **A candidate selector** (`dflash.selector_rank`, `dflash.selector_top_k`).
  Plain DFlash takes each block position's argmax over the vocabulary
  INDEPENDENTLY - exactly the weakness of block diffusion, since position *i+1*
  is chosen without knowing what *i* chose. The selector keeps the top-K
  candidates per position and scores every (predecessor, candidate) pair through
  two low-rank `[vocab, r]` codebooks:

  ```
  score[e][p][c] = unary[e][c] + < A[pred[e][p]] * (P h_e) , B[cand[e][c]] >
  ```

  `A`/`B` are `selector_predecessor`/`selector_successor`, `P` is
  `selector_hidden`, `pred[0]` is the verified anchor token and `pred[e]` is
  `cand[e-1]`. The block is then read off as a greedy walk through that lattice:
  one small matmul per position, no extra draft forward.

  `unary` is the target LM head's logit for that candidate **after the target's
  own logit transform** (`dflash.logit_scale`, `dflash.final_logit_softcapping`),
  which is why those keys exist on a DFlash2 file at all. Plain DFlash takes an
  argmax and is invariant to both; the lattice ADDS the unary term to a
  transition score, so an untransformed unary is simply the wrong size and
  swamps the transition it is meant to compete with. Skipping it on the
  Muse-Glimmer drafter (scale 0.196, softcap 20) cost more than half the
  acceptance rate.

Both extensions are no-ops when their keys are absent, so a first-generation
DFlash file runs through the same code unchanged. `TS_DFLASH_SELECTOR=0` and
`TS_DFLASH_CONV=0` switch one off for attribution; neither is a supported way to
run a model, since the weights were trained with both.

### Where it runs

The shared decoder runtime implements the drafter as graph programs in
[`StandardDecoderModel.BlockDraft.cs`](../TensorSharp.Models/SharedDecoder/StandardDecoderModel.BlockDraft.cs).
The runtime can draft and verify several requests together. Each request
keeps its own state (see [Concurrent requests](#concurrent-requests)).
The fused GGML and per-op paths described below also appear in older
measurements. Check the model card for current placement limits.

### The part of the vocabulary a block is drafted from

A DFlash block is scored with the target's output head, often the largest product of a draft. Qwen4-35B-A3B's
has 248,320 rows (417 MB as Q6_K), and most of them belong to other scripts than the text's. A family can name
the parts its vocabulary falls into (`StandardDecoderModel.BlockDraftVocabularies`); Qwen's tokenizer has two:
38.7% of the rows for English, other Latin-script text and code, 59.8% with Chinese as well, both with the
control tokens. A request drafts from the narrowest part that holds the last 64 tokens of its text, or from
the whole vocabulary when none does, and requests drafted together from the widest of theirs. The verify
scores every token as before, so the answers stay what they were: a token outside the part is never proposed,
and once the target has chosen one, the request drafts from the wider part until the window has passed over it.
On an M5 Pro a block for English text takes 2.7 ms instead of 3.7, with the same acceptance over 633 steps.
`ggml_metal` and `ggml_cpu` do this; the other backends draft from the whole vocabulary. Splash drafts its Qwen
targets this way.

### Repeated text on Muse-Glimmer

With a DFlash drafter on a single `ggml_cuda` or `cuda` device, a lone text
request can skip a draft pass. The executor looks for an earlier occurrence
of the last 16 tokens in the same request and can propose the tokens that
followed it. The target still verifies each token with the request's sampler.
This helps when returning a file with a small edit. It also works with greedy
decoding. Set `TS_MUSE_GLIMMER_SUFFIX_DRAFT=0` to disable this optimization. Under the measured-cost policy
(the default wherever a cost table exists, see [Windows and drafts from measured cost](#windows-and-drafts-from-measured-cost))
prompt lookup does this for every family, backend and number of requests, from a match of three tokens up.
For the separate weight-free mode, use `--spec --spec-type ngram` without a
drafter. See the [measurements and eligibility conditions](models/muse-glimmer.md#suffix-proposals-for-text-the-reply-repeats).

### Attaching one

`--draft-model <path>` (or `TS_SPEC_DRAFT_MODEL`). The file's `general.architecture` decides what it is,
not its name. A target that already carries a NextN/MTP block (Qwen 3.8 does)
uses the DFlash drafter instead when one is attached: they consume different
hidden rows and drive different speculators, and the operator named the file
explicitly.

### What the target has to provide

Only the residual tap. A DFlash target implements `SpecForward` so that, per
row, it also writes the concatenated residuals ENTERING each layer in
`dflash.target_layers` - `SpecFeatureSize` wide instead of one hidden. The shared runtime captures these rows during verification.

### What to expect

Measured on one RTX 3080 Laptop (16 GB), greedy, best of two runs. Two prompts,
because acceptance - and therefore everything - depends entirely on how
predictable the continuation is: a free-form "explain how a GPU does a matmul"
(prose) and a "list the first 20 primes" (factual).

| target | drafter | prose tok/s | factual tok/s |
| --- | --- | ---: | ---: |
| Muse-Glimmer 30B IQ2_XXS | none | 18.7 | - |
| Muse-Glimmer 30B IQ2_XXS | DFlash (1.6 GB) | 25.4 (1.36x) | - |
| Muse-Glimmer 30B IQ2_XXS | DFlash2 Q4_K_M (1.6 GB) | 23.0 (1.23x) | - |
| Muse-Glimmer 30B IQ2_XXS | DFlash2 Q8_0 (3.0 GB) | 14.1 (0.75x) | - |
| Qwen 3.8 27B IQ3_XXS | none | 17.9 | 17.1 |
| Qwen 3.8 27B IQ3_XXS | NextN/MTP | 20.4 (1.14x) | 30.1 (1.76x) |
| Qwen 3.8 27B IQ3_XXS | DFlash2 Q4_K_M | 15.3 (0.85x) | 25.8 (1.51x) |
| Qwen 3.8 27B IQ3_XXS | DFlash2 Q4_K_M, `--spec-draft 7` | 9.8 (0.55x) | 23.5 (1.37x) |

The four Qwen rows are one uninterrupted sweep, so they are comparable to each
other; the Muse-Glimmer rows are from a separate one and are not comparable to
them in absolute terms.

**Apple GPU (ggml_metal), 2026-11-04.** Same IQ3_XXS target on an M5 Pro, 1,224
greedy tokens of code / prose / passage copy (identical text in every arm), after the
verify kept per-row recurrent snapshots and committed on the device:

| drafter | window / gate | tok/s |
| --- | --- | ---: |
| none | - | 20.5 |
| NextN/MTP | 3 / default | 21.1 |
| DFlash2 Q8_0 | 3 / 0.35 | 24.7 |
| DFlash2 Q4_K_M | 3 / 0.35 (previous default) | 26.1 |
| DFlash2 Q4_K_M | 7 / 0.35 | 24.8 |
| DFlash2 Q4_K_M | 7 / 0 | 28.5 |
| DFlash2 Q4_K_M | **5 / 0 (new Metal default)** | **28.9** |

An 8-row Metal verify costs about what one row does, so the block gate's 0.35 -
tuned where an extra verify row is expensive - only throws drafts away. On
ggml_metal a Qwen 3.5-family trunk with a DFlash drafter now defaults to window 5
and no gate (`SpecPreferredDraftWindow`, `SpecPreferredBlockGate`); `--spec-draft`
and `--spec-pmin` still win. ggml_cuda, whose verify replays the accepted prefix
instead of keeping a state per row, now defaults to 7 (see the next sections).

Treat the absolute numbers as indicative, not exact. On this laptop card a plain
decode - which does identical work per token whatever the prompt - measured 18.7
and 16.5 tok/s in two back-to-back runs of the same binary. Anything under about
15% apart on a single run is noise here; the comparisons below that matter were
all made as paired runs, alternating the configurations inside one batch.

That caveat is not theoretical: an earlier revision of this page reported DFlash2
on the prose prompt at 20.9 tok/s (1.14x), and it does not reproduce. Repeated
paired runs put it at 0.85-0.96x - break-even at best on free-form prose - while
the plain baseline measured beside them barely moved. The factual rows and the
MTP rows did reproduce. Believe the ratios, re-measure before believing a
single-run figure, and do not compare a number here against one taken on another
day.

### Against llama.cpp

llama.cpp b10630 on the same files and card: Muse-Glimmer plain 19.7 / DFlash
22.0. It cannot load a DFlash2 drafter at all - it rejects the file with "wrong
number of tensors; expected 81, got 58", the 23 convolution and selector tensors
it has no code for - so on DFlash2 there is nothing to compare against.

On MTP there is, and getting it right took two corrections. A first pass ran the
two engines on the same prompt without noticing that llama.cpp turns thinking
mode ON by default for this checkpoint and TensorSharp does not, so they were
answering with different continuations; since acceptance is a property of the
continuation, that measured the text rather than the engine. The numbers below
are a true like-for-like: same prompt, thinking disabled on both
(`chat_template_kwargs: {"enable_thinking": false}`), greedy, 256 tokens, draft
window 3.

| | tokens/accept call | acceptance | tok/s | ms/step |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp `draft-mtp` | 3.63 | 0.885 | 39.4 | 92.1 |
| TensorSharp `--spec` | 3.67 | 0.932 | 33.9 | 97.4 |

**Drafting is at parity or better** - TensorSharp gets slightly more tokens per
verify call than llama.cpp does. The gap is entirely per-step cost, and
TensorSharp's own phase counters locate it: a verify is 77 ms (llama.cpp's works
out to about the same), and the draft calls are 20 ms against roughly 13.

One caution about llama.cpp as a yardstick: its eval time reproduces to within
0.04% run to run on this card (2886.84 ms and 2885.74 ms on two identical
requests), where TensorSharp swings by several percent. The variance is
TensorSharp's, not the machine's.

#### What was eliminated

llama.cpp runs its MTP block ONCE over `n_accepted + 1` rows, folding the
catch-up over the accepted tokens and the first draft step into a single call.
TensorSharp ran a catch-up and then a separate first `DraftStep`, and on a head
whose per-call cost is mostly fixed that extra call was the largest single
difference. It now folds too (`SupportsFusedCatchUpStep` /
`DraftCatchUpAndStep`): `catchUpMs` 191 -> 0,
worth +4.0% at 256 tokens and +5.3% on prose, with byte-identical output and
unchanged acceptance.

#### What is left, measured

Three things were checked and are NOT the problem, which is worth recording
because each looks like an obvious suspect:

- **CUDA-graph capture of the verify.** `TS_GGML_LOG_DEBUG=1` surfaces ggml's
  "CUDA graph warmup complete"/"reset" lines. Capture does churn (the persist
  cache evicts across draft shapes), but doubling its budget from 1536 to
  3072 MB (measured with a switch since removed) halves the resets and
  changes throughput not at all.
- **The MTP draft graph not persisting.** Persisting it (measured with a switch
  since removed) moved `draftMs` by less than the run-to-run noise.
- **The confidence gate.** llama.cpp does not gate at all; dropping `--spec-pmin`
  to 0.05 is a wash on both prompts, because the steps it declines genuinely
  would have drafted badly.

What IS left is the per-call overhead of the MTP block. Instrumenting the two
halves over a 256-token run: the C# input projection (`MtpProjectInput` -
embedding, two RMS norms, a concat and `eh_proj`) costs 462 ms against the fused
block kernel's 804 ms, over 208 calls. That is 2.2 ms of every 6.1 ms draft
call, and **6.4% of the whole run**, spent on about six separate device op
launches. Caching its scratch tensors changes nothing (the allocator already
pools), so the cost is the launches themselves: on CUDA every op synchronises,
because the lazy-sync path (`TS_GGML_ASYNC_COMPUTE`) is Metal-only - it relies
on Metal's zero-copy host mapping. Folding the projection into the fused MTP
graph, so the whole draft step is one graph, is the next concrete step.

Three things in that table are worth reading carefully.

**The drafter's SIZE is a first-order performance variable on a card with no
headroom.** The same DFlash2 drafter at Q8_0 (3.0 GB) instead of Q4_K_M (1.6 GB)
turns a 1.23x win into a 0.75x loss - not because it drafts worse (its
acceptance is identical) but because the extra 1.4 GB pushes the trunk into
WDDM paging and the trunk's own verify slows from 78 ms to 128 ms. Match the
drafter quant to the headroom, not to the best available fidelity.

**The window is a workload choice, and the default is the conservative one.**
Qwen 3.8 defaults to 3 (see `SpecPreferredDraftWindow`; 5 with a DFlash drafter on
`ggml_metal`, 7 on `ggml_cuda`, where the verify no longer keeps a state per row -
see the replay below). On the snapshot verify, widening it to 7 costs
9% on the factual prompt and 36% on prose, because a wider window buys verify
rows that get rejected AND makes the recurrent-state snapshots below
proportionally larger - ~150 MB per slot here, which on a card with no headroom
is its own second penalty. `--spec-draft N` overrides it. (An earlier revision
claimed a window of 7 WON by 10% on the factual prompt; that was measured before
the state stopped round-tripping, when a wider window amortised a fixed per-step
transfer that no longer exists.)

**What the drafter proposes is only half the story on a recurrent trunk** - the
other half is what a REJECTION costs, which is the next section.

## DSpine

[DSpine](https://github.com/Tencent/DSpine) (Tencent, Apache-2.0; checkpoint
`tencent/Qwen3.8-27B-DSpine-b16`) is a DFlash block drafter with two changes:

* **Block-causal attention.** Block row *i* sees the context and block rows 0..*i*
  (DFlash attends to the whole block). So the first *w* rows of a block ARE a
  *w*-row block: a step drafts only the rows it can verify
  (`IDraftHead.DraftBlockIsCausal`), and `--spec-draft 7` and 15 serve the same
  checkpoint exactly.
* **A code bridge after every layer.** The layer's rows are read into unit codes
  (`codes = sqrt(C) * p / |p|`, `p = (raw / rms) @ read_l^T`); each row then gets a
  gated message from the row before it, written back into the residual stream
  (`out_t = raw_t + rms_t * (sigmoid(q_t + s_{t-1} + b) * v_{t-1}) @ write_l^T`). The
  block is read off an exact-sender refinement of the last write: the top-16 head
  candidates per row, scored against each predecessor candidate through two
  vocabulary tables built once at load (`TG = (head * final_norm) @ write_last`,
  `TSV = (sqrt(C) * codebook) @ [pred_gate; prev]^T`, 727 MB BF16 on the 27B), and
  walked greedily like DFlash2's lattice (ties to the lower token id).

Convert the checkpoint with `eng/dspine-to-gguf.py` (pinned revision; backbone
`bf16`, `q8_0`, `q4_k` or `q4_k_m`, the bridge stays BF16; K-quants need the built
native library) and pass the file to `--draft-model`. It is a `dflash` GGUF with
`dflash.attention.causal = true` and `dflash.dspine.*` keys. The draft is one graph
(`ggml_ops_dspine.cpp`; the context inject is DFlash's) on `ggml_metal`,
`ggml_cuda` and `ggml_cpu`; there is no per-op path, so another backend refuses
the file at load, and a failing draft stops drafting with a warning.

`eng/dspine-reference.py` is a NumPy reference of the math. `GgmlOpsDSpineDraftTest`
and `DSpineDraftTests` check every stage, the candidates, the lattice and the
chain against it; its `real` mode recomputes drafts dumped from the real model
(`TS_DSPINE_DUMP`) from the checkpoint: four 16-row drafts on Qwen3.8-27B gave the
same chain at every position. TensorSharp keeps F32 activations where the
reference rounds the bridge to BF16; `TS_DSPINE_BF16_POINTS=1` rounds them as the
reference does and left acceptance unchanged.

**What to expect on Apple Silicon.** M5 Pro, Qwen3.8-27B-UD-IQ3_XXS on `ggml_metal`,
DSpine Q4_K_M (1.50 GiB) against the z-lab DFlash2 Q4_K_M, greedy,
`eng/qwen38-engine-bench.py` (thinking off, 512-token generations), two passes in
opposite orders; decode tok/s, and per verify step over every request:

| Arm | long_generation | long_prompt_4k | quality_tasks | Tokens/step | Draft | Verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 21.3 | 20.4 | 20.9 | | | |
| DFlash2, 7 drafts | 34.5 | 49.7 | 47.9 | 4.29 | 11.1 ms | 88 ms |
| DSpine, 7 drafts | 33.7 | 65.0 | 48.6 | 4.08 | 11.3 ms | 88 ms |
| DSpine, 11 drafts | 20.9 | 39.7 | 37.4 | 4.85 | 17.1 ms | 146 ms |
| DSpine, 15 drafts | 19.8 | 49.6 | 34.8 | 4.94 | 18.0 ms | 153 ms |
| DSpine, 15 drafts, gate 0.35 | 28.0 | 50.6 | 39.5 | 5.04 | 19.8 ms | 119 ms |

With thinking on (four math/code prompts) DFlash2 at 7 drafts made 5.17 tokens a
step, DSpine 5.06 at 7 and 5.95 at 15 (43.5, 42.3 and 29.6 tok/s). DSpine's 16-row
block does accept more per step (+15% over DFlash2 here; the checkpoint's card
reports +27% on GSM8K against a BF16 target), but on Metal a verify wider than eight
rows leaves ggml's small-batch matvec kernels and costs 146-153 ms against 88 ms
for eight, so the wider block would need ~9 tokens a step to win. At eight rows
DSpine drafts about as well as DFlash2 and costs ~0.2 ms more a draft, and its
8192-token window (DFlash2's is 2048) pays on a long prompt: the 4K needle answer
decodes at 65 against 50 tok/s, 97% of drafts accepted. Past the window the edge
goes: on one 16K-token prompt DSpine made 3.23 tokens a step against DFlash2's 3.56,
and its draft cost 13.7 ms against 11.4 (it attends an 8224-row ring), 41.5 against
42.1 tok/s. Sampled (temperature 1, top-p 0.95, top-k 20, quality tasks) the two
drafters are level: 4.33 against 4.48 tokens a step, 48.0 against 48.3 tok/s, with
the same pass rates. Greedy text was identical to DFlash2's on 40/40 requests at
eight and sixteen rows. See [How many rows to verify](#how-many-rows-to-verify).

**What to expect on NVIDIA.** RTX 5090, the same model, drafters and harness on
`ggml_cuda`. Setup: `MAX_CONTEXT=32768`, two passes in opposite orders,
2026-11-09, at `d4f33229`. Decode tok/s, pass 1 / pass 2; parallel_4 is the
aggregate of four requests:

| Arm | long_generation | long_prompt_4k | long_prompt_16k | quality_tasks | parallel_4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| plain | 88.8 / 96.0 | 89.5 / 90.4 | 83.5 / 88.6 | 89.6 / 94.5 | 188 / 200 |
| DFlash2, 7 drafts | 178.1 / 176.3 | 251.0 / 140.3 | 188.7 / 183.5 | 211.3 / 220.4 | 192 / 180 |
| DSpine, 7 drafts | 158.8 / 146.9 | 304.7 / 282.3 | 203.1 / 177.7 | 195.4 / 199.6 | 181 / 185 |
| DSpine, 11 drafts | 149.8 / 143.1 | 297.6 / 330.8 | 229.0 / 201.8 | 221.9 / 220.7 | 183 / 174 |
| DSpine, 15 drafts | 137.7 / 135.1 | 374.5 / 421.7 | 252.2 / 258.4 | 212.9 / 213.5 | 170 / 167 |
| DSpine, 15 drafts, gate 0.35 | 146.1 / 160.3 | 430.5 / 416.3 | 252.4 / 233.3 | 212.3 / 207.9 | 180 / 178 |

**Verify width.** Unlike on Metal, a CUDA verify wider than eight rows stays cheap:
18.3 ms a window at 8 rows, 21.7 at 12, 23.3 at 16. So DSpine's wider block pays
where drafts are accepted:
- After a 4K-token prompt, 15 drafts with the 0.35 gate decode at 2.2x DFlash2
  (85% of drafts accepted).
- After 16K, they decode about 30% faster.
- On free generation acceptance drops (23% for 15 drafts without the gate, 52%
  with it), and DFlash2 stays ahead: 177 against 153 tok/s.
- DFlash2's second 4K pass (140.3) was one 54-token answer; its per-window costs
  were in line with pass 1.

**Cost per window.** DFlash2 on long_generation: the draft takes 2.34 ms, the verify
18.9 ms, and the rollback 0. The persisted verify commits the accepted prefix.

**Greedy text.** Plain decoding is identical across passes, and every speculative arm
matches it on long_prompt_4k, long_prompt_16k, short_chat and parallel_4.
Elsewhere a near-tie can flip, because the multi-row verify is not row-invariant on
`ggml_cuda`, and wider windows flip more often:
- quality_tasks: 11-13 of 16 answers identical.
- long_generation: identical in 3/3 runs at DSpine 7 drafts, 2/3 at DFlash2 and the
  gated 15, 1/3 at 15, and 0/3 at 11.

The pass/fail verdicts are the same in every arm.

**Exact greedy text on `ggml_cuda`.** `TS_GGML_ROW_INVARIANT_DECODE=1` makes every
row of a verify window (and of a batched decode step) the one-row decode step's
row, bit for bit, so greedy speculative text is plain greedy text whatever the
drafts, with the exceptions below (see the [variable's row](env_var_feature_matrix.md)
for what it changes). ggml-cuda picks a product's, a token's experts' and an
attention's kernels by the step's rows, and each rounds its own way: a quantized
product's columns take the one-column mat-vec, a two-warp mat-vec from five
columns, few-row MMQ from 3 to 6 columns over rows of 2,048 values or more and MMQ
from nine; a token's experts take the one-token mat-vec alone and a warp a token
beside others; an attention's tiles and key splits follow its query rows from 3 to
5 rows on, and a row's key split follows the keys it reads. The mode computes a
window's rows with the one-row step's arithmetic and leaves the one-row step about as
fast as it was. Its attention gives each window row the keys its one-row step reads:
a window reads its last row's 256-key bucket (from its first row's band bucket with a
sliding window), so a row below that bucket, or past the band's, reads fewer keys
alone. Such rows attend each view of the window's keys they may read and keep their
own, which a row finds from its mask on the device. Past a matrix's one-layout width
that arithmetic is a mat-vec where ggml takes tensor cores, so it costs the verify:
on an A40, Qwen4-35B-A3B UD-Q4_K_XL verified 2 / 4 / 8 / 16 rows in 13.7 / 18.2 /
33.1 / 62.2 ms against 12.7 / 16.1 / 22.0 / 28.2 ms (the one-row step 10.5 ms in
both modes), and Gemma 4 E4B Q8_0 in 12.6 / 14.3 / 29.2 / 62.2 ms against 11.9 /
12.8 / 14.7 / 18.7 ms (the one-row step 11.5 against 11.3 ms). Speculative decoding
paid for it with 13% fewer tokens per second for Qwen4-35B-A3B with DFlash2 (four
drafts), 9 to 19% for Gemma 4 with eight n-gram drafts, and 1 to 4% with three.

In return, every verify row on both models matched its one-row step bit for bit
(without the mode no row of 96 did), and 160-token greedy text matched plain greedy
text on every prompt with DFlash2 and with n-gram drafts, where without it three of
four and two of four prompts parted. The exceptions:

- Qwen4-35B-A3B's MTP head and DFlash2 at three drafts need verify buffers given back
  to drop the plans traced over them (#507). Without that, one MTP prompt in three
  parted in both modes, because its windows ran over freed device copies. With it,
  both matched plain greedy text on four of four prompts, forced and governed, at
  -4 to -10% (MTP) and -3 to -14% (DFlash2) speculative tokens per second.
- Prompts are computed alone, in chunks of 2,048 tokens in steps of their own (a lone
  request's too). Prompts prefilled together, or beside other requests' decode rows,
  rounded apart from a lone run's, and four concurrent Qwen4-35B-A3B requests parted
  from their lone runs (3 or 4 of 4). Alone, all four answer as their lone runs. The
  cost falls on the first tokens of requests admitted together: the last of four
  short prompts took 228 to 276 ms against 137 to 249 ms, and the four requests
  1 to 5% longer in total.
- ggml-cuda sums a token's weighted routed experts in one kernel where its allocator
  placed the step's tensors apart, so whether it did followed the step, not the row.
  The mode's steps sum them unfused. A synthetic Qwen3.5 MoE's four-request decode had
  parted from its lone runs at one request on an A40 (`GGML_CUDA_DISABLE_FUSION=1`
  held it); its 2- to 4-row verify windows parted on an RTX 4090.
- The mode's one-row step keeps the norm's weight multiply and the experts' weighted
  sum unfused, so its greedy text can differ from the default one-row step's.

On an RTX 4090 (sm_89) the mode had held only some synthetic families' windows,
because ggml-cuda takes other kernels there. A one-row attention over an F16 cache
takes its vector kernel, whose parallel blocks follow the key tiles. So a window row
over its window's wider keys parted from 512 keys on, where a window crossed a 256-key
bucket. At 4K keys and more every head layout parted on the A40 and the 4090 alike,
because the MMA kernel's stream-k ranges follow the key tiles too. A QSA indexer's
products took a mat-vec, MMF (TF32) or cuBLAS with split K by the step's rows, which
picked another block at a near tie. With the fixes, all seven synthetic families'
windows of 2 to 16 rows match their one-row steps bit for bit on both GPUs. The key
views cost a verify window more attention: a synthetic Qwen3.5 of 16 Q4_K layers (4 of
them attention) verified 2 / 4 / 8 / 16 rows on the 4090 in 1.23 / 1.49 / 2.35 / 4.48 ms
against 1.19 / 1.41 / 2.18 / 4.10 ms at 512 keys, and in 1.28 / 1.60 / 2.59 / 4.90 ms
against 1.23 / 1.47 / 2.28 / 4.19 ms at 3.6K keys. Its one-row step stayed at 1.05 to
1.08 ms. Qwen4-35B-A3B UD-Q4_K_M verified 2 / 4 / 8 rows in 8.75 / 10.47 / 16.70 ms
against 8.64 / 10.28 to 10.90 / 16.24 to 16.31 ms at 512 keys, its one-row step 7.0 to
7.15 ms in both. On the 24 GB card its 16-row window had left 129 MiB free (a run keeps
128 MiB); it now takes a little more there, and the runtime refuses that width.

It is off by default.

## Rejection on a recurrent trunk

> **History.** The kernels and the caller this section describes (`ggml_ops_qwen35_verify.cpp`,
> `ggml_ops_qwen35_batched_verify.cpp`, `Qwen35Model`) were removed in 2026-11 with the family's
> own model class. The shared decoder runtime keeps the scheme: a verify window keeps the recurrent
> state after every row (`GraphRequest.RecurrentSnapshots`), and the commit sets each slot's state to
> the one after the rows it kept (`StandardDecoderModel.BatchedSpeculative.cs`). The measurements
> below were taken on the removed implementation.

Qwen 3.5/3.6/3.8 are hybrids: 48 of Qwen 3.8's 64 layers are GatedDeltaNet, and
GDN carries a recurrent state that a KV cache's "drop the rejected tail" does not
apply to. Rolling a partially-rejected verify back used to mean restoring a
pre-verify copy of that state and re-forwarding the accepted prefix through the
entire trunk - a second whole-model forward - because the state after row *m*
simply did not exist anywhere. On top of that the state (151 MB for this model)
crossed PCIe twice per step: uploaded into the verify graph, downloaded again
after it. Speculation therefore cost MORE than the plain decode it was meant to
beat: 15.5 tok/s against 18.3 for DFlash2, 15.7 against 18.3 for MTP.

Three changes, all in the fused verify kernel and its Qwen 3.5 caller, removed
that (`ggml_ops_qwen35_verify.cpp`, `Qwen35Model.GatedDeltaNet.cs`):

1. **The verify keeps one recurrent-state snapshot per row.**
   The TensorSharp `GatedDeltaNet` graph op takes a snapshot count and emits the last K
   per-token states; the conv state after row *m* is a window of a tensor the
   graph already builds. The state a rollback wants is therefore never
   recomputed - it is slot `N-1-accepted`.

   On GGML, single-snapshot graph nodes use `ggml_gated_delta_net_ext`. That API
   fixes the count at one, so TensorSharp retains the older GGML entry point
   for callers that explicitly request more than one snapshot.

2. **A snapshot is committed into the live state on the DEVICE.** Every cached
   verify graph binds its `*_state_in` from one shared device buffer, so writing
   a slot into it is visible to the next verify whatever shape it runs at. The
   state stops round-tripping: the next verify skips its upload, this one skips
   its download.

3. **The pre-verify snapshot becomes free.** A verify only READS the live
   slices - it writes its results to `*_state_out` and the snapshot slots - so
   the slices ARE the pre-verify state until a commit overwrites them, and a
   commit only happens after the rollback decision. `SpecSnapshotRecurrentState`
   copies nothing.

4. **The single-row steps stop round-tripping too.** A speculative session is
   not all verifies: when the drafter declines to propose, the step falls
   through to an ordinary one-row forward, and those ran the old download.
   Each one broke the device-state chain - 151 MB down, and the *next* verify
   had to upload it again - which on an MTP run (46 such steps out of 125) was
   most of what was left. A one-row step's post-window state is simply the
   `*_state_out` slices and nothing decides anything about it later, so the
   kernel now defers it as well and the caller commits slot -1 immediately:
   one device-to-device copy instead of 302 MB across PCIe.

The measured effect on Qwen3.8-27B, DFlash2, 256 prose tokens: `rollbackMs`
3604 -> 0, `snapshotMs` 919 -> 69, and 15.5 -> 20.9 tok/s. On the factual prompt
24.3 -> 31.7. Deferring the one-row steps (4) is worth a further 5-20% on top,
paired-run: DFlash2 factual 22.0 -> 27.1, MTP prose 19.1 -> 21.4.

Output is unchanged - in fact it is *more* exactly unchanged than before.
Committing on the device is a raw copy of the tensor the graph produced, where
the host round trip went through the state's unpack-and-repack; on the factual
prompt the device path reproduces plain decoding byte for byte while the host
path drifted in the last few tokens.

The old path is what a shape the kernel will not persist falls back to,
automatically. The cost of the snapshots is
VRAM: the GDN op's output grows by one state per slot, ~150 MB per slot for this
model across all 48 recurrent layers, which is the other reason the default
window is 3 rather than 8.

**On `ggml_cuda` the verify keeps the recurrence inputs instead.** A state per row
priced a wide window twice there. Every verify wrote a 151 MB state per row (1.2 GB
at eight rows) and copied every layer's conv window out once per row; and every
cached verify shape pinned all of it, so an eight-row graph alone was 1.2 GB of the
1.5 GB budget for cached verify graphs. A window whose length changes from step to
step - which is every window under the confidence gate - evicted and rebuilt a graph
on most steps: 56 builds for 56 verifies cycling through two to eight rows.

The CUDA verify now keeps what each recurrence consumed - the l2-normed q and k, v,
the gate, beta and the conv input window, about 6 MB per row for the whole trunk -
and the commit replays the accepted prefix from the input state, which the verify
only read, with the gate and beta of the rejected rows zeroed. Below 64 rows ggml
steps the recurrence row by row, and a row with g = 0 and beta = 0 leaves the state
exactly where the kept prefix put it, so the committed state is the one a snapshot
held: the same logits bit for bit over 120 verifies of one to eight rows with every
kind of acceptance (`GdnDecodeBench`, since removed, `TS_BENCH_MODE=verify TS_VERIFY_ACCEPT=cycle`,
and `CudaReplayCommit_LeavesTheStateASnapshotCommitLeaves` on a toy trunk). It is the
batched verify's commit (`ggml_ops_qwen35_batched_verify.cpp`): one captured graph
serves every acceptance. A fully accepted window commits the verify's own post-window
state, as before.

Qwen3.8-27B-UD-IQ3_XXS + DFlash2 Q4_K_M, RTX Spark N1X, 4.3K-token context,
median ms of the verify forward (`GdnDecodeBench`, since removed, `TS_BENCH_MODE=verify`, 12 steps
per row count; the commit after it costs 2-3 ms either way):

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| snapshots, one row count at a time | 49.3 | 50.7 | 54.0 | 57.9 | 60.1 | 65.0 | 72.3 | 79.3 |
| snapshots, row counts interleaved | 67.6 | 91.1 | 91.4 | 101.4 | 115.6 | 128.2 | 135.5 | 146.1 |
| replay, one row count at a time | 51.6 | 51.8 | 54.0 | 56.5 | 58.1 | 63.0 | 69.2 | 74.8 |
| replay, row counts interleaved | 51.1 | 51.8 | 54.2 | 57.7 | 59.2 | 62.5 | 69.3 | 76.4 |

A cached shape is now 20-60 MB instead of 0.3-1.2 GB, and the interleaved run built
each of its eight shapes once.

What is left of the growth from four rows to eight (+18 ms) is mostly the matmuls.
ggml-cuda serves one to eight columns with `mul_mat_vec_q`, which decodes every
weight block again for each column, and this checkpoint is mostly i-quants (IQ3_XXS,
IQ3_S, IQ4_XS, IQ2_*) whose decode is the expensive kind: the node profile puts +12 ms
of the growth there. Nine or more columns switch to the tiled `mul_mat_q`, which is
no cheaper here (a nine-row verify measured 88 ms against 84 at eight, and per weight
type IQ3_S and IQ3_XXS cost more under it), so padding a verify to nine rows does not
help. A matvec that decodes once for all columns would; that is a ggml kernel change.
Past eight rows the replay leaves `mul_mat_q` as nearly the only cost that grows: 9, 12
and 16 rows measured 76.2, 77.5 and 78.0 ms (interleaved; the snapshot path took 169 to
214 ms there), which is what a drafter with a longer block would verify at. The replay and
the snapshot commits left the same logits at those widths too.

With the replay, a DFlash window of 7 (an eight-row verify, the most ggml-cuda serves
with its matvec kernel) wins on every turn of a coding-agent workload against 3, and
`ggml_cuda` now defaults to it. Same pair and GPU, the server's coding config (KV q8_0,
temperature 0.3, top-k 20, top-p 0.8), decode tok/s, mean of two rounds (refactor
weighted by tokens, as its sampled replies run from 350 to 2,048 tokens):

| | agent edit | codegen | refactor |
| --- | ---: | ---: | ---: |
| plain (greedy, one round) | 20.2 | 21.0 | 20.5 |
| before, window 3 (the old default) | 34.5 | 45.3 | 42.1 |
| after, window 3 | 36.3 | 46.1 | 40.8 |
| after, window 5 | 36.8 | 57.6 | 48.6 |
| after, window 7 | **37.6** | **58.5** | **50.2** |
| after, window 7, gate off (`--spec-pmin 0`) | 35.6 | 58.7 | 47.1 |

Greedy (temperature 0), one round: window 3 32.3 / 41.3 / 36.8, window 7 37.6 / 59.6 / 45.9;
the build before the change ran window 7 at 26.5 / 40.1 / 33.7,
its verify costing 107 ms per step against 74 after. Window 7 keeps 4.9-5.0 tokens per
verify step against 3.4 at window 3. Only this GPU was measured; `--spec-draft 3` restores
the old window.

**GLM-5.3-Flash commits from saved inputs.** Its 34 KDA layers are the same
kind of recurrence (a gated delta rule with a short conv, with a per-channel
decay). Since 2026-12-15 it runs on the shared decoder runtime, where a verify
window keeps each row's KDA inputs (q, k, v, the per-channel log decay, beta and
the conv inputs) and, on a partial rejection, steps the kept rows again on the
live state with the same op - no per-row snapshots and no re-forward. A
speculating slot holds 39 MiB of verify state on the real model, against
~570 MiB for per-row snapshots at a four-row window. Speculative greedy equals
plain greedy on every Mac lane (synthetic fixtures); on `ggml_cuda` the 4x A40
runs measured n-gram at 78.1 tok/s against the previous engine's 42.0 on prompts
that quote their input, and the NextN head at 52.5 tok/s on free text. The trunk
prefers a window of 3 for the same reason Qwen 3.8 does.

Until 2026-12-16 on `ggml_vulkan` (and 2026-12-17 across nodes), GLM-5.3-Flash
ran on its previous engine, the Flash code of the native glm-dsa executor. It
drafted with n-gram only, ran the whole model as one graph per pass and kept one
device-resident arena per model: it copied every layer's conv tail and delta-net
state into it before a verify (~150 MB device-to-device) and back on a partial
rejection, after which the runtime re-forwarded the accepted prefix. Stage S11
(2026-12-17) deleted that engine, its snapshot exports
(`TSGgml_GlmKdaStateCapture` / `TSGgml_GlmKdaStateRestore`) included;
`Glm5NextSpeculativeRollbackTests` now checks the runtime's verify protocol.
Every lane drafts with n-gram and the NextN head on the shared runtime (across
nodes the driver, which runs the last stage, drafts).

## Sliding-window caches and rollback

A verify writes every row's K/V at its true position. Gemma 4's local (SWA)
layers keep exactly one window of positions in a circular cache — slot =
position % 512 — so once the context has wrapped, row `p+i` of a verify lands on
the slot that held position `p+i-512`. The token decoded right after a rollback
still attends to that position whenever two or more rows were rejected (its
window is `[q-511, q]` with `q = p+m+1`, and `p+i-512 >= q-511` for every
`i >= m+2`). Rewinding the position counter cannot bring those rows back, and
neither can the kept-prefix re-forward: it rewrites the accepted rows, not the
evicted ones. `Gemma4SwaRollbackExactnessTests` measures the damage on E2B: under
the window the first decode after a rollback agrees with plain decoding to 2e-3;
at a 900-token context it was off by 2.4-3.0 logits on a scale of 20, and greedy
output diverged within a couple of dozen tokens.

The trunk now keeps what a verify is about to evict — the rows of every
non-shared SWA layer whose slots the verify overwrites, ~16 KB per layer — and
puts the rejected ones back in `SpecOnVerifyAccepted`, before any rollback
decision. Only those byte ranges move between the host mirror and the device
copy (`TSGgml_SyncHostBufferRanges` / `TSGgml_UploadHostBufferRanges`), never
the whole cache. A trunk with a linear cache (every global layer, Qwen 3.5's
attention layers) needs none of this: a rewound position simply overwrites the
rejected rows later.

Which rows go back depends on what the executor does next, and the first version
got one case wrong. On a trunk whose verify KV is not kept on a partial acceptance
(`SpecVerifyPersistsAcceptedKv` false: dense Gemma 4 without per-layer embeddings,
12B and 31B, on the ggml and CPU backends) the kept prefix is re-forwarded, so
every saved row has to go back first. That restore also ran on a FULLY accepted
window, which the executor neither rolls back nor re-forwards: the committed rows
`p+1..p+K` were left holding the evicted positions `p+1-W..p+K-W`, and every later
token attended stale keys in place of its own recent context. On gemma-4-12B
(window 1,024) the second verify past the window came out 30-47 logits away from
plain decoding, and AgentTurnBench's streams diverged from plain greedy at token
10 of 192 (spec prompt, n-gram and draft head alike, on CUDA and Metal) and at
token 88 of 96 over a checkpoint clone; the stale context also cost acceptance
(n-gram 57% before, 89% after, 67.9 -> 100.8 tok/s against 46.5 plain on an A40).
The legacy `Gemma4Model.SwaSlotsToRestore` (removed with that model in 2026-11) restored every saved row only when the kept
prefix will be re-forwarded (`acceptedRows < verifyRows`) and nothing on a full
acceptance. `Gemma4SwaVerifyRestoreTests` pins the rule;
`Gemma4SwaRollbackExactnessTests.AcceptedDraftWindow_LeavesTheNextDecodeExact`
drives a real 12B trunk through a fully accepted verify past the window (26.5
logits off before the fix, 0.30 after, on Metal).

On the shared decoder runtime a sliding layer's ring has room for a step beyond
its window (Gemma 4 E4B: 1,024 cells for 512), so a verify evicts nothing that a
kept row reads and nothing is put back. How far a conversation may go back then
depends on the furthest row its slot was ever written, kept or not, and not on
its length: rejected rows, the rows an earlier rewind cut off and those of a
prompt that failed half way all lie in the cells of older ones. The slot carries
that mark through copies, checkpoints and checkpoint files (`Slot.Reached`). A
rewind past it is refused, and the prompt resumes from a checkpoint or runs from
its start. Until 2026-12-24 the length alone was asked, and two rewinds in a row
(an answer drawn again, then an earlier message edited) could answer from rows
that were gone, without a message. `RingRewindTests` pins the rule for Gemma 4,
GPT OSS and Muse-Glimmer.

## How many rows to verify

ggml's small-batch matmul kernels — ggml-metal's `mul_mv_ext`, ggml-cuda's
`mul_mat_vec_q` — serve 2 to 8 rows. A verify of 9 rows tips every matmul in
the graph onto the large-batch path, and that is what the default window of 8
produced. Measured on Gemma 4 E4B Q8_0 (M5 Pro, Metal, 1.1k-token context,
greedy, 160 tokens, plain 46 tok/s):

| window | verify rows | verify ms | draft head tok/s | n-gram tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 9 | 89 | 69 | 49 |
| 7 | 8 | 51 | **92** | 63 |
| 5 | 6 | 44 | 89 | **70** |
| 3 | 4 | 38 | 80 | 66 |

Gemma 4 therefore prefers a window of 7 on the ggml backends
(`SpecPreferredDraftWindow`), or 2 for a dense checkpoint on `ggml_metal` whose
matrix weights are mostly IQ4_XS (see
[Building against unchanged ggml](perf/ggml-without-patches.md)), the way Qwen
3.5/3.8 prefer 3 for their recurrent state, and the preference now applies to
every algorithm — n-gram used to take the raw option and verified 9 rows on
trunks that had asked for 3 or 7. N-gram
can also carry a preference of its own (`SpecPreferredNGramDraftWindow`): on
`ggml_metal` a dense Qwen 3.5-family trunk whose matrices are mostly IQ4_XS
drafts 12, a 13-row verify that crosses into the large-batch GEMM on purpose (see
[Building against unchanged ggml](perf/ggml-without-patches.md)). An explicit
`--spec-draft` still wins.

Two more things were hiding in the 8-row verify, both found with the phase
counters (`TS_GMTP_PROFILE=1`, removed with the legacy Gemma 4 model in 2026-11) on the real TensorAgent host path:

- **The per-op tail.** After the fused kernel the trunk ran the output norm, a
  262K-vocab LM-head matmul over the 8 rows and the tanh softcap as separate ops
  with host round-trips between them: 13 ms of a 58 ms E4B verify, 11 of 34 on
  E2B. The verify kernel now folds all three into its graph, the way the decode
  kernel already did for a single row (`TSGgml_Gemma4ModelVerify`'s trailing
  `logits_data / lm_head / final_norm / logit_softcap` arguments; the model
  passes them whenever it wants every row's logits and the output weight is
  quantized, `CanFoldLmHead`); the rows come back post-norm, which is what the
  draft head consumes, and the tail costs about 3 ms inside the graph. E4B: 58
  to 48 ms per verify.
- **IQ4_XS had no small-batch kernel on Metal.** ggml-metal's `mul_mv_ext`
  covers Q4_0/Q5_0/Q8_0/IQ4_NL for 2..8 rows and the K-quants for 4..8, but not
  IQ4_XS, which is what 234 of the E4B catalog model's tensors use (unsloth's
  gemma-4-E4B-it-IQ4_XS); an 8-row verify on it fell to the per-row `mul_mv`
  path and cost 4.5x a single-row decode. An earlier local ggml patch added
  the missing dispatch and reduced the trunk kernel from 53 to 42 ms. That
  patch has been removed: dependency fetching now consumes unchanged upstream
  ggml. TensorSharp instead uses a shorter automatic draft window for Metal
  trunks with IQ4_XS matrices and gathers PLE inside the existing fused verify
  graph. This avoids spending matrix work on long rejected suffixes and removes
  the separate PLE device/host round trips. Explicit draft-window settings still
  take precedence; other quantization formats keep their existing defaults.
  See [unpatched ggml validation](perf/ggml-without-patches.md) for the current
  measurements and reproducible checks.

The earlier patched implementation was measured by varying the window on the same host path (E4B
IQ4_XS, draft head, folded head, 5k-token context; plain step 15 ms):

| verify rows | verify ms | quote turn tok/s |
| ---: | ---: | ---: |
| 2 | 26 | 69 |
| 4 | 32 | 94 |
| 8 | 49 | 101 |

A line through those is 16 ms fixed plus 3.7 ms per row. The fixed part is the
verify graph itself: 2,136 nodes (51 per layer) built and encoded on every call,
where the decode kernel captures its graph once and replays it with input
refreshes (`G4DecodeCache`, rebuilt only when a window crosses a 256-token
stride). The slope is the small-batch kernel's design: `mul_mv_ext` handles
`r1ptg` = 4 rows per threadgroup and dispatches `ne11 / r1ptg` of them, so 8
rows read the weights twice. Persisting the verify graph per row count is the
next step on this path and is not done; it would take the 8-row verify to
roughly 35 ms. Until then, on E4B a verify is 3x a plain step, break-even is
about 30% acceptance, and the governor is what keeps prose from paying for it.

A parked speculator runs nothing but plain steps, and those used to go through a
one-row `SpecForward` — the fused decode kernel followed by that same per-op
tail — 14% (E4B) to 19% (E2B) slower than the ordinary decode while drafting
nothing. A speculator that needs no hidden state (n-gram) now takes the model's
own `Forward` for its plain steps on trunks that declare the two paths leave
identical state behind (`ISpeculativeTarget.SpecPlainStepUsesForward`; Gemma 4).

## Windows and drafts from measured cost

The window and the gate above were constants per family and backend, tuned where they were measured (a hybrid stack:
3, 5 on `ggml_metal`, 7 on `ggml_cuda`; Qwen4's DFlash2: 4 drafts behind 0.35; Gemma 4's head: 3 on `ggml_metal`, 8
elsewhere behind 0.15). Where a constant does not fit the device it loses. Gemma 4 26B-A4B with its draft head on an
RTX PRO 4000 chained eight head passes a step: 131 tok/s on prose against 160 plain, warm.

Under the cost governor the unified step now sizes both from a **cost table** and from the request's own counters
(`SpeculationYieldPolicy`):

- **The cost table** (`SpeculationCostTable`) holds what a verify step takes by its rows, what a draft pass takes by
  the tokens it is asked for, and what a plain decode step takes. It is measured once, when a model is first loaded
  with its drafter on a device (`StandardDecoderModel.SpecCosts.cs`, part of the load warm-up: a throwaway pooled slot,
  a 24-token dummy prompt, the windows the trunk runs for 2 to 9, 12 and 16 rows and, where a copy of the context may
  take them, 32 and 64, five passes each of which the first two build and record the plan, the drafter's passes
  through the speculator itself, each width until two passes past
  those two agree within 2%, six at most), and written to
  `TENSORSHARP_SPEC_COSTS_DIR` or `~/.cache/tensorsharp/spec-costs/`
  ([What measuring them costs a start](#what-measuring-them-costs-a-start)). Its key holds the model files, the
  architecture, the drafter, the backend, the processor and the threads the process may use, `CUDA_VISIBLE_DEVICES`, the
  name of each GPU the model runs on (a host with different cards keeps a table for each), the most sequences the
  scheduler runs at once and the build (the managed assemblies' and the native library's: building with another ggml
  release measures again). Later launches read it (the load line
  `Speculation costs: read ...` names the file) and never measure again while it exists; delete the file to measure
  again. A model that the Web UI or a request makes a running server load gets its table the same way, and so does one
  that TensorAgent loads with a drafter of its catalog on a computer (it keeps the tables in its own data folder); on a
  phone the app does not measure, and the speculator's own window and gate apply. A width whose buffers found no memory is marked as one the device cannot verify. Qwen4-35B-A3B UD-Q4_K_XL
  with DFlash2 on an M5 Pro (`ggml_metal`): plain step 14.1 ms; verify 14.4 / 18.0 / 19.8 / 21.3 / 22.6 / 24.0 / 25.3 /
  26.4 ms for 1 to 8 rows, 30.0 for 9, 31.4 for 12, 34.7 for 16; a draft pass 2.3 to 2.6 ms for 1 to 7 tokens.
- **Steps of several sequences** are measured too, because a step of four requests is not a step of one request
  with four times the rows: each sequence reads its own cache, a routed layer reads each row's own experts, and the
  plain step of several is another graph than their one-row verify. For 2, 4, 8 and 16 sequences (up to
  `TS_SCHED_MAX_RUNNING_SEQS`; throwaway slots beside the first, released afterwards) the calibration times their
  plain decode step, their verify at 1, 2, 4, 8 and 16 rows a sequence up to 64 rows in all (four passes, the first
  two build and record), and one draft pass for all of them where the drafter makes one (a block drafter's batched
  pass, the per-token heads' chained pass). A count between two measured ones is read on their line, one past the
  largest on the slope of the two largest, a window past the widest measured on the slope of its two widest; a
  table without these (a context too short to hold the passes) prices `n` sequences of `w` rows as `n x w` rows
  of one sequence and their drafts as a pass each.
- **Acceptance** is counted, not timed: the rate at which a proposal is accepted given the ones before it, by the
  drafter's own confidence (ten bins that start from the confidence itself, corrected per position) or by position
  where it reports none. The counts decay (a half-life of 14 windows) and a new request keeps half of them. They
  also age over steps whose proposals went unverified, and a step that would verify nothing weighs one row against
  the first proposal's estimate plus one standard deviation of what is known of it: an estimate that sank under a
  row's cost is tried again once its evidence is old, instead of being kept for good by never being verified.
- **The window** is the one whose expected accepted drafts most exceed the tokens its extra time is worth:
  `sum of P(first j drafts all accepted), j < w` minus `rate x (cost(w) - cost(1))`, where the rate is the tokens per
  unit of table time the requests have been decoding at, never under plain decoding's. A lone request's steps that
  verified a copy (prompt lookup, below) do not count towards that rate: a copy makes its tokens several times as fast
  as the drafter, but only while it lasts, and a row saves a token that the drafter would otherwise make. Counted in,
  they priced every row of the drafter out for a few dozen steps after a copy had ended. Several requests' steps count
  whole. No window pays: the anchor alone.
- **Few widths.** A width is a graph of its own, which `ggml_cuda` builds on its first step in a 256-key bucket of the
  KV cache and records on its second; the table prices the steps after that. The windows offered there are therefore 2,
  4, 8 and 16 rows. Qwen4 keeps the exact width, except for a lone request with DFlash2, which takes 2, 3, 5, 8 or 16
  rows: its windows used to come in ten widths, and on an A40 the steps that built and recorded them were 14% of the
  verify time.
- **Several requests** share the window chosen from the sum of their expectations, priced at the table's time
  for a step of that many sequences. A routed-expert model still splits its fixed budget of verify rows between its
  sequences (8 rows in all by default, which leaves three or more requests one proposal each or none). Offering them
  the trunk's own window (16 rows a sequence) with the table's cost as the bound was measured and not adopted: the
  table prices a steady step at a 24-token context, and windows that widen and change from step to step cost more
  than it says (`ggml_cuda` ran a verify 4 to 6 ms dearer after a step of another shape), so Qwen4-35B-A3B with its
  MTP head on an A40 decoded 174 / 222 tok/s in all at 4 / 8 requests against the budget's 198 / 277. On a Mac whose GPU
  runs the few-row step kernels (M5-class, `ggml_metal`, experts in GPU memory) more rows are cheap and the budget is 64:
  16 rows each for up to four requests, 8 for eight, 4 for sixteen, and the table decides within that.
- **The draft width** (a per-token head's chain, a block drafted as wide as its window) is the count whose expected
  yield pays for its passes and rows, planned again every four steps and after a window that kept all or none of its
  drafts. A block made in one pass is asked for whole, so DFlash2 proposes its seven.
- **Prompt lookup** (`ContextLookup`) proposes, beside the drafter, the tokens that followed the longest earlier
  occurrence (3 to 64 tokens) of the tokens the request ends with: up to the trunk's widest window, for every request
  of a step, sampled or greedy, without a drafter pass. It replaces the pass when it is expected to be worth more than
  one has been lately, and serves a request whose drafter is parked. Its acceptance is learned per class of match
  length. A copy that reaches the end of the text goes on with its own first tokens, so a line that repeats is proposed
  as often as the window holds it. `TS_SPEC_LOOKUP=0` turns it off.
- **Longer copies.** A lone greedy request's copy may take 32, 48 or 64 rows a step
  (`IBatchedSpeculativeTarget.BatchedCopyWindow`), where the table says that they pay: in a reply that repeats a file
  with a few changes nearly all of them are kept, and what a step costs beside its rows is then paid once for four times
  as many tokens. It holds on a single device for models whose layers keep nothing but K/V, since a rejected tail is
  taken back by the length of the cache alone: Gemma 4, Muse Glimmer and other attention-only models, not Qwen4,
  Qwen 3.5 or Nemotron-H, whose recurrent layers would need their state after every row (they keep to 16 rows). It
  holds on the ggml backends and the managed CPU executor. The direct CUDA and MLX executors keep to 16 rows too: a
  wider step is a prompt chunk to direct CUDA, whose NVFP4 products then quantize the activations to four bits
  (`GraphCapabilities.VerifyWindowRows`). So does a request with stop strings: its text is searched for them once a
  step is done, and the tokens kept past one would stay in the conversation. A sliding-window model's ring bounds the
  window by its step rows. The scheduler takes the cache blocks of such a window ahead of time while blocks are free,
  because a window ends where its sequence's blocks do.
- **The governor** judges each step at the table's time for its window and its draft pass, and prices plain decoding
  at the table's plain step. A lone request's rounds therefore take no baseline steps (the three or four plain steps
  a round ran to measure plain decoding): the table already holds the price, and each of them gave up the tokens a
  speculative step makes in its time. A lone request whose drafter is parked, and whose drafter picks up after a gap (a
  per-token head without state of its own), decodes on the plain step itself. Steps of several requests have a
  governor per count of sequences, on every model under the table (without one, only where the model asks for it):
  it reads the table's plain step of that many sequences, so it takes no baseline steps either, judges each step at
  the table's time for its window and the draft passes that ran, and parks the drafters of a count where drafting
  loses. Parked requests whose drafters all pick up after a gap decode on their plain step together.

**Nothing here reads the clock.** The policy decides which rows a verify computes, and on a backend whose multi-row
kernels round apart from its one-row ones another window can end in another token at a near-tie (see
[What greedy parity delivers](#what-greedy-parity-delivers)). A choice that followed live timings wrote different
text on two launches of one request. With the table on disk and counters of the requests served, the same sequence of
requests takes the same windows and writes the same text at every launch. Two builds never share a table (the key
holds the build), so the arms of an A/B each measure their own: point each arm's launches at one directory of its own
with `TENSORSHARP_SPEC_COSTS_DIR`, or a launcher that redirects `HOME` measures at every launch.

A request's stats line says which of the two sized it (`sizing=cost-table` or `sizing=window-gate`) and how much of
it prompt lookup carried (`lookupSteps`, `lookupAccepted`: the verify steps whose proposal was a lookup's and the
tokens accepted from them). `treeSteps` are the steps whose proposals branched ([below](#proposals-that-branch)).

What keeps the constants: an explicit `--spec-pmin` (that gate, exactly, and the speculator's window),
`TS_SPEC_ADAPTIVE=0`, a timing-free profile, a load without warm-up or a placement the calibration does not run on
(several devices, an executor that does not replay plans), and the single-sequence path. An explicit `--spec-draft`
stays the cap inside which the policy chooses.

Qwen4-35B-A3B with DFlash2 on `ggml_cuda`, one request at a time, greedy, 384 tokens a reply (tokens per second; three
starts, three replies a text in each). Before: at most 4 drafts behind 0.35, judged by the clock, no prompt lookup.

| Text | A40, UD-Q4_K_XL | RTX PRO 4000 Blackwell, UD-IQ4_XS |
|---|---|---|
| Code | 158 before, 151 now | 194 before, 209 now |
| Prose | 113 before, 114 now | 144 before, 152 now |
| Chinese | 108 before, 110 now | 130 before, 132 now |
| Editing a file | 225 before, 393 now | 304 before, 546 now |

Another window can end in another token at a near-tie, so the two builds write different replies, and one text decodes up
to 15% faster than the next: with three texts a row, a difference of a few percent is no difference.

### Proposals that branch

A verify window used to be one chain: the drafter's proposals, each after the one before, and everything behind the first
refusal was computed for nothing. A DFlash2 drafter knows more than a chain. Its selector scores every pair of candidates of
neighbouring positions, so a row spent on the second candidate of an early position is often likelier to be kept than one spent
on the tenth position of the main chain. With a drafter that hands over that lattice (`DraftLattice`) the unified step verifies a
**tree** (`DraftTree`) where the model and the backend can:

- **Growing it.** Proposals are taken best first, by the chance that the reply gets to them: the product of each one's chance
  given the one it follows. That chance is learned while the server runs, by a logistic fit over the drafter's own probability,
  the candidate's rank among its siblings and its depth (`SpeculationYieldPolicy.NodeChance`), one step of the fit a window, over
  evidence that decays. On recorded drafts of three drafters it chose windows as good as a fit over the whole reply made
  beforehand. How many of the proposals are verified is the cost table's decision, as it is for a chain: up to 15 a request, or as
  many as an explicit `--spec-draft` allows.
- **How deep to draft.** A drafter whose pass takes longer for more positions is asked for as many as the last trees made use of:
  what a tree verified at a depth, less what its rows cost, against what the drafter's next position costs.
- **Verifying it.** Rows stand in the order they were taken in, so the K/V they write lies in the window's cells as a chain's
  does. A row takes its position from its depth, and its attention mask lets it see the text before the window and the rows it
  follows. A recurrent layer steps every row from the state after the row it follows; Mistral 5's delta products do that inside
  one kernel, whose window holds the path of each row.
- **Keeping it.** The accepted proposals are the path from the anchor to the last row whose token was drawn. Where that path is
  not the window's first rows its K/V moves down to where the chain's would lie, in the trunk's caches and in the drafter's ring
  (by the host where the caches are its memory, by a small graph on a GPU with memory of its own), and the recurrent layers commit
  the path's rows. Each emitted token is still drawn from the row of the text before it, so a
  sampled reply keeps its distribution.

It runs on one device with f16 or f32 K/V for Muse Glimmer (`ggml_metal`, `ggml_cuda`, `ggml_cpu`) and Mistral 5 (`ggml_metal`),
for one request and for several together. Every other model and backend verifies chains. Two backends were measured and trees were
no faster there, because each row costs much of its own: a row of Glimmer 1.5's INT4 products takes 12 ms on the direct CUDA
backend, and 3 to 20 ms up to the ninth row on `ggml_vulkan` (an A40: 49.2 tok/s with trees and 49.0 with chains, over 38 prompts).
Chains also stay for prompt lookup's copies, an explicit `--spec-pmin`, `ggml_cuda`'s row-invariant steps
(`TS_GGML_ROW_INVARIANT_DECODE=1`) and runs with `TS_SPEC_TREE=0`. The stats line counts the steps whose window branched
(`treeSteps`).

What it brings depends on what a row costs. On Muse Glimmer 1.5 a verify of 16 rows takes little longer than one of four; on
Mistral 5 each row reads experts of its own. Greedy requests to the server on an M5 Pro (20 GPU cores), tokens a second, chains
and then trees (means over 16 coding, 8 prose, 8 Chinese and 6 reasoning prompts, up to 384 or 400 tokens each):

| Model | Code | Prose | Chinese | Reasoning | Four requests at once |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B INT4-Q4_K, DFlash2 | 90 → 104 | 40 → 46 | 24 → 29 | 80 → 95 | 190 → 201 |
| Mistral 5 Nano UD-IQ2_XXS, DFlash2 | 98 → 105 | 74 → 78 | 81 → 83 | 106 → 115 | 179 → 178 |

On `ggml_cuda` (a slice of an RTX PRO 6000 with 46 SMs and 24 GB), Muse Glimmer 1.5's greedy replies to the same prompts: code
131 → 150 tokens a second, prose 51 → 64, Chinese 37 → 43, reasoning 125 → 139; four at once 344 → 373 in all. On a whole A40, with
replies of up to 256 tokens: code 183 → 208, prose 92 → 109, Chinese 63 → 71, reasoning 175 → 208; four at once 427 → 448.

A tree's rows are the rows of the chains it holds: the tests compare them bit for bit where the kernels are the same ones, and
the likelihood of a held-out text is the same through trees, chains and plain steps ([eng/TeacherForcedNll](../eng/TeacherForcedNll/README.md)).
As with any change of the window, a greedy reply can part from plain decoding's at a near-tie
([What greedy parity delivers](#what-greedy-parity-delivers)).

### Proposals for a reply that samples

At a temperature above 0 the token of a row is drawn, and a drafter that proposes its likeliest tokens is refused wherever the
draw falls on another one. But nothing keeps the drafter from knowing the draw. TensorSharp's sampler gives every token id a
number of noise (`DrawNoise`), a function of the reply's seed, of the token's place in the reply and of the id, and takes the token
whose log weight and noise together are the largest. That draws each token with exactly the share its weight has (the Gumbel-max
rule; the 64 likeliest tokens are compared one by one, all others as a group), and the numbers of the next rows are known before
those rows are computed. So a DFlash2 drafter's candidates are scored under the same numbers (`DraftLattice.Under`), for trees and
for chains, and it proposes the tokens that are likely to be drawn rather than the likeliest ones.

Nothing about the reply depends on it. The drafter's scores only decide what is verified; every token is still drawn from its own
row by the same rule, so the distribution is the model's, and one seed gives one reply with and without a drafter, up to
near-ties between the kernels of different windows. Replies at the settings of the presets, M5 Pro (tokens a second, without
the noise and then with it; means of three seeds of 500 tokens each, whose texts part at such ties, so that one cell is good to a
few percent):

| Model | Code | Prose | Reasoning | Chinese |
|---|--:|--:|--:|--:|
| Mistral 5 Nano, DFlash2 | 75.5 → 77.7 | 67.5 → 71.6 | 99.4 → 104.9 | 67.1 → 69.4 |
| Qwen4-35B-A3B, DFlash2 | 169.8 → 175.9 | 82.3 → 80.7 | 180.8 → 191.2 | 78.4 → 79.2 |
| Muse Glimmer 1.5, DFlash2 | 107.7 → 107.8 | 29.7 → 30.8 | 102.1 → 108.2 | 24.8 → 24.6 |

On `ggml_cuda` (a slice of an RTX PRO 6000) Muse Glimmer 1.5's replies to 22 other prompts at temperature 1, three seeds each, went from
60.8 to 64.6 tokens a second in prose, from 40.7 to 39.7 in Chinese and from 124.0 to 130.2 in reasoning. On an A40, 44 replies at
temperature 1 were 3.9 % faster with Mistral 5 and 1.7 % with Qwen4-35B-A3B (standard errors 1.1 and 1.0).

`TS_SPEC_NOISE=0` proposes the likeliest tokens as before. Drafts of a token-by-token head (MTP) are picked on the device and do
not take the noise.

### What measuring them costs a start

The first start of a model with its drafter on a device waits for the measurement; the later ones read the file. The
presets of `config/` on an A40 (`ggml_cuda`, files in the page cache; from the launch to the first `/health` that
answers; medians of four starts, five for Qwen4-35B-A3B measuring, one for 26B-A4B reading its table):

| Model | The measurement | Ready, measuring | Ready, reading the table |
|---|---|---|---|
| Gemma 4 E4B Q8_0 | 2.9 s | 5.8 s | 2.7 s |
| Gemma 4 26B-A4B UD-Q4_K_XL | 3.3 s | 7.1 s | 3.7 s |
| Qwen4-35B-A3B UD-Q4_K_XL, DFlash2 | 8.2 s | 13.0 s | 4.8 s |

The very first start of a build took another 1.2 to 2.7 s (two or three starts a model): it also compiles, and records
for the starts after it, the methods that a start runs.

A table is one JSON file of about 2 KB, `<model>-<hash>.json` (`XDG_CACHE_HOME` is honoured for the default directory).
A start whose key differs measures again and keeps a file of its own: after an update of TensorSharp, with another
drafter, GPU, processor or `TS_SCHED_MAX_RUNNING_SEQS`. The load line says which it was: `Speculation costs: measured in
N ms, written to PATH` or `Speculation costs: read PATH`.

**In a container** the home directory is new at every start, so every start measures. Keep the tables in a directory on
a mount that the server's user can write: a new named volume belongs to root, and the images of
`TensorSharp.Server.Host/Dockers` run as uid 1000. The record of the methods and CUDA kernels a start uses can go to the
same mount (`TENSORSHARP_JIT_PROFILE_DIR`; beside the server binary otherwise, so in the container's own layer):

```bash
docker run ... -v /srv/tensorsharp-cache:/cache \
  -e TENSORSHARP_SPEC_COSTS_DIR=/cache/spec-costs -e TENSORSHARP_JIT_PROFILE_DIR=/cache/jit-profiles ...
```

The next container of the same image on the same kind of machine reads them: the key does not hold the host name, which
is new for each container. This follows from the code; it was not tried in a container. A directory that cannot be
written only means that each start measures for itself (`not written: this launch only` in the load line).
`TS_SPEC_ADAPTIVE=0` starts without the measurement, and gives up what it is for: the measured windows and drafts, and
the governor.

## Stops inside a verify window

A chat prompt contains the turn boundary several times, so an n-gram drafter
proposes exactly that continuation after an end-of-turn token, and the trunk
agrees with it. The accept loop used to take those rows: the engine then ended
the sequence at the stop and trimmed the token list, but the accepted rows past
it stayed in the cache — a retained holder was longer than the tokens it was
recorded as holding, and on a sliding-window ring those rows had evicted
positions the next turn still attends to. The executor's draw hook now returns
no token once a stop (end-of-turn, or the repetition guard) has been accepted,
so the loop ends there and the rows past it are rejected rows, which the ring
backup restores; a window never starts at a stop token either
(`EngineSpec_EosInsideAcceptedWindow_StopsAndTruncatesTrailingDrafts` checks
the trunk holds exactly the prompt and the emitted tokens).

## What the governor measures

The cost governor's verdict is about the (model, drafter, backend) triple, so
the executor now shares ONE governor across every request it arms: a chat's
short turns no longer each pay a fresh probe round to rediscover that drafting
loses on prose (it still re-probes with backoff). And while a learned head that
can resume after a gap is parked, its plain steps take the model's own decode
(the carry is captured again by the first step after the park) — before, the
parked baseline was a one-row speculative forward with a per-op head, dearer
than the real plain step, and the governor kept calling speculation a win
against that inflated baseline: E4B-IQ4_XS on the host benchmark ran prose at
23-40 tok/s under it, against 65 plain. A request that cannot decode two tokens
(`maxTokens: 1`, the warm-up) is never armed.

The probe itself is paid in speculative steps, which on a losing pairing are the
dear ones (E4B-IQ4_XS with its draft head spends about four plain steps per
speculative one, so an eight-step re-probe every 64 tokens kept prose 30-50%
slower while nominally parked). After a losing verdict a re-probe is three steps
and the park backs off to 256 tokens; a winning verdict restores the full probe.

A winning verdict is not a blind hold either. Every turn starts with the same
thinking preamble ("The user is asking me to write three short paragraphs..."),
which a draft head predicts almost perfectly, so the first probe of a prose turn
wins honestly and the free prose behind it then loses at 12-17% acceptance: held
for 64 steps that ran E4B-IQ4_XS prose at 30-34 tok/s against 65 plain in two of
three runs (61-69 verify steps of ~80). While a win holds, the governor keeps
timing its speculative steps against the plain baseline the round measured and
parks once they average a loss, so a wrong win costs a handful of steps, not
sixty-four. The hold is still re-measured every 64 steps (three plain
steps, since the speculative samples are productive) to refresh the baseline.

Those plain steps are not free where drafting wins by a wide margin: each gives up
the tokens a speculative step would have made in its time, about three where
speculation is three times cheaper a token. On a lone request of Qwen3.8-27B NVFP4
+ DFlash2 (direct CUDA, RTX PRO 4500, `--spec-draft 7 --spec-pmin 0`) the re-checks
took about eight plain steps a 512-token request and cost 4-6% of its speed
(governor plain=20.6 spec=6.0 ms/tok). So a WIDE win - speculation at two thirds
of plain decoding's cost a token or less, on the round and on the long-run evidence
alike - is re-checked less and less often: its hold grows fourfold each time it is
confirmed (256, 1024, then 4096 steps), and its re-check measures one plain step
behind the one it drops. Any other verdict - a narrow win, a loss, a hold that
stops winning - starts the hold over at 64 with the full baseline, and a long hold
is no blinder than a short one: it parks as soon as its speculative steps average
a loss. The 27B's lone requests then run at main's speed again (C=1 wave tok/s
0.992x a build that does not govern a lone request's unified step, against 0.944x
with 64-step holds), and a losing pairing parks as before.

What "average a loss" means changed after Qwen3.8 Flash Next (M5 Pro, DFlash2):
judging on the last eight steps - and a re-probe on three - parked speculation
for up to 371 steps of a request whose speculative steps cost 13-27 ms a token
against 30-35 plain, because one window that accepts little reads as a loss
when a step emits anything from one token to a whole window, and each loss
doubles the next park. Verdicts now compare long-run evidence: every measured
step on either side, token-weighted and decayed 3% per further step of that side
(a half-life of ~23 steps). A probe or a hold wins if its own samples or that
evidence say so. A loss that holds still flips it quickly - a drafter at a
quarter of the acceptance and four times a plain step's cost (E4B-IQ4_XS prose)
parks after ~7 steps, one just over the margin after ~11 - while a win that
comes in bursts (seven windows that accept nothing, then three that accept
everything) is no longer parked. Flash Next, greedy long generation: 40-43 ->
44-47 tok/s (46-47 with the governor off); Strata's sampled standard-v1
requests, pooled: 36.2 -> 39.8 tok/s (42.0 off). `TS_SPEC_ADAPTIVE=0` still
turns the governor off.

The governor is shared by every request an executor runs, so a park earned on
one turn's text would carry into the next: a quote turn after a prose turn
reached 99% acceptance and still ran 122 of its 135 steps plain under a 128-step
park. A new request caps whatever park is left at the first interval and
forgets the backoff (one loss is remembered, so the re-probe stays the short
one): the new turn re-probes within its first 32 steps, and a re-probe that
loses parks 32, not 256 - with the backoff kept, one noisy three-step re-probe
parked the remaining 200 steps of a quote turn that runs 85 tok/s against 65.
The first park is 32 rather than 16 because on a losing turn each re-probe is
three dear speculative steps, and 16/32/64/128 fitted four of them into a
160-token prose turn where 32/64/128 fits two.

The per-turn stats line reports what the governor did:
`governor plain=15.3ms/tok spec=29.1ms/tok wins=0 losses=2 parked=96`.

A probe also ends early: once four measured speculative steps in a row have
accepted nothing, the verdict is a loss and the remaining probe steps - each a
verify costing 2-4x a plain step for one token - are not paid. An n-gram drafter
on free prose accepts nothing for whole turns (30 drafted, 0 accepted over 10
verifies on Qwen 3.5-9B).

Two accounting rules matter for those verdicts. A step whose draft HEAD ran and
proposed nothing (under its confidence gate) is recorded as a SPECULATIVE sample
of one token: the head pass is in its cost, and charging it to the plain side
inflated the baseline every verdict is measured against; worse, a head that
stayed under its gate never filled the probe's speculative quota, so the round
never closed and the head ran unparked on every step. A matchless n-gram
lookup is recorded the same way even though it paid no head pass: its step ran
on the speculative path's plain step, which on a trunk whose state families
differ (Qwen 3.5) is the dearer one, and that is precisely the cost a parked
step avoids; recording it as plain instead inflated the baseline and let n-gram
run through prose unparked (Qwen prose 47 to 38 tok/s). The consequence that
four matchless steps park an n-gram drafter is intended: it re-probes within
32 steps. And the plain baseline is taken with the
model's own decode step while the speculator is parked or calibrating, never
with a one-row speculative forward: on Qwen 3.5 that costs a state-family
switch each way per round (the verify family's state drained to the host, the
decode graph re-seeded, and back), which is the price of a baseline that is
not 25% inflated - an inflated one made prose look like a win.

Two more rules protect the trunk. The sampled token itself can complete a
repetition loop; the engine then stops at it and truncates every accepted draft
from the sequence, which a bound holder that cannot be truncated (Qwen 3.5)
would keep, leaving the next turn a cache longer than its tokens. The executor
therefore runs the guard on the sampled token before drafting and verifies
nothing past a token it is about to stop at. And Qwen's pre-verify recurrent
snapshot settles the fused decode's device-resident state into the host mirrors
first: a parked run leaves the state in the decode graph's slot, the executor
snapshots before the verify forward that would sync it, and a rollback from a
stale snapshot (the host-mode verify, the per-op fallback) would continue from
the pre-park state.

Greedy verification is exact only up to the kernels' arithmetic: the 8-row
verify kernel and the 1-row decode kernel accumulate in different orders, so a
token that is a near-tie in the logits can come out differently depending on
which kernel produced it - and which one did depends on the governor's timing.
The stream-equality benchmarks pass on their prompts; on the host benchmark one
run in ten took a different (still well-formed) greedy path at such a tie. How
large that disagreement is per backend, and what it does to a long greedy
stream, is measured in [What greedy parity delivers](#what-greedy-parity-delivers).

A holder can only be speculated on by a trunk that forwards on the BOUND cache
(`ISpeculativeTarget.SpecTrunkFollowsBoundCache`; Gemma 4, the Qwen 3.5 family,
Qwen 3.8 Flash Next and GLM-5.2 / GLM-5.3 (`glm-dsa`) on the native executor declare it, the default is
false and the executor warns once for a model that does not). Qwen 3.5 used to
lose the request at position 0 when tried: not because its state went to the
wrong cache - every field the speculative trunk
touches is what `BindSequenceCache` swapped in, and a holder switch drains the
verify graph's device-live recurrent state into the outgoing holder first - but
because entering its speculative session flipped `SupportsPerSequenceFusedForward`
off, so the planner re-routed the holder-resident sequence to the linear path on
the next step. The capability no longer depends on the session; entering the
session is a one-time transition (it used to hard-drop every holder's Metal
decode graph on every speculative step) and the fused decode leaves the session
itself, draining the verify family's state, when it is next asked to run.

Qwen's plain steps have a second subtlety. Its fused decode and its verify graph
keep the recurrent state in different device families, and switching costs a
drain and a re-seed each way (~50 MB per direction on the 9B, ~150 MB on the 27B). A one-row pass through
the verify family costs 25.6 ms against 20.4 for the fused decode, so a parked
speculator - 32 to 256 plain steps at a time - ran prose 25% slower than plain
decoding while drafting nothing. `SpecPlainStepUsesForward` now routes a PARKED
plain step through the fused decode, and `SpecPlainStepCostsFamilySwitch` keeps
an ordinary no-proposal plain step inside the verify family, where alternating
with verifies is free. Prose came back to within 5% of plain.

## What greedy parity delivers

The contract, stated exactly: every token speculation emits is drawn from a
trunk row whose input tokens are the tokens plain decoding would have fed at
that position. It is the argmax of *a* correct forward of the right prefix -
but of a K+1-row forward, not of the one-row decode the plain path runs, and
the two are different kernels. Wherever the top two logits are further apart
than the two kernels disagree, the token is the one plain greedy would have
produced; at a closer near-tie it can be the other one, and from there the two
streams are different, equally well-formed continuations. Nothing stronger is
delivered on a GPU backend, and a stream-equality check against plain greedy is
therefore evidence about the prompt's margins as much as about speculation.

On `ggml_metal` how far the two kernels disagree depends on the rows of the step, those of all its requests together. Up to eight of
them a K-quant product is F32's result to about 2e-7. A step of nine rows or more takes its rows as halves, as ggml-metal's own products
of several rows do, which moves a product by about 2.5e-4 of its size, so its argmax can be the other one at a somewhat wider tie. The
text is as likely: over 55,296 tokens of text the perplexity of Mistral 5 through windows of 16 rows is 6.059 with
rows as halves and 6.058 with F32's (0.0002 ± 0.0004 nats a token), and the argmax is the same one at 99.1% of the positions.

The 2026-09-16 campaign reported every server-side Gemma 4 speculative variant
differing from plain greedy (6/6 512-token decode cases on E4B, 12B and
26B-QAT) plus n-gram divergences under a JSON grammar (Qwen 3.6-35B-A3B token
50, gemma-4-12B token 56) and over a shared-prefix checkpoint clone
(Muse-Glimmer token 20, gemma-4-12B token 88). Two different things were
behind that, and telling them apart takes more than the first mismatch - past
it, every row compares a different prefix. `AgentTurnBench --spec-diagnostic
--spec-diagnostic-teacher-force` keeps the speculative run on the plain token
path so every row stays a same-prefix comparison, and reports the logit error
of each row class and every argmax flip with its margin (see the
[AgentTurnBench README](../benchmarks/AgentTurnBench/README.md)).

**A real bug (fixed).** gemma-4-12B's first verify past its 1,024-token window
was 0.1-0.3 logits from plain decoding and the second was 30-47 logits off, with
29 flips at margins of 5.6-25 logits in 192 tokens: a fully accepted window had
its sliding-window slots overwritten with the positions it evicted
([Sliding-window caches and rollback](#sliding-window-caches-and-rollback)).
That is the 12B "token 10 of 192" divergence, the checkpoint-clone divergence
at token 88 (its generation crosses the window) and the low 12B acceptance;
with the fix AgentTurnBench's spec (n-gram and draft head, 192 tokens) and
newchat (96 tokens) streams on an A40 are identical to plain greedy.

**Kernel arithmetic (bounded, not fixed).** Everything else measured is a
bounded row error with flips only at small margins. Teacher-forced, one A40
(`ggml_cuda`) unless named; error = max |spec row - plain one-row decode row|
over the vocabulary:

| model, prompt, drafter | rows | median / max error | flips (reference top-two margin of each) |
| --- | ---: | --- | --- |
| E4B Q8_0, server decode prompt, `ggml_cpu`, n-gram | 96 | 0 / 0 (bit-identical) | 0 |
| E4B Q8_0, server decode prompt, `ggml_metal` (M5 Pro), n-gram / draft head | 256 | 0.0024 / 0.014, 0.0026 / 0.0079 | 0 / 0 |
| E4B Q8_0, server decode prompt, n-gram | 512 | 0.52 / 3.27 | 4 (0.046, 0.081, 0.095, 0.141) |
| E4B Q8_0, server decode prompt, draft head | 512 | 0.51 / 1.72 | 5 (0.081, 0.095, 0.141, 0.240, 0.243) |
| 12B QAT UD-Q4_K_XL, spec prompt (1,419-token prompt), n-gram, after the fix | 192 | 2.22 / 7.47 | 0 (smallest margin in the run 1.96) |
| 12B UD-Q4_K_XL (the non-QAT file), spec prompt, `ggml_metal` (M5 Pro), n-gram, after the fix | 192 | 0.15 / 0.82 | 0 |
| 12B QAT UD-Q4_K_XL, JSON grammar, n-gram, after the fix | 58 | 1.86 / 5.63 | 2 (0.081, 0.269) |
| 26B-A4B QAT UD-Q4_K_XL, server decode prompt, draft head | 256 | 1.72 / 6.70 | 7 (0.025 - 0.361) |
| Qwen 3.6-35B-A3B UD-Q4_K_M, JSON grammar, n-gram (window 3) | 64 | 0.73 / 3.53 | 2 (0.023, 0.070) |
| Qwen 3.6-35B-A3B, spec prompt, n-gram (window 3) | 96 | 1.41 / 6.05 | 0 |
| Muse-Glimmer 30B UD-Q4_K_XL, newchat chat B prompt (linear trunk), n-gram | 96 | 0.28 / 0.90 | 1 (0.041) |

The error does not grow with the number of verifies or rollbacks (it is the
same order in every eighth of every run), `ggml_cpu` was bit-identical on E4B, and
every flip lies inside twice its row's error - kernel arithmetic, not a state bug.
The campaign's Qwen JSON divergence at token 50 is the teacher-forced flip at row
50 (margin 0.070). Its 12B JSON divergence (token 56) and Muse checkpoint-clone
divergence (token 20) sit next to near-ties in these runs (12B row 53, margin
0.081; Muse row 24 on the linear trunk, margin 0.041), but the 12B campaign run
predates the sliding-window fix and its prompt crosses the window, so that one
is not attributed to either cause by this evidence.

Where the `ggml_cuda` disagreement comes from, measured on E4B: a one-row
speculative forward is bit-identical to the plain decode, while every multi-row
forward - a verify, a kept-prefix re-forward, and the plain path's own two-token
prefill forward - lands 0.40-0.65 logits away (`--spec-diagnostic-rowcheck`),
insensitive to the KV dtype (f16 and f32 give identical rows), the persistent
decode graph and the in-kernel PLE gather. An op probe on the A40
(`docs/validation/campaign-2026-09-16/spec-parity/batch_probe.cpp` (local validation evidence, not committed))
finds the batch-shape dependence in ggml-cuda's matmul kernels, not in
attention: a row of a BF16 matmul computed with others differs from the same row
alone by up to 8.3e-3 on values of ~4 (the one-row result matches a float64
reference to 4e-7), F16 by 1.5e-3, F32 by 3e-3 from four rows up, while Q8_0,
Q4_K and Q6_K rows agree to 7e-7 and `flash_attn_ext` queries to 7e-5. E4B's
per-layer-embedding projection is BF16 and feeds every layer. Holding it as F32
made row 0 of a two- or three-row verify bit-identical, but row 1 of the same
verify still differed by 0.42, the default window verifies eight rows, and row 0
of a four-row verify was back to 0.49, so that change was not kept: equivalence at the default width needs batch-invariant ggml-cuda
matmul kernels, and the quantized 12B/26B/Qwen errors (1-2 logits median) point
at further batch-shape-dependent paths in the MoE and larger models that were
not isolated here. Metal agrees 15-200x more closely on the same code.

What that means in practice: on `ggml_cuda`, expect a speculative greedy stream
to match plain greedy for as long as the prompt's top-two margins stay above
roughly one logit (code, quoted text, JSON keys) and to take a different branch
at a word-choice near-tie in free prose - the campaign's "deterministic
algorithm" / "mathematical function" pairs. For a byte-exact comparison against
plain greedy, compare with speculation off, or on `ggml_cpu`.

## Switching it at run time

`InferenceEngine.UpdateSpeculation(SpeculationOptions)` replaces the policy for
every step from then on without rebuilding the engine: queued like a trim, applied
on the engine thread between steps, the executor drops its armed contexts and
re-arms under the new policy on the next turn (`BatchExecutor.SetSpeculation`).
`InferenceEngineHost.UpdateSpeculation` hands it to the standing engine. It exists
for a settings switch and for an A/B that must not reload the model between its
passes. TensorAgent calls it whenever it applies its settings
(`AgentAppHost.ApplySettings` → `ApplySpeculationSetting`) and from the on-device
benchmark between its passes. The Speculative decoding switch on the app's native
Settings page only saves the setting, so on its own it takes effect at the next
model load, or when another settings change is applied.

## The 2026-09 ggml_cuda regression, and what is left

Speculation on Qwen 3.5-0.8B under `ggml_cuda` measured **5.3x SLOWER** than
plain decoding (108.5 tok/s plain, 20.5 tok/s with the n-gram drafter). Drafting
was not the cost: over that run `draft=1 ms` and `verify=355 ms` against
`plain=4647 ms` for 93 steps, i.e. the steps where the drafter proposed nothing
cost 50 ms/token where the non-speculative engine spends 9.2.

The chain, in the order it has to be read:

1. `LinearSpecTrunk.ForwardPlain` sends an UNPARKED plain step to `SpecForward`
   (the verify graph family) whenever the model declares
   `SpecPlainStepCostsFamilySwitch`. That is right for an isolated plain step
   between verifies and wrong for a long run of them.
2. The governor never parked, so the run never left that family. Its plain
   baseline read **247.4 ms/token** against a true 9.2, because the only plain
   steps it sampled were calibration steps that pay a graph-family transition.
   Against that baseline a 44 ms speculative step is an overwhelming win.
3. Parked steps - the one clean, amortized measurement of plain cost the
   governor ever takes, 32 to 256 of them per park - were explicitly discarded
   as "not samples".

Three changes, none model-specific:

* `SpeculationCostGovernor.Record` now feeds parked steps into the plain
  baseline (skipping the first, which pays the transition).
* `SpeculativeExecution` counts consecutive no-draft steps and, after two,
  takes the model's own decode for the rest of the run - the switch is amortized
  by the run itself.
* The plain branch stopped allocating a vocabulary-sized logits array per token.

A fourth is Qwen 3.5 specific: `ggml_cuda` now keeps the gated-delta-net
recurrent state on the device across a speculative step instead of draining it
to host mirrors and re-uploading it, which is what Metal already did.

Measured after, same machine, same prompt: **1.13x slower** than plain
(112.4 -> 99.3 tok/s) with the governor parking correctly. Isolating the fourth
change with its kill switch shows it is worth 1.67x on its own (99.3 with it,
59.3 without).

### Measure on a quiet machine, or do not measure

The first pass at the numbers below reported a 246 ms verify step, a 65 ms state
snapshot and 67 ms plain steps, and concluded that the verify path had a
per-call floor no acceptance rate could pay for. **That conclusion was wrong, and
the cause was the measuring environment.** An `nvidia-smi -l 1` left running on
the box for eight hours was taking the driver lock every second; on a 0.8B model
whose decode step is launch-latency bound, that inflated everything and made
otherwise identical runs vary by 3x - plain greedy read anywhere between 105 and
293 tok/s with the same code and the same prompt.

With that process killed, identical runs agree to a few percent. Always check
`ps -eo pcpu,pid,comm --sort=-pcpu` and `nvidia-smi --query-compute-apps` before
believing a speculative measurement.

### What a speculative step actually costs

Qwen 3.5-0.8B Q8_0, ggml_cuda, quiet box, drafting forced on
(`TS_SPEC_ADAPTIVE=0`): 57 drafted, 10 accepted, 19 verifies, 76 plain steps.

| phase | per call |
| --- | ---: |
| verify step | 8.7 ms |
| recurrent-state snapshot | 3.0 ms |
| plain step on the speculative family | 5.3 ms |
| plain step on the non-speculative route | 3.4 ms |

These are sane numbers, and they say where the loss comes from. A verify plus its
snapshot costs 11.7 ms and emits, at 17% acceptance with a 3-token window,
1.53 tokens: 7.7 ms per token against 3.4 ms for a plain decode. The plain steps
on the speculative route cost 5.3 ms rather than 3.4 ms.

So beating plain decoding is an ACCEPTANCE problem, not a floor problem. At
11.7 ms per verify a break-even against 3.4 ms/token needs about 3.4 accepted
tokens per verify.

And on this scenario the drafter cannot get there. Widening the window does not
help at all - tokens emitted per verify stayed at ~1.5 for windows of 3, 8 and 16,
while drafted tokens rose from 57 to 218 - so it is the FIRST drafted token that
is usually wrong, not the tail. Tightening the match instead (`--spec-pmin`,
which scales the required n-gram context length) kills drafting outright: at
pmin 0.5 the drafter proposed 18 tokens in 105 steps, and at 0.75 and 1.0 it
proposed none. A 2-token context matches somewhere in a 2,777-token corpus almost
always, and almost always in the wrong place; a 6-token context never matches at
all. The model is not echoing its prompt verbatim in this scenario, so there is
nothing for a suffix matcher to find.

With the governor on and the default window, speculation measured 0.87x, 0.93x
and 0.94x of plain across three runs, every stream identical. That is the honest
current state: the regression is gone, the remaining 6-13% is the speculative
route's residual per-step overhead, and closing it further needs a workload where
a drafter can actually earn its verify.

### A correctness bug at a nine-row verify (Qwen 3.5, ggml)

> **History.** Measured on the removed `Qwen35Model` and its `ggml_ops_qwen35_verify.cpp`; the
> workaround and the fix site below refer to that code. The shared runtime's preferred windows keep
> the same values (`StandardDecoderModel.SpecPreferredDraftWindow`: 3, or with a block drafter 7 on
> `ggml_cuda` and 5 on `ggml_metal`); the nine-row case has not been re-measured on it.

Speculation's whole contract is that the emitted stream is what plain greedy
would have produced. On Qwen 3.5-0.8B / ggml_cuda that contract **breaks once the
verify batch reaches nine rows**, which is a draft window of 8 or more.
Reproducible, with `benchmarks/AgentTurnBench --scenarios spec --spec-file 2000`
and `TS_SPEC_ADAPTIVE=0` to force drafting:

| draft window | verify rows | result |
| ---: | ---: | --- |
| 6 | 7 | identical to plain greedy |
| 7 | 8 | identical to plain greedy |
| 8 | 9 | **diverges at token 74** |
| 9 | 10 | **diverges at token 74** |
| 10 | 11 | **diverges at token 74** |

The culprit is the per-row recurrent-state snapshot path. Turning the snapshots off
(with a switch since removed) at draft window 8 produces an identical stream; leaving
them on diverges. Nine rows
is also where ggml's 2..8-row matvec kernels give way to the large-batch path,
which is the same boundary Gemma 4 already avoids for speed
(the legacy `Gemma4Model.SpecPreferredDraftWindow`: 7, or 2 for a dense, mostly IQ4_XS
checkpoint on `ggml_metal`; that model was removed in 2026-11).

**The default on `ggml_cuda` is not affected.** `Qwen35Model.SpecPreferredDraftWindow` is at most 7
on a recurrent trunk (a DFlash drafter on `ggml_cuda`; 3 otherwise), and a preferred window
replaces the DEFAULT only - it never overrides a number the operator typed. So on
`ggml_cuda` this is reachable by passing `--spec-draft 8` or wider, and not otherwise. That
measurement predates the replayed commit, which no longer keeps
snapshot slots on `ggml_cuda`; it has not been repeated on that path. On `ggml_metal`, n-gram's default
for a dense, mostly IQ4_XS Qwen 3.5-family trunk is 12 drafts, a 13-row verify;
a `ggml_metal` verify wider than eight rows now replays the accepted prefix at
commit, as `ggml_cuda` does, instead of keeping the last three recurrent states
(until 2026-11-09, an earlier rejection there restored and re-forwarded the
accepted prefix). On an M5 Pro,
Qwen3.8-27B-UD-IQ3_XXS, n-gram 12 on three copy prompts (1,110 tokens, identical
text): 42.2 -> 46.6 tok/s, rollback 27.7 -> 0 ms per verify step, the 13-row
verify graph 496 -> 97 MB; a DSpine block of 16 (six prompts, identical text):
15.5 -> 18.6 tok/s, rollback 85.9 -> 0 ms per step, the 16-row graph 509 -> 119 MB.
The earlier three-state comparison produced identical tokens too (see
[Building against unchanged ggml](perf/ggml-without-patches.md)).

**Workaround until it is fixed:** `--spec-draft 7` or lower.

Two C#-side guards were tried and do NOT work, which is worth recording so nobody
repeats them: requesting one snapshot instead of N moved the divergence from
token 74 to token 33, and additionally turning off the deferred state download
moved it to token 18. The native read its snapshot switch itself for
`fv_snapshots_cfg`, so that environment variable disabled a combination the
managed side could not reproduce by toggling its own arguments. The fix belongs in
`ggml_ops_qwen35_verify.cpp`, in how the snapshot slots are captured and
committed for a batch wider than eight rows.

### Device-resident recurrent state: fast, wrong, removed

Keeping the gated-delta-net conv and delta state on the device instead of moving
~60 MB per call was a large win on paper and broke the output, so the
experiment (an opt-in that was never the default) was removed:

* Resident on every call: the stream diverged from plain greedy at token 53. A
  resident call updates the state IN PLACE, so
  `SpecSnapshotRecurrentState`'s shortcut - the live slices ARE the snapshot,
  because a verify only reads them - stops being true, and a rejected draft rolls
  back to nothing.
* Resident on single-token calls only, leaving verifies with separate in/out
  buffers: diverged at token 2, and gave up the plain-step win as well.

Making it correct needs a real snapshot in resident mode. The state is already on
the device, so a device-to-device copy is about 0.2 ms for 60 MB on an A40 - the
expensive part was always the host round trip, not the copy.
`BackendType.Cuda` already has that path (`MtpSnapshotRecurrentStateCudaDevice`);
ggml_cuda does not.

<a id="nemotron-h-refuses-speculation"></a>
## Nemotron-H: from a refusal to the shared runtime

Nemotron-H speculates on the shared decoder runtime (`NemotronRuntimeModel`) with n-gram drafts, with the Nemotron 3.5
MTP head (the trunk's NextN block, or an MTP GGUF via `--draft-model`), and with Nemotron 3.5 Lightning's published
DFlash and DSpark block drafters (`--draft-model`). One graph lowering serves its decode steps and its
verify windows, so they run the same attention and MoE code. The Mamba-2 layers keep every verify row's scan state (the
K snapshots of `ggml_ssm_scan`) and conv history, and committing an accepted prefix copies that row's state into the
live one. Measured on Nemotron 3.5 Lightning (Q4_0, `ggml_cuda`, one A40):
- The MTP head accepted 64.5-85.7 % of its 3-token drafts and decoded 1.12-1.24x as fast as plain decoding.
- n-gram drafts ran at 0.95-1.03x.
- Verify windows matched the plain steps' argmax on 24/24 rows, and on 24/24 and 23/24 rows with rewinds.

A speculative stream follows plain greedy decoding up to the GPU batch-shape near-ties every family has: MTP streams
parted where plain decoding's top two logits were 0.06-0.19 apart (see [what greedy parity
delivers](#what-greedy-parity-delivers)).

The DFlash and DSpark drafters run as the runtime's block-draft graph programs on every executor:
- **DSpark.** Its Markov head is chained on the device. Its attention sinks are the attention op's fifth operand
  (`ggml_flash_attn_ext_set_sinks` on GGML; a sink column of the softmax on the tensor executors). Its block is causal,
  and its bonus anchor leaves 7 drafts in an 8-row block.
- **DFlash.** It attends the whole history, which is served with a window of the trunk's context (at most 8,192
  positions), and its rotary is YaRN-scaled.

On Lightning Q4_0, the acceptance length (accepted + verifies) / verifies was:
- DSpark: 2.8-6.2 on `ggml_cuda` and 2.8-5.6 on `cuda`, decoding at 0.85-1.52x and 1.03-1.58x of plain decoding;
- DFlash: 1.7-3.5, at 0.74-1.22x.

NVIDIA reports 3.75 and 3.16 at draft length 7. A verify of 8 rows on this MoE trunk costs about three decode steps,
which bounds the speed-up. Details: [Nemotron-H](models/nemotron.md#block-drafters-dflash--dspark).

The legacy per-op `NemotronModel` refused speculation, and the record of why follows. The 2026-09-16 campaign ran
Nemotron 3.5 Lightning (`nemotron_h_moe`, MXFP4_MOE) with its DSpark drafter. No draft was ever accepted, every solo
greedy request differed from the same request without the drafter, and decode ran at 0.55x. Measured in-process on one
A40 (`ggml_cuda`), one question at a time:

| Question | Result |
| --- | --- |
| Is the rollback exact? | Yes. Snapshot, a 4-row verify of wrong tokens, restore + rewind, then plain decode: logits identical to plain decoding (max \|diff\| 0) for 47 steps. |
| Does a one-row `SpecForward` equal `Forward`? | No: 0.16 after the first token, up to 1.1 over 48 steps; first argmax flip at step 33. It passes `isDecode: false`, which routes the MoE through the batched-by-expert path instead of the per-token decode kernel. With the decode flag it is identical. |
| Do verify rows equal plain decoding? | No: 0.2-0.8 per row for a 4- or 8-row verify. Running the MoE row by row leaves 0.2-0.5; running MoE **and** attention row by row makes it exact (the Mamba-2 multi-row scan is already exact). |
| What does an exact verify cost? | 116 ms for 4 rows row by row (4.1x a 28 ms plain step); the batched verify is 187 ms; one DSpark block is 70 ms per-op. |

So in the legacy model an exact verify cost as much as decoding its rows one at a time, before the drafter ran, and an
inexact one changed the output. It reported `SpeculationRefusal`, refused DFlash/DSpark drafters before reading the
file, and served plain decoding with a one-time warning.

The drafter had its own bug, in shared code: DFlash's attention-sink path added
the per-head sink to the post-softmax attention weights. A sink is a logit that
joins the softmax denominator (`ggml_soft_max_add_sinks`, gpt-oss); adding it
afterwards spread tens of units of attention mass evenly over a ~1000-key window.
With teacher forcing on the trunk's own greedy tokens, the first draft matched the
next token 0 of 47 times before the fix and 17 of 47 after it. Later block
positions stayed weak (mean accepted prefix 0.45-0.57, where NVIDIA reports 3.75
of 7 on SPEED-Bench).

The shared runtime found four more faults in how the export was read:
- The loader probed `blk.0.attn_sinks`, but the export names the sinks
  `blk.N.attn_sinks.weight`, so the sinks were silently dropped.
- `dflash.sample_from_anchor` is stored as a bool, which the string read took for
  a missing key, so it ran as true. That made row 0 a draft instead of the bonus
  anchor.
- The block's causal mask was not applied.
- The encoder's last target, 52 on a 52-layer trunk, is the stream leaving the
  stack, which the loader refused.

With these fixed, the acceptance lengths above follow.

## Measuring it

On the phone, `TensorAgent/scripts/bench-spec-device.sh` deploys the app, launches
it with `TENSORAGENT_SPEC_BENCH=1` and pulls back `specbench.log`: the same four
turns (a one-word answer, prose, a file quoted from the prompt, the same text quoted
from the model's own answer) under plain and speculative decoding, twice each,
switching the engine's policy in place, with prefill and decode rates per turn
(`TensorAgent.Core/Hosting/SpeculationBench.cs`). The Mac host benchmark runs the
same turns as `TensorAgentTtftBench --scenarios spec`, with `--no-spec` for the
other half of the A/B.

`benchmarks/AgentTurnBench` drives the engine — the path the server and
TensorAgent use — with the conversation shapes an agent produces and reports,
per request, the tokens per prefill step, TTFT, prefill and decode rates and the
speculative counters; it compares every speculative stream against plain greedy
token for token. `TS_SPEC_DRAFT=N` sets the window (the legacy Gemma 4 model's `TS_GMTP_PROFILE` phase timing went
with it in 2026-11).

Final Mac numbers on the TensorAgent host path (M5 Pro, ggml_metal, the phone's
settings, a 5k-token system prompt, greedy; `benchmarks/TensorAgentTtftBench
--scenarios spec` against `--no-spec`, three speculative runs each, decode tok/s):

| model | turn | plain | speculative |
| --- | --- | ---: | ---: |
| E2B Q8_0, n-gram | one word (32 tok) | 78 | 72-74 |
| | prose (159 tok) | 77 | 73-74 |
| | quote the prompt (218 tok) | 76 | 145-190 |
| | quote own answer (218 tok) | 78 | 161-179 |
| E4B IQ4_XS + draft head | one word | 65 | 42-44 |
| | prose | 65 | 53-57 |
| | quote the prompt | 65 | 82-100 |
| | quote own answer | 65 | 86-89 |
| Qwen 3.5-9B IQ4_XS, n-gram | one word (1 tok) | - | - |
| | prose | 49 | 46-47 |
| | quote the prompt | 49 | 78-86 |
| | quote own answer | 49 | 89-90 |

Prefill (tokens per second of fresh prompt) is unchanged within noise in every
row: speculation touches decode only.

On the phone (iPhone 17 Pro Max, `TensorAgent/scripts/bench-spec-device.sh`,
Release build, the app's own chat path, 160-token budget, two passes per mode;
mean decode tok/s plain -> speculative, and the first-token cost of the setting):

| model | one word | prose | quote the prompt | quote own answer | first token, spec minus plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| E4B IQ4_XS + draft head, run 1 | 4.8 -> 4.5 | 6.5 -> 8.2 | 7.1 -> 13.3 | 14.1 -> 14.2 | +0.1 to +0.6 s |
| E4B IQ4_XS + draft head, run 2 | 8.4 -> 4.3 | 7.0 -> 6.6 | 12.3 -> 15.5 | 12.6 -> 14.8 | +0.1 to +0.2 s |
| Qwen 3.5-9B IQ4_XS, n-gram, run 1 | - | 7.2 -> 6.6 | 8.2 -> 10.4 | 6.3 -> 10.0 | +0.0 to +0.5 s |
| Qwen 3.5-9B IQ4_XS, n-gram, run 2 | - | 6.5 -> 5.0 | 5.1 -> 9.7 | 6.3 -> 9.7 | +0.1 to +0.2 s |

Read these as shapes, not decimals: the phone runs both models under memory
pressure (a few hundred MB free, the compressor busy), plain decode itself
swings between passes (one plain quote turn stalled at 0.9 tok/s for four
minutes and was dropped from the mean above), and the app samples at
temperature 0.7 so passes answer differently (the "one word" prompt sometimes
gets a 32-token thinking answer). What holds across all four runs: quoting and
echoing decode 1.2-1.9x faster with the setting on; free prose runs 0.8-1.0x
of plain (the governor's probe is dearer on the phone, where a verify is more
expensive relative to a plain step); and every turn pays 0.1-0.6 s more to its
first token with the setting on, which is the per-turn arming - a fresh
holder per chat means fresh verify graphs - and is the part that would repay
work next. E2B was not installed on the phone at the time, so its on-device
row is missing; on the Mac host path it is the strongest of the three. The one-word turn is the first turn of the
process and pays the 8-step probe once; prose is the governor's floor (a probe,
then parked re-probes); quoting is where drafting pays. Qwen 3.5 (n-gram only in the catalog: no draft
head ships for it) speculates on the same holder path since the session fix above.

## Concurrent requests

On the shared decoder runtime (the Qwen 3.5 family, Qwen 3.8 Flash Next and the other families it
serves) concurrent requests do speculate: the unified step drafts each speculating request over its own
drafter state and verifies every window in one forward (see
[the unified step](design/unified-execution.md#the-unified-step)). The drafters run once a step for every
request too: per-token MTP heads chain together, and a DFlash or DFlash2 drafter drafts every request's
block in one graph program (each request on its own ring and mask, the weights and the head read once
for all of them). The verify keeps the rings itself: its own program writes every window row of every
request into that request's ring at its position, and the commit bookkeeps each request's kept rows, the
next draft's carried row among them, so no feature row goes to the host and back and no catch-up program
runs (a verify that cannot write the rings returns the features to the model, and the commit writes the
kept rows from them). Each request's `draft` is then its share, and `catchUp` is 0. On ggml_metal, DFlash2
keeps its fused selector tail request by request, which measured faster there (the drafter's products are
compute-bound on an M5 Pro past 8 rows), and the requests' catch-ups are written in one program when the
step ends. On direct CUDA several requests' verify windows also share launches: each layer's delta-rule preps (each
request's conv history and scan inputs written with it), delta-net scans, gated norms, query/key preps (each request's
cache writes with them) and attention windows of every request run in one kernel launch each, every request's values
its own launch's.
The rest of this section describes
the per-sequence and holder paths of the other families; its Qwen arena and holder notes predate the
runtime.

On those paths a multi-sequence step never speculates: the planner rejects both speculative
paths for it, and the per-sequence fused path speculates only when the request
is alone in the engine (a solo step with no other sequence running: while a
newcomer prefills, the lone decoder gets steps of its own between the
newcomer's chunks, and speculating on those delayed the newcomer's first token
by 600 ms on E4B), so the batched kernels (Gemma's token-batched fused decode, Qwen's arena
decode, the paged batched path) serve every running sequence in one graph and
a neighbour's latency stays bounded. Letting the lone decoder keep speculating
beside a newcomer's prefill chunk was tried and measured: the running stream
gained, but the newcomer's first token slipped from 776 to 1,429 ms on E4B
(every chunk step also carried a verify) and on Qwen each such step switched
holders and drained the verify family's state, so the gate stays strictly solo.

A request keeps its holder across a mixed phase, and since 2026-09-09 it keeps
its speculative context too. A solo request starts in the primary linear cache
with a linear speculative context; when a neighbour arrives it is adopted into
a per-request holder, and the context now moves with it (its linear trunk
forwards on whatever cache is bound). Once the request is solo again the
executor resumes that context over the tokens the interlude took plainly
(`SpeculativeExecution.CatchUp` commits them to the drafter with no hidden
rows, which n-gram and a head that resumes after a gap accept; the governor
counts the steps against its park or hold). Before that the context was
dropped and re-armed from scratch on every 1 -> N -> 1 transition - the whole
context re-indexed for n-gram, and a fresh probe of eight verifies - which
staggered short requests hit on every arrival and every completion.

Measured with `benchmarks/AgentTurnBench --scenarios conc --conc 1,2,4
--spec-engine ngram|auto [--conc-stagger 600]` (M5 Pro, Metal, 32-token
answers, decode aggregate tok/s after the last first token; both the engine
default path and the app's holder path give the same picture):

| model | arrival | plain 1 / 2 / 4 | speculative 1 / 2 / 4 | first token, plain vs spec (2 / 4) |
| --- | --- | ---: | ---: | ---: |
| E2B Q8_0, n-gram | simultaneous | 77 / 80 / 88 | 80 / 81 / 87 | 639 vs 634 / 1556 vs 1528 |
| | staggered 600 ms | - / 60 / 50 | - / 55 / 50 | 478 vs 472 / 558 vs 552 |
| E4B IQ4_XS + draft head | simultaneous | 68 / 68 / 73 | 69 / 68 / 73 | 1201 vs 1203 / 2662 vs 2678 |
| | staggered 600 ms | - / 43 / 40 | - / 44 / 40 | 776 vs 764 / 1377 vs 1358 |
| Qwen 3.5-9B IQ4_XS, n-gram | simultaneous | 51 / 59 / 83 | 46 / 58 / 79 | 2228 vs 2182 / 4638 vs 4581 |
| | staggered 600 ms | - / 59 / 34 | - / 58 / 33 | 2182 vs 2150 / 3271 vs 3338 |

Every cell is at parity with the setting off, within run-to-run noise. Two
things had to change to get there, both found with this benchmark. The first
run of the staggered rows showed E2B 5-11% down and, once the engine log was
read, an E4B newcomer's first token at 1,397 ms against 797: the first request
had armed on the linear path at its prefill and run its whole prompt through
the speculative context (33-36% slower than the fused prefill), and the
newcomer waited on it. That is the late-arming change above. The second was the
context churn on every 1 -> N -> 1 transition, now the resume described above.
A third idea - letting the lone decoder keep speculating beside a newcomer's
prefill chunk - was measured and rejected (the newcomer's first token slipped
by 600 ms on E4B), as was speculating on a solo step while another request is
still prefilling; the gate is "alone in the engine".

## Where n-gram pays

`--spec-type ngram` needs no trained weights, so it works on any checkpoint of a
family that can speculate (see [Adding a new model](#adding-a-new-model)),
including those that ship no speculator at all. It drafts by finding where the
last few tokens occurred earlier in the context and proposing what followed, so
it is strong exactly where the answer quotes its input: summarizing, editing,
translating or answering about a document, repetitive structured output, code
with repeated identifiers, agentic tool loops. On free-form prose it finds
nothing, every step degrades to a plain decode, and the cost governor keeps that
cheap.

Lookup is O(1) per step (an incrementally maintained hash index per n-gram
order), and every hit is verified token by token, so a hash collision can only
cost a rejected draft.
