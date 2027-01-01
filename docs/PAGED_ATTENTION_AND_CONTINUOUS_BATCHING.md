# Paged Attention & Continuous Batching in TensorSharp

[English](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md) | [中文](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md)

This document is the current implementation reference for TensorSharp's
vLLM-style paged KV cache, its Radix prefix cache, and iteration-level continuous
batching. The server routes inference through this engine.

Read it as an implementation reference, not a universal performance claim. The
generic paged K/V pool is host-resident and remains a bottleneck, while supported
model/backend pairs can instead use device-resident, token-batched fused decode.
Throughput therefore depends on the selected and accepted execution path. See
[Measured Concurrency Behavior](#measured-concurrency-behavior).

## Current Status

| Area | Status |
|---|---|
| Server engine | `ModelService` (TensorSharp.Chat, shared by the server and TensorAgent) owns one `InferenceEngineHost` per loaded model. `ChatGenerationPipeline` submits rendered prompts to the engine and streams tokens from `InferenceRequestHandle`. |
| Scheduler | `ContinuousBatchScheduler` admits waiting requests, preempts running work when block pressure requires it, applies a per-step token budget, and adopts each admitted prompt's reusable prefix from the prefix cache. |
| KV storage | `BlockPool`, `BlockTable` and `PagedKvStorage` hold fixed-size physical blocks with ref counts and LRU free ordering. The block bytes live in **managed host memory**. |
| Prefix cache | The Radix tree (`PrefixTree`, driven by `PrefixCacheCoordinator`) is the default in the server, CLI generation and TensorAgent: one index for reusable pages, retained conversation states and shared-prefix checkpoints. `TS_SCHED_PREFIX_CACHE=0` or `--no-prefix-cache` turns reuse off. See [Radix prefix cache](#radix-prefix-cache). |
| Batched execution | Models that implement `IBatchedPagedModel.ForwardBatch` pack all scheduled sequences into one model call with explicit `positions`, `slotMapping`, `queryStartLoc`, and per-sequence block tables. |
| Fallback execution | Path selection is centralized in `ExecutionPlanner`: model+backend capabilities (`ExecutionCapabilities`), operator overrides (`ExecutionOptions`), and per-step request features produce an `ExecutionPlan` (selected path, fallback chain, rejection reasons). A model may still decline a specific batch with `NotSupportedException`; the step then falls to the plan's next candidate, ending in the per-sequence KV-swap path. |
| Native attention | `TSGgml_PagedAttentionForward` gathers paged K/V in C++ and dispatches `ggml_flash_attn_ext`. |
| Speculative decoding | Optional speculation for solo (non-concurrent) sequences, and for concurrent ones on the shared decoder runtime (Qwen 3.5 family, Qwen 3.8 Flash Next and the other families it serves): learned draft heads (embedded NextN / MTP, Gemma 4's separate `gemma4-assistant` GGUF, Qwen 3.8 Flash Next's shared MTP head), block drafters (DSpark, DFlash) and the weight-free n-gram speculator. `BatchExecutor` drives the shared `SpeculativeExecution` draft / verify / rollback core for models that implement `ISpeculativeTarget`. Off by default; `--spec` (CLI and server) or `--draft-model`. See [Speculative decoding (MTP / NextN)](#speculative-decoding-mtp--nextn). |
| Throughput under concurrency | The generic host-resident `BatchedPaged` route does not itself scale aggregate decode; one Gemma 4 measurement saturated near **69 tok/s**. On a model that implements `TryForwardBatchedFusedDecode`, the per-sequence-fused route first attempts one device graph for the active decode subset and falls back per request only when that batch is ineligible or declined. See [Measured Concurrency Behavior](#measured-concurrency-behavior). |
| Queue API | `/api/queue/status` reports the engine's live load: requests processing, requests waiting for a batch slot, and requests completed. Nothing serializes requests outside the engine. |
| Diffusion models | DiffusionGemma does not enter this autoregressive `ForwardBatch` contract. CLI generation uses `DiffusionGemmaSampler`; the Web UI uses `DiffusionBatchScheduler` to batch denoising work at block boundaries. |

## Measured Concurrency Behavior

The results below are path- and model-specific. They explain why the generic
host-resident paged route remains slow; they do not describe a model/backend pair
that successfully takes token-batched fused decode.

- **The measured host-paged path did not turn concurrency into aggregate
  throughput.** On gemma-4-E4B / 1x Blackwell through the server's chat endpoint, the
  `BatchedPaged` route saturates at roughly **69 tok/s** no matter how many
  sequences are in flight.
- **The cause is where the K/V lives.** `PagedKvStorage` is managed host memory,
  so the batched path gathers a sequence's history out of host memory and pushes
  it across the bus for every layer of every step. Even the native kernels
  zero-copy only Q and OUT — `ggml_ops_paged_attention.cpp` says as much: "K and
  V are still passed as host scratch arrays (the caller gathers …)". That is
  about a **7.7x per-token penalty** against per-sequence fused decode, and it
  grows with total history.
- **The default concurrent path is capability-driven.** On models that declare
  `SupportsPerSequenceFusedForward`, `ExecutionPlanner` selects `PerSequenceFused`
  at N >= 2. The executor first offers an eligible decode subset to
  `TryForwardBatchedFusedDecode`, which can amortize the weight read in one graph
  (including Gemma 4's kernel with per-sequence cache capacities). The shared
  decoder runtime's families (the Qwen 3.5 / 3.6 / 3.8 family and Qwen 3.8 Flash
  Next among them) take the unified step instead: every running request's rows in
  one forward over its own slot. If the model declines, the same step falls back
  to N isolated fused forwards; the server logs the first successful batch and the
  reason for the first decline.
- **What does work.** Iteration-level scheduling, prefix sharing (the Radix tree
  by default), preemption, per-sequence native slots, per-request fused holders, and
  capability-gated token-batched fused decode. A decline preserves correctness
  and fairness but may return throughput to the round-robin ceiling.

## Layered Architecture

```text
Adapters (Web UI / Ollama / OpenAI)
        |
        v
ChatGenerationPipeline
  - render prompt
  - prepare multimodal embeddings
  - submit SequenceState
  - stream InferenceRequestHandle tokens
        |
        v
InferenceEngine
  - worker thread
  - submit / abort API
  - completion futures
        |
        +--> ContinuousBatchScheduler
        |      - waiting / running sets
        |      - token and sequence budgets
        |      - block allocation / preemption
        |      - prefix adoption (Radix tree)
        |
        +--> BatchExecutor
               - runs the path ExecutionPlanner selected
               - per-sequence fused, batched ForwardBatch,
                 or the per-sequence KV-swap fallback
               - samples decode tokens
               - captures newly full blocks
        |
        v
BlockPool + PagedKvStorage   (managed host memory)
```

### Core Components

| Component | File | Role |
|---|---|---|
| `KvBlock` | `TensorSharp.Runtime/Paged/KvBlock.cs` | Physical block metadata and ref counts. |
| `BlockPool` | `TensorSharp.Runtime/Paged/BlockPool.cs` | Allocates, frees, ref-counts, and evicts blocks. |
| `BlockTable` | `TensorSharp.Runtime/Paged/BlockTable.cs` | Maps each sequence's logical block ids to physical block ids. |
| `PagedKvStorage` | `TensorSharp.Runtime/Paged/PagedKvStorage.cs` | Byte slabs keyed by physical block id. |
| `PrefixTree` / `PrefixCacheCoordinator` | `TensorSharp.Runtime/Scheduling/PrefixCache/` | The Radix prefix cache: radix keys over prompt tokens and media identities, scopes, budgets, and the payloads each node can resume from. |
| `IPrefixCacheModel` | `TensorSharp.Runtime/Scheduling/PrefixCache/IPrefixCacheModel.cs` | Per-family contract: the model declares its reuse capabilities and implements only the state operations (materialize, capture, release). |
| `PrefixCheckpointFileStore` | `TensorSharp.Runtime/Scheduling/PrefixCheckpointFileStore.cs` | File-backed `IPrefixCheckpointStore` that keeps shared-prefix checkpoints across launches (server and TensorAgent). |
| `PagedKvBatchOps` | `TensorSharp.Runtime/Paged/PagedKvBatchOps.cs` | Batched K/V scatter and last-token gather helpers. |
| `ManagedPagedAttention` | `TensorSharp.Runtime/Paged/ManagedPagedAttention.cs` | Pure C# correctness fallback for paged attention. |
| `SequenceState` | `TensorSharp.Runtime/Scheduling/SequenceState.cs` | Mutable per-request status, tokens, blocks, logits, and sampling state. |
| `ContinuousBatchScheduler` | `TensorSharp.Runtime/Scheduling/ContinuousBatchScheduler.cs` | Iteration-level scheduler with prefix caching and preemption. |
| `ISoloPrefillBudgetModel` | `TensorSharp.Runtime/Scheduling/ISoloPrefillBudgetModel.cs` | Optional model contract: sizes a lone request's prefill steps (Muse Spark with pipelined prefill), or names a first part of a long one to run ahead (`PromptHeadTokens`: Qwen4 on `ggml_metal`), unless `TS_SCHED_SOLO_PREFILL_CHUNK` is set. |
| `BatchExecutor` | `TensorSharp.Runtime/Scheduling/BatchExecutor.cs` | Executes the planned step, samples, and captures KV blocks. |
| `ExecutionPlanner` | `TensorSharp.Runtime/Scheduling/ExecutionPlanner.cs` | Pure-function path selection: capabilities + options + step features → `ExecutionPlan`. |
| `ExecutionCapabilities` | `TensorSharp.Runtime/Scheduling/ExecutionCapabilities.cs` | Declared capability snapshot of the loaded model × backend combination. |
| `ExecutionOptions` | `TensorSharp.Runtime/Scheduling/ExecutionOptions.cs` | Structured snapshot of the executor-level `TS_*` overrides (single place that reads them). |
| `InferenceEngine` | `TensorSharp.Runtime/Scheduling/InferenceEngine.cs` | Worker loop and public submit/abort surface. |
| `InferenceEngineHost` | `TensorSharp.Chat/InferenceEngineHost.cs` | Per-model engine host owned by `ModelService`; used by the server and TensorAgent. |

## Request Flow

1. A protocol adapter builds a normalized chat request.
2. `ChatGenerationPipeline` renders the prompt, resolves sampling options, and prepares any image/audio/video embeddings.
3. The pipeline creates a `SequenceState` and calls `InferenceEngine.SubmitRequest`.
4. The engine worker asks `ContinuousBatchScheduler` for the next step.
5. The scheduler admits waiting sequences while token and sequence budgets allow. Before allocating new blocks, it asks the Radix prefix cache for the prompt's longest reusable prefix (pages, a retained conversation state or a shared-prefix checkpoint) and adopts it.
   A waiting request is admitted only when the free pool can hold its whole prompt on top of the prompt blocks the running requests still have to allocate; otherwise it stays queued until one finishes (a lone request is always admitted).
   How a step's tokens are shared among prompts and answers is described [below](#which-prompt-a-step-computes).
6. If the pool is under pressure (decode growth is not reserved), the scheduler can preempt a running sequence that ranks below the one needing blocks (lower priority, or submitted later), commit its full blocks, free the remainder, and requeue it. A sequence never preempts an older one: it waits a step instead, so a full pool drains oldest-first rather than livelocking long prefills against each other. A reply being spoken is the exception: what its driver chose (the audio codes) is not kept as tokens, so it cannot be computed again. It is never preempted and may preempt any other sequence; where only such replies are left and none can go on, the newest ends with an error and the others continue.
7. `BatchExecutor` executes the scheduled step. It asks `ExecutionPlanner` for the step's `ExecutionPlan` and runs the first candidate path that accepts the step (see [Execution Planning](#execution-planning-capability-model)).
8. The engine emits sampled tokens to the request handle, checks EOS / max-tokens / abort state and the repetition guard, and releases blocks for completed sequences.

The repetition guard (`RepetitionGuard`) ends a generation that has locked into an exact loop, with finish
reason `repetition`. It is asked after every emitted token, on the output tokens only, and it has two rules:

- **A short unit:** up to 64 tokens, repeated at least 8 times over at least 128 tokens. Examples are
  `","+` 43 times, or 128 copies of one token.
- **A long block:** 65 to 4,096 tokens, with the last `max(4096, 4 × period)` tokens an exact copy of the
  block over and over. That is 18 copies of a 222-token block, and at least four of any block. This
  rule runs only once the output is 4,096 tokens long, and then every 64 tokens. Each check reads a fixed
  window at the end of the output, so its cost does not grow with the reply.

Both rules need copies that are identical token for token. Output that repeats its structure but changes
something in each copy is never stopped: CSV rows, a table, getters, a list, or sections under the same
headings. One looping round of a tool-call body (an `apply_patch` file, say) is stopped the same way, and
the skills loop tells the model what repeated and lets it try once more. `TS_SCHED_STOP_REPETITION=0`
turns the guard off for the host. A request that sets `ignore_eos` runs to its token limit with the guard
off (`SamplingConfig.StopRepetition = false`).

Prefix adoption is capped so at least one prompt token still runs through the
model. That keeps logits fresh for sampling even when the entire visible prefix
is already present in the prefix cache.

### Which prompt a step computes

**Prompts take a step's tokens in order.** The one with the fewest tokens left to compute goes first, the earlier arrival
among equals, and what it does not need goes to the next one. (What the prefix cache serves is not left to compute, so a
long conversation's next turn is a short prompt; `priority` goes before all of this.) Prompts that arrive together are so
answered one after another, instead of all at the end as with an even share for each. A step that can end prompts while
no answer is running carries those alone.

**A step ends early where that serves more than it costs.** All prompts of a step have their first tokens when the whole step is
over. One that carries prompts alone therefore stops behind one of those it ends, if the prompts up to there gain more by the
rows left out than the others lose by a further step: its fixed part for every request, and for the prompts left over also the
answers' turn in between, which puts off both their first token and their end. They must gain more even if the step takes a
fifth longer than expected. Of 16 mixed requests at once (chats of 75 tokens to documents of 8K) the median first token came after
0.63 s instead of 1.30 and the median answer was over after 4.2 s instead of 5.0, the last one as before (12.0 s, 11.9;
Qwen4-35B-A3B on an M5 Pro). The engine knows the fixed part once it has timed steps of different sizes, and cuts none before.
Steps end before a prompt once, and again as long as that has put it off by at most a tenth of the time its own tokens take, so
short prompts that keep coming do not hold a long one off. No step ends early for a reply that opens with a header its client does not see (GPT-OSS, Inkling 2 and Muse, and Gemma 4
and LFM3 when they reason): its first token is not its first text, which would only come behind the next step of prompts.

A prompt that others pass over counts for what an even share of the steps would have left of it by now. No stream of short
prompts therefore keeps a long one from being answered about when it would have been with even shares.

**Where the device holds fewer requests than the configuration allows**, one it had no slot for goes back to the front of the
queue, and places are then given in order of arrival. As many requests run as did when the device was full, and the next
place is that request's, however many shorter prompts have come after it. Requests sent back in one step return in the
order they came. While a running answer waits for room to grow its cache, no waiting request is started: what an ended
request gives back is the answer's. A waiting request that already holds its cached prefix gives that back as well, and takes
it again when it starts. It does the same for a running prompt that finds no memory, and starts once that prompt has been read.

**Prompts and running answers take turns.** A step carries prompts alone for about a third of a second, then the answers run
alone for half that time. The engine derives the number of tokens from what its last prompt steps cost, a fixed part and one
per token. Where the fixed part is most of it (experts streamed from host memory: seconds, whatever the tokens), a step
takes as many tokens as cost that much again. A prompt of at most 256 tokens is computed beside the answers and waits for no
turn. While an even share would have no answer running yet, the prompts keep their whole steps, and the answers that began
early run for a twentieth of the time of each: a short answer ends there, and the other prompts hardly wait for it. Where they
began because a step ended early, they take turns with the prompts it left out.

An answer has a third of the time this way, however many prompts are in flight. Several long prompts that arrive beside one
end later than they would in steps that carry 256 tokens of each, and the answer goes on several times as fast.

**A voice that somebody listens to goes first.** The replies of a
[live conversation](models/sophon-realtime-v2.md#a-live-conversation), and so of a [voice call](voice_calls.md), have a
higher priority than all other requests, and next come the prompts that are read ahead for them. While the listener has less
than half a second of speech left to hear, the reply goes on alone and everything else waits. One step in 64 carries the
others all the same, so that they still go on where the device hardly keeps up with speech, as on a laptop. On an A40 another
request beside such a conversation (Sophon-Realtime v2, Q4_K_M) got 218 tokens a second of its prompt and 11.9 of its answer;
without this rule it had 310 and 16.9.

Setting `TS_SCHED_PREFILL_CHUNK` (`--prefill-chunk-size`) turns the turns off: every step beside answers runs all of them,
with that many prompt tokens for each prompt in flight. None then pauses for longer than such a step, except answers that
began early, which go along with whole prompt steps, and prompts take longer.

A step that several requests share carries at most 512 prompt tokens on MLX, and on `cuda` what the GPU's free memory has
room for. Where the model runs one request of a step alone (GLM-5.2 on the CPU), every step carries all answers and a part
of every prompt, so that the request whose state the model holds keeps it. When nothing is running there, the next turn of
the conversation that state belongs to goes before shorter prompts, which would take the state's place.

Some models read a prompt a few rows a round (Gemma 4's sliding windows: 512). Where rounds that several prompts share are
faster than one prompt after another, the prompts of one priority take a round's rows each in turn: on a discrete GPU (3 to
12 %), and on a Mac's GPU for a model with routed experts (Gemma 4 26B-A4B: 5 to 9 %).

## Batched Forward Contract

`IBatchedPagedModel.ForwardBatch(BatchedForwardContext ctx)` receives a compact
batch description:

| Field | Meaning |
|---|---|
| `Sequences` | Scheduled sequence states in output order. |
| `InputTokens` | Concatenated prefill or decode tokens across all scheduled sequences. |
| `Positions` | Absolute position per token. |
| `QueryStartLoc` | Prefix-sum offsets into `InputTokens`, length `numSeqs + 1`. |
| `SlotMapping` | Flat paged write slot per token: `blockId * blockSize + offset`. |
| `BlockTables` | Per-sequence physical block table used by paged attention. |

The model batches embedding, projections, norms, FFN/MoE, and final logits over
the concatenated token axis. It scatters fresh K/V into paged buffers using
`SlotMapping`, then reads the per-sequence block tables during attention. It
returns one logits array per sequence, in the same order as `ctx.Sequences`.

## Execution Planning (Capability Model)

The number of path combinations (batched / fallback, fused / op-by-op,
multimodal / text, speculative / standard, per-model opt-outs, `TS_*`
overrides) grew past what ad-hoc `if` chains could keep reviewable, so path
selection is a single pure function:

```text
ExecutionCapabilities (model × backend, declared)
        +
ExecutionOptions      (operator TS_* overrides, read in one place)
        +
SchedulerConfig       (engine config, e.g. --spec)
        +
ExecutionStepFeatures (this step's requests: N, multimodal pending,
        |              KV residency, fused-cache residency, swap needs)
        v
ExecutionPlanner.PlanStep(...)
        |
        v
ExecutionPlan
  - Selected path + ordered fallback chain
  - Rejections: every plausible path that was not taken, with the reason
```

Key points:

- **Declared capabilities, not exception probing.** Models declare what they
  can run via `IBatchedPagedModel` getters (`BatchedForwardAvailable`,
  `SupportsBatchedMultimodal`, `SupportsPerSequenceFusedForward`, …) and the speculative-decoding interfaces
  (`HasDraftHead`, `SpeculationProfitable`, `SupportsBatchedSpecTrunk`).
  `ExecutionCapabilities.FromModel` snapshots them per step. A model's static
  limitation (Gemma 4 with MoE layers or a block-quantized KV cache, tensor
  parallelism) surfaces through `BatchedForwardAvailable=false` so the planner
  routes around the batched path up front; `ForwardBatch` throwing
  `NotSupportedException` remains only as a per-batch decline, not the routing
  mechanism. `--no-continuous-batching` (`TS_SCHED_DISABLE_BATCHED=1`) switches
  every batched route off.
- **Plan candidates are ordered and safe.** Declinable candidates
  (`BatchedPaged`, which hands a sequence whose K/V lives only in its linear
  cache to the per-sequence route, and which the model may refuse for a batch)
  fall through to the next entry; every plan ends in a path that cannot
  decline. `ExecutionPlannerTests` sweeps the capability/feature space to
  assert this invariant.
- **Observability.** `InferenceEngine` logs a one-time capability report at
  startup (which paths are statically available and why the others are not).
  `BatchExecutor` logs the plan — selected path, fallback chain, rejection
  reasons — whenever the decision changes (e.g. a concurrency transition),
  so "why did this request not take the fast path?" is a logged fact.
- **Path kinds** (`ExecutionPathKind`): `SpeculativePerSequence`,
  `PerSequenceFused`, `MixedMultimodalSplit`, `BatchedPaged`, `PerSequence`.
  There is no separate N=1 path: a solo sequence takes `BatchedPaged` (or
  `PerSequenceFused` when it already lives in a per-request cache or must take
  ownership from another live sequence), with `PerSequence` behind it. With
  speculation requested it is the same: a request alone in its step while others
  run gets a cache of its own first and speculates on that one.

## Execution Paths

### Batched Path

The batched path packs every scheduled sequence into one forward: it avoids K/V
ownership swaps and amortizes linear projections across all scheduled tokens. It
is the only path that amortizes the weight read across a batch, but its K/V pool
is host-resident, so that amortization does not currently show up as throughput
(see [Measured Concurrency Behavior](#measured-concurrency-behavior)). On models
that declare a per-sequence fused forward the planner takes `PerSequenceFused` at
N >= 2 instead, so `BatchedPaged` serves models without one — or all of them under
`TS_PER_SEQ_FUSED=0`, which keeps their K/V in the shared host block pool instead of
per-request device holders. Most current batched ports use native paged attention
for GGML backends:

| Kernel | Scope | Notes |
|---|---|---|
| `TSGgml_PagedAttentionForward` | Standard causal / sliding-window attention | C++ K/V gather plus `ggml_flash_attn_ext`. Default for Mistral 3 and most paged attention layers on GGML backends. A head size the backend has no flash kernel for (ggml-cuda: anything outside 40/64/72/80/96/112/128/256 and the grouped-query 192/320/512/576) runs as explicit attention with a one-time warning instead of aborting in `fattn.cu`. |
| `ManagedPagedAttention.Forward` | Pure C# fallback | Online-softmax implementation used for correctness and unsupported backend fallback. |

Mistral 3 and Hunyuan Dense run the native kernel on GGML backends and the managed one elsewhere.
GPT OSS does not use these kernels: on the shared decoder runtime its sinks are an operand of each
step graph's attention (see [the GPT OSS card](models/gptoss.md#41-attention)).

### Output identity under concurrency

The same batches must give the same logits, bit for bit. Different batches may not.
Which requests share a step, and how many tokens each forwards, decides which
kernels run: ggml-cuda serves a quantized MXFP4 `mul_mat_id` with MMVQ for up to 7
tokens on Turing and Ampere (8 on Volta, Ada and Blackwell) and with MMQ above that,
and a sequence that arrives
alone runs its first steps in a batch of one. Those kernels agree only up to floating-point
near-ties, and greedy decoding turns a near-tie into a different continuation. A
concurrent round whose arrival order is not fixed can therefore produce different
tokens from run to run without any defect. Two runs that schedule the same batches
cannot.

To tell the two apart:

- `TS_CB_DEBUG=1` prints one `[cb] step#N <path>` line per engine step with every
  scheduled request (`id:P|D fwd=<tokens> computed=<tokens after the step>`) and a
  fingerprint of the logits it left: the top two tokens, their margin and a hash of
  the whole row. Diff two runs step by step. A different composition before the
  first differing hash is the near-tie class; the same composition with a different
  hash is a bug.
- `AgentTurnBench --conc-gate` holds the engine's compute gate until a whole
  concurrent round is queued, so every run admits the round in the same batches.
  Its rows record `ArrivalOrderFixed: true`, and `compare.py` requires identical
  tokens for them. Concurrent rows without it report token differences as
  informational unless `--require-concurrent-identity` is passed.

**Measured (2026-09-17, gpt-oss-20b MXFP4, 1x A40, `ggml_cuda`, `TS_PER_SEQ_FUSED=0`,
`AgentTurnBench --conc 1,4,8`).** Four concurrent greedy requests diverged at output
tokens 3-26 between runs, including between the warm-up pass and the measured pass of
one process; in those runs eight did not. The step trace showed the same batches in both runs and,
at the first decode step, logits several units apart (41.28 against 38.84 for the
same token) with every margin still wide. That was a defect, not a near-tie. The
standalone MoE kernel (`TSGgml_MoEFFNPrefillSwiGLUQuantF32`, which the batched paged
path of the since-removed legacy GPT OSS model used for its experts) uploaded its
per-expert biases as graph leafs in the reusable compute buffer. The allocator freed the gate bias after its `add_id` and
placed the SwiGLU activation on top of it. ggml-cuda fuses `{mul_mat_id, add_id,
mul_mat_id, add_id, swiglu_oai}` into one MMVQ kernel for 1-7 tokens. That kernel
reads the biases while it writes the activation, and its overlap check skips leafs
because llama.cpp's biases are weights. So the kernel overwrote the bias it was still
reading. On this Ampere card eight tokens take MMQ, which does not fuse, which is why
the 8-request round stayed stable; on Ada or Blackwell eight tokens still take MMVQ and
would have been hit too. The builder now pins every small uploaded parameter (ids, routing
weights, biases, post-norm weight) with the allocator's output flag. The CTest
`moe-fused-bias-alias-cuda` (`GgmlOpsMoeFusedBiasAliasTest`) compares the kernel
against an exact host evaluation for 1, 4 and 7 tokens. Before the fix the 4- and
7-token cases were off by up to 644 and 1118 against tolerances of 21 and 25 and were
not repeatable (the 1-token case passed); after it they match the CPU backend.
`moe-fused-bias-alias-metal` runs the same check on Metal, which does not fuse this
chain and passed before the fix too.

After the fix, with `--conc-gate`, three passes gave bit-identical logits at every
step of the 1-, 4- and 8-request rounds. Without the gate, one pass in three still
changed the 8-request round. Its first request had been scheduled alone on the legacy
model's N=1 fused path (since removed) before the other seven arrived. The first logits already differed at
that step (42.94 against 42.86), and the argmax flips came later, at margins of
0.011-0.11. That is the near-tie class, and `compare.py` reports it without failing.

### Prompts with media: steps end outside the rows a model reads together

One thing may never depend on the batch: which media rows a row was computed with. Most families attend media rows
causally, as text, and a prompt can be cut into forwards anywhere. A model whose media rows read rows AFTER them is
different: a forward that ends between such rows leaves the earlier ones computed without the later ones, and their K/V
rows stay in the cache. The scheduler used to end a prefill step wherever its cap fell (256 tokens beside a decode step),
so the same request answered differently on a busy server: Gemma 4 26B-A4B answered 118 of 120 image and video questions
alone and 113 while another client's text stream was decoding.

A model now declares the groups (`IModelArchitecture.MediaStepPolicy`), and everything that cuts a prompt follows them
through one planner (`MediaStepPlanner`):

| Policy | Group | Declared by |
|---|---|---|
| `Any` (default) | none: media rows are causal | every family but the two below |
| `WholeSpans` | one media span (an image's rows read their image's later rows) | DiffusionGemma, and the reference's "vision" masks of Gemma 4 |
| `JointWindows(rows)` | the media rows inside one window of a fixed grid over the prompt's positions | Gemma 4 12B, 26B-A4B and 31B (`rows` is the ring step, 512) |

- **Prefill steps.** A step that would end inside a group runs on through it when at most 64 of its tokens (and an eighth
  of the group) lie before the group; otherwise it ends where the group starts and the next step takes the group. This
  is the last word on a step's size, after its share of the step, a checkpoint boundary or the canonical chunk, for a
  lone request and for one among others. A step that starts at a group takes it whole, past
  `TS_SCHED_PREFILL_CHUNK` and `TS_SCHED_MIXED_PREFILL_TOKENS`.
- **When a group does not fit.** A group larger than what a step has left behind other prompt work waits for the next
  step, where it goes first (logged once per request). One larger than `TS_SCHED_MAX_BATCHED_TOKENS` runs all the same, as
  the only prompt work of its step, and the log says so once: the budget chooses a step's size, and a model declares only
  groups it runs in one forward. A group is never cut, and no request is refused for one.
- **Replays and reuse.** The executor's replay of a lost tail cuts the same way. A reused prefix never ends inside a
  group of the request: it is cut back to the group's start, because the cached rows of the group were computed without
  the request's rows after the cut. Nor does it hold rows that read media the request does not have: under
  `JointWindows` the prefix cache names a span window by window, each part together with the media after it there
  (`MediaStepPlanner.CacheSpans`), so a prompt that drops, replaces or adds a later picture in a window computes that
  window's earlier pictures again.
- **Inside the model.** A forward longer than a ring step runs in pieces: a piece ends before an image it would split
  (`WholeSpans`; an image of more rows than a piece carries is refused), or on the grid's lines (`JointWindows`), which
  are absolute positions, so the pieces do not move with where the forward started.

Text-only prompts, and prompts of a model with causal media rows, keep the plan they had. The cost is the decoding
requests' wait for a step that is now as long as the group: see
[Gemma 4, "How image rows attend"](models/gemma4.md#how-image-rows-attend) for the measurement.

### Per-Sequence Fallback

The fallback path still runs inside `InferenceEngine`; it is no longer the
server's outer concurrency primitive. It temporarily installs one sequence's
K/V state into the legacy model cache, calls `model.Forward(tokens)`, captures
full blocks, and moves to the next scheduled sequence. This keeps older or
feature-limited paths correct while they are being ported to true batched
compute.

### Speculative decoding (MTP / NextN)

When speculation is on — `--spec` on the CLI or the server (env `TS_SPEC=1`), or
`--draft-model`, which enables it by itself unless `--no-spec`
is given — `BatchExecutor` runs the shared `SpeculativeExecution` draft / verify /
rollback core for **solo (non-concurrent)** sequences on models that implement
`ISpeculativeTarget`, over the model's linear cache. The flow per step:

1. **Draft.** The speculator `--spec-type` selects (`auto`, the default, uses
   whatever drafter the checkpoint carries and declines when there is none;
   `ngram` needs no drafter) proposes up to `--spec-draft` tokens
   (`TS_SPEC_DRAFT`; default `8`). Unless the window is set
   explicitly, a model's preferred window replaces it: 3 on the Qwen 3.5-family
   recurrent trunks, GLM-5.3-Flash and Qwen 3.8 Flash Next, 7 on Gemma 4 on the
   ggml backends (shorter for IQ4_XS weights on Metal). N-gram has its own
   preference: on `ggml_metal` a dense (non-MoE) Qwen 3.5-family recurrent trunk
   whose matrices are mostly IQ4_XS, not under TP, widens it to 12 (a 13-row
   verify). `--spec-pmin`
   (`TS_SPEC_PMIN`) is a confidence gate whose default is
   per algorithm: `0.15` for a per-token head, `0.35` for a block drafter, `0` for
   n-gram.
2. **Verify.** The trunk verifies all drafted tokens in a single batched forward.
   The request's own sampler — temperature, top-k/p, and repetition/presence/frequency
   penalties — draws every row, and drafts are accepted while the drawn token
   matches. Every emitted token is drawn from a trunk row, so speculation changes
   how many forward passes a stream takes, not which tokens it may contain. A
   multi-row verify and a one-row decode are different kernels, though, so greedy
   output equals standard decode except at near-ties in the logits (see
   [What greedy parity delivers](speculative_decoding.md#what-greedy-parity-delivers)).
3. **Rollback.** On partial acceptance, KV (and any recurrent state) past the
   accepted prefix is rolled back before the next step.

Three algorithms share the `SpeculativeExecution` core; the design is in
[Speculative Decoding in TensorSharp](speculative_decoding.md):

| Algorithm | Drafter |
|---|---|
| `draft-head` | A per-token head. Embedded NextN / MTP in the trunk GGUF (`{arch}.nextn_predict_layers`: Qwen 3.6, Qwen 3.8 27B, GLM 5.2, GLM-5.3, and GLM-5.3-Flash on the shared decoder runtime); Gemma 4's separate EAGLE-style `gemma4-assistant` GGUF on `--draft-model`, whose draft layers attend the **target's** last local / global KV (no draft K/V of its own); Qwen 3.8 Flash Next's shared MTP head GGUF on `--draft-model`, which keeps its own K/V and so speculates only for a request that prefilled from position 0. The server and the CLI load an embedded block only for a run that drafts with it (`--spec` with `auto` or `draft-head`); any other run leaves its weights in the file and keeps none of its rows in the requests' slots. |
| `block` | A block drafter on `--draft-model`: DFlash / DFlash2 for Muse-Glimmer and the Qwen 3.5 family, DFlash2 for Mistral 5. DeepSeek V4.1's DSpark: a `deepseek41-dspark` drafter or the 1017 `dflash` export, on every backend. |
| `ngram` | No weights: suffix matching over the sequence's own tokens. |

On rejection a Qwen 3.5-family or Qwen 3.8 Flash Next trunk (the shared decoder
runtime) commits the GatedDeltaNet state after the accepted rows without a second
forward (the GGML graphs keep a state per verify row; the per-op path keeps the
window's inputs and replays the accepted prefix); Gemma 4
rewinds its attention-KV position and puts back the sliding-window rows the verify
overwrote (its drafter is stateless given `(token, h)`); GLM-5.3-Flash on the
shared decoder runtime steps the kept rows again from their saved KDA inputs,
while its previous engine (deleted in stage S11, 2026-12-17)
restored a snapshot of its KDA state and re-forwarded the accepted prefix.

Speculation engages only where the model declares it profitable
(`SpeculationProfitable`), and each model decides: Qwen 3.5/3.6/3.8 and GLM 5.2 /
GLM-5.3 on every backend; Gemma 4 on the ggml backends (`ggml_cpu` included) and
the pure-C# `cuda` backend; Qwen 3.8 Flash Next on every backend it loads on;
GLM-5.3-Flash on every backend; Muse Spark on the GGML
backends (n-gram only), except under its native `--tp`; Muse-Glimmer on every backend; DeepSeek V4.1 on every backend (n-gram drafts or a DSpark drafter); Nemotron-H on every backend (n-gram drafts or the Nemotron 3.5 MTP head); GPT OSS on every backend (n-gram drafts or the gpt-oss-20b DFlash drafter); Mistral 5 on every backend (its MTP head, a DFlash2 drafter or n-gram drafts). Mistral 3 and Hunyuan Dense implement no speculative trunk and
serve standard decode for every algorithm, n-gram included. Outside the shared
decoder runtime, concurrent batches never speculate — when more than one sequence
is running, every sequence uses the normal batched/fallback step; the runtime's
unified step verifies every speculating request's window in one forward. A `--draft-model` that cannot be attached (a
mismatched or incomplete drafter, or a model that refuses speculation) fails fast
at server startup (`SpeculationStartupValidation`). `--spec` leaves the Radix
prefix cache on; a Qwen 3.5-family NextN head restarts its private cache after a
reused prefix (see
[Arming after a reused KV prefix](speculative_decoding.md#arming-after-a-reused-kv-prefix)).

### Speculation cost tables and the first start

How much a speculative step drafts and verifies is chosen from a measured cost table (`SpeculationCostTable`,
[Windows and drafts from measured cost](speculative_decoding.md#windows-and-drafts-from-measured-cost)). The first
start of a model with its drafter on a device measures it (2.9 s for Gemma 4 E4B, 3.3 s for Gemma 4 26B-A4B and 8.2 s
for Qwen4-35B-A3B on an A40) and later starts read it from `TENSORSHARP_SPEC_COSTS_DIR` or
`~/.cache/tensorsharp/spec-costs/`. In a container with a fresh home every start measures, unless that directory is on a
mount: [What measuring them costs a start](speculative_decoding.md#what-measuring-them-costs-a-start).

## Model Status

`--no-continuous-batching` (`TS_SCHED_DISABLE_BATCHED=1`) forces every model onto
the per-sequence path.

| Model family | Batched / paged status | Sub-toggles |
|---|---|---|
| Mistral 3 | Default `ForwardBatch` path. Uses paged K/V, YaRN-aware positions, native paged attention, and vision embedding injection after prompt preparation. Validated on Ministral-3-14B; long-context native paged attention is about 21% faster than the per-sequence GGML path. | none |
| Gemma 4 | The shared decoder runtime's batched steps (`Gemma4RuntimeModel`): every checkpoint (E2B/E4B with per-layer embeddings and KV-shared layers, 12B/31B, the 26B-A4B MoE), media prompts, block-quantized caches and speculation (the `gemma4-assistant` head via `--draft-model`, n-gram, DFlash). | `--no-continuous-batching` and the runtime's own switches. |
| Qwen 3.5 / 3.6 / 3.8 family | The shared decoder runtime (`Qwen35RuntimeModel`). Every request has its own slot: attention K/V plus the GatedDeltaNet recurrent states. The running requests' decode and verify steps run as one graph (the paged batched forward on GGML, per-slot programs elsewhere). Finished conversations and shared-prefix checkpoints are retained by the radix prefix cache, exact prefix only, because the recurrence cannot rewind. Speculation uses the embedded NextN/MTP block, DFlash / DFlash2 drafters or n-gram. Every backend, dense NVFP4 checkpoints on `--backend cuda` included, runs this runtime. | `TS_RETAINED_FUSED_CACHE_MAX=0` turns retention off; `--spec` enables speculation. |
| GPT OSS | The shared decoder runtime (`GptOssRuntimeModel`). Every request has its own slot of device-resident K/V; each even layer's 128-token sliding window lives in a 768-cell ring. The running requests' prompt chunks and decode rows run as one graph on every backend, also under `--tp` and `--layer-split`. Finished conversations and checkpoints are retained through the runtime's holder adapter (captures, clones, donated holders, export/import); K/V block snapshots are not offered, because a ring is not position-addressed. Speculation uses n-gram drafts or the gpt-oss-20b DFlash drafter (`--draft-model`). On one A40 the server's aggregate decode for 8 concurrent requests on `ggml_cuda` is 230.4 tok/s, against 151.0 tok/s on the removed legacy model ([card](models/gptoss.md#11-validation-of-the-migration)). | `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED` as for every runtime family. |
| Nemotron-H | The shared decoder runtime (`NemotronRuntimeModel`). Every request has its own slot: its Mamba-2 conv window and SSM state, plus paged K/V for the attention layers. The running requests' steps run as one graph on every backend, also under `--tp` and `--layer-split`. Finished conversations and checkpoints are retained through the runtime's holder adapter; a cached prefix carries the Mamba-2 states at its checkpoints, so a continuation restores K/V rows and recurrent state together. Image and audio embeddings enter as queued media rows. Speculation uses n-gram drafts or the Nemotron 3.5 MTP head. On one A40 the server finished 8 concurrent Nemotron 3.5 Lightning prompts in 2.4 s, against 33.3 s on the removed legacy model ([card](models/nemotron.md#11-validation-of-the-migration)). | `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED` as for every runtime family. |
| GLM-5.3-Flash (`glm5next`) | The shared decoder runtime (`Glm5NextRuntimeModel`) since 2026-12-15. Every request has its own slot: its KDA conv and delta-net states plus its K = V latent and indexer rows. The running requests' prompt chunks and decode rows of any batch width run as one step, also under `--tp`, `--layer-split` and their hybrid. The radix prefix cache treats the family as recurrent and keeps prompt-end checkpoints. Speculation uses n-gram drafts or the checkpoint's NextN head. On four A40s at `--layer-split 4`, aggregate decode at C = 8 measured 82.3 tok/s against the previous engine's 41.7 ([card](models/glm.md#serving-on-the-shared-runtime)). `ggml_vulkan` and multi-node `ggml_cuda` ran the previous engine until 2026-12-16 and 2026-12-17; stage S11 deleted that engine on 2026-12-17. | `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED` as for every runtime family. |
| Mistral 5 (`nemochonk`) | The shared decoder runtime (`NemoChonkRuntimeModel`). Every request has its own slot: the conv windows and delta-product states of its 32 recurrent layers, and the K/V and indexer rows of its eight sparse attention layers. The running requests' prompt chunks, decode rows and verify windows run as one step, also under `--tp`, `--layer-split` and both. The radix prefix cache treats the family as recurrent and keeps prompt-end checkpoints, also behind pictures. Speculation uses the MTP head, a DFlash2 drafter or n-gram drafts ([card](models/mistral5.md)). | `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED` as for every runtime family. |
| GLM 5.x (`glm-dsa`) | No `ForwardBatch`: MLA keeps one compressed row per token and the DSA indexer scores against that same contiguous history, so there is no paged-KV layout to batch over. Concurrency runs on native **sequence slots** instead (`TSGgml_GlmSlotAlloc` / `SetActiveSlot` / `SlotFree`) — binding a request switches the active slot without moving KV bytes, and each slot's graphs are cached and captured independently. A default-on batched fused decode (one graph, one token per sequence, weights read once for the batch) is implemented on top: 1.81x aggregate decode at 4 concurrent requests. Batching changes GEMM shapes, and a 2-bit MoE can amplify that into different expert picks. | `TS_BATCHED_FUSED_DECODE=0` disables the batched decode. |
| Hunyuan Dense | Default `ForwardBatch` path on F32 paged buffers. A block-quantized (`q8_0` / `q4_0`) KV cache keeps the KV-snapshot swap path, which serves those dtypes exactly. | — |
| Muse-Glimmer | On the shared decoder runtime: the unified step batches concurrent requests in per-request slots (the 39 sliding-window layers keep 2560-cell rings), also under `--tp` and `--layer-split`. A Radix holder family (end states, checkpoints, checkpoint files). DFlash with `--draft-model`, n-gram without a drafter. | `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED` as for every runtime family. |
| Muse Spark | On `ggml_cuda` / `ggml_vulkan` the native whole-model executor serves concurrency on its own **sequence slots** (per-slot F16 K/V on each layer's GPU, or split by KV group across the GPUs under `--tp N` on `ggml_cuda`; a ring for the 46 sliding-window layers): decode steps of every running request share one graph with per-sequence masks, text prompts that arrive together are prefilled in one graph, and image embeddings replace their placeholder rows in the graph. A finished slot is retained and donated to the request that continues the conversation (it may be rewound first), and the template preamble and shared system prompt are checkpointed into a slot cloned into new conversations. When its layer split pipelines prefill across CUDA GPUs, a lone prompt prefills in steps the model chooses (8,192 tokens; see `TS_SCHED_SOLO_PREFILL_CHUNK` below). The per-op path (`TS_MUSE_SPARK_NATIVE=0`, and `--tp` on `ggml_vulkan`) is a Radix page family; its packed paged `ForwardBatch` needs F32 KV and text-only requests. | `TS_MUSE_SPARK_NATIVE=0` selects the per-op path; `TS_MUSE_SPARK_PLAN_SLOTS` reserves slots in the placement plan; `TS_MUSE_SPARK_PIPELINE=0` turns pipelined prefill off (see [the Muse Spark card](models/muse-spark.md#options)). |
| DeepSeek V4.1 | The shared decoder runtime (`DeepSeek41RuntimeModel`). Every request has its own slot: the sliding-window ring, the compressed attention caches, the compressor state rings and the Engram token history. The running requests' steps run as one graph on every backend, also under `--tp`, `--layer-split` and their hybrid. Finished conversations and checkpoints are retained through the runtime's holder adapter; the position-addressed states rewind by position. Speculation uses n-gram drafts or a DSpark drafter (`--draft-model`). On four A40s the runtime reused the prefix of every second turn in 30 two-turn conversations, where the removed engine reused 14 ([card](models/deepseek41.md#serving-and-kv-reuse)). | `--no-continuous-batching` / `TS_SCHED_DISABLE_BATCHED` as for every runtime family. |
| Qwen 3.8 Flash Next (`qwen4exp`) | The shared decoder runtime (`Qwen4ExpRuntimeModel`), with the same slots, batched steps and retention as Qwen 3.5, plus the family's hyper-connection streams, PLE n-gram rows and QSA. `--layer-split N` places whole layers, and `--tp N` runs per-rank graphs on GGML and on `cuda`. The shared MTP head or a DFlash2 drafter (`--draft-model`) speculates. `--backend cuda` runs this runtime too, its graphs on the CUDA graph executor. | `TS_RETAINED_FUSED_CACHE_MAX=0` turns retention off; `TS_MOE_HOT_TIER_GB` sizes the accelerator tier of host-served experts. |
| DiffusionGemma | Separate text-diffusion path on the shared decoder runtime. `Forward(int[] tokens)` is intentionally unsupported; generation iteratively denoises fixed-length canvas blocks, each step one graph over the prompt's cache. Web UI requests share `DiffusionBatchScheduler`, which admits concurrent requests between blocks. | `DIFFUSION_STEPS`, `DIFFUSION_MAX_BATCH`. |

### Radix prefix cache

Cross-request prompt reuse is owned by one index, the Radix tree (`PrefixTree` in
`TensorSharp.Runtime/Scheduling/PrefixCache/`, driven by `PrefixCacheCoordinator` on
the engine thread). It serves the server, CLI generation and TensorAgent. A request's radix key is its prompt tokens, with
each media span keyed by its content identity, and each node records what state a
request can resume from there:

- **Pages**: host-slab KV snapshots or the model's own paged blocks, for the
  families without continuation holders (Mistral 3,
  Hunyuan Dense, Muse-Glimmer).
- **End states**: a model-owned continuation state. Gemma 4, the Qwen 3.5 / 3.6 / 3.8
  family (`qwen35`, `qwen35moe`, `qwen3next`), Qwen 3.8 Flash Next, Nemotron-H
  (whose states include the Mamba-2 conv and SSM states), Mistral 5, GPT OSS and DeepSeek V4.1 can copy theirs, so a finished conversation is retained for its next turn and the state at
  the end of the shared public prefix is checkpointed and cloned into each new chat.
  They do so only where they run per-request state: Gemma 4 on the GGML backends
  with its fused holders, and the Qwen 3.5 family, Flash Next and Nemotron-H on the shared
  decoder runtime's slots wherever their recurrent state can be copied (not a
  multi-node pipeline); none of them with `TS_PER_SEQ_FUSED=0`. GPT OSS and DeepSeek V4.1
  do so on the runtime's slots on every backend. Elsewhere only the
  primary cache is continued.
  GLM-5.2 / GLM-5.3 (`glm-dsa`, native executor) cannot copy a native slot: it can
  only hand one over whole to the turn that continues it (unless
  `TS_RETAINED_FUSED_CACHE_MAX=0`), and takes no shared-prefix checkpoint.

Conversations that share their tools but not their system text (an agent that writes the
date, the working directory or the task into it, behind a template that renders the tools
first) share no whole prefix. The chat layer therefore compares a request's public prefix
with those of the last few requests, and where it leaves one of them after 256 tokens or more
the request publishes a checkpoint there too, at a multiple of 32 tokens
(`ChatGenerationPipeline.ComputeRelatedPrefixTokens`). The third such conversation is the
first to start from it, and any that arrive together with the second wait for it. Like the
others it counts against the budget below; over it, the common ancestor of two public
prefixes goes first, unless it has served two requests or more and the end of a prefix nobody
came back to can go instead. It gets no checkpoint file: after a restart there is nothing to
compare a prefix with. Qwen4-35B-A3B on an M5 Pro, 31 agent tasks of about 1,250 prompt
tokens, 1,069 of them tools: the median first token of a task went from 0.62 to 0.32 s.

Requests that arrive together need no earlier one. Before it shares out a step, the scheduler
compares the public prefixes of the waiting requests with the prompts ahead of them
(`ContinuousBatchScheduler.HoldBackSharedPrefixes`). Where two agree for 256 tokens or more past
the last checkpoint that they would share anyway and past what the cache holds of them, the
first takes a checkpoint there. It computes what they share, that part or a whole public prefix,
with the step's whole prompt budget while the others wait, and they start from its checkpoint.
Four such agents at once on the same Mac, 1,056 of about 1,255 prompt tokens in common: their
prompts took 0.87 s instead of 1.31 s.

The budgets reuse the existing knobs: `TS_PREFIX_CHECKPOINTS_MAX` bounds the public
checkpoints and `TS_RETAINED_FUSED_CACHE_MAX` the retained per-conversation end
states (unset, the scheduler's running-request limit and at least 4, so every
request that runs in parallel keeps its conversation's state; memory, not this
count, bounds the bytes). Reuse needs identical rendered tokens
(tool schemas, chat template and thinking setting included), stops at each model's
resumable boundaries and at explicit cache breakpoints, and always leaves at least
one prompt token to compute. The conversation-scope rules below apply unchanged, and
so does media identity (spans keyed by content; a reuse length never cuts a span).
Whether reuse continues past a media span comes from each family's prefix-cache
capabilities: it does on Gemma 4, the Qwen 3.5 / 3.6 / 3.8 family, Qwen 3.8 Flash
Next, Mistral 5, GPT OSS and DeepSeek V4.1; on the other tree families (Mistral 3, Nemotron-H, Muse-Glimmer,
Hunyuan Dense, GLM 5.x) reuse stops at the
first image, video frame or audio clip. DiffusionGemma and the image/video models
do not use it.

On a Mac the bytes are bounded by what macOS can give. The GPU and everything else
share one memory there, and a retained state is wired like the weights, so a spare
figure measured after it was allocated never drops below what is cached: a
Qwen3.8-27B MLX server on a 48 GB Mac kept sixteen conversations sized for the whole
context, passed 34 GB and decoded 3x slower once it swapped. The model reports how
far what macOS can give without compressing (free and purgeable pages and the clean
file cache) has fallen below the larger of 7 GB and 15% of RAM, and the prefix cache
evicts that many bytes of retained state, oldest first and short of the public
prefixes, before it admits a request and after it keeps one
(`IPrefixCacheModel.QueryHostMemoryDeficitBytes`). The host spare that clones and
holder pools are sized against is bounded the same way. Elsewhere nothing changes.

The eviction leaves what is about to be read again, since the next prefill would only
use the same amount of memory once more. An arriving request is planned first, and what it
continues from stays. While the shortage is at most half of that reserve
(`IPrefixCacheModel.ToleratedMemoryDeficitBytes`), so do the states of the
conversations likely to go on within moments: as many as requests were in flight at once
over the last two to four minutes, and one more, such as an agent waiting for its
sub-agents. They go when no request has come for two minutes. After that, and when the machine is
shorter still, only the most recently used conversation keeps its state, as under
critical memory pressure.
Qwen4-35B-A3B on a 48 GB Mac runs 0.3–4 GB under the reserve. Without the last rule, each
agent round reused only the 7–22K-token shared system prompt and processed up to 44K
conversation tokens again; without the others, four agents at once lost 8 of their 32
later turns' states when the machine was 4–480 MiB short, and lose none at 1.5 GB.

That figure cannot see a full GPU working set when the weights are mapped: their clean
file pages count as available. Qwen 3.8 Flash Next on `ggml_metal` therefore also
reports what the working set lacks for one more request's state beside its headroom,
after the idle graph arenas are released, and the deficit is the larger of the two.
Under Strata's concurrency rounds a request was refused a holder for 42 s while three
finished conversations stayed retained, then ran on the primary cache, which has no
admission check, and the GPU ran out of memory; now the retained holders go first.

`TS_SCHED_PREFIX_CACHE=0` disables reuse; `--no-prefix-cache` (CLI and server)
sets it and also skips the startup warm-up of the shared system/tool prefix and, on
the server, the checkpoint files. `--spec` leaves the prefix cache on. (The pre-Radix
block-hash sharing and its separate reuse paths were removed; `TS_PREFIX_CACHE_MODE`
is rejected.)

### Retained end states

A model may be unable to reconstruct its complete continuation state from
byte-level paged snapshots but still own a self-contained per-request fused holder.
When the model advertises `SupportsRetainedFusedCache`, a cleanly finished holder
becomes an end state of its conversation in the Radix tree, re-bound when a later
request of that conversation extends the recorded token prefix. Gemma 4 retains its
circular attention K/V; Qwen 3.5/3.6/3.8 and Qwen 3.8 Flash Next retain the
request's slot (attention K/V and the recurrent states); DeepSeek V4.1 retains
the request's slot (its caches, compressor states and Engram history). `TS_RETAINED_FUSED_CACHE_MAX=0`
turns retention off, including `glm-dsa`'s donated native slot (native executor, one
slot). A request of a scoped conversation that finished on the primary (N=1) cache
is kept the same way when a fused step takes the model over, so a conversation does
not lose its state because another chat arrived between two of its turns.

On `--backend cuda` with one GPU, the shared decoder runtime (every family on it: Qwen
3.5/3.6/3.8, Qwen 3.8 Flash Next, Mistral 3, Hunyuan Dense) accounts its device
memory itself, counting the large blocks the CUDA allocator caches as free (it gives
them back on demand). A finished request's slot is retained as it is (donated, no
copy): the conversation's next turn runs on it and replays the decode steps and
verify windows its earlier turn recorded. Only a short slot (up to 512 MiB of K/V) is
copied, into a pooled slot that already holds it, so the next request of another
conversation runs on the finished request's slot and its recordings. Before it
allocates a request's slot, copies one (a prompt-end checkpoint, a clone at admission)
or runs a lone prompt's step, it makes room in a fixed order, the cheapest loss first:
the pool's spare slots, then parked decode recordings, then the small verify-window
buffers retained slots keep (where they alone cover the shortfall; that conversation's
next turn records its windows again), then the finished conversations the prefix cache
keeps, oldest first, and for a prompt step the cached graphs last. A conversation released
this way prefills its next turn again, and one stderr line says how many went and
for what. A new request whose slot does not fit waits while other requests run;
alone, it is refused with the numbers before any of its prompt runs, instead of
failing part way with CUDA error 2. The prefix cache also evicts its oldest payloads
whenever free memory falls below the device's headroom (the larger of 1 GB and 1/32
of the device), and the CUDA allocator asks the model to release finished
conversations before its last resort (a full GC and a drain of every cached block).

There a request's slot is sized to the device's room, not held at its reservation
(prompt + max_new_tokens + verify window). It is made at the reservation's capacity
class with an eighth more (classes are whole 1,024s up to 4,096 cells, then 1.25, 1.5,
1.75 and 2 times a power of two) where that fits without releasing a finished
conversation, else at the largest whole 1,024 that fits; finished conversations are
released only for the cells the step needs (the prompt and its first token). A slot
that needs more grows one cache tensor at a time, so a growth needs the added cells
and one tensor beside the slot, not a second copy of it, and a conversation's next
turn usually fits the class its slot already has. A spare slot is no larger than the
largest short slot a request ran in (one whose copy is retained, up to 512 MiB of K/V),
so long conversations leave no multi-gigabyte spares, and a finished request's slot is
pooled only while the device keeps as much again free beside its headroom and a prompt
step. A request's tokens do not depend on the capacity its slot gets.

On `--backend ggml_cuda` and `ggml_vulkan` a slot's device copies are mirrors of host
tensors, and a slot is held at its request's reservation. A request's slot - new, cloned
from a cached prefix, or grown - takes back what no running request uses before it is
allocated, again the cheapest loss first and only as much as it lacks: the kept graph
arenas, the pooled slots' copies, graphs nothing running replays, then the finished
conversations the prefix cache keeps, the least recently used first. A conversation's rows
go to the host where the process has room for them within its memory limit (the memory
cgroup's, with the larger of 2 GiB and 1/16 of it left free), and its next turn uploads
them again; without that room the oldest conversations are released and prefill their next
turns again. The state the incoming request continues is never released for it. One stderr
line says how many conversations moved or went, and for what. A prompt's checkpoint makes
its room the same way, only where what the finished conversations hold covers it, and is
not made otherwise. Beside running requests a slot that still does not fit waits for one of
them to finish; alone, a request whose slot the device has no memory for is refused with
the bytes it needs and the bytes free before any of its prompt runs (HTTP 507 on the
server), and the next request runs normally.

A step whose graph finds no memory takes back the same things, and with them the verify
buffers that running requests keep from one window to the next, and runs again. A
speculative verify that still finds none is declined: its requests decode plainly from the
state before the window, and until they have ended verifies keep to half that window's rows,
all requests together. Every further refusal in a row doubles the requests that have to end
before as many together try the whole window again.
Where a step runs no row of any of its requests for want of memory, in whatever forwards it
runs them (prompts apart from replies, for one), the requests that had no part in it have the next
step: the running replies after a step of prompts, the prompts after a step of replies. If nothing
of that runs either, or there are no others, the youngest of all gives its slot back, waits for
another to finish and computes its prompt and output again: nothing is streamed twice, and the
conversation it continues stays kept. So no step repeats without progress; only a request alone
on the device ends with the error. (A reply being spoken is passed over, as under pool pressure.)

A request's pictures and recordings ask for room the same way, whatever the family's
encoder: where the device has less free than a slot's headroom before they are encoded, and
again when the encoder finds no memory for its graph. The cached states of the conversation
the request continues are never released for it. An encoder's weights go to the device with
the first media it encodes; their room is asked for before any of them goes, and beside
running requests they leave a slot's headroom free. Where running requests hold the memory the
media wait for one of them to finish, and a slot admitted meanwhile leaves that room free;
media whose encoder finds no memory with no other request running are refused with the same
HTTP 507. The prompt step that runs the encoded rows does the same when it finds no memory for
its graph; on several devices it is refused at once. (Direct CUDA gives back its idle slots as its allocator does. MLX, the managed
`cpu` backend, a model served across several nodes, and MiniMax-M3 and Muse Spark, which
run outside the shared decoder runtime, give nothing back and refuse at once.)

### Prompt reuse across requests: conversation scopes and media identity

Every cross-request reuse - the live primary cache, retained end states, the
shared-prefix checkpoint and pages - honours two rules.

**Conversation scope.** Each `SequenceState` carries a `CacheScope` (an opaque
hash) and its public boundary `SharedPrefixTokens` (the leading system/developer
messages plus tool declarations). Who starts from what a scope computed past that boundary is a
setting: on the server, by default, every request that sends the same text (see
[Conversations that share](#conversations-that-share)). The rest of this section describes
`--prefix-cache-isolation lineage`, which keeps conversations apart. There, state produced by another
scope is reused only up to the public prefix: through the shared-prefix checkpoint, which is cloned, or by
rewinding the live cache to exactly that prefix (the only public reuse a model without
checkpoints has, e.g. GLM-5.2 / GLM-5.3 (`glm-dsa`) on the native executor; the new request's prefill would overwrite that cache
anyway, and a checkpoint is preferred where one exists). Another conversation's retained
holder is never adopted, rewound into or moved away from its owner, its live cache is
never continued past the public prefix, and pages past the public prefix belong to
their scope (the Radix tree keeps the scope on its nodes). A scoped request never clones a
checkpoint longer than its own public prefix. The scope comes from the chat layer:

| Request | Scope |
|---|---|
| Web UI / TensorAgent with a `sessionId` | the session and its new-chat epoch (`newChat:true` starts a new one); a host that binds sessions to its saved conversations (`WebUiChatService.BindSessionConversation`, which TensorAgent calls for every session it opens) uses the conversation instead, so reopening a chat continues its own cached state |
| OpenAI Chat / Responses, Ollama chat, Web UI without a `sessionId` | the conversation the request's history proves it continues: its last assistant message is a turn this server generated and sent (see below), and sent to that conversation only; otherwise (including when two conversations were sent the same turn after the same history, such as a greedy reply to a common opening) a fresh scope |
| Skills / code tool-loop rounds | the scope of the client turn that started the loop |
| CLI | one scope per conversation; `/new` and `/reset` start a new one, and each JSONL conversation has its own |
| Engine callers that set no scope (benchmarks) | a fresh scope per request, so only the declared public prefix is shared |

The chat layer's raw-token splice follows the same identity. Each generated turn is
recorded under the content-hash chain of the client-visible history that preceded
it (roles, content, tool calls, media and attached files by content), with the raw output tokens AND
what the client was sent for them (the parsed content and tool calls, or the raw
text). A later assistant message is rendered from the recorded tokens only when it
equals that emitted form, ignoring whitespace; an assistant message a client wrote or
edited renders from its own text. Before this, the stateless APIs shared one tracked
history and spliced another client's generated turn over a client's own message.
Concurrent conversations no longer overwrite each other's records.

For a stateless request this is proof by content, and it has a residual. A request
that reproduces ANY earlier generated turn of a conversation - not only its latest -
continues that conversation's scope, including state its later turns left behind, and
a deterministic (greedy) reply can be reproduced outside this server. Such a request
reuses only tokens it sent itself, but `cached_tokens` then reflects how far its
prompt matches that conversation's later turns: whole pages on a page family, the
last few tokens of a holder on Gemma 4, further on models whose states
rewind by position (DeepSeek V4.1). The stateless APIs have no per-request cache key yet: clients that
must not learn even that use a Web UI / TensorAgent `sessionId` with `lineage`, or a server started with
`--prefix-cache-isolation strict`, which gives each stateless request a scope of its own.

**Media identity.** Each image, video frame (pair) and audio clip is identified by the
SHA-256 of its bytes. Base64 attachments (OpenAI `image_url`, Responses
`input_image`, Ollama `images`, audio) are stored as `<sha256>.<ext>` and written
once, so a client resending the same picture every turn keeps one file. The vision
and audio embedding cache is keyed by that content id, bounded by
`TS_MM_EMBEDDING_CACHE_MB` and evicted least-recently-used, never while a prepared
prompt still references an entry. A request carries its media as positional spans
(`SequenceState.MediaSpans`); a cached prefix is reusable when every span inside it is
the same content at the same place, and a reuse length is clamped to the start of any
span it would cut. Text before the first image is therefore always reusable: the radix
key carries each span's content id at its position, so two prompts that differ only in
a picture share everything before it.

A model whose cache cannot be continued past media exactly declares
`SupportsReuseAcrossMediaSpan = false`, and reuse then stops at the first media
span. The Radix tree takes the rule from each family's prefix-cache capabilities,
which continue past a media span only on Gemma 4, the Qwen 3.5/3.6/3.8 family, Qwen 3.8 Flash Next, GPT OSS and DeepSeek V4.1
(see [Radix prefix cache](#radix-prefix-cache)). Gemma 4 uses absolute positions. Qwen 3.5/3.6's
M-RoPE prompt positions compress after an image, and every token past the position table
- decode, speculative verify, a text continuation - rotates at its KV index plus the
sequence's M-RoPE delta, which every holder, checkpoint and checkpoint file (format
version 2) stores; follow-up turns therefore continue the cache past the image and match
a re-prefill up to the backend's decode-versus-prefill kernel differences (see [the Qwen 3.5 card](models/qwen35.md#positions-after-an-image-the-m-rope-delta):
on Metal the Web UI turns after an image reuse 98% of the prompt and reach the first token
in 0.13 s instead of about 1.1 s). Until that fix Qwen 3.5/3.6 declared `false`, because
decode ran at the absolute index.

Prefilling an image *after* a reused prefix is a separate question. A model that cannot
do it exactly returns false from `IModelArchitecture.CanPrefillMediaAfterReusedPrefix`, and
such a turn then reuses nothing past its public prefix. The public prefix itself is still
cloned from the shared-prefix checkpoint: while checkpoints are in use every prefill is cut
at that boundary, so the media runs after it with or without reuse; a turn with no public
prefix prefills from zero. No shipped model returns false. Gemma 4 did past its sliding
window until its fused prefill applied the image's bidirectional mask at any start position
and its per-op path mapped the mask onto a wrapped window; an image turn now reuses the
conversation's text and prefills the image on the fused graph (E4B/Metal: a 457-token image
turn reusing 179 tokens reaches its first token in 0.57 s, against 1.25 s on the per-op
path and 0.64 s cold; an 889-token one past the window reuses 611 tokens, 0.62 s against
0.85 to 0.90 s without reuse). See the [Gemma 4 card](models/gemma4.md#10-continuous-batching-prefix-cache-and-checkpoints).

On Gemma 4 the live cache is continued for turns of `MaxReusablePrefixTokens` (the
sliding window) tokens or fewer too. Rewinds on a wrapped ring are still refused.

The admission log names what served each request - `radix pages`, `radix end state`,
`radix batched end state` or `radix primary cache` - with token counts, and when a
request reused nothing, the first specific reason a source declined.

#### Conversations that share

`--prefix-cache-isolation` (`TS_PREFIX_CACHE_ISOLATION`) says who starts from what a conversation
computed past the public prefix:

| Mode | Who |
|---|---|
| `shared` (default) | every request whose prompt begins with the same tokens |
| `lineage` | the conversation's own later requests |
| `strict` | a named chat session's own next turn; on the stateless API routes nobody |

An answer never holds another conversation's text: a state serves a request only as far as the
request sent the same tokens itself. But how soon an answer starts, and `cached_tokens`, tell whether
the text before a question was sent to this server earlier, and under `shared` everyone who may send
it requests can find that out about everyone else's. **Choose `lineage` for a server whose users must
not learn that of one another.** The server and TensorAgent share by default; an engine that another
program embeds (`ExecutionOptions.PrefixCacheIsolation`) keeps conversations apart until that program
chooses.

Each conversation still owns what it computes. What another one starts from is copied, never
handed over, and the states of a conversation that has ended leave the cache in the same order as
before. The copy holds only the tokens that both have in common, however long the other conversation
is. A request with a LoRA adapter neither reads nor leaves a state. One with explicit cache
breakpoints reads as far as its last one and leaves states at them only, which the others read like
any.

**A state has to be there where the texts part.** A model that rewinds (attention only; a sliding
window as far as its ring has rows to spare) goes back from the state at a prompt's end, and pages
serve at every block. A recurrent state resumes only where it was saved (Qwen 3.5 / 3.6 / 3.8,
Qwen4, Qwen 3.8 Flash Next, Nemotron-H, Mistral 5). So where conversations share and the last state cannot go
back that far, a prompt also leaves one where its question begins, if at least 2,048 tokens that
nothing else covers lie before it: after the last file attached to the message, or 256 tokens before
the prompt's end where none is marked (a text pasted into the message). That takes a step of its own
and one more copy of the state.

In every mode, a prompt that parts from an earlier one it may read 1,024 tokens or more behind what
it reuses leaves a state there. A message edited several times is computed from the edit on, the
third time and after; a long question about a shared document costs the document twice, not every
time. And requests that arrive together compute what they have in common once: the others wait for
the first one's state, as they do for a public prefix (`HoldBackSharedPrefixes`).

States that others have started from outlast a conversation's older ones. `TS_RETAINED_FUSED_CACHE_MAX`
counts them like all states, but for the most recently used of those that were made for others or read
by them: up to a quarter of that number (4 with the server's default of 16) stay beside the counted
ones. So the state behind a new document stays even where as many conversations as the setting allows
were served in the minutes before. Where it allows three or fewer, none is made for others: a
conversation leaves that many itself.

Qwen4-35B-A3B on an M5 Pro with a prompt of 8,237 tokens, a document and a question, first token of a
new conversation: the same prompt again 0.01 to 0.02 s, another question about the document 0.13 to
0.14 s, against 2.4 s where conversations keep to themselves. The first request takes as long as
there (2.5 s).

## Test Coverage

| Area | Tests |
|---|---|
| Scheduler / block pool | `ContinuousBatchSchedulerTests`, `PagedKvCacheTests`, `PagedKvCacheCodecTests` |
| Radix prefix cache | `InferenceWeb.Tests/PrefixCache/`: `PrefixTree*Tests`, `RadixKeyTests`, `ResumabilityRulesTests`, `PrefixCacheContractConformanceTests` and `PrefixCacheFamilyCoverageTests` (per-family contracts), `RadixPagedEngineTests` / `RadixHolderEngineTests` (engine integration), `TreeTraceHarnessTests` (`Category=PrefixCacheProperty`); `PrefixCacheStartupTests`; model-gated `Qwen35MtpPrefixCacheTests` (NextN speculation after a reused prefix) |
| Batched executor primitives | `BatchedExecutorTests`, including managed paged-attention correctness and multi-sequence logits routing; `InjectShortfallAccountingTests` (a page inject that stops early is a miss, never a partial state) |
| Cross-request isolation and media identity | `ModelServiceRawTokenHistoryTests` and `ToolTranscriptSpliceTests` (content-verified raw-token splice), `ContentAddressedMediaTests`; `Gemma4MediaAfterReusedPrefixExactnessTests` (model-gated: an image or audio turn after a reused prefix against a cold prefill) and `Gemma4SoftTokenMaskTests` |
| Reuse past media (Qwen 3.5 M-RoPE) | `Qwen35MRopeReferencePositionTests` (positions against an SGLang `get_rope_index` fixture), opt-in `Qwen35ImageFollowUpExactnessTests` (reuse vs cold after an image with real weights, solo and concurrent, checkpoint file round trip) |
| Per-model correctness | `Qwen35BatchedCorrectnessTests`, `Mistral3BatchedForwardTests`, `Gemma4BatchedForwardTests`, `NemotronBatchedCorrectnessTests`, `NemotronRuntimeTests`, `GptOssRuntimeTests` |
| Batched MoE kernel under backend fusion | Native CTest `moe-fused-bias-alias-cpu` / `moe-fused-bias-alias-cuda` / `moe-fused-bias-alias-metal` (`GgmlOpsMoeFusedBiasAliasTest`): the standalone MoE FFN kernel with per-expert biases against an exact host evaluation, 1, 4 and 7 tokens, repeated |
| Speculative decoding | `SpeculativeExecutionTests` (draft/verify/rollback core), `SpeculatorRegistryTests`, `NGramSpeculatorTests`, `SpeculationCostGovernorTests`, `NemotronRuntimeTests` and `GptOssRuntimeTests` (`SpeculativeDecodingMatchesPlainGreedy`), opt-in end-to-end `Qwen36SpeculativeTests` (`TS_TEST_QWEN36_SPEC=1`) and `Gemma4SpeculativeTests` (`TS_GMTP_E2E=1`) with real GGUFs |
| Per-model performance probes | `Gemma4BatchedPerfBench`, `Qwen35BatchedPerfBench`, `NemotronBatchedPerfBench` |
| DiffusionGemma path | `DiffusionGemmaTests` for denoising, prompt-KV caching, and batched generation probes |
| End-to-end engine behavior | `EngineParallelInferenceTests` with opt-in real GGUFs via `TS_TEST_MODEL_DIR` |
| Server option translation | `ServerOptionsBuilderTests` for `--continuous-batching`, `--no-continuous-batching` and `--no-prefix-cache` (and `--spec` keeping Radix on) |

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `TS_SCHED_DISABLE_BATCHED` | `0` | `1` forces the per-sequence KV-swap fallback even when a model implements `IBatchedPagedModel`. |
| `TS_SCHED_MAX_BATCHED_TOKENS` | `4096` | Per-step token budget. A group of media rows the model reads together (see [prompts with media](#prompts-with-media-steps-end-outside-the-rows-a-model-reads-together)) is one step even where it is larger. |
| `TS_SCHED_MAX_RUNNING_SEQS` | `16` | Maximum in-flight sequences. |
| `TS_SCHED_PREFILL_CHUNK` | unset | Prompt tokens per request in a step that also runs answers. Unset, prompts and answers take turns, and prompts of at most 256 tokens go beside the answers ([which prompt a step computes](#which-prompt-a-step-computes)). A step without answers uses the full token budget either way. A step never ends inside a group of media rows the model reads together: it takes the group whole, past this cap. Server flag: `--prefill-chunk-size N`. |
| `TS_SCHED_SOLO_PREFILL_CHUNK` | `8192` | Per-step prefill cap for a solo (uncontended) request — feeds the prompt through the fused whole-graph prefill path in big chunks. Bounded by `TS_SCHED_MAX_BATCHED_TOKENS`. A model with its own lone-prompt steps (`ISoloPrefillBudgetModel`) — Muse Spark with pipelined prefill, and the shared decoder runtime over local `--layer-split` stages on `ggml_cuda`, `ggml_vulkan` and `cuda` (until a prompt is followed by a drafter): 8192 tokens, a remainder of at most 2048 joined to the step before it — sizes them unless this variable is set, and its steps may exceed `TS_SCHED_MAX_BATCHED_TOKENS`; a set value applies as described here and turns the model's steps off. `TS_SCHED_MAX_BATCHED_TOKENS` alone does not. Qwen4 on an M5-class Mac keeps these steps, and computes a small part of one first (mostly an eighth) while the n-gram rows of the others are read from the file; a set value leaves that part out. The engine log names which rule is in force. |
| `TS_SCHED_NUM_BLOCKS` | `256` | Physical blocks in the engine pool. |
| `TS_SCHED_BLOCK_SIZE` | `16` for a page-only family (Hunyuan Dense, Mistral 3), `256` otherwise | Tokens per block. A family whose only cross-request reuse is whole pages reuses at this granularity: at 256, a turn shorter than a block reused nothing. |
| `TS_SCHED_PREFIX_CACHE` | `1` | Set `0` to disable all admission-time prompt reuse: Radix pages, end states and checkpoints. `--no-prefix-cache` (CLI and server) sets it. |
| `TS_SCHED_STOP_REPETITION` | `1` | Set `0` to let a looping generation run to its token limit rather than ending it with finish reason `repetition`; reasoning that repeats a templated line is then not closed either. |
| `TS_SCHED_DECODE_QUANTUM` | `256` | Number of decode tokens before a sequence switch is allowed in fallback-heavy execution. |
| `TS_PER_SEQ_FUSED` | `1` | Concurrent (N≥2) sequences on fused-capable models run per-request fused Forward, each on its own device K/V holder; `0` serves them on the op-by-op batched paged path instead, whose K/V lives in the shared host block pool (less device memory, a lower decode rate, and no retained holders). |
| `TS_BATCHED_FUSED_DECODE` | `1` | `0` disables true token-batched fused decode inside the per-sequence fused path (one graph decodes all N sequences). |
| `TS_RETAINED_FUSED_CACHE_MAX` | the running-request limit, at least `4` | How many finished conversations' end states stay retained for their next turn, on models that advertise retained holders: Gemma 4 K/V, Qwen 3.5/3.6/3.8 attention K/V plus GDN recurrent state, Qwen 3.8 Flash Next's per-sequence holder, DeepSeek V4.1's runtime slot, and GLM-5.2 / GLM-5.3's (`glm-dsa`) donated native slot. Each pins the model's complete per-request continuation state. Unset, it follows `TS_SCHED_MAX_RUNNING_SEQS`, so every request that runs in parallel keeps its own; `0` turns retention off. Up to a quarter as many states that other conversations start from (behind a document) stay beside them. |
| `TS_PREFIX_CHECKPOINTS_MAX` | `4` | How many checkpoints of the model's complete state at the end of the shared prompt prefix (the boundaries the chat layer marks on the request) the Radix tree keeps; each new chat starts from a clone of one. Applies on models that can copy their state (Gemma 4 on the GGML backends; Qwen 3.5/3.6/3.8 and Qwen 3.8 Flash Next on the shared decoder runtime wherever their slots' recurrent state can be copied, not a multi-node pipeline). A prompt publishes one per declared boundary (the end of the system instructions and the end of the shared prefix), and one where that prefix leaves another recent request's, so 4 covers a host that warms both thinking modes; `0` turns checkpoints off. |
| `TS_MM_EMBEDDING_CACHE_MB` | 1/64 of host memory, 512-4096 MB | Byte budget of the vision/audio embedding cache, which is keyed by media content (SHA-256); least-recently-used entries no prepared prompt references are evicted past it. |
| `TS_KV_INITIAL_TOKENS` | `0` | Tokens of K/V a cache is given when created, before any request declares a budget; `0` keeps the engine policy (the whole window when `MAX_CONTEXT` is explicit). On `--backend cuda`, `ggml_cuda` and `ggml_vulkan` the shared decoder runtime serves every request in a slot of its own, so with `0` its primary cache starts at a fresh slot (1,024 cells on `cuda`, 512 on the others) whatever `MAX_CONTEXT` says, and `MAX_CONTEXT` only bounds the window. The cache still grows on demand. |
| `TS_KV_GENERATION_RESERVE_MAX` | `0` | Cap on the generation share of a request's up-front K/V reservation (prompt + max_new_tokens); `0` = uncapped. Past the cap the cache grows on demand. A request without an output limit (none from it or `--max-tokens`) reserves its prompt and 4,096 tokens of generation (or this cap, if smaller) whatever this says, and grows the share as it generates (doubling, by at most 32,768 at a time); where the device has no room for that share it grows only as far as its steps need; with no room for that either it waits with its slot kept, and when every running request waits the youngest is preempted and, re-admitted, recomputes its prompt and output. Only a request whose prompt and output need more than the device holds alone fails, with the numbers. |
| `TS_KV_HOLDER_POOL_MAX` | `64` | How many released per-request holders a model may park for reuse; each costs its whole K/V allocation while parked. |
| `TS_SPEC` | `0` | `1` enables speculative decoding for solo sequences (`--spec`). |
| `TS_SPEC_TYPE` | `auto` | Speculation algorithm: `auto`, `draft-head`, `block` or `ngram` (`--spec-type`). |
| `TS_SPEC_DRAFT` | `8` | Max tokens drafted per speculative step, 1-64 (`--spec-draft`); a model's preferred window replaces the default (usually narrower; 12 for n-gram on a dense, mostly IQ4_XS Qwen 3.5-family trunk on `ggml_metal`). |
| `TS_SPEC_PMIN` | per algorithm | Draft-confidence gate (`--spec-pmin`): `0.15` for a per-token head, `0.35` for a block drafter, `0` for n-gram; `0` never gates. |
| `TS_SPEC_DRAFT_MODEL` | none | Path to a drafter that ships as its own GGUF (`--draft-model`): Gemma 4's `gemma4-assistant`, Qwen 3.8 Flash Next's shared MTP head, a DSpark or DFlash drafter. The architecture is read from the file. |
| `DIFFUSION_STEPS` | `48` | Web UI DiffusionGemma denoising steps per block. This is separate from autoregressive scheduler step budgets. |
| `DIFFUSION_MAX_BATCH` | `2` | Maximum active DiffusionGemma Web UI requests in the diffusion scheduler. |

A host can make a shared-prefix checkpoint outlive the process by attaching an
`IPrefixCheckpointStore` to the engine (`InferenceEngine.PrefixCheckpointStore`, or
`InferenceEngineHost.PrefixCheckpointStore` in TensorSharp.Chat). The executor then
reads a saved checkpoint at admission for a prompt whose shared prefix no in-memory
checkpoint covers, and writes each new checkpoint once no request runs, a cache at a
time, so a request that arrives meanwhile waits a few milliseconds at most (one the
prefix cache evicts before that gets a file only if another request started from it).
The model family owns the byte format (`IBatchedPagedModel.TryExportRetainedCache` /
`TryImportRetainedCache`, implemented by Qwen 3.5/3.6 and Gemma 4) and validates it
on the way in. `PrefixCheckpointFileStore` (`TensorSharp.Runtime.Scheduling`) is the
file-backed store, keeping at most four files per model, and three more for one that
holds [voice calls](voice_calls.md) as Sophon-Realtime v2 does: what every call begins
with, up to the date, is read after the model is loaded and saved then. It is what makes the first
message after a launch as fast as the second. The server attaches it for its startup
model under `prefix-cache/<model-file-stem>-<hash>/` beside the binary (moved with
`TENSORSHARP_PREFIX_CACHE_DIR`, turned off with `--no-prefix-cache`) and warms the
Web UI's shared prompt before it accepts requests. `--no-webui` skips this prompt
prefill while retaining model kernel warmup and normal API prefix reuse.
TensorAgent attaches one per model in the
app's cache directory. The CLI keeps checkpoints in memory only.


Server CLI aliases:

```bash
--continuous-batching      # default, sets TS_SCHED_DISABLE_BATCHED=0
--no-continuous-batching   # sets TS_SCHED_DISABLE_BATCHED=1
--prefill-chunk-size N     # sets TS_SCHED_PREFILL_CHUNK
```

Request KV state is owned by `InferenceEngine`. The KV cache can be stored at reduced precision with
`--kv-cache-dtype <f32|f16|q8_0|q4_0>` (or the `KV_CACHE_DTYPE` env var) on
both the CLI and the server. The default is chosen automatically per model
(`f16` when the model's weights are below F32, `f32` otherwise); the block-quantized tiers
(`q8_0`, `q4_0`) run on the GGML backends' flash-attention path, and `q8_0` also
on `--backend cuda`, whose executor's flash kernels read it directly for every
family on the shared decoder runtime (Qwen 3.5/3.6/3.8, Mistral 3, Hunyuan Dense;
about half the bytes of `f16` a step; its slots, copies and growth halve too), while `q4_0`
keeps a model off whole-forward graphs there. `q4_0` (~1/7 of f32) targets very
long 128K–256K contexts where the KV cache dominates memory.

`f16` stays the default on `--backend cuda`. `q8_0` holds about twice the context in the same
device memory, but on an RTX PRO 4500 Blackwell (sm_120) its kernels are bound by their arithmetic,
not by memory traffic: with Qwen3.8-27B NVFP4 a verify step took the same time as with `f16` (6.6K-69K
tokens), and a fresh prefill took 1-5% longer, more for longer prompts (6.6K-130K tokens; issue #376's reproducer). Its
perplexity stayed within 0.16% of `f16` on Qwen3.5-0.8B and Ministral 3 3B (8K-96K tokens) and within 0.3% on
Qwen3.8-27B with Q6_K weights (8K-16K). Qwen3.8-27B NVFP4 runs its prompt rows on 4-bit activations, which amplify any
change of attention arithmetic: there `q8_0` moved a few long code windows' perplexity a lot, in both directions (as the
8-bit prompt attention does), and lost the document order in 1 of 18 retrieval prompts (8K-128K) that `f16` answered.
Choose `q8_0` on `--backend cuda` when a long context does not fit at `f16`.

## Remaining Work

- Build one native GGML graph for an entire attention batch instead of one
  small graph per sequence. This should reduce launch/compile overhead on many
  short sequences.
- Move the paged K/V pool onto the device: write a step's K/V with
  `ggml_set_rows` and gather each sequence's history with `ggml_get_rows` inside
  the attention graph, instead of the host gather. Until then the batched path
  keeps its host-resident cache and its measured ceiling. This is the
  prerequisite for the generic `BatchedPaged` route (models without a
  token-batched fused decode) to gain aggregate throughput under concurrency.
- Complete Gemma 4 batched coverage for MoE variants, multimodal pending
  embeddings, and block-quantized KV cache.
- Decide whether DiffusionGemma scheduler metrics should be surfaced through
  `/api/queue/status` or a dedicated diffusion endpoint once operational usage
  needs per-batch visibility.
- Move prepared multimodal embedding lists out of model-level mutable state and
  into `SequenceState`, so multimodal prompt preparation can run fully in
  parallel instead of being serialized before submission.
