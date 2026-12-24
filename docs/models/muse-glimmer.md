# Muse-Glimmer

[← back to model index](README.md) | [中文](muse-glimmer_zh-cn.md)

| Property | Value |
|---|---|
| GGUF architecture key | `muse-glimmer` (also `muse_glimmer`) |
| Source class | [`MuseGlimmerRuntimeModel`](../../TensorSharp.Models/Models/MuseGlimmer/MuseGlimmerRuntimeModel.cs) on the [shared decoder runtime](../design/unified-execution.md) (since 2026-11; [the migration](../design/muse-glimmer-unified.md)) |
| Speculative drafter | the runtime's shared block drafter ([`StandardDecoderModel.BlockDraft.cs`](../../TensorSharp.Models/SharedDecoder/StandardDecoderModel.BlockDraft.cs)) + [`DFlashConfig`](../../TensorSharp.Models/Speculative/DFlashConfig.cs); n-gram needs no drafter |
| Vision encoder | [`MuseGlimmerVisionTower`](../../TensorSharp.Models/Models/MuseGlimmer/MuseGlimmerVisionTower.cs) (graph programs on every executor, shared with Muse Spark) |
| Image processor | [`MuseGlimmerImageProcessor`](../../TensorSharp.Models/Models/MuseGlimmer/MuseGlimmerImageProcessor.cs) |
| Example models | Muse-Glimmer-30B, [Muse-Glimmer-1.5-30B](#muse-glimmer-15) |
| Modalities | Text, image; video too with 1.5 |
| Thinking mode | Yes (the chat template emits an `assistant to=self` reasoning channel) |
| Tool calling | Yes (ATEM XML markup in the chat template); eligible for skills, the code tools and server-side [sub-agent delegation](../multi_agent.md) |
| Batched forward, continuous batching | Yes (the runtime's unified step: per-request slots, the prefix cache, checkpoints and checkpoint files) |
| Whole-step graphs | GGML CUDA / Vulkan / Metal / CPU, MLX, direct CUDA (`--backend cuda`); the managed CPU per op |
| Tensor parallelism | Yes — `--tp 2` max (the 30B has 2 KV heads), per-rank graphs on GGML CUDA / Vulkan; `--layer-split N` and hybrid TP x layer split on the runtime's placements |

## Quick start

```bash
# text (pick the backend for your machine: ggml_cuda, ggml_metal, ggml_cpu, mlx)
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --input prompt.txt --backend ggml_metal --max-tokens 256

# image understanding (needs the mmproj)
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --mmproj models/mmproj-Muse-Glimmer-30B-Q8_0.gguf \
  --image photo.png --input question.txt --backend ggml_cuda --max-tokens 300

# DFlash speculative decoding (every token from a trunk row; plain greedy up to near-ties, see section 3)
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --draft-model models/dflash-kquant.gguf \
  --spec-draft 15 --input prompt.txt --backend ggml_cuda

# n-gram speculation without a drafter (strongest where the answer quotes its prompt)
dotnet run --project TensorSharp.Cli -c Release -- \
  --model models/Muse-Glimmer-30B-UD-IQ2_XXS.gguf \
  --spec --spec-type ngram --input prompt.txt --backend ggml_metal
```

`--draft-model` can also be supplied as `TS_SPEC_DRAFT_MODEL`. Without a
drafter, `--spec --spec-type ngram` drafts by suffix match over the context
(strong when the answer quotes its prompt). The drafter is declined under
`--tp` (the CLI warns and decodes plainly; the server exits 2).

### Structured output

The template's generation prompt ends at `<|start|>assistant`, where a reply
writes its own routing header (` to=self<|message|>` for reasoning,
` to=user<|message|>` or `<|message|>` for the answer). With thinking off and no
tools TensorSharp completes the prompt up to the answer itself, so the first
token is answer text, and the JSON grammar of `response_format` (which does not
combine with tools) enforces from it. After a prompt that ends at the bare
marker the model, held to the grammar, writes the object with no header at all:
`MuseGlimmerOutputParser` treats a reply that cannot start a header (JSON's `{`,
`[`, `"`, a digit) as answer content, and at the end of the stream it returns
unframed text instead of dropping it. Before, it waited for a `<|message|>` that
the grammar made impossible: the stream delivered `content: null` and
`json_schema` returned HTTP 422 after generating the correct object (campaign
2026-09-16, B6). The non-streaming path now also validates the parsed content,
not the raw stream.
`response_format` also combines with `"think": true`. The model reasons in a
` to=self<|message|>` message and then opens its answer with
`<|start|>assistant to=user<|message|>`, so the protocol declares
`to=user<|message|>` as `ThinkingGrammarActivationTrigger` and the grammar arms
there. Before, the combination was refused with HTTP 400 (every `--thinking`
json case on the first re-run). Measured with `validate_inference.py --thinking`
(json / json_schema / json_unicode, c1 and c4, three repeats, Q4_K_XL on one
RTX PRO 6000): 38/45, and every answer header written (41) was `to=user<|message|>`.
The seven failures all ended at `max_tokens` 256: the reasoning restates the
prompt before it answers, and Muse-Glimmer declares no thinking-budget end
token that could close it early.

## Muse-Glimmer 1.5

[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) has the 1.0 network's shape and its GGUF
architecture key, so it is the same runtime family on the same shared decoder runtime. TensorSharp recognizes the release by
its chat template and reports it as `muse-glimmer-1.5`. What differs, and what TensorSharp does with it:

| | Muse-Glimmer 1.5 | In TensorSharp |
|---|---|---|
| Weights | INT4 in groups of 256, trained with quantization, stored losslessly as Q4_K | packed for TensorSharp's own INT8 x INT4 products where the GPU has them (below), each backend's Q4_K elsewhere |
| Reasoning levels | `low`, `medium`, `high`, `xhigh` (reasoning strength 8 / 32 / 256 / 512; `xhigh` is the template's default) | `reasoning_effort` and the CLI's and Web UI's effort levels |
| Thinking off | no switch in the template: `low` is the least | reasoning strength 8, and without tools the prompt opens and closes an empty reasoning message before the answer. Opened at the answer alone, as 1.0's prompt is, greedy answers often repeated one sentence to the end (5 of 6 essays, in llama.cpp 4 to 5 of 6, and some chat turns); none of them does now. The price is that a prompt which only hands over a text can get that text back unchanged: 2 of 14 such prompts, the same two in llama.cpp. Opened at the answer alone none did, and none does with thinking on at `low`. With tools the prompt stays open: the model reasons briefly, then answers or calls |
| Channels | `to=self` (reasoning), `to=commentary` (updates while it works), `to=user` | commentary is delivered as content |
| Tools | one ATEM call a message, parallel calls as consecutive messages | as published |
| Media | images and video: a clip is timed pairs of frames, each pair one temporal patch of the tower | `image_url` and `video_url` parts; frames with timestamps are one clip, without them stills |
| Prompt text | control tokens in user text are escaped by the template (`<|` becomes `< |`) | done by the template, not a second time |
| Drafter | DFlash 2 (5 layers, 15 drafts), its convolution projections and selector tables in BF16 | drafts on the runtime's graph on every backend |
| Sampling | temperature 1, top-p 0.95, top-k 64 in the file | applied by the CLI and the server wherever neither the operator nor the request chose, with no repetition penalty |

```bash
# downloads the pinned files (weights, projector, drafter) and serves them
dotnet run --project TensorSharp.Server.Host -c Release -- --config config/muse-glimmer-1.5-30b.json --backend ggml_metal

# or by hand
dotnet run --project TensorSharp.Server.Host -c Release -- --backend ggml_cuda \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --max-context 32768
```

**INT8 activations.** The INT4 release was trained with INT8 activations. GGUF has no type for INT4 in groups of 256: the
converter writes each group as a Q4_K block whose eight sub-blocks share one scale and one offset. TensorSharp recognizes such
a file and, on `ggml_metal` (M5 and later) and `ggml_cuda`, multiplies packed copies of the weights (135 bytes a group instead of
144) with INT8 activations on the GPU's integer matrix units. Each 256 values of a token take their own INT8 scale; the
checkpoint's training used one a token, which costs 0.9% perplexity where TensorSharp's costs none. The mechanism belongs to the
shared graph builder, not to this family: [unified execution](../design/unified-execution.md) describes it.
`TS_GROUPED_INT4=0` keeps ggml's Q4_K products.

Speed, memory and answers against muse-inference (the publisher's engine) and llama.cpp, on an Apple M5 Pro and an NVIDIA RTX
A5000: [Muse-Glimmer 1.5 comparison](../perf/muse-glimmer-1.5-comparison.md).

[`config/agent-muse-glimmer-1.5-30b.json`](../../config/agent-muse-glimmer-1.5-30b.json) serves the same files on a Mac with
skills and code execution on. TensorAgent offers **Muse-Glimmer 1.5 30B** from the 32 GB memory tier, with the projector and
the drafter as optional downloads: [what was measured in the app](../../TensorAgent/README.md#the-desktops-larger-models).

## The shared decoder runtime (since 2026-11)

Muse-Glimmer runs on the [shared decoder runtime](../design/unified-execution.md) (`MuseGlimmerRuntimeModel`), like
Qwen 3.5 and LFM3; the legacy model and its native graphs were deleted once it had moved (2026-11-20). The migration and its
evidence are in [docs/design/muse-glimmer-unified.md](../design/muse-glimmer-unified.md). What it brings:

* **Every placement and executor:** one device on GGML CUDA / Vulkan / Metal / CPU, MLX and direct CUDA (`--backend cuda`,
  whole-step graphs where legacy ran per op), `--tp 2`, `--layer-split N` and hybrid placements.
* **Serving:** continuous batching (concurrent requests in one step instead of taking turns), the Radix prefix cache with
  exact-token reuse (also across an image span), prompt-end checkpoints and checkpoint files that survive a restart.
* **Speculation** through the shared layer: DFlash with its `dflash-kquant.gguf` drafter (with batching too; 7 drafts and no
  confidence gate on ggml_metal, the drafter's whole block on MLX), and n-gram without any drafter.
* **Memory:** the 39 sliding-window layers keep rings of 2560 cells (window 2048 plus a 512-row prompt step), where legacy
  kept 4352 rows; prompt steps carry at most 512 rows a sequence. On MLX the steps carry 1024 rows over 3072-cell rings:
  prefill 5.0-5.4% faster at 4K-16K, decode unchanged, peak wired still under legacy's. So do they on direct CUDA (one
  GPU): prefill 1.25x at 4K and 1.22x at 16K (UD-IQ2_XXS; 1.26x / 1.23x on UD-Q4_K_XL), decode unchanged, every scenario's
  peak VRAM within legacy's +5% (a server holding a 4K prompt the closest, +2.9-4.7%).

Measured on an M5 Pro (48 GB), UD-IQ2_XXS unless noted, the runtime against the legacy model in one binary (ABBA):

| Backend | prefill 512 / 4K / 16K (tok/s) | decode at 512 / 4K / 16K | real generation (CLI, 93-token prompt x 512) | peak memory |
|---|---|---|---|---|
| ggml_metal | 401 / 392 / 369 (legacy 399 / 385 / 355) | 21.5 / 21.2 / 19.9 (legacy 21.4 / 21.2 / 19.8) | TTFT 415 ms (423), 21.8 tok/s (21.8) | 13.8-15.0 GB wired (15.9-17.0) |
| ggml_metal, UD-Q4_K_XL | 401 / 387 / 367 (391 / 375 / 357) | 18.0 / 17.5 / 16.9 (17.9 / 17.5 / 16.8) | 383 ms (418), 18.0 tok/s (17.9) | 19.2-19.6 GB (20.1-21.3) |
| MLX | 439 / 416 / 414 (425 / 396 / 372) | 21.2 / 20.4 / 19.9 (20.5 / 19.5 / 17.8) | 375 ms (456), 21.4 tok/s (20.7) | 15.9-18.3 GB (16.0-19.9) |
| ggml_cpu | 8.7 / 8.6 / - (8.6 / 8.5 / -) | 6.8 / 6.5 / - (6.9 / 6.2-6.7 / -) | 10.8 s (11.0 s), 6.9 tok/s (6.8) | 13.4 GB resident (21.8) |

On ggml_cuda (RTX PRO 4500) the runtime prefilled 3.6-28% and decoded 2.8-7.0% faster than legacy on both UD quants, and
18-22% faster on ggml_vulkan; direct CUDA, which legacy ran per op, prefills 3.4-13x and decodes 2.1-3.7x faster. The
quality gates (llama.cpp parity, perplexity within 0.06% of legacy on every backend, teacher-forced probes across the
rings' wrap) are in the design document. Sections 2-6 below keep their history: their performance figures and engineering
notes describe the legacy model they were measured on, and the files, classes and switches they name were deleted with it.

## 1. Text architecture

52 dense layers, `n_embd` 6656, `n_ff` 19968, 32 query heads / 2 KV heads,
`head_dim` 128, vocab 202048.

* **Interleaved sliding-window attention.** `muse-glimmer.attention.sliding_window_pattern`
  is a scalar period P (4 for the 30B). Layer `l` is a sliding-window layer when
  `l % P < P - 1`, so every P-th layer (l = 3, 7, 11, ... 51) is full causal —
  39 SWA + 13 full for the 30B. This mirrors `llama_hparams::set_swa_pattern(P)`
  with `dense_first = false`. The window predicate is llama.cpp's STANDARD SWA
  rule: a key at `p0` is visible to a query at `p1` iff `p1 - p0 < n_swa` (2048).
* **RoPE only on the sliding-window layers**; the full layers are NoPE. The RoPE
  flavour is ggml's NORM (interleaved adjacent pairs, `mode 0`), not NeoX — the
  converter un-permutes transformers' rotate_half layout at conversion time.
* **Per-head QK RMSNorm.** The Q norm weight is synthesized at conversion to
  carry the model's `qk_scale_factor`; the K norm weight is ones.
* **Attention output gate.** `attn = attn * sigmoid(W_gate @ attn_norm(x))`,
  applied before `o_proj`. The gate is projected from the same post-norm tensor
  that feeds Q/K/V.
* **Four RMSNorms per layer.** `attn_norm` and `ffn_norm` use the model's
  `f_norm_rms_eps` (1e-5); `post_attention_norm` and `post_ffw_norm` use a
  **hardcoded 1e-8** (see `llama.cpp/src/models/muse-glimmer.cpp`). Getting this
  epsilon wrong is a silent numeric divergence.
* **Unweighted RMSNorm on the input embeddings** (no learned scale) — this
  replaces the `sqrt(hidden_size)` scaling other Gemma-like models use.
* **Dense SwiGLU FFN** (no MoE).
* **Output path:** `logits = lm_head(h)`, then `logits *= logit_scale` (0.19612),
  then tanh softcapping at `final_logit_softcapping` (20.0). The scale is applied
  **before** the softcap.

## 2. Vision tower

50-layer ViT, `n_embd` 1536, `n_ff` 8960, 16 heads (`head_dim` 96), patch 14,
LayerNorm with bias, plain 2-linear MLP with exact **erf**-GELU (not the tanh
approximation), learned 32x32 position embedding.

* **Preprocessing** is a pure stretch — no padding, no tiling. The merged-token
  grid is chosen by llama.cpp's `muse_glimmer_grid_size` (aspect-closest of the
  four floor/ceil candidates, ties broken toward more tokens, capped at 4096
  merged tokens), then the image is resized to `grid * 28` px with a
  Pillow-compatible **Lanczos-3** filter and normalized with the mmproj's
  `image_mean` / `image_std` (0.5 / 0.5).
* **Position grid read transposed.** The learned 32x32 table is bilinearly
  resampled (half-pixel centres) to the grid with its axes swapped, then read in
  raster order: patch `t` of a `gridW x gridH` grid takes the table's row
  `t / gridH` (that axis stretched over `gridW`) and column `t % gridH`. The model
  was trained so (the reference feeds `grid_sample` a `meshgrid(..., indexing="xy")`);
  HF transformers (#50847) and llama.cpp (#32433, since d3c3e242c) read it this way.
  Square grids are unaffected; the untransposed order is wrong on every other grid.
  A tap that falls off the table weighs nothing (the reference's `grid_sample`
  zero padding, which transformers, vLLM and SGLang reproduce). That matters only
  where a side has more than 32 patches (above 448 px): llama.cpp's clamped
  `ggml_interpolate` gives those edge patches the full edge row instead.
* **Sparse window attention.** Patches are permuted into 32x32 windows (the
  window side is `sqrt(position_embd_rows)`), edge windows clipped. Layers where
  `(il + 1) % 4 == 0` or `il == n_layer - 1` attend globally; the rest attend
  only within their window. Because the permutation makes the mask
  block-diagonal over contiguous row ranges, the encoder runs attention once per
  window instead of materializing an `n_tok x n_tok` mask.
* **2D RoPE** (`theta` 10000): the first half of `head_dim` is roped with the
  1-indexed patch column, the second half with the 1-indexed row, both in the
  interleaved-pair (NORM) flavour.
* **2x2 pixel shuffle with CHANNEL-OUTER packing**: `out[o][c * 4 + s]`, not
  `s`-outer. This is the classic trap and is silently wrong the other way.
* **Adapter**: 6144 -> 4096 -> 4096 -> 6656, erf-GELU between, no biases.

The tower's 2D matmul weights are kept in their GGUF quantization on GGML
backends and fed straight to `AddmmQuant`. Dequantizing this tower to F32 would
cost ~7.4 GB and evict the language model's device-resident weights.

### Prompt plumbing

The chat template renders an image content part as a single `<|patch|>`.
`ChatTemplate.InjectMultimodalTokens` emits it, and the host (CLI or
`ModelMultimodalInjector`) expands each one into
`<|image_start|>` + N filler rows + `<|image_end|>`, where N is the encoder's
merged-token count. The filler rows are overwritten by the projected embeddings
*before* the input RMSNorm — llama.cpp feeds image embeddings straight into
`build_inp_embd` and norms the merged stream.

## 3. DFlash speculative decoding

DFlash is a **block** drafter: a separate 5-layer GGUF
(`general.architecture = dflash`) that proposes the whole speculative window in
one forward. It borrows the target's `token_embd` and `output` (lm_head) and
keeps its own SWA KV ring. Three passes:

1. **Encode** — the target's per-layer *input* residuals at
   `dflash.target_layers` (`[2, 14, 26, 38, 50]`) are concatenated into one
   33280-wide row per position, projected by `fc.weight` and RMS-normed by
   `enc.output_norm`.
2. **Inject** — that row feeds `attn_k` / `attn_v` of every draft layer; keys get
   a per-head RMSNorm and **NeoX** RoPE (the drafter's rope flavour differs from
   the target's) at the target position, and land in the drafter's ring.
3. **Draft** — `[anchor, MASK x (block_size - 1)]` runs the 5 blocks
   non-causally over `[ring window | the block's own keys]` and the target's
   lm_head turns the result into `block_size` rows of logits. Row 0 is the
   anchor's own prediction and is discarded.

The drafter's logits get **neither** the target's `logit_scale` nor its softcap
(llama.cpp's dflash graph ends at the lm_head matmul). argmax is invariant to
both, but the acceptance confidence is not, so the per-position confidences
handed to the executor are the softmax of the raw drafter logits.

Verification is greedy against the target, so the emitted token stream is the
plain-greedy stream up to floating-point near-ties: the verify batch's GEMM has
a different shape from the 1-row decode GEMM, the logits differ in the last
bits, and a near-tie can flip. Both TensorSharp and llama.cpp show this on the
same corpus; it is the tie flip, not a verification bug.

Both the drafter and the trunk verify run as fused native graphs
([`ggml_ops_dflash.cpp`](../../TensorSharp.GGML.Native/ggml_ops_dflash.cpp)),
persistent on CUDA / Vulkan / Metal (CUDA additionally graph-captures them).
Two graphs:

* `TSGgml_DFlashInject` — `fc` -> RMSNorm -> per draft layer
  {k/v projection, per-head k norm, NeoX RoPE, `ggml_set_rows` into the ring}.
  No Q, no attention, no FFN, no LM head — llama.cpp's `build_dflash`
  early-returns at the same point.
* `TSGgml_DFlashDraftBlock` — `[anchor, MASK x (b-1)]` through the 5 draft
  blocks, then the *target's* LM head (borrowed, never duplicated), a softmax,
  and an **on-device top-1** (`ggml_argmax` + a `get_rows` gather of the winning
  probability) — two 16-element downloads instead of the whole `[202048, 16]`
  probability block.

Design points that make the persistent drafter correct:

* **Attention reads the WHOLE ring**, `kv_len = ring_rows + b`, fixed across
  steps. Attention is permutation-invariant over the KV axis, so the ring's
  circular order does not matter; a host-built mask keyed on a per-slot
  position map expresses exactly which slots are live.
* **The mask cutoff is the ANCHOR's position, not the query's.** After a
  partially-rejected draft the ring still holds keys the drafter wrote for
  positions past the anchor; those rows are stale and no query in the block may
  see them.
* **On Metal, the queue is drained before the draft ids are read.** Metal's
  `graph_compute` returns with the GPU still running and a shared-buffer
  `tensor_get` is a raw memcpy, so reading the argmax ids without a
  synchronize returned stale drafts — output stayed correct (verification
  rejects them) but acceptance silently collapsed.

### The adaptive cost governor

Speculation is only ever a speed optimization, so
[`SpeculationCostGovernor`](../../TensorSharp.Runtime/Speculative/SpeculationCostGovernor.cs)
(owned by `SpeculativeExecution`) measures ms per *emitted* token with drafting and without, and **parks** the
drafter when drafting loses. Current design (all measured-in-anger):

* the estimator is a **ratio of sums** (`sum(ticks) / sum(tokens)`), not a mean
  of per-step rates — a fully rejected step must not carry the weight of a step
  that emitted 16 tokens;
* the **first sample of each side is discarded** every probe round (absorbs
  cold graph builds on either side);
* the **worst speculative sample of the round is trimmed** (absorbs a mid-probe
  rebuild);
* `SpecWinMargin` is 1.15, and a park **backs off** (32 steps for the first
  losing verdict, doubling up to 256) — the verdict right after a prefill is the
  least trustworthy and also the cheapest to get wrong;
* `Reset()` clears the verdict so a park never leaks into the next request.

The confidence floor defaults to `confMin = 0.35` (llama.cpp's `p_min` defaults
to 0 on this path). Neither setting wins everywhere; making the floor adaptive
(a small bandit over `{0, 0.15, 0.35, 0.6}`) is the natural next step.

`SpecPrefillChunkSize` (env `TS_DFLASH_PREFILL_CHUNK`, default 1024) sets the
width of the **trunk** forward used while a DFlash prefill catches the drafter
up. It is clamped to what the two rings can absorb in one forward (the
drafter's `RingRows` = 2080 and the trunk's SWA ring `rows - n_swa`).
Shrinking it multiplies the number of full trunk forwards a long prompt pays;
the historical hardcoded 128 was the single biggest DFlash prefill cost.

### Suffix proposals for text the reply repeats

A reply that writes its context back (a file returned with an edit, a quoted
tool result) is text the request already holds, and the drafter still has to
guess it: on a file rewrite its blocks kept about half their drafts. On one
`ggml_cuda` or direct-CUDA device a lone request with a DFlash drafter
therefore looks its last 16 tokens up in its own context first
(`BatchExecutor.TryProposeSuffix`, the lookup Qwen4's
`TS_Q4E_DFLASH_SUFFIX_DRAFT` uses). On a match, the 15 tokens that followed
them are the step's proposal in place of the drafter's block. The verify is the
same 16-row forward either way, and the step skips the draft pass.

* It serves requests that sample too: every row is drawn with the request's
  sampler and a draft is kept while the draw equals it, exactly as a block's
  drafts are, so the tokens a request emits are still the trunk's.
* The drafter's block stays while it is doing well: once its recent blocks keep
  three quarters of a proposal's width, the lookup is not consulted (a list
  the drafter already predicts gains nothing from it).
* A proposal that keeps under half its drafts waits its own width before the
  next lookup, and twice as long after each further one.
* Text that repeats nothing never matches, and decodes as before.

A 2.2K-token source file written back with one rename (2.2K tokens out, a few
hundred of them reasoning) decoded at 147 tok/s against 84 with the drafter
alone, at temperature 0 and at 1.0 alike; turns that explain, edit a few
functions or write new code measured within 3% either way.
`TS_MUSE_GLIMMER_SUFFIX_DRAFT=0` turns it off.

## 4. Parity with llama.cpp

`InferenceWeb.Tests/MuseGlimmerParityTests.cs` checks the implementation against
golden outputs captured from a `llama-server` running the same GGUF
(`.parity/gen_ref.py`, `.parity/gen_ref_long.py`):

```bash
llama-server -m Muse-Glimmer-30B-UD-IQ2_XXS.gguf -ngl 99 -c 8192 --port 8899
python .parity/gen_ref.py      http://127.0.0.1:8899 .parity/ref_text.json
python .parity/gen_ref_long.py http://127.0.0.1:8899 .parity/ref_text_long.json

TS_TEST_MODEL_DIR=<model dir> TS_TEST_GGML_BACKEND=metal \
TS_MUSE_GLIMMER_BACKEND=GgmlMetal \
dotnet test InferenceWeb.Tests --filter MuseGlimmerParityTests
```

Two harness details that cost an afternoon each if rediscovered:

* `TS_MUSE_GLIMMER_BACKEND` takes the **enum name** (`GgmlMetal`, `GgmlCpu`,
  `Mlx`, `GgmlCuda`), not the CLI spelling — an unparsable value silently falls
  back to `GgmlCuda`. `TS_TEST_GGML_BACKEND` (`metal`/`cpu`/`cuda`) must agree,
  because a module initializer pins the process-global GGML backend before the
  first test.
* When capturing goldens, greedy is `"temperature": 0.0` and **nothing else**.
  Passing `"samplers": []` to llama-server skips the temperature sampler and the
  final dist pick samples the RAW distribution — coherent-looking,
  **non-deterministic** goldens (two identical requests return different
  tokens).

Results on the Apple M5 Pro host (2026-08-14, IQ2_XXS, goldens from
llama.cpp b10385):

| Backend | Tokenizer | 5 greedy continuations (28 tok) | Long context (5062-token prompt) | DFlash lossless |
|---|---|---|---|---|
| Mlx | identical | 5/5 token-identical | token-identical | 5/5 |
| GgmlMetal | identical | 5/5 token-identical | near-tie flip (see below) | 5/5 |
| GgmlCpu | identical | 3/5 token-identical, 2 near-tie flips at index 24/12 | token-identical | 3/5 (flips the same 2 prompts) |

**The near-tie flips are not correctness bugs.** At the long-context divergence
point llama.cpp's own top-2 logprobs are ' rising' −1.5323 vs ' The' −1.5414 —
a 0.009-nat margin. Metal picks ' The' and produces the same content
("The population trend was rising") in different words; the per-op and fused
Metal paths agree with each other, and the flip reproduces with kernels from
before the current optimization pass. IQ2_XXS at long context simply leaves
near-ties that different backend kernel stacks resolve differently — the same
behaviour the two engines show against each other. CUDA-host runs historically
matched the long golden token-for-token.

The vision geometry checks (`ComputeTargetSize` / `ComputeTokenCount` against
`muse_glimmer_grid_size`; 1024x1024 -> 1036x1036 -> 1369 tokens, 336x336 -> 144
tokens) and the image-description near-verbatim match are unchanged from the
CUDA-host validation.

## 5. Performance — Apple Silicon (2026-08-14)

Measured on an Apple **M5 Pro** (6 P-cores + 12 E-cores, 48 GB unified memory,
Metal 4 with the tensor API active), macOS 26.6.
`Muse-Glimmer-30B-UD-IQ2_XXS.gguf` (10.0 GB), greedy, engines alternating.
llama.cpp `a4a4c51f3` (b10385, 2026-08-12) built with Metal, `-fa 1`; the
vendored ggml (`8846b79`) is byte-compatible with it. TensorSharp numbers are
`--benchmark` (prefill tok/s; decode tok/s **including** greedy sampling on the
host), llama.cpp numbers are `llama-bench` (tg excludes sampling), so the decode
comparison slightly favours llama.cpp.

### ggml_metal vs llama.cpp Metal

Engines ran back-to-back in one session (the SoC throttles over a long session,
so cross-session absolute numbers move a few percent; within-session ratios are
stable — llama.cpp's own tg64 repeated at 22.22 and 22.29 across sessions).

| Measure | llama.cpp | TensorSharp | TS / llama.cpp |
|---|---:|---:|---:|
| prefill 512 | 427.2 | 413.6 | 0.97x |
| prefill 2048 | 407.7 | 392.1 | 0.96x |
| prefill 16384 (whole prompt, 0→16K) | bracket: 407.7 (pp2048\@d0) … 286.6 (pp8192\@d16K) | 320.9 | ≈0.93x vs the bracket midpoint |
| decode, ~512 ctx | 22.29 (tg64\@d0) | 21.2 | 0.95x |
| decode, ~2048 ctx | ≈21.9 (interp d0…d4096) | 20.7 | 0.95x |
| decode, 16384 ctx | 18.81 (tg64\@d16384) | 18.0 | 0.96x |

TensorSharp's decode column *includes* host greedy sampling (llama-bench's tg
excludes sampling entirely); the model-only figure is ~0.5% higher. Where the
optimization pass started, decode ratios were 0.94x/0.94x/0.94x with a shape
that worsened with context (the per-token graph rebuild grows with nothing, but
the O(context) mask refill does); the persist/replay port is the single biggest
contributor — same binary, same session: decode at 2K context was 19.5 tok/s
rebuilding the graph every call and 21.3 with the replay path (+9%).

### ggml_cpu vs llama.cpp CPU

llama.cpp run with `--device none -ngl 0` (with a Metal build, `-ngl 0` alone
still op-offloads batch≥32 matmuls to the GPU). llama.cpp defaults to P-cores
only (`-t 6` on this machine); TensorSharp's ggml CPU backend defaulted to
**all physical cores** (18 here) when this was measured (it now leaves one core of a
hybrid Apple CPU to the host on prompt steps and two on decode steps: see the
[env var matrix](../env_var_feature_matrix.md)) because this workload scales with the E-cores
— llama.cpp itself moves from 3.69 to 7.87 tg when handed `-t 18`, while its
prompt throughput *drops* with E-cores and ours rises.

| Measure | llama.cpp `-t 6` (its default) | llama.cpp `-t 18` | TensorSharp ggml_cpu (default) |
|---|---:|---:|---:|
| prefill 256 | 25.1 | 23.6 | 8.9–9.2 |
| decode (short ctx) | 3.69 | 7.87 | 6.8–8.2 |

Decode is the headline: **parity with llama.cpp at matched threads (0.86–1.04x
across probes) and ~2x llama.cpp's own default configuration** — from a
starting point where the per-op path could not finish a 256/16 benchmark in 20
minutes (≈940 synchronous graph submissions per token, each spawning a
disposable 4-thread pool).

**Prefill is a known-open gap (≈0.4x at matched threads).** The signature is
precise: TensorSharp's per-prefill-token cost ≈ its per-decode-token cost at
every thread count (1/6/12/18), i.e. the batch dimension amortizes nothing,
where llama.cpp gets 3–7x per-token amortization from cache-blocked weight
reuse. It is not the fused graph (the per-op path measures the same), not the
SWA ring, and not thread count (all ruled out by direct A/B on the same
binary). Tracked as the next CPU work item.

The pure-managed `--backend cpu` is the never-touch-native correctness
reference (`NativeDequant.PreferManaged`), not a serving backend: it runs this
model at 2.7 prefill / 0.2 decode tok/s (IQ2_XXS has no direct integer-dot
plan in `ManagedQuantizedOps`, so every dot re-expands weight rows to F32).
Use `ggml_cpu` for real CPU inference.

### mlx backend

The MLX backend is correct and now stays on device for every prefill chunk
(see change 8), but its hand-written IQ-quant matmul kernels do not use the
M5 tensor API and are the wall on both axes. On the same machine, same GGUF:

| Measure | ggml_metal | mlx |
|---|---:|---:|
| prefill 512 | 413.6 | 29.0 |
| prefill 4096 (multi-chunk, banded) | ~392 | 27.7 |
| decode, short ctx (real generation) | 21.2 | 14.2 |
| decode, ~5K ctx (real generation) | ~20 | 11.7 |

The MLX decode figure is the **pipelined greedy** path a real generation uses
(device argmax, chained steps, zero per-token logits readback — 0 host copies
over a 96-token generation). The `--benchmark` decode mode measures the per-op
MLX path instead, which falls to a host attention loop at depth and is not
representative. On Apple Silicon, `--backend ggml_metal` is the recommended
backend for this model; `--backend mlx` is the MLX-ecosystem integration path
(its hand-written IQ-quant matmul kernels, not its architecture, are the gap).

### DFlash on this hardware

Speculation does not pay at short context on an M5 Pro — for either engine.
Same 54-token prompt, 256 greedy tokens:

| Engine | plain decode | DFlash decode |
|---|---:|---:|
| llama.cpp (`--spec-type draft-dflash`) | ~22.3 | 8.2 (0.37x) |
| TensorSharp (`--draft-model`) | 20.7 | 13.9 (0.67x, acceptance 70.9%) |

The M5's GPU makes a verify batch and the drafter's own forward expensive
relative to a plain token (the CUDA hosts this feature was built on have the
opposite ratio, and there DFlash is a 1.3–5x win). TensorSharp degrades much
less than llama.cpp does here, and the adaptive governor keeps the drafted
path within ~5% of the best it can reach once a drafter is attached — but if
latency matters on Apple Silicon today, run plain decode.

### Earlier CUDA measurement (RTX PRO 6000 Blackwell, 2026-08-13)

Taken the day before the pass below and not re-run since (the host went
offline), so it predates every change listed there. One **NVIDIA RTX PRO 6000
Blackwell Server Edition** (97,887 MiB, `CUDA_VISIBLE_DEVICES=0`),
`Muse-Glimmer-30B-Q8_0.gguf` (27.6 GiB), drafter `dflash-kquant.gguf` (1.5 GiB);
TensorSharp commit `5098e3f` with vendored ggml `8846b79` on
`--backend ggml_cuda`, against llama.cpp master `8e7f22b` built for the same CUDA
architecture (`-b 2048 -ub 2048`). Greedy on both sides, 128 generated tokens,
two repeats per point with the engines alternating; both engines prefill the
same rendered prompt (`TensorSharp.Cli --dump-prompt`, token counts confirmed
with `llama-tokenize`). Mean of two repeats, tok/s; the ratio is TensorSharp /
llama.cpp:

| Prompt tokens | llama.cpp prefill | TS prefill | ratio | llama.cpp decode | TS decode | ratio |
|---|---:|---:|---:|---:|---:|---:|
| 60 | 362 | **459** | 1.27x | 34.7 | **35.0** | 1.01x |
| 501 | 927 | **1135** | 1.23x | **36.2** | 34.3 | 0.95x |
| 2050 | 1132 | **1317** | 1.16x | **35.0** | 33.5 | 0.96x |
| 16126 | **1325** | 1249 | 0.94x | **32.2** | 30.9 | 0.96x |
| 32274 | **1303** | 1211 | 0.93x | **32.1** | 29.9 | 0.93x |
| 64575 | **1256** | 1150 | 0.92x | **32.4** | 29.1 | 0.90x |
| 123931 | **1166** | 1073 | 0.92x | **30.7** | 26.6 | 0.86x |

DFlash decode on the same runs (`--draft-model dflash-kquant.gguf --spec-draft 15`
against llama.cpp's `-md … --spec-type draft-dflash --spec-draft-n-max 15 -ngld 99`);
parentheses give the two-repeat range where it is wide:

| Prompt tokens | llama.cpp | TensorSharp | TS, `--spec-pmin 0` |
|---|---:|---:|---:|
| 60 | 45.5 | **50.9** | 43.5 |
| 501 | 117.5 | 164.6 (150-179) | **180.3** |
| 2050 | 24.9 | **43.5** (30-57) | 34.7 |
| 16126 | **80.2** | 55.8 (37-75) | 33.2 |
| 32274 | **60.7** (43-79) | 33.8 (31-36) | 29.9 |
| 64575 | **66.1** | 48.7 (34-64) | 49.1 |
| 123931 | **69.0** | 42.3 (30-55) | 59.8 |

Speculation costs *prefill* on both engines, because the drafter's encoder also
has to see the prompt (tok/s, plain → DFlash):

| Prompt tokens | llama.cpp plain → DFlash | TensorSharp plain → DFlash |
|---|---:|---:|
| 60 | 362 → 203 (0.56x) | 459 → 341 (0.74x) |
| 501 | 927 → 495 (0.53x) | 1135 → 700 (0.62x) |
| 2050 | 1132 → 259 (0.23x) | 1317 → 703 (0.53x) |
| 16126 | 1325 → 988 (0.75x) | 1249 → 826 (0.66x) |
| 64575 | 1256 → 985 (0.78x) | 1150 → 780 (0.68x) |
| 123931 | 1166 → 920 (0.79x) | 1073 → 742 (0.69x) |

Three things qualify these tables. The four long rows were taken before a CRLF
normalization, so on them TensorSharp prefilled 1.2% more tokens for the same
text (16322 / 32666 / 65359 / 125412). The wide TensorSharp DFlash ranges are the
cost governor: in a 128-token run, one probe mis-measured right after prefill
parks the drafter for most of the run (two 16K repeats on the same prompt and
binary gave 36.7 and 74.8 tok/s). And the long prompts come from a highly
repetitive synthetic corpus; the 501-token point drafts at 100% acceptance on
both engines, so its DFlash figures are not a general speed-up.

The two 16K repeats differ only in the governor's verdict. The governor of that
build parked the drafter for a fixed `ParkedProbeInterval = 64` steps; it has
since been reworked (see [The adaptive cost governor](#the-adaptive-cost-governor)).

| 16K repeat | drafted / accepted | verify steps | parked steps | decode |
|---|---|---:|---:|---:|
| 1 | 64 / 48 (75%) | 13 | **67** | 36.7 tok/s |
| 2 | 132 / 103 (78%) | 22 | 3 | **74.8 tok/s** |

Repeat 1's re-probe after the park measured speculation at **14.0 ms/token
against 37.8** for plain decode, so the park was wrong: the probe had sampled
the first speculative steps after prefill, which pay a one-off graph build for
the verify shape. The parked repeats at 32K, 64K and 128K carry the same
fingerprint (`drafted` stuck at 64-84). Taking the unparked repeats as steady
state, TensorSharp's fused DFlash reached **94% of llama.cpp at 16K (74.8 vs
79.8) and 96% at 64K (63.6 vs 66.5)**.

The `--spec-pmin 0` column is not uniformly better: it wins at 501 and 128K and
loses badly at 16K and 32K, where acceptance fell from about 75% to 24-42% while
every rejected row still took a verify slot. The 2K point is a llama.cpp
anomaly: its DFlash decode (24.9 tok/s on both repeats) is below its own plain
decode (35.0) and its DFlash prefill collapses 4.4x; that prompt stops
mid-document, so its continuation is harder to predict than the
question-and-answer prompts at the other sizes.

Whole-process VRAM peak on the one card, sampled every 2 s (MiB):

| Prompt tokens | llama.cpp plain | TS plain | llama.cpp DFlash | TS DFlash |
|---|---:|---:|---:|---:|
| 501 | 28329 | 29655 | 31881 | 29887 |
| 16126 | 28585 | 30567 | 32191 | 34089 |
| 64575 | 29401 | 32003 | 33007 | 35809 |
| 123931 | 30471 | 33787 | 34641 | 37769 |

TensorSharp held 1.3-3.3 GB more than llama.cpp on the plain path and about
3 GB more with the drafter loaded.

Output consistency on these runs (greedy verification reproduces the plain
stream up to floating-point near-ties, see section 3):

* TensorSharp was **deterministic**: every configuration matched its own repeat
  byte for byte.
* TensorSharp plain vs TensorSharp DFlash: identical at 60 / 501 / 2050 / 16126,
  diverged at 32274.
* llama.cpp plain vs llama.cpp DFlash: identical everywhere except 2050.
* Across engines the continuations agreed for the first 127-636 characters,
  then parted: different kernels and reduction orders on the same weights.

Method notes. Each context ran llama.cpp → TensorSharp → llama.cpp DFlash →
TensorSharp DFlash, because running one engine's whole ladder first biases the
other. The GPU reported `HW Power Brake Slowdown: Active` throughout (2280-2347
MHz, 180-270 W of a 450 W cap, 28-42 C), a host-level power brake that affected
both engines alike; about one run in twenty was ~40% slower in both prefill and
decode with no clock or thermal trace, so single-repeat differences on that host
deserve suspicion.

## 6. Tensor parallelism

`--tp 2` splits the model across two GPUs on the GGML CUDA / Vulkan backends.
Two is the ceiling for the 30B: it has **2 KV heads**, and no model in this repo
replicates KV heads when `num_kv_heads < tp`.

| Weight | Split |
|---|---|
| `attn_q` / `attn_k` / `attn_v` / `attn_gate` | column-parallel (by head) |
| `ffn_gate_up` | column-parallel, **per segment** — each half of the fused `[gate\|up]` is split independently |
| `attn_output` / `ffn_down` | row-parallel → AllReduce |
| all four per-layer norms, `attn_q_norm`, `attn_k_norm` | replicated (the QK norms are per-head `[headDim]` vectors; the Q norm also carries the folded `qk_scale_factor`) |
| `output_norm`, `token_embd`, `output` | replicated; the tail runs on rank 0 |

The attention output gate is column-parallel alongside Q and is applied **inside**
the per-rank region, before the row-parallel `o_proj`. Both AllReduce points land
on the raw matmul output, **before** the 1e-8 post-norms — RMSNorm is non-linear,
so reducing after it produces coherent-looking but wrong output.

`TSGgml_MuseGlimmerModelForward` takes a `tp_degree` / `tp_plan_out` pair: in TP
mode it builds each rank's graph and returns a `TpRankPlan` instead of executing,
so the driver runs all ranks with the collectives at the segment boundaries.

Measured on 2× RTX PRO 4000 Blackwell 24 GB (PCIe), prefill 512 / decode 64,
best of 3 — the only TP host measured to date:

| Model | | prefill tok/s | decode tok/s | GPU 0 | GPU 1 |
|---|---|---|---|---|---|
| 30B-UD-IQ2_XXS (10.2 GB) | `--tp 1` | 1171 | 40.2 | 9178 MB | — |
| 30B-UD-IQ2_XXS | `--tp 2` | **1569** (1.34×) | **63.2** (1.57×) | 5115 MB | 4063 MB |
| 30B-Q8_0 (28.2 GB) | `--tp 2` | 1691 | 34.3 | 15474 MB | 12748 MB |

`--tp 2` is byte-identical across repeat runs and tracks the `--tp 1` greedy
continuation for 468 of 500 characters before a benign paraphrase divergence
(row-parallel partials sum in a different order). The Q8_0 has no single-GPU row
on that machine — 28.2 GB does not fit one 24 GB card.

DFlash speculative decoding follows the single-GPU path only: a configured
drafter is declined under `--tp N` > 1. The CLI warns and serves standard
decoding; the server refuses to start (exit code 2), because an explicit
`--draft-model` that cannot activate is fatal there — drop the flag or run without
`--tp`. KV block pages work under `--tp` too (the snapshot walks each
layer's per-rank caches), so multi-turn reuse there works as it does on one GPU.

## 7. Environment variables

The legacy model's switches (`TS_MUSE_GLIMMER_PREFILL_CHUNK`, `TS_MUSE_GLIMMER_SWA_RING`, `TS_MUSE_GLIMMER_SWA_ROWS`,
`TS_MUSE_GLIMMER_LAYER_TRACE` with `_POS` / `_N` / `_DIR`, `TS_MUSE_GLIMMER_VENC_TRACE`, `TS_MUSE_GLIMMER_MLX_STAGE_PROFILE`
and `TS_MLX_KV_MATERIALIZE_INTERVAL`) were removed with it: the shared decoder runtime sizes its rings and prompt steps
itself (below), and setting one of them stops the CLI and the server at startup with a message that names what to use
instead (the probe `eng/validation/MuseGlimmerKvGrowProbe` and `TS_GGML_NODE_PROFILE` for the traces).

| Variable | Effect |
|---|---|
| `TS_PREFILL_CHUNK` | Prompt chunk size for `ForwardRefill` (default 2048); a chunk still runs in prompt steps of at most 512 rows a sequence on the sliding-window rings (1024 on MLX and direct CUDA) |
| `TS_MLX_EVAL_EVERY_N_LAYERS` | MLX layer-boundary `async_eval` cadence (the runtime's default) |
| `TS_DFLASH_*` | the shared DFlash drafter's knobs (see [speculative decoding](../speculative_decoding.md)) |
| `TS_MUSE_GLIMMER_SUFFIX_DRAFT` | `0` = a lone request never takes a suffix proposal in place of the drafter's block (section 3; on by default on one `ggml_cuda` or direct-CUDA device) |
| `TS_KV_FATTN_COPY` | `0` = never materialize a padded KV window (reproduces the ggml-cuda flash-attention **vec** fault); `force` = always materialize it |
| `TS_GGML_CPU_THREADS` | Thread count of the shared ggml CPU backend's prompt pool, and of its decode pool too when set alone (default: all physical cores, all but one on an Apple CPU with performance and efficiency cores; decode steps there run on all but two, `TS_GGML_CPU_DECODE_THREADS`: see the [env var matrix](../env_var_feature_matrix.md)) |
