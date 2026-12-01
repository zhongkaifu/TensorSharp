# Inkling 2 (`inkling2`, `inkling2_loop`) on the shared decoder runtime

Status (2026-11-21): milestone 1 (graph path, one device, text); section 3 has the validation. 2026-11-28: images
(section 4).

Thinking Machines' Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`, Apache-2.0) is a looped mixture of experts:
24 stored layers, of which layers 6-17 run three passes, so a token sees 48 layer applications; 26.4B parameters, 3.4B
active. The reference graphs are llama.cpp's `src/models/inkling2.cpp` and `src/models/inkling2-loop.cpp` (#32217,
#32694; #32704 re-shares the loop slots after the scale pass for files with per-expert scales). ggml-org's GGUFs
(`ggml-org/Inkling-2-Mini-GGUF`, Q8_0/IQ4_NL/BF16) use that layout. vLLM serves the official NVFP4 checkpoint from
`vllm/vllm-openai:inkling-2-mini` (#69028), which is the reference for real-checkpoint outputs
(`eng/inkling2/capture_vllm_reference.py`).

## 1. The model, as llama.cpp computes it

Hyperparameters (GGUF prefix `inkling2_loop.` for Mini): hidden 2304, 24 heads of 128, 8 KV heads, no RoPE,
`sliding_window` 1024 with `sliding_window_pattern` (layers 5, 11, 17, 23 global), `shortconv.l_cache` 4,
`attn_res.block_size` 6, `attention.relative_length` 16 / `relative_extent` 1024 / `relative_clip` 8,
`attention.qk_clip` 22.627, `attention.log_scale_floor` 8192 / `log_scale_alpha` 0.1, 128 experts top 8,
`expert_weights_scale` 8, `activation.situ_beta` 4 / `situ_linear_beta` 25, `final_logit_softcapping` 30,
`vocab_size` 201024 padded / `vocab_size_unpadded` 200058, `loop.start` 6 / `end` 18 / `count` 3 / `gate_rank` 64.

Per token:

- **Input:** `rms_norm(token_embd[t]) * token_embd_norm` (no norm on media embeddings).
- **tau** (global layers): `1 + alpha * log(max(1, (pos + 1) / floor))`.
- **Layer `il` at block position `ip`** (`ip = il` outside the loop; inside it, the physical layer):
  - Attention inputs: with `attn_res_query` (every layer but 0), `mix(blocks, cur, attn_res_query)` (one query on
    sliding layers, three on global: Q, K, V); otherwise `cur`. In a later loop pass each input then goes through
    `control(input, message_j)` (j = q, k, v).
  - Norms: sliding: `attn_norm` (once, or per input when messages made them differ); global: `attn_q_inp_norm`,
    `attn_k_inp_norm`, `attn_v_inp_norm`.
  - `q = clip(Wq·xq, attn_q_clip, qk_clip)` per head; `k = clip(conv(Wk·xk, attn_k_conv, dyn_k), -, qk_clip)`;
    `v = rms_norm(conv(Wv·xv, attn_v_conv, dyn_v))` per head (no weight); `r = clip(Wrel·xq, attn_rel_clip,
    relative_clip)` [16 per head]. Global: `q *= tau`, `r *= tau`. Global layers' dynamic taps
    `dyn_k = attn_k_conv_proj·xk`, `dyn_v = attn_v_conv_proj·xv` ([4 taps x 8 heads] per token).
  - `clip(x, scale, c)`: `x *= scale` (per channel, if given), then each row scaled by `min(1, c / (|x|_2 + 1e-6))`.
  - Logits: `s_ij = q_i·k_j / sqrt(128) + r_i·B[:, d_ij] - t_i` with `B = attn_rel_bias` [16, extent] padded by one
    zero column, `d_ij = pos_i - pos_j` if `0 <= d_ij < extent` else `extent` (the zero column), and the sink
    `t_i = attn_sink_proj·xq` per head; one extra logit 0 (the zero sink) joins the softmax. Sliding layers attend
    `(p - 1024, p]` and their extent is the window; global layers attend everything.
  - `attn = softmax · v`, gated: `attn *= sigmoid(attn_gate·xq)`; then `o = conv(attn_output·attn, attn_post_conv)`.
  - Residual: if `ip % 6 == 0` the layer starts a block: `blocks.push(inpSA)` and `cur = o`; else `cur = inpSA + o`.
  - MoE input: `mix(blocks, cur, ffn_res_query)`, then `control(., message_ffn)` in a later pass, `ffn_norm`.
  - Router (F32): `p = sigmoid(ffn_gate_inp·x)`; top 8 by `p + exp_probs_b`; weights `p_sel / (sum + 1e-20) * 8`.
  - Experts: `[g; u] = ffn_gate_up_exps·x` (gate is the first 1152 rows), `situ = 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)`,
    `ffn_down_exps·situ`, weighted sum; then `conv(., ffn_post_conv)`; `cur = cur + moe`.
- **conv(x, w, dyn)**: causal depthwise filter of 4 taps over this sequence's last 3 inputs and the current one
  (ggml_ssm_conv: `w[3]` takes the current token); global layers add, per head h and lag L in 0..3,
  `dyn[L, h] * x[t - L]`; result `(x + conv) / sqrt(taps * (dyn ? 2 : 1) + 1)`. The layer's conv state holds the last 3
  inputs of K (1024), V (1024), the attention output (2304) and the MoE output (2304): 6656 channels.
- **mix(blocks, cur, query)**: `S = rms_norm([blocks..., cur])` (no weight), `scores = S·query / sqrt(2304)`,
  softmax over the block axis, `out = sum softmax * S` (one output per query).
- **control(x, m)**: `g = W_down·[rms(x); rms(m)]` (rank 64), `x - tanh(W_forget·g) * x + tanh(W_gain·g) * m`.
- **Loop**: layers 0-5 once (the prelude); then three passes over 6-17, each starting from the prelude's output and
  blocks; pass p > 0 reads messages `mix(bank, bank_out, loop_msg_query)` (4 queries: q, k, v, ffn) where the bank is
  the previous pass's blocks after its first core block (the stream at layer 12) and `bank_out` its output; then
  18-23 once. Each pass keeps its own KV cache and conv state: llama.cpp numbers pass p > 0's layer `ip` as slot
  `24 + (p - 1) * 12 + (ip - 6)`.
- **Output**: `mix(blocks, cur, output_res_query)`, `output_norm`, `output`, `30 tanh(logits / 30)`, the first 200058
  columns.

## 2. On the runtime

| Piece | Where | Status |
|---|---|---|
| family, config, tokenizer (`tokenizer.ggml.pre = inkling2`) | `Models/Inkling2/` | M1 |
| loop as virtual layers 0..47 with a physical-layer map for weights | runtime: `LayerName` seam | M1 |
| attention residuals and loop bank in a widened stream | `StreamWidth`, `EmitStreamInput`, `EmitLayerPrologue`, `EmitBlockInput/Output`, `EmitStreamOutput` | M1 |
| q/k/r prep, tau, clips, sinks, V norm | attention seam (family emits its attention) | M1 |
| relative bias by key distance (linear caches and rings) | attention seam: distance index input per (cell, row) | M1 |
| conv state on attention layers (K, V, attn out, MoE out) | runtime: recurrent state beside the KV cache | M1 |
| MoE: sigmoid + bias routing, scale, fused gate_up, SITU | family-emitted MoE (graph ops) | M1 |
| softcap and padded vocabulary | head seam | M1 |
| chat protocol: renderer, reply parser, effort levels | `ChatTemplate.Inkling2.cs`, `OutputParser.Inkling2.cs`, registry | M1 |
| continuous batching: batched slots, concurrent requests through the engine | runtime slots | M1 |
| per-op path; tensor parallelism, layer split, expert offload (declared gaps in the serving contract) | runtime contract | later |
| speculative verify windows over the conv state (n-gram and scripted drafts) | the shared short-conv history and commit | M1 |
| prefix reuse across turns (a past turn re-renders as generated) | renderer: raw-token splice, tool rounds from fields | M1 |
| checkpoints: clone, file, device copies (conv windows with the attention rows) | runtime checkpoints | M1 |
| the DSpark drafter | runtime | later |
| vision tower, image preprocessing, image blocks in the template, image rows past the embedding norm | `Inkling2VisionTower`, `Inkling2ImageProcessor`, `ChatTemplate.Inkling2.cs`, `Inkling2MultimodalPrompt` (over `IMultimodalPromptContext`), `StreamInputReadsMediaRows` | section 4 |
| fused kernels (attention with the bias on the fly, depth mixes, controllers, convolutions), NVFP4 experts | TensorSharp-owned kernels | later |

Milestone 1 is the graph path (`RequiresGraphs`) on one device: managed CPU and ggml_cpu against a double-precision
reference on synthetic F32 checkpoints, then ggml_cuda on ggml-org's Q8_0 against the vLLM reference. ggml-cuda has
no flash-attention kernel for a per-head mask (llama.cpp's #32217 added one after ggml's last sync, and ggml stays
unpatched), so attention is explicit: scores, bias, sink, softmax, values. A global layer's prompt chunk is split by
query rows so its scores stay bounded.

## 3. Validation (milestone 1)

Synthetic checkpoints (`Inkling2RuntimeTests`, `Inkling2ReferenceTests`) against a double-precision reference
(`Inkling2Reference.cs`): managed CPU and ggml_cpu agree to relL2 1e-6 on the plain stack and 1e-5..3e-5 through the
loop, for the prompt chunk and for token-at-a-time decode. Greedy speculative decoding with scripted drafts (some
accepted, some rejected) emits exactly plain greedy's tokens on both synthetic models, the sliding rings wrapping.

The GPU backends are checked along their own routes. Their F32 products of a prompt chunk round their operands
(ggml-cuda's cuBLAS handles take TF32 math; ggml-metal stages `kernel_mul_mm_f32_f32`'s tiles in half from 17 rows;
ggml-vulkan likewise), and top-k routing is discontinuous: the synthetic prompt has a route whose third and fourth
selection scores are 1.35e-4 apart (position 7, layer 4), which ggml_cuda, ggml_vulkan and ggml_metal all flipped,
moving every later row by 5e-2 against the reference (the loop by up to 0.7). The tests read the routes and router
scores back from the device (`DeviceRoutesForTests`, a test seam that makes them graph outputs) and run the reference
along them:

- **Routes.** Every device route must be the top-k of the device's own scores. Per layer run, the scores' RMS and
  largest deviation from the reference's must stay within 4x what `SelectionScorePerturbation` measured on the three
  GPU backends over 12 random fixtures x 3 prompts. Those measurements grow from RMS 2e-4 at the first layer to
  3e-3 at the plain stack's last, and to 2e-2 at the loop's last.
- **Inversions.** A route may leave out an expert the reference ranks above one it takes by at most twice that largest
  deviation.
- **Logits.** Along those routes the plain stack agrees to 1e-3..9e-3 and the loop to 3e-3..1e-1 (bounds 1e-2 and 0.3).
- **A slip is caught.** A device that reads exp_probs_b negated misses the score tolerances by more than 10x from the
  first layer on.

Batched slots against each request alone on a GPU backend run with both sides' routers replaced by the reference's
routes (`ForcedRoutesForTests`), so the batched and lone kernels' rounding cannot split a tie two ways; the experts stay
sparse and per row.

ggml-metal's matrix-matrix expert product, which it takes from 32 rows, has kernels for 1, 2, 4, 5, 6, 8, 9, 10, 16
and 22 routes a row only. The fixture's top-3 had aborted the test host there (`kernel not found`). The graph builder
now runs such a product with every (route, row) a row of its own with one route, which is bit for bit the routes' own
products (`NetworkGraphSpeechFoundationTests.ExpertsAtAnyRouteCount*`); Inkling 2 Mini's top-8 takes one product as
before.

The same suite is the family's dedicated conformance suite (`SharedRuntimeConformanceTests.DedicatedSuites`): batched
slots match each sequence alone (managed 1e-5 plain, 5e-5 looped), three requests served together through the engine
give each one's greedy stream, and a shared-prefix checkpoint continues exactly when cloned, written to a file and read
back, or copied on the device. Its fixture keeps conv windows over 4 KB a layer: the GGML graph builder holds a state
leaf under 4 KB in per-run compute memory, not in the device copy a slot copy on the device uses, so a smaller
synthetic state cloned from an exported checkpoint decoded from stale device copies on ggml_cuda (the real model's
windows are 80 KB a layer).

The real checkpoint (`Inkling2CheckpointTests`, ggml-org's Q8_0 against vLLM's NVFP4 outputs with an FP8 KV cache,
12 prompts, 209 teacher-forced positions):

| | ggml_cuda | ggml_cpu |
|---|---|---|
| top-1 agreement with vLLM | 198/209 | 195/209 |
| \|log p - vLLM\| over vLLM's top-5, median / p95 | 0.129 / 1.71 | 0.127 / 1.54 |
| 32 greedy tokens identical to vLLM's | 7/12 | 7/12 |
| last prompt logits, chunk against token-at-a-time (relL2) | 1.2e-2..8.2e-2 | 0 (4 prompts) .. 3.4e-2 |

- **CPU against CUDA:** the two backends pick the same top-1 at the last prompt position in all 12 cases, and their
  logits differ by relL2 7e-3..6.6e-2.
- **Chunk against decode:** on ggml_cpu, four prompts give bit-identical logits on the two paths, so the paths
  compute the same function. The gaps elsewhere come from kernel choice (a GEMM against a GEMV for experts that
  receive several rows) and grow through the top-8-of-128 routing over 48 layer runs, where a near-tied expert can flip.
- **The misses against vLLM:** 8 of 11 are near-ties for vLLM itself (top-1 over top-2 margin under 0.6 nats). The
  three confident ones (1.5, 1.7 and 3.5 nats) all follow a role or content marker inside the chat template
  (`<|message_user|>`, `<|content_text|>`), positions that chat training does not score. On the 8 raw-text prompts
  the top-1 agrees at 112 of 116 positions.
- **Tokenizer and template:** they reproduce vLLM's prompt ids for all 12 prompts, including the chat prompts with
  `reasoning_effort` (`Inkling2TokenizerTests`).
- **Chat renderer:** it matches the published template rendered by jinja2 (`eng/inkling2/render_template_reference.py`)
  on tool declarations, parallel tool calls, tool results, past reasoning and effort levels
  (`Inkling2ChatProtocolTests`).

Speed with the Q8_0 GGUF on ggml_cuda (`TensorSharp.Cli --benchmark`, 512-token prompt, 128 fixed tokens): 515 tok/s
prefill and 26.6 tok/s decode. Decode reads about 5 GB of weights a token (48 layer runs of 8 experts plus attention,
and the head); much of the rest of a step is graph overhead: the explicit attention and the many small mixing, clipping
and convolution ops a layer.

The server (`TensorSharp.Server.Host --backend ggml_cuda`, OpenAI chat API, `eng/inkling2/server_e2e.py`):

- The reasoning and the answer come back apart, whole and streamed, with no message framing left in either.
- A tool call comes back as an OpenAI tool call (`get_weather {"city":"Paris"}`), and its result is answered.
- A follow-up turn resumes from the end of the previous one: 3,461 of 3,473 prompt tokens reused, 178 of 189 after a
  tool round.

Every layer carries conv state, so the cache resumes only from stored end states, never from a mid-turn divergence.
A past turn must therefore re-render exactly as generated. The renderer handles both kinds of past turn:

- **A spliced turn:** a plain turn is spliced from its raw tokens (`KVCachePromptRenderer`), which carry the model's
  own message framing, so the renderer emits the placeholder bare and then `<|content_model_end_sampling|>`, the end
  of sampling that the live cache holds after them.
- **A tool round:** it re-renders from its fields (reasoning, then the calls), which reproduces the generated tokens.

Open after milestone 1:

- **Effort levels:** the server's `reasoning_effort` parser knows low/medium/high only, so OpenAI's `none` and
  `minimal` render as `low` (0.2) and `xhigh` as `high` (0.9). The template's `none` (0) and `max` (0.99) are
  reachable only by name through the renderer.
- **Speed:** fused kernels for the attention (the relative bias computed on the fly instead of gathered from a
  per-step distance index, which grows with the context), the depth mixes, the loop controllers and the convolutions;
  a decode step is ~12K ggml nodes, most of them small. The 4-bit experts of ggml-org's IQ4_NL GGUF already run.
  ggml_cuda has the fused kernels since; `ggml_metal` runs the graph with fewer ops (section 5).
- **Runtime contract:** the per-op path, tensor parallelism, layer split, expert offload, and the DSpark drafter.

## 4. Images

Inkling 2 reads still images through its own vision tower, published as ggml-org's
`mmproj-Inkling-2-Mini-BF16.gguf` (projector type `inkling2v`, 318M parameters; `--mmproj`, or found beside the model
by `*mmproj*Inkling*.gguf`). The references are llama.cpp's `tools/mtmd/models/inkling2v.cpp`, its preprocessor
`mtmd_image_preprocessor_inkling2v` and its converter (`conversion/inkling2.py`, `Inkling2VisionModel`).

- **The tower** (`Inkling2VisionTower`, graph programs on the model's executor, built like `MuseGlimmerVisionTower`):
  - 20-pixel patches (host im2col, then one product with `v.patch_embd`, no bias);
  - the learned 32 x 32 position grid resampled to the image's patch grid with ggml's flagless bilinear interpolate
    (half-pixel centres, not transposed: unlike Muse-Glimmer's);
  - a CLS row, `v.class_embd + v.class_position_embd`, in front of the patches, then `v.pre_ln`;
  - 23 pre-LN layers of width 1024 and 16 heads, full attention over all rows, the 2-D NORM rotary of base 10000
    (each head's first half by the 1-indexed column, the second by the row, the CLS row at 0), per-layer scales
    `ls1` and `ls2` on the attention and MLP outputs, an erf-GELU MLP; no post-norm;
  - the CLS row dropped and each 2 x 2 block's four patch rows concatenated patch-outer (llama.cpp's
    `build_patch_merge_permute`: `out[s * 1024 + c]`, `s = dy * 2 + dx`), then the adapter `mm.1`, erf-GELU, `mm.2`,
    to rows of the model's 2304.
- **Preprocessing** (`Inkling2ImageProcessor`): the image keeps its size and is padded on the right and the bottom to
  multiples of 40 with -1 before the 0.5 / 0.5 normalization, as llama.cpp does; only an image above 4096 blocks once
  padded is scaled down, keeping its aspect. A 760 x 440 frame is 19 x 11 = 209 rows.
- **The prompt:** the published template gives each image part a message block of its own,
  `<|message_user|><|content_image|><|unused_200054|><|end_message|>`, and `RenderInkling2` renders a message's images
  that way before its text. A sampled frame (`ImageTimestamps`) follows a text block of its time (`4.5 s`). The
  injector widens each `<|unused_200054|>` (a control token) into the image's rows, so the block holds
  `<|content_image|>`, the rows and `<|end_message|>`: llama.cpp's mtmd layout, which opens the block with
  `<|content_image|>` and has no closing marker. The rows attend causally, as llama.cpp decodes them.
- **The rows skip `token_embd_norm`.** llama.cpp norms a batch of tokens and never a batch of embeddings
  (`inkling2.cpp`: "do not normalize raw embeddings input"). The shared runtime now tells a family's stream input
  which rows of a forward are media rows whatever their attention (`StreamInputReadsMediaRows`,
  `GraphStep.InjectedRows`); Inkling 2's `EmitStreamInput` takes the norm's row or the row itself by a 0/1 column.

Validation (`Inkling2VisionTests`, `Inkling2RuntimeTests.MediaRowsSkipTheEmbeddingNorm`):

- On a synthetic mmproj (width 32, 3 layers, 4 x 4 position grid, 4-pixel patches) against an independent
  double-precision forward written from llama.cpp's graph, over five patch grids (one block, the grid's own side,
  wider, taller, both resampled): relative L2 at most 4.1e-7 on the managed backend, 1.2e-4 on ggml_cpu and 1.2e-3
  on ggml_cuda (its flash attention reads F16 keys and values, as llama.cpp's). A tower split into programs over
  layer ranges gives the one program's rows.
- The real mmproj on llama-mtmd-debug's "rainbow" input, 160 x 160 (the grid resampled to 8 x 8) and 200 x 120
  (10 x 6 patches, which a transposed grid gets wrong), against the rows llama.cpp `8e23278` printed on the CPU:
  every printed value within 1e-2 (most within 3e-3), sums -56.764 and -56.038 against llama.cpp's -56.786 and
  -55.741 (its CPU products round their activations to BF16). An F32 PyTorch forward of the same graph gives
  -56.764 and -56.038.
- Synthetic Inkling 2 decoders, plain and looped, with four queued media rows: against the reference with those rows
  taken unnormed, relative L2 9.1e-7 and 1.1e-5; against it with the rows normed like tokens, 0.32 and 0.54.

## 5. Apple silicon (`ggml_metal`, `mlx`) and an A40, 2026-11-30

ggml-metal hosts no TensorSharp kernels inside a graph, so on the Mac Inkling 2 runs the region ops, not the fused nodes
of `ggml_cuda`. The ops changed to what llama.cpp's graph does (master `77783978`, `src/models/inkling2.cpp`):

- **Attention** (`EmitAttentionCore`): one `SoftMaxExt` takes the scale, the relative bias plus the mask as its mask (one
  plane per head) and the zero sink as `sinks` (ggml_soft_max_add_sinks; the schema's new optional operand, served by
  ggml-cpu, -metal, -cuda and -vulkan and by the managed executor). The scale, two sums, a zero column joined to the
  scores and the probabilities copied back out were five ops, two of them score-sized copies in a prompt chunk.
- **The values** of a decode-wide step (up to 8 rows) transpose as the cache holds them (F16), where they widened to F32
  and transposed that: 14 bytes moved a value, 48 times a token, over a window that grows with the context. Prompt
  chunks and block-quantized caches keep the F32 operands.
- **The clip** is `L2Norm` and `Scale` (x min(1, t / |x|) = t x / max(|x|, t)), where it was nine ops. The managed
  executor's `L2Norm` now computes the schema's x / max(|x|, eps); it computed x / sqrt(|x|^2 + eps^2), equal only for a
  negligible eps, and no model used it before.
- **The loop controller** norms x and the message as two rows of one RMS norm; **the messages** of a looped run are
  mixed once (the attention's three and the FFN's one read the same bank); **the depth mixes** norm the stream's slots
  where they are on backends whose norms read strided rows.

Apple M5 Pro 48 GB, ggml `bb877c0c`, `--benchmark --bench-prefill N --bench-decode 128 --bench-runs 3
--bench-fixed-tokens`, against llama.cpp master `77783978` (`llama-bench -fa 0`, its fastest; `-fa 1` decodes 22.1
tok/s, 12.5 at a 4K depth: ggml-metal's flash attention with a mask per head):

| tok/s | before | the ops above | and the round below | llama.cpp |
|---|---|---|---|---|
| IQ4_NL, prompt 512 | 463 | 531 | 579 | 576 |
| IQ4_NL, decode | 23.7 | 28.5 | 34.0 | 37.6 |
| IQ4_NL, prompt 4096 / decode there | 347 / 15.7 | 435 / 21.3 | 472 / 29.4 | 434 (pp512 at depth 4096) / 34.6 |
| Q8_0, prompt 512 / decode | 467 / 21.4 | 531 / 25.3 | 575 / 29.4 | 577 / 32.4 |
| Q8_0, prompt 4096 / decode there | 348 / 14.6 | 435 / 19.5 | 467 / 25.8 | |

A second round closed most of the decode gap:

- **The values' transpose is a product.** On `ggml_metal` the window is multiplied by an F32 identity of the value width
  (`mul_mat(V, I)` is exactly Vᵀ, the identity bound as a weight once), which runs as one of ggml-metal's matrix
  kernels where the strided transposed copy did not; prompt chunks included.
- **ggml-metal's fusions and concurrency.** Its fusion table matches nodes in the order they are built, so the router's
  weights and the experts' sum are built in that order (`step.Effect`), and Inkling opts into the concurrency reorder
  (`GraphConcurrencyReorder`): a decode step's kernels that run concurrently rose from 666 to 1,507 (llama.cpp 1,546)
  for 5,490 dispatches (5,561).
- **The SwiGLU halves** are read as views where the backend's norms read strided rows.

- **Quality:** a six-prompt greedy batch at the template's default effort (0.9; fact, arithmetic, Chinese, code, an
  ordered list, a 3K-token needle) answers all six on both quants, before and after. The text differs from before past
  the changed rounding; one needle's reasoning ran 120 tokens longer and needed a 900-token budget.
- **The synthetic checkpoints** match the double-precision reference as before: `Inkling2RuntimeTests` relL2 a row
  1.1e-3..5.2e-2 on ggml_metal, 4.7e-7..2.9e-5 on ggml_cpu, 7e-7..3.7e-5 on the managed executor.
- **The server** (`eng/inkling2/server_e2e.py`, IQ4_NL with the DSpark drafter): the six checks pass (the answer and
  the reasoning apart, whole and streamed; a tool call and its answer; the follow-up reuses 94 of 106 prompt tokens).
  Four concurrent requests (`eng/concurrent-parity.py`) 47.5 tok/s in all against 43.6 before (lone 30.6 against 27.2),
  51.6 with the drafter; two of four match their lone text, as before (batched products round differently).
- **The DSpark drafter on Metal** (the checkpoint's `mtp.safetensors` through `eng/inkling2/dspark_to_gguf.py`; the
  converter reads only `model.llm.unembed.weight` of the target): a 512-token essay 31.1 -> 32.3 tok/s (acceptance 52%),
  a code answer 31.8 -> 48.6 tok/s (68%, the same text as plain greedy). Windows of 3 and 7 drafts measure the same.

`--backend mlx` (enabled 2026-11-30): the shared runtime's MLX executor runs Inkling 2 with the routes, the norms and
the expert products on the device. `SumRows`, `L2Norm` and `TopK` (argpartition, then a sort of the k) no longer fall
back to the CPU; up to 16 rows choose and multiply their experts without reading the routes back (`MatMulId` on the
device); IQ4_NL experts run a new kernel (two simdgroups of four columns, the lanes over 32-value blocks) and from 8
rows a dequantize-then-GEMM path. The forced run before measured 8.4 tok/s decode and ~27 prefill.

| MLX, M5 Pro, tok/s | prompt 512 / decode | prompt 4096 / decode there | peak wired |
|---|---|---|---|
| IQ4_NL | 344 / 17.6 | 263 / 13.2 | 30 GB |
| Q8_0 | 412 / 16.3 | 297 / 12.4 | 37 GB |

The six prompts answer correctly, the server checks pass and four requests decode 29.6 tok/s in all. The reference
forward matches within 3e-2 relL2 looped (the M5 rounds MLX products through TF32). MLX is half of Metal's decode:
its per-op cost, and a short prompt's first token waits 0.5-0.7 s while steps over 16 rows still read their routes back.

`ggml_cuda`, one A40 (sm_86, CUDA 13.2), IQ4_NL, `--benchmark`: prompt 512 2,758 tok/s and decode 77.7; prompt 4096
2,676 and 77.4 after it. llama.cpp master `77783978` (`llama-bench -fa 1`, its faster setting there): 2,264 / 69.6,
1,862 and 67.6 at a 4096 depth. The six prompts answer correctly, the server checks pass with and without the DSpark
drafter, and four requests decode 109 tok/s in all (119 with the drafter; lone 75). Their text matches the lone
requests' for 0 of 4: the batched products round differently and the replies part at a near tie within the first
dozen tokens into other correct wordings.

Left: Metal decode is 90% of llama.cpp's short and 85% at a 4K depth; MLX decode is half of Metal's.
