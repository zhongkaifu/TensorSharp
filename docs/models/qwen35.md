# Qwen 3.5 / 3.6 family

[← back to model index](README.md) | [中文](qwen35_zh-cn.md)

| Property | Value |
|---|---|
| Provider | Alibaba |
| GGUF architecture keys | `qwen35`, `qwen35moe`, `qwen3next` |
| Source class | [`Qwen35RuntimeModel`](../../TensorSharp.Models/Models/Qwen35/Runtime/Qwen35RuntimeModel.cs) on the shared decoder runtime, on every backend |
| Vision encoder | [`QwenVLVisionTower`](../../TensorSharp.Models/Models/Qwen35/QwenVLVisionTower.cs) |
| Image processor | [`Qwen35ImageProcessor`](../../TensorSharp.Models/Models/Qwen35/ImageProcessor.cs) |
| Example models | Qwen3.5-9B (dense hybrid), Qwen3.5-35B-A3B / Qwen3.6-35B-A3B (MoE-family), Qwen3.6-27B / Qwen3.8-27B (dense); also [Bonsai2 27B](bonsai2.md) (PRISM PQ2_0 / PTQ1_0) and DuplexJev-27B, the thinker of [Sophon-Realtime v2](sophon-realtime-v2.md), which hears speech and sees pictures |
| Modalities | Text, image, video (`video_url`, sampled into timed frame pairs; see § 4.6) |
| Thinking mode | Yes (`<think> ... </think>`) |
| Tool calling | Yes (`<tool_call>{...}</tool_call>`) |
| Batched / paged forward | **Default ON** — `--no-continuous-batching` forces the per-sequence KV-swap path. Includes a per-slot GatedDeltaNet recurrent-state pool. See §11. |
| MTP speculative decoding | Qwen 3.6 — NextN draft block embedded in the trunk GGUF (no separate file; MTP-retaining GGUFs only, see [Downloads](#downloads)); engage with `--spec` on **either host** — `TensorSharp.Cli` and `TensorSharp.Server` share [`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs). GDN recurrent-state snapshot/rollback on partial accept. Engages for solo (non-concurrent) sequences whenever the GGUF retains the NextN block. Qwen 3.8 additionally accepts a **DFlash2** block drafter as a separate `--draft-model` GGUF. See [Speculative decoding](#12-speculative-decoding). |
| Output parser | `Qwen35OutputParser` (inherits `ChatMlOutputParser`) |

## Downloads

Verified GGUF sources (one folder per model below — the 9B and 3.6 repos both
name their projector `mmproj-F16.gguf`, so they must not share a directory):

| Model | HF repo | Recommended file | Vision projector |
|---|---|---|---|
| Qwen3.5-9B (dense hybrid) | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | `Qwen3.5-9B-UD-Q4_K_XL.gguf` (5.966 GB) or `Qwen3.5-9B-Q8_0.gguf` (9.528 GB) | `mmproj-F16.gguf` (0.918 GB) |
| Qwen3.5-35B-A3B (MoE) | [ggml-org/Qwen3.5-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-35B-A3B-GGUF) | `Qwen3.5-35B-A3B-Q8_0.gguf` (36.903 GB) | `mmproj-Qwen3.5-35B-A3B-Q8_0.gguf` (0.614 GB) |
| Qwen3.6-35B-A3B with NextN / MTP (MoE) | [unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22.663 GB) or `Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf` (11.819 GB) | `mmproj-F16.gguf` (0.899 GB) |
| Qwen3.8-27B in NVFP4 (dense hybrid, 4-bit FP) | [akopytko/Qwen3.8-27B-NVFP4-GGUF](https://huggingface.co/akopytko/Qwen3.8-27B-NVFP4-GGUF) | `Qwen3.8-27B-NVFP4-MTP-N4_0.gguf` (15.716 GB, self-contained NVFP4) | `mmproj-BF16.gguf` (0.931 GB) |

> **Qwen 3.6 MTP:** the NextN draft block (GGUF metadata key
> `nextn_predict_layers`) is retained **only** in the GGUFs from
> `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`. The base-repo
> [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
> files (same file names) strip it — on those, `--spec` falls back to standard
> decode, with a one-time warning that the checkpoint carries no draft head
> (`--spec-type ngram` still works there, since it needs no trained drafter
> weights).

> **NVFP4 (GGML type 40):** 4-bit E2M1 values with UE4M3 per-16 sub-block
> scales (36 bytes / 64 weights, 4.5 bpw), NVIDIA's Blackwell-native FP4
> format. Two GGUF flavors exist: self-contained files (all scale factors
> folded into the blocks, e.g. the repo above) and checkpoint-converted files
> that carry extra 1-element `blk.N.<proj>.scale` tensors (HF
> `weight_scale_2`), which TensorSharp multiplies into the projection outputs
> exactly as llama.cpp does (`.input_scale` sidecars are calibration metadata
> and are ignored at inference). On sm_120 GPUs prefill uses ggml-cuda's
> native block-scaled FP4 tensor-core path.

> **NVFP4 prompt rows are W4A4.** On the FP4 tensor cores a product of more
> rows than the 8-bit matvec takes quantizes its activations to NVFP4 as well:
> on `--backend cuda` (an sm_120a / sm_121a build) more than 16 rows, or more
> than 8 in a step of several sequences; on ggml-cuda on Blackwell more than 8
> rows. A prompt chunk is such a product. A decode step keeps 8-bit
> activations, and so does a verify window within those limits. Prompt rows therefore
> predict worse than decode rows: on 8K windows of Qwen3.8-27B NVFP4 the prompt
> rows' mean NLL is 0.12 nats above the decode rows' on the same tokens for
> English prose (top-1 agreement 85%) and 0.005 for C# code. With 8-bit
> activations on the prompt rows, or with the Q6_K file, the two paths agree
> within 0.002. `--backend ggml_cuda` (+0.13 / +0.01), llama.cpp
> (`llama-perplexity` 7.36 at `-ub 512` against 6.65 at `-ub 8`, Q6_K 5.60 at
> both) and the removed direct engine show the same gap. A request feels it in
> its first generated token, which comes from a prompt row, and slightly in its
> first few dozen decode rows. Running the prompt's last token as a one-row step
> of its own (the removed engine did) recovers only part of it: on 256 prose
> targets that row's distribution is about 40% closer (KL) to the 8-bit path's
> than the prompt row's, and most of the cost stays in the context the prompt
> rows built. The cost comes from the W4A4 kernels these prompt paths run, not
> from the NVFP4 weights alone: the same prompt rows with 8-bit activations show
> no gap. Prefer `Qwen3.8-27B-NVFP4-MTP-Q6_K.gguf` from the same repo (22.858
> GB) where prompt-side precision matters more than prefill speed. Measured with
> `eng/LongContextQualityProbe` (`--arms default,q8act`) on an RTX PRO 4500,
> 2026-11.

The conversion cards identify the corresponding official Qwen repositories as
their base models; those upstream cards declare Apache-2.0.

```bash
python -m pip install -U huggingface_hub
hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf --local-dir models/qwen3.5-9b
hf download unsloth/Qwen3.5-9B-GGUF mmproj-F16.gguf --local-dir models/qwen3.5-9b
hf download ggml-org/Qwen3.5-35B-A3B-GGUF Qwen3.5-35B-A3B-Q8_0.gguf --local-dir models/qwen3.5-35b-a3b
hf download ggml-org/Qwen3.5-35B-A3B-GGUF mmproj-Qwen3.5-35B-A3B-Q8_0.gguf --local-dir models/qwen3.5-35b-a3b
hf download unsloth/Qwen3.6-35B-A3B-MTP-GGUF Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --local-dir models/qwen3.6-35b-a3b-mtp
hf download unsloth/Qwen3.6-35B-A3B-MTP-GGUF mmproj-F16.gguf --local-dir models/qwen3.6-35b-a3b-mtp
```

CLI one-shot (the text prompt comes from a file via `--input`; default sampling
is greedy and the default `--max-tokens` is 100 — raise it for real answers):

```bash
printf '%s\n' 'Describe this image.' > prompt.txt
dotnet run --project TensorSharp.Cli -c Release -- --model models/qwen3.5-9b/Qwen3.5-9B-UD-Q4_K_XL.gguf --mmproj models/qwen3.5-9b/mmproj-F16.gguf --input prompt.txt --image photo.png --max-tokens 512
```

MTP demo. `--spec` and the rest of the `--spec-*` family are parsed by the same
[`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs)
on **both hosts**, so `TensorSharp.Cli` and `TensorSharp.Server` cannot drift on
names, validation or defaults. They have to be on the command line that *loads* the model, because
`--spec-draft` also sizes the native graph cache at load time:

```bash
# server
dotnet run --project TensorSharp.Server.Host -c Release -- --model models/qwen3.6-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --backend ggml_cuda --spec

# CLI — speculation engages on --input, --input-jsonl, --multi-turn-jsonl and --interactive
dotnet run --project TensorSharp.Cli -c Release -- --model models/qwen3.6-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --backend ggml_cuda --spec --spec-draft 4 --input prompt.txt --max-tokens 512
```

## 1. Origin and intent

The Qwen 3.5 / 3.6 family is Alibaba's first "hybrid" Qwen line and is the
most heavily optimized model in TensorSharp:

- **Hybrid attention + recurrent stack.** Most layers are
  GatedDeltaNet (a linear-attention / SSM-style recurrent layer); a smaller
  subset are FullAttention layers placed every `full_attention_interval`-th
  position. The recurrent layers carry a `[numVHeads, headVDim, headKDim]`
  hidden state across tokens; the attention layers carry a standard KV cache.
- **MoE FFN** in `qwen35moe` / `qwen3next` variants (e.g. Qwen3.5-35B-A3B,
  Qwen3.6-35B-A3B). 256 routed experts with 8 active per token, plus an
  optional always-on shared expert.
- **Sigmoid-gated FullAttention.** The Q projection emits twice as many rows
  (`2 × numHeads × headDim`); the second half is deinterleaved as a
  sigmoid gate that multiplies the attention output before the output
  projection.
- **Dynamic-resolution vision.** Image inputs go through
  `QwenVLVisionTower`, a 2D-RoPE ViT that supports arbitrary image
  resolutions via patch embedding plus a spatial merger.

All three GGUF arch keys (`qwen35`, `qwen35moe`, `qwen3next`) load through the
same `Qwen35RuntimeModel` (§ 7); the MoE variants add routed experts to its FFN.

`TS_QWEN35_CUDA_Q8_RECURRENT=1` enables load-time conversion of eligible
BF16 GatedDeltaNet projections to Q8_0 on single-device `ggml_cuda` for
`qwen35` and `qwen35moe`. The input projections convert together so the
loader can pack their rows in one type. The setting is off by default and
can change output tokens. PRISM checkpoints use their original projection
formats.

## 2. Model architecture

```
                tokens (int[])
                      │
              token_embd.weight
                      │
        [optional] InjectVisionEmbeddings (image)
                      │
        ┌──── × NumLayers ──────────────────────────────┐
        │ if (l + 1) % fullAttentionInterval != 0:      │
        │     GatedDeltaNet(l)         (recurrent)      │
        │ else:                                         │
        │     FullAttention(l)         (gated GQA)      │
        │                                               │
        │ residual = block_input + branch_output        │
        │ post_attention_norm                            │
        │ if MoE layer:                                 │
        │     route ─► weighted Σ SwiGLU experts        │
        │     + optional shared expert                  │
        │     residual += moe_out                       │
        │ else:                                         │
        │     ffn_gate_up ─► SwiGLU ─► ffn_down         │
        │     residual += ffn_out                       │
        └───────────────────────────────────────────────┘
                      │
              RMSNorm(output_norm)
                      │
              LM head (output.weight)
                      │
                      ▼
                   logits
```

For a 48-layer model with `full_attention_interval == 4`: 36 GatedDeltaNet
layers + 12 FullAttention layers; each FullAttention layer is the 4th, 8th,
12th, ... layer.

## 3. Forward graph

### 3.1 FullAttention layer

```
hidden ─► RMSNorm(attn_norm)
       ─► attn_qkv.weight matmul
            output rows are laid out as
            [Q (2 * qDim) ‖ K (kvDim) ‖ V (kvDim)]
       ─► deinterleave Q rows: even half = Q, odd half = sigmoid gate
       ─► per-head RMSNorm(Q, attn_q_norm.weight)
       ─► per-head RMSNorm(K, attn_k_norm.weight)
       ─► RoPE_NeoX(Q, K) at positions startPos..startPos+seqLen-1
       ─► append (K, V) to KV cache
       ─► attention(Q, KCache, VCache)        // standard causal GQA
       ─► attn_out *= sigmoid(gate)
       ─► attn_output.weight matmul → o
       ─► residual = hidden + o
       ─► RMSNorm(post_attention_norm)
       ─► (FFN block, see § 3.3)
```

### 3.2 GatedDeltaNet layer (recurrent)

```
hidden ─► RMSNorm(attn_norm)
       ─► attn_qkv (fused Q+K+V) ─► QKV (concatenated along time)
       ─► attn_gate ─► z (sigmoid gate)
       ─► ssm_beta ─► β (per-head)
       ─► ssm_alpha ─► α (per-head)
       ─► conv1d_step(QKV) using ssm_conv1d.weight (kernel size convK)
       ─► SiLU
       ─► split into Q, K, V along the head/feature dim
       ─► if (numKHeads != numVHeads): repeat Q and K per head
       ─► L2 normalize Q and K per head
       ─► per-token recurrent update (per V-head):
              g = exp(α)              // forget gate ∈ (0, 1]
              s = sigmoid(β)          // input gate
              kv_mem = state @ k      // [headVDim, 1]
              state = g * state + s * (v - kv_mem) ⊗ kᵀ
              y = state @ q           // [headVDim, 1]
       ─► out = SiLU(z) * RMSNorm(y, ssm_norm.weight)
       ─► out matmul ssm_out.weight → o
       ─► residual = hidden + o
       ─► RMSNorm(post_attention_norm)
       ─► (FFN block, see § 3.3)
```

The recurrent state has shape `[numVHeads, headVDim, headKDim]` per layer and
is held in `_deltaStateTensor[layer]`. The conv state
(`(convKernel - 1) × qkvDim` floats per layer) lives in `_convState[layer]`.

### 3.3 FFN block (dense or MoE)

**Dense FFN** (when `_isMoeLayer[l] == false`):

```
hidden ─► RMSNorm(post_attention_norm)
       ─► ffn_gate_up ─► [gate ‖ up]
       ─► g = SiLU(gate)
       ─► ffn_down × (g * up) → o
       ─► residual += o
```

**MoE FFN** (`qwen35moe` / `qwen3next`):

```
hidden ─► RMSNorm(post_attention_norm)
       ─► logits = ffn_gate_inp.weight × hidden
       ─► weights, idx = topK(softmax(logits), _numExpertsUsed)
       ─► if _normTopKProb: weights /= sum(weights)
       ─► moe_out = Σ_e weights[e] * (
              ffn_down_exps[idx[e]] × SiLUMul(
                  ffn_gate_up_exps[idx[e]] × hidden) )
       ─► if shared expert: moe_out += SiLUMul(
              ffn_gate_up_shexp × hidden) × ffn_down_shexp
       ─► residual += moe_out
```

On a GGML backend the entire MoE block (routing, all selected experts, the
shared expert, and the residual add) collapses into one
`MoEExpertsSwiGLUResidual` kernel dispatch (see § 9).

## 4. Components in detail

### 4.1 GatedDeltaNet (linear-attention recurrent layer)

GatedDeltaNet is a "delta-net" linear attention layer with a per-head
recurrent state that updates by:

```
state' = exp(α_t) · state + sigmoid(β_t) · (v_t − state · k_t) ⊗ k_tᵀ
y_t    = state' · q_t
```

Where:
- `state ∈ ℝ^{headVDim × headKDim}` per V-head.
- `q_t, k_t ∈ ℝ^{headKDim}`, `v_t ∈ ℝ^{headVDim}`.
- `α_t, β_t ∈ ℝ` are per-head, per-token gates produced by `ssm_alpha` and
  `ssm_beta` linear projections.

This is computed via `Ops.AddmmBatch` for the rank-1 outer-product update
(batched over heads), and the per-step output `y_t = state · q_t` is then
RMSNorm-ed and gated by `SiLU(z_t)`. `Ops.SiLUMul` and `Ops.RMSNorm` carry
those steps.

`_convKernel` is small (typically 4) and the conv1d sliding window is
maintained in `_convState[layer][]` as a flat float buffer. `Conv1dStep`
applies `ssm_conv1d.weight` over the window followed by SiLU before the QKV
split.

### 4.2 FullAttention with sigmoid gate

`attn_qkv.weight` rows are laid out so that one matmul produces:

- 2 × `qDim` rows, interleaved Q and gate (every other column).
- `kvDim` rows of K.
- `kvDim` rows of V.

The deinterleave step (`SplitQGateInterleaved`) writes Q into one buffer and
the gate into another. Per-head RMSNorm runs on Q and K, RoPE rotates Q and
K, and the standard causal attention proceeds. Before the output projection,
`Ops.SigmoidMul` does `attn_out *= sigmoid(gate)` in place.

### 4.3 Mixture-of-Experts FFN

| Setting | Source |
|---|---|
| Routed expert count `_numExperts` | `qwen35.expert_count` (256) |
| Active experts per token `_numExpertsUsed` | `qwen35.expert_used_count` (8) |
| Routed expert FFN width `_expertFfnLength` | `qwen35.expert_feed_forward_length` |
| Shared expert FFN width `_sharedExpertFfnLength` | `qwen35.expert_shared_feed_forward_length` |
| Renormalize TopK weights | `qwen35.expert_weights_norm` (forced true for Qwen 3.5+) |

Routing computes `linear(hidden) → softmax → topK(_numExpertsUsed)`. When
`_normTopKProb` is true the selected weights are renormalized to sum to 1. A
shared expert (always-on, untouched by the router) optionally adds in
parallel.

### 4.4 RoPE

NeoX-style rotary embeddings over the first `rope.dimension_count` channels of
each head (a partial rotary), applied after the per-head Q/K RMSNorm. The
runtime computes a step's positions once (`StandardDecoderModel.Positions.cs`)
and every attention layer of the step's graph reads them.

`qwen3next` GGUFs additionally ship `qwen35.rope.dimension_sections` which
defines MRoPE section boundaries. When present, the RoPE step uses
multi-modal RoPE; when absent, plain NeoX RoPE is used.

#### Positions after an image: the M-RoPE delta

An image whose merged grid is H x W takes H*W rows of the KV cache but only
max(H, W) rotary positions. The injector lays the prompt out the way HF and
SGLang `get_rope_index` do (`QwenVLMultimodalPrompt.LayoutQwenVLPrompt`):
the tokens of the span sit at `(base, base + h, base + w)`, and the text after
it resumes at `base + max(H, W)`. Every token past that position table sits at

```
rope position = KV index + delta,   delta = max(last table row) + 1 - prompt length
```

which is SGLang's `mrope_position_delta` (decode position `delta - 1 + seq_len`).
The delta is per sequence ([`Qwen35RopePositions`](../../TensorSharp.Models/Models/Qwen35/Qwen35RopePositions.cs)):

- **Settled before any kernel runs.** `BeginRotaryPositions` (`StandardDecoderModel.Positions.cs`) takes it from the staged
  table of a prefill chunk; a forward from KV index 0 without a table starts a new
  history at delta 0; any other forward continues the active sequence's delta. A
  chunk whose rows are all text at `KV index + delta` drops the table and runs the
  ordinary scalar rotary, which rotates identically.
- **Used by every step.** Prompt chunks, decode rows, verify windows and batched steps
  rotate each sequence's rows at `KV index + delta` from its own slot, on every backend
  and placement, and the MTP draft layer does too. (A DFlash drafter keeps its own
  positions; they only affect how many drafts are accepted, never the output.)
- **Stored with the state it describes.** Each slot carries it (`Slot.RopeDelta`) through
  retention, donation to the next turn and pooling; a shared-prefix checkpoint and its
  clone copy it, and the checkpoint file format is **version 2** or later
  (`StandardDecoderModel.Checkpoints.cs`), which writes it. A file without it is not
  read as a checkpoint of this format: the engine prefills the prefix and saves it
  again.

Before this, decode, speculative verify and every scalar path rotated at the KV index
itself. Two things followed:

- **Single requests.** The reply to an image was generated at positions the model was
  not trained to see after that image: past the prompt, each token sat further along
  than the reference position by the image's token count minus max(H, W) (a 1253x836
  test picture: about a thousand positions). **Outputs after an image change** with this
  fix: they are now what a correct Qwen-VL implementation produces. Measured on the Mac
  (Metal, Qwen3.5-9B-Q8_0, greedy, 96 tokens), the image turn's reply before (584f8f71,
  the same decode as 6db6dbf6) and after:
  - OpenAI, image on turn 1: `...sitting gracefully against a futuristic, glowing
    background filled with floating cubes and digital particles.` became `...sitting
    gracefully amidst a futuristic, glowing digital landscape filled with floating cubes
    and light trails.`
  - Web UI, image on turn 3: `...amidst a futuristic digital environment.` became
    `...amidst a futuristic digital landscape.`
  - OpenAI, image on turn 3: `This digital artwork features an anime-style woman...`
    became `This image features an anime-style illustration of a young woman...`
  - Web UI, image on turn 1: unchanged over 96 tokens.
- **Reuse.** Preserving the per-sequence rotary delta lets a follow-up continue an
  exact cached endpoint past an identical image or video span. Radix keys check
  media identity and span boundaries as well as tokens, so changed media cannot
  claim that conversation's state. Another conversation copies it only where
  conversations share their prompts (`--prefix-cache-isolation shared`, the
  server's default). GDN state still cannot rewind, so a shorter partial match
  must prefill.

**Validation.**

- `Qwen35MRopeReferencePositionTests` compares the prompt layout, the delta, the
  model's own chunked-prefill and decode positions, and a follow-up turn laid out from
  scratch, against a fixture generated from SGLang's `get_rope_index(model_type="qwen3_5")`
  and its decode rule (`eng/validation/qwen35_mrope_reference`, SGLang 2733afe5) for one
  image, two images, tall and wide grids, a two-pair video and plain text. With decode
  at the KV index (the old rule) 10 of its 26 cases fail.
- `Qwen35ImageFollowUpExactnessTests` (model-gated, `TS_TEST_MODEL_DIR`) runs a
  conversation text -> image -> text -> text on Qwen3.5-9B-Q8_0. In the engine, turns
  3 and 4 must reuse the previous turn past the image, and every turn's greedy tokens
  are compared with a cold engine's, also with a text conversation decoding beside it
  (slots batched in one step). On the model directly, a turn
  built by decoding the previous reply and prefilling the new suffix is compared with a
  cold prefill of the whole prompt, logits step by step for 24 steps, and the same
  comparison runs on a text-only conversation as a control. A checkpoint taken after
  the image survives export, import and clone with bit-identical decode logits, and a
  version-1 file is refused. With the delta disabled the test fails: on Metal the
  image conversation's worst logit difference rises from 0.024 to 3.24 while the text
  control stays at 0.010, and on CUDA from 2.39 to 8.11 (8.8x its 0.92 control) with a
  turn-4 token change that is not a tie (on an earlier revision of the test it failed on turn 3's
  tokens: `...there is no roof visible. The scene depicts...` reused vs `...features...`
  cold).
  The measurements below used a real photo (`TS_TEST_QWEN35_IMAGE`). Without one the
  test draws a synthetic picture: 448x336 for the direct comparisons and 896x672 for the
  concurrent case (the radix tree retains a finished request from 32 tokens,
  `MinRetainTokens`).

**Logit tolerance.** Reuse and cold are not bit-identical: the reused turn's reply rows
were written by the decode graph and the cold turn's by the prefill graph (different
attention and matmul kernels, quantized-activation matmuls on CUDA, NeoX vs interleaved
M-RoPE on equal axes). The test therefore checks three things:

- the worst max |dlogit| over the vocabulary stays under the backend's tolerance
  (`TS_TEST_QWEN35_LOGIT_TOLERANCE`; default 0.1 on Metal, 3.0 elsewhere);
- it is at most 4x the text-only control's (`TS_TEST_QWEN35_CONTROL_RATIO`): the image
  may amplify the kernel difference through its longer context, but must add no error
  of its own;
- greedy tokens are identical, except at a step where the cold run's top-2 margin is
  smaller than the logit difference measured there - a tie the two kernels may break
  either way.

Measured (24 steps, turns 2-4):

| Backend | Image conversation worst \|dlogit\| | Text control | Ratio | Token differences | Checkpoint round trip |
|---|---|---|---|---|---|
| Metal (M-series, Qwen3.5-9B-Q8_0) | 0.024 | 0.010 | 2.3x | none | 0.0 |
| CUDA (A40, Qwen3.5-9B-Q8_0, mmproj F16) | 2.39 | 0.92 | 2.6x | turn 3 step 0 (margin 0.034 < 0.47) and turn 4 step 1 (margin 0.13 < 0.29): ties | 0.0 |

On CUDA the decode and prefill kernels differ by up to about one logit even for a
text-only conversation, so over 24 greedy tokens a low-margin token can flip between a
reused and a cold turn with or without images.

The concurrent test (slots batched in one step) applies the same tie rule. At the first step
where a request's tokens differ from its cold engine run it captures the cold logits (the
same prompt prefilled cold straight on the model, which must have decoded the same tokens
up to that step) and accepts the difference only when their top-2 margin is below the
backend's logit tolerance; the rest of that request is then not compared. Its text-only
control opens with a system prompt longer than one block (a 346-token first turn): with
the one-line prompt every text turn was shorter than a block, so under the legacy path
no turn was retained, and
the control reused nothing. It must now reuse everything the previous turn left.
Measured 2026-09-17:

| Backend | Picture | Text turns 2-4 reused | Token differences |
|---|---|---|---|
| Metal (Qwen3.5-9B-Q8_0, mmproj BF16) | built-in 896x672 | 367 / 411 / 446 | none |
| Metal | real photo | 367 / 411 / 446 | none |
| CUDA (A40, Qwen3.5-9B-Q8_0, mmproj F16) | built-in 896x672 | 366 / 410 / 445 | image turn 3 step 0 (margin 0.23), image turn 4 step 5 (0.017), text turn 3 step 0 (0.041): ties |
| CUDA | real photo | 366 / 410 / 445 | text turn 3 step 0 (margin 0.041): tie |

Before the tie rule the CUDA built-in-picture run failed on its image turn 3 step 0.

**Through the server** (the Phase 0 IMG probe: Web UI and OpenAI conversations with the
image on turn 1 or turn 3, plus text controls; Metal, Qwen3.5-9B-Q8_0, greedy, 96 tokens
per turn), every turn after an image now continues the cache:

| Scenario | Turns after the image | Reused before (clamp) | Reused now | TTFT (Web UI) / wall (OpenAI) before | now |
|---|---|---|---|---|---|
| Web UI, image on turn 1 | 2, 3, 4 | 0, 0, 0 | 1,099 / 1,187 / 1,286 (98.0-98.2%) | 1.00 / 1.10 / 1.18 s | 0.13 / 0.13 / 0.13 s |
| Web UI, image on turn 3 | 4 | 0 | 1,340 (98.2%) | 1.20 s | 0.13 s |
| OpenAI, image on turn 1 | 2, 3, 4 | 0, 0, 0 | 1,099 / 1,188 / 1,286 (97.9-98.2%) | 3.67 / 3.64 / 3.31 s | 2.20 / 2.39 / 1.41 s |
| OpenAI, image on turn 3 | 4 | 0 | 1,301 (98.1%) | 2.18 s | 0.94 s |

All 24 replies of that run equal a run of the same build with prompt reuse off
(`TS_SCHED_PREFIX_CACHE=0`), the image was encoded once, and the text controls are
unchanged.

### 4.5 Vision encoder (`QwenVLVisionTower`)

A SigLIP-style ViT with:

- Conv-style patch embedding as one product over im2col rows: an image takes the sum of the two temporal kernel
  slices, a video frame pair the two slices side by side over its two frames.
- The learned position grid, bilinearly resampled to the image's patch grid, and 2D RoPE (ggml's vision rope,
  rows then columns).
- LayerNorm + multi-head attention + residual + LayerNorm + GELU MLP + residual blocks.
- Spatial patch merging (`SpatialMergeSize × SpatialMergeSize` neighbours into one merged token). The patches are
  kept in merge-group order, so the merge is a reshape.
- A projector (post-LayerNorm, then Linear + GELU + Linear) to the LM hidden dim.

The tower is one graph program (`NetworkGraph`) on the unified runtime's executors: GGML (cpu, metal, cuda, vulkan),
MLX, direct CUDA and the managed CPU executor all run the same program. Its precision is chosen per backend:

| Backend | Weights and products | Attention |
|---|---|---|
| `ggml_cuda` | F16 weights (a BF16 projector converted at load); each linear is TensorSharp's `tsg_linear_f16` (cuBLASLt, F16 operands, F32 accumulation, bias / tanh GELU / residual in the epilogue) | TensorSharp's tensor-core vision attention (64- and 72-wide heads, F32 softmax and accumulation) |
| `cuda` | F32 weights on cuBLAS's half-operand GEMMs (`32F_FAST_16F`: the operands rounded to half inside the GEMM, no conversion pass), as the legacy tower held them; layer norms on the executor's norm kernel, rotary tables kept across images | `TryVisionAttention` (tensor cores) |
| `ggml_metal` | F16 weights (ggml-metal rounds the activations to F16) | flash attention with F16 K/V |
| `mlx` | F16 weights (a BF16 projector converted at load: as fast, and nearer the F32 tower) | MLX's fused attention |
| `ggml_cpu` | F32 weights (ggml-cpu would round the activations to F16 for F16 weights) | flash attention |
| `ggml_vulkan` | F32 weights | scores and softmax as products, a query chunk at a time |
| `cpu` | F32 weights, packed GEMM | TensorSharp's CPU attention |

An image of more than 16,384 patches runs as up to four programs over block ranges, and the GPU lock is yielded
between them so a long encode does not stall decoding. Qwen3-VL's DeepStack taps (blocks 8, 16 and 24) come out of
the same program, beside the main rows. The Qwen-Image-2.1 conditioner takes them as separate outputs.

Against the legacy `Qwen35VisionEncoder` it replaced (1,024 × 1,024 image, 4,096 patches; median of 3 on the M5 Pro, 5
on the A40; 2026-12-12, ggml `bb877c0c`):

| Tower | Backend | Legacy | Graph program |
|---|---|---|---|
| Qwen3.5-0.8B | `ggml_metal` (M5 Pro) | 226 ms | 123 ms |
| Qwen3.5-9B | `ggml_metal` (M5 Pro) | 934 ms | 732 ms |
| Qwen3.5-9B | `mlx` (M5 Pro) | 1,286 ms | 667 ms |
| Qwen3.5-0.8B | `ggml_cuda` (A40) | 142 ms | 36 ms |
| Qwen3.5-9B | `ggml_cuda` (A40) | 131 ms | 123 ms |
| Qwen3.8-27B (BF16) | `ggml_cuda` (A40) | 131 ms | 121 ms |
| Qwen3.5-9B | `cuda` (A40) | 136 ms | 137 ms |
| Qwen3-VL-8B | `cuda` (A40) | 395 ms | 179 ms |

The projected rows stay at the legacy tower's distance from the managed F32 tower: about 3e-3 relative L2 on CUDA and
5e-2 on Metal, and 1.2-4.5 times closer on MLX. `TS_QWEN_VISION_DUMP=<dir>` writes each image's
projected rows (an int32 count, then float32 values) for `eng/validation/compare-vision-embeddings.py`.

### 4.6 Video (`video_url`)

The Qwen 3.5 / 3.6 / 3.8-27B projectors carry the tower's second temporal patch slice
(`v.patch_embd.weight.1`), so the `qwen35` chat protocol samples OpenAI `video_url` parts into timed frames
the way the Qwen3-VL processor does ([`QwenVideoFrames`](../../TensorSharp.Runtime/QwenVideoFrames.cs)):

- frames at most 0.575 s apart share one temporal patch (a frame pair through the two conv slices), and an
  odd last frame is paired with itself;
- each pair is a `<t seconds><|vision_start|><|video_pad|>...<|vision_end|>` block whose M-RoPE positions
  advance like an image's, so consecutive pairs carry increasing temporal coordinates;
- the clip is resized as a whole against the processor's 25,165,824-pixel budget (`SmartResizeVideo`);
- TensorSharp writes the sampled frame times as one line of text before the clip, which the Hugging Face
  processor does not.

`fps` / `max_frames` in the part (or `VIDEO_SAMPLE_FPS` / `VIDEO_MAX_FRAMES`) choose the frames; the
processor's own rate is 2 frames per second. The pairs of a clip are encoded together
(`QwenVLVisionTower.EncodeVideoPairs`): their frames are decoded in parallel and the tower's program stacks up to
`TS_QWEN_VISION_BATCH_PATCHES` (8,192) patches of pairs per run, with attention kept within each pair. Where OpenCvSharp's native library does not load (it is not shipped for every platform), frames
are read through the `ffmpeg` / `ffprobe` executables
([`FfmpegVideoDecoder`](../../TensorSharp.Models/Media/Desktop/FfmpegVideoDecoder.cs)).

Loading the projector encodes one small blank frame pair on a GPU backend (`WarmUp`, about 0.4 s), so
the first clip does not pay the tower's one-time device setup (about 10 s on CUDA beside the language model).
`TS_QWEN_VISION_WARMUP=0` skips it. Beside a language model that serves routed experts from the host (offloaded or
tiered expert layers, such as Qwen 3.8 Flash Next on a 48 GB Mac) the tower does not warm up, and its device copies
are dropped once a request's images and clips are encoded: kept resident, they took 1.4 GB from the memory the
experts are read through, and after a long prompt four concurrent Flash Next requests decoded 49 tok/s in all
instead of 67.

A clip sent again (an OpenAI client resends the whole data URI with every follow-up question) reuses the frames the
server already sampled from it: the last 16 clips are remembered by content, sampling and upload directory, and an
entry whose files a cleanup removed is sampled anew. That saved about a second of frame extraction per follow-up on
64-frame 1280 x 720 clips, and the tower's embedding cache then skips the encode as well.

Measured on one CUDA GPU (`ggml_cuda`) against vLLM 0.32, with three security-camera clips of 20-37 s at 2 frames
per second (64 frames, 11.9K-12.5K prompt tokens), one request at a time, temperature 0.7 / top_p 0.8 / top_k 20 and
thinking off:

| | Qwen3.6-35B-A3B UD-Q4_K_M | vLLM, NVIDIA NVFP4 | Qwen3.8-27B UD-IQ3_XXS | vLLM, NVFP4 + DFlash |
|---|---|---|---|---|
| First token, a clip not seen before | 7.2-8.4 s | 3.6-3.8 s | 17.5-20.4 s | 10.5-14.7 s |
| First token, another question about the same clip | 3.7-4.2 s | 1.9-2.6 s | 14.1-15.3 s | 7.5-8.1 s |
| Decode after the video prompt | 60-66 tok/s | 71-75 tok/s | 21 tok/s | 27-33 tok/s |

On 15 short questions about the clips, checked against answers written from the frames beforehand, TensorSharp
answered 12 right on Qwen3.6 and 13 on Qwen3.8, vLLM 13 on each.

## 5. Parameters and settings

| Key | Type | Meaning |
|---|---|---|
| `qwen35.ssm.inner_size` | uint32 | `headVDim * numVHeads` |
| `qwen35.ssm.state_size` | uint32 | `headKDim` |
| `qwen35.ssm.group_count` | uint32 | `numKHeads` |
| `qwen35.ssm.time_step_rank` | uint32 | `numVHeads` |
| `qwen35.ssm.conv_kernel` | uint32 | Conv1d kernel size |
| `qwen35.full_attention_interval` | uint32 | Every Nth layer is full attention (default 4) |
| `qwen35.rope.dimension_sections` | int32[] | MRoPE section boundaries (qwen3next) |
| `qwen35.rope.dimension_count` | uint32 | RoPE dim count |
| `qwen35.expert_count` | uint32 | Routed expert count (0 ⇒ dense FFN) |
| `qwen35.expert_used_count` | uint32 | TopK routed experts per token |
| `qwen35.expert_feed_forward_length` | uint32 | Routed expert FFN width |
| `qwen35.expert_shared_feed_forward_length` | uint32 | Shared expert FFN width (0 ⇒ no shared expert) |
| `qwen35.expert_weights_norm` | bool | Renormalize TopK weights to sum=1 |

## 6. Weight naming convention

```
# FullAttention layers (every Nth):
blk.{L}.attn_norm.weight
blk.{L}.attn_q.weight                      # [numHeads*headDim*2, hidden]  (Q+gate interleaved)
blk.{L}.attn_k.weight                      # [numKVHeads*headDim, hidden]
blk.{L}.attn_v.weight                      # [numKVHeads*headDim, hidden]
blk.{L}.attn_q_norm.weight
blk.{L}.attn_k_norm.weight
blk.{L}.attn_output.weight
blk.{L}.post_attention_norm.weight

# GatedDeltaNet layers:
blk.{L}.attn_norm.weight
blk.{L}.attn_qkv.weight                    # [qkDim*2 + vDim, hidden]
blk.{L}.attn_gate.weight                   # z gate [ssmDInner, hidden]
blk.{L}.ssm_beta.weight                    # [numVHeads, hidden]
blk.{L}.ssm_alpha.weight                   # [numVHeads, hidden]
blk.{L}.ssm_conv1d.weight                  # [qkvDim, convKernel]
blk.{L}.ssm_dt.bias                        # dt bias [numVHeads]
blk.{L}.ssm_a                              # a parameter [numVHeads]
blk.{L}.ssm_norm.weight                    # output RMSNorm
blk.{L}.ssm_out.weight                     # output projection
blk.{L}.post_attention_norm.weight

# Dense FFN (when ffn_gate_inp.weight is absent):
blk.{L}.ffn_gate_up.weight
blk.{L}.ffn_down.weight

# MoE FFN (qwen35moe / qwen3next):
blk.{L}.ffn_gate_inp.weight                # router [numExperts, hidden]
blk.{L}.ffn_gate_up_exps.{E}.weight        # fused expert gate+up
blk.{L}.ffn_down_exps.{E}.weight           # expert down
blk.{L}.ffn_gate_up_shexp.weight           # shared expert gate+up (optional)
blk.{L}.ffn_down_shexp.weight              # shared expert down (optional)
blk.{L}.ffn_gate_inp_shexp.weight          # shared expert gate (optional)

# Standard final pieces:
output_norm.weight
output.weight
```

At load the runtime fuses a full-attention layer's Q+K+V into one
`attn_qkv.weight` when all three GGUF tensors share a quantization type
(`TryFuseQkvWeights`), and dense FFN gate and up into `ffn_gate_up.weight`
(`FuseGateUpWeights`). Mixed-type importance-matrix/UD quant projections remain
separate, avoiding requantization and multi-gigabyte FP32 expansion. A
GatedDeltaNet layer's `attn_qkv`, `attn_gate`, `ssm_beta` and `ssm_alpha` are
packed into one `ssm_in_proj.weight` when the four share a type
(`Qwen35RuntimeModel.PrepareLoadedWeights`): decode rows take it as one
product, a prompt chunk takes the four.

## 7. TensorSharp implementation

Every load goes through [`Qwen35Architecture`](../../TensorSharp.Models/Models/Qwen35/Qwen35Architecture.cs):

| Load | Served by |
|---|---|
| every backend (`cpu`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`, `ggml_vulkan`, `mlx`, `cuda`), one device, `--tp`, `--layer-split`, their hybrid, a multi-node pipeline, host experts, dense NVFP4 checkpoints included | [`Qwen35RuntimeModel`](../../TensorSharp.Models/Models/Qwen35/Runtime/Qwen35RuntimeModel.cs) on the [shared decoder runtime](../design/unified-execution.md) |

The family's own model class (`Qwen35Model`, its fused whole-model GGML graphs, the slot-stable
arena, the persistent verify graphs and their native kernels) was removed in 2026-11; the runtime
serves every placement it served. The direct-CUDA engine that `--backend cuda` used for dense NVFP4
checkpoints on one GPU (`Qwen35CudaModel`, `Q35CudaEngine`) and its NInfer artifact route were
removed after it, so those checkpoints now run on the runtime too; see
[Direct-CUDA NVFP4 engine (removed)](#direct-cuda-nvfp4-engine-removed).

`Qwen35RuntimeModel` is the family's recipe on the runtime:

- **Gated attention.** `attn_q` emits `[q_h | gate_h]` per head; per-head Q/K RMSNorm runs before the
  partial NeoX rotary (M-RoPE sections after an image), and the attention output is multiplied by
  `sigmoid(gate)` before `attn_output`.
- **Gated DeltaNet as a recurrent mixer.** The in-projection (`attn_qkv`, `attn_gate`, `ssm_beta`,
  `ssm_alpha`) is packed into one product where the four share a quantized type; then `ssm_conv1d`,
  q/k L2 norms, the delta rule (`GatedDeltaNet`, ggml's `ggml_gated_delta_net` on the GGML backends,
  the runtime's own kernels on direct CUDA, MLX and the managed CPU), the gated RMSNorm with `silu(z)`
  and `ssm_out`. The conv window and the delta state live per sequence slot (and per rank under
  `--tp`).
- **FFN.** Dense SwiGLU with gate/up fused where their types match, or routed experts with a shared
  expert and its sigmoid gate.
- **Images.** [`QwenVLVisionTower`](../../TensorSharp.Models/Models/Qwen35/QwenVLVisionTower.cs)
  embeds the patches, the rows are injected at the image span, and the text positions after it
  follow the compressed M-RoPE delta ([`Qwen35RopePositions`](../../TensorSharp.Models/Models/Qwen35/Qwen35RopePositions.cs)).
- **Checkpoint variants.** Bonsai2's PRISM rotations run on the GGML backends (the graph builder
  rotates each rotated product's input; other backends and `--tp` refuse the load). NVFP4 sidecar
  scales multiply their projections, except on routed experts, which the runtime refuses.

Each step is lowered to one graph: a whole-forward GGML graph on the GGML backends (decode steps
replay the previous step's graph with new inputs), a program for the tensor executors on direct
CUDA, MLX and the managed CPU. The golden-logit fixtures in
[`Fixtures/Qwen35Legacy`](../../InferenceWeb.Tests/Fixtures/Qwen35Legacy/README.md) hold the
removed implementation's rows, and `Qwen35RuntimeTests` keeps the runtime within each backend's
rounding of them.

## 8. Prefill

A prompt chunk is one graph over every layer. Full-attention layers write their K/V rows by index
and attend causally (flash attention where the backend has a kernel for the head size); the
recurrent layers run the chunked delta rule over the chunk. Prompt chunks are 2,048 rows by default
(`TS_PREFILL_CHUNK`). A prompt with an image runs the vision encoder first and injects its rows.

## 9. Decode and backend notes

Decode is one graph a step for every running sequence together: each sequence's row reads its
own slot's K/V window and recurrent state. On the GGML backends the next step replays that graph
with the positions, write rows and masks rewritten in place. On ggml_metal a decode row's
recurrence updates its state in place.

### Direct-CUDA NVFP4 engine (removed)

Until 2026-11, `--backend cuda` ran a dense NVFP4 checkpoint on one GPU (no `--tp`, `--layer-split` or host experts)
on a direct engine of its own (`Qwen35CudaModel`, `Q35CudaEngine` and its `ts_q35_*` kernels), which also loaded
NInfer's NVFP4 artifact. The engine, its kernels, NInfer support and the engine's own environment variables are removed;
setting one of those variables now stops the server or CLI at startup. `--backend cuda` serves these checkpoints on
the shared runtime like every other load: its NVFP4 products run on the backend's FP4 kernels (`CudaFp4Kernels`,
block-scaled FP4 tensor cores in an sm_120a / sm_121a build). The kernel and end-to-end figures this section used to
list (RTX 5090, 2026-11) were measured on the removed engine and have not been repeated on the runtime.

One fix found on that route is shared and stays: chats admitted in one step on a cached prefix get their holders
bound and their prefixes injected first (`PrebindCachedPrefixPrefills` in the batch executor), so their suffixes share
one forward instead of each running on its own.

### MLX: UD quants and speculative decoding

Measured on an M5 Pro (48 GB), Qwen3.8-27B GGUF with the DFlash2 Q4_K_M drafter (`--spec-draft 7`),
a 2.3K-token prompt and 512-token answers; speculative numbers are the second request of one
process (kernels compiled).

- **Routed experts of the UD IQ2_XXS MoE quants.** Qwen3.6-35B-A3B UD-IQ2_XXS keeps its gate/up experts in IQ2_XXS and
  its down experts in IQ2_S (37 layers) and IQ3_S (3), and MLX had a batched routed-expert kernel for IQ2_XXS only: every
  decode layer read its router logits back to route on the host and ran its 8 down products one at a time. The batched
  kernels now cover all three formats (`MlxNative.IQuantMoeMatmulBatched`, the per-weight kernel's dot at the chosen
  expert's offset: each route's bits are its expert's own product), and the IQ2_XXS gate/up product fuses the SiLU on the
  same layout: decode 38.1 -> 86.0 tok/s (ggml_metal 86.9, llama.cpp 85.5), the 6-prompt quality set unchanged.
- **Low-bit types on the device.** Unsloth's UD-IQ3_XXS keeps 1.2 GB of its 10.9 GB in Q2_K, Q3_K,
  IQ2_XS, IQ1_S and IQ1_M, which had no MLX kernels and ran on the CPU managed-dequant path. They
  now have device kernels (`MlxLowBitQuantKernels.cs`, the dequant arithmetic of
  `ManagedQuantizedOps`): decode 1.8 -> 15.7 tok/s.
- **Prompt chunks.** The raw i-quants' 32+-row products dequantize the weight to F16 slices and run
  MLX's GEMM (`TS_MLX_IQ_DEQUANT_GEMM_MIN_ROWS`), as Q6_K and IQ4_XS do: the 2.3K-token prefill
  361 s -> 6.05 s (ggml_metal: 7.0 s).
- **Verify windows.** 2-31 rows take the few-row kernel (`TS_MLX_IQ_FEWROW_MAX_ROWS`), now laid
  out as ggml-metal's few-row MMA kernels: the simdgroups of a threadgroup split K, each lane
  decodes its 16 weights of a chunk once straight into simdgroup-matrix registers (F32), and the
  partial tiles are summed once at the end. The kernel it replaces staged 64 decoded columns in
  threadgroup memory with a barrier pair per 64 weights; even with a near-free decoder it took
  106 of an 8-row forward's 128 ms. An 8-row forward 128 -> 79 ms (ggml_metal 87), 2 rows
  159 -> 75, 16 rows 212 -> 151 (ggml_metal 153), 31 rows 383 -> 279; the verify window 155 ->
  92 ms (ggml_metal 88). IQ4_XS and Q6_K decode their 8 values with one scale read instead of
  value by value.
- **No re-forward after a rejection.** The verify keeps the recurrent state after every row and the
  accepted row's state is committed on the device, as the ggml verify's snapshots do; the
  pre-verify snapshot is a reference to the immutable MLX arrays instead of a host copy (6 ms ->
  0.1 ms a step). A rejection used to restore and forward the accepted prefix again: 135 ms each.
- **Drafter.** The DFlash2 block convolution runs on the device and the sliding-window mask is
  added, instead of reading coefficients, rows and scores back four to five times per layer: a
  draft 51 -> 32 ms.
- **Decode matvec.** The one-row kernel of the codebook i-quants and the low-bit types gave every
  weight row its own 256-thread threadgroup, which re-read the whole activation row (20 KB at
  K = 5,120) and ended in a barrier. It now has ggml-metal's mul_mv layout: two simdgroups of four
  weight rows each, a lane loading 32 activations once for all four rows. Plain decode
  15.7 -> 20.4 tok/s (49 ms a token), the rate of ggml_metal (20.6) and llama.cpp (20.5) on the file.
- **Short prompts and wider windows on the matrix units.** Past 8 rows that kernel is bound by
  its F32 simdgroup products (an 8-row forward is ~430 GFLOP), and from 32 rows the dequant GEMM
  wrote the whole weight as F16 on every call (~590 ms whatever the row count). On M5 the same K
  split now multiplies on the tensor API: each simdgroup decodes its chunk of 32 weight rows into
  a tile of its own and multiplies it against 16, 32 or 64 input rows (`TS_MLX_FEWROW_TENSOR`,
  9-1024 rows). A forward of 16 rows 151 -> 82 ms (ggml_metal 153), 32 rows 599 -> 104 (291),
  128 rows 723 -> 325 (363), 512 rows 1377 -> 1205 (1289); it ties the dequant GEMM at 1024 rows,
  which keeps the longer chunks.
- **Affine weights: the drafter.** Q4_K and Q8_0 load as MLX affine weights, which ran through MLX's
  `quantized_matmul`: at the drafter's 7-8 rows it read them at ~120 GB/s. They now take the same
  few-row kernels with an affine decoder (`TS_MLX_AFFINE_FEWROW_MAX_ROWS`, up to 128 rows with the
  tensor API): a DFlash2 draft 17.6 -> 13.4 ms (layers 11.0 -> 9.0, the 248K-row head 5.9 -> 3.7),
  and the verify window 92-96 -> 89 ms from the target's own Q4_K tensors.
- **Unrolled register arrays.** The first port of that layout took 225 ms for the 8-row forward:
  the loops over its accumulator and pointer arrays were not unrolled, so the arrays lived in
  thread memory. With every such loop unrolled (`clang loop unroll(full)`, ggml's `FOR_UNROLL`)
  it takes 79 ms. Tiling, by contrast, hardly matters on the M5 Pro (79-81 ms for every shape
  tried; eight weight tiles 85 ms).
- **Retained conversations on a 48 GB Mac.** Each retained conversation is sized for the whole
  context (about 2.5 GB at 32K), and sixteen of them took the server past 34 GB and into swap,
  where every scenario ran 3x slower. Retained state is now bounded by what macOS can give
  (see [the batching doc](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md)): the full benchmark
  below stayed at 18-23 GB.

Server, greedy, `--spec-draft 7 --spec-pmin 0`, MAX_CONTEXT 32768, two runs each (TTFT / decode):

| UD-IQ3_XXS + DFlash2 | ggml_metal | MLX before | MLX now |
|---|---:|---:|---:|
| Long generation (74-token prompt, 1,220 tokens) | 0.57-0.60 s / 30.1-31.3 tok/s | 1.27-1.43 s / 17.6-17.7 | 0.34-0.37 s / 31.0-31.6 |
| 4K-token prompt | 12.9 s / 35-52 | 10.6-10.7 s / 15-18 | 9.8-10.0 s / 39-41 |
| 16K-token prompt | 53.5 s / 33 | 43.1-43.3 s / 14-15 | 41.1 s / 29 |
| Multi-turn: first turn, then cached turns | 9.2-9.3 s, 0.32-0.59 s | 8.4-8.8 s, 0.56-0.67 s | 6.4-8.5 s, 0.12 s |
| Short chat | 0.57 s | 0.66-1.05 s | 0.21 s |

Plain decode is 46.8 ms a token on MLX against 48.4 on ggml_metal. Decode after a 16K-token prompt
(29 against 33 tok/s, over 56 tokens) is the one figure still behind.

## 10. Memory and KV cache strategy

- **Full-attention layers**: a K/V cache per slot, `[kv_heads, capacity, head_dim]`, in the
  `--kv-cache-dtype` type (`f32`, `f16`, `q8_0`, `q4_0`). A slot starts small and grows on demand
  up to the context length; idle retained slots give their device copies back before a step would
  run out of device memory. On `--backend cuda` the cache is `f16` (for weights below F32) unless
  `--kv-cache-dtype` names another. `q8_0` about halves it (34 of every 64 bytes): Qwen3.8-27B NVFP4 with its DFlash2 drafter
  serves a whole 130K-token agent turn on a 32 GB card with `q8_0`; its fresh 130K-token prefill
  takes 5% longer than at `f16`, and its verify steps take as long as at `f16` up to 69K tokens
  (RTX PRO 4500 Blackwell; see `docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md`).
- **Recurrent layers**: the conv window `(conv_kernel - 1) x qkv_dim` and the delta state
  `[v_heads, head_v_dim, head_k_dim]` per slot. A recurrent state cannot rewind, so a slot truncates
  only to its length or to zero.
- **File-mapped weights**: quantized tensors bind the GGUF mapping instead of a copy where the
  backend can read it (GGML CUDA, Metal, CPU, integrated GPUs).

## 11. Continuous batching and prefix reuse

Concurrent requests run on their own slots; a step batches every running request's rows (prompt
chunks of different lengths and decode rows together). The radix prefix cache reuses a finished
turn's retained slot for the next turn of the same conversation, and shared-prefix checkpoints (a
copy of the K/V rows and the recurrent state at a boundary) let a new request start from a common
prefix. Because the state cannot rewind, the automatic checkpoint of a prompt sits one token before
its end, so the same prompt can be served again. `Qwen35RuntimeTests` checks batched slots against
each request alone, concurrent requests through the engine in every placement, and checkpoint
clones and files continuing exactly.

## 12. Speculative decoding

The runtime verifies a window of drafted tokens in one forward and keeps the recurrent state after
every row of it, so a rejection commits the accepted row's state without re-forwarding (the GGML
graphs keep per-row snapshots; the per-op path keeps the window's inputs and replays the accepted
prefix). Drafters:

- **n-gram** (`--spec --spec-type ngram`), on every Qwen 3.5-family checkpoint.
- **NextN / MTP** (Qwen 3.6, Qwen 3.8 27B, `--spec`): the embedded NextN block loads as a draft layer
  on the last stage; an MTP head that ships as its own file loads with `--draft-model`.
- **DFlash / DFlash2** block drafters (Qwen 3.8): `--draft-model <drafter.gguf>`; the drafter reads
  the trunk's captured hidden rows.

Speculation runs on one device, under `--tp` (per-rank graphs) and across a multi-node pipeline (the
driver runs the last stage and drafts there). `--spec-draft` caps the drafts a step takes, and the
engine's governor parks speculation while it does not pay.

## 12a. Text LoRA adapters

`qwen35` and `qwen35moe` checkpoints (Qwen 3.5, 3.6 and 3.8) take text LoRA adapters (`--loras-dir`, `/v1/loras`, a
request's `lora`) on one device with the cpu, ggml_cpu, ggml_cuda or cuda backend, and refuse them under `--tp` or
`--layer-split`. The adapted weights:
- the full-attention layers' `attn_q` (the queries and their gates), `attn_k` and `attn_v` (fused into `attn_qkv` at
  load) and `attn_output`
- every dense FFN's `ffn_gate` and `ffn_up` (fused into `ffn_gate_up` at load) and `ffn_down`
- an untied LM head (`output`)

An adapter on a Gated DeltaNet layer's projections (its packed in-projection runs as row blocks), on the experts or on
anything else is refused with a 400 that names the modules. The deltas are applied inside the step's graph
(`AppliesTextLoraInGraphs`): a dense FFN that an adapter adapts runs as its products, not as the `SwigluFfn` region
whose kernel reads the weights itself. An adapter's decode steps run its own kept step again without a trace, as base
steps do, and the forward audit throws if a planned weight was skipped. Speculation is off for adapter steps, so an
adapter request decodes a token a step. This is validated on synthetic models against a merged-weights twin
(`TextLoraModelParityTests` on cpu, ggml_cuda and cuda, F32 and BF16 weights; `TextLoraPlanTests`), and Hugging Face's
OpenCode harness adapter for Qwen3.8-27B (rank 32 on the attention layers' q/k/v/o and every layer's gate/up/down) loads
on the NVFP4 checkpoint. Details: [design doc](../design/logprobs-lora-moe-runtime-features.md) §2.2.

## 13. Output parser and chat template

- `Qwen35OutputParser` inherits `ChatMlOutputParser`, so the wire format is
  identical: `<think> ... </think>` for chain-of-thought reasoning, and
  `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` for tool calls.
- Chat template uses the standard Qwen `<|im_start|>` / `<|im_end|>` rolling
  message format with the additional vision token `<|image_pad|>`.
- `ChatTemplate.ExpandImageTokens(inputTokens, imagePadId, tokenCounts)`
  expands each `<|image_pad|>` placeholder into the right number of placeholder
  tokens for the corresponding image, and the multimodal injector then writes
  the encoded embeddings into those positions before `Forward()`.
- **Thinking budget.** With thinking on, a reasoning block that reaches
  `TS_THINKING_BUDGET` (default 75% of `max_tokens` from 512 up) is closed and
  the answer follows inside `max_tokens`, in the server and in the interactive
  CLI. `</think>` is one trained token (248069), and ahead of it the host writes
  Qwen's published hand-over sentence ("Considering the limited time by the
  user, I have to give the solution based on the thinking directly now."), which
  shows at the end of the reasoning. Before 2026-09-29 the family had no closing
  token: such a turn was stopped with an EMPTY answer (`finish_reason`
  `thinking_budget`), and a bare `</think>` left Qwen3.5-9B reasoning on inside
  its answer. Qwen3.5-9B IQ4_XS on Metal, `max_tokens` 600, two concurrent
  three-turn conversations: 0/2 passed before (empty answers), 2/2 after.
- **Reasoning that ends without an answer** (issue #338). Qwen3.8-27B NVFP4
  under Aider ended 3 of 53 turns on a stop token in the middle of its
  reasoning: each had settled into a counting loop (`Need maybe tests expect
  to_string for 1:1533 -> 02:33. Good.`, then `1:1534`, for thousands of
  tokens), and an OpenAI client received an empty `stop`. Three changes, for
  every family with a trained closing token, whatever `TS_THINKING_BUDGET` is:
  - a stop token drawn while the reasoning is open closes it instead - the
    hand-over sentence, then `</think>` - and the model answers
    (`ThinkingTokenBudget.CloseOnStop`, applied where every token is drawn:
    host sampling, the device-argmax stash and each speculative verify row);
  - reasoning that repeats a templated line 32 times in a row (digit runs
    folded, up to a fifth of the line changed, so `twenty-nine` to `thirty`
    still repeats: `ReasoningLoopDetector`) is closed the same way. Templated
    lines in the answer are never touched;
  - a turn that still ends with reasoning and no answer (a family without a
    closing token) reports `thinking_budget`, which clients see as `length`.

  On Qwen3.8-27B UD-IQ3_XXS (Metal), the issue's loop primed into the
  reasoning was carried on by the model and closed after 32 generated lines,
  and the answer was right (`02:33`); a stand-in stop mid-reasoning was closed
  and answered `391` for 17 x 23.

## 13a. Multi-GPU placements

| Request | What runs |
|---|---|
| `--tp N` | per-rank graphs where the executor runs ranks (`ggml_cuda`, direct `cuda`): each rank its heads, its shard of every projection and its recurrent state; a rank owns a block of key heads and the value heads that read them, so only `ssm_out`'s and the FFN's partial sums are reduced. Elsewhere each rank's Gated DeltaNet block runs as one native graph (`TSGgml_Qwen35GdnLayerTP`) and the rest per op |
| `--layer-split P` | whole-layer stages, one graph per stage on its device |
| `--tp T --layer-split P` | stages of T ranks each |
| multi-node `--layer-split` | each node loads its stages (which may be `--tp` groups of their own size); speculation drafts on the driver |
| `--n-cpu-moe N` / `--cpu-moe` | the routed experts of those layers on the host |

Concurrent requests stay batched in every placement. `SharedRuntimeConformanceTests` and
`Qwen35RuntimeTests` check tensor parallelism, layer split and their hybrid against one device on
simulated devices; the GPU lanes run the same checks on two real devices.

## 14. Status against the removed implementation

Measured 2026-11-12, latest `main` (`032fdf24`, `Qwen35Model`) against the runtime, the same CLI
script on both (warm-up, then each prompt twice: "short" is 55 tokens, "4K" 3.6K tokens, 128
generated tokens, greedy), alternating builds. Prefill ms / decode tok/s:

| Placement | Model | `main` | runtime |
|---|---|---|---|
| ggml_vulkan, RTX A5000 | Qwen3.5-0.8B Q8_0, short | 39-41 / 271-278 | 45-47 / 323-327 |
| | 4K | 299-313 / 126-146 | 354-359 / 276-278 |
| | Qwen3.5-9B Q8_0, short | 152-222 / 61 | 175-198 / 62 |
| | 4K | 1,777-1,911 / 53-54 | 1,808-1,825 / 63 |
| `--tp 2` ggml_cuda, 2x A40 (host-staged transfers) | Qwen3.5-9B Q8_0, short | 105-108 / 94-95 | 112-114 / 85-86 |
| | 4K | 903-934 / 91 | 977-988 / 84 |
| | Qwen3.6-35B-A3B UD-Q4_K_M, short | 127-130 / 107-112 | 164-176 / 106-108 |
| | 4K | 950-979 / 105-106 | 900-917 / 104 |
| `--tp 2` direct cuda, 2x A40 | Qwen3.5-9B Q8_0, short | 351-376 / 23 | 239-310 / 43-45 |
| | 4K | 14,923-15,171 / 17-18 | 6,354-7,413 / 43-45 |
| direct cuda, RTX A5000 (not NVFP4) | Qwen3.5-0.8B Q8_0, short | 13 / 323-324 | 38-39 / 154-163 |
| | 4K | 363 / 298 | 686-687 / 158-187 |
| | Qwen3.5-9B Q8_0, short | 51 / 66 | 111-140 / 63 |
| | 4K | 1,431-1,436 / 65 | 2,007-2,019 / 63 |
| managed cpu, M5 Pro, 64 tokens | Qwen3.5-0.8B Q8_0, short | 311-367 / 105-108 | 290-300 / 73-75 |

The runtime's ggml_cuda, ggml_metal, ggml_cpu and MLX single-device numbers were measured when those
routes moved ([unified execution](../design/unified-execution.md)).

Re-measured 2026-11-13 against the same `main`, after these changes:
- direct-CUDA decode steps record as one CUDA graph;
- slots are sized in 256-cell steps, so ggml-cuda's grouped-query attention applies;
- a new slot's fresh recurrent states are not cleared page by page;
- the prompt-end checkpoint copies its rows on the device.

| Placement | Model | `main` | runtime |
|---|---|---|---|
| direct cuda, RTX 2000 Ada (not NVFP4) | Qwen3.5-0.8B Q8_0, short | 14 / 171 | 38-40 / 181 |
| | 4K | 591 / 164 | 696 / 164 |
| | Qwen3.5-9B Q8_0, short | 88 / 22.9 | 152-158 / 23.3 |
| | 4K | 2,816 / 22.6 | 2,975 / 23.0 |
| ggml_cuda, RTX A5000 | Qwen3.8-27B UD-IQ3_XXS, short | 391 / 36.0 | 152 / 36.3 |
| | 3.6K prompt + 512 tokens | 3,776-3,869 / 35.4-35.5 | 3,563-3,603 / 35.7-35.8 |
| ggml_vulkan, RTX A5000 | Qwen3.8-27B UD-IQ3_XXS, short | 460 / 25.5 | 330 / 26.5 |
| managed cpu, M5 Pro, 128 tokens | Qwen3.5-0.8B Q8_0, short | 404-466 / 111-114 | 296-358 / 89-92 |

Open gaps:

- **Direct CUDA prompts on small checkpoints**: `main` replays a captured prompt graph, while the runtime launches each
  kernel from the host (1,224 launches for the 0.8B's 61-row prompt). Every prompt also runs as two steps, because
  the prompt-tail checkpoint is taken one token before the end (one extra weight pass: 47 ms on the 9B). Decode is
  level or ahead.
- **Managed CPU**: decode about 20% behind on Qwen3.5-0.8B; the matmuls take the same time, and the remaining cost is
  the executor's per-node work. Prompts are faster.
- **`--tp 2` decode on Qwen3.5-9B**: 8-10% behind (the 35B MoE is level). The LM head runs whole on rank 0, while
  `main` splits it by vocabulary.
- **ggml_vulkan prompts on Qwen3.5-0.8B**: about 15% slower (decode is faster).

