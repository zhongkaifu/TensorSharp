# Gemma 4

[← back to model index](README.md) | [中文](gemma4_zh-cn.md)

| Property | Value |
|---|---|
| Provider | Google |
| GGUF architecture key | `gemma4` |
| Source class | [`Gemma4RuntimeModel`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.cs) on the shared decoder runtime (`StandardDecoderModel`; graph programs on every executor) |
| Vision encoder | [`Gemma4VisionTower`](../../TensorSharp.Models/Models/Gemma4/Gemma4VisionTower.cs) (SigLIP-style ViT, one graph program on every backend) |
| Audio encoder | [`Gemma4AudioEncoder`](../../TensorSharp.Models/Models/Gemma4/Gemma4AudioEncoder.cs) (USM-style chunked transformer) |
| Audio frontend | [`Gemma4AudioPreprocessor`](../../TensorSharp.Models/Models/Gemma4/Gemma4AudioPreprocessor.cs) (16 kHz mono → 128-bin log-mel) |
| Image processor | [`Gemma4ImageProcessor`](../../TensorSharp.Models/Models/Gemma4/Gemma4ImageProcessor.cs) |
| Example models | gemma-4-E4B (8B effective), gemma-4-12B, gemma-4-31B, gemma-4-26B-A4B (MoE) |
| Modalities | Text, image, video (frame stack), audio |
| Thinking mode | Yes (`<\|channel>thought ... <channel\|>`) |
| Tool calling | Yes (`<\|tool_call>call:name{...}<tool_call\|>`) |
| Batched / paged forward | The shared runtime's continuous batching: requests run in batched steps over their own slots (prompt chunks and decode rows together), with the prefix cache and checkpoints. See §10. |
| MTP speculative decoding | Optional — loads a separate `gemma4-assistant` EAGLE-style draft GGUF via `--draft-model` (`TS_SPEC_DRAFT_MODEL`); naming the file enables speculation by itself (an explicit `--no-spec` vetoes it). The flag works on **either host**: `TensorSharp.Cli` and `TensorSharp.Server` share [`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs). Runs on every graph executor. See §12. |
| Output parser | `Gemma4OutputParser` |

## Downloads

Verified GGUF pointers:

| Model | HF repo | Recommended file | mmproj (image / video / audio) | MTP draft |
|---|---|---|---|---|
| gemma-4-E4B-it | [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) | `gemma-4-E4B-it-Q8_0.gguf` (8.031 GB; also `gemma-4-E4B-it-Q4_0.gguf`, 4.588 GB) | `mmproj-gemma-4-E4B-it-Q8_0.gguf` (0.560 GB; same repo; alt: `mmproj-F16.gguf`, 0.990 GB, in [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)) | `gemma-4-E4B-it-assistant.Q8_0.gguf` (0.100 GB) from [AtomicChat/gemma-4-E4B-it-assistant-GGUF](https://huggingface.co/AtomicChat/gemma-4-E4B-it-assistant-GGUF) |
| gemma-4-12B-it (QAT) | [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) | `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` (6.716 GB) | `mmproj-BF16.gguf` (0.175 GB; same repo) | `mtp-gemma-4-12B-it.gguf` (0.254 GB; same repo root; quantized variants under `MTP/`) |
| gemma-4-26B-A4B-it (MoE, QAT) | [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (14.249 GB) | `mmproj-BF16.gguf` (1.195 GB; same repo) | `mtp-gemma-4-26B-A4B-it.gguf` (0.252 GB; same repo), or `gemma-4-26B-A4B-it-assistant.Q8_0.gguf` (0.462 GB) from [AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF](https://huggingface.co/AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF) |
| gemma-4-26B-A4B-it (MoE) | [ggml-org/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF) | `gemma-4-26B-A4B-it-Q4_K_M.gguf` (16.796 GB) or `gemma-4-26B-A4B-it-Q8_0.gguf` (26.860 GB) | `mmproj-gemma-4-26B-A4B-it-Q8_0.gguf` (0.806 GB) / `mmproj-gemma-4-26B-A4B-it-bf16.gguf` (1.195 GB) | same drafts as the QAT row |
| gemma-4-31B-it | [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) | `gemma-4-31B-it-Q4_K_M.gguf` (18.687 GB) or `gemma-4-31B-it-Q8_0.gguf` (32.636 GB) | `mmproj-gemma-4-31B-it-Q8_0.gguf` (0.810 GB) / `mmproj-gemma-4-31B-it-bf16.gguf` (1.201 GB) | — |

Hugging Face identifies every row above as derived from the matching Google
Gemma 4 base model. Some conversion cards do not declare a license; anonymous
download does not replace the upstream model terms, so review the linked base
model and conversion card before redistribution.

The MTP draft head ships as a separate `gemma4-assistant` GGUF whose backbone
dimension must equal the target's hidden size — always pair draft and target
from the same size (E4B draft ↔ E4B target, 12B ↔ 12B, 26B-A4B ↔ 26B-A4B).
A mismatched draft fails fast at server startup (§12.2).

Command-line download (one line per file; requires `pip install -U huggingface_hub`):

```bash
python -m pip install -U huggingface_hub
hf download ggml-org/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q8_0.gguf --local-dir models
hf download ggml-org/gemma-4-E4B-it-GGUF mmproj-gemma-4-E4B-it-Q8_0.gguf --local-dir models
hf download unsloth/gemma-4-12B-it-qat-GGUF gemma-4-12B-it-qat-UD-Q4_K_XL.gguf --local-dir models
hf download unsloth/gemma-4-12B-it-qat-GGUF mtp-gemma-4-12B-it.gguf --local-dir models
```

### Verified Gemma 4 E4B native GGML fast path

This is TensorSharp's verified quick-start lane. The E4B Q8_0 family/path
uses the public
[`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)
artifact, a normal native build, and a native GGML GPU backend. Verification is
at the E4B Q8_0 family/path level; it does not assert that a particular public
file checksum was the benchmark input. This copy/paste block is for
Linux + NVIDIA; platform-specific backend choices follow it. On a new machine,
install and verify the [.NET 11 SDK](../../DEVELOPMENT.md#install-the-net-11-sdk)
before running the build command; the runtime alone is not sufficient.

```bash
python -m pip install -U huggingface_hub
hf download ggml-org/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q8_0.gguf --local-dir models
TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON dotnet build TensorSharp.slnx -c Release -p:TensorSharpSkipMlxNative=true
printf '%s\n' 'Answer in one short sentence: what is TensorSharp?' > prompt.txt
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/gemma-4-E4B-it-Q8_0.gguf \
  --input prompt.txt --max-tokens 64 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/gemma-4-E4B-it-Q8_0.gguf \
  --backend ggml_cuda --max-tokens 128
```

Use `ggml_cuda` on Windows/Linux with NVIDIA, `ggml_metal` on Apple Silicon,
or `ggml_vulkan` on Windows/Linux with a Vulkan-capable AMD, Intel, or NVIDIA
GPU. The matching `mmproj-gemma-4-E4B-it-Q8_0.gguf` is optional for text-only
requests; download it from the same repository and pass `--mmproj` for image,
video, or audio input.

Every step runs as a whole-forward graph program on the backend's executor (§7, §8); decode steps of one width replay
as the previous step advanced.


Multimodal CLI one-shot (the text prompt comes from a file via `--input`; with
`--image` and no `--input` a default describe-the-image prompt is used; CLI
sampling defaults to greedy and `--max-tokens` defaults to 100):

```bash
dotnet run --project TensorSharp.Cli -c Release -- --model models/gemma-4-E4B-it-Q8_0.gguf \
  --mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf \
  --image photo.png --max-tokens 512 --backend ggml_cuda
```

With MTP speculative decoding. `--draft-model` is parsed by the
same [`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs)
on **both hosts**, so the spelling is identical on `TensorSharp.Cli` and
`TensorSharp.Server`. Naming the draft GGUF enables speculation by itself — no
`--spec` is needed beside it (an explicit `--no-spec` vetoes it). It must be on
the command line that *loads* the model — the draft GGUF is
attached to the target at startup, and a `--draft-model` that cannot be
activated is a fail-fast startup error rather than a silent fallback (§12.2):

```bash
# server
dotnet run --project TensorSharp.Server.Host -c Release -- --model models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  --backend ggml_cuda --draft-model models/mtp-gemma-4-12B-it.gguf

# CLI — speculation engages on --input, --input-jsonl, --multi-turn-jsonl and --interactive
dotnet run --project TensorSharp.Cli -c Release -- --model models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  --backend ggml_cuda --draft-model models/mtp-gemma-4-12B-it.gguf --input prompt.txt --max-tokens 512
```

Then open `http://localhost:5000` for the chat UI.

## 1. Origin and intent

Gemma 4 is the most feature-rich architecture currently supported by
TensorSharp. It pushes Google's Gemma line into:

- **Per-layer heterogeneity**: each layer can independently choose its
  attention pattern (SWA / global), its head dimension, its KV head count, and
  whether it shares KVs with an earlier "donor" layer.
- **Per-Layer Embedding (PLE)**: a per-layer side embedding pulled from a
  small `per_layer_token_embd.weight` table is mixed into the residual stream
  inside every block.
- **Mixture-of-Experts variants**: e.g. `gemma-4-26B-A4B`, where every block
  runs a dense MLP and a sparse MoE branch in parallel and adds them after
  separate post-norms.
- **True multimodality**: vision, video frame stacks, and audio all flow into
  the same residual stream.

The SWA mask and RoPE caches are precomputed across all layers in a forward
pass, the SWA cache is a circular buffer (so memory is
bounded regardless of context length), and the entire transformer can be
executed as a single fused GGML graph during decode.

## 2. Model architecture

```
                              tokens (int[])
                                   │
                              token_embd.weight × sqrt(hidden)
                                   │
                       [optional]  InjectVisionEmbeddings (image / video frames)
                       [optional]  InjectVisionEmbeddings (audio embeddings; same op)
                                   │
                       [if PLE]    ComputePLE(tokens, hidden) ──► perLayerInputs
                                   │
              ┌────── × NumLayers ─────────────────────────────────────┐
              │ HeadDim, KVHeads, attn pattern (SWA/global) per layer  │
              │  RMSNorm(attn_norm)                                     │
              │  QKV (fused or Q-only on KV-shared layers)              │
              │  per-head RMSNorm(Q,K) + unweighted RMSNorm(V)          │
              │  RoPE (NeoX local OR global+proportional/partial)       │
              │  Attention (SWA window OR full causal)                  │
              │  attn_output ─► RMSNorm(post_attn_norm) + residual      │
              │                                                         │
              │  if MoE layer:                                          │
              │     RMSNorm(ffn_norm)  ─► GeGLU(dense MLP) ─► PostNorm1 │
              │     RMSNorm(pre_ffw_norm_2) ─► MoE(route+experts)       │
              │                              ─► PostNorm2               │
              │     residual += PostNorm(PostNorm1 + PostNorm2)         │
              │  else:                                                  │
              │     RMSNorm(ffn_norm) ─► GeGLU ─► RMSNorm(post_ffw)     │
              │     residual += branch                                  │
              │                                                         │
              │  if PLE:                                                │
              │     residual += proj(GELU(inp_gate(hidden)) * pleInput) │
              │                                                         │
              │  hidden *= layer_output_scale[layer]                    │
              └─────────────────────────────────────────────────────────┘
                                   │
                              RMSNorm(output_norm)
                                   │
                              LM head (output.weight or tied)
                                   │
                              [optional] tanh-softcap
                                   │
                                   ▼
                                logits
```

## 3. Forward graph

### 3.1 Per-layer (dense)

```
hidden ─► RMSNorm(attn_norm)
       ─► QKV matmul (fused weight) ─► split into Q [seq, qDim],
                                              K [seq, kvDim],
                                              V [seq, kvDim]
       ─► per-head RMSNorm(Q) * attn_q_norm.weight
       ─► per-head RMSNorm(K) * attn_k_norm.weight
       ─► unweighted RMSNorm(V)                       // V-norm: weight ≡ 1
       ─► RoPE(Q, K, freqs[layer])
            • local layers: standard NeoX RoPE on full headDim
            • global layers: NeoX RoPE on the first _partialRotaryDims dims
              with proportional frequency factors from rope_freqs.weight
       ─► Q ← Q * (1/sqrt(headDim))
       ─► append (K, V) to per-layer cache (circular for SWA)
       ─► attention(Q, K_cache, V_cache,
                    window = slidingWindow if SWA else totalSeq)
       ─► attn_output matmul → o
       ─► RMSNorm(post_attn_norm)
       ─► residual = hidden + o
       ─► h2 = RMSNorm(ffn_norm) on residual
       ─► ffn_gate_up matmul → [gate ‖ up]
       ─► g = GELU(gate)
       ─► h3 = ffn_down × (g * up)
       ─► RMSNorm(post_ffw_norm)
       ─► residual += h3
       ─► (PLE branch — see § 4.4)
       ─► hidden = residual * layer_output_scale[layer]
```

### 3.2 Per-layer (MoE)

```
... attention block as above ...

# Dense MLP branch
b1 = RMSNorm(ffn_norm) on residual
b1 = GeGLU(b1) using ffn_gate_up.weight + ffn_down.weight
b1 = RMSNorm(post_ffw_norm_1) on b1

# MoE branch
b2 = RMSNorm(pre_ffw_norm_2) on residual
logits = ffn_gate_inp.weight × b2
logits = unweighted_RMSNorm(logits) * ffn_gate_inp.scale   # learned scale
weights, idx = topK(softmax(logits), _numExpertsUsed)
b2 = weighted_sum_experts(SwiGLU on b2 using ffn_gate_up_exps[idx] +
                          ffn_down_exps[idx])
b2 = RMSNorm(post_ffw_norm_2) on b2

# combine
combined = RMSNorm(post_ffw_norm)(b1 + b2)
residual += combined
```

### 3.3 Decode vs prefill

Both are the same graph program at different widths (§8): a prompt chunk attends the cached prefix and its own rows, a
decode row the padded cache window under a causal (or band) mask, and media soft tokens attend under the checkpoint's
masks (§4.9, "How image rows attend").

## 4. Components in detail

### 4.1 Per-layer heterogeneity

- `_slidingWindowPattern[layer]` from
  `gemma4.attention.sliding_window_pattern`. `IsLocalLayer(layer)` returns
  this entry. `true` ⇒ SWA layer; `false` ⇒ full causal layer.
- `_localHeadDim` from `gemma4.attention.key_length_swa` (default 256),
  `_globalHeadDim` from `gemma4.attention.key_length` (default 512).
  `HeadDimForLayer(layer)` selects which one to use.
- `_numGlobalKVHeads` from `gemma4.attention.global_head_count_kv`. Local
  layers use `Config.NumKVHeads`. `KVHeadsForLayer(layer)` resolves the
  count.
- `DetectHeadDimsFromWeights()` rebinds the head dims when the GGUF metadata
  contradicts the actual attention weight shapes.

### 4.2 KV sharing

The last `_sharedKVLayers` layers (from
`gemma4.attention.shared_kv_layers`) reuse another layer's KV cache. The
mapping is built by `BuildKVDonorMap()`; shared layers project only Q and skip
K/V matmuls and cache writes. The shared cache implementation:

- `_kvCacheK[shared] = _kvCacheK[donor]` (alias).
- During chunked prefill, the donor's freshly-computed K and V are stashed in
  `_prefillSWAKV` so KV-shared SWA layers can attend to the *full* chunk's K/V
  rather than the partial rolling cache.

### 4.3 Per-Layer Embedding (PLE)

When `gemma4.embedding_length_per_layer_input > 0`:

```
perLayerEmbeddings = lookup(per_layer_token_embd.weight, tokens)
perLayerEmbeddings = RMSNorm(per_layer_proj_norm.weight) on perLayerEmbeddings
perLayerEmbeddings = perLayerEmbeddings × per_layer_model_proj.weight^T

# inside each layer:
ple = GELU(inp_gate.weight × hidden) * extract_layer_slice(perLayerInputs, l)
ple = proj.weight × ple
ple = RMSNorm(post_norm.weight) on ple
residual += ple
```

`ComputePLE()` runs the full PLE pipeline once per forward pass and returns
`[seqLen, NumLayers * pleDim]` so each layer can `Narrow` out its slice.

### 4.4 RoPE flavors

- **Local layers**: standard NeoX RoPE on the full headDim, base
  `_ropeLocalBase` (from `gemma4.rope.freq_base_swa` or
  `gemma4.rope.local.freq_base`, default 10000). Implemented as
  `ApplyNeoXRoPEDecode` / `ApplyNeoXRoPEPrefill` with vectorized cos/sin
  tables.
- **Global layers**: partial NeoX RoPE applied to the first
  `_partialRotaryDims` dims of the headDim (the rest passes through). The
  frequency vector is the standard NeoX schedule scaled by per-frequency
  factors loaded from `rope_freqs.weight`. The full cos/sin lookup table is
  cached across global layers in `_neoXRopeCos` / `_neoXRopeSin`, eliminating
  ~35M `MathF.Cos`/`MathF.Sin` calls per chunk.

### 4.5 V-norm

After the V projection, `ApplyUnweightedRMSNorm()` runs RMSNorm with an
all-ones weight tensor (`_onesForVNorm`) on each value vector. This is unique
to Gemma 4 in TensorSharp's matrix.

### 4.6 MoE

`HasMoE(layer)` is true when `blk.{L}.ffn_gate_inp.weight` exists. The MoE
branch:

1. RMSNorm(pre_ffw_norm_2) on residual.
2. Router matmul → unweighted RMSNorm → multiply by learned scale
   `ffn_gate_inp.scale`.
3. softmax → TopK(`_numExpertsUsed`).
4. For each selected expert: SwiGLU(`ffn_gate_up_exps.{e}.weight`,
   `ffn_down_exps.{e}.weight`) followed by weighted accumulation.
5. RMSNorm(post_ffw_norm_2).

The dense and MoE branches are then summed and passed through
`post_ffw_norm`.

### 4.7 Per-layer output scaling

`_layerScalars[layer]` is loaded from `blk.{L}.layer_output_scale.weight`
(scalar `[1]`). Each layer's hidden output is multiplied by this scalar before
returning to the next layer.

### 4.8 Logit softcap

Uses `tanh(logits / cap) * cap` when
`gemma4.final_logit_softcapping > 0`.

### 4.9 Vision pipeline (images and video frames)

`Gemma4VisionTower` is a SigLIP-style ViT with 2D position embeddings, a
gated GELU-tanh MLP (`gelu_pytorch_tanh`, as the vision config declares; earlier
builds used QuickGELU), and a pooled projection to the LM hidden dim: an unweighted
RMSNorm over the vision hidden size (`embedding_pre_projection_norm`) followed
by the linear projector. Earlier builds normalized after the projection
instead; the order now matches upstream `Gemma4MultimodalEmbedder`.

The tower is one graph program, run by the backend's graph executor: GGML (cpu,
metal, cuda, vulkan), MLX, direct CUDA and the managed `cpu` executor. Direct CUDA
runs it on the device; earlier builds moved it to the CPU there. A quantized
projector's weights are held as F32, as the per-op tower held them, so no executor
rounds the activations to 8 bits. The QAT activation clamps of Gemma 4's projectors
are graph clamps around each linear. The axial 2-D rotary is one VISION-mode rotary:
the loader swaps the middle two quarters of every q and k head (their weight rows and
norm weights), which leaves the attention scores unchanged and puts the column and
row pairs where that rotary turns them. On the `ggml_cpu` backend the GELU runs a
TensorSharp kernel in F32, where ggml-cpu's looks the activation up in an F16 table.

Each backend's arithmetic was chosen against independent references (numpy
transcriptions of each tower; a 768x768 receipt, 2,304 patches), so that it is at
least as accurate as the per-op tower in less time:

- `ggml_cuda` multiplies in F32 (TensorSharp's exact F32 product; ggml-cuda
  multiplies F32 weights at TF32) and runs the attention as two exact F32 products
  around the softmax (ggml-cuda's flash attention rounds the queries and the
  probabilities to F16, and its kernel for 72-wide heads accumulates in F16).
- Direct CUDA runs its F32 vision attention kernel (K and V streamed through shared
  memory), where its generic attention materialized every head's scores.
- MLX on an M5 truncates the operands of F32 products to TF32. The tower holds its
  product weights at their nearest TF32 values and rounds each product's input to
  its nearest TF32 value first, which removes the truncation's bias toward zero.
- `ggml_metal` keeps F16 keys and values in its flash attention, as the per-op
  tower's Metal block did.
- EmbeddingGemma 2 builds the tower with F32 products and an F32 attention on every
  backend. On MLX those run on its F32 SIMD kernels: a quantized weight with one
  more zero group a row, a float weight as three TF32-exact GEMMs, and the
  attention's heads padded to a width MLX's F32 attention takes.

| Tower, backend (machine) | Per-op tower | Graph tower |
|---|---|---|
| E4B Q8_0, `ggml_cuda` (A40) | 209 ms, 7.4e-4 | 119 ms, 3.1e-6 |
| E4B Q8_0, `cuda` (A40) | 2,254 ms, 1.5e-6 | 97 ms, 3.9e-6 |
| 26B, `ggml_cuda` (A40) | 547 ms, 1.9e-3 | 271 ms, 6.7e-6 |
| 26B, `cuda` (A40) | 667 ms, 5.1e-6 | 245 ms, 1.0e-5 |
| E4B Q8_0, `ggml_metal` (M5 Pro) | 132 ms, 9.2e-4 | 101 ms, 1.1e-3 |
| E4B Q8_0, `mlx` (M5 Pro) | 546 ms, 1.8e-3 | 102 ms, 1.0e-3 |
| 26B, `ggml_metal` (M5 Pro) | 417 ms, 3.0e-3 | 351 ms, 3.1e-3 |
| 26B, `mlx` (M5 Pro) | 477 ms, 2.2e-3 | 311 ms, 1.9e-3 |
| 26B, `cpu` (M5 Pro) | 6,519 ms, 8.8e-6 | 4,305 ms, 9.9e-6 |
| 12B (`gemma4uv`), `ggml_cuda` (A40) | 400 ms, 1.1e-4 | 8.7 ms, 7.3e-7 |
| EmbeddingGemma 2, `ggml_cuda` (A40) | 109 ms, 2.5e-4 | 105 ms, 4.6e-6 |
| EmbeddingGemma 2, `cuda` (A40) | 105 ms, 4.0e-6 | 91 ms, 4.0e-6 |
| EmbeddingGemma 2, `mlx` (M5 Pro) | 199 ms, 1.9e-4 | 200 ms, 2.7e-6 |

Each cell is the median encode time and the relative L2 distance from the reference.
`ggml_cpu` matches the per-op tower's time to within 1% at the same distance from
the reference (2e-6 to 8e-6). On Metal the graph tower's distance moves within 15%
of the per-op tower's either way: both multiply through ggml-metal's F16-staged
matrix kernels. Server answers at temperature 0 were the same on Gemma 4 E4B and 12B
on `ggml_metal`, `mlx`, `ggml_cuda` and `cuda`, with a lower time to first token.

The tower loads from an mmproj GGUF or, through the same `--mmproj` option,
from a HuggingFace `.safetensors` shard that holds it under
`model.encoder.vision_tower.*` with the projector
`model.encoder.embed_vision.embedding_projection.weight`
([`Gemma4VisionTower.Load.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4VisionTower.Load.cs)).
Geometry comes from the tensor shapes; the pooling factor and RMSNorm epsilon
come from a `config.json` beside the shard when its `vision_config` matches the
tower's width, otherwise from the Gemma 4 defaults with a one-time warning.
This path exists for checkpoints published without an mmproj
([DiffusionGemma](diffusiongemma.md) is the case it was written for). A shard
carries no audio tower, so audio input still needs an mmproj GGUF. Video frames
are extracted from MP4 inputs using time-based sampling (one frame per second by
default via OpenCV, configurable with `VIDEO_SAMPLE_FPS`; `VIDEO_MAX_FRAMES` adds
an optional upper bound) and each frame is encoded independently; the resulting
embeddings are concatenated and injected at successive `<|image>` markers.

Still images are sized by projector type. A `gemma4v` (SigLIP) tower, such as
E4B's or DiffusionGemma's, gets the reference `Gemma4ImageProcessor` sizing: the
image is scaled up or down to the largest canvas within the 280-soft-token budget
whose sides are multiples of 48 px (patch 16 x pooling 3), then resized with an
antialiased bicubic filter and stretched to fill, with no letterbox. Earlier
builds used a letterboxing port of llama.cpp's smart resize that padded the
picture with black bars, so together with the activation and norm fixes above,
image answers on these towers change after upgrading. The resized pixels are
checked against a numpy transcription of the reference (`Gemma4VisionOracleTests`,
which needs a local fixture directory and is skipped without one). The 12B's
`gemma4uv` unified embedder, a block-less path (one large-patch conv, LayerNorms,
learned 2D positions, an RMSNorm and a linear projection) rather than the SigLIP
stack above, keeps the older letterboxed sizing it was validated on. Video frames
use a fixed 70-soft-token budget with that older sizing.

#### How image rows attend

The towers' rows replace their placeholders in the prompt. What they read in the language model follows the
checkpoint. The publisher's implementation (transformers `modeling_gemma4.py`: `Gemma4Model.forward` and
`create_masks_for_vision_model`) reads `text_config.use_bidirectional_attention`:

| Checkpoints | Published value | Reference masks | TensorSharp |
|---|---|---|---|
| E2B, E4B | `null` | causal on every layer, as text | the same |
| 12B, 26B-A4B, 31B | `"vision"` | sliding-window layers: a row also reads the later rows of its own image, inside the window; full-attention layers: causal | every media row of a prompt step reads every other one, on every layer; a media prompt's steps lie on a fixed 512-row grid (not the reference's masks) |

In the reference an image, or a video frame, is one block: the soft tokens between its begin and end markers. Blocks
never read each other's later rows, audio rows are causal, and the rows generated after the prompt are causal. A GGUF
does not carry the key. The published configs give `null` to exactly the two checkpoints with per-layer input embeddings
(`hidden_size_per_layer_input` 256) and `"vision"` to the three without, so TensorSharp reads
`gemma4.embedding_length_per_layer_input` (llama.cpp tells the same two checkpoints by their projector's width). The load
line names the masks in use: `image rows attend causally` or `image rows attend every media row of their prompt step
on every layer (a media prompt's steps lie on a fixed grid of positions)`.

E2B and E4B attended under the second row's masks until this was measured against the reference. On 42 program-scored
picture, frame-sequence, audio and video questions in 3 variants each (126 answers; M5 Pro, `ggml_metal`, greedy,
`gemma-4-E4B-it-Q8_0.gguf` with its BF16 projector, llama.cpp b13665 on the same two files):

| Gemma 4 E4B | Earlier masks | Causal (the reference) | llama.cpp b13665 |
|---|---|---|---|
| All 126 answers | 109 | 117 | 118 |
| Charts (15), counting (6), frame sequences (9) | 12, 1, 3 | 15, 5, 5 | 15, 5, 6 |
| Time to first token of an image request, median of 114 | 0.254 s | 0.253 s | 0.243 s |

With causal masks every still-image answer is llama.cpp's answer, the wrong ones included; the one frame-sequence
answer that still differs has 256 soft tokens a frame here (the reference processor's sizing) against llama.cpp's 121.
A prefix cache written by a build that used the earlier masks on E2B or E4B is not reused.

The 12B, 26B-A4B and 31B keep the masks they had. The reference's masks are implemented and tested for them (they are
DiffusionGemma's), and were measured on the same questions without audio (120 answers; QAT UD-Q4_K_XL files):

| Masks | 12B | 26B-A4B |
|---|---|---|
| TensorSharp's (every media row, every layer) | 113 | 118 |
| The reference's (each image, sliding-window layers) | 116 | 112 |
| Causal | 36 | 112 |
| llama.cpp b13665 (the reference's) | 113 | 111 |

The 12B's rows must read their image: its tower is an embedder, and the language model does the rest. On the 26B-A4B
the reference's masks give llama.cpp's answers and lose six answers of TensorSharp's, five of them about a sequence of
frames.

Under these masks, which rows read each other is part of an answer, so it must not depend on what else the server does.
The prompt fixes it: the media rows of one 512-row window of its positions read each other. A prefill step never ends
between them, and the prefix cache shares a picture's rows only between prompts that hold the same media to the end of
the window, as
[prompts with media](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#prompts-with-media-steps-end-outside-the-rows-a-model-reads-together)
describes for every model. Before that, a prompt beside other requests' decode steps was prefilled 256 tokens at a time
wherever that cut it, and the 26B-A4B answered differently on a busy server. The same 120 questions, one run of each
arm, alone and while another client keeps a text request decoding (M5 Pro, `ggml_metal`, greedy, drafter off):

| Gemma 4 26B-A4B | Steps end anywhere | Steps keep the rows together |
|---|---|---|
| Right answers alone | 118 | 118 |
| Right answers beside a decoding request | 113 | 118, each of the 120 the same text as alone |
| Time to first token beside it, median of 120 | 0.726 s | 0.746 s |
| The same, prompts over 1,000 tokens, median of 9 | 3.83 s | 3.70 s |
| The decoding request's rate over the run | 21.8 tokens/s | 21.5 tokens/s |
| Its gap between tokens: median, 99th percentile, longest | 12.5, 372, 406 ms | 12.5, 373, 410 ms |

With the preset's drafter on, the answers beside a decoding request are the same 120 again. E4B's causal masks have no
such rows: it answers 117 of 126 alone and beside a decoding request, with the same answers.

### 4.10 Audio pipeline

`Gemma4AudioPreprocessor` decodes WAV / MP3 / OGG, resamples to 16 kHz mono,
emits a 128-bin log-mel spectrogram in 10 ms hops, and pads to the encoder's
chunk size (12 frames × 12 chunks).

`Gemma4AudioEncoder` is a chunked-attention USM-style transformer with:

- Conv subsampling in the time dimension.
- Per-chunk causal attention with a 12-frame past context window.
- A `logit_cap = 50` clip on attention logits (the same idea as the LM logit
  softcap).
- A residual scaling factor of `0.5`.
- A final linear projector to the LM hidden dim.

The resulting audio embeddings flow into the same `InjectVisionEmbeddings`
path as image embeddings; from the language model's point of view, audio and
image tokens are interchangeable carriers of pre-computed embeddings.

## 5. Parameters and settings (GGUF metadata)

| Key | Type | Meaning |
|---|---|---|
| `gemma4.attention.sliding_window_pattern` | bool[] | Per-layer SWA pattern |
| `gemma4.attention.sliding_window` | uint32 | SWA window size (default 512) |
| `gemma4.attention.key_length` | uint32 | Global head dim (default 512) |
| `gemma4.attention.key_length_swa` | uint32 | Local head dim (default 256) |
| `gemma4.attention.global_head_count_kv` | uint32 | KV heads for global layers |
| `gemma4.attention.head_count_kv` | int32[] | Per-layer KV head counts |
| `gemma4.attention.shared_kv_layers` | uint32 | Number of KV-sharing tail layers |
| `gemma4.rope.dimension_count` | uint32 | Partial rotary dims |
| `gemma4.rope.partial_rotary_factor` | float32 | Fraction of head dim to rotate |
| `gemma4.rope.freq_base_swa` | float32 | Local RoPE base |
| `gemma4.embedding_length_per_layer_input` | uint32 | PLE dim (0 disables PLE) |
| `gemma4.expert_count` | uint32 | MoE expert count (0 ⇒ dense) |
| `gemma4.expert_used_count` | uint32 | TopK routed experts per token |
| `gemma4.final_logit_softcapping` | float32 | LM head softcap |

## 6. Weight naming convention

```
token_embd.weight
output_norm.weight
output.weight                              # (optional if tied to token_embd)

blk.{L}.attn_norm.weight
blk.{L}.attn_qkv.weight                    # fused QKV (non-shared layers)
blk.{L}.attn_q.weight                      # Q-only (KV-shared layers)
blk.{L}.attn_q_norm.weight
blk.{L}.attn_k_norm.weight
blk.{L}.attn_output.weight
blk.{L}.post_attention_norm.weight         # or attn_post_norm.weight
blk.{L}.ffn_norm.weight
blk.{L}.ffn_gate_up.weight                 # fused gate+up (ggml_cuda keeps Q8_0 and Q4_K ones apart, §8)
blk.{L}.ffn_down.weight
blk.{L}.post_ffw_norm.weight               # or ffn_post_norm.weight
blk.{L}.layer_output_scale.weight          # scalar [1]

# MoE only:
blk.{L}.ffn_gate_inp.weight                # router
blk.{L}.ffn_gate_inp.scale                 # learned router scale
blk.{L}.ffn_gate_up_exps.{E}.weight        # fused expert gate+up
blk.{L}.ffn_down_exps.{E}.weight           # expert down
blk.{L}.pre_ffw_norm_2.weight              # MoE input norm
blk.{L}.post_ffw_norm_1.weight             # dense MLP post-norm
blk.{L}.post_ffw_norm_2.weight             # MoE post-norm

# PLE only:
per_layer_token_embd.weight
per_layer_model_proj.weight
per_layer_proj_norm.weight
blk.{L}.inp_gate.weight                    # PLE gate
blk.{L}.proj.weight                        # PLE projection
blk.{L}.post_norm.weight                   # PLE post-norm

# Global RoPE:
rope_freqs.weight                          # proportional frequency factors
```

## 7. Implementation on the shared decoder runtime

Gemma 4 runs on the shared decoder runtime: [`Gemma4RuntimeModel`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.cs)
derives from [`Gemma4DecoderModel`](../../TensorSharp.Models/Models/Gemma4/Gemma4DecoderModel.cs), the recipe it shares with
[DiffusionGemma](diffusiongemma.md), a [`StandardDecoderModel`](../../TensorSharp.Models/SharedDecoder/StandardDecoderModel.cs) family, so slots, the unified
step, continuous batching, the prefix cache, checkpoints, placements and speculation are the runtime's, and every step is a
whole-forward graph program run by the backend's executor (GGML, the managed CPU, direct CUDA, MLX). The family supplies
the recipe through the runtime's hooks:

| Part | Where | What |
|---|---|---|
| Per-layer attention geometry | `Gemma4DecoderModel.cs` (`LayerKeyDim`, `LayerKvHeads`, `SlidingWindow`, `AttentionScale`) | 256-wide sliding-window heads and 512-wide global heads, per-layer KV head counts, scale 1 |
| KV sharing | `KvSourceLayer`; the runtime's `EmitSharedKvAttention` | the last `shared_kv_layers` layers attend their source's operands of the same step and project queries only |
| Q/K/V | `Gemma4DecoderModel.Graph.cs` (`EmitAttentionProjections`, `EmitQueryKey`) | weighted Q/K RMSNorm, unweighted V norm, V = K on global layers without `attn_v` |
| Rotary | `RotarySpec` with `rope_freqs` factors (`GraphOp.RopeExt` with a factor input) | NeoX local rotary at base 10 000; global rotary over 512 dims with the proportional factors |
| Feed-forward | `EmitFeedForward`, `EmitRoutedExperts` | GeGLU; MoE layers: dense branch beside routed GeGLU experts over the fused `ffn_gate_up_exps` stack, with the router scale and per-expert output scale |
| Per-layer embeddings | `EmitStreamInput` / `EmitPerLayerInputs` / `EmitBlockOutput` | token rows of `per_layer_token_embd` plus the normed model projection, gated into the stream after each layer |
| Media | [`Gemma4RuntimeModel.Multimodal.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Multimodal.cs) | the towers' soft-token rows replace their placeholders before the `sqrt(n_embd)` scale (which skips them) and attend under the checkpoint's masks (§4.9) |
| MTP head | [`Gemma4RuntimeModel.Assistant.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Assistant.cs) | the gemma4-assistant drafter (§12) |

The runtime pieces Gemma 4 added for everyone: per-layer key/value widths and KV head counts, KV-shared layers, rotary
frequency factors on every executor (`Ops.RoPEExFactors`, a CUDA kernel, MLX `fast.rope` with frequencies), per-checkpoint
masks over media rows (causal, each image's block on the sliding-window layers, or every media row of a forward), a stage carry for values the stream input makes that later stages read, read-only attention over a trunk
layer's cache (`EmitCacheReadAttention`) and per-token family drafters (`FamilyTokenDrafter`).

## 8. Prefill and decode

A prompt chunk and a decode row are the same graph program at different widths. Decode steps of one width replay as the
previous step advanced (positions, masks, write rows and the per-layer-embedding token ids are refilled in place), and on
direct CUDA they replay as recorded kernel sequences. Sliding-window layers keep a ring of the window plus a prompt step's
rows. On direct CUDA the routed experts of a decode row run as one fused region (`GraphFusion.GegluRoutedExperts`: the
fused-stack MoE decode kernels with dp4a), which took 26B-A4B decode from 34 to 80 tok/s on an A40.

A prompt step that reads only its sequences' last rows runs the E-series' KV-shared tail on those rows alone, as llama.cpp's
graph does from `n_layer_kv_from_start` (`StandardDecoderModel.PrunesKvSharedRows`): the last 20 of E2B's 35 layers and 18 of
E4B's 42 attend an earlier layer's cache and write none, so the other rows' work there is read by nothing. The stream, the
per-layer embeddings and the positions are cut to the last rows before the tail, and each shared layer reads the last row of
its source's mask. On an M5 Pro (`ggml_metal`) E2B Q8_0 pp512 went 4,439 -> 10,529 tok/s (llama.cpp 9,867) and E4B IQ4_XS
2,231 -> 3,662 (llama.cpp 3,660), with the greedy text of every check prompt byte-identical; a 3.3K-token prompt's TTFT 771 -> 319 ms
(E2B) and 1,449 -> 927 ms (E4B). Decode steps, verify windows, drafting steps and steps that read every row's logits keep every row.

A prompt's steps before its last (the 512-row steps of its rings and the scheduler's chunks) run for the caches they write
alone: the walk ends before the KV-shared tail, without the last layer's feed-forward and without the head
(`StandardDecoderModel.UnreadStreamFrom`), and on `ggml_cuda` and `ggml_vulkan` they overlap, the next one embedded, traced
and built while the device runs the last (`OverlapsPromptSteps`). On `ggml_cuda` the causal masks are made on the device, and
Q8_0 and Q4_K gate and up stay two weights, whose products and GeGLU ggml-cuda runs as one kernel. E4B Q8_0 on an A40, prompt
tok/s before / after / llama.cpp b13665: 2K 7,982 / 9,641 / 6,993; 8K 7,982 / 10,424 / 9,410; 32K 7,203 / 9,923 / 8,799; 128K
4,367 / 5,965 / 5,431.

On one device a MoE layer norms its dense and routed outputs and adds them, as llama.cpp's graph does; tensor-parallel ranks
keep `[dense | routed]` for their single all-reduce (one device had concatenated them too, and copied both halves back out).
26B-A4B `ggml_metal` pp512 2,088 -> 2,228 tok/s (llama.cpp 2,218), the greedy text unchanged.

On a Mac whose GPU has the Metal 4 tensor API (M5 and newer), `ggml_metal` runs part of 26B-A4B's prompt steps on TensorSharp's
own kernels ([design](../design/unified-execution.md)): the routed experts with their router and, with the F16 cache, the attention
of the 25 sliding-window layers, together 45% of a 512-token step's GPU time. The rest, and the steps that write an answer, run on
ggml's kernels. Requests to the server on the 48 GB M5 Pro with the QAT `UD-Q4_K_XL` file (its experts are Q4_0) and its MTP
drafter, medians, December 26, 2026:

| | `0e0c7deee` | This version |
| --- | ---: | ---: |
| Prompts of 0.5K / 2K / 8K tokens (tok/s) | 1,758 / 2,107 / 1,999 | 2,180 / 2,555 / 2,321 |
| Prompts of 32K / 64K / 128K tokens (tok/s) | 1,462 / 1,048 / 590 | 1,606 / 1,132 / 626 |
| Decode: code / prose / an edit (tok/s) | 149 / 104 / 259 | 151 / 112 / 276 |
| 16 requests at once: median first token (s) / all together (tok/s) | 1.09 / 290 | 0.88 / 296 |
| 31 agent tasks: solved / median time of one (s) | 30 / 4.09 | 31 / 4.13 |

`0e0c7deee` had the kernel for a prompt's routed experts already (0.5K to 8K tokens 5 to 8% faster with it).

On MLX the routed experts of one of MLX's own layouts (the QAT Q4_0 of 26B-A4B, Q4_K, Q8_0, ...) run from ONE device copy of
each stack, which the loader makes in place of the members' copies: a decode row's top K and their weights stay on the device
and its experts run as gathered products (`MlxGraphExecutor.TryGegluRoutedExperts`, MLX's `gather_qmm` with F16 activations,
so the stack's F16 scales are not widened at every call), and a prompt's expert products slice the stack. 26B-A4B decode
31.2 -> 73.5 tok/s (`ggml_metal` 80.3), peak wired memory unchanged (22 GB). The per-layer token table stays as its file's blocks
on MLX, gathered exactly on the host (2.3-2.8 GB less MLX memory); a table whose host blocks were released is gathered from
the executor's copy (`MlxGraphExecutor.QuantizedRows`), where the first step used to fail.

## 9. Memory and KV cache

KV-shared layers own no cache. Every cache type the runtime serves works, the block-quantized ones included (`q8_0`,
`q4_0`; the legacy model declined them and fell back to `f16`): on E4B `ggml_cuda` a `q8_0` cache matched the `f16`
reference at cos 0.9999 over 96 teacher-forced steps. Routed experts may stay in host memory (`--n-cpu-moe` / `--cpu-moe`)
on every backend: GGML's host MoE segment and the tensor executors' expert host run GeGLU over the fused stack in the
native host-expert kernel (`TSGgml_HostExpertRowsAct`); 26B-A4B with 12 host layers on `ggml_cuda` agreed with the
legacy model's all-device run on 95 of 96 teacher-forced steps (the other a 0.06-nat near-tie).

## 10. Continuous batching, prefix cache and checkpoints

Requests run in batched steps over their own slots (prompt chunks and decode rows in one step); the prefix cache,
retained conversations, checkpoints and their export/import are the runtime's (see
[Paged attention and continuous batching](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md)).

## 11. Validation against the legacy model

The runtime model replaced the legacy `Gemma4Model`, which was deleted with its native whole-model graphs
(`TSGgml_Gemma4ModelDecode`, `...Verify`, `...DecodeBatched`, the MoE variants and `TSGgml_Gemma4DraftStep`). Measured
on one A40 (ggml at d9fe7bff), with the legacy and runtime binaries built from the same tree:

| Check | Result |
|---|---|
| Teacher-forced argmax agreement (E4B Q8_0, 12B UD-Q4_K_XL, 26B-A4B UD-Q4_K_XL; ggml_cuda, cuda, ggml_cpu, cpu) | every step agrees except near-ties (the largest legacy margin at a disagreement 0.29 nat) |
| Verify windows against plain steps (E4B, windows of 4, with rollbacks) | ggml_cuda relL2 1.43e-2 (legacy 1.42e-2); direct CUDA bit-identical (legacy 1.3e-2) |
| Images (E4B, 12B, 26B; ggml_cuda and cuda) and speech (E4B) through the CLI | the same descriptions and the same transcription as the legacy model |
| Server, 5 prompts, 3 concurrent (ggml_cuda) | E4B 102 tok/s against legacy 90; 26B-A4B 74 against 56 |
| Prefill (ggml_cuda, warm) | 1.5-2.4x the legacy model's |

Greedy streams of the two models part where a token's top two logits are within the backends' rounding; the frozen legacy
logits of the synthetic fixtures (`InferenceWeb.Tests/Fixtures/Gemma4/LegacySynthetic`) hold the runtime to the legacy
math in [`Gemma4RuntimeTests`](../../InferenceWeb.Tests/Gemma4RuntimeTests.cs). Not run here: Metal, Vulkan, MLX and
more than one GPU (tensor parallelism and stages were tested over simulated devices on the managed executor).

## 12. MTP speculative decoding (gemma4-assistant draft head)

Gemma 4 supports **multi-token-prediction (MTP) speculative decoding**
on both hosts. Unlike Qwen 3.6,
whose NextN block is embedded in the trunk GGUF, the Gemma 4 draft head ships as
a **separate small `gemma4-assistant` GGUF** loaded with `--draft-model`
(env `TS_SPEC_DRAFT_MODEL`)
and attached to the target at startup by
[`SpeculativeDraftHeadLoader`](../../TensorSharp.Models/SpeculativeDraftHeadLoader.cs).
Source:
[`Gemma4RuntimeModel.Assistant.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Assistant.cs),
driven through the shared
[`SpeculativeExecution`](../../TensorSharp.Runtime/Speculative/SpeculativeExecution.cs)
draft / verify / rollback core — Gemma 4 is the `draft-head` algorithm of the
pluggable `--spec-type` layer, which `auto` already picks from the checkpoint.

### 12.1 EAGLE-style recurrent drafter

The draft head is an EAGLE-style recurrent drafter (mirrors llama.cpp's
`gemma4-assistant.cpp` + `speculative.cpp` draft-mtp). For each drafted token:

```
x      = target.tok_embd[token] * sqrt(n_embd_backbone)   // backbone embedding (e.g. 3840)
xh     = concat(x, h_prev)                                 // [2*backbone]
cur    = nextn.pre_projection @ xh                         // -> draft hidden (e.g. 1024)
for il in 0..n_nextn-1:                                    // a few Gemma-style decoder blocks
    Q   = rope(q_norm(wq @ attn_norm(cur)))               // draft computes ONLY Q
    a   = attn(Q, target_KV)                               // attends the TARGET's last local
                                                          //   (layer N-2) / global (layer N-1) K/V
    cur = block_residuals(a, ffn, out_scale)
cur    = output_norm(cur)
logits = draft.tok_embd @ cur                             // draft's own LM head
h_next = nextn.post_projection @ cur                      // -> backbone, chains the next draft step
```

The draft holds **no K/V of its own** (no `wk`/`wv` tensors): every draft layer
queries into the target model's existing per-layer KV cache, reusing the same
position for every drafted token (the recurrence flows purely through `h`). That
makes the drafter stateless given `(token, h)`, so the only rollback on rejection
is an attention-KV position rewind — no recurrent-state snapshot is needed (in
contrast to Qwen 3.6's GatedDeltaNet trunk).

### 12.2 Draft / target pairing (fail-fast)

The draft's output backbone dimension (`{arch}.embedding_length_out`) **must equal
the target's hidden size** — pair the 12B target with its 12B draft, not the
26B-A4B draft. When `--draft-model` is given but the draft can't be activated
(file missing, hidden-size mismatch, or required draft tensors absent), the server
**fails fast at startup** with a remediation hint
([`SpeculationStartupValidation`](../../TensorSharp.Chat/Hosting/SpeculationStartupValidation.cs))
rather than silently running without speculation.

### 12.3 The drafter on the runtime

The assistant is a per-token family drafter ([`Gemma4RuntimeModel.Assistant.cs`](../../TensorSharp.Models/Models/Gemma4/Gemma4RuntimeModel.Assistant.cs)):
each step is one graph program over the active slot whose blocks read the trunk's donor caches (through the KV-sharing
map) with `EmitCacheReadAttention` at the trunk's committed length, so there is nothing to catch up and a draft resumes at
any position. It runs on every graph executor. Under `--tp` the head is refused (it reads whole caches, which tensor
parallelism shards by KV head); n-gram speculation still runs. Measured on an A40 (greedy, 128 tokens, 3 drafts):

| Model, backend | Plain tok/s | With the head | Acceptance | Legacy with its head |
|---|---|---|---|---|
| E4B Q8_0, ggml_cuda | 86-89 | 1.0-2.2x | 22-83 % | 0.9-1.8x |
| E4B Q8_0, cuda | 69-74 | 1.0-2.1x | 21-83 % | 0.9-1.8x |
| 12B UD-Q4_K_XL, ggml_cuda | 65-72 | 1.5-2.3x | 52-86 % | 0.7-1.4x |
| 26B-A4B UD-Q4_K_XL, ggml_cuda | 114-141 | 0.9-1.4x | 44-89 % | 0.6-0.9x |

On Apple silicon (M5 Pro; greedy, 400 tokens of an essay and of a code module) the head's default draft window is 3 on
`ggml_metal` and 5 on MLX (`Gemma4RuntimeModel.SpecPreferredDraftWindow`). The speculator's 8 drafts make 9-row verifies, one
row past ggml-metal's few-row products (`mul_mv_ext`, 2-8 rows; none for IQ4_XS), so each verify cost 2.2-2.9 plain steps
and the head lost speed:

| Model | `ggml_metal` 3 drafts (8) | MLX 5 drafts (8) |
|---|---|---|
| E2B Q8_0 | 1.25x / 1.98x (0.91 / 1.72) | 0.92x / 1.59x (0.89 / 1.34) |
| E4B IQ4_XS | 1.14x / 1.83x (0.91 / 1.33) | 0.92x / 1.46x (0.92 / 1.15) |
| 12B UD-Q4_K_XL | 1.68x / 2.32x (1.01 / 2.02) | 1.57x / 2.70x (1.28 / 2.47) |
| 26B-A4B UD-Q4_K_XL | 1.25x / 1.64x (0.90 on the essay) | 0.93x / 1.26x (0.80 / 0.87) |

(essay / code, decode speed against plain greedy; every output plain greedy's text but near-ties.) MLX's 26B-A4B verify
windows, and the decode rows of concurrent requests, route their experts on the device (`MlxGraphExecutor.TryDeviceRoutedExperts`,
up to 16 rows); they had read the routes back every layer (0.85-0.92x at every window, and four concurrent requests 63 tok/s
in all against one alone's 68, now 120).

Opt-in is the `--draft-model` file itself; opt-out (`--no-spec`) and tuning (`--spec-draft` / `--spec-pmin`) use the
shared flags, which `TensorSharp.Cli` and `TensorSharp.Server` parse from the same
[`SpeculativeCliFlags`](../../TensorSharp.Runtime/Speculative/SpeculativeCliFlags.cs); see
[Speculative decoding](../../FEATURES.md#speculative-decoding) for the other algorithms (`--spec-type ngram` needs no
draft GGUF at all).

### 12.4 Greedy parity

Every emitted token is drawn from a trunk row, so speculation cannot change
which prefix a token is conditioned on, only the kernel that computed its row.
Two consequences, both measured with `AgentTurnBench --spec-diagnostic
--spec-diagnostic-teacher-force`:

* **Fixed:** on the dense checkpoints without per-layer embeddings (12B measured; 31B takes the same path)
  under the ggml and CPU backends, a fully accepted verify past the sliding
  window used to put the evicted positions back over its committed rows, so the
  next verify was 30-47 logits off and 12B streams diverged from plain greedy
  within ten tokens. `SpecOnVerifyAccepted` now restores slots only for a window
  the executor re-forwards; 12B spec and checkpoint-clone streams on an A40 are
  identical to plain greedy again, and n-gram acceptance on the spec prompt went
  from 57% to 89%.
* **Tolerance:** a K+1-row verify and a one-row decode are different kernels. On
  `ggml_cuda` their rows differ by 0.5 logits median on E4B (whose BF16
  per-layer-embedding projection is batch-shape dependent in ggml-cuda) and 1.7-2.2
  on 12B/26B-QAT; on Metal 0.003 (E4B) and 0.15 (12B); on `ggml_cpu`, 0. A greedy
  token whose top-two margin is inside that error can differ: over 512 prose
  tokens on E4B that happened 4-5 times, every one at a margin under 0.25.

Details and the full table: [What greedy parity delivers](../speculative_decoding.md#what-greedy-parity-delivers).

## 13. Output parser and chat template

`Gemma4OutputParser` understands two structural framings:

- **Thinking** — `<|channel>thought ... <channel|>` chain-of-thought, then
  the final answer.
- **Tool calling** — `<|tool_call>call:function_name{...args...}<tool_call|>`
  blocks, which `OutputParser` extracts into structured tool calls regardless
  of the surrounding content. The arguments use Gemma's own syntax (bare keys,
  strings wrapped in `<|"|>`), and the model regularly writes a string value
  bare when it looks like an identifier — `call:read_invoice{invoice_id:INV-472}`,
  `{path:src/main.py}`, `{ids:[INV-1, INV-2]}`. The converter quotes every bare
  value that is not a JSON number / `true` / `false` / `null` (inside arrays
  too; numbers stay numbers). A call whose arguments still do not parse is
  surfaced verbatim as content rather than as an empty message, and each call
  in a multi-call turn carries its own `index` so streaming clients can pair
  the argument deltas.

Chat template falls back to the hardcoded Gemma 4 template when the GGUF does
not ship a Jinja2 one.

### Thought channel with thinking off

No Gemma 4 template primes anything after a tool result when thinking is off:
the canonical E2B/E4B template and the 12B/26B/DiffusionGemma templates all
end the prompt at `<tool_response|>` and let the model continue its own turn
(the larger templates prime a closed `<|channel>thought\n<channel|>` only for a
fresh `<|turn>model`). The renderer keeps that prompt. Priming the closed block
after a tool result anyway was measured on E4B (Metal, Q8_0, skills preamble)
and made it worse: the model wrote its reasoning unmarked, closed the block
again and only then answered, so the reasoning reached `content`.

What E4B does at that boundary (campaign 2026-09-16, B10) is handled while
sampling instead, from the protocol's `ThinkingBudgetOpenToken` /
`ThinkingBudgetEndToken` / `SuppressUnopenedThinkingEndAfter`:

- **A channel the model opens with thinking off is capped.** The budget counts
  from `<|channel>` and closes the channel with `<channel|>` at the first line
  break past a quarter of `max_tokens` (at most 64 tokens, hard stop at twice
  that). The parser hides the thought, the answer follows. Before this the
  `agentic` final turn spent all 256 tokens in the channel and returned empty
  content. Closing at exactly 16 or 64 tokens (mid-sentence) was also measured:
  the model then leaked reasoning or turned the cut-off sentence into a tool
  call. At the first line break past 16, 32, 48 and 64 tokens it answered
  correctly every time.
- **After a tool result, a `<channel|>` with no open channel is masked.** E4B
  wrote the answer, closed a channel it never opened, and wrote the answer
  again. A stream had already sent the first copy, so the client got both. With
  the close masked the model ends the turn after the first copy. Masking needs
  host logits, so these requests do not use the device-argmax path. The mask is
  limited to that boundary: elsewhere a stray close still splits reasoning from
  the answer in the parser.
- With thinking on, the same budget counts from the model's `<|channel>` (or from
  the first token when the prompt primed `<|channel>thought\n` after a tool
  result) and closes it at exactly `TS_THINKING_BUDGET`. Before, Gemma 4 had no
  trained end token declared, and the generic hard stop looked for `</think>`,
  which Gemma never writes. `TS_THINKING_BUDGET=0` disables both caps.

`response_format` combines with `"think": true`: the JSON grammar stays dormant
through the thought channel and arms after `<channel|>`
(`ThinkingGrammarActivationTrigger`). With thinking off it enforces from the
first token, which also excludes `<|channel>`.

## 13a. Tensor parallelism and whole-layer stages

`--tp N` runs per-rank graphs: Q/K/V and gate/up column-parallel, the attention output and down row-parallel, a MoE
layer's fused `[gate | up]` experts split by halves (each rank's slice is `[gate_r | up_r]`, on GGML as its own expert
stack); the `[dense | routed]` partials reduce in one all-reduce before their norms. KV heads must divide by N on every
layer. `--layer-split N` runs one graph per stage; the per-layer embeddings travel from stage to stage beside the stream,
and the stage planner never starts a stage between a KV-shared layer and its source. `--tp T --layer-split P` (the hybrid)
runs every stage's layers as per-rank graphs over its own T devices, the per-layer embeddings carried from stage to stage as
without tensor parallelism (Gemma4RuntimeTests.PlacementMatchesOneDevice, simulated devices).

## 14. Open items

- Direct CUDA E4B decode at 512/128 runs 72-78 tok/s against the legacy model's 77.5-79 on an A40 (12B: 39-40.5 against
  34; 26B-A4B: 80-85 against 66-67). The decode-once kernels take four warps an output row on Ampere (69-72 tok/s at the
  RTX 5090's widths); the rest is the d256 decode attention's split flash kernel and its per-layer mask cells (~5 us a
  local layer over the legacy partition kernel). The other checkpoints and backends are above the legacy model.
- The first long prefill of a fresh 12B / 26B-A4B process on `ggml_cuda` pays the graph compile for its step shape (and the
  lazy expert upload); warm prefill is 1.5-2.4x the legacy model's.
- Vulkan and multi-GPU placements were not run on hardware for this migration. Apple silicon (`ggml_metal`, `mlx`) was run
  after it on an M5 Pro (48 GB, ggml `bb877c0c` / v1.1.1): E2B Q8_0, E4B IQ4_XS, 12B UD-Q4_K_XL and 26B-A4B UD-Q4_K_XL answer a
  six-prompt greedy set (fact, arithmetic, Chinese, code, list, a 2.5K-word needle) correctly on both backends, MLX's text the
  same as Metal's; before the fixes in sections 8 and 9 E2B and E4B failed their first step on MLX. MTP drafting, images and
  audio were not rerun there.
