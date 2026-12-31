# Detailed Model Capabilities and Implementation

[English](capability-reference.md) | [中文](capability-reference_zh-cn.md)

[← Choose a model by task](README.md) · [Project status](../PROJECT_STATUS.md) · [Backend and feature support](../supported_models.md)

“Yes” and “Default” describe code or architecture capabilities. Check each card for the checkpoint, companion files, backend and hardware tested. The [support labels](README.md#reading-support-status) distinguish implementation from measured results. When adding a family, update both the model index and this matrix.

<!-- preserved-index-detail:start -->
This folder is the canonical, per-model reference for every architecture that
TensorSharp can run. Each card is a self-contained brief: it walks an engineer
or researcher from "I have never heard of this model" all the way to "I can
explain the forward graph and reproduce the inference path in TensorSharp." If
you only need a top-level pointer, use the table below; otherwise jump into the
individual cards.

For EmbeddingGemma 2 and BERT/XLM-R sentence encoders (Snowflake Arctic Embed L v2.0 and MiniLM), see the [embedding model guide](../embeddings.md) for downloads, the forward graph, and APIs.

## What every card contains

Each card follows the same shape so you can diff architectures cleanly:

1. **Origin and intent** — who designed the model, what the GGUF arch keys are,
   and which capabilities (modalities, thinking, tools) it exposes.
2. **Model architecture** — the high-level block diagram, layer counts, and any
   per-layer heterogeneity.
3. **Forward graph** — the exact ordered list of ops a single token (decode), a
   multi-token sequence (prefill), or a diffusion denoising step flows through,
   including residuals and normalizations.
4. **Components** — every sub-block (attention, FFN/SSM, routing, normalization,
   RoPE flavor, vision/audio encoder) explained in detail with the math that
   governs it.
5. **Parameters and settings** — the GGUF metadata keys, weight tensor naming
   convention, and dtype expectations.
6. **TensorSharp implementation** — pointers to the C# source files, the
   instantiation order, the cache layout, and the way the model plugs into
   `ModelBase` / `Ops` / native GGML kernels.
7. **Prefill optimization** — chunking, fused per-layer kernels, parallelization,
   cross-layer caches.
8. **Decode optimization** — fused single-call kernels, pre-resolved weight
   pointers, batched MoE, in-place kernels, cache reuse.
9. **Memory and KV cache strategy** — circular vs. linear caches, mmap-backed
   weights, pre-allocated decode buffers.
10. **Multimodal pipeline** — how images / audio / video are processed,
    encoded, and injected into the language model.
11. **Output / chat template** — protocol parser, stop tokens, thinking / tool
    formats.
12. **Optimization opportunities** — work that has not been done yet but that
    we know would unlock more performance or capability.

## Verified start lane

The verified native GGML family/path tier is Gemma 4 E4B Q8_0; the
recommended public artifact is
[ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF).
Run it on `ggml_cuda`, `ggml_metal`, or `ggml_vulkan`; this lane exercises
fused native kernels. See the
[Gemma 4 card](gemma4.md#verified-gemma-4-e4b-native-ggml-fast-path).
Its matching `mmproj` is optional for text and required for image, video, or
audio input.

For a guided introduction to Qwen inference and agentic runtimes, see
[Building LLM Inference Engines and Agentic Runtimes from Scratch](../BOOK.md).

## Implementation matrix

| Architecture | Card | Verified download (HF) | Source class | GGUF keys | Modalities | Reasoning | Tools | Batched / paged forward | Notable acceleration |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | [deepseek41.md](deepseek41.md) | [1214 UD-Q2_K_XL preset](../../config/deepseek-v4.1-flash.json), seven shards with Q5_K Engram, BF16 vision projector and Q8_0 DSpark. [A40 serving checks](deepseek41.md#run-the-1214-preset) on CUDA and Vulkan. | `DeepSeek41RuntimeModel` on the shared decoder runtime, on every backend | `deepseek41` | Text; image and video through the matching vision projector (`--mmproj`), on every backend; audio rejected with HTTP 400 | Reference-format renderer | Spaced DSML; model-level validation tracked separately | The shared runtime's per-request slots, unified steps and radix prefix cache | Layer split, TP, hybrid placement and host experts. Multi-node runs require `ggml_cuda`. N-gram and DSpark drafting share the runtime. DSpark excludes multi-node TP. |
| Qwen4-35B-A3B | [qwen4.md](qwen4.md) | [Metal GGUF preset](../../config/qwen4-35b-a3b.json) (UD-Q4_K_XL), [CUDA GGUF preset](../../config/qwen4-35b-a3b-cuda.json) (UD-IQ4_XS), [Blackwell ModelOpt NVFP4 Safetensors preset](../../config/local/qwen4-35b-a3b-blackwell-nvfp4.json), or a local native BF16 snapshot. See [the model card](qwen4.md) for pinned weights and the projector. | `Qwen4ExpRuntimeModel` (shared decoder runtime) | `qwen4exp` | Text with GGUF or Safetensors. Image and sampled video use the matching GGUF projector. | Yes (Qwen4 compact framing and effort mapping) | Qwen XML / JSON, required or named `tool_choice` | Shared runtime slots with Metal and CUDA concurrency checks | 40 blocks, 256 experts, PLE/QSA. Unsloth embedded MTP with `--spec` or an external DFlash2 drafter. The Metal and agent presets request DFlash2. |
| Qwen 3.8 Flash Next | [qwen38-flash-next.md](qwen38-flash-next.md) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (multi-shard; point `--model` at the `-00001-of-` shard) | `Qwen4ExpRuntimeModel` (shared decoder runtime: GGML backends, cpu and cuda) | `qwen4exp` | Text + image + video (`video_url`) | Yes | Yes | Slots on the shared runtime (every backend) | One graph per step with GDN, PLE and QSA. Shared MTP or DFlash2 drafter. TP, layer split and hybrid placement on `cuda`, `ggml_cuda` and `ggml_vulkan`. |
| GLM 5.x | [glm.md](glm.md) | [unsloth/GLM-5.2-GGUF](https://huggingface.co/unsloth/GLM-5.2-GGUF), [unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF) (UD-Q2_K_XL is seven shards, 236.4 GiB), [unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) (multi-shard per quant directory; point `--model` at the `-00001-of-` shard) | `GlmDsaModel` (+ the native `ggml_ops_glm_dsa.cpp` whole-model executor) for `glm-dsa`; GLM-5.3-Flash runs only `Glm5NextRuntimeModel` on the shared decoder runtime, on every backend and placement; GLM-5.3 (the same 79-block `glm-dsa` shape as 5.2, 256 experts, text only) loads on the GLM-5.2 path with no new code and no new flag — see the [card](glm.md#glm-53-glm-dsa) | `glm-dsa` (GLM-5.2 and GLM-5.3), `glm5next` / `glm5-next` (5.3-Flash) — two descriptors: `glm-dsa` builds `GlmDsaModel`, `glm5next` the shared runtime family | Text (5.2 and 5.3 — the 5.3 repo publishes no mmproj at any quant, and `glm-dsa` ignores an `--mmproj` (no vision tower to load) instead of failing the run); text + image (5.3-Flash via `mmproj`) | Yes | Yes (XML tool calls) | `glm-dsa`: native per-sequence slots (`TSGgml_GlmSlotAlloc`) rather than `IBatchedPagedModel` — servable with continuous batching through the same engine; GLM-5.3-Flash: the shared runtime's slots (batched decode of any width, prompt-end checkpoints) | Native whole-model ggml executor and a pure-C# per-op reference (GLM 5.2 and GLM-5.3 run on `--backend cpu`, but it is a reference implementation to A/B against rather than bit-parity: on GLM-5.3-Flash, which ran there before it moved to the shared runtime and whose Flash path stage S11 deleted, the prefill-logit cosine was 0.9567 against `ggml_cpu` and the greedy token differed — see the [card](glm.md#glm-53-flash-on---backend-cpu)), automatic whole-layer placement with `--layer-split N` **or** Megatron tensor parallelism (`--tp N`: column/row-parallel heads, every routed expert split row-wise), `--cpu-moe` host-resident experts served straight from the GGUF mapping, MLA weight absorption with a 576-wide cache row, DSA lightning indexer with a selection reused across 57 of 78 layers, and a shape-keyed graph cache replaying a captured CUDA graph; on GLM-5.3 the `blk.78` NextN block drafts with `--spec` with single-device or explicit `--layer-split N` placement (no active tensor parallelism), because it ships no LM head of its own and borrows the trunk LM head, which `--tp` splits column-wise |
| Gemma 4 | [gemma4.md](gemma4.md) | E4B Q8_0 is the verified native-GGML family/path tier; [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) is the recommended public artifact | `Gemma4RuntimeModel` | `gemma4` (`gemma4-assistant` / `gemma4_assistant` load only as the MTP draft) | Text, image, video, audio | Yes | Yes | **Default** (shared runtime) | Shared decoder runtime: whole-forward graphs on every executor (per-layer head widths, KV-shared layers, PLE, proportional global RoPE, fused GeGLU experts), continuous batching, prefix cache, checkpoints, `--tp`, `--layer-split`, host experts, MTP (`gemma4-assistant`), n-gram and DFlash speculation |
| DiffusionGemma | [diffusiongemma.md](diffusiongemma.md) | [unsloth/diffusiongemma-26B-A4B-it-GGUF](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF); vision tower: `model-00011-of-00011.safetensors` (2.84 GB) from [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) | `DiffusionGemmaModel` + `DiffusionGemmaSampler` | `diffusion-gemma`, `diffusion_gemma` | Text + image (Gemma 4's `gemma4v` vision tower, from an mmproj GGUF or the raw HF `model-00011-of-00011.safetensors` shard); ordinary chat refuses audio and `video_url` (Web UI video arrives as plain image frames); [Jev](jev.md) adds documents, sampled video and configured ASR transcripts | No (not prompted; a thought block the model writes anyway is returned only with `think: true`) | No (refused with HTTP 400) | Separate Web UI `DiffusionBatchScheduler`; not an autoregressive `IBatchedPagedModel` path | EntropyBound block denoising over `[prompt \| canvas]`, prompt-KV caching on the GPU backends and the pure-C# `cpu` backend (host K/V, batched MoE), self-conditioning, fused GGML whole-model diffusion decode and fused lm-head tail; the same model serves the [Jev](jev.md) decision API (`POST /v1/systemone`) |
| Qwen-Image-2.1 | [qwenimage21.md](qwenimage21.md) | [Abiray/Qwen-Image-2.1-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-GGUF); a metadata-free Unsloth Q8_0 GGUF is recognised from its tensor layout (its `mmproj-BF16.gguf` needs `--qwen-image-mmproj`) | `QwenImage21DiffusionModel` | `qwen_image`, `qwen-image` | Text-to-image, reference-image and masked local edit | No | No | Serialized diffusion requests | Qwen3-VL-8B conditioning, dedicated 2.1 VAE, FlowMatch-Euler, unmerged LoRA plug-ins (`--lora`), an always-on prefix KV cache for the text and reference-image tokens, and diffusion-transformer tensor parallelism (`--tp` on `ggml_cuda` / `ggml_vulkan`; the encoders and VAE stay on GPU 0). Runs on the shared diffusion runtime: the DiT's graph programs run on the GGML backends and on the pure-C# `cpu` backend, where the managed tensor executor runs them and the text encoder, vision encoder and VAE are managed code (single process; `--tp` refused) |
| Qwen 3.5 / 3.6 family | [qwen35.md](qwen35.md) | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF); NextN MTP: [unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) (base-repo Qwen3.6 GGUFs strip the NextN block and silently fall back to standard decode) | `Qwen35RuntimeModel` (shared decoder runtime, every backend) | `qwen35`, `qwen35moe`, `qwen3next` | Text, image, video (`video_url`) | Yes | Yes | Slots on the shared runtime (every backend); K/V and recurrent state per slot | One graph per step (gated attention, Gated DeltaNet with its in-projection packed where the types match, dense or routed-expert FFN with host seams); embedded NextN and DFlash/DFlash2 speculation; `--tp`, `--layer-split`, their hybrid and multi-node pipelines; dense NVFP4 on `cuda`'s FP4 kernels; fused vision encoder blocks |
| Qwen3-VL | [qwen3vl.md](qwen3vl.md) | [Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF) (`Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf`) | `Qwen3VLModel` (shared decoder runtime, every backend) | `qwen3vl`, `qwen3vlmoe` | Text, image, video (`video_url`) | Thinking checkpoints only | Yes (Hermes JSON) | Slots on the shared runtime (every backend) | One graph per step (QK-norm before a full-width NeoX rotary, interleaved M-RoPE for media rows, dense or routed-expert FFN with host seams); DeepStack: the tower's three extra mergers run in its merged graph and join the residual stream after decoder layers 0-2 at the media rows; `--tp`, `--layer-split`, their hybrid; weight-free n-gram speculation |
| Bonsai2 27B | [bonsai2.md](bonsai2.md) | Local `Ternary-Bonsai-2-27B-PQ2_0.gguf` / `PTQ1_0.gguf`; exact hashes in the card | `Qwen35RuntimeModel` | `qwen35` plus `prism.hadamard.*` | Text, image with companion projector | Yes | Yes | Qwen 3.5 per-sequence KV/recurrent state; single-device GGML | Lossless publisher-format repacking and TensorSharp-owned signed Hadamard transforms; on `ggml_metal` the 27B dense hybrid geometry it shares with Qwen3.8-27B prefills in 512-token chunks by default (`TS_PREFILL_CHUNK` overrides); see validation scope in the card |
| GPT OSS | [gptoss.md](gptoss.md) | [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) | `GptOssRuntimeModel` (shared decoder runtime) | `gptoss`, `gpt-oss` | Text | Yes (always) | Yes | **Default** on every backend: the shared runtime's batched slots (each request's own device-resident K/V, a 768-cell ring for each sliding-window layer), also under `--tp` and `--layer-split`. | Whole-forward graphs on every executor, attention sinks as an operand of the attention op, routed experts via `mul_mat_id` + `add_id` + `swiglu_oai`, MXFP4 expert weights, expert offload on every backend, n-gram and DFlash speculation |
| Nemotron-H | [nemotron.md](nemotron.md) | [bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF](https://huggingface.co/bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF); Omni: [unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF) (+ `mmproj-BF16.gguf` for image); Nemotron 3.5 Lightning: [unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | `NemotronRuntimeModel` (shared decoder runtime) | `nemotron_h`, `nemotron_h_moe`, `nemotron_h_omni` | Text, image (Omni-class); audio only with a companion GGUF carrying the Parakeet tower | Yes | Yes | **Default** on every backend: the shared runtime's batched slots (each slot's Mamba-2 conv window and SSM state, paged K/V for the attention layers), also under `--tp` and `--layer-split`. | Mamba2 + attention + MoE FFN hybrid stack, one graph per step (Mamba-2 scan via `ggml_ssm_scan` on GGML), routed experts via `ggml_mul_mat_id`, expert offload on one device, RADIO/v2_vl image encoder, Parakeet/FastConformer audio tower (it runs only when a companion GGUF carrying it is loaded through `--mmproj` or `TS_NEMOTRON_AUDIO_MMPROJ`; the public GGUF distributions ship none) |
| Mistral 3 | [mistral3.md](mistral3.md) | [bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF) | `Mistral3Model` | `mistral3` (plus `llama`-labelled Mistral Small 3.x files) | Text, image | No | No | **Default** — the shared decoder runtime's batched forward (every placement). End-to-end validated on Ministral-3-14B; native paged-attention kernel is ~21% faster than the per-seq path on long context. | YaRN-corrected RoPE with position-dependent Q scaling, fused QKV / gate_up, Pixtral vision encoder |
| Mistral 5 | [mistral5.md](mistral5.md) | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | `NemoChonkRuntimeModel` | `nemochonk` | Text, image | Yes (`[THINK]`, always on; low / high / xhigh) | Yes (`[TOOL_CALLS]name[ARGS]{…}`, grammar-enforced `tool_choice`) | **Default** — the shared decoder runtime's batched forward (every placement) | Gated delta-product linear attention, sparse one-K/V-head attention, 512 latent experts and three residual streams on kernels of its own for ggml_metal and ggml_cuda; MTP head and DFlash2 drafter; Pixtral-style vision tower |
| Hunyuan Dense | [hunyuan-dense.md](hunyuan-dense.md) | Tencent dense Hunyuan GGUFs declaring `hunyuan-dense`, e.g. the Hy-MT2 releases (`tencent/Hy-MT2-1.8B` supplies the reference chat template) | [`HunyuanDenseModel`](../../TensorSharp.Models/Models/HunyuanDense/HunyuanDenseModel.cs) | `hunyuan-dense` | Text | No | No (the protocol renders neither tool declarations nor tool results) | **Default** (`IBatchedPagedModel` over the generic per-op kernels; a `q8_0` / `q4_0` KV cache selects the K/V-snapshot swap path) | Shared decoder runtime: QKV and gate/up fusion at load, `--tp`, `--layer-split` and their hybrid with batched serving in every placement; no fused whole-model graph yet |
| LFM3 / LFM3-Omni | [lfm3.md](lfm3.md) | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [LiquidAI/LFM3-Omni-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF) (+ `mmproj-LFM3-Omni-2B-Q8_0.gguf`); pinned in `config/lfm3-*.json` | `Lfm3RuntimeModel` (shared decoder runtime) | `lfm3` | Text; Omni: image, video, audio in with its projector | Yes (1.7B) | Yes (Qwen3-Coder XML) | Shared decoder runtime slots; the short-conv state is per sequence and reused by exact prefix only | Hybrid gated short-conv + GQA attention (5 sliding-window layers), sigmoid attention output gate, NVFP4 FFN checkpoint; chat protocol matched byte for byte to llama.cpp's renders; generation not yet validated |
| Sophon-Realtime (dense Qwen3) | [sophon-realtime.md](sophon-realtime.md) | [Xylolabs/Sophon-Realtime-4B-Flash-GGUF](https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF) + the project's ear, talker, codec and voices; pinned in `config/sophon-realtime-4b-flash*.json` | [`Qwen3Model`](../../TensorSharp.Models/Models/Qwen3/Qwen3Model.cs) (shared decoder runtime) | `qwen3` | Text; Sophon: speech in and out | Yes (off by default) | Yes (Qwen JSON; weak in the 4B) | Shared decoder runtime slots; the talker's own batch of 80 ms frames shares the device with them | The thinker decodes while a Qwen3-TTS talker reads its text; the end of a turn is judged from the logits after `<|audio|>` rows; the codec's SnakeBeta activation is the graph operation `Snake` on every executor |
| Sophon-Realtime v2 29B | [sophon-realtime-v2.md](sophon-realtime-v2.md) | [adventists-ai/Sophon-Realtime-v2-29B-GGUF](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF) + the project's ear, picture encoder, talker, codec and vocabulary; pinned in `config/sophon-realtime-v2-29b*.json` | [`Qwen35RuntimeModel`](../../TensorSharp.Models/Models/Qwen35/Runtime/Qwen35RuntimeModel.Sophon.cs) (shared decoder runtime) | `qwen35` with the tag `duplexjev` | Text, images; speech in and out | Yes (while it speaks in a live conversation; elsewhere off by default) | Yes (Qwen XML), in live conversations too | Shared decoder runtime slots: a reply is several requests over one conversation, and prompts with clips share their steps; the talker's own batch of 80 ms frames shares the device with them | One request thinks while others write the reply clause by clause from the thought so far; the end of a turn is judged within the conversation; delta-net states kept after the user's speech and after the thought so far |
| Muse Spark | [muse-spark.md](muse-spark.md) | [unsloth/Muse-Spark-Open-816B-A42B-GGUF](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF) | `MuseSparkModel` | `muse-spark`, `muse_spark` | Text, image with matching Spark projector; no audio | Yes | Yes | **Default** on `ggml_cuda`/`ggml_vulkan` (native executor: batched decode and batched text prefill over per-sequence slots); per-op path: packed paged text with F32 KV | Native whole-model executor (one GGML graph per micro-batch over every GPU and the CPU), per-stack expert placement, NUMA-local host experts, sliding-window KV rings, prefix checkpoints shared across conversations, n-gram speculation. Pipelined layer-split prefill and native tensor parallelism (`--tp N` on `ggml_cuda`). On 10x A40 with UD-IQ3_XXS: layer split prefills 2.07x / 1.63x faster than llama.cpp (4K / 16K) at equal decode; `--tp 10` decodes 1.40x llama.cpp's `-sm tensor` ([report](../perf/muse-spark-vs-llama-cpp.md)). |
| MiniMax-M3.1-Flash | [minimax-m3.md](minimax-m3.md) | [unsloth/MiniMax-M3.1-Flash-GGUF](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) `UD-Q4_K_XL/` (seven shards, 232.3 GiB; point `--model` at the `-00001-of-` shard). The repository has no mmproj or DSpark drafter yet: both are converted from [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) ([card](minimax-m3.md#make-the-vision-projector-and-the-dspark-drafter)) | `MiniMaxM3Model` over a native whole-model executor | `minimax-m3`, `minimax_m3` | Text, image with the converted `minimax_m3` projector, video as sampled frames; audio refused | Yes (adaptive; `think` forces it on, no off switch) | Yes (namespaced XML; grammar-enforced `tool_choice` required / named) | **Default** (native executor: batched decode and batched text prefill over per-sequence F16 slots) | Native whole-model executor on `ggml_cuda` (`ggml_cpu` as a correctness path; other backends refused): MiniMax Sparse Attention on every layer, exact dense below 2048 and TensorSharp CUDA MSA kernels above, NVFP4 experts with per-expert scales, pipelined layer-split prefill, host experts (`--n-cpu-moe`, `TS_MINIMAX_M3_CPU_MOE=auto`), native tensor parallelism (`--tp N` on ggml's meta backend, attention and caches mirrored, FFN split), prefix checkpoints, DSpark block drafting (layer split). On 8x A40 against llama.cpp: 32K-token server prefill 6.43x, decode at 4K depth 1.24x, DSpark decode 1.25x ([measurements](../benchmarks.md#minimax-m31-flash-on-eight-a40-gpus)) |
| Raon-1 nano | [raon.md](raon.md) | [KRAFTON Q8_0](https://huggingface.co/KRAFTON/Raon-1-nano-gguf) | `RaonRuntimeModel` | `raon1nano` | Text | Yes | Qwen XML parser, end-to-end check pending | Shared runtime slots | RDA/MLA with PLE. Layer split on `ggml_cuda` and `ggml_vulkan`. No TP or NextN. |
| Inkling 2 Mini | [inkling2.md](inkling2.md) | [ggml-org Q8_0 / IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | `Inkling2RuntimeModel` | `inkling2`, `inkling2_loop` | Text, image with projector | Yes | Yes | Shared runtime slots | Single-device looped MoE, DSpark or DFlash2 with `--draft-model`. |
| Muse-Glimmer | [muse-glimmer.md](muse-glimmer.md) | [1.0](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF), [1.5 INT4](../../config/muse-glimmer-1.5-30b.json) | `MuseGlimmerRuntimeModel` | `muse-glimmer`, `muse_glimmer` | Text, image, video on 1.5 | Yes | ATEM | Continuous batching, prefix reuse and checkpoints | Interleaved SWA and NoPE full attention. Layer split, TP (at most 2) and hybrid placement. DFlash / DFlash2 drafting on supported placements. |
| MiniMax-H3-Image | [Card and license](minimax-h3-image.md) | [Q4_K_M preset](../../config/minimax-h3-image-q4km.json) | `MiniMaxH3ImageDiffusionModel` | `minimax-h3-image`, `minimax_h3_image`, tensor detection | Text to image and masked or reference edits | No | No | — | Layer split on `cuda` and `ggml_cuda`, TP on `cuda`. |
| MiniMax-H3 | [minimax-h3.md](minimax-h3.md) | The single TensorSharp config and the TensorAgent catalog download both denoisers; chat and Video Studio switch modes without reloading shared components. Denoisers (separate checkpoints, not settings): `minimax_h3_fl2va_pruned-Q4_K.gguf` (text + keyframes) and `minimax_h3_ref2va_pruned-Q4_K.gguf` (text + references), plus the shared Qwen3-VL-32B text encoder `qwen3vl_32b_minimax_h3-Q4_K_M.gguf`, all from [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF); `minimax_h3_video_vae_fp16.safetensors` and `minimax_h3_audio_vae_fp32.safetensors` (omit for silent video) from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). The config also fetches the tokenizer files (`vocab.json`, `merges.txt`, `tokenizer_config.json`) from [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe/processor); manual installs may use `TS_VIDEO_TOKENIZER` | `MiniMaxH3Model` (+ `MiniMaxH3Family` on the diffusion runtime's `DiffusionVideoPipeline`) | `minimax-h3`, `minimax_h3` — **but neither published GGUF carries any metadata at all**, so `ModelBase.Create()` recognises H3 from its tensor table (`MiniMaxH3Architecture.DetectFromTensors`) instead of an architecture string | Video **+ native 32 kHz stereo audio** out, generated together in one packed latent (text → video, image → video, first/last frame, reference → video) | No | No | None — `Forward()` throws; generation runs through `GenerateVideo()` | Native graph paths on `ggml_cpu`/`ggml_cuda`/`ggml_metal` and direct paths on `cpu`/`cuda`/`mlx`; corrected component gates exercised on all six. Direct CUDA has independent same-weight full 50-block F32 and matched-input one-step stereo waveform evidence. H3-only bounded quantized projections and BF16-weight projections default to pedantic F32. Latest two-round 20-step before/after process checks preserve exact RGB/audio, with 5.0% lower Metal latency, 12.5% lower MLX latency and 19.0% lower direct CUDA latency at equal precision; the 1.3% native CUDA difference is not a meaningful gain. Whole-process timings include loading/codecs and uncontrolled caches; component and full-generation evidence are separate in the card. Earlier Metal 2.4×/1.7× generation claims are superseded by no-RoPE text refinement and corrected audio carrier/endpoint math. CFG 1, learned AdaLN, continuous three-axis trunk RoPE, tiled/chunked video VAE and scoped stage residency. |
| LTX 2.5 Distilled | [ltx-2.5.md](ltx-2.5.md) | Pinned UD-Q4_K_XL denoiser, custom Gemma 4 with projections and embedded tokenizer, convolutional video VAE, x2 latent upscaler and audio VAE from the shipped preset (43.08 GB); optional gated Ingredients IC-LoRA adds 1.31 GB | `Ltx25Model` + `Ltx25Family` (diffusion runtime) | `ltx-2.5` (+ aliases/tensor detection) | Text/image→video + 48 kHz stereo audio | No | No | None; `GenerateVideo()` serializes generation | Native CUDA/MLX; BF16 prompt boundaries, the publisher's two-stage recipe (eight ancestral Euler steps at half size, x2 latent upscale, three refinement steps at CFG 1, full 48-block AV sampling), streamed prompt/VAE weights, retained denoiser and bounded prompt caches; experimental 48 GB tier; first/last/timed image keyframes and optional Ingredients identity sheets; no reference-video/audio path; `--layer-split N` on `cuda` splits the denoiser's blocks over GPUs as whole-block stages, and `--tp N` on `cuda` shards every block by heads and feed-forward width (not both at once) |
| Whisper | [whisper.md](whisper.md) | [Converter](../../eng/audio-models/whisper_to_gguf.py) | `WhisperModel` | `whisper` | Speech to text | — | — | — | `cpu`, `cuda` |
| Kokoro-82M | [kokoro.md](kokoro.md) | [Converter](../../eng/audio-models/kokoro_to_gguf.py) | `KokoroModel` | `kokoro` | Mandarin or phonemes to speech | — | — | — | `cpu` |
| ACE-Step 1.5 | [ace-step.md](ace-step.md) | [Converter](../../eng/audio-models/acestep_to_gguf.py) | `AceStepModel` | `ace-step-1.5` | Music from text and lyrics | — | — | — | `cpu`, `cuda` |
| Wan video | [wan.md](wan.md) | Base: [QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF), [QuantStack/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF), [city96/Wan2.1-T2V-14B-gguf](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf). **Step-distilled (25× less denoising work, same flags):** [hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF), [jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF](https://huggingface.co/jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF). (+ UMT5-XXL encoder and video VAE, see the card) | `WanVideoModel` (+ `WanFamily` on `DiffusionVideoPipeline`) | `wan`, `wan2.1`, `wan2.2` | Video out (text -> video, image -> video) | No | No | None - `Forward()` throws; generation runs through `GenerateVideo()` and is serialized | Step-distilled checkpoints auto-detected from the DiT file name (100 DiT passes -> 4; M5 Pro 1088x832x121f: 3 h 30 m -> 17 m 30 s), one `GraphProgram` per denoise step on the shared diffusion runtime (on GGML one resident-weight ggml graph, CUDA-graph-captured, flash attention over F16 keys/values -- 2.02x at 27 k tokens, per-token-timestep modulation for TI2V i2v), `--cfg-cache-stride` guidance reuse (1.30x / 1.43x on base checkpoints), unmerged `--lora` plug-ins (Turbo and Lightning distillations on the base checkpoints, per-expert on A14B), causal 3D video VAE encode and decode each as a single graph with the convs on MPSGraph on Metal (VAE decode 1.99x), A14B's two 14B experts hot-swapped at the timestep boundary, stagewise VRAM handoff (TE -> DiT -> VAE), memory-sized im2col budget and 720p decode tiling |

## Backend notes

Model code is intentionally backend-agnostic. `ModelBase` selects tensor
storage through `BackendType` and the registered execution plan, then delegates
the actual ops to the backend that owns those allocators:

| Backend type | Package | Notes |
|---|---|---|
| `Cpu` | `TensorSharp.Core` | Pure managed tensors with SIMD/managed quantized fast paths (RMSNorm, RoPE, softmax, fused activations, GEMM, dequant). The quantized matmuls run on a persistent worker pool (`TensorSharp.Models/CpuWorkerPool.cs`) rather than a per-matmul `Parallel.For`, which is what lets decode scale past a handful of cores; it is sized at half the usable CPUs on purpose, and `TS_CPU_*` tunes it. Quantized weights are bound zero-copy from the GGUF mapping — the same file-backed binding the GGML backends already used — instead of being copied into fresh anonymous memory at load. `ManagedQuantizedOps` also covers `IQ2_XS` and `IQ4_XS` (managed dequantizers plus entry into the CPU quantized-storage matrix, so they stay quantized instead of expanding to F32 at load), and has direct `IQ2_XS x Q8_K` and `IQ3_XXS x Q8_K` dot kernels with AVX2 paths. Families whose generation path bypasses the ggml graph (Wan, MiniMax-H3) share the direct primitives in `TensorSharp.Models/Direct/`. |
| `Cuda` | `TensorSharp.Backends.Cuda` | Direct CUDA Driver-API allocator and storage, cuBLAS GEMM, PTX kernels for hot ops (RMSNorm, softmax, RoPE/RoPEEx, SDPA, GQA prefill/decode, causal mask, gather/concat, activation fusions), native quantized matmul / get_rows for supported quant types, CPU fallback for ops that are not yet implemented. |
| `Mlx` | `TensorSharp.Backends.MLX` | Apple Silicon `mlx-c` bridge with quantized / fused / compiled kernels, async worker dispatch, MoE expert offload, and a CPU fallback layer. Requires `libmlxc`. |
| `GgmlCpu` / `GgmlMetal` / `GgmlCuda` / `GgmlVulkan` | `TensorSharp.Backends.GGML` + `TensorSharp.GGML.Native` | Native ggml bridge with quantized graph dispatch and platform backends. mmap-backed quantized weights are bound zero-copy through host-pointer buffers. Includes the paged-attention kernel (`TSGgml_PagedAttentionForward`) that powers the batched / paged execution path. |

When a card mentions a fused GGML kernel (for example `Gemma4ModelDecode`,
`Gemma4LayerPrefill`, or `MoEExpertsSwiGLUResidual`), the kernel is compiled from
`TensorSharp.GGML.Native/ggml_ops_*.cpp` and exposed through
`TensorSharp.Backends.GGML/GgmlBasicOps.cs`. The native bridge is the place to
look when a fused path engages on GGML CPU / Metal / CUDA but not on the pure
managed CPU or direct CUDA backends.

## Continuous batching & paged KV cache

All autoregressive architectures listed above run through the shared
`InferenceEngine` + `ContinuousBatchScheduler` + `BatchExecutor` stack documented
in [`docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md`](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md).
Models that implement `IBatchedPagedModel.ForwardBatch` execute one batched
forward per scheduler step (with `slotMapping`-based K/V scatter into a
shared paged buffer and per-sequence attention via the native paged kernel).
The shared decoder batches per-request slots, while other families may use
native slots or a per-sequence KV-swap fallback.
Prompt-prefix reuse on every autoregressive family in the matrix goes through the
engine's Radix prefix cache, which is on by default (`TS_SCHED_PREFIX_CACHE=0` or
`--no-prefix-cache` disables reuse).
DiffusionGemma does not support autoregressive `Forward()`, so it uses
`DiffusionGemmaSampler` and the server-side `DiffusionBatchScheduler` instead.
Its [Jev decision API](jev.md) reads typed answer probabilities directly from a
seeded canvas with one denoising step and a selected-label output projection, over
a state that may include images, uploaded documents, sampled video frames and
configured ASR transcripts as well as text.
Qwen-Image-2.1 is likewise not autoregressive: `Forward()` throws, generation runs
through `QwenImage21DiffusionModel.GenerateImage()` and editing through
`QwenImage21DiffusionModel.EditImage()` over the shared diffusion runtime's
FlowMatch-Euler loop, and concurrent
requests are serialized (the diffusion nets are not thread-safe).
The opt-in env vars are summarised in the matrix above and in the project root
README.

The CLI and server use the same [speculative decoding](../speculative_decoding.md)
options. With no external drafter, `--spec` loads a supported embedded head,
including NextN in Unsloth Qwen4 and GLM-5.3-Flash. A matching `--draft-model`
also enables speculation when supplied by a preset. Use `--no-spec` for plain
decoding, or `--spec --spec-type ngram` for weight-free prompt lookup on a
compatible model. Concurrent drafting and placement limits depend on the model.

## Architecture comparison

| Feature | Gemma 4 | DiffusionGemma | Qwen 3.5 / 3.6 family | GPT OSS | Nemotron-H | Mistral 3 | Muse-Glimmer |
|---|---|---|---|---|---|---|---|
| Layer type | Dense / MoE | Gemma-4-derived MoE encoder/decoder | Hybrid (Attn + Recurrent) ± MoE | MoE | Hybrid (Mamba2 + Attn + FFN, dense or MoE) | Dense | Dense (52 layers, 32 Q / 2 KV heads) |
| Attention | SWA + Global | Region-aware prompt/canvas attention | Full GQA + Sigmoid Gate | SWA-128 (even layers) + full, both with sinks | Full GQA (no RoPE) | Full GQA | Interleaved SWA-2048 + full NoPE layers (39 + 13), sigmoid attention output gate |
| FFN activation | GeGLU | Dense GeGLU + top-8 MoE | SwiGLU | SiLUAlphaLimit (clamped GLU) | ReLU² | SwiGLU | SwiGLU |
| RoPE variant | NeoX + proportional / partial | NeoX, local/global bases | NeoX / MRoPE | NeoX + YaRN | None | GPT-J + YaRN | ggml NORM (interleaved pairs) on the SWA layers only; the full layers are NoPE |
| QK-norm | Yes | Yes | Yes | No | No | No | Yes (per-head; the Q norm carries the folded qk_scale_factor) |
| V-norm | Yes (unweighted) | Yes (unweighted) | No | No | No | No | No |
| Bias in projections | No | No | No | Yes (all linear) | No | No | No |
| Per-layer scaling | Yes | Encoder / decoder scalars | No | No | No | No | No (logit scale 0.19612 + tanh softcap 20.0 on the output instead) |
| Per-Layer Embedding (PLE) | Yes | No | No | No | No | No | No |
| KV sharing | Yes (tail layers) | Prompt-KV cache across denoising steps | No | No | No | No | No |
| Attention sinks | No | No | No | Yes | No | No | No |
| Circular KV cache | Yes (SWA layers) | No autoregressive KV | No | Yes (the shared runtime's 768-cell rings on the sliding-window layers, every backend) | No | No | 39 sliding-window layers, with 2,560 or 3,072 cells per ring depending on the backend |
| SSM / recurrent layers | No | No | Yes (GatedDeltaNet) | No | Yes (Mamba2) | No | No |
| Shared experts | No | No | Yes (qwen35moe / qwen3next) | No | Yes (optional) | No | No (dense FFN) |
| Latent bottleneck FFN | No | No | No | No | Yes (optional) | No | No |
| Position-dependent Q scaling | No | No | No | No | No | Yes (with YaRN) | No |
| Vision | Yes | Yes (Gemma 4's `gemma4v` tower, from an mmproj GGUF or the HF safetensors shard) | Yes | No | Yes (Omni) | Yes (Pixtral) | Yes (sparse-window 2D-RoPE ViT with 2×2 pixel shuffle) |
| Audio | Yes | No (refused) | No | No | Only with a companion GGUF carrying the Parakeet tower (`--mmproj` or `TS_NEMOTRON_AUDIO_MMPROJ`); the public Omni GGUFs ship none | No | No |
| Video | Yes | No | Yes (`video_url`) | No | No | No | 1.5 only |
| Thinking | Yes | No (not prompted) | Yes | Yes (always) | Yes | No | Yes (`assistant to=self` channel) |
| Tool calling | Yes | No (refused) | Yes | Yes | Yes | No | Yes (ATEM XML markup) |
| MTP / NextN speculative decoding | Yes (separate `gemma4-assistant` draft GGUF) | No | Yes: embedded NextN on Qwen 3.6 and Qwen 3.8-27B (`--spec`); a DFlash2 block drafter via `--draft-model` on Qwen 3.8-27B | gpt-oss-20b DFlash block drafter (separate GGUF via `--draft-model`) | Yes: the Nemotron 3.5 MTP head (the trunk's NextN block, or an MTP GGUF via `--draft-model`) and the Lightning DFlash / DSpark block drafters (`--draft-model`) | No | DFlash / DFlash2 (`--draft-model`) |
| Fused QKV | Yes | Yes | Mixed (gated `attn_q`; the recurrent in-projection packed into one product where its parts share a type) | Yes | Yes | Yes | No |
| Fused single-graph decode | One graph per step on the shared runtime | Yes (DiffusionModelDecode + lm-head tail) | Yes (one graph a step on the shared runtime; GGML backends replay the previous step's graph) | Yes (one graph a step on the shared runtime) | Yes (one graph a step on the shared runtime) | No | One graph per step on graph backends |
| Fused single-graph prefill | One graph per step on the shared runtime | Prompt-KV prefill cache | Yes (one graph a prompt chunk on the shared runtime) | Yes (one graph a prompt chunk on the shared runtime) | Yes (one graph a prompt chunk on the shared runtime) | No | One graph per step on graph backends |
| Batched GPU MoE | Yes for all-MoE variants (fused whole-model MoE decode/verify); mixed dense+MoE pending | Fused per-canvas MoE; concurrent requests batched by diffusion scheduler | Yes (routed experts and the gated shared expert in the step's graph) | Yes (routed experts via `mul_mat_id` + `add_id` in the step's graph) | Yes | n/a | n/a (dense FFN) |
| Fused vision encoder | Yes (`Gemma4VisionTower`: one graph program on every backend) | Yes (Gemma 4's `Gemma4VisionTower`) | Yes (`QwenVLVisionTower`: one graph program on every backend; tensor-core attention and fused linears on CUDA) | n/a | Standard (RADIO ViT) | Standard (Pixtral) | Yes (fused vision block + flash attention on CUDA) |
| Output parser | `Gemma4OutputParser` (always required) | `Gemma4OutputParser` (always required) | `Qwen35OutputParser` | `HarmonyOutputParser` (always required) | `ChatMlOutputParser` | `PassthroughOutputParser` | `MuseGlimmerOutputParser` (always required) |

## Adding a new architecture

When you add a new model:

1. Create `TensorSharp.Models/Models/<Name>/<Name>Model.cs` inheriting
   `ModelBase`.
2. In the constructor: read GGUF metadata via `_gguf.GetXxx()`, call
   `ParseBaseConfig()` and `ParseTokenizer()`, call `LoadWeights()`, fuse
   weights, then initialize caches.
3. Implement `Forward(int[] tokens) → float[]` for autoregressive models:
   embedding → optional multimodal injection → transformer blocks → final norm
   → LM head → logit copy. For diffusion models, document the alternate sampler
   entry point and make unsupported autoregressive paths explicit.
4. Implement `ResetKVCache()` and `Dispose()`. Implement `TruncateKVCache()`
   when KV-cache reuse is supported.
5. Declare the architecture plug-in in
   `TensorSharp.Models/Models/<Name>/<Name>Architecture.cs` -- a
   `ModelArchitectureDescriptor` with the GGUF `general.architecture` aliases,
   the factory, and anything non-default (multi-GPU mode and why, mmproj
   companion file hints, a tensor-based detector for metadata-free GGUFs,
   process-wide native tunables) -- then add ONE line for it to
   `TensorSharp.Models/Architecture/BuiltInArchitectures.cs`. There is no switch
   to extend: `ModelBase.Create()` resolves through `ModelArchitectureRegistry`.
6. If the model is multimodal, implement the capability interfaces on it:
   `IVisionCapableModel` (load the tower, receive an embedding span) and
   `IMultimodalPromptExpander` (expand your own placeholders, through the
   injector's `IMultimodalPromptContext`), plus
   `IAudioCapableModel` / `IAudioEncoderLoader` / `IMRoPEPositionSink` as
   applicable. `ModelMultimodalInjector` owns all the generic bookkeeping and
   names no model types, so nothing there needs editing.
7. If the model has its own chat format, add ONE `ChatProtocol` entry to
   `TensorSharp.Runtime/ChatProtocolRegistry.cs`. That single record carries the
   renderer, whether to bypass the GGUF's Jinja template, the media placeholder
   tokens, the `IOutputParser` (implemented in
   `TensorSharp.Runtime/OutputParser.cs`), whether that parser is mandatory,
   where a structured-output grammar may arm, the KV-cache generation suffix
   that keeps multi-turn prefix reuse working, and video-frame capping.
8. Add a card under `docs/models/<name>.md` (and `<name>_zh-cn.md` if you want
   bilingual coverage), update this README's matrix, and link the card from
   the project root README.
9. Update the capability gates (`_detect_capabilities` in
   `TensorSharp.Server.Host/testdata/test_multiturn.py`) if the model exposes new
   modalities, thinking, or tool capabilities.
<!-- preserved-index-detail:end -->
