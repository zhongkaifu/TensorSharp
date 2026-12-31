# Model Architecture Cards

[English](model_cards.md) | [中文](model_cards_zh-cn.md)

Use the table below to find an architecture, [choose a model by task](models/README.md)
or compare [implementation and backend requirements](models/capability-reference.md#implementation-matrix).
[Model downloads](../MODEL_DOWNLOADS.md) lists checkpoints, companion files and launch commands.

The [quick start](../README.md#quick-start) uses `gemma-4-E4B-it-Q8_0.gguf` from
[ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF).
Use `ggml_cuda`, `ggml_metal` or `ggml_vulkan`. Text needs only the model.
Image, video and audio also need the matching `mmproj`. The
[Gemma 4 checks](models/gemma4.md#verified-gemma-4-e4b-native-ggml-fast-path)
cover this model family and execution path. They do not establish a checksum for the benchmark input.

| Architecture | GGUF arch keys | What it does | English card | 中文卡片 |
|---|---|---|---|---|
| EmbeddingGemma 2 | `gemma-embedding2` | Bidirectional 8192-token embeddings for text/code and projector-backed images, audio and sampled video; 768/512/256/128 dimensions, six CPU/GPU execution routes with separate quality/performance scope | [Embedding guide](embeddings.md) | [嵌入指南](embeddings_zh-cn.md) |
| BERT / XLM-R embeddings | `bert` | Snowflake Arctic Embed L v2.0 and MiniLM sentence embeddings; dedicated `--embeddings` service and OpenAI/Ollama APIs | [Embedding guide](embeddings.md) | [嵌入指南](embeddings_zh-cn.md) |
| DeepSeek V4.1 Flash | `deepseek41` | Shared decoder with GGUF Engram tables, optional image/video projector and DSpark drafter. The 1214 preset has A40 serving results on `ggml_cuda` and `ggml_vulkan`. | [models/deepseek41.md](models/deepseek41.md) | [models/deepseek41_zh-cn.md](models/deepseek41_zh-cn.md) |
| GLM 5.x | `glm-dsa`, `glm_dsa`, `glm5next` | GLM-5.2 and GLM-5.3 use the text-only `glm-dsa` path. GLM-5.3-Flash uses the shared decoder with KDA/MLA, image input and optional NextN. | [models/glm.md](models/glm.md) | [models/glm_zh-cn.md](models/glm_zh-cn.md) |
| Gemma 4 | `gemma4` | Dense and MoE text + image + video + audio chat, thinking, tools; MTP speculative decoding with a separate `gemma4-assistant` draft GGUF | [models/gemma4.md](models/gemma4.md) | [models/gemma4_zh-cn.md](models/gemma4_zh-cn.md) |
| DiffusionGemma | `diffusion-gemma`, `diffusion_gemma` | Text **diffusion** generation — an EntropyBound denoising sampler instead of autoregressive decode — with image input through the Gemma-4 vision tower (audio and `video_url` video are refused; a Web UI video reaches it only as plain image frames). The same model serves the [Jev](models/jev.md) typed-decision API (`POST /v1/systemone`), which also accepts documents, sampled video frames and speech through a configured ASR companion | [models/diffusiongemma.md](models/diffusiongemma.md) | [models/diffusiongemma_zh-cn.md](models/diffusiongemma_zh-cn.md) |
| Qwen 3.5 / 3.6 family | `qwen35`, `qwen35moe`, `qwen3next` | Hybrid full-attention + GatedDeltaNet text + image chat, dense or MoE; Qwen 3.6 embeds a NextN draft block for speculative decoding | [models/qwen35.md](models/qwen35.md) | [models/qwen35_zh-cn.md](models/qwen35_zh-cn.md) |
| Qwen3-VL | `qwen3vl`, `qwen3vlmoe` | Dense and MoE chat with a DeepStack image/video projector and Hermes JSON tools. | [models/qwen3vl.md](models/qwen3vl.md) | [models/qwen3vl_zh-cn.md](models/qwen3vl_zh-cn.md) |
| Qwen4-35B-A3B | `qwen4exp` | 40 blocks and 256 experts. GGUF or local BF16 / ModelOpt NVFP4 Safetensors. Supported GGUF setups offer embedded MTP or a separate DFlash2 drafter. | [models/qwen4.md](models/qwen4.md) | [models/qwen4_zh-cn.md](models/qwen4_zh-cn.md) |
| Qwen 3.8 Flash Next | `qwen4exp` | Text, image and video chat on the shared decoder. Layer split, tensor parallelism and hybrid placement. Separate shared MTP head or DFlash2 drafter. The public loader excludes MLX. | [models/qwen38-flash-next.md](models/qwen38-flash-next.md) | [models/qwen38-flash-next_zh-cn.md](models/qwen38-flash-next_zh-cn.md) |
| Bonsai2 27B | `qwen35` plus `prism.hadamard.*` | Dense Qwen 3.5 hybrid with PRISM signed Hadamard rotations and PQ2_0 / PTQ1_0 low-bit weights, transcoded to Q2_0 at load; text + image with a companion projector; single-device GGML backends only | [models/bonsai2.md](models/bonsai2.md) | [models/bonsai2_zh-cn.md](models/bonsai2_zh-cn.md) |
| GPT OSS | `gptoss`, `gpt-oss` | MXFP4 MoE text model with attention sinks and Harmony thinking/tools | [models/gptoss.md](models/gptoss.md) | [models/gptoss_zh-cn.md](models/gptoss_zh-cn.md) |
| Nemotron-H | `nemotron_h`, `nemotron_h_moe`, `nemotron_h_omni` | Hybrid Mamba2 SSM + attention + (MoE) FFN text model; the Omni checkpoints add image input, and audio with a companion GGUF carrying the Parakeet tower. Runs on the shared decoder runtime; speculates with the Nemotron 3.5 MTP head, Nemotron 3.5 Lightning's published DFlash / DSpark block drafters or n-gram drafts | [models/nemotron.md](models/nemotron.md) | [models/nemotron_zh-cn.md](models/nemotron_zh-cn.md) |
| Mistral 3 | `mistral3` (and `llama`-labelled Mistral Small 3.x files) | Dense text + image chat with YaRN-corrected RoPE and the Pixtral vision encoder | [models/mistral3.md](models/mistral3.md) | [models/mistral3_zh-cn.md](models/mistral3_zh-cn.md) |
| Mistral 5 | `nemochonk` | Hybrid mixture of experts with text + image chat, reasoning and tools: gated delta products, sparse attention, 512 latent experts, three residual streams; MTP head and DFlash2 drafter | [models/mistral5.md](models/mistral5.md) | [models/mistral5_zh-cn.md](models/mistral5_zh-cn.md) |
| Hunyuan Dense | `hunyuan-dense` | Tencent's dense Hunyuan decoders, such as the Hy-MT2 releases; text only, no tools and no thinking; multi-GPU and batching from the shared decoder runtime | [models/hunyuan-dense.md](models/hunyuan-dense.md) | [models/hunyuan-dense_zh-cn.md](models/hunyuan-dense_zh-cn.md) |
| LFM3 / LFM3-Omni | `lfm3` | Liquid's LFM3-1.7B (reasoning, Qwen3-Coder XML tools) and LFM3-Omni-2B (image, video and audio in with its projector); pinned configs and TensorAgent entries; chat protocol matched byte for byte to llama.cpp | [models/lfm3.md](models/lfm3.md) | [models/lfm3_zh-cn.md](models/lfm3_zh-cn.md) |
| Sophon-Realtime | `qwen3` | Sophon-Realtime-4B-Flash: spoken conversations in Chinese and English over `/v1/realtime`; it judges the end of a turn itself and speaks while it writes, in its own voices or in some made from recordings; pinned configs and a TensorAgent entry | [models/sophon-realtime.md](models/sophon-realtime.md) | [models/sophon-realtime_zh-cn.md](models/sophon-realtime_zh-cn.md) |
| Sophon-Realtime v2 29B | `qwen35` | Spoken conversations over `/v1/realtime` in which a 27B model thinks while it speaks, with functions, pictures and transcripts; judges the end of a turn itself; voices from recordings; pinned configs and a TensorAgent entry | [models/sophon-realtime-v2.md](models/sophon-realtime-v2.md) | [models/sophon-realtime-v2_zh-cn.md](models/sophon-realtime-v2_zh-cn.md) |
| Raon-1 nano | `raon1nano` | Text-only RDA/MLA hybrid on CPU and GGML. The loader skips NextN weights in MTP files. | [models/raon.md](models/raon.md) | [models/raon_zh-cn.md](models/raon_zh-cn.md) |
| Inkling 2 Mini | `inkling2`, `inkling2_loop` | Looped MoE with reasoning, tool calls and still images on one device. | [models/inkling2.md](models/inkling2.md) | [models/inkling2_zh-cn.md](models/inkling2_zh-cn.md) |
| Muse-Glimmer | `muse-glimmer`, `muse_glimmer` | Text and image chat with reasoning and ATEM tools. Version 1.5 adds video input, four reasoning levels and a matching DFlash2 drafter. | [models/muse-glimmer.md](models/muse-glimmer.md) | [models/muse-glimmer_zh-cn.md](models/muse-glimmer_zh-cn.md) |
| Muse Spark | `muse-spark`, `muse_spark` | 816B-A42B sparse-MoE text + image chat with thinking and ATEM tools. On `ggml_cuda` / `ggml_vulkan` a native whole-model executor runs one GGML graph per micro-batch across every GPU and the CPU, with per-stack expert placement, NUMA-local host experts, pipelined layer-split prefill, batched decode/prefill and shared-prefix checkpoints; `--tp N` on `ggml_cuda` runs it through ggml's meta backend, while `TS_MUSE_SPARK_NATIVE=0` and `--tp N` on `ggml_vulkan` use the per-op path; n-gram speculation only | [models/muse-spark.md](models/muse-spark.md) | [models/muse-spark_zh-cn.md](models/muse-spark_zh-cn.md) |
| MiniMax-M3.1 | `minimax-m3`, `minimax_m3` | MiniMax-M3.1-Flash, a 428B-A23B sparse MoE with MiniMax Sparse Attention on every layer: text + image chat with adaptive thinking, namespaced-XML tools and grammar-enforced `tool_choice` / JSON mode. A native whole-model executor on `ggml_cuda` runs one GGML graph per micro-batch, with TensorSharp CUDA MSA kernels, pipelined layer-split prefill, host experts, batched decode/prefill and shared-prefix checkpoints; `--tp N` runs it through ggml's meta backend; DSpark block speculative decoding via a separate `--draft-model` GGUF on a layer split | [models/minimax-m3.md](models/minimax-m3.md) | [models/minimax-m3_zh-cn.md](models/minimax-m3_zh-cn.md) |
| Qwen-Image-2.1 | `qwen_image`, `qwen-image` | Text-to-image, reference-image and masked local editing; Qwen3-VL-8B encoder and dedicated 2.1 VAE; unmerged LoRA plug-ins, a default-on prefix KV cache, and diffusion-transformer tensor parallelism on GGML CUDA / Vulkan; also runs on the pure-C# `cpu` backend | [models/qwenimage21.md](models/qwenimage21.md) | [models/qwenimage21_zh-cn.md](models/qwenimage21_zh-cn.md) |
| MiniMax-H3-Image | `minimax-h3-image`, `minimax_h3_image` | Text to image, reference and masked editing. See the model card for license terms. | [models/minimax-h3-image.md](models/minimax-h3-image.md) | [models/minimax-h3-image_zh-cn.md](models/minimax-h3-image_zh-cn.md) |
| MiniMax-H3 | `minimax-h3`, `minimax_h3` | **Joint audio-video generation** — prompt (+ optional keyframes or references) → video **and native 32 kHz stereo audio generated together in one packed latent**, by a single diffusion transformer. Text-to-video, image-to-video, first/last frame and reference-to-video, all CFG-free at `--cfg 1.0`, with 20 steps by default; FL2VA takes optional LightX2V Turbo LoRA plug-ins that sample exactly 8 or 4 steps on a locked recipe (the 4-step recipe is inferred) | [models/minimax-h3.md](models/minimax-h3.md) | [models/minimax-h3_zh-cn.md](models/minimax-h3_zh-cn.md) |
| LTX 2.5 Distilled (experimental) | `ltx-2.5` (+ aliases/tensor detection) | Text/image→video + 48 kHz stereo audio; eight half-size ancestral Euler steps, x2 latent upscaling, three full-size refinement steps at CFG 1; first/last/timed keyframes and optional Ingredients identity references | [models/ltx-2.5.md](models/ltx-2.5.md) | [models/ltx-2.5_zh-cn.md](models/ltx-2.5_zh-cn.md) |
| Wan video | `wan`, `wan2.1`, `wan2.2` | **Video generation, video only** — prompt (+ optional first frame) → H.264 MP4, Wan 2.1 T2V and Wan 2.2 TI2V-5B / A14B; a step-distilled checkpoint turns the 100-DiT-pass recipe into 4 | [models/wan.md](models/wan.md) | [models/wan_zh-cn.md](models/wan_zh-cn.md) |
| Whisper | `whisper` | Transcription with segment and word timestamps on `cpu` and `cuda`. | [models/whisper.md](models/whisper.md) | [models/whisper_zh-cn.md](models/whisper_zh-cn.md) |
| Kokoro-82M | `kokoro` | Mandarin text or phonemes to 24 kHz mono speech on `cpu`. | [models/kokoro.md](models/kokoro.md) | [models/kokoro_zh-cn.md](models/kokoro_zh-cn.md) |
| ACE-Step 1.5 | `ace-step-1.5` | Generate 48 kHz stereo music from a caption and lyrics on `cuda` or `cpu`. | [models/ace-step.md](models/ace-step.md) | [models/ace-step_zh-cn.md](models/ace-step_zh-cn.md) |

Each card walks an engineer or researcher from "I have never heard of this
model" to "I can explain the forward graph and reproduce the inference path
in TensorSharp", covering:

1. Checked downloads and runnable CLI/server commands
2. Origin and intent (provider, GGUF arch keys, modalities, thinking, tools)
3. Model architecture (high-level block diagram, layer counts, per-layer heterogeneity)
4. Forward graph (the exact ordered list of ops, per-token decode and multi-token prefill)
5. Components in detail (attention, FFN/SSM, routing, normalization, RoPE flavor, vision/audio encoder)
6. Parameters and settings (GGUF metadata keys, weight tensor naming, dtype expectations)
7. TensorSharp implementation walkthrough
8. Prefill optimization
9. Decode optimization
10. Memory and KV cache strategy
11. Multimodal pipeline (when applicable)
12. Output parser and chat template
13. Optimization opportunities

When adding a new architecture, follow the checklist in
[`docs/models/README.md`](models/README.md#adding-a-new-architecture).
