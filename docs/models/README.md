# Choose a Model and Explore Its Architecture

[English](README.md) | [中文](README_zh-cn.md)

Start with the output you need, then check the model's inputs, weights and backend requirements. This page is a selection index; each family card retains its downloads, forward graph, implementation and validation details. Check source capabilities, passing measurements and released-package availability separately.

## Start with your task

| What you want to do | Next step |
|---|---|
| Run a first local text model | [Getting started](../getting_started.md) → [Gemma 4 E4B native-GGML lane](gemma4.md#verified-gemma-4-e4b-native-ggml-fast-path); add the matching projector for media input. |
| Use images, documents or tools in a chat | Choose a text family below, then check its modality, tool-protocol and backend limits. |
| Search text, code or media | [Embedding guide](../embeddings.md): Snowflake, MiniLM and EmbeddingGemma 2 output vectors; media support depends on the encoder. |
| Generate or edit images | [Qwen-Image-2.1](qwenimage21.md) or [MiniMax-H3-Image](minimax-h3-image.md). Check the model card for reference formats and licensing. |
| Generate video, with or without audio | [LTX 2.5](ltx-2.5.md), [MiniMax-H3](minimax-h3.md) or [Wan](wan.md); compare the outputs below. |
| Hold a spoken conversation with a model | [Sophon-Realtime-4B-Flash](sophon-realtime.md) or [v2 29B](sophon-realtime-v2.md), which thinks while it speaks and sees pictures, for Chinese and English, or [LFM3-Omni](lfm3.md#live-conversations); all answer on [`/v1/realtime`](../../TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime), OpenAI's Realtime protocol. |
| Transcribe speech, speak text, or make music | [Whisper](whisper.md), [Kokoro](kokoro.md) or [ACE-Step 1.5](ace-step.md); see the audio table below. |
| Get files for a model you have chosen | [Model downloads](../../MODEL_DOWNLOADS.md) and its card; check the named quantization, memory and companion files. |

## Reading support status

- **Implemented:** a code path exists; device and checkpoint coverage is stated in the card.
- **Conditional:** a particular variant, backend, companion file or setting is required.
- **Experimental:** the feature or model has explicit implementation or validation limits.
- **Fixture-only:** checks use small synthetic or component fixtures; they do not qualify a full checkpoint.
- **Measured:** evidence applies to the recorded checkpoint, hardware, workload and build.
- **Unsupported:** the feature is refused or unimplemented.

Media in the input column is content the model receives; the output column distinguishes text, decisions, images, video and vectors. Media usually requires the companion files named in the card. The table does not certify every device.

## Text, multimodal input and decisions

| Family / card | Inputs | Output / task | Conditions and evidence |
|---|---|---|---|
| [Gemma 4](gemma4.md) | Text, image, video, audio | Text | Conditional: matching projector for media. Start with the E4B Q8_0 native-GGML lane. |
| [Qwen 3.5 / 3.6 / 3.8 27B](qwen35.md) | Text, image, video | Text | Conditional: NextN needs a GGUF retaining its draft block; check variant and backend. |
| [Qwen3-VL](qwen3vl.md) | Text, image, video | Text | Conditional: media needs the matching projector (with its DeepStack mergers); media prompts run as whole-forward graphs. |
| [Qwen4-35B-A3B](qwen4.md) | Text, image, sampled video | Text | The Metal preset requests DFlash2. The CUDA base preset defaults to plain decode, with optional embedded MTP (`--spec`) or DFlash2. Local BF16 and ModelOpt NVFP4 Safetensors also load. |
| [Qwen 3.8 Flash Next](qwen38-flash-next.md) | Text, image, video | Text | Conditional: memory placement, tensor parallelism and the separate MTP head depend on quantization/backend. |
| [Bonsai2 27B](bonsai2.md) | Text, image with projector | Text | Conditional: single-device GGML only. Recorded Metal and bounded CPU checks do not qualify other devices. |
| [GPT OSS](gptoss.md) | Text | Text | Implemented: thinking mode and tools. Speculation uses n-gram drafts or the separate gpt-oss-20b DFlash block drafter; check the card for backend and cache requirements. |
| [Nemotron-H / Omni](nemotron.md) | Text; image on Omni; conditional audio | Text | Conditional: audio needs a Parakeet companion absent from public GGUFs. Speculation uses n-gram drafts, the Nemotron 3.5 MTP head or the Lightning DFlash / DSpark block drafters. |
| [Mistral 3](mistral3.md) | Text, image | Text | Unsupported: explicit thinking mode and tools. Check the named checkpoint/backend coverage. |
| [Mistral 5](mistral5.md) | Text, image | Text | Implemented: reasoning (always on; low, high or xhigh) and tools. Speculation uses the MTP head, a DFlash2 drafter or n-gram drafts. The published checkpoint ran on Metal, CUDA and Vulkan; MLX and the CPU backends ran synthetic ones only. |
| [Hunyuan Dense](hunyuan-dense.md) | Text | Text | Text only, no tools. Tensor parallelism, layer split and hybrid placement have simulated-device checks. |
| [Inkling 2 Mini](inkling2.md) | Text, image with projector | Text | Single-device looped MoE with reasoning and tools. Optional DSpark or DFlash2 drafter. |
| [Raon-1 nano](raon.md) | Text | Text | Implemented: whole-forward graphs on `cpu` and the GGML backends, on one device or `--layer-split N` stages; Q8_0 checked against Transformers on `ggml_cuda`, `ggml_cpu` and `cpu`. |
| [LFM3 / LFM3-Omni](lfm3.md) | Text; image, video, audio on Omni with its projector | Text; speech on Omni (TTS, spoken chat replies, live conversations) | Conditional: the chat protocol and Omni image, video and audio input are checked against llama.cpp end to end (Metal, MLX, the CPU lanes, and ggml_cuda, direct CUDA and ggml_vulkan on an NVIDIA A40; the text server's scenarios also on an RTX PRO 4500). The NVFP4 config's FP4 tensor-core route (Blackwell) ran on that RTX PRO 4500 (sm_120). |
| [Sophon-Realtime-4B-Flash](sophon-realtime.md) | Text, speech | Text, 24 kHz speech | Conditional: speech needs the ear, the talker and its codec, which the presets download. Compared with the project's own server on an A40 (`ggml_cuda`, `cuda`, `ggml_vulkan`) and on an M5 Pro (`ggml_metal`, `mlx`, `ggml_cpu`). One device. |
| [Sophon-Realtime v2 29B](sophon-realtime-v2.md) | Text, speech, images | Text, 24 kHz speech | Conditional: speech needs the ear, the talker, its codec and its vocabulary, and images the picture encoder; the presets download them all. Compared with the project's own server on an A40 (`ggml_cuda`) and run on an M5 Pro (`ggml_metal`). One device. |
| [GLM 5.x](glm.md) | Text; image only on 5.3-Flash | Text | GLM-5.2/5.3 use `glm-dsa`, where NextN excludes active TP. GLM-5.3-Flash uses the shared decoder with optional NextN, hybrid placement and multi-node `ggml_cuda`. |
| [DeepSeek V4.1 Flash 1214](deepseek41.md#run-the-1214-preset) | Text, image/video with projector | Text | A40 checks cover CUDA tensor parallelism and layer split, and Vulkan expert tiers. The preset includes the Q8_0 DSpark drafter. |
| [Muse Spark](muse-spark.md) | Text, image with Spark projector | Text | Conditional: multi-GPU or large host memory. Recorded CUDA measurements do not qualify every backend; audio is unsupported. |
| [MiniMax-M3.1-Flash](minimax-m3.md) | Text, image with a converted projector | Text | Conditional: `ggml_cuda` and several GPUs (232 GiB UD-Q4_K_XL); the projector and DSpark drafter must be converted. Recorded 8x A40 measurements do not qualify other backends; audio is unsupported. |
| [Muse-Glimmer](muse-glimmer.md) (1.0, 1.5) | Text, images and, on 1.5, video | Text | The [1.5 preset](../../config/muse-glimmer-1.5-30b.json) includes the matching projector and DFlash2 drafter. Both versions support ATEM tools and continuous batching. |
| [DiffusionGemma](diffusiongemma.md) | Text, image | Text | Unsupported: chat audio, video_url and tools. Web UI video is supplied as sampled images. |
| [Jev (DiffusionGemma)](jev.md) | Text, images, extracted documents/frames/transcripts | Typed decisions | Conditional: sampled video and configured ASR transcripts; see ingestion and probability limits. |

DeepSeek 1017 defaults to approximate YOCO prefill; read its [quality and benchmark conditions](deepseek41.md#unsloths-deepseek-v41-flash-1017-ggufs) before choosing exact settings. Published Nemotron Omni companions omit the Parakeet audio tower. Jev's document, video and audio ingestion produces extracted content, sampled frames or transcripts; its card records the coverage limits.

## Image and video output

| Family / card | Inputs | Output / task | Conditions and evidence |
|---|---|---|---|
| [Qwen-Image-2.1](qwenimage21.md) | Text, optional reference/mask images | Images / image edits | Conditional: matching encoder/VAE and sampling recipe; component coverage varies by backend. |
| [MiniMax-H3-Image](minimax-h3-image.md) | Text, up to 16 references, optional edit mask | Images and edits, ~4 to 20 MP | Measured with real weights on `ggml_cuda`, `ggml_metal` and direct `cuda` (including two GPUs). See the license notice before use. |
| [LTX 2.5 Distilled](ltx-2.5.md) | Text, image keyframes; optional identity sheets | Video + 48 kHz stereo | Experimental: current two-stage recipe and companions; Vulkan is unsupported; multi-GPU is `--layer-split N` (whole-block denoiser stages) or `--tp N` (sharded denoiser blocks) on `cuda`. |
| [MiniMax-H3](minimax-h3.md) | Text, keyframes or reference media by checkpoint | Video + 32 kHz stereo | Conditional: distinct FL2VA/Ref2VA checkpoints. Component gates and whole-generation coverage differ. |
| [Wan 2.1 / 2.2](wan.md) | Text, image by variant | Video (no audio) | Conditional: variant-specific encoders/VAE, sampler and step schedule; multi-GPU is unsupported. |

## Audio

| Family / card | Inputs | Output / task | Conditions and evidence |
|---|---|---|---|
| [Sophon-Realtime-4B-Flash](sophon-realtime.md), [v2 29B](sophon-realtime-v2.md), [LFM3-Omni](lfm3.md#live-conversations) | Speech, live or from a file; text; images (v2 and LFM3-Omni) | Spoken and written replies, live conversations; v2 and LFM3-Omni also transcribe; Sophon-Realtime also speaks in [voices from recordings](sophon-realtime-v2.md#voices-from-recordings) | Chat models that hear and speak. Verified on the CUDA, Vulkan, Metal, MLX and `ggml_cpu` backends the cards name; the speech checked with Whisper. |
| [Whisper](whisper.md) | Speech, any length | Transcript with segment / word timestamps; translation on checkpoints trained for it | Verified: `cpu` and `cuda`; text identical to transformers on English and Mandarin long-form clips. |
| [Kokoro-82M](kokoro.md) | Mandarin text, or phonemes | 24 kHz speech | Verified: `cpu`; phonemes identical to Kokoro's pipeline. No English text front end yet. |
| [ACE-Step 1.5](ace-step.md) | Caption, lyrics, tempo / key / metre | 48 kHz stereo songs | Verified: `cuda` and `cpu` against ComfyUI stage by stage; reference audio not implemented. |

## Detailed reference and architecture development

<a id="what-every-card-contains"></a>
<a id="verified-start-lane"></a>
<a id="implementation-matrix"></a>
<a id="backend-notes"></a>
<a id="continuous-batching--paged-kv-cache"></a>
<a id="architecture-comparison"></a>
<a id="adding-a-new-architecture"></a>

The full [implementation matrix](capability-reference.md#implementation-matrix), [backend notes](capability-reference.md#backend-notes), [batching and cache details](capability-reference.md#continuous-batching--paged-kv-cache), [architecture comparison](capability-reference.md#architecture-comparison) and [new-architecture steps](capability-reference.md#adding-a-new-architecture) now live in the detailed reference in this directory. The original detailed material is retained there, while family cards remain the entry point for a single model.

For speed comparisons, read the [latest scoped benchmarks](../benchmarks.md). Before deployment, check [project status](../PROJECT_STATUS.md) and [backend/feature support](../supported_models.md). For a continuous path from tensors to inference, see the [companion book guide](../BOOK.md).
