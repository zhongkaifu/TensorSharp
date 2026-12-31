# TensorSharp

<p align="center">
  <img src="imgs/banner_1.png" alt="TensorSharp logo" width="320">
</p>

[English](README.md) | [中文](README_zh-cn.md)

<p align="center">
  <a href="https://www.infistar.cc/register?aff=TENSORSHARP&amp;ref_source=link"><img src="sponsors/infistar-en-compact-TensorSharp.png" width="760" alt="Paid sponsorship: TensorSharp × Infistar"></a><br>
  <sub>Paid sponsorship</sub>
</p>

**TensorSharp is a .NET 11 inference engine for local GGUF models and supported Safetensors checkpoints.** Run it on Windows, macOS or Linux through the CLI, browser chat, or Ollama/OpenAI/Anthropic-compatible APIs, or embed it in your own .NET application. Use managed C# CPU kernels or native CUDA, Metal and Vulkan backends, with support that varies by model.

Current source covers text and reasoning, multimodal input, embeddings, image generation/editing, video with audio, personal knowledge collections, and Agent Skills with code tools. TensorSharp also powers [TensorAgent](TensorAgent/README.md), the local app for iPhone, iPad, Mac and Windows. Start below, or check the [project status](docs/PROJECT_STATUS.md) for capabilities and validation limits.

<p align="center">
  <a href="https://trendshift.io/repositories/51351#achievements"><img src="https://trendshift.io/api/badge/repositories/51351" alt="TensorSharp on GitHub Trending: #2 Repository Of The Day" width="250" height="55"></a>
  <a href="https://trendshift.io/repositories/51351#achievements"><img src="https://trendshift.io/api/badge/trendshift/repositories/51351/daily?language=C%23" alt="TensorSharp on Trendshift: #5 C# Repository Of The Day" width="250" height="55"></a>
</p>

## Highlights

- **Local models, several interfaces.** One engine for CLI use, browser chat and Ollama/OpenAI/Anthropic-compatible APIs, across managed CPU and native accelerator backends.
- **Text and multimodal models.** Dense and MoE GGUF models, reasoning, image/audio input and document questions. See [Supported models](docs/supported_models.md) for each family's capabilities.
- **[Muse-Glimmer 1.5 30B](docs/models/muse-glimmer.md).** The [INT4 preset](config/muse-glimmer-1.5-30b.json) pairs the model with an image and video projector and a DFlash 2 drafter. See [speed and quality measurements on M5 Pro and RTX A5000](docs/perf/muse-glimmer-1.5-comparison.md).
- **[Qwen4-35B-A3B](docs/models/qwen4.md).** Load GGUF or a local Hugging Face snapshot with BF16 or ModelOpt NVFP4 text weights. The Metal preset includes DFlash2. The base CUDA preset uses plain decoding by default and accepts `--spec` for embedded MTP.
- **[Mistral 5 Nano](docs/models/mistral5.md).** A hybrid mixture of experts of 95B parameters, about 7B active, for text and images, with presets for a [48 GB Mac](config/mistral-5-nano.json) and a [48 GB NVIDIA GPU](config/mistral-5-nano-cuda.json).
- **Embeddings and media generation.** [EmbeddingGemma 2](docs/embeddings.md) provides text/code embeddings and optional image, audio and video inputs. Generate and edit images with [Qwen-Image-2.1 and Turbo](docs/models/qwenimage21.md), generate and edit images at roughly 4–20 MP with [MiniMax-H3-Image](docs/models/minimax-h3-image.md), or generate video with stereo audio using [LTX 2.5 Distilled](docs/models/ltx-2.5.md) (48 kHz) and [MiniMax-H3](docs/models/minimax-h3.md) (32 kHz).
- **Editable video projects.** [Video Studio](docs/video-studio.md) in WebUX Chat and TensorAgent shares a persistent multitrack editor, native generation jobs, reviewed agent proposals, undo/redo and local FFmpeg export. Long videos are made as chains of takes, each starting on the previous segment's last frame; reference photos keep a character in new shots. See the [validation matrix](docs/video-studio-validation.md) for tested models and platform limits.
- **Efficient serving.** Continuous batching and a paged, Radix prefix-shared KV cache are on by default. Speculative decoding and multi-GPU placement are available for supported models. See [Features](FEATURES.md).
- **Opt-in OpenTelemetry.** The server and the CLI can export traces, metrics and logs for chat, embeddings, tools, model loads, image and video generation and Video Studio jobs, over OTLP or directly to Azure Application Insights. Off by default; prompts and outputs stay out of exported data unless you opt in. See [Telemetry](USAGE.md#telemetry-opentelemetry) and the [ready-made backends](examples/opentelemetry/README.md).
- **Agent Skills and code tools.** `TensorSharp.AgentHost` adds file, shell and document workflows. The [17 bundled skills](docs/agent_skills.md) include research, documents, TDD, design interviews and handoff; `find-skills` searches, inspects and installs additional skills when network access is enabled. Server and TensorAgent chats also support [bounded sub-agent delegation](docs/multi_agent.md) with private workspaces and read-only defaults.
- **Personal knowledge collections.** [Upload files or nested folders, and import saved chats with their attachments and artifacts](docs/knowledge-system.md). Select collections per chat, retrieve cited excerpts with page/row/time locations, preview originals, or let code agents open full datasets. Local BM25 works by default; optional GGUF embeddings add semantic search, and compatible media models index images, audio and sampled video. Extraction status and warnings show coverage limits.
- **Steer an active response.** Submit a new instruction while the CLI, server Web UI or TensorAgent is reasoning or answering. The next response uses the conversation, partial output and your guidance; Stop remains available.
- **TensorAgent apps.** Local chat, attachments, skills and saved work on phones and desktops. See the [Mac/Windows installation guide](docs/tensoragent_desktop.md) and [app coverage notes](TensorAgent/README.md).

## Learn with the book

**Qwen inference and agentic runtimes**

<p align="center">
  <a href="https://www.amazon.com/dp/B0HJQ4VQ31"><img src="website/assets/building-llm-inference-engines-cover.jpg" alt="Building LLM Inference Engines and Agentic Runtimes from Scratch: Qwen Dense and MoE Models with TensorSharp and TensorAgent" width="190"></a>
</p>

**[Building LLM Inference Engines and Agentic Runtimes from Scratch: Qwen Dense and MoE Models with TensorSharp and TensorAgent](https://www.amazon.com/dp/B0HJQ4VQ31)**

Build Qwen dense/MoE inference and controlled agent workflows in C#. Follow tensors, tokenization, attention, expert routing, quantization, and caching through GPU acceleration, multimodal execution, tools, skills, sandboxed code, and desktop/mobile deployment with TensorSharp and TensorAgent.

**[Buy on Amazon](https://www.amazon.com/dp/B0HJQ4VQ31)** · **[Explore the book and its repository reading path](docs/BOOK.md)**

## Quick Start

### TensorSharp CLI and server

[Stable v2026.12.09](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09) provides self-contained CLI and server archives for Windows x64 and Linux x64 (CPU/CUDA), macOS arm64 and experimental Linux arm64 GB10. The examples below use `main`. See [project status](docs/PROJECT_STATUS.md) for newer model presets and changes to backend selection.

To build from source you need the full **.NET 11 SDK** ([how to install it](docs/getting_started.md#install-and-first-run)), `git`, `curl`, [CMake](https://cmake.org/download/) 3.20+, and the toolchain for your GPU. Then run the verified [Gemma 4 E4B](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/blob/main/gemma-4-E4B-it-Q8_0.gguf) model (7.48 GiB). On Windows with an NVIDIA GPU (PowerShell):

```powershell
git clone https://github.com/zhongkaifu/TensorSharp.git; Set-Location TensorSharp
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -L --fail "https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q8_0.gguf?download=true" -o models\gemma-4-E4B-it-Q8_0.gguf
'Answer in one short sentence: what is TensorSharp?' | Set-Content prompt.txt
$env:TENSORSHARP_GGML_NATIVE_ENABLE_CUDA = 'ON'
dotnet run --project TensorSharp.Cli -c Release -p:TensorSharpSkipMlxNative=true -- --model models\gemma-4-E4B-it-Q8_0.gguf --input prompt.txt --max-tokens 128
```

Set the build options for your platform (see [Pick a backend](#pick-a-backend)).

- **macOS (Apple Silicon)** uses `ggml_metal` by default. Omit the CUDA environment variable.
- **Linux + NVIDIA** users can prefix each `dotnet run` with `TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON`.
- **AMD / Intel / NVIDIA Vulkan:** set `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=ON` and use `--backend ggml_vulkan`.

Host the same model as a server: a browser chat at <http://localhost:5000> plus Ollama-, OpenAI- and Anthropic-compatible APIs.

```bash
dotnet run --project TensorSharp.Server.Host -c Release -p:TensorSharpSkipMlxNative=true -- --model models/gemma-4-E4B-it-Q8_0.gguf --max-tokens 4096
```

> The server listens on `0.0.0.0:5000` with no built-in authentication or TLS; keep it behind a firewall or an authenticated HTTPS reverse proxy.

### Pick a backend

On current source, the CLI and server default to `ggml_metal` on macOS. On Windows and Linux they choose `ggml_cuda` when the build includes CUDA and the driver reports a compatible device, otherwise `ggml_cpu`. Check the startup log for the selected backend. Select Vulkan explicitly.

The examples set `--max-tokens` to bound the reply. Without a limit, ordinary text generation can run until the model stops or the context fills. Set `--max-context` to bound the whole window shared by the prompt and reply. Loading fails if the requested window cannot fit.

| Your hardware | Backend |
|---|---|
| Apple Silicon (Mac) | `--backend ggml_metal` |
| Windows / Linux + NVIDIA GPU | `--backend ggml_cuda` |
| Windows / Linux + AMD / Intel / NVIDIA GPU | `--backend ggml_vulkan` |
| No GPU | `--backend ggml_cpu` (native kernels), or `--backend cpu` (pure C#, no native dependencies) |

The [Getting started guide](docs/getting_started.md) has the rest: installing the SDK on each platform, multi-GPU and multi-node runs, NVIDIA DGX Spark, multimodal input, embeddings, and making it fast. Every option is in the [CLI](USAGE.md#console-application) and [Server](USAGE.md#web-application) references, and both programs print them with `--help`.

`dotnet build TensorSharp.slnx` also builds TensorAgent's available desktop heads and the iOS simulator head on Apple Silicon when the selected SDK has the required MAUI workloads and staged native/Python files. Missing prerequisites skip the affected app head with a warning; see [TensorAgent build instructions](TensorAgent/README.md#build-and-run).

### TensorAgent Desktop: download, install, chat

**[Download the latest release](https://github.com/zhongkaifu/TensorSharp/releases/latest)** and expand **Assets**. Choose a file beginning with `tensoragent-desktop-`:

| Platform | Download and install |
|---|---|
| **macOS 14+ on Apple Silicon** | `tensoragent-desktop-<version>-osx-arm64.dmg`: open and drag TensorAgent to Applications. A PKG installer and ZIP are also available. |
| **Windows x64** (AVX2 CPU) | `tensoragent-desktop-<version>-win-x64-cpu.msi`, or `win-x64-cuda.msi` for a compatible NVIDIA GPU/driver: install and open TensorAgent from Start. ZIPs are also available. |

The app includes its .NET runtime and native engine. Windows needs [WebView2 Evergreen Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/) if missing; Python/Node are optional tools for skills. The current built-in catalog needs at least **12 GB system RAM**, and model weights download separately. Open **☰ → Models → Download → Use**, then type a message. The [Desktop user guide](docs/tensoragent_desktop.md) covers package verification, unsigned-app prompts, first-run setup, attachments, skills, updates and troubleshooting. iPhone/iPad remain [source builds](TensorAgent/README.md#build-and-run).

## Supported model families at a glance

- **Text, reasoning, and multimodal LLMs:** [Qwen4-35B-A3B](docs/models/qwen4.md), [DeepSeek V4.1 Flash 1214](docs/models/deepseek41.md), [GLM 5.x including 5.3-Flash](docs/models/glm.md), [Gemma 4](docs/models/gemma4.md), [Qwen3-VL](docs/models/qwen3vl.md), [Qwen 3.5 / 3.6 / 3.8 27B](docs/models/qwen35.md), [Qwen 3.8 Flash Next](docs/models/qwen38-flash-next.md), [Bonsai2](docs/models/bonsai2.md) (Qwen family), [GPT OSS](docs/models/gptoss.md), [Nemotron-H](docs/models/nemotron.md), [Mistral 3](docs/models/mistral3.md), [Mistral 5](docs/models/mistral5.md), [Hunyuan Dense](docs/models/hunyuan-dense.md), [Inkling 2 Mini](docs/models/inkling2.md), [Raon-1 nano](docs/models/raon.md), [LFM3 / LFM3-Omni](docs/models/lfm3.md), [Sophon-Realtime-4B-Flash](docs/models/sophon-realtime.md), [Sophon-Realtime v2 29B](docs/models/sophon-realtime-v2.md), [Muse-Glimmer 1.0 / 1.5](docs/models/muse-glimmer.md), [Muse Spark](docs/models/muse-spark.md) (816B MoE, multi-GPU), and [MiniMax-M3.1-Flash](docs/models/minimax-m3.md) (428B MoE, multi-GPU).
- **Text diffusion:** [DiffusionGemma](docs/models/diffusiongemma.md), including [Jev typed decision inference](docs/models/jev.md) at `/v1/systemone`, over text, images, uploaded documents, sampled video frames and audio transcripts (configured ASR companion).
- **Image generation/editing and video generation:** [Qwen-Image-2.1](docs/models/qwenimage21.md), [MiniMax-H3-Image](docs/models/minimax-h3-image.md), [LTX 2.5 Distilled (video + 48 kHz stereo audio)](docs/models/ltx-2.5.md), [MiniMax-H3 (video + stereo audio)](docs/models/minimax-h3.md), and [Wan 2.1 / 2.2](docs/models/wan.md).
- **Embeddings:** [EmbeddingGemma 2](docs/embeddings.md), including text/code and optional image, audio, and video inputs; BERT / XLM-R encoders including Snowflake Arctic Embed L v2.0 and all-MiniLM-L6-v2.
- **Live spoken conversations:** Sophon-Realtime in Chinese and English ([4B-Flash](docs/models/sophon-realtime.md); [v2 29B](docs/models/sophon-realtime-v2.md), which thinks while it speaks and sees pictures) and [LFM3-Omni](docs/models/lfm3.md#live-conversations) over OpenAI's Realtime protocol ([`/v1/realtime`](TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime)), which OpenAI's SDKs and Microsoft.Extensions.AI's `IRealtimeClient` speak. Sophon-Realtime also speaks in [voices from recordings](docs/models/sophon-realtime-v2.md#voices-from-recordings): your own, or one whose owner agreed.
- **Audio:** [Whisper](docs/models/whisper.md) speech recognition with segment and word timestamps (`/v1/audio/transcriptions`), [Kokoro-82M](docs/models/kokoro.md) speech synthesis with a Mandarin text front end (`/v1/audio/speech`), and [ACE-Step 1.5](docs/models/ace-step.md) song generation from a caption and lyrics (`/v1/audio/music`).

Backend, modality, feature support, and validation coverage vary by model. See the [supported models](docs/supported_models.md) tables, the [model cards](docs/models/README.md), and the [embedding guide](docs/embeddings.md) for details.

Filter the [TensorAgent catalog](TensorAgent/README.md) by family, memory tier or download status. Its 46 entries on `main` include Muse-Glimmer 1.5 at 32 GB, Qwen4-35B-A3B, Mistral 5 Nano and experimental LTX 2.5 Distilled at 48 GB. Memory tiers determine eligibility. See [device and backend coverage](TensorAgent/README.md#what-has-not-been-verified) before choosing a large model.

## See it in action

One engine, four ways to use it, each an unedited capture of a real run.

<table>
  <tr>
    <td align="center" width="50%"><img src="website/assets/screenshots/tensorsharp-cli.png" alt="TensorSharp.Cli in a terminal: an interactive chat with Gemma 4 E4B that reads this README and answers questions about it" width="250"><br><b>TensorSharp.Cli</b><br>Models in your terminal</td>
    <td align="center" width="50%"><img src="website/assets/screenshots/tensorsharp-webui.png" alt="The TensorSharp Web UI: Qwen3.8 27B compared two mortgages by writing and running a Python script" width="400"><br><b>TensorSharp.Server.Host</b><br>Web UI chat and Ollama/OpenAI/Anthropic-compatible APIs</td>
  </tr>
  <tr>
    <td align="center"><img src="website/assets/screenshots/tensoragent-iphone.png" alt="TensorAgent in the iPhone 17 Pro simulator: Gemma 4 E2B uses ggml_cpu and runs an in-app Python script to scale a recipe" width="140"><br><b>TensorAgent · iPhone simulator</b><br>CPU inference and in-app Python; this is a simulator capture</td>
    <td align="center"><img src="website/assets/screenshots/tensoragent-mac.png" alt="TensorAgent on a Mac: a saved Qwen-Image 2.1 edit changes the TensorSharp banner background to a starry blue night sky" width="400"><br><b>TensorAgent on Mac</b><br>A saved Qwen-Image 2.1 edit in the Mac app</td>
  </tr>
</table>

What each run shows, step by step: [Screenshots](docs/showcase.md).

## Documentation

[Documentation index](docs/README.md) · [Website](https://tensorsharp.ai/) · [Benchmarks and test conditions](docs/benchmarks.md)

New here? The sections above are all you need to get running. Everything else is detailed reference:

| Doc | What's inside |
|---|---|
| [TensorAgent Desktop user guide](docs/tensoragent_desktop.md) | Mac/Windows downloads, DMG/PKG/MSI/ZIP installation, model setup, first chat, attachments, skills, updates and troubleshooting |
| [TensorSharp and TensorAgent book guide](docs/BOOK.md) | Building LLM Inference Engines and Agentic Runtimes from Scratch: Qwen inference, agentic runtimes, Amazon link, and repository reading path |
| [Getting started](docs/getting_started.md) | The full first-run guide: the .NET SDK on each platform, every backend, multi-GPU and multi-node runs, NVIDIA DGX Spark, embeddings, choosing a backend, and making it fast |
| [Supported models](docs/supported_models.md) | Implemented model families and their validation scope: example GGUFs, modalities, thinking, tools, and speculative decoding |
| [Screenshots](docs/showcase.md) | The CLI, the Web UI, and TensorAgent on iPhone and Mac at work, with what each run did |
| [Model Downloads](MODEL_DOWNLOADS.md) | `hf download` and launch commands by model, with quantization options, projectors and companion files |
| [Usage](USAGE.md) | Full CLI reference (options, interactive REPL, JSONL batch), server hosting, logging, HTTP API examples, backends, and the env-var matrix |
| [Multi-node inference](docs/multi-node-inference.md) | Whole-layer pipelines and tensor parallelism across nodes, supported stage executors, shared transport and validation |
| [Features](FEATURES.md) | Deep dives on continuous batching, speculative decoding, tool calling, thinking mode, multimodal, MoE, KV codecs, and more |
| [Configuration files](config/README.md) | Put options in a reusable JSON file with `${variables}` and auto-downloading models |
| [Development](DEVELOPMENT.md) | Prerequisites, building the native GGML/MLX libraries, repository layout, package boundaries, internal architecture, and the test harness |
| [Per-model architecture cards](docs/models/README.md) | End-to-end docs of each architecture (forward graph, components, parameters, prefill/decode optimizations) |
| [Paged attention & continuous batching](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md) | The vLLM-style paged KV cache, prefix sharing, and iteration-level scheduler |
| [Agent Skills & agentic work](docs/agent_skills.md) | The `SKILL.md` format, progressive disclosure and its budget, the in-process tool loop, sandboxed code execution, workspaces and artifacts, the path/ZIP/exec security model, and the HTTP + C# surfaces |
| [Multiple agents](docs/multi_agent.md) | Automatic task delegation, private child workspaces, dependency scheduling, permission limits, server controls, and reproducible evaluation |
| [Personal knowledge](docs/knowledge-system.md) | Collections, folder and saved-chat imports, document/PDF/media extraction, local retrieval, cited previews, dataset tools, APIs and validation limits |
| [Browser automation skill (Playwright)](docs/playwright_agent.md) | Running the bundled `playwright` skill, which drives a browser through `@playwright/cli` via `skills_run`: the flags it needs, the macOS Chromium-sandbox config, account handoff, and TensorAgent desktop hosting (not iOS) |
| [MCP servers](docs/mcp.md) | `--mcp` / `--mcp-config`: offering the tools of MCP servers (a browser through Playwright MCP, any service) to the model as `mcp__<server>__<tool>`, among them TensorSharp's own for [using the programs on this computer](docs/computer_use.md); a built-in catalog of 33 free servers (web, files, desktop, finance, office, data and charts, images, video and audio) switched on and off from the Web UI, the CLI's `/mcp` and TensorAgent, which also add, edit and delete your own servers; the configuration file, results, timeouts and the security model |
| [Voice calls](docs/voice_calls.md) | Talking with the agent of the Web UI or TensorAgent as on the phone while it works: what it needs, what happens on a call, limits, and the routes behind it |
| [Speculative decoding](docs/speculative_decoding.md) | The three-layer design (model adapter / algorithm / speculator weights), the shipped `auto` / `draft-head` / `block` / `ngram` algorithms, and what to write to add a new one |
| [Environment variable feature matrix](docs/env_var_feature_matrix.md) | Which high-impact runtime flags affect which models, backends, and prompt types |
| [Test matrix runner](TensorSharp.TestMatrix/README.md) | Sweep model × backend × feature × env-var cells and generate regression reports |
| [Server API examples](TensorSharp.Server.Host/API_EXAMPLES.md) | Complete curl and Python examples for the server surface |

## Current Status

Actively developed, and the source tree runs ahead of the published packages.

| Area | Where it stands |
|---|---|
| Models | Text and multimodal chat, embeddings, text diffusion, image and video generation, transcription, speech synthesis and music. See [Supported models](docs/supported_models.md). |
| Inference hosts | CLI, Web UI, Ollama-, OpenAI- and Anthropic-compatible APIs, and TensorAgent for iPhone, iPad, Mac and Windows. The release workflow packages Mac/Windows Desktop; historical releases may lack those assets. iPhone/iPad use source builds. |
| Backends | Pure C# CPU, direct CUDA/cuBLAS, MLX Metal, and GGML CPU/Metal/CUDA/Vulkan, with per-architecture exceptions. |
| Serving features | Continuous batching with a shared prefix cache, speculative decoding, tensor parallelism, structured output, and tool calling. |
| Agentic work | Agent Skills, sandboxed file and shell tools, and bounded sub-agents. See [Agent Skills](docs/agent_skills.md) and [Multiple agents](docs/multi_agent.md). |
| Knowledge | Local document, dataset and media collections; folder/saved-chat import in TensorAgent, per-chat scope, lexical/optional semantic retrieval, source previews and complete-dataset agent tools. Media extraction and OCR have explicit coverage limits. See [Personal knowledge](docs/knowledge-system.md). |
| TensorAgent | Eight interface languages, saved chats and artifacts, response steering, masked image edits and video projects. Media generation on iOS and image/audio/video generation on Windows remain unverified. |

Per-area detail (which architecture runs on which backend, which features each family supports, and the known limits) is in the [status matrix](docs/PROJECT_STATUS.md#status-matrix).

## Sponsors

[![TensorSharp × Mozhenzhen](sponsors/mozhenzhen-en-3x1-TensorSharp.png)](https://mozhenzhen.com/go/tensorsharp)

## Author

Zhongkai Fu

## License

See [LICENSE](LICENSE) for details.
