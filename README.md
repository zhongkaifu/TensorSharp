# TensorSharp

<p align="center"><img src="imgs/banner_1.png" alt="TensorSharp logo" width="360"></p>

**Run AI on your hardware. Build with it in C#.**

TensorSharp is an open-source local inference engine and agent runtime for GGUF and supported Safetensors models. Start with **TensorAgent** on your desktop, run models from the **CLI**, or serve them through a **browser UI and OpenAI-/Ollama-compatible APIs**. No hosted API key is needed for local inference.

[Get started](docs/getting_started.md) · [Download TensorAgent](docs/tensoragent_desktop.md) · [Documentation](docs/README.md) · [Website](https://tensorsharp.ai/) · [中文](README_zh-cn.md)

## Recommended models

| Task | Pick | Start here |
| --- | --- | --- |
| Text chat and reasoning | [Qwen4](docs/models/qwen4.md) | See the Qwen4-35B-A3B quantizations, memory requirements, and run commands. |
| Image generation and editing | [Qwen-Image](docs/models/qwenimage21.md) | Use Qwen-Image 2.1 for text-to-image, reference images, or masked edits. |
| Video generation | [MiniMax-H3](docs/models/minimax-h3.md) | Generate video with audio; check the model license and territory restrictions before use. |

## Highlights

- **Run local models on the hardware you have.** Apple Silicon Metal, NVIDIA CUDA, Vulkan and CPU paths. See the model guides above for supported backends and memory requirements.
- **Put models to work.** Chat over files, build a cited [local knowledge collection](docs/knowledge-system.md), or give your model [tools and Agent Skills](docs/agent_skills.md) with explicit controls for code and network access.
- **Serve and extend it.** Use a shared inference runtime with continuous batching and paged/prefix-shared KV caching on supported paths. [Integrate from C#](DEVELOPMENT.md), [inspect serving controls](FEATURES.md), or [reproduce benchmarks](docs/benchmarks.md).

## Quick Start

### TensorSharp CLI and server

Download a [self-contained CLI or server release](https://github.com/zhongkaifu/TensorSharp/releases/latest), choose the archive for your system, and follow the [first-run recipe](docs/getting_started.md). Stable archives cover Windows x64, Linux x64, and macOS arm64; there are dedicated Linux arm64 CUDA archives for NVIDIA DGX Spark (GB10).

### Pick a backend

Start with Metal on an Apple Silicon Mac, CUDA on an NVIDIA GPU, Vulkan on a supported GPU, or CPU without an accelerator. See [hardware and backend setup](docs/getting_started.md) before choosing a model.

### TensorAgent Desktop: download, install, chat

[Apple Silicon macOS 14+ DMG (signed and notarized)](https://github.com/zhongkaifu/TensorSharp/releases/download/v2026.12.07/tensoragent-desktop-2026.12.07-osx-arm64.dmg) · [Windows x64 CPU/CUDA downloads](https://github.com/zhongkaifu/TensorSharp/releases/latest) · [Install and first chat](docs/tensoragent_desktop.md)

Open **Models**, download a model that fits your computer, select **Use**, and send a message. The packages include their .NET runtime; model weights are separate. iPhone/iPad builds require [source and Apple tooling](TensorAgent/README.md#build-and-run).

## See it in action

[![TensorAgent on Mac: an instruction edits the TensorSharp banner into a night sky](website/assets/screenshots/tensoragent-mac-hero.webp)](docs/showcase.md)

[Real runs: CLI, browser chat, iPhone simulator and Mac](docs/showcase.md)

## Supported model families at a glance

[Model support matrix](docs/supported_models.md) · [Downloads and examples](MODEL_DOWNLOADS.md) · [Per-model recipes and validation](docs/models/README.md)

## Documentation

[Browse the documentation index](docs/README.md) for installation, model selection, serving and APIs, agent workflows, architecture, benchmarks and development.

## Learn with the book

The [companion book](docs/BOOK.md) follows the Qwen and agent-runtime implementation in depth.

## Current Status

**Stable:** [v2026.12.07](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.07) packages were built with .NET 10 and are self-contained. **Development:** this checkout targets .NET 11; the [.NET 11 migration](https://github.com/zhongkaifu/TensorSharp/pull/473) is not part of the stable release. Check [project status and validation limits](docs/PROJECT_STATUS.md) before deploying a specific backend or workload.

## Author

Zhongkai Fu

## License

See [LICENSE](LICENSE) for details.
