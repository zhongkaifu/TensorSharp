# TensorSharp documentation

[Project README](../README.md) · [Documentation website](https://tensorsharp.ai/) · [中文](README_zh-cn.md)

| I want to… | Start here |
|---|---|
| **Install and run a model** | [First run for CLI/server](getting_started.md) · [TensorAgent Desktop installation](tensoragent_desktop.md) · [TensorAgent source builds and device coverage](../TensorAgent/README.md) |
| **Pick a model** | [Model/feature matrix](supported_models.md) · [Download recipes](../MODEL_DOWNLOADS.md) · [Model cards by family](models/README.md) · [Embeddings](embeddings.md) |
| **Work with files or create media** | [Local knowledge collections](knowledge-system.md) · [Qwen-Image 2.1](models/qwenimage21.md) · [MiniMax-H3-Image](models/minimax-h3-image.md) · [Video Studio](video-studio.md) and [tested scenarios](video-studio-validation.md) |
| **Build an agent workflow** | [Agent Skills and code tools](agent_skills.md) · [Bounded delegation](multi_agent.md) · [Playwright browser skill](playwright_agent.md) · [MCP servers](mcp.md) · [Using the computer](computer_use.md) · [Voice calls](voice_calls.md) |
| **Serve or embed models** | [CLI and Server options](../USAGE.md) · [HTTP API examples](../TensorSharp.Server.Host/API_EXAMPLES.md) · [Configuration files](../config/README.md) · [Telemetry and dashboards](../examples/opentelemetry/README.md) |
| **Scale and tune serving** | [Feature guide](../FEATURES.md) · [Paged attention and batching](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md) · [Speculative decoding](speculative_decoding.md) · [Multi-node execution](multi-node-inference.md) · [Environment-variable matrix](env_var_feature_matrix.md) |
| **Read the measurements** | [Benchmarks](benchmarks.md) · [Muse-Glimmer 1.5 on Metal and CUDA](perf/muse-glimmer-1.5-comparison.md) · [Regression harness](local-regression.md) · [Model/backend test matrix runner](../TensorSharp.TestMatrix/README.md) |
| **Work on the engine** | [Development, architecture and .NET integration](../DEVELOPMENT.md) · [Current status and capability limits](PROJECT_STATUS.md) · [Companion book](BOOK.md) |
| **See real examples** | [Screenshots and how each run was produced](showcase.md) |

Start from the [stable release assets](https://github.com/zhongkaifu/TensorSharp/releases/latest) unless you specifically need a development feature. Model, device and backend coverage is reported per recipe; a packaged artifact is not proof of every runtime scenario.
