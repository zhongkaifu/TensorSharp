# TensorSharp

<p align="center"><img src="imgs/banner_1.png" alt="TensorSharp 标志" width="360"></p>

**让 AI 跑在自己的设备上，用 C# 把它接入你的应用。**

TensorSharp 是开源的本地推理引擎和智能体运行时，支持 GGUF 及部分 Safetensors 模型。可以用 **TensorAgent** 桌面应用直接对话，也可以在 **命令行**运行模型，或通过**网页聊天与 OpenAI、Ollama 兼容 API** 提供服务。本地推理不需要云 API 密钥。

[快速开始](docs/getting_started_zh-cn.md) · [下载 TensorAgent](docs/tensoragent_desktop_zh-cn.md) · [文档索引](docs/README_zh-cn.md) · [官网](https://tensorsharp.ai/index_zh-cn.html) · [English](README.md)

## 首推模型

| 用途 | 推荐模型 | 从这里开始 |
| --- | --- | --- |
| 文本对话与推理 | [Qwen4](docs/models/qwen4_zh-cn.md) | 查看 Qwen4-35B-A3B 的量化、内存要求和运行命令。 |
| 图像生成与编辑 | [Qwen-Image](docs/models/qwenimage21_zh-cn.md) | 使用 Qwen-Image 2.1 文生图、参考图编辑或蒙版编辑。 |
| 视频生成 | [MiniMax-H3](docs/models/minimax-h3_zh-cn.md) | 生成带声音的视频；使用前请查看模型许可与地区限制。 |

## 亮点功能

- **用手头的设备跑模型。** 支持 Apple Silicon Metal、NVIDIA CUDA、Vulkan 和 CPU。初次体验可选 [Gemma 4](docs/models/gemma4_zh-cn.md)，更大的推理任务可以尝试 [Qwen4-35B-A3B](docs/models/qwen4_zh-cn.md)。
- **让模型处理实际工作。** 围绕文件对话、建立可引用来源的[本地知识库](docs/knowledge-system_zh-cn.md)，或为模型配置[工具与 Agent Skills](docs/agent_skills.md)，并显式控制代码执行和联网权限。
- **部署服务、集成应用。** 在适用的路径上使用连续批处理与分页、前缀共享的 KV 缓存。[从 C# 集成](DEVELOPMENT_zh-cn.md)、[查看服务功能](FEATURES_zh-cn.md)或[复现评测](docs/benchmarks_zh-cn.md)。

## 快速开始

### TensorSharp CLI 与服务端

从[最新正式版](https://github.com/zhongkaifu/TensorSharp/releases/latest)下载对应平台的自包含 CLI 或 Server 安装档案，再按[首次运行指南](docs/getting_started_zh-cn.md)选择模型。正式版提供 Windows x64、Linux x64、macOS arm64，以及面向 NVIDIA DGX Spark（GB10）的 Linux arm64 CUDA 专用包。

### 选择后端

Apple Silicon Mac 从 Metal 开始；NVIDIA GPU 优先试 CUDA；兼容显卡可用 Vulkan；无显卡可选 CPU。具体支持范围见[硬件和后端配置](docs/getting_started_zh-cn.md)。

### TensorAgent 桌面版：下载、安装、聊天

[Apple Silicon、macOS 14+ DMG（已签名并通过 Apple 公证）](https://github.com/zhongkaifu/TensorSharp/releases/download/v2026.12.07/tensoragent-desktop-2026.12.07-osx-arm64.dmg) · [Windows x64 CPU/CUDA 下载](https://github.com/zhongkaifu/TensorSharp/releases/latest) · [安装与首次对话](docs/tensoragent_desktop_zh-cn.md)

打开**模型**，下载适合本机的模型，选择**使用**即可聊天。安装包自带 .NET 运行时，模型权重单独下载。iPhone / iPad 版本目前需使用[源码和 Apple 工具链](TensorAgent/README.md#build-and-run)构建。

## 实际运行效果

[![Mac 上的 TensorAgent：根据指令把 TensorSharp 横幅背景编辑为夜空](website/assets/screenshots/tensoragent-mac-hero.webp)](docs/showcase_zh-cn.md)

[更多实录：命令行、网页、iPhone 模拟器和 Mac](docs/showcase_zh-cn.md)

## 支持的模型家族一览

[支持矩阵](docs/supported_models_zh-cn.md) · [下载与用法](MODEL_DOWNLOADS_zh-cn.md) · [各模型的配置与验证](docs/models/README_zh-cn.md)

## 文档

[浏览文档索引](docs/README_zh-cn.md)，按目标查找安装、模型、服务与 API、智能体、架构、评测和开发指南。

## 配合书籍学习

[配套书籍](docs/BOOK_zh-cn.md)详解 Qwen 推理与智能体运行时的实现。

## 当前状态

**正式版：**[v2026.12.07](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.07) 使用 .NET 10 构建，二进制包自带运行时。**开发分支：**当前检出的源码面向 .NET 11；[.NET 11 迁移](https://github.com/zhongkaifu/TensorSharp/pull/473)尚未进入正式版。部署前请看[项目状态和验证范围](docs/PROJECT_STATUS_zh-cn.md)。

## 作者

Zhongkai Fu

## 许可证

详见 [LICENSE](LICENSE)。
