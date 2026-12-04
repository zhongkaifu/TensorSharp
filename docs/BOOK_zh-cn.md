# TensorSharp 与 TensorAgent 书籍指南

[← 返回 TensorSharp](../README_zh-cn.md) | [English](BOOK.md) | [中文](BOOK_zh-cn.md)

## Building LLM Inference Engines and Agentic Runtimes from Scratch: Qwen Dense and MoE Models with TensorSharp and TensorAgent

<p align="center">
  <a href="https://www.amazon.com/dp/B0HJQ4VQ31">
    <img src="../website/assets/building-llm-inference-engines-cover.jpg" alt="Building LLM Inference Engines and Agentic Runtimes from Scratch: Qwen Dense and MoE Models with TensorSharp and TensorAgent" width="280">
  </a>
</p>

**Building LLM Inference Engines and Agentic Runtimes from Scratch** 提供一条 C# 实践路线：从张量、分词和模型加载，走向 Qwen 稠密/MoE 推理与受控智能体工作流。书中将注意力、专家路由、量化、缓存、GPU 执行、批处理、投机解码、分布式与多模态推理，与工具、技能、沙箱代码执行及 TensorSharp 和 TensorAgent 的桌面与移动端部署联系起来。

建议配合源码阅读，从 TensorSharp 的模型执行到 TensorAgent 的智能体体验，理解这些部分如何协作。下方配套文档提供当前实现细节及项目运行指南。

**[在 Amazon 购买本书](https://www.amazon.com/dp/B0HJQ4VQ31)**

### 配合仓库阅读

| 阅读目标 | 实时更新的配套内容 |
|---|---|
| 运行 TensorSharp | [TensorSharp 快速开始](../README_zh-cn.md#快速开始) |
| 查看 Qwen 模型实现 | [Qwen4](models/qwen4_zh-cn.md)、[Qwen 稠密与 MoE 模型](models/qwen35_zh-cn.md)、[Qwen 3.8 Flash Next 预览版](models/qwen38-flash-next_zh-cn.md)与[模型架构卡片](models/README_zh-cn.md) |
| 选择模型权重与运行参数 | [模型下载](../MODEL_DOWNLOADS_zh-cn.md)与[使用指南](../USAGE_zh-cn.md) |
| 理解推理引擎架构 | [开发与架构指南](../DEVELOPMENT_zh-cn.md) |
| 了解智能体工具与运行时行为 | [Agent Skills 与智能体工作](agent_skills.md)（英文） |
| 构建并运行 TensorAgent | [TensorAgent 指南](../TensorAgent/README.md)（英文） |

仓库会在出版后继续演进；当前支持的模型、后端、命令及验证覆盖范围请以最新参考文档为准。
