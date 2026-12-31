# 模型能力与实现详细参考

[English](capability-reference.md) | [中文](capability-reference_zh-cn.md)

[← 按任务选择模型](README_zh-cn.md) · [项目状态](../PROJECT_STATUS_zh-cn.md) · [后端与功能支持](../supported_models_zh-cn.md)

表格中的“是”和“默认”表示代码或架构支持相应能力。具体检查点、配套文件、后端和实测硬件请查看对应卡片。[索引中的状态说明](README_zh-cn.md#如何阅读支持状态)区分了代码实现和实测结果。新增模型家族时，请同时更新模型索引和本页矩阵。

<!-- preserved-index-detail:start -->
本目录是 TensorSharp 支持的每一种模型架构的权威分卡参考。每张卡片都是一份独立的简报：从「我从未听说过这个模型」走到「我能解释它的前向计算图，并能在 TensorSharp 中复现它的推理路径」。如果你只需要顶层指引，请使用下方的总览表；否则请直接阅读对应的卡片。

EmbeddingGemma 2 与句向量编码器 BERT/XLM-R（Snowflake Arctic Embed L v2.0、MiniLM）的下载、前向图与 API 见[嵌入模型指南](../embeddings_zh-cn.md)。

## 每张卡片的内容

为了便于横向对比，所有卡片都采用相同的章节结构：

1. **来源与目标** —— 模型作者、GGUF 架构标识，以及它支持的能力（多模态、思维链、工具调用）。
2. **模型架构** —— 顶层模块图、层数与每层异构性。
3. **前向计算图** —— 单 token（decode）、多 token（prefill）或 diffusion 去噪步骤依次经过的算子序列，包含 residual 与各处 normalization。
4. **组件细节** —— 每一个子模块（attention、FFN/SSM、routing、normalization、RoPE 变体、视觉/音频编码器）的数学描述。
5. **参数与配置** —— GGUF 元数据 key、权重张量命名约定、dtype 要求。
6. **TensorSharp 实现** —— C# 源码定位、初始化顺序、缓存布局、模型如何接入 `ModelBase` / `Ops` / 原生 GGML kernel。
7. **Prefill 优化** —— 分块、融合 per-layer kernel、并行化、跨层缓存。
8. **Decode 优化** —— 融合单调用 kernel、预解析权重指针、批量 MoE、in-place kernel、缓存复用。
9. **内存与 KV cache 策略** —— 环形缓存 vs 线性缓存、mmap 权重、预分配 decode 缓冲。
10. **多模态管线** —— 图像 / 音频 / 视频如何被处理、编码并注入到语言模型。
11. **输出 / 聊天模板** —— 协议解析器、停止 token、思维链 / 工具调用格式。
12. **优化机会** —— 已知尚未实现但能进一步释放性能或能力的工作。

## 已验证的起步路径

已验证的原生 GGML 家族 / 路径层级是 Gemma 4 E4B Q8_0；推荐的公开文件来源是
[ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)。
后端选择 `ggml_cuda`、`ggml_metal` 或 `ggml_vulkan`；这条路径会实际执行
融合原生内核。详见
[Gemma 4 卡片](gemma4_zh-cn.md#已验证的-gemma-4-e4b-原生-ggml-快速路径)。
匹配的 `mmproj` 对纯文本可选，对图像、视频或音频输入则是必需的。

如需循序学习 Qwen 推理与智能体运行时，请阅读
[《Building LLM Inference Engines and Agentic Runtimes from Scratch》书籍指南](../BOOK_zh-cn.md)。

## 实现矩阵

| 架构 | 卡片 | 已验证下载（HF） | 模型类 | GGUF keys | 模态 | 思维链 | 工具调用 | 批处理 / 分页前向 | 主要加速路径 |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | [deepseek41_zh-cn.md](deepseek41_zh-cn.md) | [1214 UD-Q2_K_XL 预设](../../config/deepseek-v4.1-flash.json)，七个分片含 Q5_K Engram，配有 BF16 视觉投影器及 Q8_0 DSpark。[A40 服务端实测](deepseek41_zh-cn.md#运行-1214-预设)覆盖 CUDA 和 Vulkan。 | 运行于共享解码运行时的 `DeepSeek41RuntimeModel`，每个后端 | `deepseek41` | 文本；配合配套视觉投影器（`--mmproj`）在每个后端上支持图像与视频，音频请求以 HTTP 400 拒绝 | 参考格式渲染器 | 带空格的 DSML；模型层面的验证单独跟踪 | 共享运行时的按请求 slot、统一步与基数前缀缓存 | 支持按层切分、张量并行、混合放置和主机专家，多节点要求 `ggml_cuda`。共享运行时支持 n-gram 和 DSpark 起草，DSpark 不支持多节点张量并行。 |
| Qwen4-35B-A3B | [qwen4_zh-cn.md](qwen4_zh-cn.md) | [固定版本 Metal 预设](../../config/qwen4-35b-a3b.json)（UD-Q4_K_XL） / [CUDA 预设](../../config/qwen4-35b-a3b-cuda.json)（UD-IQ4_XS），均来自 Unsloth revision `3260a77d`，两分片加 F16 投影器。还可加载 [Blackwell ModelOpt NVFP4 预设](../../config/local/qwen4-35b-a3b-blackwell-nvfp4.json)或本地 BF16 快照 | `Qwen4ExpRuntimeModel`（共享解码运行时） | `qwen4exp` | 文本、图像、采样视频；有限图像检查，视频未测量 | 支持；Qwen4 专用紧凑格式与思考等级映射 | Qwen XML / JSON，支持强制调用工具或指定函数 | 共享运行时 slot；有 Metal/CUDA 并发检查记录 | 40 层、256 专家、PLE/QSA。可用 `--spec` 启用 Unsloth 内嵌 MTP，或使用独立 DFlash2 草稿模型。Metal 和智能体预设配置了 DFlash2。 |
| Qwen 3.8 Flash Next | [qwen38-flash-next_zh-cn.md](qwen38-flash-next_zh-cn.md) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)（多分片；`--model` 指向 `-00001-of-` 那一片） | `Qwen4ExpRuntimeModel`（共享解码运行时：GGML 后端、cpu 与 cuda） | `qwen4exp` | 文本 + 图像 + 视频（`video_url`） | 是 | 是 | 共享运行时的 slot（全部后端） | 每步一张图，包含 GDN、PLE 与 QSA。可选共享 MTP 或 DFlash2 草稿模型。在 `cuda`、`ggml_cuda` 和 `ggml_vulkan` 上支持张量并行、按层切分及混合放置。 |
| GLM 5.x | [glm_zh-cn.md](glm_zh-cn.md) | [unsloth/GLM-5.2-GGUF](https://huggingface.co/unsloth/GLM-5.2-GGUF)、[unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF)（UD-Q2_K_XL 为七个分片、236.4 GiB）、[unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF)（每个量化档一个子目录、均为多分片；`--model` 指向 `-00001-of-` 那一片） | `glm-dsa` 使用 `GlmDsaModel`（+ 原生整模型执行器 `ggml_ops_glm_dsa.cpp`）；GLM-5.3-Flash 只在共享解码运行时上运行 `Glm5NextRuntimeModel`，覆盖所有后端与放置方式；GLM-5.3（非 Flash）与 5.2 是同一套 79 块 `glm-dsa` 形态（256 个专家、仅文本），无需新代码也无需新标志，直接走 GLM-5.2 的加载路径——详见[卡片](glm_zh-cn.md#glm-53glm-dsa) | `glm-dsa`（GLM-5.2 与 GLM-5.3）、`glm5next` / `glm5-next`（5.3-Flash）——两个描述符：`glm-dsa` 构建 `GlmDsaModel`，`glm5next` 构建共享运行时系列 | 文本（5.2 与 5.3——5.3 仓库在任何量化档都没有发布 mmproj，`glm-dsa` 没有可加载的视觉塔，遇到 `--mmproj` 会忽略它，而不是让这次运行失败）；文本 + 图像（5.3-Flash，经 `mmproj`） | 是 | 是（XML 工具调用） | `glm-dsa`：使用原生 per-sequence slot（`TSGgml_GlmSlotAlloc`）而非 `IBatchedPagedModel`——仍可通过同一引擎以连续批处理对外服务；GLM-5.3-Flash：共享运行时的 slot（任意批宽的批量解码、提示末尾检查点） | 原生 ggml 整模型执行器加一套纯 C# 逐算子参考实现（GLM 5.2 与 GLM-5.3 能在 `--backend cpu` 上跑，但它是用来做 A/B 的参考实现而非逐位一致：GLM-5.3-Flash 在迁移到共享运行时之前也在这里运行（其 Flash 路径已在 S11 阶段删除），与 `ggml_cpu` 对比的 prefill logits 余弦为 0.9567，贪心 token 也不同，详见[卡片](glm_zh-cn.md#--backend-cpu-上的-glm-53-flash)）、通过 `--layer-split N` 按整层放置 **或** Megatron 张量并行（`--tp N`：head 按列/行并行，每个路由专家按行切开）、`--cpu-moe` 让主机端专家直接由 GGUF 映射提供、带权重吸收的 MLA（每 token 一行 576 宽缓存）、DSA lightning indexer（选择结果被 78 层中的 57 层复用），以及按形状索引、重放已捕获 CUDA 图的图缓存；GLM-5.3 的 `blk.78` NextN 块在单设备或显式 `--layer-split N` 放置下用 `--spec` 起草（不启用张量并行），因为它自己没有 LM head，只能借用主干的 LM head，而 `--tp` 会把这个 head 按列切开 |
| Gemma 4 | [gemma4_zh-cn.md](gemma4_zh-cn.md) | E4B Q8_0 是已验证的原生 GGML 家族 / 路径层级；[ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) 是推荐的公开文件来源 | `Gemma4RuntimeModel` | `gemma4`（`gemma4-assistant` / `gemma4_assistant` 仅作为 MTP 草稿加载） | 文本、图像、视频、音频 | 是 | 是 | **默认启用**（共享运行时） | 共享解码器运行时：所有执行器上的整前向计算图（逐层 head 宽度、KV 共享层、PLE、按比例的全局 RoPE、融合 GeGLU 专家）、连续批处理、前缀缓存、检查点、`--tp`、`--layer-split`、主机专家、MTP（`gemma4-assistant`）、n-gram 与 DFlash 投机 |
| DiffusionGemma | [diffusiongemma_zh-cn.md](diffusiongemma_zh-cn.md) | [unsloth/diffusiongemma-26B-A4B-it-GGUF](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF)；视觉塔：来自 [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) 的 `model-00011-of-00011.safetensors`（2.84 GB） | `DiffusionGemmaModel` + `DiffusionGemmaSampler` | `diffusion-gemma`、`diffusion_gemma` | 文本 + 图像（Gemma 4 的 `gemma4v` 视觉塔，来自 mmproj GGUF 或 HF 原始分片 `model-00011-of-00011.safetensors`）；普通聊天拒绝音频与 `video_url`（Web UI 视频以普通图像帧进入模型）；[Jev](jev_zh-cn.md) 还支持文档、抽样视频和配置的 ASR 转录 | 否（不提示思维链；模型自行写出的思考块只在 `think: true` 时返回） | 否（以 HTTP 400 拒绝） | 独立的 Web UI `DiffusionBatchScheduler`；不是自回归 `IBatchedPagedModel` 路径 | `[prompt \| canvas]` 上的 EntropyBound 分块去噪、GPU 后端与纯 C# `cpu` 后端上的 prompt-KV 缓存（`cpu` 为主机 K/V 与批量 MoE）、self-conditioning、融合 GGML 整模型 diffusion decode 与融合 lm-head tail；同一模型还提供 [Jev](jev_zh-cn.md) 决策 API（`POST /v1/systemone`） |
| Qwen-Image-2.1 | [qwenimage21_zh-cn.md](qwenimage21_zh-cn.md) | [Abiray/Qwen-Image-2.1-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-GGUF)；不带元数据的 Unsloth Q8_0 GGUF 会按张量布局识别（它的 `mmproj-BF16.gguf` 需要用 `--qwen-image-mmproj` 指定） | `QwenImage21DiffusionModel` | `qwen_image`、`qwen-image` | 文生图、参考图编辑与遮罩局部编辑 | 否 | 否 | 扩散请求串行执行 | Qwen3-VL-8B 条件编码、专用 2.1 VAE、FlowMatch-Euler、不合并的 LoRA 插件（`--lora`）、对文本与参考图 token 始终启用的前缀 KV 缓存，以及扩散 Transformer 张量并行（`ggml_cuda` / `ggml_vulkan` 上的 `--tp`；编码器与 VAE 留在 GPU 0）。运行在共享扩散运行时上：DiT 的计算图程序可在 GGML 后端上运行，也可在纯 C# 的 `cpu` 后端上由托管张量执行器运行，那里的文本编码器、视觉编码器与 VAE 也都是托管代码（单进程；拒绝 `--tp`） |
| Qwen 3.5 / 3.6 family | [qwen35_zh-cn.md](qwen35_zh-cn.md) | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)；NextN MTP：[unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)（基础仓库的 Qwen3.6 GGUF 去掉了 NextN 块，会静默回退到标准 decode） | `Qwen35RuntimeModel`（共享解码运行时，所有后端） | `qwen35`、`qwen35moe`、`qwen3next` | 文本、图像、视频（`video_url`） | 是 | 是 | 共享运行时上的 slot（所有后端），每个 slot 持有 K/V 与递归状态 | 每步一张图（门控注意力；Gated DeltaNet 的输入投影在类型一致时打包；稠密或路由专家 FFN，带主机接缝）；内嵌 NextN 与 DFlash/DFlash2 投机；`--tp`、`--layer-split`、二者混合与多节点流水线；`cuda` 上稠密 NVFP4 走 FP4 内核；融合视觉编码器 |
| Qwen3-VL | [qwen3vl_zh-cn.md](qwen3vl_zh-cn.md) | [Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF)（`Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf`） | `Qwen3VLModel`（共享解码运行时，所有后端） | `qwen3vl`、`qwen3vlmoe` | 文本、图像、视频（`video_url`） | 仅 Thinking 检查点 | 是（Hermes JSON） | 共享运行时上的 slot（所有后端） | 每步一张图（QK-norm 先于整头 NeoX 旋转，媒体行用交错 M-RoPE，稠密或路由专家 FFN，带主机接缝）；DeepStack：视觉塔的三个额外合并器在其合并图中运行，并在解码层 0-2 之后加到媒体行的残差流上；`--tp`、`--layer-split` 及二者混合；无权重 n-gram 投机 |
| Bonsai2 27B | [bonsai2_zh-cn.md](bonsai2_zh-cn.md) | 本地 `Ternary-Bonsai-2-27B-PQ2_0.gguf` / `PTQ1_0.gguf`；确切哈希见卡片 | `Qwen35RuntimeModel` | `qwen35` 加 `prism.hadamard.*` | 文本；配合伴随投影器支持图像 | 是 | 是 | Qwen 3.5 按序列持有 KV / 递归状态；仅单设备 GGML | 无损重新打包发布方格式，并由 TensorSharp 自己实现带符号 Hadamard 变换；在 `ggml_metal` 上，它与 Qwen3.8-27B 共有的 27B 稠密混合几何默认按 512 token 分块 prefill（`TS_PREFILL_CHUNK` 可覆盖）；验证范围见卡片 |
| GPT OSS | [gptoss_zh-cn.md](gptoss_zh-cn.md) | [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) | `GptOssRuntimeModel`（共享解码运行时） | `gptoss`、`gpt-oss` | 文本 | 是（始终启用） | 是 | 所有后端上**默认启用**：共享运行时的批处理槽位（每个请求的 K/V 常驻设备，每个滑动窗口层一个 768 单元的环），`--tp` 与 `--layer-split` 下同样启用。 | 每个执行器上的整前向计算图、作为注意力算子操作数的 attention sinks、以 `mul_mat_id` + `add_id` + `swiglu_oai` 计算的路由专家、MXFP4 专家权重、所有后端上的专家卸载、n-gram 与 DFlash 投机解码 |
| Nemotron-H | [nemotron_zh-cn.md](nemotron_zh-cn.md) | [bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF](https://huggingface.co/bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF)；Omni：[unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF)（图像输入需另配 `mmproj-BF16.gguf`）；Nemotron 3.5 Lightning：[unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | `NemotronRuntimeModel`（共享解码运行时） | `nemotron_h`、`nemotron_h_moe`、`nemotron_h_omni` | 文本、图像（Omni 版）；只有加载携带 Parakeet 音频塔的伴随 GGUF 时才支持音频 | 是 | 是 | 所有后端上**默认启用**：共享运行时的批处理槽位（每个槽位的 Mamba-2 conv 窗口与 SSM 状态，注意力层使用分页 K/V），`--tp` 与 `--layer-split` 下同样启用。 | Mamba2 + 注意力 + MoE FFN 混合堆栈、每步一张图（GGML 上 Mamba-2 扫描用 `ggml_ssm_scan`）、路由专家用 `ggml_mul_mat_id`、单设备专家卸载、RADIO/v2_vl 图像编码器、Parakeet/FastConformer 音频塔（只有通过 `--mmproj` 或 `TS_NEMOTRON_AUDIO_MMPROJ` 加载携带它的伴随 GGUF 时才会运行；公开 GGUF 发行版都不附带） |
| Mistral 3 | [mistral3_zh-cn.md](mistral3_zh-cn.md) | [bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF) | `Mistral3Model` | `mistral3`（以及标为 `llama` 的 Mistral Small 3.x 文件） | 文本、图像 | 否 | 否 | **默认启用** —— `IBatchedPagedModel` 的参考实现。在 Ministral-3-14B 上完成端到端验证；原生分页注意力内核在长上下文下比按序列路径快 ~21%。 | YaRN 校正 RoPE 与位置相关 Q 缩放、融合 QKV / gate_up、Pixtral 视觉编码器 |
| Mistral 5 | [mistral5_zh-cn.md](mistral5_zh-cn.md) | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) | `NemoChonkRuntimeModel` | `nemochonk` | 文本、图像 | 是（`[THINK]`，始终开启；low / high / xhigh） | 是（`[TOOL_CALLS]name[ARGS]{…}`，`tool_choice` 由语法约束） | **默认启用** —— 共享解码器运行时的批处理前向（所有放置方式） | 门控 delta-product 线性注意力、单 K/V 头稀疏注意力、512 个潜空间专家与三路残差流，在 ggml_metal 与 ggml_cuda 上使用自有内核；MTP 头与 DFlash2 草稿器；Pixtral 式视觉塔 |
| Hunyuan Dense | [hunyuan-dense_zh-cn.md](hunyuan-dense_zh-cn.md) | 声明 `hunyuan-dense` 的腾讯稠密 Hunyuan GGUF，例如 Hy-MT2 系列（参考对话模板取自 `tencent/Hy-MT2-1.8B`） | [`HunyuanDenseModel`](../../TensorSharp.Models/Models/HunyuanDense/HunyuanDenseModel.cs) | `hunyuan-dense` | 文本 | 否 | 否（该协议既不渲染工具声明，也不渲染工具结果） | **默认启用**（共享解码运行时的 `IBatchedPagedModel`；`q8_0` / `q4_0` KV 缓存会改走 K/V 快照交换路径） | 共享解码运行时：加载时融合 QKV 与 gate/up，支持 `--tp`、`--layer-split` 及其混合，且各种放置下都保持批处理；尚无融合整模型图 |
| LFM3 / LFM3-Omni | [lfm3_zh-cn.md](lfm3_zh-cn.md) | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)、[LiquidAI/LFM3-Omni-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF)（+ `mmproj-LFM3-Omni-2B-Q8_0.gguf`）；`config/lfm3-*.json` 固定版本 | `Lfm3RuntimeModel`（共享解码运行时） | `lfm3` | 文本；Omni 借助投影器输入图像、视频、音频 | 支持（1.7B） | 支持（Qwen3-Coder XML） | 共享解码运行时 slot；短卷积状态按序列保存，只能按精确前缀复用 | 门控短卷积 + GQA 注意力混合（5 个滑动窗口层），sigmoid 注意力输出门，NVFP4 FFN 检查点；聊天协议与 llama.cpp 渲染逐字节一致；生成尚未验证 |
| Sophon-Realtime（稠密 Qwen3） | [sophon-realtime_zh-cn.md](sophon-realtime_zh-cn.md) | [Xylolabs/Sophon-Realtime-4B-Flash-GGUF](https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF) + 原项目的 ear、talker、编解码器与音色；`config/sophon-realtime-4b-flash*.json` 固定版本 | [`Qwen3Model`](../../TensorSharp.Models/Models/Qwen3/Qwen3Model.cs)（共享解码运行时） | `qwen3` | 文本；Sophon：语音输入与输出 | 支持（默认关闭） | 支持（Qwen JSON；4B 较弱） | 共享解码运行时 slot；talker 自己的 80 ms 帧批次与其共用设备 | thinker 解码时，Qwen3-TTS talker 同时读出其文本；一轮是否结束由 `<|audio|>` 行之后的 logits 判断；编解码器的 SnakeBeta 激活函数是每个执行器都实现的图运算 `Snake` |
| Sophon-Realtime v2 29B | [sophon-realtime-v2_zh-cn.md](sophon-realtime-v2_zh-cn.md) | [adventists-ai/Sophon-Realtime-v2-29B-GGUF](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF) + 原项目的 ear、图片编码器、talker、编解码器与词表；`config/sophon-realtime-v2-29b*.json` 固定版本 | [`Qwen35RuntimeModel`](../../TensorSharp.Models/Models/Qwen35/Runtime/Qwen35RuntimeModel.Sophon.cs)（共享解码运行时） | `qwen35`，带有标签 `duplexjev` | 文本、图像；语音输入与输出 | 支持（实时对话中边想边说；其他情况默认关闭） | 支持（Qwen XML），实时对话中也可用 | 共享解码运行时 slot：一次回复是同一段对话上的多个请求，带录音的提示可共用一步；talker 自己的 80 ms 帧批次与其共用设备 | 一个请求负责思考，其他请求根据目前的思考逐句写出回复；一轮是否结束在对话之中判断；用户的话之后与目前的思考之后的 delta-net 状态会保留 |
| Muse Spark | [muse-spark_zh-cn.md](muse-spark_zh-cn.md) | [unsloth/Muse-Spark-Open-816B-A42B-GGUF](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF) | `MuseSparkModel` | `muse-spark`、`muse_spark` | 文本；配合 Spark 投影器支持图像；不支持音频 | 是 | 是 | `ggml_cuda`/`ggml_vulkan` 上**默认启用**（原生执行器：按序列槽批处理 decode，并批处理新文本提示的 prefill）；逐算子路径：F32 KV 下的打包分页文本前向 | 原生整模型执行器（每个微批一张 GGML 图，覆盖全部 GPU 与 CPU）、按专家栈的放置规划、NUMA 本地的主机专家、滑动窗口 KV 环、跨会话共享的前缀检查点、n-gram 投机。层切分下的流水线 prefill，以及原生张量并行（`ggml_cuda` 上的 `--tp N`）。在 10x A40 上用 UD-IQ3_XXS 测得：层切分的 prefill 为 llama.cpp 的 2.07x / 1.63x（4K / 16K），decode 持平；`--tp 10` 的 decode 为 llama.cpp `-sm tensor` 的 1.40x（[报告](../perf/muse-spark-vs-llama-cpp.md)，英文）。 |
| MiniMax-M3.1-Flash | [minimax-m3_zh-cn.md](minimax-m3_zh-cn.md) | [unsloth/MiniMax-M3.1-Flash-GGUF](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF) 的 `UD-Q4_K_XL/`（七个分片，232.3 GiB；`--model` 指向 `-00001-of-` 那一片）。该仓库尚无 mmproj 与 DSpark 草稿器：两者都需从 [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) 转换（见[卡片](minimax-m3_zh-cn.md#生成视觉投影器与-dspark-草稿器)） | `MiniMaxM3Model`，运行在原生整模型执行器上 | `minimax-m3`、`minimax_m3` | 文本；配合转换得到的 `minimax_m3` 投影器支持图像，视频以抽样帧输入；拒绝音频 | 是（自适应；`think` 可强制开启，没有关闭开关） | 是（命名空间 XML；`tool_choice` 为 required / 指定函数时由语法强制） | **默认启用**（原生执行器：基于逐序列 F16 槽位的批量 decode 与批量文本 prefill） | `ggml_cuda` 上的原生整模型执行器（`ggml_cpu` 为正确性路径；其他后端拒绝）：每层都是 MiniMax 稀疏注意力，2048 之前精确稠密、之后用 TensorSharp CUDA MSA 内核，带逐专家缩放的 NVFP4 专家，按层切分的流水线 prefill，主机专家（`--n-cpu-moe`、`TS_MINIMAX_M3_CPU_MOE=auto`），原生张量并行（ggml meta 后端上的 `--tp N`，注意力与缓存镜像、FFN 切分），前缀检查点，DSpark 块草稿（按层切分）。在 8x A40 上对照 llama.cpp：32K token 服务器 prefill 6.43x，4K 深度 decode 1.24x，DSpark decode 1.25x（[测量](../benchmarks_zh-cn.md#八张-a40-上的-minimax-m31-flash)） |
| Raon-1 nano | [raon_zh-cn.md](raon_zh-cn.md) | [KRAFTON Q8_0](https://huggingface.co/KRAFTON/Raon-1-nano-gguf) | `RaonRuntimeModel` | `raon1nano` | 文本 | 是 | Qwen XML 解析，端到端检查待完成 | 共享运行时槽位 | RDA/MLA 与 PLE，`ggml_cuda` 和 `ggml_vulkan` 支持按层切分。不支持 TP 和 NextN。 |
| Inkling 2 Mini | [inkling2_zh-cn.md](inkling2_zh-cn.md) | [ggml-org Q8_0 / IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) | `Inkling2RuntimeModel` | `inkling2`、`inkling2_loop` | 文本、图像（需投影器） | 是 | 是 | 共享运行时槽位 | 单设备循环 MoE，可用 `--draft-model` 加载 DSpark 或 DFlash2。 |
| Muse-Glimmer | [muse-glimmer_zh-cn.md](muse-glimmer_zh-cn.md) | [1.0](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF), [1.5 INT4](../../config/muse-glimmer-1.5-30b.json) | `MuseGlimmerRuntimeModel` | `muse-glimmer`、`muse_glimmer` | 文本、图像，1.5 支持视频 | 是 | ATEM | 连续批处理、前缀复用与检查点 | 交错滑动窗口和 NoPE 全注意力。支持按层切分、张量并行（最多 2 路）与混合放置。适用的放置方式可选 DFlash / DFlash2 起草。 |
| MiniMax-H3-Image | [卡片与许可](minimax-h3-image_zh-cn.md) | [Q4_K_M 预设](../../config/minimax-h3-image-q4km.json) | `MiniMaxH3ImageDiffusionModel` | `minimax-h3-image`、`minimax_h3_image`，支持张量识别 | 文生图、遮罩或参考图编辑 | 否 | 否 | — | `cuda` 和 `ggml_cuda` 支持按层切分，`cuda` 支持张量并行。 |
| MiniMax-H3 | [minimax-h3_zh-cn.md](minimax-h3_zh-cn.md) | TensorSharp 配置与 TensorAgent 会下载 FL2VA / Ref2VA 两个去噪器；视频聊天和 Studio 可切换模式。共用 Qwen3-VL-32B 编码器来自 [unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF)，视频/音频 VAE 来自 [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)。配置会自动下载并校验 processor 的 `vocab.json`、`merges.txt`、`tokenizer_config.json`；手动安装可用 `TS_VIDEO_TOKENIZER` | `MiniMaxH3Model`（+ 扩散运行时 `DiffusionVideoPipeline` 上的 `MiniMaxH3Family`） | `minimax-h3`、`minimax_h3` —— **但两个已发布的 GGUF 完全没有元数据**，因此 `ModelBase.Create()` 是靠张量表（`MiniMaxH3Architecture.DetectFromTensors`）而不是架构字符串来识别 H3 的 | 视频 **+ 原生 32 kHz 立体声音频**输出，两者在同一份打包潜变量里一起生成（文生视频、图生视频、首尾帧、参考生视频） | 否 | 否 | 无——`Forward()` 抛异常；生成走 `GenerateVideo()` | 原生 `ggml_cpu`/`ggml_cuda`/`ggml_metal` 与 Direct `cpu`/`cuda`/`mlx` 路径；CFG 1、默认 20 步。当前 CUDA 量化及 BF16 权重投影默认 pedantic F32。最新两轮 20 步 A/B 保持 RGB/音频精确相同，Metal/MLX/同精度 Direct CUDA 延迟分别降低 5.0%/12.5%/19.0%；原生 CUDA 的 1.3% 不构成有意义提速。包含加载/编码且缓存未受控。更早 2.4×/1.7× 声称已被修正后的流水线取代，完整覆盖与限制见卡片。 |
| LTX 2.5 Distilled | [ltx-2.5_zh-cn.md](ltx-2.5_zh-cn.md) | 固定 UD-Q4_K_XL 去噪器、专用 Gemma 4 编码器/投影、卷积视频 VAE、x2 潜变量上采样器、音频 VAE，共 43.08 GB；可选受限 Ingredients IC-LoRA 增加 1.31 GB | `Ltx25Model` + `Ltx25Family`（扩散运行时） | `ltx-2.5`（含别名与张量识别） | 文本/图像→视频 + 48 kHz 立体声音频 | 否 | 否 | 无；`GenerateVideo()` 串行执行 | 自有 CUDA/MLX 与 CPU；半尺寸八步 ancestral Euler、x2 上采样、全尺寸三步细化，CFG 1；默认 1024×1024×17，24 fps，实验性 48 GB 档位。支持首尾/定时关键帧与可选 Ingredients 身份参考；参考视频/音频、Vulkan 不支持；`cuda` 上的 `--layer-split N` 把去噪器的块按整块阶段分到多张 GPU，`cuda` 上的 `--tp N` 按头与前馈宽度切分每个块（二者不能同时使用）。 |
| Whisper | [whisper_zh-cn.md](whisper_zh-cn.md) | [转换脚本](../../eng/audio-models/whisper_to_gguf.py) | `WhisperModel` | `whisper` | 语音转写 | — | — | — | `cpu`、`cuda` |
| Kokoro-82M | [kokoro_zh-cn.md](kokoro_zh-cn.md) | [转换脚本](../../eng/audio-models/kokoro_to_gguf.py) | `KokoroModel` | `kokoro` | 中文文本或音素合成语音 | — | — | — | `cpu` |
| ACE-Step 1.5 | [ace-step_zh-cn.md](ace-step_zh-cn.md) | [转换脚本](../../eng/audio-models/acestep_to_gguf.py) | `AceStepModel` | `ace-step-1.5` | 按描述与歌词生成音乐 | — | — | — | `cpu`、`cuda` |
| Wan 视频 | [wan_zh-cn.md](wan_zh-cn.md) | 基础版：[QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF)、[QuantStack/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF)、[city96/Wan2.1-T2V-14B-gguf](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf)。**步数蒸馏版（去噪工作量降到 1/25，命令完全不变）：**[hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF)、[jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF](https://huggingface.co/jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF)。（另需 UMT5-XXL 编码器与视频 VAE，见卡片） | `WanVideoModel`（+ `DiffusionVideoPipeline` 上的 `WanFamily`） | `wan`、`wan2.1`、`wan2.2` | 视频输出（文本 → 视频、图像 → 视频） | 否 | 否 | 无——`Forward()` 抛异常；生成走 `GenerateVideo()` 且进程内串行 | 按 DiT 文件名自动识别步数蒸馏检查点（100 次 DiT 前向降到 4 次；M5 Pro 1088×832×121f：3 小时 30 分 → 17 分 30 秒）、共享扩散运行时上每个去噪步一个 `GraphProgram`（GGML 上是一张常驻权重的 ggml 图，CUDA 图捕获、F16 键值上的 flash attention——27k token 时快 2.02×，TI2V 图生视频带 per-token 时间步调制）、`--cfg-cache-stride` 引导方向复用（基础检查点上 1.30× / 1.43×）、不合并的 `--lora` 插件（在基础检查点上运行 Turbo 与 Lightning 蒸馏，A14B 按专家适配）、因果 3D 视频 VAE 编/解码各一张图且 Metal 上卷积走 MPSGraph（VAE 解码 1.99×）、A14B 的两个 14B 专家在时间步边界热切换、分阶段显存交接（TE → DiT → VAE）、按设备显存推导的 im2col 预算与 720p 分块解码 |

## 后端说明

模型代码尽量保持后端无关。`ModelBase` 通过 `BackendType` 与执行计划选择张量存储，再把算子分发给已注册的后端实现：

| 后端类型 | 包 | 说明 |
|---|---|---|
| `Cpu` | `TensorSharp.Core` | 纯托管张量，附带 SIMD / 托管量化快路径（RMSNorm、RoPE、softmax、融合激活、GEMM、dequant）。量化矩阵乘法运行在常驻工作线程池（`TensorSharp.Models/CpuWorkerPool.cs`）上，而非每次矩阵乘法都做一次 `Parallel.For`；这正是解码能扩展到多核的原因。线程池刻意只取可用 CPU 的一半，可用 `TS_CPU_*` 调节。量化权重以零拷贝方式直接绑定到 GGUF 映射上（与 GGML 后端一直采用的 file-backed 绑定一致），而不再在加载时拷贝进新分配的匿名内存。`ManagedQuantizedOps` 还覆盖了 `IQ2_XS` 与 `IQ4_XS`（托管 dequantizer 加入 CPU 量化存储矩阵，因此它们在加载时保持量化而不会展开成 F32），并提供带 AVX2 路径的 `IQ2_XS x Q8_K` 与 `IQ3_XXS x Q8_K` 直接点积内核。生成路径绕过 ggml 图的模型族（Wan、MiniMax-H3）共用 `TensorSharp.Models/Direct/` 中的直接执行原语。 |
| `Cuda` | `TensorSharp.Backends.Cuda` | Direct CUDA Driver-API 分配器与存储、cuBLAS GEMM、热点算子的 PTX 内核（RMSNorm、softmax、RoPE/RoPEEx、SDPA、GQA prefill/decode、causal mask、gather/concat、融合激活）、受支持量化类型的原生 quant matmul / get_rows，未实现的算子回退到 CPU。 |
| `Mlx` | `TensorSharp.Backends.MLX` | Apple Silicon `mlx-c` 桥接，含量化 / 融合 / 编译内核、异步 worker 派发、MoE 专家 offload，以及 CPU 回退层。依赖 `libmlxc`。 |
| `GgmlCpu` / `GgmlMetal` / `GgmlCuda` / `GgmlVulkan` | `TensorSharp.Backends.GGML` + `TensorSharp.GGML.Native` | 原生 ggml 桥接，包括量化计算图调度与平台后端；mmap 量化权重通过 host 指针缓冲零拷贝绑定。还包含驱动批处理 / 分页执行路径的分页注意力内核（`TSGgml_PagedAttentionForward`）。 |

凡是卡片中提到融合 GGML kernel（例如 `Gemma4ModelDecode`、`Gemma4LayerPrefill`、`MoEExpertsSwiGLUResidual`），其源码都在 `TensorSharp.GGML.Native/ggml_ops_*.cpp`，并通过 `TensorSharp.Backends.GGML/GgmlBasicOps.cs` 暴露给托管侧。如果某个融合路径只在 GGML CPU / Metal / CUDA 上启用而在纯托管 CPU 或 direct CUDA 上没有启用，请到原生桥侧查看。

## 连续批处理 & 分页 KV 缓存

上表所列的自回归架构都会经过共享的 `InferenceEngine` + `ContinuousBatchScheduler` + `BatchExecutor` 栈，详情见 [`docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md`](../PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md)。实现了 `IBatchedPagedModel.ForwardBatch` 的模型会在每个调度步骤中执行一次批处理前向（使用基于 `slotMapping` 的 K/V 写入与共享分页缓冲，并通过原生分页内核做按序列注意力）。共享解码器按请求槽位做批处理，其他模型也可使用原生槽位或按序列交换 KV。实现矩阵中所有自回归家族的提示词前缀复用都经过引擎默认启用的 Radix（基数树）前缀缓存（`TS_SCHED_PREFIX_CACHE=0` 或 `--no-prefix-cache` 关闭复用）。DiffusionGemma 不支持自回归 `Forward()`，因此改用 `DiffusionGemmaSampler` 与服务端 `DiffusionBatchScheduler`。它的 [Jev 决策 API](jev_zh-cn.md) 在一份已播种的 canvas 上只做一步去噪，并只对选中的标签做输出投影，直接读出类型化答案的概率；状态可包含文本、图像、上传文档、抽样视频帧和配置的 ASR 转录。Qwen-Image-2.1 同样非自回归：`Forward()` 抛异常，生成通过 `QwenImage21DiffusionModel.GenerateImage()`、编辑通过 `QwenImage21DiffusionModel.EditImage()` 在共享扩散运行时的 FlowMatch-Euler 循环上进行，且并发请求被串行化（扩散网络非线程安全）。各模型的启用方式见上方实现矩阵以及项目根 README。

CLI 和服务端使用相同的[投机解码](../speculative_decoding.md)选项。
未配置独立草稿模型时，可用 `--spec` 加载受支持的内嵌草稿头，如 Unsloth Qwen4 和 GLM-5.3-Flash 的 NextN。
指定匹配的 `--draft-model` 即可启用投机解码，包括预设中的配置。普通解码使用 `--no-spec`，
支持无权重前缀查找的模型可用 `--spec --spec-type ngram`。并发起草和放置限制取决于具体模型。

## 架构对比

| 特性 | Gemma 4 | DiffusionGemma | Qwen 3.5 / 3.6 family | GPT OSS | Nemotron-H | Mistral 3 | Muse-Glimmer |
|---|---|---|---|---|---|---|---|
| 层类型 | 密集 / MoE | Gemma-4 派生 MoE encoder/decoder | 混合（注意力 + 递归）± MoE | MoE | 混合（Mamba2 + 注意力 + FFN，密集或 MoE） | 密集 | 稠密（52 层，32 Q 头 / 2 KV 头） |
| 注意力 | SWA + 全局 | 区分 prompt/canvas 的区域感知注意力 | 全 GQA + Sigmoid Gate | SWA-128（偶数层）+ 全注意力，均带 sinks | 全 GQA（无 RoPE） | 全 GQA | 交错 SWA-2048 + NoPE 全注意力层（39 + 13），带 sigmoid 注意力输出门控 |
| FFN 激活 | GeGLU | Dense GeGLU + top-8 MoE | SwiGLU | SiLUAlphaLimit（带 clamp 的 GLU） | ReLU² | SwiGLU | SwiGLU |
| RoPE 类型 | NeoX + 比例 / 部分 | NeoX，local/global base | NeoX / MRoPE | NeoX + YaRN | 无 | GPT-J + YaRN | ggml NORM（相邻成对交错），仅用于 SWA 层；全注意力层为 NoPE |
| QK-norm | 是 | 是 | 是 | 否 | 否 | 否 | 是（每头；Q norm 权重折入了 qk_scale_factor） |
| V-norm | 是（无权重） | 是（无权重） | 否 | 否 | 否 | 否 | 否 |
| 投影偏置 | 无 | 无 | 无 | 全部都有 | 无 | 无 | 无 |
| 每层缩放 | 是 | encoder / decoder 标量 | 否 | 否 | 否 | 否 | 否（改为输出侧 logit 缩放 0.19612 + tanh 软上限 20.0） |
| Per-Layer Embedding (PLE) | 是 | 否 | 否 | 否 | 否 | 否 | 否 |
| KV 共享 | 是（尾部若干层） | 去噪多步间复用 prompt-KV | 否 | 否 | 否 | 否 | 否 |
| Attention sinks | 否 | 否 | 否 | 是 | 否 | 否 | 否 |
| 环形 KV cache | 是（SWA 层） | 无自回归 KV | 否 | 是（共享运行时在滑动窗口层上保留 768 单元的环，所有后端） | 否 | 否 | 39 个滑动窗口层，按后端每个环含 2,560 或 3,072 个单元 |
| SSM / 递归层 | 否 | 否 | 是（GatedDeltaNet） | 否 | 是（Mamba2） | 否 | 否 |
| 共享专家 | 否 | 否 | 是（qwen35moe / qwen3next） | 否 | 是（可选） | 否 | 否（稠密 FFN） |
| Latent bottleneck FFN | 否 | 否 | 否 | 否 | 是（可选） | 否 | 否 |
| 位置相关 Q 缩放 | 否 | 否 | 否 | 否 | 否 | 是（与 YaRN 配合） | 否 |
| 视觉 | 是 | 是（Gemma 4 的 `gemma4v` 视觉塔，来自 mmproj GGUF 或 HF safetensors 分片） | 是 | 否 | 是（Omni） | 是（Pixtral） | 是（稀疏窗口 2D-RoPE ViT，2×2 像素重排） |
| 音频 | 是 | 否（拒绝） | 否 | 否 | 仅在加载携带 Parakeet 音频塔的伴随 GGUF 时支持（`--mmproj` 或 `TS_NEMOTRON_AUDIO_MMPROJ`）；公开的 Omni GGUF 都不附带 | 否 | 否 |
| 视频 | 是 | 否 | 是（`video_url`） | 否 | 否 | 否 | 仅 1.5 |
| 思维链 | 是 | 否（不提示） | 是 | 是（始终启用） | 是 | 否 | 是（`assistant to=self` 通道） |
| 工具调用 | 是 | 否（拒绝） | 是 | 是 | 是 | 否 | 是（ATEM XML 标记） |
| MTP / NextN 投机解码 | 是（独立 `gemma4-assistant` 草稿 GGUF） | 否 | 是：Qwen 3.6 与 Qwen 3.8-27B 内嵌 NextN（`--spec`）；Qwen 3.8-27B 还可通过 `--draft-model` 加载 DFlash2 块级草稿器 | gpt-oss-20b DFlash 块级草稿器（独立 GGUF，`--draft-model`） | 是：Nemotron 3.5 MTP 头（主干内的 NextN 块，或通过 `--draft-model` 加载的 MTP GGUF）与 Lightning 的 DFlash / DSpark 块级草稿器（`--draft-model`） | 否 | DFlash / DFlash2 (`--draft-model`) |
| 融合 QKV | 是 | 是 | 混合（门控 `attn_q`；递归层输入投影在各部分类型一致时打包为一次乘积） | 是 | 是 | 是 | 否 |
| 融合单调用 decode | 共享运行时每步一张图 | 是（DiffusionModelDecode + lm-head tail） | 是（共享运行时每步一张图；GGML 后端重放上一步的图） | 是（共享运行时每步一张图） | 是（共享运行时每步一张图） | 否 | 图后端上每步一张图 |
| 融合单调用 prefill | 共享运行时每步一张图 | prompt-KV prefill cache | 是（共享运行时每个提示块一张图） | 是（共享运行时每个提示块一张图） | 是（共享运行时每个提示块一张图） | 否 | 图后端上每步一张图 |
| 批量 GPU MoE | 全 MoE 变体已支持（融合整模型 MoE decode/verify）；混合 dense+MoE 待实现 | 融合单 canvas MoE；并发请求由 diffusion scheduler 批处理 | 是（路由专家与门控共享专家在同一步的图中） | 是（路由专家在每步的图中以 `mul_mat_id` + `add_id` 计算） | 是 | n/a | n/a（稠密 FFN） |
| 融合视觉编码器 | 是（`Gemma4VisionTower`：每个后端上一个图程序） | 是（沿用 Gemma 4 的 `Gemma4VisionTower`） | 是（`QwenVLVisionTower`：每个后端上一个图程序；CUDA 上张量核 attention 与融合线性层） | n/a | 标准（RADIO ViT） | 标准（Pixtral） | 是（CUDA 上融合视觉块 + flash attention） |
| 输出解析器 | `Gemma4OutputParser`（始终启用） | `Gemma4OutputParser`（始终启用） | `Qwen35OutputParser` | `HarmonyOutputParser`（始终启用） | `ChatMlOutputParser` | `PassthroughOutputParser` | `MuseGlimmerOutputParser`（始终启用） |

## 新增模型架构

要在 TensorSharp 中加入新的模型架构：

1. 在 `TensorSharp.Models/Models/<Name>/<Name>Model.cs` 创建类并继承 `ModelBase`。
2. 构造函数中：通过 `_gguf.GetXxx()` 读取 GGUF 元数据，调用 `ParseBaseConfig()` 与 `ParseTokenizer()`，调用 `LoadWeights()`，融合权重，然后初始化缓存。
3. 自回归模型实现 `Forward(int[] tokens) → float[]`：embedding → 可选多模态注入 → transformer 层 → final norm → LM head → logits 拷贝。扩散模型需要明确记录替代 sampler 入口，并让不支持的自回归路径显式失败。
4. 实现 `ResetKVCache()` 与 `Dispose()`；如支持 KV 缓存复用则实现 `TruncateKVCache()`。
5. 在 `TensorSharp.Models/Models/<Name>/<Name>Architecture.cs` 中声明架构插件——一个 `ModelArchitectureDescriptor`，写明 GGUF `general.architecture` 别名、工厂方法，以及所有非默认项（多卡模式及其原因、mmproj 伴随文件名提示、面向无元数据 GGUF 的张量检测器、进程级原生调优开关）——然后在 `TensorSharp.Models/Architecture/BuiltInArchitectures.cs` 里为它加**一行**。不再有需要扩展的 switch：`ModelBase.Create()` 通过 `ModelArchitectureRegistry` 解析。
6. 如果模型是多模态的，在模型上实现能力接口：`IVisionCapableModel`（加载视觉塔、接收一段 embedding）与 `IMultimodalPromptExpander`（通过注入器的 `IMultimodalPromptContext` 展开自己的占位符），并按需实现 `IAudioCapableModel` / `IAudioEncoderLoader` / `IMRoPEPositionSink`。`ModelMultimodalInjector` 拥有全部通用记账逻辑且不出现任何模型类型名，因此那里无需改动。
7. 如果模型有自己的对话格式，在 `TensorSharp.Runtime/ChatProtocolRegistry.cs` 里加**一条** `ChatProtocol` 记录。这一条记录同时承载：渲染器、是否绕过 GGUF 自带的 Jinja 模板、媒体占位符 token、`IOutputParser`（实现放在 `TensorSharp.Runtime/OutputParser.cs`）、该解析器是否必须运行、结构化输出语法从何处开始生效、保证多轮前缀复用的 KV cache 生成后缀，以及视频抽帧上限。
8. 在 `docs/models/<name>.md`（与 `<name>_zh-cn.md` 如果你打算双语覆盖）下新增卡片，更新本 README 的实现矩阵，并从项目根 README 链入卡片。
9. 如果模型涉及新的模态、思维链或工具能力，更新 `TensorSharp.Server.Host/testdata/test_multiturn.py` 中 `_detect_capabilities` 的能力门控。
<!-- preserved-index-detail:end -->
