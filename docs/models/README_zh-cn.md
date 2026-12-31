# 选择模型与阅读架构卡片

[English](README.md) | [中文](README_zh-cn.md)

先选择要得到的输出，再检查模型所接受的输入、权重与后端要求。下面是选择索引；每个家族的下载、前向图、实现与验证细节仍在各自卡片中。源码能力、某个测试通过和发布包可用性需要分别核对。

## 按任务开始

| 你要完成的任务 | 下一步 |
|---|---|
| 首次运行本地文本模型 | [快速上手](../getting_started_zh-cn.md) → [Gemma 4 E4B 原生 GGML 路径](gemma4_zh-cn.md#已验证的-gemma-4-e4b-原生-ggml-快速路径)；媒体输入另需匹配投影器。 |
| 在聊天中使用图片、文档或工具 | 从下方文本家族选择；再核对卡片的模态、工具协议与后端限制。 |
| 搜索文本、代码或媒体 | [嵌入指南](../embeddings_zh-cn.md)：Snowflake、MiniLM 与 EmbeddingGemma 2 输出向量；媒体支持取决于编码器。 |
| 生成或编辑图像 | [Qwen-Image-2.1](qwenimage21_zh-cn.md) 或 [MiniMax-H3-Image](minimax-h3-image_zh-cn.md)。参考图格式和许可说明见模型卡片。 |
| 生成视频，或同时生成音频 | [LTX 2.5](ltx-2.5_zh-cn.md)、[MiniMax-H3](minimax-h3_zh-cn.md) 或 [Wan](wan_zh-cn.md)；比较下表的输出区别。 |
| 与模型进行语音对话 | [Sophon-Realtime-4B-Flash](sophon-realtime_zh-cn.md) 或边想边说、能看图片的 [v2 29B](sophon-realtime-v2_zh-cn.md)（中文与英文），或 [LFM3-Omni](lfm3_zh-cn.md#实时对话)；它们都使用 OpenAI 的 Realtime 协议，在 [`/v1/realtime`](../../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime) 上应答。 |
| 语音转写、朗读文本或生成音乐 | [Whisper](whisper_zh-cn.md)、[Kokoro](kokoro_zh-cn.md) 或 [ACE-Step 1.5](ace-step_zh-cn.md)；见下方音频表。 |
| 已经选定模型，需要文件 | [模型下载](../../MODEL_DOWNLOADS_zh-cn.md)与该模型卡片；按卡片核对量化、内存及伴随文件。 |

## 如何阅读支持状态

- **已实现**：代码路径存在；具体设备与检查点覆盖见卡片。
- **条件支持**：需要指定变体、后端、伴随文件或设置。
- **实验性**：该功能或模型明确存在实现或验证限制。
- **夹具级验证**：基于小型合成 / 组件夹具；不能等同完整检查点的验证。
- **已测量**：只覆盖记录中的检查点、硬件、工作负载与构建。
- **不支持**：功能被拒绝或尚未实现。

输入列中的媒体是模型接收的内容；输出列区分文本、决策、图像、视频和向量。媒体通常需要卡片指定的伴随文件。表格不是跨设备的统一验证结论。

## 文本、多模态输入与决策

| 模型家族 / 卡片 | 输入 | 输出 / 任务 | 条件与证据 |
|---|---|---|---|
| [Gemma 4](gemma4_zh-cn.md) | 文本、图像、视频、音频 | 文本 | 条件支持：媒体输入需要匹配投影器。可从 E4B Q8_0 原生 GGML 路径开始。 |
| [Qwen 3.5 / 3.6 / 3.8 27B](qwen35_zh-cn.md) | 文本、图像、视频 | 文本 | 条件支持：NextN 需要保留草稿块的 GGUF；核对变体与后端。 |
| [Qwen3-VL](qwen3vl_zh-cn.md) | 文本、图像、视频 | 文本 | 条件支持：媒体输入需要匹配的投影器（含 DeepStack 合并器）；媒体提示以整图前向运行。 |
| [Qwen4-35B-A3B](qwen4_zh-cn.md) | 文本、图像、采样视频 | 文本 | Metal 预设配置了 DFlash2。CUDA 基础预设默认普通解码，可选内嵌 MTP（`--spec`）或 DFlash2。也可加载本地 BF16 与 ModelOpt NVFP4 Safetensors。 |
| [Qwen 3.8 Flash Next](qwen38-flash-next_zh-cn.md) | 文本、图像、视频 | 文本 | 条件支持：内存放置、张量并行及独立 MTP 头取决于量化与后端。 |
| [Bonsai2 27B](bonsai2_zh-cn.md) | 文本；图像需投影器 | 文本 | 条件支持：仅单设备 GGML。已记录的 Metal 与有限 CPU 检查不能覆盖其他设备。 |
| [GPT OSS](gptoss_zh-cn.md) | 文本 | 文本 | 已实现：显式思考模式与工具。投机解码使用 n-gram 草稿或独立的 gpt-oss-20b DFlash 块级草稿器；后端与缓存要求见卡片。 |
| [Nemotron-H / Omni](nemotron_zh-cn.md) | 文本；Omni 图像；有条件的音频 | 文本 | 条件支持：音频需要公开 GGUF 未附带的 Parakeet 伴随文件。投机解码使用 n-gram 草稿、Nemotron 3.5 MTP 头或 Lightning 的 DFlash / DSpark 块级草稿器。 |
| [Mistral 3](mistral3_zh-cn.md) | 文本、图像 | 文本 | 不支持：显式思考模式与工具。验证范围以具体检查点与后端为准。 |
| [Mistral 5](mistral5_zh-cn.md) | 文本、图像 | 文本 | 已实现：推理（始终开启；low、high 或 xhigh）与工具。投机解码使用 MTP 头、DFlash2 草稿器或 n-gram 草稿。公开检查点在 Metal、CUDA 与 Vulkan 上运行过；MLX 与 CPU 后端只运行过合成检查点。 |
| [Hunyuan Dense](hunyuan-dense_zh-cn.md) | 文本 | 文本 | 仅文本，不支持工具。张量并行、按层切分和混合放置已在模拟设备上检查。 |
| [Inkling 2 Mini](inkling2_zh-cn.md) | 文本，配投影器可输入图像 | 文本 | 单设备循环 MoE，支持思考与工具调用。可选 DSpark 或 DFlash2 草稿模型。 |
| [Raon-1 nano](raon_zh-cn.md) | 文本 | 文本 | 已实现：在 `cpu` 与各 GGML 后端上以整模型前向图运行，单设备或 `--layer-split N` 阶段；Q8_0 已在 `ggml_cuda`、`ggml_cpu` 与 `cpu` 上对照 Transformers 验证。 |
| [LFM3 / LFM3-Omni](lfm3_zh-cn.md) | 文本；Omni 借助投影器输入图像、视频、音频 | 文本；Omni 可输出语音（TTS、语音聊天回复、实时对话） | 有条件：聊天协议与 Omni 的图像、视频、音频输入已与 llama.cpp 端到端核对（Metal、MLX、CPU 路径，以及 NVIDIA A40 上的 ggml_cuda、直连 CUDA 与 ggml_vulkan；文本服务的场景也在 RTX PRO 4500 上运行）。NVFP4 配置的 FP4 张量核心路径（Blackwell）已在这块 RTX PRO 4500（sm_120）上运行。 |
| [Sophon-Realtime-4B-Flash](sophon-realtime_zh-cn.md) | 文本、语音 | 文本、24 kHz 语音 | 有条件：语音需要 ear、talker 及其编解码器，配置会自动下载。已在 A40（`ggml_cuda`、`cuda`、`ggml_vulkan`）与 M5 Pro（`ggml_metal`、`mlx`、`ggml_cpu`）上与原项目自己的服务对照。单设备。 |
| [Sophon-Realtime v2 29B](sophon-realtime-v2_zh-cn.md) | 文本、语音、图像 | 文本、24 kHz 语音 | 有条件：语音需要 ear、talker 及其编解码器与词表，图像需要图片编码器；配置会自动下载全部文件。已在 A40（`ggml_cuda`）上与原项目自己的服务对照，并在 M5 Pro（`ggml_metal`）上运行。单设备。 |
| [GLM 5.x](glm_zh-cn.md) | 文本；仅 5.3-Flash 支持图像 | 文本 | GLM-5.2 与 5.3 使用 `glm-dsa`，启用张量并行时不能用 NextN。GLM-5.3-Flash 使用共享解码器，支持可选 NextN、混合放置与 `ggml_cuda` 多节点。 |
| [DeepSeek V4.1 Flash 1214](deepseek41_zh-cn.md#运行-1214-预设) | 文本，配投影器可输入图像和视频 | 文本 | A40 实测覆盖 CUDA 张量并行和按层切分，以及 Vulkan 专家分层。预设包含 Q8_0 DSpark 草稿模型。 |
| [Muse Spark](muse-spark_zh-cn.md) | 文本；图像需 Spark 投影器 | 文本 | 条件支持：需要多 GPU 或大容量主机内存。已记录 CUDA 测量不能覆盖所有后端；不支持音频。 |
| [MiniMax-M3.1-Flash](minimax-m3_zh-cn.md) | 文本；图像需自行转换的投影器 | 文本 | 条件支持：需要 `ggml_cuda` 与多张 GPU（UD-Q4_K_XL 为 232 GiB）；投影器与 DSpark 草稿器需自行转换。已记录的 8x A40 测量不能覆盖其他后端；不支持音频。 |
| [Muse-Glimmer](muse-glimmer_zh-cn.md)（1.0、1.5） | 文本、图像，1.5 支持视频 | 文本 | [1.5 预设](../../config/muse-glimmer-1.5-30b.json)包含配套的投影器与 DFlash2 草稿模型。两个版本都支持 ATEM 工具调用和连续批处理。 |
| [DiffusionGemma](diffusiongemma_zh-cn.md) | 文本、图像 | 文本 | 不支持：聊天音频、video_url 与工具。Web UI 视频以抽取图像提供。 |
| [Jev (DiffusionGemma)](jev_zh-cn.md) | 文本、图像、抽取的文档 / 帧 / 转录 | 类型化决策 | 条件支持：抽样视频帧及已配置 ASR 的转录；核对导入与概率语义限制。 |

DeepSeek 1017 的默认 YOCO prefill 是近似计算；选择精确设置前请阅读[质量与基准条件](deepseek41_zh-cn.md#unsloth-的-deepseek-v41-flash-1017-gguf)。公开的 Nemotron Omni 伴随文件没有 Parakeet 音频塔。Jev 的文档、视频与音频导入会变成抽取内容、抽样帧或转录文本，覆盖限制见其卡片。

## 图像与视频输出

| 模型家族 / 卡片 | 输入 | 输出 / 任务 | 条件与证据 |
|---|---|---|---|
| [Qwen-Image-2.1](qwenimage21_zh-cn.md) | 文本、可选参考 / 蒙版图像 | 图像 / 图像编辑 | 条件支持：匹配编码器 / VAE 与采样配方；组件验证覆盖随后端变化。 |
| [LTX 2.5 Distilled](ltx-2.5_zh-cn.md) | 文本、图像关键帧；可选身份参考图 | 视频 + 48 kHz 立体声 | 实验性：使用当前两阶段配方与伴随模型；不支持 Vulkan；多 GPU 为 `cuda` 上的 `--layer-split N`（去噪器整块阶段）或 `--tp N`（去噪器块张量并行切分）。 |
| [MiniMax-H3-Image](minimax-h3-image_zh-cn.md) | 文本、最多 16 张参考图、可选编辑遮罩 | 图像生成与编辑，约 4 至 20 MP | 已在 `ggml_cuda`、`ggml_metal` 和直接 `cuda`（含双卡）上使用真实权重实测。使用前请阅读许可说明。 |
| [MiniMax-H3](minimax-h3_zh-cn.md) | 文本、关键帧或由检查点决定的参考媒体 | 视频 + 32 kHz 立体声 | 条件支持：FL2VA / Ref2VA 是不同检查点。组件门控与完整生成验证范围不同。 |
| [Wan 2.1 / 2.2](wan_zh-cn.md) | 文本；图像取决于变体 | 视频（无音频） | 条件支持：按变体匹配编码器 / VAE、采样器与步数；不支持多 GPU。 |

## 音频

| 家族 / 卡片 | 输入 | 输出 / 任务 | 条件与依据 |
|---|---|---|---|
| [Sophon-Realtime-4B-Flash](sophon-realtime_zh-cn.md)、[v2 29B](sophon-realtime-v2_zh-cn.md)、[LFM3-Omni](lfm3_zh-cn.md#实时对话) | 实时或来自文件的语音；文本；图像（v2 与 LFM3-Omni） | 语音与文字回复、实时对话；v2 与 LFM3-Omni 还能转写；Sophon-Realtime 还能用[由录音制作的音色](sophon-realtime-v2_zh-cn.md#用录音制作音色)说话 | 能听会说的对话模型。已在卡片所列的 CUDA、Vulkan、Metal、MLX 与 `ggml_cpu` 后端上验证，语音用 Whisper 核对。 |
| [Whisper](whisper_zh-cn.md) | 任意长度的语音 | 带片段 / 词级时间戳的转写；支持翻译的检查点可翻译 | 已验证：`cpu` 与 `cuda`；英语和普通话长音频文本与 transformers 完全一致。 |
| [Kokoro-82M](kokoro_zh-cn.md) | 普通话文本或音素 | 24 kHz 语音 | 已验证：`cpu`；音素与 Kokoro 管线完全一致。暂无英文文本前端。 |
| [ACE-Step 1.5](ace-step_zh-cn.md) | 风格描述、歌词、速度 / 调式 / 拍号 | 48 kHz 立体声歌曲 | 已验证：`cuda` 与 `cpu` 逐阶段对照 ComfyUI；尚未实现参考音频。 |

## 详细参考与架构开发

<a id="每张卡片的内容"></a>
<a id="已验证的起步路径"></a>
<a id="实现矩阵"></a>
<a id="后端说明"></a>
<a id="连续批处理--分页-kv-缓存"></a>
<a id="架构对比"></a>
<a id="新增模型架构"></a>

完整的[实现矩阵](capability-reference_zh-cn.md#实现矩阵)、[后端说明](capability-reference_zh-cn.md#后端说明)、[批处理与缓存](capability-reference_zh-cn.md#连续批处理--分页-kv-缓存)、[架构对比](capability-reference_zh-cn.md#架构对比)及[新增架构步骤](capability-reference_zh-cn.md#新增模型架构)已移到同目录的详细参考。原有详细内容保留在那里，模型卡片仍是单个家族的阅读入口。

比较速度时请阅读[最新且限定范围的基准](../benchmarks_zh-cn.md)；部署前核对[项目状态](../PROJECT_STATUS_zh-cn.md)与[后端 / 功能支持](../supported_models_zh-cn.md)。如需从张量到推理的连续学习路径，可阅读[配套书籍指南](../BOOK_zh-cn.md)。
