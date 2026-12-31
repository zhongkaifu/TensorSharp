# 模型架构卡片

[English](model_cards.md) | [中文](model_cards_zh-cn.md)

下表链接到中英文模型卡片。按任务选型请看[模型索引](models/README_zh-cn.md)，
比较实现和后端要求请看[能力矩阵](models/capability-reference_zh-cn.md#实现矩阵)。
[模型下载](../MODEL_DOWNLOADS_zh-cn.md)列出权重、配套文件和运行命令。

[快速开始](../README_zh-cn.md#快速开始)使用
[ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)
中的 `gemma-4-E4B-it-Q8_0.gguf`，后端可选 `ggml_cuda`、`ggml_metal` 或 `ggml_vulkan`。
纯文本只需模型本体，图像、视频或音频输入还需要匹配的 `mmproj`。
[Gemma 4 验证记录](models/gemma4_zh-cn.md#已验证的-gemma-4-e4b-原生-ggml-快速路径)
覆盖该模型家族和执行路径，未指定基准测试输入文件的校验和。

| 架构 | GGUF 架构标识 | 功能 | 中文卡片 | English card |
|---|---|---|---|---|
| EmbeddingGemma 2 | `gemma-embedding2` | 8192-token 双向嵌入；文本/代码及配套投影器上的图像、音频、抽样视频；768/512/256/128 维，六条 CPU/GPU 路径实现，质量与性能范围分别记录 | [嵌入指南](embeddings_zh-cn.md) | [Embedding guide](embeddings.md) |
| BERT / XLM-R 嵌入 | `bert` | Snowflake Arctic Embed L v2.0 与 MiniLM 的文本句向量；独立 `--embeddings` 服务与 OpenAI/Ollama API | [嵌入指南](embeddings_zh-cn.md) | [Embedding guide](embeddings.md) |
| DeepSeek V4.1 Flash | `deepseek41` | 共享解码器直接读取 GGUF 中的 Engram 表，可配图像与视频投影器及 DSpark 草稿模型。1214 预设已有 A40 上的 `ggml_cuda` 与 `ggml_vulkan` 服务端实测。 | [models/deepseek41_zh-cn.md](models/deepseek41_zh-cn.md) | [models/deepseek41.md](models/deepseek41.md) |
| GLM 5.x | `glm-dsa`、`glm_dsa`、`glm5next` | GLM-5.2 和 GLM-5.3 走纯文本的 `glm-dsa` 路径。GLM-5.3-Flash 在共享解码器上运行 KDA/MLA，支持图像输入和可选的 NextN。 | [models/glm_zh-cn.md](models/glm_zh-cn.md) | [models/glm.md](models/glm.md) |
| Gemma 4 | `gemma4` | 稠密与 MoE 的文本 + 图像 + 视频 + 音频对话，支持思维链与工具调用；通过独立 `gemma4-assistant` 草稿 GGUF 支持 MTP 投机解码 | [models/gemma4_zh-cn.md](models/gemma4_zh-cn.md) | [models/gemma4.md](models/gemma4.md) |
| DiffusionGemma | `diffusion-gemma`、`diffusion_gemma` | 文本**扩散**生成——用 EntropyBound 去噪采样器取代自回归 decode——并通过 Gemma-4 视觉塔支持图像输入（拒绝音频与 `video_url` 视频；Web UI 上传的视频只会以逐帧普通图像的形式送入模型）。同一模型还提供 [Jev](models/jev_zh-cn.md) 类型化决策 API（`POST /v1/systemone`） | [models/diffusiongemma_zh-cn.md](models/diffusiongemma_zh-cn.md) | [models/diffusiongemma.md](models/diffusiongemma.md) |
| Qwen 3.5 / 3.6 family | `qwen35`、`qwen35moe`、`qwen3next` | 全注意力 + GatedDeltaNet 混合的文本 + 图像对话，稠密或 MoE；Qwen 3.6 内嵌 NextN 草稿块用于投机解码 | [models/qwen35_zh-cn.md](models/qwen35_zh-cn.md) | [models/qwen35.md](models/qwen35.md) |
| Qwen3-VL | `qwen3vl`, `qwen3vlmoe` | 稠密和 MoE 对话模型，配合 DeepStack 投影器支持图像和视频，工具使用 Hermes JSON 格式。 | [models/qwen3vl_zh-cn.md](models/qwen3vl_zh-cn.md) | [models/qwen3vl.md](models/qwen3vl.md) |
| Qwen4-35B-A3B | `qwen4exp` | 40 层、256 个专家，可加载 GGUF 或本地 BF16 / ModelOpt NVFP4 Safetensors。支持的 GGUF 可选内嵌 MTP 或独立的 DFlash2 草稿模型。 | [models/qwen4_zh-cn.md](models/qwen4_zh-cn.md) | [models/qwen4.md](models/qwen4.md) |
| Qwen 3.8 Flash Next | `qwen4exp` | 共享解码器支持文本、图像和视频对话，支持按层切分、张量并行及混合放置。可选独立共享 MTP 头或 DFlash2 草稿模型。公开加载器不支持 MLX。 | [models/qwen38-flash-next_zh-cn.md](models/qwen38-flash-next_zh-cn.md) | [models/qwen38-flash-next.md](models/qwen38-flash-next.md) |
| Bonsai2 27B | `qwen35` 加 `prism.hadamard.*` | 带 PRISM 带符号 Hadamard 旋转与 PQ2_0 / PTQ1_0 低比特权重的稠密 Qwen 3.5 混合架构，加载时转码为 Q2_0；配合伴随投影器支持文本 + 图像；仅支持单设备 GGML 后端 | [models/bonsai2_zh-cn.md](models/bonsai2_zh-cn.md) | [models/bonsai2.md](models/bonsai2.md) |
| GPT OSS | `gptoss`、`gpt-oss` | 带 attention sinks 的 MXFP4 MoE 文本模型，使用 Harmony 思维链 / 工具格式 | [models/gptoss_zh-cn.md](models/gptoss_zh-cn.md) | [models/gptoss.md](models/gptoss.md) |
| Nemotron-H | `nemotron_h`、`nemotron_h_moe`、`nemotron_h_omni` | Mamba2 SSM + 注意力 +（MoE）FFN 混合文本模型；Omni 版本增加图像输入，加载携带 Parakeet 音频塔的伴随 GGUF 后还支持音频。运行在共享解码运行时上；用 Nemotron 3.5 MTP 头、Nemotron 3.5 Lightning 公开的 DFlash / DSpark 块级草稿器或 n-gram 草稿做投机解码 | [models/nemotron_zh-cn.md](models/nemotron_zh-cn.md) | [models/nemotron.md](models/nemotron.md) |
| Mistral 3 | `mistral3`（以及标为 `llama` 的 Mistral Small 3.x 文件） | 稠密文本 + 图像对话，YaRN 校正 RoPE 与 Pixtral 视觉编码器 | [models/mistral3_zh-cn.md](models/mistral3_zh-cn.md) | [models/mistral3.md](models/mistral3.md) |
| Mistral 5 | `nemochonk` | 混合专家模型，文本 + 图像对话、推理与工具：门控 delta-product、稀疏注意力、512 个潜空间专家、三路残差流；MTP 头与 DFlash2 草稿器 | [models/mistral5_zh-cn.md](models/mistral5_zh-cn.md) | [models/mistral5.md](models/mistral5.md) |
| Hunyuan Dense | `hunyuan-dense` | 腾讯的稠密 Hunyuan 解码器，例如 Hy-MT2 系列；仅文本，不支持工具调用与思维链；多 GPU 与批处理由共享解码运行时提供 | [models/hunyuan-dense_zh-cn.md](models/hunyuan-dense_zh-cn.md) | [models/hunyuan-dense.md](models/hunyuan-dense.md) |
| LFM3 / LFM3-Omni | `lfm3` | Liquid 的 LFM3-1.7B（推理、Qwen3-Coder XML 工具调用）与 LFM3-Omni-2B（借助投影器输入图像、视频与音频）；配置与 TensorAgent 条目已固定版本；聊天协议与 llama.cpp 逐字节一致 | [models/lfm3_zh-cn.md](models/lfm3_zh-cn.md) | [models/lfm3.md](models/lfm3.md) |
| Sophon-Realtime | `qwen3` | Sophon-Realtime-4B-Flash：通过 `/v1/realtime` 进行中文与英文语音对话；由模型自己判断一轮是否结束，边写边说，可用自带的音色，也可用由录音制作的音色；配置与 TensorAgent 条目已固定版本 | [models/sophon-realtime_zh-cn.md](models/sophon-realtime_zh-cn.md) | [models/sophon-realtime.md](models/sophon-realtime.md) |
| Sophon-Realtime v2 29B | `qwen35` | 通过 `/v1/realtime` 进行语音对话，由 27B 模型边想边说，并支持函数调用、图片与转写；由模型自己判断一轮是否结束；支持由录音制作的音色；配置与 TensorAgent 条目已固定版本 | [models/sophon-realtime-v2_zh-cn.md](models/sophon-realtime-v2_zh-cn.md) | [models/sophon-realtime-v2.md](models/sophon-realtime-v2.md) |
| Raon-1 nano | `raon1nano` | 纯文本 RDA/MLA 混合架构，运行于 CPU 与 GGML。加载器跳过 MTP 文件中的 NextN 权重。 | [models/raon_zh-cn.md](models/raon_zh-cn.md) | [models/raon.md](models/raon.md) |
| Inkling 2 Mini | `inkling2`, `inkling2_loop` | 循环 MoE，单设备运行，支持思考、工具调用与静态图片。 | [models/inkling2_zh-cn.md](models/inkling2_zh-cn.md) | [models/inkling2.md](models/inkling2.md) |
| Muse-Glimmer | `muse-glimmer`、`muse_glimmer` | 文本和图像对话，支持思考与 ATEM 工具调用。1.5 版新增视频输入、四档思考等级及配套的 DFlash2 草稿模型。 | [models/muse-glimmer_zh-cn.md](models/muse-glimmer_zh-cn.md) | [models/muse-glimmer.md](models/muse-glimmer.md) |
| Muse Spark | `muse-spark`、`muse_spark` | 816B-A42B 稀疏 MoE 的文本 + 图像对话，支持思维链与 ATEM 工具调用。在 `ggml_cuda` / `ggml_vulkan` 上，原生整模型执行器每个微批提交一张横跨全部 GPU 与 CPU 的 GGML 图，带按专家栈的放置、NUMA 本地主机专家、按层切分的流水线 prefill、批处理 decode / prefill 与共享前缀检查点；`ggml_cuda` 上的 `--tp N` 通过 ggml 的 meta 后端运行它，`TS_MUSE_SPARK_NATIVE=0` 与 `ggml_vulkan` 上的 `--tp N` 走逐算子路径；仅支持 n-gram 投机 | [models/muse-spark_zh-cn.md](models/muse-spark_zh-cn.md) | [models/muse-spark.md](models/muse-spark.md) |
| MiniMax-M3.1 | `minimax-m3`、`minimax_m3` | MiniMax-M3.1-Flash，428B-A23B 稀疏 MoE，每层都是 MiniMax 稀疏注意力：文本 + 图像对话，支持自适应思维链、命名空间 XML 工具调用，以及由语法强制的 `tool_choice` / JSON 模式。`ggml_cuda` 上的原生整模型执行器每个微批提交一张 GGML 图，带 TensorSharp CUDA MSA 内核、按层切分的流水线 prefill、主机专家、批量 decode/prefill 与共享前缀检查点；`--tp N` 通过 ggml 的 meta 后端运行；按层切分时可通过独立 `--draft-model` GGUF 做 DSpark 块级投机解码 | [models/minimax-m3_zh-cn.md](models/minimax-m3_zh-cn.md) | [models/minimax-m3.md](models/minimax-m3.md) |
| Qwen-Image-2.1 | `qwen_image`、`qwen-image` | 文生图、参考图编辑与遮罩局部编辑；Qwen3-VL-8B 编码器与专用 2.1 VAE；不合并的 LoRA 插件、默认启用的前缀 KV 缓存，以及 GGML CUDA / Vulkan 上的扩散 Transformer 张量并行；也可在纯 C# 的 `cpu` 后端上运行 | [models/qwenimage21_zh-cn.md](models/qwenimage21_zh-cn.md) | [models/qwenimage21.md](models/qwenimage21.md) |
| MiniMax-H3-Image | `minimax-h3-image`, `minimax_h3_image` | 文生图、参考图与遮罩编辑。许可说明见模型卡片。 | [models/minimax-h3-image_zh-cn.md](models/minimax-h3-image_zh-cn.md) | [models/minimax-h3-image.md](models/minimax-h3-image.md) |
| MiniMax-H3 | `minimax-h3`、`minimax_h3` | **音视频联合生成**——提示词（可选关键帧或参考图）→ 视频 **+ 原生 32 kHz 立体声音频**，由同一个扩散 Transformer 在一份打包潜变量里一起生成；支持文生视频、图生视频（照片作为首帧）、首尾帧、参考生视频，全部使用 CFG-free 的 `--cfg 1.0`，默认 20 步；FL2VA 可加可选的 LightX2V Turbo LoRA 插件，按锁定配方只跑 8 或 4 步（4 步配方为推断所得） | [models/minimax-h3_zh-cn.md](models/minimax-h3_zh-cn.md) | [models/minimax-h3.md](models/minimax-h3.md) |
| LTX 2.5 Distilled（实验性） | `ltx-2.5`（含别名与张量识别） | 文本/图像→视频 + 48 kHz 立体声音频；半尺寸八步 ancestral Euler、x2 潜变量上采样、全尺寸三步细化，CFG 1；首尾/定时关键帧与可选 Ingredients 身份参考 | [models/ltx-2.5_zh-cn.md](models/ltx-2.5_zh-cn.md) | [models/ltx-2.5.md](models/ltx-2.5.md) |
| Wan 视频 | `wan`、`wan2.1`、`wan2.2` | **视频生成，仅视频**——提示词（可选首帧图）→ H.264 MP4，涵盖 Wan 2.1 T2V 与 Wan 2.2 TI2V-5B / A14B；换用步数蒸馏检查点可把 100 次 DiT 前向的官方配方降到 4 次 | [models/wan_zh-cn.md](models/wan_zh-cn.md) | [models/wan.md](models/wan.md) |
| Whisper | `whisper` | 在 `cpu` 和 `cuda` 上转写语音，支持分段与词级时间戳。 | [models/whisper_zh-cn.md](models/whisper_zh-cn.md) | [models/whisper.md](models/whisper.md) |
| Kokoro-82M | `kokoro` | 在 `cpu` 上将中文文本或音素合成为 24 kHz 单声道语音。 | [models/kokoro_zh-cn.md](models/kokoro_zh-cn.md) | [models/kokoro.md](models/kokoro.md) |
| ACE-Step 1.5 | `ace-step-1.5` | 在 `cuda` 或 `cpu` 上根据描述和歌词生成 48 kHz 立体声音乐。 | [models/ace-step_zh-cn.md](models/ace-step_zh-cn.md) | [models/ace-step.md](models/ace-step.md) |

每张卡片会把工程师或研究员从“从未听说过这个模型”带到“可以解释它的前向计算图，
并能在 TensorSharp 中复现推理路径”，统一覆盖：

1. 已核对的下载入口与可运行 CLI / Server 命令
2. 来源与目标（提供方、GGUF 架构标识、模态、思维链、工具调用）
3. 模型架构（顶层模块图、层数、每层异构性）
4. 前向计算图（per-token decode 与多 token prefill 中算子的精确顺序）
5. 组件细节（attention、FFN/SSM、routing、normalization、RoPE 变体、视觉/音频编码器）
6. 参数与配置（GGUF 元数据 key、权重张量命名、dtype 要求）
7. TensorSharp 实现走读
8. Prefill 优化
9. Decode 优化
10. 内存与 KV cache 策略
11. 多模态管线（如适用）
12. 输出解析器与聊天模板
13. 优化机会

新增架构时，请按
[`docs/models/README_zh-cn.md`](models/README_zh-cn.md#新增模型架构) 中的清单操作。
