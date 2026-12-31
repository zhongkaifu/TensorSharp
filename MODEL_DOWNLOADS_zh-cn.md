# 模型下载
[English](MODEL_DOWNLOADS.md) | [中文](MODEL_DOWNLOADS_zh-cn.md)

> [TensorSharp](README_zh-cn.md) 文档的一部分。另见[各模型架构卡片](docs/models/README_zh-cn.md)。


下表提供各模型的 GGUF 下载入口和匹配的伴随文件。请根据硬件条件选择合适的量化版本（Q4_K_M / UD-Q4_K_XL 适合低内存，Q8_0 适合更高质量等）。标注“可选”的条目是提速用的产物——步数蒸馏 checkpoint、推测解码 draft 模型。不下载也能跑通，但它们往往就是“几分钟”和“几小时”的差别，动手前请先扫一眼。

**Qwen4-35B-A3B Safetensors。** 文本推理可使用[官方 BF16 快照](https://huggingface.co/Qwen/Qwen4-35B-A3B)或 [RadixArk ModelOpt NVFP4 快照](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)。请将配置、分词器、张量索引与分片保留在同一快照中。`--model` 可指向本地快照目录、索引文件或索引中的任一分片。首次加载会创建派生权重缓存。详见 [Qwen4 的 CUDA 用法与磁盘空间要求](docs/models/qwen4_zh-cn.md#hugging-face-safetensors)。

| 架构 | 模型 | GGUF 下载 |
|---|---|---|
| 嵌入编码器（`bert` / XLM-R） | Snowflake Arctic Embed L v2.0，Q8_0，1024 维 | [fisher046/snowflake-arctic-embed-l-v2.0-Q8_0-GGUF](https://huggingface.co/fisher046/snowflake-arctic-embed-l-v2.0-Q8_0-GGUF)，文件 `snowflake-arctic-embed-l-v2.0-q8_0.gguf`；约 635 MB；使用 `--embeddings`。固定修订版、校验和与示例见[指南](docs/embeddings_zh-cn.md) |
| 嵌入编码器（`bert`） | all-MiniLM-L6-v2，Q8_0，384 维 | [second-state/All-MiniLM-L6-v2-Embedding-GGUF](https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF)，文件 `all-MiniLM-L6-v2-Q8_0.gguf`；约 25 MB；使用 `--embeddings` |
| Gemma 4 已验证原生规格 | gemma-4-E4B-it Q8_0 | [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)；推荐公开文件为 `gemma-4-E4B-it-Q8_0.gguf`，另有低内存 Q4_K_M；同仓库投影器为 `mmproj-gemma-4-E4B-it-Q8_0.gguf` |
| Gemma 4 | 12B / 26B-A4B QAT | [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) / [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF)；同仓库含 `mmproj-BF16.gguf`，以及匹配的 MTP draft（`mtp-gemma-4-12B-it.gguf` / `mtp-gemma-4-26B-A4B-it.gguf`，可选，仅用于推测解码） |
| Gemma 4 | 31B / 26B-A4B | [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) / [ggml-org/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF)；同仓库含 mmproj |
| Gemma 4 | E4B / 26B-A4B MTP draft（可选，仅用于推测解码） | [AtomicChat E4B assistant](https://huggingface.co/AtomicChat/gemma-4-E4B-it-assistant-GGUF) / [AtomicChat 26B assistant](https://huggingface.co/AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF)；用 `--draft-model` 加载，指定它本身就会开启推测解码；仅与匹配尺寸的目标配对 |
| Qwen 3.5 | Qwen3.5-9B | [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)，投影器 `mmproj-F16.gguf` |
| Qwen 3.5 | Qwen3.5-35B-A3B | [ggml-org/Qwen3.5-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-35B-A3B-GGUF)，投影器 `mmproj-Qwen3.5-35B-A3B-Q8_0.gguf` |
| Qwen 3.6 | Qwen3.6-35B-A3B（保留 NextN，支持图像和视频） | [unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)，投影器 `mmproj-F16.gguf`。**注意不要下载基础仓库** [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)：它的文件名完全相同，但剥离了 NextN 块，`--spec` 会静默回落到普通解码 |
| Qwen 3.8 | Qwen3.8-27B（稠密混合，内嵌 NextN MTP，支持图像和视频） | [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)，如 `Qwen3.8-27B-UD-Q4_K_XL.gguf`，即 [`config/agent-qwen3.8-27b.json`](config/agent-qwen3.8-27b.json) 以提交与 SHA-256 固定的文件；它保留 `--spec` 所需的 NextN 块，同仓库有投影器 `mmproj-BF16.gguf`（需用 `--mmproj` 指定）。它与 Qwen 3.5 一样，在所有后端上由共享运行时的 `Qwen35RuntimeModel` 运行。可选提速产物：DFlash2 分块 draft [z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF)，用 `--draft-model` 加载后取代 NextN 块。详见[投机解码](docs/models/qwen35_zh-cn.md#12-投机解码) |
| Qwen 3.8 Flash Next | Qwen3.8-Flash-Next（混合 MoE，支持图像） | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)；每种量化一个子目录（`UD-Q2_K_XL/` 等），均为多分片，`--model` 指向 `-00001-of-` 分片。`UD-Q2_K_XL/` 共四个分片、79,580,752,666 字节（79.6 GB），在 48 GB 的 Apple 芯片 Mac 上也能运行，因为 `ggml_metal` 按需从 SSD 读取 n-gram 表与大部分路由专家（用上一版文件实测于 M5 Pro；见模型卡片的[超出内存运行](docs/models/qwen38-flash-next_zh-cn.md#超出内存运行)）。预设和 TensorAgent 的桌面目录（`UD-IQ1_M/` 从 32 GB 档起，`UD-Q2_K_XL/` 从 48 GB 档起）从 revision `f5d175de` 下载发布方 2026-11-13 上传的文件，并按大小与 SHA-256 校验。同仓库的 `mmproj-BF16.gguf` 启用图像输入，多图提示与多轮图像会话都可用：CLI 会在模型旁边找到它，服务端需用 `--mmproj` 指定。`general.architecture` 为 `qwen4exp`。多卡机器上 `--layer-split N` 走的是**按层切分**——整层落在单卡，也是 llama.cpp 对这个架构唯一提供的多卡模式——买到的是容量而不是速度，见 [USAGE_zh-cn.md](USAGE_zh-cn.md#张量并行与分布式推理)。可选的提速产物：共享 MTP 头 `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`（选带 `-shared-` 的那个，而不是旁边其他 `MTP/mtp-*` 头：加载器只接受共享目标张量的 NextN 块；2,786,568,256 字节，取自本仓库的 revision `38bb39ee97821de2c9009abb7e93950eec396e66`），是单个 GGUF，在模型可加载的任一后端上用 `--draft-model` 加载。在三张 A40 上以 UD-Q2_K_XL 用已移除的 `Qwen4ExpModel` 实测，它在大量照抄的输出上有收益（采用 2026-09-17 加入的精确 verify 行 kernel 后，192 token 代码照抄流约 1.7 倍：83.2 对普通 49.1 tok/s；此前为 1.75-1.96 倍），但 512 token 散文的解码反而变慢（44-46 对 52 tok/s，测于该改动之前）；见 [qwen38-flash-next_zh-cn.md](docs/models/qwen38-flash-next_zh-cn.md#共享-mtp-头的投机解码)。`--tp N` 在 `cuda` 与 `ggml_cuda` 上运行共享运行时的按 rank 计算图，`--tp T --layer-split P` 则让每个整层阶段在它的 T 张 GPU 上运行这些计算图；见[多 GPU](docs/models/qwen38-flash-next_zh-cn.md#多-gpu)。 |
| Qwen4 | Qwen4-35B-A3B（MoE，约 3B 激活，支持图像） | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)；每种量化一个子目录（`UD-Q4_K_XL/`、`UD-IQ4_XS/` 等），均为两个分片：先是含专家的主干，然后是 11.5 GB 的逐层输入 n-gram 表（各量化共用同一文件）；`--model` 指向 `-00001-of-00002` 分片。引擎在主机上从文件映射按行读取 n-gram 表，从不把它绑定到 GPU，因此 `UD-Q4_K_XL/`（36.2 GB）可在 48 GB 的 Apple 芯片 Mac 上运行（[`config/qwen4-35b-a3b.json`](config/qwen4-35b-a3b.json)），`UD-IQ4_XS/`（32.0 GB）可把全部专家放在一块 24 GB 的 NVIDIA GPU 上（[`config/qwen4-35b-a3b-cuda.json`](config/qwen4-35b-a3b-cuda.json)）。同一仓库的 `mmproj-F16.gguf` 启用图像输入。未配置外部草稿模型时，`--spec` 可启用内嵌 MTP，无需仓库中的 `MTP/` 文件。Metal 预设配置了 DFlash2。CUDA 基础预设默认普通解码，可叠加 [DFlash2 文本配置](config/local/qwen4-35b-a3b-cuda-dflash2.json)。`general.architecture` = `qwen4exp`。TensorAgent 桌面目录（48 GB 档）从 revision `3260a77d` 下载 UD-Q4_K_XL 分片与投影器（2026-12-09 发布，重新训练了 MTP 头，模型其余部分与首发版本相同）。下载、CLI / 服务端用法、内嵌 MTP 与验证范围见 [Qwen4 模型卡片](docs/models/qwen4_zh-cn.md)。 |
| Qwen3-VL | Qwen3-VL-30B-A3B-Instruct（MoE，支持图像和视频） | [Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF)——例如 `Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf`；mmproj `mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf`（含 DeepStack 合并器）在同一仓库。见 [docs/models/qwen3vl_zh-cn.md](docs/models/qwen3vl_zh-cn.md) |
| Bonsai2 | Ternary-Bonsai-2-27B（PQ2_0 / PTQ1_0，支持图像） | [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/tree/b072e1d3b35a0a630cece372c2127528e0994386)，revision `b072e1d3b35a0a630cece372c2127528e0994386`（Apache-2.0）——`Ternary-Bonsai-2-27B-PQ2_0.gguf`（7.21 GB）或 `Ternary-Bonsai-2-27B-PTQ1_0.gguf`（5.95 GB）；请按 [bonsai2_zh-cn.md](docs/models/bonsai2_zh-cn.md) 中的 SHA-256 校验。两者都声明 `general.architecture` = `qwen35`，带 PRISM 带符号 Hadamard 元数据（`prism.hadamard.*`）和自定义张量类型 PQ2_0 / PTQ1_0，TensorSharp 在加载时把它们无损转码为 GGML Q2_0（在内存中比存储的数据分别多占约 6% / 29%）。同仓库的配套投影器 `Ternary-Bonsai-2-27B-mmproj-BF16.gguf` / `-mmproj-Q8_0.gguf` 启用图像输入：CLI 会在模型旁边找到它们，服务端需用 `--mmproj` 指定。仅支持单设备 GGML 后端（`cpu`、`cuda`、`mlx` 与 `--tp` 会被拒绝）；目前的端到端验证只在 Metal（M5 Pro）上完成。TensorAgent 的实验性条目从这个 revision 下载 PTQ1_0 文件，以及可选的 Q8_0 投影器，最低需要 16 GB 设备档位 |
| GPT OSS | gpt-oss-20b（MoE） | [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF)，文件 `gpt-oss-20b-MXFP4.gguf`（注意 `MXFP4` 为大写）；纯文本，无投影器。可选提速产物：DFlash 块级草稿器 [EntityDeletr/gpt-oss-20b-DFlash-GGUF](https://huggingface.co/EntityDeletr/gpt-oss-20b-DFlash-GGUF) 中的 `gpt-oss-20b-DFlash.gguf`（Q5_K_M，0.599 GB，revision `93855ebf`），即 [z-lab/gpt-oss-20b-DFlash](https://huggingface.co/z-lab/gpt-oss-20b-DFlash) 的 GGUF，用 `--draft-model` 加载，本身即可启用投机；见 [gptoss_zh-cn.md](docs/models/gptoss_zh-cn.md) |
| Nemotron-H | Nemotron-H-8B / 47B Reasoning | [8B](https://huggingface.co/bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF) / [47B](https://huggingface.co/bartowski/nvidia_Nemotron-H-47B-Reasoning-128K-GGUF) |
| Nemotron-H | Nemotron 3 Nano Omni 30B-A3B | [unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF)，图像输入需 `mmproj-BF16.gguf`。除非加载了单独转换的音频配套 GGUF，音频输入会被拒绝（HTTP 400 / CLI 错误）：这些 GGUF 不带音频塔，见 [nemotron_zh-cn.md §4.6-4.7](docs/models/nemotron_zh-cn.md) |
| Nemotron 3.5 | Nemotron-3.5-Lightning-30B-A3B（23 Mamba-2 + 23 MoE + 6 注意力的混合架构） | [unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)，例如 `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MXFP4_MOE.gguf`（MoE 专家为 MXFP4，约 17 GB）；`general.architecture` = `nemotron_h_moe`。更小 / 其他量化见 [ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF)（BF16/Q4_0/Q8_0 与独立的 MTP GGUF）。TensorSharp 在这个主干上用 n-gram 草稿、它的 MTP 头（主干内的 NextN 块，或通过 `--draft-model` 加载的 MTP GGUF），以及 ggml-org 仓库中的 DFlash 与 DSpark 块级草稿器（`dflash-` / `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf`，通过 `--draft-model` 加载）做投机解码。在一张 A40 上的 Lightning Q4_0 实测：`ggml_cuda` 上 MTP 头的草稿接受率为 64.5-85.7%，decode 为 1.12-1.24 倍；DSpark 在 `ggml_cuda` 上为普通解码的 0.85-1.52 倍，在 `cuda` 上为 1.03-1.58 倍，DFlash 为 0.74-1.22 倍（见 [nemotron_zh-cn.md](docs/models/nemotron_zh-cn.md#块级草稿器dflash--dspark)） |
| Nemotron 3.5 | DSpark 投机 drafter，第三方导出——**未测试** | [magnitudedev/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark-GGUF](https://huggingface.co/magnitudedev/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark-GGUF)（官方 DSpark 模块的 llama.cpp DFlash 导出版）。未在 TensorSharp 上验证；已验证的 DSpark drafter 是上一行 ggml-org 的 `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf` |
| Mistral 3 | Mistral-Small-3.1-24B-Instruct | [bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF)，Pixtral 投影器 `mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf` |
| Mistral 5 | NemoChonk-Nano-95B-A7B-Preview（混合 MoE，7B 激活，支持图像） | [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429)，修订 `230bd636`：`NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf`（26.8 GB，即 [`config/mistral-5-nano.json`](config/mistral-5-nano.json) 与 [`config/mistral-5-nano-cuda.json`](config/mistral-5-nano-cuda.json) 使用的文件）、UD-IQ3_XXS（41.4 GB）或 `UD-Q4_K_XL/`（两个分片共 53.4 GB）；图像输入用 `mmproj-BF16.gguf`；MTP 头为 `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`（3.5 GB）。DFlash2 草稿器：[tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6)（1.1 GB，`model.safetensors` 及其 `config.json`）。许可证并非开源许可证，见 [Mistral 5 卡片](docs/models/mistral5_zh-cn.md#许可证) |
| Hunyuan Dense | 腾讯稠密 Hunyuan 检查点（`hunyuan-dense`） | 任何 `general.architecture` 为 `hunyuan-dense` 的 GGUF 均可加载，例如 Hy-MT2 系列（参考对话模板取自 `tencent/Hy-MT2-1.8B`）。仅文本（多 GPU 由共享解码运行时提供），没有投影器也没有草稿模型。见 [hunyuan-dense](docs/models/hunyuan-dense_zh-cn.md) |
| Raon-1 nano | KRAFTON Raon-1 nano 3.1B（mHC + PLE + RDA/MLA 混合，`raon1nano`） | [KRAFTON/Raon-1-nano-gguf](https://huggingface.co/KRAFTON/Raon-1-nano-gguf/tree/67d566c2064079b67d0623c5a4acb981e13475cb)（修订 `67d566c2`）— `raon-1-nano-Q8_0.gguf`（3.39 GB，对照测试所用文件）；另有 Q4_K_M、Q6_K、F16。`*_MTP` 文件可加载，但其 NextN 块不运行。仅文本。可使用单设备，或在 `ggml_cuda` 与 `ggml_vulkan` 上按层切分。见 [raon](docs/models/raon_zh-cn.md) |
| LFM3 | LFM3-1.7B（短卷积 + 注意力混合；推理、工具调用） | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2)，版本 `cd0c74c5` —— `LFM3-1.7B-Q4_K_M.gguf`（1.10 GB，即 [`config/lfm3-1.7b.json`](config/lfm3-1.7b.json) 的文件）；另有 Q5_K_M、Q6_K、Q8_0、BF16、F16、量化感知的 `QAD-Q4_0` 与 `NVFP4`（仅 FFN 权重，用于 Blackwell：[`config/lfm3-1.7b-nvfp4.json`](config/lfm3-1.7b-nvfp4.json)；其 FP4 张量核路径已在 sm_120 GPU 上运行）。`general.architecture` = `lfm3`；没有投影器，没有草稿模型。见 [lfm3](docs/models/lfm3_zh-cn.md) |
| LFM3 | LFM3-Omni-2B（图像、视频、音频输入） | [LiquidAI/LFM3-Omni-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72)，版本 `d508b88f` —— `LFM3-Omni-2B-Q4_K_M.gguf`（1.10 GB）+ `mmproj-LFM3-Omni-2B-Q8_0.gguf`（507 MB），即 [`config/lfm3-omni-2b.json`](config/lfm3-omni-2b.json) 的文件。一个 mmproj 同时包含视觉编码器、音频编码器与语音生成器（语音回复：TTS、聊天 `modalities` 中的 audio，以及 `/v1/realtime` 上的实时对话）。没有它也能进行文本对话。`general.architecture` 与 1.7B 相同，为 `lfm3` |
| Sophon-Realtime | Sophon-Realtime-4B-Flash（中文与英文语音对话） | [Xylolabs/Sophon-Realtime-4B-Flash-GGUF](https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF/tree/baf989385031c4fb4d0d7abb0a74465447cd56d7)，版本 `baf98938` —— `Sophon-Realtime-4B-Flash-Q8_0.gguf`（4.28 GB，推荐）或 `-Q4_K_M.gguf`（2.50 GB）；`general.architecture` = `qwen3`。要听和说还需要原项目的文件，按发布的原样读取：[adventists-ai/Sophon-Realtime-4B-Flash-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash-MLX/tree/42cf281bbb5f5a0869912d64a19771a0e5278394) 中的 `ear/ear.safetensors`（395 MB，用于 `--mmproj`）与 `voices/*.npy`，以及 [adventists-ai/Sophon-Realtime-4B-Flash](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash/tree/052cb79374c1e91450a223f43f33da030a06f9e4) 中的 `talker/model.safetensors`（3.86 GB）与 `talker/speech_tokenizer/model.safetensors`（682 MB）。[`config/sophon-realtime-4b-flash.json`](config/sophon-realtime-4b-flash.json)（9.2 GB）与 [`config/sophon-realtime-4b-flash-q4.json`](config/sophon-realtime-4b-flash-q4.json)（7.4 GB）会下载全部文件。Apache-2.0。见 [sophon-realtime](docs/models/sophon-realtime_zh-cn.md) |
| Sophon-Realtime | Sophon-Realtime v2 29B（语音对话，边想边说，能看图片） | [adventists-ai/Sophon-Realtime-v2-29B-GGUF](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF/tree/50c2990c9c7342ebeff340d50aa7dc8647f5d6f2)，版本 `50c2990c` —— `DuplexJev-27B-Q8_0.gguf`（28.60 GB）或 `DuplexJev-27B-Q4_K_M.gguf`（16.74 GB）；`general.architecture` = `qwen35`。要听、看和说还需要原项目的文件，按发布的原样读取：[adventists-ai/Sophon-Realtime-v2-29B-MLX](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-MLX/tree/95dd319b7e2b77eb73decc7ffb736babdf5fdbe0) 中的 `ear/ear.safetensors`（780 MB，用于 `--mmproj`），以及 [adventists-ai/Sophon-Realtime-v2-29B](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B/tree/15ec51a36e4dc9292c9c81df40198e2ed92f8e7c) 中的 `vision/visual.safetensors`（921 MB，用于图片）、`talker/model.safetensors`（3.86 GB）、`talker/speech_tokenizer/model.safetensors`（682 MB）、`talker/vocab.json` 与 `talker/merges.txt`。[`config/sophon-realtime-v2-29b.json`](config/sophon-realtime-v2-29b.json)（34.8 GB）与 [`config/sophon-realtime-v2-29b-q4.json`](config/sophon-realtime-v2-29b-q4.json)（23.0 GB）会下载全部文件。Apache-2.0。见 [sophon-realtime-v2](docs/models/sophon-realtime-v2_zh-cn.md) |
| Inkling 2 Mini | 循环 MoE，视觉塔可选 | [ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) 提供 Q8_0 和 IQ4_NL。图片输入另需 `mmproj-Inkling-2-Mini-BF16.gguf`。后端与投机解码见 [Inkling 2 卡片](docs/models/inkling2_zh-cn.md)。 |
| Muse-Glimmer | Muse-Glimmer-30B（稠密，支持图像） | [unsloth/Muse-Glimmer-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF)，如 `Muse-Glimmer-30B-UD-Q4_K_XL.gguf` 或 `Muse-Glimmer-30B-Q8_0.gguf`；`general.architecture` 为 `muse-glimmer` / `muse_glimmer`。图像输入需同仓库的 `mmproj-Muse-Glimmer-30B-Q8_0.gguf`：传 `--image` 时 CLI 会在模型旁边找到它，服务端则需用 `--mmproj` 指定。可选提速产物：同仓库的 DFlash 分块 draft `dflash-kquant.gguf`，或更新的 DFlash2 draft [z-lab/Muse-Glimmer-30B-DFlash2-GGUF](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2-GGUF)（16 GB 显卡上优先选 `-Q4_K_M`，见 [speculative_decoding.md](docs/speculative_decoding.md#what-to-expect) 中关于 draft 大小的说明），用 `--draft-model` 加载后支持贪心和采样解码 |
| Muse-Glimmer 1.5 | Muse-Glimmer-1.5-30B（稠密，支持图像与视频） | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)：INT4 权重 `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（15.7 GB）、投影器 `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`（1.7 GB，用 `--mmproj`）与 DFlash 2 草稿模型 `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1.9 GB，用 `--draft-model`）。[`config/muse-glimmer-1.5-30b.json`](config/muse-glimmer-1.5-30b.json) 会下载并校验这三个文件。在 M5 级 Mac 与 `ggml_cuda` 上，INT4 权重使用 TensorSharp 自有的 INT8 x INT4 乘法：见 [Muse-Glimmer 1.5](docs/models/muse-glimmer_zh-cn.md#muse-glimmer-15) |
| Muse Spark | Muse-Spark-Open-816B-A42B（816B-A42B MoE，支持图像） | [unsloth/Muse-Spark-Open-816B-A42B-GGUF](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B-GGUF)：每个量化档一个子目录，各为一组分片：`UD-IQ3_XXS/` 为 8 个分片、317 GiB（即实测所用的量化），`UD-Q3_K_XL/` 为 10 个分片、374 GiB，`UD-Q4_K_XL/` 为 12 个分片。同一量化档的所有分片需放在同一目录，`--model` 指向其中任意一片即可；后续分片只含切分元数据，不能单独作为模型加载。`general.architecture` 为 `muse-spark` / `muse_spark`。图像输入需用 `--mmproj` 指定仓库根目录下的 `mmproj-Q8_0.gguf`（2.2 GB）；Muse-Glimmer-30B 的投影器输出宽度不同，会被拒绝。实测配置为十张 46 GB A40，全部专家都放在显存中（见下方运行示例）。没有草稿器：投机解码只能用无权重的 n-gram |
| MiniMax-M3.1 | MiniMax-M3.1-Flash（428B-A23B MoE，支持图像，`minimax-m3`） | [unsloth/MiniMax-M3.1-Flash-GGUF](https://huggingface.co/unsloth/MiniMax-M3.1-Flash-GGUF)：`UD-Q4_K_XL/` 为 7 个分片，共 249,402,105,310 字节（232.3 GiB）；`--model` 指向 `-00001-of-00007` 分片。该仓库标注为仍在制作中，尚未发布 mmproj 与 DSpark 草稿器：两者都需用 [unslothai/llama.cpp PR #320](https://github.com/unslothai/llama.cpp/pull/320)（`minimax-m31` @ `ef8f94cc`）的转换器从 [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) 转换，只需配置 / 分词器文件、第 13 与 48 个 safetensors 分片（视觉塔）以及 `dspark/`，得到 `mmproj-MiniMax-M3.1-Flash-BF16.gguf`（1.74 GB，`--mmproj`）与 `MiniMax-M3.1-Flash-DSpark-BF16.gguf`（3.93 GB，`--draft-model`）；步骤见[模型卡片](docs/models/minimax-m3_zh-cn.md#生成视觉投影器与-dspark-草稿器)。仅在 `ggml_cuda` 上运行，并且需要显式的 `--layer-split N` 或 `--tp N`（实测配置为八张 46 GB A40） |
| DeepSeek V4.1 | DeepSeek-V4.1-Flash-1214（`deepseek41`，384 个路由专家） | [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-Q2_K_XL)，固定修订 `d84dcdef7b153330554f89c54070152486b12b8f`。七个 `UD-Q2_K_XL` 分片内嵌 Q5_K Engram。[配置](config/deepseek-v4.1-flash.json)会下载全部分片、用于视觉的 `mmproj-BF16.gguf` 和用于推测解码的 Q8_0 DSpark 草稿模型。九个文件共 343.74 GB。[1214 实测](docs/models/deepseek41_zh-cn.md#运行-1214-预设) |
| GLM 5.x | GLM-5.2（744B-A40B MoE，内嵌 NextN MTP） | [unsloth/GLM-5.2-GGUF](https://huggingface.co/unsloth/GLM-5.2-GGUF)；每种量化一个子目录（`UD-Q4_K_XL/`、`UD-IQ2_XXS/` 等），均为多分片，`--model` 指向 `-00001-of-` 分片。**仅文本**——再往下两行的 GLM-5.3-Flash 才是支持图像的那个；中间那行的 GLM-5.3 同样仅文本。这些 GGUF 已带有 `--spec` 所需的 NextN 块——与 Qwen 3.6 不同，不存在需要挑选的独立 MTP 仓库 |
| GLM 5.x | GLM-5.3（`glm-dsa`，256 个路由专家，仅文本） | [unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF)；每种量化一个子目录（`UD-Q2_K_XL/` 等），均为多分片，`--model` 指向 `-00001-of-` 分片。`general.architecture` 为 `glm-dsa`，层结构与 GLM-5.2 一致（79 个 block —— 78 层主干加 1 个 NextN ——256 个路由专家 top-8、带 lightning indexer 的 MLA、rope base 8e6），因此直接走现有的 GLM-5.2 路径，无需额外开关。**仅文本**——与下面的 Flash 仓库不同，这个仓库完全没有发布 mmproj。它确实带着供 `--spec` 使用的 NextN 块，但 `blk.78` 没有自己的 `nextn.shared_head_head.weight`，draft 块只能借用主干的 LM head——而在 `--tp N` 下该 head 是按列切分的。加载器拒绝用某个 rank 上的词表切片来 draft，并在 stderr 上明说，所以 `--spec` 在**单设备或按层切分模式**下生效；用 `--layer-split N` 指定 N 张本地 GPU，不启用张量并行 |
| GLM 5.x | GLM-5.3-Flash（320B，288 个路由专家，文本 + 图像） | [unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF)；每种量化一个子目录（`UD-Q2_K_XL/` 等），均为多分片，`--model` 指向 `-00001-of-` 分片。`general.architecture` 为 `glm5next`；只运行于共享解码运行时，覆盖每个后端与放置方式，包括多节点 `ggml_cuda`（其旧引擎已在 S11 阶段删除，2026-12-17）。与 5.2 不同，它**支持图像**：同仓库的 `mmproj-BF16.gguf`（GLM-OCR ViT）启用 `--image`、多图提示与多轮图像会话。`--spec` 用它的 NextN/MTP 块起草，该块只在运行用它起草时加载；`--spec --spec-type ngram` 使用无需训练权重的 n-gram 草稿器。用 `--layer-split N` 将整层放到 N 张本地 GPU，用 `--tp N` 做张量并行，或两者同用。未配置两种模式时默认单设备 |
| DiffusionGemma | diffusiongemma-26B-A4B-it | [unsloth/diffusiongemma-26B-A4B-it-GGUF](https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF)，如 `diffusiongemma-26B-A4B-it-Q4_K_M.gguf`；unsloth 没有发布的更小 Q3_K_M 在 [DevQuasar/google.diffusiongemma-26B-A4B-it-GGUF](https://huggingface.co/DevQuasar/google.diffusiongemma-26B-A4B-it-GGUF)。所有已发布的 GGUF 都只含文本部分。图像输入还需下载 Gemma-4 视觉塔：TensorSharp 直接读取 [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it) 中的上游分片 `model-00011-of-00011.safetensors`（2.84 GB），用 `--mmproj` 指定（这个系列没有投影器自动探测）。音频会被拒绝；没有视频路径：OpenAI 的 `video_url` 会被拒绝，Web UI 上传的视频只以抽出的帧（当作普通图像）送入模型。`config/diffusiongemma-26b-a4b-*.json` 会把两者都下载好；见 [diffusiongemma_zh-cn.md](docs/models/diffusiongemma_zh-cn.md) |
| Qwen-Image-2.1 | 扩散 Transformer（即 `--model` GGUF） | [Abiray/Qwen-Image-2.1-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-GGUF)，文件 `qwen_image_2.1_Q4_K_M.gguf`。[`config/qwen-image-2.1.json`](config/qwen-image-2.1.json) 会以固定修订版本和 SHA-256 校验下载它以及下面三个伴随文件（共四个文件，约 10.29 GiB）。Unsloth 不含元数据的 `qwen-image-2.1-Q8_0.gguf`（GGUF 元数据为零，张量混合 BF16/F32/Q8_0）同样可以加载：架构由张量布局识别，包括 `model.diffusion_model.` 前缀；它的 `mmproj-BF16.gguf` 匹配不上伴随文件扫描，需用 `--qwen-image-mmproj` 指定。更早的 Qwen-Image / Qwen-Image-Edit checkpoint 会被拒绝。详见 [qwenimage21_zh-cn.md](docs/models/qwenimage21_zh-cn.md) |
| Qwen-Image-2.1 | 专用 2.1 VAE（必需） | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/main/vae) 中的 `vae/qwen_image_2.1_vae_bf16.safetensors`——放在 DiT 旁，或用 `--qwen-image-vae` / `TS_QWEN_IMAGE_VAE` 指定 |
| Qwen-Image-2.1 | Qwen3-VL-8B 文本编码器（必需） | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) 中的 `Qwen3VL-8B-Instruct-Q4_K_M.gguf`——放在 DiT 旁，或用 `--qwen-image-vl` / `TS_QWEN_IMAGE_TE` 指定 |
| Qwen-Image-2.1 | 编辑用视觉编码器 | 同一 Qwen3-VL 仓库中的 `mmproj-Qwen3VL-8B-Instruct-F16.gguf`——放在 DiT 旁，或用 `--qwen-image-mmproj` / `TS_QWEN_IMAGE_MMPROJ` 指定 |
| Qwen-Image-2.1-Turbo | 扩散 Transformer，8 步蒸馏版（即 `--model` GGUF） | [unsloth/Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF)，文件 `qwen-image-2.1-turbo-Q5_K_S.gguf`（4.50 GB）；`qwen-image-2.1-turbo-Q8_0.gguf`（7.64 GB）是最接近全精度的 Transformer（文本编码器仍是同一个 Q4_K_M）。[`config/qwen-image-2.1-turbo.json`](config/qwen-image-2.1-turbo.json) 以固定修订版本与 SHA-256 把 Q5_K_S 下载到模型根目录下的 `qwen-image-2.1/`，VAE、文本编码器与 mmproj 使用上面列出的发布文件名，因此已存有这些文件的目录只需下载 Transformer。GGUF 仅标注架构，因此配置文件声明了检查点（`--qwen-image-variant turbo`）。详见 [qwenimage21_zh-cn.md](docs/models/qwenimage21_zh-cn.md#qwen-image-21-turbo) |
| Qwen-Image-2.1 | LoRA 插件（可选） | [`config/lora/`](config/lora/) 中的十六个 Qwen-Image-2.1 插件，用 `--lora` 加载；每个插件在首次使用时以固定修订版本与 SHA-256 从 Hugging Face 下载其 `.safetensors`，保存到模型根目录下的 `qwen-image-2.1/loras/`（Fun-Acc 还会下载它转交的 `pdd_config.json`）。包括步数蒸馏适配器（Viggle Turbo、Pruna 6/8/5 步、阿里巴巴 PAI Fun-Acc 4 步）以及风格 / 编辑 LoRA；其中数个仅限非商业用途。见 [USAGE_zh-cn.md](USAGE_zh-cn.md#qwen-image-21-lora-插件) |
| MiniMax-H3-Image | 文生图与编辑 | 使用前请阅读[模型卡片与许可](docs/models/minimax-h3-image_zh-cn.md)。[Q4_K_M 预设](config/minimax-h3-image-q4km.json)下载去噪器、Qwen3-VL-32B 编码器、分词器和图像 VAE。[Q5_K_M](config/minimax-h3-image-q5km.json)、[Q8_0](config/minimax-h3-image-q8.json) 与 [BF16](config/minimax-h3-image.json) 预设共用配套文件。 |
| LTX 2.5 Distilled | 视频 + 48 kHz 立体声音频 | [`config/ltx-2.5-distilled.json`](config/ltx-2.5-distilled.json) 从无访问限制的 [unsloth/LTX-2.5-GGUF](https://huggingface.co/unsloth/LTX-2.5-GGUF) 固定五个文件（43.08 GB）：`distilled/` 下的 UD-Q4_K_XL 去噪器、专用 Gemma 4 BF16 编码器 / 投影、卷积视频 VAE、2 倍潜变量放大器与音频 VAE。无需账号或 token。TensorAgent 的实验性档位为 48 GB；默认预览为 1024×1024×17、24 fps，使用 8+3 步两阶段 ancestral Euler。可选 Ingredients IC-LoRA 与扩散视频解码器仍需官方访问权限。见 [LTX 2.5](docs/models/ltx-2.5_zh-cn.md)。 |
| EmbeddingGemma 2 | 文本 / 代码及可选媒体嵌入 | [`config/embeddinggemma2.json`](config/embeddinggemma2.json) 将 Q8_0 文本模型固定到 Unsloth 修订 `031f0d4b35536f69ab3509d4893c923264fcf253`；同一版本的可选 `mmproj-Q8_0.gguf` 提供图像 / 音频 / 视频输入。用 `--embeddings` 承载；输出 768 维（MRL：512/256/128），默认输入窗口 8192 token。已实现六个后端，不支持 Vulkan。命令与覆盖范围见[嵌入指南](docs/embeddings_zh-cn.md)。 |
| MiniMax-H3 音视频生成 | 去噪器（`--model` GGUF） | **两个独立的 checkpoint，不是开关**——加载哪一个决定了它接受什么条件输入。[unsloth/MiniMax-H3-GGUF](https://huggingface.co/unsloth/MiniMax-H3-GGUF)：`minimax_h3_fl2va_pruned-Q4_K.gguf`（10.64 GiB）用于文生视频 / 图生视频 / 首尾帧，`minimax_h3_ref2va_pruned-Q4_K.gguf`（10.60 GiB）用于身份与外观参考。另有 Q8_0（19.97 GiB）到 Q2_K（6.26 GiB）。H3 是 CFG 蒸馏模型：**CFG 必须为 1.0**（默认值）；默认 20 步，下面可选的 Turbo 插件把 FL2VA 检查点蒸馏为 8 或 4 步。这些 GGUF **完全没有元数据**，TensorSharp 靠张量表识别它们，并从文件名读出分区——重命名或重新量化时请保留 `fl2va` / `ref2va`。两个 checkpoint 共用下面三个网络，所以事后再加另一个只需下它自己的约 10.6 GiB。TensorAgent 的桌面目录（32 GB 档位）会通过单个 `minimax-h3-fl2va-q4k` 条目下载两种带哈希校验的去噪器及 24.0 GB 共用文件（含分词器）。Video Studio 可在两种条件模式间切换，无需重新加载共用模型。见 [minimax-h3_zh-cn.md](docs/models/minimax-h3_zh-cn.md#在-tensoragent-mac-应用里) |
| MiniMax-H3 音视频生成 | Qwen3-VL-32B 文本编码器（必需） | 同仓库：`qwen3vl_32b_minimax_h3-Q4_K_M.gguf`（16.97 GiB），或 `-Q2_K_M.gguf`（12.20 GiB）以搭配最小的那几个去噪器。截断到 50 层并去掉最后的 norm，去噪开始前即从显存释放。**它不含分词器**——还需要下一行那三个文件 |
| MiniMax-H3 音视频生成 | `vocab.json` + `merges.txt` + `tokenizer_config.json`（必需） | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe/processor) 的 `processor/`（三个合计 4.46 MB）——编码器 GGUF 缺的那对 Qwen2 字节级 BPE 文件，外加 `tokenizer_config.json`：只有它定义了 `<\|vision_start\|>`、`<\|image_pad\|>` 和 `<\|vision_end\|>`。文生视频与参考全是录音的请求不需要它；缺了它，带关键帧、或参考中含照片或视频片段的请求会在视觉塔运行前被拒绝（以前图片会被放到提示词的错误位置上、悄悄被忽略）。随附的 `minimax-h3-fl2va.json` 配置会在首次运行时自动下载这三个文件；手动安装时将它们放在编码器旁边，或用 `TS_VIDEO_TOKENIZER` 指向存放它们的目录 |
| MiniMax-H3 音视频生成 | 视频 VAE（必需） | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) 里的 `minimax_h3_video_vae_fp16.safetensors`（5.21 GB）。空间 16 倍 / 时间 4 倍，解码器是纯 Transformer。放在去噪器旁或用 `--video-vae` 指定 |
| MiniMax-H3 音视频生成 | 音频 VAE（可选） | 同一目录下的 `minimax_h3_audio_vae_fp32.safetensors`（0.61 GB）。把联合生成的音频 latent 解码成 32 kHz 立体声，作为旁挂 `.wav` 写在视频边上。**不下载也照样出视频**，只是没有声音。用 `--audio-vae` 指定 |
| MiniMax-H3 音视频生成 | Turbo LoRA 插件（可选，仅 FL2VA） | [`config/lora/`](config/lora/) 中的两个步数蒸馏插件，用 `--lora` 加载，来自 [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/a29e57d195f80ead07c89f89e55ecf2911e893c5)，固定修订版本 `a29e57d195f80ead07c89f89e55ecf2911e893c5`（Apache-2.0），各 1,383,677,808 字节（1.38 GB），首次使用时下载到模型根目录下的 `minimax-h3/loras/`。`minimax-h3-fl2v-turbo-8step.json`：`minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors`，SHA-256 `9b0efe3613b43a84e30febaa43af27432ea9d0711eac7bba904b2556b175f6d4`，8 步。`minimax-h3-fl2v-turbo-4step.json`：`minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors`，SHA-256 `c3d4a2cf618efea71b9e21a4baaa12d412f1eb6c2b6f86efacaf0ebb6814b689`，4 步，配方为推断所得。各自把步数、flow shift、采样器与 CFG 锁定为其配方；Ref2VA 两个都拒绝。见 [minimax-h3_zh-cn.md](docs/models/minimax-h3_zh-cn.md#turbo-插件) |
| Wan 视频生成 | **步数蒸馏 DiT（首选）** | **这是最大的提速手段——除非要复现参考样例，都应该用它。**蒸馏 checkpoint 生成同一段视频只跑 4 次去噪，而官方配方要跑 100 次：在 M5 Pro / `ggml_metal` 上以 1088×832×121 帧实测，端到端 **17 分 30 秒**，而基础 checkpoint 是 **3 小时 30 分**——同一个请求，其他参数一律不变。TI2V-5B：[hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF)，文件 `Wan2_2-TI2V-5B-Turbo-Q8_0.gguf`（5.40 GB），另有 Q6_K（4.22 GB）、Q5_K_M（3.82 GB）、Q4_K_M（3.44 GB），最小到 Q2_K（1.86 GB）。**注意文件名里是 `Wan2_2` 下划线**，照抄基础仓库的 `Wan2.2` 写法会 404。I2V-A14B：[jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF](https://huggingface.co/jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF)，Lightning 已合并进两个专家；需同时下载 `high_noise/wan2.2_i2v_A14b_high_noise_lightx2v_4step-Q4_K_M.gguf` **和** `low_noise/wan2.2_i2v_A14b_low_noise_lightx2v_4step-Q4_K_M.gguf`（各 9.66 GB；Q8_0 15.42 GB，Q2_K 5.31 GB），放在同一个 `--local-dir` 下，`--model` 指向任意一个即可，另一个专家会自动找到。备选：[Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF](https://huggingface.co/Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF)（`FastWan2.2-TI2V-5B-q8_0.gguf`，5.41 GB）。**无需任何参数**：TensorSharp 读取 DiT 文件名，命中 `turbo` / `distill` / `lightning` / `lightx2v` / `fastwan` / `-dmd` 或显式的 `<N>steps`（1-16）即切换到该步数并关闭 guidance，加载时打印 `step-distilled checkpoint detected -> N steps, guidance off`；`--diffusion-steps` / `--cfg` 可覆盖。Turbo 与 A14B 蒸馏仓库都不含 VAE 和文本编码器，请从下面两行获取 |
| Wan 视频生成 | 基础 DiT（`--model` GGUF） | 完整官方配方（50 步 × 2 次 CFG = 100 次 DiT 前向）——需要对齐参考样例时才用，否则优先用上一行的蒸馏版本。Wan 2.2 文/图生视频：[QuantStack/Wan2.2-TI2V-5B-GGUF](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF)（`Wan2.2-TI2V-5B-Q8_0.gguf` 5.40 GB 或 `Wan2.2-TI2V-5B-Q4_K_M.gguf` 3.43 GB，仓库自带 `VAE/Wan2.2_VAE.safetensors`）、[QuantStack/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF) 或 [QuantStack/Wan2.2-T2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-T2V-A14B-GGUF)（`HighNoise/` 与 `LowNoise/` 两个专家缺一不可，两个仓库都自带 `VAE/Wan2.1_VAE.safetensors`）；Wan 2.1 文生视频：[samuelchristlie/Wan2.1-T2V-1.3B-GGUF](https://huggingface.co/samuelchristlie/Wan2.1-T2V-1.3B-GGUF)（`Wan2.1-T2V-1.3B-Q8_0.gguf` / `-F16.gguf`）或 [city96/Wan2.1-T2V-14B-gguf](https://huggingface.co/city96/Wan2.1-T2V-14B-gguf)（文件名为小写，如 `wan2.1-t2v-14b-Q8_0.gguf`）——这两个 2.1 仓库都不含 VAE 和编码器。`general.architecture` 为 `wan` / `wan2.1` / `wan2.2`。参见 [docs/models/wan.md](docs/models/wan.md) |
| Wan 视频生成 | UMT5-XXL 文本编码器（必需，所有 Wan checkpoint 都要） | [city96/umt5-xxl-encoder-gguf](https://huggingface.co/city96/umt5-xxl-encoder-gguf)：`umt5-xxl-encoder-Q8_0.gguf`（6.04 GB），内存紧张可用 `umt5-xxl-encoder-Q5_K_M.gguf`（4.15 GB）/ `umt5-xxl-encoder-Q4_K_M.gguf`（3.66 GB）。负责把提示词编码成条件向量，去噪开始前即从显存释放。放在 DiT 旁或用 `--video-text-encoder` / `TS_VIDEO_TEXT_ENCODER` 指定 |
| Wan 视频生成 | 视频 VAE（必需） | 把 latent 解码成画面——**用哪个由 DiT 自己决定**，不是由你选：TI2V-5B 需要 [`Wan2.2_VAE.safetensors`](https://huggingface.co/QuantStack/Wan2.2-TI2V-5B-GGUF/tree/main/VAE)（TI2V-5B 仓库自带），Wan 2.1 与 A14B 需要 `Wan2.1_VAE.safetensors`——两个 QuantStack A14B 仓库里就有 `VAE/Wan2.1_VAE.safetensors`，也可单独下载 [`wan_2.1_vae.safetensors`](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/vae/wan_2.1_vae.safetensors)。上面的蒸馏仓库都不含 VAE，请从这里配一个对应的。放在 DiT 旁（`VAE/` 子目录亦可）或用 `--video-vae` / `TS_VIDEO_VAE` 指定 |

### DSpark draft 模型

[DeepSeek V4.1 Flash 1214 配置](config/deepseek-v4.1-flash.json)已包含配套的 Q8_0 DSpark 草稿模型。
手动运行时用 `--draft-model` 指定独立 GGUF，主干逐块验证。浮点舍入可能改变接近平局时的贪心选择。

Gemma 4 的推荐配置使用独立的 [`gemma4-assistant` 草稿头](docs/models/gemma4_zh-cn.md)。
下表列出上游的 DSpark 文件，它们与该配置不同，尚无对应的 TensorSharp 验证记录。

| 主干 | 官方 checkpoint（safetensors） | 社区 GGUF |
|---|---|---|
| Gemma-4-12B | [deepseek-ai/dspark_gemma4_12b_block7](https://huggingface.co/deepseek-ai/dspark_gemma4_12b_block7) | [ankk98/dspark-gemma4-12b-block7-Q4_0-GGUF](https://huggingface.co/ankk98/dspark-gemma4-12b-block7-Q4_0-GGUF)（1.9 GB）、[williamliao/dspark_gemma4_12b-GGUF](https://huggingface.co/williamliao/dspark_gemma4_12b-GGUF) |
| Gemma-4-26B-A4B | — | [williamliao/dspark_gemma4_26b-a4b-it-GGUF](https://huggingface.co/williamliao/dspark_gemma4_26b-a4b-it-GGUF) |
| Gemma-4-31B | — | [williamliao/dspark_gemma4_31b-it-GGUF](https://huggingface.co/williamliao/dspark_gemma4_31b-it-GGUF) |

### 按模型下载并运行

请安装 [.NET 11 SDK](DEVELOPMENT_zh-cn.md#安装-net-11-sdk)，在仓库根目录运行
`dotnet build TensorSharp.slnx -c Release`。示例使用 Hugging Face CLI（`pip install -U huggingface_hub`）
提供的 `hf download`，把文件保存到 `./models`。

`--input` 接受单次文本提示的文件路径。首次测试可加 `--max-tokens 256` 限制输出。
命令与预设均未指定上限时，普通文本生成会持续到模型停止或上下文用尽。
采样参数、后端选择和服务地址见[使用指南](USAGE_zh-cn.md)。先创建提示文件。

```bash
echo "列出三条关于月球的事实。" > prompt.txt
```

**DeepSeek V4.1 Flash 1214**（`UD-Q2_K_XL`）

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/deepseek-v4.1-flash.json
```

配置会下载七个模型分片、BF16 视觉投影器和 Q8_0 DSpark 草稿模型，并按固定的 SHA-256 校验新下载的文件。完整下载为 343.74 GB。默认后端是 `ggml_cuda`，可根据 GPU 配置选择 `--layer-split N` 或 `--tp N`。[1214 的 A40 实测](docs/models/deepseek41_zh-cn.md#运行-1214-预设)覆盖 `ggml_cuda` 上的四卡放置和 `ggml_vulkan` 上的单卡专家分层。

**GLM 5.x**（GLM-5.3，`glm-dsa`，256 个路由专家，仅文本，内嵌 NextN 块）：

```bash
# UD-Q2_K_XL 是七个分片、236.4 GiB——需要一台*合计*显存能装下它再加 KV cache 的机器；
# 实测配置为八张 46 GB A40，按层切分
hf download unsloth/GLM-5.3-GGUF --include "UD-Q2_K_XL/*" --local-dir models

dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/UD-Q2_K_XL/GLM-5.3-UD-Q2_K_XL-00001-of-00007.gguf \
    --backend ggml_cuda --layer-split 8 --spec --port 5000
```

这里没有 `--mmproj`：该仓库在任何量化下都没有发布 mmproj，而给 `glm-dsa` 模型传 `--mmproj`
会被忽略（它没有可加载的视觉塔），不会报错退出，所以无论如何都是仅文本的运行。`--spec` 必须在加载之前就写在
命令行上，并且在**单设备或按层切分模式**下生效——用 `--layer-split N` 选择 N 张本地 GPU。
`--tp N` 在 GGML GPU 后端上可以接受，但仅限本地单进程（`--tp-node-id` / `--tp-peers` 对
`glm-dsa` 会在构建模型之前被拒绝；只有 GLM-5.3-Flash 可以跨节点运行），而且会在每个 rank 上复制一份 KV cache；它对 GLM-5.3 并不是
已验证的配置，并且在它之下加载器会放弃 draft——`blk.78` 借用的主干 LM head 是按列切分的——
转为普通解码。GLM-5.2 与 GLM-5.3-Flash 的下载方式相同，仓库见上表。详见
[glm](docs/models/glm_zh-cn.md#glm-53glm-dsa)。

**Muse Spark**（816B-A42B MoE，文本 + 图像、思维链、ATEM 工具；`ggml_cuda` / `ggml_vulkan` 上使用原生整模型执行器）：

```bash
# UD-IQ3_XXS 是 8 个分片、317 GiB。实测机器有十张 46 GB A40，全部专家都放在显存中，
# 每张 GPU 约 36 GiB。
hf download unsloth/Muse-Spark-Open-816B-A42B-GGUF --include "UD-IQ3_XXS/*" --local-dir models/muse-spark
hf download unsloth/Muse-Spark-Open-816B-A42B-GGUF mmproj-Q8_0.gguf --local-dir models/muse-spark

# 按层切分，长提示更快。生成更快的张量并行模式：把 --layer-split 10 换成 --tp 10（仅 ggml_cuda）。
MAX_CONTEXT=32768 TS_MUSE_SPARK_PLAN_SLOTS=5 \
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/muse-spark/UD-IQ3_XXS/Muse-Spark-Open-816B-A42B-UD-IQ3_XXS-00001-of-00008.gguf \
    --backend ggml_cuda --layer-split 10 --port 5000
```

`--layer-split N` 或 `--tp N` 按你的 GPU 数设置（最多 16 张；`--tp` 还要求所有 GPU 型号相同）。
`TS_MUSE_SPARK_PLAN_SLOTS=5` 为四个并发请求加共享前缀检查点预留空间。实测运行还设置了
`TS_CODE_EXEC=0`，传了 `--no-webui --no-skills --no-multi-agent`，且没有加载投影器；需要图像
输入时，加上 `--mmproj models/muse-spark/mmproj-Q8_0.gguf` 与
`TS_MUSE_SPARK_DEV0_RESERVE_MB=3072`，后者在 GPU 0 上为图像编码器留出余量。GPU 较少时，按层
切分配合 `TS_MUSE_SPARK_CPU_MOE=auto` 让尽可能多的专家栈留在 GPU 上，其余放到主机内存；如果
既没有它，也没有 `--n-cpu-moe N`，放不下的 checkpoint 会被拒绝加载，错误信息会指明该选项。
[当前对比](docs/perf/muse-spark-vs-llama-cpp.md)没有测量 CPU 卸载。
`--tp N` 让全部专家留在 GPU 上。`TS_MUSE_SPARK_NATIVE=0` 会选回较早的逐算子路径，
`ggml_vulkan` 上的 `--tp N` 也走这条路径。无权重投机解码用 `--spec --spec-type ngram`；原生
`--tp` 路径不使用投机解码。该配置下与 llama.cpp 的对比见
[性能数据](docs/benchmarks_zh-cn.md#十块-a40-上的-muse-spark-816b)；全部选项见
[模型卡片](docs/models/muse-spark_zh-cn.md#选项)。

**MiniMax-M3.1-Flash**（428B-A23B MoE，文本 + 图像、自适应思维链、XML 工具、DSpark；`ggml_cuda` 上使用原生整模型执行器）：

```bash
# UD-Q4_K_XL 是 7 个分片、232.3 GiB。实测机器有八张 46 GB A40。
hf download unsloth/MiniMax-M3.1-Flash-GGUF --include "UD-Q4_K_XL/*" --local-dir models/minimax-m3

# 按层切分，长提示更快；--tp 8 的 decode 更快，浅深度时尤其明显。
# 除非用 --layer-split N 或 --tp N 指定，TensorSharp 只使用一张 GPU。
MAX_CONTEXT=73728 TS_MINIMAX_M3_PLAN_CTX_TOKENS=147456 \
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/minimax-m3/UD-Q4_K_XL/MiniMax-M3.1-Flash-UD-Q4_K_XL-00001-of-00007.gguf \
    --backend ggml_cuda --layer-split 8 --port 5000
```

Unsloth 仓库目前没有 `mmproj` 与 DSpark 草稿器；[模型卡片](docs/models/minimax-m3_zh-cn.md#生成视觉投影器与-dspark-草稿器)
介绍了如何用 llama.cpp PR #320 的转换器从 Hugging Face 发布版转换两者。图像输入加
`--mmproj models/minimax-m3/mmproj-MiniMax-M3.1-Flash-BF16.gguf`，DSpark 投机解码加
`--draft-model models/minimax-m3/MiniMax-M3.1-Flash-DSpark-BF16.gguf`（仅按层切分；`--tp` 会拒绝草稿器）。
`TS_MINIMAX_M3_PLAN_CTX_TOKENS` 按上下文乘以（并发请求数加一个共享前缀检查点）预留 K/V。GPU 较少时，
`--n-cpu-moe N` 把第 0..N-1 层的路由专家（每个 MoE 层约 3.8 GiB；第 0-2 层为稠密层）留在系统内存，
或用 `TS_MINIMAX_M3_CPU_MOE=auto` 只放置放不下的部分（同时请设置 `MAX_CONTEXT`；卸载未在完整检查点上测量）；`--tp` 让全部专家留在 GPU 上。`--backend` 必须是
`ggml_cuda`（`ggml_cpu` 为正确性路径；MLX、Metal、Vulkan、直连 CUDA 与纯 C# 后端都会被拒绝）。与 llama.cpp 的对比见
[性能数据](docs/benchmarks_zh-cn.md#八张-a40-上的-minimax-m31-flash)；全部选项见
[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md#矩阵外的-minimax-m31-开关)。

**Gemma 4**（文本 + 图像/视频/音频、思维链、工具、可选 MTP）：

```bash
hf download ggml-org/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q8_0.gguf --local-dir models
hf download ggml-org/gemma-4-E4B-it-GGUF mmproj-gemma-4-E4B-it-Q8_0.gguf --local-dir models
hf download AtomicChat/gemma-4-E4B-it-assistant-GGUF gemma-4-E4B-it-assistant.Q8_0.gguf --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/gemma-4-E4B-it-Q8_0.gguf --mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf --input prompt.txt --max-tokens 300 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/gemma-4-E4B-it-Q8_0.gguf --mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda --draft-model models/gemma-4-E4B-it-assistant.Q8_0.gguf
```

第三个下载与 `--draft-model` 参数可省略——它们启用 MTP 推测解码，两个宿主都支持；想在 CLI 上使用，给 CLI 那一行加上同一参数即可。

**Qwen 3.5 / 3.6**（图像、思维链、工具；3.6 可用 NextN）：

```bash
hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-UD-Q4_K_XL.gguf --local-dir models
hf download unsloth/Qwen3.5-9B-GGUF mmproj-F16.gguf --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/Qwen3.5-9B-UD-Q4_K_XL.gguf --mmproj models/mmproj-F16.gguf --input prompt.txt --max-tokens 300 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/Qwen3.5-9B-UD-Q4_K_XL.gguf --mmproj models/mmproj-F16.gguf --backend ggml_cuda

# 3.6 必须从保留 NextN 块的 -MTP- 仓库下载；--spec 在 CLI 与服务端上都可用
hf download unsloth/Qwen3.6-35B-A3B-MTP-GGUF Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --local-dir models
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --backend ggml_cuda --spec
```

**GPT OSS**（文本、始终思考、工具）：

```bash
hf download ggml-org/gpt-oss-20b-GGUF gpt-oss-20b-MXFP4.gguf --local-dir models
hf download EntityDeletr/gpt-oss-20b-DFlash-GGUF gpt-oss-20b-DFlash.gguf --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/gpt-oss-20b-MXFP4.gguf --input prompt.txt --max-tokens 300 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/gpt-oss-20b-MXFP4.gguf --backend ggml_cuda --draft-model models/gpt-oss-20b-DFlash.gguf
```

第二个下载与 `--draft-model` 参数可省略——它们启用 DFlash 推测解码，两个宿主都支持；想在 CLI 上使用，给 CLI 那一行加上同一参数即可。

**Nemotron-H**（文本、思维链、工具）：

```bash
hf download bartowski/nvidia_Nemotron-H-8B-Reasoning-128K-GGUF nvidia_Nemotron-H-8B-Reasoning-128K-Q4_K_M.gguf --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/nvidia_Nemotron-H-8B-Reasoning-128K-Q4_K_M.gguf --input prompt.txt --max-tokens 300 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/nvidia_Nemotron-H-8B-Reasoning-128K-Q4_K_M.gguf --backend ggml_cuda
```

图像输入请改用 Omni 发行版：从 [unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF) 下载 `NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-UD-Q4_K_XL.gguf` 与 `mmproj-BF16.gguf`；除非加载了由 NVIDIA 检查点转换得到的音频配套 GGUF，音频输入会被拒绝：这些 GGUF 不带 Parakeet/FastConformer 音频塔（见 [nemotron_zh-cn.md §4.6-4.7](docs/models/nemotron_zh-cn.md)）。

**Hunyuan Dense**（腾讯稠密 Hunyuan / Hy-MT2，仅文本；多 GPU 由共享解码运行时提供）：

这里不固定任何仓库：只要 GGUF 的 `general.architecture` 是 `hunyuan-dense` 就能加载，
架构由该键决定，与文件名无关。

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model models/<your-hunyuan-dense>.gguf \
    --backend ggml_cuda --input prompt.txt --max-tokens 200
```

没有投影器，没有草稿模型；多余的 GPU 会闲置，启动时会明确提示而不是悄悄占用。

**LFM3 / LFM3-Omni**（Liquid 的短卷积 + 注意力混合模型；[LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)、[LiquidAI/LFM3-Omni-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF)）：

```bash
hf download LiquidAI/LFM3-1.7B-GGUF LFM3-1.7B-Q4_K_M.gguf --revision cd0c74c575b5c416f3011b5b4c298077f26ca8c2 --local-dir models/lfm3
hf download LiquidAI/LFM3-Omni-2B-GGUF LFM3-Omni-2B-Q4_K_M.gguf mmproj-LFM3-Omni-2B-Q8_0.gguf --revision d508b88f08a5b4286f2d2805a6a8d69a0ff44c72 --local-dir models/lfm3

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/lfm3/LFM3-1.7B-Q4_K_M.gguf --think --input prompt.txt --backend ggml_metal
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/lfm3-omni-2b.json
```

配置文件会自行下载同样固定版本的文件。1.7B 需要请求才会推理（`--think`、`"think": true`）；TensorSharp 的请求默认关闭思考。哪些部分已验证见 [lfm3](docs/models/lfm3_zh-cn.md)。

**Sophon-Realtime-4B-Flash**（中文与英文语音对话；[Xylolabs/Sophon-Realtime-4B-Flash-GGUF](https://huggingface.co/Xylolabs/Sophon-Realtime-4B-Flash-GGUF)、[adventists-ai/Sophon-Realtime-4B-Flash](https://huggingface.co/adventists-ai/Sophon-Realtime-4B-Flash)）：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-4b-flash.json
```

文件来自三个仓库，建议交给配置下载。手动下载时，请保留发布时的文件夹：

```bash
hf download Xylolabs/Sophon-Realtime-4B-Flash-GGUF Sophon-Realtime-4B-Flash-Q8_0.gguf --revision baf989385031c4fb4d0d7abb0a74465447cd56d7 --local-dir models/sophon
hf download adventists-ai/Sophon-Realtime-4B-Flash-MLX ear/ear.safetensors voices/chelsie_zh.npy voices/chelsie_en.npy voices/brand_zh.npy voices/brand_en.npy --revision 42cf281bbb5f5a0869912d64a19771a0e5278394 --local-dir models/sophon
hf download adventists-ai/Sophon-Realtime-4B-Flash talker/model.safetensors talker/speech_tokenizer/model.safetensors --revision 052cb79374c1e91450a223f43f33da030a06f9e4 --local-dir models/sophon

dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/sophon/Sophon-Realtime-4B-Flash-Q8_0.gguf --mmproj models/sophon/ear/ear.safetensors --backend ggml_cuda
```

然后即可在 `ws://localhost:5000/v1/realtime` 上开始实时对话：[C# 与 Python 示例](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)。

**Sophon-Realtime v2 29B**（同样是语音对话，由 27B 的 thinker 边想边说，还能看图片；[adventists-ai/Sophon-Realtime-v2-29B-GGUF](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B-GGUF)、[adventists-ai/Sophon-Realtime-v2-29B](https://huggingface.co/adventists-ai/Sophon-Realtime-v2-29B)）：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-v2-29b-q4.json
```

手动下载：

```bash
hf download adventists-ai/Sophon-Realtime-v2-29B-GGUF DuplexJev-27B-Q4_K_M.gguf --revision 50c2990c9c7342ebeff340d50aa7dc8647f5d6f2 --local-dir models/sophon2
hf download adventists-ai/Sophon-Realtime-v2-29B-MLX ear/ear.safetensors --revision 95dd319b7e2b77eb73decc7ffb736babdf5fdbe0 --local-dir models/sophon2
hf download adventists-ai/Sophon-Realtime-v2-29B vision/visual.safetensors talker/model.safetensors talker/vocab.json talker/merges.txt talker/speech_tokenizer/model.safetensors --revision 15ec51a36e4dc9292c9c81df40198e2ed92f8e7c --local-dir models/sophon2

dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/sophon2/DuplexJev-27B-Q4_K_M.gguf --mmproj models/sophon2/ear/ear.safetensors --backend ggml_cuda
```

**Mistral 3**（文本 + 图像）：

```bash
hf download bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf --local-dir models
hf download bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf --mmproj models/mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf --input prompt.txt --max-tokens 300 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf --mmproj models/mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf --backend ggml_cuda
```

**Mistral 5**（混合 MoE，文本 + 图像）：

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf mmproj-BF16.gguf --revision 230bd63684ec5070de38c6feecec8ce2767de429 --local-dir models/nemochonk-nano-95b-a7b
hf download tlwu/NemoChonk-Nano-95B-A7B-DFlash2 model.safetensors config.json --revision 9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6 --local-dir models/nemochonk-dflash2-tlwu

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/mistral-5-nano.json --image photo.png --input prompt.txt
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/mistral-5-nano.json
```

配置文件会自行下载同样固定版本的文件：`mistral-5-nano.json` 面向 48 GB 内存的 Mac，使用 DFlash2 草稿器；`mistral-5-nano-cuda.json` 面向单张 48 GB NVIDIA GPU，使用模型自己的 MTP 头。该模型总是先推理再回答。更大的文件、多 GPU、速度与许可证见 [mistral5](docs/models/mistral5_zh-cn.md)。

**DiffusionGemma**（块文本扩散，文本 + 图像输入）：

```bash
hf download unsloth/diffusiongemma-26B-A4B-it-GGUF diffusiongemma-26B-A4B-it-Q4_K_M.gguf --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf --input prompt.txt --max-tokens 256 --diffusion-steps 48 --backend ggml_cuda
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf --backend ggml_cuda
```

（Web UI 会实时流式展示 DiffusionGemma 的去噪过程；兼容 API 只返回最终文本。）

需要图像输入时再加上视觉塔：所有已发布的 GGUF 都只含文本部分，因此 TensorSharp 直接从上游 Hugging Face 分片读取 Gemma-4 视觉塔。两个宿主上都用 `--mmproj` 指定（这个系列没有投影器自动探测）。音频会被拒绝；没有视频路径：OpenAI 的 `video_url` 会被拒绝，Web UI 上传的视频只以抽出的帧（当作普通图像）送入模型。

```bash
hf download google/diffusiongemma-26B-A4B-it model-00011-of-00011.safetensors --local-dir models
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/diffusiongemma-26B-A4B-it-Q4_K_M.gguf --mmproj models/model-00011-of-00011.safetensors --image photo.png --input prompt.txt --max-tokens 256 --backend ggml_cuda
```

**Qwen-Image-2.1**（提示词 → 图像，或提示词 + 一张或多张参考图 → 编辑后的图像；需要 DiT、专用 2.1 VAE 与 Qwen3-VL-8B 文本编码器，编辑时还需要它的 mmproj）：

最短路径是现成的配置文件：它固定修订版本与 SHA-256 校验，缺什么下什么（共四个文件，约 10.29 GiB），存放到 `$TENSORSHARP_MODELS/qwen-image-2.1/`；未设置 `TENSORSHARP_MODELS` 时为 `models/qwen-image-2.1/`。配置默认选择 `ggml_metal`；在 NVIDIA 机器上追加 `--backend ggml_cuda`，或用 `--backend cpu` 走纯 C# 路径（不需要 GPU；速度与内存见[模型卡](docs/models/qwenimage21_zh-cn.md#纯-c-cpu-后端--backend-cpu)）。

```bash
dotnet run --project TensorSharp.Cli -c Release --no-build -- \
  --config config/qwen-image-2.1.json \
  --prompt 'A small orange cat beside a blue ceramic vase, soft daylight, detailed photograph' \
  --width 2048 --height 2048 --diffusion-steps 40 --cfg 1 \
  --diffusion-seed 42 --output generated.png
dotnet run --project TensorSharp.Cli -c Release --no-build -- \
  --config config/qwen-image-2.1.json \
  --image generated.png \
  --prompt 'Change the blue vase to a red vase. Preserve the cat, lighting and composition.' \
  --width 2048 --height 2048 --diffusion-steps 40 --cfg 1 \
  --diffusion-seed 42 --output edited.png
dotnet run --project TensorSharp.Server.Host -c Release --no-build -- \
  --config config/qwen-image-2.1.json --host 127.0.0.1 --port 5000
```

局部编辑可增加 `--mask selection.png`，掩码尺寸须与第一张输入图一致，可选
`--mask-feather 8 --mask-crop`。Server Chat 与 TensorAgent 可在照片上选择 **Select area**
绘制选区，再对比结果或再次编辑。未选中的像素与源图尺寸保持不变。
见[掩码指南](docs/models/qwenimage21_zh-cn.md#用遮罩精确编辑局部区域)。

如需自己下载文件：

```bash
hf download Abiray/Qwen-Image-2.1-GGUF qwen_image_2.1_Q4_K_M.gguf --local-dir models
hf download Comfy-Org/Qwen-Image-2.1 vae/qwen_image_2.1_vae_bf16.safetensors --local-dir models
hf download Qwen/Qwen3-VL-8B-Instruct-GGUF Qwen3VL-8B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-8B-Instruct-F16.gguf --local-dir models
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/qwen_image_2.1_Q4_K_M.gguf --qwen-image-vae models/vae/qwen_image_2.1_vae_bf16.safetensors --qwen-image-vl models/Qwen3VL-8B-Instruct-Q4_K_M.gguf --qwen-image-mmproj models/mmproj-Qwen3VL-8B-Instruct-F16.gguf --backend ggml_cuda
```

（在 Web UI 里，不带附件的提示词会生成图像；附加一张或多张图像即可编辑。省略设置时为 2048×2048（纯 C# `cpu` 上为 1024×1024）、40 步 Euler、CFG 1；`--width 1024 --height 1024` 是更快的草图尺寸；服务端同时给出 `--width` / `--height` 时会改变这个默认值。详见 [qwenimage21_zh-cn.md](docs/models/qwenimage21_zh-cn.md)。）

步数蒸馏 LoRA 插件（可选）能把 40 步降到 4–8 步。去掉上面 CLI 命令里的 `--diffusion-steps 40 --cfg 1`，再加上 `--lora config/lora/qwen-image-2.1-viggle-turbo.json`（默认 6 步，CFG 1）或 `--lora config/lora/qwen-image-2.1-pruna-6step.json`（6 步）：适配器在首次使用时下载，步数与 CFG 由它的配方提供。显式的 `--diffusion-steps` / `--cfg` 会覆盖配方，配方没有对应调度的步数会被拒绝。服务端在启动时接受同样的 `--lora`。全部十六个 Qwen-Image-2.1 插件见 [config/README.md](config/README.md#qwen-image-21-lora-plug-ins-lora)。

**Qwen-Image-2.1-Turbo**（同一模型蒸馏为 8 步、CFG 1；[unsloth/Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF)）：`qwen-image-2.1/` 中已有 Qwen-Image-2.1 的文件时，它的配置只需下载 4.50 GB 的 Q5_K_S Transformer。配置声明了检查点，因此 Turbo 按公布的 8 步调度采样；其他步数和步数蒸馏 LoRA 插件会被拒绝：

```bash
dotnet run --project TensorSharp.Cli -c Release --no-build -- \
  --config config/qwen-image-2.1-turbo.json \
  --prompt 'a neon sign that reads "OPEN LATE", rainy night' \
  --width 1024 --height 1024 --diffusion-seed 42 --output turbo.png
```

手动下载：`hf download unsloth/Qwen-Image-2.1-Turbo-GGUF qwen-image-2.1-turbo-Q5_K_S.gguf --local-dir models`，然后像上面那样传入伴随文件，并加上 `--qwen-image-variant turbo`。详见 [Turbo 一节](docs/models/qwenimage21_zh-cn.md#qwen-image-21-turbo)。

**LTX 2.5 Distilled** —— 获批发布方访问权限后，配置可下载五个固定资产。NVIDIA 使用 `cuda` 或 `ggml_cuda`；Apple Silicon 使用 `mlx`，启动时设置 `MLX_ENABLE_TF32=0`。

```bash
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/ltx-2.5-distilled.json --backend ggml_cuda \
  --prompt "A red toy car drives slowly along a quiet road." \
  --diffusion-seed 42 --output ltx25.mp4
```

预设包含必需的潜变量放大器与当前两阶段配方。鉴权、图像引导、解码器选项与实测边界见[模型卡片](docs/models/ltx-2.5_zh-cn.md)。

**MiniMax-H3 音视频生成**（提示词 + 可选关键帧或参考 → H.264 MP4，**外加原生 32 kHz 立体声音频，在同一个打包 latent 里一起生成**）：

这里有五个模型文件协同工作，所以最短路径是现成的配置文件——它会下载两个去噪器和三个共享网络（首次运行约 46 GB）：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox.mp4
```

单个配置会同时下载 FL2VA 与 Ref2VA 两个独立的 checkpoint；它们不是一个开关，而是分别服务关键帧与身份参考。
最多九个身份与外观参考——静态图、片段、音轨——用于一个全新的镜头，而不是必须被复现的帧。
向不匹配的分区索要条件输入会直接报错。参见
[config/README.md](config/README.md#video-generation-with-sound-minimax-h3)。文件会落到
`TENSORSHARP_MODELS` 指向的位置，或仓库根目录下的 `models/`（已被 Git 忽略）。

配置会自动下载分词器：文本编码器的 GGUF 不含分词器，但配置将三个文件作为伴随下载放在编码器旁边。
`tokenizer_config.json` 是唯一定义视觉标记的那个，缺了它文生视频照样能跑，
但带关键帧、或参考中含照片或视频片段的请求会被拒绝：

```bash
curl -L -o models/vocab.json https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/42ed227ee7df40d41602854ae760620d6eb651fe/processor/vocab.json
curl -L -o models/merges.txt https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/42ed227ee7df40d41602854ae760620d6eb651fe/processor/merges.txt
curl -L -o models/tokenizer_config.json https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/42ed227ee7df40d41602854ae760620d6eb651fe/processor/tokenizer_config.json
```

手动路线如下。

```bash
# FL2VA 是文生视频 / 图生视频 / 首尾帧的 checkpoint；需要参考条件时换成
# minimax_h3_ref2va_pruned-Q4_K.gguf。两个 VAE 在 unsloth/MiniMax-H3-GGUF 自己的
# vae/ 目录下也有镜像，Comfy-Org 慢的时候可以换过去。
hf download unsloth/MiniMax-H3-GGUF minimax_h3_fl2va_pruned-Q4_K.gguf --local-dir models
hf download unsloth/MiniMax-H3-GGUF qwen3vl_32b_minimax_h3-Q4_K_M.gguf --local-dir models
hf download Comfy-Org/MiniMax-H3 vae/minimax_h3_video_vae_fp16.safetensors --local-dir models
hf download Comfy-Org/MiniMax-H3 vae/minimax_h3_audio_vae_fp32.safetensors --local-dir models

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model models/minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_cuda \
    --video-text-encoder models/qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
    --video-vae models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --prompt "a red fox trotting through falling snow, cinematic" \
    --output fox.mp4 --width 640 --height 384 --video-frames 22 --diffusion-steps 8 --cfg 1.0
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_cuda \
    --video-text-encoder models/qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
    --video-vae models/vae/minimax_h3_video_vae_fp16.safetensors \
    --audio-vae models/vae/minimax_h3_audio_vae_fp32.safetensors \
    --video-steps 20 --video-frames 22
```

上面这条 CLI 命令会写出 `fox.mp4` **和 `fox.wav`**：原始 PCM 保存在旁挂 WAV 中；MP4 音轨封装取决于导出器及可用的音频编码器——用 `ffmpeg -i fox.mp4 -i fox.wav -c:v copy -c:a aac fox_with_audio.mp4` 合并即可。
所有文件都在同一个目录下时，三个伴随文件参数都可以省略：去噪器所在目录及其上一级会被递归扫描，子目录也算。
不下载音频 VAE，或者加上 `--no-audio`，仍然会出视频——只是没有声音。

H3 是 CFG 蒸馏模型，**必须传 `--cfg 1.0`**，更高的值会被直接拒绝；管线自身的默认是 20 步，基础模型减少步数的
代价是运动主体边缘会有一些彩色条纹，到 ~20 步就消失了；想少跑几步，请加上专为此蒸馏的 Turbo 插件（见下文）。请求指定的宽高向上取整到 32 的倍数，帧数对齐到
`17k+5` 网格（5、22、39、56、73、90……），fps 无论你传什么都被钉死在 24。服务端的步数参数叫
`--video-steps`，而且根本没有 `--cfg`——这正是随附配置两个都不设的原因。

条件输入方面：`--image first.png` 把这张图作为首帧动起来；再加上
`--end-image last.png --video-mode fl2v` 就是在首尾两帧之间插值；而在 Ref2VA checkpoint 上，`--ref-image`（可重复，最多九个）、
`--ref-video`、`--ref-video-audio` 与 `--ref-audio` 则是把身份与外观带进一个全新的镜头。
不指定尺寸时，文生视频与参考以 640×384 运行，关键帧则自己决定画布：`--image`（i2v）与 `--end-image`（fl2v）
按 MiniMax 发布的 768p 配方从第一张关键帧取画布——保持其宽高比、短边 768 像素、最多 768×1344 像素
（3:2 照片为 1152×768，2:3 为 768×1152，16:9 为 1344×768）。这两种模式保留关键帧的构图，塞进 640×384 后
全身照里的人脸只剩约 60 像素高，单靠视频 VAE 就会把它抹糊。配方画布每帧的视频 token 是 640×384 的
约 2.4×（正方形）到 4.2×（16:9），所以要慢好几倍。同时给出 `--width` 与 `--height`（服务端为
`--video-width` 与 `--video-height`）会为所有模式（包括关键帧）钉死同一个尺寸，所以上面的服务端命令两个都不设；
狐狸那条 CLI 命令的 640×384 是文生视频，只影响那一次运行。
文本精修与 AV 采样修正后，旧的 Metal 2.4× / 1.7× 对比已失效。最新同精度改动前后测试在
Metal、MLX 与直接 CUDA 上有收益，原生 CUDA 无明显改善；加载、编码器、未受控文件缓存
与有限样本限制了这些结论。参见
[docs/models/minimax-h3_zh-cn.md](docs/models/minimax-h3_zh-cn.md)。

**MiniMax-H3 Turbo 插件**（LightX2V 为 FL2VA 检查点做的步数蒸馏 LoRA，
[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/a29e57d195f80ead07c89f89e55ecf2911e893c5)，
Apache-2.0；8 或 4 次 Transformer 前向，取代 20 步）：在上面的命令里加上
`--lora config/lora/minimax-h3-fl2v-turbo-8step.json`（或 `minimax-h3-fl2v-turbo-4step.json`），
插件首次使用时下载 1.38 GB 权重并校验表中列出的 SHA-256。它的配方是锁定的：CLI 命令里的
`--diffusion-steps 8` 与 8 步插件一致，但服务端命令必须去掉 `--video-steps 20`，否则会在启动时、
下载任何文件之前被拒绝。使用 4 步插件时，还要去掉 CLI 命令里的 `--diffusion-steps 8`（或改为 4）。
4 步插件的配方是推断所得（发布方没有给出该版本的配方）。要自己下载权重，
请放到插件查找的位置，即仓库中的 `models/minimax-h3/loras`（设置了 `TENSORSHARP_MODELS` 时为
`$TENSORSHARP_MODELS/minimax-h3/loras`）：

```bash
hf download lightx2v/Minimax-h3-Turbo minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors \
    --revision a29e57d195f80ead07c89f89e55ecf2911e893c5 --local-dir models/minimax-h3/loras
```

契约、拒绝规则与验证情况见 [docs/models/minimax-h3_zh-cn.md](docs/models/minimax-h3_zh-cn.md#turbo-插件)。

**Wan 视频生成**（提示词 + 可选首帧图片 → H.264 MP4，仅视频；需要 DiT + 视频 VAE + UMT5-XXL 文本编码器）：

Wan 同样需要三个独立的网络，所以这里最省事的路子依然是现成的配置文件——它把三者
一并列出，缺哪个就下载哪个：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/wan-video-ti2v-5b-turbo.json
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/wan-video-ti2v-5b-turbo.json \
    --prompt "a cute fluffy orange cat walking through a sunny garden" --output cat.mp4
```

`config/wan-video-ti2v-5b.json` 是未蒸馏的 50 步版本，`config/wan-video-i2v-a14b.json`
是双专家的 14B 图生视频模型；详见
[config/README.md](config/README.md#video-generation-video-only-wan)。文件会落到
`TENSORSHARP_MODELS` 指向的位置，或仓库根目录下的 `models/`（已被 Git 忽略）。手动下载的方式在下面。

```bash
# 步数蒸馏的 Turbo DiT：只跑 4 次去噪而不是 100 次，由文件名自动识别。
# 注意 Turbo 文件名里的 Wan2_2 下划线；VAE 和文本编码器仍需从基础仓库获取。
hf download hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF Wan2_2-TI2V-5B-Turbo-Q8_0.gguf --local-dir models
hf download QuantStack/Wan2.2-TI2V-5B-GGUF VAE/Wan2.2_VAE.safetensors --local-dir models
hf download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf --local-dir models

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model models/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf --backend ggml_cuda \
    --video-vae models/VAE/Wan2.2_VAE.safetensors --video-text-encoder models/umt5-xxl-encoder-Q8_0.gguf \
    --prompt "a cute fluffy orange cat walking through a sunny garden with flowers" \
    --output cat.mp4 --width 832 --height 480 --video-frames 81
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model models/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf --backend ggml_cuda \
    --video-vae models/VAE/Wan2.2_VAE.safetensors --video-text-encoder models/umt5-xxl-encoder-Q8_0.gguf \
    --video-frames 121 --fps 24
```

加载时控制台会打印 `step-distilled checkpoint detected -> 4 steps, guidance off`——看到这行就说明走的是快路径。
只把 `--model` 换成基础的 `Wan2.2-TI2V-5B-Q8_0.gguf`，就会按官方 50 步 + CFG 配方运行：同一个
1088×832×121 帧的请求实测为 3 小时 30 分，而这里是 17 分 30 秒（M5 Pro，`ggml_metal`）。
加 `--image first_frame.png` 即为图生视频，Web UI 里上传图片也一样（该图作为首帧）；服务端的
`--video-frames` / `--fps` 只是默认值，单个请求可以覆盖。Wan 不支持 `--backend mlx`，
请使用 `ggml_cuda`、`ggml_metal`、`ggml_vulkan`、`ggml_cpu`、`cuda` 或 `cpu`。

三个文件放在同一个目录下时（`VAE/` 子目录也算），`--video-vae` / `--video-text-encoder` 可以省略，会自动解析。
双专家的 A14B 模型需要**同时**下载两个专家到同一个 `--local-dir`，`--model` 指向其中任意一个：

```bash
hf download jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF high_noise/wan2.2_i2v_A14b_high_noise_lightx2v_4step-Q4_K_M.gguf --local-dir models
hf download jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF low_noise/wan2.2_i2v_A14b_low_noise_lightx2v_4step-Q4_K_M.gguf --local-dir models
hf download QuantStack/Wan2.2-I2V-A14B-GGUF VAE/Wan2.1_VAE.safetensors --local-dir models
hf download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf --local-dir models

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model models/high_noise/wan2.2_i2v_A14b_high_noise_lightx2v_4step-Q4_K_M.gguf \
    --backend ggml_cuda --video-vae models/VAE/Wan2.1_VAE.safetensors \
    --video-text-encoder models/umt5-xxl-encoder-Q8_0.gguf \
    --prompt "the ship sails into the storm, waves crashing" --image ship.jpg --output ship.mp4
```
