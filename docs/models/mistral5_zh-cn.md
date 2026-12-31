# Mistral 5（`nemochonk`）

[← 返回模型索引](README_zh-cn.md) | [English](mistral5.md)

Mistral 5 Nano Preview（[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)）
是混合架构的 MoE 模型，共 95B 参数，每个 token 约使用 7B。它读取文本和图像、输出文本，先推理再作答，并支持工具调用。
TensorSharp 通过[共享解码运行时](../design/unified-execution.md)在所有后端上运行它。

| 属性 | 值 |
|---|---|
| GGUF 架构键 | `nemochonk` |
| 源码类 | 共享解码运行时上的 [`NemoChonkRuntimeModel`](../../TensorSharp.Models/Models/NemoChonk/Runtime/NemoChonkRuntimeModel.cs) |
| 视觉塔 | [`PixtralVisionTower`](../../TensorSharp.Models/Models/NemoChonk/PixtralVisionTower.cs) 与 [`PixtralImageProcessor`](../../TensorSharp.Models/Models/NemoChonk/PixtralImageProcessor.cs)，权重来自模型的 mmproj |
| 对话格式 | [`ChatTemplate.Mistral5.cs`](../../TensorSharp.Runtime/ChatTemplate.Mistral5.cs) 与 [`Mistral5OutputParser`](../../TensorSharp.Runtime/OutputParser.Mistral5.cs) |
| 模态 | 输入文本和图像，输出文本 |
| 推理 | 始终开启；`low`、`high`（默认）或 `xhigh` |
| 工具调用 | 支持；`tool_choice` 由语法约束保证。可使用 skills、代码工具和[子代理委派](../multi_agent.md) |
| 上下文窗口 | 文件元数据为 1,048,576 token；此处实际运行过的最长 prompt 为 13 万 token（RTX A40）和 6.5 万 token（M5 Pro） |
| K/V 缓存 | `f16` 或 `f32`，`f16` 下每 token 约 10 KiB；请求 `q8_0` 或 `q4_0` 时按 `f16` 运行 |
| 投机解码 | 模型的 MTP 头（独立 GGUF）、DFlash2 草稿模型，或 n-gram 草稿 |
| 放置方式 | 单设备、`--tp N`、`--layer-split N`、两者组合、`ggml_cuda` 上的多节点，或把专家放在系统内存 |
| 许可证 | Mistral 5 Ecosystem Open-Weight License，[不是开源许可证](#许可证) |

## 快速开始

两个预设会在首次运行时下载固定版本的文件，已有的文件直接使用：

```bash
# 48 GB 内存的 Apple Silicon：UD-IQ2_XXS、投影器和 DFlash2 草稿模型（31.3 GB）
dotnet run --project TensorSharp.Server.Host -c Release -- --config config/mistral-5-nano.json

# 单张 48 GB 的 NVIDIA GPU：UD-IQ2_XXS、投影器和 MTP 头（33.7 GB）
dotnet run --project TensorSharp.Server.Host -c Release -- --config config/mistral-5-nano-cuda.json

# 在命令行里就一张图片提问
dotnet run --project TensorSharp.Cli -c Release -- --config config/mistral-5-nano.json \
  --image photo.png --input question.txt
```

`--mmproj none` 不加载投影器，`--no-spec` 不加载草稿模型。TensorAgent 在 48 GB 档提供同一组文件，名为
**Mistral 5 Nano 95B-A7B**。

手动使用同一仓库的其他文件：

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --revision 230bd63684ec5070de38c6feecec8ce2767de429 \
  --include "UD-Q4_K_XL/*" mmproj-BF16.gguf --local-dir models/nemochonk-nano-95b-a7b
dotnet run --project TensorSharp.Server.Host -c Release -- --backend ggml_cuda --tp 2 \
  --model models/nemochonk-nano-95b-a7b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mmproj models/nemochonk-nano-95b-a7b/mmproj-BF16.gguf
```

## 文件

[unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429)，
revision `230bd636`：

| 文件 | 大小 | 实际运行过的环境 |
|---|---|---|
| `…-UD-IQ2_XXS.gguf` | 26.8 GB | 48 GB 的 Mac；单张 RTX A40（48 GB） |
| `…-UD-IQ3_XXS.gguf` | 41.4 GB | 单张 RTX A40，不加载投影器和草稿模型 |
| `UD-Q4_K_XL/`（两个分片） | 53.4 GB | 两张 RTX A40，`--tp 2` 或 `--layer-split 2`；单张时有 8 层的专家放在系统内存 |
| `…-UD-Q2_K_XL.gguf`、`…-UD-Q3_K_XL.gguf`、`UD-Q8_K_XL/` | 38.3、49.9、58.0 GB | 未运行 |
| `mmproj-BF16.gguf` | 3.4 GB | 上述所有后端 |
| `mtp-…-Q8_0.gguf` | 3.5 GB | 模型的 MTP 头，用 `--draft-model` 指定 |

[tlwu/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6)
（1.1 GB）是为该模型训练的 DFlash2 草稿模型。TensorSharp 直接读取发布的原文件：`--draft-model` 指向 `.safetensors`，
同一目录下要有它的 `config.json`。

投影器请用 BF16 版本：llama.cpp 报告过 F16 版本在 Vulkan 上得到 NaN。主模型文件不含 MTP 块。

## 推理、工具与结构化输出

**模型始终会推理。** 每次回复都以 `[THINK]` 块开头，TensorSharp 把它作为推理内容返回。请求用 `reasoning_effort` 选择强度：

| 请求 | 写入 prompt 的级别 |
|---|---|
| `low`、`none`、`minimal`，或关闭思考 | `low` |
| 不指定、`medium`、`high` | `high`，模板的默认值 |
| `xhigh` | `max`，即模型卡中的叫法 |

直接传 `max` 会返回 HTTP 400，所有模型都是如此。命令行默认按 `high` 渲染，不论是否带 `--think`；用 `--reasoning-effort`
可指定其他级别。设置了 token 上限的回合会给答案留出一部分：推理达到
[预算](../env_var_feature_matrix_zh-cn.md)时，TensorSharp 会闭合推理块，让模型作答。

**采样。** 模型卡要求 temperature 1.0、top-p 1.0、min-p 0.005，不设 top-k 和重复惩罚。GGUF 写入了前三项；预设另外关闭了默认为 40
的 top-k（`--top-k 0`）。

**工具。** 调用的格式是 `[TOOL_CALLS]name[ARGS]{…}`，并行调用依次排列。`tool_choice` 为 `required` 或指定函数时，语法约束保证回复是已声明
的工具且符合其 schema；为 `auto` 时，模型一开始写调用，语法约束就生效。无论客户端按什么顺序发送结果，都会按调用的顺序排列。

**结构化输出。** `response_format` 的 `json_object` 与 `json_schema` 在推理结束后开始生效。没有先推理的回复，从第一个 token 起就必须是
JSON，或 `tool_choice` 要求的调用。

**文本就是文本。** 消息、工具结果或工具说明里写出的控制 token（`[INST]`、`</s>`）按字符编码，不会变成对应的 token；模型在回复里写出的
`[/THINK]`、`[TOOL_CALLS]` 也保留为文本，只有 token 本身才会结束推理或开始调用。角色未知的消息返回 HTTP 400。

**续写已开头的回答。** 最后一条消息若来自 assistant，模型会接着写下去，通常写几个词后开始推理，再给出完整的回答。TensorSharp 不干预这一点：
在这里禁止推理，模型会写出无意义的文字，llama.cpp 也一样。

## 图像

投影器接受 PNG、JPEG 以及[图像处理流程](../../USAGE_zh-cn.md)支持的其他格式。图片保持比例，长边超过 1,540 像素时缩小；每 28 x 28 像素占一个
token，每行再加一个：924 x 616 的图片为 748 个 token，最大为 3,080 个。一次对话可以包含多张图片，前缀缓存会复用它们。

预处理得到的尺寸与 llama.cpp 相同（对比了 6,000 组随机尺寸）；五张测试图片中有四张，视觉塔的输出比 llama.cpp 更接近全精度参考结果。
在 `ggml_metal`、`ggml_cuda`、`cuda` 和 `ggml_vulkan` 上，关于收据、报纸版面、数字网格、长条图和大幅照片的提问都回答正确。

| 编码一张图片 | M5 Pro，`ggml_metal` | 同机 llama.cpp | RTX A40，`ggml_cuda` | 同机 llama.cpp |
|---|---|---|---|---|
| 644 x 504 | 0.27-0.29 秒 | 0.46 秒 | 0.15 秒 | - |
| 924 x 616 | 0.51-0.55 秒 | 1.03 秒 | 0.28 秒 | 0.33 秒 |
| 1540 x 1540 | 3.9-4.1 秒 | 10.0 秒 | 2.0 秒 | - |

## 投机解码

草稿模型先提出若干 token，再由模型核对，因此只影响速度，不改变回答的分布。首次加载会测量本机上各种宽度的一步要花多少时间（5 到 10 秒，结果保存在
磁盘上），之后每一步的长度由这些开销和此前草稿的接受情况决定。`--spec-pmin` 会关闭这种选择，请不要设置。

- **Apple Silicon：** 用 DFlash2，即预设的选择。MTP 头自身的一步在这里更贵，收益较小。
- **NVIDIA：** 用 MTP 头，即预设的选择。DFlash2 在代码、推理和中文文本上速度相近，在散文上较慢。在 RTX A40 上，两者对中文文本都没有加速。
- **不额外下载：** `--spec --spec-type ngram` 从对话已有的文本中起草。

如果 `--draft-model` 指向的文件不是这两种，CLI 会说明模型需要什么，并在没有草稿模型的情况下解码；服务端则不会启动。

## 速度

除非注明，均为 UD-IQ2_XXS。与 llama.cpp b13665 对比的表格向两个服务端发送相同的请求：贪心采样、`low` 级别、不用草稿模型；llama.cpp 使用
`-b 2048 -ub 2048`。

### Apple M5 Pro（20 核 GPU，48 GB），`ggml_metal`

| | TensorSharp | llama.cpp |
|---|---|---|
| 2,000 token 的 prompt | 2,404 tok/s | 633 tok/s |
| 8,000 token | 2,566 tok/s | 646 tok/s |
| 32,000 token | 2,406 tok/s | 584 tok/s |
| 65,000 token | 2,351 tok/s | 501 tok/s |
| 单个回复 | 69 tok/s | 51 tok/s |
| 4 / 8 / 16 个回复同时进行，合计 | 151 / 230 / 330 tok/s | 93 / 122 / 135 tok/s |

用预设的采样参数生成 1,000 个 token，单位 tok/s（三个种子的平均值）：

| Prompt | 普通解码 | DFlash2（预设） | MTP 头 |
|---|---|---|---|
| 代码 | 68 | 89 | 74 |
| 英文散文 | 68 | 82 | 72 |
| 推理 | 68 | 107 | 79 |
| 中文 | 68 | 70 | 66 |

**这里处理 prompt 时，各行会舍入到 8 位。** 在支持 Metal 4 tensor API 的 GPU（M5 及更新）上，prompt 分块与量化权重的乘积使用 INT8 激活，每 32 个输入一个缩放系数。
生成回复的各步（包括验证窗口）从不舍入到 8 位。在 2,303 token 的 prompt 之后对 55,296 个 token 的真实文本计算，困惑度为 6.058（F16 激活为 6.056，每次 8 行计算为 6.059），
98.6% 的位置上概率最高的 token 相同（F16 为 99.0%）。`--prompt-products f16` 关闭舍入：7,300 token 的 prompt 此时用 3.78 秒，而不是 2.84 秒。

[Splash](https://github.com/incoai/splash) 1.9.3 是带有该模型专用内核的 Metal 引擎，处理 prompt 略快（7,300 token 时为 2,570 tok/s，
这里为 2,486 tok/s），使用同一个草稿模型时解码也更快：向两个服务器发送贪心请求，代码为 144 tok/s 对这里的 105，散文 117 对 78，中文 94 对 83，推理 148 对 115
（分别是 16、8、8、6 个 prompt 的平均值）。在代码请求上，那里每轮接受 3.7 个 token、用 25.8 毫秒，这里为 3.1 个、29.8 毫秒：
验证窗口每多一行，那里多花 0.6 到 0.8 毫秒，这里多花 1.6 到 2.0 毫秒。

在这台 Mac 的 CPU 上，`ggml_cpu` 解码为 32 tok/s（prompt 为 89 tok/s），托管的 `cpu` 后端为 1 tok/s。

### NVIDIA RTX A40（48 GB），`ggml_cuda`

| | TensorSharp | llama.cpp |
|---|---|---|
| 2,000 token 的 prompt | 3,945 tok/s | 2,105 tok/s |
| 8,000 token | 4,347 tok/s | 2,304 tok/s |
| 32,000 token | 3,878 tok/s | 2,181 tok/s |
| 65,000 token | 3,257 tok/s | 1,959 tok/s |
| 130,000 token | 2,458 tok/s | 1,644 tok/s |
| 单个回复 | 120 tok/s | 92 tok/s |
| 4 / 8 / 16 个回复同时进行，合计 | 260 / 357 / 531 tok/s | 200 / 255 / 308 tok/s |
| 就 8,000 / 32,000 / 65,000 / 130,000 token 的文档再提一个问题，到第一个 token | 0.18 / 0.26 / 0.39 / 0.74 秒 | 1.0 / 1.2 / 1.5 / 2.0 秒 |

用预设的采样参数生成 1,000 个 token，单位 tok/s（三个种子的平均值）：

| Prompt | 普通解码 | MTP 头（预设） | DFlash2 |
|---|---|---|---|
| 代码 | 113 | 126 | 124 |
| 英文散文 | 113 | 123 | 114 |
| 推理 | 113 | 133 | 136 |
| 中文 | 112 | 109 | 106 |

更大的文件，3,685 个 prompt token，贪心生成 128 到 256 个 token，不用草稿模型：

| 文件与放置方式 | Prompt | 解码 |
|---|---|---|
| UD-IQ3_XXS，单张 A40 | 1.2 秒 | 88-89 tok/s |
| UD-Q4_K_XL，两张 A40，`--tp 2` | 1.8 秒 | 84 tok/s |
| UD-Q4_K_XL，两张 A40，`--layer-split 2` | 1.2 秒 | 72 tok/s |
| UD-Q4_K_XL，单张 A40，8 层的专家在系统内存 | 2.9 秒（1,735 token） | 42 tok/s |

同一张卡上，UD-IQ2_XXS 用 `ggml_vulkan` 解码为 53 tok/s，用直连 `cuda` 为 30 tok/s；该家族的专用内核只有 `ggml_cuda` 和 `ggml_metal` 版本。

## 内存

- **专家放在系统内存。** 装不下的模型会把部分层的专家留在主机上，适用于单设备、`--layer-split` 各阶段和 `--tp`；只有 `--tp` 与
  `--layer-split` 同时使用时会拒绝。`--n-cpu-moe N` 与 `--cpu-moe` 可手动选择层数。（第 0、1、2、6 块没有路由专家，所以 `--n-cpu-moe 7`
  移动的是三层。）
- **`--tp N`** 把每一层拆到 N = 2、4 或 8 张 GPU 上；唯一的 K/V 头和路由器在每张卡上都是完整的。
- **`--layer-split N`** 让每张 GPU 承担一部分层。两种方式都可以在 `ggml_cuda` 上跨[多个节点](../multi-node-inference.md)运行；这一点用同一台机器上的
  多个进程测试过，没有经过网络测试。
- **缓存。** 40 层中只有 8 层保存键和值，合计每 token 约 10 KiB；其余 32 层保存固定大小的循环状态。因此长对话占用的内存很少，复用之前的 prompt
  则从保存的状态开始。

## 架构

40 个块，宽度 3,072，词表 262,144：

- **32 个门控 delta-product 层。** 24 个头的线性注意力。每个头保存一个 128 x 64 的状态；每个 token 先衰减一次，再应用三次更新（各有一个键和一个值），
  然后读取。查询、键和值先经过跨四个 token 的因果卷积。
- **8 个注意力层**（第 3、7、12、17、22、27、32、36 块）：16 个 256 列的查询头共用一个键值头，不带位置编码。超过 2,048 个 token 后，每一行只关注一个
  小型索引打分最高的 2,048 个位置。
- **28 层路由专家：** 512 个专家，每个 token 用 10 个，在 768 列的潜空间中工作，旁边有一个共享专家。路由器读取的是该块混合器之前的残差流。
  外侧四个块是稠密前馈，另有八个块没有前馈。
- **三条残差流。** 每个块读取它们的加权和，再按各自的权重写回每一条。
- **激活函数：** `relu(16 tanh(x / 16))²`，不带门控。

TensorSharp 在所有后端上都把一步构建为一张图。在 `ggml_metal` 与 `ggml_cuda` 上，这些后端没有对应算子或运行较慢的部分由 TensorSharp 自己的内核完成：
delta product、残差流的读写、路由专家、少量行的乘积，以及 M5 级 GPU 上 prompt 的 INT8 激活乘积。`TS_METAL_STEP_KERNELS` 与 `TS_CUDA_STEP_KERNELS`
可以按组关闭它们（[列表](../env_var_feature_matrix_zh-cn.md)）。部分思路来自其他引擎：把一个头的状态保存在寄存器中的扫描、一次完成读取与归一化，来自
[DwarfStar](https://github.com/antirez/ds4)（MIT）；少量行的分块方式来自 Splash（Apache-2.0）。详见
[声明文件](../../TensorSharp.GGML.Native/tsm/NOTICE.md)。

## 与 llama.cpp 的一致性

在同一份混合文本（英文、中文、代码）上的平均负对数似然，UD-IQ2_XXS，TensorSharp 减去 llama.cpp b13665：

| 后端 | 窗口 | 困惑度：本项目 / llama.cpp | 每 token 差值（nat） | 首选 token 相同 |
|---|---|---|---|---|
| `ggml_metal` | 2 个，各 4,608 token | 6.468 / 6.467 | +0.0001 ± 0.0009 | 98.7 % |
| `ggml_metal` | 6 个，各 1,024 | 8.570 / 8.564 | +0.0007 ± 0.0011 | 98.4 % |
| `ggml_cuda` | 2 个，各 4,608 | 6.483 / 6.471 | +0.0018 ± 0.0014 | 98.0 % |
| `ggml_cuda` | 6 个，各 1,024 | 8.582 / 8.589 | -0.0008 ± 0.0018 | 97.7 % |

在 A40 上向两个服务端发送相同的任务，贪心采样、`low` 级别：

| | TensorSharp | llama.cpp |
|---|---|---|
| 数学、逻辑、代码、JSON、工具、格式和中文 | 96 / 99 | 96 / 99 |
| 多轮代理任务 | 31 / 31 | 31 / 31 |
| 关于图片的提问 | 111 / 114 | 111 / 114 |
| 符合指定 JSON schema 的回复 | 60 / 60 | 60 / 60 |
| 在 8,000 到 130,000 token 的文档中查找事实 | 28 / 28 | 28 / 28 |

上表中关于文档的回答限 48 个 token。模型先推理再回答，因此需要综合或统计多处内容的问题在两个引擎上都被截断；凡是写完的回答都是对的。
上限放宽到 1,024 个 token 后，在 M5 Pro 上按预设运行的 TensorSharp 答对了关于 8,000 和 32,000 token 中英文文档的全部 60 个问题
（查找事实、串联两三处内容、求和或计数各占三分之一），以及围绕 24,000 token 文档的两段对话中的全部 36 个问题。其余任务在那里的结果为 96 / 99、30 / 31、111 / 114 和 60 / 60。
未通过的代理任务要求把八个数相加，而模型没有使用工具计算；在另外六轮中它错了三次，其他任务全部通过。

164 段测试文本的分词结果与 llama.cpp 完全相同。合成检查点则把每个后端与测试专用的双精度参考实现
（[`NemoChonkReference`](../../InferenceWeb.Tests/NemoChonkReference.cs)）对比。

## 未测试

- 公开检查点在 MLX 上的运行；MLX 只运行过合成检查点。48 GB 的 Mac 请用 `ggml_metal`。
- 公开检查点在 CPU 后端上的更多用法；那里只运行过一个短 prompt。
- A40 以外的 Vulkan 与 CUDA 显卡，以及 Intel、AMD 的 GPU。
- 跨网络的多节点。
- 超过 13 万 token 的 prompt（Mac 上为 6.5 万）。
- 原始 FP8 权重：它的激活也按 MXFP8 舍入，而 llama.cpp 和 TensorSharp 在运行 GGUF 文件时都不这样做。

## 许可证

权重、GGUF 文件和草稿模型都采用 *Mistral 5 Ecosystem Open-Weight License*。它以 MIT 许可证为基础并附加条件：副本须保留版权与许可声明；把模型作为服务
提供，或十二个月内收入超过 10 亿美元，需要与 Mistral AI 另行签订协议。部署前请阅读[原文](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)。
