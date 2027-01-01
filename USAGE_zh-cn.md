# 使用方法
[English](USAGE.md) | [中文](USAGE_zh-cn.md)

> [TensorSharp](README_zh-cn.md) 文档的一部分。快速开始命令见 [README](README_zh-cn.md#快速开始)；配置文件见 [config/README.md](config/README.md)。

## 嵌入服务

使用 `--model encoder.gguf --embeddings` 托管支持的 GGUF 编码器。BERT / XLM-R 支持纯 C# `cpu` 与原生 `ggml_cpu`、`ggml_metal`、`ggml_cuda`；EmbeddingGemma 2 还支持直接 `cuda`、`mlx`，添加 `--mmproj projector.gguf` 可启用媒体输入。每个进程常驻一个编码器，聊天服务使用另一端口。`--embedding-threads N` 控制 CPU 线程，`--embedding-context-size N` 降低单项输入限制（EmbeddingGemma 2 默认 8192 token）；两个参数都接受正整数。

- OpenAI：`POST /v1/embeddings`，字符串或 token ID 的单条/批量输入，`encoding_format` 为 `float` / `base64`，可选 `dimensions`。
- Ollama：`POST /api/embed`，字符串或字符串数组；`truncate` 默认 `true`。
- 向量按输入顺序返回并作 L2 归一化；OpenAI 超长输入报错，Ollama 截断保留末尾特殊 token。

下载、curl、C#、检索质量与验证见[完整嵌入指南](docs/embeddings_zh-cn.md)。

EmbeddingGemma 2 加载投影器后，两个嵌入端点也接受有序媒体 content 对象。超长媒体输入会被拒绝，不会按文本规则截断。原生技能发现需当前请求可达 `find-skills` 并开启 `--skills-allow-network`；搜索、检查和固定版本安装本身不执行 shell 或安装脚本。详见 [Agent Skills（英文）](docs/agent_skills.md)。

## 个人知识库

`v2026.10.11` 源码已包含知识集合与回答调整；LTX 2.5、EmbeddingGemma 2 与原生技能发现需要更新的源码。TensorAgent 的 **菜单 → 知识库** 提供文件、递归文件夹上传、已保存聊天快照、来源预览和集合选择。上传本身不会选择聊天集合，需选择 **在此聊天中使用**。所选来源提供有界检索与带引用的原文件链接，支持工具的智能体与子智能体使用同一范围。

`TensorSharp.Server.Host` 在 `TS_KNOWLEDGE_DIRECTORY` 指向存储目录时启用相同的知识库，`/api/knowledge` 管理原文件、搜索、读取、重建索引和删除来源。支持的推理请求通过 `knowledgeCollections` 选择最多 32 个集合 ID：WebUI `/api/chat`、OpenAI `/v1/chat/completions` 与 `/v1/responses`，以及 Ollama `/api/chat/ollama` 与 `/api/generate`（仅检索，无智能体工具循环）。省略或空选择不会提供库内证据，无效选择会被拒绝。集合 ID 表示检索范围，远程部署仍需自己的认证与授权边界。

文本、数据集、部分 Office 内容和已配置的本地 PDF OCR 在导入时无需聊天模型。图像与视频采样帧需要已加载的兼容视觉模型；音频可使用已加载的音频塔，或已配置的 `TS_JEV_TRANSCRIPTION_URL` 转录伴随服务。缺少相应能力时仅按元数据索引。默认使用 BM25，可选本地 GGUF 嵌入模型提供语义检索。CLI 尚无集合选择器或自动库内检索；单轮附件与独立嵌入服务是不同功能。配置、抽取限制、引用与完整原文件访问详见[知识库指南](docs/knowledge-system_zh-cn.md)及 [API 示例](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#个人知识库)。

## 计算后端

| 后端 | 参数 | 适合场景 | 说明 |
|---|---|---|---|
| Direct CUDA/cuBLAS | `--backend cuda` | NVIDIA 推理与实验 | 通过 CUDA Driver API、cuBLAS GEMM、常用 Float32 PTX 内核（fill、unary、binary、ternary、activations、RMSNorm、softmax、RoPE/RoPEEx、SDPA、GQA prefill/decode、causal mask、gather/concat），以及受支持 GGUF 量化类型的原生量化 matmul/get-rows 加速推理；未实现的算子会回退到 CPU，同时保持张量语义。 |
| MLX Metal | `--backend mlx` | Apple Silicon（GGML Metal 之外的另一选择） | 基于 [mlx-c](https://github.com/ml-explore/mlx-c) 的 GPU 加速路径。实现了原生量化算子（Q4_K_M、Q8_0、Q5_K、Q6_K、IQ2_XXS、IQ4_XS、IQ4_NL、MXFP4 等无需反量化到 FP32）、融合 decode / prefill Metal kernel（融合 gate+up+SiLUMul MoE、融合多维 KV 写入）、编译图 kernel、定期 `async_eval` 让 GPU/CPU 工作重叠的异步 worker 派发、用堆叠权重 slab 的批处理 MoE 解码、MoE 专家 offload、通过 `mlock(2)` 把 GGUF mmap 钉在物理内存、按宿主机派生的分配器上限（`TS_MLX_MEMORY_LIMIT_MB` / `TS_MLX_CACHE_LIMIT_MB` / `TS_MLX_WIRED_LIMIT_MB`），并对未实现的算子提供 CPU 回退。依赖 `libmlxc`（可通过 `TensorSharp.Backends.MLX/build-native-macos.sh` 在本地编译，或用 `TENSORSHARP_MLX_LIBRARY` / `TENSORSHARP_MLX_LIBRARY_DIR` 指定路径）。 |
| GGML Metal | `--backend ggml_metal` | Apple Silicon（macOS 上服务端与 CLI 的默认后端） | 通过 Apple Metal 进行 GPU 加速。量化权重通过 host 指针缓冲区从 GGUF 文件零拷贝映射到 Metal command buffer，常驻内存接近模型在磁盘上的大小。 |
| GGML CUDA | `--backend ggml_cuda` | 通过 ggml 使用 NVIDIA 推理（Linux 与 Windows 上，构建带 CUDA 且驱动报告可用的 CUDA 设备时，服务端与 CLI 的默认后端） | 通过 GGML CUDA 在 Windows 或 Linux + NVIDIA GPU 上进行加速。量化权重在加载时一次性上传到设备显存，之后释放主机端拷贝。 |
| GGML Vulkan | `--backend ggml_vulkan` | 通过 ggml 的厂商无关 GPU 推理 | 通过 GGML Vulkan 在 Windows 或 Linux 上加速——支持带 Vulkan 1.3 驱动的 AMD、Intel 与 NVIDIA GPU，驱动支持时使用 cooperative-matrix（KHR coopmat / NV coopmat2）着色器。权重与 GGML CUDA 一样常驻显存，并复用同样的融合整模型 decode/prefill 图。机器有 Vulkan 运行时（已安装 loader）时原生构建会自动启用；未安装 Vulkan SDK 或发行版开发包时，构建会通过 `eng/fetch-vulkan-toolchain.ps1` / `eng/fetch-vulkan-toolchain.sh` 自动下载便携工具链（headers、glslc、SPIRV-Headers，Windows 上还有 loader 导入库）。用 `--no-vulkan`（或 `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=OFF`）退出。 |
| GGML CPU | `--backend ggml_cpu` | 原生 CPU 内核 | 使用原生 GGML 与优化内核进行 CPU 推理。量化权重以零拷贝方式从 GGUF 文件映射；ARM64 例外：只被矩阵乘法读取的量化权重会被复制一次到 ggml-cpu 的重排布局（常驻内存约等于这些权重的大小，提示速度约翻倍）。`TS_GGML_CPU_REPACK=0` 让它们保持零拷贝（见[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md#矩阵外的-ggml-cpu-后端开关)）。 |
| 纯 C# CPU | `--backend cpu` | 可移植性与调试 | 可移植的 CPU 推理：模型计算不加载任何原生库（桌面平台上的图像文件读写仍经由 Magick.NET，服务端启动时也会探测 GGML / CUDA 后端）。托管矩阵乘跑在一个常驻的"自旋后挂起"工作线程池上，默认宽度是可用核心数的一半，Apple 芯片上取全部核心（`TS_CPU_THREADS` 及下文其余 `TS_CPU_*` 开关）；在 direct 视频网络（Wan、MiniMax-H3）上，量化权重直接以 GGUF 存储类型参与乘法，而不再在加载时展开成 F32。DeepSeek V4.1 Flash 在这里运行于共享运行时的托管执行器，是正确性与可移植性路径，而非服务路径。 |

### 自动选择后端

未通过 `--backend` 或配置文件的 `backend` 指定后端时，CLI 和服务端按以下规则自动选择。服务端还会在自动选择前读取 `BACKEND` 环境变量。

- **macOS：** `ggml_metal`。
- **Linux 与 Windows：** 原生库带 CUDA 编译，**且** CUDA 驱动报告一个 TensorSharp 能运行的设备（CUDA 13 驱动、计算能力 7.5 及以上）时为 `ggml_cuda`；否则为 `ggml_cpu`。2026-12 之前在所有 Linux 与 Windows 机器上都是 `ggml_cpu`，所以在 NVIDIA 机器上不带 `--backend` 启动的服务端会在 CPU 上运行。
- **为什么是 `ggml_cuda` 而不是 `cuda`：** 每个模型家族都能以其快速执行器在 `ggml_cuda` 上加载；直接 `cuda` 后端拒绝 MiniMax-M3.1，并让 GLM 5.x（`glm-dsa`）和 Muse Spark 走较慢的托管逐算子路径。若 `--backend cuda` 对你的模型更快，请显式指定。
- **会说明，从不静默：** 服务端日志写 `Backend: ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)`（显式指定时为 `Backend: cuda (requested by --backend, BACKEND or a --config file)`）；CLI 在启动日志中写同样一行。找到 CUDA 设备但无法使用（驱动过旧、GPU 过旧、仅 CPU 的构建、驱动探测失败）时会给出警告，写明放弃了什么、改为运行 `ggml_cpu`。
- **不会自动选择 Vulkan**（发布包不带 Vulkan 构建，集成显卡也可能比 CPU 慢）。带 Vulkan 的构建在看到 Vulkan 设备且没有可用 CUDA 设备时，会提示 `--backend ggml_vulkan` 可能更快。
- 显式的 `--backend` 始终优先，不会被自动选择替换。

**嵌入编码器使用独立执行器。** `cpu` 路径持有紧凑的量化数组与模型专属线程池，通过 `--embedding-threads` 配置（默认四个线程）；原生嵌入后端可能复制或重排权重。该路径的存储与线程策略见[嵌入执行](docs/embeddings_zh-cn.md#c-api-与实现)。

**DeepSeek V4.1 Flash（`deepseek41`）在上表的每个后端上都运行于共享解码运行时**（`ggml_cuda`、`ggml_metal`、`ggml_vulkan`、`ggml_cpu`、`mlx`、`cuda` 与 `cpu`），支持视觉、DSpark 与 n-gram 投机解码、`--layer-split N`、`--tp N`、混合放置与主机专家。[1214 预设](docs/models/deepseek41_zh-cn.md#运行-1214-预设)已在 A40 上用 `ggml_cuda` 和 `ggml_vulkan` 测过；`ggml_cpu` 与 `cpu` 是正确性与可移植性路径。多节点放置只在 `ggml_cuda` 上运行。它以前运行的专属引擎（原生整模型 ggml 计算图、Direct CUDA 引擎与纯 C# 执行器）及其变量已在 S11 阶段（2026-12）移除。详见 [DeepSeek V4.1 卡片](docs/models/deepseek41_zh-cn.md#后端)。DeepSeek V4（`deepseek4`）支持已于 2026-12-04 移除，其 GGUF 在加载时会被拒绝。

**GLM 5.x（`glm-dsa`）是另一个例外。** 它那套 744B-A40B 的 MLA + 稀疏注意力 MoE 在 `--backend ggml_cuda` / `ggml_vulkan` / `ggml_cpu` / `ggml_metal` 上走原生整模型 ggml 执行器，在 `--backend cpu`（100% 托管，无原生依赖）与 `--backend cuda` 上走托管逐算子路径；在 GGML 后端上设 `TS_GLM_NATIVE=0` 可切到托管路径做 A/B 对照。**GLM-5.3（非 Flash）与 GLM-5.2 是同一套 `glm-dsa` 块结构**——79 个 block（78 层主干 + 一个 NextN）、256 个路由专家 top-8 外加一个共享专家、带 lightning indexer 的 MLA、rope base 8e6——因此它就走 GLM-5.2 那条路径、同样这几个后端，不需要新代码也不需要新参数；它是**仅文本**，而且是两重意义上的仅文本：仓库在任何量化档都没有发布 mmproj，而在 `glm-dsa` 上给出 `--mmproj` 会被忽略（它没有可加载的视觉塔），而不是让这次运行失败。分片 GGUF 由 `GgufFile` 自己处理——`--model` 指向该量化目录里 `-00001-of-` 那一片即可（GLM-5.2 是 6 分片，GLM-5.3 的 UD-Q2_K_XL 是 7 分片、236.4 GiB）。MLX 跑不了它。详见 [GLM 卡片](docs/models/glm_zh-cn.md)，两者的差别见其中的 [GLM-5.3 专节](docs/models/glm_zh-cn.md#glm-53glm-dsa)。GLM-5.3-Flash（`glm5next`）不属于这个例外：它只运行于共享解码运行时（`Glm5NextRuntimeModel`），覆盖每个后端（包括 `mlx`）与放置方式，包括多节点 `ggml_cuda`。其旧引擎（上述执行器中的 Flash 代码以及一个直连 CUDA 引擎）已在 S11 阶段（2026-12-17）删除；原生执行器与 `GlmDsaModel` 现在只服务 `glm-dsa`，并拒绝 `glm5next` GGUF。见 [GLM-5.3-Flash](docs/models/glm_zh-cn.md#glm-53-flashglm5next)。

**Muse Spark（`muse-spark`）同样有自己的原生整模型执行器。** 这个 816B-A42B 的 Unsloth 发布在 `--backend ggml_cuda` / `ggml_vulkan` 上由 TensorSharp 自有的执行器运行：每个微批提交一张横跨全部 GPU 与 CPU 的 GGML 图，所用 ggml 为未修改的上游版本。`--layer-split N` 把 62 层分到 N 张本地 GPU（最多 16 张），并在两张及以上、专家全部在显存中的 CUDA GPU 上把每个 prompt 的微批在各 GPU 间流水化（`TS_MUSE_SPARK_PIPELINE`）。`ggml_cuda` 上的 `--tp N` 用同一个执行器，通过上游 ggml 的 meta 后端（即 llama.cpp `-sm tensor` 背后的机制）把每一层切分到前 N 张 CUDA GPU 上（用 `CUDA_VISIBLE_DEVICES` 选择），所有专家都留在显存中。`TS_MUSE_SPARK_CPU_MOE=auto` 为按层切分逐个放置专家栈，让留在主机上的字节尽可能少；既没有它也没有 `--n-cpu-moe N` 时，放不下的 checkpoint 会被拒绝加载，错误信息会指明该选项。并发请求在按序列的 F16 KV slot 上共享批处理 decode 与 prefill 计算图。`TS_MUSE_SPARK_NATIVE=0` 选回较早的托管逐算子路径，`ggml_vulkan` 上的 `--tp N` 也走这条路径；`TS_MUSE_SPARK_NATIVE=1` 让 `ggml_cpu` 也使用该执行器。当前的完整模型测量在 `ggml_cuda`（十块 A40 GPU，UD-IQ3_XXS）上完成：与 llama.cpp 相比，`--layer-split 10` 的 4K token prompt prefill 快 2.07 倍、decode 持平（0.99 倍），`--tp 10` 的 decode 是 `-sm tensor` 的 1.40 倍。Vulkan 没有测量记录。与所有分片 GGUF 一样，`--model` 可以指向任意一片：TensorSharp 从第 1 片读取元数据，从所有分片读取张量。详见 [Muse Spark 卡片](docs/models/muse-spark_zh-cn.md)与 [llama.cpp 对比报告](docs/perf/muse-spark-vs-llama-cpp.md)（英文）。

**MiniMax-M3.1-Flash（`minimax-m3`）只在原生整模型执行器上运行。** 这个 428B-A23B 的发布（Unsloth UD-Q4_K_XL，七个分片，232.3 GiB）在 `--backend ggml_cuda` 上由 TensorSharp 自有的执行器运行，所用 ggml 为未修改的上游版本；每层都是 MiniMax 稀疏注意力（位置 2048 之前为精确的稠密注意力，之后用 TensorSharp 的 CUDA MSA 内核）。`--backend ggml_cpu` 以正确性路径运行同一执行器；`mlx`、`ggml_metal`、`ggml_vulkan`、`cuda` 与 `cpu` 会拒绝加载。与所有模型一样，**除非另行指定，它只使用一张 GPU**，而该检查点放不下：请传入 `--layer-split N`（整层分布到 N 张 GPU、流水线 prefill，可用 `--n-cpu-moe N` 或 `TS_MINIMAX_M3_CPU_MOE=auto` 使用主机专家）或 `--tp N`（通过 ggml 的 meta 后端把每层切分到前 N 张 CUDA GPU，注意力与缓存镜像、FFN 切分；拒绝主机专家与草稿器）。DSpark 草稿器（`--draft-model`）在按层切分下运行。图像投影器与草稿器尚未出现在 Unsloth 仓库中，需从 Hugging Face 发布版转换。在八张 A40 上对照 llama.cpp，32K token 提示的 prefill 为 1,544 对 240 tok/s，4K 深度的 decode 为 23.9 对 19.2 tok/s。详见 [MiniMax-M3.1 卡片](docs/models/minimax-m3_zh-cn.md)与[性能数据](docs/benchmarks_zh-cn.md#八张-a40-上的-minimax-m31-flash)。



## 配置文件（CLI + Server）

`TensorSharp.Cli` 与 `TensorSharp.Server.Host` 都可以通过 `--config` 从一个 JSON 文件读取参数，
以替代（或补充）冗长的命令行：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/server-basic.json
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll       --config config/cli-basic.json
```

**命令行参数始终优先。** 命令行自己设置了某个单值参数时，文件中该参数的条目会在解析之前被丢弃：
它不会被展开，其中的 `${变量}` 不会被替换，其下载也永远不会发起——因此可以在多台机器上复用同一个
文件，只覆盖需要变化的部分（`--config config/server-basic.json --backend ggml_cpu`）。每个被覆盖的
参数在 stderr 上打印一行，例如 `[config] --mmproj is set on the command line, so the value from
'diffusiongemma-26b-a4b-q4.json' is ignored and the command-line value is used instead; its download
entry is skipped, so nothing is fetched for it.`。`--config` 可重复出现以叠加多个文件；后出现的文件中的
条目会以同样方式取代先前文件中的条目。可重复的参数——`--stop`、`--skills-dir`、`--skill`、`--lora`、
`--lora-scale`、`--lora-config`、`--image`、`--ref-image`、`--ref-video`、`--ref-audio` 与
`--ref-video-audio`——则保留文件中的值，并把命令行的值追加在后面；这些参数下的下载条目仍会执行。

键名与下文列出的长选项名相同（可带或不带前缀 `--`）。允许注释（`//`、`/* */`）与尾随逗号。
`variables`（别名 `vars`）与 `$schema` 是保留键，不是参数。已移除的参数作为键同样会被拒绝，
与命令行上一致。只有另一个宿主认识的键在这里不做检查：服务端会拒绝未知参数，而 CLI 会
静默忽略（例如 CLI 读取带有仅服务端可用的 `port` 的文件时，会直接丢掉它）。惩罚窗口在两个宿主上都叫
`repeat-last-n`，因此这个键对两者都生效。

| JSON 值 | 展开为 | 示例 |
|---|---|---|
| 字符串 / 数字 | `--key value` | `"max-tokens": 4096` → `--max-tokens 4096` |
| `true` | 裸开关 `--key` | `"continuous-batching": true` → `--continuous-batching` |
| `false` / `null` | 什么都不加（要关闭请用取反键，如 `"no-continuous-batching": true`） | |
| 数组 | 重复的标志 | `"stop": ["</s>", "<\|eot\|>"]` → `--stop </s> --stop <\|eot\|>` |
| 对象 | 可下载文件（见下） | `{ "path": "...", "urls": ["..."] }` |

`lora-scale` 与 `lora-config` 是数组规则的例外：它们各自绑定到前面那一个 `--lora`，因此写成
数组会被拒绝（请改为在每个插件的 `.json` 里写各自的 `"scale"`）。

**变量。** 在 `"variables"` 中定义一次共享值，用 `${name}` 在任意字符串值中引用，也可以用
`${name:-fallback}` 为可选值给出默认值。未定义的 `${name}` 会回退到同名环境变量（值为空的
环境变量视为未设置），变量之间也可以互相引用；出现循环引用、或引用了未定义且没有默认值的名字，
都是配置错误。可以定义任意多个根路径——位于不同目录的模型各用一个。

```json
{
  "variables": { "modelRoot": "${TENSORSHARP_MODELS:-../models}" },
  "backend": "ggml_cuda",
  "model": "${modelRoot}/Qwen3.5-9B-Q8_0.gguf",
  "mmproj": "${modelRoot}/Qwen3.5-mmproj-F16.gguf"
}
```

请用这种写法，而不要写成 `C:/models`：带盘符的路径在 Linux 与 macOS 上不算绝对路径，会被当作
相对路径。相对路径如何解析取决于它出现的位置：写在下载条目的 `path`（见下）里时按配置文件所在
目录解析；普通字符串参数（如上面的 `"model"`）会原样交给宿主，按工作目录解析。希望文件相对配置
文件存放时请使用下载对象写法。两种写法都可以用 `TENSORSHARP_MODELS` 环境变量改到别处，因此同一个
文件在各操作系统上都无需修改。

**自动下载。** 任何文件参数都可以写成带本地 `path` 与一个或多个 `urls`（或单个 `url`）的对象，
而非普通字符串。相对的 `path` 按配置文件所在目录解析。若 `path` 不存在，则从第一个可用 URL 下载
（镜像按顺序尝试），保存到该路径，之后每次运行复用；下载进度打印到 stderr。可选的 `sha256`
用于校验刚下载的文件；已存在的文件直接使用，不做哈希校验。命令行（或后出现的 `--config` 文件）也设置了
同一参数的下载条目，会在解析之前被丢弃，因此不会为它下载任何东西——在命令行上传 `--mmproj none`
即可跳过配置中投影器的下载。

```json
{
  "backend": "ggml_cuda",
  "model": {
    "path": "${TENSORSHARP_MODELS:-../models}/Qwen3.5-9B-Q8_0.gguf",
    "urls": [ "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q8_0.gguf" ],
    "sha256": "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"
  }
}
```

开箱即用的示例见 [`config/`](config/)（`cli-basic.json`、`server-basic.json`、`variables.json`、
`auto-download.json`、`qwen-image-2.1.json`、`qwen-image-2.1-turbo.json`）——每个都使用真实、公开、无需授权的 URL，
因此在全新机器上也能直接运行。该目录还提供聊天模型（`gemma-4-*`、`qwen3.5-9b-*`、`qwen3.6-*`、
`gpt-oss-20b`）、智能体托管（`agent-*`）、嵌入服务（`embedding-*`）、DiffusionGemma 与 Jev
（`diffusiongemma-*`、`jev-diffusiongemma-q4`）以及视频（`minimax-h3-*`、`wan-video-*`）的预设，
[`config/lora/`](config/lora/) 中则有十六个 Qwen-Image-2.1 LoRA 插件、两个 MiniMax-H3 Turbo 插件和三个 MiniMax-H3-Image 插件。完整说明见
[`config/README.md`](config/README.md)。

## 控制台应用

不带任何参数运行 `TensorSharp.Cli` 会打印完整的参数参考——逐项列出说明、默认值、
取值范围与示例——并在日志与模型机制启动之前退出；`--help`（以及 `-h`、`-?`、`/?`）
效果相同。

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --help
```

```bash
# 文本推理
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --output result.txt \
    --max-tokens 200 --backend ggml_metal

# Windows/Linux + NVIDIA GPU 文本推理
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --output result.txt \
    --max-tokens 200 --backend ggml_cuda

# 交互式逐轮对话（REPL），支持 KV 缓存复用与斜杠命令
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal --interactive
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal -i \
    --system "你是一名简洁的助手。" --temperature 0.7 --top-p 0.9 --think

# 图像推理（Gemma 4，Qwen 3.5-family）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --image photo.png --backend ggml_metal

# 视频推理（Gemma 4）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --video clip.mp4 --backend ggml_metal

# 音频推理（Gemma 4）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --audio speech.wav --backend ggml_metal

# 语音输出（LFM3-Omni 加载其 mmproj，Sophon-Realtime 加载其 ear；见下文“语音输出”）。
# --tts 用 GGUF 的 "tts" 模板朗读 --prompt（与 llama-tts 相同）并写入 --output；
# --speech-out 让对话回复也说出来（--speech-mode interleaved|audio、--voice female|male、
# --language、--seed、--speech-temperature）。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model LFM3-Omni-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf \
    --backend ggml_metal --tts --prompt "你好，很高兴认识你。" --voice male --language zh --output hello.wav
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model LFM3-Omni-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf \
    --backend ggml_metal --input question.txt --speech-out reply.wav --speech-mode interleaved --voice female
# 用语音回答一个语音提问：不带 --input 时，音频就是用户说的话。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/sophon-realtime-4b-flash.json \
    --audio question.wav --speech-out reply.wav

# PDF 文档输入：文字型 PDF 会提取文本层并内联进提示词；扫描型 PDF 会转成页面
# 图像，需要视觉模型（--mmproj 或内置视觉编码器）。--input 提供针对文档的指令。
echo "Summarize the key findings of this paper." > question.txt
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --pdf paper.pdf --input question.txt \
    --max-tokens 300 --backend ggml_metal

# DiffusionGemma 文本扩散生成
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <diffusion-gemma.gguf> --input prompt.txt --backend ggml_metal \
    --max-tokens 256 --diffusion-steps 48 --diffusion-seed 0

# Qwen-Image-2.1：不带 --image 时生成图像，带 --image 时编辑图像（重复 --image
# 可传入多张参考图）。该配置会自动下载 DiT、专用 2.1 VAE 以及 Qwen3-VL-8B 文本编码器
# 与 mmproj。默认：2048x2048、40 步 Euler、CFG 1；出草图可用 --width 1024 --height 1024。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" --output generated.png
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json --image generated.png \
    --prompt "Change the blue vase to a red vase. Preserve the cat, lighting and composition." --output edited.png

# MiniMax-H3-Image：不带 --image 时生成图像（默认 2048x2048、6 步）；带 --image 时用最多 16 张参考图
# 编辑，提示词按命令行顺序称它们为 <Picture 1>、<Picture 2>……。见 docs/models/minimax-h3-image_zh-cn.md#图像编辑。
# 该配置使用 bf16 DiT；minimax-h3-image-q8.json、-q5km.json 与 -q4km.json 换成量化 DiT，分别适用于
# 46-48 GB、20-24 GB 与 20 GB 显卡（见 docs/models/minimax-h3-image_zh-cn.md#量化版本）。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-image.json \
    --image cabin.png --image mug.png --width 2048 --height 2048 --diffusion-seed 7 \
    --prompt "Put the black mug from <Picture 2> on the table in front of the cabin in <Picture 1>." --output mug.png

# Qwen-Image-2.1-Turbo：蒸馏为 8 步的版本，VAE、文本编码器与 mmproj 相同。配置文件声明了
# 检查点（--qwen-image-variant turbo），因此按 Turbo 公布的 8 步调度、CFG 1 采样。
# 见 docs/models/qwenimage21_zh-cn.md#qwen-image-21-turbo。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1-turbo.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" \
    --width 1024 --height 1024 --output turbo-checkpoint.png

# 带 LoRA 插件的 Qwen-Image-2.1。config/lora/ 中是现成的插件，首次使用时自动下载权重；
# 步数蒸馏插件还会带上自己的采样配方（这里是 6 步、CFG 1）。见下文“Qwen-Image-2.1 LoRA 插件”。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora config/lora/qwen-image-2.1-viggle-turbo.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" \
    --width 1024 --height 1024 --output turbo.png

# MiniMax-H3 带声音的视频生成（提示词 -> H.264 MP4，外加一个 32 kHz 立体声 .wav
# 旁挂文件）。一个扩散 Transformer 在同一条 token 序列上对打包好的“视频+音频”
# 潜变量一起去噪，因此音轨是模型输出本身，而不是事后配上去的。Qwen3-VL-32B 文本
# 编码器、视频 VAE 与音频 VAE 会在 DiT GGUF 旁解析（或用 --video-text-encoder /
# --video-vae / --audio-vae 指定）。H3 是 CFG 蒸馏模型：必须 `--cfg 1.0`，默认 20
# 步；像这里这样减少基础步数是更快的预览，会损失一些质量，专为 8 或 4 步蒸馏的调度
# 是下面的 Turbo 插件。详见下文“音视频生成（MiniMax-H3）”与
# docs/models/minimax-h3_zh-cn.md。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <minimax_h3_fl2va_pruned-Q4_K.gguf> \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox.mp4 \
    --width 640 --height 384 --video-frames 22 --diffusion-steps 8 --cfg 1.0 \
    --backend ggml_cuda

# MiniMax-H3 的条件输入：在 fl2va 检查点上 --image 就是第一帧，--end-image 钉住末
# 帧；在 ref2va 检查点上，同一张图片是用于全新场景的身份参考（--ref-image，最多
# 九个，另有 --ref-video / --ref-video-audio / --ref-audio）。含义不明确时用
# --video-mode t2v|i2v|fl2v|ref 显式声明。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <minimax_h3_fl2va_pruned-Q4_K.gguf> \
    --image start.png --end-image end.png --video-mode fl2v \
    --prompt "a slow cinematic push-in" --output morph.mp4 \
    --width 640 --height 384 --video-frames 22 --diffusion-steps 8 --cfg 1.0 \
    --backend ggml_cuda

# 同一件事也可以交给唯一的 MiniMax-H3 配置文件，首次运行会下载两个去噪器、
# 共享网络与分词器。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox.mp4

# MiniMax-H3 Turbo：LightX2V 为 fl2va 检查点做的步数蒸馏插件，首次使用时下载 1.38 GB
# 权重，按自己锁定的调度只跑 8 步（4 步文件为 4 步），因此不要设置 --diffusion-steps、
# --flow-shift 与 --sampler。见下文“MiniMax-H3 Turbo 插件”。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-8step.json \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox-turbo.mp4

# Wan 视频生成，仅视频（提示词 -> H.264 MP4）。UMT5-XXL 文本编码器 GGUF 与视频 VAE
# 伴随文件会在 DiT GGUF 旁解析（或用 --video-text-encoder / --video-vae 指定）。
# Wan 2.1 T2V、Wan 2.2 TI2V-5B 与 Wan 2.2 A14B（两个专家）都会自动识别；
# 步数蒸馏（Turbo / Lightning / FastWan）检查点同样自动识别——同一段视频只需
# 4 次 DiT 前向而不是 100 次。详见下文“视频生成（Wan）”与 docs/models/wan_zh-cn.md。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <Wan2.2-TI2V-5B.gguf> \
    --prompt "a lovely cat walking through a garden" --output cat.mp4 \
    --width 832 --height 480 --video-frames 49 --backend ggml_cuda \
    --diffusion-seed 7

# Wan 2.2 图生视频：--image 提供首帧，提示词控制运动、镜头与场景变化
# （TI2V-5B 或 I2V-A14B 检查点）。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <Wan2.2-TI2V-5B.gguf> \
    --prompt "the cat runs toward the camera, cinematic tracking shot" \
    --image first_frame.png --output cat_run.mp4 --backend ggml_cuda

# 思维链 / 推理模式
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal --think

# 工具调用
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal \
    --tools tools.json

# Agent Skills（智能体技能）：注册一个技能目录，并为本次运行选中其中一个。前期只有
# 每个技能的一行描述会占用上下文——SKILL.md 正文与所需的参考文件由模型通过内置的
# skills_list / skills_read 工具按需自取，而这两个工具由 TensorSharp 在进程内应答。
# --list-skills 打印注册表（名称、描述、文件、告警）后退出。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal \
    --skills-dir ~/skills --skill pdf

# 使用采样参数
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal \
    --temperature 0.7 --top-p 0.9 --top-k 40 --repeat-penalty 1.2 --seed 42

# DSpark 块级投机解码（DeepSeek V4.1，每个后端）：--model 指向第一个分片，--draft-model 指向
# deepseek41-dspark（或 1017 的 dflash）草稿器 GGUF。每个输出 token 仍然取自主干的某一行，
# 因此贪心运行逐字节不变、带采样的运行同分布——下面的 --temperature 0 只是为了让对比完全一致。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf> \
    --backend ggml_cuda --layer-split 2 --draft-model <dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf> \
    --input prompt.txt --max-tokens 200 --temperature 0

# 批处理（JSONL）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input-jsonl requests.jsonl \
    --output results.txt --backend ggml_metal

# 多轮对话模拟（含 KV 缓存复用，模拟 Web UI 行为）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --multi-turn-jsonl chat.jsonl \
    --backend ggml_metal --max-tokens 200

# 吞吐基准测试：N 次最优运行的 prefill 和 decode 计时
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal \
    --benchmark --bench-prefill 256 --bench-decode 128 --bench-runs 3

# KV 缓存复用基准：在多轮对话中比较启用与禁用缓存的 prefill 时延
# （以一个 8 轮的对话为例，对比有缓存与强制重置的 prefill 延迟差异）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal \
    --bench-kvcache --bench-kv-turns 4 --max-tokens 64

# 仅查看渲染后的 prompt 和分词结果（不运行推理）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --dump-prompt

# 对目录下每个 *.gguf 文件，对比硬编码回退模板与 GGUF 内置 Jinja2 模板
# （在适配新架构时尤其有用）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --test-templates ~/models

# 张量并行：在单个进程内把模型切分到 2 张 GPU 上
# （--backend cuda、ggml_cuda 或 ggml_vulkan）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend cuda --tp 2

# 分布式张量并行：2 节点 × 每节点 2 GPU（共 4 GPU）
# 节点 0：
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 0 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"
# 节点 1：
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 1 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"
```

**命令行参数：**

下列参数不区分大小写，也接受 `--option=value` 形式，与服务端一致（带了值的开关、或后面没有值的取值参数
属于配置错误）。CLI 仍会忽略它不认识的参数，因此请准确复制参数名。

| 参数 | 说明 |
|---|---|
| `--model <path>` | 模型检查点路径（必填）。分片 GGUF 指向第一片。Qwen4 BF16 或 ModelOpt NVFP4 Safetensors 指向本地快照目录、索引文件或索引内的分片。详见 [Qwen4 用法](docs/models/qwen4_zh-cn.md#hugging-face-safetensors)。 |
| `--input <path>` | 包含用户提示词的文本文件 |
| `--input-jsonl <path>` | JSONL 批量请求文件（每行一个 JSON） |
| `--multi-turn-jsonl <path>` | 用于多轮对话模拟（含 KV 缓存复用）的 JSONL 文件 |
| `--output <path>` | 将生成文本写入该文件 |
| `--image <path>` | 用于视觉推理的图像文件 |
| `--video <path>` | 用于视频推理的视频文件 |
| `--audio <path>` | 音频文件（WAV、MP3、OGG）用于音频推理 |
| `--pdf <path>` | PDF 文档输入（单次推理模式）。文字型 PDF 会提取并内联完整文本层（页数上限由 `TS_PDF_MAX_PAGES` 控制）；扫描型 PDF 会栅格化为页面图像，并需要视觉模型（`--mmproj` 或内置视觉编码器）。`--input` 文本作为针对文档的指令。 |
| `--mmproj <path\|none>` | 多模态投影器路径：mmproj GGUF；对 Gemma 4 家族也可以是保存视觉塔的 HuggingFace `.safetensors` 分片，用于没有发布 mmproj 的检查点（DiffusionGemma 的 `model-00011-of-00011.safetensors`）。safetensors 分片只提供图像输入。`none`（不区分大小写）不加载投影器，也跳过下面的查找，与服务端一致。未传 `--mmproj` 时，CLI 只在给出 `--image`、`--audio` 或 `--video` 时才到模型旁边查找配套投影器（视频既需要视觉投影器，也需要音频投影器），按各架构自己的文件名：Gemma 4 为 `gemma-4-mmproj-F16.gguf`；Qwen 3.5 系列为 `Qwen3.5-mmproj-F16.gguf`，Bonsai2 为 `Ternary-Bonsai-2-27B-mmproj-BF16.gguf` / `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`；Muse-Glimmer 为 `*mmproj*Muse*Glimmer*.gguf`；GLM-5.x、Mistral 5 与 Qwen 3.8 Flash Next 为 `*mmproj*.gguf`；Mistral 3 为 `mistral3-mmproj.gguf` 或 `*mmproj*istral*.gguf`；Nemotron-H 为 `*Nemotron*mmproj*.gguf` 或 `*mmproj*Nemotron*.gguf`；DeepSeek V4.1 为 `deepseek41.vision.gguf`。Gemma 4 的 `.safetensors` 视觉分片从不自动识别。 |
| `--chat-template-file <path>` | 用 Jinja 聊天模板替换 GGUF 的 `tokenizer.chat_template`，与 llama.cpp 的 `--chat-template-file` 相同：用于模型仓库里修正过的 `chat_template.jinja`，或没有模板的 GGUF。在模型加载前读取并解析；文件不存在、为空或无法解析属于配置错误（退出码 1）。对 TensorSharp 平时用自带渲染器的模型族（GPT-OSS、DeepSeek V4.1、MiniMax-M3、GLM-5.2/5.3、Nemotron-H、Hunyuan Dense、Mistral 3、Mistral 5）同样生效。只有模板文本改变：输出解析器、工具调用格式和 BOS 处理仍沿用该模型族的。 |
| `--max-tokens <N>` | 最大生成 token 数。默认：无上限：生成直到模型自己结束或上下文窗口写满，也不设思考预算（`--test`、`--bench-kvcache`、`--multi-turn-test` 与 DiffusionGemma 的块数仍用 100） |
| `--backend <type>` | 计算后端：`cpu`、`cuda`、`mlx`、`ggml_cpu`、`ggml_metal`、`ggml_cuda` 或 `ggml_vulkan`。默认：**自动**，与服务端规则相同（[自动选择后端](#自动选择后端)）：macOS 上为 `ggml_metal`；其他平台在构建带 CUDA 且驱动报告可用的 CUDA 设备时为 `ggml_cuda`，否则为 `ggml_cpu`。启动日志写明所选后端及原因（`Backend: ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)`）。 |
| `--gpu-device <N>` | `ggml_vulkan` 后端使用的 Vulkan 设备索引，用于多 GPU 主机（例如同时装有 Intel 集成显卡和 NVIDIA 独立显卡的机器）。默认使用设备 0；可用 `--list-gpus` 查看索引。也可通过环境变量 `TS_GGML_VULKAN_DEVICE` 设置。 |
| `--list-gpus` | 列出 ggml-vulkan 可见的 Vulkan 设备（索引 + 显卡名称）后退出 |
| `--n-cpu-moe <N>` / `-ncmoe <N>` | 把前 N 层的路由 MoE 权重留在系统内存里并在 CPU 上做乘法；注意力、norm、路由器与始终活跃的共享专家仍留在加速器上（等价于 llama.cpp 的 `--n-cpu-moe`）。正是它让 35B-A3B 这类 MoE 能与长上下文 KV 缓存一起塞进 12–16 GB 的显卡。传 `all` 表示所有层。默认：所有架构（含 DeepSeek V4.1 与 GLM 5.x）都是 0 —— 装不下的模型会在加载时被拒绝并告知需要卸载多少层，而不会被悄悄卸载（环境变量 `TS_N_CPU_MOE`）。详见[混合专家 CPU 卸载](#混合专家-cpu-卸载--n-cpu-moe)。 |
| `--cpu-moe` / `-cmoe` | `--n-cpu-moe all` 的简写。默认：关闭（环境变量 `TS_CPU_MOE`）。 |
| `--cpu-moe-threads <N>` | 主机侧专家矩阵乘的工作线程数。默认：在核数多于 8 的主机上取本进程实际可用 CPU 并行度（`hardware_concurrency`，再受调度亲和性掩码与 cgroup CPU 配额约束）的**一半**，且**上限为 64**；3 到 8 个时取「全部减一」；2 个及以下取 1。GLM-5.x 的原生 ggml 执行器（`glm-dsa`）在开启 `--n-cpu-moe` / `--cpu-moe` 后使用全部可用 CPU（在无 GPU 的运行中也是如此）。另一半并非浪费——加速器提交线程，以及 `TensorSharp.Server.Host` 里的 Kestrel 与调度器，同样需要可被调度，而 .NET 自己的线程池是按机器 CPU 数而不是 cgroup 配额来定的。把它设到接近配额是悬崖而不是缓坡：在 95 CPU 配额下，托管的 26B MoE 在 64 线程时实测 20.7 tok/s，71 线程时只剩 8.2。独占机器上可以调高（环境变量 `TS_CPU_MOE_THREADS`）。 |

**后端支持。** MoE CPU 卸载在 GGML 后端（`ggml_cuda`、`ggml_vulkan`、`ggml_metal`、`ggml_cpu`）上
对所有 MoE 架构实现；Direct CUDA 的 `cuda` 后端从自己的堆叠专家
设备缓冲提供专家。在未实现的组合上请求卸载会打印 `[moe-offload] WARNING` 并照常运行、不节省显存，
而不是悄悄失效。在 gemma-4-26B-A4B 上实测（`--cpu-moe`，峰值显存）：`ggml_cuda` 15244 → 5756 MiB；
`cuda` 14261 → 14253 MiB（无效果，会打印警告）。

| 参数 | 说明 |
|---|---|
| `--max-context <N>` | 要分配的上下文窗口（token 数），覆盖 GGUF 自报的长度：即 `MAX_CONTEXT` 的命令行写法（相当于 llama.cpp 的 `--ctx-size`），同时给出时以本参数为准。设了它就是**硬上限**：缓存加一个提示词步骤装得下就照办，装不下就带着具体数字拒绝加载；提示词长到没有空间留给回复时报配置错误。默认：自报长度只作**上界**，权重加载后限制到设备装得下的大小（见下文 `MAX_CONTEXT`）。取值不是正整数 token 数时报配置错误。 |
| `--kv-cache-dtype <type>` | KV 缓存精度：`f32`、`f16`、`q8_0` 或 `q4_0`（默认：自动——由后端 / 模型决定；环境变量 `KV_CACHE_DTYPE`）。量化 / 半精度 KV 缓存以微小数值漂移换取内存节省；`q4_0`（约 0.56 字节/元素，约为 f32 的 1/7）是最激进的档位，面向 KV 缓存占主导内存的超长（128K–256K）上下文。块量化缓存（`q8_0`/`q4_0`）在 GGML 后端走其 flash 路径，包含 Qwen4 的 QSA 层（随附的 [Qwen4 配置](config/README.md)使用 `f16`）；在 `--backend cuda` 上，共享解码运行时上的每个模型族（Qwen 3.5/3.6/3.8、Mistral 3、Hunyuan Dense）的 `q8_0` 由 CUDA 执行器自己的 flash 内核运行（decode、验证窗口与 prompt 分块读取的字节约为 `f16` 的一半；这些内核不接的路径会警告一次并走通用注意力；LFM3 的滑动窗口层的 band 与环形缓存路径在那里只接 F16 缓存，因此它的 `q8_0` 不走整图前向），而 `q4_0` 会让模型在那里不走整图前向（Qwen3.8 Flash Next 只能以整图运行，因此用 `q4_0`，或在带 QSA 层时用 `q8_0`，它的第一步就会失败：请为它保持 `f16`）；DeepSeek V4.1 会在加载时拒绝它们（它的缓存在每个后端上都是 F16），显式的 `f32` 按 F16 运行并打印提示。 |
| `--prompt-attention <path>` | `--backend cuda`（CUDA 执行器）上 prompt 分块注意力的算术。默认：能运行处为 `int8`，其他情况为 `f16`。`int8` 的 Q K^T 用 INT8 张量核心、P V 用 E4M3 张量核心，适用于 256 宽的注意力头、F16 缓存与至少 1,024 个键的窗口，需 `sm_120a` / `sm_121a` 构建；其他情况（其他 GPU、`q8_0` 缓存、其他头宽）默认静默改用 `f16`，只有显式的 `--prompt-attention int8` 会警告一次。`f16` 运行 16 位分段累加的 prompt 内核，与 issue #383 之前的默认逐位一致：需要保持之前的数值时选它。`f32acc` 让张量核心的每个乘积都以 F32 累加（在工作站与数据中心 GPU 上比 `f16` 快，在 GeForce 卡上更慢，首次使用时会报告）。`int8` 与 `f32acc` 未通过 issue #376 在少数长代码窗口上的长上下文质量门槛（散文与检索不受影响）；`int8` 由维护者决定设为默认。decode 行、验证窗口与草稿始终使用 16 位内核。环境变量：`TS_PROMPT_ATTENTION`（命令行参数优先）。 |
| `--diffusion-products <p>` | `--backend ggml_cuda` 与 `ggml_metal`（需 M5 级 GPU）上扩散模型（MiniMax-H3-Image、MiniMax-H3 视频、Qwen-Image 2.1）宽权重矩阵乘的算术：`bf16`（默认：按原样，BF16 与 Q4_K 走 cuBLAS BF16）、`int8`（DiT 的投影以旋转 INT8 乘积运行，即 ComfyUI `*_int8_convrot` 文件与 stable-diffusion.cpp `--linear-type i8` 的 ConvRot 形式：每个权重先经分块 Hadamard 矩阵旋转（每块 256 个输入），再按行舍入为 8 位，只在模型加载时做一次，并取代原存储权重驻留在设备上；每个 token 在相乘时以同样方式旋转并舍入，在 int8 Tensor Core 上运行，Metal 上则走 GPU 的张量 API：更快，但会改变图像）或 `int8-all`（`int8` 再加上 VAE 解码器的 F16 投影，仅 `ggml_cuda`）。其他后端按原样运行（会给出警告）。配置键 `diffusion-products`；设置 `TS_DIFFUSION_PRODUCTS`。取代 `TS_H3_INT8_MATMUL`（`1` 即 `int8`，`all` 即 `int8-all`），两个主机现在都会拒绝该旧变量。 |
| `--nvfp4-prompt-activations <a>` | NVFP4 模型的权重矩阵乘如何量化 prompt 行的激活（行数多于 8 位 matvec 所接；decode 行默认使用 8 位激活）：`fp4`（默认，与 llama.cpp 相同：激活舍入为 NVFP4，矩阵乘在块缩放 FP4 Tensor Core 上以 W4A4 运行）或 `q8`（W4A8：激活按每 32 个值舍入为 8 位，与默认 decode 精度相同）。只在具备 FP4 Tensor Core 的 GPU（CC 12.x：`sm_120` / `sm_121`）上生效。在 `--backend ggml_cuda` 上，它作用于共享解码运行时上的模型族（包括 LFM3、Qwen 3.5-3.8 与 Mistral 3）：其每个 NVFP4 矩阵乘向 ggml-cuda 请求 q8 路径，每个 MXFP4 矩阵乘（gpt-oss）亦然（否则 ggml-cuda 在那里同样以 MXFP4 激活按 W4A4 运行）；若设置了 ggml 自己的 `GGML_CUDA_MMQ_PREC`，它仍会对整个进程覆盖这一选择。在 `--backend cuda` 上，它作用于每个模型族：prompt 行走 TensorSharp 的 int8 Tensor Core W4A8 GEMM。其他情况（其他 GPU、其他后端、`ggml_cuda` 上的其他模型族）下，`q8` 会在加载时打印一行说明它不起作用：那里的 prompt 行已使用 8 位激活，或使用 ggml 的默认。在 RTX PRO 4500 Blackwell 上实测（wikitext-2 test，32 段 1024 token）：`q8` 把 LFM3-1.7B NVFP4 的困惑度从 21.7 降到 20.7，把 Qwen3.8-27B NVFP4 的从 6.56 降到 6.44，与 llama.cpp 自己的 q8 路径一致；代价是 `--backend cuda` 上 512 token 的 prompt 分别慢 24% 与 63%（每秒 23.4k 与 2.2k token），[Qwen4 批量解码选项](docs/models/qwen4_zh-cn.md#hugging-face-safetensors)也读取此设置。每个模型在加载时读取该选择。没有环境变量。 |
| `--prompt-products <f16\|int8>` | `--backend ggml_metal` 上 prompt 分块与量化权重相乘时的算术。`int8` 把参与相乘的行舍入为 8 位，每 32 个输入一个缩放系数：M5 级 GPU 的神经加速器计算 INT8 乘积的速度是半精度的两倍。`f16` 则保持浮点。默认：由模型族决定，Mistral 5、Qwen 4（架构 `qwen4exp`）与 Sophon-Realtime v2 的 thinker 为 `int8`，实测其 prompt 的质量没有下降（[Mistral 5](docs/models/mistral5_zh-cn.md#速度)、[Qwen 4](docs/models/qwen4_zh-cn.md#m5-级-mac-上的速度ggml_metal)）；其他模型族为 `f16`。它作用于超过 16 行的 prompt 分块，适用的权重为 Q4_K、Q5_K 与 IQ4_XS、不少于 400 万个权重的 Q8_0 矩阵（分块不少于 512 行时），以及 1 至 3 位、使用平方 ReLU 的路由专家（Mistral 5）。回复、验证窗口与草稿从不舍入；没有神经加速器的 GPU 上也不舍入。在其他后端上不起作用，给出该参数时加载过程会打印一行说明（`ggml_cuda` 与 `ggml_cpu` 本来就把量化乘积的行舍入为 8 位）。未知值会在启动时被拒绝。配置键 `prompt-products`；没有环境变量。 |
| `--tp <N>` | 张量并行度，仅切分层内权重；默认 `1`。需要架构与 GPU 后端支持。与 `--layer-split P` 一起使用时，在声明支持的架构上选择混合放置（P 个整层阶段，每个阶段 N 张 GPU，仅限单进程）；不支持的请求在启动时失败。环境变量：`TENSORSHARP_TP_DEGREE`。 |
| `--layer-split <N>` | 按层切分使用的本地 GPU 数；完整层放在不同设备。支持的架构可配合 `--tp-node-id`、`--tp-peers` 跨节点运行；与大于 1 的 `--tp T` 一起使用时选择混合放置（仅限单进程）。详见[多节点推理](docs/multi-node-inference.md)。环境变量：`TENSORSHARP_LAYER_SPLIT_DEGREE`。 |
| `--tp-node-id <N>` | 多节点分布式张量并行中本节点的 0 起始编号。必须与 `--tp-peers` 一起使用。 |
| `--tp-peers <list>` | 集群中所有节点的 `host:port` 列表（逗号分隔，例如 `192.168.1.10:9500,192.168.1.11:9500`）。所有节点必须使用完全相同的列表。必须与 `--tp-node-id` 一起使用。 |
| `--interactive` / `-i` / `--chat` | 进入交互式 REPL 聊天会话（逐轮输入/输出），支持 KV 缓存复用、斜杠命令、运行时热切换 模型/后端/投影器、文件附件（图像、音频、视频、文本）以及实时调整采样参数。完整命令列表见下文「**交互式 REPL 命令**」一节 |
| `--context-compaction <summarize\|drop>` | 交互式聊天：对话超出上下文窗口时的处理方式。`summarize`（默认）让模型为最早的几轮写一份交接摘要，prompt 用它代替这些轮次（最新的若干条用户请求在摘要旁保持原文）；后续轮次会复用这份摘要，只写一次。`drop` 像以前一样删除最早的完整轮次。摘要写不出来时会打印提示并回退到 `drop`；系统提示词已占满窗口、摘要放不下时则不写摘要。两种方式都保留系统提示词和最新的请求，`/save` 仍会写出全部轮次。`/compact` 可随时手动压缩。环境变量：`TS_CONTEXT_COMPACTION`。 |
| `--no-prefix-cache` | 关闭运行时的 Radix 前缀复用（等同于设置 `TS_SCHED_PREFIX_CACHE=0`），也不再在交互式会话启动时预热 system/工具提示词。Radix 缓存对普通的 CLI 生成默认开启，包括单次、交互式、JSONL 与技能/工具请求。CLI 的缓存只在内存里，每个新进程都从冷启动开始。它与用于预热计算内核的 `--warmup-runs` 无关。 |
| `--system <text>` | 用于初始化交互式会话的系统提示词（在 REPL 中可用 `/system` 覆盖） |
| `--system-file <path>` | 从 UTF-8 文本文件读取初始系统提示词（`--system` 的替代写法） |
| `--think` | 启用思维链/推理模式。GLM-5.2 / GLM-5.3（`glm-dsa`）按需开启：不加时它们的模板会把推理块立刻闭合（`<think></think>`），模型直接作答；加上后提示里会带上 `Reasoning Effort: Max`，并留下一个未闭合的 `<think>` 交给模型自己收尾。GLM-5.3-Flash（`glm5next`）始终思考，该参数不能关闭它的推理。Mistral 5 同样总是先推理，默认等级为 `high`，可用 `--reasoning-effort` 指定其他等级。GPT-OSS 也不论是否加这个参数都会先推理再作答：它的 Harmony 提示没有“关闭思考”的写法，CLI 把其中的 `Reasoning:` 行渲染为 `medium`。Nemotron-H Reasoning-128K 不加该参数时有时仍会推理并自己闭合推理块；CLI 把这段文本作为推理而不是答案打印，因此开头像推理的回复（"Okay, ..."）要等有了定论才打印：遇到 `</think>`、第一个完整的工具调用、回复结束，或最多 2,048 个字符之后（见 [Nemotron-H](docs/models/nemotron_zh-cn.md#12-输出解析器与聊天模板)）。REPL 里用 `/think on\|off` 切换。 |
| `--tools <path>` | 包含工具/函数定义的 JSON 文件。线格式因系列而异，解析器按架构选取——GLM 5.x 发出的是 XML（`<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`，每个参数一个元素，非纯字符串的值以 `tojson` 编码）而不是 JSON 主体，服务端会把它解析回常规的 OpenAI 工具调用字段，因此客户端看到的仍是标准形状。 |
| `--skills-dir <path>` | 扫描 Agent Skills 的目录（可以是装着若干 `SKILL.md` 的文件夹，也可以是单个技能目录）。可重复；按给出的顺序扫描，最深三层。不传时，先使用从工作目录向上直到 Git 仓库根目录之间所有已存在的 `.agents/skills` 目录（离得近的优先；不在仓库内时只检查工作目录），再加上二进制文件旁的 `skills` 目录（不存在则创建）。显式给出的目录会取代这些默认值，个人/全局技能目录永远不会被自动加载。传入的路径不存在会在启动时报错并点名该参数。环境变量：`TS_SKILLS_DIR`（以路径分隔符分隔的列表）。 |
| `--skill <name>` | 为本次运行选中一个技能，名称取自其 `SKILL.md`（也就是它的目录名）。可重复。对支持工具调用的模型族，选中只会展示技能元数据并把内置技能工具的可达范围限定到该技能，**不会**把 `SKILL.md` 正文直接写入提示词。只有模型族或请求无法使用工具声明时（包括结构化输出请求），才会在预算允许时内联正文作为回退。 |
| `--list-skills` | 打印技能注册表——名称、描述、来源、随包文件、大小，以及任何加载告警或错误——然后退出。 |
| `--no-skills` | 彻底关闭 Agent Skills：不扫描、不注入提示词块、不提供工具。环境变量：`TS_NO_SKILLS`（非 `0` 即视为开启）。与 `--skills-dir`、`--skill`、`--skills-allow-exec` 或 `--skills-allow-network` 同时给出会被拒绝；与 `--config` 文件中的条目冲突时以命令行一方为准（见 `config/README.md`）。 |
| `--skills-no-discovery` | 不向模型展示未被选中的技能。不加时，所有已注册技能的名称与描述都会列出，好让模型自己发现你没想到要点名的那个；加上后，本次运行只看得到 `--skill` 选中的技能。 |
| `--mcp <id[,id...]>` | 启动内置 [MCP 目录（英文）](docs/mcp.md#the-built-in-catalog) 中的服务器，并把它们的工具以 `mcp__<server>__<tool>` 的名字提供给模型：`filesystem`, `git`, `fetch`, `computer`, `playwright`, `memory`, `time`, `wikipedia`, `arxiv`, `exa`, `context7`, `microsoft-learn`, `deepwiki`, `huggingface`, `grep-app`, `chrome-devtools`, `markitdown`, `youtube-transcript`, `excel`, `word`, `powerpoint`, `duckdb`, `chart`, `mermaid`, `yfinance`, `akshare`, `coingecko`, `image-generation`, `image-editing`, `ffmpeg`, `calculator`, `weather`, `sequential-thinking`。可重复；也可以写你自己添加的服务器的 id（保存在 `~/.tensorsharp/mcp-servers.json`）。本地服务器通过 `npx`（Node.js）或 `uvx`（uv）以固定版本运行，会在 `PATH` 以及安装程序常用的目录（`~/.local/bin`、Homebrew 等）中查找；`filesystem` 和 `git` 只能访问工作目录；`computer` 属于 TensorSharp 自身，[操作本机上的程序](docs/computer_use_zh-cn.md)。聊天中用 `/mcp on <id>` 和 `/mcp off <id>` 启动或停止服务器，用 `/mcp add`、`edit`、`show`、`remove`、`restore`、`import` 管理自己的服务器。环境变量：`TS_MCP`（逗号分隔）。 |
| `--mcp-config <file>` | 连接 JSON 文件中列出的 MCP 服务器（`mcpServers` 格式，见 [docs/mcp.md（英文）](docs/mcp.md)），可与 `--mcp` 同时使用；两者使用同一名字时报错。环境变量：`TS_MCP_CONFIG`。 |
| `--list-mcp` | 打印 MCP 目录和你自己的服务器——每个服务器的 id、用途、维护方、许可证、所需条件（`npx`、`uvx`、FFmpeg 等程序、可选的密钥）以及是否访问网络——然后退出。 |
| `--skills-allow-exec` | 允许模型通过 `skills_run` 运行选中技能自带的脚本。**默认关闭；开启后应把每个脚本都当作不受信任代码。**TensorSharp 仅调用已知解释器（`.py`、`.js`/`.mjs`、`.sh`、`.bash`），不经过 shell，并会清理环境、限制运行时间与输出、以只读方式挂载技能目录；工作目录是当前 Web/CLI 会话或 OpenAI/Ollama 请求的工作区（未开启代码执行时则是单次调用 scratch 目录）。默认的 `--skills-sandbox required` 会增加操作系统隔离，无法隔离时拒绝执行；除非另传 `--skills-allow-network`，否则网络仍被禁止。环境变量：`TS_SKILLS_ALLOW_EXEC`（非 `0` 即视为开启）。 |
| `--skills-max-rounds <n>` | 模型在必须作答前可以取用技能内容——或运行、查看并修正代码——的次数，范围 1-64（默认：`8`；开启 `--code-exec` 时为 `24`，因为写程序、运行它并按回溯修正它比读文件需要更多轮次；此处显式设定的值一律按原样使用）。每一轮都是一次完整生成，因此这一项限制的是那种反复把文件名叫错的模型所能造成的开销。预算用尽时会在对话里告知模型，让它用已读到的内容作答，并说明已经完成了哪些部分。环境变量：`TS_SKILLS_MAX_ROUNDS`。 |
| `--skills-sandbox <off\|preferred\|required>` | 对技能脚本要求多强的操作系统级隔离。`required`（默认）在没有安全沙箱的宿主机上拒绝运行；`preferred` 表示显式接受较弱隔离；`off` 只保留解释器、环境、时限与输出限制。macOS 使用 `sandbox-exec`；Linux 要求 `bwrap` 0.12.0 或更高版本（旧版存在已知的沙箱搭建阶段符号链接逃逸）。Windows Job Object 只能限制进程树，不能限制文件系统或网络，因此 `required` 会拒绝，必须显式选 `preferred` 才接受这种较弱隔离。环境变量：`TS_SKILLS_SANDBOX`。 |
| `--skills-allow-network` | 允许沙箱内的技能脚本联网；当前请求可达 `find-skills` 时，也启用原生 `skills_search` / `skills_inspect`，可写注册表还提供 `skills_install`。发现与安装本身不需要脚本执行权限。默认禁止。环境变量：`TS_SKILLS_ALLOW_NETWORK`。 |
| `--code-exec` | 向模型提供 `shell`、`read_file`、`write_file` 与 `apply_patch` 四个工具。`shell` 在操作系统沙箱中执行命令与测试，返回退出码与合并后的 stdout/stderr。参数：`command`（必填）、`workdir`（只对这一次调用生效）、`timeout_ms`，以及 `run_in_background`——后台作业的结果会给出一个日志文件名。文件操作使用专门的文件工具：`read_file`（`path`、`offset`、`limit`）显示文件的当前内容，行号渲染为 `   42 \| text`；再次读取未改动的文件时只会说明它未改动，而不重复内容。`write_file`（`path`、`content`）仅用于新建文件；修改已有文件一律使用 `apply_patch`，从单个文件的一行修改到跨多个文件的改动都是如此，它还能在一次原子调用中新建、删除和重命名文件。在它的 `patch` 参数中发送 `*** Begin Patch` / `*** End Patch` 信封，更新使用 `*** Update File:` 段与带锚点的 hunk。它也可以通过 `shell` 里的 `apply_patch` heredoc 调用，宿主会拦截它而不是当作命令执行。先读取相关文件内容，再发送最小的补丁；不要通过 shell 命令或 `write_file` 重写已有文件。补丁匹配遵循参考 V4A 应用器：先精确匹配，再忽略行尾空白，再忽略行首与行尾空白，仍不匹配则失败。四个工具在内部 Agent 轮次中共享同一工作区：Web/CLI 按聊天会话保留；每个 OpenAI Chat、OpenAI Responses 或 Ollama HTTP 请求则获得一个私有工作区，响应结束后删除。只有没有提供工作区的底层直接调用者才只会得到 `shell`。所有内置工具均由宿主进程内应答，不会交回 API 客户端。默认关闭。环境变量：`TS_CODE_EXEC`（非 `0` 即视为开启）。 |
| `--code-exec-allow-install` | 允许模型把 pip / npm 包装进当前 Web/CLI 会话或 HTTP 请求工作区，让后续命令与技能脚本在该工作区寿命内都能 import；需要 `--code-exec`。这项权限**不会**把套接字交给模型生成的命令。宿主会从识别到的安装命令中读出工具名与包名、完成校验，再用自己构造的参数向量代为安装：npm 禁止安装脚本（`--ignore-scripts`）；pip 只接受预编译 wheel（`--only-binary=:all:`），但在 macOS 上安装沙盒能约束写入并把网络限定在软件源，因此 pip 优先使用 wheel（`--prefer-binary`），并可构建没有 wheel 的纯 Python 包，此时所有编译器变量（`CC`、`CXX`、`LDSHARED`、`CARGO` 等）都指向 `false`；随后用 `true` 或 `false` 替换原安装命令，保留 `&&`、`\|\|`、管道和循环的语义。在 `pip install x && python y.py` 中，`y.py` 遵循命令的联网策略：默认离线，只有另行传入 `--code-exec-allow-network` 才可不受限地访问主机网络。会改变软件源的参数（如 `--index-url`、`-i`、`--find-links`、`--registry`）、URL 依赖以及宿主无法代为执行的安装器（`uv`、`poetry`、`gem`、`cargo`、`go`）都会被拒绝；`-r requirements.txt` 会逐行读取并校验。环境变量：`TS_CODE_EXEC_ALLOW_INSTALL`。 |
| `--code-exec-allow-network` | 给予每一条模型生成的命令不受限的宿主 IP 网络访问；生成的代码可以解析 DNS、抓取 URL、跟随重定向、调用远程 API、访问局域网/回环服务并打开 IP 监听套接字。**默认关闭**，且需要 `--code-exec`。macOS 与 Linux 上的写入及主目录读取约束仍保持生效。Linux 还通过 PID 命名空间约束后代进程；macOS 子进程会继承 Seatbelt，普通进程组也会被清理，但主动脱离进程组的子进程可能在请求结束后继续运行，每次工具结果都会明确报告这一限制。macOS 仍拒绝常见的 `/private/tmp/com.apple.launchd*` 路径套接字（但保留系统运行时所需的 Mach lookup 与 DNS 必需的精确 mDNSResponder 路径套接字），Linux 仍隐藏常见的 `/run` 端点，但本地 Unix IPC 并非完整隔离边界：macOS 为兼容性保留共享临时目录内的 Unix IPC，Linux 的宿主网络命名空间可能暴露抽象套接字以及 `/run` 之外的路径名套接字。其他宿主可读文件及 IP 服务因而可能被访问并外传；远程提示词注入与不可信下载也是额外风险。只有不含凭据的宿主 HTTP/SOCKS 代理设置会在此模式下传入。宿主会把不超过 16 MiB 的自定义 CA 包只读取一次，并仅将验证过的公开证书复制到每会话只读快照，因此源路径及其相邻数据不会暴露；认证代理需使用宿主侧无凭据转发器。包名与安装域名允许列表只约束宿主识别并代办的安装；不受限的生成代码仍可直接抓取或执行制品。它与装包权限、以及控制技能脚本与原生技能发现的 `--skills-allow-network` 相互独立。Windows 仍须传入 `--code-exec-unconfined`。环境变量：`TS_CODE_EXEC_ALLOW_NETWORK`（非 `0` 即视为开启）。 |
| `--code-exec-packages <list>` | 把安装限制在这些包名之内，逗号分隔；其余一律拒绝，并告诉模型允许哪些名字（默认：留空，即不限包名——且无论如何单次安装最多 16 个包）。匹配的是去掉版本后的裸名字，因此模型钉住的版本（`numpy==2.1.0`）仍然匹配名单里的 `numpy`。工具接口变成 shell 时它曾被退休，因为模型自己敲 `pip install` 时，可以用包名白名单看不见的方式写出同一个请求；如今它回来了，因为安装重新由**宿主**执行：宿主是把包名从模型的命令里读出来，而不是去运行那条命令，安装器的参数向量由宿主自己拼出，所以无论请求写成 `pip`、`pip3`、`python -m pip` 还是一个 requirements 文件，这份名单都同样生效。只有配合 `--code-exec-allow-install` 才有意义。启用 `--code-exec-allow-network` 后，该名单不是安全边界：生成代码可绕过宿主安装器，直接抓取或执行制品。 |
| `--code-exec-install-index <url>` | 让宿主代办的安装使用运维者指定的软件包索引，而不是安装器默认源；模型自己写出的 `--index-url` 仍会被拒绝。索引主机会自动加入安装出口允许列表；镜像若从另一个主机下载文件，还需把该主机列入 `--code-exec-install-domains`。需要 `--code-exec-allow-install`。默认：未设置。环境变量：`TS_CODE_EXEC_INSTALL_INDEX`。 |
| `--code-exec-install-domains <list>` | **宿主代为执行的装包操作**可以到达的主机，逗号分隔，可用精确名称或 `*.suffix` 通配（默认：`pypi.org,files.pythonhosted.org,registry.npmjs.org`；空值关闭钉选）。macOS Seatbelt 能把安装器钉在单个 loopback 端口上，因此它必须走一次性的 CONNECT 代理且只能访问这些主机；bubblewrap 无法钉住端口，Linux 则依赖宿主构造的参数向量、默认软件源与只装 wheel 的策略。传入 `--code-exec-allow-network` 后，普通生成命令获得的是不受限主机网络访问，不受此安装域名列表约束。环境变量：`TS_CODE_EXEC_INSTALL_DOMAINS`。 |
| `--code-exec-timeout <seconds>` | 单条命令被杀死前最多可运行的秒数（默认 `120`，而不是旧程序运行器的 30 秒，因为现在装包、跑构建、跑测试用的都是同一个 shell 命令）。单次调用可以用 `timeout_ms` 要求更短或更长，上限 10 分钟；超时的命令会被停掉，但它在此之前打印的一切仍会交给模型——丢掉输出的超时只会让它闭着眼睛把命令再跑一遍。 |
| `--code-exec-temperature <number>` | 代码执行轮次可选的采样温度，范围 `0` 到 `2`。只改动仍处于 TensorSharp 内置默认值的采样项，因此客户端或运维者显式指定的温度仍优先；负值清除此覆盖。即使未设置温度，代码轮次也会去掉内置的聊天重复惩罚。默认：未设置。 |
| `--code-exec-shell <path\|name>` | 宿主自己的选择不合适或找不到时，用哪个 shell 来执行命令。默认：macOS 与 Linux 上是 `bash`，其次 `sh`；Windows 上是 PowerShell 7（`pwsh`），其次 Windows PowerShell——在 Windows 上，PATH 里那个裸的 `bash` 会被**故意**拒绝，因为它是 WSL 启动器，经由它执行会把命令送进一个 Linux 虚拟机，而 job object 在 Windows 这一侧握住的只是那个启动器。要在那里用真正的 bash（Git Bash、MSYS2），就用这个参数指到它。模型会被告知自己正在敲的是哪一种方言，因此这一项也会改变它工具说明里的示例。 |
| `--code-exec-max-output <bytes>` | 一条命令的输出保留并展示给模型的字节数（默认 `32768`）。放不下的部分是从**中间**丢弃的，头尾都保留：构建或测试跑到最后的那一段才是失败所在，而只保留开头的截断丢掉的恰恰是最需要的那一段。 |
| `--code-exec-unconfined` | 即使操作系统无法隔离，也照样运行模型生成的命令。CLI 与服务端都接受这一显式逃生开关。Windows 必须使用它，因为 job object 只能限制进程树，无法约束文件系统或网络；命令因而会获得本进程账户对两者的访问权限，不受 macOS / Linux 上那个较窄的联网开关约束。不要在不受信任用户可以访问的服务端上启用。 |

**shell 是怎么被用的，又能碰到什么。** 有工作区时，shell 负责运行程序、搜索文件
与检查结果：模型用 `read_file` 读文件，用 `write_file`（只能新建）创建文件，修改已有
文件则只用 `apply_patch`；然后运行代码、读自己的回溯再把它改掉——这也正是开启本
功能后 `--skills-max-rounds` 会从 8 升到 24 的原因。Web/CLI 在整个聊天会话内保留
一个文件工作区；要求技能的 OpenAI Chat、OpenAI Responses、Anthropic Messages 或 Ollama
HTTP 请求（这类请求只有这样才会得到代码工具）则在其内部工具轮次间保留一个私有工作区，
并在响应结束后删除。开启代码执行后，技能脚本共享
该工作区，因此文件与宿主安装的软件包会在相应会话或请求寿命内可用。每次 shell
调用仍是全新的受限进程；不要依赖 virtualenv 激活状态、PATH 修改或常驻 shell 在调用
之间延续。每次调用都能拿到的是工作区自己的工具目录，它们排在宿主 PATH 之前——shim、
virtualenv 与环境 `bin` 目录、`node_modules/.bin` 以及工作目录下的 `.local/bin`；在桌面
宿主上，安装在 `.local/bin` 里的解释器优先于宿主自带的。宿主安装器接受 pip 依赖以及
npm 注册表包名（可带 scope 与版本，如 `@scope/tool@1.2.3`），URL、本地路径与别名形式
都会被拒绝。`npx` 与 `uvx` 会一步完成“下载工具并运行”，因此只有在
`--code-exec-allow-network` 与 `--code-exec-allow-install` 都开启、且没有设置
`--code-exec-packages` 名单时，它们才作为普通命令运行；否则它们与其他安装请求一样交给
宿主的安装处理。联网规则属于宿主而不属于模型：命令默认离线，只有运维者显式传入
`--code-exec-allow-network`（或设置 `TS_CODE_EXEC_ALLOW_NETWORK`），每一条模型生成
的命令才会获得不受限的宿主 IP 网络访问，包括局域网/回环服务与 IP 监听套接字。
macOS 与 Linux 上的写入及主目录读取约束仍然生效。Linux 还通过 PID 命名空间约束
后代进程；macOS 子进程会继承 Seatbelt，普通进程组也会被清理，但主动脱离进程组的
子进程可能在请求结束后继续运行，每次工具结果都会明确报告这一限制。macOS 仍拒绝常见的
`/private/tmp/com.apple.launchd*` 路径套接字（但保留系统运行时所需的 Mach lookup 与 DNS 必需的精确 mDNSResponder 路径套接字），
Linux 仍隐藏常见的 `/run` 端点，但本地 Unix IPC 并非完整隔离边界：macOS
为兼容性保留共享临时目录内的 Unix IPC，Linux 的宿主网络命名空间可能暴露抽象
套接字以及 `/run` 之外的路径名套接字。生成代码仍可外传其能读取的其他宿主数据。
它与控制技能脚本与原生技能发现的 `--skills-allow-network` 相互独立；
`--code-exec-allow-install` 也不会隐式打开命令网络。安装仍由宿主亲自执行——命令行
会被拆成各个简单命令（引号与 heredoc 正文都被正确对待），每一条被
识别出来的安装命令都会被读出工具名与包名，再由宿主用自己拼出的参数向量去调用
安装器；那条命令随后会在命令行里被替换掉——装成功换成 `true`，装失败换成
`false`——因此模型写在它周围的 `&&`、管道与循环体仍然分毫不差地是原来的意思：
安装失败时 `&&` 后面的东西不会运行，而 `||` 后面的后备方案会运行。无论哪种情况，
失败原因都会被报回来。把套接字交给安装命令是先前的做法，
它有两个无法同时堵上的窟窿：命令行出自模型之手，于是 `--index-url` 决定了用哪个
软件源；而套接字属于整行命令，于是与安装同处一行的任何东西都共享它能到达的
范围——在沙箱无法把出口钉死在代理上的宿主机上，那个范围就是整个互联网。
每次结果还会说明本机上有哪些项**未被约束**。已退休的 `--code-exec-languages`
会在启动时被按名字拒绝，并且没有替代品可指：shell 能够到达 PATH 上的每一个
解释器，而 PATH 必须包含 `/bin` 与 `/usr/bin` 这个 shell 才跑得起来，所以
`--code-exec` 现在改为如实报告本机有哪些解释器，而不是假装能把它们挡在门外——
于是旧脚本得到的是这条报错，而不是一个被悄悄忽略的设置。

**Qwen4 内嵌 MTP：** Unsloth 的 `UD-Q4_K_XL` 包（revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`）包含 40 个解码层与 1 个
NextN 草稿层。保留两个分片，让 `--model` 指向第一片，使用 `--spec --spec-type draft-head`
启用内嵌 MTP，无需单独的 `--draft-model`。ggml-org 包另有独立的 MTP 伴随文件。

[NVIDIA 基础配置](config/qwen4-35b-a3b-cuda.json)（`UD-IQ4_XS`）默认使用普通解码，
加 `--spec` 可启用内嵌 MTP。[Apple Silicon 配置](config/qwen4-35b-a3b.json)与
[智能体配置](config/agent-qwen4-35b-a3b.json)（`UD-Q4_K_XL`）在可用时启用外部 DFlash2 草稿器。
用 `--no-spec` 可跳过草稿下载并使用普通解码。详见 [Qwen4 模型卡](docs/models/qwen4_zh-cn.md)。

| 参数 | 说明 |
|---|---|
| `--spec` / `--no-spec` | 启用投机解码（默认关闭）。`--spec` 是内嵌在主干检查点里的草稿器（Qwen 3.6、Qwen 3.8 27B、[Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4_zh-cn.md)、GLM 5.2 与 GLM-5.3 的 NextN 块，无需额外下载任何文件）以及 `--spec-type ngram` 的显式开关。只有前者会加载额外权重。以独立 GGUF 发布的草稿器只需 `--draft-model` 即可启用，显式的 `--no-spec` 则对两者都是否决。草稿头每步最多起草 `--spec-draft` 个 token，主干用一次批量前向完成验证；每个输出 token 仍然取自主干的某一行，因此得到的 token 流与普通 decode 本该产生的完全一致（贪心配置下为 argmax，带采样器时同分布），这纯粹是一条加速路径。“完全一致”是在浮点意义下成立的：多行验证与单行 decode 走不同的 kernel，若某个贪心 token 的前两名 logit 之差小于两者的偏差，就可能得到不同的 token（实测与原因见[贪心一致性的实际含义](docs/speculative_decoding.md#what-greedy-parity-delivers)）。在所有单序列路径（`--input`、`--input-jsonl`、`--multi-turn-jsonl`、`--interactive`）上生效。**必须在模型加载之前就出现在命令行上**：对 glm-dsa 而言，正是它告诉原生加载器把约 3 GiB 的 NextN 层调入显存，而这一层要与 KV 缓存争抢上下文长度所依据的那块内存。若权重的草稿块复用主干的 LM head（GLM 5.2 与 GLM-5.3 即是如此），在 `--tp N>1` 下会被拒绝——在它们上面，投机只在单设备或显式 `--layer-split N` 放置模式（不启用张量并行）下生效。GLM-5.3-Flash（`glm5next`）在共享解码运行时上用自带的 NextN 头起草，只在运行用它起草时加载该块，也接受 `--spec --spec-type ngram`；部分被拒时，其 KDA 状态由各验证行保存的输入提交（默认窗口 3）。跨节点时由运行最后一个阶段的驱动节点起草；见 [GLM 卡片](docs/models/glm_zh-cn.md#glm-53-flash-上的投机解码)。环境变量：`TS_SPEC`（glm-dsa 的原生加载器与调度器用同一条规则解析它：只有 `1`、`true`、`yes` 或 `on` 表示开启，因此 `TS_SPEC=false` 不会把 NextN 块调入显存）。 |
| `--spec-type <name>` | 投机**算法**：`auto`（默认，使用检查点自带的草稿器）、`draft-head`、`block` 或 `ngram`。它只选择算法，并不开启投机，因此要与 `--spec` 搭配：若没有 `--spec` 或 `--draft-model`（且未设置 `TS_SPEC`），它和 `--spec-draft`、`--spec-pmin` 一样不会开启投机，启动时会打印一条说明投机保持关闭的警告。`ngram` 不需要任何训练权重——它的做法是在上文里找最近几个 token 曾经出现过的位置，把当时紧随其后的内容拿来当草稿，因此凡是答案大量引用输入的场景都很强（摘要、改写、翻译、重复性的结构化输出、Agent 循环），其他场景则退回普通 decode。但它仍需要一个能验证草稿的主干，因此并非所有模型都能用：它可用于 Qwen 3.5 / 3.6 / 3.8 系列、GLM 5.x、Nemotron-H、GPT-OSS、Gemma 4 和 Qwen 3.8 Flash Next 等模型。DeepSeek V4.1 和 Muse-Glimmer 无需草稿器即可使用。在 Qwen3.5-9B（Q8_0、`ggml_metal`、M5 Pro）这个完全不带草稿头的检查点上实测 45.2 tok/s，对比普通解码的 31.4 tok/s（1.44x），输出逐字节一致。环境变量：`TS_SPEC_TYPE`。参见 [TensorSharp 的投机解码](docs/speculative_decoding.md)。 |
| `--spec-draft <N>` | 每个投机步最多起草的 token 数（取值 1-64，默认 `8`）。它同时决定加载时原生计算图缓存的大小，因此请与 `--spec` 一并显式传入，而不要依赖默认值。块级草稿器还会把它夹到自己训练时的块大小以内，且在那里默认即为该块大小：DSpark 为 5，Muse-Glimmer 的 DFlash 为 15，Qwen 3.8 的 DFlash2 为 7。在**递归**主干（Qwen 3.5/3.8 的 GatedDeltaNet 层）上，窄窗口远比宽窗口划算：它同时限制验证宽度与回滚重算，`--spec-draft 3` 在 Qwen3.8-27B 上比默认值快 1.6 倍。另外，在 GGML 后端上对 Qwen 3.5 显式传入 8 或更大在已移除的 `Qwen35Model` 上是一个**正确性**缺陷——验证批达到九行时偏离普通贪心解码——共享运行时尚未重测，因此在那里请保持 7 或更小；见[投机解码](docs/speculative_decoding.md)。环境变量：`TS_SPEC_DRAFT`。 |
| `--spec-pmin <f>` | 草稿置信度门限，取值 `[0, 1]`；遇到第一个低于该值的 token 即停止起草，`0` 表示从不设门限。这个数字*意味着什么*由算法自己决定，因此各算法带各自的默认值：逐 token 草稿头为 `0.15`（其 top-10 logits 上的 top-1 概率），块级草稿器为 `0.35`——后者的门限是**累积**前缀概率，即置信度头各位置估计值的乘积，因此同一个数字要严格得多（调低会起草更远、回滚更多，调高则更早退回普通 decode），n-gram 为 `0`（在那里它转而缩放所需的匹配长度）。环境变量：`TS_SPEC_PMIN`。 |
| `--draft-model <path>` | 投机解码草稿 GGUF（Mistral 5 也接受按原样发布的 DFlash2 `.safetensors` 文件，其 `config.json` 须在同一目录，见 [Mistral 5](docs/models/mistral5_zh-cn.md#投机解码)），适用于所有以独立文件发布的草稿器——DeepSeek V4.1 的 DSpark 草稿器（见 [DeepSeek V4.1](docs/models/deepseek41_zh-cn.md#准备可选的-dspark-伴随文件)）、Muse-Glimmer 的 DFlash / DFlash2 与 Qwen 3.8 的 DFlash2 块级草稿器（见 [Muse-Glimmer](docs/models/muse-glimmer_zh-cn.md#3-dflash-投机解码)）、Gemma 4 的 `gemma4-assistant` 逐 token 草稿头，以及 [Qwen 3.8 Flash Next 的共享 MTP 头](docs/models/qwen38-flash-next_zh-cn.md#共享-mtp-头的投机解码)（`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`，支持并发与前缀复用）。DeepSeek V4.1 各后端都可加载匹配的 `deepseek41-dspark` 或 1017 版的 `dflash` 文件。跨节点 TP 不支持 DSpark。文件自己的 `general.architecture` 决定它如何加载——你从不需要挑选机制。在这里给出文件本身就会启用投机：不需要再加 `--spec`，显式的 `--no-spec` 则会否决它。草稿模型的隐藏维度必须与目标一致（12B 目标配它自己的 12B 草稿，而不是 26B-A4B 那个）；草稿 GGUF 不匹配、缺失或不完整会在启动时立即失败。Qwen 3.6、Qwen 3.8 27B、[Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4_zh-cn.md)、GLM 5.2 与 GLM-5.3 把 NextN 块内嵌在主干 GGUF 里，不需要这个参数——它们用 `--spec`。块级草稿器每步起草一整块 token，主干用一次批量前向验证。每个输出 token 仍然取自主干的某一行——贪心配置下用 argmax，否则用本次运行自己的采样器——因此两种情况下输出流都保持不变，仅在验证与 decode kernel 的浮点差异足以翻转的近平局处可能不同（见[贪心一致性的实际含义](docs/speculative_decoding.md#what-greedy-parity-delivers)）。块级起草在所有单序列路径（`--input`、`--multi-turn-jsonl`、`--interactive`）上生效。Muse-Glimmer 和 Qwen 3.8 使用共享运行时的 [DFlash / DFlash2 草稿器](docs/speculative_decoding.md#where-it-runs)。对 Muse-Glimmer，在 `--tp N` > 1 下，CLI 会拒绝挂载 DFlash / DFlash2 草稿器、打印警告并按标准解码服务。环境变量：`TS_SPEC_DRAFT_MODEL`。**Nemotron-H** 在这里接受以独立 GGUF 发布的 Nemotron 3.5 MTP 头（主干内嵌 NextN 块时改用 `--spec`），以及 Nemotron 3.5 Lightning 的 DFlash 与 DSpark 块级草稿器（ggml-org 仓库中的 `dflash-` / `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf`），它们以共享运行时的块级草稿图程序起草（见 [Nemotron-H](docs/models/nemotron_zh-cn.md#块级草稿器dflash--dspark)）。**GPT OSS** 接受 gpt-oss-20b DFlash 块级草稿器（EntityDeletr/gpt-oss-20b-DFlash-GGUF 中的 `gpt-oss-20b-DFlash.gguf`），它以共享运行时的块级草稿图程序起草（见 [GPT OSS](docs/models/gptoss_zh-cn.md)）。 |
| `--temperature <f>` | 采样温度（0 = 贪心） |
| `--top-k <N>` | Top-K 过滤（0 = 关闭） |
| `--top-p <f>` | Nucleus 采样阈值（1.0 = 关闭） |
| `--min-p <f>` | 最小概率过滤（0 = 关闭） |
| `--repeat-penalty <f>` | 重复惩罚（1.0 = 无） |
| `--repeat-last-n <N>` | 重复 / presence / frequency 惩罚回看多少个最近的 token。`0` 关闭历史惩罚，`-1` 使用全部历史（默认：64）。拼写与服务端及请求字段 `repeat_last_n` 相同，因此一个配置键就能驱动两个宿主；原先 CLI 独有的 `--penalty-last-n` 已移除（见下文）。 |
| `--presence-penalty <f>` | 存在惩罚（0 = 关闭） |
| `--frequency-penalty <f>` | 频率惩罚（0 = 关闭） |
| `--seed <N>` | **文本**采样的随机种子（-1 = 非确定性）。图像与视频生成的噪声改由 `--diffusion-seed` 决定。 |
| `--stop <string>` | 停止序列（可重复指定） |
| `--dump-prompt` | 仅渲染 prompt 与分词后退出（不进行推理） |
| `--benchmark` | 运行合成的 prefill / decode 吞吐基准 |
| `--bench-prefill <N>` | 合成 prefill 的 token 长度（默认：32） |
| `--bench-decode <N>` | 合成 decode 的 token 长度（默认：64） |
| `--bench-runs <N>` | 基准运行次数；输出最佳与平均结果（默认：1） |
| `--bench-kvcache` | 运行多轮 KV 缓存复用基准（对比启用缓存与强制重置时的 prefill 延迟） |
| `--bench-kv-turns <N>` | `--bench-kvcache` 使用的对话轮数（默认：4，最多 8） |
| `--bench-chunked` | 运行分块 prefill 微基准（Gemma 4） |
| `--bench-fixed-tokens` | 喂入预先确定的 decode token 流并计时，跳过主机侧贪心采样，便于与 llama-bench 对比。仍会报告一条不计时的贪心正确性链 |
| `--bench-random-tokens` | 与 `--bench-fixed-tokens` 相同，但 prompt 与 decode 的 token id 从整个词表中均匀随机抽取，每次运行都换一批（固定种子），与 llama-bench 的取法一致。适用于按 token 从磁盘读取查找表或专家的模型：重复的 prompt 会让这些数据一直留在缓存里 |
| `--warmup-runs <N>` | 在对真实文本 / 多模态 prompt 计时前丢弃的前向次数（默认：0） |
| `--test-chunked-prefill` | 运行分块 prefill 正确性检查（对比分块与非分块 logits） |
| `--correct-prefill <N>` | `--test-chunked-prefill` 使用的 prompt 长度 |
| `--correct-decode <N>` | `--test-chunked-prefill` 使用的 decode 长度 |
| `--diffusion-steps <N>` | DiffusionGemma 每个 block 的去噪步数（默认：48）。对 Qwen-Image-2.1 则是 FlowMatch-Euler 步数——省略时自动选择（40，或 `--lora` 插件采样配方中的步数；Qwen-Image-2.1-Turbo 为 8，也只接受 8）。MiniMax-H3 默认 20；加载 [Turbo 插件](#minimax-h3-turbo-插件)时只跑插件的 8 或 4 步，其他值在启动时被拒绝。 LTX 2.5 只接受 8 步（另加 3 步精修），CFG 固定为 1。 |
| `--diffusion-seed <N>` | 扩散路径的噪声种子：DiffusionGemma 的确定性采样器与 Qwen-Image-2.1（默认：0），以及视频生成（Wan、MiniMax-H3）——视频不传时每次运行都会取一个新的随机种子。决定一段视频长什么样的是这个种子，`--seed` 是文本采样种子，对它没有影响。Qwen-Image-2.1 的图像由种子和尺寸决定；编辑的噪声还取决于 `--image` 传入的图片，因此用画出某张图的种子去编辑它，不会从它自己的噪声重新开始（[种子与编辑](docs/models/qwenimage21_zh-cn.md#种子与编辑)）。 |
| `--diffusion-blocks <N>` | DiffusionGemma block-autoregressive canvas 数量。`0` 表示根据 `--max-tokens` 与模型 canvas 长度推导。 |
| `--image <path>` | 图像编辑用的输入图像（也是多模态聊天的图像输入）；重复该参数可传入多张参考图。每个 `--image` 都是一张参考图，按命令行顺序排列，提示词按模型自己的方式指代它们：Qwen-Image-2.1 在提示词之前将其标记为 `<image1>`、`<image2>`……；MiniMax-H3-Image（最多 16 张）称之为 `<Picture 1>`、`<Picture 2>`……。不带 `--image` 时，两个模型都改为根据提示词生成图像。 |
| `--mask <path>` | Qwen-Image-2.1 或 MiniMax-H3-Image 编辑的掩码，尺寸须与第一张输入图（MiniMax-H3-Image 的 `<Picture 1>`）完全一致。需要 `--image`；其他图片仍作为参考。保留源图尺寸及未选中的已解码 RGBA 像素。见[掩码图像编辑](#掩码图像编辑)。 |
| `--mask-mode <mode>` / `--mask-invert` | `grayscale`（默认）：白色编辑、黑色保护、灰色混合。`alpha`：透明编辑、不透明保护。`--mask-invert` 反转选区。 |
| `--mask-feather <pixels>` | 按源图像素向内柔化边缘；范围 0–1024，默认 0。 |
| `--mask-crop` / `--mask-crop-padding <pixels>` | 处理选区及周围上下文，再合成回原始画布。padding 按源图像素计，范围 0–16384，默认 64。未给 `--mask` 时掩码设置会被拒绝。MiniMax-H3-Image 遇到在整张图上太小而无法编辑的选区（少于其去噪器的 128 个 token）时，无需指定也会按此 padding 裁剪（[详情](docs/models/minimax-h3-image_zh-cn.md#遮罩编辑)）。 |
| `--mask-preserve-source-alpha` | 编辑选区颜色时精确保留第一张图的 alpha（重新着色但不改变轮廓）。需要 `--mask`。见[透明图片](#透明图片)。 |
| `--mask-foreground-matte <png>` | 选区内的输出 alpha 取自一张与第一张图同尺寸的不透明灰度 PNG（黑为透明、白为不透明、灰为部分覆盖）。需要 `--mask`；不能与 `--mask-preserve-source-alpha` 同时使用。 |
| `--keep-source-size` | Qwen-Image-2.1 或 MiniMax-H3-Image 编辑：返回第一张 `--image` 的精确宽高，使对编辑结果的再次编辑保持尺寸不变。采样面积约为该图自身面积（Qwen-Image-2.1：至少 1 百万像素、至多自动面积；MiniMax-H3-Image：至少 2048×2048、至多 2000 万像素），宽高比近似保持（二者都按 32 像素网格取整），结果再缩放回源图尺寸。需要 `--image`；不能与 `--width`/`--height` 同时使用。带掩码的编辑无需此参数即保持源图尺寸。服务端对应的每请求字段为 `keepSourceSize`。见[保持源图尺寸](#保持源图尺寸)。 |
| `--reference-floor <pixels>` | MiniMax-H3-Image 编辑：参考图（`--image`）在送入文本编码器和 VAE 之前，短边低于该值时才放大（256–1024；不设置时为 MiniMax 自己的 1024）。小于 1024 的图片会保持自身尺寸，最低到该值：文本编码器和去噪器的行数更少，带小参考图的编辑明显更快，但结果可能受影响。测试过的值是 512。其他模型会拒绝该参数。服务端对应的请求字段为 `referenceFloor`。见 [docs/models/minimax-h3-image_zh-cn.md](docs/models/minimax-h3-image_zh-cn.md)。 |
| `--reuse-reference-kv` | MiniMax-H3-Image 编辑（近似）：参考图（`--image`）的注意力键值只在第一步计算，之后每一步只计算提示词和新图片的行，并与保存的键值一起做注意力。第一步与默认一致；之后每一步的耗时约与其计算的行数成比例（1024×1024 目标加两张 1024×1024 参考图：之后每步在 A40 上快 21%，在 M5 Pro 上快 37%），但结果可能受影响。保存的键值每个参考图行约占 1.4 MB 设备内存（一张 1024×1024 参考图为 1,024 行）；放不下时该请求不复用键值并给出提示。仅支持单设备上的 ggml_cuda、ggml_metal 与 ggml_cpu；其他模型和配置会拒绝该参数。默认关闭。服务端对应的请求字段为 `reuseReferenceKv`。见 [docs/models/minimax-h3-image_zh-cn.md](docs/models/minimax-h3-image_zh-cn.md)。 |
| `--prompt <text>` | Qwen-Image-2.1 的生成提示词或编辑指令（省略时回退到 `--input` 文件内容）。 |
| `--output <path>` | Qwen-Image-2.1 输出 PNG 路径（默认：生成为 `generated.png`，编辑为 `edited.png`）。 |
| `--cfg <F>` | Qwen-Image-2.1 true-CFG 引导尺度（`<= 1` 关闭负向分支）。省略时自动选择：Qwen-Image-2.1 为 1.0（每步只做一次 Transformer 预测），或 `--lora` 插件采样配方中的 CFG；大于 1 的值会增加负向分支。步数与种子复用 `--diffusion-steps` / `--diffusion-seed`。在 MiniMax-H3 上唯一可接受的取值是 `1.0`（也是它的默认值）：该检查点是 CFG 蒸馏的，更高的值会被直接拒绝，而不是照跑然后出劣化结果。`TensorSharp.Server.Host` 根本没有 `--cfg` 参数——但请求体里仍然可以带 `cfg`。 |
| `--qwen-image-vae <path>` | 覆盖解析到的 Qwen-Image-2.1 VAE 伴随文件（默认：DiT GGUF 旁的 `qwen_image_2.1_vae*.safetensors` 文件）。环境变量：`TS_QWEN_IMAGE_VAE`。 |
| `--qwen-image-vl <path>` | 覆盖解析到的 Qwen3-VL-8B 文本编码器 GGUF（默认：DiT 旁的 `Qwen3VL-8B` / `Qwen3-VL-8B` GGUF）。环境变量：`TS_QWEN_IMAGE_TE`。 |
| `--qwen-image-mmproj <path>` | 覆盖解析到的 Qwen3-VL-8B mmproj（编辑时的视觉接地）GGUF（默认：DiT 旁匹配的 `mmproj` GGUF）。环境变量：`TS_QWEN_IMAGE_MMPROJ`。 |
| `--qwen-image-variant <base\|turbo>` | DiT GGUF 是哪一个 Qwen-Image-2.1 检查点。GGUF 至多标注架构，Turbo 的张量又与基础检查点相同，所以由宿主声明：`turbo` 按 Qwen-Image-2.1-Turbo 公布的 8 步调度、CFG 1 采样，拒绝其他步数，也拒绝步数蒸馏 `--lora` 插件。默认：不声明——文件名含单词 `turbo` 时按 Turbo 处理，加载时会打印这一假定；其他文件为 `base`。用于其他模型时被拒绝。环境变量：`TS_QWEN_IMAGE_VARIANT`。见 [Qwen-Image-2.1-Turbo](docs/models/qwenimage21_zh-cn.md#qwen-image-21-turbo)。 |
| `--lora <path>` | Qwen-Image-2.1、MiniMax-H3（FL2VA）、MiniMax-H3-Image 或 Wan 的 LoRA 插件。Wan：LoRA `.safetensors` 文件或 `wan-lora` 配置，例如 `config/lora/wan-2.2-ti2v-5b-turbo.json`（可重复；A14B 插件适配其配置或文件名所指的专家，见 [Wan 说明](docs/models/wan_zh-cn.md#lora-插件)）。Qwen-Image-2.1：LoRA `.safetensors` 文件，或 TensorSharp 插件配置 `.json`（见 [`config/lora/`](config/lora/)）；重复该参数可叠加多个 LoRA。MiniMax-H3：只接受一个 `minimax-h3-lora` 配置，即 `config/lora/minimax-h3-fl2v-turbo-8step.json` 或 `-4step.json`，它把 `--diffusion-steps`、`--flow-shift`、`--sampler` 与 `--cfg` 锁定为其配方，并在 Ref2VA 检查点上被拒绝。MiniMax-H3-Image：`minimax-h3-image-lora` 配置或裸 `.safetensors`（diffusers PEFT、ComfyUI 或 kohya 命名），可重复作为风格适配器，外加至多一个加速适配器（如 `config/lora/minimax-h3-image-pdmd-2step.json`），它锁定 `--diffusion-steps` 与 `--cfg`。以不合并的方式叠加在量化 Transformer 之上。模型不接受的插件会在启动时、插件下载之前被拒绝；若 `--config` 仍需下载模型，模型家族会在该下载完成后立即检查（冲突的采样参数在下载之前就被拒绝）。默认：无。见 [Qwen-Image-2.1 LoRA 插件](#qwen-image-21-lora-插件)、[MiniMax-H3 Turbo 插件](#minimax-h3-turbo-插件)与 [MiniMax-H3-Image LoRA 插件](#minimax-h3-image-lora-插件)。 |
| `--lora-scale <f>` | 前一个 `--lora` 的强度（乘以 alpha / rank）。默认：插件配置中的 `"scale"`，否则为 `1.0`。MiniMax-H3 与 MiniMax-H3-Image 拒绝负强度：加速调度在强度 1 下蒸馏，0 则保留适配器各项而上投影因子为零。 |
| `--lora-config <path>` | 前一个 `--lora` 的伴随配置：TensorSharp LoRA 配置、PEFT `adapter_config.json` 或 VideoX-Fun `pdd_config.json`。放在这里的 MiniMax-H3 插件配置必须在其 `"weights"` 中写明前一个 `--lora` 的权重文件，其配方仍然锁定。默认：无（PDD 包的 `pdd_config.json`，以及与 `adapter_model.safetensors` 同目录的 PEFT `adapter_config.json`，会在权重旁自动找到）。 |
| `--qwen-image-lora` / `--offload-cpu` | **已移除，启动时（包括作为配置文件键时）直接拒绝。** 两者只服务于早期的 Qwen-Image-Edit 流水线。`--qwen-image-lora` 由上面的 `--lora` 取代；`--offload-cpu` 没有替代项，因为 Qwen-Image-2.1 的 DiT 权重始终常驻。 |
| `--penalty-last-n` | **已移除，启动时（包括作为配置文件键时）直接拒绝**（退出码 1，`Configuration error: --penalty-last-n was removed: …`）。它是 CLI 独有的重复惩罚窗口名：请改用 `--repeat-last-n <N>`，即两个宿主与请求字段 `repeat_last_n` 共用的拼写。 |
| `--paged-kv` / `--no-paged-kv` / `--paged-kv-*` / `--paged-bench*` | **已移除，两个宿主在启动时（包括作为配置文件键时）都会直接拒绝。** 它们配置的是独立分页 KV 缓存（RAM / SSD / Redis 块层与块量化），只有 `--paged-bench` 构建过它。请求 KV 状态由引擎持有，跨请求的提示词复用由引擎的 radix 前缀缓存提供，默认开启（`--no-prefix-cache` 关闭）。该缓存读取的 `TS_KV_PAGED_CACHE`、`TS_KV_BLOCK_SIZE`、`TS_KV_CACHE_MAX_RAM_MB`、`TS_KV_CACHE_SSD_DIR`、`TS_KV_CACHE_MAX_SSD_MB`、`TS_KV_PAGED_QUANT_BITS`、`TS_KV_CACHE_REDIS_URL` 与 `TS_KV_CACHE_REDIS_TTL_MINUTES` 变量同样会在启动时被拒绝。 |
| `--width <px>` / `--height <px>` | Qwen-Image-2.1 与视频生成的输出尺寸。默认 `0` —— 自动（Qwen-Image-2.1：生成为 2048×2048，编辑则取与第一张参考图宽高比一致、面积大致相同的尺寸——在纯 C# 的 `cpu` 后端上为 1024×1024（1 百万像素）——显式尺寸须为 32 的倍数；MiniMax-H3：文生视频和具名参考图为 640×384（Ref2VA 上的普通 `--image` 按其宽高比保持这一面积），i2v/fl2v 则按 MiniMax 的 768p 配方由第一个关键帧决定画布——保持其宽高比、短边 768 像素、面积不超过 768×1344、取最接近的 32 的倍数——因为这两种模式保留关键帧的构图，画布更小会让其中的人脸变糊（[尺寸](docs/models/minimax-h3_zh-cn.md#尺寸与设置)）；Wan：按输入图的宽高比取模型原生面积，TI2V-5B 为 1280×704，其余为 832×480）。 LTX 2.5 视频默认输出 1024×1024，宽高必须为 64 的正整数倍；见下文两阶段配方。 |
| `--video-frames <N>` | 视频帧数，会对齐到模型自己的时间网格（Wan 为 `4k+1`；MiniMax-H3 为 `17k+5` —— 5、22、39、56、73、90…）。默认：33；Wan2.2-TI2V 为 49，MiniMax-H3 为 22。`1` 生成一张静态图（配合 `--output out.png`）。 LTX 2.5 默认 17 帧，必须为 `8k+1`；无效请求不会自动对齐。 |
| `--fps <N>` | 保存的 MP4 的播放帧率（默认：16；Wan2.2-TI2V 为 24）。以固定帧率训练的模型（MiniMax-H3，24 fps）会覆盖任何其他取值。 LTX 2.5 默认为 24 fps。 |
| `--flow-shift <F>` | FlowMatch 时间步 shift（默认：模型官方配方 —— Wan 2.2 为 5.0，A14B T2V 为 12.0，Wan 2.1 为 8.0/3.0/5.0，MiniMax-H3 为 12.0，加载 MiniMax-H3 Turbo 插件时为 6.0，且拒绝其他值）。在带联合音频流的模型上，该 shift 只作用于视频流。 |
| `--sampler <name>` | 采样器：`unipc`（Wan 官方采样器，Wan 默认）或 `euler`。LTX 2.5 默认使用发布方配方 `euler_ancestral`；在 LTX 上 `euler` 仅作为确定性 Euler 诊断选项。MiniMax-H3 在自己的 flow-match 调度上用 Euler 采样，不读取它；但加载 Turbo 插件时，`euler` 以外的采样器都会被拒绝。 |
| `--negative-prompt <text>` | 负向提示词（默认：模型官方的负向提示词）。在 `--cfg 1.0` 下不生效，因为不跑无条件分支——所以对只接受 `--cfg 1.0` 的 MiniMax-H3 完全没有作用。 |
| _（步数蒸馏检查点）_ | 按 DiT 文件名自动识别（`Turbo`、`distill`、`Lightning`、`lightx2v`、`FastWan`、`-dmd`，或显式的 `…-4steps-…` / `…8step…`，N 取 1–16）：管线切换到该步数并关闭引导，把官方 50 步 × CFG 配方的 100 次 DiT 前向变成 4 次。这是整个 TensorSharp 里最大的提速手段——详见下文 **[视频生成（Wan）](#视频生成wan)**。`--diffusion-steps` / `--cfg` 可覆盖它。 |
| `--cfg-cache-stride <N>` | Wan 引导缓存：每 `N` 步只跑一次无条件 CFG 前向，其余步复用缓存的引导方向（默认关闭——每步都跑两次前向）。`2` 约快 1.30×，`3` 约快 1.43×；属于近似，需要严格对齐参考样本时请关闭。在 `--cfg 1.0` 下不起作用，因此对 MiniMax-H3 无效。 |
| `--video-vae <path>` | 覆盖解析到的视频 VAE（`wan_2.1_vae.safetensors` / `Wan2.2_VAE.safetensors`；MiniMax-H3 用 `minimax_h3_video_vae_fp16.safetensors`）。环境变量：`TS_VIDEO_VAE`。 LTX 2.5 需要预设的卷积视频 VAE；扩散解码器使用独立参数。 |
| `--video-text-encoder <path>` | 覆盖解析到的文本编码器（LTX 2.5 用专用 Gemma 4 safetensors；Wan 用 UMT5-XXL GGUF；MiniMax-H3 用 Qwen3-VL-32B GGUF）。环境变量：`TS_VIDEO_TEXT_ENCODER`。 |
| `--video-dit2 <path>` | 双专家模型的第二个扩散专家（Wan 2.2 A14B 的 high/low-noise 搭档）。两者同目录时按文件名自动解析。环境变量：`TS_VIDEO_DIT2`。 |
| `--audio-vae <path>` | 与视频联合生成音轨的模型所用的音频 VAE（`minimax_h3_audio_vae_fp32.safetensors`）。不提供时该类模型仍能出图，只是没有音频。环境变量：`TS_VIDEO_AUDIO_VAE`。 |
| `--video-upscaler <path>` | 两阶段视频模型所用的 2 倍潜变量放大器：LTX 2.5 先以输出尺寸的一半生成，再用 `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` 放大潜变量，最后以完整尺寸精修。默认：模型同目录的 `latent_upscale_models/`。环境变量：`TS_VIDEO_UPSCALER`。 |
| `--video-diffusion-vae <path>` | 可选的 LTX 2.5 扩散视频解码器（`ltx-2.5-video-vae-bf16.safetensors`）：颗粒和闪烁更少、画面更干净，但比默认的卷积 `--video-vae` 更柔和。仅支持 MLX 和 CPU；CUDA 会拒绝。默认：关闭。环境变量：`TS_VIDEO_DIFFUSION_VAE`。 |
| `--video-mode <mode>` | 在有多种条件模式的模型上，指定所传图片的含义。默认：按所传内容自动推断。MiniMax-H3 支持 `t2v`（纯文本）、`i2v`（图片**就是**第一帧，并让它动起来）、`fl2v`（首帧与末帧）、`ref`（图片是用于**全新**场景的身份/外观参考）。`i2v`/`fl2v` 需要 FL2VA 检查点，`ref` 需要 Ref2VA——它们是两个独立文件而不是开关，要错了会直接报错并指出该加载的另一个文件。 |
| `--end-image <file>` | 末帧条件图，适用于支持该能力的模型（MiniMax-H3 FL2VA、LTX 2.5）。单独使用时只钉住末帧（片段以它结束）；与 `--image` 一起使用时，片段从首帧开始、到末帧结束。Wan 会拒绝它。LTX 2.5 还支持带时间位置的图像引导。 |
| `--ref-image <file>` | 参考图，用于参考条件模型（MiniMax-H3 Ref2VA）：主体特征保留下来，而机位、背景和构图由提示词决定。最多可重复传入 9 次；在提示词中按 `<Picture 1>`、`<Picture 2>`… 引用。参考图只会被**缩小**并保持自身宽高比，输出尺寸仍由 `--width`/`--height` 决定。 |
| `--ref-video <path>` | 参考视频片段——可以是视频**文件**，也可以是帧目录；两种都会被重采样到模型自己的 24 fps 与画布。可重复传入；在提示词中按 `<Video 1>`、`<Video 2>`… 引用。 |
| `--ref-video-audio <file>` | 与**相同位置**的 `--ref-video` 配对的音轨：第一个配第一个，依此类推。之所以与 `--ref-video` 分开，是因为容器里的音轨无法通过帧解码器读取；想要一段无声的参考片段就不传它。支持 WAV、MP3 或 Ogg。 |
| `--ref-audio <file>` | 参考音频片段。可重复传入；在提示词中按 `<Audio 1>`、`<Audio 2>`… 引用。会被重采样到音频 VAE 的 32 kHz 立体声，并截断到生成片段的时长。 |
| `--no-audio` | 对与视频联合生成音轨的模型（LTX 2.5、MiniMax-H3）跳过音频解码，省下音频 VAE 的时间与显存。纯视频模型会忽略该开关。 |
| `--wan-vae` / `--wan-te` / `--wan-dit2` / `--video-te` | **已移除，两个宿主在启动时（包括作为配置文件键时）都会直接拒绝。** 请改用 `--video-vae`、`--video-text-encoder` 与 `--video-dit2`。`TS_WAN_VAE`、`TS_WAN_TE` 与 `TS_WAN_DIT2` 变量同样会被拒绝：所有视频模型都读取 `TS_VIDEO_VAE`、`TS_VIDEO_TEXT_ENCODER` 与 `TS_VIDEO_DIT2`。 |
| `--test` | 运行内置的分词器、ChatML 模板与 Ollama 对比测试 |
| `--test-templates <dir>` | 对 `<dir>` 下的每个 *.gguf 校验硬编码模板与 GGUF Jinja2 模板的一致性 |
| `--config <path>` | 从 JSON 配置文件读取参数（命令行参数会覆盖它）。支持 `${变量}` 与通过 `{ "path": ..., "urls": [...] }` 自动下载模型。可重复。见[配置文件](#配置文件cli--server)。 |
| `--log-level <lvl>` | 控制台与文件日志级别：`trace`、`debug`、`info`、`warning`、`error`、`critical`、`off` |
| `--log-dir <path>` | JSON-line 文件日志的写入目录（默认：`<binDir>/logs`） |
| `--log-file <0\|1>` | 关闭（`0`）或开启（`1`）文件日志（默认：开启） |
| `--log-console <0\|1>` | 关闭（`0`）或开启（`1`）控制台日志（默认：开启） |
| `--otel-endpoint <url>` | 通过 OTLP 把 OpenTelemetry trace、指标和日志导出到该 collector 或看板。它设置 `OTEL_EXPORTER_OTLP_ENDPOINT`，覆盖继承来的值；其他遥测设置都是环境变量。默认：关闭。见[遥测（OpenTelemetry）](#遥测opentelemetry)。 |

CLI 的配套投影器查找只认 `--mmproj` 一行列出的那些文件名，而当前模型仓库经常使用不同名称。多模态运行请用 `--mmproj` 显式传入已下载文件；`TensorSharp.Server.Host` 从不自动检测投影器。

**采样默认值。** 单次、JSONL 与基准运行都从贪心开始（temperature 0、top-k 0、top-p 1、重复惩罚 1.0），以保证可复现。`--interactive` 则不同：它从 temperature 0.8、top-k 40、top-p 0.95、min-p 0.05 与 `--repeat-last-n 64` 起步（重复惩罚仍为 1.0），再叠加 GGUF 自带的 `general.sampling.*` 推荐值，并打印最终解析出的采样链。命令行上显式传入的任何采样参数都优先于这两者；`--temperature 0` 可恢复贪心聊天。

**JSONL 输入格式：**

每行是一个 JSON 对象，包含 `messages`、可选 `prompt` 和可选采样参数（`temperature`、`top_k`、`top_p`、`min_p`、`repetition_penalty`、`repeat_last_n`、`presence_penalty`、`frequency_penalty`、`seed`、`stop`）。某一行没写的字段沿用命令行上的值，`--repeat-last-n` 窗口也不例外：

```json
{"id": "q1", "messages": [{"role": "user", "content": "What is 2+3?"}], "max_tokens": 50}
{"id": "q2", "messages": [{"role": "user", "content": "Write a haiku."}], "max_tokens": 100, "temperature": 0.8}
```

**交互式 REPL 命令：**

通过 `--interactive` / `-i` 启动后，可使用斜杠命令驱动当前会话。在 REPL 中输入 `/help`（或 `/?`）可查看相同的命令列表。任何不以 `/` 开头的输入都会被视为一轮用户消息。

每轮提示符前的状态行会汇总当前状态——模型、后端、架构、上下文长度、投影器、对话深度，以及为下一轮排队的附件数量（例如 `[turn 3 (2 attachments pending)]> `）。生成过程中按 Ctrl+C 可中断当前回复；在提示符处按 Ctrl+C 可退出。

CLI、TensorAgent 或服务端 Web UI 正在推理或回答时，可以输入并发送另一个提示。新指令会中断当前回复，结合对话、部分输出和新提示继续。连续发送的指令会在恢复生成前完成串行清理。**停止**（CLI 中也可用 Ctrl+C）可单独中止而不发送指令；重定向的 CLI 输入仍按顺序完成各轮。

会话控制：

| 命令 | 说明 |
|---|---|
| `/help`、`/?` | 显示全部交互命令 |
| `/exit`、`/quit` | 退出当前会话 |
| `/cancel`、`/stop` | 中断当前回复，不发送新指令（`/stop <文本>` 仍用于添加停止序列） |
| `/reset`、`/new` | 开启新对话：清空对话历史与附件；共享的系统/工具前缀仍保留在缓存中供复用 |
| `/history` | 打印对话历史 |
| `/compact` | 把目前的对话压缩成一份摘要并从摘要继续（最近一轮保持原文）。与窗口写满时 `--context-compaction summarize` 写的是同一种摘要 |
| `/save <文件>` | 将当前对话追加写入 UTF-8 文件 |
| `/system <文本>` | 设置系统提示词（参数为空表示清空），并重置 KV 缓存 |
| `/skills` | 列出已注册的 Agent Skills，并标出本会话中哪些处于启用状态 |
| `/skill <name>` | 为本会话开启或关闭某个技能。与 `/system` 一样会重置对话——技能文本块位于提示词最前端。 |
| `/mcp` | 列出 MCP 服务器：目录中的和 `--mcp-config` 中的、哪些已开启以及各自的工具数。`/mcp on <id>` 启动一个，`/mcp off <id>` 停止它；系统提示中的工具列表随之改变，因此会像 `/skill` 一样重建 KV 前缀。`/mcp add <id> <command> [args...]`（或 `<url>`、或一个 JSON 对象）添加自己的服务器，`/mcp edit <id> {json}` 修改服务器（目录服务器则保存你自己的副本），`/mcp show <id>` 打印其设置，`/mcp remove <id>` 删除（目录服务器则从列表移除），`/mcp restore <id>` 恢复目录服务器，`/mcp import <file>` 导入一个 `mcpServers` 文件中的全部服务器；它们保存在 `~/.tensorsharp/mcp-servers.json` |
| `/think on\|off` | 切换思维链/推理模式（仅对支持的模型生效） |
| `/multiline on\|off` | 切换多行输入（在单独一行输入 `.` 结束消息） |

模型与运行时：

| 命令 | 说明 |
|---|---|
| `/info`、`/status` | 显示当前加载的模型、后端、架构、上下文/词表大小、投影器、对话深度与待发送附件 |
| `/model <路径>` | 在当前后端上加载另一个 `.gguf` 模型（会重置会话） |
| `/backend <名称>` | 用其他后端重新加载当前模型：`cpu`、`cuda`、`ggml_cpu`、`ggml_metal`、`ggml_cuda` 或 `ggml_vulkan` |
| `/mmproj <路径>` | 为当前模型加载（或替换）多模态投影器。别名：`/projector`。要卸载投影器需重新加载模型：`/model <路径>` |

采样（实时生效，跨多轮持久化）：

| 命令 | 说明 |
|---|---|
| `/sampling`、`/show` | 打印当前采样配置 |
| `/max <N>` | 单次回复最大 token 数 |
| `/temp <float>` | 采样温度（0 = 贪心） |
| `/topk <int>` | Top-K 过滤（0 = 关闭） |
| `/topp <float>` | Top-P / Nucleus 阈值（1.0 = 关闭） |
| `/minp <float>` | Min-P 过滤（0 = 关闭） |
| `/repeat <float>` | 重复惩罚（1.0 = 关闭） |
| `/presence <float>` | 存在惩罚 |
| `/frequency <float>` | 频率惩罚 |
| `/seed <int>` | 随机种子（-1 = 非确定性） |
| `/stop <文本>` | 追加一条停止序列 |
| `/clearstop` | 清空所有停止序列 |

附件上传（排队到下一轮，发送后自动清空）：

| 命令 | 说明 |
|---|---|
| `/image <路径>`、`/img <路径>` | 附加一张图像（仅对视觉模型有效） |
| `/audio <路径>` | 附加一个音频文件（Gemma 4） |
| `/video <路径>`、`/vid <路径>` | 附加视频，自动抽取关键帧（Gemma 4） |
| `/text <路径>`、`/file <路径>`、`/txt <路径>` | 将 UTF-8 文本/Markdown/CSV/代码文件的前 256 KiB 内联到下一轮提示词中 |
| `/clearattach` | 清空尚未发送的图像/音频/视频/文本附件 |

路径支持单引号或双引号，因此可以直接在 macOS 上从 Finder 拖拽文件到终端。多模态命令需要先加载多模态投影器——在启动时通过 `--mmproj` 指定，或在 REPL 中用 `/mmproj <路径>` 加载。

## Web 应用

在构建完成后，从仓库根目录运行：

```bash
# 通过 --model 指定要托管的模型
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_metal

# Linux + NVIDIA GPU
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_cuda

# 让模型生成的代码执行网页检索。联网必须单独显式开启；
# --skills-allow-network 控制的是随技能提供的脚本，并非这些 shell 命令。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf \
    --backend ggml_metal --port 5001 --skills-allow-exec --code-exec \
    --code-exec-allow-install --code-exec-allow-network --max-tokens 256000

# 多模态模型：同时显式指定投影器
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --mmproj ./models/mmproj.gguf --backend ggml_cuda

# MiniMax-H3：视频与它的 32 kHz 立体声音轨一起生成。步数和帧数是启动参数，因为
# Web UI 自己不发送任何数值。尺寸交给模型：文生视频为 640x384，上传的关键帧按
# MiniMax 的 768p 配方决定画布，远景人物的脸需要这个尺寸。--video-width/--video-height
# 会把所有模式固定为同一尺寸。每次运行都会写出一个 .mp4 和一个旁挂的 .wav。详见下文
# “音视频生成（MiniMax-H3）”。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model ./models/minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_cuda \
    --video-steps 20 --video-frames 22

# 同样的托管也可以用唯一配置文件，它同时包含两种条件模式所需的检查点。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json

# MiniMax-H3 Turbo：每段片段都按插件的 8 步采样。不要设置 --video-steps（或设为 8）；
# 其他值会在启动时、下载任何文件之前被拒绝。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-8step.json

# Wan 视频生成，仅视频：当 Web UI 或 API 请求未提供自己的 frames / fps 时，
# 默认以 24 fps 生成 121 帧（约五秒）。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/Wan2.2-TI2V-5B.gguf --backend ggml_cuda \
    --video-frames 121 --fps 24
# TI2V-5B 原生面积下的 121 帧是 27k 个 DiT token，而自注意力对 token 数是平方级，
# 因此在**基础**检查点上跑完 50 步在笔记本级 GPU 上需要数小时（实测 M5 Pro 约 3 小时
# 30 分）。把 --model 换成步数蒸馏检查点后，同一个请求只需 17 分 30 秒——其他参数
# 一律不变。详见下文“视频生成（Wan）”。
# 服务端会打印每次前向的耗时与滚动 ETA，并每 30 秒发一次心跳，Web UI 两者都会显示；
# 完整成本表见 docs/models/wan_zh-cn.md。

# 配置服务端默认采样参数（仅在请求未自行覆盖时生效）
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_metal \
    --temperature 0.7 --top-p 0.9 --top-k 40 --repeat-penalty 1.1 \
    --presence-penalty 0.0 --frequency-penalty 0.0 --seed 42 \
    --stop "</s>" --stop "<|endoftext|>"

# 用可复用的 JSON 文件读取以上全部参数（首次运行会自动下载模型）。
# 示例见“配置文件”一节与 config/ 目录。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/server-basic.json
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/server-basic.json --backend ggml_cpu
```

在浏览器中打开 `http://localhost:5000` —— 根地址即为聊天界面（`GET /health` 是存活检查接口）。Web 界面支持：

- 多轮聊天
- 推理或回答过程中可发送新指令中断并调整回复；**停止** 可单独中止而不发送消息
- 每个浏览器 Tab 独立的会话：每个 Tab 拥有自己的对话历史；KV block 由推理引擎统一管理
- 通过 `--model` 显式托管单个模型检查点
- 在需要时通过 `--mmproj` 显式托管多模态投影器
- 完整上传文本和 PDF 文档，并可上传图像、视频和音频进行多模态推理（默认单文件上限 500 MB，见 `--upload-max-mb`）
- 思维链/推理模式切换
- 带函数定义的工具调用
- Agent Skills：可在界面上勾选服务端已注册的技能（服务端没有技能时该控件不显示）
- 一个实时活动面板，只显示当前正在运行的工具步骤，原地替换，回复结束时移除——不保留已完成步骤的轨迹。模型等待子智能体（`wait_agent`）时，面板会显示一个可折叠的“wait_agent · N sub-agents”区域；展开后为请求树中每个子智能体列出一张卡片（id、角色、状态、任务、当前工具、结果或错误）
- `--code-exec` 命令产出的文件会以下载链接的形式挂在回复上，拿到文件不依赖模型在正文里重复链接；同一个文件被多次运行写出时只保留一个链接，指向最近一次运行的副本
- 通过 Server-Sent Events 进行流式 token 生成
- 回答按 Markdown 渲染（表格、代码块、列表、标题、链接）。页面把它们构建为元素，而不是把模型文本当作 HTML 解析，因此回复无法注入标记或脚本；链接只对 `http(s)`、`mailto` 与服务器自身的文件下载保留目标地址
- 每条回答下方的统计行：本轮生成的 token 数（包括推理与工具调用）、墙钟秒数、解码速度，以及提示词中由 KV cache 提供的部分
- 承载 `diffusion-gemma` GGUF 时展示 DiffusionGemma 去噪预览（每一步替换整条 assistant 消息，最终再发出定稿）
- 承载 `qwen_image` GGUF 时支持 Qwen-Image-2.1 图像生成与编辑：只给提示词时生成图像，附带图像时编辑这些图像，去噪过程中画面原地刷新。承载 MiniMax-H3 或 Wan 模型时，提示词（可附带一张图像）会生成视频而不是聊天文本
- Qwen-Image-2.1 局部编辑：附加图片后，在目标缩略图上选择 **Select area**，绘制并保存选区，再描述修改；其他图片仍作参考。**Compare original** 切换原图/结果，**Edit again** 恢复草稿。**Process selected region only** 以较少的上下文减少模型工作量。对含透明区域的图片，选区对话框还提供 **Transparency**（透明度）选项：*As the model draws it*（由模型决定，默认）、*Keep the current transparency*（保留当前透明度）或 *From a matte image*（使用与图片同尺寸的灰度 PNG 透明度图），见[透明图片](#透明图片)
- Enter 发送消息，Shift+Enter 换行；IME 输入法确认候选词的 Enter 不会发送
- 向后兼容的队列状态事件（实际并发由推理引擎处理）
- 消息编辑和删除，支持从对话中任意位置重新生成
- 自由滚动：在生成过程中可向上滚动查看历史消息；只要重新滚回底部，新内容会继续自动跟随

使用 `--model` 选择要托管的 GGUF 文件，使用 `--mmproj` 选择要托管的投影器文件。`TensorSharp.Server.Host` 不再扫描 `MODEL_DIR`。

**服务命令行参数：**

不带任何参数运行 `TensorSharp.Server.Host`（`dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll`）会打印完整的参数说明（每个参数的描述、默认值和示例）后退出；`--help` 效果相同。推理必须在启动时传入 `--model`。其他参数可以启动无模型的状态进程，但 `/api/models/load` 不能选择启动时未提供的 GGUF。

| 参数 | 说明 |
|---|---|
| `--model <path>` | 待托管的模型检查点。分片 GGUF 指向第一片。Qwen4 BF16 或 ModelOpt NVFP4 Safetensors 指向本地快照目录、索引文件或索引内的分片。推理时必填。仅传入其他参数时服务仍可启动，`/api/models/load` 会报告未加载模型。详见 [Qwen4 用法](docs/models/qwen4_zh-cn.md#hugging-face-safetensors)。 |
| `--mmproj <path>` | 多模态投影器：mmproj GGUF；对 Gemma 4 家族也可以是保存视觉塔的 HuggingFace `.safetensors` 分片，用于没有发布 mmproj 的检查点（DiffusionGemma 的 `model-00011-of-00011.safetensors`）。仅给文件名时按模型目录解析；传 `none` 可显式禁用。需要先指定 `--model`。命令行上给出 `--mmproj` 时，配置文件里投影器的下载条目会被跳过。 |
| `--chat-template-file <path>` | 用 Jinja 聊天模板替换 `--model` GGUF 的 `tokenizer.chat_template`，写法与含义同 CLI。启动时读取并解析；文件不存在、为空或无法解析属于配置错误（退出码 1）。只作用于 `--model` 指定的文件（之后通过 `/api/models/load` 加载的模型保留自己的模板，加载时会说明），因此需要 `--model`；不能与 `--embeddings` 同用。配置文件中写作 `"chat-template-file"`，也可以是下载条目（`{"path": ..., "urls": [...]}`）。只有模板文本改变：输出解析器、工具调用格式和 BOS 处理仍沿用该模型族的。见[自带工具的智能体客户端](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#自带工具的智能体客户端picodexopencode)。 |
| `--embeddings` | 用 `--model` 指定 GGUF 嵌入编码器（见[嵌入服务](#嵌入服务)）。BERT/XLM-R 与 EmbeddingGemma 2 支持 `cpu`、`ggml_cpu`、`ggml_metal` 和 `ggml_cuda`。EmbeddingGemma 2 还支持 `cuda` 与 `mlx`，可加 `--mmproj` 启用媒体输入。生成类路由——聊天、Responses、Ollama、`/v1/systemone`，以及 `/api/image-generate`、`/api/image-edit`、`/api/video-generate` 与它们的 `/stream` 形式——返回 400 `This server hosts an embedding model. Use /v1/embeddings or /api/embed.`。显式指定本机没有的 `--backend` 时以退出码 2 结束，并打印 `error: model load refused: Backend 'X' is not supported on this machine.` |
| `--embedding-threads <N>` / `--embedding-context-size <N>` | 编码器的 CPU 线程数（默认由后端决定），以及每条输入的 token 上限（默认即模型上下文长度，且不能超过它）。只接受正整数。需要 `--embeddings`。 |
| `--port <N>` / `--host <address>` | 监听端口与绑定网卡（默认：`5000`、`0.0.0.0`——即所有网卡）。macOS 上 5000 端口被隔空播放接收器占用，请换一个端口或关闭该功能。环境变量：`PORT` / `HOST`。 |
| `--urls <urls>` | 完整监听 URL（分号分隔），用于 `--port`/`--host` 表达不了的情形（HTTPS、同时绑定多个端点）。两者都给时以 `--port`/`--host` 为准；三者都不给时依次回退到 `PORT`/`HOST` 与 `ASPNETCORE_URLS`。 |
| `--backend <type>` | 默认计算后端（默认：**自动**——macOS 上为 `ggml_metal`；其他平台在构建带 CUDA 且驱动报告可用的 CUDA 设备时为 `ggml_cuda`，否则为 `ggml_cpu`，见[自动选择后端](#自动选择后端)；启动日志写明所用后端及原因，如 `Backend: ggml_cuda (auto: CUDA device found: …; --backend overrides)` 或 `Backend: cuda (requested by --backend, BACKEND or a --config file)`；自动选择的后端在本机缺失时，启动会警告 `The platform default backend 'X' is unavailable on this machine (available: …). Using 'Y' instead`；显式指定本机没有的后端会拒绝启动模型的加载（退出码 2），不带模型的服务端则警告并回退到可用后端）：`cpu`、`cuda`、`mlx`、`ggml_cpu`、`ggml_metal`、`ggml_cuda` 或 `ggml_vulkan` |
| `--tp <N>` | 张量并行度，仅切分层内权重；默认 `1`。需要架构与 GPU 后端支持。与 `--layer-split P` 一起使用时，在声明支持的架构上选择混合放置（P 个整层阶段，每个阶段 N 张 GPU，仅限单进程）；不支持的请求在启动时失败。环境变量：`TENSORSHARP_TP_DEGREE`。 |
| `--layer-split <N>` | 按层切分使用的本地 GPU 数；完整层放在不同设备。支持的架构可配合 `--tp-node-id`、`--tp-peers` 跨节点运行；与大于 1 的 `--tp T` 一起使用时选择混合放置（仅限单进程）。详见[多节点推理](docs/multi-node-inference.md)。环境变量：`TENSORSHARP_LAYER_SPLIT_DEGREE`。 |
| `--tp-node-id <N>` | 多节点（分布式）张量并行中本节点的 0 起始编号。服务端只能是节点 `0`（对外提供 HTTP 的 driver）；其余节点请用 `TensorSharp.Cli` 启动。必须与 `--tp-peers` 一起使用。环境变量：`TENSORSHARP_TP_NODE_ID`。 |
| `--tp-peers <list>` | 分布式 TP 集群中所有节点的 `host:port` 列表（逗号分隔，按节点 ID 排序，例如 `192.168.1.10:9500,192.168.1.11:9500`）。必须与 `--tp-node-id` 一起使用。环境变量：`TENSORSHARP_TP_PEERS`。 |
| `--gpu-device <N>` | `ggml_vulkan` 后端使用的 Vulkan 设备索引，用于多 GPU 主机（例如同时装有 Intel 集成显卡和 NVIDIA 独立显卡的机器）。默认使用设备 0；可用 `--list-gpus` 查看索引。也可通过环境变量 `TS_GGML_VULKAN_DEVICE` 设置。 |
| `--list-gpus` | 列出 ggml-vulkan 可见的 Vulkan 设备（索引 + 显卡名称）后退出 |
| `--n-cpu-moe <N>` / `-ncmoe <N>` | 把前 N 层的路由 MoE 权重留在系统内存里、在 CPU 上运行其 FFN（见上文**混合专家 CPU 卸载**）。`all` 表示卸载所有层。默认：所有架构（含 DeepSeek V4.1 与 GLM 5.x）都是 0；装不下的模型会在加载时被拒绝并告知需要卸载多少层。环境变量：`TS_N_CPU_MOE`。 |
| `--cpu-moe` / `-cmoe` | `--n-cpu-moe all` 的简写。默认：关闭。环境变量：`TS_CPU_MOE`。 |
| `--cpu-moe-threads <N>` | 主机侧专家矩阵乘的工作线程数。默认：在核数多于 8 的主机上取可用 CPU 并行度（`hardware_concurrency`，再受亲和性掩码与 cgroup CPU 配额约束）的一半，且上限为 64；3 到 8 个时取「全部减一」；2 个及以下取 1（GLM-5.x 的原生执行器——`glm-dsa`——在卸载专家后使用全部可用 CPU，在无 GPU 的运行中也是如此）。服务端还需要另一半来跑 Kestrel、调度器与加速器提交线程；把它设到接近配额会让吞吐直接崩塌而不是缓慢下降（95 CPU 配额下 64 线程 20.7 tok/s，71 线程只剩 8.2）。环境变量：`TS_CPU_MOE_THREADS`。 |
| `--help` | 打印参数说明后退出（不带任何参数启动服务时也会显示） |
| `--max-tokens <N>` | 最大生成 token 数：请求未携带上限时用它填充，请求要求更多时按它截断。适用于 Web UI 的 `/api/chat`、Ollama 的 `/api/chat/ollama` 与 `/api/generate`、OpenAI 的 `/v1/chat/completions` 与 `/v1/responses`、Anthropic 的 `/v1/messages`。默认：无上限：未携带上限的请求会一直生成，直到模型自己结束或上下文窗口写满，也不设思考预算（重复检测仍会终止循环），并且其 KV 随生成逐步预留而不是预先整块预留，因此这类请求可以并行运行。环境变量：`MAX_TOKENS`。 |
| `--skills-dir <path>` | 扫描 Agent Skills 的目录。可重复；按给出的顺序扫描，最深三层；重名时先给出的目录优先。不传时，先使用从工作目录向上直到 Git 仓库根目录之间所有已存在的 `.agents/skills` 目录（离得近的优先；不在仓库内时只检查工作目录），再加上二进制文件旁的 `skills` 目录（不存在则创建）。二进制文件旁的这个 `skills` 目录也是 `POST /api/skills` 上传的技能落地之处；服务端始终最先扫描它，传入 `--skills-dir` 后也照样扫描，因此其中的技能在与任何其他目录重名时优先。显式给出的目录只取代 `.agents/skills` 这些默认值，个人/全局技能目录永远不会被自动加载。传入的路径不存在会在启动时报错。环境变量：`TS_SKILLS_DIR`（以路径分隔符分隔的列表）。 |
| `--skill <name>` | 让某个技能对所有未自行指定技能的 Web UI 请求生效，以及对要求技能（`"skills_discovery": true`）但未自行点名的 API 请求生效。可重复。请求体里的 `skills` 数组会覆盖它。 |
| `--list-skills` | 打印技能注册表——名称、描述、文件、告警与加载错误——然后退出。 |
| `--no-skills` | 关闭 Agent Skills：不向模型提供任何技能，`/v1/skills` 与 `/api/skills` 路由根本不会被映射；携带 `skills` 的 OpenAI、Responses 或 Ollama 聊天请求会被以 HTTP 400（`Agent skills are disabled on this server (--no-skills).`）拒绝，而不是被静默忽略。环境变量：`TS_NO_SKILLS`（非 `0` 即视为开启）。与 `--skills-dir`、`--skill`、`--skills-allow-exec` 或 `--skills-allow-network` 同时给出时启动会被拒绝；与 `--config` 文件中的条目冲突时以命令行一方为准，因此 `--skills-dir` 可以为关闭了技能的预设重新开启技能（见 `config/README.md`）。 |
| `--skills-no-discovery` | 不向模型展示未被选中的技能，于是每个 Web UI 请求只看得到它自己点名的技能。按请求粒度可用 `"skills_discovery": false` 达到同样效果。API 端点（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama`）上的请求除非发送 `"skills_discovery": true`，否则只看得到它点名的技能。 |
| `--skills-allow-exec` | 允许 `skills_run`。**默认关闭。在共享服务器上，这就是一个远程代码执行入口**——技能是别人上传的内容，而决定要不要运行其中某个脚本的，是一个正在读同一个人写的 Markdown 的模型。脚本只经已知解释器直接运行，不经过 shell；工作目录是当前 Web 会话或私有 OpenAI/Ollama 请求工作区（未开启代码执行时为单次调用 scratch 目录），技能目录只读。默认的 required 沙箱在无法提供安全操作系统隔离时拒绝执行。环境变量：`TS_SKILLS_ALLOW_EXEC`（非 `0` 即视为开启）。 |
| `--skills-max-rounds <n>` | 模型在必须作答前可以取用技能内容——或运行、查看并修正代码——的次数，范围 1-64（默认：`8`；开启 `--code-exec` 时为 `24`；此处显式设定的值按原样使用）。每一轮都是一次完整生成。环境变量：`TS_SKILLS_MAX_ROUNDS`。 |
| `--skills-sandbox <off\|preferred\|required>` | 对技能脚本要求多强的操作系统级隔离。`required`（默认）在没有安全沙箱的宿主机上拒绝运行；`preferred` 表示显式接受较弱隔离；`off` 只保留解释器、环境、时限与输出限制。macOS 使用 `sandbox-exec`；Linux 要求 `bwrap` 0.12.0 或更高版本。Windows Job Object 只能限制进程树，因此 `required` 会拒绝，必须显式选 `preferred` 才接受较弱隔离。环境变量：`TS_SKILLS_SANDBOX`。 |
| `--skills-allow-network` | 允许沙箱内的技能脚本联网；当前请求可达 `find-skills` 时，也启用原生 `skills_search` / `skills_inspect`，可写注册表还提供 `skills_install`。发现与安装本身不需要脚本执行权限。默认禁止。环境变量：`TS_SKILLS_ALLOW_NETWORK`。 |
| `--mcp <id[,id...]>` | 启动时开启内置 [MCP 目录（英文）](docs/mcp.md#the-built-in-catalog) 中的服务器：`filesystem`, `git`, `fetch`, `computer`, `playwright`, `memory`, `time`, `wikipedia`, `arxiv`, `exa`, `context7`, `microsoft-learn`, `deepwiki`, `huggingface`, `grep-app`, `chrome-devtools`, `markitdown`, `youtube-transcript`, `excel`, `word`, `powerpoint`, `duckdb`, `chart`, `mermaid`, `yfinance`, `akshare`, `coingecko`, `image-generation`, `image-editing`, `ffmpeg`, `calculator`, `weather`, `sequential-thinking`。可重复；可与 `--mcp-config` 同时使用（两者使用同一名字时报错）。Web UI 的 **MCP** 按钮列出目录和你自己的服务器；在本机浏览器中打开[服务端启动时在终端打印的链接（英文）](docs/mcp.md#who-may-change-servers)后，还可在服务运行时开启或关闭服务器（`GET /api/mcp`、`POST /api/mcp/{id}`），以及添加、编辑、删除、恢复和导入服务器（`PUT`/`DELETE /api/mcp/servers/{id}`、`POST /api/mcp/servers/{id}/restore`、`POST /api/mcp/servers`）；开启的服务器和添加的服务器保存在 `~/.tensorsharp/mcp-servers.json`，主机重启后会再次启动。Web UI 请求可用 `"mcp_servers": ["fetch"]` 缩小所提供的服务器范围；API 端点上的请求只有以这种方式列出服务器才得到 MCP 工具，并且只得到所列服务器的工具。环境变量：`TS_MCP`。 |
| `--mcp-config <file>` | 连接 JSON 文件中列出的 MCP 服务器，并把它们的工具与主机自带的工具一起提供给模型（与 Codex 相同）：文件采用 Claude Desktop、Cursor 和各 MCP 服务器 README 使用的 `mcpServers` 格式，本地（stdio）服务器写作 `{"mcpServers": {"playwright": {"command": "npx", "args": ["@playwright/mcp@latest", "--headless"]}}}`，远程（Streamable HTTP）服务器写作 `{"url": "https://…/mcp", "headers": {…}}`；另可设置 `env`、`cwd`、`enabledTools`、`disabledTools`、`startupTimeoutSec`（默认 30）、`toolTimeoutSec`（默认 300）和 `disabled`；值中的 `${env:NAME}` 读取该环境变量。工具名为 `mcp__<server>__<tool>`。浏览器（Playwright MCP）、桌面（computer-use 服务器）或任何提供 MCP 服务器的服务都由此成为工具。这些服务器属于运维方：它们以主机的权限运行，不在代码沙箱内；除非被过滤，它们列出的每个工具都会提供给每个提供主机工具的请求（自行运行工具循环的客户端除外）。文件格式错误会阻止启动；无法启动的服务器只产生警告且不提供工具。详见 [docs/mcp.md（英文）](docs/mcp.md)。环境变量：`TS_MCP_CONFIG`。 |
| `--code-exec` | 向模型提供 `shell`、`read_file`、`write_file` 与 `apply_patch` 工具。`shell` 执行真正的命令行并返回退出码与合并后的 stdout/stderr；`write_file` 仅用于新建文件，已有单个或多个文件的所有修改都使用 `apply_patch`。Web UI 每个聊天会话保留一个工作区；OpenAI Chat、OpenAI Responses、Anthropic Messages 与 Ollama HTTP 请求只有在要求技能（`"skills"` 或 `"skills_discovery": true`）时才获得这些工具，并在其内部工具轮次间使用一个私有工作区，响应结束后删除。macOS / Linux 上命令必须在操作系统沙箱内运行；隔离不可用时，除非运维者显式设置 `--code-exec-unconfined`，服务端会拒绝执行。Windows 始终需要这个逃生开关。联网默认另行禁止，只能用 `--code-exec-allow-network` 开启。所有内置工具都由宿主在进程内应答，不会返回给 API 客户端。默认关闭。环境变量：`TS_CODE_EXEC`（非 `0` 即视为开启）。 |
| `--code-exec-allow-install` | 允许模型把 pip / npm 包装进当前 Web 会话或 HTTP 请求工作区；需要 `--code-exec`。这项权限**不会**给模型生成的命令套接字。TensorSharp 读取并校验识别到的安装命令，用宿主构造的参数向量执行安装（预编译 wheel、禁止安装脚本；macOS 上另可在沙盒中构建纯 Python 源码包），再把 `true` 或 `false` 代回命令行。后续生成的代码仍然离线，除非另行传入 `--code-exec-allow-network`。环境变量：`TS_CODE_EXEC_ALLOW_INSTALL`。 |
| `--code-exec-allow-network` | 给予每一条模型生成的命令不受限的宿主 IP 网络访问；生成的代码可以解析 DNS、抓取 URL、跟随重定向、调用远程 API、访问局域网/回环服务并打开 IP 监听套接字。**默认关闭**，且需要 `--code-exec`。macOS 与 Linux 上的写入及主目录读取约束仍保持生效。Linux 还通过 PID 命名空间约束后代进程；macOS 子进程会继承 Seatbelt，普通进程组也会被清理，但主动脱离进程组的子进程可能在请求结束后继续运行，每次工具结果都会明确报告这一限制。macOS 仍拒绝常见的 `/private/tmp/com.apple.launchd*` 路径套接字（但保留系统运行时所需的 Mach lookup 与 DNS 必需的精确 mDNSResponder 路径套接字），Linux 仍隐藏常见的 `/run` 端点，但本地 Unix IPC 并非完整隔离边界：macOS 为兼容性保留共享临时目录内的 Unix IPC，Linux 的宿主网络命名空间可能暴露抽象套接字以及 `/run` 之外的路径名套接字。其他宿主可读文件及 IP 服务因而可能被访问并外传；远程提示词注入与不可信下载也是额外风险。只有不含凭据的宿主 HTTP/SOCKS 代理设置会在此模式下传入。宿主会把不超过 16 MiB 的自定义 CA 包只读取一次，并仅将验证过的公开证书复制到每会话只读快照，因此源路径及其相邻数据不会暴露；认证代理需使用宿主侧无凭据转发器。包名与安装域名允许列表只约束宿主识别并代办的安装；不受限的生成代码仍可直接抓取或执行制品。它与 `--code-exec-allow-install`、`--skills-allow-network` 都相互独立。Windows 仍须传入 `--code-exec-unconfined`。环境变量：`TS_CODE_EXEC_ALLOW_NETWORK`（非 `0` 即视为开启）。 |
| `--code-exec-packages <list>` | 把安装限制在这些包名之内，逗号分隔；其余一律拒绝，并告诉模型允许哪些名字（默认：留空，即不限包名——且无论如何单次安装最多 16 个包）。匹配的是去掉版本后的裸名字，因此模型钉住的版本（`numpy==2.1.0`）仍然匹配名单里的 `numpy`。工具接口变成 shell 时它曾被退休，因为模型自己敲 `pip install` 时，可以用包名白名单看不见的方式写出同一个请求；如今它回来了，因为安装重新由**宿主**执行：宿主是把包名从模型的命令里读出来，而不是去运行那条命令，安装器的参数向量由宿主自己拼出，所以无论请求写成 `pip`、`pip3`、`python -m pip` 还是一个 requirements 文件，这份名单都同样生效。只有配合 `--code-exec-allow-install` 才有意义。启用 `--code-exec-allow-network` 后，该名单不是安全边界：生成代码可绕过宿主安装器，直接抓取或执行制品。 |
| `--code-exec-install-index <url>` | 让宿主代办的安装使用运维者指定的软件包索引；模型自己写出的改源参数仍会被拒绝。索引主机会自动加入安装出口允许列表；任何独立下载主机需列入 `--code-exec-install-domains`。需要 `--code-exec-allow-install`。默认：未设置。环境变量：`TS_CODE_EXEC_INSTALL_INDEX`。 |
| `--code-exec-install-domains <list>` | **宿主代为执行的装包操作**可以到达的主机，逗号分隔，可用精确名称或 `*.suffix` 通配（默认：`pypi.org,files.pythonhosted.org,registry.npmjs.org`；空值关闭钉选）。传入 `--code-exec-allow-network` 后，普通生成命令获得的是不受限主机网络访问，不受此安装域名列表约束。环境变量：`TS_CODE_EXEC_INSTALL_DOMAINS`。 |
| `--code-exec-timeout <seconds>` | 单条命令被杀死前最多可运行的秒数（默认 `120`，而不是旧程序运行器的 30 秒，因为现在装包、跑构建、跑测试用的都是同一个 shell 命令）。单次调用可以用 `timeout_ms` 要求更短或更长，上限 10 分钟；超时的命令会被停掉，但它在此之前打印的一切仍会交给模型——丢掉输出的超时只会让它闭着眼睛把命令再跑一遍。 |
| `--code-exec-temperature <number>` | 代码执行轮次可选的采样温度，范围 `0` 到 `2`；请求或运维者显式设置的采样仍优先，负值清除此覆盖。无论是否设置温度，代码轮次都会去掉内置的聊天重复惩罚。默认：未设置。 |
| `--code-exec-shell <path\|name>` | 宿主自己的选择不合适或找不到时，用哪个 shell 来执行命令。默认：macOS 与 Linux 上是 `bash`，其次 `sh`；Windows 上是 PowerShell 7（`pwsh`），其次 Windows PowerShell——在 Windows 上，PATH 里那个裸的 `bash` 会被**故意**拒绝，因为它是 WSL 启动器，经由它执行会把命令送进一个 Linux 虚拟机，而 job object 在 Windows 这一侧握住的只是那个启动器。要在那里用真正的 bash（Git Bash、MSYS2），就用这个参数指到它。模型会被告知自己正在敲的是哪一种方言，因此这一项也会改变它工具说明里的示例。 |
| `--code-exec-max-output <bytes>` | 一条命令的输出保留并展示给模型的字节数（默认 `32768`）。放不下的部分是从**中间**丢弃的，头尾都保留：构建或测试跑到最后的那一段才是失败所在，而只保留开头的截断丢掉的恰恰是最需要的那一段。 |
| `--code-exec-unconfined` | 即使操作系统无法隔离，也照样运行模型生成的命令。服务端与 CLI 都接受这一显式逃生开关。Windows 必须使用它，因而文件系统与网络访问都不受约束；不要在不受信任用户可以访问的服务端上启用。 |

**shell 是怎么被用的，又能碰到什么。** shell 负责运行程序、搜索文件与检查结果；
模型用 `read_file` 读文件，用 `write_file`（只能新建）创建文件，修改已有文件则只用
`apply_patch`，然后运行代码、读回溯再修正——这也正是开启本功能后
`--skills-max-rounds` 会从 8 升到 24 的原因。Web UI 每个聊天会话保留一个文件工作区；
要求技能（`"skills"` 或 `"skills_discovery": true`；否则得不到代码工具）的 OpenAI Chat、
OpenAI Responses、Anthropic Messages 或 Ollama HTTP 请求则在其内部工具轮次间保留一个
私有工作区，并在响应结束后删除。文件与宿主安装的软件包会在相应寿命内可用，但每次
shell 调用仍是全新的受限进程；不要依赖 virtualenv 激活状态、PATH 修改或常驻 shell
在调用之间延续。联网规则
属于宿主而不属于模型：命令默认离线，`--code-exec-allow-network` /
`TS_CODE_EXEC_ALLOW_NETWORK` 则给予每一条生成命令不受限的主机网络访问，包括
局域网/回环服务与 IP 监听套接字。macOS 与 Linux 上的写入及主目录读取约束仍保持
生效。Linux 还通过 PID 命名空间约束后代进程；macOS 子进程会继承 Seatbelt，普通
进程组也会被清理，但主动脱离进程组的子进程可能在请求结束后继续运行，每次工具结果
都会明确报告这一限制。macOS 仍拒绝常见的 `/private/tmp/com.apple.launchd*` 路径套接字（但保留系统运行时所需的 Mach lookup 与 DNS 必需的精确 mDNSResponder 路径套接字），Linux 仍隐藏常见的 `/run` 端点，但本地
Unix IPC 并非完整隔离边界：macOS 为兼容性保留共享临时目录内的 Unix IPC，Linux
的宿主网络命名空间可能暴露抽象套接字以及 `/run` 之外的路径名套接字。其他宿主
可读数据可能被外传。`--skills-allow-network` 控制技能脚本与原生技能发现，与它相互独立；装包权限同样不会打开 shell 网络。安装仍由宿主亲自
执行——宿主从每一条被识别出来的安装命令里读出工具名与包名，用自己拼出的参数
向量去调用安装器，再把
那条命令在命令行里替换掉——装成功换成 `true`，装失败换成 `false`——于是模型写在
它周围的那些操作符仍然分毫不差地是原来的意思：`&&` 后面的东西不会运行，而 `||`
后面的后备方案会运行。无论哪种情况，失败原因都会被报回来。把套接字交给安装命令
是先前的做法，它有两个无法同时堵上的窟窿：
命令行出自模型之手，于是 `--index-url` 决定了用哪个软件源；而套接字属于整行
命令，于是与安装同处一行的任何东西都共享它能到达的范围——在沙箱无法把出口钉死
在代理上的宿主机上，那个范围就是整个互联网。已退休的 `--code-exec-languages`
会在启动时被按名字拒绝，并且没有替代品可指，因为 shell 能够到达 PATH 上的每一
个解释器；于是从旧接口沿用下来的部署脚本得到的是这条报错，而不是一个被悄悄丢掉
的设置。

| 参数 | 说明 |
|---|---|
| `--video-width <px>` | Web UI 或 API 请求未提供 `width` 时，视频生成使用的默认输出宽度；别名 `--width`。这是**服务端最主要的质量杠杆**，因为 Web UI 自己不发送尺寸——不设置的话每段视频都会用模型默认值生成。MiniMax-H3 的推荐起点是 `640`（配合 `--video-height 384`）。会向上取整到模型的网格。 |
| `--video-height <px>` | 请求未提供 `height` 时的默认输出高度；别名 `--height`。只给出宽高之一时，MiniMax-H3 会按条件图片的宽高比推出另一个，这样 4:3 的照片就不会被拉成 16:9。 |
| `--video-steps <N>` | 请求未提供 `steps` 时的默认去噪步数——分辨率之后最重要的质量/时间取舍。MiniMax-H3 自身默认 `20`；`16`–`24` 明显更干净，超过 30 提升有限。想让 MiniMax-H3 少跑几步，请改用 `--lora` 加载 [Turbo 插件](#minimax-h3-turbo-插件)：它只跑蒸馏时的 8 或 4 步，所以本参数不要设置或设为该步数；其他值会在启动时被拒绝，请求自带的 `steps` 同样如此。 LTX 2.5 只接受首阶段 8 步，随后另做 3 步精修。 |
| `--video-mode <mode>` | 请求未提供 `videoMode` 时的默认条件模式：`t2v`（纯文本）、`i2v`（图片是第一帧并让它动起来）、`fl2v`（同时钉住首帧**与**末帧）、`ref`（图片是用于全新场景的身份/外观参考）。不设置时每个请求按其自身携带的输入推断，通常这就是你想要的；只提供一种模式的部署才需要固定它。 |
| `--video-frames <N>` | Web UI 或 API 请求未提供 `frames` 时，视频生成使用的默认输出帧数。会对齐到模型自己的时间网格——Wan 为 `4k+1`，其中以 24 fps 生成 `121` 帧约为五秒；MiniMax-H3 为 `17k+5`。未指定此参数时沿用模型回退值：通常为 `33`，Wan 2.2 TI2V-5B 为 `49`，MiniMax-H3 为 `22`。请求中显式提供的 `frames` 会覆盖此默认值。 LTX 2.5 默认 17 帧，必须为 `8k+1`；无效请求不会自动对齐。 |
| `--fps <N>` | Web UI 或 API 请求未提供 `fps` 时，生成的 MP4 使用的默认播放帧率。未指定此参数时沿用模型回退值：通常为 `16` fps，Wan 2.2 TI2V-5B 为 `24` fps。请求中显式提供的 `fps` 会覆盖此默认值；仅改变 FPS 会改变播放速度，而不会改变生成的帧数。以固定帧率训练的模型（MiniMax-H3，24 fps）会覆盖任何其他取值。 LTX 2.5 默认为 24 fps。 |
| `--video-vae <path>` | 覆盖解析到的视频 VAE（`wan_2.1_vae.safetensors` / `Wan2.2_VAE.safetensors`；MiniMax-H3 用 `minimax_h3_video_vae_fp16.safetensors`）。默认：在 DiT 同目录扫描，包含 `VAE/` 子目录。环境变量：`TS_VIDEO_VAE`。 LTX 2.5 需要预设的卷积视频 VAE；扩散解码器使用独立参数。 |
| `--video-text-encoder <path>` | 覆盖解析到的文本编码器（LTX 2.5 用专用 Gemma 4 safetensors；Wan 用 UMT5-XXL GGUF；MiniMax-H3 用 Qwen3-VL-32B GGUF）。环境变量：`TS_VIDEO_TEXT_ENCODER`。 |
| `--video-dit2 <path>` | 双专家模型的第二个扩散专家（Wan 2.2 A14B 中与 `--model` 配对的 high/low-noise 搭档）。两者同目录时按文件名自动解析。环境变量：`TS_VIDEO_DIT2`。 |
| `--audio-vae <path>` | 与视频联合生成音轨的模型所用的音频 VAE（`minimax_h3_audio_vae_fp32.safetensors`）。不提供时该类模型仍能出图，只是没有音频。环境变量：`TS_VIDEO_AUDIO_VAE`。 |
| `--video-upscaler <path>` | 两阶段视频模型所用的 2 倍潜变量放大器：LTX 2.5 先以输出尺寸的一半生成，再用 `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` 放大潜变量，最后以完整尺寸精修。默认：模型同目录的 `latent_upscale_models/`。环境变量：`TS_VIDEO_UPSCALER`。 |
| `--video-diffusion-vae <path>` | 可选的 LTX 2.5 扩散视频解码器（`ltx-2.5-video-vae-bf16.safetensors`）：颗粒和闪烁更少、画面更干净，但比默认的卷积 `--video-vae` 更柔和。仅支持 MLX 和 CPU；CUDA 会拒绝。默认：关闭。环境变量：`TS_VIDEO_DIFFUSION_VAE`。 |
| `--qwen-image-vae <path>` / `--qwen-image-vl <path>` / `--qwen-image-mmproj <path>` | 覆盖服务端原本在 DiT GGUF 旁找到的 Qwen-Image-2.1 伴随文件：VAE、Qwen3-VL-8B 文本编码器及其视觉投影器（编辑时需要）。启动时检查。环境变量：`TS_QWEN_IMAGE_VAE`、`TS_QWEN_IMAGE_TE`、`TS_QWEN_IMAGE_MMPROJ`。 |
| `--qwen-image-variant <base\|turbo>` | DiT GGUF 是哪一个 Qwen-Image-2.1 检查点，拼写与含义同 CLI：`turbo` 默认按 Turbo 的 8 步调度、CFG 1 采样（请求的 `steps` 只能是 8），并拒绝步数蒸馏 `--lora` 插件。作用于服务端加载的每个 Qwen-Image 模型；其他模型照常加载、不使用它，服务端会记录一条警告，与启动后加载的模型遇到它不接受的 `--lora` 插件时相同。默认：不声明——文件名含单词 `turbo` 时按 Turbo 处理，加载时会打印这一假定。启动时检查。环境变量：`TS_QWEN_IMAGE_VARIANT`。 |
| `--width <px>` / `--height <px>` | 图像请求既未指定尺寸也未指定面积时（Web UI 从不指定）Qwen-Image-2.1 的默认输出尺寸；请求自己设置了宽高或目标面积时保留它自己的几何设置。默认尺寸需要两个值都给出。不是 32 倍数的边会向下取整到 32 的倍数（最小 32），并打印一次 `[qwen-image] WARNING`；只给出一边、或值无法解析或为负数时，默认尺寸会被忽略（同样只警告一次），继续使用自动尺寸（2048×2048 面积；`cpu` 后端上为 1024×1024）。Qwen-Image 服务端在这两种情况下都会在启动时警告，但不会拒绝启动。请求本身设置的宽高仍必须是 32 的正整数倍。环境变量：`TS_QWEN_IMAGE_WIDTH` / `TS_QWEN_IMAGE_HEIGHT`。它们同时也是 `--video-width` / `--video-height` 的别名。 LTX 2.5 视频默认输出 1024×1024，宽高必须为 64 的正整数倍；见下文两阶段配方。 |
| `--lora <path>` / `--lora-scale <f>` / `--lora-config <path>` | 所承载的 Qwen-Image-2.1、MiniMax-H3（FL2VA）、MiniMax-H3-Image 或 Wan 模型的 LoRA 插件，拼写与绑定规则都与 CLI 相同（重复 `--lora` 可叠加 Qwen-Image-2.1 插件；强度与配置绑定到前一个 `--lora`）。文件在启动时检查，启动模型不接受的插件会在启动时、插件下载之前被拒绝（`--config` 仍需下载的模型在该下载完成后立即检查）；之后加载的模型不使用它不接受的插件，并记录一条写明这些插件的警告。启动日志列出这组插件（`LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): ...`）。在 Qwen-Image-2.1 上这组插件作用于每个图像请求，请求中的 `steps` / `cfg` 仍会覆盖插件的采样配方。MiniMax-H3 Turbo 插件作用于每段片段，并把 `--video-steps` 以及请求的 `steps`、`flowShift`、`sampler` 锁定为其配方。在 MiniMax-H3-Image 上这组插件作用于每张图片，加速适配器锁定请求的 `steps` 与 `cfg`，请求中的 `loras` 列表会在其图片运行前替换这组插件。见 [Qwen-Image-2.1 LoRA 插件](#qwen-image-21-lora-插件)、[MiniMax-H3 Turbo 插件](#minimax-h3-turbo-插件)与 [MiniMax-H3-Image LoRA 插件](#minimax-h3-image-lora-插件)。 |
| `--qwen-image-lora` / `--offload-cpu` | **已移除，启动时（包括作为配置文件键时）直接拒绝。** 两者只服务于早期的 Qwen-Image-Edit 流水线。`--qwen-image-lora` 由上面的 `--lora` 取代；`--offload-cpu` 没有替代项，因为 Qwen-Image-2.1 的 DiT 权重始终常驻。 |
| `--loras-dir <dir>` | 文本模型 LoRA 适配器目录；在 `/v1/chat/completions` 与 `/v1/responses` 上用 `"lora"` 按请求选择（只有单设备上的 `nemotron_h`、`mistral3`、`hunyuan-dense`、`qwen3` 与 `qwen35` / `qwen35moe`（Qwen 3.5、3.6 与 3.8）会应用；其他情况返回 400）。适配器是 llama.cpp 的 GGUF 适配器（`.gguf`，由 `convert_lora_to_gguf.py` 生成），或张量按基础 GGUF 张量名命名为 `<tensor>.lora_a` / `<tensor>.lora_b` 的 `.safetensors` 文件；训练得到的 PEFT 适配器（`base_model.model...lora_A.weight` 命名）会被拒绝，并提示使用该转换器。顶层的每个适配器都会在启动时、模型加载之后，以去掉扩展名的文件名为名称加载；加载失败的会连同原因记入日志并被跳过。`POST /v1/loras` 可以再加载，但只能是该目录内、以相对路径给出的文件（绝对路径只有位于目录内时才接受），同时最多 32 个适配器（超出返回 409）。**未配置时 `POST /v1/loras` 返回 403**：旧版本会加载服务进程可读的任意路径。该目录应只允许运维者写入。不能与 `--embeddings` 同用。环境变量：`TS_LORAS_DIR`（命令行参数优先）。见 [API_EXAMPLES](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#文本模型-lora-适配器lorav1loras)。 |
| `--temperature <f>` | 采样温度（`0` = 贪心） |
| `--top-k <N>` | Top-K 过滤（`0` = 关闭） |
| `--top-p <f>` | Nucleus 采样阈值（`1.0` = 关闭） |
| `--min-p <f>` | min-p 过滤（`0` = 关闭） |
| `--repeat-penalty <f>` | 重复惩罚（`1.0` = 无） |
| `--repeat-last-n <N>` | 重复 / presence / frequency 惩罚回看的历史长度。`0` 关闭，`-1` 使用全部历史（默认：64）。CLI 使用同样的拼写；原先 CLI 独有的 `--penalty-last-n` 已移除，两个宿主都会在启动时拒绝它（作为配置键也一样）。环境变量：`TENSORSHARP_REPEAT_LAST_N`。 |
| `--presence-penalty <f>` | 存在惩罚（`0` = 关闭） |
| `--frequency-penalty <f>` | 频率惩罚（`0` = 关闭） |
| `--seed <N>` | 随机种子（`-1` = 非确定性） |
| `--stop <string>` | 停止序列（可重复指定）。在默认的 `--sampling-precedence config` 下，请求体里的 `stop`/`stop_sequences` 会与这里的列表**合并**；在 `request` 下则完全替换。 |
| `--sampling-precedence <config\|request>` | 当请求同时携带了你在上面配置过的采样参数时，以谁为准。`config`（默认）保留你的配置值 —— VS Code Copilot Chat 等客户端会把 `temperature`/`top_p` 硬编码进每一次请求，否则就会静默覆盖你的配置；你**没有**配置过的参数仍然取请求中的值。`request` 恢复“客户端优先”。环境变量：`TENSORSHARP_SAMPLING_PRECEDENCE`。 |
| `--max-context <N>` | 托管模型要分配的上下文窗口（token 数），覆盖 GGUF 自报的长度：即 `MAX_CONTEXT` 的命令行写法（相当于 llama.cpp 的 `--ctx-size`），同时给出时以本参数为准。设了它就是**硬上限**：缓存加一个提示词步骤装得下就照办，装不下就带着具体数字拒绝加载。默认：自报长度只作**上界**，权重加载后限制到设备装得下的大小（见下文**运行时环境变量**中的 `MAX_CONTEXT`）。它不决定 KV 块池的大小（`TS_SCHED_NUM_BLOCKS`）。取值不是正整数 token 数时报配置错误（退出码 1）。 |
| `--kv-cache-dtype <type>` | 托管模型的 KV 缓存精度：`f32`、`f16`、`q8_0` 或 `q4_0`（量化缓存以微小数值漂移换取内存节省；各档位的取舍见上文 CLI 参数表）。默认：自动 —— 由后端 / 模型决定。环境变量：`KV_CACHE_DTYPE`。 |
| `--context-compaction <summarize\|drop>` | 对话超出模型上下文窗口时的处理方式。`summarize`（默认）像 OpenAI Codex 的压缩那样，让模型为最早的一部分对话写一份交接摘要，prompt 用它代替这些消息：最新的请求及其最新一轮工具调用保持原文，被摘要覆盖的部分会在摘要旁保留最新的若干条用户请求（有预算上限）；摘要按对话内容缓存，同一对话的下一个请求会复用它及其 KV 前缀，而不是重写一遍。摘要后的 prompt 再次超出窗口时，旧摘要会被并入新的摘要。`drop` 直接删除最早的轮次和工具轮次，不留任何记录（即此选项之前的行为）。摘要写不出来时（模型出错、回答为空）会打印警告并回退到 `drop`；指令与最新请求已占满窗口、摘要放不下时（放进去也会立刻被删掉）则不写摘要。保持附件文档原文的请求不会被摘要。环境变量：`TS_CONTEXT_COMPACTION`。 |
| `--prompt-attention <path>` | `--backend cuda` 上 prompt 分块注意力的算术：`int8`（能运行处的默认；其他情况为 `f16`）、`f16`（之前默认的内核，逐位一致）或 `f32acc`（各自运行什么、在哪里可用，见上文 CLI 参数表）。`int8` 会改变 issue #376 质量门槛中少数长代码窗口的结果；`--prompt-attention f16` 保持之前的数值。decode、验证与草稿行保持 16 位内核。未知取值在启动时被拒绝。环境变量：`TS_PROMPT_ATTENTION`（命令行参数优先）。 |
| `--diffusion-products <p>` | `--backend ggml_cuda` 与 `ggml_metal`（需 M5 级 GPU）上扩散模型（MiniMax-H3-Image、MiniMax-H3 视频、Qwen-Image 2.1）宽权重矩阵乘的算术：`bf16`（默认：按原样，BF16 与 Q4_K 走 cuBLAS BF16）、`int8`（DiT 的投影以旋转 INT8 乘积运行，即 ComfyUI `*_int8_convrot` 文件与 stable-diffusion.cpp `--linear-type i8` 的 ConvRot 形式：每个权重先经分块 Hadamard 矩阵旋转（每块 256 个输入），再按行舍入为 8 位，只在模型加载时做一次，并取代原存储权重驻留在设备上；每个 token 在相乘时以同样方式旋转并舍入，在 int8 Tensor Core 上运行，Metal 上则走 GPU 的张量 API：更快，但会改变图像）或 `int8-all`（`int8` 再加上 VAE 解码器的 F16 投影，仅 `ggml_cuda`）。其他后端按原样运行（会给出警告）。配置键 `diffusion-products`；设置 `TS_DIFFUSION_PRODUCTS`。取代 `TS_H3_INT8_MATMUL`（`1` 即 `int8`，`all` 即 `int8-all`），两个主机现在都会拒绝该旧变量。 |
| `--nvfp4-prompt-activations <a>` | NVFP4 模型 prompt 行权重矩阵乘的激活量化方式：`fp4`（默认，与 llama.cpp 相同：在 FP4 Tensor Core 上以 W4A4 运行）或 `q8`（W4A8：8 位激活，与默认 decode 精度相同）。在 CC 12.x GPU 上配合 `--backend cuda`（每个模型族）与 `--backend ggml_cuda`（共享解码运行时上的模型族，也覆盖其 MXFP4 矩阵乘）生效；其他情况下 `q8` 会在加载时打印一行说明它不起作用。各路径见上文 CLI 参数表。配置键 `nvfp4-prompt-activations`；没有环境变量。 |
| `--prompt-products <f16\|int8>` | `--backend ggml_metal` 上 prompt 分块与量化权重相乘时，把行舍入为 8 位（`int8`，在 M5 级 GPU 上更快）还是保持浮点（`f16`）。默认：Mistral 5、Qwen 4 与 Sophon-Realtime v2 的 thinker 为 `int8`，其他模型族为 `f16`。回复从不舍入。适用的权重见上文 CLI 参数表。未知值会在启动时被拒绝。配置键 `prompt-products`；没有环境变量。 |
| `--continuous-batching` / `--no-continuous-batching` | 启用（默认）或关闭迭代级分页批处理。启用时服务会在批内动态加入 / 抢占序列，并在实现了 `IBatchedPagedModel` 的模型上将多个序列打包到一次前向中执行。`--no-continuous-batching` 会让具备按序列路径的模型（按序列执行器上的 GLM 5.x（`glm-dsa`）、MiniMax-M3、Muse Spark）回退到按序列 KV 交换；共享解码运行时上的模型始终让每个请求在自己的 slot 上于同一批量步骤中运行，并忽略该选项。原先的第二种拼写 `--paged-batching` / `--no-paged-batching` 已移除，两个宿主都会在启动时拒绝（作为配置键也一样）。 |
| `--no-webui` | 不提供内置 Web UI；`GET /` 改为返回纯文本存活探测。所有 HTTP API 端点（含 `/uploads`）照常可用。环境变量：`TS_NO_WEBUI` |
| `--upload-max-mb <N>` | 客户端写入的单文件上限：multipart `/api/upload` 文件，以及从聊天或 Jev 请求中解码出的 base64 附件（默认：`500`）。`POST /api/upload` 的请求体上限跟随该值且不低于 500 MB，因此调大上限就能让更大的文件进来：先上传到那里，再按路径引用。其他路由保持 500 MB 的请求体上限；base64 编码后文件在线路上约增大三分之一，所以 JSON 请求中的附件无论上限多大，最多约 375 MB。环境变量：`TS_UPLOAD_MAX_MB`。 |
| `--upload-quota-mb <N>` | 上传目录的总预算——客户端上传、解码出的附件与生成的产物（编辑后的图像、视频）。会超出预算的请求在任何模型计算之前就被拒绝。默认：关闭。环境变量：`TS_UPLOAD_QUOTA_MB`。 |
| `--upload-ttl-hours <N>` | 删除上传目录中早于此小时数的文件（可带小数）。默认：关闭，因为聊天会话按路径引用附件，之后可能还会用到；服务端对不受信任的客户端开放时再启用。环境变量：`TS_UPLOAD_TTL_HOURS`。 |
| `--no-prefix-cache` | 关闭运行时的 Radix 前缀复用（它会设置 `TS_SCHED_PREFIX_CACHE=0`），也不在对外服务之前准备所有会话共享的那段提示词，不在两次启动之间保留它。默认情况下服务端会在启动时把这段提示词前向一次并保存结果，于是一个进程的第一条消息与其他消息代价相同（在一个 agent 配置上实测 21.8s → 0.7s），之后的启动会恢复它。文件保存在二进制文件旁的 `prefix-cache/<model>/` 中，每个模型最多两个；`TENSORSHARP_PREFIX_CACHE_DIR` 可以改变根目录。 |
| `--prefix-cache-isolation <lineage\|strict\|shared>` | 一个会话在共享的系统提示词和工具之后算过的内容可以给谁用。`shared`（默认）：给提示以相同内容开头的所有请求，因此在另一个会话里问同一份文档时不必重新计算（M5 Pro 上的 Qwen4-35B-A3B，8K token：首 token 从 2.4 秒降到 0.14 秒）。`lineage`：只给这个会话自己后面的请求。`strict`：在无状态 API 上不给任何请求用。回答里不会出现其他会话的文本，但在 `shared` 下，回答开始得有多快以及 `cached_tokens` 会透露是否有人发过同样的文本：**如果使用服务端的人之间不应知道这一点，请选择 `lineage`。** 它会设置 `TS_PREFIX_CACHE_ISOLATION`。见[会话之间共用](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md#会话之间共用)。 |
| `--prefill-chunk-size <N>` | 同时运行回复的一步中，每个请求的 prompt token 数。默认不设置，此时[prompt 与正在运行的回复轮流执行](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md#一步计算哪些-prompt)：先计算约三分之一秒的 prompt，再让回复单独运行一半的时间。如果回复不能停顿这么久，可设置它（例如 `256`），代价是 prompt 更慢。环境变量：`TS_SCHED_PREFILL_CHUNK`。 |
| `--spec` / `--no-spec` | 启用投机解码（默认关闭）。`--spec` 是内嵌在主干检查点里的草稿器（Qwen 3.6、Qwen 3.8 27B、[Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4_zh-cn.md)、GLM 5.2 与 GLM-5.3 的 NextN 块）以及 `--spec-type ngram` 的显式开关。只有前者会加载额外权重。以独立 GGUF 发布的草稿器只需 `--draft-model` 即可启用，显式的 `--no-spec` 则对两者都是否决。共享解码运行时还支持[并发请求的投机解码](docs/speculative_decoding.md#concurrent-requests)。草稿头每步最多提议 `--spec-draft` 个 token，主干网络用一次批量前向完成验证；起草与验证均由该请求自己的采样器（含惩罚项）驱动，输出与标准 decode 一致（验证与 decode kernel 的浮点差异足以翻转的近平局处除外，见[贪心一致性的实际含义](docs/speculative_decoding.md#what-greedy-parity-delivers)）。[Gemma 4 的独立草稿头](docs/models/gemma4_zh-cn.md#123-运行时上的草稿器)支持各个图执行器，张量并行下可改用 n-gram。`--spec` 不会关闭 Radix 前缀复用。GLM-5.3-Flash（`glm5next`）在共享解码运行时上用自带的 NextN 头起草，只在运行用它起草时加载该块，也接受 `--spec --spec-type ngram`；部分被拒时，其 KDA 状态由各验证行保存的输入提交（默认窗口 3）。跨节点时由运行最后一个阶段的驱动节点起草。环境变量：`TS_SPEC`。 |
| `--spec-type <name>` | 投机算法：`auto`（默认）/ `draft-head` / `block` / `ngram`。它从不开启投机——`--spec-draft` 与 `--spec-pmin` 也不会——因此要与 `--spec`（或 `--draft-model`）搭配；两者都没有且未设置 `TS_SPEC` 时，服务端会在启动时打印一条 WARNING，说明投机保持关闭。`ngram` 不需要任何训练权重——它在上文里找最近几个 token 曾经出现过的位置，把当时紧随其后的内容拿来当草稿，因此凡是答案大量引用输入的场景都很强。需要模型在当前设备布局下支持草稿验证。环境变量：`TS_SPEC_TYPE`。 |
| `--spec-draft <N>` | 每个投机步最多起草的 token 数（默认 `8`；块级草稿器会把它夹到自己训练时的块大小以内，在那里默认也是该块大小）。在 GGML 后端上对 Qwen 3.5 显式传入的值请保持 7 或更小：九行验证批在已移除的 `Qwen35Model` 上偏离普通贪心解码，共享运行时尚未重测。环境变量：`TS_SPEC_DRAFT`。 |
| `--spec-pmin <f>` | 草稿置信度门限，取值 `[0, 1]`；遇到第一个低于该值的 token 即停止起草，`0` 表示从不设门限。默认值按算法选择：逐 token 草稿头为 `0.15`（其 top-10 logits 上的 top-1 概率），块级草稿器为 `0.35`——后者的门限是**累积**前缀概率，因此同一个数字要严格得多，n-gram 为 `0`。环境变量：`TS_SPEC_PMIN`。 |
| `--draft-model <path>` | 投机解码草稿模型，适用于所有以独立文件发布的草稿器（GGUF；Mistral 5 也接受按原样发布的 DFlash2 `.safetensors` 文件，其 `config.json` 须在同一目录，见 [Mistral 5](docs/models/mistral5_zh-cn.md#投机解码)）：DeepSeek V4.1 的 DSpark 草稿 GGUF（见 [DeepSeek V4.1](docs/models/deepseek41_zh-cn.md#准备可选的-dspark-伴随文件)）、Muse-Glimmer 的 DFlash / DFlash2 与 Qwen 3.8 的 DFlash2 块级草稿器（见 [Muse-Glimmer](docs/models/muse-glimmer_zh-cn.md)）、Gemma 4 的 `gemma4-assistant` 逐 token 草稿头，以及 [Qwen 3.8 Flash Next 的共享 MTP 头](docs/models/qwen38-flash-next_zh-cn.md#共享-mtp-头的投机解码)（`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`，支持并发与前缀复用）。DeepSeek V4.1 各后端都可加载匹配的 `deepseek41-dspark` 或 1017 版的 `dflash` 文件。跨节点 TP 不支持 DSpark。文件自己的 `general.architecture` 决定它如何加载——操作者从不需要挑选机制；在这里给出文件本身就会启用投机，不需要再加 `--spec`，显式的 `--no-spec` 则会否决它。草稿的隐藏维度必须与目标一致（例如 12B 目标配 12B 草稿，而非 26B-A4B 草稿）；草稿不匹配或不完整会在启动时立即失败并给出修复提示。Qwen 3.6、Qwen 3.8 27B、[Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4_zh-cn.md)、GLM 5.2 与 GLM-5.3 将 NextN 块内嵌在主干 GGUF 中，不需要这个参数——它们用 `--spec`。块级草稿器每步起草一整块 token，主干用一次批量前向验证，因此贪心输出保持不变（浮点近平局处除外，见[贪心一致性的实际含义](docs/speculative_decoding.md#what-greedy-parity-delivers)）。Muse-Glimmer 和 Qwen 3.8 使用共享运行时的 [DFlash / DFlash2 草稿器](docs/speculative_decoding.md#where-it-runs)。对 Muse-Glimmer，在 `--tp N` > 1 下 DFlash / DFlash2 草稿器无法启用，因此显式给出的草稿器会让服务端启动失败（退出码 2），并提示去掉 `--draft-model`。服务端的每一行验证都用该请求自己的采样器（含惩罚项）。但在带惩罚的采样器下有一个注意点：块级草稿器一次提出整块，验证时施加的重复/存在/频率惩罚不会作用于提议本身，因此随着被惩罚的历史变长，接受率会下降；逐 token 草稿头没有这个问题，它的草稿按同一段历史施加惩罚。环境变量：`TS_SPEC_DRAFT_MODEL`。**Nemotron-H** 在这里接受以独立 GGUF 发布的 Nemotron 3.5 MTP 头（主干内嵌 NextN 块时改用 `--spec`），以及 Nemotron 3.5 Lightning 的 DFlash 与 DSpark 块级草稿器（ggml-org 仓库中的 `dflash-` / `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf`），它们以共享运行时的块级草稿图程序起草（见 [Nemotron-H](docs/models/nemotron_zh-cn.md#块级草稿器dflash--dspark)）。**GPT OSS** 接受 gpt-oss-20b DFlash 块级草稿器（EntityDeletr/gpt-oss-20b-DFlash-GGUF 中的 `gpt-oss-20b-DFlash.gguf`），它以共享运行时的块级草稿图程序起草（见 [GPT OSS](docs/models/gptoss_zh-cn.md)）。 |
| `--paged-kv` / `--no-paged-kv` / `--paged-kv-*` | **已移除，启动时（包括作为配置文件键时）直接拒绝**，与 CLI 相同（见上面的 CLI 表）：它们配置的独立分页 KV 缓存已删除。跨请求的提示词复用由 radix 前缀缓存提供（`--no-prefix-cache`）。 |
| `--redis-url <url>` | Redis 连接串（例如 `localhost:6379`），用于 Responses API 存储。它设置 `TS_RESPONSES_STORE_REDIS_URL`，把该存储移到 Redis（见 [Redis 支撑的共享状态](#redis-支撑的共享状态)）。`--help` 把它列在“Responses API store”一节；已设置的 `TS_RESPONSES_STORE_REDIS_URL` 优先，否则使用内存存储。启动日志打印 `Redis configured via --redis-url: the Responses API store uses <url>.` |
| `--otel-endpoint <url>` | 通过 OTLP 把 OpenTelemetry trace、指标和日志导出到该 collector 或看板：绝对的 `http://` 或 `https://` URL，默认使用 gRPC（通常为 4317 端口；`OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf` 时为 4318）。它设置 `OTEL_EXPORTER_OTLP_ENDPOINT`，覆盖继承来的值；其他遥测设置都是环境变量，`--config` 文件可通过其 `"environment"` 对象设置。默认：关闭。见[遥测（OpenTelemetry）](#遥测opentelemetry)。 |

请求 JSON 中的字段（如 `temperature`、`top_p`、`top_k`、`min_p`、
`repeat_penalty`、`repeat_last_n`、`presence_penalty`、`frequency_penalty`、`seed`、
`stop`/`stop_sequences`）会填充所有你**没有**在上面配置过的参数。OpenAI 端点还接受 `ignore_eos`
（定长基准测试：遇到结束 token 也继续生成直到 `max_tokens`；见 [API 参考](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#5-采样选项)）。对于你
**已经**配置过的参数，默认的 `--sampling-precedence config` 保留你的取值
并忽略请求中的值 —— 很多聊天客户端会把 `temperature`/`top_p` 硬编码进每一
次调用，终端用户无从修改，因此只有服务端未配置的参数才应由请求决定。若需
要相反的行为（客户端始终优先，也就是本参数出现之前的固定行为），请使用
`--sampling-precedence request`。

**子智能体（多智能体委派）。** 在服务端的聊天路径上——`/v1/chat/completions`、
`/v1/responses`、`/v1/messages`、Ollama 的 `/api/chat/ollama` 以及 Web UI 的 `/api/chat`——模型可以通过
五个内置工具（`spawn_agent`、`wait_agent`、`send_input`、`close_agent`、`list_agents`）
把请求中相互独立的部分交给有上限约束的子智能体，再把它们的报告汇总成一个回答。该功能
在 Web UI 的聊天中默认开启；API 端点上的请求只有发送 `"multi_agent": true` 才会获得（与宿主的技能、
代码与 MCP 工具一样，API 请求只有明确要求才会得到）。是否委派由模型自己决定，不会强制派生任何子智能体；它不依赖 `--code-exec` 或
Agent Skills。凡是会渲染工具声明且有工具解析器的模型族都会参与——Mistral 3、Hunyuan Dense
与 DiffusionGemma 除外——并且没有按模型大小的门槛。子智能体使用与父级相同的模型与采样设置，
各自持有一份 KV 状态副本；父级共享的提示词前缀会被 checkpoint，兄弟子智能体从中恢复，而不必
重新 prefill。`explorer` 与 `reviewer` 子智能体始终只读，`worker` 只有在设置了
`--agents-allow-worker-tools` 时才可写；同一请求树中的宿主工具调用逐个串行执行，客户端提供的
工具永远不会传给子智能体。Web UI 请求可以发送 `"multi_agent": false` 退出委派；任何请求都不能在宿主关闭时
打开它、不能提高任何上限，也不能开启 worker 工具。TensorAgent 同样默认启用委派；CLI 没有
子智能体。没有发布任何延迟、质量或委派率的测量数据。完整设计见
[Multiple agents](docs/multi_agent.md)（英文）。

| 参数 | 说明 |
|---|---|
| `--no-multi-agent` | 关闭委派。环境变量：`TS_NO_MULTI_AGENT`（任何非空且不为 `0` 的值）。 |
| `--agents-max-concurrent <N>` | 一个请求树中同时活跃的子智能体数，不含根（默认 `3`，范围 1-32）。 |
| `--agents-max-count <N>` | 每个请求最多创建的子智能体数（默认 `8`，范围 1-128）。 |
| `--agents-max-depth <N>` | 委派深度；根的子智能体为第 1 层，因此默认允许孙级（默认 `2`，范围 1-8）。 |
| `--agents-max-rounds <N>` | 每个子智能体单轮的工具循环轮数（默认 `8`，范围 1-64）。 |
| `--agents-max-generations <N>` | 一个请求所有后代共享的生成预算（默认 `48`，范围 1-1024）。 |
| `--agents-timeout <seconds>` | 单次子智能体运行的时限（默认 `180`，范围 1-3600）。 |
| `--agents-max-result-chars <N>` | 单份子智能体报告交还父级的字符数上限（默认 `8000`，范围 256-64000）。 |
| `--agents-allow-worker-tools` | 允许 `worker` 子智能体使用父级被允许的可写工具（shell、写文件与补丁、`skills_run`）。explorer 与 reviewer 仍然只读。默认关闭。 |

**运行时环境变量：**

| 变量 | 说明 |
|---|---|
| `BACKEND` | 未传 `--backend` 时使用的默认计算后端（`cpu`、`cuda`、`mlx`、`ggml_cpu`、`ggml_metal`、`ggml_cuda` 或 `ggml_vulkan`；默认：**自动**，见[自动选择后端](#自动选择后端)） |
| `MAX_TOKENS` | 未传 `--max-tokens` 时的最大生成长度：请求未携带上限时用它填充，请求要求更多时按它截断（默认：无上限：未携带上限的请求一直生成到结束或上下文窗口写满，也不设思考预算） |
| `MAX_CONTEXT` | 要分配的上下文窗口，覆盖 GGUF 自报的长度（CLI 和服务端的 `--max-context N` 也设置它，同时给出时以参数为准）。设了它就是**硬上限**：缓存加一整个 `n_ubatch` 的计算图装得下就照办，装不下就带着具体数字拒绝加载。不设时，自报长度只是**上界**——权重加载完之后运行时会去问各设备实际还剩多少显存，按能装下的大小定上下文，并把选中的值打印出来。GLM-5.2 自报 1,048,576 token（约 93 GiB 的 KV）；在 3x RTX PRO 6000 上按层切分选到 342,272，`--tp 3` 选到 91,136，`--n-cpu-moe 30` 选到 646,400。在 `--backend cuda` 上，共享解码运行时（其上的每个模型族：Qwen 3.5/3.6/3.8、Qwen 3.8 Flash Next、Mistral 3、Hunyuan Dense）加载时不分配窗口：每个请求都在按它自己大小创建的 slot 里运行，所以 `MAX_CONTEXT` 是单个请求能达到的最长上下文；主缓存从 1,024 个单元起步（`TS_KV_INITIAL_TOKENS` 只能让它更小，不能更大）。在 `--backend ggml_cuda` 与 `ggml_vulkan` 上同样如此，主缓存从 512 个单元起步：窗口只是上限，只有放不进显存的 MoE 在规划专家放置时才为它预留空间 |
| `TENSORSHARP_CUDA_DEVICE_BUDGET_MB` | `--backend cuda`：容量检查与分配器可使用的显存（MB）。未设置时读取独占显存：NVML（存在时才加载）约束 cuMemGetInfo——在 Windows（WDDM）上后者的总量包含共享系统内存，空闲量只计本进程；在 Windows 上，会超出独占显存的分配会先交还缓存块和已结束的会话，而不是溢出到共享内存。在 Linux 上，除非设置了该值，这一保护不启用。缺少 NVML 或 GPU 与其他进程共用时，可设为略低于独占显存。详见[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md)。 |
| `VIDEO_SAMPLE_FPS` | 输入视频作为多模态提示词时每秒抽取的帧数；基于时间的抽帧（默认：`1`）。它与视频生成的输出参数 `--fps` 无关 |
| `VIDEO_MAX_FRAMES` | 输入视频作为多模态提示词时抽取帧数的可选上限（超出时均匀降采样）；未设置或为 `0` 表示不限制（默认：不限制）。它与视频生成的输出参数 `--video-frames` 无关 |
| `PORT` / `HOST` | 未传 `--port` / `--host` 时的监听端口与绑定网卡（默认：`5000`、`0.0.0.0`） |
| `ASPNETCORE_URLS` | 当 `--port`、`--host`、`--urls`、`PORT`、`HOST` 均未设置时使用的完整监听 URL |
| `TENSORSHARP_TEMPERATURE` | 未传 `--temperature` 时的采样温度。它同样算作“运维方已配置”，因此在默认的 `--sampling-precedence config` 下也优先于请求体 |
| `TENSORSHARP_TOP_K` | 未传 `--top-k` 时的 Top-K（优先级规则同 `TENSORSHARP_TEMPERATURE`） |
| `TENSORSHARP_TOP_P` | 未传 `--top-p` 时的 Top-P（优先级规则同上） |
| `TENSORSHARP_MIN_P` | 未传 `--min-p` 时的 min-P（优先级规则同上） |
| `TENSORSHARP_REPEAT_PENALTY` | 未传 `--repeat-penalty` 时的重复惩罚（优先级规则同上） |
| `TENSORSHARP_REPEAT_LAST_N` | 未传 `--repeat-last-n` 时的惩罚窗口（优先级规则同上） |
| `TENSORSHARP_PRESENCE_PENALTY` | 未传 `--presence-penalty` 时的存在惩罚（优先级规则同上） |
| `TENSORSHARP_FREQUENCY_PENALTY` | 未传 `--frequency-penalty` 时的频率惩罚（优先级规则同上） |
| `TENSORSHARP_SEED` | 未传 `--seed` 时的随机种子（优先级规则同上） |
| `TENSORSHARP_SAMPLING_PRECEDENCE` | `config`（默认）或 `request`：服务端配置的采样参数是否优先于客户端发来的值。`--sampling-precedence` 可覆盖它 |
| `TENSORSHARP_LOG_LEVEL` | 控制台与文件日志的最低输出级别：`Trace`、`Debug`、`Information`、`Warning`、`Error`、`Critical`（默认：`Information`）。`TensorSharp.Cli` 同样识别该变量。 |
| `TENSORSHARP_LOG_DIR` | JSON-line 文件日志的写入目录（默认：`<binDir>/logs`）。`TensorSharp.Cli` 同样识别该变量。 |
| `TENSORSHARP_LOG_FILE` | 设为 `0` 可关闭文件日志，仅保留控制台输出（默认：开启）。`TensorSharp.Cli` 同样识别该变量。 |
| `OTEL_*`、`APPLICATIONINSIGHTS_CONNECTION_STRING`、`TENSORSHARP_OTEL*`、`TENSORSHARP_AZURE_MONITOR_AAD` | trace、指标和日志的 OpenTelemetry 导出，默认关闭；见[遥测（OpenTelemetry）](#遥测opentelemetry)。`TensorSharp.Cli` 同样识别这些变量。 |
| `TENSORSHARP_UPLOAD_DIR` | 上传媒体与抽取出的视频帧的存放目录（默认：`<binDir>/uploads`）；只读或固定版本的部署可将其指向应用目录之外。仅服务端识别。 |
| `TS_UPLOAD_MAX_MB` / `TS_UPLOAD_QUOTA_MB` / `TS_UPLOAD_TTL_HOURS` | 未传 `--upload-max-mb` / `--upload-quota-mb` / `--upload-ttl-hours` 时的上传单文件上限（默认 `500`）、目录配额（默认关闭）与文件保留时长（默认关闭）。仅服务端识别。 |
| `TENSORSHARP_PREFIX_CACHE_DIR` | 持久化共享前缀 checkpoint 的根目录（默认：`<binDir>/prefix-cache`，每个模型一个子目录）。仅服务端识别；`--no-prefix-cache` 会关闭持久化。 |
| `TS_NO_MULTI_AGENT` | 任何非空且不为 `0` 的值都会关闭子智能体委派，等同于 `--no-multi-agent`。仅服务端识别。 |
| `TENSORSHARP_TP_DEGREE` | 本地张量并行度（默认 `1`），等价于 `--tp N`，不能用于按层切分。不支持的架构或后端会报错。 |
| `TENSORSHARP_LAYER_SPLIT_DEGREE` | 本地按层切分的 GPU 数，等价于 `--layer-split N`。可配合节点与 peer 参数跨节点运行；不能与大于 1 的 TP 度数组合。 |
| `TENSORSHARP_LAYER_SPLIT_DEVICES` | GGML GPU 后端与 `cuda` 上本地整层切分（`--layer-split N`）的设备序号，例如共享解码运行时（Qwen 3.5 家族、Qwen 3.8 Flash Next）的切分，逗号分隔，例如 `0,2`；与 `TENSORSHARP_TP_DEVICES` 独立。原生 GLM/Muse Spark/MiniMax-M3.1 执行器请使用 `CUDA_VISIBLE_DEVICES`。 |
| `TENSORSHARP_TP_DEVICES` | 各 rank 使用的 GPU 序号（逗号分隔，例如 `0,2`；默认 `0..tp-1`）。用于 GGML 后端上的 TP。`ggml_cuda` 上 Muse Spark 与 MiniMax-M3.1 的原生 `--tp` 使用前 N 张 CUDA GPU，设置了该变量时会拒绝加载；请用 `CUDA_VISIBLE_DEVICES` 选择 GPU。 |
| `TENSORSHARP_TP_NODE_ID` | 多节点分布式张量并行中本节点的 0 起始编号。必须与 `TENSORSHARP_TP_PEERS` 一起设置。 |
| `TENSORSHARP_TP_PEERS` | 分布式 TP 集群中所有节点的 `host:port` 列表（逗号分隔，例如 `192.168.1.10:9500,192.168.1.11:9500`）。必须与 `TENSORSHARP_TP_NODE_ID` 一起设置。 |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS` | 各节点向 peer 发起连接的重试窗口（默认：`120` 秒）。若节点由人工或较慢的编排系统间隔较久启动，可调大该值。 |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS` | 从 peer 阻塞读取的单次接收超时（默认：`300` 秒）。有了它，卡住的 peer 会让集合通信直接失败，而不是挂在操作系统的 TCP keepalive（往往 2 小时以上）上。 |
| `TENSORSHARP_TP_DISABLE_P2P` | 设为 `1` 后，所有跨 GPU 传输都经主机内存中转，不使用 CUDA 点对点 DMA。速度更慢，但可复现无 P2P 硬件（A16 vGPU 配置、部分消费级显卡）的代码路径，便于定位 P2P 相关缺陷。 |
| `TENSORSHARP_TP_HOST_ALLREDUCE` | 设为 `1` 后，本地 AllReduce 走主机内存（设备→主机、求和、主机→设备），而非设备到设备路径。这是与已知可靠的多节点归约完全一致的诊断兜底路径。 |
| `TS_RESPONSES_STORE_REDIS_URL` | OpenAI Responses API 存储的 Redis 连接串。设置后由 `RedisResponsesStore` 取代内存存储。服务端参数：`--redis-url`。 |
| `DIFFUSION_STEPS` | 服务端 DiffusionGemma 每个 block 的去噪步数（默认：`48`；CLI 对应 `--diffusion-steps`） |
| `DIFFUSION_MAX_BATCH` | Web UI 扩散调度器可批处理的最大并发 DiffusionGemma 请求数（默认：`2`） |
| `TS_JEV_MAX_BODY_MB` | Jev 端点 `POST /v1/systemone` 的请求体上限，1-64（默认：`8`），因为内联图像以 base64 放在请求体里 |
| `TS_JEV_MAX_CANVAS` | Jev 回答画布的最大 token 数，8-4096（默认：`64`，同时受检查点画布宽度限制）；更大的问题结构会被拆分成多块 |
| `TS_JEV_MAX_PENDING` | 同时接纳的 Jev 请求数（含正在运行的那个），1-1024（默认：`32`）；再来的请求会收到 HTTP 529 与 `Retry-After: 1` |

**连续批处理可调参数（进程 / 模型启动时读取）**

`--continuous-batching` / `--no-continuous-batching` 会被翻译为下述变量；也可以直接在环境中设置：

| 变量 | 说明 |
|---|---|
| `TS_SCHED_DISABLE_BATCHED` | `1` 会即使模型实现了 `IBatchedPagedModel`，也强制回退到按序列 KV 交换。CLI 快捷方式是 `--no-continuous-batching`。 |
| `TS_SCHED_MAX_BATCHED_TOKENS` | 调度器每步 token 预算（默认：`4096`）。 |
| `TS_SCHED_MAX_RUNNING_SEQS` | 同时在执行的最大序列数（默认：`16`）。 |
| `TS_SCHED_PREFILL_CHUNK` | 同时运行回复的一步中，每个请求的 prompt token 数（默认不设置：prompt 与回复[轮流执行](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md#一步计算哪些-prompt)）；没有回复的步骤使用完整的批 token 预算。 |
| `TS_SCHED_SOLO_PREFILL_CHUNK` | SOLO（无争用）prompt 全新部分（start_pos = 0）的 prefill 分块大小——单个无争用请求会以大分块走融合 prefill 路径（默认：`8192`，受 `TS_SCHED_MAX_BATCHED_TOKENS` 约束）。有自己单请求步长的模型——启用流水化 prefill 的 Muse Spark：8192 token，可超过 `TS_SCHED_MAX_BATCHED_TOKENS`——在未设置该变量时自行决定步长；设置了该变量则按上述方式生效，并关闭模型自己的步长。只设置 `TS_SCHED_MAX_BATCHED_TOKENS` 不会关闭它。在 M5 级 Mac 上，Qwen4 沿用这里的步长，只是先计算其中一小部分（通常是八分之一），同时从文件读取其余 token 的 n-gram 行；设置该变量则不再有这一步。 |
| `TS_SCHED_NUM_BLOCKS` | 引擎块池的物理块数（默认：`256`）。 |
| `TS_SCHED_BLOCK_SIZE` | 引擎侧每块的 token 数（默认：只靠页面做跨请求复用的家族，即 Hunyuan Dense 与 Mistral 3，为 `16`；其余为 `256`）。 |
| `TS_SCHED_PREFIX_CACHE` | `0` 关闭跨请求的全部提示复用：Radix 前缀缓存的页面、保留的终态和共享前缀检查点。在系统提示词和工具声明之后，一个请求可以从谁的状态开始由 `--prefix-cache-isolation` 决定（见 [docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md)）。页面方面：由批处理分页步写入的页面在模型自己的分页存储中被复用（请求一开始就是分页驻留）；主机 slab 页面被恢复到线性 cache；两种可读形式都没有的页面不会被复用，改为重新 prefill。 |
| `TS_PREFIX_CACHE_ISOLATION` | `shared`（服务端的默认值）、`lineage` 或 `strict`：一个会话在系统提示词和工具之后算过的内容可以给谁用。`--prefix-cache-isolation` 会设置它；未知的值会让服务端在启动时报错退出。 |
| `TS_SCHED_STOP_REPETITION` | `0` 允许陷入重复循环的生成继续跑到 token 上限，而不是被提前结束。 |
| `TS_SCHED_DECODE_QUANTUM` | 在允许切换序列前的 token 数（默认与 block size 相同）。 |
| `TS_RETAINED_FUSED_CACHE_MAX` | 保留多少个已结束会话的终态，使前缀完全一致的续写不必重新 prefill；仅对声明支持的模型有效（Gemma 4 的 K/V；Qwen 3.5/3.6 的注意力 K/V 加 GatedDeltaNet 递归状态）。每个都钉住一份完整的按请求续写状态（默认：运行中请求上限，至少 `4`；`0` 关闭保留）。 |
| `TS_MM_EMBEDDING_CACHE_MB` | 图像/音频嵌入缓存的字节预算（默认为主机内存的 1/64，限定在 512-4096 MB）。条目以媒体内容（SHA-256）为键，因此 API 客户端每轮重发同一张图片只编码一次；超出预算后淘汰没有被进行中提示引用的最近最少使用条目。 |
| `TS_PREFIX_CHECKPOINTS_MAX` | 在所有会话共享的那段提示词末尾——系统提示词、工具、技能——保留多少个模型状态 checkpoint（默认 `4`）；每个**新**会话从其中一个的副本开始，因此只需重新 prefill 自己的那条消息。适用于 GGML 后端上的 Gemma 4，以及共享解码运行时上的 Qwen 3.5 / 3.6 / 3.8-27B 系列与 Qwen 3.8 Flash Next（只要其 slot 的递归状态可复制；多节点流水线除外）。一个提示在每个边界（系统指令、完整共享前缀）各发布一个；每个都持有该前缀的一份 K/V，Qwen 上还包括递归状态。`0` 关闭 checkpoint。 |
| `TS_KV_INITIAL_TOKENS` | 缓存创建时（加载时的主缓存，以及每个按请求的 holder）在任何请求声明预算之前先分配多少 token 的 K/V。`0`（默认）沿用引擎策略：显式设置 `MAX_CONTEXT` 时取整个窗口，否则取后端默认值；在 `--backend cuda`、`ggml_cuda` 与 `ggml_vulkan` 上，共享解码运行时的主缓存两种情况下都从一个新 slot 的大小（`cuda` 上 1,024 个单元，另两个后端 512 个）起步，因为每个请求都在自己的 slot 里运行。缓存仍会按需增长，因此内存受限的设备应把它设小——每个保留的 holder 都要按这个大小付费，主机副本与设备镜像各一份。 |
| `TS_KV_GENERATION_RESERVE_MAX` | 限制单个请求预先保留的 K/V 中属于生成的那部分（提示词 + `max_new_tokens`）。不设它时，回复长度上限达到或超过上下文窗口，就会让每个请求预留整个窗口。超过上限后缓存按需增长。`0`（默认）表示不限制。没有输出上限的请求（请求与 `--max-tokens` 都未设置）无论此值如何，都只预留提示词加 4,096 个生成 token（若此值更小则用此值），并随生成逐步扩大（每次翻倍，至多增加 32,768）；设备放不下这份扩容时，它只扩到本步所需；连这也放不下时，它保留槽位等待；所有运行中的请求都在等待时，最年轻的请求被抢占，重新接纳后重新计算其提示词与已生成的输出。只有提示词加输出在设备上单独运行也放不下的请求才会失败，并给出具体数字。 |
| `TS_KV_HOLDER_POOL_MAX` | 释放后的按请求 holder 最多可停放多少个以备复用，而不是直接释放（默认 `64`）。每个停放中的 holder 都占着它完整的 K/V 分配。 |
| `TS_MLX_MLOCK_GGUF` | 默认 `1`，通过 `mlock(2)` 把 GGUF mmap 区域钉在物理内存，避免前向之间被换出。设为 `0` 关闭（适用于进程 `memlock` rlimit 太低、或希望让 OS 自行管理分页的情况）。仅 MLX 后端。 |
| `TS_MLX_DEVICE_GREEDY` | MLX 默认启用。符合条件的贪心步骤在 Metal 上将每行 logits 归约为 token ID。设置 `TS_UNIFIED_GREEDY_PREFILL=1` 时，也可用于最后一个预填充分块。设为 `0` 可改用主机选词。 |
| `TS_MLX_MEMORY_LIMIT_MB` / `TS_MLX_CACHE_LIMIT_MB` / `TS_MLX_WIRED_LIMIT_MB` | 覆盖 MLX 分配器硬上限 / 空闲缓冲池上限 / wired 缓冲上限（兆字节）。分配器上限和 wired 上限默认为内存的 70%，并至少给 macOS 留出 min(8 GiB, 内存的四分之一)：wired 内存不会被换出，上限接近内存总量时 Mac 会卡死而不是让分配失败。空闲缓冲池上限默认 2048。 |
| `TS_MLX_EVAL_EVERY_N_LAYERS` | 解码时定期触发 `mlx_async_eval` 的层间隔，用于让 GPU 计算和宿主端排队重叠。每个 MLX 模型有自己的默认值（Gemma 4 每 4 层，Qwen 3.5 每 16 层；Nemotron-H 运行整前向计算图，不读取该变量）；该变量为所有模型统一设置。支持处可设为 `0` 关闭。 |
| `TENSORSHARP_MLX_LIBRARY` / `TENSORSHARP_MLX_LIBRARY_DIR` | 覆盖 `--backend mlx` 时 `libmlxc` 的搜索路径。 |

**MTP / 投机解码调优变量**

这些变量控制可选的投机解码路径（见 [投机解码](FEATURES_zh-cn.md#投机解码)与[设计文档](docs/speculative_decoding.md)）。`TS_SPEC_*` 为通用开关（也可由 `--spec*` CLI 参数设置）；glm-dsa 的**原生**加载器在加载时从 C++ 里读 `TS_SPEC_DRAFT`。旧的 `TS_MTP_*` 名字已被移除：设置其中任何一个都会在启动时报错，并给出对应的 `TS_SPEC_*` 名字。

| 变量 | 说明 |
|---|---|
| `TS_SPEC` | `1` 启用投机解码（默认 `0`）。CLI：`--spec` / `--no-spec`。 |
| `TS_SPEC_TYPE` | 投机算法：`auto`（默认）/ `draft-head` / `block` / `ngram`。CLI：`--spec-type`。 |
| `TS_SPEC_DRAFT` | 每个投机步最多起草的 token 数（默认 `8`）。CLI：`--spec-draft`。 |
| `TS_SPEC_PMIN` | 草稿置信度门限，取值 `[0, 1]`，`0` 表示从不设门限（默认按算法：逐 token 草稿头 `0.15`，块级 `0.35`，n-gram `0`）。CLI：`--spec-pmin`。 |
| `TS_SPEC_DRAFT_MODEL` | 以独立 GGUF 发布的草稿器路径——Gemma 4 的 `gemma4-assistant` 草稿头、DSpark 或 DFlash / DFlash2 草稿器，或 Qwen 3.8 Flash Next 的共享 MTP 头；文件的架构决定它如何加载。CLI：`--draft-model`。Qwen 3.6 / Qwen 3.8 27B / [Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4_zh-cn.md) / GLM 5.2 / GLM-5.3（内嵌 NextN）不需要它。 |

**DiffusionGemma 专属调优变量**

| 变量 | 说明 |
|---|---|

采样参数的优先级（从高到低，对应默认的 `--sampling-precedence config`）：

1. 服务端命令行参数 / 配置文件键（如 `--temperature`、`--top-p`、`--stop`）。
2. 上面列出的 `TENSORSHARP_*` 环境变量。
3. API 请求 JSON 中的字段（如 `temperature`、`top_p`、`stop`）—— 仅对第 1、2 步未设置的参数生效。
4. 已加载模型自身的推荐值：其 GGUF 中的 `general.sampling.*` 键（`temp`、`top_k`、`top_p`、`min_p`、`penalty_last_n`、`penalty_repeat`）。若文件带有其中任意键但没有 `penalty_repeat`，则不使用重复惩罚（`1.0`）。
5. `SamplingConfig` 内置默认值（`temperature=0.8`、`top_k=40`、`top_p=0.9`、`min_p=0`、`repeat_penalty=1.1`、`repeat_last_n=64`、存在/频率惩罚均为 `0`、`seed=-1`、无停止序列）。

使用 `--sampling-precedence request` 时，第 1~3 步互换：请求中出现的参数优先
于服务端参数与环境变量，其余参数仍由服务端填充。无论哪种模式，服务端 `--stop`
在 `config` 下始终生效（与请求的列表合并），在 `request` 下则被请求替换。

## 掩码图像编辑

Qwen-Image-2.1 与 MiniMax-H3-Image 可以编辑选区，同时保留源图尺寸及所有未选中的已解码 RGBA 像素。
第一张图片是编辑目标，其他图片仍作为参考。例如：

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --image photo.png --mask selection.png --mask-feather 8 --mask-crop \
    --prompt "Change the selected vase to red ceramic" --output edited.png
```

### 透明图片

对带 alpha 的图片做掩码编辑时，可用以下两个可选参数之一固定输出 alpha（都需要 `--mask`，且互斥）：

- `--mask-preserve-source-alpha`（`maskPreserveSourceAlpha: true`）精确保留源图 alpha，适合不改变轮廓的重新着色或修饰。
- `--mask-foreground-matte coverage.png`（JSON 路由的 `maskForegroundMattePath`）让选区内的 alpha 取自一张与源图同尺寸的不透明灰度 PNG。

两种模式下，文件在完全透明像素下存储的 RGB 都不会进入模型或其噪声，因此看起来相同的两个文件得到相同的编辑结果；
选区外每个像素都保持原有 RGBA。MiniMax-H3-Image 的 VAE 没有 alpha：模型看到铺在中性灰上的图片，普通掩码编辑会让选区变为不透明。
Qwen-Image-2.1 的 VAE 是 RGBA：模型看到带 alpha 的图片，普通掩码编辑本身就会编辑 alpha（可以在透明背景上画出新物体），
因此在 Qwen-Image-2.1 上很少需要 matte。详见 [Qwen-Image-2.1](docs/models/qwenimage21_zh-cn.md#透明图片) 与
[MiniMax-H3-Image](docs/models/minimax-h3-image_zh-cn.md#遮罩编辑)。

服务端 `/api/image-edit` 与 `/api/image-edit/stream` 在 JSON 中接受 `maskPath`、
`maskMode`、`maskInvert`、`maskFeather`、`maskCrop`、`maskCropPadding`。
非流式 `/api/image-edit` 还支持 multipart 上传 `mask` 文件及同名设置。
JSON 引用的文件请先通过 `/api/upload` 上传。
掩码需要支持掩码的图像模型（Qwen-Image-2.1 或 MiniMax-H3-Image）、输入图以及与源图一致的尺寸；MiniMax-H3-Image 的多参考图编辑见[其模型文档](docs/models/minimax-h3-image_zh-cn.md#遮罩编辑)。两个模型对遮罩编辑选区的采样都至多为其自身分辨率，因为结果是源图画布；MiniMax-H3-Image 中小于原图的裁剪按其自身宽高比至少以 2048×2048 像素采样，但不超过原图像素数的 4 倍。
选区语义、采样几何、API 示例与验证范围见[掩码指南](docs/models/qwenimage21_zh-cn.md#用遮罩精确编辑局部区域)。

### 保持源图尺寸

不带掩码时，编辑结果的尺寸由一个面积（自动的 2048×2048 面积，或请求的 `targetArea`）
按第一张图的宽高比决定，因此比该面积大的图片会变小，对掩码编辑得到的原尺寸结果再做编辑时
也会缩小。`--keep-source-size`（请求字段 `keepSourceSize: true`）改为返回第一张图的精确宽高：

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --image edited.png --keep-source-size \
    --prompt "Make the sky a sunset" --output edited-again.png
```

采样面积约为图片自身面积——至少 1 百万像素（参考图的条件面积），至多该编辑原本使用的面积——宽高比
近似保持（二者都按 32 像素网格取整）；与源图尺寸不同时，解码结果会缩放回源图尺寸。服务端 Web UI 与 TensorAgent 的每次编辑都会发送该字段。

## Qwen-Image-2.1 LoRA 插件

`--lora` 把一个 LoRA 加到 Qwen-Image-2.1 扩散 Transformer 上：可以是一种风格、一项编辑
能力，或者把默认 40 步换成 4–8 次 Transformer 前向的步数蒸馏适配器。`TensorSharp.Cli`
与 `TensorSharp.Server.Host` 接受同样的三个参数，拼写也相同：

| 参数 | 说明 |
|---|---|
| `--lora <path>` | 一个 LoRA 插件：LoRA `.safetensors` 文件，或 TensorSharp 插件配置 `.json`（例如 [`config/lora/`](config/lora/) 中的文件）。重复该参数可叠加多个；每个 `--lora` 开始一个新插件。 |
| `--lora-scale <f>` | 前一个 `--lora` 的强度（乘以 alpha / rank）。默认：插件配置中的 `"scale"`，否则为 `1.0`。 |
| `--lora-config <path>` | 前一个 `--lora` 的伴随配置：TensorSharp LoRA 配置（`config/lora/` 中的插件也可用于此处，提供其强度与配方，或通过 `"config"` 转交的第三方配置，而其 `weights` 项会被忽略）、PEFT `adapter_config.json`（`lora_alpha`、`alpha_pattern`、`use_rslora`）或 VideoX-Fun `pdd_config.json`。当 `--lora` 本身指定的是插件 `.json` 时，该文件已经是配置，其后的 `--lora-config` 会被拒绝。 |

`--lora-scale` 与 `--lora-config` 绑定到它前面最近的 `--lora`，后出现的值替换先出现的；
前面没有 `--lora` 时两者都是配置错误，绝不会被忽略。两个宿主都会在启动时检查每个文件，
因此拼写错误会在模型加载之前就失败。`--config` 文件中的参数会先于命令行展开，所以命令行上
的 `--lora-scale` 如果前面没有自己的 `--lora`，会绑定到配置文件中的最后一个插件。宿主通过
环境变量 `TS_LORAS` 把解析后的列表交给模型，其值是由 `{"path", "scale", "config"}` 对象
组成的 JSON 数组。

本节的插件作用于 Qwen-Image-2.1；MiniMax-H3 使用自己的 [Turbo 插件](#minimax-h3-turbo-插件)，
并拒绝这些插件。两个宿主都会在插件下载之前拒绝启动模型不接受的 `--lora`；`--config` 仍需下载的
模型，其家族会在该下载完成后立即检查，因为家族由文件头给出。服务端在启动时
记录这组插件（`LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): ...`），并把它应用到每个图像请求上；
之后加载的模型若不接受这些插件，就不使用它们，并记录一条写明它们的警告。命令行未指定插件时，
继承来的 `TS_LORAS` 接受同样的检查：模型不接受的条目会被跳过并给出警告，所列文件缺失时会
中止启动（启动模型不接受任何插件时除外）。TensorSharp.Server.Host 不提供按请求选择 LoRA；TensorAgent 有自己的已保存插件选择，从下一张图片起生效。已退役的 `--qwen-image-lora` 仍是已移除的参数，其报错
会指明 `--lora`；`TS_QWEN_IMAGE_LORA` 在加载时被拒绝，并给出同样的建议。

Qwen-Image-2.1-Turbo（`--qwen-image-variant turbo`）本身已经过步数蒸馏：带采样配方的插件
（下表中的六个步数蒸馏插件，或任何带 `"sampling"` 的配置）在加载时被拒绝并说明原因；不带
配方的插件可以加载。TensorAgent 为 Turbo 提供 Film Stills、Grainscape、Casual Phone Photo
与 Voxel Style，均保留 Turbo 的 8 步与 CFG 1；风格变化可能重画部分场景。新增两个适配器的
已在 Unsloth Q5_K_S 上验证实际图像与 TensorAgent 的生成、插件及编辑路径；Q8 的插件图像质量与延迟尚未单独验证。见
[Turbo 上的 LoRA 插件](docs/models/qwenimage21_zh-cn.md#turbo-上的-lora-插件)。

```bash
# 现成的插件：配置在首次使用时下载（并校验哈希）权重，并带上适配器的采样配方，
# 这里是 6 步、CFG 1。
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora config/lora/qwen-image-2.1-viggle-turbo.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" \
    --width 1024 --height 1024 --output turbo.png

# 任意 LoRA 文件，指定强度，并与一个随附的风格插件叠加
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora ./loras/my-style.safetensors --lora-scale 0.8 \
    --lora config/lora/qwen-image-2.1-film-stills.json \
    --prompt "A lighthouse at dusk" --output styled.png

# alpha 存放在单独 adapter_config.json 中的 PEFT 适配器
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora ./adapter/my-adapter.safetensors --lora-config ./adapter/adapter_config.json \
    --prompt "..." --output adapted.png

# 服务端把启动时的这组插件应用到每个图像请求
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/qwen-image-2.1.json \
    --lora config/lora/qwen-image-2.1-pruna-8step.json
```

**采样优先级。** 显式设置优先于插件的配方，配方又优先于模型默认值（40 步、CFG 1）。显式
设置指 CLI 上的 `--diffusion-steps` / `--cfg`，以及服务端请求中的 `steps` / `cfg`——其中
`0` 或省略表示使用配方。带 sigma 的配方只对它列出的步数有调度，因此其他步数会被拒绝并列出
支持的步数，而不是重新采样。不带 sigma 的配方只设定默认值，并沿用检查点自己的调度。两个都带
配方的插件不能叠加。每次运行都会记录解析出的配方及其 sigma
（`[lora] sampling recipe (...): 6 steps on shifted sigmas [...]`）。

**随附的插件。** [`config/lora/`](config/lora/) 中的每个文件在首次使用时把权重下载到
`${TENSORSHARP_MODELS:-<repo>/models}/qwen-image-2.1/loras`。文件注释给出了模型卡、
触发短语（如果有）与许可证；其中数个采用 Qwen Research License（非商业）。

| 插件 | 说明 | 步数 / CFG | 强度 |
|---|---|---|---|
| `qwen-image-2.1-viggle-turbo.json` | Viggle Turbo v0.2.1，DMD2 / SenseFlow 步数蒸馏 LoRA（r128 文件） | 默认 6 步，支持 4–8 步；原始 sigma 节点经过检查点的动态偏移；CFG 1 | 1.0 |
| `qwen-image-2.1-pruna-6step.json` | Pruna 6-step v0.2，步数蒸馏 LoRA，贴近基础模型自身的画面；其模型卡推荐用于编辑 | 6 步，原始 sigma 节点经过检查点的动态偏移；CFG 1 | 1.0（alpha 已折入文件） |
| `qwen-image-2.1-pruna-6step-upsampled.json` | 同时蒸馏了提示词增强器的 Pruna 6-step v0.2：简短提示词也能得到更丰富的画面，但会加入未要求的细节 | 6 步，原始 sigma 节点经过检查点的动态偏移；CFG 1 | 1.0（同上） |
| `qwen-image-2.1-pruna-8step.json` | Pruna 8-step v0.1，DMD 步数蒸馏 LoRA | 8 步，固定 sigma，不偏移；CFG 1 | 1.0（文件中 PEFT alpha 128、rank 64，实际缩放为 2） |
| `qwen-image-2.1-pruna-5step.json` | Pruna 5-step v0.1，比 8 步版本更快、质量更低 | 5 步，固定 sigma，不偏移；CFG 1 | 1.0（实际缩放为 2，同上） |
| `qwen-image-2.1-fun-acc-4step.json` | 阿里巴巴 PAI Fun-Acc，并行解码蒸馏（PDD）包：rank-64 增量、四个替换 `proj_out` 的逐步输出头，以及替换的 Q/K 与文本归一化增益。转发其 `pdd_config.json` | 4 步，包内固定网格，bf16 时间步；CFG 1 | 1.0 |
| `qwen-image-2.1-film-stills.json` | Danrisi Film Stills：电影感 35 mm 剧照风格 | 模型默认值 | 0.7 |
| `qwen-image-2.1-grainscape.json` | Danrisi Grainscape：颗粒感 35 mm 彩色负片风格 | 模型默认值 | 0.7 |
| `qwen-image-2.1-casual-phone.json` | Casual Phone Photo：随手拍摄的手机照片风格；提示词包含 `lbxstyle`、主体和场景 | 模型默认值；Turbo 为 8 步 / CFG 1 | 0.8 |
| `qwen-image-2.1-voxel-style.json` | Voxel Style：实验性照片转体素艺术；附加照片并使用 `Transform the image into a voxel style` | 模型默认值；Turbo 为 8 步 / CFG 1 | 1.0 |
| `qwen-image-2.1-fix.json` | e-n-v-y Qwen-Image-2.1-Fix：DoRA 质量修正 | 模型默认值 | 1.0 |
| `qwen-image-2.1-detail-enhancer.json` | elusarca Detail Enhancer（编辑）：细节增强、放大与修复 | 模型默认值 | 1.0 |
| `qwen-image-2.1-natural-exposure.json` | prithivMLmods Natural Exposure（编辑）：均衡、中性的曝光 | 模型默认值 | 1.0 |
| `qwen-image-2.1-anime-consistency.json` | WarmBloodAban Anime Consistency：在多次编辑间保持动漫角色一致 | 模型默认值 | 0.7 |
| `qwen-image-2.1-object-remover.json` | prithivMLmods Object Remover Bbox（编辑）：移除用红框标出的物体 | 模型默认值 | 1.0 |
| `qwen-image-2.1-object-mover.json` | prithivMLmods Object Mover Bbox（编辑）：把一个红框里的物体移到另一个红框处 | 模型默认值 | 1.0 |

**插件配置格式。** 插件是带有 `"type": "qwen-image-2.1-lora"` 的 JSON 文件。它遵循
`--config` 的约定（注释、带 `${name:-fallback}` 的 `"variables"`、相对于文件的路径），
其 `"weights"` 项是一个下载描述：文件缺失时下载并校验 SHA-256，与 `--config` 文件中的
条目相同。

```json
{
  "type": "qwen-image-2.1-lora",
  "variables": { "root": "${TENSORSHARP_MODELS:-../../models}/qwen-image-2.1/loras" },
  "weights": { "path": "${root}/my-turbo.safetensors", "urls": ["https://..."], "sha256": "..." },
  "scale": 1.0,
  "sampling": {
    "steps": 6,
    "shift": "dynamic",
    "cfg": 1.0,
    "sigmas": { "4": [1.0, 0.75, 0.5, 0.25], "6": [1.0, 0.9375, 0.875, 0.75, 0.5, 0.25] }
  }
}
```

| 键 | 含义 |
|---|---|
| `weights` | LoRA `.safetensors`：路径或下载描述（`path`、`urls`、`sha256`）。必需。 |
| `scale` | 默认强度；`--lora-scale` 会覆盖它。 |
| `alpha`、`use_rslora` | 文件本身不带 alpha 时使用的 alpha。缩放为 alpha / rank，使用 rsLoRA 时为 alpha / √rank。 |
| `sampling.steps` | 默认步数。当 `sigmas` 只定义了一个调度时可以省略。 |
| `sampling.sigmas` | 调度：一个数组（对应一种步数），或以步数为键的对象。节点位于 (0, 1] 且严格递减；末尾会追加 0。省略时沿用检查点自己的调度。 |
| `sampling.shift` | `none`（默认）：节点就是 sigma。`dynamic`：节点是原始位置，经过检查点随分辨率变化的指数偏移，但不做末端拉伸。 |
| `sampling.cfg` | 默认 CFG，至少为 1。 |
| `sampling.timestep` | `fp32`（默认）或 `bf16`，后者像 bf16 流水线那样对 Transformer 的时间步取整。 |
| `config` | 代替 `sampling`：要转发的第三方伴随配置（路径或下载描述），例如 PDD 的 `pdd_config.json`。插件只能二选一，不能同时使用。 |

**格式。** Diffusers / PEFT（`transformer.` 前缀、`lora_A` / `lora_B`、`.default` 等适配器
槽名）、ComfyUI / ai-toolkit（`diffusion_model.`）、DiffSynth / ModelScope（无前缀）、kohya
下划线命名、带或不带 `.weight` 的 `lora_down` / `lora_up`、DoRA `dora_scale`、VideoX-Fun PDD
包，以及归一化增益上的一维 `.diff` 张量。alpha 来自 `.alpha` 张量、safetensors 文件中的 PEFT
元数据或 `adapter_config.json`；都没有时 alpha 等于 rank（kohya 的 `ss_network_alpha` 训练元数据会被忽略，与 ComfyUI 和 diffusers 一致）。LoKr、LoHa、LoCon 中间因子、
文本编码器 LoRA、偏置项、二维全权重差值，以及为其他模型制作的 LoRA 都会被拒绝并给出说明。
文件中的每个张量要么被应用，要么加载失败并点出它的名字；不会静默跳过任何张量。

**运行方式。** 更新以不合并的方式应用，即 `y = W x + B (A x)`，叠加在量化的 GGUF 权重之上，
因为把蒸馏 LoRA 的微小增量合并进 Q8_0 或 Q4 权重会让其中大部分被舍入掉。它可在
`ggml_metal`、`ggml_cuda`、`ggml_vulkan` 与 `ggml_cpu` 上运行，并与前缀 KV 缓存和
`--tp N` 兼容。格式、打包方式、张量并行与限制的详细说明见
[Qwen-Image-2.1 卡片](docs/models/qwenimage21_zh-cn.md#lora-插件)。

### MiniMax-H3 Turbo 插件

`config/lora/minimax-h3-fl2v-turbo-8step.json` 与 `minimax-h3-fl2v-turbo-4step.json` 是 LightX2V
为 MiniMax-H3 FL2VA 检查点做的步数蒸馏 LoRA：一段片段只需 8 或 4 次 Transformer 前向，而不是 20 次。
各自在首次使用时下载 1.38 GB 权重（固定修订版本、校验 SHA-256、Apache-2.0）到
`${TENSORSHARP_MODELS:-<仓库>/models}/minimax-h3/loras`。

```bash
# CLI：插件的配方取代 --diffusion-steps / --flow-shift / --sampler
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-8step.json \
    --image first.png --prompt "The person smiles and waves." --output wave.mp4

# 服务端：每段片段都按插件的配方采样；请求不要带 "steps"
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-4step.json
```

| 插件 | 配方 |
|---|---|
| `minimax-h3-fl2v-turbo-8step.json` | LightX2V Turbo 8-step（FL2V v1.0，768p）：在端点包含的 linspace 网格上做 8 步 Euler，视频 shift 6、音频 shift 3、CFG 1，即发布方给出的配方 |
| `minimax-h3-fl2v-turbo-4step.json` | LightX2V Turbo 4-step（FL2V v1.2，768p）：同一网格与 shift 上的 4 步。**推断所得**：发布方没有给出 v1.2 的配方，因此在验证之前沿用其 4 步 v1.0 一行 |

与上面的 Qwen-Image-2.1 插件不同之处：

- **配方是锁定的，不是默认值。** `--diffusion-steps`、`--flow-shift`、`--sampler` 与 `--cfg`（CLI）、
  `--video-steps`（服务端）以及请求的 `steps`、`flowShift`、`sampler` 可以不设（0）或等于配方值；
  其他任何值都会被拒绝，绝不会被覆盖。两个宿主都在启动时、下载任何文件之前（包括 `--config`
  的文件）以一行 `Configuration error:` 和退出码 1 拒绝；请求则返回 400，流式路由返回
  `{done, error}` 事件。
- **只接受一个插件，且必须是插件配置。** MiniMax-H3 只接受一个 `minimax-h3-lora` 配置；裸
  `.safetensors`、Qwen-Image-2.1 插件或第二个 H3 插件都会被拒绝。`--lora <权重> --lora-config <配置>`
  只在权重文件正是该配置所指的文件时可用。
- **仅限 FL2VA。** Ref2VA 检查点（按文件名中的 `ref2va` 识别）两个都拒绝。
- **强度。** `--lora-scale` 必须 ≥ 0；不等于 1 时日志会说明该调度是在强度 1 下蒸馏的；0 则保留
  适配器各项而上投影因子为零。
- **尺寸不变。** 文生视频仍为 640×384，关键帧仍取 768p 配方画布。适配器在 768p 下训练，短边
  不是 768 的片段会记录一行说明。

sigma 网格、适配器的应用方式、后端与验证情况见
[MiniMax-H3 卡片](docs/models/minimax-h3_zh-cn.md#turbo-插件)。

### MiniMax-H3-Image LoRA 插件

MiniMax-H3-Image 接受自己类型的 LoRA 适配器 `minimax-h3-image-lora`：任意数量的**风格**适配器（各自
有自己的强度），外加至多一个**加速**（步数蒸馏）适配器，其配置固定采样方式。它们以不合并的方式叠加在
按原样存储的去噪器（bf16、Q8_0 或 Q4_K_M）之上，支持 `ggml_cuda`、`ggml_metal` 与 `ggml_cpu`。

```bash
# pDMD：2 次 Transformer 前向代替 6 次（插件的配方取代默认值）
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-image.json \
    --lora config/lora/minimax-h3-image-pdmd-2step.json \
    --prompt "..." --width 2048 --height 2048 --output fast.png

# config/lora/ 中的风格适配器，与任意 LoRA 文件按指定强度叠加
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-image.json \
    --lora config/lora/minimax-h3-image-seedreamstyle.json \
    --lora ./loras/my-style.safetensors --lora-scale 0.8 \
    --prompt "seedreamstyle. A portrait of ..." --output styled.png

# 服务器把启动时的插件组用于每张图片
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-image.json \
    --lora config/lora/minimax-h3-image-pdmd-2step.json
```

| 插件 | 说明 |
|---|---|
| `minimax-h3-image-pdmd-2step.json` | pDMD 2 步（linoyts/MiniMax-H3-Image-pDMD-2steps）：加速适配器，在 sigma `[1, 12/13, 0]` 上采样 2 步，按步序使用输出头（`by-step`），引导 1，按请求的尺寸生成；约在 1 MP 下训练。MiniMax-H3-Image 社区许可证 |
| `minimax-h3-image-pdmd-2step-comfy.json` | pDMD 2-NFE 的 ComfyUI 原生格式转换版（akhaliq/minimax-h3-image-pdmd-2step）：与 linoyts 的不是同一次训练；同样的 sigma，使用 ComfyUI 的网格区间输出头。在官方模型上它的图片带有细密网纹，生成图片请优先使用上一个插件 |
| `minimax-h3-image-seedreamstyle.json` | Seedreamstyle 6K（Nebsh/Seedreamstyle-H3-6K）：摄影风格适配器（kohya 命名，秩 16）；提示词以 `seedreamstyle.` 开头。MiniMax-H3-Image 社区许可证 |

- **文件。** 插件配置（`--lora config.json`，或在配置指向该权重时用 `--lora <权重> --lora-config <配置>`），
  或裸 `.safetensors`（风格适配器，强度为 `--lora-scale`，默认 1）。张量名可以是 diffusers PEFT
  （`[transformer.]transformer_blocks.N.attn.to_q.lora_A.weight`）、ComfyUI 原生
  （`diffusion_model.blocks.N.attn.qkv_proj.lora_A.weight`、`lora_down` / `lora_up`、可选 `.alpha`）或 kohya
  （`lora_unet_blocks_N_attn_qkv_proj.lora_down.weight`）格式；混用多种格式的文件会被拒绝。每个张量都必须被
  使用：模型没有对应位置的名字会让加载失败并说明原因（AdaLN 参数、DoRA 幅值、超出范围的块），一个文件的
  全部问题在同一条消息中列出。
- **Alpha。** diffusers：文件元数据（`alpha`、`lora_alpha` 或 PEFT 的 `lora_adapter_metadata`），否则取配置的
  `"alpha"`，否则取秩。ComfyUI 与 kohya：每个模块的 `.alpha` 张量，否则取配置的值，否则取秩（ComfyUI 的规则）。
  与文件矛盾的配置 alpha 会被拒绝。
- **加速约定被锁定。** CLI 的 `--diffusion-steps` 与 `--cfg`，以及请求中的 `steps` 与 `cfg`，可以不设或等于插件的
  值；其他值一律拒绝，从不覆盖（CLI 在启动时、下载任何内容之前；请求返回 400）。第二个加速适配器会被拒绝。
- **强度。** `--lora-scale`（否则取配置的 `"scale"`，否则为 1）乘以 alpha / rank，必须 ≥ 0。加速适配器的强度
  不为 1 时，日志会说明其调度是在强度 1 下蒸馏的。
- **切换。** 服务器启动时的插件组作用于每张图片（服务器不提供按请求选择）。为某张图片传入自己插件组的宿主
  （聊天服务的 `loras` 列表，TensorAgent 用其已保存的选择填充；它的目录里还没有 MiniMax-H3-Image 条目）
  会在该图片运行前替换插件组，先前插件组的因子与已编译的步骤会先被丢弃。

更新的应用方式、后端、验证与每步开销见
[MiniMax-H3-Image 卡片](docs/models/minimax-h3-image_zh-cn.md#lora-插件)。

## 音视频生成（LTX 2.5 Distilled）

LTX 2.5 从文本、首尾帧或带时间位置的图像关键帧联合生成视频与 48 kHz 立体声音频。
固定版本与哈希的五文件预设使用 Unsloth 的蒸馏 UD-Q4_K_XL 与逐字节相同的伴随文件镜像
（43.08 GB），无需账号或 token。可选 Ingredients 适配器与扩散解码器仍需官方访问权限。

```bash
# NVIDIA；Apple Silicon 改用 --backend mlx，并在启动时设置 MLX_ENABLE_TF32=0。
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/ltx-2.5-distilled.json --backend cuda \
  --prompt "A red toy car drives slowly along a quiet road." \
  --diffusion-seed 42 --output ltx25.mp4

# 添加首帧；--end-image 还可引导尾帧。
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/ltx-2.5-distilled.json --backend mlx \
  --image portrait.png --prompt "The person smiles and waves at the camera." \
  --diffusion-seed 42 --output wave.mp4

# 用相同预设启动浏览器界面与视频 API。
dotnet run --project TensorSharp.Server.Host -c Release -- \
  --config config/ltx-2.5-distilled.json --backend ggml_cuda
```

预设默认 **1024×1024、17 帧、24 fps**。宽高表示输出尺寸，必须为 64 的倍数；
帧数须符合 `8k+1`。两阶段配方先以半尺寸做八步 `euler_ancestral`，通过必需的
2 倍潜变量放大器后，再以完整尺寸精修三步，CFG 为 1。`--diffusion-steps 8`
指已发布的首阶段步数；任意步数、guidance 和 flow-shift 设置会被拒绝。
确定性的 `--sampler euler` 仅用于诊断。实验性 48 GB 目录档位是起点，
并非所有分辨率与时长都已证明的最低内存需求。

`cuda` / `ggml_cuda` 使用 CUDA 执行器；`mlx` / `ggml_metal` 使用 MLX；
`cpu` / `ggml_cpu` 使用直接 CPU 执行器。不支持 Vulkan 与多 GPU。
可选的 `--video-diffusion-vae` 仅支持 MLX / CPU，默认使用卷积 VAE；
`--video-upscaler` 可覆盖必需的潜变量放大器。
桌面端 MP4 音轨封装需要 `PATH` 或 `TS_FFMPEG` 中的 FFmpeg；CLI 也保存原始 WAV。
TensorAgent 的 Mac 应用使用 AVFoundation。

视频 API 接受 `imageConditions`，每项含 `imagePath` 或内联 `image`、
`frameIndex`（从零开始；`-1` 表示末帧）与 `[0,1]` 的 `strength`。
有序 `referenceImages` 默认是时间线引导；`videoMode: "ref"` 则选择需要独立
Ingredients IC-LoRA 的身份参考模式。尚不支持视频 / 音频参考和 retake。
完整设置、实测范围与性能限制见 [LTX 模型卡片](docs/models/ltx-2.5_zh-cn.md)和
[API 示例](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md)。

## 音视频生成（MiniMax-H3）

MiniMax-H3 联合生成视频与原生 32 kHz 立体声音频。两个检查点接受不同条件：

| 检查点 / 配置 | 输入 |
|---|---|
| `minimax_h3_fl2va_pruned-Q4_K.gguf` + `minimax_h3_ref2va_pruned-Q4_K.gguf` / `config/minimax-h3-fl2va.json` | 文本（`t2v`）、首帧（`i2v`）、首尾帧（`fl2v`），或身份 / 外观参考（`ref`），含图像、视频与音频 |

唯一配置会下载两个去噪器、Qwen3-VL-32B 文本编码器、视频 VAE 与音频 VAE。
编码器还需[模型卡片](docs/models/minimax-h3_zh-cn.md)中 processor 修订版本的
`vocab.json`、`merges.txt` 与 `tokenizer_config.json`。
去噪器文件名需保留 `fl2va` / `ref2va`。伴随文件可用 `--video-text-encoder`、
`--video-vae`、`--audio-vae` 和 `TS_VIDEO_TOKENIZER` 指定。
TensorAgent 随固定的模型文件下载分词器。

```bash
# 首帧被动画化；提示词描述其动作。
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/minimax-h3-fl2va.json --backend ggml_metal \
  --image portrait.png --video-mode i2v --prompt "The person smiles and waves." \
  --width 640 --height 384 --video-frames 22 --diffusion-steps 20 \
  --cfg 1 --diffusion-seed 42 --output wave.mp4

# 参考模式用参考身份生成新场景。
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/minimax-h3-fl2va.json --backend ggml_cuda \
  --video-mode ref --ref-image portrait.png \
  --prompt "<Picture 1> walks through a sunlit garden." \
  --width 640 --height 384 --video-frames 22 --diffusion-seed 42 --output garden.mp4
```

省略 `--image` / `--video-mode` 即文生视频；FL2VA 在首帧之外添加 `--end-image`
即可首尾帧生成。Ref2VA 接受最多九个 `--ref-image`，以及 `--ref-video`、
`--ref-audio` 与按索引配对的 `--ref-video-audio`；提示词使用 `<Picture 1>`、
`<Video 1>`、`<Audio 1>` 占位。检查点、模式或输入不兼容时会报错，避免静默忽略条件。

CFG 固定为 **1**；默认 **20 步**，减少基础步数以质量换速度；FL2VA 上的
[Turbo 插件](#minimax-h3-turbo-插件)则改为按其蒸馏时的 8 或 4 步采样。宽高向上对齐到 32 的倍数；
帧数对齐到 `17k+5` 网格（5、22、39……），播放固定 24 fps。
这些是输入约束；长片段的感知质量尚未确立。`--no-audio` 跳过音频解码，
仍运行训练时的联合 AV 去噪器。CLI 在 MP4 旁写 WAV；是否封装音轨取决于导出器。
可手工合并：`ffmpeg -i wave.mp4 -i wave.wav -c:v copy -c:a aac wave_with_audio.mp4`。

已实现 `ggml_metal`、`mlx`、`ggml_cuda`、`cuda`、`ggml_cpu` 与纯 C# `cpu`，
不支持多 GPU。文本精修、音频 carrier drift 与最终缩放修正后，旧的生成对比
（包括 Metal 2.4× / 1.7×）已失效。最新同精度改动前后测试
（640×384×22、20 步）中，完整进程时间在 Metal 降低 5.0%、MLX 降低 12.5%、
直接 CUDA 降低 19.0%；原生 CUDA 无明显收益。小样本包含加载 / 导出，
文件缓存状态未受控，不能建立普遍加速或跨引擎性能持平的结论；修正后的 CPU 完整生成配对仍待完成。
在 `ggml_metal` 上，让长注意力走 ggml-metal 的 tensor-API 内核（补齐 key、分块 query）后，
M5 Pro 上一次 1280×768×107、20 步的首尾帧运行从 11,553.8 秒降到 5,438.5 秒（2.12×；单次运行，
[详情](docs/models/minimax-h3_zh-cn.md#metal-上的长序列注意力)）。
实际组件、设备验证与性能边界见[当前覆盖与精度说明](docs/models/minimax-h3_zh-cn.md)。

三个共用端点为 `/api/video-generate`、`/api/video-generate/stream` 与
`/v1/videos/generations`。宿主配置接受 `--video-width`、`--video-height`、
`--video-steps`、`--video-frames` 与 `--fps` 作为请求默认值。
`GET /api/models` 声明当前检查点的条件能力。Web 聊天与 TensorAgent 根据附件选择
模式；Ref2VA 中上传的图片作为身份参考，要让它作为首帧动起来需加载 FL2VA。
字段、上传路径与响应见 [API 示例](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md)。

## 视频生成（Wan）

一个 `wan` GGUF 可以把提示词——Wan 2.2 模型还可再加一张首帧图片——变成 H.264 MP4，
`TensorSharp.Cli`、服务端的三个视频端点以及 Web UI 聊天都能驱动。Wan 是**纯视频**
家族：它声明不支持音频、不支持末帧、不支持参考条件，因此 `--end-image`、`--ref-image`、
`--ref-video`、`--ref-video-audio`、`--ref-audio`、`--audio-vae` 与 `--no-audio` 实际上
都是 MiniMax-H3 的参数——想要出片自带声音，见上文
[音视频生成（MiniMax-H3）](#音视频生成minimax-h3)。完整的架构细节见
[Wan 卡片](docs/models/wan_zh-cn.md)；本节是运维视角：该下载哪个检查点，以及哪些开关
真正影响墙钟时间。

### 选哪个检查点

| 家族 | 潜空间 | 模式 | 说明 |
|---|---|---|---|
| Wan 2.2 TI2V-5B | 48 通道、16×16×4（`Wan2.2_VAE.safetensors`） | 文生视频 + 图生视频 | 稠密 5B、24 fps、原生 720p；同分辨率下 DiT token 数约为 Wan 2.1 的 1/2.7，因此在消费级 GPU 上既最快也质量最好 |
| Wan 2.2 A14B（T2V / I2V） | 16 通道（I2V 输入 36 通道），`wan_2.1_vae.safetensors` | 文生视频 + 图生视频 | 两个 14B 专家在时间步边界切换；**两个**专家 GGUF 都必须就位（同一目录，或 `HighNoise/` + `LowNoise/`） |
| Wan 2.1 T2V（1.3B / 14B） | 16 通道，`wan_2.1_vae.safetensors` | 文生视频 | 单个 DiT |

每个家族都还需要 UMT5-XXL 文本编码器（`umt5-xxl-encoder-Q8_0.gguf`）和匹配的视频 VAE。
这三个伴随文件都会从 DiT 自身所在目录解析，包括 `VAE/`、`HighNoise/`、`LowNoise/` 这类
子目录，因此一个 `--local-dir` 就够了；`--video-vae` / `--video-text-encoder`（以及第二个 A14B 专家的
`--video-dit2`）可以覆盖搜索结果。

Wan 是唯一会直接拒绝某个后端的家族：它可以运行在 `ggml_cuda`、`ggml_vulkan`、
`ggml_metal`、`ggml_cpu`、`cuda` 与 `cpu` 上，**不支持** `--backend mlx`。`ggml_cuda`
最快（RTX 2000 Ada、Wan2.1-1.3B F16、832×480×33f、30 步：`ggml_cuda` 12.0 秒/步，
`ggml_vulkan` 17.2 秒/步，Direct `cuda` 19.3 秒/步）；`cpu` / `ggml_cpu` 仅供功能性使用。

### 提速主路径：步数蒸馏检查点

**这是整个 TensorSharp 里最大的提速手段，代价只是换一个下载。** Wan2.2-TI2V-5B 的官方配方是
50 步 × 2 次无分类器引导前向 = **100 次 DiT 前向**。步数蒸馏检查点（Turbo / Lightning /
FastWan / DMD）本身就是按无引导、少步数训练的，因此同一段视频只需 **4 次 DiT 前向**，
去噪工作量降到 1/25。

TensorSharp 从 DiT 的**文件名**识别它：不区分大小写地匹配 `turbo`、`distill`、
`lightning`、`lightx2v`、`fastwan`、`-dmd`，或显式的 `<N>steps` / `<N>_steps`（1 ≤ N ≤ 16，
显式步数优先于标记）。只有标记而没有步数时默认为 4 步。加载时控制台会打印

```
step-distilled checkpoint detected -> 4 steps, guidance off (--diffusion-steps / --cfg override)
```

因此可以从日志确认识别是否生效。这里没有任何参数——蒸馏 GGUF 就当作普通的 `--model` 传入。

在 M5 Pro（20 核 GPU、48 GB 统一内存）、`ggml_metal`、Wan2.2-TI2V-5B Q8_0、
1088×832×121f = 27 404 token、图生视频（即完整的五秒 720p 级请求）上实测：

| | 基础检查点 | **Turbo 检查点** |
|---|---|---|
| DiT 前向次数 | 100（50 步 × CFG） | **4**（4 步，无引导） |
| 每次前向 | 120.2 秒 | 120.2 秒 |
| 去噪合计 | 12 020 秒 | **481 秒** |
| VAE 解码 121 帧 | 563 秒 | 563 秒 |
| **端到端** | **约 3 小时 30 分** | **17 分 30 秒** |

这两列之间只有 `--model` 路径不同。一旦用上蒸馏检查点，瓶颈就变成 VAE 解码（约占整段
运行的 55%），而不再是 DiT。

下载方式（TI2V-5B —— 注意文件名里的版本号用的是**下划线** `Wan2_2`，与基础仓库不同）：

```bash
pip install -U huggingface_hub
hf download hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF Wan2_2-TI2V-5B-Turbo-Q8_0.gguf --local-dir models
# Turbo 仓库不含 VAE 与文本编码器——从基础仓库取
hf download QuantStack/Wan2.2-TI2V-5B-GGUF VAE/Wan2.2_VAE.safetensors --local-dir models
hf download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf --local-dir models

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf \
    --backend ggml_metal --image first_frame.png --output out.mp4 \
    --prompt "the cat runs toward the camera, cinematic tracking shot" \
    --video-frames 121 --fps 24

dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf \
    --backend ggml_metal --video-frames 121 --fps 24
```

Wan 2.2 I2V-A14B 的即插即用蒸馏 GGUF 是
[jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF](https://huggingface.co/jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF)，
它已经把蒸馏合并进两个专家，分别放在 `high_noise/` 与 `low_noise/` 下；两个都下载，
`--model` 指向其中任意一个即可。该仓库同样不含 VAE 与文本编码器，因此
`VAE/Wan2.1_VAE.safetensors` 取自
[QuantStack/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF)，
UMT5-XXL 编码器同上。

同样的蒸馏也能以 LoRA 形式在基础检查点上不合并地运行：在 Wan2.2-TI2V-5B 上使用
`--lora config/lora/wan-2.2-ti2v-5b-turbo.json`，在 Wan2.2-I2V-A14B 的两个专家上使用
`--lora config/lora/wan-2.2-i2v-a14b-lightning-high.json --lora config/lora/wan-2.2-i2v-a14b-lightning-low.json`
（[lightx2v/Wan2.2-Lightning](https://huggingface.co/lightx2v/Wan2.2-Lightning)）。
两者都会切换为 4 步并关闭引导。见 [Wan LoRA 插件](docs/models/wan_zh-cn.md#lora-插件)。

### `--cfg-cache-stride`（仅基础检查点）

一次带引导的去噪步是 `v = v_cond + (cfg-1)·d`，其中 `d = v_cond - v_uncond`。引导方向 `d`
在整个调度上的变化远比 `v` 缓慢，因此 `--cfg-cache-stride N` 让无条件前向每 `N` 步只跑
一次，中间各步复用缓存的 `d`。在 50 步下，`2` 只跑 100 次前向中的 77 次（**1.30×**），
`3` 跑 70 次（**1.43×**）。前三步与最后一步始终重新计算 `d`。服务端 JSON 字段：
`"cfgCacheStride": 2`。

这是一种近似——需要严格对齐参考样本时请关闭；在步数蒸馏检查点上也没有意义，因为它们本来
就无引导运行（cfg ≤ 1.0 时缓存会被自动禁用）。

### 让一个大请求变便宜，按收益排序

1. **换用步数蒸馏检查点。** 100 次 DiT 前向变成 4 次，收益远超其他所有手段。
2. **减少帧数。** 121 → 61 大约把注意力工作量降到 1/4（token 数是
   `latent_frames × (h/2) × (w/2)`，自注意力是 `O(tokens²)`），VAE 解码减半。
3. **减小画面面积**——但不要低于 Wan 的训练分辨率。低于约 0.3 MP 后模型进入分布外，
   视频会变*差*而不只是变便宜，管线也会给出警告。Wan 在 480p（832×480）与
   720p（1280×704）上训练，所以请在受支持的尺寸上生成，再事后缩小。
4. **减少步数**，仅限基础检查点——30 步相对官方 50 步在观感上很接近，成本降到 1/1.7。
5. **`--cfg-cache-stride 2` 或 `3`**——1.30× / 1.43×，仅限基础检查点。

同一台 M5 Pro、同一个 Turbo 检查点与输入图，分辨率与墙钟时间的关系：

| 输出 | Token 数 | 去噪 | VAE 解码 | **合计** |
|---|---|---|---|---|
| 736×544 × 81f（3.4 秒，480p 级） | 8 211 | 84 秒 | 159 秒 | **4 分 09 秒** |
| 736×544 × 121f（5 秒，480p 级） | 12 121 | 137 秒 | 237 秒 | **6 分 19 秒** |
| 1088×832 × 121f（5 秒，720p 级） | 27 404 | 481 秒 | 563 秒 | **17 分 30 秒** |

480p（约 0.4 MP）是 Wan *训练过*的分辨率，因此前两行属于分布内，而不是降级模式——当你
只能接受几分钟时，就该选它。

### 服务端默认值

`--video-frames N` 与 `--fps N` 为 Web UI 和三个视频端点设置服务端级**默认值**，不是上限；
请求中提供的 `frames` 或 `fps` 会各自独立覆盖。两者都不提供时使用模型配方：Wan2.2-TI2V
为 49 帧 / 24 fps，其余为 33 帧 / 16 fps。帧数会对齐到 VAE 的 `4k+1` 时序网格。改变时长
时请保持模型原生 FPS 而调整帧数——只改 FPS 只会改变播放速度。

### 其他 Wan 开关

这些开关用于 A/B 与调试，除注明外都会让速度变慢。`TS_WAN_VAE_MPS_CONV=0` 在 Metal 上恢复 ggml 的 im2col+GEMM 卷积下降路径（MPSGraph 是默认
值，把 736×544×81f 的 VAE 解码从 159 秒降到 80 秒）；`TS_WAN_VAE_GEMM_MAX_MB` 设置 im2col
预算，`TS_WAN_VAE_TILE=0` 关闭分块；`TS_WAN_HEARTBEAT_S` 设置进度心跳间隔（默认 30 秒，
`0` 静默）；`TS_FFMPEG` 指定用于近无损 CRF 17 H.264 导出的 `ffmpeg`。

之前 Wan 流水线的 DiT 开关**已移除，启动时会被拒绝**：`TS_WAN_DIT_CAPTURE`、
`TS_WAN_DIT_FLASH`、`TS_WAN_DIT_KV_F16`、`TS_WAN_DIT_FFN_CHUNK_MB`、`TS_WAN_DIT_TRACE`、
`TS_WAN_DIT_MAX_LAYERS`、`TS_WAN_NO_RESIDENT`、`TS_WAN_DIRECT_FUSED_ATTN`、
`TS_WAN_DIRECT_TIMING` 与 `TS_WAN_DEBUG_DUMP`。Wan 现在运行在共享扩散运行时上，保留了
它们各自的默认行为：常驻图、基于 F16 K/V 的 flash attention、256 MB 的前馈分块、
常驻权重，以及直连后端的注意力路由。

## 在 ComfyUI 中生成

[`examples/comfyui/`](examples/comfyui/README.md)（英文）是一个 ComfyUI 自定义节点包，可在
ComfyUI 工作流中运行上述视频与图像生成。它的节点按 `config/` 中的预设启动服务器，把每次生成
发送到服务器的流式接口，支持 ComfyUI 的进度条和取消，并以 ComfyUI 类型返回带音轨的视频、
最后一帧以及生成的图片。ComfyUI 本身无需修改。

## 混合专家 CPU 卸载（`--n-cpu-moe`）

大型 MoE 模型几乎所有权重都花在路由专家上，而每个 token 只激活其中很小一部分
——Qwen3.6-35B-A3B 有约 11 GB 权重，活跃参数却只有约 3B。`--n-cpu-moe N` 把前 N
层的路由专家留在系统内存里，注意力、各个 norm、路由器以及始终活跃的共享专家仍留
在加速器上。因此 `--n-cpu-moe` 的含义是「这些专家不驻留显存」，而不是「这些专家在
CPU 上做矩阵乘」。它们究竟在哪里被相乘，取决于批大小：

* **Decode（单 token，或任何小于 `TS_HOST_MOE_DEVICE_MIN_BATCH` 的批，默认 128）。**
  由主机做乘法，直接从 GGUF 的 mmap 零拷贝读取量化块。一个 token 只会碰到
  `n_expert_used` 个专家，因此每层只有几 MB 的内存流量，而一次上传要花掉几百 MB。
* **Prefill（真正成批时）。** 专家会为这一张图**流式**送到加速器上并在那里相乘，
  随后暂存内存被下一层复用——它们始终不会常驻。512 token 的批会把这次上传摊薄到
  批内每个 token 上，而算术正是 GPU 的用武之地。llama.cpp 的调度器也是同样的判断
  （`ggml_backend_sched` 会把权重位于主机缓冲区的算子在超过
  `op_offload_min_batch_size` 时送回 GPU）。

有三点让流式这一侧变得很快，这也是 TensorSharp 的卸载 prefill 在相同文件上比
llama.cpp 快数倍的原因：

1. **主机页被锁定。** 从可分页的 mmap 里做拷贝无法 DMA——驱动会通过一小块固定内存
   中转。对专家区间调用 `cudaHostRegister` 一次性花费约 65 ms/GiB，却把 PCIe 5.0
   x16 上的传输从 9.3 GB/s 提升到 55.6 GB/s。用 `TS_HOST_MOE_PIN=0` 关闭，用
   `TS_HOST_MOE_PIN_MAX_MB` 设上限（默认为 cgroup/主机内存上限的 60%）。
2. **只发送这一批实际路由到的专家**，并按连续区段分组——和 llama.cpp 调度器用
   已用专家位图玩的是同一个把戏。512 token 时较大的专家池只会被部分覆盖，而在投机
   验证与轻负载服务产生的小批下，这项节省相当可观。`TS_HOST_MOE_EXPERT_FILTER=0`
   恢复整栈上传。
3. **拷贝是异步下发的**，走后端自己的 stream，并且随图一次同步，而不是每层同步三次。

被卸载的层仍然留在整模型融合图里：加速器在每个卸载层的路由器之后暂停，专家被相乘
（在主机上，或用流式送达的权重在加速器上），结果再交回，之后下一段才继续运行。token
里的其他一切——注意力、共享或稠密 FFN、LM head——仍然是一次图提交。这对
Qwen3.5/3.6、Gemma 4 MoE 与 DiffusionGemma 都成立；Gemma 4 MoE 的 prefill
图也按同样方式分段，而 DiffusionGemma 的块级 decode 会一次性把整块画布位置交给主机，
因此它卸载出去的是 GEMM 而不是 matvec。Qwen3.5/3.6 的 prefill 图同样分段，并且它和
Gemma 4 MoE 在张量并行下也保留融合图（见下文 `--tp` 说明）。共享解码运行时上的
Nemotron-H 同样在每个卸载层处暂停它这一步的计算图，单设备与 `--layer-split` 各阶段都可以；
在设备不是主机的张量执行器上，宽于 16 行的提示块会为这一步把选中的专家流式送到设备。
`--tp N` 下它拒绝卸载。同样运行在共享解码运行时上的 GPT-OSS 在所有后端上也这样暂停它这一步的
计算图，单设备与 `--layer-split` 各阶段都可以；直接 `cuda` 让这一步留在设备上：decode 行与短块
通过门铃交给主机计算，32 行及以上的提示块则预取下一层的主机专家。`--tp N` 下它同样拒绝卸载；见
[gptoss_zh-cn.md](docs/models/gptoss_zh-cn.md)。

在 2 × Xeon 6952P + RTX PRO 6000 Blackwell（PCIe 5.0 x16）上实测，**pp8192 /
tg128**，显存为每进程峰值。与 llama.cpp 的完整对比——两种提示长度、每个模型五个卸载
深度，以及跨两张 GPU 的 DeepSeek V4 Flash（其支持已于 2026-12-04 移除，故此处不列其行）——见
[docs/moe_cpu_offload_benchmark.md](docs/moe_cpu_offload_benchmark.md)：

| 模型 | 设置 | 峰值显存 | Prefill | Decode |
| --- | --- | --- | --- | --- |
| gemma-4-26B-A4B (UD-IQ4_XS) | 默认 | 16.4 GiB | 11,274 tok/s | 161 tok/s |
| | `--n-cpu-moe 8` | 15.4 GiB | 6,500 tok/s | 80 tok/s |
| | `--n-cpu-moe 16` | 13.8 GiB | 4,888 tok/s | 55 tok/s |
| | `--cpu-moe`（30 层） | 10.8 GiB | 3,072 tok/s | 40 tok/s |
| Qwen3.5-35B-A3B (UD-IQ4_XS) | 默认 | 19.4 GiB | 9,405 tok/s | 160 tok/s |
| | `--n-cpu-moe 24` | 15.1 GiB | 5,259 tok/s | 52 tok/s |
| | `--cpu-moe`（48 层） | 11.3 GiB | 3,709 tok/s | 39 tok/s |
| gpt-oss-20b (Q8_0/MXFP4) | 默认 | 12.9 GiB | 12,925 tok/s | 213 tok/s |
| | `--n-cpu-moe 12` | 9.2 GiB | 6,394 tok/s | 52 tok/s |
| | `--cpu-moe`（24 层） | 4.7 GiB | 3,798 tok/s | 28 tok/s |

本表与下方笔记本表中的 gpt-oss-20b 各行是在旧 GPT-OSS 模型上测得的，该模型已于 2026-11 删除；
共享解码运行时上的卸载测量见 [gptoss_zh-cn.md](docs/models/gptoss_zh-cn.md)。

在三个对照模型上，每一个卸载深度的 prefill 都是 llama.cpp 的 **4.5–10.9×**，decode
是 **2.5–4.5×**。峰值显存高于 llama.cpp（常驻时 1.1×，完全卸载时最高 3.5×）——详见
报告中的显存说明。

在 gemma-4-26B-A4B 上，任何卸载深度下的贪心输出都是 **token 一致**的。

同一功能在笔记本上的小机器画面（RTX 3080 Laptop 16 GB / i7-11800H，生成 96 个
token）——注意卸载配置离这张卡的 16 GB 有多远，以及 GPT-OSS 与 DiffusionGemma 的基线
本来就越过了 WDDM 的溢出阈值，这正是卸载在那里既能减小占用又能**提速**的原因：

| 模型 | 设置 | 峰值显存 | Prefill | Decode |
| --- | --- | --- | --- | --- |
| gemma-4-26B-A4B (Q4_K_XL) | 默认 | 16.1 GB | 190 tok/s | 39.7 tok/s |
| | `--n-cpu-moe 8` | 13.1 GB | 52 tok/s | 38.6 tok/s |
| | `--n-cpu-moe 16` | 10.2 GB | 24 tok/s | 21.6 tok/s |
| | `--cpu-moe`（30 层） | 4.8 GB | 15 tok/s | 17.7 tok/s |
| gpt-oss-20b (Q8_0) | 默认 | 16.2 GB | 2.7 tok/s | 0.3 tok/s |
| | `--n-cpu-moe 12` | 14.0 GB | 58 tok/s | 25.4 tok/s |
| | `--cpu-moe`（24 层） | 2.9 GB | 29 tok/s | 12.1 tok/s |
| diffusiongemma-26B-A4B (Q4_K_M) | 默认 | 16.0 GB | — | 1709 ms/步 |
| | `--n-cpu-moe 16` | 9.8 GB | — | 2287 ms/步 |
| | `--cpu-moe`（30 层） | 3.0 GB | — | 4697 ms/步 |

（上面这些笔记本 prefill 数字早于流式专家路径；同样的配置现在要快好几倍。）

注意事项：

* **选能装下的最小 N。** 每卸载一层都要付出 decode 吞吐的代价，因此只卸载刚好够
  腾出 KV 缓存所需显存的层数。
* **按比例算，decode 付出的代价最大。** 提示处理会把专家流式送到加速器上，与常驻
  运行相差不大；decode 则受限于主机每层从内存里读取 `n_expert_used` 个专家的速度，
  吞吐就消耗在这里。
* **工作线程数上限是 64。** decode 侧的矩阵乘只有一个 token 宽——是内存受限、每个
  算子后都有一次栅栏的工作——因此超过几十个线程之后，每多一个 worker 只是多一个栅栏
  参与者，在双路主机上还会增加跨 socket 流量。在 2× Xeon 6952P（192 核 / 384 线程）
  上用 gemma-4-26B `--cpu-moe` 实测，30 个卸载层的主机矩阵乘耗时（毫秒）：8 线程 45、
  16 线程 35、32 线程 17.6、64 线程 17.3、96 线程 26、192 线程 120。可用
  `--cpu-moe-threads N` 覆盖。
* **路由仍在加速器上**，因此专家的选择与权重与完全常驻路径挑出来的完全一致。
* **整模型融合图会被保留。** Qwen3.5/3.6、Gemma 4 MoE、GPT-OSS 与 DiffusionGemma
  各自把一整个 token（DiffusionGemma 是一整块画布）作为**单张**加速器图运行，卸载不会
  放弃这一点。每个卸载层的专家矩阵乘被从图里切出去；其余的一切——注意力、norm、路由器、
  共享/稠密 FFN 与 LM head——依然融合运行，加速器只在把该层的路由专家工作交给主机时暂停。
  Gemma 4 MoE 的 **prefill** 图也按同样方式分段，因此一个提示分块仍然是一次派发，
  而主机对块内每个 token 做的是真正的 GEMM。
* **Nemotron-H 同样保留它这一步的计算图。** 在共享解码运行时上，Nemotron 的每一步都是一张图；
  卸载层的路由专家在主机上计算（一次投影、ReLU^2，再 down），router、专家选择、latent
  投影与共享专家留在设备上。单设备与 `--layer-split` 各阶段在所有后端上都可用，`--tp` 下拒绝。
  在一张 A40 上卸载全部 MoE 层实测：Nemotron 3.5 Lightning Q4_0 在 `ggml_cuda` 上峰值显存
  3.7 GB（常驻时 18.8 GB，decode 143.2 -> 32.8 tok/s），Bolt-24GB 为 6.5 GB（decode 70.8 -> 16.3
  tok/s）；见 [nemotron_zh-cn.md §10](docs/models/nemotron_zh-cn.md#10-专家卸载--n-cpu-moe----cpu-moe)。
* **可与张量并行组合。** 在 `--tp N` 下，卸载层的接缝被并入各 rank 已有的 AllReduce
  分段调度中，因此多 rank 融合图得以保留——Qwen3.5/3.6 与 Gemma 4 MoE 的 decode 与
  prefill 都保持融合。每个卸载层只在主机上、对未切分的专家栈**求值一次**：主机专家后端
  是单一线程池，把那次矩阵乘按 rank 拆开只会在它上面串行，还要各自多付一次下载。随后
  这唯一的结果会被放置到使图自身的归约落在单 GPU 数值上的位置（该层输出会喂给后续
  AllReduce 时只放 rank 0，否则每个 rank 都放）。在 2× L4 24 GB 上实测（短提示，
  prefill 512 / decode 64）：

  | 模型 | 设置 | 常驻权重（GPU0 + GPU1） | Prefill | Decode |
  | --- | --- | --- | --- | --- |
  | Qwen3.5-35B-A3B (UD-IQ4_XS) | `--tp 2` | 9397 + 8032 MB | 1942 tok/s | 76.5 tok/s |
  | | `--tp 2 --cpu-moe` | 2277 + 912 MB | 66 tok/s | 17.8 tok/s |
  | gemma-4-26B-A4B (UD-IQ4_XS) | `--tp 2` | 6835 + 6087 MB | 3062 tok/s | 59.7 tok/s |
  | | `--tp 2 --n-cpu-moe 8` | 5459 + 4711 MB | 217 tok/s | 36.5 tok/s |
  | | `--tp 2 --cpu-moe` | 1588 + 840 MB | 60 tok/s | 13.2 tok/s |

  在 Gemma 4 上，贪心输出在大多数提示下与不带卸载的同一次 `--tp N` 运行逐字节一致，
  其余提示下也能一致数百个字符，之后走向一个等价的结尾；Qwen3.5 同样能跟随常驻运行
  到一个改写点。两者都是确定性的——差异来自主机专家矩阵乘的激活量化，在单 GPU 上
  约为 1–5% 的相对差异。纯 C# 的 `cuda`
  后端没有主机 MoE 接缝，因此在那里使用 `--tp N --cpu-moe` 会打印
  `[moe-offload] WARNING` 并让专家保持常驻。
* **GLM-5.2 / GLM-5.3（`glm-dsa`）的卸载专家直接从映射里取。** 原生 glm-dsa 执行器把留在主机上的路由专家
  保持在 GGUF 的 mmap 里就地做乘法，而不是先拷进一块私有缓冲
  （`TS_GLM_MOE_MMAP=0` 则改为拷贝），正是这一点让「卸载一个 744B 模型的 30 层」
  在加载时几乎不花时间，而不是一次 100 GB 的 memcpy。它也能与 `--tp` 叠加：被卸载
  的层保持专家完整，由 rank 0 求值。在 3x RTX PRO 6000、GLM-5.2 UD-IQ2_XXS、
  prefill 2048 / decode 64 上实测：`--n-cpu-moe 30` 为 94.7 / 16.4 tok/s，全部常驻
  时为 915.9 / 43.9。这里卸载买到的是「装得下」而不是速度——它腾出的显存把可用
  上下文从 342,272 抬到了 646,400 token。
* **Qwen 3.8 Flash Next 在 Apple 芯片上自行规划卸载。** 它的 UD-Q2_K_XL 文件有
  79.6 GB：46.0 GB 路由专家，外加 28.8 GB 的 n-gram 表。未设置时，`ggml_metal` 会在
  同时满足 Metal 工作集与被卸载层页缓存所需内存的前提下，把整层专家留在 GPU 上，卸载
  最前面的若干层，并打印计划（`[moe-offload] qwen4exp (planned): ...`）；
  `--n-cpu-moe N` 可覆盖它。超过这个点再多常驻也不会更快：常驻的一层要占住全部 512 个
  专家，不论用到与否。n-gram 表从不上传；每个 token 的 16 行按需读取，带随机访问提示，
  并行完成。在 M5 Pro（48 GB）上同一会话实测随机 token 的 pp512 / tg128：自动规划的切分
  （15 层专家在 GPU 上）为 147.6 / 21.1 tok/s，16 层为 153.4 / 21.2，此后每多一层 decode
  都更慢（18 / 20 / 22 层为 20.6 / 20.3 / 19.0）；同一台 Mac 上 llama.cpp 的最佳配置
  （纯 CPU、12 线程、不做 op offload）为 50.07 / 22.55 tok/s。
  真实文本（1,818 token 提示词、贪心生成 256 个 token）上 prefill 109.4-115.5 tok/s、
  decode 12.8-12.9 tok/s，llama-server 为 20.4-22.4 与 13.00-13.24（加 `--no-op-offload`
  时为 28.8-31.6 与 11.94-12.48）。详见[模型卡片](docs/models/qwen38-flash-next_zh-cn.md#超出内存运行)。
* **Muse Spark 逐个放置专家栈。** 在它的原生执行器上，`TS_MUSE_SPARK_CPU_MOE=auto` 会以一个
  使主机字节最少的规划取代 `--n-cpu-moe`：每层的稠密权重留在该层所在的 GPU，gate、up、down
  三个专家栈各自独立放置，使落到主机上的字节尽可能少。启动日志会列出主机上的专家栈
  （`6,7,...,18:gu,...,45:d`）。在有两个及以上 NUMA 节点的主机上，主机专家栈会被复制到固定绑核的
  工作线程本地的内存中（`TS_MUSE_SPARK_HOST_NUMA=0` 则保留 GGUF 映射）；在双路测试主机上，这让主机
  专家带宽从约 100 GB/s 提升到 165-174 GB/s。2-16 个 token 的批次通过一个静态行内核计算主机专家，
  结果与 ggml 逐位一致。有主机专家时
  自动流水化 prefill 不会开启；当前的对比（十张 A40，专家全部在显存中）见 [llama.cpp 对比报告](docs/perf/muse-spark-vs-llama-cpp.md)（英文）。详见
  [模型卡片](docs/models/muse-spark_zh-cn.md#原生整模型执行器)。
* **MiniMax-M3.1 把稠密层也计入层数。** 在它的原生执行器上，`--n-cpu-moe N` 与 llama.cpp 一样从系统内存提供
  第 0..N-1 层的路由专家，而第 0-2 层是稠密层，因此 `--n-cpu-moe 3` 及以下不会移动任何专家（加载时会给出提示）。
  每个 MoE 层的专家约 3.8 GiB。`TS_MINIMAX_M3_CPU_MOE=auto` 则只放置放不下的 gate、up、down 专家栈；多路主机上
  默认把主机副本放在 NUMA 本地并由绑核工作线程计算（`TS_MINIMAX_M3_HOST_NUMA=0` 保留映射）。仅限按层切分：
  `--tp` 让全部专家留在显存并拒绝 `--n-cpu-moe`。卸载没有在完整检查点上测量。详见
  [模型卡片](docs/models/minimax-m3_zh-cn.md#运行方式)。
* **Mistral 5 自行规划卸载。** 不设 `--n-cpu-moe` 时，装不下的文件会把尽可能多层的专家留在加速器上，其余留在
  系统内存；日志会给出规划结果（`[moe-offload] nemochonk (planned): ...`），`--n-cpu-moe N` 可覆盖它。单设备、
  `--layer-split` 各阶段以及 `--tp` 下都可用，`--tp` 与 `--layer-split` 同时使用时会被拒绝。第 0、1、2、6 块没有
  路由专家，因此 `--n-cpu-moe 7` 移动的是三层。单张 RTX A40（48 GB）、`ggml_cuda` 实测：UD-Q4_K_XL（53.4 GB）规划
  8 层到主机，1,735 token 的提示用时 2.9 秒，解码 42 tok/s。详见[模型卡片](docs/models/mistral5_zh-cn.md#内存)。
* **单 token 的主机专家走 TensorSharp 自己的内核。** 用的仍是 ggml 的 CPU 点积，但
  线程组每层只唤醒一次、算完即休眠，而不是每次调用都要唤醒工作线程的 ggml 图。忙等的
  线程组在主机侧更快，却让层间的 GPU 段在 Apple 芯片上慢了 1.5-2 倍，所以线程组改为
  休眠。`TS_HOST_MOE_DECODE=0` 恢复图路径。
* **流式专家先用多线程预先缺页读入。** 流式传送一层专家的拷贝只在一个线程上读源数据；
  面对 SSD 背后的映射，在 M5 Pro 上只有 0.7 GB/s，先并发缺页读入后达到 2.3 GB/s。
  从页锁定区间拷贝时会在相邻专家栈留下的注册边界处切分（一次 `cudaMemcpyAsync` 不能
  跨越两个注册区间），卸载模型时也会注销它锁定的区间。
* `TS_HOST_MOE_DEBUG=1` 打印
  分段计划（节点切点）与每个接缝的激活范数。`TS_HOST_MOE_TIMING=1` 报告卸载侧的墙钟
  时间，拆分为每次调用的准备开销与主机矩阵乘——这能告诉你一次慢运行到底慢在专家 GEMM
  还是它周围的脚手架上；`=3` 把每次 decode 拆成加速器分段、主机专家与上传三部分，
  `=4` 统计单 token 内核各阶段耗时与工作线程唤醒的延迟。

## 张量并行与分布式推理

TensorSharp 支持**张量并行（TP）**——按 Megatron-LM 列/行并行范式把单个模型切分
到多张 GPU 上——以及**分布式（多节点）张量并行**，让 TP 跨越多台通过 TCP 点对点
网络互联的机器。

### TP 与按层切分——在多卡机器上到底发生了什么

CLI 与服务端使用不同参数明确选择运行模式：

- `--tp N` / `TENSORSHARP_TP_DEGREE=N` 仅选择张量并行，在每一层内部将权重切分到
  N 张本地 GPU，并通过集合通信归约结果。支持分布式的架构可再加
  `--tp-node-id` 与 `--tp-peers` 跨节点运行。
- `--layer-split N` / `TENSORSHARP_LAYER_SPLIT_DEGREE=N` 将完整层分配到 N 张本地 GPU。
  它增加模型容量；一个 token 仍顺序经过各层，因此不保证吞吐提升。支持分布式阶段执行器的架构可再加
  `--tp-node-id` 与 `--tp-peers` 跨节点运行，N 为每个节点的本地 GPU 数。
  DeepSeek V4.1 与 Mistral 3 的配置及限制见[多节点推理](docs/multi-node-inference.md)（英文）。

两种模式互斥。不支持的模型、后端或模式组合会在启动时失败，不会改为另一种模式或静默回到单卡。
旧命令如果用 `--tp N` 表示按层切分，需改成 `--layer-split N`。CPU 后端不能运行多 GPU 模式。

Qwen 3.8 Flash Next（`qwen4exp`）在 `ggml_cuda`、`ggml_vulkan` 与 `cuda` 上
支持整层放置，并在 `cuda` 与 `ggml_cuda` 上以共享运行时的按 rank 计算图支持张量并行；两者是独立模式。
运行时取代 `Qwen4ExpModel` 以来两者都未在 GPU 上测量；见[支持的架构](#支持的架构)。
DeepSeek V4.1 以共享运行时的图在多设备后端上运行按层切分、张量并行及其混合放置，跨节点只在 `ggml_cuda` 上运行。
GLM-5.2 / GLM-5.3（`glm-dsa`）同样通过 `--layer-split N` 指定本地卡数。未配置两种模式时
默认单设备。它们还支持 GGML GPU 后端上的
`--tp N` 原生本地张量并行，但不支持跨节点 TP。GLM-5.3-Flash 与 Mistral 5 以共享运行时的图运行按层切分、
张量并行及其混合放置，并在 `ggml_cuda` 上跨节点运行这两种模式。

```bash
# Qwen 3.8 Flash Next：完整层分配到两张本地 GPU
TensorSharp.Cli/bin/TensorSharp.Cli --model qwen38-flash-next.gguf \
    --backend ggml_cuda --layer-split 2

# 服务端使用相同参数
TensorSharp.Server.Host/bin/TensorSharp.Server.Host --model qwen38-flash-next.gguf \
    --backend ggml_cuda --layer-split 2

# 配置文件等价写法
{ "model": "qwen38-flash-next.gguf", "backend": "ggml_cuda", "layer-split": 2 }
```

历史上的 2× A100-80GB、Qwen3.8-Flash-Next-UD-Q2_K_XL 实测显示：单卡和双卡贪心输出逐字节相同，
prefill 约 1520–1550 t/s，decode 约 56 t/s。这验证了该检查点的容量与正确性，不代表普遍提速。

### 本地张量并行（单进程，多 GPU）

在一个进程内把模型切分到 N 张 GPU 上（Direct CUDA，或 GGML CUDA / Vulkan 后端）。
每张 GPU 持有 `1/N` 的切分权重（列并行的 QKV / gate / up，行并行的 output /
down），外加一份完整的复制权重（归一化层、词嵌入、LM head）。各 GPU 的 KV 缓存
彼此独立；每次行并行投影之后由 AllReduce 把隐藏状态重新汇聚。在直连 CUDA 上，只要
每一对 GPU 都通过了 P2P 自检，AllReduce 就完全在设备上排序：各 rank 的流互相等待对方
的事件，每个 rank 经 peer 映射按 rank 顺序对部分和求和（各 rank 得到完全相同的比特），
主机从不等待，因此一步中的内核可以跨越归约持续下发。decode 步无需重新追踪即可推进一个位置；
在直连 CUDA 上，它还会被录制一次，成为覆盖所有 GPU 的一个 CUDA graph，此后直接重放（两张
RTX PRO 4000 上的 Qwen3.8 Flash Next：104 tok/s，未录制时为 27.6）；prompt 分块则在追踪的
同时把每张 GPU 的算子流式下发。

```bash
# CLI：2 GPU 张量并行
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2

# 服务端：同样的参数（也可用 TENSORSHARP_TP_DEGREE=2 环境变量）
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model <model.gguf> --backend cuda --tp 2

# 配置文件 JSON
{ "tp": 2, "backend": "cuda", "model": "<model.gguf>" }
```

### 分布式张量并行（多节点，点对点 TCP）

把 TP 扩展到多台机器。每个节点运行自己的进程、管理自己的本地 GPU；节点之间通过
带长度前缀的分帧协议在 TCP 网格上通信。AllReduce 是分层的：先在节点内做本地
P2P 归约，再由各节点代表之间走 TCP，最后广播回来——每次集合通信只有 `1/tp_local`
的数据需要穿过网络。

```bash
# 2 节点 × 每节点 2 GPU（共 4 GPU）
# 节点 0：
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 0 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# 节点 1：
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 1 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# 以服务端作为集群前端：服务端必须是节点 0（负责采样并对外提供 HTTP 的 driver），
# 其余每个节点都运行一个 TensorSharp.Cli worker，使用相同的模型、后端与 peer 列表。
# TENSORSHARP_TP_* 环境变量同样可用。
# 节点 0（服务端 / driver）：
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --backend cuda \
    --tp 2 --tp-node-id 0 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# 节点 1（CLI worker）：
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda \
    --tp 2 --tp-node-id 1 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# 配置文件 JSON（每个节点一份）
{ "tp": 2, "tp-node-id": 0, "tp-peers": "192.168.1.10:9500,192.168.1.11:9500", "backend": "cuda" }
```

所有节点必须使用完全相同的 `--tp-peers` 列表（或 `TENSORSHARP_TP_PEERS` 环境变
量），并各自使用唯一的 `--tp-node-id`（或 `TENSORSHARP_TP_NODE_ID`）。示例中的端
口（`9500`）不是默认值——必须显式指定，且在所有节点之间可达。

### 支持的架构

| 架构 | TP 状态 | 说明 |
|---|---|---|
| Mistral 3 | ✅ + 按层切分 + 混合 | 共享解码运行时：在 `cuda`、`ggml_cuda` 与 `ggml_vulkan` 上支持 `--tp T`、`--layer-split P`（本地；GGML CUDA/Vulkan 上也可跨节点）以及两者组合（`--tp T --layer-split P`：P 个阶段、每段 T 张 GPU）；各种放置下并发请求都保持批处理。见[统一执行设计](docs/design/unified-execution.md)（英文） |
| Mistral 5 | ✅ + 按层切分 + 混合 | 共享解码运行时：`--tp N`（N = 2、4 或 8）在 `cuda`、`ggml_cuda` 与 `ggml_vulkan` 上运行按 rank 的计算图（delta-product 头及其状态、查询头，以及路由、共享与稠密前馈的宽度会被切分；唯一的键值头、索引、路由器与残差流在每个 rank 上都是完整的），`--layer-split N` 放置整层阶段，`--tp T --layer-split P` 同时使用两者。主机专家可与其中任一种搭配，但不能与两者同时搭配。两种模式都可在 `ggml_cuda` 上跨节点运行。见 [Mistral 5](docs/models/mistral5_zh-cn.md#内存) |
| Gemma 4 | ✅ + 按层切分 + 混合 | 共享解码运行时：`--tp N` 在 `cuda`、`ggml_cuda` 与 `ggml_vulkan` 上运行按 rank 的计算图（注意力按头切分，稠密前馈与每个路由专家的融合 gate\|up 和 down 按宽度切分），`--layer-split N` 放置整层阶段（每层嵌入随阶段传递，KV 共享层与其源层位于同一阶段），`--tp T --layer-split P` 让每个阶段在它的 T 张 GPU 上以按 rank 的计算图运行其层；所有放置下并发请求都保持批处理。`--tp` 下拒绝 `--n-cpu-moe` |
| Qwen 3.5 / 3.6 family | ✅ + 按层切分 + 混合 | 共享解码运行时。没有主机专家时，每个张量并行组都运行按 rank 的图（`cuda`、`ggml_cuda` 与 `ggml_vulkan`；混合放置下每个阶段的组都如此）：每个 rank 追踪自己的分片，一段 key head 及读取它们的 value head（含自己的 GatedDeltaNet 状态）、每个投影与每个路由/共享专家宽度的切片，以及最后一个阶段且输出头不与 embedding 共享时 LM head 的一段词表。有主机专家时每个 rank 的 GatedDeltaNet 块作为一张原生图运行（`TSGgml_Qwen35GdnLayerTP`），其余逐算子，路由专家整块分到各 rank。也支持 `--layer-split P`、`--tp T --layer-split P` 与多节点流水线；并发请求保持批处理。[Bonsai2](docs/models/bonsai2_zh-cn.md)（带 PRISM PQ2_0 / PTQ1_0 张量的 `qwen35` 文件）例外：只支持单设备 GGML 后端，`--tp` 会被拒绝 |
| Qwen 3.8 Flash Next | ✅ + 按层切分 + 混合 | 共享解码运行时，按 rank 的图只在 `cuda` 与 `ggml_cuda` 上（ggml 的执行器只在 CUDA 上运行按 rank 的图，而该模型族只能以图运行）：注意力与 GatedDeltaNet 头、每个专家的宽度按 Qwen 3.5 的方式切分；超连接混合器、PLE 层与 QSA 索引器在每个 rank 上完整运行，部分和以 F32 all-reduce。`--tp` 下不支持主机专家。`--layer-split N` 支持 GGML CUDA/Vulkan 与 `cuda`；`--tp T --layer-split P` 让每个阶段在它的 T 张 GPU 上以按 rank 的计算图运行其层（只在模拟设备上覆盖过）。[模型卡片](docs/models/qwen38-flash-next_zh-cn.md#多-gpu)中的数据测于已移除的 `Qwen4ExpModel`，它的 TP 只切分 FFN。 |
| GPT OSS | ✅ + 按层切分 + 混合 | 共享解码运行时：`--tp N` 在 `cuda`、`ggml_cuda` 与 `ggml_vulkan` 上运行按 rank 的计算图（注意力按头切分、sinks 随之切分，每个专家按宽度切分，down bias 只加一次），`--layer-split N` 放置整层阶段；两者下并发请求都保持批处理。gpt-oss-20b 只接受 `--tp 2`：它的 MXFP4 down 行为 90 个块，因此 `--tp 4` / `--tp 8` 会在加载时被拒绝（已删除的旧模型以专家并行运行它们）。`--tp T --layer-split P` 让每个阶段在它的 T 张 GPU 上以按 rank 的计算图运行其层，`--tp` 下拒绝 `--n-cpu-moe`。gpt-oss-20b 在两张 GPU 上以 `--tp 2` 与 `--layer-split 2` 运行，贪心输出与单 GPU 相同（[统一执行 §9.5](docs/design/unified-execution.md#95-multi-gpu-and-concurrency-audit-2026-11-28)）；混合放置只在模拟设备上覆盖过（[卡片](docs/models/gptoss_zh-cn.md)） |
| Nemotron-H | ✅ + 按层切分 + 混合 | 共享解码运行时：`--tp N` 在 `cuda`、`ggml_cuda` 与 `ggml_vulkan` 上运行按 rank 的计算图（Mamba-2 按连续的 group 块切分，注意力按 head 切分，每个专家按宽度切分；router 与专家选择在每个 rank 上运行；Nemotron 3.5 Super VL / Bolt 的注意力层只有 2 个 KV 头，上限 `--tp 2`），`--layer-split N` 放置整层阶段；两者下并发请求都保持批处理。`--tp T --layer-split P` 让每个阶段在它的 T 张 GPU 上以按 rank 的计算图运行其层，`--tp` 下拒绝 `--n-cpu-moe`。Nemotron-H 8B 与 Nemotron 3.5 Lightning 在两张 GPU 上以 `--tp 2` 与 `--layer-split 2` 运行（[统一执行 §9.5](docs/design/unified-execution.md#95-multi-gpu-and-concurrency-audit-2026-11-28)）；混合放置只在模拟设备上覆盖过（[卡片](docs/models/nemotron_zh-cn.md#8-服务机制)） |
| Muse-Glimmer | ✅（最多 `--tp 2`） | 只有 2 个 KV head，因此 TP 度最多为 2；仅限 GGML CUDA / Vulkan；TP 下 DFlash 草稿器会被拒绝挂载——CLI 打印警告并按普通解码运行，服务端拒绝启动（见[约束](#约束)） |
| Muse Spark | ✅（仅本地）+ 按层切分 | GGML CUDA 上的 `--tp N` 由原生整模型执行器运行，通过上游 ggml 的 meta 后端（即 llama.cpp `-sm tensor` 背后的机制）把每一层切分到前 N 张 CUDA GPU 上（用 `CUDA_VISIBLE_DEVICES` 选择；`TENSORSHARP_TP_DEVICES` 会被拒绝）。注意力按 KV 组切分，路由专家沿隐藏维以 256 元素为单位切分，输出头按词表行切分；norm、路由器与潜空间投影在每张 GPU 上各有一份，每层以两次 all-reduce 结束。N 可以不均匀，但不能超过 16 个 KV head；GPU 必须相同，所有专家都留在显存中（`--n-cpu-moe N`、`TS_MUSE_SPARK_LAYER_SPLIT` 与 `TS_MUSE_SPARK_PIPELINE=1` 会被拒绝）；此模式下流水化 prefill 与投机解码关闭。在十张 A40 上，`--tp 10` 的 decode 为 22.63 tok/s，是 llama.cpp `-sm tensor` 的 1.40 倍，而长 prompt 的 prefill 则是 `--layer-split 10` 更快（见 [llama.cpp 对比报告](docs/perf/muse-spark-vs-llama-cpp.md)（英文）与[模型卡片](docs/models/muse-spark_zh-cn.md#原生执行器上的张量并行)）。`TS_MUSE_SPARK_NATIVE=0` 以及 GGML Vulkan 上的 `--tp` 仍走较早的逐算子路径：按完整 GQA 头组与完整专家分到各 rank，路由器与输出头在 rank 0，读取 `TENSORSHARP_TP_DEVICES`。两种模式不能组合，分布式组会被拒绝 |
| MiniMax-M3.1 | ✅（仅本地）+ 按层切分 | GGML CUDA 上的 `--tp N`（2 到 16 张相同型号的 CUDA GPU）在上游 ggml 的 meta 后端上用前 N 张 CUDA GPU 运行原生整模型执行器（用 `CUDA_VISIBLE_DEVICES` 选择；`TENSORSHARP_TP_DEVICES` 会被拒绝）。由于只有四个 KV 头，注意力、稀疏注意力索引器以及 K/V/索引键缓存在每张 GPU 上镜像，因此每张 GPU 能容纳的上下文更少（八张 A40 上为 45,824 token）；稠密、路由与共享专家 FFN 沿隐藏维切分，每层一次 all-reduce。`--tp` 下拒绝：`--layer-split`、`--n-cpu-moe`、`--draft-model`、`TS_MINIMAX_M3_MSA=kernel`、分布式组以及非 CUDA 后端。长提示请用 `--layer-split N`（[卡片](docs/models/minimax-m3_zh-cn.md#张量并行)） |
| GLM 5.x | ✅（`glm-dsa` 仅本地）+ 按层切分 + 混合（GLM-5.3-Flash） | **GLM-5.3-Flash** 使用共享解码运行时的放置方式：`--tp N` 在 `ggml_cuda` 与 `cuda` 上运行按 rank 计算图（KDA head 按连续块切分并携带各自的递归状态，MLA query head、每个路由专家以及稠密与共享 FFN 按宽度切分；池化 indexer、超连接混合、latent 行与 router 复制），`--layer-split N` 放置整层阶段，`--tp T --layer-split P` 以按 rank 计算图运行每个阶段的层，主机专家（`--n-cpu-moe`）可与 `--tp` 同用，由 rank 0 承担主机结果。`ggml_vulkan` 自 2026-12-16 起运行同样的放置方式（此前运行旧引擎的本地原生 TP），`ggml_cuda` 上的 `--tp-node-id` / `--tp-peers` 同样如此（提示在所有节点的阶段上流水线执行；[跨节点](docs/models/glm_zh-cn.md#跨节点)、[多节点指南](docs/multi-node-inference.md)）。**GLM-5.2 与 GLM-5.3（`glm-dsa`）**：仅限 GGML GPU 后端，本地单进程（`--tp-node-id` / `--tp-peers` 硬拒绝）；切分 MLA head 与每个路由专家内的隐藏行。GLM-5.3（非 Flash）同样以本地单进程的方式接受 `--tp N`，并在每个 rank 上复制 MLA 与 indexer cache，因此 `--tp` 会成倍放大 KV 占用；它在 `--tp N>1` 下从未被实际跑过——唯一有记录的算术是一个装不下的例子：`--tp 8` 每个 rank 需要 41.7 GiB，而卡只有 46 GB——因此它只是一个被接受的模式，而不是已验证的配置；另外在那里只要 `--tp N>1`，`--spec` 就会被拒绝。用 `--layer-split N` 选择整层放置 |
| DeepSeek V4.1 Flash | TP + 按层切分 + 混合放置 | 共享运行时的图：`--layer-split N` 放置整层，`--tp N` 把注意力与专家分到各 rank，两者同时使用即混合放置。跨节点只在 `ggml_cuda` 上运行。详见[多节点配置与限制](docs/multi-node-inference.md)。 |
| Hunyuan Dense | ✅ + 按层切分 + 混合 | 共享解码运行时：与 Mistral 3 相同的放置方式（`--tp T`、`--layer-split P` 及两者组合），每种放置下都保持批处理。 |
| DiffusionGemma | — | 仅支持单设备；启动时拒绝 `--tp N > 1`、`--layer-split N > 1` 与分布式组。 |
| Wan 2.1 / 2.2 | — | 仅支持单设备：张量并行、按层切分和分布式组均在启动时被拒绝 |
| MiniMax-H3 | TP（`cuda`）+ 按层切分 | `cuda` 与 `ggml_cuda` 上的 `--layer-split N` 把去噪器的 50 个块按整块分段放到 N 张 GPU 上，按权重字节均衡：每张 GPU 只持有本段的权重与 LoRA 因子，残差流每步在段与段之间传递一次。它用来容纳单卡放不下的去噪器，不会让单步更快。`cuda` 上的 `--tp N` 则切分每个块（每张 GPU 持有每块 56/N 个注意力头与 14336/N 个 FFN 列，每块两次 all-reduce；LoRA 插件随之切分）：N 必须整除 56 个头，且每张 GPU 分到的注意力输出投影与 fc2 输入列必须是完整的量化块，因此 Q4_K 检查点可用 `--tp 2`、`4` 或 `7`，`8` 在加载时被拒绝。两种方式下文本编码器、视觉塔与两个 VAE 都留在第一张 GPU 上。`ggml_cuda` 上的 `--tp`（GGML 的分 rank 运行器不接受 DiT 区域）、`--tp` 与 `--layer-split` 组合以及分布式组均在启动时被拒绝。已在模拟的主机设备上验证（按层切分逐位一致；`--tp 2` 与 `--tp 4` 与单设备相差在 4e-7 以内）；双 GPU 测试尚未运行，也不声称有加速 |
| Qwen-Image-2.1 | ✅（仅本地，扩散 Transformer） | 在 `ggml_cuda` / `ggml_vulkan` 上，`--tp N`（N 为任何能整除 32 个注意力头的 GPU 数——单机上为 2、4、8 或 16——并受切分时的块对齐约束）切分 DiT 的注意力头与 MLP 列；LoRA 插件随之切分。用已退役的原生计算图在 2× A40 上以 `ggml_cuda` 实测加速 1.34-1.57×，但在 `ggml_vulkan` 上比单卡更慢（0.86×，主机归约）；扩散运行时的切分程序尚未在两张 GPU 上运行过。文本编码器、视觉编码器与 VAE 留在第一张 GPU 上，不支持多节点组。见 [Qwen-Image-2.1 卡片](docs/models/qwenimage21_zh-cn.md#cuda-graph-与张量并行) |

### 后端支持

TP 可运行在 **Direct CUDA** 后端（`--backend cuda`）以及 **GGML CUDA / Vulkan**
后端（`--backend ggml_cuda`、`ggml_vulkan`）上；MLX 为单设备。

在 GGML 后端上，每个 rank 在自己的 GPU 上拥有独立的 ggml 后端、常驻设备的权重分
片与 KV 缓存。跨 GPU AllReduce 使用 ggml-cuda 的集合通信（构建时能找到 NCCL 就用
NCCL，否则用其 P2P 流水线）；小载荷则改在主机内存中归约——因为 GGML 的激活本来就
在主机内存里，这样反而更省。

```bash
# GGML CUDA 后端上的 2 GPU
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_cuda --tp 2

# 指定各 rank 对应的物理 GPU
TENSORSHARP_TP_DEVICES=0,2 dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model <model.gguf> --backend ggml_cuda --tp 2

# Muse Spark 的原生 --tp 改用前 N 张可见的 CUDA GPU
CUDA_VISIBLE_DEVICES=0,2 dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model <muse-spark shard 1> --backend ggml_cuda --tp 2
```

`ggml_cuda` 上 Muse Spark 的原生 `--tp` 是上述按 rank 布局的例外：一个 ggml meta
后端横跨各 GPU；构建带 NCCL 时 all-reduce 走 NCCL（探测发现 peer 拷贝不可用时走共享内存，
即 `NCCL_P2P_DISABLE=1`），否则走 ggml 的 peer 拷贝交换；显式设置的 `GGML_CUDA_ALLREDUCE` 优先于这一选择。

**预期效果。** GGML 上的 TP 最初是**容量**特性——让单卡显存装不下的模型完整跑在
GPU 上——而融合的按 rank 执行（Stage 1c）让它同时成为延迟收益。现在每个 TP block
都以按 rank 融合的原生计算图运行（注意力、稠密 FFN、MoE 主干、GatedDeltaNet），
而不再逐算子下发，因此每层每个 rank 只需几次图调度，而不是数百次原生调用。

在 2× RTX 2000 Ada（各 16 GB，PCIe，无 NVLink）上测得，prefill 512 / decode 64，
单位 tok/s：

| 模型 | 单 GPU | `--tp 2` |
|---|---|---|
| Gemma 4 E4B Q8_0 | 2760 / 37.3 | 2488 / **51.7** |
| Gemma 4 26B-A4B IQ4_XS | 1845 / 48.5 | 2537 / **51.2** |
| Qwen 3.5-9B Q8_0 | 1461 / 23.1 | 399 / **24.4** |
| Qwen 3.5-35B-A3B IQ4_XS | 装不下 | **184 / 18.1** |

Decode——TP 本该受益的访存瓶颈部分——在 Gemma 4 E4B 上达到单卡的 1.39×，在
Qwen 3.5-9B 上为 1.06×；两个 Gemma 4 模型的输出与单卡逐字节一致。Prefill 受计算
约束且要承担集合通信开销，因此在单卡装得下的模型上持平或略低于单卡。
Qwen 3.5-35B 在 16 GB 卡上根本装不下，只能靠 TP 运行。

TP 能带来多少，取决于互连带宽以及一层里究竟有多少能拆。在 GLM-5.2 上（3x
RTX PRO 6000，PCIe，无 NVLink）它什么也带不来：`--tp 3` 实测 pp2048 505.6 /
tg64 17.6，而按层切分是 915.9 / 43.9——78 层里每一层都要对 `[6144, n_tokens]`
的隐状态做两次 all-reduce，占用的总线时间比拆分省下的算力还多。而且每个 rank 都
要各自持有一份全长缓存，能装下的上下文因此从 342,272 token 掉到 91,136；它还改变
了归约顺序，所以在 2-bit MoE 上，对着录制的 llama.cpp 金标准，按层切分复现 5/6 条
提示，而 `--tp 3` 只复现 3/6。
只在带 NVLink 的机器上、或者模型没有别的办法装下时才用它。

在支持此组合的架构上，TP 可以与 MoE CPU 卸载组合：`--tp N --n-cpu-moe M` 保留多 rank 融合图，并把被卸载层的专家字节
从每个 rank 的显存中去掉。组合后的实测数据见[混合专家 CPU 卸载](#混合专家-cpu-卸载--n-cpu-moe)。Qwen 3.8 Flash Next 在 TP 下拒绝专家卸载。

| 变量 | 作用 |
|---|---|
| `TENSORSHARP_TP_DEVICES` | 各 rank 使用的 GPU 序号，例如 `0,2`（默认 `0..tp-1`）。Muse Spark 与 MiniMax-M3.1 的原生 `--tp` 会拒绝它，请改用 `CUDA_VISIBLE_DEVICES` |
| `TS_GGML_TP_PARALLEL=0` | 顺序而非并发地驱动各 rank（诊断用） |
| `TS_GGML_TP_DEVICE_AR_THRESHOLD` | 超过该元素数量时 AllReduce 走设备集合通信（默认 262144） |
| `TS_GGML_F32_RESIDENT=0` | 每次调用重新绑定 F32 线性层权重，而不是常驻设备（诊断用） |
| `GGML_CUDA_AR_BF16_THRESHOLD` | ggml-cuda 集合通信在多大载荷以上把 F32 转成 BF16 再归约。TensorSharp 把 ggml 的默认值（1 字节，即总是转换）提高到 1 MB，使 decode 规模的集合通信精确归约；设为 `0` 则完全禁用转换 |
| `GGML_CUDA_ALLREDUCE` | `nccl` / `internal` / `none`，直接透传给 ggml |

### 约束

- 按注意力头切分的架构要求 `numHeads`、`numKVHeads` 与 `intermediateSize` 能被 TP 度整除。共享解码运行时还会在加载时拒绝不能整除 Gated DeltaNet key head（Qwen 3.5 家族、Qwen 3.8 Flash Next）、或会把切分的权重（包括专家宽度）切出不完整量化块的并行度。
- 量化权重的行并行切分要求 `ne0` 能被 `tp × blockSize` 整除。
- TP 下的批处理 / 连续批处理前向实现于共享解码运行时的模型族（Mistral 3、Hunyuan Dense、Qwen 3.5 家族、Qwen 3.8 Flash Next、Nemotron-H、GPT OSS）；Gemma 4 在 TP 下回退到按序列前向。
- **Muse-Glimmer** 最多 `--tp 2`：它只有 2 个 KV head，而这里没有任何模型会在 `numKVHeads < tp` 时复制 KV head。TP 下 DFlash 草稿器会被拒绝挂载（CLI 打印警告并按普通解码运行；服务端拒绝启动，退出码 2），KV 块页面在 TP 下同样可用（快照会遍历每层的按 rank 缓存），并且需要 GGML CUDA/Vulkan 后端——融合的按 rank 计划需要一个 ggml-metal 不提供的设备集合通信。
- **Muse Spark** 的原生 `--tp`（`ggml_cuda`）不要求均匀切分：N 最多可到它的 16 个 KV head（16 个 KV 组分到 10 张 GPU 上，每张一或两个，逐层轮换），专家沿隐藏维以 256 元素为单位切分。它保留执行器的序列 slot、批处理 decode、会话保留与共享前缀检查点；K/V 行扩容与检查点拷贝都在 GPU 上进行。无法兑现的规划会直接拒绝加载，而不是降级运行：GPU 型号不同、某张 GPU 分不到 KV 组或专家行、或有 GPU 无法运行的计算图算子（张量并行层不能回退到 CPU）。

### 集群调优与诊断

本地 AllReduce 优先使用 CUDA 点对点（P2P）访问。启动时，并行组会为每一对报告支持
P2P 的设备启用 peer access，随后做一次往返自检（一次 peer 拷贝与一个读取对端显存的
内核）；所有设备对都通过时，归约完全在设备上排序（无主机同步），否则归约到 GPU 0 再
广播，并由主机等待每个设备：部分拓扑（挂在某些 PCIe 交换机
后的 L4、开启 IOMMU 的主机、BAR1 窗口过小）虽然声称支持 P2P，却会静默传输损坏数
据——任何未通过自检的设备对都会被永久降级为主机中转。完全不支持 peer access 的
硬件（A16 vGPU 配置、大多数消费级显卡）则一开始就走主机内存中转。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `TENSORSHARP_TP_DISABLE_P2P=1` | 关闭 | 所有跨 GPU 传输一律经主机内存中转，与无 P2P 硬件的路径完全一致。用于判断某个多 GPU 缺陷是否出在 P2P DMA 路径上。 |
| `TENSORSHARP_TP_HOST_ALLREDUCE=1` | 关闭 | 本地 AllReduce 改为设备→主机、CPU 求和、主机→设备。更慢，但与多节点归约路径完全一致，便于隔离 P2P 正确性问题。 |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS=N` | `120` | 节点向 peer 重试连接的时长。节点通常由人工间隔数秒到数分钟启动，peer 的监听端可能尚未就绪；编排系统较慢时可调大。 |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS=N` | `300` | peer 套接字的单次接收超时。否则卡住的 peer 会一直阻塞到操作系统 TCP keepalive 超时（往往 2 小时以上），而不是让集合通信失败。 |

启动日志会明确给出拓扑：本地并行组打印
`Tensor parallelism: N GPUs (<设备名>)`，P2P 降级会打印 `TP: P2P disabled…` 或自
检告警，每个分布式节点在网格建立完成后打印
`[TcpCommunicator] Rank r/N connected to all peers.`。

八张以上 GPU：CUDA 规定每张 GPU 最多 8 个 peer 连接，而带 NCCL 构建的 ggml-cuda 会把内核
scratch 池的每个分块一次性授权给所有支持 peer 的 GPU，导致十张 GPU 上的每次 `ggml_cuda` 运行都中止
（`peer mapping resources exhausted`）。TensorSharp 的 Linux 构建在不修改 ggml 的前提下包装了
`cuMemSetAccess`：遇到这种拒绝时，该分块只留给所属 GPU，打印一次
`[CUDA] GPU N cannot share its kernel-scratch memory with ...` 警告，并在未设置
`NCCL_P2P_DIRECT_DISABLE` 且未开启 `NCCL_P2P_DISABLE` 时为 NCCL 设置 `NCCL_P2P_DIRECT_DISABLE=1`。
GPU 之间的张量拷贝不使用这个池。

### Redis 支撑的共享状态

在服务端上，Redis 只承担一件事：OpenAI Responses API 存储——即 `GET /v1/responses/{id}`
返回的那些已完成响应（`"store"` 默认为 true）；不用 Redis 时它是一个有界的内存缓存。它只用于
取回：无论是否使用 Redis，`previous_response_id` 串联都会被以 HTTP 400 拒绝。

```bash
# 把 Responses API 存储放到 Redis
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --backend cuda \
    --redis-url localhost:6379
```

已设置的 `TS_RESPONSES_STORE_REDIS_URL` 优先于 `--redis-url`，启动日志会打印
`Redis configured via --redis-url: the Responses API store uses <url>.`。
Redis 不保存任何 KV 状态。服务端的跨请求 KV 复用来自引擎进程内的 Radix 前缀缓存，以及（对共享的系统提示词而言）
持久化在 `prefix-cache/` 下的 checkpoint（见 `--no-prefix-cache`）。

## 功能 × 环境变量矩阵

每个主要功能由哪些环境变量（以及对应的 CLI 参数）控制的速查矩阵。**加粗**的变量是该功能的开关；其余的是该功能默认启用后的调优参数。

#### 连续批处理 & 前缀复用

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 连续批处理引擎（`InferenceEngine` + 调度器） | 在 Server、CLI 生成与 TensorAgent 中默认启用 | `TS_SCHED_DISABLE_BATCHED=1` 强制按序列回退 | `--no-continuous-batching` / `--continuous-batching` |
| Radix KV 前缀复用 | 对支持的模型启用 | `TS_SCHED_PREFIX_CACHE=0` 关闭复用 | `--no-prefix-cache` 同时关闭预热 |
| 调度器调优（每步 token 预算、最大同时序列数、prefill 分块、块池大小、decode quantum） | 引擎默认 | `TS_SCHED_MAX_BATCHED_TOKENS`、`TS_SCHED_MAX_RUNNING_SEQS`、`TS_SCHED_PREFILL_CHUNK`、`TS_SCHED_SOLO_PREFILL_CHUNK`、`TS_SCHED_NUM_BLOCKS`、`TS_SCHED_BLOCK_SIZE`、`TS_SCHED_DECODE_QUANTUM` | — |

Radix 把页快照、模型分页块与模型自有的续写状态放进同一个前缀索引。复用遵循会话作用域、
显式缓存标记、媒体身份以及每个模型可恢复的边界。公共前缀 checkpoint 仍可持久化到磁盘。
引擎 API 调用方应为会话复用提供稳定的 `SequenceState.CacheScope`；未设作用域的请求在 Radix
模式下只共享它声明的 `SharedPrefixTokens`。支持它的模型族：Qwen 3.5 / 3.6 / 3.8-27B
（`qwen35*`、`qwen3next`）、Gemma 4、GLM 5.x、Qwen 3.8 Flash Next
（以 holder / 末态复用），Muse-Glimmer、Nemotron-H、GPT-OSS、Mistral 5 与 DeepSeek V4.1（共享运行时上以 holder / 末态复用；Nemotron-H 与 Mistral 5 的缓存前缀在其检查点处携带循环状态），Mistral 3 与 Hunyuan Dense（以页复用），以及 Muse Spark（原生执行器保留的 slot 移交给延续该会话的请求，逐算子
路径上以页复用）；DiffusionGemma 与各媒体生成模型不参与。`--spec` 不会关闭它。

启动预热让通用的 system/developer 消息与工具声明作为公共前缀提供给新会话。Server 在接受请求
之前预热其启动模型，TensorAgent 在加载模型后预热。两者都挂接了 checkpoint 存储，因此支持
导出/导入的模型可以在之后的启动中恢复该前缀。交互式 CLI 在启动时预热其共享前缀；`/new` 与
`/reset` 开启新的会话作用域，但保留引擎的公共缓存。相互独立的 CLI JSONL 会话同样只共享它们
声明的系统前缀。CLI 的缓存只在内存中，进程退出后重新构建。

复用要求渲染出的 token 完全一致，包括工具 schema、聊天模板与思考设置，并受缓存预算约束。
宿主声明的共享前缀至少 64 个 token；CLI 的启动即时预热使用同样的下限，但更短的 CLI 前缀可由
实际请求缓存。可复制的模型 checkpoint 能保留精确边界；只有分页的模型复用完整页。没有可复制
checkpoint 或可复用页的模型无法跨会话共享系统 checkpoint；不支持导出/导入的模型无法跨启动
持久化它。`--warmup-runs` 控制额外的推理预热，它们可以填充同一个公共缓存，但交互式启动的前缀
预热并不需要它们。

CLI 的普通生成使用共享调度器，其报告的 prefill 时间是首 token 时间，包含调度与采样。
独立的模型基准继续测量其直接后端 decode 路径，包括 MLX 流水化。

#### 按模型的批处理 / 分页前向（`IBatchedPagedModel.ForwardBatch`）

`--no-continuous-batching`（`TS_SCHED_DISABLE_BATCHED=1`）会让所有模型都走按序列 KV 交换路径，投机解码也一样。

| 模型 | 默认状态 | 环境变量 | 原生内核子开关 |
|---|---|---|---|
| Mistral 3 | 在所有本地放置方式（TP、按层切分、混合）下启用；跨节点按层切分使用串行阶段协议 | — | — |
| Hunyuan Dense | 在所有放置方式（TP、按层切分、混合）下启用；块量化 KV cache 保留 KV 快照路径 | — | — |
| Gemma 4 | 启用 | — | — |
| Qwen 3.5 / 3.6 系列 | 启用 | — | — |
| GPT OSS | 所有后端上启用：共享解码运行时的批处理槽位（每个请求的 K/V 常驻设备，每个滑动窗口层一个 768 单元的环），`--tp` 与 `--layer-split` 下同样启用 | — | — |
| Nemotron-H | 所有后端上启用：共享解码运行时的批处理槽位（每个槽位的 Mamba-2 conv 窗口与 SSM 状态，注意力层使用分页 K/V），`--tp` 与 `--layer-split` 下同样启用 | — | — |
| GLM-5.3-Flash（`glm5next`） | 在共享解码运行时服务它的每个后端上开启：任意批宽的批量 slot（每个 slot 的 KDA 卷积与 delta-net 状态、K = V latent 与 indexer 行），`--tp`、`--layer-split`、两者的混合以及跨节点时同样开启 | — | — |
| Mistral 5（`nemochonk`） | 在共享解码运行时服务它的每个后端上开启：批量 slot（每个 slot 的卷积窗口与 delta-product 状态，以及它的键、值与索引行），`--tp`、`--layer-split`、两者的混合以及跨节点时同样开启 | — | — |
| GLM 5.x（`glm-dsa`） | 未实现——并发走的是原生的按序列**槽位**（每个请求拥有自己的 MLA 与索引器缓存以及自己的 `n_past`；绑定请求只是切换活跃槽位，不搬运任何 KV 字节）。MLA 每个 token 只存一行 576 宽的数据，DSA 索引器打分的也正是这段连续历史，所以这里没有可供批处理的分页 KV 布局 | — | 跨槽位的批处理融合解码默认开启（一张图、每个序列一个 token、权重只读一次）：4 路并发下总解码吞吐 1.81 倍。设置 `TS_BATCHED_FUSED_DECODE=0` 可切回串行融合 decode。批处理会改变 GEMM 形状，而 2-bit MoE 可能把这点差异放大成不同的专家选择。 |
| DiffusionGemma | Web UI 路径使用独立 diffusion 调度器；不是 `IBatchedPagedModel` 自回归路径 | `DIFFUSION_MAX_BATCH`、`DIFFUSION_STEPS` | 提示与每个 canvas 步骤都运行在共享解码运行时的计算图上（每个请求一份提示缓存）；调度器在 block 之间接纳请求 |

#### 投机解码

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 投机解码引擎 | 关闭 | **`TS_SPEC=1`** | `--spec` / `--no-spec` |
| 投机算法 | `auto` | `TS_SPEC_TYPE` | `--spec-type auto\|draft-head\|block\|ngram` |
| 每步最多起草 token 数 | `8` | `TS_SPEC_DRAFT` | `--spec-draft N` |
| 草稿置信度门限 | 按算法（`0.15` / `0.35` / `0`） | `TS_SPEC_PMIN` | `--spec-pmin X` |
| 独立草稿器 GGUF（Gemma 4 `gemma4-assistant`、DSpark、DFlash / DFlash2、Qwen 3.8 Flash Next 共享 MTP 头） | 无 | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| DeepSeek V4.1 DSpark 草稿器 GGUF（`deepseek41-dspark` 或 1017 的 `dflash` 导出，每个后端） | 无 | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| Muse-Glimmer DFlash / DFlash2 草稿器 GGUF | 无 | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| [Muse-Glimmer 后缀提议](docs/models/muse-glimmer_zh-cn.md#回复重复上下文时的后缀提议) | 单卡 `ggml_cuda` 或 `cuda` 上，挂载 DFlash 草稿器的单个纯文本请求默认开启，支持贪心与采样 | `TS_MUSE_GLIMMER_SUFFIX_DRAFT=0` 关闭 | — |
| Qwen 3.5 / 3.8 DFlash2 草稿器 GGUF | 无 | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| MiniMax-M3.1 DSpark 草稿器 GGUF（`dflash`，从 Hugging Face 发布版转换；仅按层切分，`--tp` 下拒绝） | 无 | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| 融合 DFlash 计算图（ggml） | 开启 | — | — |
| DFlash 投机 prefill 分块 | `1024`（受草稿器环形缓冲与主干窗口限制） | `TS_DFLASH_PREFILL_CHUNK` | — |
| DFlash2 候选选择器 | 检查点带有时开启 | `TS_DFLASH_SELECTOR=0` 改为按逐位置 argmax 起草（仅用于归因分析） | — |
| DFlash2 分组卷积 | 检查点带有时开启 | `TS_DFLASH_CONV=0` 去掉它（同上，仅用于归因分析） | — |
| Gemma 4 融合验证 / 草稿内核（ggml） | 开启 | — | — |
| Gemma 4 部分接受时的稠密快速回滚 | 开启 | — | — |

#### GLM 5.x（`glm-dsa`）

完整列表（含调试与 A/B 开关）见 [GLM 卡片](docs/models/glm_zh-cn.md#环境变量)。这些设置只适用于 GLM-5.2 与 GLM-5.3（`glm-dsa`）。
GLM-5.3-Flash 运行于共享解码运行时，忽略所有 `TS_GLM_*` 变量，使用运行时的设置（[GLM-5.3-Flash](docs/models/glm_zh-cn.md#glm-53-flashglm5next)）。
`TS_GLM_PERF`、`TS_GLM_GRAPHS`、`TS_KDA_SCAN_R4` 与 `TS_GLM_TP_GRAPH_OPTIMIZE` 只由 GLM-5.3-Flash 已删除的旧引擎读取，
已在 S11 阶段移除：现在设置其中任何一个，CLI 或服务器都会在启动时带着建议停止（`TensorSharp.Runtime/RemovedCliFlags.cs`）。

| 特性 | 默认 | 环境变量 | 对应 CLI |
|---|---|---|---|
| 执行器 | 原生整模型 ggml 计算图 | `TS_GLM_NATIVE=0` 在 GGML 后端上改走托管逐算子路径 | `--backend cpu` / `cuda` 本来就是托管路径 |
| Prefill 微批 | `1024` | `TS_GLM_UBATCH=N`——在 GLM-5.2 上、显存允许时，`2048` 实测 pp2048 1145.8，对比 918.9 | — |
| 按层切分使用的 GPU 数 | 1 | — | `--layer-split N` |
| 每张卡为计算缓冲预留的余量 | `3072` MB | `TS_GLM_VRAM_RESERVE_MB=N` | — |
| 上下文窗口 | 自报长度只作**上界**，加载后按实际空闲显存重新定档 | `MAX_CONTEXT=N` 把它变成硬上限 | `--max-context N` |
| 张量并行切哪一半 | `3`（头 + 路由专家） | `TS_GLM_TP_SHARD`（1 头、2 专家、3 两者都切）、`TS_GLM_TP_OVERSUBSCRIBE=1` 允许多个 rank 挤在一张卡上做测试 | `--tp N` |
| 主机端专家从 GGUF 映射直接读取 | 开启 | `TS_GLM_MOE_MMAP=0` 改为拷进私有缓冲 | 由 `--n-cpu-moe N` 决定哪些层 |
| 跨序列的批处理融合解码 | 开启 | **`TS_BATCHED_FUSED_DECODE=0`** 可关闭 | — |
| 缓存的已构建+已分配计算图数量 | `8` | `TS_GLM_GRAPH_CACHE=N` | — |
| 权重加载并行度 | `16` 线程 / `64` MB 分块 | `TS_GLM_LOAD_THREADS`、`TS_GLM_LOAD_CHUNK_MB` | — |

#### DeepSeek V4.1 Flash（`deepseek41`）

V4.1 运行于共享解码运行时；完整情况见
[DeepSeek V4.1 卡片](docs/models/deepseek41_zh-cn.md)。

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 执行器 | 每个后端上都是共享解码运行时的图程序；`ggml_cuda` 是服务路径，`ggml_cpu` 与 `cpu` 是正确性与可移植性路径 | — | `--backend` |
| YOCO 有界回放（从第 20 层起近似预填充） | 开启，提示调用的最后 140 个位置 | `TS_DSV41_YOCO_KEEP=N`，`0` 为精确预填充 | —（仅环境变量） |
| KV 缓存 | 每个后端上都是 F16 | `KV_CACHE_DTYPE`：`q8_0` / `q4_0` 会被拒绝，`f32` 按 F16 运行并打印提示 | — |
| 放置 | 单设备 | — | `--layer-split N`、`--tp N`，两者同时使用即混合放置；`--tp-node-id` / `--tp-peers` 跨节点，仅 `ggml_cuda` |
| 主机专家 | 无 | `TS_N_CPU_MOE`、`TS_CPU_MOE`、`TS_CPU_MOE_THREADS` | `--n-cpu-moe N`、`--cpu-moe`、`--cpu-moe-threads N`（`ggml_metal` / `ggml_vulkan` 上不可用） |
| 投机解码 | 关闭 | `TS_SPEC`、`TS_SPEC_TYPE` | `--draft-model`（`deepseek41-dspark` 文件或 1017 的 `dflash` 导出，每个后端）；不加载草稿器时 `--spec --spec-type ngram` |
| 视觉 | 没有伴随文件时关闭 | — | `--mmproj`（准备好的 `deepseek41_vision` 伴随文件或 llama.cpp 的 `mmproj`），每个后端 |
| 已移除的变量 | — | 除 `TS_DSV41_YOCO_KEEP` 外的 `TS_DSV4_*` 与 `TS_DSV41_*` 会在启动时停止主机（卡片中有完整列表）；`TS_DSV4_LOAD_THREADS` / `_CHUNK_MB` / `_STATS` 及其后来的名称 `TS_LOAD_THREADS` / `TS_LOAD_CHUNK_MB` / `TS_LOAD_STATS` 已随 Direct CUDA 权重上传器移除（GLM-5.3-Flash S11 阶段） | — |

#### MiniMax-M3.1-Flash（`minimax-m3`）

所有 `TS_MINIMAX_M3_*` 变量及其默认值见
[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md#矩阵外的-minimax-m31-开关)。

| 功能 | 默认值 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 执行器 | `ggml_cuda` 上的原生整模型 ggml 图；`ggml_cpu` 为正确性路径；其他后端拒绝 | — | `--backend ggml_cuda` |
| GPU 数 | **一张**（232 GiB 的检查点放不下） | `TENSORSHARP_LAYER_SPLIT_DEGREE`、`TENSORSHARP_TP_DEGREE` | `--layer-split N` 或 `--tp N` |
| 显式的每 GPU 层数 | 自动放置 | `TS_MINIMAX_M3_LAYER_SPLIT` | — |
| 注意力路径 | `auto`：位置 2048 之前稠密，之后用 TensorSharp CUDA MSA 内核 | `TS_MINIMAX_M3_MSA=auto\|dense\|ggml\|kernel` | — |
| 上下文窗口 | 以声明的 1,048,576 为上限，限制到能放下的大小并记录 | `MAX_CONTEXT=N` 使其成为硬限制；`TS_MINIMAX_M3_PLAN_CTX_TOKENS` 决定所有槽位的 K/V 预留 | `--max-context N` |
| KV 缓存 | 每个序列槽位的 F16 K、V 与索引键；拒绝块量化类型 | — | `--kv-cache-dtype`（仅 `f16`；`f32` 会带警告地以 F16 运行） |
| 主机专家 | 关闭 | `TS_MINIMAX_M3_CPU_MOE=auto` | `--n-cpu-moe N`（仅按层切分） |
| 按层切分的流水线 prefill | 两张及以上 CUDA GPU 且无主机专家时自动开启 | `TS_MINIMAX_M3_PIPELINE`、`TS_MINIMAX_M3_PIPELINE_UBATCH` | — |
| prefill 微批 | `2048` | `TS_MINIMAX_M3_UBATCH` | — |
| DSpark 投机解码 | 关闭 | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>`（仅按层切分） |
| 视觉投影器 | 无（需自行转换，见卡片） | — | `--mmproj <path>` |

#### MiniMax-H3 视频 + 音频

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 视频 VAE 加载前先交还去噪器的设备驻留 | 两者放不进空闲显存时开启（16 GB 卡上解码峰值 16 041 → 约 5 600 MiB，640×384 上值 22 秒）；`ggml_metal` 上去噪器与两个 VAE 在每个阶段后释放 | —（扩散运行时的驻留计划，按实测空闲显存判断） | — |
| 第一次上传前预读去噪器 GGUF | 开启，在文本编码器运行之后（并发 8 MiB 读取：macOS 1 个读取线程，Linux 16 个，网络卷需要这种并发） | —（`TS_H3_PREFAULT` 与 `TS_H3_PREFAULT_THREADS` 已随退役管线删除） | — |
| `ggml_cuda` 文本编码器预读 | 开启 | `TS_VIDEO_READAHEAD=0` 关闭；`TS_VIDEO_READAHEAD_WORKERS=N`（1–32）设置读取线程。上传按缺页逐页预热编码器 GGUF 时，它并发地提前读取文件（A40 pod、640×384×22、四次中位数：主干 13.3 → 6.4 s，输出一致） | — |
| 文本编码器主干分组运行，每组用完即释放其设备副本 | 关闭 | `TS_H3_TE_GROUP=N` 指定每组层数 —— 能消掉编码器自身的溢出（峰值 16 041 → 12 981 MiB）且逐位一致，但在 16 GB RTX 3080 Laptop 上实测慢约 3 秒：一次性 prefill 每个权重只读一遍，分组照样要搬完 17 GB，还多出分配/失效的开销 | — |
| 各阶段与每步耗时 | 开启（`[diffusion]` 行） | —（`TS_H3_PHASE` 与 `TS_H3_TRACE` 已随退役管线删除） | — |
| 执行路径 | 扩散运行时：去噪器的每一步是一个图程序（ggml 后端上由 GGML 图执行器运行，`cpu`、`cuda`、`mlx` 上由张量执行器运行），编码器与 VAE 为原生 ggml 计算图 | — | `--backend cpu` 改用纯 C# 跑同一条流程（t2v、i2v、fl2v 与参考条件） |
| GGML 注意力诊断 | 关闭 | `TS_H3_NO_FLASH=1` 让 GGML 走显式 softmax 注意力而不是它的 flash 内核（转储与主干截断开关已随退役管线删除） | — |
| 伴随网络与分词器覆盖 | 在去噪器同目录解析 | `TS_VIDEO_TEXT_ENCODER`、`TS_VIDEO_VAE`、`TS_VIDEO_AUDIO_VAE`、`TS_VIDEO_TOKENIZER`、`TS_VIDEO_UPSCALER`、`TS_VIDEO_DIFFUSION_VAE` | `--video-text-encoder`、`--video-vae`、`--video-upscaler`、`--video-diffusion-vae`、`--audio-vae` |

#### Qwen-Image-2.1

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 前缀 KV 缓存（在第一个去噪步保存文本与参考图像的 key / value，之后每一步复用） | 始终开启；它保存注意力实际读取的类型（Metal 与 CUDA 上为 F16，其他为 F32），因此缓存后的步骤与不缓存时结果一致；超过设备报告的空闲内存一半的缓存会带警告被拒绝，该请求每一步都重新计算前缀 | 无：`TS_QWEN21_PREFIX_CACHE`、`TS_QWEN21_PREFIX_CACHE_TYPE`（及其 8 bit 的 `q8_0` / `q8_0_v` 存储）与 `TS_QWEN21_PREFIX_CACHE_MAX_MIB` 均已移除，设置任何一个都会让 CLI 与服务端在启动时报错退出 | — |
| 编辑噪声 | `references` —— 编辑的初始噪声由种子与参考图共同决定，因此编辑不会从画出源图的那份噪声重新开始 | `TS_QWEN21_EDIT_NOISE=seed` 让编辑改用该种子的文生图噪声（与 stable-diffusion.cpp 相同），用于噪声对齐的对比（每次这样的编辑都会打印一行说明）；其他取值会报错 | — |
| 伴随组件覆盖 | 在 DiT GGUF 同目录解析 | `TS_QWEN_IMAGE_VAE`、`TS_QWEN_IMAGE_TE`、`TS_QWEN_IMAGE_MMPROJ` | `--qwen-image-vae`、`--qwen-image-vl`、`--qwen-image-mmproj` |
| 检查点变体（Turbo 使用自己的 8 步调度） | 不声明：文件名含单词 `turbo` 时按 Turbo 处理，加载时会说明；其他为 `base` | `TS_QWEN_IMAGE_VARIANT` = `base` / `turbo`（其他值会拒绝加载） | `--qwen-image-variant` |

Qwen-Image-2.1 的 Transformer 在共享的扩散运行时上以计算图程序运行，这些程序按后端选择内核。它所取代的
Transformer（原生整图与纯 C# 实现）的开关——`TS_QWEN21_FLASH`、`_PAD_MASK`、`_CUDNN_ATTENTION`、
`_CUBLAS_MATMUL`、`_CUBLAS_MIN_ROWS`、`_GRAPH_REUSE`、`_GRAPH_TRACE`、各个 `TS_QWEN21_CPU_*` 开关以及
`TS_QWEN21_MEMORY`——均已移除；设置任何一个，CLI 与服务端都会在启动时报错退出，并提示
`<NAME> was removed: <advice> Unset it.`。为它的 VAE、文本编码器与视觉编码器选择执行路径的开关及其跟踪与计时
开关（`TS_QWEN_VAE_GPU`、`TS_QWEN_VAE_FUSED`、`TS_QWEN21_VAE_FUSED`、`TS_QWEN21_VAE_ATTN`、
`TS_QWEN_VAE_CONV_TILE_BYTES`、`TS_QWEN_VAE_FUSED_IM2COL_BUDGET`、`TS_QWEN21_VAE_TRACE`、`TS_QWEN_VAE_PROFILE`、
`TS_QWEN_VAE_POOL_TRACE`、`TS_QWEN_TE_FUSED`、`TS_QWEN_TE_CPU_MATMUL`、`TS_QWEN21_TE_PRESCALE`、
`TS_QWEN_TE_TRACE_DIR`、`TS_QWEN_TE_TRACE_LAYER`、`TS_QWEN_TE_PROFILE`、`TS_QWEN21_VISION_FUSED`）同样已移除，
各组件都走原来的默认路径。各自的替代说明见
[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md#矩阵外的-qwen-image-21-开关)。

#### 张量并行与分布式推理

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 本地张量并行（单进程，多 GPU） | 关闭（`1` 张 GPU） | **`TENSORSHARP_TP_DEGREE=N`** | `--tp N`（CLI 与服务端） |
| TP 各 rank 使用的 GPU 序号（GGML 后端；Muse Spark 的原生 `--tp` 取前 N 张可见 CUDA GPU，请用 `CUDA_VISIBLE_DEVICES`） | `0..tp-1` | `TENSORSHARP_TP_DEVICES=0,2` | — |
| 分布式 TP 节点编号（多节点） | 未设置（关闭） | **`TENSORSHARP_TP_NODE_ID=N`** | `--tp-node-id N`（CLI 与服务端；服务端必须是节点 `0`） |
| 分布式 TP peer 端点 | 未设置（关闭） | **`TENSORSHARP_TP_PEERS=host1:port1,host2:port2`** | `--tp-peers host1:port1,host2:port2`（CLI 与服务端） |
| peer 连接重试窗口（多节点） | `120` 秒 | `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS=N` | — |
| 单次接收超时（多节点） | `300` 秒 | `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS=N` | — |
| 强制跨 GPU 拷贝走主机中转 | 关闭（可用时使用 P2P） | `TENSORSHARP_TP_DISABLE_P2P=1` | — |
| 强制本地 AllReduce 走主机中转 | 关闭（设备到设备） | `TENSORSHARP_TP_HOST_ALLREDUCE=1` | — |

#### Redis 共享状态（仅服务端）

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| Redis Responses API 存储 | 关闭（内存） | **`TS_RESPONSES_STORE_REDIS_URL`** | `--redis-url` |

#### 后端

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 默认计算后端 | 自动，服务端与 CLI 相同：macOS 为 `ggml_metal`；构建带 CUDA 且有可用 CUDA 设备时为 `ggml_cuda`；否则 `ggml_cpu`（[自动选择后端](#自动选择后端)） | `BACKEND`（仅服务端） | `--backend` |
| 首个生成 token 的 logits 导出（后端 A/B） | 关闭 | `TS_DUMP_LOGITS=<路径>` 以原始 float32 一次性写出**决定第一个生成 token 的 logits**：整个提示词处理完之后的最后一行，不论提示词怎么跑的（一次前向或分多块、逐序列 / fused / 批量 prefill、`--tp`、`--layer-split`、`--benchmark` 的 `Forward` 或 `ForwardRefill`）。绝不会是预热前向、decode 前向或预热请求（`--warmup-runs`、服务端前缀缓存预热、benchmark 预热轮）。旁边的 `<路径>.json` 记录向量的 SHA-256、提示词长度与指纹、每一次 prefill 前向及其所属的计划路径、以及第一个 token，因此 `eng/validation/compare-parallel-logits.py` 能拒绝来自不同提示词的向量和过期的 sidecar。多个请求并发时，导出的是最先采样的那个请求这样就能用 logit 向量而不是生成文本来比较两个后端——贪心解码会把一次几乎打平的比分变成一句明显不同的话 | — |
| MLX 后端库查找 | 优先探测应用目录 | `TENSORSHARP_MLX_LIBRARY`（`libmlxc` 完整路径）、`TENSORSHARP_MLX_LIBRARY_DIR`（目录） | — |
| MLX 流水化贪心 decode（仅 CLI `--benchmark`） | 满足条件时启用 | — | — |
| 使用 `mlock(2)` 钉住 GGUF mmap，使权重常驻 | 启用 | `TS_MLX_MLOCK_GGUF=0` 关闭 | — |
| MLX 融合多维 KV 写入（每个 cache block 单次 `slice_update`） | 启用 | — | — |
| MLX MoE gate+up+SiLUMul 融合 Metal kernel | 启用 | — | — |
| MLX 设备端 MoE router top-K + softmax | 满足条件时启用 | — | — |
| MLX 解码层边界 `async_eval` 间隔 | Gemma 4：每 4 层；Qwen：每 16 层（Nemotron-H 运行整前向计算图，不读取该变量） | `TS_MLX_EVAL_EVERY_N_LAYERS=N`（支持处 `0` = 关闭） | — |
| MLX 分配器上限（内存 / 缓存 / wired buffer） | 按宿主机派生 | `TS_MLX_MEMORY_LIMIT_MB`、`TS_MLX_CACHE_LIMIT_MB`、`TS_MLX_WIRED_LIMIT_MB` | — |

#### 纯 C# CPU 后端（`--backend cpu`）

托管矩阵乘跑在一个常驻的"自旋后挂起"工作线程池上，而不是每次矩阵乘一个 `Parallel.For`。
它**刻意不占满**所有核心。这个默认值是在 CPU 路径的其余部分仍使用 ThreadPool 时调出来的：池内线程
在两次任务之间自旋，占满每个核心会把那部分工作饿死。在 122 个 CPU 的配额上用 gemma-4-E4B-it-Q8_0 实测
（prefill / decode tok/s，每格为两次交替运行）：关闭池 21.7,21.0 / 2.0,2.4；32 线程 24.9,24.1 / 4.9,5.0；48 线程 25.6,28.5 / 5.4,6.0；
61 线程 24.2,24.9 / 6.3,5.9；122 线程 13.5 / 4.8——即默认宽度下 prefill 约 +15%，decode 约
2.8 倍。122 线程时只有 prefill 回退，解码仍优于关闭池的基线。

同一个线程池也运行 Core 的 CPU 内核：`TensorSharp.Models` 在模块加载时把 Core 的 `CpuParallel`
钩子绑定到它上面，因此 `Ops.Addmm` 背后的 packed F32 SGEMM、SIMD 逐元素 / norm / softmax / RoPE
内核、DiffusionGemma 的内核，以及 Qwen-Image 的文本编码器与视觉塔
共用一组工作线程（Qwen-Image 的 VAE 另有一个更宽的专用池，`TS_CPU_GEMM_THREADS`）。这些都上池之后，
在 8 核 16 线程的 i7-11800H 上用 16 线程替代默认的 8 线程，Qwen-Image 当时的 Transformer（此后已由扩散运行时的
计算图程序取代的纯 C# 实现）每步变快，但其文本编码器前向
与 DiffusionGemma 对新提示的读取变慢，因此默认宽度保持不变。量化权重（Q4_K、
Q5_K、Q6_K、Q4_0、Q5_0、Q8_0）走多行 int8 GEMM，F16/BF16/F32 以及只能反量化的类型走浮点面板 GEMM。
它们各有一个取 `0` 的开关，可在同一个二进制里恢复旧代码（见下表）；带默认值与实测数据的完整列表见
[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md#矩阵外的纯-c-cpu-后端变量)。要在 AVX-512 机器上测试
AVX2 内核，用 `TS_CPU_DISABLE_AVX512=1`；要模拟只有 AVX2 的主机，用 `DOTNET_EnableAVX512=0` 启动进程
（.NET 10 会忽略旧的 `DOTNET_EnableAVX512F=0`）。所有内核都从同一个判定取得指令集：AVX-512 要求
AVX-512 F/BW/DQ 且运行时对 `Vector512` 做了硬件加速，因此不会有一类内核用 AVX-512、另一类用 AVX2。

上面这些 tok/s 只属于 gemma-4-E4B-it-Q8_0 上的通用托管逐算子路径，不代表别的东西。
DeepSeek V4.1 Flash 在这个后端上以共享运行时的图运行于托管执行器：这是正确性与可移植性路径，
尚未测量过 V4.1 完整检查点在这里的吞吐、加载时间或常驻内存。
参见上文的 [DeepSeek V4.1 Flash（`deepseek41`）](#deepseek-v41-flashdeepseek41)。

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 工作线程池宽度（托管 matmul、Core 的 CPU 内核、DiffusionGemma / Qwen-Image 内核） | 8 核及以下取全部核心；8 核以上取一半，且不低于 8；Apple 芯片（无 SMT）取全部核心 | `TS_CPU_THREADS=N` | — |
| 解码规模步上的工作线程池宽度（权重乘积最多读 4 行激活的步：一条序列的一个 token，或一步里几条序列的 token） | 有性能核与能效核的 Mac（`hw.perflevel0` / `hw.perflevel1`）上取全部核心减二，且不少于性能核数（M5 Pro 上为 16）；其他平台取线程池宽度；只设置 `TS_CPU_THREADS` 时两个宽度都取它 | `TS_CPU_DECODE_THREADS=N` —— 超出这个宽度的工作线程挂起，直到较宽的步到来，这样进程里的其他线程（服务器的请求线程与流式输出线程）能找到空闲核心，而不必在任务进行中抢走某个池内线程的核心；输出不变。大于线程池宽度的值按线程池宽度处理；`TS_CPU_POOL=0`（没有线程池）时不起作用 | — |
| 是否启用工作线程池 | 启用 | `TS_CPU_POOL=0` 让所有分派并行任务的托管内核——量化 matmul、Core 的 CPU 内核、DiffusionGemma 的内核，以及 Qwen-Image 的 VAE、文本编码器与视觉塔（VAE 的宽度上限为 `TS_CPU_GEMM_THREADS`）——回退到 ThreadPool 的 `Parallel.For`，用于负担不起自旋线程的主机，也便于在同一个二进制里做 A/B；结果不变。Direct 视频网络的行循环仍在线程池上 | — |
| 工作线程挂起前的自旋次数 | `4096` | `TS_CPU_SPIN=N` —— 在这个宽度下挂起才是最贵的部分，所以默认自旋次数足够多，使稳态下根本不会挂起 | — |
| 单次托管矩阵乘的任务切分 | 每个工作项 `131072` 字节权重，每个线程最多 `4` 个工作项 | `TS_CPU_TASK_BYTES`、`TS_CPU_TASKS_PER_WORKER` —— 按**工作量**而不是线程数来切 | — |
| 多行量化 GEMM（Q4_K、Q5_K、Q6_K、Q4_0、Q5_0、Q8_0） | 有 AVX2+FMA 时启用；没有的主机（包括 ARM64）走逐行托管 matmul | `TS_CPU_QGEMM_VERIFY=1` 让每次 GEMM 与逐行 matmul 对照（很慢）；`TS_CPU_QGEMM_MIN_ROWS`、`TS_CPU_QGEMM_TASK_MACS`、`TS_CPU_QGEMM_L2_BYTES` 用于诊断与调优 | — |
| 浮点面板 GEMM（F16、BF16、F32 与只能反量化的类型） | 有 AVX2+FMA 时启用 | — | — |
| `Ops.Addmm` 与 Direct 网络背后的 packed F32 SGEMM | 启用（AVX-512 8x32、AVX2 6x16 或可移植内核） | `TS_CPU_SGEMM_KERNEL`、`TS_CPU_SGEMM_KC` / `_MC` / `_NC`、`TS_CPU_SGEMM_DOT_MAXN` 用于调优 | — |
| AVX-512 内核 | CPU 支持 AVX-512 F/BW/DQ 且运行时对 `Vector512` 做了硬件加速时启用（旧的逐行 Q4_0 / Q8_0 点积：CPU 支持 AVX-512 F/BW 时启用） | `TS_CPU_DISABLE_AVX512=1` 让所有手写内核以 AVX2 形式运行；`DOTNET_EnableAVX512=0`（不是 `DOTNET_EnableAVX512F`）让整个运行时只用到 AVX2 | — |
| `cpu` 上的 DiffusionGemma | 共享解码运行时在托管执行器上的计算图：与所有后端相同的提示缓存、canvas 步骤与批量 canvas | — | — |
| `cpu` 上的 Qwen-Image-2.1 | DiT 的计算图程序在托管张量执行器上运行；文本编码器使用 8 位激活、在多行整数 GEMM 上计算；VAE 与视觉塔走 packed GEMM；未指定尺寸的请求输出 1024×1024（1 百万像素）——`ggml_cpu` 与 GPU 后端保持 2048×2048 | `TS_CPU_GEMM_THREADS` 设置 VAE 专用池的宽度（每个逻辑 CPU 一个线程，最多 64）；`TS_QWEN_IMAGE_CPU_MEMORY_CHECK=0` 跳过对内存放不下的尺寸的预先拒绝（DiT 的 `TS_QWEN21_CPU_*` 开关已随纯 C# Transformer 一并移除；文本编码器的 `TS_QWEN_TE_CPU_MATMUL` 以及 `TS_QWEN_VAE_PROFILE` / `TS_QWEN_TE_PROFILE` 计时同样已移除） | — |
| direct 视频网络（Wan、MiniMax-H3）上的量化权重 | 保持 GGUF 存储类型，直接参与乘法（加载时展开成 F32 需要 4 倍权重内存；Wan 在 256x160x5f、单步下，就地路径实测 80.9 秒，展开路径 121.4 秒） | — | — |

#### Agent Skills

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| Agent Skills | 启用 | `TS_NO_SKILLS=1` 关闭该功能 | `--no-skills` |
| 扫描的技能目录 | 从工作目录向上直到 Git 仓库根目录之间所有已存在的 `.agents/skills`（离得近的优先），再加 `<binDir>/skills`（不存在则创建）；服务端还会把 `<binDir>/skills` 作为上传目录最先扫描，传入 `--skills-dir` 后也不例外 | `TS_SKILLS_DIR`（以路径分隔符分隔的列表；取代默认值） | `--skills-dir <path>`（可重复；取代默认值） |
| 预先启用的技能 | 无（API 请求：除非要求技能，否则无） | — | `--skill <name>`（可重复）；按请求则用 `"skills": [...]` |
| 向模型展示未选中的技能 | Web UI 启用；API 请求（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama`）关闭 | — | `--skills-no-discovery`；按请求则用 `"skills_discovery": false` / `true` |
| `skills_run`（运行技能自带脚本） | **关闭** | **`TS_SKILLS_ALLOW_EXEC=1`** | `--skills-allow-exec` |
| 技能脚本操作系统沙箱 | `required`（无法安全隔离时拒绝） | `TS_SKILLS_SANDBOX` | `--skills-sandbox off\|preferred\|required` |
| 技能脚本网络访问 | **关闭** | `TS_SKILLS_ALLOW_NETWORK=1` | `--skills-allow-network` |
| 每轮可取用技能内容（及代码）的次数 | `8`，开启 `--code-exec` 时为 `24`（范围 1-64） | `TS_SKILLS_MAX_ROUNDS` | `--skills-max-rounds N` |
| 打印注册表后退出 | — | — | `--list-skills` |

`TS_NO_SKILLS` 与 `TS_SKILLS_ALLOW_EXEC` 只要取值不是 `0` 就算开启。两个宿主接受
完全相同的参数拼写，且配置文件的键*就是* CLI 参数（`"skills-dir": ["/srv/skills"]`），
因此同一份配置文件可以同时驱动 CLI 与服务端。完整参考见
[Agent Skills in TensorSharp](docs/agent_skills.md)（英文）。

#### 代码执行（`shell` 工具）

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| `shell`、`read_file`、`write_file` 与 `apply_patch` 工具 | **关闭** | **`TS_CODE_EXEC=1`** | `--code-exec` |
| 安装软件包 | **关闭** | **`TS_CODE_EXEC_ALLOW_INSTALL=1`** | `--code-exec-allow-install` |
| 模型生成命令的不受限主机网络访问 | **关闭** | **`TS_CODE_EXEC_ALLOW_NETWORK=1`** | `--code-exec-allow-network` |
| 一次安装可以指名的包 | 不限（单次安装最多 16 个） | — | `--code-exec-packages <list>` |
| 宿主代办安装使用的软件包索引 | 安装器默认值 | `TS_CODE_EXEC_INSTALL_INDEX` | `--code-exec-install-index <url>` |
| 一次安装可以到达的主机 | `pypi.org`、`files.pythonhosted.org`、`registry.npmjs.org`（传空值 = 不做限制） | `TS_CODE_EXEC_INSTALL_DOMAINS` | `--code-exec-install-domains <list>` |
| 单条命令的时限 | `120` 秒（单次调用最多可要求 10 分钟） | — | `--code-exec-timeout N` |
| 代码轮次采样温度 | 未设置；仍会去掉内置重复惩罚 | — | `--code-exec-temperature 0..2`（负值清除） |
| shell | `bash`，其次 `sh`；Windows 上为 PowerShell | — | `--code-exec-shell <path\|name>` |
| 单条命令保留的输出 | `32768` 字节，从中间截断 | — | `--code-exec-max-output N` |
| 操作系统沙箱 | `required`（无法提供文件系统 / IP 网络隔离时拒绝运行） | — | `--code-exec-unconfined`（CLI 与服务端；Windows 必需） |

`TS_CODE_EXEC`、`TS_CODE_EXEC_ALLOW_INSTALL` 与 `TS_CODE_EXEC_ALLOW_NETWORK`
只要取值不是 `0` 就算开启。模型生成的命令默认无法使用互联网/IP 套接字，但本地
Unix IPC 并非完整隔离边界。联网开关会给予不受限的宿主 IP 网络访问，但不会移除
macOS / Linux 上的写入及主目录读取约束。Linux 还通过 PID 命名空间约束后代进程；
macOS 子进程会继承 Seatbelt，普通进程组也会被清理，但主动脱离进程组的子进程可能
在请求结束后继续运行，每次工具结果都会明确报告这一限制。macOS 仍拒绝常见的
`/private/tmp/com.apple.launchd*` 路径套接字（但保留系统运行时所需的 Mach lookup 与 DNS 必需的精确 mDNSResponder 路径套接字），
并为兼容性保留共享临时目录内的 Unix IPC；Linux 仍隐藏常见的 `/run` 端点，但其宿主
网络命名空间可能暴露抽象套接字以及 `/run` 之外的路径名套接字。装包开关仍是由宿主
代为执行的较窄能力。两个 code-exec 开关都不控制技能脚本；后者使用
`TS_SKILLS_ALLOW_NETWORK` / `--skills-allow-network`。Windows 无法提供文件系统
隔离，因此 CLI 与服务端都仍须传入 `--code-exec-unconfined`。随旧的程序式工具一同
退休的只剩
`--code-exec-languages`：它在启动时会被按名字拒绝，并且没有替代品可指，因为
shell 能够到达 PATH 上的每一个解释器——于是手上还拿着旧脚本的运维者得到的是这条
报错，而不是眼看着一个设置被忽略。

#### 子智能体（仅服务端）

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 聊天端点上由模型自行决定的委派（支持工具的模型族） | Web UI 的 `/api/chat` 启用；API 请求仅在 `"multi_agent": true` 时 | `TS_NO_MULTI_AGENT`（任何非空且不为 `0` 的值）关闭 | `--no-multi-agent`；按请求则用 `"multi_agent": false` / `true` |
| 委派上限：同时活跃 / 子智能体总数、深度、每个子智能体的轮数、共享生成预算、子智能体时限、报告长度 | `3` / `8`、`2`、`8`、`48`、`180` 秒、`8000` 字符 | — | `--agents-max-concurrent`、`--agents-max-count`、`--agents-max-depth`、`--agents-max-rounds`、`--agents-max-generations`、`--agents-timeout`、`--agents-max-result-chars` |
| `worker` 子智能体使用可写工具 | **关闭**（所有子智能体只读） | — | `--agents-allow-worker-tools` |

CLI 没有子智能体。参见 [Web 应用](#web-应用)一节中的子智能体参数与
[Multiple agents](docs/multi_agent.md)（英文）。

#### 采样默认值（仅服务端）

这些变量用于填充请求体未提供的字段。CLI 参数优先于环境变量；除非服务以
`--sampling-precedence request` 启动，否则通过二者之一配置的参数还会优先于请求体。

| 采样字段 | 环境变量 | CLI 等价参数 |
|---|---|---|
| `temperature` | `TENSORSHARP_TEMPERATURE` | `--temperature` |
| `top_k` | `TENSORSHARP_TOP_K` | `--top-k` |
| `top_p` | `TENSORSHARP_TOP_P` | `--top-p` |
| `min_p` | `TENSORSHARP_MIN_P` | `--min-p` |
| `repeat_penalty` | `TENSORSHARP_REPEAT_PENALTY` | `--repeat-penalty` |
| `repeat_last_n` | `TENSORSHARP_REPEAT_LAST_N` | `--repeat-last-n`（CLI 拼写相同） |
| `presence_penalty` | `TENSORSHARP_PRESENCE_PENALTY` | `--presence-penalty` |
| `frequency_penalty` | `TENSORSHARP_FREQUENCY_PENALTY` | `--frequency-penalty` |
| `seed` | `TENSORSHARP_SEED` | `--seed` |
| 最大 token 数 | `MAX_TOKENS` | `--max-tokens` |
| 停止序列 | —（仅 CLI / 请求体支持） | `--stop`（可重复） |
| 采样优先级 | `TENSORSHARP_SAMPLING_PRECEDENCE` | `--sampling-precedence` |

#### 服务托管与上传（仅服务端）

| 功能 | 默认 | 环境变量 |
|---|---|---|
| ASP.NET Core 监听 | `http://0.0.0.0:5000` | `--port` / `--host` / `--urls`，其次 `PORT` / `HOST`，再次 `ASPNETCORE_URLS` |
| 内置 Web UI | 启用 | `TS_NO_WEBUI`（非 `0` 即关闭；`--no-webui`） |
| 上传单文件上限 / 目录配额 / 文件保留时长 | `500` MB / 关闭 / 关闭 | `TS_UPLOAD_MAX_MB`、`TS_UPLOAD_QUOTA_MB`、`TS_UPLOAD_TTL_HOURS`（`--upload-max-mb`、`--upload-quota-mb`、`--upload-ttl-hours`） |
| 上传目录 | `<binDir>/uploads` | `TENSORSHARP_UPLOAD_DIR` |
| 持久化的共享前缀 checkpoint | 启用，`<binDir>/prefix-cache/<model>/` | `TENSORSHARP_PREFIX_CACHE_DIR` 改变根目录；`--no-prefix-cache` 关闭缓存 |
| Jev 端点限制（`POST /v1/systemone`） | 8 MiB 请求体、64 token 画布、同时接纳 32 个请求 | `TS_JEV_MAX_BODY_MB`、`TS_JEV_MAX_CANVAS`、`TS_JEV_MAX_PENDING` |
| 文本 LoRA 适配器目录（启动时加载 + `POST /v1/loras`，最多 32 个适配器） | 未设置：没有适配器，`POST /v1/loras` 返回 403 | `TS_LORAS_DIR`（`--loras-dir` 优先） |
| 文本及原生数字 PDF 上传 | 保留全部提取内容；最终渲染的提示词必须能放入已加载模型的上下文 | — |
| 视频帧抽取 | 1 fps（基于时间，不限制）。支持抽帧的模型（如 DeepSeek V4.1、Qwen 3.8 Flash Next、[Muse-Glimmer 1.5](docs/models/muse-glimmer_zh-cn.md#muse-glimmer-15)）的 OpenAI `video_url` 片段可自带 `fps` / `max_frames`，`VIDEO_MAX_FRAMES` 未设置时上限 16 帧；Qwen 3.8 把采样到的帧两两合并并使用 Qwen-VL 时间轴坐标（见[模型卡](docs/models/qwen38-flash-next_zh-cn.md#视频输入)）。LFM3-Omni 自行读取视频文件（`--video`、`video_url`、Web UI 的 `videoFilePaths`）：不论这些设置如何，都以 2 fps 抽帧并带音轨（见[模型卡](docs/models/lfm3_zh-cn.md#媒体输入)） | `VIDEO_SAMPLE_FPS`、`VIDEO_MAX_FRAMES` |
| DiffusionGemma Web UI 去噪 | 48 步，最大 batch 2 | `DIFFUSION_STEPS`、`DIFFUSION_MAX_BATCH` |

#### 日志（服务端 + CLI）

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 控制台 + 文件日志最低级别 | `Information` | `TENSORSHARP_LOG_LEVEL` | `--log-level`（仅 CLI；服务端没有 `--log-*` 参数） |
| 文件日志输出目录 | `<binDir>/logs` | `TENSORSHARP_LOG_DIR` | `--log-dir`（仅 CLI） |
| 文件日志开关 | 启用 | `TENSORSHARP_LOG_FILE=0` 关闭 | `--log-file 0\|1`（仅 CLI） |
| 控制台日志开关 | 启用 | — | `--log-console 0\|1`（仅 CLI） |

#### 遥测（OpenTelemetry，服务端 + CLI）

各变量的具体作用见[遥测（OpenTelemetry）](#遥测opentelemetry)。

| 功能 | 默认 | 环境变量 | CLI 等价参数 |
|---|---|---|---|
| 导出 trace、指标和日志 | **关闭** | 以下任意一项：**`OTEL_EXPORTER_OTLP_ENDPOINT`**、**`OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT`**、**`APPLICATIONINSIGHTS_CONNECTION_STRING`**、**`TENSORSHARP_OTEL=1`**，或列出 `otlp` / `console` 的 `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` | `--otel-endpoint <url>`（CLI 与服务端；设置 `OTEL_EXPORTER_OTLP_ENDPOINT`） |
| 强制关闭 | — | `OTEL_SDK_DISABLED=true` | — |
| OTLP 协议、请求头、超时 | `grpc`、无、`10000` 毫秒 | `OTEL_EXPORTER_OTLP_PROTOCOL`、`OTEL_EXPORTER_OTLP_HEADERS`、`OTEL_EXPORTER_OTLP_TIMEOUT`；按信号设置用 `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_{HEADERS,PROTOCOL,TIMEOUT}` | — |
| 单种信号的去处 | 设置了端点（或 `TENSORSHARP_OTEL`）时走 OTLP；设置了连接串时另发 Application Insights | `OTEL_{TRACES,METRICS,LOGS}_EXPORTER=otlp,console,none` | — |
| 服务名与 resource 属性 | `tensorsharp-server` / `tensorsharp-cli`；`service.instance.id` = `<机器名>:<pid>` | `OTEL_SERVICE_NAME`、`OTEL_RESOURCE_ATTRIBUTES` | — |
| trace 采样 | 保留每条 trace | `OTEL_TRACES_SAMPLER`、`OTEL_TRACES_SAMPLER_ARG`（Application Insights 接收 trace 时映射到它的采样器） | — |
| 用 Entra ID 连接 Application Insights | 使用连接串中的密钥 | `TENSORSHARP_AZURE_MONITOR_AAD=1` | — |
| 导出日志的最低级别 | 与控制台 / 文件日志相同 | `TENSORSHARP_OTEL_LOG_LEVEL`；服务端也可用 `Logging__OpenTelemetry__LogLevel__Default` | — |
| 导出数据中包含提示词、输出等内容 | **关闭**（脱敏） | **`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`** | — |
| 每个引擎步骤一个 span | 关闭 | **`TENSORSHARP_OTEL_TRACE_STEPS=1`** | — |

#### 原生构建（仅编译期）

下列变量由 `build-linux.sh` / `build-windows.ps1` / `dotnet build` 时自动构建 `TensorSharp.GGML.Native` 的脚本读取，不在运行时生效。

| 功能 | 默认 | 环境变量 | 构建脚本参数 |
|---|---|---|---|
| 在原生构建中启用 GGML CUDA | 根据工具链自动检测 | `TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON` | `--cuda` / `--no-cuda` |
| 在原生构建中启用 GGML Vulkan | 根据已安装的 Vulkan 运行时自动检测；未安装 Vulkan SDK / 开发包时自动下载便携工具链（headers、glslc、SPIRV-Headers） | `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=ON/OFF` | `--vulkan` / `--no-vulkan` |
| 精简 `CMAKE_CUDA_ARCHITECTURES` 列表 | 根据可见 GPU 自动检测 | `TENSORSHARP_GGML_NATIVE_CUDA_ARCHITECTURES` | `--cuda-arch='86-real;89-real'` |
| 原生构建并行度上限 | 使用全部 CPU，并按内存容量限制（`nvcc` 每任务约 3 GB） | `TENSORSHARP_GGML_NATIVE_BUILD_PARALLEL_LEVEL` | — |
| 按基线 CPU（x64 为 AVX2）而非构建机的 CPU 编译 ggml-cpu，用于要在其他机器上运行的库 | 关闭（使用构建机的 CPU） | `TENSORSHARP_GGML_NATIVE_PORTABLE_CPU=ON` | `--portable-cpu`（Windows、Linux） |
| 原生构建使用的 CMake 生成器（Windows） | 有 Ninja 时优先使用，否则用 `Visual Studio NN` | `CMAKE_GENERATOR` | `-G <生成器>` |
| 原生构建使用的 Visual Studio 安装（Windows） | 自动检测，包含被标记为"不完整"的安装 | `TENSORSHARP_VS_INSTALL_DIR` | — |

## 退出码（CLI + Server）

`TensorSharp.Cli` 与 `TensorSharp.Server.Host` 使用同一套有文档约定的退出码，脚本或进程守护程序据此
即可区分"命令行写错了"、"这个模型在这台机器上加载不了"和"这是个 bug"：

| 退出码 | 含义 | stderr 输出 |
|---|---|---|
| `0` | 成功：运行结束、`--help` / `--list-skills` 已打印，或服务端正常关闭。 | — |
| `1` | 配置错误：已移除的参数、服务端上的未知参数（CLI 会忽略它不认识的参数）、非法取值、带了值的开关（`--think=on`）或后面没有值的取值参数、无法读取的 `--config` 文件。CLI 上还包括提示词在模型上下文窗口（`MAX_CONTEXT`）中已不给回复留任何空间的情况（包括 Agent Skills 某一轮让提示词超出窗口）；回复只是写到窗口末尾时则在那里结束，按长度截断处理。 | `Configuration error: <错误说明>` |
| `2` | 模型加载被拒绝；CLI 上也包括已加载的模型在运行前拒绝的单次请求（各阶段所需显存超过设备空闲显存的图像请求）。 | 恰好一行，且是最后一行：`error: model load refused: <原因>`，请求被拒绝时为 `error: request refused: <原因>`。在 `ggml_cuda` 上，ggml 自己的设备列表（`ggml_cuda_init: found N CUDA devices ...`、`ggml_cuda_init: driver X, runtime Y`，每块 GPU 一行 `Device N:`）可能出现在它之前 |
| `130` | 仅 CLI：Ctrl+C 让本次运行的那张图片或那段视频在下一个阶段、去噪步或 VAE 分块行处停止，没有保存任何结果。再按一次 Ctrl+C 会立即结束进程，与其他场景下的 Ctrl+C 相同。 | `Cancelled after <秒数>s; nothing was saved.` |
| 其他任何值 | 不是拒绝，而是 bug 或崩溃。未处理的 .NET 异常会打印堆栈，并在 Linux 和 macOS 上以 `134`（SIGABRT）退出；被操作系统杀掉的进程返回对应信号（内存不足被杀为 `137`）。 | 堆栈信息，请提交问题报告。 |

**什么算"加载被拒绝"**（退出码 `2`）：加载器有意做出的、给出可操作原因的决定——显存不足以容纳
请求的上下文或 `--n-cpu-moe` 设置（消息会给出放得下的数值）、`--backend cuda` 所用的单张设备装不下的量化权重（消息给出两个大小，并建议改用 `--backend ggml_cuda` 配合 `--layer-split` / `--tp`）、设备装不下的 `--tp` 布局、架构不支持的
KV 缓存类型（例如 DeepSeek V4.1 上的 `KV_CACHE_DTYPE=q8_0`）、模型或本机不支持的后端、不是 Qwen-Image-2.1
扩散 Transformer 的 `qwen_image` GGUF、缺失/截断/不是 GGUF 的模型文件、缺失或无效的 DeepSeek V4.1 Engram 元数据、不含该模型系列投影器的 `--mmproj` 目录、在没有多卡路径的架构（DiffusionGemma、Wan、MiniMax-H3）上
组建的分布式 `--tp-node-id` / `--tp-peers` 组，或者显式指定却无法启用的 `--draft-model`（例如服务端上
`--tp N` > 1 时的 Muse-Glimmer DFlash / DFlash2 草稿器）。原生加载器自己的诊断行（`[dsv4] ...`、`[glm] ...`）仍可能出现在错误行之前；
错误行会重复原因，单独读也能看懂。加载过程中其他任何失败——`NullReferenceException`、CUDA 错误、
内存不足导致的中止——都不算拒绝，会保留堆栈信息。唯一的例外：GLM 的原生整模型加载器
放弃的每一次加载都按拒绝报告，包括在设备上分配权重或缓存失败，原因即它的 `[glm]` 那一行。

**请求被拒绝**（退出码 `2`，仅 CLI）：已加载的模型在运行任何部分之前拒绝的请求，原因中给出各项大小——即使释放其他所有组件，图像请求最耗显存的阶段所需仍超过设备的空闲显存（例如 20 GB 显卡上 Q5_K_M DiT 的 MiniMax-H3-Image 4096x4096，或该卡上任意尺寸的 Q8_0）。文本请求也是如此：即使归还所有已结束会话占用的显存、也没有其他请求在运行，设备仍放不下它的 K/V slot 或它的某一步时，请求被拒绝，原因中给出它需要的字节数与空闲的字节数（`gemma4: chat-1 needs a slot of 126,720 cells, 2,775 MiB of device memory, and the device has 512 MiB free of 23,987, ...`）；缩短提示或调小 `max_tokens` 即可放下。运行中的服务端对同样的拒绝返回 `507`，原因按该路由的错误格式给出（`{ "error": "<原因>" }`；`/v1` 上为 `{ "error": { "message", "type" } }`），流式回复已经开始时则作为该流的错误帧，模型保持加载，继续处理下一个请求。有其他请求在运行时，显存不足的请求会等待它们结束而不是被拒绝。在 ggml-cuda 内核内部失败的分配仍会结束进程（`134`）。

以 `2` 退出之前，服务端会先释放被拒绝的加载留下的资源（模型服务与 ggml 后端），并且不会打开端口。
拒绝的堆栈本来就是噪音，所以只在 Debug 级别记录：`TENSORSHARP_LOG_LEVEL=Debug`（两个宿主都适用）
或 `--log-level debug`（CLI）即可看到。

运行中的服务端收到的加载请求被拒绝时，进程不会退出。`POST /api/models/load` 返回 `500` 和
`{ "ok": false, "error": "<原因>", "refused": true, "loadedModel": "<文件>" }`；之前已加载的模型会被恢复，
并写在 `loadedModel` 中，恢复不了时为 `null`。需要重新加载托管模型的 OpenAI 或 Ollama 请求会以该协议的
错误格式返回同样的原因，服务端继续提供服务。

## 服务端日志

每一轮 chat / generate 请求开始与结束时，服务都会打出一条结构化的
Information 级别日志。只需对日志文件做一次 grep，即可获得紧凑的请求—响应审计
轨迹，无需重放任何流量。

| 事件 ID | 触发位置 | 字段 |
|---|---|---|
| `ChatStarted`（1500） | `chat.start`、`generate.start` 以及各协议的请求横幅 | 采样配置、消息与附件计数、`userInput=`（最近一条用户消息的有界预览），以及 `fullInput=`（本轮全部消息的 JSON 数组，包含附件路径、原始字符数，正文最多 512 个字符）。内联上传文档会替换为省略标记，但保留末尾用户指令；`/api/generate` 同样仅记录有界 prompt 预览。 |
| `ChatCompleted`（1502） | `chat.complete`、`generate.complete` | token 数、KV 缓存复用（`kvReused`、`kvReusePercent`）、TTFT、耗时、吞吐、终止原因，以及完整的模型原始输出（思维链 + 结果） |
| `ChatAborted`（1503） | 客户端中途断开 | 已生成的部分输出、当时的 KV 复用占比 |
| `KvCacheReusePlan`（1510） | 每次前缀复用判断 | `Debug` 级的细粒度分支信息（精确匹配 / 部分复用 / 完整重置） |
| `HttpRequestStarted/Completed`（1100/1101） | 每个 HTTP 请求 | method、path、远端 IP、状态码、耗时；`/api/queue/status` 被降级到 `Debug`，避免 UI 高频轮询淹没每轮日志 |

模型原始输出会保留 `<think>...</think>`、`<|channel|>analysis` 等内联标记，因
此完成日志可以同时看到推理过程与最终用户可见结果。输入正文会刻意限制长度：
无损上传的文档不会再被完整复制到日志中，从而避免额外内存/IO 峰值和意外泄露
文档内容。上传清单与 `contentChars` 仍保留可用的审计元数据；如需逐字节重放，
请另行捕获请求。视频的采样帧只计数、不逐个列出：上传清单列出视频文件（`"mediaType":"video"`），
帧所在的每个文件夹各一条 `"mediaType":"video_frames"` 记录并带 `count`，`fullInput` 中该消息带
`videoFrames` 和 `videos`。设置 `TENSORSHARP_LOG_LEVEL=Warning` 可关闭逐轮信息日志。

`fullInput` 字段示例（为便于阅读做了缩进，实际日志为单行）：

```json
[
  {"role":"system","content":"你是一个有帮助的助手。","contentChars":11},
  {"role":"user","content":"世界上最高的山是哪座？","contentChars":11},
  {"role":"assistant","content":"珠穆朗玛峰。","contentChars":6},
  {"role":"user","content":"它有多高？","contentChars":5,"images":["/uploads/mountain.jpg"]}
]
```

同样的 KV 缓存复用统计会通过所有 API 透出：

- **Web UI SSE**（`POST /api/chat`） —— `done` 事件携带 `promptTokens`、`kvReusedTokens`、`kvReusePercent`。
- **Ollama NDJSON**（`POST /api/generate`、`POST /api/chat/ollama`） —— 流式末尾 chunk 与非流式响应均携带 `prompt_cache_hit_tokens`（int）和 `prompt_cache_hit_ratio`（0..1）。
- **OpenAI**（`POST /v1/chat/completions`） —— `usage` 块携带 `prompt_tokens_details.cached_tokens`，与 OpenAI 标准扩展一致，现有 SDK 可直接读取。

Web UI 中每条助手消息下方的统计行也会展示命中率（例如 `187 tokens · 2.1s · 87.2 tok/s · KV 420/512 (82%)`）。

## 遥测（OpenTelemetry）

`TensorSharp.Server.Host` 与 `TensorSharp.Cli` 可以用 OpenTelemetry 导出 trace、指标和日志：通过
OTLP 发往任意 collector 或看板（Aspire 看板、Jaeger、Grafana、OpenTelemetry Collector），直接发往
Azure Application Insights，或同时发往两者。遥测默认关闭。什么都不设置时不会启动 OpenTelemetry SDK，
TensorSharp 自身的埋点也因为没有监听者而不记录任何数据。现成的后端与 Application Insights 查询见
[`examples/opentelemetry/`](examples/opentelemetry/README.md)（英文）。

### 开启方式

只要设置了下列任意一项，遥测即开启：

| 设置 | 导出内容 |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT=<url>`，或 `--otel-endpoint <url>` | trace、指标和日志都通过 OTLP 发往该端点 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT=<url>` | 对应的那一种信号通过 OTLP 发往它自己的端点 |
| `APPLICATIONINSIGHTS_CONNECTION_STRING=<连接串>` | 每种已开启的信号都在进程内额外发往 Application Insights |
| `TENSORSHARP_OTEL=1` | 三种信号都通过 OTLP 发往默认端点：`grpc` 为 `http://localhost:4317`，`http/protobuf` 为 `http://localhost:4318` |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` 中列出 `otlp` 或 `console` | 对应信号发往它列出的去处 |

无论其他变量如何设置，`OTEL_SDK_DISABLED=true` 都会让遥测保持关闭。

```bash
# 服务端：导出到本机上的 collector 或看板
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 \
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_cuda

# 改用命令行参数，CLI 同样支持
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --otel-endpoint http://localhost:4317
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --otel-endpoint http://localhost:4317
```

`--otel-endpoint <url>`（或 `--otel-endpoint=<url>`）是两个宿主上唯一的遥测参数。它要求绝对的
`http://` 或 `https://` URL，多次给出时以最后一次为准；它会设置 `OTEL_EXPORTER_OTLP_ENDPOINT`，覆盖从
环境继承来的值。其他设置都是环境变量。[配置文件](config/README.md#environment-defaults)（英文）两者都能
携带：参数写成 `"otel-endpoint"` 键，变量写进 `"environment"` 对象，其中进程环境里已有的值优先于文件中的值：

```json
{
  "model": "./models/model.gguf",
  "otel-endpoint": "http://collector:4317",
  "environment": {
    "OTEL_SERVICE_NAME": "tensorsharp-gpu01",
    "OTEL_RESOURCE_ATTRIBUTES": "deployment.environment=staging"
  }
}
```

共享的或提交到仓库的配置文件中不要放 OTLP API 密钥和连接串。

TensorSharp 无法使用的值会让两个宿主在启动前就停止，输出 `Configuration error: ...` 并以退出码 `1`
退出：不是绝对 `http://` / `https://` URL 的端点（或没有给出 URL 的 `--otel-endpoint`），或遥测开启时
无法识别的 `TENSORSHARP_OTEL_LOG_LEVEL`。协议和按信号设置的各项只在确实有信号通过 OTLP 导出时才检查；此时
`grpc` 与 `http/protobuf` 以外的协议、不是正整数毫秒的按信号超时同样是配置错误。`OTEL_*` 变量由本机上所有
OpenTelemetry 程序共用，因此为其他程序设置的值，在 TensorSharp 的遥测关闭或只发往 Application Insights 时，
绝不会阻止它启动。TensorSharp 不认识的导出器名称，或 Application Insights
导出器无法应用的采样器，会被忽略，并在一行 `Telemetry: <警告>` 中报告。

### 启动日志行

两个宿主都会紧接在日志初始化那一行之后，输出一条以 `Telemetry: ` 开头的 Information 日志，列出每种信号
的去处、目标地址、服务名、是否开启内容捕获，以及 trace 采样器：

```text
Telemetry: traces(otlp) metrics(otlp) logs(otlp) -> OTLP http://localhost:4317 (grpc); service tensorsharp-server; content capture off; sampler parentbased_always_on
Telemetry: traces(otlp,azuremonitor) metrics(otlp,azuremonitor) logs(otlp,azuremonitor) -> OTLP http://localhost:4317 (grpc), Azure Monitor; service tensorsharp-server; content capture off; sampler azuremonitor fixed_percentage(1)
Telemetry: off (no OTLP endpoint, APPLICATIONINSIGHTS_CONNECTION_STRING or TENSORSHARP_OTEL set)
```

这一行从不显示 OTLP 请求头或连接串，并会去掉端点中的 `user:password@` 部分。某种信号自己的 OTLP 端点或协议
显示在括号内、通用协议之后：`OTLP http://localhost:4317 (grpc; metrics: http/protobuf)`，或
`OTLP http://collector:4317 (grpc; traces: http://tempo:4318/v1/traces http/protobuf)`。
`Azure Monitor (Entra ID)`、`content capture ON` 和 `engine step spans ON` 表示下文对应的可选项已开启。

### 配置项

开关类变量接受 `1`、`true`、`yes` 或 `on`。

| 变量 | 作用 |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | 所有信号的 OTLP 端点。`grpc` 通常使用 4317 端口；`http/protobuf` 通常使用 4318 端口，且 SDK 会追加 `/v1/traces`、`/v1/metrics` 和 `/v1/logs`。 |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `grpc`（默认）或 `http/protobuf`。有信号通过 OTLP 导出时，其他取值（包括 `http/json`）都是配置错误；否则不读取该变量。 |
| `OTEL_EXPORTER_OTLP_HEADERS` | 每次 OTLP 导出附带的 `key=value,...` 请求头，例如 Aspire 看板需要的 `x-otlp-api-key=<key>`。 |
| `OTEL_EXPORTER_OTLP_TIMEOUT` | 导出超时（毫秒），由 SDK 读取（默认 `10000`）。 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT` | 该信号的 OTLP 端点，按原样使用，因此 `http/protobuf` 的 URL 要包含路径（`http://collector:4318/v1/traces`）。没有自己端点的信号不受影响：既没有通用端点也没有 `TENSORSHARP_OTEL` 时，它们保持关闭。 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_HEADERS` | 替换该信号的 `OTEL_EXPORTER_OTLP_HEADERS`。与下面两项一样，只在该信号通过 OTLP 导出时读取。 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_PROTOCOL` | 该信号的协议，`grpc` 或 `http/protobuf`；其他取值是配置错误。 |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_TIMEOUT` | 该信号的导出超时，正整数毫秒；其他取值是配置错误。 |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` | 该信号除 Application Insights 之外的去处，逗号分隔：`otlp`、`console`（标准输出）或 `none`。设置后它取代默认选择：`otlp` 发往已配置的端点（或默认端点），`none` 让该信号对所有去处关闭，包括 Application Insights。未设置时，只要设置了通用端点、该信号自己的端点或 `TENSORSHARP_OTEL`，该信号就走 OTLP。无法识别的名称会被忽略并给出警告。这些变量由 TensorSharp 自己读取，.NET SDK 并不读取它们。 |
| `OTEL_SDK_DISABLED` | `true`：无论其他设置如何都关闭（`Telemetry: off (OTEL_SDK_DISABLED=true)`）。 |
| `OTEL_SERVICE_NAME` | 服务名。默认 `tensorsharp-server`，CLI 为 `tensorsharp-cli`。 |
| `OTEL_RESOURCE_ATTRIBUTES` | `key=value,...` 形式的 resource 属性，优先于 TensorSharp 自带的属性：`service.version`（TensorSharp 版本）、`service.instance.id`（`<机器名>:<pid>`）、`host.name`、`process.pid`，以及取自服务器解析后的放置配置（`--tp-node-id` / `--tp`，未给出时为 `TENSORSHARP_TP_NODE_ID` / `TENSORSHARP_TP_DEGREE`）的 `tensorsharp.tp.node_id` / `tensorsharp.tp.degree`。 |
| `OTEL_TRACES_SAMPLER`、`OTEL_TRACES_SAMPLER_ARG` | trace 采样。默认 `parentbased_always_on`：保留每条 trace，并遵循客户端 `traceparent` 的采样决定。不接 Application Insights 时由 SDK 按标准取值处理（`traceidratio` 配合 `OTEL_TRACES_SAMPLER_ARG=0.1` 保留 10%）。Application Insights 接收 trace 时，该值会映射到它的采样器上，见 [Application Insights](#application-insights)。 |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | Application Insights 连接串。每种已开启的信号都会额外发往那里；单独设置它就会开启全部三种信号。 |
| `TENSORSHARP_AZURE_MONITOR_AAD` | 开关：用 Entra ID（`DefaultAzureCredential`）代替连接串中的密钥向 Application Insights 认证。仍然需要连接串；没有连接串时它不起作用。 |
| `TENSORSHARP_OTEL` | 开关：开启遥测，OTLP 发往默认端点，适合本机上的 collector 或看板。 |
| `TENSORSHARP_OTEL_LOG_LEVEL` | 导出日志的最低级别：`Trace`、`Debug`、`Information`、`Warning`、`Error`、`Critical` 或 `None`。默认与控制台和文件日志相同（`TENSORSHARP_LOG_LEVEL`，CLI 上为 `--log-level`）。它不影响控制台和文件日志。`Microsoft.AspNetCore` 类别在导出中保持 `Warning`，与控制台一致。 |
| `Logging__OpenTelemetry__LogLevel__Default` | 仅服务端：设置同一级别的 ASP.NET Core 配置键（也可写在 `appsettings.json` 中；按类别设置时用 `Logging__OpenTelemetry__LogLevel__<类别>`）。它与 `TENSORSHARP_OTEL_LOG_LEVEL` 二选一，不要同时设置。 |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `true`：同时导出内容（提示词、模型输出、工具参数与结果、命令、上传文件名与路径）。默认关闭；见[哪些内容不会导出](#哪些内容不会导出)。 |
| `TENSORSHARP_OTEL_TRACE_STEPS` | 开关：每个引擎步骤生成一个 `inference.step` span，用于剖析单次运行。数据量大，生产环境请保持关闭。 |

OpenTelemetry .NET SDK 自己读取的其他标准变量，例如 `OTEL_BSP_SCHEDULE_DELAY`、
`OTEL_BLRP_SCHEDULE_DELAY` 和 `OTEL_METRIC_EXPORT_INTERVAL`，按 OpenTelemetry 文档的说明生效。
例外是 Application Insights：无论 `OTEL_METRIC_EXPORT_INTERVAL` 设为多少，它都每 60 秒接收一次指标
（其导出器固定了这个间隔）。无论哪种方式，服务端和 CLI 在停止时、模型仍处于加载状态时都会再导出一次指标，
因此运行时间很短也能报告各项 gauge。服务端在停止提供服务时执行这次导出，连同已收集的 span 和日志一起，总共最多
等待 5 秒；之后它继续释放模型，较慢或无法连接的导出器在后台完成导出或超时，导出器被释放时还会再刷出一次。
CLI 在运行结束时执行这次导出，即单次模式结束或交互式会话退出时，同样最多等待 5 秒；交互式重置（新的系统提示词、
更换技能）或 `/model` 切换会跳过它，因此提示符从不等待导出。

### 记录哪些 trace

一次聊天请求（`POST /v1/chat/completions`、`/v1/responses`、Ollama 的 `/api/chat/ollama`，或 Web UI
的 `/api/chat`）是一条 trace：

```text
POST /v1/chat/completions      HTTP 服务端 span：tensorsharp.request_id、tensorsharp.protocol、gen_ai.response.id
└─ chat <model>                gen_ai.request.model、gen_ai.request.* 采样参数、gen_ai.usage.input_tokens /
   │                           output_tokens / cache_read.input_tokens、gen_ai.response.finish_reasons、
   │                           tensorsharp.ttft_ms、tensorsharp.backend、tensorsharp.outcome、
   │                           tensorsharp.prompt.uncached_tokens、tensorsharp.prefill.tokens_per_second、
   │                           tensorsharp.decode.tokens_per_second
   ├─ prompt.render            套用聊天模板并分词，直到请求进入引擎
   │  └─ prompt.media          图片、视频帧和音频经过编码器；tensorsharp.media.*
   ├─ inference.queue          等待调度器
   ├─ inference.prefill        直到生成第一个 token；tensorsharp.compute.prefill_ms
   ├─ inference.decode         其余部分；tensorsharp.compute.decode_ms
   │  ├─ inference.reasoning   进行了推理的回复：直到推理结束；gen_ai.usage.reasoning.output_tokens、
   │  │                        tensorsharp.reasoning.closed_by、tensorsharp.reasoning.token_limit
   │  └─ inference.answer      推理结束之后；tensorsharp.answer.output_tokens
   └─ inference.speculation    投机解码开启时与 decode 并列：tensorsharp.speculative.*
```

- `<model>` 是不含目录和扩展名的模型文件名。`tensorsharp.request_id` 就是服务端返回的
  `X-TensorSharp-Request-Id`（取前 64 个字符），因此凭客户端给出的 id 即可找到对应的 trace。
  `gen_ai.response.id` 位于 OpenAI 路由的服务端 span 上：`chatcmpl-...` 总是设置；`resp_...` 只在
  `/v1/responses` 请求带 `"store": false`（或开启了内容捕获）时设置，因为凭已存储响应的 id 就能读回整个响应。
  客户端若发送 W3C `traceparent` 请求头，该请求会落在客户端自己的 trace 中。
- `inference.*` span 记录的是墙钟时间。连续批处理下它会与其他请求重叠，因此
  `tensorsharp.compute.prefill_ms` 和 `tensorsharp.compute.decode_ms` 给出本请求自己占用的引擎时间。
- `tensorsharp.prompt.uncached_tokens` 是提示词中未由前缀缓存提供的 token 数。
  `tensorsharp.prefill.tokens_per_second` 是它除以从请求首次被调度到第一个 token 的时间，
  `tensorsharp.decode.tokens_per_second` 是第一个 token 之后的 token 数除以之后的时间：即本请求实际得到的速度，
  便于按提示词长度或同时运行的请求数拆分。区间为空的速率不记录。
- 每个 chat span 都有 `tensorsharp.reasoning.requested`（是否开启思考）。进行了推理的回复还记录推理 token 数
  （`gen_ai.usage.reasoning.output_tokens`，与 OpenAI usage 报告的数相同）、推理由什么结束
  （`tensorsharp.reasoning.closed_by`）、思考预算的上限（`tensorsharp.reasoning.token_limit`）、推理用时
  （`tensorsharp.reasoning.duration_ms`），以及从请求开始到答案开始的时间（`tensorsharp.time_to_answer_ms`）。
  推理由以下之一结束：
  - `model`：模型自己结束。
  - `budget`：思考预算（`TS_THINKING_BUDGET`）强制结束。
  - `stop`：推理中抽到的停止 token 被改为结束推理。
  - `repetition`：重复检测结束了推理。
  - `loop`：推理反复写同一模板行，被结束。
  - `unclosed`：请求结束时推理仍未结束。

  `inference.reasoning` 与 `inference.answer` 在推理结束处把 `inference.decode` 分为两段。关闭思考时仍会推理的
  模型系列（Nemotron-H Reasoning-128K、LFM3）记录 `requested=false` 及其推理 token 数。`chat.complete` 日志行
  带有 `reasoningTokens` 和 `reasoningClosedBy`；开启内容捕获时，回复的推理是 `gen_ai.output.messages` 中独立于
  正文的 `reasoning` 部分。
- 走了投机解码（MTP/NextN、DFlash 草稿模型、n-gram）的请求还有一个 `inference.speculation`，时间范围与
  `inference.decode` 相同。它记录草稿器（`tensorsharp.speculative.speculator`：`draft-head`、`block` 或
  `ngram`）及其窗口（`.draft_window`）；起草与接受的 token（`.tokens.drafted`、`.tokens.accepted`、
  `.acceptance`）；验证、普通、回滚与暂停的步数（`.steps.*`）；各阶段总耗时（`.phase.draft_ms`、`.verify_ms`、
  `.commit_ms`、`.snapshot_ms`、`.rollback_ms`、`.catch_up_ms`、`.plain_ms`）；以及代价调控器的测量值
  （`.governor.plain_ms_per_token`、`.spec_ms_per_token`、`.wins`、`.losses`）。引擎的 "Speculative decoding
  stats" 日志行就在这个 span 下写出，因此位于该请求的 trace 中。其 `tensorsharp.speculative.outcome` 为 `ran`。
- 投机解码开启时，解码了两个及以上 token 却没有走投机解码的请求也有一个 `inference.speculation` span，
  `tensorsharp.speculative.outcome=declined`，原因记在 `tensorsharp.speculative.declined`：`unavailable`
  （所选算法无法服务该模型）、`no_draft_head`、`no_trunk`、`refused_by_model`、`unprofitable`、
  `multi_sequence`、`paged_storage`、`pending_multimodal`、`fused_cache`、`adapter`、`prefix_reuse`、
  `cannot_seed`、`too_few_tokens`，没有任何步骤记下原因时为 `unknown`。
- Ollama 的 `/api/generate` 为 `text_completion <model>`。嵌入请求（`/v1/embeddings`、`/api/embed`）为
  `embeddings <model>`，带 `tensorsharp.embedding.inputs`。
- 带图片、视频或音频的提示词在 `prompt.render` 下有一个 `prompt.media`：等待媒体准备锁的时间
  （`tensorsharp.media.lock_wait_ms`，锁被某个引擎步骤或另一个请求的编码占用）、编码器运行以及把输出放入提示词。
  它记录历史中的媒体（`tensorsharp.media.images`、`.video_frames`、`.videos`、`.audio`）、提示词最终得到的
  媒体（`tensorsharp.media.spans`，一张图片、一对帧或一段音频各算一个，以及 `tensorsharp.media.tokens`），
  过长的提示词重新准备过媒体时还有 `tensorsharp.media.preparations`。只有聊天管线记录它，CLI 和
  DiffusionGemma 不记录。
- DiffusionGemma 的聊天 span 下有 `prompt.render` 和一个 `diffusion.denoise` span，每次预览对应一个
  `preview` 事件。Jev 请求（`POST /v1/systemone`）是一个 `chat <model>` span。
- Skills 与代码执行回合每轮记录一个聊天 span（`tensorsharp.round`）；TensorSharp 执行的每次工具调用记录
  一个 `execute_tool <tool>` span（`gen_ai.tool.name`、`gen_ai.tool.call.id`、`tensorsharp.outcome`），
  工具运行命令时其下还有一个 `codeexec.run` span（`tensorsharp.codeexec.shell`、`.sandbox`、
  `.exit_code`、`.timed_out`、`.output_bytes`）。
- 模型加载为 `model.load`（`tensorsharp.model.file`、`gen_ai.request.model`、`tensorsharp.backend`、
  `tensorsharp.model.architecture`、大于 1 时的张量并行与按层切分度数、模型带草稿头时的草稿器
  （`tensorsharp.model.draft_head`：`per_token` 或 `block`；从单独 GGUF 挂载的还有 `tensorsharp.model.draft_file`），
  以及结果），启动时的加载也包括在内；
  卸载为 `model.unload`。
- TensorSharp 自己发起的模型调用带有 `tensorsharp.internal=true` 和 `tensorsharp.origin`：启动预热为
  `prefix-cache-warmup`，CLI 的 `--warmup-runs` 预热轮为 `warmup`，知识库为 `knowledge-rerank` 和
  `knowledge-media-extract`。面向客户端的看板应把它们排除在外。
- Qwen-Image-2.1 的图像（无论来自服务端还是 CLI）为 `generate_image <model>`，带 `tensorsharp.image.mode`
  （`generate` 或 `edit`）、实际生成所用的尺寸与步数（`tensorsharp.image.width`、`.height`、`.steps`）、
  请求设置了时的 `.cfg`、`.seed`、编辑时的 `.references`，以及结果。
- `/health` 与 Web UI 对 `/api/queue/status` 的轮询不生成 span，也不计入 ASP.NET Core 的
  `http.server.request.duration` 指标。遥测运行期间，进程通过 `HttpClient` 发出的调用记为客户端 span。

请求、工具、模型加载与媒体 span 结束时都带有 `tensorsharp.outcome`：`completed`；`cancelled`（客户端
断开或请求被停止，不算错误）；`refused`（开始工作前就被拒绝，`error.type` 为一个简短代码，例如
`context_overflow`、`model_unloaded`、`invalid_request`）；或 `failed`（span 状态为 Error，`error.type`
为异常的完整类型名，从不包含异常消息）。有两种情况不同。工具运行后向模型报告失败（退出码非零、无法读取某个
文件）时以 `failed` 结束，`error.type=tool_error`，且不设 Error 状态。被拒绝的 `model.load`（文件缺失或无效、
内存不足）会把 span 状态设为 Error，因为模型仍未加载，其 `error.type` 是异常的完整类型名，而不是简短代码。

**视频。** MiniMax-H3 或 LTX 2.5 生成的一段视频（`POST /v1/videos/generations`、`/api/video-generate`、
Video Studio 任务或 CLI）是一个 `generate_video <model>` span，每个阶段（phase）一个子 span，阶段内的
每个子阶段（stage）再各一个子 span：

```text
generate_video <model>         tensorsharp.video.mode / width / height / frames / fps / steps / seed / audio、tensorsharp.outcome
├─ video.queue                 等待"一次只生成一段"的视频锁（服务端）
├─ lora.apply                  应用 LoRA 插件时（服务端）
├─ reference-encode            LTX 2.5 的参考图像或参考视频（提供时）
├─ image-encode                LTX 2.5 的图像引导（提供时）
├─ text-encode                 MiniMax-H3 子阶段：text-encoder、prefault-wait、dit-load、image-encode、reference-encode
├─ denoise                     每个去噪步一个 "step" 事件；LTX 2.5 子阶段：first-pass、upscale、
│                              refine-image-encode、refinement（没有第二阶段时为 single-pass）
├─ vae-decode                  MiniMax-H3 子阶段：denoiser-release、vae-open、vae-decode
├─ audio-decode
└─ video.export                写出 MP4：tensorsharp.video.codec、tensorsharp.video.bytes
```

阶段 span 带 `tensorsharp.video.phase`，子阶段 span 另带 `tensorsharp.video.stage`，以及模型报告的数值，
例如 `dit-load` 上的 `tensorsharp.video.cached` 和 LTX 2.5 `text-encode` 上的
`tensorsharp.video.prompt_cache_hit`。无论服务端还是 CLI，`<model>` 都与聊天一样是已加载文件的名称；在 CLI
上每段视频都是一条独立 trace 的根，文件没能保存的视频以 `failed` 结束。`tensorsharp.video.mode` 取 `t2v`、
`i2v`、`fl2v`、`ref`、`keyframes` 或 `other` 之一。服务端拒绝的视频请求（模型不对、参数错误、配额不足）
单独记录一个很短的 `generate_video` span，带 `tensorsharp.outcome=refused`。其他视频模型（Wan）同样有
视频 span，以及它们报告的阶段。

**Video Studio。** 每个 Studio 任务是一条独立的 trace，即 `studio.job generate` 或 `studio.job render`，
并链接（link）到提交它的那个请求；该链接保存在任务的 `job.json` 中，重启后依然有效。这个 span 从任务入队
时开始，子 span 包括 `studio.queue`、每个 Studio 阶段一个的 `studio.stage <stage>`（`starting`、
`model-identity`、`encoding`、`importing`、`cancelling`、`rendering`、`validating`），以及生成过程的
`generate_video` span。它带有 `tensorsharp.studio.job_id`、`.job_kind`、`.project_id` 和结果。从未运行
的任务（排队时被取消、启动时发现的、关闭时仍在排队的）会得到一个时长为零的 span。

**引擎步骤。** 设置 `TENSORSHARP_OTEL_TRACE_STEPS=1` 后，每个引擎步骤都是一个独立的 `inference.step`
span，链接到该步所运行序列中最多 32 个的聊天 span，并带有 `tensorsharp.model.architecture`、
`tensorsharp.engine.batch_size`、`tensorsharp.engine.step_kind`（`prefill`、`decode` 或 `mixed`）和
`tensorsharp.engine.scheduled_tokens`。

**CLI** 记录同样的聊天 span（每次生成一条 trace）、`codeexec.run` 和视频，各自是独立的 trace。它没有 HTTP
span、`model.load` 和 `execute_tool` span。退出前（包括因意外错误而停止时）它会把剩余数据刷出，日志也在其中；
collector 很慢或无法连接时可能要多等几秒。要让 CLI 的 resource 带上节点 id，请设置 `TENSORSHARP_TP_NODE_ID`，
而不是使用 `--tp-node-id`。

**日志。** 导出的日志记录带有 trace 与 span id，在 HTTP 请求期间还带有 `tensorsharp.request_id` 和
`tensorsharp.protocol`；请按 `tensorsharp.request_id` 搜索。日志 scope 不会导出：ASP.NET Core 的 scope
带有原始请求路径（上传文件的文件名、代码产物的运行 id、已存储响应的 id），还在同一个 `RequestId` 键下放着它
自己的 id；而 trace 与 span id 可以找到带有模型、后端和会话信息的 span。控制台和日志文件保留各自的 scope。
引擎线程写出的日志行既没有 trace id，也没有请求 id；聊天 span 上的 `tensorsharp.engine_request_id` 可以把它们
关联到所属的请求。

### 指标

meter 为 `TensorSharp` 和 `TensorSharp.Studio`，另有 .NET 的 `System.Runtime`、`System.Net.Http`，服务端
还有 ASP.NET Core 的 meter。指标属性保持低基数：id、提示词、尺寸和计数只出现在 span 上。`gen_ai.*` 名称
遵循 OpenTelemetry GenAI 语义约定，该约定仍处于开发阶段，今后可能变化。

| 指标 | 类型、单位 | 属性 |
|---|---|---|
| `gen_ai.server.request.duration` | histogram，`s` | `gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`、`tensorsharp.backend`、`tensorsharp.protocol`、`tensorsharp.origin`、`tensorsharp.outcome`、`error.type` |
| `gen_ai.server.time_to_first_token` | histogram，`s` | 同上，但不含 `tensorsharp.outcome` 和 `error.type`；只统计成功完成的请求 |
| `gen_ai.server.time_per_output_token` | histogram，`s` | 同首 token 时间；只统计至少输出两个 token 的成功请求 |
| `tensorsharp.tokens` | counter，`{token}` | 同首 token 时间，另加 `tensorsharp.token.type`（`input`、`output`） |
| `tensorsharp.tokens.cache_read` | counter，`{token}` | 同首 token 时间。由前缀缓存提供的提示 token，是 `input` 的子集 |
| `tensorsharp.tokens.reasoning` | counter，`{token}` | 同首 token 时间。用于推理的输出 token，是 `output` 的子集 |
| `tensorsharp.reasoning.requests` | counter，`{request}` | 同首 token 时间，另加 `tensorsharp.reasoning.closed_by`。进行了推理的请求，按推理由什么结束分 |
| `tensorsharp.reasoning.duration` | histogram，`s` | 同 `tensorsharp.reasoning.requests`。从推理的第一个 token 到推理结束 |
| `tensorsharp.engine.step.duration` | histogram，`s` | `tensorsharp.model.architecture`、`tensorsharp.engine.step_kind` |
| `tensorsharp.engine.batch.size` | histogram，`{sequence}` | `tensorsharp.model.architecture`、`tensorsharp.engine.step_kind` |
| `tensorsharp.engine.step.prefill_tokens` | histogram，`{token}` | `tensorsharp.model.architecture`、`tensorsharp.engine.step_kind`。一步前向的提示词 token 数 |
| `tensorsharp.engine.inter_token.duration` | histogram，`s` | `tensorsharp.model.architecture`、`tensorsharp.engine.step_kind`（产生该 token 的步骤）。同一序列相邻两个输出 token 的间隔；`mixed` 与 `decode` 的差即与提示词共用步骤的代价 |
| `tensorsharp.prefix_cache.lookups` | counter，`{lookup}` | `tensorsharp.model.architecture`、`tensorsharp.prefix_cache.outcome`（`full`、`partial`、`miss`）、`tensorsharp.prefix_cache.source` |
| `tensorsharp.engine.step.phase.duration` | histogram，`s` | `tensorsharp.model.architecture`、`tensorsharp.engine.step.phase`（`sample`、`issue`、`draft`、`verify`）、`tensorsharp.engine.rows`；批量解码步骤中主机各部分的耗时：采样、下发该步的 GPU 工作，以及投机步骤的起草与验证 |
| `tensorsharp.speculative.accepted_length` | histogram，`{token}` | `tensorsharp.model.architecture`、`tensorsharp.speculative.speculator`、`tensorsharp.speculative.drafted`；一个验证窗口保留的草稿 token 数 |
| `tensorsharp.slots` | gauge，`{slot}` | `tensorsharp.model.architecture`、`tensorsharp.slot.state`（`running`、`retained`）；`tensorsharp.slots*`、`tensorsharp.cuda_graph.*` 与 `forward.issue_time` / `.wait_time` 来自自带序列 slot 并上报它们的模型（`IServingTelemetrySource`），唯一的这类模型是已移除的 Qwen3.8-Flash-Next 直连 CUDA 引擎，目前没有模型上报 |
| `tensorsharp.slots.memory` / `.capacity` | gauge，`By` / `{token}` | `tensorsharp.model.architecture` |
| `tensorsharp.slots.grows`、`.grow_failures` | counter | `tensorsharp.model.architecture` |
| `tensorsharp.slots.reclaims` | counter，`{slot}` | `tensorsharp.model.architecture`、`tensorsharp.slot.reclaim_reason`（`new_slot`、`growth`） |
| `tensorsharp.slots.rewinds` | counter，`{rewind}` | `tensorsharp.model.architecture`、`tensorsharp.rewind.route`（`checkpoint`、`replay`、`reset`、`refused`） |
| `tensorsharp.slots.rewind.replayed_tokens` | counter，`{token}` | `tensorsharp.model.architecture` |
| `tensorsharp.cuda_graph.captures`、`.launches` | counter | `tensorsharp.model.architecture`、`tensorsharp.cuda_graph.kind`（`solo`、`batched`） |
| `tensorsharp.cuda_graph.capture_failures` | counter，`{failure}` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.forward.issue_time`、`.wait_time` | counter，`s` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.requests.running`、`.waiting` | gauge，`{request}` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.steps` | counter，`{step}` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.forward.time` | counter，`s` | `tensorsharp.model.architecture` |
| `tensorsharp.kv_cache.blocks.used`、`.total` | gauge，`{block}` | `tensorsharp.model.architecture` |
| `tensorsharp.speculative.tokens.drafted`、`.accepted` | counter，`{token}` | `tensorsharp.model.architecture`、`tensorsharp.speculative.speculator` |
| `tensorsharp.speculative.requests` | counter，`{request}` | `tensorsharp.model.architecture`、`tensorsharp.speculative.outcome`（`ran`、`declined`），以及 `tensorsharp.speculative.speculator`（ran）或 `tensorsharp.speculative.declined`（declined）；投机解码开启时结束的请求 |
| `tensorsharp.model.load.duration` | histogram，`s` | `gen_ai.request.model`、`tensorsharp.backend`、`tensorsharp.outcome`、`error.type` |
| `tensorsharp.tool.duration` | histogram，`s` | `gen_ai.tool.name`、`tensorsharp.outcome`、`error.type` |
| `tensorsharp.image.generation.duration` | histogram，`s` | `gen_ai.request.model`、`tensorsharp.image.mode`、`tensorsharp.backend`、`tensorsharp.outcome`、`error.type` |
| `tensorsharp.video.generation.duration` | histogram，`s` | `gen_ai.request.model`、`tensorsharp.backend`、`tensorsharp.video.mode`、`tensorsharp.video.audio`、`tensorsharp.outcome`、`error.type` |
| `tensorsharp.video.phase.duration` | histogram，`s` | `gen_ai.request.model`、`tensorsharp.backend`、`tensorsharp.video.phase` |
| `tensorsharp.video.denoise.step.duration` | histogram，`s` | `gen_ai.request.model`、`tensorsharp.backend`、`tensorsharp.video.stage` |
| `tensorsharp.video.dit.loads` | counter，`{load}` | `gen_ai.request.model`、`tensorsharp.backend`、`tensorsharp.video.cached` |
| `tensorsharp.media.generations.active` | gauge，`{generation}` | `tensorsharp.owner` |
| `tensorsharp.video.queue.waiting` | gauge，`{clip}` | `tensorsharp.owner` |
| `tensorsharp.gpu.memory.used`、`.total`、`.peak` | gauge，`By` | `tensorsharp.backend`、`tensorsharp.gpu.device` |
| `tensorsharp.studio.job.duration` | histogram，`s` | `tensorsharp.studio.job_kind`、`tensorsharp.outcome`（任务的最终状态） |
| `tensorsharp.studio.jobs.queued`、`.running` | gauge，`{job}` | 无 |

- 请求时长包含排队时间，并且每次生成记录一次，因此一个 skills 回合每轮记录一个值。TensorSharp 自己的调用
  带 `tensorsharp.origin`，客户端流量没有这个属性。
- `gen_ai.server.*` histogram 使用 GenAI 约定推荐的桶边界。模型加载、图像、视频与 Studio 的时长使用从 0.5 秒
  到 2 小时的桶边界（Studio 任务到 4 小时）。
- `tensorsharp.engine.steps` 和 `tensorsharp.engine.forward.time` 在切换模型后继续累计。
- `tensorsharp.video.generation.duration` 包含等待视频锁的时间。失败或被取消的阶段有 span，但不记录
  `tensorsharp.video.phase.duration`。
- GPU 显存 gauge 报告最近一次快照。快照在执行该后端工作的线程上获取，从不在指标采集线程上获取：引擎工作线程
  在两个步骤之间为已加载的模型取快照（每秒最多四次），视频在每次切换阶段或子阶段时取一次。某个后端要等其上的
  模型取过快照后才会出现。MLX 不报告总量。只有在导出指标时才会取快照；遥测或指标关闭时，不会查询任何设备。

### 哪些内容不会导出

内容捕获关闭时（默认）：

- span 只带 id、模型名与文件名（从不含目录路径）、尺寸、计数、耗时和结果。失败只记录异常类型，从不记录
  消息。作为兜底，导出前会从每个 span 上移除 `gen_ai.input.messages`、`gen_ai.output.messages`、
  `tensorsharp.video.prompt` 和 `tensorsharp.image.prompt`。
- 在导出的日志记录中，TensorSharp 标记为内容的每个值（提示词、聊天消息、模型输出、上传文件的名称、路径和
  URL、工具参数、命令、提示词的 token id）都显示为 `[redacted: N chars]`；含有内容的记录以消息模板而不是
  渲染后的文本发送。每个被标记值的文本（4 个字符及以上）在该记录的其他属性及其异常消息中也替换为
  `[redacted]`，因此引用了被标记路径的错误消息同样不会把它导出。
- 导出日志中的异常消息会保留，但做以下替换：服务端上传目录（以及开启 `--code-exec` 时的代码执行临时目录和
  产物目录）下的路径连同文件名整体替换为 `<uploads>`（带引号时替换到右引号为止）；`/uploads/<file>` URL
  替换为 `/uploads/{file}`；上传存储名中后跟扩展名的 32 位十六进制数字（`<32 hex>.mp4`、
  `video-<32 hex>.mp4`）无论出现在消息中何处都替换为 `{id}`。消息被改动过的异常以
  `TensorSharp.Telemetry.ScrubbedException` 导出（OTLP 的 `exception.type` 和 Application Insights 的
  `exceptions.type` 显示的就是这个类型），其消息以原异常的完整类型名开头，例如
  `System.IO.IOException: Could not find file '<uploads>'.`，并保留原来的堆栈。其他异常原样导出。
- 有些 URL 无需登录，只靠路径中的一个 id 保护，因此路径本身就是内容：上传或生成的文件（`/uploads/<file>`）、
  一次代码执行产生的文件（`/api/code/artifacts/<run>/...`），以及已存储的 Responses API 响应
  （`/v1/responses/<id>`）。它们的 HTTP 服务端 span 在 `url.path` 和名称中使用 `/uploads/{file}`、
  `/api/code/artifacts/{run}[/{path}]` 或 `/v1/responses/{id}`，请求日志行中的路径会被脱敏。出于同样的原因，
  已存储响应的 id 不会放到它的 span 上，在该请求的日志行中也会被脱敏。
- 控制台和日志文件保持不变：每个路径、id 和 scope 都原样保留。

`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true` 会导出以上全部内容：不脱敏的日志、真实的请求路径和响应 id、
聊天 span 上的 `gen_ai.input.messages` 和 `gen_ai.output.messages`（按 OpenTelemetry GenAI 约定由角色与 parts 组成的 JSON，最多 64K 字符，
保留最新的消息）、视频 span 上的 `tensorsharp.video.prompt`、图像 span 上的 `tensorsharp.image.prompt`、
工具 span 上的 `tensorsharp.tool.arguments` 和 `tensorsharp.tool.result`，以及 `codeexec.run` 上的
`tensorsharp.codeexec.command`。Studio 的 span 无论如何都不带提示词。只有当数据去往的每个地方（collector 及其后端、Application Insights 资源及其保留策略、
导出器的本地缓冲）都允许保存用户提示词时，才开启这一项。

### Application Insights

直接从 TensorSharp 发送时，设置资源 Overview 页面上的连接串：

```bash
APPLICATIONINSIGHTS_CONNECTION_STRING="InstrumentationKey=...;IngestionEndpoint=https://..." \
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf
```

- **Entra ID。** `TENSORSHARP_AZURE_MONITOR_AAD=1` 使用 `DefaultAzureCredential` 登录（本地为 `az login`，
  Azure 中为托管标识）。该身份需要在资源上拥有 Monitoring Metrics Publisher 角色，连接串仍用于指明资源。
- **与 OTLP 并用。** 再设置一个 OTLP 端点，每种信号就会两边各发一份。
- **采样。** 默认保留每条 trace，而不是导出器自带的每秒 5 条。Application Insights 采样器对整个进程（包括
  OTLP）做决定，因此 `OTEL_TRACES_SAMPLER` 会映射到它上面：未设置、`always_on` 或 `parentbased_always_on`
  全部保留；`always_off` 或 `parentbased_always_off` 全部丢弃；`traceidratio`、`parentbased_traceidratio`
  或 `microsoft.fixed_percentage` 按 `OTEL_TRACES_SAMPLER_ARG` 给出的比例保留（0 到 1，默认 1）；
  `microsoft.rate_limited` 每秒保留 `OTEL_TRACES_SAMPLER_ARG` 条 trace（默认 5）。其他采样器会给出警告并
  全部保留。指标从不采样。采样低于 100% 时，Application Insights 也只会收到被保留 trace 的日志记录；不属于
  任何 trace 的记录始终发送。
- **Live Metrics** 不可用：TensorSharp 使用的按信号导出器不支持它，因此它已被关闭。
- **离线存储。** 导出器连不上 Application Insights 时，会把数据暂存在本地磁盘上并稍后重试。这是导出器的默认
  行为，TensorSharp 不做改动：Windows 上位于 `%LOCALAPPDATA%\Microsoft\AzureMonitor`，其他系统位于临时目录下。
  进程退出前没能送达的数据会由之后的某次运行上传；Application Insights 拒收超过 48 小时的数据。
- **数据表。** HTTP 服务端 span 进入 `requests`。TensorSharp 自己的 span 都是 internal 类型，因此进入
  `dependencies`，类型为 `InProc`。日志记录进入 `traces`，记录下来的异常进入 `exceptions`，指标进入
  `customMetrics`。`service.name` 对应 `cloud_RoleName`，`service.instance.id` 对应 `cloud_RoleInstance`。
  span 属性位于 `customDimensions`，其中数值以字符串存储（用 `todouble()` 转换）。
- **百分位数。** histogram 只以计数、总和、最小值和最大值到达，没有分桶，所以指标只能给出平均值。百分位数
  请从 span 时长计算，首 token 时间则用聊天 span 上的 `tensorsharp.ttft_ms`。
- **经由 collector。** [`collector-azuremonitor.yaml`](examples/opentelemetry/collector/collector-azuremonitor.yaml)
  用 contrib 的 `azure_monitor` 导出器把 OTLP 转发到 Application Insights。让 TensorSharp 指向这个 collector，
  并且不要在 TensorSharp 上再设置连接串，否则每条数据都会到达两次。

[`queries.kql`](examples/opentelemetry/application-insights/queries.kql) 提供带注释的查询：请求率与失败率、
首 token 时间、排队 / prefill / decode 时间、token 吞吐、视频阶段、Studio 任务、模型加载，以及单个请求的日志。

### 快速上手

以下每一项的完整步骤见 [`examples/opentelemetry/README.md`](examples/opentelemetry/README.md)（英文）。

- **Aspire 看板**：只需 Docker，就能在一个浏览器页面中查看 trace、指标和结构化日志。先选一个随机密钥
  （`openssl rand -hex 32`），然后：

  ```bash
  docker run --rm -d --name aspire-dashboard -p 127.0.0.1:18888:18888 -p 127.0.0.1:4317:18889 -p 127.0.0.1:4318:18890 \
    -e Dashboard__Otlp__AuthMode=ApiKey -e Dashboard__Otlp__PrimaryApiKey=<key> mcr.microsoft.com/aspire/dashboard:13.6.2
  OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 OTEL_EXPORTER_OTLP_HEADERS=x-otlp-api-key=<key> \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf
  ```

  `docker logs aspire-dashboard` 会打印一个登录链接，以 `http://localhost:18888/login?t=<token>` 的形式打开。
  看板停止后，所有数据都会丢失。
- **Jaeger、Prometheus 与 Grafana**（位于 OpenTelemetry Collector 之后）：
  `cd examples/opentelemetry/collector && docker compose up -d`，然后以
  `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317` 运行 TensorSharp。Jaeger 位于 <http://localhost:16686>
  （按标签 `tensorsharp.request_id=<id>` 搜索），Prometheus 位于 <http://localhost:9090>，Grafana 位于
  <http://localhost:3000>。
- **Application Insights**：见[上文](#application-insights)。
- **端到端检查**：[`eng/telemetry/aspire-e2e.ps1`](eng/telemetry/aspire-e2e.ps1) 会启动 Aspire 看板，用几种
  遥测设置运行服务端，发送真实请求，并检查收到的数据。[`eng/telemetry/appinsights-e2e.ps1`](eng/telemetry/appinsights-e2e.ps1)
  针对真实的 Application Insights 资源做同样的检查：它用 Azure CLI 读取连接串，从不把连接串写到任何地方，并持续
  查询该资源直到数据到达（[运行方法](eng/telemetry/README.md)，英文）。两者都把证据写入被 git 忽略的
  `docs/validation/`。

<a id="语音输出lfm3-omni"></a>
## 语音输出

会说话的对话模型有 LFM3-Omni 与 [Sophon-Realtime](#sophon-realtime)（4B-Flash 与 v2 29B）。它们的路由和选项相同，生成语音的方式不同，也都能进行
[实时语音对话](#实时语音对话)。

### LFM3-Omni

LFM3-Omni 在加载其 mmproj（`--mmproj mmproj-LFM3-Omni-2B-*.gguf`，其中的 `a.gen.*` 即 depthformer 与
LiquidCodec 解码器）后即可说话。语音回复与文本运行在同一个连续批处理引擎上：每个 80 ms 的语音帧是一次解码步骤，
输入是上一帧的嵌入行，输出是 LM 的最终隐藏行（该步没有请求需要 logits 时不运行 LM head），因此语音请求与文本请求
在同一批中执行。

| 入口 | 作用 |
|---|---|
| CLI `--tts` | 用 GGUF 的 `tts` 模板朗读 `--prompt`，写入 `--output`（WAV，24 kHz 单声道 16 位）。会说话的对话模型只有加 `--tts` 才做语音合成。 |
| CLI `--speech-out FILE` | 单次提示的对话回复也说出来；`--speech-mode interleaved`（默认：6 个文本 token，然后 12 帧，……；文本即语音的转写）或 `audio`。 |
| CLI `--speech-temperature T` | 语音编码的温度（默认取 mmproj 的 0.4）；文本仍用 `--temperature`。 |
| CLI `--voice female\|male`、`--language CODE`、`--seed N` | 写入系统提示的音色与语言（语言默认为文本所用的语言，见下文）；语音采样器的种子。 |
| `POST /v1/audio/speech` | `input`、`voice`（`female`/`male`；其他值，包括 OpenAI 默认的 `alloy`，返回 400 并列出可用音色）、`language`（默认为 `input` 所用的语言）、`response_format` `wav`/`pcm`/`pcm16`、`stream: true`（分块；WAV 流以未知长度头开头）或 `stream_format: "audio"`/`"sse"`、`seed`、`temperature`、`max_frames`。`speed` 不为 1 时返回 400。 |
| `POST /v1/chat/completions`、`POST /v1/responses` | `"modalities": ["text","audio"]`（交错：文本即转写；对话模式）或 `["audio"]`（纯语音，以 `<|audio_start|>` 开始：LFM3-Omni 会朗读用户的消息而不是回答，与 llama.cpp 相同），配合 `"audio": {"voice": "female", "format": "wav"\|"pcm16"}`（TensorSharp 还读取其中的 `language`、`seed`、`temperature`）。非流式：`message.audio = {id, expires_at, data, transcript}`；流式（仅 pcm16）：`delta.audio` 先发 `id`，再按顺序发 `transcript` 与 `data` 片段，最后是 `expires_at`。一小时内把回复以 `{"role":"assistant","audio":{"id":...}}` 发回，会按其转写渲染。在 chat completions 上，语音请求可以带 `tools`、推理（`think`）、技能和知识库：它就是该请求的文本补全，并把其内容说出来（见下文“语音轮次就是文本轮次”）；带 `tool_calls` 的回复照常返回工具调用，有内容时再附上内容的 `message.audio`。音频与 `response_format` 同用会返回 400。Responses 的音频请求仍拒绝 `tools`、推理、技能与知识库（400）。 |
| `GET`、`POST /v1/audio/voices`，`DELETE /v1/audio/voices/{id}` | 列出已加载模型的音色，用录音制作一个（`name`、`audio_sample`、`consent=true`；只有加载 Sophon-Realtime 时可以），或删除一个制作的音色：见[下文](#sophon-realtime)。 |
| `GET /v1/models` | 会说话的模型在 `capabilities` 中列出 `"audio_output"`，并列出其音色；能进行实时对话的模型还列出 `"realtime"` 与 `audio.realtime_route`。 |
| `POST /api/chat`（Web UI、TensorAgent） | `"speech": true` 或 `{"voice": ..., "language": ...}`：该请求不带语音时的轮次照常运行（推理、技能、工具、代码执行、知识库、子代理以及每一轮，帧也相同），其回答边写边说，语音在夹于其他帧之间的 `audio` 帧中（base64 PCM16，采样率为 `sampleRate`），`done` 帧带有 `audioId`、`audioUrl`（整个轮次的 WAV，位于 `/uploads/`）和 `audioSeconds`。`GET /api/models` 报告 `speechOutput: {available, voices, reason, cloning}`；页面只在其可用时显示 **Speak replies** 开关，边生成边播放，并保留播放器与下载链接。见 [API_EXAMPLES_zh-cn.md → 语音回复](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#语音回复speech)。 |

**语言。** LFM3-Omni 的交错模式与纯语音模式只会说英语；它的 TTS 能说 ar、da、de、el、en（en-us、en-gb）、es、fi、fr、
he、it、ja、ko、nl、pl、pt、sv、tr 与 zh。语音回复的语言取请求中的 `language`（`speech.language`、`audio.language`、
`--language`），否则取用户最近一条消息所用的语言（按文字判断：汉字为 zh，假名为 ja，谚文为 ko，以及阿拉伯文、希伯来文、
希腊文；拉丁字母则用默认的英语）。Web 聊天的回复，以及除普通英文 chat completions 之外的所有回复，都按普通文本回复生成，
每句话一完成就由 TTS 提示说出，同时其余文本仍在生成（markdown、表情符号与代码不会朗读）。拉丁字母书写的非英语语言（`fr`、`de`、`es` 等）
或语音提问时请指定 `language`。未指定语言的 TTS 说文本所用的语言，并把中文文本中的数字读出来（`2024年10月1日` 读作
二零二四年十月一日），英文文本中的数字及其间的运算符号也读成英文单词（`42,925` 读作 forty-two thousand nine hundred
twenty-five，`37 × 43 = 1591` 读作 thirty-seven times forty-three equals one thousand five hundred ninety-one）。

**语音轮次就是文本轮次。** 在 `/api/chat` 与 `/v1/chat/completions` 上，语音请求运行的内容与不带语音的同一请求完全相同：
推理（`think`）、指定的技能以及主机可供发现的技能目录、客户端的工具、主机的代码工具（`--code-exec`：`shell`、`read_file`、
`write_file`、`apply_patch`）、知识库、子代理，以及工具循环的每一轮，帧也相同。模型的 TTS 提示在同一引擎上与生成并行，
逐句说出每一轮边写边出的回答文本：工具调用之前的文字在调用开始时就说出（因此工具运行时语音仍在继续），推理、工具调用与
工具结果从不朗读。不朗读的内容：代码块、表格行、表情符号与 markdown 标记、主机写在回答中的说明（`_(...)_`）、40 个字符
及以上的行内代码；URL 读作其主机名（`docs.python.org`），三段及以上的路径读作最后一段（`/Users/me/out/result.csv` 读作
`result.csv`）。该轮次保留一个涵盖其全部语音的 WAV 与 `audioId`，下一轮像文本轮次一样复用其前缀（包括工具轮）。语音失败时
文本轮次照常完成，并以一个 `notice` 帧（`code` 为 `speech_failed`）说明。在 `/api/chat` 上，每个语音轮次（任何语言）都由
文本说出，因此其提示就是文本轮次的提示（系统提示中没有语音说明），在对话中途打开或关闭 **Speak replies** 仍能复用已缓存的
前缀。在 `/v1/chat/completions` 上，若文本补全是普通的英文回复（无推理、无客户端或主机的工具、无技能、无知识库），仍是一次
交错生成文本与语音的驱动生成（首段音频只需几十毫秒）；要求主机技能、代码工具或子代理的请求带有
工具，此时同样由文本说出。

LFM3-Omni 的文本回复永不采样媒体占位符，纯文本回复也不会开启语音（禁止 `<|audio_start|>`、`<|mixed_start|>`），
与模型卡中 `generate` 的做法一致。按其 id 送回的语音助手回合（`/v1/chat/completions` 上的 `audio.id`，`/api/chat` 上的
`audioId`，保留一小时）按生成时解码的样子拼回；语音回复的结束状态会被保留，其每段连续帧以编码为键，因此下一个语音回合
能跨越它复用缓存的提示。未知的 id 按其转写渲染。见 [docs/models/lfm3_zh-cn.md](docs/models/lfm3_zh-cn.md#语音输出)。

```bash
curl http://localhost:5000/v1/audio/speech -H "content-type: application/json" \
  -d '{"model":"LFM3-Omni-2B-Q4_K_M","input":"你好。","voice":"female","language":"zh","seed":1234}' -o hello.wav
curl http://localhost:5000/v1/chat/completions -H "content-type: application/json" \
  -d '{"model":"LFM3-Omni-2B-Q4_K_M","messages":[{"role":"user","content":"法国的首都是哪里？"}],
       "modalities":["text","audio"],"audio":{"voice":"female","format":"wav"}}'
```

### Sophon-Realtime

Sophon-Realtime-4B-Flash 与 v2 29B 在文本模型旁边另有一个语音解码器（*talker*），模型一边写，它一边读出回复的文本。把编码器作为投影器加载
（`--mmproj ear.safetensors`）；talker、它的编解码器、音色以及 v2 的图片编码器会在旁边自动找到。配置（[4B-Flash](config/sophon-realtime-4b-flash.json)、
[v2 29B](config/sophon-realtime-v2-29b.json)）会下载全部文件。上面的路由与选项同样适用，区别在于：

- 4B 的音色为 `chelsie`（默认）与 `brand`，v2 的音色为 `chelsie`；两者都面向中文与英文。语音的温度为 0.7，除非用 `--speech-temperature` 或
  `temperature` 指定。
- 在服务与 TensorAgent 中，两者还能用[由录音制作的音色](docs/models/sophon-realtime-v2_zh-cn.md#用录音制作音色)说话：`POST /v1/audio/voices`，
  或页面中音色列表旁边的 **＋**，可把 3 到 12 秒的语音做成一个有名称的音色。只能使用你自己的声音，或者声音的主人已经同意你使用的声音。
- 每个语音回复都是边写边说的文本回复，因此 `modalities` 为 `["audio"]` 时同样有转写，`--speech-mode` 不起作用。
- 不带文字的录音就是用户说的话，由模型直接回答：在 CLI 中是不带 `--input`（`--audio question.wav`），在 Web UI 与 TensorAgent 中也是如此。
- 在 Web UI、TensorAgent 与 CLI 的聊天中，4B 使用原项目的系统提示，代替技能与工具，除非对话要求使用它们
  （[原因](docs/models/sophon-realtime_zh-cn.md#运行)）；v2 与其他模型一样使用技能与工具。
- 在实时对话中，v2 边想边说。在其他地方，只有请求要求思考时它才思考，并且想完再说。
- v2 还能看图片，用法与其他带视觉编码器的模型相同；`--image photo.jpg --audio question.wav` 用语音就一张图片提问。在实时对话中，
  客户端要求时，它会写下用户说的话。

文件、质量与速度见 [Sophon-Realtime-4B-Flash](docs/models/sophon-realtime_zh-cn.md) 与 [Sophon-Realtime v2 29B](docs/models/sophon-realtime-v2_zh-cn.md)。

### 实时语音对话

`TensorSharp.Server.Host` 在 WebSocket `/v1/realtime` 上进行语音对话，使用 OpenAI 的 Realtime 协议：客户端持续发送麦克风的声音，
服务端找出用户的每一轮话，用语音回答，并在用户打断时停下。它不需要任何选项，只需要一个能听语音的模型，并加载其编码器（Gemma 4 也可以，
它以文字回答）：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-4b-flash.json   # 中文、英文
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-v2-29b-q4.json  # 同样是中文、英文；边想边说，能看图片
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/lfm3-omni-2b.json --backend ggml_cuda
```

OpenAI 的 SDK 与 Microsoft.Extensions.AI 的 `IRealtimeClient` 可连接 `ws://localhost:5000/v1/realtime`（SDK 中的地址为
`http://localhost:5000/v1`）。C# 与 Python 程序、会话的各个字段以及与 OpenAI 服务的不同之处见
[API_EXAMPLES_zh-cn.md → 实时语音对话](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#实时语音对话v1realtime)。

## HTTP API

`TensorSharp.Server.Host` 暴露四种 API 风格——兼容 Ollama、兼容 OpenAI、兼容 Anthropic（Messages API），以及 Web UI 自己的 SSE 路由——另有供 DiffusionGemma 使用的 Jev 类型化决策端点 `POST /v1/systemone`。完整文档及 curl/Python 示例见 [API_EXAMPLES_zh-cn.md](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md)。

在 TensorSharp.Server.Host 中，图像与视频模型使用专门的媒体路由。Qwen-Image-2.1 与 MiniMax-H3-Image 响应 `POST /api/image-generate`（文生图）与 `POST /api/image-edit`（提示词、参考图及可选掩码），两者都有一个用 SSE 报告去噪进度的 `/stream` 变体，并响应 OpenAI 形式的 `POST /v1/images/generations` 与 `POST /v1/images/edits`。视频模型使用[音视频生成（MiniMax-H3）](#音视频生成minimax-h3) 中介绍的路由。TensorAgent 自身的宿主则通过 `/api/chat` 回合管理器处理媒体请求，与文本回合共用输入框和已保存对话。

**兼容 Ollama 的 API：**

```bash
# 列出模型
curl http://localhost:5000/api/tags

# 文本生成
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "prompt": "Hello!", "stream": false}'

# 聊天
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Hi"}], "stream": false}'

# 启用思维链模式的聊天
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "计算 17*23"}], "think": true, "stream": false}'

# 带工具调用的聊天
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "天气怎么样？"}], "tools": [{"function": {"name": "get_weather", "description": "获取当前天气", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"]}}}], "stream": false}'

# 带 Agent Skills 的聊天。所有聊天接口都接受 "skills"
#（/v1/chat/completions、/v1/responses、Ollama 的 /api/chat/ollama 与 Web UI 的
# /api/chat）。以 --no-skills 启动的服务端上，OpenAI、Responses 与 Ollama 接口会以 400
# 拒绝这类请求，Web UI 的 /api/chat 则忽略该字段。可选的 "skills_discovery": false
# 会把本次请求限制在它点名的技能上。这些 API 路由上既不发送 "skills" 也不发送
# "skills_discovery": true 的请求得不到技能或代码工具。子智能体和 MCP 工具分别
# 由 "multi_agent": true 和非空的 "mcp_servers" 列表单独选择。
# 模型的 skills_read 调用在服务端内部就被应答掉了，因此返回的是一条普通回复，
# 而不是一个需要客户端自己去执行的工具调用。
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "把这份对账单里的合计表格提取出来。"}], "skills": ["pdf"], "skills_discovery": false, "stream": false}'

# 列出已注册的技能；GET /v1/skills/{name} 会额外返回 SKILL.md 正文（字段名
# "instructions"）。/api/skills 还会报告加载错误以及是否接受上传；
# POST /api/skills 安装一个 .zip，DELETE 则删除一个。
curl http://localhost:5000/v1/skills
```

**兼容 OpenAI 的 API：**

```bash
# Chat completions
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 50}'

# 托管的模型：GET /v1/models 列出它（OpenAI 形状；请求带 anthropic-version 头时为 Anthropic 形状）；
# GET /v1/models/{id} 返回它，或 404。
curl http://localhost:5000/v1/models/gemma-4-E4B-it-Q8_0

# 为单个请求要求子智能体委派：API 请求（与所有宿主工具一样）只有明确要求才会获得委派工具。
# 在以 --no-multi-agent 启动的服务端上，"multi_agent": true 不能打开它。
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "比较这两个设计。"}], "multi_agent": true}'

# Responses API。"input" 是字符串或条目数组，"instructions" 是系统文本，
# "max_output_tokens" 是长度上限；完成的响应会被存储（除非 "store": false），
# GET /v1/responses/{id} 可取回它。每个请求相互独立：previous_response_id 会被以 400 拒绝。
# "reasoning": {"effort": "high"} 开启思考（"none" 保持关闭），推理内容是消息之前的
# "reasoning" 输出项。工具循环把响应的输出项放回 "input"，并为每个 function_call 附上一条
# {"type": "function_call_output", "call_id", "output"}；其他非消息条目会被跳过并记录警告。
curl -X POST http://localhost:5000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "input": "说出三个质数。", "max_output_tokens": 128}'

# 文本 LoRA 适配器（服务以 --loras-dir /srv/loras 启动；仅 nemotron_h、mistral3、
# hunyuan-dense、qwen3 与 qwen35）。POST 从该目录加载一个文件，路径相对于该目录（未配置 --loras-dir 时返回 403）；
# 随后用 "lora" 为单个请求选择它。
curl -X POST http://localhost:5000/v1/loras \
  -H "Content-Type: application/json" \
  -d '{"name": "math-v2", "path": "math/math-v2.safetensors"}'
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf", "lora": "math-v2", "messages": [{"role": "user", "content": "Integrate x^2."}]}'

# 推理强度（GPT-OSS / Harmony）。模型总是先推理再作答；reasoning_effort
# （"low" | "medium" | "high"，默认 "medium"，其他值返回 HTTP 400）设置 Harmony
# 的 "Reasoning:" system 行，这是控制推理长度的唯一开关。显式 "think": false 且
# 未指定 reasoning_effort 时按 "low" 渲染。GLM-5.3-Flash 也会渲染此字段：
# "low" / "high" 对应 Low / High；省略或 "medium" 对应 Max。Mistral 5 同样总是先推理，
# 可取 "low"、"high"（省略与 "medium" 等同于它）和 "xhigh"（其模型卡称为 max）。
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-oss-20b-Q8_0.gguf", "messages": [{"role": "user", "content": "What is 17 + 25?"}], "reasoning_effort": "low", "max_tokens": 256}'

# 混合思考模型（Qwen 3.5 / 3.6 / 3.8、Gemma 4 等）上的思考。除非请求要求，思考默认关闭：
# "think": true、"chat_template_kwargs": {"enable_thinking": true}，或 "none" 以外的
# reasoning_effort（OpenAI SDK 与 Microsoft.Extensions.AI 的 ChatOptions.Reasoning 发送的字段）。
# "none" 保持关闭；同时发送时以显式的 think / enable_thinking 为准。Qwen3.8-27B 与
# Qwen3.8 Flash Next 的 GGUF 模板也会渲染级别："low" 要求简短思考，"medium" 不加内容，
# "high" 或未指定级别要求仔细思考。
# 推理内容以 message.reasoning_content 返回，流式时为 delta.reasoning_content 分块；
# /v1/responses 以 "reasoning" 输出项返回。详见 API_EXAMPLES_zh-cn.md 的
# "Chat Completions + 推理（思维链）"。
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen3.8-9B-Q6_K", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "reasoning_effort": "high", "max_tokens": 4096}'

# Qwen4 接受 reasoning_effort 的 "low"、"medium"、"high" 与 "xhigh"；运行时会
# 为其发布的模板把 "medium" 渲染成 "high"。"off" 与 "none" 关闭思考；同时给出
# 显式 think / enable_thinking 开关时以该开关为准。也可通过 reasoning.effort 或
# chat_template_kwargs.reasoning_effort 指定等级，平铺的 reasoning_effort 字段优先。

# 在 /v1/chat/completions 中，"tool_choice": "required" 要求调用客户端声明的函数，
# 也可用 {"type":"function","function":{"name":"get_weather"}} 指定其中一个。
# DeepSeek V4.1、MiniMax-M3、LFM3、Mistral 5 和使用 Qwen4 模板的模型会用语法约束这两种选择。
# Qwen 3.8 Flash Next 虽然与 Qwen4 共用架构，使用的模板不同，不强制执行。

# 结构化输出（OpenAI response_format）
#
# 由语法约束解码强制执行：schema 会被编译成语法，任何会破坏它的 token 都会在采样前从
# 分布中移除，因此响应在结构上天然合法，而不是事后修复。支持的关键字：type、enum、
# const、properties、required、additionalProperties、items、prefixItems、
# min/maxItems、anyOf、oneOf、allOf、$ref/$defs（含递归）、min/maxLength、pattern、
# date/time/date-time/uuid 格式，以及整数的 minimum/maximum。
# 会被直接拒绝（CFG 无法表达）：not、if/then/else、dependentSchemas、
# dependentRequired、multipleOf、patternProperties。
#
# 注意：语法只能保证输出的内容结构合法，不能保证整个文档在 max_tokens 内写完。由于
# JSON 完整之前结束符一直被屏蔽，预算太小会在对象中途截断。请为结构化请求留足余量。
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E4B-it-Q8_0.gguf",
    "messages": [{"role": "user", "content": "从“Paris, France”中提取城市与国家。"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "location_extraction",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "confidence": {"type": ["string", "null"]}
          },
          "required": ["city", "country", "confidence"],
          "additionalProperties": false
        }
      }
    }
  }'
```

**OpenAI Python SDK：**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="gemma-4-E4B-it-Q8_0.gguf",
    messages=[{"role": "user", "content": "What is 2+3?"}],
    max_tokens=50
)
print(response.choices[0].message.content)
```

**兼容 Anthropic 的 API（Messages）：**

`POST /v1/messages` 接受 Anthropic 的 Messages 请求，返回 `message` 对象；`"stream": true` 时返回 Anthropic 的事件流
（`message_start`、`content_block_start` / `_delta` / `_stop`、`message_delta`、`message_stop`、`ping`）。
`POST /v1/messages/count_tokens` 对同样的请求体返回 `{"input_tokens": n}`；请求带 `anthropic-version` 头时，
`GET /v1/models`（以及 `GET /v1/models/{id}`）按 Anthropic 的形状回答。错误使用 Anthropic 的信封
`{"type": "error", "error": {"type": "invalid_request_error" | "not_found_error" | ..., "message"}}`。
服务端不校验 API key；SDK 需要一个值，传任意字符串即可。

```bash
curl http://localhost:5000/v1/messages \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model": "gemma-4-E4B-it-Q8_0", "max_tokens": 256,
       "system": "回答尽量简短。",
       "messages": [{"role": "user", "content": "17 * 23 等于多少？"}]}'
```

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:5000", api_key="not-needed")
message = client.messages.create(
    model="gemma-4-E4B-it-Q8_0", max_tokens=1024,
    thinking={"type": "enabled", "budget_tokens": 512},   # 与 Anthropic API 一样，默认不思考
    tools=[{"name": "get_weather", "description": "Current weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
    messages=[{"role": "user", "content": "巴黎天气怎么样？"}])
for block in message.content:          # thinking、text 与 tool_use 块
    print(block.type, block)
print(message.stop_reason, message.usage)  # end_turn | tool_use | max_tokens | stop_sequence
```

字段对应关系：

- `model` 必须指向托管的模型（文件名，带或不带 `.gguf`），与 OpenAI 路由一致；其他名称返回 404 `not_found_error`。
  回复中的 `model` 回显请求的值。自带模型名的客户端（例如 Claude Code）需指向托管 id，例如在设置
  `ANTHROPIC_BASE_URL=http://localhost:5000` 的同时，把 `ANTHROPIC_MODEL` 和 `ANTHROPIC_DEFAULT_HAIKU_MODEL` 设为它。
- `system`（字符串或 text 块）；`messages` 中的 `text`、`image`（base64 来源）、`document`（纯文本，或抽取文本的
  base64 PDF）、`search_result`、`tool_use`、`tool_result`（字符串或块；`is_error` 结果读作 "Error: ..."）与 `thinking`
  块。`cache_control` 标记是提示缓存断点。`redacted_thinking`、Anthropic 服务端工具块，以及 `url` / `file` 来源会被跳过，
  并在服务端日志中记录警告。
- `tools`：自定义工具（`name`、`description`、`input_schema`）。Anthropic 定义的工具（`web_search_…`、`bash_…`、
  `text_editor_…`、`computer_…` 等）无法在本地模型上运行，会被略去（记录日志）。`tool_choice` 的 `auto` / `any` /
  `tool` / `none` 与 `disable_parallel_tool_use` 的处理方式与 OpenAI 路由处理 `tool_choice` 和 `parallel_tool_calls`
  相同（在会编译工具语法的家族上由语法强制）。
- `thinking`：`{"type": "enabled", "budget_tokens": n}` 或 `{"type": "adaptive"}` 开启推理；在流水线能限制推理预算的家族上，
  `budget_tokens` 为其上限。推理以带 `signature` 的 `thinking` 块返回（签名是哈希，块被发回时服务端忽略它）。
- `max_tokens`、`stop_sequences`（命中的字符串在 `stop_sequence` 中返回）、`temperature`、`top_p`、`top_k`；
  TensorSharp 自己的采样字段（`min_p`、`repeat_penalty`、`seed` 等）以及 `skills`、`multi_agent`、`lora` 的读取方式与
  OpenAI 路由相同。
- `usage`：`input_tokens` 是提示中扣除前缀缓存命中部分后的 token 数，命中部分报告为 `cache_read_input_tokens`；
  `cache_creation_input_tokens` 恒为 0。
- 不支持：以最后一条 assistant 消息作预填充（返回 400，请以 user 轮结束）、Batches / Files / Admin API，以及结构化
  `output_format`。

**Jev 类型化决策（DiffusionGemma）：**

```bash
# POST /v1/systemone 针对文本和/或图像状态回答类型化问题——布尔（"noul"）、选择与打分——
# 返回的是一次去噪读取得到的概率，而不是生成的文本。它需要托管一个 DiffusionGemma GGUF
# （config/jev-diffusiongemma-q4.json）；"jev-latest" 与 "jev-preview" 是已加载模型的别名。
# 最多 8 张图像以 base64 或 data: URL 内联在请求中。
curl http://localhost:5000/v1/systemone \
  -H 'Content-Type: application/json' \
  --data-binary @docs/examples/jev-ticket.json
```

请求体必须是 `application/json`（否则返回 415），上限 8 MiB（`TS_JEV_MAX_BODY_MB`，超出返回
413）。JSON 格式错误返回 400，校验失败返回 422，未知模型返回 404，服务端没有 DiffusionGemma——
或带图像的请求却没有视觉塔——时返回 503，队列已满（`TS_JEV_MAX_PENDING`，默认 32）时返回 529 与
`Retry-After: 1`。内联图像计入上传限制：超过 `--upload-max-mb` 的图像返回 413，会超出
`--upload-quota-mb` 的返回 507。请求格式、概率语义与验证见
[Jev 指南](docs/models/jev_zh-cn.md)。

**队列状态：**

```bash
curl http://localhost:5000/api/queue/status
# {"busy":false,"processing":0,"pending_requests":0,"total_processed":42}
```
