# TensorSharp 项目状态

**当前发布：**[v2026.12.09](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09) 提供自带 .NET 与原生运行库的 CLI / Server 和桌面包（Mac 包已签名并公证），也提供 NVIDIA DGX Spark 的 GB10 归档。该标签的 ARM64 构建和打包检查已完成；不能据此宣称实机 GB10 推理通过。**当前源码：**此分支用 .NET 11 构建；发布包只包含各自标签中的功能。见[文档索引](README_zh-cn.md)。

## `main` 相对 v2026.12.09 的变化

- **`ggml_cuda` 上的混合专家模型解码**在单请求时快 9-16%。在 RTX PRO 4000 Blackwell（24 GB；散文与代码提示，输出 384 个 token，不用草稿模型）上，[Gemma 4 26B-A4B](models/gemma4_zh-cn.md) 从 161 提高到 177 token/s，[Qwen4-35B-A3B](models/qwen4_zh-cn.md) UD-IQ4_XS 从 118 提高到 137，[Nemotron 3.5 Lightning](models/nemotron_zh-cn.md) 从 149 提高到 162。同样的模型在 A40 上快 6-10%。专家路由、专家加权求和与循环状态现在由 ggml 的融合内核完成；这些内核在最后几位上的舍入不同，因此较长的贪心回答可能与旧版本不同（Lightning 最常见，见其指南 4.4 节）。在 Blackwell 上，部分提升来自让一个内核在前一个内核收尾时就开始，这也是 ggml 的默认行为；不启用这一行为时，三个模型的速度为 172、132 和 158 token/s。只有所用 CUDA 编译器[经过相应检查](../eng/validation/README-qwen-native-scales.md#programmatic-dependent-launch-pdl)的构建才会这样做，目前为 13.0、13.2 与用于构建发行包的 13.4。
- **[工具调用参数](../FEATURES_zh-cn.md#工具调用--函数调用)** 在每个模型家族的解析器中都按工具声明的 schema 定型。Qwen4 写出的 `<parameter=recursive>` `True` 现在以 `true` 到达客户端，而不是字符串 `"True"`；字符串参数中的数字仍是字符串。
- **[流式工具调用](../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md)** 在模型写出调用名时立即打开（Chat Completions 的 `tool_calls` 增量、Responses 的 `function_call` 条目、Messages 的 `tool_use` 块）；调用结束时完整的、已定型的参数一次性送达。工具调用轮次的第一个增量不再等待整个调用生成完毕。在调用名之后被截断的调用保留空参数，回复不会以工具调用结束。在所有路由上，无论是否流式，被截断或无法解析的调用都不再带着部分参数返回（GLM、Harmony、Muse 与 Inkling 2 曾如此），宿主自己的工具循环也不再执行它。
- **[操作电脑](computer_use_zh-cn.md)。** MCP 目录新增 TensorSharp 自带的服务器 `computer`，模型可以用它操作 Mac 或 X11 桌面上的程序：把窗口读成文字、点击、输入和截图。它默认关闭。已在 Ubuntu 24.04 上用 GTK、Qt 和 Chromium 程序检查；在 macOS 上只运行过不需要权限的部分。能看图的模型现在会看到 [MCP 工具返回的图片（英文）](mcp.md#pictures)，此前只得到一条文字说明。
- **[在 Web UI 中更改 MCP 服务器（英文）](mcp.md#who-may-change-servers)** 现在需要服务端每次启动时在终端打印的链接。此前，服务端所在机器上的任何页面或程序都能添加服务器，包括智能体自己的浏览器。以前发送 `X-TensorSharp-Mcp: 1` 的脚本，现在要发送该链接中的代码。
- **[Muse-Glimmer 1.5 30B](models/muse-glimmer_zh-cn.md)** 接受文本、图像和带时间信息的视频帧。[INT4 预设](../config/muse-glimmer-1.5-30b.json)包含投影器与 DFlash 2 草稿模型，TensorAgent 的 32 GB 档条目可分别选装这两个文件。测试条件见 [M5 Pro 与 RTX A5000 对比报告](perf/muse-glimmer-1.5-comparison_zh-cn.md)。
- **[DeepSeek V4.1 Flash 1214](models/deepseek41_zh-cn.md#运行-1214-预设)** 替换了 TensorAgent 中旧的 DeepSeek 条目。七分片 UD-Q2_K_XL 预设已有[四张 A40 上的 CUDA 验证](https://github.com/zhongkaifu/TensorSharp/pull/494)和[单张 A40 上使用主机专家的 Vulkan 文本测试](https://github.com/zhongkaifu/TensorSharp/pull/497)。旧版 1017 基准使用了不同权重。[GLM-5.3-Flash](models/glm_zh-cn.md) 各后端现已统一使用共享解码运行时，包括多节点 `ggml_cuda`。
- **[CLI 与服务端默认设置](../USAGE_zh-cn.md)** 在 macOS 上选择 `ggml_metal`，Windows 和 Linux 上若构建与设备均支持 CUDA 则优先选择 `ggml_cuda`，否则使用 `ggml_cpu`。普通文本生成可用 `--max-tokens` 限制输出长度，未设上限时可持续到模型停止或上下文用满。`--max-context` 指定上下文硬上限，优先于 `MAX_CONTEXT`。
- **[Qwen4-35B-A3B](models/qwen4_zh-cn.md)** 的 Metal 预设使用 DFlash2。若要启用内嵌 NextN MTP，使用保留该模块的 GGUF，添加 `--spec` 并省略外部草稿模型。Chat Completions 和 Messages 在识别到 Qwen4 模板时会强制执行必选或指定的工具调用。API 客户端可按需请求宿主工具，详见[智能体技能](agent_skills.md)与[任务委派](multi_agent.md)。

## 当前方向

TensorSharp 是面向 GGUF 和部分 Safetensors 模型的原生 .NET 推理引擎与智能体运行时。当前源码包含 CLI、服务端/Web UI、兼容 HTTP API、AgentHost，以及 TensorAgent 应用（iOS/iPadOS，同一个项目还能构建 Mac 与 Windows 桌面版）。AgentHost 随 CLI 与服务端归档一同发布，也作为 `TensorSharp.AgentHost` NuGet 包发布。Release Binaries 工作流还会打包 Apple Silicon Mac（DMG / PKG / ZIP）与 Windows x64 CPU / CUDA（MSI / ZIP）的 TensorAgent 桌面版；历史发布可能没有桌面资源，iPhone / iPad 仍需源码构建。请看[桌面版下载、安装与首次聊天指南](tensoragent_desktop_zh-cn.md)。包与归档反映各自标签中的实现，不代表当前分支的全部功能。[发布说明](#发布说明兼容性与近期变化)区分当前新增功能与历史兼容性变化；配置了打包任务不等于某个版本的资源已经发布或验证。

### TensorAgent：在同一应用中聊天、执行任务与生成媒体

TensorAgent 在同一会话界面中提供文本与多模态聊天、代码和技能工作流、个人知识检索，以及对应模型的图像/视频生成。可搜索的模型目录按系列分组，并依据设备内存预算筛选。目录包含用于文生图和参考图编辑的 Qwen-Image-2.1 及显式声明的八步 Turbo 变体，可选择 LoRA 插件，并通过 **Select area** 区域编辑器保留选区外的像素；还包含联合生成音视频的 MiniMax-H3（其关键帧条目提供两个 Turbo 提速插件）与实验性 LTX 2.5 Distilled。LTX 使用保守的 48 GB 目录档位，五个基础文件共 43.08 GB，另有需获授权的可选 Ingredients IC-LoRA；默认预览为 1024×1024×17、24 fps。目录可用性与验证范围是两回事：已有的 Mac 应用媒体实测不覆盖所有新增条目；iOS 与 Windows 上的媒体生成尚未验证。

界面现支持英语、简体与繁体中文、日语、韩语、西班牙语、法语和德语。设置可跟随系统语言或手动选择，模型仍根据用户的提示词决定回答语言。文本轮次会保存并显示 token 数、耗时、token 速率，以及可用的 KV 复用统计。**Enter** 发送提示词，**Shift+Enter** 换行，输入法确认候选字时的 Enter 不会发送。文本回答生成期间可以发送新消息引导当前轮次：宿主取消当前生成，保留部分回答与已接受的引导，再从该会话继续生成。独立服务端浏览器聊天与交互式 CLI 也支持引导；它不会撤销已执行的工具操作。各界面的操作说明见[使用指南](../USAGE_zh-cn.md)。

`dotnet build TensorSharp.slnx -c Release` 还会构建 TensorAgent.Core、TensorAgent.Sharing 和 TensorAgent.Tests。在 macOS 与 Windows 上会尝试构建对应的 MAUI 应用头；缺失工作负载或已准备的原生依赖时会明确警告并跳过。被跳过的应用头不算构建验证成功。详见 [TensorAgent 指南](../TensorAgent/README.md)与[开发说明](../DEVELOPMENT_zh-cn.md)。

### 个人知识集合

`TensorSharp.Knowledge` 是内嵌、单写入者的本地存储，保留原文件、提取状态、来源位置与带版本的引用。TensorAgent 的**菜单 → 知识库**支持创建和重命名集合、上传文件及多级文件夹、导入已保存聊天的快照及可用附件和生成文件、浏览、搜索、预览和下载原文件，以及重新索引。导入资料不会自动选中它用于推理：需要显式勾选**在此聊天中使用该集合**。已保存聊天会恢复选择，新聊天默认不选择集合。引用的图片和视频可显示缩略图与视频采样时间；**检索到的来源**仅列出回答实际引用的证据。

BM25 检索不需要嵌入模型。可选 GGUF 嵌入增加语义检索；聊天宿主还可执行一次有界的模型相关性排序，失败时回退到原检索顺序。文本、数据记录、PDF 和 Office 文件各有提取限制；已加载的兼容媒体模型可为图片、音频和视频采样帧生成描述或转录。这些生成表示仍标为部分提取，不支持的来源会明确标为仅元数据。受支持的 Apple 宿主使用 Apple Vision 做 PDF OCR；Windows/Linux 上的 TensorAgent 核心宿主可首次按需准备 Poppler/Tesseract。这不意味着已提供 Linux MAUI 应用，也不构成 Windows 或设备运行验证。

独立服务端通过 `TS_KNOWLEDGE_DIRECTORY` 启用存储，并提供 `/api/knowledge`。受支持的聊天、Responses 和 Ollama 请求以 `knowledgeCollections` 选择检索范围；管理 API 的搜索和读取使用 `collectionIds`。知识工具与子智能体共享该范围，并可将完整原文件复制到私有工作区做计算。CLI 不会自动选择知识集合，也没有多用户权限层。提取范围、端点、引用与验证工具见[知识库指南](knowledge-system_zh-cn.md)；已配置的工作流以及未运行的模型或设备场景均不算验证通过。

### 嵌入模型与服务

当前源码支持 BERT/XLM-R 句向量编码器（Snowflake Arctic Embed L v2.0、MiniLM）与 **EmbeddingGemma 2**（`gemma-embedding2`）。EmbeddingGemma 2 上下文窗口为 8192 token，输出归一化 768 维及重新归一化的 512/256/128 维 Matryoshka 向量。文本/代码与可选 `--mmproj` 的图像、音频、抽样视频路径在 `cpu`、`mlx`、`cuda`、`ggml_cpu`、`ggml_metal`、`ggml_cuda` 上实现，不提供 Vulkan。`--embeddings` 启动独立 OpenAI `/v1/embeddings` / Ollama `/api/embed` 服务；[`config/embeddinggemma2.json`](../config/embeddinggemma2.json) 是校验和固定的原生 CPU 文本预设。

独立完整模型文本与七项媒体数值检查、计时及检索质量分别记录。当前 CPU 文本和 GPU 多模态尚未达到 llama.cpp 延迟持平；受控 CPU 媒体计时通过不表示失败的跨引擎数值对比也通过。当前 oracle、编解码差异、后端覆盖与复现实验见[嵌入指南](embeddings_zh-cn.md)。

### 当前媒体生成模型

**LTX 2.5 Distilled** 使用发布方两阶段配方：半尺寸八步 ancestral Euler、必需的 x2 潜变量上采样，再在全尺寸执行三步细化，CFG 均为 1。支持文本、首尾/定时关键帧，以及可选 Ingredients IC-LoRA 身份参考板（独立单阶段参考配方），输出视频与 48 kHz 立体声音频。它运行在扩散运行时上：每步是后端 tensor executor 上的一个图程序（CUDA 与 MLX，包括 `ggml_cuda` / `ggml_metal` 别名，以及托管 CPU 执行器）。Vulkan、多 GPU、参考视频/音频不支持。默认卷积视频 VAE，CPU/MLX 可另选扩散解码器。下载、质量限制、应用覆盖和修正配方见[模型卡片](models/ltx-2.5_zh-cn.md)；旧单阶段计时不代表当前默认配方。

**MiniMax-H3** 区分 FL2VA（文本/关键帧）和 Ref2VA（参考媒体）检查点，生成 32 kHz 立体声，CFG 1，默认 20 步。六条 CPU/MLX/CUDA 原生或直接路径均有组件覆盖，修正后的 CPU 完整配对生成仍待验证。最新四条 GPU 路径保真检查使用未修改 ggml `3612c0af93f2cfc8f048295300a61187723b12ae`。两轮完整进程 A/B 保持解码 RGB/音频精确相同，原生 Metal、MLX、同精度 Direct CUDA 延迟分别降低 5.0%、12.5%、19.0%；原生 CUDA 的 1.3% 不构成有意义提速。数据包含加载/编码且缓存未受控。CUDA BF16 权重投影现默认 pedantic F32；实验性批量注意力未通过完整生成质量门禁，模型入口已移除。独立数值门禁和基准限制见[模型卡片](models/minimax-h3_zh-cn.md)与[验证流程](../eng/validation/README-minimax-h3.md)。

### 内置技能与社区发现

共享目录有 17 个技能包，包括 `find-skills`、`grill-me`、`grill-with-docs`、`tdd`、`handoff`。iOS 经静态运行时检查允许 15 个，排除桌面 `playwright` 与 `web-artifacts-builder`；这不是物理设备验证。原生 `skills_search`、`skills_inspect`、`skills_install` 无需 Node 或子进程，即可发现公开 skills.sh/GitHub 包。需要联网权限及请求范围内的 `find-skills`；安装还需要服务端/TensorAgent 的可写注册目录，以及在同一请求中已检查的固定提交。CLI 默认支持搜索/检查，没有可写安装目录。脚本与代码权限仍单独控制。真实模型的市场样本虽全部完成传输，完整任务仅通过四项中的三项；广泛市场、GUI、Windows、物理 iOS 覆盖尚未建立。见 [Agent Skills](agent_skills.md)。

### 最新加入的架构

以下架构系列带着值得先了解的限制。DeepSeek V4.1 Flash 与 Hunyuan Dense 首次随 `v2026.09.01` 标签发布，Muse Spark 与 MiniMax-M3.1-Flash 晚于 `v2026.10.11`；模型卡片还记录了之后的变化。

- **Muse Spark（`muse-spark`）**——816B-A42B 的 Unsloth 发布（实测所用的 UD-IQ3_XXS 为
  8 个分片、317 GiB；UD-Q3_K_XL 为 10 个分片、374 GiB），通过自己的投影器支持图像输入，
  支持思维链与 ATEM 工具。在 `ggml_cuda` 与 `ggml_vulkan` 上，TensorSharp 自有的原生执行器
  把整个模型作为每个微批一张、横跨全部 GPU 与 CPU 的 GGML 计算图来运行，所用 ggml 为未修改
  的上游版本。`--layer-split N` 把各层放到最多 16 张 GPU 上；专家栈全部在 CUDA GPU 上时，
  一个提示的 prefill 会以流水线方式分布到这些 GPU 上。`TS_MUSE_SPARK_CPU_MOE=auto` 把每个
  专家栈放在使主机字节最少的位置，主机专家位于 NUMA 本地内存。`ggml_cuda` 上的 `--tp N`
  用同一个执行器，通过上游 ggml 的 meta 后端（llama.cpp `-sm tensor` 所用的机制）把每层切分
  到 N 张 GPU；`TS_MUSE_SPARK_NATIVE=0` 以及 `ggml_vulkan` 上的 `--tp N` 走较早的逐算子路径。
  并发请求共享批处理 decode 与 prefill 计算图；延续的会话与共享的系统提示从 slot 检查点开始。
  在十块 A40 上对照 llama.cpp 的对应模式，按层切分的 decode 持平（0.99x），4K / 16K token
  的 prefill 为 2.07x / 1.63x；`--tp 10` 的 decode 为 1.40x，4K token 的 prefill 为 3.88x，
  均测于同一台没有可用 P2P 的机器。Vulkan、CPU 专家卸载、投机解码与 16K 以上的上下文均未测量。
  见[模型卡片](models/muse-spark_zh-cn.md)与[报告](perf/muse-spark-vs-llama-cpp.md)（英文）。
- **MiniMax-M3.1-Flash（`minimax-m3`）**——428B-A23B 的发布，每层都是 MiniMax 稀疏注意力；
  Unsloth 的 UD-Q4_K_XL 为 7 个分片、232.3 GiB，其仓库目前没有 mmproj 与 DSpark 草稿器，
  两者都需用 llama.cpp PR #320 的转换器从 Hugging Face 发布版转换。TensorSharp 自有的原生执行器
  只在 `ggml_cuda` 上运行它（`ggml_cpu` 为正确性路径；其他后端会被拒绝），所用 ggml 为未修改的
  上游版本，位置 2048 之后使用 TensorSharp 的 CUDA MSA 内核。除非用 `--layer-split N`（流水线
  prefill、主机专家）或 `--tp N`（ggml 的 meta 后端；注意力与缓存镜像、FFN 切分）指定，它只用
  一张 GPU。已实现图像、自适应思维链、带语法约束 `tool_choice` 的 XML 工具、批量 decode/prefill、
  前缀检查点与 DSpark 投机解码（仅按层切分）。2026-10-24 在八张 A40 上对照 llama.cpp，32K token
  提示的 prefill 为 6.43x，4K 深度的 decode 为 1.24x；短对话首 token 时间略慢（0.95x）。CPU 专家
  卸载与视频未在完整检查点上测量。见[模型卡片](models/minimax-m3_zh-cn.md)与
  [性能数据](benchmarks_zh-cn.md#八张-a40-上的-minimax-m31-flash)。
- **DeepSeek V4.1 Flash（`deepseek41`）**——自 S11 阶段起在每个后端（`ggml_cuda`、`ggml_metal`、`ggml_vulkan`、
  `ggml_cpu`、`mlx`、`cuda`、`cpu`）上运行于共享解码运行时，支持视觉伴随文件、DSpark 与 n-gram 投机解码、按层切分、
  张量并行及其混合放置、主机专家、共享 slot 与基数前缀缓存。以下是 `ggml_cuda` 的历史记录。
  四张 A40 上的 1017 `UD-IQ2_XXS` 困惑度与已移除引擎一致（`--layer-split 4` 成对 NLL 比值 1.00006），DSpark 下代码提示
  解码 36.8 tok/s，普通解码 23.7-24.1 tok/s。`ggml_cpu` 与 `cpu` 是正确性与可移植性路径。多节点放置只在 `ggml_cuda` 上
  运行。V4.1 以前运行的原生整模型 ggml 引擎、Direct CUDA 引擎与纯 C#
  执行器已连同其变量一起移除。当前的 [1214 预设](models/deepseek41_zh-cn.md#运行-1214-预设)固定了 Unsloth 的七个
  `UD-Q2_K_XL` 分片及其中的 Q5_K Engram，并配有视觉投影器和 DSpark 草稿器。量化报告
  `docs/validation/deepseek41-quants/README.md` 为本地验证记录，未提交到 Git。哪些已测量、哪些明确未测量，记录在
  [模型卡片](models/deepseek41_zh-cn.md)、[设计记录](design/deepseek-unified.md)（英文）与带日期的
  [验证报告](deepseek41_validation.md)中。
- **Hunyuan Dense（`hunyuan-dense`）**——腾讯的稠密 Hunyuan 解码器，加入之后官方
  Hy-MT2 GGUF 才不会因架构未注册而加载失败。第一版：仅文本、单设备、走通用 per-op
  路径，没有工具调用也没有思考模式。见[模型卡片](models/hunyuan-dense_zh-cn.md)。
- **实时语音对话（`/v1/realtime`）**——WebSocket 上的 OpenAI Realtime 协议，已用
  Microsoft.Extensions.AI 的实时客户端与 OpenAI 的 Python SDK 测试。Sophon-Realtime-4B-Flash
  （`qwen3`：中文与英文，自己判断一轮是否结束，边写边说）、Sophon-Realtime v2 29B（`qwen35`：还能边想边说、
  调用函数、看图片，并写下用户说的话）与 LFM3-Omni 可以应答。两个 Sophon-Realtime 模型还能用由录音制作的音色
  说话。对话已在 `ggml_cuda`、`cuda`、`ggml_vulkan`（一块 A40）以及 `ggml_metal`、`mlx`、`ggml_cpu`（一台 M5 Pro）上
  检查。图片与由录音制作的音色在 A40 上测量过，音色只用了合成语音。尚未实现 WebRTC，也不能用多块 GPU 运行一个会说话的
  模型。见 [Sophon-Realtime-4B-Flash](models/sophon-realtime_zh-cn.md)、
  [v2 29B](models/sophon-realtime-v2_zh-cn.md) 与 [LFM3](models/lfm3_zh-cn.md#实时对话) 卡片。

GLM-5.3 不在上面这份清单里，是因为它不需要新架构：非 Flash 版与 GLM-5.2 是同一套
`glm-dsa` 块形态——79 块（78 层主干加一个 NextN）、256 个路由专家 top-8 外加一个共享
专家、带 lightning indexer 的 MLA、rope base 8e6——因此无需新代码也无需新标志，直接
走 GLM-5.2 的加载路径。它仅文本（[unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF)
在任何量化档都没有发布 mmproj，`glm-dsa` 没有可加载的视觉塔，遇到 `--mmproj` 会
忽略它，而不是让这次运行失败）；`--spec` 在单设备或显式 `--layer-split N` 放置模式（不启用张量并行）时生效，
因为 `blk.78` 的 NextN 块没有自己的 LM head，只能借用主干的 LM head，而 `--tp` 会把它
按列切开；UD-Q2_K_XL 为 236.4 GiB、分成七个分片。在 8x A40 46 GB 上与 llama.cpp 实测
对比（10,531 token 的 prompt、300 个 decode token、三次取中位数、按整层放置）：decode
打平（20.48 对 20.28 t/s），加载这份 236.4 GiB 检查点快 2.9×（264 秒对 753 秒），而
TTFT 更慢（41.9 秒对 29.0 秒）；见[GLM 卡片](models/glm_zh-cn.md#glm-53glm-dsa)。完整的跨引擎报告位于
`docs/validation/cross-engine-2026-09/README.md`（本地验证记录，未提交到 Git）。

Bonsai2 27B 同样不需要新的架构字符串。它的 `Ternary-Bonsai-2-27B-PQ2_0.gguf` 与
`-PTQ1_0.gguf` 声明的是 `qwen35`，靠 PRISM 的 `prism.hadamard.*` 元数据以及 PQ2_0 / PTQ1_0
张量被识别；TensorSharp 在加载时把这些权重转码为 GGML Q2_0，并套上自己实现的带符号
Hadamard 变换。它需要单设备 GGML 后端（`cpu`、`cuda`、`mlx` 与 `--tp` 都会被拒绝），图像
输入通过配套的投影器。验证覆盖 Metal（M5 Pro）上的功能冒烟测试，外加一次简短的 GGML CPU
后端 PQ2 检查；CUDA、Vulkan 与 iOS 均未验证。之后修复了一个仅在 CUDA 上出现的 Hadamard 缺陷，
也有 CUDA 对比脚本，但尚未提交任何 CUDA 结果。见
[Bonsai2 卡片](models/bonsai2_zh-cn.md)。

<a id="发布说明自上个标签以来的行为变化"></a>

### 发布说明：兼容性与近期变化

以下变化跨越多个发布标签。上文的 LTX 2.5、EmbeddingGemma 2、Muse Spark、从任意分片加载分片 GGUF、原生技能发现和最新 MiniMax-H3 改动晚于 `v2026.10.11`；知识集合与生成中引导已包含于该标签。下面保留早期工作的兼容性说明和性能实测记录。

- **Gemma 4 E2B 与 E4B 按发布方的掩码读取图像（2026-12-23）。** 它们的图像行和视频帧行现在是因果注意，与参考实现对
  `use_bidirectional_attention: null` 的检查点的处理一致；此前它们在所有层上都能读到 prompt 中其他所有多模态行。在 42 个
  由程序评分的图片、帧序列、音频和视频问题（每个 3 个变体）上，Gemma 4 E4B Q8_0 答对 126 个中的 117 个（此前 109 个），
  同样文件上的 llama.cpp b13665 为 118 个（M5 Pro，`ggml_metal`），且每个静态图像问题的回答都与 llama.cpp 相同；首 token
  时间与每张图像占用的 258 个 token 不变。升级后 E2B 与 E4B 的图像回答会发生变化，早期构建为它们写下的前缀缓存不会被复用。
  12B、26B-A4B 与 31B 保持原有掩码：参考实现的掩码也为它们测量过（120 个回答中，12B 为 116 对 113，26B-A4B 为 112 对
  118），见 [Gemma 4“图像行如何注意”](models/gemma4_zh-cn.md#图像行如何注意)。纯文本请求不受影响。
- **Gemma 4 12B、26B-A4B 与 31B 在繁忙的服务器上对图片和视频问题给出相同的回答（2026-12-24）。** 它们的图像行会读取位于
  其后的多模态行，而与其他请求的 decode 步并行的 prefill 步（256 个 token）可能在这些行之间结束，于是回答取决于负载：
  26B-A4B 单独服务时答对 120 个问题中的 118 个，另一个客户端的文本同时在解码时只答对 113 个。现在，对任何声明了这类行的
  模型，一步都不会在模型一起读取的行之间结束。26B-A4B 单独服务与在该负载下的 120 个回答完全相同，另一个客户端的文本解码
  速度不变（21.5 对 21.8 token/s，最长间隔 410 对 406 ms；M5 Pro，`ggml_metal`）。前缀缓存不再延续读取过其他 prompt
  图片的图像行。早期构建为这三个检查点写下的前缀缓存不会被复用。纯文本 prompt，以及图像行为因果注意的模型，分步方式不变。
  见[带多模态输入的 prompt](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md#带多模态输入的-prompt分步不落在模型一起读取的行之间)。
- **已删除旧引擎的遗留代码（2026-12-23）。** 只有已删除的各模型专用引擎才会调用的代码已移除：逐算子的原生 kernel 及其导出
  （逐层融合 kernel、分块 gated delta-net、训练与梯度算子、单帧 MiniMax-H3 VAE 编码器）、逐算子的张量并行辅助函数、旧 Qwen 3.5 与
  Gemma 4 模型的 MLX 逐算子入口、直连 CUDA 引擎的分片加载器，以及 V4.1 模型中仅属于 DeepSeek V4 的成员。默认路径没有任何变化。
  下列环境变量随其选择的路径一并移除，现在设置会让服务端或 CLI 在启动时报错并给出建议（`RemovedEnvironmentVariables`）：
  `TS_SPEC_TURNS`、`TS_MLX_GDN_ROWS_FUSED`、`TS_HOST_MOE_VERIFY`、`TS_SWA_DECODE_FLAT`、`TS_PREFILL_LEARNED_STEP_CAP`、
  `TS_INKLING_SPLIT_ROWS`、`TS_INKLING_CAPTURE_ALL`、`TS_MPS_CONV_STAGED`，以及十五个重复拼写（报错信息会给出保留的名字）：
  `TS_GGML_CUDA_BATCHED_DECODE_ATTN`、`TS_GGML_CUDA_BATCHED_KV_STORES`、`TS_Q4E_CUDA_HC_READ` / `_HC_PIPELINE` /
  `_HC_ASYNC_TILES` / `_GREEDY_PREFILL`、八个 prefill 功能的 `TS_Q4E_CUDA_` 拼写
  （`GDN_PREFILL`、`GDN_PREFILL_NORM`、`PREFILL_CAUSAL_CONV`、`PREFILL_CONV_L2_NORM`、`GDN_PACKED_PREFILL`、
  `GDN_PACKED_RAGGED_PREFILL`、`SPARSE_PREFILL`、`PREFILL_JOIN`：请使用 `TS_GGML_CUDA_<功能>`）和 `TS_WAN_VAE_CUDNN_CONV`
  （请使用 `TS_VAE_CUDNN_CONV`）。`TENSOR_PARALLELISM_PLAN.md` 与各模型卡片中关于已移除引擎的章节已删除；放置方式的设计记录见
  [unified-execution](design/unified-execution.md)。
- **长 prompt 处理更快，`ggml_cuda` 上的 Gemma 4 提升最大（2026-12-24）。** 在一张 A40 上，Gemma 4 E4B Q8_0 处理 8K token 的 prompt
  为 10,424 tok/s（此前 7,982），32K 为 9,923（此前 7,203），128K 为 5,965（此前 4,367）；同一文件上的 llama.cpp b13665 分别为
  9,410、8,799 与 5,431。Qwen4-35B-A3B 处理 64K 为 3,326 tok/s（此前 3,144）。在所有后端上，prompt 最后一步之前的各步只为写入缓存
  而运行；`ggml_cuda` 在设备上生成这些步的因果掩码；Gemma 4 的各步在 `ggml_cuda` 与 `ggml_vulkan` 上相互重叠
  （[Gemma 4 第 8 节](models/gemma4_zh-cn.md#8-prefill-与-decode)）。BPE 分词器处理 32K token 由 135 ms 降到 30 ms，token id 不变。
  共享前缀检查点的文件改为在没有请求运行时写出，产生检查点的请求不再等待写文件。此前用于启用设备端掩码的
  `TS_GGML_CUDA_STRUCTURAL_CAUSAL_MASKS` 已移除，现在设置会让服务端或 CLI 在启动时报错并给出建议。同时修复：在通过同一份缓存轮换
  K/V 来服务多个请求的模型上，延续该缓存的对话被换出后，从第二个 token 起回答错误。
- **GLM-5.3 Flash 运行在共享解码运行时上（2026-12-15；自 2026-12-17 起覆盖所有通道，旧引擎同日删除）。** `glm5next` 描述符现在构建
  `Glm5NextRuntimeModel`，在每个后端（`cpu`、`ggml_cpu`、`ggml_metal`、`ggml_cuda`、`ggml_vulkan`、`cuda`，以及新增的
  `mlx`）上使用共享运行时的服务契约：KDA 走共享的 gated delta rule，NoPE MLA 以 K = V 的 latent 行缓存，池化 indexer 与
  Sinkhorn 超连接作为共享组件，slot 支持任意批宽的批量解码，radix 前缀缓存带提示末尾检查点。它补上了旧引擎缺少的能力：
  `cpu` 上的连续批处理、`--backend cuda` 上的 `--tp` 与 `--n-cpu-moe`、混合模式 `--tp T --layer-split P`、`cpu` 上的视觉、
  MLX，以及 NextN（MTP）投机——checkpoint 的 NextN 块只在运行用它起草时加载。在四张 A40 上（UD-Q3_K_XL，ggml `bb877c0c`
  未修改），其成对 NLL 在每条实测通道上都通过了对旧引擎的无回退门槛（`ggml_cuda --layer-split 4` 比值 1.00055，
  `--tp 4` 为 0.998804），`--tp 4` 解码 57.8 tok/s，旧引擎 38.8。切换时有三条通道保留在旧引擎上；
  `--backend cuda` 在 S6c 阶段冷加载通过后（旧引擎的 1.038 倍，16.63 s 对 16.02 s）解除保留；`ggml_vulkan` 于 2026-12-16
  由用户豁免其贪心流差异后解除保留（贪心流在 router top-8 近似平局处分岔；质量、速度与首 token 时延此前均已通过）。多节点
  `ggml_cuda` 于 2026-12-17 解除保留：提示可以在各节点的阶段上流水线执行（S10b 阶段：两个各带两张 A40 的节点上，prefill ~2K 为
  旧引擎的 1.18 倍，跨节点 `--tp` 约 2 倍），且一个步骤的主机工作不再等待每个阶段的设备工作（S10c 阶段：~512 prefill 为 1.01 倍，
  约 512 token 提示的首 token 时延为 0.97 倍、短提示为 1.02 倍，在旧引擎的 1.02 倍 + 5 ms 以内）。随后 S11 阶段（2026-12-17）删除了旧 Flash 引擎：`GlmDsaModel` 中的托管逐算子 Flash 路径、原生执行器（`ggml_ops_glm_dsa.cpp`）的 Flash 代码与导出（KDA、超连接、池化 indexer、分段 TP、GLM 多节点流水线、KDA 快照区、视觉行）、直连 CUDA 引擎（`GlmCudaEngine` 及其内核）以及旧视觉编码器。原生执行器与 `GlmDsaModel` 现在只服务 `glm-dsa`（不变），并拒绝 `glm5next` GGUF。GLM-5.3 Flash 忽略其余所有 `TS_GLM_*` 变量（它们只作用于 `glm-dsa`）；只有已删除引擎读取的 `TS_GLM_PERF`、`TS_GLM_GRAPHS`、`TS_KDA_SCAN_R4` 与 `TS_GLM_TP_GRAPH_OPTIMIZE` 现在会让服务器或 CLI 在启动时带着建议停止。见[模型卡片](models/glm_zh-cn.md#glm-53-flashglm5next)。
- **Gemma 4 视觉塔在每个执行器上都是图程序。** `Gemma4VisionTower` 取代了 `Gemma4VisionEncoder`，服务 Gemma 4（SigLIP
  `gemma4v` 视觉塔与 12B 的统一 `gemma4uv` embedder）、DiffusionGemma 与 EmbeddingGemma 2。它运行在 GGML（cpu、metal、cuda、
  vulkan）、MLX、直连 CUDA（在设备上运行，逐算子视觉塔在那里运行于 CPU）与托管 CPU 执行器上，各后端的算术依据独立参考实现
  选定（[Gemma 4，§ 4.9](models/gemma4_zh-cn.md#49-视觉管线图像与视频帧)）。2,304 个 patch 的 Gemma 4 E4B 图像编码从 209 ms
  降到 119 ms（`ggml_cuda`，A40）、从 546 降到 102 ms（`mlx`，M5 Pro），26B 视觉塔从 547 降到 271 ms（`ggml_cuda`），12B 的从
  400 降到 8.7 ms，且都更接近参考实现。EmbeddingGemma 2 的图像行在所有后端上与参考实现相差不超过 5e-6（逐算子视觉塔：
  `ggml_cuda` 上 2.5e-4，MLX 上 1.9e-4），速度持平或更快。温度 0 下 Gemma 4 E4B 与 12B 的服务端回答在两个 CUDA 后端、
  Metal 与 MLX 上都没有变化。张量执行器新增了它所需的算术：MLX 上不经 M5 TF32 舍入的 F32 操作数乘积与注意力
  （`GraphProductPrecision.F32Operands`、`GraphAttentionPrecision.ExactF32`）以及最近 TF32 乘积
  （`GraphProductPrecision.NearestTf32Operands`），直连 CUDA 为 `ExactF32` 使用的 F32 视觉注意力，MLX 上一遍完成的视觉旋转
  位置编码，以及 `ggml_cpu` 的精确 GELU（`Gelu` 算子的 `Exact` 槽）。逐算子视觉塔的原生导出
  （`TSGgml_FusedGemma4VisionBlockF32` 及其 Metal、CUDA 精确形式，`TSGgml_Gemma4VisionStackF32PreciseCuda`）与直连 CUDA
  内核 `ts_gemma4_vision_rope2d_f32`、`ts_gemma4_vision_pad_f32` 已移除。`TS_GEMMA4_VISION_DEVICE`、
  `TS_GEMMA4_VISION_CUDA_DEVICE`、`TS_GEMMA4_VISION_METAL_PRECISE`、`TS_GEMMA4_VISION_METAL_MPS_MM`、
  `TS_GEMMA4_VISION_SPATIAL_DEVICE`、`TS_GEMMA4_VISION_CPU_Q16`、`TS_VISION_STAGE`、`TS_VISION_TRACE` 与 `TS_VISION_PROF`
  现在会让服务器或 CLI 在启动时停止。
- **MiniMax-H3 的视觉塔是 Qwen-VL 图视觉塔。** `QwenVLVisionTower.FromMiniMaxH3` 从 H3 的文本编码器 GGUF 加载 Qwen3-VL-32B
  视觉塔（Hugging Face 名称，Conv3d patch 核拆为时间切片，BF16 权重留在文件映射中），Ref2VA 参考图、关键帧与 MiniMax-H3-Image
  编辑在每个执行器上都以一个图程序编码（[MiniMax-H3，视觉塔](models/minimax-h3_zh-cn.md#视觉塔)）。对照 transformers 的 F32
  视觉塔，4,096 个 patch 的图像在 `ggml_cuda`（A40）上从 346 ms 降到 271 ms，误差从 2.0e-2 降到 2.7e-3；`cuda` 上从 522 降到
  401 ms，误差与逐算子视觉塔相同（1.2e-3）；`ggml_metal` 上从 887 降到 766 ms、`mlx` 上从 709 降到 659 ms（M5 Pro）；`ggml_cpu`
  上从 62 s 降到 10 s，误差从 2.1e-2 降到 1.8e-3。端到端的 H3-Image 编辑与 Ref2VA 片段在 `ggml_cuda`、`cuda`、`ggml_metal` 上
  耗时与逐算子视觉塔相同（在运行间波动之内）；`ggml_cuda` 上两张图编辑的视觉阶段长 0.3 s（首次编码的上传），Mac 进程峰值占用
  高 0.4–0.7 GB，wired 内存不变。张量执行器新增了它所需的能力：MLX 在程序要求时于边界处等待（`GraphProgramBuilder.Boundary` 的
  `wait`）、直连 CUDA 对缓存键不是地址的权重做 F32 乘法（`CudaMiniMaxH3Ops.TryLinear` 的 `cacheKey`），以及
  `NetworkWeights.MapFileBlocks`。直连 CUDA 上释放一组权重不再为每个张量新建执行器（这个视觉塔的 238 个 norm 与 bias 原需 2.3 s）。
  逐算子视觉塔已移除（`MiniMaxH3DirectVisionEncoder`、`TSGgml_MiniMaxH3VisionEncode` 及其互操作）；`TS_H3_DUMP_VIS` 现在会让
  服务器或 CLI 在启动时停止（`TS_QWEN_VISION_DUMP` 可导出视觉塔的输出行）。未覆盖：`ggml_vulkan`、MLX 端到端、
  stable-diffusion.cpp 对照测试（夹具缺失）。
- **Qwen 系列视觉塔在每个执行器上都是图程序。** `QwenVLVisionTower` 取代了 `Qwen35VisionEncoder`，服务 Qwen 3.5 / 3.6 / 3.8
  （包括 Flash Next）、Qwen3-VL（及其 DeepStack 抽头）与 Qwen-Image-2.1 条件编码器。它在 GGML（cpu、metal、cuda、vulkan）、
  MLX、直接 CUDA 与托管 CPU 执行器上运行，每个后端的精度都对照托管 F32 视觉塔测量（[Qwen 3.5 § 4.5](models/qwen35_zh-cn.md#45-视觉编码器qwenvlvisiontower)）。
  4,096 个 patch 的图像编码从 226 ms 降到 123 ms（Qwen3.5-0.8B，`ggml_metal`，M5 Pro）、从 1,286 降到 667 ms（Qwen3.5-9B，
  `mlx`）、从 142 降到 36 ms（0.8B，`ggml_cuda`，A40）、从 395 降到 179 ms（Qwen3-VL-8B，`cuda`），其余持平，与 F32 的距离
  与旧视觉塔相当。温度 0 下的服务端回答在 0.8B、9B、Qwen3-VL-8B 与 35B-A3B 模型（图像与视频）上、两个 CUDA 后端以及
  Metal 和 MLX 上都没有变化，首 token 时间更短。BF16 投影器在 `ggml_cuda` 与 MLX 上以 F16 保存。直接 CUDA 的页锁定上传环
  在槽位绕回、越过上一圈仍未完成的尾部时可能覆盖仍在传输的字节；现在它会等待所有与之重叠的槽位。逐 block 融合视觉导出
  （`TSGgml_FusedVisionAttentionF32`、`TSGgml_FusedVisionMLPF32`、`TSGgml_Qwen35VisionEncoderMerged(Batch)F32`、
  `TSGgml_Qwen35VisionEncoderF32`）已移除；MiniMax M3 视觉塔保留其单图编码器（`TSGgml_Qwen21VisionEncoderF32`）。设置
  `TS_QWEN_VISION_MERGED`、`TS_QWEN_VISION_ROPE`、`TS_QWEN_VISION_F16`、`TS_QWEN_VISION_ATTN`、`TS_QWEN_VISION_F32` 与
  `TS_QWEN35_VENC_TRACE` 现在会让服务器或 CLI 在启动时停止。
- **GPT OSS 运行在共享解码运行时上，旧模型已移除。** `GptOssRuntimeModel` 在所有后端上以整前向计算图服务 `gptoss` 与
  `gpt-oss`，支持连续批处理（每个请求有自己的 K/V，每个滑动窗口层一个 768 单元的环）、经运行时 holder 适配器的前缀缓存
  （不提供 K/V 块快照）、`cuda`、`ggml_cuda` 与 `ggml_vulkan` 上保留批处理的 `--tp N` 与 `--layer-split N`（两者的混合是
  已声明的缺口；gpt-oss-20b 只接受 `--tp 2`，因为它的 MXFP4 down 行为 90 个块）、所有后端上的专家卸载（`--n-cpu-moe` /
  `--cpu-moe`，与 `--tp` 同用时拒绝），以及 n-gram 草稿与 gpt-oss-20b DFlash 块级草稿器（`--draft-model`）的推测解码。
  `ggml_swiglu_oai`、`ggml_add_id` 与 `ggml_flash_attn_ext_add_sinks` 是上游算子（ggml `bb877c0c`，未修改）；旧的整模型
  decode、批处理 decode 与 prefill 计算图（`ggml_ops_gptoss_*`）、融合注意力层 prefill（`ggml_ops_transformer_prefill.cpp`）
  以及带 sinks 的主机分页注意力已删除。在一张 A40 上，decode 在 `ggml_cuda` 上从 141-150 提升到 155-162 tok/s，在 `cuda`
  上从 51 提升到 118-120；`cuda` 上 512 token 的 prefill 从约 730 提升到约 1750 tok/s；服务端在 `ggml_cuda` 上 8 个并发请求的
  合计 decode 从 151.0 提升到 230.4 tok/s。`TS_GPTOSS_FUSED_DECODE_MAX_CTX`、`TS_GPTOSS_FUSED_ATTN_MAX_SEQ`、
  `TS_GPTOSS_PREFILL_F16` 与 `TS_GPTOSS_PREFILL_CHUNK` 现在会让服务器或 CLI 在启动时报错。未运行：`mlx`、`ggml_metal`、
  `ggml_vulkan`、多 GPU 的 `--tp` / `--layer-split`（仅模拟设备），以及 gpt-oss-120b。详见[模型卡片](models/gptoss_zh-cn.md)。
- **LTX 2.5 及其 Ingredients IC-LoRA 运行在扩散运行时上，旧管线与直接去噪器已移除。** 片段在共享视频管线上分两个阶段运行
  （`Ltx25Family`），48 块去噪器每步是后端 tensor executor 上的一个图程序，Ingredients 适配器作为未合并的 adapter set
  以精确 F32 原地相加。A40 上每个片段（t2v、i2v、关键帧、121 帧、Ingredients 参考片段）的 RGB 与两个 PCM 声道都与
  退役管线逐字节相同，墙钟时间为其 0.973×–1.003×；`cpu` 片段同样逐字节相同。单步峰值活动设备内存低 0.3–0.5 GB。
  已退役的 `TS_LTX25_CUDA_ATTN`、`TS_LTX25_CUDA_FUSED_HEAD_GATE`、`TS_LTX25_FUSED_ROPE`、`TS_LTX25_CUDA_TILE`、
  `TS_LTX25_CUDA_REQUIRE_TILE`、`TS_LTX25_CUDA_F16_DEQUANT`、`TS_LTX25_STAGE_TIMING`、`TS_LTX25_CUDA_SOURCE_UPLOAD`、
  `TS_LTX25_CUDA_PREFAULT`、`TS_LTX25_CUDA_PREFAULT_WORKERS`、`TS_LTX25_DEVICE_PROMPT_MATH`、`TS_LTX25_CUDA_BF16_GEMM`、
  `TS_LTX25_MLX_BF16_GEMM` 会让服务端或 CLI 在启动时拒绝运行。`mlx`/`ggml_metal` 与受限适配器本身尚未在运行时上验证。
  见[模型卡片](models/ltx-2.5_zh-cn.md#扩散运行时迁移2026-11-27)。
- **MiniMax-H3 运行在扩散运行时上，旧管线与 DiT 已移除。** 片段运行在共享视频管线（`DiffusionVideoPipeline`）上，
  去噪器在每个后端上每步是一个图程序，LightX2V Turbo 插件以未合并的 LoRA 区域应用。在 `ggml_cuda`（A40）上，不带插件的
  片段与退役管线逐字节相同，中位墙钟时间为其 0.989×–1.015×（在运行间噪声之内，稳定步相同）；Turbo 插件改走运行时的未合并
  路线，数值有变化，每步更快（墙钟 1.02×）。直接 `cuda` 上片段快 2–13%，托管 `cpu` 上快 2–6%，均在退役直接 DiT 算术的舍入
  范围内；直接 `cuda` 上峰值显存低 0.9–1.9 GB。已退役的
  `TS_H3_PHASE`、`TS_H3_TRACE`、`TS_H3_DIT_LAYERS`、`TS_H3_DIT_TRACE_DIR`、`TS_H3_DUMP_VEL_V`/`_A`、`TS_H3_PREFAULT`、
  `TS_H3_PREFAULT_THREADS` 与 `TS_H3_KEEP_RESIDENT` 会让服务端或 CLI 在启动时拒绝运行。`ggml_metal` 与 `mlx` 在运行时上
  尚未验证。见[模型卡片](models/minimax-h3_zh-cn.md#扩散运行时迁移2026-11-25)。
- **Nemotron-H 运行在共享解码运行时上，旧模型已移除。** `NemotronRuntimeModel` 在所有后端上服务 `nemotron_h`、`nemotron_h_moe`
  与 `nemotron_h_omni`，支持连续批处理、前缀缓存（Mamba-2 状态随检查点一起保存）、`cuda`、`ggml_cuda` 与 `ggml_vulkan`
  上的 `--tp N` 与 `--layer-split N`（两者的混合是已声明的缺口）、单设备专家卸载（`--n-cpu-moe` / `--cpu-moe`，与 `--tp`
  同用时拒绝），以及 n-gram 草稿、Nemotron 3.5 MTP 头与公开的 Nemotron 3.5 Lightning DFlash / DSpark 块级草稿器的推测解码（在每个执行器上以计算图程序运行；测量见[模型卡片](models/nemotron_zh-cn.md)）。
  Mamba-2 扫描使用上游 `ggml_ssm_scan`（ggml `bb877c0c`，未修改）；原生 Mamba-2 内核（`ggml_ops_mamba2.cpp`）、
  `ggml_ops_transformer.cpp` 以及旧的 MoE 与融合 matmul+add 入口已删除。在一张 A40（`ggml_cuda`）上，decode 在 Nemotron-H 8B 上
  从 45 提升到 104 tok/s，在 Nemotron 3.5 Lightning 上从 39.6 提升到 143.5，在 Bolt 上从 17.7 提升到 70.8；服务端上 8 个并发的
  Lightning 提示从 33.3 秒缩短到 2.4 秒完成。`TS_NEMOTRON_MAMBA2_BATCHED_NATIVE`、`TS_NEMOTRON_MAMBA2_NATIVE_PREFILL_MIN_TOKENS`、
  `TS_MAMBA2_PREFILL_CACHE_MB`、`TS_NEMOTRON_ATTN_SCORE_BUDGET_MB`、`TS_NEMOTRON_MOE_PREFILL_BATCHED_MIN_TOKENS`、
  `TS_NEMOTRON_MULTIMODAL_WARMUP(_TILES)` 与 `TS_TP_SNAPSHOT_TRACE` 现在会让服务器或 CLI 在启动时报错。
  - **计算图程序视觉塔与音频塔。** RADIO 视觉塔（含 Super VL 的最终 `v.post_ln`）与 Parakeet 音频塔（F32 计算的配套文件）
    在每个执行器上以计算图程序运行。
  - **单张 48 GB A40 上的 Super VL NVFP4**（`--cpu-moe`）：`ggml_cuda` 上 NLL 2.117，`cuda` 上 2.116，贪心回答与图像回答都正确。
    Nano Omni 在两个后端上都逐字转写了一段 LibriSpeech 音频，其音频塔在 `ggml_cuda` 上 24 ms 编码 10 秒音频。
  - **route-tail skip。** 在张量执行器上，它不再略去 Nemotron 的 ReLU^2 专家（Super VL 22 条路由中的 15 条），也不再应用于
    超过 8 行的步。

  未运行：`mlx`、`ggml_metal`、`ggml_vulkan`、多 GPU 的 `--tp` / `--layer-split`（仅模拟设备），以及不带 `--cpu-moe` 的 Super VL。
  详见[模型卡片](models/nemotron_zh-cn.md#11-迁移验证)。
- **Muse-Glimmer 运行在共享解码运行时上，旧模型已移除。** 所有后端与放置方式都可服务它（包括 `--tp 2`、`--layer-split N`
  及二者的混合），并支持连续批处理、带检查点文件的前缀缓存、DFlash 与 n-gram 推测解码（n-gram 无需草稿模型）以及图形化
  视觉塔。旧的 `TS_MUSE_GLIMMER_*` 环、分块与追踪开关以及 `TS_MLX_KV_MATERIALIZE_INTERVAL` 现在会让服务器或 CLI 在启动时
  报错，并说明替代方式。详见[模型卡片](models/muse-glimmer_zh-cn.md#共享解码运行时2026-11-起)。
- **Qwen 直连 CUDA 引擎与 NInfer 支持已移除。** Qwen 3.5 / 3.6 / 3.8（`qwen35`、`qwen35moe`）与 Qwen 3.8 Flash Next（`qwen4exp`）
  现在在所有后端上都运行在共享解码运行时上；`--backend cuda` 上它的图运行在 CUDA 图执行器上。`--backend cuda` 上的稠密 NVFP4
  检查点不再有专属的直连引擎；Flash Next 在 `--backend cuda` 上现在与 `ggml_cuda` 一样接受 `--tp N` 与 `--n-cpu-moe` / `--cpu-moe`
  （`--tp` 与 `--layer-split` 同时使用仍被拒绝）；NInfer 文件（`.ninfer`、`neroued/Qwen3.8-27B-nvfp4-NInfer`）不再能加载。引擎的环境变量
  （引擎自己的开关、`TS_MOE_TIER_ADAPT_SWAPS` / `_EVERY` / `_ASYNC` / `_PROMPT_SWAPS`、`TS_NINFER_GGUF_DIR`）会让服务端
  或 CLI 在启动时报错退出；`TS_Q4E_HC_Q8` 与 `TS_Q4E_MTP_EXPERTS` 保留，由运行时读取；预设 `config/qwen3.8-27b-ninfer.json`、`config/qwen3.8-27b-ninfer-64k.json` 与
  `config/qwen3.8-flash-next-cuda-4lanes.json` 已删除。这些模型族的 `--backend cuda` 路径此后尚未在 GPU 上测量；见
  [环境变量矩阵](env_var_feature_matrix_zh-cn.md#kv-cache--上下文)。
- **Muse Spark 的两种多 GPU 模式都通过原生整模型执行器运行。** 它是 `ggml_cuda` / `ggml_vulkan` 上的默认路径，`ggml_cuda` 上的 `--tp N` 现在也用它，通过上游 ggml 的 meta 后端把每层切分到前 N 张 CUDA GPU；`TS_MUSE_SPARK_NATIVE=0` 恢复逐算子路径，`ggml_vulkan` 上的 `--tp N` 仍走这条路径。按层切分最多覆盖 16 张 GPU，无法满足的 GPU 数会被拒绝，而不是改用更少的 GPU；在 CUDA GPU 上，一个提示的 prefill 会以流水线方式分布到各 GPU（`TS_MUSE_SPARK_PIPELINE`、`TS_MUSE_SPARK_PIPELINE_UBATCH`）。未设 `MAX_CONTEXT` 时，放不下的声明上下文会被限制到能放下的最大值。启用流水线 prefill 时，若只有一个请求，它的 prefill 步长由 Muse Spark 自己选择（8,192 token），除非设置了 `TS_SCHED_SOLO_PREFILL_CHUNK`。在支持 P2P 的 GPU 达到十张及以上的 Linux 主机上，TensorSharp 自有的 `cuMemSetAccess` 保护层消除了曾让带 NCCL 构建的每次 `ggml_cuda` 运行都中止的 ggml-cuda 临时内存池错误（CUDA 允许每张 GPU 最多八个 peer 连接）。既没有 `TS_MUSE_SPARK_CPU_MOE=auto` 也没有 `--n-cpu-moe N` 时，GPU 放不下的按层切分 checkpoint 会在加载时被拒绝，错误信息会指明该选项。处理并发请求时，把 `TS_MUSE_SPARK_PLAN_SLOTS` 设为并发数再加一（留给共享前缀检查点）。见[实测启动配置](models/muse-spark_zh-cn.md#启动)与[十 GPU 对比](perf/muse-spark-vs-llama-cpp.md)（英文）。
- **分片 GGUF 可从任意分片加载。** `--model` 可以指向 `-0000N-of-0000M` 分片组中的任意文件：TensorSharp 从第 1 片读取元数据、合并所有分片的张量表，并在加载权重前拒绝缺失的分片或不一致的分片数。指向第 1 片的用法照旧可用。
- **TensorAgent 与显式启用的服务端请求支持知识集合。** 每个聊天或请求都需显式选择集合；加载兼容模型后可重新索引仅元数据的媒体。导入保留原文件；替换或重新索引会使旧版本引用失效。见[个人知识库](knowledge-system_zh-cn.md)。
- **文本会话可在生成中接受引导。** TensorAgent、独立服务端浏览器聊天与交互式 CLI 保留已接受的引导及部分回答，然后重新开始生成。已经执行的工具操作不会撤销。见[使用指南](../USAGE_zh-cn.md)。
- **Qwen-Image-2.1 Turbo 与扩展后的 TensorAgent 模型目录。** Turbo 配置与目录条目显式声明变体，并采用八步默认设置；模型系列搜索和内存筛选便于浏览扩展后的目录。见[图像模型卡片](models/qwenimage21_zh-cn.md)与 [TensorAgent 目录](../TensorAgent/README.md)。

- **Qwen 3.8 Flash Next 能在 Apple Silicon 上超出内存运行。** 在 `ggml_metal` 上，它 28.8 GB 的 n-gram 表从不上传也不拷贝
  （每个 token 的 16 行按需从 GGUF 内存映射中读取）；引擎自行规划最前面多少层的路由专家留在主机上、直接从该映射运行
  （48 GB 的 M5 Pro 上为 48 层中的 33 层；`--n-cpu-moe N` / `--cpu-moe` 可覆盖该规划），这些主机专家用 TensorSharp
  自己的主机内核解码（`TS_HOST_MOE_DECODE=0` 恢复 ggml 图路径），128 token 及以上的预填充则先用 16 个线程把所用专家的
  页面缺页读入，再流式送到 GPU。在这台 Mac 上与 llama.cpp 对比：真实文本的预填充快 3.5-5 倍、解码持平；随机 token
  的预填充约快 3 倍、解码慢 6%。见[Qwen 3.8 Flash Next 卡片](models/qwen38-flash-next_zh-cn.md#超出内存运行)。
- **TensorAgent 在 48 GB 的 Mac 上提供 Qwen3.8 Flash Next。** 这个仅文本的 UD-Q2_K_XL 条目（78.9 GB，分三个分片）是
  内置目录中第一个分片 GGUF，也是第一个大于其所在档位内存的条目：18.3 GB 常驻，n-gram 表与 33 层专家共 60.5 GB
  按需从 SSD 读取。只有每个分片都完整时它才算已安装；分片不完整时应用拒绝加载
  （“Qwen3.8 Flash Next is not completely downloaded yet.”），而不是让引擎在用户从未见过的文件上失败。见
  [Mac 专属模型](../TensorAgent/README.md#the-macs-own-models)。
- **Direct CUDA 引擎（`cuda`）可以运行 Qwen 3.8 Flash Next 的 UD-Q2_K_XL**（该引擎此后已移除，见第一条）。它过去会在加载时拒绝该文件的
  IQ2_XS/IQ3_XXS 专家（"unsupported expert quant type 17"）；现在用移植自 ggml 点积的内核解码它们，整个解码步仍被捕获为
  CUDA graph，其 tensor core 与寄存器暂存的分组专家内核也能在预填充时处理这两种类型。在 2x A40（`--layer-split 2`）上，
  预填充从约 500 tok/s 提升到 1,612 tok/s（预热后），真实文本的解码速度达到 llama.cpp 的 95-96%。这个量化的多 GPU 用 `--layer-split N`：`--tp N` 仍会拒绝它（退出码 2）。见
  [Qwen 3.8 Flash Next 卡片](models/qwen38-flash-next_zh-cn.md#超出内存运行)。
- **CUDA 与 Metal 上的流式专家修复。** CUDA 上，一次卸载专家的拷贝若跨越两个页锁定注册区间就会崩溃（`cudaMemcpyAsync`
  不接受这种拷贝），现在会在注册边界处切分；释放模型时也会注销它锁定的区间，同一进程里加载的第二个模型不再因残留的注册
  而崩溃。Metal 上开启异步计算时，接缝读取流式批次的结果时，那次下载还只是排在队列里，接缝可能把上一个被卸载层的专家
  输出传下去；现在接缝会先排空队列再读取。
- **Qwen 3.8 Flash Next 把 `q8_0` / `q4_0` 的 KV 缓存请求改为 `f16`，并直接拒绝 `--backend mlx`。** 它的 span 只读取
  F16/F32 的 K/V，因此在加载时改用 `f16`；MLX 的拒绝信息会说明 MLX 缺少哪些内核（稀疏注意力索引器、超连接、n-gram 表
  与 IQ2_XS/IQ3_XXS 专家），并建议改用 `ggml_metal`。

- **MiniMax-H3 缺少 `tokenizer_config.json` 时会拒绝照片、以及含照片或视频片段的参考。** 随附的 MiniMax-H3 配置现在会将此文件、`vocab.json` 与 `merges.txt` 下载到文本编码器旁；手动安装时仍需自行提供。图像、首尾帧与画面参考条件需要把它放在
  `vocab.json` 与 `merges.txt` 旁边（`MiniMaxAI/MiniMax-H3` 的 `processor/`），因为只有它定义了 `<|vision_start|>`、
  `<|image_pad|>` 与 `<|vision_end|>`。缺少它时这些标记被拆成普通片段，视觉特征落到错误的提示词位置上，生成的片段
  悄悄忽略了图片；现在这类请求会在视觉塔运行之前被拒绝，并点名该文件。文生视频从来不需要它。见
  [MiniMax-H3 卡片](models/minimax-h3_zh-cn.md)。
- **Metal 上的 MiniMax-H3 在下一段视频的文本编码器运行前交还保留的网络。** 去噪器与两个 VAE 过去在两段视频之间
  一直驻留在设备上，因此从第二段起，文本编码器运行时旁边还 wire 着约 16 GB 已经用完的网络。在 M5 Pro 上的
  TensorAgent Mac 应用中实测（每组两段相同的文生视频），先释放它们使峰值 wired 内存从 33.3 GB 降到 19.1 GB，代价是
  第二段的文本条件阶段多 1.3 秒（2.8 秒对 1.5 秒），两组总耗时相差约 1%。独立显卡不受影响。
  （保留旧行为的 `TS_H3_KEEP_RESIDENT=1` 已在片段迁到扩散运行时后删除；在那里，`ggml_metal` 上三者各在其阶段后释放。）
- **MiniMax-H3 的音轨始终跟随 24 fps 的画面，无论请求的 fps 是多少。** 画面总以 24 fps 写出，但音频时间轴过去按
  请求的帧率计算（39 帧、fps 16 时请求了 98 个音频潜变量而不是 65 个），音轨因此按另一条时间轴铺排，与它最后
  裁剪对齐的画面并不同步。按默认的 24 fps 请求不受影响。
- **MP4 音轨导出明确报告是否混音。** TensorAgent 的 Apple 提供器将 MiniMax-H3 音轨写成 AAC（双声道、32 kHz、128 kbit/s），并保留 WAV。桌面 CLI/服务端有 FFmpeg 时也会混入音轨，OpenCV/OS 回退则只写画面与 WAV，返回 `audioMuxed: false`。`/api/video-generate` 及 SSE 最终事件报告实际结果。LTX 也需要可混音的编码器，音频为 48 kHz。
- **TensorAgent 在 Mac 上提供 MiniMax-H3。** 两个 32 GB 档位的条目——“MiniMax-H3”（关键帧）与
  “MiniMax-H3 References”——通过普通的聊天回合生成带音轨的短视频。与此同时，Mac 应用在 GPU 工作之后退出不再中止
  （ggml-metal 静态析构函数中的 `GGML_ASSERT`）；应用按存储的颜色读取未嵌入色彩配置文件的透明 PNG，（近乎）透明的
  像素不再变黑；另一个已安装条目已持有的文件改用硬链接，不再重新下载；loopback 服务器也会响应 Range 与 HEAD。见
  [Mac 专属模型](../TensorAgent/README.md#the-macs-own-models)。

- **TensorAgent 除 iPhone 外还可构建为 Mac 与 Windows 应用。** 应用项目现在以
  `net11.0-ios;net11.0-maccatalyst` 为目标（在 Windows 机器上为
  `net11.0-windows10.0.19041.0`），因此构建 iOS 应用也需要安装 `maui-maccatalyst`
  workload；构建开关 `TensorSharpIosTargets` 更名为 `TensorSharpAppleTargets`（它现在也会构建
  `TensorSharp.Models` 的 Mac Catalyst 切片）。应用图标与启动画面中的 “TA” 改为矢量轮廓而不是
  SVG 文本，因为 MAUI 10.0.110 的图像工具遇到任何 `<text>` 都会抛出异常。详见
  [TensorAgent 桌面版](../TensorAgent/README.md#on-the-desktop-macos-and-windows)。

- **Metal 上的 Qwen-Image-2.1 编辑改用融合 VAE 图编码照片。** 上游 ggml-metal 不能在维度开头填充，
  编码器里唯一的前置填充让整张图被拒绝，因此 Metal 上的编辑一直逐个卷积地编码参考图片。融合编码约快一倍
  （M5 Pro 上 1248x832 的参考图从 3.6 秒降到 1.9 秒），并会轻微改变编辑结果的像素（该次编辑的 PSNR 为 63 dB）。
  退回逐卷积路径的 `TS_QWEN21_VAE_FUSED=0` 开关后来已移除。文生图不受影响。

- **Qwen-Image：只加载 Qwen-Image-2.1。** 更早的 Qwen-Image 与 Qwen-Image-Edit 检查点（例如
  Qwen-Image-Edit-2511）会在加载时被拒绝（退出码 2）。`--qwen-image-lora` 与 `--offload-cpu` 现在是
  硬错误，并会说明改用什么做法（LoRA 插件用 `--lora`；内存不足时减小 `--width` / `--height`）；`TS_QWEN_IMAGE_LORA` 会被拒绝；LoRA 插件改用 `--lora` / `--lora-scale` /
  `--lora-config` 加载。见 [Qwen-Image-2.1 卡片](models/qwenimage21_zh-cn.md)。
- **Web UI 聊天默认启用子智能体。** 在 Web UI 的 `/api/chat` 上，以及 `/v1/chat/completions`、`/v1/responses`、
  `/v1/messages`、`/api/chat/ollama` 上发送 `"multi_agent": true` 的请求中，支持工具的模型即使没有技能、也没有
  `--code-exec`，也会拿到五个协调工具（`spawn_agent`、`wait_agent`、`send_input`、`close_agent`、`list_agents`）。
  用 `--no-multi-agent`、`TS_NO_MULTI_AGENT` 或 Web UI 请求中的 `"multi_agent": false` 可关闭委派。见[子智能体](multi_agent.md)。
- **API 请求只有明确要求才得到宿主工具。** `/v1/chat/completions`、`/v1/responses`、`/v1/messages` 或
  `/api/chat/ollama` 上的请求，无论是否自带工具，除非发送 `skills`、`skills_discovery: true`、`multi_agent: true`
  或 `mcp_servers`，否则得不到技能目录、技能、代码、子智能体或 MCP 工具；Web UI 保留它们。此前默认服务端上的普通补全
  会带上宿主的目录、说明与工具声明：PC Watch 的引擎对比（2026-12-14）看到，其他引擎计为约 1,900 个 token 的提示被报告为约 5,270 个。
- **代码工具：`apply_patch` 负责修改，`write_file` 负责新建。** 不再向模型声明 `edit_file`，也不再声明
  `write_file` 的 `overwrite` 选项；因此 `write_file` 遇到已存在的路径会拒绝，并提示模型改用 `apply_patch`
  （模型若仍自行传入 `overwrite: true`，宿主依然会照做）。
- **DeepSeek V4.1 只在共享运行时上运行。** S11 阶段移除了 V4.1 以前运行的引擎：原生整模型 ggml 计算图
  （`ggml_ops_deepseek4.cpp` 与 `TSGgml_Dsv4*` 导出）、Direct CUDA 引擎与纯 C# 执行器。它们的变量现在会让服务端或 CLI
  在启动时带着建议停止（`TS_DSV4_UBATCH`、`TS_DSV4_THREADS`、`TS_DSV41_ENGRAM_*`、`TS_DSV41_SPARSE_FA`、
  `TS_DSV41_HOST_LANE` 以及 [V4.1 卡片](models/deepseek41_zh-cn.md#环境变量)列出的其他变量）；`TS_DSV4_LOAD_THREADS`、
  `TS_DSV4_LOAD_CHUNK_MB` 与 `TS_DSV4_LOAD_STATS` 已改名为 `TS_LOAD_THREADS`、`TS_LOAD_CHUNK_MB` 与 `TS_LOAD_STATS`（后者也已在 GLM-5.3-Flash 的 S11 阶段随 Direct CUDA 权重上传器移除）。
  `TS_DSV41_YOCO_KEEP` 保留。多节点的 `--backend cuda --layer-split N` 路径随 Direct CUDA 引擎移除；多节点 V4.1 运行在
  `ggml_cuda` 上。eng 工具的 `--runtime`、`--deepseek-runtime` 与 `--family` 选项会以退出码 2 拒绝。
- **DeepSeek V4.1：Engram 改为从 GGUF 读取。** 按分词器生成的 `deepseek41.engram.bin` 旁挂文件，以及生成它的
  `eng/dsv41-prepare.py`，均已移除。TensorSharp 读取 vcruz305 发布版（revision
  `58d8ac86298fdf85a2440defee08b1abcad32e45`）中内嵌的 Engram 哈希常量，缺少这些常量的 GGUF 会在加载时被拒绝
  （"Missing or invalid DeepSeek V4.1 GGUF metadata"）。`v2026.09.01` 的流程使用 revision
  `8e0c4de3cb6519bfc11ed69dc87184b457a57bb5` 加旁挂文件，因此旧的下载需要升级。十分片 Q2_K/Q5_K 修复版随后替代了早期七分片 Q2_K。
  当前下载使用 [1214 预设](models/deepseek41_zh-cn.md#运行-1214-预设)。
- **Qwen 3.8 Flash Next 的工具调用可以解析了。** `qwen4exp` 现在返回结构化工具调用，因此会拿到技能、代码工具与
  子智能体，而不再只是内联收到选中的技能正文。见
  [Qwen 3.8 Flash Next 卡片](models/qwen38-flash-next_zh-cn.md#工具调用与-agent-工作流)。
- **随仓库提供的模型配置会下载缺失文件。** `config/` 下的 Gemma 4、Qwen 3.5 / 3.6、Qwen 3.8-27B 智能体、GPT OSS
  与 DiffusionGemma 配置现在把每个模型文件写成带 Hugging Face URL 与 SHA-256 的下载条目，`config/*.json` 中的每个
  下载条目都固定到完整的 commit。命令行（或后出现的 `--config` 文件）设置了的单值参数，会在解析之前丢弃文件中的
  对应条目，因此自己传入 `--model` 或 `--mmproj none` 就会跳过这次下载，并在 stderr 上打印一行 `[config]`；
  `--skills-dir` 采用相同的优先级：命令行根目录替换所有配置的根目录，后出现的配置文件中的根目录替换先前文件的根目录，
  同时保留最终生效来源中的重复参数或数组值。`--stop`、`--lora` 等其他可重复参数则追加到文件的值之后。在服务端，这也让命令行上的
  `--gpu-device` 或 `--kv-cache-dtype` 优先于文件中的值（以前并非如此）。见
  [配置说明](../config/README.md#auto-download)。
- **CLI 的拼写与服务端一致。** `--penalty-last-n` 已移除：CLI 的惩罚窗口改为 `--repeat-last-n`，与服务端及请求字段
  `repeat_last_n` 同名，因此配置里的 `repeat-last-n` 键（CLI 过去会丢掉它）现在在 CLI 上也生效；在任一宿主上或作为
  配置键使用 `--penalty-last-n` 都会以退出码 1 结束，并打印 `Configuration error: --penalty-last-n was removed: …`。
  已列出的 CLI 选项现在也不区分大小写并接受 `--option=value`；带了值的开关或后面没有值的取值参数属于配置错误；
  CLI 也接受 `--mmproj none`。
- **对不起作用的参数给出启动警告。** 没有 `--spec` 或 `--draft-model`（且未设置 `TS_SPEC`）时给出的
  `--spec-type`、`--spec-draft` 或 `--spec-pmin`，会在两个宿主上都打印一条说明投机保持关闭的警告。DiffusionGemma、Wan 与
  MiniMax-H3 会拒绝不支持的 `--tp N` / `--layer-split N` 多 GPU 请求，分布式组也在加载时被拒绝（退出码 2）。
- **默认技能根目录。** 未指定 `--skills-dir` / `TS_SKILLS_DIR` 时，技能来自从工作目录向上直到 Git 根目录
  之间所有已存在的 `.agents/skills` 目录（由近及远），然后是二进制旁的 `skills` 目录。服务端上该目录同时是
  `POST /api/skills` 的上传目录，因此总是最先扫描——排在 `.agents/skills` 根目录之前，即使指定了
  `--skills-dir` / `TS_SKILLS_DIR` 也会保留——同名技能以它为准；CLI 没有上传目录。`.sh` 技能脚本用
  `bash` 运行。
- **Qwen 3.6 / Qwen 3.8-27B 上 `--spec` 在前缀复用之后仍会投机。** 内嵌 NextN 头过去遇到复用了前缀的序列
  （聊天的下一轮、预热或从磁盘恢复的共享前缀、Radix 命中）就不再启用，因此在 `--spec` 下只有第一轮会投机。
  现在它在这段空缺之后只重启自己的草稿缓存，每一轮都能重新启用投机（适用于默认融合 verify 路径上的单独请求），而主干保留复用的前缀、prefill 走正常路径。
  `--spec` 不会关闭 Radix 缓存；`--no-prefix-cache` 仍会关闭它。见[投机解码](speculative_decoding.md)。
- **旧模式及其选项已移除。** 设置下列任一项现在都会让两个宿主在启动时报错（作为配置文件键也一样），错误信息会说明改用什么：
  - 独立分页 KV 缓存（RAM / SSD / Redis 块层、TurboQuant 块编解码器），连同它的 `--paged-kv*` 与 `--paged-bench*`
    选项，以及 `TS_KV_PAGED_CACHE`、`TS_KV_BLOCK_SIZE`、`TS_KV_CACHE_*` 与 `TS_KV_PAGED_QUANT_BITS` 变量。服务路径从未使用它；
    跨请求的提示词复用由 radix 前缀缓存提供；
  - `--paged-batching` / `--no-paged-batching`（改用 `--continuous-batching` / `--no-continuous-batching`）；
  - `--wan-vae`、`--wan-te`、`--wan-dit2` 与 `--video-te`（改用 `--video-vae`、`--video-text-encoder` 与 `--video-dit2`），
    以及 `TS_WAN_VAE`、`TS_WAN_TE` 与 `TS_WAN_DIT2` 变量：所有视频模型都读取 `TS_VIDEO_VAE`、`TS_VIDEO_TEXT_ENCODER` 与 `TS_VIDEO_DIT2`；
  - `TS_SPEC`、`TS_SPEC_DRAFT`、`TS_SPEC_PMIN` 与 `TS_SPEC_DRAFT_MODEL` 的旧拼写 `TS_MTP_SPEC`、`TS_MTP_DRAFT`、
    `TS_MTP_PMIN` 与 `TS_MTP_DRAFT_MODEL`；
  - `TS_DSV41_RETAINED_CACHE`（保留的会话数由 `TS_RETAINED_FUSED_CACHE_MAX` 决定）、
    `TS_MTP_FOLD_CATCHUP` 与 `TS_MTP_FUSED_DRAFT`；
  - `TS_PREFIX_CACHE_MODE`：块哈希前缀缓存已删除，radix 树是唯一的前缀缓存；
  - 让纯 C# `cpu` 后端回到旧内核的开关：`TS_CPU_QGEMM`、`TS_CPU_FGEMM`、`TS_CPU_SGEMM`、`TS_CPU_SIMD_ELEMENTWISE`、
    `DIFFUSION_CPU_LEGACY`（及其 `_MOE` / `_PROJ` / `_ATTN` / `_ROUTER` 形式）、`TS_QWEN_VAE_CPU`、`TS_QWEN_TE_CPU_GEMM`、
    `TS_QWEN_TE_CPU_ATTN`、`TS_QWEN35_VENC_CPU_GEMM`、`TS_QWEN35_VENC_CPU_ATTN` 与 `TS_DIRECT_QUANT_WEIGHTS`。没有 AVX2 的主机
    （包括 ARM64）仍走逐行量化 matmul；
  - 按模型的 `TS_QWEN35_BATCHED`、`TS_GEMMA4_BATCHED`、`TS_GPTOSS_BATCHED`、`TS_NEMOTRON_BATCHED`、
    `TS_HUNYUAN_BATCHED` 与 `TS_QWEN35_MIGRATE` 开关：按序列路径只用一个开关，即 `--no-continuous-batching`
    （`TS_SCHED_DISABLE_BATCHED=1`）；
  - MLX 后端退回旧内核或进入实测更慢实验的开关：`TS_MLX_DISABLE_COMPILE`、`TS_MLX_FUSED_*` 系列、
    `TS_MLX_GDN_BLOCKED` / `TS_MLX_GDN_NATIVE` / `TS_MLX_DISABLE_GDN_T1`、`TS_MLX_QWEN35_GDN_PACKED_*`、
    `TS_MLX_KQUANT_AFFINE`、`TS_MLX_Q5K_*`、`TS_MLX_Q6K_*` 与 `TS_MLX_IQ*` 内核开关（`*_MATVEC_MAX_ROWS` 阈值保留）、
    `TS_MLX_PIPELINED_DECODE`、`TS_MLX_DEVICE_*`、`TS_MLX_BASELINE_*`，以及启动报错中列出的其余开关。MLX 上的
    Q4_K / Q5_K 权重总是重新打包为 MLX affine（此前的默认行为）。Gemma 4 与 Muse-Glimmer 专用的 MLX eval /
    materialize 间隔拼写已移除：所有模型都读取 `TS_MLX_EVAL_EVERY_N_LAYERS`
    （`TS_MLX_LOCAL_KV_MATERIALIZE_INTERVAL` 与 `TS_MLX_KV_MATERIALIZE_INTERVAL` 已于 2026-11 分别随旧 Gemma 4 与旧 Muse-Glimmer 模型一并移除）；
  - 关闭保留（重放）整模型计算图或其部件的开关（`TS_QWEN35_FD_PERSIST`、`TS_GEMMA4_FD_PERSIST`、
    `TS_GPTOSS_FD_PERSIST`、`TS_MUSE_GLIMMER_PERSIST`、`TS_DFLASH_PERSIST`、各 `*_BATCHED_ARENA` 开关、
    `TS_QWEN35_METAL_*` 等），GPT OSS 的 decode 与张量并行开关（`TS_GPTOSS_MODEL_DECODE`、
    `TS_GPTOSS_FUSED_DECODE`、`TS_GPTOSS_TP_*`、`TS_GPTOSS_MLX_MOE_GQMM`、`TS_GPTOSS_PAGED_ATTN_MANAGED`），以及关闭
    默认路径的 Qwen 3.5 与 Gemma 4 开关（`TS_QWEN35_FULL_DECODE`、`TS_QWEN35_FUSED_VERIFY`、`TS_QWEN35_TP_FUSED*`、
    `TS_G4_*`、`TS_GMTP_NO_*` 等）。`TS_QWEN35_HOST_MOE_VERIFY` 改为 `TS_HOST_MOE_VERIFY`。关闭 Qwen 3.5 逐行 verify 快照的开关
    作为 `ggml_cuda` 上宽 verify 分歧的规避手段一直保留，直到 `Qwen35Model` 本身于 2026-11 删除；
  - 两个从未默认启用的实验：Qwen 3.5 的设备端常驻 verify 状态（`TS_QWEN35_VERIFY_RESIDENT`，已知结果错误）与
    Gemma 4 的批处理分页投机主干（`TS_GMTP_BATCHED_TRUNK`，速度约为融合线性 verify 的一半）。投机解码总在模型的
    线性缓存上运行；
  - `TS_BATCHED_N1_FAST_PATH`（单个请求总在模型支持处走融合单序列 decode）、`TS_FUSED_LAYER_PREFILL` 与
    `TS_GEMMA4_FORCE_UNFUSED`（融合逐层 prefill 总在后端支持处运行）、`TS_PAGED_ATTN_KERNEL`（Mistral 3 与
    Hunyuan Dense 在 GGML 后端走原生分页注意力，其他后端走托管实现）以及 `TS_STRUCTURED_STREAM_BUFFER`
    （结构化回复流式输出，只有语法不从首个 token 起生效、或可能不以完整对象结束的 `json_schema` 回复才缓冲整个响应）；
  - `TS_RETAINED_FUSED_CACHE` 与 `TS_PREFIX_CHECKPOINTS`：它们是 `TS_RETAINED_FUSED_CACHE_MAX=0` 与
    `TS_PREFIX_CHECKPOINTS_MAX=0` 的第二种写法，后两者分别关闭结束状态保留与共享前缀检查点；
  - `TS_GEMMA4_BATCHED_CAPS`：Gemma 4 的批量 decode（现为共享解码运行时的批处理图步骤）始终覆盖
    per-layer embedding、共享 KV 层与已回绕的滑动窗口；
  - 直连 `cuda` 后端切回旧内核或关闭 CUDA graph 的开关：`TS_CUDA_QMM_BATCHED` / `_VEC` / `_F16GEMM`、
    `TS_CUDA_*_DP4A` 系列、`TS_CUDA_Q80_VEC` / `_MMQ` / `_MMQ2` / `_F16_DEQUANT`、`TS_CUDA_Q81_WARP`、
    `TS_CUDA_IQ2_VEC`、`TS_CUDA_BF16_MATVEC`（及其 `TS_DSV4_BF16_MATVEC` 写法）、`TS_CUDA_GQA_*`、
    `TS_CUDA_FLASH_PREFILL` / `TS_CUDA_FLASH2`、`TS_CUDA_GDN_PREFILL_SPLIT`、`TS_CUDA_PREFILL_GRAPH` /
    `TS_CUDA_DECODE_GRAPH`、`TS_CUDA_MOE_ONDEVICE`、`TS_CUDA_MOE_PREFILL_GROUPED`、`TS_CUDA_QWEN35_GDN_NATIVE`
    与 `TS_TP_MOE_PREFILL_ONDEVICE`。阈值（`TS_CUDA_QMM_F16GEMM_MIN_ROWS` / `_MAX_MB`、`TS_CUDA_Q80_MMQ_MAX_ROWS`、
    `TS_CUDA_PREFILL_GRAPH_MAX`）与诊断开关保留；
  - 另外四个从未默认启用的实验：原生批处理 GatedDeltaNet 步（`TS_QWEN35_BATCHED_GDN_NATIVE`，从未验证）、wmma Q8_0
    GEMM（`TS_CUDA_Q8_MMA`，已被 MMQ 内核取代）、设备端 MoE prefill（`TS_CUDA_MOE_PREFILL_ONDEVICE`，只有分组
    prefill 的 0.58 倍）以及 Gemma 4 的 GEMM 全局注意力（`TS_CUDA_GEMMA4_GLOBAL_GEMM_ATTN`）；
  - 关闭默认路径的模型开关：Qwen 3.8 Flash Next 的融合注意力、FFN 与 GDN 开关、`TS_NEMOTRON_FLASH_DECODE`、
    `TS_NEMOTRON_LINEAR_RESIDUAL_FUSED`、`TS_NEMOTRON_MAMBA2_NATIVE_DECODE` / `_PREFILL`、
    `TS_NEMOTRON_MOE_PREFILL_BATCHED`、`TS_MUSE_GLIMMER_FUSED` / `_FUSED_CPU` / `_TP_FUSED` / `_VENC_FUSED`、
    `TS_DFLASH_FUSED`、`TS_DFLASH_BATCHED_INJECT`、`TS_DSV4_MMA_EXPERTS` / `_STAGED_EXPERTS`、`TS_DSV4_DSPARK_CAPTURE`，以及超连接覆盖开关
    `TS_DSV4_HC_NATIVE` / `TS_GLM_HC_NATIVE`（由后端探测决定）；Muse-Glimmer 的
    `TS_MUSE_GLIMMER_INGRAPH_EMBED` / `_VENC_F32` / `_GELU_TANH` 覆盖开关；两个从未默认启用的 Nemotron 实验
    （`TS_NEMOTRON_MOE_PREFILL_FUSED`、`TS_NEMOTRON_LINEAR_RESIDUAL_FUSED_PREFILL`）；`TS_GLM_BATCHED_DECODE`
    （`TS_BATCHED_FUSED_DECODE=0` 的第二种写法）；以及 `TS_GLM_MTP`（加载器恰好在 `--spec` / `TS_SPEC` 需要时才把
    NextN 块调入）；
  - 与 `--tp` / `--layer-split` 并存的放置拼写：`TS_DSV41_TP`（只用 `--tp N` 即可选择 DeepSeek V4.1 的
    张量并行），以及 `TS_DSV4_NGPU` / `TS_GLM_NGPU`（GPU 数由 `--layer-split N` 设置；没有“全部可见 GPU”的简写，
    不给放置参数时这些执行器只用一张卡）；
  - Qwen 3.8 Flash Next 的保留缓存开关：它已结束的会话与共享前缀检查点
    由共享运行时的前缀缓存保留；
  - 更多关闭默认路径或进入已结束实验的开关：Qwen 3.8 Flash Next 的 token 图、token span、flash attention、
    图 ID 与 span 状态开关，以及它的 span 重建、span flash attention 上限、GDN 层数上限与常驻残差实验
    （最后一个已知结果错误）；GLM 5.x 的 `TS_GLM_FA`、`TS_GLM_FUSED_LID`、
    `TS_GLM_TOPK`、`TS_GLM_TP_FUSED` 与 `TS_GLM_VENC_FUSED`（flash attention 与融合 lightning 索引器由后端探测决定）；
    以及 `TS_GGML_REUSE_COMPUTE_BUF`、`TSG_USE_FLASH_ATTN_PREFILL`、`TS_DISABLE_FUSED_DENSE_FFN`、`TS_ENCODER_YIELD`、`TS_GEMMA4V_FUSED`、`TS_GGML_FUSED_NORM_ADD`、
    `TS_GGML_MOE_FUSED_DECODE`、`TS_QWEN_VAE_POOL` / `TS_QWEN_VAE_POOL_TRIM`、`TENSORSHARP_CUDA_POOL`（缓存大小由
    `TENSORSHARP_CUDA_POOL_MAX_MB` / `_LARGE_MB` 决定）和 `TS_EMBEDDING_Q8_F32` 实验；`TS_VRAM_HEADROOM_MB=0` 现在表示
    不保留余量，而不再关闭显存预算策略；
  - `TS_JSON_GRAMMAR` 与 `TS_JSON_FORCE_OPEN`：`json_object` / `json_schema` 始终在 JSON 语法约束下解码，语法无法表达的
    schema 仍退回到首 token 约束；
  - 按家族区分的草稿器路径 `TS_DSV4_DSPARK`、`TS_QWEN35_DFLASH`、`TS_MUSE_GLIMMER_DFLASH` 与 `TS_NEMOTRON_DFLASH`：
    所有草稿器都由 `--draft-model`（或 `TS_SPEC_DRAFT_MODEL`）指定，服务端也不再把它复制到这些变量里；
  - 为 Qwen-Image-2.1 伴随组件选择执行路径的开关及其诊断开关：`TS_QWEN_VAE_GPU`、`TS_QWEN_VAE_FUSED`、
    `TS_QWEN21_VAE_FUSED`、`TS_QWEN21_VAE_ATTN`、`TS_QWEN_VAE_CONV_TILE_BYTES`、`TS_QWEN_VAE_FUSED_IM2COL_BUDGET`、
    `TS_QWEN21_VAE_TRACE`、`TS_QWEN_VAE_PROFILE`、`TS_QWEN_VAE_POOL_TRACE`、`TS_QWEN_TE_FUSED`、
    `TS_QWEN_TE_CPU_MATMUL`、`TS_QWEN21_TE_PRESCALE`、`TS_QWEN_TE_TRACE_DIR`、`TS_QWEN_TE_TRACE_LAYER`、
    `TS_QWEN_TE_PROFILE` 与 `TS_QWEN21_VISION_FUSED`。VAE 在 `ggml_cuda` 与 `ggml_metal` 上运行整 VAE 计算图，
    在 `ggml_cpu` 与 `ggml_vulkan` 上逐卷积运行，在 `cpu` 上以托管代码运行，im2col 上限固定（设备卷积超过 1 GiB
    时按条带拆分，整 VAE 计算图的临时缓冲为 2 GiB）；Qwen3-VL-8B 文本编码器在所有 GGML 后端上运行融合主干
    计算图，在 `cpu` 上通过 8 位整数 GEMM 计算投影（packed F32 GEMM 与旧的激活预缩放均已删除）；它的视觉编码器
    在 `ggml_cuda` 上走融合路径，在其他后端上走逐块路径。运行的 `[diffusion]` 日志行仍报告每个阶段的秒数。
- **原生库须与托管代码一起重新构建。** 托管代码不再探测旧版 `GgmlOps` 缺少的导出，若干原生入口也已合并：
  `TSGgml_Dsv4LoadModel` 现在直接接收 DSpark 草稿器路径与 routed-MoE 张量并行度（`Dsv4LoadModelDspark` /
  `Dsv4LoadModelParallel` 两个变体已删除），`TSGgml_Qwen4ExpTokenSpan` 取代了它的 `Ex` / `Qsa` 变体。`TSGgml_Dsv4Reset` 已删除（`TSGgml_Dsv4ResetChecked` 会报告槽位拒绝的重置），owner-0 的
  `TSGgml_Qwen35ModelVerify`、`TSGgml_Qwen35CommitStateSnapshot`、`TSGgml_Qwen35FetchStateSnapshot` 与
  `TSGgml_Qwen35DrainDeviceState` 导出也已删除（保留其 `*Owned` 形式）。用更早版本构建的
  `GgmlOps` 加载模型时会以缺少入口点的错误失败。（`TSGgml_Dsv4*` 导出后来已随 DeepSeek V4.1 的原生引擎在 S11 阶段移除。）
- **Qwen 3.5 / 3.6：解码途中被并入批处理的请求保留其递归状态。** 某个请求在单独解码时有第二个请求到来，它会转入批量
  解码，但此前丢失了最后一个单独解码步的递归状态，导致该回复余下部分与单独解码相比偏离 1.4-2.8 的最大 |Δlogit|
  （Qwen3.5-9B，Metal）：文字通顺，token 却不同。现在这类回复与单独解码该请求的结果一致。
- **服务器把所有选项错误都报告为配置错误。** 格式错误的 `--kv-cache-dtype`、`--spec-draft`、`--n-cpu-moe`、
  `--gpu-device` 或 `--prefill-chunk-size` 取值、不存在的 `--draft-model` 文件，或已删除的投机解码环境变量，
  此前会让服务器带着堆栈跟踪异常退出（退出码 134）。现在它只打印一行 `Configuration error:` 并以 1 退出，与 CLI 一致。
- **流式响应不再包含排队位置事件。** `queue_position` / `queue_pending` 片段已删除（空操作队列本来也不会发出它们）；
  `/api/queue/status` 报告引擎的实时负载。
- **不再提供 Ollama 已弃用的 `/api/embeddings`**（返回 404）。嵌入服务保留 OpenAI `/v1/embeddings` 与 Ollama
  `/api/embed`；后者接受 `input`（字符串或数组），而旧路由接受单个 `prompt`。

以下改动已包含在 `v2026.09.01` 中，从 `v3.4.0.0` 或更早版本升级时需要留意：

- **默认启用 Radix 前缀缓存。** 提示词复用改走引擎的 Radix（基数树）缓存；`--no-prefix-cache` /
  `TS_SCHED_PREFIX_CACHE=0` 关闭复用。之前的块哈希共享已被移除（见上文）。
- **Qwen 3.5/3.6：图片之后的输出会改变。** 图片之后的 token 现在在 Qwen-VL 压缩后的 M-RoPE 位置上
  生成（KV 下标加上按序列保存的 rope 偏移，与 HF、SGLang 一致），而不是在绝对 KV 下标上，因此对图片
  提示的回复与之前的构建不同，并与正确实现一致。图片之后的后续回合重新复用缓存（Metal 上复用 98%
  的提示，首 token 0.13 s，而不是约 1.1 s）。已保存的 Qwen 3.5 共享前缀检查点文件升级到格式版本 2；
  版本 1 的文件会被忽略并给出警告，然后重新写入。原生库必须与托管代码一起重新构建。详见
  [Qwen 3.5 模型卡](models/qwen35_zh-cn.md#图片之后的位置m-rope-偏移delta)。

<a id="tensoragent-与-ios"></a>

### TensorAgent：移动端与桌面端

TensorAgent 是使用 .NET MAUI 构建的 iOS/iPadOS、macOS 与 Windows 应用，在设备本地运行 TensorSharp 引擎。它把原生 GGML 作为 iOS `.xcframework` 链接进来，在真机上使用 `ggml_metal`，并与 CLI、服务端共享与宿主无关的聊天流水线（`TensorSharp.Chat`）。Apple 目标（iOS 应用与 Mac 应用）通过 `TensorSharpAppleTargets=true` 启用；它不是独立的数值后端，也不是远程推理服务。

应用包含本地模型下载、保存会话、附件、听写、Agent Skills、有界的进程内智能体工具，以及“Ask TensorAgent”共享扩展——它把其他应用共享过来的文本、链接、网页、图片、影片、音频、PDF 与文档变成一条尚未发送的聊天草稿。由于 iOS 不支持 ASP.NET Core runtime hosting，也不允许运行子进程，TensorAgent 使用进程内 loopback server，以及由运行时提供的 shell/Python/JavaScript 集成。它与桌面端共享的是 API 而不是页面：应用自带手机版 UI，绑定同一套 `WebUiChatService` 与 `SkillsService` 路由。

手机带来三条桌面端没有的约束，它们塑造了当前实现：

- **回答进行到一半时屏幕被切走。** 生成过程归宿主侧的管理器所有，而不属于 WebView——视图离开窗口后 WebKit 会挂起该页面。用户在应用内切换页面时这一轮继续生成；切换到其他应用时这一轮不会丢失，但 iOS 禁止后台 GPU 计算，因此应用不在前台时生成会暂停，回到前台后继续，页面重新挂接到这一轮。
- **否则每次启动的第一条消息都要为整段共享前缀买单。** 所有会话共享的那段提示词末尾的模型状态，会按模型持久化到磁盘（`IPrefixCheckpointStore` / `PrefixCheckpointFileStore`），并在准入阶段恢复，因此一次启动的首条消息只需付出恢复的代价，而不是完整预填充。
- **iOS jetsam 杀进程时既无栈也无消息。** `EngineMemoryPolicy` 按 jetsam 实际计费的口径来设定引擎的常驻占用——被 wire 住的文件页算在设备头上而不是进程头上——收到内存警告时则释放那些只为下一次请求提速的部分。

其他当前行为：

- **设备。** 支持 iPhone 与 iPad，仅 arm64，需要 iOS 17.0 或更高版本。应用采用单窗口的 UIKit scene 生命周期，由此修复了用 iOS 27 SDK 构建时的启动崩溃；已记录的真机运行是在 iOS 26.6.1 上。
- **投机解码默认开启**（与桌面宿主不同）：Gemma 4 E4B 与 12B 条目在草稿头已下载时使用草稿头，否则应用选择 n-gram 投机。修改该设置会从下一条回复起作用于正在运行的引擎；启动环境中设置的 `TS_SPEC` / `TS_SPEC_TYPE` 仍然优先。
- **子智能体有开关。** 设置 > Sandbox >“Sub-agents”开启时（默认开启，使用宿主默认上限），支持工具的对话会拿到委派工具；关闭后从下一条消息起不再声明这些工具与协调提示，效果与服务端的 `--no-multi-agent` 相同。手机页面不显示子智能体面板，也没有发布任何设备端实测数据。
- **桌面宿主。** 当 `TensorAgent.Core` 运行在 macOS、Linux 或 Windows 上时，`AgentExecutionMode.Auto` 以 OS 沙箱下的原生进程运行代码，而不是嵌入式解释器；设置了 `networkHosts` 允许列表时，它会拒绝需要联网的启动，因为进程沙箱无法强制执行该列表。
- **桌面应用。** 同一个项目还能构建 Mac 版（Mac Catalyst）与 Windows 版（WinUI，已于 2026-10-01 在 Windows x64 上完成有限的 Debug/Release 验证）的 TensorAgent。Mac 版随附桌面引擎库，以 Seatbelt 约束的原生进程运行模型编写的代码，使用引擎的桌面内存默认值，并在模型工作期间阻止 App Nap。在 M5 Pro 上以 Gemma 4 E2B 实测：其解码速度与运行在 CoreCLR 上的同一份宿主代码相差不到 3%，每一轮的首个 token 约晚 60 毫秒，因为 .NET 以 Mono 运行 Mac Catalyst 应用。
- **Windows 覆盖。** 2026-10-01 的 Debug/Release 检查使用 i7-11800H、32 GiB RAM、RTX 3080 Laptop GPU（16 GiB）与 .NET SDK 10.0.204，对应未修改的上游 ggml `353b63b439f27ab2cc19dac97ab1681ba6d2d084`。覆盖 WebView 上传、会话保存/恢复、取消、PowerShell、Python 产物，以及 CUDA 上 Gemma 4 12B QAT UD-Q4_K_XL 的合成图像问答。托管测试通过 895 项，明确跳过 177 项；跳过的场景不算通过。模型目录下载、原生对话框/摄像头、音频/视频生成、其他模型/后端与长时间运行尚未验证。详细检查与测量见[应用指南](../TensorAgent/README.md#on-windows)。
- **CI。** PR CI 通过 `InferenceWeb.Tests` 检查应用项目、Info.plist、entitlements、分享扩展和原生导出清单；它不运行 `TensorAgent.Tests`，也不构建 MAUI 应用。发布工作流负责桌面打包；独立的 `knowledge-pdf-portable.yml` 按需验证 Windows/Linux 托管 OCR。工作流存在不代表运行成功，缺失模型或设备的场景必须单独报告。

构建、模拟器、真机、打包与测试详见 [TensorAgent README](../TensorAgent/README.md)，上述三点的实测数据也在其中。

## 状态矩阵

各个方面的实际情况，包含 README 概要里略去的各架构例外。

| 范围 | 状态 |
|---|---|
| 个人知识库 | 本地原文件与带版本的来源；TensorAgent 文件/多级文件夹/聊天快照导入、预览与逐聊天选择；独立服务端显式启用 `/api/knowledge` 和请求范围。BM25、可选嵌入及有界模型排序；媒体/PDF/Office 提取有明确限制。见[指南](knowledge-system_zh-cn.md)。 |
| 生成中引导 | TensorAgent、独立浏览器聊天与交互式 CLI 的文本生成可接受新用户指令，保留部分回答后继续；不撤销已完成工具操作。见[使用指南](../USAGE_zh-cn.md)。 |
| 嵌入模型 | BERT/XLM-R 句向量与 EmbeddingGemma 2 文本/代码和可选媒体投影器；EmbeddingGemma 2 为 8192 token，768/512/256/128 维。六条直接/原生 CPU/MLX/CUDA 路径，独立 `--embeddings` 服务与 OpenAI/Ollama API。数值/性能限制见[指南](embeddings_zh-cn.md)。 |
| 模型家族 | [模型矩阵](supported_models_zh-cn.md)列出检查点、输入类型、思考、工具和投机解码能力。[模型卡](models/README_zh-cn.md)涵盖文本与视觉、DiffusionGemma、图像与视频生成、Whisper、Kokoro 和 ACE-Step。DeepSeek V4.1 使用 `deepseek41`，旧的 `deepseek4` 加载器已移除。 |
| 推理宿主 | CLI、交互式 REPL、ASP.NET Core Web UI 和 [HTTP API](../TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md)，包括 Ollama、OpenAI Chat Completions 与 Responses、Anthropic Messages，以及基于 DiffusionGemma 的 [Jev 决策](models/jev_zh-cn.md)。 |
| TensorAgent 应用 | TensorAgent 支持 iOS/iPadOS，同一个项目还能构建 Mac 版（Mac Catalyst：桌面引擎库、Seatbelt 约束的进程，已实测）与 Windows 版（Windows x64 上有限的 Debug/Release 聊天、合成图像与工具检查；图像/音频/视频生成尚未验证）。在手机上它将 GGML 作为 iOS `.xcframework` 链接，并在真机上使用 `ggml_metal`。它共享与宿主无关的聊天流水线（`TensorSharp.Chat`），但通过进程内 loopback 宿主提供自己的手机版页面——iOS 既没有 ASP.NET Core 运行时包，也不能启动子进程。它支持 iPhone 与 iPad（arm64，iOS 17.0 或更高版本）。应用离开屏幕后这一轮不会丢失（应用不在前台时生成暂停，回到前台后继续）；投机解码与子智能体委派默认开启；共享提示词前缀的 checkpoint 会按模型持久化，使每次启动的第一条消息只需一次恢复而不必完整预填充（在 iPhone 17 Pro Max 上以 Qwen3.5 9B 实测：原本 54 秒的冷启动首条消息，变成 1.2 秒预热加约 0.6 秒的首条消息）；引擎的内存策略也按 iOS jetsam 实际计费的口径来设定。详见 [TensorAgent](../TensorAgent/README.md)。 |
| 后端 | 纯 C# CPU、Direct CUDA/cuBLAS（`cuda`）、MLX Metal（`mlx`）、GGML CPU、GGML Metal、GGML CUDA、GGML Vulkan。DeepSeek V4.1 在每个后端上运行于共享解码运行时；完整权重测试覆盖部分 `ggml_cuda` 和 `ggml_vulkan` 配置。`ggml_cpu` 与 `cpu` 是正确性与可移植性通道，而非服务通道。Wan 可运行于各 GGML 后端以及 Direct `cuda` / 纯 C# `cpu`，不支持 MLX。MiniMax-H3 有六条原生/直接 CPU、CUDA、MLX 路径。LTX 将 `ggml_cuda` / `cuda` 映射到自有 CUDA，`ggml_metal` / `mlx` 映射到 MLX，`ggml_cpu` / `cpu` 映射到 Direct CPU，拒绝 Vulkan；多 GPU 仅为 `cuda` 上去噪器的 `--layer-split N` 整块阶段或 `--tp N` 张量并行切分。Qwen-Image-2.1 支持 GGML 后端及完整的纯 C# `cpu` 流水线（单进程，不支持张量并行），Bonsai2 需要单设备 GGML 后端。Qwen 3.8 Flash Next 会直接拒绝 `mlx`，并指明改用 `ggml_metal`。GLM-5.3-Flash 在每个后端（包括 `mlx`，仅合成夹具覆盖）上运行于共享解码运行时，包括多节点 `ggml_cuda`；GLM-5.2 与 GLM-5.3 仍使用原生执行器与托管逐算子路径。Muse Spark 的原生整模型执行器是 `ggml_cuda` / `ggml_vulkan` 上的默认路径，完整模型测量仅在 CUDA 上完成；它的 `--tp N` 在 `ggml_cuda` 上走原生执行器，在 `ggml_vulkan` 上走逐算子路径，`TS_MUSE_SPARK_NATIVE=0` 选择逐算子路径，它的按层切分与 `--tp N` 需要 `ggml_cuda` / `ggml_vulkan`。 |
| 发布构建与 CI | 打标签的发布构建 Windows x64（CPU/CUDA）、Linux x64（CPU/CUDA）与 macOS arm64 的自包含 CLI/服务端归档，并打包 TensorAgent Mac（DMG/PKG/ZIP）和 Windows x64 CPU/CUDA（MSI/ZIP）。实验性 `linux-arm64-cuda13-GB10` 归档在无 GPU 的托管 ARM64 runner 中构建；历史 GB10 真机数据不验证当前代码（[构建说明](../DEVELOPMENT_zh-cn.md#gb10--dgx-spark-构建容器实验性)）。PR CI 运行 `InferenceWeb.Tests` CPU 测试、GB10 容器门禁及自托管 CUDA 的引擎对比冒烟；不运行 `TensorAgent.Tests` 或构建 MAUI 应用。独立的按需工作流检查 Windows/Linux 托管 PDF OCR。NuGet 包列表见 `eng/verify-packages.ps1`，当前打包源码包含 `TensorSharp.Knowledge`。配置了工作流不等于其已成功运行；资源和包取决于具体标签。 |
| 多模态 | 按[输入能力表](models/README_zh-cn.md)选择匹配的投影器。Gemma 4 和 LFM3-Omni 支持图像、视频和音频。Sophon-Realtime 支持语音输入，v2 29B 还支持图像；它和 LFM3-Omni 都能说出回复，并进行实时对话。Muse-Glimmer 1.5 在 1.0 的图像输入基础上增加了带时间信息的视频帧。公开的 Nemotron Omni 投影器缺少 Parakeet 音频塔。DiffusionGemma 可输入图像，拒绝音频与 `video_url`。[Qwen-Image](models/qwenimage21_zh-cn.md) 和 [MiniMax-H3-Image](models/minimax-h3-image_zh-cn.md) 支持生成和编辑图像。[LTX 2.5](models/ltx-2.5_zh-cn.md) 与 [MiniMax-H3](models/minimax-h3_zh-cn.md) 生成视频时分别生成 48 和 32 kHz 立体声音频。[Wan](models/wan_zh-cn.md) 生成无声视频。 |
| 连续批处理 | vLLM 风格分页 KV 缓存、默认启用的 Radix（基数树）前缀缓存（`--no-prefix-cache` / `TS_SCHED_PREFIX_CACHE=0` 关闭全部复用；`--spec` 不会关闭它），覆盖 Qwen 3.5-family、Gemma 4、GLM 5.x、Qwen 3.8 Flash Next、DeepSeek V4.1、GPT OSS、Mistral 3、Hunyuan Dense、Muse-Glimmer、Muse Spark 与 Nemotron-H，但不包括 DiffusionGemma 与媒体生成模型；共享前缀 checkpoint（所有会话共享的那段提示词末尾的状态会被克隆进每个新会话，因此新会话只需重新 prefill 自己的那条消息；适用于 GGML 上的 Gemma 4、Qwen 3.5/3.6、Qwen 3.8 Flash Next 与 Muse Spark，宿主还可通过 `IPrefixCheckpointStore` 让 Gemma 4 或 Qwen 3.5-family 的 checkpoint 跨进程重启存活）、迭代级调度器（默认启用，`--no-continuous-batching` 关闭）。分页池常驻主机内存，因此它买到的是内存效率与前缀复用，而不是随并发增长的吞吐。GLM-5.2 与 GLM-5.3（`glm-dsa`）在同一引擎上通过自己原生的 per-sequence slot 提供服务——压缩后的 MLA 每 token 只有一行缓存，没有可分页的布局——其批处理融合解码默认启用（设置 `TS_BATCHED_FUSED_DECODE=0` 可切回串行融合 decode；4 路并发下总吞吐 1.81 倍）。共享运行时上的 GLM-5.3-Flash 使用运行时的逐请求 slot（任意批宽的批量解码）与提示末尾检查点。Qwen 3.8 Flash Next 出于同样的原因使用逐序列状态持有者——它的 GatedDeltaNet、PLE 与索引器状态同样没有可分页的布局。Muse Spark 的原生执行器同样基于按序列的 F16 KV slot 提供服务：decode 在这些 slot 之间批处理，同时到达的新文本提示在一张图中 prefill，完成的 slot 会移交给延续该会话的请求。 |
| 投机解码 | CLI 和服务端可用 `--spec` 启用模型保留的内嵌草稿头，`--draft-model` 加载匹配的伴随文件并开启投机，或在支持的模型上使用 `--spec --spec-type ngram` 查询上下文。预设可包含这些选项。Gemma 4 与 Flash Next 使用独立草稿头，Muse-Glimmer 1.0 / 1.5 分别使用 DFlash / DFlash 2，DeepSeek V4.1 使用 DSpark。Muse-Glimmer 已加载 DFlash 且单卡 `ggml_cuda` 或 `cuda` 上只有一个纯文本请求时，可用重复文本起草。详见[模型适用范围](supported_models_zh-cn.md)和[验证机制](speculative_decoding.md)。速度与 token 一致性取决于任务和数值计算路径。 |
| 张量并行与按层切分 | `--tp N` 在层内切分张量，`--layer-split N` 将整层放在不同设备上。部分架构可混用两者。支持跨节点的组合可添加 `--tp-node-id` 和 `--tp-peers`。DeepSeek V4.1、GLM-5.3-Flash 与 Flash Next 支持多节点 `ggml_cuda`，各自的切分与投机限制不同。Qwen、Mistral 等架构的支持范围见[多节点指南](multi-node-inference.md)，本地放置实测见 [Muse Spark 对比](perf/muse-spark-vs-llama-cpp.md)。 |
| Agent Skills | 17 个内置包，iOS 静态允许 15 个。原生 `find-skills` 搜索/检查/安装需要联网与同请求固定提交检查，安装还需可写注册目录；市场真实模型样本完整任务 3/4 通过，不是通用兼容证明。见[指南](agent_skills.md)。技能目录来自 `--skills-dir` / `TS_SKILLS_DIR`；两者都未设置时，来自从工作目录向上直到 Git 根目录之间所有已存在的 `.agents/skills` 目录（由近及远），然后是二进制旁的 `skills` 目录。服务端上该目录同时是 `POST /api/skills` 的运行期安装目录：它总是最先扫描（排在 `.agents/skills` 根目录之前，即使指定了 `--skills-dir` / `TS_SKILLS_DIR` 也会保留），同名技能以它为准；CLI 没有安装目录。在 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama`（Ollama）与 `/api/chat`（Web UI）上用 `"skills": [...]` 按请求选中，CLI 上用 `--skill`。支持完整工具闭环的家族（包括 Qwen 3.8 Flash Next，`qwen4exp`）只接收元数据，并通过进程内应答的 `skills_list` / `skills_read` 激活说明；调用方自己的工具仍照常回传。脚本执行（`skills_run`）默认关闭，需传入 `--skills-allow-exec`；`.sh` 脚本用 `bash` 运行。Mistral 3 以及没有可解析工具协议的家族改为内联选中技能正文，且不提供技能 / 代码工具。Playwright 浏览器技能（`TensorAgent/skills/playwright`）通过 `skills_run` 驱动浏览器，而不是屏幕或鼠标工具；它需要 Node.js/npm（宿主已安装的，或在开启联网后由智能体装进会话的 `$HOME/.local/bin`），并显式打开脚本、联网与装包开关，macOS arm64 上有模型驱动的流程验证，另有 Windows 原生运行时的合成登录/会话和有窗口浏览器检查；Windows 检查不构成模型驱动任务完成的验证；TensorAgent 的 iOS 应用包不包含它，因为在 iOS 上无法运行（[指南](playwright_agent.md)）。 |
| 智能体代码工作 | 可选的 `--code-exec` 在同一个有界“模型→工具”循环里提供 `read_file`、原子 `apply_patch`（修改已有文件一律用它）、用于新建文件的 `write_file`（遇到已存在的路径会拒绝，除非模型传入未声明的 `overwrite: true`）与 `shell`。Web UI / CLI 聊天保留会话工作区；要求技能（只有这样才会得到代码工具）的 OpenAI、Anthropic 或 Ollama 请求只在内部修复轮次间保留一个私有工作区，响应后删除。生成文件可作为产物下载。“模型→工具”循环在进程内由同一个已加载模型驱动，而在 CLI 与服务端上，shell 命令与技能脚本以子进程运行（隔离方式见“沙箱与权限”一行）；子智能体（见下一行）是唯一的委派方式，也没有逐命令审批工作流。 |
| 子智能体 | 在 Web UI 的 `/api/chat` 上，以及 TensorAgent 中（设置里有“Sub-agents”开关，默认开启；手机页面不显示子智能体面板），默认提供有界、由模型决定的委派；`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama` 上的请求发送 `"multi_agent": true` 时提供；CLI 没有子智能体。凡是会渲染工具声明且有工具解析器的家族都可使用——Mistral 3、Hunyuan Dense 与 DiffusionGemma 除外——不设模型规模门槛。子智能体运行在同一个已加载模型上，默认只读（`explorer` 与 `reviewer` 始终只读；`worker` 只有在传入 `--agents-allow-worker-tools` 时才获得父智能体的可写工具）；同一请求树内的宿主工具调用逐个执行；每个子智能体复制而非共享 KV 状态，并从父智能体已设置检查点的共享前缀恢复。用 `--no-multi-agent`、`TS_NO_MULTI_AGENT` 或 Web UI 请求中的 `"multi_agent": false` 关闭，用 `--agents-max-*` / `--agents-timeout` 设定上限。尚未发布任何延迟、质量或委派率的实测数据。[指南](multi_agent.md)。 |
| 沙箱与权限 | 代码执行和技能脚本默认关闭。macOS 使用 Seatbelt，Linux 需要 `bwrap` 0.12.0+；`required` 模式在无法隔离时拒绝运行。Windows 代码执行必须显式传入 `--code-exec-unconfined`，Windows 技能脚本则需以 `--skills-sandbox preferred` 明确接受仅 job-object 的限制。技能脚本联网、代码联网与宿主代办装包是三个独立开关。 |
| 服务端模型范围 | 每个进程显式选择一个模型。`--model` 可指定 GGUF 或受支持的本地 [Qwen4 Safetensors 快照](models/qwen4_zh-cn.md)。按需使用 `--mmproj` 指定多模态投影器。[嵌入服务](embeddings_zh-cn.md)使用独立进程。 |
| 可观测性 | 每轮日志、队列状态和 KV 缓存复用指标。CLI 和服务端可选用 [OpenTelemetry](../examples/opentelemetry/README.md) 导出追踪、指标和日志。导出提示词与输出内容需要单独启用。 |

## 让它跑得更快

简要顺序如下：

1. Wan 选择 step-distilled checkpoint。八步 Qwen-Image 生成使用显式声明的 [Turbo 变体](models/qwenimage21_zh-cn.md)。基础 Qwen-Image-2.1 出草图时用 `--width 1024 --height 1024` 或 `--diffusion-steps 25`，或使用 `config/lora/` 中的步数蒸馏 LoRA 插件（4–8 步）。
2. 后端匹配硬件：NVIDIA 用 `ggml_cuda`，Apple Silicon 和 iOS 用 `ggml_metal`，原生 CPU 用 `ggml_cpu`。
3. 调高级开关前先降低分辨率或帧数。MiniMax-H3 必须 `--cfg 1.0`，默认 20 步；减少基础步数是质量与速度权衡，并非蒸馏配方。想在 FL2VA 上只跑 8 或 4 步，请加上 LightX2V [Turbo 插件](models/minimax-h3_zh-cn.md#turbo-插件)（`--lora config/lora/minimax-h3-fl2v-turbo-8step.json`），它把步数固定为其配方。LTX 保持固定两阶段步数；降低输出尺寸也会降低首阶段尺寸，可能损害人脸/手部细节。
4. 文本任务只有在模型和负载适合时，再尝试投机解码、CPU MoE offload 或 `--tp N`。

当前发布的测量数据与限制条件见[性能数据](benchmarks_zh-cn.md)。实现细节见[ggml_metal 技术记录](perf/metal-vs-llama-cpp.md)、[模型卡片](models/README_zh-cn.md)、[功能说明](../FEATURES_zh-cn.md)和[环境变量功能矩阵](env_var_feature_matrix_zh-cn.md)。

## 详细内容

- [快速开始](../README_zh-cn.md#快速开始)——首次运行与后端选择。
- [计算后端](../USAGE_zh-cn.md#计算后端)——能力、构建要求与回退。
- [Agent Skills 与智能体工作](agent_skills.md)——技能、工具、工作区与安全。
- [子智能体](multi_agent.md)——委派工具、角色、限额与 KV 前缀共享。
- [个人知识库](knowledge-system_zh-cn.md) — 集合、聊天导入、提取范围、引用、HTTP API 与验证限制。
- [TensorAgent](../TensorAgent/README.md)——移动/桌面应用架构、模型、语言与验证。
- [开发指南](../DEVELOPMENT_zh-cn.md)——项目分层与原生库构建。
