# 功能特性
[English](FEATURES.md) | [中文](FEATURES_zh-cn.md)

> [TensorSharp](README_zh-cn.md) 文档的一部分。


- **嵌入** —— [EmbeddingGemma 2](docs/embeddings_zh-cn.md)：768 维（MRL：512/256/128）、8192 token 输入窗口，支持文本 / 代码及带投影器的图像 / 音频 / 视频输入。后端为 `cpu`、`mlx`、`cuda`、`ggml_cpu`、`ggml_metal`、`ggml_cuda`，不支持 Vulkan。BERT / XLM-R 编码器包括 Snowflake Arctic Embed L v2.0 与 all-MiniLM-L6-v2，可使用托管 CPU 或原生 GGML CPU / Metal / CUDA。兼容 OpenAI / Ollama 的嵌入 API 与本地知识检索共用这些编码器；实测覆盖随模型与后端而异。
- **个人知识库** —— 可复用的本地文档、数据集和媒体集合；TensorAgent 支持目录与已保存聊天导入、每聊天显式选择、BM25 / 可选 GGUF 语义搜索、有界模型重排、引用预览和完整数据集智能体工具。PDF 文本与本地 OCR 不需要聊天模型；图像 / 音频 / 视频提取需要兼容模型或伴随服务，并显示部分覆盖状态。→ [个人知识库](#个人知识库)
- **生成中追加指令** —— CLI、服务端 Web UI 和 TensorAgent 在推理或回答时都可提交指导。当前生成停止并完成清理后，下一回答使用对话、已有部分输出与新指令。重定向的 CLI 输入仍按顺序执行；仍可用 Stop / Ctrl+C 单独停止。→ [使用方法](USAGE_zh-cn.md)
- **多架构支持** —— DeepSeek V4 Flash、DeepSeek V4.1 Flash（`deepseek41`，服务后端为 `ggml_cuda`；`cpu` 是 100% 纯 C# 的 `DeepSeek4CpuExecutor`，不用 ggml、也没有任何原生依赖，它与 `cuda`、`ggml_cpu` 都是正确性与可移植性路径，而非服务路径）、GLM 5.x（GLM-5.2 与 GLM-5.3 同为 `glm-dsa`，GLM-5.3-Flash 为 `glm5next`）、Gemma 4、DiffusionGemma、Qwen 3.5/3.6-family、[Qwen4-35B-A3B](docs/models/qwen4_zh-cn.md) 与 Qwen 3.8 Flash Next（均为 `qwen4exp`）、Bonsai2 27B（`qwen35`）、GPT OSS、Nemotron-H、Mistral 3、Hunyuan Dense（`hunyuan-dense`）、Muse-Glimmer、Muse Spark（`muse-spark`，816B-A42B MoE，由原生整模型执行器跨多张 GPU 与主机运行）、MiniMax-M3.1-Flash（`minimax-m3`，每层都是 MiniMax 稀疏注意力的 428B-A23B MoE，由原生整模型执行器在 `ggml_cuda` 上跨多张 GPU 运行）、Qwen-Image-2.1（文生图与图像编辑）、LTX 2.5 Distilled（视频 + 48 kHz 立体声音频）、MiniMax-H3（视频 + 原生 32 kHz 立体声音频），以及 Wan 2.1/2.2（仅视频）
- **Qwen4** —— Qwen4-35B-A3B 使用现有 `Qwen4ExpRuntimeModel`，其 256 专家 / top-8、40 层、超连接、PLE 与 GDN/QSA 参数均从 GGUF 元数据读取；它与 512 专家的 Qwen3.8 Flash Next 预览模型不同。该运行时也可直接加载本地 Hugging Face BF16 或 ModelOpt NVFP4 Safetensors 快照。Unsloth `UD-Q4_K_XL` GGUF 内嵌 NextN/MTP，使用 `--spec` 启用，无需单独的草稿文件。已核对 GGUF 头与内嵌草稿头加载分支；本次文档更新未独立重跑完整推理、MTP、媒体、多 GPU 或百万 token 上下文验证。[Metal 预设](config/qwen4-35b-a3b.json)、[CUDA 预设](config/qwen4-35b-a3b-cuda.json)与[智能体预设](config/agent-qwen4-35b-a3b.json)固定了模型文件；运行示例与已记录覆盖见 [Qwen4 模型卡片](docs/models/qwen4_zh-cn.md)。
- **多模态推理** —— 图像、视频和音频输入（Gemma 4）；图像与 `video_url` 视频输入（Qwen 3.8 Flash Next：有序帧对配 Qwen-VL 时间轴 M-RoPE 坐标；以及 DeepSeek V4.1）；图像输入（Qwen 3.5/3.6-family / GLM-5.3-Flash / Mistral 3 / Muse-Glimmer / Muse Spark / MiniMax-M3.1 / Nemotron-H Omni，各自通过自己的 `mmproj` 视觉塔；MiniMax-M3.1 的视觉塔需从 Hugging Face 发布版转换，它还以抽样图像帧接收 `video_url` 视频；GLM-5.2 与 GLM-5.3 同为 `glm-dsa`，均仅文本）；以及 DiffusionGemma 的图像输入——使用 Gemma 4 的视觉塔，可从 mmproj GGUF 加载，也可直接读取上游的 `model-00011-of-00011.safetensors` 分片，因为已发布的 DiffusionGemma GGUF 都不带视觉塔（它没有视频路径：`video_url` 会被拒绝，Web UI 上传的视频只会以逐帧的独立图像送入）。音频输入由 Gemma 4 支持；Nemotron-H / Nemotron 3 Nano Omni 仅在加载了带 Parakeet 音频塔的配套 GGUF 时支持（没有公开 GGUF 提供它）；发给没有已加载音频塔的模型（DeepSeek V4.1、DiffusionGemma 与 MiniMax-M3.1 始终如此，Nemotron-H 只用公开文件时）的音频会经由同一张表（`AudioInputSupport.UnsupportedReasonFor`）以 HTTP 400 拒绝，绝不会被解码后静默丢弃。`--pdf` 与架构无关：原生数字 PDF 的文本层会被内联进任意模型的提示词，只有扫描件才回退为页面图像（此时需要视觉模型）。生成的媒体是另一条轴：Qwen-Image-2.1 输出图像，Wan 2.1/2.2 输出 H.264 MP4，LTX 2.5 与 MiniMax-H3 则分别联合生成 48 kHz / 32 kHz 立体声音频与视频；CLI 还保存旁挂 `.wav`，MP4 音轨封装取决于媒体导出器。
- **思维链 / 推理模式** —— 通过 `<think>` / `<|channel>thought` / `<|channel>analysis` / `to=self` / `<mm:think>` 标签输出结构化的思维链推理（Qwen 3.5/3.6-family、Qwen 3.8 Flash Next、Gemma 4、GPT OSS、Nemotron-H、Muse-Glimmer、Muse Spark、MiniMax-M3.1、DeepSeek V4、DeepSeek V4.1、GLM 5.x）
- **工具调用 / 函数调用** —— 模型可调用用户定义的工具；所有聊天 API（Ollama、OpenAI Chat Completions 与 Responses、Anthropic Messages、Web UI）均支持多轮工具调用对话
- **兼容 Anthropic 的 Messages API** —— `POST /v1/messages`（含 Anthropic 事件流）、`/v1/messages/count_tokens` 以及 Anthropic 形状的 `/v1/models`，让 `anthropic` SDK 可直接访问托管模型：文本、base64 图片、文本 / PDF 文档、带 `tool_choice` 的自定义工具、`thinking` 块、`stop_sequences` 与提示缓存用量。→ [兼容 Anthropic 的 API](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#3-兼容-anthropic-的-apiv1messages)
- **Agent Skills（智能体技能）** —— 面向模型的说明文件夹（`SKILL.md` + 脚本 / 参考文档 / 素材），只在任务需要时才加载。每次请求用 `"skills": ["pdf"]`（所有聊天 API）或 CLI 的 `--skill` 选中；其余内容由模型通过内置的 `skills_list` / `skills_read` 工具自取，而这些工具由 TensorSharp 在进程内应答，因此普通 OpenAI 客户端拿到的仍然只是一条写完的回复。既不传 `--skills-dir` 也未设置 `TS_SKILLS_DIR` 时，会搜索从工作目录向上直到 Git 根目录的每个 `.agents/skills` 目录，再加上二进制文件旁边的 `skills` 目录（在服务端，它同时是上传目录，总是最先扫描，即使给出 `--skills-dir` 也会保留）。`TensorAgent/skills/playwright` 中的 Playwright 技能（桌面 CLI / 服务端构建已随附；仍需可用的 Node.js 与浏览器依赖）可在桌面宿主上通过技能脚本驱动真实浏览器（[浏览器技能（英文）](docs/playwright_agent.md)）。→ [Agent Skills（智能体技能）](#agent-skills智能体技能)
- **子智能体（自动委派）** —— 在服务端聊天路径（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama`、Web UI 的 `/api/chat`）与 TensorAgent 中，能调用工具的模型可以把请求中相互独立的部分交给有上限的子智能体（`spawn_agent`、`wait_agent`、`send_input`、`close_agent`、`list_agents`），再把它们的报告合成为一个答案。默认开启，是否委派由模型决定；子智能体默认只读，除非运维方让 `worker` 子智能体使用可修改的工具；`--no-multi-agent`、请求中的 `"multi_agent": false` 或 TensorAgent 的“Sub-agents”开关可关闭它。CLI 没有子智能体。该功能没有公布任何延迟或质量收益数据。→ [子智能体（Sub-agents）](#子智能体sub-agents)
- **代码执行** —— 启用 `--code-exec` 后，模型会在沙箱化的工作区里驱动一个真实的 shell：输入一行命令，读回退出码以及它打印的全部内容。Web / CLI 聊天在整个会话中保留同一个工作区；每个 OpenAI / Ollama 请求在自己的内部智能体轮次之间保留一个私有工作区，结束后删除，因此不同的 HTTP 请求仍然是无状态的，而“创建 → 运行 → 诊断 → 编辑 → 验证”可以作用在同一个文件上。开启代码执行时，技能脚本共享该工作区；只执行脚本时则使用逐次调用的临时目录。文件操作使用专用工具：`read_file` 带行号显示有界的当前字节，`write_file` 新建文件，`apply_patch` 以原子方式修改一个或多个已有文件，包括单行修改。`apply_patch` 还支持新建、重命名与删除文件。模型被要求先读取相关文件内容，并对每一处已有文件的修改都使用 `apply_patch`。当诊断指向一个有界的常规工作区源文件时，代码失败会返回该源码片段，并引导模型先修补最小的出错范围，再重新运行检查。带锚点的补丁会保留无关内容，无需重新输出整个文件。功能默认关闭，并且需要真实的操作系统沙箱（macOS 上的 `sandbox-exec`，Linux 上的 `bwrap` 0.12.0+）——没有沙箱时工具会拒绝运行，而不是在不受约束的环境中执行。生成的命令默认同样不能访问 Internet / IP 网络；`--code-exec-allow-network` / `TS_CODE_EXEC_ALLOW_NETWORK` 会显式授予不受限的宿主 IP 网络访问，但不会移除 macOS / Linux 的工作区写入与主目录读取边界（受文档所述的 macOS 共享临时目录例外约束）。这种访问包括局域网 / 回环服务与 IP 监听套接字，也可能暴露宿主上其他可读的数据。Linux 还会用 PID 命名空间约束所有子孙进程。在 macOS 上，子进程继承 Seatbelt，普通进程组会被终止，但刻意脱离的子进程可能比请求活得更久；每个结果都会报告这一缺口。macOS 会拒绝常见的 `/private/tmp/com.apple.launchd*` 路径套接字，同时允许运行时所需的 Mach 查找以及 DNS 所需的那一个 mDNSResponder 路径套接字，Linux 会隐藏常见的 `/run` 端点，但本地 Unix IPC 并不是完整的隔离边界：macOS 为兼容性保留了共享临时目录中的 Unix IPC，而 Linux 的宿主网络命名空间可能暴露抽象套接字以及 `/run` 之外的路径套接字。该开关与 `--skills-allow-network` 相互独立。在这种不受限模式下，宿主代办装包的包 / 域名白名单无法约束直接下载。Windows 仍然需要显式传入 `--code-exec-unconfined` 这一逃生开关。→ [完整安全与工作区说明（英文）](docs/agent_skills.md)
- **量化模型支持** —— 加载 Q4_K_M、Q8_0、F16、MXFP4、`Q1_0`（GGML 张量类型 41：每块一个 F16 scale 加 128 个 1 bit 符号位，即每权重 1.125 bit）、Bonsai2 发布方自定义的 `PQ2_0`（142）与 `PTQ1_0`（143）类型（加载时无损转码为 GGML `Q2_0`，需要单设备 GGML 后端，见 [Bonsai2 卡片](docs/models/bonsai2_zh-cn.md)）等量化格式的 GGUF 文件；执行原生量化矩阵乘法（matmul），无需反量化到 FP32，并且纯 C# CPU 后端在加载大型 GGUF 时也会保持量化权重压缩状态
- **GPU 加速** —— 通过 GGML 支持 Apple Metal（macOS）、GGML CUDA（Windows/Linux + NVIDIA）和 GGML Vulkan（Windows/Linux + AMD/Intel/NVIDIA），并提供 Direct CUDA/cuBLAS 后端（含 PTX 内核与未覆盖算子的 CPU 回退），以及面向 Apple Silicon 的 MLX 后端（mlx-c / Metal）
- **优化后的纯 C# CPU 后端** —— 为 GEMM、RMSNorm、RoPE、softmax、融合激活等推理热点路径提供托管快速路径和 SIMD 内核；托管矩阵乘法现在跑在一个常驻的“先自旋后挂起”工作线程池上，而不是每次矩阵乘都开一次 `Parallel.For`——在 122 核主机上 prefill 约 +15%、decode 约 2.8×。→ [纯 C# CPU 后端](#纯-c-cpu-后端)
- **连续批处理 & 分页 KV 缓存** —— vLLM 风格的分页 KV 块池，跨请求复用提示词前缀的 **Radix 树前缀缓存**，迭代级调度器（可在批内动态加入/抢占序列），原生融合分页注意力内核（`TSGgml_PagedAttentionForward`，在 Metal/CUDA/Vulkan 上驱动 `ggml_flash_attn_ext`）。该引擎在 `TensorSharp.Server`、`TensorSharp.Cli` 生成路径与 TensorAgent 中默认运行；`--no-continuous-batching` 只关闭批处理前向——引擎仍然负责调度请求，但每个序列都改走按序列的 KV-swap 路径。Radix 前缀缓存覆盖 Qwen 3.5/3.6-family、Gemma 4、GLM 5.x、Qwen 3.8 Flash Next、DeepSeek V4/V4.1、GPT OSS、Mistral 3、Hunyuan Dense、Muse-Glimmer 与 Nemotron-H——不含 DiffusionGemma 与图像 / 视频模型；`--no-prefix-cache`（或 `TS_SCHED_PREFIX_CACHE=0`）会关闭全部前缀复用、宿主启动时的预热以及服务端的 checkpoint 持久化，而 `--spec` 不再会关闭它。缓存的前缀只帮得上在它仍然驻留时到达的请求，因此还配有**共享前缀 checkpoint**：在 GGML 后端上的 Gemma 4 与 Qwen 3.5/3.6 上，以及在 Qwen 3.8 Flash Next 上，引擎会在每个会话都要以之开头的那段提示词——系统提示词、工具声明、选中的技能——末尾对完整模型状态做 checkpoint，并让每个新会话从它的副本开始，于是新会话只需重新 prefill 自己的那条消息（默认开启；`TS_PREFIX_CHECKPOINTS_MAX` 限制同时常驻的不同前缀数量，`0` 关闭）。宿主挂上 `IPrefixCheckpointStore` 就能让它活得比进程更久——执行器在准入阶段读取、在取 checkpoint 时写回，字节格式由模型家族自己拥有并校验——TensorAgent 正是靠这一点把每次启动的第一条消息从完整 prefill 变成一次恢复。服务端也是如此：它在启动时预热共享前缀，并在二进制文件旁边的 `prefix-cache/<model>/` 下为每个模型最多保留两个 checkpoint 文件（`TENSORSHARP_PREFIX_CACHE_DIR` 可移动根目录）；CLI 的 checkpoint 只保存在内存中。复用按会话隔离：另一个会话的状态（保留的终态、页面）只共享到公开的系统提示词加工具声明前缀为止；无状态的 OpenAI/Ollama 请求只有在其历史重现了本服务器生成的回合时才延续该会话；客户端自己编写或修改的 assistant 消息按其自身文本渲染，绝不会用另一个客户端生成的 token。媒体按内容（SHA-256）识别：重发的 base64 图片只存储一次、只编码一次，图片之前的文本仍可复用；图片之后的回合同样续接缓存，Qwen 3.5/3.6 也不例外（其 holder 与检查点保存 M-RoPE 位置偏移）。详见 [docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING_zh-cn.md)。要分清楚它买到了什么、没买到什么：分页 KV 缓存是**驻留主机内存**的，因此它提供的是准入控制与跨请求的前缀复用，而不是随并发数扩展的吞吐：无论有多少序列在飞，`BatchedPaged` 路线的总吞吐都在约 **69 tok/s** 处饱和，因为它写入的块池位于主机内存。（这个上限是在**分页**路径上测得的。GLM 5.x 另有一条默认启用的、非分页的批处理融合解码——见下面“批处理 / 并行推理”那一条——其报告值为 4 路并发下总解码吞吐 1.81 倍；那是另一套机制，并不能用来说明分页路径可以扩展。）GLM 5.x 是个例外：带权重吸收的 MLA（每层每 token 只占一行 576 宽的缓存）与 DSA lightning indexer 没有分页布局，因此那里的并发靠原生的按序列**槽位**来承载——每个请求拥有自己的 MLA 与索引器缓存以及自己的 `n_past`，绑定请求只是切换活跃槽位，不搬运任何 KV 字节。Qwen 3.8 Flash Next（`qwen4exp`）出于同样的原因是同样的形状——它的 GatedDeltaNet、PLE 与 QSA 索引器状态同样没有分页布局——因此靠按序列的**状态持有器**承载：每个在飞请求拥有自己的注意力 KV 与索引器缓存、GDN 卷积 + delta-net 状态以及 PLE 历史，原生内核把驻留设备的递归状态按持有器做键，因此切换请求只是一次引用交换；引擎则让各序列轮转跑各自捕获的融合 decode 图。它已结束的会话与共享前缀 checkpoint 由共享运行时的前缀缓存保留，占用槽位剩下的内存。DeepSeek V4.1 与 GLM 5.x 会为每个已结束会话的下一轮保留它的原生 slot（V4.1 预算 `TS_DSV41_RETAINED_CACHE_MB`，默认 2048；加载了 DSpark 草稿器时不保留），并且每个家族都为调度器可并行运行的每个请求保留一个终态（`TS_RETAINED_FUSED_CACHE_MAX`，默认取运行中请求上限）。
- **投机解码** —— 在共享的"起草—验证—回滚"运行时之上，架了一层可插拔的算法（`--spec-type`：`auto` / `draft-head` / `block` / `ngram`）；无权重的 `ngram` 投机器不需要草稿器，但需要能做投机的模型家族（Mistral 3 与 Hunyuan Dense 始终走普通 decode），训练出来的草稿头则加速单序列（无并发）decode。Qwen 3.6、Qwen 3.8 27B、GLM 5.2 与 GLM-5.3 将 NextN 块内嵌在主干 GGUF 中；Nemotron 3.5 用其 MTP 头起草（主干内的 NextN 块，或通过 `--draft-model` 加载的 MTP GGUF）；Gemma 4 通过 `--draft-model` 加载独立的 EAGLE 风格 `gemma4-assistant` 草稿 GGUF，其草稿层读取目标模型自身的 KV 缓存；Qwen 3.8 Flash Next 也以同样方式加载其共享 MTP 头。草稿每步最多提议 `--spec-draft` 个 token（草稿置信度 ≥ `--spec-pmin` 时保留），主干用一次批量前向完成验证；起草与验证均由该请求自己的采样器（含惩罚项）驱动，因此输出与标准 decode 完全一致。CLI 与服务端均通过 `--spec` 启用（默认关闭）。在 `TensorSharp.Cli` 上，它在所有单序列路径上生效——`--input`、`--multi-turn-jsonl` 与 `--interactive`。ggml 后端有融合的多 token 验证 / 草稿步内核，是明确收益；Direct `cuda` 后端运行完全驻留 GPU 的逐算子验证 / 草稿，同样有收益。在 CPU 与 MLX 后端上取决于模型家族：Gemma 4 在包括 `ggml_cpu` 在内的所有 GGML 后端上都会投机，但在纯 C# `cpu` 与 MLX 上不会；Qwen 3.5/3.6 不按后端设门槛，交由运行期成本调控器在实测更慢时暂停起草（其默认 8 token 窗口在 Qwen3.6-35B-A3B `ggml_cpu` 上实测 1.21×）。环境变量：`TS_SPEC_*`（通用）与 `TS_GMTP_*`（Gemma 4 调优）。
- **张量并行、按层切分与分布式推理** —— `--tp N` / `TENSORSHARP_TP_DEGREE=N` 仅选择张量并行：在每层内部把权重切分到 N 张本地 GPU。`--layer-split N` / `TENSORSHARP_LAYER_SPLIT_DEGREE=N` 为 Qwen 3.8 Flash Next、DeepSeek V4 / V4.1 与 GLM 5.x 选择整层放置。两种模式互斥，不支持的请求会在启动时失败，不会改变模式或静默回到单卡。按层切分仅限本地单节点，主要增加容量。支持分布式的张量并行架构可用 `--tp-node-id` / `--tp-peers` 跨节点；GLM、Qwen 3.8 Flash Next 与 Qwen-Image 的 TP 仍仅限本地。默认单设备。DeepSeek V4.1 的实验性 routed-MoE TP（`--tp N`）不实现注意力 TP 或跨节点执行。→ [多 GPU 模式](USAGE_zh-cn.md#张量并行与分布式推理)
- **批处理 / 并行推理** —— 已为 Mistral 3、Hunyuan Dense、Gemma 4、Qwen 3.5/3.6-family、Nemotron-H 默认启用 `IBatchedPagedModel.ForwardBatch`，能在一次前向传播中打包 N 个序列，使用 `slotMapping` 进行分页 K/V 写入，并通过原生内核做按序列注意力。`--no-continuous-batching`（`TS_SCHED_DISABLE_BATCHED=1`）会让所有模型都走按序列 KV-swap 路径。会话的下一轮会按页面的实际存放位置复用之前的页面：批处理步写入的页面从模型的分页数组读取，按序列路径捕获的页面从主机 slab 副本恢复。GLM 5.x 没有分页版 `ForwardBatch`；取而代之的是一条默认启用的批处理融合解码：一张图、每个序列一个 token，权重只读一次——4 路并发下总解码吞吐 1.81 倍。设置 `TS_BATCHED_FUSED_DECODE=0` 可切回串行融合 decode 以做 A/B 或隔离回归；批处理会改变 GEMM 形状，而 2-bit MoE 可能把这点差异放大成不同的专家选择。Gemma 4（密集、MoE 以及带 per-layer embedding 的 E2B/E4B）运行在共享解码运行时上，其批处理图步骤把并发序列打包进一张图——包括 per-layer embedding、共享 KV 层、已回绕的滑动窗口以及容量不同的缓存；数百个贪心 token 之后边际很小的 token 可能翻转，因为批处理改变了 GEMM 形状。GPT OSS 同样运行在共享解码运行时上：并发请求的 prompt 分块与 decode 行在所有后端上共用一张图，每个请求使用自己的 slot（K/V 常驻设备，每个滑动窗口层一个 768 单元的环），`--tp` 与 `--layer-split` 下同样如此；在一张 A40 上，服务端在 `ggml_cuda` 上 8 个并发请求的合计 decode 为 230.4 tok/s，已删除的旧模型为 151.0（[卡片](docs/models/gptoss_zh-cn.md)）。
- **兼容 Ollama 与 OpenAI API** —— 可作为现有工具链的即插即用替代端点
- **TensorAgent（iPhone、iPad、Mac 与 Windows）** —— 本地 .NET MAUI 应用，包含 iOS/iPadOS、Mac Catalyst 与 Windows WinUI 应用头，共用输入框、已保存对话及 TensorSharp 聊天 / 媒体管线。44 个按哈希固定的目录条目按可搜索家族分组，支持内存档位与下载过滤；扩展条目仍为实验性，其 RAM 档位是估计值，模型 / 设备验证有明确边界。Qwen-Image 2.1 支持绘制选区、十四款可选 LoRA，以及独立的 4 位 / 8 位 8 步 Turbo 检查点；LTX 2.5 Distilled 与 MiniMax-H3 生成带音频的视频，MiniMax-H3 的关键帧条目可选两个 Turbo 提速插件，扩展目录还包含 Wan。个人知识库、已保存聊天导入、来源预览和生成中追加指令共用聊天界面。iOS 使用 Metal（模拟器用 CPU）与进程内 shell、CPython、JavaScriptCore；Mac 代码工具运行受 Seatbelt 约束的本机进程，Windows 需要开启 **Run without a sandbox**。投机解码和子智能体各有设置开关。界面支持八种语言与持久化文本回合统计。Release Binaries 工作流打包 Mac / Windows 桌面版，历史发布可能没有这些资源；iPhone / iPad 使用源码构建。iOS 媒体生成及 Windows 图像 / 音频 / 视频生成仍未验证。→ [TensorAgent（英文）](TensorAgent/README.md)
- **可配置采样** —— temperature、top-k、top-p、min-p、重复/存在/频率惩罚、seed、停止序列
- **结构化输出** —— OpenAI `response_format` 中的 JSON schema 会被编译成语法，并通过语法约束解码强制执行：任何会破坏 schema 的 token 在采样前就被从分布中剔除，因此返回值天然结构合法，而不是事后修补。支持 `type`、`enum`、`const`、`properties`、`required`、`additionalProperties`、`items`、`prefixItems`、`min/maxItems`、`anyOf`、`oneOf`、`allOf`、`$ref`/`$defs`（含递归）、`min/maxLength`、`pattern`，以及 date/time/date-time/uuid 格式与整数 `minimum`/`maximum`。CFG 无法表达的关键字（`not`、`if`/`then`/`else`、`dependentSchemas`、`dependentRequired`、`multipleOf`、`patternProperties`）会在请求阶段直接拒绝。
- **聊天模板** —— 从 GGUF 元数据自动加载（Jinja2），并为不同架构提供硬编码回退模板
- **推理引擎** —— `InferenceEngine`（工作线程调度器 + 分页块池）是 `TensorSharp.Server` 中唯一的并发边界；`/api/queue/status` 报告它的实时负载。
- **批处理** —— 控制台应用支持 JSONL 输入，并内置用于测量 prefill / decode 吞吐的推理基准
- **流式输出** —— 按 token 输出（Web 通过 SSE，控制台通过 stdout），并支持中断/停止正在生成的请求
- **文本扩散生成** —— DiffusionGemma 使用 EntropyBound 迭代去噪采样器，而不是自回归 `Forward()`。CLI 提供 `--diffusion-steps`、`--diffusion-seed` 与 `--diffusion-blocks`；Web UI 使用整条消息 `replace` 事件展示实时去噪预览，并通过 `DiffusionBatchScheduler` 批处理并发扩散请求。图片附件（以及 CLI 的 `--image`）经由上文“多模态推理”中所述的视觉塔送入模型。服务端还用同一个 checkpoint 在 `POST /v1/systemone` 上应答 Jev 类型化决策请求：必填的 `state`（字符串、JSON 对象或数组）可附带最多 8 张内联图片（`images`）；每个类型化问题（`noul` 是 / 否、`choice`、`score`）占答案画布上的一个位置，标签概率在一次去噪步之后直接读出，而不是生成为文本；`jev-latest` / `jev-preview` 是已加载模型的别名，`TS_JEV_MAX_BODY_MB`、`TS_JEV_MAX_CANVAS` 与 `TS_JEV_MAX_PENDING` 分别限制请求体、画布与排队数。→ [Jev 决策推理](docs/models/jev_zh-cn.md)
- **图像生成与编辑（Qwen-Image-2.1）** —— 提示词生成图像，提示词加一张或多张参考图生成编辑后的图像。所加载的 `qwen_image` GGUF 是 Qwen-Image-2.1 扩散 Transformer——按张量识别，因此 Unsloth Q8_0 这类不带元数据的文件也能加载，而更早的 Qwen-Image 或 Qwen-Image-Edit（例如 2511）checkpoint 会在加载时被拒绝，退出码为 2；TensorSharp 在其旁解析伴随文件——专用 2.1 VAE、Qwen3-VL-8B 文本编码器，以及编辑时使用的 `mmproj` 视觉编码器——也可以用 `--qwen-image-vae` / `--qwen-image-vl` / `--qwen-image-mmproj` 指定。原生 RGBA 输入与 PNG 输出保留透明度。可选的 `--mask` 选择第一张参考图上的编辑区域，保留原始尺寸及所有未选中的已解码 RGBA 像素。支持灰度/alpha 选区、反转、向内羽化及带上下文的裁剪；Server Chat 与 TensorAgent 提供共用的绘制选区编辑器、原图对比和再次编辑控件。见[掩码编辑](docs/models/qwenimage21_zh-cn.md#用遮罩精确编辑局部区域)。省略设置时输出 2048×2048（纯 C# `cpu` 上为 1024×1024；编辑时取与第一张参考图宽高比一致、面积大致相同的尺寸），在官方 Qwen 指数动态偏移调度上运行 40 步 FlowMatch-Euler，CFG 1.0 即每步只做一次 Transformer 预测；`--width 1024 --height 1024` 或 `--diffusion-steps 25` 是更快的草图设置。该模型运行在 MiniMax-H3-Image 也使用的共享扩散运行时上：扩散 Transformer 被生成为计算图程序，在 `ggml_cpu` / `ggml_metal` / `ggml_cuda` / `ggml_vulkan` 上由 GGML 图执行器以常驻量化权重运行，在纯 C# `cpu` 上由托管张量执行器运行，并在各步之间保留编译好的执行计划。在本次迁移于 `ggml_cpu` 上做的端到端检查中（文生图、编辑、遮罩编辑、带负向提示词的 CFG 以及一个 LoRA），它的输出图像与已退役的原生整图流水线逐字节相同；它尚未在 Metal、CUDA 或 Vulkan 硬件上验证，下文的 GPU 数据都是用那张已退役的计算图测得的。前缀 KV 缓存（始终开启）在第一步保存文本与参考图的 K/V，之后每一步只计算目标图像；它保存注意力实际读取的类型，因此缓存步与不缓存时相同。使用已退役的计算图时，单参考图编辑每步约快一倍，双参考图约快两倍。在 `ggml_cuda` / `ggml_vulkan` 上，`--tp N` 把 Transformer 的注意力头与 MLP 列切分到同一台机器的多张 GPU，文本编码器、视觉编码器与 VAE 仍留在第一张 GPU 上（用已退役的计算图在两张 A40 上以 CUDA 测得每步快 1.34–1.57×；在 Vulkan 上每次归约都要经主机内存，反而比单卡慢）。LoRA 插件（`--lora`，可重复，配合 `--lora-scale` / `--lora-config`）在每个后端上以不合并的方式叠加在量化权重之上，并与前缀 KV 缓存及 `--tp` 兼容；支持 diffusers/PEFT、ComfyUI、kohya、DiffSynth、DoRA 与 VideoX-Fun PDD 文件，`config/lora/` 中的十四个现成 Qwen-Image-2.1 插件包括步数蒸馏适配器，其采样配方把一次运行缩短到 4–8 次 Transformer 前向。可从 C# 通过 `QwenImage21DiffusionModel.GenerateImage` / `QwenImage21DiffusionModel.EditImage` 驱动，从 CLI（`--prompt`、`--image`、`--cfg`、`--diffusion-steps`、`--diffusion-seed`、`--width` / `--height`）驱动，从带实时去噪预览的 Web UI 驱动，也可以通过 HTTP 的 `/api/image-generate` 与 `/api/image-edit`（各有 `/stream` 变体；没有 OpenAI `/v1/images/*` 路由）调用。在服务端，同时给出 `--width` 与 `--height` 即可为未指定尺寸的请求设置默认尺寸。8 步蒸馏版 Qwen-Image-2.1-Turbo 通过 `config/qwen-image-2.1-turbo.json` 运行，伴随文件相同：它不带元数据的 GGUF 用 `--qwen-image-variant turbo` 声明（否则文件名含单词 `turbo` 时按 Turbo 处理，并在加载时说明），随后按公布的 8 步调度、CFG 1 采样，拒绝其他步数与步数蒸馏插件；在 M5 Pro 上 1024×1024 的一张图约用基础模型 40 步时间的五分之一，与 stable-diffusion.cpp 的输出相比 PSNR 为 39–60 dB。→ [Qwen-Image-2.1 卡片](docs/models/qwenimage21_zh-cn.md)
- **两阶段音视频生成（LTX 2.5 Distilled）** —— 文本、首尾帧与带时间位置的图像关键帧可生成视频及 48 kHz 立体声音频。默认配方在半尺寸做八步 ancestral Euler，经 2 倍潜变量放大后再做三步完整尺寸精修，CFG 为 1。五个按哈希固定的文件共 44.76 GB，官方伴随文件需要获批 Hugging Face 访问权限。提供 CUDA、MLX 与直接 CPU 执行器，GGML 后端名映射到对应执行器。TensorAgent 的实验性档位为 48 GB，默认预览为 1024×1024×17、24 fps。可选 Ingredients IC-LoRA 提供身份参考；可选扩散视频解码器仅支持 MLX / CPU。不支持 Vulkan 与多 GPU。实测范围与性能边界见 [LTX 2.5 卡片](docs/models/ltx-2.5_zh-cn.md)。
- **音视频联合生成（MiniMax-H3）** —— 联合生成视频与 32 kHz 立体声音频。FL2VA 支持文本、首帧动画与首尾帧；Ref2VA 是用于身份图像及视频 / 音频参考的独立检查点。CFG 固定为 1，默认 20 步；两个可选的 LightX2V Turbo LoRA 插件让 FL2VA 按锁定的配方只跑 8 或 4 步（4 步配方为推断所得），Ref2VA 不接受插件。已实现原生 GGML CPU / Metal / CUDA 与直接 CPU / MLX / CUDA 路径。多 GPU 时，`--layer-split N`（`cuda`、`ggml_cuda`）把去噪器按整块分段运行，`--tp N`（`cuda`）切分其注意力头与 FFN 列；两者都只在模拟的主机设备上验证过，双 GPU 测试尚未运行。文本精修、音频 carrier drift 与最终缩放修正后，旧的 Metal 2.4× / 1.7× 数据已失效。最新同精度改动前后测试（640×384×22、20 步）中，完整进程时间在 Metal 降低 5.0%、MLX 降低 12.5%、直接 CUDA 降低 19.0%，原生 CUDA 无明显收益。这些小样本包含加载 / 导出，文件缓存状态未受控，不能据此声称普遍加速或跨引擎性能持平。在 1280×768×107 下，让长注意力走 ggml-metal 的 tensor-API 内核后，M5 Pro 上一次 20 步首尾帧运行从 11,553.8 秒降到 5,438.5 秒（2.12×）。组件 oracle、完整生成观察、精度设置和后端边界见 [MiniMax-H3 卡片](docs/models/minimax-h3_zh-cn.md)。
- **视频生成，仅视频（Wan 2.1 文生视频，Wan 2.2 文/图生视频）** —— 提示词（Wan 2.2 模型可再加一张首帧图片）生成 H.264 MP4 视频（无音轨）。所加载的 `wan` GGUF 是 Wan DiT —— 自动识别 Wan 2.1 T2V、Wan 2.2 TI2V-5B（48 通道 16×16×4 潜空间、24 fps）与 Wan 2.2 A14B（两个 14B 专家按时间步边界切换，第二个 GGUF 自动配对）；TensorSharp 在其旁解析伴随模型——UMT5-XXL 文本编码器 GGUF（提示词 → 512×4096 条件，精确的 unigram-Viterbi SentencePiece 分词）与对应的因果 3D 视频 VAE（`wan_2.1_vae.safetensors` / `Wan2.2_VAE.safetensors`）。FlowMatch CFG 去噪（UniPC 或 Euler）运行在共享扩散运行时上（`DiffusionVideoPipeline` 配合 `WanFamily`）：整个 DiT（带 3D RoPE + flash 注意力的自注意力、交叉注意力、AdaLN 时间调制——TI2V 图生视频为逐 token 时间步）每步是一个 `GraphProgram`，按形状重放——在 GGML 后端上是一张常驻权重的 ggml 图并做 CUDA 图捕获，在 `cuda` / `cpu` 上由直连内核执行张量执行器中的 DiT 区域；视频 VAE 在单个图内解码全部时序块（`TSGgml_WanVaeDecode`）——Metal 上卷积走 MPSGraph（736x544x81f 的一次解码从 159 秒降到 80 秒，1.99×，数值不变，PSNR 93.9 dB；`TS_WAN_VAE_MPS_CONV=0` 可恢复 ggml 的 im2col+GEMM 下降路径），其他后端走带状 im2col+GEMM；im2col 预算与分块阈值现在按设备可用显存推导，而不再固定按 16 GB 显卡的预算，因此大显存设备可整幅解码 720p 平面（565 秒 / 峰值 RSS 4.85 GB，对比分成两带的 655 秒 / 5.37 GB），小显存设备仍然分块。图生视频的首帧经因果 VAE 编码器单图编码（`TSGgml_WanVaeEncode`）。各阶段在进入下一阶段前释放各自 VRAM，因此 TI2V-5B 81 帧 480p 图生视频与两个 A14B Q4_K_M 专家均可在 16 GB GPU 上运行。除 MLX 外所有后端都能生成：GGML 路径（`ggml_cuda`、`ggml_metal`、`ggml_vulkan`、`ggml_cpu`）共用 GGML 图执行器以及文本编码器与 VAE 的整图内核，而 `--backend cuda` 与 `--backend cpu` 不依赖 ggml（DiT 走张量执行器，其余部分走 `WanDirectT5` / `WanDirectVae`：CUDA 上是走 TensorSharp MMQ/dp4a/cuBLAS 路由的常驻量化线性层与流式 online-softmax 注意力内核，CPU 上是并行 SIMD GEMM / 注意力，两者共用一个 channels-last 带状 im2col 因果视频 VAE）。**步数蒸馏检查点会按 DiT 文件名自动识别**（`Turbo`、`distill`、`Lightning`、`lightx2v`、`FastWan`、`-dmd`，或显式的 `…-4steps-…`），这是最大的提速手段：官方 50 步 × CFG 配方需要 100 次 DiT 前向，而 4 步蒸馏检查点只需 4 次，管线会自动切换到该步数并关闭引导（`--diffusion-steps` / `--cfg` 可覆盖）。在 M5 Pro、`ggml_metal`、Wan2.2-TI2V-5B Q8_0、1088×832×121f = 27 404 token 上实测：基础检查点 100 次前向、每次 120.2 秒，端到端约 3 小时 30 分；同一请求换成 Turbo 检查点只需 4 次前向，端到端 **17 分 30 秒**——只有 `--model` 路径不同。基础检查点上还可用 `--cfg-cache-stride 2` / `3` 复用引导方向，再快 1.30× / 1.43×。**LoRA 插件**（`--lora`，所有后端都不合并地应用；支持 ComfyUI、PEFT、kohya 与 diffusers 键名写法；支持偏置与归一化差值；A14B 可按专家适配）可在基础检查点上运行同样的蒸馏：`config/lora/wan-2.2-ti2v-5b-turbo.json` 以及 A14B 的 Lightning 插件对 `wan-2.2-i2v-a14b-lightning-high.json` / `-low.json`。数值已对照 diffusers 验证（DiT 余弦 > 0.995，VAE 编码器 > 0.999，解码器 59.9 dB / >35 dB PSNR）；让单次 27k token 自注意力快 2.02×（连同 VAE 的改动，每次 DiT 前向约 1.7×）的 F16 注意力键值，其 DiT 余弦与 F32 同为 0.999964。可从 C# 通过 `WanVideoModel.GenerateVideo(prompt, WanVideoParams)`、CLI（`--prompt`、`--image`、`--video-frames`、`--fps`、`--flow-shift`、`--negative-prompt`）、服务器 API（`/v1/videos/generations` 支持 base64 `image`，`/api/video-generate[/stream]` 支持 `imagePath`）以及 Web UI 聊天（输入提示词——附图即为图生视频——获得带实时进度的视频：逐次前向耗时、滚动更新的预计剩余时间与每 30 秒一次的心跳，因为在 5 秒 720p 潜变量上跑一次前向就要几分钟 GPU 时间）驱动。→ [Wan 卡片](docs/models/wan_zh-cn.md)
- **Video Studio** —— WebUX Chat 与 TensorAgent 共用的多轨编辑器，含原生生成任务、需审阅的助手提案、撤销 / 重做、项目包与本地 FFmpeg 导出。长视频以多段生成片段串联而成，每段从上一段的末帧开始（生成片段使用其无损保存的末帧），参考照片可在新镜头中保持人物一致（目前没有已安装的模型能在固定首帧的同时保留参考照片，Studio 会按模型说明原因）。生成与取帧需要桌面版 FFmpeg，因此 TensorAgent 的 iOS / Mac Catalyst 应用仅保留查看与编辑。→ [Video Studio 指南（英文）](docs/video-studio.md)
- **混合 SSM-Transformer** —— Nemotron-H 在单个模型中混合 Mamba2 SSM 层、纯注意力层和 MoE FFN 层。它运行在共享解码运行时上（`NemotronRuntimeModel`），每一步（一个提示块、一个 decode 步、批处理槽位或一个 verify 窗口）都是一张图；Mamba-2 选择性扫描一次覆盖一个块的所有行：GGML 后端上是上游的 `ggml_ssm_scan`，直接 `cuda` 上是 TensorSharp 的 `ts_graph_ssm_scan_f32` 内核，托管执行器上是 SIMD 循环。注意力层使用运行时的分页 K/V 与注意力内核。见 [nemotron_zh-cn.md §7](docs/models/nemotron_zh-cn.md#7-tensorsharp-实现共享解码运行时)。
- **混合注意力-递归网络** —— Qwen 3.5/3.6-family 在同一模型中混合全注意力层与 GatedDeltaNet 递归层；批处理路径下递归运行状态保存在每槽位的递归状态池中
- **专家混合（MoE）** —— 支持 Gemma 4 MoE 变体（例如 gemma-4-26B-A4B）、GPT OSS MoE（例如 gpt-oss-20b）、Qwen 3.5/3.6-family MoE（`qwen35moe` / `qwen3next` 变体，例如 Qwen3.5-35B-A3B）、Nemotron-H MoE FFN 层，以及 GLM 5.2（744B-A40B：256 个路由专家 top-8 加 1 个共享专家，sigmoid 门控路由带一个只影响选择的 bias 与 x2.5 的路由缩放，前面还有 3 个稠密 SwiGLU 层）、GLM-5.3（与 5.2 是同一套 79 块 `glm-dsa` 形状——78 个主干层加 1 个 NextN 块，同样是 256 个路由专家 top-8 加 1 个共享专家，同样的 sigmoid 门控与 x2.5 路由缩放）、GLM-5.3-Flash（320B：288 个路由专家 top-8 加 1 个共享专家，同样的 x2.5 路由缩放，所有 FFN 均带 SwiGLU 限幅 10）、以及 Qwen 3.8 Flash Next（512 个专家、每 token 用 10 个，与 GatedDeltaNet 递归层交错排列；Direct `cuda` 后端可运行其 UD-Q2_K_XL 量化版：decode 用 IQ2_XS/IQ3_XXS 专家内核，prefill 走分组专家内核）
- **MoE 专家 CPU 卸载** —— `--n-cpu-moe N` / `--cpu-moe`（对应 llama.cpp 的 `-ncmoe` / `-cmoe`，环境变量 `TS_N_CPU_MOE`）把前 N 层的路由专家权重留在系统内存并在主机侧相乘，注意力、各处 norm、router 与常驻共享专家仍留在加速器上。在所有具备整模型融合图的架构（Qwen 3.5/3.6、Gemma 4 MoE、GPT OSS、DiffusionGemma）上，被卸载的层仍留在同一张融合图内——加速器在每个被卸载层的 router 之后暂停，主机直接从 GGUF mmap 中取出被选中的专家做乘法，再把结果交回下一段，因此 decode 时每层只有约 8 KB 激活跨总线。Gemma 4 MoE、Qwen 3.5/3.6 与 GPT OSS 的 prefill 图也按同样方式分段，此时主机侧是覆盖整个提示词块的真正 GEMM。它同样能与张量并行组合：`--tp N` 下这些接缝会并入各 rank 自己的 AllReduce 分段计划，因此多 rank 融合图得以保留，每个被卸载层只在主机上对未切分的专家栈求值一次（Qwen3.5-35B-A3B `--tp 2`：两卡上 17.4 GB 常驻权重降到 3.2 GB；gemma-4-26B-A4B：12.9 GB 降到 2.4 GB，输出逐字节一致）；GPT OSS 在 `--tp` 下拒绝卸载。在 16 GB 的 RTX 3080 Laptop 上实测：Qwen3.6-35B-A3B `--cpu-moe` 后显存 13.4 → 4.6 GB；gemma-4-26B-A4B 16.1 → 4.8 GB（decode 39.7 → 17.7 tok/s，若只用 `--n-cpu-moe 8` 则为 38.6 tok/s 并让出 3 GB）。GPT OSS 在共享解码运行时上的卸载测量见[其卡片](docs/models/gptoss_zh-cn.md)。正是这一点让这些模型能在 12-16 GB 的 GPU 上与长上下文 KV 缓存一起放下。DeepSeek V4 Flash 在 GPU 后端上使用同一条接缝：其 91% 的字节是路由专家，加载器按每张卡*实际*的空闲显存确定按层切分。在那里卸载同样需要显式开启——装不下的 checkpoint 会在加载时被拒绝，并给出能让它装下的确切 `--n-cpu-moe N`，而不是悄悄牺牲 decode 吞吐；加上该参数后，3×48 GB RTX A6000 可运行 UD-Q8_K_XL checkpoint，decode 10 tok/s / prefill 126 tok/s。GLM 5.x 以同样方式卸载（该 checkpoint 92% 的字节是路由专家），主机常驻的专家直接由 GGUF 映射提供，不做拷贝。要记住 offload 是为了"装得下"而不是为了快：在 GLM-5.2 本来就放得下的 3× RTX PRO 6000 上，`--n-cpu-moe 30` 会把 pp2048 从 915.9 拉到 94.7、tg64 从 43.9 拉到 16.4 tok/s。在 GLM 5.2 上，主机常驻的专家直接从 GGUF 映射中取用做乘法，不做私有拷贝，并且卸载能与 `--tp N` 组合——驻留主机的层保留完整专家，由 rank 0 求值。它还让加载器在那里能确定的上下文几乎翻倍，从 342,272 到 646,400 token。Qwen 3.8 Flash Next（`qwen4exp`）在 Apple Silicon 上可超出内存运行：两个参数都不设时，`ggml_metal` 会自行规划专家卸载；n-gram（PLE）表从不上传，而是像 llama.cpp 的 `--lazy-mode` 那样从 GGUF 映射中按需读取，每个 token 16 行；因此 78.9 GB 的 UD-Q2_K_XL 文件能在 48 GB 的 Mac 上运行；真实文本上 prefill 是同机 llama.cpp 的 3.5-5 倍，decode 与之持平（见 [Qwen 3.8 Flash Next 卡片](docs/models/qwen38-flash-next_zh-cn.md#超出内存运行)）。Nemotron-H 在单设备或 `--layer-split` 各阶段上、在所有后端上把被卸载层的路由专家留在主机内存，`--tp` 下拒绝该选项：Nemotron 3.5 Lightning Q4_0 在 `ggml_cuda` 上卸载全部 MoE 层后峰值显存 3.7 GB（常驻时 18.8 GB），Bolt-24GB 为 6.5 GB（[卡片](docs/models/nemotron_zh-cn.md#10-专家卸载--n-cpu-moe----cpu-moe)）。Muse Spark 的原生执行器按专家栈规划卸载：`TS_MUSE_SPARK_CPU_MOE=auto` 让每层的 gate、up、down 专家栈尽可能多地留在 GPU 上，其余由绑定 CPU 的工作线程从 NUMA 本地的主机副本中计算。当前的十张 A40 对比把全部专家放在显存中，没有测量卸载（[报告](docs/perf/muse-spark-vs-llama-cpp.md)，英文）。MiniMax-M3.1 的执行器在按层切分时接受 `--n-cpu-moe N`（第 0-2 层是稠密层，N 也计入它们）或 `TS_MINIMAX_M3_CPU_MOE=auto`，主机副本按 NUMA 本地放置并由绑核工作线程计算；它的卸载没有在完整检查点上测量（[卡片](docs/models/minimax-m3_zh-cn.md#运行方式)）。→ [MoE CPU 卸载](USAGE_zh-cn.md#混合专家-cpu-卸载--n-cpu-moe)
- **批量 GPU MoE** —— Qwen 3.5/3.6-family 在 decode 时通过单次融合的 GGML 计算图调度处理所有被选中的专家（还包括可选的 shared expert 与残差加法），消除每个专家的 CPU-GPU 往返；Nemotron-H 的路由专家以 `ggml_mul_mat_id` 乘积的形式运行在每一步的图中
- **整前向步计算图** —— 共享解码运行时上的家族（Gemma 4、GPT OSS、Qwen 3.5/3.6、Nemotron-H、Mistral 3 等）把一步的全部计算——每一层、MoE 路由与专家、最终 norm 与 LM head——作为**一次** GGML 计算图调度提交，而不是每层提交一次，GPU 因此不会在层与层之间空等主机。decode 步按索引写入 K/V（`ggml_set_rows`），并在掩码下读取补齐的注意力窗口，因此同一个桶内的 token 重放同一张缓存的图，ggml-cuda 会把它捕获成 CUDA 图（[设计文档](docs/design/unified-execution.md)）。
- **KV 缓存精度** —— `--kv-cache-dtype <f32|f16|q8_0|q4_0>`（CLI 与服务端，环境变量 `KV_CACHE_DTYPE`；默认 auto，由后端 / 模型决定）用很小的数值漂移换内存。`q4_0`（约 0.56 字节/元素，约为 f32 的 1/7）是最激进的档位，面向 KV 缓存主导内存的超长上下文（128K–256K）；块量化档位（`q8_0`/`q4_0`）在 GGML 后端走其 flash 路径，`q8_0` 在 `--backend cuda` 上也可用，共享解码运行时上的每个模型族（Qwen 3.5/3.6/3.8、Mistral 3、Hunyuan Dense）都由 CUDA 执行器自己的 flash 内核读取（每个 decode、验证或 prompt 步读取的字节约为 `f16` 的一半；`q4_0` 在那里会让模型不走整图前向；LFM3 的滑动窗口层的 band 与环形缓存路径在那里只接 F16 缓存，因此 `q8_0` 也会让它不走整图前向）。
- **消息编辑** —— 在 Web 聊天界面中编辑或删除历史消息，并从该位置重新生成回复
- **文本/图像/音频/视频/PDF 上传** —— Web 界面支持最大 500 MB 的文件上传并完整保留文本内容；原生数字 PDF 会完整提取文本层并内联进提示词（可通过 `TS_PDF_MAX_PAGES` 显式限制页数），扫描版 PDF 则渲染成页面图像交给支持视觉的模型。最终提示词按模型的实际上下文窗口检查，而不是使用任意的上传预算。CLI 在单次模式下可通过 `--pdf <file>` 接受 PDF
- **每轮可观测性** —— 结构化日志会完整保留用户输入与模型原始输出（包括 `<think>` 思维链和最终结果），并记录 KV 缓存命中率。同样的命中率指标通过所有 API 透出：Ollama 的 `prompt_cache_hit_tokens` / `prompt_cache_hit_ratio`、OpenAI 的 `usage.prompt_tokens_details.cached_tokens`，以及 Web UI SSE `done` 事件中的 `promptTokens` / `kvReusedTokens` / `kvReusePercent`
- **OpenTelemetry（可选）** —— 服务端与 CLI 可通过 OTLP（`OTEL_EXPORTER_OTLP_ENDPOINT` 或 `--otel-endpoint`）导出 trace、指标和日志，也可直接发往 Application Insights（`APPLICATIONINSIGHTS_CONNECTION_STRING`）。一次聊天请求是一条 trace，从 HTTP span 一直覆盖到提示词渲染、排队、prefill 与 decode，并带有遵循 GenAI 语义约定的属性和指标（请求时长、首 token 时间、每个输出 token 的时间、token 数）。工具调用、代码执行、模型加载、嵌入、图像、MiniMax-H3 与 LTX 2.5 视频的各阶段和子阶段，以及 Video Studio 任务都有各自的 span。默认关闭；除非设置 `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`，导出数据中的内容都会被脱敏。详见[遥测](USAGE_zh-cn.md#遥测opentelemetry)


## 个人知识库

[TensorSharp.Knowledge](docs/knowledge-system_zh-cn.md) 保留原件以及带版本的文本片段、提取状态、警告和页码、行号、时间位置。托管读取器覆盖文本 / 代码、CSV/TSV、JSON/JSONL、HTML、字幕、PDF、DOCX、PPTX 和 XLSX；Office 提取读取可用文本和缓存值，并明确说明布局与媒体覆盖边界。兼容的已加载模型可转录图像可见文字、描述图像、转录音频，并描述最多八个视频采样帧。视频音轨与采样间事件不被索引。提取器不可用时仅保留可搜索的原件元数据，之后可重新索引。

TensorAgent 的 **菜单 → 知识库** 管理集合、嵌套目录上传，以及最多 32 个已保存聊天和可用附件 / 产物的导入。导入是快照；再次添加聊天会更新稳定来源路径，不重复添加未改变的文件。浏览和导入不会自动将集合用于推理：通过 **在此聊天中使用 {集合}** 显式选择，保存的聊天会保留该选择。搜索结果与引用链接打开同一原件 / 文本预览；图像和视频显示缩略图，视频预览可定位到检索时间。**检索到的来源** 只列最终回答中实际引用的来源，其标识由宿主验证，并检查过期版本。

BM25 不需要嵌入模型。可选 GGUF 嵌入增加混合语义检索，有界重排可使用已加载的聊天模型。所选集合限定支持的 WebUI、OpenAI Chat Completions / Responses 与 Ollama chat / generate 请求的范围；并非每个 API 端点都自动集成检索。智能体工具可搜索、扩展证据并将完整原件复制到私有工作区，用完整 CSV 计算而不只依赖检索片段。证据和工具预算限制自主检索。

可选择文本的 PDF 无需 OCR 设置即可本地读取。Apple 宿主使用系统 Vision / CoreGraphics；TensorAgent 可在 Windows 或可复用的 Linux 宿主内准备应用私有的 Poppler / Tesseract 和英语 / 中文语言数据。首次设置需要联网，之后可离线使用；独立服务端不会自动配置这些工具。提取可能只有部分覆盖，来源身份并不证明回答正确，扩展目录与媒体场景也尚未全部完成设备验证。API 范围、设置、测试与限制见[知识库指南](docs/knowledge-system_zh-cn.md)。知识库与生成中追加指令在 `v2026.10.10` 标签之后加入，需要包含这些改动的构建。

## 思维链 / 推理模式

支持思维链模式的模型（Qwen 3.5/3.6-family、Qwen 3.8 Flash Next、Gemma 4、GPT OSS、Nemotron-H、Muse-Glimmer、Muse Spark、MiniMax-M3.1、DeepSeek V4、DeepSeek V4.1、GLM 5.x）可以在生成最终答案之前产出结构化的思维链推理内容。思维内容与主要回复分开，客户端可选择显示或隐藏。

- **Qwen 3.5/3.6-family / Qwen 3.8 Flash Next / Nemotron-H：** 使用 `<think>...</think>` 标签。在 Qwen 3.5/3.6/3.8（`qwen35`、`qwen35moe`、`qwen3next`）、Qwen 3.8 Flash Next 与 Nemotron-H（`nemotron_h`、`nemotron_h_moe`、`nemotron_h_omni`）上，`response_format` 可以与 `"think": true` 同时使用，JSON 语法在 `</think>` 之后启用；词表中 `</think>` 为单个 token 时（Nemotron 3.5、Nemotron Omni），`TS_THINKING_BUDGET` 用它关闭思考块，答案在原有 `max_tokens` 内继续。`</think>` 与 JSON 之间允许出现空白：Nemotron-H Reasoning-128K 的词表把 `>` 与其后的换行合成一个 token，屏蔽该 token 会让模型写出 `</think}`，语法因此从未启用。关闭思考时，Nemotron-H Reasoning-128K 有时会在已关闭的 `<think></think>` 之后继续推理，并自己写出 `</think>`。若这个 `</think>` 从回复的前 2,048 个字符之内开始，这段推理会作为推理上报，而不是作为答案：Web UI 与 TensorAgent 先流式显示再收回；OpenAI、Ollama、Responses 流式接口（期间发送保活帧）与 CLI 则最多先保留这 2,048 个字符，等回复有定论后再发送。已知限制：更晚出现的 `</think>` 在所有路径上都被当作答案自身的文本，推理和字面的 `</think>` 因此留在答案中；在 TensorAgent 带 12 个工具的系统提示词之后，日志中 39 次闭合有 4 次出现得这么晚（第 2,212-3,064 个字符）。`response_format` 回复从第一个 token 起就由语法决定形状，不会被暂扣。→ [Nemotron-H 输出解析器](docs/models/nemotron_zh-cn.md#12-输出解析器与聊天模板)
- **Gemma 4：** 使用 `<|channel>thought\n...<channel|>` 标签。`response_format` 可以与 `"think": true` 同时使用，JSON 语法在 `<channel|>` 之后启用。通道由模型自己打开，因此预算从 `<|channel>` 开始计：开启思考时，`TS_THINKING_BUDGET`（输出额度不少于 512 token 时默认 75%）以 `<channel|>` 关闭通道，答案在原有 `max_tokens` 内继续。关闭思考时，模型仍打开的通道（E4B 在工具结果之后会这样做）不会返回给客户端，并在超过额度四分之一（最多 64 token）后的第一个换行处关闭；工具结果之后没有打开通道的 `<channel|>` 会被屏蔽，因此答案既不会为空，也不会在流中重复两次。`TS_THINKING_BUDGET=0` 同时关闭这两个上限。
- **Muse-Glimmer：** 在 `assistant to=self` 消息中推理，在 `assistant to=user` 消息中作答。`response_format` 可以与 `"think": true` 同时使用：JSON 语法在 `to=user<|message|>` 之后启用；关闭思考时语法从第一个 token 起生效，解析器把没有头部的对象当作答案
- **Muse Spark：** 与 Muse-Glimmer 相同的 `to=self` / `to=user` 通道，另有 commentary 通道；`response_format` 与 `"think": true` 的组合方式相同。它的模板在系统头部写入推理等级，因此请求的推理设置是渲染出的提示词的一部分。它需要 GGUF 内嵌的聊天模板：TensorSharp 拒绝通用的回退格式
- **MiniMax-M3.1：** 使用 `<mm:think>...</mm:think>`。它的模板没有思考开关（"Current thinking mode: adaptive"），因此默认由模型逐轮决定是否推理；`"think": true` 会在生成提示中打开该块，且无法关闭推理。`reasoning_effort`（`low` / `medium` / `high`）渲染为系统块中的 `<effort>`。`response_format` 与必选的 `tool_choice` 在回复的 `</mm:think>` 之后才启用语法，因此模型仍可先推理。历史轮次会重新渲染其推理，后续轮次因此延续已缓存的前缀 → [MiniMax-M3.1 卡片](docs/models/minimax-m3_zh-cn.md#聊天格式推理工具与-json)
- **GPT OSS：** 使用 Harmony 格式，以 `<|channel|>analysis` 标记思维过程，以 `<|channel|>final` 标记最终回复。推理无法关闭，只能缩短：OpenAI 的 `reasoning_effort` 字段（`low` / `medium` / `high`，默认 `medium`；其他值返回 HTTP 400）设置 Harmony 的 `Reasoning:` 行，显式 `"think": false` 且未指定 effort 时按 `low` 渲染。`response_format` 可以与 `"think": true` 同时使用（两种模式下语法都在 final channel 启用）
- **DiffusionGemma：** 不会提示模型思考——提示词始终以关闭思考的方式渲染——但模型有时仍会写出 Gemma 4 的 channel 语法；每帧预览和最终文本都会剥离这段思维块，仅在 `"think": true` 时作为推理内容返回；若回复在思维块之外什么都没有（该 checkpoint 常常不闭合思维块），则把它作为答案返回，而不是返回空消息。tools / `tool_choice` 以 HTTP 400 拒绝
- **DeepSeek V4：** 使用 `<think>...</think>` 标签；不传 `--think` 时聊天模板会直接闭合该块，因此推理是显式开启的
- **DeepSeek V4.1：** 同样使用 `<think>...</think>`，但带有训练过的收尾转换——达到 `TS_THINKING_BUDGET` 时模型会输出 `</think>`，并在原有 `max_tokens` 之内继续写最终答案。当请求的输出额度不少于 512 token 时，预算默认取 75%；额度更小则没有自动预算，设为 `0` 可关闭。推理进入重复循环时，重复守卫也会请求同一个收尾转换
- **GLM-5.2 / GLM-5.3（`glm-dsa`）：** 同样是 `<think>...</think>`，也与其他系列一样按需开启——加 `--think` 会补上 `Reasoning Effort: Max` 系统行，并在生成提示里留下一个未闭合的 `<think>` 由模型自己收尾；不加时提示里写的是空的 `<think></think>`，模型于是直接作答。历史轮次的思考内容始终不会带进提示，与模板 `clear_thinking` 的默认行为一致
- **GLM-5.3-Flash（`glm5next`）：** 同样是 `<think>...</think>`，但它总是会推理：系统行将 `reasoning_effort: "low"` / `"high"` 映射为 `Low` / `High`，省略或指定 `"medium"` 时使用 `Max`，生成提示总是以打开的 `<think>` 结尾，历史轮次保留其思考内容（`clear_thinking` 默认为 false）。`"think": false` 无法关闭推理；回复仍会把 `</think>` 之前的部分解析为推理，只有其后的内容才是答案

通过 `--think`（控制台）、`"think": true`（Ollama API）或 Web 界面中的思维链开关启用。

## DSpark 块级投机解码（DeepSeek V4）

DeepSeek V4 的 checkpoint 中随模型附带一个 **DSpark** 支持模块（"Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation"）：三个 DSV4 块读取主干的 hidden states，每步提议**一整块** token 而不是一个；一个 Markov 头让块内每个位置以其前一个 token 为条件；一个置信度头预测每个位置被接受的概率。TensorSharp 把它作为独立的草稿 GGUF 加载（`--draft-model`，可用 `eng/dsv4-dspark-to-gguf.py` 自行转换），并在两个 GPU 引擎（`--backend cuda` 与 `--backend ggml_cuda`）上为贪心单序列生成启用——在 ggml 上草稿器就是计算图里额外的三层，其 key ring 由主干图自己提交，因此投机不产生任何主机往返；主干用一次批量前向验证整块，只保留它本来也会产生的前缀。在 4×A40 上以默认累积置信度门限测得 **decode 提速 1.3–1.4×**；这个门限很关键，因为验证批中每多一行都要把一整套 MoE 专家重新拉过显存。详见 [DeepSeek V4 卡片](docs/models/deepseek4_zh-cn.md#dspark-投机解码)。

DeepSeek V4.1（`deepseek41`）的 DSpark 属于实验性功能：加载器只在 `ggml_cuda` 与 `ggml_cpu` 上通过 `--draft-model` 接受 `deepseek41-dspark` 草稿器，训练模型已在 `ggml_cuda` 双 GPU 按层切分下通过初步文本/图像 HTTP 检查；尚不构成通用质量或吞吐验证。

## DSpark 块级投机解码（MiniMax-M3.1）

MiniMax-M3.1-Flash 的 DSpark 草稿器（独立的 `dflash` GGUF，五个滑动窗口层、一个 Markov 头与一个置信度头，从 Hugging Face 发布版转换）读取目标模型第 3、17、31、45、59 层的输出。用 `--draft-model` 指定它即启用投机解码；原生执行器把它与目标模型一起加载到持有输出头的 GPU 上，并在每张主干图内部提交其上下文，因此一次最多 7 个 token 的草稿就是一次原生调用，验证也不需要主机参与。它只在按层切分下对单独请求运行，`--tp` 下会被拒绝。使用块草稿器默认的累积置信度门限（0.35），八张 A40 在代码、散文与段落复制三类生成上平均 decode 32.3 tok/s，不用草稿器为 22.9，同样提示下 llama.cpp 的 `draft-dspark` 为 25.8。详见 [MiniMax-M3.1 卡片](docs/models/minimax-m3_zh-cn.md#dspark-投机解码)。

## DFlash / DFlash2 / DSpark 块级投机解码（Muse-Glimmer、Qwen 3.8）

Muse-Glimmer 与 Qwen 3.8 都有块级草稿模型 **DFlash**：一个独立的 5 层 GGUF（`general.architecture = dflash`），一次前向即提出整个投机窗口。它在 TensorSharp 一侧与架构无关——目标模型只需接出草稿器编码器读取的逐层残差即可使用它。它复用主干的 token embedding 与 LM head，维护自己的滑动窗口 KV 环，每步跑三遍——把主干在 `dflash.target_layers` 处的逐层输入残差*编码*成一行宽向量，将该行*注入*为每个草稿层的 K/V，再把 `[anchor, MASK x (block-1)]` 送过 5 个块*起草*，并用主干的 LM head 打分。主干用一次批量前向验证该块，只保留它自己本来也会产生的前缀，因此**输出的 token 流与普通贪心 decode 完全一致**。

两部分都是可被 CUDA 图捕获并重放的融合原生图，草稿块以设备端 `argmax`（DFlash2 则是约 7 KB 的格状结构）收尾，因此 202048 宽的概率块无需经 PCIe 回传。运行期的成本调控器会把投机与普通解码逐 token 计时对比，在投机确实更慢时暂停起草——所以投机只会更快，但需要生成数百个 token 才能稳定。用 `--draft-model`（或 `TS_SPEC_DRAFT_MODEL`）加载。采样是可组合的——验证会用本次运行自己的采样器从主干的某一行抽取每个 token——但要注意块级草稿器一次提出整块草稿，惩罚项并不会施加到该提案上，接受率会随带惩罚的历史增长而下降。在单张 RTX PRO 6000 Blackwell 上与 llama.cpp 自带的 DFlash 对比（Q8_0、贪心、60 token 提示）：50.9 tok/s，对比 llama.cpp 的 45.5 与普通解码的 35.0。详见 [Muse-Glimmer 卡片](docs/models/muse-glimmer_zh-cn.md#3-dflash-投机解码)。

**DFlash2** 是同一套主干加上两处新增，两者都由 GGUF 自身标明，因此同一条代码路径可服务两代草稿器：一是在每个注意力与每个 FFN 子层周围加入分组动态深度卷积（让块扩散式起草无需第二次前向就获得局部的从左到右信号），二是一个候选选择器——它通过两个低秩 `[vocab, r]` 码本，对相邻位置的 top-K 候选做两两打分，并把整块读作在该格状图上的一次游走，于是位置 *i+1* 不再是在不知道 *i* 选了什么的情况下被选出来的。两者都用 `--draft-model` 挂载，文件本身会说明它是哪一代。详见 [speculative_decoding.md](docs/speculative_decoding.md#dflash-and-dflash2)。

**Nemotron-H 用 n-gram 草稿、Nemotron 3.5 的 MTP 头，以及公开的 Lightning DFlash 与 DSpark 块级草稿器做投机解码。** 在共享解码运行时（`NemotronRuntimeModel`）上，decode 步与 verify 窗口由同一套计算图降级生成，因此两者运行相同的注意力与 MoE 代码；Mamba-2 层保留每个 verify 行的扫描状态与 conv 历史，被拒绝的草稿能精确回退。MTP 头是主干内的 NextN 块，或用 `--draft-model` 指定的 MTP GGUF。在 Nemotron 3.5 Lightning（Q4_0、`ggml_cuda`、一张 A40）上实测：MTP 头的草稿接受率为 64.5-85.7%，decode 为普通解码的 1.12-1.24 倍；n-gram 草稿为 0.95-1.03 倍。ggml-org 的 DFlash 与 DSpark 草稿器（`dflash-` / `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf`）通过 `--draft-model` 挂载，以运行时的块级草稿图程序起草：DSpark 的 Markov 头、attention sink、因果块与 bonus anchor，以及 DFlash 的全历史窗口与 YaRN 旋转位置编码。在 Lightning Q4_0 上，DSpark 在 `ggml_cuda` 上为普通解码的 0.85-1.52 倍，在 `cuda` 上为 1.03-1.58 倍，DFlash 为 0.74-1.22 倍；在这个 MoE 主干上验证 8 行约等于三个 decode 步，限制了加速上限。`eng/nemotron-dspark-to-gguf.py` 可从官方 `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark` 模块重建 DSpark GGUF。已删除的旧逐算子 `NemotronModel` 拒绝一切投机器，因为它的 verify 与 decode 运行不同的内核。另外，共享的 DFlash attention-sink 路径过去把 sink 加到 softmax 之后的权重上，而不是作为额外的 softmax logit，导致 DSpark 草稿器输出噪声（教师强制下 47 个下一 token 猜中 0 个；修复后 17 个）。详见 [speculative_decoding.md](docs/speculative_decoding.md#nemotron-h-refuses-speculation)。

## 投机解码

草稿器廉价地提议若干未来 token，主干用一次批量前向验证全部 token，被接受的 token 一步提交。由于起草与验证都由该请求自己的采样器（temperature、top-k/p、重复/存在/频率惩罚）驱动，输出与标准 decode 完全一致——投机只改变产生这些 token 所需的前向次数。只对单序列（无并发）请求生效。

**多轮对话。** 过去投机只在 KV 缓存为空的那一轮才会启用，因此 Web UI 里的对话只有第一轮提速，之后就悄悄失效——这正是 DFlash2 从第二轮起看起来毫无用处的原因。现在“能否在复用的 KV 前缀之上继续起草”由算法自己决定（`ISpeculator.CanArmAfterPrefixReuse`）：块级草稿器与 n-gram 投机器都已选择加入，能在缺口之后继续起草的草稿头（Gemma 4 的 assistant 头，以及 Qwen 3.5/3.6 与 Qwen 3.8 27B 的 NextN 头，见下文“前缀复用”）同样如此。服务端聊天路径实测 **1.02× → 1.85×**。

**整套设计分为三个互不耦合的层次**——*模型架构* ≠ *投机算法* ≠ *草稿器权重*——因此实现了 `ISpeculativeTarget` 的新模型可以复用全部算法，新算法也可以复用所有这类模型。模型实现 `ISpeculativeTarget`（多行前向 + 逐行 logits，外加 KV 回滚三件套）；算法实现 `ISpeculator`（`Propose` / `Commit`）并按名字注册；checkpoint 自带的训练好的草稿器则藏在 `IDraftHead` 这个模型专属的薄适配层之后，因为那些权重绑定在某一个目标模型上、无法迁移。要加 EAGLE、Medusa、PARD 或树状起草，只需一个新类加一次 `SpeculatorRegistry.Register` 调用——模型、执行器与调度器的代码都不用动。详见 [TensorSharp 中的投机解码（英文）](docs/speculative_decoding.md)。

目前随包提供四种算法，用 `--spec-type` 选择：

| `--spec-type` | 起草方式 | 需要训练好的权重？ |
|---|---|---|
| `auto` *（默认）* | checkpoint 自带哪种草稿器就用哪种 | — |
| `draft-head` | 每次前向出一个 token，走 NextN/MTP 头并把自己的 hidden state 串下去（Qwen 3.6、Qwen 3.8 27B、GLM 5.2、GLM-5.3、Gemma 4 的独立 assistant GGUF、Qwen 3.8 Flash Next 的独立共享 MTP GGUF） | 是，且与目标模型一一对应 |
| `block` | 每次前向出一整块，配一个置信度头（DeepSeek V4 DSpark；Muse-Glimmer 与 Qwen 3.8 上的 DFlash / DFlash2；GPT OSS 上的 DFlash） | 是，且与目标模型一一对应 |
| `ngram` | 在序列自己的 token 上做后缀匹配——这几个 token 之前出现在哪里、后面跟的是什么？ | **否** |

`ngram` 是无需权重的那一个：它不需要训练好的权重，因此完全不带草稿器的 checkpoint 也能用；在答案会引用输入的场景下最强——摘要、编辑、翻译、就文档作答、重复性的结构化输出、含重复标识符的代码、智能体的工具循环。在不带草稿头的 Qwen3.5-9B 上实测（Q8_0、ggml_metal、M5 Pro）：一条"复现这份配置"的提示词跑出 **45.2 tok/s，对比普通 decode 的 31.4（1.44×）**，输出逐字节一致。在自由散文上它找不到可用后缀，每一步都退化成普通 decode，而运行期的成本调控器会让这件事保持廉价。它仍然需要能验证草稿的架构：Qwen 3.5/3.6/3.8、Gemma 4、GLM 5.x、Muse-Glimmer、Qwen 3.8 Flash Next、Nemotron-H 与 GPT OSS 都可以用；DeepSeek V4 只有在加载了自己的草稿器时才会投机；Mistral 3 与 Hunyuan Dense 没有投机路径，始终走普通 decode。

投机解码**默认关闭**。在服务端或 `TensorSharp.Cli` 上，`--spec`（环境变量 `TS_SPEC=1`）是内嵌在主干检查点里的草稿器（Qwen 3.6、Qwen 3.8 27B、GLM 5.2 与 GLM-5.3 的 NextN 块）的显式开关——因为加载它们要把额外的权重调入显存；以独立 GGUF 发布的草稿器只需 `--draft-model` 即可启用，显式的 `--no-spec` 则是否决。每个参数对应一个 `TS_SPEC_*` 环境变量，glm-dsa 的原生加载器也会读取（在加载模型时从 C++ 侧读取 `TS_SPEC_DRAFT`）。例如：

```bash
# Qwen 3.6 —— 使用 -MTP- 仓库 GGUF，确保主干保留内嵌 NextN 块
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --backend ggml_cuda \
    --spec --spec-draft 8 --spec-pmin 0.75

# Gemma 4 —— 加载与目标匹配的独立 gemma4-assistant 草稿 GGUF
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda \
    --draft-model models/gemma-4-E4B-it-assistant.Q8_0.gguf
```

**四种草稿头形态：**

- **Qwen 3.6 / Qwen 3.8 27B（内嵌 NextN）** —— GGUF 在主干栈之后带有一个额外解码块（`{arch}.nextn_predict_layers`）以及 NextN 投影 / 归一化张量。无需独立文件，`--draft-model` 被忽略。主干的递归状态（GatedDeltaNet）会被快照，以便部分被拒的验证批次可以回滚。
- **GLM 5.2 与 GLM-5.3（内嵌 NextN）** —— 形态相同，且官方 [unsloth/GLM-5.2-GGUF](https://huggingface.co/unsloth/GLM-5.2-GGUF) 已经带有该块（`blk.78.nextn.*` 加上一个完整的 MLA + 256 专家解码块），无需额外下载，`--spec` 就是全部配置——在 CLI（`--input`、`--multi-turn-jsonl`、`--interactive`）上与在服务端上都是如此。该块只在传入该参数时才会加载：它是一整个解码层（IQ2_XXS 下约 3 GiB），会与 KV 缓存争抢 loader 用来确定上下文长度的同一块显存。glm-dsa 没有递归状态，因此部分被拒的验证批次会保留已接受前缀的 KV，只回退位置计数，不需要重跑。[unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF) 带的是同一个 `blk.78` 块，条件也一样——无需额外下载，`--spec` 同样必须在加载前就写在命令行上，因为正是这个开关才会把它调进来。两者的块都不带 `nextn.shared_head_head.weight`（GLM-5.2 的块也不带 `nextn.embed_tokens`），因此都借用主干的 LM 头；而在 `--tp N > 1` 下这个头是列并行的，loader 会拒绝从某一个 rank 的词表切片上起草——这个判断在放置任何一个权重字节之前就做完了，只在 stderr 上留一行，本次运行余下部分走标准 decode（该拒绝路径没有测试覆盖）；同时传入 `--spec` 与 `--tp` 时 CLI 也会提前告警。也就是说，投机只在单设备或显式 `--layer-split N` 放置模式（不启用张量并行）下启用。详见 [GLM 卡片](docs/models/glm_zh-cn.md#nextn--mtp-投机解码) 与 [GLM-5.3 专节](docs/models/glm_zh-cn.md#glm-53glm-dsa)。GLM-5.3-Flash（`glm5next`）是这一家族的例外：它的 NextN 块未构建，因此在它上面起草的是 `--spec --spec-type ngram`；又因为其 KDA 层携带递归状态，主干会在每次验证前拍下该状态的快照、部分被拒时恢复，而不是回退位置——见 [GLM-5.3-Flash 上的投机解码](docs/models/glm_zh-cn.md#glm-53-flash-上的投机解码)。
- **Gemma 4（独立 `gemma4-assistant` GGUF）** —— 通过 `--draft-model` 加载的 EAGLE 风格递归草稿器，给出该文件本身即可启用投机。它自身不保存任何 K/V：每个草稿层都查询**目标模型**已有的逐层 KV 缓存（最后一个 local 层 + 最后一个 global 层），因此在给定 `(token, hidden)` 时草稿器是无状态的。草稿的隐藏维度必须与目标一致——12B 目标配 12B 草稿，而非 26B-A4B 草稿。草稿 GGUF 不匹配、缺失或不完整会在启动时**立即失败**并给出修复提示，而非静默关闭投机。
- **Qwen 3.8 Flash Next（独立的共享 MTP GGUF）** —— `--draft-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` 在模型可加载的所有后端上挂载逐 token 的 MTP 块（共享运行时的投机）。它读取主干完整的超连接流，自己的行存放在每个请求的 slot 中，并发请求同样起草，接续交出的 slot 或检查点的回合也包括在内。已移除的 `Qwen4ExpModel` 在 192 token 的代码复制流上借助其精确 verify 行 kernel 实测约 1.7×（83.2 对普通 49.1 tok/s；此前为 1.75-1.96×），输出与普通贪心完全一致，而散文比普通 decode 更慢；运行时尚未在此重测——见 [Qwen 3.8 Flash Next 卡片](docs/models/qwen38-flash-next_zh-cn.md#共享-mtp-头的投机解码)。

**前缀复用。** `--spec` 不会关闭 Radix 前缀缓存（显式的 `--no-prefix-cache` 仍会关闭）。Qwen 3.5/3.6 与 Qwen 3.8 27B（`qwen35`）的 NextN 头在复用前缀（启动预热、从磁盘恢复或保留的前缀）之后只重启自己私有的注意力缓存，因此开启投机时 prefill 仍走常规快路径。Gemma 4 的 assistant 头不保存状态，可从任意位置起草；块级与 n-gram 投机器同样能在复用前缀之后启用。GLM-5.2 / GLM-5.3 的 NextN 头不能在缺口之后继续起草，因此复用了缓存前缀的 GLM 回合按普通 decode 运行。

**何处有收益**（自动启用；否则引擎走标准 decode）。GLM 一列描述的是共用的 `glm-dsa` 路径，因此同时覆盖 GLM-5.3 与 GLM-5.2，但支撑这些结论的实测运行都来自 GLM-5.2 —— 目前还没有 GLM-5.3 的投机解码实测：

| 后端 | Qwen 3.6 | GLM 5.2 / GLM-5.3（`glm-dsa`） | Gemma 4 |
|---|---|---|---|
| GGML CUDA / GGML Metal | ✅ 共享解码运行时上每个验证窗口一张图（NextN 草稿层同样是一张图） | ✅ 原生整模型执行器中每个验证窗口一张图 | ✅ 融合多 token 验证 + 草稿步内核 |
| Direct CUDA（`cuda`，Driver API / cuBLAS） | ✅ 共享运行时的验证与草稿计算图运行在 CUDA 图执行器上 | —（GLM 的托管逐算子路径在 `cpu` 与 `cuda` 上都会走，在 GGML 后端上设 `TS_GLM_NATIVE=0` 也会走；它是参考实现，不是快路径） | ✅ 完全驻留 GPU 的逐算子验证 / 草稿 |
| GGML CPU（`ggml_cpu`） | 会投机：不按后端设门槛，成本调控器在实测更慢时暂停起草（默认 8 token 窗口在 Qwen3.6-35B-A3B 上实测 1.21×） | 与上面 GGML GPU 行相同的原生整模型执行器 | 会投机（所有 GGML 后端都符合条件） |
| 纯 C# CPU（`cpu`）/ MLX | 会投机，与 `ggml_cpu` 一样交给成本调控器 | 逐算子参考实现（正确，但不快） | 标准 decode |

调优：`--spec-draft`（默认 `8`）限制每步起草的 token 数；`--spec-pmin` 是置信度门限（`0` = 从不设门限），遇到第一个低于该值的 token 即停止起草。这个数字*意味着什么*由算法自己决定，因此各算法带各自的默认值而不是共用一个：逐 token 草稿头是 `0.15`（在其 top-10 logits 上的 top-1 概率），块级草稿器是累计 `0.35`，n-gram 是 `0`（在那里它转而缩放所需的匹配长度）。这两个参数是相互作用的——窗口开得宽时偶尔会形成一条最终大部分被拒的长链，而那些验证行的开销照付不误——所以在新的模型 / 机器组合上值得把它们一起扫描，而不是分别调。在 GLM 5.2 上，`--spec-draft 4 --spec-pmin 0.55` 在每一轮实测中都是最好或并列最好，比默认值高约 4%。Gemma 4 草稿路径 A/B 开关为 `TS_GMTP_*` 环境变量（见 [Web 应用](USAGE_zh-cn.md#web-应用) 下的 **MTP / 投机解码调优变量** 表）。各架构具体机制见 [Qwen 3.5/3.6 卡片](docs/models/qwen35_zh-cn.md)、[GLM 卡片](docs/models/glm_zh-cn.md#nextn--mtp-投机解码) 与 [Gemma 4 卡片](docs/models/gemma4_zh-cn.md)。

**贪心输出与浮点。** 每个输出 token 都取自**主干**的某一行，因此投机不会改变 token 来自哪个分布，只改变得到它需要几次前向。但它确实改变了**算术**：K+1 行的验证让主干的矩阵乘运行在与 1 行 decode 不同的 batch 尺寸上，从而选中不同的 kernel 与归约顺序。在稠密模型上这通常不可见，但并非总是如此：在 `ggml_cuda` 上，半精度（BF16/F16）矩阵乘对一行与对多行的结果最多相差 0.2%，而 Gemma 4 E4B 的逐层嵌入投影是 BF16，因此验证行与同一 token 的单行 decode 相差 0.4-0.65 个 logit（Metal：0.003-0.014；`ggml_cpu`：逐位一致）；在 512 个贪心散文 token 上这翻转了 4-5 处近平局，每一处前两名的差都小于 0.25（[实测](docs/speculative_decoding.md#what-greedy-parity-delivers)）。在 GLM-5.2 上——2 bit 权重、256 专家 top-8——路由 logit 的最后一位差异会改变**实际激活哪些专家**，78 层会把它放大。对 140 个验证行与逐 token decode 的实测：**2.9%** 的行 top-1 token 不同，因此长贪心生成最终会走向另一条（同样合理的）分支。关闭起草后跑同一条投机代码路径可与贪心逐 token 一致，这正说明该效应来自 batch 尺寸而非投机本身。

## 纯 C# CPU 后端

`--backend cpu` 是 TensorSharp 100% 纯 C# 的那条路径。它的托管矩阵乘法现在跑在一个常驻的
“先自旋后挂起”工作线程池上（`TensorSharp.Models/CpuWorkerPool.cs`），而不是每次矩阵乘都
开一次 `Parallel.For`。这一次同时修掉了两个问题：工作项数量原本随*线程数*增长——122
线程时一次矩阵乘会切出 1024 个极小的任务，超过 8 之后就不再扩展——而且每次矩阵乘
都要付一次 ThreadPool 的 fork/join。

在 gemma-4-E4B-it-Q8_0、122 核配额、`--backend cpu` 上实测，用 `TS_CPU_POOL` 在同一个
二进制里交替 A/B（每格是两次交替运行的结果，单位 tok/s）：

| 线程池宽度 | prefill | decode |
|---|---|---|
| 关闭（改动前） | 21.7 / 21.0 | 2.0 / 2.4 |
| 32 | 24.9 / 24.1 | 4.9 / 5.0 |
| 48 | 25.6 / 28.5 | 5.4 / 6.0 |
| 61（默认 = 核数/2） | 24.2 / 24.9 | 6.3 / 5.9 |
| 122（占满每一个核） | 13.5 | 4.8 |

也就是 prefill 约 +15%、decode 约 2.8×。默认宽度**只取可用核数的一半**而不是全部，
这是有意的：池里的工作线程在两次任务之间是自旋的，而 CPU 路径的其余部分仍然使用
ThreadPool，因此一个占满每个核的池会把它自己正在等的那部分工作饿死。122 线程时这表现为
**预填充**回退（13.5，而关闭线程池时为 21.7 / 21.0），而解码仍然优于关闭线程池的基线
（4.8，而基线为 2.0 / 2.4）。61 宽的默认值其实就是整体最好的一行：它在两个维度上都优于
122 宽那一行；相对 48 宽那一行，它让出一点 prefill，换来相当或更好的 decode。可用 `TS_CPU_THREADS`、`TS_CPU_DECODE_THREADS`（解码规模步上的宽度）、`TS_CPU_POOL`、`TS_CPU_SPIN`、
`TS_CPU_TASK_BYTES` 与 `TS_CPU_TASKS_PER_WORKER` 调节（见
[环境变量矩阵](docs/env_var_feature_matrix_zh-cn.md)）。

**GEMM 与 SIMD 内核。** 量化权重（Q4_K、Q5_K、Q6_K、Q4_0、Q5_0、Q8_0）现在走多行 int8 GEMM：每两行权重
只解码一次，供所有激活行使用（AVX-512BW 8x2 与 AVX2 4x1 寄存器分块）；F16 / BF16 / F32 以及只能反量化的
类型走浮点面板 GEMM。`Ops.Addmm` 背后的 F32 matmul 使用打包、按缓存分块的 SGEMM（AVX-512 8x32、AVX2 6x16、
可移植回退），逐元素、norm、softmax 与 RoPE 算子使用 Vector512 / Vector256 内核；`TensorSharp.Models` 把
Core 的并行循环绑定到同一个工作线程池。Qwen-Image-2.1 在这个后端上获得了托管流水线（见下文）；DiffusionGemma
与 Gemma 4 一样，在这里运行于共享解码运行时的托管执行器之上。在 i7-11800H（8 核 16 线程、AVX-512、32 GB）上实测：

| 负载 | 此前的 `cpu` | 现在的 `cpu` | `ggml_cpu` |
|---|---:|---:|---:|
| Qwen-Image-2.1 256×256、2 步 | 拒绝加载 | 24.6 s | 36.1 s |
| Qwen-Image-2.1 512×512、Pruna 5 步 LoRA | 拒绝加载 | 169.6 s | 295.7 s |

在探针的质量集合上，Jev 的全部 36 个标签判定与 `ggml_cpu` 一致。Qwen-Image 图像与 `ggml_cpu` 的图像相比，
PSNR 为 42.0 dB（256×256）与 31.4 dB（512×512）；`ggml_cpu` 会把激活量化到 8 位，托管 Transformer 不会。
`TS_CPU_DISABLE_AVX512=1` 在 AVX-512 主机上运行
AVX2 内核；要模拟只有 AVX2 的主机，请用 `DOTNET_EnableAVX512=0`（.NET 10 会忽略 `DOTNET_EnableAVX512F=0`）。
AVX2 内核没有在只有 AVX2 的硬件上跑过；ARM64 与不支持 AVX2 的 x64 走可移植路径，也没有在这类主机上跑过。

**`ModelBase` 加载器中的零拷贝量化权重。** `BackendType.Cpu` 曾是 `CanUseFileMappedQuantizedWeights` 里唯一
缺席的后端，因此只有它在加载时把每一个量化张量都复制进一块新申请的匿名内存，而不是像
所有 GGML 后端那样直接绑定 GGUF 的映射。现在它也是零拷贝绑定——`ManagedQuantizedOps`
通过裸指针读取权重、从不写入——并且加载器会把这个拆分打印出来，例如 GLM-5.3-Flash
UD-Q2_K_XL：

    Quantized: 103255 MB (103255 MB file-backed), F32: 983 MB

凡是以前会被复制一份的权重都受益，而量化的大 checkpoint 受益最明显：上面这个模型从一次
**永远加载不完**的过程（常驻内存 412 GB 且还在涨）变成了 **约 48 秒**，其中大部分还是页
缓存预读的时间。嵌入编码器使用独立加载器，持有紧凑的量化数组，并重排支持的投影；见[嵌入执行](docs/embeddings_zh-cn.md#bertxlm-r-的托管-cpu-执行)。

**`IQ2_XS` / `IQ4_XS` 与直接的 i-quant 点积。** `ManagedQuantizedOps` 新增了 `IQ2_XS`
与 `IQ4_XS` 的托管反量化实现（对着 ggml 自己的 `dequantize_row_*` 校验过），并把它们加入
CPU 的量化存储矩阵，因此这两种类型的权重会保持量化，而不是在加载时展开成 F32——对
GLM-5.3-Flash UD-Q2_K_XL 而言那是 765 GB，这也是那次加载只会一直涨而不是干脆失败的原因。
同时还新增了直接的 `IQ2_XS x Q8_K` 与 `IQ3_XXS x Q8_K` 点积内核，带 AVX2 路径
（`VecDotIq2XsQ8KAvx2`、`VecDotIq3XxsQ8KAvx2`）；在此之前这两种类型都会落到通用的
“把整行反量化进临时缓冲再点积”的路径上。这些改动是整个后端范围的，不是 GLM 专属：
`--backend cpu` 上的任何模型都适用。

有一个值得记一次的坑，因为它不会自己暴露出来：ggml 把一个常数折叠进了某些 i-quant 点积
的**结果**里——`IQ2_XS` 是 0.125，`IQ3_XXS` 是 0.25，`IQ3_S` 是 1.0——而不是折进每个块的
scale。漏掉它就是 8 倍的误差，而且不会崩溃，只会产出看起来很流畅的垃圾。

**`--backend cpu` 上的 GLM-5.3-Flash。** `glm5next` 起初在纯 C# 路径上加载不了，随后是跑
不起来；四处修复（其中三处是静默的，而不是一个干净的报错）让它的文本推理能跑：NoPE MLA
（GLM-5.3-**Flash** 的 `rope.dimension_count = 0`，因此任何地方都没有 rope 半边，压缩后的
latent **就是**整行 cache，而 GLM-5.2 的路径会去切一个零宽度的切片；非 Flash 的 GLM-5.3
仍然有 rope——base 8e6、`n_rot` 64——走的还是 GLM-5.2 那条路径）、一处要求 45 个主干层全部
带 `attn_k_b` / `attn_v_b` 的 MLA 吸收检查（而 `glm5next` 只有 12 个全注意力层带，且从第
3 层才开始），以及上面那两个加载器问题。在 122 核机器上实测，22 token 提示词、输出 16 个
token（单位 tok/s）：

| | prefill | decode |
|---|---|---|
| `cpu`，标量 i-quant 点积 | 0.9 | 0.4 |
| `cpu`，AVX2 i-quant 点积 | 3.1 | 1.6 |
| `ggml_cpu`，同一个文件、同一台机器 | 17.7 | 3.9 |

也就是 prefill 比 `ggml_cpu` 慢约 5.7×、decode 慢约 2.4×。约 89% 的时间花在 MoE 专家路径
上——每个 token 要跑 8 个专家 × 3 个矩阵 × 45 层的小矩阵乘——而它落在 `Linear` 计时桶
**之外**，所以内置的耗时分解会把它记成 “Other”；那并不是无处归属的额外开销。

**这条路径不宣称是 parity。** 与 `ggml_cpu` 相比，prefill 的 logits 余弦是 **0.9567**
（词表宽 154880；用 `TS_DUMP_LOGITS` 对比，当时它导出的还是第一次非预热 forward 的 logits；
现在导出的是决定第一个生成 token 的 logits，即提示词的最后一行）。贪心解码的文本不一样，是因为原生路径最高的两个 logit 只差 0.11，而
托管路径把它们排反了，原生选中的那个在托管路径里落到第 2 位。这与 2 bit 下专家选择的敏感
性是吻合的——也正是让 `TS_BATCHED_FUSED_DECODE=0` 适合做严格串行路径 A/B 的那个效应——但这**并没有**被证明就
只是这个原因：0.96 低于更高精度 checkpoint 预期能给出的 ~0.999，而当时没有更高精度的
GLM-5.3-Flash GGUF 可以拿来做对照。请把托管路径当成一个用来做 A/B 的参考实现，而不是逐位
一致。本小节的每一个数字都属于 `glm5next`：非 Flash 的 GLM-5.3 在托管路径上没有任何实测。
→ [GLM 卡片](docs/models/glm_zh-cn.md#--backend-cpu-上的-glm-53-flash)

**`--backend cpu` 上的 DeepSeek V4.1 Flash。** `deepseek41` 跑在纯 C# 的
`DeepSeek4CpuExecutor` 上——不用 ggml、不用任何原生库、也不用 GPU，因此这套架构在任何能跑
.NET 的地方都能跑起来。这个托管执行器把 V4.1 的整张计算图都实现了：ratio-1 与 ratio-2 的
块压缩器、共享的压缩缓存与 indexer 缓存（含 lightning indexer 的 top-k）、候选块剪枝、
主机映射的 Engram 表（每次只取出一行 256 个值）、延迟的超连接门、共享专家，以及 checkpoint
自带的训练好的缓存量化（原始行 FP8 E4M3、indexer MXFP4、压缩缓存 NVFP4）。它由
`InferenceWeb.Tests.Dsv41CpuExecutorTests` 对着独立的 PyTorch oracle
`eng/dsv41-reference.py` 卡在 `atol=rtol=2e-5`，并要求贪心 argmax 完全一致，覆盖一次性
prefill、1/3/5/8 的分块 prefill（每个位置都检查）与 reset。这道门有两条必须一起带上的前提：
它是**夹具规模**的——五层、hidden 256、16 token 的 F32 合成模型，所以它证明的是与 oracle
的架构一致性，而不是真实 246 GiB Q2_K 权重上的 CPU/CUDA 一致性——而且不设
`TS_DSV41_FIXTURE_DIR` 时这些测试会**静默返回**。Direct CUDA 引擎的第 0 层 trace 就是把这个
托管执行器当作钉住的基线，两者的 `blk00_raw_k` 逐位相同。

与 `--backend ggml_cpu` 一样，这是一条**正确性与可移植性路径，而非服务路径**。完整 V4.1
checkpoint 在这条路径上的吞吐、加载时间与常驻内存从来没有被测过，所以上面那张线程池宽度表
（gemma-4-E4B，通用 CPU 线程池，用 `TS_CPU_THREADS` / `TS_CPU_SPIN` 扫出来的）说明不了 V4.1
的任何事情，而且也没有 V4.1 的数字可以补上去。它没有按序列的 slot，也没有多轮 KV 前缀复用，
因此每一次分叉的对话轮都要重新 prefill，并发请求则排队串行。Engram 配置直接从 GGUF 读取。
`TS_DSV4_THREADS` 在这个后端上默认取 `ProcessorCount`，而不是别处的 min(核数, 32)；
`TS_DSV4_CPU_TRACE_DIR` 写出的逐张量文件与 `eng/dsv41-reference.py --output` 写出的完全同名
同形，因此两个目录可以逐张量地 diff；而 `TS_DSV41_ENGRAM_WARM` / `_THREADS` / `_RANDOM`、
`TS_DSV41_SPARSE_FA` 与 `TS_DSV41_COMPACT_RAW_GATHER` 只对原生加载器有效，在这里
是**失效**的。图像与视频在这个后端上**跑不了**——视觉伴随模型是原生 ggml 组件，
`LoadVisionEncoder` 会抛异常，所以卡片里“视觉伴随模型会跟随文本模型落到同一个后端”那句话说
的是 `--backend ggml_cpu`，不是这条路径。另外，分布式 TP 组、任何草稿模型、
`--tp N`，以及取值不为 `0` 的 `TS_DSV41_ENGRAM_DEVICE`，都会在读取任何权重之前被
拒绝。对外宣称的 1M 上下文在这里也到不了：`MAX_CONTEXT` 默认被压到 65,536，而压缩缓存的每
一行都住在主机内存里。`--backend ggml_cpu` 与 `--backend cpu` 是**两条不同的路径**——前者是
跑在标量 ggml CPU 内核上的原生计算图，后者是这个完全不含 ggml 的托管执行器。
→ [DeepSeek V4.1 卡片](docs/models/deepseek41_zh-cn.md#在-ggml-cpu-后端上运行)

**共享的 direct 原语。** `BackendType.Cuda` 与 `BackendType.Cpu` 背后那套不依赖 ggml 的
执行原语本来就与模型家族无关，因此 `WanDirect{Context,Linear,Ops}` 已迁到
`TensorSharp.Models/Direct/DirectOps.cs`，改名为 `Direct{Context,Linear,Ops}`，现在由 Wan
视频网络与 MiniMax-H3 共用。`DirectOps` 的行循环走的是同一个线程池，因此 Wan 的
CPU 路径也一并受益。CPU 上的 `DirectLinear` 也不再在加载时把量化权重
展开成 F32：它保留 GGUF 的存储类型，直接调用
`ManagedQuantizedOps.AddmmQuantizedToFloat32`。在 Wan 上实测（256x160x5f、1 步、
`--backend cpu`）：**80.9 秒对 121.4 秒**，权重内存少 **4 倍**；与原生 `ggml_cpu` 的渲染
结果相比是 43.51 dB，而旧路径是 43.39 dB——略微*更接近*原生，而不是质量回退。
F16/BF16/F32 权重仍走普通 GEMM。

**`--backend cpu` 上的 MiniMax-H3。** MiniMax-H3 曾是唯一没有纯 C# 路径的视频生成模型——
它的每一个阶段都是无条件的整模型原生 ggml 调用。现在它有了：
`MiniMaxH3Direct{DiT, TextEncoder, VideoVae, AudioVae, VisionEncoder,
VideoVaeEncoder3D, AudioVaeEncoder}`，由一个谓词（`MiniMaxH3Model.UsesDirectBackend`）
选中。t2v、i2v、fl2v 以及参考条件（图片、片段、音轨）在那里都能跑。Wan 与
DiffusionGemma 本来就有纯 C# CPU 路径，覆盖面没有变化。Qwen-Image-2.1 现在也有了：`--backend cpu`
用托管代码运行它的 Transformer、文本编码器、视觉编码器、VAE、LoRA 插件与前缀 KV 缓存
（[模型卡](docs/models/qwenimage21_zh-cn.md#纯-c-cpu-后端--backend-cpu)）；在 GGML 后端上它运行整张 GGML 计算图。

在相同输入、固定 `--diffusion-seed`（256x160、5 帧、1 步）下与 GGML 路径对比。其中
*对照*一列是 GGML **和它自己**比——它自带的 flash 内核对上它的显式 softmax 回退
（`TS_H3_NO_FLASH=1`）——这才是“两个都正确的实现之间可以差多少”的标尺：

| 路径 | 托管实现 vs GGML（余弦） | 对照（余弦） | 渲染 PSNR |
|---|---|---|---|
| 仅文本编码器（64 层，32B Q4_K_M） | 0.99999899 | —— | —— |
| t2v | 0.998740 | 0.997032 | 31.95 dB（对照 28.17 dB） |
| i2v（3D VAE 编码） | 0.999897 | —— | 34.87 dB |
| ref-audio（音频 VAE 编码） | 0.999410 | —— | 35.27 dB |
| ref-image（视觉塔） | 0.998554 | 0.999275 | 28.80 dB（对照 30.80 dB） |
| 仅视觉塔输出 | 0.999919 | 0.999952 | —— |

t2v、i2v 与 ref-audio 和 GGML 的吻合程度，比 GGML 自己那两个注意力内核彼此之间还
要高。**视觉塔是例外**：它的残差约为对照的 1.4 倍，而不是低于对照。在 737k 个元素
上余弦 0.9999，说明结构是对的，但这个残差还没有解释清楚——关掉 flash 反而让吻合度
*更差*，所以原因不是 F16 的 K/V 转换。这一条不宣称是 parity。

DiT 与 GGML 并非逐位一致，也不可能一致：（用此后已退役的 `TS_H3_DIT_LAYERS`）在两条路径上同时截断
主干，前 25 层 1-余弦约 1e-5，之后是**非单调**的放大（深度 40 处 1.15e-3、44 处
1.5e-4、50 处 1.26e-3）——非单调正是排除 bug 的依据。

速度是有输有赢而不是一律更慢，`--backend cpu` 对 `ggml_cpu`、同一段片段：t2v 69 秒
对 14 秒，i2v 70 秒对 176 秒，ref-audio 63 秒对 71 秒，ref-image 112 秒对 20 秒。视觉
塔是托管路径里最贵的那个阶段。这些测量早于扩散运行时；运行时在每个后端上把 DiT 作为每步一个图程序运行，转储与截断开关随
已退役的管线删除，`TS_H3_NO_FLASH` 仍保留。

## 张量并行与分布式推理

TensorSharp 支持**张量并行（TP）**——按 Megatron-LM 列/行并行范式把单个模型切
分到多张 GPU 上——以及**分布式（多节点）张量并行**，让 TP 跨越多台通过 TCP 点
对点网络互联的机器。

每个 transformer block 依次执行：列并行投影（QKV、gate/up，按输出头或中间维度
切分到各 GPU）→ 各 GPU 独立完成注意力或激活计算 → 行并行投影（output、down），
随后由一次 AllReduce 把隐藏状态重新汇聚。归一化层、词嵌入与 LM head 在各 rank
上复制。

**两种多卡模式，二者并不是一回事。** 张量并行把每一层*内部*的权重切片，并为此每层
付出一到两次 AllReduce 来重新汇聚：每个 rank 都参与每一层的一部分计算，因此这种模式
可能同时买到容量与延迟。**按层切分**则是给每张 GPU 一段连续的*整层*：不切分任何权重，
不发起任何集合通信，各张卡是轮流处理同一个 token 而不是一起处理它。因此按层切分是一项
**容量**特性——它解决的是“单卡装不下的模型怎么跑得起来”——不应指望它提升吞吐。各架构
分别用哪一种：

| 架构 | 多卡模式 |
|---|---|
| Mistral 3、Hunyuan Dense（共享解码运行时） | 在 `cuda`、`ggml_cuda`、`ggml_vulkan` 上支持 `--tp T`、`--layer-split P` 以及两者组合（混合：P 个整层阶段，每个阶段 T 张 GPU）；每种放置下并发请求都保持批处理（[统一执行](docs/design/unified-execution.md)，英文） |
| Qwen 3.5/3.6-family（`qwen35`、`qwen35moe`） | `--tp N`：该家族自己的张量并行（按 rank 的融合计算图；并发请求逐个服务）。`--layer-split P` 与 `--tp T --layer-split P`（混合）在 `cuda`、`ggml_cuda`、`ggml_vulkan` 上（单进程）：由共享解码运行时提供，保持批处理；仅文本、不支持 `--draft-model`，每 token 比单设备融合计算图慢（见 [qwen35_zh-cn.md](docs/models/qwen35_zh-cn.md#13a-多-gpu-放置)）。Bonsai2 与带 NVFP4 sidecar 的 MoE checkpoint 在这些放置下被拒绝 |
| Gemma 4、Muse-Glimmer（上限 `--tp 2`） | 张量并行，用 `--tp N` 显式开启 |
| GPT OSS（`gptoss`、`gpt-oss`） | 在 `cuda`、`ggml_cuda`、`ggml_vulkan` 上使用共享解码运行时的放置：`--tp N`（按 rank 的计算图：注意力按头切分、sinks 随之切分，每个专家按宽度切分；gpt-oss-20b 只接受 `--tp 2`，因为它的 MXFP4 down 行为 90 个块）与 `--layer-split N`（整层阶段），两者都保持批处理。`--tp` 与 `--layer-split` 组合尚不支持，`--tp` 下拒绝 `--n-cpu-moe`。只在模拟设备上覆盖过（[模型卡片](docs/models/gptoss_zh-cn.md)） |
| Nemotron-H（`nemotron_h`、`nemotron_h_moe`、`nemotron_h_omni`） | 在 `cuda`、`ggml_cuda`、`ggml_vulkan` 上使用共享解码运行时的放置：`--tp N`（按 rank 的计算图；Nemotron 3.5 Super VL / Bolt 的注意力层只有 2 个 KV 头，上限 `--tp 2`）与 `--layer-split N`（整层阶段），两者都保持批处理。`--tp` 与 `--layer-split` 组合尚不支持，`--tp` 下拒绝 `--n-cpu-moe`。只在模拟设备上覆盖过，没有记录到多 GPU 运行（[模型卡片](docs/models/nemotron_zh-cn.md#8-服务机制)） |
| Muse Spark（`muse-spark`） | 两种模式都由原生整模型执行器运行。在 GGML CUDA / Vulkan 上用 `--layer-split N`（最多 16 张 GPU）做本地整层放置，专家栈按每张 GPU 规划；专家栈全部在 CUDA GPU 上时，一个提示的 prefill 以流水线方式分布到各 GPU。GGML CUDA 上的 `--tp N` 通过上游 ggml 的 meta 后端（llama.cpp `-sm tensor` 所用的机制）把每层切分到 N 张 GPU（最多 16 张，即 KV 头数），仅限单节点。`TS_MUSE_SPARK_NATIVE=0` 以及 Vulkan 上的 `--tp N` 改选逐算子路径的注意力头与整专家张量并行。在十张 A40 上，按层切分的 4K token 提示 prefill 为 llama.cpp 对应模式的 2.07 倍，`--tp 10` 的 decode 为 1.40 倍（[报告](docs/perf/muse-spark-vs-llama-cpp.md)，英文）。两种模式不能组合 |
| MiniMax-M3.1（`minimax-m3`） | 两种模式都由原生整模型执行器运行，仅限 `ggml_cuda`。`--layer-split N`（最多 16 张 GPU）放置连续的整层，把一个提示的 prefill 以流水线方式分布到各 GPU，并支持主机专家（`--n-cpu-moe N`、`TS_MINIMAX_M3_CPU_MOE=auto`）。`--tp N`（2 到 16 张相同型号的 CUDA GPU，仅单节点）在上游 ggml 的 meta 后端上运行执行器：由于只有四个 KV 头，注意力、稀疏注意力索引器以及 K/V/索引键缓存在每张 GPU 上镜像，稠密、路由与共享专家 FFN 沿隐藏维切分，输出头按词表行切分，每层一次 all-reduce。它拒绝主机专家与 DSpark 草稿器。在八张 A40 上，`--tp 8` 深度 0 的 decode 为 35.7 tok/s，按层切分的 32K token 提示 prefill 为 1,544 tok/s，llama.cpp 为 240（[性能数据](docs/benchmarks_zh-cn.md#八张-a40-上的-minimax-m31-flash)）。两种模式不能组合 |
| Bonsai2 27B（带 PRISM Hadamard 变换的 `qwen35`） | 单设备——加载器拒绝 `--tp` |
| Qwen-Image-2.1（`qwen_image`） | 只对扩散 Transformer 做张量并行，在 `ggml_cuda` / `ggml_vulkan` 上用 `--tp N` 显式开启（N 必须整除其 32 个注意力头）；文本编码器、视觉编码器与 VAE 留在第一张 GPU 上，多节点组会被拒绝 |
| GLM-5.2（`glm-dsa`） | 用 `--layer-split N` 显式选择本地整层放置；`--tp N` 会把它换成原生本地单进程张量并行 |
| GLM-5.3（`glm-dsa`） | 用 `--layer-split N` 显式选择本地整层放置；`--tp N` 会把它换成 GGML GPU 后端上的原生本地单进程张量并行，此时 KV 与 indexer 缓存每个 rank 各存一份，跨节点的 `--tp-node-id` / `--tp-peers` 则在建模型之前就被硬性拒绝。`--tp N > 1` 的配置从未被实测过——唯一记录下来的算术是一次装不下：`--tp 8` 每个 rank 需要 41.7 GiB，而卡只有 46 GB |
| GLM-5.3-Flash（`glm5next`） | 用 `--layer-split N` 显式选择本地整层放置；`--tp N` 在 GGML GPU 后端上选择原生本地张量并行 |
| DeepSeek V4 Flash | 用 `--layer-split N` 显式选择本地整层放置；`--layer-split N` 只限制这次切分用几张卡 |
| DeepSeek V4.1 Flash | `--layer-split N` 选择本地整层放置。GGML CUDA 上的实验性 routed-MoE TP 使用 `--tp N`；不支持注意力 TP 与分布式组。两种模式不能组合。 |
| Hunyuan Dense（`hunyuan-dense`）、Mistral 3 | 共享解码运行时：在 `cuda`、`ggml_cuda`、`ggml_vulkan` 上支持 `--tp T`、`--layer-split P` 及两者组合（混合：P 个整层阶段、每段 T 张 GPU）；每种放置下并发请求都保持批处理 |
| DiffusionGemma、LTX 2.5、Wan 2.1/2.2、MiniMax-H3 | 仅支持单设备；启动时拒绝 `--tp N > 1`、`--layer-split N > 1` 与分布式组。 |
| Qwen 3.8 Flash Next（`qwen4exp`） | 共享运行时的两种放置，彼此独立（`--tp` 与 `--layer-split` 同时使用会被拒绝）：`--tp N` 在 `cuda` 与 `ggml_cuda` 上运行按 rank 的计算图（注意力与 GDN 头、专家宽度切分；超连接混合器、PLE 与 QSA 索引器复制；不能整除它们的并行度在加载时被拒绝；不支持主机专家），`--layer-split N` 在 `ggml_cuda`、`ggml_vulkan` 与 `cuda` 上按整层放置。ggml 的执行器只在 CUDA 上运行按 rank 的图，因此这个只以图运行的模型族在 `ggml_vulkan` 上没有 `--tp`。跨节点运行限 `ggml_cuda`。运行时接管以来两者都未在 GPU 上测量；见[模型卡片](docs/models/qwen38-flash-next_zh-cn.md#多-gpu) |

启动时会打印实际跑的是哪一种模式，因此不必从 `nvidia-smi` 去猜。

**本地 TP** 在单个进程内运行。在 Direct `cuda` 后端上，由一个线程向所有 GPU 下发
命令，真正的并行由 CUDA stream 提供；在 GGML 后端上则由一个 rank 工作线程池并发
驱动各张 GPU——因为 GGML 的一次算子调用同时完成提交与同步。用 `--tp N`
（`TensorSharp.Cli` 与 `TensorSharp.Server.Host` 均支持，或 `TENSORSHARP_TP_DEGREE=N`）
启用；`TENSORSHARP_TP_DEVICES=0,2` 可指定各 rank 对应的物理 GPU。

**分布式 TP** 通过点对点 TCP 网格跨机器扩展。每个节点运行自己的进程、管理自己
的本地 GPU；AllReduce 是分层的——先在节点内做本地 P2P 归约，再由各节点代表之间
走 TCP，最后广播回来——因此只有 `1/tp_local` 的数据需要穿过网络。用
`--tp-node-id` 与 `--tp-peers`（或 `TENSORSHARP_TP_NODE_ID` 与
`TENSORSHARP_TP_PEERS`）启用。服务端可以作为节点 `0` 加入这样的集群——即负责采样
并对外提供 HTTP 的 driver——其余节点各运行一个 `TensorSharp.Cli` worker。

针对异构层的架构专属策略：

| 架构 | 策略 |
|---|---|
| 稠密 transformer（Mistral 3） | 标准列/行并行 QKV + FFN |
| MoE（GPT OSS、Nemotron-H） | 专家切分——每张 GPU 持有每个专家权重的 `1/tp`；router 复制 |
| GGML 上的 MoE（Qwen 3.5/3.6） | 专家并行——整个专家在各 GPU 之间划分（每个 rank 拿 256 选 128），因此每个 rank 每个投影仍是一次批量 `ggml_mul_mat_id` 调度；shared expert 仍按 Megatron 方式切分 |
| GGML 上的 MoE（Gemma 4） | 在**每个专家内部**按 Megatron 方式切分（gate/up 列并行、down 行并行），使融合的整模 MoE 主干内核仍能使用全局专家 id；专家求和成为该层的第三个行并行 AllReduce 点。`TS_GEMMA4_TP_FUSED_MOE=0` 可回退到逐算子的整专家路径 |
| GatedDeltaNet SSM（Qwen 3.5/3.6） | 块循环 V-head 分配——各 rank 在自己的 V-head 子集上运行常驻本卡的打包 GDN 内核，delta/conv 状态相互独立；循环路径无需跨 rank 通信 |
| Mamba2 SSM（Nemotron-H） | 按连续的 SSM group 块切分：每个 rank 持有自己 group 的 `ssm_in` 行、conv/SSM 状态与 head，以及一个 `ssm_out` 列块（其局部结果做归约），因此量化行不会在块内被切开 |
| GGML 上的 MLA / KDA + 稀疏注意力 MoE（GLM 5.x；原生 TP 仅支持本地单进程） | GLM-5.2 与 GLM-5.3（同为 `glm-dsa`）切 MLA head 与每个路由专家内的隐藏行，而 router、norm、indexer、共享专家、稠密层与 embedding 保持复制；GLM-5.3 在 `--tp N > 1` 下没有任何实测数据。GLM-5.3-Flash 还会切 KDA head 并让每个 rank 持有对应的递归状态，MLA head 与路由专家隐藏行则用同样的切法。注意力局部输出会在非线性 Sinkhorn 超连接之前归约。在 GLM-5.3-Flash 满足条件的分段快路径上，路由 MoE 局部输出先归约，随后每个 rank 在本地计算并加入其复制的共享专家；超连接、池化 indexer、router、norm、稠密层与 embedding 也保持不切分并按 rank 执行，output norm / LM head 留在 rank 0。CPU MoE、tracing、部分 `TS_GLM_TP_SHARD` 切分、超额 rank 或缺少原生超连接内核时选择组合调度器回退，其中共享专家只在 rank 0 运行一次。分段快路径以 Flash 这个布尔位为门控，因此对非 Flash 的 GLM-5.3 不适用 |

TP 可运行在 `cuda` 后端以及 GGML CUDA / Vulkan 后端（`ggml_cuda`、`ggml_vulkan`）上；MLX 为单设备。在 GGML 后端上，每个 rank 拥有自己 GPU 上的 ggml 后端、权重分片与 KV 缓存，跨 GPU AllReduce 走 ggml-cuda 的集合通信（可用时用 NCCL），小载荷则在主机内存中归约。**TP 下 CUDA 图捕获保持开启**——一个张量并行 token 是几十次按 rank 的小提交，重放它们值约 45% 的 decode 吞吐（4×A40：Qwen 3.5-9B `--tp 4` 从 88 → 128.5 tok/s，Qwen 3.5-35B-A3B `--tp 2` 从 71.3 → 104.1，后者正是 TP 输给还是赢过单卡的分界线）。用 `TS_GGML_TP_CUDA_GRAPHS=0` 关闭。集合通信的选择靠实测而非能力标志位：启动时该组会验证所宣称的设备对之间的 peer copy 是否真的把数据送到，以及一次真实的 NCCL AllReduce 能否完成，然后选出通过检验的最快传输。有些主机（常见于虚拟化云实例）宣称支持 peer access 却从不兑现，此时会保留 NCCL 集合通信但禁用 peer 传输，而不是干脆放弃它——这在超过两张卡时尤为重要，因为那里用不上 pinned-host 流水线，替代方案是每个层边界都经主机内存归约（4×A40 实测：Qwen 3.5-9B Q8_0 decode 53.5 → 75.1 tok/s）。GGML 上的 TP 同时带来**容量**与**延迟**收益：融合的按 rank block 计算图（注意力、稠密 FFN、MoE 主干、GatedDeltaNet）取代了逐算子前向，在 2× RTX 2000 Ada 上 `--tp 2` 的 decode 达到单卡的 **1.39×**（Gemma 4 E4B Q8_0，51.7 对 37.3 tok/s）与 **1.06×**（Qwen 3.5-9B Q8_0），且 Gemma 4 的输出与单卡逐字节一致；单卡装不下的模型则只能靠 TP 运行（Qwen 3.5-35B-A3B IQ4_XS 共 16.6 GB，拆到两张 16 GB 卡上，prefill 184 tok/s、decode 18 tok/s）。完整测量数据见 `TENSOR_PARALLELISM_PLAN.md`（Stage 1b 与 1c）。这能推广多远，取决于互连带宽以及一层里究竟有多少能拆：在没有 NVLink 的主机上，每层两次 AllReduce 会成为瓶颈——GLM-5.2 UD-IQ2_XXS 在 3× RTX PRO 6000（PCIe）上 `--tp 3` 为 pp2048 505.6 / tg64 17.6 tok/s，而单机按层切分是 915.9 / 43.9，并且每个 rank 都要各自持有一份全长缓存，能装下的上下文从 342,272 掉到 91,136 token。那里的 TP 是**容量**特性而非延迟特性；它还改变了归约顺序，因此在 2-bit MoE 上，对着录制的 llama.cpp 金标准，按层切分复现 5/6 条提示，而 `--tp 3` 只复现 3/6。（对照同一后端上运行的 llama.cpp，按层切分为 6/6。）TP 下的批处理 /
连续批处理前向目前实现于 Mistral 3；其他家族（包括 MoE 模型）在 TP 下回退到按序列前向。

**Qwen 3.8 Flash Next 的多 GPU 模式。** `--tp N` 在 `cuda` 与 `ggml_cuda` 上运行共享运行时的按 rank 计算图；`--layer-split N` 按整层放置（`ggml_vulkan` 上也可）；两者是独立模式。下文与[模型卡片](docs/models/qwen38-flash-next_zh-cn.md#多-gpu)中的测量来自已移除的 `Qwen4ExpModel`，它的 `--tp` 只切分 FFN（实测的 2× A40 UD-IQ4_XS 场景中，其 TP2 比按层切分慢：prefill 慢 17.5%，decode 慢 28.4%）。

**历史按层切分测量。** 在已移除的 `Qwen4ExpModel` 上，`--layer-split N` 跑的是按层切分而不是
张量并行：它的权重一个都不切分，它的
decode 是每个 token 一张持久化的单设备 GGML 图，而它的 GDN / PLE 递归状态存放在由单个
后端持有的设备缓冲里。这也是 llama.cpp 对这个架构提供的同一种（也是唯一一种）多卡模式
——`-sm row` 拒绝加载它。

在 2x A100-80GB 上用 Qwen3.8-Flash-Next-UD-Q2_K_XL（73.4 GiB）实测：

- 单卡与双卡的贪心输出**逐字节一致**（SHA-256 相同）；
- 显存 24.2 GB + 26.2 GB——大致每张卡放一半模型，而不是全部压在一张卡上；
- 吞吐不变：prefill 约 1520-1550 t/s，decode 约 56 t/s，两边都一样。作为参照，同一台机器
  上的 llama.cpp：单卡 pp1536 1094 / tg128 61.2，双卡 `-sm layer` 1200 / 61.5——也就是说
  llama.cpp 从第二张卡上同样只拿到约 10% 的 prefill 收益、decode 基本为 0。

DiffusionGemma、LTX 2.5、Wan 2.1/2.2 与 MiniMax-H3 仅支持单设备。
不支持的多 GPU 请求会在启动时失败；`--tp` 与 `--layer-split` 都不会静默回到单卡。

本地集合通信优先使用 CUDA 点对点（P2P）DMA，但启动时会对每一对支持 P2P 的设备
做一次往返自检，任何回读数据损坏的设备对（在部分 L4 PCIe 拓扑上出现过）都会被
永久降级；因此在 P2P 不可用的主机（A16 vGPU 配置、大多数消费级显卡）上会自动改
走主机内存中转。诊断开关：`TENSORSHARP_TP_DISABLE_P2P=1`（所有跨 GPU 拷贝一律走
主机中转）与 `TENSORSHARP_TP_HOST_ALLREDUCE=1`（本地 AllReduce 在 CPU 上完成）。
多节点的连接与接收窗口分别由 `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS`（默认
120 秒）与 `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS`（默认 300 秒）控制。

服务端还支持可选的 **Redis 共享状态**：Redis 支撑的 Responses API 存储
（`--redis-url` 或 `TS_RESPONSES_STORE_REDIS_URL`）用于持久化响应。Redis 不保存任何 KV 状态。

完整配置参考与示例：[用法 → 张量并行与分布式推理](USAGE_zh-cn.md#张量并行与分布式推理)。

## 工具调用 / 函数调用

模型可以调用用户定义的工具并参与多轮工具调用对话。将工具定义为 JSON 格式，通过 `--tools`（控制台）或 API 中的 `tools` 参数传入。

各架构使用各自的工具调用格式：

- **Nemotron-H：** Reasoning-128K（8B/47B）使用 Nemotron 家族约定 `<TOOLCALL>[{"name": "...", "arguments": {...}}]</TOOLCALL>`，`<TOOLCALL>[read_file(path="notes.txt")]</TOOLCALL>` 这类 Python 风格的调用同样被接受；Nemotron 3 Nano / Omni（ChatML）使用内容为 XML 的 `<tool_call>` —— `<function=NAME><parameter=key>value</parameter></function>`（JSON 形式仍然被接受）
- **Qwen 3.5/3.6-family 与 Qwen 3.8 Flash Next（`qwen4exp`）：** 同样是 `<tool_call>` 块，但内容为 XML —— `<function=NAME><parameter=key>value</parameter></function>`（JSON 形式仍然被接受）
- **Gemma 4：** `<|tool_call>call:function_name{args}<tool_call|>`
- **Muse-Glimmer：** ATEM XML —— `<atem:function_calls><atem:invoke name="NAME"><atem:parameter name="key">value</atem:parameter></atem:invoke></atem:function_calls>`，按 assistant 的 `to=` 接收方头部路由
- **Muse Spark：** 与 Muse-Glimmer 相同的 ATEM XML 与 `to=` 路由，解析时启用其 commentary 通道
- **MiniMax-M3.1：** 命名空间 XML——`]<]minimax[>[<tool_call>` 内每次调用一个 `]<]minimax[>[<invoke name="NAME">`，每个参数一个 `]<]minimax[>[<key>value]<]minimax[>[</key>` 元素（嵌套对象与数组为嵌套元素）。参数类型像 llama.cpp 的 `peg-minimax-m3` 解析器一样按声明的 JSON Schema 推断。在 `/v1/chat/completions` 上，`tool_choice` 为 `required` 或指定函数时由一个在 `</mm:think>` 之后生效的语法强制，`parallel_tool_calls: false` 只允许一次调用；`auto` 与 `none` 不受约束
- **GPT OSS（Harmony）：** 工具以 TypeScript namespace 形式声明在 developer 消息中，调用通过 commentary channel 输出：`<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{args}<|call|>`
- **DeepSeek V4：** DSML 标记 —— 系统提示词负责讲解语法并携带每个函数的 JSON schema，模型则以 `<｜DSML｜tool_calls><｜DSML｜invoke name="NAME"><｜DSML｜parameter name="key" string="true|false">value</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>` 作答。`string="false"` 表示该参数是 JSON 类型
- **DeepSeek V4.1：** *带空格的* DSML —— `<｜DSML｜ calls>` 与 `<｜DSML｜ invoke name="tool">`，与 V4 不带空格的格式不兼容。在 `/v1/chat/completions` 上，声明的工具由请求级语法强制约束：`tool_choice` 的 `auto` / `required` / `none` / 指定函数，以及 `parallel_tool_calls: false`，都在 token 层面生效；字符串可用 `string="false"` 以 JSON 形式无损传递；不支持的 schema 断言在生成之前以 HTTP 400 拒绝，而不是被悄悄丢弃
- **GLM 5.x：** 逐参数标签的 XML —— `<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`，函数名以裸文本紧跟在开标签之后，每个参数是自成一组的 `<arg_key>` / `<arg_value>`（模板里用 `tojson` 渲染过的值会被解析回数字、数组与对象）

输出解析器（`OutputParser.cs`）会自动从模型原始输出中提取工具调用，与架构无关。Mistral 3、Hunyuan Dense 与 DiffusionGemma 不渲染工具声明；DiffusionGemma 会以 HTTP 400 拒绝携带工具的请求。

在 HTTP API 上，工具调用以各协议自己的形状返回：`tool_calls`（Chat Completions、Ollama）、`function_call` 输出项（Responses；每个调用配一条 `function_call_output` 发回），以及由 `tool_result` 块回答的 `tool_use` 块（Anthropic Messages）。

自带工具的请求按客户端自己的智能体循环（pi、Codex、opencode）处理：除非请求要求，服务端不加入技能、代码或子智能体工具；在没有 developer 角色的模板上把 `developer` 消息按 system 消息渲染；并把 `chat_template_kwargs.enable_thinking` 当作 `think` 开关。`--chat-template-file`（服务端与 CLI）用 Jinja 文件替换 GGUF 的聊天模板 → [自带工具的智能体客户端](TensorSharp.Server.Host/API_EXAMPLES_zh-cn.md#自带工具的智能体客户端picodexopencode)

## Agent Skills（智能体技能）

一个技能就是一个目录，里面放着 `SKILL.md`（YAML frontmatter + 写给模型看的 Markdown 说明），以及这些说明会用到的脚本、参考文档和素材。TensorSharp 扫描一个或多个技能目录（`--skills-dir`，可重复，或 `TS_SKILLS_DIR`；两者都不设时，依次使用从工作目录向上直到最近 Git 根目录的每个现有 `.agents/skills` 目录——由近及远；不在仓库内时只看工作目录——再加上二进制文件旁边的 `skills` 目录，缺失时会自动创建。CLI 上它排在最后；在服务端它同时是上传目录，总是最先扫描（同名时以它为准），即使显式给出 `--skills-dir` / `TS_SKILLS_DIR` 也会保留，显式根目录只替换 `.agents/skills` 默认值。个人或全局技能目录永远不会被导入），把每个技能的一行描述展示给模型，其余内容**只在模型主动索取时才加载**。

按需加载由内置工具承担，它们由 TensorSharp 在进程内自己执行：

- `skills_list()` —— 列出本次对话可达的全部技能，含描述与随包文件路径
- `skills_read(skill, path, offset)` —— 读取某个技能中某个文件的一页；`path="SKILL.md"` 即该技能自身的说明
- `skills_run(skill, path, args)` —— 运行技能自带的脚本。**默认关闭**；`--skills-allow-exec` 才会开启，且开启后**要么在沙箱内运行、要么干脆不运行**（默认即 `--skills-sandbox required`）

在引擎内部应答这些调用，正是这个功能对“完全不了解技能”的客户端也成立的原因：普通的 OpenAI 客户端只要发 `"skills": ["pdf"]`，收到的就是一条已经写完的回复，而不是一个它根本无法执行的工具调用。调用方**自己的**工具则从不会被执行——它们照常回传给调用方。

**技能发现与安装。** 当 `find-skills` 在当前请求中可达、且开启 `--skills-allow-network` 时，`skills_search` 搜索 skills.sh，`skills_inspect` 按不可变的 GitHub 提交检查候选包；可写注册表还会提供 `skills_install`。安装使用已检查的版本，不执行安装钩子、不覆盖已有技能，新技能在同一请求中即可读取。发现流程不依赖 Git、Node 或 shell；执行下载脚本仍需现有运行权限与宿主依赖。17 个随附技能包括 `grill-me`、`grill-with-docs`、`tdd`、`handoff` 与 `find-skills`；桌面专用的 `playwright`、`web-artifacts-builder` 不进入 iOS 包。→ [Agent Skills 指南（英文）](docs/agent_skills.md)

**渐进式披露。** 对既能渲染工具声明、又能解析工具输出的家族，即使显式选中了技能，提示词也只放名称与描述。选择只限定可达范围与偏好；模型通过 `skills_read(skill, "SKILL.md")` 激活技能，并同时得到文件索引。元数据预算约为上下文的 2%，夹在约 1,024–10,000 token 之间。随包文件永远不会内联，内容由 `skills_read` 按 48 KB 分页取回。同一轮中再次读取同一文件时不会重复发送：工具回答该文件自上次读取后未变，模型若在此之后仍再次请求，就会像达到轮数上限时一样被要求直接作答（[详情（英文）](docs/agent_skills.md)）。旧的正文预算（上下文四分之一，约 1,024–48,000 token）只用于无法完成工具闭环的家族回退路径。

**提示词形态。** 该文本块会并入首条 `system`/`developer` 消息，而不是另起一条——这是本仓库所有聊天模板都能正确处理的唯一注入点。它的每一个字节都是“排序后的技能选择”的纯函数：没有时间戳、没有路径、没有计数，因此同一段对话逐轮哈希结果一致，KV 前缀缓存可以从第 0 块起持续命中。

**边界约束。** 模型给出的每一个路径都要经过 `SkillPathGuard`，它同时封堵词法层（`..`、绝对路径、`~`、UNC、盘符限定）、规范化层与**符号链接**三类逃逸，并把每个技能限制在它自己的目录内。ZIP 安装同样让每个条目走这道关卡（zip-slip），按解压后的字节流校验大小，并设置单文件（64 MB）、整包（256 MB）、条目数（4096）与压缩比（200×）上限。

**脚本沙箱。** 开启脚本执行后，子进程在 macOS 上由 `sandbox-exec`、在 Linux 上由 `bwrap` 0.12.0+ 约束——默认禁止联网、无法读取用户主目录、写入仅限工作目录（macOS 上另有共享的 `/private/tmp` 与每用户临时目录，即代码执行一节所述的例外）——此外在所有平台上还有解释器白名单、不经过 shell、清洗过的环境变量（宿主机凭据不会传给脚本）、超时与输出上限。打开 `--code-exec` 时工作目录是共享的请求 / 聊天工作区，否则是逐次临时目录；技能目录本身保持只读。`--skills-allow-network` 是控制技能脚本与原生技能发现的独立联网开关；它既不会开启 `--code-exec-allow-network`，也不会被后者开启。Windows 只能通过 job object 限制进程树，无法约束文件系统与网络，并且会如实说明：每个结果都会写明哪些限制*未被*强制执行。默认的 `--skills-sandbox required` 会在无法约束脚本的主机上拒绝运行，因此 Windows 必须以 `--skills-sandbox preferred` 明确接受较弱隔离。

**模型家族差异。** Mistral 3、Hunyuan Dense 与 DiffusionGemma 不渲染工具声明；没有注册输出解析器的家族也无法完成结构化工具闭环。TensorSharp 会对这些家族收起技能 / 代码工具、内联选中技能正文，并丢弃发现目录。Qwen 3.8 Flash Next（`qwen4exp`）能解析 Qwen 的 XML/JSON 工具调用，完整参与技能、代码工具与子智能体循环。Mistral 3 与 Hunyuan Dense 还会丢弃 `role: "tool"` 消息，所以循环结果改以 user 轮回灌。工具支持必须同时具备声明渲染器与输出解析器；仅支持推理模式并不等于支持工具。

**结构化输出。** 使用 JSON 模式或 JSON Schema 的请求会抑制内置工具循环，并内联选中技能说明，避免内部工具调用打断受 schema 约束的输出。

**浏览器自动化。** `TensorAgent/skills/playwright` 是一个普通的技能包，而不是运行时功能：它的脚本通过 `npx` 运行固定版本的 `@playwright/cli`，模型完全通过 `skills_run` 驱动真实浏览器——导航、填表、快照、截图、数据提取，以及遇到登录或 CAPTCHA 时交给用户接手。没有屏幕或鼠标工具。它需要一个包含该技能的技能根目录、`--skills-allow-exec` 与 `--skills-allow-network`、宿主机上真实的 Node.js / npm / npx，实际使用中还需要 `--code-exec` 加 `--code-exec-allow-install` 与 `--code-exec-allow-network`；在 macOS 上，模型会在工作区写一个 `.playwright/cli.config.json` 来关闭 Chromium 的内层沙箱，因为已受 Seatbelt 约束的进程无法再启动第二层 Seatbelt 沙箱（外层沙箱保持开启）。完整的模型驱动流程记录于 macOS arm64。Windows 支持原生 JavaScript 技能执行器，并在显式无沙箱执行下完成脚本驱动的本地模拟登录/会话检查；这些检查不构成模型行为或用户实际可见性的验证。Linux 分离会话的存活时间仍未验证。TensorAgent 的 iOS 应用包不包含该技能，因为 iOS 不能启动子进程；它仍保留在 `TensorAgent/skills` 中供桌面宿主使用。→ [运行浏览器与原生运行时技能（英文）](docs/playwright_agent.md)

选择技能：

```bash
# CLI
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/gemma-4-E4B-it-Q8_0.gguf \
    --backend ggml_metal --skills-dir ~/skills --skill pdf --input prompt.txt

# 任意聊天 API —— /v1/chat/completions、/v1/responses、/api/chat/ollama（Ollama）、/api/chat（Web UI）
curl -X POST http://localhost:5000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf",
       "messages": [{"role": "user", "content": "把这份对账单里的合计表格提取出来。"}],
       "skills": ["pdf"], "skills_discovery": false}'
```

服务端同时暴露技能注册表本身 —— `GET /v1/skills`、`GET /api/skills`、`POST /api/skills`（上传 `.zip`）、`DELETE /api/skills/{name}`；`/api/models` 会返回一个 `skills` 块（`enabled`、`installable`、`allowScripts`、`count`），供前端判断是否要显示相关控件以及脚本执行是否可用。

完整参考（frontmatter 字段、预算、安全模型，以及 C# 的 `SkillsChatClient` API）见 [Agent Skills in TensorSharp](docs/agent_skills.md)。可直接取用的开源技能：<https://github.com/anthropics/skills>。

## 子智能体（Sub-agents）

能调用工具的模型可以把一个请求拆给若干有上限的子智能体。宿主会加入五个协调工具——`spawn_agent(task_name, task, agent_type?)`、`wait_agent(agent_id?, timeout_ms?)`、`send_input(agent_id, message)`、`close_agent(agent_id)` 与 `list_agents()`——并把一小段协调说明并入首条 system 消息。是否把一块足够大、相互独立的工作委派出去由模型决定，宿主从不强制生成子智能体。每个子智能体使用同一个已加载模型与父请求的生成设置，只从父请求的 system/developer 指令加上一段自包含的任务开始（绝不包含父请求的对话记录或附件），最后返回一份有长度上限的报告。父请求给出最终答案之前，宿主会先收齐尚未取回的报告。

- **运行位置。** 在 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama` 与 Web UI 的 `/api/chat` 上默认开启；在 TensorAgent 中同样默认开启，可用设置中的“Sub-agents”开关从下一条消息起关闭，其页面没有子智能体面板。C# `SkillsChatClient` 的本地投递同样会委派（`SkillsChatRequest.MultiAgent = false` 可让单个请求退出）。CLI 与 Ollama `/api/generate` 没有子智能体。委派不依赖技能或 `--code-exec`。
- **适用模型。** 任何能渲染工具声明且有工具调用解析器的家族；没有按模型大小设门槛。Mistral 3、Hunyuan Dense 与 DiffusionGemma 不适用；JSON 模式或 JSON Schema 请求不会提供协调工具。
- **权限。** `explorer`（默认角色）与 `reviewer` 子智能体始终只读：`skills_list`、`skills_read`，以及父请求提供时的 `read_file`。`worker` 同样只读，除非服务端以 `--agents-allow-worker-tools` 启动；此时它与父请求共享工作区与沙箱，没有独立的 worktree，也没有合并。客户端自己的工具永远不会交给子智能体；同一请求树中的宿主工具调用逐个执行，而各自的生成可以重叠。
- **上限。** `--agents-max-concurrent`（默认 3）、`--agents-max-count`（8）、`--agents-max-depth`（2）、`--agents-max-rounds`（8）、`--agents-max-generations`（48）、`--agents-timeout`（180 秒）与 `--agents-max-result-chars`（8000）。`--no-multi-agent` 或 `TS_NO_MULTI_AGENT` 可在服务端关闭委派。请求可以用 `"multi_agent": false` 退出，但不能开启委派、提高上限或启用 worker 工具。
- **KV 复用。** 每个子智能体拥有自己的会话状态，复制 KV 而不是与父请求共享页。父请求 prefill 之前，宿主会渲染每一种子智能体角色 / 工具配置，并对它们与父请求共有的前缀做 checkpoint，于是子智能体恢复这段前缀而不必重新 prefill；这对 Qwen 3.5-family 递归模型很重要，因为它们只能复用恰好落在该边界上的 checkpoint。调度器会让冷启动的兄弟子智能体等待，直到生产者发布了它的 checkpoint。
- **可见性。** 只有父请求的文本会被流式输出。`wait_agent` 运行期间，Web UI 为每个子智能体显示一张实时卡片，数据来自 SSE `tool_progress` 帧中的 `agents`（`skill_step` 帧带有 `agent_id`）；用量统计包含子智能体。

该功能没有公布任何延迟、质量或委派率数据，开启它也不保证答案更快或更好。完整参考：[Multiple agents（英文）](docs/multi_agent.md)。

## 多模态支持

### Gemma 4

Gemma 4 模型支持图像、视频和音频输入。上文 E4B 示例使用同仓库的 `mmproj-gemma-4-E4B-it-Q8_0.gguf`；请通过 `--mmproj` 显式传入（其他目标尺寸使用各自匹配的投影器）。

- **图像：** PNG、JPEG、HEIC/HEIF
- **视频：** MP4（使用 OpenCV 以 1 fps 基于时间抽帧；可通过 `VIDEO_SAMPLE_FPS` / `VIDEO_MAX_FRAMES` 调整）
- **音频：** WAV（16kHz 单声道）、MP3、OGG Vorbis

### DiffusionGemma

DiffusionGemma 通过同一个 Gemma 4 视觉塔（`gemma4v`）接受图像。已发布的 DiffusionGemma
GGUF 都不带这个视觉塔，因此 `--mmproj` 既可以指向 mmproj GGUF，也可以直接指向
[google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it)
上游的原始分片 `model-00011-of-00011.safetensors`，由 TensorSharp 直接读取。请求的缓存尚未保存的提示会连同
图像重新预填充，因此图像嵌入会在整轮中保留而不是用一次就丢弃，并发的图像请求也各自持有自己的嵌入。Web UI 与 API 聊天、CLI 的 `--image`，
以及与 `/v1/systemone` 的 Jev 状态一起发送，都可以使用图像。该 checkpoint 没有音频塔，因此音频会以 HTTP 400 拒绝。它也没有视频路径：OpenAI 的 `video_url` 会被拒绝，Web UI 上传的视频只会以抽出的帧送入模型，每帧作为一张普通图像。

- **图像：** PNG、JPEG、HEIC/HEIF

### Qwen 3.5 / 3.6 family

所有 Qwen 3.5/3.6-family 变体（`qwen35`、`qwen35moe` 与 `qwen3next`）在所有后端上共用共享解码运行时上的同一个 `Qwen35RuntimeModel`，包括 `--backend cuda` 上的稠密 NVFP4 检查点（直连 CUDA NVFP4 引擎与 NInfer 支持已移除）。图像输入通过支持动态分辨率的 `Qwen35VisionEncoder` 处理；请显式传入所选仓库的投影器（上文 9B 与 Qwen 3.6 示例均为 `mmproj-F16.gguf`；Bonsai2 27B 使用自己的 `Ternary-Bonsai-2-27B-mmproj-BF16.gguf` / `-Q8_0.gguf`）。MoE 变体（例如 Qwen3.5-35B-A3B，以及使用同一架构标识的 Qwen3.6-35B-A3B GGUF）在 decode 时还会启用融合的 `MoEExpertsSwiGLUResidual` GGML 内核，将所有被选中的专家、可选的 shared expert 与残差加法合并到一次 GPU 计算图调度中执行。

### Qwen 3.8 Flash Next

Qwen3.8-Flash-Next（`qwen4exp`）通过 Qwen3.5-VL 视觉塔支持图像输入，位置编码为 (T, H, W)
的 IMRoPE；把仓库中的 `mmproj-BF16.gguf` 放在模型旁边即可启用。多图提示与多轮图像会话都
可用，并且跨轮复用 KV——但只能“继续追加”，因为 GatedDeltaNet 的递归无法回退，所以只有当
新提示恰好是缓存前缀的延长时才会复用。

视频输入通过 OpenAI 的 `video_url` content part 传入（base64 的 MP4 / WebM / MOV data
URI，part 内可带 `fps` 与 `max_frames`，默认值来自 `VIDEO_SAMPLE_FPS` /
`VIDEO_MAX_FRAMES`）。片段被采样成有序、带时间戳的帧，提示词按 Qwen3-VL 的视频布局渲染
——每**两**个连续帧一个 `<|video_pad|>` 块，块前标注该帧对的平均源时间 `<t seconds>`，
整个片段只包一层模板自带的 `<|vision_start|>` … `<|vision_end|>`——视觉塔用它的两个时间
patch-embedding 切片（`v.patch_embd.weight` / `.weight.1`）编码每一对帧，这正是 Qwen-VL
processor 的时间维合并。每一对都像一张静态图那样放在它所处的运行位置上，因此相邻帧对拿到
递增的时间轴 M-RoPE id，而 QSA 位置历史、MTP 追赶与片段之后的 cache gap 看到的是同一套坐标。
帧仍然是采样得到的，而不是由时间编码器解码；奇数帧的片段会重复最后一帧以补齐最后一对。

- **图像：** PNG、JPEG、HEIC/HEIF
- **视频：** 通过 `video_url` 的 MP4、WebM、MOV（基于时间抽帧；Qwen3-VL 的整段像素预算会把
  长片段作为一个整体缩小）

### GLM-5.3-Flash

GLM-5.3-Flash（`glm5next`）通过仓库中 `mmproj-BF16.gguf` 里的 GLM-OCR ViT 支持图像输入：
RMS norm、融合 QKV、按头的 q/k RMS norm、2D 视觉 RoPE、带 SwiGLU 限幅的 MLP 与 2x2 卷积
merger，全部 24 个块作为一张驻留设备的 GGML 图运行。投影后的 embedding 在原生执行器内部
直接覆盖 `<|image|>` 占位行；由于文本塔是 NoPE，图像 token 不需要任何 MRoPE 记账。
`--image`、多图提示与多轮图像会话均受支持。GLM-5.2 与 GLM-5.3（同为 `glm-dsa`）都仅支持
文本，而 GLM-5.3 是双重意义上的仅文本：已发布的
[unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF) 在任何量化档下都没有
mmproj，而 `LoadVisionEncoder` 在 `glm-dsa` 上遇到 `--mmproj` 只会告警并**忽略**它，而不是
报错失败——所以传了也只是得到一次仅文本的运行，而不是一次失败。

- **图像：** PNG、JPEG、HEIC/HEIF

### Mistral 3

Mistral 3 通过 Pixtral 视觉编码器支持图像输入。示例仓库使用 `mmproj-mistralai_Mistral-Small-3.1-24B-Instruct-2503-f16.gguf`；请通过 `--mmproj` 显式传入。

- **图像：** PNG、JPEG、HEIC/HEIF

### Muse-Glimmer

Muse-Glimmer-30B 通过一个 50 层、稀疏窗口、带 2D RoPE 与 2x2 pixel shuffle 的 ViT 支持图像输入。
请通过 `--mmproj` 显式传入配套投影器（例如 `mmproj-Muse-Glimmer-30B-Q8_0.gguf`）。聊天模板把
图像内容渲染为单个 `<|patch|>`，由多模态注入器展开为 `<|image_start|>` + N 行合并 patch +
`<|image_end|>`——每张图最多 4096 个合并 token，尺寸由保持宽高比的拉伸决定（不切块、不补边）。

- **图像：** PNG、JPEG、HEIC/HEIF

### Muse Spark

Muse Spark 使用与 Muse-Glimmer 相同的视觉编码器，投影器则来自它自己的发布：
`unsloth/Muse-Spark-Open-816B-A42B-GGUF` 中的 `mmproj-Q8_0.gguf`，通过 `--mmproj` 传入。它的输出宽度
必须与 Spark 解码器一致（8192），因此 Muse-Glimmer-30B 的投影器会被拒绝。在原生执行器上，图像嵌入
直接在模型计算图内替换占位行，图像请求也参与批处理 decode。音频未实现：投影器里带有音频塔也不会
启用音频输入。

- **图像：** PNG、JPEG、HEIC/HEIF

### MiniMax-M3.1

MiniMax-M3.1 的视觉塔（32 个 ViT 块加投影器与 2×2 patch 合并）来自 `clip.projector_type = minimax_m3` 的 mmproj，
需用 llama.cpp PR #320 的转换器从 Hugging Face 发布版转换（Unsloth 的 GGUF 仓库目前没有发布），并通过 `--mmproj` 传入。
预处理移植自 Hugging Face 处理器：每张图 4 到 576 个 token，最多相当于 672×672 像素。在原生执行器上，图像行按绝对位置
替换占位符，因此图像在 prefill 分块后依然完整。`video_url` 部分会被抽成带时间的帧，每帧走图像路径；拒绝音频（该发布
没有音频塔）。详见 [MiniMax-M3.1 卡片](docs/models/minimax-m3_zh-cn.md#图像)。

- **图像：** PNG、JPEG、HEIC/HEIF

### Nemotron-H（Omni 发行版）

Nemotron Omni 发行版加入了 RADIO / v2_vl ViT 图像编码器。通过 `--mmproj` 传入对应的多模态投影器（例如 `nvidia_Nemotron-H-Omni-mmproj.gguf`）即可启用；语言模型 GGUF 不变。图像 token 在 `<image>` 占位符处插入，并由多模态注入器自动展开为 `<img>` + N 个 tile token + `</img>`。除非加载了音频配套 GGUF，音频会被拒绝（400 / CLI 错误）：公开的 Omni `mmproj` 只带视觉塔，没有任何东西能填充 `<so_embedding>` 占位符（见 [nemotron_zh-cn.md §4.6-4.7](docs/models/nemotron_zh-cn.md)）。

- **图像：** PNG、JPEG、HEIC/HEIF
- **音频：** 只用公开文件时，在每个入口都被拒绝（`/v1/chat/completions`、`/v1/responses` 与 Web UI 返回 HTTP 400；CLI 拒绝 `--audio` / `/audio`），消息为 `NemotronRuntimeModel.AudioInputUnsupportedMessage`：公开 GGUF 不带能填充 `<so_embedding>` 占位符的 Parakeet/FastConformer 音频塔。`NemotronAudioEncoder` 从带 NVIDIA `sound_encoder.*` / `sound_projection.*` 张量的配套 GGUF 运行该塔（托管 CPU），通过 `--mmproj` 或 `TS_NEMOTRON_AUDIO_MMPROJ` 加载；只有张量校验通过的配套文件才会解除拒绝。训练权重上的 BF16 计算一致性、GPU 执行与语音质量尚未验证（见 [nemotron_zh-cn.md §4.7](docs/models/nemotron_zh-cn.md)）。
