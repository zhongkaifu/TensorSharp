# TensorSharp.Server.Host API 示例

[English](API_EXAMPLES.md) | [中文](API_EXAMPLES_zh-cn.md)

TensorSharp.Server.Host 提供四种 API 风格、一个兼容 Jev 的判定端点以及若干工具型接口：

- **兼容 Ollama**（`/api/generate`、`/api/chat/ollama`、`/api/tags`、`/api/show`、`/api/embed`）
- **兼容 OpenAI**（`/v1/chat/completions`、`/v1/responses`、`GET /v1/responses/{id}`、`/v1/models`、`GET /v1/models/{id}`、`/v1/embeddings`、`/v1/audio/speech`、`/v1/audio/voices`、`/v1/realtime`、`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations`、`/v1/skills`）
- **兼容 Anthropic**（`/v1/messages`、`/v1/messages/count_tokens`，以及带 `anthropic-version` 头的请求得到 Anthropic 形状的 `/v1/models`）
- **兼容 Jev** 的类型化判定（`/v1/systemone`，仅限 DiffusionGemma）
- **Web UI**（`/api/chat`、`/api/sessions`、`/api/models`、`/api/models/load`、`/api/upload`、`/api/voices`、`/api/voice/call`、`/api/chat/add`、`/api/skills`、`/api/image-edit`、`/api/image-edit/stream`、`/api/image-generate`、`/api/image-generate/stream`、`/api/video-generate`、`/api/video-generate/stream`）
- **工具型接口**（`/api/version`、`/api/queue/status`、`/health`）
- **个人知识库**（`/api/knowledge`，通过 `TS_KNOWLEDGE_DIRECTORY` 启用）

启动服务时通过 `--model` 指定承载的模型文件，必要时通过 `--mmproj` **显式**指定多模态投影器；`TensorSharp.Server.Host` 不会自动探测投影器。Web UI 与兼容接口仅暴露启动时指定的模型 / 投影器组合；`/api/models/load` 可以用受支持的后端重新加载同一组合，但无模型启动时不能用它选择模型，也不能在运行时切换到其他文件。

## 嵌入 API

使用 `--model encoder.gguf --embeddings` 启动嵌入服务，后端选择纯 C# `cpu` 或原生 `ggml_cpu` / `ggml_metal` / `ggml_cuda`。一个进程常驻一个编码器；聊天与嵌入分别运行。支持 Snowflake Arctic Embed L v2.0、MiniLM 和 EmbeddingGemma 2 等 GGUF。EmbeddingGemma 2 还可选 `cuda` 或 `mlx` 后端，配合 `--mmproj` 可处理多模态输入。模型信息接口报告 `embedding` 能力。启用 `--embeddings` 时，发往生成类路由（`/v1/chat/completions`、`/v1/responses`、`/v1/systemone`、`/v1/images/generations`、`/v1/images/edits`、`/v1/videos/generations`、`/api/generate`、`/api/chat`、`/api/chat/ollama`、`/api/models/load`，以及 `/api/image-generate`、`/api/image-edit`、`/api/video-generate` 与它们的 `/stream` 形式）的 `POST` 请求会收到 HTTP 400 `This server hosts an embedding model. Use /v1/embeddings or /api/embed.`

```bash
curl http://127.0.0.1:5000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"all-MiniLM-L6-v2-Q8_0","input":["read a file","open a document"],"encoding_format":"float"}'
curl http://127.0.0.1:5000/api/embed -H 'Content-Type: application/json' \
  -d '{"model":"all-MiniLM-L6-v2-Q8_0","input":["read a file"],"truncate":false}'
```

完整字段、token ID 输入、`base64`、`dimensions`、截断规则和检索质量见[嵌入指南](../docs/embeddings_zh-cn.md)。

## 个人知识库

启动聊天服务前启用持久知识库，并替换以下路径与后端：

```bash
export TS_KNOWLEDGE_DIRECTORY=/absolute/path/to/library
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --model /absolute/path/to/chat-model.gguf --backend ggml_metal \
  --host 127.0.0.1 --port 5001
```

TensorAgent 会自动启用自己的知识库，并在 **菜单 → 知识库** 提供集合管理器。独立服务的浏览器界面支持聊天与调整回答，集合通过 API 管理。知识库不新增独立用户认证机制，集合 ID 表示范围而非凭据。

创建集合后，将下文的 `COLLECTION_ID` 替换为返回的 `collection.id`；独立服务每个上传请求只接受一个文件。推理示例使用已托管文件的 basename `chat-model`：

```bash
curl http://127.0.0.1:5001/api/knowledge/collections \
  -H 'Content-Type: application/json' \
  -d '{"name":"项目参考","description":"本地来源材料"}'

curl http://127.0.0.1:5001/api/knowledge/collections/COLLECTION_ID/documents \
  -F 'file=@/absolute/path/to/notes.md'

curl http://127.0.0.1:5001/api/knowledge/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"发布要求","collectionIds":["COLLECTION_ID"],"limit":4,"maxCharacters":6000}'

curl http://127.0.0.1:5001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat-model","messages":[{"role":"user","content":"总结发布要求并引用来源。"}],"knowledgeCollections":["COLLECTION_ID"],"max_tokens":512,"stream":false}'
```

搜索 / 读取请求使用 `collectionIds`，推理请求使用 `knowledgeCollections`，所有支持的协议都保持同一驼峰写法。推理字段可选择最多 32 个集合，支持 `/api/chat`、`/v1/chat/completions`、`/v1/responses`、`/api/chat/ollama` 与 `/api/generate`；最后一个仅检索，不运行智能体工具循环。省略或空选择不提供知识，无效或已删除的选择会被拒绝。并非所有 `/v1` 端点都自动支持知识库，上传也不会自动选择来源。

有工具能力时，`knowledge_list`、`knowledge_search`、`knowledge_read` 与 `knowledge_open` 可在所选范围内精化证据，子智能体继承同一范围。启用代码工具后，`knowledge_open` 可将完整原文件复制到调用者的私有工作区用于计算。兼容聊天请求的 `tool_choice: "none"` 会关闭工具，但保留检索。

OpenAI / Ollama 响应附加 `knowledge_sources`、`knowledge_citation_repairs`、`knowledge_tool_steps` 与 `knowledge_tool_steps_truncated`。流式响应在 Chat Completions 末尾 chunk、`response.completed.response` 或 Ollama 的 `done: true` 记录中附加这些字段。来源描述回答中实际引用的证据，不包含所有命中，也不证明每条生成结论。兼容协议在引用规范化完成前缓冲最终正文，再发送标准追加式 delta，因此推理或工具活动可能早于首个正文片段到达。结构化输出保留 schema 约束内容，并通过独立元数据提供来源。

抽取状态、本地 PDF OCR、可选嵌入模型、分页列表、重建索引、版本化原文件下载及全部管理路由见[知识库指南](../docs/knowledge-system_zh-cn.md)。图像与视频采样帧需要已加载的兼容视觉模型；音频可使用已加载的音频塔或已配置的 `TS_JEV_TRANSCRIPTION_URL` 转录伴随服务。启用相应能力后可对仅元数据来源重建索引。TensorAgent 还支持批量文件、递归文件夹、保存的聊天导入、集合重命名、筛选与安全预览。

## 当前契约

| 范围 | 契约 |
|---|---|
| 承载模型 | 单个 GGUF 文件，通过 `--model` 选择；请求中的 `model` 必须是该文件名或 basename |
| 投影器 | 可选单个投影器，通过 `--mmproj` 显式选择；供多模态模型使用 |
| 聊天模板 | 使用 `--model` GGUF 自带的 `tokenizer.chat_template`，或用 `--chat-template-file`（与 llama.cpp 同名）给出的 Jinja 文件；该文件在启动时解析，只替换这一个模型的模板。在没有 `developer` 角色的模板上，OpenAI 的 `developer` 角色按 `system` 渲染。见[自带工具的智能体客户端](#自带工具的智能体客户端picodexopencode)。 |
| 后端 | `mlx`、`cuda`、`ggml_metal`、`ggml_cuda`、`ggml_vulkan`、`ggml_cpu`、`cpu`；`/api/models` 会返回当前主机可用项 |
| 并发 | 自回归聊天使用连续批处理引擎（`/api/queue/status` 报告它的实时负载）；DiffusionGemma Web UI 请求使用独立的 block 边界 diffusion scheduler。 |
| 生成模式 | 自回归模型流式追加 token chunk。DiffusionGemma 在 append-only 兼容端点返回最终文本，在 Web UI `/api/chat` 上提供整条消息替换式实时去噪预览。 |
| 会话 | Web UI 使用每个浏览器 tab 独立聊天会话。Ollama/OpenAI 兼容端点保留现有的默认推理会话行为，但代码执行工作区绝不会跨 HTTP 请求延续。 |
| 上传 | `/api/upload` 接受图像 / 视频 / 音频 / 文本 / **PDF** 文件；原生数字 PDF 返回抽取出的文本，扫描版 PDF 在加载了具备视觉能力的模型时返回逐页图像（`TS_PDF_MAX_PAGES` 限制读取页数） |
| 图像生成与编辑 | Qwen-Image-2.1（`qwen_image`）与 MiniMax-H3-Image（`minimax-h3-image`）通过 `/api/image-generate`、`/api/image-edit`、它们的 `/stream` 变体以及 OpenAI 形式的 `/v1/images/generations` 与 `/v1/images/edits` 提供服务，而不是聊天端点 |
| 视频生成 | MiniMax-H3（`minimax-h3`）、Wan 2.1 / 2.2（`wan`）与 LTX 2.5（`ltx-2.5`）通过 `/api/video-generate`、`/api/video-generate/stream` 与 `/v1/videos/generations` 提供服务；MiniMax-H3 在 MP4 之外还会返回一个 32 kHz 立体声 `.wav` 旁挂文件，`/api/models` 会告知当前加载的检查点接受哪些条件输入 |
| Agent Skills | 技能目录：首先是二进制文件旁的 `skills` 目录（通过 `POST /api/skills` 上传的技能安装在此处；最先扫描，因此同名时其中的技能优先），然后是 `--skills-dir`（默认为从工作目录向上直到 Git 根目录的每个已存在的 `.agents/skills`，由近及远），在 `/v1/skills` 与 `/api/skills` 列出，也可通过 `POST /api/skills` 以 `.zip` 安装。所有聊天端点都可用 `"skills": [...]` 按请求选中。对同时支持工具声明与输出解析的模型族（包括 Qwen 3.8 Flash Next，`qwen4exp`），模型自己的技能调用在服务端内部应答，因此客户端拿到完整回复；不支持完整工具闭环的模型族则以内联方式获得选中技能说明。`skills_run` 只有在服务启动时传入 `--skills-allow-exec` 才可用。 |
| Agent 式代码执行 | `--code-exec` 会为支持工具调用的模型族加入进程内执行的 `shell`、`read_file`、`write_file` 与 `apply_patch`。Web UI 每个聊天会话保留一个工作区；OpenAI、Anthropic 或 Ollama HTTP 请求只有在要求技能（`"skills"` 或 `"skills_discovery": true`，见下两行）时才获得这些工具，并在内部轮次间使用私有工作区，响应结束后由服务删除。联网与安装软件包是相互独立且默认关闭的权限。 |
| 子智能体 | 对能渲染工具声明且有工具解析器的模型族（Mistral 3、Hunyuan Dense 与 DiffusionGemma 除外），在 Web UI `/api/chat` 上默认开启；`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama` 上的请求发送 `"multi_agent": true` 时才提供。模型可以调用 `spawn_agent`、`wait_agent`、`send_input`、`close_agent` 与 `list_agents`；子智能体由服务端在进程内用同一个已加载模型运行；`explorer` 与 `reviewer` 子智能体只读，`worker` 只有在服务启动时传入 `--agents-allow-worker-tools` 时才获得父级的可写工具。`--no-multi-agent` 为整个服务关闭委派，`"multi_agent": false` 为单个 Web UI 请求关闭。见[子智能体](#子智能体multi_agent)。 |
| API 上的服务端工具 | `/v1/chat/completions`、`/v1/responses`、`/v1/messages` 或 `/api/chat/ollama` 上的请求，无论是否自带 `tools`，都不会得到服务端的任何工具（技能目录、技能工具、代码执行工具、子智能体工具、MCP 工具，包括 Web UI 开着的服务器），除非请求明确要求：技能用 `"skills": [...]` 或 `"skills_discovery": true`（在 `--code-exec` 下也随之提供代码工具），委派用 `"multi_agent": true`，MCP 用 `"mcp_servers": ["fetch"]` 点名服务器，只得到所列服务器的工具。运营者的 `--skill` 选择只作用于要求技能的请求。请求指定的知识库集合仍然生效。Web UI 的 `/api/chat` 保留服务端工具。见[自带工具的智能体客户端](#自带工具的智能体客户端picodexopencode)。 |
| 文本 LoRA 适配器 | 只从 `--loras-dir` 加载（启动时加载顶层的每个适配器，运行时再通过 `POST /v1/loras` 加载；未配置该目录时返回 403），同时最多 32 个；在 `/v1/chat/completions` 与 `/v1/responses` 上用 `"lora"` 按请求选择（仅单设备上的 `nemotron_h`、`mistral3`、`hunyuan-dense`、`qwen3`、`qwen35` / `qwen35moe`；其他情况返回 400）。见[文本模型 LoRA 适配器](#文本模型-lora-适配器lorav1loras)。 |
| Anthropic Messages API | `/v1/messages`（含 Anthropic 事件流）、`/v1/messages/count_tokens`，以及对发送 `anthropic-version` 的请求返回 Anthropic 形状的 `/v1/models`。只支持自定义工具；以最后一条 assistant 消息预填充返回 400。见[兼容 Anthropic 的 API](#3-兼容-anthropic-的-apiv1messages)。 |
| 结构化输出 | `/v1/chat/completions` 的 `response_format` 支持 `text`、`json_object` 和 `json_schema`。后两者使用 JSON 语法约束，不能同时启用客户端工具。模型协议声明了推理结束标记时，可同时开启思考。见[语法约束](../docs/structured_output_grammar.md#limits-worth-knowing)。 |

> **网络安全：**服务监听 `0.0.0.0:5000`，没有 API Key 身份验证或内置 TLS。
> 只应在可信网络中使用，或在前方部署带身份验证与 TLS 的反向代理。

## 启动服务

<a id="约-30-秒快速开始"></a>
### 从源码启动服务器

以下命令适用于 Linux + NVIDIA。请先安装 [.NET 11 SDK 和原生构建依赖](../DEVELOPMENT_zh-cn.md#安装-net-11-sdk)、Git 与 `curl`。首次运行需要下载 [Gemma 4 E4B Q8_0](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)（7.48 GiB）并编译原生后端。内存较小时可选同一仓库的 `gemma-4-E4B-it-Q4_K_M.gguf`，同时修改启动命令和请求中的模型名。

```bash
git clone https://github.com/zhongkaifu/TensorSharp.git
cd TensorSharp
mkdir -p models
curl -L --fail "https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/resolve/main/gemma-4-E4B-it-Q8_0.gguf?download=true" \
  -o models/gemma-4-E4B-it-Q8_0.gguf
TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON dotnet run --project TensorSharp.Server.Host -c Release \
  -p:TensorSharpSkipMlxNative=true -- \
  --model models/gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda --max-tokens 128
```

示例为 Linux + NVIDIA 显式指定 CUDA。也可以去掉构建变量和 `--backend ggml_cuda`，让服务端[自动选择后端](../USAGE_zh-cn.md#自动选择后端)。macOS 默认使用 `ggml_metal`。Windows 和 Linux 在构建包含 CUDA 且驱动检测到可用设备时选择 `ggml_cuda`，否则使用 `ggml_cpu`。Vulkan 需要构建时启用，运行时显式指定 `--backend ggml_vulkan`。

纯文本 API 请求不需要投影器。图像、视频或音频输入还需从同一仓库下载
`mmproj-gemma-4-E4B-it-Q8_0.gguf`，并在重启时传入
`--mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf`。

在第二个终端中运行：

```bash
curl -s http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-E4B-it-Q8_0.gguf","messages":[{"role":"user","content":"Reply with one short hello."}],"max_tokens":32}'
```

内置 UI 的地址是 **<http://localhost:5000>** —— `GET /` 直接返回 `index.html`（显式的 `/index.html` 地址同样可用）。`GET /health` 是存活检查接口，返回 `"TensorSharp.Server is running"`；只有在没有 `wwwroot` 内容的无界面部署中，`GET /` 才会返回同样的响应。

### 已构建或已解压的应用目录

源码构建完成后，在仓库根目录执行下面的命令。使用[自包含发行包](https://github.com/zhongkaifu/TensorSharp/releases/latest)时，解压后将 `dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll` 替换为包内的 `TensorSharp.Server.Host`（Windows 上加 `.exe`）。源码可能领先于发行包，可用包内的 `--help` 核对参数。

```bash
# 仅文本模型
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_metal

# Windows/Linux + NVIDIA，Direct CUDA/cuBLAS 后端
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend cuda

# Windows/Linux + NVIDIA，GGML CUDA 后端
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_cuda

# Windows/Linux + AMD/Intel/NVIDIA GPU，GGML Vulkan 后端（多 GPU 主机用 --gpu-device 选择设备；见 --list-gpus）
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_vulkan --gpu-device 0

# Apple Silicon，MLX 后端
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend mlx

# 多模态模型（显式指定投影器）
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/gemma-4-E4B-it-Q8_0.gguf \
    --mmproj ~/work/model/mmproj-gemma-4-E4B-it-Q8_0.gguf --backend ggml_metal

# DiffusionGemma 文本扩散模型
DIFFUSION_STEPS=48 DIFFUSION_MAX_BATCH=2 \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/diffusiongemma-26B-A4B-it-Q4_K_M.gguf --backend ggml_metal

# 支持图像输入的 DiffusionGemma：Gemma 4 视觉塔取自 HF 原始分片
# model-00011-of-00011.safetensors（或 mmproj GGUF）；音频与视频会被拒绝
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/diffusiongemma-26B-A4B-it-Q4_K_M.gguf \
    --mmproj ~/work/model/model-00011-of-00011.safetensors --backend ggml_metal

# --max-context 限制提示与回复共用的窗口，优先于 MAX_CONTEXT。
# 显式指定的窗口放不下时加载会失败。
# 设置默认 token 预算。不传 --max-tokens（或 MAX_TOKENS）时没有默认上限：
# 省略 max_tokens / num_predict 的请求会一直生成，直到模型自己结束或上下文
# 窗口写满，也不设思考预算，并随生成逐步预留 KV。传了 --max-tokens 后，
# 它对每个端点（Web UI、Ollama、OpenAI 与 Anthropic）中省略上限的请求生效，
# 并把要得更多的请求钳制到该值。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_metal --max-tokens 4096
```

服务端默认监听 `0.0.0.0:5000`。本机访问 Web UI 可打开 `http://localhost:5000/`。
可以用 `--port` 修改监听端口（用 `--host`
限制绑定的网卡），也可以使用 `PORT` / `HOST` 环境变量——Docker Space 镜像即设置
了 `PORT=7860`：

```bash
# macOS 注意：5000 端口已被 AirPlay 接收器占用，请换一个端口。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --backend ggml_metal --port 8080

# 仅绑定环回地址，使服务无法被其他机器访问。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --host 127.0.0.1 --port 8080
```

推理必须在启动时提供 `--model`。只传 `--backend` 可以启动一个无模型的状态服务，
但 `/api/models/load` 无法选择启动时未提供的文件。多模态推理始终需要显式传入
`--mmproj`；只写投影器文件名时，会相对于模型所在目录解析。

### 服务端 Agent 式代码执行

代码执行必须显式开启。下面是一条较保守的本地启动命令：启用四个内置工具，
同时只监听环回地址，并让模型生成的命令保持离线。Linux 需要 `bwrap` 0.12.0
或更高版本，macOS 则使用系统自带的 Seatbelt 沙箱：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --model <model.gguf> --backend ggml_cpu --host 127.0.0.1 --code-exec
```

`--code-exec-allow-install` 会另行允许由宿主校验并代办的 pip/npm 安装；
`--code-exec-allow-network` 则给予模型生成命令不受限的宿主 IP 网络访问。
两者默认都关闭。Windows 的 Job Object 无法限制文件系统或网络，所以在 Windows
上还必须显式传入逃生开关 `--code-exec-unconfined`；可由不受信任用户访问的服务端
不应使用这组配置。

内置代码与技能工具都在 TensorSharp 内部执行，绝不会作为待执行调用返回给 API
客户端；调用者自己定义的工具仍归调用者所有并照常返回。Web UI 对话在整个聊天会话
内保留工作区。每个 `/v1/chat/completions`、`/v1/responses`、
或 `/api/chat/ollama` HTTP 请求则获得一个只在内部 Agent 轮次间
存活的私有工作区，响应结束后删除。文件与宿主安装的软件包会在这段寿命内可用；
不要依赖 virtualenv 激活状态、PATH 修改或常驻 shell 在调用之间延续。

捕获到的输出文件会复制到服务端制品存储，并通过
`/api/code/artifacts/{runId}/...` 下仅供下载的 URL 暴露。Web UI SSE 的完成元数据
包含 `files: [{name, bytes, url}]`，因此即使模型没有在正文中复述链接，用户也能下载。
完整参数与沙箱说明见 [USAGE](../USAGE_zh-cn.md#代码执行shell-工具)。

后端速查：

| 值 | 含义 |
|---|---|
| `cpu` | 纯 C# CPU 后端 |
| `cuda` | Direct CUDA 后端，使用 CUDA Driver API、cuBLAS、PTX 内核与 CPU 回退 |
| `mlx` | Apple Silicon 上的 MLX Metal 后端 |
| `ggml_cpu` | 原生 GGML CPU 后端 |
| `ggml_metal` | macOS 的 GGML Metal 后端 |
| `ggml_cuda` | NVIDIA GPU 的 GGML CUDA 后端 |
| `ggml_vulkan` | AMD / Intel / NVIDIA GPU 的 GGML Vulkan 后端（与厂商无关；需要在原生构建时启用 Vulkan） |

---

## 1. 兼容 Ollama 的 API

### 列出模型

```bash
curl http://localhost:5000/api/tags
```

响应：
```json
{
  "models": [
    {"name": "Qwen3.5-9B-Q8_0", "model": "Qwen3.5-9B-Q8_0.gguf", "size": 9550000000, "modified_at": "2025-03-15T10:00:00Z"}
  ]
}
```

### 查看模型信息

```bash
curl -X POST http://localhost:5000/api/show \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen3.5-9B-Q8_0.gguf"}'
```

### 生成（非流式）

```bash
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "prompt": "What is 1+1?",
    "stream": false,
    "options": {
      "num_predict": 50,
      "temperature": 0.7,
      "top_p": 0.9
    }
  }'
```

响应：
```json
{
  "model": "Qwen3.5-9B-Q8_0.gguf",
  "created_at": "2025-03-15T10:00:00Z",
  "response": "1+1 equals 2.",
  "done": true,
  "done_reason": "stop",
  "total_duration": 1500000000,
  "prompt_eval_count": 15,
  "prompt_eval_duration": 300000000,
  "eval_count": 10,
  "eval_duration": 1200000000,
  "prompt_cache_hit_tokens": 0,
  "prompt_cache_hit_ratio": 0.0
}
```

`prompt_cache_hit_tokens` 表示在 `prompt_eval_count` 个 token 中，有多少 token
是从已缓存的 KV 状态中读取的（上一轮，或多个会话共享的 system/工具前缀）。
`/api/generate` 在每次 prefill 之前都会重置会话，因此该字段始终为 `0`；在
`/api/chat/ollama` 上，当本次请求的 prompt 前缀与上一轮或共享的 system/工具前缀
匹配时，该字段会变为非 0。

### 生成（流式）

```bash
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "prompt": "Tell me a joke.",
    "stream": true,
    "options": {"num_predict": 100}
  }'
```

每一行都是一条 JSON（newline-delimited JSON）：
```
{"model":"Qwen3.5-9B-Q8_0.gguf","created_at":"...","response":"Why","done":false}
{"model":"Qwen3.5-9B-Q8_0.gguf","created_at":"...","response":" did","done":false}
...
{"model":"Qwen3.5-9B-Q8_0.gguf","created_at":"...","response":"","done":true,"done_reason":"stop","total_duration":...,"eval_count":...,"prompt_cache_hit_tokens":0,"prompt_cache_hit_ratio":0.0}
```

末尾的 `done` chunk 与非流式响应一样，也会携带 `prompt_cache_hit_tokens` /
`prompt_cache_hit_ratio` 字段。

### 带图片的生成（多模态）

图片以 base64 字节序列传入 `images` 数组：

```bash
IMG_B64=$(base64 < photo.png | tr -d '\n')
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"gemma-4-E4B-it-Q8_0.gguf\",
    \"prompt\": \"What is in this image?\",
    \"images\": [\"$IMG_B64\"],
    \"stream\": false,
    \"options\": {\"num_predict\": 200}
  }"
```

### 聊天（非流式）

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is the capital of France?"}
    ],
    "stream": false,
    "options": {"num_predict": 100}
  }'
```

响应：
```json
{
  "model": "Qwen3.5-9B-Q8_0.gguf",
  "created_at": "2025-03-15T10:00:00Z",
  "message": {"role": "assistant", "content": "The capital of France is Paris."},
  "done": true,
  "done_reason": "stop",
  "total_duration": 2000000000,
  "prompt_eval_count": 20,
  "prompt_eval_duration": 500000000,
  "eval_count": 15,
  "eval_duration": 1500000000,
  "prompt_cache_hit_tokens": 0,
  "prompt_cache_hit_ratio": 0.0
}
```

`prompt_cache_hit_tokens` 与 `prompt_cache_hit_ratio` 表示有多少 prompt token
复用了已缓存的 KV 状态。新会话的第一轮只计入与先前会话共享、或服务加载时已准备好
的 system/工具前缀（没有共享前缀时为 0）；在复用上一轮 prefix 的后续轮次中，它们会接近 `prompt_eval_count` / `1.0`。流式模式下末尾
chunk 同样携带这些字段。

### 聊天（流式）

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true,
    "options": {"num_predict": 50}
  }'
```

### 多轮聊天

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [
      {"role": "user", "content": "My name is Alice."},
      {"role": "assistant", "content": "Nice to meet you, Alice!"},
      {"role": "user", "content": "What is my name?"}
    ],
    "stream": false,
    "options": {"num_predict": 50}
  }'
```

### 带图片的聊天（多模态）

```bash
IMG_B64=$(base64 < photo.png | tr -d '\n')
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"gemma-4-E4B-it-Q8_0.gguf\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": \"Describe this image.\",
      \"images\": [\"$IMG_B64\"]
    }],
    \"stream\": false,
    \"options\": {\"num_predict\": 200}
  }"
```

### 聊天 + 思维链 / 推理模式

支持思维链的架构（例如包括 Qwen 3.8 Flash Next 在内的 Qwen 3.5 / 3.6 / 3.8 系列、Gemma 4、GPT OSS、Nemotron-H、Muse-Glimmer、Muse Spark、DeepSeek V4.1 与 GLM 5.x）可接受 `"think": true`，并将思考过程与可见回答分开返回：

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Solve 17 * 23 step by step."}],
    "think": true,
    "stream": false,
    "options": {"num_predict": 200}
  }'
```

响应中思维过程位于 `message.thinking`：

```json
{
  "message": {
    "role": "assistant",
    "content": "17 * 23 = 391.",
    "thinking": "17 * 20 = 340. 17 * 3 = 51. 340 + 51 = 391."
  },
  "done": true,
  "done_reason": "stop"
}
```

### 聊天 + 工具调用

工具按 Ollama tool API 的形式定义。服务端会根据当前架构识别工具调用的线协议（如 Qwen / Nemotron-H 使用 `<tool_call>...</tool_call>`，Gemma 4 使用 `<|tool_call>...<tool_call|>`，GPT OSS 使用 Harmony commentary channel `<|channel|>commentary to=functions.NAME ...<|call|>`），并解析为结构化的 `tool_calls`：

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "获取某城市的当前天气。",
        "parameters": {
          "type": "object",
          "properties": {
            "city":  {"type": "string", "description": "目标城市"},
            "units": {"type": "string", "enum": ["c", "f"]}
          },
          "required": ["city"]
        }
      }
    }],
    "stream": false,
    "options": {"num_predict": 200}
  }'
```

模型决定调用工具时的响应：

```json
{
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [{
      "function": {
        "name": "get_weather",
        "arguments": {"city": "Paris", "units": "c"}
      }
    }]
  },
  "done": true,
  "done_reason": "tool_calls"
}
```

继续会话时，把 assistant 的 tool call 与一条 `role: "tool"` 的消息（包含函数返回结果）追加到 messages，再次请求 `/api/chat/ollama` 即可。assistant 消息按收到时的样子原样发回，带上其 `tool_calls`（若有 `thinking` 也一并带上）：服务端会把这次调用渲染进 prompt，请求也会接着复用该会话已缓存的前缀。

只有 `required` 中列出的参数才会以必填形式声明给模型。没有发送 `required` 列表的工具不会把任何参数声明为必填（以 JSON schema 渲染的模板写为 `"required": []`），其所有参数都保持可选。

### 聊天 + Agent Skills

加上一个 `skills` 数组，即可指定本次回答应当遵循哪些 Agent Skills。前期只有每个技能
的一行描述会占用上下文；`SKILL.md` 正文与所需的参考文件由模型通过内置的
`skills_list` / `skills_read` 工具自取，而这些工具**由服务端自己执行**，因此你拿到的
是一条普通回复，而不是一个需要客户端去执行的工具调用。这套渐进披露循环同时要求
工具声明与输出解析支持。Qwen 3.8 Flash Next（`qwen4exp`）会把 Qwen XML 格式的调用
解析为结构化工具调用，支持这套循环；启用 `--code-exec` 后也可使用代码执行工具。

在 Web UI 的 `/api/chat` 上，`skills_discovery` 可选，默认为 `true` —— 模型还会看到本次请求
*没有*选中的那些技能的名称与描述，以便自己挑出你没想到要点名的那个。设为 `false` 则把本次
请求严格限制在它列出的技能上。API 端点（`/api/chat/ollama`、`/v1/chat/completions`、
`/v1/responses`、`/v1/messages`）上的请求只得到它点名的技能，目录中的其他技能只有在
`"skills_discovery": true` 时才公布；两个字段都不发送的请求得不到任何技能（见[自带工具的智能体客户端](#自带工具的智能体客户端picodexopencode)）。

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E4B-it-Q8_0.gguf",
    "messages": [{"role": "user", "content": "把 statement.pdf 里的合计表格提取出来，并给出环比变化。"}],
    "skills": ["pdf"],
    "skills_discovery": false,
    "stream": false,
    "options": {"num_predict": 800}
  }'
```

点名一个服务端没有的技能会返回 `400`。`GET /api/skills` 可列出已注册的技能。同样这两个
字段在 `/api/chat`（Web UI）以及 `/v1/chat/completions` / `/v1/responses` 上都可用。

技能与你自己的 `tools` 可以共存：内置的技能工具会并入你发来的工具列表，TensorSharp 只
应答属于它自己的那几个，而对*你的*工具的调用照常回传给你——此时模型从技能里读到的内容
已经留在对话中。

服务端使用 `--code-exec` 启动后，同一个进程内循环还可使用 `shell`、`read_file`、
`write_file` 与 `apply_patch`（在 API 端点上，限于要求技能的请求）。这些内置调用始终留在 TensorSharp 内部；
工作区、沙箱、网络、安装与制品行为见[服务端 Agent 式代码执行](#服务端-agent-式代码执行)。

---

## 2. 兼容 OpenAI 的 API

### 列出模型

```bash
curl http://localhost:5000/v1/models
```

响应：
```json
{
  "object": "list",
  "data": [
    {"id": "Qwen3.5-9B-Q8_0", "object": "model", "owned_by": "local"}
  ]
}
```

### Chat Completions（非流式）

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is 2+3?"}
    ],
    "max_tokens": 50,
    "temperature": 0.7
  }'
```

响应：
```json
{
  "id": "chatcmpl-abc123...",
  "object": "chat.completion",
  "created": 1710500000,
  "model": "Qwen3.5-9B-Q8_0.gguf",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "2 + 3 = 5."},
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 20,
    "completion_tokens": 8,
    "total_tokens": 28,
    "prompt_tokens_details": {
      "cached_tokens": 0
    }
  }
}
```

`usage.prompt_tokens_details.cached_tokens` 与 OpenAI 官方的 KV 缓存命中扩展字
段一致：当后续轮次复用了上一轮的 prompt 前缀时，该值会接近 `prompt_tokens`，
客户端可由此判断本轮 TTFT 节省的程度，无需打开服务端的 Debug 日志。

### Chat Completions（流式）

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 50,
    "stream": true
  }'
```

每个 chunk 以 SSE 形式发送：
```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9,"prompt_tokens_details":{"cached_tokens":0}}}

data: [DONE]
```

末尾 chunk 的 `usage` 块同样会携带 `prompt_tokens_details.cached_tokens`，与
非流式响应保持一致。

当解析器暂扣尚无法归类的文本时（Nemotron-H Reasoning-128K 关闭思考、开头像推理的
回复，在证实是推理还是答案之前），流每 15 秒发送一行 SSE 注释而不是保持静默，
以免被代理的空闲超时切断。SSE 客户端会跳过它：

```
: keep-alive
```

`/v1/responses` 发送同样的注释，`/api/chat/ollama` 发送 message 为空的分块
（`"message":{"role":"assistant","content":""}`，`"done":false`）。

### Chat Completions + 推理（思维链）

能思考的模型（Qwen 3.5 / 3.6 / 3.8、Gemma 4、Nemotron-H、DeepSeek V4.1 等）默认关闭思考作答，
除非请求要求开启。以下任一方式即可开启：

- `"think": true`（TensorSharp 与 Ollama 的字段）；
- `"chat_template_kwargs": {"enable_thinking": true}`（llama.cpp、vLLM 与 SGLang 读取的字段）；
- `"reasoning_effort"` 取 `"none"`、`"off"` 以外的级别。OpenAI SDK 为推理模型发送的正是这个字段，
  Microsoft.Extensions.AI 的 `ChatOptions.Reasoning` 也是如此（见下文 .NET 一节）。`"none"` 表示不思考。

请求同时发送 `think` 或 `enable_thinking` 时，以该开关为准：`"think": false, "reasoning_effort": "high"`
会关闭可选思考。支持的级别为 `low`、`medium`、`high` 和 `xhigh`，其中 `minimal` 作为 `low` 的别名。实际效果取决于模板。Muse-Glimmer 1.5 区分四档，Qwen4 将 `medium` 映射为 `high`，GPT-OSS 将 `xhigh` 映射为 `high`。

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.8-9B-Q6_K",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "reasoning_effort": "high",
    "max_tokens": 4096
  }'
```

推理内容与答案分开返回，绝不混入 `content`。非流式回复放在 `message.reasoning_content` 中，
`message.thinking` 是同一段文本（该路由最早使用的字段名）：

```json
"message": {
  "role": "assistant",
  "content": "17 × 23 = 391.",
  "reasoning_content": "17 × 20 = 340 and 17 × 3 = 51, so 340 + 51 = 391.",
  "thinking": "17 × 20 = 340 and 17 × 3 = 51, so 340 + 51 = 391."
}
```

流式回复在 `delta.content` 分块之前以 `delta.reasoning_content` 分块发送：

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"reasoning_content":"17 × 20 = 340"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"17 × 23 = 391."},"finish_reason":null}]}
```

llama.cpp 服务端、vLLM 与 DeepSeek API 返回的也是这些字段；OpenAI .NET 技术栈
（Microsoft.Extensions.AI.OpenAI 10.4.0 及以后）把它们转换为 `TextReasoningContent`。
之前轮次的推理内容以助手消息上的 `reasoning_content` 发回，模板会把它渲染到模型训练时看到它的位置。

#### 推理可以持续多久

- **没有输出上限**（请求未携带 `max_tokens` / `max_completion_tokens` / `num_predict`，且服务端启动时未设置
  `--max-tokens` / `MAX_TOKENS`）：回复只受上下文窗口约束，推理也没有预算，模型想思考多久就思考多久，与
  llama.cpp 服务端一致。重复检测仍会终止推理中的循环。
- **有输出上限 N**（请求自己的，或服务端的 `--max-tokens`）：推理最多使用 N 的 **四分之三**（N 不小于 512
  时；更小的 N 不设预算），答案始终保留四分之一。例如 `"max_tokens": 8000` 时，思考在 6,000 个 token 处停止，
  尽管还剩 2,000 个——这就是推理会在你的 `max_tokens` 之前停止的原因。此时：
  - 有训练过的闭合 token 的模型族（DeepSeek V4.1、Nemotron 3.5 / Omni、Qwen 3.5-3.8、GLM 5.x）会闭合推理，
    并在 N 剩余的部分内作答，以 `stop` 结束（答案也写满时为 `length`）。
  - 其他模型族在此结束该轮，`finish_reason: "length"`（Ollama 为 `done_reason: "length"`，Anthropic 为
    `stop_reason: "max_tokens"`，Responses 为 `status: "incomplete"` 与 `max_output_tokens`），服务端日志记为
    `thinking_budget`。
- 请求自己更小的预算（Anthropic 的 `thinking.budget_tokens`）会降低该上限，服务端的 `TS_THINKING_BUDGET` 会取代它
  （`0` 取消上限）。若希望模型思考更久，请调大 `max_tokens` 或不传它。

在 JSON 语法从第一个 token 起生效的模型族上（即结构化输出说明中未列出的模型族），
`response_format` 与 `reasoning_effort` 同时出现时关闭思考运行，服务端记录一次日志；
这些模型族上 `"think": true` 与 `response_format` 同时出现仍返回 HTTP 400。

### Chat Completions + JSON 模式

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [
      {"role": "user", "content": "Return a JSON object with keys answer and confidence for 2+3."}
    ],
    "response_format": {"type": "json_object"},
    "max_tokens": 80
  }'
```

响应：
```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "{\"answer\":5,\"confidence\":\"high\"}"
    },
    "finish_reason": "stop"
  }]
}
```

### Chat Completions + 结构化输出（`json_schema`）

TensorSharp.Server.Host 接收 OpenAI Chat Completions 的 `response_format` 形式，会向 prompt 中注入严格 JSON 指令，在解码时用依据 schema 构建的 JSON 语法约束输出（默认开启；见 Python 示例之后的注意事项），并在返回前对最终输出进行校验。

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [
      {
        "role": "system",
        "content": "You are a concise extraction assistant."
      },
      {
        "role": "user",
        "content": "Extract the city and country from: Paris, France."
      }
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "location_extraction",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": { "type": "string" },
            "country": { "type": "string" },
            "confidence": { "type": ["string", "null"] }
          },
          "required": ["city", "country", "confidence"],
          "additionalProperties": false
        }
      }
    },
    "max_tokens": 120
  }'
```

响应：
```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": "{\"city\":\"Paris\",\"country\":\"France\",\"confidence\":null}"
    },
    "finish_reason": "stop"
  }]
}
```

### Chat Completions + 图片（多模态，OpenAI 格式）

```bash
IMG_B64=$(base64 < photo.png | tr -d '\n')
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"gemma-4-E4B-it-Q8_0.gguf\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"What is in this image?\"},
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$IMG_B64\"}}
      ]
    }],
    \"max_tokens\": 200
  }"
```

<a id="chat-completions--视频deepseek-v41qwen-38-flash-next"></a>
### Chat Completions + 视频

在支持视频的模型上，用 `video_url` 传入 base64 编码的 MP4、WebM 或 MOV 数据 URI，并通过 `--mmproj` 加载对应投影器。服务端按时间顺序抽帧，具体处理方式由模型决定。

- DeepSeek V4.1 为每帧添加时间标签。
- [Qwen 3.8 Flash Next](../docs/models/qwen38-flash-next_zh-cn.md#视频输入) 使用 Qwen-VL 视频布局与递增的时间轴 M-RoPE 坐标。
- [Muse-Glimmer 1.5](../docs/models/muse-glimmer_zh-cn.md#muse-glimmer-15) 将时间上足够接近的两帧合成一个时序块，并标注第一帧的时间。1.0 版只接收静态图片。
- LFM3-Omni 自行读取视频和音轨，见下一节。

```bash
VID_B64=$(base64 < clip.mp4 | tr -d '\n')
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"DeepSeek-V4.1-Flash-Q2_K-00001-of-00007.gguf\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"这段视频里发生了什么？\"},
        {\"type\": \"video_url\", \"video_url\": {\"url\": \"data:video/mp4;base64,$VID_B64\", \"fps\": 1, \"max_frames\": 3}}
      ]
    }],
    \"max_tokens\": 200
  }"
```

服务端抽帧默认使用 1 fps、最多 16 帧，可用 `VIDEO_SAMPLE_FPS`、`VIDEO_MAX_FRAMES` 调整。请求中的 `fps`（大于 0 且不超过 60）和 `max_frames`（1–64）优先。服务端不会下载远程 HTTP URL。

### Chat Completions + 图像、视频与音频（LFM3-Omni）

带投影器（`--mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf`）的 LFM3-Omni-2B 可以在一条消息中接收图像、音频与视频。
`video_url` 片段会被保存并由模型自己读取：每秒 2 帧（最多 384 帧）并带上音轨，与 llama.cpp 和 Hugging Face
的读取方式相同，因此 `fps` / `max_frames` 不起作用，宿主也不抽帧。没有投影器（或使用 LFM3-1.7B）时，
所有媒体片段都以 HTTP 400 拒绝。

```bash
VID_B64=$(base64 < clip.mp4 | tr -d '\n')
WAV_B64=$(base64 < question.wav | tr -d '\n')
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"LFM3-Omni-2B-Q4_K_M.gguf\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"Answer questions about the video using what you see and hear.\"},
      {\"role\": \"user\", \"content\": [
        {\"type\": \"video_url\", \"video_url\": {\"url\": \"data:video/mp4;base64,$VID_B64\"}},
        {\"type\": \"input_audio\", \"input_audio\": {\"data\": \"$WAV_B64\", \"format\": \"wav\"}},
        {\"type\": \"text\", \"text\": \"回答音频里关于这段视频的问题。\"}
      ]}
    ],
    \"temperature\": 0,
    \"max_tokens\": 200
  }"
```

模型看到的一条消息中，媒体在文本之前：先静态图，再视频，然后是音频。语音识别请使用系统提示 `Perform ASR in English.`
（或其他语言），并只发送音频。见[模型卡](../docs/models/lfm3_zh-cn.md#媒体输入)。

### Chat Completions + 工具调用

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "获取某城市的当前天气。",
        "parameters": {
          "type": "object",
          "properties": {
            "city":  {"type": "string"},
            "units": {"type": "string", "enum": ["c", "f"]}
          },
          "required": ["city"]
        }
      }
    }],
    "max_tokens": 200
  }'
```

默认由模型决定是否调用工具。要从客户端声明的 `tools` 中选择一项，使用 `"tool_choice": "required"`。要指定上例的函数，使用 `"tool_choice": {"type":"function","function":{"name":"get_weather"}}`。缺少客户端工具或指定的名称未声明时返回 HTTP 400。

DeepSeek V4.1、MiniMax-M3、LFM3 与使用 Qwen4 模板的模型在解码时用语法强制执行这两种选择。Qwen4 和 Qwen 3.8 Flash Next 共用架构标识，但 Flash Next 和上例的 Qwen 3.5 都只校验选择，模型仍可直接回复文本。[语法约束说明](../docs/structured_output_grammar.md#required-and-named-tool-calls)介绍了思考和并行调用的处理。

使用默认选择时，Qwen4 与 LFM3 在开始调用之前可以自由输出；一旦写出 `<tool_call>`，就会[由语法约束到调用结束](../docs/structured_output_grammar.md#calls-the-model-opens-itself)：只能是已声明的函数，必需参数齐全，取值符合声明的类型，结束标签完整。

模型发出工具调用时，响应使用 OpenAI 风格字段：

```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_abc123",
        "type": "function",
        "function": {
          "name": "get_weather",
          "arguments": "{\"city\":\"Paris\",\"units\":\"c\"}"
        }
      }]
    },
    "finish_reason": "tool_calls"
  }]
}
```

将 assistant 的 `tool_calls` 与一条 `{"role": "tool", "tool_call_id": "...", "content": "..."}` 消息追加到 messages，即可继续工具循环。

`"stream": true` 时，模型一写出调用名，调用就会打开：一个 `tool_calls` 增量，含 `index`、`id`、`type` 与
`function.name`，`arguments` 为空。调用完整后，同一 `index` 的第二个增量一次性给出完整的 `arguments` 字符串，
已按工具的 schema 定型（参数不逐段流出）。在调用名之后被截断（`max_tokens`）或无法解析的调用保留空的 `arguments`
（不是 JSON），也不会使 `finish_reason` 成为 `tool_calls`（被 token 预算截断的调用以 `length` 结束流）：只有参数能解析时
才执行调用。这样的调用可以原样放回后续请求的历史中：空的 `arguments` 按无参数读取。
非流式回复的 `message.tool_calls` 中则完全不列出这样的调用。
DeepSeek V4.1（DSML）、MiniMax M3 与 Inkling 2 的调用要等整个调用块或消息完整后才能读取，因此仍像以前一样，每个调用
以一个同时含名称与参数的增量送达。

### 自带工具的智能体客户端（pi、Codex、opencode）

[pi](https://pi.dev) 这类编码智能体会发送自己的工具（`read`、`bash`、`edit`、`write`）并自行执行。这类请求与 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama` 上的所有请求一样（无论是否自带工具），只用客户端自己的消息与工具渲染：

- **除非请求要求，否则不加服务端工具。** 不加入技能目录、技能工具、`--code-exec` 工具、子智能体工具与 MCP 工具（`--mcp`、`--mcp-config` 以及 Web UI 开启的服务器），也不套用运营者的 `--skill` 选择。`"skills": ["pdf"]` 提供所点名的技能（不公布目录中的其他技能），`"skills_discovery": true` 提供目录；在 `--code-exec` 下两者都会带上代码工具。`"multi_agent": true` 在服务端允许时提供委派，`"mcp_servers": ["fetch"]` 只提供所列 MCP 服务器的工具（不含其他已开启的服务器；服务端没有的名称不添加任何工具）。没有这条规则时，pi 的每一轮都带着服务端的技能目录和另外七个工具：同一句 "hello" 的提示从 3,798 个 token 涨到 6,843 个；让 4B 模型读一个文件时，它先调用了八次 `skills_list`，最后回答看不到该文件（issue #285）。不带工具的普通补全也有同样问题：PC Watch 的五引擎对比（2026-12-14）发现，其他引擎计为约 1,900 个 token 的提示，TensorSharp 报告为约 5,270 个，多出的部分就是服务端的技能目录、说明与工具声明。Web UI 的 `/api/chat` 保留服务端工具。
- **`developer` 即 `system`。** 对配置了 `"reasoning": true` 的模型，pi 用 `developer` 消息发送指令。只认识 `system` 的模板（例如 Qwen 3.5 的模板）以前会不报错地丢掉这条消息；现在它按 system 消息渲染，与 llama.cpp 一致。GPT-OSS（Harmony）、DeepSeek V4.1、MiniMax-M3、GLM-5.x 与 Gemma 4 保留各自对该角色的处理。
- **思考。** `"think": true` 与 `"chat_template_kwargs": {"enable_thinking": true}` 是同一个开关；pi 的 `qwen-chat-template` 思考格式发送后者。两者都未发送时，`none`、`off` 以外的 `reasoning_effort` 开启思考，因此配置了 `"reasoning": true` 而没有 `thinkingFormat` 的 pi 模型（它会发送 `reasoning_effort`）会思考。`reasoning_effort` 也接受 OpenAI 的 `none`、`minimal` 与 `xhigh`。
- **用量就是实际提示。** 中间没有服务端的内部轮次，`prompt_tokens` 就是客户端所发提示的大小；pi 把这个数当作上下文占用。

服务端以 `MAX_CONTEXT=16384 ... --max-tokens 8192` 启动时，pi 的 `models.json`（`~/.pi/agent/models.json`）：

```json
{
  "providers": {
    "tensorsharp": {
      "baseUrl": "http://127.0.0.1:5000/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "models": [
        {
          "id": "mica-v0.1-4b-Q4_K_M",
          "reasoning": true,
          "contextWindow": 16384,
          "maxTokens": 8192,
          "compat": { "thinkingFormat": "qwen-chat-template" }
        }
      ]
    }
  }
}
```

`id` 是 `GET /v1/models` 列出的托管模型名（GGUF 文件名去掉 `.gguf`）。把 `contextWindow` 设为服务端的上下文长度。上下文距 `contextWindow` 不足 `compaction.reserveTokens`（默认 16,384）时 pi 就开始压缩，所以在 16K 窗口下应在 pi 的 `settings.json` 中调低它，例如 `{"compaction": {"reserveTokens": 4096}}`。移除旧轮次后提示仍放不进服务端窗口时，服务端返回 HTTP 400 和 `"code": "context_length_exceeded"`，pi 能识别它并通过压缩处理。

[`examples/pi-coding-agent/`](../examples/pi-coding-agent/README_zh-cn.md) 是一套完整配置：Apple Silicon 上带 DFlash2 草稿模型的 Qwen3.8-27B、启动脚本、pi 的 `models.json` 与 `settings.json`、一个 SDK 程序，以及由 pi 修好示例项目中失败测试的端到端检查。

要用模型仓库里的 `chat_template.jinja` 代替 GGUF 中的模板，以 `--chat-template-file chat_template.jinja` 启动服务端。只有模板文本改变；输出解析器、服务端解析的工具调用格式和 BOS 处理仍沿用该模型族的。

服务端启动时自己发出的单 token 预热请求在日志中记为 `chat.start ... origin=prefix-cache-warmup maxTokens=1` 与 `chat.complete tokens=1 origin=prefix-cache-warmup ... finishReason=max_tokens`，它们不是客户端请求。

### Chat Completions + Agent Skills

同样的 `skills` / `skills_discovery` 字段在 OpenAI 接口以及 `/v1/responses` 上同样可用；两者都不发送的请求得不到技能：

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E4B-it-Q8_0.gguf",
    "messages": [{"role": "user", "content": "把这些数字做成一张带图表的电子表格。"}],
    "skills": ["xlsx"],
    "max_tokens": 800
  }'
```

返回的是一条普通的 `chat.completion`。对支持工具调用的模型族，所有内置技能或代码
调用都发生在服务端内部；OpenAI SDK 无需改动，也不会看到它无法执行的内置调用。
调用者定义的工具仍会照常返回。Qwen 3.8 Flash Next（`qwen4exp`）支持这两条路径。
没有结构化工具解析器的模型族使用选中技能内联回退，并且不会获得代码工具。

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="gemma-4-E4B-it-Q8_0.gguf",
    messages=[{"role": "user", "content": "帮我填好这个 AcroForm 表单，并说明你填了什么。"}],
    max_tokens=800,
    extra_body={"skills": ["pdf"], "skills_discovery": False},
)
print(response.choices[0].message.content)
```

提示词预算、披露循环与安全模型等设计说明见
[Agent Skills in TensorSharp](../docs/agent_skills.md)（英文）。

### Responses API（`/v1/responses`）

`POST /v1/responses` 接受 OpenAI Responses 形式：`input`（字符串或输入项数组），以及可选的
`instructions`、`max_output_tokens`、`stream`、`store`、`reasoning`（对象即开启思维链，
`{"effort": "none"}` 除外；`reasoning.effort` 作为推理强度读取）、`tools`，并以 `text.format` 代替 `response_format`。
采样字段与 Chat Completions 的顶层字段相同，`skills`、`skills_discovery` 与 `multi_agent`
字段在这里同样可用。

```bash
curl -X POST http://localhost:5000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "instructions": "You are a helpful assistant.",
    "input": "What is 2+3?",
    "max_output_tokens": 50
  }'
```

响应（节选）：

```json
{
  "id": "resp_...",
  "object": "response",
  "status": "completed",
  "model": "Qwen3.5-9B-Q8_0.gguf",
  "output": [{
    "id": "msg_...",
    "type": "message",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "2 + 3 = 5.", "annotations": []}]
  }],
  "store": true,
  "usage": {
    "input_tokens": 20,
    "output_tokens": 8,
    "total_tokens": 28,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0}
  }
}
```

因 token 预算用尽而被截断的回复带有 `status: "incomplete"` 与
`incomplete_details: {"reason": "max_output_tokens"}`。设置 `"stream": true` 时，服务端发送
带类型的 SSE 事件（`response.created`、`response.output_item.added`、
`response.output_text.delta`……`response.completed`，失败时为 `response.failed`）。

开启思考时，`output` 以一个 `reasoning` 项开头，其 `summary` 以一个 `summary_text` 片段承载模型的
完整推理内容。没有另外的精简摘要：`summary` 是 OpenAI API 填写、其 SDK 读取的字段。

```json
"output": [
  {"id": "rs_...", "type": "reasoning", "status": "completed",
   "summary": [{"type": "summary_text", "text": "17 × 20 = 340 and 17 × 3 = 51 ..."}]},
  {"id": "msg_...", "type": "message", "status": "completed", "role": "assistant",
   "content": [{"type": "output_text", "text": "17 × 23 = 391.", "annotations": []}]}
]
```

流式时先发送推理项，与 OpenAI 流式发送推理摘要的方式相同：`response.output_item.added`（`reasoning` 项）、
`response.reasoning_summary_part.added`、每段一个 `response.reasoning_summary_text.delta`、
`response.reasoning_summary_text.done`、`response.reasoning_summary_part.done` 与 `response.output_item.done`；
消息项随后位于下一个 `output_index`。`usage.output_tokens_details.reasoning_tokens` 统计推理 token。
在 `input` 中放在助手消息之前发回的 `reasoning` 项即该消息的推理内容，与 Chat Completions 上的
`reasoning_content` 相同；读取其 `summary_text` 片段，没有摘要时读取 `reasoning_text` 内容片段。

除非请求发送 `"store": false`，完成的响应都会被保存，可通过 `GET /v1/responses/{id}` 再次
获取（响应已不在存储中时返回 404）。存储默认在内存中，受 `TS_RESPONSES_STORE_TTL_MINUTES`（默认 60）与
`TS_RESPONSES_STORE_MAX_ENTRIES`（默认 1000）限制；服务启动时传入 `--redis-url` 或设置
`TS_RESPONSES_STORE_REDIS_URL` 则改存 Redis。每个请求都是自包含的：`previous_response_id`
会以 HTTP 400 拒绝，请在 `input` 中带上之前的轮次。自己运行工具循环的客户端以同样方式发回响应的输出项：
`function_call` 条目（同一个 assistant 轮次，其前的 `message` 与 `reasoning` 条目也属于该轮），再为每个调用附上一条
`function_call_output`：

```json
"input": [
  {"type": "message", "role": "user", "content": "巴黎天气怎么样？"},
  {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
  {"type": "function_call_output", "call_id": "call_1", "output": "晴，22 摄氏度"}
]
```

`arguments` 必须是 JSON 对象（按返回时的文本形式）；`output` 为字符串或 `input_text` 片段数组。其他非消息条目
（`item_reference`、内置工具调用）会被跳过，并在服务端日志中记录警告。`text.format` 不能与 `reasoning` 或
`tools` 同时使用（HTTP 400）。

流式响应在模型写出调用名时立即添加 `function_call` 条目（`response.output_item.added`，`status: "in_progress"`，
带 `name` 与 `call_id`，`arguments` 为空）。调用完整后，它收到一个含完整参数的
`response.function_call_arguments.delta`、`response.function_call_arguments.done` 和 `response.output_item.done`
（`status: "completed"`）。在调用名之后被截断的调用以 `status: "incomplete"`、`arguments` 为空的条目结束，
所在响应为 `incomplete`。

消息项同样接受媒体内容片段：`{"type": "input_image", "image_url": "data:image/...;base64,..."}`、
`{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`。支持 Chat Completions
[`video_url`](#chat-completions--视频) 的模型族也可使用
`{"type": "input_video", "input_video": {"url": "data:video/mp4;base64,...", "fps": 1, "max_frames": 16}}`——
即 embeddings API 的 `input_video` 片段，并带有 `video_url` 的可选抽帧字段。其他模型族以 HTTP 400 拒绝 `input_video`。

### .NET：OpenAI SDK、Microsoft.Extensions.AI 与 Agent Framework

官方 `OpenAI` 包、`Microsoft.Extensions.AI.OpenAI`（MEAI）与 `Microsoft.Agents.AI.OpenAI`
（Microsoft Agent Framework）只需改用本服务的地址即可使用。`ChatOptions.Reasoning` 请求思考，
推理内容以 `TextReasoningContent` 返回，与答案的 `TextContent` 分开。在 `ChatClient`
（Chat Completions）上，MEAI 把级别作为 `reasoning_effort` 发送并读取 `reasoning_content`；在
`ResponsesClient`（Responses API）上发送 `reasoning.effort` 并读取推理项。两种客户端、流式与非流式、
智能体与 `IChatClient` 均可：

```csharp
// dotnet add package OpenAI
// dotnet add package Microsoft.Extensions.AI.OpenAI
// dotnet add package Microsoft.Agents.AI.OpenAI
using System.ClientModel;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using OpenAI;
using OpenAI.Chat;

var options = new OpenAIClientOptions { Endpoint = new Uri("http://localhost:5000/v1") };
var client = new ChatClient("Qwen3.8-9B-Q6_K", new ApiKeyCredential("not-needed"), options);

var agentOptions = new ChatClientAgentOptions
{
    Name = "LeadAgent",
    ChatOptions = new ChatOptions
    {
        Instructions = "你是一个助手",
        // 以 reasoning_effort "high" 发送：开启思考。ReasoningEffort.None 关闭思考。
        Reasoning = new() { Effort = ReasoningEffort.High },
    },
};
AIAgent agent = client.AsAIAgent(agentOptions);

await foreach (AgentResponseUpdate update in agent.RunStreamingAsync("c#写一个计算当前月天数的方法"))
{
    foreach (AIContent content in update.Contents)
    {
        switch (content)
        {
            case TextReasoningContent reasoning:
                Console.ForegroundColor = ConsoleColor.Blue;
                Console.Write(reasoning.Text);
                Console.ResetColor();
                break;
            case TextContent text:
                Console.Write(text.Text);
                break;
        }
    }
}
```

`client.AsIChatClient()` 的 `GetStreamingResponseAsync` 与 `GetResponseAsync` 得到相同的内容
（非流式的 `ChatResponse` 在文本旁带一个 `TextReasoningContent`）。Responses API 的用法相同：

```csharp
using OpenAI.Responses;

#pragma warning disable OPENAI001 // Responses 客户端标记为实验性
ResponsesClient responses = new OpenAIClient(new ApiKeyCredential("not-needed"), options).GetResponsesClient();
AIAgent agent = responses.AsAIAgent(agentOptions, model: "Qwen3.8-9B-Q6_K");   // 或 responses.AsIChatClient("Qwen3.8-9B-Q6_K")
```

通过 Microsoft.Extensions.AI.OpenAI 11.0.0 进行的流式 Responses 调用需要它编译时所用的 `OpenAI`
包版本 2.14.0。OpenAI 2.15.0 改变了 `ResponsesClient.CreateResponseStreamingAsync` 的返回类型，
因此使用 2.15.0 时 MEAI 的流式 Responses 调用在发出请求前就会抛出 `MissingMethodException`。
这是客户端包的问题，与服务端无关；Chat Completions 在两个版本下都可用。

本服务在 Responses 请求之间不保存对话（`previous_response_id` 返回 HTTP 400）。`ResponsesClient`
上的智能体会话在开启存储输出时以 `previous_response_id` 继续第二轮，因此多轮会话请关闭存储输出，
每轮都会发送完整历史：

```csharp
#pragma warning disable MAAI001
IChatClient chat = responses.AsIChatClientWithStoredOutputDisabled("Qwen3.8-9B-Q6_K");
AIAgent agent = new ChatClientAgent(chat, agentOptions);
```

`ChatClient` 上的会话无需任何设置：Chat Completions 每次都发送历史。
[`eng/validation/OpenAISdkReasoningRepro`](../eng/validation/OpenAISdkReasoningRepro/Program.cs)
会对服务端逐一运行上述各条路径，并报告每条路径收到的内容。

### 实时语音对话（`/v1/realtime`）

`/v1/realtime?model=...` 是一个使用 OpenAI Realtime 协议的 WebSocket。客户端持续发送用户麦克风的声音；服务端找出用户每一轮话的
起止，逐一回答，并在用户打断时停下。OpenAI 的 SDK 与 Microsoft.Extensions.AI 的 `IRealtimeClient` / `IRealtimeClientSession`
只需改用本服务的地址即可连接。

模型必须能听语音，因此要加载它的音频编码器。有三个模型还能说话：

| | [Sophon-Realtime-4B-Flash](../docs/models/sophon-realtime_zh-cn.md) | [Sophon-Realtime v2 29B](../docs/models/sophon-realtime-v2_zh-cn.md) | [LFM3-Omni-2B](../docs/models/lfm3_zh-cn.md#实时对话) |
|---|---|---|---|
| 配置 | [`sophon-realtime-4b-flash.json`](../config/sophon-realtime-4b-flash.json) | [`sophon-realtime-v2-29b-q4.json`](../config/sophon-realtime-v2-29b-q4.json) | [`lfm3-omni-2b.json`](../config/lfm3-omni-2b.json) |
| 适合 | 中文与英文的实时对话 | 同上，以及需要思考的问题：边想边说 | 还要看图、调用函数的小模型场景 |
| 一轮何时结束 | 由模型根据用户的声音判断 | 同左 | 静音 0.5 秒 |
| 能说 | 中文、英文 | 中文、英文 | 18 种语言 |
| 转写用户的话 | 否 | 是 | 是 |
| 看图片 | 否 | 是（ear 旁边要有 `visual.safetensors`） | 是，但没有在实时对话中测试过 |
| 用[由录音制作的音色](#用录音制作音色v1audiovoices)说话 | 是 | 是 | 否 |
| 函数 | 较弱 | 支持 | 支持（指令用英文，或不给指令） |

`GET /v1/models` 会在这类模型的 `capabilities` 中列出 `"realtime"`。能听但不会说的模型，例如加载了 mmproj 的
Gemma 4 E4B，以文字回答：其会话的 `output_modalities` 为 `["text"]`。

**C#**，使用 `Microsoft.Extensions.AI.OpenAI`。程序把一段录音当作麦克风发送，并把语音回答写入文件：

```csharp
// dotnet add package Microsoft.Extensions.AI.OpenAI
#pragma warning disable MEAI001, OPENAI002 // 实时类型标记为实验性
using System.ClientModel;
using Microsoft.Extensions.AI;
using OpenAI.Realtime;
using RealtimeAudioFormat = Microsoft.Extensions.AI.RealtimeAudioFormat;
using RealtimeSessionOptions = Microsoft.Extensions.AI.RealtimeSessionOptions;

const string Model = "Sophon-Realtime-4B-Flash-Q8_0";
var server = new RealtimeClientOptions { Endpoint = new Uri("http://localhost:5000/v1") };
using IRealtimeClient client = new OpenAIRealtimeClient(new RealtimeClient(new ApiKeyCredential("not-needed"), server), Model);
await using IRealtimeClientSession session = await client.CreateSessionAsync(new RealtimeSessionOptions
{
    Instructions = "你是一个语音助手，回答要简短。",
    Voice = "chelsie",
    OutputModalities = ["audio"],
    InputAudioFormat = new RealtimeAudioFormat("audio/pcm", 24000),     // 16 位小端单声道，双向相同
    OutputAudioFormat = new RealtimeAudioFormat("audio/pcm", 24000),
    VoiceActivityDetection = new VoiceActivityDetectionOptions { Enabled = true, AllowInterruption = true },
    TranscriptionOptions = new TranscriptionOptions { SpeechLanguage = "zh" },   // 指明对话的语言
});

// 麦克风：每次 20 ms，包括静音，会话持续多久就发送多久。这里先发送文件，然后是静音。
using var stop = new CancellationTokenSource();
Task microphone = Task.Run(async () =>
{
    using FileStream recording = File.OpenRead("question.pcm");
    var piece = new byte[960];
    while (!stop.IsCancellationRequested)
    {
        Array.Clear(piece);
        recording.ReadAtLeast(piece, piece.Length, throwOnEndOfStream: false);
        await session.SendAsync(new InputAudioBufferAppendRealtimeClientMessage(new DataContent(piece, "audio/pcm")));
        await Task.Delay(20);
    }
});

using FileStream loudspeaker = File.Create("reply.pcm");
await foreach (RealtimeServerMessage message in session.GetStreamingResponseAsync())
{
    if (message is OutputTextAudioRealtimeServerMessage part)
    {
        if (message.Type == RealtimeServerMessageType.OutputAudioDelta) loudspeaker.Write(Convert.FromBase64String(part.Audio!));
        if (message.Type == RealtimeServerMessageType.OutputAudioTranscriptionDelta) Console.Write(part.Text);
    }
    else if (message.RawRepresentation is RealtimeServerUpdateInputAudioBufferSpeechStarted)
    {
        // 用户开始说话：停止播放剩余的回复（服务端已经停止生成）。
    }
    else if (message is ErrorRealtimeServerMessage error)
    {
        Console.WriteLine($"错误：{error.Error?.Message}");
    }
    else if (message.Type == RealtimeServerMessageType.ResponseDone)
    {
        break;   // 示例只要一个回答；真正的对话会继续下去
    }
}
stop.Cancel();
await microphone;
```

录音可以用 `ffmpeg -i question.wav -f s16le -ac 1 -ar 24000 question.pcm` 生成，回答可以用
`ffplay -f s16le -ar 24000 reply.pcm` 播放。与聊天一样，`client.AsBuilder().UseFunctionInvocation().Build()` 会自动执行函数。

**Python**，使用 OpenAI 的 SDK：

```python
# pip install "openai[realtime]"
import asyncio, base64
from openai import AsyncOpenAI

async def main():
    client = AsyncOpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")
    pcm = {"type": "audio/pcm", "rate": 24000}          # 16 位小端单声道
    async with client.realtime.connect(model="Sophon-Realtime-4B-Flash-Q8_0") as server:
        await server.session.update(session={
            "type": "realtime",
            "instructions": "你是一个语音助手，回答要简短。",
            "audio": {
                "input": {"format": pcm, "turn_detection": {"type": "semantic_vad"}},
                "output": {"format": pcm, "voice": "chelsie", "language": "zh"},
            },
        })

        async def microphone():                         # 每次 20 ms，包括静音
            with open("question.pcm", "rb") as file:
                while True:
                    piece = file.read(960)
                    await server.input_audio_buffer.append(audio=base64.b64encode(piece.ljust(960, b"\0")).decode())
                    await asyncio.sleep(0.02)

        talking = asyncio.create_task(microphone())
        with open("reply.pcm", "wb") as loudspeaker:
            async for event in server:
                if event.type == "response.output_audio.delta":
                    loudspeaker.write(base64.b64decode(event.delta))
                elif event.type == "response.output_audio_transcript.delta":
                    print(event.delta, end="", flush=True)
                elif event.type == "input_audio_buffer.speech_started":
                    pass                                # 停止播放剩余的回复
                elif event.type == "error":
                    print("错误：", event.error.message)
                elif event.type == "response.done":
                    break                               # 示例只要一个回答
        talking.cancel()

asyncio.run(main())
```

客户端需要自己做的事：

- **不要中断发送。** 一轮的结束要靠后面的静音来判断，所以麦克风的静音也要发送。
- 收到 `input_audio_buffer.speech_started` 时**停止扬声器**。服务端发送语音的速度快于播放，用户开始打断时，客户端手里还有一段没播完的
  回复。
- **消除回声。** 扬声器播放的声音不能再从麦克风传回来，否则模型会听到自己。可以戴耳机，或使用系统的回声消除。
- 知道语言时**指明语言**：`audio.input.transcription.language`，或 `audio.output.language`（TensorSharp 自己的字段，不会要求转写）。
  没有指明的会话由服务端从语音中判断。设为 `"audio": {"output": {"language": "auto"}}` 时，每一轮都会告诉模型用它刚听到的语言回答：
  适合会换语言的用户，或者指令和函数用的是另一种语言的情况。

**会话**（`session.update`；每个字段都可以随时修改，从下一个回复起生效）：

| 字段 | 取值 |
|---|---|
| `type` | `realtime`，或 `transcription`（只转写不回答；仅限能把听到的内容写下来的模型） |
| `instructions` | 系统提示。不给时使用模型自己的语音对话提示（如果有） |
| `output_modalities` | `["audio"]`（语音及其转写；会说话的模型的默认值）或 `["text"]` |
| `audio.input.format`、`audio.output.format` | `{"type": "audio/pcm", "rate": 24000}`（16 位小端单声道，默认）、`audio/pcmu`、`audio/pcma` |
| `audio.input.turn_detection` | 见下文 |
| `audio.input.transcription` | `{}` 或 `{"language": ...}`：由已加载的模型把用户的话写下来，与 `model` 写什么无关；`null` 表示不转写 |
| `audio.output.voice` | 模型的某个音色（见 `GET /v1/models`），也可以是[由录音制作的音色](#用录音制作音色v1audiovoices)：写名称，或 `{"id": ...}` |
| `audio.output.language`、`.temperature`、`.seed` | TensorSharp 自己的字段：对话的语言（语言代码，或 `auto`），以及语音的采样 |
| `tools`、`tool_choice`、`parallel_tool_calls` | 客户端的函数；`auto`、`none`、`required` 或 `{"type": "function", "name": ...}` |
| `reasoning.instructions` | TensorSharp 自己的字段：边想边说的模型（Sophon-Realtime v2）在思考时被告知的内容，例如日期或用户的名字。省略时它们得到 `instructions` |
| `max_output_tokens` | 一个数字，或 `"inf"` |
| `truncation` | `auto`（默认）或 `disabled`：较早的轮次是否离开模型的视野。Sophon-Realtime 与原项目的服务一样，保留最近 8 轮或 2 分钟的语音；对任何模型，对话占满上下文窗口的 60% 时，较早的一半都会被移除 |
| `temperature`、`top_p`、`top_k`、`min_p`、`repeat_penalty`、`seed` …… | TensorSharp 自己的字段：文本的采样，与[采样选项](#5-采样选项)相同 |

**轮次检测：**

| `turn_detection` | 用户的一轮何时结束 |
|---|---|
| `{"type": "server_vad"}` | 模型能判断时（Sophon-Realtime），由模型判断用户已经说完；否则静音 0.5 秒 |
| `{"type": "server_vad", "silence_duration_ms": 700}` | 静音达到该时长 |
| `{"type": "semantic_vad", "eagerness": "low" \| "medium" \| "high" \| "auto"}` | 由模型判断，最迟在静音 8、4 或 2 秒后（`auto` 为模型自己的上限）。不能判断的模型分别等待 1、0.5、0.3 或 0.5 秒静音 |
| `null` | 由客户端决定：先 `input_audio_buffer.commit`，再 `response.create` |

`create_response: false` 只找出轮次而不回答；`interrupt_response: false` 让回复在用户说话时继续；`threshold`（0 到 1，用于嘈杂环境）与
`prefix_padding_ms` 属于 `server_vad`。

**客户端事件：** `session.update`、`input_audio_buffer.append` / `commit` / `clear`、`conversation.item.create` / `retrieve` /
`truncate` / `delete`、`response.create`（也可以用 `"conversation": "none"` 和自己的 `input` 在对话之外生成回复）以及
`response.cancel`。**服务端事件**的名称与结构与 OpenAI 相同。

正在生成回复时，`response.create` 会被拒绝；但如果该回复已经调用了函数，请求会等到它结束，一起等待的多个请求合并为一个回答。如果回复调用了
多个函数，请先发送全部结果，再发送一次 `response.create`：已经开始的回答不知道之后才到的结果。

被用户打断的回复以状态为 `cancelled`、原因为 `turn_detected` 的 `response.done` 结束。对话中保留的是服务端估计用户已经听到的部分，前提是
客户端收到就立即播放，并且一个回复播完再播下一个。知道得更准确的客户端可以用 `conversation.item.truncate` 说明。

**图片。** 能看图的模型接受用户消息中的图片，以 data URL 发送：

```json
{"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
  {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."}]}}
```

图片一到，模型就开始读。不带文字的图片属于用户接下来说的话：发送之后，用户就可以直接用语音提问。也可以在同一条消息中用 `input_text`
附上文字，这时与任何文字消息一样，用 `response.create` 请求回答。以下图片会以 `error` 事件拒绝：不是 `data:image/...;base64,` 形式的 URL
（服务不会去下载图片）、无法读取、某一边不足 32 像素，或模型不能看图。`conversation.item.retrieve` 会返回图片；其他事件只显示
`{"type": "input_image"}`。较早的轮次离开模型的视野时（`truncation`），其中的图片也一起离开。不带文字的图片算作其后一轮的一部分，但连续的图片
只有最后四张如此：在它们之前的每一张都算作一轮。

**转写。** 会话中带有 `audio.input.transcription` 时，用户说的话通过
`conversation.item.input_audio_transcription.delta` 和 `.completed` 到达。回复不等待转写。Sophon-Realtime v2 在用户还在说话时就发送前面的字，
其 `item_id` 就是 `input_audio_buffer.speech_started` 给出的那个；其余的字在回复的第一声之后发送，没有回复时则立即发送。LFM3-Omni 到那时才开始
转写。`.completed` 中的文字根据整轮话写成，可能与各个 `delta` 拼起来的不同：请用它替换它们。Sophon-Realtime-4B-Flash 以 `.failed` 回应，代码为
`transcription_not_supported`。

与 OpenAI 服务的不同之处：

- 只有已加载的模型会回答；使用其他名称得到 HTTP 404 `model_not_found`。不检查密钥。
- 测试版协议（`OpenAI-Beta: realtime=v1`、`modalities`、`input_audio_format` 等）会被拒绝，并给出字段的新名称。不提供 WebRTC、SIP 与
  `/v1/realtime/client_secrets`。
- 以 `error` 事件拒绝的内容：已存储的 `prompt`、不为 1 的 `speed`、`idle_timeout_ms`、不是 data URL 的图片，以及函数以外的工具。接受但
  不起作用、并在服务日志中给出警告的内容：`noise_reduction`、`tracing`、`include`、`reasoning.effort` 和 `.summary`、图片的 `detail`，以及转写的 `prompt`、
  `keywords`、`languages`、`delay`。
- 网页可以从服务自己的源或同一台机器连接；其他来源得到 HTTP 403。
- 与其他路由一样，配置文件中的采样优先于请求中的采样，除非服务以 `--sampling-precedence request` 启动。

[`eng/validation/MeaiRealtimeProbe`](../eng/validation/MeaiRealtimeProbe/Program.cs) 用 Microsoft.Extensions.AI 的客户端对服务
进行对话、打断、函数、转写与手动轮次的测试，并报告每个回答用了多长时间。

### 用录音制作音色（`/v1/audio/voices`）

[Sophon-Realtime](../docs/models/sophon-realtime-v2_zh-cn.md#用录音制作音色)（v2 与 4B）可以用由 3 到 12 秒录音制作的音色说话。**只能使用你自己的
声音，或者声音的主人已经同意你使用的声音。**

```bash
# 制作一个音色
curl http://localhost:5000/v1/audio/voices \
  -F name=Anna -F consent=true -F audio_sample=@anna.wav

# 用它说话
curl http://localhost:5000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "DuplexJev-27B-Q4_K_M", "input": "Good morning!", "voice": "Anna"}' -o morning.wav

# 列出已加载模型的音色：模型自己的，以及由录音制作的（带有 created_at）
curl http://localhost:5000/v1/audio/voices

# 删除这个音色
curl -X DELETE http://localhost:5000/v1/audio/voices/Anna
```

第一条、第三条与最后一条命令的回答：

```json
{"id": "Anna", "object": "audio.voice", "name": "Anna", "created_at": 1798660800}
```

```json
{"object": "list", "data": [
  {"id": "chelsie", "object": "audio.voice", "name": "chelsie"},
  {"id": "Anna", "object": "audio.voice", "name": "Anna", "created_at": 1798660800}]}
```

```json
{"id": "Anna", "object": "audio.voice.deleted", "deleted": true}
```

| 表单字段 | 取值 |
|---|---|
| `name` | 音色的名称，也是它的 `id`：1 到 40 个字符，可以是任何文字的字母、数字、空格、连字符、点、撇号和下划线，以字母或数字开头。不区分大小写。已被其他音色使用的名称会被拒绝 |
| `consent` | `true`：你声明这是你自己的声音，或者声音的主人已经同意。OpenAI 的服务在这里要求的是一段同意录音的 id |
| `audio_sample` | 录音，最大 64 MB：WAV、MP3 或 Ogg Vorbis，以及平台能解码的其他格式。只有一个人说话，吐字清楚，环境安静。至少 3 秒；更长的录音只使用前 12 秒 |

不能制作音色时返回 HTTP 400 和原因：录音太短、太安静、已损坏或无法读取，名称已被使用，没有 `consent`，已经有 100 个音色，或已加载的模型不能制作
音色。`DELETE` 对不是由录音制作的音色返回 HTTP 404。其他来源的网页既不能制作也不能删除音色：HTTP 403。

凡是选择音色的地方都可以使用这个名称：`/v1/audio/speech` 的 `voice`，`/v1/chat/completions` 与 `/v1/responses` 的 `audio.voice`，
`/v1/realtime` 的 `audio.output.voice`，以及 [`/api/chat`](#语音回复speech) 的 `speech.voice`。各个 `/v1` 路由也接受 OpenAI 的
`{"id": "Anna"}`。删除音色时，正在用它说的回复会说完。

录音不会保留。音色是一组数值，保存在 `~/.tensorsharp/voices.json` 中，只有运行服务的用户能够读取；TensorAgent 在自己的数据文件夹里另有一个
文件。多个服务可以同时使用这个文件（它们借助旁边的 `voices.json.lock` 轮流修改），其中一个服务或你自己所做的修改无需重启即可生效。服务无法理解这个
文件时，会记录 `voices.unreadable`，并保持文件原样：在你修复或删除它之前，不能制作或删除音色。两个音色同名时使用第一个，并记录
`voices.repeated`。用 v2 制作的音色也能用于 4B，反过来也一样。

页面使用自己的两个路由。`POST /api/voices` 接受 `name`、`consent` 和名为 `recording` 的文件，返回
`{"name": "Anna", "speechOutput": {...}}`；`DELETE /api/voices/{name}` 返回 `{"speechOutput": {...}}`。其中的 `speechOutput` 与
[`/api/models`](#语音回复speech) 中的相同。

### 子智能体（`multi_agent`）

对能渲染工具声明且有工具解析器的模型族（除 Mistral 3、Hunyuan Dense 与 DiffusionGemma 之外的
所有聊天模型族），Web UI 的 `/api/chat` 请求，以及 `/v1/chat/completions`、`/v1/responses`、
`/v1/messages`、`/api/chat/ollama` 上发送 `"multi_agent": true` 的请求，会获得五个协调工具 ——
`spawn_agent`、`wait_agent`、`send_input`、`close_agent` 与 `list_agents` —— 无论是否启用了技能或 `--code-exec`。是否委派由模型决定。
与技能工具一样，这些调用在服务端内部执行，因此客户端拿到的仍是一条普通回复；用量统计包含
子智能体的 token。

每个子智能体都用同一个已加载模型运行，并拥有自己的对话。它从父级的 system/developer 指令与
分配给它的任务开始，拿不到父级的对话记录；KV 状态是复制而非共享的（父级的共享前缀会被做成
检查点，供兄弟子智能体恢复）。`explorer` 与 `reviewer` 子智能体只读；`worker` 同样只读，
除非服务启动时传入 `--agents-allow-worker-tools`。调用者定义的工具绝不会传给子智能体。
每个子智能体拥有独立工作区，只复制 `input_files` 明确指定的文件；相互独立的子智能体工具可以并行运行。
`depends_on` 指定兄弟任务依赖，只有前置任务全部成功才开始执行。修改结果单独导出，由父智能体审查并整合。
内置子智能体目前使用文件读写工具，命令由父智能体执行，因为现有沙箱不能保证子进程对其他工作区的读取隔离。
完整字段与限制见[任务依赖和权限说明](../docs/multi_agent.md)。

在 API 端点（`/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/api/chat/ollama`）上，请求除非发送
`"multi_agent": true`，否则保持单智能体；在 Web UI 的 `/api/chat` 上，除非请求发送 `"multi_agent": false`，否则开启委派：

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "把这次评审按三个模块拆开，并汇总发现。"}],
    "multi_agent": true,
    "max_tokens": 400
  }'
```

在 Web UI 上，`true`、省略该字段或非布尔值都遵循服务端策略；在 API 端点上只有 `true` 才请求委派。请求不能在以 `--no-multi-agent`（或
`TS_NO_MULTI_AGENT`）启动的服务上开启委派，也不能提高限额或开启 worker 工具。带
`json_object` / `json_schema` 类型 `response_format`（或 `text.format`）的请求，以及带
`"tool_choice": "none"` 的
`/v1/chat/completions` 请求，不会获得协调工具。服务端限额为
`--agents-max-concurrent`（3）、`--agents-max-count`（8）、`--agents-max-depth`（2）、
`--agents-max-rounds`（8）、`--agents-max-generations`（48）、`--agents-timeout`（180 秒）
与 `--agents-max-result-chars`（8000）。在 Web UI 流中，`wait_agent` 的进度帧会携带所有
子智能体的快照（见 [Web UI SSE](#4-web-ui-sseapichat)）。目前没有发布任何延迟、质量或委派率
测量数据；设计与验证工具见 [Multiple agents](../docs/multi_agent.md)（英文）。

### Jev 类型化判定（`/v1/systemone`）

当承载模型是 DiffusionGemma 时，`POST /v1/systemone` 针对一个 `state` 回答类型化问题 ——
`noul`（为真的概率）、`choice` 与 `score` —— 答案取自一步去噪的标签 logits，而不是生成的文本。
`state` 可以是字符串、JSON 对象或数组；服务端加载了视觉塔时，`images` 还可附带最多 8 张内联
图像（base64 或 `data:` URL）。`jev-latest` 与 `jev-preview` 是已加载模型的别名。下面的预设会
下载 Q4_K_M 模型与视觉分片，并在 `ggml_cuda` 上绑定 `127.0.0.1:5000`；其他硬件请覆盖
`--backend`：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/jev-diffusiongemma-q4.json
```

```bash
curl http://127.0.0.1:5000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jev-latest",
    "state": "Our production dashboard is down. Every customer gets a 503 error and nobody can sign in.",
    "questions": {
      "department": {"type": "choice", "instructions": "Which team should handle this ticket?",
                     "criteria": {"billing": "Payment, invoice or subscription questions",
                                  "technical": "Bugs, outages and integration failures",
                                  "sales": "Pricing and purchasing questions"}},
      "urgent": {"type": "noul", "instructions": "Does this describe an active production outage?"},
      "severity": {"type": "score", "instructions": "How severe is the incident?",
                   "criteria": ["No impact", "Minor inconvenience", "Service unusable"]}
    },
    "samples": 1,
    "seed": 42
  }'
```

响应结构：

```text
{"model": "diffusiongemma-26B-A4B-it-Q4_K_M.gguf",
 "answers": {
   "department": {"type": "choice", "choice": ..., "probabilities": {"billing": ..., "technical": ..., "sales": ...}, "confidence": ...},
   "urgent": {"type": "noul", "noul": ...},
   "severity": {"type": "score", "score": ..., "legend": {"0": "No impact", "1": "Minor inconvenience", "2": "Service unusable"}, "probabilities": {"0": ..., "1": ..., "2": ...}, "confidence": ...}},
 "usage": {"input_tokens": ..., "output_tokens": ...},
 "diagnostics": {"engine": "tensorsharp", "steps": 1, "images": 0, "seed": 42, ...}}
```

其余请求字段有 `instructions`、`samples`（1–32，或默认的 `"auto"`）、`auto_max`、
`auto_threshold`、`chunk_rows` 与 `chunk_prompt`；`steps` 必须为 1，`think` 必须为 0。
每个请求最多 64 个问题，每个问题 2 到 26 个选项。错误使用 `{"error": {"message", "type"}}`：
内容类型不是 `application/json` 时返回 415，JSON 格式错误返回 400，超过请求体上限（8 MiB，
`TS_JEV_MAX_BODY_MB` 可设为 1–64）返回 413，未通过校验返回 422，`model` 未知返回 404，
未加载 DiffusionGemma 模型（或带图像时未加载视觉塔）返回 503；已接纳的请求（含正在运行的
那一个）达到 `TS_JEV_MAX_PENDING`（默认 32）时返回 529 并带 `Retry-After: 1`，请求逐个执行。
图像字节按上传限额存储，因此也可能返回 413 或 507。概率语义、图像输入、`TS_JEV_MAX_CANVAS`
分块与验证见 [Jev 指南](../docs/models/jev_zh-cn.md)。

### 文本模型 LoRA 适配器（`lora`、`/v1/loras`）

已加载的文本 LoRA 适配器在 `/v1/chat/completions` 或 `/v1/responses` 上用
`"lora": "<名称>"` 按请求选择，只作用于该请求；省略、`null` 或 `"none"` 表示基础模型。
只有单设备、`cpu`/`ggml_cpu`/`ggml_cuda`/`cuda` 后端上的 `nemotron_h`、`mistral3`、
`hunyuan-dense`、`qwen3` 与 `qwen35` / `qwen35moe`（Qwen 3.5、3.6 与 3.8）模型族会应用适配器（Nemotron 应用于路由专家之外的所有投影：Mamba2 的
`ssm_in`/`ssm_out`、注意力 q/k/v/output、dense 的 `ffn_up`/`ffn_down`、共享专家、latent 的
`ffn_latent_down`/`ffn_latent_up`、路由器和 LM head；Qwen 应用于全注意力层的
q/k/v/output、dense 的 `ffn_gate`/`ffn_up`/`ffn_down` 与独立（untied）的 LM head，不应用于 Gated DeltaNet 层的投影和专家）。其他模型、后端或多 GPU 模式、未知名称，
或含有已加载模型无法应用的模块（例如路由专家 `*_exps`）的适配器，都会在任何流式输出之前返回 400；
适配器绝不会只应用一部分。

适配器是运维者 LoRA 目录 `--loras-dir <dir>`（或 `TS_LORAS_DIR`）中的文件，有两种形式。两者都以
基础 GGUF 的张量名加 `.lora_a` / `.lora_b` 后缀命名目标（例如 `blk.0.attn_q.weight.lora_a`
`[rank, in]` 与 `blk.0.attn_q.weight.lora_b` `[out, rank]`）；TensorSharp 会把 `attn_q/k/v`
与 `ffn_gate/up` 解析到加载时融合的投影上。

- llama.cpp 的 GGUF 适配器（`.gguf`），即 `convert_lora_to_gguf.py` 的输出：
  `general.type = adapter`、`adapter.type = lora`，alpha 来自 `adapter.lora.alpha`
  （与 llama.cpp 一样必须是 FLOAT32 值，其他类型会被拒绝），
  因子为 F32/F16/BF16/Q8_0。其 `general.architecture` 必须与已加载模型一致，或与基础 GGUF
  自身的标签一致（与 llama.cpp 相同，因此 `llama` 适配器适用于 GGUF 标为 `llama` 的 Mistral 3 基础模型）。
- `.safetensors` 文件，`r` 与 `lora_alpha`（以及 `use_rslora`）来自旁边的
  `adapter_config.json`，或 safetensors 元数据中的 `rank` / `alpha` 键。

两种形式中，alpha 为 0 或未给出都表示缩放为 1（无论是否启用 `use_rslora`），这与 llama.cpp 读取
`adapter.lora.alpha` 的方式相同；此时适配器列出的 `alpha` 等于 `r`。

训练得到的 PEFT 适配器（`adapter_model.safetensors`，张量名为 `base_model.model...lora_A.weight`）
会被拒绝，并提示使用 llama.cpp 的转换器：`python convert_lora_to_gguf.py <peft_adapter_dir> --base <hf_base_model_dir>`
生成要使用的 `.gguf`。DoRA、`fan_in_fan_out`、`alpha_pattern`、`rank_pattern`、`modules_to_save`、
`trainable_token_indices`、训练过的偏置（`bias` 不是 `"none"`、`lora_bias`）、`layer_replication`、
激活式 LoRA（`alora_invocation_tokens`、较早的 `invocation_string`，或 GGUF 中的 `adapter.alora.*`）、
PEFT 的 LoRA 变体（`kasa_config`、`arrow_config` 或 `use_bdlora` 取 null 或 false 以外的任何值；
`velora_config` 与 `monteclora_config` 可以加载，因为 PEFT 在推理时把两者都当作普通 LoRA 应用）、
会改写基础权重的 `init_lora_weights`（`"pissa"`、`"pissa_niter_<N>"`、`"olora"`、`"corda"`、
`"astra"`、`"loftq"`、`"lora_ga"`；除非 PEFT 保存时做了转换
（`save_pretrained(..., path_initial_model_for_weight_conversion=...)`，LoftQ 不支持），
这类适配器作用于改写后的权重之上）、不是 `true` 或 `false` 的
`use_dora`、`use_rslora`、`fan_in_fan_out` 或 `lora_bias`（PEFT 会把 `1` 或 `"true"` 当作开启）、
任何不是因子的张量、为负数或不是有限数值的 alpha（绝不会用秩代替），以及含有 NaN 或无穷大、或在乘上
`alpha / r` 与 `scale` 后溢出的因子同样会被拒绝。

目录顶层的每个适配器都会在启动时、模型加载之后，以去掉扩展名的文件名为名称加载。加载失败的文件会
连同原因记入日志并被跳过。

```bash
dotnet TensorSharp.Server.Host.dll --model mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf \
  --backend ggml_cuda --loras-dir /srv/loras

# 运行时再从该目录加载一个。"path" 相对于 --loras-dir（绝对路径只有位于其中时才接受）；
# "config" 与 "scale" 可选。
curl -X POST http://localhost:5000/v1/loras \
  -H "Content-Type: application/json" \
  -d '{"name": "math-v2", "path": "math/math-v2.safetensors", "scale": 0.8}'
# {"id":"math-v2","rank":16,"alpha":32,"modules":96,"summary":"lora math-v2: math-v2.safetensors (r=16, alpha=32, modules=96) config=adapter_config.json"}

# 列出适配器；"in_flight" 是此刻正在使用该适配器的请求数，"applicable" 表示已加载模型能否应用它
#（不能时 "reason" 说明原因）。GET /v1/models 在 "loras" 下列出同样的 "applicable" / "reason"。
curl http://localhost:5000/v1/loras

# 为单个请求使用它
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf", "lora": "math-v2", "messages": [{"role": "user", "content": "Integrate x^2."}]}'

# 卸载；已经在用它运行的请求会用它跑完
curl -X DELETE http://localhost:5000/v1/loras/math-v2
```

`POST /v1/loras` 加载一个适配器（名称已加载时为重新加载）：

| 字段 | 规则 |
|---|---|
| `name` | 1–64 个字母、数字、`.`、`_` 或 `-`，以字母或数字开头；不能是任意大小写的 `none` |
| `path` | `--loras-dir` 内已存在的 `.safetensors` 或 `.gguf` 适配器，相对于该目录 |
| `config` | 可选，`--loras-dir` 内的 `.json` 文件；省略时使用权重旁的 `adapter_config.json`（`.gguf` 适配器自带 alpha，不读取配置） |
| `scale` | 可选，有限数值，乘在 `alpha / r` 上 |

所有错误都使用 OpenAI 格式
`{"error": {"message", "type", "param", "code"}}`，`type` 为 `"invalid_request_error"`，5xx 则为
`"server_error"`：

| 状态码 | 场景 |
|---|---|
| 403（`code: "lora_loading_disabled"`） | 服务启动时没有 `--loras-dir` / `TS_LORAS_DIR`。旧版本在这里接受任意服务器路径。 |
| 400（`param: "path"` 或 `"config"`） | 路径没有指向目录内类型正确的已存在文件。不存在、在目录外、含 `..`、是目录、或经链接离开目录，都返回同一条消息，因此不会泄露服务器上存在哪些文件。 |
| 400（`param: "path"`） | 文件存在但无法加载：`LoRA adapter '<path>' could not be loaded: <reason>`。原因会指出张量、dtype、形状或 alpha，或说明文件被截断、无法读取，但绝不包含服务器路径；读取文件时未预料的失败只说明读取意外失败。完整异常只写入服务端日志。 |
| 503 / 500（`code: "lora_load_failed"`） | 加载在服务端失败：读取文件或把适配器绑定到已加载模型时，为适配器因子分配的主机或设备内存耗尽返回 503；绑定时发生其他未预料的失败（例如加载期间模型被卸载）返回 500。消息只说明这一点，不含异常内容或服务器路径；完整异常只写入服务端日志。不会注册任何适配器。 |
| 400（`code: "lora_not_applicable"`） | 适配器可以加载，但已加载模型无法应用其全部模块，包括模型中不存在的目标（无论其层号是多少）；消息相同，并附带 `unsupported_modules`（层号合并，例如 `blk.{0-27}.attn_output.weight`；层号大到无法合并的名称按原样列出）。不会注册任何适配器。 |
| 400（`param: "name"` / `"scale"`） | 名称无效，或 scale 不是有限数值 |
| 409（`code: "lora_limit_reached"`） | 已加载 32 个适配器。请先卸载一个；重新加载已加载的名称始终允许。 |
| 404（`code: "lora_not_found"`） | `DELETE` 的名称未加载 |

对话或 responses 请求若指定了无法使用的适配器，会得到相同格式、`param: "lora"` 的错误：未加载的名称为
`code: "lora_not_found"`，否则为 `"lora_not_applicable"` 并附带 `unsupported_modules`。它在任何输出之前
返回，`"stream": true` 也是如此。

这些路由和服务其他部分一样没有身份验证。LoRA 目录应只允许运维者写入：检查会跟随链接，但无法发现
在检查与读取之间被替换的链接，也无法发现硬链接。嵌入服务（`--embeddings`）拒绝 `--loras-dir`，
并以其嵌入模式的 400 应答 `POST /v1/loras`。

### 工具型接口

```bash
# 已加载模型的引擎实时负载：正在处理、等待批处理槽位与已完成的请求数
curl http://localhost:5000/api/queue/status

# 旧 Ollama 协议版本（硬编码为 0.1.0，并非 TensorSharp Release 版本）
curl http://localhost:5000/api/version

# 承载模型 + 可用后端 + 默认设置
curl http://localhost:5000/api/models
```

`/api/models` 返回唯一承载的 GGUF（如有投影器一并返回），加载后的后端名、可用后端列表、解析出的架构、实际生效的上下文窗口（`contextTokens`，模型文件自身的窗口见 `modelContextTokens`）、是否已加载视觉编码器（`visionReady`）、配置好的默认 `max_tokens`、[技能](#技能apiskills)一节介绍的 `skills` 块、`speechOutput`（`available`、`voices`、`reason`、`cloning`：`/api/chat` 能否给出语音回复，以及模型能否用录音制作音色，见[语音回复](#语音回复speech)），以及 `spokenTurns`（不带文字发送的录音是否就是用户说的话，由模型直接回答；否则它是一个文件，由客户端用文字提问）。当承载模型会生成视频时，它还会返回一个 `video` 对象 —— `family`（`"ltx-2.5"`、`"minimax-h3"`、`"wan"`）、`supportsAudio`、`supportsImageConditioning`、`supportsEndImageConditioning`、`supportsKeyframeConditioning`、`defaultPreviewFrames`、`supportsReferenceConditioning`、`maxReferenceImages` —— 其他模型下该字段为 `null`。客户端正是靠这一块判断该不该提供首帧、尾帧或最多 N 个参考，而不必去匹配架构字符串：同样三张图片，在 MiniMax-H3 的 Ref2VA 检查点上是三个参考，在 FL2VA 上则是一个非法请求。同样，当承载模型生成图片时还会返回一个 `image` 对象 —— `family`（`"qwen_image"`、`"minimax-h3-image"`）、`supportsEdit`、`supportsMask`，以及 `minimumArea`（模型按训练方式出图的最小面积，没有则为 0；MiniMax-H3-Image 为 4,194,304）—— 其他模型下为 `null`；Web UI 与 TensorAgent 的页面据此识别图像模型。`/api/tags`、`/v1/models`、`/api/show` 中的模型条目始终汇报通过 `--model` 实际启动的文件。如果某个 CUDA 后端没有出现在 `supportedBackends` 中，说明服务启动时未检测到可用的 NVIDIA 驱动/设备或 GGML CUDA 初始化路径；Direct `cuda` 后端在实际推理时仍需要能找到 cuBLAS。如果 `ggml_vulkan` 缺失，说明原生 GGML 桥接库未启用 Vulkan 构建，或未找到支持 Vulkan 1.3 的设备/驱动。如果 `mlx` 缺失，说明主机未检测到可用的 Apple Silicon MLX 运行时。

---

## 3. 兼容 Anthropic 的 API（`/v1/messages`）

`POST /v1/messages` 接受 Anthropic Messages API 的请求，返回其 `message` 对象；`"stream": true` 时返回其事件流，
因此官方 `anthropic` SDK 及基于它的工具可以直接使用托管模型。`POST /v1/messages/count_tokens` 统计请求的输入
token 数。服务端不校验 API key（SDK 需要一个值，传任意字符串即可）；`anthropic-version` / `anthropic-beta` 头可带可不带。

```bash
curl http://localhost:5000/v1/messages \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Qwen3VL-8B-Instruct-Q4_K_M",
    "max_tokens": 256,
    "system": "You are a helpful assistant.",
    "messages": [{"role": "user", "content": "17 * 23 等于多少？只回答数字。"}]
  }'
```

响应：

```json
{
  "id": "msg_01...",
  "type": "message",
  "role": "assistant",
  "model": "Qwen3VL-8B-Instruct-Q4_K_M",
  "content": [{"type": "text", "text": "391"}],
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {"input_tokens": 31, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 4}
}
```

### 请求字段

| 字段 | 处理方式 |
|---|---|
| `model` | 必须指向托管模型（与 OpenAI 路由一致）：其文件名，带或不带 `.gguf`。其他名称返回 404 `not_found_error`。回复回显请求中的名称。 |
| `max_tokens` | 输出上限（不小于 1 的整数）；缺省时由 `--max-tokens` 补上，服务端固定上限时以其为上限。 |
| `system` | 字符串或 `text` 块数组，渲染为系统消息。 |
| `messages` | `user` / `assistant` 轮次。字符串或内容块：`text`；`base64` 来源的 `image`；`text` / `content` 来源或 base64 PDF 的 `document`（抽取 PDF 文本，最多 1,000 页），放在其 `title` 与 `context` 之后；`search_result`；`tool_use`（assistant）；`tool_result`（user；字符串或块，可含图片；`is_error` 结果读作 "Error: ..."）；`thinking`（assistant，发回时作为该轮的推理）。`redacted_thinking`、Anthropic 服务端工具块，以及 `url` / `file` 来源本地模型无法读取，会被跳过并在服务端日志中记录警告。 |
| `cache_control` | 任意块上的提示缓存断点，与 OpenAI 路由相同。无论是否标记，前缀复用都会自动进行。 |
| `tools` | 自定义工具：`name`、`description`、`input_schema`。Anthropic 定义的工具（`web_search_…`、`bash_…`、`text_editor_…`、`computer_…`、`code_execution_…` 等）无法在本地模型上运行，会被略去（记录日志）。 |
| `tool_choice` | `{"type": "auto" \| "any" \| "tool" \| "none"}`，`tool` 需带 `name`，另有 `disable_parallel_tool_use`。校验与执行方式同 OpenAI 路由的 `tool_choice` 和 `parallel_tool_calls`：DeepSeek V4.1、MiniMax-M3、LFM3 和使用 Qwen4 模板的模型在解码时强制执行 `any` / `tool`；其他家族上 `any` / `tool` 只做校验、不强制（是否调用由模型决定）。`disable_parallel_tool_use` 在所有家族上最多返回第一个调用。 |
| `thinking` | `{"type": "enabled", "budget_tokens": n}` 或 `{"type": "adaptive"}` 开启推理；`{"type": "disabled"}` 或不带该字段则关闭。在流水线能限制推理预算的家族上，`budget_tokens` 为推理上限。不传它时推理最多使用 `max_tokens` 的四分之三，`budget_tokens` 只能把它调低（见[推理可以持续多久](#推理可以持续多久)）。 |
| `stop_sequences` | 结束回复的字符串；命中的那一个在 `stop_sequence` 中返回。 |
| `temperature`、`top_p`、`top_k` | 采样参数，与其他路由相同。也读取 TensorSharp 自己的字段（`min_p`、`repeat_penalty`、`presence_penalty`、`frequency_penalty`、`seed` 等）。 |
| `stream` | Anthropic 事件流（见下文）。 |
| `skills`、`skills_discovery`、`multi_agent`、`lora` | TensorSharp 扩展，与 `/v1/chat/completions` 相同。无论是否自带 `tools`，除非显式请求，否则不会得到服务端的任何工具（见[自带工具的智能体客户端](#自带工具的智能体客户端picodexopencode)）。 |
| `mcp_servers` | 请求想要其工具的本服务 MCP 服务器名称，与 `/v1/chat/completions` 相同：请求只得到所列服务器的工具。Anthropic 的服务器对象（`{"type": "url", ...}`）被忽略。 |
| `metadata`、`service_tier`、`container` 等 | 忽略。 |

不支持：以最后一条 assistant 消息作预填充（聊天模板会闭合其渲染的每个 assistant 轮次，模型会另起一条回复；因此返回
400，而不是回答另一个问题——空的最后一条 assistant 消息会被丢弃）、结构化 `output_format`，以及 Batches、Files、
Skills（Anthropic 的）和 Admin API。

### 回复

`content` 依次为 `thinking` 块（开启思考时）、`text`，以及每个调用一个 `tool_use` 块（`id` 为 `toolu_...`、`name`、
`input`）。没有内容的回复也带一个空的 `text` 块。`stop_reason` 为 `end_turn`、`tool_use`、`max_tokens`（输出上限、
用尽的思考预算或重复保护结束了回复）或 `stop_sequence`。`usage` 中 `input_tokens` 是实际计算的提示 token 数，
`cache_read_input_tokens` 是从前缀缓存复用的部分（两者之和为整个提示）；`cache_creation_input_tokens` 恒为 0。
`thinking` 块的 `signature` 是其文本的哈希：发回时该块作为那一轮的推理读取，不校验签名。

### 流式输出

```bash
curl -N http://localhost:5000/v1/messages \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model": "Qwen3VL-8B-Instruct-Q4_K_M", "max_tokens": 256, "stream": true,
       "messages": [{"role": "user", "content": "Say hi."}]}'
```

事件依次为 `message_start`、`content_block_start`、若干 `content_block_delta`（`text_delta`）、`content_block_stop`、
带 `stop_reason` 与 `usage` 的 `message_delta`，最后是 `message_stop`（完整示例见[英文版](API_EXAMPLES.md#streaming)）。
推理以 `thinking` 块流出（`thinking_delta` 事件，在 `content_block_stop` 之前有一个 `signature_delta`）；每个工具调用是
一个 `tool_use` 块：模型一写出调用名，块就开始（`content_block_start` 带工具的 `name` 与 `id`），调用完整后
其完整 `input` 以一个 `input_json_delta` 送达。在调用名之后被截断的调用是一个没有 input 的块，消息的 `stop_reason`
此时为 `max_tokens` 而不是 `tool_use`。`ping` 事件让空闲的流保持连接。`message_start` 在第一段
输出就绪时才发送，因此超出上下文的提示仍返回 HTTP 400；此后发生的失败以 `event: error`
（`{"type": "error", "error": {"type": "api_error", ...}}`）结束流。

### 工具调用

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:5000", api_key="not-needed")
tools = [{"name": "get_weather", "description": "Get the current weather for a city.",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
messages = [{"role": "user", "content": "巴黎天气怎么样？"}]

reply = client.messages.create(model="Qwen3VL-8B-Instruct-Q4_K_M", max_tokens=512, tools=tools, messages=messages)
while reply.stop_reason == "tool_use":
    messages.append({"role": "assistant", "content": reply.content})
    messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": block.id, "content": "晴，22 摄氏度"}   # 在这里执行工具
        for block in reply.content if block.type == "tool_use"]})
    reply = client.messages.create(model="Qwen3VL-8B-Instruct-Q4_K_M", max_tokens=512, tools=tools, messages=messages)
print(reply.content[0].text)
```

### 思考

```python
reply = client.messages.create(
    model="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002", max_tokens=4096,
    thinking={"type": "enabled", "budget_tokens": 2048},
    messages=[{"role": "user", "content": "17 * 23 等于多少？"}])
print(reply.content[0].thinking)   # 推理
print(reply.content[1].text)       # 答案
```

### 统计 token 与列出模型

```bash
curl http://localhost:5000/v1/messages/count_tokens \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model": "Qwen3VL-8B-Instruct-Q4_K_M", "messages": [{"role": "user", "content": "Hello"}]}'
# {"input_tokens": 9}

curl http://localhost:5000/v1/models -H "anthropic-version: 2023-06-01"
# {"data": [{"type": "model", "id": "Qwen3VL-8B-Instruct-Q4_K_M", "display_name": "...", "created_at": "..."}],
#  "has_more": false, "first_id": "...", "last_id": "..."}
```

`count_tokens` 用托管模型的聊天模板渲染请求（system、messages、tools、thinking）并计数。它统计的是客户端发送的内容：
这也是 `/v1/messages` 渲染的内容，除非请求要求服务端自己的工具（`skills`、`skills_discovery`、`multi_agent`、`mcp_servers`）：这些工具的声明与说明不计入。请求带
`anthropic-version` 头时（Anthropic SDK 总会发送），`GET /v1/models` 与 `GET /v1/models/{id}` 按 Anthropic 的形状回答，
否则按 OpenAI 的形状；`created_at` 是模型文件的修改时间。

### 错误

错误使用 Anthropic 的信封与状态码：400 `invalid_request_error`（请求格式错误、提示超出上下文、不支持的预填充）、
404 `not_found_error`（其他模型）、413 `request_too_large`、429 `rate_limit_error`、503 `overloaded_error`、
500 `api_error`。

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: Input should be greater than or equal to 1."}}
```

### 自带模型名的客户端

使用 Anthropic 模型名的智能体客户端需要指向托管 id。以 Claude Code 为例：`ANTHROPIC_BASE_URL=http://localhost:5000`、
任意 `ANTHROPIC_API_KEY`，并把 `ANTHROPIC_MODEL`、`ANTHROPIC_DEFAULT_SONNET_MODEL`、`ANTHROPIC_DEFAULT_OPUS_MODEL` 与
`ANTHROPIC_DEFAULT_HAIKU_MODEL` 都设为托管 id。这类客户端的系统提示与工具列表长达数万 token，托管模型需要相应的上下文
窗口；客户端自身的服务端工具（网页搜索等）不可用。

`eng/api-compat-e2e.py` 通过官方 SDK 对运行中的服务验证这些路由以及 OpenAI 路由，其中包括一个仿照此类客户端构造的请求
（beta 头、`metadata`、带缓存标记的 system 与工具结果块、服务端工具与自定义工具混用）。

---

## 4. Web UI SSE（`/api/chat`）

这是内置聊天界面使用的协议，单独列在这里方便外部 Web UI 接入同一接口。每个事
件都是一个 JSON 对象，通过单条 `data: ...` SSE 帧下发。

当承载模型是 DiffusionGemma 时，该端点会使用整条消息替换帧展示实时去噪预览。
Ollama/OpenAI 兼容端点保持 append-oriented 响应形状，只接收最终文本。

### 聊天会话

Web UI 流程是按会话隔离的：每个浏览器 Tab 在加载时会创建自己的会话，并在每次
`/api/chat` 请求中携带该 `sessionId`，因此每个 Tab 都拥有独立的跟踪对话历史。
请求 KV 块与前缀复用由推理引擎管理。Ollama 与 OpenAI 兼容接口共享服务内置的兼
容历史。

```bash
# 创建一个新的会话（返回 id；只有 Web UI 流程需要该步骤）
curl -X POST http://localhost:5000/api/sessions
# {"sessionId":"a3b1c2..."}

# 销毁会话并清除其跟踪历史。引擎请求 KV 块会独立释放。
# 默认会话（__default__）不可删除；当 id 不存在时返回 404。
curl -X DELETE http://localhost:5000/api/sessions/a3b1c2...
```

在多次 `/api/chat` 请求中复用同一个 `sessionId` 会保留跟踪历史，并让引擎在下一
轮复用匹配的 prompt 前缀块（终态 SSE 帧的 `kvReusedTokens` /
`kvReusePercent` 字段会指出复用了多少）。省略 `sessionId` 或传入 `null` 可使用共
享的 `__default__` Web UI 会话；传入 `newChat: true` 会在下一轮前清除跟踪历史，
无需销毁会话。

### 调整正在生成的回答

模型推理或回答时，浏览器输入框仍可使用。发送新指令会中断当前回复，并结合部分回答和新消息继续；**停止** 可单独中止，不发送新指令。

自定义独立 Web UI 客户端应在新的 `/api/chat` 请求中传入同一独立 `sessionId`、`replaceActive: true`，以及包含最新用户指令的 `messages`；同时保留希望后续生成使用的部分 assistant 内容。服务会取消前一轮及已排队的替换请求，等待生成、对话记录和工具清理完成后才准备新提示。在共享默认会话使用 `replaceActive` 会返回 HTTP 400，需先通过 `POST /api/sessions` 获取独立会话 ID。

TensorAgent 的回环端点使用 `steer: true`，要求最后一条消息为用户消息，并在前一轮结束后重建已接受的对话历史。它可能在生成帧之前发出 `steeringMessages`，包含规范消息列表。这个应用专用字段与独立服务的 `replaceActive` 契约不同；OpenAI / Ollama 接口没有等价的调整标记。

### 流式聊天

```bash
curl -N -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hi"}],
    "maxTokens": 50,
    "sessionId": null,
    "newChat": false,
    "think": false,
    "tools": []
  }'
```

事件字段：

| 事件字段 | 触发时机 | 含义 |
|---|---|---|
| `token` | 每个生成的 token（启用 `think` / `tools` 时为解析后的内容片段） | 流式正文 |
| `replace`、`diffusionStep`、`diffusionTotal`、`preview` | 每个 DiffusionGemma 去噪预览与最终替换 | 替换整条 assistant 消息，而不是追加 token |
| 单独的 `replace` | 已作为答案流式发送的文本被证实是推理时（Nemotron-H Reasoning-128K 在关闭思考的 prompt 已关闭推理块后，又自己写出 `</think>`） | 本轮到目前为止的完整答案，包含所有工具轮次；它跟在携带这段推理的 `thinking` 帧之后，之后的 `token` 帧在其后追加 |
| `thinking` | 解析到的思维链片段（仅当模型输出含思维链时） | 流式思维链 |
| `knowledgeSources` | 选择知识库的请求完成引用规范化后 | 最终回答实际引用来源的权威身份与位置对象 |
| `replace`，随后 `knowledgeCitationRepairs` | 选择知识库的回答需要受支持的本地引用修复时 | 替换完整回答并报告修复次数，不限于 DiffusionGemma |
| `tool_calls` | 模型输出调用者定义的工具调用 | `{name, arguments}` 数组；内置技能/代码调用改由服务端进程内执行 |
| `tool_progress`、`tool`、`text`、`seconds`、`detail`、`agents` | 进程内技能/代码/子智能体调用正在写出或运行时 | 短暂的实时活动：阶段为 `writing`、`running` 或 `finished`；内置 Web UI 只保留有界的当前尾部，并在 `finished` 时清除。`wait_agent` 处于 `running` 时，`agents` 是本请求中所有子智能体的快照（`agent_id`、`parent_id`、`task`、`agent_type`、`status`、`tool`、`tool_status`、`detail`、`result`、`error`），其他情况下为 `null` |
| `skill_step`、`agent_id`、`skill`、`detail`、`ok`、`round`、`files` | 每次进程内技能、代码或子智能体工具调用完成后 | 工具、目标与结果的完成元数据；`agent_id` 指明发起调用的智能体（主对话为 `/root`）；生成的制品以可选的 `{name, bytes, url}` 条目出现在 `files` 中 |
| `artifact_verified`、`files` | 路由式交付工作流（例如 PowerPoint 请求）证明其产出时，仅一次 | 通过宿主结构校验的那一个交付物，以单个 `{name, bytes, url}` 条目给出；这类请求的 `skill_step.files` 保持为空，临时文件因此永远不会被提供下载 |
| `audio`、`sampleRate` | 语音回复（`speech`，见下文），在语音生成时夹在该轮其他帧之间（工具运行期间也一样） | base64 编码的 PCM16 小端单声道音频，每帧 80 ms 语音（结尾为编解码器的尾音），采样率为 `sampleRate` Hz |
| `notice`、`code`、`detail` | 语音轮次的语音中断或其音频无法写入时，于 `done` 之前发送 | `code` 为 `speech_failed`：语音中断（`detail` 为原因；文本轮次完整，已说出的部分保留）；为 `speech_not_saved`：没有生成 WAV，因此没有 `audioUrl`。`notice` 是英文说明句 |
| `done`、`tokenCount`、`elapsed`、`tokPerSec`、`aborted`、`truncated`、`error`、`sessionId`、`promptTokens`、`kvReusedTokens`、`kvReusePercent` | 末尾帧 | 终态汇总：`tokenCount` 计入本轮生成的全部 token（推理、工具调用与回答，跨所有轮次），`elapsed` 是本轮的墙钟秒数（含工具运行时间），`tokPerSec` 是解码速度；`truncated` 为 true 表示回答因 max-tokens 预算用尽而中断（用户中止用 `aborted` 表示） |

末尾帧示例：

```
data: {"done":true,"tokenCount":187,"elapsed":2.143,"tokPerSec":87.23,"aborted":false,"truncated":false,"error":null,"sessionId":"a3b...","promptTokens":512,"kvReusedTokens":420,"kvReusePercent":82.0}
```

技能步骤帧示例：

```
data: {"skill_step":"skills_read","agent_id":"/root","skill":"pdf","detail":"references/forms.md","ok":true}
```

代码进度与制品帧示例：

```
data: {"tool_progress":"writing","tool":"shell","text":"{\"command\":\"python","seconds":0,"detail":null,"agents":null}
data: {"tool_progress":"running","tool":"shell","text":"writing report.xlsx\n","seconds":2.1,"detail":"python · 1.8 KB code","agents":null}
data: {"tool_progress":"finished","tool":"shell","text":"","seconds":2.4,"detail":null,"agents":null}
data: {"skill_step":"shell","agent_id":"/root","skill":null,"detail":null,"ok":true,"round":2,"files":[{"name":"report.xlsx","bytes":18432,"url":"/api/code/artifacts/7f2.../report.xlsx"}]}
```

`wait_agent` 运行期间的子智能体快照示例：

```
data: {"tool_progress":"running","tool":"wait_agent","text":"","seconds":3,"detail":null,"agents":[{"agent_id":"/root/api_review","parent_id":"/root","task":"Review the API layer for migration risks...","agent_type":"reviewer","status":"running","tool":"read_file","tool_status":"completed","detail":"src/api.cs","result":null,"error":null}]}
```

工具轮次的文本被证实是推理后的收回示例（前一轮的开场白保留，推理移入推理框）：

```
data: {"thinking":"Okay, the user wants to know how many lines are in notes.txt. ..."}
data: {"replace":"To determine the number of lines, I will read the file.\n\n"}
data: {"token":"The file has 7 lines."}
```

DiffusionGemma 预览帧示例：

```
data: {"replace":"A refined draft of the whole answer","diffusionStep":12,"diffusionTotal":48,"preview":true}
```

`kvReusedTokens` / `kvReusePercent` 与 Ollama 的 `prompt_cache_hit_*` 以及
OpenAI 的 `usage.prompt_tokens_details.cached_tokens` 含义一致 —— 都表示有多
少 prompt token 复用了已缓存的 KV 状态（对应会话的上一轮，或多个会话共享的
system/工具前缀）。

<a id="语音回复speechlfm3-omni"></a>
### 语音回复（`speech`）

能说话的模型（加载了 mmproj 的 LFM3-Omni，语音解码器就在 mmproj 中；或带有 talker 的 Sophon-Realtime）可以一边写回复
一边把它说出来。
`/api/models` 会报告当前加载的模型是否支持：

```json
"speechOutput": { "available": true, "voices": ["female", "male"], "reason": null, "cloning": null }
```

`voices` 中第一个是默认声音（Sophon-Realtime-4B-Flash 为 `chelsie`、`brand`，v2 为 `chelsie`）；`available` 为 false 时 `reason` 说明原因（模型没有语音输出，
或未加载其语音解码器）。模型不能[用录音制作音色](#用录音制作音色v1audiovoices)时，`cloning` 为 `null`。Sophon-Realtime v2 可以；下面是已有一个
这样的音色时的内容，`voices` 把它列在模型自己的声音之后：

```json
"speechOutput": { "available": true, "voices": ["chelsie", "Anna"], "reason": null,
                  "cloning": { "leastSeconds": 3, "mostSeconds": 12, "voices": ["Anna"] } }
```

`leastSeconds` 与 `mostSeconds` 是制作音色所用录音的长度。

用 `speech` 请求语音回复：`true`（默认声音），或 `{"voice": "...", "language": "..."}`
（两者均可省略；`language` 是语音的语言代码，如 `en`、`zh`、`fr`；省略时取用户最后一条消息按文字判断出的语言，拉丁字母
即英语；在 Sophon-Realtime 上它也决定模型自带提示的语言，而且给出它之后，不再像不给时那样告诉模型用户换了语言）。语音轮次就是该请求的文本轮次：不带 `speech` 时同一请求运行的一切（`think` 推理、`skills` 与技能目录、主机的
代码工具、`tools`、知识库、子代理以及工具循环的每一轮），它都照常运行，帧也相同；模型的 TTS 逐句（Sophon-Realtime 为逐词）说出每一轮边写边出的回答
文本（工具调用之前的文字在调用开始时说出）。推理、工具调用与工具结果从不朗读，代码块、表格行、表情符号、markdown 标记、
主机写在回答中的说明（`_(...)_`）以及 40 个字符及以上的行内代码也不朗读；URL 读作其主机名，三段及以上的路径读作最后一段。
每个语音轮次（任何语言）都这样由文本说出，因此其提示就是文本轮次的提示（系统提示中没有语音说明），在对话中切换语音开关
仍能复用已缓存的前缀。

```bash
curl -N -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "sessionId": "a3b1c2...",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "speech": {"voice": "female"}
  }'
```

回答通过普通的 `token` 帧到达（`thinking`、`tool_progress`、`skill_step` 帧与文本轮次相同），语音通过夹在其间的
`audio` 帧到达；`done` 帧额外带有 `audioId`、`audioUrl`（整个轮次的语音写成 `/uploads/` 下的 24 kHz 单声道 16 位
WAV，按说出的时间命名）和 `audioSeconds`：

```
data: {"token":"The capital "}
data: {"audio":"AAAAQADA/38...","sampleRate":24000}
data: {"token":"of France is Paris."}
data: {"audio":"...","sampleRate":24000}
data: {"done":true,"tokenCount":41,"elapsed":2.9,"tokPerSec":19.3,"aborted":false,"truncated":false,"error":null,"sessionId":"a3b...","promptTokens":44,"kvReusedTokens":0,"kvReusePercent":0.0,"audioId":"audio_5f0c...","audioUrl":"/uploads/speech-20261119-101500-5f0c1a2b3c4d4e5f8a9b0c1d2e3f4a5b.wav","audioSeconds":3.36}
```

语音失败时文本轮次照常完成，并在 `done` 之前用一个 `notice` 帧说明（`code` 为 `speech_failed`，`detail` 为原因）。
不能说话的模型会以 HTTP 400 拒绝 `speech` 并给出原因（`{"code": "speech_unavailable", "error": "..."}`）；
模型没有的声音、以及既不是 `true` 也不是只含 `voice` / `language` 的对象的 `speech`，同样被拒绝。
被停止的回复（点击停止，或被新的提示取代，工具轮中也一样）会停止其语音，不会写入 WAV，也没有 `audioId`。

请把回复连同其 `audioId` 保留在历史中（以及 `audioUrl`，内置页面用它显示播放器和下载链接）：在 assistant 消息上
发回 `{"role": "assistant", "content": "<转写>", "audioId": "audio_5f0c..."}`，该轮按其文字渲染，会话会像文本轮次一样把它与
生成的 token 对应起来（包括工具轮），因此下一轮（无论是否语音）都能跨越它复用缓存的提示。语音轮次在内存中保留一小时，且只对
生成它的那次模型加载有效；未知的 id 同样按其文字渲染，服务日志会提示一次。

内置 Web UI 只在 `speechOutput.available` 时显示 **Speak replies** 开关（以及声音选择）；它会在 `audio` 帧到达时
立即播放，回复完成后在气泡中留下 `<audio>` 播放器和 **Download audio** 链接。TensorAgent 的聊天界面同样如此，
其 **保存音频** 通过应用的保存对话框完成。

`cloning` 不为 `null` 时，两个页面的 **Speak replies** 旁边都有按钮 **＋ My voice**（TensorAgent 的中文界面为 **＋ 我的声音**）。它打开对话框
**Voices from recordings**（中文为 **从录音制作声音**）：在那里录音（最长 12 秒）或选择文件，起一个名称，并确认这是你自己的声音，或者说话人
允许你使用它。也可以在这个对话框里删除音色。录音时，正在朗读的回复会停止，以免被录进去。浏览器只允许 `localhost` 或 HTTPS 上的页面使用
麦克风；选择文件则没有这个限制。

### 语音通话

[与聊天中智能体的通话](../docs/voice_calls_zh-cn.md)由页面来完成，用到四个路由：语音是一段
[`/v1/realtime`](#实时语音对话v1realtime) 实时对话，智能体的工作走 `/api/chat`，另外两个见下文。内置页面的实现在
[`voice.js`](../TensorSharp.Chat/WebUi/voice.js)。

`/api/models` 说明当前模型能否通话，以及通话时能否让智能体工作：

```json
"calls": { "available": true, "agent": true, "reason": null }
```

**`POST /api/voice/call`** 说明如何在一个聊天里进行通话。请求体是该聊天的选择（与 `/api/chat` 的字段相同），以及语音应当知道的用户情况，每个字段都可以省略：

```bash
curl -X POST http://localhost:5000/api/voice/call \
  -H "Content-Type: application/json" \
  -d '{"mcp_servers": ["playwright"], "voice": "chelsie", "now": "2027-01-04T09:30:00-08:00", "language": "zh-CN"}'
```

| 字段 | |
|---|---|
| `skills`、`skills_discovery`、`mcp_servers` | 智能体在这个聊天里有什么可用：语音由此知道能让它做什么 |
| `voice` | 模型的一个音色 |
| `now` | 用户的时钟显示的时间；省略时用服务端的时间 |
| `language` | 页面的语言。语音用它听到的语言回答；这个字段用于看不出语言的内容，例如一个网址 |
| `messages` | 聊天到目前为止的消息，格式与 `/api/chat` 相同：`role`、`content`，通话添加的消息还有 `call`（见下文） |

回答中有页面需要的一切：

```json
{
  "url": "/v1/realtime",
  "session": { "type": "realtime", "audio": { "input": { "transcription": {} }, "output": { "language": "auto", "voice": "chelsie" } },
               "instructions": "...", "reasoning": { "instructions": "..." }, "tools": [ "... ask_agent, check_agent, stop_agent ..." ] },
  "items": [ { "type": "message", "role": "user", "content": [ { "type": "input_text", "text": "(What was said in this chat so far:)\n..." } ] } ],
  "agent": { "started": "...", "added": "...", "addition": "...", "working": "...", "idle": "...", "stopped": "...", "finished": "...", "cut": "...", "failed": "..." },
  "sees": true
}
```

- 以 WebSocket 打开 `url`，在第一个 `session.update` 中发送 `session`，再用 `conversation.item.create` 逐个加入 `items`。它们以记录的形式告诉语音这个聊天里
  说过什么（最后约 3000 个字母，一个汉字算三个）。如果把聊天的消息当作它自己的话，它会从中学到只说“已经做好了”，却不让任何人去做。
- 模型调用 `ask_agent` 时，用 `agent.started` 作答，并以用户的名义把请求发给 `/api/chat`，该消息带 `"call": "task"`。通话中说过的话带
  `"call": "said"`：智能体会把它们当作对话的记录，而不是自己说过的话。
- 智能体工作期间，用 `agent.working` 回答 `check_agent`。`{done}` 是它已经做过的事，即它那一轮的各个 `skill_step` 帧，例如
  `write file: count.py; shell: python count.py`，还没有时写 `nothing yet`。`{now}` 是它正在做什么：正在运行某个工具、已经运行了多久（`tool_progress` 的
  `running` 帧），正在准备尚未开始的下一步（`writing`），正在思考、没有任何东西在运行，或者正在写回答。不要把智能体的 `thinking` 交给语音：
  那样语音会把智能体打算做的事说成已经做好了。`/voice.js` 中的 `TensorSharpVoice.progress()` 可以从这些帧得到这两项。
- 那一轮结束后，把智能体的回答交给语音：自己构造一个 `check_agent` 的 `function_call` 条目，再发送带 `agent.finished` 的 `function_call_output`，
  然后发送 `response.create`。如果那一轮的 `done` 帧带有 `"truncated": true`，说明回答在事情做完之前就到了长度上限，这时改用 `agent.cut`；出错时用
  `agent.failed`。花括号中的词（例如 `{answer}`）由你填入。
- 如果模型在语音对话中不调用函数，`agent` 为 `null`，会话中也就没有指令和函数。`sees` 说明它是否接受图片。
- 不能通话的模型返回 HTTP 409，原因在 `error` 中。

**`POST /api/chat/add`** 向正在进行的一轮补充内容，而不重新开始：

```bash
curl -X POST http://localhost:5000/api/chat/add \
  -H "Content-Type: application/json" \
  -d '{"sessionId": "a3b1c2...", "text": "再加两瓶酱油。"}'
```

智能体在两步工作之间读到它，读到后返回 `{"read": true}`；如果这一轮在读到之前就结束了，或者没有正在进行的一轮，返回 `{"read": false}`，这时把它作为下一条消息发送。
`sessionId` 不对应任何聊天时返回 HTTP 404。

一步可能要几分钟，浏览器不会等这么久。在请求中带上你自己的 `id`（每条补充各不相同），20 秒后仍未读到、这一轮也没有结束时返回 `{"read": null}`：再发送同一个请求即可。
`id` 相同就是同一条补充，智能体只读一次，所以连接中断后也可以重新发送。

### 文件上传（`/api/upload`）—— 图像、视频、音频、文本、PDF

```bash
# 上传文件（multipart 表单；使用表单中的第一个文件）
curl -X POST http://localhost:5000/api/upload -F "file=@report.pdf"
```

每个响应都携带 `ok, file, url, mediaType, fileName`；媒体类型按文件扩展名分类
（image / video / audio / pdf / text）。客户端随后在下一次 `/api/chat` 请求中
引用服务端返回的 `file` 文件名 —— 图像通过 `imagePaths`，视频通过 `isVideo: true` +
`imagePaths` 中抽取出的帧 + `videoFilePaths` 中的视频文件本身（自行读取视频的模型族 LFM3-Omni
会对其抽帧并听取音轨，其他模型族使用抽出的帧），音频通过 `audioPaths`，文本内容则把返回的
`textContent` 内联进消息。

**PDF 文档**采用两段式处理：

- **原生数字 PDF**（含可选中的文本层）：文本被抽取后放入 `textContent` 返回，
  并携带 `renderedAsImages: false`、`pageCount`、`extractedPageCount`。提取的
  文本会完整返回；最终渲染的提示词会根据已加载模型的实际上下文窗口进行检查。
  提取文本的 `truncated` 始终为 `false`。旧版截断/计数字段仍以可空兼容字段
  保留；上传阶段不再仅为填充这些字段而分词。按内置 UI 的方式把它内联到聊天消息中：

```bash
curl -N -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{
      "role": "user",
      "content": "[File: report.pdf]\n<textContent from the upload response>\n[End of file]\nPlease analyze the attached PDF document and summarize its content.",
      "textFilePaths": ["<上传响应中的 file>"]
    }],
    "maxTokens": 500
  }'
```

- **扫描版 / 纯图像 PDF**：如果加载了具备视觉能力的模型（存在 `--mmproj` 或模
  型内置视觉编码器），页面会被渲染为图像并按视频帧的形式返回
  （`renderedAsImages: true`、`frames[]`、`frameUrls[]`）；在下
  一次 `/api/chat` 请求中把 `frames` 文件名作为 `imagePaths` 传入。没有视觉模型
  时，响应会携带 `needsVision: true` 和一条 `warning`，提示需用具备视觉能力的
  模型重启服务。

设置 `TS_PDF_MAX_PAGES` 环境变量可限制读取的 PDF 页数（默认 `0` = 全部页面）。

上传文件存放在二进制文件旁的 `uploads/`（或 `TENSORSHARP_UPLOAD_DIR`）中。`--upload-max-mb`
限制每个客户端上传文件的大小（默认 500；超出返回 HTTP 413；`POST /api/upload` 的请求体上限跟随该值且不低于
500 MB，其他路由保持 500 MB 的请求体上限，因此 JSON 中的 base64 附件最多约 375 MB），`--upload-quota-mb` 限制整个目录
的总量（默认关闭；用尽时返回 HTTP 507），`--upload-ttl-hours` 删除超过该时长的文件（默认关闭）。
发给聊天端点的 base64 附件与 Jev 图像同样受这些限额约束。

### 技能（`/api/skills`）

管理 Agent Skills 注册表。同一份数据有两种形态：偏 OpenAI 风格的 `/v1/skills`
（列表 + 单个技能，只读），以及 Web UI 风格的 `/api/skills`（额外提供加载错误、
随附文件读取、重新扫描、上传与删除）。

```bash
# 服务端已注册的全部技能，外加那些“看起来像技能却加载失败”的目录，
# 以及当前是否接受上传。
curl http://localhost:5000/api/skills

# 单个技能，`instructions` 字段里是 SKILL.md 正文。
curl http://localhost:5000/api/skills/pdf

# 单个随附文件，以纯文本返回（嵌套路径整体绑定）。
curl http://localhost:5000/api/skills/pdf/files/references/forms.md

# 无需重启即可重新扫描配置的目录；返回与 /api/skills 相同的结构。
curl -X POST http://localhost:5000/api/skills/rescan

# OpenAI 风格的等价接口。
curl http://localhost:5000/v1/skills
curl http://localhost:5000/v1/skills/pdf
```

`/api/skills`：

```json
{
  "enabled": true,
  "installable": true,
  "allowScripts": false,
  "discovery": true,
  "roots": ["/srv/tensorsharp/skills", "/srv/repo/.agents/skills"],
  "skills": [
    {
      "id": "pdf",
      "object": "skill",
      "name": "pdf",
      "description": "Extract text and tables from PDF files, fill in PDF forms, and merge or split documents...",
      "license": "Apache-2.0",
      "compatibility": "Requires python3 with pypdf installed.",
      "files": [
        {"path": "scripts/extract_tables.py", "bytes": 4021, "kind": "script", "text": true},
        {"path": "references/forms.md", "bytes": 18233, "kind": "reference", "text": true}
      ],
      "bytes": 41288,
      "origin": "installed",
      "warnings": [],
      "modified": "2026-08-29T12:00:00Z"
    }
  ],
  "errors": [
    {"path": "/srv/skills/broken", "message": "SKILL.md is missing the required 'description' field"}
  ]
}
```

`/v1/skills` 把同样的对象包成 `{"object": "list", "data": [...]}`。`allowScripts` 表示
`skills_run` 是否可用（`--skills-allow-exec`），`discovery` 是服务端对 `skills_discovery`
的默认值，`roots` 按优先级列出扫描过的目录：首先是二进制文件旁的 `skills/`——上传的技能
安装在这里，它总是最先扫描，因此其中的技能会覆盖其他目录中的同名技能；然后是
`--skills-dir` 的值（或 `TS_SKILLS_DIR`），默认则是从服务端工作目录向上直到 Git 根目录的
每个已存在的 `.agents/skills`（由近及远）。`kind` 取值为
`script` / `reference` / `asset` / `manifest` / `other`；`origin` 为 `discovered`
表示它是扫描配置目录时发现的，为 `installed` 表示它位于二进制文件旁的 `skills/`（从这里
上传安装或直接放在那里）——只有后者可以被删除。`warnings` 里是那些“不完全合规但仍然加载成功”的问题（`name` 与目录名
不一致、description 超过 1024 字符上限等）。

安装与删除：

```bash
# 上传技能文件夹的 .zip（pdf/SKILL.md），或其内容的 .zip（SKILL.md 位于压缩包根目录）。
# overwrite 表示替换同名的已安装技能；不传时，重名会返回 409。
curl -X POST http://localhost:5000/api/skills \
  -F "file=@pdf.zip" \
  -F "overwrite=true"

# 返回：安装后的 SkillObject，与列表接口返回的结构完全一致。

# 删除一个已安装的技能。
curl -X DELETE http://localhost:5000/api/skills/pdf
# {"removed":true}
```

上传在任何文件落盘之前就会被校验：每个 ZIP 条目都要经过与模型文件读取相同的那道
路径关卡（因此 `../../authorized_keys` 会被拒绝而不是写出去），大小按解压后的字节流
统计而不是采信条目自称的长度；若压缩包内文件超过 4096 个、单个文件解压后超过 64 MB、
整包超过 256 MB，或整体膨胀超过 200 倍，都会被拒绝。包含多个技能目录的压缩包同样会被
拒绝，而不是从中悄悄挑一个装上。

错误遵循服务端统一约定：`/api/*` 返回 `{"error": "..."}`，`/v1/*` 返回
`{"error": {"message": "...", "type": "invalid_request_error"}}`。

`GET /api/models` 会报告以上功能是否可用：

```json
"skills": { "enabled": true, "installable": true, "allowScripts": false, "count": 7 }
```

服务端关闭了技能功能时该字段为 `null`，Web UI 据此决定是否显示技能控件。只有服务以
`--skills-allow-exec`（或 `TS_SKILLS_ALLOW_EXEC`）启动时，`allowScripts` 才为 `true`。

### Qwen-Image-2.1 文生图

用 `--config config/qwen-image-2.1.json` 启动 `TensorSharp.Server.Host`。下载、CLI 命令
与模型相关的默认值见 [Qwen-Image-2.1 指南](../docs/models/qwenimage21_zh-cn.md)。

```bash
curl --fail-with-body http://localhost:5000/api/image-generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cat beside a blue vase, soft daylight","width":2048,"height":2048,"steps":40,"cfg":1,"seed":42}'
```

响应包含 `ok`、`url`、`width`、`height` 与 `elapsedSeconds`。
`/api/image-generate/stream` 接受相同的 JSON，并通过 SSE 发送去噪进度
（`imageGenerate: true`）以及最终的 `done: true` 结果。需要以参考图为条件的编辑时，
使用下文的图像编辑路由。宽高须同时设置，且都取 32 的倍数。省略尺寸时，生成为原生
2048×2048，编辑则取与第一张参考图宽高比一致、面积大致相同的尺寸。
`targetArea: 1048576` 选择约 1K 的输出并自动选择宽高比；显式尺寸优先。服务启动时同时传入
`--width` 与 `--height`（32 的倍数）会替换这一默认值：所有既未发送 `width`/`height`、也未发送自己的
`targetArea` 的生成与编辑请求都改用该尺寸；只传其中一个则不影响图像尺寸。内置 Web UI 不发送
尺寸，因此这两个参数决定它生成图片的尺寸（它们同时也设置默认视频尺寸）。带 `keepSourceSize: true`
的编辑请求则返回第一张图的精确宽高，采样面积约为其自身面积（至少 1 百万像素、至多原本使用的面积），宽高比近似保持；Web UI 的每次
编辑都会发送它，因此对编辑结果再次编辑时尺寸保持不变。它不能与 `width`/`height` 同时使用，
`/api/image-generate` 也不接受它。编辑时每张参考图以约 1 百万像素（若输出面积更小，则以输出面积）
作为条件输入。

省略 `steps`/`cfg` 时使用 40 步 Euler 和 CFG 1，遵循已发布 2.1 模型的推荐，除非启动时的
LoRA 插件提供了自己的配方（见下文 [LoRA 插件](#qwen-image-21-lora-插件)）。CFG 1 每步
只需一次 Transformer 预测；`negativePrompt` 只在显式设置大于 1 的 CFG 时生效，此时还会
运行一次负向预测。需要更快的草图时，请求 1024×1024，或像官方 ComfyUI 工作流那样显式
选择 25 步；更少的步数可能改变质量。[模型指南](../docs/models/qwenimage21_zh-cn.md)
记录了官方调度器设置与来源链接，完整的验证记录见[英文版](../docs/models/qwenimage21.md)。

### 图像编辑（`/api/image-edit`，Qwen-Image-2.1）

当通过 `--model` 承载的是 Qwen-Image-2.1 DiT GGUF（架构 `qwen_image`）时，
图像 + 提示词的轮次走图像编辑端点，而不是 `/api/chat`：

```bash
# 一次性编辑（multipart）。steps=0 / cfg=0 表示自动（40 步 / CFG 1，或启动时
# LoRA 插件的配方）。
# 重复 image 部分即可传入多张参考图。
curl -X POST http://localhost:5000/api/image-edit \
  -F "image=@photo.png" \
  -F "prompt=Replace the background with a sunny beach" \
  -F "steps=0" -F "cfg=0" -F "seed=42"
```

响应：

```text
{"ok": true, "url": "/uploads/edit-<guid>.png", "width": ..., "height": ..., "elapsedSeconds": ...}
```

不显式指定 `width` / `height`（且服务端没有 `--width`/`--height` 默认值）时，输出保持第一张参考图的宽高比，面积约为 2048×2048 像素。

`seed`（默认 0）决定初始噪声。编辑的噪声还取决于传入的图片，因此用生成某张图时的种子和尺寸去编辑它，不会从这张图自己的噪声开始；相同的图片与设置仍得到相同的结果。以 `TS_QWEN21_EDIT_NOISE=seed` 启动的服务端只按种子为编辑取噪声，与 stable-diffusion.cpp 相同。

也接受 JSON body `{ "imagePaths": ["<file from /api/upload>"], "prompt": "...",
"steps": 0, "cfg": 0, "seed": 42 }`（`imagePaths` 按参考图顺序列出先前上传文件的服务端文件名；
旧的单个 `imagePath` 字段仍然可用；为兼容旧客户端也接受上传目录内的文件）。流式变体通过 SSE 发送进度事件与实时去噪预览：

```bash
curl -N -X POST http://localhost:5000/api/image-edit/stream \
  -H "Content-Type: application/json" \
  -d '{"imagePath": "<file from /api/upload>", "prompt": "Replace the background with a sunny beach", "seed": 42}'
```

每步事件形如
`{"imageEdit": true, "step": 2, "total": 40, "image": "data:image/png;base64,...", "width": ..., "height": ...}`
（`image` 预览快照只在节流后的步骤上出现，每次编辑最多 8 张），最后是一条
`{"done": true, "url": "/uploads/edit-<guid>.png", "width": ..., "height": ..., "elapsedSeconds": ...}`。
对不支持图像编辑的模型发起的请求返回 400。所有图像请求（生成与编辑，任何路由）在同一个队列中按到达顺序逐个执行；
排队期间客户端断开的请求会直接离开队列，不会执行。

### MiniMax-H3-Image 图像编辑

使用 `--config config/minimax-h3-image.json` 时，同样的路由用 MiniMax-H3-Image 编辑图像：最多 16 张参考图，
提示词按请求中的顺序（`imagePaths`，或 multipart 的各个 `image` 部分）称它们为 `<Picture 1>`、`<Picture 2>`……。
每张参考图如何被使用以及实测开销见 [MiniMax-H3-Image 指南](../docs/models/minimax-h3-image_zh-cn.md#图像编辑)。

```bash
curl -X POST http://localhost:5000/api/image-edit \
  -F "image=@cabin.png" -F "image=@mug.png" \
  -F "prompt=Put the black mug from <Picture 2> on the table in front of the cabin in <Picture 1>." \
  -F "width=2048" -F "height=2048" -F "seed=7"
```

- 与文生图相同，固定 6 步、引导系数 1：`cfg` 大于 1 与 `negativePrompt` 会被拒绝。
- 尺寸：`width`/`height`（32 的倍数，最多 2000 万像素），或 `keepSourceSize`（`<Picture 1>` 的精确尺寸），
  或按 `<Picture 1>` 的宽高比取 `targetArea` 面积（默认 2048×2048 的面积）。小于 2048×2048 的尺寸会像 MiniMax
  官方流程那样，先在同宽高比、2048×2048 面积的画布上采样，再缩放回请求的尺寸。
- `referenceFloor`（可选，256–1024）：图片在送入编码器之前，短边低于该值时才放大（不设置时为 MiniMax 自己的 1024）。更小的图片保持自身尺寸，最低到该值，带小参考图的编辑明显更快，但结果可能受影响；测试过的值是 512。`/api/models` 在 `image.referenceFloor` 中给出模型接受的范围（`{ "min": 256, "max": 1024 }`；不接受该字段的模型为 null，并以 400 拒绝）。见 [docs/models/minimax-h3-image_zh-cn.md](../docs/models/minimax-h3-image_zh-cn.md)。
- `reuseReferenceKv`（可选，近似，`true`/`false`）：图片的注意力键值只在第一步计算，之后每一步只计算提示词和新图片的行，每步耗时约与其行数成比例，但结果可能受影响。保存的键值每个参考图行约占 1.4 MB 设备内存；放不下时该请求不复用键值并记录原因。`/api/models` 在 `image.reuseReferenceKv` 中给出是否支持（已加载模型及其后端支持时为 true：单设备上的 ggml_cuda、ggml_metal 或 ggml_cpu）；其他情况以及 `/api/image-generate` 会以 400 拒绝该字段。见 [docs/models/minimax-h3-image_zh-cn.md](../docs/models/minimax-h3-image_zh-cn.md)。
- `reuseTextEncoderKv`（可选，近似，`true`/`false`）：服务端为最近的编辑保留文本编码器中图片各行的键值，给出相同图片（或相同的前几张图片）的编辑只计算其提示词的行。在 `ggml_metal` 上，凡是保留的行能得到与重新编码完全相同比特的地方，不设此字段也会复用（条件编码与输出图片逐字节相同）；设置该字段后，不满足这一条件的行也会复用。在 `ggml_cuda` 与 `ggml_cpu` 上没有逐比特相同的复用，只有带该字段的编辑才会复用（并保留自己的行）。保留的行位于主机内存（每个图片行 0.4 MB：三张图约 1.25 GiB；最多两次编辑、2 GiB）。`/api/models` 在 `image.reuseTextEncoderKv` 中给出是否支持（已加载模型及其后端支持时为 true：GGML 后端，不包括 `--backend cuda`）；其他情况以及 `/api/image-generate` 会以 400 拒绝该字段。见 [docs/models/minimax-h3-image_zh-cn.md](../docs/models/minimax-h3-image_zh-cn.md)。
- `seed` 按 MiniMax 的顺序从同一个 CPU torch 生成器依次抽取：每张参考图的 VAE 采样、目标图的噪声、每张参考图的噪声。
- 以下请求在任何计算之前即被拒绝并说明原因：超过 16 张参考图、参考图某边小于 32 像素（400），以及参考图使文本编码
  或去噪一步所需显存超过设备空闲显存的编辑（507，与设备容纳不下的任何请求相同；消息会给出行数并建议减少参考图数量或缩小参考图）。

遮罩把编辑限定在 `<Picture 1>` 的一个选区内，字段与 Qwen-Image 相同（来自 `/api/upload` 的 `maskPath`、`maskMode`
`grayscale`|`alpha`、`maskInvert`、`maskFeather`、`maskCrop`、`maskCropPadding`；multipart 路由上为 `mask` 文件）。
每个未选中的像素都原样返回 `<Picture 1>` 自己的字节，结果保持其尺寸；其他图片仍是参考图
（[原理](../docs/models/minimax-h3-image_zh-cn.md#遮罩编辑)）：

```bash
curl -N -X POST http://localhost:5000/api/image-edit/stream \
  -H 'Content-Type: application/json' \
  -d '{"imagePaths": ["<shop.png from /api/upload>", "<lamp.png from /api/upload>"],
       "maskPath": "<selection.png from /api/upload>", "maskFeather": 8, "keepSourceSize": true,
       "prompt": "Hang the brass lamp from <Picture 2> above the door of <Picture 1>, inside the selected area.", "seed": 42}'
```

对带 alpha 的图片，`"maskPreserveSourceAlpha": true` 精确保留其 alpha（重新着色而不改变轮廓），
`"maskForegroundMattePath": "<coverage.png from /api/upload>"` 让选区内的 alpha 取自一张与图片同尺寸的不透明灰度 PNG
（黑为透明、白为不透明）。二者都需要遮罩且互斥；matte 只有 JSON 字段，multipart 接受 `maskPreserveSourceAlpha`。
文件在完全透明像素下存储的 RGB 不会进入模型。Qwen-Image-2.1 的 VAE 是 RGBA，普通掩码编辑本身就会编辑 alpha
（[透明图片](../docs/models/qwenimage21_zh-cn.md#透明图片)）。

### OpenAI 图像路由（`/v1/images/generations`、`/v1/images/edits`）

当前加载的图像模型（MiniMax-H3-Image 或 Qwen-Image-2.1）也以 SGLang 提供的格式响应 OpenAI 图像路由，因此 MiniMax
官方的 `examples/t2i.py` 与 `examples/edit.py` 无需修改即可配合 `--url http://localhost:5000` 使用。

```bash
curl --fail-with-body http://localhost:5000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A red paper lantern in a snowy courtyard","size":"2048x2048","seed":7,"response_format":"b64_json"}'

curl --fail-with-body http://localhost:5000/v1/images/edits \
  -F "image=@reference1.png" -F "image=@reference2.png" \
  -F "prompt=Hang <Picture 2> on the wall behind the hosts of <Picture 1>." \
  -F "size=2048x2048" -F "seed=1234" -F "response_format=b64_json"
```

| 字段 | 含义 |
|---|---|
| `prompt` | 必填 |
| `size` | `宽x高`（32 的倍数）或 `auto`；省略时使用图像路由的自动尺寸 |
| `seed` | 整数；`n` 张中的第 *i* 张使用 `seed + i` |
| `n` | 1 到 10 张，逐张生成 |
| `response_format` | `url`（默认，一个 `/uploads/...` 链接）或 `b64_json` |
| `output_format` | 仅 `png` |
| `num_inference_steps`、`guidance_scale`、`negative_prompt` | 即图像路由的 `steps`、`cfg` 与 `negativePrompt`，由模型同样校验 |
| `image`（编辑，可重复；也接受 `image[]`） | 参考图，按 `<Picture n>` 顺序 |
| `mask`（编辑） | `<Picture 1>` 的一个遮罩文件，供支持遮罩的模型使用；按 OpenAI 的约定，透明像素被编辑（没有透明像素的遮罩按灰度读取：白色编辑、黑色保留） |

SGLang 客户端发送的其他字段（`model`、`generator_device`、`quality`、`user` 等）会被接受并忽略。返回
`{"created": ..., "data": [{"b64_json": "..."} | {"url": "..."}], "output_format": "png", "size": "WxH"}`；
错误使用 OpenAI 的格式（`{"error": {"message": ..., "type": "invalid_request_error"}}`）。

### Qwen-Image-2.1 LoRA 插件

LoRA 插件在服务端启动时选定，使用与 CLI 相同的 `--lora`、`--lora-scale` 与 `--lora-config`
参数。这组插件作用于每个生成与编辑请求；尚未实现按请求选择 LoRA。

```bash
# 步数蒸馏插件：它的配方（8 步、CFG 1）成为每个图像请求的默认值。
# 权重在首次使用时下载并校验哈希。
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/qwen-image-2.1.json \
  --lora config/lora/qwen-image-2.1-pruna-8step.json

# 省略（或为 0）的 steps / cfg 使用插件的配方
curl --fail-with-body http://localhost:5000/api/image-generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cat beside a blue vase, soft daylight","width":1024,"height":1024,"seed":42}'
```

请求中的 `steps` 与 `cfg` 仍会覆盖配方。带调度的插件只能以它定义的步数运行，因此其他
`steps` 值会被拒绝，并列出支持的步数（Pruna 8 步插件只支持 8）。风格与编辑插件不带配方，
省略时仍使用模型默认值（40 步、CFG 1）。重复 `--lora` 可叠加插件，`--lora-scale` 设置强度。
服务端启动时会记录 `LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): ...`，并在插件下载之前
拒绝启动模型不接受的插件（`--config` 仍需下载的模型在该下载完成后立即检查）。参数、随附插件与插件配置格式见 [USAGE_zh-cn.md](../USAGE_zh-cn.md#qwen-image-21-lora-插件)。
MiniMax-H3 的 Turbo 插件见[视频生成](#minimax-h3--视频与原生-32-khz-立体声音频)。

### 视频生成（`/api/video-generate`、`/v1/videos/generations`）

三个端点共用同一套参数解析和同一道门禁：`POST /api/video-generate`、
`POST /api/video-generate/stream`（SSE，Web UI 聊天使用的就是它）以及 OpenAI 形态
的 `POST /v1/videos/generations`。任何实现了视频生成接口的模型都同时服务这三个端
点 —— LTX 2.5、MiniMax-H3 或 Wan 2.1 / 2.2 —— 其他模型一律返回 400，并携带
`The loaded model is not a video-generation model.`。`GET /api/models` 上的
`video` 块会说明当前承载的检查点到底接受哪些条件输入。

#### LTX 2.5 —— 图像关键帧与原生 48 kHz 立体声音频

Distilled 检查点支持首帧 `imagePath`、尾帧 `endImage`，以及指定时间位置和强度的
多个图像关键帧 `imageConditions`。图像须先通过 `/api/upload` 上传，也可在每个
关键帧对象的 `image` 中直接提供 base64 或 data URL。`width` 与 `height` 是输出尺寸，
须为 64 的倍数；省略时使用服务器的 `--video-width` / `--video-height`（随附预设为
1024 × 1024）。与发布方的流程一致，模型先以一半尺寸采样 8 步，再把潜变量放大 2 倍，
最后以完整尺寸精修 3 步；`steps: 8` 指的就是这套已发布的步数安排。例如：

```json
{
  "prompt": "请让图中的女人来个飞吻",
  "width": 1024, "height": 1024, "frames": 17, "fps": 24,
  "steps": 8, "cfg": 1, "sampler": "euler_ancestral", "videoMode": "keyframes",
  "imageConditions": [
    { "imagePath": "portrait.png", "frameIndex": 0, "strength": 1 },
    { "imagePath": "kiss.png", "frameIndex": -1, "strength": 0.8 }
  ]
}
```

`frameIndex` 从零开始，`-1` 表示最终帧，`strength` 范围为 `[0,1]`。
同时接受 `image_conditions`、`image_path`、`frame_index` 和上游形式 `frame_idx`。
只有尾帧时也是 `fl2v`（只发送 `endImage`）：片段以它结束。`fl2v` 必须有尾帧，首帧可选；`i2v` 必须有首帧，并拒绝尾帧。
`/api/models.video` 返回 `supportsKeyframeConditioning`、`defaultPreviewFrames`
和 `maxReferenceImages`。Web UI 与 TensorAgent 默认将一张图作为首帧、两张图作为
首尾帧，三张及以上等距排列在时间线上；每张图也提供帧位置与强度控件。

这些图像用于引导视频时间线。可选 Ingredients IC-LoRA 提供身份 / 外观参考：
放在模型旁的 `loras/`，或以 `TS_LTX25_INGREDIENTS_LORA` 指定。
通过 `videoMode: "ref"` 与 `referenceImages` 选择独立的单阶段配方
（训练预览为 768×448×121、24 fps）；不使用 `ref` 时，`referenceImages`
仍是有序的时间线图像引导。提供身份工作流前应检查 `/api/models.video`。
视频 / 音频参考与 retake 仍不可用。适配器设置、模型文件与验证限制见
[LTX 2.5](../docs/models/ltx-2.5_zh-cn.md)。

#### MiniMax-H3 —— 视频**与**原生 32 kHz 立体声音频

MiniMax-H3 把视频和 32 kHz 立体声音轨当作同一个打包潜变量一起去噪，因此一次请求
返回一个 MP4 **以及**写在它旁边的 `.wav`（四个协同网络的细节参见
[docs/models/minimax-h3_zh-cn.md](../docs/models/minimax-h3_zh-cn.md)）。先在一个
终端中启动服务器；文本编码器和两个 VAE 会通过扫描去噪器所在目录及其父目录自动解
析，只有当它们放在别处时才需要用 `--video-text-encoder` / `--video-vae` /
`--audio-vae` 指定 —— 另外文本编码器的 GGUF 不带分词器，需要把 `vocab.json` 与
`merges.txt` 放在它旁边：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_cuda \
  --video-steps 20 --video-frames 22
```

这个模型不要设 `--video-width`/`--video-height`。请求不带尺寸时（聊天 Web UI 就不
带），画布按模式确定：文生视频为 640×384；图生视频与首尾帧按 MiniMax 发布的 768p
配方从第一张关键帧（只有尾帧时取尾帧）取画布 —— 保持关键帧宽高比、短边 768 像素、
最多 768×1344 像素、每边取最接近的 32 的倍数。3:2 照片得到 1152×768，2:3 竖图
768×1152，4:3 为 1024×768，16:9 为 1344×768，正方形 768×768；宽高比限制在
1:4–4:1，超出部分居中裁掉。这与 vllm-omni 和 sglang 一致。这两种模式保留关键帧的
构图，而视频 VAE 在每个方向上下采样 16×：塞进 640×384 后，全身照里的人脸只剩约
60 像素高，单是一次 VAE 编码再解码就会把它抹糊；在配方画布上人脸能保住。配方画布
每帧的视频 token 是 640×384 的约 2.4×（正方形）到 4.2×（16:9 及更宽），注意力开销
增长得更快，所以一次运行要慢好几倍。同时设置 `--video-width` 与 `--video-height`
会给所有模式（包括关键帧）钉死同一个尺寸，并关闭 Studio 的"按首帧"尺寸；只设其中
一个时，另一边随图像宽高比。帧数会对齐到 H3 的 `17k+5` 网格（5、22、39、56、73、
90……），请求指定的宽高向上取整到 32 的倍数，fps 不管请求写什么都固定为 24。
H3 是 CFG 蒸馏过的 —— 大于 `1.0` 的引导系数会被直接拒绝 —— 所以
`steps` 才是质量杠杆：20 是模型默认值。想少跑几步，请以 [Turbo 插件](#使用-turbo-插件)启动服务端，
而不是调低 `steps`。

再在另一个终端中：

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "一只红狐在飘落的雪中小跑，电影感",
       "width": 640, "height": 384, "frames": 22, "steps": 8, "cfg": 1.0, "seed": 42}'
```

```json
{"ok": true, "url": "/uploads/video-<guid>.mp4",
 "audioUrl": "/uploads/video-<guid>.wav",
 "width": 640, "height": 384, "frames": 22, "fps": 24, "seed": 42,
 "codec": "h264", "elapsedSeconds": 63.1}
```

上面的 `elapsedSeconds` 仅用于展示响应格式，并非当前基准。H3 文本精修与 AV
采样修正后，旧的 2.4× / 1.7× 速度结论已失效。同精度测量、缓存限制与真实设备
覆盖见[当前覆盖及性能记录](../docs/models/minimax-h3_zh-cn.md)。

`audioUrl`（OpenAI 形态路由上叫 `audio_url`）在模型没有产出音轨时为 `null` ——
仅视频模型、没有解析到音频 VAE 的 H3 运行，或者请求里写了
`"generateAudio": false`。原始音轨保存为 WAV。MP4 音轨封装取决于导出器与可用的编码器
（桌面端 FFmpeg，Mac 应用 AVFoundation）；`audioMuxed` 表示 MP4 是否包含该音轨。

**一张图像意味着什么，取决于检查点。** `videoMode` 取 `t2v`、`i2v`（图像就是首
帧，并被赋予动作）、`fl2v`（尾帧，首帧可选：只发送 `endImage` 即以该图结束）或 `ref`（为新场景提供身份与外观参考）；
省略它则从请求提供的内容推断。`i2v`/`fl2v` 需要 FL2VA 检查点，`ref` 需要 Ref2VA
—— 它们是两个不同的文件，而不是一个开关。让某个检查点去做它没有训练过的模式，会
得到 400，并携带模型自己的解释，告诉你该改加载哪个文件。

```bash
# 首尾帧，FL2VA 检查点。两个名字都是先前 /api/upload 返回的 "file"；
# 上传目录之外的任何路径都会被拒绝。
# 不带 width/height：画布取自首帧（3:2 照片为 1152x768）。
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "缓慢的电影感推镜", "videoMode": "fl2v",
       "imagePath": "<file from /api/upload>", "endImage": "<file from /api/upload>",
       "frames": 22, "steps": 20, "cfg": 1.0}'
```

参考条件生成 —— 主体的身份被延续下来，而镜头、背景和构图来自提示词 —— 需要
Ref2VA 检查点，最多接受**九个**参考，可以是静态图、片段和音轨的任意组合：

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "同一位女性坐在洒满阳光的咖啡馆窗边桌旁，全景镜头",
       "width": 640, "height": 384, "frames": 22, "steps": 20, "cfg": 1.0,
       "referenceImages": ["person.jpg", "bottle.png"], "videoMode": "ref"}'
```

在 Ref2VA 上，一个不带 `videoMode`、不带 `endImage`、也没有具名参考的普通
`imagePath` 会被当作单个参考，因此只会附带一张图片的客户端 —— 内置 Web UI 也在其
中 —— 不需要任何额外字段。

##### 使用 Turbo 插件

用 LightX2V 的步数蒸馏插件启动 FL2VA 服务端后，每段片段都按其配方采样：只跑 8 步
（`minimax-h3-fl2v-turbo-4step.json` 为 4 步）、视频 shift 6、Euler、CFG 1。不要设置
`--video-steps`，或设为同一步数；其他值会在下载任何文件之前以一行 `Configuration error:`
中止启动。

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json \
  --lora config/lora/minimax-h3-fl2v-turbo-8step.json
```

此后请求不要带 `steps`、`flowShift` 与 `sampler`，或与配方取值相同；Web UI 对该模型
一个都不发送：

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "一只红狐狸在纷飞的雪中小跑，电影感", "frames": 22, "seed": 42}'
```

`steps` 与配方冲突的请求会被拒绝，并附上插件自己的说明，绝不会改用其他步数重新采样：

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "一只红狐狸在纷飞的雪中小跑，电影感", "steps": 20}'
```

```json
{"error": "LightX2V Turbo 8-step (FL2V v1.0, 768p) (minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors) samples exactly 8 steps on its own schedule; 20 steps contradicts it. Leave the step count unset (--diffusion-steps on the CLI, --video-steps on the server, \"steps\" in a request) or set it to 8."}
```

这个回复是 HTTP 400。`/api/video-generate/stream` 以携带同一文本的
`{"done": true, "error": "..."}` 事件结束，`POST /v1/videos/generations` 则以其 OpenAI
信封返回 400：

```json
{"error": {"message": "LightX2V Turbo 8-step (FL2V v1.0, 768p) (minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors) samples exactly 8 steps on its own schedule; 20 steps contradicts it. Leave the step count unset (--diffusion-steps on the CLI, --video-steps on the server, \"steps\" in a request) or set it to 8.", "type": "invalid_request_error"}}
```

不等于 6 的 `flowShift`、不是 `euler` 的 `sampler` 同样会被拒绝。生成过程中服务端自身的失败
（前向计算耗尽设备内存、请求等待期间模型被卸载）不属于拒绝：该路由返回 500，
`"type": "server_error"` 并附上原因，OpenAI 客户端会重试。启动时的插件组作用于
每段片段：请求不能选择或去掉插件。Ref2VA 检查点在启动时拒绝该插件。配方、其他拒绝情形与
验证情况见 [MiniMax-H3 卡片](../docs/models/minimax-h3_zh-cn.md#turbo-插件)。

#### Wan 2.1 / 2.2 —— 仅视频

当通过 `--model` 承载的是 Wan DiT GGUF（架构 `wan` —— Wan 2.1 T2V、
Wan 2.2 TI2V-5B 或 Wan 2.2 A14B）时，输入提示词即可生成 H.264 MP4，没有音轨
（配套模型请参阅 [docs/models/wan_zh-cn.md](../docs/models/wan_zh-cn.md)）。先在一个终端中启动
服务器；下列参数为 Web UI 以及省略 `frames`/`fps` 的请求设置默认值。以模型原生的
24 fps 生成 121 帧，播放时长约为五秒：

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model Wan2.2-TI2V-5B-Q8_0.gguf --backend ggml_cuda \
  --video-frames 121 --fps 24
```

再在另一个终端中发起请求。此请求省略 `frames`/`fps`，因此采用上述启动默认值：

```bash
curl -X POST http://localhost:5000/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "一只可爱的猫", "size": "832x480", "seed": 7}'
```

这些启动参数是默认值，而不是上限。请求中显式提供的 `frames` 或 `fps` 会分别覆盖
对应的启动值。如果启动参数和请求字段均省略，则采用模型配方：TI2V-5B 为 49 帧 /
24 fps，其余模型为 33 帧 / 16 fps。帧数会对齐到 `4k+1`；要改变时长，请保持
模型原生 FPS 并调整 `frames`，因为仅改变 FPS 会改变播放速度。

**图生视频**（Wan 2.2 模型）：在 `"image"` 中加入 base64 编码的首帧（接受
`data:image/...;base64,` 前缀）—— 视频从该图像开始，提示词控制动作、镜头和
场景变化：

```bash
curl -X POST http://localhost:5000/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "猫向镜头跑来，电影感追踪镜头",
       "image": "data:image/png;base64,'"$(base64 -w0 first_frame.png)"'",
       "frames": 81, "seed": 7}'
```

响应（添加 `"response_format": "b64_json"` 可在响应中内联 MP4 字节）：

```json
{"created": 1780000000, "data": [{"url": "/uploads/video-<guid>.mp4"}],
 "width": 832, "height": 480, "frames": 81, "fps": 24, "seed": 7,
 "codec": "h264", "elapsed_seconds": 270.0}
```

可选字段：`cfg` 与 `cfg2`（各模型的官方默认值 —— TI2V-5B 为 5.0；A14B I2V
为 3.5/3.5，T2V 为 4.0/3.0，`cfg2` 是低噪专家的引导系数；Wan 2.1 为 6.0）、
`steps`（TI2V 为 50 / A14B 为 40 / Wan 2.1 为 30）、`fps`（当请求和服务启动
均未指定时，TI2V 为 24，其他模型为 16）、`sampler`（默认 `"unipc"` /
也可选 `"euler"`）、`flowShift`（官方配方）、
`negative_prompt`（默认为官方 Wan 负向提示词），以及会对齐到模型时间网格的
`frames`（Wan 为 `4k+1`，MiniMax-H3 为 `17k+5`；`1` = 静态图像）。未显式指定
`size` 而提供了 `image` 时，输出会遵循图像的纵横比。

#### 所有视频端点通用的字段

条件输入不止首帧、或者与视频一起生成音轨的模型，还接受下列字段 —— 每个都同时接受
camelCase 和 snake_case 两种拼写（两者同时出现时以 camelCase 为准），并且每个都指
向先前通过 `/api/upload` 上传的文件（上传目录之外的路径一律拒绝）：
`imageConditions`/`image_conditions`（包含图像、`frameIndex` 和可选 `strength` 的关键帧数组），
`endImage`/`end_image`（尾帧条件），
`referenceImages`/`reference_images`、`referenceVideos`/`reference_videos`、
`referenceAudios`/`reference_audios`（数组，在提示词中用
`<Picture N>` / `<Video N>` / `<Audio N>` 指代），
`referenceVideoAudios`/`reference_video_audios`（音轨，**按下标**与
`referenceVideos` 配对），
`generateAudio`/`generate_audio`（默认 `true`；设为 `false` 可跳过音频解码），
以及 `videoMode`/`video_mode`（`t2v`、`i2v`、`fl2v` 或 `ref`；省略即表示“从这次
请求提供的内容推断”）。仅视频模型会忽略它们全部。

其余字段只接受 camelCase —— `width`、`height`、`frames`、`steps`、`cfg`、
`cfg2`、`seed`、`fps`、`flowShift`、`negativePrompt`、`sampler`、
`cfgCacheStride`、`imagePath`/`image_path`（先前上传的文件）以及 `image`（内联 base64 的替代
写法）。`size`、`negative_prompt` 和 `response_format` 只存在于
`/v1/videos/generations` 上。

`POST /api/video-generate` 接受相同的请求体，但以 `width`/`height` 代替 `size`，
返回 `{ ok, url, audioUrl, width, height, frames, fps, seed, codec, elapsedSeconds }`，
其中模型没有产出音轨时 `audioUrl` 为 null。流式变体
`POST /api/video-generate/stream`（Web UI 聊天使用）会发送形如
`{"videoGen": true, "step": 12, "total": 20, "phase": "denoise", "detail": ..., "elapsedSeconds": ..., "etaSeconds": ...}`
的进度事件 —— `phase` 的取值为 `text-encode`、`image-encode`（有图像条件时）、
`denoise`、`vae-decode`、`audio-decode`、`done` —— 最后发送
`{"done": true, "url": ..., "audioUrl": ..., "width": ..., "height": ..., "frames": 22, "fps": 24, "seed": ..., "codec": "h264", "elapsedSeconds": ...}`，
运行失败时则是 `{"done": true, "error": "..."}`。对非视频生成模型发起的请求返回
400，并携带 `The loaded model is not a video-generation model.`；并发生成由进程级
锁串行执行。

---

## 5. 采样选项

下表列出内置默认值。服务端和请求都没有指定某一项时，优先采用 GGUF 中的 `general.sampling.*` 推荐值。模型文件给出采样建议但未指定 `penalty_repeat` 时，重复惩罚默认为 `1.0`（关闭）。例如，Muse-Glimmer 1.5 推荐温度 1、top-p 0.95、top-k 64。

### Ollama 风格选项（位于 `options` 对象中）

| 参数               | 类型    | 默认值  | 描述                                   |
| ------------------ | ------- | ------- | -------------------------------------- |
| `num_predict`      | int     | `--max-tokens`，未设置则无上限（上下文窗口） | 生成的最大 token 数 |
| `temperature`      | float   | 0.8     | 采样温度（0 = 贪心）                   |
| `top_k`            | int     | 40      | Top-K 过滤（0 = 关闭）                 |
| `top_p`            | float   | 0.9     | 核采样阈值                             |
| `min_p`            | float   | 0       | 最小概率过滤                           |
| `repeat_penalty`   | float   | 1.1     | 重复惩罚（1.0 = 不惩罚）               |
| `repeat_last_n`    | int     | 64      | 重复、出现与频率惩罚回看的最近生成 token 数（0 = 关闭，-1 = 全部历史） |
| `presence_penalty` | float   | 0       | 出现惩罚                               |
| `frequency_penalty`| float   | 0       | 频率惩罚                               |
| `seed`             | int     | -1      | 随机种子（-1 = 不指定）                |
| `stop`             | array   | null    | 停止序列                               |

服务端通过命令行参数、配置文件或环境变量显式指定的采样参数默认优先于请求值。要让请求优先，可在启动时传入 `--sampling-precedence request`。服务端配置的 `--max-tokens` 或 `MAX_TOKENS` 始终限制请求的输出长度。详见[采样优先级](../USAGE_zh-cn.md#web-应用)。

### OpenAI 风格选项（位于顶层）

| 参数                | 类型        | 默认值  | 描述                                |
| ------------------- | ----------- | ------- | ----------------------------------- |
| `max_tokens`        | int         | `--max-tokens`，未设置则无上限（上下文窗口） | 生成的最大 token 数；同时接受 `max_completion_tokens`；只有设置了 `--max-tokens` 或 `MAX_TOKENS` 时才会被其钳制 |
| `temperature`       | float       | 0.8     | 采样温度                            |
| `top_p`             | float       | 0.9     | 核采样阈值                          |
| `top_k`             | int         | 40      | 非标准：Top-K 过滤（0 = 关闭）      |
| `min_p`             | float       | 0       | 非标准：最小概率过滤                |
| `repeat_penalty`    | float       | 1.1     | 非标准：重复惩罚；同时接受 `repetition_penalty` |
| `repeat_last_n`     | int         | 64      | 非标准：重复、出现与频率惩罚的窗口（token 数；0 = 关闭，-1 = 全部历史） |
| `presence_penalty`  | float       | 0       | 出现惩罚                            |
| `frequency_penalty` | float       | 0       | 频率惩罚                            |
| `seed`              | int         | -1      | 随机种子                            |
| `stop`              | string/array| null    | 停止序列                            |
| `ignore_eos`        | bool        | false   | 非标准（与 vLLM / SGLang / llama.cpp 拼写相同）：遇到结束 token 也继续生成，直到 `max_tokens`，用于定长基准测试。该请求的重复保护也随之关闭，只有 token 上限和请求自己的 `stop` 字符串会结束它；结束 token 计入 `usage.completion_tokens`，其标记文本不进入回复。必须是布尔值（否则返回 HTTP 400） |
| `response_format`   | object      | null    | `text`、`json_object` 或 `json_schema` |
| `think`             | bool        | false   | 非标准扩展：开启思考，推理内容以 `reasoning_content` 返回 / 流式输出。未发送时，`none`、`off` 以外的 `reasoning_effort` 也会开启思考 |
| `chat_template_kwargs` | object | null | 支持 `enable_thinking`（布尔值）和 `reasoning_effort`。若 `think` 和 `enable_thinking` 不一致则返回 HTTP 400。推理强度依次读取顶层 `reasoning_effort`、`reasoning.effort`、`chat_template_kwargs.reasoning_effort`。 |
| `reasoning_effort`  | string | null | `low`、`medium`、`high`、`xhigh`，另接受 `minimal`（按 `low`）、`none` 和 `off`。未提供显式思考开关时，后两者关闭可选思考。其他值返回 HTTP 400。各档位效果由模型决定。 |
| `tool_choice`       | string/object | `auto` | Chat Completions 接受 `auto`、`none`（不提供任何工具）、`required` 或指定函数。强制执行能力见[工具调用](#chat-completions--工具调用)。 |
| `parallel_tool_calls` | bool | null | 使用工具语法时（Qwen4 与 LFM3 在 `auto` 下也使用），`false` 限制每次回复最多调用一个工具。非布尔值返回 HTTP 400。 |

`top_k`、`min_p`、`repeat_penalty` / `repetition_penalty`、`repeat_last_n` 与 `ignore_eos` 不属于 OpenAI
规范；服务端按 llama.cpp 与 vLLM 的做法从顶层读取它们，因此 OpenAI 形态的客户端可以通过
`extra_body` 传入。`/v1/responses` 读取相同的采样字段，只是用 `max_output_tokens` 代替
`max_tokens`。上文的 `--sampling-precedence` 规则对所有接口都适用。

重复、出现与频率惩罚只回看最近 `repeat_last_n` 个**生成的** token。各引擎在这一点上不同：
llama-server 还会计入提示词最后 `repeat_last_n` 个 token（它先把提示词送入采样器），vLLM 与
Hugging Face `generate` 对全部提示词和输出 token 施加惩罚且不设窗口，SGLang 则对全部输出 token
施加。要与其他引擎比对输出，请使用 `repeat_penalty` 1.0（并采用贪心解码），与随附的回归配置相同。

---

## 6. Python 客户端示例

### 使用 `requests`（Ollama 风格）

```python
import requests
import json

url = "http://localhost:5000/api/generate"
payload = {
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "prompt": "What is machine learning?",
    "stream": False,
    "options": {"num_predict": 100, "temperature": 0.7}
}

resp = requests.post(url, json=payload)
print(resp.json()["response"])
```

### 使用 `requests` 流式（Ollama 风格）

```python
import requests
import json

url = "http://localhost:5000/api/generate"
payload = {
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "prompt": "Tell me a story.",
    "stream": True,
    "options": {"num_predict": 200}
}

with requests.post(url, json=payload, stream=True) as resp:
    for line in resp.iter_lines():
        if line:
            data = json.loads(line)
            if not data["done"]:
                print(data["response"], end="", flush=True)
            else:
                print(f"\n[Done: {data['eval_count']} tokens]")
```

### 使用 `openai` Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="Qwen3.5-9B-Q8_0.gguf",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+3?"}
    ],
    max_tokens=50,
    temperature=0.7
)

print(response.choices[0].message.content)
```

### 使用 `openai` Python SDK + 结构化输出

```python
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="Qwen3.5-9B-Q8_0.gguf",
    messages=[
        {"role": "user", "content": "Extract the city and country from: Tokyo, Japan."}
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "location_extraction",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "country": {"type": "string"},
                    "confidence": {"type": ["string", "null"]}
                },
                "required": ["city", "country", "confidence"],
                "additionalProperties": False
            }
        }
    }
)

payload = json.loads(response.choices[0].message.content)
print(payload["city"], payload["country"], payload["confidence"])
```

### 使用 `openai` Python SDK 流式

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="Qwen3.5-9B-Q8_0.gguf",
    messages=[{"role": "user", "content": "Tell me about Python."}],
    max_tokens=200,
    stream=True
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

注意事项：

- `json_object` 或 `json_schema` 不能与启用的客户端工具同时使用。使用 `"tool_choice": "none"` 可保留工具列表但关闭调用。只有模型协议声明了推理结束标记时才能同时显式设置 `"think": true`，否则返回 HTTP 400。见[支持范围与限制](../docs/structured_output_grammar.md#limits-worth-knowing)。
- `/v1/chat/completions` 上的 `json_object` / `json_schema` 请求在**JSON 语法**约束下解码（语法依据分词器构建，`json_schema` 还依据 schema），会破坏对象的 token 无法被采样，爱闲聊的模型也无法在对象前输出散文。对上述家族，`think: true` 请求要等推理块结束后才启用语法。无法为某个 schema 构建语法时（仅限未开启 `think` 的请求；上述家族的 `think: true` 请求会直接失败），服务端回退到另一种约束：只把**首个采样 token** 限制为以 `{` 开头的候选。`/v1/responses` 的 `text.format` 请求只依靠 prompt 指令与校验。
- 流式请求会逐 token 返回 JSON 对象（自动剥离 Markdown 代码围栏和多余标签），因此首 token 时延（TTFT）反映的是 prefill 延迟；被 `max_tokens` 截断的回复以结束原因 `length` 收尾。流式 `json_schema` 回复的语法如果不是从首个 token 起生效（`"think": true`、无法为 schema 构建语法、块扩散模型，或答案要等知识来源），或者请求带有 `stop` 字符串，或 schema 的根节点还允许对象以外的类型（如 `["object", "null"]`），仍会先缓存并按 schema 归一化，再以单个 chunk 发出。非流式请求始终归一化。
- 非法 schema 返回 HTTP `400`，包括中间不经过任何值就引用回自身的 schema（`{"$ref": "#"}`）；非流式或缓存后发出的输出未能通过校验则返回 HTTP `422`。已经开始的 `json_schema` 流无法再更改状态码，会以类型为 `invalid_response_error` 的 `error` 事件结束，不再给出结束原因。

---

## 7. 运行示例请求

[`TensorSharp.Server/test_requests.jsonl`](../TensorSharp.Server/test_requests.jsonl) 包含针对 `/api/tags`、`/api/version`、`/api/generate`、`/api/chat/ollama` 与 `/v1/chat/completions` 的示例请求，其中所有 POST 请求都使用 `Qwen3.5-9B-Q8_0.gguf`，因此服务需承载该文件。可在仓库根目录通过下面的脚本批量运行：

```bash
while IFS= read -r line; do
  ENDPOINT=$(echo "$line" | python3 -c "import sys,json; print(json.load(sys.stdin)['endpoint'])")
  METHOD=$(echo "$line" | python3 -c "import sys,json; print(json.load(sys.stdin)['method'])")
  BODY=$(echo "$line" | python3 -c "import sys,json; b=json.load(sys.stdin).get('body'); print(json.dumps(b) if b else '')")

  echo "=== $METHOD $ENDPOINT ==="
  if [ "$METHOD" = "GET" ]; then
    curl -s "http://localhost:5000$ENDPOINT" | python3 -m json.tool
  else
    curl -s -X POST "http://localhost:5000$ENDPOINT" \
      -H "Content-Type: application/json" \
      -d "$BODY" | head -c 500
  fi
  echo -e "\n"
done < TensorSharp.Server/test_requests.jsonl
```
