# TensorSharp.Server.Host API Examples

[English](API_EXAMPLES.md) | [中文](API_EXAMPLES_zh-cn.md)

TensorSharp.Server.Host provides four API styles, a Jev-compatible decision endpoint, and a few utility endpoints:

- **Ollama-compatible** (`/api/generate`, `/api/chat/ollama`, `/api/tags`, `/api/show`, `/api/embed`)
- **OpenAI-compatible** (`/v1/chat/completions`, `/v1/responses`, `GET /v1/responses/{id}`, `/v1/models`, `GET /v1/models/{id}`, `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/voices`, `/v1/realtime`, `/v1/images/generations`, `/v1/images/edits`, `/v1/videos/generations`, `/v1/skills`)
- **Anthropic-compatible** (`/v1/messages`, `/v1/messages/count_tokens`, and `/v1/models` in Anthropic's shape for requests with an `anthropic-version` header)
- **Jev-compatible** typed decisions (`/v1/systemone`, DiffusionGemma only)
- **Web UI** (`/api/chat`, `/api/sessions`, `/api/models`, `/api/models/load`, `/api/upload`, `/api/voices`, `/api/voice/call`, `/api/chat/add`, `/api/skills`, `/api/image-edit`, `/api/image-edit/stream`, `/api/image-generate`, `/api/image-generate/stream`, `/api/video-generate`, `/api/video-generate/stream`)
- **Utilities** (`/api/version`, `/api/queue/status`, `/health`)
- **Personal knowledge** (`/api/knowledge`, opt-in with `TS_KNOWLEDGE_DIRECTORY`)

Start the server with the exact hosted model via `--model` and, when needed, the exact projector via `--mmproj`. The projector is **not auto-detected** by `TensorSharp.Server.Host`. The Web UI and compatibility endpoints expose only that startup model/projector pair; `/api/models/load` can reload the same pair on a supported backend, but it cannot choose a model on a model-less server or switch to another file at runtime.

## Embedding APIs

Start an embedding service with `--model encoder.gguf --embeddings` and pure C# `cpu` or native `ggml_cpu` / `ggml_metal` / `ggml_cuda`. Each process keeps one encoder resident; run chat and embeddings separately. Supported encoders include Snowflake Arctic Embed L v2.0, MiniLM and EmbeddingGemma 2. EmbeddingGemma 2 also supports `cuda` and `mlx`, and accepts media when loaded with `--mmproj`. Model metadata endpoints advertise the `embedding` capability. While `--embeddings` is set, a `POST` to a generation route (`/v1/chat/completions`, `/v1/responses`, `/v1/systemone`, `/v1/images/generations`, `/v1/images/edits`, `/v1/videos/generations`, `/api/generate`, `/api/chat`, `/api/chat/ollama`, `/api/models/load`, and `/api/image-generate`, `/api/image-edit` and `/api/video-generate` with their `/stream` forms) is answered with HTTP 400 `This server hosts an embedding model. Use /v1/embeddings or /api/embed.`

```bash
curl http://127.0.0.1:5000/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"all-MiniLM-L6-v2-Q8_0","input":["read a file","open a document"],"encoding_format":"float"}'
curl http://127.0.0.1:5000/api/embed -H 'Content-Type: application/json' \
  -d '{"model":"all-MiniLM-L6-v2-Q8_0","input":["read a file"],"truncate":false}'
```

See the [embedding guide](../docs/embeddings.md) for all fields, token-ID inputs, `base64`, `dimensions`, truncation, and retrieval quality.

## Personal knowledge library

Enable a persistent library before starting the chat server (replace the paths and backend for your host):

```bash
export TS_KNOWLEDGE_DIRECTORY=/absolute/path/to/library
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --model /absolute/path/to/chat-model.gguf --backend ggml_metal \
  --host 127.0.0.1 --port 5001
```

TensorAgent enables its own library automatically and provides a collection
manager in **Menu → Knowledge**. The standalone browser UI supports chat and
steering; manage its collections through the API. The library adds no standalone
user-authentication system, and collection IDs are scope rather than credentials.

Create a collection, replace `COLLECTION_ID` below with the returned
`collection.id`, then import one file per standalone upload request. The example
uses the hosted filename's basename, `chat-model`, in the inference request:

```bash
curl http://127.0.0.1:5001/api/knowledge/collections \
  -H 'Content-Type: application/json' \
  -d '{"name":"Project references","description":"Local source material"}'

curl http://127.0.0.1:5001/api/knowledge/collections/COLLECTION_ID/documents \
  -F 'file=@/absolute/path/to/notes.md'

curl http://127.0.0.1:5001/api/knowledge/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"launch requirements","collectionIds":["COLLECTION_ID"],"limit":4,"maxCharacters":6000}'

curl http://127.0.0.1:5001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"chat-model","messages":[{"role":"user","content":"Summarize the launch requirements and cite your sources."}],"knowledgeCollections":["COLLECTION_ID"],"max_tokens":512,"stream":false}'
```

Use `collectionIds` in search/read bodies and `knowledgeCollections` in inference
bodies, with that exact camel case in every supported protocol. The inference
field selects at most 32 collections on `/api/chat`, `/v1/chat/completions`,
`/v1/responses`, `/api/chat/ollama`, and `/api/generate`. The last supports
retrieval without an agent loop. Missing or empty selection supplies no knowledge;
invalid or deleted selections are rejected. It is not automatically available on
every `/v1` endpoint. Uploading a source alone does not select it for inference.

When tools are available, `knowledge_list`, `knowledge_search`, `knowledge_read`
and `knowledge_open` refine evidence within the selected scope. Subagents inherit
the scope. With code tools, `knowledge_open` can copy the complete original to
the invoking agent's private workspace for calculations. `tool_choice: "none"`
on compatible chat requests suppresses tools while retaining retrieval.

OpenAI/Ollama responses add `knowledge_sources`, `knowledge_citation_repairs`,
`knowledge_tool_steps` and `knowledge_tool_steps_truncated`. Streaming attaches
them to the terminal Chat Completions chunk, `response.completed.response`, or
Ollama `done: true` record. Sources describe citations used in the answer, rather
than every search hit; they do not prove every generated claim. Citation
normalization buffers final answer text before standard append-only deltas, so
reasoning and tool activity may arrive before the first answer text. Structured
outputs retain their schema-constrained content and expose sources as metadata.

The [knowledge guide](../docs/knowledge-system.md) covers extraction statuses,
local PDF OCR, optional embeddings, paginated listing, reindexing, versioned
original downloads and all management routes. Images and sampled video require a
compatible loaded vision model; audio can use a loaded audio tower or a configured
`TS_JEV_TRANSCRIPTION_URL` companion. Reindex metadata-only sources after enabling
the required capability.
TensorAgent additionally supports batched files, recursive folders, saved-chat
imports, collection rename, filters and safe previews.

## Current Contract

| Area | Contract |
|---|---|
| Hosted models | One GGUF file, selected with `--model`; requests must name that hosted file or its basename |
| Projectors | Optional single projector, selected explicitly with `--mmproj`; used for multimodal-capable models |
| Chat template | The `--model` GGUF's own `tokenizer.chat_template`, or the Jinja file given with `--chat-template-file` (llama.cpp's spelling), which is parsed at startup and replaces it for that model only. OpenAI's `developer` role renders as `system` on every template that has no role of that name. See [Agent clients that run their own tools](#agent-clients-that-run-their-own-tools-pi-codex-opencode). |
| Backends | `mlx`, `cuda`, `ggml_metal`, `ggml_cuda`, `ggml_vulkan`, `ggml_cpu`, `cpu`; `/api/models` reports which are available on the host |
| Concurrency | Autoregressive chat uses the continuous-batching engine (`/api/queue/status` reports its live load); DiffusionGemma Web UI requests use a separate block-boundary diffusion scheduler. |
| Generation modes | Autoregressive models stream appended token chunks. DiffusionGemma returns final text on append-only compatibility endpoints and exposes live whole-message denoising previews on Web UI `/api/chat`. |
| Sessions | Web UI uses per-tab chat sessions. Ollama/OpenAI compatibility endpoints retain their existing default-session inference behavior, but code-execution workspaces never span HTTP requests. |
| Uploads | `/api/upload` accepts image / video / audio / text / **PDF** files; born-digital PDFs return extracted text, scanned PDFs return page images for vision-capable models (`TS_PDF_MAX_PAGES` caps pages read) |
| Image generation and editing | Qwen-Image-2.1 (`qwen_image`) and MiniMax-H3-Image (`minimax-h3-image`) are served through `/api/image-generate`, `/api/image-edit`, their `/stream` variants and the OpenAI-shaped `/v1/images/generations` and `/v1/images/edits`, not the chat endpoints |
| Video generation | MiniMax-H3 (`minimax-h3`), Wan 2.1 / 2.2 (`wan`) and LTX 2.5 (`ltx-2.5`) are served through `/api/video-generate`, `/api/video-generate/stream` and `/v1/videos/generations`; MiniMax-H3 returns a 32 kHz stereo `.wav` sidecar alongside the MP4, and `/api/models` advertises what conditioning the loaded checkpoint takes |
| Agent Skills | Skill directories: the `skills` folder beside the binary (where skills uploaded through `POST /api/skills` are installed; scanned first, so its skills win a name clash), then `--skills-dir` (by default, every existing `.agents/skills` from the working directory up to the Git root, nearest first), listed at `/v1/skills` and `/api/skills` and installable as a `.zip` through `POST /api/skills`. Selected per request with `"skills": [...]` on every chat endpoint. On families with both declaration and output-parser support, including Qwen 3.8 Flash Next (`qwen4exp`), the model's own skill calls are answered inside the server, so clients receive a finished completion. Families without usable tool support receive selected skill instructions inline instead. `skills_run` is off unless the server starts with `--skills-allow-exec`. |
| Agentic code execution | `--code-exec` adds the in-process `shell`, `read_file`, `write_file`, and `apply_patch` tools on tool-capable model families. Web UI keeps one workspace per chat session; an OpenAI, Anthropic or Ollama HTTP request gets the tools only when it asks for skills (`"skills"` or `"skills_discovery": true`, see the next rows), then a private workspace across its internal rounds that the server deletes after the response. Network and package installation are separate, off-by-default permissions. |
| Sub-agents | On by default on the Web UI's `/api/chat`, and offered to a request on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` or `/api/chat/ollama` that sends `"multi_agent": true`, for families that render tool declarations and have a tool parser (not Mistral 3, Hunyuan Dense or DiffusionGemma). The model may call `spawn_agent`, `wait_agent`, `send_input`, `close_agent` and `list_agents`; the server runs the children in process on the same loaded model; `explorer` and `reviewer` children are read-only, and a `worker` gets the parent's mutable tools only when the server starts with `--agents-allow-worker-tools`. `--no-multi-agent` disables delegation for the server and `"multi_agent": false` for one Web UI request. See [Sub-agents](#sub-agents-multi_agent). |
| The server's own tools on the API | A request on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` or `/api/chat/ollama`, with or without `tools` of its own, gets none of the server's tools (skills catalog, skill tools, code-execution tools, sub-agent tools, MCP tools, including the servers the Web UI left on) unless it asks: `"skills": [...]` or `"skills_discovery": true` for skills (and, with `--code-exec`, the code tools), `"multi_agent": true` for delegation, `"mcp_servers": ["fetch"]` for the tools of only the MCP servers it lists. The operator's `--skill` selection applies only to a request that asks for skills. Knowledge collections the request names still apply. The Web UI's `/api/chat` keeps the server's tools. See [Agent clients that run their own tools](#agent-clients-that-run-their-own-tools-pi-codex-opencode). |
| Text-LoRA adapters | Loaded from `--loras-dir` only (every top-level adapter at startup, more through `POST /v1/loras`; 403 without the directory), at most 32 at once, and chosen per request with `"lora"` on `/v1/chat/completions` and `/v1/responses` (`nemotron_h`, `mistral3`, `hunyuan-dense`, `qwen3`, `qwen35` / `qwen35moe` on one device; anything else is a 400). See [Text-model LoRA adapters](#text-model-lora-adapters-lora-v1loras). |
| Anthropic Messages API | `/v1/messages` (with Anthropic's event stream), `/v1/messages/count_tokens`, and Anthropic-shaped `/v1/models` for requests that send `anthropic-version`. Custom tools only; a final assistant message (prefill) is a 400. See [Anthropic-compatible API](#3-anthropic-compatible-api-v1messages). |
| Structured outputs | `/v1/chat/completions` supports `text`, `json_object` and `json_schema` in `response_format`. The JSON formats use a grammar and exclude active client tools. Thinking can be enabled if the protocol identifies the end of reasoning. See [grammar limits](../docs/structured_output_grammar.md#limits-worth-knowing). |

> **Network safety:** the server listens on `0.0.0.0:5000` and has no API-key
> authentication or built-in TLS. Keep it on a trusted network or place an
> authenticating TLS reverse proxy in front of it.

## Starting the Server

<a id="quick-start-in-30-seconds"></a>
### Start the server from source

The following commands target Linux with NVIDIA. First install the [.NET 11 SDK and native build prerequisites](../DEVELOPMENT.md#install-the-net-11-sdk), Git and `curl`. The first run downloads [Gemma 4 E4B Q8_0](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) (7.48 GiB) and builds the native backend. For lower memory use, select `gemma-4-E4B-it-Q4_K_M.gguf` from the same repository and update the model name in the commands and request.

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

This Linux/NVIDIA example explicitly selects CUDA. To use [automatic selection](../USAGE.md#automatic-backend), omit the build variable and `--backend ggml_cuda`. Current source defaults to `ggml_metal` on macOS. Windows and Linux select `ggml_cuda` if the build includes CUDA and the driver reports a usable device, otherwise `ggml_cpu`. Vulkan needs a Vulkan-enabled build and an explicit `--backend ggml_vulkan`.

For text-only API calls, no projector is needed. For image, video, or audio,
also download `mmproj-gemma-4-E4B-it-Q8_0.gguf` from the same repository and
restart with `--mmproj models/mmproj-gemma-4-E4B-it-Q8_0.gguf`.

In a second terminal:

```bash
curl -s http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-E4B-it-Q8_0.gguf","messages":[{"role":"user","content":"Reply with one short hello."}],"max_tokens":32}'
```

Open the bundled UI at **<http://localhost:5000>** — `GET /` serves `index.html` (the explicit `/index.html` URL still works). `GET /health` is the liveness endpoint and returns `"TensorSharp.Server is running"`; `GET /` returns that same response only on headless deployments that ship no `wwwroot` content.

### Already-built or extracted application folder

After building from source, run the commands below from the repository root. For a [self-contained release archive](https://github.com/zhongkaifu/TensorSharp/releases/latest), replace `dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll` with the extracted `TensorSharp.Server.Host` executable (`.exe` on Windows). Source can lead published packages. Check the executable’s `--help` for the flags in that release.

```bash
# Text-only model
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_metal

# Windows/Linux + NVIDIA, direct CUDA/cuBLAS backend
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend cuda

# Windows/Linux + NVIDIA, GGML CUDA backend
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_cuda

# Windows/Linux + AMD/Intel/NVIDIA GPU, GGML Vulkan backend (pick the device on multi-GPU hosts with --gpu-device; see --list-gpus)
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_vulkan --gpu-device 0

# Apple Silicon, MLX backend
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend mlx

# Multimodal model (explicit projector)
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/gemma-4-E4B-it-Q8_0.gguf \
    --mmproj ~/work/model/mmproj-gemma-4-E4B-it-Q8_0.gguf --backend ggml_metal

# DiffusionGemma text-diffusion model
DIFFUSION_STEPS=48 DIFFUSION_MAX_BATCH=2 \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/diffusiongemma-26B-A4B-it-Q4_K_M.gguf --backend ggml_metal

# DiffusionGemma with image input: the Gemma 4 vision tower from the raw HF shard
# model-00011-of-00011.safetensors (or an mmproj GGUF); audio and video are refused
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/diffusiongemma-26B-A4B-it-Q4_K_M.gguf \
    --mmproj ~/work/model/model-00011-of-00011.safetensors --backend ggml_metal

# --max-context sets the window shared by the prompt and reply, overriding MAX_CONTEXT.
# If the requested window cannot fit, loading fails.
# Set a default token budget. Without --max-tokens (or MAX_TOKENS) there is none:
# a request that omits max_tokens / num_predict runs until the model ends it or
# the context window is full, with no thinking budget, and reserves its KV as it
# generates. With --max-tokens it applies to every endpoint — Web UI, Ollama,
# OpenAI and Anthropic — whenever a request omits a limit, and also caps
# requests that ask for more.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ~/work/model/Qwen3.5-9B-Q8_0.gguf --backend ggml_metal --max-tokens 4096
```

The server listens on `0.0.0.0:5000` by default. Open `http://localhost:5000/` locally for the Web UI. Change the listener with `--port` (and
`--host` to restrict the interface), or with the `PORT` / `HOST` environment
variables — the Docker Space images set `PORT=7860`:

```bash
# macOS note: port 5000 is taken by the AirPlay Receiver, so pick another one.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --backend ggml_metal --port 8080

# Bind loopback only, so the server is not reachable from other machines.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --host 127.0.0.1 --port 8080
```

`--model` is required for inference. Starting with only `--backend` produces a
model-less status server, but `/api/models/load` cannot select a file that was
not supplied at startup. For multimodal inference, always pass the projector
explicitly with `--mmproj`; a bare projector filename is resolved next to the
model.

### Server-side agentic code execution

Code execution is opt-in. A conservative local start enables the four built-in
tools while keeping the listener on loopback and leaving generated commands
offline; Linux needs `bwrap` 0.12.0 or newer, while macOS uses its built-in
Seatbelt sandbox:

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
  --model <model.gguf> --backend ggml_cpu --host 127.0.0.1 --code-exec
```

`--code-exec-allow-install` separately permits validated, host-performed
pip/npm installs, and `--code-exec-allow-network` gives model-authored commands
unrestricted host IP-network access. Both are off by default. Windows cannot
confine filesystem or network access with a Job Object, so code execution there
also requires the explicit `--code-exec-unconfined` escape hatch; do not use
that combination on a server reachable by users you do not trust.

The built-in code and skill tools are executed inside TensorSharp and are never
returned as calls for the API client to service. Caller-defined tools remain
caller-owned and are returned normally. Web UI conversations retain their
workspace for the chat session. Each `/v1/chat/completions`, `/v1/responses`,
or `/api/chat/ollama` HTTP request instead receives a private
workspace that survives only its internal agent rounds and is deleted after the
response. Files and host-installed packages are available inside that lifetime;
do not rely on virtualenv activation, PATH changes, or a resident shell carrying
between calls.

Captured output files are copied to the server's artifact store and exposed as
download-only URLs below `/api/code/artifacts/{runId}/...`. Web UI SSE completion
metadata includes `files: [{name, bytes, url}]`, so a download does not depend on
the model repeating the link in prose. Full flag and sandbox details are in
[USAGE](../USAGE.md#code-execution-the-shell-tool).

Backend quick reference:

| Value | Meaning |
|---|---|
| `cpu` | Pure C# CPU backend |
| `cuda` | Direct CUDA backend using CUDA Driver API, cuBLAS, PTX kernels, and CPU fallbacks |
| `mlx` | MLX Metal backend for Apple Silicon |
| `ggml_cpu` | Native GGML CPU backend |
| `ggml_metal` | GGML Metal backend for macOS |
| `ggml_cuda` | GGML CUDA backend for NVIDIA GPUs |
| `ggml_vulkan` | GGML Vulkan backend for AMD / Intel / NVIDIA GPUs (vendor-neutral; requires a native build with Vulkan enabled) |

---

## 1. Ollama-compatible API

### List Models

```bash
curl http://localhost:5000/api/tags
```

Response:
```json
{
  "models": [
    {"name": "Qwen3.5-9B-Q8_0", "model": "Qwen3.5-9B-Q8_0.gguf", "size": 9550000000, "modified_at": "2025-03-15T10:00:00Z"}
  ]
}
```

### Show Model Info

```bash
curl -X POST http://localhost:5000/api/show \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen3.5-9B-Q8_0.gguf"}'
```

### Generate (non-streaming)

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

Response:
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

`prompt_cache_hit_tokens` reports how many of the `prompt_eval_count` tokens
were served from cached KV state (the prior turn, or a system/tool prefix shared
across conversations). `/api/generate` always resets the session before
prefilling, so this value is always `0`; it is non-zero on `/api/chat/ollama`
when the prompt prefix matches a previous turn or a shared system/tool prefix.

### Generate (streaming)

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

Each line is a JSON object (newline-delimited JSON):
```
{"model":"Qwen3.5-9B-Q8_0.gguf","created_at":"...","response":"Why","done":false}
{"model":"Qwen3.5-9B-Q8_0.gguf","created_at":"...","response":" did","done":false}
...
{"model":"Qwen3.5-9B-Q8_0.gguf","created_at":"...","response":"","done":true,"done_reason":"stop","total_duration":...,"eval_count":...,"prompt_cache_hit_tokens":0,"prompt_cache_hit_ratio":0.0}
```

The final `done` chunk also carries the same `prompt_cache_hit_tokens` /
`prompt_cache_hit_ratio` fields as the non-streaming response.

### Generate with Image (multimodal)

Images are sent as base64-encoded bytes in the `images` array:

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

### Chat (non-streaming)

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

Response:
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

`prompt_cache_hit_tokens` and `prompt_cache_hit_ratio` describe how much of the
prompt was served from cached KV state. On the first turn of a fresh
conversation they count only a system/tool prefix shared with an earlier
conversation or prepared when the server loaded (zero when nothing is shared);
on a follow-up turn that reuses the prior conversation prefix they grow to
(often) close to `prompt_eval_count` / `1.0`. The same fields appear on the final NDJSON chunk in streaming mode.

### Chat (streaming)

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

### Chat with Multi-turn History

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

### Chat with Image (multimodal)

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

### Chat with Thinking / Reasoning Mode

Thinking-capable architectures (for example the Qwen 3.5 / 3.6 / 3.8 family including Qwen 3.8 Flash Next, Gemma 4, GPT OSS, Nemotron-H, Muse-Glimmer, Muse Spark, DeepSeek V4.1 and GLM 5.x) accept `"think": true` and split chain-of-thought from the visible response:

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

The response carries the chain-of-thought separately in `message.thinking`:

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

### Chat with Tool Calling

Define tools in the same shape as Ollama's tool API. The server detects the architecture's wire format (e.g. `<tool_call>...</tool_call>` for Qwen / Nemotron-H, `<|tool_call>...<tool_call|>` for Gemma 4, and the Harmony `commentary` channel `<|channel|>commentary to=functions.NAME ...<|call|>` for GPT OSS) and parses them into structured `tool_calls`:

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
        "description": "Get current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": {
            "city":  {"type": "string", "description": "Target city"},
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

The response shape (when the model decides to call the tool):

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

Continue the conversation by appending the assistant tool call and a `role: "tool"` message containing the function result, then call `/api/chat/ollama` again. Send the assistant message back as it came, with its `tool_calls` (and `thinking`, when there was any): the server renders the call into the prompt, and the request continues the conversation's cached prefix.

Only the parameters listed in `required` are declared as required to the model. A tool that sends no `required` list declares none of its parameters as required (JSON-schema renderers write `"required": []`), so every one of its parameters stays optional.

### Chat with Agent Skills

Add a `skills` array to name the Agent Skills the answer should be written under.
Only each skill's one-line description costs context up front; the model pulls
the `SKILL.md` body and any reference files it needs through built-in
`skills_list` / `skills_read` tools that **the server executes itself**, so the
response you get back is an ordinary completion rather than a tool call your
client has to service. This progressive-disclosure loop requires both tool
declaration and output-parser support. Qwen 3.8 Flash Next (`qwen4exp`) parses
Qwen XML-style calls into structured tool calls and supports this loop. Its
code-execution tools are available when `--code-exec` is enabled.

On the Web UI's `/api/chat`, `skills_discovery` is optional and defaults to
`true` — the model is also shown the names and descriptions of the skills the
request did *not* select, so it can pick up one you did not think to name. Set it
to `false` to restrict the request to exactly the skills it listed. A request on
the API endpoints (`/api/chat/ollama`, `/v1/chat/completions`, `/v1/responses`,
`/v1/messages`) gets exactly the skills it names, and the rest of the catalog
only with `"skills_discovery": true`; one that sends neither field gets no skills
at all (see [Agent clients that run their own tools](#agent-clients-that-run-their-own-tools-pi-codex-opencode)).

```bash
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E4B-it-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Pull the totals table out of statement.pdf and give me the quarter-over-quarter change."}],
    "skills": ["pdf"],
    "skills_discovery": false,
    "stream": false,
    "options": {"num_predict": 800}
  }'
```

Naming a skill the server does not have is a `400`. `GET /api/skills` lists what
is registered. The same two fields are accepted on `/api/chat` (Web UI) and on
`/v1/chat/completions` / `/v1/responses`.

Skills combine with your own `tools`: the built-in skill tools are merged into
the list you sent, TensorSharp answers only its own, and a call to one of *your*
tools comes back to you as usual — with whatever the model read from a skill
already folded into the conversation.

When the server starts with `--code-exec`, the same in-process loop may also use
`shell`, `read_file`, `write_file`, and `apply_patch` (on the API endpoints, for a
request that asks for skills). Those built-in
calls stay inside TensorSharp; see [Server-side agentic code execution](#server-side-agentic-code-execution)
for workspace, sandbox, network, install, and artifact behavior.

---

## 2. OpenAI-compatible API

### List Models

```bash
curl http://localhost:5000/v1/models
```

Response:
```json
{
  "object": "list",
  "data": [
    {"id": "Qwen3.5-9B-Q8_0", "object": "model", "owned_by": "local"}
  ]
}
```

### Chat Completions (non-streaming)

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

Response:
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

`usage.prompt_tokens_details.cached_tokens` follows OpenAI's standard
KV-cache-hit extension. On a follow-up turn that shares the prefix of an
earlier turn this value approaches `prompt_tokens`, which lets clients reason
about TTFT savings without enabling Debug logging on the server.

### Chat Completions (streaming)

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

Each chunk is sent as SSE:
```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"total_tokens":9,"prompt_tokens_details":{"cached_tokens":0}}}

data: [DONE]
```

The final chunk's `usage` block carries `prompt_tokens_details.cached_tokens`
just like the non-streaming response.

While a parser holds text it cannot classify yet (a Nemotron-H Reasoning-128K
thinking-off reply that opens like reasoning, until it proves to be that or the
answer), the stream
sends an SSE comment line every 15 s instead of falling silent, so a proxy's
idle timeout does not cut it. SSE clients skip it:

```
: keep-alive
```

`/v1/responses` sends the same comment, and `/api/chat/ollama` sends a chunk
with an empty message (`"message":{"role":"assistant","content":""}`, `"done":false`).

### Chat Completions with reasoning (thinking)

A model that can think (Qwen 3.5 / 3.6 / 3.8, Gemma 4, Nemotron-H, DeepSeek V4.1, ...)
answers with thinking off unless the request asks for it. Any one of these asks:

- `"think": true` (TensorSharp's and Ollama's field);
- `"chat_template_kwargs": {"enable_thinking": true}` (what llama.cpp, vLLM and SGLang read);
- `"reasoning_effort"` with a level other than `"none"` or `"off"`. This is the field the OpenAI SDKs
  send for a reasoning model, Microsoft.Extensions.AI's `ChatOptions.Reasoning` among them
  (see [.NET](#net-openai-sdk-microsoftextensionsai-and-agent-framework)). `"none"` asks not to think.

When a request sends `think` or `enable_thinking` too, that switch decides:
`"think": false, "reasoning_effort": "high"` disables optional thinking. Valid levels are
`low`, `medium`, `high` and `xhigh`, with `minimal` as an alias for `low`. The effect
depends on the model. Muse-Glimmer 1.5 distinguishes all four levels, Qwen4
maps `medium` to `high`, and GPT-OSS maps `xhigh` to `high`.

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

The reasoning comes back beside the answer, never inside `content`. A non-streamed reply
carries it as `message.reasoning_content`, and as `message.thinking`, the same text under
the name this route used first:

```json
"message": {
  "role": "assistant",
  "content": "17 × 23 = 391.",
  "reasoning_content": "17 × 20 = 340 and 17 × 3 = 51, so 340 + 51 = 391.",
  "thinking": "17 × 20 = 340 and 17 × 3 = 51, so 340 + 51 = 391."
}
```

A stream sends it as `delta.reasoning_content` chunks before the `delta.content` chunks:

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"reasoning_content":"17 × 20 = 340"},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"17 × 23 = 391."},"finish_reason":null}]}
```

These are the fields llama.cpp's server, vLLM and DeepSeek's API return, and the ones the
OpenAI .NET stack (Microsoft.Extensions.AI.OpenAI 10.4.0 and later) turns into
`TextReasoningContent`. Send an earlier turn's reasoning back as `reasoning_content` on its
assistant message; the template renders it where the model was trained to see it.

#### How long the reasoning may run

- **No output limit** (the request sends no `max_tokens` / `max_completion_tokens` / `num_predict`, and the
  server was started without `--max-tokens` / `MAX_TOKENS`): the reply is bounded only by the context window,
  and the reasoning has no budget. The model thinks as long as it does on llama.cpp's server. The repetition
  guard still ends a reasoning loop.
- **An output limit N** (the request's own, or the server's `--max-tokens`): the reasoning may use at most
  **three quarters of N** (when N is at least 512; a smaller N is not budgeted), so the answer always keeps a
  quarter. With `"max_tokens": 8000` the thinking stops at 6,000 tokens although 2,000 remain. That is why the
  reasoning can stop before your `max_tokens`. Then:
  - A family with a trained closing token (DeepSeek V4.1, Nemotron 3.5 / Omni, Qwen 3.5-3.8, GLM 5.x) closes
    its reasoning and answers in the rest of N. It finishes with `stop`, or `length` if the answer runs out too.
  - On other families the turn ends there with `finish_reason: "length"` (Ollama `done_reason: "length"`,
    Anthropic `stop_reason: "max_tokens"`, Responses `status: "incomplete"` with `max_output_tokens`). The
    server log names it `thinking_budget`.
- A smaller budget of the request's own (Anthropic `thinking.budget_tokens`) lowers the cap, and the server's
  `TS_THINKING_BUDGET` replaces it (`0` removes it). To let the model think longer, raise `max_tokens` or leave
  it out.

On a family whose JSON grammar starts at the first token (any family not listed in the
`response_format` note under [Using `openai` Python SDK with structured outputs](#using-openai-python-sdk-with-structured-outputs)),
`response_format` with `reasoning_effort` runs with thinking off, and the server logs that
once. `"think": true` with `response_format` is HTTP 400 there, as before.

### Chat Completions with JSON mode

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

Response:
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

### Chat Completions with Structured Outputs (`json_schema`)

TensorSharp.Server.Host accepts the OpenAI Chat Completions `response_format` shape, injects strict JSON instructions into the prompt, constrains decoding with a JSON grammar built from the schema (on by default; see the notes after the Python examples), and validates the final output before returning it.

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

Response:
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

### Chat Completions with Image (multimodal, OpenAI format)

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

<a id="chat-completions-with-video-deepseek-v41-qwen-38-flash-next"></a>
### Chat Completions with Video

For models that accept video, load the matching projector with `--mmproj` and send
a base64 MP4, WebM or MOV data URI in a `video_url` part. The server samples frames
in order. The model determines how to represent them.

- DeepSeek V4.1 labels each frame with its timestamp.
- [Qwen 3.8 Flash Next](../docs/models/qwen38-flash-next.md#video-input) uses the Qwen-VL video layout with increasing temporal M-RoPE coordinates.
- [Muse-Glimmer 1.5](../docs/models/muse-glimmer.md#muse-glimmer-15) groups nearby frames in pairs and labels each group with the first frame's timestamp. Version 1.0 takes still images only.
- LFM3-Omni reads the clip and soundtrack itself (see the next section).

```bash
VID_B64=$(base64 < clip.mp4 | tr -d '\n')
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"DeepSeek-V4.1-Flash-Q2_K-00001-of-00007.gguf\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"text\", \"text\": \"What happens in this clip?\"},
        {\"type\": \"video_url\", \"video_url\": {\"url\": \"data:video/mp4;base64,$VID_B64\", \"fps\": 1, \"max_frames\": 3}}
      ]
    }],
    \"max_tokens\": 200
  }"
```

Server-side sampling defaults to 1 fps and up to 16 frames. Set `VIDEO_SAMPLE_FPS` and
`VIDEO_MAX_FRAMES` to change these defaults. Per-request `fps` (greater than 0 and
at most 60) and `max_frames` (1–64) take precedence. Remote HTTP URLs are never fetched.

### Chat Completions with Images, Video and Audio (LFM3-Omni)

LFM3-Omni-2B with its projector (`--mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf`) takes images,
audio and video in one message. A `video_url` clip is saved and read by the model itself:
2 frames a second (at most 384) and its soundtrack, the way llama.cpp and Hugging Face
read it, so `fps` / `max_frames` do not apply and no frames are sampled on the host.
Without the projector (or with LFM3-1.7B) every media part is refused with HTTP 400.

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
        {\"type\": \"text\", \"text\": \"Answer the spoken question about the clip.\"}
      ]}
    ],
    \"temperature\": 0,
    \"max_tokens\": 200
  }"
```

The model sees a message's media before its text, still images before videos, then audio
clips. For speech recognition use the system prompt `Perform ASR in English.` and send the
audio alone. See [the model card](../docs/models/lfm3.md#media-input).

### Chat Completions with Tool Calling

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
        "description": "Get current weather for a city.",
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

By default the model chooses whether to call a tool. Use `"tool_choice": "required"`
to request a call to a function declared in `tools`. To select the function above,
use `"tool_choice": {"type":"function","function":{"name":"get_weather"}}`.
Missing client declarations or an unknown function name return HTTP 400.

DeepSeek V4.1, MiniMax-M3, LFM3 and models using the Qwen4 template enforce both
choices with a grammar. Qwen 3.8 Flash Next shares Qwen4's architecture ID but
uses a different template. Flash Next and the Qwen 3.5 example above validate the
choice and can still return plain text. See [tool-call constraints](../docs/structured_output_grammar.md#required-and-named-tool-calls)
for thinking and parallel calls.

With the default choice, Qwen4 and LFM3 write what they like until they open a
call, and are then [held to it](../docs/structured_output_grammar.md#calls-the-model-opens-itself):
a declared function, its required parameters, values of their types, and the
close tags.

When the model emits a tool call the response uses OpenAI-style fields:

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

Append the assistant `tool_calls` plus a follow-up `{"role": "tool", "tool_call_id": "...", "content": "..."}` message to continue the loop.

With `"stream": true` a call opens as soon as the model has written its name: one `tool_calls` delta with
`index`, `id`, `type` and `function.name` and empty `arguments`. When the call is complete, a second delta for the
same `index` carries the whole `arguments` string at once, typed by the tool's schema (arguments are not streamed
piece by piece). A call cut off after its name (`max_tokens`) or left unreadable keeps empty `arguments`, which is not
JSON, and does not make the `finish_reason` `tool_calls` (a call cut off by the budget ends the stream with
`length`): run a call only when its arguments parse. Such a call may be sent back in the history as it was received:
empty `arguments` are read as no arguments. A reply that is not streamed does not list such a call in
`message.tool_calls` at all. DeepSeek V4.1 (DSML), MiniMax M3 and Inkling 2 calls are read only when
their whole block or message is complete, so each is one delta with name and arguments, as before.

### Agent clients that run their own tools (pi, Codex, opencode)

A coding agent such as [pi](https://pi.dev) sends its own tools (`read`, `bash`,
`edit`, `write`) and executes them itself. Such a request, like every request on
`/v1/chat/completions`, `/v1/responses`, `/v1/messages` and `/api/chat/ollama` with
or without tools of its own, is rendered with the client's messages and tools only:

- **No server tools unless asked for.** The skills catalog, the skill tools, the
  `--code-exec` tools, the sub-agent tools and the MCP tools (`--mcp`, `--mcp-config`
  and the servers the Web UI turned on) are not added, and the operator's `--skill`
  selection is not applied. `"skills": ["pdf"]` offers the named skills (the rest of
  the catalog is not advertised), `"skills_discovery": true` offers the catalog, and
  either one brings the code tools when the server runs with `--code-exec`.
  `"multi_agent": true` offers delegation on a server that allows it, and
  `"mcp_servers": ["fetch"]` the tools of only the MCP servers it lists (no other server that is on, and nothing for
  a name the server does not have). Without this rule
  a pi turn carried the server's catalog and seven extra tools: its "hello" prompt grew
  from 3,798 to 6,843 tokens, and a 4B model asked to read a file called `skills_list`
  eight times before answering that it could not see the file (issue #285). A plain
  completion without tools had the same problem: PC Watch's five-engine comparison
  (2026-12-14) found TensorSharp reporting about 5,270 prompt tokens for a prompt the
  other engines counted at about 1,900, the difference being the server's skills
  catalog, instructions and tool declarations. The Web UI's `/api/chat` keeps the
  server's tools.
- **`developer` is `system`.** pi sends its instructions as a `developer` message
  for every model configured with `"reasoning": true`. Templates that know only
  `system`, such as Qwen 3.5's, used to drop that message without an error. It now
  renders as the system message, as llama.cpp does. GPT-OSS (Harmony), DeepSeek
  V4.1, MiniMax-M3, GLM-5.x and Gemma 4 keep their own handling of the role.
- **Thinking.** `"think": true` and `"chat_template_kwargs": {"enable_thinking": true}`
  are the same switch. pi sends the second in its `qwen-chat-template` thinking
  format. Without either, a `reasoning_effort` other than `none` or `off` turns thinking on (see
  [Chat Completions with reasoning](#chat-completions-with-reasoning-thinking)), so a pi model
  configured with `"reasoning": true` and no `thinkingFormat`, which sends `reasoning_effort`,
  thinks. `reasoning_effort` accepts OpenAI's `none`, `minimal` and `xhigh` too.
- **Usage is the real prompt.** With no server-side rounds in between,
  `prompt_tokens` is the size of the prompt the client sent. pi uses that number as
  its context occupancy.

A pi `models.json` (`~/.pi/agent/models.json`) for a server started with
`MAX_CONTEXT=16384 ... --max-tokens 8192`:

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

`id` is the hosted model's name as `GET /v1/models` lists it (the GGUF file name
without `.gguf`). Set `contextWindow` to the server's context length. pi starts
compacting when the context is within `compaction.reserveTokens` (16,384 by default)
of `contextWindow`, so with a 16K window lower it in pi's `settings.json`, for example
`{"compaction": {"reserveTokens": 4096}}`. When a prompt does not fit the server's
window even after old turns are removed, the server answers HTTP 400 with
`"code": "context_length_exceeded"`, which pi recognizes and handles by compacting.

[`examples/pi-coding-agent/`](../examples/pi-coding-agent/README.md) is a complete setup: it covers
Qwen3.8-27B with the DFlash2 drafter on Apple Silicon, start scripts, pi's `models.json` and
`settings.json`, an SDK program, and an end-to-end check in which pi fixes a sample project's
failing tests.

To use a repository's `chat_template.jinja` instead of the one in the GGUF, start
the server with `--chat-template-file chat_template.jinja`. Only the template text
changes; the output parser, the tool-call format the server parses and the BOS
handling stay the model family's.

The server's own one-token warm-up requests at startup are logged as
`chat.start ... origin=prefix-cache-warmup maxTokens=1` and
`chat.complete tokens=1 origin=prefix-cache-warmup ... finishReason=max_tokens`. They are
not client requests.

### Chat with Agent Skills

The same `skills` / `skills_discovery` fields work on the OpenAI surface, and on
`/v1/responses`; a request that sends neither gets no skills:

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E4B-it-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Build a spreadsheet of these figures with a chart."}],
    "skills": ["xlsx"],
    "max_tokens": 800
  }'
```

The reply is a normal `chat.completion`. On a tool-capable model family, any
built-in skill or code calls happened inside the server; the OpenAI SDK needs no
changes and sees no built-in call it cannot service. Caller-defined tools still
come back normally. Qwen 3.8 Flash Next (`qwen4exp`) supports both paths.
Families without a structured tool parser use the selected-skill inline fallback
and are not offered code tools.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="gemma-4-E4B-it-Q8_0.gguf",
    messages=[{"role": "user", "content": "Fill in this AcroForm and tell me what you set."}],
    max_tokens=800,
    extra_body={"skills": ["pdf"], "skills_discovery": False},
)
print(response.choices[0].message.content)
```

Design notes — the prompt budget, the disclosure loop and the security model —
are in [Agent Skills in TensorSharp](../docs/agent_skills.md).

### Responses API (`/v1/responses`)

`POST /v1/responses` takes the OpenAI Responses shape: `input` (a string or an
array of input items), optional `instructions`, `max_output_tokens`, `stream`,
`store`, `reasoning` (an object turns thinking on, except `{"effort": "none"}`;
`reasoning.effort` is read as the reasoning effort), `tools`, and `text.format` in place
of `response_format`.
The sampling fields are the same top-level fields as Chat Completions, and the
`skills`, `skills_discovery` and `multi_agent` fields work here too.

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

Response (abridged):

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

A reply cut off by the token budget has `status: "incomplete"` and
`incomplete_details: {"reason": "max_output_tokens"}`. With `"stream": true` the
server sends typed SSE events (`response.created`, `response.output_item.added`,
`response.output_text.delta`, … `response.completed`, or `response.failed`).

With thinking on, `output` starts with a `reasoning` item. Its `summary` holds the model's
whole reasoning as one `summary_text` part. There is no shorter summary: `summary` is the
field OpenAI's API fills and its SDKs read.

```json
"output": [
  {"id": "rs_...", "type": "reasoning", "status": "completed",
   "summary": [{"type": "summary_text", "text": "17 × 20 = 340 and 17 × 3 = 51 ..."}]},
  {"id": "msg_...", "type": "message", "status": "completed", "role": "assistant",
   "content": [{"type": "output_text", "text": "17 × 23 = 391.", "annotations": []}]}
]
```

A stream sends the reasoning item first, the way OpenAI streams a reasoning summary:
`response.output_item.added` (a `reasoning` item), `response.reasoning_summary_part.added`,
one `response.reasoning_summary_text.delta` per piece, `response.reasoning_summary_text.done`,
`response.reasoning_summary_part.done` and `response.output_item.done`. The message item
follows at the next `output_index`. `usage.output_tokens_details.reasoning_tokens` counts the
reasoning tokens. A `reasoning` item sent back in `input` before its assistant message is
that message's reasoning, as `reasoning_content` is on Chat Completions. Its `summary_text`
parts are read, or its `reasoning_text` content parts when it has no summary.

Unless the request sends `"store": false`, the finished response is kept and can
be fetched again with `GET /v1/responses/{id}` (404 once it is gone). The store
is in memory, bounded by `TS_RESPONSES_STORE_TTL_MINUTES` (default 60) and
`TS_RESPONSES_STORE_MAX_ENTRIES` (default 1000), or in Redis when the server
starts with `--redis-url` or `TS_RESPONSES_STORE_REDIS_URL`. Every request is
self-contained: `previous_response_id` is refused with HTTP 400, so send the
earlier turns in `input`.

A client running its own tool loop sends the response's output items back the same way: the
`function_call` items (one assistant turn, with the `message` and `reasoning` items before them),
then one `function_call_output` per call:

```json
"input": [
  {"type": "message", "role": "user", "content": "What's the weather in Paris?"},
  {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
  {"type": "function_call_output", "call_id": "call_1", "output": "Sunny, 22 C"}
]
```

`arguments` must be a JSON object (as text, the way it was returned); `output` is a string or an array
of `input_text` parts. Other item types without a message (`item_reference`, built-in tool calls) are
skipped with a warning in the server log. `text.format` cannot be combined with `reasoning` or
`tools` (HTTP 400).

A stream adds a `function_call` item (`response.output_item.added`, `status: "in_progress"`, its `name` and
`call_id`, empty `arguments`) as soon as the model has written the call's name. When the call is complete it gets
one `response.function_call_arguments.delta` with the whole arguments, `response.function_call_arguments.done` and
`response.output_item.done` (`status: "completed"`). A call cut off after its name ends as an item with
`status: "incomplete"` and empty `arguments`, in a response that is `incomplete`.

Message items take media content parts as well: `{"type": "input_image", "image_url":
"data:image/...;base64,..."}`, `{"type": "input_audio", "input_audio": {"data": "<base64>",
"format": "wav"}}` and, for the families that take Chat Completions [`video_url`](#chat-completions-with-video), `{"type": "input_video", "input_video": {"url":
"data:video/mp4;base64,...", "fps": 1, "max_frames": 16}}` — the embeddings API's
`input_video` part, with `video_url`'s optional sampling fields. Other families refuse
`input_video` with HTTP 400.

### .NET: OpenAI SDK, Microsoft.Extensions.AI and Agent Framework

The official `OpenAI` package, `Microsoft.Extensions.AI.OpenAI` (MEAI) and
`Microsoft.Agents.AI.OpenAI` (Microsoft Agent Framework) work against this server with
only the endpoint changed. `ChatOptions.Reasoning` asks for thinking, and the reasoning
arrives as `TextReasoningContent`, separate from the answer's `TextContent`. On a
`ChatClient` (Chat Completions) MEAI sends the level as `reasoning_effort` and reads
`reasoning_content`; on a `ResponsesClient` (Responses API) it sends `reasoning.effort`
and reads the reasoning item. Both clients, streamed or not, as an agent or as an
`IChatClient`:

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
        Instructions = "You are a helpful assistant.",
        // Sent as reasoning_effort "high": thinking on. ReasoningEffort.None turns it off.
        Reasoning = new() { Effort = ReasoningEffort.High },
    },
};
AIAgent agent = client.AsAIAgent(agentOptions);

await foreach (AgentResponseUpdate update in agent.RunStreamingAsync("Write a C# method that returns the number of days in the current month."))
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

`client.AsIChatClient()` gives the same contents from `GetStreamingResponseAsync` and
`GetResponseAsync` (a non-streamed `ChatResponse` holds one `TextReasoningContent` beside
the text). The Responses API works the same way:

```csharp
using OpenAI.Responses;

#pragma warning disable OPENAI001 // the Responses client is marked experimental
ResponsesClient responses = new OpenAIClient(new ApiKeyCredential("not-needed"), options).GetResponsesClient();
AIAgent agent = responses.AsAIAgent(agentOptions, model: "Qwen3.8-9B-Q6_K");   // or responses.AsIChatClient("Qwen3.8-9B-Q6_K")
```

Streamed Responses calls through Microsoft.Extensions.AI.OpenAI 11.0.0 need the `OpenAI`
package it was built against, 2.14.0. OpenAI 2.15.0 changed the return type of
`ResponsesClient.CreateResponseStreamingAsync`, so with 2.15.0 MEAI's streamed Responses
calls throw `MissingMethodException` before any request is sent. This is in the client
packages, not the server. Chat Completions works with both versions.

This server keeps no conversation between Responses requests (`previous_response_id` is
HTTP 400). An agent session on a `ResponsesClient` continues its second turn with
`previous_response_id` while stored output is on, so for a session of several turns turn it
off, and each turn sends its history:

```csharp
#pragma warning disable MAAI001
IChatClient chat = responses.AsIChatClientWithStoredOutputDisabled("Qwen3.8-9B-Q6_K");
AIAgent agent = new ChatClientAgent(chat, agentOptions);
```

A session on a `ChatClient` needs nothing: Chat Completions always sends the history.
[`eng/validation/OpenAISdkReasoningRepro`](../eng/validation/OpenAISdkReasoningRepro/Program.cs)
runs every one of these paths against a server and reports what each received.

### Live conversations (`/v1/realtime`)

`/v1/realtime?model=...` is a WebSocket that speaks OpenAI's Realtime protocol. The client streams the
user's microphone; the server finds where the user's turns begin and end, answers each of them, and stops
when the user talks over it. OpenAI's SDKs and Microsoft.Extensions.AI's `IRealtimeClient` /
`IRealtimeClientSession` connect to it with only the endpoint changed.

The model has to hear speech, so its audio encoder must be loaded. Three models also speak:

| | [Sophon-Realtime-4B-Flash](../docs/models/sophon-realtime.md) | [Sophon-Realtime v2 29B](../docs/models/sophon-realtime-v2.md) | [LFM3-Omni-2B](../docs/models/lfm3.md#live-conversations) |
|---|---|---|---|
| Config | [`sophon-realtime-4b-flash.json`](../config/sophon-realtime-4b-flash.json) | [`sophon-realtime-v2-29b-q4.json`](../config/sophon-realtime-v2-29b-q4.json) | [`lfm3-omni-2b.json`](../config/lfm3-omni-2b.json) |
| Good for | live conversation in Chinese and English | the same, and questions that need thought: it thinks while it speaks | a small model that also takes images and calls functions |
| End of a turn | the model judges it from the user's voice | the same | 0.5 s of silence |
| Speaks | Chinese, English | Chinese, English | 18 languages |
| Writes down what the user said | no | yes | yes |
| Sees pictures | no | yes, with `visual.safetensors` beside its ear | yes, but not tested in live conversations |
| Speaks in [voices from recordings](#voices-from-recordings-v1audiovoices) | yes | yes | no |
| Functions | weak | yes | yes, with English instructions or none |

`GET /v1/models` lists `"realtime"` among such a model's `capabilities`. A model that hears but does not speak, such as
Gemma 4 E4B with its mmproj, answers in text: its sessions have `"output_modalities": ["text"]`.

**C#**, with `Microsoft.Extensions.AI.OpenAI`. The program sends a recording as if it were a microphone and
writes the spoken answer to a file:

```csharp
// dotnet add package Microsoft.Extensions.AI.OpenAI
#pragma warning disable MEAI001, OPENAI002 // the realtime types are marked experimental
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
    InputAudioFormat = new RealtimeAudioFormat("audio/pcm", 24000),     // 16-bit little-endian mono, both ways
    OutputAudioFormat = new RealtimeAudioFormat("audio/pcm", 24000),
    VoiceActivityDetection = new VoiceActivityDetectionOptions { Enabled = true, AllowInterruption = true },
    TranscriptionOptions = new TranscriptionOptions { SpeechLanguage = "zh" },   // names the conversation's language
});

// The microphone: 20 ms at a time, silence included, for as long as the session lasts. Here a file, then silence.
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
        // The user speaks: stop playing what is left of the reply (the server has stopped making it).
    }
    else if (message is ErrorRealtimeServerMessage error)
    {
        Console.WriteLine($"error: {error.Error?.Message}");
    }
    else if (message.Type == RealtimeServerMessageType.ResponseDone)
    {
        break;   // one answer is enough for a sample; a conversation goes on
    }
}
stop.Cancel();
await microphone;
```

`ffmpeg -i question.wav -f s16le -ac 1 -ar 24000 question.pcm` makes the recording, and
`ffplay -f s16le -ar 24000 reply.pcm` plays the answer. Functions run by themselves with
`client.AsBuilder().UseFunctionInvocation().Build()`, as in a chat.

**Python**, with OpenAI's SDK:

```python
# pip install "openai[realtime]"
import asyncio, base64
from openai import AsyncOpenAI

async def main():
    client = AsyncOpenAI(base_url="http://localhost:5000/v1", api_key="not-needed")
    pcm = {"type": "audio/pcm", "rate": 24000}          # 16-bit little-endian mono
    async with client.realtime.connect(model="Sophon-Realtime-4B-Flash-Q8_0") as server:
        await server.session.update(session={
            "type": "realtime",
            "instructions": "You are a voice assistant. Keep your answers short.",
            "audio": {
                "input": {"format": pcm, "turn_detection": {"type": "semantic_vad"}},
                "output": {"format": pcm, "voice": "chelsie"},
            },
        })

        async def microphone():                         # 20 ms at a time, silence included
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
                    pass                                # stop playing what is left of the reply
                elif event.type == "error":
                    print("error:", event.error.message)
                elif event.type == "response.done":
                    break                               # one answer is enough for a sample
        talking.cancel()

asyncio.run(main())
```

What a client has to do itself:

- **Keep streaming.** The end of a turn is found in the silence after it, so send the microphone's silence too.
- **Stop its loudspeaker** on `input_audio_buffer.speech_started`. The server sends speech faster than it is played,
  so the client holds some of the reply when the user begins to talk over it.
- **Cancel the echo.** What the loudspeaker plays must not come back through the microphone, or the model hears
  itself. Headphones do, or the platform's echo cancellation.
- **Name the language** if it knows it: `audio.input.transcription.language`, or `audio.output.language`
  (TensorSharp's own field, which asks for no transcripts). A session that names none finds out from the speech. With
  `"audio": {"output": {"language": "auto"}}` the model is told each time to answer in the language it has just heard:
  for a user who changes it, or whose instructions and functions are in another one.

**The session** (`session.update`; every field may change at any time and holds from the next reply on):

| Field | Values |
|---|---|
| `type` | `realtime`, or `transcription` (nothing is answered; only for a model that writes down what it hears) |
| `instructions` | the system prompt. Without it, the model's own for spoken conversations, where it has one |
| `output_modalities` | `["audio"]` (speech and its transcript; the default of a model that speaks) or `["text"]` |
| `audio.input.format`, `audio.output.format` | `{"type": "audio/pcm", "rate": 24000}` (16-bit little-endian mono; the default), `audio/pcmu`, `audio/pcma` |
| `audio.input.turn_detection` | see below |
| `audio.input.transcription` | `{}` or `{"language": ...}`: the loaded model writes down what the user says, whatever `model` names; `null` for no transcripts |
| `audio.output.voice` | one of the model's voices (`GET /v1/models`), [those from recordings](#voices-from-recordings-v1audiovoices) too: its name, or `{"id": ...}` |
| `audio.output.language`, `.temperature`, `.seed` | TensorSharp's own: the conversation's language (a code, or `auto`) and the sampling of the speech |
| `tools`, `tool_choice`, `parallel_tool_calls` | the client's functions; `auto`, `none`, `required` or `{"type": "function", "name": ...}` |
| `reasoning.instructions` | TensorSharp's own: what a model that thinks while it speaks (Sophon-Realtime v2) is told for its thoughts, such as the date or the user's name. Without it they get `instructions` |
| `max_output_tokens` | a number or `"inf"` |
| `truncation` | `auto` (the default) or `disabled`: whether old turns leave the model's view. Sophon-Realtime keeps the last 8 turns or 2 minutes of speech, as its own server does; with every model the older half goes once the conversation fills 60% of the context window |
| `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, … | TensorSharp's own: the sampling of the text, as in [Sampling Options](#5-sampling-options) |

**Turn detection:**

| `turn_detection` | The user's turn ends |
|---|---|
| `{"type": "server_vad"}` | when the model judges that they have finished, where it can (Sophon-Realtime); else after 0.5 s of silence |
| `{"type": "server_vad", "silence_duration_ms": 700}` | after that much silence |
| `{"type": "semantic_vad", "eagerness": "low" \| "medium" \| "high" \| "auto"}` | when the model judges so, and after 8, 4 or 2 s of silence at the latest (`auto`: the model's own limit). A model that cannot judge waits for 1, 0.5, 0.3 or 0.5 s of silence |
| `null` | when the client says so: `input_audio_buffer.commit`, then `response.create` |

`create_response: false` finds the turns without answering them, `interrupt_response: false` lets a reply go on while the
user speaks, `threshold` (0 to 1, for a noisy room) and `prefix_padding_ms` belong to `server_vad`.

**Client events:** `session.update`, `input_audio_buffer.append` / `commit` / `clear`, `conversation.item.create` /
`retrieve` / `truncate` / `delete`, `response.create` (also `"conversation": "none"` with an `input` of its own, for a
response beside the conversation) and `response.cancel`. **Server events** have OpenAI's names and shapes.

`response.create` is refused while a reply is being given, but not after that reply has called a function: then it waits
for the reply's end, and several that wait get one answer together. For a reply that called several functions, send all
their results first and then one `response.create`: an answer that has begun does not know of results that come later.

A reply that the user cut short ends with a `response.done` of status `cancelled` and reason `turn_detected`. The
conversation keeps the part of it that the server reckons was heard, supposing that the client plays what it gets at
once, one reply after the other. A client that knows better says so with `conversation.item.truncate`.

**Pictures.** A model that sees takes pictures in the user's messages, as data URLs:

```json
{"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
  {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRg..."}]}}
```

The model reads a picture as soon as it comes. One without words belongs to what the user says next: send it, and the
user can ask about it aloud. Words can also stand beside it, as `input_text` in the same message; `response.create` then
asks for the answer, as after any typed message. A picture is refused with an `error` event if it is not a
`data:image/...;base64,` URL (pictures are not fetched), if it cannot be read, if it has fewer than 32 pixels on a side, or
if the model does not see. `conversation.item.retrieve` gives the picture back; the other events show only
`{"type": "input_image"}`. When old turns leave the model's view (`truncation`), their pictures go with them. Pictures
without words count as part of the turn that follows them, but only the last four in a row: each before those is a turn.

**Transcripts.** With `audio.input.transcription` in the session, what the user said comes in
`conversation.item.input_audio_transcription.delta` and `.completed`. A reply does not wait for it. Sophon-Realtime v2 sends
the first words while the user still speaks, for the `item_id` that `input_audio_buffer.speech_started` named, and the rest
after the reply's first sound, or at once where there is no reply. LFM3-Omni begins the transcript only then. The transcript in
`.completed` is made from the whole turn and can differ from the deltas put together: show it in their place.
Sophon-Realtime-4B-Flash answers with `.failed` and the code `transcription_not_supported`.

Differences from OpenAI's service:

- Only the loaded model answers; another name is HTTP 404 `model_not_found`. The key is not checked.
- The beta protocol (`OpenAI-Beta: realtime=v1`, `modalities`, `input_audio_format`, …) is refused with the new name of
  the field. WebRTC, SIP and `/v1/realtime/client_secrets` are not offered.
- Refused with an `error` event: stored `prompt`s, a `speed` other than 1, `idle_timeout_ms`, pictures that are not data
  URLs, and tools other than functions. Accepted without effect, with a warning in the server's log: `noise_reduction`,
  `tracing`, `include`, `reasoning.effort` and `.summary`, a picture's `detail`, and a transcription's `prompt`,
  `keywords`, `languages` and `delay`.
- A page may connect from the server's own origin or from the same machine; any other origin is HTTP 403.
- As on the other routes, a preset's sampling wins over the request's unless the server runs with
  `--sampling-precedence request`.

[`eng/validation/MeaiRealtimeProbe`](../eng/validation/MeaiRealtimeProbe/Program.cs) runs conversations, interruptions,
functions, transcripts and manual turns against a server with Microsoft.Extensions.AI's client and reports how long each
answer took.

### Voices from recordings (`/v1/audio/voices`)

[Sophon-Realtime](../docs/models/sophon-realtime-v2.md#voices-from-recordings), v2 and the 4B, speaks in a voice that was
made from 3 to 12 seconds of a recording. **Use only your own voice, or one whose owner agreed.**

```bash
# Make a voice
curl http://localhost:5000/v1/audio/voices \
  -F name=Anna -F consent=true -F audio_sample=@anna.wav

# Speak with it
curl http://localhost:5000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "DuplexJev-27B-Q4_K_M", "input": "Good morning!", "voice": "Anna"}' -o morning.wav

# List the voices of the loaded model: its own, and those from recordings, which have a created_at
curl http://localhost:5000/v1/audio/voices

# Delete the voice
curl -X DELETE http://localhost:5000/v1/audio/voices/Anna
```

The answers to the first, the third and the last:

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

| Field of the form | Value |
|---|---|
| `name` | the voice's name, and its `id`: 1 to 40 letters of any script, digits, spaces, hyphens, dots, apostrophes and underscores, beginning with a letter or a digit. Case does not matter. A name that another voice has is refused |
| `consent` | `true`: you state that the voice is your own, or that its owner agreed. OpenAI's service takes the id of a recorded consent here |
| `audio_sample` | the recording, up to 64 MB: WAV, MP3 or Ogg Vorbis, and other formats that the platform decodes. One person speaks clearly, in a quiet room. It has at least 3 seconds; of a longer one the first 12 are used |

What cannot become a voice is HTTP 400 with the reason: a recording that is too short, too quiet, damaged or cannot be
read, a name that is taken, no `consent`, a 101st voice, or a loaded model that makes no voices. `DELETE` is HTTP 404 for a
voice that was not made from a recording. A web page of another origin can neither make nor delete voices: HTTP 403.

The name works wherever a voice is chosen: `voice` on `/v1/audio/speech`, `audio.voice` on `/v1/chat/completions` and
`/v1/responses`, `audio.output.voice` on `/v1/realtime`, and `speech.voice` on [`/api/chat`](#spoken-replies-speech). The
`/v1` routes also take OpenAI's `{"id": "Anna"}`. A voice that is deleted finishes the reply it is speaking.

The recording is not kept. The voice is a list of numbers in `~/.tensorsharp/voices.json`, which only the user who runs the
server can read; TensorAgent has a file of its own in its data folder. Several servers can use the file at the same time
(with `voices.json.lock` beside it they take turns to change it), and what one of them or you change in it holds without a
restart. If a server cannot make sense of the file, it logs `voices.unreadable` and leaves the file as it is: no voice can
be made or deleted until you fix or delete it. Of two voices with one name it uses the first and logs `voices.repeated`. A
voice that was made with v2 works with the 4B, and the other way round.

The pages use two routes of their own. `POST /api/voices` takes `name`, `consent` and the file as `recording`, and answers
`{"name": "Anna", "speechOutput": {...}}`; `DELETE /api/voices/{name}` answers `{"speechOutput": {...}}`. `speechOutput` is
that of [`/api/models`](#spoken-replies-speech).

### Sub-agents (`multi_agent`)

On a family that renders tool declarations and has a tool parser (every chat
family except Mistral 3, Hunyuan Dense and DiffusionGemma), the Web UI's `/api/chat`
requests, and requests to `/v1/chat/completions`, `/v1/responses`, `/v1/messages` and
`/api/chat/ollama` that send `"multi_agent": true`, are offered five coordination
tools — `spawn_agent`, `wait_agent`, `send_input`, `close_agent` and `list_agents` —
whether or not skills or `--code-exec` are enabled. The model decides whether to delegate. Like the skill
tools, these calls are executed inside the server, so the client still receives
one ordinary completion; usage totals include the children's tokens.

Each child runs on the same loaded model with its own conversation. It starts
from the parent's system/developer instructions and its assigned task, not the
parent transcript, and it copies rather than shares KV state (the parent's
shared prefix is checkpointed so siblings can restore it). `explorer` and
`reviewer` children are read-only; a `worker` is read-only too unless the server
starts with `--agents-allow-worker-tools`. Client-defined tools are never passed
to a child. Each child has a private workspace populated from its explicit
`input_files`; independent child tools can run concurrently. `depends_on` queues
dependent subtasks until their sibling prerequisites succeed. Changed files are
exported separately for parent review and integration. Built-in child workers
use file tools; the parent runs commands because current sandbox profiles do not
guarantee private-workspace read confinement for child shells. See
[task graphs and permissions](../docs/multi_agent.md) for the spawn fields and limits.

On the API endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`,
`/api/chat/ollama`) a request is single-agent unless it sends `"multi_agent": true`;
on the Web UI's `/api/chat`, delegation is on unless the request sends
`"multi_agent": false`:

```bash
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3.5-9B-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Split this review across the three modules and summarize the findings."}],
    "multi_agent": true,
    "max_tokens": 400
  }'
```

On the Web UI, `true`, an omitted field or a non-boolean value follows the server
policy; on the API endpoints only `true` asks for delegation. A
request cannot enable delegation on a server started with `--no-multi-agent` (or
`TS_NO_MULTI_AGENT`), raise its limits, or enable worker tools. Requests with a
`json_object` / `json_schema` `response_format` (or `text.format`), and
`/v1/chat/completions` requests with
`"tool_choice": "none"`, are not offered the coordination tools. The
server limits are `--agents-max-concurrent` (3), `--agents-max-count` (8),
`--agents-max-depth` (2), `--agents-max-rounds` (8), `--agents-max-generations`
(48), `--agents-timeout` (180 s) and `--agents-max-result-chars` (8000). On the
Web UI stream, `wait_agent` progress carries a snapshot of every agent (see
[Web UI SSE](#4-web-ui-sse-apichat)). No latency, quality or delegation-rate
measurements are published; the design and the validation harness are described
in [Multiple agents](../docs/multi_agent.md).

### Jev typed decisions (`/v1/systemone`)

When the hosted model is DiffusionGemma, `POST /v1/systemone` answers typed
questions about a `state` — `noul` (a probability of true), `choice` and `score`
— from the label logits of one denoising step instead of generated text.
`state` may be a string, a JSON object or an array, and `images` adds up to 8
inline images (base64 or `data:` URLs) when the server loaded the vision tower.
`jev-latest` and `jev-preview` are aliases for the loaded model. The preset below
downloads the Q4_K_M model and the vision shard and binds `127.0.0.1:5000` on
`ggml_cuda`; override `--backend` for other hardware:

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

Response shape:

```text
{"model": "diffusiongemma-26B-A4B-it-Q4_K_M.gguf",
 "answers": {
   "department": {"type": "choice", "choice": ..., "probabilities": {"billing": ..., "technical": ..., "sales": ...}, "confidence": ...},
   "urgent": {"type": "noul", "noul": ...},
   "severity": {"type": "score", "score": ..., "legend": {"0": "No impact", "1": "Minor inconvenience", "2": "Service unusable"}, "probabilities": {"0": ..., "1": ..., "2": ...}, "confidence": ...}},
 "usage": {"input_tokens": ..., "output_tokens": ...},
 "diagnostics": {"engine": "tensorsharp", "steps": 1, "images": 0, "seed": 42, ...}}
```

The other request fields are `instructions`, `samples` (1-32, or `"auto"`, the
default), `auto_max`, `auto_threshold`, `chunk_rows` and `chunk_prompt`; `steps`
must be 1 and `think` 0. A request allows up to 64 questions with 2 to 26
alternatives each. Errors use `{"error": {"message", "type"}}`: 415 for a
content type other than `application/json`, 400 for malformed JSON, 413 over the
body cap (8 MiB, `TS_JEV_MAX_BODY_MB` 1-64), 422 for a request that fails
validation, 404 for an unknown `model`, 503 when no DiffusionGemma model (or, for
images, no vision tower) is loaded, and 529 with `Retry-After: 1` when
`TS_JEV_MAX_PENDING` (default 32) requests, the running one included, are already
admitted; requests run one at a time. Image bytes are stored
under the upload limits, so they can also answer 413 or 507. The
[Jev guide](../docs/models/jev.md) covers the probability semantics, image
input, `TS_JEV_MAX_CANVAS` chunking and validation.

### Text-model LoRA adapters (`lora`, `/v1/loras`)

A loaded text-LoRA adapter is chosen per request with `"lora": "<name>"` on
`/v1/chat/completions` or `/v1/responses`. It applies to that request only;
omitted, `null` or `"none"` is the base model. Only the `nemotron_h`,
`mistral3`, `hunyuan-dense`, `qwen3` and `qwen35` / `qwen35moe` (Qwen 3.5, 3.6 and 3.8)
families on a single device apply adapters, with
the `cpu`, `ggml_cpu`, `ggml_cuda` or `cuda` backend (Nemotron on every
projection outside the routed experts: Mamba2 `ssm_in`/`ssm_out`, attention
q/k/v/output, dense `ffn_up`/`ffn_down`, the shared experts, the latent
`ffn_latent_down`/`ffn_latent_up`, the router and the LM head; Qwen on the
full-attention layers' q/k/v/output, the dense `ffn_gate`/`ffn_up`/`ffn_down`
and an untied LM head, not on the Gated DeltaNet layers' projections or the
experts). Any other model,
backend or multi-GPU mode, an unknown name, or an adapter with a module the
loaded model cannot apply (such as a routed expert, `*_exps`) gets a 400 before
any streamed output; an adapter is never applied in part.

Adapters are files in the operator's LoRA directory, `--loras-dir <dir>` (or
`TS_LORAS_DIR`), in either of two forms. Both name each target after the base
GGUF's tensor with a `.lora_a` / `.lora_b` suffix (for example
`blk.0.attn_q.weight.lora_a` `[rank, in]` and `blk.0.attn_q.weight.lora_b`
`[out, rank]`); TensorSharp resolves `attn_q/k/v` and `ffn_gate/up` to the
projections it fuses at load.

- A llama.cpp GGUF adapter (`.gguf`), as `convert_lora_to_gguf.py` writes it:
  `general.type = adapter`, `adapter.type = lora`, alpha from
  `adapter.lora.alpha` (a FLOAT32 value, as llama.cpp reads it; any other type is
  refused), F32/F16/BF16/Q8_0 factors. Its `general.architecture` must
  match the loaded model, or the base GGUF's own label as in llama.cpp (so a `llama`
  adapter fits a Mistral 3 base whose GGUF says `llama`).
- A `.safetensors` file, with `r` and `lora_alpha` (and `use_rslora`) from an
  `adapter_config.json` beside it, or from the safetensors metadata keys `rank` /
  `alpha`.

In either form an alpha of 0, or none, means scale 1, with or without `use_rslora`,
which is how llama.cpp reads `adapter.lora.alpha`; the adapter is then listed with
`alpha` equal to `r`.

A PEFT adapter as trained (`adapter_model.safetensors`, tensors named
`base_model.model...lora_A.weight`) is refused with a pointer to llama.cpp's
converter: `python convert_lora_to_gguf.py <peft_adapter_dir> --base <hf_base_model_dir>`
writes the `.gguf` to use. So are DoRA, `fan_in_fan_out`, `alpha_pattern`,
`rank_pattern`, `modules_to_save`, `trainable_token_indices`, trained biases (`bias`
other than `"none"`, `lora_bias`), `layer_replication`, activated LoRA
(`alora_invocation_tokens`, the older `invocation_string`, or `adapter.alora.*` in a
GGUF), the PEFT LoRA variants (`kasa_config`, `arrow_config` or `use_bdlora` set to
anything but null or false; `velora_config` and `monteclora_config` load, as PEFT applies
both as plain LoRA at inference), an `init_lora_weights` that rewrites the base weights
(`"pissa"`, `"pissa_niter_<N>"`, `"olora"`, `"corda"`, `"astra"`, `"loftq"`, `"lora_ga"`),
whose adapter applies on top of the rewritten weights unless PEFT converted it on save
(`save_pretrained(..., path_initial_model_for_weight_conversion=...)`, which LoftQ does not
support), a `use_dora`, `use_rslora`, `fan_in_fan_out` or
`lora_bias` that is not `true` or `false` (PEFT would read `1` or `"true"` as on), any
tensor that is not a factor, an alpha that is negative or not a finite number (never
replaced by the rank), and a factor that holds NaN or infinity or overflows once
`alpha / r` and `scale` are folded in.

Every adapter at the top level of the directory is loaded at startup, after the
model, under its file name without the extension. A file that does not load is
logged with the reason and skipped.

```bash
dotnet TensorSharp.Server.Host.dll --model mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf \
  --backend ggml_cuda --loras-dir /srv/loras

# Load one more from the directory at runtime. "path" is relative to --loras-dir
# (an absolute path is accepted only inside it); "config" and "scale" are optional.
curl -X POST http://localhost:5000/v1/loras \
  -H "Content-Type: application/json" \
  -d '{"name": "math-v2", "path": "math/math-v2.safetensors", "scale": 0.8}'
# {"id":"math-v2","rank":16,"alpha":32,"modules":96,"summary":"lora math-v2: math-v2.safetensors (r=16, alpha=32, modules=96) config=adapter_config.json"}

# List them; "in_flight" counts the requests running with each one right now, and
# "applicable" says whether the loaded model can apply it ("reason" says why not).
# GET /v1/models lists the same "applicable" / "reason" under "loras".
curl http://localhost:5000/v1/loras

# Use one for a single request
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf", "lora": "math-v2", "messages": [{"role": "user", "content": "Integrate x^2."}]}'

# Unload it; requests already running with it finish with it
curl -X DELETE http://localhost:5000/v1/loras/math-v2
```

`POST /v1/loras` loads (or, under a name already loaded, reloads) one adapter:

| Field | Rule |
|---|---|
| `name` | 1-64 letters, digits, `.`, `_` or `-`, starting with a letter or digit; not `none` in any case |
| `path` | An existing `.safetensors` or `.gguf` adapter inside `--loras-dir`, relative to it |
| `config` | Optional `.json` file inside `--loras-dir`; without it an `adapter_config.json` beside the weights is used (a `.gguf` adapter carries its own alpha and reads none) |
| `scale` | Optional finite number that multiplies `alpha / r` |

Every error uses the OpenAI shape
`{"error": {"message", "type", "param", "code"}}`, with `type`
`"invalid_request_error"`, or `"server_error"` for a 5xx:

| Status | When |
|---|---|
| 403 (`code: "lora_loading_disabled"`) | The server was started without `--loras-dir` / `TS_LORAS_DIR`. Earlier builds accepted any server path here. |
| 400 (`param: "path"` or `"config"`) | The path does not name an existing file of the right type inside the directory. Missing, outside, `..`, a directory, or a link that leaves the directory all get the same message, so it does not reveal what exists on the server. |
| 400 (`param: "path"`) | The file is there but does not load: `LoRA adapter '<path>' could not be loaded: <reason>`. The reason names tensors, dtypes, shapes or an alpha, or says the file is truncated or could not be read, and never includes a server path. A failure reading the file that nothing anticipated says only that. The full exception goes to the server log. |
| 503 / 500 (`code: "lora_load_failed"`) | The load failed on the server's side: 503 when host or device memory ran out for the adapter's factors, whether reading the file or binding it to the loaded model; 500 when binding it failed in a way nothing anticipated (a model unloaded during the load, say). The message says only that, never the exception or a server path; the full exception goes to the server log. Nothing is registered. |
| 400 (`code: "lora_not_applicable"`) | The adapter loads but the loaded model cannot apply all of it, a target the model does not have included (whatever its layer number); the same message, plus `unsupported_modules` (layers collapsed, e.g. `blk.{0-27}.attn_output.weight`; a layer number too large to collapse is listed as written). Nothing is registered. |
| 400 (`param: "name"` / `"scale"`) | An invalid name, or a scale that is not a finite number |
| 409 (`code: "lora_limit_reached"`) | 32 adapters are already loaded. Unload one first; reloading a loaded name is always allowed. |
| 404 (`code: "lora_not_found"`) | `DELETE` of a name that is not loaded |

A chat or responses request that names an adapter it cannot run with gets the
same shape with `param: "lora"`: `code: "lora_not_found"` for a name that is not
loaded, or `"lora_not_applicable"` with `unsupported_modules`. It is answered
before any output, `"stream": true` included.

The routes have no authentication, like the rest of the server. Keep the LoRA
directory writable only by the operator: the checks follow links, but cannot see
one swapped in between the check and the read, or a hard link. An embedding
server (`--embeddings`) refuses `--loras-dir` and answers `POST /v1/loras` with
its embedding-mode 400.

### Utilities

```bash
# Live inference load of the loaded model's engine: requests processing,
# waiting for a batch slot, and completed
curl http://localhost:5000/api/queue/status

# Legacy Ollama protocol version (hard-coded to 0.1.0; not the TensorSharp release version)
curl http://localhost:5000/api/version

# Hosted model + supported backends + default settings
curl http://localhost:5000/api/models
```

`/api/models` returns the single hosted GGUF (and projector if any), the loaded backend name, the list of available backends, the resolved architecture, the effective context window (`contextTokens`, with the model file's own window in `modelContextTokens`), whether a vision encoder is loaded (`visionReady`), the configured default `max_tokens`, the `skills` block described under [Skills](#skills-apiskills), `speechOutput` (`available`, `voices`, `reason`, `cloning`: whether `/api/chat` can give a spoken reply, and whether the model makes voices from recordings, see [Spoken replies](#spoken-replies-speech)), and `spokenTurns` (whether a recording sent without words is the user's turn, which the model answers; else it is a file that a client asks about in words). When the hosted model generates video it also returns a `video` object — `family` (`"ltx-2.5"`, `"minimax-h3"`, `"wan"`), `supportsAudio`, `supportsImageConditioning`, `supportsEndImageConditioning`, `supportsKeyframeConditioning`, `defaultPreviewFrames`, `supportsReferenceConditioning`, `maxReferenceImages` — and `null` otherwise. That block is how a client learns whether to offer a first frame, a last frame, or up to N references without pattern-matching an architecture string: the same three images are three references on MiniMax-H3's Ref2VA checkpoint and an illegal request on FL2VA. Likewise an `image` object when it makes pictures — `family` (`"qwen_image"`, `"minimax-h3-image"`), `supportsEdit`, `supportsMask`, and `minimumArea` (the smallest output area it makes pictures at as trained, 0 for none; 4,194,304 for MiniMax-H3-Image) — and `null` otherwise; the Web UI and TensorAgent's page know an image model by it. The model entry in `/api/tags`, `/v1/models`, and `/api/show` always reports the file actually launched with `--model`. If a CUDA backend is missing from `supportedBackends`, the host did not detect a usable NVIDIA driver/device or GGML CUDA initialization path at startup; the direct `cuda` backend still needs cuBLAS discoverable when inference runs. If `ggml_vulkan` is missing, the native GGML bridge was not built with Vulkan enabled or no Vulkan 1.3 device/driver was found. If `mlx` is missing, the host did not detect a usable Apple Silicon MLX runtime.

---

## 3. Anthropic-compatible API (`/v1/messages`)

`POST /v1/messages` takes Anthropic's Messages API request and returns its `message` object, or its
event stream with `"stream": true`, so the official `anthropic` SDKs and tools built on them can talk to
the hosted model. `POST /v1/messages/count_tokens` counts a request's input. No API key is checked (pass
any value; the SDKs require one), and the `anthropic-version` / `anthropic-beta` headers are accepted and
not needed.

```bash
curl http://localhost:5000/v1/messages \
  -H "content-type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Qwen3VL-8B-Instruct-Q4_K_M",
    "max_tokens": 256,
    "system": "You are a helpful assistant.",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

Response:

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

### The request

| Field | Handling |
|---|---|
| `model` | Must name the hosted model, as on the OpenAI routes: its file name, with or without `.gguf`. Any other name is a 404 `not_found_error`. The reply echoes the name sent. |
| `max_tokens` | The output limit (an integer of at least 1); `--max-tokens` fills it in when it is absent and caps it when the server pins it. |
| `system` | A string or an array of `text` blocks, rendered as the system message. |
| `messages` | `user` / `assistant` turns. A string, or content blocks: `text`; `image` with a `base64` source; `document` with a `text` / `content` source or a base64 PDF (its text is extracted, up to 1,000 pages), after its `title` and `context`; `search_result`; `tool_use` (assistant); `tool_result` (user; a string or blocks, images included; `is_error` results read "Error: ..."); `thinking` (assistant, sent back as the turn's reasoning). `redacted_thinking`, Anthropic server-tool blocks, and `url` / `file` sources cannot be read by a local model and are skipped with a warning in the server log. |
| `cache_control` | On any block: a prompt-cache breakpoint, as on the OpenAI routes. Prefix reuse is automatic either way. |
| `tools` | Custom tools: `name`, `description`, `input_schema`. Anthropic-defined tools (`web_search_…`, `bash_…`, `text_editor_…`, `computer_…`, `code_execution_…`, ...) cannot run on a local model and are left out (logged). |
| `tool_choice` | `{"type": "auto" \| "any" \| "tool" \| "none"}`, `name` for `tool`, and `disable_parallel_tool_use`. Validated and enforced as the OpenAI route enforces `tool_choice` and `parallel_tool_calls`: grammar-constrained on DeepSeek V4.1, MiniMax-M3, LFM3 and models using the Qwen4 template; on the others `any` / `tool` are validated but not enforced (the model decides whether to call). `disable_parallel_tool_use` returns at most the first call on every family. |
| `thinking` | `{"type": "enabled", "budget_tokens": n}` or `{"type": "adaptive"}` turns reasoning on; `{"type": "disabled"}` and no field leave it off. `budget_tokens` caps the reasoning on the families whose reasoning the pipeline can budget. Without it the reasoning may use three quarters of `max_tokens`, and `budget_tokens` can only lower that (see [How long the reasoning may run](#how-long-the-reasoning-may-run)). |
| `stop_sequences` | Strings that end the reply; the one that matched is returned in `stop_sequence`. |
| `temperature`, `top_p`, `top_k` | Sampling, as on the other routes. TensorSharp's own fields (`min_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, ...) are read too. |
| `stream` | Anthropic's event stream (below). |
| `skills`, `skills_discovery`, `multi_agent`, `lora` | TensorSharp extensions, as on `/v1/chat/completions`. A request gets none of the server's tools unless it asks, with or without `tools` of its own (see [Agent clients that run their own tools](#agent-clients-that-run-their-own-tools-pi-codex-opencode)). |
| `mcp_servers` | The names of this server's MCP servers whose tools the request wants, as on `/v1/chat/completions`: the request gets only the listed servers' tools. Anthropic's server objects (`{"type": "url", ...}`) are ignored. |
| `metadata`, `service_tier`, `container`, ... | Ignored. |

Not supported: a final assistant message used as a prefill (the chat templates close every assistant turn
they render, so the model would start a new reply; the request is a 400 rather than an answer to a
different question — an empty final assistant message is dropped), structured `output_format`, and the
Batches, Files, Skills (Anthropic's) and Admin APIs.

### The reply

`content` holds a `thinking` block (with thinking on), then the `text`, then one `tool_use` block per call
(`id` `toolu_...`, `name`, `input`). A reply with nothing to say still has one empty `text` block.
`stop_reason` is `end_turn`, `tool_use`, `max_tokens` (the output limit, a spent thinking budget or the
repetition guard ended it) or `stop_sequence`. In `usage`, `input_tokens` counts the prompt tokens that were
computed and `cache_read_input_tokens` those reused from the prefix cache (their sum is the prompt);
`cache_creation_input_tokens` is always 0. A `thinking` block's `signature` is a hash of its text: sent back,
the block is read as that turn's reasoning and the signature is not checked.

### Streaming

```bash
curl -N http://localhost:5000/v1/messages \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model": "Qwen3VL-8B-Instruct-Q4_K_M", "max_tokens": 256, "stream": true,
       "messages": [{"role": "user", "content": "Say hi."}]}'
```

```text
event: message_start
data: {"type":"message_start","message":{"id":"msg_01...","type":"message","role":"assistant","model":"...","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,...}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":12,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":3}}

event: message_stop
data: {"type":"message_stop"}
```

Reasoning streams as a `thinking` block (`thinking_delta` events, then a `signature_delta` before its
`content_block_stop`); each tool call is a `tool_use` block that starts (`content_block_start` with the
tool's `name` and `id`) as soon as the model has written the name, and whose whole `input` arrives as one
`input_json_delta` when the call is complete. A call cut off after its name is a block with no input, and the
message's `stop_reason` is then `max_tokens`, not `tool_use`. `ping` events keep an idle stream open. `message_start` is sent when the first output
is ready, so a prompt that does not fit the context is still an HTTP 400; a failure after that ends the
stream with `event: error` (`{"type": "error", "error": {"type": "api_error", ...}}`).

### Tool use

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:5000", api_key="not-needed")
tools = [{"name": "get_weather", "description": "Get the current weather for a city.",
          "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
messages = [{"role": "user", "content": "What's the weather in Paris?"}]

reply = client.messages.create(model="Qwen3VL-8B-Instruct-Q4_K_M", max_tokens=512, tools=tools, messages=messages)
while reply.stop_reason == "tool_use":
    messages.append({"role": "assistant", "content": reply.content})
    messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": block.id, "content": "Sunny, 22 C"}   # run the tool here
        for block in reply.content if block.type == "tool_use"]})
    reply = client.messages.create(model="Qwen3VL-8B-Instruct-Q4_K_M", max_tokens=512, tools=tools, messages=messages)
print(reply.content[0].text)
```

### Thinking

```python
reply = client.messages.create(
    model="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002", max_tokens=4096,
    thinking={"type": "enabled", "budget_tokens": 2048},
    messages=[{"role": "user", "content": "What is 17 * 23?"}])
print(reply.content[0].thinking)   # the reasoning
print(reply.content[1].text)       # the answer
```

### Counting tokens and listing models

```bash
curl http://localhost:5000/v1/messages/count_tokens \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model": "Qwen3VL-8B-Instruct-Q4_K_M", "messages": [{"role": "user", "content": "Hello"}]}'
# {"input_tokens": 9}

curl http://localhost:5000/v1/models -H "anthropic-version: 2023-06-01"
# {"data": [{"type": "model", "id": "Qwen3VL-8B-Instruct-Q4_K_M", "display_name": "...", "created_at": "..."}],
#  "has_more": false, "first_id": "...", "last_id": "..."}
```

`count_tokens` renders the request (system, messages, tools, thinking) through the hosted model's chat
template and counts it. It counts what the client sent, which is what `/v1/messages` renders unless the
request asks for the server's own tools (`skills`, `skills_discovery`, `multi_agent`, `mcp_servers`): their
declarations and instructions are left out of the count. `GET /v1/models` and `GET /v1/models/{id}` answer in Anthropic's shape when the request carries
an `anthropic-version` header (the Anthropic SDKs always send it) and in OpenAI's otherwise; `created_at`
is the model file's modification time.

### Errors

Errors use Anthropic's envelope and status codes: 400 `invalid_request_error` (a malformed request, a
prompt longer than the context, an unsupported prefill), 404 `not_found_error` (another model), 413
`request_too_large`, 429 `rate_limit_error`, 503 `overloaded_error`, 500 `api_error`.

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: Input should be greater than or equal to 1."}}
```

### Clients with their own model names

Agent clients that name Anthropic's models must be pointed at the hosted id. For Claude Code, for
example: `ANTHROPIC_BASE_URL=http://localhost:5000`, any `ANTHROPIC_API_KEY`, and `ANTHROPIC_MODEL`,
`ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL` and `ANTHROPIC_DEFAULT_HAIKU_MODEL` all
set to the hosted id. Such a client's system prompt and tool list run to tens of thousands of tokens, so the
hosted model needs a matching context window, and the client's own server tools (web search and the like)
are not available.

`eng/api-compat-e2e.py` drives these routes and the OpenAI ones through the official SDKs against a running
server, including a request shaped like such a client's (beta headers, `metadata`, cache-marked system and
tool-result blocks, server tools mixed with custom ones).

---

## 4. Web UI SSE (`/api/chat`)

This is the protocol the bundled chat UI uses; documented here so external Web
UIs can plug into the same endpoint. Every event is a JSON object delivered as a
single `data: ...` SSE frame.

When the hosted model is DiffusionGemma, this endpoint uses whole-message
replacement frames for live denoising previews. Ollama/OpenAI compatibility
endpoints keep their append-oriented response shapes and receive only final text.

### Chat Sessions

The Web UI flow is session-scoped: every browser tab creates its own session at
load time and attaches the `sessionId` to every `/api/chat` request, so each
tab gets isolated tracked conversation history. Request KV blocks and prefix
reuse are owned by the inference engine. The Ollama and OpenAI-compatible
endpoints share the service's intrinsic compatibility history.

```bash
# Create a fresh session (returns its id; only the Web UI flow needs this)
curl -X POST http://localhost:5000/api/sessions
# {"sessionId":"a3b1c2..."}

# Dispose a session and clear its tracked history. Engine request KV blocks are
# released independently. The default session (__default__) cannot be removed;
# the call returns 404 if the id is unknown.
curl -X DELETE http://localhost:5000/api/sessions/a3b1c2...
```

Reusing the same `sessionId` across `/api/chat` requests preserves tracked
history and lets the engine reuse matching prompt-prefix blocks on the next
turn (the `kvReusedTokens` / `kvReusePercent` fields on the terminal SSE frame
report how much was reused). Omit `sessionId` or pass `null` to use the shared
`__default__` Web UI session. Pass `newChat: true` to clear tracked history
before the next request without disposing the session.

### Steering an active response

The browser composer remains usable during reasoning or answering. Sending a
new instruction interrupts the current response and continues from its partial
answer and the new message; **Stop** interrupts without sending guidance.

For a custom standalone Web UI client, send a new `/api/chat` request with the
same dedicated `sessionId`, `replaceActive: true`, and your current `messages`
including the last user instruction. Retain the partial assistant content you
want the replacement to use. The service cancels the prior producer and queued
replacements, then waits for generation, transcript and tool cleanup before
preparing the new prompt. `replaceActive` on the shared default session returns
HTTP 400; obtain a dedicated ID from `POST /api/sessions` first.

TensorAgent's loopback endpoint uses `steer: true` with a final user message and
reconstructs accepted conversation history after the interrupted turn unwinds.
It may emit `steeringMessages` containing that canonical message list before
generation frames. This app-specific field is separate from the standalone
`replaceActive` contract; OpenAI/Ollama APIs have no equivalent steering flag.

### Streaming Chat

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

Event shapes:

| Event field(s) | When | Meaning |
|---|---|---|
| `token` | each generated token (or parsed content chunk when `think`/`tools` are active) | streaming content |
| `replace`, `diffusionStep`, `diffusionTotal`, `preview` | each DiffusionGemma denoising preview and final replacement | replace the whole assistant message body instead of appending a token |
| `replace` alone | when text already streamed as the answer proves to be reasoning (Nemotron-H Reasoning-128K closing a reasoning block its thinking-off prompt had closed) | the whole answer of the turn so far, every round included; it follows the `thinking` frame that carries the reasoning, and later `token` frames append to it |
| `thinking` | each parsed reasoning chunk (only when the model emits one) | streaming chain-of-thought |
| `knowledgeSources` | after citation normalization on a selected-knowledge request | authoritative source identity/location objects for citations used in the final answer |
| `replace`, then `knowledgeCitationRepairs` | when a selected-knowledge answer needs a supported local citation repair | replace the complete answer and report the repair count; this also applies outside DiffusionGemma |
| `tool_calls` | when the model emits a caller-defined tool call | array of `{name, arguments}`; built-in skill/code calls are executed in process instead |
| `tool_progress`, `tool`, `text`, `seconds`, `detail`, `agents` | while an in-process skill/code/agent call is being written or run | transient live activity: phase is `writing`, `running`, or `finished`; the bundled Web UI keeps only a bounded current tail and clears it on `finished`. While `wait_agent` is `running`, `agents` is a snapshot of every sub-agent in the request (`agent_id`, `parent_id`, `task`, `agent_type`, `status`, `tool`, `tool_status`, `detail`, `result`, `error`); otherwise it is `null` |
| `skill_step`, `agent_id`, `skill`, `detail`, `ok`, `round`, `files` | after each in-process skill, code or agent tool call finishes | completion metadata for the tool, target and result; `agent_id` names the agent that made the call (`/root` for the main conversation); produced artifacts appear as optional `{name, bytes, url}` entries in `files` |
| `artifact_verified`, `files` | once, when a routed deliverable workflow (such as a PowerPoint request) proves its output | the one deliverable that passed the host's structural checks, as a single `{name, bytes, url}` entry; `skill_step.files` stays empty on those requests so provisional files are never offered |
| `audio`, `sampleRate` | a spoken reply (`speech`, below), between the turn's other frames as the speech is made (during a tool's run too) | base64 PCM16 little-endian mono, one 80 ms speech frame (or the codec's tail at the end) at `sampleRate` Hz |
| `notice`, `code`, `detail` | before `done`, when a spoken turn's speech stopped or its audio could not be written | `code` `speech_failed`: the speech stopped (`detail` is the reason; the text turn is whole, and what was spoken is kept); `speech_not_saved`: no WAV, so no `audioUrl`. `notice` is the English sentence |
| `done`, `tokenCount`, `elapsed`, `tokPerSec`, `aborted`, `truncated`, `error`, `sessionId`, `promptTokens`, `kvReusedTokens`, `kvReusePercent` | last frame | terminal summary: `tokenCount` counts every token the turn generated (reasoning, tool calls and answer, across all rounds), `elapsed` is the turn's wall-clock seconds including tool runs, and `tokPerSec` is the decode speed; `truncated` is true when the max-tokens budget ended the answer (not the user; `aborted` covers that) |

Sample terminal frame:

```
data: {"done":true,"tokenCount":187,"elapsed":2.143,"tokPerSec":87.23,"aborted":false,"truncated":false,"error":null,"sessionId":"a3b...","promptTokens":512,"kvReusedTokens":420,"kvReusePercent":82.0}
```

Sample skill-step frame:

```
data: {"skill_step":"skills_read","agent_id":"/root","skill":"pdf","detail":"references/forms.md","ok":true}
```

Sample code-progress and artifact frames:

```
data: {"tool_progress":"writing","tool":"shell","text":"{\"command\":\"python","seconds":0,"detail":null,"agents":null}
data: {"tool_progress":"running","tool":"shell","text":"writing report.xlsx\n","seconds":2.1,"detail":"python · 1.8 KB code","agents":null}
data: {"tool_progress":"finished","tool":"shell","text":"","seconds":2.4,"detail":null,"agents":null}
data: {"skill_step":"shell","agent_id":"/root","skill":null,"detail":null,"ok":true,"round":2,"files":[{"name":"report.xlsx","bytes":18432,"url":"/api/code/artifacts/7f2.../report.xlsx"}]}
```

Sample sub-agent snapshot while `wait_agent` runs:

```
data: {"tool_progress":"running","tool":"wait_agent","text":"","seconds":3,"detail":null,"agents":[{"agent_id":"/root/api_review","parent_id":"/root","task":"Review the API layer for migration risks...","agent_type":"reviewer","status":"running","tool":"read_file","tool_status":"completed","detail":"src/api.cs","result":null,"error":null}]}
```

Sample retraction, after a tool round's text proved to be reasoning (the
earlier round's preamble stays, the reasoning moves to the reasoning box):

```
data: {"thinking":"Okay, the user wants to know how many lines are in notes.txt. ..."}
data: {"replace":"To determine the number of lines, I will read the file.\n\n"}
data: {"token":"The file has 7 lines."}
```

Sample DiffusionGemma preview frame:

```
data: {"replace":"A refined draft of the whole answer","diffusionStep":12,"diffusionTotal":48,"preview":true}
```

Use `kvReusedTokens` / `kvReusePercent` in the same way as the Ollama
`prompt_cache_hit_*` and OpenAI `usage.prompt_tokens_details.cached_tokens`
fields - they all measure the same thing (prompt tokens served from cached KV
state: the session's prior turn, or a system/tool prefix shared across
conversations).

<a id="spoken-replies-speech-lfm3-omni"></a>
### Spoken replies (`speech`)

A model that speaks (LFM3-Omni with its mmproj, which carries the speech
decoder, or Sophon-Realtime with its talker) can say its reply aloud while it writes it. `/api/models` reports
whether the loaded model can:

```json
"speechOutput": { "available": true, "voices": ["female", "male"], "reason": null, "cloning": null }
```

`voices` lists the default first (`chelsie`, `brand` on Sophon-Realtime-4B-Flash; `chelsie` on v2); `reason`
says why not when `available` is false (a model without speech output, or one
loaded without its speech decoder). `cloning` is `null` unless the model makes
[voices from recordings](#voices-from-recordings-v1audiovoices). Sophon-Realtime v2 does; here with
one such voice, which `voices` lists after the model's own:

```json
"speechOutput": { "available": true, "voices": ["chelsie", "Anna"], "reason": null,
                  "cloning": { "leastSeconds": 3, "mostSeconds": 12, "voices": ["Anna"] } }
```

`leastSeconds` and `mostSeconds` say how much of a recording a voice is made from.

Ask for a spoken reply with `speech`: `true` (the default voice), or
`{"voice": "...", "language": "..."}` (both optional; `language` is the speech's
language code, such as `en`, `zh` or `fr`; without it, the language the user's
last message is written in by its script, Latin letters meaning English. On
Sophon-Realtime it is the language of the model's own prompt too, and the model
is not told when the user changes theirs, as it is without a `language`).
A spoken turn is the request's text turn: whatever the same request runs
without `speech` (reasoning with `think`, `skills` and the catalog, the host's
code tools, `tools`, knowledge, sub-agents, every round of the tool loop) it
runs, with the same frames, and the model's TTS speaks the answer text of each
round, sentence by sentence (Sophon-Realtime word by word), as it is written (the
text before a tool call when the call begins). Reasoning, tool calls and tool results are never spoken, nor
are fenced code, table rows, emoji, markdown markers, a host note in the answer
(`_(...)_`) or an inline code span of 40 characters or more; a URL is said as
its host, a path of three or more parts as its last name. Every spoken turn,
in every language, is spoken from its text this way, so its prompt is the text
turn's (no speech line in the system prompt) and a conversation that switches
speech on and off keeps reusing its cached prefix.

```bash
curl -N -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "sessionId": "a3b1c2...",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "speech": {"voice": "female"}
  }'
```

The answer arrives in the ordinary `token` frames (and `thinking`,
`tool_progress`, `skill_step` frames as in a text turn) and the speech in
`audio` frames between them; the `done` frame adds `audioId`, `audioUrl` (the
whole turn's speech as a 24 kHz mono 16-bit WAV under `/uploads/`, named by when
it was spoken) and `audioSeconds`:

```
data: {"token":"The capital "}
data: {"audio":"AAAAQADA/38...","sampleRate":24000}
data: {"token":"of France is Paris."}
data: {"audio":"...","sampleRate":24000}
data: {"done":true,"tokenCount":41,"elapsed":2.9,"tokPerSec":19.3,"aborted":false,"truncated":false,"error":null,"sessionId":"a3b...","promptTokens":44,"kvReusedTokens":0,"kvReusePercent":0.0,"audioId":"audio_5f0c...","audioUrl":"/uploads/speech-20261119-101500-5f0c1a2b3c4d4e5f8a9b0c1d2e3f4a5b.wav","audioSeconds":3.36}
```

If the speech fails, the text turn still completes and one `notice` frame
before `done` says so (`code` `speech_failed`, `detail` the reason). A model
that cannot speak refuses `speech` with HTTP 400 and its reason
(`{"code": "speech_unavailable", "error": "..."}`); so does a voice the model
does not have, and a `speech` that is not `true` or an object of `voice` /
`language`. A stopped reply (Stop, or a new prompt that replaces it, during a
tool round too) stops its speech, writes no WAV and has no `audioId`.

Keep the reply in the history with its `audioId` (and `audioUrl`, which the
bundled pages use to show a player and a download): sent back on the assistant
message, `{"role": "assistant", "content": "<transcript>", "audioId": "audio_5f0c..."}`
renders the turn as its text, which the session matches to the tokens it
generated, tool rounds included, as for a text turn, so the next turn (spoken or
not) reuses the cached prompt through it. A spoken turn is kept for an hour in
memory, for the model load that made it; an unknown id renders as its text too,
and the server log says so once.

The bundled Web UI shows a **Speak replies** switch (and a voice picker) only
when `speechOutput.available`; it plays the `audio` frames as they arrive, and
leaves an `<audio>` player and a **Download audio** link in the bubble when the
reply is done. TensorAgent's chat does the same, with **Save audio** going
through the app's save picker.

When `cloning` is not `null`, both pages have the button **＋ My voice** beside
**Speak replies**. It opens the dialog **Voices from recordings**: record a
voice there (up to 12 seconds) or choose a file, name it, and confirm that it is
your own voice or that its speaker allowed you to use it. The dialog also deletes
voices. Recording silences a reply that is being spoken, so that it is not heard in it.
A browser gives its microphone only to a page on `localhost` or over HTTPS;
a file can be chosen anywhere.

### Voice calls

[A call with the chat's agent](../docs/voice_calls.md) is held by the page. It uses four routes: a live conversation on
[`/v1/realtime`](#live-conversations-v1realtime) for the voice, `/api/chat` for the agent's work, and the two below. The
bundled pages do it in [`voice.js`](../TensorSharp.Chat/WebUi/voice.js).

`/api/models` says whether the loaded model can be called, and whether it can then have the agent work:

```json
"calls": { "available": true, "agent": true, "reason": null }
```

**`POST /api/voice/call`** says how to hold a call in a chat. The body has the chat's choices as `/api/chat` takes them, and
what the voice should know of the user; every field is optional:

```bash
curl -X POST http://localhost:5000/api/voice/call \
  -H "Content-Type: application/json" \
  -d '{"mcp_servers": ["playwright"], "voice": "chelsie", "now": "2027-01-04T09:30:00-08:00", "language": "zh-CN"}'
```

| Field | |
|---|---|
| `skills`, `skills_discovery`, `mcp_servers` | what the agent will have in this chat: the voice is told what it can ask for |
| `voice` | one of the model's voices |
| `now` | what the user's clock shows; without it, the server's |
| `language` | the language of the page. The voice answers in the one it hears; this one is for words that show none, such as a web address |
| `messages` | the chat so far, as `/api/chat` takes it: `role`, `content` and, for what a call added, `call` (see below) |

The answer has all that the page needs:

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

- Open `url` as a WebSocket, send `session` in the first `session.update`, and add each of `items` with a
  `conversation.item.create`. They tell the voice what was said in the chat (the last ~3,000 letters of it), as an account:
  with the chat's messages as its own, it learns from them to say that something is done and to ask nobody.
- When the model calls `ask_agent`, answer with `agent.started` and send the request to `/api/chat` in the user's name, with
  `"call": "task"` on the message. Messages of what was said on the call carry `"call": "said"`: the agent then reads them as an
  account of the conversation and not as its own words.
- While it works, answer `check_agent` with `agent.working`. `{done}` is what the agent has done so far: the `skill_step` frames
  of its turn, such as `write file: count.py; shell: python count.py`, or `nothing yet`. `{now}` is what it is doing: that it
  runs something and for how long (a `running` frame of `tool_progress`), that it prepares a step which has not begun
  (`writing`), that it thinks and nothing is running, or that it writes its answer. Do not give the voice the agent's
  `thinking`: it then says that something is done which the agent only means to do. `TensorSharpVoice.progress()` in
  `/voice.js` makes both from the frames.
- When that turn is over, give the voice its answer: a `function_call` item for `check_agent` that you make up, its
  `function_call_output` with `agent.finished`, and a `response.create`. Give it `agent.cut` instead if the turn's `done` frame
  has `"truncated": true`, since the reply then reached its limit before the work was done, and `agent.failed` after an error.
  The words in braces, such as `{answer}`, are for you to fill in.
- `agent` is `null` if the model calls no functions in a spoken conversation; the session then has no instructions and no
  functions. `sees` says whether it takes pictures.
- A model that cannot be called is HTTP 409 with the reason in `error`.

**`POST /api/chat/add`** says more to a turn that is running, without starting it anew:

```bash
curl -X POST http://localhost:5000/api/chat/add \
  -H "Content-Type: application/json" \
  -d '{"sessionId": "a3b1c2...", "text": "And two bottles of soy sauce, please."}'
```

It answers `{"read": true}` once the agent has read it, which it does between two steps of its work, or `{"read": false}` when
the turn ended without it (or none was running): then send it as the next message. A `sessionId` that names no chat is HTTP
404.

A step can take minutes, and a browser does not wait that long for an answer. With an `id` of your own in the body, one that no
other addition has, the answer is `{"read": null}` if neither has happened after 20 seconds: send the same request again. The
same `id` is the same addition, which the agent reads once, so it can also be sent again after a lost connection.

### File Uploads (`/api/upload`) — images, video, audio, text, PDF

```bash
# Upload a file (multipart form; the first file in the form is used)
curl -X POST http://localhost:5000/api/upload -F "file=@report.pdf"
```

Every response carries `ok, file, url, mediaType, fileName`; the media type is
classified by file extension (image / video / audio / pdf / text). `file` is
the server-assigned filename inside the upload directory. The client then
references that `file` name in the next `/api/chat` request —
images via `imagePaths`, a video via `isVideo: true` + its extracted frames in
`imagePaths` + the video itself in `videoFilePaths` (a family that reads the clip,
LFM3-Omni, samples it and hears its soundtrack; the others use the frames), audio via
`audioPaths`, and text content by inlining the returned `textContent` into the message.

**PDF documents** get a two-stage treatment:

- **Born-digital PDF** (has a selectable text layer): the text is extracted and
  returned in `textContent`, with `renderedAsImages: false`, `pageCount`,
  and `extractedPageCount`. The extracted text is returned in full; the final
  rendered prompt is checked against the loaded model's actual context window.
  `truncated` is always `false` for extracted text. Legacy truncation/count
  fields remain present as nullable compatibility fields; uploads are no longer
  tokenized just to populate them.
  Inline it into the chat message the way the bundled UI does:

```bash
curl -N -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{
      "role": "user",
      "content": "[File: report.pdf]\n<textContent from the upload response>\n[End of file]\nPlease analyze the attached PDF document and summarize its content.",
      "textFilePaths": ["<file from the upload response>"]
    }],
    "maxTokens": 500
  }'
```

- **Scanned / image-only PDF**: if a vision-capable model is loaded (`--mmproj`
  present or the model has a built-in vision encoder), pages are rendered to
  images and returned like video frames (`renderedAsImages: true`, `frames[]`,
  `frameUrls[]`); pass the `frames` names as `imagePaths` on the next
  `/api/chat` request. Without a vision model the response instead carries
  `needsVision: true` plus a `warning` asking for a restart with a
  vision-capable model.

Set the `TS_PDF_MAX_PAGES` environment variable to cap the number of PDF pages
read (default `0` = all pages).

Uploads land in `uploads/` beside the binary (or `TENSORSHARP_UPLOAD_DIR`).
`--upload-max-mb` caps each client-supplied file (default 500; a larger file gets
HTTP 413; `POST /api/upload`'s request-body limit follows the cap and never drops
below 500 MB, while every other route keeps a 500 MB body limit, so a base64
attachment inside JSON tops out near 375 MB), `--upload-quota-mb` bounds the whole directory (off by default; HTTP
507 when exhausted) and `--upload-ttl-hours` deletes files older than that (off
by default). The same limits cover base64 attachments sent to the chat endpoints
and Jev images.

### Skills (`/api/skills`)

Manage the Agent Skills registry. Two shapes of the same data are served: the
OpenAI-flavoured `/v1/skills` (list + one skill, read-only) and the Web UI
`/api/skills` (adds load errors, bundled-file reads, rescan, upload and delete).

```bash
# Everything the server has registered, plus the directories that looked like a
# skill and failed to load, plus whether uploads are accepted at all.
curl http://localhost:5000/api/skills

# One skill, with the SKILL.md body under "instructions".
curl http://localhost:5000/api/skills/pdf

# One bundled file as plain text (nested paths bind whole).
curl http://localhost:5000/api/skills/pdf/files/references/forms.md

# Re-scan the configured roots without restarting; returns the /api/skills shape.
curl -X POST http://localhost:5000/api/skills/rescan

# OpenAI-shaped equivalents.
curl http://localhost:5000/v1/skills
curl http://localhost:5000/v1/skills/pdf
```

`/api/skills`:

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

`/v1/skills` wraps the same objects as `{"object": "list", "data": [...]}`.
`allowScripts` says whether `skills_run` is enabled (`--skills-allow-exec`),
`discovery` is the server's default for `skills_discovery`, and `roots` lists the
directories scanned, in precedence order: first `skills/` beside the binary,
which is where uploads are installed and is always scanned first, so a skill
there shadows a same-named skill elsewhere; then the `--skills-dir` values (or
`TS_SKILLS_DIR`) or, by default, every existing `.agents/skills` from the
server's working directory up to the Git root (nearest first). `kind` is one of
`script` / `reference` / `asset` / `manifest` / `other`, and `origin` is
`discovered` for a skill found by scanning a configured directory or
`installed` for one in `skills/` beside the binary (uploaded here or placed
there) — only the latter can be deleted. `warnings`
carries anything that loaded despite being out of spec (a `name` that disagrees
with its directory, a description over the 1024-character limit).

Installing and removing:

```bash
# Upload a .zip of the skill folder (pdf/SKILL.md) or of its contents
# (SKILL.md at the archive root). "overwrite" replaces an installed skill of
# the same name; without it, a name clash is a 409.
curl -X POST http://localhost:5000/api/skills \
  -F "file=@pdf.zip" \
  -F "overwrite=true"

# Response: the installed SkillObject, exactly as the list returns it.

# Remove an installed skill.
curl -X DELETE http://localhost:5000/api/skills/pdf
# {"removed":true}
```

Uploads are validated before anything lands: every ZIP entry is resolved through
the same path guard that confines the model's own reads (so `../../authorized_keys`
is rejected rather than written), size is enforced on the decompressed stream
rather than on the entry's declared length, and the archive is refused if it
holds more than 4096 files, expands past 64 MB for one file or 256 MB in total,
or expands more than 200x. An archive containing several skill directories is
refused rather than silently installing one of them.

Errors follow the server-wide convention: `/api/*` returns `{"error": "..."}`
and `/v1/*` returns `{"error": {"message": "...", "type": "invalid_request_error"}}`.

`GET /api/models` reports whether any of this is available:

```json
"skills": { "enabled": true, "installable": true, "allowScripts": false, "count": 7 }
```

The field is `null` when the server has skills disabled, which is how the Web UI
decides whether to show the skills control at all. `allowScripts` is `true` only
when the server started with `--skills-allow-exec` (or `TS_SKILLS_ALLOW_EXEC`).

### Qwen-Image-2.1 Text-to-Image

Launch `TensorSharp.Server.Host` with `--config config/qwen-image-2.1.json`.
See the [Qwen-Image-2.1 guide](../docs/models/qwenimage21.md) for downloads,
CLI commands and model-specific defaults.

```bash
curl --fail-with-body http://localhost:5000/api/image-generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cat beside a blue vase, soft daylight","width":2048,"height":2048,"steps":40,"cfg":1,"seed":42}'
```

The response contains `ok`, `url`, `width`, `height` and `elapsedSeconds`.
`/api/image-generate/stream` accepts the same JSON and emits SSE denoising
progress (`imageGenerate: true`) and a final `done: true` result. Use the existing
image-edit routes below for reference-conditioned editing. Set both dimensions
in multiples of 32. Omitting dimensions selects native 2048×2048 for generation,
or approximately the same area at the first reference's aspect ratio for editing.
`targetArea: 1048576` selects approximately 1K output with automatic aspect ratio;
explicit dimensions take precedence. Starting the server with both `--width` and
`--height` (multiples of 32) replaces that default for every generation or edit
request that sends neither `width`/`height` nor its own `targetArea`; either flag
alone leaves image sizes unchanged. The bundled Web UI sends no size, so these
flags set the size of its generated pictures (they also set the default video
size). An edit request with `keepSourceSize: true` returns the first image's exact
width and height instead, sampled at about its own area and aspect ratio, at least
1 megapixel and at most the area it would otherwise use; the Web UI sends it with every edit, so an
edit of an edit keeps its size. It cannot be combined with `width`/`height`, and
`/api/image-generate` refuses it. Editing references are conditioned at
approximately 1 megapixel each, or the output area if smaller.

Omitted `steps`/`cfg` select 40 Euler steps and CFG 1, following the released
2.1 model's recommendation, unless a startup LoRA plug-in supplies its own recipe
(see [LoRA plug-ins](#qwen-image-21-lora-plug-ins) below). CFG 1 needs one
transformer prediction per step; `negativePrompt` takes effect only with explicit
CFG above 1, which also runs a negative prediction. For faster drafts, request 1024×1024 or explicitly select
25 steps, as in the official ComfyUI workflow; fewer steps can change quality.
The [model guide](../docs/models/qwenimage21.md) records the official scheduler
settings, source links and measured validation.

### Image Editing (`/api/image-edit`, Qwen-Image-2.1)

When the hosted `--model` is a Qwen-Image-2.1 DiT GGUF (architecture
`qwen_image`), image+prompt turns go to the image-edit endpoints instead of
`/api/chat`:

```bash
# One-shot edit (multipart). steps=0 / cfg=0 mean auto (40 steps / CFG 1, or the
# startup LoRA plug-in's recipe).
# Repeat the image part for multiple references.
curl -X POST http://localhost:5000/api/image-edit \
  -F "image=@photo.png" \
  -F "prompt=Replace the background with a sunny beach" \
  -F "steps=0" -F "cfg=0" -F "seed=42"
```

Response:

```text
{"ok": true, "url": "/uploads/edit-<guid>.png", "width": ..., "height": ..., "elapsedSeconds": ...}
```

Without explicit `width` / `height` (and no server `--width`/`--height` default),
the output keeps the first reference's aspect ratio at approximately 2048×2048
pixels of area.

`seed` (default 0) keys the initial noise. An edit's noise also depends on the
pictures it is given, so editing a picture at the seed and size it was generated
with does not start from that picture's own noise; the same pictures and settings
still give the same result. A server started with `TS_QWEN21_EDIT_NOISE=seed`
draws edits from the seed alone, as stable-diffusion.cpp does.

A JSON body `{ "imagePaths": ["<file from /api/upload>"], "prompt": "...",
"steps": 0, "cfg": 0, "seed": 42 }` is also accepted (`imagePaths` lists the
server filenames of previously uploaded files, in reference order; the older
single `imagePath` field still works; absolute paths inside the
upload directory are still accepted for older clients). The
streaming variant emits SSE progress with live denoising previews:

```bash
curl -N -X POST http://localhost:5000/api/image-edit/stream \
  -H "Content-Type: application/json" \
  -d '{"imagePath": "<file from /api/upload>", "prompt": "Replace the background with a sunny beach", "seed": 42}'
```

Per-step events look like
`{"imageEdit": true, "step": 2, "total": 40, "image": "data:image/png;base64,...", "width": ..., "height": ...}`
(the `image` preview snapshot appears on throttled steps, up to 8 per edit),
followed by a final
`{"done": true, "url": "/uploads/edit-<guid>.png", "width": ..., "height": ..., "elapsedSeconds": ...}`.
Requests against a model that does not edit images return 400. Picture requests
(generation and editing, every route) wait their turn in one queue and run one at a
time, in the order they arrived; a request whose client goes away while it waits
leaves the queue without running.

### MiniMax-H3-Image editing

With `--config config/minimax-h3-image.json` the same routes edit with MiniMax-H3-Image:
up to 16 reference pictures, which the prompt names `<Picture 1>`, `<Picture 2>`, ... in
the order the request lists them (`imagePaths`, or the multipart `image` parts). See the
[MiniMax-H3-Image guide](../docs/models/minimax-h3-image.md#editing) for what each
picture becomes and the measured costs.

```bash
curl -X POST http://localhost:5000/api/image-edit \
  -F "image=@cabin.png" -F "image=@mug.png" \
  -F "prompt=Put the black mug from <Picture 2> on the table in front of the cabin in <Picture 1>." \
  -F "width=2048" -F "height=2048" -F "seed=7"
```

- Six steps at guidance 1, as for text to image: a `cfg` above 1 or a `negativePrompt` is
  refused.
- Size: `width`/`height` (multiples of 32, at most 20 megapixels), or `keepSourceSize`
  (`<Picture 1>`'s exact size), or `<Picture 1>`'s aspect ratio at `targetArea` (the
  default 2048×2048 area). A size under 2048×2048 is sampled on a 2048×2048-area canvas of
  the same aspect and resized back, as MiniMax's pipeline does.
- `referenceFloor` (opt-in, 256–1024): the short side below which the pictures are scaled
  up before the encoders read them (unset: 1024, MiniMax's own). A smaller picture keeps
  its own size down to the floor, which makes an edit with small reference photos much
  faster at some risk to the result; 512 is the tested value. `/api/models` reports the
  values a model takes as `image.referenceFloor` (`{ "min": 256, "max": 1024 }`, or null for a
  model that takes none, which refuses the field with 400). See
  [docs/models/minimax-h3-image.md](../docs/models/minimax-h3-image.md#reference-floor-opt-in).
- `reuseReferenceKv` (opt-in, approximate, `true`/`false`): the pictures' attention keys and
  values are computed at the first step only, and every later step computes only the
  prompt's and the new picture's rows against them; a later step costs about its share of
  the rows, at some risk to the result. The kept keys and values take about 1 MB of device
  memory a reference row; an edit they do not fit runs without the reuse and logs why.
  `/api/models` reports `image.reuseReferenceKv` (true where the loaded model and its
  backend take it: ggml_cuda, ggml_metal or ggml_cpu on one device); elsewhere the field is
  refused with 400, as on `/api/image-generate`. See
  [docs/models/minimax-h3-image.md](../docs/models/minimax-h3-image.md#reference-kv-reuse-opt-in-approximate).
- `reuseTextEncoderKv` (opt-in, approximate, `true`/`false`): the server keeps the text
  encoder's keys and values for the picture rows of its last edits, and an edit that
  presents the same pictures (or the same first pictures) computes only its prompt's rows
  against them. On `ggml_metal` that runs without the field wherever the kept rows give a
  fresh encode's bits (the conditioning and the picture are byte for byte the same); the
  field also reuses the rows that do not. On `ggml_cuda` and `ggml_cpu` no kept row is
  exact, so only an edit that sends the field reuses them (and keeps its own). The kept
  rows are host memory (0.4 MB a picture row: 1.25 GiB for three pictures; two edits, at
  most 2 GiB). `/api/models` reports `image.reuseTextEncoderKv` (true where the loaded model
  and its backend take it: the GGML backends, not `--backend cuda`); elsewhere the field is
  refused with 400, as on `/api/image-generate`. See
  [docs/models/minimax-h3-image.md](../docs/models/minimax-h3-image.md#the-text-encoders-picture-rows).
- `seed` draws, from one CPU torch generator in MiniMax's order, each reference's VAE
  sample, then the picture's noise, then each reference's noise.
- Refused before anything runs, with the reason: more than 16 references, a reference with
  a side under 32 pixels (400), and an edit whose references make its text encoding or a
  denoising step need more than the device's free memory (507, as any request the device
  cannot hold; the message names the rows and suggests fewer or smaller references).

A mask limits the edit to a selection of `<Picture 1>`, with the same fields as Qwen-Image's
(`maskPath` from `/api/upload`, `maskMode` `grayscale`|`alpha`, `maskInvert`, `maskFeather`,
`maskCrop`, `maskCropPadding`; or a `mask` file on the multipart route). Every unselected
pixel comes back as `<Picture 1>`'s own bytes and the result has its size; the other
pictures stay references ([how it works](../docs/models/minimax-h3-image.md#masked-edits)):

```bash
curl -N -X POST http://localhost:5000/api/image-edit/stream \
  -H 'Content-Type: application/json' \
  -d '{"imagePaths": ["<shop.png from /api/upload>", "<lamp.png from /api/upload>"],
       "maskPath": "<selection.png from /api/upload>", "maskFeather": 8, "keepSourceSize": true,
       "prompt": "Hang the brass lamp from <Picture 2> above the door of <Picture 1>, inside the selected area.", "seed": 42}'
```

For a picture with alpha, `"maskPreserveSourceAlpha": true` keeps its alpha exactly (a
recolor that keeps the silhouette), and `"maskForegroundMattePath": "<coverage.png from
/api/upload>"` takes the alpha inside the selection from an opaque grayscale PNG at the
picture's size (black transparent, white opaque). Both need a mask and exclude each other;
the matte is a JSON field only, and multipart takes `maskPreserveSourceAlpha`. The RGB a
file stores under fully transparent pixels never reaches the model. Qwen-Image-2.1, whose
VAE is RGBA, already edits alpha in a plain masked edit
([transparent pictures](../docs/models/qwenimage21.md#transparent-pictures)).

### OpenAI image routes (`/v1/images/generations`, `/v1/images/edits`)

The loaded image model (MiniMax-H3-Image or Qwen-Image-2.1) also answers the OpenAI image
routes in the shapes SGLang serves them, so MiniMax's own `examples/t2i.py` and
`examples/edit.py` work unchanged against `--url http://localhost:5000`.

```bash
curl --fail-with-body http://localhost:5000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A red paper lantern in a snowy courtyard","size":"2048x2048","seed":7,"response_format":"b64_json"}'

curl --fail-with-body http://localhost:5000/v1/images/edits \
  -F "image=@reference1.png" -F "image=@reference2.png" \
  -F "prompt=Hang <Picture 2> on the wall behind the hosts of <Picture 1>." \
  -F "size=2048x2048" -F "seed=1234" -F "response_format=b64_json"
```

| Field | Meaning |
|---|---|
| `prompt` | required |
| `size` | `WIDTHxHEIGHT` (multiples of 32) or `auto`; omitted is the image routes' automatic size |
| `seed` | integer; picture *i* of `n` uses `seed + i` |
| `n` | 1 to 10 pictures, made one after another |
| `response_format` | `url` (default: a `/uploads/...` link) or `b64_json` |
| `output_format` | `png` only |
| `num_inference_steps`, `guidance_scale`, `negative_prompt` | the image routes' `steps`, `cfg` and `negativePrompt`, checked by the model alike |
| `image` (edits, repeated; `image[]` too) | the references, in `<Picture n>` order |
| `mask` (edits) | one mask file for `<Picture 1>`, for a model that takes masks; OpenAI's convention, transparent pixels are edited (a mask with no transparent pixel is read as grayscale: white edits, black keeps) |

Other fields SGLang clients send (`model`, `generator_device`, `quality`, `user`, ...) are
accepted and ignored. The answer is `{"created": ..., "data": [{"b64_json": "..."} | {"url":
"..."}], "output_format": "png", "size": "WxH"}`; errors use OpenAI's envelope
(`{"error": {"message": ..., "type": "invalid_request_error"}}`).

### Qwen-Image-2.1 LoRA plug-ins

LoRA plug-ins are chosen when the server starts, with the same `--lora`,
`--lora-scale` and `--lora-config` flags as the CLI. The set applies to every
generation and edit request; per-request LoRA selection is not implemented.

```bash
# A step-distillation plug-in: its recipe (8 steps, CFG 1) becomes the default
# for every image request. Weights download and are hash-checked on first use.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/qwen-image-2.1.json \
  --lora config/lora/qwen-image-2.1-pruna-8step.json

# Omitted (or 0) steps / cfg select the plug-in's recipe
curl --fail-with-body http://localhost:5000/api/image-generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A cat beside a blue vase, soft daylight","width":1024,"height":1024,"seed":42}'
```

A request's `steps` and `cfg` still override the recipe. A plug-in with a
schedule runs only the step counts it defines, so any other `steps` value is
refused with the supported counts named (the Pruna 8-step plug-in supports 8).
Style and editing plug-ins carry no recipe, so omitted values keep the model
defaults (40 steps, CFG 1). Repeat `--lora` to stack plug-ins and use
`--lora-scale` for strength. At startup the server logs
`LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): ...`, and refuses a plug-in the startup
model does not take before the plug-in downloads (a model a `--config` still has to
download is checked right after that download). The flags, the
shipped plug-ins and the plug-in config format are in
[USAGE.md](../USAGE.md#qwen-image-21-lora-plug-ins). MiniMax-H3's Turbo plug-ins are
under [video generation](#minimax-h3--video-and-native-32-khz-stereo-audio).

### Video Generation (`/api/video-generate`, `/v1/videos/generations`)

Three endpoints share one parser and one gate: `POST /api/video-generate`,
`POST /api/video-generate/stream` (SSE, what the Web UI chat uses) and the
OpenAI-shaped `POST /v1/videos/generations`. Any model that implements the video
seam serves all three — LTX 2.5, MiniMax-H3 or Wan 2.1 / 2.2 — and anything else answers
400 with `The loaded model is not a video-generation model.` The `video` block on
`GET /api/models` says which conditioning the hosted checkpoint actually accepts.

#### LTX 2.5 — image keyframes and native 48 kHz stereo audio

The distilled checkpoint accepts a first image (`imagePath`), a last image
(`endImage`, including last-image-only generation), or multiple temporal image
guides (`imageConditions`). Upload each image through `/api/upload` first.
Each guide names an exact zero-based output frame and a strength in `[0,1]`;
`frameIndex: -1` selects the final frame. `width` and `height` are the output
size, in multiples of 64; omit them to use the server's `--video-width` /
`--video-height` (1024 × 1024 in the shipped preset). Like the publisher's
pipeline, the model samples eight steps at half that size, upscales the latent
x2, and refines three steps at full size; `steps: 8` names that published
schedule. For example:

```json
{
  "prompt": "The woman smiles, then blows a kiss toward the camera.",
  "width": 1024, "height": 1024, "frames": 17, "fps": 24,
  "steps": 8, "cfg": 1, "sampler": "euler_ancestral", "videoMode": "keyframes",
  "imageConditions": [
    { "imagePath": "portrait.png", "frameIndex": 0, "strength": 1 },
    { "imagePath": "kiss.png", "frameIndex": -1, "strength": 0.8 }
  ]
}
```

`image_conditions`, `image_path` and `frame_index` (also official-style
`frame_idx`) are accepted aliases. A condition may supply `image` as base64 or
a data URL in place of `imagePath`. `/api/models.video` advertises
`supportsKeyframeConditioning`, `defaultPreviewFrames`, and the image limit in
`maxReferenceImages`. In the web UI and TensorAgent, one photo starts the clip,
two are first and last frames, and three or more are spaced along the timeline.
Each attached photo also has a frame-position and strength control.
A last frame alone is `fl2v` (send only `endImage`): the clip ends on it.
`fl2v` needs the last frame and takes a first frame too; `i2v` needs a first frame
and refuses an end image.

These images guide moments in the video. The optional Ingredients IC-LoRA adds
identity/appearance references when installed under `loras/` beside the model or
selected with `TS_LTX25_INGREDIENTS_LORA`. Use `videoMode: "ref"` and
`referenceImages` for that separate single-pass recipe (trained preview:
768×448×121 at 24 fps); without `ref`, `referenceImages` remain ordered timeline
guides. Inspect `/api/models.video` before offering the identity workflow.
Video/audio references and retake remain unavailable. See
[LTX 2.5](../docs/models/ltx-2.5.md) for adapter setup, checkpoint details and
validation limits.

#### MiniMax-H3 — video **and** native 32 kHz stereo audio

MiniMax-H3 denoises the video and a 32 kHz stereo soundtrack as one packed latent,
so a request returns an MP4 **and** a `.wav` written beside it (see
[docs/models/minimax-h3.md](../docs/models/minimax-h3.md) for the four cooperating
networks). Launch the server in one terminal; the text encoder and both VAEs are
auto-resolved by a scan of the denoiser's own folder and its parent, so name them
with `--video-text-encoder` / `--video-vae` / `--audio-vae` only when they live
elsewhere — the encoder additionally needs `vocab.json` and `merges.txt` beside
it, because its GGUF ships no tokenizer:

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_cuda \
  --video-steps 20 --video-frames 22
```

Leave `--video-width`/`--video-height` unset for this model. A request that names
no size (the chat Web UI sends none) then gets the canvas its mode calls for.
Text-to-video runs at 640×384. Image-to-video and first/last-frame take the canvas
from the first keyframe (the last one when it is the only one) by MiniMax's
released 768p recipe: the keyframe's aspect at a 768-pixel short edge, capped at
768×1344 pixels, each side on the nearest multiple of 32. A 3:2 photo gets
1152×768, a 2:3 portrait 768×1152, 4:3 1024×768, 16:9 1344×768 and a square
768×768; an aspect beyond 1:4–4:1 is clamped and the excess centre-cropped. This
matches vllm-omni and sglang. Those modes keep the keyframe's framing, and the
video VAE downsamples 16× in each direction, so fitted to 640×384 a full-body
photo leaves a face about 60 px tall that a plain VAE encode and decode already
smears; on the recipe canvas the face survives. The recipe costs about 2.4×
(square) to 4.2× (16:9 and wider) the video tokens per frame of 640×384, and
attention grows faster than that, so such a run takes several times longer.
Setting both `--video-width` and `--video-height` pins one size for every mode,
keyframes included, and turns off Studio's "From the first frame" size; with only
one of them, the other side follows the image's aspect. Frame counts snap to H3's
`17k+5` grid (5, 22, 39, 56, 73, 90 …), a requested width and height round up to
a multiple of 32, and fps is pinned to 24 whatever a request asks for. H3 is
CFG-distilled — guidance above `1.0` is refused outright —
so `steps` is the quality lever: 20 is the model's default. For fewer steps, start
the server with a [Turbo plug-in](#with-a-turbo-plug-in) rather than lowering `steps`.

In another terminal:

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox trotting through falling snow, cinematic",
       "width": 640, "height": 384, "frames": 22, "steps": 8, "cfg": 1.0, "seed": 42}'
```

```json
{"ok": true, "url": "/uploads/video-<guid>.mp4",
 "audioUrl": "/uploads/video-<guid>.wav",
 "width": 640, "height": 384, "frames": 22, "fps": 24, "seed": 42,
 "codec": "h264", "elapsedSeconds": 63.1}
```

`elapsedSeconds` above illustrates the response shape; it is not a current
benchmark. Corrected H3 text refinement and AV sampling supersede the older
2.4×/1.7× speed claims. See the [current coverage and performance record](../docs/models/minimax-h3.md)
for equal-precision measurements, cache limitations and actual device coverage.

`audioUrl` (`audio_url` on the OpenAI-shaped route) is `null` when the model
produced no track — a video-only model, an H3 run with no audio VAE resolved, or
one that sent `"generateAudio": false`. The original track is saved as a WAV. MP4 audio muxing depends on the export
provider and an available encoder (FFmpeg on desktop, or AVFoundation in the
Mac app); `audioMuxed` reports whether the MP4 includes it.

**What an image means depends on the checkpoint.** `videoMode` is `t2v`, `i2v`
(the image IS the first frame and gets animated), `fl2v` (the last frame, with an
optional first frame: send `endImage` alone to end on a photo) or
`ref` (identity and appearance references for a new scene); omit it and the mode
is inferred from what the request supplies. `i2v`/`fl2v` need the FL2VA
checkpoint and `ref` needs Ref2VA — separate files, not a setting. Asking a
checkpoint for a mode it was not trained for is answered with 400 carrying the
model's own explanation of which file to load instead.

```bash
# First-and-last-frame, FL2VA checkpoint. Both names are the "file" a previous
# /api/upload returned; anything outside the upload directory is rejected.
# No width/height: the canvas comes from the first frame (1152x768 for a 3:2 photo).
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a slow cinematic push-in", "videoMode": "fl2v",
       "imagePath": "<file from /api/upload>", "endImage": "<file from /api/upload>",
       "frames": 22, "steps": 20, "cfg": 1.0}'
```

Reference conditioning — the subject carries over while the camera, background and
composition come from the prompt — needs the Ref2VA checkpoint, and takes up to
**nine** references in any mix of stills, clips and soundtracks:

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "the same woman sits at a table in a sunlit cafe by a window, wide shot",
       "width": 640, "height": 384, "frames": 22, "steps": 20, "cfg": 1.0,
       "referenceImages": ["person.jpg", "bottle.png"], "videoMode": "ref"}'
```

On Ref2VA a plain `imagePath` with no `videoMode`, no `endImage` and no named
references is taken as a single reference, so a client that only knows how to
attach one image — the bundled Web UI among them — needs no extra field.

##### With a Turbo plug-in

Start the FL2VA server with LightX2V's step-distillation plug-in and every clip
samples its recipe: exactly 8 steps (4 with `minimax-h3-fl2v-turbo-4step.json`),
video shift 6, Euler and CFG 1. Leave `--video-steps` out, or set it to the same
count; any other value stops startup with one `Configuration error:` line before
anything downloads.

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json \
  --lora config/lora/minimax-h3-fl2v-turbo-8step.json
```

Requests then leave `steps`, `flowShift` and `sampler` out, or repeat the recipe's
values; the Web UI sends none of them for this model:

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox trotting through falling snow, cinematic", "frames": 22, "seed": 42}'
```

A request whose `steps` contradicts the recipe is refused with the plug-in's own
explanation, never resampled at another count:

```bash
curl -X POST http://localhost:5000/api/video-generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red fox trotting through falling snow, cinematic", "steps": 20}'
```

```json
{"error": "LightX2V Turbo 8-step (FL2V v1.0, 768p) (minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors) samples exactly 8 steps on its own schedule; 20 steps contradicts it. Leave the step count unset (--diffusion-steps on the CLI, --video-steps on the server, \"steps\" in a request) or set it to 8."}
```

That reply is HTTP 400. `/api/video-generate/stream` ends with a
`{"done": true, "error": "..."}` event carrying the same text, and
`POST /v1/videos/generations` answers 400 in its OpenAI envelope:

```json
{"error": {"message": "LightX2V Turbo 8-step (FL2V v1.0, 768p) (minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors) samples exactly 8 steps on its own schedule; 20 steps contradicts it. Leave the step count unset (--diffusion-steps on the CLI, --video-steps on the server, \"steps\" in a request) or set it to 8.", "type": "invalid_request_error"}}
```

A `flowShift` other than 6 or a `sampler` other than `euler` is refused the same way.
A failure on the server's side during the clip (a forward that runs out of device
memory, the model unloaded while the request waited) is not a refusal: that route
answers 500 with `"type": "server_error"` and the reason, which OpenAI clients retry.
The startup set applies to every clip: a request cannot choose or drop plug-ins.
The Ref2VA checkpoint refuses the plug-in at startup. See the
[MiniMax-H3 card](../docs/models/minimax-h3.md#turbo-plug-ins) for the recipe, the
other refusals and what has been validated.

#### Wan 2.1 / 2.2 — video only

When the hosted `--model` is a Wan DiT GGUF (architecture `wan` — Wan 2.1 T2V,
Wan 2.2 TI2V-5B, or Wan 2.2 A14B), a prompt generates an H.264 MP4 and no audio
track (see [docs/models/wan.md](../docs/models/wan.md) for the companion models).
Launch the server in one terminal; these flags set defaults for the Web UI and
requests that omit `frames`/`fps`. At the model's native 24 fps, 121 frames is
about five seconds of playback:

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model Wan2.2-TI2V-5B-Q8_0.gguf --backend ggml_cuda \
  --video-frames 121 --fps 24
```

In another terminal, this request omits `frames`/`fps` and therefore uses the
startup defaults above:

```bash
curl -X POST http://localhost:5000/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a lovely cat", "size": "832x480", "seed": 7}'
```

The flags are defaults, not caps. A request that supplies `frames` or `fps`
overrides the corresponding startup value independently. With no startup flag
and no request field, Wan uses its model recipe: 49 frames at 24 fps for
TI2V-5B, and 33 frames at 16 fps otherwise. Frame counts are snapped to `4k+1`;
keep the native FPS and adjust `frames` to change duration, since changing only
FPS changes playback speed.

**Image-to-video** (Wan 2.2 models): add `"image"` with the base64-encoded
first frame (a `data:image/...;base64,` prefix is accepted) — the video starts
from that image and the prompt drives motion, camera and scene changes:

```bash
curl -X POST http://localhost:5000/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "the cat runs toward the camera, cinematic tracking shot",
       "image": "data:image/png;base64,'"$(base64 -w0 first_frame.png)"'",
       "frames": 81, "seed": 7}'
```

Response (add `"response_format": "b64_json"` to inline the MP4 bytes):

```json
{"created": 1780000000, "data": [{"url": "/uploads/video-<guid>.mp4"}],
 "width": 832, "height": 480, "frames": 81, "fps": 24, "seed": 7,
 "codec": "h264", "elapsed_seconds": 270.0}
```

Optional fields: `cfg` and `cfg2` (per-model official defaults — TI2V-5B 5.0;
A14B I2V 3.5/3.5, T2V 4.0/3.0, `cfg2` being the low-noise expert's scale;
Wan 2.1 6.0), `steps` (50 TI2V / 40 A14B / 30 Wan 2.1), `fps` (24 TI2V, else
16 when neither the request nor server startup supplies it), `sampler`
(`"unipc"` default / `"euler"`), `flowShift` (official recipes),
`negative_prompt` (defaults to the model's official negative prompt), `frames`
snapped to the model's temporal grid (`4k+1` for Wan, `17k+5` for MiniMax-H3;
`1` = a still image). When `image` is given without an explicit `size`, the
output follows the image's aspect ratio.

#### Fields every video endpoint takes

Models that condition on more than a first frame, or that generate an audio
track jointly with the video, take these additional fields — each accepted in
both camelCase and snake_case (camelCase wins when both are present), and each
naming a file previously uploaded via `/api/upload` (paths outside the upload
directory are rejected):
`imageConditions`/`image_conditions` (image guides with `imagePath`/`image_path`
or inline `image`, `frameIndex`/`frame_index`, and optional `strength`),
`endImage`/`end_image` (last-frame conditioning),
`referenceImages`/`reference_images`, `referenceVideos`/`reference_videos`,
`referenceAudios`/`reference_audios` (arrays, referred to in the prompt as
`<Picture N>` / `<Video N>` / `<Audio N>`),
`referenceVideoAudios`/`reference_video_audios` (soundtracks paired BY INDEX with
`referenceVideos`), and
`generateAudio`/`generate_audio` (default `true`; set `false` to skip audio
decoding), and `videoMode`/`video_mode` (`t2v`, `i2v`, `fl2v` or `ref`; omitted
means "infer it from what this request supplies"). Video-only models ignore all
of them.

Everything else is camelCase only — `width`, `height`, `frames`, `steps`, `cfg`,
`cfg2`, `seed`, `fps`, `flowShift`, `negativePrompt`, `sampler`,
`cfgCacheStride`, `imagePath`/`image_path` (a previously uploaded file) and `image` (the
inline base64 alternative). `size`, `negative_prompt` and `response_format`
exist on `/v1/videos/generations` alone.

`POST /api/video-generate` takes the same body with `width`/`height` instead of
`size` and returns
`{ ok, url, audioUrl, width, height, frames, fps, seed, codec, elapsedSeconds }`,
`audioUrl` being null when the model produced no track. The streaming variant
`POST /api/video-generate/stream` (used by the Web UI chat) emits
`{"videoGen": true, "step": 12, "total": 20, "phase": "denoise", "detail": ..., "elapsedSeconds": ..., "etaSeconds": ...}`
ticks — `phase` runs `text-encode`, `image-encode` (only when the request carries
conditioning images), `denoise`, `vae-decode`, `audio-decode`,
`done` — and a final
`{"done": true, "url": ..., "audioUrl": ..., "width": ..., "height": ..., "frames": 22, "fps": 24, "seed": ..., "codec": "h264", "elapsedSeconds": ...}`,
or `{"done": true, "error": "..."}` when the run fails. Requests against a model
that is not a video-generation model return 400 with `The loaded model is not a
video-generation model.`; concurrent generations are serialized by a
process-wide lock.

---

## 5. Sampling Options

The tables show built-in defaults. If neither the server nor the request sets a field,
the server first checks the model's `general.sampling.*` recommendations. If a GGUF
recommends sampling settings but omits `penalty_repeat`, the default repetition penalty
is `1.0` (off). For example, Muse-Glimmer 1.5 recommends temperature 1, top-p 0.95 and top-k 64.

### Ollama-style options (inside `options` object)

| Parameter          | Type    | Default | Description                            |
| ------------------ | ------- | ------- | -------------------------------------- |
| `num_predict`      | int     | `--max-tokens`, else none (the context window) | Maximum tokens to generate |
| `temperature`      | float   | 0.8     | Sampling temperature (0 = greedy)      |
| `top_k`            | int     | 40      | Top-K filtering (0 = disabled)         |
| `top_p`            | float   | 0.9     | Nucleus sampling threshold             |
| `min_p`            | float   | 0       | Minimum probability filtering          |
| `repeat_penalty`   | float   | 1.1     | Repetition penalty (1.0 = none)        |
| `repeat_last_n`    | int     | 64      | Window of recent generated tokens for the repeat, presence and frequency penalties (0 = off, -1 = whole history) |
| `presence_penalty` | float   | 0       | Presence penalty                       |
| `frequency_penalty`| float   | 0       | Frequency penalty                      |
| `seed`             | int     | -1      | Random seed (-1 = random)              |
| `stop`             | array   | null    | Stop sequences                         |

By default, explicit server flags, configuration keys and environment variables take
precedence over request values. Start the server with `--sampling-precedence request`
to let clients override those sampling parameters. A server output limit set with
`--max-tokens` or `MAX_TOKENS` still caps the request. See [sampling precedence](../USAGE.md#web-application).

### OpenAI-style options (top-level)

| Parameter           | Type        | Default | Description                        |
| ------------------- | ----------- | ------- | ---------------------------------- |
| `max_tokens`        | int         | `--max-tokens`, else none (the context window) | Maximum tokens to generate; `max_completion_tokens` also accepted; capped by `--max-tokens` only when that flag or `MAX_TOKENS` was set |
| `temperature`       | float       | 0.8     | Sampling temperature               |
| `top_p`             | float       | 0.9     | Nucleus sampling threshold         |
| `top_k`             | int         | 40      | Non-standard: Top-K filtering (0 = disabled) |
| `min_p`             | float       | 0       | Non-standard: minimum probability filtering |
| `repeat_penalty`    | float       | 1.1     | Non-standard: repetition penalty; `repetition_penalty` also accepted |
| `repeat_last_n`     | int         | 64      | Non-standard: penalty window in tokens for the repeat, presence and frequency penalties (0 = off, -1 = whole history) |
| `presence_penalty`  | float       | 0       | Presence penalty                   |
| `frequency_penalty` | float       | 0       | Frequency penalty                  |
| `seed`              | int         | -1      | Random seed                        |
| `stop`              | string/array| null    | Stop sequences                     |
| `ignore_eos`        | bool        | false   | Non-standard (vLLM / SGLang / llama.cpp spelling): keep generating through end-of-sequence tokens until `max_tokens`, for fixed-length benchmarks. The repetition guard is off for the request too, so only the token limit and the request's own `stop` strings end it; the EOS tokens count in `usage.completion_tokens` and their marker text is left out of the reply. Must be a boolean (HTTP 400 otherwise) |
| `response_format`   | object      | null    | `text`, `json_object`, or `json_schema` |
| `think`             | bool        | false   | Non-standard extension: turns thinking on; the reasoning is returned and streamed as `reasoning_content`. Absent, a `reasoning_effort` other than `none` or `off` turns it on |
| `chat_template_kwargs` | object | null | Supports `enable_thinking` (boolean) and `reasoning_effort`. Conflicting `think` and `enable_thinking` values return HTTP 400. Top-level `reasoning_effort` takes precedence over `reasoning.effort`, which takes precedence over `chat_template_kwargs.reasoning_effort`. |
| `reasoning_effort`  | string | null | `low`, `medium`, `high`, `xhigh`, plus `minimal` (low), `none` and `off`. Without an explicit thinking switch, the last two disable optional thinking. Other values return HTTP 400. The model determines how each level is applied. |
| `tool_choice`       | string/object | `auto` | Chat Completions accepts `auto`, `none` (no tools offered), `required` or a named function. See [tool calling](#chat-completions-with-tool-calling) for enforcement by model. |
| `parallel_tool_calls` | bool | null | When a tool grammar is active (on Qwen4 and LFM3 also with `auto`), `false` limits the reply to one call. Non-boolean values return HTTP 400. |

`top_k`, `min_p`, `repeat_penalty` / `repetition_penalty`, `repeat_last_n` and `ignore_eos` are
not part of the OpenAI specification; they are read from the top level the way
llama.cpp and vLLM expose them, so an OpenAI-shaped client can pass them through
`extra_body`. `/v1/responses` reads the same sampling fields, with
`max_output_tokens` in place of `max_tokens`. The `--sampling-precedence` rule
above applies to every surface.

The repetition, presence and frequency penalties look back over the last
`repeat_last_n` **generated** tokens only. Engines differ here: llama-server also
counts the last `repeat_last_n` prompt tokens (it feeds the prompt into its sampler
first), vLLM and Hugging Face `generate` penalize every prompt and output token with
no window, and SGLang every output token. For output parity with another engine,
compare with `repeat_penalty` 1.0 (and greedy decoding), as the shipped regression
configs do.

---

## 6. Python Client Examples

### Using `requests` (Ollama-style)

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

### Streaming with `requests` (Ollama-style)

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

### Using `openai` Python SDK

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

### Using `openai` Python SDK with structured outputs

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

### Streaming with `openai` Python SDK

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

Notes:

- `json_object` and `json_schema` exclude active client tools. With `"tool_choice": "none"` the request may still carry its tool catalog. An explicit `"think": true` requires a protocol that marks the end of reasoning, otherwise the request returns HTTP 400. See [coverage and limits](../docs/structured_output_grammar.md#limits-worth-knowing).
- `json_object` / `json_schema` requests on `/v1/chat/completions` decode under a **JSON grammar** built from the tokenizer (and, for `json_schema`, from the schema), so tokens that would break the object cannot be sampled and chatty models cannot emit prose before it. On the families above, a `think: true` request arms the grammar only after the reasoning block closes. When no grammar can be built for a schema (on a request without `think`; a `think: true` request on the families above fails instead), the server falls back to a constraint that restricts only the **first sampled token** to a `{`-opening candidate. `/v1/responses` `text.format` requests rely on the prompt instruction and validation only.
- Streaming requests stream the JSON object token-by-token (code fences and stray tags are stripped on the fly), so time-to-first-token reflects prefill latency; a reply that `max_tokens` cuts short ends with finish reason `length`. A streamed `json_schema` reply is buffered, schema-normalized and sent as a single chunk where its grammar does not apply from the first token (`"think": true`, no grammar for the schema, a block-diffusion model, or an answer held for its knowledge sources), where the request has `stop` strings, and where the schema's root allows more than an object (`["object", "null"]`). Non-streaming requests are always normalized.
- Invalid schemas return HTTP `400`, among them one that refers to itself with no value in between (`{"$ref": "#"}`); non-streaming and buffered responses that still fail validation return HTTP `422`. A `json_schema` stream that has already started cannot change its status code: it ends with an `error` of type `invalid_response_error` in place of the finish reason.

---

## 7. Running Test Requests

[`TensorSharp.Server/test_requests.jsonl`](../TensorSharp.Server/test_requests.jsonl) contains sample requests for `/api/tags`, `/api/version`, `/api/generate`, `/api/chat/ollama` and `/v1/chat/completions`; every POST request names `Qwen3.5-9B-Q8_0.gguf`, so host that file. Run them from the repository root with:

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
