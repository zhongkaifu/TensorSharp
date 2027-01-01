# Usage
[English](USAGE.md) | [中文](USAGE_zh-cn.md)

> Part of the [TensorSharp](README.md) documentation. Quick-start commands are in the [README](README.md#quick-start); configuration files are in [config/README.md](config/README.md).

## Embedding service

Host a supported GGUF encoder with `--model encoder.gguf --embeddings`. BERT/XLM-R support pure C# `cpu` or native `ggml_cpu`, `ggml_metal`, and `ggml_cuda`; EmbeddingGemma 2 also supports direct `cuda` and `mlx`. Add `--mmproj projector.gguf` for EmbeddingGemma 2 media inputs. Each process keeps one encoder resident, and a chat service uses a separate port. `--embedding-threads N` configures CPU execution on `cpu` and `ggml_cpu`; `--embedding-context-size N` reduces the per-input token limit (EmbeddingGemma 2 defaults to its published 8192-token window). Both take positive integers only.

- OpenAI: `POST /v1/embeddings`, single/batched strings or token IDs, `encoding_format` of `float` / `base64`, optional `dimensions`.
- Ollama: `POST /api/embed`, a string or string array; `truncate` defaults to `true` for text. Both endpoints also accept ordered media content objects with an EmbeddingGemma 2 projector; overlong media inputs are rejected.
- Vectors preserve input order and have unit L2 norm. OpenAI rejects overlong inputs; Ollama text truncation preserves the final special token.

Downloads, curl, C#, retrieval quality, and validation are in the [full embedding guide](docs/embeddings.md).

Native skill discovery is available when `find-skills` is reachable and `--skills-allow-network` is enabled. `skills_search`, `skills_inspect` and, for writable registries, `skills_install` search and install an inspected revision without running a shell or setup script. See [Agent Skills](docs/agent_skills.md).

## Personal knowledge library

The `v2026.10.11` source includes knowledge collections and response steering.
LTX 2.5, EmbeddingGemma 2 and native skill discovery need newer source. TensorAgent
provides **Menu → Knowledge** for files, recursive folder uploads, saved-chat
snapshots, source previews and collection selection. Uploading does not select a
collection for chat; use **Use in this chat**. Selected sources supply bounded
retrieval and cited original links, including to tool-capable agents and their
subagents.

`TensorSharp.Server.Host` enables the same library when
`TS_KNOWLEDGE_DIRECTORY` names a store directory. Its `/api/knowledge` routes
manage originals, search, read, reindex and delete sources. Supported inference
requests select up to 32 collection IDs with `knowledgeCollections`:
WebUI `/api/chat`, OpenAI `/v1/chat/completions` and `/v1/responses`, and Ollama
`/api/chat/ollama` and `/api/generate` (retrieval without an agent loop).
Missing or empty selection supplies no library evidence; invalid selections are
rejected. Collection IDs are retrieval scope, so remote deployments still need
their own authentication and authorization boundary.

Text and dataset extraction, partial Office extraction and configured local PDF
OCR work without a chat model during import. Images and sampled video require a compatible loaded vision model; audio uses
a loaded audio tower or a configured `TS_JEV_TRANSCRIPTION_URL` companion.
Without the required capability, files remain searchable by metadata.
Retrieval defaults to BM25; optional local GGUF embeddings add semantic search.
The CLI has no collection selector or automatic library retrieval; one-turn
attachments and the standalone embedding service are separate features.
See the [knowledge guide](docs/knowledge-system.md) and
[API examples](TensorSharp.Server.Host/API_EXAMPLES.md#personal-knowledge-library)
for setup, extraction limits, citations and complete-original access.

## Compute Backends

| Backend | Flag | Best fit | Description |
|---|---|---|---|
| Direct CUDA/cuBLAS | `--backend cuda` | NVIDIA inference and experimentation | Uses the CUDA Driver API, cuBLAS GEMM, PTX kernels for common float32 ops (fill, unary, binary, ternary, activations, RMSNorm, softmax, RoPE/RoPEEx, SDPA, GQA prefill/decode, causal mask, gather/concat), and native quantized matmul/get-rows for supported GGUF quant types. Unsupported ops route through CPU fallbacks while preserving tensor semantics. |
| MLX Metal | `--backend mlx` | Apple Silicon (alternative to GGML Metal) | GPU-accelerated path built on [mlx-c](https://github.com/ml-explore/mlx-c). Implements quantized ops (Q4_K_M, Q8_0, Q5_K, Q6_K, IQ2_XXS, IQ4_XS, IQ4_NL, MXFP4, etc.) without dequantizing to FP32, fused decode/prefill Metal kernels (fused gate+up+SiLUMul MoE, fused multi-dim KV write), compiled-graph kernels, async worker dispatch with periodic `async_eval` to overlap GPU/CPU work, batched MoE decode with stacked expert weight slabs, MoE expert offload, GGUF mmap pinned in physical RAM via `mlock(2)`, host-derived allocator caps (`TS_MLX_MEMORY_LIMIT_MB` / `TS_MLX_CACHE_LIMIT_MB` / `TS_MLX_WIRED_LIMIT_MB`), and a CPU fallback for ops that aren't yet wired up. Requires `libmlxc` (built locally by `TensorSharp.Backends.MLX/build-native-macos.sh` or located via `TENSORSHARP_MLX_LIBRARY` / `TENSORSHARP_MLX_LIBRARY_DIR`). |
| GGML Metal | `--backend ggml_metal` | Apple Silicon (the server's and the CLI's default on macOS) | GPU-accelerated via Apple Metal. Quantized weights are mapped zero-copy from the GGUF file into Metal command buffers via host-pointer buffers, so the resident set stays close to the on-disk model size. |
| GGML CUDA | `--backend ggml_cuda` | NVIDIA inference through ggml (the server's and the CLI's default on Linux and Windows when the build has CUDA and the driver reports a usable CUDA device) | GPU-accelerated via GGML CUDA on Windows or Linux. Quantized weights are uploaded to device memory once at load time and the host copy is released afterwards. |
| GGML Vulkan | `--backend ggml_vulkan` | Vendor-neutral GPU inference through ggml | GPU-accelerated via GGML Vulkan on Windows or Linux — runs on AMD, Intel, and NVIDIA GPUs with a Vulkan 1.3 driver, using cooperative-matrix shaders (KHR coopmat / NV coopmat2) where the driver supports them. Weights are device-resident like GGML CUDA and the same fused whole-model decode/prefill graphs are used. Enabled automatically at native build time when the machine has a Vulkan runtime (loader installed); the build downloads a portable Vulkan toolchain (headers, glslc, SPIRV-Headers, and on Windows a loader import lib) via `eng/fetch-vulkan-toolchain.ps1` / `eng/fetch-vulkan-toolchain.sh` when no Vulkan SDK or distro dev packages are installed. Opt out with `--no-vulkan` (or `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=OFF`). |
| GGML CPU | `--backend ggml_cpu` | Native CPU kernels | CPU inference using native GGML with optimized kernels. Quantized weights are mapped zero-copy from the GGUF file, except on ARM64: there, quantized weights that only matrix products read are copied once into ggml-cpu's repacked layouts (resident memory about the size of those weights; roughly twice the prompt speed). `TS_GGML_CPU_REPACK=0` keeps them zero-copy (see the [environment variable matrix](docs/env_var_feature_matrix.md#out-of-matrix-ggml-cpu-backend-knobs)). |
| Pure C# CPU | `--backend cpu` | Portability and debugging | Portable CPU inference: the model compute loads no native library (desktop image file I/O still goes through Magick.NET, and the server probes the GGML / CUDA backends at startup). The managed matmuls run on a persistent spin-then-park worker pool sized at half the usable cores by default, every core on Apple silicon (`TS_CPU_THREADS` and the other `TS_CPU_*` knobs below), and on the direct video networks (Wan, MiniMax-H3) a quantized weight is multiplied straight out of its GGUF storage type instead of being expanded to F32 at load. DeepSeek V4.1 Flash runs here on the shared runtime's managed executor, as a correctness and portability path rather than a serving one. |

### Automatic backend

The CLI and server choose automatically when neither `--backend` nor the configuration file sets a backend. The server also checks the `BACKEND` environment variable before choosing.

- **macOS:** `ggml_metal`.
- **Linux and Windows:** `ggml_cuda` when the native library was built with CUDA **and** the CUDA driver reports a device TensorSharp runs on (a CUDA 13 driver, compute capability 7.5 or newer); otherwise `ggml_cpu`. Until 2026-12 this was `ggml_cpu` on every Linux and Windows machine, so a server started without `--backend` on an NVIDIA box ran on the CPU.
- **Why `ggml_cuda` and not `cuda`:** every family loads on `ggml_cuda` with its fast executor; the direct `cuda` backend refuses MiniMax-M3.1 and runs GLM 5.x (`glm-dsa`) and Muse Spark on slower managed per-op paths. Pass `--backend cuda` where it is the faster path for your model.
- **Said, never silent:** the server logs `Backend: ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)` (an explicit backend: `Backend: cuda (requested by --backend, BACKEND or a --config file)`); the CLI logs the same line at startup. A CUDA device that is present but cannot be used (an older driver, an older GPU, a CPU-only build, a failed driver probe) is a warning naming what was given up and that `ggml_cpu` runs instead.
- **Vulkan is not chosen automatically** (release archives are built without it, and an integrated GPU can be slower than the CPU). A Vulkan-enabled build that sees a Vulkan device and no usable CUDA device logs a hint that `--backend ggml_vulkan` may be faster.
- An explicit `--backend` always wins, and is never replaced by the automatic choice.

**Embedding encoders use separate executors.** On `cpu` they own compact quantized arrays and a per-model worker pool, configured by `--embedding-threads` (default four). Native embedding backends may copy or repack weights. See [embedding storage and threading](docs/embeddings.md#library-api-and-implementation) for the details of this execution path.

**DeepSeek V4.1 Flash (`deepseek41`) runs on the shared decoder runtime on every backend in the table** (`ggml_cuda`, `ggml_metal`, `ggml_vulkan`, `ggml_cpu`, `mlx`, `cuda` and `cpu`), with vision, DSpark and n-gram speculation, `--layer-split N`, `--tp N`, the hybrid and host experts. The [1214 preset](docs/models/deepseek41.md#run-the-1214-preset) has run on A40s with `ggml_cuda` and `ggml_vulkan`; `ggml_cpu` and `cpu` are correctness and portability paths. Multi-node placement runs on `ggml_cuda` only. The dedicated engines it used to run on (the native whole-model ggml graph, the direct-CUDA engine and the pure-C# executor) were removed with their variables in stage S11 (2026-12). See the [DeepSeek V4.1 card](docs/models/deepseek41.md#backends). DeepSeek V4 (`deepseek4`) support was removed on 2026-12-04: its GGUFs are refused at load.

**GLM 5.x (`glm-dsa`) is another exception.** Its 744B-A40B MLA + sparse-attention MoE runs through a native whole-model ggml executor on `--backend ggml_cuda` / `ggml_vulkan` / `ggml_cpu` / `ggml_metal`, and through a managed per-op path on `--backend cpu` (100% managed, no native dependencies) and `--backend cuda`; `TS_GLM_NATIVE=0` selects the managed path on a GGML backend for an A/B. **GLM-5.3 (not Flash) is the same `glm-dsa` block shape as GLM-5.2** — 79 blocks (78 trunk + one NextN), 256 routed experts at top-8 plus one shared expert, MLA with the lightning indexer, rope base 8e6 — so it loads on the GLM-5.2 path, on the same backends, with no new code and no new flag; it is text only twice over, because the repo publishes no mmproj at any quant and `--mmproj` on `glm-dsa` is ignored (it has no vision tower to load) rather than failing the run. A split GGUF is handled by `GgufFile` itself — point `--model` at the `-00001-of-` shard of the quant directory (six shards for GLM-5.2, seven and 236.4 GiB for GLM-5.3's UD-Q2_K_XL). MLX does not run it. See the [GLM card](docs/models/glm.md), and [GLM-5.3](docs/models/glm.md#glm-53-glm-dsa) for what differs. GLM-5.3-Flash (`glm5next`) is not part of this exception: it runs only on the shared decoder runtime (`Glm5NextRuntimeModel`), on every backend (`mlx` included) and placement, multi-node `ggml_cuda` included. Its previous engine (Flash code in the executors above plus a direct-CUDA engine) was deleted in stage S11 (2026-12-17); the native executor and `GlmDsaModel` now serve `glm-dsa` only and refuse a `glm5next` GGUF. See [GLM-5.3-Flash](docs/models/glm.md#glm-53-flash-glm5next).

**Muse Spark (`muse-spark`) has a native whole-model executor as well.** The 816B-A42B Unsloth release runs on `--backend ggml_cuda` / `ggml_vulkan` through a TensorSharp-owned executor that submits one GGML graph per micro-batch across every GPU and the CPU, on unchanged upstream ggml. `--layer-split N` spreads its 62 layers over N local GPUs (up to 16) and, on two or more CUDA GPUs with every expert in VRAM, pipelines each prompt's micro-batches across them (`TS_MUSE_SPARK_PIPELINE`). `--tp N` on `ggml_cuda` runs the same executor with every layer split over the first N CUDA GPUs (choose them with `CUDA_VISIBLE_DEVICES`) through upstream ggml's meta backend, the mechanism behind llama.cpp's `-sm tensor`; it keeps every expert in GPU memory. `TS_MUSE_SPARK_CPU_MOE=auto` places each expert stack of a layer split so that as few bytes as possible stay on the host; with neither that nor `--n-cpu-moe N`, a checkpoint that does not fit is refused with a message naming the option. Concurrent requests share batched decode and prefill graphs over per-sequence F16 KV slots. `TS_MUSE_SPARK_NATIVE=0` selects the older managed per-op path, which `--tp N` on `ggml_vulkan` also uses; `TS_MUSE_SPARK_NATIVE=1` opts `ggml_cpu` into the executor. The current full-model measurements are on `ggml_cuda` (ten A40 GPUs, UD-IQ3_XXS): against llama.cpp, `--layer-split 10` prefills a 4K-token prompt 2.07x as fast with decode level (0.99x), and `--tp 10` decodes 1.40x as fast as `-sm tensor`. Vulkan has none. As for any split GGUF, `--model` may name any shard: TensorSharp reads the metadata from shard 1 and the tensors from every shard. See the [Muse Spark card](docs/models/muse-spark.md) and the [llama.cpp comparison](docs/perf/muse-spark-vs-llama-cpp.md).

**MiniMax-M3.1-Flash (`minimax-m3`) runs only on a native whole-model executor.** The 428B-A23B release (Unsloth UD-Q4_K_XL, seven shards, 232.3 GiB) runs on `--backend ggml_cuda` through a TensorSharp-owned executor on unchanged upstream ggml, with MiniMax Sparse Attention on every layer (exact dense attention below position 2048, TensorSharp's CUDA MSA kernels above). `--backend ggml_cpu` runs the same executor as a correctness path; `mlx`, `ggml_metal`, `ggml_vulkan`, `cuda` and `cpu` refuse the load. Like every model, it uses **one GPU unless told otherwise**, which this checkpoint does not fit: pass `--layer-split N` (whole layers over N GPUs, pipelined prefill, host experts with `--n-cpu-moe N` or `TS_MINIMAX_M3_CPU_MOE=auto`) or `--tp N` (every layer over the first N CUDA GPUs through ggml's meta backend, attention and caches mirrored, FFN split; refuses host experts and a drafter). A DSpark drafter (`--draft-model`) runs on a layer split. The image projector and the drafter are not in the Unsloth repository yet and are converted from the Hugging Face release. On eight A40s against llama.cpp, a 32K-token prompt prefilled at 1,544 vs 240 tok/s and decode at 4K depth ran at 23.9 vs 19.2 tok/s. See the [MiniMax-M3.1 card](docs/models/minimax-m3.md) and [Benchmarks](docs/benchmarks.md#minimax-m31-flash-on-eight-a40-gpus).

## Configuration file (CLI + Server)

Both `TensorSharp.Cli` and `TensorSharp.Server.Host` can read their options from a JSON
file passed with `--config`, instead of (or in addition to) a long command line:

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/server-basic.json
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll       --config config/cli-basic.json
```

**Command-line options always win.** When the command line sets a single-valued
option itself, that option's entry in the file is dropped before it is resolved: it
is not emitted, its `${variables}` are not substituted and its download is never
attempted — so one file can be reused across machines while you override just what
differs (`--config config/server-basic.json --backend ggml_cpu`). Each override
prints one line to stderr, e.g. `[config] --mmproj is set on the command line, so the
value from 'diffusiongemma-26b-a4b-q4.json' is ignored and the command-line value is
used instead; its download entry is skipped, so nothing is fetched for it.` Repeat
`--config` to layer files; a later file's entry replaces an earlier one's the same
way. The repeatable options — `--stop`, `--skills-dir`, `--skill`, `--lora`,
`--lora-scale`, `--lora-config`, `--image`, `--ref-image`, `--ref-video`,
`--ref-audio` and `--ref-video-audio` — instead keep the file's values and add the
command line's after them, and a download entry under one of them still runs.

The keys are the same long option names listed below (with or without the leading
`--`). Comments (`//`, `/* */`) and trailing commas are allowed. `variables` (alias
`vars`) and `$schema` are reserved keys rather than options. A removed option is
refused as a key too, exactly as on the command line. A key only the other host
understands is not checked here: the server rejects an unknown option, while the
CLI silently ignores one (a CLI run of a file that carries the server-only `port`
simply drops it). The penalty window is `repeat-last-n` on both hosts, so that key
applies to either.

| JSON value | Becomes | Example |
|---|---|---|
| string / number | `--key value` | `"max-tokens": 4096` → `--max-tokens 4096` |
| `true` | the bare switch `--key` | `"continuous-batching": true` → `--continuous-batching` |
| `false` / `null` | nothing (use the negation key, e.g. `"no-continuous-batching": true`) | |
| array | a repeated flag | `"stop": ["</s>", "<\|eot\|>"]` → `--stop </s> --stop <\|eot\|>` |
| object | a downloadable file (see below) | `{ "path": "...", "urls": ["..."] }` |

`lora-scale` and `lora-config` are the exception to the array rule: each binds to
the one `--lora` before it, so an array of either is refused (give each plug-in its
own `"scale"` in its `.json` instead).

**Variables.** Define shared values once under `"variables"` and reference them
with `${name}` in any string value, or with `${name:-fallback}` to give an optional
value a default. A `${name}` not defined there falls back to an environment variable
of the same name (an empty variable counts as unset), and variables may reference
other variables; a cycle, or an undefined name with no fallback, is a configuration
error. Declare as many roots as you need — models in different folders each get
their own.

```json
{
  "variables": { "modelRoot": "${TENSORSHARP_MODELS:-../models}" },
  "backend": "ggml_cuda",
  "model": "${modelRoot}/Qwen3.5-9B-Q8_0.gguf",
  "mmproj": "${modelRoot}/Qwen3.5-mmproj-F16.gguf"
}
```

Write roots this way rather than as `C:/models`: a drive-letter path is not rooted on
Linux or macOS, so it would be treated as a relative path there. Where a relative
value resolves depends on where it appears. A download entry's `path` (below)
resolves against the config file's directory; a plain string option such as the
`"model"` above is passed to the host unchanged and resolves against the working
directory. Use the download-object form when the files should live relative to the
config. Either way the `TENSORSHARP_MODELS` environment variable redirects the root,
so one file works unmodified on every OS.

**Auto-download.** Any file option can be an object with a local `path` and one or
more `urls` (or a single `url`) instead of a plain string. A relative `path` resolves
against the config file's directory. If `path` is missing it is downloaded from the
first working URL (mirrors are tried in order), saved there, and reused on every
later run; download progress is printed to stderr. An optional `sha256` verifies a
freshly downloaded file; a file that already exists is used without a hash check.
A download entry whose option the command line (or a later `--config` file) also
sets is dropped before it is resolved, so nothing is fetched for it — `--mmproj none`
on the command line skips a configured projector's download.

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

Ready-to-use examples live in [`config/`](config/) (`cli-basic.json`,
`server-basic.json`, `variables.json`, `auto-download.json`, `qwen-image-2.1.json`,
`qwen-image-2.1-turbo.json`)
— each uses real, public, ungated URLs, so it works on a fresh machine. The same
directory also holds presets for chat models (`gemma-4-*`, `qwen3.5-9b-*`,
`qwen3.6-*`, `gpt-oss-20b`), agent hosting (`agent-*`), embedding services
(`embedding-*`), DiffusionGemma and Jev (`diffusiongemma-*`,
`jev-diffusiongemma-q4`) and video (`minimax-h3-*`, `wan-video-*`), and
[`config/lora/`](config/lora/) holds sixteen Qwen-Image-2.1 LoRA plug-ins, two
MiniMax-H3 Turbo plug-ins and three MiniMax-H3-Image plug-ins. See
[`config/README.md`](config/README.md) for the full reference.

## Console Application

Running `TensorSharp.Cli` with no arguments prints the full parameter reference —
every option with its description, default, range, and an example — and exits
before any logging or model machinery starts; `--help` (also `-h`, `-?`, `/?`)
does the same.

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --help
```

```bash
# Text inference
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --output result.txt \
    --max-tokens 200 --backend ggml_metal

# Text inference on Windows/Linux + NVIDIA GPU
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --output result.txt \
    --max-tokens 200 --backend ggml_cuda

# Interactive turn-by-turn chat (REPL) with KV cache reuse and slash commands
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal --interactive
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal -i \
    --system "You are a terse assistant." --temperature 0.7 --top-p 0.9 --think

# Image inference (Gemma 4, Qwen 3.5-family)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --image photo.png --backend ggml_metal

# Video inference (Gemma 4)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --video clip.mp4 --backend ggml_metal

# Audio inference (Gemma 4)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --audio speech.wav --backend ggml_metal

# Speech output (LFM3-Omni with its mmproj, Sophon-Realtime with its ear; see "Speech output" below).
# --tts speaks --prompt with the GGUF's "tts" template (as llama-tts does) and writes --output;
# --speech-out speaks a chat reply too (--speech-mode interleaved|audio, --voice female|male,
# --language, --seed, --speech-temperature).
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model LFM3-Omni-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf \
    --backend ggml_metal --tts --prompt "Hello there, nice to meet you." --voice male --language en --output hello.wav
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model LFM3-Omni-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf \
    --backend ggml_metal --input question.txt --speech-out reply.wav --speech-mode interleaved --voice female
# A spoken question answered aloud: without --input the clip is the user's turn.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/sophon-realtime-4b-flash.json \
    --audio question.wav --speech-out reply.wav

# PDF document input: born-digital PDFs are text-extracted and inlined into the
# prompt; scanned PDFs become page images and need a vision model (--mmproj or a
# built-in vision encoder). --input provides the instruction over the document.
echo "Summarize the key findings of this paper." > question.txt
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --pdf paper.pdf --input question.txt \
    --max-tokens 300 --backend ggml_metal

# DiffusionGemma text-diffusion generation
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <diffusion-gemma.gguf> --input prompt.txt --backend ggml_metal \
    --max-tokens 256 --diffusion-steps 48 --diffusion-seed 0

# Qwen-Image-2.1: no --image generates an image, --image edits one (repeat --image
# for multiple references). The config auto-downloads the DiT, the dedicated 2.1 VAE
# and the Qwen3-VL-8B text encoder + mmproj. Defaults: 2048x2048, 40 Euler steps,
# CFG 1; use --width 1024 --height 1024 for faster drafts.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" --output generated.png
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json --image generated.png \
    --prompt "Change the blue vase to a red vase. Preserve the cat, lighting and composition." --output edited.png

# MiniMax-H3-Image: no --image generates an image (2048x2048 by default, 6 steps); --image
# edits with up to 16 reference pictures, which the prompt names <Picture 1>, <Picture 2>, ...
# in command-line order. See docs/models/minimax-h3-image.md#editing. The config is the bf16 DiT;
# minimax-h3-image-q8.json, -q5km.json and -q4km.json are the same with a quantized DiT for
# 46-48 GB, 20-24 GB and 20 GB GPUs (docs/models/minimax-h3-image.md#quantizations).
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-image.json \
    --image cabin.png --image mug.png --width 2048 --height 2048 --diffusion-seed 7 \
    --prompt "Put the black mug from <Picture 2> on the table in front of the cabin in <Picture 1>." --output mug.png

# Qwen-Image-2.1-Turbo: the 8-step distillation, with the same VAE, text encoder and mmproj.
# The config declares the checkpoint (--qwen-image-variant turbo), so it samples Turbo's
# published 8-step schedule at CFG 1. See docs/models/qwenimage21.md#qwen-image-21-turbo.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1-turbo.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" \
    --width 1024 --height 1024 --output turbo-checkpoint.png

# Qwen-Image-2.1 with a LoRA plug-in. config/lora/ holds ready-made ones that download
# their weights on first use; a step-distilled plug-in also brings its sampling recipe
# (here 6 steps, CFG 1). See "Qwen-Image-2.1 LoRA plug-ins" below.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora config/lora/qwen-image-2.1-viggle-turbo.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" \
    --width 1024 --height 1024 --output turbo.png

# MiniMax-H3 video generation with sound (prompt -> H.264 MP4 plus a 32 kHz
# stereo .wav sidecar). One diffusion transformer denoises a packed video+audio
# latent, so the soundtrack is model output rather than something dubbed on
# afterwards. The Qwen3-VL-32B text encoder, the video VAE and the audio VAE are
# resolved next to the DiT GGUF (or set --video-text-encoder / --video-vae /
# --audio-vae). H3 is CFG-distilled: --cfg 1.0 is required. The default is 20
# steps; fewer base steps, as here, are a quicker preview at some cost in quality,
# and the Turbo plug-in below is the schedule distilled for 8 or 4. See "Video
# generation with audio (MiniMax-H3)" below and docs/models/minimax-h3.md.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <minimax_h3_fl2va_pruned-Q4_K.gguf> \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox.mp4 \
    --width 640 --height 384 --video-frames 22 --diffusion-steps 8 --cfg 1.0 \
    --backend ggml_cuda

# MiniMax-H3 conditioning: on the fl2va checkpoint --image IS the first frame and
# --end-image pins the last one. On the ref2va checkpoint the same picture is an
# identity reference for a brand-new scene instead (--ref-image, repeatable up to
# nine, plus --ref-video / --ref-video-audio / --ref-audio). --video-mode
# t2v|i2v|fl2v|ref states which reading you meant when it is not obvious.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <minimax_h3_fl2va_pruned-Q4_K.gguf> \
    --image start.png --end-image end.png --video-mode fl2v \
    --prompt "a slow cinematic push-in" --output morph.mp4 \
    --width 640 --height 384 --video-frames 22 --diffusion-steps 8 --cfg 1.0 \
    --backend ggml_cuda

# The same run from the single shipped config, which downloads both denoisers,
# the shared networks and tokenizer on first use.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox.mp4

# MiniMax-H3 Turbo: LightX2V's step-distillation plug-in for the fl2va checkpoint
# downloads its 1.38 GB of weights on first use and samples exactly 8 steps (the
# 4-step file: 4) on its own locked schedule, so leave --diffusion-steps,
# --flow-shift and --sampler unset. See "MiniMax-H3 Turbo plug-ins" below.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-8step.json \
    --prompt "a red fox trotting through falling snow, cinematic" --output fox-turbo.mp4

# Wan video generation, video only (prompt -> H.264 MP4). The UMT5-XXL
# text-encoder GGUF and video-VAE companions are resolved next to the DiT GGUF
# (or set --video-text-encoder / --video-vae). Wan 2.1 T2V, Wan 2.2 TI2V-5B, and
# Wan 2.2 A14B (both experts) are auto-detected, and so are step-distilled
# (Turbo / Lightning / FastWan) checkpoints -- 4 DiT passes instead of 100 for
# the same video. See the "Video generation (Wan)" section below and
# docs/models/wan.md.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <Wan2.2-TI2V-5B.gguf> \
    --prompt "a lovely cat walking through a garden" --output cat.mp4 \
    --width 832 --height 480 --video-frames 49 --backend ggml_cuda \
    --diffusion-seed 7

# Wan 2.2 image-to-video: --image supplies the first frame; the prompt controls
# motion, camera and scene changes (TI2V-5B or I2V-A14B checkpoints).
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <Wan2.2-TI2V-5B.gguf> \
    --prompt "the cat runs toward the camera, cinematic tracking shot" \
    --image first_frame.png --output cat_run.mp4 --backend ggml_cuda

# Thinking / reasoning mode
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal --think

# Tool calling
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal \
    --tools tools.json

# Agent Skills: register a directory of skills and select one for this run. Only
# each skill's one-line description costs context up front -- the model pulls the
# SKILL.md body and any reference files it needs through built-in skills_list /
# skills_read tools that TensorSharp answers in process. --list-skills prints the
# registry (names, descriptions, files, warnings) and exits.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal \
    --skills-dir ~/skills --skill pdf

# With sampling parameters
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend ggml_metal \
    --temperature 0.7 --top-p 0.9 --top-k 40 --repeat-penalty 1.2 --seed 42

# DSpark block speculative decoding (DeepSeek V4.1, every backend): point --model at the
# first shard and --draft-model at a deepseek41-dspark (or the 1017 dflash) drafter GGUF.
# Every emitted token is still drawn from a trunk row, so a greedy run stays byte-exact
# and a sampled one stays in distribution -- --temperature 0 below just makes the
# comparison exact.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf> \
    --backend ggml_cuda --layer-split 2 --draft-model <dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf> \
    --input prompt.txt --max-tokens 200 --temperature 0

# Batch processing (JSONL)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input-jsonl requests.jsonl \
    --output results.txt --backend ggml_metal

# Multi-turn chat simulation with KV-cache reuse (mirrors the web UI behavior)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --multi-turn-jsonl chat.jsonl \
    --backend ggml_metal --max-tokens 200

# Throughput benchmark: best-of-N prefill and decode timing
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal \
    --benchmark --bench-prefill 256 --bench-decode 128 --bench-runs 3

# KV-cache reuse benchmark: measure prefill speedup across multiple chat turns
# (compares with-cache vs forced-reset prefill latency for an 8-turn conversation)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_metal \
    --bench-kvcache --bench-kv-turns 4 --max-tokens 64

# Inspect the rendered prompt and tokenization without running inference
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --dump-prompt

# Compare hardcoded fallback templates against GGUF Jinja2 templates for every
# *.gguf file in a directory (useful when adding new architectures)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --test-templates ~/models

# Tensor parallelism: split a model across 2 GPUs in one process
# (--backend cuda, ggml_cuda, or ggml_vulkan)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --backend cuda --tp 2

# Distributed tensor parallelism: 2 nodes × 2 GPUs each (4 GPUs total)
# Node 0:
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 0 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"
# Node 1:
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 1 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"
```

**Command-line options:**

The options below are case-insensitive and also accept `--option=value`, as on the
server (a switch given a value, or a value option with nothing after it, is a
configuration error). The CLI still ignores a token it does not know, so copy
option names carefully.

| Option | Description |
|---|---|
| `--model <path>` | Model checkpoint (required). For split GGUF, pass the first shard. For Qwen4 BF16 or ModelOpt NVFP4 Safetensors, pass the local snapshot directory, index or an indexed shard. [Qwen4 setup](docs/models/qwen4.md#hugging-face-safetensors) |
| `--input <path>` | Text file containing the user prompt |
| `--input-jsonl <path>` | JSONL file with batch requests (one JSON per line) |
| `--multi-turn-jsonl <path>` | JSONL file for multi-turn chat simulation with KV cache reuse |
| `--output <path>` | Write generated text to this file |
| `--image <path>` | Image file for vision inference |
| `--video <path>` | Video file for video inference |
| `--audio <path>` | Audio file (WAV, MP3, OGG) for audio inference |
| `--pdf <path>` | PDF document input (one-shot mode). Born-digital PDFs have their complete text layer extracted and inlined into the prompt (page cap via `TS_PDF_MAX_PAGES`); scanned PDFs are rasterized to page images and require a vision model (`--mmproj` or a built-in vision encoder). `--input` text becomes the instruction over the document. |
| `--mmproj <path\|none>` | Path to the multimodal projector: an mmproj GGUF, or — for the Gemma 4 family — a HuggingFace `.safetensors` shard holding the vision tower, for checkpoints published without an mmproj (DiffusionGemma's `model-00011-of-00011.safetensors`). A safetensors shard supplies image input only. `none` (any case) loads no projector and skips the lookup below, as on the server. Without `--mmproj`, the CLI looks for a companion projector next to the model only when `--image`, `--audio` or `--video` is given (a video asks for the vision projector as well as the audio one), by the architecture's own file names: Gemma 4 `gemma-4-mmproj-F16.gguf`; Qwen 3.5 family `Qwen3.5-mmproj-F16.gguf`, or for Bonsai2 `Ternary-Bonsai-2-27B-mmproj-BF16.gguf` / `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`; Muse-Glimmer `*mmproj*Muse*Glimmer*.gguf`; GLM-5.x, Mistral 5 and Qwen 3.8 Flash Next `*mmproj*.gguf`; Mistral 3 `mistral3-mmproj.gguf` or `*mmproj*istral*.gguf`; Nemotron-H `*Nemotron*mmproj*.gguf` or `*mmproj*Nemotron*.gguf`; DeepSeek V4.1 `deepseek41.vision.gguf`. A Gemma 4 `.safetensors` vision shard is never auto-detected. |
| `--chat-template-file <path>` | Jinja chat template that replaces the GGUF's `tokenizer.chat_template`, as llama.cpp's `--chat-template-file` does: for a model repository's corrected `chat_template.jinja`, or a GGUF converted without one. Read and parsed before the model loads; a missing, empty or unparsable file is a configuration error (exit 1). Used even for the families TensorSharp normally renders with its own renderer (GPT-OSS, DeepSeek V4.1, MiniMax-M3, GLM-5.2/5.3, Nemotron-H, Hunyuan Dense, Mistral 3, Mistral 5). Only the template text changes: the output parser, the tool-call format and BOS handling stay the model family's. |
| `--max-tokens <N>` | Maximum tokens to generate. Default: none: generation runs until the model ends it or the context window is full, with no thinking budget (`--test`, `--bench-kvcache`, `--multi-turn-test` and DiffusionGemma's block count use 100) |
| `--backend <type>` | Compute backend: `cpu`, `cuda`, `mlx`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`, or `ggml_vulkan`. Default: **auto**, the server's rule ([Automatic backend](#automatic-backend)): `ggml_metal` on macOS; elsewhere `ggml_cuda` when this build has CUDA and the driver reports a usable CUDA device, else `ggml_cpu`. The startup log names the choice and its reason (`Backend: ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)`). |
| `--gpu-device <N>` | Vulkan device index for the `ggml_vulkan` backend on multi-GPU hosts (e.g. an integrated Intel GPU next to a discrete NVIDIA one). Defaults to device 0; use `--list-gpus` to see the indices. Also settable via the `TS_GGML_VULKAN_DEVICE` env var. |
| `--list-gpus` | List the Vulkan devices ggml-vulkan can see (index + adapter name) and exit |
| `--n-cpu-moe <N>` / `-ncmoe <N>` | Keep the routed Mixture-of-Experts weights of the first N layers in system RAM and multiply them on the CPU; attention, norms, the router and the always-active shared expert stay on the accelerator (llama.cpp's `--n-cpu-moe` equivalent). This is what lets a 35B-A3B MoE fit beside a long-context KV cache on a 12-16 GB card. Pass `all` for every layer. Default: 0 on every architecture, DeepSeek V4.1 and GLM 5.x included — a model that does not fit is refused at load with the number of layers that would make it fit, rather than silently offloaded (env `TS_N_CPU_MOE`). |
| `--cpu-moe` / `-cmoe` | Shorthand for `--n-cpu-moe all`. Default: off (env `TS_CPU_MOE`). |
| `--cpu-moe-threads <N>` | Worker threads for the host-side expert matmul. Default: **half** the CPU parallelism this process can actually use (`hardware_concurrency` clamped by the scheduler affinity mask and the cgroup CPU quota), **capped at 64**, on hosts with more than 8; all but one with 3 to 8; one with 2 or fewer. GLM-5.x on its native ggml executor (`glm-dsa`) uses every usable CPU once `--n-cpu-moe` / `--cpu-moe` is on (also on a GPU-less run). The other half is not waste — the accelerator submission threads, and in `TensorSharp.Server.Host` Kestrel and the scheduler, have to be schedulable too, and .NET sizes its own pool from the machine's CPU count rather than the cgroup quota. Sizing this near the quota is a cliff, not a slope: on a 95-CPU quota the hosted 26B MoE measured 20.7 tok/s at 64 threads and 8.2 at 71. Raise it on a dedicated box (env `TS_CPU_MOE_THREADS`). |

**Backend support.** MoE CPU offload is implemented on the GGML backends
(`ggml_cuda`, `ggml_vulkan`, `ggml_metal`, `ggml_cpu`) for every MoE
architecture. The direct-CUDA `cuda` backend serves experts from its own
stacked-expert device buffer. Asking for offload on a combination that does not implement it prints a
`[moe-offload] WARNING` and proceeds without saving VRAM, rather than failing
quietly. Measured on gemma-4-26B-A4B (`--cpu-moe`, peak VRAM): `ggml_cuda`
15244 → 5756 MiB; `cuda` 14261 → 14253 MiB (no-op, warns).

| Option | Description |
|---|---|
| `--max-context <N>` | Context window to allocate, in tokens, overriding the length the GGUF advertises: the command-line spelling of `MAX_CONTEXT` (llama.cpp's `--ctx-size`), and it wins over the variable. Set, it is a **hard limit**: honoured when the caches plus one prompt step fit, refused at load with the numbers when they do not, and a prompt that leaves no room for a reply is a configuration error. Default: the advertised length as a **ceiling**, capped to what the devices hold after the weights load (see `MAX_CONTEXT` below). A value that is not a positive number of tokens is a configuration error. |
| `--kv-cache-dtype <type>` | KV cache precision: `f32`, `f16`, `q8_0`, or `q4_0` (default: auto — the backend/model pick; env `KV_CACHE_DTYPE`). Half-precision / quantized KV caches reduce memory at the cost of small numerical drift; `q4_0` (~0.56 bytes/elem, ~1/7 of f32) is the most aggressive tier for very long (128K–256K) contexts where the KV cache dominates memory. Block-quantized caches (`q8_0`/`q4_0`) run on the GGML backends' flash path, including Qwen4's QSA layers (the shipped [Qwen4 configurations](config/README.md) use `f16`); on `--backend cuda`, `q8_0` runs on the CUDA executor's own flash kernels for every family on the shared decoder runtime (Qwen 3.5/3.6/3.8, Mistral 3, Hunyuan Dense; decode, verify windows and prompt chunks read about half the bytes of `f16`; a route they do not take warns once and runs the generic attention; LFM3, whose sliding-window layers' band and ring routes take F16 caches only there, runs `q8_0` off whole-forward graphs), while `q4_0` keeps the model off whole-forward graphs there (Qwen3.8 Flash Next runs only as graphs, so over `q4_0`, or over `q8_0` with its QSA layers, its first step fails: keep `f16` for it); DeepSeek V4.1 refuses them at load (its caches are F16 on every backend) and runs F16 with a notice for an explicit `f32`. |
| `--prompt-attention <path>` | Arithmetic of a prompt chunk's attention on `--backend cuda` (the CUDA executor). Default: `int8` where it can run, `f16` elsewhere. `int8` runs Q K^T on the INT8 tensor cores and P V on the E4M3 ones, for 256-wide heads over an F16 cache and windows of at least 1,024 keys, in an `sm_120a` / `sm_121a` build; elsewhere (other GPUs, a `q8_0` cache, other head widths) the default runs `f16` without a word, and only an explicit `--prompt-attention int8` warns once. `f16` runs the 16-bit-run prompt kernels, bit for bit the default before issue #383: choose it to keep the earlier numbers. `f32acc` accumulates every tensor-core product in F32 (faster than `f16` on workstation and datacenter GPUs, slower on GeForce parts, which the first use reports). `int8` and `f32acc` failed issue #376's long-context quality gates on a few long code windows (prose and retrieval did not move); `int8` became the default by the maintainer's decision. Decode rows, verify windows and drafts always keep the 16-bit kernels. Env: `TS_PROMPT_ATTENTION` (the flag wins). |
| `--diffusion-products <p>` | Arithmetic of a diffusion model's wide weight products on `--backend ggml_cuda` and `ggml_metal` (an M5-class GPU) (MiniMax-H3-Image, MiniMax-H3 video, Qwen-Image 2.1): `bf16` (the default: as stored, BF16 and Q4_K on cuBLAS BF16), `int8` (the DiT's projections as rotated INT8 products, the ConvRot form of ComfyUI's `*_int8_convrot` files and stable-diffusion.cpp's `--linear-type i8`: each weight is rotated by a block Hadamard matrix, 256 inputs a block, and rounded to 8 bits a row once, when the model loads, and kept on the device in the stored weight's place; each token is rotated and rounded the same way as it is multiplied, on int8 tensor cores or on Metal the GPU's tensor API: faster, and it changes the picture) or `int8-all` (`int8` plus the VAE decoders' F16 projections, `ggml_cuda` only). Other backends run the products as stored (a warning says so). Config key `diffusion-products`; sets `TS_DIFFUSION_PRODUCTS`. Replaces `TS_H3_INT8_MATMUL` (`1` = `int8`, `all` = `int8-all`), which both hosts now refuse. |
| `--nvfp4-prompt-activations <a>` | How an NVFP4 model's weight products quantize the activations of prompt rows (more rows than the 8-bit matvec takes; decode rows default to 8-bit activations): `fp4` (the default, as llama.cpp: activations rounded to NVFP4 and the product run W4A4 on the block-scaled FP4 tensor cores) or `q8` (W4A8: activations rounded to 8 bits per 32 values, as decode rows normally are). It takes effect only on GPUs with FP4 tensor cores (CC 12.x: `sm_120` / `sm_121`). On `--backend ggml_cuda` it applies to the families on the shared decoder runtime (LFM3, Qwen 3.5-3.8 and Mistral 3 among them): each of their NVFP4 products asks ggml-cuda for its q8 route, and so does each MXFP4 product (gpt-oss), which ggml-cuda otherwise runs W4A4 with MXFP4 activations there too. ggml's own `GGML_CUDA_MMQ_PREC`, when set, still overrides that for the whole process. On `--backend cuda` it applies to every family: prompt rows run TensorSharp's int8 tensor-core W4A8 GEMM. Elsewhere (other GPUs, other backends, other families on `ggml_cuda`), `q8` prints one line at load saying it has no effect: prompt rows there already use 8-bit activations, or ggml's default. Measured on an RTX PRO 4500 Blackwell (wikitext-2 test, 32 chunks of 1024 tokens): `q8` takes perplexity from 21.7 to 20.7 on LFM3-1.7B NVFP4 and from 6.56 to 6.44 on Qwen3.8-27B NVFP4, as llama.cpp's own q8 route does. It makes 512-token prompts 24% and 63% slower on `--backend cuda` (23.4k and 2.2k tokens/s). The [Qwen4 batched decode opt-in](docs/models/qwen4.md#hugging-face-safetensors) also consults this setting. Each model reads the choice when it is loaded. No environment variable. |
| `--prompt-products <f16\|int8>` | Arithmetic of a prompt chunk's products with quantized weights on `--backend ggml_metal`. `int8` rounds the rows that a product multiplies to 8 bits, with a scale for every 32 inputs: the neural accelerators of an M5-class GPU multiply INT8 at twice the rate of half precision. `f16` keeps the rows in floating point. Default: the model family's own, `int8` for Mistral 5, Qwen 4 (architecture `qwen4exp`) and Sophon-Realtime v2's thinker, whose prompts kept their quality in the measurements ([Mistral 5](docs/models/mistral5.md#speed), [Qwen 4](docs/models/qwen4.md#speed-on-an-m5-class-mac-ggml_metal)), and `f16` for the others. It applies to chunks of more than 16 prompt rows and to weights in Q4_K, Q5_K and IQ4_XS, to Q8_0 matrices of 4 million weights or more in chunks of 512 rows or more, and to routed experts with a squared ReLU in 1 to 3 bits (Mistral 5's). Replies, verify windows and drafts are never rounded, and neither is anything on a GPU without neural accelerators. No effect on the other backends, which one line at load says when the switch is given (`ggml_cuda` and `ggml_cpu` round the rows of quantized products to 8 bits by themselves). An unknown value is refused at startup. Config key `prompt-products`; no environment variable. |
| `--interactive` / `-i` / `--chat` | Start an interactive REPL chat session (turn-by-turn input/output) with KV cache reuse, slash commands, hot-swappable model/backend/projector, file attachments (image, audio, video, text) and live sampling tuning. See the **Interactive REPL commands** section below for the full list. |
| `--context-compaction <summarize\|drop>` | Interactive chat: what a turn does when the conversation no longer fits the context window. `summarize` (default) has the model write a handoff summary of the oldest turns, which the prompt carries in their place (the newest user requests stay verbatim beside it); the summary is reused by later turns, so it is written once. `drop` removes the oldest complete turns, as before. A summary that cannot be written falls back to `drop` with a note, and none is written when the system prompt leaves it no room. Either way the system prompt and the latest request are kept, and `/save` still writes every turn. `/compact` summarizes on demand. Env: `TS_CONTEXT_COMPACTION`. |
| `--no-prefix-cache` | Disable runtime prefix reuse (it sets `TS_SCHED_PREFIX_CACHE=0`) and interactive system/tool prompt warmup. Radix caching is enabled by default for normal CLI generation, including single-shot, interactive, JSONL, and skill/tool requests. The CLI's cache lives in memory only, so every new process starts cold. Unrelated to `--warmup-runs`, which warms compute kernels. |
| `--system <text>` | System prompt to seed the interactive session (overridden inside the REPL by `/system`) |
| `--system-file <path>` | Read the initial system prompt from a UTF-8 text file (alternative to `--system`) |
| `--think` | Enable thinking/reasoning mode (chain-of-thought). Opt-in for GLM-5.2 / GLM-5.3 (`glm-dsa`) — without it their template closes the reasoning block immediately (`<think></think>`) so the model answers directly, and with it the prompt carries `Reasoning Effort: Max` and leaves the block open for the model to close. GLM-5.3-Flash (`glm5next`) always reasons; this flag cannot disable it. Mistral 5 always reasons as well, with or without the flag, at its `high` effort unless `--reasoning-effort` names another level. GPT-OSS also always reasons before it answers, with or without the flag: its Harmony prompt has no "thinking off", and the CLI renders its `Reasoning:` line at `medium`. Nemotron-H Reasoning-128K sometimes reasons without the flag and closes the block itself; the CLI prints that text as reasoning, not as the answer, and so prints a reply that opens like reasoning ("Okay, ...") only once it is decided: at its `</think>`, its first complete tool call, its end, or after 2,048 characters at most (see [Nemotron-H](docs/models/nemotron.md#12-output-parser-and-chat-template)). `/think on\|off` toggles it inside the REPL. |
| `--tools <path>` | JSON file with tool/function definitions. Wire formats differ by family and the parser is picked from the architecture — GLM 5.x emits XML (`<tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`, one element per argument, values `tojson`-encoded when they are not plain strings) rather than a JSON body, and the server parses that back into the usual OpenAI tool-call fields so clients see the standard shape. |
| `--skills-dir <path>` | Directory to scan for Agent Skills (a folder holding `SKILL.md` files, or a single skill directory). Repeatable; scanned in the order given, up to three levels deep. Without it, every existing `.agents/skills` directory from the working directory up to its Git repository root is used (nearest first; outside a repository only the working directory is checked), followed by a `skills` directory beside the binary, which is created if missing. Explicit roots replace these defaults, and personal/global skill directories are never loaded automatically. A path that does not exist is a startup error naming the flag. Env: `TS_SKILLS_DIR` (a path-separator-separated list). |
| `--skill <name>` | Select a skill for this run, by the name in its `SKILL.md` (which is also its directory name). Repeatable. On tool-capable model families, selection advertises the skill's metadata and scopes the built-in skill tools to it; it does **not** inline the `SKILL.md` body. The body is inlined only as the fallback for a family/request that cannot use tool declarations (including structured-output requests), when it fits the prompt budget. |
| `--list-skills` | Print the skill registry — name, description, origin, bundled files, size, and any load warnings or errors — and exit. |
| `--no-skills` | Turn Agent Skills off entirely: no scanning, no prompt block, no tools. Env: `TS_NO_SKILLS` (anything but `0` counts as on). Beside `--skills-dir`, `--skill`, `--skills-allow-exec` or `--skills-allow-network` it is refused; against a `--config` file's entries the command line's side wins (see `config/README.md`). |
| `--skills-no-discovery` | Do not advertise unselected skills to the model. Without it, every registered skill's name and description are listed so the model can load one you did not think to name; with it, a run sees exactly the skills `--skill` selected. |
| `--mcp <id[,id...]>` | Start servers from the built-in [MCP catalog](docs/mcp.md#the-built-in-catalog) and offer their tools to the model as `mcp__<server>__<tool>`: `filesystem`, `git`, `fetch`, `computer`, `playwright`, `memory`, `time`, `wikipedia`, `arxiv`, `exa`, `context7`, `microsoft-learn`, `deepwiki`, `huggingface`, `grep-app`, `chrome-devtools`, `markitdown`, `youtube-transcript`, `excel`, `word`, `powerpoint`, `duckdb`, `chart`, `mermaid`, `yfinance`, `akshare`, `coingecko`, `image-generation`, `image-editing`, `ffmpeg`, `calculator`, `weather`, `sequential-thinking`. Repeatable; also takes the id of a server of your own (`~/.tensorsharp/mcp-servers.json`). Local servers run through `npx` (Node.js) or `uvx` (uv) at pinned versions, found on `PATH` or where their installers put them (`~/.local/bin`, Homebrew); `filesystem` and `git` are scoped to the working directory; `computer` is part of TensorSharp and [uses the programs on this machine](docs/computer_use.md). In chat, `/mcp on <id>` and `/mcp off <id>` start and stop one, and `/mcp add`, `edit`, `show`, `remove`, `restore` and `import` manage your own. Env: `TS_MCP` (comma-separated). |
| `--mcp-config <file>` | Connect to the MCP servers a JSON file lists (the `mcpServers` shape; see [docs/mcp.md](docs/mcp.md)), beside any `--mcp` servers. A name both use is an error. Env: `TS_MCP_CONFIG`. |
| `--list-mcp` | Print the MCP catalog and your own servers — id, what each server does, maintainer, license, what it needs (`npx`, `uvx`, a program such as FFmpeg, an optional key) and whether it reaches the network — and exit. |
| `--skills-allow-exec` | Allow the model to run a selected skill's bundled scripts through `skills_run`. **Off by default; treat every enabled script as untrusted code.** TensorSharp launches only known interpreters (`.py`, `.js`/`.mjs`, `.sh`, `.bash`) without a shell, scrubs the environment, bounds runtime and output, mounts the selected skill read-only, and runs in the active Web/CLI session or OpenAI/Ollama request workspace (or per-call scratch when code execution is off). The default `--skills-sandbox required` adds OS confinement and refuses execution when it is unavailable; network remains denied unless `--skills-allow-network` is also set. Env: `TS_SKILLS_ALLOW_EXEC` (anything but `0` counts as on). |
| `--skills-max-rounds <n>` | How many times the model may fetch skill content - or run, read and fix code - before it must answer, 1-64 (default: `8`, or `24` when `--code-exec` is on, because writing a file, running it and fixing the traceback takes more steps than reading files; a value set here is used as given either way). Each round is a full generation, so this bounds the cost of a model that keeps mis-naming a file. When the budget runs out the model is told so in the conversation, answers from what it read, and says what it did finish. Env: `TS_SKILLS_MAX_ROUNDS`. |
| `--skills-sandbox <off\|preferred\|required>` | How hard to insist on OS isolation for a skill's scripts. `required` (the default) refuses to run them on a host with no safe sandbox rather than running them unconfined; `preferred` explicitly accepts weaker isolation; `off` keeps only the runner's interpreter, environment, time and output limits. macOS uses `sandbox-exec`; Linux requires `bwrap` 0.12.0 or newer (older releases have a known setup-time symlink escape). Windows Job Objects bound only the process tree, not filesystem or network access, so `required` refuses there and `preferred` is the explicit weaker-isolation opt-in. Env: `TS_SKILLS_SANDBOX`. |
| `--skills-allow-network` | Let a sandboxed skill script reach the network. When `find-skills` is reachable, also enables native `skills_search` / `skills_inspect` and `skills_install` for a writable registry; discovery does not need script execution. Denied by default. Env: `TS_SKILLS_ALLOW_NETWORK`. |
| `--code-exec` | Offer the model four tools: `shell`, `read_file`, `write_file`, and `apply_patch`. `shell` runs commands and tests in an OS sandbox and returns the exit code and merged stdout/stderr. Arguments: `command` (required), `workdir` (that one call only), `timeout_ms`, and `run_in_background` for a background job whose result names a log file. File work uses the dedicated file tools: `read_file` (`path`, `offset`, `limit`) shows current file contents with line numbers rendered `   42 \| text`, and re-reading an unchanged file says so instead of repeating it. `write_file` (`path`, `content`) is reserved for creating new files. Use `apply_patch` for every modification to an existing file, from a single-line edit in one file to changes across multiple files; it also supports creating, deleting, and renaming files in one atomic call. Send the `*** Begin Patch` / `*** End Patch` envelope in its `patch` argument, with `*** Update File:` sections and anchored hunks for updates. It is also reachable through an `apply_patch` heredoc in `shell`, which the host intercepts instead of executing as a command. Read the relevant file contents first and send the smallest patch; do not rewrite existing files through shell commands or `write_file`. The patch matcher follows the reference V4A applier: exact match, then trailing-whitespace-insensitive, then leading-and-trailing-insensitive, then fail. All four tools share a Web/CLI session workspace or an isolated OpenAI/Ollama request workspace across its internal rounds. Only direct callers that provide no workspace receive the shell alone. Every tool is answered in process; none is handed back to the client. Off by default. Env: `TS_CODE_EXEC` (anything but `0` counts as on). |
| `--code-exec-allow-install` | Let the model install the packages it needs (pip / npm) into the active Web/CLI-session or HTTP-request workspace, so later commands — and skill scripts — can import them within that workspace's lifetime; requires `--code-exec`. This permission does **not** give a model-authored command network access. The host reads each recognised install for its tool and package names, validates them, and performs the install itself with an argument vector it built: npm with `--ignore-scripts`; pip with prebuilt wheels only (`--only-binary=:all:`), except on macOS, where the install sandbox confines writes and holds the network to the package index, so pip prefers wheels (`--prefer-binary`) and builds a pure-Python package that publishes none, with every compiler variable (`CC`, `CXX`, `LDSHARED`, `CARGO`, …) pointed at `false`. It substitutes that command with `true` or `false`, preserving `&&`, `\|\|`, pipelines and loops; in `pip install x && python y.py`, `y.py` follows the command network policy (offline by default, unrestricted only with `--code-exec-allow-network`). Source-changing options such as `--index-url`, `-i`, `--find-links`, `--registry`, URL requirements, and installers the host cannot perform (`uv`, `poetry`, `gem`, `cargo`, `go`) are refused; `-r requirements.txt` is read and validated line by line. Env: `TS_CODE_EXEC_ALLOW_INSTALL`. |
| `--code-exec-allow-network` | Give every model-authored command unrestricted host IP-network access: generated code can resolve DNS, fetch URLs, follow redirects, call remote APIs, reach LAN/loopback services and open IP listening sockets. **Off by default** and requires `--code-exec`. Write and home-read confinement remain active on macOS and Linux. Linux additionally bounds descendants with a PID namespace. On macOS, children inherit Seatbelt and ordinary process groups are stopped, but a deliberately detached child can outlive the request; every result reports that gap. macOS denies common `/private/tmp/com.apple.launchd*` pathname sockets while permitting runtime-required Mach lookup and the exact mDNSResponder pathname socket required for DNS, and Linux hides common `/run` endpoints, but this is not a complete local Unix-IPC boundary: macOS retains shared-temporary-directory Unix IPC for compatibility, and Linux's host network namespace may expose abstract sockets and pathname sockets outside `/run`. Other host-readable files and IP services may therefore be reached and exfiltrated; remote prompt injection and untrusted downloads are additional risks. Credential-free host HTTP/SOCKS proxy settings are passed only in this mode. Configured custom-CA bundles up to 16 MiB are read once; only validated public certificates are copied into a read-only per-session snapshot, so the host source path and adjacent data are not exposed. Authenticated proxies need a credential-free host-side forwarder. Package/install-domain allow-lists constrain only the recognised host installer; unrestricted generated code can fetch or execute artifacts directly. This is independent of package installs and of `--skills-allow-network`, which controls `skills_run`. On Windows, `--code-exec-unconfined` is still required. Env: `TS_CODE_EXEC_ALLOW_NETWORK` (anything but `0` counts as on). |
| `--code-exec-packages <list>` | Restrict installs to these package names, comma-separated; anything else is refused and the model is told which names are allowed (default: empty, meaning any package — and at most 16 packages in one install either way). Matching is on the bare name, so a version the model pins (`numpy==2.1.0`) still matches the entry `numpy`. It was retired when the tool surface became a shell, because a model typing its own `pip install` could spell the request in ways a name list could not see; it is back because the **host** performs every install again — it reads the names out of the model's command rather than running that command, and builds the installer's argument vector itself, so the list applies to recognised requests however they were spelled (`pip`, `pip3`, `python -m pip`, a requirements file). Only meaningful with `--code-exec-allow-install`. With `--code-exec-allow-network`, this list is not a security boundary: generated code can fetch or execute artifacts without using the host installer. |
| `--code-exec-install-index <url>` | Point host-performed installs at an operator-selected package index instead of the installer's default. A model-authored `--index-url` is still refused. The index host is added to the install egress allow-list automatically; add any separate download hosts with `--code-exec-install-domains`. Requires `--code-exec-allow-install`. Default: unset. Env: `TS_CODE_EXEC_INSTALL_INDEX`. |
| `--code-exec-install-domains <list>` | Hosts the **host-performed package install** may reach, comma-separated — exact names or `*.suffix` wildcards (default: `pypi.org,files.pythonhosted.org,registry.npmjs.org`; empty disables pinning). Where macOS Seatbelt can pin one loopback port, the installer must use a one-install CONNECT proxy and reaches only these hosts. Bubblewrap cannot pin a port, so Linux instead relies on the host-built installer argument vector, default index and wheels-only policy. This list does not restrict ordinary generated commands after `--code-exec-allow-network` grants them unrestricted host-network access. Env: `TS_CODE_EXEC_INSTALL_DOMAINS`. |
| `--code-exec-timeout <seconds>` | How long one command may run before it is killed (default `120`, up from the 30 s the program runner used, because a shell command is also how packages are installed and how a build or a test suite is run). A call may ask for less or more through `timeout_ms`, up to 10 minutes; a command that runs over is stopped and the model still gets everything it printed first, because a timeout that discards the output only makes it run the command again blind. |
| `--code-exec-temperature <number>` | Optional sampling temperature for turns that can run code, from `0` to `2`. It changes only sampling values still at TensorSharp's built-in defaults, so an explicit client/operator temperature still wins; a negative value clears the override. Coding turns remove the built-in chat repetition penalty even when no temperature is set. Default: unset. |
| `--code-exec-shell <path\|name>` | Which shell to run commands through, when the host's own choice is wrong or absent. Default: `bash`, then `sh`, on macOS and Linux; PowerShell 7 (`pwsh`), then Windows PowerShell, on Windows — where a bare `bash` on PATH is refused on purpose, because it is the WSL launcher and running through it would put the command inside a Linux VM while the job object holds only the launcher on the Windows side. Point this at a real bash (Git Bash, MSYS2) to use one there. The model is told which dialect it is typing into, so this also changes the examples in its tool description. |
| `--code-exec-max-output <bytes>` | How much of one command's output is kept and shown to the model (default `32768`). What does not fit is dropped from the **middle**, keeping the head and the tail: the end of a build or a test run is where the failure is, and head-only truncation discards exactly the part that was wanted. |
| `--code-exec-unconfined` | Run model-authored commands even where the OS cannot confine them. The CLI and server both accept this explicit escape hatch. Windows requires it because a job object bounds the process tree but cannot restrict filesystem or network access; commands there consequently run with this process account's access to both, regardless of the narrower macOS/Linux network switch. Do not enable it on a server reachable by users you do not trust. |

**How the shell is used, and what it may reach.** With a workspace, the shell is
for running programs, searching files and checking results. The model reads a file
with `read_file`, creates one with `write_file` (create-only) and changes an existing
one only with `apply_patch`; then it runs the code, reads its own traceback and
fixes it — which is why `--skills-max-rounds` rises from 8 to 24 when this is on.
Web/CLI keeps one filesystem workspace for
the whole chat session; each OpenAI Chat, OpenAI Responses, Anthropic Messages or
Ollama HTTP request that asks for skills (the only way such a request gets the code
tools) gets a private workspace across its internal tool rounds and deletes it
after the response. Skill scripts share that workspace when code execution is
enabled, so files and host-installed packages remain available for the applicable
session or request. Every shell call is nevertheless a fresh confined process;
do not rely on virtualenv activation, PATH changes, or a resident shell carrying
from one call to the next. What every call does get is the workspace's own tool
directories ahead of the host PATH — its shim, virtualenv and environment `bin`
directories, `node_modules/.bin` and the work directory's `.local/bin` — and on the
desktop hosts an interpreter installed in `.local/bin` is preferred over the host's.
The host installer takes pip requirements and npm registry names, optionally scoped
and versioned (`@scope/tool@1.2.3`); URL, local-path and alias specs are refused.
`npx` and `uvx` fetch a tool and run it in one step, so they run as ordinary
commands only when `--code-exec-allow-network` and `--code-exec-allow-install` are
both on and no `--code-exec-packages` list is set; otherwise they go through the
host's install handling like any other install request. The network rule is the
host's, not the model's: commands are offline by default, and only the operator's
`--code-exec-allow-network` (or `TS_CODE_EXEC_ALLOW_NETWORK`) opt-in gives every
model-authored command unrestricted host IP-network access, including LAN/loopback
services and IP listening sockets. Write and home-read confinement remains active
on macOS and Linux. Linux additionally bounds descendants with a PID namespace.
On macOS, children inherit Seatbelt and ordinary process groups are stopped, but a
deliberately detached child can outlive the request; every result reports that gap.
macOS denies common `/private/tmp/com.apple.launchd*` pathname sockets while permitting runtime-required Mach lookup and the exact mDNSResponder pathname socket required for DNS, and Linux
hides common `/run` endpoints, but this is not a complete local Unix-IPC boundary:
macOS retains shared-temporary-directory Unix IPC for compatibility, and Linux's
host network namespace may expose abstract sockets and pathname sockets outside
`/run`. It is
independent of `--skills-allow-network`, which controls skill scripts and native skill discovery.
`--code-exec-allow-install` also does not imply command networking: the host
performs recognised installs itself — the
line is split into its simple commands (quoting and heredoc bodies respected),
each recognised install is read for its tool and its package names, the host
runs the installer with an argument vector it built, and that command is then
substituted out of the line — `true` when it worked, `false` when it did not —
so the `&&`, the pipeline and the loop body around it still mean exactly what
the model wrote: a failed install does not run what followed a `&&`, and does
run the fallback after a `||`. The failure is reported either way. Giving the install command its own socket was the earlier design, and it
had two holes that could not both be closed: the command line is the model's,
so `--index-url` chose the index, and a socket belongs to the whole line, so
anything sharing it with the install shared its reach — which on a host whose
sandbox cannot pin egress to a proxy was the whole internet. Every result also
says what was *not* confined on this host. The retired `--code-exec-languages`
is refused by name at startup, with no replacement to point at because it has
none: a shell reaches every interpreter on PATH and PATH must contain `/bin`
and `/usr/bin` for the shell to work at all, so `--code-exec` now reports which
interpreters this host has instead of pretending to gate them — and an old
script gets that error instead of watching a setting be ignored.

**Qwen4 embedded MTP:** the Unsloth `UD-Q4_K_XL` package at revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad` contains 40 decoder blocks plus
one NextN block. Keep both shards, point `--model` at the first and add
`--spec --spec-type draft-head` for embedded MTP without a separate `--draft-model`.
The ggml-org package uses a separate MTP sidecar.

The [NVIDIA base preset](config/qwen4-35b-a3b-cuda.json) (`UD-IQ4_XS`) starts with
plain decoding. Add `--spec` for embedded MTP. The [Apple Silicon](config/qwen4-35b-a3b.json)
and [agent](config/agent-qwen4-35b-a3b.json) presets (`UD-Q4_K_XL`) enable the external
DFlash2 drafter when available. Pass `--no-spec` to skip the draft download and
decode normally. See the [Qwen4 model card](docs/models/qwen4.md) for commands.

| Option | Description |
|---|---|
| `--spec` / `--no-spec` | Enable speculative decoding (default off). `--spec` is the explicit opt-in for drafters embedded in the trunk checkpoint — the NextN block of Qwen 3.6, Qwen 3.8 27B, [Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4.md), GLM 5.2 and GLM-5.3, with nothing extra to download — and for `--spec-type ngram`. Only the embedded heads load extra weights. A drafter that ships as its own GGUF is enabled by `--draft-model` alone, and an explicit `--no-spec` vetoes either. The head drafts up to `--spec-draft` tokens and the trunk verifies them in one batched forward; every emitted token still comes from a trunk row, so the stream is the one plain decoding would have produced (argmax under a greedy config, in distribution under a sampler) and this is a speed path only. "The one plain decoding would have produced" holds up to floating point: a multi-row verify and a one-row decode run different kernels, and a greedy token whose top two logits are closer than their disagreement can come out differently (measured and explained in [what greedy parity delivers](docs/speculative_decoding.md#what-greedy-parity-delivers)). Engages on every single-sequence path (`--input`, `--input-jsonl`, `--multi-turn-jsonl`, `--interactive`). **Must be on the command line before the model loads**: for glm-dsa it is what tells the native loader to page the ~3 GiB NextN layer into VRAM, and that layer competes with the KV cache for the memory the context is sized against. Refused under `--tp N>1` on a checkpoint whose draft block borrows the trunk's LM head, which includes GLM 5.2 and GLM-5.3 — on those, speculation engages on single-device or explicit `--layer-split N` placement (no active tensor parallelism). GLM-5.3-Flash (`glm5next`) drafts with its own NextN head on the shared decoder runtime, loading the block only when the run drafts with it, and also takes `--spec --spec-type ngram`; its KDA state is committed from each verify row's saved inputs on a partial rejection (default window 3). Across nodes the driver, which runs the last stage, drafts; see the [GLM card](docs/models/glm.md#speculative-decoding-on-glm-53-flash). Env: `TS_SPEC` (the glm-dsa native loader reads it the way the scheduler does: only `1`, `true`, `yes` or `on` enable, so `TS_SPEC=false` does not page the NextN block in). |
| `--spec-type <name>` | Speculation **algorithm**: `auto` (default, use the checkpoint's own drafter), `draft-head`, `block`, or `ngram`. It only picks the algorithm and does not turn speculation on, so pair it with `--spec`: given without `--spec` or `--draft-model` (and with `TS_SPEC` unset), it — like `--spec-draft` and `--spec-pmin` — leaves speculation off and startup logs a warning that says so. `ngram` needs no trained weights — it drafts by finding where the last few tokens occurred earlier in the context and proposing what followed, so it is strong wherever the answer quotes its input (summarizing, editing, translating, repetitive structured output, agentic loops) and falls back to plain decode elsewhere. It still needs a trunk that can verify a draft, so it is not universal: it runs on the Qwen 3.5 / 3.6 / 3.8 family, GLM 5.x, Muse-Glimmer, Nemotron-H, GPT-OSS, Gemma 4 and Qwen 3.8 Flash Next, among others. DeepSeek V4.1 runs it on every backend, with or without its DSpark drafter. Measured 45.2 tok/s against 31.4 plain (1.44x) on Qwen3.5-9B (Q8_0, `ggml_metal`, M5 Pro) — a checkpoint that ships no draft head at all — with byte-identical output. Env: `TS_SPEC_TYPE`. See [Speculative Decoding in TensorSharp](docs/speculative_decoding.md). |
| `--spec-draft <N>` | Maximum tokens drafted per speculative step (range 1-64, default `8`). Also sizes the native graph cache at load, so pass it alongside `--spec` rather than relying on the default. A block drafter additionally clamps it to its trained block size, which is also its default there — 5 for DSpark, 15 for Muse-Glimmer's DFlash, 7 for Qwen 3.8's DFlash2. On a **recurrent** trunk (Qwen 3.5/3.8's GatedDeltaNet layers) a narrow window is worth far more than a wide one: it bounds both the verify width and the rollback re-forward, and `--spec-draft 3` was 1.6x faster than the default on Qwen3.8-27B. On Qwen 3.5 under the GGML backends a typed value of 8 or more was a **correctness** bug on the removed `Qwen35Model` — nine verify rows diverged from plain greedy — and it has not been re-measured on the shared runtime, so stay at 7 or lower there; see [speculative decoding](docs/speculative_decoding.md). Env: `TS_SPEC_DRAFT`. |
| `--spec-pmin <f>` | Draft-confidence gate in `[0, 1]`; drafting stops at the first token below it, and `0` means never gate. What the number MEANS is the algorithm's business, so each brings its own default: `0.15` for a per-token head (top-1 probability over its top-10 logits), `0.35` for a block drafter (the CUMULATIVE prefix probability — the product of the confidence head's per-position estimates, so the same number is far stricter; lower drafts further and rolls back more, higher falls back to plain decode more often), `0` for n-gram (where it scales the required match length instead). Env: `TS_SPEC_PMIN`. |
| `--draft-model <path>` | Speculative-decoding drafter GGUF (for Mistral 5 also a published DFlash2 `.safetensors` file with its `config.json` in the same directory, see [Mistral 5](docs/models/mistral5.md#speculative-decoding)), for every drafter that ships as its own file — DeepSeek V4.1's DSpark drafter (see [DeepSeek V4.1](docs/models/deepseek41.md#prepare-the-optional-dspark-companion)), Muse-Glimmer's DFlash / DFlash2 and Qwen 3.8's DFlash2 block drafters (see [Muse-Glimmer](docs/models/muse-glimmer.md#3-dflash-speculative-decoding)), Gemma 4's `gemma4-assistant` per-token head, and [Qwen 3.8 Flash Next’s shared MTP head](docs/models/qwen38-flash-next.md#speculative-decoding-with-the-shared-mtp-head) (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, including concurrent requests and reused prefixes). DeepSeek V4.1 accepts a matching `deepseek41-dspark` or 1017 `dflash` file on every backend. Multi-node TP excludes DSpark. The file's own `general.architecture` decides how it loads — you never pick a mechanism. Naming a file here enables speculation by itself; no `--spec` is needed beside it, and an explicit `--no-spec` vetoes it. The draft's hidden size must match the target (pair the 12B target with its 12B draft, not the 26B-A4B one); a mismatched, missing, or incomplete draft GGUF fails fast at startup. Qwen 3.6, Qwen 3.8 27B, [Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4.md), GLM 5.2 and GLM-5.3 embed their NextN block in the trunk GGUF and need no such flag — they take `--spec` instead. A block drafter drafts a whole block per step and the trunk verifies it in one batched forward. Every emitted token is still drawn from a trunk row — with argmax under a greedy config, with the run's own sampler otherwise — so the output stream is unchanged either way, up to floating-point near-ties between the verify and decode kernels ([what greedy parity delivers](docs/speculative_decoding.md#what-greedy-parity-delivers)). Block drafting engages on every single-sequence path (`--input`, `--multi-turn-jsonl`, `--interactive`). Muse-Glimmer and Qwen 3.8 use the shared runtime's [DFlash / DFlash2 drafter](docs/speculative_decoding.md#where-it-runs). For Muse-Glimmer under `--tp N` > 1 the CLI declines a DFlash / DFlash2 drafter with a warning and serves standard decoding. Env: `TS_SPEC_DRAFT_MODEL`. **Nemotron-H** takes the Nemotron 3.5 MTP head as its own GGUF here (a trunk that embeds its NextN block takes `--spec` instead), and Nemotron 3.5 Lightning's DFlash and DSpark block drafters (`dflash-` / `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf` from the ggml-org repository), which draft as the shared runtime's block-draft graph programs (see [Nemotron-H](docs/models/nemotron.md#block-drafters-dflash--dspark)). **GPT OSS** takes the gpt-oss-20b DFlash block drafter (`gpt-oss-20b-DFlash.gguf` from EntityDeletr/gpt-oss-20b-DFlash-GGUF), which drafts as the shared runtime's block-draft graph programs (see [GPT OSS](docs/models/gptoss.md#8-serving-mechanisms)). |
| `--temperature <f>` | Sampling temperature (0 = greedy) |
| `--top-k <N>` | Top-K filtering (0 = disabled) |
| `--top-p <f>` | Nucleus sampling threshold (1.0 = disabled) |
| `--min-p <f>` | Minimum probability filtering (0 = disabled) |
| `--repeat-penalty <f>` | Repetition penalty (1.0 = none) |
| `--repeat-last-n <N>` | How many of the most recent tokens the repeat / presence / frequency penalties consider. `0` disables history penalties, `-1` uses the whole history (default: 64). The same spelling as the server and the `repeat_last_n` request field, so one config key drives both hosts; the former CLI-only `--penalty-last-n` is removed (see below). |
| `--presence-penalty <f>` | Presence penalty (0 = disabled) |
| `--frequency-penalty <f>` | Frequency penalty (0 = disabled) |
| `--seed <N>` | Random seed for **text** sampling (-1 = non-deterministic). Image and video generation take their noise from `--diffusion-seed` instead. |
| `--stop <string>` | Stop sequence (can be repeated) |
| `--dump-prompt` | Render the prompt + tokenization and exit (no generation) |
| `--benchmark` | Run a synthetic prefill/decode throughput benchmark |
| `--bench-prefill <N>` | Synthetic prefill length in tokens (default: 32) |
| `--bench-decode <N>` | Synthetic decode length in tokens (default: 64) |
| `--bench-runs <N>` | Number of benchmark runs; reports best and average (default: 1) |
| `--bench-kvcache` | Run a multi-turn KV-cache reuse benchmark (with-cache vs forced-reset prefill) |
| `--bench-kv-turns <N>` | Number of conversation turns for `--bench-kvcache` (default: 4, max: 8) |
| `--bench-chunked` | Run a chunked-prefill micro-benchmark (Gemma 4) |
| `--bench-fixed-tokens` | Feed a predetermined decode-token stream and time inference without host greedy sampling, for llama-bench-style comparison. An untimed greedy correctness chain is still reported |
| `--bench-random-tokens` | Like `--bench-fixed-tokens`, but the prompt and decode ids are drawn uniformly from the whole vocabulary, new ones every run (seeded), as llama-bench draws them. Use it for models whose per-token tables or experts are read from disk, which a repeating prompt keeps cached |
| `--warmup-runs <N>` | Number of throw-away forward passes before timing real text / multimodal prompts (default: 0) |
| `--test-chunked-prefill` | Run the chunked-prefill correctness check (compares chunked vs non-chunked logits) |
| `--correct-prefill <N>` | Prompt length used by `--test-chunked-prefill` |
| `--correct-decode <N>` | Decode length used by `--test-chunked-prefill` |
| `--diffusion-steps <N>` | DiffusionGemma denoising steps per block (default: 48). For Qwen-Image-2.1, the FlowMatch-Euler step count — omit for auto (40, or the step count of a `--lora` plug-in's sampling recipe; Qwen-Image-2.1-Turbo runs 8, the only count it takes). MiniMax-H3 defaults to 20; under a [Turbo plug-in](#minimax-h3-turbo-plug-ins) it samples exactly the plug-in's 8 or 4 steps, and any other value is refused at startup. LTX 2.5 accepts only 8 (plus 3 refinement steps); CFG is fixed at 1. |
| `--diffusion-seed <N>` | Noise seed for the diffusion paths: DiffusionGemma's deterministic sampler and Qwen-Image-2.1 (default: 0), and video generation (LTX 2.5, Wan, MiniMax-H3), where leaving it out draws a fresh random seed each run. This is the seed that decides what a clip looks like — `--seed` is the text sampling seed and does not affect it. A Qwen-Image-2.1 picture depends on the seed and its size; an edit's noise also depends on its `--image` pictures, so editing a picture at the seed it was drawn with does not restart from its own noise ([seeds and edits](docs/models/qwenimage21.md#seeds-and-edits)). |
| `--diffusion-blocks <N>` | DiffusionGemma block-autoregressive canvas count. `0` derives the count from `--max-tokens` and the model canvas length. |
| `--image <path>` | Input image for image editing (also the image input for multimodal chat); repeat it for multiple references. Every `--image` is a reference, in command-line order, and the prompt names the pictures the way the model does: Qwen-Image-2.1 tags them `<image1>`, `<image2>`, … ahead of the prompt; MiniMax-H3-Image (up to 16) calls them `<Picture 1>`, `<Picture 2>`, … Without `--image`, either model generates an image from the prompt instead. |
| `--mask <path>` | Mask for a Qwen-Image-2.1 or MiniMax-H3-Image edit, at the first input image's exact dimensions (MiniMax-H3-Image's `<Picture 1>`). Requires `--image`; additional images remain references. Preserves source dimensions and unselected decoded RGBA pixels. See [Masked image editing](#masked-image-editing). |
| `--mask-mode <mode>` / `--mask-invert` | `grayscale` (default): white edits, black protects and gray blends. `alpha`: transparent edits, opaque protects. `--mask-invert` reverses the selection. |
| `--mask-feather <pixels>` | Soften the mask inward in source pixels; range 0–1024, default 0. |
| `--mask-crop` / `--mask-crop-padding <pixels>` | Process the selection with surrounding context, then composite onto the original canvas. Padding is in source pixels; range 0–16384, default 64. Mask settings without `--mask` are rejected. MiniMax-H3-Image crops a selection too small to edit on the whole picture (fewer than 128 of its denoiser tokens) without being asked, with this padding ([details](docs/models/minimax-h3-image.md#masked-edits)). |
| `--mask-preserve-source-alpha` | Keep the first image's alpha exactly while the selection's color is edited (a recolor that keeps the silhouette). Requires `--mask`. See [Transparent pictures](#transparent-pictures). |
| `--mask-foreground-matte <png>` | Take the output alpha inside the selection from a separate opaque grayscale PNG at the first image's size (black transparent, white opaque, gray partial). Requires `--mask`; not with `--mask-preserve-source-alpha`. |
| `--keep-source-size` | Qwen-Image-2.1 or MiniMax-H3-Image edit: return the first `--image`'s exact width and height, so an edit of an edit keeps its size. Sampling uses about the image's own area (Qwen-Image-2.1: at least 1 megapixel and at most the automatic area; MiniMax-H3-Image: at least 2048×2048 and at most 20 megapixels), at about its aspect ratio (the 32-pixel grid rounds both), and the result is resized to the source. Requires `--image`; cannot be combined with `--width`/`--height`. Masked edits keep the source size without it. The server takes it as the per-request field `keepSourceSize`. See [Keeping the source size](#keeping-the-source-size). |
| `--reference-floor <pixels>` | MiniMax-H3-Image edit: the short side below which the `--image` pictures are scaled up before the text encoder and the VAE read them (256–1024; unset: 1024, MiniMax's own). A picture smaller than 1024 then keeps its own size down to the floor: fewer rows in the text encoder and the denoiser, so an edit with small reference photos is much faster, at some risk to the result. 512 is the tested value. Other models refuse it. The server's request field is `referenceFloor`. See [docs/models/minimax-h3-image.md](docs/models/minimax-h3-image.md#reference-floor-opt-in). |
| `--reuse-reference-kv` | MiniMax-H3-Image edit, approximate: the `--image` pictures' attention keys and values are computed at the first step only, and every later step computes only the prompt's and the new picture's rows against them. The first step is the default's; a later one costs about its share of the rows (two 1024×1024 pictures beside a 1024×1024 target: a later step 21% faster on an A40, 37% on an M5 Pro), at some risk to the result. The kept keys and values take about 1.4 MB of device memory a reference row (1,024 rows a 1024×1024 picture); an edit whose keys and values do not fit runs without the reuse and says so. ggml_cuda, ggml_metal and ggml_cpu on one device; other models and setups refuse it. Off by default. The server's request field is `reuseReferenceKv`. See [docs/models/minimax-h3-image.md](docs/models/minimax-h3-image.md#reference-kv-reuse-opt-in-approximate). |
| `--prompt <text>` | Qwen-Image-2.1 generation prompt or edit instruction (falls back to `--input` file contents if omitted). |
| `--output <path>` | Qwen-Image-2.1 output PNG path (default: `generated.png` for generation, `edited.png` for editing). |
| `--cfg <F>` | Qwen-Image-2.1 true-CFG guidance scale (`<= 1` disables the negative pass). Omit for auto: 1.0 for Qwen-Image-2.1 (one transformer prediction per step), or the CFG of a `--lora` plug-in's sampling recipe; a value above 1 adds the negative pass. Shares `--diffusion-steps` / `--diffusion-seed` for step count and seed. On MiniMax-H3 the only accepted value is `1.0` (its default): the checkpoint ships CFG-distilled and anything higher is refused up front rather than run and degraded. `TensorSharp.Server.Host` has no `--cfg` at all — a request body can still carry `cfg`. |
| `--qwen-image-vae <path>` | Override the resolved Qwen-Image-2.1 VAE companion (default: the `qwen_image_2.1_vae*.safetensors` file next to the DiT GGUF). Env: `TS_QWEN_IMAGE_VAE`. |
| `--qwen-image-vl <path>` | Override the resolved Qwen3-VL-8B text-encoder GGUF (default: a `Qwen3VL-8B` / `Qwen3-VL-8B` GGUF next to the DiT). Env: `TS_QWEN_IMAGE_TE`. |
| `--qwen-image-mmproj <path>` | Override the resolved Qwen3-VL-8B mmproj (vision grounding for edits) GGUF (default: a matching `mmproj` GGUF next to the DiT). Env: `TS_QWEN_IMAGE_MMPROJ`. |
| `--qwen-image-variant <base\|turbo>` | Which Qwen-Image-2.1 checkpoint the DiT GGUF holds. The GGUFs name at most their architecture and Turbo has the base checkpoint's tensors, so the host declares it: `turbo` samples Qwen-Image-2.1-Turbo's published 8-step schedule at CFG 1, refuses other step counts and refuses step-distillation `--lora` plug-ins. Default: none — a file name containing the word `turbo` is assumed to be Turbo and the load says so; any other is `base`. Refused with any other model. Env: `TS_QWEN_IMAGE_VARIANT`. See [Qwen-Image-2.1-Turbo](docs/models/qwenimage21.md#qwen-image-21-turbo). |
| `--lora <path>` | LoRA plug-in for Qwen-Image-2.1, MiniMax-H3 (FL2VA), MiniMax-H3-Image or Wan. Wan: a LoRA `.safetensors` file or a `wan-lora` config such as `config/lora/wan-2.2-ti2v-5b-turbo.json` (repeatable; an A14B plug-in adapts the expert its config or file name says, see [the Wan card](docs/models/wan.md#lora-plug-ins)). Qwen-Image-2.1: a LoRA `.safetensors` file or a TensorSharp plug-in config `.json` (see [`config/lora/`](config/lora/)); repeat to stack LoRAs. MiniMax-H3: one `minimax-h3-lora` config only, `config/lora/minimax-h3-fl2v-turbo-8step.json` or `-4step.json`, which locks `--diffusion-steps`, `--flow-shift`, `--sampler` and `--cfg` to its recipe and is refused on the Ref2VA checkpoint. MiniMax-H3-Image: `minimax-h3-image-lora` configs or bare `.safetensors` (diffusers PEFT, ComfyUI or kohya names), repeatable as style adapters, plus at most one speed adapter such as `config/lora/minimax-h3-image-pdmd-2step.json`, which locks `--diffusion-steps` and `--cfg`. Applied unmerged on top of the quantized transformer. A plug-in the model does not take is refused at startup, before the plug-in downloads; when a `--config` still has to download the model, the model's family is checked right after that download (a contradicting sampling flag is refused before it). Default: none. See [Qwen-Image-2.1 LoRA plug-ins](#qwen-image-21-lora-plug-ins), [MiniMax-H3 Turbo plug-ins](#minimax-h3-turbo-plug-ins) and [MiniMax-H3-Image LoRA plug-ins](#minimax-h3-image-lora-plug-ins). |
| `--lora-scale <f>` | Strength of the preceding `--lora` (multiplies alpha / rank). Default: the plug-in config's `"scale"`, else `1.0`. MiniMax-H3 and MiniMax-H3-Image refuse a negative strength: a speed schedule is distilled at 1, and 0 keeps the adapter's terms with zero up factors. |
| `--lora-config <path>` | Companion config of the preceding `--lora`: a TensorSharp LoRA config, a PEFT `adapter_config.json` or a VideoX-Fun `pdd_config.json`. A MiniMax-H3 plug-in config here must name the preceding `--lora`'s weights file in its `"weights"` entry, and its recipe stays locked. Default: none (a PDD bundle's `pdd_config.json`, and a PEFT `adapter_config.json` beside `adapter_model.safetensors`, are found next to the weights). |
| `--qwen-image-lora` / `--offload-cpu` | **Removed and rejected at startup, including as config-file keys.** Both served only the earlier Qwen-Image-Edit pipeline. `--qwen-image-lora` is replaced by `--lora` above; `--offload-cpu` has no replacement, because Qwen-Image-2.1 keeps its DiT weights resident. |
| `--penalty-last-n` | **Removed and rejected at startup, including as a config-file key** (exit code 1, `Configuration error: --penalty-last-n was removed: …`). It was the CLI-only name of the repeat-penalty window: use `--repeat-last-n <N>`, the spelling both hosts and the `repeat_last_n` request field use. |
| `--paged-kv` / `--no-paged-kv` / `--paged-kv-*` / `--paged-bench*` | **Removed and rejected at startup on both hosts, including as config-file keys.** They configured the standalone paged KV cache (RAM / SSD / Redis block tiers and block quantization), which only `--paged-bench` ever built. Request KV state is engine-owned, and prompt reuse across requests is the engine's radix prefix cache, on by default (`--no-prefix-cache` turns it off). The `TS_KV_PAGED_CACHE`, `TS_KV_BLOCK_SIZE`, `TS_KV_CACHE_MAX_RAM_MB`, `TS_KV_CACHE_SSD_DIR`, `TS_KV_CACHE_MAX_SSD_MB`, `TS_KV_PAGED_QUANT_BITS`, `TS_KV_CACHE_REDIS_URL` and `TS_KV_CACHE_REDIS_TTL_MINUTES` variables that cache read are refused at startup too. |
| `--width <px>` / `--height <px>` | Output size for Qwen-Image-2.1 and video generation. Default: `0` — auto (Qwen-Image-2.1: 2048×2048 for generation, or about that area at the first reference's aspect ratio for editing — 1024×1024 (1 MP) on the pure-C# `cpu` backend — and explicit sizes must be multiples of 32; MiniMax-H3: 640×384 for text-to-video and named references (a plain `--image` on Ref2VA keeps that area at its aspect), while i2v/fl2v take the canvas from the first keyframe by MiniMax's 768p recipe — its aspect at a 768-pixel short edge, under 768×1344's area, on the nearest multiple of 32 — because those modes keep the keyframe's framing and a smaller canvas blurs its faces ([sizes](docs/models/minimax-h3.md#sizes-and-settings)); Wan: the model's native area at the input image's aspect ratio, 1280×704 for TI2V-5B and 832×480 otherwise). LTX 2.5 video defaults to 1024×1024 output with both sides positive multiples of 64; see its two-stage recipe below. |
| `--video-frames <N>` | Video frame count, snapped to the model's temporal grid (`4k+1` for Wan; `17k+5` for MiniMax-H3 — 5, 22, 39, 56, 73, 90 …). Default: 33; 49 for Wan2.2-TI2V, 22 for MiniMax-H3. `1` generates a still image where the model supports it (use `--output out.png`). LTX 2.5 defaults to 17 and requires `8k+1` frames; it does not snap an invalid request. |
| `--fps <N>` | Playback frame rate of the saved MP4 (default: 16; 24 for Wan2.2-TI2V). Models trained at a fixed rate (MiniMax-H3, 24 fps) override any other value. LTX 2.5 defaults to 24 fps. |
| `--flow-shift <F>` | FlowMatch timestep shift (default: the model's official recipe — 5.0 for Wan 2.2, 12.0 for A14B T2V, 8.0/3.0/5.0 for Wan 2.1, 12.0 for MiniMax-H3, or 6.0 under a MiniMax-H3 Turbo plug-in, which refuses any other value). On models with a joint audio stream this shifts the video stream only. |
| `--sampler <name>` | Sampler: `unipc` (the official Wan sampler, default for Wan) or `euler`. LTX 2.5 defaults to `euler_ancestral`, the publisher's recipe; `euler` selects deterministic Euler there as a diagnostic. MiniMax-H3 samples with Euler on its own flow-match schedule and does not read it, except under a Turbo plug-in, which refuses any sampler but `euler`. |
| `--negative-prompt <text>` | Negative prompt for classifier-free guidance (default: the model's official negative prompt). Unused at `--cfg 1.0`, where no negative pass runs — so it does nothing at all on MiniMax-H3, which only accepts `--cfg 1.0`. |
| _(step-distilled checkpoints)_ | Auto-detected from the DiT file name (`Turbo`, `distill`, `Lightning`, `lightx2v`, `FastWan`, `-dmd`, or an explicit `…-4steps-…` / `…8step…` for 1–16): the pipeline switches to that step count with guidance off, turning the official 50-step × CFG recipe's 100 DiT passes into 4. This is the single biggest speed lever anywhere in TensorSharp — see **[Video generation (Wan)](#video-generation-wan)** below. `--diffusion-steps` / `--cfg` override it. |
| `--cfg-cache-stride <N>` | Wan guidance cache: run the unconditional CFG pass on one step in `N` and reuse the cached guidance direction in between (default off — every step runs both passes). `2` ≈ 1.30x faster, `3` ≈ 1.43x; approximate, so leave it off when matching a reference sample matters. No effect at `--cfg 1.0`, and therefore none on MiniMax-H3. |
| `--video-vae <path>` | Override the resolved video VAE (`wan_2.1_vae.safetensors` / `Wan2.2_VAE.safetensors`; `minimax_h3_video_vae_fp16.safetensors` for MiniMax-H3). Env: `TS_VIDEO_VAE`. LTX 2.5 requires the preset convolutional video VAE; its diffusion decoder uses a separate flag. |
| `--video-text-encoder <path>` | Override the resolved text encoder (dedicated Gemma 4 safetensors for LTX 2.5; UMT5-XXL GGUF for Wan; Qwen3-VL-32B GGUF for MiniMax-H3). Env: `TS_VIDEO_TEXT_ENCODER`. |
| `--video-dit2 <path>` | Second diffusion expert on dual-expert models (Wan 2.2 A14B's high/low-noise partner). Auto-resolved by name when the pair is co-located. Env: `TS_VIDEO_DIT2`. |
| `--audio-vae <path>` | Audio VAE for models that generate an audio track jointly with the video (`minimax_h3_audio_vae_fp32.safetensors`). Without it such a model still produces video, just no audio. Env: `TS_VIDEO_AUDIO_VAE`. |
| `--video-upscaler <path>` | x2 latent upscaler for two-stage video models: LTX 2.5 generates at half the output size, upscales the latent with `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`, then refines at full size. Default: `latent_upscale_models/` beside the model. Env: `TS_VIDEO_UPSCALER`. |
| `--video-diffusion-vae <path>` | Opt-in LTX 2.5 diffusion video decoder (`ltx-2.5-video-vae-bf16.safetensors`): cleaner, with less grain and flicker, but softer than the default convolutional `--video-vae`. MLX and CPU only; CUDA refuses it. Default: off. Env: `TS_VIDEO_DIFFUSION_VAE`. |
| `--video-mode <mode>` | How to read the images you pass, on models with more than one conditioning mode. Default: inferred from what you supply. MiniMax-H3 accepts `t2v` (text only), `i2v` (the image **is** the first frame and gets animated), `fl2v` (first and last frame) and `ref` (the images are identity/appearance references for a **new** scene). `i2v`/`fl2v` need the FL2VA checkpoint and `ref` needs Ref2VA — separate files, not settings, and asking for the wrong one fails with the name of the other. |
| `--end-image <file>` | Last-frame conditioning image, on models that accept one (MiniMax-H3 FL2VA, LTX 2.5). Alone it pins only the last frame (the clip ends on it); with `--image` the clip starts and ends on the two frames. Wan refuses it. LTX 2.5 also supports timed image guides. |
| `--ref-image <file>` | Reference image for reference-conditioned models (MiniMax-H3 Ref2VA): the subject carries over while camera, background and composition come from the prompt. Repeatable up to 9; referred to in the prompt as `<Picture 1>`, `<Picture 2>`, … References are only ever scaled **down** and keep their own aspect ratio, so the output size still comes from `--width`/`--height`. |
| `--ref-video <path>` | Reference video clip — a video **file** or a directory of frames, either way resampled onto the model's own 24 fps and canvas. Repeatable; referred to as `<Video 1>`, `<Video 2>`, … |
| `--ref-video-audio <file>` | Soundtrack for the `--ref-video` at the **same position**: the first pairs with the first, and so on. Separate from `--ref-video` because a container's audio track is not readable through the frame decoder; omit it for a silent reference clip. WAV, MP3 or Ogg. |
| `--ref-audio <file>` | Reference audio clip. Repeatable; referred to as `<Audio 1>`, `<Audio 2>`, … Resampled to the audio VAE's 32 kHz stereo and truncated to the generated clip's duration. |
| `--no-audio` | Skip audio decoding on models that generate an audio track jointly with the video (LTX 2.5, MiniMax-H3), saving the audio VAE's time and memory. Ignored by video-only models. |
| `--wan-vae` / `--wan-te` / `--wan-dit2` / `--video-te` | **Removed and rejected at startup on both hosts, including as config-file keys.** Use `--video-vae`, `--video-text-encoder` and `--video-dit2`. The `TS_WAN_VAE`, `TS_WAN_TE` and `TS_WAN_DIT2` variables are refused too: every video model reads `TS_VIDEO_VAE`, `TS_VIDEO_TEXT_ENCODER` and `TS_VIDEO_DIT2`. |
| `--tp <N>` | Tensor-parallel degree: shard weights within layers over N local GPUs (default `1`). Requires a supported architecture and GPU backend. With `--layer-split P` it selects hybrid placement (P whole-layer stages of N GPUs each, one process) on families that declare it; unsupported requests fail at startup. Env: `TENSORSHARP_TP_DEGREE`. |
| `--layer-split <N>` | Local GPU count for whole-layer placement. Add `--tp-node-id` and `--tp-peers` for supported distributed stage executors; see [multi-node inference](docs/multi-node-inference.md). With `--tp T` above 1 it selects hybrid placement (one process only). Env: `TENSORSHARP_LAYER_SPLIT_DEGREE`. |
| `--tp-node-id <N>` | This node's 0-based ID for multi-node tensor parallelism or layer splitting. Requires `--tp-peers`. |
| `--tp-peers <list>` | Comma-separated `host:port` list of all nodes in the distributed cluster (e.g. `192.168.1.10:9500,192.168.1.11:9500`). Requires `--tp-node-id`. |
| `--test` | Run built-in tokenizer, ChatML-template, and Ollama-comparison tests |
| `--test-templates <dir>` | Validate hardcoded chat templates against GGUF Jinja2 templates for every *.gguf in `<dir>` |
| `--config <path>` | Read options from a JSON config file (command-line options override it). Supports `${variables}` and auto-downloading models via `{ "path": ..., "urls": [...] }`. Repeatable. See [Configuration file](#configuration-file-cli--server). |
| `--log-level <lvl>` | Console + file logger level: `trace`, `debug`, `info`, `warning`, `error`, `critical`, `off` |
| `--log-dir <path>` | Directory for the JSON-line file logger (default: `<binDir>/logs`) |
| `--log-file <0\|1>` | Disable (`0`) or enable (`1`) the file logger (default: enabled) |
| `--log-console <0\|1>` | Disable (`0`) or enable (`1`) the console logger (default: enabled) |
| `--otel-endpoint <url>` | Export OpenTelemetry traces, metrics and logs over OTLP to this collector or dashboard. Sets `OTEL_EXPORTER_OTLP_ENDPOINT`, replacing an inherited value; every other telemetry setting is an environment variable. Default: off. See [Telemetry (OpenTelemetry)](#telemetry-opentelemetry). |

The CLI's companion lookup knows only the file names listed under `--mmproj`, and current repositories often use different ones, so pass the downloaded file explicitly with `--mmproj` for reliable multimodal runs. `TensorSharp.Server.Host` never auto-detects the projector.

**Sampling defaults.** One-shot, JSONL and benchmark runs start greedy (temperature 0, top-k 0, top-p 1, repeat penalty 1.0), so they stay reproducible. `--interactive` does not: it starts from temperature 0.8, top-k 40, top-p 0.95, min-p 0.05 and `--repeat-last-n 64` (the repeat penalty stays at 1.0), then applies the GGUF's own `general.sampling.*` recommendations on top, and prints the chain it resolved. Any sampling flag you pass wins over both; `--temperature 0` gives greedy chat back.

**JSONL input format:**

Each line is a JSON object with `messages`, optional `prompt`, and optional sampling parameters (`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`). A field a line leaves out keeps the command-line value, the `--repeat-last-n` window included:

```json
{"id": "q1", "messages": [{"role": "user", "content": "What is 2+3?"}], "max_tokens": 50}
{"id": "q2", "messages": [{"role": "user", "content": "Write a haiku."}], "max_tokens": 100, "temperature": 0.8}
```

**Interactive REPL commands:**

Once the CLI is launched with `--interactive` / `-i`, you can drive the running session with slash commands. Type `/help` (or `/?`) inside the REPL for the same list. Anything that does not start with `/` is treated as a user turn.

The prompt header summarizes the current state on every turn — model, backend, architecture, context length, projector, conversation depth, and any attachments queued for the next turn (e.g. `[turn 3 (2 attachments pending)]> `). Press Ctrl+C while generating to interrupt the current reply; press Ctrl+C at the prompt to exit.

You can type and submit another prompt while the CLI, TensorAgent, or the server Web UI is reasoning or answering. Submitting guidance interrupts the current response and starts a response using the conversation, partial output, and your new prompt. Rapid submissions are serialized before generation resumes. Stop (or Ctrl+C in the CLI) remains available to interrupt without submitting guidance. Redirected CLI input runs sequentially for scripted conversations.

Conversation:

| Command | Description |
|---|---|
| `/help`, `/?` | Show all interactive commands |
| `/exit`, `/quit` | Leave the session |
| `/cancel`, `/stop` | Interrupt the current response without sending guidance (`/stop <text>` still adds a stop sequence) |
| `/reset`, `/new` | Start a new conversation: clears the history and attachments; the shared system/tool prefix stays cached for reuse |
| `/history` | Print the conversation history |
| `/compact` | Summarize the conversation so far and continue from the summary (the latest exchange stays verbatim). The same summary `--context-compaction summarize` writes when the window fills |
| `/save <file>` | Append the current transcript to a UTF-8 file |
| `/system <text>` | Set the system prompt (empty argument clears it). Resets KV cache. |
| `/skills` | List the registered Agent Skills and which of them are active for this session |
| `/skill <name>` | Toggle one skill on or off for the session. Resets the conversation, as `/system` does — the skills block sits at the front of the prompt. |
| `/mcp` | List the MCP servers: the catalog's and any from `--mcp-config`, which are on, and their tool counts. `/mcp on <id>` starts one and `/mcp off <id>` stops it; the system prompt's tool list changes, so the KV prefix is rebuilt, as `/skill` does. `/mcp add <id> <command> [args...]` (or `<url>`, or a JSON object) adds a server of your own, `/mcp edit <id> {json}` changes one (a catalog server: your copy of it), `/mcp show <id>` prints its settings, `/mcp remove <id>` deletes it (a catalog server: takes it off the list), `/mcp restore <id>` puts a catalog server back, and `/mcp import <file>` adds every server of an `mcpServers` file; they are kept in `~/.tensorsharp/mcp-servers.json` |
| `/think on\|off` | Toggle thinking/reasoning mode for supported models |
| `/multiline on\|off` | Toggle multi-line input (terminate the message with a single `.` on its own line) |

Model and runtime:

| Command | Description |
|---|---|
| `/info`, `/status` | Show the loaded model, backend, architecture, context/vocab size, projector, conversation depth, and pending attachments |
| `/model <path>` | Load a different `.gguf` model on the current backend (resets the session) |
| `/backend <name>` | Reload the current model on a different backend: `cpu`, `cuda`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`, or `ggml_vulkan` |
| `/mmproj <path>` | Load (or replace) the multimodal projector for the current model. Aliases: `/projector`. Unloading one takes a reload: `/model <path>` |

Sampling (live, persists across turns):

| Command | Description |
|---|---|
| `/sampling`, `/show` | Print the current sampling configuration |
| `/max <N>` | Maximum reply length in tokens |
| `/temp <float>` | Sampling temperature (0 = greedy) |
| `/topk <int>` | Top-K filtering (0 = disabled) |
| `/topp <float>` | Top-P / nucleus threshold (1.0 = disabled) |
| `/minp <float>` | Min-P filtering (0 = disabled) |
| `/repeat <float>` | Repetition penalty (1.0 = none) |
| `/presence <float>` | Presence penalty |
| `/frequency <float>` | Frequency penalty |
| `/seed <int>` | Random seed (-1 = non-deterministic) |
| `/stop <text>` | Add a stop sequence |
| `/clearstop` | Remove all stop sequences |

Uploads (queued for the next user turn, then auto-cleared after the turn):

| Command | Description |
|---|---|
| `/image <path>`, `/img <path>` | Attach an image (vision-capable models only) |
| `/audio <path>` | Attach an audio file (Gemma 4) |
| `/video <path>`, `/vid <path>` | Attach a video; frames are extracted automatically (Gemma 4) |
| `/text <path>`, `/file <path>`, `/txt <path>` | Inline up to the first 256 KiB of a UTF-8 text/markdown/csv/code file into the next prompt |
| `/clearattach` | Drop any pending image/audio/video/text attachments without sending a turn |

Quoted paths (single or double quotes) are accepted, so drag-and-drop from a file manager works on macOS. Multimodal commands require a multimodal projector to be loaded — pass `--mmproj` at startup or use `/mmproj <path>` from the REPL.

## Web Application

Run these commands from the repository root after building:

```bash
# Start the server with the exact hosted model
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_metal

# Linux + NVIDIA GPU
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_cuda

# Web research through model-authored code. Network access is deliberately a
# separate opt-in; --skills-allow-network would control bundled skill scripts instead.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf \
    --backend ggml_metal --port 5001 --skills-allow-exec --code-exec \
    --code-exec-allow-install --code-exec-allow-network --max-tokens 256000

# Multimodal models: host an explicit projector too
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --mmproj ./models/mmproj.gguf --backend ggml_cuda

# MiniMax-H3: video and its 32 kHz stereo soundtrack generated together. Steps
# and frame count are startup flags because the Web UI sends no numbers of its
# own. The size is left to the model: text-to-video runs at 640x384, and an
# uploaded keyframe sizes the canvas by MiniMax's 768p recipe, which a wide shot's
# faces need. --video-width/--video-height would pin one size for every mode.
# Each run writes an .mp4 plus a sidecar .wav. See "Video generation with audio
# (MiniMax-H3)" below.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model ./models/minimax_h3_fl2va_pruned-Q4_K.gguf --backend ggml_cuda \
    --video-steps 20 --video-frames 22

# The same host from the config, which includes both conditioning checkpoints.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json

# MiniMax-H3 Turbo: every clip samples the plug-in's 8 steps. Leave --video-steps
# unset (or 8); any other value is refused at startup, before anything downloads.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-8step.json

# Wan video generation, video only: use 121 frames at 24 fps (about five seconds)
# whenever the Web UI or an API request does not supply its own frames / fps value.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/Wan2.2-TI2V-5B.gguf --backend ggml_cuda \
    --video-frames 121 --fps 24

# 121 frames at the TI2V-5B native area is 27k DiT tokens, and self-attention is
# quadratic in that, so a full 50-step run on the BASE checkpoint is hours on a
# laptop-class GPU (measured: ~3 h 30 m on an M5 Pro). Point --model at a
# step-distilled checkpoint instead and the identical request takes 17 m 30 s --
# nothing else changes. See "Video generation (Wan)" below.
# The server logs a per-pass timing plus a running ETA and heartbeats every 30 s,
# and the Web UI shows both; docs/models/wan.md has the full cost table.

# Configure server-wide default sampling parameters
# (used whenever a request does not override the value itself)
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_metal \
    --temperature 0.7 --top-p 0.9 --top-k 40 --repeat-penalty 1.1 \
    --presence-penalty 0.0 --frequency-penalty 0.0 --seed 42 \
    --stop "</s>" --stop "<|endoftext|>"

# Read all of the above from a reusable JSON file (auto-downloads the model on
# first run). See the Configuration file section and config/ for examples.
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/server-basic.json
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/server-basic.json --backend ggml_cpu
```

Open `http://localhost:5000` in your browser — the root URL serves the chat UI (`GET /health` is the liveness endpoint). The web interface supports:

- Multi-turn chat conversations
- Send another instruction during reasoning or answering to interrupt and steer
  the response; **Stop** interrupts without sending a message
- Per-tab chat sessions: each browser tab owns its own tracked conversation history; KV blocks are owned by the inference engine
- A single hosted GGUF selected explicitly with `--model`
- An explicit hosted multimodal projector via `--mmproj` when needed
- Full text and PDF document uploads, plus image, video, and audio uploads for multimodal inference (500 MB per file by default; see `--upload-max-mb`)
- Thinking/reasoning mode toggle
- Tool calling with function definitions
- Agent Skills: a picker for the skills the server has registered (hidden when the server reports no skills)
- One live activity panel for the tool step running now, replaced in place and removed when the reply finishes — completed steps are not kept as a transcript. While the model waits on sub-agents (`wait_agent`), the panel shows a collapsible "wait_agent · N sub-agents" section; expanded, it lists one card per sub-agent in the request's tree (id, role, status, task, current tool, result or error)
- Download chips on the reply for files a `--code-exec` command produced, so getting a file never depends on the model repeating its link; a file written by several runs gets one chip, pointing at the latest run's copy
- Streaming token generation via Server-Sent Events
- Answers rendered from Markdown (tables, code blocks, lists, headings, links). The page builds them as elements rather than parsing the model's text as HTML, so a reply cannot inject markup or script; a link keeps its target only for `http(s)`, `mailto` and the server's own file downloads
- A stats line under each answer: the tokens the turn generated (reasoning and tool calls included), its wall-clock seconds, the decode speed, and how much of the prompt the KV cache served
- DiffusionGemma denoising previews when a `diffusion-gemma` GGUF is hosted (the UI replaces the whole assistant message on each denoising step, then emits the final answer)
- Qwen-Image-2.1 image generation and editing when a `qwen_image` GGUF is hosted: a prompt alone generates an image, a prompt with attached images edits them, and the picture refreshes in place while it denoises. With a MiniMax-H3 or Wan model hosted, a prompt (plus an optional attached image) generates a video instead of chat text
- For a local Qwen-Image-2.1 edit, attach photos and choose **Select area** on the target thumbnail. Paint and save the selection, then describe the change; other photos remain references. **Compare original** switches the result and **Edit again** restores the draft. **Process selected region only** reduces model work with less surrounding context. For a photo with transparent areas, the selection dialog also offers **Transparency**: *As the model draws it* (the default), *Keep the current transparency*, or *From a matte image* with a grayscale PNG the photo's size ([Transparent pictures](#transparent-pictures))
- Enter sends a message; Shift+Enter inserts a new line, and IME composition Enter does not submit
- Backward-compatible queue-status events (the engine itself handles concurrency)
- Message editing and deletion with regeneration from any point in the conversation
- Free scrolling: scroll up to read earlier replies while new tokens stream in; the chat auto-scrolls again as soon as the user scrolls back to the bottom

Use `--model` to choose the hosted GGUF file and `--mmproj` to choose the hosted projector. `TensorSharp.Server.Host` no longer scans a `MODEL_DIR`.

**Server command-line options:**

Running `TensorSharp.Server.Host` (`dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll`) with no arguments prints the full parameter reference (description, default, and an example per option) and exits; `--help` does the same. Pass `--model` at startup for inference. Other options can start a model-less status process, but `/api/models/load` cannot select a GGUF that was not supplied at startup.

| Option | Description |
|---|---|
| `--model <path>` | Model checkpoint to host. For split GGUF, pass the first shard. For Qwen4 BF16 or ModelOpt NVFP4 Safetensors, pass the local snapshot directory, index or an indexed shard. Required for inference. With other options the server can start without it, and `/api/models/load` reports that no model is hosted. [Qwen4 setup](docs/models/qwen4.md#hugging-face-safetensors) |
| `--mmproj <path>` | Multimodal projector: an mmproj GGUF, or — for the Gemma 4 family — a HuggingFace `.safetensors` shard holding the vision tower, for checkpoints published without an mmproj (DiffusionGemma's `model-00011-of-00011.safetensors`). Resolved relative to the model directory when only a filename is given; pass `none` to disable. Requires `--model`. A configured projector's download entry is skipped when `--mmproj` is given on the command line. |
| `--chat-template-file <path>` | Jinja chat template that replaces the `--model` GGUF's `tokenizer.chat_template`, same spelling and meaning as on the CLI. Read and parsed at startup; a missing, empty or unparsable file is a configuration error (exit 1). Applies to the `--model` file only (a model loaded later through `/api/models/load` keeps its own template, and the load says so), so it requires `--model`; not with `--embeddings`. A config file can name it as `"chat-template-file"`, including as a download entry (`{"path": ..., "urls": [...]}`). Only the template text changes: the output parser, the tool-call format and BOS handling stay the model family's. See [Agent clients that run their own tools](TensorSharp.Server.Host/API_EXAMPLES.md#agent-clients-that-run-their-own-tools-pi-codex-opencode). |
| `--embeddings` | Host a supported GGUF embedding encoder instead of a chat model (see [Embedding service](#embedding-service)). Requires `--model`; EmbeddingGemma 2 accepts `--mmproj` for media and backends `cpu`, `mlx`, `cuda`, `ggml_cpu`, `ggml_metal`, or `ggml_cuda`. BERT/XLM-R use CPU or GGML backends. The generation routes — chat, Responses, Ollama, `/v1/systemone`, and `/api/image-generate`, `/api/image-edit` and `/api/video-generate` with their `/stream` forms — answer 400 `This server hosts an embedding model. Use /v1/embeddings or /api/embed.` An explicit `--backend` this machine does not have exits 2 with `error: model load refused: Backend 'X' is not supported on this machine.` |
| `--embedding-threads <N>` / `--embedding-context-size <N>` | CPU threads for the encoder (default: the backend chooses) and the per-input token limit (default: the model's context length; cannot exceed it). Positive integers only. Require `--embeddings`. |
| `--port <N>` / `--host <address>` | Listen port and bind interface (defaults: `5000`, `0.0.0.0` — every interface). On macOS port 5000 is taken by the AirPlay Receiver, so pick another port or turn that off. Env: `PORT` / `HOST`. |
| `--urls <urls>` | Full listen URL(s), semicolon-separated, for what `--port`/`--host` cannot express (HTTPS, several endpoints). `--port`/`--host` win when both are given. Without any of the three, `PORT`/`HOST` apply, then `ASPNETCORE_URLS`. |
| `--backend <type>` | Default compute backend: `cpu`, `cuda`, `mlx`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`, or `ggml_vulkan` (default: **auto** - `ggml_metal` on macOS; elsewhere `ggml_cuda` when this build has CUDA and the driver reports a usable CUDA device, else `ggml_cpu`; see [Automatic backend](#automatic-backend)). The startup log names the backend and why (`Backend: ggml_cuda (auto: CUDA device found: …; --backend overrides)`, or `Backend: cuda (requested by --backend, BACKEND or a --config file)`); if the automatic choice is missing on the machine, startup warns `The platform default backend 'X' is unavailable on this machine (available: …). Using 'Y' instead`. An explicit backend the machine lacks refuses the startup model's load (exit code 2); a model-less server warns and falls back to an available one. |
| `--tp <N>` | Tensor-parallel degree: shard weights within layers over N local GPUs (default `1`). Requires a supported architecture and GPU backend. With `--layer-split P` it selects hybrid placement (P whole-layer stages of N GPUs each, one process) on families that declare it; unsupported requests fail at startup. Env: `TENSORSHARP_TP_DEGREE`. |
| `--layer-split <N>` | Local GPU count for whole-layer placement. Add `--tp-node-id` and `--tp-peers` for supported distributed stage executors; see [multi-node inference](docs/multi-node-inference.md). With `--tp T` above 1 it selects hybrid placement (one process only). Env: `TENSORSHARP_LAYER_SPLIT_DEGREE`. |
| `--tp-node-id <N>` | This node's 0-based ID for multi-node tensor parallelism or layer splitting. The server can only be node `0` (the driver that serves HTTP); start worker nodes with `TensorSharp.Cli`. Requires `--tp-peers`. Env: `TENSORSHARP_TP_NODE_ID`. |
| `--tp-peers <list>` | Comma-separated `host:port` list of all nodes in the distributed cluster, ordered by node ID (e.g. `192.168.1.10:9500,192.168.1.11:9500`). Requires `--tp-node-id`. Env: `TENSORSHARP_TP_PEERS`. |
| `--gpu-device <N>` | Vulkan device index for the `ggml_vulkan` backend on multi-GPU hosts (e.g. an integrated Intel GPU next to a discrete NVIDIA one). Defaults to device 0; use `--list-gpus` to see the indices. Also settable via the `TS_GGML_VULKAN_DEVICE` env var. |
| `--list-gpus` | List the Vulkan devices ggml-vulkan can see (index + adapter name) and exit |
| `--help` | Print the parameter reference (also shown when the server is started with no arguments) and exit |
| `--max-tokens <N>` | Maximum tokens to generate: fills in when a request omits its own limit, and caps a request that asks for more. Applies to Web UI `/api/chat`, Ollama `/api/chat/ollama` and `/api/generate`, OpenAI `/v1/chat/completions` and `/v1/responses`, and Anthropic `/v1/messages`. Default: none: a request without a limit of its own runs until the model ends it or the context window is full, with no thinking budget (the repetition guard still ends a loop), and reserves its KV as it generates rather than up front, so such requests run side by side. Env: `MAX_TOKENS`. |
| `--skills-dir <path>` | Directory to scan for Agent Skills. Repeatable; scanned in the order given, up to three levels deep; an earlier root wins a name clash. Without it, every existing `.agents/skills` directory from the working directory up to its Git repository root is used (nearest first; outside a repository only the working directory is checked), followed by a `skills` directory beside the binary, which is created if missing. That `skills` directory beside the binary is also where `POST /api/skills` uploads land, and the server always scans it first, even when `--skills-dir` is given, so a skill there wins a name clash with any other root. Explicit roots replace only the `.agents/skills` defaults, and personal/global skill directories are never loaded automatically. A path that does not exist is a startup error. Env: `TS_SKILLS_DIR` (a path-separator-separated list). |
| `--skill <name>` | Make a skill active for every Web UI request that does not name its own, and for every API request that asks for skills (`"skills_discovery": true`) without naming its own. Repeatable. A request's `skills` array overrides it. |
| `--list-skills` | Print the skill registry — names, descriptions, files, warnings and load errors — and exit. |
| `--no-skills` | Turn Agent Skills off: no skill is offered to the model, the `/v1/skills` and `/api/skills` routes are not mapped at all, and an OpenAI, Responses or Ollama chat request that names `skills` is rejected with HTTP 400 (`Agent skills are disabled on this server (--no-skills).`) rather than silently ignored. Env: `TS_NO_SKILLS` (anything but `0` counts as on). Beside `--skills-dir`, `--skill`, `--skills-allow-exec` or `--skills-allow-network` it is refused at startup; against a `--config` file's entries the command line's side wins, so `--skills-dir` turns skills on for a preset that turns them off (see `config/README.md`). |
| `--skills-no-discovery` | Do not advertise unselected skills to the model, so each Web UI request sees exactly the skills it named. Per request, `"skills_discovery": false` does the same. A request on the API endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat/ollama`) sees only the skills it names unless it sends `"skills_discovery": true`. |
| `--skills-allow-exec` | Allow `skills_run`. **Off by default. On a shared server this is a remote code execution primitive** — a skill is content somebody uploaded, and the decision to run one of its scripts is made by a model reading that same person's Markdown. Scripts use only known interpreters without a shell, run from the current Web session or private OpenAI/Ollama request workspace (or per-call scratch without code execution), and see the skill itself read-only. The default required sandbox refuses execution when safe OS confinement is unavailable. Env: `TS_SKILLS_ALLOW_EXEC` (anything but `0` counts as on). |
| `--skills-max-rounds <n>` | How many times the model may fetch skill content - or run, read and fix code - before it must answer, 1-64 (default: `8`, or `24` when `--code-exec` is on; a value set here is used as given). Each round is a full generation. Env: `TS_SKILLS_MAX_ROUNDS`. |
| `--skills-sandbox <off\|preferred\|required>` | How hard to insist on OS isolation for a skill's scripts. `required` (the default) refuses to run them on a host with no safe sandbox rather than running them unconfined; `preferred` explicitly accepts weaker isolation; `off` keeps only the runner's interpreter, environment, time and output limits. macOS uses `sandbox-exec`; Linux requires `bwrap` 0.12.0 or newer. Windows Job Objects bound only the process tree, so `required` refuses there and `preferred` is the explicit weaker-isolation opt-in. Env: `TS_SKILLS_SANDBOX`. |
| `--skills-allow-network` | Let a sandboxed skill script reach the network. When `find-skills` is reachable, also enables native `skills_search` / `skills_inspect` and `skills_install` for a writable registry; discovery does not need script execution. Denied by default. Env: `TS_SKILLS_ALLOW_NETWORK`. |
| `--mcp <id[,id...]>` | Start servers from the built-in [MCP catalog](docs/mcp.md#the-built-in-catalog) at startup: `filesystem`, `git`, `fetch`, `computer`, `playwright`, `memory`, `time`, `wikipedia`, `arxiv`, `exa`, `context7`, `microsoft-learn`, `deepwiki`, `huggingface`, `grep-app`, `chrome-devtools`, `markitdown`, `youtube-transcript`, `excel`, `word`, `powerpoint`, `duckdb`, `chart`, `mermaid`, `yfinance`, `akshare`, `coingecko`, `image-generation`, `image-editing`, `ffmpeg`, `calculator`, `weather`, `sequential-thinking`. Repeatable; combines with `--mcp-config` (a name both use is an error). The Web UI's **MCP** button lists the catalog and your own servers and, for a browser on this machine opened with [the link the server prints at start](docs/mcp.md#who-may-change-servers), turns them on and off while the server runs (`GET /api/mcp`, `POST /api/mcp/{id}`) and adds, edits, deletes, restores and imports servers (`PUT`/`DELETE /api/mcp/servers/{id}`, `POST /api/mcp/servers/{id}/restore`, `POST /api/mcp/servers`); what it turns on, and the servers it adds, are kept in `~/.tensorsharp/mcp-servers.json` and start again with the host. A Web UI request can narrow the servers it is offered with `"mcp_servers": ["fetch"]`; a request on the API endpoints gets MCP tools only by listing servers that way, and then the tools of only the servers it lists. Env: `TS_MCP`. |
| `--mcp-config <file>` | Connect to the MCP servers a JSON file lists and offer their tools to the model, beside the host's own (as Codex does): the `mcpServers` shape Claude Desktop, Cursor and MCP server READMEs use, `{"mcpServers": {"playwright": {"command": "npx", "args": ["@playwright/mcp@latest", "--headless"]}}}` for a local (stdio) server or `{"url": "https://…/mcp", "headers": {…}}` for a remote (Streamable HTTP) one, plus `env`, `cwd`, `enabledTools`, `disabledTools`, `startupTimeoutSec` (default 30), `toolTimeoutSec` (default 300) and `disabled`; `${env:NAME}` in a value reads that variable. Tools are named `mcp__<server>__<tool>`. This is how a browser (Playwright MCP), a desktop (a computer-use server) or any service with an MCP server becomes a tool. The servers are the operator's: they run with the host's permissions, outside the code sandbox, and every tool they list is offered to every request that offers host tools (never to a client that runs its own tool loop) unless the filters leave it out. A malformed file stops startup; a server that does not start is a warning and offers no tools. See [docs/mcp.md](docs/mcp.md). Env: `TS_MCP_CONFIG`. |
| `--code-exec` | Offer the model the `shell`, `read_file`, `write_file` and `apply_patch` tools. `shell` runs a real command line and returns its exit code plus merged stdout/stderr; use `write_file` to create new files and `apply_patch` for every modification to one or multiple existing files. Web UI keeps one workspace per chat session. An OpenAI Chat, OpenAI Responses, Anthropic Messages or Ollama HTTP request gets the tools only when it asks for skills (`"skills"` or `"skills_discovery": true`), then a private workspace across its internal tool rounds that is deleted after the response. Commands run in a required OS sandbox on macOS/Linux, and the server refuses to run them if confinement is unavailable unless the operator explicitly sets `--code-exec-unconfined`; Windows always needs that escape hatch. Network is denied independently by default and enabled only by `--code-exec-allow-network`. All built-in tools are answered in process rather than returned to the API client. Off by default. Env: `TS_CODE_EXEC` (anything but `0` counts as on). |
| `--code-exec-allow-install` | Let the model install pip/npm packages into the active Web-session or HTTP-request workspace; requires `--code-exec`. This permission does **not** give model-authored commands a socket. TensorSharp reads recognised install commands, validates package names, performs installs with a host-built argument vector (prebuilt wheels and no install scripts; on macOS also sandboxed pure-Python source builds), and substitutes `true` or `false` back into the command line. Later generated code remains offline unless `--code-exec-allow-network` is separately set. Env: `TS_CODE_EXEC_ALLOW_INSTALL`. |
| `--code-exec-allow-network` | Give every model-authored command unrestricted host IP-network access: generated code can resolve DNS, fetch URLs, follow redirects, call remote APIs, reach LAN/loopback services and open IP listening sockets. **Off by default** and requires `--code-exec`. Write and home-read confinement remain active on macOS and Linux. Linux additionally bounds descendants with a PID namespace. On macOS, children inherit Seatbelt and ordinary process groups are stopped, but a deliberately detached child can outlive the request; every result reports that gap. macOS denies common `/private/tmp/com.apple.launchd*` pathname sockets while permitting runtime-required Mach lookup and the exact mDNSResponder pathname socket required for DNS, and Linux hides common `/run` endpoints, but this is not a complete local Unix-IPC boundary: macOS retains shared-temporary-directory Unix IPC for compatibility, and Linux's host network namespace may expose abstract sockets and pathname sockets outside `/run`. Other host-readable files and IP services may therefore be reached and exfiltrated; remote prompt injection and untrusted downloads are additional risks. Credential-free host HTTP/SOCKS proxy settings are passed only in this mode. Configured custom-CA bundles up to 16 MiB are read once; only validated public certificates are copied into a read-only per-session snapshot, so the host source path and adjacent data are not exposed. Authenticated proxies need a credential-free host-side forwarder. Package/install-domain allow-lists constrain only the recognised host installer; unrestricted generated code can fetch or execute artifacts directly. This is independent of `--code-exec-allow-install` and `--skills-allow-network`. On Windows, `--code-exec-unconfined` is still required. Env: `TS_CODE_EXEC_ALLOW_NETWORK` (anything but `0` counts as on). |
| `--code-exec-packages <list>` | Restrict installs to these package names, comma-separated; anything else is refused and the model is told which names are allowed (default: empty, meaning any package — and at most 16 packages in one install either way). Matching is on the bare name, so a version the model pins (`numpy==2.1.0`) still matches the entry `numpy`. It was retired when the tool surface became a shell, because a model typing its own `pip install` could spell the request in ways a name list could not see; it is back because the **host** performs every install again — it reads the names out of the model's command rather than running that command, and builds the installer's argument vector itself, so the list applies to recognised requests however they were spelled (`pip`, `pip3`, `python -m pip`, a requirements file). Only meaningful with `--code-exec-allow-install`. With `--code-exec-allow-network`, this list is not a security boundary: generated code can fetch or execute artifacts without using the host installer. |
| `--code-exec-install-index <url>` | Point host-performed installs at an operator-selected package index. Model-authored source-changing options remain refused. The index host is admitted through the install egress allow-list automatically; list any separate download host with `--code-exec-install-domains`. Requires `--code-exec-allow-install`. Default: unset. Env: `TS_CODE_EXEC_INSTALL_INDEX`. |
| `--code-exec-install-domains <list>` | Hosts the **host-performed package install** may reach, comma-separated — exact names or `*.suffix` wildcards (default: `pypi.org,files.pythonhosted.org,registry.npmjs.org`; empty disables pinning). This does not restrict ordinary generated commands after `--code-exec-allow-network` grants them unrestricted host-network access. Env: `TS_CODE_EXEC_INSTALL_DOMAINS`. |
| `--code-exec-timeout <seconds>` | How long one command may run before it is killed (default `120`, up from the 30 s the program runner used, because a shell command is also how packages are installed and how a build or a test suite is run). A call may ask for less or more through `timeout_ms`, up to 10 minutes; a command that runs over is stopped and the model still gets everything it printed first, because a timeout that discards the output only makes it run the command again blind. |
| `--code-exec-temperature <number>` | Optional sampling temperature for coding turns, from `0` to `2`; explicit request/operator sampling still wins and a negative value clears the override. Coding turns remove the built-in chat repetition penalty either way. Default: unset. |
| `--code-exec-shell <path\|name>` | Which shell to run commands through, when the host's own choice is wrong or absent. Default: `bash`, then `sh`, on macOS and Linux; PowerShell 7 (`pwsh`), then Windows PowerShell, on Windows — where a bare `bash` on PATH is refused on purpose, because it is the WSL launcher and running through it would put the command inside a Linux VM while the job object holds only the launcher on the Windows side. Point this at a real bash (Git Bash, MSYS2) to use one there. The model is told which dialect it is typing into, so this also changes the examples in its tool description. |
| `--code-exec-max-output <bytes>` | How much of one command's output is kept and shown to the model (default `32768`). What does not fit is dropped from the **middle**, keeping the head and the tail: the end of a build or a test run is where the failure is, and head-only truncation discards exactly the part that was wanted. |
| `--code-exec-unconfined` | Run model-authored commands even where the OS cannot confine them. The server and CLI both accept this explicit escape hatch. Windows requires it and consequently leaves filesystem and network access unconfined; do not enable it on a server reachable by users you do not trust. |

**How the shell is used, and what it may reach.** The shell runs programs,
searches files and checks results; the model reads a file with `read_file`,
creates one with `write_file` (create-only) and changes an existing one only with
`apply_patch`, then runs the code, reads the traceback and fixes it — which is why
`--skills-max-rounds` rises from 8 to 24 when this is on. Web UI keeps one filesystem workspace per chat session. Each OpenAI
Chat, OpenAI Responses, Anthropic Messages or Ollama HTTP request that asks for
skills (`"skills"` or `"skills_discovery": true`; without that it gets no code tools)
instead gets a private workspace across its internal tool rounds, and the server
deletes it after the response.
Files and host-installed packages remain available within that lifetime, but
each shell call is a fresh confined process; do not rely on virtualenv activation,
PATH changes, or a resident shell surviving between calls. The network rule
belongs to the host, not to the model: commands are offline by default, while
`--code-exec-allow-network` / `TS_CODE_EXEC_ALLOW_NETWORK` gives every generated
command unrestricted host IP-network access, including LAN/loopback services and
IP listening sockets. Write and home-read confinement remains active on macOS
and Linux. Linux additionally bounds descendants with a PID namespace. On macOS,
children inherit Seatbelt and ordinary process groups are stopped, but a deliberately
detached child can outlive the request; every result reports that gap. macOS denies
common `/private/tmp/com.apple.launchd*` pathname sockets while permitting runtime-required Mach lookup and the exact mDNSResponder pathname socket required for DNS, and Linux hides common
`/run` endpoints, but this is not a complete local Unix-IPC boundary: macOS
retains shared-temporary-directory Unix IPC for compatibility, and Linux's host
network namespace may expose abstract sockets and pathname sockets outside
`/run`. Generated code can send other host-readable data away.
`--skills-allow-network` is separate and controls skill scripts and native skill discovery.
Package-install permission also does not grant shell network access;
the host performs recognised installs itself — it reads the tool and package
names out of each recognised install, runs the installer with an argument vector
it built, and substitutes
that command out of the line — `true` when it worked, `false` when it did not —
so the operators the model wrote around it keep exactly their meaning: nothing
after a failed install's `&&` runs, and its `||` fallback does. The failure is
reported either way. Giving the install command its own socket was the earlier
design, and it had two holes
that could not both be closed: the command line is the model's, so
`--index-url` chose the index, and a socket belongs to the whole line, so
anything sharing it with the install shared its reach — which on a host whose
sandbox cannot pin egress to a proxy was the whole internet. The retired
`--code-exec-languages` is refused by name at startup and has no replacement to
point at, because a shell reaches every interpreter on PATH, so a deployment
script carried over from the old surface fails with that in the message instead
of quietly losing a setting.

| Option | Description |
|---|---|
| `--video-width <px>` | Default output width for video generation when a Web UI or API request omits `width`; alias `--width`. **The main quality lever on the server**, because the Web UI sends no size of its own — without it every clip comes out at the model default. `640` (with `--video-height 384`) is the documented starting point for MiniMax-H3. Rounded up to the model's grid. |
| `--video-height <px>` | Default output height when a request omits `height`; alias `--height`. If only one of the two is given, MiniMax-H3 takes the other from the conditioning image's aspect ratio, which is what stops a 4:3 photo being stretched into a 16:9 frame. |
| `--video-steps <N>` | Default denoising steps when a request omits `steps` — the quality/time trade-off after resolution. MiniMax-H3's own default is `20`; `16`–`24` is visibly cleaner, past ~30 gains little. For fewer MiniMax-H3 steps, load a [Turbo plug-in](#minimax-h3-turbo-plug-ins) with `--lora` instead: it samples exactly the 8 or 4 steps it was distilled for, so leave this unset or set it to that count; any other value is refused at startup, and a request's own `steps` likewise. LTX 2.5 accepts only 8 as the first-pass schedule, followed by 3 refinement steps. |
| `--video-mode <mode>` | Default conditioning mode when a request omits `videoMode`: `t2v` (text only), `i2v` (the image is the first frame and is animated), `fl2v` (first **and** last frame pinned) or `ref` (the images are identity/appearance references for a new scene). Omit it and each request's mode is inferred from what it supplies, which is usually what you want; pin it for a deployment that only offers one. |
| `--video-frames <N>` | Default output frame count for video generation when a Web UI or API request omits `frames`. Snapped to the model's temporal grid — `4k+1` for Wan, where `121` frames at 24 fps is about five seconds; `17k+5` for MiniMax-H3. Without this flag, the model default is `33` (`49` for Wan 2.2 TI2V, `22` for MiniMax-H3). An explicit request `frames` value overrides this default. LTX 2.5 defaults to 17 and requires `8k+1` frames; it does not snap an invalid request. |
| `--fps <N>` | Default playback frame rate for the generated MP4 when a Web UI or API request omits `fps`. Without this flag, the model default is `16` fps (`24` for Wan 2.2 TI2V). An explicit request `fps` value overrides this default; changing only FPS changes playback speed rather than the generated frame count. Models trained at a fixed rate (MiniMax-H3, 24 fps) override any other value. LTX 2.5 defaults to 24 fps. |
| `--video-vae <path>` | Override the resolved video VAE (`wan_2.1_vae.safetensors` / `Wan2.2_VAE.safetensors`; `minimax_h3_video_vae_fp16.safetensors` for MiniMax-H3). Default: a same-directory scan next to the DiT, `VAE/` subfolders included. Env: `TS_VIDEO_VAE`. LTX 2.5 requires the preset convolutional video VAE; its diffusion decoder uses a separate flag. |
| `--video-text-encoder <path>` | Override the resolved text encoder (dedicated Gemma 4 safetensors for LTX 2.5; UMT5-XXL GGUF for Wan; Qwen3-VL-32B GGUF for MiniMax-H3). Env: `TS_VIDEO_TEXT_ENCODER`. |
| `--video-dit2 <path>` | Second diffusion expert on dual-expert models (Wan 2.2 A14B's high/low-noise partner of `--model`). Auto-resolved by name when the pair is co-located. Env: `TS_VIDEO_DIT2`. |
| `--audio-vae <path>` | Audio VAE for models that generate an audio track jointly with the video (`minimax_h3_audio_vae_fp32.safetensors`). Without it such a model still runs and produces video, just no audio. Env: `TS_VIDEO_AUDIO_VAE`. |
| `--video-upscaler <path>` | x2 latent upscaler for two-stage video models: LTX 2.5 generates at half the output size, upscales the latent with `ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`, then refines at full size. Default: `latent_upscale_models/` beside the model. Env: `TS_VIDEO_UPSCALER`. |
| `--video-diffusion-vae <path>` | Opt-in LTX 2.5 diffusion video decoder (`ltx-2.5-video-vae-bf16.safetensors`): cleaner, with less grain and flicker, but softer than the default convolutional `--video-vae`. MLX and CPU only; CUDA refuses it. Default: off. Env: `TS_VIDEO_DIFFUSION_VAE`. |
| `--qwen-image-vae <path>` / `--qwen-image-vl <path>` / `--qwen-image-mmproj <path>` | Override the Qwen-Image-2.1 companions the server otherwise finds next to the DiT GGUF: the VAE, the Qwen3-VL-8B text encoder and its vision projector (needed for editing). Checked at startup. Env: `TS_QWEN_IMAGE_VAE`, `TS_QWEN_IMAGE_TE`, `TS_QWEN_IMAGE_MMPROJ`. |
| `--qwen-image-variant <base\|turbo>` | Which Qwen-Image-2.1 checkpoint the DiT GGUF holds, same spelling and meaning as on the CLI: `turbo` samples Turbo's 8-step schedule at CFG 1 by default (a request's `steps` may only be 8) and refuses step-distillation `--lora` plug-ins. Applies to every Qwen-Image model the server loads; another model loads without it and the server logs a warning, as for a `--lora` plug-in that a model loaded after startup does not take. Default: none — a file name containing the word `turbo` is assumed to be Turbo and the load says so. Checked at startup. Env: `TS_QWEN_IMAGE_VARIANT`. |
| `--width <px>` / `--height <px>` | Default Qwen-Image-2.1 output size for an image request that names neither a size nor an area (the Web UI sends none); a request that sets its own width/height or target area keeps its own geometry. The default needs both values. A side that is not a multiple of 32 is rounded down to one (never below 32) with a one-time `[qwen-image] WARNING`; with only one side given, or an unparsable or negative value, the default is ignored with a one-time warning and the automatic size (a 2048×2048 area; 1024×1024 on the `cpu` backend) stays. A Qwen-Image server also warns at startup in either case; nothing is refused. A width/height set in the request itself must still be a positive multiple of 32. Env: `TS_QWEN_IMAGE_WIDTH` / `TS_QWEN_IMAGE_HEIGHT`. They are also aliases of `--video-width` / `--video-height`. LTX 2.5 video defaults to 1024×1024 output with both sides positive multiples of 64; see its two-stage recipe below. |
| `--lora <path>` / `--lora-scale <f>` / `--lora-config <path>` | LoRA plug-ins for the hosted Qwen-Image-2.1, MiniMax-H3 (FL2VA), MiniMax-H3-Image or Wan model, same spelling and binding rules as on the CLI (repeat `--lora` to stack Qwen-Image-2.1 plug-ins; scale and config bind to the preceding `--lora`). The files are checked at startup, and a plug-in the startup model does not take is refused there, before the plug-in downloads (a model a `--config` still has to download is checked right after that download); a model loaded later runs without plug-ins it does not take and logs a warning naming them. The startup log lists the set (`LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): ...`). On Qwen-Image-2.1 the set applies to every image request, and a request's `steps` / `cfg` still override a plug-in's sampling recipe. A MiniMax-H3 Turbo plug-in applies to every clip and locks `--video-steps` and a request's `steps`, `flowShift` and `sampler` to its recipe. On MiniMax-H3-Image the set applies to every picture, a speed adapter locks a request's `steps` and `cfg`, and a request's `loras` list replaces the set before its picture runs. See [Qwen-Image-2.1 LoRA plug-ins](#qwen-image-21-lora-plug-ins), [MiniMax-H3 Turbo plug-ins](#minimax-h3-turbo-plug-ins) and [MiniMax-H3-Image LoRA plug-ins](#minimax-h3-image-lora-plug-ins). |
| `--qwen-image-lora` / `--offload-cpu` | **Removed and rejected at startup, including as config-file keys.** Both served only the earlier Qwen-Image-Edit pipeline. `--qwen-image-lora` is replaced by `--lora` above; `--offload-cpu` has no replacement, because Qwen-Image-2.1 keeps its DiT weights resident. |
| `--loras-dir <dir>` | Directory of text-model LoRA adapters, chosen per request with `"lora"` on `/v1/chat/completions` and `/v1/responses` (only `nemotron_h`, `mistral3`, `hunyuan-dense`, `qwen3` and `qwen35` / `qwen35moe` (Qwen 3.5, 3.6 and 3.8) on a single device apply them; anything else is a 400). An adapter is a llama.cpp GGUF adapter (`.gguf`, from `convert_lora_to_gguf.py`) or a `.safetensors` file whose tensors are named `<tensor>.lora_a` / `<tensor>.lora_b` after the base GGUF's tensors; a PEFT adapter as trained (`base_model.model...lora_A.weight` names) is refused with a pointer to that converter. Every adapter at the top level is loaded at startup, after the model, under its file name without the extension; one that does not load is logged with the reason and skipped. `POST /v1/loras` may load more, but only files inside this directory, named relative to it (an absolute path only when it is inside), and at most 32 adapters are held at once (409 beyond that). **Without it, `POST /v1/loras` answers 403**: earlier builds loaded any path the server could read. Keep the directory writable only by the operator. Not with `--embeddings`. Env: `TS_LORAS_DIR` (the flag wins). See [API_EXAMPLES](TensorSharp.Server.Host/API_EXAMPLES.md#text-model-lora-adapters-lora-v1loras). |
| `--temperature <f>` | Sampling temperature (`0` = greedy) |
| `--top-k <N>` | Top-K filtering (`0` = disabled) |
| `--top-p <f>` | Nucleus sampling threshold (`1.0` = disabled) |
| `--min-p <f>` | Min-p filtering (`0` = disabled) |
| `--repeat-penalty <f>` | Repetition penalty (`1.0` = none) |
| `--repeat-last-n <N>` | Tokens of history the repeat / presence / frequency penalties look back over. `0` disables them, `-1` uses the whole history (default: 64). The CLI uses the same spelling; the former CLI-only `--penalty-last-n` is removed and refused at startup on both hosts, also as a config key. Env: `TENSORSHARP_REPEAT_LAST_N`. |
| `--presence-penalty <f>` | Presence penalty (`0` = disabled) |
| `--frequency-penalty <f>` | Frequency penalty (`0` = disabled) |
| `--seed <N>` | Random seed (`-1` = non-deterministic) |
| `--stop <string>` | Stop sequence (can be repeated). Under `--sampling-precedence config` a per-request `stop`/`stop_sequences` list is merged with these; under `request` it replaces them. |
| `--sampling-precedence <config\|request>` | Who wins when a request also carries a sampling parameter you set above. `config` (default) keeps your value — clients such as VS Code Copilot Chat hardcode `temperature`/`top_p` into every request and would otherwise silently override your configuration; parameters you did **not** set still come from the request. `request` restores client-always-wins. Env: `TENSORSHARP_SAMPLING_PRECEDENCE`. |
| `--n-cpu-moe <N>` / `-ncmoe <N>` | Keep the routed MoE weights of the first N layers in system RAM and run their FFN on the CPU (see **Mixture-of-Experts CPU offload** above). `all` offloads every layer. Default: 0 on every architecture, DeepSeek V4.1 and GLM 5.x included; a model that does not fit is refused at load with the number of layers that would make it fit. Env: `TS_N_CPU_MOE`. |
| `--cpu-moe` / `-cmoe` | Shorthand for `--n-cpu-moe all`. Default: off. Env: `TS_CPU_MOE`. |
| `--cpu-moe-threads <N>` | Worker threads for the host-side expert matmul. Default: half the usable CPU parallelism (`hardware_concurrency` clamped by the affinity mask and the cgroup CPU quota), capped at 64, on hosts with more than 8; all but one with 3 to 8; one with 2 or fewer (GLM-5.x on its native executor — `glm-dsa` — uses every usable CPU once experts are offloaded, and also on a GPU-less run). The server needs the other half for Kestrel, the scheduler and the accelerator submission threads; sizing this near the quota collapses throughput rather than degrading (20.7 tok/s at 64 threads vs 8.2 at 71 on a 95-CPU quota). Env: `TS_CPU_MOE_THREADS`. |
| `--max-context <N>` | Context window to allocate for the hosted model, in tokens, overriding the length the GGUF advertises: the command-line spelling of `MAX_CONTEXT` (llama.cpp's `--ctx-size`), and it wins over the variable. Set, it is a **hard limit**: honoured when the caches plus one prompt step fit, refused at load with the numbers when they do not. Default: the advertised length as a **ceiling**, capped to what the devices hold after the weights load (see `MAX_CONTEXT` under **Runtime environment variables** below). It does not size the KV block pool (`TS_SCHED_NUM_BLOCKS`). A value that is not a positive number of tokens is a configuration error (exit 1). |
| `--kv-cache-dtype <type>` | KV cache precision for the hosted model: `f32`, `f16`, `q8_0`, or `q4_0` (quantized caches trade small numerical drift for memory; see the CLI table above for the tier trade-offs). Default: auto — the backend/model pick. Env: `KV_CACHE_DTYPE`. |
| `--context-compaction <summarize\|drop>` | What happens when a conversation no longer fits the model's context window. `summarize` (default) has the model write a handoff summary of the oldest part, as OpenAI Codex's compaction does, and the prompt carries it in place of those messages: the latest request and its newest tool round stay verbatim, messages the summary covers keep the newest user requests (up to a budget) beside it, and the summary is cached by the conversation's content so the next request of the same conversation reuses it and its KV prefix instead of writing it again. A conversation that outgrows the summarized prompt has the earlier summary folded into a new one. `drop` removes the oldest turns and tool rounds with no record of them (the behavior before this option). A summary that cannot be written (a model error, an empty answer) falls back to `drop` with a warning, and none is written when the instructions and the latest request leave it no room (it would be removed again at once). Requests that keep attached documents verbatim are never summarized. Env: `TS_CONTEXT_COMPACTION`. |
| `--prompt-attention <path>` | Arithmetic of a prompt chunk's attention on `--backend cuda`: `int8` (the default where it runs; `f16` elsewhere), `f16` (the earlier default's kernels, bit for bit) or `f32acc` (see the CLI table above for what each runs and where). `int8` moves a few long code windows of issue #376's quality gates; `--prompt-attention f16` keeps the earlier numbers. Decode, verify and draft rows keep the 16-bit kernels. An unknown value is refused at startup. Env: `TS_PROMPT_ATTENTION` (the flag wins). |
| `--diffusion-products <p>` | Arithmetic of a diffusion model's wide weight products on `--backend ggml_cuda` and `ggml_metal` (an M5-class GPU) (MiniMax-H3-Image, MiniMax-H3 video, Qwen-Image 2.1): `bf16` (the default: as stored, BF16 and Q4_K on cuBLAS BF16), `int8` (the DiT's projections as rotated INT8 products, the ConvRot form of ComfyUI's `*_int8_convrot` files and stable-diffusion.cpp's `--linear-type i8`: each weight is rotated by a block Hadamard matrix, 256 inputs a block, and rounded to 8 bits a row once, when the model loads, and kept on the device in the stored weight's place; each token is rotated and rounded the same way as it is multiplied, on int8 tensor cores or on Metal the GPU's tensor API: faster, and it changes the picture) or `int8-all` (`int8` plus the VAE decoders' F16 projections, `ggml_cuda` only). Other backends run the products as stored (a warning says so). Config key `diffusion-products`; sets `TS_DIFFUSION_PRODUCTS`. Replaces `TS_H3_INT8_MATMUL` (`1` = `int8`, `all` = `int8-all`), which both hosts now refuse. |
| `--nvfp4-prompt-activations <a>` | How an NVFP4 model's prompt-row weight products quantize their activations: `fp4` (the default, as llama.cpp: W4A4 on the FP4 tensor cores) or `q8` (W4A8: the default decode precision). Takes effect on CC 12.x GPUs with `--backend cuda` (every family) and `--backend ggml_cuda` (the families on the shared decoder runtime, whose MXFP4 products it covers too); elsewhere `q8` prints one line at load saying it has no effect. See the CLI table above for the routes. Config key `nvfp4-prompt-activations`; no environment variable. |
| `--prompt-products <f16\|int8>` | Whether a prompt chunk's products with quantized weights on `--backend ggml_metal` round their rows to 8 bits (`int8`, faster on an M5-class GPU) or keep them in floating point (`f16`). Default: `int8` for Mistral 5, Qwen 4 and Sophon-Realtime v2's thinker, `f16` for the other families. Replies are never rounded. See the CLI table above for the weights it applies to. An unknown value is refused at startup. Config key `prompt-products`; no environment variable. |
| `--continuous-batching` / `--no-continuous-batching` | Enable (default) or disable iteration-level paged-batching. When enabled the server admits / preempts sequences mid-batch and packs them into one forward pass on models that implement `IBatchedPagedModel`. `--no-continuous-batching` falls back to per-sequence KV-swap on the models that have one (the per-sequence executor's: GLM 5.x (`glm-dsa`), MiniMax-M3, Muse Spark); a model on the shared decoder runtime always runs each request in its own slot in one batched step and ignores it. The former second spellings `--paged-batching` / `--no-paged-batching` are removed and refused at startup on both hosts, also as config keys. |
| `--no-webui` | Do not serve the bundled web UI or prefill its shared skills/tool prompt at startup; `GET /` answers the plain liveness text instead. Every HTTP API endpoint, `/uploads` included, stays up. Model kernel warmup and API prefix caching remain enabled. Env: `TS_NO_WEBUI` |
| `--upload-max-mb <N>` | Per-file cap on client-originated writes: multipart `/api/upload` files and base64 attachments decoded out of chat or Jev requests (default: `500`). The request-body limit of `POST /api/upload` follows the cap and never drops below 500 MB, so raising the cap is how a larger file gets in: upload it there and reference it by path. Every other route keeps the 500 MB request-body limit, and a base64 file grows by about a third on the wire, so an attachment inside a JSON request tops out near 375 MB whatever the cap. Env: `TS_UPLOAD_MAX_MB`. |
| `--upload-quota-mb <N>` | Total budget for the upload directory — client uploads, decoded attachments and generated outputs (edited images, videos). A request that would exceed it is rejected before any model work runs. Default: off. Env: `TS_UPLOAD_QUOTA_MB`. |
| `--upload-ttl-hours <N>` | Delete upload-directory files older than this many hours (fractions allowed). Default: off, because chat sessions reference attachments by path and may reuse them; enable it on a server untrusted clients can reach. Env: `TS_UPLOAD_TTL_HOURS`. |
| `--no-prefix-cache` | Disable runtime radix prefix reuse (it sets `TS_SCHED_PREFIX_CACHE=0`), startup shared-prompt warmup, and persistence between launches. Caching is enabled by default; when the Web UI is enabled, the server forwards its shared prompt at startup and saves the result, so the first message of a process costs the same as any other (measured 21.8s → 0.7s on an agent configuration), and a later launch restores it. The files live in `prefix-cache/<model>/` beside the binary, at most two per model; `TENSORSHARP_PREFIX_CACHE_DIR` moves the root. |
| `--prefix-cache-isolation <lineage\|strict\|shared>` | Who starts from what a conversation computed past the shared system prompt and tools. `shared` (default): every request whose prompt begins the same, so a document asked about in another conversation is not computed again (Qwen4-35B-A3B on an M5 Pro, 8K tokens: first token after 0.14 s instead of 2.4). `lineage`: only that conversation's own later requests. `strict`: on the stateless API routes nobody at all. An answer never holds another conversation's text, but under `shared` how soon it starts, and `cached_tokens`, tell whether someone sent the same text before: **choose `lineage` where the people who use the server must not learn that of one another.** Sets `TS_PREFIX_CACHE_ISOLATION`. See [Conversations that share](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#conversations-that-share). |
| `--prefill-chunk-size <N>` | Prompt tokens per request in a step that also runs answers. Not set (the default), [prompts and running answers take turns](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#which-prompt-a-step-computes): about a third of a second of prompts, then half as long for the answers alone. Set it (for example `256`) where answers must not pause that long; prompts then take longer. Env: `TS_SCHED_PREFILL_CHUNK`. |
| `--spec` / `--no-spec` | Enable speculative decoding (default off). `--spec` is the explicit opt-in for drafters embedded in the trunk checkpoint (the NextN blocks of Qwen 3.6, Qwen 3.8 27B, [Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4.md), GLM 5.2 and GLM-5.3) and for `--spec-type ngram`. Only the embedded heads load extra weights. A drafter that ships as its own GGUF is enabled by `--draft-model` alone, and an explicit `--no-spec` vetoes either. The shared decoder runtime also supports [speculation for concurrent requests](docs/speculative_decoding.md#concurrent-requests). The draft head proposes up to `--spec-draft` tokens per step and the trunk verifies them in one batched forward, with the request's own sampler (penalties included) driving both drafting and verification, so output matches standard decode up to floating-point near-ties between the verify and decode kernels ([what greedy parity delivers](docs/speculative_decoding.md#what-greedy-parity-delivers)). [Gemma 4’s assistant](docs/models/gemma4.md#123-the-drafter-on-the-runtime) runs on every graph executor. Use n-gram instead under tensor parallelism. `--spec` does not turn off radix prefix reuse. GLM-5.3-Flash (`glm5next`) drafts with its own NextN head on the shared decoder runtime, loading the block only when the run drafts with it, and also takes `--spec --spec-type ngram`; its KDA state is committed from each verify row's saved inputs on a partial rejection (default window 3). Across nodes the driver, which runs the last stage, drafts; see the [GLM card](docs/models/glm.md#speculative-decoding-on-glm-53-flash). Env: `TS_SPEC`. |
| `--spec-type <name>` | Speculation algorithm: `auto` (default) / `draft-head` / `block` / `ngram`. It never turns speculation on — neither do `--spec-draft` and `--spec-pmin` — so pair it with `--spec` (or a `--draft-model`); given without either, and with `TS_SPEC` unset, the server logs a startup WARNING that speculation stays off. `ngram` needs no trained weights — it drafts by finding where the last few tokens occurred earlier in the context and proposing what followed, so it is strong wherever the answer quotes its input. The model must support verification on the selected placement. Env: `TS_SPEC_TYPE`. |
| `--spec-draft <N>` | Maximum tokens drafted per speculative step (default `8`; a block drafter clamps it to its trained block size, which is also its default there). On Qwen 3.5 under the GGML backends, keep a typed value at 7 or lower: nine verify rows diverged from plain greedy on the removed `Qwen35Model`, and that has not been re-measured on the shared runtime. Env: `TS_SPEC_DRAFT`. |
| `--spec-pmin <f>` | Draft-confidence gate in `[0, 1]`; drafting stops at the first token below it, and `0` means never gate. Default per algorithm — `0.15` for a per-token draft head (top-1 probability over its top-10 logits), `0.35` for a block drafter (the CUMULATIVE prefix probability, so far stricter), `0` for n-gram. Env: `TS_SPEC_PMIN`. |
| `--draft-model <path>` | Speculative-decoding draft model, for every drafter that ships as its own file (a GGUF; for Mistral 5 also a published DFlash2 `.safetensors` file with its `config.json` in the same directory, see [Mistral 5](docs/models/mistral5.md#speculative-decoding)): DeepSeek V4.1's DSpark drafter GGUF (see [DeepSeek V4.1](docs/models/deepseek41.md#prepare-the-optional-dspark-companion)), Muse-Glimmer's DFlash / DFlash2 and Qwen 3.8's DFlash2 block drafters (see [Muse-Glimmer](docs/models/muse-glimmer.md#3-dflash-speculative-decoding)), Gemma 4's `gemma4-assistant` per-token head, and [Qwen 3.8 Flash Next’s shared MTP head](docs/models/qwen38-flash-next.md#speculative-decoding-with-the-shared-mtp-head) (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, including concurrent requests and reused prefixes). DeepSeek V4.1 accepts a matching `deepseek41-dspark` or 1017 `dflash` file on every backend. Multi-node TP excludes DSpark. The file's own `general.architecture` decides how it loads — the operator never picks a mechanism — and naming a file here enables speculation by itself, with an explicit `--no-spec` as the veto. The draft's hidden size must match the target (e.g. pair the 12B target with its 12B draft, not the 26B-A4B draft); a mismatched or incomplete draft fails fast at startup with a remediation hint. Qwen 3.6, Qwen 3.8 27B, [Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4.md), GLM 5.2 and GLM-5.3 embed their NextN block in the trunk GGUF and need no such flag — they take `--spec` instead. A block drafter drafts a whole block per step and the trunk verifies it in one batched forward. Every emitted token is still drawn from a trunk row — with argmax under a greedy config, with the run's own sampler otherwise — so the output stream is unchanged either way, up to floating-point near-ties between the verify and decode kernels ([what greedy parity delivers](docs/speculative_decoding.md#what-greedy-parity-delivers)). Muse-Glimmer and Qwen 3.8 use the shared runtime's [DFlash / DFlash2 drafter](docs/speculative_decoding.md#where-it-runs). For Muse-Glimmer under `--tp N` > 1 a DFlash / DFlash2 drafter cannot activate, so an explicit one stops server startup (exit code 2) with a message saying to drop `--draft-model`. One caveat under a penalized sampler: a block drafter proposes its whole block in one pass, so the repetition/presence/frequency penalties that verification applies are not applied to the proposal, and acceptance falls as the penalized history grows. A per-token head does not have that problem — its drafts are penalized with the same history. Env: `TS_SPEC_DRAFT_MODEL`. **Nemotron-H** takes the Nemotron 3.5 MTP head as its own GGUF here (a trunk that embeds its NextN block takes `--spec` instead), and Nemotron 3.5 Lightning's DFlash and DSpark block drafters (`dflash-` / `dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf` from the ggml-org repository), which draft as the shared runtime's block-draft graph programs (see [Nemotron-H](docs/models/nemotron.md#block-drafters-dflash--dspark)). **GPT OSS** takes the gpt-oss-20b DFlash block drafter (`gpt-oss-20b-DFlash.gguf` from EntityDeletr/gpt-oss-20b-DFlash-GGUF), which drafts as the shared runtime's block-draft graph programs (see [GPT OSS](docs/models/gptoss.md#8-serving-mechanisms)). |
| `--paged-kv` / `--no-paged-kv` / `--paged-kv-*` | **Removed and rejected at startup, including as config-file keys**, as on the CLI (see the CLI table above): the standalone paged KV cache they configured is gone. Prompt reuse across requests is the radix prefix cache (`--no-prefix-cache`). |
| `--redis-url <url>` | Redis connection string (e.g. `localhost:6379`) for the Responses API store (`--help` lists it under "Responses API store"). Sets `TS_RESPONSES_STORE_REDIS_URL`, which moves that store to Redis (an already-set `TS_RESPONSES_STORE_REDIS_URL` wins; in-memory otherwise; see [Redis-backed shared state](#redis-backed-shared-state)). Startup logs `Redis configured via --redis-url: the Responses API store uses <url>.` |
| `--otel-endpoint <url>` | Export OpenTelemetry traces, metrics and logs over OTLP to this collector or dashboard: an absolute `http://` or `https://` URL, gRPC by default (usually port 4317; 4318 with `OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`). Sets `OTEL_EXPORTER_OTLP_ENDPOINT`, replacing an inherited value; every other telemetry setting is an environment variable, which a `--config` file can set through its `"environment"` object. Default: off. See [Telemetry (OpenTelemetry)](#telemetry-opentelemetry). |

Per-request fields in the chat / generate JSON payloads (e.g. `temperature`,
`top_p`, `top_k`, `min_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`,
`frequency_penalty`, `seed`, `stop`/`stop_sequences`) fill in every parameter
you did **not** configure above. The OpenAI endpoints also take `ignore_eos`
(fixed-length benchmarks: generate through end-of-sequence tokens until `max_tokens`;
see the [API reference](TensorSharp.Server.Host/API_EXAMPLES.md#5-sampling-options)). For a parameter you *did* configure, the
default `--sampling-precedence config` keeps your value and ignores the
request's — many chat clients hardcode `temperature`/`top_p` into every call
with no way for the end user to change them, so an unconfigured server-side
value is the only one a request can move. Pass `--sampling-precedence request`
for the inverse (clients always win), which is what versions before this flag
did unconditionally.

**Sub-agents (multi-agent delegation).** On the server's chat paths —
`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, Ollama `/api/chat/ollama`
and the Web UI's `/api/chat` — a model can hand independent parts of a request to
bounded child agents through five built-in tools (`spawn_agent`, `wait_agent`,
`send_input`, `close_agent`, `list_agents`) and then combine their reports into one
answer. It is on by default for the Web UI's chat, and offered to a request on the
API endpoints only when it sends `"multi_agent": true` (as are the host's skills,
code and MCP tools, which an API request gets only when it asks); the model decides
whether to delegate, and nothing forces a spawn. It does not depend on `--code-exec` or Agent Skills. Every family
that renders tool declarations and has a tool parser takes part — not Mistral 3,
Hunyuan Dense or DiffusionGemma — and there is no model-size gate. A child runs on
the same model and sampling as its parent with its own copy of the KV state; the
parent's shared prompt prefix is checkpointed so siblings restore it instead of
prefilling it again. `explorer` and `reviewer` children are always read-only, a
`worker` is read-only unless `--agents-allow-worker-tools` is set, host tool calls
across one request's tree run one at a time, and client-supplied tools are never
passed to a child. A Web UI request can send `"multi_agent": false` to opt out; no
request can turn delegation on where the host turned it off, raise a limit, or
enable worker tools. TensorAgent enables delegation the same way; the CLI has no sub-agents. No
latency, quality or delegation-rate measurements are published. Full design:
[Multiple agents](docs/multi_agent.md).

| Option | Description |
|---|---|
| `--no-multi-agent` | Disable delegation. Env: `TS_NO_MULTI_AGENT` (any non-empty value other than `0`). |
| `--agents-max-concurrent <N>` | Child agents active at once across a request's tree, the root excluded (default `3`, range 1-32). |
| `--agents-max-count <N>` | Child agents created per request (default `8`, range 1-128). |
| `--agents-max-depth <N>` | Delegation depth; the root's children are depth 1, so grandchildren are allowed by default (default `2`, range 1-8). |
| `--agents-max-rounds <N>` | Tool-loop rounds per child turn (default `8`, range 1-64). |
| `--agents-max-generations <N>` | Generation budget shared by all descendants of one request (default `48`, range 1-1024). |
| `--agents-timeout <seconds>` | Time limit of one child run (default `180`, range 1-3600). |
| `--agents-max-result-chars <N>` | Characters of one child report handed back to the parent (default `8000`, range 256-64000). |
| `--agents-allow-worker-tools` | Let `worker` children use the parent's permitted mutable tools (the shell, file writes and patches, `skills_run`). Explorers and reviewers stay read-only. Off by default. |

**Runtime environment variables:**

| Variable | Description |
|---|---|
| `BACKEND` | Default compute backend (`cpu`, `cuda`, `mlx`, `ggml_cpu`, `ggml_metal`, `ggml_cuda`, or `ggml_vulkan`), used when `--backend` is not passed (default: **auto**, see [Automatic backend](#automatic-backend)) |
| `MAX_TOKENS` | Maximum generation length when `--max-tokens` is not passed: fills in when a request omits its own limit and caps a request that asks for more (default: none: a request without a limit runs until it ends or fills the context window, with no thinking budget) |
| `MAX_CONTEXT` | Context window to allocate, overriding the length the GGUF advertises (`--max-context N` on the CLI and the server sets it too, and wins over the variable). Set, it is a **hard limit**: honoured when the caches plus one full `n_ubatch` graph fit, refused with the numbers when they do not. Left unset, the advertised length is a **ceiling** — after the weights load, the runtime asks the devices how much VRAM is actually free, sizes the context to fit, and logs what it picked. GLM-5.2 advertises 1,048,576 tokens (~93 GiB of KV); on 3x RTX PRO 6000 the pick is 342,272 on the layer split, 91,136 with `--tp 3`, and 646,400 with `--n-cpu-moe 30`. On `--backend cuda` the shared decoder runtime (every family on it: Qwen 3.5/3.6/3.8, Qwen 3.8 Flash Next, Mistral 3, Hunyuan Dense) allocates no window at load: every request runs in a slot sized to it, so `MAX_CONTEXT` is the longest context a request may reach, and the primary cache starts at 1,024 cells (`TS_KV_INITIAL_TOKENS` can make it smaller, not larger). On `--backend ggml_cuda` and `ggml_vulkan` the same holds from 512 cells: the window is a bound, and only the expert placement of an MoE that does not fit reserves it |
| `TENSORSHARP_CUDA_DEVICE_BUDGET_MB` | `--backend cuda`: the device memory (MB) room checks and the allocator count on. Without it they read dedicated memory: NVML (loaded where present) bounds cuMemGetInfo, whose total on Windows (WDDM) counts shared system memory and whose free counts only this process; on Windows an allocation that would pass dedicated memory first gives back cached blocks and finished conversations instead of spilling into shared memory. On Linux that guard is off unless this is set. Set it a little under the dedicated memory where NVML is missing or the GPU is shared. Details: [environment variable matrix](docs/env_var_feature_matrix.md). |
| `VIDEO_SAMPLE_FPS` | Frames sampled per second from an **input video prompt** for multimodal understanding; time-based extraction (default: `1`). This is unrelated to the video-generation output setting `--fps`. |
| `VIDEO_MAX_FRAMES` | Optional upper bound on frames extracted from an **input video prompt** (evenly down-sampled); unset/`0` means no cap (default: no cap). This is unrelated to the video-generation output setting `--video-frames`. |
| `PORT` / `HOST` | Listen port / bind interface when `--port` / `--host` are not passed (defaults: `5000`, `0.0.0.0`) |
| `ASPNETCORE_URLS` | Full listen URL(s) when none of `--port`, `--host`, `--urls`, `PORT`, or `HOST` is set |
| `TENSORSHARP_TEMPERATURE` | Sampling temperature when `--temperature` is not passed. Counts as operator-configured, so it also outranks the request body under the default `--sampling-precedence config` |
| `TENSORSHARP_TOP_K` | Top-K when `--top-k` is not passed (same precedence rule as `TENSORSHARP_TEMPERATURE`) |
| `TENSORSHARP_TOP_P` | Top-P when `--top-p` is not passed (same precedence rule) |
| `TENSORSHARP_MIN_P` | Min-P when `--min-p` is not passed (same precedence rule) |
| `TENSORSHARP_REPEAT_PENALTY` | Repetition penalty when `--repeat-penalty` is not passed (same precedence rule) |
| `TENSORSHARP_REPEAT_LAST_N` | Penalty window when `--repeat-last-n` is not passed (same precedence rule) |
| `TENSORSHARP_PRESENCE_PENALTY` | Presence penalty when `--presence-penalty` is not passed (same precedence rule) |
| `TENSORSHARP_FREQUENCY_PENALTY` | Frequency penalty when `--frequency-penalty` is not passed (same precedence rule) |
| `TENSORSHARP_SEED` | Random seed when `--seed` is not passed (same precedence rule) |
| `TENSORSHARP_SAMPLING_PRECEDENCE` | `config` (default) or `request`: whether server-configured sampling parameters outrank the ones a client sends. `--sampling-precedence` overrides it |
| `TENSORSHARP_LOG_LEVEL` | Minimum log level for both console and file loggers: `Trace`, `Debug`, `Information`, `Warning`, `Error`, `Critical` (default: `Information`). Also honored by `TensorSharp.Cli`. |
| `TENSORSHARP_LOG_DIR` | Directory the JSON-line file logger writes to (default: `<binDir>/logs`). Also honored by `TensorSharp.Cli`. |
| `TENSORSHARP_LOG_FILE` | Set to `0` to disable the file logger and keep only the console output (default: enabled). Also honored by `TensorSharp.Cli`. |
| `OTEL_*`, `APPLICATIONINSIGHTS_CONNECTION_STRING`, `TENSORSHARP_OTEL*`, `TENSORSHARP_AZURE_MONITOR_AAD` | OpenTelemetry export of traces, metrics and logs, off by default; see [Telemetry (OpenTelemetry)](#telemetry-opentelemetry). Also honored by `TensorSharp.Cli`. |
| `TENSORSHARP_UPLOAD_DIR` | Directory for uploaded media and extracted video frames (default: `<binDir>/uploads`); point it outside the application directory for read-only or pinned deployments. Server only. |
| `TS_UPLOAD_MAX_MB` / `TS_UPLOAD_QUOTA_MB` / `TS_UPLOAD_TTL_HOURS` | Upload per-file cap (default `500`), directory quota (default off) and file lifetime (default off) when `--upload-max-mb` / `--upload-quota-mb` / `--upload-ttl-hours` are not passed. Server only. |
| `TENSORSHARP_PREFIX_CACHE_DIR` | Root of the persisted shared-prefix checkpoints (default: `<binDir>/prefix-cache`, one subdirectory per model). Server only; `--no-prefix-cache` turns persistence off. |
| `TS_NO_MULTI_AGENT` | Any non-empty value other than `0` disables sub-agent delegation, like `--no-multi-agent`. Server only. |
| `TENSORSHARP_TP_DEGREE` | Local tensor-parallel degree (default `1`), equivalent to `--tp N`; never selects layer split. Unsupported model/backend combinations fail. |
| `TENSORSHARP_LAYER_SPLIT_DEGREE` | Local GPU count for whole-layer placement, equivalent to `--layer-split N`. Combine with the shared node/peer settings for distributed layer execution; cannot combine with TP above 1. |
| `TENSORSHARP_LAYER_SPLIT_DEVICES` | Device ordinals for a local whole-layer split (`--layer-split N`) on the GGML GPU backends and `cuda`, such as the shared decoder runtime's (Qwen 3.5 family, Qwen 3.8 Flash Next), comma-separated (e.g. `0,2`); independent of `TENSORSHARP_TP_DEVICES`. Native GLM/Muse Spark/MiniMax-M3.1 placement uses `CUDA_VISIBLE_DEVICES` instead. |
| `TENSORSHARP_TP_DEVICES` | GPU ordinals the TP ranks map to, comma-separated (e.g. `0,2`; default `0..tp-1`). Used by TP on the GGML backends. Muse Spark's and MiniMax-M3.1's native `--tp` on `ggml_cuda` use the first N CUDA GPUs and refuse to load with this set; choose their GPUs with `CUDA_VISIBLE_DEVICES`. |
| `TENSORSHARP_TP_NODE_ID` | This node's 0-based ID for multi-node tensor parallelism or layer splitting. Must be set together with `TENSORSHARP_TP_PEERS`. |
| `TENSORSHARP_TP_PEERS` | Comma-separated `host:port` list of all nodes in the distributed cluster (e.g. `192.168.1.10:9500,192.168.1.11:9500`). Must be set together with `TENSORSHARP_TP_NODE_ID`. |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS` | How long each node keeps retrying outbound connections to its peers before giving up (default: `120`). Raise it when nodes are started far apart by hand or by a slow orchestrator. |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS` | Per-receive timeout for a blocking read from a peer (default: `300`). A stalled peer fails the collective instead of hanging on the OS TCP keepalive (often 2+ hours). |
| `TENSORSHARP_TP_DISABLE_P2P` | Set to `1` to force every cross-GPU transfer through host staging instead of CUDA peer-to-peer DMA. Slower, but reproduces the code path taken by hardware without peer access (A16 vGPU profiles, some consumer cards) and isolates P2P-specific defects. |
| `TENSORSHARP_TP_HOST_ALLREDUCE` | Set to `1` to run the local AllReduce through host memory (device→host, sum, host→device) instead of the device-to-device P2P path. Diagnostic fallback that mirrors the known-good multi-node reduce. |
| `TS_RESPONSES_STORE_REDIS_URL` | Redis connection string for the OpenAI Responses API store. When set, `RedisResponsesStore` replaces the in-memory store. Server flag: `--redis-url`. |
| `DIFFUSION_STEPS` | Server-side DiffusionGemma denoising steps per block (default: `48`; CLI equivalent is `--diffusion-steps`) |
| `DIFFUSION_MAX_BATCH` | Maximum concurrent DiffusionGemma requests batched by the Web UI diffusion scheduler (default: `2`) |
| `TS_JEV_MAX_BODY_MB` | Request-body cap of the Jev endpoint `POST /v1/systemone`, 1-64 (default: `8`), because inline images travel base64-encoded in the body |
| `TS_JEV_MAX_CANVAS` | Largest Jev answer canvas in tokens, 8-4096 (default: `64`, also bounded by the checkpoint's canvas width); a larger question schema is split into chunks |
| `TS_JEV_MAX_PENDING` | Jev requests admitted at once, the running one included, 1-1024 (default: `32`); the next one gets HTTP 529 with `Retry-After: 1` |

**Continuous-batching tunables (read at process / model start)**

`--continuous-batching` / `--no-continuous-batching` translate to the variables below; they can also be set directly in the environment:

| Variable | Description |
|---|---|
| `TS_SCHED_DISABLE_BATCHED` | `1` forces the per-sequence KV-swap fallback even when a model implements `IBatchedPagedModel`. The CLI shortcut is `--no-continuous-batching`. |
| `TS_SCHED_MAX_BATCHED_TOKENS` | Scheduler per-step token budget (default: `4096`). |
| `TS_SCHED_MAX_RUNNING_SEQS` | Maximum in-flight sequences (default: `16`). |
| `TS_SCHED_PREFILL_CHUNK` | Prompt tokens per request in a step that also runs answers (default: unset, prompts and answers [take turns](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#which-prompt-a-step-computes)); steps without answers use the full batched-token budget. |
| `TS_SCHED_SOLO_PREFILL_CHUNK` | Prefill chunk size for the fresh (start_pos = 0) part of a SOLO prompt — one uncontended request gets big fused-prefill chunks (default: `8192`, bounded by `TS_SCHED_MAX_BATCHED_TOKENS`). A model with its own lone-prompt steps — Muse Spark with pipelined prefill: 8192 tokens, which may exceed `TS_SCHED_MAX_BATCHED_TOKENS` — sizes them unless this variable is set; a set value applies as described and turns the model's steps off. `TS_SCHED_MAX_BATCHED_TOKENS` alone does not. Qwen4 on an M5-class Mac keeps these steps, and computes a small part of one first (mostly an eighth) while the n-gram rows of the others are read from the file; a set value leaves that part out. |
| `TS_SCHED_NUM_BLOCKS` | Physical blocks in the engine block pool (default: `256`). |
| `TS_SCHED_BLOCK_SIZE` | Tokens per block on the engine side (default: `16` for a family whose only cross-request reuse is its pages, Hunyuan Dense and Mistral 3; `256` otherwise). |
| `TS_SCHED_PREFIX_CACHE` | `0` disables all prompt reuse across requests: the Radix prefix cache's pages, retained end states and shared-prefix checkpoints. Whose state a request may start from past the system prompt and tools is `--prefix-cache-isolation` (see [docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md](docs/PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#prompt-reuse-across-requests-conversation-scopes-and-media-identity)). Pages: a page written by a batched paged step is adopted in the model's paged storage (the request starts as a paged resident); a host-slab page is restored into the linear cache; a page that has neither form a request can read is not adopted and re-prefills. |
| `TS_PREFIX_CACHE_ISOLATION` | `shared` (the server's default), `lineage` or `strict`: who starts from what a conversation computed past the system prompt and tools. `--prefix-cache-isolation` sets it; an unknown value stops the server at startup. |
| `TS_SCHED_STOP_REPETITION` | `0` lets a generation that has locked into a loop run to its token limit instead of being stopped. |
| `TS_SCHED_DECODE_QUANTUM` | Tokens before a sequence-switch is allowed (default: block size). |
| `TS_RETAINED_FUSED_CACHE_MAX` | How many finished conversations' end states stay retained so an exact-prefix continuation skips re-prefilling them, on models that advertise support (Gemma 4 K/V; Qwen 3.5/3.6 attention K/V plus GatedDeltaNet recurrent state). Each pins a complete per-request continuation state (default: the running-request limit, at least `4`; `0` turns retention off). |
| `TS_MM_EMBEDDING_CACHE_MB` | Byte budget of the image/audio embedding cache (default: 1/64 of host memory, clamped to 512-4096 MB). Entries are keyed by media content (SHA-256), so an API client resending the same image every turn encodes it once; least-recently-used entries no in-flight prompt references are evicted past the budget. |
| `TS_PREFIX_CHECKPOINTS_MAX` | How many checkpoints of the model state at the end of the prompt every conversation shares — system prompt, tools, skills — are kept (default: `4`); each **new** chat starts from a clone of one, so it re-prefills only its own message. Gemma 4 on the GGML backends, and the Qwen 3.5 / 3.6 / 3.8-27B family and Qwen 3.8 Flash Next on the shared decoder runtime wherever their slots' recurrent state can be copied (not a multi-node pipeline). A prompt publishes one per boundary (system instructions, whole shared prefix); each holds one copy of that prefix's K/V and, on Qwen, its recurrent state. `0` turns checkpoints off. |
| `TS_KV_INITIAL_TOKENS` | Tokens of K/V a cache is given when it is created — the primary cache at load and every per-request holder — before any request declares a budget. `0` (default) keeps the engine policy: the whole window when `MAX_CONTEXT` is explicit, otherwise a backend default; on `--backend cuda`, `ggml_cuda` and `ggml_vulkan` the shared decoder runtime's primary cache starts at a fresh slot (1,024 cells on `cuda`, 512 on the others) either way, since every request runs in its own slot. The cache still grows on demand, so a memory-constrained device sets this small because every kept holder is paid at this size, host copy and device mirror both. |
| `TS_KV_GENERATION_RESERVE_MAX` | Caps the generation share of the K/V a request reserves up front (prompt + `max_new_tokens`). Without it, a reply limit at or above the context window reserves the whole window per request. Past the cap the cache grows on demand. `0` (default) = uncapped. A request without an output limit (none from it or `--max-tokens`) reserves its prompt and 4,096 tokens of generation (or this cap, if smaller) whatever this says, and grows the share as it generates (doubling, by at most 32,768 at a time); where the device has no room for that share it grows only as far as its steps need; with no room for that either it waits with its slot kept, and when every running request waits the youngest is preempted and, re-admitted, recomputes its prompt and output. Only a request whose prompt and output need more than the device holds alone fails, with the numbers. |
| `TS_KV_HOLDER_POOL_MAX` | How many released per-request holders a model may park for reuse instead of freeing (default: `64`). Each parked holder costs its whole K/V allocation while parked. |
| `TS_MLX_MLOCK_GGUF` | `1` (default) pins the GGUF mmap region in physical RAM via `mlock(2)` so model weights stay resident between forward passes. Set to `0` to skip (use if the process `memlock` rlimit is too low or you want the OS to manage paging). MLX backend only. |
| `TS_MLX_DEVICE_GREEDY` | Enabled by default on MLX. Eligible greedy steps reduce each logits row to a token ID on Metal. This also applies to the final prefill chunk when `TS_UNIFIED_GREEDY_PREFILL=1`. Set to `0` to use host selection. |
| `TS_MLX_MEMORY_LIMIT_MB` / `TS_MLX_CACHE_LIMIT_MB` / `TS_MLX_WIRED_LIMIT_MB` | Override the MLX allocator hard cap / unused-buffer cache cap / wired-buffer residency cap (megabytes). The allocator and wired caps default to 70% of the RAM, leaving macOS at least min(8 GiB, a quarter of the RAM): wired memory is never paged, and a cap near the RAM hangs the Mac instead of failing an allocation. The cache cap defaults to 2048. |
| `TS_MLX_EVAL_EVERY_N_LAYERS` | Periodic `mlx_async_eval` cadence during decode to overlap GPU work with host queueing. Each MLX model has its own default (Gemma 4 every 4 layers, Qwen 3.5 every 16; Nemotron-H runs whole-forward graphs and does not read it); the variable sets it for all of them. Set to `0` to disable where supported. |
| `TENSORSHARP_MLX_LIBRARY` / `TENSORSHARP_MLX_LIBRARY_DIR` | Override the search path for `libmlxc` when using `--backend mlx`. |

**MTP / speculative-decoding tunables**

These gate the optional speculative decode path (see [Speculative Decoding](FEATURES.md#speculative-decoding) and the [design doc](docs/speculative_decoding.md)). `TS_SPEC_*` are the shared knobs (also set by the `--spec*` CLI flags); the glm-dsa **native** loader reads `TS_SPEC_DRAFT` from C++ at load time. The older `TS_MTP_*` names were removed: setting one stops startup with an error naming its `TS_SPEC_*` replacement.

| Variable | Description |
|---|---|
| `TS_SPEC` | `1` enables speculative decoding (default `0`). CLI: `--spec` / `--no-spec`. |
| `TS_SPEC_TYPE` | Speculation algorithm: `auto` (default) / `draft-head` / `block` / `ngram`. CLI: `--spec-type`. |
| `TS_SPEC_DRAFT` | Maximum tokens drafted per speculative step (default `8`). CLI: `--spec-draft`. |
| `TS_SPEC_PMIN` | Draft-confidence gate in `[0, 1]`, `0` = never gate (default per algorithm: `0.15` per-token head, `0.35` block, `0` n-gram). CLI: `--spec-pmin`. |
| `TS_SPEC_DRAFT_MODEL` | Path to a drafter that ships as its own GGUF — Gemma 4's `gemma4-assistant` head, a DSpark or DFlash / DFlash2 drafter, or Qwen 3.8 Flash Next's shared MTP head; the file's architecture decides how it loads. CLI: `--draft-model`. Not needed for Qwen 3.6 / Qwen 3.8 27B / [Qwen4 Unsloth UD-Q4_K_XL](docs/models/qwen4.md) / GLM 5.2 / GLM-5.3 (embedded NextN). |

**DiffusionGemma-specific tunables**

| Variable | Description |
|---|---|

Sampling parameter precedence (highest wins), with the default
`--sampling-precedence config`:

1. Server-wide CLI flags / config-file keys (e.g. `--temperature`, `--top-p`, `--stop`).
2. `TENSORSHARP_*` environment variables listed above.
3. Per-request JSON fields in the API call (e.g. `temperature`, `top_p`, `stop`)
   — for every parameter that steps 1 and 2 did not set.
4. The loaded model's own recommendation: the `general.sampling.*` keys of its GGUF (`temp`, `top_k`,
   `top_p`, `min_p`, `penalty_last_n`, `penalty_repeat`). A file that carries any of them and no
   `penalty_repeat` is sampled without a repetition penalty (`1.0`).
5. Built-in `SamplingConfig` defaults (`temperature=0.8`, `top_k=40`, `top_p=0.9`, `min_p=0`, `repeat_penalty=1.1`, `repeat_last_n=64`, presence/frequency penalties `0`, `seed=-1`, no stop sequences).

With `--sampling-precedence request`, steps 1–3 swap: the request wins over the
server-wide flags and env vars for parameters it sends, and they still fill in
the rest. Either way `--stop` sequences pinned on the server stay in force under
`config` (merged with the request's) and are replaced by the request under
`request`.

## Masked image editing

Qwen-Image-2.1 and MiniMax-H3-Image edit a selected region while preserving the source
dimensions and all unselected decoded RGBA pixels. The first image is the target; other images
remain references. For example:

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --image photo.png --mask selection.png --mask-feather 8 --mask-crop \
    --prompt "Change the selected vase to red ceramic" --output edited.png
```

### Transparent pictures

A masked edit of a picture with alpha can fix the output alpha with one of two opt-in
options (each requires `--mask`; they exclude each other):

- `--mask-preserve-source-alpha` (`maskPreserveSourceAlpha: true`) keeps the source's alpha
  exactly, for a recolor or retouch that keeps the silhouette.
- `--mask-foreground-matte coverage.png` (`maskForegroundMattePath`, JSON routes) takes the
  alpha inside the selection from an opaque grayscale PNG at the source's size.

In both, the RGB a file stores under fully transparent pixels never reaches the model or its
noise, so two files that look the same give the same edit, and every pixel outside the
selection keeps its exact RGBA. MiniMax-H3-Image's VAE has no alpha: it sees the pictures
flattened over neutral gray, and a plain masked edit makes the selection opaque.
Qwen-Image-2.1's VAE is RGBA: it sees the pictures with their alpha, and a plain masked edit
already edits alpha (it can draw a new object on a transparent background), so the matte is
rarely needed there. Details: [Qwen-Image-2.1](docs/models/qwenimage21.md#transparent-pictures),
[MiniMax-H3-Image](docs/models/minimax-h3-image.md#masked-edits).

The server's `/api/image-edit` and `/api/image-edit/stream` accept `maskPath`,
`maskMode`, `maskInvert`, `maskFeather`, `maskCrop` and `maskCropPadding` in JSON.
The non-streaming `/api/image-edit` also accepts a `mask` file and the same settings
in multipart form data. Upload files used
by JSON requests through `/api/upload` first. A mask requires an image model that takes
masks (Qwen-Image-2.1 or MiniMax-H3-Image), an input image and matching source dimensions.
See the [Qwen-Image-2.1 mask guide](docs/models/qwenimage21.md#precise-local-editing-with-a-mask)
for selection semantics, sampling geometry, API examples and validation coverage, and
[MiniMax-H3-Image's masked edits](docs/models/minimax-h3-image.md#masked-edits) for its
multi-reference edits. Either model samples a masked edit's selection at most at its own
resolution, since the result is the source canvas; a MiniMax-H3-Image crop smaller than its
picture samples at least 2048×2048 pixels at its own aspect, held to 4 times the picture's
pixels.

### Keeping the source size

Without a mask, an edit's size comes from an area (the automatic 2048×2048 area, or a
request's `targetArea`) at the first image's aspect ratio, so a picture larger than
that area comes back smaller, and the next edit of a selection edit's full-size result
shrank. `--keep-source-size` (the request field `keepSourceSize: true`) returns the
first image's exact width and height instead:

```bash
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --image edited.png --keep-source-size \
    --prompt "Make the sky a sunset" --output edited-again.png
```

Sampling uses about the image's own area -- at least 1 megapixel, where references are
conditioned, and at most the area the edit would otherwise use -- at about its aspect
ratio (the 32-pixel grid rounds both), and the decoded result is resized to the source
when that differs from it. The server Web UI and TensorAgent send it with every edit.

## Qwen-Image-2.1 LoRA plug-ins

`--lora` adds a LoRA to the Qwen-Image-2.1 diffusion transformer: a style, an
editing skill, or a step-distillation adapter that replaces the 40-step default
with 4–8 transformer passes. `TensorSharp.Cli` and `TensorSharp.Server.Host` take the
same three flags, spelled the same way:

| Option | Description |
|---|---|
| `--lora <path>` | A LoRA plug-in: a LoRA `.safetensors` file, or a TensorSharp plug-in config `.json` such as those in [`config/lora/`](config/lora/). Repeat it to stack several; each `--lora` starts a new plug-in. |
| `--lora-scale <f>` | Strength of the preceding `--lora` (it multiplies alpha / rank). Default: the plug-in config's `"scale"`, else `1.0`. |
| `--lora-config <path>` | Companion config of the preceding `--lora`: a TensorSharp LoRA config (a `config/lora/` plug-in works here too, supplying its strength and recipe, or the third-party config it forwards with `"config"`, while its `weights` entry is ignored), a PEFT `adapter_config.json` (`lora_alpha`, `alpha_pattern`, `use_rslora`) or a VideoX-Fun `pdd_config.json`. When `--lora` itself names a plug-in `.json`, that file is already the config and a `--lora-config` after it is refused. |

`--lora-scale` and `--lora-config` bind to the closest `--lora` before them, and a
later value replaces an earlier one; either one without a `--lora` before it is a
configuration error, never ignored. Both hosts check every file at startup, so a
typo fails before the model loads. A `--config` file's options are expanded ahead
of the command line, so a command-line `--lora-scale` with no `--lora` of its own
before it binds to the config file's last plug-in. The hosts hand the parsed list
to the model as the environment variable `TS_LORAS`, a JSON array of
`{"path", "scale", "config"}` objects.

The plug-ins in this section apply to Qwen-Image-2.1; MiniMax-H3 takes its own
[Turbo plug-ins](#minimax-h3-turbo-plug-ins) and refuses these. Both hosts refuse a
`--lora` the startup model does not take before the plug-in downloads; a model a
`--config` still has to download is checked for its family right after that download,
since its file header is what names the family. The server logs
the set at startup (`LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): ...`) and applies it
to every image request; a model it loads later that does not take them runs without
them and logs a warning naming them. When the command line names no plug-in, an
inherited `TS_LORAS` gets the same checks: entries the model does not take are skipped
with a warning, and a file it names that is missing stops startup unless the startup
model takes no plug-ins. TensorSharp.Server.Host
does not expose per-request LoRA selection; TensorAgent has its own saved LoRA choices,
which apply from the next picture. The retired `--qwen-image-lora` is still a removed
flag, and its error names `--lora`; `TS_QWEN_IMAGE_LORA` is refused at load with
the same advice.

On Qwen-Image-2.1-Turbo (`--qwen-image-variant turbo`), which is step-distilled
already, a plug-in that carries a sampling recipe (the six step-distillation plug-ins
below, or any config with `"sampling"`) is refused at load with the reason; plug-ins
without a recipe load. TensorAgent offers Film Stills, Grainscape, Casual Phone Photo
and Voxel Style on Turbo. These change the look and can redraw parts of the scene; see
[LoRA plug-ins on Turbo](docs/models/qwenimage21.md#lora-plug-ins-on-turbo).

```bash
# A ready-made plug-in: the config downloads (and hash-checks) its weights on first
# use and brings the adapter's sampling recipe, here 6 steps and CFG 1.
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora config/lora/qwen-image-2.1-viggle-turbo.json \
    --prompt "A small orange cat beside a blue ceramic vase, soft daylight" \
    --width 1024 --height 1024 --output turbo.png

# Any LoRA file at a chosen strength, stacked with a shipped style plug-in
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora ./loras/my-style.safetensors --lora-scale 0.8 \
    --lora config/lora/qwen-image-2.1-film-stills.json \
    --prompt "A lighthouse at dusk" --output styled.png

# A PEFT adapter whose alpha lives in a separate adapter_config.json
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/qwen-image-2.1.json \
    --lora ./adapter/my-adapter.safetensors --lora-config ./adapter/adapter_config.json \
    --prompt "..." --output adapted.png

# The server applies its startup set to every image request
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/qwen-image-2.1.json \
    --lora config/lora/qwen-image-2.1-pruna-8step.json
```

**Sampling precedence.** Explicit settings win over a plug-in's recipe, and the
recipe wins over the model defaults (40 steps, CFG 1). Explicit means
`--diffusion-steps` / `--cfg` on the CLI and a request's `steps` / `cfg` on the
server, where `0` or an omitted value selects the recipe. A recipe with sigmas has
a schedule only for the step counts it lists, so any other count is refused with
the supported ones named rather than resampled. A recipe without sigmas sets only
the defaults and keeps the checkpoint's own schedule. Two plug-ins that both carry
a recipe cannot be stacked. Each run logs the resolved recipe and its sigmas
(`[lora] sampling recipe (...): 6 steps on shifted sigmas [...]`).

**Shipped plug-ins.** Each file in [`config/lora/`](config/lora/) downloads its
weights to `${TENSORSHARP_MODELS:-<repo>/models}/qwen-image-2.1/loras` on first use.
Its comments cite the model card, the trigger phrase where there is one, and the
license; several are under the Qwen Research License (non-commercial).

| Plug-in | What it is | Steps / CFG | Strength |
|---|---|---|---|
| `qwen-image-2.1-viggle-turbo.json` | Viggle Turbo v0.2.1, a DMD2 / SenseFlow step-distillation LoRA (the r128 file) | 6 by default, 4–8 supported; raw sigma nodes through the checkpoint's dynamic shift; CFG 1 | 1.0 |
| `qwen-image-2.1-pruna-6step.json` | Pruna 6-step v0.2, a step-distillation LoRA that keeps to the base model's own pictures; its card recommends it for edits | 6, raw sigma nodes through the checkpoint's dynamic shift; CFG 1 | 1.0 (alpha is folded into the file) |
| `qwen-image-2.1-pruna-6step-upsampled.json` | Pruna 6-step v0.2 that also distills the prompt upsampler: richer scenes from short prompts, with details that were not asked for | 6, raw sigma nodes through the checkpoint's dynamic shift; CFG 1 | 1.0 (as above) |
| `qwen-image-2.1-pruna-8step.json` | Pruna 8-step v0.1, a DMD step-distillation LoRA | 8, fixed sigmas, no shift; CFG 1 | 1.0 (the file's PEFT alpha 128 at rank 64 makes the applied scale 2) |
| `qwen-image-2.1-pruna-5step.json` | Pruna 5-step v0.1, faster than the 8-step one with lower quality | 5, fixed sigmas, no shift; CFG 1 | 1.0 (applied scale 2, as above) |
| `qwen-image-2.1-fun-acc-4step.json` | Alibaba PAI Fun-Acc, a parallel decoding distillation (PDD) bundle: rank-64 deltas, four per-step output heads that replace `proj_out`, and replaced Q/K and text norm gains. Forwards its `pdd_config.json` | 4, the bundle's fixed grid, bf16 timesteps; CFG 1 | 1.0 |
| `qwen-image-2.1-film-stills.json` | Danrisi Film Stills: cinematic 35 mm film-still style | Model defaults | 0.7 |
| `qwen-image-2.1-grainscape.json` | Danrisi Grainscape: grainy 35 mm colour-negative film look | Model defaults | 0.7 |
| `qwen-image-2.1-casual-phone.json` | Casual Phone Photo: candid phone-photo style; include `lbxstyle`, a subject and setting | Model defaults, including Turbo's 8 / 1 | 0.8 |
| `qwen-image-2.1-voxel-style.json` | Voxel Style: experimental photo-to-voxel conversion; attach a photo and request `Transform the image into a voxel style` | Model defaults, including Turbo's 8 / 1 | 1.0 |
| `qwen-image-2.1-fix.json` | e-n-v-y Qwen-Image-2.1-Fix: a DoRA quality fix | Model defaults | 1.0 |
| `qwen-image-2.1-detail-enhancer.json` | elusarca Detail Enhancer (editing): detail, upscaling and restoration | Model defaults | 1.0 |
| `qwen-image-2.1-natural-exposure.json` | prithivMLmods Natural Exposure (editing): balanced, neutral exposure | Model defaults | 1.0 |
| `qwen-image-2.1-anime-consistency.json` | WarmBloodAban Anime Consistency: keeps anime characters consistent across edits | Model defaults | 0.7 |
| `qwen-image-2.1-object-remover.json` | prithivMLmods Object Remover Bbox (editing): removes the objects marked with red boxes | Model defaults | 1.0 |
| `qwen-image-2.1-object-mover.json` | prithivMLmods Object Mover Bbox (editing): moves the object in one red box to the other | Model defaults | 1.0 |

**Plug-in config format.** A plug-in is a JSON file with
`"type": "qwen-image-2.1-lora"`. It follows the `--config` conventions (comments,
`"variables"` with `${name:-fallback}`, paths relative to the file), and its
`"weights"` entry is a download spec that is fetched and SHA-256-checked when the
file is missing, like a `--config` file entry.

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

| Key | Meaning |
|---|---|
| `weights` | The LoRA `.safetensors`: a path or a download spec (`path`, `urls`, `sha256`). Required. |
| `scale` | Default strength; `--lora-scale` overrides it. |
| `alpha`, `use_rslora` | Alpha for a file that carries none. The scale is alpha / rank, or alpha / √rank with rsLoRA. |
| `sampling.steps` | Default step count. May be omitted when `sigmas` defines a single schedule. |
| `sampling.sigmas` | The schedule: an array (one step count) or an object keyed by step count. Nodes lie in (0, 1] and strictly decrease; a terminal 0 is appended. Omit it to keep the checkpoint's own schedule. |
| `sampling.shift` | `none` (default): the nodes are the sigmas. `dynamic`: the nodes are raw positions passed through the checkpoint's resolution-dependent exponential shift, without the terminal stretch. |
| `sampling.cfg` | Default CFG, at least 1. |
| `sampling.timestep` | `fp32` (default) or `bf16`, which rounds the transformer's timestep the way a bf16 pipeline does. |
| `config` | Instead of `sampling`: a third-party companion config to forward (a path or a download spec), such as a PDD `pdd_config.json`. A plug-in takes one or the other, not both. |

**Formats.** Diffusers / PEFT (`transformer.` prefix, `lora_A` / `lora_B`, adapter
slot names such as `.default`), ComfyUI / ai-toolkit (`diffusion_model.`),
DiffSynth / ModelScope (no prefix), kohya underscore names, `lora_down` / `lora_up`
with or without `.weight`, DoRA `dora_scale`, VideoX-Fun PDD bundles, and 1-D
`.diff` tensors on the norm gains. Alpha comes from `.alpha` tensors, PEFT metadata
in the safetensors file, or an `adapter_config.json`; otherwise alpha equals the rank
(kohya's `ss_network_alpha` training metadata is ignored, as in ComfyUI and diffusers).
LoKr, LoHa, LoCon mid factors, text-encoder LoRAs, bias terms, 2-D full-weight
diffs and LoRAs made for other models are refused with a message. Every tensor in
a file is applied or the load fails and names it; nothing is skipped silently.

**How it runs.** The update is applied unmerged, `y = W x + B (A x)`, on top of the
quantized GGUF weights, because merging a distillation LoRA's small delta into
Q8_0 or Q4 weights rounds most of it away. It works on `ggml_metal`, `ggml_cuda`,
`ggml_vulkan` and `ggml_cpu`, with the prefix KV cache, and with `--tp N`. The
[Qwen-Image-2.1 card](docs/models/qwenimage21.md#lora-plug-ins) covers the formats,
the packing, tensor parallelism and the limitations in detail.

### MiniMax-H3 Turbo plug-ins

`config/lora/minimax-h3-fl2v-turbo-8step.json` and `minimax-h3-fl2v-turbo-4step.json`
are LightX2V's step-distillation LoRAs for the MiniMax-H3 FL2VA checkpoint: a clip in
8 or 4 transformer passes instead of 20. Each downloads its 1.38 GB of weights on first
use (pinned, SHA-256-checked, Apache-2.0) to
`${TENSORSHARP_MODELS:-<repo>/models}/minimax-h3/loras`.

```bash
# CLI: the plug-in's recipe takes the place of --diffusion-steps / --flow-shift / --sampler
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-8step.json \
    --image first.png --prompt "The person smiles and waves." --output wave.mp4

# Server: every clip samples the plug-in's recipe; requests leave "steps" out
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-fl2va.json \
    --lora config/lora/minimax-h3-fl2v-turbo-4step.json
```

| Plug-in | Recipe |
|---|---|
| `minimax-h3-fl2v-turbo-8step.json` | LightX2V Turbo 8-step (FL2V v1.0, 768p): 8 Euler steps on the endpoint-inclusive linspace grid, video shift 6, audio shift 3, CFG 1, as the publisher states it |
| `minimax-h3-fl2v-turbo-4step.json` | LightX2V Turbo 4-step (FL2V v1.2, 768p): 4 steps on the same grid and shifts. **Inferred**: the publisher states no recipe for v1.2, so this one is carried over from its 4-step v1.0 row until it is validated |

Where these differ from the Qwen-Image-2.1 plug-ins above:

- **The recipe is locked, not a default.** `--diffusion-steps`, `--flow-shift`,
  `--sampler` and `--cfg` (CLI), `--video-steps` (server) and a request's `steps`,
  `flowShift` and `sampler` may be unset (0) or equal the recipe's; any other value is
  refused, never overridden. Both hosts refuse it at startup, with one
  `Configuration error:` line and exit code 1, before anything downloads, the files of
  a `--config` included. A request gets a 400, or a `{done, error}` event on the
  stream route.
- **One plug-in, as its config.** MiniMax-H3 takes one `minimax-h3-lora` config; a bare
  `.safetensors`, a Qwen-Image-2.1 plug-in or a second H3 plug-in is refused.
  `--lora <weights> --lora-config <config>` works when the weights file is the one the
  config names.
- **FL2VA only.** The Ref2VA checkpoint, recognized by `ref2va` in its file name,
  refuses both.
- **Strength.** `--lora-scale` must be ≥ 0. Any other strength than 1 logs that the
  schedule was distilled at strength 1, and 0 keeps the adapter's terms with zero up
  factors.
- **Sizes do not change.** Text-to-video still runs at 640×384 and a keyframe takes the
  768p recipe canvas. The adapters were trained at 768p, so a clip whose short edge is
  not 768 logs a line saying so.

The [MiniMax-H3 card](docs/models/minimax-h3.md#turbo-plug-ins) covers the sigma
grids, how the adapter is applied, the backends and what has been validated.

### MiniMax-H3-Image LoRA plug-ins

MiniMax-H3-Image takes LoRA adapters of its own type, `minimax-h3-image-lora`: any
number of **style** adapters, each at its own strength, and at most one **speed**
(step-distillation) adapter, whose config fixes the sampling. They are applied unmerged
on top of the denoiser as it is stored (bf16, Q8_0 or Q4_K_M), on `ggml_cuda`,
`ggml_metal` and `ggml_cpu`.

```bash
# pDMD: 2 transformer passes instead of 6 (the plug-in's recipe replaces the defaults)
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-image.json \
    --lora config/lora/minimax-h3-image-pdmd-2step.json \
    --prompt "..." --width 2048 --height 2048 --output fast.png

# A style adapter from config/lora/, and any LoRA file at a chosen strength, stacked
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --config config/minimax-h3-image.json \
    --lora config/lora/minimax-h3-image-seedreamstyle.json \
    --lora ./loras/my-style.safetensors --lora-scale 0.8 \
    --prompt "seedreamstyle. A portrait of ..." --output styled.png

# The server applies its startup set to every picture
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/minimax-h3-image.json \
    --lora config/lora/minimax-h3-image-pdmd-2step.json
```

| Plug-in | What it is |
|---|---|
| `minimax-h3-image-pdmd-2step.json` | pDMD 2-step (linoyts/MiniMax-H3-Image-pDMD-2steps): speed adapter, 2 steps on the sigmas `[1, 12/13, 0]`, the output heads in step order (`by-step`), guidance 1, generated at the asked size; trained around 1 MP. MiniMax-H3-Image Community License |
| `minimax-h3-image-pdmd-2step-comfy.json` | pDMD 2-NFE, the ComfyUI-native conversion (akhaliq/minimax-h3-image-pdmd-2step): a different pDMD training from linoyts'; the same sigmas with ComfyUI's grid-interval heads. Its pictures carry a fine mesh pattern on the official stack: prefer the plug-in above |
| `minimax-h3-image-seedreamstyle.json` | Seedreamstyle 6K (Nebsh/Seedreamstyle-H3-6K): a photographic style adapter (kohya names, rank 16); start the prompt with `seedreamstyle.`. MiniMax-H3-Image Community License |

- **Files.** A plug-in config (`--lora config.json`, or `--lora <weights> --lora-config
  <config>` when the config names those weights) or a bare `.safetensors` (a style
  adapter at `--lora-scale`, default 1). The names may be diffusers PEFT
  (`[transformer.]transformer_blocks.N.attn.to_q.lora_A.weight`), ComfyUI's native ones
  (`diffusion_model.blocks.N.attn.qkv_proj.lora_A.weight`, `lora_down` / `lora_up`,
  optional `.alpha`) or kohya's (`lora_unet_blocks_N_attn_qkv_proj.lora_down.weight`);
  a file that mixes them is refused. Every tensor must be used: a name the model has no
  place for fails the load with its reason (an AdaLN parameter, a DoRA magnitude, a
  block out of range), all of a file's problems in one message.
- **Alpha.** diffusers: the file's metadata (`alpha`, `lora_alpha` or PEFT's
  `lora_adapter_metadata`), else the config's `"alpha"`, else the rank. ComfyUI and
  kohya: each module's `.alpha` tensor, else the config's, else the rank (ComfyUI's rule).
  A config alpha the file contradicts is refused.
- **The speed contract is locked.** `--diffusion-steps` and `--cfg` (CLI) and a
  request's `steps` and `cfg` may be unset or equal the plug-in's; anything else is
  refused, never overridden (the CLI at startup, before anything downloads; a request
  with a 400). A second speed adapter is refused.
- **Strength.** `--lora-scale` (else the config's `"scale"`, else 1) multiplies alpha /
  rank; it must be ≥ 0. A speed adapter at another strength than 1 logs that its
  schedule was distilled at 1.
- **Switching.** The server's startup set applies to every picture (it has no
  per-request selection). A host that passes a picture its own plug-in set (the chat
  service's `loras` list, which TensorAgent fills from its saved choices; its catalog
  has no MiniMax-H3-Image entries yet) replaces the set before the picture runs, and
  the previous set's factors and compiled steps are dropped first.

The [MiniMax-H3-Image card](docs/models/minimax-h3-image.md#lora-plug-ins) covers how the
updates are applied, the backends, the validation and the cost per step.

## Video generation with audio (LTX 2.5 Distilled)

LTX 2.5 jointly generates video and 48 kHz stereo audio from text, a first/last
frame, or timed image keyframes. The pinned five-file preset uses Unsloth's distilled
UD-Q4_K_XL and byte-identical companion mirrors (43.08 GB), with no account or token
needed. The optional Ingredients adapter and diffusion decoder still require publisher access.

```bash
# NVIDIA; override --backend mlx on Apple Silicon (launch with MLX_ENABLE_TF32=0).
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/ltx-2.5-distilled.json --backend cuda \
  --prompt "A red toy car drives slowly along a quiet road." \
  --diffusion-seed 42 --output ltx25.mp4

# Add a first frame; --end-image can also guide the final frame.
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/ltx-2.5-distilled.json --backend mlx \
  --image portrait.png --prompt "The person smiles and waves at the camera." \
  --diffusion-seed 42 --output wave.mp4

# Host the same preset with the browser UI and video APIs.
dotnet run --project TensorSharp.Server.Host -c Release -- \
  --config config/ltx-2.5-distilled.json --backend ggml_cuda
```

The preset defaults to **1024×1024, 17 frames, 24 fps**. Width/height are output
sizes and must be multiples of 64; frames must follow `8k+1`. The two-stage recipe
uses eight `euler_ancestral` steps at half size, the required x2 latent upscaler,
then three refinement steps at full size, all at CFG 1. `--diffusion-steps 8`
names that published first-pass schedule; arbitrary step/guidance/flow-shift
settings are rejected. Deterministic `--sampler euler` is a diagnostic override.
The experimental 48 GB catalog tier is a starting point, not a proven minimum
for every resolution or duration.

`cuda`/`ggml_cuda` use the CUDA executor; `mlx`/`ggml_metal` use MLX;
`cpu`/`ggml_cpu` use the direct CPU executor. Vulkan and multi-GPU are unsupported.
The optional `--video-diffusion-vae` runs on MLX/CPU; the convolutional VAE is
the default. `--video-upscaler` overrides the required spatial upscaler.
Desktop MP4 audio muxing requires FFmpeg (`PATH` or `TS_FFMPEG`); the CLI also
writes the original WAV. TensorAgent on Mac uses AVFoundation.

The video APIs accept `imageConditions` entries with `imagePath` or inline `image`,
`frameIndex` (zero-based; `-1` is the last frame), and `strength` in `[0,1]`.
Ordered `referenceImages` are timeline guides unless `videoMode: "ref"` selects
the separate optional Ingredients IC-LoRA for identity references. Video/audio
references and retake are unavailable. See the [LTX model card](docs/models/ltx-2.5.md)
and [API examples](TensorSharp.Server.Host/API_EXAMPLES.md#video-generation-apivideo-generate-v1videosgenerations)
for setup, request bodies, measured coverage and benchmark limits.

## Video generation with audio (MiniMax-H3)

MiniMax-H3 jointly generates video and native 32 kHz stereo audio. The two
checkpoints have different conditioning contracts:

| Checkpoint/config | Inputs |
|---|---|
| `minimax_h3_fl2va_pruned-Q4_K.gguf` + `minimax_h3_ref2va_pruned-Q4_K.gguf` / `config/minimax-h3-fl2va.json` | Text (`t2v`), first frame (`i2v`), first and last frame (`fl2v`), or identity/appearance references (`ref`) including image, video and audio |

The single config downloads both denoisers, Qwen3-VL-32B text encoder, video VAE and audio VAE.
The text encoder also needs `vocab.json`, `merges.txt` and `tokenizer_config.json`
from the processor revision linked in the [model card](docs/models/minimax-h3.md).
Keep `fl2va`/`ref2va` in the denoiser filename. Companion overrides are
`--video-text-encoder`, `--video-vae`, `--audio-vae` and `TS_VIDEO_TOKENIZER`.
TensorAgent downloads the tokenizer with the pinned model files.

```bash
# A first frame is animated; the prompt describes its motion.
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/minimax-h3-fl2va.json --backend ggml_metal \
  --image portrait.png --video-mode i2v --prompt "The person smiles and waves." \
  --width 640 --height 384 --video-frames 22 --diffusion-steps 20 \
  --cfg 1 --diffusion-seed 42 --output wave.mp4

# Reference mode creates a new scene using the referenced identity.
dotnet run --project TensorSharp.Cli -c Release -- \
  --config config/minimax-h3-fl2va.json --backend ggml_cuda \
  --video-mode ref --ref-image portrait.png \
  --prompt "<Picture 1> walks through a sunlit garden." \
  --width 640 --height 384 --video-frames 22 --diffusion-seed 42 --output garden.mp4
```

Omit `--image`/`--video-mode` for text-to-video. Add `--end-image` with a first
frame for FL2VA. Ref2VA accepts up to nine `--ref-image` inputs, plus `--ref-video`,
`--ref-audio` and index-paired `--ref-video-audio`; prompt placeholders are
`<Picture 1>`, `<Video 1>` and `<Audio 1>`. Incompatible checkpoint/mode/input
combinations fail rather than silently dropping conditioning.

CFG is fixed at **1**; the default is **20 steps**, and fewer base steps trade
quality for speed. A [Turbo plug-in](#minimax-h3-turbo-plug-ins) on FL2VA samples
the 8 or 4 steps it was distilled for instead. Width/height round up to multiples of 32; frames round up to the `17k+5`
grid (5, 22, 39, …). Playback is fixed at 24 fps.
These limits are input contracts; long-clip perceptual quality is not established.
`--no-audio` skips audio decoding but retains the trained joint AV denoiser.
The CLI writes a WAV beside the MP4; audio muxing depends on the export provider.
For example: `ffmpeg -i wave.mp4 -i wave.wav -c:v copy -c:a aac wave_with_audio.mp4`.

The implemented backends are `ggml_metal`, `mlx`, `ggml_cuda`, `cuda`, `ggml_cpu`
and pure C# `cpu`; multi-GPU is unsupported. Corrected text refinement, audio
carrier drift and final scaling supersede older generation comparisons, including
the 2.4×/1.7× Metal claims. The latest equal-precision before/after 20-step, 640×384×22 runs reduced
whole-process time by 5.0% on Metal, 12.5% on MLX and 19.0% on direct CUDA;
native CUDA had no meaningful gain. Samples include loading/export and
uncontrolled file-cache state, so they establish neither universal speedups
nor general cross-engine parity; CPU
whole-generation comparisons after the corrections remain pending. On `ggml_metal`,
putting long attention on ggml-metal's tensor-API kernel (padded keys, chunked queries) cut one 1280×768×107,
20-step first/last-frame run on an M5 Pro from 11,553.8 s to 5,438.5 s (2.12×; a single
run, [details](docs/models/minimax-h3.md#long-sequence-attention-on-metal)). Consult the
[current coverage and precision notes](docs/models/minimax-h3.md) for the actual
fixtures, device runs and performance limits.

The shared endpoints are `/api/video-generate`, `/api/video-generate/stream` and
`/v1/videos/generations`. Host configs accept `--video-width`, `--video-height`,
`--video-steps`, `--video-frames` and `--fps` as request defaults. `GET /api/models`
advertises the loaded checkpoint's conditioning capabilities. Web chat and
TensorAgent choose the mode from the attachments; uploading a picture to Ref2VA
uses it as an identity reference. Load FL2VA to animate it as the first frame.
See [API examples](TensorSharp.Server.Host/API_EXAMPLES.md#video-generation-apivideo-generate-v1videosgenerations)
for fields, upload paths and responses.

## Video generation (Wan)

A `wan` GGUF turns a prompt — plus an optional first-frame image on the Wan 2.2
models — into an H.264 MP4, from `TensorSharp.Cli`, the server's three video
endpoints, and the Web UI chat. Wan is the **video-only** family: it reports no
audio, no end-frame and no reference conditioning, so `--end-image`, `--ref-image`,
`--ref-video`, `--ref-video-audio`, `--ref-audio`, `--audio-vae` and `--no-audio` are
MiniMax-H3 flags in practice — for a clip that comes back with a soundtrack see
[Video generation with audio (MiniMax-H3)](#video-generation-with-audio-minimax-h3)
above. Full architecture detail is in the
[Wan card](docs/models/wan.md); this section is the operator's view: which
checkpoint to download, and which knobs actually change the wall clock.

### Which checkpoint

| Family | Latent | Modes | Notes |
|---|---|---|---|
| Wan 2.2 TI2V-5B | 48 ch, 16×16×4 (`Wan2.2_VAE.safetensors`) | T2V + I2V | dense 5B, 24 fps, natively 720p; ~2.7× fewer DiT tokens than Wan 2.1 at the same resolution, so it is both the fastest and the highest-quality option on consumer GPUs |
| Wan 2.2 A14B (T2V / I2V) | 16 ch (36 ch I2V input), `wan_2.1_vae.safetensors` | T2V + I2V | two 14B experts switched at a timestep boundary; **both** expert GGUFs must be present (same folder, or `HighNoise/` + `LowNoise/`) |
| Wan 2.1 T2V (1.3B / 14B) | 16 ch, `wan_2.1_vae.safetensors` | T2V | single DiT |

Every family also needs the UMT5-XXL text encoder
(`umt5-xxl-encoder-Q8_0.gguf`) and the matching video VAE. All three companions
are resolved from the DiT's own directory, subfolders such as `VAE/`,
`HighNoise/` and `LowNoise/` included, so one `--local-dir` is enough;
`--video-vae` / `--video-text-encoder` (and `--video-dit2` for the second A14B expert)
override the search.

Wan is the one family that rejects a backend outright: it runs on `ggml_cuda`,
`ggml_vulkan`, `ggml_metal`, `ggml_cpu`, `cuda` and `cpu`, and **not** on
`--backend mlx`. `ggml_cuda` is the fastest (RTX 2000 Ada, Wan2.1-1.3B F16,
832×480×33f, 30 steps: `ggml_cuda` 12.0 s/step vs `ggml_vulkan` 17.2 and direct
`cuda` 19.3); `cpu` / `ggml_cpu` are for functional use only.

### The fast lane: step-distilled checkpoints

**This is the single biggest speed lever anywhere in TensorSharp, and it costs
nothing but a different download.** The official Wan2.2-TI2V-5B recipe is 50 steps × 2
classifier-free-guidance passes = **100 DiT passes**. A step-distilled
checkpoint (Turbo / Lightning / FastWan / DMD) is trained to run guidance-free
in a handful of steps, so the same video costs **4 DiT passes** — 1/25th of the
denoising work.

TensorSharp detects one from the DiT **file name**: any of `turbo`, `distill`,
`lightning`, `lightx2v`, `fastwan`, `-dmd` (case-insensitive), or an explicit
`<N>steps` / `<N>_steps` token for 1 ≤ N ≤ 16, which wins over the markers. A
marker with no step count means 4. On load the console prints

```
step-distilled checkpoint detected -> 4 steps, guidance off (--diffusion-steps / --cfg override)
```

so you can confirm from the log that it fired. No flag is involved — a distilled
GGUF is passed as an ordinary `--model`.

Measured on an M5 Pro (20-core GPU, 48 GB unified), `ggml_metal`,
Wan2.2-TI2V-5B Q8_0, 1088×832×121f = 27 404 tokens, image-to-video — i.e. the
full five-second 720p-class request:

| | Base checkpoint | **Turbo checkpoint** |
|---|---|---|
| DiT passes | 100 (50 steps × CFG) | **4** (4 steps, guidance-free) |
| per pass | 120.2 s | 120.2 s |
| denoise total | 12 020 s | **481 s** |
| VAE decode, 121 frames | 563 s | 563 s |
| **end to end** | **≈ 3 h 30 m** | **17 m 30 s** |

Only the `--model` path changes between those two columns. Once distilled, the
VAE decode is the bottleneck (~55% of the run), not the DiT.

Getting one (TI2V-5B — note the file names spell the version with an
**underscore**, `Wan2_2`, unlike the base repo):

```bash
pip install -U huggingface_hub
hf download hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF Wan2_2-TI2V-5B-Turbo-Q8_0.gguf --local-dir models
# the Turbo repo ships no VAE and no text encoder — take them from the base repos
hf download QuantStack/Wan2.2-TI2V-5B-GGUF VAE/Wan2.2_VAE.safetensors --local-dir models
hf download city96/umt5-xxl-encoder-gguf umt5-xxl-encoder-Q8_0.gguf --local-dir models

dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model models/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf \
    --backend ggml_metal --image first_frame.png --output out.mp4 \
    --prompt "the cat runs toward the camera, cinematic tracking shot" \
    --video-frames 121 --fps 24

dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model models/Wan2_2-TI2V-5B-Turbo-Q8_0.gguf \
    --backend ggml_metal --video-frames 121 --fps 24
```

For Wan 2.2 I2V-A14B the drop-in distilled GGUFs are
[jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF](https://huggingface.co/jayn7/WAN2.2-I2V_A14B-DISTILL-LIGHTX2V-4STEP-GGUF),
which ships the distillation already merged into both experts under `high_noise/`
and `low_noise/`; download both and point `--model` at either one. It ships no
VAE and no text encoder, so take `VAE/Wan2.1_VAE.safetensors` from
[QuantStack/Wan2.2-I2V-A14B-GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF)
and the UMT5-XXL encoder as above.

The same distillations also run as LoRAs on the base checkpoints, applied
unmerged:
`--lora config/lora/wan-2.2-ti2v-5b-turbo.json` on Wan2.2-TI2V-5B, and
`--lora config/lora/wan-2.2-i2v-a14b-lightning-high.json --lora config/lora/wan-2.2-i2v-a14b-lightning-low.json`
on the two Wan2.2-I2V-A14B experts
([lightx2v/Wan2.2-Lightning](https://huggingface.co/lightx2v/Wan2.2-Lightning)).
Each switches to 4 steps with guidance off. See
[Wan LoRA plug-ins](docs/models/wan.md#lora-plug-ins).

### `--cfg-cache-stride` (base checkpoints only)

A guided step is `v = v_cond + (cfg-1)·d` with `d = v_cond - v_uncond`. The
guidance direction `d` changes far more slowly across the schedule than `v`
does, so `--cfg-cache-stride N` runs the unconditional pass on one step in `N`
and reuses the cached `d` in between. At 50 steps, `2` runs 77 of the 100 passes
(**1.30×**) and `3` runs 70 (**1.43×**). The first three steps and the last
always recompute `d`. Server JSON field: `"cfgCacheStride": 2`.

It is an approximation — leave it off when matching a reference sample matters —
and it is pointless on a step-distilled checkpoint, which already runs
guidance-free (the cache is disabled whenever cfg ≤ 1.0).

### Making a large request cheaper, in order of effect

1. **Use a step-distilled checkpoint.** 100 DiT passes become 4; this dwarfs
   everything else.
2. **Fewer frames.** 121 → 61 roughly quarters the attention work (token count
   is `latent_frames × (h/2) × (w/2)` and self-attention is `O(tokens²)`) and
   halves the VAE decode.
3. **Smaller frame area** — but not below Wan's training resolutions. Under
   ~0.3 MP the model is out of distribution and the video gets *worse*, not just
   cheaper; the pipeline warns below that. Wan is trained at 480p (832×480) and
   720p (1280×704), so generate at a supported size and downscale afterwards.
4. **Fewer steps**, base checkpoints only — 30 instead of the official 50 is
   visibly close and 1.7× cheaper.
5. **`--cfg-cache-stride 2` or `3`** — 1.30× / 1.43×, base checkpoints only.

Resolution against wall clock on the same M5 Pro, same Turbo checkpoint and
image:

| Output | Tokens | Denoise | VAE decode | **Total** |
|---|---|---|---|---|
| 736×544 × 81f (3.4 s, 480p class) | 8 211 | 84 s | 159 s | **4 m 09 s** |
| 736×544 × 121f (5 s, 480p class) | 12 121 | 137 s | 237 s | **6 m 19 s** |
| 1088×832 × 121f (5 s, 720p class) | 27 404 | 481 s | 563 s | **17 m 30 s** |

480p (≈0.4 MP) is a resolution Wan is *trained* at, so the first two rows are
in-distribution rather than a degraded mode — that is the setting to reach for
when a few minutes matters.

### Server defaults

`--video-frames N` and `--fps N` set server-wide **defaults**, not caps, for the
Web UI and all three video endpoints; a request that supplies `frames` or `fps`
overrides each independently. With both omitted the model recipe applies: 49
frames at 24 fps for Wan2.2-TI2V, 33 at 16 fps otherwise. Frame counts are
snapped to the VAE's `4k+1` temporal grid. Keep the model's native FPS and change
the frame count to change duration — changing only FPS changes playback speed.

### Other Wan knobs

These exist for A/B and debugging; all of them make things slower except where
noted. `TS_WAN_VAE_MPS_CONV=0` restores ggml's im2col+GEMM conv lowering on Metal
(MPSGraph is the default and took a 736×544×81f VAE decode from 159 s to 80 s);
`TS_WAN_VAE_GEMM_MAX_MB` sets the im2col budget and `TS_WAN_VAE_TILE=0` disables
tiling; `TS_WAN_HEARTBEAT_S` sets the progress tick interval (default 30 s, `0`
silences it); `TS_FFMPEG` points at the `ffmpeg` used for near-lossless CRF 17
H.264 export.

The DiT switches of the earlier Wan pipeline are **removed and refused at
startup**: `TS_WAN_DIT_CAPTURE`, `TS_WAN_DIT_FLASH`, `TS_WAN_DIT_KV_F16`,
`TS_WAN_DIT_FFN_CHUNK_MB`, `TS_WAN_DIT_TRACE`, `TS_WAN_DIT_MAX_LAYERS`,
`TS_WAN_NO_RESIDENT`, `TS_WAN_DIRECT_FUSED_ATTN`, `TS_WAN_DIRECT_TIMING` and
`TS_WAN_DEBUG_DUMP`. Wan now runs on the shared diffusion runtime, which keeps
each one's default: the persistent graph, flash attention over F16 keys and
values, 256 MB feed-forward chunks, resident weights, and the direct backends'
attention routing.

## Generating from ComfyUI

[`examples/comfyui/`](examples/comfyui/README.md) is a ComfyUI custom node pack that runs
these video and image generations from a ComfyUI workflow. Its nodes start a server for
a `config/` preset, send each generation to the server's streaming route with ComfyUI's
progress bar and Cancel, and return the clip with its sound, its last frame and the
pictures as ComfyUI types. ComfyUI needs no change.

## Mixture-of-Experts CPU offload (`--n-cpu-moe`)

Large MoE models spend almost all of their bytes on routed experts while
activating only a small fraction of them per token — Qwen3.6-35B-A3B is ~11 GB
of weights for ~3B active parameters. `--n-cpu-moe N` keeps the routed experts
of the first N layers in system RAM, leaving attention, the norms, the router
and the always-active shared expert on the accelerator. `--n-cpu-moe` therefore
means "these experts do not live in VRAM" — not "these experts are multiplied on
the CPU". Where they are multiplied depends on the batch:

* **Decode (one token, or any batch under `TS_HOST_MOE_DEVICE_MIN_BATCH`, default
  128).** The host multiplies them, reading the quantized blocks zero-copy out of
  the GGUF mmap. One token only touches `n_expert_used` experts, so this is a few
  MB of RAM traffic per layer against the hundreds of MB an upload would cost.
* **Prefill (a real batch).** The experts are *streamed* to the accelerator for
  that one graph and multiplied there, then the staging memory is reused by the
  next layer — they are never made resident. A 512-token batch amortizes the
  upload over every token in it, and the arithmetic is what the GPU is for.
  llama.cpp's scheduler makes the same call (`ggml_backend_sched` sends an op
  whose weights live in a host buffer back to the GPU above
  `op_offload_min_batch_size`).

Three things make the streamed side fast, and they are why TensorSharp's
offloaded prefill runs several times faster than llama.cpp's on the same files:

1. **The host pages are locked.** A copy out of a pageable mmap cannot DMA — the
   driver stages it through a small pinned buffer. `cudaHostRegister` on the
   expert range costs ~65 ms/GiB once and takes the transfer from 9.3 GB/s to
   55.6 GB/s on PCIe 5.0 x16. Disable with `TS_HOST_MOE_PIN=0`; bound it with
   `TS_HOST_MOE_PIN_MAX_MB` (default: 60% of the cgroup/host memory limit).
2. **Only the experts this batch routes to are sent**, grouped into consecutive
   runs — the same trick llama.cpp's scheduler plays with its used-expert bitset.
   At 512 tokens a large expert pool is only partly covered, and at the small
   batches speculative verification and light serving produce it is a large
   saving. `TS_HOST_MOE_EXPERT_FILTER=0` restores whole-stack uploads.
3. **The copies are issued asynchronously** on the backend's own stream and
   synchronize once, with the graph, instead of three times per layer.

The offloaded layers stay inside the fused whole-model graph: the accelerator
pauses after each offloaded layer's router, the experts are multiplied (on the
host, or on the accelerator from streamed weights), and the result is handed back
before the next segment runs. Everything else in the token — attention, the
shared or dense FFN, the LM head — stays in one graph submission. This holds for
Qwen3.5/3.6, Gemma 4 MoE and DiffusionGemma; Gemma 4 MoE segments its
prefill graph the same way, and DiffusionGemma's block decode hands the host all
of the canvas positions at once so its offloaded side is a GEMM rather than a
matvec. Qwen3.5/3.6 segments its prefill graph the same way, and both it and
Gemma 4 MoE keep the fused graph under tensor parallelism too (see the `--tp`
note below). Nemotron-H,
on the shared decoder runtime, pauses its step graph for each offloaded layer the
same way, on one device or over `--layer-split` stages; on a tensor executor whose
device is not the host, a prompt chunk wider than 16 rows streams its selected
experts to the device for the step. It refuses offload under `--tp N`. GPT-OSS,
also on the shared decoder runtime, pauses its step graph the same way on every
backend, on one device or over `--layer-split` stages; direct `cuda` keeps the step
on the device, ringing the host for decode rows and short chunks and prefetching
the next layer's host experts for prompt chunks of 32 rows or more. It refuses
offload under `--tp N` too; see
[gptoss.md §10](docs/models/gptoss.md#10-expert-offload---n-cpu-moe----cpu-moe).

Measured on 2 x Xeon 6952P + RTX PRO 6000 Blackwell (PCIe 5.0 x16), **pp8192 /
tg128**, peak per-process VRAM. The full comparison against llama.cpp — two prompt
lengths, five offload depths per model, and DeepSeek V4 Flash across two GPUs
(a model whose support was removed on 2026-12-04, so its rows are left out here) — is in
[docs/moe_cpu_offload_benchmark.md](docs/moe_cpu_offload_benchmark.md):

| Model | Setting | Peak VRAM | Prefill | Decode |
| --- | --- | --- | --- | --- |
| gemma-4-26B-A4B (UD-IQ4_XS) | default | 16.4 GiB | 11,274 tok/s | 161 tok/s |
| | `--n-cpu-moe 8` | 15.4 GiB | 6,500 tok/s | 80 tok/s |
| | `--n-cpu-moe 16` | 13.8 GiB | 4,888 tok/s | 55 tok/s |
| | `--cpu-moe` (30 layers) | 10.8 GiB | 3,072 tok/s | 40 tok/s |
| Qwen3.5-35B-A3B (UD-IQ4_XS) | default | 19.4 GiB | 9,405 tok/s | 160 tok/s |
| | `--n-cpu-moe 24` | 15.1 GiB | 5,259 tok/s | 52 tok/s |
| | `--cpu-moe` (48 layers) | 11.3 GiB | 3,709 tok/s | 39 tok/s |
| gpt-oss-20b (Q8_0/MXFP4) | default | 12.9 GiB | 12,925 tok/s | 213 tok/s |
| | `--n-cpu-moe 12` | 9.2 GiB | 6,394 tok/s | 52 tok/s |
| | `--cpu-moe` (24 layers) | 4.7 GiB | 3,798 tok/s | 28 tok/s |

The gpt-oss-20b rows here and in the laptop table below were measured on the legacy
GPT-OSS model, removed in 2026-11; the shared decoder runtime's offload measurements
are in [gptoss.md §10](docs/models/gptoss.md#10-expert-offload---n-cpu-moe----cpu-moe).

At every offload depth that is **4.5-10.9x** llama.cpp's prefill and **2.5-4.5x**
its decode on the three seam models. Peak VRAM is higher than llama.cpp's (1.1x
resident, up to 3.5x fully offloaded) — see the report's VRAM note.

Greedy output is **token-identical** at every offload depth on gemma-4-26B-A4B.

A small-machine picture from the same feature on a laptop (RTX 3080 Laptop
16 GB / i7-11800H, 96-token generation) — note how far under the card's 16 GB
the offloaded configurations sit, and that both the GPT-OSS and DiffusionGemma
baselines were over the WDDM spill threshold, which is why offload makes them
*faster* as well as smaller there:

| Model | Setting | Peak VRAM | Prefill | Decode |
| --- | --- | --- | --- | --- |
| gemma-4-26B-A4B (Q4_K_XL) | default | 16.1 GB | 190 tok/s | 39.7 tok/s |
| | `--n-cpu-moe 8` | 13.1 GB | 52 tok/s | 38.6 tok/s |
| | `--n-cpu-moe 16` | 10.2 GB | 24 tok/s | 21.6 tok/s |
| | `--cpu-moe` (30 layers) | 4.8 GB | 15 tok/s | 17.7 tok/s |
| gpt-oss-20b (Q8_0) | default | 16.2 GB | 2.7 tok/s | 0.3 tok/s |
| | `--n-cpu-moe 12` | 14.0 GB | 58 tok/s | 25.4 tok/s |
| | `--cpu-moe` (24 layers) | 2.9 GB | 29 tok/s | 12.1 tok/s |
| diffusiongemma-26B-A4B (Q4_K_M) | default | 16.0 GB | — | 1709 ms/step |
| | `--n-cpu-moe 16` | 9.8 GB | — | 2287 ms/step |
| | `--cpu-moe` (30 layers) | 3.0 GB | — | 4697 ms/step |

(Those laptop prefill numbers predate the streamed-expert path; the same
configurations are several times faster now.)

Notes:

* **Pick the smallest N that fits.** Each offloaded layer costs decode
  throughput, so offload only as many layers as you need to free the VRAM the
  KV cache wants.
* **Decode pays the most, proportionally.** Prompt processing streams the
  experts to the accelerator and stays within a small factor of the resident
  run; decode is bounded by how fast the host can read `n_expert_used` experts
  per layer out of RAM, which is where the throughput goes.
* **The worker count is capped at 64.** The decode-side matmul is one token
  wide — memory-bound work with a barrier after every op — so past a few dozen
  threads each extra worker only adds a barrier participant, and on a 2-socket
  host it adds cross-socket traffic too. Measured on 2x Xeon 6952P
  (192 cores / 384 threads), gemma-4-26B `--cpu-moe`, ms of host matmul per 30
  offloaded layers: 8 threads 45, 16 threads 35, 32 threads 17.6, 64 threads
  17.3, 96 threads 26, 192 threads 120. `--cpu-moe-threads N` overrides.
* **Routing stays on the accelerator**, so expert selection and weights are the
  same ones the fully resident path would pick.
* **The fused whole-model graph is kept.** Qwen3.5/3.6, Gemma 4 MoE, GPT-OSS and
  DiffusionGemma each run a whole token (for DiffusionGemma, a whole canvas
  block) as ONE accelerator graph, and offload does not give that up. Each
  offloaded layer's expert matmuls are cut out of the graph; everything else —
  attention, norms, the router, the shared/dense FFN and the LM head — keeps
  running fused, with the accelerator pausing only to hand the host that layer's
  routed-expert work. Gemma 4 MoE segments its *prefill* graph the same way, so a
  prompt chunk is still one dispatch with the host doing a real GEMM over every
  token in it.
* **Nemotron-H keeps its step graph too.** On the shared decoder runtime every
  Nemotron step is one graph; an offloaded layer's routed experts are computed on
  the host (one projection, ReLU^2, then down) while the router, the selection,
  the latent projections and the shared expert stay on the device. It works on one
  device and over `--layer-split` stages on every backend, and is refused under
  `--tp`. Measured on one A40 with every MoE layer offloaded: Nemotron 3.5
  Lightning Q4_0 on `ggml_cuda` peaks at 3.7 GB of VRAM against 18.8 GB resident
  (decode 143.2 -> 32.8 tok/s), and Bolt-24GB at 6.5 GB (decode 70.8 -> 16.3
  tok/s); see [nemotron.md §10](docs/models/nemotron.md#10-expert-offload---n-cpu-moe----cpu-moe).
* **Combines with tensor parallelism.** Under `--tp N` the offloaded layers'
  seams are merged into the same segment schedule the ranks already use for
  their AllReduce points, so the fused multi-rank graph is kept — Qwen3.5/3.6
  and Gemma 4 MoE run both decode and prefill fused. Each offloaded layer is
  evaluated ONCE, on the host, over the unsharded expert stack: the host expert
  backend is a single thread pool, so splitting that matmul per rank would only
  serialize on it while paying an extra download each. The single result is then
  placed so the graph's own reduction lands on the single-GPU value (rank 0 only
  where the layer output feeds a later AllReduce, every rank where it does not).
  Measured on 2x L4 24 GB (short prompt, prefill 512 / decode 64):

  | Model | Setting | Resident weights (GPU0 + GPU1) | Prefill | Decode |
  | --- | --- | --- | --- | --- |
  | Qwen3.5-35B-A3B (UD-IQ4_XS) | `--tp 2` | 9397 + 8032 MB | 1942 tok/s | 76.5 tok/s |
  | | `--tp 2 --cpu-moe` | 2277 + 912 MB | 66 tok/s | 17.8 tok/s |
  | gemma-4-26B-A4B (UD-IQ4_XS) | `--tp 2` | 6835 + 6087 MB | 3062 tok/s | 59.7 tok/s |
  | | `--tp 2 --n-cpu-moe 8` | 5459 + 4711 MB | 217 tok/s | 36.5 tok/s |
  | | `--tp 2 --cpu-moe` | 1588 + 840 MB | 60 tok/s | 13.2 tok/s |

  Greedy output on Gemma 4 is byte-identical to the same `--tp N` run without
  offload on most prompts and, on the rest, agrees for hundreds of characters
  before taking an equivalent alternative ending; Qwen3.5 likewise tracks the
  resident run to a paraphrase point. Both are deterministic — the gap is the
  host expert matmul's activation quantization, a ~1-5% relative
  difference on a single GPU. The pure-C# `cuda`
  backend has no host-MoE seam, so `--tp N --cpu-moe` there prints the
  `[moe-offload] WARNING` and keeps the experts resident.
* **GLM-5.2 / GLM-5.3 (`glm-dsa`) serve their offloaded experts straight from the mapping.** The native
  glm-dsa executor keeps host-resident routed experts in the GGUF mmap and
  multiplies them in place instead of copying them into a private buffer
  (`TS_GLM_MOE_MMAP=0` copies instead), which is what makes offloading 30 of a
  744B model's layers a load-time no-op rather than a 100 GB memcpy. It composes
  with `--tp`: offloaded layers keep their experts whole and rank 0 evaluates
  them. Measured on 3x RTX PRO 6000, GLM-5.2 UD-IQ2_XXS, prefill 2048 /
  decode 64: `--n-cpu-moe 30` is 94.7 / 16.4 tok/s against 915.9 / 43.9 fully
  resident. Offload buys the fit here, not the speed — it frees enough VRAM to
  raise the sized context from 342,272 to 646,400 tokens.
* **Qwen 3.8 Flash Next plans the offload itself on Apple silicon.** Its
  UD-Q2_K_XL file is 79.6 GB: 46.0 GB of routed experts and a 28.8 GB n-gram
  table. Unset, `ggml_metal` keeps whole layers' experts on the GPU while they
  fit both the Metal working set and the RAM the offloaded layers need for their
  page cache, offloads the first layers and logs the plan (`[moe-offload]
  qwen4exp (planned): ...`); `--n-cpu-moe N` overrides it. Wiring more is not
  faster past that point: a wired layer holds all 512 experts, used or not.
  The n-gram table is never uploaded; a token's 16 rows are read on demand with
  random-access advice, in parallel. Measured on an M5 Pro (48 GB) in one session,
  random-token pp512 / tg128 against llama.cpp's best configuration on the same Mac
  (CPU only, 12 threads, no op offload: 50.07 / 22.55 tok/s): 147.6 / 21.1 tok/s with
  the planned split (15 layers' experts on the GPU), 153.4 / 21.2 with 16, and decode
  slower with every layer past that (20.6 / 20.3 / 19.0 with 18 / 20 / 22). On real text (a 1,818-token prompt, 256 greedy
  tokens) it prefills at 109.4-115.5 tok/s and decodes at 12.8-12.9, against
  llama-server's 20.4-22.4 and 13.00-13.24 (28.8-31.6 and 11.94-12.48 with
  `--no-op-offload`). See the
  [model card](docs/models/qwen38-flash-next.md#larger-than-memory).
* **Muse Spark places expert stacks one at a time.** On its native executor,
  `TS_MUSE_SPARK_CPU_MOE=auto` overrides `--n-cpu-moe` with a byte-minimizing plan:
  each layer's dense weights stay on its GPU, and its gate, up and down expert stacks
  are placed independently so that as few bytes as possible land on the host. The
  startup log lists the host stacks (`6,7,...,18:gu,...,45:d`). On hosts with two or
  more NUMA nodes, host stacks are copied into memory local to pinned worker threads
  (`TS_MUSE_SPARK_HOST_NUMA=0` keeps the GGUF mapping); on the 2-socket test host that
  raised host expert bandwidth from about 100 to 165-174 GB/s. Batches of 2-16 tokens
  run host experts through a static-row kernel whose results match ggml's bit for bit.
  Host experts keep automatic pipelined prefill off; the current
  comparison, on ten A40s with every expert in GPU memory, is the
  [llama.cpp comparison](docs/perf/muse-spark-vs-llama-cpp.md). See the
  [model card](docs/models/muse-spark.md#native-whole-model-executor).
* **MiniMax-M3.1 counts the dense layers too.** On its native executor `--n-cpu-moe N`
  serves the routed experts of layers 0..N-1 from system RAM, as llama.cpp does, and layers
  0-2 are dense, so `--n-cpu-moe 3` or less moves nothing (the load says so). Each MoE layer's
  experts are about 3.8 GiB. `TS_MINIMAX_M3_CPU_MOE=auto` instead places only the gate, up and
  down stacks that do not fit, and NUMA-local host copies with pinned workers are on by
  default on multi-socket hosts (`TS_MINIMAX_M3_HOST_NUMA=0` keeps the mapping). Layer split
  only: `--tp` keeps every expert in GPU memory and refuses `--n-cpu-moe`. Offload was not
  measured on the full checkpoint. See the
  [model card](docs/models/minimax-m3.md#how-it-runs).
* **Mistral 5 plans the offload itself.** Without `--n-cpu-moe`, a file that does not fit
  keeps the experts of as many layers on the accelerator as fit and leaves the others in
  system RAM; the log names the plan (`[moe-offload] nemochonk (planned): ...`) and
  `--n-cpu-moe N` overrides it. It works on one device, over `--layer-split` stages and
  beside `--tp`, and is refused with `--tp` and `--layer-split` together. Blocks 0, 1, 2 and
  6 have no routed experts, so `--n-cpu-moe 7` moves three layers. Measured on one RTX A40
  (48 GB) with `ggml_cuda`: UD-Q4_K_XL (53.4 GB), 8 layers planned to the host, takes a
  prompt of 1,735 tokens in 2.9 s and decodes at 42 tok/s. See the
  [model card](docs/models/mistral5.md#memory).
* **One-token host experts run on TensorSharp's own kernel.** ggml's CPU dot
  products, but on a team woken once per layer and parked as soon as the layer is
  done, instead of a ggml graph whose workers wake at every call. A busy-waiting
  team was faster still on the host and slowed the GPU segments between layers
  1.5-2x on Apple silicon, so the team sleeps. `TS_HOST_MOE_DECODE=0` restores
  the graph path.
* **Streamed experts are faulted in on many threads first.** The copy that streams
  a layer's experts reads its source on one thread; against an SSD-backed mapping
  that was 0.7 GB/s on an M5 Pro, and 2.3 GB/s once the pages are faulted in
  concurrently beforehand. A copy out of a page-locked range is split at the
  registration boundaries the neighbouring stacks leave (one `cudaMemcpyAsync`
  cannot span two), and unloading a model unregisters its locked ranges.
* `TS_HOST_MOE_DEBUG=1` prints the segment
  plan (the node cuts) and each seam's activation norms. `TS_HOST_MOE_TIMING=1`
  reports the offloaded side's wall clock split into per-call setup and host
  matmul, which is what tells you whether a slow run is the expert GEMM or the
  scaffolding around it; `=3` splits each decode pass into accelerator
  segments, host experts and uploads, and `=4` times the one-token kernel's
  phases and how late its workers wake.

## Tensor Parallelism & Distributed Inference

TensorSharp supports **tensor parallelism (TP)** — splitting a single model across
multiple GPUs using the Megatron-LM column/row-parallel pattern — and
**distributed (multi-node) tensor parallelism**, where TP spans multiple
machines connected over a TCP peer-to-peer network.

### TP vs. the layer split — what happens on a multi-GPU box

Choose the execution mode explicitly on the CLI and server:

- `--tp N` / `TENSORSHARP_TP_DEGREE=N` selects tensor parallelism. It shards
  weights inside each layer across N local GPUs, with collectives combining
  the partial results. Supported distributed architectures can add
  `--tp-node-id` and `--tp-peers` to span nodes.
- `--layer-split N` / `TENSORSHARP_LAYER_SPLIT_DEGREE=N` places whole layers
  across N local GPUs. It increases capacity; a token still visits its layers
  in sequence, so a throughput improvement is not guaranteed. This mode is
  also available across nodes through `--tp-node-id` and `--tp-peers` for supported stage executors. See [multi-node inference](docs/multi-node-inference.md).

These options are mutually exclusive. An unsupported model/backend/mode
combination fails at startup instead of changing modes or silently using one
GPU. Commands that previously used `--tp N` to place whole layers must migrate
to `--layer-split N`. CPU backends cannot run a multi-GPU mode.

Qwen 3.8 Flash Next (`qwen4exp`) supports whole-layer placement on `ggml_cuda`,
`ggml_vulkan` and `cuda`, and tensor parallelism as the shared runtime's per-rank graphs on
`cuda` and `ggml_cuda`; the two are separate modes. Neither has been measured on GPUs since the
runtime replaced `Qwen4ExpModel`; see [Supported architectures](#supported-architectures).
DeepSeek V4.1 runs layer split, tensor parallelism and their hybrid as the shared
runtime's graphs on multi-device backends, and across nodes on `ggml_cuda` only.
GLM-5.2 / GLM-5.3 (`glm-dsa`) also require `--layer-split N` to select the
local layer-split device count. With neither mode configured, the default is
one device. They also support `--tp N` on GGML GPU
backends through their native local tensor-parallel path; they do not support
cross-node TP. GLM-5.3-Flash and Mistral 5 run layer split, tensor parallelism and
their hybrid as the shared runtime's graphs, and both modes across nodes on `ggml_cuda`.

```bash
# Qwen 3.8 Flash Next: put whole layers on two local GPUs
TensorSharp.Cli/bin/TensorSharp.Cli --model qwen38-flash-next.gguf \
    --backend ggml_cuda --layer-split 2

# The server accepts the same parameter
TensorSharp.Server.Host/bin/TensorSharp.Server.Host --model qwen38-flash-next.gguf \
    --backend ggml_cuda --layer-split 2

# Config-file equivalent
{ "model": "qwen38-flash-next.gguf", "backend": "ggml_cuda", "layer-split": 2 }
```

Historical Qwen3.8-Flash-Next-UD-Q2_K_XL measurements on 2× A100-80GB found
byte-identical greedy output on one and two GPUs, prefill about 1520–1550 t/s,
and decode about 56 t/s in both placements. They establish capacity and
correctness for that checkpoint, not a general speedup.

### Local tensor parallelism (single process, multiple GPUs)

Split the model across N GPUs within one process (direct CUDA, or the GGML CUDA / Vulkan backends). Each GPU holds `1/N` of
the sharded weights (column-parallel QKV/gate/up, row-parallel output/down) plus
a full copy of replicated weights (norms, embeddings, LM head). Per-GPU KV
caches are independent; AllReduce reconverges the hidden state after each
row-parallel projection. On direct CUDA it runs ordered on the devices where
every GPU pair passed the peer self-test: the ranks' streams wait on each
other's events, every rank sums the partials over the peer mappings in rank order
(the same bits on every rank) and the host never waits, so a step's kernels keep
flowing across its reductions. A decode step advances one position without a
trace and, on direct CUDA, is recorded once as one CUDA graph over every GPU and
replayed after (Qwen3.8 Flash Next on two RTX PRO 4000s: 104 tok/s, against 27.6
unrecorded); prompt chunks stream each GPU's ops as they are traced.

```bash
# CLI: 2-GPU tensor parallelism
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2

# Server: same flag (TENSORSHARP_TP_DEGREE=2 env var also works)
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll \
    --model <model.gguf> --backend cuda --tp 2

# Config JSON
{ "tp": 2, "backend": "cuda", "model": "<model.gguf>" }
```

### Distributed tensor parallelism (multi-node, peer-to-peer TCP)

Distribute TP across multiple machines. Each node runs its own process with its
own local GPUs; nodes communicate over a TCP mesh using a length-prefixed
framing protocol. AllReduce is hierarchical: local P2P within each node, then
TCP across node representatives, then broadcast back — minimizing network
traffic to `1/tp_local` of the data per collective.

```bash
# 2 nodes × 2 GPUs each (4 GPUs total)
# Node 0:
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 0 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# Node 1:
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda --tp 2 \
    --tp-node-id 1 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# Server as the cluster front-end: the server must be node 0 (the driver that
# owns sampling and serves HTTP); every other node runs a TensorSharp.Cli worker
# with the same model, backend, and peer list. The TENSORSHARP_TP_* env vars
# work as well.
# Node 0 (server / driver):
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --backend cuda \
    --tp 2 --tp-node-id 0 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# Node 1 (CLI worker):
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend cuda \
    --tp 2 --tp-node-id 1 --tp-peers "192.168.1.10:9500,192.168.1.11:9500"

# Config JSON (per node)
{ "tp": 2, "tp-node-id": 0, "tp-peers": "192.168.1.10:9500,192.168.1.11:9500", "backend": "cuda" }
```

Every node must use the same `--tp-peers` list (or `TENSORSHARP_TP_PEERS` env
var) and a unique `--tp-node-id` (or `TENSORSHARP_TP_NODE_ID`). The port
(`9500` in the examples) is not a default — it must be specified explicitly and
must be reachable between all nodes.

### Supported architectures

| Architecture | TP status | Notes |
|---|---|---|
| Mistral 3 | ✅ + layer split + hybrid | Shared decoder runtime: `--tp T`, `--layer-split P` (local, or multi-node on GGML CUDA/Vulkan) and both together (`--tp T --layer-split P`, P stages of T GPUs each) on `cuda`, `ggml_cuda` and `ggml_vulkan`; concurrent requests stay batched in every placement. See [unified execution](docs/design/unified-execution.md) |
| Mistral 5 | ✅ + layer split + hybrid | Shared decoder runtime: `--tp N` runs per-rank graphs on `cuda`, `ggml_cuda` and `ggml_vulkan` for N = 2, 4 or 8 (delta-product heads with their states, query heads, and the routed, shared and dense feed-forwards by width; the single key and value head, the index, the router and the residual streams run whole on every rank), `--layer-split N` places whole-layer stages, and `--tp T --layer-split P` runs both. Host experts work beside either, not beside both. Both modes run across nodes on `ggml_cuda`. See [Mistral 5](docs/models/mistral5.md#memory) |
| Gemma 4 | ✅ + layer split + hybrid | Shared decoder runtime: `--tp N` runs per-rank graphs on `cuda`, `ggml_cuda` and `ggml_vulkan` (attention by heads, the dense feed-forward and every routed expert's fused gate\|up and down by their width), `--layer-split N` places whole-layer stages (the per-layer embeddings carried from stage to stage, a KV-shared layer on its source's stage), and `--tp T --layer-split P` runs every stage's layers as per-rank graphs over its T GPUs; concurrent requests stay batched in every placement. `--n-cpu-moe` is refused under `--tp` |
| Qwen 3.5 / 3.6 family | ✅ + layer split + hybrid | Shared decoder runtime. Where no experts are on the host, every tensor-parallel group runs per-rank graphs (`cuda`, `ggml_cuda` and `ggml_vulkan`; a hybrid's on every stage's group): each rank traces its shard, a block of key heads and the value heads that read them (with its own GatedDeltaNet state), its slice of every projection and of each routed and shared expert's width, and, on the last stage with an untied head, its slice of the LM head's vocabulary. With host experts each rank's GatedDeltaNet block runs as one native graph (`TSGgml_Qwen35GdnLayerTP`) and the rest per op, routed experts spread whole over the ranks. `--layer-split P`, `--tp T --layer-split P` and multi-node pipelines too; concurrent requests stay batched. [Bonsai2](docs/models/bonsai2.md) (`qwen35` files with PRISM PQ2_0 / PTQ1_0 tensors) is the exception: single-device GGML backends only, so `--tp` is refused |
| Qwen 3.8 Flash Next | ✅ + layer split + hybrid | Shared decoder runtime, per-rank graphs on `cuda` and `ggml_cuda` only (ggml's executor runs ranks only on CUDA, and this family runs only as graphs): attention and GatedDeltaNet heads and each expert's width split as on Qwen 3.5; the hyper-connection mixers, the PLE layer and the QSA indexer run whole on every rank, partial sums all-reduced in F32. No host experts under `--tp`. `--layer-split N` on GGML CUDA/Vulkan and `cuda`; `--tp T --layer-split P` runs every stage's layers as per-rank graphs over its T GPUs (covered on simulated devices only). The figures in the [model card](docs/models/qwen38-flash-next.md#multi-gpu) were measured on the removed `Qwen4ExpModel`, whose TP split only the FFNs. |
| GPT OSS | ✅ + layer split + hybrid | Shared decoder runtime: `--tp N` runs per-rank graphs on `cuda`, `ggml_cuda` and `ggml_vulkan` (attention by heads with the sinks, every expert by its width, the down bias added once), and `--layer-split N` places whole-layer stages; concurrent requests stay batched in both. gpt-oss-20b takes `--tp 2` only: its MXFP4 down rows are 90 blocks, so `--tp 4` / `--tp 8` are refused at load (the removed legacy model ran them as expert parallelism). `--tp T --layer-split P` runs every stage's layers as per-rank graphs over its T GPUs, and `--n-cpu-moe` is refused under `--tp`. gpt-oss-20b ran `--tp 2` and `--layer-split 2` on two GPUs with the one-GPU greedy text ([unified execution §9.5](docs/design/unified-execution.md#95-multi-gpu-and-concurrency-audit-2026-11-28)); the hybrid is covered on simulated devices only ([card](docs/models/gptoss.md#8-serving-mechanisms)) |
| Nemotron-H | ✅ + layer split + hybrid | Shared decoder runtime: `--tp N` runs per-rank graphs on `cuda`, `ggml_cuda` and `ggml_vulkan` (Mamba-2 sharded by contiguous blocks of groups, attention by heads, every expert by its width; the router and the selection run on every rank; `--tp 2` at most on Nemotron 3.5 Super VL / Bolt, whose attention layers have 2 KV heads), and `--layer-split N` places whole-layer stages; concurrent requests stay batched in both. `--tp T --layer-split P` runs every stage's layers as per-rank graphs over its T GPUs, and `--n-cpu-moe` is refused under `--tp`. Nemotron-H 8B and Nemotron 3.5 Lightning ran `--tp 2` and `--layer-split 2` on two GPUs ([unified execution §9.5](docs/design/unified-execution.md#95-multi-gpu-and-concurrency-audit-2026-11-28)); the hybrid is covered on simulated devices only ([card](docs/models/nemotron.md#8-serving-mechanisms)) |
| Muse-Glimmer | ✅ (`--tp 2` at most) | Its 2 KV heads cap the degree at 2; GGML CUDA / Vulkan only, and a DFlash drafter is declined under TP — the CLI warns and decodes plainly, the server refuses to start (see [Constraints](#constraints)) |
| Muse Spark | ✅ (local only) + layer split | `--tp N` on GGML CUDA runs the native whole-model executor with every layer split over the first N CUDA GPUs (choose them with `CUDA_VISIBLE_DEVICES`; `TENSORSHARP_TP_DEVICES` is refused) through upstream ggml's meta backend, the mechanism behind llama.cpp's `-sm tensor`. Attention is split by KV group, routed experts along their hidden dimension in 256-element units and the output head by vocabulary rows; norms, router and latent projections are copied to every GPU, and each layer ends in two all-reduces. N may be uneven but at most the 16 KV heads, the GPUs must be identical, and every expert stays in GPU memory (`--n-cpu-moe N`, `TS_MUSE_SPARK_LAYER_SPLIT` and `TS_MUSE_SPARK_PIPELINE=1` are refused); pipelined prefill and speculation are off under it. On ten A40s `--tp 10` decodes at 22.63 tok/s, 1.40x llama.cpp's `-sm tensor`, while `--layer-split 10` prefills long prompts faster (see the [llama.cpp comparison](docs/perf/muse-spark-vs-llama-cpp.md) and the [model card](docs/models/muse-spark.md#tensor-parallelism-on-the-native-executor)). `TS_MUSE_SPARK_NATIVE=0`, and `--tp` on GGML Vulkan, keep the older per-op path: whole GQA head groups and whole experts per rank, router and output head on rank 0, `TENSORSHARP_TP_DEVICES` honoured. The two modes cannot be combined, and distributed groups are refused |
| MiniMax-M3.1 | ✅ (local only) + layer split | `--tp N` (2 to 16 identical CUDA GPUs) on GGML CUDA runs the native whole-model executor on upstream ggml's meta backend over the first N CUDA GPUs (choose them with `CUDA_VISIBLE_DEVICES`; `TENSORSHARP_TP_DEVICES` is refused). With four KV heads, attention, the sparse-attention indexer and the K/V/index-key caches are mirrored on every GPU, so each GPU holds less context (45,824 tokens on eight A40s); the dense, routed and shared-expert FFNs split along their hidden dimension, one all-reduce per layer. Refused under `--tp`: `--layer-split`, `--n-cpu-moe`, `--draft-model`, `TS_MINIMAX_M3_MSA=kernel`, distributed groups and non-CUDA backends. `--layer-split N` is the long-prompt mode ([card](docs/models/minimax-m3.md#tensor-parallelism)) |
| GLM 5.x | ✅ (`glm-dsa` local only) + layer split + hybrid (GLM-5.3-Flash) | **GLM-5.3-Flash** runs the shared decoder runtime's placements: `--tp N` runs per-rank graphs on `ggml_cuda` and `cuda` (KDA heads in contiguous blocks with their recurrent states, MLA query heads, every routed expert and the dense and shared FFNs by width; the pooled indexer, hyper-connection mixes, latent row and router replicated), `--layer-split N` places whole-layer stages, `--tp T --layer-split P` runs every stage's layers as per-rank graphs, and host experts (`--n-cpu-moe`) run beside `--tp` with rank 0 carrying the host result. `ggml_vulkan` runs the same placements since 2026-12-16 (it ran the previous engine's local native TP before), and since 2026-12-17 so do `--tp-node-id` / `--tp-peers` on `ggml_cuda` (a prompt pipelined over every node's stages; [across nodes](docs/models/glm.md#across-nodes), [multi-node guide](docs/multi-node-inference.md)). **GLM-5.2 and GLM-5.3 (`glm-dsa`)**: GGML GPU backends only, local/single-process (`--tp-node-id` / `--tp-peers` are hard-refused); MLA heads and the hidden rows inside every routed expert are sharded. Plain GLM-5.3 accepts `--tp N` on the same local terms and replicates the MLA and indexer caches on every rank, so `--tp` multiplies the KV footprint; nothing has ever been run on it at `--tp N>1` — the only recorded arithmetic is a non-fit, `--tp 8` wanting 41.7 GiB per rank against 46 GB cards — so treat it as an accepted mode rather than a validated configuration, and note that `--spec` is refused there whenever `--tp N>1`. Use `--layer-split N` for whole-layer placement |
| DeepSeek V4.1 Flash | TP + layer split + hybrid | The shared runtime's graphs: `--layer-split N` places whole layers, `--tp N` splits attention and experts over ranks, both together run the hybrid. Across nodes on `ggml_cuda` only. See [multi-node setup and limits](docs/multi-node-inference.md). |
| Hunyuan Dense | ✅ + layer split + hybrid | Shared decoder runtime: the same placements as Mistral 3 (`--tp T`, `--layer-split P`, both together), with batched serving in each. |
| DiffusionGemma | — | Single device; `--tp N > 1`, `--layer-split N > 1`, and distributed groups are refused at startup. |
| Wan 2.1 / 2.2 | — | Single device; `--tp N > 1`, `--layer-split N > 1`, and distributed groups are refused at startup. |
| MiniMax-H3 | TP (`cuda`) + layer split | `--layer-split N` on `cuda` and `ggml_cuda` runs the denoiser's 50 blocks as whole-block stages over N GPUs, balanced by weight bytes: each GPU holds its stage's weights and LoRA factors, and the residual stream goes from stage to stage once a step. It fits a denoiser that one GPU cannot hold; it does not make a step faster. `--tp N` on `cuda` shards every block instead (each GPU holds 56/N attention heads and 14336/N FFN columns of every block, two all-reduces a block; the LoRA plug-in is sharded with it): N must divide the 56 heads, and each GPU's share of the attention output and fc2 inputs must be whole quant blocks, so a Q4_K checkpoint takes `--tp 2`, `4` or `7` and refuses `8` at load. Either way the text encoder, vision tower and both VAEs stay on the first GPU. `--tp` on `ggml_cuda` (GGML's ranked runner takes no DiT regions), `--tp` with `--layer-split`, and distributed groups are refused at startup. Covered on simulated host devices (layer split bit for bit; `--tp 2` and `--tp 4` within 4e-7 of one device); the two-GPU tests have not been run yet, and no speed-up is claimed |
| Qwen-Image-2.1 | ✅ (local only, diffusion transformer) | `--tp N` (any GPU count that divides the 32 attention heads — 2, 4, 8 or 16 on one machine — subject to block alignment when the weights are sharded) on `ggml_cuda` / `ggml_vulkan` shards the DiT's attention heads and MLP columns; LoRA plug-ins are sharded with it. Measured with the retired native graph at 1.34-1.57× on 2× A40 with `ggml_cuda`, but slower than one GPU on `ggml_vulkan` (0.86×, host reduction); the diffusion runtime's sharded programs have not been run on two GPUs yet. The text encoder, vision encoder and VAE stay on the first GPU, and multi-node groups are refused. See the [Qwen-Image-2.1 card](docs/models/qwenimage21.md#cuda-graphs-and-tensor-parallelism) |

### Backend support

TP runs on the **direct CUDA** backend (`--backend cuda`) and on the **GGML
CUDA / Vulkan** backends (`--backend ggml_cuda`, `ggml_vulkan`). MLX is
single-device.

On the GGML backends each rank gets its own ggml backend on its own GPU, with
its own device-resident weight shards and KV cache. Cross-GPU AllReduce uses
ggml-cuda's collective (NCCL when the build finds it, its P2P pipeline
otherwise); small payloads are reduced in host memory instead, which is cheaper
because GGML activations already live there.

```bash
# 2 GPUs on the GGML CUDA backend
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --backend ggml_cuda --tp 2

# Choose which physical GPUs the ranks map to
TENSORSHARP_TP_DEVICES=0,2 dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model <model.gguf> --backend ggml_cuda --tp 2

# Muse Spark's native --tp uses the first N visible CUDA GPUs instead
CUDA_VISIBLE_DEVICES=0,2 dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll \
    --model <muse-spark shard 1> --backend ggml_cuda --tp 2
```

Muse Spark's native `--tp` on `ggml_cuda` is the exception to the per-rank
layout above: one ggml meta backend spans the GPUs, and the all-reduce runs
over NCCL when the build has it (over shared memory, `NCCL_P2P_DISABLE=1`, when
a probe finds peer copies broken) or ggml's peer-copy exchange otherwise; an
explicit `GGML_CUDA_ALLREDUCE` overrides that choice.

**What to expect.** GGML TP started as a *capacity* feature — it lets a model
that does not fit in one GPU's VRAM run entirely on GPUs — and fused per-rank
execution (Stage 1c) made it a latency win as well. Each TP block now runs as a
per-rank fused native graph (attention, dense FFN, MoE trunk, GatedDeltaNet)
instead of op-at-a-time, so a rank issues a handful of graph launches per layer
rather than hundreds of native calls.

Measured on 2× RTX 2000 Ada (16 GB each, PCIe, no NVLink), prefill 512 /
decode 64, tok/s:

| Model | 1 GPU | `--tp 2` |
|---|---|---|
| Gemma 4 E4B Q8_0 | 2760 / 37.3 | 2488 / **51.7** |
| Gemma 4 26B-A4B IQ4_XS | 1845 / 48.5 | 2537 / **51.2** |
| Qwen 3.5-9B Q8_0 | 1461 / 23.1 | 399 / **24.4** |
| Qwen 3.5-35B-A3B IQ4_XS | does not fit | **184 / 18.1** |

Decode — the memory-bound half TP should help — is 1.39× a single GPU on
Gemma 4 E4B and 1.06× on Qwen 3.5-9B; both Gemma 4 models produce output
byte-identical to their single-GPU runs. Prefill is compute-bound and pays the
collectives, so it lands at or below the single-GPU figure on models that fit on
one card. Qwen 3.5-35B does not fit a 16 GB card at all, so TP is the only way
to run it.

How much TP buys depends on the interconnect and on how much of the layer it can
actually split. On GLM-5.2 (3x RTX PRO 6000, PCIe, no NVLink) it buys nothing:
`--tp 3` measures pp2048 505.6 / tg64 17.6 against 915.9 / 43.9 on the plain
layer split, because each of the 78 layers needs two all-reduces of a
`[6144, n_tokens]` hidden state and that costs more bus time than the split saves
in arithmetic. It also holds a full-length cache on *every* rank, which drops the
fitted context from 342,272 to 91,136 tokens, and it changes the reduction order,
so against the recorded llama.cpp goldens a 2-bit MoE reproduces 3 of 6 prompts
under `--tp 3` where the layer split reproduces 5 of 6.
Reach for it there on an NVLink host, or when a model fits no other way.

On architectures that support the combination, TP composes with MoE CPU offload: `--tp N --n-cpu-moe M` keeps the fused
multi-rank graph and drops the offloaded layers' expert bytes from every rank's
VRAM. See [Mixture-of-Experts CPU offload](#mixture-of-experts-cpu-offload---n-cpu-moe)
for the combined numbers. Qwen 3.8 Flash Next refuses expert offload under TP.

| Variable | Effect |
|---|---|
| `TENSORSHARP_TP_DEVICES` | GPU ordinals per rank, e.g. `0,2` (default `0..tp-1`). Muse Spark's and MiniMax-M3.1's native `--tp` refuse it; use `CUDA_VISIBLE_DEVICES` there |
| `TS_GGML_TP_PARALLEL=0` | Drive ranks sequentially instead of concurrently (diagnostic) |
| `TS_GGML_TP_DEVICE_AR_THRESHOLD` | Element count above which AllReduce uses the device collective (default 262144) |
| `TS_GGML_F32_RESIDENT=0` | Bind F32 linear weights per call instead of keeping them device-resident (diagnostic) |
| `GGML_CUDA_AR_BF16_THRESHOLD` | Payload size above which ggml-cuda's collective converts F32 to BF16 before reducing. TensorSharp raises ggml's default (1 byte — i.e. always) to 1 MB so decode-sized collectives reduce exactly; `0` disables the conversion entirely |
| `GGML_CUDA_ALLREDUCE` | `nccl` / `internal` / `none`, passed through to ggml |

### Constraints

- Head-sharded architectures require `numHeads`, `numKVHeads`, and `intermediateSize` to divide by the TP degree. The shared decoder runtime also refuses, at load, a degree that does not divide the Gated DeltaNet key heads (Qwen 3.5 family, Qwen 3.8 Flash Next) or that cuts a sharded weight, an expert's width included, into partial quantization blocks.
- Quantized row-parallel splits require `ne0` divisible by `tp × blockSize`.
- Batched/continuous-batching forward under TP is implemented for the shared decoder runtime's families (Mistral 3, Hunyuan Dense, the Qwen 3.5 family, Qwen 3.8 Flash Next, Nemotron-H, GPT OSS); Gemma 4 falls back to per-sequence forward under TP.
- **Muse-Glimmer** caps at `--tp 2`: it has 2 KV heads, and no model here replicates KV heads when `numKVHeads < tp`. A DFlash drafter is declined under TP (the CLI warns and decodes plainly; the server refuses to start, exit code 2), its KV-block pages work under TP too (the snapshot walks each layer's per-rank caches), and it requires the GGML CUDA/Vulkan backends — the fused per-rank plan needs a device collective that ggml-metal does not provide.
- **Muse Spark**'s native `--tp` (`ggml_cuda`) does not need an even split: N may go up to its 16 KV heads (16 KV groups over 10 GPUs gives each GPU one or two, rotating per layer), and the experts split along their hidden dimension in 256-element units. It keeps the executor's sequence slots, batched decode, retained conversations and shared-prefix checkpoints; K/V row growth and checkpoint copies run on the GPUs. It refuses to load rather than run a plan it cannot honour: unlike GPUs, a GPU left without a KV group or expert rows, or a graph op the GPUs cannot run (a tensor-parallel layer cannot fall back to the CPU).

### Cluster tuning & diagnostics

Local AllReduce prefers CUDA peer-to-peer access. At startup the group enables peer
access for every device pair that reports it, then runs a round-trip self-test
(a peer copy and a kernel reading the peer's memory); with every pair good the
reduction runs ordered on the devices (no host synchronization), else it reduces
to GPU 0 and broadcasts with the host waiting for every device:
some topologies (L4 behind certain PCIe switches, IOMMU-enabled hosts, small
BAR1 windows) advertise peer access but silently transfer corrupt data, and any
pair that fails the test is demoted to host staging permanently. Hardware
without peer access at all (A16 vGPU profiles, most consumer cards) simply
stages through host memory from the start.

| Variable | Default | What it does |
|---|---|---|
| `TENSORSHARP_TP_DISABLE_P2P=1` | off | Force every cross-GPU transfer through host memory, exactly as no-peer hardware does. Use it to check whether a multi-GPU defect lives in the P2P DMA path. |
| `TENSORSHARP_TP_HOST_ALLREDUCE=1` | off | Run the local AllReduce as device→host, sum on the CPU, host→device. Slower, but matches the multi-node reduce exactly — useful for isolating P2P correctness issues. |
| `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS=N` | `120` | How long a node retries outbound connections to its peers. Nodes are usually launched by hand seconds or minutes apart, so a peer's listener may not be up yet; raise this for slow orchestrators. |
| `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS=N` | `300` | Per-receive timeout on a peer socket. Without it a stalled peer would block on the OS TCP keepalive (often 2+ hours) instead of failing the collective. |

Startup logs make the topology explicit: the local group prints
`Tensor parallelism: N GPUs (<device names>)`, P2P demotions print a
`TP: P2P disabled…` / self-test warning, and every distributed node prints
`[TcpCommunicator] Rank r/N connected to all peers.` once the mesh is complete.

More than eight GPUs: CUDA allows a GPU at most 8 peer connections, and an NCCL
build of ggml-cuda grants each kernel-scratch pool chunk to every peer-capable GPU
at once, which aborted every `ggml_cuda` run on ten GPUs (`peer mapping resources
exhausted`). TensorSharp's Linux build wraps `cuMemSetAccess` without patching
ggml: on that refusal the chunk stays private to its own GPU, a one-time
`[CUDA] GPU N cannot share its kernel-scratch memory with ...` warning is printed,
and NCCL gets `NCCL_P2P_DIRECT_DISABLE=1` unless it is already set or
`NCCL_P2P_DISABLE` is on. Tensor copies between GPUs do not use that pool.

### Redis-backed shared state

On the server, Redis backs one thing: the OpenAI Responses API store — the
completed responses (`"store"` defaults to true) that `GET /v1/responses/{id}`
returns — which is otherwise a bounded in-memory cache. It is retrieval only:
`previous_response_id` chaining is rejected with HTTP 400 either way.

```bash
# Responses API store in Redis
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model <model.gguf> --backend cuda \
    --redis-url localhost:6379
```

An already-set `TS_RESPONSES_STORE_REDIS_URL` wins over `--redis-url`, and startup
logs `Redis configured via --redis-url: the Responses API store uses <url>.`
Redis holds no KV state. Cross-request KV reuse on the server comes from the
engine's in-process radix prefix cache and, for the shared system prompt, from the
checkpoints persisted under `prefix-cache/` (see `--no-prefix-cache`).

## Feature × environment variable matrix

Quick reference for which environment variables (and matching CLI flags) gate each major feature. Variables in **bold** are required to turn the feature on; everything else is a tunable for a feature that's already enabled by default.

#### Continuous batching & prefix reuse

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Continuous-batching engine (`InferenceEngine` + scheduler) | ON in Server, CLI generation, and TensorAgent | `TS_SCHED_DISABLE_BATCHED=1` to force per-seq fallback | `--no-continuous-batching` / `--continuous-batching` |
| Radix KV prefix reuse | ON for supported models | `TS_SCHED_PREFIX_CACHE=0` disables reuse | `--no-prefix-cache` also disables warmup |
| Scheduler tunables (per-step token budget, max in-flight seqs, prefill chunks, block pool size, decode quantum) | engine defaults | `TS_SCHED_MAX_BATCHED_TOKENS`, `TS_SCHED_MAX_RUNNING_SEQS`, `TS_SCHED_PREFILL_CHUNK`, `TS_SCHED_SOLO_PREFILL_CHUNK`, `TS_SCHED_NUM_BLOCKS`, `TS_SCHED_BLOCK_SIZE`, `TS_SCHED_DECODE_QUANTUM` | — |

Radix keeps page snapshots, model-paged blocks, and model-owned continuation states
in one prefix index. Reuse respects conversation scopes, explicit cache markers,
media identities, and each model's resumable boundaries. Public prefix checkpoints
remain eligible for disk persistence. Engine API callers should supply a stable
`SequenceState.CacheScope` for conversation reuse; an unscoped request shares only
its declared `SharedPrefixTokens` in Radix mode. The families that take part: the
Qwen 3.5 / 3.6 / 3.8-27B family (`qwen35*`, `qwen3next`), Gemma 4, GLM 5.x, Qwen 3.8
Flash Next (holder / end-state reuse),
Mistral 3 and Hunyuan Dense (page reuse), Muse-Glimmer, Nemotron-H, GPT-OSS, Mistral 5 and DeepSeek V4.1 (holder / end-state reuse on the shared runtime; the cached prefixes of Nemotron-H and Mistral 5 carry the recurrent states at their checkpoints), and Muse Spark
(retained native slots donated to the continuing request, page reuse on its per-op
path); DiffusionGemma and the media-generation models do not. `--spec` does not turn it off.

Startup warmup makes the common system/developer messages and tool declarations
available to new chats as a public prefix. With the Web UI enabled, the server
warms its shared chat prompt before accepting requests; `--no-webui` skips that
prompt because API clients supply their own instructions and tools. Model kernel
warmup and API prefix reuse are unaffected. TensorAgent warms after loading a model.
Both attach a checkpoint store so models supporting export/import can restore
the prefix on a later launch. Interactive CLI warms its shared prefix at startup;
`/new` and `/reset` start a fresh conversation scope while retaining the engine's
public cache. Independent CLI JSONL conversations also share only their declared
system prefix. CLI caching is in memory and is rebuilt after the process exits.

Reuse requires identical rendered tokens, including tool schemas, the chat
template and thinking settings, and remains subject to cache budgets. The host
declares shared prefixes of at least 64 tokens; CLI eager startup warmup uses
the same minimum, but shorter CLI prefixes can be cached by actual requests.
Copyable model checkpoints can preserve the exact boundary; page-only models
reuse complete pages. Models
without copyable checkpoints or reusable pages cannot share a system checkpoint
across sessions. Models without export/import support cannot persist it across
launches. `--warmup-runs` controls extra inference warmups; these can populate the
same public cache but are not required for interactive startup prefix warmup.

The CLI's normal generation uses the shared scheduler; its reported prefill time is
time to first token, including scheduling and sampling. The standalone model benchmark
continues to measure its direct backend decode paths, including MLX pipelining.

#### Per-model batched / paged forward (`IBatchedPagedModel.ForwardBatch`)

`--no-continuous-batching` (`TS_SCHED_DISABLE_BATCHED=1`) forces the per-sequence KV-swap path for every model, speculation included.

| Model | Default state | Env vars | Native-kernel sub-toggle |
|---|---|---|---|
| Mistral 3 | ON in every local placement (TP, layer split, hybrid); a multi-node layer split uses the serialized stage protocol | — | — |
| Hunyuan Dense | ON in every placement (TP, layer split, hybrid); a block-quantized KV cache keeps the K/V snapshot path | — | — |
| Gemma 4 | ON | — | — |
| Qwen 3.5 / 3.6 family | ON | — | — |
| GPT OSS | ON on every backend: the shared decoder runtime's batched slots (each request's own device-resident K/V, a 768-cell ring for each sliding-window layer), also under `--tp` and `--layer-split` | — | — |
| Nemotron-H | ON on every backend: the shared decoder runtime's batched slots (each slot's Mamba-2 conv window and SSM state, paged K/V for the attention layers), also under `--tp` and `--layer-split` | — | — |
| GLM-5.3-Flash (`glm5next`) | ON on every backend the shared decoder runtime serves it on: batched slots of any width (each slot's KDA conv and delta-net states, its K = V latent and indexer rows), also under `--tp`, `--layer-split`, their hybrid and across nodes | — | — |
| Mistral 5 (`nemochonk`) | ON on every backend the shared decoder runtime serves it on: batched slots (each slot's convolution windows and delta-product states, its keys, values and index rows), also under `--tp`, `--layer-split`, their hybrid and across nodes | — | — |
| GLM 5.x (`glm-dsa`) | not implemented — concurrency runs on native per-sequence **slots** instead (each request owns its MLA and indexer caches and its own `n_past`; binding a request switches the active slot without moving KV bytes). MLA keeps one 576-wide row per token and the DSA indexer scores that same contiguous history, so there is no paged-KV layout to batch over | — | Batched fused decode over those slots is ON by default (one graph, one token per sequence, weights read once): 1.81x aggregate decode at 4 concurrent requests. Set `TS_BATCHED_FUSED_DECODE=0` to use serial fused decode. Batching changes GEMM shapes, and a 2-bit MoE can amplify that into different expert picks. |
| DiffusionGemma | Separate diffusion scheduler in the Web UI path; not an `IBatchedPagedModel` autoregressive path | `DIFFUSION_MAX_BATCH`, `DIFFUSION_STEPS` | The prompt and each canvas step run on the shared decoder runtime's graphs (one prompt cache per request); the scheduler admits requests between blocks |

#### Speculative decoding

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Speculative decode engine | OFF | **`TS_SPEC=1`** | `--spec` / `--no-spec` |
| Speculation algorithm | `auto` | `TS_SPEC_TYPE` | `--spec-type auto\|draft-head\|block\|ngram` |
| Max tokens drafted per step | `8` | `TS_SPEC_DRAFT` | `--spec-draft N` |
| Draft-confidence gate | per algorithm (`0.15` / `0.35` / `0`) | `TS_SPEC_PMIN` | `--spec-pmin X` |
| Separate drafter GGUF (Gemma 4 `gemma4-assistant`, DSpark, DFlash / DFlash2, Qwen 3.8 Flash Next shared MTP head) | none | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| DeepSeek V4.1 DSpark drafter GGUF (`deepseek41-dspark` or the 1017 `dflash` export, every backend) | none | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| Muse-Glimmer DFlash / DFlash2 drafter GGUF | none | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| [Muse-Glimmer suffix proposals](docs/models/muse-glimmer.md#suffix-proposals-for-text-the-reply-repeats) | ON for a single text-only request with a DFlash drafter on one `ggml_cuda` or `cuda` device, with greedy decoding or sampling | `TS_MUSE_GLIMMER_SUFFIX_DRAFT=0` disables them | — |
| Qwen 3.5 / 3.8 DFlash2 drafter GGUF | none | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| MiniMax-M3.1 DSpark drafter GGUF (`dflash`, converted from the Hugging Face release; layer split only, refused under `--tp`) | none | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` |
| Fused DFlash graphs (ggml) | ON | — | — |
| DFlash speculative prefill chunk | `1024` (capped by the drafter ring and the trunk's window) | `TS_DFLASH_PREFILL_CHUNK` | — |
| DFlash2 candidate selector | ON when the checkpoint has one | `TS_DFLASH_SELECTOR=0` drafts by per-position argmax instead (diagnostic only) | — |
| DFlash2 grouped convolution | ON when the checkpoint has one | `TS_DFLASH_CONV=0` drops it (diagnostic only) | — |
| Gemma 4 fused verify / draft kernels (ggml) | ON | — | — |
| Gemma 4 dense fast rollback on partial accept | ON | — | — |

#### GLM 5.x (`glm-dsa`)

The full list, including the debug and A/B knobs, is in the
[GLM card](docs/models/glm.md#environment-knobs). These settings apply to GLM-5.2
and GLM-5.3 (`glm-dsa`) only. GLM-5.3-Flash
runs on the shared decoder runtime, ignores every `TS_GLM_*` variable and uses the runtime's settings
([GLM-5.3-Flash](docs/models/glm.md#glm-53-flash-glm5next)). `TS_GLM_PERF`, `TS_GLM_GRAPHS`,
`TS_KDA_SCAN_R4` and `TS_GLM_TP_GRAPH_OPTIMIZE`, read only by GLM-5.3-Flash's deleted previous
engine, were removed in stage S11: setting one now stops the CLI or server at startup with advice
(`TensorSharp.Runtime/RemovedCliFlags.cs`).

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Executor | native whole-model ggml graph | `TS_GLM_NATIVE=0` runs the managed per-op path on a GGML backend | `--backend cpu` / `cuda` are managed regardless |
| Prefill micro-batch | `1024` | `TS_GLM_UBATCH=N` — on GLM-5.2, `2048` measures pp2048 1145.8 vs 918.9 when VRAM allows | — |
| GPUs the layer split spreads over | 1 | — | `--layer-split N` |
| Per-device headroom left for compute buffers | `3072` MB | `TS_GLM_VRAM_RESERVE_MB=N` | — |
| Context window | advertised length as a **ceiling**, refitted to free VRAM after load | `MAX_CONTEXT=N` makes it a hard limit instead | `--max-context N` |
| Tensor-parallel split halves | `3` (heads + routed experts) | `TS_GLM_TP_SHARD` (1 heads, 2 experts, 3 both), `TS_GLM_TP_OVERSUBSCRIBE=1` packs ranks onto one GPU for testing | `--tp N` |
| Host-resident experts read from the GGUF mmap | ON | `TS_GLM_MOE_MMAP=0` copies into a private buffer instead | `--n-cpu-moe N` selects the layers |
| Batched fused decode across sequences | ON | **`TS_BATCHED_FUSED_DECODE=0`** disables it | — |
| Cached built+allocated graphs | `8` | `TS_GLM_GRAPH_CACHE=N` | — |
| Weight-load parallelism | `16` threads / `64` MB chunks | `TS_GLM_LOAD_THREADS`, `TS_GLM_LOAD_CHUNK_MB` | — |

#### DeepSeek V4.1 Flash (`deepseek41`)

V4.1 runs on the shared decoder runtime; the full picture is in the
[DeepSeek V4.1 card](docs/models/deepseek41.md).

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Executor | the shared decoder runtime's graph program on every backend; `ggml_cuda` is the serving path, `ggml_cpu` and `cpu` are correctness and portability paths | — | `--backend` |
| YOCO bounded replay (approximate prefill from layer 20 on) | ON, last 140 positions of a prompt call | `TS_DSV41_YOCO_KEEP=N`, `0` = exact prefill | — (env only) |
| KV cache | F16 on every backend | `KV_CACHE_DTYPE`: `q8_0` / `q4_0` are refused, `f32` runs F16 with a notice | — |
| Placement | one device | — | `--layer-split N`, `--tp N`, both for the hybrid; `--tp-node-id` / `--tp-peers` across nodes on `ggml_cuda` only |
| Host experts | none | `TS_N_CPU_MOE`, `TS_CPU_MOE`, `TS_CPU_MOE_THREADS` | `--n-cpu-moe N`, `--cpu-moe`, `--cpu-moe-threads N` (not on `ggml_metal` / `ggml_vulkan`) |
| Speculation | OFF | `TS_SPEC`, `TS_SPEC_TYPE` | `--draft-model` (a `deepseek41-dspark` file or the 1017 `dflash` export, every backend); `--spec --spec-type ngram` without a drafter |
| Vision | OFF without a companion | — | `--mmproj` (a prepared `deepseek41_vision` companion or llama.cpp's `mmproj`), every backend |
| Removed variables | — | `TS_DSV4_*` and `TS_DSV41_*` other than `TS_DSV41_YOCO_KEEP` stop the host at startup (the card lists them); `TS_DSV4_LOAD_THREADS` / `_CHUNK_MB` / `_STATS` and their later names `TS_LOAD_THREADS` / `TS_LOAD_CHUNK_MB` / `TS_LOAD_STATS` were removed with the direct-CUDA weight uploader (GLM-5.3-Flash stage S11) | — |
| Multi-turn KV prefix reuse and per-sequence slots on `--backend cpu` | neither: every diverging turn re-prefills and concurrent requests serialize | — | — |

#### MiniMax-M3.1-Flash (`minimax-m3`)

Every `TS_MINIMAX_M3_*` variable, with its default, is in the
[environment variable matrix](docs/env_var_feature_matrix.md#out-of-matrix-minimax-m31-knobs).

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Executor | native whole-model ggml graph on `ggml_cuda`; `ggml_cpu` as a correctness path; other backends refused | — | `--backend ggml_cuda` |
| GPUs | **one** (the 232 GiB checkpoint does not fit) | `TENSORSHARP_LAYER_SPLIT_DEGREE`, `TENSORSHARP_TP_DEGREE` | `--layer-split N` or `--tp N` |
| Explicit layers per GPU | automatic placement | `TS_MINIMAX_M3_LAYER_SPLIT` | — |
| Attention path | `auto`: dense below position 2048, TensorSharp CUDA MSA kernels above | `TS_MINIMAX_M3_MSA=auto\|dense\|ggml\|kernel` | — |
| Context window | advertised 1,048,576 as a ceiling, capped to what fits and logged | `MAX_CONTEXT=N` makes it a hard limit; `TS_MINIMAX_M3_PLAN_CTX_TOKENS` sizes the K/V reserve across slots | `--max-context N` |
| KV cache | F16 K, V and index keys per sequence slot; block-quantized types refused | — | `--kv-cache-dtype` (only `f16`; `f32` runs as F16 with a warning) |
| Host experts | off | `TS_MINIMAX_M3_CPU_MOE=auto` | `--n-cpu-moe N` (layer split only) |
| Pipelined layer-split prefill | automatic with two or more CUDA GPUs and no host experts | `TS_MINIMAX_M3_PIPELINE`, `TS_MINIMAX_M3_PIPELINE_UBATCH` | — |
| Prefill micro-batch | `2048` | `TS_MINIMAX_M3_UBATCH` | — |
| DSpark speculative decoding | off | `TS_SPEC_DRAFT_MODEL` | `--draft-model <path>` (layer split only) |
| Vision projector | none (convert it; see the card) | — | `--mmproj <path>` |

#### MiniMax-H3 video + audio

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Denoiser residency released before the video VAE loads | ON when the two would not fit in free VRAM (decode peak 16 041 → ~5 600 MiB on a 16 GB card, worth 22 s at 640×384); on `ggml_metal` the denoiser and both VAEs release after every phase | — (the diffusion runtime's residency plan, from measured free VRAM) | — |
| Read the denoiser GGUF ahead of its first upload | ON, after the text encoder runs (concurrent 8 MiB reads: 1 reader on macOS, 16 on Linux, which a network volume needs) | — (`TS_H3_PREFAULT` and `TS_H3_PREFAULT_THREADS` were removed with the retired pipeline) | — |
| Text-encoder read-ahead on `ggml_cuda` | ON | `TS_VIDEO_READAHEAD=0` disables it; `TS_VIDEO_READAHEAD_WORKERS=N` (1–32) sets the readers. It reads the encoder GGUF while the upload warms its pages one fault at a time (A40 pod, 640×384×22, median of four runs: trunk 13.3 → 6.4 s, identical output) | — |
| Text-encoder trunk run in layer groups, each group's device copy released | OFF | `TS_H3_TE_GROUP=N` layers per group — removes the encoder's own spill (peak 16 041 → 12 981 MiB) and is bit-identical, but measured ~3 s slower on a 16 GB RTX 3080 Laptop: a one-shot prefill reads each weight once, so grouping moves all 17 GB anyway and adds allocate/invalidate churn | — |
| Per-phase and per-step timing | ON (`[diffusion]` lines) | — (`TS_H3_PHASE` and `TS_H3_TRACE` were removed with the retired pipeline) | — |
| Execution path | the diffusion runtime: the denoiser's step as one graph program (the GGML graph executor on the ggml backends, the tensor executors on `cpu`, `cuda`, `mlx`), native ggml graphs for the encoders and VAEs | — | `--backend cpu` runs the same pipeline in pure C# instead (t2v, i2v, fl2v and reference conditioning) |
| GGML attention diagnostic | OFF | `TS_H3_NO_FLASH=1` runs GGML's explicit-softmax attention instead of its flash kernel (the dump and trunk-truncation switches were removed with the retired pipeline) | — |
| Companion network + tokenizer overrides | resolved next to the denoiser | `TS_VIDEO_TEXT_ENCODER`, `TS_VIDEO_VAE`, `TS_VIDEO_AUDIO_VAE`, `TS_VIDEO_TOKENIZER`, `TS_VIDEO_UPSCALER`, `TS_VIDEO_DIFFUSION_VAE` | `--video-text-encoder`, `--video-vae`, `--video-upscaler`, `--video-diffusion-vae`, `--audio-vae` |

#### Qwen-Image-2.1

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Prefix KV cache (the text and reference-image keys and values are stored at the first denoising step and reused at every later one) | always ON; it stores what attention reads (F16 on Metal and CUDA, F32 elsewhere), so cached steps reproduce the uncached run; a cache larger than half of the memory the device reports free is declined with a warning, and that request recomputes the prefix every step | none: `TS_QWEN21_PREFIX_CACHE`, `TS_QWEN21_PREFIX_CACHE_TYPE` (with its 8-bit `q8_0` / `q8_0_v` storage) and `TS_QWEN21_PREFIX_CACHE_MAX_MIB` were removed, and setting one stops the CLI and the server at startup | — |
| Edit noise | `references` — an edit's initial noise follows the seed and its reference images, so an edit never restarts from the noise that drew its source | `TS_QWEN21_EDIT_NOISE=seed` draws edits from the seed's text-to-image noise, as stable-diffusion.cpp does, for matched-noise comparisons (each such edit prints a line saying so); any other value is an error | — |
| Companion overrides | resolved next to the DiT GGUF | `TS_QWEN_IMAGE_VAE`, `TS_QWEN_IMAGE_TE`, `TS_QWEN_IMAGE_MMPROJ` | `--qwen-image-vae`, `--qwen-image-vl`, `--qwen-image-mmproj` |
| Checkpoint variant (Turbo samples its own 8-step schedule) | none: a file name with the word `turbo` is assumed to be Turbo, said at load; any other is `base` | `TS_QWEN_IMAGE_VARIANT` = `base` / `turbo` (any other value refuses the load) | `--qwen-image-variant` |

Qwen-Image-2.1's transformer runs on the shared diffusion runtime as graph programs, which
choose their kernels per backend. The switches of the transformers it replaced (the native
whole graph and the pure-C# one: `TS_QWEN21_FLASH`, `_PAD_MASK`, `_CUDNN_ATTENTION`,
`_CUBLAS_MATMUL`, `_CUBLAS_MIN_ROWS`, `_GRAPH_REUSE`, `_GRAPH_TRACE`, the `TS_QWEN21_CPU_*`
switches and `TS_QWEN21_MEMORY`) were removed; setting one stops the CLI and the server at
startup with `<NAME> was removed: <advice> Unset it.` The switches that chose between the
paths of its VAE, text encoder and vision encoder, and those that traced or profiled them,
were removed the same way (`TS_QWEN_VAE_GPU`, `TS_QWEN_VAE_FUSED`, `TS_QWEN21_VAE_FUSED`, `TS_QWEN21_VAE_ATTN`,
`TS_QWEN_VAE_CONV_TILE_BYTES`, `TS_QWEN_VAE_FUSED_IM2COL_BUDGET`, `TS_QWEN21_VAE_TRACE`,
`TS_QWEN_VAE_PROFILE`, `TS_QWEN_VAE_POOL_TRACE`, `TS_QWEN_TE_FUSED`,
`TS_QWEN_TE_CPU_MATMUL`, `TS_QWEN21_TE_PRESCALE`, `TS_QWEN_TE_TRACE_DIR`,
`TS_QWEN_TE_TRACE_LAYER`, `TS_QWEN_TE_PROFILE`, `TS_QWEN21_VISION_FUSED`); each companion
takes the path that was its default. The
[environment variable matrix](docs/env_var_feature_matrix.md#out-of-matrix-qwen-image-21-knobs)
gives each one's advice.

#### Tensor parallelism & distributed inference

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Local tensor parallelism (multi-GPU, single process) | OFF (`1` GPU) | **`TENSORSHARP_TP_DEGREE=N`** | `--tp N` (CLI and server) |
| GPU ordinals used by the TP ranks (GGML backends; Muse Spark's native `--tp` takes the first N visible CUDA GPUs, so use `CUDA_VISIBLE_DEVICES`) | `0..tp-1` | `TENSORSHARP_TP_DEVICES=0,2` | — |
| Distributed TP node ID (multi-node) | unset (disabled) | **`TENSORSHARP_TP_NODE_ID=N`** | `--tp-node-id N` (CLI and server; the server must be node `0`) |
| Distributed TP peer endpoints | unset (disabled) | **`TENSORSHARP_TP_PEERS=host1:port1,host2:port2`** | `--tp-peers host1:port1,host2:port2` (CLI and server) |
| Peer connect retry window (multi-node) | `120` s | `TENSORSHARP_TP_CONNECT_TIMEOUT_SECONDS=N` | — |
| Per-receive timeout (multi-node) | `300` s | `TENSORSHARP_TP_RECV_TIMEOUT_SECONDS=N` | — |
| Force host-staged cross-GPU copies | OFF (P2P when available) | `TENSORSHARP_TP_DISABLE_P2P=1` | — |
| Force host-staged local AllReduce | OFF (device-to-device) | `TENSORSHARP_TP_HOST_ALLREDUCE=1` | — |

#### Redis shared state (server)

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Redis Responses API store | OFF (in-memory) | **`TS_RESPONSES_STORE_REDIS_URL`** | `--redis-url` |

#### Backends

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Default compute backend | auto, server and CLI: `ggml_metal` (macOS); `ggml_cuda` with a CUDA build and a usable CUDA device; else `ggml_cpu` ([Automatic backend](#automatic-backend)) | `BACKEND` (server only) | `--backend` |
| First-token logit dump (backend A/B) | OFF | `TS_DUMP_LOGITS=<path>` writes, once, as raw float32, the logits that choose the FIRST GENERATED TOKEN: the last prompt row after the whole prompt ran, however it ran (one forward or several chunks, per-sequence / fused / batched prefill, `--tp`, `--layer-split`, the `--benchmark` `Forward` or `ForwardRefill`). Never a warm-up forward, a decode forward or a warm-up request (`--warmup-runs`, the server's prefix-cache warm-up, benchmark warm-up passes). `<path>.json` beside it records the vector's SHA-256, the prompt length and fingerprint, each prefill forward and the plan path it ran under, and the first token, so `eng/validation/compare-parallel-logits.py` can refuse vectors from different prompts and stale sidecars. With several concurrent requests the first one to sample is dumped Lets two backends be compared by logit vector instead of by generated text, where greedy decoding turns a near-tie into a visibly different sentence | — |
| MLX backend library lookup | probe app dir | `TENSORSHARP_MLX_LIBRARY` (full path to `libmlxc`), `TENSORSHARP_MLX_LIBRARY_DIR` (directory) | — |
| MLX pipelined greedy decode (CLI `--benchmark` only) | ON when eligible | — | — |
| MLX `mlock(2)` of GGUF mmap so weights stay resident | ON | `TS_MLX_MLOCK_GGUF=0` to disable | — |
| MLX fused multi-dim KV write (single `slice_update` per cache block) | ON | — | — |
| MLX fused MoE gate+up+SiLUMul Metal kernel | ON | — | — |
| MLX on-device MoE router top-K + softmax | ON when prerequisites are met | — | — |
| MLX layer-boundary `async_eval` cadence | Gemma 4: every 4 layers; Qwen / shared-decoder-runtime families: every 16 layers (Nemotron-H runs whole-forward graphs and does not read it) | `TS_MLX_EVAL_EVERY_N_LAYERS=N` (`0` = disabled where supported) | — |
| MLX allocator caps (memory / cache / wired buffer) | host-derived | `TS_MLX_MEMORY_LIMIT_MB`, `TS_MLX_CACHE_LIMIT_MB`, `TS_MLX_WIRED_LIMIT_MB` | — |

#### Pure C# CPU backend (`--backend cpu`)

The managed matmuls run on a persistent spin-then-park worker pool instead of a
`Parallel.For` per matmul. It deliberately does **not** take every core. That default
was tuned when the rest of the CPU path still used the ThreadPool: pool workers spin
between jobs, so spinning on every core starved that other work. Measured on gemma-4-E4B-it-Q8_0 with
a 122-CPU allocation (prefill / decode tok/s, two interleaved runs per
cell): pool off 21.7,21.0 / 2.0,2.4; 32 threads 24.9,24.1 / 4.9,5.0; 48 threads
25.6,28.5 / 5.4,6.0; 61 threads 24.2,24.9 / 6.3,5.9; 122 threads 13.5 / 4.8 — so
roughly +15% prefill and 2.8x decode at the default width. At 122 only prefill
regresses; decode still beats the pool-off baseline.

The same pool also runs the Core CPU kernels: `TensorSharp.Models` binds Core's
`CpuParallel` hook to it at module load, so the packed F32 SGEMM behind
`Ops.Addmm`, the SIMD elementwise, norm, softmax and RoPE kernels, the
DiffusionGemma kernels and the Qwen-Image text encoder and vision tower share one
set of workers (the Qwen-Image VAE has a wider pool of its own,
`TS_CPU_GEMM_THREADS`). With all of that on the pool, 16 threads instead of the
default 8 on an 8-core / 16-thread i7-11800H made the steps of the Qwen-Image
transformer it then had (the pure-C# one since replaced by the diffusion runtime's
programs) faster but its text-encoder forward and DiffusionGemma's
new-prompt reads slower, so the default width was left as it is.
Quantized weights (Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0) go through a multi-row
int8 GEMM, and F16/BF16/F32 or dequantize-only types through a float-panel GEMM.
Each of these has a `0` switch that restores the previous code in the same binary
(table below); the full list with defaults and measurements is in
[the environment variable matrix](docs/env_var_feature_matrix.md#out-of-matrix-pure-c-cpu-backend-knobs).
To test the AVX2 kernels on an AVX-512 machine use `TS_CPU_DISABLE_AVX512=1`; to
emulate an AVX2-only host, start the process with `DOTNET_EnableAVX512=0`
(.NET 10 ignores the older `DOTNET_EnableAVX512F=0`). Every kernel takes its
instruction set from one decision: AVX-512 needs AVX-512 F/BW/DQ with `Vector512`
accelerated by the runtime, so no kernel family runs AVX-512 while another runs
AVX2.

Those tok/s are the generic managed per-op path on gemma-4-E4B-it-Q8_0 and
nothing else. DeepSeek V4.1 Flash runs here as the shared runtime's graphs on the
managed executor: a correctness and portability path, with no throughput, load
time or resident footprint measured for a V4.1 full checkpoint. See
[DeepSeek V4.1 Flash (`deepseek41`)](#deepseek-v41-flash-deepseek41) above.

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Worker-pool width (managed matmuls, Core CPU kernels, DiffusionGemma / Qwen-Image kernels) | every core up to 8 CPUs; half above that, never below 8; every core on Apple silicon (no SMT) | `TS_CPU_THREADS=N` | — |
| Worker-pool width on decode-sized steps (a step whose weight products read at most 4 activation rows: one sequence's token, or a few sequences' tokens in one step) | on a Mac with performance and efficiency cores (`hw.perflevel0` / `hw.perflevel1`) every core but two, never fewer than the performance cores (16 on an M5 Pro); elsewhere the pool's width; `TS_CPU_THREADS` set alone sets both widths | `TS_CPU_DECODE_THREADS=N` — the workers past it park until a wider step, so the process's other threads (a server's request and streaming threads) find a free core instead of taking one from a pool worker in the middle of a job; outputs do not change. A value above the pool's width counts as the pool's width; no effect under `TS_CPU_POOL=0` (no pool) | — |
| Worker pool at all | ON | `TS_CPU_POOL=0` reverts to ThreadPool `Parallel.For` for every managed kernel that forks — the quantized matmuls, the Core CPU kernels, the DiffusionGemma kernels and the Qwen-Image VAE, text encoder and vision tower (the VAE caps it at `TS_CPU_GEMM_THREADS`) — for hosts that cannot afford spinning threads and for A/B runs in one binary; results do not change. The Direct video networks' row loops keep the pool | — |
| Spin iterations before a worker parks | `4096` | `TS_CPU_SPIN=N` — parking is the expensive part at this width, so the default spins long enough that the steady state never parks | — |
| Work-item sizing for a managed matmul | `131072` weight bytes per item, at most `4` items per worker | `TS_CPU_TASK_BYTES`, `TS_CPU_TASKS_PER_WORKER` — sized from the work rather than the thread count | — |
| Multi-row quantized GEMM (Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0) | ON where AVX2+FMA exists; hosts without it (ARM64 included) take the per-row managed matmul | `TS_CPU_QGEMM_VERIFY=1` checks every GEMM against the per-row matmul (slow); `TS_CPU_QGEMM_MIN_ROWS`, `TS_CPU_QGEMM_TASK_MACS`, `TS_CPU_QGEMM_L2_BYTES` for diagnosis and tuning | — |
| Float-panel GEMM (F16, BF16, F32 and dequantize-only types) | ON where AVX2+FMA exists | — | — |
| Packed F32 SGEMM behind `Ops.Addmm` and the Direct networks | ON (AVX-512 8x32, AVX2 6x16 or portable kernel) | `TS_CPU_SGEMM_KERNEL`, `TS_CPU_SGEMM_KC` / `_MC` / `_NC`, `TS_CPU_SGEMM_DOT_MAXN` for tuning | — |
| AVX-512 kernels | ON when the CPU has AVX-512 F/BW/DQ and the runtime accelerates `Vector512` (the older per-row Q4_0 / Q8_0 dots: when it has AVX-512 F/BW) | `TS_CPU_DISABLE_AVX512=1` runs the AVX2 form of every hand-written kernel; `DOTNET_EnableAVX512=0` (not `DOTNET_EnableAVX512F`) makes the whole runtime AVX2-only | — |
| DiffusionGemma on `cpu` | the shared decoder runtime's graphs on the managed executor: the prompt cache, canvas steps and batched canvases of every backend | — | — |
| Qwen-Image-2.1 on `cpu` | the DiT's graph programs on the managed tensor executor; the text encoder with 8-bit activations on the multi-row integer GEMM; packed-GEMM VAE and vision tower; a request with no size renders at 1024×1024 (1 MP) — `ggml_cpu` and the GPU backends keep 2048×2048 | `TS_CPU_GEMM_THREADS` sizes the VAE's own pool (every logical CPU, at most 64); `TS_QWEN_IMAGE_CPU_MEMORY_CHECK=0` skips the up-front refusal of a size that cannot fit in memory (the DiT's `TS_QWEN21_CPU_*` switches were removed with the pure-C# transformer; the text encoder's `TS_QWEN_TE_CPU_MATMUL` and the `TS_QWEN_VAE_PROFILE` / `TS_QWEN_TE_PROFILE` timings were removed as well) | — |
| Quantized weights on the direct video networks (Wan, MiniMax-H3) | kept in their GGUF storage type and multiplied there (expanding them to F32 at load took 4x the weight memory; on Wan at 256x160x5f, one step, the in-place path measured 80.9 s against 121.4 s) | — | — |

#### Agent Skills

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Agent Skills | ON | `TS_NO_SKILLS=1` disables the feature | `--no-skills` |
| Skill directories to scan | every existing `.agents/skills` from the working directory up to the Git repository root (nearest first), then `<binDir>/skills` (created if missing); the server also scans `<binDir>/skills` first as its upload directory, even with `--skills-dir` | `TS_SKILLS_DIR` (path-separator-separated list; replaces the defaults) | `--skills-dir <path>` (repeatable; replaces the defaults) |
| Skills active up front | none (an API request: none unless it asks for skills) | — | `--skill <name>` (repeatable); per request, `"skills": [...]` |
| Advertising unselected skills to the model | ON for the Web UI; OFF for API requests (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat/ollama`) | — | `--skills-no-discovery`; per request, `"skills_discovery": false` / `true` |
| `skills_run` (executing a skill's scripts) | **OFF** | **`TS_SKILLS_ALLOW_EXEC=1`** | `--skills-allow-exec` |
| Skill-script OS sandbox | `required` (refuse when safe confinement is unavailable) | `TS_SKILLS_SANDBOX` | `--skills-sandbox off\|preferred\|required` |
| Skill-script network access | **OFF** | `TS_SKILLS_ALLOW_NETWORK=1` | `--skills-allow-network` |
| Skill lookups (and code rounds) per turn | `8`, or `24` with `--code-exec` (range 1-64) | `TS_SKILLS_MAX_ROUNDS` | `--skills-max-rounds N` |
| Print the registry and exit | — | — | `--list-skills` |

`TS_NO_SKILLS` and `TS_SKILLS_ALLOW_EXEC` treat any value other than `0` as on.
Both hosts accept the same flag spellings, and a config-file key *is* a CLI flag
(`"skills-dir": ["/srv/skills"]`), so one config file drives either. Full
reference: [Agent Skills in TensorSharp](docs/agent_skills.md).

#### Code execution (the `shell` tool)

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| The `shell`, `read_file`, `write_file` and `apply_patch` tools | **OFF** | **`TS_CODE_EXEC=1`** | `--code-exec` |
| Installing packages | **OFF** | **`TS_CODE_EXEC_ALLOW_INSTALL=1`** | `--code-exec-allow-install` |
| Unrestricted host IP-network access for model-authored commands | **OFF** | **`TS_CODE_EXEC_ALLOW_NETWORK=1`** | `--code-exec-allow-network` |
| Packages an install may name | any (at most 16 per install) | — | `--code-exec-packages <list>` |
| Package index for host-performed installs | installer default | `TS_CODE_EXEC_INSTALL_INDEX` | `--code-exec-install-index <url>` |
| Hosts an install may reach | `pypi.org`, `files.pythonhosted.org`, `registry.npmjs.org` (empty = no pinning) | `TS_CODE_EXEC_INSTALL_DOMAINS` | `--code-exec-install-domains <list>` |
| Deadline for one command | `120` s (a call may ask for up to 10 min) | — | `--code-exec-timeout N` |
| Sampling temperature for coding turns | unset; coding turns still remove the built-in repetition penalty | — | `--code-exec-temperature 0..2` (negative clears it) |
| Shell | `bash`, then `sh`; PowerShell on Windows | — | `--code-exec-shell <path\|name>` |
| Output kept per command | `32768` bytes, truncated from the middle | — | `--code-exec-max-output N` |
| OS sandbox | `required` (refuse where filesystem/IP-network confinement is unavailable) | — | `--code-exec-unconfined` (CLI and server; required on Windows) |

`TS_CODE_EXEC`, `TS_CODE_EXEC_ALLOW_INSTALL` and `TS_CODE_EXEC_ALLOW_NETWORK`
treat any value other than `0` as on. Model-authored commands get no Internet/IP
socket by default, but local Unix IPC is not a complete isolation boundary. The
network opt-in grants unrestricted host IP-network access without removing macOS/Linux write or home-read confinement. Linux additionally bounds descendants with a PID namespace. On macOS, children inherit Seatbelt and ordinary process groups are stopped, but a deliberately detached child can outlive the request; every result reports that gap. macOS denies common
`/private/tmp/com.apple.launchd*` pathname sockets while permitting runtime-required
Mach lookup and the exact mDNSResponder pathname socket required for DNS, and retains
shared-temporary-directory Unix IPC for compatibility;
Linux hides common `/run` endpoints, but its host network namespace may expose
abstract sockets and pathname sockets outside `/run`. The install opt-in remains
a narrow, host-performed operation. Neither code-exec switch controls skill scripts — use
`TS_SKILLS_ALLOW_NETWORK` / `--skills-allow-network` for those. Windows cannot
provide the filesystem sandbox and therefore still needs
`--code-exec-unconfined` on either host.
`--code-exec-languages` is the one flag that went with the old program-shaped
tools: it is refused by name at startup and has no replacement to point at,
because a shell reaches every interpreter on PATH, so an operator with an old
script gets that error instead of watching a setting be ignored.

#### Sub-agents (server)

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Model-selected delegation on the chat endpoints (tool-capable families) | ON for the Web UI's `/api/chat`; on API requests only with `"multi_agent": true` | `TS_NO_MULTI_AGENT` (any non-empty value other than `0`) disables it | `--no-multi-agent`; per request, `"multi_agent": false` / `true` |
| Delegation limits: concurrent / total children, depth, rounds per child, shared generations, child timeout, report size | `3` / `8`, `2`, `8`, `48`, `180` s, `8000` chars | — | `--agents-max-concurrent`, `--agents-max-count`, `--agents-max-depth`, `--agents-max-rounds`, `--agents-max-generations`, `--agents-timeout`, `--agents-max-result-chars` |
| Mutable tools for `worker` children | **OFF** (every child read-only) | — | `--agents-allow-worker-tools` |

The CLI has no sub-agents. See the sub-agent options under
[Web Application](#web-application) and [Multiple agents](docs/multi_agent.md).

#### Sampling defaults (server-only)

These fill in fields the request body omits. CLI flags win over env vars, and
anything set through either outranks the request body unless the server runs
with `--sampling-precedence request` (see [Web Application](#web-application)).

| Sampling field | Env var | CLI equivalent |
|---|---|---|
| `temperature` | `TENSORSHARP_TEMPERATURE` | `--temperature` |
| `top_k` | `TENSORSHARP_TOP_K` | `--top-k` |
| `top_p` | `TENSORSHARP_TOP_P` | `--top-p` |
| `min_p` | `TENSORSHARP_MIN_P` | `--min-p` |
| `repeat_penalty` | `TENSORSHARP_REPEAT_PENALTY` | `--repeat-penalty` |
| `repeat_last_n` | `TENSORSHARP_REPEAT_LAST_N` | `--repeat-last-n` (same spelling on the CLI) |
| `presence_penalty` | `TENSORSHARP_PRESENCE_PENALTY` | `--presence-penalty` |
| `frequency_penalty` | `TENSORSHARP_FREQUENCY_PENALTY` | `--frequency-penalty` |
| `seed` | `TENSORSHARP_SEED` | `--seed` |
| max tokens | `MAX_TOKENS` | `--max-tokens` |
| stop sequences | — (CLI / per-request only) | `--stop` (repeatable) |
| sampling precedence | `TENSORSHARP_SAMPLING_PRECEDENCE` | `--sampling-precedence` |

#### Hosting & uploads (server-only)

| Feature | Default | Env vars |
|---|---|---|
| ASP.NET Core listener | `http://0.0.0.0:5000` | `--port` / `--host` / `--urls`, then `PORT` / `HOST`, then `ASPNETCORE_URLS` |
| Bundled Web UI | ON | `TS_NO_WEBUI` (any value other than `0` turns it off; `--no-webui`) |
| Upload per-file cap / directory quota / file lifetime | `500` MB / off / off | `TS_UPLOAD_MAX_MB`, `TS_UPLOAD_QUOTA_MB`, `TS_UPLOAD_TTL_HOURS` (`--upload-max-mb`, `--upload-quota-mb`, `--upload-ttl-hours`) |
| Upload directory | `<binDir>/uploads` | `TENSORSHARP_UPLOAD_DIR` |
| Persisted shared-prefix checkpoints | ON, `<binDir>/prefix-cache/<model>/` | `TENSORSHARP_PREFIX_CACHE_DIR` moves the root; `--no-prefix-cache` turns caching off |
| Jev endpoint limits (`POST /v1/systemone`) | 8 MiB body, 64-token canvas, 32 admitted requests | `TS_JEV_MAX_BODY_MB`, `TS_JEV_MAX_CANVAS`, `TS_JEV_MAX_PENDING` |
| Text-LoRA adapter directory (startup load + `POST /v1/loras`, at most 32 adapters) | unset: no adapters, `POST /v1/loras` answers 403 | `TS_LORAS_DIR` (`--loras-dir`, which wins) |
| Text and born-digital PDF uploads | Full extracted content; the final rendered prompt must fit the loaded model context | — |
| Video-frame extraction | 1 fps (time-based, no cap). An OpenAI `video_url` part on a model that takes sampled frames (e.g. DeepSeek V4.1, Qwen 3.8 Flash Next, [Muse-Glimmer 1.5](docs/models/muse-glimmer.md#muse-glimmer-15)) may set its own `fps` / `max_frames` and caps at 16 frames when `VIDEO_MAX_FRAMES` is unset; Qwen 3.8 merges the sampled frames in pairs with Qwen-VL temporal coordinates (see [its card](docs/models/qwen38-flash-next.md#video-input)). LFM3-Omni reads the clip itself (`--video`, `video_url`, the Web UI's `videoFilePaths`): 2 fps with its soundtrack, whatever these settings say (see [its card](docs/models/lfm3.md#media-input)) | `VIDEO_SAMPLE_FPS`, `VIDEO_MAX_FRAMES` |
| DiffusionGemma Web UI denoising | 48 steps, max batch 2 | `DIFFUSION_STEPS`, `DIFFUSION_MAX_BATCH` |

#### Logging (server + CLI)

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Console + file log minimum level | `Information` | `TENSORSHARP_LOG_LEVEL` | `--log-level` (CLI only; the server has no `--log-*` flags) |
| File logger output directory | `<binDir>/logs` | `TENSORSHARP_LOG_DIR` | `--log-dir` (CLI only) |
| File logger enabled | ON | `TENSORSHARP_LOG_FILE=0` to disable | `--log-file 0\|1` (CLI only) |
| Console logger enabled | ON | — | `--log-console 0\|1` (CLI only) |

#### Telemetry (OpenTelemetry, server + CLI)

See [Telemetry (OpenTelemetry)](#telemetry-opentelemetry) for what each one does.

| Feature | Default | Env vars | CLI equivalent |
|---|---|---|---|
| Export traces, metrics and logs | **OFF** | Any of **`OTEL_EXPORTER_OTLP_ENDPOINT`**, **`OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT`**, **`APPLICATIONINSIGHTS_CONNECTION_STRING`**, **`TENSORSHARP_OTEL=1`**, or an `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` naming `otlp` / `console` | `--otel-endpoint <url>` (CLI and server; sets `OTEL_EXPORTER_OTLP_ENDPOINT`) |
| Force off | — | `OTEL_SDK_DISABLED=true` | — |
| OTLP protocol, headers, timeout | `grpc`, none, `10000` ms | `OTEL_EXPORTER_OTLP_PROTOCOL`, `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_EXPORTER_OTLP_TIMEOUT`; per signal `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_{HEADERS,PROTOCOL,TIMEOUT}` | — |
| Sinks of one signal | OTLP when an endpoint (or `TENSORSHARP_OTEL`) is set, plus Application Insights when its connection string is | `OTEL_{TRACES,METRICS,LOGS}_EXPORTER=otlp,console,none` | — |
| Service name and resource attributes | `tensorsharp-server` / `tensorsharp-cli`; `service.instance.id` = `<machine>:<pid>` | `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES` | — |
| Trace sampling | every trace | `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` (mapped onto the Application Insights sampler while it receives traces) | — |
| Application Insights with Entra ID | connection-string key | `TENSORSHARP_AZURE_MONITOR_AAD=1` | — |
| Lowest exported log level | the console / file level | `TENSORSHARP_OTEL_LOG_LEVEL`; on the server also `Logging__OpenTelemetry__LogLevel__Default` | — |
| Prompts, output and other content in exported data | **OFF** (redacted) | **`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true`** | — |
| One span per engine step | OFF | **`TENSORSHARP_OTEL_TRACE_STEPS=1`** | — |

#### Native build (compile-time only)

These are read by `build-linux.sh` / `build-windows.ps1` / the auto-build during `dotnet build` for `TensorSharp.GGML.Native`, not at run time.

| Feature | Default | Env vars | Build-script flag |
|---|---|---|---|
| Enable GGML CUDA in the native build | auto-detected from toolchain | `TENSORSHARP_GGML_NATIVE_ENABLE_CUDA=ON` | `--cuda` / `--no-cuda` |
| Enable GGML Vulkan in the native build | auto-detected from the installed Vulkan runtime; a portable toolchain (headers, glslc, SPIRV-Headers) is downloaded when no Vulkan SDK / dev packages are installed | `TENSORSHARP_GGML_NATIVE_ENABLE_VULKAN=ON/OFF` | `--vulkan` / `--no-vulkan` |
| Narrow `CMAKE_CUDA_ARCHITECTURES` list | auto-detected from visible GPU | `TENSORSHARP_GGML_NATIVE_CUDA_ARCHITECTURES` | `--cuda-arch='86-real;89-real'` |
| Native build parallelism cap | all CPUs, bounded by RAM (~3 GB per `nvcc` job) | `TENSORSHARP_GGML_NATIVE_BUILD_PARALLEL_LEVEL` | — |
| Compile ggml-cpu for a baseline CPU (AVX2 on x64) instead of the build machine's, for a library that runs on other machines | off (the build machine's CPU) | `TENSORSHARP_GGML_NATIVE_PORTABLE_CPU=ON` | `--portable-cpu` (Windows, Linux) |
| Native build CMake generator (Windows) | Ninja when available, else `Visual Studio NN` | `CMAKE_GENERATOR` | `-G <generator>` |
| Visual Studio installation used by the native build (Windows) | auto-detected, including installs flagged incomplete | `TENSORSHARP_VS_INSTALL_DIR` | — |

## Exit codes (CLI + Server)

`TensorSharp.Cli` and `TensorSharp.Server.Host` leave with the same documented codes, so
a script or supervisor can tell "fix the command line" from "this model does not
load here" from "this is a bug":

| Code | Meaning | What stderr shows |
|---|---|---|
| `0` | Success: the run finished, `--help` / `--list-skills` printed, or the server shut down cleanly. | — |
| `1` | Configuration error: a removed flag, an unknown flag on the server (the CLI ignores flags it does not know), a bad value, a switch given a value (`--think=on`) or a value option with nothing after it, an unreadable `--config` file. On the CLI also a prompt that leaves no room for a reply in the model's context window (`MAX_CONTEXT`), including one an Agent Skills round grew past it; a reply that merely runs into the window ends there instead, as a length stop. | `Configuration error: <what is wrong>` |
| `2` | Model load refused; on the CLI also a one-shot request the loaded model refused before running it (an image whose phases need more device memory than the device has free). | Exactly one line, the last one: `error: model load refused: <reason>`, or `error: request refused: <reason>` for a request. On `ggml_cuda`, ggml's own device list (`ggml_cuda_init: found N CUDA devices ...`, `ggml_cuda_init: driver X, runtime Y`, one `Device N:` line a GPU) may come before it |
| `130` | CLI only: Ctrl+C stopped the run's one picture or clip at its next phase, denoising step or VAE tile row, and nothing was saved. A second Ctrl+C ends the process at once, as Ctrl+C does elsewhere. | `Cancelled after <seconds>s; nothing was saved.` |
| anything else | Not a refusal: a bug or a crash. An unhandled .NET exception prints its stack trace and, on Linux and macOS, exits `134` (SIGABRT); a process the OS killed reports its signal (`137` for an out-of-memory kill). | The stack trace. Report it. |

**What counts as a refused load** (code `2`) is a decision the loader made on
purpose, with a reason you can act on: not enough VRAM for the requested context
or `--n-cpu-moe` (the message names the number that fits), quantized weights that
do not fit the one device `--backend cuda` keeps a model on (the message gives both
sizes and names `--backend ggml_cuda` with `--layer-split` / `--tp`), a `--tp` layout the
devices cannot hold, a KV cache dtype the architecture does not support (for
example `KV_CACHE_DTYPE=q8_0` on DeepSeek V4.1), a backend the model or this
machine does not support, a `qwen_image` GGUF that is not a Qwen-Image-2.1
diffusion transformer, a missing, truncated or non-GGUF model file, missing or
invalid DeepSeek V4.1 Engram metadata, an `--mmproj` directory that holds no projector
for the model's family, a distributed `--tp-node-id` / `--tp-peers`
group on an architecture with no multi-GPU path (DiffusionGemma, Wan, MiniMax-H3), or
an explicit `--draft-model` that cannot be activated (a Muse-Glimmer DFlash / DFlash2 drafter under
`--tp N` > 1 on the server, for example). The native loaders' own diagnostic lines (`[dsv4] ...`,
`[glm] ...`) may still appear above the error line; the error line repeats the
reason so it is readable on its own. Anything else that fails during a load — a
`NullReferenceException`, a CUDA error, an out-of-memory abort — is not a refusal
and keeps its stack trace. One exception: the GLM native
whole-model loader reports every load it abandons as a refusal, including a
weight or cache allocation that failed on a device, with its `[glm]`
line as the reason.

**A refused request** (code `2`, CLI only) is a request the loaded model declined before running any of it, with the sizes in the reason: an image whose most demanding phase needs more device memory than the device has free even with every other component released (MiniMax-H3-Image at 4096x4096 with the Q5_K_M DiT on a 20 GB card, any size with Q8_0 there). So is a text request whose K/V slot, or a step of it, the device has no memory for even with every finished conversation's memory given back and no other request running: the reason names the bytes it needs and the bytes free (`gemma4: chat-1 needs a slot of 126,720 cells, 2,775 MiB of device memory, and the device has 512 MiB free of 23,987, ...`), and a shorter prompt or a smaller `max_tokens` fits. On a running server the same refusal answers `507` with the reason in the route's error shape (`{ "error": "<reason>" }`; `{ "error": { "message", "type" } }` on `/v1`), or as the error frame of a stream that had started, and the model stays loaded for the next request. While other requests run, a request short of device memory waits for them instead. An allocation that fails inside a ggml-cuda kernel still ends the process (`134`).

Before exiting with `2` the server releases what the refused load left behind
(the model service and the ggml backend) and never opens its port. A refusal's
stack trace is noise by design, so it is only logged at Debug:
`TENSORSHARP_LOG_LEVEL=Debug` (both hosts) or `--log-level debug` (CLI) shows it.

A load that a running server is asked for does not exit the process.
`POST /api/models/load` answers `500` with
`{ "ok": false, "error": "<reason>", "refused": true, "loadedModel": "<file>" }`;
the model that was loaded before is restored and named in `loadedModel`, which is
`null` when none could be. An OpenAI or Ollama request that has to reload the
hosted model reports the same reason in that protocol's error shape, and the
server keeps serving.

## Server Logging

The server emits one structured Information-level entry at the start and end of
every chat / generate turn, so a single grep over the log file provides a compact
request-response audit trail without replaying any traffic.

| Event id | Emitted on | Carries |
|---|---|---|
| `ChatStarted` (1500) | `chat.start`, `generate.start`, plus per-protocol request banners | sampling config, message + attachment counts, `userInput=` (bounded latest-user preview), and `fullInput=` (JSON array of every message with attachment paths, original character counts, and bodies capped at 512 characters). Inlined uploaded documents are replaced by an omission marker while retaining the user's trailing instruction. `/api/generate` likewise logs a bounded prompt preview. |
| `ChatCompleted` (1502) | `chat.complete`, `generate.complete` | token counts, KV cache reuse (`kvReused`, `kvReusePercent`), TTFT, elapsed, throughput, finish reason, full raw assistant output (reasoning + result) |
| `ChatAborted` (1503) | client disconnected mid-stream | partial output, KV reuse fraction at the time of abort |
| `KvCacheReusePlan` (1510) | per-prefix-reuse decision | `Debug`-level fine-grained breakdown (exact match / partial / full reset) |
| `HttpRequestStarted/Completed` (1100/1101) | every HTTP request | method, path, remote IP, status, duration; `/api/queue/status` is demoted to `Debug` so high-frequency UI polling does not drown out the per-turn entries |

The raw assistant output captures `<think>...</think>`, `<|channel|>analysis`,
and any other inline framing the model emits, so the completion entry contains
both reasoning and the user-visible result. Input bodies are deliberately bounded:
losslessly uploaded documents are not duplicated into logs, avoiding large memory/I/O
spikes and accidental document disclosure. The upload manifest and `contentChars`
retain useful audit metadata; capture requests separately when byte-for-byte replay is
required. A video's sampled frames are counted rather than listed: the manifest names the
video file (`"mediaType":"video"`) and gives one `"mediaType":"video_frames"` entry per folder
the frames were written to, with their `count`, and `fullInput` gives `videoFrames` and
`videos` for the message. Set `TENSORSHARP_LOG_LEVEL=Warning` to suppress per-turn Information logs.

Sample `fullInput` payload (formatted for readability; it is emitted as a
single line in the actual log):

```json
[
  {"role":"system","content":"You are a helpful assistant.","contentChars":28},
  {"role":"user","content":"What is the tallest mountain?","contentChars":29},
  {"role":"assistant","content":"Mount Everest.","contentChars":14},
  {"role":"user","content":"How tall is it?","contentChars":15,"images":["/uploads/mountain.jpg"]}
]
```

The same per-turn KV cache reuse stats are surfaced through every API:

- **Web UI SSE** (`POST /api/chat`) - the `done` event carries `promptTokens`, `kvReusedTokens`, and `kvReusePercent`.
- **Ollama NDJSON** (`POST /api/generate`, `POST /api/chat/ollama`) - the final chunk and the non-streaming response carry `prompt_cache_hit_tokens` (int) and `prompt_cache_hit_ratio` (0..1).
- **OpenAI** (`POST /v1/chat/completions`) - the `usage` block carries `prompt_tokens_details.cached_tokens`, matching the OpenAI extension that existing SDKs already understand.

The Web UI footer line under each assistant message also surfaces the cache hit
inline (e.g. `187 tokens · 2.1s · 87.2 tok/s · KV 420/512 (82%)`).

## Telemetry (OpenTelemetry)

`TensorSharp.Server.Host` and `TensorSharp.Cli` can export traces, metrics and logs with
OpenTelemetry: over OTLP to any collector or dashboard (the Aspire dashboard, Jaeger, Grafana, an
OpenTelemetry Collector), directly to Azure Application Insights, or to both at once. It is off by
default. With nothing set, no OpenTelemetry SDK is started, and TensorSharp's own instrumentation
records nothing, because nothing listens to it. Ready-made backends and Application Insights queries
are in [`examples/opentelemetry/`](examples/opentelemetry/README.md).

### Turning it on

Telemetry turns on as soon as one of these is set:

| Setting | What it exports |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT=<url>`, or `--otel-endpoint <url>` | Traces, metrics and logs over OTLP to that endpoint |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT=<url>` | That one signal over OTLP, to its own endpoint |
| `APPLICATIONINSIGHTS_CONNECTION_STRING=<connection string>` | Every enabled signal also to Application Insights, from inside the process |
| `TENSORSHARP_OTEL=1` | All three signals over OTLP to the default endpoint: `http://localhost:4317` for `grpc`, `http://localhost:4318` for `http/protobuf` |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` naming `otlp` or `console` | That signal to the sinks it names |

`OTEL_SDK_DISABLED=true` keeps it off whatever else is set.

```bash
# Server: export to a collector or dashboard on this machine
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 \
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --backend ggml_cuda

# The same with the flag, which the CLI takes too
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf --otel-endpoint http://localhost:4317
dotnet TensorSharp.Cli/bin/TensorSharp.Cli.dll --model <model.gguf> --input prompt.txt --otel-endpoint http://localhost:4317
```

`--otel-endpoint <url>` (or `--otel-endpoint=<url>`) is the only telemetry flag, on both hosts. It
needs an absolute `http://` or `https://` URL, the last one given wins, and it sets
`OTEL_EXPORTER_OTLP_ENDPOINT`, replacing a value inherited from the environment. Every other
setting is an environment variable. A [configuration file](config/README.md#environment-defaults)
can carry both: the flag as its `"otel-endpoint"` key, and any variable in its `"environment"`
object, where a value already in the process environment wins over the file's:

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

Keep OTLP API keys and connection strings out of configuration files that are shared or checked in.

A value TensorSharp cannot use stops either host before it starts, with `Configuration error: ...`
and exit code `1`: an endpoint that is not an absolute `http://` or `https://` URL (or an
`--otel-endpoint` with no URL), or, while telemetry is on, an unknown `TENSORSHARP_OTEL_LOG_LEVEL`.
The protocol and the per-signal settings are checked only when a signal actually exports over OTLP;
then a protocol other than `grpc` or `http/protobuf`, or a per-signal timeout that is not a positive
number of milliseconds, is an error too. The `OTEL_*` variables are shared by every OpenTelemetry
program on the machine, so a value set for another one never stops TensorSharp when its telemetry is
off or goes to Application Insights only. An exporter name TensorSharp does not know, or a sampler the
Application Insights exporter cannot apply, is ignored and reported on a `Telemetry: <warning>` line.

### The startup line

Both hosts log one Information line that starts with `Telemetry: `, right after their logging line.
It names each signal's sinks, the destinations, the service name, whether content capture is on,
and the trace sampler:

```text
Telemetry: traces(otlp) metrics(otlp) logs(otlp) -> OTLP http://localhost:4317 (grpc); service tensorsharp-server; content capture off; sampler parentbased_always_on
Telemetry: traces(otlp,azuremonitor) metrics(otlp,azuremonitor) logs(otlp,azuremonitor) -> OTLP http://localhost:4317 (grpc), Azure Monitor; service tensorsharp-server; content capture off; sampler azuremonitor fixed_percentage(1)
Telemetry: off (no OTLP endpoint, APPLICATIONINSIGHTS_CONNECTION_STRING or TENSORSHARP_OTEL set)
```

It never shows OTLP headers or the connection string, and drops a `user:password@` part from the
endpoint. A signal's own OTLP endpoint or protocol is shown inside the parentheses, after the
general protocol: `OTLP http://localhost:4317 (grpc; metrics: http/protobuf)`, or
`OTLP http://collector:4317 (grpc; traces: http://tempo:4318/v1/traces http/protobuf)`.
`Azure Monitor (Entra ID)`, `content capture ON` and `engine step spans ON` show the opt-ins below.

### Settings

Switches accept `1`, `true`, `yes` or `on`.

| Variable | Effect |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OTLP endpoint for every signal. With `grpc` it is usually port 4317. With `http/protobuf` it is usually port 4318, and the SDK appends `/v1/traces`, `/v1/metrics` and `/v1/logs`. |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `grpc` (default) or `http/protobuf`. Any other value, `http/json` included, is a configuration error when a signal exports over OTLP, and is not read otherwise. |
| `OTEL_EXPORTER_OTLP_HEADERS` | `key=value,...` headers on every OTLP export, for example `x-otlp-api-key=<key>` for the Aspire dashboard. |
| `OTEL_EXPORTER_OTLP_TIMEOUT` | Export timeout in milliseconds, read by the SDK (default `10000`). |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT` | OTLP for that signal, sent to this URL exactly as given, so an `http/protobuf` URL includes its path (`http://collector:4318/v1/traces`). Signals without their own endpoint are unaffected: with no general endpoint and no `TENSORSHARP_OTEL`, they stay off. |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_HEADERS` | Replaces `OTEL_EXPORTER_OTLP_HEADERS` for that signal. Like the two below, it is read only while that signal exports over OTLP. |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_PROTOCOL` | `grpc` or `http/protobuf` for that signal; anything else is a configuration error. |
| `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_TIMEOUT` | Export timeout for that signal, a positive number of milliseconds; anything else is a configuration error. |
| `OTEL_{TRACES,METRICS,LOGS}_EXPORTER` | Comma-separated sinks for that signal besides Application Insights: `otlp`, `console` (standard output) or `none`. When set, it replaces the default choice: `otlp` sends to the configured endpoint (or the default one), and `none` turns the signal off for every sink, Application Insights included. When unset, the signal goes over OTLP if the general endpoint, its own endpoint or `TENSORSHARP_OTEL` is set. Unknown names are ignored with a warning. TensorSharp reads these itself; the .NET SDK does not. |
| `OTEL_SDK_DISABLED` | `true`: off, whatever else is set (`Telemetry: off (OTEL_SDK_DISABLED=true)`). |
| `OTEL_SERVICE_NAME` | Service name. Default: `tensorsharp-server`, or `tensorsharp-cli`. |
| `OTEL_RESOURCE_ATTRIBUTES` | `key=value,...` resource attributes. They win over TensorSharp's own: `service.version` (the TensorSharp version), `service.instance.id` (`<machine>:<pid>`), `host.name`, `process.pid`, and `tensorsharp.tp.node_id` / `tensorsharp.tp.degree` from the server's resolved placement (`--tp-node-id` / `--tp`, else `TENSORSHARP_TP_NODE_ID` / `TENSORSHARP_TP_DEGREE`). |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Trace sampling. Default `parentbased_always_on`: every trace, following the decision of a client's `traceparent`. Without Application Insights the SDK applies the standard values (`traceidratio` with `OTEL_TRACES_SAMPLER_ARG=0.1` keeps 10%). While Application Insights receives traces, the value is mapped onto its sampler; see [Application Insights](#application-insights). |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | Application Insights connection string. Every enabled signal also goes there, and on its own it turns all three on. |
| `TENSORSHARP_AZURE_MONITOR_AAD` | Switch: authenticate to Application Insights with Entra ID (`DefaultAzureCredential`) instead of the connection string's key. The connection string is still required; without it this does nothing. |
| `TENSORSHARP_OTEL` | Switch: turn telemetry on, with OTLP to the default endpoint, for a collector or dashboard on this machine. |
| `TENSORSHARP_OTEL_LOG_LEVEL` | Lowest level of exported logs: `Trace`, `Debug`, `Information`, `Warning`, `Error`, `Critical` or `None`. Default: the console and file level (`TENSORSHARP_LOG_LEVEL`, or `--log-level` on the CLI). It does not change the console or the file. `Microsoft.AspNetCore` categories stay at `Warning` in the export, as on the console. |
| `Logging__OpenTelemetry__LogLevel__Default` | Server only: the ASP.NET Core configuration key for the same level (also accepted in `appsettings.json`, and per category as `Logging__OpenTelemetry__LogLevel__<category>`). Set this or `TENSORSHARP_OTEL_LOG_LEVEL`, not both. |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | `true`: export content too (prompts, model output, tool arguments and results, commands, upload names and paths). Off by default; see [What stays private](#what-stays-private). |
| `TENSORSHARP_OTEL_TRACE_STEPS` | Switch: one `inference.step` span per engine step, for profiling a single run. Noisy; leave it off in production. |

The other standard variables the OpenTelemetry .NET SDK reads itself, such as
`OTEL_BSP_SCHEDULE_DELAY`, `OTEL_BLRP_SCHEDULE_DELAY` and `OTEL_METRIC_EXPORT_INTERVAL`, work as the
OpenTelemetry documentation describes. The exception is Application Insights, which receives metrics
every 60 seconds whatever `OTEL_METRIC_EXPORT_INTERVAL` says (its exporter fixes the interval). Either
way, the server and the CLI export the metrics once more as they stop, while the model is still
loaded, so a short run still reports its gauges. The server does this when it stops serving, with
the spans and logs collected so far, and waits for it at most 5 seconds in all; then it goes on
disposing the models while a slow or unreachable exporter finishes or times out in the background,
and the exporters flush once more when they are disposed. The CLI does it at the end of the run,
when a one-shot mode finishes or the interactive session exits, with the same 5-second limit; an
interactive reset (a new system prompt, a skill change) or a `/model` switch skips it, so the
prompt never waits on an export.

### What is traced

A chat request (`POST /v1/chat/completions`, `/v1/responses`, Ollama's `/api/chat/ollama`, or the
Web UI's `/api/chat`) is one trace:

```text
POST /v1/chat/completions      HTTP server span: tensorsharp.request_id, tensorsharp.protocol, gen_ai.response.id
└─ chat <model>                gen_ai.request.model, gen_ai.request.* sampling, gen_ai.usage.input_tokens /
   │                           output_tokens / cache_read.input_tokens, gen_ai.response.finish_reasons,
   │                           tensorsharp.ttft_ms, tensorsharp.backend, tensorsharp.outcome,
   │                           tensorsharp.prompt.uncached_tokens, tensorsharp.prefill.tokens_per_second,
   │                           tensorsharp.decode.tokens_per_second
   ├─ prompt.render            chat template and tokenization, until the request reaches the engine
   │  └─ prompt.media          images, video frames and audio through the encoder; tensorsharp.media.*
   ├─ inference.queue          waiting for the scheduler
   ├─ inference.prefill        until the first token; tensorsharp.compute.prefill_ms
   ├─ inference.decode         the rest; tensorsharp.compute.decode_ms
   │  ├─ inference.reasoning   a reply that reasoned: until its reasoning closed; gen_ai.usage.reasoning.output_tokens,
   │  │                        tensorsharp.reasoning.closed_by, tensorsharp.reasoning.token_limit
   │  └─ inference.answer      after the close; tensorsharp.answer.output_tokens
   └─ inference.speculation    beside decode while speculation is on: tensorsharp.speculative.*
```

- `<model>` is the model file name without its directory or extension. `tensorsharp.request_id` is
  the `X-TensorSharp-Request-Id` the server returns (its first 64 characters), so a quoted id finds
  its trace. `gen_ai.response.id` is on the server span of the OpenAI routes: `chatcmpl-...` always,
  and `resp_...` only for a `/v1/responses` request with `"store": false` (or with content capture
  on), because the id of a stored response is all it takes to read the whole response back. A client
  that sends a W3C `traceparent` header gets the request in its own trace.
- The `inference.*` spans are wall time. Under continuous batching that overlaps with other
  requests, so `tensorsharp.compute.prefill_ms` and `tensorsharp.compute.decode_ms` give this
  request's own share of engine time.
- `tensorsharp.prompt.uncached_tokens` is the prompt less what the prefix cache served.
  `tensorsharp.prefill.tokens_per_second` divides it by the time from the request's first
  admission to its first token, and `tensorsharp.decode.tokens_per_second` is the tokens after the
  first over the time after it: the speeds this request saw, so a query can split them by prompt
  size or by how many requests ran beside it. A rate whose interval is empty is left out.
- Every chat span has `tensorsharp.reasoning.requested` (thinking on or off). A reply that reasoned
  also has its reasoning tokens (`gen_ai.usage.reasoning.output_tokens`, the count the OpenAI usage
  reports), what closed the reasoning (`tensorsharp.reasoning.closed_by`), the budget's cap
  (`tensorsharp.reasoning.token_limit`), how long it ran (`tensorsharp.reasoning.duration_ms`) and the
  time from the request's start to the answer (`tensorsharp.time_to_answer_ms`). The reasoning is
  closed by one of:
  - `model`: the model closed it itself.
  - `budget`: the thinking budget (`TS_THINKING_BUDGET`) forced the close.
  - `stop`: a stop token drawn inside the reasoning became a close.
  - `repetition`: the repetition guard closed it.
  - `loop`: it was closed for repeating a templated line.
  - `unclosed`: the request ended with the reasoning still open.

  `inference.reasoning` and `inference.answer` divide `inference.decode` at the close. A family that
  reasons with thinking off (Nemotron-H Reasoning-128K, LFM3) has `requested=false` and its reasoning
  tokens. The `chat.complete` log line carries `reasoningTokens` and `reasoningClosedBy`, and with
  content capture on the reply's reasoning is a `reasoning` part of `gen_ai.output.messages`, apart
  from its text.
- A request that decoded speculatively (MTP/NextN, a DFlash drafter, n-gram) also has
  `inference.speculation`, over the same time as `inference.decode`. It carries the drafter
  (`tensorsharp.speculative.speculator`: `draft-head`, `block` or `ngram`) and its window
  (`.draft_window`); the drafted and accepted tokens (`.tokens.drafted`, `.tokens.accepted`,
  `.acceptance`); the verify, plain, rollback and parked steps (`.steps.*`); each phase's total
  (`.phase.draft_ms`, `.verify_ms`, `.commit_ms`, `.snapshot_ms`, `.rollback_ms`, `.catch_up_ms`,
  `.plain_ms`); and the cost governor's measurements (`.governor.plain_ms_per_token`,
  `.spec_ms_per_token`, `.wins`, `.losses`). The engine's "Speculative decoding stats" log line is
  written under this span, so it is in the request's trace. Its `tensorsharp.speculative.outcome`
  is `ran`.
- With speculation on, a request that decoded two tokens or more without speculating has an
  `inference.speculation` span too, with `tensorsharp.speculative.outcome=declined` and why in
  `tensorsharp.speculative.declined`: `unavailable` (the chosen algorithm cannot serve the model),
  `no_draft_head`, `no_trunk`, `refused_by_model`, `unprofitable`, `multi_sequence`,
  `paged_storage`, `pending_multimodal`, `fused_cache`, `adapter`, `prefix_reuse`,
  `cannot_seed`, `too_few_tokens`, or `unknown` when no step recorded one.
- Ollama's `/api/generate` is `text_completion <model>`. Embeddings (`/v1/embeddings`, `/api/embed`)
  are `embeddings <model>`, with `tensorsharp.embedding.inputs`.
- A prompt with images, video or audio has `prompt.media` under `prompt.render`: the wait for the
  media preparation lock (`tensorsharp.media.lock_wait_ms`, an engine step or another request's
  encode holding it), the encoder and the placement of its output. It carries what the history
  held (`tensorsharp.media.images`, `.video_frames`, `.videos`, `.audio`), what the prompt got
  (`tensorsharp.media.spans`, one for an image, a frame pair or a clip, and `tensorsharp.media.tokens`),
  and `tensorsharp.media.preparations` when an over-long prompt had its media prepared again.
  Only the chat pipeline records it, not the CLI or DiffusionGemma.
- DiffusionGemma's chat span has `prompt.render` and one `diffusion.denoise` span with a `preview`
  event per preview. A Jev request (`POST /v1/systemone`) is a `chat <model>` span.
- Skills and code-execution turns record one chat span per round (`tensorsharp.round`), one
  `execute_tool <tool>` span per tool call TensorSharp runs (`gen_ai.tool.name`,
  `gen_ai.tool.call.id`, `tensorsharp.outcome`), and a `codeexec.run` span under it when the tool
  runs a command (`tensorsharp.codeexec.shell`, `.sandbox`, `.exit_code`, `.timed_out`, `.output_bytes`).
- Loading a model is `model.load` (`tensorsharp.model.file`, `gen_ai.request.model`,
  `tensorsharp.backend`, `tensorsharp.model.architecture`, the tensor-parallel and layer-split
  degrees when above 1, the drafter when the model has one (`tensorsharp.model.draft_head`:
  `per_token` or `block`, and `tensorsharp.model.draft_file` for one attached from its own GGUF),
  and the outcome), the startup load included; unloading is `model.unload`.
- TensorSharp's own model calls carry `tensorsharp.internal=true` and `tensorsharp.origin`:
  `prefix-cache-warmup` for the startup warm-up, `warmup` for the CLI's `--warmup-runs` passes,
  `knowledge-rerank` and `knowledge-media-extract` for the knowledge library. Leave them out of
  client-facing dashboards.
- Qwen-Image-2.1 pictures, from the server or the CLI, are `generate_image <model>`. Each has
  `tensorsharp.image.mode` (`generate` or `edit`), the size and step count it was made with
  (`tensorsharp.image.width`, `.height`, `.steps`), `.cfg` when the request sets it, `.seed`,
  `.references` for an edit, and the outcome.
- `/health` and the Web UI's `/api/queue/status` polling get no spans and are left out of
  ASP.NET Core's `http.server.request.duration` metric. Outgoing `HttpClient` calls the process
  makes while telemetry runs are client spans.

Request, tool, model-load and media spans end with `tensorsharp.outcome`: `completed`; `cancelled`
(the client went away or the request was stopped, which is not an error); `refused` (turned down
before any work, with a short code in `error.type` such as `context_overflow`, `model_unloaded` or
`invalid_request`); or `failed` (span status Error, and `error.type` is the exception's full type
name, never its message). Two cases differ. A tool that runs and reports a failure to the model (a
non-zero exit, a file it could not read) ends `failed` with `error.type=tool_error` and no Error
status. A refused `model.load` (a missing or invalid file, not enough memory) sets span status
Error, because the model stays unloaded, and its `error.type` is the exception's full type name,
not a short code.

**Video.** A MiniMax-H3 or LTX 2.5 clip (`POST /v1/videos/generations`, `/api/video-generate`, a
Video Studio job, or the CLI) is a `generate_video <model>` span with one child per phase and, inside
a phase, one per stage:

```text
generate_video <model>         tensorsharp.video.mode / width / height / frames / fps / steps / seed / audio, tensorsharp.outcome
├─ video.queue                 the wait for the one-clip-at-a-time video lock (server)
├─ lora.apply                  when LoRA plug-ins are applied (server)
├─ reference-encode            LTX 2.5 reference images or videos, when given
├─ image-encode                LTX 2.5 image guides, when given
├─ text-encode                 MiniMax-H3 stages: text-encoder, prefault-wait, dit-load, image-encode, reference-encode
├─ denoise                     a "step" event per denoising step; LTX 2.5 stages: first-pass, upscale,
│                              refine-image-encode, refinement (single-pass when there is no second stage)
├─ vae-decode                  MiniMax-H3 stages: denoiser-release, vae-open, vae-decode
├─ audio-decode
└─ video.export                writing the MP4: tensorsharp.video.codec, tensorsharp.video.bytes
```

Phase spans carry `tensorsharp.video.phase`, stage spans also `tensorsharp.video.stage`, plus what
the model reports, such as `tensorsharp.video.cached` on `dit-load` and
`tensorsharp.video.prompt_cache_hit` on LTX 2.5's `text-encode`. `<model>` is the loaded file's
name, as for chat, on the server and in the CLI, where the clip is the root of its own trace and a
clip whose file could not be saved ends as `failed`. `tensorsharp.video.mode` is one of `t2v`, `i2v`, `fl2v`, `ref`,
`keyframes` or `other`. A clip the server refuses (wrong model, bad parameters, quota) is a short
`generate_video` span of its own with `tensorsharp.outcome=refused`. Other video models (Wan) get the
clip span and the phases they report.

**Video Studio.** A Studio job is a trace of its own, `studio.job generate` or `studio.job render`,
linked to the request that queued it; the link is saved in the job's `job.json`, so it survives a
restart. The span starts when the job was queued and has a `studio.queue` child, one
`studio.stage <stage>` child per Studio stage (`starting`, `model-identity`, `encoding`,
`importing`, `cancelling`, `rendering`, `validating`), and the generation's `generate_video` spans
inside it. It carries `tensorsharp.studio.job_id`, `.job_kind`, `.project_id` and the outcome. A job
that never ran (cancelled while queued, found at startup, or still queued at shutdown) gets a span
with no duration.

**Engine steps.** With `TENSORSHARP_OTEL_TRACE_STEPS=1`, every engine step is an `inference.step`
span of its own, linked to the chat spans of up to 32 of the sequences it ran, with
`tensorsharp.model.architecture`, `tensorsharp.engine.batch_size`, `tensorsharp.engine.step_kind`
(`prefill`, `decode` or `mixed`) and `tensorsharp.engine.scheduled_tokens`.

**The CLI** records the same chat spans (one trace per generation), `codeexec.run` and video clips,
each as a trace of its own. It has no HTTP span, no `model.load` and no `execute_tool` span. Before
it exits, after an unexpected error too, it flushes what is left, logs included; that can take a
few seconds when the collector is slow or unreachable. Set `TENSORSHARP_TP_NODE_ID` rather than
`--tp-node-id` for the CLI's resource to carry the node id.

**Logs.** Exported log records carry the trace and span ids and, during an HTTP request,
`tensorsharp.request_id` and `tensorsharp.protocol`; search by `tensorsharp.request_id`. Log scopes
are not exported: ASP.NET Core's scope holds the raw request path (an upload's file name, a code
artifact's run id, a stored response's id) and an id of its own under the same `RequestId` key, and
the trace and span ids lead to the spans that carry the model, backend and session. The console and
the log file keep their scopes. Lines the engine thread writes have no trace id and no request id;
`tensorsharp.engine_request_id` on the chat span joins them to their request.

### Metrics

The meters are `TensorSharp` and `TensorSharp.Studio`, plus .NET's `System.Runtime` and
`System.Net.Http` and, on the server, ASP.NET Core's. Metric attributes stay low-cardinality: ids,
prompts, sizes and counts are on spans only. The `gen_ai.*` names follow the OpenTelemetry GenAI
semantic conventions, which are still in development and may change.

| Metric | Type, unit | Attributes |
|---|---|---|
| `gen_ai.server.request.duration` | histogram, `s` | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `tensorsharp.backend`, `tensorsharp.protocol`, `tensorsharp.origin`, `tensorsharp.outcome`, `error.type` |
| `gen_ai.server.time_to_first_token` | histogram, `s` | the same, without `tensorsharp.outcome` and `error.type`; completed requests only |
| `gen_ai.server.time_per_output_token` | histogram, `s` | as time to first token; completed requests with at least two output tokens |
| `tensorsharp.tokens` | counter, `{token}` | as time to first token, plus `tensorsharp.token.type` (`input`, `output`) |
| `tensorsharp.tokens.cache_read` | counter, `{token}` | as time to first token. Prompt tokens served from the prefix cache, a subset of `input` |
| `tensorsharp.tokens.reasoning` | counter, `{token}` | as time to first token. Output tokens spent reasoning, a subset of `output` |
| `tensorsharp.reasoning.requests` | counter, `{request}` | as time to first token, plus `tensorsharp.reasoning.closed_by`. Requests that reasoned, by what closed the reasoning |
| `tensorsharp.reasoning.duration` | histogram, `s` | as `tensorsharp.reasoning.requests`. From the reasoning's first token to its close |
| `tensorsharp.engine.step.duration` | histogram, `s` | `tensorsharp.model.architecture`, `tensorsharp.engine.step_kind` |
| `tensorsharp.engine.batch.size` | histogram, `{sequence}` | `tensorsharp.model.architecture`, `tensorsharp.engine.step_kind` |
| `tensorsharp.engine.step.prefill_tokens` | histogram, `{token}` | `tensorsharp.model.architecture`, `tensorsharp.engine.step_kind`. Prompt tokens one step forwarded |
| `tensorsharp.engine.inter_token.duration` | histogram, `s` | `tensorsharp.model.architecture`, `tensorsharp.engine.step_kind` (of the step that emitted the token). Time between a sequence's consecutive output tokens |
| `tensorsharp.prefix_cache.lookups` | counter, `{lookup}` | `tensorsharp.model.architecture`, `tensorsharp.prefix_cache.outcome` (`full`, `partial`, `miss`), `tensorsharp.prefix_cache.source` |
| `tensorsharp.engine.step.phase.duration` | histogram, `s` | `tensorsharp.model.architecture`, `tensorsharp.engine.step.phase` (`sample`, `issue`, `draft`, `verify`), `tensorsharp.engine.rows`. Host time of each part of a batched decode step |
| `tensorsharp.speculative.accepted_length` | histogram, `{token}` | `tensorsharp.model.architecture`, `tensorsharp.speculative.speculator`, `tensorsharp.speculative.drafted`. Drafted tokens one verify window kept |
| `tensorsharp.slots` | gauge, `{slot}` | `tensorsharp.model.architecture`, `tensorsharp.slot.state` (`running`, `retained`) |
| `tensorsharp.slots.memory` / `.capacity` | gauge, `By` / `{token}` | `tensorsharp.model.architecture` |
| `tensorsharp.slots.grows`, `.grow_failures` | counter | `tensorsharp.model.architecture` |
| `tensorsharp.slots.reclaims` | counter, `{slot}` | `tensorsharp.model.architecture`, `tensorsharp.slot.reclaim_reason` (`new_slot`, `growth`) |
| `tensorsharp.slots.rewinds` | counter, `{rewind}` | `tensorsharp.model.architecture`, `tensorsharp.rewind.route` (`checkpoint`, `replay`, `reset`, `refused`) |
| `tensorsharp.slots.rewind.replayed_tokens` | counter, `{token}` | `tensorsharp.model.architecture` |
| `tensorsharp.cuda_graph.captures`, `.launches` | counter | `tensorsharp.model.architecture`, `tensorsharp.cuda_graph.kind` (`solo`, `batched`) |
| `tensorsharp.cuda_graph.capture_failures` | counter, `{failure}` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.forward.issue_time`, `.wait_time` | counter, `s` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.requests.running`, `.waiting` | gauge, `{request}` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.steps` | counter, `{step}` | `tensorsharp.model.architecture` |
| `tensorsharp.engine.forward.time` | counter, `s` | `tensorsharp.model.architecture` |
| `tensorsharp.kv_cache.blocks.used`, `.total` | gauge, `{block}` | `tensorsharp.model.architecture` |
| `tensorsharp.speculative.tokens.drafted`, `.accepted` | counter, `{token}` | `tensorsharp.model.architecture`, `tensorsharp.speculative.speculator` |
| `tensorsharp.speculative.requests` | counter, `{request}` | `tensorsharp.model.architecture`, `tensorsharp.speculative.outcome` (`ran`, `declined`), and `tensorsharp.speculative.speculator` (ran) or `tensorsharp.speculative.declined` (declined). Requests that finished while speculation was on |
| `tensorsharp.model.load.duration` | histogram, `s` | `gen_ai.request.model`, `tensorsharp.backend`, `tensorsharp.outcome`, `error.type` |
| `tensorsharp.tool.duration` | histogram, `s` | `gen_ai.tool.name`, `tensorsharp.outcome`, `error.type` |
| `tensorsharp.image.generation.duration` | histogram, `s` | `gen_ai.request.model`, `tensorsharp.image.mode`, `tensorsharp.backend`, `tensorsharp.outcome`, `error.type` |
| `tensorsharp.video.generation.duration` | histogram, `s` | `gen_ai.request.model`, `tensorsharp.backend`, `tensorsharp.video.mode`, `tensorsharp.video.audio`, `tensorsharp.outcome`, `error.type` |
| `tensorsharp.video.phase.duration` | histogram, `s` | `gen_ai.request.model`, `tensorsharp.backend`, `tensorsharp.video.phase` |
| `tensorsharp.video.denoise.step.duration` | histogram, `s` | `gen_ai.request.model`, `tensorsharp.backend`, `tensorsharp.video.stage` |
| `tensorsharp.video.dit.loads` | counter, `{load}` | `gen_ai.request.model`, `tensorsharp.backend`, `tensorsharp.video.cached` |
| `tensorsharp.media.generations.active` | gauge, `{generation}` | `tensorsharp.owner` |
| `tensorsharp.video.queue.waiting` | gauge, `{clip}` | `tensorsharp.owner` |
| `tensorsharp.gpu.memory.used`, `.total`, `.peak` | gauge, `By` | `tensorsharp.backend`, `tensorsharp.gpu.device` |
| `tensorsharp.studio.job.duration` | histogram, `s` | `tensorsharp.studio.job_kind`, `tensorsharp.outcome` (the job's final state) |
| `tensorsharp.studio.jobs.queued`, `.running` | gauge, `{job}` | none |

- The request duration includes queueing and is recorded once per generation, so a skills turn
  records one value per round. TensorSharp's own calls carry `tensorsharp.origin`; client traffic
  has none.
- The `gen_ai.server.*` histograms use the bucket boundaries the GenAI conventions recommend. Model
  load, image, video and Studio durations use boundaries from 0.5 s up to 2 hours (4 hours for
  Studio jobs).
- `tensorsharp.engine.steps` and `tensorsharp.engine.forward.time` keep counting across model swaps.
- A sequence's first token has no `tensorsharp.engine.inter_token.duration` value (its wait is the
  time to first token); a speculative step that emits several tokens records the step's time split
  between them. A mixed step that prefills other prompts stretches it for every sequence it runs,
  so its `mixed` values against its `decode` ones are what sharing steps with prompts costs.
- `tensorsharp.prefix_cache.lookups` counts each admission once. For a reuse, the source is where
  the prefix came from (`end_state`, `primary`, `pages`, `batched_end_state`); for a miss, the
  first reason the cache gave (`shared_prefix`, `rewind`, `breakpoints`, `live_cache`,
  `retained_state`, `pages`, `none` when nothing was cached).
- The `tensorsharp.slots.*`, `tensorsharp.cuda_graph.*` and `forward.issue_time` / `.wait_time`
  instruments come from models that keep sequence slots of their own and report them
  (`IServingTelemetrySource`), read at each collection from counters the model keeps; they start again
  when the model is reloaded. Issue time close to `tensorsharp.engine.forward.time` means the
  host, not the GPU, sets the pace. The only such model was the Qwen3.8-Flash-Next direct-CUDA
  engine, which has been removed, so no model in the tree reports them now.
- `tensorsharp.engine.rows` is the batch's rows in buckets (`1`, `2-4`, `5-8`, `9-16`, `17+`).
- `tensorsharp.engine.step.phase.duration` splits a batched decode step's host time: `sample` is the draws, `issue`
  queueing the step's GPU work (the whole forward where the step waits for itself), `draft` and `verify` the parts of
  a speculative step.
- `tensorsharp.speculative.accepted_length` records, per verify window, how many drafted tokens the target kept,
  with the window's drafted count as an attribute: the distribution behind the drafted and accepted totals.
- `tensorsharp.video.generation.duration` includes the wait for the video lock. A phase that fails
  or is cancelled has a span but no `tensorsharp.video.phase.duration` value.
- The GPU memory gauges report the latest snapshot, taken on the thread that is doing that
  backend's work, never on the metrics thread: the engine's worker takes one between steps (at most
  four a second) for the loaded model, and a video clip one at every phase and stage change. A
  backend appears once a model on it has taken one. MLX reports no total. Snapshots run only while
  metrics are exported; with telemetry or metrics off, no device query runs.

### What stays private

With content capture off, which is the default:

- Spans carry ids, model and file names (never directory paths), sizes, counts, timings and
  outcomes. A failure is recorded by its exception type, never its message. As a backstop,
  `gen_ai.input.messages`, `gen_ai.output.messages`, `tensorsharp.video.prompt` and
  `tensorsharp.image.prompt` are removed from every span before export.
- In exported log records, every value TensorSharp marks as content (prompts, chat messages, model
  output, uploaded file names, paths and URLs, tool arguments, commands, prompt token ids) reads
  `[redacted: N chars]`, and a record that had content is sent as its message template instead of
  the rendered line. The text of each marked value (4 characters or more) also becomes `[redacted]`
  in the record's other attributes and in its exception's message, so an error message that quotes
  a marked path does not export it either.
- Exception messages in exported logs are kept, with these replacements: a path under the server's
  upload directory (and, with `--code-exec`, its code-execution scratch and artifact directories)
  becomes `<uploads>` as a whole, file name included (up to the closing quote when it is quoted);
  `/uploads/<file>` URLs become `/uploads/{file}`; and the 32 hex digits of an upload storage name
  followed by an extension (`<32 hex>.mp4`, `video-<32 hex>.mp4`) become `{id}` anywhere in the
  message. An exception whose message changed is exported as
  `TensorSharp.Telemetry.ScrubbedException` (the type OTLP's `exception.type` and Application
  Insights' `exceptions.type` show), with a message that starts with the original exception's full
  type name, as in `System.IO.IOException: Could not find file '<uploads>'.`, and the original
  stack trace. Other exceptions are exported unchanged.
- Some URLs need no sign-in and are guarded only by an id in the path, so the path itself is
  content: an upload or generated file (`/uploads/<file>`), a code-execution run's files
  (`/api/code/artifacts/<run>/...`) and a stored Responses API response (`/v1/responses/<id>`). Their
  HTTP server spans have `/uploads/{file}`, `/api/code/artifacts/{run}[/{path}]` or
  `/v1/responses/{id}` in `url.path` and in the name, and the request log lines' path is redacted.
  For the same reason a stored response's id is not put on its span, and is redacted in the
  request's log line.
- The console and the log file are unchanged: they keep every path, id and scope.

`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true` exports all of it: unredacted logs, the
real request paths and response ids, `gen_ai.input.messages` and `gen_ai.output.messages` on chat spans (each message's role and parts
as JSON in the OpenTelemetry GenAI message shape, at most 64K characters, keeping the newest messages), `tensorsharp.video.prompt` on
clips, `tensorsharp.image.prompt` on pictures, `tensorsharp.tool.arguments` and `tensorsharp.tool.result`
on tool spans, and `tensorsharp.codeexec.command` on `codeexec.run`. Studio spans carry no prompt either way.
Turn it on only when every place the data goes (the collector and its backends, the Application
Insights resource and its retention, the exporter's local buffer) may hold your users' prompts.

### Application Insights

To send directly from TensorSharp, set the connection string from the resource's Overview page:

```bash
APPLICATIONINSIGHTS_CONNECTION_STRING="InstrumentationKey=...;IngestionEndpoint=https://..." \
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf
```

- **Entra ID.** `TENSORSHARP_AZURE_MONITOR_AAD=1` signs in with `DefaultAzureCredential` (`az login`
  locally, a managed identity in Azure). The identity needs the Monitoring Metrics Publisher role on
  the resource, and the connection string still names the resource.
- **Together with OTLP.** Set an OTLP endpoint as well, and every signal goes to both.
- **Sampling.** Every trace is kept by default, not the exporter's own 5 traces per second. The
  Application Insights sampler decides for the whole process, OTLP included, so
  `OTEL_TRACES_SAMPLER` is mapped onto it: unset, `always_on` or `parentbased_always_on` keep
  everything; `always_off` or `parentbased_always_off` keep nothing; `traceidratio`,
  `parentbased_traceidratio` or `microsoft.fixed_percentage` keep the fraction in
  `OTEL_TRACES_SAMPLER_ARG` (0 to 1, default 1); `microsoft.rate_limited` keeps
  `OTEL_TRACES_SAMPLER_ARG` traces per second (default 5). Any other sampler logs a warning and keeps
  everything. Metrics are never sampled. Below 100%, Application Insights also receives only the log
  records of the traces that were kept; records outside any trace are always sent.
- **Live Metrics** is not available: the per-signal exporters TensorSharp uses do not support it, so
  it is turned off.
- **Offline storage.** When the exporter cannot reach Application Insights, it keeps the telemetry on
  local disk and retries later. That is the exporter's default and TensorSharp leaves it alone: under
  `%LOCALAPPDATA%\Microsoft\AzureMonitor` on Windows, and under the temporary directory elsewhere.
  What a process could not deliver before it exited is uploaded by a later run; Application
  Insights refuses items older than 48 hours.
- **Tables.** HTTP server spans are rows in `requests`. TensorSharp's own spans are all internal, so
  they are rows in `dependencies` with type `InProc`. Log records go to `traces`, logged exceptions
  to `exceptions` and metrics to `customMetrics`. `service.name` is `cloud_RoleName` and
  `service.instance.id` is `cloud_RoleInstance`. Span attributes are in `customDimensions`, where
  numbers are stored as strings (use `todouble()`).
- **Percentiles.** Histograms arrive as count, sum, min and max, without buckets, so a metric gives
  averages only. Take percentiles from span durations, and time to first token from
  `tensorsharp.ttft_ms` on the chat span.
- **Through a collector.** [`collector-azuremonitor.yaml`](examples/opentelemetry/collector/collector-azuremonitor.yaml)
  forwards OTLP to Application Insights with the contrib `azure_monitor` exporter. Point TensorSharp
  at that collector, and do not also set the connection string on TensorSharp, or every item arrives
  twice.

[`queries.kql`](examples/opentelemetry/application-insights/queries.kql) has commented queries for
request and failure rates, time to first token, queue/prefill/decode time, token throughput, video
phases, Studio jobs, model loads and the logs of one request.

### Quick starts

[`examples/opentelemetry/README.md`](examples/opentelemetry/README.md) has each of these in full.

- **Aspire dashboard**: traces, metrics and structured logs in one browser page, with only Docker.
  Pick a random key (`openssl rand -hex 32`), then:

  ```bash
  docker run --rm -d --name aspire-dashboard -p 127.0.0.1:18888:18888 -p 127.0.0.1:4317:18889 -p 127.0.0.1:4318:18890 \
    -e Dashboard__Otlp__AuthMode=ApiKey -e Dashboard__Otlp__PrimaryApiKey=<key> mcr.microsoft.com/aspire/dashboard:13.6.2
  OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317 OTEL_EXPORTER_OTLP_HEADERS=x-otlp-api-key=<key> \
  dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --model ./models/model.gguf
  ```

  `docker logs aspire-dashboard` prints a login link; open it as
  `http://localhost:18888/login?t=<token>`. The dashboard forgets everything when it stops.
- **Jaeger, Prometheus and Grafana** behind an OpenTelemetry Collector:
  `cd examples/opentelemetry/collector && docker compose up -d`, then run TensorSharp with
  `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317`. Jaeger is at <http://localhost:16686> (search
  by the tag `tensorsharp.request_id=<id>`), Prometheus at <http://localhost:9090> and Grafana at
  <http://localhost:3000>.
- **Application Insights**: see [above](#application-insights).
- **End-to-end checks**: [`eng/telemetry/aspire-e2e.ps1`](eng/telemetry/aspire-e2e.ps1) starts an
  Aspire dashboard, runs the server with several telemetry settings, sends real requests and checks
  what arrived. [`eng/telemetry/appinsights-e2e.ps1`](eng/telemetry/appinsights-e2e.ps1) does the
  same against a real Application Insights resource: it reads the connection string with the Azure
  CLI, never writes it anywhere, and queries the resource until the rows arrive
  ([how to run them](eng/telemetry/README.md)). Both write their evidence to the git-ignored
  `docs/validation/`.

<a id="speech-output-lfm3-omni"></a>
## Speech output

The chat models that speak are LFM3-Omni and [Sophon-Realtime](#sophon-realtime) (4B-Flash and v2 29B). The routes and options
are the same; how the speech is made differs. All of them hold [live conversations](#live-conversations) too.

### LFM3-Omni

LFM3-Omni speaks when its mmproj is loaded (`--mmproj mmproj-LFM3-Omni-2B-*.gguf`: the `a.gen.*` depthformer
and LiquidCodec decoder). A spoken reply runs on the same continuous-batching engine as text: each 80 ms frame
is a decode step whose input is the previous frame's embedding row and whose output is the LM's final hidden
row (no LM head when no request of the step needs logits), so speech and text requests batch together.

| Surface | What it does |
|---|---|
| CLI `--tts` | Speak `--prompt` with the GGUF's `tts` template; write `--output` (WAV, 24 kHz mono 16-bit). A chat model that speaks synthesizes only with `--tts`. |
| CLI `--speech-out FILE` | Speak a single-prompt chat reply too; `--speech-mode interleaved` (default: 6 text tokens, then 12 frames, ...; the text is the transcript) or `audio`. |
| CLI `--speech-temperature T` | The speech codes' temperature (default the mmproj's, 0.4); text keeps `--temperature`. |
| CLI `--voice female\|male`, `--language CODE`, `--seed N` | The voice and language named in the system prompt (default language: the one the text is written in, see below); the speech sampler's seed. |
| `POST /v1/audio/speech` | `input`, `voice` (`female`/`male`; anything else, OpenAI's default `alloy` included, is a 400 listing the voices), `language` (default: the language `input` is written in), `response_format` `wav`/`pcm`/`pcm16`, `stream: true` (chunked; a WAV stream starts with an unknown-length header) or `stream_format: "audio"`/`"sse"`, `seed`, `temperature`, `max_frames`. `speed` other than 1 is a 400. |
| `POST /v1/chat/completions`, `POST /v1/responses` | `"modalities": ["text","audio"]` (interleaved: the text is the transcript; the conversational mode) or `["audio"]` (speech only, opened with `<|audio_start|>`: LFM3-Omni then reads the user's message aloud rather than answering, as in llama.cpp), with `"audio": {"voice": "female", "format": "wav"\|"pcm16"}` (TensorSharp also reads `language`, `seed`, `temperature` there). Non-streaming: `message.audio = {id, expires_at, data, transcript}`; streaming (pcm16 only): `delta.audio` `id`, then `transcript` and `data` pieces in order, then `expires_at`. Sending the reply back as `{"role":"assistant","audio":{"id":...}}` renders it as its transcript for an hour. On chat completions a spoken request may carry `tools`, reasoning (`think`), skills and knowledge: it is the text completion with its content spoken (see *A spoken turn is a text turn* below); a reply with `tool_calls` carries them, and `message.audio` of its content if it has any. `response_format` with audio is a 400. Responses with audio still refuses `tools`, reasoning, skills and knowledge (a 400). |
| `GET`, `POST /v1/audio/voices`, `DELETE /v1/audio/voices/{id}` | List the loaded model's voices, make one from a recording (`name`, `audio_sample`, `consent=true`; only with Sophon-Realtime loaded) or delete one that was made: see [below](#sophon-realtime). |
| `GET /v1/models` | A model that speaks lists `"audio_output"` among its `capabilities`, and its voices; one that can hold a live conversation lists `"realtime"` and `audio.realtime_route`. |
| `POST /api/chat` (the Web UI, TensorAgent) | `"speech": true` or `{"voice": ..., "language": ...}`: the request's turn as it runs without speech (reasoning, skills, tools, code execution, knowledge, sub-agents, every round, with the same frames), its answer spoken as it is written, the speech in `audio` frames (base64 PCM16 at `sampleRate`) between the others, and a `done` frame with `audioId`, `audioUrl` (the whole turn's WAV under `/uploads/`) and `audioSeconds`. `GET /api/models` reports `speechOutput: {available, voices, reason, cloning}`; the pages show a **Speak replies** switch only when it is available, play the reply as it arrives, and keep a player and a download. See [API_EXAMPLES.md → Spoken replies](TensorSharp.Server.Host/API_EXAMPLES.md#spoken-replies-speech). |

**Languages.** LFM3-Omni's interleaved and audio modes speak English only; its TTS speaks all of ar, da, de, el,
en (en-us, en-gb), es, fi, fr, he, it, ja, ko, nl, pl, pt, sv, tr and zh. A spoken reply's language is the request's
`language` (`speech.language`, `audio.language`, `--language`), else the one the user's latest message is written in
(Chinese characters zh, kana ja, Hangul ko, Arabic, Hebrew, Greek; Latin letters: English). A web chat reply, and
every other reply but a plain English chat completion, is generated as an ordinary text reply and each sentence is
spoken by the TTS prompt as soon as it is complete, while the rest is still being generated (markdown, emoji and code
are not read aloud). Name `language` for a Latin-script language other than English (`fr`, `de`, `es`, ...) or for a
spoken question. TTS without a language speaks the language its text is written in, and reads the numerals of Chinese
text out (`2024年10月1日` as 二零二四年十月一日) and those of English text, with the signs between them, as words
(`42,925` as forty-two thousand nine hundred twenty-five, `37 × 43 = 1591` as thirty-seven times forty-three equals one
thousand five hundred ninety-one).

**A spoken turn is a text turn.** On `/api/chat` and `/v1/chat/completions` a spoken request runs what the same
request without speech runs: reasoning (`think`), named skills and the catalog the host discovers from, the client's
tools, the host's code tools (`--code-exec`: `shell`, `read_file`, `write_file`, `apply_patch`), knowledge, sub-agents,
and every round of the tool loop, with the same frames. The model's TTS prompt speaks the answer text of each round as
it is written, sentence by sentence, beside the generation on the same engine: the text before a tool call is spoken
when the call begins (so the speech goes on while the tool runs), reasoning, tool calls and tool results never. Not
read aloud: fenced code, table rows, emoji and markdown markers, a host's note in the answer (`_(...)_`), an inline
code span of 40 characters or more; a URL is said as its host (`docs.python.org`), a path of three or more parts as its
last name (`/Users/me/out/result.csv` as `result.csv`). The turn keeps one WAV and `audioId` covering everything it
spoke, and the next turn reuses its prefix as a text turn's (tool rounds included). If the speech fails the text turn
stands and a `notice` frame (`code` `speech_failed`) says so. On `/api/chat` every spoken turn, in every language, is
spoken from its text, so its prompt is the text turn's (no speech line in the system prompt) and switching **Speak
replies** on or off in a conversation keeps reusing the cached prefix. On `/v1/chat/completions` a request whose
text completion would be a plain English reply (no reasoning, no tool of the client's or the host's, no skill, no
knowledge) is still one driven generation that interleaves text and speech (its first audio in tens of
milliseconds); a request that asks for the host's skills, code tools or sub-agents has tools, so there it is spoken
from its text too.

Text replies of LFM3-Omni never sample the media placeholders, and a text-only reply never opens speech
(`<|audio_start|>`, `<|mixed_start|>` are banned), as the model card's `generate` does. A spoken assistant turn
sent back by its id (`audio.id` on `/v1/chat/completions`, `audioId` on `/api/chat`, kept for an hour) is spliced as
generation decoded it, and a spoken reply's end state is retained with each run of its frames keyed by its codes,
so the next spoken turn reuses the cached prompt through it. An unknown id renders as its transcript. See
[docs/models/lfm3.md](docs/models/lfm3.md#speech-output).

```bash
curl http://localhost:5000/v1/audio/speech -H "content-type: application/json" \
  -d '{"model":"LFM3-Omni-2B-Q4_K_M","input":"Hello there.","voice":"female","seed":1234}' -o hello.wav
curl http://localhost:5000/v1/chat/completions -H "content-type: application/json" \
  -d '{"model":"LFM3-Omni-2B-Q4_K_M","messages":[{"role":"user","content":"What is the capital of France?"}],
       "modalities":["text","audio"],"audio":{"voice":"female","format":"wav"}}'
```

### Sophon-Realtime

Sophon-Realtime-4B-Flash and v2 29B speak with a decoder of their own beside the text model (the *talker*), which reads the
reply's text while the model writes it. Load the encoder as the projector (`--mmproj ear.safetensors`); the talker, its
codec, the voices and v2's picture encoder are found beside it. The presets ([4B-Flash](config/sophon-realtime-4b-flash.json),
[v2 29B](config/sophon-realtime-v2-29b.json)) download them all. The routes and options above apply, with these differences:

- The 4B has the voices `chelsie` (the default) and `brand`, v2 has `chelsie`. Both are made for Chinese and English. The
  speech's temperature is 0.7 unless `--speech-temperature` or `temperature` says otherwise.
- On the server and in TensorAgent both also speak in [voices from recordings](docs/models/sophon-realtime-v2.md#voices-from-recordings):
  `POST /v1/audio/voices`, or **＋** beside the voices in the pages, makes a voice with a name from 3 to 12 seconds of speech. Use
  only your own voice, or one whose owner agreed.
- Every spoken reply is a text reply that is spoken as it is written, so `modalities` `["audio"]` gives a transcript
  as well, and `--speech-mode` changes nothing.
- A recording without words is the user's turn, which the model answers: in the CLI without `--input` (`--audio question.wav`), and in
  the Web UI and TensorAgent.
- Chats in the Web UI, TensorAgent and the CLI give the 4B its project's system prompt in place of their skills and tools,
  unless the chat asks for some ([why](docs/models/sophon-realtime.md#run-it)). v2 has them, as other models do.
- In a live conversation v2 thinks while it speaks. Everywhere else it thinks when the request asks for it, and then before it speaks.
- v2 also sees pictures, as other models with a vision encoder do; `--image photo.jpg --audio question.wav` asks a spoken question
  about one. In a live conversation it writes down what the user said, for a client that asks.

Files, quality and speed: [Sophon-Realtime-4B-Flash](docs/models/sophon-realtime.md), [Sophon-Realtime v2 29B](docs/models/sophon-realtime-v2.md).

### Live conversations

`TensorSharp.Server.Host` holds spoken conversations on the WebSocket `/v1/realtime`, OpenAI's Realtime protocol: the
client streams the microphone, and the server finds the user's turns, answers them aloud and stops when the user talks
over it. It needs no option, only a model that hears speech, loaded with its encoder (Gemma 4 too, which answers in text):

```bash
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-4b-flash.json   # Chinese, English
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/sophon-realtime-v2-29b-q4.json  # the same; it thinks while it speaks and sees pictures
dotnet TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll --config config/lfm3-omni-2b.json --backend ggml_cuda
```

OpenAI's SDKs and Microsoft.Extensions.AI's `IRealtimeClient` connect to `ws://localhost:5000/v1/realtime` (their
endpoint is `http://localhost:5000/v1`). Programs in C# and Python, the session's fields and the differences from
OpenAI's service: [API_EXAMPLES.md → Live conversations](TensorSharp.Server.Host/API_EXAMPLES.md#live-conversations-v1realtime).

## HTTP APIs

`TensorSharp.Server.Host` exposes four API styles — Ollama-compatible, OpenAI-compatible, Anthropic-compatible (Messages API), and the Web UI's own SSE routes — plus the Jev typed-decision endpoint `POST /v1/systemone` for DiffusionGemma. See [API_EXAMPLES.md](TensorSharp.Server.Host/API_EXAMPLES.md) for full documentation with curl and Python examples.

On TensorSharp.Server.Host, image and video models use dedicated media routes. Qwen-Image-2.1 and MiniMax-H3-Image answer `POST /api/image-generate` (text to image) and `POST /api/image-edit` (prompt, reference images and an optional mask), each with a `/stream` SSE variant that reports denoising progress, and the OpenAI-shaped `POST /v1/images/generations` and `POST /v1/images/edits`. Video models use the routes described in [Video generation with audio (MiniMax-H3)](#video-generation-with-audio-minimax-h3). TensorAgent's own host routes media requests through its `/api/chat` turn manager to share the composer and saved conversations with text turns.

**Ollama-compatible API:**

```bash
# List models
curl http://localhost:5000/api/tags

# Generate text
curl -X POST http://localhost:5000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "prompt": "Hello!", "stream": false}'

# Chat
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Hi"}], "stream": false}'

# Chat with thinking mode
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Solve 17*23"}], "think": true, "stream": false}'

# Chat with tool calling
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "What is the weather?"}], "tools": [{"function": {"name": "get_weather", "description": "Get current weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"]}}}], "stream": false}'

# Chat with Agent Skills. "skills" is accepted on every chat surface
# (/v1/chat/completions, /v1/responses, Ollama /api/chat/ollama and the Web UI's
# /api/chat). On a server started with --no-skills the OpenAI, Responses and Ollama
# routes answer such a request with 400, while the Web UI's /api/chat ignores the
# field. Optional "skills_discovery": false restricts the request to exactly the
# skills it names. A request on these API routes that sends neither "skills" nor
# "skills_discovery": true gets no skills or code tools. Sub-agents and MCP
# tools are separate opt-ins via "multi_agent": true and a nonempty "mcp_servers" list.
# The model's skills_read calls are answered inside the server, so the response is
# an ordinary completion rather than a tool call the client has to service.
curl -X POST http://localhost:5000/api/chat/ollama \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Pull the totals table out of this statement."}], "skills": ["pdf"], "skills_discovery": false, "stream": false}'

# List the registered skills; GET /v1/skills/{name} adds the SKILL.md body as
# "instructions". /api/skills additionally reports load errors and whether
# uploads are accepted; POST /api/skills installs a .zip and DELETE removes one.
curl http://localhost:5000/v1/skills
```

**OpenAI-compatible API:**

```bash
# Chat completions
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 50}'

# The hosted model: GET /v1/models lists it (OpenAI shape, or Anthropic's when the
# request carries an anthropic-version header); GET /v1/models/{id} returns it or a 404.
curl http://localhost:5000/v1/models/gemma-4-E4B-it-Q8_0

# Ask for sub-agent delegation on one request: an API request gets the delegation
# tools (like every host tool) only when it asks. "multi_agent": true cannot turn
# it on where the server was started with --no-multi-agent.
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "messages": [{"role": "user", "content": "Compare these two designs."}], "multi_agent": true}'

# Responses API. "input" is a string or an item array, "instructions" the system
# text, "max_output_tokens" the limit; the completed response is stored (unless
# "store": false) and GET /v1/responses/{id} returns it. Each request stands alone:
# previous_response_id is rejected with 400. "reasoning": {"effort": "high"} turns
# thinking on ("none" keeps it off), and the reasoning is a "reasoning" output item
# before the message. A tool loop sends the response's output items back in "input"
# followed by one {"type": "function_call_output", "call_id", "output"} per
# function_call; other non-message item types are skipped with a warning.
curl -X POST http://localhost:5000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma-4-E4B-it-Q8_0.gguf", "input": "Name three prime numbers.", "max_output_tokens": 128}'

# Text-LoRA adapters (server started with --loras-dir /srv/loras; nemotron_h,
# mistral3, hunyuan-dense, qwen3 and qwen35 only). POST loads a file from that directory, given
# relative to it (403 without --loras-dir); "lora" then picks it for one request.
curl -X POST http://localhost:5000/v1/loras \
  -H "Content-Type: application/json" \
  -d '{"name": "math-v2", "path": "math/math-v2.safetensors"}'
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "mistralai_Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf", "lora": "math-v2", "messages": [{"role": "user", "content": "Integrate x^2."}]}'

# Reasoning effort (GPT-OSS / Harmony). The model always reasons before it
# answers; reasoning_effort ("low" | "medium" | "high", default "medium",
# anything else is HTTP 400) sets the Harmony "Reasoning:" system line, which is
# the only lever over how long it reasons. An explicit "think": false with no
# reasoning_effort renders at "low". GLM-5.3-Flash also renders this field:
# "low" / "high" select Low / High; omitted or "medium" select Max. So does
# Mistral 5, which always reasons too: "low", "high" (omitted and "medium" are the
# same) and "xhigh", the level its model card calls max.
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-oss-20b-Q8_0.gguf", "messages": [{"role": "user", "content": "What is 17 + 25?"}], "reasoning_effort": "low", "max_tokens": 256}'

# Thinking on a hybrid model (Qwen 3.5 / 3.6 / 3.8, Gemma 4, ...). Thinking is off
# unless the request asks: "think": true, "chat_template_kwargs": {"enable_thinking": true},
# or a reasoning_effort other than "none" (what the OpenAI SDKs and
# Microsoft.Extensions.AI's ChatOptions.Reasoning send). "none" keeps it off, and an
# explicit think / enable_thinking decides when both are sent. The Qwen3.8-27B and
# Qwen3.8 Flash Next GGUF templates render the level too: "low" asks for brief
# thinking, "medium" adds nothing, and "high" or no level asks for careful thinking.
# The reasoning comes back as message.reasoning_content, or as delta.reasoning_content
# chunks when streaming; /v1/responses returns it as a "reasoning" output item. See
# "Chat Completions with reasoning (thinking)" in API_EXAMPLES.md.
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen3.8-9B-Q6_K", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "reasoning_effort": "high", "max_tokens": 4096}'

# Qwen4 accepts reasoning_effort "low", "medium", "high" and "xhigh"; the runtime
# renders "medium" as "high" for its published template. "off" and "none" keep
# thinking off unless an explicit think / enable_thinking switch overrides them.
# The field also works under reasoning.effort or chat_template_kwargs.reasoning_effort;
# the flat reasoning_effort field takes precedence.

# On /v1/chat/completions, "tool_choice": "required" asks for a client-declared
# function. To select one, use {"type":"function","function":{"name":"get_weather"}}.
# DeepSeek V4.1, MiniMax-M3, LFM3, Mistral 5 and models with the Qwen4 template
# enforce both choices with a grammar. Qwen 3.8 Flash Next shares Qwen4’s architecture but
# uses a different template and does not enforce them.

# Structured outputs (OpenAI response_format)
#
# Enforced by grammar-constrained decoding: the schema is compiled to a grammar
# and any token that would break it is removed from the distribution before
# sampling, so the response is structurally valid by construction rather than
# repaired afterwards. Supported keywords: type, enum, const, properties,
# required, additionalProperties, items, prefixItems, min/maxItems, anyOf, oneOf,
# allOf, $ref/$defs (including recursive), min/maxLength, pattern, the
# date/time/date-time/uuid formats, and integer minimum/maximum.
# Refused up front (a CFG cannot express them): not, if/then/else,
# dependentSchemas, dependentRequired, multipleOf, patternProperties.
#
# NOTE: the grammar guarantees what it emits is well-formed, but it cannot
# guarantee the document FITS in max_tokens. Because end-of-sequence stays
# masked until the JSON is complete, too small a budget truncates mid-object.
# Give structured requests enough headroom.
curl -X POST http://localhost:5000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-E4B-it-Q8_0.gguf",
    "messages": [{"role": "user", "content": "Extract the city and country from: Paris, France."}],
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

**OpenAI Python SDK:**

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

**Anthropic-compatible API (Messages):**

`POST /v1/messages` takes Anthropic's Messages request and answers with a `message` object, or with
Anthropic's event stream (`message_start`, `content_block_start` / `_delta` / `_stop`, `message_delta`,
`message_stop`, `ping`) when `"stream": true`. `POST /v1/messages/count_tokens` returns
`{"input_tokens": n}` for the same body, and `GET /v1/models` answers in Anthropic's shape when the request
carries an `anthropic-version` header (`GET /v1/models/{id}` likewise). Errors use Anthropic's envelope,
`{"type": "error", "error": {"type": "invalid_request_error" | "not_found_error" | ..., "message"}}`.
No API key is checked; the SDKs need some value, so pass any string.

```bash
curl http://localhost:5000/v1/messages \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model": "gemma-4-E4B-it-Q8_0", "max_tokens": 256,
       "system": "Be terse.",
       "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:5000", api_key="not-needed")
message = client.messages.create(
    model="gemma-4-E4B-it-Q8_0", max_tokens=1024,
    thinking={"type": "enabled", "budget_tokens": 512},   # off unless asked, as on Anthropic's API
    tools=[{"name": "get_weather", "description": "Current weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
    messages=[{"role": "user", "content": "What's the weather in Paris?"}])
for block in message.content:          # thinking, text and tool_use blocks
    print(block.type, block)
print(message.stop_reason, message.usage)  # end_turn | tool_use | max_tokens | stop_sequence
```

What maps to what:

- `model` must name the hosted model (its file name with or without `.gguf`), as on the OpenAI routes; any
  other name is a 404 `not_found_error`. The reply's `model` echoes the request. Clients that send their own
  model names (Claude Code, for one) must be pointed at the hosted id, e.g. `ANTHROPIC_MODEL` and
  `ANTHROPIC_DEFAULT_HAIKU_MODEL` set to it alongside `ANTHROPIC_BASE_URL=http://localhost:5000`.
- `system` (a string or text blocks), `messages` with `text`, `image` (base64 sources), `document` (plain
  text, or a base64 PDF whose text is extracted), `search_result`, `tool_use`, `tool_result` (string or
  blocks; `is_error` results read "Error: ...") and `thinking` blocks. `cache_control` marks are prompt-cache
  breakpoints. `redacted_thinking`, Anthropic server-tool blocks, and `url` / `file` sources are skipped
  with a warning in the server log.
- `tools`: custom tools (`name`, `description`, `input_schema`). Anthropic-defined tools (`web_search_…`,
  `bash_…`, `text_editor_…`, `computer_…`, ...) cannot run on a local model and are left out (logged).
  `tool_choice` `auto` / `any` / `tool` / `none` and `disable_parallel_tool_use` are honored the way the
  OpenAI route honors `tool_choice` and `parallel_tool_calls` (grammar-enforced on the families that compile
  a tool grammar).
- `thinking`: `{"type": "enabled", "budget_tokens": n}` or `{"type": "adaptive"}` turns reasoning on and
  `budget_tokens` caps it on the families whose reasoning the pipeline can budget; the reasoning comes back as a `thinking` block with a `signature` (a hash the
  server ignores when the block is sent back).
- `max_tokens`, `stop_sequences` (the matched string is returned in `stop_sequence`), `temperature`,
  `top_p`, `top_k`; TensorSharp's own sampling fields (`min_p`, `repeat_penalty`, `seed`, ...), `skills`,
  `multi_agent` and `lora` are read as on the OpenAI routes.
- `usage`: `input_tokens` is the prompt minus what came from the prefix cache, which is reported as
  `cache_read_input_tokens`; `cache_creation_input_tokens` is always 0.
- Not supported: a final assistant message used as a prefill (a 400; end with a user turn), the Batches,
  Files and Admin APIs, and structured `output_format`.

**Jev typed decisions (DiffusionGemma):**

```bash
# POST /v1/systemone answers typed questions -- boolean ("noul"), choice and score --
# about a text and/or image state with probabilities read from one denoising step,
# instead of generated text. It needs a hosted DiffusionGemma GGUF
# (config/jev-diffusiongemma-q4.json); "jev-latest" and "jev-preview" are aliases of
# the loaded model. Up to 8 images travel inline as base64 or data: URLs.
curl http://localhost:5000/v1/systemone \
  -H 'Content-Type: application/json' \
  --data-binary @docs/examples/jev-ticket.json
```

The body must be `application/json` (415 otherwise) and is capped at 8 MiB
(`TS_JEV_MAX_BODY_MB`; 413 above it). Malformed JSON answers 400, a request that
fails validation 422, an unknown model 404, a server without DiffusionGemma — or an
image request without its vision tower — 503, and a full queue (`TS_JEV_MAX_PENDING`,
default 32) 529 with `Retry-After: 1`. Inline images count against the upload limits:
an image over `--upload-max-mb` answers 413, one that would exceed
`--upload-quota-mb` 507. Request format, probability semantics and validation are in
the [Jev guide](docs/models/jev.md).

**Queue status:**

```bash
curl http://localhost:5000/api/queue/status
# {"busy":false,"processing":0,"pending_requests":0,"total_processed":42}
```
