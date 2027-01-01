# TensorSharp project status

**Current release:** [v2026.12.09](https://github.com/zhongkaifu/TensorSharp/releases/tag/v2026.12.09) ships CLI/server and Desktop packages with bundled .NET and native runtimes, including signed and notarized Mac assets, and separate NVIDIA DGX Spark (GB10) archives. ARM64 build and package checks are not a physical GB10 inference test. **Current source:** this branch builds with .NET 11; published packages reflect their specific tags. See the [documentation index](README.md).

## Changes on `main` since v2026.12.09

- **Mixture-of-experts decoding with `ggml_cuda`** is 9-16% faster for a single request. On an RTX PRO 4000 Blackwell (24 GB; prose and code prompts, 384 output tokens, no drafter) [Gemma 4 26B-A4B](models/gemma4.md) went from 161 to 177 tokens/s, [Qwen4-35B-A3B](models/qwen4.md) UD-IQ4_XS from 118 to 137 and [Nemotron 3.5 Lightning](models/nemotron.md) from 149 to 162. An A40 gained 6-10% on the same models. Routing, expert sums and recurrent states now run in ggml's fused kernels, which round differently in the last bits, so a long greedy answer can differ from an earlier build's (most often with Lightning: section 4.4 of its guide). On Blackwell part of the gain comes from letting a kernel start while the one before it finishes, as ggml does by default; without it the three models ran at 172, 132 and 158 tokens/s. A build does that only if its CUDA compiler was [checked for it](../eng/validation/README-qwen-native-scales.md#programmatic-dependent-launch-pdl): 13.0, 13.2 and 13.4, which builds the release packages, were.
- **[Tool-call arguments](../FEATURES.md#tool-calling--function-calling)** are typed by the tool's declared schema in every family's parser. Qwen4's `<parameter=recursive>` `True` now reaches the client as `true` instead of the string `"True"`, and a string parameter keeps digits as a string.
- **[Streamed tool calls](../TensorSharp.Server.Host/API_EXAMPLES.md#chat-completions-with-tool-calling)** open with the call's name as soon as the model has written it (Chat Completions `tool_calls` delta, Responses `function_call` item, Messages `tool_use` block); the complete typed arguments follow as one piece when the call closes. A tool-calling turn's first delta no longer waits for the whole call. A call cut off after its name keeps empty arguments and does not end the reply as a tool call. On every route, streamed or not, a call that was cut off or cannot be read is no longer returned with partial arguments (GLM, Harmony, Muse and Inkling 2 did), and the host's own tool loop no longer runs one.
- **[Using the computer](computer_use.md).** The MCP catalog has a server of TensorSharp's own, `computer`, with which the model uses the programs on a Mac or an X11 desktop: it reads their windows as text, clicks, types and takes screenshots. It is off by default. It was checked with GTK, Qt and Chromium programs on Ubuntu 24.04; on macOS only the parts that need no permission were run. A model that sees now gets the [pictures that MCP tools return](mcp.md#pictures); before, it got only a note about them.
- **[Changing MCP servers in the Web UI](mcp.md#who-may-change-servers)** now needs the link that the server prints in its terminal at each start. Before, any page or program on the server's machine could add a server, the agent's own browser included. Scripts that sent `X-TensorSharp-Mcp: 1` send the code of that link instead.
- **[Muse-Glimmer 1.5 30B](models/muse-glimmer.md)** accepts text, images and timed video frames. The [INT4 preset](../config/muse-glimmer-1.5-30b.json) includes the projector and DFlash 2 drafter. TensorAgent offers them separately in its 32 GB entry. See the [M5 Pro and RTX A5000 comparison](perf/muse-glimmer-1.5-comparison.md) for run conditions.
- **[DeepSeek V4.1 Flash 1214](models/deepseek41.md#run-the-1214-preset)** replaces the older DeepSeek entries in TensorAgent. The seven-shard UD-Q2_K_XL preset has [four-A40 CUDA coverage](https://github.com/zhongkaifu/TensorSharp/pull/494) and [single-A40 Vulkan text tests with host experts](https://github.com/zhongkaifu/TensorSharp/pull/497). The older 1017 benchmarks use different weights. [GLM-5.3-Flash](models/glm.md) now uses the shared decoder runtime across backends, including multi-node `ggml_cuda`.
- **[CLI and server defaults](../USAGE.md)** select `ggml_metal` on macOS and prefer `ggml_cuda` on Windows and Linux when both the build and device support it, falling back to `ggml_cpu`. For ordinary text generation, set `--max-tokens` to cap output. Otherwise the model can continue until it stops or fills the window. `--max-context` sets a hard window limit and overrides `MAX_CONTEXT`.
- **[Qwen4-35B-A3B](models/qwen4.md)** uses DFlash2 in the Metal preset. For embedded NextN MTP, use `--spec` with a GGUF that retains the head and no external drafter. The Qwen4 template now enforces required and named tool calls in Chat Completions and Messages. API clients choose when to request host tools. See [Agent Skills](agent_skills.md) and [delegation](multi_agent.md).

## Current direction

TensorSharp is a native .NET inference engine and agent runtime for GGUF models and supported Safetensors checkpoints. The current source includes CLI, server/Web UI, compatible HTTP APIs, AgentHost, and the TensorAgent application for iOS/iPadOS, with Mac and Windows desktop builds from the same project. AgentHost ships inside the CLI and server archives and as the `TensorSharp.AgentHost` NuGet package. The Release Binaries workflow also packages TensorAgent Desktop for Apple Silicon Mac (DMG/PKG/ZIP) and Windows x64 CPU/CUDA (MSI/ZIP); historical releases may lack Desktop assets, and iPhone/iPad still require source builds. See the [Desktop download, installation and first-chat guide](tensoragent_desktop.md). Packages and archives reflect their own tags, rather than every feature on the current branch. The [release notes](#release-notes-compatibility-and-recent-changes) separate current additions from older compatibility changes; configured packaging jobs do not establish that a particular release asset was published or tested.

### TensorAgent: chat, agents and media in one app

TensorAgent runs text and multimodal chat, code and skill workflows, personal knowledge retrieval, and model-specific image/video generation from the same conversation interface. Its searchable catalog groups entries by model family and filters them by the device memory budget. It includes Qwen-Image-2.1 and the explicitly declared eight-step Turbo variant for text-to-image and reference-image editing, with selectable LoRA plug-ins and a **Select area** editor that preserves pixels outside the selection, plus MiniMax-H3 (whose keyframes entry offers two Turbo speed plug-ins) and experimental LTX 2.5 Distilled for video with jointly generated soundtracks. LTX has a conservative 48 GB catalog tier, five base files totaling 43.08 GB and an optional gated Ingredients adapter; its default preview is 1024×1024×17 at 24 fps. Catalog availability is distinct from validation: existing Mac app media measurements do not establish coverage of every new catalog entry, and iOS and Windows media generation remain unverified.

The interface now supports English, Simplified and Traditional Chinese, Japanese, Korean, Spanish, French and German. Settings can follow the system language or select one explicitly; the model still answers according to the user's prompt. Text turns show saved token count, elapsed time, token rate and available KV reuse counters. **Enter** sends a prompt, **Shift+Enter** inserts a newline, and Enter used to finish IME composition does not submit it. During a text response, a new message can steer the active turn: the host cancels the current generation, retains its partial answer and accepted guidance, then resumes from that conversation. The standalone browser chat and interactive CLI also support steering; it does not undo tools that have already run. See [usage](../USAGE.md) for the interface-specific controls.

`dotnet build TensorSharp.slnx -c Release` also builds TensorAgent.Core, TensorAgent.Sharing and TensorAgent.Tests. On macOS and Windows it attempts the relevant MAUI app heads; missing workloads or staged native prerequisites produce explicit skip warnings. A skipped head is not a validated app build. See the [TensorAgent guide](../TensorAgent/README.md) and [development instructions](../DEVELOPMENT.md#building).

### Personal knowledge collections

`TensorSharp.Knowledge` is an embedded, single-writer local store that retains originals, extraction status, source locations and versioned references. TensorAgent's **Menu → Knowledge** supports collection creation and renaming, file and nested-folder uploads, saved-chat snapshots with available attachments and produced files, browsing, search, original previews/downloads, and reindexing. Importing a source does not select it for inference: explicitly choose **Use {collection} in this chat**. Saved chats restore their selection; new chats start unselected. Cited image/video sources can show thumbnails and video sample timestamps; **Retrieved sources** contains only evidence actually cited in the answer.

BM25 retrieval works without an embedding model. Optional GGUF embeddings add semantic search, and chat hosts can apply one bounded model relevance pass with retrieval-order fallback. Text, records, PDFs and Office files have format-specific extraction limits; compatible loaded media models derive descriptions or transcripts from images, audio and sampled video. These generated representations remain partial, and unsupported sources remain visibly metadata-only. PDF OCR uses Apple Vision on supported Apple hosts; TensorAgent core hosts on Windows/Linux can provision Poppler/Tesseract on first use. This does not add a Linux MAUI application head or establish Windows/device runtime coverage.

The standalone server opts in with `TS_KNOWLEDGE_DIRECTORY` and exposes `/api/knowledge`. Supported chat/Responses/Ollama requests select scope using `knowledgeCollections`; management search/read use `collectionIds`. Knowledge tools share that scope with subagents and can copy complete originals into their private workspaces for calculations. There is no automatic knowledge selection for the CLI and no multi-user permissions layer. See the [knowledge guide](knowledge-system.md) for extraction coverage, endpoints, citations and validation tools; configured workflows and unavailable model/device scenarios are not passing validation.

### Embedding models and serving

Current source supports BERT/XLM-R sentence encoders (Snowflake Arctic Embed L v2.0 and MiniLM) and **EmbeddingGemma 2** (`gemma-embedding2`). EmbeddingGemma 2 has an 8192-token window, normalized 768-dimensional output and renormalized 512/256/128-dimensional Matryoshka output. Its text/code path and optional `--mmproj` image/audio/sampled-video path run through `cpu`, `mlx`, `cuda`, `ggml_cpu`, `ggml_metal` and `ggml_cuda`; Vulkan is unavailable. `--embeddings` starts the dedicated OpenAI `/v1/embeddings` / Ollama `/api/embed` service; [`config/embeddinggemma2.json`](../config/embeddinggemma2.json) is the checksum-pinned native CPU text preset.

Independent full-model text and seven-case media checks are distinct from timing and retrieval quality. CPU text and GPU multimodal latency parity with llama.cpp remain unachieved; controlled CPU media timing passes do not turn failed cross-engine numerical comparisons into passes. The [embedding guide](embeddings.md) records current independent-oracle checks, codec differences, actual backend coverage and reproducible comparisons.

### Current media-generation models

**LTX 2.5 Distilled** uses the publisher's two-stage recipe: eight ancestral Euler steps at half output size, required x2 latent upscaling, then three full-size refinement steps, all at CFG 1. It supports text, first/last/timed image keyframes, and optional Ingredients IC-LoRA identity sheets (a separate single-pass reference recipe). Output is video with 48 kHz stereo audio. It runs on the diffusion runtime: each step is one graph program on the backend's tensor executor (CUDA and MLX, including the `ggml_cuda` / `ggml_metal` aliases, and the managed CPU executor). Vulkan, multi-GPU and reference video/audio are unsupported. The default convolutional video VAE has an optional diffusion-decoder alternative on CPU/MLX. See the [model card](models/ltx-2.5.md) for downloads, quality limits, application coverage and the corrected recipe; older single-pass timings do not benchmark today's default.

**MiniMax-H3** has distinct FL2VA (text/keyframes) and Ref2VA (reference-media) checkpoints, 32 kHz stereo audio, CFG 1 and a 20-step default. All six CPU/MLX/CUDA direct/native routes have component coverage; current corrected CPU whole-generation pairs remain pending. Latest four-GPU-route preservation checks use unchanged ggml `3612c0af93f2cfc8f048295300a61187723b12ae`. Two-round full-process before/after checks preserve decoded RGB/audio exactly, with 5.0% lower native Metal latency, 12.5% lower MLX latency and 19.0% lower equal-precision direct CUDA latency; the 1.3% native CUDA difference does not establish a meaningful gain. Loading/codecs and uncontrolled caches are included. BF16-weight CUDA projections now default to pedantic F32; an experimental batched-attention model path failed full-generation quality checks and was removed. See the [model card](models/minimax-h3.md) and [validation workflow](../eng/validation/README-minimax-h3.md) for independent numerical gates and benchmark limits.

### Bundled skills and community discovery

The shared bundle has 17 skill packs, including `find-skills`, `grill-me`, `grill-with-docs`, `tdd` and `handoff`. iOS admits 15 by static runtime checks, excluding the desktop `playwright` and `web-artifacts-builder` packs; admission is not physical-device validation. Native `skills_search`, `skills_inspect` and `skills_install` discover public skills.sh/GitHub packages without Node or subprocesses. Network permission and reachable `find-skills` are required; installation also needs the server/TensorAgent writable registry and an immutable revision inspected in the same request. CLI defaults allow search/inspection, with no writable install registry. Script and code permissions remain separate. The real-model marketplace sample passed three of four full tasks despite successful transport in all cases; broader marketplace, GUI, Windows and physical-iOS coverage is unestablished. See [Agent Skills](agent_skills.md).

### Newest architectures

These architecture families carry limits worth knowing before you plan around them. DeepSeek V4.1 Flash and Hunyuan Dense first shipped in the `v2026.09.01` tag, and Muse Spark and MiniMax-M3.1-Flash are newer than `v2026.10.11`; the cards track later changes.

- **Muse Spark (`muse-spark`)** — the 816B-A42B Unsloth release (the measured UD-IQ3_XXS
  is eight shards, 317 GiB; UD-Q3_K_XL is ten, 374 GiB), with image input through its own
  projector, thinking and ATEM tools. On `ggml_cuda` and `ggml_vulkan` a TensorSharp-owned
  native executor runs the whole model as one GGML graph per micro-batch across every GPU
  and the CPU, on unchanged upstream ggml. `--layer-split N` places the layers on up to 16
  GPUs and, with every expert stack on CUDA GPUs, pipelines one prompt's prefill across
  them; `TS_MUSE_SPARK_CPU_MOE=auto` places each expert stack where it leaves the fewest
  bytes on the host, and host experts sit in NUMA-local memory. `--tp N` on `ggml_cuda`
  runs the same executor with every layer split over N GPUs through upstream ggml's meta
  backend (the mechanism behind llama.cpp's `-sm tensor`); `TS_MUSE_SPARK_NATIVE=0`, and
  `--tp N` on `ggml_vulkan`, use the older per-op path. Concurrent requests share batched
  decode and prefill graphs; continued conversations and shared system prompts start from
  slot checkpoints. On ten A40s against llama.cpp's matching mode, layer split measured
  level decode (0.99x) and 2.07x / 1.63x prefill at 4K / 16K tokens, and `--tp 10`
  measured 1.40x decode and 3.88x prefill at 4K tokens, all on one machine without working
  P2P. Vulkan, CPU expert offload, speculation and contexts above 16K were not measured.
  See the [model card](models/muse-spark.md) and the
  [report](perf/muse-spark-vs-llama-cpp.md).
- **MiniMax-M3.1-Flash (`minimax-m3`)** — the 428B-A23B release with MiniMax Sparse
  Attention on every layer; Unsloth's UD-Q4_K_XL is seven shards, 232.3 GiB, and its
  repository has no mmproj or DSpark drafter yet, so both are converted from the Hugging
  Face release with llama.cpp PR #320's converter. A TensorSharp-owned native executor runs
  it on `ggml_cuda` only (`ggml_cpu` is a correctness path; other backends are refused), on
  unchanged upstream ggml, with TensorSharp's CUDA MSA kernels past position 2048. It uses
  one GPU unless `--layer-split N` (pipelined prefill, host experts) or `--tp N` (ggml's
  meta backend; attention and caches mirrored, FFN split) says otherwise. Images, adaptive
  thinking, XML tools with grammar-enforced `tool_choice`, batched decode/prefill, prefix
  checkpoints and DSpark speculation (layer split only) are implemented. On eight A40s
  against llama.cpp (2026-10-24), a 32K-token prompt prefilled 6.43x as fast and decode at
  4K depth was 1.24x; short-chat time to first token was slightly behind (0.95x). CPU
  expert offload and video were not measured on the full checkpoint. See the
  [model card](models/minimax-m3.md) and [Benchmarks](benchmarks.md#minimax-m31-flash-on-eight-a40-gpus).
- **DeepSeek V4.1 Flash (`deepseek41`)** — on the shared decoder runtime on every
  backend (`ggml_cuda`, `ggml_metal`, `ggml_vulkan`, `ggml_cpu`, `mlx`, `cuda`, `cpu`)
  since stage S11, with its vision companion, DSpark and n-gram speculation, layer
  split, tensor parallelism and their hybrid, host experts, the shared slots and the
  radix prefix cache. On `ggml_cuda` the 1017 `UD-IQ2_XXS` on four A40s matched the removed
  engine's perplexity (paired NLL ratio 1.00006 at `--layer-split 4`) and decoded a
  code prompt at 36.8 tok/s with DSpark against 23.7-24.1 plain. `ggml_cpu` and `cpu`
  are correctness and portability paths. Multi-node placement runs on `ggml_cuda`
  only. The native whole-model ggml engine, the direct-CUDA engine and the pure-C#
  executor V4.1 ran on before were removed with their variables. The current
  [1214 preset](models/deepseek41.md#run-the-1214-preset) pins Unsloth's seven `UD-Q2_K_XL`
  shards with Q5_K Engram, along with its vision projector and DSpark drafter.
  The quantization report, `docs/validation/deepseek41-quants/README.md`, is local
  validation evidence, not committed. What is measured, and what is explicitly
  not, is tracked in the [model card](models/deepseek41.md), the
  [design record](design/deepseek-unified.md) and the dated
  [validation report](deepseek41_validation.md).
- **Hunyuan Dense (`hunyuan-dense`)** — Tencent's dense Hunyuan decoders, added
  so the official Hy-MT2 GGUFs load instead of failing on an unregistered
  architecture. First cut: text only, single device, generic per-op path, no
  tools and no thinking. See the [model card](models/hunyuan-dense.md).
- **Live spoken conversations (`/v1/realtime`)** — OpenAI's Realtime protocol over
  WebSocket, tested with Microsoft.Extensions.AI's realtime client and OpenAI's Python
  SDK. Sophon-Realtime-4B-Flash (`qwen3`: Chinese and English, judges the end of a turn,
  speaks while it writes), Sophon-Realtime v2 29B (`qwen35`: also thinks while it speaks,
  calls functions, sees pictures and writes down what the user said) and LFM3-Omni answer on
  it. Both Sophon-Realtime models also speak in voices made from recordings. Conversations
  were checked on `ggml_cuda`, `cuda` and `ggml_vulkan` (one A40) and on `ggml_metal`, `mlx`
  and `ggml_cpu` (one M5 Pro). Pictures and voices from recordings were measured on the A40,
  the voices with synthetic speech only. WebRTC and several GPUs for one speaking model are
  not implemented. See the
  [Sophon-Realtime-4B-Flash](models/sophon-realtime.md), [v2 29B](models/sophon-realtime-v2.md) and
  [LFM3](models/lfm3.md#live-conversations) cards.

GLM-5.3 is not on that list because it needed no new architecture: the non-Flash
release is the same `glm-dsa` block shape as GLM-5.2 — 79 blocks (78 trunk plus
one NextN), 256 routed experts at top-8 with one shared expert, MLA with the
lightning indexer, rope base 8e6 — so it loads on the GLM-5.2 path with no new
code and no new flag. It is text only ([unsloth/GLM-5.3-GGUF](https://huggingface.co/unsloth/GLM-5.3-GGUF)
publishes no mmproj at any quant, and `glm-dsa` ignores an `--mmproj` (it has
no vision tower to load) rather than failing the run), `--spec` engages on the
layer-split mode rather than under `--tp` because the `blk.78` NextN block
ships no LM head of its own and borrows the trunk LM head, which `--tp` splits
column-wise, and UD-Q2_K_XL is 236.4 GiB across seven shards. Measured against
llama.cpp on 8x A40 46 GB — 10,531-token prompt, 300 decode tokens, median of 3,
whole-layer placement — it is a decode tie (20.48 vs 20.28 t/s) with a 2.9×
faster load of that 236.4 GiB checkpoint (264 s vs 753 s) and a slower TTFT
(41.9 s vs 29.0 s); see the [GLM card](models/glm.md#glm-53-glm-dsa). The full
cross-engine report, `docs/validation/cross-engine-2026-09/README.md`, is local
validation evidence, not committed.

Bonsai2 27B needed no new architecture string either. Its
`Ternary-Bonsai-2-27B-PQ2_0.gguf` and `-PTQ1_0.gguf` files declare `qwen35` and
are recognised by their PRISM `prism.hadamard.*` metadata and PQ2_0 / PTQ1_0
tensors, which TensorSharp transcodes to GGML Q2_0 at load and wraps in its own
signed Hadamard transforms. It needs a single-device GGML backend (`cpu`, `cuda`,
`mlx` and `--tp` are refused) and takes images through a companion projector.
Validation covers functional smokes on Metal (M5 Pro) plus a short PQ2 check on
the GGML CPU backend; CUDA, Vulkan and iOS were not validated. A CUDA-only
Hadamard defect was fixed afterwards and a CUDA comparison harness exists, but no
CUDA results are committed. See the [Bonsai2 card](models/bonsai2.md).

<a id="release-notes-behaviour-changes-since-the-last-tag"></a>

### Release notes: compatibility and recent changes

The following changes span several release tags. LTX 2.5, EmbeddingGemma 2, Muse Spark, loading split GGUFs from any shard, native skill discovery and the latest MiniMax-H3 work are newer than `v2026.10.11`, as described above. Knowledge collections and active-turn steering are included in that tag; the entries below retain compatibility and measured-performance history from earlier work.

- **Gemma 4 E2B and E4B read images under the publisher's masks (2026-12-23).** Their image and video-frame rows now
  attend causally, as the reference implementation does for checkpoints whose config has
  `use_bidirectional_attention: null`; they used to read every other media row of the prompt on every layer. On 42
  program-scored picture, frame-sequence, audio and video questions in 3 variants each, Gemma 4 E4B Q8_0 answers 117 of
  126 where it answered 109, against llama.cpp b13665's 118 on the same files (M5 Pro, `ggml_metal`), and every
  still-image answer is llama.cpp's; time to first token and the 258 tokens an image takes are unchanged. Image answers
  on E2B and E4B change after upgrading, and a prefix cache written by an earlier build is not reused for them. The
  12B, 26B-A4B and 31B keep their masks: the reference's were measured for them too (12B 116 against 113, 26B-A4B 112
  against 118 of 120), see [Gemma 4, "How image rows attend"](models/gemma4.md#how-image-rows-attend). Text-only
  requests are unaffected.
- **Gemma 4 12B, 26B-A4B and 31B answer picture and video questions the same on a busy server (2026-12-24).** Their
  picture rows read media rows after them, and a prefill step beside other requests' decode steps (256 tokens) could end
  between such rows, so an answer depended on the load: the 26B-A4B answered 118 of 120 questions alone and 113 while
  another client's text was decoding. A step now ends outside the rows a model reads together, whatever model declares
  such rows. The 26B-A4B gives the same 120 answers alone and under that load, and the other client's text decodes as it
  did (21.5 against 21.8 tokens/s, longest gap 410 against 406 ms; M5 Pro, `ggml_metal`). The prefix cache no longer
  continues a picture's rows that read another prompt's picture. A prefix cache written by an earlier build is not
  reused for these three checkpoints. Text prompts, and models whose picture rows are causal, keep their steps. See
  [prompts with media](PAGED_ATTENTION_AND_CONTINUOUS_BATCHING.md#prompts-with-media-steps-end-outside-the-rows-a-model-reads-together).
- **Leftovers of the removed engines deleted (2026-12-23).** Code that only the deleted per-model engines called is gone:
  per-op native kernels and their exports (the fused per-layer kernels, the chunked gated delta-net, the training and
  gradient ops, the single-frame MiniMax-H3 VAE encoder), the per-op tensor-parallel helpers, the MLX per-op entry points
  of the legacy Qwen 3.5 and Gemma 4 models, the direct-CUDA engines' shard loader and DeepSeek V4's members of the V4.1
  model. No default path changed. These environment variables were removed with what they selected and now stop the
  server or CLI at startup with advice (`RemovedEnvironmentVariables`): `TS_SPEC_TURNS`, `TS_MLX_GDN_ROWS_FUSED`,
  `TS_HOST_MOE_VERIFY`, `TS_SWA_DECODE_FLAT`, `TS_PREFILL_LEARNED_STEP_CAP`, `TS_INKLING_SPLIT_ROWS`,
  `TS_INKLING_CAPTURE_ALL`, `TS_MPS_CONV_STAGED`, and fifteen second spellings whose surviving name the message gives:
  `TS_GGML_CUDA_BATCHED_DECODE_ATTN`, `TS_GGML_CUDA_BATCHED_KV_STORES`, `TS_Q4E_CUDA_HC_READ` / `_HC_PIPELINE` /
  `_HC_ASYNC_TILES` / `_GREEDY_PREFILL`, the `TS_Q4E_CUDA_` forms of eight
  prefill features (`GDN_PREFILL`, `GDN_PREFILL_NORM`, `PREFILL_CAUSAL_CONV`, `PREFILL_CONV_L2_NORM`,
  `GDN_PACKED_PREFILL`, `GDN_PACKED_RAGGED_PREFILL`, `SPARSE_PREFILL`, `PREFILL_JOIN`: use `TS_GGML_CUDA_<feature>`) and
  `TS_WAN_VAE_CUDNN_CONV` (use `TS_VAE_CUDNN_CONV`). `TENSOR_PARALLELISM_PLAN.md` and the model cards' sections about the
  removed engines were deleted; [unified-execution](design/unified-execution.md) is the design record of placement.
- **Long prompts run faster, most of all Gemma 4's on `ggml_cuda` (2026-12-24).** On one A40, Gemma 4 E4B Q8_0 reads an 8K
  prompt at 10,424 tokens/s instead of 7,982, a 32K one at 9,923 instead of 7,203 and a 128K one at 5,965 instead of 4,367
  (llama.cpp b13665 on the same file: 9,410, 8,799 and 5,431), and Qwen4-35B-A3B a 64K one at 3,326 instead of 3,144. On
  every backend, a prompt's steps before its last compute only what their caches need; `ggml_cuda` makes their causal masks
  on the device; Gemma 4's steps overlap on `ggml_cuda` and `ggml_vulkan` ([Gemma 4, § 8](models/gemma4.md#8-prefill-and-decode)).
  The BPE tokenizer takes 30 ms instead of 135 for 32K tokens, with the same ids. The files of shared-prefix checkpoints are
  written while no request runs, so the request that takes a checkpoint no longer waits for its file.
  `TS_GGML_CUDA_STRUCTURAL_CAUSAL_MASKS`, which asked for the device-made masks, was removed and now stops the server or CLI
  at startup with advice. Fixed with it: on models that serve several requests by swapping their K/V through one cache, a
  conversation that continued that cache and was then swapped out answered wrongly from its second token on.
- **GLM-5.3 Flash runs on the shared decoder runtime (2026-12-15; every lane since 2026-12-17, its previous engine deleted the same day).** The `glm5next`
  descriptor now builds `Glm5NextRuntimeModel` with the shared runtime's serving contract on every backend (`cpu`,
  `ggml_cpu`, `ggml_metal`, `ggml_cuda`, `ggml_vulkan`, `cuda`, and `mlx`, a new lane): KDA on the shared gated delta
  rule, NoPE MLA with K = V latent rows, the pooled indexer and Sinkhorn hyper-connections as shared pieces, slots with
  batched decode of any width, and the radix prefix cache with prompt-end checkpoints. It adds what the previous engine
  lacked: continuous batching on `cpu`, `--tp` and `--n-cpu-moe` on `--backend cuda`, the hybrid
  `--tp T --layer-split P`, vision on `cpu`, MLX, and NextN (MTP) speculation, which loads the checkpoint's NextN block
  only when the run drafts with it. On four A40s (UD-Q3_K_XL, ggml `bb877c0c` unchanged) its paired NLL passed the
  no-regression gate against the previous engine on every measured lane (ratio 1.00055 at `ggml_cuda --layer-split 4`, 0.998804 at `--tp 4`), and
  `--tp 4` decoded 57.8 tok/s against 38.8. Three lanes were held on the previous engine at the switch; `--backend cuda`
  left the hold in stage S6c, when its cold load passed (1.038x the previous engine's, 16.63 s against 16.02 s), and
  `ggml_vulkan` on 2026-12-16, when the user waived its greedy-stream difference (streams part at router top-8 near-ties;
  quality, speed and time to first token had passed). Multi-node `ggml_cuda` left it on 2026-12-17, once a prompt pipelined
  over the nodes' stages (stage S10b: over two nodes of two A40s, prefill ~2K 1.18x the previous engine's, `--tp` across the
  nodes about 2x) and a step's host work stopped waiting for each stage's device work (stage S10c: ~512 prefill 1.01x, time to
  the first token 0.97x for ~512-token prompts and 1.02x for short ones, within the previous engine's x 1.02 + 5 ms). Stage S11 (2026-12-17) then deleted the previous Flash engine: the managed per-op
  Flash path in `GlmDsaModel`, the Flash code and exports of the native executor (`ggml_ops_glm_dsa.cpp`: KDA,
  hyper-connections, the pooled indexer, segmented TP, the GLM multi-node pipeline, the KDA snapshot arena, vision rows),
  the direct-CUDA engine (`GlmCudaEngine` and its kernels) and the legacy vision encoder. The native executor and
  `GlmDsaModel` now serve `glm-dsa` only, unchanged, and refuse a `glm5next` GGUF. GLM-5.3 Flash ignores every remaining
  `TS_GLM_*` variable (they apply to `glm-dsa`); `TS_GLM_PERF`, `TS_GLM_GRAPHS`, `TS_KDA_SCAN_R4` and
  `TS_GLM_TP_GRAPH_OPTIMIZE`, which only the deleted engines read, now stop the server or CLI at startup with advice. See the
  [model card](models/glm.md#glm-53-flash-glm5next).
- **The Gemma 4 vision tower is a graph program on every executor.** `Gemma4VisionTower` replaces
  `Gemma4VisionEncoder` for Gemma 4 (the SigLIP `gemma4v` towers and the 12B's unified `gemma4uv` embedder), DiffusionGemma
  and EmbeddingGemma 2. It runs on GGML (cpu, metal, cuda, vulkan), MLX, direct CUDA (on the device, where the per-op tower
  ran on the CPU) and the managed CPU executor, each backend's arithmetic chosen against independent references
  ([Gemma 4, § 4.9](models/gemma4.md#49-vision-pipeline-images-and-video-frames)). A 2,304-patch Gemma 4 E4B image encodes in
  119 ms instead of 209 (`ggml_cuda`, A40) and 102 instead of 546 (`mlx`, M5 Pro), the 26B tower in 271 ms instead of 547
  (`ggml_cuda`) and the 12B's in 8.7 ms instead of 400, each closer to its reference. EmbeddingGemma 2's image rows are
  within 5e-6 of their reference on every backend (the per-op tower: 2.5e-4 on `ggml_cuda`, 1.9e-4 on MLX) at its speed or
  faster. Server answers at temperature 0 were unchanged on Gemma 4 E4B and 12B on both CUDA backends, Metal and MLX. The
  tensor executors gained the arithmetic it asks for: MLX's F32-operand products and attention without M5's TF32 rounding
  (`GraphProductPrecision.F32Operands`, `GraphAttentionPrecision.ExactF32`) and its nearest-TF32 products
  (`GraphProductPrecision.NearestTf32Operands`), direct CUDA's F32 vision attention for `ExactF32`, a one-pass vision rotary
  on MLX, and `ggml_cpu`'s exact GELU (the `Gelu` op's `Exact` slot). The per-op tower's native exports
  (`TSGgml_FusedGemma4VisionBlockF32`, its Metal and CUDA precise forms, `TSGgml_Gemma4VisionStackF32PreciseCuda`) and the
  direct-CUDA kernels `ts_gemma4_vision_rope2d_f32` and `ts_gemma4_vision_pad_f32` are removed. `TS_GEMMA4_VISION_DEVICE`,
  `TS_GEMMA4_VISION_CUDA_DEVICE`, `TS_GEMMA4_VISION_METAL_PRECISE`, `TS_GEMMA4_VISION_METAL_MPS_MM`,
  `TS_GEMMA4_VISION_SPATIAL_DEVICE`, `TS_GEMMA4_VISION_CPU_Q16`, `TS_VISION_STAGE`, `TS_VISION_TRACE` and `TS_VISION_PROF`
  now stop the server or CLI at startup.
- **MiniMax-H3's vision tower is the Qwen-VL graph tower.** `QwenVLVisionTower.FromMiniMaxH3` loads the Qwen3-VL-32B tower
  from H3's text-encoder GGUF (its Hugging Face names, the Conv3d patch kernel split into its temporal slices, the BF16 weights
  left in the file's mapping), so Ref2VA references, keyframes and MiniMax-H3-Image edits encode as one graph program on every
  executor ([MiniMax-H3, Vision tower](models/minimax-h3.md#vision-tower)). Against transformers' F32 tower, a 4,096-patch image
  encodes in 271 ms instead of 346 on `ggml_cuda` (A40) at 2.7e-3 instead of 2.0e-2, in 401 ms instead of 522 on `cuda` at the
  per-op tower's 1.2e-3, in 766 ms instead of 887 on `ggml_metal` and 659 instead of 709 on `mlx` (M5 Pro), and in 10 s instead
  of 62 on `ggml_cpu` at 1.8e-3 instead of 2.1e-2. End to end, H3-Image edits and Ref2VA clips take the per-op tower's time
  within run-to-run spread on `ggml_cuda`, `cuda` and `ggml_metal`; a two-picture edit's vision phase on `ggml_cuda` is 0.3 s
  longer (the first encode's upload), and the Mac process's peak footprint is 0.4-0.7 GB higher with unchanged wired memory.
  The tensor executors gained what it needs: MLX waits at a program's boundaries when asked (`GraphProgramBuilder.Boundary`
  with `wait`), direct CUDA's F32 products over a weight whose cache key is not its address
  (`CudaMiniMaxH3Ops.TryLinear`'s `cacheKey`), and `NetworkWeights.MapFileBlocks`. Releasing a weight set on direct CUDA no
  longer makes an executor a tensor (2.3 s for this tower's 238 norms and biases). The per-op tower is removed
  (`MiniMaxH3DirectVisionEncoder`, `TSGgml_MiniMaxH3VisionEncode` and its interop); `TS_H3_DUMP_VIS` now stops the server or
  CLI at startup (`TS_QWEN_VISION_DUMP` dumps the tower's rows). Not covered: `ggml_vulkan`, MLX end to end, the
  stable-diffusion.cpp oracle test (fixtures absent).
- **The Qwen-family vision tower is a graph program on every executor.** `QwenVLVisionTower` replaces
  `Qwen35VisionEncoder` for Qwen 3.5 / 3.6 / 3.8 (Flash Next included), Qwen3-VL (its DeepStack taps) and the
  Qwen-Image-2.1 conditioner. It runs on GGML (cpu, metal, cuda, vulkan), MLX, direct CUDA and the managed CPU executor,
  with each backend's precision measured against the managed F32 tower ([Qwen 3.5, § 4.5](models/qwen35.md#45-vision-encoder-qwenvlvisiontower)).
  A 4,096-patch image encodes in 123 ms instead of 226 (Qwen3.5-0.8B, `ggml_metal`, M5 Pro), 667 ms instead of 1,286
  (Qwen3.5-9B, `mlx`), 36 ms instead of 142 (0.8B, `ggml_cuda`, A40) and 179 ms instead of 395 (Qwen3-VL-8B, `cuda`), and at
  parity elsewhere, with the legacy tower's distance from F32. Server answers at temperature 0 were unchanged on the
  0.8B, 9B, Qwen3-VL-8B and 35B-A3B models (images and video) on both CUDA backends and on Metal and MLX, with a lower
  time to first token. A BF16 projector is held as F16 on `ggml_cuda` and MLX. Direct CUDA's page-locked upload ring
  could overwrite bytes still in flight when a slot wrapped past an older lap's pending tail; it now waits for every
  slot it overlaps. The fused per-block vision exports (`TSGgml_FusedVisionAttentionF32`, `TSGgml_FusedVisionMLPF32`,
  `TSGgml_Qwen35VisionEncoderMerged(Batch)F32`, `TSGgml_Qwen35VisionEncoderF32`) are removed; MiniMax M3's tower keeps
  its one-graph encoder (`TSGgml_Qwen21VisionEncoderF32`). `TS_QWEN_VISION_MERGED`, `TS_QWEN_VISION_ROPE`,
  `TS_QWEN_VISION_F16`, `TS_QWEN_VISION_ATTN`, `TS_QWEN_VISION_F32` and `TS_QWEN35_VENC_TRACE` now stop the server or CLI
  at startup.
- **GPT OSS runs on the shared decoder runtime, and its legacy model is removed.** `GptOssRuntimeModel` serves `gptoss`
  and `gpt-oss` on every backend with whole-forward graphs, continuous batching (each request's own K/V, with a 768-cell
  ring for each sliding-window layer), the prefix cache through the runtime's holder adapter (no K/V block snapshots),
  `--tp N` and `--layer-split N` on `cuda`, `ggml_cuda` and `ggml_vulkan` with batching kept (the hybrid of the two is a
  declared gap; gpt-oss-20b takes `--tp 2` only, because its MXFP4 down rows are 90 blocks), expert offload
  (`--n-cpu-moe` / `--cpu-moe`) on every backend, refused with `--tp`, and speculation with n-gram drafts and the
  gpt-oss-20b DFlash block drafter (`--draft-model`). `ggml_swiglu_oai`, `ggml_add_id` and
  `ggml_flash_attn_ext_add_sinks` are upstream ops (ggml `bb877c0c`, unchanged); the legacy whole-model decode,
  batched-decode and prefill graphs (`ggml_ops_gptoss_*`), the fused attention-layer prefill
  (`ggml_ops_transformer_prefill.cpp`) and the host paged attention with sinks are deleted. On one A40 decode went from
  141-150 to 155-162 tok/s on `ggml_cuda` and from 51 to 118-120 on `cuda`, 512-token prefill on `cuda` from about 730 to
  about 1750 tok/s, and the server's aggregate decode for 8 concurrent requests on `ggml_cuda` from 151.0 to 230.4 tok/s.
  `TS_GPTOSS_FUSED_DECODE_MAX_CTX`, `TS_GPTOSS_FUSED_ATTN_MAX_SEQ`, `TS_GPTOSS_PREFILL_F16` and `TS_GPTOSS_PREFILL_CHUNK`
  now stop the server or CLI at startup. Not run: `mlx`, `ggml_metal`, `ggml_vulkan`, multi-GPU `--tp` /
  `--layer-split` (simulated devices only) and gpt-oss-120b. See the
  [model card](models/gptoss.md#11-validation-of-the-migration).
- **LTX 2.5 and its Ingredients IC-LoRA run on the diffusion runtime, and the legacy pipeline and direct denoiser are
  removed.** A clip runs on the shared video pipeline in two passes (`Ltx25Family`), the 48-block denoiser is one graph
  program a step on the backend's tensor executor, and the Ingredients adapter is an unmerged adapter set added in place in
  exact F32. On an A40 every clip (t2v, i2v, keyframes, 121 frames, an Ingredients reference clip) is byte-identical to the
  retired pipeline's in RGB and both PCM channels, at 0.973× to 1.003× its wall time; a `cpu` clip is byte-identical too.
  A step's peak live device memory is 0.3–0.5 GB lower. The retired switches (`TS_LTX25_CUDA_ATTN`,
  `TS_LTX25_CUDA_FUSED_HEAD_GATE`, `TS_LTX25_FUSED_ROPE`, `TS_LTX25_CUDA_TILE`, `TS_LTX25_CUDA_REQUIRE_TILE`,
  `TS_LTX25_CUDA_F16_DEQUANT`, `TS_LTX25_STAGE_TIMING`, `TS_LTX25_CUDA_SOURCE_UPLOAD`, `TS_LTX25_CUDA_PREFAULT`,
  `TS_LTX25_CUDA_PREFAULT_WORKERS`, `TS_LTX25_DEVICE_PROMPT_MATH`, `TS_LTX25_CUDA_BF16_GEMM`, `TS_LTX25_MLX_BF16_GEMM`)
  stop the server or CLI at startup. `mlx`/`ggml_metal` and the gated adapter itself are not yet validated on the runtime.
  See the [model card](models/ltx-2.5.md#diffusion-runtime-migration-2026-11-27).
- **MiniMax-H3 runs on the diffusion runtime, and its legacy pipeline and DiTs are removed.** A clip runs on the shared
  video pipeline (`DiffusionVideoPipeline`) and the denoiser is one graph program a step on every backend, its LightX2V
  Turbo plug-ins as unmerged LoRA regions. On `ggml_cuda` (A40) the clips without a plug-in are byte-identical to the
  retired pipeline's, with median wall times from 0.989× to 1.015× of it (within run-to-run noise; steady steps equal);
  the Turbo plug-ins take the runtime's unmerged route and changed numerically, at faster steps (1.02× wall). On direct
  `cuda` the clips are 2–13% faster and on managed `cpu` 2–6% faster, each within rounding of the retired direct DiT's
  arithmetic; peak device memory on direct `cuda` is 0.9–1.9 GB lower. The retired `TS_H3_PHASE`, `TS_H3_TRACE`, `TS_H3_DIT_LAYERS`,
  `TS_H3_DIT_TRACE_DIR`, `TS_H3_DUMP_VEL_V`/`_A`, `TS_H3_PREFAULT`, `TS_H3_PREFAULT_THREADS` and `TS_H3_KEEP_RESIDENT`
  stop the server or CLI at startup. `ggml_metal` and `mlx` are not yet validated on the runtime. See the
  [model card](models/minimax-h3.md#diffusion-runtime-migration-2026-11-25).
- **Nemotron-H runs on the shared decoder runtime, and its legacy model is removed.** `NemotronRuntimeModel` serves
  `nemotron_h`, `nemotron_h_moe` and `nemotron_h_omni` on every backend, with continuous batching, the prefix cache (the
  Mamba-2 states travel with its checkpoints), `--tp N` and `--layer-split N` on `cuda`, `ggml_cuda` and `ggml_vulkan`
  (the hybrid of the two is a declared gap), expert offload on one device (`--n-cpu-moe` / `--cpu-moe`, refused with
  `--tp`) and speculation with n-gram drafts, the Nemotron 3.5 MTP head and the published Nemotron 3.5 Lightning DFlash and
  DSpark block drafters (graph programs on every executor; measured in the [model card](models/nemotron.md#block-drafters-dflash--dspark)).
  The Mamba-2 scan is upstream `ggml_ssm_scan` (ggml `bb877c0c`, unchanged); the
  native Mamba-2 kernels (`ggml_ops_mamba2.cpp`), `ggml_ops_transformer.cpp` and the legacy MoE and fused matmul+add
  entry points are deleted. On one A40 (`ggml_cuda`) decode went from 45 to 104 tok/s on Nemotron-H 8B, 39.6 to 143.5 on
  Nemotron 3.5 Lightning and 17.7 to 70.8 on Bolt, and 8 concurrent Lightning prompts on the server finished in 2.4 s
  instead of 33.3 s. `TS_NEMOTRON_MAMBA2_BATCHED_NATIVE`, `TS_NEMOTRON_MAMBA2_NATIVE_PREFILL_MIN_TOKENS`,
  `TS_MAMBA2_PREFILL_CACHE_MB`, `TS_NEMOTRON_ATTN_SCORE_BUDGET_MB`, `TS_NEMOTRON_MOE_PREFILL_BATCHED_MIN_TOKENS`,
  `TS_NEMOTRON_MULTIMODAL_WARMUP(_TILES)` and `TS_TP_SNAPSHOT_TRACE` now stop the server or CLI at startup.
  - **Graph-program towers.** The RADIO vision tower (with Super VL's final `v.post_ln`) and the Parakeet audio tower
    (an F32-compute companion) run as graph programs on every executor.
  - **Super VL NVFP4 on one 48 GB A40** (`--cpu-moe`): NLL 2.117 on `ggml_cuda` and 2.116 on `cuda`, with correct greedy
    and image answers. Nano Omni transcribes a LibriSpeech clip word for word on both backends, and its audio tower
    encodes 10 s in 24 ms on `ggml_cuda`.
  - **Route-tail skip.** On the tensor executors it no longer drops Nemotron's ReLU^2 experts (15 of Super VL's 22
    routes) or applies to steps wider than 8 rows.

  Not run: `mlx`, `ggml_metal`, `ggml_vulkan`, multi-GPU `--tp` / `--layer-split` (simulated devices only), and Super VL
  without `--cpu-moe`. See the [model card](models/nemotron.md#11-validation-of-the-migration).
- **Muse-Glimmer runs on the shared decoder runtime, and its legacy model is removed.** Every backend and placement
  serves it (`--tp 2`, `--layer-split N` and their hybrid included), with continuous batching, the prefix cache with
  checkpoint files, DFlash and n-gram speculation (n-gram needs no drafter) and the graph vision tower. The legacy
  `TS_MUSE_GLIMMER_*` ring, chunk and trace switches and `TS_MLX_KV_MATERIALIZE_INTERVAL` now stop the server or CLI at
  startup with a message naming the replacement. See the [model card](models/muse-glimmer.md#the-shared-decoder-runtime-since-2026-11).
- **The Qwen direct-CUDA engines and NInfer support are removed.** Qwen 3.5 / 3.6 / 3.8 (`qwen35`,
  `qwen35moe`) and Qwen 3.8 Flash Next (`qwen4exp`) now run on the shared decoder runtime on every
  backend; on `--backend cuda` its graphs run on the CUDA graph executor. Dense NVFP4 checkpoints on
  `--backend cuda` no longer get a direct engine of their own, Flash Next on `--backend cuda` now
  accepts `--tp N` and `--n-cpu-moe` / `--cpu-moe` as on `ggml_cuda` (`--tp` with `--layer-split`
  stays refused), and NInfer artifacts (`.ninfer`, `neroued/Qwen3.8-27B-nvfp4-NInfer`) no longer
  load. The engines' environment variables (their own switches, `TS_MOE_TIER_ADAPT_SWAPS` /
  `_EVERY` / `_ASYNC` / `_PROMPT_SWAPS`, `TS_NINFER_GGUF_DIR`) stop the server or CLI at startup;
  `TS_Q4E_HC_Q8` and `TS_Q4E_MTP_EXPERTS` stay, read by the runtime; and the presets `config/qwen3.8-27b-ninfer.json`,
  `config/qwen3.8-27b-ninfer-64k.json` and `config/qwen3.8-flash-next-cuda-4lanes.json` are deleted.
  The `--backend cuda` path of these families has not been measured on a GPU since; see the
  [environment variable matrix](env_var_feature_matrix.md#kv-cache--context).
- **Muse Spark runs through a native whole-model executor, in both multi-GPU modes.** It is the default on `ggml_cuda` / `ggml_vulkan`, and `--tp N` on `ggml_cuda` now runs it too, splitting every layer over the first N CUDA GPUs through upstream ggml's meta backend; `TS_MUSE_SPARK_NATIVE=0` restores the per-op path, which `--tp N` on `ggml_vulkan` still uses. Layer split spans up to 16 GPUs, refuses a GPU count it cannot honour instead of running on fewer, and pipelines one prompt's prefill across CUDA GPUs (`TS_MUSE_SPARK_PIPELINE`, `TS_MUSE_SPARK_PIPELINE_UBATCH`). Without `MAX_CONTEXT`, an advertised context that does not fit is capped to the largest that does. With pipelined prefill on, a request that is alone prefills in steps Muse Spark chooses (8,192 tokens) unless `TS_SCHED_SOLO_PREFILL_CHUNK` is set. On Linux hosts with ten or more peer-capable GPUs, a TensorSharp-owned `cuMemSetAccess` guard stops the ggml-cuda scratch-pool abort that ended every `ggml_cuda` run of an NCCL build (CUDA allows a GPU at most eight peer connections). With neither `TS_MUSE_SPARK_CPU_MOE=auto` nor `--n-cpu-moe N`, a layer-split checkpoint that does not fit the GPUs is refused at load with a message naming the option. For concurrent requests, raise `TS_MUSE_SPARK_PLAN_SLOTS` to the concurrency plus one for the shared-prefix checkpoint. See the [measured launch profile](models/muse-spark.md#launching) and the [ten-GPU comparison](perf/muse-spark-vs-llama-cpp.md).
- **Split GGUFs load from any shard.** `--model` may name any file of a `-0000N-of-0000M` set: TensorSharp reads the metadata from shard 1, combines the tensor tables of every shard, and refuses a missing shard or an inconsistent split count before loading weights. Pointing at shard 1 keeps working as before.
- **Knowledge collections are now part of TensorAgent and opt-in server requests.** Select collections explicitly for each chat/request, and reindex metadata-only media after loading a compatible model. Imports retain originals; replacement and reindexing invalidate old versioned citations. See [personal knowledge](knowledge-system.md).
- **Text conversations can be steered while generating.** TensorAgent, standalone browser chat and the interactive CLI preserve accepted guidance and a partial response before restarting generation. Completed tool side effects remain. See [usage](../USAGE.md).
- **Qwen-Image-2.1 Turbo and a broader TensorAgent catalog.** The Turbo configuration and catalog declare its variant and use its eight-step defaults; family search and memory filtering help browse the expanded catalog. See the [image model card](models/qwenimage21.md#qwen-image-21-turbo) and [TensorAgent catalog](../TensorAgent/README.md).

- **Qwen 3.8 Flash Next runs larger than memory on Apple Silicon.** On `ggml_metal` its
  28.8 GB n-gram table is never uploaded or copied (a token's 16 rows are read on demand
  from the GGUF mapping), and the engine plans how many of the first layers' routed experts
  run on the host from that mapping (33 of 48 on a 48 GB M5 Pro; `--n-cpu-moe N` /
  `--cpu-moe` override the plan), decodes them on TensorSharp's own host kernel
  (`TS_HOST_MOE_DECODE=0` restores the ggml graph path) and, for a prefill of 128 tokens or
  more, streams the used ones to the GPU after faulting their pages in on 16 threads.
  Against llama.cpp on that Mac it prefills real text 3.5-5x faster and decodes it on par,
  and on random tokens prefills about 3x faster and decodes 6% behind. See the
  [Qwen 3.8 Flash Next card](models/qwen38-flash-next.md#larger-than-memory).
- **TensorAgent offers Qwen3.8 Flash Next on 48 GB Macs.** The text-only UD-Q2_K_XL entry
  (78.9 GB in three shards) is the catalog's first split GGUF and its first entry larger
  than the memory it is offered on: 18.3 GB stays resident and 60.5 GB, the n-gram table
  and 33 layers' experts, is read from the SSD on demand. It counts as installed only when
  every shard is complete, and the app refuses to load an incomplete split
  ("Qwen3.8 Flash Next is not completely downloaded yet.") instead of letting the engine
  fail on a file the user never saw.
  See [the Mac's own models](../TensorAgent/README.md#the-macs-own-models).
- **The direct `cuda` engine runs Qwen 3.8 Flash Next's UD-Q2_K_XL** (since removed with the
  engine; see the first entry). It used to refuse the
  file's IQ2_XS/IQ3_XXS experts at load ("unsupported expert quant type 17"); it now
  decodes them with kernels ported from ggml's dot products, in a decode step still
  captured as a CUDA graph, and its tensor-core and register-staged grouped expert kernels
  take both types for prefill. On 2x A40 (`--layer-split 2`) its prefill went from about
  500 tok/s to 1,612 (warm), and on real text it decodes at 95-96% of llama.cpp's speed.
  Multi-GPU for this quant is `--layer-split N`: `--tp N` still refuses it (exit code 2). See
  the [card](models/qwen38-flash-next.md#larger-than-memory).
- **Streamed-expert fixes on CUDA and Metal.** On CUDA, a copy of offloaded experts that
  spanned two page-locked registrations crashed (`cudaMemcpyAsync` rejects it) and is now
  split at the boundary, and unloading a model unregisters its ranges, so a second model
  loaded in the same process no longer crashes on stale ones. On Metal with async compute,
  a streamed batch's result was only queued for download when the seam read it, so the seam
  could pass on the previous offloaded layer's expert output; it now drains the queue before
  reading.
- **Qwen 3.8 Flash Next turns a `q8_0` / `q4_0` KV cache request into `f16`, and refuses
  `--backend mlx` up front.** Its span reads only F16/F32 K/V, so the request is changed
  at load; the MLX refusal names what MLX has no kernels for (the sparse-attention indexer,
  the hyper-connections, the n-gram table and the IQ2_XS/IQ3_XXS experts) and points to
  `ggml_metal`.

- **MiniMax-H3 refuses a photo, or a photo or clip reference, without `tokenizer_config.json`.**
  The shipped MiniMax-H3 config now downloads this file, `vocab.json` and `merges.txt` beside the
  text encoder; manual installations still need to provide them. Image, first-and-last-frame and picture reference conditioning need it beside `vocab.json` and
  `merges.txt` (`MiniMaxAI/MiniMax-H3`, `processor/`); it alone defines `<|vision_start|>`,
  `<|image_pad|>` and `<|vision_end|>`. Without it those were split into ordinary pieces,
  the vision features landed on the wrong prompt positions and the clip quietly ignored
  the picture; such a request is now refused before the vision tower runs, naming the
  file. Text-to-video never needed it. See the [MiniMax-H3 card](models/minimax-h3.md).
- **On Metal, MiniMax-H3 hands back the kept networks before the next clip's text
  encoder.** The denoiser and both VAEs stayed device-resident between clips, so from the
  second clip on the text encoder ran with about 16 GB of finished networks still wired.
  Measured in the TensorAgent Mac app on an M5 Pro (two identical clips from words per
  arm), releasing them cut peak wired memory from 33.3 GB to 19.1 GB for 1.3 s more text
  conditioning on the second clip (2.8 s against 1.5 s), with the clip totals about 1%
  apart. Discrete GPUs are unchanged. (`TS_H3_KEEP_RESIDENT=1`, which kept the old
  behaviour, was removed when the clip moved to the diffusion runtime; there each of the
  three releases after its phase on `ggml_metal`.)
- **MiniMax-H3's soundtrack follows the 24 fps clip whatever fps is requested.** Frames
  are always written at 24 fps, but the audio timeline was sized from the requested rate
  (fps 16 on 39 frames asked for 98 audio latents instead of 65), which laid the
  soundtrack out on a different timeline from the frames it is trimmed to. A request at
  24 fps, the default, is unchanged.
- **MP4 soundtrack export reports whether audio is muxed.** TensorAgent's Apple provider writes MiniMax-H3's soundtrack as AAC (2 channels, 32 kHz, 128 kbit/s) and retains the WAV sidecar. The desktop CLI/server provider now also muxes when FFmpeg is available; its OpenCV/OS fallback writes video plus WAV and reports `audioMuxed: false`. `/api/video-generate` and the final SSE event expose the actual mux result. LTX similarly requires a mux-capable codec; its audio is 48 kHz.
- **TensorAgent offers MiniMax-H3 on the Mac.** Two 32 GB entries, "MiniMax-H3"
  (keyframes) and "MiniMax-H3 References", make a clip with its soundtrack from an
  ordinary chat turn. Along the way the Mac app stopped aborting on quit after GPU work (a
  `GGML_ASSERT` in ggml-metal's static destructor), the app began reading a transparent PNG
  without a colour profile as stored, where (nearly) transparent pixels used to come out
  black, a file another installed entry holds is now hard-linked instead of downloaded
  again, and the loopback server answers Range and HEAD.
  See [the Mac's own models](../TensorAgent/README.md#the-macs-own-models).

- **TensorAgent builds for the Mac and Windows as well as the iPhone.** The app's
  project now targets `net11.0-ios;net11.0-maccatalyst` (and
  `net11.0-windows10.0.19041.0` on a Windows machine), so building the iOS app also
  needs the `maui-maccatalyst` workload, and the build switch `TensorSharpIosTargets`
  is renamed `TensorSharpAppleTargets` (it now also builds `TensorSharp.Models`'
  Mac Catalyst slice). The app's launcher icon and splash draw their "TA" as outlines
  instead of SVG text, because MAUI 10.0.110's image tooling throws on any `<text>`.
  See [TensorAgent on the desktop](../TensorAgent/README.md#on-the-desktop-macos-and-windows).

- **Qwen-Image-2.1 edits on Metal encode the photo with the fused VAE graph.** Upstream
  ggml-metal cannot pad the start of a dimension, and the encoder's one front pad had
  refused the whole graph, so Metal edits encoded their reference image per convolution.
  The fused encode is about twice as fast (3.6 to 1.9 s for a 1248x832 reference on an
  M5 Pro) and moves an edit's pixels slightly (63 dB PSNR on that edit). The
  `TS_QWEN21_VAE_FUSED=0` switch back to the per-convolution path was removed later.
  Text-to-image is unchanged.

- **Qwen-Image: only Qwen-Image-2.1 loads.** Earlier Qwen-Image and Qwen-Image-Edit
  checkpoints such as Qwen-Image-Edit-2511 are refused at load (exit code 2).
  `--qwen-image-lora` and `--offload-cpu` are now hard errors that say what to do
  instead (`--lora` for LoRA plug-ins; a smaller `--width` / `--height` when
  memory is short), `TS_QWEN_IMAGE_LORA` is refused, and LoRA plug-ins load through
  `--lora` / `--lora-scale` / `--lora-config`. See the
  [Qwen-Image-2.1 card](models/qwenimage21.md).
- **Sub-agents are on by default in the Web UI's chat.** On the Web UI
  `/api/chat`, and on `/v1/chat/completions`, `/v1/responses`, `/v1/messages` and
  `/api/chat/ollama` for a request that sends `"multi_agent": true`, a tool-capable
  model is offered five coordination tools (`spawn_agent`, `wait_agent`,
  `send_input`, `close_agent`, `list_agents`), even without skills or `--code-exec`.
  `--no-multi-agent`, `TS_NO_MULTI_AGENT`, or a Web UI request's
  `"multi_agent": false` turns delegation off. See [sub-agents](multi_agent.md).
- **API requests get the host's tools only when they ask.** A request on
  `/v1/chat/completions`, `/v1/responses`, `/v1/messages` or `/api/chat/ollama`, with
  or without tools of its own, gets no skills catalog, skill, code, sub-agent or MCP
  tools unless it sends `skills`, `skills_discovery: true`, `multi_agent: true` or
  `mcp_servers`; the Web UI keeps them. Before, a plain completion on a default server
  carried the host's catalog, instructions and tool declarations: PC Watch's engine
  comparison (2026-12-14) saw about 5,270 prompt tokens reported for a prompt other
  engines counted at about 1,900.
- **Code tools: `apply_patch` edits, `write_file` creates.** `edit_file` is no
  longer advertised to the model, and neither is `write_file`'s `overwrite`
  option, so `write_file` refuses a path that already exists and points the model
  to `apply_patch` (an `overwrite: true` that a model sends anyway is still
  honoured).
- **DeepSeek V4.1 runs on the shared runtime only.** Stage S11 removed the engines
  V4.1 ran on before: the native whole-model ggml graph (`ggml_ops_deepseek4.cpp` and
  the `TSGgml_Dsv4*` exports), the direct-CUDA engine and the pure-C# executor. Their
  variables now stop the server or CLI at startup with advice (`TS_DSV4_UBATCH`,
  `TS_DSV4_THREADS`, `TS_DSV41_ENGRAM_*`, `TS_DSV41_SPARSE_FA`, `TS_DSV41_HOST_LANE`
  and the others the [V4.1 card](models/deepseek41.md#environment-variables) lists);
  `TS_DSV4_LOAD_THREADS`, `TS_DSV4_LOAD_CHUNK_MB` and `TS_DSV4_LOAD_STATS` were renamed
  `TS_LOAD_THREADS`, `TS_LOAD_CHUNK_MB` and `TS_LOAD_STATS` (removed too in GLM-5.3-Flash's stage S11 with the
  direct-CUDA weight uploader). `TS_DSV41_YOCO_KEEP`
  stays. The multi-node `--backend cuda --layer-split N` path went with the
  direct-CUDA engine; multi-node V4.1 runs on `ggml_cuda`. The eng tools' `--runtime`,
  `--deepseek-runtime` and `--family` options are refused with exit 2.
- **DeepSeek V4.1: Engram comes from the GGUF.** The tokenizer-derived
  `deepseek41.engram.bin` sidecar, and `eng/dsv41-prepare.py` that wrote it, are
  gone. TensorSharp reads the Engram hash constants embedded in the
  vcruz305 release (revision `58d8ac86298fdf85a2440defee08b1abcad32e45`) and
  refuses a GGUF that lacks them ("Missing or invalid DeepSeek V4.1 GGUF
  metadata"). The `v2026.09.01` recipe used revision
  `8e0c4de3cb6519bfc11ed69dc87184b457a57bb5` plus the sidecar, so an older
  download has to be upgraded. The ten-shard Q2_K/Q5_K repair later replaced the
  original seven-shard Q2_K recommendation. The current download is the
  [1214 preset](models/deepseek41.md#run-the-1214-preset).
- **Qwen 3.8 Flash Next tool calls are parsed.** `qwen4exp` now returns
  structured tool calls, so it is offered skills, code tools and sub-agents
  instead of receiving selected skill bodies inline. See the
  [Qwen 3.8 Flash Next card](models/qwen38-flash-next.md#tool-calling-and-agent-workflows).
- **Shipped model configs download missing files.** The Gemma 4, Qwen 3.5 / 3.6,
  Qwen 3.8-27B agent, GPT OSS and DiffusionGemma configs under `config/` now give
  each model file as a download entry with a Hugging Face URL and a SHA-256, and
  every download entry in `config/*.json` pins a full commit. A single-valued
  option set on the command line (or in a later `--config` file) drops the file's
  entry before it is resolved, so passing your own `--model`, or `--mmproj none`,
  skips that download, with one `[config]` line on stderr. `--skills-dir` follows
  the same precedence: command-line roots replace all configured roots, and a
  later config file's roots replace those from earlier files; repeated roots or
  an array within the winning source are preserved. Other repeatable options such
  as `--stop` and `--lora` add to the file's values instead. On the
  server this also makes a command-line `--gpu-device` or `--kv-cache-dtype` win
  over the file, which it did not before. See the
  [config guide](../config/README.md#auto-download).
- **CLI spellings match the server.** `--penalty-last-n` is removed: the CLI's
  penalty window is `--repeat-last-n`, the server's and the `repeat_last_n` request
  field's spelling, so a config's `repeat-last-n` key (which the CLI used to drop)
  now applies there, and `--penalty-last-n` on either host or as a config key exits
  1 with `Configuration error: --penalty-last-n was removed: …`. Documented CLI options now also accept any case
  and `--option=value`, a switch given a value or a value option with nothing after
  it is a configuration error, and the CLI accepts `--mmproj none`.
- **Startup warnings for flags that do nothing.** `--spec-type`, `--spec-draft` or
  `--spec-pmin` without `--spec` or `--draft-model` (and with `TS_SPEC` unset) log
  a warning that speculation stays off, on both hosts. DiffusionGemma, Wan and MiniMax-H3 print a
  configuration error for unsupported `--tp N` / `--layer-split N`, and refuse a distributed group at load
  (exit code 2).
- **Default skill roots.** Without `--skills-dir` / `TS_SKILLS_DIR`, skills are
  discovered from every existing `.agents/skills` directory from the working
  directory up to the Git root (nearest first), then from the `skills` folder
  beside the binary. On the server that folder is also the `POST /api/skills`
  upload directory, which is always scanned first — ahead of the `.agents/skills`
  roots, and kept even with `--skills-dir` / `TS_SKILLS_DIR` — so it wins a name
  clash; the CLI has no upload directory. `.sh` skill scripts run with `bash`.
- **`--spec` keeps speculating after prefix reuse on Qwen 3.6 / Qwen 3.8-27B.**
  The embedded NextN head used to decline to arm on a sequence that adopted a
  reused prefix (the next turn of a chat, a warmed or disk-restored shared
  prefix, a Radix hit), so under `--spec` speculation ran on the first turn only.
  It now restarts just its own draft cache after that gap and re-arms on every
  turn (for a solo request on the default fused-verify route), while the trunk
  keeps the reused prefix and prefill takes the normal path. `--spec` leaves the Radix cache on; `--no-prefix-cache` still turns it
  off. See [speculative decoding](speculative_decoding.md).
- **Legacy modes and their options are removed.** Setting one of these is now a
  startup error on both hosts (also as a config-file key) that says what to use
  instead:
  - the standalone paged KV cache (RAM / SSD / Redis block tiers, TurboQuant block
    codec) with its `--paged-kv*` and `--paged-bench*` options and the
    `TS_KV_PAGED_CACHE`, `TS_KV_BLOCK_SIZE`, `TS_KV_CACHE_*` and
    `TS_KV_PAGED_QUANT_BITS` variables. Nothing on the serving path used it; prompt
    reuse across requests is the radix prefix cache;
  - `--paged-batching` / `--no-paged-batching` (use `--continuous-batching` /
    `--no-continuous-batching`);
  - `--wan-vae`, `--wan-te`, `--wan-dit2` and `--video-te` (use `--video-vae`,
    `--video-text-encoder` and `--video-dit2`), and the `TS_WAN_VAE`, `TS_WAN_TE`
    and `TS_WAN_DIT2` variables: every video model reads `TS_VIDEO_VAE`,
    `TS_VIDEO_TEXT_ENCODER` and `TS_VIDEO_DIT2`;
  - the `TS_MTP_SPEC`, `TS_MTP_DRAFT`, `TS_MTP_PMIN` and `TS_MTP_DRAFT_MODEL`
    spellings of `TS_SPEC`, `TS_SPEC_DRAFT`, `TS_SPEC_PMIN` and `TS_SPEC_DRAFT_MODEL`;
  - `TS_DSV41_RETAINED_CACHE` (retained conversations follow
    `TS_RETAINED_FUSED_CACHE_MAX`),
    `TS_MTP_FOLD_CATCHUP` and `TS_MTP_FUSED_DRAFT`;
  - `TS_PREFIX_CACHE_MODE`: the block-hash prefix cache is gone and the radix tree
    is the only prefix cache;
  - the switches that restored the pure-C# `cpu` backend's previous kernels:
    `TS_CPU_QGEMM`, `TS_CPU_FGEMM`, `TS_CPU_SGEMM`, `TS_CPU_SIMD_ELEMENTWISE`,
    `DIFFUSION_CPU_LEGACY` (and its `_MOE` / `_PROJ` / `_ATTN` / `_ROUTER` forms),
    `TS_QWEN_VAE_CPU`, `TS_QWEN_TE_CPU_GEMM`, `TS_QWEN_TE_CPU_ATTN`,
    `TS_QWEN35_VENC_CPU_GEMM`, `TS_QWEN35_VENC_CPU_ATTN` and
    `TS_DIRECT_QUANT_WEIGHTS`. Hosts without AVX2 (ARM64 included) still take the
    per-row quantized matmul;
  - the per-model `TS_QWEN35_BATCHED`, `TS_GEMMA4_BATCHED`, `TS_GPTOSS_BATCHED`,
    `TS_NEMOTRON_BATCHED`, `TS_HUNYUAN_BATCHED` and `TS_QWEN35_MIGRATE` switches:
    `--no-continuous-batching` (`TS_SCHED_DISABLE_BATCHED=1`) is the one switch for
    the per-sequence path;
  - the MLX backend's switches back to earlier kernels or into measured-slower
    experiments: `TS_MLX_DISABLE_COMPILE`, the `TS_MLX_FUSED_*` family,
    `TS_MLX_GDN_BLOCKED` / `TS_MLX_GDN_NATIVE` / `TS_MLX_DISABLE_GDN_T1`,
    `TS_MLX_QWEN35_GDN_PACKED_*`, `TS_MLX_KQUANT_AFFINE`, the `TS_MLX_Q5K_*`,
    `TS_MLX_Q6K_*` and `TS_MLX_IQ*` kernel switches (the `*_MATVEC_MAX_ROWS`
    thresholds stay), `TS_MLX_PIPELINED_DECODE`, `TS_MLX_DEVICE_*`,
    `TS_MLX_BASELINE_*` and the rest listed in the startup error. MLX Q4_K / Q5_K
    weights always repack to MLX affine, which was already the default. The Gemma 4
    and Muse-Glimmer spellings of the MLX eval and materialize intervals are gone:
    every model reads `TS_MLX_EVAL_EVERY_N_LAYERS` (`TS_MLX_LOCAL_KV_MATERIALIZE_INTERVAL` went with the legacy
    Gemma 4 model and `TS_MLX_KV_MATERIALIZE_INTERVAL` with the legacy Muse-Glimmer model in 2026-11);
  - the switches that turned a retained whole-model graph or its pieces off
    (`TS_QWEN35_FD_PERSIST`, `TS_GEMMA4_FD_PERSIST`, `TS_GPTOSS_FD_PERSIST`,
    `TS_MUSE_GLIMMER_PERSIST`, `TS_DFLASH_PERSIST`, the `*_BATCHED_ARENA` switches,
    `TS_QWEN35_METAL_*` and friends), GPT OSS's decode and
    tensor-parallel switches (`TS_GPTOSS_MODEL_DECODE`, `TS_GPTOSS_FUSED_DECODE`,
    `TS_GPTOSS_TP_*`, `TS_GPTOSS_MLX_MOE_GQMM`, `TS_GPTOSS_PAGED_ATTN_MANAGED`), and the
    Qwen 3.5 and Gemma 4 switches that turned a default path off
    (`TS_QWEN35_FULL_DECODE`, `TS_QWEN35_FUSED_VERIFY`, `TS_QWEN35_TP_FUSED*`,
    `TS_G4_*`, `TS_GMTP_NO_*` and the rest). `TS_QWEN35_HOST_MOE_VERIFY` is now
    `TS_HOST_MOE_VERIFY`. The switch off Qwen 3.5's per-row verify snapshots stayed, as the workaround
    for the wide-verify divergence on `ggml_cuda`, until `Qwen35Model` itself was removed (2026-11);
  - two never-default experiments: Qwen 3.5's device-resident verify state
    (`TS_QWEN35_VERIFY_RESIDENT`, known wrong) and Gemma 4's batched paged
    speculative trunk (`TS_GMTP_BATCHED_TRUNK`, about half the speed of the fused
    linear verify). Speculation always runs on the model's linear cache;
  - `TS_BATCHED_N1_FAST_PATH` (a lone request always takes the model's fused
    single-sequence decode where the model supports it), `TS_FUSED_LAYER_PREFILL`
    and `TS_GEMMA4_FORCE_UNFUSED` (the fused layer prefill always runs where the
    backend supports it), `TS_PAGED_ATTN_KERNEL` (Mistral 3 and Hunyuan Dense run the
    native paged attention on the GGML backends and the managed one elsewhere) and
    `TS_STRUCTURED_STREAM_BUFFER` (a structured reply streams; only a `json_schema`
    reply that no grammar shapes from its first token, or that may end as something
    else than a whole object, is buffered whole);
  - `TS_RETAINED_FUSED_CACHE` and `TS_PREFIX_CHECKPOINTS`, second spellings of
    `TS_RETAINED_FUSED_CACHE_MAX=0` and `TS_PREFIX_CHECKPOINTS_MAX=0`, which turn
    end-state retention and shared-prefix checkpoints off;
  - `TS_GEMMA4_BATCHED_CAPS`: Gemma 4's batched decode (now the shared decoder
    runtime's batched graph step) always covers per-layer embeddings, shared-KV layers
    and a wrapped sliding window;
  - the direct `cuda` backend's switches back to an earlier kernel or off its CUDA
    graphs: `TS_CUDA_QMM_BATCHED` / `_VEC` / `_F16GEMM`, the `TS_CUDA_*_DP4A` family,
    `TS_CUDA_Q80_VEC` / `_MMQ` / `_MMQ2` / `_F16_DEQUANT`, `TS_CUDA_Q81_WARP`,
    `TS_CUDA_IQ2_VEC`, `TS_CUDA_BF16_MATVEC` (and its `TS_DSV4_BF16_MATVEC` spelling),
    `TS_CUDA_GQA_*`, `TS_CUDA_FLASH_PREFILL` / `TS_CUDA_FLASH2`,
    `TS_CUDA_GDN_PREFILL_SPLIT`, `TS_CUDA_PREFILL_GRAPH` / `TS_CUDA_DECODE_GRAPH`,
    `TS_CUDA_MOE_ONDEVICE`, `TS_CUDA_MOE_PREFILL_GROUPED`, `TS_CUDA_QWEN35_GDN_NATIVE`
    and `TS_TP_MOE_PREFILL_ONDEVICE`. The thresholds (`TS_CUDA_QMM_F16GEMM_MIN_ROWS` /
    `_MAX_MB`, `TS_CUDA_Q80_MMQ_MAX_ROWS`, `TS_CUDA_PREFILL_GRAPH_MAX`) and the
    diagnostics stay;
  - four more never-default experiments: the native batched GatedDeltaNet step
    (`TS_QWEN35_BATCHED_GDN_NATIVE`, never validated), the wmma Q8_0 GEMM
    (`TS_CUDA_Q8_MMA`, superseded by the MMQ kernel), on-device MoE prefill
    (`TS_CUDA_MOE_PREFILL_ONDEVICE`, 0.58x the grouped prefill) and Gemma 4's
    GEMM global attention (`TS_CUDA_GEMMA4_GLOBAL_GEMM_ATTN`);
  - model switches that turned a default path off: Qwen 3.8 Flash Next's fused attention, FFN and
    GDN switches, `TS_NEMOTRON_FLASH_DECODE`, `TS_NEMOTRON_LINEAR_RESIDUAL_FUSED`,
    `TS_NEMOTRON_MAMBA2_NATIVE_DECODE` / `_PREFILL`, `TS_NEMOTRON_MOE_PREFILL_BATCHED`,
    `TS_MUSE_GLIMMER_FUSED` / `_FUSED_CPU` / `_TP_FUSED` / `_VENC_FUSED`,
    `TS_DFLASH_FUSED`, `TS_DFLASH_BATCHED_INJECT`, `TS_DSV4_MMA_EXPERTS` / `_STAGED_EXPERTS`,
    `TS_DSV4_DSPARK_CAPTURE`, and the hyper-connection overrides `TS_DSV4_HC_NATIVE` /
    `TS_GLM_HC_NATIVE` (the backend probe decides); Muse-Glimmer's
    `TS_MUSE_GLIMMER_INGRAPH_EMBED` / `_VENC_F32` / `_GELU_TANH` overrides; two
    never-default Nemotron experiments (`TS_NEMOTRON_MOE_PREFILL_FUSED`,
    `TS_NEMOTRON_LINEAR_RESIDUAL_FUSED_PREFILL`); `TS_GLM_BATCHED_DECODE` (a second
    spelling of `TS_BATCHED_FUSED_DECODE=0`); and `TS_GLM_MTP` (the loader pages the
    NextN block in exactly when `--spec` / `TS_SPEC` will use it);
  - the placement spellings beside `--tp` / `--layer-split`: `TS_DSV41_TP` (`--tp N`
    alone selects DeepSeek V4.1's tensor parallelism), and `TS_DSV4_NGPU` /
    `TS_GLM_NGPU` (`--layer-split N` sets the GPU count; there is no all-visible-GPUs
    shorthand, and with no placement flag these executors use one device);
  - Qwen 3.8 Flash Next's retained-cache switches: its finished conversations and shared-prefix
    checkpoints are retained by the shared runtime's prefix cache;
  - more switches that turned a default path off or reached a concluded experiment:
    Qwen 3.8 Flash Next's token-graph, token-span, flash-attention, graph-id and span-state
    switches and its span-rebuild, span flash-attention cap, GDN layer cap and resident-residual
    experiments (the last known wrong); GLM 5.x's
    `TS_GLM_FA`, `TS_GLM_FUSED_LID`, `TS_GLM_TOPK`, `TS_GLM_TP_FUSED` and
    `TS_GLM_VENC_FUSED` (the backend probe decides flash attention and the fused
    lightning indexer); `TS_GGML_REUSE_COMPUTE_BUF`, `TSG_USE_FLASH_ATTN_PREFILL`,
    `TS_DISABLE_FUSED_DENSE_FFN`, `TS_ENCODER_YIELD`, `TS_GEMMA4V_FUSED`,
    `TS_GGML_FUSED_NORM_ADD`, `TS_GGML_MOE_FUSED_DECODE`, `TS_QWEN_VAE_POOL` /
    `TS_QWEN_VAE_POOL_TRIM`, `TENSORSHARP_CUDA_POOL` (`TENSORSHARP_CUDA_POOL_MAX_MB` /
    `_LARGE_MB` size the cache) and the `TS_EMBEDDING_Q8_F32` experiment;
    `TS_VRAM_HEADROOM_MB=0` now means no headroom rather than switching the VRAM
    budget policy off;
  - `TS_JSON_GRAMMAR` and `TS_JSON_FORCE_OPEN`: `json_object` / `json_schema` always
    decode under the JSON grammar, and a schema the grammar cannot express still falls
    back to the first-token constraint;
  - the per-family drafter paths `TS_DSV4_DSPARK`, `TS_QWEN35_DFLASH`,
    `TS_MUSE_GLIMMER_DFLASH` and `TS_NEMOTRON_DFLASH`: `--draft-model` (or
    `TS_SPEC_DRAFT_MODEL`) names every drafter, and the server no longer copies it into
    them;
  - the switches between the paths of Qwen-Image-2.1's companions and their diagnostics:
    `TS_QWEN_VAE_GPU`, `TS_QWEN_VAE_FUSED`, `TS_QWEN21_VAE_FUSED`, `TS_QWEN21_VAE_ATTN`,
    `TS_QWEN_VAE_CONV_TILE_BYTES`, `TS_QWEN_VAE_FUSED_IM2COL_BUDGET`,
    `TS_QWEN21_VAE_TRACE`, `TS_QWEN_VAE_PROFILE`, `TS_QWEN_VAE_POOL_TRACE`,
    `TS_QWEN_TE_FUSED`, `TS_QWEN_TE_CPU_MATMUL`, `TS_QWEN21_TE_PRESCALE`,
    `TS_QWEN_TE_TRACE_DIR`, `TS_QWEN_TE_TRACE_LAYER`, `TS_QWEN_TE_PROFILE` and
    `TS_QWEN21_VISION_FUSED`. The VAE runs its whole-VAE graph on `ggml_cuda` and
    `ggml_metal`, per convolution on `ggml_cpu` and `ggml_vulkan`, and in managed code on
    `cpu`, with fixed im2col limits (1 GiB per device convolution before it is split into
    bands, 2 GiB of scratch in the whole-VAE graph); the Qwen3-VL-8B text encoder runs its
    fused trunk graph on every GGML backend and, on `cpu`, projects through the 8-bit
    integer GEMM (the packed F32 GEMM and the older activation pre-scaling are gone); its
    vision encoder takes the fused path on `ggml_cuda` and the per-block path elsewhere.
    The run's `[diffusion]` line still reports each phase's seconds.
- **Rebuild the native library with the managed code.** The managed code no longer
  probes for exports an older `GgmlOps` lacked, and several native entry points were
  merged: `TSGgml_Dsv4LoadModel` now takes the DSpark drafter path and the routed-MoE
  tensor-parallel degree itself (the `Dsv4LoadModelDspark` / `Dsv4LoadModelParallel`
  variants are gone), and `TSGgml_Qwen4ExpTokenSpan` replaces its `Ex` / `Qsa`
  variants. `TSGgml_Dsv4Reset` is gone (`TSGgml_Dsv4ResetChecked` reports a reset the
  slot refused), as are the owner-0 `TSGgml_Qwen35ModelVerify`,
  `TSGgml_Qwen35CommitStateSnapshot`, `TSGgml_Qwen35FetchStateSnapshot` and
  `TSGgml_Qwen35DrainDeviceState` exports (their `*Owned` forms remain). A `GgmlOps`
  built from an earlier revision fails to load a model with a missing-entry-point error. (The `TSGgml_Dsv4*` exports were
  later removed with DeepSeek V4.1's native engine in stage S11.)
- **Qwen 3.5 / 3.6: a request joined mid-decode keeps its recurrent state.** A request
  that was decoding alone when a second one arrived moved to the batched decode without
  the recurrent state of its last solo step, and decoded the rest of its reply 1.4-2.8
  max |Δlogit| away from decoding alone (Qwen3.5-9B, Metal): fluent text, different
  tokens. Such replies now match decoding the request alone.
- **The server reports every option mistake as a configuration error.** A malformed
  `--kv-cache-dtype`, `--spec-draft`, `--n-cpu-moe`, `--gpu-device` or
  `--prefill-chunk-size` value, a missing `--draft-model` file, or a removed
  speculation variable aborted the server with a stack trace (exit code 134). It now
  prints one `Configuration error:` line and exits 1, as the CLI already did.
- **Queue-position stream events are gone.** Streaming responses no longer carry the
  `queue_position` / `queue_pending` chunks, which a no-op queue could never emit
  anyway; `/api/queue/status` reports the engine's live load.
- **Ollama's deprecated `/api/embeddings` is no longer served** (it answers 404).
  Embedding servers keep OpenAI `/v1/embeddings` and Ollama `/api/embed`, which
  takes `input` (a string or an array) where the old route took one `prompt`.

Already in `v2026.09.01`; relevant when upgrading from `v3.4.0.0` or earlier:

- **Radix prefix cache on by default.** Prompt reuse goes through the engine's
  Radix tree; `--no-prefix-cache` / `TS_SCHED_PREFIX_CACHE=0` turns reuse off.
  The earlier block-hash sharing has since been removed (see above).
- **Qwen 3.5/3.6: outputs after an image change.** Tokens after an image are now
  generated at Qwen-VL's compressed M-RoPE positions (KV index plus the per-sequence
  rope delta, as HF and SGLang do) instead of at the absolute KV index, so replies to
  image prompts differ from earlier builds and match a correct implementation. Follow-up
  turns after an image reuse the cache again (98% of the prompt, 0.13 s to the first token
  on Metal instead of about 1.1 s). Saved Qwen 3.5 shared-prefix checkpoint files move to
  format version 2; a version-1 file is ignored with a warning and rewritten. The native
  library must be rebuilt with the managed code. Details in the
  [Qwen 3.5 card](models/qwen35.md#positions-after-an-image-the-m-rope-delta).

<a id="tensoragent-and-ios"></a>

### TensorAgent: mobile and desktop

TensorAgent is a .NET MAUI application for iOS/iPadOS, macOS and Windows that runs the TensorSharp engine locally. It links the native GGML library as an iOS `.xcframework`, uses `ggml_metal` on physical devices, and shares the host-neutral chat pipeline (`TensorSharp.Chat`) with the CLI and server. The Apple targets (the iOS app and the Mac app) are enabled with `TensorSharpAppleTargets=true`; it is not a separate numerical backend or a remote inference service.

The app includes on-device model downloads, saved conversations, attachments, dictation, Agent Skills, bounded in-process agent tools, and an "Ask TensorAgent" share extension that turns text, links, web pages, images, movies, audio, PDFs, and documents shared from other apps into an unsent chat draft. iOS does not support ASP.NET Core runtime hosting or child processes, so TensorAgent uses an in-process loopback server and runtime-backed shell/Python/JavaScript integrations. What it shares with the desktop is the API, not the page: the app ships its own phone-shaped UI bound to the same `WebUiChatService` and `SkillsService` routes.

Three phone-specific constraints shape the current implementation:

- **The screen goes away mid-answer.** Generation is owned by a host-side manager rather than the WebView, because WebKit suspends a page whose view has left the window. A turn keeps generating while the user moves between the app's own screens, and it survives an app switch: iOS forbids background GPU work, so generation pauses while the app is not frontmost and resumes when it returns, and the page re-attaches to the turn.
- **The first message of a launch would otherwise pay for the whole shared prefix.** The model state at the end of the prompt every chat shares is checkpointed to disk per model (`IPrefixCheckpointStore` / `PrefixCheckpointFileStore`) and restored at admission, so a launch's first message costs a restore rather than a full prefill.
- **iOS jetsam kills without a stack or a message.** `EngineMemoryPolicy` sizes what the engine holds against what jetsam actually charges — wired file pages count against the device, not the process — and a memory warning releases what only serves the next request's speed.

Other current behaviour:

- **Devices.** iPhone and iPad, arm64 only, iOS 17.0 or later. The app adopts the UIKit scene lifecycle with a single window, which fixed a launch crash when it is built with the iOS 27 SDK; the recorded physical-device run is on iOS 26.6.1.
- **Speculative decoding is on by default** in the app, unlike the desktop hosts: the Gemma 4 E4B and 12B entries use their draft head when it has been downloaded, and otherwise the app selects n-gram speculation. A change to the setting applies to the running engine from the next reply; a `TS_SPEC` / `TS_SPEC_TYPE` set in the launch environment still wins.
- **Sub-agents have a switch.** Tool-capable chats are offered the delegation tools while Settings > Sandbox > "Sub-agents" is on (the default, with the host's default limits); off withholds the tools and the coordination prompt from the next message, as `--no-multi-agent` does on the server. The phone page shows no agent panel, and no on-device measurements are published.
- **Desktop hosting.** When `TensorAgent.Core` runs on macOS, Linux, or Windows, `AgentExecutionMode.Auto` runs code as native processes under the OS sandbox instead of the embedded interpreters, and refuses a network-enabled launch while a `networkHosts` allow-list is set, because a process sandbox cannot enforce it.
- **The desktop app.** The same project builds TensorAgent for the Mac (Mac Catalyst) and for Windows (WinUI, with bounded Debug/Release validation on Windows x64 on 2026-10-01). The Mac app ships the desktop engine library, runs the model's code as Seatbelt-confined processes, keeps the engine's desktop memory defaults, and holds off App Nap while the model works. Measured on an M5 Pro with Gemma 4 E2B, its decode rate is within 3% of the same host code on CoreCLR, and a turn's first token comes about 60 ms later, because .NET runs Mac Catalyst apps on Mono.
- **Windows coverage.** The 2026-10-01 Debug/Release check used an i7-11800H, 32 GiB RAM, RTX 3080 Laptop GPU (16 GiB) and .NET SDK 10.0.204 against unchanged upstream ggml `353b63b439f27ab2cc19dac97ab1681ba6d2d084`. It covered WebView uploads, saved/recovered conversations, cancellation, PowerShell, Python artifacts and synthetic vision with Gemma 4 12B QAT UD-Q4_K_XL on CUDA. The managed suite passed 895 tests with 177 explicit skips; the skipped scenarios are not passes. Catalog downloads, native dialogs/camera, audio/video generation, other models/backends and a long soak were not verified. The [app guide](../TensorAgent/README.md#on-windows) records the detailed checks and measurements.
- **CI.** PR CI checks the app's project, Info.plist, entitlements, share extension, and native export manifest through `InferenceWeb.Tests`; it does not run `TensorAgent.Tests` or build MAUI app heads. The release workflow packages desktop apps, and the separate on-demand `knowledge-pdf-portable.yml` exercises managed OCR on Windows/Linux. Workflow configuration is not evidence of a successful run; unavailable models and devices remain explicit validation gaps.

See the [TensorAgent README](../TensorAgent/README.md) for build, simulator, device, packaging, and test instructions, including the measured numbers behind those three points.

## Status matrix

Where every area actually stands, with the per-architecture exceptions the
README's summary leaves out.

| Area | Status |
|---|---|
| Personal knowledge | Local originals and versioned sources; TensorAgent file/folder/chat-snapshot import, previews and per-chat selection; opt-in standalone `/api/knowledge` and scoped inference requests. BM25, optional embeddings and bounded model ranking; explicit media/PDF/Office extraction limits. See the [guide](knowledge-system.md). |
| Active-turn steering | Text generation in TensorAgent, standalone browser chat and the interactive CLI accepts new user guidance, preserving partial output before resuming; completed tool actions remain. See [usage](../USAGE.md). |
| Embedding models | BERT/XLM-R sentence encoders plus EmbeddingGemma 2 text/code and optional media projector; 8192-token window and 768/512/256/128 dimensions for EmbeddingGemma 2. Six direct/native CPU/MLX/CUDA paths, dedicated `--embeddings` service, OpenAI/Ollama APIs. Numerical and performance limits: [guide](embeddings.md). |
| Model families | The [family matrix](supported_models.md) maps checkpoints to input types, thinking, tools and drafting. [Model cards](models/README.md) cover text and vision, DiffusionGemma, image and video generation, Whisper, Kokoro and ACE-Step. Use `deepseek41` for DeepSeek V4.1. The older `deepseek4` loader was removed. |
| Inference hosts | CLI, interactive REPL, ASP.NET Core Web UI and [HTTP APIs](../TensorSharp.Server.Host/API_EXAMPLES.md) for Ollama, OpenAI Chat Completions and Responses, Anthropic Messages and [Jev decisions](models/jev.md) with DiffusionGemma. |
| TensorAgent app | TensorAgent targets iOS/iPadOS, and the same project builds a Mac app (Mac Catalyst: the desktop engine library, Seatbelt-confined processes, measured) and a Windows app (bounded Debug/Release chat, synthetic vision and tool checks on Windows x64; image/audio/video generation unverified). On the phone it links GGML as an iOS `.xcframework`, and uses `ggml_metal` on physical devices. It shares the host-neutral chat pipeline (`TensorSharp.Chat`) but serves its own phone-shaped page from an in-process loopback host, because iOS has neither an ASP.NET Core runtime pack nor child processes. It runs on iPhone and iPad (arm64, iOS 17.0 or later). A turn survives the app leaving the screen (generation pauses while the app is not frontmost and resumes when it returns), speculative decoding and sub-agent delegation are on by default, the shared-prompt prefix checkpoint is persisted per model so the first message of a launch costs a restore instead of a full prefill (measured on iPhone 17 Pro Max with Qwen3.5 9B: a 54 s cold first message becomes a 1.2 s warm-up and a ~0.6 s first message), and the engine's memory policy is sized against what iOS jetsam actually charges. See [TensorAgent](../TensorAgent/README.md). |
| Backends | Pure C# CPU, direct CUDA/cuBLAS (`cuda`), MLX Metal (`mlx`), GGML CPU, GGML Metal, GGML CUDA, GGML Vulkan. DeepSeek V4.1 runs on the shared decoder runtime on every backend; full-weight tests cover specific `ggml_cuda` and `ggml_vulkan` configurations. `ggml_cpu` and `cpu` are correctness and portability paths rather than serving ones. Wan runs on the GGML backends and direct `cuda` / pure-C# `cpu`, but not MLX. MiniMax-H3 has six native/direct CPU, CUDA and MLX routes. LTX maps `ggml_cuda` / `cuda` to its owned CUDA path, `ggml_metal` / `mlx` to MLX, and `ggml_cpu` / `cpu` to direct CPU; it refuses Vulkan, and its multi-GPU paths are the denoiser's `--layer-split N` stages or `--tp N` shards on `cuda`. Qwen-Image-2.1 runs on the GGML backends and a complete pure-C# `cpu` pipeline (single process; no tensor parallelism), and Bonsai2 needs a single-device GGML backend. Qwen 3.8 Flash Next refuses `mlx` up front, naming `ggml_metal` instead. GLM-5.3-Flash runs on the shared decoder runtime on every backend, `mlx` included (synthetic fixtures only), multi-node `ggml_cuda` included; GLM-5.2 and GLM-5.3 keep their native executor and managed per-op path. Muse Spark's native whole-model executor is the default on `ggml_cuda` / `ggml_vulkan`, with full-model measurements on CUDA only; its `--tp N` runs the native executor on `ggml_cuda` and the per-op path on `ggml_vulkan`, `TS_MUSE_SPARK_NATIVE=0` selects the per-op path, and its layer split and `--tp N` need `ggml_cuda` / `ggml_vulkan`. |
| Release builds & CI | Tagged releases build self-contained CLI/server archives for Windows x64 (CPU/CUDA), Linux x64 (CPU/CUDA), and macOS arm64, and package TensorAgent Mac (DMG/PKG/ZIP) and Windows x64 CPU/CUDA (MSI/ZIP). The experimental `linux-arm64-cuda13-GB10` archive builds on a hosted ARM64 runner without a GPU; historical GB10 hardware numbers do not certify the current code ([build guide](../DEVELOPMENT.md#gb10--dgx-spark-build-container-experimental)). PR CI runs `InferenceWeb.Tests` CPU correctness, the GB10 container gate, and an engine-comparison smoke on self-hosted CUDA; it does not run `TensorAgent.Tests` or build MAUI heads. A separate on-demand workflow checks managed PDF OCR on Windows/Linux. NuGet packaging follows `eng/verify-packages.ps1`, which now includes `TensorSharp.Knowledge`. Configured workflows are not passing validation; assets and packages depend on their specific tags. |
| Multimodal | Use the [input matrix](models/README.md) to match a model with its projector. Gemma 4 and LFM3-Omni accept images, video and audio. Sophon-Realtime accepts speech, and v2 29B images too; it and LFM3-Omni speak their replies and hold live conversations. Muse-Glimmer 1.5 adds timed video to the image support in 1.0. Public Nemotron Omni projectors lack the Parakeet audio tower. DiffusionGemma accepts images but rejects audio and `video_url`. [Qwen-Image](models/qwenimage21.md) and [MiniMax-H3-Image](models/minimax-h3-image.md) generate and edit images. [LTX 2.5](models/ltx-2.5.md) and [MiniMax-H3](models/minimax-h3.md) generate stereo audio at 48 and 32 kHz respectively with video. [Wan](models/wan.md) produces silent video. |
| Continuous batching | vLLM-style paged KV cache, a Radix prefix cache that is on by default (`--no-prefix-cache` / `TS_SCHED_PREFIX_CACHE=0` turns off all reuse; `--spec` leaves it on) on the Qwen 3.5-family, Gemma 4, GLM 5.x, Qwen 3.8 Flash Next, DeepSeek V4.1, GPT OSS, Mistral 3, Hunyuan Dense, Muse-Glimmer, Muse Spark and Nemotron-H but not DiffusionGemma or the media models, shared-prefix checkpoints (the state at the end of the prompt every conversation shares is cloned into each new chat, so a new chat re-prefills only its own message; Gemma 4, Qwen 3.5/3.6, Qwen 3.8 Flash Next and Muse Spark on GGML, and a host can persist a Gemma 4 or Qwen 3.5-family one across process restarts via `IPrefixCheckpointStore`), iteration-level scheduler (default on; opt-out `--no-continuous-batching`). The paged pool is host-resident, so it buys memory efficiency and prefix reuse rather than throughput that scales with concurrency. GLM-5.2 and GLM-5.3 (`glm-dsa`) serve through their own native per-sequence slots on the same engine — a compressed MLA cache row per token has no paged layout to page — and adds a default-on batched fused decode (set `TS_BATCHED_FUSED_DECODE=0` to use serial fused decode; 1.81x aggregate at 4 concurrent requests). GLM-5.3-Flash on the shared runtime uses the runtime's per-request slots (batched decode of any width) and prompt-end checkpoints. Qwen 3.8 Flash Next uses per-sequence state holders for the same reason — its GatedDeltaNet, PLE and indexer state has no paged layout either. Muse Spark's native executor serves from per-sequence F16 KV slots as well: decode is batched across them, new text prompts that arrive together are prefilled in one graph, and a finished slot is donated to the request that continues its conversation. |
| Speculative decoding | On CLI/server, use `--spec` for an available embedded head, `--draft-model` for a matching companion (enables speculation), or `--spec --spec-type ngram` for prompt lookup on supported models. Presets can set these options. Gemma 4 and Flash Next use separate heads. Muse-Glimmer 1.0/1.5 use DFlash/DFlash 2, and DeepSeek V4.1 uses DSpark. With DFlash on one `ggml_cuda` or `cuda` device, a lone Muse-Glimmer text request can reuse repeated text as a draft. See [model-specific options](supported_models.md) and [verification](speculative_decoding.md). Speed and token agreement depend on the workload and numerical path. |
| Tensor parallelism and layer split | `--tp N` shards tensors within a layer. `--layer-split N` assigns whole layers to devices. Some families allow a hybrid. Add `--tp-node-id` and `--tp-peers` for supported multi-node placements. DeepSeek V4.1, GLM-5.3-Flash and Flash Next support multi-node `ggml_cuda` with different placement and drafting limits. See the [multi-node guide](multi-node-inference.md) for Qwen, Mistral and other stage executors and the [Muse Spark comparison](perf/muse-spark-vs-llama-cpp.md) for local placement measurements. |
| Agent Skills | 17 bundled packs; 15 statically admitted on iOS. Native `find-skills` search/inspect/install with network permission and same-request immutable inspection; install requires a writable registry. Marketplace model samples passed 3/4 full tasks, not blanket compatibility. See [guide](agent_skills.md). Skill directories come from `--skills-dir` / `TS_SKILLS_DIR`; without either, from every existing `.agents/skills` directory from the working directory up to the Git root (nearest first), then the `skills` folder beside the binary. On the server that folder is also the `POST /api/skills` runtime-install directory: it is always scanned first (ahead of the `.agents/skills` roots, and kept even with `--skills-dir` / `TS_SKILLS_DIR`), so it wins a name clash; the CLI has no install directory. Selected per request with `"skills": [...]` on `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat/ollama` (Ollama) and `/api/chat` (Web UI), or with `--skill` on the CLI. Tool-capable families, including Qwen 3.8 Flash Next (`qwen4exp`), receive metadata and activate instructions through built-in `skills_list` / `skills_read` calls answered in process; the caller's own tools are still returned to it. Script execution (`skills_run`) is off unless `--skills-allow-exec` is passed; `.sh` scripts run with `bash`. Mistral 3 and families without a parsable tool protocol instead receive selected skill bodies inline and are not offered skill/code tools. The Playwright browser skill (`TensorAgent/skills/playwright`) drives a browser through `skills_run` rather than a screen or mouse tool; it needs Node.js/npm (the host's install, or one the agent installs into the session's `$HOME/.local/bin` with network access) plus the explicit script, network and install opt-ins, has model-driven workflow validation on macOS arm64 and a separate Windows native-runtime probe for synthetic login/session and headed-window behavior; the Windows probe does not establish model-driven task completion. The Playwright skill is left out of TensorAgent's iOS app bundle, which cannot run it ([guide](playwright_agent.md)). |
| Agentic code work | Optional `--code-exec` offers `read_file`, atomic `apply_patch` (every change to an existing file), `write_file` for new files (it refuses an existing path unless the model sends the undeclared `overwrite: true`), and `shell` inside the same bounded model-to-tool loop. Web/CLI chats keep a session workspace; an OpenAI, Anthropic or Ollama request that asks for skills (the only way it gets the code tools) gets a private workspace across internal repair rounds and loses it after the response. Artifacts are captured for download. The loop runs in process on the one loaded model, while on the CLI and server shell commands and skill scripts run as child processes (confinement is in the Sandboxing row); sub-agents (next row) are the only delegation, and there is no per-command approval workflow. |
| Sub-agents | Bounded, model-selected delegation, on by default on the Web UI `/api/chat` and on `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat/ollama` for a request that sends `"multi_agent": true`, and in TensorAgent (a "Sub-agents" switch in Settings, on by default; no agent panel on the phone page); the CLI has none. Eligible families are those that render tool declarations and have a tool parser — not Mistral 3, Hunyuan Dense or DiffusionGemma — with no model-size gate. Children run on the same loaded model and are read-only by default (`explorer` and `reviewer` always; `worker` gets the parent's mutable tools only with `--agents-allow-worker-tools`); host tool calls within one request tree run one at a time, and each child copies rather than shares KV state, restoring the parent's checkpointed shared prefix. `--no-multi-agent`, `TS_NO_MULTI_AGENT` or a Web UI request's `"multi_agent": false` turns it off, and `--agents-max-*` / `--agents-timeout` bound it. No latency, quality or delegation-rate measurements are published. [Guide](multi_agent.md). |
| Sandboxing & permissions | Code execution and skill scripts are off by default. macOS uses Seatbelt and Linux requires `bwrap` 0.12.0+; required mode refuses when confinement is unavailable. Windows code execution requires explicit `--code-exec-unconfined`, while Windows skill scripts require explicit `--skills-sandbox preferred` to accept job-object-only containment. Script network, code network, and host-performed package installation are separate opt-ins. |
| Server model scope | One explicitly selected model per process. `--model` accepts GGUF or a supported local [Qwen4 Safetensors snapshot](models/qwen4.md). Pass a matching projector via `--mmproj` for supported media inputs. [Embedding serving](embeddings.md) uses a dedicated process. |
| Observability | Per-turn logs, queue status and KV-cache reuse metrics. The CLI and server can opt into [OpenTelemetry](../examples/opentelemetry/README.md) for traces, metrics and logs. Exporting prompts and outputs requires a separate opt-in. |

## Make It Fast

The short version is:

1. Pick a step-distilled checkpoint for Wan. For eight-step Qwen-Image generation, use the explicitly declared [Turbo variant](models/qwenimage21.md#qwen-image-21-turbo). For base Qwen-Image-2.1 drafts, use `--width 1024 --height 1024` or `--diffusion-steps 25`, or a step-distillation LoRA plug-in from `config/lora/` (4–8 steps).
2. Match the backend to the hardware: `ggml_cuda` for NVIDIA, `ggml_metal` for Apple Silicon and iOS, and `ggml_cpu` for native CPU.
3. Reduce resolution or frame count before changing advanced flags. MiniMax-H3 requires `--cfg 1.0` and defaults to 20 steps; fewer base steps trade quality for speed and are not a distilled recipe. For 8 or 4 steps on FL2VA, add a LightX2V [Turbo plug-in](models/minimax-h3.md#turbo-plug-ins) (`--lora config/lora/minimax-h3-fl2v-turbo-8step.json`), which fixes the step count to its recipe. LTX keeps its fixed two-stage schedule; lowering output size also lowers the first pass and can hurt face/hand detail.
4. For text workloads, try speculative decoding, CPU MoE offload, or `--tp N` only when the model and workload benefit.

For current published measurements and caveats, read [Benchmarks](benchmarks.md). Implementation details are in the [ggml_metal technical note](perf/metal-vs-llama-cpp.md), [model cards](models/README.md), [feature guide](../FEATURES.md), and [environment-variable matrix](env_var_feature_matrix.md).

## Where details live

- [Getting started](../README.md#quick-start) — first run and backend selection.
- [Compute backends](../USAGE.md#compute-backends) — capabilities, build requirements, and fallbacks.
- [Agent Skills and agentic work](agent_skills.md) — skills, tools, workspaces, and security.
- [Sub-agents](multi_agent.md) — delegation tools, roles, limits, and KV prefix sharing.
- [Personal knowledge](knowledge-system.md) — collections, chat imports, extraction coverage, citations, HTTP API and validation limits.
- [TensorAgent](../TensorAgent/README.md) — iOS application architecture and verification.
- [Development guide](../DEVELOPMENT.md) — project layering and native builds.
