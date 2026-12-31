// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Host.Hosting
{
    /// <summary>
    /// Informational entry points that print and exit before the web host is
    /// built: the full usage page (shown for a bare <c>TensorSharp.Server.Host</c>
    /// invocation or <c>--help</c>) and the Vulkan GPU listing
    /// (<c>--list-gpus</c>). Kept out of <see cref="ServerOptionsBuilder"/> so
    /// the option parser stays pure and testable.
    /// </summary>
    public static class ServerUsage
    {
        public static bool IsHelpRequested(string[] args)
        {
            if (args == null)
                return false;
            foreach (string a in args)
            {
                if (string.Equals(a, "--help", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(a, "-h", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(a, "-?", StringComparison.Ordinal) ||
                    string.Equals(a, "/?", StringComparison.Ordinal))
                {
                    return true;
                }
            }
            return false;
        }

        public static bool IsListGpusRequested(string[] args)
        {
            if (args == null)
                return false;
            foreach (string a in args)
            {
                if (string.Equals(a, "--list-gpus", StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Print the Vulkan devices ggml-vulkan can see (index + adapter name) so the
        /// operator knows what to pass to <c>--gpu-device</c> on multi-GPU hosts.
        /// Enumerating spins up the Vulkan instance but no backend/device state.
        /// Mirrors the CLI's <c>--list-gpus</c>.
        /// </summary>
        public static void PrintVulkanGpus(TextWriter writer)
        {
            int count = TensorSharp.GGML.GgmlBasicOps.GetVulkanDeviceCount();
            if (count <= 0)
            {
                writer.WriteLine("No Vulkan devices found. Ensure the native GGML bridge is built with Vulkan support " +
                    "(TensorSharp.GGML.Native/build-windows.ps1 --vulkan) and a Vulkan driver is installed.");
                return;
            }

            writer.WriteLine($"Vulkan devices ({count}):");
            for (int i = 0; i < count; i++)
            {
                writer.WriteLine($"  {i}: {TensorSharp.GGML.GgmlBasicOps.GetVulkanDeviceDescription(i) ?? "(unknown)"}");
            }
            writer.WriteLine("Select one with: --backend ggml_vulkan --gpu-device <index>");
        }

        /// <summary>One option entry on the usage page.</summary>
        private readonly record struct OptionHelp(string Flag, string Description, string Example);

        // Grouped to match the option passes in Program.cs / ServerOptionsBuilder.
        // Keep flags in sync with ServerOptionsBuilder.ParseArgs and its
        // SuggestFlagCorrection known-flag list.
        private static readonly (string Section, OptionHelp[] Options)[] Sections =
        {
            ("Model", new[]
            {
                new OptionHelp("--model <path>",
                    "GGUF model or local Qwen4 Hugging Face safetensors snapshot to host at startup. " +
                    "Inference uses the model selected at startup.",
                    "--model C:\\models\\gemma-4-E4B-it-Q8_0.gguf"),
                new OptionHelp("--mmproj <path|none>",
                    "Multimodal projector: an mmproj GGUF, or - for the Gemma 4 family - a HuggingFace " +
                    ".safetensors shard holding the vision tower, for checkpoints published without an mmproj " +
                    "(diffusiongemma-26B-A4B-it), or Sophon-Realtime's ear (ear/ear.safetensors, which speaks with the " +
                    "talker/ folder beside it and, for the 4B, voices/). A bare filename is resolved next to the model; 'none' disables " +
                    "it. An omni model with its projector also holds live spoken conversations on /v1/realtime. Requires --model. Default: none — pass the matching projector explicitly.",
                    "--mmproj mmproj-gemma-4-E4B-it-Q8_0.gguf"),
                new OptionHelp(TensorSharp.Runtime.ChatTemplateFile.Flag + " <path>",
                    "Jinja chat template file that replaces the model's GGUF template (tokenizer.chat_template), as " +
                    "llama.cpp's --chat-template-file does: for a repository's corrected chat_template.jinja, or a GGUF " +
                    "converted without one. Parsed at startup; a file this engine cannot parse is a configuration " +
                    "error. Used even for families TensorSharp normally renders with its own renderer. Only the " +
                    "template text changes: output parsing, tool-call parsing and BOS handling stay the model " +
                    "family's. Applies to the --model file only (a model loaded later through " +
                    "/api/models/load keeps its own), so it requires --model. Default: the GGUF's template.",
                    TensorSharp.Runtime.ChatTemplateFile.Flag + " chat_template.jinja"),
                new OptionHelp("--embeddings",
                    "Host a GGUF embedding encoder instead of a chat model. Exposes /v1/embeddings and /api/embed. " +
                    "Requires --model; supports cpu (pure C#, no native libraries), ggml_cpu, ggml_metal, and ggml_cuda. Chat prefix warmup is skipped.",
                    "--model snowflake-arctic-embed-l-v2.0-q8_0.gguf --embeddings --no-webui"),
                new OptionHelp("--embedding-threads <N>",
                    "CPU threads for the embedding encoder. Requires --embeddings; default: backend chooses.",
                    "--embedding-threads 8"),
                new OptionHelp("--embedding-context-size <N>",
                    "Maximum tokens per embedding input. Requires --embeddings; default: model context length.",
                    "--embedding-context-size 8192"),
            }),
            ("Network", new[]
            {
                new OptionHelp("--port <N>",
                    $"TCP port to listen on (1-65535). Default: {ServerHostingOptions.DefaultPort} (PORT env var overrides). On macOS, port 5000 is " +
                    "taken by the AirPlay Receiver in Control Center, so pick another port or turn that off.",
                    "--port 8080"),
                new OptionHelp("--host <address>",
                    "Interface to bind. Default: 0.0.0.0 — every interface, so the server is reachable from other " +
                    "machines and from outside a container. Use 127.0.0.1 to restrict it to this machine " +
                    "(HOST env var overrides).",
                    "--host 127.0.0.1 --port 8080"),
                new OptionHelp("--urls <urls>",
                    "Full listen URL(s), semicolon-separated, for cases --port/--host cannot express (HTTPS, or " +
                    "binding several endpoints at once). Overridden by --port/--host when both are given; falls back " +
                    "to the ASPNETCORE_URLS env var.",
                    "--urls \"http://0.0.0.0:8080;https://0.0.0.0:8443\""),
                new OptionHelp("--no-webui",
                    "Do not serve the bundled web UI; GET / answers the plain liveness text instead. All HTTP API " +
                    "endpoints (including /uploads) stay up. Default: UI on (TS_NO_WEBUI env var overrides).",
                    "--no-webui"),
                new OptionHelp("--no-prefix-cache",
                    "Disable runtime prefix reuse, startup prompt preparation, and persistence between " +
                    "launches. Radix KV caching is enabled by default. The server forwards its shared prompt once at startup and saves the result, so " +
                    "the first message of a process costs the same as any other (measured 21.8s -> 0.7s on an agent " +
                    "configuration); the price is that the first launch after a prompt, skills or model change does " +
                    "not open its port until that finishes. Files live beside the binary in prefix-cache/ " +
                    "(TENSORSHARP_PREFIX_CACHE_DIR env var moves them). Turn this off for a read-only disk, when " +
                    "startup latency matters more than first-token latency, or to rule a restored state out while " +
                    "diagnosing a wrong answer.",
                    "--no-prefix-cache"),
                new OptionHelp(PrefixCacheIsolationOption.Flag + " <mode>",
                    "Who starts from what a conversation computed past the shared system prompt and tools. shared: every " +
                    "request whose prompt begins the same, so a document asked about in another conversation is not " +
                    "computed again. lineage: only that conversation's own later requests. strict: on the stateless API " +
                    "routes nobody at all. Answers never hold another conversation's text, but under shared how soon one " +
                    "starts tells whether someone sent the same text before: choose lineage where the people who use " +
                    "the server must not learn that of one another. Default: shared (TS_PREFIX_CACHE_ISOLATION env var " +
                    "is read where the flag is absent).",
                    PrefixCacheIsolationOption.Flag + " lineage"),
            }),
            ("Compute backend", new[]
            {
                new OptionHelp("--backend <type>",
                    "Compute backend: cpu, cuda, mlx, ggml_cpu, ggml_metal, ggml_cuda, or ggml_vulkan. " +
                    "Default: auto - ggml_metal on macOS; elsewhere ggml_cuda when this build has CUDA and the driver " +
                    "reports a usable CUDA device, else ggml_cpu. The startup log names the choice and why (BACKEND env " +
                    "var overrides).",
                    "--backend ggml_vulkan"),
                new OptionHelp("--gpu-device <N>",
                    "Vulkan device index for the ggml_vulkan backend on multi-GPU hosts (e.g. an integrated Intel GPU " +
                    "next to a discrete NVIDIA one). Default: 0 (TS_GGML_VULKAN_DEVICE env var overrides).",
                    "--backend ggml_vulkan --gpu-device 1"),
                new OptionHelp("--list-gpus",
                    "List the Vulkan devices ggml-vulkan can see (index + adapter name) and exit.",
                    "--list-gpus"),
            }),
            ("Model placement (multi-GPU serving)", new[]
            {
                new OptionHelp("--tp <N>",
                    "Use tensor parallelism across N local GPUs: shard supported weight tensors and combine " +
                    "their results on every token. Applies to supported architectures on cuda, ggml_cuda, and " +
                    "ggml_vulkan. Unsupported architectures/backends are refused; this option never selects a layer split. " +
                    "Use --layer-split for whole-layer placement, or both together for hybrid placement " +
                    "(--layer-split P stages of --tp T GPUs each, T x P GPUs; architectures on the shared decoder runtime). " +
                    "Default: TENSORSHARP_TP_DEGREE or 1; the CLI overrides the environment.",
                    "--backend ggml_cuda --tp 2"),
                new OptionHelp("--layer-split <N>",
                    "Place contiguous runs of whole layers across N local GPUs. This increases capacity; " +
                    "it does not shard weight tensors or promise faster decoding. Requires an architecture with " +
                    "layer placement on the chosen backend (ggml_cuda/ggml_vulkan, or cuda for supported families). Unsupported combinations " +
                    "are refused. Add --tp-node-id/--tp-peers for multiple nodes with a supported stage executor " +
                    "(DeepSeek V4.1 on ggml_cuda, Mistral 3 on ggml_cuda/ggml_vulkan, Qwen 3.5 on cuda/ggml_cuda/ggml_vulkan); " +
                    "--layer-split 1 runs one stage per node. With --tp T above 1 each stage is a T-GPU tensor-parallel group, " +
                    "in one process or on each node. Across nodes on the shared decoder runtime (Qwen 3.5, Mistral 3) every " +
                    "node sets its own --layer-split and --tp, so nodes with different GPU counts form one pipeline, layers " +
                    "split by each node's GPU memory; other executors need the same --layer-split and no --tp on every node. " +
                    "Default: TENSORSHARP_LAYER_SPLIT_DEGREE or 1; the CLI overrides the environment.",
                    "--backend ggml_cuda --layer-split 2"),
                new OptionHelp("--tp-node-id <N>",
                    "This node's 0-based ID for multi-node tensor parallelism or layer splitting over TCP. The server can " +
                    "only be node 0 — the driver that owns sampling and serves HTTP; start every other node as a " +
                    "worker with TensorSharp.Cli using the same model, backend, and --tp-peers list. Requires " +
                    "--tp-peers. Default: none — single-node (TENSORSHARP_TP_NODE_ID supplies the default).",
                    "--tp 2 --tp-node-id 0 --tp-peers 192.168.1.10:9500,192.168.1.11:9500"),
                new OptionHelp("--tp-peers <list>",
                    "Comma-separated host:port (or [IPv6]:port) list of ALL nodes in the cluster, ordered by node ID; " +
                    "every node passes the identical list. Requires --tp-node-id. Default: none " +
                    "(TENSORSHARP_TP_PEERS supplies the default).",
                    "--tp-peers 192.168.1.10:9500,192.168.1.11:9500"),
            }),
            ("Generation defaults (pinned values also override requests — see --sampling-precedence)", new[]
            {
                new OptionHelp("--max-tokens <N>",
                    "Maximum tokens to generate per request: fills in when the request omits a limit, and caps a " +
                    "request that asks for more. Default: none: a request without a limit runs until the model ends it " +
                    "or the context window is full, with no thinking budget, and reserves its KV as it generates " +
                    "(MAX_TOKENS env var sets it as this flag does).",
                    "--max-tokens 4096"),
                new OptionHelp("--temperature <f>",
                    "Sampling temperature; 0 = greedy. Default: 0.8 (TENSORSHARP_TEMPERATURE env var).",
                    "--temperature 0"),
                new OptionHelp("--top-k <N>",
                    "Top-K filtering; 0 disables. Default: 40 (TENSORSHARP_TOP_K env var).",
                    "--top-k 64"),
                new OptionHelp("--top-p <f>",
                    "Nucleus sampling threshold; 1.0 disables. Default: 0.9 (TENSORSHARP_TOP_P env var).",
                    "--top-p 0.95"),
                new OptionHelp("--min-p <f>",
                    "Minimum-probability filtering; 0 disables. Default: 0 (TENSORSHARP_MIN_P env var).",
                    "--min-p 0.05"),
                new OptionHelp("--repeat-penalty <f>",
                    "Repetition penalty; 1.0 = none. Default: 1.1 (TENSORSHARP_REPEAT_PENALTY env var).",
                    "--repeat-penalty 1.0"),
                new OptionHelp("--repeat-last-n <n>",
                    "Recent-token penalty window; 0 disables, -1 uses all. Default: 64 (TENSORSHARP_REPEAT_LAST_N env var).",
                    "--repeat-last-n 128"),
                new OptionHelp("--presence-penalty <f>",
                    "Presence penalty; 0 disables. Default: 0 (TENSORSHARP_PRESENCE_PENALTY env var).",
                    "--presence-penalty 0.2"),
                new OptionHelp("--frequency-penalty <f>",
                    "Frequency penalty; 0 disables. Default: 0 (TENSORSHARP_FREQUENCY_PENALTY env var).",
                    "--frequency-penalty 0.3"),
                new OptionHelp("--seed <N>",
                    "Random seed; -1 = non-deterministic. Default: -1 (TENSORSHARP_SEED env var).",
                    "--seed 42"),
                new OptionHelp("--stop <text>",
                    "Stop sequence; repeat the flag to pin several. Default: none.",
                    "--stop \"</s>\" --stop \"<|eot|>\""),
                new OptionHelp("--sampling-precedence <config|request>",
                    "Who wins when a request also carries a sampling parameter you pinned above. 'config' " +
                    "(default) keeps your values — clients such as VS Code Copilot Chat hardcode temperature/top_p " +
                    "into every request and would otherwise silently override them; parameters you did NOT pin " +
                    "still come from the request. 'request' restores client-always-wins. Pinned stop sequences " +
                    "are merged with the request's rather than replacing them " +
                    "(TENSORSHARP_SAMPLING_PRECEDENCE env var overrides).",
                    "--sampling-precedence request"),
            }),
            ("Mixture-of-Experts CPU offload", new[]
            {
                new OptionHelp("--n-cpu-moe <N> | -ncmoe <N>",
                    "Keep the routed MoE expert weights of the first N layers in system RAM and multiply them on " +
                    "the CPU; attention, norms, the router and the shared expert stay on the accelerator. This is " +
                    "what makes a 35B-A3B MoE fit beside a long-context KV cache on a 12-16 GB card. Pass 'all' " +
                    "for every layer. Default: 0 (everything on the accelerator; TS_N_CPU_MOE env var overrides).",
                    "--n-cpu-moe 32"),
                new OptionHelp("--cpu-moe | -cmoe",
                    "Shorthand for --n-cpu-moe all: every routed expert stays in system RAM. Default: off " +
                    "(TS_CPU_MOE env var overrides).",
                    "--cpu-moe"),
                new OptionHelp("--cpu-moe-threads <N>",
                    "Worker threads for the host-side expert matmul. Default: sized from the CPU parallelism " +
                    "this process can actually use (hardware threads clamped by the affinity mask and the cgroup " +
                    "CPU quota) - 1 thread on 2 or fewer usable CPUs, all but one on 3 to 8, and half of them, " +
                    "capped at 64, above 8, because a one-token expert matmul is memory-bound and extra " +
                    "workers only add barrier participants while the server's own threads need room. The native " +
                    "GLM-5.x executors are the exception (glm-dsa): with offload on " +
                    "(and on a GPU-less run) they use " +
                    "every usable CPU by default, since their offloaded layers read far more expert weight " +
                    "per token. Do not set this above the quota: " +
                    "ggml's pool spins at its barriers, so oversubscription collapses throughput rather than " +
                    "degrading it (TS_CPU_MOE_THREADS env var overrides).",
                    "--cpu-moe-threads 12"),
            }),
            ("KV cache", new[]
            {
                new OptionHelp("--kv-cache-dtype <t>",
                    "KV cache precision: f32, f16, q8_0, or q4_0. Quantized caches trade small numerical drift for " +
                    "memory. Default: auto — the backend/model pick (KV_CACHE_DTYPE env var overrides).",
                    "--kv-cache-dtype q8_0"),
            }),
            ("Context window", new[]
            {
                new OptionHelp(TensorSharp.Models.ContextWindowOption.Flag + " <N>",
                    "Context window to allocate, in tokens, overriding the length the GGUF advertises (llama.cpp's --ctx-size). " +
                    "Set, it is a hard limit: honoured when the caches plus one prompt step fit, refused at load with the " +
                    "numbers when they do not. Default: the advertised length as a ceiling, capped to what the devices hold " +
                    "after the weights load. Wins over the MAX_CONTEXT env var, which means the same.",
                    TensorSharp.Models.ContextWindowOption.Flag + " 262144"),
                new OptionHelp(ContextCompactionOptions.Flag + " <" + ContextCompactionOptions.Values + ">",
                    "What happens when a conversation no longer fits the model's context window. 'summarize' " +
                    "(default) has the model write a handoff summary of the oldest part, as Codex's compaction does, " +
                    "and the prompt carries it in place of those messages; the latest request and its newest tool " +
                    "round stay verbatim, and the summary is cached so later requests of the same conversation reuse " +
                    "it (and its KV prefix) instead of writing it again. 'drop' removes the oldest turns and tool " +
                    "rounds with no record of them. A summary that cannot be written falls back to 'drop' with a " +
                    "warning (" + ContextCompactionOptions.EnvVar + " env var overrides the default).",
                    ContextCompactionOptions.Flag + " drop"),
            }),
            ("NVFP4 models", new[]
            {
                new OptionHelp(TensorSharp.Models.Nvfp4PromptActivationsConfig.OptionName + " <a>",
                    "Activations of an NVFP4 model's prompt-row products: fp4 (the default, as llama.cpp: W4A4 on the FP4 " +
                    "tensor cores of CC 12.x GPUs) or q8 (W4A8: 8-bit activations, the default decode precision, with lower perplexity and " +
                    "slower prompts). Takes effect on CC 12.x GPUs with --backend cuda and ggml_cuda (there also on MXFP4 models' " +
                    "products, such as gpt-oss's experts); elsewhere prompt rows use 8-bit activations either way. Default: fp4.",
                    TensorSharp.Models.Nvfp4PromptActivationsConfig.OptionName + " q8"),
            }),
            ("Prompt products (--backend ggml_metal)", new[]
            {
                new OptionHelp(TensorSharp.Models.PromptProductsConfig.Flag + " <p>",
                    "Arithmetic of a prompt's products with quantized weights on --backend ggml_metal: int8 rounds the rows they " +
                    "multiply to 8 bits (a scale for every 32 inputs), which the neural accelerators of an M5-class GPU multiply " +
                    "at twice the rate; f16 keeps them in floating point. Replies, verify windows and drafts never take the " +
                    "rounded rows. Other backends and older GPUs run the same either way. Default: int8 for the model families " +
                    "whose quality was measured with it (Mistral 5, Qwen 4 and Sophon-Realtime v2's thinker), f16 for the others.",
                    TensorSharp.Models.PromptProductsConfig.Flag + " f16"),
            }),
            ("Prompt attention (--backend cuda)", new[]
            {
                new OptionHelp(TensorSharp.Graph.PromptAttentionConfig.Flag + " <p>",
                    "Arithmetic of a prompt chunk's attention on --backend cuda: int8 (the default where it runs: " +
                    "8-bit Q K^T and E4M3 P V for 256-wide heads over an F16 cache, in an sm_120a / sm_121a build; f16 " +
                    "elsewhere), f16 (the 16-bit-run prompt kernels, bit for bit the earlier default) or f32acc (F32 " +
                    "accumulation). int8 moves a few long code windows (issue #376's quality gates); f16 keeps the " +
                    "earlier numbers. Decode, verify and draft rows keep the 16-bit kernels. Sets TS_PROMPT_ATTENTION " +
                    "(an already-set value is used when the flag is absent).",
                    TensorSharp.Graph.PromptAttentionConfig.Flag + " f16"),
            }),
            ("Diffusion products (--backend ggml_cuda, ggml_metal)", new[]
            {
                new OptionHelp(TensorSharp.Graph.DiffusionProductsConfig.Flag + " <p>",
                    "Arithmetic of a diffusion model's wide weight products on --backend ggml_cuda and ggml_metal (an " +
                    "M5-class GPU) (MiniMax-H3-Image, MiniMax-H3 video, Qwen-Image 2.1): bf16 (the default: the " +
                    "products as stored, BF16 and Q4_K on cuBLAS BF16), int8 (the DiT's projections as rotated INT8 products, " +
                    "ConvRot: each weight is rotated by a block Hadamard matrix and rounded to 8 bits once, when the model " +
                    "loads, each token the same way as it is multiplied, on int8 tensor cores or on Metal the M5 GPU's " +
                    "tensor API: faster, and it changes the picture) or int8-all (int8 plus the VAE decoders' F16 projections, ggml_cuda only). Other " +
                    "backends run the products as stored. Config key diffusion-products; sets TS_DIFFUSION_PRODUCTS (an " +
                    "already-set value is used when the flag is absent). Replaces TS_H3_INT8_MATMUL.",
                    TensorSharp.Graph.DiffusionProductsConfig.Flag + " int8"),
            }),
            ("Responses API store", new[]
            {
                new OptionHelp("--redis-url <url>",
                    "Redis connection string for the Responses API store - the stored responses GET " +
                    "/v1/responses/{id} and previous_response_id read back - so they survive a restart and can " +
                    "be shared by several server instances. Without it the store is a bounded in-memory cache. " +
                    "An already-set TS_RESPONSES_STORE_REDIS_URL env var wins. Default: in-memory store.",
                    "--redis-url localhost:6379"),
            }),
            ("Scheduling", new[]
            {
                new OptionHelp("--continuous-batching | --no-continuous-batching",
                    "Paged-attention continuous batching across concurrent requests. Default: on.",
                    "--no-continuous-batching"),
                new OptionHelp("--prefill-chunk-size <N>",
                    "Prompt tokens per request in a step that also runs answers. Not set (the default), prompts and running " +
                    "answers take turns: about a third of a second of prompts, then half as long for the answers alone. Set " +
                    "it where answers must not pause that long; prompts then take longer.",
                    "--prefill-chunk-size 256"),
            }),
            ("Speculative decoding (one name per option; the old --mtp-*/--spec-draft-model spellings error with a pointer here)", new[]
            {
                new OptionHelp("--spec | --no-spec",
                    "Enable/disable speculative decoding: a drafter proposes the next few tokens and the trunk " +
                    "verifies batches of predictions. Every emitted token is sampled from a verified trunk row. " +
                    "Needed for a drafter EMBEDDED in the checkpoint (the NextN block of Qwen 3.6, Qwen 3.8 27B, " +
                    "GLM-5.2 and GLM-5.3, Flash included), which pages extra weights into VRAM, and for --spec-type ngram, " +
                    "which needs no draft-head weights. GLM-5.3 Flash loads its NextN block only when it drafts with it; " +
                    "on ggml_vulkan, which still runs its previous engine, it drafts with ngram only. A " +
                    "drafter named on --draft-model engages by itself. Engages for solo (non-concurrent) " +
                    "sequences. Default: off.",
                    "--spec"),
                new OptionHelp("--spec-type <name>",
                    "Speculation algorithm. It only picks the algorithm and does not turn speculation on: pair " +
                    "it with --spec (or a --draft-model). 'auto' (default) uses whatever drafter the checkpoint " +
                    "carries; 'draft-head' and 'block' pin one explicitly; 'ngram' needs no trained weights, " +
                    "drafting by suffix match over the context (strong when the answer quotes its input: " +
                    "summarizing, editing, structured output, agentic loops). N-gram still needs a trunk that " +
                    "can verify a draft window: Qwen 3.5/3.6/3.8, Qwen 3.8 Flash Next, Gemma 4, GLM-5.x, Muse-Glimmer, Nemotron-H and " +
                    "DeepSeek V4.1 have one; GPT-OSS, Mistral 3 and Hunyuan Dense have no " +
                    "speculative path at all.",
                    "--spec --spec-type ngram"),
                new OptionHelp("--spec-draft <N>",
                    "Maximum draft tokens per step (1-64). Default: 8.",
                    "--spec-draft 4"),
                new OptionHelp("--spec-pmin <f>",
                    "Draft-confidence gate in [0, 1]; drafting stops below it, and 0 disables the gate " +
                    "entirely. What the number means is per algorithm, so each brings its own default — 0.15 " +
                    "for a per-token draft head, 0.35 for a block drafter (where the gate is the CUMULATIVE " +
                    "prefix probability, so the same number means something much stricter), 0 for n-gram.",
                    "--spec-pmin 0.6"),
                new OptionHelp("--draft-model <path>",
                    "A drafter that ships as its own GGUF, whatever its kind: the DFlash / " +
                    "DFlash2 drafters for Muse-Glimmer and Qwen 3.8 27B, Qwen 3.8 Flash Next's (qwen4exp) shared " +
                    "MTP head, Gemma 4's per-token assistant head, or a DSpark drafter for DeepSeek V4.1 " +
                    "(every backend): deepseek41-dspark, or the dflash file published beside " +
                    "unsloth's V4.1-Flash-1017 GGUFs (beside any V4.1 target), which must match the target's deepseek41.dspark.* " +
                    "metadata where the target has it. Only the dflash Q8_0 drafter has been measured, on ggml_cuda (about 80% acceptance, " +
                    "1.5x decode on a code prompt); deepseek41-dspark is validated on synthetic fixtures only. " +
                    "The file's own general.architecture decides how it loads (a block drafter is fused before " +
                    "the layer split, a per-token head attaches after) - never its file name, and never a " +
                    "second flag. Naming the file IS the request: speculation turns on with it, no --spec " +
                    "needed, and an explicit --no-spec vetoes it. Qwen 3.6, Qwen 3.8 27B, GLM-5.2 and GLM-5.3 " +
                    "embed a NextN drafter in the trunk and use --spec instead. Default: none.",
                    "--draft-model Qwen3.8-27B-DFlash2-Q4_K_M.gguf"),
            }),
            ("Qwen-Image-2.1 companion models", new[]
            {
                new OptionHelp("--qwen-image-vae <path>",
                    "Qwen-Image-2.1 VAE (safetensors, or a converted GGUF). Default: same-directory scan for " +
                    "qwen_image_2.1_vae*.safetensors.",
                    "--qwen-image-vae qwen_image_2.1_vae_bf16.safetensors"),
                new OptionHelp("--qwen-image-vl <path>",
                    "Qwen3-VL-8B text-encoder GGUF. Default: same-directory scan.",
                    "--qwen-image-vl Qwen3VL-8B-Instruct-Q4_K_M.gguf"),
                new OptionHelp("--qwen-image-mmproj <path>",
                    "Qwen3-VL-8B vision projector GGUF, required for image editing. Default: same-directory scan.",
                    "--qwen-image-mmproj mmproj-Qwen3VL-8B-Instruct-F16.gguf"),
                new OptionHelp("--qwen-image-variant <base|turbo>",
                    "Which Qwen-Image-2.1 checkpoint the DiT GGUF holds: base or turbo. Nothing in the GGUFs tells them apart (Turbo has the " +
                    "base tensors), so a host declares it; turbo samples Qwen-Image-2.1-Turbo's published 8-step schedule at CFG 1 " +
                    "by default, refuses other step counts and refuses step-distillation LoRA plug-ins. Default: none - a file " +
                    "name with the word turbo is assumed to be Turbo (the load says so), any other is base. Another model " +
                    "loads without it, with a warning.",
                    "--qwen-image-variant turbo"),
            }),
            ("LoRA plug-ins (Qwen-Image-2.1, MiniMax-H3 FL2VA, MiniMax-H3-Image)", new[]
            {
                new OptionHelp("--lora <path>",
                    "LoRA plug-in for the hosted Qwen-Image-2.1 or MiniMax-H3 (FL2VA) model: a TensorSharp plug-in config " +
                    ".json from config/lora/ (downloads its weights on first use and brings its strength and sampling recipe), " +
                    "or for Qwen-Image-2.1 also a LoRA .safetensors (diffusers/PEFT, ComfyUI, kohya, DiffSynth, DoRA or " +
                    "VideoX-Fun PDD format); repeat to stack Qwen-Image-2.1 LoRAs. MiniMax-H3 takes one minimax-h3-lora " +
                    "config only: the LightX2V Turbo step-distillation plug-ins config/lora/minimax-h3-fl2v-turbo-8step.json " +
                    "(8 steps) and config/lora/minimax-h3-fl2v-turbo-4step.json (4 steps), which lock --video-steps and a " +
                    "request's \"steps\", \"flowShift\", \"sampler\" and \"cfg\" to their recipe (unset or equal is accepted; " +
                    "anything else is refused) and are refused on the Ref2VA checkpoint. MiniMax-H3-Image takes " +
                    "minimax-h3-image-lora configs and bare LoRA .safetensors (diffusers PEFT, ComfyUI or kohya names), " +
                    "repeatable as style adapters each at its own --lora-scale, plus at most one speed adapter: the pDMD plug-ins " +
                    "config/lora/minimax-h3-image-pdmd-2step.json (2 steps) and config/lora/minimax-h3-image-pdmd-2step-comfy.json " +
                    "(2 steps), which lock a request's \"steps\" and \"cfg\" the same way; the style plug-in " +
                    "config/lora/minimax-h3-image-seedreamstyle.json fixes nothing. A request's \"loras\" list swaps them per " +
                    "picture. Applied unmerged on top of the " +
                    "quantized transformer, so small distillation deltas are kept exactly. A plug-in the startup model does " +
                    "not take is refused at startup, before the plug-in downloads; when a --config still has to download the " +
                    "model, the model's family is checked right after that download (a contradicting --video-steps is refused " +
                    "before it). Default: none.",
                    "--lora config/lora/qwen-image-2.1-viggle-turbo.json"),
                new OptionHelp("--lora-scale <f>",
                    "Strength of the preceding --lora (multiplies alpha / rank). Default: the plug-in config's \"scale\", else 1.0. " +
                    "MiniMax-H3 refuses a negative strength: its Turbo schedule is distilled at 1 (0 keeps the adapter's terms " +
                    "with zero up factors).",
                    "--lora-scale 0.7"),
                new OptionHelp("--lora-config <path>",
                    "Companion config of the preceding --lora: a TensorSharp LoRA config (default strength and the sampling " +
                    "recipe of a step-distilled LoRA; see config/lora/), a PEFT adapter_config.json or a VideoX-Fun " +
                    "pdd_config.json. A Qwen-Image-2.1 recipe supplies steps, sigmas and CFG unless a request sets them; a " +
                    "MiniMax-H3 plug-in config here must name the preceding --lora's weights file in its \"weights\" entry, and " +
                    "its recipe is locked. Default: none (a PDD bundle's pdd_config.json is found next to its weights).",
                    "--lora-config config/lora/qwen-image-2.1-viggle-turbo.json"),
            }),
            ("Text-model LoRA adapters (/v1/loras; the per-request \"lora\" field)", new[]
            {
                new OptionHelp("--loras-dir <dir>",
                    "Directory of text-model LoRA adapters: llama.cpp GGUF adapters (.gguf, from convert_lora_to_gguf.py) " +
                    "or .safetensors files whose tensors are named '<tensor>.lora_a' / '<tensor>.lora_b' after the base " +
                    "GGUF's tensors. Every adapter at its top level is loaded at startup, after the model, under " +
                    "its file name without the extension; one that does not load is logged and skipped. POST /v1/loras " +
                    "may load more, but only files inside this directory, named relative to it, and at most 32 adapters " +
                    "are held at once. Without it POST /v1/loras answers 403. A request selects an adapter with \"lora\"; " +
                    "only nemotron_h, mistral3, hunyuan-dense, qwen3 and qwen35 / qwen35moe (Qwen 3.5, 3.6 and 3.8) on a single device apply them. Keep the directory " +
                    "writable only by the operator. Env: TS_LORAS_DIR. Default: none.",
                    "--loras-dir /srv/loras"),
            }),
            ("Video-generation defaults and companion models", new[]
            {
                new OptionHelp("--video-width <px>",
                    "Default output width when a request omits 'width'. THE main quality lever: " +
                    "the Web UI sends no size of its own, so without this every clip is generated " +
                    "at the model's default. Leave it unset for MiniMax-H3: text-to-video then runs at 640x384, and an " +
                    "i2v/fl2v keyframe sizes the canvas by MiniMax's 768p recipe, which the faces of a wide shot need; " +
                    "setting both sides pins that size for every mode, keyframes included. " +
                    "Rounded up to the model's grid. --width is accepted as an alias, and --width / --height " +
                    "ALSO set the Qwen-Image-2.1 default image size (TS_QWEN_IMAGE_WIDTH / " +
                    "TS_QWEN_IMAGE_HEIGHT) for image requests that name neither a size nor an area: that " +
                    "default needs BOTH, and Qwen-Image-2.1 works on multiples of 32, so a value off that grid " +
                    "is snapped down to a multiple of 32 (never below 32). With only one given, or without " +
                    "either, such requests keep the automatic size (a 2048x2048 area, 1024x1024 on the cpu " +
                    "backend, at the reference image's " +
                    "aspect ratio for an edit). A Qwen-Image server warns once " +
                    "at startup about either case.",
                    "--video-width 640"),
                new OptionHelp("--video-height <px>",
                    "Default output height when a request omits 'height'. Alias: --height, which also sets " +
                    "the Qwen-Image-2.1 default image height (see --video-width). If only one of width/height " +
                    "is given, MiniMax-H3 takes the other from the conditioning image's aspect ratio.",
                    "--video-height 384"),
                new OptionHelp("--video-steps <N>",
                    "Default denoising steps when a request omits 'steps'. The quality/time " +
                    "trade-off after resolution. The server has NO default of its own - unset, " +
                    "each model uses its own: 20 for MiniMax-H3, and for Wan the checkpoint's " +
                    "trained step count when it is step-distilled, otherwise 50 (TI2V-5B), 40 " +
                    "(A14B) or 30 (Wan 2.1). For fewer MiniMax-H3 steps, load the LightX2V Turbo " +
                    "plug-in instead (--lora config/lora/minimax-h3-fl2v-turbo-8step.json, or the " +
                    "4-step one): it samples exactly the 8 or 4 steps it was distilled for, so leave " +
                    "this unset or set it to that count - any other value is refused at startup, " +
                    "and a request's own \"steps\" likewise. Setting this pins EVERY request, so on a step-distilled Wan " +
                    "checkpoint it overrides the 4 steps the file was trained for - leave it " +
                    "unset there rather than paying 4x the work for a worse result.",
                    "--video-steps 16"),
                new OptionHelp("--video-mode <mode>",
                    "Default conditioning mode when a request omits 'videoMode': t2v (text only), " +
                    "i2v (the image is the first frame and is animated), fl2v (first AND last frame " +
                    "pinned) or ref (the images are identity/appearance references for a new scene). " +
                    "Omit it and the mode is inferred from what each request supplies, which is " +
                    "usually what you want; pin it for a deployment that only offers one.",
                    "--video-mode ref"),
                new OptionHelp("--video-frames <N>",
                    "Default output frame count when a request omits 'frames'. The count is snapped to the " +
                    "model's temporal grid (4k+1 for Wan, 17k+5 for MiniMax-H3). Model default: 33, or 49 for " +
                    "Wan2.2-TI2V. A request value overrides it.",
                    "--video-frames 121"),
                new OptionHelp("--fps <N>",
                    "Default MP4 playback rate when a request omits 'fps'. Model default: 16, or 24 for " +
                    "Wan2.2-TI2V. A request value overrides it; FPS changes playback rate, not generation work. " +
                    "Models trained at a fixed rate (MiniMax-H3, 24 fps) override any other value.",
                    "--fps 24"),
                new OptionHelp("--video-vae <path>",
                    "Video VAE (wan_2.1_vae.safetensors, or Wan2.2_VAE.safetensors for TI2V-5B; " +
                    "minimax_h3_video_vae_fp16.safetensors for MiniMax-H3). Default: same-directory scan next " +
                    "to the DiT model, VAE/ subfolders included (TS_VIDEO_VAE).",
                    "--video-vae Wan2.2_VAE.safetensors"),
                new OptionHelp("--video-text-encoder <path>",
                    "Text-encoder GGUF (UMT5-XXL for Wan, Qwen3-VL-32B for MiniMax-H3). Default: " +
                    "same-directory scan (TS_VIDEO_TEXT_ENCODER).",
                    "--video-text-encoder umt5-xxl-encoder-Q8_0.gguf"),
                new OptionHelp("--video-dit2 <path>",
                    "Second diffusion expert on dual-expert models (Wan 2.2 A14B's high/low-noise partner of " +
                    "--model). Default: auto-resolved by name from the same or a sibling folder " +
                    "(TS_VIDEO_DIT2); needed only when the pair is not co-located, or to name it in a " +
                    "--config file.",
                    "--video-dit2 wan2.2_i2v_A14b_low_noise-Q4_K_M.gguf"),
                new OptionHelp("--audio-vae <path>",
                    "Audio VAE for models that generate an audio track jointly with the video " +
                    "(minimax_h3_audio_vae_fp32.safetensors). Without it such a model still runs and produces " +
                    "video, just no audio (TS_VIDEO_AUDIO_VAE).",
                    "--audio-vae minimax_h3_audio_vae_fp32.safetensors"),
                new OptionHelp("--video-upscaler <path>",
                    "x2 latent upscaler for two-stage models (LTX 2.5: generate at half size, upscale, refine). " +
                    "Default: latent_upscale_models/ beside the model (TS_VIDEO_UPSCALER).",
                    "--video-upscaler ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
                new OptionHelp("--video-diffusion-vae <path>",
                    "Opt-in LTX 2.5 diffusion video decoder (ltx-2.5-video-vae-bf16.safetensors): cleaner, with less " +
                    "grain and flicker, but softer than the default convolutional --video-vae. MLX and CPU only. " +
                    "Default: off (TS_VIDEO_DIFFUSION_VAE).",
                    "--video-diffusion-vae ltx-2.5-video-vae-bf16.safetensors"),
            }),
            ("Upload storage (the uploads/ directory next to the server binary)", new[]
            {
                new OptionHelp("--upload-max-mb <N>",
                    "Per-file cap in MB on client-originated writes: multipart /api/upload files and base64 " +
                    "attachments decoded out of chat requests. The request-body limit of POST /api/upload follows " +
                    "it and never drops below 500 MB, so raising the cap is how a larger file gets in: upload it " +
                    "there and reference it by path. Every other route keeps the 500 MB request-body limit, " +
                    "because those requests are JSON the server buffers whole. A file sent base64 inside a JSON " +
                    "request grows by a third on the wire, so a base64 attachment is limited to about 375 MB " +
                    "whatever this cap is, and lowering the cap still leaves the 500 MB body limit for requests " +
                    "that are large for other reasons. Default: 500 (TS_UPLOAD_MAX_MB env var overrides).",
                    "--upload-max-mb 25"),
                new OptionHelp("--upload-quota-mb <N>",
                    "Total budget in MB for the upload directory, counting client uploads, decoded attachments, " +
                    "and generated outputs (edited images, videos). Requests that would exceed it are rejected " +
                    "up front — before any model work runs. Default: off (TS_UPLOAD_QUOTA_MB env var overrides).",
                    "--upload-quota-mb 2048"),
                new OptionHelp("--upload-ttl-hours <N>",
                    "Delete upload-directory files older than this many hours (fractions allowed). Default: off, " +
                    "because chat sessions reference attachments by path and may reuse them later; enable it when " +
                    "the server is reachable by untrusted clients (TS_UPLOAD_TTL_HOURS env var overrides).",
                    "--upload-ttl-hours 24"),
            }),
            ("Subagents (automatic bounded delegation on tool-capable models)", new[]
            {
                new OptionHelp("--no-multi-agent", "Disable model-selected delegation (or TS_NO_MULTI_AGENT=1). It is on for the Web UI's chat (a request may send multi_agent:false) and for an API request that sends multi_agent:true.", "--no-multi-agent"),
                new OptionHelp("--agents-max-concurrent <N>", "Maximum active child agents across a request's tree. Default: 3.", "--agents-max-concurrent 2"),
                new OptionHelp("--agents-max-count <N>", "Maximum child agents created per request. Default: 8.", "--agents-max-count 4"),
                new OptionHelp("--agents-max-depth <N>", "Maximum delegation depth. Default: 2.", "--agents-max-depth 1"),
                new OptionHelp("--agents-max-rounds <N>", "Maximum generation rounds per child. Default: 8.", "--agents-max-rounds 6"),
                new OptionHelp("--agents-max-generations <N>", "Shared generation budget for all descendants. Default: 48.", "--agents-max-generations 24"),
                new OptionHelp("--agents-timeout <seconds>", "Child lifetime limit. Default: 180 seconds.", "--agents-timeout 300"),
                new OptionHelp("--agents-max-result-chars <N>", "Maximum returned characters per child report. Default: 8000.", "--agents-max-result-chars 4000"),
                new OptionHelp("--agents-allow-worker-tools", "Allow worker agents to edit private workspaces using permitted tools. Child shell execution requires workspace read confinement. Explorers and reviewers remain read-only.", "--agents-allow-worker-tools"),
            }),
            ("Agent skills (SKILL.md bundles; repository and configured skill directories)", new[]
            {
                new OptionHelp("--skills-dir <path>",
                    "Directory to scan for skills. A root may hold one skill (it contains SKILL.md) or many, " +
                    "nested up to three levels, so a checkout of a skills repository works as-is. Repeat the " +
                    "flag for several; command-line roots replace all roots from config files. A later config " +
                    "file's roots replace those from earlier files. On a name clash the root scanned first wins. " +
                    "The server ALWAYS scans " +
                    "skills/ next to the binary first - it is where POST /api/skills installs uploads - even " +
                    "when roots are given here, so an uploaded skill shadows a same-named one in any other " +
                    "root. After it come the roots given here, in order, or by default every existing " +
                    ".agents/skills directory from the working directory up to its Git repository root " +
                    "(nearest first; outside a repository only the working directory is considered). Explicit " +
                    "roots or path-separated TS_SKILLS_DIR replace the .agents/skills defaults, never the " +
                    "install directory, which is created on startup when no roots are given and on the first " +
                    "upload otherwise. Personal skill directories are not loaded automatically.",
                    "--skills-dir ./skills"),
                new OptionHelp("--skill <name>",
                    "Give every Web UI request this skill, instead of waiting for a client to name it in the request's " +
                    "\"skills\" array; an API request gets it only when it asks for skills (\"skills_discovery\": true). " +
                    "Repeat the flag for several. A request that names its own skills replaces this selection rather " +
                    "than adding to it, so a client can always narrow it. Default: none.",
                    "--skill pdf --skill xlsx"),
                new OptionHelp("--list-skills",
                    "Print the skill registry and exit, without loading a model: what was found, where it came " +
                    "from, and every directory that looked like a skill but failed to load, with the reason - " +
                    "which is otherwise invisible, since a skill whose SKILL.md will not parse is simply absent.",
                    "--list-skills"),
                new OptionHelp("--no-skills",
                    "Disable Agent Skills entirely: no directory is scanned, the /v1/skills and /api/skills " +
                    "endpoints are not mapped, and a 'skills' field on a chat request is rejected instead of " +
                    "silently ignored. Default: enabled (TS_NO_SKILLS env var overrides).",
                    "--no-skills"),
                new OptionHelp("--skills-no-discovery",
                    "Show a request only the skills it named, instead of also advertising the rest of the " +
                    "registry so the model can pick up one the caller did not think of. A request can override " +
                    "this per call with \"skills_discovery\". Default: discovery on for the Web UI; an API request " +
                    "gets the host's tools only when it asks (\"skills\", \"skills_discovery\": true).",
                    "--skills-no-discovery"),
                new OptionHelp("--skills-allow-exec",
                    "Let the model RUN a skill's bundled scripts on this host. This is arbitrary code execution " +
                    "under the server's own account, chosen by a model reading uploaded Markdown - leave it off " +
                    "on any server that accepts skill uploads or is reachable by untrusted clients. Default: off " +
                    "(TS_SKILLS_ALLOW_EXEC env var overrides).",
                    "--skills-allow-exec"),
                new OptionHelp("--skills-sandbox <off|preferred|required>",
                    "How hard to insist on OS isolation for a skill's scripts. required (the default) refuses to " +
                    "run them at all on a host with no sandbox, rather than running them unconfined; preferred " +
                    "sandboxes where it can and runs them anyway where it cannot; off applies only the in-process " +
                    "limits. macOS uses sandbox-exec, Linux requires bubblewrap (bwrap) 0.12.0 or newer " +
                    "(TS_SKILLS_SANDBOX env var overrides).",
                    "--skills-sandbox required"),
                new OptionHelp("--skills-allow-network",
                    "Let a sandboxed skill script reach the network. Denied by default, which is what stops a " +
                    "script that read something it should not from sending it anywhere " +
                    "(TS_SKILLS_ALLOW_NETWORK env var overrides).",
                    "--skills-allow-network"),
                new OptionHelp("--skills-max-rounds <N>",
                    "How many times a model may fetch skill content - or run, read and fix code - in one turn before " +
                    "it must answer (1-64). Each round is a full generation, so this bounds what one " +
                    "malfunctioning request costs. Default: 8; 24 when --code-exec is on, because " +
                    "writing a file, running it and fixing the traceback takes more steps than reading " +
                    "files; 48 for a request with MCP servers, where each click in a browser is one. A value set here is used as given, either way " +
                    "(TS_SKILLS_MAX_ROUNDS env var overrides).",
                    "--skills-max-rounds 4"),
            }),
            ("Code execution (the shell tool: commands the MODEL writes, run in a sandbox)", new[]
            {
                new OptionHelp("--code-exec",
                    "Offer the model a 'shell' tool: it types a command, this host runs it in a sandbox, and " +
                    "the model reads back the exit code and everything it printed. This is how the model runs " +
                    "and checks its work - run a program, search the tree, install what it needs, check its " +
                    "own output - which is the shape Codex and Claude Code use. Three file tools come with it: " +
                    "'read_file', which shows a file's current contents with line numbers; 'apply_patch', " +
                    "Codex's patch envelope, which creates, updates, deletes and renames SEVERAL files in one " +
                    "all-or-nothing call; and 'write_file', which only CREATES a file and refuses a path that " +
                    "already exists. The model is steered to write files with those rather than a shell heredoc " +
                    "(and told, with the numbers, when a command re-typed a whole file to change a few lines), " +
                    "because a rewrite retypes a whole file where a patch changes three lines of it, and the HOST " +
                    "places the bytes - from anchors it either finds or refuses to guess at - rather than the " +
                    "model retyping a file it half-remembers. Files it writes are kept and handed to the user " +
                    "as download links, and the working directory PERSISTS for the rest of that chat session, " +
                    "so one step's output is the next step's input and cd and exported variables survive from " +
                    "call to call (PATH does not, so an activated virtualenv does not stay activated - " +
                    "installed packages are already on the path). Separate from --skills-allow-exec on purpose: that runs " +
                    "a script an operator put on disk, this runs commands written during the request. The " +
                    "sandbox is required, not optional - on a host that cannot confine a process (no " +
                    "sandbox-exec on macOS, no safe bwrap (0.12.0+) on Linux, and Windows job objects, which bound CPU but not " +
                    "files or sockets) the tool refuses to run rather than running unconfined, and says so at " +
                    "startup. The one way past that is --code-exec-unconfined, which the server now accepts as " +
                    "well as the CLI: on Windows there is no confining sandbox to fall back to at all, so " +
                    "without it --code-exec is a flag that can never do anything. It is an explicit statement " +
                    "about the machine the server runs on - do not set it on a server others can reach. " +
                    "Commands cannot reach the network by default; --code-exec-allow-network is the separate " +
                    "explicit opt-in. Package installs do not grant that access: the HOST performs them rather " +
                    "than running the model's install command. Default: off. TS_CODE_EXEC " +
                    "also turns it on, and note the rule: ANY value except 0 counts as on, so " +
                    "TS_CODE_EXEC=false enables it.",
                    "--code-exec"),
                new OptionHelp("--code-exec-allow-install",
                    "Let the model install packages (pip / npm) into an environment the chat session keeps - so " +
                    "a later command, and a skill's own scripts, can import them too. This is the half that " +
                    "touches the network, so it is a separate decision. What makes it safe is that the " +
                    "model's install command is READ, not run: the host takes the tool and the package names " +
                    "out of it, validates the names, and performs the install itself with an argument vector " +
                    "it built - then substitutes the install out of the line, so installing never widens the " +
                    "rest of the command's separately configured network policy. Two holes closed at once, " +
                    "which is why it is done this way: an argument the model wrote can no longer choose the index, and a socket " +
                    "granted for an install can no longer be shared with whatever else was on the line. An " +
                    "option that would change where a package comes from (--index-url, -i, --find-links, " +
                    "--registry, a URL requirement) is refused by name; an installer the host cannot perform " +
                    "(gem, cargo) is refused too; -r requirements.txt is read and each line validated. npm " +
                    "install scripts never run (--ignore-scripts). pip installs prebuilt wheels; only on macOS, " +
                    "where the install's sandbox confines writes and holds the network to the package index, " +
                    "does it also build a pure-Python package that publishes no wheel (--prefer-binary, with " +
                    "every compiler variable pointed at `false`). Elsewhere a package shipping source only fails " +
                    "to install rather than executing its setup.py (--only-binary=:all:). Also what lets a skill script's missing " +
                    "dependency be installed automatically instead of failing. Requires --code-exec. " +
                    "Default: off (TS_CODE_EXEC_ALLOW_INSTALL env var overrides).",
                    "--code-exec --code-exec-allow-install"),
                new OptionHelp("--code-exec-allow-network",
                    "Give every model-authored command unrestricted IP network access (subject to the host OS " +
                    "and firewall), so generated code can fetch URLs, follow redirects, use DNS and call " +
                    "remote APIs. This is a separate " +
                    "operator decision from package installs and is off by default, following the same " +
                    "default-deny, explicit-opt-in principle as Codex and Claude's sandbox runtime. This " +
                    "mode grants the full host network rather than their optional domain-filtered proxy mode. " +
                    "Write/home-read confinement remains active on macOS and Linux, subject to macOS's " +
                    "shared /private/tmp read/write compatibility exception. Linux also bounds descendants with a " +
                    "PID namespace; macOS Seatbelt is inherited, but a deliberately detached child may outlive the " +
                    "request and every result reports that gap. Network access " +
                    "raises prompt-injection, data-exfiltration, host-local service and untrusted-download " +
                    "risk; credential-free host proxy settings are passed only in this mode. Custom-CA bundles " +
                    "up to 16 MiB are read once, with only validated public certificates copied into a read-only " +
                    "session snapshot; the source path and adjacent data are not exposed. " +
                    "Authenticated proxies need a credential-free host-side forwarder. " +
                    "Package allow-lists and install-domain settings constrain only TensorSharp's recognised " +
                    "host installer; unrestricted generated code can fetch or execute artifacts directly. " +
                    "On Windows, --code-exec-unconfined is still required because a job object cannot confine filesystem " +
                    "access. Default: off (TS_CODE_EXEC_ALLOW_NETWORK env var overrides).",
                    "--code-exec --code-exec-allow-network"),
                new OptionHelp("--code-exec-unconfined",
                    "Run the model's commands even where the OS cannot confine them. On Windows this is not " +
                    "an edge case but the only way to use --code-exec at all: a job object bounds a process " +
                    "tree's CPU, memory and lifetime and cannot restrict one file or one socket, and " +
                    "TensorSharp's current Windows backend does not yet implement the separate-user/WFP " +
                    "isolation needed to confine a shell. Without this flag --code-exec is inert " +
                    "there. It means model-written commands run with this process's access to the " +
                    "filesystem and the network; the in-process bounds still apply (a workspace-confined " +
                    "working directory, an argument vector rather than a command line, a scrubbed " +
                    "environment, host-performed installs, and time and output caps), and every tool result " +
                    "says which of them are NOT confinement. It is a statement about the machine this " +
                    "server runs on - do not set it on a server others can reach. Default: off.",
                    "--code-exec --code-exec-unconfined"),
                new OptionHelp("--code-exec-packages <list>",
                    "Restrict installs to these package names, comma-separated; anything else is refused and " +
                    "the model is told which names are allowed. Matching is on the bare name, so a version the " +
                    "model pins (numpy==2.1.0) still matches the entry 'numpy'; at most 16 packages are " +
                    "installed at once regardless. This is enforceable for recognised installs because the HOST " +
                    "READS the names out of the model's command rather than running that command, " +
                    "and builds the installer's argument vector itself — so the list applies whether the model " +
                    "wrote pip, python -m pip, or a requirements file. With unrestricted command networking this " +
                    "is not a security boundary, because generated code can fetch or execute artifacts directly. Only meaningful with " +
                    "--code-exec-allow-install. Default: empty, meaning any package may be installed.",
                    "--code-exec-packages numpy,pandas,reportlab"),
                new OptionHelp("--code-exec-install-index <url>",
                    "Package index installs are pointed at, instead of the tool's default. The host applies it - " +
                    "an --index-url the MODEL writes is still refused, because an argument the model wrote must " +
                    "never choose where a package comes from. This is for a host that cannot reach pypi.org: a " +
                    "corporate proxy, an internal mirror, or a network that filters TLS by SNI, where every " +
                    "install otherwise dies with a bare SSLError and there is no way out. The index's own host " +
                    "is admitted through the egress allowlist automatically; if the mirror serves downloads " +
                    "from a second hostname, name that one in --code-exec-install-domains as well. Default: " +
                    "unset (TS_CODE_EXEC_INSTALL_INDEX env var overrides).",
                    "--code-exec-install-index https://pypi.example.com/simple"),
                new OptionHelp("--code-exec-install-domains <list>",
                    "The hosts a host-performed install may reach, comma-separated; exact names or *.suffix " +
                    "wildcards. A loopback CONNECT proxy holds the list and the installer is pointed at it " +
                    "through HTTPS_PROXY. On macOS the sandbox admits exactly that one port, so every other " +
                    "destination is unreachable at the OS level; elsewhere the installer follows the proxy " +
                    "because pip and npm honour that variable - obedience rather than confinement, with what " +
                    "still holds being that the host built the argument vector, so nothing in it points " +
                    "elsewhere. Exact names by default and no wildcards, because '*.pypi.org' would also admit " +
                    "upload.pypi.org. An EMPTY value disables the pinning entirely. Default: pypi.org," +
                    "files.pythonhosted.org,registry.npmjs.org (TS_CODE_EXEC_INSTALL_DOMAINS env var " +
                    "overrides; a value set with this flag wins over it).",
                    "--code-exec-install-domains pypi.org,files.pythonhosted.org"),
                new OptionHelp("--code-exec-timeout <seconds>",
                    "How long one command may run before it is killed, in whole seconds; must be a positive " +
                    "number. Bounds what a single runaway command costs. A call may ask for less or more, up to " +
                    "10 minutes; a command that runs over is stopped and the model still gets everything it " +
                    "printed first, because a timeout that discards output makes it re-run the command blind. " +
                    "Default: 120.",
                    "--code-exec-timeout 300"),
                new OptionHelp("--code-exec-temperature <number>",
                    "Sampling temperature for a turn in which the model can run code, between 0 and 2; a " +
                    "negative number leaves sampling alone entirely. The built-in defaults are Ollama's CHAT " +
                    "defaults - temperature 0.8, top_k 40, top_p 0.9, repeat_penalty 1.1 over a 64-token " +
                    "window - inherited for API compatibility and never chosen for code. That penalty window " +
                    "is two to four lines of Python, so it penalises the indentation, the 'self.', the " +
                    "'return' and the closing delimiters that carry the code's structure against each other; " +
                    "this setting turns it off as well as setting the temperature. Only values still sitting " +
                    "at the built-in default are changed, so a temperature a client sent or an operator " +
                    "pinned is never overruled. Applies to the whole turn, the final written answer " +
                    "included. No TEMPERATURE is set by default, deliberately: the Agents SDK leaves " +
                    "temperature, top_p and both penalties unset and omits them from the request, and " +
                    "Claude Code exposes no sampling setting at all, so there is no precedent for adding " +
                    "one and it is offered as a switch instead. The repetition PENALTY is removed for " +
                    "coding turns regardless, because that REMOVES an Ollama chat default which neither " +
                    "reference has any analogue of. Default: not set.",
                    "--code-exec-temperature 0.1"),
                new OptionHelp("--code-exec-shell <path|name>",
                    "Which shell to run commands through, when the host's own choice is wrong or absent. The " +
                    "default is bash (then sh) on macOS and Linux, and PowerShell on Windows - where a bare " +
                    "'bash' on PATH is refused on purpose, because it is the WSL launcher and would run the " +
                    "command inside a Linux VM that the job object holding the launcher cannot reach. Point " +
                    "this at a real bash (Git Bash, MSYS2) to use one there. The model is told which dialect it " +
                    "is typing into, so this also changes the examples in its tool description. Default: chosen " +
                    "by platform.",
                    "--code-exec-shell /opt/homebrew/bin/bash"),
                new OptionHelp("--code-exec-max-output <bytes>",
                    "How much of one command's output is kept and shown to the model. What is dropped comes out " +
                    "of the MIDDLE, keeping the head and the tail: the end of a build or a test run is where " +
                    "the failure is, and head-only truncation reliably discards exactly the part that was " +
                    "wanted. Default: 32768.",
                    "--code-exec-max-output 65536"),
            }),
            ("MCP servers (tools of a browser, a desktop or any service with an MCP server)", new[]
            {
                new OptionHelp(TensorSharp.AgentHost.Mcp.McpConfig.Flag + " <file>",
                    "Connect to the MCP servers a JSON file lists and offer their tools to the model beside the " +
                    "host's own, as mcp__<server>__<tool> (as Codex does). The file is the \"mcpServers\" shape " +
                    "MCP server READMEs use: {\"command\", \"args\", \"env\", \"cwd\"} for a local stdio server, " +
                    "{\"url\", \"headers\"} for a remote Streamable HTTP one, and per server \"enabledTools\", " +
                    "\"disabledTools\", \"startupTimeoutSec\" (30), \"toolTimeoutSec\" (300) and \"disabled\"; " +
                    "${env:NAME} in a value reads that variable. The servers run with the host's permissions, " +
                    "outside the code sandbox; their tools are offered to every request that offers host tools, " +
                    "never to a client that runs its own tool loop. A malformed file stops startup; a server that " +
                    "does not start is a warning and offers no tools. Default: none (" +
                    TensorSharp.AgentHost.Mcp.McpConfig.EnvVar + " env var overrides).",
                    TensorSharp.AgentHost.Mcp.McpConfig.Flag + " mcp.json"),
            }),
            ("Telemetry (OpenTelemetry traces, metrics and logs; off by default)", new[]
            {
                new OptionHelp("--otel-endpoint <url>",
                    "Export traces, metrics and logs over OTLP to this collector (the Aspire dashboard, Jaeger, " +
                    "Grafana, or an OpenTelemetry Collector). An absolute http:// or https:// URL: gRPC by " +
                    "default, usually port 4317; port 4318 with OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf. It sets " +
                    "OTEL_EXPORTER_OTLP_ENDPOINT and wins over an inherited value. Every other setting (protocol, " +
                    "headers, service name, sampler, APPLICATIONINSIGHTS_CONNECTION_STRING) is an environment " +
                    "variable, which a --config file can also set through its \"environment\" object. Prompts, " +
                    "model output and upload names are redacted from exported data unless " +
                    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true. Default: off.",
                    "--otel-endpoint http://localhost:4317"),
            }),
            ("Configuration file", new[]
            {
                new OptionHelp("--config <path>",
                    "Read options from a JSON file whose keys are the same long option names listed here (with or " +
                    "without the leading --). A single-valued option passed on the command line replaces the " +
                    "file's entry, and when the flag is repeated a later file's entry replaces an earlier one's; " +
                    "the replaced entry is never resolved, so its download is skipped. --skills-dir follows " +
                    "the same precedence, replacing the full list of roots while preserving repeated values " +
                    "within the winning source. Other repeatable options " +
                    "(--stop, --skill, --lora, --lora-scale, --lora-config, --image and the --ref-* " +
                    "inputs) add to the file's values instead. String/number values map to '--key value', " +
                    "true maps to the bare '--key' switch, and an array maps to a repeated flag (e.g. \"stop\": [..]). " +
                    "A \"variables\" object lets values share ${name} references; a file option may instead be an " +
                    "object { \"path\": \"...\", \"urls\": [ \"...\" ] } that auto-downloads on first run. See the " +
                    "config/ folder and config/README.md for examples.",
                    "--config server.json --backend ggml_cuda"),
            }),
            ("Help", new[]
            {
                new OptionHelp("--help",
                    "Show this help and exit (also shown when the server is started with no arguments).",
                    "--help"),
            }),
        };

        /// <summary>
        /// Every flag token named on the usage page, placeholders stripped.
        ///
        /// Exists so a test can assert the page and the parser agree. They drifted
        /// twice: two video-companion spellings and later every <c>--spec*</c>
        /// spelling were documented here while ServerOptionsBuilder.ParseArgs
        /// rejected them as unknown options, so the server refused to start on a
        /// flag its own <c>--help</c> advertised.
        ///
        /// Placeholders are removed BEFORE splitting on '|', because a value
        /// placeholder can itself contain one (<c>--mmproj &lt;path|none&gt;</c>,
        /// <c>--sampling-precedence &lt;config|request&gt;</c>).
        /// </summary>
        /// <summary>
        /// Print the skill registry for <c>--list-skills</c>: what loaded, where it came
        /// from, and — the reason the command earns its keep — every directory that
        /// looked like a skill and did not load, with the reason. A skill whose
        /// <c>SKILL.md</c> will not parse is otherwise simply absent from every listing,
        /// which is the hardest kind of problem for its author to diagnose.
        /// </summary>
        public static void PrintSkills(TextWriter writer, SkillRegistry registry, bool enabled)
        {
            if (!enabled || registry == null)
            {
                writer.WriteLine("Agent skills are disabled (--no-skills / TS_NO_SKILLS).");
                return;
            }

            writer.WriteLine($"Skill roots: {string.Join(", ", registry.Roots)}");
            writer.WriteLine();

            if (registry.Skills.Count == 0)
            {
                writer.WriteLine("No skills found.");
                writer.WriteLine();
                writer.WriteLine("A skill is a directory containing SKILL.md. Drop one under a root above,");
                writer.WriteLine("point at your own with --skills-dir <path>, or POST a .zip to /api/skills.");
            }
            else
            {
                writer.WriteLine($"{registry.Skills.Count} skill(s):");
                writer.WriteLine();
                foreach (Skill skill in registry.Skills)
                {
                    string origin = skill.Origin == SkillOrigin.Installed ? "installed" : "discovered";
                    writer.WriteLine($"  {skill.Id}  [{origin}]");
                    writer.WriteLine($"      {SkillTextBudget.Truncate(skill.Description, 300)}");
                    int bundled = System.Linq.Enumerable.Count(skill.BundledFiles);
                    writer.WriteLine(
                        $"      {bundled} bundled file(s), {SkillTextBudget.FormatBytes(skill.TotalBytes)}, "
                        + $"~{skill.Manifest.ApproximateBodyTokens} tokens of instructions");
                    foreach (string warning in skill.Manifest.Warnings)
                        writer.WriteLine($"      warning: {warning}");
                    writer.WriteLine();
                }
            }

            if (registry.Errors.Count > 0)
            {
                writer.WriteLine($"{registry.Errors.Count} directory/directories could not be loaded:");
                foreach (SkillLoadError error in registry.Errors)
                    writer.WriteLine($"  {error.Path}: {error.Message}");
                writer.WriteLine();
            }

            writer.WriteLine("Select one per request with \"skills\": [\"<name>\"], or for every request with --skill <name>.");
        }

        internal static IEnumerable<string> DocumentedFlags()
        {
            foreach (var (_, options) in Sections)
            {
                foreach (var opt in options)
                {
                    string flag = opt.Flag;
                    int lt;
                    while ((lt = flag.IndexOf('<')) >= 0)
                    {
                        int gt = flag.IndexOf('>', lt);
                        if (gt < 0) { flag = flag.Substring(0, lt); break; }
                        flag = flag.Remove(lt, gt - lt + 1);
                    }
                    foreach (string part in flag.Split('|'))
                    {
                        string token = part.Trim();
                        if (token.StartsWith("--", StringComparison.Ordinal))
                            yield return token;
                    }
                }
            }
        }

        public static void PrintUsage(TextWriter writer)
        {
            writer.WriteLine("Usage: TensorSharp.Server.Host [options]");
            writer.WriteLine();
            writer.WriteLine("Hosts an OpenAI- and Ollama-compatible inference server (plus a built-in web chat UI)");
            writer.WriteLine("on http://0.0.0.0:5000 by default (change it with --port / --host). Run with no");
            writer.WriteLine("arguments to show this help; pass at least one option to start the server.");

            foreach (var (section, options) in Sections)
            {
                writer.WriteLine();
                writer.WriteLine(section + ":");
                foreach (var option in options)
                {
                    writer.WriteLine($"  {option.Flag}");
                    WriteWrapped(writer, option.Description, indent: "      ");
                    writer.WriteLine($"      Example: {option.Example}");
                }
            }

            writer.WriteLine();
            writer.WriteLine("Examples:");
            writer.WriteLine("  TensorSharp.Server.Host --model C:\\models\\gemma-4-E4B-it-Q8_0.gguf --backend ggml_cpu");
            writer.WriteLine("  TensorSharp.Server.Host --model gemma-4-E4B-it-Q8_0.gguf --mmproj mmproj-gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda");
            writer.WriteLine("  TensorSharp.Server.Host --model diffusiongemma-26B-A4B-it-Q4_K_M.gguf --mmproj diffusiongemma-vision/model-00011-of-00011.safetensors --backend ggml_metal    (vision tower straight from the HF shard)");
            writer.WriteLine("  TensorSharp.Server.Host --model Qwen3.5-35B-A3B-Q4_K_M.gguf --backend ggml_cuda --tp 2    (tensor parallelism across 2 GPUs)");
            writer.WriteLine("  TensorSharp.Server.Host --config config/qwen-image-2.1.json    (Qwen-Image-2.1 generation and editing)");
            writer.WriteLine("  TensorSharp.Server.Host --config config/minimax-h3-fl2va.json --lora config/lora/minimax-h3-fl2v-turbo-8step.json    (MiniMax-H3 Turbo: 8 steps)");
            writer.WriteLine("  TensorSharp.Server.Host --model Wan2.2-TI2V-5B-Q8_0.gguf --backend ggml_cuda --video-frames 121 --fps 24");
            writer.WriteLine("  TensorSharp.Server.Host --backend ggml_cpu    (model-less status process; inference unavailable)");
            writer.WriteLine("  TensorSharp.Server.Host --config server.json    (read options from a file)");
            writer.WriteLine("  TensorSharp.Server.Host --config server.json --backend ggml_cuda    (file, but override the backend)");
            writer.WriteLine();
            writer.WriteLine("Logging env vars: TENSORSHARP_LOG_LEVEL (Information), TENSORSHARP_LOG_DIR (./logs),");
            writer.WriteLine("TENSORSHARP_LOG_FILE=0 disables file logging.");
            writer.WriteLine("OpenTelemetry (off by default): OTEL_EXPORTER_OTLP_ENDPOINT or --otel-endpoint <url> (any collector),");
            writer.WriteLine("APPLICATIONINSIGHTS_CONNECTION_STRING (Application Insights), TENSORSHARP_OTEL=1 (localhost:4317),");
            writer.WriteLine("OTEL_SDK_DISABLED=true forces it off. Prompts and output are redacted unless");
            writer.WriteLine("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true.");
        }

        private const int WrapColumn = 100;

        private static void WriteWrapped(TextWriter writer, string text, string indent)
        {
            int width = WrapColumn - indent.Length;
            var line = new System.Text.StringBuilder();
            foreach (string word in text.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                if (line.Length > 0 && line.Length + 1 + word.Length > width)
                {
                    writer.WriteLine(indent + line);
                    line.Clear();
                }
                if (line.Length > 0)
                    line.Append(' ');
                line.Append(word);
            }
            if (line.Length > 0)
                writer.WriteLine(indent + line);
        }
    }
}
