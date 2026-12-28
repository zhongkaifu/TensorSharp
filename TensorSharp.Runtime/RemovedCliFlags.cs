// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Host options that were removed, shared by <c>TensorSharp.Cli</c> and
    /// <c>TensorSharp.Server</c>: features that went outright, a spelling only one host
    /// accepted, and second spellings of a surviving option, retired so every option has
    /// one name on both. The speculative and
    /// code-execution families keep their own tables; entries here carry a whole
    /// sentence of advice instead of just a flag name, because most have no survivor
    /// and the one that does needs saying why it changed.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A hard error, never a silent ignore. The CLI's argument switch drops flags it has
    /// no case for, so without this a retired flag in a script would simply stop doing
    /// anything; the server's unknown-option trap would refuse it, but with a bare
    /// "Unknown option" and no word about why or what to do instead.
    /// </para>
    /// <para>
    /// Both hosts call <see cref="RejectRemoved"/> before any other option is applied,
    /// and <see cref="ConfigFileArgs"/> refuses the same names as <c>--config</c> keys
    /// before it resolves (or downloads) anything the file names.
    /// </para>
    /// </remarks>
    public static class RemovedCliFlags
    {
        /// <summary>
        /// The removed flags, each with advice for operators who still pass them.
        /// </summary>
        public static readonly IReadOnlyList<(string Flag, string Advice)> RemovedFlags = new[]
        {
            ("--qwen-image-lora",
                "it only applied to the retired Qwen-Image-Edit-2511 pipeline. "
                + "Qwen-Image-2.1 takes LoRA plug-ins with --lora <file> (plus --lora-scale and --lora-config)."),
            ("--offload-cpu",
                "it only applied to the retired Qwen-Image-Edit-2511 DiT. "
                + "Qwen-Image-2.1 keeps its weights resident; use smaller --width/--height if memory is short."),
            // The CLI alone spelled the penalty window this way; the server, the request
            // field (repeat_last_n) and TENSORSHARP_REPEAT_LAST_N all say repeat-last-n,
            // so a shared config's "repeat-last-n" key was silently dropped by the CLI.
            ("--penalty-last-n",
                "it was the CLI-only name of the repeat-penalty window. Use --repeat-last-n <N> instead, "
                + "the spelling both hosts and the repeat_last_n request field use."),
            // The standalone paged KV cache (RAM/SSD/Redis block tiers, TurboQuant codec) that
            // only --paged-bench built; the server accepted these and ignored them.
            ("--paged-kv", StandalonePagedKvRemoved),
            ("--no-paged-kv", StandalonePagedKvRemoved),
            ("--paged-kv-cache", StandalonePagedKvRemoved),
            ("--no-paged-kv-cache", StandalonePagedKvRemoved),
            ("--paged-kv-block-size", StandalonePagedKvRemoved),
            ("--paged-kv-ram-mb", StandalonePagedKvRemoved),
            ("--paged-kv-ssd-dir", StandalonePagedKvRemoved),
            ("--paged-kv-ssd-mb", StandalonePagedKvRemoved),
            ("--paged-kv-quant-bits", StandalonePagedKvRemoved),
            ("--paged-kv-redis-url", StandalonePagedKvRemoved),
            ("--paged-kv-redis-ttl", StandalonePagedKvRemoved),
            ("--paged-bench", StandalonePagedKvRemoved),
            ("--paged-bench-prompt", StandalonePagedKvRemoved),
            ("--paged-bench-trials", StandalonePagedKvRemoved),
            // Second spellings of the continuous-batching switch: one name per option.
            ("--paged-batching",
                "it was a second spelling of --continuous-batching. Use --continuous-batching instead."),
            ("--no-paged-batching",
                "it was a second spelling of --no-continuous-batching. Use --no-continuous-batching instead."),
            // Spellings from before the second video model: one name per option.
            ("--wan-vae", "it was the Wan-era spelling of --video-vae. Use --video-vae instead."),
            ("--wan-te", "it was the Wan-era spelling of --video-text-encoder. Use --video-text-encoder instead."),
            ("--wan-dit2", "it was the Wan-era spelling of --video-dit2. Use --video-dit2 instead."),
            ("--video-te", "it was a second spelling of --video-text-encoder. Use --video-text-encoder instead."),
        };

        private const string StandalonePagedKvRemoved =
            "the standalone paged KV cache it configured was removed. Prompt reuse across requests is the "
            + "engine's radix prefix cache, on by default (--no-prefix-cache or TS_SCHED_PREFIX_CACHE=0 turns it off).";

        /// <summary>
        /// Environment variables that were removed with a feature, and what to do instead. Nothing
        /// reads them any more, so a deployment still exporting one would silently run without what
        /// it asked for; both hosts refuse to start instead (<see cref="RejectRemovedEnvironment"/>).
        /// </summary>
        public static readonly IReadOnlyList<(string Name, string Advice)> RemovedEnvironmentVariables = new[]
        {
            ("TS_KV_PAGED_CACHE", StandalonePagedKvRemoved),
            ("TS_KV_BLOCK_SIZE", StandalonePagedKvRemoved),
            ("TS_KV_CACHE_MAX_RAM_MB", StandalonePagedKvRemoved),
            ("TS_KV_CACHE_SSD_DIR", StandalonePagedKvRemoved),
            ("TS_KV_CACHE_MAX_SSD_MB", StandalonePagedKvRemoved),
            ("TS_KV_PAGED_QUANT_BITS", StandalonePagedKvRemoved),
            ("TS_KV_CACHE_REDIS_URL", StandalonePagedKvRemoved),
            ("TS_KV_CACHE_REDIS_TTL_MINUTES", StandalonePagedKvRemoved),
            // Switches whose other setting was removed with its code path.
            ("TS_DSV41_RETAINED_CACHE", DeepSeekRetentionRemoved),
            ("TS_MTP_FOLD_CATCHUP",
                "the Qwen 3.5 / 3.6 draft head always folds its catch-up into the first draft step."),
            ("TS_MTP_FUSED_DRAFT",
                "the Qwen 3.5 / 3.6 draft head always uses its fused draft block where the backend supports it."),
            // Per-model switches for the per-sequence path: one switch covers every model.
            ("TS_QWEN35_BATCHED", PerModelBatchedRemoved),
            ("TS_GEMMA4_BATCHED", PerModelBatchedRemoved),
            // The legacy Gemma 4 model's switches (the model now runs on the shared decoder runtime).
            ("TS_GGML_FUSED_PLE", Gemma4LegacyRemoved),
            ("TS_GEMMA4_TP_FUSED_MOE", Gemma4LegacyRemoved),
            ("TS_BATCHED_FUSED_MOE", Gemma4LegacyRemoved),
            ("TS_GMTP_PROFILE", Gemma4LegacyRemoved),
            ("TS_MLX_LOCAL_KV_MATERIALIZE_INTERVAL", Gemma4LegacyRemoved),
            ("TS_GPTOSS_BATCHED", PerModelBatchedRemoved),
            // The legacy GPT-OSS model's switches (the family now runs on the shared decoder runtime).
            ("TS_GPTOSS_FUSED_DECODE_MAX_CTX", GptOssLegacyRemoved),
            ("TS_GPTOSS_FUSED_ATTN_MAX_SEQ", GptOssLegacyRemoved),
            ("TS_GPTOSS_PREFILL_F16", GptOssLegacyRemoved),
            ("TS_GPTOSS_PREFILL_CHUNK",
                "GPT-OSS runs on the shared decoder runtime, whose prompt steps every family sizes with TS_PREFILL_CHUNK "
                + "(the sliding-window layers' rings cap a step at 512 rows); the legacy GPT-OSS model that read it was removed."),
            ("TS_NEMOTRON_BATCHED", PerModelBatchedRemoved),
            // The legacy Nemotron-H model's switches (the family now runs on the shared decoder runtime).
            ("TS_NEMOTRON_MAMBA2_BATCHED_NATIVE", NemotronLegacyRemoved),
            ("TS_NEMOTRON_MAMBA2_NATIVE_PREFILL_MIN_TOKENS", NemotronLegacyRemoved),
            ("TS_MAMBA2_PREFILL_CACHE_MB", NemotronLegacyRemoved),
            ("TS_NEMOTRON_ATTN_SCORE_BUDGET_MB", NemotronLegacyRemoved),
            ("TS_NEMOTRON_MOE_PREFILL_BATCHED_MIN_TOKENS", NemotronLegacyRemoved),
            ("TS_NEMOTRON_MULTIMODAL_WARMUP", NemotronLegacyRemoved),
            ("TS_NEMOTRON_MULTIMODAL_WARMUP_TILES", NemotronLegacyRemoved),
            ("TS_TP_SNAPSHOT_TRACE", NemotronLegacyRemoved),
            ("TS_HUNYUAN_BATCHED", PerModelBatchedRemoved),
            ("TS_WAN_VAE", "every video model reads TS_VIDEO_VAE (--video-vae)."),
            ("TS_WAN_TE", "every video model reads TS_VIDEO_TEXT_ENCODER (--video-text-encoder)."),
            ("TS_WAN_DIT2", "every video model reads TS_VIDEO_DIT2 (--video-dit2)."),
            // Qwen-Image-2.1's retired transformers (the native whole graph and the pure-C# one): it runs on the diffusion
            // runtime's graph programs, which pick their kernels per backend.
            ("TS_QWEN21_FLASH", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_PAD_MASK", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_CUDNN_ATTENTION", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_CUBLAS_MATMUL", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_CUBLAS_MIN_ROWS", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_GRAPH_REUSE", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_GRAPH_TRACE", Qwen21KernelSwitchRemoved),
            ("TS_QWEN21_PREFIX_CACHE",
                "Qwen-Image-2.1 always caches its text and reference prefix's keys and values after the first step; a cache "
                + "larger than half the device's free memory is declined on its own and the request recomputes the prefix."),
            ("TS_QWEN21_PREFIX_CACHE_TYPE",
                "Qwen-Image-2.1's prefix cache stores what its attention reads (F16 on Metal and CUDA, F32 elsewhere), so cached "
                + "steps equal uncached ones; the 8-bit storage was removed."),
            ("TS_QWEN21_PREFIX_CACHE_MAX_MIB",
                "a Qwen-Image-2.1 prefix cache larger than half the device's free memory is declined on its own; the cap has "
                + "no replacement."),
            ("TS_QWEN21_CPU_MATMUL", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_CPU_GATHER_V", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_CPU_DEPTH", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_CPU_MLP_ROWS", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_CPU_ROUND_ACTIVATIONS", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_CPU_GELU_FP16", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_CPU_PROFILE", Qwen21CpuSwitchRemoved),
            ("TS_QWEN21_MEMORY",
                "Qwen-Image-2.1's run logs each phase's seconds and the residency plan ([diffusion] lines); the per-phase "
                + "process memory report has no replacement."),
            // Qwen-Image-2.1's companions (VAE, Qwen3-VL text encoder, its vision mode) keep their default paths only.
            ("TS_QWEN_VAE_GPU", Qwen21VaePathRemoved),
            ("TS_QWEN_VAE_FUSED", Qwen21VaePathRemoved),
            ("TS_QWEN21_VAE_FUSED", Qwen21VaePathRemoved),
            ("TS_QWEN21_VAE_ATTN", Qwen21VaePathRemoved),
            ("TS_QWEN_VAE_CONV_TILE_BYTES",
                "Qwen-Image-2.1's VAE splits a device convolution into bands once its im2col passes 1 GiB; the budget is fixed."),
            ("TS_QWEN_VAE_FUSED_IM2COL_BUDGET",
                "Qwen-Image-2.1's whole-VAE graph lowers a convolution to im2col up to 2 GiB of scratch; the budget is fixed."),
            ("TS_QWEN21_VAE_TRACE", Qwen21CompanionDiagnosticRemoved),
            ("TS_QWEN_VAE_PROFILE", Qwen21CompanionDiagnosticRemoved),
            ("TS_QWEN_VAE_POOL_TRACE", Qwen21CompanionDiagnosticRemoved),
            ("TS_QWEN_TE_FUSED",
                "Qwen-Image-2.1's text encoder runs its whole trunk as one graph on every GGML backend, and per operation on "
                + "the cpu backend; the switch between them was removed."),
            ("TS_QWEN_TE_CPU_MATMUL",
                "Qwen-Image-2.1's text encoder on the cpu backend projects through the 8-bit integer GEMM; the F32 GEMM was removed."),
            ("TS_QWEN21_TE_PRESCALE",
                "Qwen-Image-2.1's text encoder trunk multiplies without pre-scaling its activations; the older scaling was removed."),
            ("TS_QWEN_TE_TRACE_DIR", Qwen21CompanionDiagnosticRemoved),
            ("TS_QWEN_TE_TRACE_LAYER", Qwen21CompanionDiagnosticRemoved),
            ("TS_QWEN_TE_PROFILE", Qwen21CompanionDiagnosticRemoved),
            ("TS_QWEN21_VISION_FUSED",
                "Qwen-Image-2.1's vision encoder is the Qwen-VL vision tower's graph program on every backend; the switch "
                + "between the legacy fused and per-block paths was removed."),
            ("TS_H3_IMAGE_VAE_BATCH",
                "MiniMax-H3-Image's VAE decoder sizes its own programs (a row of tiles, at most 64); the native decoder whose "
                + "tiles a call it capped was removed with the legacy model."),
            // A diffusion model's int8 products are an option (design D4), one spelling for MiniMax-H3-Image and video.
            ("TS_H3_INT8_MATMUL",
                "a diffusion model's int8 products on ggml_cuda are the option --diffusion-products (the config key "
                + "diffusion-products): --diffusion-products int8 for the DiT's projections (the variable's 1), int8-all "
                + "with the VAE decoders' too (its all); the VAE's alone (its vae) has no replacement."),
            // MiniMax-H3 (video) runs on the diffusion runtime: its retired pipeline's and DiTs' switches.
            ("TS_H3_DIT_LAYERS",
                "MiniMax-H3's denoiser runs every block of its step program; the layer truncation of the retired native and "
                + "direct DiTs was removed (a component oracle of a model slice passes its block count to the denoiser)."),
            ("TS_H3_DIT_TRACE_DIR", H3LegacyDiagnosticRemoved),
            ("TS_H3_TRACE", H3LegacyDiagnosticRemoved),
            ("TS_H3_DUMP_VEL_V", H3LegacyDiagnosticRemoved),
            ("TS_H3_DUMP_VEL_A", H3LegacyDiagnosticRemoved),
            ("TS_H3_PHASE",
                "MiniMax-H3 on the diffusion runtime logs every phase and step's time ([diffusion] lines) without a switch."),
            ("TS_H3_PREFAULT",
                "MiniMax-H3 reads its denoiser file ahead of the upload, beside it, after the text encoder runs; the other "
                + "schedules of that read were removed with the retired pipeline."),
            ("TS_H3_PREFAULT_THREADS",
                "MiniMax-H3's denoiser read-ahead takes the readers every video model's does (TS_VIDEO_READAHEAD_WORKERS's default: "
                + "16 on Linux, 1 elsewhere); its own count was removed."),
            ("TS_H3_KEEP_RESIDENT",
                "MiniMax-H3's components stay on the device or are released by the diffusion runtime's residency plan, which "
                + "keeps everything that fits; the switch was removed with the retired pipeline."),
            // LTX 2.5 runs on the diffusion runtime: its retired direct denoiser's and pipeline's switches, and the prompt
            // encoder's candidate-kernel switches (each kept the default it had).
            ("TS_LTX25_CUDA_ATTN", Ltx25KernelSwitchRemoved),
            ("TS_LTX25_CUDA_FUSED_HEAD_GATE", Ltx25KernelSwitchRemoved),
            ("TS_LTX25_FUSED_ROPE", Ltx25KernelSwitchRemoved),
            ("TS_LTX25_CUDA_TILE", Ltx25KernelSwitchRemoved),
            ("TS_LTX25_CUDA_REQUIRE_TILE", Ltx25KernelSwitchRemoved),
            ("TS_LTX25_CUDA_F16_DEQUANT", Ltx25KernelSwitchRemoved),
            ("TS_LTX25_STAGE_TIMING",
                "LTX 2.5 on the diffusion runtime logs every phase's and step's time ([diffusion] and [ltx25-timing] lines) "
                + "without a switch; the synchronized per-stage timing of the retired direct denoiser was removed."),
            ("TS_LTX25_CUDA_PREFAULT",
                "LTX 2.5 always reads its CUDA weights into the file cache ahead of their upload; the switch was removed."),
            ("TS_LTX25_CUDA_PREFAULT_WORKERS",
                "LTX 2.5's CUDA weight read-ahead uses 8 readers on Linux and 1 elsewhere; its own count was removed."),
            ("TS_LTX25_CUDA_SOURCE_UPLOAD",
                "LTX 2.5 uploads its CUDA weights from the mapped checkpoint after the file-cache read-ahead; the opt-in "
                + "pinned source upload was removed."),
            ("TS_LTX25_DEVICE_PROMPT_MATH",
                "LTX 2.5's prompt encoder always rounds and rotates on the device where a kernel takes the tensor (bitwise "
                + "equal to the host path); the switch was removed."),
            ("TS_LTX25_CUDA_BF16_GEMM",
                "LTX 2.5's prompt encoder multiplies its BF16 projections natively on CUDA devices of compute capability 8 "
                + "or newer; the switch was removed."),
            ("TS_LTX25_MLX_BF16_GEMM",
                "LTX 2.5's prompt encoder accumulates every MLX projection in F32 through its bias; the BF16 candidate was "
                + "removed."),
            ("TS_WAN_DIT_CAPTURE",
                "Wan's DiT runs as the diffusion runtime's step programs, which every step of a geometry replays (both guidance "
                + "passes on one plan); the retired native graph's persistent-capture switch was removed."),
            ("TS_WAN_DIT_FLASH", WanKernelSwitchRemoved),
            ("TS_WAN_DIT_KV_F16", WanKernelSwitchRemoved),
            ("TS_WAN_DIT_FFN_CHUNK_MB",
                "Wan's DiT step program runs its feed-forward in token chunks of at most 256 MB of intermediate (the retired "
                + "graph's default) on the GGML backends; the switch was removed."),
            ("TS_WAN_DIT_TRACE", WanDebugSwitchRemoved),
            ("TS_WAN_DIT_MAX_LAYERS", WanDebugSwitchRemoved),
            ("TS_WAN_DEBUG_DUMP", WanDebugSwitchRemoved),
            ("TS_WAN_NO_RESIDENT", WanDebugSwitchRemoved),
            ("TS_WAN_DIRECT_TIMING",
                "Wan on the diffusion runtime logs every phase's and step's time ([diffusion], [wan-timing] and step lines) "
                + "without a switch; the synchronized per-phase timing of the retired direct DiT was removed."),
            ("TS_WAN_DIRECT_FUSED_ATTN",
                "Wan's direct cuda attention routes by work as it always did by default (the streaming kernel below 100 GFLOP, "
                + "chunked half-operand GEMMs above); the switch that forced the GEMMs everywhere was removed."),
            ("DIFFUSION_CPU_LEGACY", DiffusionCpuLegacyRemoved),
            ("DIFFUSION_CPU_LEGACY_MOE", DiffusionCpuLegacyRemoved),
            ("DIFFUSION_CPU_LEGACY_PROJ", DiffusionCpuLegacyRemoved),
            ("DIFFUSION_CPU_LEGACY_ATTN", DiffusionCpuLegacyRemoved),
            ("DIFFUSION_CPU_LEGACY_ROUTER", DiffusionCpuLegacyRemoved),
            ("DIFFUSION_NO_PKV", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_VRAM_HEADROOM_MB",
                "DiffusionGemma runs on the shared decoder runtime, whose expert placement keeps TS_VRAM_HEADROOM_MB of the device free "
                + "and runs the routed experts that do not fit from host memory; set TS_VRAM_HEADROOM_MB instead."),
            ("DIFFUSION_FUSED_PREFILL_ATTN", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_NO_FUSED_DECODE", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_CPU_ATTN_FAST", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_CPU_MOE_CHUNK", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_DEVICE_SAMPLE_FORCE", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_DEVICE_COPY_BUDGET_MB", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_SEGMENTED_DECODE", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_PIN_STREAMED", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_NO_FUSED_LMHEAD_TAIL", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_NO_DEVICE_SAMPLE", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_LMHEAD_BATCH_CAP_MB", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_ASYNC_COMPUTE", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_BATCHED_FORWARD", DiffusionGemmaLegacyRemoved),
            ("DIFFUSION_NO_SC",
                "DiffusionGemma's self-conditioning is always on when the checkpoint has its weights; the switch was removed with "
                + "the legacy model."),
            ("DIFFUSION_SC_TOPK",
                "DiffusionGemma's self-conditioning reads each position's top 32 tokens; the switch was removed with the legacy model."),
            ("DIFFUSION_IMAGE_BIDIRECTIONAL",
                "DiffusionGemma's image soft tokens always attend each other on the sliding-window layers (each image apart); "
                + "the switch was removed with the legacy model."),
            // Switches that restored the pure-C# CPU backend's previous kernels.
            ("TS_CPU_QGEMM", CpuPreviousKernelsRemoved),
            ("TS_CPU_FGEMM", CpuPreviousKernelsRemoved),
            ("TS_CPU_SGEMM", CpuPreviousKernelsRemoved),
            ("TS_CPU_SIMD_ELEMENTWISE", CpuPreviousKernelsRemoved),
            ("TS_QWEN_VAE_CPU", CpuPreviousKernelsRemoved),
            ("TS_QWEN_TE_CPU_GEMM", CpuPreviousKernelsRemoved),
            ("TS_QWEN_TE_CPU_ATTN", CpuPreviousKernelsRemoved),
            ("TS_QWEN35_VENC_CPU_GEMM", CpuPreviousKernelsRemoved),
            ("TS_QWEN35_VENC_CPU_ATTN", CpuPreviousKernelsRemoved),
            ("TS_DIRECT_QUANT_WEIGHTS",
                "the direct video networks always multiply quantized weights in their GGUF storage type."),
            ("TS_QWEN35_MIGRATE",
                "a lone Qwen 3.5 request always moves onto the batched path when a second one arrives; "
                + "--no-continuous-batching (TS_SCHED_DISABLE_BATCHED=1) keeps every request on the per-sequence path."),
            // Switches that restored an earlier kernel or engaged a measured-slower experiment.
            ("TS_MLX_BASELINE_STREAM", MlxKernelSwitchRemoved),
            ("TS_MLX_BASELINE_FREE", MlxKernelSwitchRemoved),
            ("TS_MLX_BASELINE_ASYNC_LAYER", MlxKernelSwitchRemoved),
            ("TS_MLX_CACHED_ATTENTION", MlxKernelSwitchRemoved),
            ("TS_MLX_DEVICE_ROUTER", MlxKernelSwitchRemoved),
            ("TS_MLX_DEVICE_MOE_ROUTING", MlxKernelSwitchRemoved),
            ("TS_MLX_DEVICE_KV_COPY", MlxKernelSwitchRemoved),
            ("TS_MLX_DISABLE_COMPILE", MlxKernelSwitchRemoved),
            ("TS_MLX_DISABLE_GDN_T1", MlxKernelSwitchRemoved),
            ("TS_MLX_GDN_BLOCKED", MlxKernelSwitchRemoved),
            ("TS_MLX_GDN_NATIVE", MlxKernelSwitchRemoved),
            ("TS_MLX_QWEN35_GDN_PACKED_KERNELS", MlxKernelSwitchRemoved),
            ("TS_MLX_QWEN35_GDN_PACKED_MIN_SEQ_LEN", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_KV_WRITE", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_PLE_GATE", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_Q8_MATMUL", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_Q8_RMSNORM_MATMUL", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_Q8_ADDMM_ADD", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_FFN", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_QKV_PREP", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_HEADDIM512_SDPA", MlxKernelSwitchRemoved),
            ("TS_MLX_HEAD_DIM256_ATTENTION", MlxKernelSwitchRemoved),
            ("TS_MLX_CHUNKED_VECTOR_PREFILL", MlxKernelSwitchRemoved),
            ("TS_MLX_FUSED_DEVICE_MOE", MlxKernelSwitchRemoved),
            ("TS_MLX_MOE_GATHER_QMM", MlxKernelSwitchRemoved),
            ("TS_MLX_MOE_FUSED_GATE_UP_SILU", MlxKernelSwitchRemoved),
            ("TS_MLX_QUANT_MATMUL_CONTIG", MlxKernelSwitchRemoved),
            ("TS_MLX_STRIDED_BOX_COPY", MlxKernelSwitchRemoved),
            ("TS_MLX_MIXED_GATE_UP_SPLIT", MlxKernelSwitchRemoved),
            ("TS_MLX_KQUANT_AFFINE", MlxKernelSwitchRemoved),
            ("TS_MLX_Q5K_RAW", MlxKernelSwitchRemoved),
            ("TS_MLX_Q5K_MATMUL4", MlxKernelSwitchRemoved),
            ("TS_MLX_Q6K_MATMUL4", MlxKernelSwitchRemoved),
            ("TS_MLX_Q6K_DEQUANT_GEMM", MlxKernelSwitchRemoved),
            ("TS_MLX_Q6K_AFFINE8", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ_DECODE_DOT8", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ2XXS_DISABLE_SG", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ4XS_DEQUANT_GEMM", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ4XS_MATMUL4", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ4XS_MATMUL4_SIMD", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ4XS_BATCHED_ROWS", MlxKernelSwitchRemoved),
            ("TS_MLX_IQ4XS_BATCHED_COLS", MlxKernelSwitchRemoved),
            ("TS_MLX_EVAL_DECODE_LAYER_BOUNDARIES", MlxKernelSwitchRemoved),
            ("TS_MLX_GEMMA4_EVAL_DECODE_LAYER_BOUNDARIES", MlxKernelSwitchRemoved),
            ("TS_MLX_EVAL_FINAL_LOGITS", MlxKernelSwitchRemoved),
            ("TS_MLX_QWEN_GPU_DEINTERLEAVE", MlxKernelSwitchRemoved),
            ("TS_MLX_FLASH_ATTN_DECODE_MIN_SEQ_LEN", MlxKernelSwitchRemoved),
            ("TS_MLX_SINKS_ATTN_MIN_KV_LEN", MlxKernelSwitchRemoved),
            ("FUSED_ATTN_LAYER_MIN_SEQ_LEN", MlxKernelSwitchRemoved),
            ("TS_MLX_GEMMA4_EVAL_EVERY_N_LAYERS", "every MLX model reads TS_MLX_EVAL_EVERY_N_LAYERS."),
            ("TS_MLX_MUSE_GLIMMER_EVAL_EVERY_N_LAYERS", "every MLX model reads TS_MLX_EVAL_EVERY_N_LAYERS."),
            ("TS_MLX_GEMMA4_LOCAL_KV_MATERIALIZE_INTERVAL", Gemma4LegacyRemoved),
            ("TS_MLX_MUSE_GLIMMER_KV_MATERIALIZE", MuseGlimmerLegacyRemoved),
            ("TS_MLX_PIPELINED_DECODE",
                "the CLI benchmark always uses the pipelined greedy decode where the model supports it."),
            // Switches that turned off a retained (replayed) whole-model graph or its pieces.
            ("TS_GPTOSS_FD_PERSIST", FusedGraphSwitchRemoved),
            ("TS_GPTOSS_BATCHED_ARENA", FusedGraphSwitchRemoved),
            ("TS_GEMMA4_FD_PERSIST", FusedGraphSwitchRemoved),
            ("TS_GEMMA4_METAL_PERSIST", FusedGraphSwitchRemoved),
            ("TS_QWEN35_FD_PERSIST", FusedGraphSwitchRemoved),
            ("TS_QWEN35_BFD_PERSIST", FusedGraphSwitchRemoved),
            ("TS_QWEN35_BATCHED_ARENA", FusedGraphSwitchRemoved),
            ("TS_QWEN35_METAL_ASYNC_SUBMIT", FusedGraphSwitchRemoved),
            ("TS_QWEN35_METAL_GDN_INPLACE_STATE", FusedGraphSwitchRemoved),
            ("TS_QWEN35_METAL_KV_CPY", FusedGraphSwitchRemoved),
            ("TS_QWEN35_VULKAN_FLASH", FusedGraphSwitchRemoved),
            ("TS_QWEN4EXP_BATCHED_ARENA", FusedGraphSwitchRemoved),
            ("TS_MUSE_GLIMMER_PERSIST", FusedGraphSwitchRemoved),
            ("TS_DFLASH_PERSIST", FusedGraphSwitchRemoved),
            ("TS_Q35_VERIFY_PERSIST", FusedGraphSwitchRemoved),
            ("TS_Q35_VERIFY_DEFER_STATE", FusedGraphSwitchRemoved),
            ("TS_Q35_VERIFY_STRIDED_VIEWS", FusedGraphSwitchRemoved),
            ("TS_Q35_MTP_DRAFT_PERSIST", FusedGraphSwitchRemoved),
            // Qwen 3.5 / Gemma 4 switches that turned a default path off.
            ("TS_QWEN35_FULL_DECODE", DefaultPathSwitchRemoved),
            ("TS_QWEN35_FUSED_REC_PREFILL", DefaultPathSwitchRemoved),
            ("TS_QWEN35_METAL_TOKEN_INPUT", DefaultPathSwitchRemoved),
            ("GDN_DISABLE_CHUNKED_PREFILL", DefaultPathSwitchRemoved),
            ("TS_QWEN35_FUSED_VERIFY", DefaultPathSwitchRemoved),
            ("TS_QWEN35_BATCHED_FUSED", DefaultPathSwitchRemoved),
            ("TS_QWEN35_STACKED_MOE", DefaultPathSwitchRemoved),
            ("TS_QWEN35_MROPE_NATIVE", DefaultPathSwitchRemoved),
            ("TS_QWEN35_MROPE_VERIFY", DefaultPathSwitchRemoved),
            ("TS_QWEN35_PREFILL_VERIFY", DefaultPathSwitchRemoved),
            ("TS_QWEN35_SPEC_DEVICE_STATE", DefaultPathSwitchRemoved),
            ("TS_QWEN35_TP_FUSED", DefaultPathSwitchRemoved),
            ("TS_QWEN35_TP_FUSED_DECODE", DefaultPathSwitchRemoved),
            ("TS_QWEN35_TP_FUSED_PREFILL", DefaultPathSwitchRemoved),
            ("TS_QWEN35_VENC_FUSED", DefaultPathSwitchRemoved),
            ("TS_QWEN35_VENC_FUSED_ATTN", DefaultPathSwitchRemoved),
            ("TS_QWEN_VISION_MERGED", QwenVisionTowerGraphSwitchRemoved),
            ("TS_QWEN_VISION_ROPE", QwenVisionTowerGraphSwitchRemoved),
            ("TS_QWEN_VISION_F16",
                "the Qwen-VL vision tower picks its products' precision per backend (F16 operands with F32 accumulation on "
                + "CUDA, F32 weights on the CPU backends); the switch was removed."),
            ("TS_QWEN_VISION_ATTN", QwenVisionTowerGraphSwitchRemoved),
            ("TS_QWEN_VISION_F32", QwenVisionTowerGraphSwitchRemoved),
            ("TS_QWEN35_VENC_TRACE",
                "the legacy Qwen vision encoder that printed the trace was removed; TS_QWEN_VISION_DUMP writes the tower's "
                + "projected rows and TS_GGML_NODE_PROFILE profiles its GGML programs."),
            ("TS_GEMMA4_VISION_DEVICE", Gemma4VisionTowerGraphSwitchRemoved),
            ("TS_GEMMA4_VISION_CUDA_DEVICE", Gemma4VisionTowerGraphSwitchRemoved),
            ("TS_GEMMA4_VISION_METAL_PRECISE", Gemma4VisionTowerGraphSwitchRemoved),
            ("TS_GEMMA4_VISION_METAL_MPS_MM", Gemma4VisionTowerGraphSwitchRemoved),
            ("TS_GEMMA4_VISION_SPATIAL_DEVICE", Gemma4VisionTowerGraphSwitchRemoved),
            ("TS_GEMMA4_VISION_CPU_Q16", Gemma4VisionTowerGraphSwitchRemoved),
            ("TS_VISION_STAGE", Gemma4VisionTraceRemoved),
            ("TS_VISION_TRACE", Gemma4VisionTraceRemoved),
            ("TS_VISION_PROF", Gemma4VisionTraceRemoved),
            ("TS_H3_DUMP_VIS",
                "MiniMax-H3's vision tower is the Qwen-VL graph tower; TS_QWEN_VISION_DUMP=<dir> writes its projected rows."),
            ("QWEN35_DISABLE_FUSED_FFN", DefaultPathSwitchRemoved),
            ("TS_GEMMA4_MOE_MODEL_DECODE", DefaultPathSwitchRemoved),
            ("TS_GEMMA4_FLASH_GLOBAL", DefaultPathSwitchRemoved),
            ("TS_GEMMA4_FLASH_F16KV", DefaultPathSwitchRemoved),
            ("TS_GEMMA4_FD_FOLD_LMHEAD", DefaultPathSwitchRemoved),
            ("TS_GEMMA4_TP_FUSED_DECODE", DefaultPathSwitchRemoved),
            ("TS_G4_WHOLE_PREFILL", DefaultPathSwitchRemoved),
            ("TS_G4_MM_PREFILL", DefaultPathSwitchRemoved),
            ("TS_G4_VERIFY_SWAPREV", DefaultPathSwitchRemoved),
            ("TS_G4_PLE_IN_KERNEL", DefaultPathSwitchRemoved),
            ("TS_GMTP_NO_FUSED", DefaultPathSwitchRemoved),
            ("TS_GMTP_PLE_IN_KERNEL", DefaultPathSwitchRemoved),
            ("TS_GMTP_NO_FOLD_HEAD", DefaultPathSwitchRemoved),
            ("TS_GMTP_NO_FAST_ROLLBACK", DefaultPathSwitchRemoved),
            ("TS_G4_VERIFY_NPAD", DefaultPathSwitchRemoved),
            ("TS_G4_GPU_MASK", DefaultPathSwitchRemoved),
            ("TS_G4_SWA_TILED", DefaultPathSwitchRemoved),
            ("TS_G4_FLASH_KV_PAD", DefaultPathSwitchRemoved),
            ("TS_G4_MOE_ATTN_TILED", DefaultPathSwitchRemoved),
            ("TS_QWEN35_VERIFY_RESIDENT", ExperimentRemoved),
            ("TS_QWEN35_BFD_NOMIRROR", ExperimentRemoved),
            ("TS_QWEN35_MLX_TENSOR_PAGED_ATTN", ExperimentRemoved),
            ("TS_GMTP_BATCHED_TRUNK", ExperimentRemoved),
            ("TS_QWEN35_BATCHED_GDN_NATIVE", ExperimentRemoved),
            ("TS_QWEN35_HOST_MOE_VERIFY", "every model reads TS_HOST_MOE_VERIFY."),
            ("TS_FUSED_LAYER_PREFILL", DefaultPathSwitchRemoved),
            ("TS_GEMMA4_FORCE_UNFUSED", DefaultPathSwitchRemoved),
            ("TS_PAGED_ATTN_KERNEL",
                "Mistral 3 and Hunyuan Dense run the native paged attention on the GGML backends and the managed one elsewhere."),
            ("TS_STRUCTURED_STREAM_BUFFER",
                "json_object streams incrementally and only json_schema buffers the whole response."),
            ("TS_GEMMA4_BATCHED_CAPS", Gemma4LegacyRemoved),
            ("TS_BATCHED_N1_FAST_PATH",
                "a lone request always takes the model's fused single-sequence decode where the model supports it; "
                + "the switch was removed."),
            // Second spellings of a surviving budget: one name per option.
            ("TS_RETAINED_FUSED_CACHE",
                "it was a second spelling of TS_RETAINED_FUSED_CACHE_MAX=0, which turns end-state retention off."),
            ("TS_PREFIX_CHECKPOINTS",
                "it was a second spelling of TS_PREFIX_CHECKPOINTS_MAX=0, which turns shared-prefix checkpoints off."),
            ("TS_GPTOSS_FUSED_DECODE", GptOssSwitchRemoved),
            ("TS_GPTOSS_MODEL_DECODE", GptOssSwitchRemoved),
            ("TS_GPTOSS_MODEL_PREFILL", GptOssSwitchRemoved),
            ("TS_GPTOSS_TP_FUSED_DECODE", GptOssSwitchRemoved),
            ("TS_GPTOSS_TP_EXPERT_PARALLEL", GptOssSwitchRemoved),
            ("TS_GPTOSS_MLX_MOE_GQMM", GptOssSwitchRemoved),
            ("TS_GPTOSS_MLX_MOE_SELFCHECK", GptOssSwitchRemoved),
            ("TS_GPTOSS_PAGED_ATTN_MANAGED", GptOssSwitchRemoved),
            // Direct-cuda switches back to an earlier kernel or off a CUDA graph.
            ("TS_CUDA_QMM_BATCHED", CudaKernelSwitchRemoved),
            ("TS_CUDA_QMM_VEC", CudaKernelSwitchRemoved),
            ("TS_CUDA_QMM_F16GEMM", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q80_F16_DEQUANT", CudaKernelSwitchRemoved),
            ("TS_CUDA_BF16_MATVEC", CudaKernelSwitchRemoved),
            ("TS_DSV4_BF16_MATVEC", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q40_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q80_VEC", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q4K_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q5K_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q6K_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_IQ2XXS_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_IQ2S_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_IQ2_VEC", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q81_WARP", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q80_MMQ", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q80_MMQ2", CudaKernelSwitchRemoved),
            ("TS_CUDA_Q8_DP4A", CudaKernelSwitchRemoved),
            ("TS_CUDA_GQA_PREFILL_WARP", CudaKernelSwitchRemoved),
            ("TS_CUDA_GQA_PREFILL_GROUP4", CudaKernelSwitchRemoved),
            ("TS_CUDA_FLASH_PREFILL", CudaKernelSwitchRemoved),
            ("TS_CUDA_FLASH2", CudaKernelSwitchRemoved),
            ("TS_CUDA_GQA_DECODE_GROUP4", CudaKernelSwitchRemoved),
            ("TS_CUDA_GDN_PREFILL_SPLIT", CudaKernelSwitchRemoved),
            ("TS_CUDA_PREFILL_GRAPH", CudaKernelSwitchRemoved),
            ("TS_CUDA_DECODE_GRAPH", CudaKernelSwitchRemoved),
            ("TS_CUDA_MOE_ONDEVICE", CudaKernelSwitchRemoved),
            ("TS_CUDA_MOE_PREFILL_GROUPED", CudaKernelSwitchRemoved),
            ("TS_CUDA_QWEN35_GDN_NATIVE", CudaKernelSwitchRemoved),
            ("TS_Q80_PAIR_SWAP",
                "it chose among the direct CUDA backend's Q8_0 pair kernels, which nothing launched any more; they were removed."),
            ("TS_TP_MOE_PREFILL_ONDEVICE", CudaKernelSwitchRemoved),
            ("TS_DSV4_MMA_EXPERTS", CudaKernelSwitchRemoved),
            ("TS_DSV4_STAGED_EXPERTS", CudaKernelSwitchRemoved),
            ("TS_DSV4_DSPARK_CAPTURE",
                "the DeepSeek V4.1 DSpark drafter always captures its target features; the switch was removed."),
            ("TS_DSV4_HC_NATIVE",
                "DeepSeek V4 picks the fused hyper-connection kernels or their decomposition from what the backend "
                + "supports; the switch was removed."),
            ("TS_GLM_HC_NATIVE",
                "GLM 5.3-Flash picks the fused hyper-connection kernels or their decomposition from what the backend "
                + "supports; the switch was removed."),
            ("TS_GLM_BATCHED_DECODE",
                "it was a second spelling of TS_BATCHED_FUSED_DECODE=0, which turns the batched decode off for every model."),
            ("TS_GLM_MTP",
                "the GLM native loader pages the NextN block in exactly when speculation (TS_SPEC / --spec) will use it."),
            // Model switches that turned a default path off, or engaged a never-default experiment.
            ("TS_Q4E_FUSED_ATTN", DefaultPathSwitchRemoved),
            ("TS_Q4E_FUSED_FFN", DefaultPathSwitchRemoved),
            ("TS_Q4E_FUSED_GDN", DefaultPathSwitchRemoved),
            ("TS_Q4E_SPAN_ATTN",
                "Qwen 3.8 attention layers always run inside the token-span graph; the per-layer attention "
                + "split was removed."),
            // Qwen 3.8 Flash Next's own GGML implementation (Qwen4ExpModel) was removed: the shared decoder runtime serves
            // every backend.
            ("TS_Q4E_ARENA_BATCHED_ATTN", Qwen4ExpModelRemoved),
            ("TS_Q4E_ARENA_BATCHED_GDN", Qwen4ExpModelRemoved),
            ("TS_Q4E_DEBUG_SPAN_INPUT", Qwen4ExpModelRemoved),
            ("TS_Q4E_DEBUG_SPAN_INPUT_LAYER", Qwen4ExpModelRemoved),
            ("TS_Q4E_DEBUG_SPAN_LAYERS", Qwen4ExpModelRemoved),
            ("TS_Q4E_DISABLE_ARENA_DECODE", Qwen4ExpModelRemoved),
            ("TS_Q4E_DRIVER_DUMP", Qwen4ExpModelRemoved),
            ("TS_Q4E_DRIVER_TRACE", Qwen4ExpModelRemoved),
            ("TS_Q4E_EXPERT_CACHE_CAPTURE_DIR", Qwen4ExpModelRemoved),
            ("TS_Q4E_EXPERT_CACHE_REFERENCE_DIR", Qwen4ExpModelRemoved),
            ("TS_Q4E_GDN_VERIFY", Qwen4ExpModelRemoved),
            ("TS_Q4E_LAYER_SPLIT", Qwen4ExpModelRemoved),
            ("TS_Q4E_LOG", Qwen4ExpModelRemoved),
            ("TS_Q4E_METAL_FUSE", Qwen4ExpModelRemoved),
            ("TS_Q4E_NODE_DUMP", Qwen4ExpModelRemoved),
            ("TS_Q4E_NODE_DUMP_LAYER", Qwen4ExpModelRemoved),
            ("TS_Q4E_PLE_PREFETCH", Qwen4ExpModelRemoved),
            ("TS_PLE_EXPLICIT_READ", Qwen4ExpModelRemoved),
            ("TS_Q4E_PREFILL_COMBINE", Qwen4ExpModelRemoved),
            ("TS_Q4E_PROFILE", Qwen4ExpModelRemoved),
            ("TS_Q4E_PROMPT_SPAN_CAP", Qwen4ExpModelRemoved),
            ("TS_Q4E_QSA_POOL_CACHE", Qwen4ExpModelRemoved),
            ("TS_Q4E_QSA_SPARSE_FA", Qwen4ExpModelRemoved),
            ("TS_Q4E_SNAPSHOT_GPU", Qwen4ExpModelRemoved),
            ("TS_Q4E_SPAN_TRACE", Qwen4ExpModelRemoved),
            ("TS_Q4E_TEST_BATCHED_VERIFY", Qwen4ExpModelRemoved),
            ("TS_Q4E_TEST_MMVQ_CHANNELS", Qwen4ExpModelRemoved),
            ("TS_Q4E_VERIFY_ROW_COMMIT", Qwen4ExpModelRemoved),
            ("TS_Q4E_VERIFY_ROW_KERNELS", Qwen4ExpModelRemoved),
            ("TS_HOST_MOE_EXPERT_CACHE_MB", HostMoeExpertCacheRemoved),
            ("TS_HOST_MOE_EXPERT_CACHE_LAYERS", HostMoeExpertCacheRemoved),
            ("TS_HOST_MOE_EXPERT_CACHE_BRIDGE", HostMoeExpertCacheRemoved),
            ("TS_HOST_MOE_EXPERT_CACHE_OUTPUT_BRIDGE", HostMoeExpertCacheRemoved),
            ("TS_HOST_MOE_EXPERT_CACHE_PREFETCH", HostMoeExpertCacheRemoved),
            ("TS_HOST_MOE_EXPERT_CACHE_DIAGNOSTICS", HostMoeExpertCacheRemoved),
            ("TS_Q4E_VISION_MERGER_ERF",
                "Qwen 3.8 Flash Next's vision merger keeps its tanh GELU (the shipped projector's validated default); the "
                + "erf opt-in of the removed Qwen4ExpModel was removed."),
            ("TS_GGML_TP_FUSED_MATMUL",
                "the single-thread multi-rank linear it engaged (never the default) allocated a device buffer per rank "
                + "per call and measured 2.3x slower on Qwen 3.5 35B (ggml_cuda --tp 2); local TP always runs the per-rank path."),
            ("TS_GRAPH_TENSOR_PARALLEL",
                "the shared decoder runtime's tensor parallelism on ggml's meta device (never the default) was removed: it no longer "
                + "loaded a model, and --tp runs each rank's shard as its own graph, the ranks' graphs reducing together."),
            ("TS_SCHED_PIPELINE_DECODE",
                "no model keeps two decode groups in flight any more (the layer-split engine that did was removed); every "
                + "decode step runs its sequences as one batch, and the switch was removed with the pipelined path."),
            ("TS_GGML_CUDA_STRUCTURAL_CAUSAL_MASKS",
                "prompt steps on ggml_cuda always take their causal masks as patterns the device fills, with the bits the host had "
                + "filled and uploaded; the switch was removed."),
            // (2026-12-27: the prompt kernels of ggml_metal had a switch each.)
            ("TS_METAL_HC_PROMPT", PartOfMetalStepKernels("a prompt's hyper-connections are", 4)),
            ("TS_METAL_HC_READ", PartOfMetalStepKernels("a prompt's hyper-connections are", 4)),
            ("TS_METAL_QSA_ATTN_MM", PartOfMetalStepKernels("a prompt's attention on the Metal 4 tensor API is", 128)),
            ("TS_METAL_QSA_SELECT", PartOfMetalStepKernels("the choice of a QSA layer's cells is", 256)),
            ("TS_METAL_PROMPT_OPS_MIN_ROWS",
                "every step of more than 16 rows takes the prompt kernels of ggml_metal; the number of rows is no setting any more."),
            ("TS_TOKEN_SAMPLER_SIMD",
                "the sampler always reads a row of logits in blocks with vector instructions; there is nothing to turn on."),
            ("TS_SCHED_PREFILL_FCFS", PromptOrderSwitchRemoved),
            ("TS_SCHED_MIXED_PREFILL_FCFS", PromptOrderSwitchRemoved),
            ("TS_SCHED_MIXED_STEP",
                "no model carries a prompt chunk inside its batched verify any more (the direct-CUDA Qwen engine that did was "
                + "removed); TS_SCHED_MIXED_PREFILL_TOKENS still bounds a step's prompt tokens beside its decodes."),
            ("TS_DSV41_TP",
                "--tp N enables DeepSeek V4.1 routed-MoE tensor parallelism (2..8 GPUs); the environment entry "
                + "point was removed."),
            ("TS_DSV4_NGPU",
                "it was a second spelling of the GPU count: --layer-split N places whole layers on N GPUs and "
                + "--tp N selects tensor parallelism (there is no all-visible-GPUs shorthand)."),
            ("TS_GLM_NGPU",
                "it was a second spelling of the GPU count: --layer-split N places whole layers on N GPUs and "
                + "--tp N selects tensor parallelism (there is no all-visible-GPUs shorthand)."),
            ("TS_DISABLE_FUSED_DENSE_FFN", DefaultPathSwitchRemoved),
            ("TS_ENCODER_YIELD", DefaultPathSwitchRemoved),
            ("TS_GEMMA4V_FUSED", DefaultPathSwitchRemoved),
            ("TS_GGML_FUSED_NORM_ADD", DefaultPathSwitchRemoved),
            ("TS_GGML_MOE_FUSED_DECODE", DefaultPathSwitchRemoved),
            ("TS_QWEN_VAE_POOL", DefaultPathSwitchRemoved),
            ("TS_QWEN_VAE_POOL_TRIM", DefaultPathSwitchRemoved),
            ("TENSORSHARP_CUDA_POOL",
                "the direct CUDA backend always pools device memory; TENSORSHARP_CUDA_POOL_MAX_MB / "
                + "_LARGE_MB size the cache (0 caches nothing)."),
            ("TS_Q4E_TOKEN_GRAPH", DefaultPathSwitchRemoved),
            ("TS_Q4E_FLASH_ATTN", DefaultPathSwitchRemoved),
            ("TS_Q4E_GRAPH_UID", DefaultPathSwitchRemoved),
            ("TS_Q4E_SPAN_STATE", DefaultPathSwitchRemoved),
            ("TS_Q4E_SPAN_REBUILD", ExperimentRemoved),
            ("TS_Q4E_SPAN_FA_MAX", ExperimentRemoved),
            ("TS_Q4E_GDN_MAX_LAYERS", ExperimentRemoved),
            ("TS_Q4E_RES_RESIDENT", ExperimentRemoved),
            ("TS_Q4E_RETAINED_CACHE", Qwen4ExpRetentionRemoved),
            ("TS_Q4E_RETAINED_CACHE_MB", Qwen4ExpRetentionRemoved),
            ("TS_NEMOTRON_FLASH_DECODE", DefaultPathSwitchRemoved),
            ("TS_NEMOTRON_LINEAR_RESIDUAL_FUSED", DefaultPathSwitchRemoved),
            ("TS_NEMOTRON_MAMBA2_NATIVE_DECODE", DefaultPathSwitchRemoved),
            ("TS_NEMOTRON_MAMBA2_NATIVE_PREFILL", DefaultPathSwitchRemoved),
            ("TS_NEMOTRON_MOE_PREFILL_BATCHED", DefaultPathSwitchRemoved),
            ("TS_MUSE_GLIMMER_FUSED", DefaultPathSwitchRemoved),
            ("TS_MUSE_GLIMMER_FUSED_CPU", DefaultPathSwitchRemoved),
            ("TS_MUSE_GLIMMER_TP_FUSED", DefaultPathSwitchRemoved),
            ("TS_MUSE_GLIMMER_VENC_FUSED", DefaultPathSwitchRemoved),
            ("TS_MUSE_GLIMMER_INGRAPH_EMBED",
                "Muse-Glimmer binds the embedding table in-graph exactly where it costs no second copy "
                + "(a tied LM head, Metal, CPU); the override was removed."),
            ("TS_MUSE_GLIMMER_VENC_F32",
                "the Muse-Glimmer vision tower keeps its quantized weights wherever the backend can multiply them; "
                + "the F32 override was removed."),
            ("TS_MUSE_GLIMMER_GELU_TANH",
                "the Muse-Glimmer vision tower always uses the reference erf GELU; the tanh approximation was removed."),
            // The legacy Muse-Glimmer model (stage S9 of docs/design/muse-glimmer-unified.md): the shared decoder runtime
            // sizes its rings and prompt steps itself and reads none of these.
            ("TS_MUSE_GLIMMER_PREFILL_CHUNK",
                "Muse-Glimmer runs on the shared decoder runtime, whose prompt steps follow TS_SCHED_MAX_BATCHED_TOKENS and its "
                + "sliding-window rings (512 rows a step); the legacy model's prefill chunk was removed with it."),
            ("TS_MUSE_GLIMMER_SWA_RING", MuseGlimmerRingsRemoved),
            ("TS_MUSE_GLIMMER_SWA_ROWS", MuseGlimmerRingsRemoved),
            ("TS_MUSE_GLIMMER_LAYER_TRACE", MuseGlimmerTraceRemoved),
            ("TS_MUSE_GLIMMER_LAYER_TRACE_POS", MuseGlimmerTraceRemoved),
            ("TS_MUSE_GLIMMER_LAYER_TRACE_N", MuseGlimmerTraceRemoved),
            ("TS_MUSE_GLIMMER_LAYER_TRACE_DIR", MuseGlimmerTraceRemoved),
            ("TS_MUSE_GLIMMER_VENC_TRACE",
                "the legacy Muse-Glimmer per-op vision tower that printed the trace was removed; the graph tower runs on every "
                + "backend and TS_GGML_NODE_PROFILE profiles its GGML programs."),
            ("TS_MUSE_GLIMMER_MLX_STAGE_PROFILE",
                "the legacy Muse-Glimmer MLX pipelined decode it profiled was removed; Muse-Glimmer decodes on the shared "
                + "decoder runtime on MLX too."),
            ("TS_MLX_KV_MATERIALIZE_INTERVAL", MuseGlimmerLegacyRemoved),
            ("TS_DFLASH_FUSED", DefaultPathSwitchRemoved),
            ("TS_DFLASH_BATCHED_INJECT",
                "a batched speculative step writes every request's DFlash ring catch-up in one graph program wherever the "
                + "drafter runs as graph programs; the ggml_cuda switch read only by a deferred inject nothing started was removed."),
            ("TS_NEMOTRON_LINEAR_RESIDUAL_FUSED_PREFILL", ExperimentRemoved),
            ("TS_NEMOTRON_MOE_PREFILL_FUSED", ExperimentRemoved),
            ("TS_CUDA_Q8_MMA", ExperimentRemoved),
            ("TS_CUDA_MOE_PREFILL_ONDEVICE", ExperimentRemoved),
            ("TS_CUDA_GEMMA4_GLOBAL_GEMM_ATTN", ExperimentRemoved),
            ("TS_GGML_REUSE_COMPUTE_BUF", DefaultPathSwitchRemoved),
            ("TSG_USE_FLASH_ATTN_PREFILL", DefaultPathSwitchRemoved),
            ("TS_EMBEDDING_Q8_F32", ExperimentRemoved),
            ("TS_GLM_FA",
                "GLM 5.x uses flash attention wherever the backend supports it (the backend probe decides); the switch was removed."),
            ("TS_GLM_FUSED_LID",
                "GLM 5.x uses the fused lightning indexer wherever the backend supports it (the backend probe decides); the switch was removed."),
            ("TS_GLM_TOPK",
                "GLM 5.x always attends through the indexer's sparse top-k selection past top_k; the dense A/B was removed."),
            ("TS_GLM_TP_FUSED", DefaultPathSwitchRemoved),
            ("TS_GLM_VENC_FUSED", DefaultPathSwitchRemoved),
            ("TS_JSON_GRAMMAR",
                "json_object / json_schema always decode under the JSON grammar; the prompt-and-repair fallback "
                + "was removed (a schema the grammar cannot express still falls back to the first-token constraint)."),
            ("TS_JSON_FORCE_OPEN",
                "the first-token constraint always applies where no grammar can be built for the requested format; "
                + "the switch was removed."),
            // The direct-CUDA engines of the Qwen 3.5 / 3.6 / 3.8 family (Qwen35CudaModel) and of Qwen 3.8 Flash Next
            // (Qwen4ExpCudaModel) were removed: the shared decoder runtime serves both on every backend, --backend cuda
            // included. Their switches, and NInfer artifact support, went with them.
            ("TS_Q35_ATTN8", Qwen35CudaModelRemoved),
            ("TS_Q35_ATTN8_CHECK", Qwen35CudaModelRemoved),
            ("TS_Q35_ATTN_PREFILL", Qwen35CudaModelRemoved),
            ("TS_Q35_CUDA_GRAPHS", Qwen35CudaModelRemoved),
            ("TS_Q35_DECODE_ATTN_PIPE", Qwen35CudaModelRemoved),
            ("TS_Q35_DRAFT_SPLITK", Qwen35CudaModelRemoved),
            ("TS_Q35_GDN_PREPARED_PREFILL", Qwen35CudaModelRemoved),
            ("TS_Q35_GEMM_SPLITK", Qwen35CudaModelRemoved),
            ("TS_Q35_GREEDY_VERIFY", Qwen35CudaModelRemoved),
            ("TS_Q35_HOST_CACHE_MB", Qwen35CudaModelRemoved),
            ("TS_Q35_MIXED_FP4_VERIFY", Qwen35CudaModelRemoved),
            ("TS_Q35_MIXED_STEP", Qwen35CudaModelRemoved),
            ("TS_Q35_NATIVE", Qwen35CudaModelRemoved),
            ("TS_Q35_PROJECTION_TRACE", Qwen35CudaModelRemoved),
            ("TS_Q35_RECLAIM_VISION_POOL", Qwen35CudaModelRemoved),
            ("TS_Q35_SERVING_TRACE", Qwen35CudaModelRemoved),
            ("TS_Q35_SERVING_TRACE_FILE", Qwen35CudaModelRemoved),
            ("TS_Q35_SHARED_PREFIX_ATTN", Qwen35CudaModelRemoved),
            ("TS_Q35_SHARED_PREFIX_CHECK", Qwen35CudaModelRemoved),
            ("TS_Q35_SHARED_SCRATCH", Qwen35CudaModelRemoved),
            ("TS_Q35_T1_GEMV", Qwen35CudaModelRemoved),
            ("TS_Q35_TOPK_PARTITIONED", Qwen35CudaModelRemoved),
            ("TS_Q35_UBATCH", Qwen35CudaModelRemoved),
            ("TS_Q35_VERIFY_CACHE_BUDGET_MB", Qwen35CudaModelRemoved),
            ("TS_Q35_VERIFY_DECODE_Q81", Qwen35CudaModelRemoved),
            ("TS_Q35_VERIFY_GRAPHS", Qwen35CudaModelRemoved),
            ("TS_Q35_VERIFY_REPLAY", Qwen35CudaModelRemoved),
            ("TS_Q35_VERIFY_SNAPSHOTS", Qwen35CudaModelRemoved),
            ("TS_MOE_TIER_ADAPT_ASYNC", Qwen4ExpCudaModelRemoved),
            ("TS_MOE_TIER_ADAPT_EVERY", Qwen4ExpCudaModelRemoved),
            ("TS_MOE_TIER_ADAPT_PROMPT_SWAPS", Qwen4ExpCudaModelRemoved),
            ("TS_MOE_TIER_ADAPT_SWAPS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_ATTN_GQA", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_ATTN_MMA", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_ATTN_SPLITS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_BATCHED_ATTN", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_BATCHED_VERIFY_ROWS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_BATCH_GRAPHS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_BATCH_GRAPHS_MAX", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_BF16_ROUTER", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_COLLAPSE_Q81", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_DECODE_LANES", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_DOORBELL_SKIP", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_DRAFT_PICK_SPLIT", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_DRAFT_VOCAB", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_EXPERT_READERS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_EXPERT_VEC", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_EXPERT_VRAM_GB", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_FORK_SHEXP", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_FUSE_HC", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_GDN_CHUNKED", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_GRAPHS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_GREEDY_VERIFY", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_GROUP_EXPERTS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_GROUP_F16", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_HOST_EXPERTS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_HOST_EXPERTS_PIN", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_HOST_EXPERT_ROWS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_HYBRID_MISSES", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_HYBRID_SPLIT", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_KV_RESIDENT", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_LANES", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_CHAIN", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_CHAIN_SPLIT", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_D2D", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_FOLLOW", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_KV_ONLY", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_PROMPT", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_MTP_RESUME", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PERF", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PERF_SAMPLE", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PERF_SAMPLE_MIN_MS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PHASE", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PIPELINE_OVER_SPEC", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PLACEMENT_SLOTS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PLE_GATHER_THREADS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PLE_RAM", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PROMPT_GROUP", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PROMPT_PIPELINE", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_PROMPT_PREFETCH", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_Q2_0_PROMPT_GEMM", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_Q80_PAIR", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_QSA_SCORES_MMA", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_REWIND_CHECKPOINT", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_SLOT_TOKENS", Qwen4ExpCudaModelRemoved),
            ("TS_Q4E_UBATCH", Qwen4ExpCudaModelRemoved),
            ("TS_NINFER_GGUF_DIR", NinferRemoved),
            ("TS_Q35_NINFER_A16_AUTO", NinferRemoved),
            ("TS_Q35_NINFER_A16_BATCH_EXACT_PTX", NinferRemoved),
            ("TS_Q35_NINFER_A16_LEGACY_EXACT_PTX", NinferRemoved),
            ("TS_Q35_NINFER_A16_PTX", NinferRemoved),
            ("TS_Q35_NINFER_DECODE_GRAPHS", NinferRemoved),
            ("TS_Q35_NINFER_DRAFT_PTX", NinferRemoved),
            ("TS_Q35_NINFER_DRAFT_SHORTLIST_PTX", NinferRemoved),
            ("TS_Q35_NINFER_EMBEDDING", NinferRemoved),
            ("TS_Q35_NINFER_EXACT_VERIFY_PTX", NinferRemoved),
            ("TS_Q35_NINFER_FI_BRIDGE_PTX", NinferRemoved),
            ("TS_Q35_NINFER_FI_MANIFEST", NinferRemoved),
            ("TS_Q35_NINFER_GATEUP_SWIGLU", NinferRemoved),
            ("TS_Q35_NINFER_GDN_CHUNK", NinferRemoved),
            ("TS_Q35_NINFER_GDN_CHUNK_PTX", NinferRemoved),
            ("TS_Q35_NINFER_KERNELS", NinferRemoved),
            ("TS_Q35_NINFER_KV", NinferRemoved),
            ("TS_Q35_NINFER_PREFILL_ATTN", NinferRemoved),
            ("TS_Q35_NINFER_PREFILL_ATTN_PTX", NinferRemoved),
            ("TS_Q35_NINFER_PREFILL_ATTN_THREADS", NinferRemoved),
            ("TS_Q35_NINFER_PREFILL_EPILOGUE", NinferRemoved),
            ("TS_Q35_NINFER_PTX", NinferRemoved),
            ("TS_Q35_NINFER_REPACK", NinferRemoved),
            ("TS_Q35_NINFER_REPACK_PTX", NinferRemoved),
            ("TS_Q35_NINFER_RESIDUAL_NORM", NinferRemoved),
            ("TS_Q35_NINFER_VERIFY", NinferRemoved),
            ("TS_Q35_NINFER_VERIFY8_GEMM", NinferRemoved),
            // DeepSeek V4 / V4.1's legacy engines (the native whole-model graph, the managed CPU and CUDA executors,
            // the direct-CUDA engine), replaced by the shared decoder runtime (docs/design/deepseek-unified.md §9).
            ("TS_DSV4_UBATCH",
                "DeepSeek V4 / V4.1 run on the shared decoder runtime, which sizes its prompt steps itself; "
                + "TS_SCHED_PREFILL_CHUNK and the other TS_SCHED_* budgets bound them."),
            ("TS_DSV4_THREADS",
                "DeepSeek V4 / V4.1 run on the shared decoder runtime; TS_CPU_THREADS sets the CPU threads, as for every family."),
            ("TS_DSV4_PERF", DeepSeekTraceRemoved),
            ("TS_DSV4_NODE_DUMP", DeepSeekTraceRemoved),
            ("TS_DSV4_NODE_DUMP_LIMIT", DeepSeekTraceRemoved),
            ("TS_DSV41_TRACE_DIR", DeepSeekTraceRemoved),
            ("TS_DSV4_CPU_TRACE_DIR", DeepSeekTraceRemoved),
            ("TS_DSV4_CPU_TRACE_NT", DeepSeekTraceRemoved),
            ("TS_DSV4_CPU_DEBUG", DeepSeekTraceRemoved),
            ("TS_DSV4_CUDA_TRACE_DIR", DeepSeekTraceRemoved),
            ("TS_DSV4_CUDA_DEBUG", DeepSeekTraceRemoved),
            ("TS_DSV4_CUDA_SYNCDBG", DeepSeekTraceRemoved),
            ("TS_DSV41_VISION_TRACE_DIR", DeepSeekTraceRemoved),
            ("TS_DSV4_VRAM_RESERVE_MB",
                "DeepSeek V4 / V4.1 run on the shared decoder runtime, which plans device memory from the device "
                + "budget and caches its own graphs; the native reserve was removed with the legacy engine."),
            ("TS_DSV4_GRAPH_CACHE", DeepSeekLegacyRemoved),
            ("TS_DSV4_GRAPH_CACHE_HEADROOM_MB", DeepSeekLegacyRemoved),
            ("TS_DSV4_FUSED", DeepSeekKernelSwitchRemoved),
            ("TS_DSV4_FA", DeepSeekKernelSwitchRemoved),
            ("TS_DSV4_GATHER", DeepSeekKernelSwitchRemoved),
            ("TS_DSV41_SPARSE_FA", DeepSeekKernelSwitchRemoved),
            ("TS_DSV41_COMPACT_RAW_GATHER", DeepSeekKernelSwitchRemoved),
            ("TS_DSV41_MQA_DECODE", DeepSeekKernelSwitchRemoved),
            ("TS_DSV41_VISION_BF16_GEMM", DeepSeekKernelSwitchRemoved),
            ("TS_DSV41_VISION_FA", DeepSeekKernelSwitchRemoved),
            ("TS_DSV4_SELECT_KEYS", DeepSeekKernelSwitchRemoved),
            ("TS_DSV4_GEMV_BLOCK", DeepSeekKernelSwitchRemoved),
            ("TS_DSV41_ALLOW_NON_CUDA_GPU",
                "not needed: DeepSeek V4.1 runs on every GGML backend (ggml_metal and ggml_vulkan included)."),
            ("TS_DSV41_KV_MIRRORS", DeepSeekPlacementRemoved),
            ("TS_DSV41_TP_HOST_TOKENS", DeepSeekPlacementRemoved),
            ("TS_DSV41_HOST_LANE", DeepSeekPlacementRemoved),
            ("TS_DSV41_LOOKAHEAD", DeepSeekPlacementRemoved),
            ("TS_DSV41_ENGRAM_DEVICE",
                "DeepSeek V4.1 runs on the shared decoder runtime, whose placement plan places the Engram tables "
                + "(priced like experts)."),
            ("TS_DSV41_REWIND_CHECKPOINT",
                "DeepSeek V4.1 runs on the shared decoder runtime, whose prefix checkpoints cover rewinds "
                + "(TS_PREFIX_CHECKPOINTS_MAX bounds them)."),
            ("TS_DSV41_RETAINED_CACHE_MB", DeepSeekRetentionRemoved),
            ("TS_DSV41_ENGRAM_WARM", DeepSeekLoaderRemoved),
            ("TS_DSV41_ENGRAM_THREADS", DeepSeekLoaderRemoved),
            ("TS_DSV41_ENGRAM_RANDOM", DeepSeekLoaderRemoved),
            ("TS_DSV4_MMAP", DeepSeekLoaderRemoved),
            ("TS_DSV4_MLOCK", DeepSeekLoaderRemoved),
            ("TS_DSV4_SPINPOOL", DeepSeekLoaderRemoved),
            ("TS_DSV4_BUFFER_SHARDS", DeepSeekLoaderRemoved),
            ("TS_DSV4_LOAD_CONTIGUOUS", DeepSeekLoaderRemoved),
            ("TS_DSV4_LOAD_DROP_CACHE", DeepSeekLoaderRemoved),
            ("TS_DSV4_WARM_PREAD", DeepSeekLoaderRemoved),
            ("TS_DSV4_MOE_MMAP", DeepSeekLoaderRemoved),
            ("TS_DSV4_LOAD_THREADS", DirectCudaUploaderRemoved),
            ("TS_DSV4_LOAD_CHUNK_MB", DirectCudaUploaderRemoved),
            ("TS_DSV4_LOAD_STATS", DirectCudaUploaderRemoved),
            // GLM-5.3 Flash's legacy engines (the managed per-op path, the native whole-model graph's g5n code, the direct-CUDA
            // engine), replaced by the shared decoder runtime (docs/design/glm53flash-unified.md §9). The other TS_GLM_*
            // variables stay: glm-dsa's native executor still reads them (GLM-5.3 Flash ignores them).
            ("TS_GLM_PERF",
                "the direct-CUDA GLM-5.3 Flash engine that timed its stages was removed; GLM-5.3 Flash runs on the shared "
                + "decoder runtime (--backend cuda on its CUDA graph executor: TS_CUDA_PROFILE; GGML backends: TS_GGML_NODE_PROFILE)."),
            ("TS_GLM_GRAPHS",
                "the direct-CUDA GLM-5.3 Flash engine that captured its decode steps was removed; GLM-5.3 Flash runs on the "
                + "shared decoder runtime, whose executors capture and cache their own graphs."),
            ("TS_KDA_SCAN_R4",
                "the direct-CUDA GLM-5.3 Flash engine whose KDA scan it selected was removed; GLM-5.3 Flash runs on the shared "
                + "decoder runtime, whose executors run the KDA scan they measured fastest on the device."),
            ("TS_LOAD_THREADS", DirectCudaUploaderRemoved),
            ("TS_LOAD_CHUNK_MB", DirectCudaUploaderRemoved),
            ("TS_LOAD_STATS", DirectCudaUploaderRemoved),
            ("TS_GLM_TP_GRAPH_OPTIMIZE",
                "it tuned GLM-5.3 Flash's segmented tensor-parallel graphs in the native GLM executor, which were removed; "
                + "GLM-5.3 Flash's --tp runs on the shared decoder runtime, and glm-dsa's --tp never used those graphs."),
            // The 2026-12 legacy cleanup: switches whose readers had lost their last caller, second spellings, and
            // opt-ins back to a path the default replaced.
            ("TS_SPEC_TURNS",
                "speculative turns served the removed Qwen4ExpModel's trunk; concurrent requests on the shared decoder "
                + "runtime verify their drafts together in one batched step."),
            ("TS_MLX_GDN_ROWS_FUSED",
                "it selected a kernel of the removed Qwen35Model's MLX GatedDeltaNet; the MLX graph executor always keeps a "
                + "verify window's per-row recurrent states with one kernel a layer."),
            ("TS_HOST_MOE_VERIFY",
                "the on-GPU reference chain it built went with the legacy models' native graphs (nothing had read the "
                + "variable since); TS_HOST_MOE_DEBUG prints each seam's activation norms."),
            ("TS_SWA_DECODE_FLAT",
                "it switched the saturated sliding-window read of the legacy Gemma 4 native graph, removed with that model; "
                + "the shared decoder runtime's rings are read flat once saturated."),
            ("TS_PREFILL_LEARNED_STEP_CAP",
                "a prompt step that does not fit always halves for its own request alone; the model-wide cap it "
                + "switched back to was removed."),
            ("TS_INKLING_SPLIT_ROWS",
                "the split-rows verify kernel it turned on (measured slower than the per-row kernel) was removed."),
            ("TS_INKLING_CAPTURE_ALL",
                "the experiment it turned on (every replayable Inkling graph captured through the fused-op backend) was removed."),
            ("TS_MPS_CONV_STAGED",
                "MPSGraph convolutions always read their operands where ggml-metal holds them, and stage host copies only "
                + "for what that declines; the switch back to staging every one was removed."),
            // (2026-12-27: what they turned on is the only way.)
            ("TS_GGML_CUDA_FAST_SLOT_RESET", StatesZeroedOnTheirDevices),
            ("TS_GGML_CUDA_LAZY_REC_STATE", StatesZeroedOnTheirDevices),
            ("TS_Q4E_CUDA_FAST_SLOT_RESET", StatesZeroedOnTheirDevices),
            ("TS_Q4E_CUDA_LAZY_REC_STATE", StatesZeroedOnTheirDevices),
            // Second spellings: one name per switch.
            ("TS_GGML_CUDA_BATCHED_DECODE_ATTN", SecondSpellingOf("TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION")),
            ("TS_GGML_CUDA_BATCHED_KV_STORES", SecondSpellingOf("TS_GGML_CUDA_BATCHED_DECODE_KV_STORES")),
            ("TS_Q4E_CUDA_GDN_PREFILL", SecondSpellingOf("TS_GGML_CUDA_GDN_PREFILL")),
            ("TS_Q4E_CUDA_GDN_PREFILL_NORM", SecondSpellingOf("TS_GGML_CUDA_GDN_PREFILL_NORM")),
            ("TS_Q4E_CUDA_PREFILL_CAUSAL_CONV", SecondSpellingOf("TS_GGML_CUDA_PREFILL_CAUSAL_CONV")),
            ("TS_Q4E_CUDA_PREFILL_CONV_L2_NORM", SecondSpellingOf("TS_GGML_CUDA_PREFILL_CONV_L2_NORM")),
            ("TS_Q4E_CUDA_GDN_PACKED_PREFILL", SecondSpellingOf("TS_GGML_CUDA_GDN_PACKED_PREFILL")),
            ("TS_Q4E_CUDA_GDN_PACKED_RAGGED_PREFILL", SecondSpellingOf("TS_GGML_CUDA_GDN_PACKED_RAGGED_PREFILL")),
            ("TS_Q4E_CUDA_SPARSE_PREFILL", SecondSpellingOf("TS_GGML_CUDA_SPARSE_PREFILL")),
            ("TS_Q4E_CUDA_PREFILL_JOIN", SecondSpellingOf("TS_GGML_CUDA_PREFILL_JOIN")),
            ("TS_Q4E_CUDA_HC_READ", SecondSpellingOf("TS_GGML_CUDA_HC_READ")),
            ("TS_Q4E_CUDA_HC_PIPELINE", SecondSpellingOf("TS_GGML_CUDA_HC_PIPELINE")),
            ("TS_Q4E_CUDA_HC_ASYNC_TILES", SecondSpellingOf("TS_GGML_CUDA_HC_ASYNC_TILES")),
            ("TS_Q4E_CUDA_GREEDY_PREFILL", SecondSpellingOf("TS_UNIFIED_GREEDY_PREFILL")),
            ("TS_WAN_VAE_CUDNN_CONV", SecondSpellingOf("TS_VAE_CUDNN_CONV")),
        };

        private const string StatesZeroedOnTheirDevices =
            "a request's recurrent states are always zeroed where they live on the device and their host pages given back "
            + "to the system (ggml_cuda and ggml_vulkan, any number of devices); there is nothing to turn on.";

        private static string SecondSpellingOf(string survivor)
            => $"it was a second spelling of {survivor}, which is the name to set.";

        private const string DirectCudaUploaderRemoved =
            "the direct-CUDA engines' weight uploader (CudaWeightArena) that read it was removed with the last of them, GLM-5.3 "
            + "Flash's; every family loads on the shared decoder runtime, whose loader sizes its own reads.";

        private const string DeepSeekLegacyRemoved =
            "DeepSeek V4 / V4.1 run on the shared decoder runtime on every backend; the legacy DeepSeek engines that read "
            + "it were removed.";

        private const string DeepSeekTraceRemoved =
            "the legacy DeepSeek engines that wrote the trace were removed; TS_GGML_NODE_PROFILE profiles the shared "
            + "decoder runtime's GGML programs and eng/TeacherForcedNll compares logits.";

        private const string DeepSeekKernelSwitchRemoved =
            "DeepSeek V4 / V4.1 run on the shared decoder runtime, which takes the faster kernel on each device "
            + "(measured); the switch back to another path was removed with the legacy engines.";

        private const string DeepSeekPlacementRemoved =
            "DeepSeek V4.1 runs on the shared decoder runtime, whose placement (--layer-split, --tp, --n-cpu-moe) "
            + "decides it; the legacy engines' internal switch was removed.";

        private const string DeepSeekRetentionRemoved =
            "DeepSeek V4.1 runs on the shared decoder runtime and keeps a finished conversation like every family: "
            + "TS_RETAINED_FUSED_CACHE_MAX and the prefix cache budget size what it keeps.";

        private const string DeepSeekLoaderRemoved =
            "DeepSeek V4 / V4.1 load through the shared weight loader, which decides it (reads, page-cache warming and "
            + "dropping); the legacy loader's switch was removed.";

        private const string CpuPreviousKernelsRemoved =
            "the pure-C# cpu backend always runs its current kernels; the switch back to the previous ones was removed.";

        private const string WanKernelSwitchRemoved =
            "Wan's DiT runs as the diffusion runtime's step programs, which take the kernels the retired native graph defaulted to "
            + "(flash attention where the backend runs it, with F16 keys and values); the switch between kernels was removed.";

        private const string WanDebugSwitchRemoved =
            "Wan's DiT runs as the diffusion runtime's step programs; the retired native graph's debugging switches (traces, layer "
            + "truncation, dumps, the resident-cache test seam) were removed with it.";

        private const string Ltx25KernelSwitchRemoved =
            "LTX 2.5's denoiser runs on the diffusion runtime's step programs, whose CUDA executor takes the kernels the retired "
            + "direct denoiser defaulted to (F32 attention with fused head gates, per-head rotary tables, the K-quant tile and F16 "
            + "prefill products); the switch between kernels was removed.";

        private const string Qwen21KernelSwitchRemoved =
            "Qwen-Image-2.1's transformer runs as the diffusion runtime's graph programs, which choose their kernels per backend "
            + "(on CUDA cuBLAS from 256 rows and cuDNN attention, as the removed native graph did) and keep their compiled plans.";
        private const string Qwen21VaePathRemoved =
            "Qwen-Image-2.1's VAE runs its whole-VAE graph on ggml_cuda and ggml_metal, per convolution on the other GGML backends "
            + "and in managed code on the cpu backend; the switches between those paths were removed.";
        private const string H3LegacyDiagnosticRemoved =
            "it was a diagnostic of MiniMax-H3's retired pipeline or DiT; the diffusion runtime's denoiser runs one step program "
            + "(eng/validation/MiniMaxH3DitProbe compares a whole step with the independent F32 reference).";

        private const string Qwen21CompanionDiagnosticRemoved =
            "Qwen-Image-2.1's VAE and text encoder no longer trace or profile themselves; the run's [diffusion] line keeps "
            + "each phase's seconds.";
        private const string Qwen21CpuSwitchRemoved =
            "Qwen-Image-2.1 on the cpu backend runs the transformer's graph programs on the managed tensor executor; the "
            + "pure-C# transformer these tuned was removed.";
        private const string DiffusionCpuLegacyRemoved = DiffusionGemmaLegacyRemoved;

        private const string DiffusionGemmaLegacyRemoved =
            "DiffusionGemma runs on the shared decoder runtime and its graph executors on every backend (its prompt cache, "
            + "canvas steps and on-device sampling are the runtime's); the legacy model's fused kernels and paths this "
            + "selected were removed.";

        private const string MlxKernelSwitchRemoved =
            "the MLX backend always runs its current kernels; the switch to an earlier or experimental one was removed.";

        private const string CudaKernelSwitchRemoved =
            "the direct cuda backend always runs its current kernels and CUDA graphs where the shape allows; "
            + "the switch was removed.";

        private const string FusedGraphSwitchRemoved =
            "the GGML backends always build, keep and replay their whole-model graphs where the backend supports it; "
            + "the switch was removed.";

        private const string QwenVisionTowerGraphSwitchRemoved =
            "the Qwen-VL vision tower (Qwen 3.5 / 3.6 / 3.8, Qwen3-VL, the Qwen-Image-2.1 conditioner) runs as one graph "
            + "program, its merger and vision rope inside, on every backend; the switch between the legacy encoder's "
            + "graphs was removed.";

        private const string Gemma4VisionTowerGraphSwitchRemoved =
            "the Gemma 4 vision tower (Gemma 4, DiffusionGemma, EmbeddingGemma 2) runs as one graph program on every backend, "
            + "its precision chosen per backend and per caller (EmbeddingGemma 2's keeps every product and the attention in F32); "
            + "the legacy encoder's device and precision switches were removed.";

        private const string Gemma4VisionTraceRemoved =
            "the legacy Gemma 4 vision encoder that printed the stage trace and profile was removed; TS_GGML_NODE_PROFILE "
            + "profiles the tower's GGML programs.";

        private const string DefaultPathSwitchRemoved =
            "the path it switched off always runs where the backend supports it (its fallback still serves the "
            + "shapes it declines); the switch was removed.";

        private const string Qwen4ExpModelRemoved =
            "Qwen 3.8 Flash Next runs on the shared decoder runtime on every backend; the switch of the "
            + "removed Qwen4ExpModel (its token span, arenas and holders) was removed with it.";

        private const string Qwen4ExpRetentionRemoved =
            "Qwen 3.8 Flash Next's finished conversations and shared-prefix checkpoints are retained by the shared "
            + "runtime's prefix cache, within the memory its slots leave; the removed Qwen4ExpModel's retention switches went with it.";

        private const string Qwen35CudaModelRemoved =
            "Qwen 3.5 / 3.6 / 3.8 always run on the shared decoder runtime, --backend cuda included; the switch of the "
            + "removed direct-CUDA engine (Qwen35CudaModel) was removed with it.";

        private const string Qwen4ExpCudaModelRemoved =
            "Qwen 3.8 Flash Next always runs on the shared decoder runtime, --backend cuda included; the switch of the "
            + "removed direct-CUDA engine (Qwen4ExpCudaModel) was removed with it.";

        private const string NinferRemoved =
            "NInfer artifact support was removed with the direct-CUDA Qwen 3.5 engine; load the model's GGUF instead.";

        private const string HostMoeExpertCacheRemoved =
            "the opt-in CUDA expert cache served only the removed Qwen4ExpModel's token span; host-served experts keep "
            + "their hot tier on the accelerator (TS_MOE_HOT_TIER_GB) and the routing profile.";

        private const string PromptOrderSwitchRemoved =
            "the scheduler has one order for the prompts in flight, beside running answers and without them: the one with the least "
            + "left goes first, and one that others have passed over for long enough goes before them; the switch was removed.";

        private const string ExperimentRemoved =
            "the experimental path it selected (never the default) was removed.";

        private const string GptOssSwitchRemoved =
            "GPT-OSS runs on the shared decoder runtime on every backend (whole-forward graphs: its batched steps, prefix "
            + "cache, placements and speculation are the runtime's); the switch selected a path of the legacy GPT-OSS model, "
            + "which was removed.";

        private const string GptOssLegacyRemoved =
            "GPT-OSS runs on the shared decoder runtime on every backend (its sliding-window rings, attention sinks, routed "
            + "experts, batched steps, prefix cache, placements and speculation are the runtime's whole-forward graphs); the "
            + "legacy GPT-OSS model that read it was removed.";

        private const string Gemma4LegacyRemoved =
            "Gemma 4 runs on the shared decoder runtime on every backend (its batched steps, prefix cache, placements "
            + "and speculation are the runtime's); the legacy Gemma 4 model that read it was removed.";

        private const string NemotronLegacyRemoved =
            "Nemotron-H runs on the shared decoder runtime on every backend (its Mamba-2 scan, attention, routed experts, "
            + "batched steps, prefix cache, placements and speculation are the runtime's whole-forward graphs); the legacy "
            + "Nemotron-H model that read it was removed.";

        private const string MuseGlimmerLegacyRemoved =
            "Muse-Glimmer runs on the shared decoder runtime on every backend, MLX included; the legacy Muse-Glimmer model "
            + "that read it was removed.";

        private const string MuseGlimmerRingsRemoved =
            "Muse-Glimmer's 39 sliding-window layers always keep the shared decoder runtime's rings (the window plus a "
            + "512-row prompt step); the legacy model's ring switches were removed with it.";

        private const string MuseGlimmerTraceRemoved =
            "the legacy Muse-Glimmer graph that wrote the layer trace was removed; eng/validation/MuseGlimmerKvGrowProbe "
            + "compares logits (--logits-ref) and TS_GGML_NODE_PROFILE profiles the runtime's GGML programs.";

        private static string PartOfMetalStepKernels(string what, int part)
            => $"{what} part {part} of TS_METAL_STEP_KERNELS (a mask; {511 - part} leaves this part to ggml-metal's kernels, 0 every one).";

        private const string PerModelBatchedRemoved =
            "--no-continuous-batching (TS_SCHED_DISABLE_BATCHED=1) forces the per-sequence path for every model.";

        /// <summary>Throw for the first removed environment variable that is set, naming what
        /// to do instead.</summary>
        /// <exception cref="ArgumentException">A removed variable is set.</exception>
        public static void RejectRemovedEnvironment()
        {
            foreach ((string name, string advice) in RemovedEnvironmentVariables)
            {
                if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable(name)))
                    throw new ArgumentException($"{name} was removed: {advice} Unset it.");
            }
        }

        /// <summary>
        /// The error for <paramref name="arg"/> when it names a removed flag, in either the
        /// spaced (<c>--flag value</c>) or the joined (<c>--flag=value</c>) spelling,
        /// case-insensitively; null otherwise. A bare config-file key (no leading dashes)
        /// is matched too, so the file and the command line share one message.
        /// </summary>
        public static string? Describe(string? arg)
        {
            if (string.IsNullOrWhiteSpace(arg))
                return null;

            string name = arg.Trim();
            int equals = name.IndexOf('=');
            if (equals >= 0)
                name = name.Substring(0, equals);
            if (!name.StartsWith("--", StringComparison.Ordinal))
                name = "--" + name;

            foreach ((string flag, string advice) in RemovedFlags)
            {
                if (name.Equals(flag, StringComparison.OrdinalIgnoreCase))
                    return $"{flag} was removed: {advice}";
            }
            return null;
        }

        /// <summary>
        /// Throw for the first removed flag in <paramref name="args"/>. Only tokens that
        /// start with <c>--</c> are checked, so a plain value such as a prompt reading
        /// "offload-cpu" is left alone.
        /// </summary>
        /// <exception cref="ArgumentException">A removed flag was present.</exception>
        public static void RejectRemoved(IReadOnlyList<string>? args)
        {
            if (args == null)
                return;
            foreach (string arg in args)
            {
                if (arg == null || !arg.StartsWith("--", StringComparison.Ordinal))
                    continue;
                if (Describe(arg) is { } message)
                    throw new ArgumentException(message);
            }
        }
    }
}
