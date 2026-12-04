// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Models.Architecture;

namespace TensorSharp.Models
{
    /// <summary>DeepSeek V4 (Flash) architecture plug-in.</summary>
    internal static class DeepSeek4Architecture
    {
        /// <summary>
        /// The V4 text decoder on the shared decoder runtime (<see cref="DeepSeek4RuntimeModel"/>, docs/design/deepseek-unified.md
        /// stage S2). The descriptor's factory still builds the legacy <see cref="DeepSeek4Model"/> until the switch (stage S10);
        /// tests and validation tools build the runtime family here.
        /// </summary>
        internal static ModelBase CreateRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1)
            => new DeepSeek4RuntimeModel(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree);

        /// <summary>
        /// The serving seam of the unified-runtime families before the switch: set by the eng tool that runs the real server and CLI
        /// on them (eng/validation/DeepSeekRuntimeHost) before anything loads a model, it makes the V4 and V4.1 descriptors'
        /// factories build <see cref="DeepSeek4RuntimeModel"/> / <see cref="DeepSeek41RuntimeModel"/> instead of the legacy models,
        /// so the serving gates of stage S4 (multi-turn prefix reuse, concurrency, identical resends) run through the real surfaces.
        /// No option, switch or environment variable sets it, and tests do not (they build the families through
        /// <see cref="CreateRuntimeModel"/>). Stage S10 makes the runtime families the factories' and deletes this.
        /// </summary>
        internal static volatile bool DescriptorBuildsTheRuntimeFamily;

        /// <summary>The runtime family through the seam: a drafter is refused (DSpark on the runtime is stage S6's), never
        /// dropped.</summary>
        internal static ModelBase CreateRuntimeModelForServing(Func<string, BackendType, int, ITensorParallelGroup, int, ModelBase> create,
            ModelCreateContext c)
        {
            if (!string.IsNullOrEmpty(c.DraftModelPath))
                throw new NotSupportedException("DeepSeek on the shared decoder runtime does not speculate yet (DSpark arrives with stage S6): " +
                    "run without --draft-model.");
            return create(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup, c.LayerSplitDegree);
        }

        /// <summary>The descriptor the registry takes: the legacy model's, or through the serving seam
        /// (<see cref="DescriptorBuildsTheRuntimeFamily"/>, set before anything loads a model) the runtime family's.</summary>
        public static ModelArchitectureDescriptor Descriptor => DescriptorBuildsTheRuntimeFamily ? RuntimeDescriptor : LegacyDescriptor;

        /// <summary>
        /// Through the serving seam: the runtime family with the shared runtime's contract (what stage S10 makes the descriptor's),
        /// so the placements the runtime serves and the legacy refused (V4's --tp, design D2; the hybrid; expert offload on the
        /// direct-CUDA executor, D11) reach it through the real CLI and server for their validation (stage S8). Tests never set
        /// the seam.
        /// </summary>
        /// <summary>Tests: the seam's descriptor (the seam itself is process-wide and never set by tests).</summary>
        internal static ModelArchitectureDescriptor RuntimeDescriptorForTests => RuntimeDescriptor;

        private static readonly ModelArchitectureDescriptor RuntimeDescriptor = new()
        {
            Id = "deepseek4",
            DisplayName = "DeepSeek V4 (Flash)",
            Aliases = new[] { "deepseek4" },
            Factory = c => CreateRuntimeModelForServing(CreateRuntimeModel, c),
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: true),
        };

        private static readonly ModelArchitectureDescriptor LegacyDescriptor = new()
        {
            Id = "deepseek4",
            DisplayName = "DeepSeek V4 (Flash)",
            Aliases = new[] { "deepseek4" },
            Factory = c => DescriptorBuildsTheRuntimeFamily
                ? CreateRuntimeModelForServing(CreateRuntimeModel, c)
                : new DeepSeek4Model(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup, c.DraftModelPath, c.LayerSplitDegree),
            Serving = new ServingContract
            {
                Implementation = ServingImplementation.Bespoke,
                Backends = new[] { BackendType.Cpu, BackendType.Cuda, BackendType.GgmlCpu, BackendType.GgmlCuda, BackendType.GgmlVulkan },
                HasRoutedExperts = true,
                ContinuousBatching = MechanismSupport.On(BackendType.Cuda, BackendType.GgmlCpu, BackendType.GgmlCuda, BackendType.GgmlVulkan)
                    .ElsewhereGap("the pure-C# DeepSeek executor (--backend cpu) serves concurrent requests one at a time."),
                TensorParallel = MechanismSupport.None(
                    "deepseek4 (DeepSeek V4) places whole layers across local GPUs; it does not implement tensor parallelism. Use --layer-split N."),
                LayerSplit = MechanismSupport.On(BackendType.GgmlCuda, BackendType.GgmlVulkan, BackendType.Cuda).KeepsBatching(),
                HybridParallel = MechanismSupport.None("deepseek4 (DeepSeek V4) does not implement tensor parallelism, so it cannot combine it with --layer-split."),
                ExpertOffload = MechanismSupport.On(BackendType.Cpu, BackendType.GgmlCpu, BackendType.GgmlCuda, BackendType.GgmlVulkan)
                    .ElsewhereGap("the direct-CUDA DeepSeek engine keeps every routed expert in VRAM; use --backend ggml_cuda for --n-cpu-moe."),
            },
        };

        /// <summary>
        /// The K/V storage every DeepSeek V4 / V4.1 executor actually uses. The
        /// native ggml graph allocates the sliding-window raw ring, the compressed
        /// (CSA/HCA) rows, the indexer rows, the rewind-checkpoint shadows and the
        /// DSpark draft rings as <c>GGML_TYPE_F16</c>; the pure C# executor commits
        /// F16-rounded rows; the direct-CUDA engine owns the same layout. None of
        /// them reads <see cref="KvCacheDtypeConfig"/>, so this is what
        /// <see cref="ModelBase.KvCacheDtype"/> must report.
        /// </summary>
        internal const KvCacheDtype ExecutorKvCacheDtype = KvCacheDtype.F16;

        /// <summary>
        /// Refuse a block-quantized (<c>q8_0</c> / <c>q4_0</c>) K/V cache before a
        /// checkpoint is opened, naming why.
        ///
        /// <para>The V4/V4.1 attention caches are not the per-layer K/V tensors the
        /// shared families hand to ggml's flash-attention kernels (which do read
        /// q8_0/q4_0 K/V, but only at the 64/128-wide head sizes of their vector
        /// kernels). They are the MLA latent rows (K doubles as V at the latent
        /// width, which those kernels accept only as F16), kept
        /// in a sliding-window ring plus compressed and indexer rows that the
        /// architecture's own fused kernels write (<c>TSG_DSV4_FUSED_ATTN_PREP</c>,
        /// <c>TSG_DSV4_FUSED_COMPRESS</c>) and read (<c>TSG_DSV4_FUSED_KGATHER</c>,
        /// the compact/TP gathers, the checkpoint shadow copies) as F16 rows with
        /// no dequantize step. Honouring the request would mean re-typing every
        /// one of those kernels on the CUDA, CPU and direct-CUDA executors; the
        /// old behaviour was worse than refusing: the request was accepted,
        /// <see cref="ModelBase.KvCacheDtype"/> reported <c>q8_0</c>, and the
        /// caches were F16 all along.</para>
        ///
        /// <para>For V4.1 the point is moot besides: the checkpoint's own trained
        /// cache quantization (FP8 E4M3 raw rows, MXFP4 indexer rows, NVFP4
        /// compressed rows) is reproduced before every F16 store, so the F16
        /// cache already holds fewer distinct values than a q8_0 block would.</para>
        /// </summary>
        internal static void RefuseBlockQuantizedKvCache(string family, bool v41)
        {
            KvCacheDtype requested = KvCacheDtypeConfig.Current;
            if (!requested.IsBlockQuantized()) return;
            throw new NotSupportedException(BlockQuantizedKvCacheError(family, requested, v41));
        }

        internal static string BlockQuantizedKvCacheError(string family, KvCacheDtype requested, bool v41)
            => $"KV_CACHE_DTYPE={requested.ToShortString()} is not supported by {family}. Its executors keep every " +
               "persistent attention cache (the MLA latent K=V rows in the sliding-window ring, the compressed and " +
               "indexer rows, the rewind-checkpoint shadows and the DSpark draft rings) as F16 tensors that the " +
               "architecture's own attention, gather and compressor kernels read directly, with no block-dequantize " +
               "step" +
               (v41 ? "; the checkpoint's trained cache quantization (FP8 raw rows, MXFP4 indexer rows, NVFP4 " +
                      "compressed rows) is already applied before each F16 store, so a q8_0 block would not shrink " +
                      "the cache's information content either"
                    : string.Empty) +
               ". Unset KV_CACHE_DTYPE or set it to f16; a smaller cache is not available for this family.";

        /// <summary>
        /// The notice printed when <c>f32</c> was asked for explicitly: the caches
        /// are F16 on every executor, and saying so beats reporting a dtype the
        /// model does not use.
        /// </summary>
        internal static string DescribeF32KvCacheRequest(string family)
            => $"[dsv4] KV_CACHE_DTYPE=f32 requested, but {family} keeps its attention caches in F16 on every " +
               "executor (native ggml, direct CUDA and pure C#); running with kvCacheDtype=f16.";
    }
}
