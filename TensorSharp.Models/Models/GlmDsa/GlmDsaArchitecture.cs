// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>The GLM-5.x architecture plug-ins: glm-dsa (DeepSeek Sparse Attention, <see cref="GlmDsaModel"/>) and GLM-5.3-Flash
    /// (<c>glm5next</c>, <see cref="Glm5NextRuntimeModel"/>).</summary>
    internal static class GlmDsaArchitecture
    {
        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            // glm-dsa: MLA + lightning indexer + sigmoid MoE.
            Id = "glm-dsa",
            DisplayName = "GLM-5.x (DeepSeek Sparse Attention)",
            Aliases = new[] { "glm-dsa", "glm_dsa" },
            Factory = Create,
            Serving = GlmServing(),
            SupportsDistributedTensorParallel = false,
            ProjectorFileHints = new[] { "*mmproj*.gguf" },
        };

        /// <summary>
        /// GLM-5.3 Flash (<c>glm5next</c>): the family on the shared decoder runtime (<see cref="Glm5NextRuntimeModel"/>,
        /// docs/design/glm53flash-unified.md) with the shared runtime's serving contract on every backend and placement, multi-node
        /// layer split and tensor parallelism on ggml_cuda included.
        /// </summary>
        public static ModelArchitectureDescriptor FlashDescriptor { get; } = new()
        {
            Id = "glm5next",
            DisplayName = "GLM-5.3-Flash",
            Aliases = new[] { "glm5next", "glm5-next" },
            Factory = CreateRuntimeModel,
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: true),
            SupportsDistributedLayerSplit = true,
            DistributedLayerSplitBackends = new[] { BackendType.GgmlCuda },
            SupportsDistributedTensorParallel = true,
            DistributedTensorParallelBackends = new[] { BackendType.GgmlCuda },
            ProjectorFileHints = new[] { "*mmproj*.gguf" },
        };

        /// <summary>Whether a GGUF <c>general.architecture</c> is GLM-5.3 Flash's (<see cref="FlashDescriptor"/>'s aliases).</summary>
        internal static bool IsFlashArchitecture(string architecture) => architecture is "glm5next" or "glm5-next";

        private static bool CpuOversubscription() =>
            Environment.GetEnvironmentVariable("TS_GLM_NATIVE") != "0" &&
            Environment.GetEnvironmentVariable("TS_GLM_TP_OVERSUBSCRIBE") == "1";

        // A property, not a field: the descriptors above are initialized first.
        private static BackendType[] GlmBackends =>
            new[] { BackendType.Cpu, BackendType.GgmlCpu, BackendType.GgmlMetal, BackendType.GgmlCuda, BackendType.GgmlVulkan };

        private static ServingContract GlmServing() => new ServingContract
        {
            Implementation = ServingImplementation.Bespoke,
            Backends = GlmBackends,
            HasRoutedExperts = true,
            // Native per-sequence slots; the managed per-op reference (--backend cpu) takes turns.
            ContinuousBatching = MechanismSupport.On(ServingBackends.Ggml)
                .ElsewhereGap("GLM's managed per-op reference (--backend cpu) serves concurrent requests one at a time; use a GGML backend."),
            TensorParallel = MechanismSupport.On(ServingBackends.GgmlMultiDevice).KeepsBatching()
                // Explicit CPU loopback fixture mode exercises native sharding; it is
                // never evidence of multi-GPU execution or performance.
                .WithLoopback(BackendType.GgmlCpu, CpuOversubscription)
                .ElsewhereGap("GLM tensor parallelism runs in the native ggml executor (ggml_cuda, ggml_vulkan)."),
            LayerSplit = MechanismSupport.On(new[] { BackendType.GgmlCuda, BackendType.GgmlVulkan })
                .KeepsBatchingOn(ServingBackends.GgmlMultiDevice),
            HybridParallel = MechanismSupport.None("GLM runs --tp and --layer-split as separate placement modes."),
            ExpertOffload = MechanismSupport.On(GlmBackends).ElsewhereGap(
                "GLM's routed experts move to the host on the managed and GGML backends only; use one of them for --n-cpu-moe."),
        };

        /// <summary>
        /// GLM-5.3 Flash on the shared decoder runtime (<see cref="Glm5NextRuntimeModel"/>, docs/design/glm53flash-unified.md): what
        /// the descriptor's factory builds, and the constructor tests and validation tools call. <paramref name="speculation"/>:
        /// the operator's speculative decoding; the checkpoint's NextN block loads only when it drafts with a per-token head (D25);
        /// null, as <see cref="SpeculationOptions.Disabled"/>: the trunk alone.
        /// </summary>
        internal static ModelBase CreateRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, SpeculationOptions speculation = null)
            => new Glm5NextRuntimeModel(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree, speculation);

        /// <summary>The <c>glm5next</c> descriptor's factory:
        /// <see cref="CreateRuntimeModel(string, BackendType, int, ITensorParallelGroup, int, SpeculationOptions)"/> from what the
        /// loader resolved: the placement and the host's speculation (<see cref="ModelCreateContext.Speculation"/>).</summary>
        internal static ModelBase CreateRuntimeModel(ModelCreateContext context)
            => CreateRuntimeModel(context.GgufPath, context.Backend, context.TpDegree, context.TpGroup, context.LayerSplitDegree,
                context.Speculation);

        private static ModelBase Create(ModelCreateContext context)
        {
            // The native whole-model executor owns its local GPU ranks and does
            // not consume the managed group's cross-node collectives. Accepting
            // one would make every node run an independent local model while the
            // CLI advertised distributed TP.
            if (context.TpGroup != null)
            {
                throw new NotSupportedException(
                    "GLM 5.x tensor parallelism is local/single-process only and cannot use " +
                    "--tp-node-id/--tp-peers. Use --tp N without the node options.");
            }

            return new GlmDsaModel(context.GgufPath, context.Backend, context.TpDegree, null,
                context.LayerSplitDegree);
        }
    }
}
