// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>GLM-5.x (DeepSeek Sparse Attention) and GLM-5.3-Flash architecture plug-in.</summary>
    internal static class GlmDsaArchitecture
    {
        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            // glm-dsa: MLA + lightning indexer + sigmoid MoE.
            // glm5next (GLM-5.3-Flash): hybrid KDA linear attention + nope-only MLA with a
            // pooled DSA indexer, Sinkhorn hyper-connections, 288-expert MoE. Same class.
            Id = "glm-dsa",
            DisplayName = "GLM-5.x (DeepSeek Sparse Attention) and GLM-5.3-Flash",
            Aliases = new[] { "glm-dsa", "glm_dsa" },
            Factory = Create,
            Serving = GlmServing(flash: false),
            SupportsDistributedTensorParallel = false,
            ProjectorFileHints = new[] { "*mmproj*.gguf" },
        };

        /// <summary>
        /// GLM-5.3 Flash (<c>glm5next</c>): the family on the shared decoder runtime (<see cref="Glm5NextRuntimeModel"/>,
        /// docs/design/glm53flash-unified.md stage S10) with the shared runtime's serving contract on every backend, except the
        /// lanes <see cref="LegacyHolds"/> keeps on the legacy <see cref="GlmDsaModel"/> until their gates close. Multi-node
        /// placements stay declared on ggml_cuda, where the legacy served them (and where <see cref="LegacyHolds"/> keeps them on
        /// it).
        /// </summary>
        public static ModelArchitectureDescriptor FlashDescriptor { get; } = new()
        {
            Id = "glm5next",
            DisplayName = "GLM-5.3-Flash",
            Aliases = new[] { "glm5next", "glm5-next" },
            Factory = CreateFlash,
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: true),
            SupportsDistributedLayerSplit = true,
            DistributedLayerSplitBackends = new[] { BackendType.GgmlCuda },
            SupportsDistributedTensorParallel = true,
            DistributedTensorParallelBackends = new[] { BackendType.GgmlCuda },
            ProjectorFileHints = new[] { "*mmproj*.gguf" },
        };

        /// <summary>
        /// The legacy GLM-5.3 Flash model's descriptor (<see cref="GlmDsaModel"/>: the managed per-op path on <c>--backend cpu</c>,
        /// the native whole-model ggml executor, the direct-CUDA engine on <c>--backend cuda</c>) with the legacy's own serving
        /// contract. Not registered: what a held lane loads (<see cref="LegacyHolds"/>, which also asks its contract whether the
        /// legacy serves a load at all) and the oracle tests' (<see cref="CreateLegacyModel"/>). Deleted with the legacy (stage
        /// S11).
        /// </summary>
        internal static ModelArchitectureDescriptor LegacyFlashDescriptor { get; } = new()
        {
            Id = "glm5next",
            DisplayName = "GLM-5.3-Flash (legacy)",
            Aliases = new[] { "glm5next", "glm5-next" },
            Factory = CreateLegacyFlash,
            Serving = GlmServing(flash: true),
            SupportsDistributedLayerSplit = true,
            DistributedLayerSplitBackends = new[] { BackendType.GgmlCuda },
            SupportsDistributedTensorParallel = true,
            DistributedTensorParallelBackends = new[] { BackendType.GgmlCuda },
            ProjectorFileHints = new[] { "*mmproj*.gguf" },
        };

        /// <summary>A GLM-5.3 Flash lane held on the legacy model after the switch: <paramref name="Lane"/> names it (as the
        /// design's section 7.11 lists it), <paramref name="OpenGates"/> says which of the design's section 6 gates are still open
        /// there, <paramref name="Covers"/> decides whether a load (backend and placement as the loader resolved them) is on
        /// it.</summary>
        internal sealed record LaneHold(string Lane, string OpenGates, Func<ModelCreateContext, bool> Covers);

        /// <summary>
        /// The lanes the switch holds on the legacy model, in code (no option, switch or environment variable reaches it): a load
        /// on one of them builds <see cref="GlmDsaModel"/> wherever the legacy serves it (its own contract,
        /// <see cref="LegacyFlashDescriptor"/>), and the runtime family for what only the runtime serves there (tensor parallelism
        /// and host experts on <c>--backend cuda</c>, the hybrid), as there is no legacy to keep. A lane leaves the list when its
        /// gates close (docs/design/glm53flash-unified.md section 7.11, D80); stage S11 deletes the list with the legacy.
        /// </summary>
        internal static readonly IReadOnlyList<LaneHold> LegacyHolds = new LaneHold[]
        {
            new("ggml_vulkan", "greedy streams (D48, D69: router top-8 near-ties); ~512-token TTFT 1.05x",
                c => c.Backend == BackendType.GgmlVulkan),
            new("cuda (direct CUDA)", "cold load 1.069x",
                c => c.Backend == BackendType.Cuda),
            new("ggml_cuda multi-node", "multi-node tensor parallelism and layer split not run (D56)",
                c => c.Backend == BackendType.GgmlCuda && c.TpGroup?.NodeCount > 1),
        };

        /// <summary>The hold <paramref name="context"/>'s load is on and the legacy serves, or null: the runtime family serves
        /// it.</summary>
        internal static LaneHold HoldFor(ModelCreateContext context)
        {
            ArgumentNullException.ThrowIfNull(context);
            if (FlashDescriptorBuildsTheRuntimeFamily) return null;
            LaneHold hold = LegacyHolds.FirstOrDefault(h => h.Covers(context));
            return hold != null && LegacyServes(context) ? hold : null;
        }

        /// <summary>Whether the legacy's own contract accepts the load's placement and expert offload (the same decision the
        /// loader made under the runtime's contract).</summary>
        private static bool LegacyServes(ModelCreateContext context)
        {
            try
            {
                ModelBase.ResolveLoadPlan(LegacyFlashDescriptor, context.Backend, context.TpDegree, context.TpGroup,
                    context.LayerSplitDegree, context.Probe?.Tensors.Keys);
                return true;
            }
            catch (Exception e) when (e is NotSupportedException or ArgumentException)
            {
                return false;
            }
        }

        private static bool CpuOversubscription() =>
            Environment.GetEnvironmentVariable("TS_GLM_NATIVE") != "0" &&
            Environment.GetEnvironmentVariable("TS_GLM_TP_OVERSUBSCRIBE") == "1";

        // A property, not a field: the descriptors above are initialized first.
        private static BackendType[] GlmBackends =>
            new[] { BackendType.Cpu, BackendType.GgmlCpu, BackendType.GgmlMetal, BackendType.GgmlCuda, BackendType.GgmlVulkan };

        private static ServingContract GlmServing(bool flash)
        {
            BackendType[] backends = flash ? GlmBackends.Append(BackendType.Cuda).ToArray() : GlmBackends;
            BackendType[] layerSplit = flash
                ? new[] { BackendType.GgmlCuda, BackendType.GgmlVulkan, BackendType.Cuda }
                : new[] { BackendType.GgmlCuda, BackendType.GgmlVulkan };
            return new ServingContract
            {
                Implementation = ServingImplementation.Bespoke,
                Backends = backends,
                HasRoutedExperts = true,
                // Native per-sequence slots; the managed per-op reference (--backend cpu) and the
                // direct-CUDA engine take turns.
                ContinuousBatching = MechanismSupport.On(ServingBackends.Ggml)
                    .ElsewhereGap("GLM's managed per-op reference and its direct-CUDA engine serve concurrent requests one at a time; use a GGML backend."),
                TensorParallel = MechanismSupport.On(ServingBackends.GgmlMultiDevice).KeepsBatching()
                    // Explicit CPU loopback fixture mode exercises native sharding; it is
                    // never evidence of multi-GPU execution or performance.
                    .WithLoopback(BackendType.GgmlCpu, CpuOversubscription)
                    .ElsewhereGap(flash
                        ? "GLM-5.3-Flash on --backend cuda places whole layers per GPU; use --layer-split N instead of --tp."
                        : "GLM tensor parallelism runs in the native ggml executor (ggml_cuda, ggml_vulkan)."),
                LayerSplit = MechanismSupport.On(layerSplit).KeepsBatchingOn(ServingBackends.GgmlMultiDevice),
                HybridParallel = MechanismSupport.None("GLM runs --tp and --layer-split as separate placement modes."),
                ExpertOffload = MechanismSupport.On(GlmBackends).ElsewhereGap(
                    "the direct-CUDA GLM-5.3-Flash engine keeps every routed expert in VRAM; use --backend ggml_cuda for --n-cpu-moe."),
            };
        }

        /// <summary>The <c>glm5next</c> descriptor's factory: the runtime family, or the legacy on a held lane
        /// (<see cref="HoldFor"/>), which the load says once.</summary>
        private static ModelBase CreateFlash(ModelCreateContext context)
        {
            if (HoldFor(context) is not { } hold)
                return CreateRuntimeModel(context);
            Console.Error.WriteLine($"Note: GLM-5.3-Flash on --backend {BackendNames.OptionName(context.Backend)} runs on its previous engine " +
                $"until the shared runtime passes this lane's remaining checks ({hold.OpenGates}).");
            return CreateLegacyFlash(context);
        }

        private static ModelBase CreateLegacyFlash(ModelCreateContext context)
            => new GlmDsaModel(context.GgufPath, context.Backend, context.TpDegree, context.TpGroup,
                context.LayerSplitDegree, GlmDsaModel.DirectCudaApplies(context.Backend, context.Probe));

        /// <summary>
        /// GLM-5.3 Flash on the shared decoder runtime (<see cref="Glm5NextRuntimeModel"/>, docs/design/glm53flash-unified.md): the
        /// descriptor's factory (stage S10) and the constructor tests and validation tools call. <paramref name="speculation"/>:
        /// the operator's speculative decoding; the checkpoint's NextN block loads only when it drafts with a per-token head (D25);
        /// null, as <see cref="SpeculationOptions.Disabled"/>: the trunk alone.
        /// </summary>
        internal static ModelBase CreateRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, SpeculationOptions speculation = null)
            => new Glm5NextRuntimeModel(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree, speculation);

        /// <summary><see cref="CreateRuntimeModel(string, BackendType, int, ITensorParallelGroup, int, SpeculationOptions)"/> from
        /// what the loader resolved: the placement and the host's speculation (<see cref="ModelCreateContext.Speculation"/>).</summary>
        internal static ModelBase CreateRuntimeModel(ModelCreateContext context)
            => CreateRuntimeModel(context.GgufPath, context.Backend, context.TpDegree, context.TpGroup, context.LayerSplitDegree,
                context.Speculation);

        /// <summary>
        /// The oracle seam between the switch (stage S10) and the legacy's deletion (S11): the legacy GLM-5.3 Flash model
        /// (<see cref="GlmDsaModel"/>) loaded as the loader loaded it before the switch, under its own contract
        /// (<see cref="LegacyFlashDescriptor"/>: placement checks, expert offload, the ggml_cpu loopback ranks), for the frozen
        /// goldens' self-checks and the tests that measure the legacy as their reference. No host reaches it.
        /// </summary>
        internal static ModelBase CreateLegacyModel(string ggufPath, BackendType backend, int tpDegree = 1, int layerSplitDegree = 1)
            => ModelBase.CreateWithArchitectureForTests(LegacyFlashDescriptor, ggufPath, backend, tpDegree, layerSplitDegree);

        /// <summary>A validation tool's seam (eng/validation/Glm5NextRuntimeHost): set, the <c>glm5next</c> descriptor builds the
        /// runtime family on every lane, the held ones included (<see cref="LegacyHolds"/>), so a held lane's gates can be measured
        /// through the real hosts. No option, switch or environment variable of the shipped hosts reaches it; stage S11 deletes
        /// it with the holds.</summary>
        internal static volatile bool FlashDescriptorBuildsTheRuntimeFamily;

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
                context.LayerSplitDegree, GlmDsaModel.DirectCudaApplies(context.Backend, context.Probe));
        }
    }
}
