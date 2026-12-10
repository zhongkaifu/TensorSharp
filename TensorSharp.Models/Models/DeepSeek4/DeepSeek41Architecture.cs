// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4.1 Flash (<c>deepseek41</c>): the text decoder on the shared decoder runtime (<see cref="DeepSeek41RuntimeModel"/>,
    /// docs/design/deepseek-unified.md), with the shared runtime's serving contract on every backend.
    /// </summary>
    internal static class DeepSeek41Architecture
    {
        /// <summary>The runtime family, with its DSpark drafter (<c>--draft-model</c>) when one is given: the shared block
        /// drafter's family-block backbone runs it (StandardDecoderModel.FamilyBlockDraft.cs). The descriptor's factory, and the
        /// constructor tests and validation tools call.</summary>
        internal static ModelBase CreateRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, string draftModelPath = null)
            => new DeepSeek41RuntimeModel(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree, draftModelPath);

        /// <summary>The registry's descriptor: the runtime family with the shared runtime's contract, so V4.1's tensor
        /// parallelism, layer split, the hybrid, continuous batching and expert offload run on every backend the runtime
        /// has.</summary>
        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            Id = "deepseek41",
            DisplayName = "DeepSeek V4.1 Flash",
            Aliases = new[] { "deepseek41" },
            Factory = c => CreateRuntimeModel(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup, c.LayerSplitDegree, c.DraftModelPath),
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: true),
            ProjectorFileHints = new[] { "deepseek41.vision.gguf" },
            // Multi-node placements as graphs (stage S8b, D12) on ggml_cuda, the backend the real-weight smoke ran (the 1017, two
            // node processes on one 4-A40 VM against one process on the same GPUs, every logit vector bit for bit): each node's
            // whole-layer stages (the stage hand-off crosses the nodes; with --tp, each stage a tensor-parallel group), and
            // tensor parallelism whose ranked runs sum their node's ranks and then the nodes (TSGgml_GraphRunRankedDistributed).
            SupportsDistributedLayerSplit = true,
            DistributedLayerSplitBackends = new[] { BackendType.GgmlCuda },
            DistributedTensorParallelBackends = new[] { BackendType.GgmlCuda },
        };
    }
}
