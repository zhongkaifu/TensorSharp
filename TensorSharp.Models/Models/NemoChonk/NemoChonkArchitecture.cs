// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>Mistral 5 (<c>nemochonk</c>: NemoChonk Nano) on the shared decoder runtime (<see cref="NemoChonkRuntimeModel"/>).</summary>
    internal static class NemoChonkArchitecture
    {
        /// <summary>The family's <c>general.architecture</c>.</summary>
        internal const string Id = "nemochonk";

        /// <summary>The family on the shared runtime (the descriptor's factory, tests and validation tools).
        /// <paramref name="draftModelPath"/>: the MTP head shipped as its own GGUF, or a DFlash drafter; <paramref name="speculation"/>: the
        /// operator's speculative decoding, which decides whether a checkpoint's own MTP block loads.</summary>
        internal static ModelBase CreateRuntimeModel(string ggufPath, BackendType backend, int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            int layerSplitDegree = 1, string draftModelPath = null, SpeculationOptions speculation = null)
            => new NemoChonkRuntimeModel(ggufPath, backend, tpDegree, tpGroup, layerSplitDegree, draftModelPath, speculation);

        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            Id = Id,
            DisplayName = "Mistral 5 (NemoChonk)",
            Aliases = new[] { Id },
            Factory = c => CreateRuntimeModel(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup, c.LayerSplitDegree, c.DraftModelPath, c.GivenSpeculation),
            Serving = ServingContract.SharedRuntime(hasRoutedExperts: true),
            ProjectorFileHints = new[] { "*mmproj*.gguf" },
            SupportsDistributedTensorParallel = true,
            DistributedTensorParallelBackends = new[] { BackendType.GgmlCuda },
            SupportsDistributedLayerSplit = true,
            DistributedLayerSplitBackends = new[] { BackendType.GgmlCuda },
        };
    }
}
