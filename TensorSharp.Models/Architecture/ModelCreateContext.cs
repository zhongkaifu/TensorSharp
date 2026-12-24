// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

using TensorSharp.Runtime;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models.Architecture
{
    /// <summary>
    /// Everything an architecture plug-in needs to build its model, passed as one
    /// object so a new construction input (a companion GGUF, a device split, ...)
    /// can be added without touching every architecture's factory.
    ///
    /// <see cref="Probe"/> is the already-open GGUF the loader used to identify the
    /// architecture. It is owned by the loader and closed when
    /// <see cref="ModelBase.Create"/> returns, so a factory may read metadata from
    /// it but must not retain it.
    /// </summary>
    public sealed class ModelCreateContext
    {
        public ModelCreateContext(string ggufPath, BackendType backend, GgufFile probe,
            int tpDegree = 1, ITensorParallelGroup tpGroup = null,
            string draftModelPath = null, int layerSplitDegree = 1)
        {
            GgufPath = ggufPath ?? throw new ArgumentNullException(nameof(ggufPath));
            Backend = backend;
            Probe = probe;
            TpDegree = tpDegree;
            TpGroup = tpGroup;
            DraftModelPath = draftModelPath;
            LayerSplitDegree = layerSplitDegree;
        }

        /// <summary>Path of the main model GGUF.</summary>
        public string GgufPath { get; }

        /// <summary>Compute backend the model must build itself on.</summary>
        public BackendType Backend { get; }

        /// <summary>Open GGUF used for architecture detection. Do not retain or dispose. Null for a model file
        /// detected as safetensors (<see cref="SafetensorsProbe"/>).</summary>
        public GgufFile Probe { get; }

        /// <summary>The open safetensors header a <see cref="ModelArchitectureDescriptor.DetectSafetensors"/> claimed, when
        /// the model file is safetensors; null otherwise. Owned by the loader like <see cref="Probe"/>: read it, do not
        /// retain or dispose it.</summary>
        public SafetensorsFile SafetensorsProbe { get; init; }

        /// <summary>Tensor-parallel degree AFTER the multi-GPU gate has run: 1 unless
        /// the architecture actually shards weights.</summary>
        public int TpDegree { get; }

        /// <summary>Live tensor-parallel group, or null for single-device, layer-split,
        /// and architecture-owned native executors.</summary>
        public ITensorParallelGroup TpGroup { get; }

        /// <summary>Optional speculative-decoding draft model GGUF; null when the run
        /// asked for none. Architectures without a drafter ignore it.</summary>
        public string DraftModelPath { get; }

        /// <summary>Explicit number of GPUs to spread whole layers across, for
        /// architectures that implement layer placement; 1 when not requested.</summary>
        public int LayerSplitDegree { get; }

        /// <summary>What a diffusion family is loaded with besides its weights and placement (D04: model-instance scope): the
        /// companions, LoRA plug-ins and request defaults its host resolved, which the model keeps as its snapshot. Null: the
        /// model reads the process environment once, when it is constructed (<see cref="DiffusionLoadOptions.FromEnvironment"/>).
        /// Other families ignore it.</summary>
        public DiffusionLoadOptions Diffusion { get; init; }

        private SpeculationOptions _speculation;

        /// <summary>
        /// The operator's speculative decoding for this load, as its host resolved it (the server's and the CLI's
        /// <c>--spec</c> / <c>--spec-type</c> / <c>--draft-model</c>, a library caller's own): a family whose checkpoint carries
        /// its own drafter (a NextN / MTP block) loads it only when <see cref="SpeculationOptions.DraftsWith"/> holds for it, so a
        /// run that never drafts with it pays neither its weights nor its rows in every slot (docs/design/glm53flash-unified.md
        /// D25). Not given (null when the context was made): the <c>TS_SPEC_*</c> environment
        /// (<see cref="SpeculationOptions.FromEnvironment"/>), read when a family first asks; a family with no drafter of its
        /// own never does.
        /// </summary>
        public SpeculationOptions Speculation
        {
            get => _speculation ??= SpeculationOptions.FromEnvironment();
            init => _speculation = GivenSpeculation = value;
        }

        /// <summary>
        /// The speculation the caller handed to this load, or null when it gave none (<see cref="Speculation"/> is then the
        /// environment's): the server and the CLI always give theirs; a library caller, a probe or a host that switches
        /// speculation on a loaded model does not, and may ask for drafts later. A family that loaded its own draft head
        /// whatever the run asked for keeps doing so for those callers (<c>StandardDecoderModel.LoadsOwnDraftBlock</c>).
        /// </summary>
        public SpeculationOptions GivenSpeculation { get; private init; }

        /// <summary>Rebuild with a different tensor-parallel / layer-split resolution.</summary>
        public ModelCreateContext With(int tpDegree, ITensorParallelGroup tpGroup, int layerSplitDegree)
            => new(GgufPath, Backend, Probe, tpDegree, tpGroup, DraftModelPath, layerSplitDegree)
            {
                SafetensorsProbe = SafetensorsProbe,
                Diffusion = Diffusion,
                // Not read here: a speculation the caller did not give stays the environment's, read when a family asks.
                Speculation = GivenSpeculation,
            };
    }
}
