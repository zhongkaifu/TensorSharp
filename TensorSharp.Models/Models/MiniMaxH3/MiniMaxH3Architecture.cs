// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models.MiniMaxH3
{
    /// <summary>MiniMax-H3 architecture plug-in (video/image generation).</summary>
    internal static class MiniMaxH3Architecture
    {
        /// <summary>The backends a whole clip runs on (the serving contract's). ggml_vulkan runs the denoiser
        /// (MiniMaxH3DenoiserTests) but no whole clip has been validated there.</summary>
        private static readonly BackendType[] Backends =
            { BackendType.Cpu, BackendType.Cuda, BackendType.Mlx, BackendType.GgmlCpu, BackendType.GgmlMetal, BackendType.GgmlCuda };

        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            Id = MiniMaxH3Model.ArchitectureId,
            DisplayName = "MiniMax-H3",
            Aliases = new[] { MiniMaxH3Model.ArchitectureId, "minimax_h3" },
            // A host's load refuses a backend outside the contract here, before anything is read: the denoiser runs on
            // ggml_vulkan, so a clip there would otherwise run end to end on a path no clip has been validated on.
            Factory = c => Array.IndexOf(Backends, c.Backend) >= 0
                ? new MiniMaxH3Model(c.GgufPath, c.Backend, c.LayerSplitDegree, c.TpDegree, c.TpGroup, c.Diffusion)
                : throw new ModelLoadRefusedException($"MiniMax-H3 runs on {BackendNames.Describe(Backends)}, not --backend " +
                    $"{BackendNames.OptionName(c.Backend)}: no whole clip has been validated there."),

            // MiniMax-H3's published GGUFs carry ZERO metadata - no architecture string at
            // all - so they have to be recognised by their tensors. Without this detector,
            // architecture resolution fails closed.
            DetectFromTensors = MiniMaxH3Model.LooksLikeMiniMaxH3,
            // A quantized ComfyUI release of the audio-video denoiser (minimax_h3_*_int8_convrot / _w6a8.safetensors): its
            // tensor names are the GGUF's, its block projections rotated INT8 rows. Float safetensors are not claimed.
            DetectSafetensors = MiniMaxH3Model.LooksLikeQuantizedMiniMaxH3,

            // A clip runs on the shared diffusion runtime (DiffusionVideoPipeline with MiniMaxH3Family; MiniMaxH3Denoiser is
            // its IDenoiser). --layer-split N runs the denoiser's blocks as whole-block stages over N GPUs on cuda and
            // ggml_cuda (DenoiserStages; MiniMaxH3DenoiserTests.WholeBlockStages*). --tp N shards the denoiser's blocks over
            // N GPUs on cuda (DenoiserRanks: heads and FFN columns a GPU, two all-reduces a block; MiniMaxH3DenoiserTests.
            // TensorParallel*, on the managed executor of a simulated group here and on two CUDA devices). The factory passes
            // both degrees on, and the text encoder, vision tower and VAEs stay on the first GPU. On ggml_cuda tensor
            // parallelism is a gap (GGML's ranked graph runner refuses graphs with DiT regions, which every block of the step
            // is made of), as is the hybrid (tensor-parallel stages); a distributed group never reaches the model.
            Serving = ServingContract.SharedDiffusionRuntime(Backends,
                tensorParallelBackends: new[] { BackendType.Cuda },
                tensorParallelGap: "minimax-h3 shards its denoiser over the GPUs of cuda only: GGML's ranked graph runner refuses " +
                    "graphs with the DiT regions every block of its step is made of; --layer-split N places the denoiser's blocks " +
                    "over N GPUs of ggml_cuda instead.",
                layerSplitBackends: new[] { BackendType.Cuda, BackendType.GgmlCuda }),
            SupportsDistributedTensorParallel = false,

            // Step-distillation adapters (the LightX2V Turbo plug-ins) as minimax-h3-lora
            // configs, which declare the checkpoint partition and the sampling contract.
            LoraPluginType = LoraCliFlags.MiniMaxH3PluginType,
        };
    }
}
