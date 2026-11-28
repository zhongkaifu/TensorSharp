// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models.QwenImage21
{
    /// <summary>
    /// What Qwen-Image-2.1 measured about running its denoiser's steps fast, kept apart from what the steps compute (D07):
    /// the programs name the tuning (<see cref="WideTokenProfile"/>), and each backend's policy says what it means there,
    /// registered here through that backend.
    /// </summary>
    internal static class QwenImage21Tuning
    {
        /// <summary>The retired graph's ggml_cuda offload (its TS_QWEN21_CUBLAS_MATMUL / _MIN_ROWS defaults): Q4_K and Q6_K
        /// products of 256 rows or more on cuBLAS BF16 (int8 or FP8 where --diffusion-products asks), every unmasked attention
        /// on cuDNN whatever its query's strides, BF16 weights on ggml's own products.</summary>
        internal static readonly GgmlWideTokenRoutes GgmlCudaRoutes = new(MinRows: 256, Q6K: true, StridedAttention: true, FloatWeightsOnGgml: true);

        /// <summary>The profile every denoiser step's program carries (every product of a step has an image's rows, the time
        /// MLP's two aside), registered with the GGML backend's lowering policy (<see cref="GgmlCudaRoutes"/>) before any
        /// program can carry it. The managed and direct CUDA executors read only the program's width.</summary>
        internal static readonly GraphWideTokenProfile WideTokenProfile =
            GgmlWideTokenLowering.Register(new GraphWideTokenProfile(QwenImage21Family.ArchitectureId + "/denoiser-step"), GgmlCudaRoutes);
    }
}
