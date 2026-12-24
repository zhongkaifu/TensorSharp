// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
namespace TensorSharp.GGML
{
    /// <summary>A prompt step's routed experts on TensorSharp's Metal kernels (tsg_metal_prompt_experts.h): what tests and
    /// diagnostics read of them. Graphs on ggml_metal take them by themselves.</summary>
    public static class GgmlMetalPromptExperts
    {
        /// <summary>Whether the initialized backend has the kernels: ggml_metal on a GPU with the Metal 4 tensor API.</summary>
        public static bool Available => GgmlNative.TSGgml_MetalPromptExperts() != 0;

        /// <summary>The expert layers they have computed in this process.</summary>
        public static long Layers => GgmlNative.TSGgml_MetalPromptExpertLayers();

        /// <summary>Tests: graphs compiled after Enable(false) keep ggml-metal's products, the reference.</summary>
        public static void Enable(bool on) => GgmlNative.TSGgml_MetalPromptExpertsEnable(on ? 1 : 0);
    }
}
