// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models.QwenImage21
{
    /// <summary>Qwen-Image-2.1 architecture plug-in, built on the shared diffusion runtime (any other Qwen-Image transformer is
    /// refused by <see cref="QwenImage21DiffusionModel"/>).</summary>
    internal static class QwenImage21Architecture
    {
        public static ModelArchitectureDescriptor Descriptor { get; } = new()
        {
            Id = QwenImage21Family.ArchitectureId,
            DisplayName = "Qwen-Image",
            Aliases = new[] { "qwen_image", "qwen-image" },
            // --tp shards the diffusion transformer (heads and MLP columns per GPU); --layer-split splits its blocks over the
            // GPUs as whole-block stages (DenoiserStages). Either way the text encoder and VAE stay on the first GPU.
            Factory = c => new QwenImage21DiffusionModel(c.GgufPath, c.Backend, c.TpDegree, c.TpGroup, c.LayerSplitDegree, c.Diffusion),
            // Layer split is declared where the stages are tested against one device on two GPUs (ggml_cuda,
            // QwenImage21DenoiserTests.WholeBlockStagesOnTwoGpusMatchOneGpu); ggml_vulkan runs the same programs but no test
            // covers it there, so it stays a gap, as does the hybrid (tensor-parallel stages).
            Serving = ServingContract.SharedDiffusionRuntime(
                new[] { BackendType.Cpu, BackendType.GgmlCpu, BackendType.GgmlMetal, BackendType.GgmlCuda, BackendType.GgmlVulkan },
                tensorParallelBackends: ServingBackends.GgmlMultiDevice,
                tensorParallelGap: "qwen-image shards its transformer over the GPUs of ggml_cuda and ggml_vulkan only.",
                layerSplitGap: "qwen-image's whole-block stages are validated on ggml_cuda only, not on ggml_vulkan.",
                layerSplitBackends: new[] { BackendType.GgmlCuda }),
            SupportsDistributedTensorParallel = false,
            DetectFromTensors = LooksLikeVersion21,
            // A quantized ComfyUI release (Comfy-Org/Qwen-Image-2.1 qwen_image_2.1[_turbo]_int8_convrot.safetensors): the
            // transformer in its original names with its block projections as rotated INT8 rows, read from the header.
            DetectSafetensors = LooksLikeQuantizedVersion21,
            LoraPluginType = LoraCliFlags.QwenImagePluginType,
        };

        /// <summary>A safetensors file that is the Qwen-Image-2.1 transformer (shapes outermost first there) with quantized
        /// ComfyUI modules. A float safetensors release is not claimed: the GGUFs are the float and K-quant checkpoints.</summary>
        private static bool LooksLikeQuantizedVersion21(SafetensorsFile file)
        {
            if (file == null || !ComfyQuantizedSafetensors.IsQuantized(file)) return false;
            string prefix = file.Tensors.ContainsKey("img_in.weight") ? "" : "model.diffusion_model.";
            bool Has(string name, params long[] shape)
            {
                if (!file.Tensors.TryGetValue(prefix + name, out SafetensorTensorInfo tensor) || tensor.Shape.Length != shape.Length)
                    return false;
                for (int i = 0; i < shape.Length; i++)
                    if (tensor.Shape[i] != shape[i]) return false;
                return true;
            }
            return Has("img_in.weight", 4096, 64)
                && Has("txt_in.text_norm.weight", 4096)
                && Has("txt_in.in_layer.weight", 4096, 4096)
                && Has("modulation.1.weight", 16384, 4096)
                && Has("proj_out.weight", 64, 4096)
                && Has("transformer_blocks.0.attn.to_q.weight", 4096, 4096)
                && Has("transformer_blocks.0.attn.norm_q.weight", 128)
                && Has("transformer_blocks.0.img_mlp.out.weight", 4096, 12288)
                && (Has("transformer_blocks.0.img_mlp.gate_up.weight", 24576, 4096)
                    || (Has("transformer_blocks.0.img_mlp.gate_layer.weight", 12288, 4096)
                        && Has("transformer_blocks.0.img_mlp.proj.weight", 12288, 4096)));
        }

        /// <summary>
        /// Community Qwen-Image-2.1 GGUFs can contain no metadata at all. Identify their single-stream transformer from its input,
        /// conditioning and block layout, without opening tensor data or relying on the file name.
        /// </summary>
        private static bool LooksLikeVersion21(GgufFile file)
        {
            // The two namespaces QwenImage21Weights accepts, with its precedence.
            string prefix = file.Tensors.ContainsKey("img_in.weight") ? "" : "model.diffusion_model.";
            bool Has(string name, params ulong[] shape)
            {
                if (!file.Tensors.TryGetValue(prefix + name, out var tensor) || tensor.Shape.Length != shape.Length)
                    return false;
                for (int i = 0; i < shape.Length; i++)
                    if (tensor.Shape[i] != shape[i]) return false;
                return true;
            }

            // A text norm alone is insufficient: nearby diffusion architectures share common projection names. Check
            // Qwen-Image-2.1's dimensions and gated image MLP as well. The loader validates remaining blocks.
            return Has("img_in.weight", 64, 4096)
                && Has("txt_in.text_norm.weight", 4096)
                && Has("txt_in.in_layer.weight", 4096, 4096)
                && Has("txt_in.out_layer.weight", 4096, 4096)
                && Has("time_text_embed.timestep_embedder.linear_1.weight", 256, 4096)
                && Has("time_text_embed.timestep_embedder.linear_2.weight", 4096, 4096)
                && Has("modulation.1.weight", 4096, 16384)
                && Has("norm_out.linear.weight", 4096, 4096)
                && Has("proj_out.weight", 4096, 64)
                && Has("transformer_blocks.0.attn.to_q.weight", 4096, 4096)
                && Has("transformer_blocks.0.attn.norm_q.weight", 128)
                && Has("transformer_blocks.0.img_mlp.out.weight", 12288, 4096)
                && (Has("transformer_blocks.0.img_mlp.gate_up.weight", 4096, 24576)
                    || (Has("transformer_blocks.0.img_mlp.gate_layer.weight", 4096, 12288)
                        && Has("transformer_blocks.0.img_mlp.proj.weight", 4096, 12288)));
        }
    }
}
