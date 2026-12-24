// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// GLM-5.3 Flash's image input on the shared runtime (docs/design/glm53flash-unified.md stage S7). The tower is GLM-OCR as a
    /// graph program on this model's executor (<see cref="QwenVLVisionTower.FromGlmOcr(string, IAllocator, BackendType)"/>, D8:
    /// a variant of the Qwen-VL program). Each <c>&lt;|image|&gt;</c> of the prompt becomes the image's merged-patch rows
    /// (<see cref="GlmNextMultimodalPrompt"/>), which enter the forward through the media queue
    /// (<see cref="StandardDecoderModel.QueueMedia"/>) over the placeholder tokens' embeddings, before the embedding is replicated
    /// into the hyper-connection streams: the legacy executor's override (<c>ggml_set_rows</c> into the token embeddings). The
    /// text tower is NoPE, so an image's rows take ordinary positions and attend causally, as text.
    /// </summary>
    internal sealed partial class Glm5NextRuntimeModel : IVisionCapableModel, IMultimodalPromptExpander
    {
        /// <summary>The vision tower, or null (no mmproj loaded).</summary>
        public QwenVLVisionTower VisionEncoder { get; private set; }

        bool IVisionCapableModel.IsVisionEncoderLoaded => VisionEncoder != null;

        /// <summary>Load GLM-5.3 Flash's vision tower from its mmproj (<c>clip.projector_type</c> <c>glm5v</c>, as published, or <c>glm5next</c>); its rows must
        /// be this model's width.</summary>
        public void LoadVisionEncoder(string mmProjPath) => LoadGlmOcrTower(mmProjPath, policy: null);

        /// <summary><see cref="LoadVisionEncoder(string)"/> with the tower's precision named (tests; null: the backend's
        /// default). Not an overload: the multimodal coverage checks look the loader up by name.</summary>
        internal void LoadGlmOcrTower(string mmProjPath, QwenVLVisionTower.GlmOcrPolicy policy)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            QwenVLVisionTower tower = QwenVLVisionTower.FromGlmOcr(mmProjPath, _allocator, _backend, executor: null, policy);
            if (tower.ProjectionDim != Config.HiddenSize)
            {
                tower.Dispose();
                throw new NotSupportedException($"'{Path.GetFileName(mmProjPath)}' projects images to rows of {tower.ProjectionDim}; " +
                    $"{Config.Architecture} embeds rows of {Config.HiddenSize}. Load the mmproj made for this model.");
            }
            VisionEncoder?.Dispose();
            tower.SetHostModel(this);
            VisionEncoder = tower;
            // Its blank encode (the weights' upload, the kernels): now, or after the host is ready where it defers them.
            AddMediaWarmUp(() => { if (ReferenceEquals(VisionEncoder, tower)) tower.WarmUp(); });
        }

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
            => GlmNextMultimodalPrompt.ProcessGlmNextHistory(context, Tokenizer, VisionEncoder, history, inputTokens);

        private void DisposeVision()
        {
            VisionEncoder?.Dispose();
            VisionEncoder = null;
        }
    }
}
