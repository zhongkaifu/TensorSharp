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
    /// Mistral 5's image input on the shared runtime. The tower is <see cref="PixtralVisionTower"/>, graph programs on this model's executor,
    /// from the mmproj published with the model. <see cref="NemoChonkMultimodalPrompt"/> lays an image's tokens out, and its rows enter a forward
    /// through the media queue (<see cref="StandardDecoderModel.QueueMedia"/>), over the embeddings of the tokens they stand for and before the
    /// embedding is copied into the residual streams (<see cref="EmitStreamInput"/>), so every stream starts with them. The model has no
    /// positions and its delta products run in token order: an image's rows are causal, as text is, and may be cut into chunks anywhere.
    /// </summary>
    internal sealed partial class NemoChonkRuntimeModel : IVisionCapableModel, IMultimodalPromptExpander
    {
        /// <summary>The vision tower, or null (no mmproj loaded).</summary>
        public PixtralVisionTower VisionTower { get; private set; }

        bool IVisionCapableModel.IsVisionEncoderLoaded => VisionTower != null;

        /// <summary>Load the tower of the mmproj at <paramref name="mmProjPath"/>, whose rows must have this model's width.</summary>
        public void LoadVisionEncoder(string mmProjPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            using (var gguf = new GgufFile(mmProjPath))
            {
                uint width = gguf.GetUint32("clip.vision.projection_dim", 0);
                if (width != Config.HiddenSize)
                    throw new NotSupportedException($"'{Path.GetFileName(mmProjPath)}' projects images to rows of {width}; {Config.Architecture} embeds rows of " +
                        $"{Config.HiddenSize}. Load the mmproj published with this model.");
            }
            var tower = new PixtralVisionTower(mmProjPath, _allocator, _backend);
            DisposeVision();
            tower.SetHostModel(this);
            VisionTower = tower;
            // Its blank encode (the weights' upload, the kernels): now, or once the host is ready where it defers them.
            AddMediaWarmUp(() => { if (ReferenceEquals(VisionTower, tower)) tower.WarmUp(); });
        }

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
            => NemoChonkMultimodalPrompt.Expand(context, this, VisionTower, history, inputTokens);

        /// <summary>The MTP head embeds an image as the trunk does: its embeddings are the trunk's, images merged in.</summary>
        protected override bool DraftReadsMediaRows => true;

        private void DisposeVision()
        {
            VisionTower?.Dispose();
            VisionTower = null;
        }
    }
}
