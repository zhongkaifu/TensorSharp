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
    /// Inkling 2's image input on the shared runtime. The vision tower is <see cref="Inkling2VisionTower"/> (graph programs on
    /// this model's executor), loaded from the mmproj (projector type <c>inkling2v</c>). The chat template gives each image its
    /// own message block, <c>&lt;|message_user|&gt;&lt;|content_image|&gt;&lt;|unused_200054|&gt;&lt;|end_message|&gt;</c>
    /// (<see cref="ChatTemplate.RenderInkling2"/>), and the injector widens its one image token into the image's rows
    /// (<see cref="Inkling2MultimodalPrompt.ProcessInkling2History"/>: llama.cpp's mtmd layout, which opens the block with
    /// <c>&lt;|content_image|&gt;</c> and writes the rows after it). The rows enter the forward through
    /// <see cref="StandardDecoderModel.QueueMedia"/> and, unlike the token rows, skip <c>token_embd_norm</c>
    /// (<see cref="EmitStreamInput"/>; llama.cpp norms only a batch of tokens, never one of embeddings). They attend causally,
    /// as llama.cpp decodes them.
    /// </summary>
    public partial class Inkling2RuntimeModel : IVisionCapableModel, IMultimodalPromptExpander
    {
        /// <summary>The vision tower, or null (no mmproj loaded).</summary>
        public Inkling2VisionTower VisionTower { get; private set; }

        bool IVisionCapableModel.IsVisionEncoderLoaded => VisionTower != null;

        /// <summary>Load the vision tower of an Inkling 2 mmproj (projector type <c>inkling2v</c>, projecting to this model's
        /// width).</summary>
        public void LoadVisionEncoder(string mmProjPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            Inkling2VisionTower tower;
            using (var gguf = new GgufFile(mmProjPath))
            {
                int width = (int)gguf.GetUint32("clip.vision.projection_dim", 0);
                if (width != Config.HiddenSize)
                    throw new NotSupportedException(
                        $"'{Path.GetFileName(mmProjPath)}' projects images to rows of {width}; {Config.Architecture} embeds rows of {Config.HiddenSize}. " +
                        "Load the mmproj published with this model.");
                tower = new Inkling2VisionTower(gguf, _allocator, _backend);
            }
            VisionTower?.Dispose();
            VisionTower = tower;
            Console.WriteLine($"{Config.Architecture}: vision tower from '{Path.GetFileName(mmProjPath)}': {tower.BlockCount} layers of " +
                $"{tower.EmbeddingLength} on {tower.Graph.Executor.GetType().Name}, up to {Inkling2VisionTower.MaxTokens} rows an image");
        }

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        /// <summary>The image rows skip <c>token_embd_norm</c> (<see cref="EmitStreamInput"/>).</summary>
        protected override bool StreamInputReadsMediaRows => true;

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
            => Inkling2MultimodalPrompt.ProcessInkling2History(context, this, history, inputTokens);

        private void DisposeVisionTower()
        {
            VisionTower?.Dispose();
            VisionTower = null;
        }
    }
}
