// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Gemma 4's image, video and audio input on the shared runtime. The towers are the family's (<see cref="Gemma4VisionTower"/>
    /// SigLIP / unified, <see cref="Gemma4AudioEncoder"/>), loaded from the mmproj (or, for the vision tower, a HuggingFace
    /// shard); the family's expansion, on the injector's shared machinery, turns each <c>&lt;|image&gt;</c> /
    /// <c>&lt;|audio&gt;</c> into its soft-token span (<see cref="Gemma4MultimodalPrompt.ProcessGemma4History"/>), and the rows enter the forward through <see cref="StandardDecoderModel.QueueMedia"/>, written over their placeholder rows
    /// before the stream input's sqrt(n_embd) scale skips them; they attend as the checkpoint's masks say
    /// (<see cref="Gemma4DecoderModel.MediaRowAttention"/>).
    /// </summary>
    internal sealed partial class Gemma4RuntimeModel : IVisionCapableModel, IAudioCapableModel, IAudioEncoderLoader, IMultimodalPromptExpander,
        IGemma4MediaTowers
    {
        public Gemma4VisionTower VisionEncoder { get; private set; }

        public Gemma4AudioEncoder AudioEncoder { get; private set; }

        bool IVisionCapableModel.IsVisionEncoderLoaded => VisionEncoder != null;

        public void LoadVisionEncoder(string mmProjPath)
        {
            // The tower runs on the language model's backend, direct CUDA included (its graph program on the CUDA executor: F32
            // weights and products; the per-op tower's direct-CUDA stack had diverged and ran on the CPU).
            var encoder = new Gemma4VisionTower(mmProjPath, _allocator);
            encoder.SetHostModel(this);
            VisionEncoder?.Dispose();
            VisionEncoder = encoder;
        }

        public void LoadAudioEncoder(string mmProjPath)
        {
            var encoder = new Gemma4AudioEncoder(mmProjPath, _allocator);
            encoder.SetHostModel(this);
            AudioEncoder?.Dispose();
            AudioEncoder = encoder;
        }

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        /// <summary>Audio soft tokens are no block of the reference's masks (its blocks are runs of image and video tokens,
        /// transformers' <c>get_block_sequence_ids_for_mask</c>).</summary>
        public void SetAudioEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition, vision: false);

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
            => Gemma4MultimodalPrompt.ProcessGemma4History(context, this, VisionEncoder, AudioEncoder, history, inputTokens);

        public override void Dispose()
        {
            VisionEncoder?.Dispose();
            VisionEncoder = null;
            AudioEncoder?.Dispose();
            AudioEncoder = null;
            FamilyTokenDrafter?.Dispose();
            FamilyTokenDrafter = null;
            base.Dispose();
        }
    }

    /// <summary>A Gemma 4 language model's media towers (the injector and the knowledge extractor read them).</summary>
    public interface IGemma4MediaTowers
    {
        Gemma4VisionTower VisionEncoder { get; }

        Gemma4AudioEncoder AudioEncoder { get; }
    }
}
