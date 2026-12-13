// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>GLM-5.3-Flash's prompt expansion over the injector's shared machinery
    /// (<see cref="IMultimodalPromptContext"/>): <c>&lt;|image|&gt;</c> runs over the GLM-Next tower (the legacy
    /// <see cref="GlmNextVisionEncoder"/> or the graph tower, <see cref="QwenVLVisionTower.FromGlmOcr(string, IAllocator, BackendType)"/>).</summary>
    internal static class GlmNextMultimodalPrompt
    {
        /// <summary>The image placeholder GLM-5.3 Flash's template renders (inside <c>&lt;|begin_of_image|&gt;</c> /
        /// <c>&lt;|end_of_image|&gt;</c>), expanded to the image's merged-patch rows.</summary>
        internal const string ImageToken = "<|image|>";

        /// <summary>The legacy model's expansion (<see cref="GlmDsaModel"/> and its managed encoder).</summary>
        internal static List<int> ProcessGlmNextHistory(IMultimodalPromptContext context, GlmDsaModel model,
            List<ChatMessage> history, List<int> inputTokens)
        {
            var encoder = model.VisionEncoder;
            if (encoder == null)
                return inputTokens;
            return Expand(context, model.Tokenizer, new GlmNextImageProcessor(encoder.PatchSize, encoder.SpatialMergeSize),
                encoder.Encode, history, inputTokens);
        }

        /// <summary>
        /// The runtime family's expansion over the graph tower: the tower's media preparation brackets the encodes (it yields its
        /// GPU lock between programs and may drop its device copies after the request's media, as the Qwen-VL family's). A
        /// prompt with images and no tower is refused rather than answered without its pixels.
        /// </summary>
        internal static List<int> ProcessGlmNextHistory(IMultimodalPromptContext context, ITokenizer tokenizer, QwenVLVisionTower tower,
            List<ChatMessage> history, List<int> inputTokens)
        {
            if (MediaPrompt.GetImagePathsInPromptOrder(history).Count == 0)
                return inputTokens;
            if (tower == null)
                throw new InvalidOperationException("GLM-5.3 Flash image input requires a loaded vision projector (--mmproj); no vision encoder is active.");
            tower.BeginMediaPreparation();
            try
            {
                return Expand(context, tokenizer, new GlmNextImageProcessor(tower.PatchSize, tower.SpatialMergeSize), (pixels, height, width) =>
                {
                    tower.MakeRoomForUncachedMedia();
                    return tower.Encode(pixels, height, width);
                }, history, inputTokens);
            }
            finally
            {
                tower.EndMediaPreparation();
            }
        }

        /// <summary>
        /// GLM-5.3-Flash (glm5next) prompt processing: expand each <c>&lt;|image|&gt;</c>
        /// placeholder to the image's merged-patch token count and record the
        /// embedding spans. The text tower is NoPE, so unlike the Qwen-VL family
        /// no MRoPE position table is built - image tokens occupy ordinary
        /// sequential positions.
        /// </summary>
        private static List<int> Expand(IMultimodalPromptContext context, ITokenizer tokenizer, GlmNextImageProcessor processor,
            Func<float[], int, int, Tensor> encode, List<ChatMessage> history, List<int> inputTokens)
        {
            var imagePaths = MediaPrompt.GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;

            int imageId = tokenizer.LookupToken(ImageToken);
            if (imageId < 0)
                return inputTokens;

            var cachedEmbeddings = new IMediaEmbedding[imagePaths.Count];
            var tokenCounts = new int[imagePaths.Count];
            for (int i = 0; i < imagePaths.Count; i++)
            {
                cachedEmbeddings[i] = GetOrCreateGlmNextVisionEmbedding(context, encode, processor, imagePaths[i]);
                tokenCounts[i] = cachedEmbeddings[i].TokenCount;
            }

            inputTokens = ChatTemplate.ExpandImageTokens(inputTokens, imageId, tokenCounts);

            int searchFrom = 0;
            for (int i = 0; i < imagePaths.Count; i++)
            {
                int start = MediaPrompt.FindTokenPosition(inputTokens, imageId, searchFrom);
                if (start < 0)
                    break;
                context.AddVisionSpan(cachedEmbeddings[i], start, start, start + tokenCounts[i]);
                searchFrom = start + tokenCounts[i];
            }

            return inputTokens;
        }

        private static IMediaEmbedding GetOrCreateGlmNextVisionEmbedding(
            IMultimodalPromptContext context,
            Func<float[], int, int, Tensor> encode,
            GlmNextImageProcessor processor,
            string imagePath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePath, fullPath =>
            {
                var (pixels, canvasH, canvasW) = processor.ProcessImage(fullPath);
                Tensor embeddings = encode(pixels, canvasH, canvasW);
                int mergedH = canvasH / processor.PatchSize / processor.MergeSize;
                int mergedW = canvasW / processor.PatchSize / processor.MergeSize;
                return new EncodedMedia(embeddings, mergedH, mergedW);
            });
        }
    }
}
