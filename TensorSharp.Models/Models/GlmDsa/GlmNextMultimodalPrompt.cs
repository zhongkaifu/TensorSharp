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
    /// <summary>GLM-5.3-Flash's prompt expansion over the injector's shared machinery
    /// (<see cref="IMultimodalPromptContext"/>): <c>&lt;|image|&gt;</c> runs over the GLM-Next tower.</summary>
    internal static class GlmNextMultimodalPrompt
    {
        /// <summary>
        /// GLM-5.3-Flash (glm5next) prompt processing: expand each <c>&lt;|image|&gt;</c>
        /// placeholder to the image's merged-patch token count and record the
        /// embedding spans. The text tower is NoPE, so unlike the Qwen-VL family
        /// no MRoPE position table is built - image tokens occupy ordinary
        /// sequential positions.
        /// </summary>
        internal static List<int> ProcessGlmNextHistory(IMultimodalPromptContext context, GlmDsaModel model,
            List<ChatMessage> history, List<int> inputTokens)
        {
            var encoder = model.VisionEncoder;
            if (encoder == null)
                return inputTokens;

            var imagePaths = MediaPrompt.GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;

            int imageId = model.Tokenizer.LookupToken("<|image|>");
            if (imageId < 0)
                return inputTokens;

            var processor = new GlmNextImageProcessor(encoder.PatchSize, encoder.SpatialMergeSize);
            var cachedEmbeddings = new IMediaEmbedding[imagePaths.Count];
            var tokenCounts = new int[imagePaths.Count];
            for (int i = 0; i < imagePaths.Count; i++)
            {
                cachedEmbeddings[i] = GetOrCreateGlmNextVisionEmbedding(context, encoder, processor, imagePaths[i]);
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
            GlmNextVisionEncoder encoder,
            GlmNextImageProcessor processor,
            string imagePath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePath, fullPath =>
            {
                var (pixels, canvasH, canvasW) = processor.ProcessImage(fullPath);
                Tensor embeddings = encoder.Encode(pixels, canvasH, canvasW);
                int mergedH = canvasH / processor.PatchSize / processor.MergeSize;
                int mergedW = canvasW / processor.PatchSize / processor.MergeSize;
                return new EncodedMedia(embeddings, mergedH, mergedW);
            });
        }
    }
}
