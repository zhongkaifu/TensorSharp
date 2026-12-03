// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>DeepSeek V4.1's prompt expansion over the injector's shared machinery
    /// (<see cref="IMultimodalPromptContext"/>): each image placeholder becomes the vision companion's rows (the legacy model's
    /// and the runtime family's, <see cref="IDeepSeek41Vision"/>).</summary>
    internal static class DeepSeek41MultimodalPrompt
    {
        internal static List<int> ProcessDeepSeek41History(IMultimodalPromptContext context, IDeepSeek41Vision model,
            List<ChatMessage> history, List<int> inputTokens)
        {
            var imagePaths = MediaPrompt.GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;
            if (!model.IsVisionEncoderLoaded)
                throw new InvalidOperationException("Image input requires a V4.1 vision companion: --mmproj with the prepared deepseek41.vision.gguf or llama.cpp's deepseek41v mmproj.");

            int imageId = model.ImageTokenId;
            int placeholders = 0;
            foreach (int token in inputTokens)
                if (token == imageId) placeholders++;
            if (placeholders != imagePaths.Count)
                throw new InvalidOperationException($"V4.1 prompt has {placeholders} image placeholders for {imagePaths.Count} attachments.");

            var cached = new IMediaEmbedding[imagePaths.Count];
            var counts = new int[imagePaths.Count];
            for (int i = 0; i < imagePaths.Count; i++)
            {
                cached[i] = context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePaths[i], fullPath =>
                    new EncodedMedia(model.EncodeImage(fullPath)));
                counts[i] = cached[i].TokenCount;
            }
            inputTokens = ChatTemplate.ExpandImageTokens(inputTokens, imageId, counts);
            int searchFrom = 0;
            for (int i = 0; i < cached.Length; i++)
            {
                int start = MediaPrompt.FindTokenPosition(inputTokens, imageId, searchFrom);
                if (start < 0)
                    throw new InvalidOperationException("Expanded V4.1 image span is missing from the prompt.");
                context.AddVisionSpan(cached[i], start, start, start + counts[i]);
                searchFrom = start + counts[i];
            }
            return inputTokens;
        }
    }
}
