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
    /// Inkling 2's prompt expansion over the injector's shared machinery (<see cref="IMultimodalPromptContext"/>). The
    /// template renders an image as its own message block,
    /// <c>&lt;|message_user|&gt;&lt;|content_image|&gt;&lt;|unused_200054|&gt;&lt;|end_message|&gt;</c>. Each image token
    /// is widened in place to the image's N filler rows, which the tower's rows overwrite before the first layer: the
    /// block then holds <c>&lt;|content_image|&gt;</c>, the rows and <c>&lt;|end_message|&gt;</c>, llama.cpp's mtmd layout
    /// for PROJECTOR_TYPE_INKLING2V (img_beg <c>&lt;|content_image|&gt;</c>, no img_end). The images are taken in the
    /// order the template renders them, message by message.
    /// </summary>
    internal static class Inkling2MultimodalPrompt
    {
        internal static List<int> ProcessInkling2History(IMultimodalPromptContext context, Inkling2RuntimeModel model,
            List<ChatMessage> history, List<int> inputTokens)
        {
            Inkling2VisionTower tower = model.VisionTower;
            if (tower == null || history == null)
                return inputTokens;

            int imageId = model.Tokenizer.LookupToken(ChatTemplate.Inkling2ImageToken);
            if (imageId < 0)
                return inputTokens;

            int searchFrom = 0;
            foreach (var message in history)
            {
                if (message?.ImagePaths == null)
                    continue;

                foreach (var imagePath in message.ImagePaths)
                {
                    IMediaEmbedding cached = GetOrCreateInkling2VisionEmbedding(context, model, tower, imagePath);
                    int tokenPosition = MediaPrompt.FindTokenPosition(inputTokens, imageId, searchFrom);
                    if (tokenPosition < 0)
                        continue;

                    int count = cached.TokenCount;
                    var expanded = new List<int>(inputTokens.Count + count - 1);
                    for (int i = 0; i < tokenPosition; i++)
                        expanded.Add(inputTokens[i]);
                    for (int i = 0; i < count; i++)
                        expanded.Add(0);
                    for (int i = tokenPosition + 1; i < inputTokens.Count; i++)
                        expanded.Add(inputTokens[i]);
                    inputTokens = expanded;
                    context.AddVisionSpan(cached, tokenPosition, tokenPosition, tokenPosition + count);
                    searchFrom = tokenPosition + count;
                }
            }

            return inputTokens;
        }

        /// <summary>An image's rows: decoded and padded off the model's GPU lock (host work), encoded under it with the lock
        /// yielded between the tower's parts.</summary>
        private static IMediaEmbedding GetOrCreateInkling2VisionEmbedding(IMultimodalPromptContext context,
            Inkling2RuntimeModel model, Inkling2VisionTower tower, string imagePath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePath, fullPath =>
            {
                Inkling2ImageProcessor processor = tower.ImageProcessor;
                var (pixels, imageWidth, imageHeight) = model.RunOutsideGpuComputeLock(() => processor.ProcessImage(fullPath));
                Tensor embeddings = tower.Encode(pixels, imageWidth, imageHeight, model.YieldGpuComputeLock);
                return new EncodedMedia(embeddings);
            });
        }
    }
}
