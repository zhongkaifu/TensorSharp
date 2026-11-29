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
    /// The <c>muse-glimmer</c> tower's prompt expansion over the injector's shared machinery
    /// (<see cref="IMultimodalPromptContext"/>), shared by <see cref="MuseGlimmerRuntimeModel"/> and
    /// <see cref="MuseSparkModel"/>.
    /// </summary>
    internal static class MuseGlimmerMultimodalPrompt
    {
        /// <summary>
        /// Muse-Glimmer renders an image part as a single &lt;|patch|&gt; token. Each one is
        /// expanded in place to [&lt;|image_start|&gt;, N filler rows, &lt;|image_end|&gt;] where N is
        /// the encoder's merged-patch count for that image; the filler rows are overwritten
        /// by the projected vision embeddings before the layer loop. This mirrors llama.cpp's
        /// mtmd chunking for PROJECTOR_TYPE_MUSE_GLIMMER (img_beg "&lt;|image_start|&gt;",
        /// img_end "&lt;|image_end|&gt;"). Muse Spark publishes the same vision tower and
        /// image-token contract, so image caching and placeholder expansion are shared by
        /// both models (<see cref="IMuseGlimmerVisionTower"/>).
        /// </summary>
        internal static List<int> ProcessMuseGlimmerHistory(IMultimodalPromptContext context, ModelBase model,
            IMuseGlimmerVisionTower encoder, List<ChatMessage> history, List<int> inputTokens)
        {
            if (encoder == null)
                return inputTokens;

            int patchId = model.Tokenizer.LookupToken("<|patch|>");
            int imageStartId = model.Tokenizer.LookupToken("<|image_start|>");
            int imageEndId = model.Tokenizer.LookupToken("<|image_end|>");
            if (patchId < 0 || imageStartId < 0 || imageEndId < 0)
                return inputTokens;

            int searchFrom = 0;

            foreach (var message in history)
            {
                if (message.ImagePaths == null)
                    continue;

                foreach (var imagePath in message.ImagePaths)
                {
                    IMediaEmbedding cached = GetOrCreateMuseGlimmerVisionEmbedding(context, model, encoder, imagePath);
                    int tokenPosition = MediaPrompt.FindTokenPosition(inputTokens, patchId, searchFrom);
                    if (tokenPosition < 0)
                        continue;

                    inputTokens = MediaPrompt.ExpandSingleTokenPlaceholder(
                        inputTokens, tokenPosition, imageStartId, cached.TokenCount, imageEndId);
                    context.AddVisionSpan(
                        cached,
                        tokenPosition + 1,
                        tokenPosition,
                        tokenPosition + cached.TokenCount + 2);
                    searchFrom = tokenPosition + cached.TokenCount + 2;
                }
            }

            return inputTokens;
        }

        /// <summary>An image's rows: decoded and stretched off the model's GPU lock (host work), encoded under it with the
        /// lock yielded between the tower's parts.</summary>
        private static IMediaEmbedding GetOrCreateMuseGlimmerVisionEmbedding(IMultimodalPromptContext context, ModelBase model,
            IMuseGlimmerVisionTower encoder, string imagePath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePath, fullPath =>
            {
                MuseGlimmerImageProcessor processor = encoder.ImageProcessor;
                var (pixels, imageWidth, imageHeight) = model.RunOutsideGpuComputeLock(() => processor.ProcessImage(fullPath));
                Tensor embeddings = encoder.Encode(pixels, imageWidth, imageHeight, model.YieldGpuComputeLock);
                return new EncodedMedia(embeddings);
            });
        }
    }
}
