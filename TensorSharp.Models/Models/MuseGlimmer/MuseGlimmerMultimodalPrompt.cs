// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading.Tasks;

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

            // 1.5's tower also takes video clips: runs of timed frames, one <|video|> each (MuseVideoFrames).
            bool video = encoder.SupportsVideo;
            int searchFrom = 0;

            foreach (var message in history)
            {
                if (message.ImagePaths == null)
                    continue;

                if (!video)
                {
                    foreach (var imagePath in message.ImagePaths)
                        ExpandImage(imagePath);
                    continue;
                }
                foreach (QwenVideoFrames.Item item in QwenVideoFrames.Layout(message))
                {
                    if (item.IsVideo) ExpandClip(message, item.Groups);
                    else ExpandImage(message.ImagePaths[item.ImageIndex]);
                }
            }

            return inputTokens;

            void ExpandImage(string imagePath)
            {
                IMediaEmbedding cached = GetOrCreateMuseGlimmerVisionEmbedding(context, model, encoder, imagePath);
                int tokenPosition = MediaPrompt.FindTokenPosition(inputTokens, patchId, searchFrom);
                if (tokenPosition < 0)
                    return;

                inputTokens = MediaPrompt.ExpandSingleTokenPlaceholder(
                    inputTokens, tokenPosition, imageStartId, cached.TokenCount, imageEndId);
                context.AddVisionSpan(
                    cached,
                    tokenPosition + 1,
                    tokenPosition,
                    tokenPosition + cached.TokenCount + 2);
                searchFrom = tokenPosition + cached.TokenCount + 2;
            }

            void ExpandClip(ChatMessage message, IReadOnlyList<QwenVideoFrames.Group> groups)
            {
                int videoId = model.Tokenizer.LookupToken(MuseVideoFrames.VideoPlaceholder);
                int startId = model.Tokenizer.LookupToken(MuseVideoFrames.VideoStart);
                int endId = model.Tokenizer.LookupToken(MuseVideoFrames.VideoEnd);
                int separatorId = model.Tokenizer.LookupToken(MuseVideoFrames.FrameSeparator);
                int tokenPosition = videoId < 0 ? -1 : MediaPrompt.FindTokenPosition(inputTokens, videoId, searchFrom);
                if (tokenPosition < 0 || startId < 0 || endId < 0 || separatorId < 0)
                    return;

                IReadOnlyList<IMediaEmbedding> rows = GetOrCreateFramePairEmbeddings(context, model, encoder, message, groups);
                // <|vid_start|>, then for each pair its time, its rows and the separator (<|vid_end|> after the last).
                var clip = new List<int> { startId };
                for (int g = 0; g < groups.Count; g++)
                {
                    // The span takes the label with it (and the clip's first one the start token): prefix reuse and trims
                    // never leave rows without their time.
                    int spanStart = g == 0 ? 0 : clip.Count;
                    clip.AddRange(model.Tokenizer.Encode(
                        MuseVideoFrames.TimeLabel(message.ImageTimestamps[groups[g].First].Value), addSpecial: false));
                    int insertAt = clip.Count;
                    for (int i = 0; i < rows[g].TokenCount; i++) clip.Add(0);
                    clip.Add(g + 1 < groups.Count ? separatorId : endId);
                    context.AddVisionSpan(rows[g], tokenPosition + insertAt, tokenPosition + spanStart, tokenPosition + clip.Count);
                }
                var expanded = new List<int>(inputTokens.Count + clip.Count);
                expanded.AddRange(inputTokens.GetRange(0, tokenPosition));
                expanded.AddRange(clip);
                expanded.AddRange(inputTokens.GetRange(tokenPosition + 1, inputTokens.Count - tokenPosition - 1));
                inputTokens = expanded;
                searchFrom = tokenPosition + clip.Count;
            }
        }

        /// <summary>Frame pairs decoded and resized ahead of the tower (a pair is up to 19 MB of pixels).</summary>
        private const int DecodeAheadPairs = 4;

        /// <summary>The rows of a clip's frame pairs, each pair one temporal patch (<see cref="IMuseGlimmerVisionTower.EncodeFramePair"/>).
        /// Each frame is stretched to the grid its size picks, as the reference processor resizes a clip.</summary>
        private static IReadOnlyList<IMediaEmbedding> GetOrCreateFramePairEmbeddings(IMultimodalPromptContext context, ModelBase model,
            IMuseGlimmerVisionTower encoder, ChatMessage message, IReadOnlyList<QwenVideoFrames.Group> groups)
        {
            MuseGlimmerImageProcessor processor = encoder.VideoProcessor;
            var pairs = new MediaPairSource[groups.Count];
            for (int i = 0; i < pairs.Length; i++)
            {
                string first = MediaPrompt.NormalizePath(message.ImagePaths[groups[i].First]);
                string second = MediaPrompt.NormalizePath(message.ImagePaths[groups[i].Second]);
                pairs[i] = new MediaPairSource("muse-pair:" + (MediaContentId.OfFile(first) ?? "path:" + first) + ":"
                    + (MediaContentId.OfFile(second) ?? "path:" + second), first, second);
            }
            return context.GetOrCreatePairEmbeddings(MediaCacheKind.VideoFrame, pairs, misses =>
            {
                var encoded = new EncodedMedia[misses.Count];
                // Decoding and resizing are host work off the GPU lock, a few pairs ahead of the tower: every frame of a clip
                // in F32 at once would be gigabytes.
                for (int at = 0; at < misses.Count; at += DecodeAheadPairs)
                {
                    int start = at, count = Math.Min(DecodeAheadPairs, misses.Count - at);
                    var frames = model.RunOutsideGpuComputeLock(() =>
                    {
                        var decoded = new ((float[] Pixels, int Width, int Height) First, (float[] Pixels, int Width, int Height) Second)[count];
                        Parallel.For(0, count, k =>
                        {
                            MediaPairSource pair = pairs[misses[start + k]];
                            var first = processor.ProcessImage(pair.FirstPath);
                            decoded[k] = (first, pair.SecondPath == pair.FirstPath ? first : processor.ProcessImage(pair.SecondPath));
                        });
                        return decoded;
                    });
                    for (int k = 0; k < count; k++)
                    {
                        var (first, second) = frames[k];
                        if (first.Width != second.Width || first.Height != second.Height)
                            throw new ArgumentException($"a video's frames must have one size: got frames that resize to " +
                                $"{first.Width}x{first.Height} and {second.Width}x{second.Height}.");
                        encoded[start + k] = new EncodedMedia(
                            encoder.EncodeFramePair(first.Pixels, second.Pixels, first.Width, first.Height, model.YieldGpuComputeLock));
                        model.YieldGpuComputeLock();
                    }
                }
                return encoded;
            });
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
