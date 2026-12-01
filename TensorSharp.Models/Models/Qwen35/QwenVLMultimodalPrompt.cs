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
    /// <summary>
    /// The Qwen-VL family's prompt expansion over the injector's shared machinery (<see cref="IMultimodalPromptContext"/>):
    /// the qwen3vl_merger tower's image- and video-pad runs and their (T, H, W) M-RoPE position table. Shared by
    /// <see cref="Qwen35RuntimeModel"/> (Qwen 3.5 / 3.6, Qwen3.8-Flash-Next) and <see cref="Qwen3VLModel"/>.
    /// </summary>
    internal static class QwenVLMultimodalPrompt
    {
        /// <summary>
        /// Shared Qwen-VL-family prompt processing: Qwen3.5-VL and Qwen3.8-Flash-Next
        /// use the same qwen3vl_merger tower, image-pad expansion and (T,H,W) IMRoPE
        /// position assignment.
        ///
        /// <para>A still image is one <c>&lt;|image_pad|&gt;</c> span. A sampled video
        /// (frames with source times, see <see cref="QwenVideoFrames"/>) is one
        /// <c>&lt;|video_pad|&gt;</c> span per temporal pair of frames: the pair is
        /// merged by the tower's two temporal conv slices, and its span is positioned
        /// like an image at the running position of that pair, so consecutive pairs
        /// carry increasing temporal coordinates and the timestamp text between them
        /// advances the stream. That is the Qwen3-VL <c>get_rope_index</c> rule, which
        /// splits a video grid into per-pair (t = 1) entries.</para>
        /// </summary>
        internal static List<int> ProcessQwenVLHistory(IMultimodalPromptContext context, ModelBase model,
            Qwen35VisionEncoder encoder, List<ChatMessage> history, List<int> inputTokens)
        {
            var layouts = new List<(ChatMessage Message, List<QwenVideoFrames.Item> Items)>();
            bool anyVideo = false;
            if (history != null)
            {
                foreach (var message in history)
                {
                    if (message?.ImagePaths == null || message.ImagePaths.Count == 0)
                        continue;
                    var items = QwenVideoFrames.Layout(message);
                    if (items.Count == 0)
                        continue;
                    layouts.Add((message, items));
                    foreach (var item in items)
                        anyVideo |= item.IsVideo;
                }
            }
            if (layouts.Count == 0)
                return inputTokens;

            // Returning the unexpanded <|image_pad|> token here makes the language
            // model answer anyway, but it is answering about pixels it never received.
            // Keep this invariant next to Qwen's expansion as a final line of defence
            // even though the shared chat pipeline rejects the request first.
            if (encoder == null)
            {
                throw new InvalidOperationException(
                    "Qwen image input requires a loaded vision projector; no vision encoder is active.");
            }

            int imagePadId = model.Tokenizer.LookupToken(QwenVideoFrames.ImagePad);
            if (imagePadId < 0)
            {
                throw new InvalidOperationException(
                    "Qwen image input could not be expanded because the tokenizer has no <|image_pad|> token.");
            }
            int videoPadId = anyVideo ? model.Tokenizer.LookupToken(QwenVideoFrames.VideoPad) : -1;
            if (anyVideo && videoPadId < 0)
            {
                throw new InvalidOperationException(
                    "Qwen video input could not be expanded because the tokenizer has no <|video_pad|> token.");
            }
            if (anyVideo && encoder.TemporalPatchSize != QwenVideoFrames.TemporalPatchSize)
            {
                throw new NotSupportedException(
                    $"Qwen video input merges frames in pairs, but this vision projector's temporal patch size is " +
                    $"{encoder.TemporalPatchSize} (no v.patch_embd.weight.1 slice); it cannot encode a video.");
            }

            var processor = new Qwen35ImageProcessor(encoder.PatchSize, encoder.SpatialMergeSize);
            var cachedEmbeddings = new List<IMediaEmbedding>();
            var spans = new List<QwenVLVisionSpan>();
            try
            {
                foreach (var (message, items) in layouts)
                {
                    foreach (var item in items)
                    {
                        if (!item.IsVideo)
                        {
                            var cached = GetOrCreateQwenVLVisionEmbedding(context, encoder, processor, message.ImagePaths[item.ImageIndex]);
                            cachedEmbeddings.Add(cached);
                            spans.Add(new QwenVLVisionSpan(imagePadId, cached.TokenCount, cached.GridHeight, cached.GridWidth));
                            continue;
                        }

                        // One clip is resized as a whole: the Qwen3-VL video processor fits
                        // the padded frame count against a total-pixel budget, and every
                        // pair of the clip shares that size (its frames come from one file).
                        var groups = item.Groups!;
                        string firstFrame = message.ImagePaths[groups[0].First];
                        var (width, height) = Qwen35ImageProcessor.ReadImageDimensions(firstFrame);
                        var (resizedH, resizedW) = processor.SmartResizeVideo(
                            groups.Count * QwenVideoFrames.TemporalPatchSize, height, width);
                        foreach (var cached in GetOrCreateQwenVLVideoEmbeddings(context, encoder, processor, message, groups, resizedH, resizedW))
                        {
                            cachedEmbeddings.Add(cached);
                            spans.Add(new QwenVLVisionSpan(videoPadId, cached.TokenCount, cached.GridHeight, cached.GridWidth));
                        }
                    }
                }
            }
            finally
            {
                // Beside a language model that serves experts from the host, the tower's device copies go once the request's
                // media are encoded (Qwen35VisionEncoder.WarmUp says why).
                encoder.ReleaseDeviceCopiesWhenHostServesExperts();
            }

            var padIds = new HashSet<int> { imagePadId };
            if (videoPadId >= 0) padIds.Add(videoPadId);
            var (expanded, thw, starts) = LayoutQwenVLPrompt(inputTokens, spans, padIds);
            for (int i = 0; i < spans.Count; i++)
            {
                if (starts[i] < 0)
                    continue;
                context.AddVisionSpan(cachedEmbeddings[i], starts[i], starts[i], starts[i] + spans[i].TokenCount);
            }

            // Stash on the injector so QueuePromptEmbeddingsForSlice can push
            // the right slice into the model just before each Forward call.
            context.SetMRoPEPositions(thw);

            return expanded;
        }

        /// <summary>One vision span of a Qwen-VL prompt, in prompt order: which pad token
        /// it expands, how many merged tokens it holds and its merged (H, W) grid.</summary>
        internal readonly record struct QwenVLVisionSpan(int PadTokenId, int TokenCount, int MergedHeight, int MergedWidth);

        /// <summary>
        /// Expand each vision placeholder of a Qwen-VL prompt to its span's token count
        /// and build the per-token (T,H,W) M-RoPE position table for the expanded
        /// prompt. vLLM / HF Qwen3-VL (<c>get_rope_index</c>) assign positions like this:
        /// <list type="bullet">
        /// <item>text tokens get (k, k, k) where k is the running scalar position;</item>
        /// <item>a vision span whose merged grid is H x W gets, at grid cell (h, w),
        /// (base, base + h, base + w) where base is the running position at its start;
        /// after the span the running position resumes at base + max(H, W), so the
        /// following text never aliases a span position. A still image is one such
        /// span; each temporal pair of a video is one, so consecutive pairs, separated
        /// by their timestamp text, get increasing temporal ids.</item>
        /// </list>
        /// Returns the expanded tokens, the flat [3 * count] position table and each
        /// span's start index in the expanded prompt (-1 for a span the prompt never
        /// rendered a placeholder for). A placeholder of the wrong kind for the next
        /// span throws: an image where the attachments say video, or the reverse, means
        /// the prompt and the attachment list disagree and injecting would put pixels
        /// under the wrong tokens.
        /// </summary>
        internal static (List<int> Tokens, int[] Positions, int[] SpanStarts) LayoutQwenVLPrompt(
            List<int> inputTokens, IReadOnlyList<QwenVLVisionSpan> spans, IReadOnlySet<int> padTokenIds)
        {
            ArgumentNullException.ThrowIfNull(inputTokens);
            ArgumentNullException.ThrowIfNull(spans);
            ArgumentNullException.ThrowIfNull(padTokenIds);

            var expanded = new List<int>(inputTokens.Count + 1024);
            var positions = new List<int>(3 * (inputTokens.Count + 1024));
            var starts = new int[spans.Count];
            Array.Fill(starts, -1);
            int spanIdx = 0;
            int textPos = 0;

            foreach (int token in inputTokens)
            {
                if (padTokenIds.Contains(token) && spanIdx < spans.Count)
                {
                    var span = spans[spanIdx];
                    if (span.PadTokenId != token)
                    {
                        throw new InvalidOperationException(
                            $"Qwen-VL prompt placeholder {spanIdx} is token {token} but attachment {spanIdx} expands " +
                            $"token {span.PadTokenId}: the rendered prompt and the message attachments disagree " +
                            "about which spans are images and which are video pairs.");
                    }
                    if (span.TokenCount <= 0)
                        throw new InvalidOperationException($"Qwen-VL vision span {spanIdx} has no tokens.");

                    starts[spanIdx] = expanded.Count;
                    int mergedH = span.MergedHeight;
                    int mergedW = span.MergedWidth;
                    if (mergedH * mergedW != span.TokenCount)
                    {
                        Console.WriteLine($"[qwen-vl-mrope] span {spanIdx} grid {mergedH}x{mergedW}={mergedH * mergedW} " +
                                          $"!= token count {span.TokenCount}; falling back to text-only positions");
                        for (int t = 0; t < span.TokenCount; t++)
                        {
                            expanded.Add(token);
                            positions.Add(textPos); positions.Add(textPos); positions.Add(textPos);
                            textPos++;
                        }
                    }
                    else
                    {
                        int spanBase = textPos;
                        for (int h = 0; h < mergedH; h++)
                        {
                            for (int w = 0; w < mergedW; w++)
                            {
                                expanded.Add(token);
                                positions.Add(spanBase);        // T axis: constant within one span
                                positions.Add(spanBase + h);    // H axis
                                positions.Add(spanBase + w);    // W axis
                            }
                        }
                        // After the span, the running scalar jumps past its max H/W so
                        // subsequent text tokens don't alias span positions.
                        textPos = spanBase + Math.Max(mergedH, mergedW);
                    }
                    spanIdx++;
                    continue;
                }

                // Text, or a placeholder beyond the attachment list (left as it is, the
                // way ExpandImageTokens always has).
                expanded.Add(token);
                positions.Add(textPos); positions.Add(textPos); positions.Add(textPos);
                textPos++;
            }

            if (spanIdx < spans.Count)
            {
                Console.WriteLine($"Warning: the prompt renders {spanIdx} Qwen-VL vision placeholder(s) for " +
                                  $"{spans.Count} attachment span(s); the remaining span(s) are not injected.");
            }

            return (expanded, positions.ToArray(), starts);
        }

        private static IMediaEmbedding GetOrCreateQwenVLVisionEmbedding(
            IMultimodalPromptContext context,
            Qwen35VisionEncoder encoder,
            Qwen35ImageProcessor processor,
            string imagePath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePath, fullPath =>
            {
                var (pixels, resizedHeight, resizedWidth) = processor.ProcessImage(fullPath);
                Tensor embeddings = encoder.Encode(pixels, resizedHeight, resizedWidth);
                int mergedH = resizedHeight / processor.PatchSize / processor.MergeSize;
                int mergedW = resizedWidth / processor.PatchSize / processor.MergeSize;
                return new EncodedMedia(embeddings, mergedH, mergedW);
            });
        }

        /// <summary>
        /// The embeddings of a clip's temporal pairs of video frames, in pair order. Each is
        /// cached under both frame paths and the clip's resized size (the size depends on the
        /// whole clip, so the same two frames in a longer clip are a different entry). Both
        /// frames are resized to the clip size; a pair that repeats the clip's last frame
        /// encodes that frame twice, as the Qwen-VL processor pads an odd clip. The pairs
        /// not cached yet are decoded in parallel and encoded together
        /// (<see cref="Qwen35VisionEncoder.EncodeVideoPairs"/>), which stacks several per
        /// tower graph where the backend can.
        /// </summary>
        private static IReadOnlyList<IMediaEmbedding> GetOrCreateQwenVLVideoEmbeddings(
            IMultimodalPromptContext context,
            Qwen35VisionEncoder encoder,
            Qwen35ImageProcessor processor,
            ChatMessage message,
            IReadOnlyList<QwenVideoFrames.Group> groups,
            int resizedHeight,
            int resizedWidth)
        {
            var pairs = new MediaPairSource[groups.Count];
            for (int i = 0; i < groups.Count; i++)
            {
                string first = MediaPrompt.NormalizePath(message.ImagePaths[groups[i].First]);
                string second = MediaPrompt.NormalizePath(message.ImagePaths[groups[i].Second]);
                string firstId = MediaContentId.OfFile(first) ?? "path:" + first;
                string secondId = MediaContentId.OfFile(second) ?? "path:" + second;
                string key = "vid2:" + firstId + ":" + secondId + ":" + resizedHeight + "x" + resizedWidth;
                pairs[i] = new MediaPairSource(key, first, second);
            }

            return context.GetOrCreatePairEmbeddings(MediaCacheKind.VideoFrame, pairs, misses =>
            {
                var paths = new List<string>();
                var slots = new Dictionary<string, int>(StringComparer.Ordinal);
                foreach (int miss in misses)
                    foreach (string path in new[] { pairs[miss].FirstPath, pairs[miss].SecondPath })
                        if (slots.TryAdd(path, paths.Count))
                            paths.Add(path);
                var pixels = new float[paths.Count][];
                System.Threading.Tasks.Parallel.For(0, paths.Count,
                    k => pixels[k] = processor.ProcessImage(paths[k], resizedHeight, resizedWidth));

                var firstFrames = new List<float[]>(misses.Count);
                var secondFrames = new List<float[]>(misses.Count);
                foreach (int miss in misses)
                {
                    firstFrames.Add(pixels[slots[pairs[miss].FirstPath]]);
                    secondFrames.Add(pixels[slots[pairs[miss].SecondPath]]);
                }
                Tensor[] embeddings = encoder.EncodeVideoPairs(firstFrames, secondFrames, resizedHeight, resizedWidth);
                int mergedH = resizedHeight / processor.PatchSize / processor.MergeSize;
                int mergedW = resizedWidth / processor.PatchSize / processor.MergeSize;
                var encoded = new EncodedMedia[embeddings.Length];
                for (int m = 0; m < embeddings.Length; m++)
                    encoded[m] = new EncodedMedia(embeddings[m], mergedH, mergedW);
                return encoded;
            });
        }
    }
}
