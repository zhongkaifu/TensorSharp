// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Mistral 5's prompt expansion over the injector's shared machinery (<see cref="IMultimodalPromptContext"/>). The one <c>[IMG]</c> that the
    /// template writes for an image (<see cref="ChatTemplate.RenderMistral5(List{ChatMessage}, List{ToolFunction}, string)"/>) becomes a
    /// <c>[IMG]</c> for each merged token, an <c>[IMG_BREAK]</c> after each row of them but the last, and an <c>[IMG_END]</c>, as mistral_common
    /// lays an image out. The tower's rows go over the first two, its own break row over the <c>[IMG_BREAK]</c>s
    /// (<see cref="PixtralVisionTower.Rows"/>); <c>[IMG_END]</c> is a token of the text model's, and the image's span covers it.
    /// </summary>
    internal static class NemoChonkMultimodalPrompt
    {
        internal const string Break = "[IMG_BREAK]", End = "[IMG_END]";

        /// <summary>The blocks of a prompt that hold images: user turns and tool results.</summary>
        private static readonly (string Open, string Close)[] s_blocks = { ("[INST]", "[/INST]"), ("[TOOL_RESULTS]", "[/TOOL_RESULTS]") };

        /// <summary>Expand the images of <paramref name="history"/> in its rendered prompt, <paramref name="inputTokens"/>. Images without a
        /// tower are refused rather than answered unseen.</summary>
        internal static List<int> Expand(IMultimodalPromptContext context, ModelBase model, PixtralVisionTower tower, List<ChatMessage> history,
            List<int> inputTokens)
        {
            if (MediaPrompt.GetImagePathsInPromptOrder(history).Count == 0) return inputTokens;
            List<string> images = ChatTemplate.Mistral5Images(history);
            if (images.Count == 0) return inputTokens;
            if (tower == null)
                throw new InvalidOperationException("Mistral 5 image input requires a loaded vision projector (--mmproj); no vision encoder is active.");
            ITokenizer tokenizer = model.Tokenizer;
            int image = Token(tokenizer, ChatTemplate.Mistral5Image), lineBreak = Token(tokenizer, Break), end = Token(tokenizer, End);

            List<int> places = PlacesInBlocks(tokenizer, inputTokens, image);
            if (places.Count != images.Count)
            {
                // A prompt that another template laid out (--chat-template-file): the images take its first places.
                places = Enumerable.Range(0, inputTokens.Count).Where(i => inputTokens[i] == image).ToList();
                if (places.Count < images.Count)
                    throw new InvalidOperationException($"Mistral 5: the prompt has {places.Count} {ChatTemplate.Mistral5Image} tokens for {images.Count} images.");
            }

            var expanded = new List<int>(inputTokens.Count + 256);
            int copied = 0;
            tower.BeginMediaPreparation();
            try
            {
                for (int i = 0; i < images.Count; i++)
                {
                    IMediaEmbedding rows = Embedding(context, model, tower, images[i]);
                    expanded.AddRange(inputTokens.GetRange(copied, places[i] - copied));
                    copied = places[i] + 1;
                    int start = expanded.Count;
                    for (int y = 0; y < rows.GridHeight; y++)
                    {
                        if (y > 0) expanded.Add(lineBreak);
                        expanded.AddRange(Enumerable.Repeat(image, rows.GridWidth));
                    }
                    if (expanded.Count - start != rows.TokenCount)
                        throw new InvalidOperationException($"Mistral 5: {rows.TokenCount} image rows for {expanded.Count - start} tokens.");
                    expanded.Add(end);
                    context.AddVisionSpan(rows, start, start, expanded.Count);
                }
            }
            finally
            {
                tower.EndMediaPreparation();
            }
            expanded.AddRange(inputTokens.GetRange(copied, inputTokens.Count - copied));
            return expanded;
        }

        /// <summary>Where <paramref name="image"/> stands in the user turns and tool results of a prompt: the images that
        /// <see cref="ChatTemplate.Mistral5Images"/> lists. (A reply that goes back as its own tokens may hold the token too.)</summary>
        private static List<int> PlacesInBlocks(ITokenizer tokenizer, List<int> tokens, int image)
        {
            var closes = s_blocks.ToDictionary(b => Token(tokenizer, b.Open), b => Token(tokenizer, b.Close));
            var places = new List<int>();
            int close = -1;
            for (int i = 0; i < tokens.Count; i++)
            {
                if (close < 0) close = closes.GetValueOrDefault(tokens[i], -1);
                else if (tokens[i] == close) close = -1;
                else if (tokens[i] == image) places.Add(i);
            }
            return places;
        }

        private static int Token(ITokenizer tokenizer, string token)
            => tokenizer.LookupToken(token) is >= 0 and int id ? id : throw new NotSupportedException($"Mistral 5: the tokenizer has no {token} token.");

        /// <summary>An image's rows: decoded and resized off the model's GPU lock (host work), encoded under it with the lock yielded between
        /// the tower's programs.</summary>
        private static IMediaEmbedding Embedding(IMultimodalPromptContext context, ModelBase model, PixtralVisionTower tower, string path)
            => context.GetOrCreateEmbedding(MediaCacheKind.Image, path, file =>
            {
                var (pixels, width, height) = model.RunOutsideGpuComputeLock(() => tower.ImageProcessor.ProcessImage(file));
                int unit = tower.ImageProcessor.Unit;
                return new EncodedMedia(tower.Encode(pixels, width, height, model.YieldGpuComputeLock), height / unit, width / unit);
            });
    }
}
