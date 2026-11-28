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
    /// Nemotron-H's prompt expansion over the injector's shared machinery (<see cref="IMultimodalPromptContext"/>): each
    /// <c>&lt;image&gt;</c> becomes <c>&lt;img&gt;</c> + the image's rows + <c>&lt;/img&gt;</c> and each
    /// <c>&lt;so_embedding&gt;</c> becomes <c>&lt;so_start&gt;</c> + the clip's rows + <c>&lt;so_end&gt;</c>.
    /// </summary>
    internal static class NemotronMultimodalPrompt
    {
        internal static List<int> ProcessNemotronHistory(IMultimodalPromptContext context, NemotronRuntimeModel model,
            List<ChatMessage> history, List<int> inputTokens)
        {
            if (!history.Exists(message => message.ImagePaths?.Count > 0 || message.AudioPaths?.Count > 0))
                return inputTokens;
            // Audio without a loaded tower is a refusal, not a warning: a request
            // that carried on would hand the model an unfilled <so_embedding>
            // placeholder - a silent downgrade the request-level gates (OpenAI /
            // Responses parsers, Web UI, CLI) already refuse through
            // AudioInputSupport; this is the last line for callers that bypass them.
            if (model.AudioEncoder == null && history.Exists(message => message?.AudioPaths is { Count: > 0 }))
                throw new NotSupportedException(NemotronRuntimeModel.AudioInputUnsupportedMessage);
            int imageTokenId = model.Tokenizer.LookupToken("<image>");
            int imageStartId = model.Tokenizer.LookupToken("<img>");
            int imageEndId = model.Tokenizer.LookupToken("</img>");
            if (imageTokenId < 0) imageTokenId = 18;
            if (imageStartId < 0) imageStartId = 19;
            if (imageEndId < 0) imageEndId = 20;
            int audioTokenId = model.Tokenizer.LookupToken("<so_embedding>");
            int audioStartId = model.Tokenizer.LookupToken("<so_start>");
            int audioEndId = model.Tokenizer.LookupToken("<so_end>");
            var placements = PlanNemotronMedia(history, inputTokens, imageTokenId, audioTokenId);
            int added = 0;
            foreach (var placement in placements)
            {
                if (placement.Audio && (audioStartId < 0 || audioEndId < 0))
                    throw new NotSupportedException("Nemotron audio requires the <so_start> and <so_end> sentinel tokens, which this tokenizer does not define.");
                if (!placement.Audio && model.VisionEncoder == null)
                    throw new NotSupportedException("Nemotron image input requires a vision projector.");
                IMediaEmbedding cached = placement.Audio
                    ? context.GetOrCreateEmbedding(MediaCacheKind.Audio, placement.Path, fullPath =>
                    {
                        float[] samples = NemotronAudioPreprocessor.DecodeAudioFile(fullPath);
                        var (mel, frames, validFrames) = NemotronAudioPreprocessor.ComputeParakeetMelSpectrogram(samples);
                        return new EncodedMedia(model.AudioEncoder.Encode(mel, frames, validFrames));
                    })
                    : GetOrCreateNemotronVisionEmbedding(context, model, placement.Path);
                int position = checked(placement.Position + added);
                inputTokens = MediaPrompt.ExpandSingleTokenPlaceholder(inputTokens, position,
                    placement.Audio ? audioStartId : imageStartId, cached.TokenCount,
                    placement.Audio ? audioEndId : imageEndId);
                if (placement.Audio)
                    for (int i = 0; i < cached.TokenCount; i++) inputTokens[position + 1 + i] = audioTokenId;
                if (placement.Audio)
                    context.AddAudioSpan(cached, position + 1, position, position + cached.TokenCount + 2);
                else
                    context.AddVisionSpan(cached, position + 1, position, position + cached.TokenCount + 2);
                added = checked(added + cached.TokenCount + 1);
            }
            return inputTokens;
        }

        // Plan against the original tokens before expanding either modality. A
        // manually placed audio marker may precede an image in the same turn.
        // Independent cursors retain per-modality attachment order; sorting the
        // positions makes every recorded insertion offset valid after expansion.
        internal static IReadOnlyList<(int Position, bool Audio, string Path)> PlanNemotronMedia(
            List<ChatMessage> history, List<int> tokens, int imageTokenId, int audioTokenId)
        {
            var result = new List<(int Position, bool Audio, string Path)>();
            int imageFrom = 0, audioFrom = 0;
            foreach (var message in history)
            {
                foreach (bool audio in new[] { false, true })
                {
                    var paths = audio ? message.AudioPaths : message.ImagePaths;
                    if (paths == null) continue;
                    foreach (string path in paths)
                    {
                        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("Nemotron media paths must not be empty.");
                        int marker = audio ? audioTokenId : imageTokenId;
                        int position = marker < 0 ? -1 : MediaPrompt.FindTokenPosition(tokens, marker, audio ? audioFrom : imageFrom);
                        if (position < 0) throw new InvalidOperationException("Nemotron media attachment has no matching prompt placeholder.");
                        result.Add((position, audio, path));
                        if (audio) audioFrom = position + 1; else imageFrom = position + 1;
                    }
                }
            }
            result.Sort((a, b) => a.Position.CompareTo(b.Position));
            return result;
        }

        private static IMediaEmbedding GetOrCreateNemotronVisionEmbedding(IMultimodalPromptContext context,
            NemotronRuntimeModel model, string imagePath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Image, imagePath, fullPath =>
            {
                var processor = model.ImageProcessor;
                var tiles = processor.ProcessImage(fullPath);
                if (tiles.Count == 0)
                    throw new InvalidOperationException($"Image '{fullPath}' produced zero vision tiles.");

                // Encode each tile and concatenate into a single [totalTokens, hidden] tensor
                // so a single PreparedEmbeddingSpan covers the whole image.
                var tileEmbeddings = new Tensor[tiles.Count];
                int totalTokens = 0;
                int hidden = 0;
                try
                {
                    for (int i = 0; i < tiles.Count; i++)
                    {
                        var tile = tiles[i];
                        tileEmbeddings[i] = model.VisionEncoder.Encode(tile.Pixels, tile.Width, tile.Height);
                        totalTokens += (int)tileEmbeddings[i].Sizes[0];
                        if (i == 0)
                            hidden = (int)tileEmbeddings[i].Sizes[1];
                    }

                    var concatenated = new Tensor(tileEmbeddings[0].Allocator, DType.Float32, totalTokens, hidden);
                    int offset = 0;
                    for (int i = 0; i < tileEmbeddings.Length; i++)
                    {
                        int rows = (int)tileEmbeddings[i].Sizes[0];
                        using var slice = concatenated.Narrow(0, offset, rows);
                        Ops.Copy(slice, tileEmbeddings[i]);
                        offset += rows;
                    }

                    return new EncodedMedia(concatenated);
                }
                finally
                {
                    foreach (var t in tileEmbeddings) t?.Dispose();
                }
            });
        }
    }
}
