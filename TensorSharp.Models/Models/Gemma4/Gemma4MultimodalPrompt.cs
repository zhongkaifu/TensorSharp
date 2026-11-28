// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;

using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Gemma 4's prompt expansion over the injector's shared machinery (<see cref="IMultimodalPromptContext"/>): each
    /// <c>&lt;|image&gt;</c> / <c>&lt;|audio&gt;</c> becomes BOI / BOA + the encoder's soft-token rows + EOI / EOA. Shared by
    /// <see cref="Gemma4RuntimeModel"/> (image, video and audio) and <see cref="DiffusionGemmaModel"/> (the same gemma4v tower
    /// and media vocabulary, no audio tower).
    /// </summary>
    internal static class Gemma4MultimodalPrompt
    {
        /// <summary>Gemma 4's image, video and audio spans for a model holding these towers.</summary>
        internal static List<int> ProcessGemma4History(IMultimodalPromptContext context, ModelBase model,
            Gemma4VisionEncoder visionEncoder, Gemma4AudioEncoder audioEncoder,
            List<ChatMessage> history, List<int> inputTokens)
            => ProcessGemma4MediaHistory(context, model, visionEncoder, audioEncoder, history, inputTokens);

        /// <summary>
        /// The image half of <see cref="ProcessGemma4History"/> for a Gemma-4-family
        /// model that carries the same gemma4v tower and the same media vocabulary but
        /// no audio tower at all — DiffusionGemma, whose checkpoint has no
        /// <c>audio_config</c> and no audio weights upstream (the <c>&lt;|audio&gt;</c>
        /// ids it inherits have nothing behind them, and
        /// <see cref="Architecture.AudioInputSupport"/> refuses audio for it rather
        /// than letting a clip be silently dropped).
        ///
        /// <para>Deliberately the SAME expander, not a fork: the token layout
        /// (<c>&lt;|image&gt;</c> expanded to [BOI] + N soft rows + [EOI]), the
        /// <see cref="Gemma4ImageProcessor"/> preprocessing and the per-image soft-token
        /// count — which is the encoder's own output row count, never a constant — are
        /// identical. Only the audio branch differs, and it differs by being absent.</para>
        /// </summary>
        internal static List<int> ProcessGemma4VisionHistory(IMultimodalPromptContext context, ModelBase model,
            Gemma4VisionEncoder visionEncoder, List<ChatMessage> history, List<int> inputTokens)
            => ProcessGemma4MediaHistory(context, model, visionEncoder, audioEncoder: null, history, inputTokens);

        private static List<int> ProcessGemma4MediaHistory(
            IMultimodalPromptContext context,
            ModelBase model,
            Gemma4VisionEncoder visionEncoder,
            Gemma4AudioEncoder audioEncoder,
            List<ChatMessage> history,
            List<int> inputTokens)
        {
            int imageStartId = model.Tokenizer.LookupToken("<|image>");
            int imageEndId = model.Tokenizer.LookupToken("<image|>");
            if (imageStartId < 0) imageStartId = 255999;
            if (imageEndId < 0) imageEndId = 256000;

            int audioStartId = model.Tokenizer.LookupToken("<|audio>");
            int audioEndId = model.Tokenizer.LookupToken("<audio|>");

            // The gemma4uv unified embedder declares its own image_mean / image_std
            // (mean=0, std=1 -> [0,1]); the gemma4v SigLIP path keeps the
            // [-1,1] normalization.
            // gemma4v sizes exactly as the reference processor does (scale to the soft-token
            // budget, floor to a multiple of patch*pooling, bicubic stretch-to-fill) -- verified
            // against a numpy transcription of it. gemma4uv keeps the no-upscale + letterbox
            // sizing it was measured on; see the referenceSizing docs for why they differ.
            var imageProcessor = visionEncoder != null
                ? (visionEncoder.IsUnified
                    ? new Gemma4ImageProcessor(imageMean: visionEncoder.ImageMean,
                        imageStd: visionEncoder.ImageStd)
                    : new Gemma4ImageProcessor(referenceSizing: true))
                : null;
            var videoProcessor = visionEncoder != null
                ? new Gemma4ImageProcessor(minTokens: Gemma4ImageProcessor.VideoSoftTokens,
                    maxTokens: Gemma4ImageProcessor.VideoSoftTokens,
                    imageMean: visionEncoder.IsUnified ? visionEncoder.ImageMean : null,
                    imageStd: visionEncoder.IsUnified ? visionEncoder.ImageStd : null)
                : null;
            int searchFrom = 0;

            foreach (var message in history)
            {
                if (message.ImagePaths != null && visionEncoder != null)
                {
                    for (int imageIndex = 0; imageIndex < message.ImagePaths.Count; ++imageIndex)
                    {
                        string imagePath = message.ImagePaths[imageIndex];
                        bool videoFrame = message.IsVideo && (message.ImageTimestamps?.Count != message.ImagePaths.Count
                            || message.ImageTimestamps[imageIndex].HasValue);
                        IMediaEmbedding cached = GetOrCreateGemma4VisionEmbedding(context, visionEncoder,
                            videoFrame ? videoProcessor : imageProcessor, imagePath, videoFrame);
                        int tokenPosition = MediaPrompt.FindTokenPosition(inputTokens, imageStartId, searchFrom);

                        if (tokenPosition >= 0)
                        {
                            inputTokens = MediaPrompt.ExpandSingleTokenPlaceholder(inputTokens, tokenPosition, imageStartId, cached.TokenCount, imageEndId);
                            context.AddVisionSpan(
                                cached,
                                tokenPosition + 1,
                                tokenPosition,
                                tokenPosition + cached.TokenCount + 2);
                            searchFrom = tokenPosition + cached.TokenCount + 2;
                        }
                    }
                }

                if (message.AudioPaths != null && audioEncoder != null && audioStartId >= 0 && audioEndId >= 0)
                {
                    foreach (var audioPath in message.AudioPaths)
                    {
                        IMediaEmbedding cached = GetOrCreateGemma4AudioEmbedding(context, audioEncoder, audioPath);
                        int tokenPosition = MediaPrompt.FindTokenPosition(inputTokens, audioStartId, searchFrom);

                        if (tokenPosition >= 0)
                        {
                            inputTokens = MediaPrompt.ExpandSingleTokenPlaceholder(inputTokens, tokenPosition, audioStartId, cached.TokenCount, audioEndId);
                            context.AddAudioSpan(
                                cached,
                                tokenPosition + 1,
                                tokenPosition,
                                tokenPosition + cached.TokenCount + 2);
                            searchFrom = tokenPosition + cached.TokenCount + 2;
                        }
                    }
                }
            }

            return inputTokens;
        }

        private static IMediaEmbedding GetOrCreateGemma4VisionEmbedding(
            IMultimodalPromptContext context,
            Gemma4VisionEncoder encoder,
            Gemma4ImageProcessor processor,
            string imagePath, bool videoFrame)
        {
            return context.GetOrCreateEmbedding(videoFrame ? MediaCacheKind.VideoFrame : MediaCacheKind.Image, imagePath, fullPath =>
            {
                var (pixels, imageWidth, imageHeight) = processor.ProcessImage(fullPath);
                Tensor embeddings = encoder.Encode(pixels, imageWidth, imageHeight);
                return new EncodedMedia(embeddings);
            });
        }

        private static IMediaEmbedding GetOrCreateGemma4AudioEmbedding(
            IMultimodalPromptContext context, Gemma4AudioEncoder audioEncoder, string audioPath)
        {
            return context.GetOrCreateEmbedding(MediaCacheKind.Audio, audioPath, fullPath =>
            {
                float[] samples = Gemma4AudioPreprocessor.DecodeAudioFile(fullPath);

                // Gemma 4 "unified" models (projector_type "gemma4ua", e.g.
                // gemma-4-12b) are encoder-free: the raw waveform is chunked into
                // 640-sample frames and projected directly, with no mel
                // spectrogram or conformer encoder.
                if (audioEncoder.IsEncoderFree)
                {
                    Tensor rawEmbeddings = audioEncoder.EncodeRawWaveform(samples);
                    return new EncodedMedia(rawEmbeddings);
                }

                if (samples.Length % 128 != 0)
                {
                    int padded = samples.Length + (128 - samples.Length % 128);
                    Array.Resize(ref samples, padded);
                }

                var (melData, numFrames) = Gemma4AudioPreprocessor.ComputeMelSpectrogram(samples);
                if (melData == null || numFrames == 0)
                    throw new InvalidOperationException($"Audio file '{fullPath}' did not produce a valid mel spectrogram.");

                Tensor embeddings = audioEncoder.Encode(melData, numFrames);
                return new EncodedMedia(embeddings);
            });
        }
    }
}
