// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;

using TensorSharp.Models.Architecture;
using TensorSharp.Models.Lfm3;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Sophon-Realtime's hearing: the ear of its companion files (<c>--mmproj ear/ear.safetensors</c>, or found beside the
    /// model) turns a clip into the thinker's input rows, and the prompt expansion puts them where the clip's
    /// <c>&lt;|audio|&gt;</c> stands - one row per 160 ms in place of the one token, with no markers around them, as the
    /// project's processor lays a prompt out. A Qwen3 checkpoint loaded without an ear is a text model and refuses audio.
    /// </summary>
    public partial class Qwen3Model : IAudioCapableModel, IAudioEncoderLoader, IMultimodalPromptExpander
    {
        /// <summary>The placeholder of a clip, one token of Sophon-Realtime's vocabulary.</summary>
        internal const string AudioPlaceholder = ChatTemplate.SophonAudioPlaceholder;

        private int _audioToken = -1;

        /// <summary>The companion files the ear came from, or null.</summary>
        internal SophonCompanion Companion { get; private set; }

        /// <summary>The ear, or null (no companion loaded).</summary>
        public SophonEar Ear { get; private set; }

        /// <summary>Whether an ear is loaded (<see cref="AudioInputSupport"/> refuses audio otherwise).</summary>
        public bool IsAudioEncoderLoaded => Ear != null;

        bool IAudioEncoderLoader.ReadsProjector(string mmProjPath) => true;

        /// <summary>Load the ear from <paramref name="mmProjPath"/> (<see cref="SophonCompanion"/>).</summary>
        public void LoadAudioEncoder(string mmProjPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            string name = Path.GetFileName(mmProjPath);
            if (!SophonCompanion.IsCompanion(mmProjPath))
                throw new NotSupportedException(
                    $"'{name}' is not a projector {Config.Architecture} reads: Sophon-Realtime takes its ear (ear/ear.safetensors of " +
                    "adventists-ai/Sophon-Realtime-4B-Flash-MLX, with the talker and the voices beside it), and other Qwen3 models " +
                    "are text only. Pass that file, or run without --mmproj.");
            int token = Tokenizer.LookupToken(AudioPlaceholder);
            if (token < 0)
                throw new NotSupportedException(
                    $"'{name}' is Sophon-Realtime's ear, and this checkpoint ('{_gguf.GetString("general.name") ?? Config.Architecture}') has no " +
                    $"{AudioPlaceholder} token to put its rows at: it is not a Sophon-Realtime thinker.");
            Ear?.Dispose();
            Ear = null;
            SophonCompanion companion = SophonCompanion.Locate(mmProjPath);
            using (GgufFile file = companion.OpenEar())
            {
                SophonEar ear = SophonEar.Load(file, _allocator, _backend);
                if (ear.OutputWidth != Config.HiddenSize)
                {
                    int width = ear.OutputWidth;
                    ear.Dispose();
                    throw new NotSupportedException($"'{name}' feeds a thinker of width {width}; this one has {Config.HiddenSize}.");
                }
                Ear = ear;
            }
            Companion = companion;
            _audioToken = token;
            SophonEar loaded = Ear;
            AddMediaWarmUp(() => { if (ReferenceEquals(Ear, loaded)) loaded.WarmUp(); });
            Console.WriteLine($"{Config.Architecture}: Sophon-Realtime's ear from '{name}': {Ear.LayerCount} layers of {Ear.Width}, " +
                "one row per 160 ms");
        }

        public void SetAudioEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        /// <summary>An audio file's rows [rows, hidden] (16 kHz mono features computed off the GPU lock, which a clip past
        /// 30 s also yields between its pieces).</summary>
        internal Tensor EncodeAudioFile(string path)
        {
            SophonEar ear = Ear ?? throw new NotSupportedException(AudioInputSupport.Qwen3Message);
            (float[] features, int frames) = RunOutsideGpuComputeLock(() =>
            {
                float[] samples = Lfm3AudioPreprocessor.LoadAudio(path);
                if (samples.Length == 0)
                    throw new InvalidDataException($"audio: '{Path.GetFileName(path)}' holds no samples");
                float[] f = SophonEar.Features(samples, out int n);
                return (f, n);
            });
            return ear.ToTensor(ear.EncodeFeatures(features, frames, YieldGpuComputeLock));
        }

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
        {
            var clips = new List<string>();
            if (history != null)
                foreach (ChatMessage message in history)
                    if (message?.AudioPaths != null)
                        clips.AddRange(message.AudioPaths);
            if (clips.Count == 0) return inputTokens;
            if (Ear == null) throw new NotSupportedException(AudioInputSupport.Qwen3Message);

            int placeholders = 0;
            foreach (int t in inputTokens)
                if (t == _audioToken) placeholders++;
            if (placeholders != clips.Count)
                throw new InvalidOperationException(
                    $"{Config.Architecture}: the prompt renders {placeholders} {AudioPlaceholder} placeholder(s) for {clips.Count} audio " +
                    "attachment(s); the rendered prompt and the message attachments disagree.");
            var output = new List<int>(inputTokens.Count + 512);
            int next = 0;
            foreach (int t in inputTokens)
            {
                if (t != _audioToken)
                {
                    output.Add(t);
                    continue;
                }
                string path = clips[next++];
                // Hashed off the GPU lock; the lookup under it finds the memoized id.
                RunOutsideGpuComputeLock(() => MediaContentId.OfFile(path));
                IMediaEmbedding rows = context.GetOrCreateEmbedding(MediaCacheKind.Audio, path,
                    fullPath => new EncodedMedia(EncodeAudioFile(fullPath)));
                int insert = output.Count;
                for (int r = 0; r < rows.TokenCount; r++) output.Add(_audioToken);
                context.AddAudioSpan(rows, insert, insert, output.Count);
            }
            return output;
        }

        private void DisposeEar()
        {
            Ear?.Dispose();
            Ear = null;
        }
    }
}
