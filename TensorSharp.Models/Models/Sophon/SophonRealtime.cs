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
using TensorSharp.Models.Audio;
using TensorSharp.Models.Lfm3;
using TensorSharp.Runtime;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// What a Sophon-Realtime thinker has beside it (<see cref="ISophonThinker"/>), here its hearing: the ear of the companion files
    /// (<c>--mmproj ear/ear.safetensors</c>, or found beside the model) turns a clip into the thinker's input rows, and the prompt expansion
    /// puts them where the clip's <c>&lt;|audio|&gt;</c> stands - one row per 160 ms in place of the one token, with no markers around them,
    /// as the project's processor lays a prompt out. A checkpoint loaded without an ear is the text model it otherwise is, and refuses audio.
    /// </summary>
    public sealed partial class SophonRealtime : IDisposable
    {
        /// <summary>The placeholder of a clip, one token of Sophon-Realtime's vocabulary.</summary>
        internal const string AudioPlaceholder = ChatTemplate.SophonAudioPlaceholder;

        private readonly ModelBase _model;
        private readonly Func<IAllocator> _allocator;
        private readonly BackendType _backend;
        private readonly int _layerSplitDegree;
        private readonly Action<Action> _addWarmUp;
        private readonly string _checkpoint;
        private int _audioToken = -1;
        private int[][] _optionLetters;

        /// <param name="model">The thinker.</param>
        /// <param name="allocator">Its device: the one its last layers are on.</param>
        /// <param name="addWarmUp">Has a network's first run made when the host is ready for it (<c>ModelBase.AddMediaWarmUp</c>).</param>
        /// <param name="checkpoint">The checkpoint's own name, for messages.</param>
        internal SophonRealtime(ModelBase model, SophonRelease release, Func<IAllocator> allocator, BackendType backend, int layerSplitDegree,
            Action<Action> addWarmUp, string checkpoint)
        {
            _model = model ?? throw new ArgumentNullException(nameof(model));
            Release = release ?? throw new ArgumentNullException(nameof(release));
            _allocator = allocator;
            _backend = backend;
            _layerSplitDegree = layerSplitDegree;
            _addWarmUp = addWarmUp;
            _checkpoint = checkpoint;
        }

        /// <summary>The release the thinker belongs to.</summary>
        public SophonRelease Release { get; }

        /// <summary>The companion files the ear came from, or null.</summary>
        internal SophonCompanion Companion { get; private set; }

        /// <summary>The ear, or null (no companion loaded).</summary>
        public SophonEar Ear { get; private set; }

        private string Architecture => _model.Config.Architecture;

        /// <summary>Load the ear from <paramref name="mmProjPath"/> (<see cref="SophonCompanion"/>).</summary>
        public void LoadEar(string mmProjPath)
        {
            ArgumentException.ThrowIfNullOrEmpty(mmProjPath);
            string name = Path.GetFileName(mmProjPath);
            if (!SophonCompanion.IsCompanion(mmProjPath))
                throw new NotSupportedException(
                    $"'{name}' is not a projector {Architecture} reads: Sophon-Realtime takes its ear (ear/ear.safetensors of " +
                    $"{Release.Repository}, with {Release.BesideTheEar} beside it). Pass that file, or run without --mmproj.");
            int token = _model.Tokenizer.LookupToken(AudioPlaceholder);
            if (token < 0)
                throw new NotSupportedException(
                    $"'{name}' is Sophon-Realtime's ear, and this checkpoint ('{_checkpoint ?? Architecture}') has no " +
                    $"{AudioPlaceholder} token to put its rows at: it is not a Sophon-Realtime thinker.");
            Ear?.Dispose();
            Ear = null;
            SophonCompanion companion = SophonCompanion.Locate(mmProjPath);
            using (GgufFile file = companion.OpenEar())
            {
                SophonEar ear = SophonEar.Load(file, _allocator(), _backend);
                if (ear.OutputWidth != _model.Config.HiddenSize)
                {
                    int width = ear.OutputWidth;
                    ear.Dispose();
                    throw new NotSupportedException($"'{name}' feeds a thinker of width {width}; this one has {_model.Config.HiddenSize}.");
                }
                Ear = ear;
            }
            Companion = companion;
            _audioToken = token;
            SophonEar loaded = Ear;
            _addWarmUp(() => { if (ReferenceEquals(Ear, loaded)) loaded.WarmUp(); });
            Console.WriteLine($"{Architecture}: Sophon-Realtime's ear from '{name}': {Ear.LayerCount} layers of {Ear.Width}, one row per 160 ms");
        }

        /// <summary>An audio file's rows [rows, hidden] (16 kHz mono features computed off the GPU lock, which a clip past
        /// 8 s also yields between its blocks).</summary>
        internal Tensor EncodeAudioFile(string path)
        {
            SophonEar ear = Ear ?? throw new NotSupportedException(Release.WithoutEar);
            (float[] features, int frames) = _model.RunOutsideGpuComputeLock(() =>
            {
                float[] samples = Lfm3AudioPreprocessor.LoadAudio(path);
                if (samples.Length == 0)
                    throw new InvalidDataException($"audio: '{Path.GetFileName(path)}' holds no samples");
                float[] f = SophonEar.Features(samples, out int n);
                return (f, n);
            });
            return ear.ToTensor(ear.EncodeFeatures(features, frames, _model.YieldGpuComputeLock));
        }

        /// <summary>Whether a conversation has a clip to hear.</summary>
        internal static bool HasClips(List<ChatMessage> history) => history != null && history.Exists(message => message?.AudioPaths is { Count: > 0 });

        /// <summary>The prompt with each clip's rows in place of its token (<see cref="IMultimodalPromptExpander"/>).</summary>
        internal List<int> Expand(IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
        {
            List<int> prompt = Expand(context, history, inputTokens, out List<IMediaEmbedding> clips);
            AddClips(context, prompt, clips);
            return prompt;
        }

        /// <summary>The prompt with room for each clip's rows in place of its token, and those rows, in its order. Once nothing moves the
        /// tokens any more they are given their places (<see cref="AddClips"/>).</summary>
        internal List<int> Expand(IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens, out List<IMediaEmbedding> clips)
        {
            clips = new List<IMediaEmbedding>();
            var paths = new List<string>();
            if (history != null)
                foreach (ChatMessage message in history)
                    if (message?.AudioPaths != null)
                        paths.AddRange(message.AudioPaths);
            if (paths.Count == 0) return inputTokens;
            if (Ear == null) throw new NotSupportedException(Release.WithoutEar);

            int placeholders = 0;
            foreach (int t in inputTokens)
                if (t == _audioToken) placeholders++;
            if (placeholders != paths.Count)
                throw new InvalidOperationException(
                    $"{Architecture}: the prompt renders {placeholders} {AudioPlaceholder} placeholder(s) for {paths.Count} audio " +
                    "attachment(s); the rendered prompt and the message attachments disagree.");
            var output = new List<int>(inputTokens.Count + 512);
            foreach (int t in inputTokens)
            {
                if (t != _audioToken)
                {
                    output.Add(t);
                    continue;
                }
                string path = paths[clips.Count];
                // Hashed off the GPU lock; the lookup under it finds the memoized id.
                _model.RunOutsideGpuComputeLock(() => MediaContentId.OfFile(path));
                IMediaEmbedding rows = context.GetOrCreateEmbedding(MediaCacheKind.Audio, path,
                    fullPath => new EncodedMedia(EncodeAudioFile(fullPath)));
                clips.Add(rows);
                for (int r = 0; r < rows.TokenCount; r++) output.Add(_audioToken);
            }
            return output;
        }

        /// <summary>The clips' rows go where <see cref="Expand"/> made room for them in the prompt.</summary>
        internal void AddClips(IMultimodalPromptContext context, List<int> prompt, List<IMediaEmbedding> clips)
        {
            int at = 0;
            foreach (IMediaEmbedding rows in clips)
            {
                at = prompt.IndexOf(_audioToken, at);
                context.AddAudioSpan(rows, at, at, at + rows.TokenCount);
                at += rows.TokenCount;
            }
        }

        // ================================================================ a live conversation's turns

        /// <summary>The question whether the user has finished speaking (<see cref="SophonTurns"/>).</summary>
        internal SpokenTurnQuestion AskAboutTurn(string language, string lastReply)
            => SophonTurns.Question(Release.TurnQuestionLanguage ?? SophonCodes.LanguageCode(language), lastReply, OptionLetters);

        internal SpokenTurnQuestion AskWithinConversation() => Release.Turns.AsksWithReply ? SophonTurns.QuestionWithin(OptionLetters) : null;

        private int[][] OptionLetters => _optionLetters ??= SpokenTurnQuestion.LetterTokens(_model.Tokenizer);

        public void Dispose()
        {
            DisposeSpeech();
            Ear?.Dispose();
            Ear = null;
        }
    }
}
