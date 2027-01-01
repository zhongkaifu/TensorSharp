// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Threading;

using TensorSharp.Models.Audio;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// Sophon-Realtime's speech: the talker, its code predictor, the codec and the voices speak a text while it is written
    /// (<see cref="SophonSpeaker"/>), a chat reply's or one given whole. They run on the thinker's devices, under its GPU lock. The ear alone
    /// leaves the model listening and writing.
    /// </summary>
    public sealed partial class SophonRealtime
    {
        /// <summary>The project's voice, which a request that names none speaks with.</summary>
        private const string DefaultVoice = "chelsie";

        private SophonSpeaker _speaker;
        private GgufFile _talkerFile;
        private string[] _voiceNames = Array.Empty<string>();
        private readonly Dictionary<string, float[]> _voiceVectors = new(StringComparer.OrdinalIgnoreCase);
        private string _speechUnavailable;

        // ================================================================ loading

        /// <summary>Load the talker, its codec and the voices that lie beside the ear. Where one of them is missing the model stays without
        /// speech, and says which.</summary>
        public void LoadSpeech()
        {
            if (Companion == null) return;
            DisposeSpeech();
            if (Companion.MissingForSpeech(Release) is { } missing)
            {
                SpeechIsOff($"beside {Companion.EarPath} there is no {missing}");
                return;
            }
            if (_model.BackendSession.TensorParallelGroup != null || _layerSplitDegree > 1)
            {
                SpeechIsOff("the talker runs on one device: load the model without --tp and --layer-split");
                return;
            }
            var clock = Stopwatch.StartNew();
            var parts = new Stack<IDisposable>();
            try
            {
                T Kept<T>(T part) where T : IDisposable
                {
                    parts.Push(part);
                    return part;
                }
                IAllocator allocator = _allocator();
                GgufFile file = Kept(Companion.OpenTalker());
                int width = (int)file.GetUint32(SophonTalkerModel.ArchitectureId + ".embedding_length");
                if (Release.Voices.Count == 0)
                {
                    foreach (string key in Companion.Voices.Keys)
                        if (Companion.ReadVoice(key, width) is { } vector) _voiceVectors[key] = vector;
                    if (_voiceVectors.Count == 0)
                    {
                        parts.Pop().Dispose();
                        SpeechIsOff($"none of the files beside {Companion.EarPath} is a voice");
                        return;
                    }
                }
                ITokenizer tokenizer = Release.TalkerHasItsOwnVocabulary
                    ? BpeVocabularyFiles.Read(Companion.VocabularyPath, Companion.MergesPath) : _model.Tokenizer;
                SophonTalkerModel talker = Kept(ModelBase.ConstructOnSession(_model.BackendSession,
                    () => new SophonTalkerModel(Companion.TalkerPath, Companion.OpenTalker(), _backend, asQ8: true), _model.GpuComputeLock));
                SophonTextRows text = Kept(SophonTextRows.Load(file, allocator, _backend));
                // Rounding differences add up over a frame's codes, so the predictor keeps its precision.
                SophonCodePredictor predictor = Kept(SophonCodePredictor.Load(file, allocator, _backend, asQ8: false));
                SophonCodecDecoder codec;
                using (GgufFile codecFile = Companion.OpenCodec())
                    codec = Kept(SophonCodecDecoder.Load(codecFile, allocator, _backend, asF16: _backend != BackendType.Cpu));
                if (text.Width != talker.Config.HiddenSize)
                    throw new InvalidDataException($"Sophon-Realtime's talker is {talker.Config.HiddenSize} wide, its text rows {text.Width}");
                foreach ((string key, int code) in Release.Voices) predictor.AddFirst(code, _voiceVectors[key] = new float[width]);
                var made = new SophonSpeaker(talker, text, predictor, codec, tokenizer, _model.GpuComputeLock, () => _model.ComputeGate, Release.Segments);
                _voiceNames = _voiceVectors.Keys.Select(VoiceName).Distinct(StringComparer.OrdinalIgnoreCase)
                    .OrderBy(v => !v.Equals(DefaultVoice, StringComparison.OrdinalIgnoreCase)).ThenBy(v => v, StringComparer.OrdinalIgnoreCase).ToArray();
                _talkerFile = file;
                _speaker = made;   // last: who asks while the model loads has all of it or nothing
            }
            catch
            {
                while (parts.Count > 0) parts.Pop().Dispose();
                _voiceVectors.Clear();
                throw;
            }
            _speechUnavailable = null;
            SophonSpeaker speaker = _speaker;
            _addWarmUp(() => { if (ReferenceEquals(_speaker, speaker)) speaker.WarmUp(language => VoiceVector(_voiceNames[0], language)); });
            Console.WriteLine($"{Architecture}: Sophon-Realtime's talker and codec, voices {string.Join("/", _voiceNames)}, " +
                $"{SophonCodecDecoder.SampleRate} Hz, in {clock.Elapsed.TotalSeconds:F1} s");
        }

        private void SpeechIsOff(string reason)
        {
            _speechUnavailable = reason;
            Console.WriteLine($"{Architecture}: speech output is off: {reason}");
        }

        private void DisposeSpeech()
        {
            if (_speaker == null) return;
            // Between two of the engine's steps, unless the caller (an unload) holds the lock already.
            GpuLockWaiters.EnterBetweenSteps(_model.GpuComputeLock);
            try { _speaker.Dispose(); }
            finally { Monitor.Exit(_model.GpuComputeLock); }
            _speaker = null;
            _talkerFile.Dispose();
            _talkerFile = null;
            _voiceVectors.Clear();
            _voiceNames = Array.Empty<string>();
            _clonedVoices = new Dictionary<string, float[]>();
        }

        /// <summary>The speaker (tests, a benchmark).</summary>
        internal SophonSpeaker Speaker => _speaker;

        // ================================================================ voices

        /// <summary>A voice's name: its key without the language (<c>chelsie_zh</c>).</summary>
        private static string VoiceName(string key) => key.LastIndexOf('_') is > 0 and int at ? key[..at] : key;

        /// <summary><paramref name="voice"/>'s speaker vector for <paramref name="language"/>: the one made from speech in it, else
        /// another of the voice's.</summary>
        private float[] VoiceVector(string voice, string language)
        {
            foreach (string key in new[] { voice, $"{voice}_{language}", $"{VoiceOf(voice)}_{(language is "zh" or "ja" or "ko" ? "zh" : "en")}" })
                if (_voiceVectors.TryGetValue(key, out float[] vector)) return vector;
            string name = VoiceOf(voice);
            return _voiceVectors.First(v => VoiceName(v.Key).Equals(name, StringComparison.OrdinalIgnoreCase)).Value;
        }

        /// <summary>The voice's name, given by it or by one of its vectors' (<c>chelsie_zh</c>).</summary>
        private string VoiceOf(string voice) => _voiceVectors.ContainsKey(voice) ? VoiceName(voice) : voice;

        // ================================================================ speaking

        public bool HasSpeechOutput => _speaker != null;

        public string SpeechOutputUnavailableReason => _speaker != null ? null
            : $"{Architecture}: this model has no speech output" + (_speechUnavailable != null ? $" ({_speechUnavailable})"
                : $"; Sophon-Realtime speaks with its ear loaded (--mmproj ear/ear.safetensors) and {Release.BesideTheEar} beside it") + ".";

        /// <summary>The model's own voices, the default first, and those made from recordings.</summary>
        public IReadOnlyList<string> SpeechVoices
            => _clonedVoices is { Count: > 0 } cloned ? _voiceNames.Concat(cloned.Keys.OrderBy(v => v, StringComparer.OrdinalIgnoreCase)).ToArray() : _voiceNames;

        public bool IsSpeechVoice(string voice) => !string.IsNullOrWhiteSpace(voice) && (IsOwnVoice(voice.Trim()) || _clonedVoices.ContainsKey(voice.Trim()));

        private bool IsOwnVoice(string voice) => _voiceVectors.ContainsKey(voice) || _voiceNames.Contains(voice, StringComparer.OrdinalIgnoreCase);

        /// <summary>Speak a text while it is written. A language it is not in is taken as the text's own. A text that is to be spoken in
        /// a language the talker has not is refused; a conversation's reply in one is read as English.</summary>
        public ISpokenText SpeakText(SpeechReplyOptions options)
        {
            ArgumentNullException.ThrowIfNull(options);
            SophonSpeaker speaker = _speaker ?? throw new NotSupportedException(SpeechOutputUnavailableReason);
            if (options.Synthesis && SophonCodes.LanguageCode(options.Language) is { } language && !SophonCodes.Languages.ContainsKey(language))
                throw new ArgumentException($"language '{options.Language}' is not one this model speaks ({string.Join(", ", SophonCodes.Languages.Keys)}).");
            string voice = string.IsNullOrWhiteSpace(options.Voice) ? _voiceNames[0] : options.Voice.Trim();
            // (A voice that is taken away meanwhile speaks to the end of what it began.)
            float[] cloned = _clonedVoices.GetValueOrDefault(voice);
            if (cloned == null && !IsOwnVoice(voice))
                throw new ArgumentException($"voice '{voice}' is not one of this model's voices ({string.Join(", ", SpeechVoices)}; case does not matter).");
            float temperature = options.Temperature ?? SophonCodes.DefaultTemperature;
            if (!(temperature >= 0f) || float.IsInfinity(temperature))
                throw new ArgumentOutOfRangeException(nameof(options), $"speech temperature {temperature}: it is 0 (the best code each time) or more.");
            return speaker.Speak(new SophonSpeaker.Style
            {
                Voice = language => cloned ?? VoiceVector(voice, language),
                Language = options.Language,
                LikelyLanguage = options.LikelyLanguage,
                Temperature = temperature,
                Seed = options.Seed is uint seed ? (int)(seed & int.MaxValue) : RandomNumberGenerator.GetInt32(int.MaxValue),
                MaxLeadSeconds = options.MaxLeadSeconds,
                MaxFrames = options.MaxFrames ?? int.MaxValue,
            });
        }

        internal NotSupportedException NoDriver()
            => new(_speaker == null ? SpeechOutputUnavailableReason : $"{Architecture} speaks a text beside its reply (SpeakText), not in the reply's own tokens.");

        /// <summary>Speak <paramref name="text"/> whole; <paramref name="onSamples"/> gets the samples as they are made.</summary>
        public DecodedAudio Synthesize(string text, SpeechSynthesisOptions options, Action<float[]> onSamples = null, CancellationToken cancellationToken = default)
        {
            if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("speech synthesis needs text", nameof(text));
            options ??= new SpeechSynthesisOptions();
            if (!string.IsNullOrEmpty(options.Phonemes)) throw new NotSupportedException($"{Architecture} speaks text, not phonemes.");
            if (options.Speed != 1f) throw new NotSupportedException($"{Architecture} has no speaking-rate control: speed must be 1 (got {options.Speed}).");
            using ISpokenText speech = SpeakText(new SpeechReplyOptions
            {
                Voice = options.Voice, Language = options.Language, Seed = options.Seed, Temperature = options.Temperature, MaxFrames = options.MaxFrames,
                Synthesis = true,
            });
            speech.Append(text);
            speech.Complete();
            var samples = new List<float>();
            // A synchronous call by contract (the command line's): the speech is made on the speaker's thread.
            while (speech.Audio.WaitToReadAsync(cancellationToken).AsTask().GetAwaiter().GetResult())
            {
                while (speech.Audio.TryRead(out float[] chunk))
                {
                    samples.AddRange(chunk);
                    onSamples?.Invoke(chunk);
                }
            }
            return new DecodedAudio { Channels = new[] { samples.ToArray() }, SampleRate = SophonCodecDecoder.SampleRate };
        }
    }
}
