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
using TensorSharp.Models.Backends;
using TensorSharp.Models.Sophon;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models
{
    /// <summary>
    /// Sophon-Realtime's speech: the talker, its code predictor, the codec and the voices of the companion files
    /// (<see cref="SophonCompanion"/>) speak a text while it is written (<see cref="SophonSpeaker"/>), a chat reply's or one given
    /// whole. They run on the thinker's devices, under its GPU lock. The ear alone leaves the model listening and writing.
    /// </summary>
    public partial class Qwen3Model : ISpeechOutputModel, ISpeechSynthesisModel, ISpeechOutputLoader
    {
        /// <summary>The project's voice, which a request that names none speaks with.</summary>
        private const string DefaultVoice = "chelsie";

        private SophonSpeaker _speaker;
        private GgufFile _talkerFile;
        private string[] _voiceNames = Array.Empty<string>();
        private readonly Dictionary<string, float[]> _voiceVectors = new(StringComparer.OrdinalIgnoreCase);
        private string _speechUnavailable;

        // ================================================================ loading

        /// <summary>Load the talker, its codec and the voices that lie beside the ear <paramref name="mmprojPath"/>. Where one of
        /// them is missing the model stays without speech, and says which.</summary>
        public void LoadSpeechOutput(string mmprojPath)
        {
            if (Companion == null) return;
            DisposeSpeech();
            if (Companion.MissingForSpeech is { } missing)
            {
                SpeechIsOff($"beside {Companion.EarPath} there is no {missing}");
                return;
            }
            if (BackendSession.TensorParallelGroup != null || LayerSplitDegree > 1)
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
                GgufFile file = Kept(Companion.OpenTalker());
                int width = (int)file.GetUint32(SophonTalkerModel.ArchitectureId + ".embedding_length");
                foreach (string key in Companion.Voices.Keys)
                    if (Companion.ReadVoice(key, width) is { } vector) _voiceVectors[key] = vector;
                if (_voiceVectors.Count == 0)
                {
                    parts.Pop().Dispose();
                    SpeechIsOff($"none of the files beside {Companion.EarPath} is a voice");
                    return;
                }
                SophonTalkerModel talker = Kept(ConstructOnSession(BackendSession,
                    () => new SophonTalkerModel(Companion.TalkerPath, Companion.OpenTalker(), _backend, asQ8: true), GpuComputeLock));
                SophonTextRows text = Kept(SophonTextRows.Load(file, _allocator, _backend));
                // Rounding differences add up over a frame's codes, so the predictor keeps its precision.
                SophonCodePredictor predictor = Kept(SophonCodePredictor.Load(file, _allocator, _backend, asQ8: false));
                SophonCodecDecoder codec;
                using (GgufFile codecFile = Companion.OpenCodec())
                    codec = Kept(SophonCodecDecoder.Load(codecFile, _allocator, _backend, asF16: _backend != BackendType.Cpu));
                if (text.Width != talker.Config.HiddenSize)
                    throw new InvalidDataException($"Sophon-Realtime's talker is {talker.Config.HiddenSize} wide, its text rows {text.Width}");
                _speaker = new SophonSpeaker(talker, text, predictor, codec, Tokenizer, GpuComputeLock, () => ComputeGate);
                _talkerFile = file;
            }
            catch
            {
                while (parts.Count > 0) parts.Pop().Dispose();
                _voiceVectors.Clear();
                throw;
            }
            _speechUnavailable = null;
            _voiceNames = _voiceVectors.Keys.Select(VoiceName).Distinct(StringComparer.OrdinalIgnoreCase)
                .OrderBy(v => !v.Equals(DefaultVoice, StringComparison.OrdinalIgnoreCase)).ThenBy(v => v, StringComparer.OrdinalIgnoreCase).ToArray();
            SophonSpeaker speaker = _speaker;
            AddMediaWarmUp(() => { if (ReferenceEquals(_speaker, speaker)) speaker.WarmUp(language => VoiceVector(_voiceNames[0], language)); });
            Console.WriteLine($"{Config.Architecture}: Sophon-Realtime's talker and codec, voices {string.Join("/", _voiceNames)}, " +
                $"{SophonCodecDecoder.SampleRate} Hz, in {clock.Elapsed.TotalSeconds:F1} s");
        }

        private void SpeechIsOff(string reason)
        {
            _speechUnavailable = reason;
            Console.WriteLine($"{Config.Architecture}: speech output is off: {reason}");
        }

        private void DisposeSpeech()
        {
            if (_speaker == null) return;
            // Between two of the engine's steps, unless the caller (an unload) holds the lock already.
            GpuLockWaiters.EnterBetweenSteps(GpuComputeLock);
            try { _speaker.Dispose(); }
            finally { Monitor.Exit(GpuComputeLock); }
            _speaker = null;
            _talkerFile.Dispose();
            _talkerFile = null;
            _voiceVectors.Clear();
            _voiceNames = Array.Empty<string>();
        }

        /// <summary>The speaker (tests, a benchmark).</summary>
        internal SophonSpeaker Speaker => _speaker;

        // ================================================================ voices

        private static string VoiceName(string key) => key[..key.LastIndexOf('_')];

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

        // ================================================================ ISpeechOutputModel

        public bool HasSpeechOutput => _speaker != null;

        public string SpeechOutputUnavailableReason => _speaker != null ? null
            : $"{Config.Architecture}: this model has no speech output" + (_speechUnavailable != null ? $" ({_speechUnavailable})"
                : "; Sophon-Realtime speaks with its ear loaded (--mmproj ear/ear.safetensors) and talker/ and voices/ beside it") + ".";

        public IReadOnlyList<string> SpeechVoices => _voiceNames;

        public int SpeechSampleRate => SophonCodecDecoder.SampleRate;

        public bool IsSpeechVoice(string voice) => !string.IsNullOrWhiteSpace(voice)
            && (_voiceVectors.ContainsKey(voice.Trim()) || _voiceNames.Contains(voice.Trim(), StringComparer.OrdinalIgnoreCase));

        public SpeechReplyPath SpeechReplyPathFor(string language) => SpeechReplyPath.Streamed;

        public string SpeechLanguageOf(string text, string preferred) => Lfm3.Lfm3SpeechPrompt.SpeechLanguageOf(text, preferred);

        /// <summary>Sophon-Realtime's. (A Qwen3 that is not Sophon has no ear, and none.)</summary>
        public string SpokenReplySystemPrompt(string language) => Ear == null ? null : SophonPrompts.System(SophonCodes.LanguageCode(language));

        public string SpokenReplyToolsPrompt(string language) => Ear == null ? null : SophonPrompts.Tools(SophonCodes.LanguageCode(language));

        public string LanguageChangeNote(string language) => Ear == null ? null : SophonPrompts.LanguageChange(SophonCodes.LanguageCode(language));

        /// <summary>Speak a text while it is written. A language it is not in is taken as the text's own. A text that is to be spoken in
        /// a language the talker has not is refused; a conversation's reply in one is read as English.</summary>
        public ISpokenText SpeakText(SpeechReplyOptions options)
        {
            ArgumentNullException.ThrowIfNull(options);
            SophonSpeaker speaker = _speaker ?? throw new NotSupportedException(SpeechOutputUnavailableReason);
            if (options.Synthesis && SophonCodes.LanguageCode(options.Language) is { } language && !SophonCodes.Languages.ContainsKey(language))
                throw new ArgumentException($"language '{options.Language}' is not one this model speaks ({string.Join(", ", SophonCodes.Languages.Keys)}).");
            string voice = string.IsNullOrWhiteSpace(options.Voice) ? _voiceNames[0] : options.Voice.Trim();
            if (!IsSpeechVoice(voice))
                throw new ArgumentException($"voice '{voice}' is not one of this model's voices ({string.Join(", ", _voiceNames)}; case does not matter).");
            float temperature = options.Temperature ?? SophonCodes.DefaultTemperature;
            if (!(temperature >= 0f) || float.IsInfinity(temperature))
                throw new ArgumentOutOfRangeException(nameof(options), $"speech temperature {temperature}: it is 0 (the best code each time) or more.");
            return speaker.Speak(new SophonSpeaker.Style
            {
                Voice = language => VoiceVector(voice, language),
                Language = options.Language,
                Temperature = temperature,
                Seed = options.Seed is uint seed ? (int)(seed & int.MaxValue) : RandomNumberGenerator.GetInt32(int.MaxValue),
                MaxLeadSeconds = options.MaxLeadSeconds,
                MaxFrames = options.MaxFrames ?? int.MaxValue,
            });
        }

        string ISpeechOutputModel.SpeechReplyInstruction(SpeechReplyOptions options) => string.Empty;

        int ISpeechOutputModel.SpeechOpeningToken(SpeechReplyMode mode) => -1;

        List<int> ISpeechOutputModel.SpeechSynthesisPrompt(string text, string language, string voice) => throw NoDriver();

        SpeechReplyDriver ISpeechOutputModel.CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw NoDriver();

        private NotSupportedException NoDriver()
            => new(_speaker == null ? SpeechOutputUnavailableReason : $"{Config.Architecture} speaks a text beside its reply (SpeakText), not in the reply's own tokens.");

        // ================================================================ ISpeechSynthesisModel

        public string SpeechModelFamily => Config.Architecture;

        IReadOnlyList<string> ISpeechSynthesisModel.Voices => _voiceNames;

        public int OutputSampleRate => SpeechSampleRate;

        public bool SpeechSynthesisAvailable => _speaker != null;

        public string SpeechSynthesisUnavailableReason => SpeechOutputUnavailableReason;

        public bool SupportsSpeed => false;

        public bool SamplesSpeech => true;

        public DecodedAudio Synthesize(string text, SpeechSynthesisOptions options = null) => SynthesizeStream(text, options, null);

        /// <summary>Speak <paramref name="text"/> whole; <paramref name="onSamples"/> gets the samples as they are made.</summary>
        public DecodedAudio SynthesizeStream(string text, SpeechSynthesisOptions options, Action<float[]> onSamples, CancellationToken cancellationToken = default)
        {
            if (string.IsNullOrWhiteSpace(text)) throw new ArgumentException("speech synthesis needs text", nameof(text));
            options ??= new SpeechSynthesisOptions();
            if (!string.IsNullOrEmpty(options.Phonemes)) throw new NotSupportedException($"{Config.Architecture} speaks text, not phonemes.");
            if (options.Speed != 1f) throw new NotSupportedException($"{Config.Architecture} has no speaking-rate control: speed must be 1 (got {options.Speed}).");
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
            return new DecodedAudio { Channels = new[] { samples.ToArray() }, SampleRate = SpeechSampleRate };
        }
    }
}
