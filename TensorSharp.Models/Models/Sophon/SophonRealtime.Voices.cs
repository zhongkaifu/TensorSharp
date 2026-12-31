// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;

using TensorSharp.Models.Video;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models.Sophon
{
    /// <summary>Voices made from recordings: the talker's file has an encoder for them (<see cref="SophonVoiceEncoder"/>), and a vector it makes
    /// stands where the vector of one of the model's own voices would.</summary>
    public sealed partial class SophonRealtime
    {
        /// <summary>The project takes 3 to 12 seconds of clean speech, and at most the first 12 of a recording.</summary>
        internal const double LeastSampleSeconds = 3, MostSampleSeconds = 12;

        /// <summary>Below this the recording holds a room, not a speaker: a voice made from it is nobody's.</summary>
        internal const double QuietestSampleLevel = -55;

        /// <summary>How loud a recording is made before its voice is taken, as loud as the model's own voice speaks. The vector tells the loudness too: a
        /// voice from a recording at -45 dB speaks at -45 dB, and less like its speaker.</summary>
        internal const double SampleLevel = -20;

        // Replaced as a whole: replies look voices up on other threads.
        private IReadOnlyDictionary<string, float[]> _clonedVoices = new Dictionary<string, float[]>();

        public bool ClonesVoices => _speaker != null && _talkerFile is { } talker && SophonVoiceEncoder.IsIn(talker);

        public string VoiceCloningUnavailableReason => ClonesVoices ? null
            : _speaker == null ? SpeechOutputUnavailableReason : $"{Architecture}: the talker's file has no encoder for voices.";

        /// <summary>The encoder is that of Qwen3-TTS 1.7B, the same in both releases: each speaks with the voices made by the other.</summary>
        internal const string VoiceFormat = "qwen3-tts-1.7b";

        /// <summary>The voice in a recording. The encoder is loaded for it and freed again: a voice is made once.</summary>
        public float[] VoiceOf(DecodedAudio speech)
        {
            ArgumentNullException.ThrowIfNull(speech);
            if (!ClonesVoices) throw new NotSupportedException(VoiceCloningUnavailableReason);
            float[] samples;
            // Cut before it is resampled, so that an hour costs no more than what is used of it; the resampler looks ahead into the second beyond.
            try { samples = Lfm3AudioPreprocessor.ToMono(speech.First(MostSampleSeconds + 1), SophonVoiceEncoder.SampleRate); }
            catch (InvalidDataException ex) { throw new ArgumentException($"The recording is damaged: {ex.Message}.", ex); }
            double seconds = (double)samples.Length / SophonVoiceEncoder.SampleRate;
            if (seconds < LeastSampleSeconds)
                throw new ArgumentException($"A voice is made from {LeastSampleSeconds} to {MostSampleSeconds} seconds of speech; the recording has {seconds:F1}.");
            samples = samples.AsSpan(0, Math.Min(samples.Length, (int)(MostSampleSeconds * SophonVoiceEncoder.SampleRate))).ToArray();
            double level = SpeechLevel(samples);
            if (level < QuietestSampleLevel)
                throw new ArgumentException($"The recording is too quiet to make a voice from ({(double.IsFinite(level) ? $"{level:F0} dB" : "silence")}).");
            float gain = (float)Math.Pow(10, (SampleLevel - level) / 20);
            for (int i = 0; i < samples.Length; i++) samples[i] *= gain;
            GpuLockWaiters.EnterBetweenSteps(_model.GpuComputeLock);
            try
            {
                using SophonVoiceEncoder encoder = SophonVoiceEncoder.Load(_talkerFile, _allocator(), _backend);
                float[] voice = encoder.Encode(samples);
                return voice.All(float.IsFinite) ? voice : throw new InvalidOperationException($"{Architecture}: the recording gave no voice.");
            }
            finally
            {
                Monitor.Exit(_model.GpuComputeLock);
            }
        }

        /// <summary>How loud the speech in a recording is, in dB of full scale: the power of its 20 ms pieces that are within 25 dB of the loudest
        /// twentieth, so its pauses do not count.</summary>
        internal static double SpeechLevel(ReadOnlySpan<float> samples)
        {
            const int Piece = SophonVoiceEncoder.SampleRate / 50;
            var power = new double[samples.Length / Piece];
            for (int p = 0; p < power.Length; p++)
            {
                double sum = 0;
                foreach (float v in samples.Slice(p * Piece, Piece)) sum += (double)v * v;
                power[p] = sum / Piece;
            }
            if (power.Length == 0) return double.NegativeInfinity;
            double loud = power.Order().ElementAt((int)(0.95 * (power.Length - 1)));
            return 10 * Math.Log10(power.Where(p => p >= loud * Math.Pow(10, -2.5)).DefaultIfEmpty(0).Average());
        }

        public void SetClonedVoices(IReadOnlyDictionary<string, float[]> voices)
        {
            ArgumentNullException.ThrowIfNull(voices);
            _clonedVoices = !ClonesVoices ? new Dictionary<string, float[]>() : voices
                .Where(v => !IsOwnVoice(v.Key) && v.Value?.Length == _speaker.VoiceWidth && v.Value.All(float.IsFinite))
                .ToDictionary(v => v.Key, v => v.Value, StringComparer.OrdinalIgnoreCase);
        }
    }
}
