// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Numerics.Tensors;

namespace TensorSharp.Server.Realtime
{
    /// <summary>What a frame of the user's audio is to <see cref="SpeechDetector"/>.</summary>
    internal enum SpeechFrame
    {
        /// <summary>No one speaks.</summary>
        Quiet,
        /// <summary>The user has begun to speak (some frames ago: a click does not count).</summary>
        Began,
        /// <summary>The user goes on speaking.</summary>
        Speech,
        /// <summary>The user is silent within their turn.</summary>
        Silence,
        /// <summary>The user speaks again after a silence.</summary>
        Resumed,
    }

    /// <summary>
    /// Tells speech from silence in the user's audio by the loudness of its 20 ms frames against the room's noise, which it
    /// follows while no one speaks: Sophon-Realtime's own rule, whose pauses its turn question was tuned on. It says when speech
    /// begins and how long the silence after it lasts; when the turn is over is the caller's to say (<see cref="EndTurn"/>).
    /// </summary>
    internal sealed class SpeechDetector
    {
        /// <summary>The rate of the audio it takes, and a frame's samples.</summary>
        public const int SampleRate = 16000, FrameSamples = SampleRate / 50;

        private const double FrameSeconds = 0.02, Quietest = 0.012, OverNoise = 3.5, LoudestNoise = 0.05;

        private double _noise = 0.003;
        private int _speech, _silence, _sound;     // frames

        /// <summary>How loud speech must be: 0.5 is the rule as it was tuned, 0 takes a quarter of that level, 1 four times it.</summary>
        public double Threshold { get; set; } = 0.5;

        /// <summary>How long a sound must last to be known for speech: a click is none.</summary>
        public double Beginning { get; set; } = 0.1;

        /// <summary>How long a pause within that sound may be: speech that has to last longer than a syllable has some (before a t or a k).</summary>
        public double Gap { get; set; }

        /// <summary>A turn is open: speech has begun and <see cref="EndTurn"/> has not been called.</summary>
        public bool InTurn { get; private set; }

        /// <summary>Speech in the turn so far, its pauses left out; before it, the sound that may become one.</summary>
        public double SpeechSeconds => _speech * FrameSeconds;

        /// <summary>The silence the turn is in now (0 while the user speaks).</summary>
        public double SilenceSeconds => InTurn ? _silence * FrameSeconds : 0;

        /// <summary>How long ago the turn's first sound was when it was known for speech; before the turn, how long ago that of the sound is which may become one.</summary>
        public double SoundSeconds => _sound * FrameSeconds;

        public SpeechFrame Next(ReadOnlySpan<float> frame)
        {
            if (frame.Length != FrameSamples) throw new ArgumentException($"a frame is {FrameSamples} samples", nameof(frame));
            double loudness = Math.Sqrt(TensorPrimitives.SumOfSquares(frame) / FrameSamples);
            bool loud = loudness > Math.Max(Quietest, OverNoise * _noise) * Math.Pow(4, 2 * Threshold - 1);
            if (!InTurn)
            {
                if (!loud)
                {
                    if (_speech > 0 && ++_silence * FrameSeconds < Gap + 1e-9)
                    {
                        _sound++;
                        return SpeechFrame.Quiet;
                    }
                    _speech = _silence = _sound = 0;
                    _noise = 0.98 * _noise + 0.02 * Math.Min(loudness, LoudestNoise);
                    return SpeechFrame.Quiet;
                }
                _silence = 0;
                _sound++;
                if (++_speech * FrameSeconds < Beginning - 1e-9) return SpeechFrame.Quiet;
                InTurn = true;
                return SpeechFrame.Began;
            }
            if (!loud)
            {
                _silence++;
                return SpeechFrame.Silence;
            }
            _speech++;
            bool resumed = _silence > 0;
            _silence = 0;
            return resumed ? SpeechFrame.Resumed : SpeechFrame.Speech;
        }

        /// <summary>The turn is over: the next speech begins another.</summary>
        public void EndTurn()
        {
            InTurn = false;
            _speech = _silence = _sound = 0;
        }
    }
}
