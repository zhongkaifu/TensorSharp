// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Buffers.Binary;
using TensorSharp.Models.Lfm3;

namespace TensorSharp.Server.Realtime
{
    /// <summary>How a live conversation's audio crosses the wire (always mono).</summary>
    internal enum RealtimeAudioEncoding
    {
        /// <summary>16-bit little-endian samples at 24 kHz.</summary>
        Pcm16,
        /// <summary>G.711 mu-law at 8 kHz (a telephone line's).</summary>
        MuLaw,
        /// <summary>G.711 A-law at 8 kHz.</summary>
        ALaw,
    }

    /// <summary>Samples to and from the bytes of a <see cref="RealtimeAudioEncoding"/>.</summary>
    internal static class RealtimeAudio
    {
        private static readonly short[] s_muLaw = new short[256], s_aLaw = new short[256];

        static RealtimeAudio()
        {
            for (int code = 0; code < 256; code++)
            {
                int u = ~code & 0xFF, magnitude = (((u & 0x0F) << 3) + 0x84 << ((u & 0x70) >> 4)) - 0x84;
                s_muLaw[code] = (short)((u & 0x80) != 0 ? -magnitude : magnitude);

                int a = code ^ 0x55, segment = (a & 0x70) >> 4;
                magnitude = ((a & 0x0F) << 4) + (segment == 0 ? 8 : 0x108);
                if (segment > 1) magnitude <<= segment - 1;
                s_aLaw[code] = (short)((a & 0x80) != 0 ? magnitude : -magnitude);
            }
        }

        public static int SampleRate(this RealtimeAudioEncoding encoding) => encoding == RealtimeAudioEncoding.Pcm16 ? 24000 : 8000;

        public static float[] Decode(RealtimeAudioEncoding encoding, ReadOnlySpan<byte> bytes)
        {
            if (encoding == RealtimeAudioEncoding.Pcm16)
            {
                if (bytes.Length % 2 != 0) throw new RealtimeRequestException("invalid_value", "audio", "The audio is 16-bit PCM: its bytes come in pairs.");
                var pcm = new float[bytes.Length / 2];
                for (int i = 0; i < pcm.Length; i++) pcm[i] = BinaryPrimitives.ReadInt16LittleEndian(bytes.Slice(2 * i)) / 32768f;
                return pcm;
            }
            short[] table = encoding == RealtimeAudioEncoding.MuLaw ? s_muLaw : s_aLaw;
            var samples = new float[bytes.Length];
            for (int i = 0; i < samples.Length; i++) samples[i] = table[bytes[i]] / 32768f;
            return samples;
        }

        public static byte[] Encode(RealtimeAudioEncoding encoding, ReadOnlySpan<float> samples)
        {
            byte[] pcm = Lfm3SpeechAudio.Pcm16(samples);
            if (encoding == RealtimeAudioEncoding.Pcm16) return pcm;
            var bytes = new byte[samples.Length];
            for (int i = 0; i < bytes.Length; i++)
            {
                short sample = BinaryPrimitives.ReadInt16LittleEndian(pcm.AsSpan(2 * i));
                bytes[i] = encoding == RealtimeAudioEncoding.MuLaw ? MuLaw(sample) : ALaw(sample);
            }
            return bytes;
        }

        // ITU-T G.711: a sign, the segment (the magnitude's highest set bit) and the four bits below it.
        private static byte MuLaw(int sample)
        {
            int sign = sample < 0 ? 0x80 : 0, magnitude = Math.Min(Math.Abs(sample), 32635) + 0x84;
            int segment = int.Log2(magnitude) - 7;
            return (byte)~(sign | segment << 4 | magnitude >> segment + 3 & 0x0F);
        }

        private static byte ALaw(int sample)
        {
            int sign = sample < 0 ? 0 : 0x80, magnitude = Math.Min(sample < 0 ? ~sample : sample, 32767);
            int segment = Math.Max(0, int.Log2(magnitude | 1) - 7);
            return (byte)((sign | segment << 4 | magnitude >> Math.Max(4, segment + 3) & 0x0F) ^ 0x55);
        }
    }

    /// <summary>Takes the silence off the start of a reply's speech (up to a second of it), so that its first word plays at once: a
    /// talker may begin with half a second of nothing.</summary>
    internal sealed class LeadingSilence
    {
        internal const float Audible = 1e-3f;

        /// <summary>Between two words a talker is hardly ever as still as before the first.</summary>
        internal const float Quiet = 3e-3f;

        private readonly int _most, _kept;
        private int _cut;
        private bool _over;

        public LeadingSilence(int sampleRate)
        {
            _most = sampleRate;
            _kept = sampleRate / 50;
        }

        /// <summary>What remains of the speech's next samples.</summary>
        public float[] Cut(float[] samples)
        {
            if (_over) return samples;
            int first = Array.FindIndex(samples, sample => MathF.Abs(sample) > Audible);
            if (first < 0 && _cut + samples.Length <= _most)
            {
                _cut += samples.Length;
                return Array.Empty<float>();
            }
            _over = true;
            int cut = first < 0 ? 0 : Math.Clamp(first - _kept, 0, _most - _cut);
            return cut == 0 ? samples : samples[cut..];
        }
    }
}
