// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Audio decoding for video models that take a reference soundtrack.
//
// Deliberately channel-preserving and rate-parameterized, unlike the per-model
// preprocessors elsewhere in the tree that decode straight to 16 kHz mono: a
// joint audio-video model conditions on STEREO at its own sample rate, and
// folding the channels on the way in would throw away half of what it is being
// asked to reference.
using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NLayer;
using NVorbis;
using TensorSharp.Models.Media;

namespace TensorSharp.Models.Video
{
    /// <summary>Decoded PCM: one plane per channel, float samples in [-1, 1].</summary>
    public sealed class DecodedAudio
    {
        public float[][] Channels { get; init; }
        public int SampleRate { get; init; }
        public int ChannelCount => Channels?.Length ?? 0;
        public int SampleCount => Channels is { Length: > 0 } ? Channels[0].Length : 0;
        public double DurationSeconds => SampleRate > 0 ? SampleCount / (double)SampleRate : 0;

        /// <summary>Its first <paramref name="seconds"/>, or itself when it has no more.</summary>
        public DecodedAudio First(double seconds)
        {
            if (DurationSeconds <= seconds) return this;
            int frames = (int)Math.Min(SampleCount, Math.Ceiling(seconds * SampleRate));
            return new DecodedAudio { Channels = Channels.Select(plane => plane.AsSpan(0, frames).ToArray()).ToArray(), SampleRate = SampleRate };
        }
    }

    /// <summary>Reads WAV, MP3 and Ogg Vorbis into planar float PCM; anything else goes to
    /// the platform audio decoder on <see cref="MediaCodecs.Audio"/>.</summary>
    public static class AudioIO
    {
        /// <summary>Decode an audio file, resampled to <paramref name="targetRate"/> and
        /// folded or duplicated to <paramref name="targetChannels"/>.
        ///
        /// <para>A mono source asked for stereo is duplicated rather than left silent
        /// on one side; a multi-channel source asked for fewer is averaged down.</para></summary>
        public static DecodedAudio Decode(string path, int targetRate, int targetChannels)
        {
            if (targetRate <= 0) throw new ArgumentOutOfRangeException(nameof(targetRate));
            if (targetChannels <= 0) throw new ArgumentOutOfRangeException(nameof(targetChannels));

            return Conform(Decode(path), targetRate, targetChannels);
        }

        /// <summary>Decode an audio file at its own rate and channel count: all of it, or only its first
        /// <paramref name="mostSeconds"/>, which cost the same however long the file is.</summary>
        public static DecodedAudio Decode(string path, double mostSeconds = double.PositiveInfinity)
        {
            if (string.IsNullOrWhiteSpace(path)) throw new ArgumentNullException(nameof(path));
            if (!File.Exists(path)) throw new FileNotFoundException($"audio file not found: {path}", path);
            return TryDecodeManaged(path, mostSeconds) ?? MediaCodecs.Audio.Decode(path, mostSeconds);
        }

        /// <summary>The managed decoders' formats, by extension: WAV (own reader), MP3
        /// (NLayer, <see cref="ReadsMp3"/>) and Ogg Vorbis (NVorbis). Null for anything else, so the caller can hand
        /// the file to the platform decoder; the format dispatch is by extension because
        /// that is what every caller has always keyed on.</summary>
        internal static DecodedAudio TryDecodeManaged(string path, double mostSeconds)
        {
            string ext = Path.GetExtension(path).ToLowerInvariant();
            return ext switch
            {
                ".wav" or ".wave" => DecodeWavFile(path, mostSeconds),
                ".mp3" when ReadsMp3(path) => DecodeMp3(path, mostSeconds),
                ".ogg" or ".oga" => DecodeOgg(path, mostSeconds),
                _ => null,
            };
        }

        /// <summary>What <see cref="ManagedMediaProvider"/> serves: the managed formats, or a
        /// <see cref="NotSupportedException"/> that says which provider would read the file.</summary>
        internal static DecodedAudio DecodeManaged(string path, double mostSeconds)
        {
            if (string.IsNullOrWhiteSpace(path)) throw new ArgumentNullException(nameof(path));
            if (!File.Exists(path)) throw new FileNotFoundException($"audio file not found: {path}", path);
            return TryDecodeManaged(path, mostSeconds) ?? throw new NotSupportedException(
                $"audio format '{Path.GetExtension(path)}' has no managed decoder (the managed media provider reads " +
                ".wav, .ogg and, from 32 kHz up, .mp3). Register a platform IAudioDecoder on MediaCodecs.Audio — AVFoundation " +
                "(AVAudioFile) on iOS — to read .m4a, .aac, .caf, .flac and the rest.");
        }

        /// <summary>Resample and re-channel already-decoded PCM.</summary>
        public static DecodedAudio Conform(DecodedAudio audio, int targetRate, int targetChannels)
        {
            if (audio is not { ChannelCount: > 0, SampleCount: > 0 })
                throw new ArgumentException("no audio samples", nameof(audio));

            float[][] planes = audio.Channels;
            if (audio.ChannelCount != targetChannels)
            {
                var mapped = new float[targetChannels][];
                if (audio.ChannelCount == 1)
                {
                    for (int c = 0; c < targetChannels; c++) mapped[c] = planes[0];
                }
                else if (targetChannels == 1)
                {
                    var mono = new float[audio.SampleCount];
                    for (int i = 0; i < mono.Length; i++)
                    {
                        double sum = 0;
                        for (int c = 0; c < audio.ChannelCount; c++) sum += planes[c][i];
                        mono[i] = (float)(sum / audio.ChannelCount);
                    }
                    mapped[0] = mono;
                }
                else
                {
                    // Take the leading channels and pad by repeating the last one; a
                    // surround downmix is not something to guess at silently.
                    for (int c = 0; c < targetChannels; c++)
                        mapped[c] = planes[Math.Min(c, audio.ChannelCount - 1)];
                }
                planes = mapped;
            }

            if (audio.SampleRate != targetRate)
            {
                var resampled = new float[planes.Length][];
                for (int c = 0; c < planes.Length; c++)
                    resampled[c] = Resample(planes[c], audio.SampleRate, targetRate);
                planes = resampled;
            }
            return new DecodedAudio { Channels = planes, SampleRate = targetRate };
        }

        /// <summary>Linear resampling. Good enough for a conditioning reference, whose
        /// content the model summarizes rather than reproduces sample for sample.</summary>
        private static float[] Resample(float[] samples, int fromRate, int toRate)
        {
            if (fromRate == toRate || samples.Length == 0) return samples;
            long n = (long)Math.Round(samples.LongLength * (double)toRate / fromRate);
            if (n <= 1) return new[] { samples[0] };
            var outp = new float[n];
            double step = (samples.Length - 1) / (double)(n - 1);
            for (long i = 0; i < n; i++)
            {
                double pos = i * step;
                int idx = (int)pos;
                float frac = (float)(pos - idx);
                outp[i] = idx + 1 < samples.Length
                    ? samples[idx] * (1 - frac) + samples[idx + 1] * frac
                    : samples[^1];
            }
            return outp;
        }

        /// <summary>NLayer reads this MP3. Of the rates below 32 kHz (MPEG-2 and 2.5, which speech is often stored in) it makes half as many samples, and
        /// those are noise: such a file is for the platform's decoder.</summary>
        internal static bool ReadsMp3(string path)
        {
            using var stream = File.OpenRead(path);
            return new MpegFile(stream).SampleRate >= 32000;
        }

        private static DecodedAudio DecodeMp3(string path, double mostSeconds)
        {
            using var stream = File.OpenRead(path);
            var reader = new MpegFile(stream);
            return Deinterleave(ReadAll(reader.ReadSamples, Math.Ceiling(mostSeconds * reader.SampleRate) * reader.Channels), reader.Channels, reader.SampleRate);
        }

        private static DecodedAudio DecodeOgg(string path, double mostSeconds)
        {
            VorbisReader vorbis;
            try { vorbis = new VorbisReader(path); }
            catch (ArgumentException ex) { throw new InvalidDataException("not an Ogg Vorbis file", ex); }
            using (vorbis)
                return Deinterleave(ReadAll(vorbis.ReadSamples, Math.Ceiling(mostSeconds * vorbis.SampleRate) * vorbis.Channels), vorbis.Channels, vorbis.SampleRate);
        }

        /// <summary>The first <paramref name="most"/> samples that <paramref name="read"/> gives.</summary>
        private static float[] ReadAll(Func<float[], int, int, int> read, double most)
        {
            var all = new List<float>();
            var buf = new float[8192];
            int n;
            while (all.Count < most && (n = read(buf, 0, buf.Length)) > 0)
                for (int i = 0; i < n && all.Count < most; i++) all.Add(buf[i]);
            return all.ToArray();
        }

        private static DecodedAudio Deinterleave(float[] interleaved, int channels, int rate)
        {
            int frames = channels > 0 ? interleaved.Length / channels : 0;
            var planes = new float[channels][];
            for (int c = 0; c < channels; c++)
            {
                planes[c] = new float[frames];
                for (int i = 0; i < frames; i++) planes[c][i] = interleaved[i * channels + c];
            }
            return new DecodedAudio { Channels = planes, SampleRate = rate };
        }

        /// <summary>Parse a RIFF/WAVE file: PCM integer or IEEE float, any channel count.</summary>
        public static DecodedAudio DecodeWav(byte[] data) => DecodeWav(new MemoryStream(data));

        private static DecodedAudio DecodeWavFile(string path, double mostSeconds)
        {
            using FileStream wav = File.OpenRead(path);
            return DecodeWav(wav, mostSeconds);
        }

        /// <summary><see cref="DecodeWav(byte[])"/> of a stream that can seek; of its samples only those of the first
        /// <paramref name="mostSeconds"/> are read. The sizes in it need not be true: a writer that cannot go back to fill
        /// them in (into a pipe, or cut off) leaves 0 or 0xFFFFFFFF, and the samples then run to the end.</summary>
        internal static DecodedAudio DecodeWav(Stream wav, double mostSeconds = double.PositiveInfinity)
        {
            Span<byte> head = stackalloc byte[26];
            long length = wav.Length;
            wav.Position = 0;
            if (length >= 12) wav.ReadExactly(head[..12]);
            if (!head.StartsWith("RIFF"u8) || !head[8..].StartsWith("WAVE"u8))
                throw new InvalidDataException("not a RIFF/WAVE file");

            ushort format = 0;
            int channels = 0, rate = 0, bits = 0;
            long samples = -1, bytes = 0;

            for (long at = 12; at + 8 <= length;)
            {
                wav.Position = at;
                wav.ReadExactly(head[..8]);
                uint size = BinaryPrimitives.ReadUInt32LittleEndian(head[4..]);
                long body = at + 8, left = length - body;
                if (head.StartsWith("fmt "u8) && Math.Min(size, left) >= 16)
                {
                    int fields = (int)Math.Min(Math.Min(size, left), head.Length);
                    wav.ReadExactly(head[..fields]);
                    format = BinaryPrimitives.ReadUInt16LittleEndian(head);
                    channels = BinaryPrimitives.ReadUInt16LittleEndian(head[2..]);
                    rate = BinaryPrimitives.ReadInt32LittleEndian(head[4..]);
                    bits = BinaryPrimitives.ReadUInt16LittleEndian(head[14..]);
                    // WAVE_FORMAT_EXTENSIBLE hides the real format in its sub-GUID.
                    if (format == 0xFFFE && fields >= 26)
                        format = BinaryPrimitives.ReadUInt16LittleEndian(head[24..]);
                }
                else if (head.StartsWith("data"u8))
                {
                    bool known = size is not (0 or uint.MaxValue) && size <= left;
                    samples = body;
                    bytes = known ? size : left;
                    if (!known) break;
                }
                at = body + size + (size & 1);   // chunks are word-aligned
            }

            if (channels <= 0 || rate <= 0) throw new InvalidDataException("WAV has no fmt chunk");
            if (samples < 0) throw new InvalidDataException("WAV has no data chunk");
            if (format != 1 && format != 3)
                throw new NotSupportedException($"unsupported WAV format tag {format}; expected PCM or float.");

            int bytesPerSample = bits / 8;
            if (bytesPerSample <= 0) throw new InvalidDataException("WAV declares zero bits per sample");
            int bytesPerFrame = bytesPerSample * channels;
            double most = Math.Min(bytes / bytesPerFrame, Math.Ceiling(mostSeconds * rate));
            if (most > Array.MaxLength) throw new NotSupportedException($"a WAV of {most:F0} samples per channel is too long");
            int frames = (int)most;
            var planes = new float[channels][];
            for (int c = 0; c < channels; c++) planes[c] = new float[frames];

            wav.Position = samples;
            var part = new byte[Math.Min(frames, Math.Max(1, (1 << 20) / bytesPerFrame)) * bytesPerFrame];
            for (int from = 0, n; from < frames; from += n)
            {
                n = Math.Min(frames - from, part.Length / bytesPerFrame);
                wav.ReadExactly(part, 0, n * bytesPerFrame);
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < channels; c++)
                    {
                        int off = i * bytesPerFrame + c * bytesPerSample;
                        planes[c][from + i] = format switch
                        {
                            3 when bits == 32 => BitConverter.ToSingle(part, off),
                            3 when bits == 64 => (float)BitConverter.ToDouble(part, off),
                            1 when bits == 8 => (part[off] - 128) / 128f,
                            1 when bits == 16 => BitConverter.ToInt16(part, off) / 32768f,
                            1 when bits == 24 => ((part[off] | (part[off + 1] << 8)
                                                   | ((sbyte)part[off + 2] << 16))) / 8388608f,
                            1 when bits == 32 => BitConverter.ToInt32(part, off) / 2147483648f,
                            _ => throw new NotSupportedException($"unsupported WAV depth {bits} bits"),
                        };
                    }
            }
            return new DecodedAudio { Channels = planes, SampleRate = rate };
        }
    }
}
