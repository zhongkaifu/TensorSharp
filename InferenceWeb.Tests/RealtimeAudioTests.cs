// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary>The audio of a live conversation: its encodings, its resampling piece by piece, where speech begins and pauses, and
/// how much of a reply's text its first seconds say.</summary>
public sealed class RealtimeAudioTests
{
    // ================================================================ encodings

    /// <summary>ITU-T G.711's decoder outputs, on the 16-bit scale.</summary>
    [Theory]
    [InlineData(0x00, -32124)]
    [InlineData(0x0F, -16764)]
    [InlineData(0x7E, -8)]
    [InlineData(0x7F, 0)]
    [InlineData(0x80, 32124)]
    [InlineData(0x8F, 16764)]
    [InlineData(0xFE, 8)]
    [InlineData(0xFF, 0)]
    public void MuLawCodesAreTheStandards(int code, int sample)
        => Assert.Equal(sample / 32768f, Assert.Single(RealtimeAudio.Decode(RealtimeAudioEncoding.MuLaw, new[] { (byte)code })));

    [Theory]
    [InlineData(0x00, -5504)]
    [InlineData(0x01, -5248)]
    [InlineData(0x2A, -32256)]
    [InlineData(0x55, -8)]
    [InlineData(0xD5, 8)]
    [InlineData(0x80, 5504)]
    [InlineData(0xAA, 32256)]
    public void ALawCodesAreTheStandards(int code, int sample)
        => Assert.Equal(sample / 32768f, Assert.Single(RealtimeAudio.Decode(RealtimeAudioEncoding.ALaw, new[] { (byte)code })));

    [Fact]
    public void EveryTelephoneCodeComesBackFromItsSample()
    {
        byte[] codes = Enumerable.Range(0, 256).Select(code => (byte)code).ToArray();
        Assert.Equal(codes, RealtimeAudio.Encode(RealtimeAudioEncoding.ALaw, RealtimeAudio.Decode(RealtimeAudioEncoding.ALaw, codes)));
        byte[] back = RealtimeAudio.Encode(RealtimeAudioEncoding.MuLaw, RealtimeAudio.Decode(RealtimeAudioEncoding.MuLaw, codes));
        codes[0x7F] = 0xFF;     // mu-law has two zeros
        Assert.Equal(codes, back);
    }

    /// <summary>Each sample is coded as the nearest level (within the step of its segment), up to the loudest.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void ATelephonesSamplesAreWithinHalfAStep(int which)
    {
        var encoding = (RealtimeAudioEncoding)which;
        float[] levels = RealtimeAudio.Decode(encoding, Enumerable.Range(0, 256).Select(code => (byte)code).ToArray()).Order().ToArray();
        float[] samples = Enumerable.Range(-32768, 65536).Where(value => value % 7 == 0).Select(value => value / 32768f).ToArray();
        float[] coded = RealtimeAudio.Decode(encoding, RealtimeAudio.Encode(encoding, samples));
        for (int i = 0; i < samples.Length; i++)
        {
            int above = Array.FindIndex(levels, level => level >= samples[i]);
            double step = above <= 0 ? 1 : levels[above] - levels[above - 1];
            Assert.True(Math.Abs(coded[i] - samples[i]) <= Math.Max(step, 8 / 32768.0) || above < 0 || above == 0, $"{encoding}: {samples[i]} became {coded[i]}");
        }
        Assert.Equal(levels[^1], Assert.Single(RealtimeAudio.Decode(encoding, RealtimeAudio.Encode(encoding, new[] { 1f }))));
        Assert.Equal(levels[0], Assert.Single(RealtimeAudio.Decode(encoding, RealtimeAudio.Encode(encoding, new[] { -1f }))));
    }

    [Fact]
    public void SixteenBitSamplesAreLittleEndianPairs()
    {
        Assert.Equal(new[] { 1 / 32768f, -1f, 0.5f }, RealtimeAudio.Decode(RealtimeAudioEncoding.Pcm16, new byte[] { 1, 0, 0, 0x80, 0, 0x40 }));
        Assert.Equal("invalid_value", Assert.Throws<RealtimeRequestException>(() => RealtimeAudio.Decode(RealtimeAudioEncoding.Pcm16, new byte[3])).Code);
        Assert.Equal((24000, 8000, 8000), (RealtimeAudioEncoding.Pcm16.SampleRate(), RealtimeAudioEncoding.MuLaw.SampleRate(), RealtimeAudioEncoding.ALaw.SampleRate()));
    }

    // ================================================================ resampling

    [Theory]
    [InlineData(24000, 16000)]
    [InlineData(8000, 16000)]
    [InlineData(24000, 8000)]
    [InlineData(44100, 16000)]
    [InlineData(16000, 16000)]
    public void AudioInPiecesIsResampledAsTheWholeRecordingIs(int from, int to)
    {
        var random = new Random(from + to);
        foreach (int length in new[] { 0, 1, 37, from / 5 + 3 })
        {
            float[] recording = Enumerable.Range(0, length).Select(i => (float)(0.4 * Math.Sin(i * 0.05) + 0.1 * random.NextDouble())).ToArray();
            float[] whole = Gemma4AudioResampler.Resample(recording, from, to);
            foreach (int most in new[] { 1, 50, 5000 })
            {
                if (most == 1 && length > 100) continue;
                var stream = new StreamingResampler(from, to);
                var pieces = new List<float>();
                for (int at = 0; at < length;)
                {
                    int count = Math.Min(length - at, random.Next(0, most + 1));
                    pieces.AddRange(stream.Add(recording.AsSpan(at, count)));
                    at += count;
                }
                pieces.AddRange(stream.Add(default, last: true));
                Assert.Equal(whole, pieces);
            }
        }
    }

    [Fact]
    public void AStreamStaysCloseBehindItsInput()
    {
        var stream = new StreamingResampler(24000, 16000);
        int given = 0, made = 0;
        for (int i = 0; i < 100; i++)
        {
            given += 480;
            made += stream.Add(new float[480]).Length;
            Assert.InRange(given / 24000.0 - made / 16000.0, 0, 0.005);
        }
    }

    // ================================================================ speech and silence

    private static readonly Random s_noise = new(7);

    private static float[] Frame(double loudness) => Enumerable.Range(0, SpeechDetector.FrameSamples).Select(_ => (float)(loudness * Math.Sqrt(3) * (2 * s_noise.NextDouble() - 1))).ToArray();

    private static SpeechFrame[] Hear(SpeechDetector detector, double loudness, int frames) => Enumerable.Range(0, frames).Select(_ => detector.Next(Frame(loudness))).ToArray();

    [Fact]
    public void SpeechBeginsWithATenthOfASecondOfIt()
    {
        var detector = new SpeechDetector();
        Assert.All(Hear(detector, 0.002, 50), frame => Assert.Equal(SpeechFrame.Quiet, frame));
        // A click is no speech.
        Assert.All(Hear(detector, 0.3, 4), frame => Assert.Equal(SpeechFrame.Quiet, frame));
        Assert.Equal(SpeechFrame.Quiet, detector.Next(Frame(0.002)));
        Assert.Equal(new[] { SpeechFrame.Quiet, SpeechFrame.Quiet, SpeechFrame.Quiet, SpeechFrame.Quiet, SpeechFrame.Began, SpeechFrame.Speech }, Hear(detector, 0.1, 6));
        Assert.True(detector.InTurn);
        Assert.Equal(0.12, detector.SpeechSeconds, 6);
        Assert.All(Hear(detector, 0.002, 10), frame => Assert.Equal(SpeechFrame.Silence, frame));
        Assert.Equal(0.2, detector.SilenceSeconds, 6);
        Assert.Equal(new[] { SpeechFrame.Resumed, SpeechFrame.Speech }, Hear(detector, 0.1, 2));
        Assert.Equal((0.16, 0.0), (Math.Round(detector.SpeechSeconds, 6), detector.SilenceSeconds));
        detector.EndTurn();
        Assert.False(detector.InTurn);
        Assert.Equal(0, detector.SpeechSeconds);
        Assert.Equal(SpeechFrame.Quiet, detector.Next(Frame(0.002)));
        Assert.Throws<ArgumentException>(() => detector.Next(new float[100]));
    }

    /// <summary>Where it takes more of it than a syllable, the short pauses that speech has do not end it, nor are they counted.</summary>
    [Fact]
    public void SpeechHasPauses()
    {
        var detector = new SpeechDetector { Beginning = 0.5, Gap = 0.1 };
        for (int i = 0; i < 2; i++)
        {
            Assert.All(Hear(detector, 0.1, 10), frame => Assert.Equal(SpeechFrame.Quiet, frame));
            Assert.All(Hear(detector, 0.002, 5), frame => Assert.Equal(SpeechFrame.Quiet, frame));
        }
        Assert.Equal((0.4, 0.6, 0.0), (Math.Round(detector.SpeechSeconds, 6), Math.Round(detector.SoundSeconds, 6), detector.SilenceSeconds));
        Assert.Equal(new[] { SpeechFrame.Quiet, SpeechFrame.Quiet, SpeechFrame.Quiet, SpeechFrame.Quiet, SpeechFrame.Began, SpeechFrame.Speech }, Hear(detector, 0.1, 6));
        // (When it began is no longer moved by what follows.)
        Assert.Equal((0.52, 0.7), (Math.Round(detector.SpeechSeconds, 6), Math.Round(detector.SoundSeconds, 6)));
        detector.EndTurn();
        // A longer one ends it.
        Hear(detector, 0.1, 20);
        Hear(detector, 0.002, 6);
        Assert.Equal((0.0, 0.0), (detector.SpeechSeconds, detector.SoundSeconds));
        Assert.All(Hear(detector, 0.1, 24), frame => Assert.Equal(SpeechFrame.Quiet, frame));
        Assert.Equal(SpeechFrame.Began, detector.Next(Frame(0.1)));
    }

    /// <summary>What was speech in a quiet room is noise in a loud one, once that has lasted; speech over it is still heard.</summary>
    [Fact]
    public void TheRoomsNoiseIsNoSpeech()
    {
        var detector = new SpeechDetector();
        Hear(detector, 0.010, 300);
        Assert.All(Hear(detector, 0.025, 200), frame => Assert.Equal(SpeechFrame.Quiet, frame));
        Assert.Contains(SpeechFrame.Began, Hear(detector, 0.15, 5));
        // The same loudness in a silent room is speech.
        Assert.Contains(SpeechFrame.Began, Hear(new SpeechDetector(), 0.025, 5));
    }

    [Theory]
    [InlineData(0.0, 0.005, true)]
    [InlineData(0.5, 0.005, false)]
    [InlineData(0.5, 0.03, true)]
    [InlineData(1.0, 0.03, false)]
    [InlineData(1.0, 0.08, true)]
    public void AThresholdSaysHowLoudSpeechMustBe(double threshold, double loudness, bool speech)
        => Assert.Equal(speech, Hear(new SpeechDetector { Threshold = threshold }, loudness, 6).Contains(SpeechFrame.Began));

    // ================================================================ a reply's speech

    [Fact]
    public void ASecondOfSilenceAtMostIsCutOffTheStartOfAReply()
    {
        // 0.3 s of silence, then speech, in pieces of 0.08 s: 20 ms of the silence stay.
        float[] speech = Enumerable.Range(0, 24000).Select(i => i < 7200 ? 0.0004f : 0.2f).ToArray();
        Assert.Equal(speech[(7200 - 480)..], CutInPieces(speech, 1920));
        Assert.Equal(speech[(7200 - 480)..], CutInPieces(speech, 24000));
        // Speech at once stays whole, and so does a silence within it.
        float[] atOnce = Enumerable.Range(0, 9600).Select(i => i is > 100 and < 8000 ? 0f : 0.2f).ToArray();
        Assert.Equal(atOnce, CutInPieces(atOnce, 1920));
        // Two seconds of silence are more than a slow start: one of them stays.
        float[] slow = Enumerable.Range(0, 72000).Select(i => i < 48000 ? 0f : 0.2f).ToArray();
        Assert.InRange(CutInPieces(slow, 1920).Length, 48000, 48000 + 1920);

        static float[] CutInPieces(float[] samples, int piece)
        {
            var silence = new LeadingSilence(24000);
            return samples.Chunk(piece).SelectMany(silence.Cut).ToArray();
        }
    }

    [Theory]
    // Heard to its end, or not at all.
    [InlineData("One, two, three.", 3.0, 3.0, true, "One, two, three.")]
    [InlineData("One, two, three.", 0.0, 3.0, true, "")]
    // Not within a word, and without the space before the next.
    [InlineData("One hundred twenty three four", 0.9, 1.74, true, "One hundred")]
    [InlineData("One, two, three.", 1.3, 1.86, true, "One, two,")]
    [InlineData("One, two, three.", 1.6, 1.86, true, "One, two, three")]
    // By the character where there are no spaces; a pause is time too.
    [InlineData("一二三四五六七八九十", 1.05, 2.0, true, "一二三四五")]
    [InlineData("好的，没问题，我现在就去。", 0.8, 3.04, true, "好的，")]
    [InlineData("好的，没问题，我现在就去。", 1.0, 3.04, true, "好的，没")]
    // Speech that is still being made is behind its text: the text says how long it will be.
    [InlineData("一二三四五六七八九十", 0.95, 0.95, false, "一二三四五")]
    [InlineData("一二三四五六七八九十", 1.0, 4.0, false, "一二")]
    [InlineData("", 1.0, 1.0, false, "")]
    public void TheFirstSecondsOfAReplySayAboutThisMuchOfIt(string text, double heard, double made, bool whole, string said)
        => Assert.Equal(said, RealtimeSession.HeardPart(text, heard, made, whole));
}
