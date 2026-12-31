// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Models;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;
using Lane = InferenceWeb.Tests.NetworkGraphTests.Lane;
using LaneContext = InferenceWeb.Tests.NetworkGraphTests.LaneContext;

namespace InferenceWeb.Tests;

/// <summary>
/// Sophon-Realtime's networks on toy files (<see cref="SophonSyntheticCompanion"/>) on every executor: the ear, the talker's
/// text rows, the code predictor, the codec and the encoder of voices, each held to what does not depend on the executor - a clip's first attention
/// block does not see what follows it, a reply's codes do not depend on the replies beside it, a stream's samples not on how
/// its frames are cut - and to the managed CPU's values. (The published weights are compared with the project's own code by
/// eng/sophon.)
/// </summary>
public sealed class SophonNetworksTests : IClassFixture<SophonSyntheticCompanion>
{
    private readonly SophonSyntheticCompanion _files;
    private readonly ITestOutputHelper _output;

    public SophonNetworksTests(SophonSyntheticCompanion files, ITestOutputHelper output)
    {
        _files = files;
        _output = output;
    }

    public static TheoryData<string> Networks => new() { "ear", "text rows", "predictor", "codec", "voice" };

    [Theory]
    [MemberData(nameof(Networks))]
    public void ManagedCpu(string network) => Check(Lane.Managed, network);

    [Theory]
    [MemberData(nameof(Networks))]
    public void ReferenceDecompositions(string network) => Check(Lane.Reference, network);

    [GgmlTheory(BackendType.GgmlCpu)]
    [MemberData(nameof(Networks))]
    public void GgmlCpu(string network) => Check(Lane.GgmlCpu, network);

    [GgmlTheory(BackendType.GgmlMetal)]
    [MemberData(nameof(Networks))]
    public void GgmlMetal(string network) => Check(Lane.GgmlMetal, network);

    [MlxTheory]
    [MemberData(nameof(Networks))]
    public void Mlx(string network) => Check(Lane.Mlx, network);

    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Networks))]
    public void GgmlCuda(string network) => Check(Lane.GgmlCuda, network);

    [GgmlTheory(BackendType.GgmlVulkan)]
    [MemberData(nameof(Networks))]
    public void GgmlVulkan(string network) => Check(Lane.GgmlVulkan, network);

    [CudaTheory]
    [MemberData(nameof(Networks))]
    public void DirectCuda(string network) => Check(Lane.Cuda, network);

    private void Check(Lane lane, string network)
    {
        // The managed lane is what the others are held to; its own invariants hold to rounding.
        double tolerance = lane is Lane.Managed or Lane.Reference or Lane.GgmlCpu ? 2e-4 : 1.5e-2;
        float[] actual = Run(lane, network, tolerance);
        Assert.All(actual, v => Assert.True(float.IsFinite(v)));
        if (lane == Lane.Managed) return;
        float[] expected = Run(Lane.Managed, network, 2e-4);
        double rel = RelL2(expected, actual);
        _output.WriteLine($"{lane} {network}: relative L2 against the managed CPU {rel:E2}");
        Assert.True(rel <= tolerance, $"{lane} {network}: relative L2 against the managed CPU {rel:E2}");
    }

    private float[] Run(Lane lane, string network, double tolerance)
    {
        using var context = new LaneContext(lane);
        SophonCompanion companion = SophonCompanion.Locate(_files.Ear);
        Assert.Null(companion.MissingForSpeech(SophonRelease.Flash));
        return network switch
        {
            "ear" => Ear(context, companion, tolerance),
            "text rows" => TextRows(context, companion, tolerance),
            "predictor" => Predictor(context, companion, tolerance),
            "codec" => Codec(context, companion, tolerance),
            "voice" => Voice(context, companion, tolerance),
            _ => throw new ArgumentOutOfRangeException(nameof(network)),
        };
    }

    private void AssertSame(string what, ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, double tolerance)
    {
        double rel = RelL2(expected.ToArray(), actual.ToArray());
        _output.WriteLine($"{what}: relative L2 {rel:E2}");
        Assert.True(rel <= tolerance, $"{what}: relative L2 {rel:E2}");
    }

    private static double RelL2(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double d = 0, n = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            d += Math.Pow(actual[i] - (double)expected[i], 2);
            n += Math.Pow(expected[i], 2);
        }
        return Math.Sqrt(d / Math.Max(n, 1e-30));
    }

    private float[] Ear(LaneContext c, SophonCompanion companion, double tolerance)
    {
        using GgufFile file = companion.OpenEar();
        using SophonEar ear = SophonEar.Load(file, c.Allocator, c.Backend, c.Lane == Lane.Reference ? c.Graph.Executor : null);
        // Longer than an attention block of 8 s, its last window partly filled. (The loudest sound is among the first: the features are cut off so
        // far below it.)
        float[] clip = SophonSyntheticCompanion.Clip(9.37);
        for (int i = 0; i < 3200; i++) clip[i] *= 3;
        // A turn is heard at each of its pauses: what was heard at the last one is not encoded again, and comes out as if it were.
        const int BlockRows = 8 * SophonEar.WindowColumns / 2;
        float[] sofar = ear.Encode(clip.AsSpan(0, 140_000));
        (int runs, int known) = (ear.Graph.Runs, ear.KnownBlocks);
        float[] rows = ear.Encode(clip), brief = ear.Encode(clip.AsSpan(0, 9000));
        Assert.Equal((runs + 2, known + 1), (ear.Graph.Runs, ear.KnownBlocks));
        Assert.Equal(SophonEar.RowsOf(clip.Length) * ear.OutputWidth, rows.Length);
        Assert.Equal(SophonEar.RowsOf(9000) * ear.OutputWidth, brief.Length);
        Assert.True(sofar.AsSpan(0, BlockRows * ear.OutputWidth).SequenceEqual(rows.AsSpan(0, BlockRows * ear.OutputWidth)));
        ear.KnowsBlocks = false;
        AssertSame("the clip encoded anew", rows, ear.Encode(clip), tolerance);
        Assert.Equal((runs + 4, known + 1), (ear.Graph.Runs, ear.KnownBlocks));
        return rows.Concat(brief).ToArray();
    }

    [Fact]
    public void TheEarKeepsWhatItHeardLast()
    {
        using var context = new LaneContext(Lane.Managed);
        using GgufFile file = SophonCompanion.Locate(_files.Ear).OpenEar();
        using SophonEar ear = SophonEar.Load(file, context.Allocator, context.Backend);
        float[][] clips = Enumerable.Range(0, SophonEar.MostKnownBlocks + 1).Select(i => SophonSyntheticCompanion.Clip(0.1, seed: i)).ToArray();
        float[][] rows = clips.Select(clip => ear.Encode(clip)).ToArray();
        Assert.Equal(0, ear.KnownBlocks);
        Assert.Equal(rows[1], ear.Encode(clips[1]));      // the oldest that is left, now the newest
        Assert.Equal(1, ear.KnownBlocks);
        Assert.Equal(rows[0], ear.Encode(clips[0]));      // gone, and in the place of the next oldest now
        Assert.Equal(1, ear.KnownBlocks);
        Assert.Equal(rows[1], ear.Encode(clips[1]));
        Assert.Equal(2, ear.KnownBlocks);
        Assert.Equal(rows[2], ear.Encode(clips[2]));
        Assert.Equal(2, ear.KnownBlocks);
        // What was kept is not what a caller got.
        float[] mine = ear.Encode(clips[1]);
        Array.Clear(mine);
        Assert.Equal(rows[1], ear.Encode(clips[1]));
    }

    /// <summary>A clip's rows count as the project's processor counts them: a row per 160 ms, one for what is shorter.</summary>
    [Theory]
    [InlineData(1, 1)]
    [InlineData(2560, 1)]
    [InlineData(2561, 2)]
    [InlineData(16000, 8)]
    [InlineData(48000, 20)]
    [InlineData(480000, 196)]
    [InlineData(482560, 197)]
    public void AClipTakesARowPer160Ms(int samples, int rows) => Assert.Equal(rows, SophonEar.RowsOf(samples));

    private float[] TextRows(LaneContext c, SophonCompanion companion, double tolerance)
    {
        using GgufFile file = companion.OpenTalker();
        using SophonTextRows text = SophonTextRows.Load(file, c.Allocator, c.Backend);
        int width = text.Width;
        int[] tokens = { 5, SophonCodes.TextEos, 97, 5, 40000, 40001, 40002, 40003, 40004, 40005 };
        float[][] rows = text.Rows(tokens);
        Assert.Same(rows[0], rows[3]);
        // Its definition, from the file's own values.
        float[] table = SophonCompanion.ReadValues(file, "talker.model.text_embedding.weight", out _);
        float[] a = SophonCompanion.ReadValues(file, "talker.text_projection.linear_fc1.weight", out _), b = SophonCompanion.ReadValues(file, "talker.text_projection.linear_fc2.weight", out _);
        float[] ab = SophonCompanion.ReadValues(file, "talker.text_projection.linear_fc1.bias", out _), bb = SophonCompanion.ReadValues(file, "talker.text_projection.linear_fc2.bias", out _);
        for (int i = 0; i < tokens.Length; i++)
        {
            double[] x = Enumerable.Range(0, width).Select(k => (double)table[(long)tokens[i] * width + k]).ToArray();
            double[] h = Product(a, ab, x).Select(v => v / (1 + Math.Exp(-v))).ToArray();
            AssertSame($"token {tokens[i]}", Product(b, bb, h).Select(v => (float)v).ToArray(), rows[i], Math.Max(tolerance, 1e-3));
        }
        return rows.SelectMany(r => r).ToArray();

        double[] Product(float[] w, float[] bias, double[] x)
            => Enumerable.Range(0, width).Select(r => bias[r] + Enumerable.Range(0, width).Sum(k => w[r * width + k] * x[k])).ToArray();
    }

    /// <summary>The vector of a voice, by its definition: each layer over double-precision maps [channels][frames], one after the other.</summary>
    private float[] Voice(LaneContext c, SophonCompanion companion, double tolerance)
    {
        using GgufFile file = companion.OpenTalker();
        Assert.True(SophonVoiceEncoder.IsIn(file));
        using SophonVoiceEncoder encoder = SophonVoiceEncoder.Load(file, c.Allocator, c.Backend, c.Lane == Lane.Reference ? c.Graph.Executor : null);
        float[] clip = SophonSyntheticCompanion.Clip(1.3, seed: 3, SophonVoiceEncoder.SampleRate);
        float[] voice = encoder.Encode(clip), brief = encoder.Encode(clip.AsSpan(0, SophonVoiceEncoder.LeastSamples));
        Assert.Throws<ArgumentException>(() => encoder.Encode(clip.AsSpan(0, SophonVoiceEncoder.LeastSamples - 1)));
        // (Twice the same: what the first call returned is not the second's.)
        Assert.NotEqual(voice, brief);
        Assert.Equal(voice, encoder.Encode(clip));

        float[] mel = SophonVoiceEncoder.Features(clip, out int frames);
        Assert.Equal(clip.Length / 256, frames);
        double[][] x = Enumerable.Range(0, 128).Select(m => Enumerable.Range(0, frames).Select(f => (double)mel[f * 128 + m]).ToArray()).ToArray();
        x = Relu(Conv(x, "blocks.0.conv", 1));
        var blocks = new List<double[]>();
        for (int b = 1; b <= 3; b++)
        {
            string p = $"blocks.{b}.";
            double[][] h = Relu(Conv(x, p + "tdnn1.conv", 1)), last = null;
            int part = h.Length / 8;
            var parts = new List<double[]>(h[..part]);
            for (int i = 1; i < 8; i++)
            {
                double[][] into = h[(i * part)..((i + 1) * part)];
                if (last != null) into = into.Zip(last, (a, l) => a.Zip(l, (u, v) => u + v).ToArray()).ToArray();
                parts.AddRange(last = Relu(Conv(into, $"{p}res2net_block.blocks.{i - 1}.conv", b + 1)));
            }
            h = Relu(Conv(parts.ToArray(), p + "tdnn2.conv", 1));
            double[][] gate = Conv(Relu(Conv(h.Select(row => new[] { row.Average() }).ToArray(), p + "se_block.conv1", 1)), p + "se_block.conv2", 1);
            x = h.Select((row, i) => row.Select((v, f) => v / (1 + Math.Exp(-gate[i][0])) + x[i][f]).ToArray()).ToArray();
            blocks.AddRange(x);
        }
        x = Relu(Conv(blocks.ToArray(), "mfa.conv", 1));
        double[][] even = x.Select(row => row.Select(_ => 1.0 / frames).ToArray()).ToArray(), about = Statistics(x, even);
        double[][] beside = x.Concat(about.Select(row => Enumerable.Repeat(row[0], frames).ToArray())).ToArray();
        double[][] weights = Conv(Relu(Conv(beside, "asp.tdnn.conv", 1)).Select(row => row.Select(Math.Tanh).ToArray()).ToArray(), "asp.conv", 1).Select(row =>
        {
            double sum = row.Sum(Math.Exp);
            return row.Select(v => Math.Exp(v) / sum).ToArray();
        }).ToArray();
        AssertSame("the voice by its definition", Conv(Statistics(x, weights), "fc", 1).Select(row => (float)row[0]).ToArray(), voice, Math.Max(tolerance, 1e-3));
        return voice.Concat(brief).ToArray();

        double[][] Conv(double[][] input, string name, int dilation)
        {
            float[] w = SophonCompanion.ReadValues(file, $"speaker_encoder.{name}.weight", out long[] ne);
            float[] bias = SophonCompanion.ReadValues(file, $"speaker_encoder.{name}.bias", out _);
            (int taps, int from, int to, int length) = ((int)ne[0], (int)ne[1], (int)ne[2], input[0].Length);
            Assert.Equal(from, input.Length);
            return Enumerable.Range(0, to).Select(o => Enumerable.Range(0, length).Select(f =>
            {
                double sum = bias[o];
                for (int k = 0; k < taps; k++)
                {
                    int at = Math.Abs(f + (k - taps / 2) * dilation);
                    if (at >= length) at = 2 * (length - 1) - at;
                    for (int i = 0; i < from; i++) sum += w[(o * from + i) * taps + k] * input[i][at];
                }
                return sum;
            }).ToArray()).ToArray();
        }

        static double[][] Relu(double[][] map) => map.Select(row => row.Select(v => Math.Max(v, 0)).ToArray()).ToArray();

        static double[][] Statistics(double[][] map, double[][] weights)
        {
            double[] mean = map.Select((row, i) => row.Select((v, f) => v * weights[i][f]).Sum()).ToArray();
            return mean.Concat(map.Select((row, i) => Math.Sqrt(Math.Max(row.Select((v, f) => weights[i][f] * (v - mean[i]) * (v - mean[i])).Sum(), 1e-12))))
                .Select(v => new[] { v }).ToArray();
        }
    }

    private float[] Predictor(LaneContext c, SophonCompanion companion, double tolerance)
    {
        const int Replies = 3, Steps = SophonCodePredictor.Steps;
        using GgufFile file = companion.OpenTalker();
        using SophonCodePredictor predictor = SophonCodePredictor.Load(file, c.Allocator, c.Backend, asQ8: false, c.Lane == Lane.Reference ? c.Graph.Executor : null);
        var rng = new Random(11);
        int width = predictor.HiddenSize;
        float[] hidden = Enumerable.Range(0, Replies * width).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        int[] first = { 5, 2047, 640 };
        var together = new int[Replies * Steps];
        var logits = new float[Steps][];
        predictor.Predict(hidden, first, Replies, null, together, logits);
        Assert.All(together, code => Assert.InRange(code, 0, SophonCodecDecoder.CodebookSize - 1));
        for (int r = 0; r < Replies; r++)
        {
            var alone = new int[Steps];
            var own = new float[Steps][];
            predictor.Predict(hidden[(r * width)..((r + 1) * width)], new[] { first[r] }, 1, null, alone, own);
            for (int s = 0; s < Steps; s++)
            {
                ReadOnlySpan<float> row = logits[s].AsSpan(r * SophonCodecDecoder.CodebookSize, SophonCodecDecoder.CodebookSize);
                AssertSame($"reply {r} step {s} alone", row, own[s], tolerance);
                // The best code of the row it was picked from.
                Assert.Equal(row.IndexOf(row.ToArray().Max()), together[r * Steps + s]);
                // From a code that rounding decided otherwise on, the two read different rows.
                if (alone[s] != together[r * Steps + s])
                {
                    Assert.NotEqual(Lane.Managed, c.Lane);
                    break;
                }
            }
        }
        // Noise far above the logits picks by itself: the candidate of the largest noise, which is one of the row's 50 best.
        var drawn = new int[Replies * Steps];
        float[] noise = Enumerable.Range(0, Replies * SophonCodePredictor.NoisePerFrame).Select(_ => (float)(rng.NextDouble() * 1e6)).ToArray();
        predictor.Predict(hidden, first, Replies, noise, drawn, logits);
        for (int r = 0; r < Replies; r++)
        {
            float[] row = logits[0].AsSpan(r * SophonCodecDecoder.CodebookSize, SophonCodecDecoder.CodebookSize).ToArray();
            int[] best = Enumerable.Range(0, row.Length).OrderByDescending(i => row[i]).Take(SophonCodePredictor.Candidates).ToArray();
            float[] own = noise.AsSpan(r * SophonCodePredictor.Candidates, SophonCodePredictor.Candidates).ToArray();
            Assert.Equal(best[Array.IndexOf(own, own.Max())], drawn[r * Steps]);
        }
        // What the lanes are compared by: the first step's rows, which no code precedes.
        predictor.Predict(hidden, first, Replies, null, together, logits);
        return logits[0];
    }

    private float[] Codec(LaneContext c, SophonCompanion companion, double tolerance)
    {
        using GgufFile file = companion.OpenCodec();
        using SophonCodecDecoder codec = SophonCodecDecoder.Load(file, c.Allocator, c.Backend, asF16: c.Lane is not (Lane.Managed or Lane.Reference or Lane.GgmlCpu),
            c.Lane == Lane.Reference ? c.Graph.Executor : null);
        var rng = new Random(13);
        // More frames than nothing keeps: the transformer's window is 72, a stage's context a few.
        int[] codes = Enumerable.Range(0, 9 * SophonCodecDecoder.Codebooks).Select(_ => rng.Next(SophonCodecDecoder.CodebookSize)).ToArray();
        var whole = new List<float>();
        SophonCodecStream stream = codec.Rent();
        stream.Decode(codes, whole);
        Assert.Equal(9 * SophonCodecDecoder.SamplesPerFrame, whole.Count);
        float peak = whole.Max(Math.Abs);
        _output.WriteLine($"peak {peak}");
        Assert.InRange(peak, 0.05f, 0.99f);
        codec.Return(stream);
        // The same stream object again, from its cold start, in pieces.
        SophonCodecStream again = codec.Rent();
        Assert.Same(stream, again);
        var cut = new List<float>();
        int at = 0;
        foreach (int frames in new[] { 1, 4, 3, 1 })
        {
            again.Decode(codes.AsSpan(at, frames * SophonCodecDecoder.Codebooks), cut);
            at += frames * SophonCodecDecoder.Codebooks;
        }
        Assert.Equal(9, again.Frames);
        codec.Return(again);
        AssertSame("the stream in pieces", whole.ToArray(), cut.ToArray(), tolerance);
        return whole.ToArray();
    }
}
