// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Numerics;

namespace InferenceWeb.Tests;

/// <summary><see cref="TokenSampler.FirstLargest"/> passes over whole blocks of logits. It finds what a scan with <c>&gt;</c> from the
/// front finds: the first of equal ones, nothing behind a NaN in front, and no NaN further on.</summary>
public sealed class FirstLargestLogitTests
{
    /// <summary>The block it reads at once.</summary>
    private static readonly int Block = 8 * Vector<float>.Count;

    private static int Scan(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    private static void Check(float[] values)
    {
        int[] before = Array.ConvertAll(values, BitConverter.SingleToInt32Bits);
        int expected = Scan(values);
        Assert.Equal(expected, TokenSampler.FirstLargest(values));
        Assert.Equal(expected, new TokenSampler(SamplingConfig.Greedy).Sample(values));
        Assert.Equal(before, Array.ConvertAll(values, BitConverter.SingleToInt32Bits));
    }

    [Fact]
    public void NoLogitsAndNoArrayFailAsTheyAlwaysHave()
    {
        var sampler = new TokenSampler(SamplingConfig.Greedy);
        Assert.Throws<IndexOutOfRangeException>(() => TokenSampler.FirstLargest([]));
        Assert.Throws<IndexOutOfRangeException>(() => sampler.Sample([]));
        Assert.Throws<NullReferenceException>(() => sampler.Sample(null!));
    }

    [Fact]
    public void TheFirstOfEqualLogitsWhereverItIs()
    {
        foreach (int length in new[] { 1, 2, 3, Block - 1, Block, Block + 1, 2 * Block - 1, 2 * Block, 2 * Block + 1, 4 * Block + 3 })
        for (int position = 0; position < length; position++)
        {
            float[] values = Enumerable.Repeat(-2f, length).ToArray();
            values[position] = 4;
            Check(values);
            values[length - 1] = 4;
            Check(values);
            if (position > 0) values[position - 1] = 3;   // a smaller one just before it, in the same block or the one before
            Check(values);
        }
        // Every block has something above the ones before it.
        Check(Enumerable.Range(0, 5 * Block + 7).Select(i => (float)i).ToArray());
    }

    [Fact]
    public void InfinitiesSignedZerosAndNaNs()
    {
        float[] patterns = { 0f, -0f, float.PositiveInfinity, float.NegativeInfinity, float.NaN, BitConverter.Int32BitsToSingle(0x7f800001),
            BitConverter.Int32BitsToSingle(unchecked((int)0xff812345)), float.Epsilon, -float.Epsilon };
        foreach (int length in new[] { 1, 2, Block - 1, Block, Block + 1, 513, 248_320, 248_323 })
        foreach (float fill in patterns)
        {
            float[] values = Enumerable.Repeat(fill, length).ToArray();
            Check(values);
            foreach (int position in new[] { 0, length / 3, length / 2, length - 1 }.Distinct())
            foreach (float special in patterns)
            {
                values[position] = special;
                Check(values);
                values[position] = fill;
            }
        }
    }

    [Fact]
    public void AnyBitsAtAll()
    {
        var random = new Random(172903);
        foreach (int length in new[] { 1, 7, Block - 1, Block, Block + 1, 1023, 1024, 1025, 16_387, 248_320, 248_323 })
        for (int repeat = 0; repeat < 20; repeat++)
        {
            byte[] raw = new byte[length * 4];
            random.NextBytes(raw);
            float[] values = new float[length];
            Buffer.BlockCopy(raw, 0, values, 0, raw.Length);
            Check(values);
            if (float.IsNaN(values[0])) values[0] = float.NegativeInfinity;   // (one of 128 begins with a NaN, which ends the search)
            Check(values);
        }
    }

    [Fact]
    public void PenaltiesAndTheListForTheFirstTokenGoBeforeIt()
    {
        foreach (int length in new[] { 7, Block, Block + 1, 248_320 })
        foreach (float repeat in new[] { 1f, 1.2f })
        {
            var config = new SamplingConfig { Temperature = 0, RepetitionPenalty = repeat, PresencePenalty = .3f, FrequencyPenalty = .2f, PenaltyLastN = 5 };
            float[] logits = Enumerable.Range(0, length).Select(x => (float)(x % 17 - 8)).ToArray();
            int[] history = { 0, 2, 3, 2, length - 1, 0 };
            float[] penalized = (float[])logits.Clone(), row = (float[])logits.Clone();
            new TokenSampler(config).ApplyPenalties(penalized, history);
            Assert.Equal(Scan(penalized), new TokenSampler(config).Sample(row, history));
            Assert.Equal(logits, row);
        }

        float[] wide = new float[248_320];
        (wide[100], wide[7]) = (100, 2);
        var listed = new TokenSampler(new SamplingConfig { Temperature = 0, FirstTokenAllowList = [4, 7], RepetitionPenalty = 1 });
        Assert.Equal(7, listed.Sample(wide));
        Assert.Equal(100, listed.Sample(wide, new[] { 7 }));
    }
}
