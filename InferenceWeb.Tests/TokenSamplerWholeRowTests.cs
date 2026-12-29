// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
namespace InferenceWeb.Tests;

/// <summary>
/// A draw without a top-k reads the best of the row only as far as top-p, min-p or the draw itself reaches, where it had ordered
/// every token id first. It draws the token that did, whatever the mass looks like: on a few ids, over thousands, over the whole
/// row, with most of it masked, or with values that are not numbers.
/// </summary>
public sealed class TokenSamplerWholeRowTests
{
    /// <summary>The draw as it was: every id ordered, then top-p, min-p, temperature and the draw over what is left.</summary>
    private static int Oracle(float[] logits, SamplingConfig config, Random rng)
    {
        var scores = (float[])logits.Clone();
        int[] ids = Enumerable.Range(0, scores.Length).ToArray();
        Array.Sort(ids, Comparer<int>.Create((a, b) => scores[b].CompareTo(scores[a])));
        float max = scores[ids[0]];
        if (config.TopP < 1f)
        {
            double all = ids.Sum(i => Math.Exp(scores[i] - max));
            if (!(all > 0)) return ids[0];
            double cumulative = 0;
            int keep = 0;
            while (keep < ids.Length && cumulative < config.TopP) cumulative += Math.Exp(scores[ids[keep++]] - max) / all;
            ids = ids[..keep];
        }
        if (config.MinP > 0f)
        {
            int keep = 1;
            while (keep < ids.Length && Math.Exp(scores[ids[keep]] - max) >= config.MinP) keep++;
            ids = ids[..keep];
        }
        if (ids.Length == 1) return ids[0];
        foreach (int i in ids) scores[i] *= 1f / config.Temperature;
        max = scores[ids[0]];
        double sum = ids.Sum(i => Math.Exp(scores[i] - max));
        if (!(sum > 0)) return ids[0];
        double r = rng.NextDouble() * sum, at = 0;
        foreach (int i in ids)
        {
            at += Math.Exp(scores[i] - max);
            if (r <= at) return i;
        }
        return ids[^1];
    }

    /// <summary>A row of distinct values (equal ones have no order to agree on): a bell of the given width with a few leaders.</summary>
    private static float[] Row(Random rng, int vocab, string shape)
    {
        double width = shape switch { "peaked" => 2.5, "spread" => 1.0, "flat" => 0.05, _ => 2.0 };
        var seen = new HashSet<float>();
        var row = new float[vocab];
        for (int i = 0; i < vocab; i++)
        {
            float v;
            do v = (float)(width * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
            while (!seen.Add(v));
            row[i] = v;
        }
        if (shape is "peaked" or "masked")
            for (int i = 0; i < 6; i++) row[rng.Next(vocab)] = 14f + (float)rng.NextDouble() * 4;
        if (shape == "masked")
            for (int i = 0; i < vocab; i++)
                if (i % 997 != 0) row[i] = float.NegativeInfinity;
        return row;
    }

    [Theory]
    [InlineData(0.9f, 0f, 0.7f)]
    [InlineData(0.5f, 0f, 1f)]
    [InlineData(0.999f, 0f, 1.3f)]
    [InlineData(0.95f, 0.05f, 0.8f)]
    [InlineData(1f, 0.05f, 0.8f)]
    [InlineData(1f, 0.0001f, 1f)]
    [InlineData(1f, 0f, 0.7f)]
    [InlineData(1f, 0f, 1f)]
    [InlineData(1f, 0f, 2f)]
    public void TheDrawIsTheOrderedRows(float topP, float minP, float temperature)
    {
        foreach (int vocab in new[] { 40, 300, 5000, 80_000 })
            foreach (string shape in new[] { "peaked", "spread", "flat", "masked" })
            {
                int draws = vocab > 10_000 ? 4 : 25;
                var config = new SamplingConfig { Temperature = temperature, TopK = 0, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = 11 };
                var sampler = new TokenSampler(config);
                var oracle = new Random(11);
                var rng = new Random(vocab);
                for (int draw = 0; draw < draws; draw++)
                {
                    float[] row = Row(rng, vocab, shape), before = (float[])row.Clone();
                    int expected = Oracle(row, config, oracle), drawn = sampler.Sample(row);
                    Assert.True(expected == drawn, $"{shape} row of {vocab}, draw {draw}: {drawn} drawn, {expected} by the ordered row");
                    Assert.Equal(before, row);
                }
            }
    }

    [Theory]
    [InlineData(0.9f, 0f)]
    [InlineData(1f, 0.05f)]
    [InlineData(1f, 0f)]
    public void AValueThatIsNotANumberIsNeverDrawn(float topP, float minP)
    {
        var sampler = new TokenSampler(new SamplingConfig { Temperature = 1f, TopK = 0, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = 3 });
        var rng = new Random(5);
        foreach (int at in new[] { 0, 5, 299 })
        {
            float[] row = Row(rng, 300, "peaked");
            row[at] = float.NaN;
            Assert.NotEqual(at, sampler.Sample(row));
        }
    }

    /// <summary>A temperature that takes the scores out of what a float holds draws the best token.</summary>
    [Theory]
    [InlineData(0.9f, 0f)]
    [InlineData(1f, 0.05f)]
    [InlineData(1f, 0f)]
    public void ATemperatureNextToNothingDrawsTheBestToken(float topP, float minP)
    {
        foreach (float temperature in new[] { 1e-30f, 5e-38f, 1e-38f, float.Epsilon })
        {
            var sampler = new TokenSampler(new SamplingConfig { Temperature = temperature, TopK = 0, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = 3 });
            foreach (string shape in new[] { "peaked", "spread" })
                foreach (float offset in new[] { 0f, -50f })
                {
                    float[] row = Row(new Random(5), 5000, shape);
                    for (int i = 0; i < row.Length; i++) row[i] += offset;
                    Assert.Equal(TokenSampler.FirstLargest(row), sampler.Sample(row));
                }
        }
    }

    /// <summary>A min-p nothing reaches keeps the best token, as with a top-k.</summary>
    [Fact]
    public void AMinPAboveOneKeepsTheBestToken()
    {
        var sampler = new TokenSampler(new SamplingConfig { Temperature = 1f, TopK = 0, TopP = 1f, MinP = 1.5f, RepetitionPenalty = 1f, Seed = 3 });
        float[] row = Row(new Random(5), 300, "spread");
        Assert.Equal(TokenSampler.FirstLargest(row), sampler.Sample(row));
    }

    [Fact]
    public void TheRowsMassIsTheSumOfItsExponentials()
    {
        var rng = new Random(9);
        foreach (int length in new[] { 1, 7, 64, 1003 })
        {
            // From the largest itself down to values whose exponential is nothing, and masked ones.
            var scores = new float[length];
            for (int i = 0; i < length; i++)
                scores[i] = rng.Next(10) == 0 ? float.NegativeInfinity : 20f - (float)(rng.NextDouble() * (rng.Next(4) == 0 ? 2000 : 60));
            scores[rng.Next(length)] = 20f;
            double expected = scores.Sum(v => Math.Exp(v - 20f));
            Assert.Equal(expected, TokenSampler.SumOfExp(scores, 20f), expected * 1e-13);
            scores[rng.Next(length)] = float.NaN;
            Assert.True(double.IsNaN(TokenSampler.SumOfExp(scores, 20f)));
        }
        Assert.True(double.IsNaN(TokenSampler.SumOfExp(new[] { 1f, float.PositiveInfinity, 2f, 3f, 4f, 5f, 6f, 7f, 8f }, float.PositiveInfinity)));
    }
}
