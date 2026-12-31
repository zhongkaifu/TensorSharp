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
    /// <summary>The draw by its rule: every id ordered, then top-p, min-p, temperature, and of what is left the largest log weight plus
    /// noise, the 64 best with a noise each and all others with one together and a place among them.</summary>
    private static int Oracle(float[] logits, SamplingConfig config, DrawNoise noise)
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
        if (!(ids.Sum(i => Math.Exp(scores[i] - max)) > 0)) return ids[0];
        int[] rest = ids.Skip(64).ToArray();
        double behind = rest.Sum(i => Math.Exp(scores[i] - max));
        int best = ids.Take(64).MaxBy(i => scores[i] - max + noise.Of(i));
        if (!(behind > 0) || scores[best] - max + noise.Of(best) > Math.Log(behind) + noise.OfTheRest) return best;
        double place = noise.PlaceInTheRest * behind;
        foreach (int i in rest)
            if ((place -= Math.Exp(scores[i] - max)) < 0) return i;
        return rest[^1];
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
        foreach (int vocab in new[] { 5, 40, 300, 5000, 80_000 })
            foreach (string shape in new[] { "peaked", "spread", "flat", "masked" })
            {
                int draws = vocab > 10_000 ? 4 : 25;
                var config = new SamplingConfig { Temperature = temperature, TopK = 0, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = 11 };
                var sampler = new TokenSampler(config);
                var rng = new Random(vocab);
                for (int draw = 0; draw < draws; draw++)
                {
                    float[] row = Row(rng, vocab, shape), before = (float[])row.Clone();
                    int expected = Oracle(row, config, sampler.DrawsFrom(draw).After(0)), drawn = sampler.Sample(row);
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

    /// <summary>A top-k of the whole vocabulary or more, or below zero, is none.</summary>
    [Theory]
    [InlineData(0.9f, 0f)]
    [InlineData(1f, 0.05f)]
    [InlineData(1f, 0f)]
    public void ATopKOfTheWholeRowIsNone(float topP, float minP)
    {
        const int vocab = 4_099;
        foreach (int topK in new[] { vocab, vocab + 1, -1 })
        {
            TokenSampler Sampler(int k) => new(new SamplingConfig { Temperature = 1f, TopK = k, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = 8 });
            TokenSampler none = Sampler(0), all = Sampler(topK);
            var rng = new Random(3);
            for (int draw = 0; draw < 12; draw++)
            {
                float[] row = Row(rng, vocab, "peaked");
                Assert.Equal(none.Sample(row), all.Sample(row));
            }
        }
    }

    /// <summary>Rows without a distribution give their largest: one score, infinite ones, everything masked, or a NaN in front.</summary>
    [Theory]
    [InlineData(0.9f, 0f)]
    [InlineData(0.9f, 0.05f)]
    [InlineData(1f, 0.05f)]
    [InlineData(1f, 0f)]
    public void ARowWithoutADistributionGivesItsLargest(float topP, float minP)
    {
        const float inf = float.PositiveInfinity, nan = float.NaN;
        int Draw(params float[] row) => new TokenSampler(
            new SamplingConfig { Temperature = 1f, TopK = 0, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = 1 }).Sample(row);
        Assert.Equal(0, Draw(3f));
        Assert.Equal(1, Draw(1f, inf, 2f, -inf));
        Assert.Equal(2, Draw(-inf, -inf, 1f, -inf));
        Assert.Equal(1, Draw(nan, 50f, 1f, 2f));
        Assert.Equal(3, Draw(nan, nan, 1f, 80f, 2f));
        // The same behind a row long enough for the best to be selected, with the NaN among the values that the selection begins with.
        float[] row = Row(new Random(5), 5000, "spread");
        row[4321] = 60f;
        foreach (int at in new[] { 0, 7, 63, 4999 })
        {
            float kept = row[at];
            row[at] = nan;
            Assert.Equal(4321, Draw(row));
            row[at] = kept;
        }
    }

    /// <summary>Of equal scores a seed draws the same token in every run, and each of them has its share.</summary>
    [Fact]
    public void EqualScoresAreDrawnAlike()
    {
        var row = new float[300];
        Array.Fill(row, -30f);
        int[] best = [7, 130, 131, 290];
        foreach (int id in best) row[id] = 4f;
        var drawn = new Dictionary<int, int>();
        for (int seed = 0; seed < 256; seed++)
        {
            int Draw() => new TokenSampler(new SamplingConfig { Temperature = 1f, TopK = 0, TopP = 1f, MinP = 0.5f, RepetitionPenalty = 1f, Seed = seed }).Sample((float[])row.Clone());
            int id = Draw();
            Assert.Equal(id, Draw());
            drawn[id] = drawn.GetValueOrDefault(id) + 1;
        }
        Assert.Equal(best, drawn.Keys.Order());
        Assert.All(drawn.Values, times => Assert.InRange(times, 40, 90));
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
    /// <summary>A share past the sum of the parts (the row's sum rounds differently): the last token that has a part, not one a grammar masked.</summary>
    [Theory]
    [InlineData(6)]
    [InlineData(5000)]
    public void TheEndOfTheSumIsATokenOfTheDistribution(int vocab)
    {
        var row = Enumerable.Repeat(float.NegativeInfinity, vocab).ToArray();
        (row[1], row[3], row[4]) = (2f, 3f, 1f);
        var sampler = new TokenSampler(new SamplingConfig { Temperature = 1f });
        double sum = 1 + Math.Exp(-1) + Math.Exp(-2);
        Assert.Equal(new[] { 3, 1, 4, 4 }, new[] { 0.5, 1.2, sum - 1e-6, sum * (1 + 1e-12) }.Select(share => sampler.AtShare(row, 3f, share)));
    }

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
