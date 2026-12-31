// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

/// <summary>
/// A sampled draw takes the token whose log weight plus noise is the largest (<see cref="DrawNoise"/>): each token as often as it weighs,
/// one draw whatever the one before it was, and always the one that a drafter of the same distribution proposes under the same noise.
/// </summary>
public sealed class SamplingNoiseTests
{
    private static SamplingConfig Config(int topK = 0, float topP = 1f, float minP = 0f, float temperature = 1f, int seed = 5)
        => new() { Temperature = temperature, TopK = topK, TopP = topP, MinP = minP, RepetitionPenalty = 1f, Seed = seed };

    /// <summary>The chances that a request's settings leave the tokens of a row: top-k, top-p, min-p, then the temperature.</summary>
    private static double[] Chances(float[] row, SamplingConfig config)
    {
        int[] ids = Enumerable.Range(0, row.Length).OrderByDescending(i => row[i]).ToArray();
        if (config.TopK > 0) ids = ids.Take(config.TopK).ToArray();
        double all = ids.Sum(i => Math.Exp(row[i])), cumulative = 0;
        if (config.TopP < 1f) ids = ids.TakeWhile(i => { bool open = cumulative < config.TopP; cumulative += Math.Exp(row[i]) / all; return open; }).ToArray();
        ids = ids.Where(i => Math.Exp(row[i] - row[ids[0]]) >= config.MinP).ToArray();
        var chances = new double[row.Length];
        foreach (int i in ids) chances[i] = Math.Exp(row[i] / config.Temperature);
        double sum = chances.Sum();
        return chances.Select(c => c / sum).ToArray();
    }

    /// <summary>Pearson's statistic of <paramref name="counts"/> against <paramref name="chances"/>, what is expected fewer than ten times
    /// together, must lie within five standard deviations of its mean.</summary>
    private static void AssertDrawnAsWeighed(IReadOnlyList<double> chances, IReadOnlyList<int> counts, string what)
    {
        double draws = counts.Sum(), statistic = 0, fewExpected = 0, fewSeen = 0;
        int cells = 0;
        for (int i = 0; i < chances.Count; i++)
        {
            double expected = chances[i] * draws;
            if (expected == 0) Assert.Equal(0, counts[i]);
            if (expected < 10)
            {
                fewExpected += expected;
                fewSeen += counts[i];
                continue;
            }
            statistic += (counts[i] - expected) * (counts[i] - expected) / expected;
            cells++;
        }
        if (fewExpected >= 10)
        {
            statistic += (fewSeen - fewExpected) * (fewSeen - fewExpected) / fewExpected;
            cells++;
        }
        Assert.True(cells >= 2, what);
        double freedom = cells - 1;
        Assert.True(statistic < freedom + 5 * Math.Sqrt(2 * freedom), $"{what}: {statistic:F1} over {cells} cells");
    }

    /// <summary>A bell of logits: some tokens lead, and behind the 64 best there is a good part of the weight where nothing cuts it off.</summary>
    private static float[] Row(int vocab, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, vocab).Select(_ => (float)(1.5 * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()))).ToArray();
    }

    [Theory]
    [InlineData(12, 0, 1f, 0f, 1f)]        // every token has its own noise
    [InlineData(400, 0, 1f, 0f, 1f)]       // most tokens share one
    [InlineData(400, 0, 1f, 0f, 0.6f)]
    [InlineData(400, 0, 0.9f, 0f, 1f)]
    [InlineData(400, 0, 0.5f, 0f, 1.4f)]
    [InlineData(400, 0, 1f, 0.02f, 0.8f)]
    [InlineData(400, 20, 0.95f, 0f, 1f)]
    [InlineData(400, 150, 1f, 0f, 1f)]
    public void EveryTokenIsDrawnAsOftenAsItWeighs(int vocab, int topK, float topP, float minP, float temperature)
    {
        const int draws = 60_000;
        float[] row = Row(vocab, 3);
        SamplingConfig config = Config(topK, topP, minP, temperature);
        double[] chances = Chances(row, config);
        // One reply's draws one after another, and the first draws of as many replies.
        int[] inOne = new int[vocab], first = new int[vocab];
        var sampler = new TokenSampler(config);
        for (int i = 0; i < draws; i++)
        {
            inOne[sampler.Sample(row)]++;
            first[new TokenSampler(Config(topK, topP, minP, temperature, seed: i)).Sample(row)]++;
        }
        AssertDrawnAsWeighed(chances, inOne, "one reply");
        AssertDrawnAsWeighed(chances, first, "first draws");
    }

    [Fact]
    public void ADrawKnowsNothingOfTheOneBefore()
    {
        float[] row = [0.3f, 1.2f, -0.5f, 0.9f, 0f];
        double[] chances = Chances(row, Config());
        var pairs = new int[25];
        var sampler = new TokenSampler(Config());
        for (int i = 0, last = sampler.Sample(row); i < 80_000; i++)
        {
            int next = sampler.Sample(row);
            pairs[last * 5 + next]++;
            last = next;
        }
        AssertDrawnAsWeighed(Enumerable.Range(0, 25).Select(i => chances[i / 5] * chances[i % 5]).ToArray(), pairs, "pairs");
    }

    /// <summary>A token's noise is always a number, and the same one for the same seed, draw and token.</summary>
    [Fact]
    public void TheNoiseIsFiniteAndItsOwnEverywhere()
    {
        Assert.InRange(DrawNoise.Gumbel(ulong.MaxValue), 36.7, 36.8);
        Assert.InRange(DrawNoise.Gumbel(0), -3.7, -3.6);
        var seen = new HashSet<double>();
        for (ulong seed = 0; seed < 4; seed++)
            for (long draw = 0; draw < 8; draw++)
            {
                var noise = new DrawNoise(seed, draw);
                Assert.True(seen.Add(noise.OfTheRest));
                Assert.InRange(noise.PlaceInTheRest, 0, 1 - 1e-16);
                for (int id = 0; id < 500; id++) Assert.True(seen.Add(noise.Of(id)));
                Assert.Equal(new DrawNoise(seed, draw).Of(77), noise.Of(77));
            }
        // Its mean and variance are the Gumbel distribution's: 0.5772 and pi^2 / 6.
        double mean = seen.Average();
        Assert.InRange(mean, 0.55, 0.60);
        Assert.InRange(seen.Average(v => (v - mean) * (v - mean)), 1.58, 1.71);
    }

    private const int Vocab = 700, Positions = 9, Width = 16;

    /// <summary>A drafter's lattice and the target it is drafted for: the row of a position after one of the candidates before it.</summary>
    private static (DraftLattice Lattice, Func<int, int, float[]> Row) DrafterAndTarget(Random rng, bool transitions)
    {
        float Score() => (float)(rng.NextDouble() * 5 - 2.5);
        int[] candidates = Enumerable.Range(0, Positions).SelectMany(_ => Enumerable.Range(0, Vocab).OrderBy(_ => rng.Next()).Take(Width)).ToArray();
        float[] unary = Enumerable.Range(0, Positions * Width).Select(_ => Score()).ToArray();
        float[]? first = transitions ? Enumerable.Range(0, Width).Select(_ => Score()).ToArray() : null;
        float[]? after = transitions ? Enumerable.Range(0, (Positions - 1) * Width * Width).Select(_ => Score()).ToArray() : null;
        return (new DraftLattice(Positions, Width, candidates, unary, first, after), (position, previous) =>
        {
            var row = Enumerable.Repeat(float.NegativeInfinity, Vocab).ToArray();
            for (int c = 0; c < Width; c++)
                row[candidates[position * Width + c]] = unary[position * Width + c]
                    + (!transitions ? 0f : position == 0 ? first![c] : after![((position - 1) * Width + previous) * Width + c]);
            return row;
        });
    }

    /// <summary>The drafter that knows the target's distribution, and the noise of the draws, proposes what is drawn, at every temperature.</summary>
    [Theory]
    [InlineData(1f, false)]
    [InlineData(1f, true)]
    [InlineData(0.6f, true)]
    [InlineData(1.7f, true)]
    public void ADrafterOfTheTargetsDistributionProposesWhatIsDrawn(float temperature, bool transitions)
    {
        var rng = new Random(17);
        var sampler = new TokenSampler(Config(temperature: temperature));
        int notTheLikeliest = 0;
        for (int block = 0; block < 60; block++)
        {
            (DraftLattice lattice, Func<int, int, float[]> row) = DrafterAndTarget(rng, transitions);
            var proposed = new int[Positions];
            var confidence = new float[Positions];
            Assert.Equal(Positions, lattice.Under(sampler.NextDraws, 1f, 1f).Chain(proposed, confidence));
            for (int e = 0, previous = 0; e < Positions; e++)
            {
                float[] logits = row(e, previous);
                Assert.Equal(proposed[e], sampler.Sample(logits));
                if (proposed[e] != TokenSampler.FirstLargest(logits)) notTheLikeliest++;
                previous = Enumerable.Range(0, Width).First(c => lattice.Token(e, c) == proposed[e]);
            }
        }
        Assert.InRange(notTheLikeliest, 60, 60 * Positions - 60);   // (some draws are the likeliest token, some are not)
    }

    [Fact]
    public void GreedyDrawsLeaveTheLatticeAsItIs()
    {
        DraftLattice lattice = DrafterAndTarget(new Random(3), transitions: true).Lattice;
        Assert.Same(lattice, lattice.Under(new TokenSampler(Config(temperature: 0f)).NextDraws));
        Assert.Same(lattice, lattice.Under(default));
    }

    /// <summary>A drafter whose distribution is only near the target's proposes what is drawn more often with the noise than without it, the more
    /// often the nearer it is, and one that knows little of it hardly less often.</summary>
    [Theory]
    [InlineData(0.5f, 1f, 1.4)]
    [InlineData(1f, 1f, 1.3)]
    [InlineData(1f, 0.7f, 1.2)]
    [InlineData(4f, 1f, 1.0)]
    public void ADrafterNearTheTargetsDistributionProposesWhatIsDrawnMoreOften(float error, float temperature, double times)
    {
        var rng = new Random(23);
        float Normal() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        var sampler = new TokenSampler(Config(temperature: temperature));
        int under = 0, likeliest = 0;
        for (int block = 0; block < 2_000; block++)
        {
            // The target's scores, and the drafter's: the target's with an error each. A tenth of the weight lies outside the candidates.
            int[] candidates = Enumerable.Range(0, Positions).SelectMany(_ => Enumerable.Range(0, Vocab).OrderBy(_ => rng.Next()).Take(Width)).ToArray();
            float[] target = Enumerable.Range(0, Positions * Width).Select(_ => 2f * Normal()).ToArray();
            var lattice = new DraftLattice(Positions, Width, candidates, target.Select(t => t + error * Normal()).ToArray(), null, null);
            int[] with = new int[Positions], without = new int[Positions];
            var confidence = new float[Positions];
            lattice.Under(sampler.NextDraws).Chain(with, confidence);
            lattice.Chain(without, confidence);
            for (int e = 0; e < Positions; e++)
            {
                var row = Enumerable.Repeat(float.NegativeInfinity, Vocab).ToArray();
                double weight = 0;
                for (int c = 0; c < Width; c++)
                {
                    row[candidates[e * Width + c]] = target[e * Width + c];
                    weight += Math.Exp(target[e * Width + c] / temperature);
                }
                row[Array.IndexOf(row, float.NegativeInfinity)] = (float)(temperature * Math.Log(weight / 9));
                int token = sampler.Sample(row);
                if (with[e] == token) under++;
                if (without[e] == token) likeliest++;
            }
        }
        Assert.True(under > times * likeliest, $"{under} proposals drawn under the noise, {likeliest} of the likeliest");
    }
}
