// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed partial class MetalStepKernelTests
{
    /// <summary>The router of a step of few rows whose experts are the device's (<see cref="GraphFusion.MoeSelect"/> with
    /// <see cref="GraphMoeRoutingParams.DeviceRoutes"/>; its own ops return NaN here): the picks by the exact logits, a tie to the lower expert, their weights
    /// to F32's precision, and a row's bits the same beside other rows, for every gating, bias and shape of a router that the node takes, and also where
    /// the dense products of so many rows are the kernels' own.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(3072, 512, 10, GraphMoeGating.Sigmoid, 1, true, 1f)]        // Mistral 5's
    [InlineData(256, 512, 10, GraphMoeGating.Sigmoid, 2, true, 1.5f)]
    [InlineData(1024, 128, 8, GraphMoeGating.Softmax, 0, true, 1f)]
    [InlineData(2048, 256, 6, GraphMoeGating.Softmax, 1, false, 2.5f)]
    [InlineData(512, 300, 1, GraphMoeGating.Softmax, 2, true, 1f)]
    [InlineData(32, 1024, 32, GraphMoeGating.SqrtSoftplus, 1, true, 1f)]
    [InlineData(1000, 4, 4, GraphMoeGating.Sigmoid, 0, false, 1f)]
    public void AFewRowsRouterIsOneNode(int width, int experts, int routes, GraphMoeGating gating, int biased, bool normalize, float scale)
    {
        const int pool = 64;
        const double least = 6.103515625e-5;
        var rng = new Random(width + experts);
        float[] router = Normal(rng, width * experts, 1 / Math.Sqrt(width)), bias = Normal(rng, experts, 0.3), x = Normal(rng, width * pool);
        if (experts > 4)
        {
            // Experts that weigh the same whatever the row; one whose logit is far out.
            foreach ((int from, int to) in new[] { (3, 7), (3, experts - 1), (experts / 2, experts / 2 + 1) })
            {
                router.AsSpan(from * width, width).CopyTo(router.AsSpan(to * width));
                bias[to] = bias[from];
            }
        }
        Array.Clear(x, 5 * width, width);                                                                     // a row that every expert weighs the same in
        for (int k = 0; k < width; k++) (x[6 * width + k], x[9 * width + k]) = (x[6 * width + k] * 40, x[9 * width + k] * 1e-4f);
        double Score(double logit) => gating switch
        {
            GraphMoeGating.Sigmoid => 1 / (1 + Math.Exp(-logit)),
            GraphMoeGating.SqrtSoftplus => Math.Sqrt(logit > 700 ? logit : Math.Log(1 + Math.Exp(logit))),
            _ => logit,
        };
        (double[] Rank, double[] Scores) Exact(int row)
        {
            double[] logits = Enumerable.Range(0, experts).Select(e => Enumerable.Range(0, width).Sum(k => (double)router[e * width + k] * x[row * width + k])).ToArray(), scores = [.. logits.Select(Score)];
            if (gating == GraphMoeGating.Softmax)
            {
                double most = logits.Max(), all = logits.Sum(l => Math.Exp(l - most));
                scores = [.. logits.Select(l => Math.Exp(l - most) / all)];
            }
            return ([.. Enumerable.Range(0, experts).Select(e => biased == 2 ? logits[e] + bias[e] : scores[e] + (biased == 1 ? bias[e] : 0))], scores);
        }

        (double[] Rank, double[] Scores)[] exact = [.. Enumerable.Range(0, pool).Select(Exact)];
        var rows = new (float[] Picks, float[] Weights)[pool];
        long undeclared = GgmlMetalStepKernels.Encoder.Undeclared;
        foreach ((int on, int[] window) in new (int, int[])[]
        {
            (GgmlMetalStepKernels.Experts, [0, 5]), (GgmlMetalStepKernels.Experts, [6, 9]), (GgmlMetalStepKernels.Experts, [3, 4, 5, 6, 7, 8, 9, 0]),
            (GgmlMetalStepKernels.Experts, [.. Enumerable.Range(20, 9)]), (GgmlMetalStepKernels.Experts, [.. Enumerable.Range(0, pool)]),
            (GgmlMetalStepKernels.All, [2, 5, 6]), (GgmlMetalStepKernels.All, [.. Enumerable.Range(1, 17)]), (GgmlMetalStepKernels.All, [.. Enumerable.Range(0, pool)]),
        })
        {
            using var parts = new MetalStepParts(on);
            long before = GgmlMetalStepKernels.Routers;
            float[][] o = Step([(GraphFormat.F32, [width, experts], router), (GraphFormat.F32, [experts], bias)], [([width, window.Length], [.. window.SelectMany(t => x[(t * width)..((t + 1) * width)])])],
                (g, w, i) =>
                {
                    int logits = g.Op(GraphOp.MulMat, w[0], i[0]);
                    g.BeginFused(GraphFusion.MoeSelect, biased != 0 ? [logits, w[1]] : [logits], [routes, normalize ? 1 : 0, (long)gating, biased, 0, 1], [scale]);
                    int none = g.Op(GraphOp.Scale, [logits], default, [float.NaN]);
                    int picks = g.Op(GraphOp.TopK, [none], [routes]), weights = g.Op(GraphOp.GetRows, g.Op(GraphOp.Reshape, [none], [1, experts, window.Length]), picks);
                    g.EndFused([picks, weights]);
                    return [(picks, (long)routes * window.Length), (weights, (long)routes * window.Length)];
                });
            Assert.Equal(before + 1, GgmlMetalStepKernels.Routers);
            for (int t = 0; t < window.Length; t++)
            {
                (float[] picks, float[] weights) = (o[0][(t * routes)..((t + 1) * routes)], o[1][(t * routes)..((t + 1) * routes)]);
                (double[] rank, double[] scores) = exact[window[t]];
                Assert.Equal(routes, picks.Distinct().Count());
                Assert.All(picks, p => Assert.InRange(p, 0, experts - 1));
                double sum = picks.Sum(p => scores[(int)p]), over = normalize ? Math.Max(sum, least) : 1;
                double[] order = [.. rank.OrderByDescending(v => v)];
                double near = 2e-6 * Math.Max(1, rank.Max(Math.Abs));
                for (int r = 0; r < routes; r++)
                {
                    int expert = (int)picks[r];
                    Assert.True(Math.Abs(rank[expert] - order[r]) <= near, $"row {window[t]}, route {r}: expert {expert} of rank {rank[expert]:R}, not {order[r]:R}");
                    if (r > 0 && rank[expert] == rank[(int)picks[r - 1]]) Assert.True(picks[r - 1] < expert, $"row {window[t]}: expert {expert} behind {picks[r - 1]} of the same rank");
                    double weight = scores[expert] / over * scale;
                    Assert.True(Math.Abs(weights[r] - weight) <= 1e-5 * Math.Abs(weight) + 1e-12, $"row {window[t]}, expert {expert}: {weights[r]:R}, not {weight:R}");
                }
                (float[] Picks, float[] Weights) first = rows[window[t]].Picks == null ? rows[window[t]] = (picks, weights) : rows[window[t]];
                Assert.Equal(first.Picks, picks);
                Assert.True(first.Weights.AsSpan().SequenceEqual(weights), $"row {window[t]} weighs its experts otherwise in a step of {window.Length} rows");
            }
        }
        Assert.Equal(undeclared, GgmlMetalStepKernels.Encoder.Undeclared);
    }

    /// <summary>What the node leaves to ggml's ops: routes that the host reads or that are given, a router held in another format, more rows or experts than a
    /// simdgroup holds, and everything while the kernels are off.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void OtherRoutersStayGgmls()
    {
        const int width = 64;
        long Routers(int experts, int rows, long[] ip, int format = GraphFormat.F32, int parts = GgmlMetalStepKernels.Experts)
        {
            using var _ = new MetalStepParts(parts);
            long before = GgmlMetalStepKernels.Routers;
            float[][] o = Step([(format, [width, experts], Weights(format, width, experts, 0.1, 1))], [([width, rows], Normal(new Random(2), width * rows))], (g, w, i) =>
            {
                int logits = g.Op(GraphOp.MulMat, w[0], i[0]);
                g.BeginFused(GraphFusion.MoeSelect, [logits], ip, [1f]);
                int scores = g.Op(GraphOp.Sigmoid, logits), picks = g.Op(GraphOp.TopK, [scores], [4]), weights = g.Op(GraphOp.GetRows, g.Op(GraphOp.Reshape, [scores], [1, experts, rows]), picks);
                g.EndFused([picks, weights]);
                return [(g.Op(GraphOp.Cont, [picks]), 4L * rows), (weights, 4L * rows)];
            });
            Assert.All(o[0], p => Assert.InRange(p, 0, experts - 1));
            Assert.All(o[1], v => Assert.InRange(v, 0f, 1f));
            return GgmlMetalStepKernels.Routers - before;
        }
        long[] device = [4, 0, (long)GraphMoeGating.Sigmoid, 0, 0, 1], host = [4, 0, (long)GraphMoeGating.Sigmoid, 0, 0, 0];
        Assert.Equal(1, Routers(64, 3, device));
        Assert.Equal(0, Routers(64, 3, host));
        Assert.Equal(0, Routers(64, 3, host[..5]));
        Assert.Equal(0, Routers(64, 3, [4, 0]));                                    // a softmax router's region, as other models have it
        Assert.Equal(0, Routers(64, 1, device));                                    // (one row's runs beside that row's products)
        Assert.Equal(1, Routers(64, 2, device));
        Assert.Equal(0, Routers(64, 65, device));
        Assert.Equal(0, Routers(1028, 3, device));
        Assert.Equal(0, Routers(66, 3, device));                                    // (its product takes four experts at a time)
        Assert.Equal(0, Routers(64, 3, device, format: GraphFormat.F16));
        Assert.Equal(0, Routers(64, 3, device, parts: GgmlMetalStepKernels.All & ~GgmlMetalStepKernels.Experts));
    }

    /// <summary>A Q8_0 matrix whose product with rows leaves them about as large as they were.</summary>
    private static byte[] Even(int width, int seed) => new MetalPromptExpertTests.Blocks(seed, Q8, width, width, 5.8 * 16 / Math.Sqrt(width)).Raw;

    /// <summary>The kernels of a graph run in phases (tsg_metal_encoder.h): two chains of products that need nothing of each other share theirs, in whatever order
    /// their nodes come, and a chain has one for each product.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void KernelsThatNeedNothingOfEachOtherShareAPhase()
    {
        const int width = 256, rows = 4, length = 5;
        byte[] matrix = Even(width, 71);
        float[] x = Normal(new Random(72), width * rows), z = Normal(new Random(73), width * rows);
        (long, long) Phases(Func<GraphProgramBuilder, int, int[], int[]> emit)
        {
            using var parts = new MetalStepParts(GgmlMetalStepKernels.Dense);
            (long kernels, long phases, long undeclared) = GgmlMetalStepKernels.Encoder;
            Step([(Q8, [width, width], matrix)], [([width, rows], x), ([width, rows], z)], (g, w, i) => [.. emit(g, w[0], i).Select(n => (n, (long)width * rows))]);   // (outputs have memory of their own)
            (long Kernels, long Phases, long Undeclared) after = GgmlMetalStepKernels.Encoder;
            Assert.Equal(undeclared, after.Undeclared);
            return (after.Kernels - kernels, after.Phases - phases);
        }
        int[] Chain(GraphProgramBuilder g, int w, int from)
        {
            var made = new int[length];
            for (int i = 0; i < length; i++) from = made[i] = g.Op(GraphOp.MulMat, w, from);
            return made;
        }
        Assert.Equal((length, length), Phases((g, w, i) => Chain(g, w, i[0])));
        Assert.Equal((2 * length, length), Phases((g, w, i) => [.. Chain(g, w, i[0]), .. Chain(g, w, i[1])]));
        // (By turns, the second chain's first product writes where the first one's input was: a phase later.)
        Assert.Equal((2 * length, length + 1), Phases((g, w, i) =>
        {
            var made = new List<int>();
            (int a, int b) = (i[0], i[1]);
            for (int k = 0; k < length; k++) made.AddRange([a = g.Op(GraphOp.MulMat, w, a), b = g.Op(GraphOp.MulMat, w, b)]);
            return [.. made];
        }));
        Assert.Equal((length, 1), Phases((g, w, i) => [.. Enumerable.Range(0, length).Select(_ => g.Op(GraphOp.MulMat, w, i[0]))]));
        // One product reads what both chains made: it waits for the longer of them.
        Assert.Equal((length + 2, length + 1), Phases((g, w, i) =>
        {
            int[] a = Chain(g, w, i[0]);
            int b = g.Op(GraphOp.MulMat, w, i[1]);
            return [.. a, b, g.Op(GraphOp.MulMat, w, g.Op(GraphOp.Reshape, [a[^1]], [width, rows]))];
        }));
    }

    /// <summary>Whatever the order in which they run, and wherever the graph's allocator lets one product write into memory that another has done with, each has the
    /// bits of the product run alone: random trees of products, chains longer than the phases that stay open, and steps with ops of ggml's between them.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(1, 60, 0)]
    [InlineData(2, 60, 7)]
    [InlineData(3, 160, 0)]
    [InlineData(4, 160, 29)]
    [InlineData(-1, 90, 0)]         // two chains, one behind the other
    [InlineData(-2, 90, 11)]        // the same by turns
    public void ProductsKeepTheirBitsInWhateverOrderTheyRun(int seed, int count, int ggmlEvery)
    {
        const int width = 256, rows = 3;
        byte[][] matrices = [Even(width, 81), Even(width, 82), Even(width, 83)];
        float[] x = Normal(new Random(84), width * rows);
        var rng = new Random(Math.Abs(seed));
        // Each product reads the input (-1) or an earlier product's rows.
        int[] parent = [.. Enumerable.Range(0, count).Select(i => seed switch { -1 => i % (count / 2) == 0 ? -1 : i - 1, -2 => i < 2 ? -1 : i - 2, _ => rng.Next(Math.Max(-1, i - 24), i) })];
        int[] matrix = [.. parent.Select(_ => rng.Next(matrices.Length))];
        bool Doubled(int i) => ggmlEvery > 0 && i % ggmlEvery == ggmlEvery - 1;     // its rows go through an op of ggml's first, which ends the encoder
        using var parts = new MetalStepParts(GgmlMetalStepKernels.Dense);
        var alone = new float[count][];
        for (int i = 0; i < count; i++)
        {
            float[] from = parent[i] < 0 ? x : alone[parent[i]];
            if (Doubled(i)) from = Array.ConvertAll(from, v => 1.5f * v);
            alone[i] = Step([(Q8, [width, width], matrices[matrix[i]])], [([width, rows], from)], (g, w, r) => [(g.Op(GraphOp.MulMat, w[0], r[0]), (long)width * rows)])[0];
        }
        int[] kept = [.. Enumerable.Range(0, count).Where(i => i == count - 1 || rng.Next(6) == 0)];
        (long kernels, long phases, long undeclared) = GgmlMetalStepKernels.Encoder;
        float[][] together = Step([.. matrices.Select(m => (Q8, new long[] { width, width }, (Array)m))], [([width, rows], x)], (g, w, r) =>
        {
            var node = new int[count];
            for (int i = 0; i < count; i++)
            {
                int from = parent[i] < 0 ? r[0] : node[parent[i]];
                if (Doubled(i)) from = g.Op(GraphOp.Scale, [from], default, [1.5f]);
                node[i] = g.Op(GraphOp.MulMat, w[matrix[i]], from);
            }
            return [.. kept.Select(i => (node[i], (long)width * rows))];
        });
        (long Kernels, long Phases, long Undeclared) after = GgmlMetalStepKernels.Encoder;
        Assert.Equal(undeclared, after.Undeclared);
        output.WriteLine($"{after.Kernels - kernels} kernels in {after.Phases - phases} phases");
        for (int k = 0; k < kept.Length; k++)
        {
            Assert.All(alone[kept[k]], v => Assert.True(float.IsFinite(v)));
            Assert.True(alone[kept[k]].AsSpan().SequenceEqual(together[k]), $"product {kept[k]} of {count}");
        }
    }
}
