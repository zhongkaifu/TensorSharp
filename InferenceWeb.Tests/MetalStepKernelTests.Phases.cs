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
        const int width = 256, rows = 4, length = 8;
        byte[] matrix = Even(width, 71);
        float[] x = Normal(new Random(72), width * rows), z = Normal(new Random(73), width * rows);
        (long, long) Phases(Func<GraphProgramBuilder, int, int[], int[]> emit, bool experts = false)
        {
            using var parts = new MetalStepParts(experts ? WithExperts : GgmlMetalStepKernels.Dense);
            long layer = experts ? ExpertsAlone().Kernels : 0;   // (which are done before a chain is)
            (long kernels, long phases, long undeclared) = GgmlMetalStepKernels.Encoder;
            (int, long[], Array)[] weights = [(Q8, [width, width], matrix)];
            (long[], float[])[] inputs = [([width, rows], x), ([width, rows], z)];
            (int, long)[] Emit(GraphProgramBuilder g, int[] w, int[] i) => [.. emit(g, w[0], i).Select(n => (n, (long)width * rows))];   // (outputs have memory of their own)
            _ = experts ? StepWithExperts(weights, inputs, Emit) : Step(weights, inputs, Emit);
            (long Kernels, long Phases, long Undeclared) after = GgmlMetalStepKernels.Encoder;
            Assert.Equal(undeclared, after.Undeclared);
            return (after.Kernels - kernels - layer, after.Phases - phases);
        }
        int[] Chain(GraphProgramBuilder g, int w, int from)
        {
            var made = new int[length];
            for (int i = 0; i < length; i++) from = made[i] = g.Op(GraphOp.MulMat, w, from);
            return made;
        }
        Assert.Equal((length, length), Phases((g, w, i) => Chain(g, w, i[0])));
        Assert.Equal((2 * length, length), Phases((g, w, i) => [.. Chain(g, w, i[0]), .. Chain(g, w, i[1])]));
        // By turns, the second chain's first product writes where the first one's input was, a phase later; in a step whose kernels are to run beside those of
        // routed experts, the memory of a result that was read waits a while for its next one.
        int[] Turns(GraphProgramBuilder g, int w, int[] i)
        {
            var made = new List<int>();
            (int a, int b) = (i[0], i[1]);
            for (int k = 0; k < length; k++) made.AddRange([a = g.Op(GraphOp.MulMat, w, a), b = g.Op(GraphOp.MulMat, w, b)]);
            return [.. made];
        }
        Assert.Equal((2 * length, length + 1), Phases(Turns));
        Assert.Equal((2 * length, length), Phases(Turns, experts: true));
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
        bool Doubled(int i) => ggmlEvery > 0 && i % ggmlEvery == ggmlEvery - 1;     // its rows go through an op of ggml's first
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

    private static ushort[] Halves(float[] values) => Array.ConvertAll(values, v => BitConverter.HalfToUInt16Bits((System.Half)v));

    private const int WithExperts = GgmlMetalStepKernels.Dense | GgmlMetalStepKernels.Experts;

    /// <summary><see cref="Step"/> beside a layer of routed experts of <paramref name="rows"/> rows, which nothing else reads: ggml's ops share the phases of
    /// TensorSharp's own nodes in a step that has one of few rows (<see cref="OnlyAStepOfFewRowsWithExpertsRunsGgmlsOpsInThePhases"/>).</summary>
    private static float[][] StepWithExperts((int Format, long[] Ne, Array Data)[] weights, (long[] Ne, float[] Data)[] inputs,
        Func<GraphProgramBuilder, int[], int[], (int Node, long Floats)[]> emit, Action<IGraphPlan> ran = null, int states = 0, int rows = 1)
    {
        const int hidden = 512, inner = 512, experts = 8, routes = 2, iq2xxs = 16, iq2s = 22, own = 4;   // ggml_type
        const float limit = 4;
        int[] picks = [.. Enumerable.Range(0, routes * rows).Select(i => (3 * (i / routes) + 5 * (i % routes)) % experts)];
        (int, long[], Array)[] layer = [(iq2xxs, [hidden, inner, experts], new MetalPromptExpertTests.Blocks(61, iq2xxs, hidden, inner * experts, 4).Raw),
            (iq2s, [inner, hidden, experts], new MetalPromptExpertTests.Blocks(62, iq2s, inner, hidden * experts).Raw), (GraphFormat.I32, [routes, rows], picks),
            (GraphFormat.F32, [1, routes, rows], Enumerable.Repeat(0.5f, routes * rows).ToArray())];
        long before = GgmlMetalPromptExperts.Layers;
        float[][] made = Step([.. layer, .. weights], [.. inputs, ([hidden, rows], Normal(new Random(63), hidden * rows))], (g, w, x) =>
        {
            int act = g.Op(GraphOp.Tanh, g.Op(GraphOp.Scale, [g.Op(GraphOp.MulMatId, [w[0], Reshape(g, x[^1], hidden, 1, rows), w[2]])], default, [1 / limit]));
            int down = g.Op(GraphOp.MulMatId, [w[1], g.Op(GraphOp.Sqr, g.Op(GraphOp.Relu, g.Op(GraphOp.Scale, [act], default, [limit]))), w[2]]);
            g.BeginFused(GraphFusion.MoeWeightedReduce, [down, w[3]]);
            int each = g.Op(GraphOp.Mul, down, w[3]);
            int sum = g.Op(GraphOp.Cont, g.Op(GraphOp.Add, View2(g, each, hidden, rows, F * hidden * routes, 0), View2(g, each, hidden, rows, F * hidden * routes, F * hidden)));
            g.EndFused([sum]);
            return [(sum, (long)hidden * rows), .. emit(g, w[own..], x[..^1])];
        }, ran, states);
        Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
        return made[1..];
    }

    /// <summary>What <see cref="StepWithExperts"/>'s layer adds to a step.</summary>
    private static (long Kernels, long Bytes) ExpertsAlone(int rows = 1)
    {
        long bytes = 0, kernels = GgmlMetalStepKernels.Encoder.Kernels;
        StepWithExperts([], [], (_, _, _) => [], plan => bytes = ((IGraphPlanCensus)plan).Census.Value.ComputeBytes, rows: rows);
        return (GgmlMetalStepKernels.Encoder.Kernels - kernels, bytes);
    }

    /// <summary>Ggml's ops go into the phases, and memory is kept for the kernels that run ahead, in a step of few rows with routed experts alone; with more rows, or
    /// without experts, each stretch of ggml's has encoders of its own and memory is handed on at once.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(0, false)]
    [InlineData(1, true)]
    [InlineData(8, true)]
    [InlineData(9, false)]
    public void OnlyAStepOfFewRowsWithExpertsRunsGgmlsOpsInThePhases(int experts, bool together)
    {
        const int width = 256, rows = 3, length = 150;
        byte[] matrix = Even(width, 71);
        float[] x = Normal(new Random(72), width * rows);
        using var parts = new MetalStepParts(WithExperts);
        (long layer, long bytes) = experts > 0 ? ExpertsAlone(experts) : (0, 0);
        long kept = 0, kernels = GgmlMetalStepKernels.Encoder.Kernels;
        (int, long[], Array)[] weights = [(Q8, [width, width], matrix)];
        (long[], float[])[] inputs = [([width, rows], x)];
        (int, long)[] Chain(GraphProgramBuilder g, int[] w, int[] i)
        {
            int at = i[0];
            for (int k = 0; k < length; k++) at = g.Op(GraphOp.Tanh, g.Op(GraphOp.MulMat, w[0], at));
            return [(at, (long)width * rows)];
        }
        void Count(IGraphPlan plan) => kept = (((IGraphPlanCensus)plan).Census.Value.ComputeBytes - bytes) / (F * width * rows);
        float[] made = experts > 0 ? StepWithExperts(weights, inputs, Chain, Count, rows: experts)[0] : Step(weights, inputs, Chain, Count)[0];
        output.WriteLine($"{GgmlMetalStepKernels.Encoder.Kernels - kernels - layer} kernels, the memory of {kept} results");
        Assert.All(made, v => Assert.True(float.IsFinite(v)));
        Assert.Equal((together ? 2 : 1) * length, GgmlMetalStepKernels.Encoder.Kernels - kernels - layer);
        if (together) Assert.InRange(kept, 48, 130);
        else Assert.InRange(kept, 1, 6);
    }

    /// <summary>The ops of ggml's in a step go into the phases of the nodes around them, by what they read and write, those of several kernels, those that keep temporaries
    /// behind their results and those that ggml-metal fuses among them: every op of a random graph has the bits that it has alone.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(1, 70, 3, 0)]
    [InlineData(2, 70, 3, 0)]
    [InlineData(3, 70, 3, 0)]
    [InlineData(4, 260, 3, 0)]        // as long as a few layers: the memory of its first results is handed on to its last ones
    [InlineData(5, 260, 3, 0)]
    [InlineData(6, 260, 3, 100)]      // so many ops of ggml's in a row: too many for the encoder that the products share
    [InlineData(7, 90, 40, 0)]        // rows enough for ggml-metal's other kernels: routed products by a map of the rows
    [InlineData(8, 260, 40, 0)]
    [InlineData(13, 200, 160, 0)]     // rows so large that the memory of results is handed on within an encoder, where the phases alone keep an op's temporaries
    [InlineData(14, 200, 160, 0)]
    public void OpsOfGgmlsKeepTheirBitsInThePhases(int seed, int count, int rows, int apart)
    {
        const int width = 256, half = width / 2, experts = 8, heads = 4;
        var rng = new Random(100 + seed);
        float[] past = Normal(new Random(95), rows * rows, 0);
        for (int r = 0; r < rows; r++) past.AsSpan(r * rows + r + 1, rows - r - 1).Fill(float.NegativeInfinity);
        (int, long[], Array)[] weights = [(Q8, [width, width], Even(width, 91)), (Q8, [width, width], Even(width, 92)), (GraphFormat.F32, [width], Array.ConvertAll(Normal(new Random(93), width), v => 1 + 0.1f * v)),
            (GraphFormat.I32, [rows], Enumerable.Range(0, rows).Select(r => (r + rows - 1) % rows).ToArray()),
            (GraphFormat.F16, [width, width, experts], Halves(Normal(new Random(96), width * width * experts, 1 / Math.Sqrt(width)))), (GraphFormat.F16, [rows, rows], Halves(past)),
            (GraphFormat.F32, [3, width], Normal(new Random(97), 3 * width, 0.6)), (GraphFormat.F32, [width, width], Normal(new Random(98), width * width))];
        int Heads(GraphProgramBuilder g, int x) => g.Op(GraphOp.Permute, [Reshape(g, x, width / heads, heads, rows)], [0, 2, 1, 3]);
        int Columns(GraphProgramBuilder g, int x) => g.Op(GraphOp.Cont, g.Op(GraphOp.Transpose, x));
        // A layer of routed experts as models have it: a softmax's picks and their shares, the picked experts' products, and their sum by the shares.
        int Routed(GraphProgramBuilder g, int[] w, int a, int b)
        {
            int shares = g.Op(GraphOp.SoftMaxExt, [g.Op(GraphOp.Cont, View2(g, b, experts, rows, F * width, 0))], default, [1f]);
            int each = Reshape(g, shares, 1, experts, rows), picks = g.Op(GraphOp.TopK, [shares], [2]);
            int picked = Reshape(g, g.Op(GraphOp.GetRows, each, picks), 2, rows);
            picked = Reshape(g, g.Op(GraphOp.Div, picked, g.Op(GraphOp.Clamp, [g.Op(GraphOp.SumRows, picked)], default, [1e-12f, float.PositiveInfinity])), 1, 2, rows);
            int made = g.Op(GraphOp.Mul, g.Op(GraphOp.MulMatId, [w[4], Reshape(g, a, width, 1, rows), picks]), picked);
            return g.Op(GraphOp.Scale, [g.Op(GraphOp.Add, View2(g, made, width, rows, 2 * F * width, 0), View2(g, made, width, rows, 2 * F * width, F * width))], default, [1.2f]);
        }
        // Of the rows a and b of two earlier ops (or the input): each leaves rows of about the same size, and those that ggml-metal would fuse with the next op's
        // sum end in a scale: a fused kernel rounds once where the ops alone round twice.
        (string Name, Func<GraphProgramBuilder, int[], int, int, int> Emit)[] kinds =
        [
            ("product", (g, w, a, _) => rows <= 8 ? g.Op(GraphOp.MulMat, w[0], a) : g.Op(GraphOp.Scale, [g.Op(GraphOp.MulMat, w[0], a)], default, [0.95f])),
            ("product of normed rows", (g, w, a, _) => g.Op(GraphOp.MulMat, w[1], g.Op(GraphOp.RmsNorm, [a], default, [1e-6f]))),
            ("sum", (g, _, a, b) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Add, a, b)], default, [0.7f])),
            ("sums in a row", (g, _, a, b) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Add, g.Op(GraphOp.Add, g.Op(GraphOp.Add, a, b), a), b)], default, [0.35f])),
            ("gain of normed rows", (g, w, a, _) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Mul, g.Op(GraphOp.RmsNorm, [a], default, [1e-6f]), w[2])], default, [1.1f])),
            ("gated", (g, _, a, b) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Add, b, g.Op(GraphOp.SwigluSplit, a, b))], default, [0.9f])),
            ("softmax", (g, _, a, _) => g.Op(GraphOp.Scale, [g.Op(GraphOp.SoftMaxExt, [a], default, [1f])], default, [64f])),
            ("rows by turns", (g, w, a, _) => g.Op(GraphOp.GetRows, a, w[3])),
            ("sorted", (g, _, a, _) => g.Op(GraphOp.Reshape, [g.Op(GraphOp.GetRows, g.Op(GraphOp.Reshape, [a], [1, width, rows]), g.Op(GraphOp.Argsort, [a], [1]))], [width, rows])),
            ("transposed", (g, _, a, _) => g.Op(GraphOp.Reshape, [g.Op(GraphOp.Cont, g.Op(GraphOp.Transpose, a))], [width, rows])),
            ("halves exchanged", (g, _, a, b) => g.Op(GraphOp.Concat, [View2(g, a, half, rows, F * width, F * half), View2(g, b, half, rows, F * width, 0)], [0])),
            ("routed", Routed),
            ("attention", (g, w, a, b) => g.Op(GraphOp.Scale, [Reshape(g, g.Op(GraphOp.FlashAttnExt, [Heads(g, a), Heads(g, b), Heads(g, a), w[5]], default, [heads / (float)Math.Sqrt(width * heads), 0f, 0f]), width, rows)], default, [1.3f])),
            ("running sums", (g, _, a, b) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Add, b, g.Op(GraphOp.Scale, [g.Op(GraphOp.CumSum, a)], default, [0.08f]))], default, [0.7f])),
            ("row of the largest", (g, w, a, b) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Add, b, g.Op(GraphOp.GetRows, w[7], g.Op(GraphOp.Argmax, a)))], default, [0.7f])),
            ("short convolution", (g, w, a, b) => g.Op(GraphOp.Scale, [g.Op(GraphOp.Silu, g.Op(GraphOp.SsmConv, g.Op(GraphOp.Concat, [Columns(g, View2(g, b, width, 2, F * width, 0)), Columns(g, a)], [0L]), w[6]))], default, [1.6f])),
        ];
        int[] kind = [.. Enumerable.Range(0, count).Select(i => i < kinds.Length ? i : i - 60 < apart && i >= 60 ? 2 + rng.Next(kinds.Length - 2) : rng.Next(3) == 0 ? rng.Next(2) : rng.Next(kinds.Length))];
        int Earlier(int i) => rng.Next(Math.Max(-1, i - 20), i);
        (int A, int B)[] reads = [.. Enumerable.Range(0, count).Select(i => (Earlier(i), Earlier(i)))];
        float[] x = Normal(new Random(94), width * rows);
        using var parts = new MetalStepParts(WithExperts);
        var alone = new float[count][];
        for (int i = 0; i < count; i++)
        {
            float[] Of(int from) => from < 0 ? x : alone[from];
            alone[i] = Step(weights, [([width, rows], Of(reads[i].A)), ([width, rows], Of(reads[i].B))], (g, w, r) => [(kinds[kind[i]].Emit(g, w, r[0], r[1]), (long)width * rows)])[0];
            Assert.All(alone[i], v => Assert.True(float.IsFinite(v)));
        }
        int[] kept = [.. Enumerable.Range(0, count).Where(i => i == count - 1 || rng.Next(5) == 0)];
        (long kernels, long phases, long undeclared) = GgmlMetalStepKernels.Encoder;
        float[][] together = StepWithExperts(weights, [([width, rows], x)], (g, w, r) =>
        {
            var node = new int[count];
            int Of(int from) => from < 0 ? r[0] : node[from];
            for (int i = 0; i < count; i++) node[i] = kinds[kind[i]].Emit(g, w, Of(reads[i].A), Of(reads[i].B));
            return [.. kept.Select(i => (node[i], (long)width * rows))];
        });
        (long Kernels, long Phases, long Undeclared) after = GgmlMetalStepKernels.Encoder;
        output.WriteLine($"{after.Kernels - kernels} kernels in {after.Phases - phases} phases");
        Assert.Equal(undeclared, after.Undeclared);
        for (int k = 0; k < kept.Length; k++)
            Assert.True(alone[kept[k]].AsSpan().SequenceEqual(together[k]), $"op {kept[k]} of {count}, {kinds[kind[kept[k]]].Name} of {reads[kept[k]]}");
    }

    /// <summary>What a step writes into memory that outlives it, by copies, row by row and out of a recurrent scan, and what it reads there keep the graph's order in the
    /// phases: the results and the memory have the bits of the ops run one after another.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(1, 60)]
    [InlineData(2, 60)]
    [InlineData(3, 240)]
    public void StateIsWrittenAndReadInTheGraphsOrder(int seed, int count)
    {
        const int width = 256, rows = 3, slots = 12, heads = 8, head = width / heads;
        var rng = new Random(200 + seed);
        float[] x = Normal(new Random(196), width * rows), held = Normal(new Random(197), width * slots), scanned = Normal(new Random(198), head * head * heads, 0.3);
        int[][] places = [[0, 5, 9], [11, 3, 7], [4, 2, 10]];
        (int, long[], Array)[] weights = [(Q8, [width, width], Even(width, 195)), .. places.Select(p => (GraphFormat.I32, new long[] { rows }, (Array)p)),
            (GraphFormat.F32, [1, heads, rows], Enumerable.Repeat(-0.1f, heads * rows).ToArray()), (GraphFormat.F32, [1, heads, rows], Enumerable.Repeat(0.2f, heads * rows).ToArray())];
        // Of an earlier result's rows: a product; rows copied into the memory, or put into its slots one by one; a sum with rows read there; a scan from its state on.
        (int Kind, int A, int B, int At)[] ops = [.. Enumerable.Range(0, count).Select(i => (i < 5 ? i : rng.Next(5), rng.Next(Math.Max(-1, i - 20), i), rng.Next(Math.Max(-1, i - 20), i), rng.Next(slots - rows + 1)))];
        (int Rows, int State) Scan(GraphProgramBuilder g, int[] w, int a, int b, int state)
        {
            int Head(int v) => Reshape(g, v, head, heads, rows, 1);
            int net = g.Op(GraphOp.GatedDeltaNet, [Head(a), g.Op(GraphOp.L2Norm, [Head(a)], default, [1e-6f]), Head(b), w[4], w[5], Reshape(g, state, head, head, heads, 1)], [1]);
            return (net, View2(g, net, head * head * heads, 1, F * head * head * heads, F * width * rows));
        }
        int Rows(GraphProgramBuilder g, int net) => g.Op(GraphOp.Scale, [g.Op(GraphOp.RmsNorm, [g.Op(GraphOp.Cont, View2(g, net, width, rows, F * width, 0))], default, [1e-6f])], default, [0.8f]);
        int Sum(GraphProgramBuilder g, int read, int a) => g.Op(GraphOp.Scale, [g.Op(GraphOp.RmsNorm, [g.Op(GraphOp.Add, read, a)], default, [1e-6f])], default, [0.9f]);

        using var parts = new MetalStepParts(WithExperts);
        float[] memory = [.. held], state = [.. scanned];
        var alone = new float[count][];
        for (int i = 0; i < count; i++)
        {
            (int kind, int from, int second, int at) = ops[i];
            float[] a = from < 0 ? x : alone[from], b = second < 0 ? x : alone[second];
            alone[i] = a;
            switch (kind)
            {
                case 0: alone[i] = Step(weights, [([width, rows], a)], (g, w, r) => [(g.Op(GraphOp.MulMat, w[0], r[0]), (long)width * rows)])[0]; break;
                case 1: a.CopyTo(memory, at * width); break;
                case 2: for (int r = 0; r < rows; r++) a.AsSpan(r * width, width).CopyTo(memory.AsSpan(places[at % 3][r] * width)); break;
                case 3: alone[i] = Step(weights, [([width, rows], memory[(at * width)..((at + rows) * width)]), ([width, rows], a)], (g, _, r) => [(Sum(g, r[0], r[1]), (long)width * rows)])[0]; break;
                default:
                    float[][] made = Step(weights, [([width, rows], a), ([width, rows], b), ([head * head * heads], state)], (g, w, r) =>
                    {
                        (int net, int after) = Scan(g, w, r[0], r[1], r[2]);
                        return [(Rows(g, net), (long)width * rows), (g.Op(GraphOp.Cont, after), (long)head * head * heads)];
                    });
                    (alone[i], state) = (made[0], made[1]);
                    break;
            }
            Assert.All(alone[i], v => Assert.True(float.IsFinite(v)));
        }
        int[] kept = [.. Enumerable.Range(0, count).Where(i => ops[i].Kind is 0 or 3 or 4 && (i > count - 8 || rng.Next(5) == 0))];
        (long kernels, long phases, long undeclared) = GgmlMetalStepKernels.Encoder;
        float[][] together = StepWithExperts([.. weights, (GraphFormat.F32, [width, slots], held), (GraphFormat.F32, [head * head * heads], scanned)], [([width, rows], x)], (g, w, input) =>
        {
            (int slotsOf, int stateOf) = (w[^2], w[^1]);
            var node = new int[count];
            for (int i = 0; i < count; i++)
            {
                (int kind, int from, int second, int at) = ops[i];
                int a = from < 0 ? input[0] : node[from], b = second < 0 ? input[0] : node[second], there = kind is 1 or 3 ? View2(g, slotsOf, width, rows, F * width, F * width * at) : -1;
                node[i] = a;
                switch (kind)
                {
                    case 0: node[i] = g.Op(GraphOp.MulMat, w[0], a); break;
                    case 1: g.Effect(g.Op(GraphOp.Cpy, a, there)); break;
                    case 2: g.Effect(g.Op(GraphOp.SetRows, [slotsOf, a, w[1 + at % 3]])); break;
                    case 3: g.Effect(node[i] = Sum(g, there, a)); break;
                    default:
                        (int net, int after) = Scan(g, w, a, b, stateOf);
                        g.Effect(g.Op(GraphOp.Cpy, after, View2(g, stateOf, head * head * heads, 1, F * head * head * heads, 0)));
                        node[i] = Rows(g, net);
                        break;
                }
            }
            return [.. kept.Select(i => (node[i], (long)width * rows)), (g.Op(GraphOp.Cont, slotsOf), (long)width * slots), (g.Op(GraphOp.Cont, stateOf), (long)head * head * heads)];
        }, states: 2);
        (long Kernels, long Phases, long Undeclared) used = GgmlMetalStepKernels.Encoder;
        output.WriteLine($"{used.Kernels - kernels} kernels in {used.Phases - phases} phases");
        Assert.Equal(undeclared, used.Undeclared);
        for (int k = 0; k < kept.Length; k++)
            Assert.True(alone[kept[k]].AsSpan().SequenceEqual(together[k]), $"op {kept[k]} of {count}: {ops[kept[k]]}");
        Assert.True(memory.AsSpan().SequenceEqual(together[^2]), "the slots");
        Assert.True(state.AsSpan().SequenceEqual(together[^1]), "the scan's state");
    }

    /// <summary>Two chains of products with ops of ggml's between them share their phases, as chains without them do.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void OpsOfGgmlsShareThePhasesOfTheProducts()
    {
        const int width = 256, rows = 4, length = 5;
        byte[] matrix = Even(width, 71);
        float[] x = Normal(new Random(72), width * rows), z = Normal(new Random(73), width * rows);
        using var parts = new MetalStepParts(WithExperts);
        long layer = ExpertsAlone().Kernels;   // (which are done before the shorter chain is)
        (long, long) Phases(Func<GraphProgramBuilder, int, int[], int[]> emit)
        {
            (long kernels, long phases, long undeclared) = GgmlMetalStepKernels.Encoder;
            StepWithExperts([(Q8, [width, width], matrix)], [([width, rows], x), ([width, rows], z)], (g, w, i) => [.. emit(g, w[0], i).Select(n => (n, (long)width * rows))]);
            (long Kernels, long Phases, long Undeclared) after = GgmlMetalStepKernels.Encoder;
            Assert.Equal(undeclared, after.Undeclared);
            return (after.Kernels - kernels - layer, after.Phases - phases);
        }
        int[] Chain(GraphProgramBuilder g, int w, int from)
        {
            var made = new List<int>();
            for (int i = 0; i < length; i++)
            {
                made.Add(from = g.Op(GraphOp.MulMat, w, from));
                made.Add(from = g.Op(GraphOp.Tanh, from));
            }
            return [.. made];
        }
        Assert.Equal((2 * length, 2 * length), Phases((g, w, i) => Chain(g, w, i[0])));
        Assert.Equal((4 * length, 2 * length), Phases((g, w, i) => [.. Chain(g, w, i[0]), .. Chain(g, w, i[1])]));
    }

    /// <summary>The memory of a step's result goes to another one some way behind its last reader, for the kernels that run ahead of the graph's order: a step keeps the
    /// memory of so many results, however long it is, and of none where one alone is more than it may keep.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void AStepKeepsTheMemoryOfAFewResultsForTheKernelsAhead()
    {
        long Kept(int width, int rows, int length)
        {
            using var parts = new MetalStepParts(WithExperts);
            byte[] matrix = Even(width, 71);
            float[] x = Normal(new Random(72), width * rows);
            long kept = 0, layer = ExpertsAlone().Bytes;
            StepWithExperts([(Q8, [width, width], matrix)], [([width, rows], x)], (g, w, i) =>
            {
                int at = i[0];
                for (int k = 0; k < length; k++) at = g.Op(GraphOp.MulMat, w[0], at);
                return [(at, (long)width * rows)];
            }, plan => kept = ((IGraphPlanCensus)plan).Census.Value.ComputeBytes);
            return (long)Math.Round((kept - layer) / ((double)F * width * rows));
        }
        Assert.InRange(Kept(256, 3, 300), 48, 130);
        Assert.InRange(Kept(256, 3, 900), 48, 130);
        Assert.InRange(Kept(1024, 2048, 40), 1, 2);
    }

    /// <summary>What ggml-metal keeps behind a result counts as the result does: an attention over a long cache of a quantized format has the cache in halves there, and a
    /// step of many layers has room for one of them, as if no memory were kept.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void AStepKeepsNoLargeTemporaries()
    {
        const int width = 256, heads = 4, cells = 8192;
        const long halves = 2L * 2 * width * cells;
        byte[] matrix = Even(width, 71);
        var cache = new byte[NativeDequant.RowSize(Q8, width / heads) * cells * heads];
        long Taken(int layers)
        {
            using var parts = new MetalStepParts(WithExperts);
            long bytes = 0;
            StepWithExperts([(Q8, [width, width], matrix), (Q8, [width / heads, cells, heads], cache), (Q8, [width / heads, cells, heads], cache)], [([width, 1], Normal(new Random(72), width))], (g, w, i) =>
            {
                int at = i[0];
                for (int k = 0; k < layers; k++)
                {
                    int q = g.Op(GraphOp.Permute, [Reshape(g, g.Op(GraphOp.MulMat, w[0], at), width / heads, heads, 1)], [0, 2, 1, 3]);
                    at = g.Op(GraphOp.Add, at, Reshape(g, g.Op(GraphOp.FlashAttnExt, [q, w[1], w[2]], default, [0.125f, 0f, 0f]), width, 1));
                }
                return [(at, width)];
            }, plan => bytes = ((IGraphPlanCensus)plan).Census.Value.ComputeBytes);
            return bytes;
        }
        long one = Taken(1);
        Assert.InRange(one, halves, 2 * halves);
        Assert.InRange(Taken(12), one, one + (4 << 20));
    }

    /// <summary>Stretches of ggml's in such a step that keep their encoders, and hand memory on at once: one of more ops than a few layers have between two nodes, and one
    /// between nodes that have encoders of their own (a wide top-k).</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void AStepOfGgmlsOpsKeepsNoMemory()
    {
        const int width = 8192;
        (long layer, long bytes) = ExpertsAlone();
        long kept = 0, kernels = GgmlMetalStepKernels.Encoder.Kernels;
        StepWithExperts([], [([width, 4], Normal(new Random(72), 4 * width))], (g, _, i) =>
        {
            (int, long) Largest(int length)
            {
                int at = i[0];
                for (int k = 0; k < length; k++) at = g.Op(k % 2 == 0 ? GraphOp.Tanh : GraphOp.Exp, at);
                return (g.Op(GraphOp.TopK, [at], [20]), 80);
            }
            return [Largest(200), Largest(40)];
        }, plan => kept = (((IGraphPlanCensus)plan).Census.Value.ComputeBytes - bytes) / (F * width * 4));
        Assert.Equal(layer, GgmlMetalStepKernels.Encoder.Kernels - kernels);
        Assert.InRange(kept, 1, 6);
    }
}
