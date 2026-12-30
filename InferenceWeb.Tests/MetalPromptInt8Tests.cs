// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's products of a prompt's rows with dense K-quants in INT8 (tsg_metal_int8_rows.h), for programs that ask for it
/// (<see cref="GraphProgram.PromptInt8Activations"/>): the products of the rows rounded 32 inputs a scale, as ggml-cuda rounds them, and nothing else changed.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalPromptInt8Tests(ITestOutputHelper output)
{
    private const int Q2K = 10, Q3K = 11, Q4K = 12, Q5K = 13, IQ2XXS = 16, IQ2XS = 17, IQ3XXS = 18, IQ1S = 19, IQ3S = 21, IQ2S = 22, IQ4XS = 23, MXFP4 = 39;
    private const float Limit = 16;

    /// <summary>Rows over ten decades with a run of zeros, one of zeros, and one whose first values tower over the others.</summary>
    private static float[] Rows(int seed, int values, int rows, int stride)
    {
        var rng = new Random(seed);
        var x = new float[(long)stride * rows];
        Array.Fill(x, float.NaN);   // between the rows: never read
        for (int t = 0; t < rows; t++)
        {
            double scale = Math.Pow(10, t % 11 - 5);
            for (int k = 0; k < values; k++)
                x[t * stride + k] = t == rows - 2 || k / 32 == t % (values / 32) && t % 3 == 0 ? 0f
                    : (float)(scale * (rng.NextDouble() * 2 - 1) * Math.Exp(2 * rng.NextDouble()) * (t % 7 == 5 && k < 40 ? 300 : 1));
        }
        return x;
    }

    /// <summary>A row's 32 inputs on 255 codes against their peak.</summary>
    private static double[] Rounded(double[] row)
    {
        var y = new double[row.Length];
        for (int g = 0; g < row.Length; g += 32)
        {
            double peak = row.Skip(g).Take(32).Max(Math.Abs);
            for (int k = g; k < g + 32; k++) y[k] = peak == 0 ? 0 : Math.Round(row[k] * 127 / peak, MidpointRounding.ToEven) * (peak / 127);
        }
        return y;
    }

    private static double[] Product(double[][] matrix, double[] x) => matrix.Select(w => { double sum = 0; for (int k = 0; k < x.Length; k++) sum += w[k] * x[k]; return sum; }).ToArray();
    private static double[] Squared(double[] y) => y.Select(v => Math.Pow(Math.Max(0, Limit * Math.Tanh(v / Limit)), 2)).ToArray();

    /// <summary>The largest over the rows of a row's distance, as a part of the expected row's length.</summary>
    private static double Farthest(float[] actual, double[][] expected)
    {
        double worst = 0;
        for (int t = 0; t < expected.Length; t++)
        {
            double off = 0, all = 0;
            for (int n = 0; n < expected[t].Length; n++)
            {
                double d = actual[t * expected[t].Length + n] - expected[t][n];
                (off, all) = (off + d * d, all + expected[t][n] * expected[t][n]);
            }
            Assert.True(!double.IsNaN(off), $"row {t} is not a number");
            worst = Math.Max(worst, all == 0 ? off : Math.Sqrt(off / all));
        }
        return worst;
    }

    /// <summary>Runs a program over rows [values, rows] that lie `stride` apart; `build` gets the builder, the rows and the matrices, and returns the
    /// outputs with the values of a row.</summary>
    private static float[][] Run(float[] x, int values, int rows, int stride, MetalPromptExpertTests.Blocks[] matrices, bool rounds, Func<GraphProgramBuilder, int, int[], (int Node, int Width)[]> build)
    {
        const long f = sizeof(float);
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle[] pins = matrices.Select(m => GCHandle.Alloc(m.Raw, GCHandleType.Pinned)).Append(GCHandle.Alloc(x, GCHandleType.Pinned)).ToArray();
        try
        {
            var g = new GraphProgramBuilder(record: true);
            if (rounds) g.MarkPromptInt8Activations();
            int leaf = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [stride, rows], IntPtr.Zero, f * stride * rows);
            int[] w = matrices.Select((m, i) => g.Leaf(GraphLeafRole.Weight, m.Format, m.Shape, pins[i].AddrOfPinnedObject(), m.Raw.Length)).ToArray();
            (int Node, int Width)[] outputs = build(g, stride == values ? leaf : g.Op(GraphOp.View, [leaf], [2, values, rows, 1, 1, f * stride, 0, 0, 0]), w);
            foreach ((int node, int width) in outputs) g.Output(node, (long)width * rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run([leaf], [pins[^1].AddrOfPinnedObject()], [f * x.Length]), plan.LastError);
            return outputs.Select((o, i) => plan.Outputs[i][..(o.Width * rows)]).ToArray();
        }
        finally
        {
            foreach (GCHandle p in pins)
            {
                GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(p.AddrOfPinnedObject());
                p.Free();
            }
        }
    }

    /// <summary>A product of 17 rows or more takes them rounded and is otherwise the exact one's; two matrices read the same rounded rows. Without the
    /// program's word for it, or with fewer rows, no product does.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(Q4K, 256, 32, 17, 256)]
    [InlineData(Q4K, 3072, 288, 100, 3072)]
    [InlineData(Q5K, 768, 256, 33, 1024)]
    [InlineData(Q5K, 4096, 64, 64, 4096)]
    [InlineData(IQ4XS, 512, 96, 40, 512)]
    [InlineData(IQ4XS, 1280, 64, 200, 1290)]
    public void AProductTakesRowsRoundedToInt8(int format, int values, int outputs, int rows, int stride)
    {
        var a = new MetalPromptExpertTests.Blocks(11, format, values, outputs);
        var b = new MetalPromptExpertTests.Blocks(12, format, values, 32);
        float[] x = Rows(13, values, rows, stride);
        double[][] exactRows = Enumerable.Range(0, rows).Select(t => Enumerable.Range(0, values).Select(k => (double)x[t * stride + k]).ToArray()).ToArray();
        (int, int)[] Both(GraphProgramBuilder g, int read, int[] w) => [(g.Op(GraphOp.MulMat, w[0], read), outputs), (g.Op(GraphOp.MulMat, w[1], read), 32)];

        long before = GgmlMetalStepKernels.Int8Products;
        float[][] actual = Run(x, values, rows, stride, [a, b], rounds: true, Both);
        Assert.Equal(before + 2, GgmlMetalStepKernels.Int8Products);
        foreach ((MetalPromptExpertTests.Blocks matrix, float[] product) in new[] { (a, actual[0]), (b, actual[1]) })
        {
            double[][] w = Enumerable.Range(0, matrix.Rows).Select(matrix.Row).ToArray();
            double rounding = Farthest(product, exactRows.Select(row => Product(w, Rounded(row))).ToArray()), exact = Farthest(product, exactRows.Select(row => Product(w, row)).ToArray());
            output.WriteLine($"{matrix.Rows} columns: {rounding:E1} from the rounded rows' product, {exact:E1} from the exact one");
            Assert.True(rounding <= 2e-3 && exact is > 0 and <= 5e-2, $"{rounding:E2} from the rounded rows' product, {exact:E2} from the exact one");
        }

        _ = Run(x, values, rows, stride, [a, b], rounds: false, Both);
        _ = Run(x[..(16 * stride)], values, 16, stride, [a, b], rounds: true, Both);
        using (new MetalStepParts(GgmlMetalStepKernels.All & ~GgmlMetalStepKernels.PromptInt8))
            _ = Run(x, values, rows, stride, [a, b], rounds: true, Both);
        Assert.Equal(before + 2, GgmlMetalStepKernels.Int8Products);
    }

    /// <summary>A feed-forward whose activation is a bounded square: the first product's kernel gives the squares rounded, the second reads them. Also
    /// where the first product's rows have another reader, or the squares do.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(Q4K, Q4K, 512, 1024, 40, false)]
    [InlineData(Q5K, Q5K, 768, 512, 65, false)]
    [InlineData(Q4K, IQ4XS, 512, 1280, 33, true)]
    [InlineData(IQ4XS, Q5K, 256, 256, 17, true)]
    public void AFeedForwardsSquaresComeRounded(int upFormat, int downFormat, int width, int inner, int rows, bool read)
    {
        var up = new MetalPromptExpertTests.Blocks(21, upFormat, width, inner);
        var down = new MetalPromptExpertTests.Blocks(22, downFormat, inner, width);
        float[] x = Rows(23, width, rows, width);
        double[][] ups = Enumerable.Range(0, inner).Select(up.Row).ToArray(), downs = Enumerable.Range(0, width).Select(down.Row).ToArray();
        // Products of about the bound's size, so that it bends some of them.
        double typical = Math.Sqrt(ups[0].Sum(v => v * v));
        for (int t = 0; t < rows; t++)
        {
            double norm = Math.Sqrt(Enumerable.Range(0, width).Sum(k => (double)x[t * width + k] * x[t * width + k]));
            for (int k = 0; k < width; k++) x[t * width + k] *= norm == 0 ? 0f : (float)(Limit / 2 * Math.Sqrt(width) / typical / norm);
        }
        long before = GgmlMetalStepKernels.Int8Products;
        float[][] actual = Run(x, width, rows, width, [up, down], rounds: true, (g, leaf, w) =>
        {
            int product = g.Op(GraphOp.MulMat, w[0], leaf);
            int bounded = g.Op(GraphOp.Scale, [g.Op(GraphOp.Tanh, g.Op(GraphOp.Scale, [product], default, [1 / Limit]))], default, [Limit]);
            int squares = g.Op(GraphOp.Sqr, g.Op(GraphOp.Relu, bounded));
            int result = g.Op(GraphOp.MulMat, w[1], squares);
            return read ? [(result, width), (product, inner), (squares, inner)] : [(result, width)];
        });
        Assert.Equal(before + (read ? 3 : 2), GgmlMetalStepKernels.Int8Products);
        double[][] products = Enumerable.Range(0, rows).Select(t => Product(ups, Rounded(Enumerable.Range(0, width).Select(k => (double)x[t * width + k]).ToArray()))).ToArray();
        double[][] activations = products.Select(Squared).ToArray();
        Assert.True(products.Max(row => row.Max()) > Limit / 2, "the bound is not felt");
        double off = Farthest(actual[0], activations.Select(row => Product(downs, Rounded(row))).ToArray());
        output.WriteLine($"{off:E1} from the rounded rows' feed-forward");
        // (A product's last digits move a few squares to the next code.)
        Assert.True(off <= 4e-3, $"{off:E2} from the rounded rows' feed-forward");
        if (read) Assert.True(Farthest(actual[1], products) <= 2e-3 && Farthest(actual[2], activations) <= 4e-3, "the other readers' rows");
    }

    /// <summary>Routed experts of two products with a bounded square between them, where an expert has many of a prompt's rows (tsm/kernels/tsg_int8_experts.metal):
    /// what the sums over the rounded rows and the rounded squares are, up to the routes' products, which lie in memory as halves, and a square that
    /// falls to the next code. In every format they read, an expert's rows filling bundles of 128 or not, rows of zeros and of every size beside each other.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(IQ2XXS, IQ1S, 768, 1024)]
    [InlineData(IQ2XS, IQ2S, 768, 512)]
    [InlineData(IQ3XXS, IQ3S, 512, 1024)]
    [InlineData(Q3K, IQ3XXS, 1024, 256)]
    [InlineData(IQ2S, IQ2XS, 256, 512)]
    [InlineData(IQ1S, IQ2XXS, 256, 256)]
    [InlineData(IQ3S, Q3K, 512, 256)]
    public void RoutedExpertsTakeRowsRoundedToInt8(int up, int down, int width, int inner)
    {
        const int experts = 24;
        var layer = new MetalPromptExpertTests.Layer(MetalPromptExpertTests.Gate.ClampedSquaredRelu, up, down, width, inner, experts);
        foreach ((string name, int routes, int rows, Func<int, int, Random, int> pick) in new (string, int, int, Func<int, int, Random, int>)[]
        {
            ("random", 8, 150, (t, r, rng) => (t * 7 + r * 3 + rng.Next(3)) % experts),
            ("one expert", 2, 300, (_, r, _) => 23 * r),
            ("uneven", 10, 420, (t, r, rng) => r == 0 ? 5 : (int)(experts * Math.Pow(rng.NextDouble(), 2))),
        })
        {
            (int[] ids, float[] weights) = MetalPromptExpertTests.Routes(rows, rows, routes, pick);
            float[] x = MetalPromptExpertTests.Rows(rows, width, rows, 2);
            foreach ((int t, float factor) in new[] { (3, 0f), (18, 1e-3f), (40, 5e-2f), (41, 100f), (77, 1e4f) }) for (int k = 0; k < width; k++) x[t * width + k] *= factor;
            x.AsSpan(20 * width + 64, 32).Clear();
            long before = GgmlMetalStepKernels.Int8ExpertLayers, all = GgmlMetalPromptExperts.Layers;
            float[] rounded = layer.Run(true, x, ids, weights, routes, rounds: true);
            Assert.Equal((before + 1, all + 1), (GgmlMetalStepKernels.Int8ExpertLayers, GgmlMetalPromptExperts.Layers));
            float[] halves = layer.Run(true, x, ids, weights, routes);
            Assert.Equal((before + 1, all + 2), (GgmlMetalStepKernels.Int8ExpertLayers, GgmlMetalPromptExperts.Layers));
            Assert.All(rounded.AsSpan(3 * width, width).ToArray(), v => Assert.Equal(0, v));
            double worst = 0, exact = 0;
            foreach (int t in new[] { 0, 17, 18, 20, 40, 41, 77, 99, rows - 1 })
            {
                double[] off = layer.Errors(false, Rounded, x, ids, weights, routes, [t], rounded);
                (worst, exact) = (Math.Max(worst, off[0]), Math.Max(exact, layer.Errors(false, x, ids, weights, routes, [t], rounded)[0]));
            }
            output.WriteLine($"{name}: {worst:E1} from the rounded rows' sums, {exact:E1} from the exact ones; halves {layer.Errors(false, x, ids, weights, routes, [0, 17, 99], halves)[0]:E1}");
            // (Most of a square's error is its row's: these random products are small beside their inputs, unlike a model's.)
            Assert.True(worst <= 1e-3 && exact is > 0 and <= 0.12, $"{name}: {worst:E2} from the rounded rows' sums, {exact:E2} from the exact ones");
        }
    }

    /// <summary>Routed experts keep the tiles in halves where the program does not ask, where an expert has few rows, and with weights that the INT8 kernels
    /// do not read; and an INT8 result is the same bits whatever rows stand beside it.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void RoutedExpertsOfFewRowsStayInHalves()
    {
        const int width = 512, inner = 256, routes = 8;
        long before = GgmlMetalStepKernels.Int8ExpertLayers;
        float[] Experts(int up, int down, int experts, int rows, bool rounds, int from = 0, int count = 0)
        {
            var layer = new MetalPromptExpertTests.Layer(MetalPromptExpertTests.Gate.ClampedSquaredRelu, up, down, width, inner, experts);
            (int[] ids, float[] weights) = MetalPromptExpertTests.Routes(3, rows, routes, (t, r, rng) => (t * 5 + r * 3 + rng.Next(3)) % experts);
            float[] x = MetalPromptExpertTests.Rows(5, width, rows, 2);
            if (count == 0) count = rows;
            return layer.Run(true, x[(from * width)..((from + count) * width)], ids[(from * routes)..((from + count) * routes)], weights[(from * routes)..((from + count) * routes)], routes, rounds);
        }
        _ = Experts(IQ2XXS, IQ1S, 24, 200, rounds: false);
        _ = Experts(IQ2XXS, IQ1S, 24, 59, rounds: true);      // 19.7 entries an expert
        _ = Experts(MXFP4, IQ1S, 24, 200, rounds: true);
        _ = Experts(IQ2XXS, Q2K, 24, 200, rounds: true);
        Assert.Equal(before, GgmlMetalStepKernels.Int8ExpertLayers);
        float[] whole = Experts(IQ2XXS, IQ1S, 24, 300, rounds: true);
        foreach ((int first, int count) in new[] { (0, 64), (37, 90), (111, 189) })
            Assert.Equal(whole[(first * width)..((first + count) * width)], Experts(IQ2XXS, IQ1S, 24, 300, rounds: true, first, count));
        Assert.Equal(before + 4, GgmlMetalStepKernels.Int8ExpertLayers);
    }
}
