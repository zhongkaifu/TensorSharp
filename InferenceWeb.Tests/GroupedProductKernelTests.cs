// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The products of a step's one or two rows with several matrices as one node on ggml_cuda (tsg_grouped_products.h), for programs that ask for it
/// (<see cref="GraphProgram.GroupedRowProducts"/>): every row of every product is ggml-cuda's own product of that row alone, bit for bit.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class GroupedProductKernelTests(ITestOutputHelper output)
{
    private const int Q2K = 10, Q3K = 11, Q4K = 12, Q5K = 13, Q6K = 14, Q8 = 8, Q40 = 2, IQ3XXS = 18, IQ3S = 21, IQ4XS = 23;   // ggml_type
    private const float Limit = 16;

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(TestGates.PinnedGgmlBackendType);

    /// <summary>A matrix [values, outputs] of a program: blocks of a format, or floats as F32 or BF16.</summary>
    private sealed record Matrix(int Format, int Values, int Outputs, byte[] Raw)
    {
        public bool Floats => Format is GraphFormat.F32 or GraphFormat.BF16;

        public static Matrix Of(int seed, int format, int values, int outputs)
        {
            if (format is not (GraphFormat.F32 or GraphFormat.BF16)) return new Matrix(format, values, outputs, new MetalPromptExpertTests.Blocks(seed, format, values, outputs).Raw);
            var random = new Random(seed);
            var raw = new byte[(long)values * outputs * (format == GraphFormat.F32 ? 4 : 2)];
            for (int i = 0; i < values * outputs; i++)
            {
                float v = (float)(random.NextDouble() * 0.05 - 0.025);
                if (format == GraphFormat.F32) BitConverter.TryWriteBytes(raw.AsSpan(4 * i), v);
                else BitConverter.TryWriteBytes(raw.AsSpan(2 * i), (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16));
            }
            return new Matrix(format, values, outputs, raw);
        }

        /// <summary>The matrix for ggml-cuda's own products: with rows of zeros up to a multiple of four. Its vector kernels take the rows of a short one four at a time and
        /// read those past the last one too, which now and then lie outside of what the device has allocated.</summary>
        public Matrix InFours()
        {
            int whole = (Outputs + 3) / 4 * 4;
            if (whole == Outputs) return this;
            var raw = new byte[Raw.Length / Outputs * whole];
            Raw.CopyTo(raw, 0);
            return new Matrix(Format, Values, whole, raw);
        }
    }

    /// <summary>Rows of values over seven decades, some with a run of zeros, the fifth all zeros.</summary>
    private static float[] Rows(int seed, int values, int rows)
    {
        var random = new Random(seed);
        var x = new float[values * rows];
        for (int t = 0; t < rows; t++)
        {
            double scale = t == 4 ? 0 : Math.Pow(10, t % 7 - 3);
            for (int k = 0; k < values; k++) x[t * values + k] = k / 32 == t && t % 2 == 1 ? 0 : (float)(scale * (random.NextDouble() * 2 - 1) * Math.Exp(2 * random.NextDouble()));
        }
        return x;
    }

    private static int Product(GraphProgramBuilder g, int matrix, int x, bool floats)
        => floats ? g.Op(GraphOp.MulMat, [matrix, x], [GraphProductPrecision.ExactRows]) : g.Op(GraphOp.MulMat, matrix, x);

    /// <summary>Runs what <paramref name="build"/> makes of the rows and the matrices, as often as <paramref name="runs"/> says (a replayable plan's steps are captured
    /// behind the first ones), and returns its outputs. Each has a width in floats a row.</summary>
    private static float[][] Run(float[] x, int values, int rows, Matrix[] matrices, bool grouped, Func<GraphProgramBuilder, int, int[], (int Node, int Width)[]> build, int runs = 1, bool alone = false)
    {
        GCHandle[] pins = matrices.Select(m => GCHandle.Alloc(m.Raw, GCHandleType.Pinned)).Append(GCHandle.Alloc(x, GCHandleType.Pinned)).ToArray();
        try
        {
            var g = new GraphProgramBuilder(record: true);
            if (alone) g.MarkRowSteps();
            if (grouped) g.MarkGroupedRowProducts();
            int leaf = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [values, rows], IntPtr.Zero, 4L * values * rows);
            int[] w = matrices.Select((m, i) => g.Leaf(GraphLeafRole.Weight, m.Format, [m.Values, m.Outputs], pins[i].AddrOfPinnedObject(), m.Raw.Length)).ToArray();
            (int Node, int Width)[] outputs = build(g, leaf, w);
            foreach ((int node, int width) in outputs) g.Output(node, (long)width * rows);
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: runs > 1, reorder: false));
            float[][] made = null;
            for (int run = 0; run < runs; run++)
            {
                Assert.True(plan.Run([leaf], [pins[^1].AddrOfPinnedObject()], [4L * values * rows]), plan.LastError);
                float[][] now = outputs.Select((o, i) => plan.Outputs[i][..(o.Width * rows)]).ToArray();
                for (int i = 0; i < now.Length && made != null; i++)
                    Assert.True(now[i].AsSpan().SequenceEqual(made[i]), $"output {i}: run {run} gave {string.Join(" ", now[i].Take(6))} .. where the first gave {string.Join(" ", made[i].Take(6))} ..");
                made ??= now;
            }
            return made;
        }
        finally
        {
            foreach (GCHandle pin in pins)
            {
                Executor.Invalidate(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }
    }

    private static (int Node, int Width)[] Products(GraphProgramBuilder g, int x, int[] w, Matrix[] matrices)
        => matrices.Select((m, i) => (Product(g, w[i], x, m.Floats), m.Outputs)).ToArray();

    private void AssertRowsAlone(Matrix[] matrices, int values, int taken, bool alone)
    {
        float[] x = Rows(5, values, 9);
        Matrix[] fours = Array.ConvertAll(matrices, m => m.InFours());
        // The launches take eight each, those of many rows first; a single one that is left over is ggml-cuda's, whose sums of several rows round otherwise.
        int left = matrices.Length % 8 == 1 ? Enumerable.Range(0, matrices.Length).OrderByDescending(i => matrices[i].Outputs).Last() : -1;
        float[][][] own = Enumerable.Range(0, 9).Select(t => Run(x[(t * values)..((t + 1) * values)], values, 1, fours, grouped: false, (g, r, w) => Products(g, r, w, fours))).ToArray();
        // One row at a time, then two: any two of them.
        foreach ((int from, int rows) in new[] { (0, 1), (4, 1), (6, 1), (0, 2), (1, 2), (3, 2), (4, 2), (5, 2), (7, 2) })
        {
            long before = GgmlBasicOps.GroupedRowProducts;
            float[][] made = Run(x[(from * values)..((from + rows) * values)], values, rows, matrices, grouped: true, (g, r, w) => Products(g, r, w, matrices), runs: 4, alone);
            Assert.Equal(before + taken, GgmlBasicOps.GroupedRowProducts);
            for (int i = 0; i < matrices.Length; i++)
                for (int t = 0; t < rows; t++)
                {
                    int n = matrices[i].Outputs;
                    Span<float> actual = made[i].AsSpan(t * n, n), expected = own[from + t][i];
                    int off = 0;
                    double worst = 0;
                    for (int k = 0; k < n; k++)
                        if (actual[k] != expected[k]) (off, worst) = (off + 1, Math.Max(worst, Math.Abs(actual[k] - expected[k])));
                    double allowed = i == left ? 1e-6 * expected.ToArray().Max(Math.Abs) : 0;
                    Assert.True(worst <= allowed, $"matrix {i} (format {matrices[i].Format}), row {from + t}, one of {rows}: {off} of {n} values differ, by up to {worst:E2}");
                }
        }
        // Past two rows, and without the program's word for it, each product is a node of its own.
        long last = GgmlBasicOps.GroupedRowProducts;
        foreach (int rows in new[] { 3, 8 })
            _ = Run(x[..(rows * values)], values, rows, fours, grouped: true, (g, r, w) => Products(g, r, w, fours));
        _ = Run(x[..values], values, 1, fours, grouped: false, (g, r, w) => Products(g, r, w, fours));
        Assert.Equal(last, GgmlBasicOps.GroupedRowProducts);
        output.WriteLine($"{matrices.Length} matrices, {taken} of them in groups: the bits of each row's own products");
    }

    /// <summary>Up to eight matrices of any formats and widths in a launch, a ninth in a product of its own (the shortest one, ggml's: see <see cref="Matrix.InFours"/>); a float
    /// matrix's rows in one, two or four parts.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(3072, new[] { Q5K, Q4K, Q5K, Q6K, Q8, Q8 }, new[] { 3072, 1024, 1536, 512, 24, 72 }, 6)]                       // Mistral 5's recurrent layer
    [InlineData(3072, new[] { Q5K, Q8, Q8, Q8, GraphFormat.F32 }, new[] { 4096, 256, 256, 128, 4 }, 5)]                         // its attention layer
    [InlineData(3072, new[] { GraphFormat.BF16, Q8 }, new[] { 513, 768 }, 2)]                                                    // its router beside its experts' input
    [InlineData(768, new[] { IQ4XS, Q3K, Q2K, IQ3XXS, IQ3S, Q40, Q4K, Q6K, Q8 }, new[] { 33, 9, 7, 100, 64, 31, 300, 5, 4 }, 8)]
    [InlineData(768, new[] { Q5K, Q4K, Q6K, Q8, Q3K }, new[] { 200, 100, 70, 30, 1 }, 5)]                                       // (lanes of a warp with one block and with two)
    [InlineData(8192, new[] { Q4K, GraphFormat.F32, GraphFormat.BF16 }, new[] { 64, 5, 3 }, 3)]
    [InlineData(256, new[] { Q8, Q5K, GraphFormat.F32 }, new[] { 40, 41, 42 }, 3)]
    public void EveryRowIsItsOwnProduct(int values, int[] formats, int[] outputs, int taken)
        => AssertRowsAlone(formats.Select((f, i) => Matrix.Of(30 + i, f, values, outputs[i])).ToArray(), values, taken, alone: false);

    /// <summary>The same for a step whose rows are to be computed as one-row steps (<see cref="GraphProgram.RowSteps"/>).</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void AStepOfRowsAloneIsGroupedToo()
    {
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        AssertRowsAlone([Matrix.Of(41, Q5K, 1536, 256), Matrix.Of(42, Q4K, 1536, 700), Matrix.Of(43, Q8, 1536, 24)], 1536, 3, alone: true);
    }

    /// <summary>A product whose rows are a bounded square that it alone reads takes the squaring along; one whose squares something else reads too does not.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q5K, 4096, 768, false)]
    [InlineData(Q4K, 1024, 300, false)]
    [InlineData(Q8, 1024, 300, true)]
    public void AProductTakesTheSquaresBeforeIt(int format, int inner, int outputs, bool read)
    {
        Matrix up = Matrix.Of(51, Q5K, 512, inner), down = Matrix.Of(52, format, inner, outputs);
        (int, int)[] Build(GraphProgramBuilder g, int x, int[] w)
        {
            int act = g.Op(GraphOp.Tanh, g.Op(GraphOp.Scale, [g.Op(GraphOp.MulMat, w[0], x)], default, [1 / Limit]));
            act = g.Op(GraphOp.Sqr, g.Op(GraphOp.Relu, g.Op(GraphOp.Scale, [act], default, [Limit])));
            int made = g.Op(GraphOp.MulMat, w[1], act);
            return read ? [(made, outputs), (act, inner)] : [(made, outputs)];
        }
        float[] x = Rows(53, 512, 4)[(2 * 512)..];
        for (int i = 0; i < x.Length; i++) x[i] = Math.Clamp(x[i], -20, 20) * 3;
        foreach (int rows in new[] { 1, 2 })
        {
            long before = GgmlBasicOps.GroupedRowProducts;
            float[][] made = Run(x[..(rows * 512)], 512, rows, [up, down], grouped: true, Build, runs: 3);
            Assert.Equal(before + (read ? 0 : 1), GgmlBasicOps.GroupedRowProducts);
            double worst = 0;
            for (int t = 0; t < rows; t++)
            {
                float[] own = Run(x[(t * 512)..((t + 1) * 512)], 512, 1, [up, down], grouped: false, Build)[0];
                double off = 0, all = 0;
                for (int k = 0; k < outputs; k++)
                {
                    double d = made[0][t * outputs + k] - own[k];
                    (off, all) = (off + d * d, all + own[k] * (double)own[k]);
                }
                worst = Math.Max(worst, all == 0 ? off : Math.Sqrt(off / all));
            }
            output.WriteLine($"{rows} rows: {worst:E1} from ggml's ops of a row alone");
            // (ggml-cuda sums several rows in another order; a square near the middle of two codes may fall to either.)
            Assert.True(worst <= (read ? 2e-2 : 1e-4), $"{worst:E2}");
        }
    }

    /// <summary>What reads a grouped product through a view, sums it with another one, or is itself an output gets the product; one that nothing reads is not computed.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    public void ViewsAndOutputsOfAGroupedProductHold(int rows)
    {
        Matrix[] matrices = [Matrix.Of(61, Q4K, 1024, 96), Matrix.Of(62, Q8, 1024, 96), Matrix.Of(63, GraphFormat.F32, 1024, 64), Matrix.Of(64, Q5K, 1024, 32)];
        (int, int)[] Build(GraphProgramBuilder g, int x, int[] w)
        {
            int a = g.Op(GraphOp.MulMat, w[0], x), b = g.Op(GraphOp.MulMat, w[1], x), c = Product(g, w[2], x, floats: true);
            _ = g.Op(GraphOp.MulMat, w[3], x);
            int part = g.Op(GraphOp.View, [g.Op(GraphOp.Reshape, [a], [32, 3, rows])], [3, 32, 2, rows, 1, 4 * 32, 4 * 96, 0, 0]);   // two of three lines a row
            return [(g.Op(GraphOp.Add, a, b), 96), (b, 96), (g.Op(GraphOp.Mul, g.Op(GraphOp.Scale, [c], default, [2f]), c), 64), (g.Op(GraphOp.Neg, part), 64)];
        }
        float[] x = Rows(65, 1024, rows);
        long before = GgmlBasicOps.GroupedRowProducts;
        float[][] made = Run(x, 1024, rows, matrices, grouped: true, Build, runs: 3);
        Assert.Equal(before + 3, GgmlBasicOps.GroupedRowProducts);
        for (int t = 0; t < rows; t++)
        {
            float[][] own = Run(x[(t * 1024)..((t + 1) * 1024)], 1024, 1, matrices, grouped: false, (g, r, w) =>
            {
                int a = g.Op(GraphOp.MulMat, w[0], r), b = g.Op(GraphOp.MulMat, w[1], r), c = Product(g, w[2], r, floats: true);
                return [(a, 96), (b, 96), (c, 64)];
            });
            for (int k = 0; k < 96; k++)
            {
                Assert.Equal(own[0][k] + own[1][k], made[0][t * 96 + k]);
                Assert.Equal(own[1][k], made[1][t * 96 + k]);
                if (k >= 64) continue;
                Assert.Equal(own[2][k] * 2 * own[2][k], made[2][t * 64 + k]);
                Assert.Equal(-own[0][k], made[3][t * 64 + k]);
            }
        }
    }
}
