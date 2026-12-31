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
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's products of a decode or verify step on the tensor API (tsg_metal_step.h): the F32 product to a few parts in ten
/// million, a row's bits the same however many rows the step has, and ggml's own nodes where the kernels do not run.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed partial class MetalStepKernelTests(ITestOutputHelper output)
{
    /// <summary>The kernels are a switch of the process: nothing else compiles a graph while a test has set it.</summary>
    public const string Serial = "Metal step kernels (process switch)";

    private const int MaxRows = 16, Q8 = 8;

    /// <summary>A Q8_0 matrix [columns, rows] of random codes, among them -128 and 127, its scales over two decades.</summary>
    private static byte[] Matrix(int columns, int rows, int seed)
    {
        var rng = new Random(seed);
        byte[] raw = new byte[columns / 32 * 34 * rows];
        rng.NextBytes(raw);
        for (int at = 0; at < raw.Length; at += 34)
            BitConverter.TryWriteBytes(raw.AsSpan(at), (Half)(float)(3e-4 * Math.Pow(100, rng.NextDouble()) * (rng.Next(8) == 0 ? -1 : 1)));
        return raw;
    }

    /// <summary>Rows of activations over six decades, among them a huge value, a tiny one, a run of zeros, a row near 1e-9, one
    /// near 1e6 and one of zeros.</summary>
    private static float[][] Rows(int columns, int seed)
    {
        var rng = new Random(seed);
        float[][] rows = Enumerable.Range(0, MaxRows).Select(_ => Enumerable.Range(0, columns)
            .Select(_ => (float)((rng.NextDouble() * 2 - 1) * Math.Exp(4 * (rng.NextDouble() * 2 - 1)))).ToArray()).ToArray();
        rows[0][5] = 3.0e7f;
        rows[1][columns - 1] = 1.0e-30f;
        Array.Clear(rows[3], columns / 2, 32 <= columns / 2 ? 32 : 8);
        for (int k = 0; k < columns; k++) (rows[4][k], rows[5][k]) = (rows[4][k] * 3.0e-9f, rows[5][k] * 2.0e6f);
        Array.Clear(rows[7]);
        return rows;
    }

    /// <summary>The products [matrixRows, rows] of each window's rows, a step a window; the rows lie <paramref name="stride"/>
    /// values apart.</summary>
    private static List<float[]> Run(byte[] matrix, int columns, int matrixRows, float[][] pool, int stride, params int[][] windows)
    {
        const long f = sizeof(float);
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle weight = GCHandle.Alloc(matrix, GCHandleType.Pinned);
        var results = new List<float[]>();
        try
        {
            foreach (int[] window in windows)
            {
                int rows = window.Length;
                var g = new GraphProgramBuilder(record: true);
                int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [stride, rows], IntPtr.Zero, f * stride * rows);
                int w = g.Leaf(GraphLeafRole.Weight, 8, [columns, matrixRows], weight.AddrOfPinnedObject(), matrix.Length);
                int read = stride == columns ? x : g.Op(GraphOp.View, [x], [2, columns, rows, 1, 1, f * stride, 0, 0, 0]);
                g.Output(g.Op(GraphOp.MulMat, [w, read]), (long)matrixRows * rows);
                using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
                var data = new float[stride * rows];
                for (int t = 0; t < rows; t++) pool[window[t]].CopyTo(data, t * stride);
                GCHandle a = GCHandle.Alloc(data, GCHandleType.Pinned);
                try
                {
                    Assert.True(plan.Run([x], [a.AddrOfPinnedObject()], [f * data.Length]), plan.LastError);
                }
                finally
                {
                    a.Free();
                }
                results.Add((float[])plan.Outputs[0].Clone());
            }
            return results;
        }
        finally
        {
            GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(weight.AddrOfPinnedObject());
            weight.Free();
        }
    }

    private static long Taken(Action run)
    {
        long before = GgmlMetalStepKernels.Nodes;
        run();
        return GgmlMetalStepKernels.Nodes - before;
    }

    /// <summary>The product in double precision, and per output the sum of its terms' magnitudes.</summary>
    private static (double Value, double Terms) Exact(byte[] matrix, int columns, int row, float[] x)
    {
        double value = 0, terms = 0;
        int rowBytes = columns / 32 * 34;
        for (int b = 0; b < columns / 32; b++)
        {
            int at = row * rowBytes + b * 34;
            double scale = (double)BitConverter.ToHalf(matrix, at);
            for (int i = 0; i < 32; i++)
            {
                double term = scale * (sbyte)matrix[at + 2 + i] * x[b * 32 + i];
                value += term;
                terms += Math.Abs(term);
            }
        }
        return (value, terms);
    }

    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(32, 16)]
    [InlineData(64, 20)]
    [InlineData(256, 512)]
    [InlineData(512, 2048)]
    [InlineData(2048, 100)]
    [InlineData(2048, 1024)]
    [InlineData(4096, 64)]
    [InlineData(8192, 260)]
    public void ADenseProductIsTheExactOneWhateverTheStepsRows(int columns, int matrixRows) => ExactDense(columns, matrixRows);

    /// <summary>A GPU whose threadgroups have room for fewer threads (the limit falls with the registers that a kernel takes) shares a sum among
    /// fewer simdgroups: as exact, and a row's bits the same whatever rows its step has, also where one of a product's kernels has less room.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData("tsg_step_dense", 1023)]
    [InlineData("tsg_step_dense", 256)]
    [InlineData("tsg_step_dense", 32)]
    [InlineData("tsg_step_dense_q8_8", 512)]
    [InlineData("tsg_step_dense_q8_16", 511)]
    public void ADenseProductInLessRoomIsAsExact(string kernels, int threads)
    {
        float[][] own = ExactDense(4096, 64), less;
        using (new MetalThreads(threads, kernels)) less = ExactDense(4096, 64);
        AssertOtherSums(own, less);
    }

    /// <summary>Rows summed in another order: fewer simdgroups took part.</summary>
    private static void AssertOtherSums(float[][] own, float[][] less)
        => Assert.Contains(Enumerable.Range(0, own.Length), t => !own[t].AsSpan().SequenceEqual(less[t]));

    /// <summary>Where not even one simdgroup a sum has room, the step that asks for the kernel fails and says so, and the plans built after it run
    /// ggml's.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void AKernelWithoutRoomIsLeftOutOfLaterPlans()
    {
        byte[] matrix = Matrix(256, 64, 3);
        float[][] pool = Rows(256, 41);
        float[] y = null, ggml;
        void Product() => y = Run(matrix, 256, 64, pool, 256, [0, 1])[0];
        int LeftOut() => GgmlGraphExecutor.For(GgmlBackendType.Metal).KernelsLeftOut;
        using (new MetalStepParts(0))
        {
            Product();
            ggml = y;
        }
        using var parts = new MetalStepParts(GgmlMetalStepKernels.Dense);
        Assert.Equal((1, 0), (Taken(Product), LeftOut()));
        using (new MetalThreads(31, "tsg_step_dense"))
        {
            Assert.Contains("tsg_step_dense_q8_8 runs in 31 threads a threadgroup", Assert.ThrowsAny<Exception>(Product).Message);
            Assert.Equal(1, LeftOut());
            Assert.Equal((0, 1), (Taken(Product), LeftOut()));
            Assert.Equal(ggml, y);
        }
        Assert.Equal((1, 0), (Taken(Product), LeftOut()));   // (its own room again)
    }

    /// <summary>The product of 16 rows, held to the exact one.</summary>
    private float[][] ExactDense(int columns, int matrixRows)
    {
        byte[] matrix = Matrix(columns, matrixRows, 3);
        float[][] pool = Rows(columns, 41);
        List<float[]> steps = null;
        using (new MetalStepParts(GgmlMetalStepKernels.Dense))
            Assert.Equal(Windows.Length, Taken(() => steps = Run(matrix, columns, matrixRows, pool, columns + 32, Windows)));
        float[][] rows = SameBits($"[{columns}, {matrixRows}]", Windows, steps, matrixRows);
        List<float[]> ggml;
        using (new MetalStepParts(0)) ggml = Run(matrix, columns, matrixRows, pool, columns, Enumerable.Range(0, MaxRows).Select(r => new[] { r }).ToArray());
        for (int t = 0; t < MaxRows; t++)
        {
            double worst = 0, ggmls = 0;
            for (int n = 0; n < matrixRows; n++)
            {
                (double value, double terms) = Exact(matrix, columns, n, pool[t]);
                worst = Math.Max(worst, Math.Abs(rows[t][n] - value) / Math.Max(terms, 1e-300));
                ggmls = Math.Max(ggmls, Math.Abs(ggml[t][n] - value) / Math.Max(terms, 1e-300));
            }
            output.WriteLine($"[{columns}, {matrixRows}], row {t}: {worst:E2} of the terms' magnitude off the exact product, ggml's kernel {ggmls:E2}");
            Assert.True(worst < 1e-6, $"[{columns}, {matrixRows}], row {t}: {worst:E2} of the terms' magnitude off the exact product, ggml's kernel {ggmls:E2}");
        }
        return rows;
    }

    /// <summary>A matrix [columns, rows] in a format a prompt's products take, its values about <paramref name="scale"/>.</summary>
    private static byte[] Weights(int format, int columns, int rows, double scale, int seed)
    {
        if (format == Q8) return Matrix(columns, rows, seed);
        if (format is Q4K or Q5K or Q6K) return KQuant(format, columns, rows, new Random(seed));
        float[] values = Normal(new Random(seed), columns * rows, scale);
        return format == GraphFormat.F32 ? MemoryMarshal.AsBytes<float>(values).ToArray()
            : format == GraphFormat.BF16 ? MemoryMarshal.AsBytes<ushort>(Array.ConvertAll(values, v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16))).ToArray()
            : MemoryMarshal.AsBytes<Half>(Array.ConvertAll(values, v => (Half)v)).ToArray();
    }

    /// <summary>Row <paramref name="row"/> of such a matrix in double precision.</summary>
    private static double[] WeightRow(int format, byte[] matrix, int columns, int row)
    {
        var values = new double[columns];
        if (format is Q4K or Q5K or Q6K)
        {
            var row32 = new float[columns];
            NativeDequant.DequantizeToFloat32(format, matrix, row * (int)NativeDequant.RowSize(format, columns), row32, 0, columns);
            return Array.ConvertAll(row32, v => (double)v);
        }
        for (int k = 0; k < columns; k++)
        {
            int at = row * columns + k, block = (row * (columns / 32) + k / 32) * 34;
            values[k] = format switch
            {
                Q8 => (double)BitConverter.ToHalf(matrix, block) * (sbyte)matrix[block + 2 + k % 32],
                GraphFormat.F32 => BitConverter.ToSingle(matrix, 4 * at),
                GraphFormat.BF16 => BitConverter.UInt32BitsToSingle((uint)BitConverter.ToUInt16(matrix, 2 * at) << 16),
                _ => (double)BitConverter.ToHalf(matrix, 2 * at),
            };
        }
        return values;
    }

    /// <summary>A prompt's rows go into their products as halves, each row with a power of two of its own (one node for all products of
    /// the same rows): a value is off the exact one by the rounding of its operands, whatever the format, the rows of the step and the
    /// size of the row's values. A row's values hardly depend on the rows beside it, but where a matrix of F32 values that are no halves
    /// or bfloats is rounded in one way for a few rows and in another for many.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(Q8, 2048, 512, 100)]
    [InlineData(Q8, 512, 2048, 17)]
    [InlineData(Q8, 4096, 34, 33)]
    [InlineData(Q8, 128, 7, 1100)]
    [InlineData(GraphFormat.F32, 2048, 256, 64)]
    [InlineData(GraphFormat.F32, 1024, 1, 40)]
    [InlineData(GraphFormat.F16, 1152, 200, 50)]
    [InlineData(GraphFormat.BF16, 2048, 130, 45)]
    [InlineData(GraphFormat.F16, 4304, 70, 40)]      // floats end in half a run of 32 inputs
    [InlineData(GraphFormat.F32, 1040, 33, 17)]
    [InlineData(GraphFormat.BF16, 176, 64, 90)]
    [InlineData(GraphFormat.F16, 144, 2050, 200)]
    [InlineData(GraphFormat.F16, 128, 128, 2100)]    // 64 tiles of 64 x 64 and more, read where the matrix lies
    [InlineData(GraphFormat.BF16, 256, 132, 1400)]
    [InlineData(GraphFormat.F32, 4304, 1156, 200)]
    [InlineData(Q6K, 2048, 9000, 9)]
    [InlineData(Q6K, 2048, 512, 64)]
    [InlineData(Q6K, 1024, 98, 33)]
    [InlineData(Q6K, 256, 2048, 300)]
    [InlineData(Q4K, 3072, 9216, 9)]
    [InlineData(Q4K, 256, 40, 64)]
    [InlineData(Q4K, 1024, 98, 33)]
    [InlineData(Q5K, 3072, 4608, 16)]
    [InlineData(Q5K, 4096, 3072, 32)]
    [InlineData(Q5K, 768, 2048, 300)]
    public void APromptsDenseProductIsAsExactAsItsHalves(int format, int columns, int matrixRows, int rows)
    {
        byte[] first = Weights(format, columns, matrixRows, 0.02, 3), second = Weights(format, columns, 2, 0.5, 4);
        float[][] pool = Rows(columns, 41);
        float[] x = Enumerable.Range(0, rows).SelectMany(t => pool[t % MaxRows]).ToArray();
        float[][] y = null, few = null;
        int least = Math.Min(rows, 17);
        float[][] Products(int count) => Step([(format, [columns, matrixRows], first), (format, [columns, 2], second)], [([columns, count], x[..(columns * count)])],
            (g, w, i) => [(g.Op(GraphOp.MulMat, w[0], i[0]), (long)matrixRows * count), (g.Op(GraphOp.MulMat, w[1], i[0]), 2L * count)]);
        using (new MetalStepParts(GgmlMetalStepKernels.Dense))
        {
            Assert.Equal(3, Taken(() => y = Products(rows)));   // the rows' halves and the two products
            few = Products(least);
        }
        foreach ((byte[] matrix, int height, float[] values, float[] others) in new[] { (first, matrixRows, y[0], few[0]), (second, 2, y[1], few[1]) })
        {
            double worst = 0, sum = 0, apart = 0;
            for (int n = 0; n < height; n++)
            {
                double[] w = WeightRow(format, matrix, columns, n);
                for (int t = 0; t < rows; t++)
                {
                    float[] row = pool[t % MaxRows];
                    double exact = 0, size = 0;
                    for (int k = 0; k < columns; k++) { double term = w[k] * row[k]; exact += term; size += term * term; }
                    double off = Math.Abs(values[t * height + n] - exact) / Math.Max(Math.Sqrt(size), 1e-300);
                    (worst, sum) = (Math.Max(worst, double.IsNaN(off) ? double.PositiveInfinity : off), sum + off * off);
                    if (t < least) apart = Math.Max(apart, Math.Abs((double)values[t * height + n] - others[t * height + n]) / Math.Max(Math.Sqrt(size), 1e-300));
                }
            }
            string line = $"format {format} [{columns}, {height}], {rows} rows: {Math.Sqrt(sum / height / rows):E2} of the terms' root sum of squares off the exact product, at worst {worst:E2}; "
                + $"{apart:E2} from the same row in a step of {least}";
            output.WriteLine(line);
            Assert.True(Math.Sqrt(sum / height / rows) < 6e-4 && worst < 4e-3 && apart < (format == GraphFormat.F32 ? 4e-3 : 2e-5), line);
        }
    }

    /// <summary>What a graph does to a product's rows right after it.</summary>
    public enum After { Bias, Residual, BiasAndResidual, Gelu, BiasAndGelu }

    private static double Gelu(double v) => v / (1 + Math.Exp(-2 * Math.Sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));

    /// <summary>A bias, a residual and a GELU of many rows are part of the node of the product before them, which writes what the ops would:
    /// in tiles of its own and, of float matrices that make tiles enough, from the matrix where it lies.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(Q8, 512, 260, 40, After.BiasAndResidual)]
    [InlineData(Q8, 256, 64, 17, After.Gelu)]
    [InlineData(Q6K, 256, 100, 33, After.Residual)]
    [InlineData(Q5K, 512, 1024, 16, After.BiasAndResidual)]
    [InlineData(Q4K, 768, 96, 40, After.Gelu)]
    [InlineData(GraphFormat.F16, 1152, 36, 33, After.BiasAndGelu)]
    [InlineData(GraphFormat.F32, 1040, 32, 50, After.Bias)]
    [InlineData(GraphFormat.F16, 144, 4304, 70, After.BiasAndGelu)]          // from here on 64 tiles of 64 x 64 and more
    [InlineData(GraphFormat.BF16, 176, 516, 600, After.BiasAndResidual)]
    [InlineData(GraphFormat.F32, 128, 1028, 400, After.Gelu)]
    [InlineData(GraphFormat.F16, 128, 64, 4100, After.Residual)]
    public void AProductTakesWhatFollowsItAlong(int format, int columns, int matrixRows, int rows, After after)
    {
        byte[] matrix = Weights(format, columns, matrixRows, 0.02, 5);
        float[][] pool = Rows(columns, 43);
        float[] x = Enumerable.Range(0, rows).SelectMany(t => pool[t % MaxRows]).ToArray();
        float[] bias = Normal(new Random(6), matrixRows), residual = Normal(new Random(7), matrixRows * rows, 3);
        bool biased = after is After.Bias or After.BiasAndResidual or After.BiasAndGelu, added = after is After.Residual or After.BiasAndResidual, gelu = after is After.Gelu or After.BiasAndGelu;
        float[] y = null;
        using (new MetalStepParts(GgmlMetalStepKernels.Dense))
            Assert.Equal(2, Taken(() => y = Step([(format, [columns, matrixRows], matrix), (GraphFormat.F32, [matrixRows], bias)], [([columns, rows], x), ([matrixRows, rows], residual)], (g, w, i) =>
            {
                int p = g.Op(GraphOp.MulMat, w[0], i[0]);
                if (biased) p = g.Op(GraphOp.Add, p, w[1]);
                if (added) p = after == After.Residual ? g.Op(GraphOp.Add, i[1], p) : g.Op(GraphOp.Add, p, i[1]);
                return [(gelu ? g.Op(GraphOp.Gelu, [p]) : p, (long)matrixRows * rows)];
            })[0]));
        double worst = 0;
        for (int n = 0; n < matrixRows; n++)
        {
            double[] w = WeightRow(format, matrix, columns, n);
            var products = new (double Value, double Size)[MaxRows];
            for (int r = 0; r < Math.Min(rows, MaxRows); r++)
            {
                for (int k = 0; k < columns; k++) { double term = w[k] * pool[r][k]; products[r].Value += term; products[r].Size += term * term; }
                products[r].Size = Math.Sqrt(products[r].Size);
            }
            for (int t = 0; t < rows; t++)
            {
                (double value, double size) = products[t % MaxRows];
                double b = biased ? bias[n] : 0, r = added ? residual[t * matrixRows + n] : 0, exact = value + b + r;
                double off = Math.Abs(y[t * matrixRows + n] - (gelu ? Gelu(exact) : exact)) / (4e-3 * size + 1e-6 * (Math.Abs(value) + Math.Abs(b) + Math.Abs(r)) + 1e-30);
                worst = Math.Max(worst, double.IsNaN(off) ? double.PositiveInfinity : off);
            }
        }
        output.WriteLine($"format {format} [{columns}, {matrixRows}], {rows} rows, {after}: at worst {worst:F3} of what the halves allow");
        Assert.True(worst < 1, $"{worst}");
    }

    /// <summary>The FFN of a picture tower and the projections behind an RMS norm: the norm's rows become the first product's halves, a
    /// product's GELU'd rows the next one's, three nodes in all.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(GraphFormat.F16, 144, 4304, 70, false, true)]
    [InlineData(GraphFormat.BF16, 1152, 176, 20, false, false)]
    [InlineData(GraphFormat.F32, 128, 1024, 400, true, false)]
    [InlineData(Q8, 512, 1024, 33, true, false)]
    public void ANormAndAnFfnAreThreeNodes(int format, int columns, int inner, int rows, bool rms, bool beta)
    {
        const float eps = 1e-6f;
        byte[] up = Weights(format, columns, inner, 0.02, 8), down = Weights(format, inner, columns, 0.02, 9);
        float[] gamma = Normal(new Random(10), columns), shift = Normal(new Random(11), columns, 0.3), first = Normal(new Random(12), inner, 0.2), second = Normal(new Random(13), columns, 0.2);
        float[][] pool = Rows(columns, 45);
        float[] x = Enumerable.Range(0, rows).SelectMany(t => pool[t % MaxRows]).ToArray(), y = null;
        using (new MetalStepParts(GgmlMetalStepKernels.Dense))
            Assert.Equal(3, Taken(() => y = Step([(format, [columns, inner], up), (format, [inner, columns], down), (GraphFormat.F32, [columns], gamma), (GraphFormat.F32, [columns], shift),
                (GraphFormat.F32, [inner], first), (GraphFormat.F32, [columns], second)], [([columns, rows], x)], (g, w, i) =>
            {
                int n = g.Op(GraphOp.Mul, g.Op(rms ? GraphOp.RmsNorm : GraphOp.Norm, [i[0]], [], [eps]), w[2]);
                if (beta) n = g.Op(GraphOp.Add, n, w[3]);
                int h = g.Op(GraphOp.Gelu, [g.Op(GraphOp.Add, g.Op(GraphOp.MulMat, w[0], n), w[4])]);
                return [(g.Op(GraphOp.Add, i[0], g.Op(GraphOp.Add, g.Op(GraphOp.MulMat, w[1], h), w[5])), (long)columns * rows)];
            })[0]));
        double[][] ups = Enumerable.Range(0, inner).Select(n => WeightRow(format, up, columns, n)).ToArray(), downs = Enumerable.Range(0, columns).Select(n => WeightRow(format, down, inner, n)).ToArray();
        double worst = 0;
        for (int t = 0; t < rows; t++)
        {
            double[] row = Array.ConvertAll(pool[t % MaxRows], v => (double)v);
            double mean = rms ? 0 : row.Average(), factor = 1 / Math.Sqrt(row.Sum(v => (v - mean) * (v - mean)) / columns + eps);
            double[] n = row.Select((v, k) => (v - mean) * factor * gamma[k] + (beta ? shift[k] : 0)).ToArray();
            double[] h = ups.Select((w, k) => Gelu(w.Zip(n, (a, b) => a * b).Sum() + first[k])).ToArray();
            double off = 0, all = 0;
            for (int k = 0; k < columns; k++)
            {
                double ffn = downs[k].Zip(h, (a, b) => a * b).Sum() + second[k], error = y[t * columns + k] - (row[k] + ffn);
                double rounding = 1e-6 * Math.Abs(row[k]);
                error = Math.Max(0, Math.Abs(error) - rounding);
                (off, all) = (off + error * error, all + ffn * ffn);
            }
            double relative = Math.Sqrt(off / all);
            worst = Math.Max(worst, double.IsNaN(relative) ? double.PositiveInfinity : relative);
        }
        output.WriteLine($"format {format} [{columns}, {inner}], {rows} rows: a row's FFN at worst {worst:E2} off the exact one");
        Assert.True(worst < 2e-3, $"{worst}");
    }

    /// <summary>2 to 8 rows times a K-quant matrix (tsg_metal_few_rows.h), of a decode or verify step: as exact as F32's products, and a row's bits the same
    /// whatever rows it is beside. The rows are normed and scaled ones, or a clamped squared ReLU's: the kernel's halves need their largest value. Other rows'
    /// products, and those that ggml-metal's kernels finish first, are ggml's; more rows are multiplied in halves.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(Q4K, 256, 32)]
    [InlineData(Q5K, 768, 96)]
    [InlineData(Q4K, 1536, 4128)]
    [InlineData(Q5K, 3072, 4608)]
    [InlineData(Q5K, 4096, 3072)]
    [InlineData(Q6K, 256, 64)]
    [InlineData(Q6K, 768, 4128)]
    [InlineData(Q6K, 3072, 3072)]
    public void AFewRowsOfAKQuantMatrixAreAsExactAsF32(int format, int columns, int matrixRows)
    {
        const float eps = 1e-5f, limit = 16;
        byte[] matrix = KQuant(format, columns, matrixRows, new Random(61)), back = KQuant(format, columns, columns, new Random(64));
        float[] gain = Normal(new Random(62), columns);
        float[][] pool = Rows(columns, 63);
        float[][] ProductsWith(byte[] values, int height, int[] window, bool normed) => Step([(format, [columns, height], values), (GraphFormat.F32, [columns], gain)],
            [([columns, window.Length], window.SelectMany(t => pool[t]).ToArray())], (g, w, i) =>
        {
            int n = g.Op(GraphOp.Mul, g.Op(GraphOp.RmsNorm, [i[0]], [], [eps]), w[1]);
            return [(n, (long)columns * window.Length), (g.Op(GraphOp.MulMat, w[0], normed ? n : i[0]), (long)height * window.Length)];
        });
        float[][] Products(int[] window, bool normed) => ProductsWith(matrix, matrixRows, window, normed);

        using var parts = new MetalStepParts(GgmlMetalStepKernels.Dense);
        int[][] windows = [.. Windows.Where(w => w.Length <= 8 && w.Length >= (format == Q4K ? 3 : 2)), [12, 9, 10, 13, 14, 15]];
        var steps = new List<float[]>();
        var rows = new float[MaxRows][];
        Assert.Equal(windows.Length, Taken(() =>
        {
            foreach (int[] window in windows)
            {
                float[][] o = Products(window, normed: true);
                for (int t = 0; t < window.Length; t++) rows[window[t]] = o[0].AsSpan(t * columns, columns).ToArray();
                steps.Add(o[1]);
            }
        }));
        float[][] products = SameBits($"format {format} [{columns}, {matrixRows}]", windows, steps, matrixRows);
        double worst = 0;
        for (int t = 0; t < MaxRows; t++)
        {
            if (rows[t] is null) continue;
            double[] exact = Product(format, matrix, columns, 0, matrixRows, Array.ConvertAll(rows[t], v => (double)v));
            double all = exact.Sum(v => v * v), off = exact.Zip(products[t], (a, b) => (a - b) * (a - b)).Sum();
            worst = Math.Max(worst, all == 0 ? off : Math.Sqrt(off / all));
        }
        output.WriteLine($"format {format} [{columns}, {matrixRows}]: a row at worst {worst:E2} off the exact one");
        Assert.True(worst < 1e-6, $"{worst}");

        Assert.Equal(0, Taken(() => { Products([0], true); Products([0, 1, 2], normed: false); }));
        Assert.Equal(2, Taken(() => Products([.. Enumerable.Range(0, 9)], true)));   // the rows' halves and their product
        if (format == Q6K && columns == 256) Assert.Equal((0, 1), (Taken(() => ProductsWith(KQuant(Q6K, 256, 8224, new Random(65)), 8224, [0, 1, 2], true)), Taken(() => ProductsWith(KQuant(Q6K, 256, 8192, new Random(65)), 8192, [0, 1, 2], true))));

        // An FFN of two products with relu(16 tanh(u / 16))^2 between them: the first one's kernel writes that in place of u, for the rows of a long window as the
        // second one's halves. Something else that reads it has ggml's.
        float[][] Ffn(int rows, bool read) => Step([(format, [columns, columns], back), (GraphFormat.F32, [columns], gain)],
            [([columns, rows], Enumerable.Range(0, rows).SelectMany(t => pool[(8 + t) % MaxRows]).ToArray())], (g, w, i) =>
        {
            int u = g.Op(GraphOp.MulMat, w[0], g.Op(GraphOp.Mul, g.Op(GraphOp.RmsNorm, [i[0]], [], [eps]), w[1]));
            int bounded = g.Op(GraphOp.Scale, [g.Op(GraphOp.Tanh, [g.Op(GraphOp.Scale, [u], [], [1 / limit])])], [], [limit]);
            int act = g.Op(GraphOp.Sqr, [g.Op(GraphOp.Relu, [bounded])]);
            (int, long) y = (g.Op(GraphOp.MulMat, w[0], act), (long)rows * columns);
            return read ? [y, (act, (long)rows * columns)] : [y];
        });
        foreach ((int count, int nodes, double bound) in new[] { (3, 2, 1e-6), (12, 3, 1e-3) })
        {
            float[][] alone = null, ffn = null;
            Assert.Equal(nodes, Taken(() => alone = Ffn(count, read: false)));
            Assert.Equal(nodes + 1, Taken(() => ffn = Ffn(count, read: true)));
            Assert.Equal(alone[0], ffn[0]);
            for (int t = 0; t < count; t++)
            {
                double[] exact = Product(format, back, columns, 0, columns, Array.ConvertAll(ffn[1].AsSpan(t * columns, columns).ToArray(), v => (double)v));
                double error = Math.Sqrt(exact.Zip(ffn[0].Skip(t * columns), (a, b) => (a - b) * (a - b)).Sum() / exact.Sum(v => v * v));
                output.WriteLine($"row {t} of {count} of an activation: {error:E2}");
                Assert.True(error < bound, $"row {t} of {count} of an activation: {error:E2}");
            }
        }
    }

    /// <summary>What a product's node does not take along, and that a product read by itself too is there for its reader.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void WhatElseFollowsAProductStaysAnOpOfItsOwn()
    {
        const int columns = 256, height = 64, rows = 40;
        byte[] matrix = Weights(GraphFormat.F16, columns, height + 2, 0.02, 14);
        float[] x = Normal(new Random(15), columns * rows), bias = Normal(new Random(16), height + 2), column = Normal(new Random(17), rows);
        float[][] Run(int mask, int nodes, int wide, Func<GraphProgramBuilder, int, int, int, int[]> emit)
        {
            using var parts = new MetalStepParts(mask);
            float[][] y = null;
            Assert.Equal(nodes, Taken(() => y = Step([(GraphFormat.F16, [columns, wide], matrix[..(2 * columns * wide)]), (GraphFormat.F32, [wide], bias[..wide])], [([columns, rows], x), ([1, rows], column)],
                (g, w, i) => emit(g, g.Op(GraphOp.MulMat, w[0], i[0]), w[1], i[1]).Select(o => (o, (long)wide * rows)).ToArray())));
            return y;
        }
        void Same(int nodes, int wide, Func<GraphProgramBuilder, int, int, int, int[]> emit)
        {
            float[][] ours = Run(GgmlMetalStepKernels.Dense, nodes, wide, emit), ggml = Run(0, 0, wide, emit);
            for (int o = 0; o < ours.Length; o++) Assert.InRange(Distance(ours[o], Array.ConvertAll(ggml[o], v => (double)v)), 0, 1e-3);
        }
        Same(3, height, (g, p, b, c) => [p, g.Op(GraphOp.Add, p, b)]);                                            // the product, and the product with its bias
        Same(3, height, (g, p, b, c) => { int s = g.Op(GraphOp.Add, p, b); return [s, g.Op(GraphOp.Gelu, [s])]; });
        Same(2, height, (g, p, b, c) => [g.Op(GraphOp.GeluErf, [p])]);
        Same(2, height, (g, p, b, c) => [g.Op(GraphOp.Gelu, [p], [1])]);                                          // the tanh form asked to be exact
        Same(2, height, (g, p, b, c) => [g.Op(GraphOp.Add, p, c)]);                                               // a value a row
        Same(2, height, (g, p, b, c) => [g.Op(GraphOp.Add, g.Op(GraphOp.Gelu, [p]), b)]);
        Same(2, height, (g, p, b, c) => [g.Op(GraphOp.Gelu, [g.Op(GraphOp.Gelu, [p])])]);
        Same(3, height, (g, p, b, c) => [g.Op(GraphOp.Add, p, g.Op(GraphOp.Add, p, b))]);                         // the sum of a product and of itself with its bias
        Same(2, height + 2, (g, p, b, c) => [g.Op(GraphOp.Add, p, b)]);                                           // columns that are no fours
    }

    /// <summary>What the kernels leave to ggml: a row alone, matrices whose rows they cannot write four at a time in a step of few rows,
    /// narrow ones in a step of many, and everything when they are off.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void OtherProductsStayGgmls()
    {
        byte[] matrix = Matrix(256, 64, 9);
        float[][] pool = Rows(256, 33);
        int[] Window(int rows) => Enumerable.Range(0, rows).Select(r => r % MaxRows).ToArray();
        using (new MetalStepParts(GgmlMetalStepKernels.Dense))
        {
            Assert.Equal(1, Taken(() => Run(matrix, 256, 64, pool, 256, Window(16))));
            Assert.Equal(0, Taken(() => Run(matrix, 256, 64, pool, 256, Window(1))));
            Assert.Equal(0, Taken(() => Run(matrix, 256, 62, pool, 256, Window(4))));
            Assert.Equal(2, Taken(() => Run(matrix, 256, 62, pool, 256, Window(17))));
            Assert.Equal(0, Taken(() => Run(matrix, 64, 128, Rows(64, 33), 64, Window(17))));
            foreach (int format in new[] { Q4K, Q5K, Q6K })   // rows of no known size
                foreach ((int rows, int nodes) in new[] { (1, 0), (8, 0), (9, 2) })
                    Assert.Equal(nodes, Taken(() => Step([(format, [256, 64], KQuant(format, 256, 64, new Random(9)))], [([256, rows], Pick(pool, Window(rows)))],
                        (g, w, x) => [(g.Op(GraphOp.MulMat, w[0], x[0]), 64L * rows)])));
            Assert.Equal(0, Taken(() => Step([(GraphFormat.F32, [1000, 2], new float[2000])], [([1000, 40], new float[40000])],
                (g, w, x) => [(g.Op(GraphOp.MulMat, w[0], x[0]), 80L)])));   // no whole tiles of columns
        }
        using (new MetalStepParts(0))
        {
            Assert.Equal(0, Taken(() => Run(matrix, 256, 64, pool, 256, Window(4))));
            Assert.Equal(0, Taken(() => Run(matrix, 256, 64, pool, 256, Window(17))));
        }
    }

    // ---- graphs of more than one operand

    private const long F = sizeof(float);

    private static int Reshape(GraphProgramBuilder g, int x, params long[] ne) => g.Op(GraphOp.Reshape, [x], ne);

    private static int View2(GraphProgramBuilder g, int x, long ne0, long ne1, long stride, long offset)
        => g.Op(GraphOp.View, [x], [2, ne0, ne1, 1, 1, stride, 0, 0, offset]);

    /// <summary>Runs one step: <paramref name="emit"/> adds the graph over the weights' leaves and the inputs' and names its outputs. The last <paramref name="states"/>
    /// of the weights are state, which the graph may write.</summary>
    private static float[][] Step((int Format, long[] Ne, Array Data)[] weights, (long[] Ne, float[] Data)[] inputs,
        Func<GraphProgramBuilder, int[], int[], (int Node, long Floats)[]> emit, Action<IGraphPlan> ran = null, int states = 0)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle[] pinned = weights.Select(w => GCHandle.Alloc(w.Data, GCHandleType.Pinned)).ToArray();
        GCHandle[] data = inputs.Select(x => GCHandle.Alloc(x.Data, GCHandleType.Pinned)).ToArray();
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int[] x = inputs.Select(i => g.Leaf(GraphLeafRole.Input, GraphFormat.F32, i.Ne, IntPtr.Zero, F * i.Data.Length)).ToArray();
            int[] w = weights.Select((m, i) => g.Leaf(i < weights.Length - states ? GraphLeafRole.Weight : GraphLeafRole.State, m.Format, m.Ne, pinned[i].AddrOfPinnedObject(), Buffer.ByteLength(m.Data))).ToArray();
            foreach ((int node, long floats) in emit(g, w, x)) g.Output(node, floats);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run(x, data.Select(d => d.AddrOfPinnedObject()).ToArray(), inputs.Select(i => F * i.Data.Length).ToArray()), plan.LastError);
            ran?.Invoke(plan);
            return plan.Outputs.Select(o => (float[])o.Clone()).ToArray();
        }
        finally
        {
            foreach (GCHandle p in pinned)
            {
                GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(p.AddrOfPinnedObject());
                p.Free();
            }
            foreach (GCHandle d in data) d.Free();
        }
    }

    private static float[] Normal(Random rng, int count, double scale = 1)
        => Enumerable.Range(0, count).Select(_ => (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()))).ToArray();

    private static float[] Pick(float[][] pool, int[] window) => window.SelectMany(r => pool[r]).ToArray();

    /// <summary>Windows of 2 to 16 of the pool's rows; <see cref="SameBits"/> compares what each gave a row.</summary>
    private static readonly int[][] Windows = [[3, 0], [5, 1], [6, 7, 8], [4, 2, 9, 10, 11], Enumerable.Range(0, 8).ToArray(), Enumerable.Range(4, 9).ToArray(),
        Enumerable.Range(0, 16).ToArray()];

    /// <summary>Every pool row's result, which must have the same bits in every window that has the row.</summary>
    private static float[][] SameBits(string what, int[][] windows, List<float[]> results, int width)
    {
        var rows = new float[MaxRows][];
        for (int i = 0; i < windows.Length; i++)
            for (int t = 0; t < windows[i].Length; t++)
            {
                float[] row = results[i].AsSpan(t * width, width).ToArray(), first = rows[windows[i][t]] ??= row;
                for (int n = 0; n < width; n++)
                    Assert.True(BitConverter.SingleToInt32Bits(first[n]) == BitConverter.SingleToInt32Bits(row[n]),
                        $"{what}, pool row {windows[i][t]}, value {n}: {row[n]:R} in a step of {windows[i].Length} rows, {first[n]:R} in an earlier one");
            }
        return rows;
    }

    private static double Distance(float[] actual, double[] exact)
    {
        double off = 0, all = 0;
        for (int i = 0; i < exact.Length; i++) (off, all) = (off + (actual[i] - exact[i]) * (actual[i] - exact[i]), all + exact[i] * exact[i]);
        return Math.Sqrt(off / Math.Max(all, 1e-300));
    }

    // ---- the expert layer

    /// <summary>Whole K-quant rows of random codes and scales.</summary>
    private static byte[] KQuant(int type, int columns, long rows, Random rng)
    {
        int block = (int)NativeDequant.RowSize(type, 256);
        byte[] raw = new byte[block * (columns / 256) * rows];
        rng.NextBytes(raw);
        for (int at = 0; at < raw.Length; at += block)
        {
            var scale = (Half)(float)(2e-5 * (1 + rng.NextDouble()) * (rng.Next(6) == 0 ? -1 : 1));
            if (type == (int)GgmlTensorType.Q6_K) BitConverter.TryWriteBytes(raw.AsSpan(at + block - 2), scale);
            else
            {
                BitConverter.TryWriteBytes(raw.AsSpan(at), scale);
                BitConverter.TryWriteBytes(raw.AsSpan(at + 2), (Half)(float)(3e-4 * (1 + rng.NextDouble())));
            }
        }
        return raw;
    }

    private static double[] Product(int type, byte[] matrix, int columns, int first, int rows, double[] x)
    {
        int bytes = (int)NativeDequant.RowSize(type, columns);
        var row = new float[columns];
        var y = new double[rows];
        for (int n = 0; n < rows; n++)
        {
            NativeDequant.DequantizeToFloat32(type, matrix, (first + n) * bytes, row, 0, columns);
            for (int k = 0; k < columns; k++) y[n] += (double)row[k] * x[k];
        }
        return y;
    }

    private static double[] Swiglu(double[] gate, double[] up) => gate.Zip(up, (a, b) => a / (1 + Math.Exp(-a)) * b).ToArray();

    private sealed record ExpertLayer(int Hidden, int Inner, int Experts, int Routes, int GateType, int DownType, int Shared, bool Normalize, bool RouterProduct)
    {
        public float[] Router, SharedScale;
        public byte[] Gate, Up, Down, SharedGate, SharedUp, SharedDown;

        public ExpertLayer Fill(int seed, bool twins = false)
        {
            var rng = new Random(seed);
            Router = Normal(rng, Hidden * Experts, 2 / Math.Sqrt(Hidden));
            if (twins)   // every second expert has the row before it, and so its probability
                for (int e = 1; e < Experts; e += 2) Array.Copy(Router, (e - 1) * Hidden, Router, e * Hidden, Hidden);
            Gate = KQuant(GateType, Hidden, (long)Inner * Experts, rng);
            Up = KQuant(GateType, Hidden, (long)Inner * Experts, rng);
            Down = KQuant(DownType, Inner, (long)Hidden * Experts, rng);
            if (Shared == 0) return this;
            SharedGate = Matrix(Hidden, Shared, seed + 1);
            SharedUp = Matrix(Hidden, Shared, seed + 2);
            SharedDown = Matrix(Shared, Hidden, seed + 3);
            SharedScale = Normal(rng, Hidden, 1 / Math.Sqrt(Hidden));
            return this;
        }

        /// <summary>The layer as the shared decoder emits it, its rows of x (or of x and the router's logits) the inputs: with the
        /// effects by which it places the routes before the experts and each view of the sum before its additions (ggml-metal's order of
        /// fusion). Those store nothing: a node that takes the region, or the region and the shared expert behind it, is the only one
        /// that runs.</summary>
        public float[] Run(float[] x, float[] logits = null)
        {
            const int f32 = GraphFormat.F32, q8 = 8;
            int rows = x.Length / Hidden;
            var weights = new List<(int, long[], Array)>
            {
                (GateType, [Hidden, Inner, Experts], Gate), (GateType, [Hidden, Inner, Experts], Up), (DownType, [Inner, Hidden, Experts], Down), (f32, [Hidden, Experts], Router),
            };
            if (Shared > 0) weights.AddRange([(q8, [Hidden, Shared], SharedGate), (q8, [Hidden, Shared], SharedUp), (q8, [Shared, Hidden], SharedDown), (f32, [Hidden, 1], SharedScale)]);
            var inputs = new List<(long[], float[])> { ([Hidden, rows], x) };
            if (logits != null) inputs.Add(([Experts, rows], logits));
            return Step(weights.ToArray(), inputs.ToArray(), (g, w, leaves) =>
            {
                int a = leaves[0], shared = -1;
                if (Shared > 0)
                    shared = g.Op(GraphOp.MulMat, w[6], g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMat, w[4], a), g.Op(GraphOp.MulMat, w[5], a)));
                int scores = logits != null ? leaves[1] : g.Op(GraphOp.MulMat, w[3], a);
                g.BeginFused(GraphFusion.RoutedExperts, [a, scores, w[0], w[1], w[2]], [Routes, Normalize ? 1 : 0]);
                int probabilities = g.Op(GraphOp.SoftMaxExt, scores), picked = g.Op(GraphOp.TopK, [probabilities], [Routes]);
                int weight = g.Op(GraphOp.GetRows, Reshape(g, probabilities, 1, Experts, rows), picked);
                if (Normalize)
                {
                    int flat = Reshape(g, weight, Routes, rows);
                    int sum = g.Op(GraphOp.Clamp, [g.Op(GraphOp.SumRows, flat)], default, [6.103515625e-5f, float.PositiveInfinity]);
                    weight = Reshape(g, g.Op(GraphOp.Div, flat, sum), 1, Routes, rows);
                }
                g.Effect(weight);
                int input = Reshape(g, a, Hidden, 1, rows);
                int act = g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMatId, [w[0], input, picked]), g.Op(GraphOp.MulMatId, [w[1], input, picked]));
                int down = g.Op(GraphOp.Mul, g.Op(GraphOp.MulMatId, [w[2], act, picked]), weight), output = -1;
                var slices = new int[Routes];
                for (int j = 0; j < Routes; j++)
                {
                    slices[j] = View2(g, down, Hidden, rows, Hidden * F * Routes, j * Hidden * F);
                    if (Routes is >= 2 and <= 8) g.Effect(slices[j]);
                }
                output = Routes == 1 ? g.Op(GraphOp.Cont, slices[0]) : slices[0];
                for (int j = 1; j < Routes; j++) output = g.Op(GraphOp.Add, output, slices[j]);
                if (Routes is >= 2 and <= 8) g.Effect(output);
                g.EndFused([output]);
                if (shared >= 0)
                {
                    int routed = output;
                    g.BeginFused(GraphFusion.SharedExpertGate, [routed, shared, a, w[7]]);
                    output = g.Op(GraphOp.Add, routed, g.Op(GraphOp.Mul, shared, g.Op(GraphOp.Sigmoid, g.Op(GraphOp.MulMat, w[7], a))));
                    g.EndFused([output]);
                }
                return [(output, (long)Hidden * rows)];
            })[0];
        }

        public double[] Exact(float[] row)
        {
            double[] x = row.Select(v => (double)v).ToArray();
            double[] p = Enumerable.Range(0, Experts).Select(e => Enumerable.Range(0, Hidden).Sum(k => (double)Router[e * Hidden + k] * x[k])).ToArray();
            double top = p.Max(), all = p.Sum(v => Math.Exp(v - top));
            for (int e = 0; e < Experts; e++) p[e] = Math.Exp(p[e] - top) / all;
            int[] picked = Enumerable.Range(0, Experts).OrderByDescending(e => p[e]).ThenBy(e => e).Take(Routes).ToArray();
            double sum = Normalize ? Math.Max(picked.Sum(e => p[e]), 6.103515625e-5) : 1;
            var y = new double[Hidden];
            foreach (int e in picked)
            {
                double[] inner = Swiglu(Product(GateType, Gate, Hidden, e * Inner, Inner, x), Product(GateType, Up, Hidden, e * Inner, Inner, x));
                double[] d = Product(DownType, Down, Inner, e * Hidden, Hidden, inner);
                for (int i = 0; i < Hidden; i++) y[i] += p[e] / sum * d[i];
            }
            if (Shared == 0) return y;
            double[] s = Product(8, SharedDown, Shared, 0, Hidden, Swiglu(Product(8, SharedGate, Hidden, 0, Shared, x), Product(8, SharedUp, Hidden, 0, Shared, x)));
            double gate = 1 / (1 + Math.Exp(-Enumerable.Range(0, Hidden).Sum(k => (double)SharedScale[k] * x[k])));
            return y.Zip(s, (a, b) => a + gate * b).ToArray();
        }

        /// <summary>Rows of activations at scales from 1e-3 to 30, one of them zeros.</summary>
        public float[][] Pool(int seed)
        {
            var rng = new Random(seed);
            float[][] pool = Enumerable.Range(0, MaxRows).Select(t => Normal(rng, Hidden, t == 4 ? 1e-3 : t == 5 ? 30 : 1)).ToArray();
            pool[2][7] = 900;
            Array.Clear(pool[7]);
            return pool;
        }
    }

    private const int Q4K = (int)GgmlTensorType.Q4_K, Q5K = (int)GgmlTensorType.Q5_K, Q6K = (int)GgmlTensorType.Q6_K;

    /// <summary>The nodes a step's expert layer takes: one, the shared expert in it.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(2048, 512, 40, 8, Q4K, Q6K, 512, true, true)]
    [InlineData(2048, 512, 24, 8, Q5K, Q5K, 512, true, true)]
    [InlineData(1024, 256, 130, 4, Q4K, Q4K, 0, false, true)]
    [InlineData(1280, 768, 260, 3, Q5K, Q6K, 256, true, false)]
    [InlineData(512, 256, 600, 2, Q6K, Q5K, 0, true, true)]
    [InlineData(256, 256, 24, 1, Q6K, Q4K, 64, false, false)]
    public void AnExpertLayerIsTheExactOneWhateverTheStepsRows(int hidden, int inner, int experts, int routes, int gateType, int downType, int shared, bool normalize, bool product)
        => ExactExperts(hidden, inner, experts, routes, gateType, downType, shared, normalize, product);

    /// <summary>As <see cref="ADenseProductInLessRoomIsAsExact"/>.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData("tsg_step_gated_", 511, 512)]
    [InlineData("tsg_step_gated_", 64, 512)]
    [InlineData("tsg_step_down_", 32, 1024)]
    [InlineData("tsg_step_dense_gated_q8_8", 511, 512)]
    [InlineData("tsg_step_dense_gated_q8_16", 64, 512)]
    [InlineData("tsg_step_dense", 100, 512)]
    public void AnExpertLayerInLessRoomIsAsExact(string kernels, int threads, int inner)
    {
        float[][] Layer() => ExactExperts(2048, inner, 24, 4, Q4K, Q6K, 512, true, true);
        float[][] own = Layer(), less;
        using (new MetalThreads(threads, kernels)) less = Layer();
        AssertOtherSums(own, less);
    }

    /// <summary>The kernel that sums a row's experts has threadgroups of 256 threads: with room for fewer the layer stays ggml's, as
    /// <see cref="AKernelWithoutRoomIsLeftOutOfLaterPlans"/>.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void AnExpertLayerWithoutRoomForItsSumIsGgmls()
    {
        ExpertLayer layer = new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true).Fill(3);
        float[] x = Normal(new Random(2), layer.Hidden * 2);
        void Run() => layer.Run(x);
        using var parts = new MetalStepParts(GgmlMetalStepKernels.Experts);
        Assert.Equal(1, Taken(Run));
        using (new MetalThreads(256, "tsg_step_combine")) Assert.Equal(1, Taken(Run));
        using (new MetalThreads(255, "tsg_step_combine"))
        {
            Assert.Contains("tsg_step_combine runs in 255 threads a threadgroup", Assert.ThrowsAny<Exception>(Run).Message);
            Assert.Equal(0, Taken(Run));
        }
    }

    private float[][] ExactExperts(int hidden, int inner, int experts, int routes, int gateType, int downType, int shared, bool normalize, bool product)
    {
        ExpertLayer layer = new ExpertLayer(hidden, inner, experts, routes, gateType, downType, shared, normalize, product).Fill(17);
        float[][] pool = layer.Pool(5);
        // The router's logits as a tensor of the graph where its product is not the node's to absorb.
        float[] Logits(float[] row) => Enumerable.Range(0, experts)
            .Select(e => (float)Enumerable.Range(0, hidden).Sum(k => (double)layer.Router[e * hidden + k] * row[k])).ToArray();
        float[][] logits = product ? null : pool.Select(Logits).ToArray();
        var steps = new List<float[]>();
        using (new MetalStepParts(GgmlMetalStepKernels.Experts))
            Assert.Equal(Windows.Length, Taken(() =>
            {
                foreach (int[] window in Windows) steps.Add(layer.Run(Pick(pool, window), product ? null : Pick(logits, window)));
            }));
        string what = $"[{hidden}, {inner}] x {experts}, {routes} routes, types {gateType} and {downType}, shared {shared}";
        float[][] rows = SameBits(what, Windows, steps, hidden);
        float[] ggml;
        using (new MetalStepParts(0)) ggml = layer.Run(Pick(pool, Windows[^1]), product ? null : Pick(logits, Windows[^1]));
        for (int t = 0; t < MaxRows; t++)
        {
            double[] exact = layer.Exact(pool[t]);
            double own = Distance(rows[t], exact), ggmls = Distance(ggml.AsSpan(t * hidden, hidden).ToArray(), exact);
            output.WriteLine($"{what}, row {t}: {own:E2} off the exact layer, ggml's kernels {ggmls:E2}");
            Assert.True(own < 5e-6, $"{what}, row {t}: {own:E2} off the exact layer, ggml's kernels {ggmls:E2}");
        }
        return rows;
    }

    /// <summary>Of two experts with one probability the lower is picked, as a stable sort gives them.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void EqualProbabilitiesGoToTheLowerExpert()
    {
        ExpertLayer layer = new ExpertLayer(256, 256, 64, 3, Q4K, Q6K, 0, true, true).Fill(29, twins: true);   // three routes: one twin of the second pair
        float[][] pool = layer.Pool(6);
        using (new MetalStepParts(GgmlMetalStepKernels.Experts))
        {
            float[] y = layer.Run(Pick(pool, Windows[^1]));
            for (int t = 0; t < MaxRows; t++) Assert.InRange(Distance(y.AsSpan(t * 256, 256).ToArray(), layer.Exact(pool[t])), 0, 5e-6);
        }
    }

    /// <summary>A row that is not a number spoils its own output alone.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void ARowOfNaNLeavesTheOthersAlone()
    {
        ExpertLayer layer = new ExpertLayer(512, 256, 40, 4, Q4K, Q6K, 256, true, true).Fill(31);
        float[][] pool = layer.Pool(8);
        using (new MetalStepParts(GgmlMetalStepKernels.Experts))
        {
            float[] clean = layer.Run(Pick(pool, [0, 1, 3, 6]));
            Array.Fill(pool[2], float.NaN);
            float[] y = layer.Run(Pick(pool, [0, 1, 2, 3, 6]));
            foreach ((int from, int to) in new[] { (0, 0), (1, 1), (2, 3), (3, 4) })
                Assert.Equal(clean.AsSpan(from * 512, 512).ToArray(), y.AsSpan(to * 512, 512).ToArray());
            Assert.All(y.AsSpan(2 * 512, 512).ToArray(), v => Assert.True(float.IsNaN(v)));
        }
    }

    /// <summary>What stays ggml's: a row alone, more rows or pairs than the kernels hold, and rows that are no whole blocks' tiles.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void OtherExpertLayersStayGgmls()
    {
        long Nodes(ExpertLayer layer, int rows)
        {
            layer.Fill(3);
            float[] x = Normal(new Random(2), layer.Hidden * rows);
            return Taken(() => layer.Run(x));
        }
        using (new MetalStepParts(GgmlMetalStepKernels.Experts))
        {
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 1));
            Assert.Equal(1, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 2));
            Assert.Equal(1, Nodes(new ExpertLayer(256, 256, 12, 8, Q4K, Q6K, 0, true, true), 16));
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 9, Q4K, Q6K, 0, true, true), 15));
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 17));
        }
        using (new MetalStepParts(GgmlMetalStepKernels.Dense | GgmlMetalStepKernels.HyperConnections))
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 4));
    }

    // ---- hyper-connections

    /// <summary>A write and the read behind it, or the read alone: the streams, their gated mean, the next write's weights.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(2048, 4, 256)]
    [InlineData(512, 4, 64)]
    [InlineData(256, 8, 32)]
    public void HyperConnectionsAreTheExactOnesWhateverTheStepsRows(int n, int hc, int rank) => ExactHyperConnections(n, hc, rank);

    /// <summary>As <see cref="ADenseProductInLessRoomIsAsExact"/>.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(2048, 4, 256, "tsg_step_hc_down", 1023)]
    [InlineData(2048, 4, 256, "tsg_step_hc_down_8", 300)]
    [InlineData(2048, 4, 256, "tsg_step_hc_down_16", 32)]
    [InlineData(2048, 4, 256, "tsg_step_hc_mix", 511)]
    [InlineData(2048, 4, 256, "tsg_step_hc_mix_16", 128)]
    [InlineData(256, 8, 32, "tsg_step_hc", 256)]
    public void HyperConnectionsInLessRoomAreAsExact(int n, int hc, int rank, string kernels, int threads)
    {
        float[][] own = ExactHyperConnections(n, hc, rank), less;
        using (new MetalThreads(threads, kernels)) less = ExactHyperConnections(n, hc, rank);
        AssertOtherSums(own, less);
    }

    /// <summary>The means of a read alone, all held to the exact ones.</summary>
    private float[][] ExactHyperConnections(int n, int hc, int rank)
    {
        const float eps = 1e-6f;
        float[][] mixed = null;
        int width = n * hc;
        var rng = new Random(n);
        float[] gamma = Normal(rng, width, 0.1).Select(v => 0.6f + v).ToArray();
        byte[] down = Matrix(width, rank, 51), inject = Matrix(width, hc, 52), up = Matrix(rank, width, 53);
        float[][] streams = Enumerable.Range(0, MaxRows).Select(t => Normal(rng, width, t == 4 ? 1e-3 : t == 5 ? 500 : 1)).ToArray(),
            block = Enumerable.Range(0, MaxRows).Select(_ => Normal(rng, n)).ToArray(), weight = Enumerable.Range(0, MaxRows).Select(_ => Normal(rng, hc, 5)).ToArray();
        Array.Clear(streams[7]);
        Array.Clear(block[7]);
        streams[2][3] = 4000;

        float[][] Run(int[] window, bool write) => HyperConnections(n, hc, rank, eps, gamma, (Q8, down), (Q8, inject), (Q8, up),
            Pick(streams, window), write ? Pick(block, window) : null, write ? Pick(weight, window) : null);

        int[][] windows = [.. Enumerable.Range(0, MaxRows).Select(r => new[] { r }), .. Windows];
        foreach (bool write in new[] { true, false })
        {
            var steps = new List<float[][]>();
            using (new MetalStepParts(GgmlMetalStepKernels.HyperConnections))
                Assert.Equal(windows.Length * (write ? 2 : 1), Taken(() => { foreach (int[] window in windows) steps.Add(Run(window, write)); }));
            string what = $"{hc} streams of {n}, rank {rank}, {(write ? "a write and its read" : "a read alone")}";
            mixed = SameBits(what + ", mean", windows, steps.Select(s => s[0]).ToList(), n);
            float[][] injected = SameBits(what + ", weights", windows, steps.Select(s => s[1]).ToList(), hc),
                written = write ? SameBits(what + ", streams", windows, steps.Select(s => s[2]).ToList(), width) : streams;
            float[][] ggml;
            using (new MetalStepParts(0)) ggml = Run(windows[^1], write);
            for (int t = 0; t < MaxRows; t++)
            {
                double[] s = streams[t].Select(v => (double)v).ToArray(), xn = new double[width], mean = new double[n];
                if (write)
                    for (int i = 0; i < width; i++) s[i] += block[t][i % n] * 2 / (1 + Math.Exp(-(double)weight[t][i / n] / hc));
                for (int c = 0; c < hc; c++)
                {
                    double factor = 1 / Math.Sqrt(Enumerable.Range(c * n, n).Sum(i => s[i] * s[i]) / n + eps);
                    for (int i = c * n; i < (c + 1) * n; i++) xn[i] = s[i] * factor * gamma[i];
                }
                double[] low = Product(8, down, width, 0, rank, xn).Select(v => v / hc / (1 + Math.Exp(-v / hc))).ToArray(), gate = Product(8, up, rank, 0, width, low);
                for (int i = 0; i < width; i++) mean[i % n] += xn[i] / (1 + Math.Exp(-gate[i])) / hc;
                double[] into = Product(8, inject, width, 0, hc, xn);
                double m = Distance(mixed[t], mean), i2 = Distance(injected[t], into), w2 = write ? Distance(written[t], s) : 0;
                string line = $"{what}, row {t}: mean {m:E2}, weights {i2:E2}, streams {w2:E2} off the exact ones; ggml's kernels "
                    + $"{Distance(ggml[0].AsSpan(t * n, n).ToArray(), mean):E2}, {Distance(ggml[1].AsSpan(t * hc, hc).ToArray(), into):E2}";
                output.WriteLine(line);
                Assert.True(m < 3e-6 && i2 < 1e-5 && w2 < 1e-6, line);
            }
        }
        return mixed;
    }

    /// <summary>The streams [hc n, rows] with a block's output written into them (GraphFusion.HcScatter).</summary>
    private static int HcWrite(GraphProgramBuilder g, int streams, int block, int weight, int n, int hc, int rows)
    {
        g.BeginFused(GraphFusion.HcScatter, [streams, block, weight], [n, hc]);
        int v = g.Op(GraphOp.Scale, [g.Op(GraphOp.Sigmoid, g.Op(GraphOp.Scale, [weight], default, [1f / hc]))], default, [2f]);
        int s = g.Op(GraphOp.Add, streams, Reshape(g, g.Op(GraphOp.MulMat, Reshape(g, block, 1, n, rows), Reshape(g, v, 1, hc, rows)), n * hc, rows));
        g.EndFused([s]);
        return s;
    }

    /// <summary>The streams' gated mean and the next write's weights (GraphFusion.HcRead).</summary>
    private static (int Mixed, int Injected) HcRead(GraphProgramBuilder g, int streams, int gamma, int down, int inject, int up, int n, int hc, int rank, int rows, float eps)
    {
        int width = n * hc;
        g.BeginFused(GraphFusion.HcRead, [streams, gamma, down, inject, up], [n, hc, rank, 0], [eps]);
        int norm = g.Op(GraphOp.RmsNorm, [Reshape(g, streams, n, hc, rows)], default, [eps]);
        int xn = Reshape(g, g.Op(GraphOp.Mul, norm, Reshape(g, gamma, n, hc)), width, rows);
        int low = g.Op(GraphOp.Silu, g.Op(GraphOp.Scale, [g.Op(GraphOp.MulMat, down, xn)], default, [1f / hc]));
        int gated = g.Op(GraphOp.Mul, xn, g.Op(GraphOp.Sigmoid, g.Op(GraphOp.MulMat, up, low)));
        int mixed = View2(g, gated, n, rows, width * F, 0);
        for (int c = 1; c < hc; c++) mixed = g.Op(GraphOp.Add, mixed, View2(g, gated, n, rows, width * F, c * n * F));
        mixed = g.Op(GraphOp.Scale, [mixed], default, [1f / hc]);
        int injected = g.Op(GraphOp.MulMat, inject, xn);
        g.EndFused([mixed, injected]);
        return (mixed, injected);
    }

    /// <summary>A hyper-connection's read of the rows' streams, or of what a write with a block's output leaves: the gated mean, the next
    /// write's weights and, behind a write, the streams.</summary>
    private static float[][] HyperConnections(int n, int hc, int rank, float eps, float[] gamma, (int Format, byte[] Data) down, (int Format, byte[] Data) inject,
        (int Format, byte[] Data) up, float[] streams, float[] block, float[] weight)
    {
        int width = n * hc, rows = streams.Length / width;
        bool write = block != null;
        return Step([(GraphFormat.F32, [width], gamma), (down.Format, [width, rank], down.Data), (inject.Format, [width, hc], inject.Data), (up.Format, [rank, width], up.Data)],
            write ? [([width, rows], streams), ([n, rows], block), ([hc, rows], weight)] : [([width, rows], streams)],
            (g, w, x) =>
            {
                int s = write ? HcWrite(g, x[0], x[1], x[2], n, hc, rows) : x[0];
                (int mixed, int injected) = HcRead(g, s, w[0], w[1], w[2], w[3], n, hc, rank, rows, eps);
                return write ? [(mixed, (long)n * rows), (injected, (long)hc * rows), (s, (long)width * rows)] : [(mixed, (long)n * rows), (injected, (long)hc * rows)];
            });
    }

    /// <summary>The read's mean and weights of one row's streams in double precision.</summary>
    private static (double[] Mean, double[] Weights) ExactRead(int n, int hc, int rank, double eps, float[] gamma, (int Format, byte[] Data) down, (int Format, byte[] Data) inject,
        (int Format, byte[] Data) up, double[] streams)
    {
        int width = n * hc;
        double[] xn = new double[width], mean = new double[n];
        double[] Times((int Format, byte[] Data) w, int rows, double[] x)
            => Enumerable.Range(0, rows).Select(r => WeightRow(w.Format, w.Data, x.Length, r).Zip(x, (a, b) => a * b).Sum()).ToArray();
        for (int c = 0; c < hc; c++)
        {
            double factor = 1 / Math.Sqrt(Enumerable.Range(c * n, n).Sum(i => streams[i] * streams[i]) / n + eps);
            for (int i = c * n; i < (c + 1) * n; i++) xn[i] = streams[i] * factor * gamma[i];
        }
        double[] gate = Times(up, width, Times(down, rank, xn).Select(v => v / hc / (1 + Math.Exp(-v / hc))).ToArray());
        for (int i = 0; i < width; i++) mean[i % n] += xn[i] / (1 + Math.Exp(-gate[i])) / hc;
        return (mean, Times(inject, hc, xn));
    }

    /// <summary>More rows than a few-row tile's: the streams' halves go through the read's products (blocks of 1,024 rows), the write is
    /// exact in F32. The weights in every format the dense products take.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(512, 4, 64, 17, Q8, Q8, Q8, true)]
    [InlineData(512, 4, 64, 70, Q8, GraphFormat.BF16, Q8, true)]
    [InlineData(256, 8, 32, 40, GraphFormat.F16, GraphFormat.F32, GraphFormat.BF16, false)]
    [InlineData(256, 4, 32, 1100, Q8, GraphFormat.BF16, Q8, true)]
    public void APromptsHyperConnectionsAreAsExactAsTheirHalves(int n, int hc, int rank, int rows, int downFormat, int injectFormat, int upFormat, bool write)
    {
        const float eps = 1e-6f;
        int width = n * hc;
        var rng = new Random(n + rows);
        float[] gamma = Normal(rng, width, 0.1).Select(v => 0.6f + v).ToArray();
        (int, byte[]) down = (downFormat, Weights(downFormat, width, rank, 0.02, 51)), inject = (injectFormat, Weights(injectFormat, width, hc, 0.02, 52)),
            up = (upFormat, Weights(upFormat, rank, width, 0.1, 53));
        float[] streams = Normal(rng, width * rows), block = Normal(rng, n * rows), weight = Normal(rng, hc * rows, 5);
        for (int i = 0; i < width; i++) (streams[4 * width + i], streams[5 * width + i], streams[7 * width + i]) = (streams[4 * width + i] * 1e-3f, streams[5 * width + i] * 500, 0);
        Array.Clear(block, 7 * n, n);
        float[][] y = null;
        using (new MetalStepParts(GgmlMetalStepKernels.HyperConnections))
            Assert.Equal(write ? 2 : 1, Taken(() => y = HyperConnections(n, hc, rank, eps, gamma, down, inject, up, streams, write ? block : null, write ? weight : null)));
        foreach (int t in Enumerable.Range(0, rows).Where(t => rows < 100 || t < 9 || t is 500 or >= 1020 and < 1028 || t == rows - 1))
        {
            double[] s = streams[(t * width)..((t + 1) * width)].Select(v => (double)v).ToArray();
            if (write)
                for (int i = 0; i < width; i++) s[i] += block[t * n + i % n] * 2 / (1 + Math.Exp(-(double)weight[t * hc + i / n] / hc));
            (double[] mean, double[] into) = ExactRead(n, hc, rank, eps, gamma, down, inject, up, s);
            double m = Distance(y[0][(t * n)..((t + 1) * n)], mean), i2 = Distance(y[1][(t * hc)..((t + 1) * hc)], into), w2 = write ? Distance(y[2][(t * width)..((t + 1) * width)], s) : 0;
            string line = $"{hc} streams of {n}, rank {rank}, row {t} of {rows}: mean {m:E2}, weights {i2:E2}, streams {w2:E2} off the exact ones";
            output.WriteLine(line);
            Assert.True(m < 1.5e-3 && i2 < 5e-3 && w2 < 1e-6, line);
        }
    }

    /// <summary>Past a few rows a read holds the normed streams as halves: gammas over which the largest of them, a stream of one value,
    /// is none leave the read to ggml's ops. A few-row tile's are floats.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(2800, 20, 1)]
    [InlineData(-3000, 20, 0)]
    [InlineData(3000, 8, 1)]
    public void AReadTakesTheGammasItsHalvesHold(float largest, int rows, int taken)
    {
        const int n = 512, hc = 4, rank = 64, width = n * hc;
        const float eps = 1e-6f;
        var rng = new Random(rows);
        float[] gamma = Normal(rng, width, 0.1).Select(v => 0.6f + v).ToArray(), streams = Normal(rng, width * rows);
        gamma[n + 3] = largest;
        Array.Clear(streams, 5 * width + n, n);
        streams[5 * width + n + 3] = 1e5f;
        (int, byte[]) down = (Q8, Weights(Q8, width, rank, 0.02, 51)), inject = (Q8, Weights(Q8, width, hc, 0.02, 52)), up = (Q8, Weights(Q8, rank, width, 0.1, 53));
        float[][] y = null;
        using (new MetalStepParts(GgmlMetalStepKernels.HyperConnections))
            Assert.Equal(taken, Taken(() => y = HyperConnections(n, hc, rank, eps, gamma, down, inject, up, streams, null, null)));
        for (int t = 0; t < rows; t++)
        {
            (double[] mean, double[] into) = ExactRead(n, hc, rank, eps, gamma, down, inject, up, streams[(t * width)..((t + 1) * width)].Select(v => (double)v).ToArray());
            double m = Distance(y[0][(t * n)..((t + 1) * n)], mean), i = Distance(y[1][(t * hc)..((t + 1) * hc)], into);
            output.WriteLine($"gamma {largest}, row {t} of {rows}: mean {m:E2}, weights {i:E2} off the exact ones");
            // (One large value makes the gates large, and a gate's rounding is the mean's: ggml's own ops come as far off.)
            Assert.True(m < 5e-2 && i < 5e-3, $"row {t}: mean {m:E2}, weights {i:E2} off the exact ones");
        }
    }

    /// <summary>Past a few rows a write takes the streams of the write before it as halves, over a power of two of each, and leaves them so: from layer to
    /// layer they lose the halves' rounding, whatever a stream's size, and nothing else. What takes the streams of one of the writes as floats gets
    /// those.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(256, 4, 32, 17)]
    [InlineData(512, 4, 64, 100)]
    [InlineData(256, 8, 32, 40)]
    [InlineData(4096, 4, 32, 33)]
    [InlineData(8192, 4, 32, 20)]
    [InlineData(256, 4, 32, 1100)]
    public void StreamsGoFromWriteToWriteAsHalves(int n, int hc, int rank, int rows)
    {
        const int Layers = 6, Tapped = 2;
        const float eps = 1e-6f;
        int width = n * hc;
        var rng = new Random(n + rows);
        float[] gamma = Normal(rng, width, 0.1).Select(v => 0.6f + v).ToArray(), streams = Normal(rng, width * rows);
        (int Format, byte[] Data) down = (Q8, Weights(Q8, width, rank, 0.02, 51)), inject = (Q8, Weights(Q8, width, hc, 0.02, 52)), up = (Q8, Weights(Q8, rank, width, 0.1, 53));
        float[][] blocks = [.. Enumerable.Range(0, Layers).Select(_ => Normal(rng, n * rows))], weights = [.. Enumerable.Range(0, Layers).Select(_ => Normal(rng, hc * rows, 5))];
        // Rows of every size, one of zeros, and a stream of one value.
        double[] size = [.. Enumerable.Range(0, rows).Select(t => (t % 16) switch { 4 => 1e-3, 5 => 500, 7 => 0, 8 => 1e-12, 9 => 1e12, _ => 1 })];
        for (int i = 0; i < streams.Length; i++) streams[i] *= (float)size[i / width];
        foreach (float[] b in blocks)
            for (int i = 0; i < b.Length; i++) b[i] *= (float)size[i / n];
        Array.Clear(streams, 11 * width + n, n);
        streams[11 * width + n + 3] = 1e6f;
        float[][] y = null;
        using (new MetalStepParts(GgmlMetalStepKernels.HyperConnections))
            Assert.Equal(2 * Layers, Taken(() => y = Step(
                [(GraphFormat.F32, [width], gamma), (down.Format, [width, rank], down.Data), (inject.Format, [width, hc], inject.Data), (up.Format, [rank, width], up.Data)],
                [([width, rows], streams), .. blocks.Select(b => (new long[] { n, rows }, b)), .. weights.Select(v => (new long[] { hc, rows }, v))], (g, w, x) =>
                {
                    int s = x[0], tapped = 0;
                    var results = new List<(int, long)>();
                    for (int l = 0; l < Layers; l++)
                    {
                        s = HcWrite(g, s, x[1 + l], x[1 + Layers + l], n, hc, rows);
                        if (l == Tapped) tapped = s;
                        (int mixed, int injected) = HcRead(g, s, w[0], w[1], w[2], w[3], n, hc, rank, rows, eps);
                        results.AddRange([(mixed, (long)n * rows), (injected, (long)hc * rows)]);
                    }
                    return [.. results, (tapped, (long)width * rows), (s, (long)width * rows)];
                })));
        double worst = 0;
        foreach (int t in Enumerable.Range(0, rows).Where(t => n * rows < 60_000 || t < 12 || t is >= 1020 and < 1032 || t == rows - 1))
        {
            double[] s = streams[(t * width)..((t + 1) * width)].Select(v => (double)v).ToArray();
            for (int l = 0; l < Layers; l++)
            {
                for (int i = 0; i < width; i++) s[i] += blocks[l][t * n + i % n] * 2 / (1 + Math.Exp(-(double)weights[l][t * hc + i / n] / hc));
                (double[] mean, double[] into) = ExactRead(n, hc, rank, eps, gamma, down, inject, up, s);
                double m = Distance(y[2 * l][(t * n)..((t + 1) * n)], mean), w = Distance(y[2 * l + 1][(t * hc)..((t + 1) * hc)], into);
                double left = l == Tapped || l == Layers - 1 ? Distance(y[2 * Layers + (l == Tapped ? 0 : 1)][(t * width)..((t + 1) * width)], s) : 0;
                worst = Math.Max(worst, left);
                Assert.True(m < 1.8e-3 && w < 6e-3 && left < 6e-4, $"{hc} streams of {n}, row {t} of {rows}, layer {l}: mean {m:E2}, weights {w:E2}, streams {left:E2} off the exact ones");
            }
        }
        output.WriteLine($"{hc} streams of {n}, {rows} rows: streams at most {worst:E2} off the exact ones after {Layers} writes");
    }

    /// <summary>Past a few rows a write leaves its streams as halves for the reads behind it, and a read its mean as the half rows of the products and
    /// routed experts that take it: bit for bit what the nodes make of them apart (behind a scale by one, which is none of them). A read of another
    /// eps than the first makes its halves of the floats, and a mean that something reads as floats is left as both.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(512, 4, 64, 40, false, 1e-6f)]
    [InlineData(256, 8, 32, 70, true, 1e-6f)]
    [InlineData(2048, 4, 256, 100, false, 1e-5f)]
    [InlineData(256, 4, 32, 1100, true, 1e-6f)]
    public void AWriteRoundsForItsReadsAndAReadForItsProducts(int n, int hc, int rank, int rows, bool floats, float secondEps)
    {
        const int Inner = 64, Experts = 8, Routes = 2, Columns = 96;
        const float eps = 1e-6f;
        int width = n * hc;
        var rng = new Random(n + rows);
        float[] gammas = Normal(rng, 2 * width, 0.1).Select(v => 0.6f + v).ToArray();
        float[] streams = Normal(rng, width * rows), block = Normal(rng, n * rows), weight = Normal(rng, hc * rows, 5), shares = Normal(rng, Routes * rows);
        for (int i = 0; i < width; i++) (streams[4 * width + i], streams[5 * width + i], streams[7 * width + i]) = (streams[4 * width + i] * 1e-3f, streams[5 * width + i] * 500, 0);
        streams[9 * width + 3] = 1e6f;   // a stream of one value, the largest a normed one can hold
        int[] ids = Enumerable.Range(0, Routes * rows).Select(i => (i * 5 + i / 7) % Experts).ToArray();
        (int, long[], Array)[] weights =
        [
            (GraphFormat.F32, [width], gammas[..width]), (GraphFormat.F32, [width], gammas[width..]), (Q8, [width, rank], Weights(Q8, width, rank, 0.02, 61)),
            (Q8, [width, hc], Weights(Q8, width, hc, 0.02, 62)), (Q8, [rank, width], Weights(Q8, rank, width, 0.1, 63)), (Q8, [n, Columns], Weights(Q8, n, Columns, 0.02, 64)),
            (Q8, [n, Inner, Experts], Weights(Q8, n, Inner * Experts, 0.05, 65)), (Q8, [n, Inner, Experts], Weights(Q8, n, Inner * Experts, 0.05, 66)),
            (Q8, [Inner, n, Experts], Weights(Q8, Inner, n * Experts, 0.05, 67)), (GraphFormat.I32, [Routes, rows], ids),
        ];
        float[][] Answer(bool apart) => Step(weights, [([width, rows], streams), ([n, rows], block), ([hc, rows], weight), ([1, Routes, rows], shares)], (g, w, x) =>
        {
            int Own(int node) => apart ? g.Op(GraphOp.Scale, [node], default, [1f]) : node;
            int written = HcWrite(g, x[0], x[1], x[2], n, hc, rows);
            var results = new List<(int, long)> { (written, (long)width * rows) };
            for (int read = 0; read < 2; read++)
            {
                (int mixed, int injected) = HcRead(g, Own(written), w[read], w[2], w[3], w[4], n, hc, rank, rows, read == 0 ? eps : secondEps);
                if (floats) results.Add((mixed, (long)n * rows));
                mixed = Own(mixed);
                int b = Reshape(g, mixed, n, 1, rows);
                int act = g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMatId, [w[6], b, w[9]]), g.Op(GraphOp.MulMatId, [w[7], b, w[9]]));
                int down = g.Op(GraphOp.MulMatId, [w[8], act, w[9]]);
                g.BeginFused(GraphFusion.MoeWeightedReduce, [down, x[3]]);
                int weighted = g.Op(GraphOp.Mul, down, x[3]);
                int sum = g.Op(GraphOp.Cont, g.Op(GraphOp.Add, View2(g, weighted, n, rows, F * n * Routes, 0), View2(g, weighted, n, rows, F * n * Routes, F * n)));
                g.EndFused([sum]);
                results.AddRange([(injected, (long)hc * rows), (g.Op(GraphOp.MulMat, w[5], mixed), (long)Columns * rows), (sum, (long)n * rows)]);
                if (read == 0) results.Add((g.Op(GraphOp.MulMat, w[5], View2(g, mixed, n, rows - 5, F * n, 0)), (long)Columns * (rows - 5)));   // one request's rows
            }
            return [.. results];
        });
        using var parts = new MetalStepParts(GgmlMetalStepKernels.HyperConnections | GgmlMetalStepKernels.Dense);
        float[][] joined = null, apart = null;
        long experts = GgmlMetalPromptExperts.Layers;
        // A write, two reads and a product behind each, and a product of some of the rows with their halves; apart, all products' rows
        // are nodes.
        Assert.Equal(7, Taken(() => joined = Answer(false)));
        Assert.Equal(9, Taken(() => apart = Answer(true)));
        Assert.Equal(4, GgmlMetalPromptExperts.Layers - experts);
        for (int o = 0; o < joined.Length; o++)
        {
            Assert.All(joined[o], v => Assert.True(float.IsFinite(v)));
            Assert.True(MemoryMarshal.AsBytes(joined[o].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(apart[o].AsSpan())),
                $"result {o} is {Distance(joined[o], apart[o].Select(v => (double)v).ToArray()):E2} off the nodes' apart");
        }
    }

    /// <summary>A read of more rows than a few whose matrices are K-quants, for which it has no kernels, is ggml's ops, of which the dense
    /// products take theirs.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(Q4K, Q8)]
    [InlineData(Q5K, Q5K)]
    [InlineData(Q6K, Q8)]
    [InlineData(Q8, Q5K)]
    public void AReadOverKQuantsIsGgmls(int downFormat, int upFormat)
    {
        const int n = 256, hc = 4, rank = 256, width = n * hc, rows = 20;
        const float eps = 1e-6f;
        var rng = new Random(9);
        float[] gamma = Normal(rng, width, 0.1).Select(v => 0.6f + v).ToArray(), streams = Normal(rng, width * rows);
        (int, byte[]) down = (downFormat, Weights(downFormat, width, rank, 0.02, 51)), inject = (Q8, Weights(Q8, width, hc, 0.02, 52)), up = (upFormat, Weights(upFormat, rank, width, 0.1, 53));
        float[][] y = null;
        foreach (int parts in new[] { 0, GgmlMetalStepKernels.HyperConnections, GgmlMetalStepKernels.All })
        {
            using (new MetalStepParts(parts))
            {
                long taken = Taken(() => y = HyperConnections(n, hc, rank, eps, gamma, down, inject, up, streams, null, null));
                Assert.Equal(parts == GgmlMetalStepKernels.All, taken > 0);
            }
            double mean = 0, weights = 0;
            for (int t = 0; t < rows; t++)
            {
                (double[] m, double[] w) = ExactRead(n, hc, rank, eps, gamma, down, inject, up, streams[(t * width)..((t + 1) * width)].Select(v => (double)v).ToArray());
                (mean, weights) = (Math.Max(mean, Distance(y[0][(t * n)..((t + 1) * n)], m)), Math.Max(weights, Distance(y[1][(t * hc)..((t + 1) * hc)], w)));
            }
            output.WriteLine($"parts {parts}: mean {mean:E2}, weights {weights:E2} off the exact ones");
            Assert.True(mean < 1.5e-3 && weights < 5e-3, $"parts {parts}: mean {mean:E2}, weights {weights:E2} off the exact ones");
        }
    }

    /// <summary>Streams the kernels do not hold in whole tiles stay ggml's, and all when they are off.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    public void OtherHyperConnectionsStayGgmls()
    {
        long Nodes(int rows, int n, int hc)
        {
            var rng = new Random(4);
            float[] s = Normal(rng, n * hc * rows), b = Normal(rng, n * rows), v = Normal(rng, hc * rows);
            return Taken(() => Step([], [([n * hc, rows], s), ([n, rows], b), ([hc, rows], v)], (g, _, x) =>
            {
                g.BeginFused(GraphFusion.HcScatter, [x[0], x[1], x[2]], [n, hc]);
                int w = g.Op(GraphOp.Scale, [g.Op(GraphOp.Sigmoid, g.Op(GraphOp.Scale, [x[2]], default, [1f / hc]))], default, [2f]);
                int y = g.Op(GraphOp.Add, x[0], Reshape(g, g.Op(GraphOp.MulMat, Reshape(g, x[1], 1, n, rows), Reshape(g, w, 1, hc, rows)), n * hc, rows));
                g.EndFused([y]);
                return [(y, (long)n * hc * rows)];
            }));
        }
        using (new MetalStepParts(GgmlMetalStepKernels.HyperConnections))
        {
            Assert.Equal(1, Nodes(16, 256, 4));
            Assert.Equal(1, Nodes(17, 256, 4));
            Assert.Equal(0, Nodes(4, 256, 2));
            Assert.Equal(0, Nodes(17, 256, 2));
            Assert.Equal(0, Nodes(4, 240, 4));
        }
        using (new MetalStepParts(0))
        {
            Assert.Equal(0, Nodes(4, 256, 4));
            Assert.Equal(0, Nodes(17, 256, 4));
        }
    }
}

[CollectionDefinition(MetalStepKernelTests.Serial, DisableParallelization = true)]
public sealed class MetalStepKernelCollection;

/// <summary>The parts of <see cref="GgmlMetalStepKernels"/> that run while it lives; 0: ggml-metal's kernels alone, which outputs frozen
/// before there were others are held to.</summary>
internal sealed class MetalStepParts : IDisposable
{
    private readonly int _before = GgmlMetalStepKernels.Parts;
    public MetalStepParts(int mask) => GgmlMetalStepKernels.Parts = mask;
    public void Dispose() => GgmlMetalStepKernels.Parts = _before;
}

/// <summary>While it lives, a step's few-row and delta-net kernels and a prompt's INT4 tiles whose names begin with <paramref name="kernels"/> have
/// <paramref name="threads"/> threads a threadgroup, as on another GPU.</summary>
internal sealed class MetalThreads : IDisposable
{
    [DllImport("GgmlOps", CallingConvention = CallingConvention.Cdecl)]
    private static extern void TSGgml_MetalTestThreads(int threads, [MarshalAs(UnmanagedType.LPUTF8Str)] string kernels);
    public MetalThreads(int threads, string kernels) => TSGgml_MetalTestThreads(threads, kernels);
    public void Dispose() => TSGgml_MetalTestThreads(0, "");
}
