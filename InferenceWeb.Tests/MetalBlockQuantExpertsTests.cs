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
/// ggml_metal's routed experts of a step of few rows on TensorSharp's kernels (tsg_metal_kq.h, TSG_GRAPH_KQ_EXPERTS; off by
/// default, turned on here through <see cref="GgmlWeightFiles.MetalGroupedExperts"/>): a step of 2 to 16 rows reads every
/// Q8_0, Q4_K, Q5_K or Q6_K expert its (row, route) pairs pick once, where ggml-metal reads an expert once a pair. Measured
/// against exact F64 products of the blocks' own values, beside ggml-metal's own kernel (the same pairs in one-row steps,
/// which keep it): both kernels are F32 arithmetic of ggml's class, a pair's bits do not depend on the pairs beside it, and
/// a step of one row or of more than 16 rows, and every step while the kernels are off, is ggml's.
/// </summary>
[Collection(MetalBlockQuantExpertsTests.Serial)]
public sealed class MetalBlockQuantExpertsTests(ITestOutputHelper output)
{
    /// <summary>The kernels are a switch of the process: nothing else compiles a graph while a test has them on.</summary>
    public const string Serial = "Metal grouped experts (process switch)";

    private const int Matrix = 1, PerRow = 2;

    private sealed class Kernel : IDisposable
    {
        private readonly int _before = GgmlWeightFiles.MetalGroupedExperts;
        public Kernel(int mode) => GgmlWeightFiles.MetalGroupedExperts = mode;
        public void Dispose() => GgmlWeightFiles.MetalGroupedExperts = _before;
    }

    private const int K = 512;

    private sealed record Format(string Name, int Type, int Block, int BlockBytes);

    private static readonly Format[] Formats =
    [
        new("Q8_0", 8, 32, 34), new("Q4_K", 12, 256, 144), new("Q5_K", 13, 256, 176), new("Q6_K", 14, 256, 210),
    ];

    /// <summary>Random blocks: every code bit as it falls, the scales finite and of a weight's size.</summary>
    private static byte[] Blocks(Format f, int rows, int seed)
    {
        var rng = new Random(seed);
        int blocks = K / f.Block * rows;
        byte[] raw = new byte[blocks * f.BlockBytes];
        rng.NextBytes(raw);
        for (int b = 0; b < blocks; b++)
        {
            Span<byte> block = raw.AsSpan(b * f.BlockBytes, f.BlockBytes);
            Half d = (Half)(float)(5e-4 * (1 + 7 * rng.NextDouble())), min = (Half)(float)(-2e-4 * (1 + 3 * rng.NextDouble()));
            switch (f.Name)
            {
                case "Q8_0":
                    BitConverter.TryWriteBytes(block, d);
                    break;
                case "Q6_K":
                    BitConverter.TryWriteBytes(block[208..], d);
                    break;
                default:
                    BitConverter.TryWriteBytes(block, d);
                    BitConverter.TryWriteBytes(block[2..], min);
                    break;
            }
        }
        return raw;
    }

    private static (int Scale, int Min) K4(ReadOnlySpan<byte> q, int j) => j < 4
        ? (q[j] & 63, q[j + 4] & 63)
        : ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));

    /// <summary>One block's weights, exactly (F64 holds them), in ggml's dequantization order.</summary>
    private static void Dequantize(Format f, ReadOnlySpan<byte> b, Span<double> y)
    {
        double F16(ReadOnlySpan<byte> at) => (double)(float)BitConverter.ToHalf(at);
        switch (f.Name)
        {
            case "Q8_0":
            {
                double d = F16(b);
                for (int i = 0; i < 32; i++) y[i] = d * (sbyte)b[2 + i];
                break;
            }
            case "Q4_K":
            {
                double d = F16(b), min = F16(b[2..]);
                for (int j = 0; j < 4; j++)
                {
                    var (s1, m1) = K4(b[4..], 2 * j);
                    var (s2, m2) = K4(b[4..], 2 * j + 1);
                    for (int l = 0; l < 32; l++)
                    {
                        int q = b[16 + 32 * j + l];
                        y[64 * j + l] = d * s1 * (q & 0xF) - min * m1;
                        y[64 * j + 32 + l] = d * s2 * (q >> 4) - min * m2;
                    }
                }
                break;
            }
            case "Q5_K":
            {
                double d = F16(b), min = F16(b[2..]);
                for (int j = 0; j < 4; j++)
                {
                    var (s1, m1) = K4(b[4..], 2 * j);
                    var (s2, m2) = K4(b[4..], 2 * j + 1);
                    for (int l = 0; l < 32; l++)
                    {
                        int q = b[48 + 32 * j + l], h = b[16 + l];
                        y[64 * j + l] = d * s1 * ((q & 0xF) + ((h >> (2 * j)) & 1) * 16) - min * m1;
                        y[64 * j + 32 + l] = d * s2 * ((q >> 4) + ((h >> (2 * j + 1)) & 1) * 16) - min * m2;
                    }
                }
                break;
            }
            default:
            {
                double d = F16(b[208..]);
                for (int ip = 0; ip < 2; ip++)
                    for (int l = 0; l < 32; l++)
                    {
                        int lo0 = b[ip * 64 + l], lo1 = b[ip * 64 + 32 + l], h = b[128 + ip * 32 + l], s = 192 + ip * 8 + l / 16;
                        y[ip * 128 + l] = d * (sbyte)b[s] * (((lo0 & 0xF) | ((h & 3) << 4)) - 32);
                        y[ip * 128 + 32 + l] = d * (sbyte)b[s + 2] * (((lo1 & 0xF) | (((h >> 2) & 3) << 4)) - 32);
                        y[ip * 128 + 64 + l] = d * (sbyte)b[s + 4] * (((lo0 >> 4) | (((h >> 4) & 3) << 4)) - 32);
                        y[ip * 128 + 96 + l] = d * (sbyte)b[s + 6] * (((lo1 >> 4) | (((h >> 6) & 3) << 4)) - 32);
                    }
                break;
            }
        }
    }

    /// <summary>Sixteen rows a product must survive: ordinary values over six decades, a huge value among them, a tiny one, a
    /// step 1e-12 of its neighbours, a step of zeros, a row near 1e-9 and one near 1e6.</summary>
    private static float[][] Rows(int seed)
    {
        var rng = new Random(seed);
        var rows = new float[16][];
        for (int t = 0; t < rows.Length; t++)
        {
            rows[t] = new float[K];
            for (int k = 0; k < K; k++)
            {
                double u = rng.NextDouble() * 2 - 1;
                rows[t][k] = (float)(u * Math.Exp(4 * (rng.NextDouble() * 2 - 1)));
            }
        }
        rows[0][5] = 3.0e7f;
        rows[1][40] = 1.0e-30f;
        for (int k = 64; k < 96; k++) rows[2][k] *= 1.0e-12f;
        Array.Clear(rows[3], 128, 32);
        for (int k = 0; k < K; k++) rows[4][k] *= 3.0e-9f;
        for (int k = 0; k < K; k++) rows[5][k] *= 2.0e6f;
        return rows;
    }

    /// <summary>The worst and the root-mean-square error of a window's products, relative to what each value sums.</summary>
    private static (double Worst, double Rms) Error(Format f, byte[] blocks, int n, float[][] pool, int[] window, float[] got)
    {
        double worst = 0, squares = 0;
        var w = new double[K];
        for (int r = 0; r < n; r++)
        {
            for (int b = 0; b < K / f.Block; b++)
                Dequantize(f, blocks.AsSpan((r * (K / f.Block) + b) * f.BlockBytes, f.BlockBytes), w.AsSpan(b * f.Block, f.Block));
            for (int t = 0; t < window.Length; t++)
            {
                double value = 0, mass = 0;
                for (int k = 0; k < K; k++)
                {
                    double p = w[k] * pool[window[t]][k];
                    value += p;
                    mass += Math.Abs(p);
                }
                float have = got[t * n + r];
                Assert.True(float.IsFinite(have), $"{f.Name}: row {window[t]}, output {r} is {have}");
                double e = mass == 0 ? Math.Abs(have) : Math.Abs(have - value) / mass;
                worst = Math.Max(worst, e);
                squares += e * e;
            }
        }
        return (worst, Math.Sqrt(squares / ((double)n * window.Length)));
    }

    /// <summary>Whether this GPU runs the kernels (its simdgroup matrices lie in the lanes as the matrix kernel reads them).</summary>
    private static readonly Lazy<bool> ExpertsRun = new(() =>
    {
        using var on = new Kernel(Matrix);
        long before = GgmlWeightFiles.MetalBlockQuantProducts();
        int[][] picks = Enumerable.Range(0, 16).Select(_ => new[] { 0, 1, 2 }).ToArray();
        RunExperts(Formats[0], Blocks(Formats[0], ExpertRows * Experts, 98), own: false, Rows(98), picks, [0, 1]);
        return GgmlWeightFiles.MetalBlockQuantProducts() > before;
    });

    private const string ExpertsOff = "this GPU lays simdgroup matrices out another way than the kernels read them";

    private const int Experts = 12, Routes = 3, ExpertRows = 100;

    /// <summary>The routed experts' products [ExpertRows, Routes, rows] for each window: a row picks its three experts through
    /// a top-k of scores (so the ids are the device's own), each route its own input (<paramref name="own"/>) or the row's one.</summary>
    private static List<float[]> RunExperts(Format f, byte[] stack, bool own, float[][] pool, int[][] picks, params int[][] windows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle weight = GCHandle.Alloc(stack, GCHandleType.Pinned);
        var results = new List<float[]>();
        try
        {
            foreach (int[] window in windows)
            {
                int rows = window.Length, inputs = own ? Routes : 1;
                var g = new GraphProgramBuilder(record: true);
                int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [K, inputs, rows], IntPtr.Zero, 4L * K * inputs * rows);
                int scores = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [Experts, rows], IntPtr.Zero, 4L * Experts * rows);
                int w = g.Leaf(GraphLeafRole.Weight, f.Type, [K, ExpertRows, Experts], weight.AddrOfPinnedObject(), stack.Length);
                int ids = g.Op(GraphOp.TopK, [scores], [Routes]);
                g.Output(g.Op(GraphOp.MulMatId, [w, x, ids]), (long)ExpertRows * Routes * rows);
                using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
                var data = new float[K * inputs * rows];
                var score = new float[Experts * rows];
                for (int t = 0; t < rows; t++)
                {
                    // Route j's input: the row itself, or (its own) the pool's row j further on.
                    for (int j = 0; j < inputs; j++) pool[(window[t] + j) % pool.Length].CopyTo(data, (t * inputs + j) * K);
                    for (int j = 0; j < Routes; j++) score[t * Experts + picks[window[t]][j]] = Routes - j;
                }
                GCHandle a = GCHandle.Alloc(data, GCHandleType.Pinned), b = GCHandle.Alloc(score, GCHandleType.Pinned);
                try
                {
                    Assert.True(plan.Run([x, scores], [a.AddrOfPinnedObject(), b.AddrOfPinnedObject()], [4L * data.Length, 4L * score.Length]), plan.LastError);
                }
                finally
                {
                    a.Free();
                    b.Free();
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

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(Matrix)]
    [InlineData(PerRow)]
    public void AStepsExpertsAreItsPairsOwnProducts(int kernel)
    {
        if (!ExpertsRun.Value)
        {
            output.WriteLine("Not run here: " + ExpertsOff + ".");
            return;
        }
        float[][] pool = Rows(41);
        var rng = new Random(77);
        // Twelve experts for up to 48 pairs: most experts are picked by several rows.
        int[][] picks = Enumerable.Range(0, 16).Select(_ => Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(Routes).ToArray()).ToArray();
        int[][] windows = [[0, 1], [1, 0], [5, 2, 9], Enumerable.Range(0, 8).ToArray(), Enumerable.Range(4, 9).ToArray(), Enumerable.Range(0, 16).ToArray()];
        foreach (Format f in Formats)
            foreach (bool own in new[] { false, true })
            {
                byte[] stack = Blocks(f, ExpertRows * Experts, 3);
                long before = GgmlWeightFiles.MetalBlockQuantProducts();
                List<float[]> tiles;
                using (new Kernel(kernel)) tiles = RunExperts(f, stack, own, pool, picks, windows);
                Assert.Equal(windows.Length, GgmlWeightFiles.MetalBlockQuantProducts() - before);
                // ggml-metal's kernel: every row in a step of its own.
                List<float[]> ggml = RunExperts(f, stack, own, pool, picks, Enumerable.Range(0, 16).Select(r => new[] { r }).ToArray());
                Assert.Equal(before + windows.Length, GgmlWeightFiles.MetalBlockQuantProducts());
                var seen = new Dictionary<(int Row, int Route), uint[]>();
                double worst = 0, ggmlWorst = 0, squares = 0, ggmlSquares = 0;
                long count = 0;
                for (int i = 0; i < windows.Length; i++)
                    for (int t = 0; t < windows[i].Length; t++)
                        for (int j = 0; j < Routes; j++)
                        {
                            int row = windows[i][t], e = picks[row][j];
                            byte[] expert = stack.AsSpan(e * (stack.Length / Experts), stack.Length / Experts).ToArray();
                            float[][] input = [pool[own ? (row + j) % pool.Length : row]];
                            float[] mine = tiles[i].AsSpan((t * Routes + j) * ExpertRows, ExpertRows).ToArray();
                            var (w1, r1) = Error(f, expert, ExpertRows, input, [0], mine);
                            var (w2, r2) = Error(f, expert, ExpertRows, input, [0], ggml[row].AsSpan(j * ExpertRows, ExpertRows).ToArray());
                            worst = Math.Max(worst, w1);
                            ggmlWorst = Math.Max(ggmlWorst, w2);
                            squares += r1 * r1;
                            ggmlSquares += r2 * r2;
                            count++;
                            // A pair's bits: the same in every window, whatever the pairs beside it.
                            uint[] bits = MemoryMarshal.Cast<float, uint>(mine.AsSpan()).ToArray();
                            if (!seen.TryGetValue((row, j), out uint[]? first)) seen[(row, j)] = bits;
                            else Assert.True(first.AsSpan().SequenceEqual(bits), $"{f.Name}: row {row}, route {j} in window {i}");
                        }
                output.WriteLine($"{f.Name} experts, an input {(own ? "a route" : "a row")}: {(kernel == Matrix ? "matrix" : "per-row")} kernel worst {worst:e2} rms {Math.Sqrt(squares / count):e2} | ggml-metal worst {ggmlWorst:e2} rms {Math.Sqrt(ggmlSquares / count):e2}");
                Assert.True(worst <= 2e-6, $"{f.Name} experts: worst error {worst:e3} of the sums' mass");
                Assert.True(Math.Sqrt(squares / count) <= 1.5e-7, $"{f.Name} experts: rms error {Math.Sqrt(squares / count):e3} of the sums' mass");
            }
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherStepsAreGgmls()
    {
        float[][] pool = Rows(33);
        var rng = new Random(5);
        int[][] picks = Enumerable.Range(0, 16).Select(_ => Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(Routes).ToArray()).ToArray();
        foreach (Format f in Formats)
        {
            byte[] stack = Blocks(f, ExpertRows * Experts, 9);
            long before = GgmlWeightFiles.MetalBlockQuantProducts();
            // Off (the default): no step is taken.
            List<float[]> off;
            using (new Kernel(0)) off = RunExperts(f, stack, own: false, pool, picks, [0, 1], Enumerable.Range(0, 8).ToArray());
            // On: a step of one row and one of 17 rows (the pool's rows and the second again) are not taken either.
            int[][] windows = [[0], [3], Enumerable.Range(0, 16).Append(1).ToArray()];
            List<float[]> got;
            using (new Kernel(Matrix)) got = RunExperts(f, stack, own: false, pool, picks, windows);
            Assert.Equal(before, GgmlWeightFiles.MetalBlockQuantProducts());
            // ggml-metal's products: the exact ones as closely as F32 sums them.
            void Check(int[] window, float[] values)
            {
                for (int t = 0; t < window.Length; t++)
                    for (int j = 0; j < Routes; j++)
                    {
                        int row = window[t];
                        byte[] expert = stack.AsSpan(picks[row][j] * (stack.Length / Experts), stack.Length / Experts).ToArray();
                        var (worst, _) = Error(f, expert, ExpertRows, [pool[row]], [0], values.AsSpan((t * Routes + j) * ExpertRows, ExpertRows).ToArray());
                        Assert.True(worst <= 2e-6, $"{f.Name}: row {row}, route {j} of a step of {window.Length} rows: worst error {worst:e3}");
                    }
            }
            Check([0, 1], off[0]);
            Check(Enumerable.Range(0, 8).ToArray(), off[1]);
            for (int i = 0; i < windows.Length; i++) Check(windows[i], got[i]);
        }
    }
}

[CollectionDefinition(MetalBlockQuantExpertsTests.Serial, DisableParallelization = true)]
public sealed class MetalBlockQuantExpertsCollection;
