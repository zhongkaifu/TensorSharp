// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Products of block-quantized weights with a few columns (a batched decode step's rows, a verify window) on the pinned GGML
/// backend. A column's result is its own: run beside other columns or beside copies of itself it is the same bits, and it is
/// the dequantized weights' product within the rounding of the backend's activations (ggml-vulkan and ggml-cuda quantize a
/// few columns' activations to q8_1 for their integer-dot kernels).
/// </summary>
public sealed class GgmlFewColumnProductsTests
{
    private const int K = 1024, M = 64;

    // q8_1 activations put a random product 2e-3 to 6e-3 from the double-precision product of the dequantized weights; F32
    // activations about 1e-7. Another column's data mixed in, or a wrong block, moves it by tens of percent.
    private const double Bound = 2e-2;

    private readonly ITestOutputHelper _output;

    public GgmlFewColumnProductsTests(ITestOutputHelper output) => _output = output;

    /// <summary>ggml type, block values, block bytes, and where its fp16 scales sit in a block (each set to a small value).</summary>
    public static IEnumerable<object[]> Types() => new[]
    {
        new object[] { "Q4_0", 2, 32, 18, new[] { 0 } },
        new object[] { "Q8_0", 8, 32, 34, new[] { 0 } },
        new object[] { "Q2_K", 10, 256, 84, new[] { 80, 82 } },
        new object[] { "Q3_K", 11, 256, 110, new[] { 108 } },
        new object[] { "Q4_K", 12, 256, 144, new[] { 0, 2 } },
        new object[] { "Q5_K", 13, 256, 176, new[] { 0, 2 } },
        new object[] { "Q6_K", 14, 256, 210, new[] { 208 } },
        new object[] { "IQ1_S", 19, 256, 50, new[] { 0 } },
        new object[] { "IQ4_XS", 23, 256, 136, new[] { 0 } },
    };

    private static byte[] Weights(int blockValues, int blockBytes, int[] scaleOffsets, Random rng, int rows = M)
    {
        var w = new byte[(long)rows * K / blockValues * blockBytes];
        rng.NextBytes(w);
        for (int b = 0; b < w.Length / blockBytes; b++)
            foreach (int o in scaleOffsets)
            {
                ushort bits = BitConverter.HalfToUInt16Bits((System.Half)(0.002 + 0.004 * rng.NextDouble()));
                w[b * blockBytes + o] = (byte)bits;
                w[b * blockBytes + o + 1] = (byte)(bits >> 8);
            }
        return w;
    }

    private static float[] Run(int type, byte[] w, float[] x, int n)
    {
        GgmlBackendType backend = NetworkGraphTests.GgmlBackendOf(NetworkGraphTests.PinnedGgmlLane);
        IntPtr wp = Marshal.AllocHGlobal(w.Length), xp = Marshal.AllocHGlobal(x.Length * sizeof(float));
        try
        {
            Marshal.Copy(w, 0, wp, w.Length);
            Marshal.Copy(x, 0, xp, x.Length);
            var b = new GraphProgramBuilder(record: true);
            int wl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { K, M }, wp, w.Length);
            int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { K, n }, xp, (long)x.Length * sizeof(float));
            b.Output(b.Op(GraphOp.MulMat, wl, xl), (long)M * n);
            using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(b.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            foreach (IntPtr p in new[] { wp, xp })
            {
                GgmlBasicOps.InvalidateHostBuffer(p);
                Marshal.FreeHGlobal(p);
            }
        }
    }

    private const int Experts = 8, Used = 2;

    private static double RelL2(ReadOnlySpan<float> a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < b.Length; i++)
        {
            double d = (double)a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private static float[] RunExperts(int type, byte[] w, float[] x, int[] ids, int n)
    {
        GgmlBackendType backend = NetworkGraphTests.GgmlBackendOf(NetworkGraphTests.PinnedGgmlLane);
        IntPtr wp = Marshal.AllocHGlobal(w.Length), xp = Marshal.AllocHGlobal(x.Length * sizeof(float)),
            ip = Marshal.AllocHGlobal(ids.Length * sizeof(int));
        try
        {
            Marshal.Copy(w, 0, wp, w.Length);
            Marshal.Copy(x, 0, xp, x.Length);
            Marshal.Copy(ids, 0, ip, ids.Length);
            var b = new GraphProgramBuilder(record: true);
            int wl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { K, M, Experts }, wp, w.Length);
            int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { K, 1, n }, xp, (long)x.Length * sizeof(float));
            int il = b.Leaf(GraphLeafRole.Weight, GraphFormat.I32, stackalloc long[] { Used, n }, ip, (long)ids.Length * sizeof(int));
            b.Output(b.Op(GraphOp.MulMatId, [wl, xl, il]), (long)M * Used * n);
            using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(b.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            foreach (IntPtr p in new[] { wp, xp, ip })
            {
                GgmlBasicOps.InvalidateHostBuffer(p);
                Marshal.FreeHGlobal(p);
            }
        }
    }

    /// <summary>The same for the experts' product (MUL_MAT_ID) of 2 to 8 tokens, two routes a token: the first token's routes
    /// beside other tokens and beside copies of itself, each token routed as before, are the same bits, and every route is
    /// its expert's dequantized product. With every token routed to the first token's two experts, those experts compute
    /// all the rows: every route is still its expert's dequantized product, and its bits against the first run are reported,
    /// not held. An expert's rows pick its kernel: on x86 ggml-cpu takes its tiled K- and i-quant kernel from 8 rows
    /// (DEVELOPMENT.md, "Rounding by row count").</summary>
    [Theory]
    [MemberData(nameof(Types))]
    public void ATokensExpertProductsAreItsOwnBesideOtherTokens(string name, int type, int blockValues, int blockBytes, int[] scaleOffsets)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        var rng = new Random(4052 + type);
        byte[] w = Weights(blockValues, blockBytes, scaleOffsets, rng, M * Experts);
        var wf = new float[(long)M * Experts * K];
        NativeDequant.DequantizeToFloat32(type, w, 0, wf, 0, wf.Length);
        foreach (int n in new[] { 2, 3, 4, 8 })
        {
            var x = new float[K * n];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            var ids = new int[Used * n];
            for (int t = 0; t < n; t++)
            {
                ids[t * Used] = rng.Next(Experts);
                ids[t * Used + 1] = (ids[t * Used] + 1 + rng.Next(Experts - 1)) % Experts;
            }
            float[] mixed = RunExperts(type, w, x, ids, n);
            // Every other token replaced by a copy of token 0, each routed as before: every expert computes as many rows.
            var copies = new float[K * n];
            for (int t = 0; t < n; t++) Array.Copy(x, 0, copies, t * K, K);
            float[] same = RunExperts(type, w, copies, ids, n);
            // The copies all routed to token 0's two experts, which then compute n rows each.
            var stackedIds = new int[Used * n];
            for (int t = 0; t < n; t++)
            {
                stackedIds[t * Used] = ids[0];
                stackedIds[t * Used + 1] = ids[1];
            }
            float[] stacked = RunExperts(type, w, copies, stackedIds, n);

            double worst = WorstRoute(wf, x, ids, mixed, n), worstStacked = WorstRoute(wf, copies, stackedIds, stacked, n);
            bool firstTokenSame = mixed.AsSpan(0, Used * M).SequenceEqual(same.AsSpan(0, Used * M));
            bool stackedSame = mixed.AsSpan(0, Used * M).SequenceEqual(stacked.AsSpan(0, Used * M));
            // Alone the token may take another kernel (one column): reported, not held to the bits.
            float[] alone = RunExperts(type, w, x.AsSpan(0, K).ToArray(), ids.AsSpan(0, Used).ToArray(), 1);
            _output.WriteLine($"{lane.Lane} {name} experts x {n} tokens: worst route relL2 {worst:E2} from the dequantized product " +
                $"({worstStacked:E2} on two experts); token 0 beside copies of itself {(firstTokenSame ? "the same bits" : "DIFFERS")}; " +
                $"on two experts {(stackedSame ? "the same bits" : $"{RelL2(stacked.AsSpan(0, Used * M), mixed.AsSpan(0, Used * M).ToArray()):E2} apart")}; " +
                $"{RelL2(mixed.AsSpan(0, Used * M), alone):E2} from token 0 alone");
            Assert.True(worst < Bound, $"{name} experts, {n} tokens: a route is {worst:E2} from the dequantized product (bound {Bound:E0})");
            Assert.True(worstStacked < Bound,
                $"{name} experts, {n} tokens on two experts: a route is {worstStacked:E2} from the dequantized product (bound {Bound:E0})");
            Assert.True(firstTokenSame, $"{name} experts, {n} tokens: token 0 differs beside copies of itself");
        }
    }

    /// <summary>The worst route's relative L2 distance from the double-precision product of its expert's dequantized weights.</summary>
    private static double WorstRoute(float[] wf, float[] x, int[] ids, float[] result, int n)
    {
        double worst = 0;
        for (int t = 0; t < n; t++)
            for (int r = 0; r < Used; r++)
            {
                double num = 0, den = 0;
                for (int m = 0; m < M; m++)
                {
                    double e = 0;
                    long row = ((long)ids[t * Used + r] * M + m) * K;
                    for (int k = 0; k < K; k++) e += (double)wf[row + k] * x[t * K + k];
                    double d = result[(t * Used + r) * M + m] - e;
                    num += d * d;
                    den += e * e;
                }
                worst = Math.Max(worst, Math.Sqrt(num / Math.Max(den, 1e-30)));
            }
        return worst;
    }

    /// <summary>Columns 2 to 8: the first column beside other columns and beside copies of itself is the same bits, and every
    /// column is the dequantized product within the activations' rounding.</summary>
    [Theory]
    [MemberData(nameof(Types))]
    public void AColumnIsItsOwnProductBesideOtherColumns(string name, int type, int blockValues, int blockBytes, int[] scaleOffsets)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        var rng = new Random(2026 + type);
        byte[] w = Weights(blockValues, blockBytes, scaleOffsets, rng);
        var wf = new float[(long)M * K];
        NativeDequant.DequantizeToFloat32(type, w, 0, wf, 0, wf.Length);
        foreach (int n in new[] { 2, 3, 4, 5, 8 })
        {
            var x = new float[K * n];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            float[] mixed = Run(type, w, x, n);
            var copies = new float[K * n];
            for (int j = 0; j < n; j++) Array.Copy(x, 0, copies, j * K, K);
            float[] same = Run(type, w, copies, n);

            double worst = 0;
            for (int j = 0; j < n; j++)
            {
                double num = 0, den = 0;
                for (int m = 0; m < M; m++)
                {
                    double e = 0;
                    for (int k = 0; k < K; k++) e += (double)wf[(long)m * K + k] * x[j * K + k];
                    double d = mixed[j * M + m] - e;
                    num += d * d;
                    den += e * e;
                }
                worst = Math.Max(worst, Math.Sqrt(num / Math.Max(den, 1e-30)));
            }
            bool firstColumnSame = mixed.AsSpan(0, M).SequenceEqual(same.AsSpan(0, M));
            float[] alone = Run(type, w, x.AsSpan(0, K).ToArray(), 1);
            _output.WriteLine($"{lane.Lane} {name} x {n} columns: worst column relL2 {worst:E2} from the dequantized product; " +
                $"column 0 beside copies of itself {(firstColumnSame ? "the same bits" : "DIFFERS")}; " +
                $"{RelL2(mixed.AsSpan(0, M), alone):E2} from column 0 alone");
            Assert.True(worst < Bound, $"{name}, {n} columns: a column is {worst:E2} from the dequantized product (bound {Bound:E0})");
            Assert.True(firstColumnSame, $"{name}, {n} columns: column 0 differs beside copies of itself");
        }
    }
}
