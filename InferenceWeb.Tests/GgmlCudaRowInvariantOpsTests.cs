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
/// With ggml_cuda's row-invariant steps on (TS_GGML_ROW_INVARIANT_DECODE=1), the ops of a verify window compute each of its
/// rows as the one-row decode step at that position computes it, bit for bit: a weight product's column beside 1 to 15 others (every block format and float weights, rows of 1,024 to
/// 4,096 values), a token's routed experts beside other tokens, and a window row's attention against the decode row's (its own
/// 256-key bucket, its own causal mask), across a bucket edge. ggml-cuda picks a product's kernel by its columns (one-column
/// mat-vec; a mat-vec of two warps from five columns; few-row MMQ from three to six columns of 2,048-value rows; MMQ or cuBLAS
/// past eight), a token's experts by the tokens (the one-token mat-vec, a warp a token beside others) and an attention's tiles
/// and key splits by its query rows, and each rounds its sums its own way; a float weight's one-column product fused with
/// its gate and activation rounds unlike the unfused chain. (A40, ggml v1.3.0: every type parted at some width before.)
/// </summary>
public sealed class GgmlCudaRowInvariantOpsTests
{
    private const int M = 256;
    private readonly ITestOutputHelper _output;

    public GgmlCudaRowInvariantOpsTests(ITestOutputHelper output) => _output = output;

    private static readonly int[] Widths = { 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 };

    /// <summary>ggml type, block values, block bytes, and where its fp16 scales sit in a block (each set to a small value);
    /// float types have no blocks (0).</summary>
    public static IEnumerable<object[]> Types() => new[]
    {
        new object[] { "F32", 0, 1, 4, Array.Empty<int>() },
        new object[] { "F16", 1, 1, 2, Array.Empty<int>() },
        new object[] { "BF16", 30, 1, 2, Array.Empty<int>() },
        new object[] { "Q4_0", 2, 32, 18, new[] { 0 } },
        new object[] { "Q5_0", 6, 32, 22, new[] { 0 } },
        new object[] { "Q8_0", 8, 32, 34, new[] { 0 } },
        new object[] { "Q2_K", 10, 256, 84, new[] { 80, 82 } },
        new object[] { "Q3_K", 11, 256, 110, new[] { 108 } },
        new object[] { "Q4_K", 12, 256, 144, new[] { 0, 2 } },
        new object[] { "Q5_K", 13, 256, 176, new[] { 0, 2 } },
        new object[] { "Q6_K", 14, 256, 210, new[] { 208 } },
        new object[] { "IQ4_NL", 20, 32, 18, new[] { 0 } },
        new object[] { "IQ3_S", 21, 256, 110, new[] { 0 } },
        new object[] { "IQ4_XS", 23, 256, 136, new[] { 0 } },
    };

    private static byte[] Weights(int type, int blockValues, int blockBytes, int[] scaleOffsets, Random rng, long values)
    {
        if (type is 0 or 1 or 30)
        {
            var raw = new byte[values * blockBytes];
            for (long i = 0; i < values; i++)
            {
                float v = (float)((rng.NextDouble() * 2 - 1) * 0.05);
                switch (type)
                {
                    case 0: BitConverter.TryWriteBytes(raw.AsSpan((int)(i * 4)), v); break;
                    case 1: BitConverter.TryWriteBytes(raw.AsSpan((int)(i * 2)), BitConverter.HalfToUInt16Bits((Half)v)); break;
                    default: BitConverter.TryWriteBytes(raw.AsSpan((int)(i * 2)), (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)); break;
                }
            }
            return raw;
        }
        var w = new byte[values / blockValues * blockBytes];
        rng.NextBytes(w);
        for (long b = 0; b < w.Length / blockBytes; b++)
            foreach (int o in scaleOffsets)
            {
                ushort bits = BitConverter.HalfToUInt16Bits((Half)(0.002 + 0.004 * rng.NextDouble()));
                w[b * blockBytes + o] = (byte)bits;
                w[b * blockBytes + o + 1] = (byte)(bits >> 8);
            }
        return w;
    }

    private static float[] Activations(Random rng, int count)
    {
        var x = new float[count];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    private static float[] Product(int type, byte[] w, int k, float[] x, int n, int rows = M)
    {
        IntPtr wp = Marshal.AllocHGlobal(w.Length), xp = Marshal.AllocHGlobal(x.Length * sizeof(float));
        try
        {
            Marshal.Copy(w, 0, wp, w.Length);
            Marshal.Copy(x, 0, xp, x.Length);
            var b = new GraphProgramBuilder(record: true);
            b.MarkRowSteps();   // a decode step's or verify window's program (GraphProgram.RowSteps)
            int wl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, rows }, wp, w.Length);
            int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { k, n }, xp, (long)x.Length * sizeof(float));
            b.Output(b.Op(GraphOp.MulMat, wl, xl), (long)rows * n);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(b.ToProgram(replayable: false, reorder: false));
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

    /// <summary>Column j of a product of 2 to 16 columns is the product of column j alone, bit for bit, for rows of 256 to
    /// 4,096 values. (ggml-cuda has kernels of their own for one column of BF16 weights, which a window's broadcast product
    /// does not take: such a window computes each row as its own product.)</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Types))]
    public void ProductColumnsAreTheirOneColumnProducts(string name, int type, int blockValues, int blockBytes, int[] scaleOffsets)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        var failures = new List<string>();
        foreach (int k in new[] { 256, 512, 1024, 2048, 4096 })
        {
            var rng = new Random(9100 + type * 7 + k);
            byte[] w = Weights(type, blockValues, blockBytes, scaleOffsets, rng, (long)k * M);
            float[] x = Activations(rng, k * Widths[^1]);
            var alone = new float[Widths[^1]][];
            for (int j = 0; j < alone.Length; j++) alone[j] = Product(type, w, k, x.AsSpan(j * k, k).ToArray(), 1);
            var apart = new List<string>();
            foreach (int n in Widths)
            {
                float[] wide = Product(type, w, k, x.AsSpan(0, k * n).ToArray(), n);
                int differ = 0;
                double worst = 0;
                for (int j = 0; j < n; j++)
                {
                    if (wide.AsSpan(j * M, M).SequenceEqual(alone[j])) continue;
                    differ++;
                    for (int m = 0; m < M; m++) worst = Math.Max(worst, Math.Abs(wide[j * M + m] - alone[j][m]));
                }
                if (differ > 0) apart.Add($"{n} ({differ} col, {worst:E1})");
            }
            string line = $"{name} K={k}: " + (apart.Count == 0 ? "every width the one-column bits" : "apart at " + string.Join(", ", apart));
            _output.WriteLine(line);
            if (apart.Count > 0) failures.Add(line);
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>The same for rows of 2 to 8 values and up to 16 outputs (a hyper-connection's mix of its streams), which
    /// ggml-cuda computes with a kernel of their own where no other matrix or channel is beside them (since ggml 1.4).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("F32", 0, 4)]
    [InlineData("F16", 1, 2)]
    [InlineData("BF16", 30, 2)]
    public void ColumnsOfVeryShortRowsAreTheirOneColumnProducts(string name, int type, int valueBytes)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        var apart = new List<string>();
        foreach (int k in new[] { 2, 3, 4, 8 })
            foreach (int rows in new[] { 1, 4, 16 })
            {
                var rng = new Random(6400 + type * 7 + k * 31 + rows);
                byte[] w = Weights(type, 1, valueBytes, [], rng, (long)k * rows);
                float[] x = Activations(rng, k * Widths[^1]);
                foreach (int n in Widths)
                {
                    float[] wide = Product(type, w, k, x.AsSpan(0, k * n).ToArray(), n, rows);
                    for (int j = 0; j < n; j++)
                        if (!wide.AsSpan(j * rows, rows).SequenceEqual(Product(type, w, k, x.AsSpan(j * k, k).ToArray(), 1, rows)))
                            apart.Add($"{name} K={k} outputs={rows}: column {j} of {n}");
                }
            }
        Assert.True(apart.Count == 0, string.Join("\n", apart));
    }

    /// <summary>The blocks of a packed matrix (the in-projection of Qwen 3.5's delta net: a one-row step multiplies it whole, a
    /// verify window block by block) are rows of the whole matrix's one-column product. Since ggml 1.4 ggml-cuda sums a row of a BF16
    /// matrix over more warps the fewer rows the matrix has, so a block of 16 rows alone rounds apart from the same rows among 4,640.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Types))]
    public void BlocksOfAPackedMatrixAreRowsOfItsOneColumnProduct(string name, int type, int blockValues, int blockBytes, int[] scaleOffsets)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        const int k = 1024, rows = 4640;
        int[] blocks = { 2560, 2048, 16, 16 };
        var rng = new Random(4640 + type);
        byte[] w = Weights(type, blockValues, blockBytes, scaleOffsets, rng, (long)k * rows);
        float[] x = Activations(rng, k * 5);
        var whole = new float[5][];
        for (int j = 0; j < whole.Length; j++) whole[j] = Product(type, w, k, x.AsSpan(j * k, k).ToArray(), 1, rows);
        var apart = new List<string>();
        foreach (int n in new[] { 1, 2, 5 })
        {
            float[][] parts = BlockProducts(type, w, k, rows, blocks, x.AsSpan(0, k * n).ToArray(), n);
            for (int p = 0, first = 0; p < blocks.Length; first += blocks[p++])
                for (int j = 0; j < n; j++)
                    if (!parts[p].AsSpan(j * blocks[p], blocks[p]).SequenceEqual(whole[j].AsSpan(first, blocks[p])))
                        apart.Add($"{name}: rows {first} to {first + blocks[p] - 1}, column {j} of {n}");
        }
        Assert.True(apart.Count == 0, string.Join("\n", apart));
    }

    /// <summary>The products of consecutive blocks of a matrix's rows with the same columns, in one step's program.</summary>
    private static float[][] BlockProducts(int type, byte[] w, int k, int rows, int[] blocks, float[] x, int n)
    {
        IntPtr wp = Marshal.AllocHGlobal(w.Length), xp = Marshal.AllocHGlobal(x.Length * sizeof(float));
        try
        {
            Marshal.Copy(w, 0, wp, w.Length);
            Marshal.Copy(x, 0, xp, x.Length);
            var b = new GraphProgramBuilder(record: true);
            b.MarkRowSteps();
            int wl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, rows }, wp, w.Length);
            int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { k, n }, xp, (long)x.Length * sizeof(float));
            long rowBytes = w.Length / rows, first = 0;
            foreach (int count in blocks)
            {
                // A block as StandardDecoderModel's MatMulRows views it.
                int block = b.Op(GraphOp.View, [wl], [2, k, count, 1, 1, rowBytes, 0, 0, first * rowBytes]);
                b.Output(b.Op(GraphOp.MulMat, block, xl), (long)count * n);
                first += count;
            }
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(b.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty), plan.LastError);
            return blocks.Select((_, i) => (float[])plan.Outputs[i].Clone()).ToArray();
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

    private const int Experts = 16, Used = 4;

    private static float[] ExpertProduct(int type, byte[] w, int k, float[] x, bool perRoute, int[] ids, int n, int used = Used,
        int expertRows = M, bool rowSteps = true)
    {
        IntPtr wp = Marshal.AllocHGlobal(w.Length), xp = Marshal.AllocHGlobal(x.Length * sizeof(float)),
            ip = Marshal.AllocHGlobal(ids.Length * sizeof(int));
        try
        {
            Marshal.Copy(w, 0, wp, w.Length);
            Marshal.Copy(x, 0, xp, x.Length);
            Marshal.Copy(ids, 0, ip, ids.Length);
            var b = new GraphProgramBuilder(record: true);
            if (rowSteps) b.MarkRowSteps();   // a decode step's or verify window's program (GraphProgram.RowSteps)
            int wl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, expertRows, Experts }, wp, w.Length);
            int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { k, perRoute ? used : 1, n }, xp, (long)x.Length * sizeof(float));
            int il = b.Leaf(GraphLeafRole.Weight, GraphFormat.I32, stackalloc long[] { used, n }, ip, (long)ids.Length * sizeof(int));
            b.Output(b.Op(GraphOp.MulMatId, [wl, xl, il]), (long)expertRows * used * n);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(b.ToProgram(replayable: false, reorder: false));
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

    /// <summary>A token's routed experts (four of sixteen; one input a token, as gate and up read, or one a route, as down
    /// reads) beside 1 to 15 other tokens are its experts alone, bit for bit.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Types))]
    public void ExpertRowsAreTheirOneRowProducts(string name, int type, int blockValues, int blockBytes, int[] scaleOffsets)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        var failures = new List<string>();
        // One route a token too (LFM3's depthformer head picks one codebook table a row), and 64-value rows where the type's
        // blocks allow them (its q8_1 activation rows are padded to 512 values).
        foreach (int k in blockValues == 256 ? new[] { 1024, 2048 } : new[] { 64, 1024, 2048 })
        foreach (int used in new[] { 1, Used })
            foreach (bool perRoute in used == 1 ? new[] { false } : new[] { false, true })
            {
                var rng = new Random(7300 + type * 7 + k + (perRoute ? 1 : 0) + used * 13);
                byte[] w = Weights(type, blockValues, blockBytes, scaleOffsets, rng, (long)k * M * Experts);
                int inputs = perRoute ? used : 1, tokens = Widths[^1];
                float[] x = Activations(rng, k * inputs * tokens);
                var ids = new int[used * tokens];
                for (int t = 0; t < tokens; t++)
                    for (int r = 0; r < used; r++)
                        ids[t * used + r] = (t * 5 + r * 3 + rng.Next(2)) % Experts;
                var alone = new float[tokens][];
                for (int t = 0; t < tokens; t++)
                    alone[t] = ExpertProduct(type, w, k, x.AsSpan(t * k * inputs, k * inputs).ToArray(), perRoute, ids.AsSpan(t * used, used).ToArray(), 1, used);
                var apart = new List<string>();
                foreach (int n in Widths)
                {
                    float[] wide = ExpertProduct(type, w, k, x.AsSpan(0, k * inputs * n).ToArray(), perRoute, ids.AsSpan(0, used * n).ToArray(), n, used);
                    int differ = 0;
                    double worst = 0;
                    for (int t = 0; t < n; t++)
                    {
                        if (wide.AsSpan(t * used * M, used * M).SequenceEqual(alone[t])) continue;
                        differ++;
                        for (int m = 0; m < used * M; m++) worst = Math.Max(worst, Math.Abs(wide[t * used * M + m] - alone[t][m]));
                    }
                    if (differ > 0) apart.Add($"{n} ({differ} tok, {worst:E1})");
                }
                string line = $"{name} experts K={k} routes={used}{(perRoute ? " per-route input" : "")}: " +
                    (apart.Count == 0 ? "every width the one-token bits" : "apart at " + string.Join(", ", apart));
                _output.WriteLine(line);
                if (apart.Count > 0) failures.Add(line);
            }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>Experts of a row count ggml-cuda's one-token mat-vec does not tile (LFM3's depthformer head: 2,017 codes a
    /// codebook table, one table a row, 64-value rows) keep the values the step computes with the switch off. Before ggml 1.4.0
    /// the mat-vec's last block of each expert wrote rows past it into the next route's result (its row bound was the token's
    /// stride), and the head's codebooks came back wrong (max |error| 2.5 against 0.06) where a step's tokens are merged into
    /// one.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("Q8_0", 8, 32, 34, 64)]
    [InlineData("Q4_0", 2, 32, 18, 64)]
    [InlineData("Q8_0", 8, 32, 34, 1024)]
    public void ExpertsOfAnUntiledRowCountKeepTheirValues(string name, int type, int blockValues, int blockBytes, int k)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        const int rows = 2017, tokens = 4;
        var rng = new Random(4100 + type + k);
        byte[] w = Weights(type, blockValues, blockBytes, new[] { 0 }, rng, (long)k * rows * Experts);
        float[] x = Activations(rng, k * tokens);
        int[] ids = { 3, 11, 0, 7 };
        float[] reference;
        using (RowInvariantGgmlCuda.Off())
            reference = ExpertProduct(type, w, k, x, perRoute: false, ids, tokens, used: 1, expertRows: rows, rowSteps: false);
        float[] actual;
        using (RowInvariantGgmlCuda.On())
            actual = ExpertProduct(type, w, k, x, perRoute: false, ids, tokens, used: 1, expertRows: rows);
        double worst = 0;
        for (int i = 0; i < reference.Length; i++) worst = Math.Max(worst, Math.Abs(actual[i] - reference[i]));
        _output.WriteLine($"{name} K={k}: {rows} expert rows, {tokens} tokens of one route: max |difference| {worst:E2}");
        Assert.True(worst <= 1e-4 * Math.Max(1.0, reference.Max(Math.Abs)), $"{name} K={k}: max |difference| {worst:E2} from the switch-off product");
    }

    /// <summary>silu(gate · x) * (up · x) of one column as ggml-cuda fuses it (one mat-vec launch computing both products and
    /// the activation) is the unfused chain's (the two products' outputs kept, so nothing fuses), and the first column of a
    /// four-column chain, bit for bit; the same for one token's routed experts.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(Types))]
    public void FusedGateUpActivationIsTheUnfusedChain(string name, int type, int blockValues, int blockBytes, int[] scaleOffsets)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        const int k = 2048;
        var rng = new Random(5100 + type);
        byte[] gate = Weights(type, blockValues, blockBytes, scaleOffsets, rng, (long)k * M * Experts);
        byte[] up = Weights(type, blockValues, blockBytes, scaleOffsets, rng, (long)k * M * Experts);
        float[] x = Activations(rng, k * 4);
        int[] ids = { 3, 7, 11, 14, 1, 5, 9, 12, 0, 2, 4, 6, 8, 10, 13, 15 };
        var lines = new List<string>();
        foreach (bool experts in new[] { false, true })
        {
            float[] fused = Chain(experts, 1, keepProducts: false), unfused = Chain(experts, 1, keepProducts: true), wide = Chain(experts, 4, keepProducts: false);
            int width = experts ? Used * M : M;
            bool sameUnfused = fused.AsSpan(0, width).SequenceEqual(unfused.AsSpan(0, width));
            bool sameWide = fused.AsSpan(0, width).SequenceEqual(wide.AsSpan(0, width));
            lines.Add($"{name}{(experts ? " experts" : "")}: fused one column {(sameUnfused ? "=" : "!=")} unfused, {(sameWide ? "=" : "!=")} column 0 of four");
        }
        _output.WriteLine(string.Join("; ", lines));
        Assert.DoesNotContain(lines, l => l.Contains("!="));

        float[] Chain(bool experts, int n, bool keepProducts)
        {
            var handles = new List<IntPtr>();
            IntPtr Pin(byte[] bytes)
            {
                IntPtr p = Marshal.AllocHGlobal(bytes.Length);
                Marshal.Copy(bytes, 0, p, bytes.Length);
                handles.Add(p);
                return p;
            }
            try
            {
                byte[] xb = new byte[k * n * sizeof(float)];
                Buffer.BlockCopy(x, 0, xb, 0, xb.Length);
                byte[] ib = new byte[Used * n * sizeof(int)];
                Buffer.BlockCopy(ids, 0, ib, 0, ib.Length);
                var b = new GraphProgramBuilder(record: true);
                b.MarkRowSteps();   // a decode step's or verify window's program (GraphProgram.RowSteps)
                int g, u;
                int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, experts ? new long[] { k, 1, n } : new long[] { k, n }, Pin(xb), xb.Length);
                if (experts)
                {
                    int il = b.Leaf(GraphLeafRole.Weight, GraphFormat.I32, stackalloc long[] { Used, n }, Pin(ib), ib.Length);
                    int gl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, M, Experts }, Pin(gate), gate.Length);
                    int ul = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, M, Experts }, Pin(up), up.Length);
                    g = b.Op(GraphOp.MulMatId, [gl, xl, il]);
                    u = b.Op(GraphOp.MulMatId, [ul, xl, il]);
                }
                else
                {
                    int gl = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, M }, Pin(gate), (long)k * M / Math.Max(1, blockValues) * blockBytes);
                    int ul = b.Leaf(GraphLeafRole.Weight, type, stackalloc long[] { k, M }, Pin(up), (long)k * M / Math.Max(1, blockValues) * blockBytes);
                    g = b.Op(GraphOp.MulMat, gl, xl);
                    u = b.Op(GraphOp.MulMat, ul, xl);
                }
                long count = (long)M * (experts ? Used : 1) * n;
                b.Output(b.Op(GraphOp.SwigluSplit, g, u), count);
                if (keepProducts)
                {
                    b.Output(g, count);
                    b.Output(u, count);
                }
                using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(b.ToProgram(replayable: false, reorder: false));
                Assert.True(plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty), plan.LastError);
                return (float[])plan.Outputs[0].Clone();
            }
            finally
            {
                foreach (IntPtr p in handles)
                {
                    GgmlBasicOps.InvalidateHostBuffer(p);
                    Marshal.FreeHGlobal(p);
                }
            }
        }
    }

    private const int Capacity = 8448, Bucket = 256;

    /// <summary>With the switch on, a graph that is not a decoder's decode step or verify window (no
    /// <see cref="GraphProgram.RowSteps"/>: a diffusion step, a prompt chunk, a speech head) is the graph the switch-off build
    /// makes: an 8-row attention and an 8-row Q4_K product, the same nodes and kernels and the same bits. The switch had
    /// reached every graph: a diffusion transformer's step on two GPUs ran its rows' attention as TensorSharp's CUSTOM node,
    /// which the meta backend's ggml_backend_graph_compute does not take ("op not supported node_7 (CUSTOM)", an abort), and
    /// LFM3's depthformer head came back wrong. Marked, the same graph does take the row-invariant kernels.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void GraphsThatAreNotDecodeStepsKeepGgmlsKernels()
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        const int headDim = 128, heads = 8, kvHeads = 2, rows = 8, window = 256, start = 100, k = 2048, outRows = 512;
        var rng = new Random(5150);
        float[] q = Activations(rng, headDim * heads * rows);
        Half[] kCache = Activations(rng, headDim * window * kvHeads).Select(v => (Half)v).ToArray();
        Half[] vCache = Activations(rng, headDim * window * kvHeads).Select(v => (Half)v).ToArray();
        var mask = new Half[window * rows];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < window; c++)
                mask[r * window + c] = c <= start + r ? (Half)0f : Half.NegativeInfinity;
        byte[] w = Weights(12, 256, 144, new[] { 0, 2 }, rng, (long)k * outRows);
        float[] x = Activations(rng, k * rows);
        float scale = 1f / MathF.Sqrt(headDim);

        (float[] Attention, float[] Product, long Nodes, long Kernels) Run(bool rowSteps)
        {
            var attention = new float[headDim * heads * rows];
            var product = new float[outRows * rows];
            using var graph = new GgmlGraph(64, replayable: true);
            if (rowSteps) graph.MarkRowSteps();
            int Input(int type, long bytes, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, nint.Zero, bytes);
            fixed (byte* wd = w)
            {
                int qi = Input(GgmlType.F32, q.LongLength * sizeof(float), headDim, heads, rows, 1);
                int ki = Input(GgmlType.F16, kCache.LongLength * sizeof(ushort), headDim, window, kvHeads, 1);
                int vi = Input(GgmlType.F16, vCache.LongLength * sizeof(ushort), headDim, window, kvHeads, 1);
                int mi = Input(GgmlType.F16, mask.LongLength * sizeof(ushort), window, rows, 1, 1);
                int xi = Input(GgmlType.F32, x.LongLength * sizeof(float), k, rows, 1, 1);
                int wl = graph.Leaf(GgmlLeafRole.Weight, 12, new long[] { k, outRows, 1, 1 }, (nint)wd, w.LongLength);
                int qp = graph.Op(GgmlGraphOp.Permute, stackalloc[] { qi }, stackalloc long[] { 0, 2, 1, 3 });
                int kw = graph.Op(GgmlGraphOp.KvWindow, stackalloc[] { ki },
                    stackalloc long[] { headDim, window, kvHeads, 0, window, GgmlType.F16, rows, heads / kvHeads });
                int vw = graph.Op(GgmlGraphOp.KvWindow, stackalloc[] { vi },
                    stackalloc long[] { headDim, window, kvHeads, 0, window, GgmlType.F16, rows, heads / kvHeads });
                int fa = graph.Op(GgmlGraphOp.FlashAttnExt, stackalloc[] { qp, kw, vw, mi }, stackalloc long[] { 10 }, stackalloc[] { scale });
                int mm = graph.Op(GgmlGraphOp.MulMat, wl, xi);
                fixed (float* qd = q, xd = x, ad = attention, pd = product)
                fixed (Half* kd = kCache, vd = vCache, md = mask)
                {
                    graph.Output(fa, (nint)ad, attention.LongLength * sizeof(float));
                    graph.Output(mm, (nint)pd, product.LongLength * sizeof(float));
                    Assert.True(graph.Run(new[] { qi, ki, vi, mi, xi }, new nint[] { (nint)qd, (nint)kd, (nint)vd, (nint)md, (nint)xd },
                        new[] { q.LongLength * sizeof(float), kCache.LongLength * sizeof(ushort), vCache.LongLength * sizeof(ushort),
                                mask.LongLength * sizeof(ushort), x.LongLength * sizeof(float) }),
                        GgmlBasicOps.LastNativeError());
                }
                GgmlBasicOps.InvalidateHostBuffer((nint)wd);
            }
            long[] census = graph.Census();
            return (attention, product, census[0], census[1]);
        }

        var off = default((float[] Attention, float[] Product, long Nodes, long Kernels));
        var unmarked = off;
        var marked = off;
        using (RowInvariantGgmlCuda.Off()) off = Run(rowSteps: false);
        using (RowInvariantGgmlCuda.On())
        {
            unmarked = Run(rowSteps: false);
            marked = Run(rowSteps: true);
        }
        _output.WriteLine($"switch off: {off.Nodes} nodes, {off.Kernels} kernels; on, unmarked: {unmarked.Nodes} / {unmarked.Kernels}; " +
            $"on, a decode step: {marked.Nodes} / {marked.Kernels}");
        Assert.Equal(off.Nodes, unmarked.Nodes);
        Assert.Equal(off.Kernels, unmarked.Kernels);
        Assert.True(off.Attention.AsSpan().SequenceEqual(unmarked.Attention), "the unmarked graph's attention is not the switch-off bits");
        Assert.True(off.Product.AsSpan().SequenceEqual(unmarked.Product), "the unmarked graph's product is not the switch-off bits");
        Assert.NotEqual(off.Kernels, marked.Kernels);
    }

    /// <summary>A verify window's attention rows are the decode rows' bit for bit: the window attends the cache cells of its
    /// last row's bucket (from its first row's band bucket with a sliding window), each decode row the cells of its own
    /// (<see cref="AttentionRowViews"/>, which the window's op carries), and the window's rows are causal (and banded) over
    /// theirs. Windows of 2 to 16 rows inside a bucket and across its edge, at 100 to 8,185 keys, head dims 128, 256 and
    /// 512, GQA groups 2 to 8, F16 caches, without and with a sliding band (across its bucket too). ggml-cuda splits a row's
    /// keys by the keys it reads (the vector kernel's parallel blocks, the MMA kernel's stream-k ranges), so a row over the
    /// window's wider keys had rounded apart: on an RTX 4090 from 512 keys (d256 GQA 4: the vector kernel), on an A40 and
    /// the RTX 4090 from about 4K keys for every head layout (ggml v1.3.0).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(256, 8, 2, 0)]
    [InlineData(256, 16, 2, 0)]
    [InlineData(128, 16, 2, 0)]
    [InlineData(128, 8, 4, 0)]
    [InlineData(512, 8, 2, 0)]
    [InlineData(256, 8, 2, 200)]
    [InlineData(128, 8, 4, 100)]
    public unsafe void AttentionWindowRowsAreTheirDecodeRows(int headDim, int heads, int kvHeads, int band)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        var rng = new Random(headDim * 31 + heads + band);
        long cacheValues = (long)kvHeads * Capacity * headDim;
        IntPtr kp = Marshal.AllocHGlobal((IntPtr)(cacheValues * sizeof(ushort))), vp = Marshal.AllocHGlobal((IntPtr)(cacheValues * sizeof(ushort)));
        float scale = 1f / MathF.Sqrt(headDim);
        try
        {
            var kv = new Span<Half>((void*)kp, (int)cacheValues);
            var vv = new Span<Half>((void*)vp, (int)cacheValues);
            for (int i = 0; i < kv.Length; i++)
            {
                kv[i] = (Half)(2 * rng.NextSingle() - 1);
                vv[i] = (Half)(2 * rng.NextSingle() - 1);
            }
            var failures = new List<string>();
            int[] starts = band > 0 ? new[] { 100, 250, 452, 509, 4090, 8185 } : new[] { 100, 250, 509, 2045, 4090, 8185 };
            foreach (int start in starts)
                foreach (int n in new[] { 2, 4, 5, 8, 9, 16 })
                {
                    float[] q = Activations(rng, headDim * heads * n);
                    float[] wide = Attend(q, n, start, First(start), End(start + n));
                    int differ = 0;
                    double worst = 0;
                    for (int r = 0; r < n; r++)
                    {
                        float[] row = Attend(q.AsSpan(r * headDim * heads, headDim * heads).ToArray(), 1, start + r, First(start + r), End(start + r + 1));
                        if (wide.AsSpan(r * headDim * heads, headDim * heads).SequenceEqual(row)) continue;
                        differ++;
                        for (int i = 0; i < row.Length; i++) worst = Math.Max(worst, Math.Abs(wide[r * headDim * heads + i] - row[i]));
                    }
                    if (differ > 0) failures.Add($"d{headDim} h{heads}/{kvHeads} band {band}: {n} rows at {start}: {differ} rows apart (largest {worst:E1})");
                }
            _output.WriteLine($"d{headDim} h{heads}/{kvHeads} band {band}: " + (failures.Count == 0 ? "every window row the decode row's bits" : string.Join("; ", failures)));
            Assert.True(failures.Count == 0, string.Join("\n", failures));
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(kp);
            GgmlBasicOps.InvalidateHostBuffer(vp);
            Marshal.FreeHGlobal(kp);
            Marshal.FreeHGlobal(vp);
        }

        // StandardDecoderModel's bucket windows: a step at start..start+rows-1 attends cells [First(start), End(start + rows)).
        int End(int length) => Math.Min(Capacity, (length + Bucket - 1) / Bucket * Bucket);
        int First(int start) => band > 0 && start > band ? (start - band) / Bucket * Bucket : 0;

        // Rows [start, start + rows) of one sequence: queries [headDim, heads, rows] over cache cells [first, end), causal (and
        // banded); a window of several rows carries its rows' views (AttentionRowViews: the bucket and the band).
        float[] Attend(float[] q, int rows, int start, int first, int end)
        {
            int keys = end - first;
            var mask = new Half[keys * rows];
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < keys; c++)
                {
                    int cell = first + c, p = start + r;
                    mask[r * keys + c] = cell <= p && (band == 0 || cell > p - band) ? (Half)0f : Half.NegativeInfinity;
                }
            var output = new float[headDim * heads * rows];
            using var graph = new GgmlGraph(64, replayable: true);
            graph.MarkRowSteps();
            int Input(int type, long bytes, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, nint.Zero, bytes);
            int qi = Input(GgmlType.F32, q.LongLength * sizeof(float), headDim, heads, rows, 1);
            int ki = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F16, new long[] { headDim, Capacity, kvHeads, 1 }, kp, cacheValues * sizeof(ushort));
            int vi = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F16, new long[] { headDim, Capacity, kvHeads, 1 }, vp, cacheValues * sizeof(ushort));
            int mi = Input(GgmlType.F16, mask.LongLength * sizeof(ushort), keys, rows, 1, 1);
            int qp = graph.Op(GgmlGraphOp.Permute, stackalloc[] { qi }, stackalloc long[] { 0, 2, 1, 3 });
            int kw = graph.Op(GgmlGraphOp.KvWindow, stackalloc[] { ki },
                stackalloc long[] { headDim, Capacity, kvHeads, first, keys, GgmlType.F16, rows, heads / kvHeads });
            int vw = graph.Op(GgmlGraphOp.KvWindow, stackalloc[] { vi },
                stackalloc long[] { headDim, Capacity, kvHeads, first, keys, GgmlType.F16, rows, heads / kvHeads });
            int fa = rows > 1
                ? graph.Op(GgmlGraphOp.FlashAttnExt, stackalloc[] { qp, kw, vw, mi }, stackalloc long[] { 10, 0, 0, 0, Bucket, band }, stackalloc[] { scale })
                : graph.Op(GgmlGraphOp.FlashAttnExt, stackalloc[] { qp, kw, vw, mi }, stackalloc long[] { 10 }, stackalloc[] { scale });
            fixed (float* qd = q, od = output)
            fixed (Half* md = mask)
            {
                graph.Output(fa, (nint)od, output.LongLength * sizeof(float));
                Assert.True(graph.Run(new[] { qi, mi }, new nint[] { (nint)qd, (nint)md },
                    new[] { q.LongLength * sizeof(float), mask.LongLength * sizeof(ushort) }),
                    GgmlBasicOps.LastNativeError());
            }
            return output;
        }
    }

    /// <summary>A window's lightning-indexer scores (the QSA selection's: each query head's ReLU(q.k) summed by its weight, plus
    /// the visibility mask) are each row's scores alone, bit for bit, for 2 to 16 query rows: with 2 heads (the explicit
    /// products ggml-cuda runs for head counts its kernel has none for) and 4 (its kernel). The explicit products had taken
    /// ggml-cuda's mat-vec for a row's 2 heads, TF32 MMF for up to 16 query rows and cuBLAS with split K past them, and a
    /// verify window's near tie had then picked another block (RTX 4090, synthetic Qwen4Exp with QSA).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(4)]
    public unsafe void IndexerScoreRowsAreTheirOneRowScores(int heads)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        const int dim = 128, keys = 512;
        var rng = new Random(4400 + heads);
        Half[] k = Activations(rng, dim * keys).Select(v => (Half)v).ToArray();
        var failures = new List<string>();
        foreach (int n in new[] { 2, 4, 8, 9, 16 })
        {
            float[] q = Activations(rng, dim * heads * n);
            float[] w = Activations(rng, heads * n);
            var mask = new Half[keys * n];
            for (int r = 0; r < n; r++)
                for (int c = 0; c < keys; c++)
                    mask[r * keys + c] = c < keys - n + r + 1 ? (Half)0f : Half.NegativeInfinity;
            float[] wide = Scores(q, w, mask, n);
            int differ = 0;
            for (int r = 0; r < n; r++)
            {
                float[] row = Scores(q.AsSpan(r * dim * heads, dim * heads).ToArray(), w.AsSpan(r * heads, heads).ToArray(),
                    mask.AsSpan(r * keys, keys).ToArray(), 1);
                if (!wide.AsSpan(r * keys, keys).SequenceEqual(row)) differ++;
            }
            if (differ > 0) failures.Add($"{heads} heads, {n} rows: {differ} rows apart");
        }
        _output.WriteLine($"{heads} heads: " + (failures.Count == 0 ? "every row its one-row scores" : string.Join("; ", failures)));
        Assert.True(failures.Count == 0, string.Join("\n", failures));

        float[] Scores(float[] q, float[] w, Half[] mask, int rows)
        {
            var output = new float[keys * rows];
            using var graph = new GgmlGraph(64, replayable: true);
            graph.MarkRowSteps();
            int Input(int type, long bytes, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, nint.Zero, bytes);
            int qi = Input(GgmlType.F32, q.LongLength * sizeof(float), dim, heads, rows, 1);
            int ki = Input(GgmlType.F16, k.LongLength * sizeof(ushort), dim, 1, keys, 1);
            int wi = Input(GgmlType.F32, w.LongLength * sizeof(float), heads, rows, 1, 1);
            int mi = Input(GgmlType.F16, mask.LongLength * sizeof(ushort), keys, rows, 1, 1);
            int li = graph.Op(GgmlGraphOp.LightningIndexer, stackalloc[] { qi, ki, wi, mi }, ReadOnlySpan<long>.Empty, ReadOnlySpan<float>.Empty);
            fixed (float* qd = q, wd = w, od = output)
            fixed (Half* kd = k, md = mask)
            {
                graph.Output(li, (nint)od, output.LongLength * sizeof(float));
                Assert.True(graph.Run(new[] { qi, ki, wi, mi }, new nint[] { (nint)qd, (nint)kd, (nint)wd, (nint)md },
                    new[] { q.LongLength * sizeof(float), k.LongLength * sizeof(ushort), w.LongLength * sizeof(float), mask.LongLength * sizeof(ushort) }),
                    GgmlBasicOps.LastNativeError());
            }
            return output;
        }
    }

    /// <summary>A window's top-k selections over wide rows (a QSA selection's blocks past 1,024: TensorSharp's top-k for
    /// several rows) pick each row's own selection alone, ties included (scores from a few values, as ReLU'd scores tie at
    /// zero): the same set of ids for 2 to 16 rows.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void TopKRowsAreTheirOneRowTopK()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        const int width = 2048, k = 64;
        var rng = new Random(6060);
        var failures = new List<string>();
        foreach (int n in new[] { 2, 4, 8, 9, 16 })
        {
            var x = new float[width * n];
            for (int i = 0; i < x.Length; i++) x[i] = rng.Next(4) == 0 ? 0.25f * rng.Next(6) : 0f;
            float[] wide = TopK(x, n);
            int differ = 0;
            for (int r = 0; r < n; r++)
            {
                float[] row = TopK(x.AsSpan(r * width, width).ToArray(), 1);
                if (!wide.AsSpan(r * k, k).ToArray().OrderBy(v => v).SequenceEqual(row.OrderBy(v => v))) differ++;
            }
            if (differ > 0) failures.Add($"{n} rows: {differ} rows pick other ids");
        }
        _output.WriteLine(failures.Count == 0 ? "every row its one-row selection" : string.Join("; ", failures));
        Assert.True(failures.Count == 0, string.Join("\n", failures));

        float[] TopK(float[] x, int rows)
        {
            var output = new float[k * rows];
            using var graph = new GgmlGraph(64, replayable: true);
            graph.MarkRowSteps();
            int xi = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, new long[] { width, rows, 1, 1 }, nint.Zero, x.LongLength * sizeof(float));
            int top = graph.Op(GgmlGraphOp.TopK, stackalloc[] { xi }, stackalloc long[] { k }, ReadOnlySpan<float>.Empty);
            fixed (float* xd = x, od = output)
            {
                graph.Output(top, (nint)od, output.LongLength * sizeof(float));
                Assert.True(graph.Run(new[] { xi }, new nint[] { (nint)xd }, new[] { x.LongLength * sizeof(float) }), GgmlBasicOps.LastNativeError());
            }
            return output;
        }
    }
}
