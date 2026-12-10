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
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="GraphProductPrecision.ExactRows"/> on the CUDA graph executor (CudaGraphExecutor.ExactRowsProduct): a float weight's
/// product over F32 columns where column j of a product of C columns is the product of column j alone, bit for bit, and every
/// value is the fixed order of the GGML backend's TSG_GRAPH_ROWS_PRODUCT (2,048-input parts, 32 fmaf lanes over input pairs, a
/// shuffle-down tree, the parts in order), at widths that take each launch (1, 2-4, 5-16 and more columns).
/// </summary>
public sealed class CudaExactRowsProductTests(ITestOutputHelper output)
{
    /// <summary>An F16 or BF16 weight as a family's float matrices are (resident on the device by its key).</summary>
    private sealed record Weight(int Format, IntPtr Data, long Ne0, long Ne1, long Bytes) : IGraphWeight
    {
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    public static IEnumerable<object[]> Cases()
    {
        yield return new object[] { GraphFormat.F32, 5120, 384, 37 };    // V4.1's router (three parts)
        yield return new object[] { GraphFormat.F32, 20480, 24, 9 };     // its hyper-connection mixes (ten parts)
        yield return new object[] { GraphFormat.F32, 20480, 24, 1 };     // a decode row (the parts in one launch)
        yield return new object[] { GraphFormat.F32, 5120, 384, 3 };     // a few decode rows
        yield return new object[] { GraphFormat.BF16, 5120, 512, 17 };   // the 1017's compressors
        yield return new object[] { GraphFormat.BF16, 1280, 4096, 5 };   // its indexer queries
        yield return new object[] { GraphFormat.F16, 130, 7, 4 };        // a part shorter than a lane's pair stride, odd sizes
        yield return new object[] { GraphFormat.F32, 4097, 3, 2 };       // a last part of one input
        yield return new object[] { GraphFormat.F32, 40000, 3, 2 };      // 17 to 32 parts: the two-launch form
        yield return new object[] { GraphFormat.F32, 70000, 2, 1 };      // more than 32 parts on a decode row
    }

    [CudaTheory]
    [MemberData(nameof(Cases))]
    public void ColumnsAreThemselvesAndTheFixedOrdersAtEveryWidth(int format, int k, int n, int columns)
    {
        var rng = new Random(k + 7 * n + 31 * columns + format);
        float[] w = Normal(rng, (long)k * n, 0.05).Select(v => AsFormat(v, format)).ToArray();
        float[] x = Normal(rng, (long)k * columns, 1);
        using var allocator = new CudaAllocator();
        using var executor = new CudaGraphExecutor(allocator);
        // An F32 weight as an input tensor (the router and mixes reach the executor as F32 tensors); F16 and BF16 as weights
        // the device holds (the compressors and indexer projections).
        Array wBytes = FormatBytes(w, format);
        GCHandle wPin = GCHandle.Alloc(wBytes, GCHandleType.Pinned);
        long weightBytes = Buffer.ByteLength(wBytes);
        float[] Product(int[] which)
        {
            var g = new GraphProgramBuilder(record: true);
            int wi = format == GraphFormat.F32
                ? g.Leaf(GraphLeafRole.Input, format, new long[] { k, n }, IntPtr.Zero, weightBytes)
                : g.Leaf(GraphLeafRole.Weight, format, new long[] { k, n }, wPin.AddrOfPinnedObject(), weightBytes,
                    handle: new Weight(format, wPin.AddrOfPinnedObject(), k, n, weightBytes));
            int xi = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { k, which.Length }, IntPtr.Zero, (long)k * which.Length * 4);
            g.Output(g.Op(GraphOp.MulMat, stackalloc[] { wi, xi }, stackalloc long[] { GraphProductPrecision.ExactRows }), (long)n * which.Length);
            var cols = new float[(long)k * which.Length];
            for (int j = 0; j < which.Length; j++) Array.Copy(x, (long)which[j] * k, cols, (long)j * k, k);
            using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: false, reorder: false));
            GCHandle cPin = GCHandle.Alloc(cols, GCHandleType.Pinned);
            try
            {
                bool ok = format == GraphFormat.F32
                    ? plan.Run(new[] { wi, xi }, new[] { wPin.AddrOfPinnedObject(), cPin.AddrOfPinnedObject() }, new[] { weightBytes, (long)cols.Length * 4 })
                    : plan.Run(new[] { xi }, new[] { cPin.AddrOfPinnedObject() }, new[] { (long)cols.Length * 4 });
                Assert.True(ok, plan.LastError);
            }
            finally
            {
                cPin.Free();
            }
            return (float[])plan.Outputs[0].Clone();
        }
        try
        {
            long before = executor.ExactRowsProducts;
            int[] all = Enumerable.Range(0, columns).ToArray();
            float[] together = Product(all);
            Assert.Equal(before + 1, executor.ExactRowsProducts);
            int checkedColumns = 0;
            foreach (int j in all.Where(j => j == 0 || j == columns - 1 || j % 5 == 2))
            {
                float[] alone = Product(new[] { j });
                for (int o = 0; o < n; o++)
                    Assert.True(BitConverter.SingleToInt32Bits(alone[o]) == BitConverter.SingleToInt32Bits(together[(long)j * n + o]),
                        $"[{k}, {n}] x {columns} columns ({format}): output {o} of column {j} is {together[(long)j * n + o]:R} beside the other columns, {alone[o]:R} alone");
                checkedColumns++;
            }
            for (int j = 0; j < columns; j++)
                for (int o = 0; o < n; o += Math.Max(1, n / 64))
                {
                    float want = RowsProductReference(w, k, o, x, j);
                    Assert.True(BitConverter.SingleToInt32Bits(want) == BitConverter.SingleToInt32Bits(together[(long)j * n + o]),
                        $"[{k}, {n}] x {columns} ({format}): output {o} of column {j} is {together[(long)j * n + o]:R}, the fixed order's {want:R}");
                }
            output.WriteLine($"cuda exact-rows [{k}, {n}] ({format}) x {columns}: {checkedColumns} columns equal alone, every value the fixed order's");
        }
        finally
        {
            if (format != GraphFormat.F32) CudaQuantizedOps.ReleaseQuantizedWeight(allocator, wPin.AddrOfPinnedObject());
            wPin.Free();
        }
    }

    private static float[] Normal(Random rng, long count, double sigma)
    {
        var v = new float[count];
        for (long i = 0; i < count; i++)
        {
            double u1 = 1 - rng.NextDouble(), u2 = rng.NextDouble();
            v[i] = (float)(sigma * Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        return v;
    }

    private static float AsFormat(float v, int format) => format switch
    {
        GraphFormat.F16 => (float)(Half)v,
        GraphFormat.BF16 => BitConverter.Int32BitsToSingle((int)((uint)(BitConverter.SingleToInt32Bits(v) + 0x7FFF + ((BitConverter.SingleToInt32Bits(v) >> 16) & 1)) & 0xFFFF0000u)),
        _ => v,
    };

    private static Array FormatBytes(float[] v, int format) => format switch
    {
        GraphFormat.F16 => v.Select(f => BitConverter.HalfToUInt16Bits((Half)f)).ToArray(),
        GraphFormat.BF16 => v.Select(f => (ushort)(BitConverter.SingleToUInt32Bits(f) >> 16)).ToArray(),
        _ => v,
    };

    /// <summary>TSG_GRAPH_ROWS_PRODUCT's order: parts of 2,048 inputs; in a part lane l of 32 sums its pairs k = 2l, 2l + 1, 2l + 64,
    /// ... with a fused multiply-add, the lanes by halving (16, 8, 4, 2, 1); the parts in order.</summary>
    private static float RowsProductReference(float[] w, int k, int o, float[] x, int c)
    {
        const int part = 2048;
        float total = 0;
        var lane = new float[32];
        for (int p = 0, parts = (k + part - 1) / part; p < parts; p++)
        {
            int begin = p * part, end = Math.Min(k, begin + part);
            for (int l = 0; l < 32; l++)
            {
                float acc = 0;
                for (int i = begin + 2 * l; i < end; i += 64)
                {
                    acc = MathF.FusedMultiplyAdd(w[(long)o * k + i], x[(long)c * k + i], acc);
                    if (i + 1 < end) acc = MathF.FusedMultiplyAdd(w[(long)o * k + i + 1], x[(long)c * k + i + 1], acc);
                }
                lane[l] = acc;
            }
            for (int shift = 16; shift > 0; shift /= 2)
                for (int l = 0; l < shift; l++) lane[l] += lane[l + shift];
            total = p == 0 ? lane[0] : total + lane[0];
        }
        return total;
    }
}
