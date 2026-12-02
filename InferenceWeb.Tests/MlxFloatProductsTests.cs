// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.MLX;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A program whose products keep their activations in F32 (<see cref="GraphProgram.FloatProducts"/>) on the MLX graph executor,
/// with rows past F16's range as a MiniMax-H3 denoiser step carries (its feed-forward rows reach about 1e5): a Q4_K, Q8_0 or F16
/// weight's product is finite and within MLX's F32 arithmetic of a double-precision reference, where the executor's own
/// products (the same program without the flag) round the activations to half and overflow.
/// </summary>
public sealed class MlxFloatProductsTests(ITestOutputHelper output)
{
    private const int Q4_K = 12;   // ggml_type

    private sealed record Weight(int Format, IntPtr Data, long Ne0, long Ne1, long Bytes) : IGraphWeight
    {
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    private static (byte[] Bytes, float[] Values) Q8_0(Random rng, int k, int outDim)
    {
        long blocks = (long)outDim * (k / 32);
        var raw = new byte[blocks * 34];
        var values = new float[outDim * k];
        for (long b = 0; b < blocks; b++)
        {
            System.Half d = (System.Half)(0.0005 + 0.002 * rng.NextDouble());
            BitConverter.TryWriteBytes(raw.AsSpan((int)(b * 34), 2), d);
            for (int j = 0; j < 32; j++)
            {
                sbyte q = (sbyte)rng.Next(-127, 128);
                raw[b * 34 + 2 + j] = (byte)q;
                values[b * 32 + j] = q * (float)d;
            }
        }
        return (raw, values);
    }

    private static (byte[] Bytes, float[] Values) F16(Random rng, int k, int outDim)
    {
        var raw = new byte[(long)outDim * k * 2];
        var values = new float[outDim * k];
        for (int i = 0; i < values.Length; i++)
        {
            System.Half h = (System.Half)(0.1 * (rng.NextDouble() * 2 - 1));
            BitConverter.TryWriteBytes(raw.AsSpan(i * 2, 2), h);
            values[i] = (float)h;
        }
        return (raw, values);
    }

    [MlxTheory]
    [InlineData(Q4_K, 64)]
    [InlineData(GraphFormat.Q8_0, 64)]
    [InlineData(GraphFormat.F16, 64)]
    public void AFloatProductProgramKeepsRowsPastHalfRange(int format, int rows)
    {
        const int k = 256, outDim = 96;
        const long f = sizeof(float);
        var rng = new Random(format * 1000 + rows);
        var (raw, values) = format switch
        {
            Q4_K => GraphDitServedRegionTests.Q4K(rng, k, outDim),
            GraphFormat.Q8_0 => Q8_0(rng, k, outDim),
            _ => F16(rng, k, outDim),
        };
        // Rows of a few thousand with one outlier a row past F16's 65504, as the denoiser's feed-forward rows.
        var x = new float[rows * k];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(2000 * (rng.NextDouble() * 2 - 1));
        for (int r = 0; r < rows; r++) x[r * k + rng.Next(k)] = 1.2e5f * (rng.Next(2) * 2 - 1);
        var reference = new double[rows * outDim];
        double scale = 0;
        for (int r = 0; r < rows; r++)
            for (int o = 0; o < outDim; o++)
            {
                double s = 0;
                for (int i = 0; i < k; i++) s += (double)values[o * k + i] * x[r * k + i];
                reference[r * outDim + o] = s;
                scale = Math.Max(scale, Math.Abs(s));
            }

        using var allocator = new MlxAllocator();
        IntPtr host = Marshal.AllocHGlobal(raw.Length);
        GCHandle hx = GCHandle.Alloc(x, GCHandleType.Pinned);
        var error = new double[2];
        var finite = new bool[2];
        try
        {
            Marshal.Copy(raw, 0, host, raw.Length);
            var weight = new Weight(format, host, k, outDim, raw.Length);
            for (int floatProducts = 0; floatProducts < 2; floatProducts++)
            {
                var g = new GraphProgramBuilder(record: true) { FloatProducts = floatProducts == 1 };
                int input = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { k, rows }, IntPtr.Zero, rows * k * f);
                int w = g.Leaf(GraphLeafRole.Weight, format, new long[] { k, outDim }, host, raw.Length, handle: weight);
                g.Output(g.Op(GraphOp.MulMat, w, input), (long)rows * outDim);
                var executor = new MlxGraphExecutor(allocator);
                using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
                Assert.True(plan.Run(new[] { input }, new[] { hx.AddrOfPinnedObject() }, new[] { rows * k * f }), plan.LastError);
                float[] got = plan.Outputs[0];
                finite[floatProducts] = Array.TrueForAll(got, float.IsFinite);
                for (int i = 0; i < got.Length; i++)
                    error[floatProducts] = Math.Max(error[floatProducts], Math.Abs(got[i] - reference[i]) / scale);
            }
        }
        finally
        {
            hx.Free();
            MlxQuantizedOps.ReleaseQuantizedWeight(allocator, host);
            Marshal.FreeHGlobal(host);
        }
        output.WriteLine($"format {format}, {rows} rows: F32 products {(finite[1] ? "finite" : "NOT finite")}, largest error over the " +
                         $"largest value {error[1]:E2}; the executor's own products {(finite[0] ? $"finite, {error[0]:E2}" : "not finite")}");
        Assert.True(finite[1], $"format {format}: the F32 products are not finite");
        // Measured on an M5 Pro: 2.4e-7 (Q8_0) and 3.3e-7 (Q4_K) on the compressed F32 route, 9.7e-5 for the F16 weight on MLX's
        // F32 GEMM (which rounds its operands to TF32 there).
        Assert.True(error[1] <= 1e-3, $"format {format}: the F32 products are {error[1]:E3} from the reference");
        Assert.False(finite[0] && error[0] <= error[1], $"format {format}: the executor's half products held these rows as well");
    }
}
