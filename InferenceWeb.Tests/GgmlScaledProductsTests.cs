// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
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
/// Products of NVFP4 matrices on the pinned GGML backend. Since ggml 1.2.0 a matrix whose type needs a scale (NVFP4, F8_E4M3)
/// carries a weight-scale operand and ggml_mul_mat / ggml_mul_mat_id abort on it; TensorSharp applies its weights' scales
/// itself, so its products of these types are the block products alone (tsg_mul_mat / tsg_mul_mat_id,
/// TensorSharp.GGML.Native/ggml_ops_scaled_products.h). Each product here is the dequantized weights' product: a weight
/// scale applied, or a scale operand read from the stand-in the builders clear, would be off by the scale, not by rounding.
/// </summary>
public sealed class GgmlScaledProductsTests
{
    private const int Nvfp4 = 40, K = 256, M = 48, Experts = 4;
    private const int BlockValues = 64, BlockBytes = 36;   // four UE4M3 sub-block scales, then 32 bytes of E2M1 codes

    // ggml-cpu rounds a NVFP4 product's activations to Q8_0 (its vec_dot type), so its products sit 3.3e-3 to 5.1e-3 (relative
    // L2, measured on the M5 Pro with ggml 1.3.0) from the double-precision product of the dequantized weights; ggml-metal
    // keeps F32 activations (about 1e-7) and stages F16 operands past 16 rows (3.6e-4 at 40). A weight scale wrongly applied or
    // read moves a product by that scale: far outside the bound. ggml-cuda on Blackwell (CC 12) codes a prompt product's
    // activations as NVFP4 by default (W4A4, ggml_cuda_mmq_get_prec_src1): those products are compared with the product of
    // the activations as ggml-cuda codes them (Nvfp4ActivationQuantizer), the double-precision product of the plain
    // activations being 8.8e-2 away at 40 rows (RTX PRO 4000 Blackwell, ggml 1.3.0), the coding's own rounding.
    private const double Bound = 2e-2;

    private readonly ITestOutputHelper _output;

    public GgmlScaledProductsTests(ITestOutputHelper output) => _output = output;

    private sealed class HostBlocks : IDisposable
    {
        private readonly List<IntPtr> _blocks = new();

        public IntPtr Copy(byte[] bytes)
        {
            IntPtr p = Marshal.AllocHGlobal(bytes.Length);
            Marshal.Copy(bytes, 0, p, bytes.Length);
            _blocks.Add(p);
            return p;
        }

        public IntPtr Copy(float[] values)
        {
            var bytes = new byte[values.Length * sizeof(float)];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            return Copy(bytes);
        }

        public IntPtr Copy(int[] values)
        {
            var bytes = new byte[values.Length * sizeof(int)];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            return Copy(bytes);
        }

        public void Dispose()
        {
            foreach (IntPtr p in _blocks)
            {
                GgmlBasicOps.InvalidateHostBuffer(p);
                Marshal.FreeHGlobal(p);
            }
        }
    }

    /// <summary>Well-formed NVFP4 rows of width K: finite UE4M3 sub-block scales, random E2M1 codes.</summary>
    private static byte[] Nvfp4Rows(int rows, Random rng)
    {
        int blocks = rows * K / BlockValues;
        var b = new byte[blocks * BlockBytes];
        rng.NextBytes(b);
        for (int i = 0; i < blocks; i++)
            for (int s = 0; s < 4; s++) b[i * BlockBytes + s] = (byte)(0x30 + rng.Next(16));
        return b;
    }

    private static float[] Dequantize(byte[] w, int rows)
    {
        var f = new float[rows * K];
        ManagedQuantizedOps.DequantizeToFloat32(Nvfp4, w, 0, f, 0, f.Length);
        return f;
    }

    private static float[] Activations(int count, Random rng)
    {
        var x = new float[count];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    private static double Dot(float[] w, int row, float[] x, int column)
    {
        double s = 0;
        for (int k = 0; k < K; k++) s += (double)w[row * K + k] * x[column * K + k];
        return s;
    }

    private static double RelL2(float[] actual, double[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"element {i} is {actual[i]}");
            double d = actual[i] - expected[i];
            num += d * d;
            den += expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    private float[] Run(GraphProgramBuilder b)
    {
        GgmlBackendType backend = NetworkGraphTests.GgmlBackendOf(NetworkGraphTests.PinnedGgmlLane);
        using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(b.ToProgram(replayable: false, reorder: false));
        Assert.True(plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty), plan.LastError);
        return (float[])plan.Outputs[0].Clone();
    }

    /// <summary>Whether ggml-cuda codes the activations of an NVFP4 product of <paramref name="n"/> rows as NVFP4 (its W4A4
    /// route): on Blackwell (CC 12) past 16 rows, unless the program asks for q8 activations.</summary>
    private static bool W4A4Activations(int n, bool q8Activations)
    {
        if (q8Activations || n <= 16 || NetworkGraphTests.PinnedGgmlLane != NetworkGraphTests.Lane.GgmlCuda) return false;
        try { return TensorSharp.Cuda.CudaDevice.GetDevice(0).ComputeCapabilityMajor == 12; }
        catch (Exception) { return false; }
    }

    /// <summary>y [M, n] = w [K, M] · x [K, n]: one row (the matrix-vector kernels), a few rows and a prompt's worth, the last
    /// also with the program's request for q8 activations (GraphProgram.Q8Nvfp4Activations, --nvfp4-prompt-activations q8).</summary>
    [Theory]
    [InlineData(1, false)]
    [InlineData(3, false)]
    [InlineData(40, false)]
    [InlineData(40, true)]
    public void Nvfp4ProductIsTheBlockProduct(int n, bool q8Activations)
    {
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using var host = new HostBlocks();
        var rng = new Random(4040 + n);
        byte[] w = Nvfp4Rows(M, rng);
        float[] x = Activations(K * n, rng);

        var b = new GraphProgramBuilder(record: true);
        if (q8Activations) b.MarkQ8Nvfp4Activations();
        int wl = b.Leaf(GraphLeafRole.Weight, Nvfp4, stackalloc long[] { K, M }, host.Copy(w), w.Length);
        int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { K, n }, host.Copy(x), (long)x.Length * sizeof(float));
        b.Output(b.Op(GraphOp.MulMat, wl, xl), (long)M * n);
        float[] actual = Run(b);

        float[] wf = Dequantize(w, M);
        bool w4a4 = W4A4Activations(n, q8Activations);
        float[] coded = (float[])x.Clone();
        if (w4a4) Nvfp4ActivationQuantizer.RoundRows(coded, n, K);
        var expected = new double[M * n];
        var plain = new double[M * n];
        for (int j = 0; j < n; j++)
            for (int m = 0; m < M; m++)
            {
                expected[j * M + m] = Dot(wf, m, coded, j);
                plain[j * M + m] = Dot(wf, m, x, j);
            }
        double err = RelL2(actual, expected);
        _output.WriteLine($"{lane.Lane}: NVFP4 [{K}, {M}] x [{K}, {n}]{(q8Activations ? " (q8 activations)" : "")} relative L2 {err:E2}" +
            (w4a4 ? $" from the product of the NVFP4-coded activations, {RelL2(actual, plain):E2} from the plain activations'" : ""));
        Assert.True(err < Bound, $"relative L2 {err:E2} >= {Bound:E0}");
    }

    /// <summary>y [M, used, T] = experts [K, M, E] selected by ids [used, T] · x [K, 1, T] (every route reads its token's row).</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(6)]
    public void Nvfp4ExpertProductIsTheBlockProduct(int tokens)
    {
        const int used = 2;
        using var lane = new NetworkGraphTests.LaneContext(NetworkGraphTests.PinnedGgmlLane);
        using var host = new HostBlocks();
        var rng = new Random(5050 + tokens);
        byte[] w = Nvfp4Rows(M * Experts, rng);
        float[] x = Activations(K * tokens, rng);
        var ids = new int[used * tokens];
        for (int t = 0; t < tokens; t++)
        {
            ids[t * used] = (t + 1) % Experts;
            ids[t * used + 1] = (t + 3) % Experts;
        }

        var b = new GraphProgramBuilder(record: true);
        int wl = b.Leaf(GraphLeafRole.Weight, Nvfp4, stackalloc long[] { K, M, Experts }, host.Copy(w), w.Length);
        int xl = b.Leaf(GraphLeafRole.Weight, GraphFormat.F32, stackalloc long[] { K, 1, tokens }, host.Copy(x),
            (long)x.Length * sizeof(float));
        int il = b.Leaf(GraphLeafRole.Weight, GraphFormat.I32, stackalloc long[] { used, tokens }, host.Copy(ids),
            (long)ids.Length * sizeof(int));
        b.Output(b.Op(GraphOp.MulMatId, [wl, xl, il]), (long)M * used * tokens);
        float[] actual = Run(b);

        float[] wf = Dequantize(w, M * Experts);
        var expected = new double[M * used * tokens];
        for (int t = 0; t < tokens; t++)
            for (int r = 0; r < used; r++)
                for (int m = 0; m < M; m++)
                    expected[(t * used + r) * M + m] = Dot(wf, ids[t * used + r] * M + m, x, t);
        double err = RelL2(actual, expected);
        _output.WriteLine($"{lane.Lane}: NVFP4 experts [{K}, {M}, {Experts}] x {tokens} tokens relative L2 {err:E2}");
        Assert.True(err < Bound, $"relative L2 {err:E2} >= {Bound:E0}");
    }
}
