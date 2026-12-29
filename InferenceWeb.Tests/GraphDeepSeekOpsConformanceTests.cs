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
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// DeepSeek V4/V4.1's IR ops on every executor (docs/design/deepseek-unified.md stage S1): <see cref="GraphOp.HcComb"/>,
/// <see cref="GraphOp.HcPre"/>, <see cref="GraphOp.HcPost"/>, <see cref="GraphOp.QuantRound"/>, <see cref="GraphOp.PoolMax1d"/>,
/// <see cref="GraphOp.Argsort"/> / <see cref="GraphOp.TopK"/> and <see cref="GraphOp.RopeExt"/> at negated positions (the
/// legacy's ggml_rope_ext_back on the attention output). Every executor is held to one reference: double precision for the
/// hyper-connections (1e-6 of the result's largest magnitude), <see cref="QuantRounding"/> bit for bit for the rounding (itself
/// held to an enumeration of the formats' values), exact block maxima, a stable sort for the picks. The pinned GGML backend's
/// run in the cpu-pinned process is ggml-cpu itself, so every executor matches ggml-cpu through the reference. Shapes cover the
/// released models (hc 4, n_embd 4096 and 5120, 512-wide keys, 128-wide indexer heads, a 64-dim rotary tail, 2,049 candidate
/// blocks of 8) and odd ones (hc 2 and 3, rows that are no whole number of blocks).
/// </summary>
public sealed class GraphDeepSeekOpsConformanceTests(ITestOutputHelper output)
{
    // ------------------------------------------------------------------ executors

    private static GgmlGraphExecutor Ggml()
    {
        GgmlBackendType backend = TestGates.PinnedGgmlBackendType;
        GgmlBasicOps.EnsureBackendAvailable(backend);
        return GgmlGraphExecutor.For(backend);
    }

    private static string GgmlName => "ggml_" + TestGates.PinnedGgmlBackendType.ToString().ToLowerInvariant();

    /// <summary>The managed backend's executor (the `cpu` backend's graph executor).</summary>
    private static IGraphExecutor Managed() => new ManagedGraphExecutor(new CpuAllocator(BlasEnum.DotNet));

    private static IGraphExecutor Mlx() => new TensorSharp.MLX.MlxGraphExecutor(new TensorSharp.MLX.MlxAllocator());

    private static IGraphExecutor Cuda() => new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator());

    /// <summary>Runs <paramref name="check"/> on a fresh MLX executor; with <paramref name="device"/> the ops ran on its kernels (no
    /// host reference), else on the host references.</summary>
    private static void OnMlx(Action<IGraphExecutor> check, bool device)
    {
        var executor = new TensorSharp.MLX.MlxGraphExecutor(new TensorSharp.MLX.MlxAllocator());
        check(executor);
        Assert.True(device == executor.DeepSeekDeviceOps > 0, $"mlx: {executor.DeepSeekDeviceOps} ops on the device, expected {(device ? "some" : "none")}");
    }

    /// <summary>As <see cref="OnMlx"/> on the CUDA graph executor.</summary>
    private static void OnCuda(Action<IGraphExecutor> check, bool device)
    {
        using var executor = new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator());
        check(executor);
        Assert.True(device == executor.DeepSeekDeviceOps > 0, $"cuda: {executor.DeepSeekDeviceOps} ops on the device, expected {(device ? "some" : "none")}");
    }

    private static IGraphExecutor ByName(string name) => name switch
    {
        "managed" => Managed(),
        "ggml" => Ggml(),
        "mlx" => Mlx(),
        "cuda" => Cuda(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    /// <summary>Runs <paramref name="g"/>'s program on <paramref name="executor"/> with the inputs (float[] or int[] each) and
    /// returns its outputs (an I32 result read back as F32 values, exact below 2^24).</summary>
    private static float[][] Run(IGraphExecutor executor, GraphProgramBuilder g, params (int Leaf, Array Data)[] inputs)
    {
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
        var pins = new GCHandle[inputs.Length];
        try
        {
            var leaves = new int[inputs.Length];
            var ptrs = new IntPtr[inputs.Length];
            var bytes = new long[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                pins[i] = GCHandle.Alloc(inputs[i].Data, GCHandleType.Pinned);
                leaves[i] = inputs[i].Leaf;
                ptrs[i] = pins[i].AddrOfPinnedObject();
                bytes[i] = (long)Buffer.ByteLength(inputs[i].Data);
            }
            Assert.True(plan.Run(leaves, ptrs, bytes), plan.LastError);
            return plan.Outputs.Select(o => (float[])o.Clone()).ToArray();
        }
        finally
        {
            foreach (GCHandle pin in pins)
                if (pin.IsAllocated) pin.Free();
        }
    }

    private static int Input(GraphProgramBuilder g, int format, params long[] ne)
    {
        long count = ne.Aggregate(1L, (a, b) => a * b);
        return g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, count * 4);
    }

    private static float[] Normal(Random rng, long count, double sigma = 1)
    {
        var v = new float[count];
        for (long i = 0; i < count; i++)
        {
            double u1 = 1 - rng.NextDouble(), u2 = rng.NextDouble();
            v[i] = (float)(sigma * Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        return v;
    }

    /// <summary>Largest |got - want| over the largest |want|: the hyper-connections' 1e-6 bound.</summary>
    private static double RelMax(float[] got, double[] want)
    {
        Assert.Equal(want.Length, got.Length);
        double scale = want.Max(Math.Abs), worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = Math.Abs(got[i] - want[i]);
            if (double.IsNaN(got[i]) || double.IsNaN(d)) return double.PositiveInfinity;
            worst = Math.Max(worst, d);
        }
        return scale == 0 ? worst : worst / scale;
    }

    // ------------------------------------------------------------------ padding

    /// <summary><see cref="GraphOp.Pad"/>: zeros after an extent, along axes that the tensor has only one element on too (a node [1, heads, 1, 1], the gated
    /// delta product's decays, is a 2-dimensional tensor to the managed executor).</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void Pad(string executor) => CheckPad(executor);

    [MlxFact]
    public void Pad_Mlx() => CheckPad("mlx");

    [CudaFact]
    public void Pad_Cuda() => CheckPad("cuda");

    /// <summary>relu(limit tanh(x / limit))^2, the activation of Mistral 5's experts, of rows far past the limit: the bound itself. A tanh made of
    /// exponentials is infinity over infinity there (Metal's fast one from 44 on). The bounds leave room for CUDA's tanhf under fast math
    /// (5e-6 of its value at half the limit).</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void BoundedSquare_OfLargeRowsIsTheBound(string executor) => CheckBoundedSquare(executor);

    [MlxFact]
    public void BoundedSquare_OfLargeRowsIsTheBound_Mlx() => CheckBoundedSquare("mlx");

    [CudaFact]
    public void BoundedSquare_OfLargeRowsIsTheBound_Cuda() => CheckBoundedSquare("cuda");

    private static void CheckBoundedSquare(string executor)
    {
        const float limit = 16;
        float[] sizes = [0, 1e-20f, 1e-6f, 1e-3f, 0.1f, 1, 3, 8, 15, 16, 40, 88, 100, 400, 700, 704, 710, 1000, 1420, 1500, 5000, 1e5f, 1e10f, 1e30f, 3e38f];
        float[] x = [.. sizes, .. sizes.Select(v => -v)];
        var g = new GraphProgramBuilder(record: true);
        int row = Input(g, GraphFormat.F32, x.Length);
        int bounded = g.Op(GraphOp.Scale, [g.Op(GraphOp.Tanh, g.Op(GraphOp.Scale, [row], default, [1 / limit]))], default, [limit]);
        int above = g.Op(GraphOp.Relu, bounded);
        g.Output(bounded, x.Length);
        g.Output(g.Op(GraphOp.Mul, above, above), x.Length);
        float[][] made = Run(ByName(executor), g, (row, x));
        for (int i = 0; i < x.Length; i++)
        {
            double value = limit * Math.Tanh((double)x[i] / limit), square = Math.Pow(Math.Max(0, value), 2);
            Assert.True(Math.Abs(made[0][i] - value) <= 1e-5 * (1 + Math.Abs(value)), $"{executor}: limit tanh({x[i]} / limit) = {made[0][i]}, expected {value}");
            Assert.True(Math.Abs(made[1][i] - square) <= 3e-5 * (1 + square), $"{executor}: its square at {x[i]} = {made[1][i]}, expected {square}");
        }
    }

    private static void CheckPad(string executor)
    {
        (long[] Ne, long[] Pad)[] cases = [([3, 2, 2, 2], [2, 1, 1, 2]), ([1, 4, 1, 1], [0, 0, 2, 0]), ([5, 1, 1, 1], [0, 2, 0, 3]), ([4, 3, 1, 1], [0, 0, 0, 0]), ([2, 3, 4, 1], [0, 0, 0, 1])];
        foreach ((long[] ne, long[] pad) in cases)
        {
            var g = new GraphProgramBuilder(record: true);
            int x = Input(g, GraphFormat.F32, ne);
            long[] wide = ne.Zip(pad, (n, p) => n + p).ToArray();
            g.Output(g.Op(GraphOp.Scale, [g.Op(GraphOp.Pad, [x], pad)], default, [2f]), wide.Aggregate(1L, (a, b) => a * b));
            float[] values = Enumerable.Range(1, (int)ne.Aggregate(1L, (a, b) => a * b)).Select(i => (float)i).ToArray();
            float[] made = Run(ByName(executor), g, (x, values))[0];
            for (int i = 0; i < made.Length; i++)
            {
                long rest = i, at = 0, stride = 1;
                bool inside = true;
                for (int d = 0; d < 4; d++)
                {
                    long c = rest % wide[d];
                    rest /= wide[d];
                    inside &= c < ne[d];
                    at += c * stride;
                    stride *= ne[d];
                }
                Assert.True(made[i] == (inside ? 2 * values[at] : 0), $"{executor} [{string.Join(", ", ne)}] + [{string.Join(", ", pad)}]: element {i} is {made[i]}");
            }
        }
    }

    // ------------------------------------------------------------------ hyper-connections

    /// <summary>ggml_dsv4_hc_comb in double: [hc (dst), hc (src), n], index dst + hc src + hc^2 t.</summary>
    private static double[] HcCombReference(float[] mixes, float[] scale, float[] baseW, int hc, int n, int iters, float eps)
    {
        int width = (2 + hc) * hc, hh = hc * hc;
        var result = new double[n * hh];
        var c = new double[hh];
        for (int t = 0; t < n; t++)
        {
            for (int s = 0; s < hc; s++)
            {
                double max = double.NegativeInfinity;
                for (int d = 0; d < hc; d++)
                {
                    int i = d + hc * s;
                    c[i] = (double)mixes[t * width + 2 * hc + i] * scale[2] + baseW[2 * hc + i];
                    max = Math.Max(max, c[i]);
                }
                double sum = 0;
                for (int d = 0; d < hc; d++) sum += c[d + hc * s] = Math.Exp(c[d + hc * s] - max);
                for (int d = 0; d < hc; d++) c[d + hc * s] = c[d + hc * s] / sum + eps;
            }
            void Rows()
            {
                for (int d = 0; d < hc; d++)
                {
                    double sum = eps;
                    for (int s = 0; s < hc; s++) sum += c[d + hc * s];
                    for (int s = 0; s < hc; s++) c[d + hc * s] /= sum;
                }
            }
            Rows();
            for (int it = 1; it < iters; it++)
            {
                for (int s = 0; s < hc; s++)
                {
                    double sum = eps;
                    for (int d = 0; d < hc; d++) sum += c[d + hc * s];
                    for (int d = 0; d < hc; d++) c[d + hc * s] /= sum;
                }
                Rows();
            }
            Array.Copy(c, 0, result, t * hh, hh);
        }
        return result;
    }

    public static IEnumerable<object[]> HcCombCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
        {
            yield return new object[] { ex, 4, 1, 20 };     // decode, the released Sinkhorn count
            yield return new object[] { ex, 4, 300, 20 };   // a prompt chunk
            yield return new object[] { ex, 4, 7, 1 };      // the column normalization only
            yield return new object[] { ex, 3, 5, 20 };     // odd stream counts: ggml's op takes 4 only
            yield return new object[] { ex, 2, 9, 3 };
        }
    }

    private void CheckHcComb(IGraphExecutor executor, string name, int hc, int n, int iters)
    {
        const float eps = 1e-6f;
        int width = (2 + hc) * hc;
        var rng = new Random(hc * 1000 + n + iters);
        float[] mixes = Normal(rng, (long)width * n, 2);
        float[] scale = { 0.7f, 1.3f, (float)(rng.NextDouble() * 2 + 0.5) };
        float[] baseW = Normal(rng, width, 0.5);
        var g = new GraphProgramBuilder(record: true);
        int m = Input(g, GraphFormat.F32, width, n), s = Input(g, GraphFormat.F32, 3), b = Input(g, GraphFormat.F32, width);
        g.Output(g.EmitHcComb(m, s, b, iters, eps), (long)hc * hc * n);
        float[] got = Run(executor, g, (m, mixes), (s, scale), (b, baseW))[0];
        double err = RelMax(got, HcCombReference(mixes, scale, baseW, hc, n, iters, eps));
        output.WriteLine($"{name} HcComb hc {hc} n {n} iters {iters}: max err / max = {err:E2}");
        Assert.True(err <= 1e-6, $"{name} HcComb hc {hc} n {n} iters {iters}: {err:E2} of the largest value");
    }

    [Theory]
    [MemberData(nameof(HcCombCases))]
    public void HcComb_MatchesDoubleReference(string executor, int hc, int n, int iters)
        => CheckHcComb(ByName(executor), executor == "ggml" ? GgmlName : executor, hc, n, iters);

    [MlxTheory]
    [InlineData(4, 1, 20)]
    [InlineData(4, 300, 20)]
    [InlineData(3, 5, 20)]
    public void HcComb_Mlx(int hc, int n, int iters) => OnMlx(ex => CheckHcComb(ex, "mlx", hc, n, iters), device: true);

    [CudaTheory]
    [InlineData(4, 1, 20)]
    [InlineData(4, 300, 20)]
    [InlineData(3, 5, 20)]
    public void HcComb_Cuda(int hc, int n, int iters) => OnCuda(ex => CheckHcComb(ex, "cuda", hc, n, iters), device: hc == 4);

    public static IEnumerable<object[]> HcStreamCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
        {
            yield return new object[] { ex, 4096, 4, 1 };   // V4 decode
            yield return new object[] { ex, 5120, 4, 3 };   // V4.1
            yield return new object[] { ex, 37, 3, 5 };     // odd
            yield return new object[] { ex, 64, 2, 2 };
        }
    }

    private void CheckHcPre(IGraphExecutor executor, string name, int e, int hc, int n)
    {
        var rng = new Random(e + hc * 7 + n);
        float[] x = Normal(rng, (long)e * hc * n), w = Normal(rng, (long)hc * n, 0.5);
        var g = new GraphProgramBuilder(record: true);
        int xi = Input(g, GraphFormat.F32, e, hc, n), wi = Input(g, GraphFormat.F32, hc, n);
        g.Output(g.EmitHcPre(xi, wi), (long)e * n);
        float[] got = Run(executor, g, (xi, x), (wi, w))[0];
        var want = new double[(long)e * n];
        for (int t = 0; t < n; t++)
            for (int i = 0; i < e; i++)
            {
                double sum = 0;
                for (int h = 0; h < hc; h++) sum += (double)x[((long)t * hc + h) * e + i] * w[t * hc + h];
                want[(long)t * e + i] = sum;
            }
        double err = RelMax(got, want);
        output.WriteLine($"{name} HcPre e {e} hc {hc} n {n}: {err:E2}");
        Assert.True(err <= 1e-6, $"{name} HcPre e {e} hc {hc} n {n}: {err:E2} of the largest value");
    }

    private void CheckHcPost(IGraphExecutor executor, string name, int e, int hc, int n, bool withComb)
    {
        var rng = new Random(e * 3 + hc + n + (withComb ? 1 : 0));
        float[] x = Normal(rng, (long)e * n), r = Normal(rng, (long)e * hc * n), p = Normal(rng, (long)hc * n, 0.7);
        float[] c = Normal(rng, (long)hc * hc * n, 0.3);
        var g = new GraphProgramBuilder(record: true);
        int xi = Input(g, GraphFormat.F32, e, n), ri = Input(g, GraphFormat.F32, e, hc, n), pi = Input(g, GraphFormat.F32, hc, n);
        int ci = withComb ? Input(g, GraphFormat.F32, hc, hc, n) : -1;
        g.Output(g.EmitHcPost(xi, ri, pi, ci), (long)e * hc * n);
        var inputs = new List<(int, Array)> { (xi, x), (ri, r), (pi, p) };
        if (withComb) inputs.Add((ci, c));
        float[] got = Run(executor, g, inputs.ToArray())[0];
        var want = new double[(long)e * hc * n];
        for (int t = 0; t < n; t++)
            for (int d = 0; d < hc; d++)
                for (int i = 0; i < e; i++)
                {
                    double sum = (double)x[(long)t * e + i] * p[t * hc + d];
                    if (withComb)
                        for (int s = 0; s < hc; s++) sum += (double)r[((long)t * hc + s) * e + i] * c[t * hc * hc + d + hc * s];
                    else
                        sum += r[((long)t * hc + d) * e + i];
                    want[((long)t * hc + d) * e + i] = sum;
                }
        double err = RelMax(got, want);
        output.WriteLine($"{name} HcPost e {e} hc {hc} n {n} comb {withComb}: {err:E2}");
        Assert.True(err <= 1e-6, $"{name} HcPost e {e} hc {hc} n {n} comb {withComb}: {err:E2} of the largest value");
    }

    [Theory]
    [MemberData(nameof(HcStreamCases))]
    public void HcPreAndPost_MatchDoubleReference(string executor, int e, int hc, int n)
    {
        string name = executor == "ggml" ? GgmlName : executor;
        CheckHcPre(ByName(executor), name, e, hc, n);
        CheckHcPost(ByName(executor), name, e, hc, n, withComb: true);
        CheckHcPost(ByName(executor), name, e, hc, n, withComb: false);
    }

    [MlxTheory]
    [InlineData(4096, 4, 1)]
    [InlineData(5120, 4, 3)]
    [InlineData(37, 3, 5)]
    public void HcPreAndPost_Mlx(int e, int hc, int n) => OnMlx(ex =>
    {
        CheckHcPre(ex, "mlx", e, hc, n);
        CheckHcPost(ex, "mlx", e, hc, n, withComb: true);
        CheckHcPost(ex, "mlx", e, hc, n, withComb: false);
    }, device: true);

    [CudaTheory]
    [InlineData(4096, 4, 1)]
    [InlineData(5120, 4, 3)]
    [InlineData(37, 3, 5)]
    public void HcPreAndPost_Cuda(int e, int hc, int n) => OnCuda(ex =>
    {
        CheckHcPre(ex, "cuda", e, hc, n);
        CheckHcPost(ex, "cuda", e, hc, n, withComb: true);
        CheckHcPost(ex, "cuda", e, hc, n, withComb: false);
    }, device: hc == 4);

    // ------------------------------------------------------------------ QuantRound

    /// <summary>The formats' values enumerated from their fields: E4M3 (finite, to 448) and E2M1 magnitudes.</summary>
    private static readonly float[] Fp8Values = Enumerable.Range(0, 127)
        .Select(code => code >> 3 == 0 ? (code & 7) / 512f : MathF.ScaleB(1 + (code & 7) / 8f, (code >> 3) - 7)).ToArray();
    private static readonly float[] Fp4Values = { 0, .5f, 1, 1.5f, 2, 3, 4, 6 };

    /// <summary>The nearest of <paramref name="values"/> to |x|, a tie to the even code, with x's sign.</summary>
    private static float Nearest(float x, float[] values)
    {
        float m = MathF.Abs(x);
        int best = 0;
        float distance = float.PositiveInfinity;
        for (int code = 0; code < values.Length; code++)
        {
            float d = MathF.Abs(values[code] - m);
            if (d < distance || (d == distance && (code & 1) == 0)) { best = code; distance = d; }
        }
        return MathF.CopySign(values[best], x);
    }

    /// <summary>Rows of `width` values: Gaussian at several scales, every FP8/FP4 midpoint and its float neighbours times a
    /// block's scale, a zero block, saturating values, tiny and huge magnitudes.</summary>
    private static float[] QuantVectors(int width, int rows, int seed)
    {
        var rng = new Random(seed);
        var v = new float[(long)width * rows];
        double[] sigmas = { 1, 1e-3, 40, 1e4, 3e-8 };
        for (int r = 0; r < rows; r++)
        {
            double sigma = sigmas[r % sigmas.Length];
            float[] row = Normal(rng, width, sigma);
            Array.Copy(row, 0, v, (long)r * width, width);
        }
        // Midpoints between the formats' values, scaled by a power of two (the E8M0 scales), and their neighbours: put one
        // row's worth where a block's maximum is 448 or 6 times the scale, so the scale makes them exact midpoints.
        var mids = new List<float>();
        foreach (float[] set in new[] { Fp8Values, Fp4Values })
            for (int i = 1; i < set.Length; i++)
            {
                float mid = (set[i - 1] + set[i]) / 2;
                mids.Add(MathF.BitDecrement(mid)); mids.Add(mid); mids.Add(MathF.BitIncrement(mid));
            }
        int at = 0;
        for (int r = 1; r < rows && at < mids.Count; r += 2)
        {
            long o = (long)r * width;
            for (int i = 0; i < width && at < mids.Count; i++)
            {
                if (i % 16 == 0) { v[o + i] = i % 32 == 0 ? 448f : 6f; continue; }   // the block's maximum fixes its scale
                v[o + i] = (i % 3 == 0 ? -1 : 1) * mids[at++];
            }
        }
        if (rows > 2) Array.Clear(v, 2 * width, Math.Min(32, width));                  // a zero block
        v[0] = 1e6f; v[Math.Min(5, v.Length - 1)] = -1e6f;                            // saturation at 448 times the scale
        return v;
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void QuantRounding_IsTheFormatsNearestValue(int mode)
    {
        // The host reference against an enumeration of the formats (the native dsv41_quant_test's check, in C#).
        int block = QuantRounding.Block(mode);
        float[] v = QuantVectors(64, 17, 471 + mode);
        float[] got = (float[])v.Clone();
        QuantRounding.Round(got, mode);
        float[] values = mode == 0 ? Fp8Values : Fp4Values;
        for (int first = 0; first < v.Length; first += block)
        {
            float amax = 0;
            for (int i = 0; i < block; i++) amax = Math.Max(amax, Math.Abs(QuantRounding.Bf16(v[first + i])));
            float scale = mode == 0 ? MathF.Pow(2, MathF.Ceiling(MathF.Log2(Math.Max(amax, 1e-4f) / 448)))
                : mode == 1 ? MathF.Pow(2, MathF.Ceiling(MathF.Log2(Math.Max(amax, 6 * MathF.ScaleB(1, -126)) / 6)))
                : Nearest(Math.Max(amax, 6 * MathF.ScaleB(1, -9)) / 6, Fp8Values);
            for (int i = 0; i < block; i++)
            {
                float want = QuantRounding.Bf16(Nearest(QuantRounding.Bf16(v[first + i]) / scale, values) * scale);
                Assert.True(BitConverter.SingleToInt32Bits(want) == BitConverter.SingleToInt32Bits(got[first + i]),
                    $"mode {mode} value {first + i} ({v[first + i]:R}): {got[first + i]:R} against {want:R}");
            }
        }
        Assert.Equal(448f, QuantRounding.E4M3(1000f));
        Assert.Equal(1f, QuantRounding.Bf16(1.00390625f));
        Assert.Equal(1.015625f, QuantRounding.Bf16(1.01171875f));
        Assert.Equal(MathF.ScaleB(1, -22), QuantRounding.Scale(0, 0));
        Assert.Equal(MathF.ScaleB(1, -126), QuantRounding.Scale(0, 1));
        Assert.Equal(MathF.ScaleB(1, -9), QuantRounding.Scale(0, 2));
    }

    public static IEnumerable<object[]> QuantCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (int mode in new[] { 0, 1, 2 })
            {
                yield return new object[] { ex, mode, 512, 9 };   // raw / compressed K rows
                yield return new object[] { ex, mode, 128, 6 };   // indexer heads
                yield return new object[] { ex, mode, 32, 1 };    // one row
            }
    }

    private void CheckQuantRound(IGraphExecutor executor, string name, int mode, int width, int rows)
    {
        float[] x = QuantVectors(width, rows, 1000 * mode + width + rows);
        float[] want = (float[])x.Clone();
        QuantRounding.Round(want, mode);
        var g = new GraphProgramBuilder(record: true);
        int xi = Input(g, GraphFormat.F32, width, rows);
        g.Output(g.EmitQuantRound(xi, mode), x.LongLength);
        float[] got = Run(executor, g, (xi, x))[0];
        int differ = 0, first = -1;
        for (int i = 0; i < want.Length; i++)
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]))
            {
                differ++;
                if (first < 0) first = i;
            }
        output.WriteLine($"{name} QuantRound mode {mode} [{width}, {rows}]: {differ} of {want.Length} values differ");
        Assert.True(differ == 0, $"{name} QuantRound mode {mode} [{width}, {rows}]: {differ} values differ; the first, {first} "
            + $"({(first >= 0 ? x[first] : 0):R}): {(first >= 0 ? got[first] : 0):R} against {(first >= 0 ? want[first] : 0):R}");
    }

    [Theory]
    [MemberData(nameof(QuantCases))]
    public void QuantRound_IsBitExact(string executor, int mode, int width, int rows)
        => CheckQuantRound(ByName(executor), executor == "ggml" ? GgmlName : executor, mode, width, rows);

    [MlxTheory]
    [InlineData(0, 512, 9)]
    [InlineData(1, 128, 6)]
    [InlineData(2, 512, 9)]
    [InlineData(2, 32, 1)]
    public void QuantRound_Mlx(int mode, int width, int rows) => OnMlx(ex => CheckQuantRound(ex, "mlx", mode, width, rows), device: true);

    [CudaTheory]
    [InlineData(0, 512, 9)]
    [InlineData(1, 128, 6)]
    [InlineData(2, 512, 9)]
    [InlineData(2, 32, 1)]
    [InlineData(2, 16, 3)]    // NVFP4 groups two a warp, the last warp part empty
    [InlineData(0, 96, 3)]    // a last block of 128 lanes part empty
    public void QuantRound_Cuda(int mode, int width, int rows) => OnCuda(ex => CheckQuantRound(ex, "cuda", mode, width, rows), device: true);

    // ------------------------------------------------------------------ exact-rows products

    /// <summary>The weight's value as its format holds it (F32; F16 and BF16 rounded to nearest even).</summary>
    private static float AsFormat(float v, int format) => format switch
    {
        GraphFormat.F16 => (float)(System.Half)v,
        GraphFormat.BF16 => BitConverter.Int32BitsToSingle((int)((uint)(BitConverter.SingleToInt32Bits(v) + 0x7FFF + ((BitConverter.SingleToInt32Bits(v) >> 16) & 1)) & 0xFFFF0000u)),
        _ => v,
    };

    private static Array FormatBytes(float[] v, int format) => format switch
    {
        GraphFormat.F16 => v.Select(f => BitConverter.HalfToUInt16Bits((System.Half)f)).ToArray(),
        GraphFormat.BF16 => v.Select(f => (ushort)(BitConverter.SingleToUInt32Bits(f) >> 16)).ToArray(),
        _ => v,
    };

    /// <summary>TSG_GRAPH_ROWS_PRODUCT's order (ggml_ops_dsv4_fused.h): parts of 2,048 inputs; in a part lane l of 32 sums its
    /// pairs k = 2l, 2l + 1, 2l + 64, ... with a fused multiply-add, the lanes by halving (16, 8, 4, 2, 1); the parts in order.</summary>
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

    public static IEnumerable<object[]> RowsCases()
    {
        yield return new object[] { GraphFormat.F32, 5120, 384, 37 };    // V4.1's router (three parts)
        yield return new object[] { GraphFormat.F32, 20480, 24, 9 };     // V4.1's hyper-connection mixes (ten parts)
        yield return new object[] { GraphFormat.F32, 16384, 24, 33 };    // V4's
        yield return new object[] { GraphFormat.BF16, 5120, 512, 17 };   // the 1017's compressors
        yield return new object[] { GraphFormat.BF16, 1280, 4096, 5 };   // its indexer queries
        yield return new object[] { GraphFormat.F16, 130, 7, 4 };        // a part shorter than a lane's pair stride, odd sizes
        yield return new object[] { GraphFormat.F32, 4097, 3, 2 };       // a last part of one input
    }

    /// <summary>
    /// <see cref="GraphProductPrecision.ExactRows"/>: a float weight's product over F32 columns where each column's value does not
    /// depend on the columns beside it. On every GGML backend column j of a product of C columns is the product of column j alone,
    /// bit for bit; on ggml_cuda (TensorSharp's kernel) every value is the fixed order's (<see cref="RowsProductReference"/>), at
    /// widths that take each of its launches (1, 2-4, 5-16 and more columns).
    /// </summary>
    [Theory]
    [MemberData(nameof(RowsCases))]
    public void ExactRowsProduct_ColumnsAreThemselvesAtEveryWidth(int format, int k, int n, int columns)
    {
        IGraphExecutor ggml = Ggml();
        var rng = new Random(k + 7 * n + 31 * columns + format);
        float[] w = Normal(rng, (long)k * n, 0.05).Select(v => AsFormat(v, format)).ToArray();
        float[] x = Normal(rng, (long)k * columns, 1);
        float[] Product(int[] which)
        {
            var g = new GraphProgramBuilder(record: true);
            int wi = g.Leaf(GraphLeafRole.Input, format, new long[] { k, n }, IntPtr.Zero, (long)k * n * (format == GraphFormat.F32 ? 4 : 2));
            int xi = Input(g, GraphFormat.F32, k, which.Length);
            g.Output(g.Op(GraphOp.MulMat, stackalloc[] { wi, xi }, stackalloc long[] { GraphProductPrecision.ExactRows }), (long)n * which.Length);
            var cols = new float[(long)k * which.Length];
            for (int j = 0; j < which.Length; j++) Array.Copy(x, (long)which[j] * k, cols, (long)j * k, k);
            return Run(ggml, g, (wi, FormatBytes(w, format)), (xi, cols))[0];
        }
        int[] all = Enumerable.Range(0, columns).ToArray();
        float[] together = Product(all);
        bool cuda = TestGates.PinnedGgmlBackendType == GgmlBackendType.Cuda;
        int checkedColumns = 0;
        foreach (int j in all.Where(j => j == 0 || j == columns - 1 || j % 5 == 2))
        {
            float[] alone = Product(new[] { j });
            for (int o = 0; o < n; o++)
                Assert.True(BitConverter.SingleToInt32Bits(alone[o]) == BitConverter.SingleToInt32Bits(together[(long)j * n + o]),
                    $"{GgmlName} [{k}, {n}] x {columns} columns ({format}): output {o} of column {j} is {together[(long)j * n + o]:R} beside the other columns, {alone[o]:R} alone");
            checkedColumns++;
        }
        if (cuda)
            for (int j = 0; j < columns; j++)
                for (int o = 0; o < n; o += Math.Max(1, n / 64))
                {
                    float want = RowsProductReference(w, k, o, x, j);
                    Assert.True(BitConverter.SingleToInt32Bits(want) == BitConverter.SingleToInt32Bits(together[(long)j * n + o]),
                        $"{GgmlName} [{k}, {n}] x {columns} ({format}): output {o} of column {j} is {together[(long)j * n + o]:R}, the fixed order's {want:R}");
                }
        output.WriteLine($"{GgmlName} exact-rows [{k}, {n}] ({format}) x {columns}: {checkedColumns} columns equal alone{(cuda ? ", every value the fixed order's" : "")}");
    }

    // ------------------------------------------------------------------ BF16 rounding (Cast to BF16 and back)

    /// <summary>Values that cross BF16 rounding's edges: ties to even (the lowest kept bit 0 and 1), just past a tie, the
    /// subnormals, the largest finite values (rounding to infinity), infinities, signed zeros, and noise.</summary>
    private static float[] Bf16Vectors(int count, int seed)
    {
        var rng = new Random(seed);
        var v = new float[count];
        uint[] edges =
        {
            0x3F808000u, 0x3F818000u, 0x3F808001u, 0x3F817FFFu, 0x00008000u, 0x00018000u, 0x00000001u, 0x7F7F8000u,
            0x7F7FFFFFu, 0xFF7F8000u, 0x7F800000u, 0xFF800000u, 0x80000000u, 0x00000000u, 0xBF808000u, 0xC0018000u,
        };
        for (int i = 0; i < count; i++)
        {
            // Every third value an exact tie (the 16 dropped bits 0x8000) of a finite, normal value.
            uint tie = ((uint)rng.Next() << 1 & 0xFFFF0000u) | 0x8000u;
            uint exponent = tie & 0x7F800000u;
            if (exponent == 0x7F800000u || exponent == 0) tie ^= 0x40000000u;
            v[i] = i < edges.Length ? BitConverter.UInt32BitsToSingle(edges[i])
                : i % 3 == 0 ? BitConverter.UInt32BitsToSingle(tie)
                : (float)((rng.NextDouble() - 0.5) * Math.Pow(2, rng.Next(-30, 30)));
        }
        return v;
    }

    /// <summary>BF16 rounding as an executor answers it: <see cref="QuantRounding.Bf16"/>, with F32 subnormals flushed to a signed
    /// zero first on ggml-metal (Metal's conversions flush them, as the legacy encoder's casts did there).</summary>
    private static float ExpectBf16(float x, bool flushSubnormals)
        => flushSubnormals && (BitConverter.SingleToUInt32Bits(x) & 0x7F800000u) == 0 ? MathF.CopySign(0f, x) : QuantRounding.Bf16(x);

    /// <summary>A Cast to BF16 and back to F32 (<see cref="NetworkBuilder.RoundBf16"/>: the activation rounding of a BF16
    /// network) answers <see cref="QuantRounding.Bf16"/> bit for bit (NaN-free inputs: ggml's conversion quiets a NaN its own way;
    /// ggml-metal flushes F32 subnormals, <see cref="ExpectBf16"/>).</summary>
    private void CheckRoundBf16(IGraphExecutor executor, string name, int width, int rows)
    {
        float[] x = Bf16Vectors(width * rows, width + 7 * rows);
        bool flush = name == "ggml_metal";
        float[] want = x.Select(v => ExpectBf16(v, flush)).ToArray();
        var g = new GraphProgramBuilder(record: true);
        int xi = Input(g, GraphFormat.F32, width, rows);
        int bf = g.Op(GraphOp.Cast, stackalloc[] { xi }, stackalloc long[] { GraphFormat.BF16 });
        g.Output(g.Op(GraphOp.Cast, stackalloc[] { bf }, stackalloc long[] { GraphFormat.F32 }), x.LongLength);
        float[] got = Run(executor, g, (xi, x))[0];
        int differ = Enumerable.Range(0, want.Length).Count(i => BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]));
        int first = Array.FindIndex(Enumerable.Range(0, want.Length).ToArray(), i => BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]));
        output.WriteLine($"{name} BF16 rounding [{width}, {rows}]: {differ} of {want.Length} values differ");
        Assert.True(differ == 0, $"{name} BF16 rounding [{width}, {rows}]: {differ} values differ; the first, {first} " +
            $"({(first >= 0 ? BitConverter.SingleToUInt32Bits(x[first]) : 0):X8}): {(first >= 0 ? BitConverter.SingleToUInt32Bits(got[first]) : 0):X8} " +
            $"against {(first >= 0 ? BitConverter.SingleToUInt32Bits(want[first]) : 0):X8}");
    }

    [Theory]
    [InlineData("managed", 1024, 3)]
    [InlineData("ggml", 1024, 3)]
    [InlineData("managed", 48, 1)]
    [InlineData("ggml", 48, 1)]
    public void RoundBf16_IsBitExact(string executor, int width, int rows)
        => CheckRoundBf16(ByName(executor), executor == "ggml" ? GgmlName : executor, width, rows);

    [MlxTheory]
    [InlineData(1024, 3)]
    public void RoundBf16_Mlx(int width, int rows) => CheckRoundBf16(Mlx(), "mlx", width, rows);

    [CudaTheory]
    [InlineData(1024, 3)]
    public void RoundBf16_Cuda(int width, int rows)
    {
        using var executor = new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator());
        CheckRoundBf16(executor, "cuda", width, rows);
    }

    // ------------------------------------------------------------------ PoolMax1d

    public static IEnumerable<object[]> PoolCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
        {
            yield return new object[] { ex, 2049 * 8 - 3, 3, 8, true };   // V4.1's candidate blocks: 2,049, the last short
            yield return new object[] { ex, 1000, 2, 128, false };
            yield return new object[] { ex, 7, 4, 3, true };
            yield return new object[] { ex, 64, 1, 64, true };
        }
    }

    private void CheckPoolMax(IGraphExecutor executor, string name, int cols, int rows, int block, bool pinned)
    {
        var rng = new Random(cols + rows * 13 + block);
        float[] x = Normal(rng, (long)cols * rows, 3);
        int blocks = (cols + block - 1) / block;
        // Masked cells (a causal mask's -inf), a whole -inf block per row, NaN (passed over) in one row.
        for (int r = 0; r < rows; r++)
        {
            int visible = cols - r * Math.Max(1, cols / 7);
            for (int c = Math.Max(0, visible); c < cols; c++) x[(long)r * cols + c] = float.NegativeInfinity;
            if (blocks > 2)
                for (int c = block; c < Math.Min(cols, 2 * block); c++) x[(long)r * cols + c] = float.NegativeInfinity;
        }
        if (cols > 4) x[3] = float.NaN;
        int[] pins = Enumerable.Range(0, rows).Select(r => r switch { 0 => cols - 1, 1 => -1, 2 => cols + 5, _ => (r * 37) % cols }).ToArray();
        var want = new float[(long)blocks * rows];
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < blocks; b++)
            {
                float best = float.NegativeInfinity;
                for (int c = b * block; c < Math.Min(cols, (b + 1) * block); c++)
                    if (x[(long)r * cols + c] > best) best = x[(long)r * cols + c];
                want[(long)r * blocks + b] = pinned && pins[r] >= 0 && b == pins[r] / block ? float.PositiveInfinity : best;
            }
        var g = new GraphProgramBuilder(record: true);
        int xi = Input(g, GraphFormat.F32, cols, rows);
        int pi = pinned ? Input(g, GraphFormat.I32, rows) : -1;
        g.Output(g.EmitPoolMax1d(xi, block, pi), want.LongLength);
        float[] got = pinned ? Run(executor, g, (xi, x), (pi, pins))[0] : Run(executor, g, (xi, x))[0];
        for (int i = 0; i < want.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(want[i]) == BitConverter.SingleToInt32Bits(got[i]),
                $"{name} PoolMax1d [{cols}, {rows}] block {block} pins {pinned}: row {i / blocks} block {i % blocks}: {got[i]:R} against {want[i]:R}");
        output.WriteLine($"{name} PoolMax1d [{cols}, {rows}] block {block} pins {pinned}: exact");
    }

    [Theory]
    [MemberData(nameof(PoolCases))]
    public void PoolMax1d_IsExact(string executor, int cols, int rows, int block, bool pinned)
        => CheckPoolMax(ByName(executor), executor == "ggml" ? GgmlName : executor, cols, rows, block, pinned);

    [MlxTheory]
    [InlineData(2049 * 8 - 3, 3, 8, true)]
    [InlineData(1000, 2, 128, false)]
    [InlineData(7, 4, 3, true)]
    public void PoolMax1d_Mlx(int cols, int rows, int block, bool pinned) => OnMlx(ex => CheckPoolMax(ex, "mlx", cols, rows, block, pinned), device: true);

    [CudaTheory]
    [InlineData(2049 * 8 - 3, 3, 8, true)]
    [InlineData(1000, 2, 128, false)]
    [InlineData(7, 4, 3, true)]
    public void PoolMax1d_Cuda(int cols, int rows, int block, bool pinned) => OnCuda(ex => CheckPoolMax(ex, "cuda", cols, rows, block, pinned), device: true);

    // ------------------------------------------------------------------ Argsort / TopK

    /// <summary>A stable order: by value (float.CompareTo: NaN lowest), a tie to the lower column.</summary>
    private static int[] StableOrder(float[] v, int row, int cols, bool descending)
    {
        int[] order = Enumerable.Range(0, cols).ToArray();
        Array.Sort(order, (a, b) =>
        {
            int cmp = v[(long)row * cols + a].CompareTo(v[(long)row * cols + b]);
            if (descending) cmp = -cmp;
            return cmp != 0 ? cmp : a.CompareTo(b);
        });
        return order;
    }

    // Without ties the values of a row are all different (drawn one by one, two of a quarter of a million are often the same).
    private static float[] SortRows(int cols, int rows, bool ties, int seed)
    {
        var rng = new Random(seed);
        var x = new float[(long)cols * rows];
        if (!ties)
        {
            for (int r = 0; r < rows; r++)
            {
                int[] rank = Enumerable.Range(0, cols).ToArray();
                rng.Shuffle(rank);
                for (int c = 0; c < cols; c++) x[(long)r * cols + c] = (float)((rank[c] + 0.5) * 8 / cols - 4);
            }
            return x;
        }
        for (long i = 0; i < x.Length; i++)
        {
            float v = MathF.Round((float)(rng.NextDouble() * 8 - 4) * 4) / 4;
            if (i % 9 == 0) v = float.NegativeInfinity;
            x[i] = v;
        }
        return x;
    }

    /// <summary>The picks of a sort: on a tensor executor (exact: ids equal the stable order's), on GGML (ties are its
    /// kernels' order: the picked values equal the stable order's values, and on tie-free rows the ids are equal).</summary>
    private void CheckPicks(string name, float[] x, int cols, int rows, int k, bool descending, float[] got, bool exactIds)
    {
        int tieRowsInOrder = 0;
        for (int r = 0; r < rows; r++)
        {
            int[] want = StableOrder(x, r, cols, descending).Take(k).ToArray();
            int[] picked = Enumerable.Range(0, k).Select(i => (int)got[(long)r * k + i]).ToArray();
            Assert.True(picked.All(c => c >= 0 && c < cols), $"{name}: row {r} picks a column outside the row");
            if (exactIds)
                Assert.True(want.SequenceEqual(picked), $"{name}: row {r}: [{string.Join(",", picked.Take(12))}...] against [{string.Join(",", want.Take(12))}...]");
            else
            {
                float[] wv = want.Select(c => x[(long)r * cols + c]).ToArray(), pv = picked.Select(c => x[(long)r * cols + c]).ToArray();
                Assert.True(wv.SequenceEqual(pv), $"{name}: row {r}'s picked values are not the order's");
                Assert.Equal(k, picked.Distinct().Count());
                if (want.SequenceEqual(picked)) tieRowsInOrder++;
            }
        }
        if (!exactIds) output.WriteLine($"{name}: {tieRowsInOrder} of {rows} rows with ties keep the lower column first");
    }

    public static IEnumerable<object[]> SortCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (bool ties in new[] { false, true })
            {
                yield return new object[] { ex, 384, 3, ties };   // a V4.1 router row
                yield return new object[] { ex, 2048, 2, ties };  // candidate blocks
                yield return new object[] { ex, 7, 5, ties };
            }
    }

    private void CheckArgsort(IGraphExecutor executor, string name, int cols, int rows, bool ties, bool exactTies)
    {
        float[] x = SortRows(cols, rows, ties, cols + rows);
        foreach (int order in new[] { 0, 1 })
        {
            var g = new GraphProgramBuilder(record: true);
            int xi = Input(g, GraphFormat.F32, cols, rows);
            int s = g.Op(GraphOp.Argsort, stackalloc[] { xi }, stackalloc long[] { order });
            g.Output(g.Op(GraphOp.Cont, s), (long)cols * rows);   // read back as F32 values
            float[] got = Run(executor, g, (xi, x))[0];
            CheckPicks($"{name} Argsort {(order == 0 ? "asc" : "desc")} [{cols}, {rows}] ties {ties}", x, cols, rows, cols, order != 0, got,
                exactIds: exactTies || !ties);
        }
        output.WriteLine($"{name} Argsort [{cols}, {rows}] ties {ties}: matches the stable order{(exactTies || !ties ? " id for id" : " value for value")}");
    }

    [Theory]
    [MemberData(nameof(SortCases))]
    public void Argsort_IsTheStableOrder(string executor, int cols, int rows, bool ties)
        => CheckArgsort(ByName(executor), executor == "ggml" ? GgmlName : executor, cols, rows, ties, exactTies: executor != "ggml");

    [MlxTheory]
    [InlineData(384, 3, true)]
    [InlineData(2048, 2, true)]
    [InlineData(7, 5, false)]
    public void Argsort_Mlx(int cols, int rows, bool ties) => CheckArgsort(Mlx(), "mlx", cols, rows, ties, exactTies: true);

    [CudaTheory]
    [InlineData(384, 3, true)]
    [InlineData(2048, 2, true)]
    [InlineData(4100, 2, true)]
    [InlineData(7, 5, false)]
    public void Argsort_Cuda(int cols, int rows, bool ties)
        => OnCuda(ex => CheckArgsort(ex, "cuda", cols, rows, ties, exactTies: true), device: cols <= TensorSharp.Cuda.CudaGraphKernels.TopKWideMaxPicks);

    public static IEnumerable<object[]> TopKCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (bool ties in new[] { false, true })
            {
                yield return new object[] { ex, 384, 6, 4, ties };     // a V4.1 router
                yield return new object[] { ex, 4100, 2048, 2, ties }; // the indexer's 2,048 picks
                yield return new object[] { ex, 2049, 512, 3, ties };  // candidate blocks
                yield return new object[] { ex, 5000, 512, 9, ties };  // a prompt chunk's selection rows (wide, several)
                yield return new object[] { ex, 202048, 16, 3, ties }; // a block draft's candidates of a vocabulary
                yield return new object[] { ex, 262144, 32, 7, ties };
                yield return new object[] { ex, 65539, 64, 2, ties };  // (parts of unequal lengths)
                yield return new object[] { ex, 700001, 3, 2, ties };
            }
    }

    private void CheckTopK(IGraphExecutor executor, string name, int cols, int k, int rows, bool ties, bool exactTies)
    {
        float[] x = SortRows(cols, rows, ties, cols * 3 + k);
        var g = new GraphProgramBuilder(record: true);
        int xi = Input(g, GraphFormat.F32, cols, rows);
        int t = g.Op(GraphOp.Cont, stackalloc[] { g.Op(GraphOp.TopK, stackalloc[] { xi }, stackalloc long[] { k }) });
        g.Output(t, (long)k * rows);   // read back as F32 values
        float[] got = Run(executor, g, (xi, x))[0];
        CheckPicks($"{name} TopK {k} of {cols} ties {ties}", x, cols, rows, k, descending: true, got, exactIds: exactTies || !ties);
        output.WriteLine($"{name} TopK {k} of [{cols}, {rows}] ties {ties}: matches the stable order");
    }

    [Theory]
    [MemberData(nameof(TopKCases))]
    public void TopK_IsTheStableOrdersHead(string executor, int cols, int k, int rows, bool ties)
        => CheckTopK(ByName(executor), executor == "ggml" ? GgmlName : executor, cols, k, rows, ties,
            // ggml_cuda's wide rows, more than one, take TensorSharp's top-k (TSG_GRAPH_TOP_K), and ggml_metal's for few picks: the
            // stable order, id for id.
            exactTies: executor != "ggml" || (TestGates.PinnedGgmlBackendType == GgmlBackendType.Cuda && cols > 1024 && rows > 1)
                || (TestGates.PinnedGgmlBackendType == GgmlBackendType.Metal && cols > 1024 && k <= 32));

    [MlxTheory]
    [InlineData(384, 6, 4, true)]
    [InlineData(4100, 2048, 2, true)]
    public void TopK_Mlx(int cols, int k, int rows, bool ties) => CheckTopK(Mlx(), "mlx", cols, k, rows, ties, exactTies: true);

    [CudaTheory]
    [InlineData(384, 6, 4, true)]
    [InlineData(4100, 2048, 2, true)]
    [InlineData(2049, 512, 3, true)]
    // A decode row's selection (one row, k = 512) past each width a sort could switch paths at (1,024, 2,048, 4,096) and at
    // the 1017's ratio-1 widths of a 4,608-token window (2,816: where its NLL drift began; 4,608).
    [InlineData(1024, 512, 1, true)]
    [InlineData(2048, 512, 1, true)]
    [InlineData(2049, 512, 1, true)]
    [InlineData(2816, 512, 1, true)]
    [InlineData(2816, 512, 1, false)]
    [InlineData(4100, 512, 1, true)]
    [InlineData(4608, 512, 1, true)]
    [InlineData(4608, 512, 1, false)]
    public void TopK_Cuda(int cols, int k, int rows, bool ties) => CheckTopK(Cuda(), "cuda", cols, k, rows, ties, exactTies: true);

    // ------------------------------------------------------------------ TopKMask over TopK's own picks

    /// <summary>
    /// A selection's mask over TopK's picks as they come (on GGML a strided view: the descending argsort's first columns) and
    /// copied contiguous, against the managed executor's, over several rows (a prompt chunk's): the mask's value at each picked
    /// block's cells and the rows' extra cells, -inf elsewhere. ggml-vulkan declines the mask over strided picks; it ran on the
    /// CPU across the backend boundary, where the rows after the first kept other cells (the GGML lowering now copies the
    /// picks on the device that sorted them). Every executor equals the managed one bit for bit.
    /// </summary>
    [Theory]
    [InlineData("managed", false)]
    [InlineData("managed", true)]
    [InlineData("ggml", false)]
    [InlineData("ggml", true)]
    public void TopKMask_OverTopKPicks_MatchesManagedOnEveryRow(string executor, bool contiguousPicks)
    {
        const int pools = 40, ratio = 4, k = 8, rows = 6, extras = 3, nkv = pools * ratio;
        var rng = new Random(4073);
        var score = new float[pools * rows];
        for (int i = 0; i < score.Length; i++) score[i] = (float)rng.NextDouble() * 4 - 2;
        score[3] = score[pools + 7] = float.NegativeInfinity;   // blocks a row's score drops
        var cells = new int[ratio * pools];
        for (int b = 0; b < pools; b++)
            for (int c = 0; c < ratio; c++) cells[b * ratio + c] = b % 9 == 4 && c == 3 ? -1 : b * ratio + c;
        var extra = new int[extras * rows];
        for (int r = 0; r < rows; r++) { extra[r * extras] = r; extra[r * extras + 1] = nkv - 1 - r; extra[r * extras + 2] = r % 2 == 0 ? nkv : -1; }
        var mask = new float[nkv * rows];
        for (int i = 0; i < mask.Length; i++) mask[i] = (rng.Next(33) - 16) / 8f;   // F16-exact values

        float[] RunOn(IGraphExecutor ex, bool cont)
        {
            var g = new GraphProgramBuilder(record: true);
            int m = Input(g, GraphFormat.F32, nkv, rows), s = Input(g, GraphFormat.F32, pools, rows);
            int c = Input(g, GraphFormat.I32, ratio, pools), e = Input(g, GraphFormat.I32, extras, rows);
            int picks = g.Op(GraphOp.TopK, stackalloc[] { s }, stackalloc long[] { k });
            if (cont) picks = g.Op(GraphOp.Cont, stackalloc[] { picks });
            int m16 = g.Op(GraphOp.Cast, stackalloc[] { m }, stackalloc long[] { GraphFormat.F16 });
            int selected = g.Op(GraphOp.TopKMask, stackalloc[] { m16, picks, s, c, e }, stackalloc long[] { 1, 1, 1 });
            g.Output(g.Op(GraphOp.Cast, stackalloc[] { selected }, stackalloc long[] { GraphFormat.F32 }), (long)nkv * rows);
            return Run(ex, g, (m, mask), (s, score), (c, cells), (e, extra))[0];
        }

        float[] want = RunOn(Managed(), cont: true);
        float[] got = RunOn(ByName(executor), contiguousPicks);
        string name = executor == "ggml" ? GgmlName : executor;
        Assert.Contains(want, v => float.IsFinite(v));
        for (int r = 0; r < rows; r++)
        {
            int kept = 0;
            for (int j = 0; j < nkv; j++)
            {
                int i = r * nkv + j;
                kept += float.IsFinite(want[i]) ? 1 : 0;
                Assert.True(BitConverter.SingleToInt32Bits(want[i]) == BitConverter.SingleToInt32Bits(got[i]),
                    $"{name} TopKMask ({(contiguousPicks ? "contiguous" : "strided")} picks) row {r} cell {j}: {got[i]} against {want[i]}");
            }
            Assert.True(kept > 0, $"row {r} keeps no cell");
        }
        output.WriteLine($"{name} TopKMask over {(contiguousPicks ? "contiguous" : "strided")} picks, {rows} rows: equal to managed");
    }

    // ------------------------------------------------------------------ ggml_cuda's wide top-k (TSG_GRAPH_TOP_K) against ggml's argsort

    public static IEnumerable<object[]> WideTopKCases()
    {
        yield return new object[] { "distinct", 5000, 512, 9 };
        yield return new object[] { "ties", 5000, 512, 9 };            // a few levels: exact ties at the k-th value
        yield return new object[] { "nan-inf", 3000, 256, 5 };         // NaN, +inf and -inf entries; a row all -inf
        yield return new object[] { "k-equals-columns", 1500, 1500, 3 };
        yield return new object[] { "k-one", 2000, 1, 4 };
    }

    /// <summary>
    /// DeepSeek V4.1's routing chain closing a ggml_cuda program that asks for the backend's fusions (GraphProgram.BackendFusions):
    /// sqrt-softplus scores, the selection bias, the top 6 of 384, the picked scores normalized and scaled, in llama.cpp's node
    /// order (the order the family's route-weights effect gives) and nothing after it. ggml-cuda's top-k MoE fusion keeps the
    /// chain's inputs until the node after the chain, here past the graph's end: a V4.1 32K prompt on ggml_cuda failed there
    /// ("a dependency on a node outside the graph"). The program runs, and its weights are the routing's (double reference), on
    /// every GGML backend.
    /// </summary>
    [Fact]
    public void RoutingChainClosingABackendFusionsProgramRuns()
    {
        const int experts = 384, k = 6, rows = 37;
        const float scale = 2.5f;
        IGraphExecutor ggml = Ggml();
        var rng = new Random(384);
        float[] logits = Normal(rng, (long)experts * rows, 2), bias = Normal(rng, experts, 0.05);
        var g = new GraphProgramBuilder(record: true);
        g.MarkBackendFusions();
        int li = Input(g, GraphFormat.F32, experts, rows), bi = Input(g, GraphFormat.F32, experts);
        int probs = g.Op(GraphOp.Sqrt, stackalloc[] { g.Op(GraphOp.Softplus, stackalloc[] { li }) });
        int selected = g.Op(GraphOp.TopK, stackalloc[] { g.Op(GraphOp.Add, stackalloc[] { probs, bi }) }, stackalloc long[] { k });
        int weights = g.Op(GraphOp.GetRows, stackalloc[] { g.Op(GraphOp.Reshape, stackalloc[] { probs }, stackalloc long[] { 1, experts, rows }), selected });
        int picked = g.Op(GraphOp.Reshape, stackalloc[] { weights }, stackalloc long[] { k, rows });
        int sum = g.Op(GraphOp.Clamp, stackalloc[] { g.Op(GraphOp.SumRows, stackalloc[] { picked }) }, default,
            stackalloc[] { 6.103515625e-5f, float.PositiveInfinity });
        weights = g.Op(GraphOp.Scale, stackalloc[] { g.Op(GraphOp.Reshape, stackalloc[] { g.Op(GraphOp.Div, stackalloc[] { picked, sum }) },
            stackalloc long[] { 1, k, rows }) }, default, stackalloc[] { scale });
        g.Output(weights, (long)k * rows);
        float[] got = Run(ggml, g, (li, logits), (bi, bias))[0];
        double worst = 0;
        for (int r = 0; r < rows; r++)
        {
            var p = new double[experts];
            for (int e = 0; e < experts; e++)
            {
                double x = logits[(long)r * experts + e];
                p[e] = Math.Sqrt(x > 20 ? x : Math.Log(1 + Math.Exp(x)));
            }
            int[] picks = Enumerable.Range(0, experts).OrderByDescending(e => p[e] + bias[e]).Take(k).ToArray();
            double total = Math.Max(picks.Sum(e => p[e]), 6.103515625e-5);
            for (int j = 0; j < k; j++)
                worst = Math.Max(worst, Math.Abs(got[(long)r * k + j] - scale * p[picks[j]] / total) / (scale * p[picks[j]] / total));
        }
        output.WriteLine($"{GgmlName} routing chain closing a backend-fusions program: worst relative error {worst:E2}");
        Assert.True(worst < 1e-5, $"{GgmlName}: the routing chain's weights are off the reference by {worst:E2}");
    }

    /// <summary>
    /// ggml_cuda's TopK over wide rows (more than 1,024 columns, more than one row: TensorSharp's TSG_GRAPH_TOP_K) against
    /// ggml's own argsort of the same rows (CUB's segmented sort there): the same columns, in the same order, wherever the
    /// values decide it (NaN first and -inf last as ggml's float keys order them, k up to every column, one pick); at exact
    /// ties the same values, the kernel taking the lower column first (stable), and how often ggml's sort did too is printed.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [MemberData(nameof(WideTopKCases))]
    public void WideTopKOnGgmlCudaIsGgmlsArgsortHead(string mode, int cols, int k, int rows)
    {
        IGraphExecutor ggml = Ggml();
        var rng = new Random(cols + 13 * k + rows);
        var x = new float[(long)cols * rows];
        for (long i = 0; i < x.Length; i++)
            x[i] = mode == "ties" ? rng.Next(0, 40) * 0.25f : (float)(rng.NextDouble() * 8 - 4);
        if (mode == "nan-inf")
        {
            for (int r = 0; r < rows - 1; r++)
            {
                x[(long)r * cols + rng.Next(cols)] = float.NaN;
                x[(long)r * cols + rng.Next(cols)] = float.PositiveInfinity;
                for (int j = 0; j < cols / 3; j++) x[(long)r * cols + rng.Next(cols)] = float.NegativeInfinity;
            }
            for (int c = 0; c < cols; c++) x[(long)(rows - 1) * cols + c] = float.NegativeInfinity;
        }
        float[] Program(bool topK)
        {
            var g = new GraphProgramBuilder(record: true);
            int xi = Input(g, GraphFormat.F32, cols, rows);
            int node = topK ? g.Op(GraphOp.TopK, stackalloc[] { xi }, stackalloc long[] { k })
                            : g.Op(GraphOp.Argsort, stackalloc[] { xi }, stackalloc long[] { 1 });
            g.Output(g.Op(GraphOp.Cont, stackalloc[] { node }), (long)(topK ? k : cols) * rows);
            return Run(ggml, g, (xi, x))[0];
        }
        float[] picks = Program(topK: true), sorted = Program(topK: false);
        int tieRows = 0, tieRowsAsGgml = 0;
        for (int r = 0; r < rows; r++)
        {
            int[] mine = Enumerable.Range(0, k).Select(i => (int)picks[(long)r * k + i]).ToArray();
            int[] theirs = Enumerable.Range(0, k).Select(i => (int)sorted[(long)r * cols + i]).ToArray();
            Assert.Equal(k, mine.Distinct().Count());
            float[] mv = mine.Select(c => x[(long)r * cols + c]).ToArray(), tv = theirs.Select(c => x[(long)r * cols + c]).ToArray();
            Assert.True(mv.Zip(tv).All(p => BitConverter.SingleToInt32Bits(p.First) == BitConverter.SingleToInt32Bits(p.Second)),
                $"{GgmlName} {mode} row {r}: the picked values are not ggml's argsort head's");
            var row = Enumerable.Range(0, cols).Select(c => x[(long)r * cols + c]).ToArray();
            bool tied = row.GroupBy(v => BitConverter.SingleToInt32Bits(v)).Any(gr => gr.Count() > 1);
            if (!tied) Assert.True(mine.SequenceEqual(theirs), $"{GgmlName} {mode} row {r}: other columns than ggml's argsort head");
            else
            {
                tieRows++;
                if (mine.SequenceEqual(theirs)) tieRowsAsGgml++;
                // The kernel's ties: the lower column first.
                for (int i = 1; i < k; i++)
                    if (BitConverter.SingleToInt32Bits(mv[i]) == BitConverter.SingleToInt32Bits(mv[i - 1]))
                        Assert.True(mine[i] > mine[i - 1], $"{GgmlName} {mode} row {r}: equal values not in column order at pick {i}");
            }
        }
        output.WriteLine($"{GgmlName} wide TopK {mode} [{cols}, {rows}] k {k}: values = ggml argsort head; {rows - tieRows} rows without ties id " +
            $"for id; {tieRowsAsGgml} of {tieRows} rows with ties in ggml's own order");
    }

    // ------------------------------------------------------------------ inverse RoPE

    /// <summary>The rotary parameter sets DeepSeek uses on its 64-dim tail: raw layers (base, no YaRN) and compressed layers
    /// (compress base + YaRN with the attention factor that cancels ggml's magnitude scaling).</summary>
    private static (float Base, float Scale, float Ext, float Attn, float Fast, float Slow, int Orig) RopeSet(bool yarn)
    {
        if (!yarn) return (10000f, 1f, 0f, 1f, 0f, 0f, 0);
        const float scale = 1f / 16;
        return (160000f, scale, 1f, 1f / (1f + 0.1f * MathF.Log(1f / scale)), 32f, 1f, 65536);
    }

    /// <summary>ggml's rotary of one head's tail in double (ggml-cpu's rope_yarn: theta = p base^(-2i/d), YaRN's ramp between the
    /// correction dims, mscale = attn (1 + 0.1 ln(1/s)) with YaRN), at sign -1 ggml_rope_ext_back's rotation.</summary>
    private static void RopeReference(double[] y, float[] x, long off, int d, int mode, int pos, float sign,
        (float Base, float Scale, float Ext, float Attn, float Fast, float Slow, int Orig) p)
    {
        double CorrDim(float rot) => d * Math.Log(p.Orig / (rot * 2 * Math.PI)) / (2 * Math.Log(p.Base));
        double low = Math.Max(0, Math.Floor(CorrDim(p.Fast))), high = Math.Min(d - 1, Math.Ceiling(CorrDim(p.Slow)));
        double mscale = p.Attn * (p.Ext != 0 ? 1 + 0.1 * Math.Log(1.0 / p.Scale) : 1);
        for (int i0 = 0; i0 < d; i0 += 2)
        {
            double extrap = pos * Math.Pow(p.Base, -(double)i0 / d), interp = p.Scale * extrap, theta = interp;
            if (p.Ext != 0)
            {
                double ramp = (1 - Math.Min(1, Math.Max(0, (i0 / 2 - low) / Math.Max(0.001, high - low)))) * p.Ext;
                theta = interp * (1 - ramp) + extrap * ramp;
            }
            double c = Math.Cos(theta) * mscale, s = sign * Math.Sin(theta) * mscale;
            int a = mode == 2 ? i0 / 2 : i0, b = mode == 2 ? i0 / 2 + d / 2 : i0 + 1;
            double x0 = x[off + a], x1 = x[off + b];
            y[a] = x0 * c - x1 * s;
            y[b] = x0 * s + x1 * c;
        }
    }

    public static IEnumerable<object[]> RopeCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (int mode in new[] { 0, 2 })
                foreach (bool yarn in new[] { false, true })
                    yield return new object[] { ex, mode, yarn };
    }

    /// <summary>
    /// The attention output's inverse rotary as the runtime emits it: <see cref="GraphOp.RopeExt"/> over the last 64 dims of
    /// 512-wide heads (a strided view) at the negated positions. Held to ggml_rope_ext_back's rotation (mscale R(-theta)) in
    /// double at small positions (2e-6: ggml builds theta in F32), and at every position to the executor's own forward rotary:
    /// inverse(forward(x)) = mscale^2 x (1e-6 of the largest value), so every lowering takes negative positions and rotates by
    /// exactly -theta.
    /// </summary>
    private void CheckInverseRope(IGraphExecutor executor, string name, int mode, bool yarn)
    {
        const int head = 512, d = 64, heads = 3;
        var p = RopeSet(yarn);
        foreach (int[] positions in new[] { new[] { 0, 1, 2, 7, 15 }, new[] { 4095, 65536, 300000, 1048575 } })
        {
            int rows = positions.Length;
            var rng = new Random(mode * 10 + (yarn ? 1 : 0) + rows);
            float[] x = Normal(rng, (long)head * heads * rows);
            int[] neg = positions.Select(v => -v).ToArray();
            var g = new GraphProgramBuilder(record: true);
            int xi = Input(g, GraphFormat.F32, head, heads, rows), pp = Input(g, GraphFormat.I32, rows), pn = Input(g, GraphFormat.I32, rows);
            const long f = sizeof(float);
            int tail = g.Op(GraphOp.View, stackalloc[] { xi },
                stackalloc long[] { 3, d, heads, rows, 1, head * f, head * heads * f, 0, (head - d) * f });
            ReadOnlySpan<float> fp = stackalloc[] { p.Base, p.Scale, p.Ext, p.Attn, p.Fast, p.Slow };
            int inverse = g.Op(GraphOp.RopeExt, stackalloc[] { tail, pn }, stackalloc long[] { d, mode, p.Orig }, fp);
            // The round trip on contiguous rows both ways (one kernel: MLX rotates a strided view on the host, contiguous rows
            // with its fast trigonometry, which is 3e-2 off the exact rotation near position 2^20).
            int forward = g.Op(GraphOp.RopeExt, stackalloc[] { g.Op(GraphOp.Cont, tail), pp }, stackalloc long[] { d, mode, p.Orig }, fp);
            int roundTrip = g.Op(GraphOp.RopeExt, stackalloc[] { g.Op(GraphOp.Cont, forward), pn }, stackalloc long[] { d, mode, p.Orig }, fp);
            g.Output(g.Op(GraphOp.Cont, inverse), (long)d * heads * rows);
            g.Output(g.Op(GraphOp.Cont, roundTrip), (long)d * heads * rows);
            float[][] got = Run(executor, g, (xi, x), (pp, positions), (pn, neg));

            double mscale = p.Attn * (p.Ext != 0 ? 1 + 0.1 * Math.Log(1.0 / p.Scale) : 1);
            var back = new double[(long)d * heads * rows];
            var trip = new double[back.Length];
            var y = new double[d];
            for (int t = 0; t < rows; t++)
                for (int h = 0; h < heads; h++)
                {
                    long src = ((long)t * heads + h) * head + head - d, dst = ((long)t * heads + h) * d;
                    RopeReference(y, x, src, d, mode, positions[t], -1, p);
                    Array.Copy(y, 0, back, dst, d);
                    for (int i = 0; i < d; i++) trip[dst + i] = x[src + i] * mscale * mscale;
                }
            double tripErr = RelMax(got[1], trip);
            output.WriteLine($"{name} RopeExt mode {mode} yarn {yarn} positions to {positions.Max()}: inverse(forward) {tripErr:E2}"
                + (positions.Max() < 100 ? $", against rope_ext_back {RelMax(got[0], back):E2}" : ""));
            Assert.True(tripErr <= 1e-6, $"{name} RopeExt mode {mode} yarn {yarn}: the negated positions do not invert the rotary ({tripErr:E2})");
            if (positions.Max() < 100)
            {
                double err = RelMax(got[0], back);
                Assert.True(err <= 2e-6, $"{name} RopeExt mode {mode} yarn {yarn}: at negated positions {err:E2} from ggml_rope_ext_back's rotation");
            }
        }
    }

    [Theory]
    [MemberData(nameof(RopeCases))]
    public void RopeExt_AtNegatedPositionsIsRopeBack(string executor, int mode, bool yarn)
        => CheckInverseRope(ByName(executor), executor == "ggml" ? GgmlName : executor, mode, yarn);

    [MlxTheory]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(2, true)]
    public void RopeExt_Inverse_Mlx(int mode, bool yarn) => CheckInverseRope(Mlx(), "mlx", mode, yarn);

    [CudaTheory]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(2, true)]
    public void RopeExt_Inverse_Cuda(int mode, bool yarn) => CheckInverseRope(Cuda(), "cuda", mode, yarn);
}
