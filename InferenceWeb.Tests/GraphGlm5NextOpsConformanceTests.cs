// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// GLM-5.3 Flash's ops on every executor (docs/design/glm53flash-unified.md stage S1): <see cref="GraphOp.GatedDeltaNet"/> with a
/// per-channel (KDA) decay g [S_v, H, T, B] at S_v = 128, the pooled indexer's pool keys (<see cref="GraphPooledKeys.SoftmaxGated"/>)
/// and the clamped SwiGLU of every FFN (the clamp ops and SwigluSplit, over a fused [gate | up] product's halves too). Every
/// executor is held to a double-precision reference at 1e-6 of the result's largest magnitude, and in the cpu-pinned process
/// (where the pinned GGML backend is ggml-cpu) the managed and MLX executors are also held to ggml-cpu's own outputs directly at
/// 1e-6. In the metal-pinned process ggml-cpu cannot run (one GGML backend a process): there ggml-metal is held to the reference
/// and to the managed executor, which the cpu-pinned run holds to ggml-cpu. MLX runs a vector g on TensorSharp's KDA kernels
/// (stage S4b, <c>MlxNative.GatedDeltaKda</c>), held to the same bounds and shown to differ from the host loop it replaced (so
/// the kernels, not the loop, ran); <see cref="KdaSpeedOnMlx"/> records both paths' speed.
/// </summary>
public sealed class GraphGlm5NextOpsConformanceTests(ITestOutputHelper output)
{
    // ------------------------------------------------------------------ executors

    private static bool PinnedGgmlIsCpu => TestGates.PinnedGgmlBackendType == GgmlBackendType.Cpu;

    private static GgmlGraphExecutor Ggml()
    {
        GgmlBackendType backend = TestGates.PinnedGgmlBackendType;
        GgmlBasicOps.EnsureBackendAvailable(backend);
        return GgmlGraphExecutor.For(backend);
    }

    private static string GgmlName => "ggml_" + TestGates.PinnedGgmlBackendType.ToString().ToLowerInvariant();

    private static IGraphExecutor Managed() => new ManagedGraphExecutor(new CpuAllocator(BlasEnum.DotNet));

    private static IGraphExecutor Mlx() => new TensorSharp.MLX.MlxGraphExecutor(new TensorSharp.MLX.MlxAllocator());

    private static IGraphExecutor ByName(string name) => name switch
    {
        "managed" => Managed(),
        "ggml" => Ggml(),
        "mlx" => Mlx(),
        "cuda" => new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator()),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static string NameOf(string executor) => executor == "ggml" ? GgmlName : executor;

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

    private static int Input(GraphProgramBuilder g, params long[] ne)
        => g.Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, ne.Aggregate(1L, (a, b) => a * b) * 4);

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

    private static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));

    /// <summary>Largest |got - want| over the largest |want| of <paramref name="count"/> values from <paramref name="at"/>.</summary>
    private static double RelMax(float[] got, double[] want, long at = 0, long count = -1)
    {
        if (count < 0) count = want.Length - at;
        Assert.True(got.Length >= at + count, $"{got.Length} values, expected {at + count}");
        double scale = 0, worst = 0;
        for (long i = at; i < at + count; i++)
        {
            scale = Math.Max(scale, Math.Abs(want[i]));
            if (float.IsNaN(got[i])) return double.PositiveInfinity;
            worst = Math.Max(worst, Math.Abs(got[i] - want[i]));
        }
        return scale == 0 ? worst : worst / scale;
    }

    private static double RelMax(float[] got, float[] want, long at = 0, long count = -1)
        => RelMax(got, Array.ConvertAll(want, v => (double)v), at, count);

    // ------------------------------------------------------------------ the gated delta rule, a per-channel decay

    /// <summary>One case's inputs: q and k [S, H, T, B] (each head L2-normed, as KDA's), v [S, H, T, B], the log decays g
    /// [S, H, T, B] in (-5, 0) (KDA's <c>lb · sigmoid(·)</c> at lb -5), beta [1, H, T, B] in (0, 1), the state [S, S, H, B].</summary>
    private sealed record KdaCase(int S, int H, int T, int B, int Snapshots, float[] Q, float[] K, float[] V, float[] G, float[] Beta,
        float[] State)
    {
        public long AttentionFloats => (long)S * H * T * B;
        public long StateFloats => (long)S * S * H * B;
        public long OutputFloats => AttentionFloats + StateFloats * Snapshots;
    }

    private static KdaCase MakeKda(int s, int h, int t, int b, int snapshots)
    {
        var rng = new Random(s * 7919 + h * 131 + t * 17 + b * 3 + snapshots);
        float[] Unit(float[] x)
        {
            for (long row = 0; row < x.Length / s; row++)
            {
                double n = 0;
                for (int i = 0; i < s; i++) n += (double)x[row * s + i] * x[row * s + i];
                float inv = (float)(1 / Math.Sqrt(n + 1e-6));
                for (int i = 0; i < s; i++) x[row * s + i] *= inv;
            }
            return x;
        }
        long rows = (long)s * h * t * b;
        float[] q = Unit(Normal(rng, rows)), k = Unit(Normal(rng, rows)), v = Normal(rng, rows);
        float[] g = Array.ConvertAll(Normal(rng, rows, 2), x => (float)(-5 * Sigmoid(x)));
        float[] beta = Array.ConvertAll(Normal(rng, (long)h * t * b), x => (float)Sigmoid(x));
        float[] state = Normal(rng, (long)s * s * h * b, 0.5);
        return new KdaCase(s, h, t, b, snapshots, q, k, v, g, beta, state);
    }

    /// <summary>ggml's gated delta rule with a per-channel decay, in double: per head, s *= exp(g) along the key axis, delta =
    /// (v - s k) beta, s += k delta, out = s q / sqrt(S); the outputs [S, H, T, B], then the states (slot 0 the newest).</summary>
    private static double[] KdaReference(KdaCase c)
    {
        int sv = c.S;
        var result = new double[c.OutputFloats];
        var st = new double[(long)sv * sv];
        var delta = new double[sv];
        double scale = 1 / Math.Sqrt(sv);
        for (int seq = 0; seq < c.B; seq++)
            for (int head = 0; head < c.H; head++)
            {
                long s0 = ((long)seq * c.H + head) * sv * sv;
                for (long i = 0; i < (long)sv * sv; i++) st[i] = c.State[s0 + i];
                for (int t = 0; t < c.T; t++)
                {
                    long o = (((long)seq * c.T + t) * c.H + head) * sv;
                    double b = c.Beta[((long)seq * c.T + t) * c.H + head];
                    for (int j = 0; j < sv; j++)
                        for (int i = 0; i < sv; i++) st[(long)j * sv + i] *= Math.Exp(c.G[o + i]);
                    for (int j = 0; j < sv; j++)
                    {
                        double sum = 0;
                        for (int i = 0; i < sv; i++) sum += st[(long)j * sv + i] * c.K[o + i];
                        delta[j] = (c.V[o + j] - sum) * b;
                    }
                    for (int j = 0; j < sv; j++)
                        for (int i = 0; i < sv; i++) st[(long)j * sv + i] += c.K[o + i] * delta[j];
                    for (int j = 0; j < sv; j++)
                    {
                        double sum = 0;
                        for (int i = 0; i < sv; i++) sum += st[(long)j * sv + i] * c.Q[o + i];
                        result[o + j] = sum * scale;
                    }
                    int slot = c.T - 1 - t;
                    if (slot < c.Snapshots)
                        Array.Copy(st, 0, result, c.AttentionFloats + slot * c.StateFloats + s0, (long)sv * sv);
                }
            }
        return result;
    }

    private static float[] RunKda(IGraphExecutor executor, KdaCase c)
    {
        var g = new GraphProgramBuilder(record: true);
        int q = Input(g, c.S, c.H, c.T, c.B), k = Input(g, c.S, c.H, c.T, c.B), v = Input(g, c.S, c.H, c.T, c.B);
        int decay = Input(g, c.S, c.H, c.T, c.B), beta = Input(g, 1, c.H, c.T, c.B), state = Input(g, c.S, c.S, c.H, c.B);
        g.Output(g.EmitGatedDeltaNet(q, k, v, decay, beta, state, snapshots: c.Snapshots), c.OutputFloats);
        return Run(executor, g, (q, c.Q), (k, c.K), (v, c.V), (decay, c.G), (beta, c.Beta), (state, c.State))[0];
    }

    /// <summary>(S, heads, rows, sequences, snapshots): decode rows (one and three sequences), prompt chunks (17 rows; 64 rows of
    /// two sequences) and verify windows that keep every row's state (4 rows; two sequences).</summary>
    public static IEnumerable<object[]> KdaShapes()
    {
        yield return new object[] { 128, 2, 1, 1, 1 };
        yield return new object[] { 128, 2, 1, 3, 1 };
        yield return new object[] { 128, 4, 17, 1, 1 };
        yield return new object[] { 128, 2, 64, 2, 1 };
        yield return new object[] { 128, 2, 4, 1, 4 };
        yield return new object[] { 128, 2, 4, 2, 4 };
        // GLM-5.3 Flash's 64 heads: a decode row, and a prompt chunk over three of the MLX kernel's 16-row stages (a ragged last).
        yield return new object[] { 128, 64, 1, 1, 1 };
        yield return new object[] { 128, 8, 40, 1, 1 };
    }

    public static IEnumerable<object[]> KdaCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (object[] shape in KdaShapes())
                yield return new object[] { ex }.Concat(shape).ToArray();
    }

    private void CheckKda(IGraphExecutor executor, string name, int s, int h, int t, int b, int snapshots)
    {
        KdaCase c = MakeKda(s, h, t, b, snapshots);
        var watch = Stopwatch.StartNew();
        float[] got = RunKda(executor, c);
        double ms = watch.Elapsed.TotalMilliseconds;
        double[] want = KdaReference(c);
        double outErr = RelMax(got, want, 0, c.AttentionFloats), stateErr = RelMax(got, want, c.AttentionFloats, c.StateFloats * snapshots);
        string label = $"{name} GatedDeltaNet KDA S {s} H {h} T {t} B {b} snapshots {snapshots}";
        string line = $"{label}: vs double: outputs {outErr:E2}, states {stateErr:E2}";
        double cpuOut = double.NaN, cpuState = double.NaN;
        if (PinnedGgmlIsCpu && name != GgmlName)
        {
            float[] cpu = RunKda(Ggml(), c);
            cpuOut = RelMax(got, cpu, 0, c.AttentionFloats);
            cpuState = RelMax(got, cpu, c.AttentionFloats, c.StateFloats * snapshots);
            line += $"; vs ggml_cpu: outputs {cpuOut:E2}, states {cpuState:E2}";
        }
        output.WriteLine($"{line} ({ms:F1} ms)");
        Assert.True(outErr <= 1e-6 && stateErr <= 1e-6, $"{label}: {outErr:E2} / {stateErr:E2} of the largest value from the reference");
        if (!double.IsNaN(cpuOut))
            Assert.True(cpuOut <= 1e-6 && cpuState <= 1e-6, $"{label}: {cpuOut:E2} / {cpuState:E2} of the largest value from ggml_cpu");
    }

    [Theory]
    [MemberData(nameof(KdaCases))]
    public void GatedDeltaNetWithAPerChannelDecay_MatchesTheReference(string executor, int s, int h, int t, int b, int snapshots)
        => CheckKda(ByName(executor), NameOf(executor), s, h, t, b, snapshots);

    /// <summary>The pinned GGML backend against the managed executor directly (in the metal-pinned process the link to
    /// ggml-cpu: the cpu-pinned run holds the managed executor to ggml-cpu).</summary>
    [Theory]
    [MemberData(nameof(KdaShapes))]
    public void GatedDeltaNetWithAPerChannelDecay_PinnedGgmlMatchesTheManagedExecutor(int s, int h, int t, int b, int snapshots)
    {
        KdaCase c = MakeKda(s, h, t, b, snapshots);
        float[] managed = RunKda(Managed(), c), ggml = RunKda(Ggml(), c);
        double outErr = RelMax(ggml, managed, 0, c.AttentionFloats), stateErr = RelMax(ggml, managed, c.AttentionFloats, c.StateFloats * snapshots);
        output.WriteLine($"{GgmlName} vs managed GatedDeltaNet KDA S {s} H {h} T {t} B {b} snapshots {snapshots}: outputs {outErr:E2}, states {stateErr:E2}");
        Assert.True(outErr <= 1e-6 && stateErr <= 1e-6, $"{outErr:E2} / {stateErr:E2} of the largest value");
    }

    /// <summary>MLX's KDA kernels at the bounds every executor meets, and not the host loop they replaced: the same case on an
    /// executor that runs the loop (<c>MlxGraphExecutor.KdaOnHostForTests</c>) answers other bits.</summary>
    [MlxTheory]
    [MemberData(nameof(KdaShapes))]
    public void GatedDeltaNetWithAPerChannelDecay_Mlx(int s, int h, int t, int b, int snapshots)
    {
        CheckKda(Mlx(), "mlx", s, h, t, b, snapshots);
        KdaCase c = MakeKda(s, h, t, b, snapshots);
        float[] kernels = RunKda(Mlx(), c);
        var onHost = new TensorSharp.MLX.MlxGraphExecutor(new TensorSharp.MLX.MlxAllocator()) { KdaOnHostForTests = true };
        float[] loop = RunKda(onHost, c);
        int differ = 0;
        for (int i = 0; i < kernels.Length; i++)
            if (BitConverter.SingleToInt32Bits(kernels[i]) != BitConverter.SingleToInt32Bits(loop[i])) differ++;
        output.WriteLine($"mlx kernels vs host loop: outputs {RelMax(kernels, loop, 0, c.AttentionFloats):E2}, states " +
                         $"{RelMax(kernels, loop, c.AttentionFloats, c.StateFloats * snapshots):E2}; {differ} of {kernels.Length} values differ");
        Assert.True(differ > 0, "MLX answered the host loop's bits: its KDA kernels did not run");
    }

    [CudaTheory]
    [MemberData(nameof(KdaShapes))]
    public void GatedDeltaNetWithAPerChannelDecay_Cuda(int s, int h, int t, int b, int snapshots)
    {
        using var executor = new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator());
        CheckKda(executor, "cuda", s, h, t, b, snapshots);
    }

    /// <summary>MLX's KDA kernels against the host loop they replaced (<c>MlxGraphExecutor.KdaOnHostForTests</c>) at GLM-5.3
    /// Flash's 64 heads of 128 (one layer): a decode row, a verify window of 4 rows keeping their states and prompt chunks of 128
    /// and 512 rows; seven rounds alternating the two paths after a warm-up of each (min / median / max), the pinned GGML
    /// backend's median beside them. One program run each: the upload, the op and the download. Recorded, not gated.</summary>
    [MlxTheory]
    [Trait("Category", "Bench")]
    [InlineData(1, 1)]
    [InlineData(4, 4)]
    [InlineData(128, 1)]
    [InlineData(512, 1)]
    public void KdaSpeedOnMlx(int rows, int snapshots)
    {
        KdaCase c = MakeKda(128, 64, rows, 1, snapshots);
        double Time(IGraphExecutor executor)
        {
            var watch = Stopwatch.StartNew();
            RunKda(executor, c);
            return watch.Elapsed.TotalMilliseconds;
        }
        IGraphExecutor mlx = Mlx(), ggml = Ggml();
        var onHost = new TensorSharp.MLX.MlxGraphExecutor(new TensorSharp.MLX.MlxAllocator()) { KdaOnHostForTests = true };
        Time(mlx);
        Time(onHost);
        Time(ggml);
        var kernels = new List<double>();
        var loop = new List<double>();
        var native = new List<double>();
        for (int round = 0; round < 7; round++)
        {
            // ABBA within each pair of rounds.
            if (round % 2 == 0) { kernels.Add(Time(mlx)); loop.Add(Time(onHost)); }
            else { loop.Add(Time(onHost)); kernels.Add(Time(mlx)); }
            native.Add(Time(ggml));
        }
        string Spread(List<double> t)
        {
            t.Sort();
            return $"{t[t.Count / 2]:F2} ms (min {t[0]:F2}, max {t[^1]:F2})";
        }
        output.WriteLine($"GatedDeltaNet KDA S 128 H 64 rows {rows} snapshots {snapshots}: mlx kernels {Spread(kernels)}, mlx host loop " +
                         $"{Spread(loop)}, {GgmlName} {Spread(native)} (one program run each: upload, the op, download)");
    }

    // ------------------------------------------------------------------ the pooled indexer's pool keys

    private static double[] SoftmaxPoolReference(float[] members, float[] ape, int d, int ratio, int pools)
    {
        var result = new double[(long)d * pools];
        var w = new double[ratio];
        for (int p = 0; p < pools; p++)
            for (int ch = 0; ch < d; ch++)
            {
                double max = double.NegativeInfinity;
                for (int m = 0; m < ratio; m++)
                {
                    long row = ((long)p * ratio + m) * 2 * d;
                    w[m] = (double)members[row + d + ch] + ape[(long)m * d + ch];
                    max = Math.Max(max, w[m]);
                }
                double sum = 0;
                for (int m = 0; m < ratio; m++) sum += w[m] = Math.Exp(w[m] - max);
                double key = 0;
                for (int m = 0; m < ratio; m++) key += members[((long)p * ratio + m) * 2 * d + ch] * (w[m] / sum);
                result[(long)p * d + ch] = key;
            }
        return result;
    }

    private static float[] RunSoftmaxPool(IGraphExecutor executor, float[] members, float[] ape, int d, int ratio, int pools)
    {
        using var e = new GraphEmitter(executor);
        var g = e.Builder;
        int m = Input(g, 2 * d, (long)ratio * pools), a = Input(g, d, ratio);
        g.Output(GraphPooledKeys.SoftmaxGated(e, m, d, ratio, pools, a), (long)d * pools);
        return Run(executor, g, (m, members), (a, ape))[0];
    }

    /// <summary>(d, ratio, pools): GLM-5.3 Flash's 128-wide keys in pools of 4 (one pool: a decode step's; 3; 512 pools: the
    /// released selection's whole budget) and an odd geometry.</summary>
    public static IEnumerable<object[]> PoolShapes()
    {
        yield return new object[] { 128, 4, 1 };
        yield return new object[] { 128, 4, 3 };
        yield return new object[] { 128, 4, 512 };
        yield return new object[] { 16, 3, 5 };
    }

    public static IEnumerable<object[]> PoolCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (object[] shape in PoolShapes())
                yield return new object[] { ex }.Concat(shape).ToArray();
    }

    private void CheckSoftmaxPool(IGraphExecutor executor, string name, int d, int ratio, int pools)
    {
        var rng = new Random(d * 31 + ratio * 7 + pools);
        float[] members = Normal(rng, 2L * d * ratio * pools, 1.5), ape = Normal(rng, (long)d * ratio, 0.5);
        float[] got = RunSoftmaxPool(executor, members, ape, d, ratio, pools);
        double err = RelMax(got, SoftmaxPoolReference(members, ape, d, ratio, pools));
        string line = $"{name} pooled keys (softmax-gated) d {d} ratio {ratio} pools {pools}: vs double {err:E2}";
        double cpu = double.NaN;
        if (PinnedGgmlIsCpu && name != GgmlName)
        {
            cpu = RelMax(got, RunSoftmaxPool(Ggml(), members, ape, d, ratio, pools));
            line += $", vs ggml_cpu {cpu:E2}";
        }
        output.WriteLine(line);
        Assert.True(err <= 1e-6, $"{line}");
        if (!double.IsNaN(cpu)) Assert.True(cpu <= 1e-6, line);
    }

    [Theory]
    [MemberData(nameof(PoolCases))]
    public void SoftmaxGatedPoolKeys_MatchTheReference(string executor, int d, int ratio, int pools)
        => CheckSoftmaxPool(ByName(executor), NameOf(executor), d, ratio, pools);

    [MlxTheory]
    [MemberData(nameof(PoolShapes))]
    public void SoftmaxGatedPoolKeys_Mlx(int d, int ratio, int pools) => CheckSoftmaxPool(Mlx(), "mlx", d, ratio, pools);

    [CudaTheory]
    [MemberData(nameof(PoolShapes))]
    public void SoftmaxGatedPoolKeys_Cuda(int d, int ratio, int pools)
    {
        using var executor = new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator());
        CheckSoftmaxPool(executor, "cuda", d, ratio, pools);
    }

    // ------------------------------------------------------------------ the clamped SwiGLU

    /// <summary>silu(min(gate, L)) · clamp(up, -L, L) in double, over [ff, rows] gate and up (a fused [gate | up] product's halves
    /// when <paramref name="fused"/>: rows of 2 ff).</summary>
    private static double[] ClampedSwigluReference(float[] gate, float[] up, float[] gu, int ff, int rows, float limit, bool fused)
    {
        var result = new double[(long)ff * rows];
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < ff; i++)
            {
                double gv = fused ? gu[(long)r * 2 * ff + i] : gate[(long)r * ff + i];
                double uv = fused ? gu[(long)r * 2 * ff + ff + i] : up[(long)r * ff + i];
                gv = Math.Min(gv, limit);
                uv = Math.Clamp(uv, -limit, limit);
                result[(long)r * ff + i] = gv * Sigmoid(gv) * uv;
            }
        return result;
    }

    /// <summary>The runtime's clamped SwiGLU (StandardDecoderModel.ClampedSwiglu: up clamped to [-L, L], gate to (-inf, L], then
    /// SwigluSplit), over separate gate and up products or the halves of one [gate | up] product (contiguous copies of its
    /// views, as the dense FFN takes them).</summary>
    private static float[] RunClampedSwiglu(IGraphExecutor executor, float[] gate, float[] up, float[] gu, int ff, int rows, float limit, bool fused)
    {
        using var e = new GraphEmitter(executor);
        var g = e.Builder;
        const long f = sizeof(float);
        int gi, ui, gui = -1;
        if (fused)
        {
            gui = Input(g, 2 * ff, rows);
            gi = e.Cont(e.View2(gui, ff, rows, 2 * ff * f, 0));
            ui = e.Cont(e.View2(gui, ff, rows, 2 * ff * f, ff * f));
        }
        else
        {
            gi = Input(g, ff, rows);
            ui = Input(g, ff, rows);
        }
        int upC = e.Op(GraphOp.Clamp, stackalloc[] { ui }, default, stackalloc[] { -limit, limit });
        int gateC = e.Op(GraphOp.Clamp, stackalloc[] { gi }, default, stackalloc[] { float.NegativeInfinity, limit });
        g.Output(e.Op(GraphOp.SwigluSplit, gateC, upC), (long)ff * rows);
        return fused ? Run(executor, g, (gui, gu))[0] : Run(executor, g, (gi, gate), (ui, up))[0];
    }

    /// <summary>(ff, rows, limit, fused): GLM-5.3 Flash's limit 10 over products of spread 8 (a fifth of the values clamped),
    /// a tight limit, one decode row and a prompt chunk, separate and fused gate / up.</summary>
    public static IEnumerable<object[]> ClampShapes()
    {
        foreach (bool fused in new[] { false, true })
        {
            yield return new object[] { 256, 1, 10f, fused };
            yield return new object[] { 256, 33, 10f, fused };
            yield return new object[] { 96, 5, 0.5f, fused };
        }
    }

    public static IEnumerable<object[]> ClampCases()
    {
        foreach (string ex in new[] { "managed", "ggml" })
            foreach (object[] shape in ClampShapes())
                yield return new object[] { ex }.Concat(shape).ToArray();
    }

    private void CheckClampedSwiglu(IGraphExecutor executor, string name, int ff, int rows, float limit, bool fused)
    {
        var rng = new Random(ff * 13 + rows + (fused ? 1 : 0) + (int)(limit * 10));
        float[] gate = Normal(rng, (long)ff * rows, 8), up = Normal(rng, (long)ff * rows, 8), gu = Normal(rng, 2L * ff * rows, 8);
        float[] got = RunClampedSwiglu(executor, gate, up, gu, ff, rows, limit, fused);
        double err = RelMax(got, ClampedSwigluReference(gate, up, gu, ff, rows, limit, fused));
        string line = $"{name} clamped SwiGLU ff {ff} rows {rows} limit {limit} {(fused ? "fused halves" : "split")}: vs double {err:E2}";
        double cpu = double.NaN;
        if (PinnedGgmlIsCpu && name != GgmlName)
        {
            cpu = RelMax(got, RunClampedSwiglu(Ggml(), gate, up, gu, ff, rows, limit, fused));
            line += $", vs ggml_cpu {cpu:E2}";
        }
        output.WriteLine(line);
        Assert.True(err <= 1e-6, line);
        if (!double.IsNaN(cpu)) Assert.True(cpu <= 1e-6, line);
    }

    [Theory]
    [MemberData(nameof(ClampCases))]
    public void ClampedSwiglu_MatchesTheReference(string executor, int ff, int rows, float limit, bool fused)
        => CheckClampedSwiglu(ByName(executor), NameOf(executor), ff, rows, limit, fused);

    [MlxTheory]
    [MemberData(nameof(ClampShapes))]
    public void ClampedSwiglu_Mlx(int ff, int rows, float limit, bool fused) => CheckClampedSwiglu(Mlx(), "mlx", ff, rows, limit, fused);

    [CudaTheory]
    [MemberData(nameof(ClampShapes))]
    public void ClampedSwiglu_Cuda(int ff, int rows, float limit, bool fused)
    {
        using var executor = new TensorSharp.Cuda.CudaGraphExecutor(new TensorSharp.Cuda.CudaAllocator());
        CheckClampedSwiglu(executor, "cuda", ff, rows, limit, fused);
    }
}
