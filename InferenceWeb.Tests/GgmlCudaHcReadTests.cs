// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaHcReadTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Groups = 4, Rank = 256, Width = Hidden * Groups;
    private const float Eps = 1e-6f;

    private static bool Enabled(string option)
        => (Environment.GetEnvironmentVariable($"TS_GGML_CUDA_{option}")
            ?? Environment.GetEnvironmentVariable($"TS_Q4E_CUDA_{option}")) == "1";

    [Fact]
    public void ExecutorCapturesServingOptionsAfterTypeInitialization()
    {
        using var environment = new EnvScope();
        environment.Set("TS_GGML_CUDA_HC_READ", "0");
        environment.Set("TS_GGML_CUDA_HC_PIPELINE", "0");
        environment.Set("TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION", "0");
        environment.Set("TS_GGML_CUDA_BATCHED_DECODE_ATTN", "0");
        environment.Set("TS_GGML_CUDA_SHARED_EXPERT_OVERLAP", "0");
        RuntimeHelpers.RunClassConstructor(typeof(GgmlGraphExecutor).TypeHandle);
        var before = FreshExecutor(GgmlBackendType.Cuda);

        environment.Set("TS_GGML_CUDA_HC_READ", "1");
        environment.Set("TS_GGML_CUDA_HC_PIPELINE", "1");
        environment.Set("TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION", "1");
        environment.Set("TS_GGML_CUDA_SHARED_EXPERT_OVERLAP", "1");
        var after = FreshExecutor(GgmlBackendType.Cuda);

        Check(before, false);
        Check(after, true);
        Check(FreshExecutor(GgmlBackendType.Cpu), false);

        static GgmlGraphExecutor FreshExecutor(GgmlBackendType backend)
            => (GgmlGraphExecutor)Activator.CreateInstance(typeof(GgmlGraphExecutor), BindingFlags.Instance | BindingFlags.NonPublic,
                binder: null, args: [backend], culture: null)!;

        static void Check(GgmlGraphExecutor executor, bool enabled)
        {
            Assert.Equal(enabled, executor.TakesDecodeHyperConnectionRead(16, Hidden, Groups, Rank));
            Assert.Equal(enabled, executor.TakesDecodeHyperConnectionScatter(16, Hidden, Groups));
            Assert.Equal(enabled, executor.TakesBatchedDenseDecodeAttention(16, 256, 256, 16, 2, GraphFormat.F16));
            Assert.Equal(enabled, executor.TakesSharedExpertDecodeOverlap(16, Hidden, 512, legacyEligible: false));
        }
    }

    [Fact]
    public void ExecutorAdmissionChecksShapeAndRequiresBothOptionsForScatter()
    {
        var cuda = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        bool read = Enabled("HC_READ");
        Assert.Equal(read, cuda.TakesDecodeHyperConnectionRead(9, Hidden, Groups, Rank));
        Assert.Equal(read, cuda.TakesDecodeHyperConnectionRead(16, Hidden, Groups, Rank));
        Assert.Equal(read && Enabled("HC_PIPELINE"), cuda.TakesDecodeHyperConnectionScatter(16, Hidden, Groups));
        Assert.False(cuda.TakesDecodeHyperConnectionRead(8, Hidden, Groups, Rank));
        Assert.False(cuda.TakesDecodeHyperConnectionRead(17, Hidden, Groups, Rank));
        Assert.False(cuda.TakesDecodeHyperConnectionRead(16, Hidden, Groups, Rank / 2));
        Assert.False(cuda.TakesDecodeHyperConnectionScatter(16, Hidden * 2, Groups));
        Assert.False(cuda.TakesDecodeHyperConnectionScatter(16, Hidden, Groups * 2));
        var cpu = GgmlGraphExecutor.For(GgmlBackendType.Cpu);
        Assert.False(cpu.TakesDecodeHyperConnectionRead(16, Hidden, Groups, Rank));
        Assert.False(cpu.TakesDecodeHyperConnectionScatter(16, Hidden, Groups));
    }

    [CudaTheory(GgmlBackend = BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    public unsafe void FusedUpGateMixMatchesOrdinaryGgmlOnReplay(int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        bool hcOps = Environment.GetEnvironmentVariable("TS_GGML_HC_OPS")?.StartsWith('0') != true;
        bool enabled = Environment.GetEnvironmentVariable("TS_GGML_CUDA_HC_UP_GEMV") == "1" && hcOps;
        bool fused = rows == 1 && enabled && CudaDevice.GetDevice(0).ComputeCapabilityMajor == 12;
        var random = new Random(448);
        float Value() => random.NextSingle() * 2 - 1;
        var norm = new float[Width * rows];
        var low = new float[Rank * rows];
        var up = new ushort[Rank * Width];
        for (int i = 0; i < up.Length; i++) up[i] = ToBf16(0.3f * Value());

        using var control = new GgmlGraph(64, replayable: true);
        using var candidate = new GgmlGraph(64, replayable: true);
        int[] controlInputs = Build(control, wrapGate: true, out int controlMix);
        int[] candidateInputs = Build(candidate, wrapGate: false, out int candidateMix);
        var expected = new float[Hidden * rows];
        var actual = new float[Hidden * rows];
        fixed (float* n = norm, l = low, e = expected, a = actual)
        fixed (ushort* u = up)
        {
            nint[] data = [(nint)n, (nint)u, (nint)l];
            long[] bytes = [norm.LongLength * sizeof(float), up.LongLength * sizeof(ushort), low.LongLength * sizeof(float)];
            control.Output(controlMix, (nint)e, expected.LongLength * sizeof(float));
            candidate.Output(candidateMix, (nint)a, actual.LongLength * sizeof(float));
            for (int run = 0; run < 4; run++)
            {
                for (int i = 0; i < norm.Length; i++) norm[i] = 2f * Value();
                for (int i = 0; i < low.Length; i++) low[i] = 1.7f * Value();
                Assert.True(control.Run(controlInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.True(candidate.Run(candidateInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.Equal(expected, actual);
            }
        }
        Assert.Equal(fused ? 1L : 0L, control.Census()[1] - candidate.Census()[1]);

        int[] Build(GgmlGraph graph, bool wrapGate, out int mix)
        {
            int x = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Width, rows], 0, 0);
            int w = graph.Leaf(GgmlLeafRole.Input, GgmlType.BF16, [Rank, Width], 0, 0);
            int lo = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Rank, rows], 0, 0);
            int gate = graph.Op(GgmlGraphOp.MulMat, w, lo);
            // A view preserves the upstream math while hiding the direct GEMV pattern on the control graph.
            if (wrapGate)
                gate = graph.Op(GgmlGraphOp.View, [gate], [2, Width, rows, 1, 1, Width * sizeof(float), 0, 0, 0]);
            graph.FusedBegin((int)GraphFusion.HcMix, [x, gate], [Hidden, Groups], default);
            int gated = graph.Op(GgmlGraphOp.Mul, x, graph.Op(GgmlGraphOp.Sigmoid, gate));
            int Group(int group) => graph.Op(GgmlGraphOp.View, [gated],
                [2, Hidden, rows, 1, 1, Width * sizeof(float), 0, 0, group * Hidden * sizeof(float)]);
            int sum = Group(0);
            for (int g = 1; g < Groups; g++) sum = graph.Op(GgmlGraphOp.Add, sum, Group(g));
            mix = graph.Op(GgmlGraphOp.Scale, [sum], default, [1f / Groups]);
            graph.FusedEnd([mix]);
            return [x, w, lo];
        }
    }

    [CudaTheory(GgmlBackend = BackendType.GgmlCuda)]
    [InlineData(9, true, false)]
    [InlineData(16, true, false)]
    [InlineData(16, false, false)]
    [InlineData(17, true, false)]
    [InlineData(9, true, true)]
    [InlineData(16, true, true)]
    public unsafe void CopiesTheIndependentHcReadOnReplay(int rows, bool decode, bool prepare)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        bool enabled = Enabled("HC_READ");
        bool expectFusion = enabled && decode && rows <= 16 && CudaDevice.GetDevice(0).ComputeCapabilityMajor == 12;
        bool expectPrepare = prepare && expectFusion && Enabled("HC_PIPELINE");

        var random = new Random(448);
        float Value(float amplitude) => (random.NextSingle() * 2 - 1) * amplitude;
        ushort[] Weight(int count, float amplitude)
        {
            var values = new ushort[count];
            for (int i = 0; i < values.Length; i++) values[i] = ToBf16(Value(amplitude));
            return values;
        }

        float[] x = new float[rows * Width], gamma = new float[Width];
        var mixed = new float[rows * Hidden];
        var inject = new float[rows * Groups];
        float[] block = prepare ? new float[rows * Hidden] : null;
        float[] previousInject = prepare ? new float[rows * Groups] : null;
        float[] residual = prepare ? new float[x.Length] : x;
        ushort[] down = Weight(Width * Rank, 0.07f), injectWeight = Weight(Width * Groups, 0.02f), up = Weight(Rank * Width, 0.25f);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = 1 + Value(0.3f);

        using var graph = new GgmlGraph(64, replayable: true);
        int Input(int type, long size, ReadOnlySpan<long> dims)
            => graph.Leaf(GgmlLeafRole.Input, type, dims, IntPtr.Zero, size);
        long[] bytes =
        [
            sizeof(float) * x.LongLength, sizeof(float) * gamma.LongLength,
            sizeof(ushort) * down.LongLength, sizeof(ushort) * injectWeight.LongLength, sizeof(ushort) * up.LongLength
        ];
        int src = Input(GgmlType.F32, bytes[0], stackalloc long[] { Width, rows });
        int normWeight = Input(GgmlType.F32, bytes[1], stackalloc long[] { Width });
        int d = Input(GgmlType.BF16, bytes[2], stackalloc long[] { Width, Rank });
        int j = Input(GgmlType.BF16, bytes[3], stackalloc long[] { Width, Groups });
        int u = Input(GgmlType.BF16, bytes[4], stackalloc long[] { Rank, Width });
        int[] inputs = [src, normWeight, d, j, u];
        int Reshape(int node, params long[] shape) => graph.Op(GgmlGraphOp.Reshape, stackalloc[] { node }, shape);
        int Scale(int node, float value) => graph.Op(GgmlGraphOp.Scale, stackalloc[] { node }, default, stackalloc[] { value });
        if (prepare)
        {
            long bb = block.LongLength * sizeof(float), pp = previousInject.LongLength * sizeof(float);
            int nextBlock = Input(GgmlType.F32, bb, stackalloc long[] { Hidden, rows });
            int prev = Input(GgmlType.F32, pp, stackalloc long[] { Groups, rows });
            inputs = [..inputs, nextBlock, prev];
            bytes = [..bytes, bb, pp];
            Assert.Equal(expectPrepare, graph.FusedBegin((int)GraphFusion.HcScatter, stackalloc[] { src, nextBlock, prev, normWeight, j },
                stackalloc long[] { Hidden, Groups }, stackalloc[] { Eps }));
            int gate = Scale(graph.Op(GgmlGraphOp.Sigmoid, Scale(prev, 1f / Groups)), 2f);
            int scaled = graph.Op(GgmlGraphOp.MulMat, Reshape(nextBlock, 1, Hidden, rows), Reshape(gate, 1, Groups, rows));
            src = graph.Op(GgmlGraphOp.Add, src, Reshape(scaled, Width, rows));
            graph.FusedEnd(stackalloc[] { src });
        }
        Assert.Equal(expectFusion, graph.FusedBegin((int)GraphFusion.HcRead, stackalloc[] { src, normWeight, d, j, u },
            stackalloc long[] { Hidden, Groups, Rank, decode ? 1 : 0 }, stackalloc[] { Eps }));
        int grouped = Reshape(src, Hidden, Groups, rows);
        int norm = graph.Op(GgmlGraphOp.RmsNorm, stackalloc[] { grouped }, default, stackalloc[] { Eps });
        int xn = Reshape(graph.Op(GgmlGraphOp.Mul, norm, Reshape(normWeight, Hidden, Groups)), Width, rows);
        int lo = graph.Op(GgmlGraphOp.Silu, Scale(graph.Op(GgmlGraphOp.MulMat, d, xn), 1f / Groups));
        int gates = graph.Op(GgmlGraphOp.MulMat, u, lo);
        int gated = graph.Op(GgmlGraphOp.Mul, xn, graph.Op(GgmlGraphOp.Sigmoid, gates));
        int Group(int c) => graph.Op(GgmlGraphOp.View, stackalloc[] { gated },
            stackalloc long[] { 2, Hidden, rows, 1, 1, Width * sizeof(float), 0, 0, c * Hidden * sizeof(float) });
        int sum = Group(0);
        for (int c = 1; c < Groups; c++) sum = graph.Op(GgmlGraphOp.Add, sum, Group(c));
        int mixedNode = Scale(sum, 1f / Groups), injectNode = graph.Op(GgmlGraphOp.MulMat, j, xn);
        graph.FusedEnd(stackalloc[] { mixedNode, injectNode });

        fixed (float* xx = x, gg = gamma, mm = mixed, ii = inject, rr = residual, bb = block, pp = previousInject)
        fixed (ushort* dd = down, jj = injectWeight, uu = up)
        {
            IntPtr[] data = [(IntPtr)xx, (IntPtr)gg, (IntPtr)dd, (IntPtr)jj, (IntPtr)uu];
            if (prepare)
            {
                data = [..data, (IntPtr)bb, (IntPtr)pp];
                graph.Output(src, (IntPtr)rr, residual.LongLength * sizeof(float));
            }
            graph.Output(mixedNode, (IntPtr)mm, mixed.LongLength * sizeof(float));
            graph.Output(injectNode, (IntPtr)ii, inject.LongLength * sizeof(float));
            for (int run = 0; run < 3; run++)
            {
                for (int i = 0; i < x.Length; i++) x[i] = run == 1 ? -x[i] : Value(2f);
                if (prepare)
                {
                    for (int i = 0; i < block.Length; i++) block[i] = Value(0.25f);
                    for (int i = 0; i < previousInject.Length; i++) previousInject[i] = Value(5f);
                }
                Assert.True(graph.Run(inputs, data, bytes), GgmlBasicOps.LastNativeError());
                foreach (int row in new[] { 0, rows - 1 })
                {
                    if (prepare)
                    {
                        float[] scatter = ScatterReference(x.AsSpan(row * Width, Width), block.AsSpan(row * Hidden, Hidden),
                            previousInject.AsSpan(row * Groups, Groups));
                        Check(residual.AsSpan(row * Width, Width), scatter, 1e-6f, "scatter", run, row);
                    }
                    (float[] mixReference, float[] injectReference) =
                        Reference(residual.AsSpan(row * Width, Width), gamma, down, injectWeight, up, expectFusion);
                    Check(mixed.AsSpan(row * Hidden, Hidden), mixReference, expectFusion ? 2e-4f : 7e-3f, "mix", run, row);
                    Check(inject.AsSpan(row * Groups, Groups), injectReference, expectFusion ? 2e-5f : 7e-3f, "inject", run, row);
                }
            }
        }
    }

    private static float[] ScatterReference(ReadOnlySpan<float> stream, ReadOnlySpan<float> block, ReadOnlySpan<float> inject)
    {
        var residual = new float[Width];
        for (int c = 0; c < Groups; c++)
        {
            float gain = 2f / (1f + MathF.Exp(-inject[c] / Groups));
            for (int i = 0; i < Hidden; i++) residual[c * Hidden + i] = MathF.FusedMultiplyAdd(block[i], gain, stream[c * Hidden + i]);
        }
        return residual;
    }

    private void Check(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, float tolerance, string part, int run, int row)
    {
        float maxError = 0f;
        for (int i = 0; i < actual.Length; i++) maxError = MathF.Max(maxError, MathF.Abs(actual[i] - expected[i]));
        output.WriteLine($"{part}, run {run}, row {row}, max absolute error {maxError:E3}");
        Assert.InRange(maxError, 0f, tolerance);
    }

    private static (float[] Mixed, float[] Inject) Reference(ReadOnlySpan<float> input, float[] gamma,
        ushort[] down, ushort[] injection, ushort[] up, bool bfloatActivations)
    {
        var x = new float[Width];
        for (int c = 0; c < Groups; c++)
        {
            int start = c * Hidden;
            ReadOnlySpan<float> group = input.Slice(start, Hidden);
            // A float ULP in the native RMS can move an activation across a BF16 tie. Model the native
            // reduction order before rounding the mix inputs and keep both projection oracles in double.
            float scale = bfloatActivations ? NativeRmsScale(group) : AccurateRmsScale(group);
            for (int i = 0; i < Hidden; i++) x[start + i] = group[i] * scale * gamma[start + i];
        }

        var inject = new float[Groups];
        for (int c = 0; c < Groups; c++) inject[c] = (float)Dot(x, injection.AsSpan(c * Width, Width));
        if (bfloatActivations)
            for (int j = 0; j < Width; j++) x[j] = FromBf16(ToBf16(x[j]));

        var lo = new float[Rank];
        for (int r = 0; r < Rank; r++)
        {
            double a = Dot(x, down.AsSpan(r * Width, Width)) / Groups;
            float silu = (float)(a / (1 + Math.Exp(-a)));
            lo[r] = bfloatActivations ? FromBf16(ToBf16(silu)) : silu;
        }

        var mixed = new float[Hidden];
        for (int j = 0; j < Width; j++)
        {
            double gate = Dot(lo, up.AsSpan(j * Rank, Rank));
            mixed[j % Hidden] += (float)(x[j] / (1 + Math.Exp(-gate)) / Groups);
        }
        return (mixed, inject);
    }

    private static float AccurateRmsScale(ReadOnlySpan<float> group)
    {
        double squares = 0;
        foreach (float value in group) squares += (double)value * value;
        return (float)(1 / Math.Sqrt(squares / group.Length + Eps));
    }

    private static float NativeRmsScale(ReadOnlySpan<float> group)
    {
        const int Threads = 256, WarpSize = 32;
        Span<float> threads = stackalloc float[Threads];
        for (int t = 0; t < Threads; t++)
        {
            float squares = 0;
            for (int i = t; i < group.Length; i += Threads)
                squares = MathF.FusedMultiplyAdd(group[i], group[i], squares);
            threads[t] = squares;
        }
        Span<float> warps = stackalloc float[WarpSize];
        warps.Clear();
        for (int w = 0; w < Threads / WarpSize; w++)
            warps[w] = WarpSum(threads.Slice(w * WarpSize, WarpSize));
        float mean = WarpSum(warps) / group.Length + Eps;
        return (float)(1 / Math.Sqrt(mean));
    }

    private static float WarpSum(Span<float> lanes)
    {
        for (int stride = lanes.Length / 2; stride > 0; stride /= 2)
            for (int i = 0; i < stride; i++) lanes[i] += lanes[i + stride];
        return lanes[0];
    }

    private static double Dot(ReadOnlySpan<float> x, ReadOnlySpan<ushort> w)
    {
        double sum = 0;
        for (int i = 0; i < x.Length; i++) sum += (double)x[i] * FromBf16(w[i]);
        return sum;
    }

    private static ushort ToBf16(float x)
    {
        uint bits = BitConverter.SingleToUInt32Bits(x);
        return (ushort)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }

    private static float FromBf16(ushort bits) => BitConverter.UInt32BitsToSingle((uint)bits << 16);
}
