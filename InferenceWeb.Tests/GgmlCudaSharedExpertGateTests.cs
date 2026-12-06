// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaSharedExpertGateTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2048, 16)]
    [InlineData(128, 4)]
    public unsafe void SharedExpertGateMatchesItsUnfusedGraph(int hidden, int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var random = new Random(448);
        float[] Values(int count) => Enumerable.Range(0, count).Select(_ => 0.4f * random.NextSingle() - 0.2f).ToArray();
        float[] routed = Values(hidden * rows), shared = Values(hidden * rows), x = Values(hidden * rows);
        float[] weight = Values(hidden), separateOutput = new float[x.Length], fusedOutput = new float[x.Length];
        long rowsBytes = x.LongLength * sizeof(float), weightBytes = weight.LongLength * sizeof(float);
        long[] inputBytes = [rowsBytes, rowsBytes, rowsBytes, weightBytes];
        bool expectFusion = hidden == 2048 && Environment.GetEnvironmentVariable("TS_GGML_CUDA_SHARED_EXPERT_GATE") == "1";

        using var separate = new GgmlGraph(32, replayable: true);
        using var fused = new GgmlGraph(32, replayable: true);
        int[] Build(GgmlGraph graph, bool region, out int output)
        {
            int Input(int tokenRows, long bytes)
                => graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, new long[] { hidden, tokenRows }, IntPtr.Zero, bytes);
            int r = Input(rows, rowsBytes), s = Input(rows, rowsBytes), v = Input(rows, rowsBytes), w = Input(1, weightBytes);
            int[] inputs = [r, s, v, w];
            if (region)
                Assert.Equal(expectFusion, graph.FusedBegin((int)GraphFusion.SharedExpertGate, inputs, default, default));
            int sigmoid = graph.Op(GgmlGraphOp.Sigmoid, graph.Op(GgmlGraphOp.MulMat, w, v));
            output = graph.Op(GgmlGraphOp.Add, r, graph.Op(GgmlGraphOp.Mul, s, sigmoid));
            if (region) graph.FusedEnd(stackalloc[] { output });
            return inputs;
        }

        int[] separateInputs = Build(separate, false, out int separateResult);
        int[] fusedInputs = Build(fused, true, out int fusedResult);
        fixed (float* r = routed, s = shared, v = x, w = weight, a = separateOutput, b = fusedOutput)
        {
            nint[] data = [(nint)r, (nint)s, (nint)v, (nint)w];
            separate.Output(separateResult, (nint)a, rowsBytes);
            fused.Output(fusedResult, (nint)b, rowsBytes);
            for (int run = 0; run < 4; run++)
            {
                Assert.True(separate.Run(separateInputs, data, inputBytes), GgmlBasicOps.LastNativeError());
                Assert.True(fused.Run(fusedInputs, data, inputBytes), GgmlBasicOps.LastNativeError());
                for (int i = 0; i < fusedOutput.Length; i++)
                    Assert.InRange(MathF.Abs(separateOutput[i] - fusedOutput[i]), 0f, 2e-6f);
                for (int i = 0; i < x.Length; i++) x[i] *= -0.8f;
            }
        }
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1, true)]
    [InlineData(1, false)]
    [InlineData(2, true)]
    public unsafe void ExactC1GatePreservesMmvfAndOrderedJoin(int rows, bool c1Region)
    {
        const int hidden = 2048;
        const string flag = "TS_GGML_CUDA_C1_SHARED_EXPERT_GATE";
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        bool admitted = c1Region && rows == 1 && CudaDevice.GetDeviceCount() == 1
            && device.ComputeCapabilityMajor == 12 && device.ComputeCapabilityMinor == 0;
        using var env = new NativeEnvScope();
        env.Set("TS_GGML_CUDA_SHARED_EXPERT_GATE", "0");
        var random = new Random(4479);
        var routed = new float[hidden * rows];
        var shared = new float[routed.Length];
        var activation = new float[routed.Length];
        var expected = new float[routed.Length];
        var actual = new float[routed.Length];
        float[] weight = Enumerable.Range(0, hidden).Select(_ => random.NextSingle() - 0.5f).ToArray();
        long rowBytes = routed.LongLength * sizeof(float);
        long weightBytes = weight.LongLength * sizeof(float);

        int[] Build(GgmlGraph graph, nint weightKey, nint output, bool expectFused)
        {
            graph.MarkBackendFusions();
            int Input() => graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [hidden, rows], 0, rowBytes);
            int r = Input(), s = Input(), x = Input();
            int w = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [hidden, 1], weightKey, weightBytes);
            Assert.Equal(expectFused, graph.FusedBegin((int)GraphFusion.SharedExpertGate, [r, s, x, w], c1Region ? [1] : [], []));
            int gate = graph.Op(GgmlGraphOp.Sigmoid, graph.Op(GgmlGraphOp.MulMat, w, x));
            int joined = graph.Op(GgmlGraphOp.Add, r, graph.Op(GgmlGraphOp.Mul, s, gate));
            graph.FusedEnd([joined]);
            graph.Output(joined, output, rowBytes);
            return [r, s, x];
        }

        fixed (float* r = routed, s = shared, x = activation, w = weight, a = expected, b = actual)
        {
            nint weightKey = (nint)w;
            try
            {
                using var reference = new GgmlGraph(32, replayable: true);
                using var candidate = new GgmlGraph(32, replayable: true);
                env.Set(flag, "0");
                int[] referenceInputs = Build(reference, weightKey, (nint)a, false);
                env.Set(flag, "1");
                int[] candidateInputs = Build(candidate, weightKey, (nint)b, admitted);
                nint[] values = [(nint)r, (nint)s, (nint)x];
                long[] sizes = [rowBytes, rowBytes, rowBytes];
                foreach (float amplitude in new[] { 1f, -0.001f, -16f, 64f, 0f })
                {
                    for (int i = 0; i < routed.Length; i++)
                    {
                        activation[i] = amplitude * (random.NextSingle() - 0.5f);
                        routed[i] = random.NextSingle() - 0.5f;
                        shared[i] = random.NextSingle() - 0.5f;
                    }
                    routed[0] = -0.0f;
                    shared[0] = +0.0f;
                    Assert.True(reference.Run(referenceInputs, values, sizes), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run(candidateInputs, values, sizes), GgmlBasicOps.LastNativeError());
                    Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())),
                        $"Shared expert gate changed output bits at amplitude {amplitude} for {rows} rows.");
                }
                Assert.Equal(admitted ? 3L : 0L, reference.Census()[1] - candidate.Census()[1]);
            }
            finally { GgmlBasicOps.InvalidateHostBuffer(weightKey); }
        }
    }
}
