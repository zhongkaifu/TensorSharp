// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using TensorSharp;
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
}
