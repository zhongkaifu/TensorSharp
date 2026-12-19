// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaSharedPrefillBf16Tests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(256)]
    [InlineData(16)]
    public unsafe void ProjectionsKeepTheirValuesWithSharedActivation(int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int inner = 256, outputWidth = 256;
        var random = new Random(176);
        var inputs = new float[inner * rows];
        var weightsA = new ushort[inner * outputWidth];
        var weightsB = new ushort[inner * outputWidth];
        for (int i = 0; i < inputs.Length; ++i)
            inputs[i] = random.NextSingle() - 0.5f;
        for (int i = 0; i < weightsA.Length; ++i)
        {
            weightsA[i] = (ushort)(BitConverter.SingleToUInt32Bits(random.NextSingle() - 0.5f) >> 16);
            weightsB[i] = (ushort)(BitConverter.SingleToUInt32Bits(random.NextSingle() - 0.5f) >> 16);
        }

        using var environment = new NativeEnvScope();
        environment.Set("GGML_CUDA_CUBLAS_COMPUTE_TYPE", null);
        fixed (float* x = inputs)
        fixed (ushort* a = weightsA, b = weightsB)
        {
            try
            {
                environment.Set("TS_GGML_CUDA_SHARE_PREFILL_BF16_CAST", "0");
                var baseline = Run((nint)x, (nint)a, (nint)b, rows, inner, outputWidth);
                environment.Set("TS_GGML_CUDA_SHARE_PREFILL_BF16_CAST", "1");
                var candidate = Run((nint)x, (nint)a, (nint)b, rows, inner, outputWidth);
                Assert.Equal(baseline.A, candidate.A);
                Assert.Equal(baseline.B, candidate.B);
                long added = rows >= 128 && CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 1L : 0L;
                Assert.Equal(added, candidate.Nodes - baseline.Nodes);
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer((nint)a);
                GgmlBasicOps.InvalidateHostBuffer((nint)b);
            }
        }
    }

    internal static unsafe (float[] A, float[] B, long Nodes) Run(nint input, nint a, nint b, int rows, int inner, int outputWidth)
    {
        var outputA = new float[rows * outputWidth];
        var outputB = new float[outputA.Length];
        using var graph = new GgmlGraph(48);
        long inputBytes = (long)inner * rows * sizeof(float);
        long weightBytes = (long)inner * outputWidth * sizeof(ushort);
        long outputBytes = outputA.LongLength * sizeof(float);
        int x = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [inner, rows], 0, inputBytes);
        int wa = graph.Leaf(GgmlLeafRole.Weight, GgmlType.BF16, [inner, outputWidth], a, weightBytes);
        int wb = graph.Leaf(GgmlLeafRole.Weight, GgmlType.BF16, [inner, outputWidth], b, weightBytes);
        fixed (float* ya = outputA, yb = outputB)
        {
            graph.Output(graph.Op(GgmlGraphOp.MulMat, wa, x), (nint)ya, outputBytes);
            graph.Output(graph.Op(GgmlGraphOp.MulMat, wb, x), (nint)yb, outputBytes);
            Assert.True(graph.Run([x], [input], [inputBytes]), GgmlBasicOps.LastNativeError());
        }
        return (outputA, outputB, graph.Census()[1]);
    }
}
