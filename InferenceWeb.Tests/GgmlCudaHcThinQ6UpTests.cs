// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaHcThinQ6UpTests
{
    private const int InputWidth = 256, OutputWidth = 8192, BlockBytes = 210;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    public unsafe void CheckpointShapeMatchesOrdinaryMatVecAcrossReplays(int tokens)
    {
        string flag = tokens == 1 ? "TS_Q4E_CUDA_THIN_Q6_HC_UP" : "TS_Q4E_CUDA_THIN_Q6_HC_UP_BATCHED";
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        bool expectFusion = device.ComputeCapabilityMajor == 12 && device.ComputeCapabilityMinor == 0;
        using var env = new NativeEnvScope();
        var random = new Random(420);
        var weights = new byte[OutputWidth * BlockBytes];
        random.NextBytes(weights);
        for (int row = 0; row < OutputWidth; row++)
        {
            var scale = (System.Half)(0.00025f * (1 + row % 13));
            BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(row * BlockBytes + 208), BitConverter.HalfToUInt16Bits(scale));
        }

        var input = new float[InputWidth * tokens];
        var expected = new float[OutputWidth * tokens];
        var actual = new float[expected.Length];
        fixed (byte* weightData = weights)
        fixed (float* source = input, expectedOutput = expected, actualOutput = actual)
        {
            nint key = (nint)weightData;
            try
            {
                using var reference = new GgmlGraph(32, replayable: true);
                using var candidate = new GgmlGraph(32, replayable: true);
                env.Set(flag, "0");
                int referenceInput = Build(reference, key, weights.LongLength, (nint)expectedOutput, tokens, false);
                env.Set(flag, "1");
                int candidateInput = Build(candidate, key, weights.LongLength, (nint)actualOutput, tokens, expectFusion);
                for (int run = 0; run < 6; run++)
                {
                    for (int i = 0; i < input.Length; i++)
                    {
                        int token = i / InputWidth;
                        input[i] = run == 1 && token == 0 ? (i % 2 == 0 ? 0f : -0.0f) : (random.NextSingle() - 0.5f) / (1 << token);
                    }
                    Assert.True(reference.Run([referenceInput], [(nint)source], [input.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run([candidateInput], [(nint)source], [input.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())),
                        $"Q6_K projection differs on graph run {run}.");
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(key);
            }
        }
    }

    private static int Build(GgmlGraph graph, nint key, long weightBytes, nint output, int tokens, bool lowered)
    {
        int input = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [InputWidth, tokens], 0, InputWidth * tokens * sizeof(float));
        int weights = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.Q6_K, [InputWidth, OutputWidth], key, weightBytes);
        Assert.Equal(lowered, graph.FusedBegin((int)GraphFusion.HcThinQ6Up, [input, weights], [], []));
        int result = graph.Op(GgmlGraphOp.MulMat, weights, input);
        graph.FusedEnd([result]);
        graph.Output(result, output, OutputWidth * tokens * sizeof(float));
        return input;
    }
}
