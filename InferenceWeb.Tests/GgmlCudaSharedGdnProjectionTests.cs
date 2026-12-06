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

public sealed class GgmlCudaSharedGdnProjectionTests
{
    private const string Flag = "TS_Q4E_CUDA_SHARE_GDN_ACTIVATION";
    private const string MatvecFlag = "TS_Q4E_CUDA_GDN_Q5_MATVEC";
    private const int Hidden = 2048, QkvChannels = 12288, BetaChannels = 64;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void PackedQ5AndQ8ProductsMatchSeparateCudaMatvecsOnReplay(bool specializedMatvec)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        bool expectFusion = device.ComputeCapabilityMajor == 12 && device.ComputeCapabilityMinor == 0;
        using var env = new NativeEnvScope();
        var random = new Random(737);
        byte[] q5 = MakeWeights(random, Hidden / 256 * QkvChannels, 176, hasMinimum: true);
        byte[] q8 = MakeWeights(random, Hidden / 32 * BetaChannels, 34, hasMinimum: false);
        var input = new float[Hidden];
        var expected = new float[QkvChannels + BetaChannels];
        var actual = new float[expected.Length];

        fixed (byte* q5Data = q5, q8Data = q8)
        fixed (float* source = input, referenceResult = expected, candidateResult = actual)
        {
            nint q5Key = (nint)q5Data, q8Key = (nint)q8Data;
            try
            {
                using var reference = new GgmlGraph(64, replayable: true);
                using var candidate = new GgmlGraph(64, replayable: true);
                env.Set(Flag, "0");
                env.Set(MatvecFlag, "0");
                int referenceInput = Build(reference, q5Key, q5.LongLength, q8Key, q8.LongLength, (nint)referenceResult, false);
                env.Set(specializedMatvec ? MatvecFlag : Flag, "1");
                int candidateInput = Build(candidate, q5Key, q5.LongLength, q8Key, q8.LongLength, (nint)candidateResult, expectFusion);
                for (int run = 0; run < 5; run++)
                {
                    for (int i = 0; i < input.Length; i++)
                        input[i] = run == 1 ? (i % 2 == 0 ? 0f : -0.0f) : random.NextSingle() - 0.5f;
                    Assert.True(reference.Run([referenceInput], [(nint)source], [Hidden * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run([candidateInput], [(nint)source], [Hidden * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())),
                        $"Shared Q8_1 activation differs from two packed products on graph run {run}.");
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(q5Key);
                GgmlBasicOps.InvalidateHostBuffer(q8Key);
            }
        }
    }

    private static int Build(GgmlGraph graph, nint q5, long q5Bytes, nint q8, long q8Bytes, nint output, bool lowered)
    {
        int input = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, 1], 0, Hidden * sizeof(float));
        int qkv = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.Q5_K, [Hidden, QkvChannels], q5, q5Bytes);
        int beta = graph.Leaf(GgmlLeafRole.Weight, GgmlType.Q8_0, [Hidden, BetaChannels], q8, q8Bytes);
        Assert.Equal(lowered, graph.FusedBegin((int)GraphFusion.SharedGdnDecodeProjections, [input, qkv, beta], [], []));
        int qkvProduct = graph.Op(GgmlGraphOp.MulMat, qkv, input);
        int betaProduct = graph.Op(GgmlGraphOp.MulMat, beta, input);
        graph.FusedEnd([qkvProduct, betaProduct]);
        graph.Output(qkvProduct, output, QkvChannels * sizeof(float));
        graph.Output(betaProduct, output + QkvChannels * sizeof(float), BetaChannels * sizeof(float));
        return input;
    }

    private static byte[] MakeWeights(Random random, int blocks, int blockBytes, bool hasMinimum)
    {
        var weights = new byte[blocks * blockBytes];
        random.NextBytes(weights);
        for (int block = 0; block < blocks; block++)
        {
            int offset = block * blockBytes;
            var scale = (System.Half)(0.0005f * (1 + block % 7));
            BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(offset), BitConverter.HalfToUInt16Bits(scale));
            if (hasMinimum)
                BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(offset + sizeof(ushort)), BitConverter.HalfToUInt16Bits((System.Half)0.0002f));
        }
        return weights;
    }
}
