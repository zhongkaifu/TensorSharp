// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Buffers.Binary;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaQ6GreedyScreenTests
{
    private const int Hidden = 2048, Vocab = 248320, BlockBytes = 210;
    private const string Flag = "TS_GGML_CUDA_Q6_GREEDY_SCREEN";

    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void ScreenedHeadKeepsOrderedGreedyIdsIncludingDenseFallback()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        long bytes = GgmlBasicOps.Q6GreedyScreenBytes();
        // One-device contexts on any machine: the native gate is a live multi-device configuration, not the GPU count.
        bool supported = device.ComputeCapabilityMajor == 12 && device.ComputeCapabilityMinor == 0;
        if (!supported)
        {
            Assert.Equal(0, bytes);
            return;
        }

        Assert.True(bytes > 0);
        using var env = new NativeEnvScope();
        var rng = new Random(829);
        var raw = new byte[Vocab * (Hidden / 256) * BlockBytes];
        var packed = new byte[checked((int)bytes)];
        var activation = new float[Hidden];
        rng.NextBytes(raw);
        for (int block = 0; block < raw.Length / BlockBytes; block++)
        {
            var scale = (System.Half)(0.001f * (1 + block % 11));
            BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(block * BlockBytes + 208), BitConverter.HalfToUInt16Bits(scale));
        }
        float expected = -1f, actual = -1f;
        fixed (byte* weight = raw, plane = packed)
        fixed (float* x = activation)
        {
            nint rawKey = (nint)weight, packedKey = (nint)plane;
            try
            {
                Assert.True(GgmlBasicOps.PackQ6GreedyScreen(rawKey, raw.Length, packedKey, bytes));
                using var reference = new GgmlGraph(32, replayable: true);
                using var candidate = new GgmlGraph(32, replayable: true);
                env.Set(Flag, "0");
                int referenceInput = Build(reference, rawKey, raw.Length, packedKey, bytes, (nint)(&expected), false);
                env.Set(Flag, "1");
                int candidateInput = Build(candidate, rawKey, raw.Length, packedKey, bytes, (nint)(&actual), true);
                for (int replay = 0; replay < 3; replay++)
                {
                    for (int i = 0; i < activation.Length; i++)
                        activation[i] = replay == 1 ? 0f : rng.NextSingle() - 0.5f;
                    Assert.True(reference.Run([referenceInput], [(nint)x], [Hidden * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run([candidateInput], [(nint)x], [Hidden * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    Assert.Equal(expected, actual);
                    if (replay == 1) Assert.Equal(0f, actual);
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(rawKey);
                GgmlBasicOps.InvalidateHostBuffer(packedKey);
            }
        }
    }

    private static int Build(GgmlGraph graph, nint raw, long rawBytes, nint packed, long packedBytes, nint result, bool served)
    {
        int input = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, 1], 0, Hidden * sizeof(float));
        int weight = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.Q6_K, [Hidden, Vocab], raw, rawBytes);
        int plane = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.I8, [packedBytes], packed, packedBytes);
        int logits = graph.Op(GgmlGraphOp.MulMat, weight, input);
        Assert.Equal(served, graph.FusedBegin((int)GraphFusion.Q6ScreenedGreedy, [logits, plane], [], []));
        int id = graph.Op(GgmlGraphOp.TopK, [logits], [1, 1]);
        graph.FusedEnd([id]);
        graph.Output(graph.Op(GgmlGraphOp.Cont, id), result, sizeof(float));
        return input;
    }
}
