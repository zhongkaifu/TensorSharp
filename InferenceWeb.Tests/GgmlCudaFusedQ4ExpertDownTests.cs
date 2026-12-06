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

public sealed class GgmlCudaFusedQ4ExpertDownTests
{
    private const string Flag = "TS_GGML_CUDA_FUSED_Q4_EXPERT_DOWN";
    private const int Inner = 512, Hidden = 2048, Experts = 256, Routes = 8;
    private const int Q4BlockBytes = 144;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1, 8)]
    [InlineData(2, 256)]
    [InlineData(4, 256)]
    [InlineData(5, 256)]
    public unsafe void MatchesOrderedGgmlReductionWithChangingRoutes(int rows, int idsPitch)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        bool expectFusion = rows <= 2 && CudaDevice.GetDeviceCount() == 1 && device.ComputeCapabilityMajor == 12
            && device.ComputeCapabilityMinor == 0;
        using var env = new NativeEnvScope();
        var rng = new Random(1407);
        var stacked = new byte[Inner / 256 * Hidden * Experts * Q4BlockBytes];
        rng.NextBytes(stacked);
        for (int block = 0; block < stacked.Length / Q4BlockBytes; ++block)
        {
            WriteScale(stacked, block * Q4BlockBytes, (System.Half)(0.00025f * (1 + block % 13)));
            WriteScale(stacked, block * Q4BlockBytes + sizeof(ushort), (System.Half)(0.0005f * (1 + block % 5)));
        }

        var gate = new float[Inner * Routes * rows];
        var up = new float[gate.Length];
        var ids = new int[idsPitch * rows];
        var routingWeights = new float[Routes * rows];
        var expected = new float[Hidden * rows];
        var actual = new float[expected.Length];
        fixed (byte* data = stacked)
        fixed (int* selection = ids)
        fixed (float* gateInput = gate, upInput = up, routeInput = routingWeights, referenceResult = expected, result = actual)
        {
            var weightKey = (nint)data;
            try
            {
                using var reference = new GgmlGraph(128, replayable: true);
                using var candidate = new GgmlGraph(128, replayable: true);
                env.Set(Flag, "0");
                int[] referenceInputs = Build(reference, rows, idsPitch, weightKey, stacked.LongLength, (nint)referenceResult, false);
                env.Set(Flag, "1");
                int[] candidateInputs = Build(candidate, rows, idsPitch, weightKey, stacked.LongLength, (nint)result, expectFusion);
                nint[] pointers = [(nint)gateInput, (nint)upInput, (nint)selection, (nint)routeInput];
                long[] bytes = [gate.LongLength * sizeof(float), up.LongLength * sizeof(float),
                    ids.LongLength * sizeof(int), routingWeights.LongLength * sizeof(float)];
                for (int replay = 0; replay < 4; ++replay)
                {
                    FillInputs(gate, up, ids, routingWeights, rows, idsPitch, rng, replay);
                    Assert.True(reference.Run(referenceInputs, pointers, bytes), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run(candidateInputs, pointers, bytes), GgmlBasicOps.LastNativeError());
                    Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())),
                        $"Fused Q4_K expert down differs from the original graph at width {rows}, replay {replay}.");
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(weightKey);
            }
        }
    }

    private static int[] Build(GgmlGraph graph, int rows, int idsPitch, nint expertBytes, long expertSize, nint outputBuffer, bool lowered)
    {
        graph.MarkBackendFusions();
        int gate = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Inner, Routes, rows], 0, Inner * Routes * rows * sizeof(float));
        int up = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Inner, Routes, rows], 0, Inner * Routes * rows * sizeof(float));
        int idInput = graph.Leaf(GgmlLeafRole.Input, GgmlType.I32, [idsPitch, rows], 0, idsPitch * rows * sizeof(int));
        int ids = graph.Op(GgmlGraphOp.View, [idInput], [2, Routes, rows, 1, 1, idsPitch * sizeof(int), 0, 0, 0]);
        int weights = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [1, Routes, rows], 0, Routes * rows * sizeof(float));
        int experts = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.Q4_K, [Inner, Hidden, Experts], expertBytes, expertSize);
        int activation = graph.Op(GgmlGraphOp.SwigluSplit, gate, up);
        int down = graph.Op(GgmlGraphOp.MulMatId, experts, activation, ids);
        Assert.Equal(lowered, graph.FusedBegin((int)GraphFusion.MoeWeightedReduce, [down, weights], [1], []));
        int weighted = graph.Op(GgmlGraphOp.Mul, down, weights);
        Span<int> slices = stackalloc int[Routes];
        for (int route = 0; route < Routes; ++route)
        {
            slices[route] = graph.Op(GgmlGraphOp.View, [weighted],
                [2, Hidden, rows, 1, 1, Hidden * Routes * sizeof(float), 0, 0, Hidden * sizeof(float) * route]);
            graph.Effect(slices[route]);
        }
        int sum = slices[0];
        for (int route = 1; route < Routes; ++route)
            sum = graph.Op(GgmlGraphOp.Add, sum, slices[route]);
        graph.Effect(sum);
        int output = graph.Op(GgmlGraphOp.Cont, sum);
        graph.FusedEnd([output]);
        graph.Output(output, outputBuffer, Hidden * rows * sizeof(float));
        return [gate, up, idInput, weights];
    }

    private static void FillInputs(float[] gate, float[] up, int[] ids, float[] weights, int rows, int idsPitch, Random rng, int replay)
    {
        for (int i = 0; i < gate.Length; ++i)
        {
            gate[i] = rng.NextSingle() - 0.5f;
            up[i] = rng.NextSingle() - 0.5f;
        }
        Array.Fill(ids, -1);
        for (int token = 0; token < rows; ++token)
        {
            for (int route = 0; route < Routes; ++route)
            {
                int tokenShift = replay switch { 0 => 0, 1 => token * 4, _ => token * Routes };
                ids[token * idsPitch + route] = (255 - route - tokenShift - replay * 43) & (Experts - 1);
                weights[token * Routes + route] = rng.NextSingle() / Routes;
            }
        }
        // Also quantize a whole zero block, including activations with both zero encodings.
        Array.Clear(up, replay * 32, 32);
        up[replay * 32] = -0.0f;
    }

    private static void WriteScale(byte[] data, int offset, System.Half value)
        => BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(offset, sizeof(ushort)), BitConverter.HalfToUInt16Bits(value));
}
