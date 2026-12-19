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
    private const string VerifyFlag = "TS_GGML_CUDA_FUSED_VERIFY_EXPERT_DOWN";
    private const string GateUpFlag = "TS_GGML_CUDA_C1_IQ4_GATE_UP";
    private const int Inner = 512, Hidden = 2048, Experts = 256, Routes = 8;
    private const int Q4BlockBytes = 144;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1, 8)]
    [InlineData(2, 256)]
    [InlineData(4, 256)]
    [InlineData(5, 256)]
    public void MatchesOrderedGgmlReductionWithChangingRoutes(int rows, int idsPitch)
        => CheckOrderedGgmlReduction(rows, idsPitch, verify: false);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(8)]
    [InlineData(9)]
    public void VerifyWidthsMatchOrderedGgmlReductionWithChangingRoutes(int rows)
        => CheckOrderedGgmlReduction(rows, Experts, verify: true);

    private static unsafe void CheckOrderedGgmlReduction(int rows, int idsPitch, bool verify)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        bool supportedWidth = verify ? rows is >= 2 and <= 8 : rows <= 2;
        // The fused kernel serves a one-device context on any machine (the native gate is a live multi-device configuration,
        // not the GPUs the machine has).
        bool expectFusion = supportedWidth && device.ComputeCapabilityMajor == 12 && device.ComputeCapabilityMinor == 0;
        string flag = verify ? VerifyFlag : Flag;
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
                env.Set(flag, "0");
                int[] referenceInputs = Build(reference, rows, idsPitch, weightKey, stacked.LongLength, (nint)referenceResult, false,
                    verify: verify);
                env.Set(flag, "1");
                int[] candidateInputs = Build(candidate, rows, idsPitch, weightKey, stacked.LongLength, (nint)result, expectFusion,
                    verify: verify);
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

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1)]
    [InlineData(2)]
    public unsafe void Iq4GateUpMatchesGgmlBeforeOrderedReduction(int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        CudaDevice device = CudaDevice.GetDevice(0);
        bool expectFusion = device.ComputeCapabilityMajor == 12 && device.ComputeCapabilityMinor == 0;
        using var env = new NativeEnvScope();
        var rng = new Random(3269);
        const int iq4BlockBytes = 136, idsPitch = Experts;

        byte[] MakeWeights(int blocks, int blockBytes, bool secondScale)
        {
            var data = new byte[blocks * blockBytes];
            rng.NextBytes(data);
            for (int block = 0; block < blocks; block++)
            {
                WriteScale(data, block * blockBytes, (System.Half)(0.000007f * (1 + block % 13)));
                if (secondScale) WriteScale(data, block * blockBytes + sizeof(ushort), (System.Half)(0.000009f * (1 + block % 5)));
            }
            return data;
        }

        byte[] gate = MakeWeights(Hidden / 256 * Inner * Experts, iq4BlockBytes, false);
        byte[] up = MakeWeights(Hidden / 256 * Inner * Experts, iq4BlockBytes, false);
        byte[] down = MakeWeights(Inner / 256 * Hidden * Experts, Q4BlockBytes, true);
        var activation = new float[Hidden * rows];
        var ids = new int[idsPitch * rows];
        var routingWeights = new float[Routes * rows];
        var expected = new float[Hidden * rows];
        var actual = new float[expected.Length];
        fixed (byte* gateData = gate, upData = up, downData = down)
        fixed (int* selection = ids)
        fixed (float* x = activation, routeInput = routingWeights, referenceResult = expected, result = actual)
        {
            nint gateKey = (nint)gateData, upKey = (nint)upData, downKey = (nint)downData;
            try
            {
                using var reference = new GgmlGraph(128, replayable: true);
                using var candidate = new GgmlGraph(128, replayable: true);
                env.Set(Flag, "1");
                env.Set(GateUpFlag, "0");
                int[] referenceInputs = Build(reference, rows, idsPitch, downKey, down.LongLength, (nint)referenceResult, expectFusion,
                    gateKey, upKey, gate.LongLength);
                env.Set(GateUpFlag, "1");
                int[] candidateInputs = Build(candidate, rows, idsPitch, downKey, down.LongLength, (nint)result, expectFusion,
                    gateKey, upKey, gate.LongLength);
                nint[] pointers = [(nint)x, (nint)selection, (nint)routeInput];
                long[] bytes = [activation.LongLength * sizeof(float), ids.LongLength * sizeof(int), routingWeights.LongLength * sizeof(float)];
                for (int replay = 0; replay < 4; replay++)
                {
                    for (int i = 0; i < activation.Length; i++) activation[i] = rng.NextSingle() - 0.5f;
                    Array.Clear(activation, replay * 32, 32);
                    activation[replay * 32] = -0.0f;
                    Array.Fill(ids, -1);
                    for (int token = 0; token < rows; token++)
                        for (int route = 0; route < Routes; route++)
                        {
                            ids[token * idsPitch + route] = (route + replay * 51 + token * 4) % Experts;
                            routingWeights[token * Routes + route] = rng.NextSingle() / Routes;
                        }
                    Assert.True(reference.Run(referenceInputs, pointers, bytes), GgmlBasicOps.LastNativeError());
                    Assert.True(candidate.Run(candidateInputs, pointers, bytes), GgmlBasicOps.LastNativeError());
                    Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())),
                        $"IQ4_XS gate/up changed the ordered expert output at width {rows}, replay {replay}.");
                    if (replay == 0)
                        Assert.Equal(expectFusion && rows == 1 ? 1L : 0L, reference.Census()[1] - candidate.Census()[1]);
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(gateKey);
                GgmlBasicOps.InvalidateHostBuffer(upKey);
                GgmlBasicOps.InvalidateHostBuffer(downKey);
            }
        }
    }

    private static int[] Build(GgmlGraph graph, int rows, int idsPitch, nint expertBytes, long expertSize, nint outputBuffer, bool lowered,
        nint gateKey = 0, nint upKey = 0, long gateUpBytes = 0, bool verify = false)
    {
        graph.MarkBackendFusions();
        int idInput = graph.Leaf(GgmlLeafRole.Input, GgmlType.I32, [idsPitch, rows], 0, idsPitch * rows * sizeof(int));
        int ids = graph.Op(GgmlGraphOp.View, [idInput], [2, Routes, rows, 1, 1, idsPitch * sizeof(int), 0, 0, 0]);
        int weights = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [1, Routes, rows], 0, Routes * rows * sizeof(float));
        int experts = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.Q4_K, [Inner, Hidden, Experts], expertBytes, expertSize);
        int activation;
        int[] inputNodes;
        if (gateKey != 0)
        {
            int x = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, 1, rows], 0, Hidden * rows * sizeof(float));
            int gateStack = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.IQ4_XS, [Hidden, Inner, Experts], gateKey, gateUpBytes);
            int upStack = graph.Leaf(GgmlLeafRole.Weight, (int)GgmlTensorType.IQ4_XS, [Hidden, Inner, Experts], upKey, gateUpBytes);
            int projectedGate = graph.Op(GgmlGraphOp.MulMatId, gateStack, x, ids);
            int projectedUp = graph.Op(GgmlGraphOp.MulMatId, upStack, x, ids);
            activation = graph.Op(GgmlGraphOp.SwigluSplit, projectedGate, projectedUp);
            inputNodes = [x, idInput, weights];
        }
        else
        {
            int gate = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Inner, Routes, rows], 0, Inner * Routes * rows * sizeof(float));
            int up = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Inner, Routes, rows], 0, Inner * Routes * rows * sizeof(float));
            activation = graph.Op(GgmlGraphOp.SwigluSplit, gate, up);
            inputNodes = [gate, up, idInput, weights];
        }
        int down = graph.Op(GgmlGraphOp.MulMatId, experts, activation, ids);
        Assert.Equal(lowered, graph.FusedBegin((int)GraphFusion.MoeWeightedReduce, [down, weights], [verify ? 2 : 1], []));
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
        return inputNodes;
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
