// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaSharedExpertOverlapTests
{
    private const int Hidden = 2048, FeedForward = 512;

    private static bool GenericEnabled => Environment.GetEnvironmentVariable("TS_GGML_CUDA_SHARED_EXPERT_OVERLAP") == "1";
    private static bool LegacyEnabled => Environment.GetEnvironmentVariable("TS_Q4E_CUDA_MOE_OVERLAP") == "1";

    [Fact]
    public void ExecutorAdmissionKeepsTheLegacyOptInScopedAndChecksTheShape()
    {
        var cuda = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        Assert.Equal(GenericEnabled, cuda.TakesSharedExpertDecodeOverlap(16, Hidden, FeedForward, legacyEligible: false));
        Assert.Equal(GenericEnabled || LegacyEnabled, cuda.TakesSharedExpertDecodeOverlap(16, Hidden, FeedForward, legacyEligible: true));
        Assert.False(cuda.TakesSharedExpertDecodeOverlap(8, Hidden, FeedForward, legacyEligible: true));
        Assert.False(cuda.TakesSharedExpertDecodeOverlap(16, Hidden * 2, FeedForward, legacyEligible: true));
        Assert.False(cuda.TakesSharedExpertDecodeOverlap(16, Hidden, FeedForward * 2, legacyEligible: true));
        Assert.False(GgmlGraphExecutor.For(GgmlBackendType.Cpu).TakesSharedExpertDecodeOverlap(16, Hidden, FeedForward, legacyEligible: true));
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(8)]
    [InlineData(16)]
    public void ForkAndJoinMatchSerialExpertAcrossReplays(int rows)
        => CompareWithSerial(GgmlBackendType.Cuda, rows);

    [GgmlFact(BackendType.GgmlCpu)]
    public void UnsupportedBackendKeepsSerialExpert()
        => CompareWithSerial(GgmlBackendType.Cpu, 9);

    private static unsafe void CompareWithSerial(GgmlBackendType backend, int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        var random = new Random(448);
        var x = new float[Hidden * rows];
        var expected = new float[x.Length];
        var actual = new float[x.Length];
        const int weights = Hidden * FeedForward;
        var gate = new ushort[weights];
        var up = new ushort[weights];
        var down = new ushort[weights];
        ushort Weight() => (ushort)((uint)BitConverter.SingleToInt32Bits((random.NextSingle() - 0.5f) * 0.12f) >> 16);
        for (int i = 0; i < weights; i++)
        {
            gate[i] = Weight();
            up[i] = Weight();
            down[i] = Weight();
        }
        long rowBytes = x.LongLength * sizeof(float);
        bool expectFork = backend == GgmlBackendType.Cuda && rows == 16 && CudaDevice.GetDevice(0).ComputeCapabilityMajor == 12
            && (GenericEnabled || LegacyEnabled);

        fixed (ushort* g = gate, u = up, d = down)
        fixed (float* input = x, reference = expected, output = actual)
        {
            using var serial = new GgmlGraph(128, replayable: true);
            using var parallel = new GgmlGraph(128, replayable: true);
            nint gatePointer = (nint)g, upPointer = (nint)u, downPointer = (nint)d;

            int Build(GgmlGraph graph, bool useRegions, nint resultBuffer)
            {
                int inputNode = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, rows], nint.Zero, rowBytes);
                int Matrix(int n, int m, nint data)
                    => graph.Leaf(GgmlLeafRole.Weight, GgmlType.BF16, [n, m], data, weights * sizeof(ushort));
                int wg = Matrix(Hidden, FeedForward, gatePointer);
                int wu = Matrix(Hidden, FeedForward, upPointer);
                int wd = Matrix(FeedForward, Hidden, downPointer);
                int xNode = inputNode;
                for (int layer = 0; layer < 2; layer++)
                {
                    if (useRegions)
                        Assert.Equal(expectFork, graph.FusedBegin((int)GraphFusion.SharedExpertFork, [xNode, wg, wu, wd], [], []));
                    int left = graph.Op(GgmlGraphOp.MulMat, wg, xNode);
                    int right = graph.Op(GgmlGraphOp.MulMat, wu, xNode);
                    int shared = graph.Op(GgmlGraphOp.MulMat, wd, graph.Op(GgmlGraphOp.SwigluSplit, left, right));
                    if (useRegions) graph.FusedEnd([shared]);
                    graph.Effect(shared);

                    // The concurrent region's input is consumed early by the other branch. Its buffers can be
                    // reused before the join in a serial allocator unless the join retains the source explicitly.
                    int routed = graph.Op(GgmlGraphOp.MulMat, wd, graph.Op(GgmlGraphOp.MulMat, wu, xNode));
                    routed = graph.Op(GgmlGraphOp.MulMat, wd, graph.Op(GgmlGraphOp.MulMat, wg, routed));
                    if (useRegions)
                    {
                        Assert.Equal(expectFork, graph.FusedBegin((int)GraphFusion.SharedExpertJoin, [shared, routed, xNode], [], []));
                        shared = graph.Op(GgmlGraphOp.View, [shared], [2, Hidden, rows, 1, 1, Hidden * sizeof(float), 0, 0, 0]);
                        graph.FusedEnd([shared]);
                    }
                    xNode = graph.Op(GgmlGraphOp.Add, routed, shared);
                }
                graph.Output(xNode, resultBuffer, rowBytes);
                return inputNode;
            }

            int serialInput = Build(serial, false, (nint)reference);
            int parallelInput = Build(parallel, true, (nint)output);
            for (int replay = 0; replay < 5; replay++)
            {
                for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() - 0.5f;
                Assert.True(serial.Run([serialInput], [(nint)input], [rowBytes]), GgmlBasicOps.LastNativeError());
                Assert.True(parallel.Run([parallelInput], [(nint)input], [rowBytes]), GgmlBasicOps.LastNativeError());
                for (int i = 0; i < x.Length; i++)
                    Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, 2e-6f);
            }
        }
    }
}
