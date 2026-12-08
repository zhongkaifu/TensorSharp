// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlGatedDeltaNetSnapshotTests
{
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(1)]
    [InlineData(2)]
    public void CpuPreservesOutputAndSnapshotOrder(int snapshots) => Run(GgmlBackendType.Cpu, snapshots);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(1)]
    [InlineData(2)]
    public void MetalPreservesOutputAndSnapshotOrder(int snapshots) => Run(GgmlBackendType.Metal, snapshots);

    private static unsafe void Run(GgmlBackendType backend, int snapshots)
    {
        const int width = 64, tokens = 3;
        var qk = new float[width * tokens];
        var value = new float[width * tokens];
        for (int t = 0; t < tokens; t++)
        {
            qk[t * width] = 1;
            value[t * width] = t + 1;
        }

        var g = new GraphProgramBuilder(record: true);
        int Input(long[] shape, float[] values) => g.Leaf(GraphLeafRole.Input, GraphFormat.F32, shape, IntPtr.Zero, values.Length * sizeof(float));
        float[] gate = new float[tokens], beta = [1, 1, 1], initial = new float[width * width];
        int q = Input([width, 1, tokens, 1], qk);
        int k = Input([width, 1, tokens, 1], qk);
        int v = Input([width, 1, tokens, 1], value);
        int decay = Input([1, 1, tokens, 1], gate);
        int update = Input([1, 1, tokens, 1], beta);
        int state = Input([width, width, 1, 1], initial);
        int attentionElements = width * tokens;
        int outputElements = attentionElements + width * width * snapshots;
        g.Output(g.Op(GraphOp.GatedDeltaNet, [q, k, v, decay, update, state], [snapshots]), outputElements);

        GgmlBasicOps.EnsureBackendAvailable(backend);
        using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(g.ToProgram(replayable: false, reorder: false));
        fixed (float* pQk = qk, pValue = value, pGate = gate, pBeta = beta, pInitial = initial)
            Assert.True(plan.Run([q, k, v, decay, update, state],
                [(IntPtr)pQk, (IntPtr)pQk, (IntPtr)pValue, (IntPtr)pGate, (IntPtr)pBeta, (IntPtr)pInitial],
                [qk.Length * 4L, qk.Length * 4L, value.Length * 4L, gate.Length * 4L, beta.Length * 4L, initial.Length * 4L]), plan.LastError);

        // Unit q/k and beta replace the first state element with v at every row.
        // GGML returns the final snapshot first, then the preceding state when requested.
        var expected = new float[outputElements];
        for (int t = 0; t < tokens; t++) expected[t * width] = (t + 1) / 8f;
        for (int i = 0; i < snapshots; i++) expected[attentionElements + i * width * width] = tokens - i;
        Assert.Equal(expected, plan.Outputs[0]);
    }
}
