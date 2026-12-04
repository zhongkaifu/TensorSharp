// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace InferenceWeb.Tests;

public sealed class GgmlPrefillRowJoinTests
{
    [GgmlFact(BackendType.GgmlCuda)]
    public void CudaJoinsUnequalLengthsInSequenceOrder()
    {
        Verify(GgmlBackendType.Cuda, width: 259, sequences: 7, expectedRegions: 1);
        Verify(GgmlBackendType.Cuda, width: 260, sequences: 16, expectedRegions: 1);
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void CpuRunsTheOriginalConcatOps()
        => Verify(GgmlBackendType.Cpu, width: 260, sequences: 16, expectedRegions: 0);

    private static void Verify(GgmlBackendType backend, int width, int sequences, int expectedRegions)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        int[] counts = Enumerable.Range(0, sequences).Select(i => 1 + (i * 7 + 3) % 23).ToArray();
        int rows = counts.Sum();
        var data = new float[width * rows];
        var expected = new float[data.Length];
        var g = new GraphProgramBuilder(record: true);
        int input = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, rows], IntPtr.Zero, data.LongLength * sizeof(float));
        int[] parts = new int[sequences];
        long pitch = width * sizeof(float);
        int row = 0;
        for (int i = 0; i < sequences; i++)
        {
            int view = g.Op(GraphOp.View, [input], [2, width, counts[i], 1, 1, pitch, 0, 0, row * pitch]);
            // Materialize each input separately so the test checks device allocation lifetimes for late sources.
            parts[i] = g.Op(GraphOp.Scale, [view], default, [i + 1]);
            row += counts[i];
        }
        g.BeginFused(GraphFusion.PrefillRowJoin, parts);
        int joined = parts[0];
        foreach (int part in parts.AsSpan(1)) joined = g.Op(GraphOp.Concat, [joined, part], [1]);
        g.EndFused([joined]);
        int output = g.Output(joined, data.LongLength);
        GraphProgram program = g.ToProgram(replayable: false, reorder: false);

        var pin = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            for (int run = 0; run < 2; run++)
            {
                using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(program);
                Assert.Equal(expectedRegions, GgmlGraphExecutor.ServedRegions(plan));
                int offset = 0;
                for (int i = 0; i < sequences; i++)
                {
                    for (int k = 0; k < width * counts[i]; k++, offset++)
                    {
                        data[offset] = offset + run * 100;
                        expected[offset] = data[offset] * (i + 1);
                    }
                }
                Assert.True(plan.Run([input], [pin.AddrOfPinnedObject()], [data.LongLength * sizeof(float)]), plan.LastError);
                Assert.Equal(expected, plan.Outputs[output]);
            }
        }
        finally
        {
            pin.Free();
        }
    }
}
