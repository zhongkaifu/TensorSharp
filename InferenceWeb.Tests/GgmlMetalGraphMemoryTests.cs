// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.GGML;

namespace InferenceWeb.Tests;

/// <summary>
/// The graphs' intermediates on ggml_metal start at whole 128-byte cache lines. ggml-metal's own buffers align them to 32 bytes, so
/// one small result (a prompt's row scales, its picks) shifted everything behind it, and a matrix product whose output starts 32
/// bytes off a line takes up to 1.4 times as long (M5 Pro): prompts of some lengths ran a tenth slower than their neighbours.
/// </summary>
public sealed class GgmlMetalGraphMemoryTests
{
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void ResultsStartAtWholeCacheLines(bool replayable)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        // results of 32, 64, 96, ... bytes, all of them alive until the last one is read
        const int count = 9;
        float[] x = Enumerable.Range(0, 8 * count).Select(i => (float)i).ToArray(), y = new float[8];
        using var graph = new GgmlGraph(96, replayable);
        int input = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [x.Length], 0, 0);
        int[] parts = Enumerable.Range(1, count).Select(n =>
            graph.Op(GgmlGraphOp.Scale, [graph.Op(GgmlGraphOp.View, [input], [1, 8 * n, 1, 1, 1, 0, 0, 0, 0])], default, [(float)n])).ToArray();
        int sum = graph.Op(GgmlGraphOp.View, [parts[0]], [1, 8, 1, 1, 1, 0, 0, 0, 0]);
        for (int n = 1; n < count; n++) sum = graph.Op(GgmlGraphOp.Add, [sum, graph.Op(GgmlGraphOp.View, [parts[n]], [1, 8, 1, 1, 1, 0, 0, 0, 32 * n])]);
        fixed (float* from = x, to = y)
        {
            graph.Output(sum, (nint)to, y.Length * sizeof(float));
            Assert.True(graph.Run([input], [(nint)from], [x.Length * sizeof(float)]), GgmlBasicOps.LastNativeError());
        }
        for (int i = 0; i < y.Length; i++) Assert.Equal(Enumerable.Range(1, count).Sum(n => (float)n * (8 * (n - 1) + i)), y[i]);
        long[] census = graph.Census();
        Assert.True(census[1] >= 2 * count - 1);
        Assert.Equal(0, census[7]);
    }
}
