// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's nodes for the small stages of a DFlash2 drafter's block (tsg_metal_draft.h): the dynamic grouped convolution
/// (GraphFusion.DFlashConv), whose bits are those of the ops it stands for, and the greedy walk through the candidates
/// (GraphFusion.DFlashSelectorWalk). The regions' own ops return NaN here, so a region that was not served fails.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalDraftStepTests(ITestOutputHelper output)
{
    private const long F = sizeof(float);

    private static float[] Normal(Random random, int count, double scale = 1)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++)
            values[i] = (float)(scale * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        return values;
    }

    /// <summary>The region's results over these inputs (F32, each of its own shape).</summary>
    private static float[][] Run(GraphFusion kind, long[] ip, (float[] Values, long[] Shape)[] inputs, params long[][] results)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        Assert.NotEqual(0, GgmlMetalStepKernels.Parts & GgmlMetalStepKernels.Draft);
        var g = new GraphProgramBuilder(record: true);
        int[] nodes = inputs.Select(i => g.Leaf(GraphLeafRole.Input, GraphFormat.F32, i.Shape, IntPtr.Zero, F * i.Values.Length)).ToArray();
        g.BeginFused(kind, nodes, ip);
        int none = g.Op(GraphOp.Scale, [nodes[0]], [], [float.NaN]);
        int[] nodesOut = results.Select(shape =>
        {
            long n = shape.Aggregate(1L, (a, b) => a * b);
            return g.Op(GraphOp.Cont, g.Op(GraphOp.View, [none], [1, n, 1, 1, 1, 0, 0, 0, 0]));
        }).ToArray();
        g.EndFused(nodesOut);
        for (int i = 0; i < results.Length; i++) g.Output(nodesOut[i], results[i].Aggregate(1L, (a, b) => a * b));
        using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
        GCHandle[] pins = inputs.Select(i => GCHandle.Alloc(i.Values, GCHandleType.Pinned)).ToArray();
        try
        {
            long before = GgmlMetalStepKernels.Nodes;
            Assert.True(plan.Run(nodes, pins.Select(p => p.AddrOfPinnedObject()).ToArray(), inputs.Select(i => F * i.Values.Length).ToArray()), plan.LastError);
            Assert.Equal(1, GgmlMetalStepKernels.Nodes - before);
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
        return plan.Outputs.Select(o => (float[])o.Clone()).ToArray();
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    // Qwen4-35B-A3B's and Qwen3.8-27B's drafters, one request's block and several'.
    [InlineData(2048, 2, 16, 8, 1)]
    [InlineData(2048, 2, 16, 8, 5)]
    [InlineData(5120, 3, 16, 8, 1)]
    // A block no longer than its taps, one of a row, narrow layers and groups.
    [InlineData(64, 4, 16, 4, 3)]
    [InlineData(64, 4, 16, 2, 2)]
    [InlineData(48, 3, 8, 1, 2)]
    [InlineData(12, 1, 4, 5, 1)]
    public void AConvolutionHasItsOperatorsBits(int hidden, int taps, int group, int block, int blocks)
    {
        int rows = block * blocks, groups = hidden / group, stride = 2 * taps * groups + 7;
        var random = new Random(hidden + 31 * taps + block);
        float[] x = Normal(random, hidden * rows, 3), deltas = Normal(random, stride * rows, 0.2), filter = Normal(random, 2 * taps * hidden, 0.7);
        for (int side = 0; side < 2; side++)
        {
            long[] ip = blocks == 1 ? [taps, group, groups, side, stride] : [taps, group, groups, side, stride, block];
            float[] served = Run(GraphFusion.DFlashConv, ip, [(x, [hidden, rows]), (deltas, [stride, rows]), (filter, [hidden, taps, 2])], [hidden, rows])[0];
            for (int row = 0; row < rows; row++)
                for (int i = 0; i < hidden; i++)
                {
                    float sum = 0;
                    for (int t = 0; t < taps && t <= row % block; t++)
                    {
                        float v = x[(row - t) * hidden + i];
                        float own = v * filter[(side * taps + t) * hidden + i], dynamic = v * deltas[row * stride + (side * taps + t) * groups + i / group];
                        float term = own + dynamic;
                        sum = t == 0 ? term : sum + term;
                    }
                    Assert.True(BitConverter.SingleToInt32Bits(sum) == BitConverter.SingleToInt32Bits(served[row * hidden + i]),
                        $"side {side}, row {row}, channel {i}: {served[row * hidden + i]:R}, its operators {sum:R}");
                }
        }
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(16, 256, 7, 1)]
    [InlineData(16, 256, 7, 6)]
    [InlineData(16, 256, 1, 3)]
    [InlineData(32, 64, 4, 2)]
    [InlineData(8, 12, 15, 2)]
    [InlineData(1, 4, 3, 2)]
    public void AWalkTakesTheBestCandidateAfterTheOneItTook(int k, int rank, int positions, int requests)
    {
        int rows = positions * requests;
        var random = new Random(k + 7 * rank + positions);
        double scale = Math.Pow(rank, -1.0 / 6);   // the edges about as large as the candidates' own scores
        float[] unary = Normal(random, k * rows, 2), successors = Normal(random, rank * k * rows, scale), predecessors = Normal(random, rank * k * rows, scale),
            hidden = Normal(random, rank * rows, scale), anchors = Normal(random, rank * requests, scale);
        float[] ids = Enumerable.Range(0, k * rows).Select(i => (float)(1000 + 3 * i)).ToArray();
        // The last request's first position: a candidate and its twin, better than all others. The first of the two is the choice.
        int tied = (requests - 1) * k;
        if (k > 1)
        {
            Array.Copy(successors, (tied + k / 2 - 1) * rank, successors, (tied + k - 1) * rank, rank);
            unary[tied + k / 2 - 1] = unary[tied + k - 1] = 100;
        }
        float[][] served = Run(GraphFusion.DFlashSelectorWalk, [k, rank, positions, requests],
            [(unary, [k, rows]), (ids, [k, rows]), (successors, [rank, k * rows]), (predecessors, [rank, k * rows]), (hidden, [rank, rows]), (anchors, [rank, requests])],
            Enumerable.Repeat(new long[] { requests }, 2 * positions).ToArray());
        double worst = 0, closest = double.MaxValue;
        for (int request = 0; request < requests; request++)
        {
            ReadOnlySpan<float> from = anchors.AsSpan(request * rank, rank);
            for (int e = 0; e < positions; e++)
            {
                int row = e * requests + request;
                var scores = new double[k];
                for (int c = 0; c < k; c++)
                {
                    scores[c] = unary[row * k + c];
                    for (int j = 0; j < rank; j++) scores[c] += (double)from[j] * hidden[row * rank + j] * successors[(row * k + c) * rank + j];
                }
                int best = Array.IndexOf(scores, scores.Max());
                double[] others = scores.Where(s => s != scores[best]).ToArray();
                if (others.Length > 0) closest = Math.Min(closest, scores[best] - others.Max());
                Assert.Equal(ids[row * k + best], served[e][request]);
                double probability = 1 / scores.Sum(s => Math.Exp(s - scores[best]));
                worst = Math.Max(worst, Math.Abs(served[positions + e][request] - probability));
                from = predecessors.AsSpan((row * k + best) * rank, rank);
            }
        }
        output.WriteLine($"{positions} positions of {requests} requests, {k} candidates: probabilities to {worst:E1}, the closest runner-up {closest:E1} behind");
        Assert.True(worst < 2e-6, $"a probability is {worst:E1} off");
    }

    /// <summary>Shapes that the kernels do not take, and everything with the part switched off: the region's own ops.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherShapesRunTheRegionsOps()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        int before = GgmlMetalStepKernels.Parts;
        Assert.Equal(1, Begin(GraphFusion.DFlashConv, [2, 16, 4, 0, 16], [64, 3], [16, 3], [64, 2, 2]));
        Assert.Equal(0, Begin(GraphFusion.DFlashConv, [2, 2, 32, 0, 128], [64, 3], [128, 3], [64, 2, 2]));   // groups of two channels
        Assert.Equal(0, Begin(GraphFusion.DFlashConv, [2, 16, 4, 0, 16, 2], [64, 3], [16, 3], [64, 2, 2]));   // half a block
        Assert.Equal(1, Begin(GraphFusion.DFlashSelectorWalk, [16, 8, 2, 1], [16, 2], [16, 2], [8, 32], [8, 32], [8, 2], [8, 1]));
        Assert.Equal(0, Begin(GraphFusion.DFlashSelectorWalk, [12, 8, 2, 1], [12, 2], [12, 2], [8, 24], [8, 24], [8, 2], [8, 1]));   // not a share of 32 lanes
        try
        {
            GgmlMetalStepKernels.Parts = GgmlMetalStepKernels.Dense;
            Assert.Equal(0, Begin(GraphFusion.DFlashConv, [2, 16, 4, 0, 16], [64, 3], [16, 3], [64, 2, 2]));
        }
        finally
        {
            GgmlMetalStepKernels.Parts = before;
        }

        static int Begin(GraphFusion kind, long[] ip, params long[][] shapes)
        {
            using var graph = new GgmlGraph(64, replayable: true);
            int[] inputs = shapes.Select(s => graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, s, 0, F * s.Aggregate(1L, (a, b) => a * b))).ToArray();
            Assert.False(graph.FusedBegin((int)kind, inputs, ip, [], out bool lowered));
            return lowered ? 1 : 0;
        }
    }
}
