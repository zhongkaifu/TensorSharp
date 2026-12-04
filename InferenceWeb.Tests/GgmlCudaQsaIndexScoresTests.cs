// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Linq;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaQsaIndexScoresTests
{
    private const int Dim = 128, Heads = 4, Pools = 579, Rows = 21, Capacity = 4 * Pools, Picks = 512;

    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void MmaScoresKeepTheWeightedMaskAndTopKCutoff()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var rng = new Random(448);
        var query = new float[Dim * Heads * Rows];
        var weights = new float[Heads * Rows];
        var keys = new Half[Dim * 2 * Capacity];
        var keyRows = new int[Pools];
        var visible = new Half[Pools * Rows];
        for (int p = 0; p < Pools; ++p)
        {
            keyRows[p] = 4 * (p * 43 % Pools) + 3;
            int start = keyRows[p] * 2 * Dim + Dim;
            keys[start] = (Half)((p + 1) / 2048f);
            keys[start + 1] = (Half)((p % 11) / 64f);
            for (int d = 2; d < Dim; ++d)
                keys[start + d] = (Half)(rng.NextSingle() * 2 - 1);
        }
        query[0] = 1f;
        query[Heads * Dim + 1] = 1f;
        weights[0] = weights[Heads] = 1f;
        for (int r = 2; r < Rows; ++r)
        {
            for (int h = 0; h < Heads; ++h)
            {
                weights[r * Heads + h] = rng.NextSingle() - 0.25f;
                for (int d = 0; d < Dim; ++d)
                    query[(r * Heads + h) * Dim + d] = rng.NextSingle() * 2 - 1;
            }
        }
        query[(Rows - 1) * Heads * Dim] = 70_000f;
        for (int r = 0; r < Rows; ++r)
            for (int p = 0; p < Pools; ++p)
                visible[r * Pools + p] = r == 2 || p >= Pools - 9 ? Half.NegativeInfinity
                    : r > 2 && p % 31 == 0 ? (Half)(-0.125f) : (Half)0f;

        var expected = new float[Rows * Pools];
        var actual = new float[Rows * Pools];
        var expectedIds = new float[Rows * Picks];
        var actualIds = new float[Rows * Picks];
        using var control = new GgmlGraph(64);
        using var lowered = new GgmlGraph(64);
        int[] controlInputs = Build(control, false, out int controlScores, out int controlIds);
        int[] loweredInputs = Build(lowered, true, out int loweredScores, out int loweredIds);
        fixed (float* q = query, w = weights, cs = expected, ls = actual, ci = expectedIds, li = actualIds)
        fixed (Half* k = keys, m = visible)
        fixed (int* indices = keyRows)
        {
            nint[] data = [(nint)q, (nint)k, (nint)indices, (nint)w, (nint)m];
            long[] bytes = [query.LongLength * 4, keys.LongLength * 2, keyRows.LongLength * 4, weights.LongLength * 4,
                visible.LongLength * 2];
            control.Output(controlScores, (nint)cs, expected.LongLength * 4);
            lowered.Output(loweredScores, (nint)ls, actual.LongLength * 4);
            control.Output(controlIds, (nint)ci, expectedIds.LongLength * 4);
            lowered.Output(loweredIds, (nint)li, actualIds.LongLength * 4);
            Assert.True(control.Run(controlInputs, data, bytes), GgmlBasicOps.LastNativeError());
            Assert.True(lowered.Run(loweredInputs, data, bytes), GgmlBasicOps.LastNativeError());
        }

        for (int r = 0; r < Rows; ++r)
        {
            for (int p = 0; p < Pools; ++p)
            {
                int at = r * Pools + p;
                if (r < 3 || float.IsNegativeInfinity(expected[at]))
                    Assert.Equal(expected[at], actual[at]);
                else
                    Assert.InRange(MathF.Abs(expected[at] - actual[at]), 0f, 3e-4f);
            }
        }
        Assert.Equal(expectedIds.Take(Picks).Order(), actualIds.Take(Picks).Order());
        float cutoff = expectedIds.Skip(Picks).Take(Picks).Min(p => expected[Pools + (int)p]);
        Assert.True(expected.AsSpan(Pools, Pools).ToArray().Count(score => score == cutoff) > 1);
        Assert.Equal(Picks, actualIds.Skip(Picks).Take(Picks).Distinct().Count());
        foreach (float p in actualIds.Skip(Picks).Take(Picks))
        {
            Assert.InRange(p, 0, Pools - 10);
            Assert.True(actual[Pools + (int)p] >= cutoff);
        }

        long removed = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 1L : 0L;
        Assert.Equal(removed, control.Census()[1] - lowered.Census()[1]);
    }

    private static int[] Build(GgmlGraph graph, bool enable, out int scores, out int picks)
    {
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int query = Input(GgmlType.F32, Dim, Heads, Rows);
        int keys = Input(GgmlType.F16, 2 * Dim, Capacity);
        int keyRows = Input(GgmlType.I32, Pools);
        int weights = Input(GgmlType.F32, Heads, Rows);
        int visibility = Input(GgmlType.F16, Pools, Rows);
        // Region hints describe the original attention rows. The test only evaluates the score and selection nodes.
        int attentionQueries = Input(GgmlType.F32, 256, 16, Rows);
        int attentionKeys = Input(GgmlType.F16, 256, Capacity, 2);
        int attentionValues = Input(GgmlType.F16, 256, Capacity, 2);
        int positions = Input(GgmlType.I64, Rows);
        ReadOnlySpan<long> options = [4, Picks, Capacity, Dim, Heads, 16, 2, 256, Picks * 4 + 3, 3];
        Assert.False(graph.FusedBegin((int)GraphFusion.QsaAttention, [query, keys, attentionQueries, attentionKeys,
            attentionValues, positions], enable ? options : options[..9], [1f / 16f, 1f / MathF.Sqrt(Dim)]));
        int view = graph.Op(GgmlGraphOp.View, [keys], [2, Dim, Capacity, 1, 1, 2 * Dim * sizeof(ushort), 0, 0, Dim * sizeof(ushort)]);
        int gathered = graph.Op(GgmlGraphOp.GetRows, view, keyRows);
        int pooled = graph.Op(GgmlGraphOp.Reshape, [gathered], [Dim, 1, Pools]);
        scores = graph.Op(GgmlGraphOp.LightningIndexer, [query, pooled, weights, visibility]);
        picks = graph.Op(GgmlGraphOp.Cont, graph.Op(GgmlGraphOp.TopK, [scores], [Picks]));
        graph.FusedEnd([scores, picks]);
        return [query, keys, keyRows, weights, visibility];
    }
}
