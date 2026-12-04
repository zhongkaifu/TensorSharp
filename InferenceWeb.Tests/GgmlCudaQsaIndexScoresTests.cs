// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaQsaIndexScoresTests
{
    private const int Dim = 128, Heads = 4, Picks = 512, Pools = 2053, Capacity = Pools * 4;

    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void StridedCompletePoolsGiveTheSamePrefillScores()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int rows = 19, pools = 579, poolSize = 4;
        var rng = new Random(453);
        var query = new float[Dim * Heads * rows];
        var weights = new float[Heads * rows];
        var keys = new Half[Dim * 2 * (poolSize * pools + 7)];
        var visible = new Half[rows * pools];
        var keyRows = new int[pools];
        for (int i = 0; i < query.Length; i++) query[i] = rng.NextSingle() - 0.5f;
        for (int i = 0; i < weights.Length; i++) weights[i] = rng.NextSingle() - 0.5f;
        for (int i = 0; i < keys.Length; i++) keys[i] = (Half)(rng.NextSingle() - 0.5f);
        for (int i = 0; i < pools; i++) keyRows[i] = i * poolSize + poolSize - 1;
        for (int row = 0; row < rows; row++)
            Array.Fill(visible, Half.NegativeInfinity, (row + 1) * pools - rows + row, rows - row);

        var expected = new float[rows * pools];
        var actual = new float[expected.Length];
        using var gathered = new GgmlGraph(32);
        using var strided = new GgmlGraph(32);
        int[] Build(GgmlGraph graph, bool view, nint output)
        {
            int q = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Dim, Heads, rows], 0, 0);
            int cache = graph.Leaf(GgmlLeafRole.Input, GgmlType.F16, [Dim * 2, keys.Length / (Dim * 2)], 0, 0);
            int w = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Heads, rows], 0, 0);
            int mask = graph.Leaf(GgmlLeafRole.Input, GgmlType.F16, [pools, rows], 0, 0);
            int map = graph.Leaf(GgmlLeafRole.Input, GgmlType.I32, [pools], 0, 0);
            const long halfRow = Dim * sizeof(ushort), stride = 2 * halfRow;
            int pooled = view
                ? graph.Op(GgmlGraphOp.View, [cache], [3, Dim, 1, pools, 1, halfRow, stride * poolSize, 0, stride * (poolSize - 1) + halfRow])
                : graph.Op(GgmlGraphOp.Reshape, [graph.Op(GgmlGraphOp.GetRows,
                    graph.Op(GgmlGraphOp.View, [cache], [2, Dim, keys.Length / (Dim * 2), 1, 1, stride, 0, 0, halfRow]), map)],
                    [Dim, 1, pools]);
            graph.Output(graph.Op(GgmlGraphOp.LightningIndexer, [q, pooled, w, mask]), output, (long)expected.Length * sizeof(float));
            return [q, cache, w, mask, map];
        }
        fixed (float* q = query, w = weights, a = expected, b = actual)
        fixed (Half* k = keys, v = visible)
        fixed (int* map = keyRows)
        {
            nint[] data = [(nint)q, (nint)k, (nint)w, (nint)v, (nint)map];
            long[] bytes = [query.LongLength * 4, keys.LongLength * 2, weights.LongLength * 4,
                visible.LongLength * 2, keyRows.LongLength * 4];
            Assert.True(gathered.Run(Build(gathered, false, (nint)a), data, bytes), GgmlBasicOps.LastNativeError());
            Assert.True(strided.Run(Build(strided, true, (nint)b), data, bytes), GgmlBasicOps.LastNativeError());
        }
        Assert.Equal(expected, actual);
        Assert.Equal(1L, gathered.Census()[1] - strided.Census()[1]);
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void MappedDecodeScoresAndTopKMatchTheGatheredKeys()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var rng = new Random(448);
        var query = new float[Dim * Heads];
        var weights = new float[Heads];
        var keys = new Half[Dim * 2 * Capacity];
        var keyRows = new int[Pools];
        var visibility = new Half[Pools];
        for (int p = 0; p < Pools; ++p)
        {
            keyRows[p] = 4 * (p * 43 % Pools) + 3;
            int start = keyRows[p] * 2 * Dim + Dim;
            for (int d = 0; d < Dim; ++d)
                keys[start + d] = (Half)(rng.NextSingle() * 2 - 1);
            visibility[p] = p >= Pools - 9 ? Half.NegativeInfinity : p % 31 == 0 ? (Half)(-0.125f) : (Half)0f;
        }
        for (int i = 0; i < query.Length; ++i) query[i] = rng.NextSingle() * 2 - 1;
        for (int h = 0; h < Heads; ++h) weights[h] = rng.NextSingle() - 0.25f;

        var expected = new float[Pools];
        var actual = new float[Pools];
        var expectedIds = new float[Picks];
        var actualIds = new float[Picks];
        using var control = new GgmlGraph(64, replayable: true);
        using var lowered = new GgmlGraph(64, replayable: true);
        int[] controlInputs = Build(control, false, out int controlScores, out int controlIds);
        int[] loweredInputs = Build(lowered, true, out int loweredScores, out int loweredIds);
        fixed (float* q = query, w = weights, cs = expected, ls = actual, ci = expectedIds, li = actualIds)
        fixed (Half* k = keys, m = visibility)
        fixed (int* indices = keyRows)
        {
            nint[] data = [(nint)q, (nint)k, (nint)indices, (nint)w, (nint)m];
            long[] bytes = [query.LongLength * 4, keys.LongLength * 2, keyRows.LongLength * 4, weights.LongLength * 4,
                visibility.LongLength * 2];
            control.Output(controlScores, (nint)cs, expected.LongLength * 4);
            lowered.Output(loweredScores, (nint)ls, actual.LongLength * 4);
            control.Output(controlIds, (nint)ci, expectedIds.LongLength * 4);
            lowered.Output(loweredIds, (nint)li, actualIds.LongLength * 4);
            for (int run = 0; run < 4; ++run)
            {
                // Replay the same graph with a different position-to-key map and a new head weight.
                (keyRows[run], keyRows[run + Picks]) = (keyRows[run + Picks], keyRows[run]);
                weights[run] += 0.25f;
                Assert.True(control.Run(controlInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.True(lowered.Run(loweredInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.Equal(expected, actual);
                Assert.Equal(expectedIds, actualIds);
                Assert.All(actual.AsSpan(Pools - 9).ToArray(), score => Assert.Equal(float.NegativeInfinity, score));
            }
        }

        // The mapped scorer replaces GetRows plus LightningIndexer with one CUDA node.
        long removed = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 1L : 0L;
        Assert.Equal(removed, control.Census()[1] - lowered.Census()[1]);
    }

    private static int[] Build(GgmlGraph graph, bool enable, out int scores, out int picks)
    {
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int query = Input(GgmlType.F32, Dim, Heads, 1);
        int keys = Input(GgmlType.F16, 2 * Dim, Capacity);
        int keyRows = Input(GgmlType.I32, Pools);
        int weights = Input(GgmlType.F32, Heads, 1);
        int visibility = Input(GgmlType.F16, Pools, 1);
        // The region declares the shape of a decoder's attention. The test evaluates its indexer and selection.
        int attentionQueries = Input(GgmlType.F32, 256, 16, 1);
        int attentionKeys = Input(GgmlType.F16, 256, Capacity, 2);
        int attentionValues = Input(GgmlType.F16, 256, Capacity, 2);
        int positions = Input(GgmlType.I64, 1);
        ReadOnlySpan<long> options = [4, Picks, Capacity, Dim, Heads, 16, 2, 256, Picks * 4 + 3, 6];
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
