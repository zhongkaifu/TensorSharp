// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.GGML;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>The attention of a prompt's rows over chosen cells on the kernels for a GPU without Metal's tensor API (tsm_qsa_prompt.metal);
/// where there is one, <see cref="MetalPromptAttentionTests"/>'s take it, so those are off here.</summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class GgmlMetalSelectedAttentionTests
{
    private const int Dim = 256, Rows = 64, Cells = 131095, Width = 6;
    private const int BlockCells = 3, Blocks = 6, Picks = 8, PickStride = 10, Extras = 6;

    /// <summary>The kernel against a double-precision softmax over the same cells, the queries rounded to halves as it takes them: a
    /// prompt's rows, some with fewer cells than the most, several query heads a cache head, and the mask's value added at each
    /// chosen cell.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(17, 4, 2, 300, 40)]
    [InlineData(40, 16, 2, 600, 67)]
    [InlineData(19, 24, 2, 600, 67)]
    public unsafe void ItIsTheSoftmaxOverTheChosenCells(int rows, int heads, int cacheHeads, int cells, int width)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        using var parts = new MetalStepParts(0);
        var rng = new Random(rows * 7 + heads);
        float Unit() => (float)(rng.NextDouble() * 2 - 1);
        float[] queries = Enumerable.Range(0, heads * rows * Dim).Select(_ => Unit()).ToArray();
        Half[] keys = Enumerable.Range(0, cacheHeads * cells * Dim).Select(_ => (Half)Unit()).ToArray(), values = Array.ConvertAll(keys, _ => (Half)Unit());
        var mask = new Half[rows * cells];
        Array.Fill(mask, Half.NegativeInfinity);
        var chosen = new int[rows][];
        for (int t = 0; t < rows; t++)
        {
            // blocks of four cells and some alone, half as many in every third row
            var set = new SortedSet<int>();
            int count = t % 3 == 0 ? width / 2 : width;
            while (set.Count + 4 <= count) { int block = rng.Next(cells / 4); for (int c = 0; c < 4; c++) set.Add(block * 4 + c); }
            while (set.Count < count) set.Add(rng.Next(cells));
            chosen[t] = [.. set];
            foreach (int c in set) mask[t * cells + c] = rng.Next(4) == 0 ? (Half)(-0.5f) : (Half)0f;
        }
        const float scale = 1f / 16f;
        var actual = new float[queries.Length];
        long before = GgmlBasicOps.TsmQsaAttnCount();
        GgmlBasicOps.TsmQsaAttnSetMinCells(1);
        try
        {
            using var graph = new GgmlGraph(16);
            int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
            int[] inputs = [Input(GgmlType.F32, Dim, rows, heads), Input(GgmlType.F16, Dim, cells, cacheHeads), Input(GgmlType.F16, Dim, cells, cacheHeads),
                Input(GgmlType.F16, cells, rows)];
            int output = graph.Op(GgmlGraphOp.FlashAttnExt, inputs, [10, width], [scale]);
            fixed (float* q = queries, y = actual)
            fixed (Half* k = keys, v = values, m = mask)
            {
                graph.Output(output, (nint)y, actual.LongLength * sizeof(float));
                Assert.True(graph.Run(inputs, [(nint)q, (nint)k, (nint)v, (nint)m],
                    [queries.LongLength * sizeof(float), keys.LongLength * sizeof(ushort), values.LongLength * sizeof(ushort), mask.LongLength * sizeof(ushort)]),
                    GgmlBasicOps.LastNativeError());
            }
        }
        finally
        {
            GgmlBasicOps.TsmQsaAttnSetMinCells(0);
        }
        Assert.Equal(1, GgmlBasicOps.TsmQsaAttnCount() - before);
        double off = 0, all = 0;
        for (int t = 0; t < rows; t++)
            for (int h = 0; h < heads; h++)
            {
                int cache = h / (heads / cacheHeads) * cells;
                double[] share = chosen[t].Select(c =>
                {
                    double dot = 0;
                    for (int d = 0; d < Dim; d++) dot += (double)(Half)queries[(h * rows + t) * Dim + d] * (double)keys[(cache + c) * Dim + d];
                    return Math.Exp(dot * scale + (double)mask[t * cells + c]);
                }).ToArray();
                double sum = share.Sum();
                for (int d = 0; d < Dim; d++)
                {
                    double exact = chosen[t].Select((c, j) => share[j] * (double)values[(cache + c) * Dim + d]).Sum() / sum, difference = actual[(t * heads + h) * Dim + d] - exact;
                    (off, all) = (off + difference * difference, all + exact * exact);
                }
            }
        Assert.InRange(Math.Sqrt(off / all), 0, 2e-3);
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public unsafe void CompactsPickedCellsWithTheSameAttentionBitsAsTheMaterializedMask()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        using var parts = new MetalStepParts(0);
        using var environment = new NativeEnvScope();
        environment.Set("TS_METAL_QSA_ATTN", "1");
        var queries = new float[Rows * Dim];
        var keys = new Half[Cells * Dim];
        var values = new Half[keys.Length];
        var originalMask = new Half[Rows * Cells];
        var picks = new int[Rows * PickStride];
        var scores = new float[Rows * Blocks];
        var extra = new int[Rows * Extras];
        int[] blocks = [1, 4, 130815, 4, 130816, Cells - 2, 7, 20, 21, 23, 24, 25,
                        -1, 2, Cells, 130820, 130821, 130822];

        foreach (int cell in blocks.Where(c => c >= 0 && c < Cells).Append(17))
            for (int d = 0; d < Dim; ++d)
            {
                keys[cell * Dim + d] = (Half)((cell % 7 - d % 5) * 0.125f);
                values[cell * Dim + d] = (Half)((cell % 67 - d % 13) * 0.0625f);
            }
        for (int r = 0; r < Rows; ++r)
        {
            for (int d = 0; d < Dim; ++d) queries[r * Dim + d] = (r % 5 - d % 7) * 0.25f;
            int[] rowPicks = r % 2 == 0 ? [5, 3, 1, 2, Blocks, 0, -1, 1] : [5, -1, 3, 1, -2, 5, 2, 0];
            rowPicks.CopyTo(picks, r * PickStride);
            float[] rowScores = [r % 2 == 0 ? 1 : float.NegativeInfinity, float.PositiveInfinity,
                float.NegativeInfinity, float.NaN, 0.0f, 2];
            rowScores.CopyTo(scores, r * Blocks);
            int[] rowExtra = [17, 130816, 4, -1, Cells, Cells - 2];
            rowExtra.CopyTo(extra, r * Extras);
            originalMask[r * Cells + 2] = (Half)(-1.25f);
            originalMask[r * Cells + 4] = r % 2 == 0 ? (Half)0f : Half.NegativeInfinity;
            originalMask[r * Cells + 17] = Half.PositiveInfinity;
            originalMask[r * Cells + 130815] = Half.NaN;
            originalMask[r * Cells + 130816] = (Half)(r * 0.00390625f);
        }

        var reference = new float[queries.Length];
        var compact = new float[queries.Length];
        long[] bytes = [queries.LongLength * sizeof(float), keys.LongLength * sizeof(ushort), values.LongLength * sizeof(ushort),
            originalMask.LongLength * sizeof(ushort), picks.LongLength * sizeof(int), scores.LongLength * sizeof(float),
            blocks.LongLength * sizeof(int), extra.LongLength * sizeof(int)];
        using var oldGraph = new GgmlGraph(48);
        using var newGraph = new GgmlGraph(48);
        long passes = GgmlBasicOps.TsmQsaAttnCount();
        fixed (float* q = queries, s = scores, oldResult = reference, newResult = compact)
        fixed (Half* k = keys, v = values, mask = originalMask)
        fixed (int* p = picks, b = blocks, e = extra)
        {
            nint[] inputs = [(nint)q, (nint)k, (nint)v, (nint)mask, (nint)p, (nint)s, (nint)b, (nint)e];
            environment.Set("TS_METAL_QSA_COMPACT_PICKS", "0");
            int[] oldInputs = Build(oldGraph, (nint)oldResult, bytes[0]);
            Assert.True(oldGraph.Run(oldInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
            environment.Set("TS_METAL_QSA_COMPACT_PICKS", "1");
            int[] newInputs = Build(newGraph, (nint)newResult, bytes[0]);
            Assert.True(newGraph.Run(newInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
        }
        Assert.Equal(2, GgmlBasicOps.TsmQsaAttnCount() - passes);
        Assert.Equal(1, oldGraph.Census()[1] - newGraph.Census()[1]); // the TOP_K_MASK compute node only
        Assert.Contains(reference, value => value != 0 && float.IsFinite(value));
        Assert.Equal(reference.Select(BitConverter.SingleToInt32Bits), compact.Select(BitConverter.SingleToInt32Bits));
    }

    private static int[] Build(GgmlGraph graph, nint result, long bytes)
    {
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int q = Input(GgmlType.F32, Dim, Rows, 1);
        int k = Input(GgmlType.F16, Dim, Cells, 1);
        int v = Input(GgmlType.F16, Dim, Cells, 1);
        int mask = Input(GgmlType.F16, Cells, Rows);
        int picks = Input(GgmlType.I32, PickStride, Rows);
        int scores = Input(GgmlType.F32, Blocks, Rows);
        int blocks = Input(GgmlType.I32, BlockCells, Blocks);
        int extra = Input(GgmlType.I32, Extras, Rows);
        int stridedPicks = graph.Op(GgmlGraphOp.View, [picks], [2, Picks, Rows, 1, 1, PickStride * sizeof(int), 0, 0, 0]);
        int computedScores = graph.Op(GgmlGraphOp.Scale, [scores], default, [1f]);
        int selected = graph.Op(GgmlGraphOp.TopKMask, [mask, stridedPicks, computedScores, blocks, extra], [1, 1, 1]);
        int output = graph.Op(GgmlGraphOp.FlashAttnExt, [q, k, v, selected], [10, Width], [1f / 16f]);
        graph.Output(output, result, bytes);
        return [q, k, v, mask, picks, scores, blocks, extra];
    }
}
