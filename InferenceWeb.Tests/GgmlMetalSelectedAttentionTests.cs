// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.GGML;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlMetalSelectedAttentionTests
{
    private const int Dim = 256, Rows = 64, Cells = 131095, Width = 6;
    private const int BlockCells = 3, Blocks = 6, Picks = 8, PickStride = 10, Extras = 6;

    static GgmlMetalSelectedAttentionTests()
    {
        // The bridge keeps the seam's buffers between graphs. Release them before Metal's device singleton exits.
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => GgmlBasicOps.Shutdown();
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public unsafe void CompactsPickedCellsWithTheSameAttentionBitsAsTheMaterializedMask()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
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
