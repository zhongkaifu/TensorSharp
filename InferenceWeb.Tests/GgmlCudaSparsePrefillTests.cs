// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaSparsePrefillTests
{
    private const int Dim = 256, Heads = 16, KvHeads = 2, Capacity = 2336, Window = 2304;
    private const int Rows = 25, Ratio = 4, Picks = 512, Pools = Window / Ratio, First = 2035;
    private const float Scale = 1f / 16;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void SelectedPrefillMatchesDenseOverTheSamePicksAndTail(bool disjointNeighbors)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var random = new Random(448);
        var queries = new float[Rows * Heads * Dim];
        var keys = new Half[KvHeads * Capacity * Dim];
        var values = new Half[keys.Length];
        for (int i = 0; i < queries.Length; ++i) queries[i] = random.NextSingle() * 2 - 1;
        for (int i = 0; i < keys.Length; ++i)
        {
            keys[i] = (Half)(random.NextSingle() * 2 - 1);
            values[i] = (Half)(random.NextSingle() * 2 - 1);
        }
        var positions = new long[Rows];
        var scores = new float[Rows * Pools];
        var causal = new Half[Rows * Window];
        var blocks = new int[Window];
        var tail = new int[Rows * (Ratio - 1)];
        for (int i = 0; i < blocks.Length; ++i) blocks[i] = i;
        for (int r = 0; r < Rows; ++r)
        {
            int position = First + r;
            int complete = (position + 1) / Ratio;
            positions[r] = position;
            for (int b = 0; b < Pools; ++b)
                scores[r * Pools + b] = b < complete && (!disjointNeighbors || b % 2 == r % 2)
                    ? random.NextSingle()
                    : float.NegativeInfinity;
            for (int c = 0; c < Window; ++c) causal[r * Window + c] = c <= position ? (Half)0f : Half.NegativeInfinity;
            for (int t = 0; t < Ratio - 1; ++t)
                tail[r * (Ratio - 1) + t] = complete * Ratio + t <= position ? complete * Ratio + t : Window;
        }

        var expected = new float[queries.Length];
        var actual = new float[queries.Length];
        var declined = new float[queries.Length];
        using var baseline = new GgmlGraph(64);
        using var enabled = new GgmlGraph(64);
        using var unsupported = new GgmlGraph(64);
        int[] baselineInputs = Build(baseline, false, Dim, out int baselineOutput);
        int[] enabledInputs = Build(enabled, true, Dim, out int enabledOutput);
        int[] unsupportedInputs = Build(unsupported, true, 128, out int unsupportedOutput);
        long[] bytes = [queries.LongLength * 4, keys.LongLength * 2, values.LongLength * 2, positions.LongLength * 8,
            scores.LongLength * 4, causal.LongLength * 2, blocks.LongLength * 4, tail.LongLength * 4];
        fixed (float* q = queries, s = scores, control = expected, selected = actual, fallback = declined)
        fixed (Half* k = keys, v = values, m = causal)
        fixed (long* p = positions)
        fixed (int* b = blocks, t = tail)
        {
            nint[] inputs = [(nint)q, (nint)k, (nint)v, (nint)p, (nint)s, (nint)m, (nint)b, (nint)t];
            baseline.Output(baselineOutput, (nint)control, bytes[0]);
            enabled.Output(enabledOutput, (nint)selected, bytes[0]);
            unsupported.Output(unsupportedOutput, (nint)fallback, bytes[0]);
            Assert.True(baseline.Run(baselineInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
            Assert.True(enabled.Run(enabledInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
            Assert.True(unsupported.Run(unsupportedInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
        }
        for (int i = 0; i < expected.Length; ++i)
        {
            Assert.Equal(expected[i], declined[i]);
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, 0.001f);
        }
        // The compact list and sparse attention replace the mask, dense attention and two explicit KV copies.
        long removed = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 2L : 0L;
        Assert.Equal(removed, baseline.Census()[1] - enabled.Census()[1]);
        Assert.Equal(baseline.Census()[1], unsupported.Census()[1]);
    }

    private static int[] Build(GgmlGraph graph, bool enable, int regionDim, out int result)
    {
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int q = Input(GgmlType.F32, Dim, Heads, Rows);
        int k = Input(GgmlType.F16, Dim, Capacity, KvHeads);
        int v = Input(GgmlType.F16, Dim, Capacity, KvHeads);
        int positions = Input(GgmlType.I64, Rows);
        int scores = Input(GgmlType.F32, Pools, Rows);
        int causal = Input(GgmlType.F16, Window, Rows);
        int blocks = Input(GgmlType.I32, Ratio, Pools);
        int tail = Input(GgmlType.I32, Ratio - 1, Rows);
        int qPerm = graph.Op(GgmlGraphOp.Permute, [q], [0, 2, 1, 3]);
        int CopyWindow(int cache)
            => graph.Op(GgmlGraphOp.Cont, graph.Op(GgmlGraphOp.View, [cache], [3, Dim, Window, KvHeads, 1,
                Dim * sizeof(ushort), Dim * Capacity * sizeof(ushort), 0, 0]));
        int kWindow = CopyWindow(k), vWindow = CopyWindow(v);
        ReadOnlySpan<long> options = [Ratio, Picks, Window, 128, 4, Heads, KvHeads, regionDim, Picks * Ratio + Ratio - 1, 1];
        Assert.False(graph.FusedBegin((int)GraphFusion.QsaAttention, [q, k, q, k, v, positions],
            enable ? options : options[..9], [Scale, 1f / MathF.Sqrt(128)]));
        int top = graph.Op(GgmlGraphOp.TopK, [scores], [Picks]);
        int mask = graph.Op(GgmlGraphOp.TopKMask, [causal, top, scores, blocks, tail], [1, 1, 1]);
        result = graph.Op(GgmlGraphOp.FlashAttnExt, [qPerm, kWindow, vWindow, mask],
            [10, Picks * Ratio + Ratio - 1, GraphAttentionRows.PromptChunk], [Scale]);
        graph.FusedEnd([result]);
        return [q, k, v, positions, scores, causal, blocks, tail];
    }
}
