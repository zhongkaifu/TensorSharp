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

public sealed class GgmlCudaSparsePrefillTests
{
    private const int Dim = 256, Heads = 16, KvHeads = 2, Capacity = 2336, Window = 2304;
    private const int Rows = 25, Ratio = 4, Picks = 512, Pools = Window / Ratio, First = 2035;
    private const float Scale = 1f / 16;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public unsafe void SelectedPrefillMatchesDenseOverTheSamePicksAndTail(bool disjointNeighbors, bool pair)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using var environment = new NativeEnvScope();
        environment.Set("TS_GGML_CUDA_QSA_PREFILL_PAIR", pair ? "1" : "0");
        environment.Set("TS_GGML_CUDA_QSA_PREFILL_COALESCED_KV", "0");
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
        var coalesced = new float[queries.Length];
        var declined = new float[queries.Length];
        using var baseline = new GgmlGraph(64);
        using var enabled = new GgmlGraph(64);
        using var optimized = new GgmlGraph(64);
        using var unsupported = new GgmlGraph(64);
        int[] baselineInputs = Build(baseline, false, Dim, out int baselineOutput);
        int[] enabledInputs = Build(enabled, true, Dim, out int enabledOutput);
        int[] optimizedInputs = Build(optimized, true, Dim, out int optimizedOutput);
        int[] unsupportedInputs = Build(unsupported, true, 128, out int unsupportedOutput);
        long[] bytes = [queries.LongLength * 4, keys.LongLength * 2, values.LongLength * 2, positions.LongLength * 8,
            scores.LongLength * 4, causal.LongLength * 2, blocks.LongLength * 4, tail.LongLength * 4];
        fixed (float* q = queries, s = scores, control = expected, selected = actual, fast = coalesced, fallback = declined)
        fixed (Half* k = keys, v = values, m = causal)
        fixed (long* p = positions)
        fixed (int* b = blocks, t = tail)
        {
            nint[] inputs = [(nint)q, (nint)k, (nint)v, (nint)p, (nint)s, (nint)m, (nint)b, (nint)t];
            baseline.Output(baselineOutput, (nint)control, bytes[0]);
            enabled.Output(enabledOutput, (nint)selected, bytes[0]);
            optimized.Output(optimizedOutput, (nint)fast, bytes[0]);
            unsupported.Output(unsupportedOutput, (nint)fallback, bytes[0]);
            Assert.True(baseline.Run(baselineInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
            Assert.True(enabled.Run(enabledInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
            Assert.True(unsupported.Run(unsupportedInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
            environment.Set("TS_GGML_CUDA_QSA_PREFILL_COALESCED_KV", "1");
            Assert.True(optimized.Run(optimizedInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
        }
        for (int i = 0; i < expected.Length; ++i)
        {
            Assert.Equal(expected[i], declined[i]);
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, 0.001f);
            Assert.Equal(BitConverter.SingleToInt32Bits(actual[i]), BitConverter.SingleToInt32Bits(coalesced[i]));
        }
        // The compact list and sparse attention replace the mask, dense attention and two explicit KV copies.
        long removed = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 2L : 0L;
        Assert.Equal(removed, baseline.Census()[1] - enabled.Census()[1]);
        Assert.Equal(baseline.Census()[1], unsupported.Census()[1]);
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(64, 8192, false)]
    [InlineData(512, 16384, false)]
    [InlineData(1024, 16384, true)]
    public unsafe void IntervalTopKPreservesSelectedCellsAtWidePrefill(int rows, int pools, bool expectFused)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int witnessRows = 33;
        const string option = "TS_GGML_CUDA_QSA_PREFILL_TOP_K";
        int window = Ratio * pools, capacity = window + 32;
        var queries = new float[rows * Heads * Dim];
        var keys = new Half[KvHeads * capacity * Dim];
        var values = new Half[keys.Length];
        var positions = new long[rows];
        var scores = new float[rows * pools];
        var causal = new Half[rows * window];
        var blocks = new int[window];
        var tail = new int[rows * (Ratio - 1)];
        var expected = new float[witnessRows, 3];
        for (int cell = 0; cell < blocks.Length; ++cell) blocks[cell] = cell;

        // With Q and K equal to zero, each output is the mean of its selected V cells.
        // Use three otherwise-unused coordinates per query to observe membership, count, and identity.
        for (int row = 0; row < witnessRows; ++row)
        {
            int scenario = row % 8;
            int position = scenario switch
            {
                4 => (Picks - 1) * Ratio + row / 8 % Ratio - 1,
                5 => (Picks + 23) * Ratio + row / 8 % Ratio - 1,
                7 => row / 8 % 2 == 0 ? -1 : window,
                _ => window - 1 - row,
            };
            positions[row] = position;
            int visible = position >= 0 && position < window ? position + 1 : 0;
            int complete = visible / Ratio;
            int coordinate = row * 3;
            var rowScores = new float[pools];
            for (int col = 0; col < pools; ++col)
                rowScores[col] = AdversarialScore(scenario, col, complete, pools);
            rowScores.CopyTo(scores, row * pools);
            for (int cell = 0; cell < window; ++cell)
            {
                causal[row * window + cell] = cell < visible ? (Half)0f : Half.NegativeInfinity;
                values[cell * Dim + coordinate] = (Half)(-1f);
                values[cell * Dim + coordinate + 2] = (Half)(((cell * 5 ^ (cell >> 3)) & 31) - 16);
            }
            for (int offset = 0; offset < Ratio - 1; ++offset)
                tail[row * (Ratio - 1) + offset] = offset < visible % Ratio ? complete * Ratio + offset : window;

            // Rank the raw row before applying the causal prefix. In particular, finite scores outside
            // the prefix and positive NaNs can displace a candidate and are filtered only afterwards.
            int[] selected = Enumerable.Range(0, pools)
                .OrderByDescending(col => OrderedFloat(rowScores[col]))
                .ThenBy(col => col)
                .Take(Picks)
                .Where(col => col < complete && rowScores[col] > float.NegativeInfinity)
                .SelectMany(col => Enumerable.Range(col * Ratio, Ratio))
                .Concat(Enumerable.Range(complete * Ratio, visible % Ratio))
                .ToArray();
            if (selected.Length == 0) continue;
            foreach (int cell in selected) values[cell * Dim + coordinate] = (Half)1f;
            values[selected[0] * Dim + coordinate + 1] = (Half)1f;
            expected[row, 0] = 1f;
            expected[row, 1] = 1f / selected.Length;
            expected[row, 2] = selected.Sum(cell => (float)values[cell * Dim + coordinate + 2]) / selected.Length;
        }
        // Repeat the witness patterns to reach the requested dispatch shape without
        // reserving another three value coordinates for every query.
        for (int row = witnessRows; row < rows; ++row)
        {
            int source = row % witnessRows;
            positions[row] = positions[source];
            Array.Copy(scores, source * pools, scores, row * pools, pools);
            Array.Copy(causal, source * window, causal, row * window, window);
            Array.Copy(tail, source * (Ratio - 1), tail, row * (Ratio - 1), Ratio - 1);
        }
        for (int head = 1; head < KvHeads; ++head)
            Array.Copy(values, 0, values, head * capacity * Dim, capacity * Dim);

        using var environment = new NativeEnvScope();
        var legacy = new float[queries.Length];
        var optimized = new float[queries.Length];
        long[] bytes = [queries.LongLength * 4, keys.LongLength * 2, values.LongLength * 2, positions.LongLength * 8,
            scores.LongLength * 4, causal.LongLength * 2, blocks.LongLength * 4, tail.LongLength * 4];
        fixed (float* q = queries, s = scores, a = legacy, b = optimized)
        fixed (Half* k = keys, v = values, m = causal)
        fixed (long* pos = positions)
        fixed (int* block = blocks, t = tail)
        {
            nint[] inputs = [(nint)q, (nint)k, (nint)v, (nint)pos, (nint)s, (nint)m, (nint)block, (nint)t];
            long Run(nint output, string feature)
            {
                environment.Set(option, feature);
                using var graph = new GgmlGraph(64);
                int[] graphInputs = Build(graph, true, Dim, out int result, rows, window, capacity);
                graph.Output(result, output, bytes[0]);
                Assert.True(graph.Run(graphInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
                return graph.Census()[1];
            }

            long removed = Run((nint)a, "0") - Run((nint)b, "1");
            bool supported = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8
                && Environment.GetEnvironmentVariable("TS_TOP_K_MASK_UNORDERED") != "0";
            Assert.Equal(supported && expectFused ? 1L : 0L, removed);
            Assert.Equal(legacy, optimized);
            if (!supported) return;
        }

        for (int row = 0; row < rows; ++row)
        {
            int source = row % witnessRows;
            for (int head = 0; head < Heads; ++head)
                for (int witness = 0; witness < 3; ++witness)
                {
                    float actual = optimized[(row * Heads + head) * Dim + source * 3 + witness];
                    Assert.True(MathF.Abs(actual - expected[source, witness]) <= 0.000002f,
                        $"row {row}, head {head}, witness {witness}: expected {expected[source, witness]}, got {actual}");
                }
        }
    }

    private static float AdversarialScore(int scenario, int col, int complete, int pools)
    {
        if (col >= complete)
            return scenario == 5 && col - complete < 301 ? col + 20f : float.NegativeInfinity;
        return scenario switch
        {
            // More than 4096 distinct scores in one coarse bin.
            0 => BitConverter.UInt32BitsToSingle(0x3f800000u + (uint)(col * 5011 % pools)),
            1 => col % 31 == 0 ? 2f : 1f,
            2 => col % 2 == 0 ? BitConverter.UInt32BitsToSingle(0x80000000u) : 0f,
            3 => col % 31 == 0 ? 0f : BitConverter.UInt32BitsToSingle(0x80000000u),
            4 => col % 2 == 0 ? float.NegativeInfinity : col % 7,
            5 => col % 19 - 15f,
            6 => col % 103 == 0 ? BitConverter.UInt32BitsToSingle(0x7fc00000u + (uint)col)
                : col % 241 == 0 ? float.PositiveInfinity : col % 19 - 9f,
            _ => 0f,
        };
    }

    // The IR's TopK order: descending floats, so -0 and +0 tie (the lower column first); NaNs and the infinities by their bits.
    private static uint OrderedFloat(float value)
    {
        uint bits = value == 0f ? 0u : BitConverter.SingleToUInt32Bits(value);
        return (bits & 0x80000000u) == 0 ? bits ^ 0x80000000u : ~bits;
    }

    private static int[] Build(GgmlGraph graph, bool enable, int regionDim, out int result,
        int rows = Rows, int window = Window, int capacity = Capacity)
    {
        int pools = window / Ratio;
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int q = Input(GgmlType.F32, Dim, Heads, rows);
        int k = Input(GgmlType.F16, Dim, capacity, KvHeads);
        int v = Input(GgmlType.F16, Dim, capacity, KvHeads);
        int positions = Input(GgmlType.I64, rows);
        int scores = Input(GgmlType.F32, pools, rows);
        int causal = Input(GgmlType.F16, window, rows);
        int blocks = Input(GgmlType.I32, Ratio, pools);
        int tail = Input(GgmlType.I32, Ratio - 1, rows);
        int qPerm = graph.Op(GgmlGraphOp.Permute, [q], [0, 2, 1, 3]);
        int CopyWindow(int cache)
            => graph.Op(GgmlGraphOp.Cont, graph.Op(GgmlGraphOp.View, [cache], [3, Dim, window, KvHeads, 1,
                Dim * sizeof(ushort), Dim * capacity * sizeof(ushort), 0, 0]));
        int kWindow = CopyWindow(k), vWindow = CopyWindow(v);
        ReadOnlySpan<long> options = [Ratio, Picks, window, 128, 4, Heads, KvHeads, regionDim, Picks * Ratio + Ratio - 1, 1];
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
