// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaSparseDecodeTests
{
    private const int Dim = 256, Heads = 16, KvHeads = 2;
    private const int Ratio = 4, Picks = 512, Bound = Picks * Ratio + Ratio - 1;
    private const float Scale = 1f / 16;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(8192, false, true)]
    [InlineData(4096, false, false)]
    [InlineData(4096, true, true)]
    public unsafe void IndexedAttentionReplaysPastCompletedBlockBoundaries(int window, bool shortWindow, bool admitted)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        using var environment = new NativeEnvScope();
        environment.Set("TS_GGML_CUDA_QSA_SHORT_DECODE_WINDOW", shortWindow ? "1" : "0");
        int capacity = window + 256, pools = window / Ratio;
        var random = new Random(448);
        var queries = new float[Heads * Dim];
        var keys = new Half[KvHeads * capacity * Dim];
        var values = new Half[keys.Length];
        for (int i = 0; i < queries.Length; ++i) queries[i] = random.NextSingle() * 2 - 1;
        for (int i = 0; i < keys.Length; ++i)
        {
            keys[i] = (Half)(random.NextSingle() * 2 - 1);
            values[i] = (Half)(random.NextSingle() * 2 - 1);
        }
        var scores = new float[pools];
        var causal = new Half[window];
        var blocks = new int[window];
        var tail = new int[Ratio - 1];
        for (int i = 0; i < blocks.Length; ++i) blocks[i] = i;
        var expected = new float[queries.Length];
        var actual = new float[queries.Length];
        var previous = new float[queries.Length];
        using var baseline = new GgmlGraph(64, replayable: true);
        using var enabled = new GgmlGraph(64, replayable: true);

        fixed (float* q = queries, s = scores, control = expected, result = actual)
        fixed (Half* k = keys, v = values, m = causal)
        fixed (int* b = blocks, t = tail)
        {
            int[] baselineInputs = Build(baseline, (nint)k, (nint)v, (nint)control, false, window, capacity);
            int[] enabledInputs = Build(enabled, (nint)k, (nint)v, (nint)result, true, window, capacity);
            long position = 0;
            nint[] inputs = [(nint)q, (nint)(&position), (nint)s, (nint)m, (nint)b, (nint)t];
            long[] bytes = [queries.LongLength * 4, sizeof(long), scores.LongLength * 4,
                causal.LongLength * 2, blocks.LongLength * 4, tail.LongLength * 4];
            // Cover all incomplete tail sizes, qualifying a new pooled block, and the last valid cache index.
            int first = window * 3 / 4;
            foreach (int next in new[] { first + 1, first + 2, first + 3, first + 4, first + 5, window - 1 })
            {
                position = next;
                int complete = (next + 1) / Ratio;
                Array.Fill(causal, Half.NegativeInfinity);
                Array.Fill(causal, (Half)0f, 0, next + 1);
                for (int i = 0; i < scores.Length; i++)
                    scores[i] = i < complete ? i * 0.0001f : float.NegativeInfinity;
                for (int t0 = 0; t0 < tail.Length; t0++)
                    tail[t0] = complete * Ratio + t0 <= next ? complete * Ratio + t0 : window;
                Assert.True(baseline.Run(baselineInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
                Assert.True(enabled.Run(enabledInputs, inputs, bytes), GgmlBasicOps.LastNativeError());
                Assert.False(actual.AsSpan().SequenceEqual(previous), $"position {position} re-used stale output");
                actual.CopyTo(previous, 0);
                for (int i = 0; i < expected.Length; i++)
                    Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, 0.001f);
            }
        }
        // Both graphs ask for explicit KV copies. The indexed lowering replaces them and the TopKMask with its two
        // compact operands, keeping the TopK and a GGML FlashAttention node.
        long removed = admitted && CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 1L : 0L;
        Assert.Equal(removed, baseline.Census()[1] - enabled.Census()[1]);
    }

    private static int[] Build(GgmlGraph graph, nint keyPointer, nint valuePointer, nint output, bool enable, int window, int capacity)
    {
        int pools = window / Ratio;
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int q = Input(GgmlType.F32, Dim, Heads, 1);
        long cacheBytes = (long)Dim * capacity * KvHeads * sizeof(ushort);
        int k = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F16, [Dim, capacity, KvHeads], keyPointer, cacheBytes);
        int v = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F16, [Dim, capacity, KvHeads], valuePointer, cacheBytes);
        int positions = Input(GgmlType.I64, 1);
        int scores = Input(GgmlType.F32, pools, 1);
        int causal = Input(GgmlType.F16, window, 1);
        int blocks = Input(GgmlType.I32, Ratio, pools);
        int tail = Input(GgmlType.I32, Ratio - 1, 1);
        int qPerm = graph.Op(GgmlGraphOp.Permute, [q], [0, 2, 1, 3]);
        int CopyWindow(int cache)
            => graph.Op(GgmlGraphOp.Cont, graph.Op(GgmlGraphOp.View, [cache], [3, Dim, window, KvHeads, 1,
                Dim * sizeof(ushort), Dim * capacity * sizeof(ushort), 0, 0]));
        int kWindow = CopyWindow(k), vWindow = CopyWindow(v);
        ReadOnlySpan<long> options = [Ratio, Picks, window, 128, 4, Heads, KvHeads, Dim, Bound, 4];
        Assert.False(graph.FusedBegin((int)GraphFusion.QsaAttention, [q, k, q, k, v, positions],
            enable ? options : options[..9], [Scale, 1f / MathF.Sqrt(128)]));
        int top = graph.Op(GgmlGraphOp.TopK, [scores], [Picks]);
        int mask = graph.Op(GgmlGraphOp.TopKMask, [causal, top, scores, blocks, tail], [1, 1, 1]);
        int result = graph.Op(GgmlGraphOp.FlashAttnExt, [qPerm, kWindow, vWindow, mask], [10, Bound], [Scale]);
        graph.FusedEnd([result]);
        graph.Output(result, output, (long)Dim * Heads * sizeof(float));
        return [q, positions, scores, causal, blocks, tail];
    }
}
