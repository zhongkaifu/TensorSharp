// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaQsaIndexScoresTests
{
    private const int Dim = 128, Heads = 4, Picks = 512;
    private const string Bf16Flag = "TS_GGML_CUDA_PREFILL_INDEX_BF16";
    private const string PipelineFlag = "TS_GGML_CUDA_PREFILL_INDEX_PIPELINE";

    [GgmlFact(BackendType.GgmlCuda)]
    public void StridedCompletePoolsGiveTheSamePrefillScores() => CompareStridedScores(GgmlBackendType.Cuda, rows: 19, replay: false);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(5)]
    public void StridedVerifyScoresReplayAcrossPoolBoundaries(int rows) => CompareStridedScores(GgmlBackendType.Cuda, rows, replay: true);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(2)]
    [InlineData(5)]
    public void MetalStridedVerifyScoresReplayAcrossPoolBoundaries(int rows) => CompareStridedScores(GgmlBackendType.Metal, rows, replay: true);

    private static unsafe void CompareStridedScores(GgmlBackendType backend, int rows, bool replay)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        const int pools = 579, poolSize = 4;
        var rng = new Random(453);
        var query = new float[Dim * Heads * rows];
        var weights = new float[Heads * rows];
        var keys = new Half[Dim * 2 * (poolSize * pools + 7)];
        var visible = new Half[rows * pools];
        var keyRows = new int[pools];
        for (int i = 0; i < query.Length; i++) query[i] = rng.NextSingle() - 0.5f;
        for (int i = 0; i < weights.Length; i++) weights[i] = rng.NextSingle() - 0.5f;
        void Fill(int start)
        {
            for (int i = 0; i < keys.Length; i++) keys[i] = (Half)(rng.NextSingle() - 0.5f);
            int complete = (start + rows) / poolSize;
            for (int i = 0; i < pools; i++)
            {
                int last = i * poolSize + poolSize - 1;
                keyRows[i] = i < complete ? last : 0;
                if (i >= complete) Array.Fill(keys, Half.NaN, last * (2 * Dim) + Dim, Dim);
            }
            for (int row = 0; row < rows; row++)
            {
                int visiblePools = (start + row + 1) / poolSize;
                visible.AsSpan(row * pools, visiblePools).Clear();
                visible.AsSpan(row * pools + visiblePools, pools - visiblePools).Fill(Half.NegativeInfinity);
            }
        }

        var expected = new float[rows * pools];
        var actual = new float[expected.Length];
        using var gathered = new GgmlGraph(32, replayable: replay);
        using var strided = new GgmlGraph(32, replayable: replay);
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
            int[] gatherInputs = Build(gathered, false, (nint)a), strideInputs = Build(strided, true, (nint)b);
            const int boundary = (pools - 4) * poolSize;
            int[] starts = replay ? [boundary - 2, boundary, boundary + 3, boundary - 2] : [pools * poolSize - rows];
            foreach (int start in starts)
            {
                Fill(start);
                Assert.True(gathered.Run(gatherInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.True(strided.Run(strideInputs, data, bytes), GgmlBasicOps.LastNativeError());
                Assert.Equal(expected, actual);
            }
        }
        Assert.Equal(1L, gathered.Census()[1] - strided.Census()[1]);
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void Bf16PrefillPreservesMasksAndTopKForRepresentableOperands(bool structural)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int rows = 37, pools = 1057, picks = 64, poolSize = 4;
        var rng = new Random(131095);
        var query = new float[Dim * Heads * rows];
        var weights = new float[Heads * rows];
        var keys = new Half[Dim * 2 * poolSize * pools];
        var mask = new ushort[rows * pools];
        // These dyadic values and their dots are exactly representable in the
        // two score paths, isolating indexing and masks from BF16 rounding.
        for (int i = 0; i < query.Length; ++i) query[i] = rng.Next(-32, 33) / 32f;
        for (int i = 0; i < weights.Length; ++i) weights[i] = rng.Next(1, 9) / 8f;
        for (int i = 0; i < keys.Length; ++i) keys[i] = (Half)(rng.Next(-32, 33) / 32f);
        var pattern = new CausalMaskInput(pools, 4057, rows, floor: 10, blockSize: poolSize);
        pattern.FillF16(mask);
        if (!structural)
            mask[17] = BitConverter.HalfToUInt16Bits((Half)(-0.125f));

        var program = BuildPrefillProgram(rows, pools, picks, poolSize, out int[] inputs);
        var executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        using var environment = new NativeEnvScope();
        environment.Set(PipelineFlag, "0");
        environment.Set(Bf16Flag, "0");
        using IGraphPlan control = executor.Compile(program);
        environment.Set(Bf16Flag, "1");
        using IGraphPlan candidate = executor.Compile(program);
        long[] bytes = [query.LongLength * 4, keys.LongLength * 2, weights.LongLength * 4, mask.LongLength * 2];
        fixed (float* q = query, w = weights)
        fixed (Half* k = keys)
        fixed (ushort* m = mask)
        {
            Assert.True(control.Run(inputs, [(nint)q, (nint)k, (nint)w, (nint)m], bytes), control.LastError);
            Assert.True(candidate.Run(inputs, [(nint)q, (nint)k, (nint)w, structural ? 0 : (nint)m], bytes,
                [null, null, null, structural ? pattern : null]), candidate.LastError);
        }

        long castCount = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 2L : 0L;
        Assert.Equal(castCount, ((IGraphPlanCensus)candidate).Census.Value.Kernels - ((IGraphPlanCensus)control).Census.Value.Kernels);
        Assert.Equal(control.Outputs[0], candidate.Outputs[0]);
        for (int row = 0; row < rows; ++row)
            Assert.Equal(control.Outputs[1].Skip(row * picks).Take(picks).Order(),
                candidate.Outputs[1].Skip(row * picks).Take(picks).Order());
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void PipelinedBf16PrefillMatchesUnpipelinedScoresAndTopK(bool structural)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int rows = 257, pools = 4161, picks = 64, poolSize = 4;
        var rng = new Random(131096);
        var query = new float[Dim * Heads * rows];
        var weights = new float[Heads * rows];
        var keys = new Half[Dim * 2 * poolSize * pools];
        var mask = new ushort[rows * pools];
        for (int i = 0; i < query.Length; ++i) query[i] = rng.NextSingle() * 2 - 1;
        for (int i = 0; i < weights.Length; ++i) weights[i] = rng.NextSingle();
        for (int pool = 0; pool < pools; ++pool)
        {
            int pooledOffset = ((pool + 1) * poolSize - 1) * Dim * 2 + Dim;
            for (int d = 0; d < Dim; ++d) keys[pooledOffset + d] = (Half)(rng.NextSingle() * 2 - 1);
        }
        // The last query starts the final partial row tile, and the last columns
        // include both visible and masked scores in the final key range.
        var pattern = new CausalMaskInput(pools, (pools - 31) * poolSize, rows, floor: 19, blockSize: poolSize);
        if (!structural)
        {
            pattern.FillF16(mask);
            for (int row = 0; row < rows; ++row)
                mask[row * pools + (row * 53 % (pools - 64)) + 32] = BitConverter.HalfToUInt16Bits((Half)(-0.125f));
        }

        var program = BuildPrefillProgram(rows, pools, picks, poolSize, out int[] inputs);
        var executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        using var environment = new NativeEnvScope();
        environment.Set(Bf16Flag, "1");
        long[] bytes = [query.LongLength * 4, keys.LongLength * 2, weights.LongLength * 4, mask.LongLength * 2];
        fixed (float* q = query, w = weights)
        fixed (Half* k = keys)
        fixed (ushort* m = mask)
        {
            nint[] data = [(nint)q, (nint)k, (nint)w, structural ? 0 : (nint)m];
            object?[] handles = [null, null, null, structural ? pattern : null];
            environment.Set(PipelineFlag, "0");
            using IGraphPlan control = executor.Compile(program);
            Assert.True(control.Run(inputs, data, bytes, handles), control.LastError);
            environment.Set(PipelineFlag, "1");
            using IGraphPlan candidate = executor.Compile(program);
            Assert.True(candidate.Run(inputs, data, bytes, handles), candidate.LastError);

            // Both dispatches use the same shared graph contract, including
            // fallback devices where the flag leaves the original scorer intact.
            Assert.Equal(((IGraphPlanCensus)control).Census.Value.Kernels, ((IGraphPlanCensus)candidate).Census.Value.Kernels);
            Assert.Equal(control.Outputs[0], candidate.Outputs[0]);
            for (int row = 0; row < rows; ++row)
                Assert.Equal(control.Outputs[1].Skip(row * picks).Take(picks).Order(),
                    candidate.Outputs[1].Skip(row * picks).Take(picks).Order());
        }
    }

    private static GraphProgram BuildPrefillProgram(int rows, int pools, int picks, int poolSize, out int[] inputs)
    {
        const long halfRow = Dim * sizeof(ushort), stride = 2 * halfRow;
        var graph = new GraphProgramBuilder(record: true);
        int query = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [Dim, Heads, rows], 0, 0);
        int keys = graph.Leaf(GraphLeafRole.Input, GraphFormat.F16, [Dim * 2, poolSize * pools], 0, 0);
        int weights = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [Heads, rows], 0, 0);
        int mask = graph.Leaf(GraphLeafRole.Input, GraphFormat.F16, [pools, rows], 0, 0);
        int pooled = graph.Op(GraphOp.View, [keys],
            [3, Dim, 1, pools, 1, halfRow, stride * poolSize, 0, stride * (poolSize - 1) + halfRow]);
        int indexer = graph.Op(GraphOp.LightningIndexer, [query, pooled, weights, mask]);
        graph.Output(indexer, rows * pools);
        graph.Output(graph.Op(GraphOp.Cont, [graph.Op(GraphOp.TopK, [indexer], [picks])]), rows * picks);
        inputs = [query, keys, weights, mask];
        return graph.ToProgram(replayable: false, reorder: false);
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2053)]
    [InlineData(32771)]
    public unsafe void MappedDecodeScoresAndTopKMatchTheGatheredKeys(int pools)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        int capacity = pools * 4;
        var rng = new Random(448);
        var query = new float[Dim * Heads];
        var weights = new float[Heads];
        var keys = new Half[Dim * 2 * capacity];
        var keyRows = new int[pools];
        var visibility = new Half[pools];
        for (int p = 0; p < pools; ++p)
        {
            keyRows[p] = 4 * (p * 43 % pools) + 3;
            int start = keyRows[p] * 2 * Dim + Dim;
            for (int d = 0; d < Dim; ++d)
                keys[start + d] = (Half)(rng.NextSingle() * 2 - 1);
            visibility[p] = p >= pools - 9 ? Half.NegativeInfinity : p % 31 == 0 ? (Half)(-0.125f) : (Half)0f;
        }
        for (int i = 0; i < query.Length; ++i) query[i] = rng.NextSingle() * 2 - 1;
        for (int h = 0; h < Heads; ++h) weights[h] = rng.NextSingle() - 0.25f;

        var expected = new float[pools];
        var actual = new float[pools];
        var expectedIds = new float[Picks];
        var actualIds = new float[Picks];
        using var control = new GgmlGraph(64, replayable: true);
        using var lowered = new GgmlGraph(64, replayable: true);
        int[] controlInputs = Build(control, false, pools, out int controlScores, out int controlIds);
        int[] loweredInputs = Build(lowered, true, pools, out int loweredScores, out int loweredIds);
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
                Assert.True(MemoryMarshal.Cast<float, int>(expected.AsSpan())
                    .SequenceEqual(MemoryMarshal.Cast<float, int>(actual.AsSpan())));
                Assert.Equal(expectedIds, actualIds);
                Assert.All(actual.AsSpan(pools - 9).ToArray(), score => Assert.Equal(float.NegativeInfinity, score));
            }
        }

        // The mapped scorer replaces GetRows plus LightningIndexer with one CUDA node.
        long removed = CudaDevice.GetDevice(0).ComputeCapabilityMajor >= 8 ? 1L : 0L;
        Assert.Equal(removed, control.Census()[1] - lowered.Census()[1]);
    }

    private static int[] Build(GgmlGraph graph, bool enable, int pools, out int scores, out int picks)
    {
        int capacity = pools * 4;
        int Input(int type, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, 0, 0);
        int query = Input(GgmlType.F32, Dim, Heads, 1);
        int keys = Input(GgmlType.F16, 2 * Dim, capacity);
        int keyRows = Input(GgmlType.I32, pools);
        int weights = Input(GgmlType.F32, Heads, 1);
        int visibility = Input(GgmlType.F16, pools, 1);
        // The region declares the shape of a decoder's attention. The test evaluates its indexer and selection.
        int attentionQueries = Input(GgmlType.F32, 256, 16, 1);
        int attentionKeys = Input(GgmlType.F16, 256, capacity, 2);
        int attentionValues = Input(GgmlType.F16, 256, capacity, 2);
        int positions = Input(GgmlType.I64, 1);
        ReadOnlySpan<long> options = [4, Picks, capacity, Dim, Heads, 16, 2, 256, Picks * 4 + 3, 6];
        Assert.False(graph.FusedBegin((int)GraphFusion.QsaAttention, [query, keys, attentionQueries, attentionKeys,
            attentionValues, positions], enable ? options : options[..9], [1f / 16f, 1f / MathF.Sqrt(Dim)]));
        int view = graph.Op(GgmlGraphOp.View, [keys], [2, Dim, capacity, 1, 1, 2 * Dim * sizeof(ushort), 0, 0, Dim * sizeof(ushort)]);
        int gathered = graph.Op(GgmlGraphOp.GetRows, view, keyRows);
        int pooled = graph.Op(GgmlGraphOp.Reshape, [gathered], [Dim, 1, pools]);
        scores = graph.Op(GgmlGraphOp.LightningIndexer, [query, pooled, weights, visibility]);
        picks = graph.Op(GgmlGraphOp.Cont, graph.Op(GgmlGraphOp.TopK, [scores], [Picks]));
        graph.FusedEnd([scores, picks]);
        return [query, keys, keyRows, weights, visibility];
    }
}
