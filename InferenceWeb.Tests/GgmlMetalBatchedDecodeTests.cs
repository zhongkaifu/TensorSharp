// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's batched decode attention and K/V stores (tsg_metal_decode_attn.mm): several sequences' rows in three kernels a
/// layer give each sequence the bits its own flash attention and set_rows give it.
/// </summary>
public sealed class GgmlMetalBatchedDecodeTests(ITestOutputHelper output)
{
    /// <summary>Head widths and query heads a key/value head (1, 2, 3, 4, 8, 16: over a long window a threadgroup serves two),
    /// sequence counts to the most a node takes, windows of one block of cells to those ggml gives four simdgroups, and
    /// sequences of different windows and capacities in one node.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(256, 8, 2, 16, 512)]
    [InlineData(256, 16, 2, 5, 768)]
    [InlineData(128, 32, 2, 3, 1536)]
    [InlineData(128, 12, 4, 2, 512)]
    [InlineData(64, 16, 16, 9, 512)]
    [InlineData(64, 8, 4, 64, 256)]
    [InlineData(32, 6, 1, 4, 256)]
    [InlineData(192, 4, 1, 4, 256)]
    [InlineData(256, 8, 1, 3, 4608)]
    [InlineData(128, 16, 4, 4, 4608)]
    public void EverySequenceAttendsAsItsOwnFlashAttentionBitForBit(int dim, int heads, int kvHeads, int sequences, int longest)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        using var graph = new Graph();
        int width = dim * heads;
        float scale = 1f / MathF.Sqrt(dim);
        var random = new Random(7 * dim + heads + sequences);
        var query = new float[width * sequences];
        for (int i = 0; i < query.Length; i++) query[i] = 4f * (random.NextSingle() - 0.5f);
        int q = graph.Input(GgmlType.F32, [dim, heads, sequences], query, sizeof(float));
        var operands = new int[1 + 3 * sequences];
        operands[0] = q;
        var masks = new Half[sequences][];
        for (int s = 0; s < sequences; s++)
        {
            int keys = Math.Min(longest, new[] { 32, 256, 96, 512, 2304, longest }[(s * 5 + 5) % 6]);
            int first = s % 3 == 0 ? 0 : 7 + s % 13, capacity = first + keys + 8 * (s % 4);
            operands[1 + 3 * s] = graph.Window(Values(capacity * dim * kvHeads, random), dim, capacity, kvHeads, first, keys);
            operands[2 + 3 * s] = graph.Window(Values(capacity * dim * kvHeads, random), dim, capacity, kvHeads, first, keys);
            masks[s] = new Half[keys];
            operands[3 + 3 * s] = graph.Input(GgmlType.F16, [keys], masks[s], sizeof(ushort));
        }
        int Separate()
        {
            int joined = -1;
            for (int s = 0; s < sequences; s++)
            {
                int row = graph.Op(GgmlGraphOp.View, [q], [3, dim, 1, heads, 1, dim * 4, dim * 4, 0, (long)s * width * 4]);
                int y = graph.Op(GgmlGraphOp.FlashAttnExt, [row, operands[1 + 3 * s], operands[2 + 3 * s], operands[3 + 3 * s]], [10], [scale]);
                y = graph.Op(GgmlGraphOp.Reshape, [y], [width, 1]);
                joined = joined < 0 ? y : graph.Op(GgmlGraphOp.Concat, [joined, y], [1]);
            }
            return joined;
        }
        Assert.True(graph.Native.FusedBegin((int)GraphFusion.BatchedDenseDecodeAttention, operands, [], [scale]), "the region runs as kernels");
        int batched = Separate();
        graph.Native.FusedEnd([batched]);
        float[] together = graph.Output(batched, query.Length), alone = graph.Output(Separate(), query.Length);
        for (int step = 0; step < 3; step++)
        {
            for (int s = 0; s < sequences; s++)
            {
                // A window's tail, a whole block of cells out of sight, a cell alone in its block, additive values.
                Half[] mask = masks[s];
                int from = s % 4 == 1 ? Math.Min(mask.Length - 1, 33 + s) : 0, to = Math.Max(from, mask.Length - 1 - (s * 11 + step * 7) % 40);
                Array.Fill(mask, Half.NegativeInfinity);
                for (int t = from; t <= to; t++)
                    if (t / 32 % 5 != 3) mask[t] = (Half)(t % 9 == 4 ? -0.625f : 0f);
                mask[from] = Half.Zero;
            }
            graph.Run();
            AssertSameBits(alone, together, $"{dim} wide, {heads} heads over {kvHeads}, {sequences} sequences, replay {step}");
            Assert.True(together.Any(v => v != 0f) && together.All(float.IsFinite));
        }
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(256, 2, 2)]
    [InlineData(64, 16, 16)]
    [InlineData(128, 1, 64)]
    public void EverySequencesRowsGoToItsOwnCell(int dim, int kvHeads, int sequences)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        using var graph = new Graph();
        int width = dim * kvHeads;
        var random = new Random(dim + sequences);
        float[] k = new float[width * sequences], v = new float[width * sequences];
        var nodes = new int[2 + 3 * sequences];
        nodes[0] = graph.Input(GgmlType.F32, [dim, kvHeads, sequences], k, sizeof(float));
        nodes[1] = graph.Input(GgmlType.F32, [dim, kvHeads, sequences], v, sizeof(float));
        var cells = new long[sequences][];
        var expected = new float[2 * sequences][];
        var caches = new float[2 * sequences][];
        for (int s = 0; s < sequences; s++)
        {
            int capacity = 11 + s;
            cells[s] = new long[1];
            for (int c = 0; c < 2; c++)
            {
                Half[] seed = Values(capacity * width, random);
                nodes[2 + 3 * s + c] = graph.State(seed, dim, capacity, kvHeads);
                expected[2 * s + c] = Array.ConvertAll(seed, x => (float)x);
            }
            nodes[4 + 3 * s] = graph.Input(GgmlType.I64, [1], cells[s], sizeof(long));
        }
        Assert.True(graph.Native.FusedBegin((int)GraphFusion.BatchedDecodeKvStores, nodes, [], []), "the region runs as a kernel");
        int effect = -1;
        for (int s = 0; s < sequences; s++)
            for (int c = 0; c < 2; c++)
            {
                int row = graph.Op(GgmlGraphOp.View, [nodes[c]], [3, dim, 1, kvHeads, 1, dim * 4, dim * 4, 0, (long)s * width * 4]);
                if (effect >= 0) graph.Native.Effect(effect);
                effect = graph.Op(GgmlGraphOp.SetRows, [nodes[2 + 3 * s + c], row, nodes[4 + 3 * s]], []);
            }
        graph.Native.FusedEnd([effect]);
        graph.Native.Effect(effect);
        for (int s = 0; s < sequences; s++)
            for (int c = 0; c < 2; c++)
                caches[2 * s + c] = graph.Output(graph.Op(GgmlGraphOp.Cast, [nodes[2 + 3 * s + c]], [GgmlType.F32]), expected[2 * s + c].Length);
        foreach (int offset in new[] { 0, 10, 3 })
        {
            for (int i = 0; i < k.Length; i++) (k[i], v[i]) = (3f * random.NextSingle() - 1.5f, 1e-5f * (random.NextSingle() - 0.5f));
            for (int s = 0; s < sequences; s++)
            {
                int capacity = 11 + s;
                cells[s][0] = (offset + s) % capacity;
                for (int i = 0; i < width; i++)
                {
                    int at = (i / dim * capacity + (int)cells[s][0]) * dim + i % dim;
                    expected[2 * s][at] = (float)(Half)k[s * width + i];
                    expected[2 * s + 1][at] = (float)(Half)v[s * width + i];
                }
            }
            graph.Run();
            for (int c = 0; c < caches.Length; c++) AssertSameBits(expected[c], caches[c], $"cache {c}, offset {offset}");
        }
    }

    /// <summary>ggml's optimizer moves a node ahead of those it shares no operand with, and a node of several sequences names
    /// their caches in its object alone: a product over a cache still reads the rows the same graph stores there.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(GraphFusion.BatchedDecodeKvStores)]
    [InlineData(GraphFusion.SequenceRowWrites)]
    public void AReorderedGraphReadsACacheBehindItsStore(GraphFusion kind)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        const int dim = 32, cells = 8, sequences = 3, cell = 5;
        using var graph = new Graph(reorder: true);
        int[] caches = StoreARowEach(graph, kind, dim, cells, sequences, cell, effect: true);
        int stored = caches.Length / sequences;
        // Each cell's product with ones: the stored row's sum in one of them, the empty cache's zeros in the others.
        int ones = graph.Input(GgmlType.F32, [dim, 1], Enumerable.Repeat(1f, dim).ToArray(), sizeof(float));
        float[][] sums = caches.Select(cache => graph.Output(graph.Op(GgmlGraphOp.MulMat, [cache, ones], []), cells)).ToArray();
        graph.Run();
        for (int s = 0; s < sequences; s++)
            for (int c = 0; c < stored; c++)
            {
                float expected = 2f * Enumerable.Range(s * dim, dim).Sum(i => 1 + (i + c) % 7);
                Assert.Equal(Enumerable.Range(0, cells).Select(t => t == cell ? expected : 0f), sums[s * stored + c]);
            }
    }

    /// <summary>A region that stores runs though nothing reads what it computes and no effect names it: a prompt step that hands the
    /// host nothing reads no output of its last layer, whose states the next step starts from.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(GraphFusion.BatchedDecodeKvStores)]
    [InlineData(GraphFusion.SequenceRowWrites)]
    public void ARegionThatStoresRunsThoughNothingReadsIt(GraphFusion kind)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        const int dim = 32, cells = 8, sequences = 3, cell = 5;
        using var graph = new Graph();
        int[] caches = StoreARowEach(graph, kind, dim, cells, sequences, cell, effect: false);
        int stored = caches.Length / sequences;
        float[][] read = caches.Select(cache => graph.Output(graph.Op(GgmlGraphOp.Cast, [cache], [GgmlType.F32]), dim * cells)).ToArray();
        // (The first run may read the caches before its stores, which nothing in the graph waits for.)
        graph.Run();
        graph.Run();
        for (int s = 0; s < sequences; s++)
            for (int c = 0; c < stored; c++)
                Assert.Equal(Enumerable.Range(0, dim * cells).Select(i => i / dim == cell ? 2f * (1 + (s * dim + i % dim + c) % 7) : 0f), read[s * stored + c]);
    }

    /// <summary>Each sequence's row (two for a K/V store), made by the graph, goes to <paramref name="cell"/> of that sequence's own cache
    /// in a region of <paramref name="kind"/>. Returns the caches; <paramref name="effect"/>: the region's result is an effect of the program.</summary>
    private static int[] StoreARowEach(Graph graph, GraphFusion kind, int dim, int cells, int sequences, int cell, bool effect)
    {
        int stored = kind == GraphFusion.BatchedDecodeKvStores ? 2 : 1;   // rows a sequence: K and V, or one
        // The rows are made by the graph: their store waits for them, and the optimizer looks for nodes to run meanwhile.
        var rows = new int[stored];
        for (int c = 0; c < stored; c++)
        {
            float[] values = Enumerable.Range(0, dim * sequences).Select(i => (float)(1 + (i + c) % 7)).ToArray();
            rows[c] = graph.Op(GgmlGraphOp.Scale, [graph.Input(GgmlType.F32, stored == 2 ? [dim, 1, sequences] : [dim, sequences], values, sizeof(float))], [], [2f]);
        }
        var operands = new List<int>(rows);
        var caches = new int[sequences * stored];
        for (int s = 0; s < sequences; s++)
        {
            for (int c = 0; c < stored; c++) operands.Add(caches[s * stored + c] = graph.State(new Half[dim * cells], dim, cells, 1));
            operands.Add(graph.Input(GgmlType.I64, [1], new long[] { cell }, sizeof(long)));
        }
        Assert.True(graph.Native.FusedBegin((int)kind, operands.ToArray(), stored == 2 ? [] : [0L], []), "the region runs as a kernel");
        int store = -1;
        for (int s = 0; s < sequences; s++)
            for (int c = 0; c < stored; c++)
            {
                int row = graph.Op(GgmlGraphOp.View, [rows[c]], [3, dim, 1, 1, 1, dim * 4, dim * 4, 0, (long)s * dim * 4]);
                if (store >= 0) graph.Native.Effect(store);
                store = graph.Op(GgmlGraphOp.SetRows, [caches[s * stored + c], row, operands[stored + s * (stored + 1) + stored]], []);
            }
        graph.Native.FusedEnd([store]);
        if (effect) graph.Native.Effect(store);
        return caches;
    }

    /// <summary>A model's decode steps of several requests give every request the bits its sequences' own ops give, with the
    /// regions served: four query heads a key/value head (Mistral 3); Gemma 4 with sliding-window layers past their rings'
    /// first lap and layers that attend another layer's cache; Muse Glimmer, LFM3 and Inkling 2, whose graphs ggml reorders
    /// (Inkling 2's own attention reads the caches in products); Qwen 3.8, reordered too, with delta-net layers and sparse
    /// attention layers that pool their indexer keys, below the budget from which they select (their attention is dense) and
    /// past it.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("mistral3")]
    [InlineData("gemma4")]
    [InlineData("glimmer")]
    [InlineData("lfm3")]
    [InlineData("inkling2")]
    [InlineData("qwen4exp")]
    [InlineData("qwen4exp, selecting")]
    public void AModelsBatchedDecodeKeepsEveryRequestsBits(string family)
    {
        using var cacheFormat = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string directory = Directory.CreateTempSubdirectory("ts-batched-decode-").FullName;
        try
        {
            string path = Path.Combine(directory, "model.gguf");
            path = family switch
            {
                "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(path),
                "glimmer" => new MuseGlimmerSyntheticModelBuilder().Write(path),
                "lfm3" => new Lfm3SyntheticModelBuilder { HeadDimension = 64 }.Write(path),
                "inkling2" => new Inkling2SyntheticModelBuilder { HeadDim = 32, Looped = false }.Write(path),
                "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(path, indexerTopK: 4096),
                "qwen4exp, selecting" => Qwen4ExpSyntheticModelBuilder.Write(path),
                _ => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", KeyLength = 64 }.Write(path),
            };
            var kinds = new List<GraphFusion> { GraphFusion.BatchedDecodeKvStores };
            if (family is not ("qwen4exp, selecting" or "inkling2")) kinds.Add(GraphFusion.BatchedDenseDecodeAttention);
            if (family.StartsWith("qwen4exp", StringComparison.Ordinal))
                kinds.AddRange([GraphFusion.SequenceRowWrites, GraphFusion.SequenceRowReads]);
            GgmlGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Metal);
            (float[][] Rows, long[] Served, long Mixers) Decode(bool together)
            {
                long[] before = kinds.Select(executor.RegionsServed).ToArray();
                long mixers = executor.RegionsServed(GraphFusion.DeltaNetStep);
                using ModelBase model = ModelBase.Create(path, BackendType.GgmlMetal);
                ((StandardDecoderModel)model).BatchedDecodeAttentionDisabledForTests = !together;
                // The regions of a GPU without the tensor API; with it a step's attention is one (MetalStepAttentionTests).
                ((StandardDecoderModel)model).StepAttentionRegionDisabledForTests = true;
                if (model is Qwen35RuntimeModel qwen) qwen.BatchedDecodeRegionsDisabledForTests = !together;
                var slots = Assert.IsAssignableFrom<IBatchedPagedModel>(model);
                string[] ids = ["a", "b", "c"];
                foreach (string id in ids) Assert.True(slots.BindSequenceCache(id));
                var logits = new float[ids.Length][];
                // The first request reaches the last cell of Gemma 4's ring (208 + 512 cells, 768 aligned) while it decodes.
                int[] length = new int[ids.Length];
                foreach (int[] chunk in new int[][] { [400, 2, 7], [360, 3, 250] })
                {
                    int[][] prompts = chunk.Select((n, s) => Enumerable.Range(length[s], n).Select(i => 1 + (i * 7 + s * 3 + i / 5) % 14).ToArray()).ToArray();
                    Assert.True(slots.TryForwardBatchedFusedPrefill(ids, prompts, (int[])length.Clone(), logits));
                    for (int s = 0; s < ids.Length; s++) length[s] += chunk[s];
                }
                var rows = new List<float[]>();
                for (int step = 0; step < 24; step++)
                {
                    int[] tokens = [1 + step * 3 % 13, 2 + step * 5 % 11, 3 + step * 7 % 9];
                    Assert.True(slots.TryForwardBatchedFusedDecode(ids, tokens, length.Select(n => n + step).ToArray(), logits));
                    rows.AddRange(logits.Select(row => (float[])row.Clone()));
                }
                return (rows.ToArray(), kinds.Select((kind, i) => executor.RegionsServed(kind) - before[i]).ToArray(),
                    executor.RegionsServed(GraphFusion.DeltaNetStep) - mixers);
            }
            var alone = Decode(together: false);
            var together = Decode(together: true);
            output.WriteLine($"{family}: " + string.Join(", ", kinds.Select((kind, i) => $"{kind} {together.Served[i]}")));
            Assert.All(alone.Served, served => Assert.Equal(0, served));
            Assert.All(together.Served, served => Assert.True(served > 0));
            // A delta-net layer's mixer is one kernel for every request's row, or one for each request.
            if (family.StartsWith("qwen4exp", StringComparison.Ordinal)) Assert.Equal(3 * together.Mixers, alone.Mixers);
            for (int r = 0; r < alone.Rows.Length; r++) AssertSameBits(alone.Rows[r], together.Rows[r], $"{family}, row {r}");
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static Half[] Values(int count, Random random)
    {
        var values = new Half[count];
        for (int i = 0; i < count; i++) values[i] = (Half)(2f * random.NextSingle() - 1f);
        return values;
    }

    private static void AssertSameBits(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        int differ = 0, at = -1;
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]) && ++differ == 1) at = i;
        Assert.True(differ == 0, differ == 0 ? "" : $"{what}: {differ} of {expected.Length} values differ, the first at {at}: {expected[at]:R} and {actual[at]:R}");
    }

    /// <summary>A replayable native graph with its pinned inputs, states and outputs.</summary>
    private sealed class Graph(bool reorder = false) : IDisposable
    {
        private readonly List<GCHandle> _pins = [];
        private readonly List<nint> _states = [];
        private readonly List<int> _inputs = [];
        private readonly List<nint> _data = [];
        private readonly List<long> _bytes = [];

        public GgmlGraph Native { get; } = new(4096, replayable: true, reorder);

        private nint Pin(Array values)
        {
            GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
            _pins.Add(pin);
            return pin.AddrOfPinnedObject();
        }

        public int Op(GgmlGraphOp op, int[] sources, long[] parameters, float[] floats = null) => Native.Op(op, sources, parameters, floats ?? []);

        public int Input(int type, long[] shape, Array values, int elementBytes)
        {
            int node = Native.Leaf(GgmlLeafRole.Input, type, shape, nint.Zero, 0);
            _inputs.Add(node);
            _data.Add(Pin(values));
            _bytes.Add(values.LongLength * elementBytes);
            return node;
        }

        public int State(Half[] values, int dim, int capacity, int heads)
        {
            nint key = Pin(values);
            _states.Add(key);
            return Native.Leaf(GgmlLeafRole.State, GgmlType.F16, [dim, capacity, heads], key, values.LongLength * sizeof(ushort));
        }

        public int Window(Half[] values, int dim, int capacity, int heads, int first, int keys)
            => Native.Op(GgmlGraphOp.KvWindow, [State(values, dim, capacity, heads)], [dim, capacity, heads, first, keys, (long)GgmlType.F16, 1, 0], []);

        public float[] Output(int node, int count)
        {
            var values = new float[count];
            Native.Output(node, Pin(values), count * sizeof(float));
            return values;
        }

        public void Run() => Assert.True(Native.Run(_inputs.ToArray(), _data.ToArray(), _bytes.ToArray()), GgmlBasicOps.LastNativeError());

        public void Dispose()
        {
            Native.Dispose();
            foreach (nint key in _states) GgmlBasicOps.InvalidateHostBuffer(key);
            foreach (GCHandle pin in _pins) pin.Free();
        }
    }
}
