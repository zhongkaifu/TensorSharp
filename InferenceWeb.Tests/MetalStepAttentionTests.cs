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
using TensorSharp.Runtime.Speculative;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's attention of a step of few rows (GraphFusion.StepAttention, tsg_metal_step_attn.h), every sequence's over its own caches
/// or over the blocks of them that its rows select (GraphFusion.SelectedStepAttention), a drafter's over its rings
/// (GraphFusion.RingStepAttention, and GraphFusion.RingKeys, the writes alone), and the keys of an index of blocks that such a step writes
/// (GraphFusion.BatchedQsaKeys): the values in double precision to what the halves leave of them, a lone sequence's rows the same in every
/// window, and nothing written beside the rows' own cells.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalStepAttentionTests(ITestOutputHelper output) : IDisposable
{
    private const int Floats = sizeof(float), Longs = sizeof(long), Ints = sizeof(int);
    private const float Eps = 1e-6f, Base = 1e7f;

    /// <summary>How far a key that the kernels norm and turn may be from the exact one, relative to it or to 1.</summary>
    private const double KeyRounding = 2e-3;

    private const int OtherParts = GgmlMetalStepKernels.Dense | GgmlMetalStepKernels.Experts | GgmlMetalStepKernels.HyperConnections | GgmlMetalStepKernels.DeltaNets
        | GgmlMetalStepKernels.Draft;

    private readonly string _dir = Directory.CreateTempSubdirectory("ts-step-attention-").FullName;
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        Directory.Delete(_dir, recursive: true);
    }

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(GgmlBackendType.Metal);

    private static long Served(GraphFusion kind, Action run)
    {
        long before = Executor.RegionsServed(kind);
        run();
        return Executor.RegionsServed(kind) - before;
    }

    private static float[] Normal(Random random, int count, double scale)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++)
            values[i] = (float)(scale * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        return values;
    }

    /// <summary>An attention's shape, the norms of its queries and keys, and rows of its projections: q and the gates [heads * width]
    /// interleaved head by head, then k and v [kv heads * width].</summary>
    private sealed class Layer : IDisposable
    {
        public readonly int Heads, KvHeads, Width, Turned;
        public readonly bool Gated;
        public readonly float[] QueryNorm, KeyNorm;
        private readonly GCHandle _q, _k;

        public Layer(int heads, int kvHeads, int width, bool gated, int turned, int seed = 3)
        {
            (Heads, KvHeads, Width, Gated, Turned) = (heads, kvHeads, width, gated, turned);
            var random = new Random(seed);
            QueryNorm = Normal(random, width, 0.2).Select(v => 1 + v).ToArray();
            KeyNorm = Normal(random, width, 0.2).Select(v => 1 + v).ToArray();
            (_q, _k) = (GCHandle.Alloc(QueryNorm, GCHandleType.Pinned), GCHandle.Alloc(KeyNorm, GCHandleType.Pinned));
        }

        public int QueryStride => Gated ? 2 * Width : Width;
        public int Packed => Heads * QueryStride + 2 * KvHeads * Width;
        public int KeysAt => Heads * QueryStride;
        public int ValuesAt => KeysAt + KvHeads * Width;
        public float[][] Rows(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => Normal(random, Packed, 1.7)).ToArray();
        }

        public int[] Norms(GraphProgramBuilder g)
            => [g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [Width], _q.AddrOfPinnedObject(), Floats * Width),
                g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [Width], _k.AddrOfPinnedObject(), Floats * Width)];

        public void Dispose()
        {
            foreach (GCHandle pin in new[] { _q, _k })
            {
                Executor.Invalidate(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }
    }

    /// <summary>Values that a sequence keeps on the device, a K or V cache [width, capacity, heads] or an index's [width, capacity]: halves,
    /// or floats, which the kernels do not take.</summary>
    private sealed class Cache : IDisposable
    {
        private readonly bool _floats;
        private readonly Array _values;
        private readonly GCHandle _pin;
        private readonly long[] _shape;

        public Cache(bool floats, int seed, params long[] shape)
        {
            (_floats, _shape) = (floats, shape);
            Start = Array.ConvertAll(Normal(new Random(seed), (int)shape.Aggregate(1L, (a, b) => a * b), 1), v => Kept(v));
            _values = floats ? new float[Start.Length] : new Half[Start.Length];
            _pin = GCHandle.Alloc(_values, GCHandleType.Pinned);
            Reset();
        }

        public float[] Start { get; }

        /// <summary>A value as the cache keeps it.</summary>
        public float Kept(double value) => _floats ? (float)value : (float)(Half)value;

        /// <summary>Multiplies every cell's values, before the first step.</summary>
        public void Scale(Func<int, double> ofCell)
        {
            for (int i = 0; i < Start.Length; i++) Start[i] = Kept(Start[i] * ofCell((int)(i / _shape[0] % _shape[1])));
            Reset();
        }

        public int Leaf(GraphProgramBuilder g)
            => g.Leaf(GraphLeafRole.State, _floats ? GraphFormat.F32 : GraphFormat.F16, _shape, _pin.AddrOfPinnedObject(), (_floats ? 4L : 2L) * Start.Length);

        public void Reset()
        {
            if (_values is Half[] halves)
                for (int i = 0; i < halves.Length; i++) halves[i] = (Half)Start[i];
            else Start.CopyTo(_values, 0);
            Executor.Invalidate(_pin.AddrOfPinnedObject());
        }

        /// <summary>The values as a later graph reads them.</summary>
        public float[] Read()
        {
            var g = new GraphProgramBuilder(record: true);
            g.Output(g.Op(GraphOp.Cast, [Leaf(g)], [GraphFormat.F32]), _values.Length);
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([], [], []), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }

        public void Dispose()
        {
            Executor.Invalidate(_pin.AddrOfPinnedObject());
            _pin.Free();
        }
    }

    /// <summary>An index of blocks of <see cref="Block"/> cells by which a layer's rows select what they see: the norm of a row's queries
    /// of it and the blocks that a row keeps.</summary>
    private sealed class Selection : IDisposable
    {
        public const int Width = 128, Queries = 4, Block = 4;
        public readonly int Kept, Turned;
        public readonly float[] Norm;
        private readonly GCHandle _norm;

        public Selection(int kept, int turned)
        {
            (Kept, Turned) = (kept, turned);
            Norm = Normal(new Random(8), Width, 0.2).Select(v => 1 + v).ToArray();
            _norm = GCHandle.Alloc(Norm, GCHandleType.Pinned);
        }

        public int NormLeaf(GraphProgramBuilder g) => g.Leaf(GraphLeafRole.Weight, GraphFormat.F32, [Width], _norm.AddrOfPinnedObject(), Floats * Width);

        /// <summary>The scores of the blocks complete at a row's cell: the sum of its queries' positive products with a block's key.</summary>
        public double[] Scores(Sequence of, float[] asks, int cell, int position)
        {
            double[][] queries = Enumerable.Range(0, Queries).Select(h => Prepared(asks.AsSpan(h * Width, Width), Norm, Turned, position)).ToArray();
            return Enumerable.Range(0, (cell + 1) / Block).Select(b =>
            {
                int key = (b * Block + Block - 1) * 2 * Width + Width;
                return queries.Sum(q =>
                {
                    double sum = 0;
                    for (int i = 0; i < Width; i++) sum += q[i] * of.Index.Start[key + i];
                    return Math.Max(sum, 0);
                });
            }).ToArray();
        }

        /// <summary>The cells that a row sees: those of the blocks it keeps, of equal scores the earlier, and those behind the last complete one.</summary>
        public int[] Cells(double[] scores, int cell)
            => Enumerable.Range(0, scores.Length).OrderByDescending(b => scores[b]).Take(Kept).Order().SelectMany(b => Enumerable.Range(b * Block, Block))
                .Concat(Enumerable.Range(scores.Length * Block, cell + 1 - scores.Length * Block)).ToArray();

        /// <summary>Queries for every row of the parts whose last block kept scores a hundredth more than the first one left out: a choice that
        /// the halves of the kernels do not turn.</summary>
        public float[][] Asks(Part[] parts, int seed)
        {
            var random = new Random(seed);
            var rows = new List<float[]>();
            foreach (Part p in parts)
                for (int r = 0; r < p.Count; r++)
                {
                    float[] asks;
                    double[] scores;
                    do
                    {
                        asks = Normal(random, Width * Queries, 1.4);
                        scores = Scores(p.Of, asks, p.First + r, p.First + r + p.Ahead).OrderDescending().ToArray();
                    }
                    while (scores.Length > Kept && scores[Kept - 1] < 1.01 * scores[Kept]);
                    rows.Add(asks);
                }
            return rows.ToArray();
        }

        public void Dispose()
        {
            Executor.Invalidate(_norm.AddrOfPinnedObject());
            _norm.Free();
        }
    }

    private sealed class Sequence(Layer layer, int capacity, int seed, bool ring = false, bool indexed = false, bool floats = false) : IDisposable
    {
        public readonly Cache K = new(floats, seed, layer.Width, capacity, layer.KvHeads), V = new(floats, seed + 1000, layer.Width, capacity, layer.KvHeads);
        public readonly Cache Index = indexed ? new(false, seed + 2000, 2 * Selection.Width, capacity) : null;
        public int Capacity => capacity;
        public bool IsRing => ring;
        public void Reset() { K.Reset(); V.Reset(); }
        public void Dispose() { K.Dispose(); V.Dispose(); Index?.Dispose(); }
    }

    /// <summary>A sequence's rows of a step: how many, the cell of the first (round a ring's end), what its position is ahead of its cell,
    /// for a ring the cells that every row sees, from the first of a pair on as many as its second, and for rows that select theirs those.</summary>
    private readonly record struct Part(Sequence Of, int First, int Count, int Ahead = 0, (int First, int Count)[] Sees = null, int[][] Selected = null)
    {
        public int Cell(int row) => (First + row) % Of.Capacity;

        public int[] Cells(int row)
        {
            if (Selected != null) return Selected[row];
            int capacity = Of.Capacity;
            return Sees == null ? Enumerable.Range(0, First + row + 1).ToArray() : Enumerable.Range(Sees[row].First, Sees[row].Count).Select(c => c % capacity).ToArray();
        }
    }

    /// <summary>A step's graph, which runs at any cells of its sequences below <paramref name="window"/>. The region's own ops stand in for
    /// an attention: a step that ran them returns NaN.</summary>
    private sealed class Step : IDisposable
    {
        private readonly Layer _layer;
        private readonly Sequence[] _sequences;
        private readonly int[] _counts;
        private readonly int[] _nodes;
        private readonly IGraphPlan _plan;
        private readonly bool _selects;

        public Step(Layer layer, Sequence[] sequences, int[] counts, int window, bool packed, Selection selection = null, int block = Selection.Block)
        {
            (_layer, _sequences, _counts, _selects) = (layer, sequences, counts, selection != null);
            int rows = counts.Sum(), d = layer.Width;
            bool ring = sequences[0].IsRing;
            var g = new GraphProgramBuilder(record: true);
            var nodes = new List<int>();
            int Input(int format, int size, params long[] shape)
            {
                nodes.Add(g.Leaf(GraphLeafRole.Input, format, shape, IntPtr.Zero, size * shape.Aggregate(1L, (a, b) => a * b)));
                return nodes[^1];
            }
            int q, k, v, gate = -1;
            if (packed)
            {
                int all = Input(GraphFormat.F32, Floats, layer.Packed, rows);
                int Block(int heads, long stride, long at) => g.Op(GraphOp.View, [all], [3, d, heads, rows, 1, Floats * stride, Floats * (long)layer.Packed, 0, Floats * at]);
                q = Block(layer.Heads, layer.QueryStride, 0);
                if (layer.Gated) gate = Block(layer.Heads, layer.QueryStride, d);
                k = Block(layer.KvHeads, d, layer.KeysAt);
                v = Block(layer.KvHeads, d, layer.ValuesAt);
            }
            else
            {
                q = Input(GraphFormat.F32, Floats, d, layer.Heads, rows);
                if (layer.Gated) gate = Input(GraphFormat.F32, Floats, d, layer.Heads, rows);
                k = Input(GraphFormat.F32, Floats, d, layer.KvHeads, rows);
                v = Input(GraphFormat.F32, Floats, d, layer.KvHeads, rows);
            }
            Packs = packed;
            int positions = Input(GraphFormat.I32, Ints, rows);
            var operands = new List<int> { q, k, v };
            operands.AddRange(layer.Norms(g));
            operands.Add(positions);
            if (layer.Gated) operands.Add(gate);
            if (ring) operands.Add(Input(GraphFormat.I32, Ints, 2 * rows));
            if (_selects) operands.AddRange([Input(GraphFormat.F32, Floats, Selection.Width, Selection.Queries, rows), selection.NormLeaf(g)]);
            for (int s = 0; s < sequences.Length; s++)
            {
                operands.AddRange([sequences[s].K.Leaf(g), sequences[s].V.Leaf(g), Input(GraphFormat.I64, Longs, counts[s])]);
                if (_selects) operands.Add(sequences[s].Index.Leaf(g));
            }
            g.BeginFused(ring ? GraphFusion.RingStepAttention : _selects ? GraphFusion.SelectedStepAttention : GraphFusion.StepAttention, operands.ToArray(),
                ring ? [layer.Turned, sequences.Length]
                    : _selects ? [layer.Gated ? 1 : 0, layer.Turned, window, block, selection.Kept, sequences.Length]
                    : [layer.Gated ? 1 : 0, layer.Turned, window, sequences.Length],
                [Eps, Base, 1, 1, 1 / MathF.Sqrt(d)]);
            int result = g.Op(GraphOp.Reshape, [g.Op(GraphOp.Scale, [g.Op(GraphOp.Cont, q)], [], [float.NaN])], [(long)d * layer.Heads, rows]);
            g.EndFused([result]);
            g.Output(g.Op(GraphOp.Scale, [result], [], [1f]), (long)d * layer.Heads * rows);
            _nodes = nodes.ToArray();
            _plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
        }

        private bool Packs { get; }

        public float[][] Run(float[][] rows, Part[] parts, float[][] asks = null)
            => Run(rows, parts.Select(p => p.First).ToArray(), parts.Select(p => p.Ahead).ToArray(), parts.Select(p => p.Sees).ToArray(), asks);

        /// <summary>The rows' outputs at these first cells, for rows that select what they see by these queries.</summary>
        public float[][] Run(float[][] rows, int[] firsts, int[] ahead = null, (int First, int Count)[][] sees = null, float[][] asks = null)
        {
            int d = _layer.Width, n = rows.Length;
            var values = new List<Array>();
            float[] Heads(int count, int stride, int at) => rows.SelectMany(r => Enumerable.Range(0, count).SelectMany(h => r[(at + h * stride)..(at + h * stride + d)])).ToArray();
            if (Packs) values.Add(rows.SelectMany(r => r).ToArray());
            else
            {
                values.Add(Heads(_layer.Heads, _layer.QueryStride, 0));
                if (_layer.Gated) values.Add(Heads(_layer.Heads, _layer.QueryStride, d));
                values.Add(Heads(_layer.KvHeads, d, _layer.KeysAt));
                values.Add(Heads(_layer.KvHeads, d, _layer.ValuesAt));
            }
            values.Add(_counts.SelectMany((count, s) => Enumerable.Range(firsts[s] + (ahead?[s] ?? 0), count)).ToArray());
            if (_sequences[0].IsRing) values.Add(sees.SelectMany(s => s).SelectMany(row => new[] { row.First, row.Count }).ToArray());
            if (_selects) values.Add(asks.SelectMany(row => row).ToArray());
            for (int s = 0; s < _counts.Length; s++) values.Add(Enumerable.Range(firsts[s], _counts[s]).Select(c => (long)(c % _sequences[s].Capacity)).ToArray());
            float[] all = RunPlan(_plan, _nodes, values);
            int width = d * _layer.Heads;
            return Enumerable.Range(0, n).Select(r => all[(r * width)..((r + 1) * width)]).ToArray();
        }

        public void Dispose() => _plan.Dispose();
    }

    private static float[] RunPlan(IGraphPlan plan, int[] nodes, List<Array> values)
    {
        GCHandle[] pins = values.Select(v => GCHandle.Alloc(v, GCHandleType.Pinned)).ToArray();
        try
        {
            Assert.True(plan.Run(nodes, pins.Select(p => p.AddrOfPinnedObject()).ToArray(), values.Select(v => (long)Buffer.ByteLength(v)).ToArray()), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    /// <summary>A head normed and turned at a position.</summary>
    private static double[] Prepared(ReadOnlySpan<float> head, float[] norm, int turned, int position) => Prepared(ToDoubles(head), norm, turned, position);

    private static double[] ToDoubles(ReadOnlySpan<float> values)
    {
        var result = new double[values.Length];
        for (int i = 0; i < result.Length; i++) result[i] = values[i];
        return result;
    }

    private static double[] Prepared(double[] head, float[] norm, int turned, int position)
    {
        int d = head.Length;
        double unit = 1 / Math.Sqrt(head.Sum(v => v * v) / d + Eps);
        double[] y = head.Select((v, i) => v * unit * norm[i]).ToArray();
        for (int i = 0; i < turned / 2; i++)
        {
            (double sin, double cos) = Math.SinCos(position * Math.Pow(Base, -2.0 * i / turned));
            (y[i], y[i + turned / 2]) = (y[i] * cos - y[i + turned / 2] * sin, y[i] * sin + y[i + turned / 2] * cos);
        }
        return y;
    }

    /// <summary>A sequence's caches as a step leaves them: what they held, and the keys and values of its rows, the first of which is the
    /// step's row <paramref name="at"/>, rounded as a cache keeps them.</summary>
    private static (double[] K, double[] V) Written(Layer layer, Part p, float[][] rows, int at)
    {
        int d = layer.Width;
        double[] k = ToDoubles(p.Of.K.Start), values = ToDoubles(p.Of.V.Start);
        for (int r = 0; r < p.Count; r++)
            for (int kv = 0; kv < layer.KvHeads; kv++)
            {
                long cell = ((long)kv * p.Of.Capacity + p.Cell(r)) * d;
                double[] key = Prepared(rows[at + r].AsSpan(layer.KeysAt + kv * d, d), layer.KeyNorm, layer.Turned, p.First + r + p.Ahead);
                for (int i = 0; i < d; i++) (k[cell + i], values[cell + i]) = (p.Of.K.Kept(key[i]), p.Of.V.Kept(rows[at + r][layer.ValuesAt + kv * d + i]));
            }
        return (k, values);
    }

    /// <summary>The rows in double precision over what their caches held and their own keys and values; and the caches as the step leaves
    /// them.</summary>
    private static (double[][] Rows, (double[] K, double[] V)[] Caches) Exact(Layer layer, Part[] parts, float[][] rows)
    {
        int d = layer.Width, group = layer.Heads / layer.KvHeads;
        var results = new List<double[]>();
        var caches = new List<(double[], double[])>();
        int at = 0;
        foreach (Part p in parts)
        {
            (double[] k, double[] values) = Written(layer, p, rows, at);
            for (int r = 0; r < p.Count; r++)
            {
                var y = new double[layer.Heads * d];
                int[] cells = p.Cells(r);
                for (int h = 0; h < layer.Heads; h++)
                {
                    double[] q = Prepared(rows[at + r].AsSpan(h * layer.QueryStride, d), layer.QueryNorm, layer.Turned, p.First + r + p.Ahead);
                    long first = (long)(h / group) * p.Of.Capacity * d;
                    double[] score = Array.ConvertAll(cells, c =>
                    {
                        double sum = 0;
                        for (int i = 0; i < d; i++) sum += q[i] * k[first + (long)c * d + i];
                        return sum / Math.Sqrt(d);
                    });
                    double most = score.Max(), total = 0;
                    for (int c = 0; c < cells.Length; c++)
                    {
                        double w = Math.Exp(score[c] - most);
                        total += w;
                        for (int i = 0; i < d; i++) y[h * d + i] += w * values[first + (long)cells[c] * d + i];
                    }
                    for (int i = 0; i < d; i++)
                        y[h * d + i] /= total * (layer.Gated ? 1 + Math.Exp(-(double)rows[at + r][h * layer.QueryStride + d + i]) : 1);
                }
                results.Add(y);
            }
            caches.Add((k, values));
            at += p.Count;
        }
        return (results.ToArray(), caches.ToArray());
    }

    /// <summary>The largest error of a head's output, relative to that output.</summary>
    private static double Worst(Layer layer, float[] row, double[] exact)
    {
        double worst = 0;
        for (int h = 0; h < layer.Heads; h++)
        {
            double error = 0, size = 0;
            for (int i = h * layer.Width; i < (h + 1) * layer.Width; i++)
            {
                error += (row[i] - exact[i]) * (row[i] - exact[i]);
                size += exact[i] * exact[i];
            }
            worst = Math.Max(worst, double.IsNaN(error) ? double.PositiveInfinity : Math.Sqrt(error / size));
        }
        return worst;
    }

    /// <summary>The cells of the rows hold the keys and values to a unit in the last place, all others their bits.</summary>
    private static void HoldsItsRows(Layer layer, Part p, (double[] K, double[] V) exact, string what)
    {
        foreach ((Cache cache, double[] expected, bool rounded) in new[] { (p.Of.K, exact.K, true), (p.Of.V, exact.V, false) })
        {
            float[] now = cache.Read();
            for (int i = 0; i < now.Length; i++)
            {
                int cell = i / layer.Width % p.Of.Capacity;
                bool own = (cell - p.Cell(0) + p.Of.Capacity) % p.Of.Capacity < p.Count;
                double allowed = own && rounded ? KeyRounding * Math.Max(1, Math.Abs(expected[i])) : 0;
                if (!(Math.Abs(now[i] - expected[i]) <= allowed)) Assert.Fail($"{what}: cell {cell}, value {i % layer.Width} is {now[i]:G9}, not {expected[i]:G9}");
            }
        }
    }

    private static void SameBits(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                Assert.Fail($"{what}: value {i} is {actual[i]:G9}, not {expected[i]:G9}");
    }

    private static int Bucket(int cells) => (cells + 63) / 64 * 64;

    /// <summary>Each row attends the cells of its own sequence up to its own, whatever the others' lengths and rows; a step writes its
    /// rows' keys and values and nothing else, the last cell of a cache among them.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(16, 2, 256, true, 64, 384, new[] { 1 }, new[] { 300 }, 0)]
    [InlineData(16, 2, 256, true, 64, 384, new[] { 8 }, new[] { 0 }, 0)]
    [InlineData(16, 2, 256, true, 64, 320, new[] { 4, 4, 4 }, new[] { 0, 57, 316 }, 5)]
    [InlineData(16, 2, 256, true, 64, 192, new[] { 1, 9, 16, 3, 2 }, new[] { 191, 31, 100, 32, 0 }, 0)]
    [InlineData(16, 2, 256, false, 256, 128, new[] { 7, 12 }, new[] { 90, 3 }, 1000)]
    [InlineData(8, 4, 256, true, 0, 128, new[] { 16, 5 }, new[] { 100, 60 }, 0)]
    [InlineData(32, 8, 128, true, 128, 256, new[] { 1, 1, 1, 1 }, new[] { 10, 255, 127, 128 }, 3)]
    [InlineData(32, 4, 128, false, 128, 256, new[] { 15 }, new[] { 200 }, 0)]
    [InlineData(6, 6, 128, true, 64, 128, new[] { 2, 6 }, new[] { 126, 40 }, 0)]
    [InlineData(48, 3, 128, true, 32, 128, new[] { 5, 4 }, new[] { 100, 0 }, 0)]
    [InlineData(64, 1, 128, false, 128, 128, new[] { 3 }, new[] { 61 }, 0)]
    public void EveryRowAttendsItsSequencesCells(int heads, int kvHeads, int width, bool gated, int turned, int capacity, int[] counts, int[] firsts, int ahead)
    {
        using var layer = new Layer(heads, kvHeads, width, gated, turned);
        Sequence[] sequences = counts.Select((_, s) => new Sequence(layer, capacity, 50 + s)).ToArray();
        try
        {
            Part[] parts = counts.Select((count, s) => new Part(sequences[s], firsts[s], count, ahead * s)).ToArray();
            float[][] rows = layer.Rows(counts.Sum(), 9);
            int window = Math.Min(capacity, Bucket(parts.Max(p => p.First + p.Count)));
            var y = new float[2][][];
            Assert.Equal(2, Served(GraphFusion.StepAttention, () =>
            {
                for (int packed = 0; packed < 2; packed++)
                {
                    foreach (Sequence s in sequences) s.Reset();
                    using var step = new Step(layer, sequences, counts, window, packed != 0);
                    y[packed] = step.Run(rows, parts);
                }
            }));
            (double[][] exact, (double[], double[])[] caches) = Exact(layer, parts, rows);
            double worst = 0;
            for (int r = 0; r < rows.Length; r++)
            {
                worst = Math.Max(worst, Worst(layer, y[0][r], exact[r]));
                SameBits(y[0][r], y[1][r], $"row {r}, the projections' blocks packed");
            }
            output.WriteLine($"{heads}/{kvHeads} heads of {width}, {counts.Length} sequences: within {worst:E2}");
            Assert.True(worst <= 1.2e-3, $"{worst:E2}");
            for (int s = 0; s < parts.Length; s++) HoldsItsRows(layer, parts[s], caches[s], $"sequence {s}");
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }

    /// <summary>Scores far below and above one another, the largest rising along the cells, falling, or standing in few cells or one: a
    /// row's sums follow its largest score so far, and the shares' theirs. (A score of 40 is out by a hundredth, for its factors are
    /// halves, and its weight by as much.)</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void ScoresOfAnySizeWeighAsTheyShould(int pattern)
    {
        using var layer = new Layer(16, 2, 256, true, 64);
        using var a = new Sequence(layer, 512, 60);
        using var b = new Sequence(layer, 512, 61);
        foreach (Sequence s in new[] { a, b })
            s.K.Scale(cell => pattern switch
            {
                0 => 0.02 * cell,
                1 => 0.02 * (512 - cell),
                2 => cell % 97 == 41 ? 40 : 1,
                _ => cell == 333 ? 30 : 0.01,
            });
        Part[] parts = [new(a, 500, 8), new(b, 301, 3)];
        float[][] rows = layer.Rows(11, 14), y;
        using (var step = new Step(layer, [a, b], [8, 3], 512, packed: true)) y = step.Run(rows, [500, 301]);
        (double[][] exact, _) = Exact(layer, parts, rows);
        double worst = Enumerable.Range(0, rows.Length).Max(r => Worst(layer, y[r], exact[r]));
        output.WriteLine($"pattern {pattern}: within {worst:E2}");
        Assert.True(worst <= 1.5e-2, $"{worst:E2}");
    }

    /// <summary>Alone in its step, a sequence's row has the same bits in a window of any rows and as a decode row, before and past the 32
    /// cells that a kernel reads at a time.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(16, 2, 256, true, 64, 24)]
    [InlineData(16, 2, 256, true, 64, 1000)]
    [InlineData(32, 8, 128, false, 128, 120)]
    [InlineData(12, 3, 128, true, 128, 500)]
    public void ALoneSequencesRowsAreTheSameInEveryWindow(int heads, int kvHeads, int width, bool gated, int turned, int first)
    {
        using var layer = new Layer(heads, kvHeads, width, gated, turned);
        using var sequence = new Sequence(layer, 1100, 4);
        float[][] rows = layer.Rows(16, 21);
        float[][] whole = null;
        foreach (int count in new[] { 16, 1, 2, 3, 5, 8, 13 })
        {
            sequence.Reset();
            var y = new List<float[]>();
            for (int at = 0; at < 16; at += count)
            {
                int n = Math.Min(count, 16 - at);
                using var step = new Step(layer, [sequence], [n], Bucket(first + at + n), packed: true);
                y.AddRange(step.Run(rows[at..(at + n)], [first + at]));
            }
            whole ??= y.ToArray();
            for (int r = 0; r < 16; r++) SameBits(whole[r], y[r], $"row {r} in windows of {count}");
        }
    }

    /// <summary>A step's graph runs again further on, as decoding replays it: at every cell of its window it answers what a graph made
    /// there answers.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    public void AStepRunsAgainAtOtherCells()
    {
        using var layer = new Layer(16, 2, 256, true, 64);
        using var a = new Sequence(layer, 256, 1);
        using var b = new Sequence(layer, 192, 2);
        float[][] rows = layer.Rows(6 * 3, 33);
        var again = new List<float[]>();
        using (var step = new Step(layer, [a, b], [2, 1], 192, packed: true))
            for (int t = 0; t < 6; t++) again.AddRange(step.Run(rows[(3 * t)..(3 * t + 3)], [60 + 26 * t, 5 + 37 * t]));
        (float[] k, float[] v) = (b.K.Read(), b.V.Read());
        a.Reset();
        b.Reset();
        for (int t = 0; t < 6; t++)
        {
            using var step = new Step(layer, [a, b], [2, 1], 192, packed: true);
            float[][] y = step.Run(rows[(3 * t)..(3 * t + 3)], [60 + 26 * t, 5 + 37 * t]);
            for (int r = 0; r < 3; r++) SameBits(y[r], again[3 * t + r], $"row {r} of run {t}");
        }
        SameBits(b.K.Read(), k, "the keys");
        SameBits(b.V.Read(), v, "the values");
    }

    /// <summary>Rows that select see the blocks that their queries score highest, each its own choice, and the cells behind the last complete
    /// one, whatever stands in the others and whichever rows of theirs or of other sequences are beside them; a row with no more blocks than
    /// it keeps sees all its cells. The kernels find them among the sequence's cells or, far enough behind its start (here from ten cells a
    /// block kept on, for 16 heads over 2), in the row's own list.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(16, 2, 256, true, 64, 384, 16, new[] { 1 }, new[] { 300 }, 0)]
    [InlineData(16, 2, 256, true, 64, 384, 16, new[] { 8 }, new[] { 297 }, 0)]
    [InlineData(16, 2, 256, true, 64, 384, 16, new[] { 8 }, new[] { 150 }, 0)]
    [InlineData(16, 2, 256, true, 64, 384, 16, new[] { 12, 3, 1 }, new[] { 154, 300, 159 }, 0)]
    [InlineData(24, 2, 128, true, 64, 384, 16, new[] { 9 }, new[] { 101 }, 0)]
    [InlineData(16, 2, 256, true, 64, 384, 1, new[] { 8 }, new[] { 200 }, 0)]
    [InlineData(16, 2, 256, true, 64, 384, 40, new[] { 16, 3, 8 }, new[] { 150, 2, 372 }, 5)]
    [InlineData(16, 2, 256, true, 64, 640, 9, new[] { 1, 9, 16, 3, 2, 1 }, new[] { 639, 31, 500, 32, 0, 36 }, 0)]
    [InlineData(32, 8, 128, true, 128, 256, 12, new[] { 1, 1, 5, 1 }, new[] { 10, 255, 126, 128 }, 3)]
    [InlineData(6, 6, 128, false, 64, 128, 7, new[] { 2, 6 }, new[] { 126, 40 }, 0)]
    [InlineData(64, 1, 128, false, 0, 128, 3, new[] { 3 }, new[] { 61 }, 0)]
    [InlineData(16, 2, 256, true, 64, 5500, 512, new[] { 8, 2, 3 }, new[] { 5117, 5390, 4094 }, 0)]
    [InlineData(64, 1, 128, false, 128, 10240, 2000, new[] { 2 }, new[] { 10101 }, 0)]
    [InlineData(64, 1, 128, false, 128, 2816, 512, new[] { 4, 4 }, new[] { 2750, 2760 }, 0)]
    [InlineData(16, 2, 256, true, 64, 9000, 60, new[] { 12 }, new[] { 8186 }, 0)]
    [InlineData(16, 2, 256, true, 64, 17000, 60, new[] { 3 }, new[] { 16900 }, 0)]
    public void EveryRowSelectsItsBlocks(int heads, int kvHeads, int width, bool gated, int turned, int capacity, int kept, int[] counts, int[] firsts, int ahead)
    {
        using var layer = new Layer(heads, kvHeads, width, gated, turned);
        using var selection = new Selection(kept, turned);
        Sequence[] sequences = counts.Select((_, s) => new Sequence(layer, capacity, 50 + s, indexed: true)).ToArray();
        try
        {
            Part[] parts = counts.Select((count, s) => new Part(sequences[s], firsts[s], count, ahead * s)).ToArray();
            float[][] rows = layer.Rows(counts.Sum(), 9), asks = selection.Asks(parts, 12), y = null;
            for (int s = 0, at = 0; s < parts.Length; at += counts[s++])
            {
                Part p = parts[s];
                parts[s] = p with { Selected = Enumerable.Range(0, p.Count).Select(r => selection.Cells(selection.Scores(p.Of, asks[at + r], p.First + r, p.First + r + p.Ahead), p.First + r)).ToArray() };
            }
            // What no row sees is large.
            foreach (Part p in parts)
            {
                HashSet<int> seen = p.Selected.SelectMany(c => c).ToHashSet();
                p.Of.K.Scale(cell => seen.Contains(cell) ? 1 : 40);
                p.Of.V.Scale(cell => seen.Contains(cell) ? 1 : 300);
            }
            Assert.Equal(1, Served(GraphFusion.SelectedStepAttention, () =>
            {
                using var step = new Step(layer, sequences, counts, capacity, packed: true, selection);
                y = step.Run(rows, parts, asks);
            }));
            (double[][] exact, (double[], double[])[] caches) = Exact(layer, parts, rows);
            double worst = Enumerable.Range(0, rows.Length).Max(r => Worst(layer, y[r], exact[r]));
            output.WriteLine($"{heads}/{kvHeads} heads of {width}, {counts.Length} sequences, {kept} blocks kept: within {worst:E2}");
            Assert.True(worst <= 1.2e-3, $"{worst:E2}");
            for (int s = 0; s < parts.Length; s++)
            {
                HoldsItsRows(layer, parts[s], caches[s], $"sequence {s}");
                SameBits(sequences[s].Index.Start, sequences[s].Index.Read(), $"the index of sequence {s}");
            }
        }
        finally
        {
            foreach (Sequence s in sequences) s.Dispose();
        }
    }

    /// <summary>Of blocks that score alike a row keeps the earlier ones, as all do whose keys are one, or that no query has a positive
    /// product with.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(1, 5, 130)]
    [InlineData(0, 5, 130)]
    [InlineData(0, 130, 699)]
    [InlineData(1, 129, 1500)]
    [InlineData(1, 32, 131)]
    public void OfEqualBlocksARowKeepsTheEarlier(int key, int kept, int first)
    {
        using var layer = new Layer(16, 2, 256, true, 64);
        using var selection = new Selection(kept, 0);
        using var a = new Sequence(layer, 1600, 70, indexed: true);
        // One key for all blocks but the third, whose product is the largest.
        for (int i = 0; i < a.Index.Start.Length; i++) a.Index.Start[i] = key * (i / 256 == 11 ? 2 : 1);
        a.Index.Reset();
        float[][] asks = Enumerable.Range(0, 4).Select(_ => Enumerable.Repeat(1f, 512).ToArray()).ToArray(), rows = layer.Rows(4, 5), y;
        var part = new Part(a, first, 4) { Selected = Enumerable.Range(first, 4).Select(cell => selection.Cells(selection.Scores(a, asks[0], cell, cell), cell)).ToArray() };
        using (var step = new Step(layer, [a], [4], 1600, packed: true, selection)) y = step.Run(rows, [part], asks);
        (double[][] exact, _) = Exact(layer, [part], rows);
        double worst = Enumerable.Range(0, 4).Max(r => Worst(layer, y[r], exact[r]));
        Assert.True(worst <= 1.2e-3, $"{worst:E2}");
    }

    /// <summary>Alone in its step, a row that selects has the same bits in a window of any rows, before and past the cells from which its
    /// shares are larger or it goes by its own list; and one whose selection keeps all its blocks has those it has without one.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(16, 2, 256, 64, 24, 3)]
    [InlineData(16, 2, 256, 64, 1000, 100)]
    [InlineData(32, 8, 128, 128, 120, 9)]
    [InlineData(16, 2, 256, 64, 150, 16)]
    [InlineData(16, 2, 256, 64, 4088, 512)]
    [InlineData(16, 2, 256, 64, 5113, 512)]
    [InlineData(16, 2, 256, 64, 4088, 2000)]
    public void ASelectingRowIsTheSameInEveryWindow(int heads, int kvHeads, int width, int turned, int first, int kept)
    {
        using var layer = new Layer(heads, kvHeads, width, true, turned);
        using var selection = new Selection(kept, turned);
        using var sequence = new Sequence(layer, 5200, 4, indexed: true);
        float[][] rows = layer.Rows(16, 21), asks = Enumerable.Range(0, 16).Select(r => Normal(new Random(100 + r), 512, 1.4)).ToArray(), whole = null;
        foreach (int count in new[] { 16, 1, 2, 3, 5, 8, 13 })
            for (int plain = 0; plain < (kept >= 1050 ? 2 : 1); plain++)
            {
                sequence.Reset();
                var y = new List<float[]>();
                for (int at = 0; at < 16; at += count)
                {
                    int n = Math.Min(count, 16 - at);
                    using var step = new Step(layer, [sequence], [n], 5200, packed: true, plain == 0 ? selection : null);
                    y.AddRange(step.Run(rows[at..(at + n)], [first + at], asks: asks[at..(at + n)]));
                }
                whole ??= y.ToArray();
                for (int r = 0; r < 16; r++) SameBits(whole[r], y[r], $"row {r} in windows of {count}{(plain != 0 ? ", without a selection" : "")}");
            }
    }

    /// <summary>A selecting step's graph runs again further on, whichever of its rows then have more blocks than they keep or go by their own
    /// lists.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    public void ASelectingStepRunsAgainAtOtherCells()
    {
        using var layer = new Layer(16, 2, 256, true, 64);
        using var selection = new Selection(12, 64);
        using var a = new Sequence(layer, 256, 1, indexed: true);
        using var b = new Sequence(layer, 192, 2, indexed: true);
        float[][] rows = layer.Rows(6 * 3, 33), asks = Enumerable.Range(0, 18).Select(r => Normal(new Random(200 + r), 512, 1.4)).ToArray();
        Step Made() => new(layer, [a, b], [2, 1], 256, packed: true, selection);
        float[][] At(Step step, int t) => step.Run(rows[(3 * t)..(3 * t + 3)], [40 + 30 * t, 5 + 37 * t], asks: asks[(3 * t)..(3 * t + 3)]);
        var again = new List<float[]>();
        using (Step step = Made())
            for (int t = 0; t < 6; t++) again.AddRange(At(step, t));
        a.Reset();
        b.Reset();
        for (int t = 0; t < 6; t++)
        {
            using Step step = Made();
            float[][] y = At(step, t);
            for (int r = 0; r < 3; r++) SameBits(y[r], again[3 * t + r], $"row {r} of run {t}");
        }
    }

    /// <summary>What the rows of a drafter's block at a position see of a ring that holds every position before it that it can.</summary>
    private static (int First, int Count)[] Seen(DFlashBlockWindow of, int position, int rows)
    {
        var spans = new int[2 * rows];
        Assert.True(of.TryFillSpans(spans, (Math.Max(0, position - of.RingRows), position), position, rows));
        return Enumerable.Range(0, rows).Select(s => (spans[2 * s], spans[2 * s + 1])).ToArray();
    }

    /// <summary>A drafter's blocks over their rings: each row attends the cells that its pair names, round the ring's end, and no other,
    /// however large what those hold; the blocks' keys and values go to their cells and nowhere else.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(16, 2, 128, 128, 2080, 2048, true, 8, new[] { 100 })]
    [InlineData(16, 2, 128, 128, 2080, 2048, true, 8, new[] { 0, 2075, 2077, 9001 })]
    [InlineData(16, 2, 128, 128, 160, 130, true, 4, new[] { 1, 11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121, 131, 141, 158, 159, 160, 300 })]
    [InlineData(4, 2, 128, 128, 40, 32, false, 5, new[] { 3, 38, 77 })]
    [InlineData(8, 8, 256, 64, 300, 284, true, 16, new[] { 299, 5 })]
    [InlineData(32, 8, 128, 0, 4200, 4096, false, 8, new[] { 4199, 12000 })]
    [InlineData(12, 3, 128, 128, 1024, 16, true, 3, new[] { 1023, 500, 1025 })]
    [InlineData(64, 1, 128, 128, 32, 31, true, 1, new[] { 31, 0 })]
    public void EveryRowOfABlockAttendsWhatItSeesOfItsRing(int heads, int kvHeads, int width, int turned, int capacity, int window, bool causal, int rows, int[] positions)
    {
        using var layer = new Layer(heads, kvHeads, width, gated: false, turned);
        Sequence[] rings = positions.Select((_, s) => new Sequence(layer, capacity, 90 + s, ring: true)).ToArray();
        try
        {
            var of = new DFlashBlockWindow(capacity, window, BeforeAnchor: false, causal);
            Part[] parts = positions.Select((p, s) => new Part(rings[s], p, rows, 0, Seen(of, p, rows))).ToArray();
            foreach (Part p in parts)
            {
                HashSet<int> seen = Enumerable.Range(0, rows).SelectMany(p.Cells).ToHashSet();
                p.Of.K.Scale(cell => seen.Contains(cell) ? 1 : 40);
                p.Of.V.Scale(cell => seen.Contains(cell) ? 1 : 300);
            }
            float[][] all = layer.Rows(rows * rings.Length, 19), y = null;
            Assert.Equal(1, Served(GraphFusion.RingStepAttention, () =>
            {
                using var step = new Step(layer, rings, positions.Select(_ => rows).ToArray(), capacity, packed: false);
                y = step.Run(all, parts);
            }));
            (double[][] exact, (double[], double[])[] caches) = Exact(layer, parts, all);
            double worst = Enumerable.Range(0, all.Length).Max(r => Worst(layer, y[r], exact[r]));
            output.WriteLine($"{heads}/{kvHeads} heads of {width}, {rings.Length} rings of {capacity}: within {worst:E2}");
            Assert.True(worst <= 1.2e-3, $"{worst:E2}");
            for (int s = 0; s < parts.Length; s++) HoldsItsRows(layer, parts[s], caches[s], $"ring {s}");
        }
        finally
        {
            foreach (Sequence ring in rings) ring.Dispose();
        }
    }

    /// <summary>A block's graph runs again at other positions, as drafting replays it: before its rings are full, across their ends and
    /// past them it answers what a graph made there answers.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    public void ABlockRunsAgainAtOtherPositions()
    {
        using var layer = new Layer(16, 2, 128, false, 128);
        using var a = new Sequence(layer, 200, 1, ring: true);
        using var b = new Sequence(layer, 200, 2, ring: true);
        var of = new DFlashBlockWindow(200, 180, BeforeAnchor: false, Causal: true);
        float[][] rows = layer.Rows(7 * 8, 33);
        Part[] At(int t) => [new(a, 57 * t, 4, 0, Seen(of, 57 * t, 4)), new(b, 5 + 32 * t, 4, 0, Seen(of, 5 + 32 * t, 4))];
        Step Made() => new(layer, [a, b], [4, 4], 200, packed: false);
        var again = new List<float[]>();
        using (Step step = Made())
            for (int t = 0; t < 7; t++) again.AddRange(step.Run(rows[(8 * t)..(8 * t + 8)], At(t)));
        (float[] k, float[] v) = (b.K.Read(), b.V.Read());
        a.Reset();
        b.Reset();
        for (int t = 0; t < 7; t++)
        {
            using Step step = Made();
            float[][] y = step.Run(rows[(8 * t)..(8 * t + 8)], At(t));
            for (int r = 0; r < 8; r++) SameBits(y[r], again[8 * t + r], $"row {r} of run {t}");
        }
        SameBits(b.K.Read(), k, "the keys");
        SameBits(b.V.Read(), v, "the values");
    }

    /// <summary>Rows' keys, normed and turned, and their values go to their cells of their rings, as many rows of each as its request keeps
    /// apart, and nowhere else.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(2, 128, 128, 2080, new[] { 1 }, new[] { 0 })]
    [InlineData(2, 128, 128, 2080, new[] { 8, 16, 3 }, new[] { 2075, 100, 4159 })]
    [InlineData(8, 256, 64, 40, new[] { 5, 16 }, new[] { 38, 7 })]
    [InlineData(1, 128, 0, 64, new[] { 2 }, new[] { 63 })]
    public void RowsKeysGoToTheirRings(int kvHeads, int width, int turned, int capacity, int[] counts, int[] firsts)
    {
        using var layer = new Layer(kvHeads, kvHeads, width, gated: false, turned);
        Sequence[] rings = counts.Select((_, s) => new Sequence(layer, capacity, 30 + s, ring: true)).ToArray();
        try
        {
            Part[] parts = counts.Select((count, s) => new Part(rings[s], firsts[s], count)).ToArray();
            int all = counts.Sum();
            float[][] rows = layer.Rows(all, 7);
            var g = new GraphProgramBuilder(record: true);
            var nodes = new List<int>();
            var values = new List<Array>();
            int Input(int format, int size, Array value, params long[] shape)
            {
                nodes.Add(g.Leaf(GraphLeafRole.Input, format, shape, IntPtr.Zero, size * shape.Aggregate(1L, (a, b) => a * b)));
                values.Add(value);
                return nodes[^1];
            }
            int Heads(int at) => Input(GraphFormat.F32, Floats, rows.SelectMany(r => r[at..(at + kvHeads * width)]).ToArray(), width, kvHeads, all);
            (int k, int v) = (Heads(layer.KeysAt), Heads(layer.ValuesAt));
            var operands = new List<int> { k, v, layer.Norms(g)[1], Input(GraphFormat.I32, Ints, parts.SelectMany(p => Enumerable.Range(p.First, p.Count)).ToArray(), all) };
            foreach (Part p in parts)
                operands.AddRange([p.Of.K.Leaf(g), p.Of.V.Leaf(g), Input(GraphFormat.I64, Longs, Enumerable.Range(0, p.Count).Select(r => (long)p.Cell(r)).ToArray(), p.Count)]);
            g.BeginFused(GraphFusion.RingKeys, operands.ToArray(), [turned, counts.Length], [Eps, Base, 1, 1]);
            int none = g.Op(GraphOp.Cont, k);
            g.EndFused([none]);
            g.Effect(none);
            // A graph has an output: a value of the step's own.
            g.Output(g.Op(GraphOp.Scale, [v], [], [2f]), (long)width * kvHeads * all);
            IGraphPlan compiled = null;
            Assert.Equal(1, Served(GraphFusion.RingKeys, () => compiled = Executor.Compile(g.ToProgram(replayable: true, reorder: false))));
            using IGraphPlan plan = compiled;
            RunPlan(plan, nodes.ToArray(), values);
            int at = 0;
            foreach (Part p in parts)
            {
                HoldsItsRows(layer, p, Written(layer, p, rows, at), $"the ring of {p.Count} rows");
                at += p.Count;
            }
        }
        finally
        {
            foreach (Sequence ring in rings) ring.Dispose();
        }
    }

    /// <summary>Every row's raw key goes to its cell and, beside it, the key of the block it completes: the mean of the block's raw keys,
    /// normed and turned at the block's first position, whether the step's rows or earlier ones hold them.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(4, 64, new[] { 1 }, new[] { 7 }, 0)]
    [InlineData(4, 64, new[] { 1 }, new[] { 8 }, 0)]
    [InlineData(4, 64, new[] { 1, 1, 1, 1 }, new[] { 0, 1, 2, 3 }, 2)]
    [InlineData(4, 64, new[] { 4, 8, 16 }, new[] { 0, 61, 112 }, 7)]
    [InlineData(4, 128, new[] { 3, 5, 2 }, new[] { 13, 126, 90 }, 0)]
    [InlineData(2, 0, new[] { 9, 1 }, new[] { 20, 21 }, 0)]
    [InlineData(8, 64, new[] { 16, 15, 1 }, new[] { 3, 8, 127 }, 11)]
    public void EveryRowKeepsItsKeyAndItsBlocks(int ratio, int turned, int[] counts, int[] firsts, int ahead)
    {
        const int d = 128, capacity = 131;
        using var layer = new Layer(1, 1, d, false, turned);
        int n = counts.Length, all = counts.Sum();
        var random = new Random(6);
        float[] raw = Normal(random, d * all, 1.3);
        Cache[] caches = counts.Select((_, s) => new Cache(false, 70 + s, 2 * d, capacity)).ToArray();
        try
        {
            var g = new GraphProgramBuilder(record: true);
            var nodes = new List<int> { g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [d, all], IntPtr.Zero, (long)Floats * d * all) };
            var values = new List<Array> { raw };
            var operands = new List<int> { nodes[0], layer.Norms(g)[1] };
            var ip = new List<long> { turned, ratio };
            for (int s = 0; s < n; s++)
            {
                // The last blocks complete behind the step, as many as its rows can complete.
                int done = (firsts[s] + counts[s]) / ratio, blocks = Math.Min(done, (counts[s] + ratio - 1) / ratio);
                nodes.Add(g.Leaf(GraphLeafRole.Input, GraphFormat.I64, [counts[s]], IntPtr.Zero, (long)Longs * counts[s]));
                values.Add(Enumerable.Range(firsts[s], counts[s]).Select(c => (long)c).ToArray());
                operands.AddRange([caches[s].Leaf(g), nodes[^1], nodes[^1]]);
                ip.Add(blocks);
                if (blocks == 0) continue;
                nodes.Add(g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [blocks], IntPtr.Zero, (long)Ints * blocks));
                values.Add(Enumerable.Range(done - blocks, blocks).Select(b => b * ratio + ahead * s).ToArray());
                operands[^1] = nodes[^1];
            }
            g.BeginFused(GraphFusion.BatchedQsaKeys, operands.ToArray(), ip.ToArray(), [Eps, Base, 1, 1]);
            int none = g.Op(GraphOp.Cont, nodes[0]);
            g.EndFused([none]);
            g.Effect(none);
            // A graph has an output: a value of the step's own.
            g.Output(g.Op(GraphOp.Scale, [nodes[0]], [], [2f]), (long)d * all);
            IGraphPlan compiled = null;
            Assert.Equal(1, Served(GraphFusion.BatchedQsaKeys, () => compiled = Executor.Compile(g.ToProgram(replayable: true, reorder: false))));
            using IGraphPlan plan = compiled;
            RunPlan(plan, nodes.ToArray(), values);
            double worst = 0;
            int at = 0;
            for (int s = 0; s < n; s++)
            {
                float[] now = caches[s].Read();
                Half Raw(int cell, int i) => cell >= firsts[s] ? (Half)raw[(at + cell - firsts[s]) * d + i] : (Half)caches[s].Start[cell * 2 * d + i];
                for (int cell = 0; cell < capacity; cell++)
                {
                    float[] was = caches[s].Start[(cell * 2 * d)..((cell + 1) * 2 * d)], row = now[(cell * 2 * d)..((cell + 1) * 2 * d)];
                    if (cell < firsts[s] || cell >= firsts[s] + counts[s])
                    {
                        SameBits(was, row, $"sequence {s}, cell {cell}");
                        continue;
                    }
                    SameBits(Enumerable.Range(0, d).Select(i => (float)Raw(cell, i)).ToArray(), row[..d], $"sequence {s}, the raw key of cell {cell}");
                    if ((cell + 1) % ratio != 0)
                    {
                        SameBits(new float[d], row[d..], $"sequence {s}, cell {cell} completes no block");
                        continue;
                    }
                    double[] mean = Enumerable.Range(0, d).Select(i => Enumerable.Range(0, ratio).Sum(j => (double)Raw(cell - j, i)) / ratio).ToArray();
                    worst = Math.Max(worst, Worst(layer, row[d..], Prepared(mean, layer.KeyNorm, turned, cell + 1 - ratio + ahead * s)));
                }
                at += counts[s];
            }
            output.WriteLine($"blocks of {ratio}: within {worst:E2}");
            Assert.True(worst <= 6e-4, $"{worst:E2}");
        }
        finally
        {
            foreach (Cache c in caches) c.Dispose();
        }
    }

    /// <summary>What the kernels do not take runs as its ops, here the NaNs that stand for them.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    public void OtherAttentionsRunAsTheirOps()
    {
        void Declined(Layer layer, Sequence[] sequences, int[] counts, int window, string what)
        {
            float[][] y = null;
            Assert.True(Served(sequences[0].IsRing ? GraphFusion.RingStepAttention : GraphFusion.StepAttention, () =>
            {
                using var step = new Step(layer, sequences, counts, window, packed: true);
                y = step.Run(layer.Rows(counts.Sum(), 2), sequences.Select((s, i) => new Part(s, 0, counts[i], 0, Enumerable.Repeat((0, 1), counts[i]).ToArray())).ToArray());
            }) == 0, what);
            Assert.True(y.All(r => r.All(float.IsNaN)), what);
        }
        using var layer = new Layer(4, 2, 128, true, 128);
        using var narrow = new Layer(4, 2, 64, true, 64);
        using var odd = new Layer(4, 2, 128, true, 124);
        using var one = new Sequence(layer, 64, 1);
        using var other = new Sequence(narrow, 64, 2);
        Declined(layer, [one], [17], 64, "17 rows of a sequence");
        Declined(layer, [one, one], [1, 1], 64, "one sequence twice");
        Declined(narrow, [other], [1], 64, "heads of 64");
        Declined(odd, [one], [1], 64, "a rotary over 124 columns");
        using var floats = new Sequence(layer, 64, 1, floats: true);
        Declined(layer, [floats], [1], 64, "caches of floats");
        using (new MetalStepParts(OtherParts)) Declined(layer, [one], [1], 64, "the part switched off");
        using var plain = new Layer(4, 2, 128, false, 128);
        using var narrowPlain = new Layer(4, 2, 64, false, 64);
        using var ring = new Sequence(plain, 64, 1, ring: true);
        using var longer = new Sequence(plain, 65, 2, ring: true);
        using var narrowRing = new Sequence(narrowPlain, 64, 3, ring: true);
        Declined(plain, [ring], [17], 64, "17 rows of a ring");
        Declined(plain, [ring, ring], [1, 1], 64, "one ring twice");
        Declined(plain, [ring, longer], [1, 1], 64, "rings of two lengths");
        using var floatRing = new Sequence(plain, 64, 1, ring: true, floats: true);
        Declined(plain, [floatRing], [1], 64, "a ring of floats");
        Declined(plain, [ring, floatRing], [1, 1], 64, "a ring of floats beside one of halves");
        Declined(narrowPlain, [narrowRing], [1], 64, "a ring of heads of 64");
        using (new MetalStepParts(OtherParts)) Declined(plain, [ring], [1], 64, "a ring, the part switched off");
        Assert.Equal(1, Served(GraphFusion.StepAttention, () =>
        {
            using var step = new Step(layer, [one], [1], 64, packed: true);
            Assert.All(step.Run(layer.Rows(1, 2), [0])[0], v => Assert.True(float.IsFinite(v)));
        }));

        using var selection = new Selection(3, 64);
        using var indexed = new Sequence(layer, 64, 3, indexed: true);
        void Selects(int rows, int block, bool served, string what)
        {
            float[] y = null;
            Assert.True(Served(GraphFusion.SelectedStepAttention, () =>
            {
                using var step = new Step(layer, [indexed], [rows], 64, packed: true, selection, block);
                y = step.Run(layer.Rows(rows, 2), [30], asks: Enumerable.Repeat(new float[512], rows).ToArray()).SelectMany(r => r).ToArray();
            }) == (served ? 1 : 0), what);
            Assert.True(y.All(v => served ? float.IsFinite(v) : float.IsNaN(v)), what);
        }
        Selects(1, Selection.Block, served: true, "a selection");
        Selects(17, Selection.Block, served: false, "17 rows that select");
        Selects(1, 8, served: false, "blocks of 8 cells");
        using (new MetalStepParts(OtherParts)) Selects(1, Selection.Block, served: false, "a selection, the part switched off");
    }

    /// <summary>A model's decode rows and verify windows, of one request and of several with as many rows of their own, answer as its ops
    /// do: over the bucket of cells that a window ends in, and for Qwen4 up to the cells it attends densely, past which its layers
    /// select among blocks by the keys that these steps keep. (Texts for the selecting steps: where two blocks score within the rounding
    /// of each other, or alike, the ops may keep the other one. No text answers alike if a step's inputs are not the layer's.)</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData("dense", 0)]
    [InlineData("qwen4exp", 512)]
    [InlineData("qwen4exp", 16)]
    public void AModelsStepsAnswerAsItsOps(string family, int topK)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string path = Write(family, topK);
        int[] texts = topK == 16 ? [0, 1, 3, 6, 13] : [0];
        int close = 0;
        foreach (int text in texts)
        {
            var kernels = RunSteps(path, family, region: true, text);
            var ops = RunSteps(path, family, region: false, text);
            double alone = kernels.Alone.Zip(ops.Alone, Distance).Max(), together = kernels.Together.Zip(ops.Together, Distance).Max();
            output.WriteLine($"{family}, top {topK}, text {text}: {kernels.Attentions} attentions, {kernels.Selections} that select and {kernels.Keys} key writes served; "
                + $"from the ops {alone:E2}, several requests {together:E2}");
            Assert.Equal((0L, 0L, 0L), (ops.Attentions, ops.Selections, ops.Keys));
            Assert.True(kernels.Attentions > 0, "no attention served");
            Assert.True(kernels.Keys > 0 || topK == 0, "no key write served");
            Assert.True(kernels.Selections > 0 == (topK == 16), $"{kernels.Selections} selections served");
            if (alone <= 5e-4 && together <= 3e-3) close++;
        }
        Assert.True(close >= (texts.Length + 1) / 2, $"{close} of {texts.Length} texts answered alike");
    }

    private string Write(string family, int topK)
    {
        string path = Path.Combine(_dir, family + ".gguf");
        return family == "qwen4exp" ? Qwen4ExpSyntheticModelBuilder.Write(path, indexerTopK: topK, indexerHeads: Selection.Queries) : new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path);
    }

    private static Qwen35RuntimeModel Open(string path, string family)
        => family == "qwen4exp" ? new Qwen4ExpRuntimeModel(path, BackendType.GgmlMetal) : new Qwen35RuntimeModel(path, BackendType.GgmlMetal, 1, null, 1);

    /// <summary>Requests that verify their windows together run as the one kept graph wherever they stand in their caches: not anew whenever one
    /// of them leaves the window that its ops would have, and once more where the first of them begins to select what it sees.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData("dense", 0, new[] { 0 })]
    [InlineData("qwen4exp", 512, new[] { 0 })]
    [InlineData("qwen4exp", 32, new[] { 0 })]
    [InlineData("qwen4exp", 208, new[] { 0, 4 })]
    public void RequestsRunOnInOneWindow(string family, int topK, int[] built)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string path = Write(family, topK);
        var kernels = Run(region: true);
        var ops = Run(region: false);
        output.WriteLine($"{family}: graphs built at the steps {string.Join(", ", kernels.Built)}; from its ops at {string.Join(", ", ops.Built)}");
        // The longest has 192 cells, and its rows reach past 211 in the fifth step, past 256 in the 17th.
        Assert.Equal(built, kernels.Built);
        // A row that selects may see another block than with the ops where two score alike.
        double[] distances = kernels.Rows.Zip(ops.Rows).SelectMany(step => Enumerable.Range(0, 12).Select(r => Distance(Row(step.First, r), Row(step.Second, r)))).Order().ToArray();
        output.WriteLine($"rows within {distances[distances.Length / 2]:E2} at the median, {distances[^1]:E2} at most");
        Assert.True(distances[distances.Length / 2] <= 1e-3 && distances[topK is 32 or 208 ? distances.Length * 3 / 4 : ^1] <= 3e-3, $"{distances[^1]:E2}");

        static float[] Row(float[] rows, int r) => rows[(r * rows.Length / 12)..((r + 1) * rows.Length / 12)];

        (List<int> Built, List<float[]> Rows) Run(bool region)
        {
            using var model = Open(path, family);
            model.StepAttentionRegionDisabledForTests = !region;
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            string[] ids = ["a", "b", "c"];
            int[] length = [21, 192, 58], kept = [3, 4, 1];
            for (int r = 0; r < ids.Length; r++)
            {
                Assert.Equal(0, unified.EnsureSequenceSlot(ids[r], 512));
                Assert.True(unified.TryForwardUnified([ids[r]], [Enumerable.Range(0, length[r]).Select(i => 40 + (i * (r + 3)) % 90).ToArray()], [0], new float[1][]));
            }
            List<int> built = [];
            List<float[]> rows = [];
            for (int step = 0; step < 24; step++)
            {
                var logits = new float[ids.Length * 4 * model.Config.VocabSize];
                int before = model.GraphBuilds;
                Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), 4, Enumerable.Range(0, ids.Length * 4).Select(i => 60 + (step * 5 + i * 7) % 80).ToArray(), logits, null));
                if (model.GraphBuilds > before) built.Add(step);
                batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept);
                for (int r = 0; r < ids.Length; r++) length[r] += kept[r];
                rows.Add(logits);
            }
            return (built, rows);
        }
    }

    private static (List<float[]> Alone, List<float[]> Together, long Attentions, long Selections, long Keys) RunSteps(string path, string family, bool region, int text)
    {
        // The words of text 0 come round every few cells; those of the others are drawn.
        int Token(int usual, int at) => text == 0 ? usual : 40 + new Random(text * 1000003 + at).Next(200);
        long attentions = Executor.RegionsServed(GraphFusion.StepAttention), selections = Executor.RegionsServed(GraphFusion.SelectedStepAttention),
            keys = Executor.RegionsServed(GraphFusion.BatchedQsaKeys);
        List<float[]> alone = [], together = [];
        using (var model = Open(path, family))
        {
            model.StepAttentionRegionDisabledForTests = !region;
            var target = (ISpeculativeTarget)model;
            void Forward(int[] tokens, bool every)
            {
                var logits = new float[(every ? tokens.Length : 1) * model.Config.VocabSize];
                tokens = tokens.Select((v, i) => Token(v, alone.Count * 100 + i)).ToArray();
                target.SpecForward(tokens, null, logits, every);
                alone.Add(logits);
            }
            Forward(Enumerable.Range(0, 20).Select(i => 40 + i % 7).ToArray(), every: false);
            foreach ((int rows, int accepted) in new[] { (4, 3), (4, 0), (2, 1), (8, 5), (4, -1), (5, 1), (3, 2), (16, 11), (16, 15), (9, 2), (12, 0) })
            {
                Forward(Enumerable.Range(0, rows).Select(i => 60 + (alone.Count * 5 + i) % 30).ToArray(), every: true);
                if (accepted < 0) target.SpecRestoreRecurrentState();
                else target.SpecOnVerifyAccepted(accepted, rows);
                if (alone.Count % 3 == 0) Forward([50 + alone.Count], every: false);
            }
            for (int d = 0; d < 6; d++) Forward([90 + d], every: false);
        }
        using (var model = Open(path, family))
        {
            model.StepAttentionRegionDisabledForTests = !region;
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            int vocab = model.Config.VocabSize;
            string[] ids = ["a", "b", "c"];
            int[] length = [20, 13, 57];
            var last = new float[1][];
            for (int r = 0; r < ids.Length; r++)
            {
                Assert.Equal(0, unified.EnsureSequenceSlot(ids[r], 256));
                Assert.True(unified.TryForwardUnified([ids[r]], [Enumerable.Range(0, length[r]).Select(i => Token(40 + (i * (r + 3)) % 90, 500000 + r * 1000 + i)).ToArray()], [0], last));
            }
            foreach ((int rows, int[] kept) in new[] { (3, new[] { 1, 3, 2 }), (2, [2, 1, 1]), (5, [4, 5, 1]), (4, [1, 2, 4]), (8, [5, 8, 1]), (16, [16, 2, 9]), (4, [4, 2, 3]) })
            {
                var logits = new float[ids.Length * rows * vocab];
                int[] tokens = Enumerable.Range(0, ids.Length * rows).Select(i => Token(60 + (together.Count * 5 + i * 7) % 80, 700000 + together.Count * 100 + i)).ToArray();
                Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), rows, tokens, logits, null));
                batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept);
                for (int i = 0; i < ids.Length * rows; i++) together.Add(logits.AsSpan(i * vocab, vocab).ToArray());
                for (int r = 0; r < ids.Length; r++) length[r] += kept[r];
                for (int more = 0; more < 2; more++)
                {
                    var next = new float[ids.Length][];
                    Assert.True(unified.TryForwardUnified(ids, Enumerable.Range(0, ids.Length).Select(r => new[] { Token(90 + together.Count % 20 + r, 900000 + together.Count * 100 + r) }).ToArray(), (int[])length.Clone(), next));
                    for (int r = 0; r < ids.Length; r++, length[r - 1]++) together.Add((float[])next[r].Clone());
                }
            }
        }
        return (alone, together, Executor.RegionsServed(GraphFusion.StepAttention) - attentions, Executor.RegionsServed(GraphFusion.SelectedStepAttention) - selections,
            Executor.RegionsServed(GraphFusion.BatchedQsaKeys) - keys);
    }

    /// <summary>A model's drafts, for one request and for several, the rings behind them written by the verify steps before them, are what
    /// its ops draft, but for a slot that they decide by a hair; and the rings hold the same rows.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Attention)]
    [InlineData(1, true, 16)]
    [InlineData(1, false, 200)]
    [InlineData(3, true, 16)]
    [InlineData(3, false, 16)]
    [InlineData(3, true, 200)]
    public void ADraftersBlocksAnswerAsItsOps(int requests, bool causal, int window)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F16, true);
        string target = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "target.gguf"));
        // A drafter with convolutions whose blocks are causal is taken for Qwen4-35B-A3B's own, and by that model alone.
        string draft = Qwen4ExpSyntheticModelBuilder.WriteDFlash(Path.Combine(_dir, "draft.gguf"), blockSize: 5, hidden: Qwen35DenseSyntheticModelBuilder.Hidden, layers: 2,
            slidingWindow: window, dflash2: !causal, causal: causal, headDim: 128);
        var kernels = RunDrafts(target, draft, requests, region: true);
        var ops = RunDrafts(target, draft, requests, region: false);
        Assert.Equal((0L, 0L), (ops.Attentions, ops.Keys));
        Assert.True(kernels.Attentions > 0 && kernels.Keys > 0, $"{kernels.Attentions} attentions, {kernels.Keys} key writes served");
        double confidence = 0;
        int parted = 0;
        for (int i = 0; i < ops.Drafts.Count; i++)
            for (int e = 0; e < ops.Drafts[i].Ids.Length; e++)
            {
                if (kernels.Drafts[i].Ids[e] != ops.Drafts[i].Ids[e])
                {
                    parted++;
                    break;   // the later slots follow another token
                }
                confidence = Math.Max(confidence, Math.Abs(kernels.Drafts[i].Confidences[e] - ops.Drafts[i].Confidences[e]));
            }
        double rings = kernels.Rings.Zip(ops.Rings, Distance).Max();
        output.WriteLine($"{requests} requests, causal {causal}, window {window}: {kernels.Attentions} attentions and {kernels.Keys} key writes served; {ops.Drafts.Count} blocks, "
            + $"{parted} parted, confidences within {confidence:E2}, rings within {rings:E2}");
        Assert.True(parted <= ops.Drafts.Count / 10 && confidence <= 2e-3 && rings <= 1e-3, $"{parted} of {ops.Drafts.Count} blocks parted, {confidence:E2}, {rings:E2}");
    }

    private static (List<(int[] Ids, float[] Confidences)> Drafts, List<float[]> Rings, long Attentions, long Keys) RunDrafts(string target, string draft, int requests, bool region)
    {
        long attentions = Executor.RegionsServed(GraphFusion.RingStepAttention), keys = Executor.RegionsServed(GraphFusion.RingKeys);
        List<(int[], float[])> drafts = [];
        List<float[]> rings = [];
        using (var model = new Qwen35RuntimeModel(target, BackendType.GgmlMetal, 1, null, 1, draft) { GraphBlockDraftOnMetalForTests = true, DFlashRingRegionsDisabledForTests = !region })
        {
            var unified = (IUnifiedBatchModel)model;
            var batched = (IBatchedSpeculativeTarget)model;
            string[] ids = ["a", "b", "c"];
            int[] length = [20, 13, 57];
            (ids, length) = (ids[..requests], length[..requests]);
            for (int r = 0; r < requests; r++) Assert.Equal(0, unified.EnsureSequenceSlot(ids[r], 512));
            Assert.True(unified.TryForwardUnified(ids, length.Select((n, r) => Enumerable.Range(0, n).Select(i => 40 + (i * (r + 3)) % 90).ToArray()).ToArray(), new int[requests], new float[requests][]));
            int features = ((ISpeculativeModel)model).SpecFeatureSize;
            foreach ((int width, int[] kept) in new[] { (3, new[] { 1, 3, 2 }), (3, [2, 1, 1]), (5, [4, 5, 1]), (5, [1, 2, 4]), (5, [5, 5, 5]), (5, [5, 3, 5]), (2, [2, 1, 2]), (16, [16, 9, 12]),
                         (5, [3, 5, 1]), (5, [5, 5, 4]), (5, [4, 4, 5]) })
            {
                // Tokens of the test's own, so that both runs draft and verify the same text.
                int Token(int i) => 60 + (drafts.Count * 5 + i * 7) % 80;
                int[][] proposals = ids.Select(_ => new int[batched.BatchDraftBlockWidth]).ToArray();
                float[][] confidences = ids.Select(_ => new float[batched.BatchDraftBlockWidth]).ToArray();
                Assert.True(batched.TryDraftBatch(ids, ids.Select((_, r) => Token(r * width)).ToArray(), ids.Select(_ => new float[features]).ToArray(), (int[])length.Clone(), proposals, confidences),
                    model.BatchedBlockDraftDeclineReason);
                int[] tokens = Enumerable.Range(0, requests * width).Select(Token).ToArray();
                for (int r = 0; r < requests; r++) drafts.Add((proposals[r], confidences[r]));
                Assert.True(batched.TryBatchedSpecVerifyLogits(ids, (int[])length.Clone(), width, tokens, new float[tokens.Length * model.Config.VocabSize], null));
                batched.CommitBatchedSpecVerify(ids, (int[])length.Clone(), kept[..requests]);
                for (int r = 0; r < requests; r++)
                {
                    length[r] += kept[r];
                    for (int layer = 0; layer < model.DFlashSettings.NumLayers; layer++)
                    {
                        (float[] k, float[] v) = model.DFlashRingContextForTests(ids[r], layer, out _);
                        // What a draft can see: a block's own rows lie over positions that no row sees any more.
                        int rows = Math.Min(k.Length / 256, model.DFlashSettings.SlidingWindow);
                        rings.Add(k[^(rows * 256)..]);
                        rings.Add(v[^(rows * 256)..]);
                    }
                }
            }
        }
        return (drafts, rings, Executor.RegionsServed(GraphFusion.RingStepAttention) - attentions, Executor.RegionsServed(GraphFusion.RingKeys) - keys);
    }

    private static double Distance(float[] a, float[] b)
    {
        double difference = 0, norm = 0;
        for (int i = 0; i < a.Length; i++)
        {
            difference += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
            norm += (double)b[i] * b[i];
        }
        return double.IsFinite(difference) && norm > 0 ? Math.Sqrt(difference / norm) : double.PositiveInfinity;
    }
}
