// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>The pools an index picks for a prompt's rows on ggml_metal (tsg_metal_prompt_picks.h), as the attention over their cells shows
/// them: keys that are all zero weigh every cell alike, so that a row's result is the mean of the values of the cells picked for it, and
/// one pool in 512 that is another one moves it by some percent. The index's operands are small whole numbers, whose scores halves and
/// floats hold exactly: of equal ones the first pools count.</summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalPromptPicksTests(ITestOutputHelper output)
{
    /// <summary>Where the pools' keys stand: rows of a cache that a table names, one behind the other in a cache, or floats made in the graph.</summary>
    public enum Keys { Listed, Strided, Pooled }

    /// <summary>What a row sees of the pools: those before it, given by the pattern (of all, or from a floor on) or by the values, or any,
    /// with something added to the scores, infinities among it or not.</summary>
    public enum Seen { Causal, CausalFrom, CausalValues, Added, AddedWithInfinities }

    private static bool Adds(Seen seen) => seen is Seen.Added or Seen.AddedWithInfinities;

    private const int Floor = 2900;

    private sealed record Index(int Dims, int Heads, int Rows, int Pools, int PoolCells, int Start, int Top)
    {
        public int Cells => Pools * PoolCells;
    }

    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptAttention)]
    [InlineData(4, 300, 7680, 4, 30500, 512, Keys.Listed, Seen.Causal, 2)]
    [InlineData(4, 300, 7680, 4, 30500, 512, Keys.Listed, Seen.CausalValues, 2)]
    [InlineData(4, 300, 7680, 4, 30500, 512, Keys.Listed, Seen.CausalFrom, 2)]
    [InlineData(4, 700, 640, 4, 1800, 512, Keys.Listed, Seen.Causal, 2)]        // rows that see fewer pools than they may pick, and more
    [InlineData(3, 97, 5001, 4, 19900, 512, Keys.Strided, Seen.Causal, 2)]
    [InlineData(8, 65, 2100, 2, 4150, 300, Keys.Pooled, Seen.Causal, 2)]
    [InlineData(1, 17, 3000, 4, 12000, 1024, Keys.Listed, Seen.Causal, 2)]
    [InlineData(4, 140, 6000, 1, 5990, 2048, Keys.Strided, Seen.Causal, 2)]     // more picks than are held beside their scores
    [InlineData(4, 130, 4000, 4, 0, 512, Keys.Listed, Seen.Added, 2)]           // some rows with fewer pools than they may pick
    [InlineData(2, 64, 9000, 4, 35990, 512, Keys.Pooled, Seen.Added, 2)]
    [InlineData(4, 97, 9000, 4, 35990, 512, Keys.Listed, Seen.AddedWithInfinities, 2)]   // fewer of them than a row picks, and more
    [InlineData(1, 140, 9000, 4, 35900, 512, Keys.Strided, Seen.Causal, 0)]     // so few different scores that their order alone decides
    [InlineData(4, 1000, 15360, 4, 60500, 512, Keys.Listed, Seen.Causal, 2)]    // more scores than are kept at a time
    public void TheBestPoolsOfEveryRowArePicked(int heads, int rows, int pools, int poolCells, int start, int top, Keys keys, Seen seen, int largest)
    {
        var s = new Index(128, heads, rows, pools, poolCells, start, top);
        var x = new Operands(s, seen, largest, others: 1);
        int[][] picks = Best(s, x);
        float[] values = Values(s);
        using (new MetalStepParts(GgmlMetalStepKernels.PromptAttention | GgmlMetalStepKernels.PromptPicks))
        {
            (long nodes, float[] got) = Count(() => Run(s, x, values, keys, seen, layers: 1)[0]);
            double worst = Worst(s, picks, values, got);
            output.WriteLine($"{s} {keys} {seen}: {worst:E2}; fewest picks of a row {picks.Min(p => p.Length)}");
            Assert.Equal(1, nodes);
            Assert.InRange(worst, 0, 2e-3);
        }
    }

    /// <summary><see cref="GraphFusion.IndexPicks"/>: the cells that a step's rows pick, few rows or many and few cells or many, are those of its
    /// rule. (The region's own ops pick none here.)</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptAttention)]
    [InlineData(4, 1, 2304, 2047, 2048, Seen.Causal, 2)]         // a row that sees as many as it may pick
    [InlineData(4, 1, 2304, 2048, 2048, Seen.Causal, 2)]         // and one more
    [InlineData(4, 1, 9344, 9300, 2048, Seen.Causal, 60)]
    [InlineData(4, 1, 9344, 9300, 2048, Seen.CausalValues, 60)]
    [InlineData(4, 1, 100_000, 99_998, 2048, Seen.Causal, 60)]
    [InlineData(4, 3, 9344, 9300, 2048, Seen.Causal, 2)]
    [InlineData(4, 8, 5003, 4990, 2048, Seen.Causal, 60)]
    [InlineData(2, 16, 4099, 2040, 2048, Seen.Causal, 60)]       // rows that see fewer than they may pick, and more
    [InlineData(4, 7, 4099, 0, 2048, Seen.Added, 60)]
    [InlineData(4, 5, 6000, 5990, 40, Seen.Causal, 60)]
    [InlineData(4, 17, 9344, 9300, 2048, Seen.Causal, 60)]
    [InlineData(4, 300, 6080, 5700, 2048, Seen.Causal, 60)]
    [InlineData(4, 300, 6080, 5700, 2048, Seen.CausalValues, 2)]
    [InlineData(4, 300, 2300, 1900, 2048, Seen.Causal, 2)]
    [InlineData(4, 600, 30_000, 29_000, 2048, Seen.Causal, 60)]  // more scores than are kept at a time
    [InlineData(4, 130, 20_000, 0, 5000, Seen.Added, 60)]
    [InlineData(4, 97, 9000, 0, 2048, Seen.AddedWithInfinities, 60)]
    [InlineData(1, 140, 9000, 8800, 2048, Seen.Causal, 0)]       // so few different scores that their order alone decides
    [InlineData(1, 2, 9000, 8990, 2048, Seen.Causal, 0)]
    public void ARegionsRowsPickTheBestCells(int heads, int rows, int cells, int start, int top, Seen seen, int largest)
    {
        var s = new Index(128, heads, rows, cells, 1, start, top);
        var x = new Operands(s, seen, largest, others: 1);
        int[][] best = Best(s, x);
        using var _ = new MetalStepParts(GgmlMetalStepKernels.PromptPicks);
        (long nodes, int[] got) = Count(() => Picks(s, x, seen));
        Assert.Equal(1, nodes);
        for (int r = 0; r < rows; r++)
        {
            int[] picked = [.. got.AsSpan(r * top, top).ToArray().Where(c => c >= 0).Order()];
            Assert.True(best[r].Order().SequenceEqual(picked), $"row {r}: {picked.Length} picks, {best[r].Length} expected, {best[r].Except(picked).Count()} missing");
        }
    }

    /// <summary>The picks of an IndexPicks region over keys in a cache of halves, one behind the other.</summary>
    private static int[] Picks(Index s, Operands x, Seen seen)
    {
        var pins = new List<GCHandle>();
        var (inputs, sizes, handles) = (new List<int>(), new List<long>(), new List<object>());
        var g = new GraphProgramBuilder(record: true);
        int Leaf(int format, long[] ne, object of)
        {
            long bytes = ne.Aggregate(format == GraphFormat.F16 ? 2L : 4L, (a, b) => a * b);
            int leaf = g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, bytes);
            inputs.Add(leaf);
            sizes.Add(bytes);
            handles.Add(of);
            return leaf;
        }
        try
        {
            int query = Leaf(GraphFormat.F32, [s.Dims, s.Heads, s.Rows], x.Queries), weights = Leaf(GraphFormat.F32, [s.Heads, s.Rows], x.Weights);
            int visible = Leaf(GraphFormat.F16, [s.Pools, s.Rows], seen == Seen.Causal ? new CausalMaskInput(s.Pools, s.Start, s.Rows, 0) : x.Mask);
            int key = g.Op(GraphOp.View, [Leaf(GraphFormat.F16, [s.Dims, s.Pools], Array.ConvertAll(x.Keys, value => (Half)value))],
                [3, s.Dims, 1, s.Pools, 1, s.Dims * 2, s.Dims * 2, 0, 0]);
            int none = Leaf(GraphFormat.I32, [s.Top, s.Rows], Enumerable.Repeat(-1, s.Top * s.Rows).ToArray());
            g.BeginFused(GraphFusion.IndexPicks, [query, key, weights, visible], [s.Top], default);
            int picks = g.Op(GraphOp.Cont, [none]);
            g.EndFused([picks]);
            g.Output(g.Op(GraphOp.Cont, [picks]), s.Top * s.Rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            var data = new IntPtr[inputs.Count];
            for (int i = 0; i < data.Length; i++)
            {
                if (handles[i] is CausalMaskInput) continue;
                GCHandle pin = GCHandle.Alloc(handles[i], GCHandleType.Pinned);
                pins.Add(pin);
                data[i] = pin.AddrOfPinnedObject();
            }
            Assert.True(plan.Run(inputs.ToArray(), data, sizes.ToArray(), handles.Select(h => h as CausalMaskInput).ToArray<object>()), plan.LastError);
            return Array.ConvertAll((float[])plan.Outputs[0], v => (int)v);   // (whole numbers come as floats)
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    /// <summary>Two attentions over one selection share its picks, and a selection of another size has its own.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptAttention)]
    public void LayersThatShareASelectionShareItsPicks()
    {
        var s = new Index(128, 4, 90, 2000, 4, 7900, 512);
        var x = new Operands(s, Seen.Causal, 2, others: 1);
        float[] values = Values(s);
        using var _ = new MetalStepParts(GgmlMetalStepKernels.PromptAttention | GgmlMetalStepKernels.PromptPicks);
        (long nodes, float[][] got) = Count(() => Run(s, x, values, Keys.Listed, Seen.Causal, layers: 3));
        Assert.Equal(1, nodes);
        foreach (float[] layer in got) Assert.InRange(Worst(s, Best(s, x), values, layer), 0, 2e-3);
    }

    /// <summary>A graph run again at other positions, and with other operands, picks by those: its mask is read by its pattern.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptAttention)]
    public void AGraphRunAgainPicksForItsNewRows()
    {
        var s = new Index(128, 4, 130, 3000, 4, 11800, 512);
        var there = s with { Start = 9000 };
        var (x, y) = (new Operands(s, Seen.Causal, 2, others: 1), new Operands(there, Seen.Causal, 2, others: 2));
        float[] values = Values(s);
        using var _ = new MetalStepParts(GgmlMetalStepKernels.PromptAttention | GgmlMetalStepKernels.PromptPicks);
        float[][] got = Run([(s, x), (there, y), (s, x)], values, Keys.Listed, Seen.Causal, layers: 1);
        Assert.InRange(Worst(s, Best(s, x), values, got[0]), 0, 2e-3);
        Assert.InRange(Worst(there, Best(there, y), values, got[1]), 0, 2e-3);
        Assert.Equal(got[0], got[2]);
    }

    /// <summary>An index of another size and a part switched off keep ggml's ops, and the cells.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptAttention)]
    [InlineData(32, 512, true)]
    [InlineData(128, 512, false)]
    public void WhatTheKernelsDoNotTakeStaysWithGgml(int dims, int top, bool on)
    {
        // (ggml picks among equal scores as it likes: scores of large numbers, few of them equal.)
        var s = new Index(dims, 4, 40, 3000, 4, 11990, top);
        var x = new Operands(s, Seen.Causal, 60, others: 1);
        int[][] picks = Best(s, x);
        float[] values = Values(s);
        const int attention = GgmlMetalStepKernels.PromptAttention;
        using var _ = new MetalStepParts(on ? attention | GgmlMetalStepKernels.PromptPicks : attention);
        (long nodes, float[] got) = Count(() => Run(s, x, values, Keys.Listed, Seen.Causal, layers: 1)[0]);
        Assert.Equal(0, nodes);
        Assert.InRange(Worst(s, picks, values, got), 0, 0.2);   // (a pool or two of those at the edge)
    }

    private static (long Nodes, T Result) Count<T>(Func<T> run)
    {
        long before = GgmlMetalStepKernels.PromptPicksNodes;
        T result = run();
        return (GgmlMetalStepKernels.PromptPicksNodes - before, result);
    }

    /// <summary>An index's operands of whole numbers up to <paramref name="largest"/> (0: of one dimension alone, a handful of scores), heads'
    /// weights of either sign, and what is added to the scores.</summary>
    private sealed class Operands
    {
        public readonly float[] Queries, Weights;
        public readonly float[] Keys;        // [Dims, Pools]
        public readonly Half[] Mask;         // [Pools, Rows]

        public Operands(Index s, Seen seen, int largest, int others)
        {
            var rng = new Random(s.Pools * 31 + s.Rows + others);
            float Number(int at) => largest > 0 ? rng.Next(-largest, largest + 1) : at % s.Dims == 77 ? rng.Next(-2, 3) : 0;
            Queries = [.. Enumerable.Range(0, s.Dims * s.Heads * s.Rows).Select(Number)];
            Keys = [.. Enumerable.Range(0, s.Dims * s.Pools).Select(Number)];
            Weights = [.. Enumerable.Range(0, s.Heads * s.Rows).Select(_ => rng.Next(4) switch { 0 => -0.0625f, 1 => 0.25f, _ => 0.125f })];
            Mask = new Half[s.Pools * s.Rows];
            for (int r = 0; r < s.Rows; r++)
            {
                int sees = Math.Min(s.Pools, (s.Start + r + 1) / s.PoolCells), from = seen == Seen.CausalFrom ? Floor : 0;
                bool few = Adds(seen) && r % 11 == 5;
                for (int p = 0; p < s.Pools; p++)
                    Mask[r * s.Pools + p] = !Adds(seen) ? p >= from && p < sees ? Half.Zero : Half.NegativeInfinity
                        : rng.Next(few ? 40 : 3) != (few ? 1 : 0) ? few ? Half.NegativeInfinity : (Half)(rng.Next(5) * 0.5f - 1f) : few ? Half.One : Half.NegativeInfinity;
                if (seen == Seen.AddedWithInfinities && r % 3 != 0)
                    for (int p = rng.Next(20); p < s.Pools; p += 1 + rng.Next(r % 3 == 1 ? 60 : 20)) Mask[r * s.Pools + p] = Half.PositiveInfinity;
            }
        }
    }

    /// <summary>The pools of each row with the greatest scores, of equal ones the first.</summary>
    private static int[][] Best(Index s, Operands x)
    {
        var best = new int[s.Rows][];
        Parallel.For(0, s.Rows, r =>
        {
            var scores = new double[s.Pools];
            for (int p = 0; p < s.Pools; p++)
            {
                double sum = (double)x.Mask[r * s.Pools + p];
                if (!double.IsNegativeInfinity(sum))
                    for (int h = 0; h < s.Heads; h++)
                        sum += Math.Max(0, System.Numerics.Tensors.TensorPrimitives.Dot(x.Queries.AsSpan((r * s.Heads + h) * s.Dims, s.Dims), x.Keys.AsSpan(p * s.Dims, s.Dims)))
                            * (double)x.Weights[r * s.Heads + h];
                scores[p] = sum;
            }
            best[r] = [.. Enumerable.Range(0, s.Pools).Where(p => !double.IsNegativeInfinity(scores[p])).OrderByDescending(p => scores[p]).ThenBy(p => p).Take(s.Top)];
        });
        return best;
    }

    private const int Width = 64;

    private static float[] Values(Index s)
    {
        var rng = new Random(s.Cells);
        return [.. Enumerable.Range(0, Width * s.Cells).Select(_ => (float)(Half)(rng.NextDouble() * 2 - 1))];
    }

    /// <summary>The largest distance of a row's result from the mean of its cells' values, over that mean's size: the picked pools' cells and
    /// the last pool's before the row that is not whole yet.</summary>
    private static double Worst(Index s, int[][] picks, float[] values, float[] got)
    {
        var worst = new double[s.Rows];
        Parallel.For(0, s.Rows, r =>
        {
            int at = s.Start + r, whole = (at + 1) / s.PoolCells * s.PoolCells;
            int[] cells = [.. picks[r].SelectMany(p => Enumerable.Range(p * s.PoolCells, s.PoolCells)).Union(Enumerable.Range(whole, at + 1 - whole).Where(c => c < s.Cells))];
            double error = 0, size = 0;
            for (int d = 0; d < Width; d++)
            {
                double mean = cells.Length == 0 ? 0 : cells.Sum(c => (double)values[c * Width + d]) / cells.Length, e = got[r * Width + d] - mean;
                (error, size) = (error + e * e, size + mean * mean);
            }
            worst[r] = double.IsNaN(error) ? double.PositiveInfinity : cells.Length == 0 ? error : Math.Sqrt(error / size);
        });
        return worst.Max();
    }

    private static float[][] Run(Index s, Operands x, float[] values, Keys keys, Seen seen, int layers) => Run([(s, x)], values, keys, seen, layers);

    /// <summary>The attentions of one graph, for one run after the other: each over the cells of the pools its index picks.</summary>
    private static float[][] Run((Index S, Operands X)[] runs, float[] values, Keys keys, Seen seen, int layers)
    {
        Index s = runs[0].S;
        var pins = new List<GCHandle>();
        var (inputs, sizes, sources) = (new List<int>(), new List<long>(), new List<Func<int, object>>());
        var g = new GraphProgramBuilder(record: true);
        int Leaf(int format, long[] ne, Func<int, object> of)
        {
            long bytes = ne.Aggregate(format == GraphFormat.F16 ? 2L : 4L, (a, b) => a * b);
            int leaf = g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, bytes);
            inputs.Add(leaf);
            sizes.Add(bytes);
            sources.Add(of);
            return leaf;
        }
        int[] order = [.. Enumerable.Range(0, s.Pools)];
        new Random(5).Shuffle(order);
        int tail = Math.Max(1, s.PoolCells - 1);
        const long f16 = 2;
        try
        {
            int query = Leaf(GraphFormat.F32, [s.Dims, s.Heads, s.Rows], i => runs[i].X.Queries);
            int weights = Leaf(GraphFormat.F32, [s.Heads, s.Rows], i => runs[i].X.Weights);
            object Pattern(int i, int cells, int block, int floor = 0) => new CausalMaskInput(cells, runs[i].S.Start, s.Rows, floor, block);
            int visible = Leaf(GraphFormat.F16, [s.Pools, s.Rows], i => seen switch
            {
                Seen.Causal => Pattern(i, s.Pools, s.PoolCells),
                Seen.CausalFrom => Pattern(i, s.Pools, s.PoolCells, Floor),
                _ => runs[i].X.Mask,
            });
            // A cache with the pools' keys in the second half of the rows that `order` says.
            int key;
            switch (keys)
            {
                case Keys.Pooled:
                    key = g.Op(GraphOp.Cont, [Leaf(GraphFormat.F32, [s.Dims, 1, s.Pools], i => runs[i].X.Keys)]);
                    break;
                default:
                    bool listed = keys == Keys.Listed;
                    int cache = Leaf(GraphFormat.F16, [2 * s.Dims, s.Pools], i =>
                    {
                        var rows = new Half[2 * s.Dims * s.Pools];
                        Array.Fill(rows, Half.NaN);   // what stands beside the keys
                        for (int p = 0; p < s.Pools; p++)
                            for (int d = 0; d < s.Dims; d++) rows[((listed ? order[p] : p) * 2 + 1) * s.Dims + d] = (Half)runs[i].X.Keys[p * s.Dims + d];
                        return rows;
                    });
                    long row = 2 * s.Dims * f16;
                    key = listed
                        ? g.Op(GraphOp.Reshape, [g.Op(GraphOp.GetRows, [g.Op(GraphOp.View, [cache], [2, s.Dims, s.Pools, 1, 1, row, 0, 0, s.Dims * f16]), Leaf(GraphFormat.I32, [s.Pools], _ => order)])], [s.Dims, 1, s.Pools])
                        : g.Op(GraphOp.View, [cache], [3, s.Dims, 1, s.Pools, 1, s.Dims * f16, row, 0, s.Dims * f16]);
                    break;
            }
            int score = g.Op(GraphOp.LightningIndexer, [query, key, weights, visible]);
            int picks = g.Op(GraphOp.TopK, [score], [s.Top]);
            int mask = Leaf(GraphFormat.F16, [s.Cells, s.Rows], i => Adds(seen) ? new CausalMaskInput(s.Cells, s.Cells, s.Rows, 0) : Pattern(i, s.Cells, 1));
            int cells = Leaf(GraphFormat.I32, [s.PoolCells, s.Pools], _ => Enumerable.Range(0, s.Cells).ToArray());
            int last = Leaf(GraphFormat.I32, [tail, s.Rows], i =>
            {
                var rows = new int[tail * s.Rows];
                for (int r = 0; r < s.Rows; r++)
                    for (int t = 0, at = runs[i].S.Start + r, whole = (at + 1) / s.PoolCells * s.PoolCells; t < tail; t++) rows[r * tail + t] = whole + t <= at ? whole + t : s.Cells;
                return rows;
            });
            int q = Leaf(GraphFormat.F32, [Width, s.Rows, 1], _ => new float[Width * s.Rows]);
            int k = Leaf(GraphFormat.F16, [Width, s.Cells, 1], _ => new Half[Width * s.Cells]);
            int v = Leaf(GraphFormat.F16, [Width, s.Cells, 1], _ => Array.ConvertAll(values, value => (Half)value));
            for (int layer = 0; layer < layers; layer++)
            {
                int chosen = g.Op(GraphOp.TopKMask, [mask, picks, score, cells, last], [1, 1, 1]);
                g.Output(g.Op(GraphOp.FlashAttnExt, [q, k, v, chosen], [GraphAttentionPrecision.F32Accumulation, s.Top * s.PoolCells + tail], [1f, 0f, 0f]), Width * s.Rows);
            }
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            var results = new List<float[]>();
            for (int i = 0; i < runs.Length; i++)
            {
                var (data, handles) = (new IntPtr[inputs.Count], new object[inputs.Count]);
                for (int at = 0; at < inputs.Count; at++)
                {
                    object of = sources[at](i);
                    if (of is CausalMaskInput) { handles[at] = of; continue; }
                    GCHandle pin = GCHandle.Alloc(of, GCHandleType.Pinned);
                    pins.Add(pin);
                    data[at] = pin.AddrOfPinnedObject();
                }
                Assert.True(plan.Run(inputs.ToArray(), data, sizes.ToArray(), handles), plan.LastError);
                for (int layer = 0; layer < layers; layer++) results.Add((float[])plan.Outputs[layer].Clone());
            }
            return [.. results];
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }
}
