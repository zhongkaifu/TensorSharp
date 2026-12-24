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
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's routed experts of a step of few rows on TensorSharp's kernels (tsg_metal_kq.h, TSG_GRAPH_KQ_EXPERTS): Q5_K and
/// Q6_K experts, whose (row, route) pairs keep the bits ggml-metal's own mat-vec kernel gives each of them, however many rows
/// the step has and whichever pairs share an expert.
/// </summary>
[Collection(MetalBlockQuantExpertsTests.Serial)]
public sealed class MetalBlockQuantExpertsTests
{
    /// <summary>The kernels are a switch of the process: nothing else compiles a graph while a test has set it.</summary>
    public const string Serial = "Metal grouped experts (process switch)";

    private const int Off = 0, MeasuredShapes = 1, EveryShape = 2;

    private sealed class Mode : IDisposable
    {
        private readonly int _before = GgmlWeightFiles.MetalGroupedExperts;
        public Mode(int mode) => GgmlWeightFiles.MetalGroupedExperts = mode;
        public void Dispose() => GgmlWeightFiles.MetalGroupedExperts = _before;
    }

    private const int Experts = 12, Routes = 3, ExpertRows = 100;

    private static (int Type, int Block, int BlockBytes) Format(string name) => name switch
    {
        "Q8_0" => (8, 32, 34),
        "Q4_K" => (12, 256, 144),
        "Q5_K" => (13, 256, 176),
        "Q6_K" => (14, 256, 210),
        _ => throw new ArgumentException(name),
    };

    /// <summary>A stack of random blocks: every code and scale bit as it falls, the F16 scales finite and of a weight's size.</summary>
    private static byte[] Stack(string name, int columns, int seed)
    {
        var (_, block, blockBytes) = Format(name);
        var rng = new Random(seed);
        byte[] raw = new byte[columns / block * ExpertRows * Experts * blockBytes];
        rng.NextBytes(raw);
        for (int at = 0; at < raw.Length; at += blockBytes)
        {
            Half scale = (Half)(float)(5e-4 * (1 + 7 * rng.NextDouble())), min = (Half)(float)(-2e-4 * (1 + 3 * rng.NextDouble()));
            BitConverter.TryWriteBytes(raw.AsSpan(name == "Q6_K" ? at + 208 : at), scale);
            if (name is "Q4_K" or "Q5_K") BitConverter.TryWriteBytes(raw.AsSpan(at + 2), min);
        }
        return raw;
    }

    /// <summary>Sixteen rows of activations over six decades, among them a huge value, a tiny one, a run of zeros, a row near
    /// 1e-9 and one near 1e6.</summary>
    private static float[][] Rows(int columns, int seed)
    {
        var rng = new Random(seed);
        float[][] rows = Enumerable.Range(0, 16).Select(_ => Enumerable.Range(0, columns)
            .Select(_ => (float)((rng.NextDouble() * 2 - 1) * Math.Exp(4 * (rng.NextDouble() * 2 - 1)))).ToArray()).ToArray();
        rows[0][5] = 3.0e7f;
        rows[1][40] = 1.0e-30f;
        Array.Clear(rows[3], 128, 32);
        for (int k = 0; k < columns; k++) (rows[4][k], rows[5][k]) = (rows[4][k] * 3.0e-9f, rows[5][k] * 2.0e6f);
        return rows;
    }

    /// <summary>Which three of the twelve experts each of the sixteen rows picks: most are picked by several rows.</summary>
    private static int[][] Picks(int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, 16).Select(_ => Enumerable.Range(0, Experts).OrderBy(_ => rng.Next()).Take(Routes).ToArray()).ToArray();
    }

    /// <summary>The products [ExpertRows, Routes, rows] of each window's rows, a step a window: a row picks its experts through a
    /// top-k of scores (so the ids are the device's own), each route its own input (<paramref name="own"/>) or the row's one.</summary>
    private static List<float[]> Run(string name, int columns, byte[] stack, bool own, float[][] pool, int[][] picks, params int[][] windows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle weight = GCHandle.Alloc(stack, GCHandleType.Pinned);
        var results = new List<float[]>();
        try
        {
            foreach (int[] window in windows)
            {
                int rows = window.Length, inputs = own ? Routes : 1;
                var g = new GraphProgramBuilder(record: true);
                int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [columns, inputs, rows], IntPtr.Zero, 4L * columns * inputs * rows);
                int scores = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [Experts, rows], IntPtr.Zero, 4L * Experts * rows);
                int w = g.Leaf(GraphLeafRole.Weight, Format(name).Type, [columns, ExpertRows, Experts], weight.AddrOfPinnedObject(), stack.Length);
                int ids = g.Op(GraphOp.TopK, [scores], [Routes]);
                g.Output(g.Op(GraphOp.MulMatId, [w, x, ids]), (long)ExpertRows * Routes * rows);
                using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
                var data = new float[columns * inputs * rows];
                var score = new float[Experts * rows];
                for (int t = 0; t < rows; t++)
                {
                    // Route j's input: the row itself, or (its own) the pool's row j further on.
                    for (int j = 0; j < inputs; j++) pool[(window[t] + j) % pool.Length].CopyTo(data, (t * inputs + j) * columns);
                    for (int j = 0; j < Routes; j++) score[t * Experts + picks[window[t]][j]] = Routes - j;
                }
                GCHandle a = GCHandle.Alloc(data, GCHandleType.Pinned), b = GCHandle.Alloc(score, GCHandleType.Pinned);
                try
                {
                    Assert.True(plan.Run([x, scores], [a.AddrOfPinnedObject(), b.AddrOfPinnedObject()], [4L * data.Length, 4L * score.Length]), plan.LastError);
                }
                finally
                {
                    a.Free();
                    b.Free();
                }
                results.Add((float[])plan.Outputs[0].Clone());
            }
            return results;
        }
        finally
        {
            GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(weight.AddrOfPinnedObject());
            weight.Free();
        }
    }

    private static long Taken(Action run)
    {
        long before = GgmlWeightFiles.MetalBlockQuantProducts();
        run();
        return GgmlWeightFiles.MetalBlockQuantProducts() - before;
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("Q5_K", 256)]
    [InlineData("Q5_K", 512)]
    [InlineData("Q5_K", 1536)]
    [InlineData("Q5_K", 2048)]
    [InlineData("Q6_K", 256)]
    [InlineData("Q6_K", 512)]
    [InlineData("Q6_K", 2048)]
    public void EveryPairKeepsGgmlMetalsBits(string name, int columns)
    {
        float[][] pool = Rows(columns, 41);
        int[][] picks = Picks(77);
        int[][] windows = [[3], [0, 1], [1, 0], [5, 2, 9], [6, 7, 8, 9, 10], Enumerable.Range(0, 8).ToArray(), Enumerable.Range(4, 9).ToArray(), Enumerable.Range(0, 16).ToArray()];
        byte[] stack = Stack(name, columns, 3);
        foreach (bool own in new[] { false, true })
        {
            List<float[]> steps = null, alone = null;
            using (new Mode(EveryShape)) Assert.Equal(windows.Length, Taken(() => steps = Run(name, columns, stack, own, pool, picks, windows)));
            // ggml-metal's kernel, every row in a step of its own.
            using (new Mode(Off)) Assert.Equal(0, Taken(() => alone = Run(name, columns, stack, own, pool, picks, Enumerable.Range(0, 16).Select(r => new[] { r }).ToArray())));
            for (int i = 0; i < windows.Length; i++)
                for (int t = 0; t < windows[i].Length; t++)
                    for (int v = 0; v < Routes * ExpertRows; v++)
                    {
                        float expected = alone[windows[i][t]][v], actual = steps[i][t * Routes * ExpertRows + v];
                        Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual),
                            $"{name}, {columns} columns, an input {(own ? "a route" : "a row")}: a step of {windows[i].Length} rows, row {t}, route {v / ExpertRows}, value {v % ExpertRows}: {actual:R}, ggml-metal's {expected:R}");
                    }
        }
    }

    /// <summary>What the kernels take when they are on (the shapes they were measured faster on), and that nothing is taken when
    /// they are off.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("Q5_K", 512, 1)]
    [InlineData("Q5_K", 2048, 5)]
    [InlineData("Q6_K", 512, 3)]
    [InlineData("Q6_K", 2048, 0)]
    [InlineData("Q4_K", 512, 0)]
    [InlineData("Q8_0", 512, 0)]
    public void OnlyMeasuredShapesAreTaken(string name, int columns, int fromRows)
    {
        float[][] pool = Rows(columns, 33);
        int[][] picks = Picks(5);
        byte[] stack = Stack(name, columns, 9);
        foreach (int rows in new[] { 1, 2, 3, 4, 5, 16, 17 })
        {
            int[] window = Enumerable.Range(0, rows).Select(r => r % 16).ToArray();
            void Step() => Run(name, columns, stack, own: false, pool, picks, window);
            using (new Mode(MeasuredShapes)) Assert.Equal(fromRows > 0 && rows >= fromRows && rows <= 16 ? 1 : 0, Taken(Step));
            using (new Mode(Off)) Assert.Equal(0, Taken(Step));
        }
    }
}

[CollectionDefinition(MetalBlockQuantExpertsTests.Serial, DisableParallelization = true)]
public sealed class MetalBlockQuantExpertsCollection;
