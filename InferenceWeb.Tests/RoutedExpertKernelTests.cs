// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The routed experts of Mistral 5 on ggml_cuda as one node (tsg_routed_experts.h): down(relu(limit tanh(up x / limit))^2) of each route times its weight,
/// summed over a row's routes. Tokens and activations are rounded to 127 steps of the peak of 32 values, as ggml-cuda's own products round them, so that rule in
/// double precision is what the kernels are held to. The region's own ops are NaN here, so that a layer the node does not take fails.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class RoutedExpertKernelTests(ITestOutputHelper output)
{
    private const int Q2K = 10, Q3K = 11, IQ2XXS = 16, IQ2XS = 17, IQ3XXS = 18, IQ1S = 19, IQ3S = 21, IQ2S = 22, MXFP4 = 39;   // ggml_type
    private const int Experts = 40, Routes = 10, Most = 100;
    private const float Limit = 16;

    private static GgmlGraphExecutor Executor => GgmlGraphExecutor.For(TestGates.PinnedGgmlBackendType);

    /// <summary>The first <paramref name="rows"/> tokens' sums, in every one of <paramref name="runs"/> runs of one plan: a replayable plan's are captured after
    /// the first ones. <paramref name="alone"/>: a step whose rows are to be computed as one-row steps (GraphProgram.RowSteps).</summary>
    private static float[] Run(MetalPromptExpertTests.Blocks up, MetalPromptExpertTests.Blocks down, float[] x, int[] ids, float[] weights, int rows, int runs, bool alone = false)
    {
        int hidden = up.Values, inner = down.Values;
        const int rest = 3;     // a router's picks are the first of a longer line of a sort
        int[] line = Enumerable.Range(0, (Routes + rest) * rows).Select(i => i % (Routes + rest) is int r && r < Routes ? ids[i / (Routes + rest) * Routes + r] : -1).ToArray();
        var pins = new List<GCHandle>();
        IntPtr Pin(Array values)
        {
            pins.Add(GCHandle.Alloc(values, GCHandleType.Pinned));
            return pins[^1].AddrOfPinnedObject();
        }
        IntPtr first = Pin(up.Raw), second = Pin(down.Raw);
        try
        {
            var g = new GraphProgramBuilder(record: true);
            if (alone) g.MarkRowSteps();
            int tokens = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [hidden, 1, rows], IntPtr.Zero, 4L * hidden * rows);
            int picked = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [Routes + rest, rows], IntPtr.Zero, 4L * line.Length);
            int share = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1, Routes, rows], IntPtr.Zero, 4L * Routes * rows);
            int picks = g.Op(GraphOp.View, [picked], [2, Routes, rows, 1, 1, 4L * (Routes + rest), 0, 0, 0]);
            int act = g.Op(GraphOp.MulMatId, [g.Leaf(GraphLeafRole.Weight, up.Format, [hidden, inner, Experts], first, up.Raw.Length), tokens, picks]);
            act = g.Op(GraphOp.Tanh, g.Op(GraphOp.Scale, [act], default, [1 / Limit]));
            act = g.Op(GraphOp.Sqr, g.Op(GraphOp.Relu, g.Op(GraphOp.Scale, [act], default, [Limit])));
            int made = g.Op(GraphOp.MulMatId, [g.Leaf(GraphLeafRole.Weight, down.Format, [inner, hidden, Experts], second, down.Raw.Length), act, picks]);
            g.BeginFused(GraphFusion.MoeWeightedReduce, [made, share]);
            int lost = g.Op(GraphOp.Scale, [g.Op(GraphOp.Reshape, [tokens], [hidden, rows])], default, [float.NaN]);
            g.EndFused([lost]);
            g.Output(lost, (long)hidden * rows);
            float[] values = x[..(hidden * rows)], parts = weights[..(Routes * rows)];
            using IGraphPlan plan = Executor.Compile(g.ToProgram(replayable: true, reorder: false));
            float[] sums = null;
            for (int run = 0; run < runs; run++)
            {
                Assert.True(plan.Run([tokens, picked, share], [Pin(values), Pin(line), Pin(parts)], [4L * values.Length, 4L * line.Length, 4L * parts.Length]), plan.LastError);
                if (sums == null) sums = (float[])plan.Outputs[0].Clone();
                else Assert.True(plan.Outputs[0].AsSpan().SequenceEqual(sums), $"run {run} of {rows} rows gave other numbers");
            }
            return sums;
        }
        finally
        {
            Executor.Invalidate(first);
            Executor.Invalidate(second);
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    private static double[] Rounded(double[] v)
    {
        var made = new double[v.Length];
        for (int b = 0; b < v.Length; b += 32)
        {
            double peak = 0;
            for (int i = b; i < b + 32; i++) peak = Math.Max(peak, Math.Abs(v[i]));
            if (peak > 1e-30) for (int i = b; i < b + 32; i++) made[i] = Math.Round(v[i] * 127 / peak) * peak / 127;
        }
        return made;
    }

    private static double[] Rule(MetalPromptExpertTests.Blocks up, MetalPromptExpertTests.Blocks down, float[] x, int[] ids, float[] weights, int row)
    {
        int hidden = up.Values, inner = down.Values;
        double[] token = Rounded(Array.ConvertAll(x[(row * hidden)..((row + 1) * hidden)], v => (double)v)), sums = new double[hidden];
        for (int r = 0; r < Routes; r++)
        {
            int e = ids[row * Routes + r];
            var act = new double[inner];
            for (int n = 0; n < inner; n++)
            {
                double u = 0;
                double[] w = up.At(e * inner + n);
                for (int i = 0; i < hidden; i++) u += w[i] * token[i];
                act[n] = Math.Pow(Math.Max(Limit * Math.Tanh(u / Limit), 0), 2);
            }
            act = Rounded(act);
            for (int n = 0; n < hidden; n++)
            {
                double y = 0;
                double[] w = down.At(e * hidden + n);
                for (int i = 0; i < inner; i++) y += w[i] * act[i];
                sums[n] += y * weights[row * Routes + r];
            }
        }
        return sums;
    }

    /// <summary>Steps of one row to a prompt's hundred, over experts some rows share, with rows of zeros, of tiny values and of large ones: the rule's numbers
    /// but for activations that lie so near the middle of two steps that F32 rounds them the other way, and a row's numbers whatever lies beside it.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(IQ2XXS, IQ1S, 768, 4096)]       // Mistral 5's experts
    [InlineData(IQ2XS, IQ2S, 768, 4096)]
    [InlineData(MXFP4, MXFP4, 768, 4096)]
    [InlineData(IQ3XXS, IQ3S, 768, 1024)]
    [InlineData(IQ1S, IQ2XXS, 256, 512)]
    [InlineData(IQ2S, IQ2XS, 1024, 256)]
    [InlineData(IQ3S, IQ3XXS, 512, 768)]
    [InlineData(MXFP4, IQ1S, 256, 1280)]
    [InlineData(Q3K, Q2K, 768, 4096)]
    [InlineData(Q2K, Q3K, 512, 1024)]
    public void RowsAreTheRoundedProducts(int up, int down, int hidden, int inner)
    {
        var ups = new MetalPromptExpertTests.Blocks(1, up, hidden, inner * Experts, 6);
        var downs = new MetalPromptExpertTests.Blocks(2, down, inner, hidden * Experts, 6);
        var random = new Random(3);
        int[] ids = Enumerable.Range(0, Most).SelectMany(t => Enumerable.Range(0, Experts).OrderBy(e => random.NextDouble() + (e < Routes && t % 3 == 0 ? 0 : 0.5)).Take(Routes)).ToArray();
        float[] weights = Enumerable.Range(0, Most * Routes).Select(_ => (float)random.NextDouble()).ToArray(), x = MetalPromptExpertTests.Rows(4, hidden, Most, 2);
        (int Row, float Factor)[] rare = [(2, 0), (4, 1e-25f), (6, 1e4f), (40, 0), (41, 1e-3f), (77, 50)];
        foreach ((int t, float factor) in rare) for (int i = 0; i < hidden; i++) x[t * hidden + i] *= factor;
        double worst = 0;
        float[] step = Run(ups, downs, x, ids, weights, 8, 6);
        foreach (int rows in new[] { 1, 2, 3, 5, 9, 16, 17, 33, Most })
        {
            float[] sums = Run(ups, downs, x, ids, weights, rows, rows < 4 ? 6 : 2);
            Assert.DoesNotContain(sums, v => !float.IsFinite(v));
            if (rows <= 8) Assert.True(sums.AsSpan().SequenceEqual(step.AsSpan(0, sums.Length)), $"{rows} rows gave other numbers than 8");
            foreach (int row in rows == Most ? new[] { 0, 1, 2, 4, 6, 40, 41, 63, 77, 99 } : [0, rows - 1])
            {
                double[] rule = Rule(ups, downs, x, ids, weights, row);
                double size = Math.Sqrt(rule.Sum(v => v * v)), gap = 0;
                for (int i = 0; i < hidden; i++) gap += Math.Pow(sums[row * hidden + i] - rule[i], 2);
                gap = Math.Sqrt(gap);
                if (size == 0) Assert.Equal(0, gap);
                else worst = Math.Max(worst, gap / size);
                if (rows <= 8 || row >= 8) continue;
                double apart = 0;
                for (int i = 0; i < hidden; i++) apart += Math.Pow(sums[row * hidden + i] - (double)step[row * hidden + i], 2);
                Assert.True(Math.Sqrt(apart) <= 2e-6 * size, $"row {row} of {rows}: {Math.Sqrt(apart) / size:E2} from a step's");
            }
        }
        output.WriteLine($"formats {up}, {down} [{hidden}, {inner}]: within {worst:E2} of the rule");
        bool before = GgmlBasicOps.GetRowInvariantDecode();
        try
        {
            GgmlBasicOps.SetRowInvariantDecode(true);
            foreach (int rows in new[] { 1, 2, 8, 20 })
            {
                float[] sums = Run(ups, downs, x, ids, weights, rows, 2, alone: true);
                Assert.True(sums.AsSpan(0, Math.Min(rows, 8) * hidden).SequenceEqual(step.AsSpan(0, Math.Min(rows, 8) * hidden)), $"{rows} rows as steps of their own");
            }
        }
        finally { GgmlBasicOps.SetRowInvariantDecode(before); }
        Assert.True(worst < 2e-3, $"{worst:E2}");
    }

    /// <summary>A route to no expert (id -1, whose result ggml's MUL_MAT_ID makes 0) adds nothing: the sums of the same route at a weight of 0.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1, false)]
    [InlineData(3, false)]
    [InlineData(20, true)]
    [InlineData(40, false)]
    public void ARouteToNoExpertAddsNothing(int rows, bool alone)
    {
        const int hidden = 768, inner = 1024;
        var ups = new MetalPromptExpertTests.Blocks(5, IQ2XXS, hidden, inner * Experts, 6);
        var downs = new MetalPromptExpertTests.Blocks(6, IQ1S, inner, hidden * Experts, 6);
        var random = new Random(7);
        int[] ids = Enumerable.Range(0, rows).SelectMany(_ => Enumerable.Range(0, Experts).OrderBy(_ => random.Next()).Take(Routes)).ToArray(), fewer = (int[])ids.Clone();
        float[] weights = Enumerable.Range(0, rows * Routes).Select(_ => (float)random.NextDouble()).ToArray(), none = (float[])weights.Clone();
        float[] x = MetalPromptExpertTests.Rows(8, hidden, rows, 2);
        for (int route = 0; route < fewer.Length; route++)
            if (route % 7 == 0 || route / Routes == 2) (fewer[route], none[route]) = (-1, 0);     // (the third row has no expert at all)
        bool before = GgmlBasicOps.GetRowInvariantDecode();
        try
        {
            GgmlBasicOps.SetRowInvariantDecode(alone);
            float[] sums = Run(ups, downs, x, fewer, weights, rows, 2, alone), expected = Run(ups, downs, x, ids, none, rows, 1, alone);
            Assert.DoesNotContain(sums, v => !float.IsFinite(v));
            Assert.Contains(sums, v => v != 0);
            Assert.True(sums.AsSpan().SequenceEqual(expected));
        }
        finally { GgmlBasicOps.SetRowInvariantDecode(before); }
    }
}
