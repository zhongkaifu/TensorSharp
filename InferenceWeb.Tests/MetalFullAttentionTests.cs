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
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>GraphOp.FlashAttnExt of many rows over every key, without a mask, its keys and values rounded to halves, as the towers of
/// pictures and sound run it on ggml_metal (the kernels of tsg_metal_full_attn.h on a device with Metal's tensor API, ggml-metal's
/// elsewhere), against the attention written out in C#.</summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalFullAttentionTests(ITestOutputHelper output)
{
    /// <summary>How a program holds its queries, keys and values: strided views of one projection of all three, whose keys and values
    /// it casts (a tower's); rows of their own, cast; or keys and values that are halves already.</summary>
    public enum Operands { Projection, Casts, Halves }

    private sealed record Shape(int Width, int Heads, int Groups, int Rows, int Cells);

    private bool KernelsRun()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        if (GgmlMetalStepKernels.FullAttentionAvailable) return true;
        output.WriteLine("NOT RUN: this GPU has no tensor API with the layout the kernels are written for");
        return false;
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(72, 16, 16, 144, 144, Operands.Projection, 1f)]    // a Qwen tower's heads
    [InlineData(72, 16, 16, 1021, 1021, Operands.Projection, 1f)]  // rows that fill neither the last tile nor the last run of keys
    [InlineData(72, 16, 16, 580, 580, Operands.Projection, 8f)]    // rows that look at a few keys
    [InlineData(64, 12, 12, 200, 200, Operands.Projection, 1f)]
    [InlineData(96, 16, 16, 330, 330, Operands.Projection, 1f)]
    [InlineData(80, 4, 4, 17, 17, Operands.Casts, 1f)]
    [InlineData(128, 8, 8, 260, 260, Operands.Casts, 1f)]
    [InlineData(64, 12, 4, 100, 37, Operands.Casts, 1f)]           // query heads that share a key/value head, fewer keys than rows
    [InlineData(72, 6, 1, 40, 1500, Operands.Halves, 1f)]
    [InlineData(128, 12, 3, 49, 7, Operands.Halves, 4f)]
    [InlineData(96, 1, 1, 33, 1, Operands.Halves, 1f)]
    [InlineData(80, 2, 2, 4100, 90, Operands.Halves, 0f)]          // every key alike
    public void EveryRowAttendsEveryKeyAsWritten(int width, int heads, int groups, int rows, int cells, Operands operands, float peaks)
    {
        if (!KernelsRun()) return;
        var s = new Shape(width, heads, groups, rows, cells);
        (float[] q, float[] k, float[] v) = Values(s, rows * 31 + cells);
        float scale = peaks / MathF.Sqrt(width);
        float[] ours = null, ggmls = null;
        using (new MetalStepParts(GgmlMetalStepKernels.FullAttention))
            Assert.Equal(1, Taken(() => ours = Run(s, q, k, v, scale, operands)));
        using (new MetalStepParts(0))
            Assert.Equal(0, Taken(() => ggmls = Run(s, q, k, v, scale, operands)));
        double worst = Worst(s, q, k, v, scale, ours);
        string line = $"{s}, {operands}, peaks {peaks}: {worst:E2} off the exact row at worst, ggml's {Worst(s, q, k, v, scale, ggmls):E2}";
        output.WriteLine(line);
        // (The queries go in as halves too: a score is off by a part of its size.)
        Assert.True(worst < 1e-3 * Math.Max(1, peaks), line);
    }

    /// <summary>What stays with ggml's kernels: a mask, keys and values a program holds in F32, F32 all the way, the few rows of a
    /// decoder's step, other widths, and everything when the kernels are off.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherAttentionsStayGgmls()
    {
        if (!KernelsRun()) return;
        long Nodes(Shape s, Operands operands = Operands.Casts, bool mask = false, bool cast = true, long precision = GraphAttentionPrecision.F32Accumulation)
        {
            (float[] q, float[] k, float[] v) = Values(s, 5);
            float scale = 1f / MathF.Sqrt(s.Width);
            float[] got = null;
            long nodes = Taken(() => got = Run(s, q, k, v, scale, operands, mask, cast, precision));
            double worst = Worst(s, q, k, v, scale, got, halves: cast);
            Assert.True(worst < 3e-3, $"{s}, mask {mask}, cast {cast}, precision {precision}: {worst:E2}");
            return nodes;
        }
        var tower = new Shape(72, 4, 4, 60, 60);
        using (new MetalStepParts(GgmlMetalStepKernels.FullAttention))
        {
            Assert.Equal(1, Nodes(tower));
            Assert.Equal(1, Nodes(tower with { Rows = 17 }));
            Assert.Equal(0, Nodes(tower with { Rows = 16 }));
            Assert.Equal(0, Nodes(tower, mask: true));
            Assert.Equal(0, Nodes(tower, cast: false));
            Assert.Equal(0, Nodes(tower, precision: GraphAttentionPrecision.ExactF32));
            Assert.Equal(0, Nodes(tower with { Width = 48 }));
            Assert.Equal(0, Nodes(tower with { Width = 192 }));
        }
        using (new MetalStepParts(GgmlMetalStepKernels.Dense))
            Assert.Equal(0, Nodes(tower));
    }

    private static long Taken(Action run)
    {
        long before = GgmlMetalStepKernels.Nodes;
        run();
        return GgmlMetalStepKernels.Nodes - before;
    }

    private static (float[] Q, float[] K, float[] V) Values(Shape s, int seed)
    {
        var rng = new Random(seed);
        float Normal() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        float[] Many(int rows, int heads) => Enumerable.Range(0, s.Width * rows * heads).Select(_ => Normal()).ToArray();
        return (Many(s.Rows, s.Heads), Many(s.Cells, s.Groups), Many(s.Cells, s.Groups));   // [width, heads, rows], a token's heads together
    }

    /// <summary>The largest distance of a row [width] of a head from the exact one, over its size (some of the rows of a long attention).</summary>
    private static double Worst(Shape s, float[] q, float[] k, float[] v, float scale, float[] got, bool halves = true)
    {
        double Held(float x) => halves ? (float)(Half)x : x;
        double[] keys = k.Select(Held).ToArray(), values = v.Select(Held).ToArray();
        int[] rows = s.Rows * (long)s.Cells < 100_000 ? Enumerable.Range(0, s.Rows).ToArray()
            : Enumerable.Range(0, 24).Select(i => i * 7919 % s.Rows).Concat([0, s.Rows - 1]).Distinct().ToArray();
        var worst = new double[rows.Length];
        Parallel.For(0, rows.Length, i =>
        {
            int t = rows[i];
            var score = new double[s.Cells];
            var y = new double[s.Width];
            for (int h = 0; h < s.Heads; h++)
            {
                int group = h / (s.Heads / s.Groups);
                double top = double.NegativeInfinity, sum = 0, error = 0, size = 0;
                for (int c = 0; c < s.Cells; c++)
                {
                    double dot = 0;
                    for (int d = 0; d < s.Width; d++) dot += q[(t * s.Heads + h) * s.Width + d] * keys[(c * s.Groups + group) * s.Width + d];
                    top = Math.Max(top, score[c] = dot * scale);
                }
                Array.Clear(y);
                for (int c = 0; c < s.Cells; c++)
                {
                    double p = Math.Exp(score[c] - top);
                    sum += p;
                    for (int d = 0; d < s.Width; d++) y[d] += p * values[(c * s.Groups + group) * s.Width + d];
                }
                for (int d = 0; d < s.Width; d++)
                {
                    double want = y[d] / sum, e = got[(t * s.Heads + h) * s.Width + d] - want;
                    (error, size) = (error + e * e, size + want * want);
                }
                worst[i] = Math.Max(worst[i], double.IsNaN(error) ? double.PositiveInfinity : Math.Sqrt(error / size));
            }
        });
        return worst.Max();
    }

    private static float[] Run(Shape s, float[] q, float[] k, float[] v, float scale, Operands operands, bool mask = false, bool cast = true,
        long precision = GraphAttentionPrecision.F32Accumulation)
    {
        var pins = new List<GCHandle>();
        var (inputs, data, sizes) = (new List<int>(), new List<IntPtr>(), new List<long>());
        var g = new GraphProgramBuilder(record: true);
        int Leaf(int format, long[] ne, Array values)
        {
            GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(pin);
            long bytes = (format == GraphFormat.F16 ? 2L : 4L) * values.Length;
            int leaf = g.Leaf(GraphLeafRole.Input, format, ne, IntPtr.Zero, bytes);
            inputs.Add(leaf);
            data.Add(pin.AddrOfPinnedObject());
            sizes.Add(bytes);
            return leaf;
        }
        // [width, heads, rows] -> [width, rows, heads]
        int Turned(int x) => g.Op(GraphOp.Permute, [x], [0, 2, 1, 3]);
        int Rounded(int x) => cast ? g.Op(GraphOp.Cast, [x], [GraphFormat.F16]) : x;
        try
        {
            const long F = sizeof(float);
            long d = s.Width;
            int ql, kl, vl;
            if (operands == Operands.Projection)
            {
                Assert.True(s.Rows == s.Cells && s.Heads == s.Groups);
                int all = s.Width * s.Heads;
                var fused = new float[3 * all * s.Rows];
                for (int t = 0; t < s.Rows; t++)
                {
                    q.AsSpan(t * all, all).CopyTo(fused.AsSpan(3 * t * all));
                    k.AsSpan(t * all, all).CopyTo(fused.AsSpan((3 * t + 1) * all));
                    v.AsSpan(t * all, all).CopyTo(fused.AsSpan((3 * t + 2) * all));
                }
                int x = Leaf(GraphFormat.F32, [3L * all, s.Rows], fused);
                int View(int part) => g.Op(GraphOp.View, [x], [3, d, s.Heads, s.Rows, 1, d * F, 3 * all * F, 0, part * all * F]);
                (ql, kl, vl) = (Turned(View(0)), Rounded(Turned(View(1))), Rounded(Turned(View(2))));
            }
            else
            {
                ql = Turned(Leaf(GraphFormat.F32, [d, s.Heads, s.Rows], q));
                if (operands == Operands.Casts)
                    (kl, vl) = (Rounded(Turned(Leaf(GraphFormat.F32, [d, s.Groups, s.Cells], k))), Rounded(Turned(Leaf(GraphFormat.F32, [d, s.Groups, s.Cells], v))));
                else
                    (kl, vl) = (Turned(Leaf(GraphFormat.F16, [d, s.Groups, s.Cells], k.Select(x => (Half)x).ToArray())),
                        Turned(Leaf(GraphFormat.F16, [d, s.Groups, s.Cells], v.Select(x => (Half)x).ToArray())));
            }
            int[] sources = mask ? [ql, kl, vl, Leaf(GraphFormat.F16, [s.Cells, s.Rows], new Half[s.Cells * s.Rows])] : [ql, kl, vl];
            g.Output(g.Op(GraphOp.FlashAttnExt, sources, [precision], [scale, 0f, 0f]), d * s.Heads * s.Rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run(inputs.ToArray(), data.ToArray(), sizes.ToArray()), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            foreach (GCHandle pin in pins) pin.Free();
        }
    }
}
