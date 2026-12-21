// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>GraphOp.FlashAttnExt where query heads share key/value heads, over an F16 cache, on ggml_metal (the kernels of
/// tsg_metal_gqa_attn.h on a device with Metal's tensor API, ggml-metal's elsewhere), against the attention written out in C#:
/// prompt chunks and verify windows, a causal mask, a ring's holes, rows that attend one cell and rows that attend none.</summary>
public sealed class MetalGqaAttentionTests(ITestOutputHelper output)
{
    private const int D = 128;

    [GgmlFact(BackendType.GgmlMetal)]
    public void TheHeadsOfAKeyValueHeadAttendAsWritten()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        foreach ((int tokens, int heads, int groups, int cells, string mask) in new[]
                 {
                     (4, 32, 2, 1024, "causal"), (16, 32, 2, 1024, "causal"), (16, 32, 2, 2560, "ring"), (16, 32, 2, 8192, "causal"), (19, 32, 8, 2048, "ring"),
                     (33, 8, 4, 1024, "causal"), (100, 32, 2, 2560, "ring"), (512, 32, 2, 4096, "causal"), (16, 32, 2, 4096, "none"), (64, 16, 1, 1024, "edges"),
                 })
            Check(tokens, heads, groups, cells, mask);
    }

    private void Check(int tokens, int heads, int groups, int cells, string kind)
    {
        var rng = new Random(tokens * 31 + cells);
        float Normal() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        var q = new float[D * tokens * heads];
        var k = new Half[D * cells * groups];
        var v = new Half[D * cells * groups];
        for (int i = 0; i < q.Length; i++) q[i] = Normal();
        for (int i = 0; i < k.Length; i++) (k[i], v[i]) = ((Half)Normal(), (Half)Normal());
        var mask = new Half[cells * tokens];
        for (int t = 0; t < tokens; t++)
            for (int c = 0; c < cells; c++)
            {
                bool seen = kind switch
                {
                    "causal" => c < cells - tokens - 7 + t,
                    "ring" => (c < 300 + t || c > 300 + tokens + 200) && c < cells - 64,   // stale cells ahead of the newest, a padded tail
                    "edges" => t % 3 == 0 ? c == cells - 1 : t % 3 == 1 && c < 70,          // one cell, a turn and a bit, none
                    _ => true,
                };
                mask[t * cells + c] = seen ? (Half)0f : Half.NegativeInfinity;
            }
        float scale = 3f / MathF.Sqrt(D);
        float[] got = Run(q, k, v, kind == "none" ? null : mask, tokens, heads, groups, cells, scale);

        var worst = new double[tokens];
        Parallel.For(0, tokens, t =>
        {
            for (int h = 0; h < heads; h += Math.Max(1, heads / 4) - (h == 0 ? 1 : 0))
            {
                int g = h / (heads / groups);
                var score = new double[cells];
                double top = double.NegativeInfinity;
                for (int c = 0; c < cells; c++)
                {
                    if (kind != "none" && Half.IsInfinity(mask[t * cells + c])) { score[c] = double.NegativeInfinity; continue; }
                    double s = 0;
                    for (int d = 0; d < D; d++) s += (double)q[(h * tokens + t) * D + d] * (float)k[(g * cells + c) * D + d];
                    top = Math.Max(top, score[c] = s * scale);
                }
                double sum = 0, error = 0, size = 0;
                var y = new double[D];
                for (int c = 0; c < cells && !double.IsInfinity(top); c++)
                {
                    double p = Math.Exp(score[c] - top);
                    sum += p;
                    for (int d = 0; d < D && p > 0; d++) y[d] += p * (float)v[(g * cells + c) * D + d];
                }
                for (int d = 0; d < D; d++)
                {
                    double want = sum > 0 ? y[d] / sum : 0, e = got[(t * heads + h) * D + d] - want;
                    error += e * e;
                    size += want * want;
                }
                worst[t] = Math.Max(worst[t], double.IsNaN(error) ? double.MaxValue : size > 0 ? Math.Sqrt(error / size) : Math.Sqrt(error));
            }
        });
        double max = 0;
        foreach (double w in worst) max = Math.Max(max, w);
        output.WriteLine($"{tokens} tokens, {heads}/{groups} heads, {cells} cells, {kind}: {max:E2}");
        Assert.True(max < 2e-3, $"{tokens} tokens, {heads}/{groups} heads, {cells} cells, {kind}: {max:E2}");
    }

    private static float[] Run(float[] q, Half[] k, Half[] v, Half[] mask, int tokens, int heads, int groups, int cells, float scale)
    {
        var pins = new List<GCHandle>();
        IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(h);
            return h.AddrOfPinnedObject();
        }
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int ql = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [D, tokens, heads], IntPtr.Zero, 4L * q.Length);
            int kl = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, [D, cells, groups], IntPtr.Zero, 2L * k.Length);
            int vl = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, [D, cells, groups], IntPtr.Zero, 2L * v.Length);
            var inputs = new List<int> { ql, kl, vl };
            var data = new List<IntPtr> { Pin(q), Pin(k), Pin(v) };
            var sizes = new List<long> { 4L * q.Length, 2L * k.Length, 2L * v.Length };
            int[] operands = [ql, kl, vl];
            if (mask != null)
            {
                int ml = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, [cells, tokens], IntPtr.Zero, 2L * mask.Length);
                inputs.Add(ml);
                data.Add(Pin(mask));
                sizes.Add(2L * mask.Length);
                operands = [ql, kl, vl, ml];
            }
            int y = g.Op(GraphOp.FlashAttnExt, operands, [10], [scale, 0f, 0f]);
            g.Output(y, (long)D * tokens * heads);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run(inputs.ToArray(), data.ToArray(), sizes.ToArray()), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            foreach (GCHandle h in pins) h.Free();
        }
    }
}
