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

namespace InferenceWeb.Tests;

public sealed partial class MetalStepKernelTests
{
    /// <summary>Qwen4's n-gram layer over a prompt's rows (<see cref="GraphFusion.NgramLayer"/>; its own ops return NaN here), in two steps that share
    /// their sequences' histories, some with fewer rows than a history has: the streams, the histories they leave, and the read behind them, whose
    /// normed streams the layer has made. Against the formula in double precision.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.Steps)]
    [InlineData(256, 4, 3, 3, new[] { 40 }, new[] { 17 })]
    [InlineData(256, 4, 3, 3, new[] { 1, 20, 5, 6, 7 }, new[] { 30, 1, 2, 4, 9 })]
    [InlineData(512, 8, 2, 1, new[] { 1, 1, 33 }, new[] { 2, 60, 1 })]
    [InlineData(2048, 4, 4, 2, new[] { 100 }, new[] { 3, 16 })]
    [InlineData(4096, 4, 3, 3, new[] { 18, 2 }, new[] { 5, 13 })]
    [InlineData(8192, 4, 2, 4, new[] { 20 }, new[] { 18 })]
    [InlineData(256, 4, 3, 3, new[] { 1100 }, new[] { 3, 1030 })]
    public void APromptsNgramLayerMovesItsHistoriesOn(int n, int hc, int taps, int distance, int[] first, int[] second)
    {
        const float eps = 1e-6f, floor = 1e-4f;
        const int rank = 32;
        int width = n * hc, history = (taps - 1) * distance;
        var rng = new Random(n + hc + first[0]);
        float[] Gamma(double around) => [.. Normal(rng, width, 0.1).Select(v => (float)around + v)];
        float[] keyGamma = Gamma(1), streamGamma = Gamma(0.8), gatedGamma = Gamma(0.5), readGamma = Gamma(0.6), tap = Normal(rng, width * taps, 0.4);
        (int Format, byte[] Data) down = (Q8, Weights(Q8, width, rank, 0.02, 51)), inject = (Q8, Weights(Q8, width, hc, 0.02, 52)), up = (Q8, Weights(Q8, rank, width, 0.1, 53));
        float[][] pasts = [.. Enumerable.Range(0, Math.Max(first.Length, second.Length)).Select(_ => Normal(rng, width * history))];
        double[][] exactPasts = [.. pasts.Select(p => p.Select(v => (double)v).ToArray())];
        GCHandle[] pins = [.. pasts.Select(p => GCHandle.Alloc(p, GCHandleType.Pinned))];
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Metal);
        try
        {
            using var _ = new MetalStepParts(GgmlMetalStepKernels.HyperConnections);
            foreach (int[] counts in new[] { first, second })
            {
                int rows = counts.Sum();
                float[] x = Normal(rng, width * rows), key = Normal(rng, width * rows, 3), value = Normal(rng, n * rows, 0.7);
                Array.Clear(x, 3 * width + n, n);       // a stream of zeros, whose score is none: the gate is a half
                Array.Clear(value, 5 * n, n);           // and a row without a value
                Array.Clear(x, 6 * width, n);           // and one with a score below the floor, which its gate takes
                (x[6 * width], key[6 * width]) = (1, 1e-5f);
                float[][] y = null;
                Assert.Equal(2, Taken(() => y = Step(
                    [(GraphFormat.F32, [width], keyGamma), (GraphFormat.F32, [width], streamGamma), (GraphFormat.F32, [width], gatedGamma), (GraphFormat.F32, [width, taps], tap),
                        (GraphFormat.F32, [width], readGamma), (down.Format, [width, rank], down.Data), (inject.Format, [width, hc], inject.Data), (up.Format, [rank, width], up.Data)],
                    [([width, rows], x), ([width, rows], key), ([n, rows], value)],
                    (g, w, i) =>
                    {
                        int[] leaves = [.. counts.Select((_, s) => g.Leaf(GraphLeafRole.State, GraphFormat.F32, [width, history], pins[s].AddrOfPinnedObject(), F * pasts[s].Length))];
                        g.BeginFused(GraphFusion.NgramLayer, [i[0], i[1], i[2], w[0], w[1], w[2], w[3], .. leaves], [n, hc, taps, distance, .. counts.Select(c => (long)c)], [eps, floor]);
                        int streams = g.Op(GraphOp.Scale, [i[0]], default, [float.NaN]);
                        g.EndFused([streams]);
                        (int mixed, int injected) = HcRead(g, streams, w[4], w[5], w[6], w[7], n, hc, rank, rows, eps);
                        return [(streams, (long)width * rows), (mixed, (long)n * rows), (injected, (long)hc * rows)];
                    })));
                double[] exact = NgramLayer(n, hc, taps, distance, counts, x, key, value, keyGamma, streamGamma, gatedGamma, tap, exactPasts, eps, floor);
                double streamsOff = 0, meansOff = 0, weightsOff = 0;
                foreach (int t in Enumerable.Range(0, rows).Where(t => n * rows < 40_000 || t < 12 || t % 101 == 0 || t >= rows - 12))
                {
                    double[] s = exact[(t * width)..((t + 1) * width)];
                    (double[] mean, double[] into) = ExactRead(n, hc, rank, eps, readGamma, down, inject, up, s);
                    streamsOff = Math.Max(streamsOff, Distance(y[0][(t * width)..((t + 1) * width)], s));
                    meansOff = Math.Max(meansOff, Distance(y[1][(t * n)..((t + 1) * n)], mean));
                    weightsOff = Math.Max(weightsOff, Distance(y[2][(t * hc)..((t + 1) * hc)], into));
                }
                float[][] left = [.. counts.Select((_, s) => HistoryOf(s))];
                double pastsOff = counts.Select((_, s) => Distance(left[s], exactPasts[s])).Max();
                string line = $"{hc} streams of {n}, {taps} taps {distance} apart, rows {string.Join("+", counts)}: streams {streamsOff:E2}, histories {pastsOff:E2}, mean {meansOff:E2}, "
                    + $"weights {weightsOff:E2} off the exact ones";
                output.WriteLine(line);
                Assert.True(streamsOff < 2e-6 && pastsOff < 2e-6 && meansOff < 1.5e-3 && weightsOff < 5e-3, line);
            }
        }
        finally
        {
            foreach (GCHandle pin in pins)
            {
                executor.Invalidate(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }

        // As a later graph reads it.
        float[] HistoryOf(int s)
        {
            var g = new GraphProgramBuilder(record: true);
            g.Output(g.Op(GraphOp.Cont, g.Leaf(GraphLeafRole.State, GraphFormat.F32, [width, history], pins[s].AddrOfPinnedObject(), F * pasts[s].Length)), pasts[s].Length);
            using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([], [], []), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
    }

    /// <summary>The layer's streams in double precision; `pasts` move on.</summary>
    private static double[] NgramLayer(int n, int hc, int taps, int distance, int[] counts, float[] x, float[] key, float[] value, float[] keyGamma, float[] streamGamma,
        float[] gatedGamma, float[] tap, double[][] pasts, double eps, double floor)
    {
        int width = n * hc, history = (taps - 1) * distance;
        var y = new double[x.Length];
        for (int s = 0, first = 0; s < counts.Length; first += counts[s++])
        {
            var padded = new double[(history + counts[s]) * width];
            pasts[s].CopyTo(padded, 0);
            for (int r = 0; r < counts[s]; r++)
                for (int c = 0; c < hc; c++)
                {
                    int t = first + r, at = (t * hc + c) * n;
                    double xx = 0, kk = 0, vv = 0, dot = 0;
                    for (int m = 0; m < n; m++)
                    {
                        (double a, double b, double v) = (x[at + m], key[at + m], value[t * n + m]);
                        (xx, kk, vv, dot) = (xx + a * a, kk + b * b, vv + v * v, dot + a * streamGamma[c * n + m] * b * keyGamma[c * n + m]);
                    }
                    double score = dot / Math.Sqrt(xx / n + eps) / Math.Sqrt(kk / n + eps) / Math.Sqrt(n);
                    double gate = 1 / (1 + Math.Exp(-Math.Sign(score) * Math.Sqrt(Math.Max(Math.Abs(score), floor)))), factor = gate / Math.Sqrt(gate * gate * vv / n + eps);
                    for (int m = 0; m < n; m++)
                    {
                        int channel = c * n + m;
                        padded[(history + r) * width + channel] = value[t * n + m] * factor * gatedGamma[channel];
                        double sum = 0;
                        for (int k = 0; k < taps; k++) sum += tap[k * width + channel] * padded[(history + r - (taps - 1 - k) * distance) * width + channel];
                        y[at + m] = x[at + m] + value[t * n + m] * gate + sum / (1 + Math.Exp(-sum));
                    }
                }
            pasts[s] = padded[^(history * width)..];
        }
        return y;
    }
}
