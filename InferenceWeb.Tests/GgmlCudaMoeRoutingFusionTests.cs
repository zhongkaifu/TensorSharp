// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml-cuda runs a mixture-of-experts layer's routing (scores, selection bias, top K, gather, normalize, scale: topk_moe) and the sum
/// of its experts (moe_weighted_reduction) as one kernel each when the nodes stand in the order llama.cpp builds them, which is the
/// order StandardDecoderModel's EmitRouteWeights, PlaceRoutesBeforeExperts and EmitExpertSum emit. Whichever kernels run, the routes are
/// the top K by score plus bias, the weights the scores without the bias over their sum, and the sum takes the routes' experts: here
/// against the same arithmetic on the host, at Nemotron 3.5 Lightning's sizes (sigmoid, biases near 40, K 6, scale 2.5) and at a softmax
/// router's, for a decode step's row and for prompt rows, replayed as the decode loop does.
/// </summary>
public sealed class GgmlCudaMoeRoutingFusionTests
{
    private const int Experts = 128, Width = 2688, Replays = 4;

    private readonly ITestOutputHelper _output;

    public GgmlCudaMoeRoutingFusionTests(ITestOutputHelper output) => _output = output;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(1, true)]
    [InlineData(8, true)]
    [InlineData(64, true)]
    [InlineData(1, false)]
    [InlineData(8, false)]
    [InlineData(64, false)]
    public unsafe void RoutesWeightsAndExpertSumFollowTheScores(int rows, bool sigmoid)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        int k = sigmoid ? 6 : 8;
        float scale = sigmoid ? 2.5f : 1f;
        var rng = new Random(128 * rows + k);
        float[] logits = new float[Experts * rows], bias = new float[Experts], table = new float[Experts * Width];
        for (int i = 0; i < bias.Length; i++) bias[i] = 40.64f + 0.07f * rng.NextSingle();
        for (int i = 0; i < table.Length; i++) table[i] = 2 * rng.NextSingle() - 1;
        float[] routes = new float[k * rows], weights = new float[k * rows], sums = new float[Width * rows];   // an I32 output arrives as its values
        GCHandle pinnedBias = GCHandle.Alloc(bias, GCHandleType.Pinned), pinnedTable = GCHandle.Alloc(table, GCHandleType.Pinned);
        try
        {
            using var g = new GgmlGraph(64, replayable: true);
            g.MarkBackendFusions();
            int input = g.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Experts, rows], 0, 0);
            int scored = g.Op(GgmlGraphOp.Scale, [input], [], [1f]);   // a node, as the router's product is: the kernel may write over it
            int probs = sigmoid ? g.Op(GgmlGraphOp.Sigmoid, scored) : g.Op(GgmlGraphOp.SoftMaxExt, scored);
            int ranked = sigmoid ? g.Op(GgmlGraphOp.Add, probs, g.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [Experts],
                pinnedBias.AddrOfPinnedObject(), Experts * sizeof(float))) : probs;
            int selected = g.Op(GgmlGraphOp.TopK, [ranked], [k]);
            int gathered = g.Op(GgmlGraphOp.GetRows, g.Op(GgmlGraphOp.Reshape, [probs], [1, Experts, rows]), selected);
            int picked = g.Op(GgmlGraphOp.Reshape, [gathered], [k, rows]);
            int total = g.Op(GgmlGraphOp.Clamp, [g.Op(GgmlGraphOp.SumRows, picked)], [], [6.103515625e-5f, float.PositiveInfinity]);
            int weight = g.Op(GgmlGraphOp.Scale, [g.Op(GgmlGraphOp.Reshape, [g.Op(GgmlGraphOp.Div, picked, total)], [1, k, rows])], [], [scale]);
            g.Effect(weight);
            int flat = g.Op(GgmlGraphOp.Reshape, [rows == 1 ? selected : g.Op(GgmlGraphOp.Cont, selected)], [(long)k * rows]);
            int experts = g.Op(GgmlGraphOp.Reshape, [g.Op(GgmlGraphOp.GetRows, g.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [Width, Experts],
                pinnedTable.AddrOfPinnedObject(), (long)table.Length * sizeof(float)), flat)], [Width, k, rows]);
            int weighted = g.Op(GgmlGraphOp.Mul, experts, weight);
            long rowBytes = Width * sizeof(float);
            var slices = new int[k];
            for (int j = 0; j < k; j++)
            {
                slices[j] = g.Op(GgmlGraphOp.View, [weighted], [2, Width, rows, 1, 1, rowBytes * k, 0, 0, j * rowBytes]);
                g.Effect(slices[j]);
            }
            int sum = slices.Aggregate((a, b) => g.Op(GgmlGraphOp.Add, a, b));
            g.Effect(sum);
            int routed = g.Op(GgmlGraphOp.Cont, selected), scaled = g.Op(GgmlGraphOp.Cont, weight);
            double weightError = 0, sumError = 0;
            fixed (float* from = logits, toRoutes = routes, toWeights = weights, toSums = sums)
            {
                g.Output(routed, (nint)toRoutes, routes.Length * sizeof(float));
                g.Output(scaled, (nint)toWeights, weights.Length * sizeof(float));
                g.Output(sum, (nint)toSums, sums.Length * sizeof(float));
                for (int replay = 0; replay < Replays; replay++)
                {
                    var expected = new (int[] Routes, double[] Weights)[rows];
                    for (int r = 0; r < rows; r++)
                        expected[r] = Draw(rng, logits.AsSpan(r * Experts, Experts), sigmoid ? bias : null, k, scale);
                    Assert.True(g.Run([input], [(nint)from], [logits.Length * sizeof(float)]), GgmlBasicOps.LastNativeError());
                    for (int r = 0; r < rows; r++)
                    {
                        Assert.Equal(expected[r].Routes, Array.ConvertAll(routes.AsSpan(r * k, k).ToArray(), v => (int)v));
                        for (int j = 0; j < k; j++)
                            weightError = Math.Max(weightError, Math.Abs(weights[r * k + j] / expected[r].Weights[j] - 1));
                        for (int c = 0; c < Width; c++)
                        {
                            double value = 0, size = 0;
                            for (int j = 0; j < k; j++)
                            {
                                double term = expected[r].Weights[j] * table[(long)expected[r].Routes[j] * Width + c];
                                value += term;
                                size += Math.Abs(term);
                            }
                            sumError = Math.Max(sumError, Math.Abs(sums[(long)r * Width + c] - value) / size);
                        }
                    }
                }
            }
            _output.WriteLine($"{rows} rows, K {k}: weights part by {weightError:E1} at most, the sums by {sumError:E1} of their terms");
            Assert.InRange(weightError, 0, 1e-6);
            Assert.InRange(sumError, 0, 2e-6);
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(pinnedBias.AddrOfPinnedObject());
            GgmlBasicOps.InvalidateHostBuffer(pinnedTable.AddrOfPinnedObject());
            pinnedBias.Free();
            pinnedTable.Free();
        }
    }

    /// <summary>One row's logits, its routes and their weights. Rows whose first K + 1 ranks are nearer than any kernel's rounding of
    /// the scores (score + 40 holds 4e-6) are drawn again: their order would be the kernel's choice.</summary>
    private static (int[] Routes, double[] Weights) Draw(Random rng, Span<float> logits, float[] bias, int k, float scale)
    {
        while (true)
        {
            for (int i = 0; i < logits.Length; i++) logits[i] = 8 * rng.NextSingle() - 5;
            double[] scores = new double[logits.Length];
            double top = logits[0], all = 0;
            foreach (float v in logits) top = Math.Max(top, v);
            foreach (float v in logits) all += Math.Exp(v - top);
            for (int i = 0; i < scores.Length; i++)
                scores[i] = bias != null ? 1 / (1 + Math.Exp(-logits[i])) : Math.Exp(logits[i] - top) / all;
            int[] order = Enumerable.Range(0, scores.Length).OrderByDescending(i => scores[i] + (bias?[i] ?? 0)).ToArray();
            bool apart = true;
            for (int j = 0; j < k && apart; j++)
            {
                double gap = scores[order[j]] + (bias?[order[j]] ?? 0) - scores[order[j + 1]] - (bias?[order[j + 1]] ?? 0);
                apart = gap > (bias != null ? 2e-5 : 1e-5 * scores[order[j]]);
            }
            if (!apart) continue;
            int[] routes = order[..k];
            double sum = routes.Sum(i => scores[i]);
            return (routes, routes.Select(i => scores[i] / sum * scale).ToArray());
        }
    }
}
