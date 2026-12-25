// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>The class that switches <see cref="GgmlMetalPromptExperts.Enable"/> off for its reference.</summary>
[CollectionDefinition(nameof(MetalPromptExpertTests), DisableParallelization = true)]
public sealed class MetalPromptExpertCollection;

/// <summary>
/// A prompt step's routed experts on TensorSharp's Metal kernels (tsg_metal_prompt_experts.h) against ggml-metal's own ops in the same
/// program (the gate, up and down products of the experts a row picks, the activation, the route weights and the routes' sum) and
/// against the sums written out in F64: every weight format, activations, odd row counts and expert patterns.
/// </summary>
[Collection(nameof(MetalPromptExpertTests))]
public sealed class MetalPromptExpertTests(ITestOutputHelper output)
{
    private const int Q8 = 8, Q40 = 2, Q4 = 12, Q5 = 13, Q6 = 14;   // ggml_type

    static MetalPromptExpertTests()
    {
        // The backend keeps buffers between graphs: freed before Metal's device singleton is.
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => GgmlBasicOps.Shutdown();
    }

    /// <summary>What stands between the gate and up products and the down product.</summary>
    public enum Gate { Swiglu, ClampedSwiglu, Geglu, FusedSwiglu, FusedGeglu }
    private const float Limit = 1.5f;   // a clamped SwiGLU's

    /// <summary>Weight rows of random valid blocks and the values the blocks hold.</summary>
    private sealed class Blocks
    {
        public readonly int Format, Values, Rows;
        public readonly byte[] Raw;
        public long[] Shape;

        public Blocks(int seed, int format, int values, int rows, double scale = 1)
        {
            (Format, Values, Rows, Shape) = (format, values, rows, [values, rows]);
            int unit = format is Q8 or Q40 ? 32 : 256, bytes = format switch { Q8 => 34, Q40 => 18, Q4 => 144, Q5 => 176, _ => 210 };
            var rng = new Random(seed);
            Raw = new byte[(long)values / unit * rows * bytes];
            rng.NextBytes(Raw);
            double wide = scale * 2.5e-2;   // the largest weight, about
            for (int b = 0; b < Raw.Length; b += bytes)
            {
                double u = 1 + rng.NextDouble();
                if (format == Q8) Put(b, wide / 256 * u);
                else if (format == Q40) Put(b, wide / 16 * u);
                else if (format == Q6) { Put(b + 208, wide / 32 / 128 * u); }
                else
                {
                    Put(b, wide / (format == Q4 ? 15 : 31) / 63 * u);
                    Put(b + 2, wide / 2 / 63 * u);
                }
            }
        }

        private void Put(int at, double v) => BitConverter.TryWriteBytes(Raw.AsSpan(at), (Half)v);
        private double Get(int at) => (double)BitConverter.ToHalf(Raw, at);

        /// <summary>Row <paramref name="n"/> as ggml-quants.c dequantizes it.</summary>
        public double[] Row(int n)
        {
            var w = new double[Values];
            for (int k = 0; k < Values; k++)
            {
                if (Format == Q8)
                {
                    int q = (n * (Values / 32) + k / 32) * 34;
                    w[k] = Get(q) * (sbyte)Raw[q + 2 + k % 32];
                    continue;
                }
                if (Format == Q40)
                {
                    int q = (n * (Values / 32) + k / 32) * 18, c40 = Raw[q + 2 + k % 16];
                    w[k] = Get(q) * ((k % 32 < 16 ? c40 & 15 : c40 >> 4) - 8);
                    continue;
                }
                int size = Format switch { Q4 => 144, Q5 => 176, _ => 210 }, b = (n * (Values / 256) + k / 256) * size, e = k % 256, g = e / 32, l = e % 32;
                if (Format == Q6)
                {
                    int half = e / 128, part = g % 4, low = Raw[b + 64 * half + 32 * (part & 1) + l], high = Raw[b + 128 + 32 * half + l];
                    int code = ((part & 2) != 0 ? low >> 4 : low & 15) | (high >> (2 * part) & 3) << 4;
                    w[k] = Get(b + 208) * (sbyte)Raw[b + 192 + e / 16] * (code - 32);
                    continue;
                }
                int s, m;
                if (g < 4) { s = Raw[b + 4 + g] & 63; m = Raw[b + 8 + g] & 63; }
                else
                {
                    s = Raw[b + 8 + g] & 15 | (Raw[b + g] >> 6) << 4;
                    m = Raw[b + 8 + g] >> 4 | (Raw[b + 4 + g] >> 6) << 4;
                }
                int at = b + (Format == Q4 ? 16 : 48) + g / 2 * 32 + l, c = (g & 1) != 0 ? Raw[at] >> 4 : Raw[at] & 15;
                if (Format == Q5) c |= (Raw[b + 16 + l] >> g & 1) << 4;
                w[k] = Get(b) * s * c - Get(b + 2) * m;
            }
            return w;
        }

        private double[][] _rows;
        public double[][] All => _rows ??= Enumerable.Range(0, Rows).AsParallel().AsOrdered().Select(Row).ToArray();
    }

    private static float[] Rows(int seed, int values, int rows, double scale = 1)
    {
        var rng = new Random(seed);
        var x = new float[values * rows];
        for (int i = 0; i < x.Length; i++)
            x[i] = (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        return x;
    }

    /// <summary>One run of a program over weight leaves and inputs; <paramref name="own"/> false: ggml-metal's kernels.</summary>
    private static float[][] Run(bool own, IReadOnlyList<Blocks> weights, IReadOnlyList<(Array Values, long[] Shape)> inputs,
        Func<GraphProgramBuilder, int[], int[], (int Node, long Floats)[]> emit)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        var pins = new List<GCHandle>();
        IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(h);
            return h.AddrOfPinnedObject();
        }
        var bound = new List<IntPtr>();
        GgmlMetalPromptExperts.Enable(own);
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int[] x = inputs.Select(i => g.Leaf(GraphLeafRole.Input, i.Values is int[] ? GraphFormat.I32 : GraphFormat.F32, i.Shape, IntPtr.Zero, 4L * i.Values.Length)).ToArray();
            int[] w = weights.Select(m =>
            {
                IntPtr data = Pin(m.Raw);
                bound.Add(data);
                return g.Leaf(GraphLeafRole.Weight, m.Format, m.Shape, data, m.Raw.Length);
            }).ToArray();
            foreach ((int node, long floats) in emit(g, w, x)) g.Output(node, floats);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: false, reorder: false));
            Assert.True(plan.Run(x, inputs.Select(i => Pin(i.Values)).ToArray(), inputs.Select(i => 4L * i.Values.Length).ToArray()), plan.LastError);
            return plan.Outputs.Select(o => (float[])o.Clone()).ToArray();
        }
        finally
        {
            GgmlMetalPromptExperts.Enable(true);
            foreach (IntPtr data in bound) GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(data);
            foreach (GCHandle h in pins) h.Free();
        }
    }

    private bool KernelsRun()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        if (GgmlMetalPromptExperts.Available) return true;
        output.WriteLine("NOT RUN: this GPU has no Metal 4 tensor API");
        return false;
    }

    private static bool Same(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    /// <summary>A layer of <paramref name="experts"/> experts [h -> f -> h], and the program of one step over it.</summary>
    private sealed class Layer
    {
        private readonly Gate _gate;
        private readonly int _h, _f, _experts;
        public readonly Blocks Gates, Ups, Downs, Both;

        public Layer(Gate gate, int gateFormat, int downFormat, int h, int f, int experts)
        {
            (_gate, _h, _f, _experts) = (gate, h, f, experts);
            Gates = new Blocks(11, gateFormat, h, f * experts, 4) { Shape = [h, f, experts] };
            Ups = new Blocks(12, gateFormat, h, f * experts, 4) { Shape = [h, f, experts] };
            Downs = new Blocks(13, downFormat, f, h * experts) { Shape = [f, h, experts] };
            if (gate is not (Gate.FusedSwiglu or Gate.FusedGeglu)) return;
            Both = new Blocks(14, gateFormat, h, 2 * f * experts) { Shape = [h, 2 * f, experts] };   // each expert's [gate | up]
            int part = Gates.Raw.Length / experts;
            for (int e = 0; e < experts; e++)
            {
                Gates.Raw.AsSpan(e * part, part).CopyTo(Both.Raw.AsSpan(2 * e * part));
                Ups.Raw.AsSpan(e * part, part).CopyTo(Both.Raw.AsSpan((2 * e + 1) * part));
            }
        }

        /// <summary>The layer's output [h, rows] as the decoder runtime emits it (GraphFusion.MoeWeightedReduce, the routes' views
        /// before their sum: ggml-metal fuses the two).</summary>
        public float[] Run(bool own, float[] x, int[] ids, float[] weights, int routes)
        {
            int rows = ids.Length / routes;
            Blocks[] stacks = Both != null ? [Both, Downs] : [Gates, Ups, Downs];
            return MetalPromptExpertTests.Run(own, stacks, [(x, [_h, rows]), (ids, [routes, rows]), (weights, [1, routes, rows])], (g, w, input) =>
            {
                int b = g.Op(GraphOp.Reshape, [input[0]], [_h, 1, rows]), act;
                int first = g.Op(GraphOp.MulMatId, [w[0], b, input[1]]);
                if (Both != null) act = g.Op(_gate == Gate.FusedGeglu ? GraphOp.Geglu : GraphOp.Swiglu, first);
                else
                {
                    int second = g.Op(GraphOp.MulMatId, [w[1], b, input[1]]);
                    if (_gate == Gate.ClampedSwiglu)
                    {
                        second = g.Op(GraphOp.Clamp, [second], default, [-Limit, Limit]);
                        first = g.Op(GraphOp.Clamp, [first], default, [float.NegativeInfinity, Limit]);
                    }
                    act = g.Op(_gate == Gate.Geglu ? GraphOp.GegluSplit : GraphOp.SwigluSplit, first, second);
                }
                int down = g.Op(GraphOp.MulMatId, [w[^1], act, input[1]]);
                g.BeginFused(GraphFusion.MoeWeightedReduce, [down, input[2]]);
                int weighted = g.Op(GraphOp.Mul, down, input[2]);
                var slices = new int[routes];
                for (int r = 0; r < routes; r++)
                {
                    slices[r] = g.Op(GraphOp.View, [weighted], [2, _h, rows, 1, 1, 4L * _h * routes, 0, 0, 4L * _h * r]);
                    if (routes > 1) g.Effect(slices[r]);
                }
                int sum = slices[0];
                for (int r = 1; r < routes; r++) sum = g.Op(GraphOp.Add, sum, slices[r]);
                if (routes > 1) g.Effect(sum);
                sum = g.Op(GraphOp.Cont, sum);
                g.EndFused([sum]);
                return [(sum, (long)_h * rows)];
            })[0];
        }

        /// <summary>The root mean square error of the results of rows <paramref name="which"/> over that of the F64 sums: of the values
        /// themselves, or (<paramref name="halves"/>) of what the kernels round them to, the rows, weights and gated products as halves.</summary>
        public double[] Errors(bool halves, float[] x, int[] ids, float[] weights, int routes, int[] which, params float[][] results)
        {
            double Weight(double w) => halves ? (double)(Half)(float)w : w;
            double[] Values(double[] v) => halves ? AsHalves(v) : v;
            double[][] wg = Gates.All, wu = Ups.All, wd = Downs.All;
            var error = new double[results.Length];
            double mass = 0;
            Parallel.ForEach(which, t =>
            {
                var y = new double[_h];
                double[] row = Values(x.AsSpan(t * _h, _h).ToArray().Select(v => (double)v).ToArray());
                for (int r = 0; r < routes; r++)
                {
                    int e = ids[t * routes + r];
                    var inner = new double[_f];
                    for (int n = 0; n < _f; n++)
                    {
                        double g = 0, u = 0;
                        double[] rg = wg[e * _f + n], ru = wu[e * _f + n];
                        for (int i = 0; i < _h; i++) { g += Weight(rg[i]) * row[i]; u += Weight(ru[i]) * row[i]; }
                        if (_gate == Gate.ClampedSwiglu) { g = Math.Min(g, Limit); u = Math.Clamp(u, -Limit, Limit); }
                        inner[n] = u * (_gate is Gate.Geglu or Gate.FusedGeglu
                            ? 0.5 * g * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * g * (1 + 0.044715 * g * g))) : g / (1 + Math.Exp(-g)));
                    }
                    inner = Values(inner);
                    for (int n = 0; n < _h; n++)
                    {
                        double v = 0;
                        double[] rd = wd[e * _h + n];
                        for (int i = 0; i < _f; i++) v += Weight(rd[i]) * inner[i];
                        y[n] += v * weights[t * routes + r];
                    }
                }
                lock (error)
                {
                    for (int n = 0; n < _h; n++)
                    {
                        mass += y[n] * y[n];
                        for (int k = 0; k < results.Length; k++) error[k] += Math.Pow(results[k][t * _h + n] - y[n], 2);
                    }
                }
            });
            return error.Select(e => double.IsFinite(e) ? Math.Sqrt(e / mass) : double.PositiveInfinity).ToArray();
        }
    }

    /// <summary>Values as the kernels hold them: halves, divided by a power of two before where the largest is out of a half's comfortable
    /// range (tsg_pe_shift).</summary>
    private static double[] AsHalves(double[] v)
    {
        double most = v.Max(Math.Abs), down = most is > 0 and (< 0.0625 or > 32768) ? Math.ScaleB(1, 14 - Math.ILogB(most)) : 1;
        return v.Select(e => (double)(Half)(float)(e * down) / down).ToArray();
    }

    private static (int[] Ids, float[] Weights) Routes(int seed, int rows, int routes, Func<int, int, Random, int> pick)
    {
        var rng = new Random(seed);
        var ids = new int[rows * routes];
        for (int t = 0; t < rows; t++) for (int r = 0; r < routes; r++) ids[t * routes + r] = pick(t, r, rng);
        return (ids, Enumerable.Range(0, ids.Length).Select(_ => (float)rng.NextDouble()).ToArray());
    }

    /// <summary>Every format and activation over routes that fill tiles and that do not. The results are ggml-metal's bits, but for
    /// Q4_K weights: ggml-metal's decoding of them rounds a scale to a half that loses bits, and these are the closer sums.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void RoutedExpertsAreGgmlMetalsBits()
    {
        if (!KernelsRun()) return;
        foreach ((Gate gate, int gu, int d, int h, int f) in new[]
        {
            (Gate.Swiglu, Q5, Q6, 512, 256), (Gate.Swiglu, Q6, Q8, 512, 352), (Gate.Swiglu, Q8, Q5, 320, 512), (Gate.Swiglu, Q40, Q40, 64, 96),
            (Gate.FusedGeglu, Q40, Q40, 704, 352), (Gate.FusedSwiglu, Q8, Q8, 192, 96), (Gate.Geglu, Q6, Q5, 256, 256), (Gate.ClampedSwiglu, Q5, Q5, 256, 256),
            (Gate.Swiglu, Q4, Q5, 512, 256), (Gate.Swiglu, Q5, Q4, 256, 512), (Gate.ClampedSwiglu, Q4, Q4, 256, 256),
            // Weight rows of 1,024 inputs, which tiles read a line at a time first where an expert has 32 entries or fewer on average.
            (Gate.Swiglu, Q5, Q6, 1024, 256), (Gate.Swiglu, Q6, Q5, 1024, 256), (Gate.Swiglu, Q8, Q40, 1024, 96), (Gate.Swiglu, Q40, Q8, 1024, 96),
            (Gate.Swiglu, Q8, Q5, 128, 1024), (Gate.Swiglu, Q40, Q6, 128, 1024),
        })
            foreach ((string name, int experts, int routes, int rows, Func<int, int, Random, int> pick) in new (string, int, int, int, Func<int, int, Random, int>)[]
            {
                ("random", 24, 8, 150, (t, r, rng) => (t * 7 + r * 3 + rng.Next(3)) % 24),
                ("one expert", 24, 1, 300, (_, _, _) => 23),
                ("each its own", 130, 1, 130, (t, _, _) => t),
                ("four, uneven", 13, 4, 97, (t, r, _) => r == 0 ? 0 : t % 4 + 1 + 4 * (r - 1)),
                ("two, uneven", 9, 2, 65, (t, r, _) => r == 0 ? 0 : t % 8 + 1),
                ("more than a block of entries", 33, 5, 420, (t, r, _) => (t + r * 6) % 33),
            })
            {
                var layer = new Layer(gate, gu, d, h, f, experts);
                (int[] ids, float[] weights) = Routes(rows, rows, routes, pick);
                float[] x = Rows(rows, h, rows, 2);
                long before = GgmlMetalPromptExperts.Layers;
                float[] own = layer.Run(true, x, ids, weights, routes);
                Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
                float[] ggml = layer.Run(false, x, ids, weights, routes);
                Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
                string what = $"{gate} formats {gu}, {d} [{h}, {f}], {name}";
                if (gu != Q4 && d != Q4)
                {
                    Assert.True(Same(own, ggml), $"{what}: {own.Zip(ggml).Count(p => p.First != p.Second)} of {own.Length} values differ");
                    continue;
                }
                double[] error = layer.Errors(false, x, ids, weights, routes, Enumerable.Range(0, Math.Min(rows, 40)).ToArray(), own, ggml);
                output.WriteLine($"{what}: {error[0]:E2} of the result (ggml-metal {error[1]:E2})");
                Assert.True(error[0] <= error[1] * 1.02 && error[0] < 1.5e-3, $"{what}: {error[0]:E2} against {error[1]:E2}");
            }
    }

    /// <summary>A row's result is the same bits whatever rows stand beside it and wherever it stands: a chunk's cut does not show.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ARowsResultDoesNotDependOnTheRowsBesideIt()
    {
        if (!KernelsRun()) return;
        const int h = 512, rows = 300, routes = 8;
        foreach (int format in new[] { Q8, Q40, Q4, Q5, Q6 })
        {
            var layer = new Layer(Gate.Swiglu, format, format, h, 256, 24);
            (int[] ids, float[] weights) = Routes(3, rows, routes, (t, r, rng) => (t * 5 + r * 3 + rng.Next(3)) % 24);
            float[] x = Rows(5, h, rows, 2), whole = layer.Run(true, x, ids, weights, routes);
            foreach ((int first, int count) in new[] { (0, 64), (37, 90), (111, 189), (200, 17), (61, 24), (7, 31) })
                Assert.True(Same(whole.AsSpan(first * h, count * h), layer.Run(true, x.AsSpan(first * h, count * h).ToArray(),
                    ids.AsSpan(first * routes, count * routes).ToArray(), weights.AsSpan(first * routes, count * routes).ToArray(), routes)),
                    $"format {format}, rows {first}..{first + count}");
        }
    }

    /// <summary>Rows whose values, or whose products between an expert's matrices, lie outside a half's range keep their precision.
    /// ggml-metal's expert products read both as halves, so that the same rows come out infinite, not a number or zero. The rows beside
    /// them keep their bits, and one that holds an infinity gives no finite result.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void RowsOutsideAHalfsRangeKeepTheirPrecision()
    {
        if (!KernelsRun()) return;
        const int h = 512, rows = 100, routes = 8;
        (int[] ids, float[] weights) = Routes(3, rows, routes, (t, r, rng) => (t * 5 + r * 3 + rng.Next(3)) % 24);
        float[] plain = Rows(9, h, rows, 2);
        // Values of about 1e-6 to 1e-1 (their products about the square of that), products of about 1e5 and 1e6, values of about 1e5 and 1e6
        // (their products 1e10 and more).
        (int Row, float Factor)[] rare = [(3, 5e-7f), (18, 5e-6f), (29, 5e-5f), (40, 5e-3f), (52, 5e-2f), (41, 120), (63, 400), (77, 5e4f), (99, 5e5f)];
        float[] x = (float[])plain.Clone();
        foreach ((int t, float factor) in rare) for (int i = 0; i < h; i++) x[t * h + i] *= factor;
        var far = new List<string>();
        foreach (int format in new[] { Q8, Q40, Q4, Q5, Q6 })
            foreach (Gate gate in new[] { Gate.Swiglu, Gate.Geglu, Gate.ClampedSwiglu })
            {
                var layer = new Layer(gate, format, format, h, 256, 24);
                float[] own = layer.Run(true, x, ids, weights, routes), ggml = layer.Run(false, x, ids, weights, routes),
                    before = layer.Run(true, plain, ids, weights, routes);
                for (int t = 0; t < rows; t++)
                    if (!rare.Any(r => r.Row == t)) Assert.True(Same(own.AsSpan(t * h, h), before.AsSpan(t * h, h)), $"{gate}, format {format}, row {t}");
                foreach ((int t, float factor) in rare)
                {
                    double[] error = layer.Errors(false, x, ids, weights, routes, [t], own, ggml);
                    double rounded = layer.Errors(true, x, ids, weights, routes, [t], own)[0];
                    string what = $"{gate}, format {format}, a row times {factor:E0}: {rounded:E2} from the exact sums of its halves, " +
                        $"{error[0]:E2} from those of its values (ggml-metal {error[1]:E2})";
                    output.WriteLine(what);
                    // From the sums of its halves a result differs by the F32 additions and the gated products they round to another half
                    // (measured on an M5 Pro: 7e-5 at most). Past a clamp's limits a gate or up product near zero counts for more: the
                    // additions' error is of the size of the sums, not of the limit (1.4e-4), and halves of the values may give such a sum
                    // the other sign, a step of the whole limit (8.4e-2 from the values' own sums, with exact additions too): no bound
                    // holds for that distance there.
                    bool clamped = gate == Gate.ClampedSwiglu && factor > 1;
                    if (!(rounded < (clamped ? 5e-3 : 2e-4)) || !clamped && !(error[0] < 1.5e-3)) far.Add(what);
                }
            }
        Assert.Empty(far);

        var last = new Layer(Gate.Swiglu, Q8, Q8, h, 256, 24);
        x = (float[])plain.Clone();
        x[7 * h] = float.PositiveInfinity;
        float[] y = last.Run(true, x, ids, weights, routes), all = last.Run(true, plain, ids, weights, routes);
        Assert.DoesNotContain(y.AsSpan(7 * h, h).ToArray(), float.IsFinite);
        for (int t = 0; t < rows; t++) if (t != 7) Assert.True(Same(y.AsSpan(t * h, h), all.AsSpan(t * h, h)), $"row {t} beside an infinity");
    }

    /// <summary>A model's expert layers reach the kernels through the shared layer's sum of the routes
    /// (StandardDecoderModel.EmitExpertSum), here Gemma 4's: every one of a prompt step, with the logits of ggml-metal's products, and
    /// none of a decode step.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void AGemma4PromptStepRunsItsExpertLayersOnThem()
    {
        if (!KernelsRun()) return;
        string path = Path.Combine(Path.GetTempPath(), $"ts-prompt-experts-{Guid.NewGuid():N}.gguf");
        int[] prompt = Enumerable.Range(0, 48).Select(i => 3 + i * 7 % 200).ToArray();
        (float[] Logits, long Layers) Run(bool own)
        {
            GgmlMetalPromptExperts.Enable(own);
            try
            {
                using ModelBase model = ModelBase.Create(path, BackendType.GgmlMetal);
                long before = GgmlMetalPromptExperts.Layers;
                float[] logits = (float[])model.ForwardRefill(prompt).Clone();
                long layers = GgmlMetalPromptExperts.Layers - before;
                model.Forward([5]);
                Assert.Equal(before + layers, GgmlMetalPromptExperts.Layers);
                return (logits, layers);
            }
            finally { GgmlMetalPromptExperts.Enable(true); }
        }
        try
        {
            var file = new Gemma4MoeSyntheticModelBuilder { SlidingWindow = 128 };
            file.Write(path);
            (float[] own, long taken) = Run(true);
            (float[] ggml, long none) = Run(false);
            Assert.Equal(file.Pattern.Length, taken);
            Assert.Equal(0, none);
            Assert.True(Same(own, ggml), $"{own.Zip(ggml).Count(p => p.First != p.Second)} of {own.Length} logits differ");
        }
        finally { File.Delete(path); }
    }

    /// <summary>A decode or verification step keeps ggml-metal's kernels, and so do a layer of three routes a row, whose products the
    /// graph builder flattens (ggml-metal has no sort for three), and one so narrow that ggml-metal multiplies row by row.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherStepsKeepGgmlsKernels()
    {
        if (!KernelsRun()) return;
        const int h = 256;
        long before = GgmlMetalPromptExperts.Layers;
        foreach ((int f, int rows, int routes) in new[] { (256, 1, 8), (256, 16, 8), (256, 100, 3), (32, 100, 8) })
        {
            var layer = new Layer(Gate.Swiglu, Q8, Q8, h, f, 24);
            (int[] ids, float[] weights) = Routes(3, rows, routes, (t, r, _) => (t * 5 + r * 3) % 24);
            float[] x = Rows(5, h, rows, 2);
            Assert.True(Same(layer.Run(true, x, ids, weights, routes), layer.Run(false, x, ids, weights, routes)), $"{rows} rows of {routes} routes, {f} inner values");
        }
        Assert.Equal(before, GgmlMetalPromptExperts.Layers);
    }
}
