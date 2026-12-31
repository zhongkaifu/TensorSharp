// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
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
/// A prompt step's experts on TensorSharp's Metal kernels (tsg_metal_prompt_experts.h) against ggml-metal's own ops in the same
/// program (the gate, up and down products of the experts a row picks, the activation, the route weights and the routes' sum, a dense
/// shared expert under its gate) and against the sums written out in F64: every weight format, activations, odd row counts and expert
/// patterns.
/// </summary>
[Collection(nameof(MetalPromptExpertTests))]
public sealed class MetalPromptExpertTests(ITestOutputHelper output)
{
    private const int Q8 = 8, Q40 = 2, Q4 = 12, Q5 = 13, Q6 = 14, Q2 = 10, Q3 = 11, IQ2XXS = 16, IQ2XS = 17, IQ3XXS = 18, IQ1S = 19, IQ3S = 21, IQ2S = 22, IQ4XS = 23, MXFP4 = 39;   // ggml_type
    private static readonly int[] Formats = [Q8, Q40, Q4, Q5, Q6, Q2, Q3, IQ2XXS, IQ2XS, IQ3XXS, IQ1S, IQ3S, IQ2S, MXFP4];

    static MetalPromptExpertTests()
    {
        // The backend keeps buffers between graphs: freed before Metal's device singleton is.
        AppDomain.CurrentDomain.ProcessExit += static (_, _) => GgmlBasicOps.Shutdown();
    }

    /// <summary>What stands between the gate and up products and the down product.</summary>
    public enum Gate { Swiglu, ClampedSwiglu, Geglu, FusedSwiglu, FusedGeglu, ClampedSquaredRelu }
    private const float Limit = 1.5f;   // a clamped SwiGLU's
    private const float Bound = 4;      // a clamped squared ReLU's, of experts with one projection: relu(Bound tanh(u / Bound))^2

    /// <summary>Weight rows of random valid blocks and the values the blocks hold.</summary>
    internal sealed class Blocks
    {
        public readonly int Format, Values, Rows;
        public readonly byte[] Raw;
        public long[] Shape;

        public Blocks(int seed, int format, int values, int rows, double scale = 1)
        {
            (Format, Values, Rows, Shape) = (format, values, rows, [values, rows]);
            int unit = format is Q8 or Q40 or MXFP4 ? 32 : 256, bytes = format switch
            {
                Q8 => 34, Q40 => 18, Q4 => 144, Q5 => 176, Q2 => 84, Q3 or IQ3S => 110, IQ2XXS => 66, IQ2XS => 74, IQ2S => 82, IQ3XXS => 98, IQ1S => 50, IQ4XS => 136, MXFP4 => 17, _ => 210,
            };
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
                else if (format == Q2) { Put(b + 80, wide / 45 * u); Put(b + 82, wide / 30 * u); }
                else if (format == Q3) Put(b + 108, wide / 128 * u);
                else if (format is IQ2XXS or IQ2XS or IQ2S) Put(b, wide / 166 * u);
                else if (format == IQ3XXS) Put(b, wide / 480 * u);
                else if (format == IQ3S) Put(b, wide / 465 * u);
                else if (format == IQ1S) Put(b, wide / 17 * u);
                else if (format == IQ4XS) Put(b, wide / 4064 * u);
                else if (format == MXFP4) Raw[b] = (byte)(127 + Math.ILogB(wide / 6) + rng.Next(3));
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
            if (Format is not (Q8 or Q40 or Q4 or Q5 or Q6))
            {
                var row = new float[Values];
                NativeDequant.DequantizeToFloat32(Format, Raw, (int)((long)n * Raw.Length / Rows), row, 0, Values);
                return Array.ConvertAll(row, v => (double)v);
            }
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

        private readonly ConcurrentDictionary<int, double[]> _rows = new();
        public double[] At(int n) => _rows.GetOrAdd(n, Row);
    }

    internal static float[] Rows(int seed, int values, int rows, double scale = 1)
    {
        var rng = new Random(seed);
        var x = new float[values * rows];
        for (int i = 0; i < x.Length; i++)
            x[i] = (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        return x;
    }

    /// <summary>One run of a program over weight leaves and inputs; <paramref name="own"/> false: ggml-metal's kernels, for its dense
    /// products too. <paramref name="rounds"/>: a program whose prompts are in INT8.</summary>
    private static float[][] Run(bool own, IReadOnlyList<(int Format, long[] Shape, Array Values)> weights, IReadOnlyList<(Array Values, long[] Shape)> inputs,
        Func<GraphProgramBuilder, int[], int[], (int Node, long Floats)[]> emit, bool rounds = false)
    {
        using var dense = new MetalStepParts(own ? GgmlMetalStepKernels.Dense | GgmlMetalStepKernels.Experts | (rounds ? GgmlMetalStepKernels.PromptInt8 : 0) : 0);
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
            if (rounds) g.MarkPromptInt8Activations();
            int[] x = inputs.Select(i => g.Leaf(GraphLeafRole.Input, i.Values is int[] ? GraphFormat.I32 : GraphFormat.F32, i.Shape, IntPtr.Zero, 4L * i.Values.Length)).ToArray();
            int[] w = weights.Select(m =>
            {
                IntPtr data = Pin(m.Values);
                bound.Add(data);
                return g.Leaf(GraphLeafRole.Weight, m.Format, m.Shape, data, Buffer.ByteLength(m.Values));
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

    private static bool Same(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        => MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));

    /// <summary>A layer of <paramref name="experts"/> experts [h -> f -> h], one that all rows share beside them ([h -> shared -> h],
    /// Q8_0), and the program of one step over it.</summary>
    internal sealed class Layer
    {
        private readonly Gate _gate;
        private readonly int _h, _f, _experts, _shared;
        public readonly Blocks Gates, Ups, Downs, Both, SharedGate, SharedUp, SharedDown;
        public readonly float[] Share;   // the row whose product with x opens the shared expert's gate

        public Layer(Gate gate, int gateFormat, int downFormat, int h, int f, int experts, int shared = 0, double scale = 1)
        {
            (_gate, _h, _f, _experts, _shared) = (gate, h, f, experts, shared);
            if (shared > 0)
            {
                (SharedGate, SharedUp, SharedDown) = (new Blocks(15, Q8, h, shared, 4 * scale), new Blocks(16, Q8, h, shared, 4 * scale), new Blocks(17, Q8, shared, h, scale));
                Share = Rows(18, h, 1, 1 / Math.Sqrt(h));
            }
            Gates = new Blocks(11, gateFormat, h, f * experts, 4 * scale) { Shape = [h, f, experts] };
            Ups = new Blocks(12, gateFormat, h, f * experts, 4 * scale) { Shape = [h, f, experts] };
            Downs = new Blocks(13, downFormat, f, h * experts, scale) { Shape = [f, h, experts] };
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
        /// before their sum: ggml-metal fuses the two; then GraphFusion.SharedExpertGate).</summary>
        public float[] Run(bool own, float[] x, int[] ids, float[] weights, int routes, bool rounds = false)
            => Run(own, x, ids, weights, routes, rounds, [], (g, sum, _) => [(sum, (long)x.Length)])[0];

        /// <summary>The same with what <paramref name="after"/> makes of the output and the weights <paramref name="more"/>.</summary>
        public float[][] Run(bool own, float[] x, int[] ids, float[] weights, int routes, bool rounds, (int Format, long[] Shape, Array Values)[] more,
            Func<GraphProgramBuilder, int, int[], (int Node, long Floats)[]> after)
        {
            int rows = ids.Length / routes;
            Blocks[] stacks = Both != null ? [Both, Downs] : _gate == Gate.ClampedSquaredRelu ? [Ups, Downs] : [Gates, Ups, Downs], all = _shared > 0 ? [.. stacks, SharedGate, SharedUp, SharedDown] : stacks;
            List<(int, long[], Array)> leaves = all.Select(b => (b.Format, b.Shape, (Array)b.Raw)).ToList();
            if (_shared > 0) leaves.Add((GraphFormat.F32, [_h, 1], Share));
            leaves.AddRange(more);
            const int rest = 3;   // a router's picks are the first of a longer line of a sort
            int[] line = Enumerable.Range(0, (routes + rest) * rows).Select(i => i % (routes + rest) is int r && r < routes ? ids[i / (routes + rest) * routes + r] : (i * 7 + 1) % _experts).ToArray();
            return MetalPromptExpertTests.Run(own, leaves, [(x, [_h, rows]), (line, [routes + rest, rows]), (weights, [1, routes, rows])], (g, leaf, input) =>
            {
                int picks = g.Op(GraphOp.View, [input[1]], [2, routes, rows, 1, 1, 4L * (routes + rest), 0, 0, 0]);
                int[] w = leaf[..stacks.Length], s = leaf[stacks.Length..];
                int shared = _shared == 0 ? -1
                    : g.Op(GraphOp.MulMat, s[2], g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMat, s[0], input[0]), g.Op(GraphOp.MulMat, s[1], input[0])));
                int b = g.Op(GraphOp.Reshape, [input[0]], [_h, 1, rows]), act;
                int first = g.Op(GraphOp.MulMatId, [w[0], b, picks]);
                if (Both != null) act = g.Op(_gate == Gate.FusedGeglu ? GraphOp.Geglu : GraphOp.Swiglu, first);
                else if (_gate == Gate.ClampedSquaredRelu)
                {
                    act = g.Op(GraphOp.Tanh, g.Op(GraphOp.Scale, [first], default, [1 / Bound]));
                    act = g.Op(GraphOp.Sqr, g.Op(GraphOp.Relu, g.Op(GraphOp.Scale, [act], default, [Bound])));
                }
                else
                {
                    int second = g.Op(GraphOp.MulMatId, [w[1], b, picks]);
                    if (_gate == Gate.ClampedSwiglu)
                    {
                        second = g.Op(GraphOp.Clamp, [second], default, [-Limit, Limit]);
                        first = g.Op(GraphOp.Clamp, [first], default, [float.NegativeInfinity, Limit]);
                    }
                    act = g.Op(_gate == Gate.Geglu ? GraphOp.GegluSplit : GraphOp.SwigluSplit, first, second);
                }
                int down = g.Op(GraphOp.MulMatId, [w[^1], act, picks]);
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
                if (shared >= 0)
                {
                    int routed = sum;
                    g.BeginFused(GraphFusion.SharedExpertGate, [routed, shared, input[0], s[3]]);
                    sum = g.Op(GraphOp.Add, routed, g.Op(GraphOp.Mul, shared, g.Op(GraphOp.Sigmoid, g.Op(GraphOp.MulMat, s[3], input[0]))));
                    g.EndFused([sum]);
                }
                return after(g, sum, leaf[^more.Length..]);
            }, rounds);
        }

        /// <summary>The root mean square error of the results of rows <paramref name="which"/> over that of the F64 sums: of the values
        /// themselves, or (<paramref name="halves"/>) of what the kernels round them to, the rows, weights, gated products and routes'
        /// products as halves.</summary>
        public double[] Errors(bool halves, float[] x, int[] ids, float[] weights, int routes, int[] which, params float[][] results)
            => Errors(halves, halves ? v => AsHalves(v) : v => v, x, ids, weights, routes, which, results);

        /// <summary>The same against the sums over rows, and activations, that <paramref name="Values"/> rounds.</summary>
        public double[] Errors(bool halves, Func<double[], double[]> Values, float[] x, int[] ids, float[] weights, int routes, int[] which, params float[][] results)
        {
            double Weight(double w) => halves ? (double)(Half)(float)w : w;
            // Expert e of f inner values of these stacks, over a row.
            double[] Through(Blocks gate, Blocks up, Blocks down, int e, int f, Gate kind, double[] row)
            {
                var inner = new double[f];
                for (int n = 0; n < f; n++)
                {
                    double g = 0, u = 0;
                    double[] rg = gate.At(e * f + n), ru = up.At(e * f + n);
                    for (int i = 0; i < _h; i++) { g += Weight(rg[i]) * row[i]; u += Weight(ru[i]) * row[i]; }
                    if (kind == Gate.ClampedSwiglu) { g = Math.Min(g, Limit); u = Math.Clamp(u, -Limit, Limit); }
                    inner[n] = kind == Gate.ClampedSquaredRelu ? Math.Pow(Math.Max(Bound * Math.Tanh(u / Bound), 0), 2) : u * (kind is Gate.Geglu or Gate.FusedGeglu
                        ? 0.5 * g * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * g * (1 + 0.044715 * g * g))) : g / (1 + Math.Exp(-g)));
                }
                inner = Values(inner);
                var products = new double[_h];
                for (int n = 0; n < _h; n++)
                {
                    double[] rd = down.At(e * _h + n);
                    for (int i = 0; i < f; i++) products[n] += Weight(rd[i]) * inner[i];
                }
                return products;
            }
            var error = new double[results.Length];
            double mass = 0;
            Parallel.ForEach(which, t =>
            {
                var y = new double[_h];
                double[] row = Values(x.AsSpan(t * _h, _h).ToArray().Select(v => (double)v).ToArray());
                for (int r = 0; r < routes; r++)
                {
                    double[] v = Through(Gates, Ups, Downs, ids[t * routes + r], _f, _gate, row);
                    if (halves) v = v.Chunk(32).SelectMany(c => AsHalves(c, Math.ScaleB(1, -10))).ToArray();
                    for (int n = 0; n < _h; n++) y[n] += v[n] * weights[t * routes + r];
                }
                if (_shared > 0)
                {
                    double z = 0;
                    for (int i = 0; i < _h; i++) z += Share[i] * row[i];
                    double[] v = Through(SharedGate, SharedUp, SharedDown, 0, _shared, Gate.Swiglu, row);
                    for (int n = 0; n < _h; n++) y[n] += v[n] / (1 + Math.Exp(-z));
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
    /// range (tsg_pe_shift; from <paramref name="least"/> on).</summary>
    private static double[] AsHalves(double[] v, double least = 0.0625)
    {
        double most = v.Max(Math.Abs), down = most > 0 && (most < least || most > 32768) ? Math.ScaleB(1, 14 - Math.ILogB(most)) : 1;
        return v.Select(e => (double)(Half)(float)(e * down) / down).ToArray();
    }

    internal static (int[] Ids, float[] Weights) Routes(int seed, int rows, int routes, Func<int, int, Random, int> pick)
    {
        var rng = new Random(seed);
        var ids = new int[rows * routes];
        for (int t = 0; t < rows; t++) for (int r = 0; r < routes; r++) ids[t * routes + r] = pick(t, r, rng);
        return (ids, Enumerable.Range(0, ids.Length).Select(_ => (float)rng.NextDouble()).ToArray());
    }

    /// <summary>Every format and activation over routes that fill tiles and that do not, alone and with a shared expert. The results are as
    /// near to the exact sums as ggml-metal's, but for the routes' products that lie in memory as halves here (2e-4 of a value), and
    /// nearer with Q4_K weights: ggml-metal's decoding of them rounds a scale to a half that loses bits.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void ExpertsAreAsExactAsGgmlMetals()
    {
        var far = new List<string>();
        foreach ((Gate gate, int gu, int d, int h, int f) in new[]
        {
            (Gate.Swiglu, Q5, Q6, 512, 256), (Gate.Swiglu, Q6, Q8, 512, 352), (Gate.Swiglu, Q8, Q5, 320, 512), (Gate.Swiglu, Q40, Q40, 64, 96),
            (Gate.FusedGeglu, Q40, Q40, 704, 352), (Gate.FusedSwiglu, Q8, Q8, 192, 96), (Gate.Geglu, Q6, Q5, 256, 256), (Gate.ClampedSwiglu, Q5, Q5, 256, 256),
            (Gate.Swiglu, Q4, Q5, 512, 256), (Gate.Swiglu, Q5, Q4, 256, 512), (Gate.ClampedSwiglu, Q4, Q4, 256, 256),
            // Weight rows of 1,024 inputs, which tiles read a line at a time first where an expert has 32 entries or fewer on average.
            (Gate.Swiglu, Q5, Q6, 1024, 256), (Gate.Swiglu, Q6, Q5, 1024, 256), (Gate.Swiglu, Q8, Q40, 1024, 96), (Gate.Swiglu, Q40, Q8, 1024, 96),
            (Gate.Swiglu, Q8, Q5, 128, 1024), (Gate.Swiglu, Q40, Q6, 128, 1024),
            (Gate.Swiglu, IQ2XXS, IQ1S, 512, 256), (Gate.Swiglu, IQ2XS, IQ2S, 256, 256), (Gate.Swiglu, IQ3XXS, IQ3S, 512, 256), (Gate.Geglu, IQ1S, IQ2XXS, 256, 256),
            (Gate.Swiglu, Q2, Q3, 512, 256), (Gate.ClampedSwiglu, Q3, Q2, 256, 512), (Gate.Swiglu, MXFP4, MXFP4, 320, 352), (Gate.FusedSwiglu, IQ3S, IQ3XXS, 256, 256),
            // Mistral 5's: one projection, 768 -> 4,096 -> 768.
            (Gate.ClampedSquaredRelu, IQ2XXS, IQ1S, 768, 1024), (Gate.ClampedSquaredRelu, IQ2XS, IQ2S, 768, 256), (Gate.ClampedSquaredRelu, MXFP4, MXFP4, 192, 320),
            (Gate.ClampedSquaredRelu, IQ3XXS, Q2, 1024, 256), (Gate.ClampedSquaredRelu, Q3, IQ3S, 512, 512), (Gate.ClampedSquaredRelu, IQ2S, IQ2XS, 256, 256),
            (Gate.ClampedSquaredRelu, Q8, Q4, 256, 256),
        })
            foreach ((string name, int experts, int routes, int rows, int beside, Func<int, int, Random, int> pick) in new (string, int, int, int, int, Func<int, int, Random, int>)[]
            {
                ("random", 24, 8, 150, 0, (t, r, rng) => (t * 7 + r * 3 + rng.Next(3)) % 24),
                ("random and a shared one", 24, 8, 150, 512, (t, r, rng) => (t * 7 + r * 3 + rng.Next(3)) % 24),
                ("one expert", 24, 1, 300, 0, (_, _, _) => 23),
                ("each its own", 130, 1, 130, 160, (t, _, _) => t),
                ("four, uneven", 13, 4, 97, 0, (t, r, _) => r == 0 ? 0 : t % 4 + 1 + 4 * (r - 1)),
                ("two, uneven", 9, 2, 65, 128, (t, r, _) => r == 0 ? 0 : t % 8 + 1),
                ("more than a block of entries", 33, 5, 420, 256, (t, r, _) => (t + r * 6) % 33),
            })
            {
                int shared = h < 128 ? 0 : beside;   // the dense kernels take matrices of 128 inputs or more
                var layer = new Layer(gate, gu, d, h, f, experts, shared);
                (int[] ids, float[] weights) = Routes(rows, rows, routes, pick);
                float[] x = Rows(rows, h, rows, 2);
                long before = GgmlMetalPromptExperts.Layers, nodes = GgmlMetalStepKernels.Nodes;
                float[] own = layer.Run(true, x, ids, weights, routes);
                Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
                Assert.Equal(nodes + (shared > 0 ? 1 : 0), GgmlMetalStepKernels.Nodes);   // the rows as halves; the shared expert has no node of its own
                float[] ggml = layer.Run(false, x, ids, weights, routes);
                Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
                double[] error = layer.Errors(false, x, ids, weights, routes, Enumerable.Range(0, 24).Select(i => i * (rows - 1) / 23).ToArray(), own, ggml);
                string what = $"{gate} formats {gu}, {d} [{h}, {f}], {name}, {shared} shared: {error[0]:E2} of the result (ggml-metal {error[1]:E2})";
                output.WriteLine(what);
                if (!(error[0] <= 1.02 * Math.Sqrt(error[1] * error[1] + 2.5e-4 * 2.5e-4) && error[0] < 1.5e-3)) far.Add(what);
            }
        Assert.Empty(far);
    }

    /// <summary>A row's result is the same bits whatever rows stand beside it and wherever it stands: a chunk's cut does not show. With a
    /// shared expert nearly so: its sums over a row's inputs come in more or fewer parts by the number of rows.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void ARowsResultDoesNotDependOnTheRowsBesideIt()
    {
        const int h = 512, rows = 300, routes = 8;
        foreach (int format in Formats)
        foreach (int shared in new[] { 0, 128 })
        {
            var layer = new Layer(format is IQ2XXS or MXFP4 ? Gate.ClampedSquaredRelu : Gate.Swiglu, format, format, h, 256, 24, shared);
            (int[] ids, float[] weights) = Routes(3, rows, routes, (t, r, rng) => (t * 5 + r * 3 + rng.Next(3)) % 24);
            float[] x = Rows(5, h, rows, 2), whole = layer.Run(true, x, ids, weights, routes);
            foreach ((int first, int count) in new[] { (0, 64), (37, 90), (111, 189), (200, 17), (61, 24), (7, 31) })
            {
                float[] part = layer.Run(true, x.AsSpan(first * h, count * h).ToArray(), ids.AsSpan(first * routes, count * routes).ToArray(),
                    weights.AsSpan(first * routes, count * routes).ToArray(), routes);
                float[] same = whole.AsSpan(first * h, count * h).ToArray();
                double most = same.Max(Math.Abs), apart = part.Zip(same).Max(p => Math.Abs((double)p.First - p.Second)) / most;
                Assert.True(shared > 0 ? apart < 1e-6 : Same(same, part), $"format {format}, {shared} shared, rows {first}..{first + count}: {apart:E1} apart");
            }
        }
    }

    /// <summary>Rows whose values, or whose products between an expert's matrices, lie outside a half's range keep their precision.
    /// ggml-metal's expert products read both as halves, so that the same rows come out infinite, not a number or zero. The rows beside
    /// them keep their bits, and one that holds an infinity gives no finite result.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void RowsOutsideAHalfsRangeKeepTheirPrecision()
    {
        const int h = 512, rows = 100, routes = 8;
        (int[] ids, float[] weights) = Routes(3, rows, routes, (t, r, rng) => (t * 5 + r * 3 + rng.Next(3)) % 24);
        float[] plain = Rows(9, h, rows, 2);
        // Values of about 1e-6 to 1e-1 (their products about the square of that), products of about 1e5 and 1e6, values of about 1e5 and 1e6
        // (their products 1e10 and more).
        (int Row, float Factor)[] rare = [(3, 5e-7f), (18, 5e-6f), (29, 5e-5f), (40, 5e-3f), (52, 5e-2f), (41, 120), (63, 400), (77, 5e4f), (99, 5e5f)];
        float[] x = (float[])plain.Clone();
        foreach ((int t, float factor) in rare) for (int i = 0; i < h; i++) x[t * h + i] *= factor;
        var far = new List<string>();
        foreach (int format in Formats)
            foreach ((Gate gate, int shared) in new[] { (Gate.Swiglu, 0), (Gate.Geglu, 0), (Gate.ClampedSwiglu, 0), (Gate.Swiglu, 128), (Gate.ClampedSquaredRelu, 0) })
            {
                var layer = new Layer(gate, format, format, h, 256, 24, shared);
                float[] own = layer.Run(true, x, ids, weights, routes), ggml = layer.Run(false, x, ids, weights, routes),
                    before = layer.Run(true, plain, ids, weights, routes);
                for (int t = 0; t < rows; t++)
                    if (!rare.Any(r => r.Row == t)) Assert.True(Same(own.AsSpan(t * h, h), before.AsSpan(t * h, h)), $"{gate}, format {format}, {shared} shared, row {t}");
                foreach ((int t, float factor) in rare)
                {
                    double[] error = layer.Errors(false, x, ids, weights, routes, [t], own, ggml);
                    double rounded = layer.Errors(true, x, ids, weights, routes, [t], own)[0];
                    string what = $"{gate}, format {format}, {shared} shared, a row times {factor:E0}: {rounded:E2} from the exact sums of its halves, " +
                        $"{error[0]:E2} from those of its values (ggml-metal {error[1]:E2})";
                    output.WriteLine(what);
                    // From the sums of its halves a result differs by the F32 additions and the gated products they round to another half
                    // (measured on an M5 Pro: 7e-5 at most). Past a clamp's limits a gate or up product near zero counts for more: the
                    // additions' error is of the size of the sums, not of the limit (1.4e-4), and halves of the values may give such a sum
                    // the other sign, a step of the whole limit (8.4e-2 from the values' own sums, with exact additions too): no bound
                    // holds for that distance there.
                    bool clamped = gate is Gate.ClampedSwiglu or Gate.ClampedSquaredRelu && factor > 1;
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

    /// <summary>Small weights make small products of rows that are not small. As halves these keep their precision too: about 2e-6 here,
    /// where a half counts in steps of 6e-8.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void SmallProductsKeepTheirPrecision()
    {
        const int h = 512, rows = 100, routes = 8;
        (int[] ids, float[] weights) = Routes(3, rows, routes, (t, r, rng) => (t * 5 + r * 3 + rng.Next(3)) % 24);
        float[] x = Rows(9, h, rows, 2);
        foreach (int format in Formats)
        {
            var layer = new Layer(Gate.Swiglu, format, format, h, 256, 24, scale: 0.02);
            float[] own = layer.Run(true, x, ids, weights, routes), ggml = layer.Run(false, x, ids, weights, routes);
            double[] error = layer.Errors(false, x, ids, weights, routes, [0, 31, 64, 99], own, ggml);
            output.WriteLine($"format {format}: {error[0]:E2} of the result (ggml-metal {error[1]:E2})");
            Assert.InRange(error[0], 0, 1.5e-3);
        }
    }

    /// <summary>A model's expert layers reach the kernels through the shared layer's sum of the routes
    /// (StandardDecoderModel.EmitExpertSum) and its shared expert's gate, here Gemma 4's and Qwen3.5's: every one of a prompt step, with
    /// the logits of ggml-metal's products to their precision, and none of a decode step.</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(false)]
    [InlineData(true)]
    public void APromptStepRunsItsExpertLayersOnThem(bool shared)
    {
        string path = Path.Combine(Path.GetTempPath(), $"ts-prompt-experts-{Guid.NewGuid():N}.gguf");
        int[] prompt = Enumerable.Range(0, 48).Select(i => 3 + i * 7 % 200).ToArray();
        (float[] Logits, long Layers, long Nodes) Run(bool own, int parts)
        {
            GgmlMetalPromptExperts.Enable(own);
            using var step = new MetalStepParts(parts);
            try
            {
                using ModelBase model = ModelBase.Create(path, BackendType.GgmlMetal);
                (long before, long nodes) = (GgmlMetalPromptExperts.Layers, GgmlMetalStepKernels.Nodes);
                float[] logits = (float[])model.ForwardRefill(prompt).Clone();
                long layers = GgmlMetalPromptExperts.Layers - before, taken = GgmlMetalStepKernels.Nodes - nodes;
                model.Forward([5]);
                Assert.Equal(before + layers, GgmlMetalPromptExperts.Layers);
                return (logits, layers, taken);
            }
            finally { GgmlMetalPromptExperts.Enable(true); }
        }
        try
        {
            int expected;
            if (shared)
            {
                var file = new Qwen35MoeSyntheticModelBuilder { Layers = 4, ExpertWeightType = SyntheticGguf.GgmlType.Q6_K };
                file.Write(path);
                expected = file.Layers;
            }
            else
            {
                var file = new Gemma4MoeSyntheticModelBuilder { SlidingWindow = 128 };
                file.Write(path);
                expected = file.Pattern.Length;
            }
            (float[] own, long taken, long nodes) = Run(true, GgmlMetalStepKernels.Dense);
            (float[] ggml, long none, long apart) = Run(false, GgmlMetalStepKernels.Dense);
            Assert.Equal(expected, taken);
            Assert.Equal(0, none);
            // A layer's shared expert is five nodes of its own elsewhere: gate, up, the rows between, down and its gate's product.
            Assert.Equal(shared ? 5 * expected : 0, apart - nodes);
            double all = Math.Sqrt(ggml.Sum(v => (double)v * v)), off = Math.Sqrt(own.Zip(ggml).Sum(p => Math.Pow((double)p.First - p.Second, 2))) / all;
            output.WriteLine($"{off:E2} of the logits from those of ggml-metal's products");
            // (Four expert layers of halves behind one another: from prompt to prompt this toy's logits are 6e-4 to 1.5e-3 apart.)
            Assert.InRange(off, 0, shared ? 3e-3 : 1e-3);
        }
        finally { File.Delete(path); }
    }

    /// <summary>A step of up to 64 rows over experts of one projection (tsg_metal_few_rows.h): each picked expert is read by the kernel for a
    /// lone row or in tiles of up to eight, and the result is the exact sums' to F32's precision, whatever the format, the widths, how many rows
    /// share an expert and how large a row's values are (activations under 1e-6 of a tile of several rows keep 2^-43, not F32's relative precision).</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void AStepOfAFewRowsIsExactToF32()
    {
        var far = new List<string>();
        foreach ((int up, int down, int h, int f) in new[]
        {
            (IQ2XXS, IQ1S, 768, 4096), (IQ2XS, IQ2S, 768, 512), (IQ3XXS, Q2, 512, 1024), (Q3, IQ3S, 1024, 768), (IQ2S, IQ2XS, 512, 512), (MXFP4, MXFP4, 768, 1024),
            (IQ1S, IQ2XXS, 2048, 512), (IQ3S, IQ3XXS, 512, 2048), (Q2, Q3, 768, 1024),
        })
        {
            const int experts = 40;
            var layer = new Layer(Gate.ClampedSquaredRelu, up, down, h, f, experts);
            foreach ((string name, int rows, int routes, Func<int, int, Random, int> pick) in new (string, int, int, Func<int, int, Random, int>)[]
            {
                ("a decode step", 1, 10, (_, r, _) => (7 + 3 * r) % experts),
                ("two rows of the same experts", 2, 10, (_, r, _) => 39 - 2 * r),
                ("three of their own", 3, 10, (t, r, _) => 10 * t + r),
                ("a verify step", 8, 10, (t, r, rng) => (t + r * 4 + rng.Next(3)) % experts),
                ("one expert for all", 16, 1, (_, _, _) => 5),
                ("sixteen rows", 16, 16, (t, r, rng) => r == 0 ? 0 : rng.Next(experts)),   // expert 0 has two full tiles, others an uneven last one
                ("the drafts of four sequences", 24, 10, (t, r, rng) => (t / 6 * 11 + r * 4 + rng.Next(4)) % experts),
                ("sixty-four rows", 64, 10, (t, r, rng) => (3 * t + r * 4 + rng.Next(4)) % experts),
            })
            {
                (int[] ids, float[] weights) = Routes(rows, rows, routes, pick);
                float[] x = Rows(rows, h, rows, 2);
                foreach ((int t, float factor) in new[] { (4, 1e-3f), (6, 1e-2f), (9, 40f) }) if (t < rows) for (int i = 0; i < h; i++) x[t * h + i] *= factor;
                long before = GgmlMetalPromptExperts.Layers;
                float[] own = layer.Run(true, x, ids, weights, routes);
                Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
                float[] ggml = layer.Run(false, x, ids, weights, routes);
                Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
                for (int t = 0; t < rows; t += rows > 16 ? 13 : rows > 8 ? 3 : 1)
                {
                    double[] error = layer.Errors(false, x, ids, weights, routes, [t], own, ggml);
                    string what = $"formats {up}, {down} [{h}, {f}], {name}, row {t}: {error[0]:E2} of the result (ggml-metal {error[1]:E2})";
                    if (t < 2) output.WriteLine(what);
                    if (!(error[0] < 3e-6)) far.Add(what);   // where the products' sums nearly cancel, their rounding counts for more
                }
            }
        }
        Assert.Empty(far);
    }

    /// <summary>The sums that only an RMS norm and a gain read, before a dense product of a few rows (Mistral 5's, whose experts read and write a narrower
    /// stream), come normed out of the experts' last pass; somebody else who reads the sums has them from a node of their own. Rows of no weight and of tiny
    /// sums keep the norm's epsilon. (The product of more than eight rows is not a few-row kernel's: it rounds the normed rows to halves.)</summary>
    [GgmlTheory(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    [InlineData(768, 1e-5f)]
    [InlineData(1536, 1e-3f)]      // (wider than a threadgroup has values)
    public void TheSumsOfAFewRowsExpertsComeNormed(int h, float eps)
    {
        const int f = 512, routes = 10, height = 2048, experts = 40;
        var layer = new Layer(Gate.ClampedSquaredRelu, IQ2XXS, IQ1S, h, f, experts);
        var matrix = new Blocks(31, Q5, h, height);
        float[] gain = Rows(32, h, 1);
        foreach (int rows in new[] { 2, 3, 8, 20 })
        {
            int few = rows <= 8 ? 1 : 0;   // of the matrix's products, on the few-row kernels
            (int[] ids, float[] weights) = Routes(rows, rows, routes, (t, r, rng) => (t + r * 4 + rng.Next(3)) % experts);
            weights.AsSpan(routes, routes).Clear();
            for (int r = 0; r < routes && rows > 2; r++) weights[2 * routes + r] *= 1e-6f;
            float[] x = Rows(rows + 33, h, rows, 2);
            float[][] Steps(bool read) => layer.Run(true, x, ids, weights, routes, false, [(Q5, matrix.Shape, matrix.Raw), (GraphFormat.F32, [h], gain)], (g, sum, w) =>
            {
                int made = g.Op(GraphOp.MulMat, w[0], g.Op(GraphOp.Mul, g.Op(GraphOp.RmsNorm, [sum], [], [eps]), w[1]));
                return read ? [(made, (long)height * rows), (sum, (long)h * rows)] : [(made, (long)height * rows)];
            });
            long before = GgmlMetalPromptExperts.Layers, products = GgmlMetalStepKernels.KQuantProducts, undeclared = GgmlMetalStepKernels.Encoder.Undeclared;
            float[][] both = Steps(read: true);
            Assert.Equal((before + 2, products + few), (GgmlMetalPromptExperts.Layers, GgmlMetalStepKernels.KQuantProducts));
            float[] alone = Steps(read: false)[0];
            Assert.Equal((before + 3, products + 2 * few), (GgmlMetalPromptExperts.Layers, GgmlMetalStepKernels.KQuantProducts));
            Assert.Equal(undeclared, GgmlMetalStepKernels.Encoder.Undeclared);
            Assert.True(Same(alone, both[0]));
            double worst = 0;
            for (int t = 0; t < rows; t++)
            {
                double[] sum = [.. both[1].Skip(t * h).Take(h).Select(v => (double)v)];
                double by = 1 / Math.Sqrt(sum.Sum(v => v * v) / h + eps), off = 0, all = 0;
                for (int n = 0; n < height; n += 7)
                {
                    double exact = matrix.At(n).Select((w, i) => w * sum[i] * by * gain[i]).Sum();
                    (off, all) = (off + Math.Pow(alone[t * height + n] - exact, 2), all + exact * exact);
                }
                if (t == 1) Assert.Equal(0, off);
                else worst = Math.Max(worst, Math.Sqrt(off / all));
            }
            output.WriteLine($"{h} values, {rows} rows: within {worst:E2}");
            Assert.InRange(worst, 0, few == 1 ? 2e-6 : 5e-4);
        }
    }

    /// <summary>A step has as many pairs of a row and an expert as its plan has threads, which another GPU may give it fewer of: a step of more runs on
    /// the prompt's kernels, which round to halves, and so does one of more than 64 rows.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void AStepOfMorePairsThanThreadsRunsOnThePromptsKernels()
    {
        const int h = 512, f = 512, routes = 10;
        var layer = new Layer(Gate.ClampedSquaredRelu, IQ2XXS, IQ2S, h, f, 24);
        double Error(int rows)
        {
            (int[] ids, float[] weights) = Routes(rows, rows, routes, (t, r, rng) => (5 * t + r * 2 + rng.Next(2)) % 24);
            float[] x = Rows(rows, h, rows, 2);
            long before = GgmlMetalPromptExperts.Layers;
            float[] own = layer.Run(true, x, ids, weights, routes);
            Assert.Equal(before + 1, GgmlMetalPromptExperts.Layers);
            double error = layer.Errors(false, x, ids, weights, routes, [0, rows / 2, rows - 1], own)[0];
            output.WriteLine($"{rows} rows: {error:E2} of the result");
            return error;
        }
        Assert.InRange(Error(64), 0, 3e-6);
        Assert.InRange(Error(65), 1e-5, 1e-2);
        using (new MetalThreads(256, "tsg_fe_plan"))
        {
            Assert.InRange(Error(25), 0, 3e-6);
            Assert.InRange(Error(26), 1e-5, 1e-2);
        }
        Assert.InRange(Error(26), 0, 3e-6);
    }

    /// <summary>A decode or verification step keeps ggml-metal's kernels, and so do a layer of three routes a row, whose products the
    /// graph builder flattens (ggml-metal has no sort for three), and one so narrow that ggml-metal multiplies row by row.</summary>
    [GgmlFact(BackendType.GgmlMetal, Kernels = MetalKernels.PromptExperts)]
    public void OtherStepsKeepGgmlsKernels()
    {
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
