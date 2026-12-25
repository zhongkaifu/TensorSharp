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
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal's products of a decode or verify step on the tensor API (tsg_metal_step.h): the F32 product to a few parts in ten
/// million, a row's bits the same however many rows the step has, and ggml's own nodes where the kernels do not run.
/// </summary>
[Collection(MetalStepKernelTests.Serial)]
public sealed class MetalStepKernelTests(ITestOutputHelper output)
{
    /// <summary>The kernels are a switch of the process: nothing else compiles a graph while a test has set it.</summary>
    public const string Serial = "Metal step kernels (process switch)";

    private sealed class Parts : IDisposable
    {
        private readonly int _before = GgmlMetalStepKernels.Parts;
        public Parts(int mask) => GgmlMetalStepKernels.Parts = mask;
        public void Dispose() => GgmlMetalStepKernels.Parts = _before;
    }

    private const int MaxRows = 16;

    /// <summary>A Q8_0 matrix [columns, rows] of random codes, among them -128 and 127, its scales over two decades.</summary>
    private static byte[] Matrix(int columns, int rows, int seed)
    {
        var rng = new Random(seed);
        byte[] raw = new byte[columns / 32 * 34 * rows];
        rng.NextBytes(raw);
        for (int at = 0; at < raw.Length; at += 34)
            BitConverter.TryWriteBytes(raw.AsSpan(at), (Half)(float)(3e-4 * Math.Pow(100, rng.NextDouble()) * (rng.Next(8) == 0 ? -1 : 1)));
        return raw;
    }

    /// <summary>Rows of activations over six decades, among them a huge value, a tiny one, a run of zeros, a row near 1e-9, one
    /// near 1e6 and one of zeros.</summary>
    private static float[][] Rows(int columns, int seed)
    {
        var rng = new Random(seed);
        float[][] rows = Enumerable.Range(0, MaxRows).Select(_ => Enumerable.Range(0, columns)
            .Select(_ => (float)((rng.NextDouble() * 2 - 1) * Math.Exp(4 * (rng.NextDouble() * 2 - 1)))).ToArray()).ToArray();
        rows[0][5] = 3.0e7f;
        rows[1][columns - 1] = 1.0e-30f;
        Array.Clear(rows[3], columns / 2, 32 <= columns / 2 ? 32 : 8);
        for (int k = 0; k < columns; k++) (rows[4][k], rows[5][k]) = (rows[4][k] * 3.0e-9f, rows[5][k] * 2.0e6f);
        Array.Clear(rows[7]);
        return rows;
    }

    /// <summary>The products [matrixRows, rows] of each window's rows, a step a window; the rows lie <paramref name="stride"/>
    /// values apart.</summary>
    private static List<float[]> Run(byte[] matrix, int columns, int matrixRows, float[][] pool, int stride, params int[][] windows)
    {
        const long f = sizeof(float);
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle weight = GCHandle.Alloc(matrix, GCHandleType.Pinned);
        var results = new List<float[]>();
        try
        {
            foreach (int[] window in windows)
            {
                int rows = window.Length;
                var g = new GraphProgramBuilder(record: true);
                int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [stride, rows], IntPtr.Zero, f * stride * rows);
                int w = g.Leaf(GraphLeafRole.Weight, 8, [columns, matrixRows], weight.AddrOfPinnedObject(), matrix.Length);
                int read = stride == columns ? x : g.Op(GraphOp.View, [x], [2, columns, rows, 1, 1, f * stride, 0, 0, 0]);
                g.Output(g.Op(GraphOp.MulMat, [w, read]), (long)matrixRows * rows);
                using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
                var data = new float[stride * rows];
                for (int t = 0; t < rows; t++) pool[window[t]].CopyTo(data, t * stride);
                GCHandle a = GCHandle.Alloc(data, GCHandleType.Pinned);
                try
                {
                    Assert.True(plan.Run([x], [a.AddrOfPinnedObject()], [f * data.Length]), plan.LastError);
                }
                finally
                {
                    a.Free();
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
        long before = GgmlMetalStepKernels.Nodes;
        run();
        return GgmlMetalStepKernels.Nodes - before;
    }

    /// <summary>The product in double precision, and per output the sum of its terms' magnitudes.</summary>
    private static (double Value, double Terms) Exact(byte[] matrix, int columns, int row, float[] x)
    {
        double value = 0, terms = 0;
        int rowBytes = columns / 32 * 34;
        for (int b = 0; b < columns / 32; b++)
        {
            int at = row * rowBytes + b * 34;
            double scale = (double)BitConverter.ToHalf(matrix, at);
            for (int i = 0; i < 32; i++)
            {
                double term = scale * (sbyte)matrix[at + 2 + i] * x[b * 32 + i];
                value += term;
                terms += Math.Abs(term);
            }
        }
        return (value, terms);
    }

    private bool KernelsRun()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        if (GgmlMetalStepKernels.Available) return true;
        output.WriteLine("NOT RUN: this GPU has no tensor API with the layout the kernels are written for");
        return false;
    }

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(32, 16)]
    [InlineData(64, 20)]
    [InlineData(256, 512)]
    [InlineData(512, 2048)]
    [InlineData(2048, 100)]
    [InlineData(2048, 1024)]
    [InlineData(4096, 64)]
    [InlineData(8192, 260)]
    public void ADenseProductIsTheExactOneWhateverTheStepsRows(int columns, int matrixRows)
    {
        if (!KernelsRun()) return;
        byte[] matrix = Matrix(columns, matrixRows, 3);
        float[][] pool = Rows(columns, 41);
        List<float[]> steps = null;
        using (new Parts(GgmlMetalStepKernels.Dense))
            Assert.Equal(Windows.Length, Taken(() => steps = Run(matrix, columns, matrixRows, pool, columns + 32, Windows)));
        float[][] rows = SameBits($"[{columns}, {matrixRows}]", Windows, steps, matrixRows);
        List<float[]> ggml;
        using (new Parts(0)) ggml = Run(matrix, columns, matrixRows, pool, columns, Enumerable.Range(0, MaxRows).Select(r => new[] { r }).ToArray());
        for (int t = 0; t < MaxRows; t++)
        {
            double worst = 0, ggmls = 0;
            for (int n = 0; n < matrixRows; n++)
            {
                (double value, double terms) = Exact(matrix, columns, n, pool[t]);
                worst = Math.Max(worst, Math.Abs(rows[t][n] - value) / Math.Max(terms, 1e-300));
                ggmls = Math.Max(ggmls, Math.Abs(ggml[t][n] - value) / Math.Max(terms, 1e-300));
            }
            output.WriteLine($"[{columns}, {matrixRows}], row {t}: {worst:E2} of the terms' magnitude off the exact product, ggml's kernel {ggmls:E2}");
            Assert.True(worst < 1e-6, $"[{columns}, {matrixRows}], row {t}: {worst:E2} of the terms' magnitude off the exact product, ggml's kernel {ggmls:E2}");
        }
    }

    /// <summary>What the kernels leave to ggml: a row alone, more rows than a tile holds, matrices whose rows they cannot
    /// write four at a time, and everything when they are off.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherProductsStayGgmls()
    {
        if (!KernelsRun()) return;
        byte[] matrix = Matrix(256, 64, 9);
        float[][] pool = Rows(256, 33);
        int[] Window(int rows) => Enumerable.Range(0, rows).Select(r => r % MaxRows).ToArray();
        using (new Parts(GgmlMetalStepKernels.Dense))
        {
            Assert.Equal(1, Taken(() => Run(matrix, 256, 64, pool, 256, Window(16))));
            Assert.Equal(0, Taken(() => Run(matrix, 256, 64, pool, 256, Window(17))));
            Assert.Equal(0, Taken(() => Run(matrix, 256, 64, pool, 256, Window(1))));
            Assert.Equal(0, Taken(() => Run(matrix, 256, 62, pool, 256, Window(4))));
        }
        using (new Parts(0)) Assert.Equal(0, Taken(() => Run(matrix, 256, 64, pool, 256, Window(4))));
    }

    // ---- graphs of more than one operand

    private const long F = sizeof(float);

    private static int Reshape(GraphProgramBuilder g, int x, params long[] ne) => g.Op(GraphOp.Reshape, [x], ne);

    private static int View2(GraphProgramBuilder g, int x, long ne0, long ne1, long stride, long offset)
        => g.Op(GraphOp.View, [x], [2, ne0, ne1, 1, 1, stride, 0, 0, offset]);

    /// <summary>Runs one step: <paramref name="emit"/> adds the graph over the weights' leaves and the inputs' and names its outputs.</summary>
    private static float[][] Step((int Format, long[] Ne, Array Data)[] weights, (long[] Ne, float[] Data)[] inputs,
        Func<GraphProgramBuilder, int[], int[], (int Node, long Floats)[]> emit)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        GCHandle[] pinned = weights.Select(w => GCHandle.Alloc(w.Data, GCHandleType.Pinned)).ToArray();
        GCHandle[] data = inputs.Select(x => GCHandle.Alloc(x.Data, GCHandleType.Pinned)).ToArray();
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int[] x = inputs.Select(i => g.Leaf(GraphLeafRole.Input, GraphFormat.F32, i.Ne, IntPtr.Zero, F * i.Data.Length)).ToArray();
            int[] w = weights.Select((m, i) => g.Leaf(GraphLeafRole.Weight, m.Format, m.Ne, pinned[i].AddrOfPinnedObject(), Buffer.ByteLength(m.Data))).ToArray();
            foreach ((int node, long floats) in emit(g, w, x)) g.Output(node, floats);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run(x, data.Select(d => d.AddrOfPinnedObject()).ToArray(), inputs.Select(i => F * i.Data.Length).ToArray()), plan.LastError);
            return plan.Outputs.Select(o => (float[])o.Clone()).ToArray();
        }
        finally
        {
            foreach (GCHandle p in pinned)
            {
                GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(p.AddrOfPinnedObject());
                p.Free();
            }
            foreach (GCHandle d in data) d.Free();
        }
    }

    private static float[] Normal(Random rng, int count, double scale = 1)
        => Enumerable.Range(0, count).Select(_ => (float)(scale * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()))).ToArray();

    private static float[] Pick(float[][] pool, int[] window) => window.SelectMany(r => pool[r]).ToArray();

    /// <summary>Windows of 2 to 16 of the pool's rows; <see cref="SameBits"/> compares what each gave a row.</summary>
    private static readonly int[][] Windows = [[3, 0], [5, 1], [6, 7, 8], [4, 2, 9, 10, 11], Enumerable.Range(0, 8).ToArray(), Enumerable.Range(4, 9).ToArray(),
        Enumerable.Range(0, 16).ToArray()];

    /// <summary>Every pool row's result, which must have the same bits in every window that has the row.</summary>
    private static float[][] SameBits(string what, int[][] windows, List<float[]> results, int width)
    {
        var rows = new float[MaxRows][];
        for (int i = 0; i < windows.Length; i++)
            for (int t = 0; t < windows[i].Length; t++)
            {
                float[] row = results[i].AsSpan(t * width, width).ToArray(), first = rows[windows[i][t]] ??= row;
                for (int n = 0; n < width; n++)
                    Assert.True(BitConverter.SingleToInt32Bits(first[n]) == BitConverter.SingleToInt32Bits(row[n]),
                        $"{what}, pool row {windows[i][t]}, value {n}: {row[n]:R} in a step of {windows[i].Length} rows, {first[n]:R} in an earlier one");
            }
        return rows;
    }

    private static double Distance(float[] actual, double[] exact)
    {
        double off = 0, all = 0;
        for (int i = 0; i < exact.Length; i++) (off, all) = (off + (actual[i] - exact[i]) * (actual[i] - exact[i]), all + exact[i] * exact[i]);
        return Math.Sqrt(off / Math.Max(all, 1e-300));
    }

    // ---- the expert layer

    /// <summary>Whole K-quant rows of random codes and scales.</summary>
    private static byte[] KQuant(int type, int columns, long rows, Random rng)
    {
        int block = (int)NativeDequant.RowSize(type, 256);
        byte[] raw = new byte[block * (columns / 256) * rows];
        rng.NextBytes(raw);
        for (int at = 0; at < raw.Length; at += block)
        {
            var scale = (Half)(float)(2e-5 * (1 + rng.NextDouble()) * (rng.Next(6) == 0 ? -1 : 1));
            if (type == (int)GgmlTensorType.Q6_K) BitConverter.TryWriteBytes(raw.AsSpan(at + block - 2), scale);
            else
            {
                BitConverter.TryWriteBytes(raw.AsSpan(at), scale);
                BitConverter.TryWriteBytes(raw.AsSpan(at + 2), (Half)(float)(3e-4 * (1 + rng.NextDouble())));
            }
        }
        return raw;
    }

    private static double[] Product(int type, byte[] matrix, int columns, int first, int rows, double[] x)
    {
        int bytes = (int)NativeDequant.RowSize(type, columns);
        var row = new float[columns];
        var y = new double[rows];
        for (int n = 0; n < rows; n++)
        {
            NativeDequant.DequantizeToFloat32(type, matrix, (first + n) * bytes, row, 0, columns);
            for (int k = 0; k < columns; k++) y[n] += (double)row[k] * x[k];
        }
        return y;
    }

    private static double[] Swiglu(double[] gate, double[] up) => gate.Zip(up, (a, b) => a / (1 + Math.Exp(-a)) * b).ToArray();

    private sealed record ExpertLayer(int Hidden, int Inner, int Experts, int Routes, int GateType, int DownType, int Shared, bool Normalize, bool RouterProduct)
    {
        public float[] Router, SharedScale;
        public byte[] Gate, Up, Down, SharedGate, SharedUp, SharedDown;

        public ExpertLayer Fill(int seed, bool twins = false)
        {
            var rng = new Random(seed);
            Router = Normal(rng, Hidden * Experts, 2 / Math.Sqrt(Hidden));
            if (twins)   // every second expert has the row before it, and so its probability
                for (int e = 1; e < Experts; e += 2) Array.Copy(Router, (e - 1) * Hidden, Router, e * Hidden, Hidden);
            Gate = KQuant(GateType, Hidden, (long)Inner * Experts, rng);
            Up = KQuant(GateType, Hidden, (long)Inner * Experts, rng);
            Down = KQuant(DownType, Inner, (long)Hidden * Experts, rng);
            if (Shared == 0) return this;
            SharedGate = Matrix(Hidden, Shared, seed + 1);
            SharedUp = Matrix(Hidden, Shared, seed + 2);
            SharedDown = Matrix(Shared, Hidden, seed + 3);
            SharedScale = Normal(rng, Hidden, 1 / Math.Sqrt(Hidden));
            return this;
        }

        /// <summary>The layer as the shared decoder emits it, its rows of x (or of x and the router's logits) the inputs.</summary>
        public float[] Run(float[] x, float[] logits = null)
        {
            const int f32 = GraphFormat.F32, q8 = 8;
            int rows = x.Length / Hidden;
            var weights = new List<(int, long[], Array)>
            {
                (GateType, [Hidden, Inner, Experts], Gate), (GateType, [Hidden, Inner, Experts], Up), (DownType, [Inner, Hidden, Experts], Down), (f32, [Hidden, Experts], Router),
            };
            if (Shared > 0) weights.AddRange([(q8, [Hidden, Shared], SharedGate), (q8, [Hidden, Shared], SharedUp), (q8, [Shared, Hidden], SharedDown), (f32, [Hidden, 1], SharedScale)]);
            var inputs = new List<(long[], float[])> { ([Hidden, rows], x) };
            if (logits != null) inputs.Add(([Experts, rows], logits));
            return Step(weights.ToArray(), inputs.ToArray(), (g, w, leaves) =>
            {
                int a = leaves[0], shared = -1;
                if (Shared > 0)
                    shared = g.Op(GraphOp.MulMat, w[6], g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMat, w[4], a), g.Op(GraphOp.MulMat, w[5], a)));
                int scores = logits != null ? leaves[1] : g.Op(GraphOp.MulMat, w[3], a);
                g.BeginFused(GraphFusion.RoutedExperts, [a, scores, w[0], w[1], w[2]], [Routes, Normalize ? 1 : 0]);
                int probabilities = g.Op(GraphOp.SoftMaxExt, scores), picked = g.Op(GraphOp.TopK, [probabilities], [Routes]);
                int weight = g.Op(GraphOp.GetRows, Reshape(g, probabilities, 1, Experts, rows), picked);
                if (Normalize)
                {
                    int flat = Reshape(g, weight, Routes, rows);
                    int sum = g.Op(GraphOp.Clamp, [g.Op(GraphOp.SumRows, flat)], default, [6.103515625e-5f, float.PositiveInfinity]);
                    weight = Reshape(g, g.Op(GraphOp.Div, flat, sum), 1, Routes, rows);
                }
                int input = Reshape(g, a, Hidden, 1, rows);
                int act = g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMatId, [w[0], input, picked]), g.Op(GraphOp.MulMatId, [w[1], input, picked]));
                int down = g.Op(GraphOp.Mul, g.Op(GraphOp.MulMatId, [w[2], act, picked]), weight), output = -1;
                for (int j = 0; j < Routes; j++)
                {
                    int slice = View2(g, down, Hidden, rows, Hidden * F * Routes, j * Hidden * F);
                    output = j == 0 ? g.Op(GraphOp.Cont, slice) : g.Op(GraphOp.Add, output, slice);
                }
                g.EndFused([output]);
                if (shared >= 0)
                {
                    int routed = output;
                    g.BeginFused(GraphFusion.SharedExpertGate, [routed, shared, a, w[7]]);
                    output = g.Op(GraphOp.Add, routed, g.Op(GraphOp.Mul, shared, g.Op(GraphOp.Sigmoid, g.Op(GraphOp.MulMat, w[7], a))));
                    g.EndFused([output]);
                }
                return [(output, (long)Hidden * rows)];
            })[0];
        }

        public double[] Exact(float[] row)
        {
            double[] x = row.Select(v => (double)v).ToArray();
            double[] p = Enumerable.Range(0, Experts).Select(e => Enumerable.Range(0, Hidden).Sum(k => (double)Router[e * Hidden + k] * x[k])).ToArray();
            double top = p.Max(), all = p.Sum(v => Math.Exp(v - top));
            for (int e = 0; e < Experts; e++) p[e] = Math.Exp(p[e] - top) / all;
            int[] picked = Enumerable.Range(0, Experts).OrderByDescending(e => p[e]).ThenBy(e => e).Take(Routes).ToArray();
            double sum = Normalize ? Math.Max(picked.Sum(e => p[e]), 6.103515625e-5) : 1;
            var y = new double[Hidden];
            foreach (int e in picked)
            {
                double[] inner = Swiglu(Product(GateType, Gate, Hidden, e * Inner, Inner, x), Product(GateType, Up, Hidden, e * Inner, Inner, x));
                double[] d = Product(DownType, Down, Inner, e * Hidden, Hidden, inner);
                for (int i = 0; i < Hidden; i++) y[i] += p[e] / sum * d[i];
            }
            if (Shared == 0) return y;
            double[] s = Product(8, SharedDown, Shared, 0, Hidden, Swiglu(Product(8, SharedGate, Hidden, 0, Shared, x), Product(8, SharedUp, Hidden, 0, Shared, x)));
            double gate = 1 / (1 + Math.Exp(-Enumerable.Range(0, Hidden).Sum(k => (double)SharedScale[k] * x[k])));
            return y.Zip(s, (a, b) => a + gate * b).ToArray();
        }

        /// <summary>Rows of activations at scales from 1e-3 to 30, one of them zeros.</summary>
        public float[][] Pool(int seed)
        {
            var rng = new Random(seed);
            float[][] pool = Enumerable.Range(0, MaxRows).Select(t => Normal(rng, Hidden, t == 4 ? 1e-3 : t == 5 ? 30 : 1)).ToArray();
            pool[2][7] = 900;
            Array.Clear(pool[7]);
            return pool;
        }
    }

    private const int Q4K = (int)GgmlTensorType.Q4_K, Q5K = (int)GgmlTensorType.Q5_K, Q6K = (int)GgmlTensorType.Q6_K;

    /// <summary>The nodes a step's expert layer takes: one, the shared expert in it.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(2048, 512, 40, 8, Q4K, Q6K, 512, true, true)]
    [InlineData(2048, 512, 24, 8, Q5K, Q5K, 512, true, true)]
    [InlineData(1024, 256, 130, 4, Q4K, Q4K, 0, false, true)]
    [InlineData(1280, 768, 260, 3, Q5K, Q6K, 256, true, false)]
    [InlineData(512, 256, 600, 2, Q6K, Q5K, 0, true, true)]
    [InlineData(256, 256, 24, 1, Q6K, Q4K, 64, false, false)]
    public void AnExpertLayerIsTheExactOneWhateverTheStepsRows(int hidden, int inner, int experts, int routes, int gateType, int downType, int shared, bool normalize, bool product)
    {
        if (!KernelsRun()) return;
        ExpertLayer layer = new ExpertLayer(hidden, inner, experts, routes, gateType, downType, shared, normalize, product).Fill(17);
        float[][] pool = layer.Pool(5);
        // The router's logits as a tensor of the graph where its product is not the node's to absorb.
        float[] Logits(float[] row) => Enumerable.Range(0, experts)
            .Select(e => (float)Enumerable.Range(0, hidden).Sum(k => (double)layer.Router[e * hidden + k] * row[k])).ToArray();
        float[][] logits = product ? null : pool.Select(Logits).ToArray();
        var steps = new List<float[]>();
        using (new Parts(GgmlMetalStepKernels.Experts))
            Assert.Equal(Windows.Length, Taken(() =>
            {
                foreach (int[] window in Windows) steps.Add(layer.Run(Pick(pool, window), product ? null : Pick(logits, window)));
            }));
        string what = $"[{hidden}, {inner}] x {experts}, {routes} routes, types {gateType} and {downType}, shared {shared}";
        float[][] rows = SameBits(what, Windows, steps, hidden);
        float[] ggml;
        using (new Parts(0)) ggml = layer.Run(Pick(pool, Windows[^1]), product ? null : Pick(logits, Windows[^1]));
        for (int t = 0; t < MaxRows; t++)
        {
            double[] exact = layer.Exact(pool[t]);
            double own = Distance(rows[t], exact), ggmls = Distance(ggml.AsSpan(t * hidden, hidden).ToArray(), exact);
            output.WriteLine($"{what}, row {t}: {own:E2} off the exact layer, ggml's kernels {ggmls:E2}");
            Assert.True(own < 5e-6, $"{what}, row {t}: {own:E2} off the exact layer, ggml's kernels {ggmls:E2}");
        }
    }

    /// <summary>Of two experts with one probability the lower is picked, as a stable sort gives them.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void EqualProbabilitiesGoToTheLowerExpert()
    {
        if (!KernelsRun()) return;
        ExpertLayer layer = new ExpertLayer(256, 256, 64, 3, Q4K, Q6K, 0, true, true).Fill(29, twins: true);   // three routes: one twin of the second pair
        float[][] pool = layer.Pool(6);
        using (new Parts(GgmlMetalStepKernels.Experts))
        {
            float[] y = layer.Run(Pick(pool, Windows[^1]));
            for (int t = 0; t < MaxRows; t++) Assert.InRange(Distance(y.AsSpan(t * 256, 256).ToArray(), layer.Exact(pool[t])), 0, 5e-6);
        }
    }

    /// <summary>A row that is not a number spoils its own output alone.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ARowOfNaNLeavesTheOthersAlone()
    {
        if (!KernelsRun()) return;
        ExpertLayer layer = new ExpertLayer(512, 256, 40, 4, Q4K, Q6K, 256, true, true).Fill(31);
        float[][] pool = layer.Pool(8);
        using (new Parts(GgmlMetalStepKernels.Experts))
        {
            float[] clean = layer.Run(Pick(pool, [0, 1, 3, 6]));
            Array.Fill(pool[2], float.NaN);
            float[] y = layer.Run(Pick(pool, [0, 1, 2, 3, 6]));
            foreach ((int from, int to) in new[] { (0, 0), (1, 1), (2, 3), (3, 4) })
                Assert.Equal(clean.AsSpan(from * 512, 512).ToArray(), y.AsSpan(to * 512, 512).ToArray());
            Assert.All(y.AsSpan(2 * 512, 512).ToArray(), v => Assert.True(float.IsNaN(v)));
        }
    }

    /// <summary>What stays ggml's: a row alone, more rows or pairs than the kernels hold, and rows that are no whole blocks' tiles.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherExpertLayersStayGgmls()
    {
        if (!KernelsRun()) return;
        long Nodes(ExpertLayer layer, int rows)
        {
            layer.Fill(3);
            float[] x = Normal(new Random(2), layer.Hidden * rows);
            return Taken(() => layer.Run(x));
        }
        using (new Parts(GgmlMetalStepKernels.Experts))
        {
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 1));
            Assert.Equal(1, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 2));
            Assert.Equal(1, Nodes(new ExpertLayer(256, 256, 12, 8, Q4K, Q6K, 0, true, true), 16));
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 9, Q4K, Q6K, 0, true, true), 15));
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 17));
        }
        using (new Parts(GgmlMetalStepKernels.Dense | GgmlMetalStepKernels.HyperConnections))
            Assert.Equal(0, Nodes(new ExpertLayer(256, 256, 12, 2, Q4K, Q6K, 0, true, true), 4));
    }

    // ---- hyper-connections

    /// <summary>A write and the read behind it, or the read alone: the streams, their gated mean, the next write's weights.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(2048, 4, 256)]
    [InlineData(512, 4, 64)]
    [InlineData(256, 8, 32)]
    public void HyperConnectionsAreTheExactOnesWhateverTheStepsRows(int n, int hc, int rank)
    {
        if (!KernelsRun()) return;
        const float eps = 1e-6f;
        int width = n * hc;
        var rng = new Random(n);
        float[] gamma = Normal(rng, width, 0.1).Select(v => 0.6f + v).ToArray();
        byte[] down = Matrix(width, rank, 51), inject = Matrix(width, hc, 52), up = Matrix(rank, width, 53);
        float[][] streams = Enumerable.Range(0, MaxRows).Select(t => Normal(rng, width, t == 4 ? 1e-3 : t == 5 ? 500 : 1)).ToArray(),
            block = Enumerable.Range(0, MaxRows).Select(_ => Normal(rng, n)).ToArray(), weight = Enumerable.Range(0, MaxRows).Select(_ => Normal(rng, hc, 5)).ToArray();
        Array.Clear(streams[7]);
        Array.Clear(block[7]);
        streams[2][3] = 4000;

        float[][] Run(int[] window, bool write)
        {
            int rows = window.Length;
            return Step([(GraphFormat.F32, [width], gamma), (8, [width, rank], down), (8, [width, hc], inject), (8, [rank, width], up)],
                write ? [([width, rows], Pick(streams, window)), ([n, rows], Pick(block, window)), ([hc, rows], Pick(weight, window))] : [([width, rows], Pick(streams, window))],
                (g, w, x) =>
                {
                    int s = x[0];
                    if (write)
                    {
                        g.BeginFused(GraphFusion.HcScatter, [x[0], x[1], x[2]], [n, hc]);
                        int v = g.Op(GraphOp.Scale, [g.Op(GraphOp.Sigmoid, g.Op(GraphOp.Scale, [x[2]], default, [1f / hc]))], default, [2f]);
                        s = g.Op(GraphOp.Add, x[0], Reshape(g, g.Op(GraphOp.MulMat, Reshape(g, x[1], 1, n, rows), Reshape(g, v, 1, hc, rows)), width, rows));
                        g.EndFused([s]);
                    }
                    g.BeginFused(GraphFusion.HcRead, [s, w[0], w[1], w[2], w[3]], [n, hc, rank, 0], [eps]);
                    int norm = g.Op(GraphOp.RmsNorm, [Reshape(g, s, n, hc, rows)], default, [eps]);
                    int xn = Reshape(g, g.Op(GraphOp.Mul, norm, Reshape(g, w[0], n, hc)), width, rows);
                    int low = g.Op(GraphOp.Silu, g.Op(GraphOp.Scale, [g.Op(GraphOp.MulMat, w[1], xn)], default, [1f / hc]));
                    int gated = g.Op(GraphOp.Mul, xn, g.Op(GraphOp.Sigmoid, g.Op(GraphOp.MulMat, w[3], low)));
                    int mixed = View2(g, gated, n, rows, width * F, 0);
                    for (int c = 1; c < hc; c++) mixed = g.Op(GraphOp.Add, mixed, View2(g, gated, n, rows, width * F, c * n * F));
                    mixed = g.Op(GraphOp.Scale, [mixed], default, [1f / hc]);
                    int injected = g.Op(GraphOp.MulMat, w[2], xn);
                    g.EndFused([mixed, injected]);
                    return write ? [(mixed, (long)n * rows), (injected, (long)hc * rows), (s, (long)width * rows)] : [(mixed, (long)n * rows), (injected, (long)hc * rows)];
                });
        }

        int[][] windows = [.. Enumerable.Range(0, MaxRows).Select(r => new[] { r }), .. Windows];
        foreach (bool write in new[] { true, false })
        {
            var steps = new List<float[][]>();
            using (new Parts(GgmlMetalStepKernels.HyperConnections))
                Assert.Equal(windows.Length * (write ? 2 : 1), Taken(() => { foreach (int[] window in windows) steps.Add(Run(window, write)); }));
            string what = $"{hc} streams of {n}, rank {rank}, {(write ? "a write and its read" : "a read alone")}";
            float[][] mixed = SameBits(what + ", mean", windows, steps.Select(s => s[0]).ToList(), n), injected = SameBits(what + ", weights", windows, steps.Select(s => s[1]).ToList(), hc),
                written = write ? SameBits(what + ", streams", windows, steps.Select(s => s[2]).ToList(), width) : streams;
            float[][] ggml;
            using (new Parts(0)) ggml = Run(windows[^1], write);
            for (int t = 0; t < MaxRows; t++)
            {
                double[] s = streams[t].Select(v => (double)v).ToArray(), xn = new double[width], mean = new double[n];
                if (write)
                    for (int i = 0; i < width; i++) s[i] += block[t][i % n] * 2 / (1 + Math.Exp(-(double)weight[t][i / n] / hc));
                for (int c = 0; c < hc; c++)
                {
                    double factor = 1 / Math.Sqrt(Enumerable.Range(c * n, n).Sum(i => s[i] * s[i]) / n + eps);
                    for (int i = c * n; i < (c + 1) * n; i++) xn[i] = s[i] * factor * gamma[i];
                }
                double[] low = Product(8, down, width, 0, rank, xn).Select(v => v / hc / (1 + Math.Exp(-v / hc))).ToArray(), gate = Product(8, up, rank, 0, width, low);
                for (int i = 0; i < width; i++) mean[i % n] += xn[i] / (1 + Math.Exp(-gate[i])) / hc;
                double[] into = Product(8, inject, width, 0, hc, xn);
                double m = Distance(mixed[t], mean), i2 = Distance(injected[t], into), w2 = write ? Distance(written[t], s) : 0;
                string line = $"{what}, row {t}: mean {m:E2}, weights {i2:E2}, streams {w2:E2} off the exact ones; ggml's kernels "
                    + $"{Distance(ggml[0].AsSpan(t * n, n).ToArray(), mean):E2}, {Distance(ggml[1].AsSpan(t * hc, hc).ToArray(), into):E2}";
                output.WriteLine(line);
                Assert.True(m < 3e-6 && i2 < 1e-5 && w2 < 1e-6, line);
            }
        }
    }

    /// <summary>More rows than a tile's, and weights of another format, stay ggml's.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void OtherHyperConnectionsStayGgmls()
    {
        if (!KernelsRun()) return;
        long Nodes(int rows, int n, int hc)
        {
            var rng = new Random(4);
            float[] s = Normal(rng, n * hc * rows), b = Normal(rng, n * rows), v = Normal(rng, hc * rows);
            return Taken(() => Step([], [([n * hc, rows], s), ([n, rows], b), ([hc, rows], v)], (g, _, x) =>
            {
                g.BeginFused(GraphFusion.HcScatter, [x[0], x[1], x[2]], [n, hc]);
                int w = g.Op(GraphOp.Scale, [g.Op(GraphOp.Sigmoid, g.Op(GraphOp.Scale, [x[2]], default, [1f / hc]))], default, [2f]);
                int y = g.Op(GraphOp.Add, x[0], Reshape(g, g.Op(GraphOp.MulMat, Reshape(g, x[1], 1, n, rows), Reshape(g, w, 1, hc, rows)), n * hc, rows));
                g.EndFused([y]);
                return [(y, (long)n * hc * rows)];
            }));
        }
        using (new Parts(GgmlMetalStepKernels.HyperConnections))
        {
            Assert.Equal(1, Nodes(16, 256, 4));
            Assert.Equal(0, Nodes(17, 256, 4));
            Assert.Equal(0, Nodes(4, 256, 2));
            Assert.Equal(0, Nodes(4, 240, 4));
        }
        using (new Parts(0)) Assert.Equal(0, Nodes(4, 256, 4));
    }
}

[CollectionDefinition(MetalStepKernelTests.Serial, DisableParallelization = true)]
public sealed class MetalStepKernelCollection;
