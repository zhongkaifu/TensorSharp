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
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="GraphProgram.TokenInt8Activations"/>: products of Q4_K matrices quantized in groups of 256 (every block one scale
/// and one offset) on TensorSharp's kernels for their packed copies (tsg_int4_groups.h), against the
/// arithmetic written out in C#: each group of 256 of a token's activations rounded to int8 against its own peak, exact integer
/// sums a group, the groups' scales and offsets applied in F32. The program holds what a decoder layer does: several products of one token
/// tensor (a small matrix among them), a gate and an up product under a SwiGLU, one of them read by a down product, and
/// a product of a wider token tensor.
/// </summary>
public sealed class GroupedInt4ProductTests(ITestOutputHelper output)
{
    private const int K = 512, Wide = 1280, Q = 320, Small = 64, Ffn = 448, Mid = 512;


    private sealed class Matrix(byte[] blocks, int values, int rows)
    {
        public readonly byte[] Blocks = blocks;
        public readonly int Values = values, Rows = rows;

        /// <summary>Row <paramref name="n"/> times a token (its codes and their scale a group), and the sums' magnitude.</summary>
        public (double Value, double Mass) Times(int n, sbyte[] codes, double[] scales)
        {
            double value = 0, mass = 0;
            for (int g = 0; g < Values / 256; g++)
            {
                int b = (n * (Values / 256) + g) * 144;
                double s = (double)(float)BitConverter.ToHalf(Blocks, b) * (Blocks[b + 4] & 63);
                double z = (double)(float)BitConverter.ToHalf(Blocks, b + 2) * (Blocks[b + 8] & 63);
                long qa = 0, a = 0;
                for (int e = 0; e < 256; e++)
                {
                    int packed = Blocks[b + 16 + e / 64 * 32 + e % 32], q = e % 64 < 32 ? packed & 15 : packed >> 4;
                    int c = codes[g * 256 + e];
                    qa += q * c;
                    a += c;
                }
                value += scales[g] * (s * qa - z * a);
                mass += scales[g] * (Math.Abs(s * qa) + Math.Abs(z * a));
            }
            return (value, mass);
        }
    }

    private static Matrix RandomMatrix(int seed, int values, int rows, bool grouped)
    {
        var rng = new Random(seed);
        int blocks = values / 256 * rows;
        byte[] raw = new byte[blocks * 144];
        rng.NextBytes(raw);
        for (int b = 0; b < blocks; b++)
        {
            Span<byte> block = raw.AsSpan(b * 144, 144);
            BitConverter.TryWriteBytes(block, (Half)(float)(1e-4 * (1 + rng.NextDouble())));
            BitConverter.TryWriteBytes(block[2..], (Half)(float)(8e-4 * (1 + rng.NextDouble())));
            if (!grouped) continue;   // the eight sub-blocks' pairs as they fell
            int s = rng.Next(20, 64), m = rng.Next(10, 64);
            block.Slice(4, 4).Fill((byte)(s | (s >> 4) << 6));
            block.Slice(8, 4).Fill((byte)(m | (m >> 4) << 6));
            block.Slice(12, 4).Fill((byte)((s & 15) | (m & 15) << 4));
        }
        return new Matrix(raw, values, rows);
    }

    /// <summary>Tokens of very different magnitudes; from three on, the second is zeros.</summary>
    private static float[] Tokens(int seed, int values, int rows)
    {
        var rng = new Random(seed);
        var x = new float[(long)values * rows];
        for (int t = 0; t < rows; t++)
        {
            double size = rows >= 3 && t == 1 ? 0 : Math.Pow(10, rng.NextDouble() * 4 - 2);
            for (int k = 0; k < values; k++)
            {
                double u = rng.NextDouble() * 2 - 1;
                x[(long)t * values + k] = (float)(u * u * u * size);
            }
        }
        return x;
    }

    /// <summary>The layer's outputs (q, small, out, SwiGLU(gate, up), down SwiGLU(gate, up), and the same with
    /// gate and up one matrix) for each of <paramref name="runs"/>' tokens, one compiled
    /// program replayed.</summary>
    private static List<float[][]> Run(GgmlBackendType backend, Matrix[] w, int rows, bool marked, params (float[] X, float[] Y)[] runs)
    {
        GgmlBasicOps.EnsureBackendAvailable(backend);
        var pins = new List<GCHandle>();
        IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(h);
            return h.AddrOfPinnedObject();
        }
        var weights = new List<IntPtr>();
        try
        {
            var g = new GraphProgramBuilder(record: true);
            if (marked) g.MarkTokenInt8Activations();
            int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [K, rows], IntPtr.Zero, 4L * K * rows);
            int y = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [Wide, rows], IntPtr.Zero, 4L * Wide * rows);
            int[] leaf = w.Select(m =>
            {
                IntPtr data = Pin(m.Blocks);
                weights.Add(data);
                return g.Leaf(GraphLeafRole.Weight, 12 /* Q4_K */, [m.Values, m.Rows], data, m.Blocks.Length);
            }).ToArray();
            int q = g.Op(GraphOp.MulMat, leaf[0], x);
            int wide = g.Op(GraphOp.MulMat, leaf[2], y);
            int small = g.Op(GraphOp.MulMat, leaf[1], x);
            int ffn = g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMat, leaf[3], x), g.Op(GraphOp.MulMat, leaf[4], x));
            int down = g.Op(GraphOp.MulMat, leaf[7], g.Op(GraphOp.SwigluSplit, g.Op(GraphOp.MulMat, leaf[5], x), g.Op(GraphOp.MulMat, leaf[6], x)));
            int one = g.Op(GraphOp.MulMat, leaf[7], g.Op(GraphOp.Swiglu, g.Op(GraphOp.MulMat, leaf[8], x)));
            g.Output(q, (long)Q * rows);
            g.Output(small, (long)Small * rows);
            g.Output(wide, (long)Q * rows);
            g.Output(ffn, (long)Ffn * rows);
            g.Output(down, (long)Q * rows);
            g.Output(one, (long)Q * rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(backend).Compile(g.ToProgram(replayable: true, reorder: false));
            var results = new List<float[][]>();
            foreach ((float[] xs, float[] ys) in runs)
            {
                Assert.True(plan.Run([x, y], [Pin(xs), Pin(ys)], [4L * xs.Length, 4L * ys.Length]), plan.LastError);
                results.Add(plan.Outputs.Take(6).Select(o => (float[])o.Clone()).ToArray());
            }
            return results;
        }
        finally
        {
            foreach (IntPtr data in weights) GgmlGraphExecutor.For(backend).Invalidate(data);
            foreach (GCHandle h in pins) h.Free();
        }
    }

    private static Matrix[] Layer(bool grouped)
    {
        Matrix[] w = [RandomMatrix(1, K, Q, grouped), RandomMatrix(2, K, Small, grouped), RandomMatrix(3, Wide, Q, grouped),
            RandomMatrix(4, K, Ffn, grouped), RandomMatrix(5, K, Ffn, grouped),
            RandomMatrix(6, K, Mid, grouped), RandomMatrix(7, K, Mid, grouped), RandomMatrix(8, Mid, Q, grouped)];
        return [.. w, new Matrix([.. w[5].Blocks, .. w[6].Blocks], K, 2 * Mid)];
    }

    /// <summary>The largest error of a layer's outputs, relative to what each value sums.</summary>
    private static double WorstError(Matrix[] w, (float[] X, float[] Y) tokens, int rows, float[][] got)
    {
        var worst = new double[rows];
        Parallel.For(0, rows, t =>
        {
            (sbyte[] Codes, double[] Scales) Round(float[] x, int values)
            {
                var codes = new sbyte[values];
                var scales = new double[values / 256];
                for (int g = 0; g < scales.Length; g++)
                {
                    ReadOnlySpan<float> group = x.AsSpan(t * values + g * 256, 256);
                    float peak = 0;
                    foreach (float v in group) peak = Math.Max(peak, Math.Abs(v));
                    float inv = peak > 0 ? 127f / peak : 0f;
                    for (int k = 0; k < 256; k++)
                        codes[g * 256 + k] = (sbyte)Math.Clamp(MathF.Round(group[k] * inv, MidpointRounding.ToEven), -127f, 127f);
                    scales[g] = peak / 127f;
                }
                return (codes, scales);
            }
            var x = Round(tokens.X, K);
            var y = Round(tokens.Y, Wide);
            double bad = 0;
            void Check(float value, double want, double mass) => bad = Math.Max(bad, mass == 0 ? Math.Abs(value) : Math.Abs(value - want) / mass);
            void Product(Matrix m, (sbyte[] Codes, double[] Scales) a, float[] into)
            {
                for (int n = 0; n < m.Rows; n++)
                {
                    var (v, mass) = m.Times(n, a.Codes, a.Scales);
                    Check(into[t * m.Rows + n], v, mass);
                }
            }
            Product(w[0], x, got[0]);
            Product(w[1], x, got[1]);
            Product(w[2], y, got[2]);
            for (int n = 0; n < Ffn; n++)
            {
                var (g, gm) = w[3].Times(n, x.Codes, x.Scales);
                var (u, um) = w[4].Times(n, x.Codes, x.Scales);
                double sigmoid = 1 / (1 + Math.Exp(-g));
                // An error of the gate moves silu by at most 1.1 of it, one of the up product by silu(gate).
                Check(got[3][t * Ffn + n], g * sigmoid * u, 1.1 * gm * Math.Abs(u) + Math.Abs(g) * um);
            }
            // The down product rounds what the SwiGLU of two products gives in F32: a value half way between two codes may fall
            // to either, one code of its row's sum.
            var mid = new float[(t + 1) * Mid];
            for (int n = 0; n < Mid; n++)
            {
                double g = w[5].Times(n, x.Codes, x.Scales).Value;
                mid[t * Mid + n] = (float)(g / (1 + Math.Exp(-g)) * w[6].Times(n, x.Codes, x.Scales).Value);
            }
            var m = Round(mid, Mid);
            for (int n = 0; n < Q; n++)
            {
                var (v, mass) = w[7].Times(n, m.Codes, m.Scales);
                Check(got[4][t * Q + n] - (float)v, 0, mass * 1e4);
                Check(got[5][t * Q + n] - (float)v, 0, mass * 1e4);
            }
            worst[t] = bad;
        });
        return worst.Max();
    }

    private static bool Same(float[][] a, float[][] b)
        => a.Zip(b).All(p => MemoryMarshal.AsBytes<float>(p.First).SequenceEqual(MemoryMarshal.AsBytes<float>(p.Second)));

    /// <summary>ggml_metal's route needs a GPU with Metal's tensor API for int8.</summary>
    private bool RouteRuns(GgmlBackendType backend)
    {
        if (backend != GgmlBackendType.Metal) return true;
        Matrix[] w = Layer(grouped: true);
        var tokens = (Tokens(7, K, 64), Tokens(8, Wide, 64));
        if (!Same(Run(backend, w, 64, true, tokens)[0], Run(backend, w, 64, false, tokens)[0])) return true;
        output.WriteLine("NOT RUN: ggml_metal has no int8 x int4 kernels on this GPU");
        return false;
    }

    [GgmlFact(BackendType.GgmlCuda)] public void OnGgmlCudaTheProductsAreTheInt8Arithmetic() => Arithmetic(GgmlBackendType.Cuda);
    [GgmlFact(BackendType.GgmlMetal)] public void OnGgmlMetalTheProductsAreTheInt8Arithmetic() => Arithmetic(GgmlBackendType.Metal);

    private void Arithmetic(GgmlBackendType backend)
    {
        if (!RouteRuns(backend)) return;
        Matrix[] w = Layer(grouped: true);
        foreach (int rows in new[] { 1, 2, 5, 8, 16, 17, 28, 32, 33, 64, 65, 100, 128, 129, 512, 700 })
        {
            (float[] X, float[] Y) tokens = (Tokens(100 + rows, K, rows), Tokens(200 + rows, Wide, rows));
            long tiles = backend == GgmlBackendType.Metal ? GgmlMetalStepKernels.GroupedInt4Tiles : 0;
            float[][] got = Run(backend, w, rows, true, tokens)[0];
            if (backend == GgmlBackendType.Metal) Assert.Equal(rows > 64, GgmlMetalStepKernels.GroupedInt4Tiles > tiles);
            double worst = WorstError(w, tokens, rows, got);
            output.WriteLine($"{backend}, {rows} tokens: largest error {worst:E2} of the sums' magnitude");
            Assert.True(worst < 1e-6, $"{rows} tokens: {worst:E2}");
        }
    }

    /// <summary>Whether a prompt's tiles run on this GPU is asked as a graph is built, not at its first product: behind the ops before it, whose command
    /// buffer has its place in the queue, that would be waited for without end. Where they do not run, the kernel before gives the same bits.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void APromptsFirstProductsMayStandBehindOtherOps()
    {
        if (!RouteRuns(GgmlBackendType.Metal)) return;
        const int rows = 200;
        Matrix w = RandomMatrix(1, K, Q, grouped: true);
        float[] tokens = Tokens(21, K, rows);
        // The products of twice the tokens, which an op of ggml's makes.
        float[] Behind()
        {
            GCHandle weight = GCHandle.Alloc(w.Blocks, GCHandleType.Pinned), input = GCHandle.Alloc(tokens, GCHandleType.Pinned);
            try
            {
                var g = new GraphProgramBuilder(record: true);
                g.MarkTokenInt8Activations();
                int x = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [K, rows], IntPtr.Zero, 4L * K * rows);
                int leaf = g.Leaf(GraphLeafRole.Weight, 12 /* Q4_K */, [K, Q], weight.AddrOfPinnedObject(), w.Blocks.Length);
                int y = g.Op(GraphOp.MulMat, leaf, g.Op(GraphOp.Scale, [x], default, [2f]));
                g.Output(y, (long)Q * rows);
                using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
                Assert.True(plan.Run([x], [input.AddrOfPinnedObject()], [4L * tokens.Length]), plan.LastError);
                return (float[])plan.Outputs[0].Clone();
            }
            finally
            {
                GgmlGraphExecutor.For(GgmlBackendType.Metal).Invalidate(weight.AddrOfPinnedObject());
                weight.Free();
                input.Free();
            }
        }
        float[] wide, tiled;
        long tiles = GgmlMetalStepKernels.GroupedInt4Tiles;
        using (new MetalThreads(32, "tsg_w4a8_tiles")) wide = Behind();
        Assert.Equal(tiles, GgmlMetalStepKernels.GroupedInt4Tiles);
        tiled = Behind();   // asks again
        Assert.Equal(tiles + 1, GgmlMetalStepKernels.GroupedInt4Tiles);
        Assert.Contains(tiled, v => v != 0);
        Assert.True(MemoryMarshal.AsBytes<float>(wide).SequenceEqual(MemoryMarshal.AsBytes<float>(tiled)));
    }

    /// <summary>A replayed step's products follow its new tokens, bit for bit as a fresh program computes them.</summary>
    [GgmlFact(BackendType.GgmlCuda)] public void OnGgmlCudaAReplayedStepReadsItsNewTokens() => Replays(GgmlBackendType.Cuda);
    [GgmlFact(BackendType.GgmlMetal)] public void OnGgmlMetalAReplayedStepReadsItsNewTokens() => Replays(GgmlBackendType.Metal);

    private void Replays(GgmlBackendType backend)
    {
        if (!RouteRuns(backend)) return;
        Matrix[] w = Layer(grouped: true);
        foreach (int rows in new[] { 1, 5, 16, 32, 100 })
        {
            var tokens = Enumerable.Range(0, 6).Select(i => (Tokens(300 + i, K, rows), Tokens(400 + i, Wide, rows))).ToArray();
            List<float[][]> replayed = Run(backend, w, rows, true, tokens);
            for (int i = 0; i < tokens.Length; i++)
            {
                Assert.True(Same(replayed[i], Run(backend, w, rows, true, tokens[i])[0]), $"{rows} tokens, run {i}");
                Assert.True(WorstError(w, tokens[i], rows, replayed[i]) < 1e-6, $"{rows} tokens, run {i}");
            }
        }
    }

    /// <summary>A Q4_K matrix whose blocks hold eight pairs, as llama.cpp's quantizer writes them, keeps ggml's product.</summary>
    [GgmlFact(BackendType.GgmlCuda)] public void OnGgmlCudaAnUngroupedMatrixIsUnchanged() => Ungrouped(GgmlBackendType.Cuda);
    [GgmlFact(BackendType.GgmlMetal)] public void OnGgmlMetalAnUngroupedMatrixIsUnchanged() => Ungrouped(GgmlBackendType.Metal);

    private static void Ungrouped(GgmlBackendType backend)
    {
        Matrix[] w = Layer(grouped: false);
        // One block of the last row that holds two pairs is enough.
        Matrix almost = RandomMatrix(9, K, Q, grouped: true);
        almost.Blocks[^(144 - 5)] ^= 1;
        foreach (int rows in new[] { 1, 8, 16, 100, 512 })
        {
            (float[], float[]) tokens = (Tokens(500 + rows, K, rows), Tokens(600 + rows, Wide, rows));
            Assert.True(Same(Run(backend, w, rows, true, tokens)[0], Run(backend, w, rows, false, tokens)[0]), $"{rows} tokens");
            Matrix[] one = [almost, .. w[1..]];
            Assert.True(Same(Run(backend, one, rows, true, tokens)[0], Run(backend, one, rows, false, tokens)[0]), $"{rows} tokens, one block");
        }
    }

    /// <summary>A token's products are the same bits whatever tokens stand beside it: a verify window's row is the row of a
    /// one-token step.</summary>
    [GgmlFact(BackendType.GgmlCuda)] public void OnGgmlCudaATokensProductsDoNotDependOnTheTokensBesideIt() => RowsAlone(GgmlBackendType.Cuda);
    [GgmlFact(BackendType.GgmlMetal)] public void OnGgmlMetalATokensProductsDoNotDependOnTheTokensBesideIt() => RowsAlone(GgmlBackendType.Metal);

    private void RowsAlone(GgmlBackendType backend)
    {
        if (!RouteRuns(backend)) return;
        Matrix[] w = Layer(grouped: true);
        (float[] X, float[] Y) all = (Tokens(11, K, 300), Tokens(12, Wide, 300));
        float[][] whole = Run(backend, w, 300, true, all)[0];
        // The SwiGLU's exponential is the backend's own, a row at a time or not: output 3 is left out, and outputs 4 and 5 where the
        // backend's own node computes it.
        int[] widths = backend == GgmlBackendType.Metal ? [Q, Small, Q, 0, Q, Q] : [Q, Small, Q];
        foreach (int rows in new[] { 1, 2, 3, 8, 15, 16, 17, 28, 32, 33, 64, 65, 128, 200 })
        {
            const int first = 60;
            float[][] part = Run(backend, w, rows, true,
                (all.X.AsSpan(first * K, rows * K).ToArray(), all.Y.AsSpan(first * Wide, rows * Wide).ToArray()))[0];
            for (int o = 0; o < widths.Length; o++)
                if (widths[o] > 0) Assert.True(whole[o].AsSpan(first * widths[o], rows * widths[o]).SequenceEqual(part[o]), $"{rows} tokens, output {o}");
        }
    }
}
