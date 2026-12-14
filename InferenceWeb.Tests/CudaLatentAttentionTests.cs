// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// Attention over one shared K = V latent head of 512 values on the CUDA graph executor (GLM-5.3 Flash's NoPE MLA, where the
/// program asks for exact F32): decode rows and verify windows, a selection's or causal, on the listed F32 kernel
/// (CudaGraphExecutor.TryLatentAttention, TryLatentCausalRows) equal a double-precision reference, each row of a window the
/// one-row launch's bit for bit (a verify window's rows are the decode rows at their positions); a prompt chunk's rows, causal or
/// under a selection's F16 mask, take the tiled half-operand products on the device (no host fallback; the F16 mask widened
/// there) within their rounding. A program that does not ask for exact F32 keeps the other paths.
/// </summary>
public sealed class CudaLatentAttentionTests
{
    private const int D = 512;

    [CudaTheory]
    [InlineData(1, 300, 320, 64, true)]
    [InlineData(5, 300, 320, 64, true)]
    [InlineData(37, 1100, 1152, 8, true)]
    [InlineData(1, 300, 320, 64, false)]
    [InlineData(5, 300, 320, 64, false)]
    [InlineData(16, 1100, 1152, 8, false)]
    [InlineData(40, 100, 128, 8, false)]
    public void LatentRowsMatchADoubleReference(int rows, int keys, int capacity, int heads, bool selection)
    {
        float scale = 1f / 16f;
        var rng = new Random(rows * 7919 + keys);
        float[] q = Random(rng, D * rows * heads);
        // The cache [capacity, D] in F16; the reference reads the values it holds.
        var cache = new Half[capacity * D];
        for (int i = 0; i < cache.Length; i++) cache[i] = (Half)(rng.NextDouble() * 2 - 1);
        float[] mask = Mask(rng, rows, keys, selection);
        float[] got = Run(q, cache, mask, rows, keys, capacity, heads, scale, GraphAttentionPrecision.ExactF32, out long latent, out long fallbacks);
        Assert.Equal(0, fallbacks);
        // Decode rows and verify windows take the listed kernel; prompt chunks the tiled products (F16 operands).
        bool listed = rows <= 16;
        Assert.Equal(listed ? 1 : 0, latent);
        double absTol = listed ? 1e-5 : 3e-3, relTol = listed ? 1e-4 : 1e-2;
        var scores = new double[keys];
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < heads; h++)
            {
                double max = double.NegativeInfinity;
                for (int j = 0; j < keys; j++)
                {
                    double s = 0;
                    for (int i = 0; i < D; i++) s += (double)q[(h * rows + r) * D + i] * (double)cache[j * D + i];
                    scores[j] = s * scale + mask[r * keys + j];
                    max = Math.Max(max, scores[j]);
                }
                double sum = 0;
                for (int j = 0; j < keys; j++) sum += scores[j] = Math.Exp(scores[j] - max);
                for (int i = 0; i < D; i++)
                {
                    double o = 0;
                    for (int j = 0; j < keys; j++) o += scores[j] / sum * (double)cache[j * D + i];
                    float actual = got[(r * heads + h) * D + i];
                    Assert.True(Math.Abs(actual - o) <= absTol + relTol * Math.Abs(o), $"row {r} head {h} element {i}: {actual:R}, the reference {o:R}");
                }
            }
        if (!listed) return;
        // Each row of the window is the one-row launch's, bit for bit (the decode row at its position).
        foreach (int r in new[] { 0, 1, rows / 2, rows - 1 })
        {
            if (r >= rows) continue;
            var q1 = new float[D * heads];
            for (int h = 0; h < heads; h++) Array.Copy(q, (h * rows + r) * D, q1, h * D, D);
            float[] one = Run(q1, cache, mask.AsSpan(r * keys, keys).ToArray(), 1, keys, capacity, heads, scale, GraphAttentionPrecision.ExactF32, out _, out _);
            for (int i = 0; i < heads * D; i++)
                Assert.True(BitConverter.SingleToInt32Bits(one[i]) == BitConverter.SingleToInt32Bits(got[r * heads * D + i]),
                    $"row {r} value {i}: alone {one[i]:R}, in the window {got[r * heads * D + i]:R}");
        }
    }

    /// <summary>The kept cells grow for a wider slot without freeing the narrower pair: a recorded decode step of a smaller slot
    /// holds its pointers and replays after the growth (a freed pair was an illegal address in a real-weight serving run).</summary>
    [CudaFact]
    public void GrownLatentCellsKeepTheNarrowerPairAlive()
    {
        using var allocator = new CudaAllocator();
        using var executor = new CudaGraphExecutor(allocator);
        (TensorSharp.Tensor cells, TensorSharp.Tensor zeros) = executor.LatentCells(100);
        (TensorSharp.Tensor wide, _) = executor.LatentCells(100_000);
        Assert.NotSame(cells, wide);
        Assert.True(wide.Sizes[0] >= 100_000);
        int[] first = cells.GetElementsAsInt(4096);
        for (int i = 0; i < first.Length; i++) Assert.Equal(i, first[i]);
        Assert.All(zeros.GetElementsAsFloat(4096), z => Assert.Equal(0f, z));
    }

    /// <summary>Without the exact-F32 request the executor's other paths serve the same rows.</summary>
    [CudaFact]
    public void OnlyAnExactF32RequestTakesTheLatentKernel()
    {
        var rng = new Random(5);
        float[] q = Random(rng, D * 5 * 8);
        var cache = new Half[1152 * D];
        for (int i = 0; i < cache.Length; i++) cache[i] = (Half)(rng.NextDouble() * 2 - 1);
        Run(q, cache, Mask(rng, 5, 1100, true), 5, 1100, 1152, 8, 1f / 16f, GraphAttentionPrecision.F32Accumulation, out long latent, out _);
        Assert.Equal(0, latent);
    }

    /// <summary>A selection's mask (about a third of the keys open, some with small biases; the last row keeps its first key
    /// only), or a causal one over the window's last <paramref name="rows"/> positions.</summary>
    private static float[] Mask(Random rng, int rows, int keys, bool selection)
    {
        var mask = new float[rows * keys];
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < keys; j++)
            {
                float m = selection
                    ? (r == rows - 1 && rows > 1 ? (j == 0 ? 0f : float.NegativeInfinity)
                        : rng.Next(3) == 0 ? (rng.Next(4) == 0 ? (float)Math.Round(rng.NextDouble() - 0.5, 2) : 0f) : float.NegativeInfinity)
                    : j <= keys - rows + r ? 0f : float.NegativeInfinity;
                mask[r * keys + j] = (float)(Half)m;
            }
        return mask;
    }

    private static float[] Run(float[] q, Half[] cache, float[] mask, int rows, int keys, int capacity, int heads, float scale, long precision,
        out long latent, out long fallbacks)
    {
        const long f = sizeof(float);
        var maskHalf = Array.ConvertAll(mask, m => (Half)m);
        var g = new GraphProgramBuilder(record: true);
        int ql = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { D, rows, heads }, IntPtr.Zero, q.Length * f);
        int cl = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, new long[] { D, capacity, 1 }, IntPtr.Zero, cache.Length * sizeof(ushort));
        int ml = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, new long[] { keys, rows }, IntPtr.Zero, maskHalf.Length * sizeof(ushort));
        int win = g.Op(GraphOp.KvWindow, stackalloc[] { cl }, stackalloc long[] { D, capacity, 1, 0, keys, GraphFormat.F16, rows, 0 });
        int fa = g.Op(GraphOp.FlashAttnExt, stackalloc[] { ql, win, win, ml }, stackalloc long[] { precision }, stackalloc[] { scale, 0f, 0f });
        g.Output(fa, (long)rows * heads * D);
        using var allocator = new CudaAllocator();
        using var executor = new CudaGraphExecutor(allocator);
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: false, reorder: false));
        Array[] data = { q, cache, maskHalf };
        var pins = Array.ConvertAll(data, a => GCHandle.Alloc(a, GCHandleType.Pinned));
        long before = CudaCpuFallback.ThreadCalls;
        try
        {
            Assert.True(plan.Run(new[] { ql, cl, ml }, Array.ConvertAll(pins, p => p.AddrOfPinnedObject()),
                new[] { q.Length * f, (long)cache.Length * sizeof(ushort), (long)maskHalf.Length * sizeof(ushort) }), plan.LastError);
        }
        finally
        {
            foreach (GCHandle p in pins) p.Free();
        }
        fallbacks = CudaCpuFallback.ThreadCalls - before;
        latent = executor.LatentAttentions;
        return plan.Outputs[0];
    }

    private static float[] Random(Random rng, int n)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        return a;
    }
}
