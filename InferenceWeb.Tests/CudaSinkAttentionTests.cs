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
/// Attention with per-head sinks over one shared K / V head under an explicit mask that keeps a few of many keys (DeepSeek
/// V4.1's raw window and selection), on the CUDA graph executor: each row's kept keys are listed on the device and attended
/// alone (CudaGraphExecutor.TryListedSinkAttention), with no host fallback, and the rows equal a double-precision reference.
/// </summary>
public sealed class CudaSinkAttentionTests
{
    [CudaTheory]
    [InlineData(1, 300, 8, 512, true, true)]
    [InlineData(37, 1100, 64, 512, true, true)]
    [InlineData(5, 129, 4, 128, false, true)]
    [InlineData(6, 257, 4, 64, false, false)]
    public void ListedKeysMatchADoubleReference(int rows, int keys, int heads, int d, bool halfKeys, bool valueIsKey)
    {
        const long f = sizeof(float);
        float scale = 1f / MathF.Sqrt(d);
        var rng = new Random(rows * 7919 + keys);
        float[] q = Random(rng, d * rows * heads), k = Random(rng, d * keys), v = valueIsKey ? k : Random(rng, d * keys);
        float[] sinks = Random(rng, heads);
        // F16 keys: the reference reads the values the cache holds.
        var kHalf = new ushort[k.Length];
        if (halfKeys)
            for (int i = 0; i < k.Length; i++)
            {
                kHalf[i] = BitConverter.HalfToUInt16Bits((Half)k[i]);
                k[i] = (float)BitConverter.UInt16BitsToHalf(kHalf[i]);
            }
        // ggml's mask [keys, rows] in F16: about a third of the keys open, small biases on some; the last row keeps none.
        var mask = new float[rows * keys];
        var maskHalf = new ushort[mask.Length];
        for (int i = 0; i < mask.Length; i++)
        {
            bool open = i / keys != rows - 1 || rows == 1 ? rng.Next(3) == 0 : false;
            mask[i] = !open ? float.NegativeInfinity : rng.Next(4) == 0 ? (float)Math.Round(rng.NextDouble() - 0.5, 2) : 0f;
            maskHalf[i] = BitConverter.HalfToUInt16Bits((Half)mask[i]);
            mask[i] = (float)BitConverter.UInt16BitsToHalf(maskHalf[i]);
        }

        var g = new GraphProgramBuilder(record: true);
        int ql = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { d, rows, heads }, IntPtr.Zero, q.Length * f);
        int kl = halfKeys
            ? g.Leaf(GraphLeafRole.Input, GraphFormat.F16, new long[] { d, keys, 1 }, IntPtr.Zero, kHalf.Length * sizeof(ushort))
            : g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { d, keys, 1 }, IntPtr.Zero, k.Length * f);
        int vl = valueIsKey ? kl : g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { d, keys, 1 }, IntPtr.Zero, v.Length * f);
        int ml = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, new long[] { keys, rows }, IntPtr.Zero, maskHalf.Length * sizeof(ushort));
        int sl = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, new long[] { heads }, IntPtr.Zero, sinks.Length * f);
        int fa = g.Op(GraphOp.FlashAttnExt, stackalloc[] { ql, kl, vl, ml, sl }, stackalloc long[] { 10 }, stackalloc[] { scale, 0f, 0f });
        g.Output(fa, (long)rows * heads * d);

        using var allocator = new CudaAllocator();
        using var executor = new CudaGraphExecutor(allocator);
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: false, reorder: false));
        Array kData = halfKeys ? kHalf : k;
        var data = valueIsKey ? new Array[] { q, kData, maskHalf, sinks } : new Array[] { q, kData, v, maskHalf, sinks };
        int[] leaves = valueIsKey ? new[] { ql, kl, ml, sl } : new[] { ql, kl, vl, ml, sl };
        var pins = Array.ConvertAll(data, a => GCHandle.Alloc(a, GCHandleType.Pinned));
        long fallbacks = CudaCpuFallback.ThreadCalls;
        try
        {
            Assert.True(plan.Run(leaves, Array.ConvertAll(pins, p => p.AddrOfPinnedObject()), Array.ConvertAll(data, a => (long)Buffer.ByteLength(a))),
                plan.LastError);
        }
        finally
        {
            foreach (GCHandle p in pins) p.Free();
        }
        Assert.Equal(fallbacks, CudaCpuFallback.ThreadCalls);
        Assert.Equal(1, executor.ListedSinkAttentions);

        // The reference: ggml's result [d, heads, rows]; the sink one more logit in each softmax, no value.
        float[] got = plan.Outputs[0];
        var scores = new double[keys];
        for (int r = 0; r < rows; r++)
            for (int h = 0; h < heads; h++)
            {
                double max = sinks[h];
                for (int j = 0; j < keys; j++)
                {
                    double s = 0;
                    for (int i = 0; i < d; i++) s += (double)q[(h * rows + r) * d + i] * k[j * d + i];
                    scores[j] = s * scale + mask[r * keys + j];
                    max = Math.Max(max, scores[j]);
                }
                double sum = Math.Exp(sinks[h] - max);
                for (int j = 0; j < keys; j++) sum += scores[j] = Math.Exp(scores[j] - max);
                for (int i = 0; i < d; i++)
                {
                    double o = 0;
                    for (int j = 0; j < keys; j++) o += scores[j] / sum * v[j * d + i];
                    float actual = got[(r * heads + h) * d + i];
                    Assert.True(Math.Abs(actual - o) <= 1e-5 + 1e-4 * Math.Abs(o), $"row {r} head {h} element {i}: {actual:R}, the reference {o:R}");
                }
            }
    }

    private static float[] Random(Random rng, int n)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);
        return a;
    }
}
