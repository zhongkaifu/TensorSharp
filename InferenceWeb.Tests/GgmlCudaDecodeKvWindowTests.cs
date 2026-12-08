// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaDecodeKvWindowTests
{
    private const int HeadDim = 256, KvHeads = 2, Group = 8, Heads = KvHeads * Group;
    private const int Capacity = 1024, First = 256, Window = 256, Band = 37;
    private const float Scale = 1f / 16f;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(256)]
    [InlineData(128)]
    public unsafe void MaskedGqaDecodeWindowMatchesExplicitCopies(int valueDim)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var random = new Random(448);
        var q = new float[Heads * HeadDim];
        for (int i = 0; i < q.Length; i++) q[i] = 2 * random.NextSingle() - 1;
        var k = Cache(HeadDim, random);
        var v = Cache(valueDim, random);
        var mask = new Half[Window];
        var copiedOutput = new float[Heads * valueDim];
        var windowOutput = new float[copiedOutput.Length];

        using var copied = new GgmlGraph(64, replayable: true);
        using var windowed = new GgmlGraph(64, replayable: true);
        int[] copiedInputs = Build(copied, valueDim, explicitCopy: true, out int copiedResult);
        int[] windowInputs = Build(windowed, valueDim, explicitCopy: false, out int windowResult);
        long[] inputBytes = [q.LongLength * sizeof(float), k.LongLength * sizeof(ushort),
            v.LongLength * sizeof(ushort), mask.LongLength * sizeof(ushort)];

        fixed (float* query = q, outCopied = copiedOutput, outWindow = windowOutput)
        fixed (Half* keys = k, values = v, attentionMask = mask)
        {
            nint[] data = [(nint)query, (nint)keys, (nint)values, (nint)attentionMask];
            copied.Output(copiedResult, (nint)outCopied, copiedOutput.LongLength * sizeof(float));
            windowed.Output(windowResult, (nint)outWindow, windowOutput.LongLength * sizeof(float));
            foreach (int position in new[] { First + 3, First + 46, First + 149, First + Window - 1 })
            {
                int from = Math.Max(First, position - Band + 1);
                Array.Fill(mask, Half.NegativeInfinity);
                Array.Fill(mask, (Half)0f, from - First, position - from + 1);
                Assert.True(copied.Run(copiedInputs, data, inputBytes), GgmlBasicOps.LastNativeError());
                Assert.True(windowed.Run(windowInputs, data, inputBytes), GgmlBasicOps.LastNativeError());

                float[] expected = Reference(q, k, v, valueDim, from, position);
                for (int i = 0; i < expected.Length; i++)
                {
                    Assert.True(MathF.Abs(expected[i] - windowOutput[i]) <= 1e-3f,
                        $"Position {position}, value {i}: expected {expected[i]:R}, got {windowOutput[i]:R}");
                    Assert.True(MathF.Abs(copiedOutput[i] - windowOutput[i]) <= 1e-5f,
                        $"Position {position}, value {i}: copied {copiedOutput[i]:R}, window {windowOutput[i]:R}");
                }
            }
        }

        // The graphs differ only by the two K/V window copies. An unsupported value dimension must retain both.
        string copyMode = Environment.GetEnvironmentVariable("TS_KV_FATTN_COPY");
        bool bypass = copyMode?.StartsWith('0') == true || (valueDim == HeadDim && copyMode != "force");
        Assert.Equal(bypass ? 2L : 0L, copied.Census()[1] - windowed.Census()[1]);
    }

    private static int[] Build(GgmlGraph graph, int valueDim, bool explicitCopy, out int output)
    {
        int Input(int type, long bytes, params long[] shape) => graph.Leaf(GgmlLeafRole.Input, type, shape, nint.Zero, bytes);
        int q = Input(GgmlType.F32, HeadDim * Heads * sizeof(float), HeadDim, 1, Heads, 1);
        int k = Input(GgmlType.F16, HeadDim * Capacity * KvHeads * sizeof(ushort), HeadDim, Capacity, KvHeads, 1);
        int v = Input(GgmlType.F16, valueDim * Capacity * KvHeads * sizeof(ushort), valueDim, Capacity, KvHeads, 1);
        int mask = Input(GgmlType.F16, Window * sizeof(ushort), Window, 1, 1, 1);
        int CacheWindow(int cache, int dim)
        {
            if (!explicitCopy)
            {
                // Leave GQA unknown to the window producer so it emits a conservative copy even on Turing/Ampere.
                // The attention consumer can prove the actual ratio and mask shape.
                return graph.Op(GgmlGraphOp.KvWindow, stackalloc[] { cache },
                    stackalloc long[] { dim, Capacity, KvHeads, First, Window, GgmlType.F16, 1, 0 });
            }
            long rowBytes = dim * sizeof(ushort);
            int raw = graph.Op(GgmlGraphOp.View, stackalloc[] { cache },
                stackalloc long[] { 3, dim, Window, KvHeads, 1, rowBytes, rowBytes * Capacity, 0, rowBytes * First });
            return graph.Op(GgmlGraphOp.Cont, raw);
        }
        output = graph.Op(GgmlGraphOp.FlashAttnExt, stackalloc[] { q, CacheWindow(k, HeadDim), CacheWindow(v, valueDim), mask },
            stackalloc long[] { 10 }, stackalloc[] { Scale });
        return [q, k, v, mask];
    }

    private static Half[] Cache(int dim, Random random)
    {
        var cache = new Half[KvHeads * Capacity * dim];
        for (int i = 0; i < cache.Length; i++) cache[i] = (Half)(2 * random.NextSingle() - 1);
        return cache;
    }

    private static float[] Reference(float[] q, Half[] k, Half[] v, int valueDim, int from, int position)
    {
        var output = new float[Heads * valueDim];
        var scores = new double[position - from + 1];
        for (int h = 0; h < Heads; h++)
        {
            int kvHead = h / Group;
            double max = double.NegativeInfinity;
            for (int t = from; t <= position; t++)
            {
                double dot = 0;
                int key = (kvHead * Capacity + t) * HeadDim;
                for (int d = 0; d < HeadDim; d++) dot += (double)q[h * HeadDim + d] * (float)k[key + d];
                scores[t - from] = dot * Scale;
                max = Math.Max(max, scores[t - from]);
            }
            double denominator = 0;
            for (int i = 0; i < scores.Length; i++) denominator += scores[i] = Math.Exp(scores[i] - max);
            for (int d = 0; d < valueDim; d++)
            {
                double weighted = 0;
                for (int t = from; t <= position; t++) weighted += scores[t - from] * (float)v[(kvHead * Capacity + t) * valueDim + d];
                output[h * valueDim + d] = (float)(weighted / denominator);
            }
        }
        return output;
    }
}
