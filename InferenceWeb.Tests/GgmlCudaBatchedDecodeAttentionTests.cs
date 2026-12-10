// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaBatchedDecodeAttentionTests
{
    private const int Dim = 256, Heads = 16, KvHeads = 2, OutputRow = Dim * Heads;
    private const float Scale = 1f / 16f;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(16)]
    public void IndependentMaskedWindowsMatchSeparateAttention(int sequences)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var graph = new GgmlGraph(512, replayable: true);
        var random = new Random(448);
        var query = new float[OutputRow * sequences];
        for (int i = 0; i < query.Length; i++) query[i] = random.NextSingle() - 0.5f;
        var slots = new Slot[sequences];
        var outputs = new float[query.Length];
        var reference = new float[query.Length];
        var pins = new List<GCHandle>();
        var stateKeys = new List<nint>();
        nint Pin(Array values)
        {
            GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(pin);
            return pin.AddrOfPinnedObject();
        }
        try
        {
            int q = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Dim, Heads, sequences], nint.Zero, 0);
            var operands = new int[1 + 3 * sequences];
            var inputs = new int[1 + sequences];
            var data = new nint[inputs.Length];
            var bytes = new long[inputs.Length];
            operands[0] = inputs[0] = q;
            data[0] = Pin(query);
            bytes[0] = query.LongLength * sizeof(float);
            for (int s = 0; s < sequences; s++)
            {
                int keys = s % 2 == 0 ? 256 : 512;
                int first = 7 + s * 13, capacity = 1024 + s * 16;
                Half[] k = Cache(capacity, random), v = Cache(capacity, random), mask = new Half[keys];
                slots[s] = new Slot(first, capacity, k, v, mask);
                int AddWindow(Half[] cache)
                {
                    nint key = Pin(cache);
                    stateKeys.Add(key);
                    int state = graph.Leaf(GgmlLeafRole.State, GgmlType.F16, [Dim, capacity, KvHeads],
                        key, cache.LongLength * sizeof(ushort));
                    return graph.Op(GgmlGraphOp.KvWindow, [state], [Dim, capacity, KvHeads, first, keys, GgmlType.F16, 1, 0]);
                }
                operands[1 + 3 * s] = AddWindow(k);
                operands[2 + 3 * s] = AddWindow(v);
                operands[3 + 3 * s] = inputs[1 + s] = graph.Leaf(GgmlLeafRole.Input, GgmlType.F16, [keys], nint.Zero, 0);
                data[1 + s] = Pin(mask);
                bytes[1 + s] = mask.LongLength * sizeof(ushort);
            }

            int SeparateAttention()
            {
                int joined = -1;
                int widthBytes = Dim * sizeof(float);
                for (int s = 0; s < sequences; s++)
                {
                    int row = graph.Op(GgmlGraphOp.View, [q], [3, Dim, 1, Heads, 1, widthBytes, widthBytes, 0, s * OutputRow * sizeof(float)]);
                    int y = graph.Op(GgmlGraphOp.FlashAttnExt, [row, operands[1 + 3 * s], operands[2 + 3 * s], operands[3 + 3 * s]],
                        [10], [Scale]);
                    y = graph.Op(GgmlGraphOp.Reshape, [y], [OutputRow, 1]);
                    joined = joined < 0 ? y : graph.Op(GgmlGraphOp.Concat, [joined, y], [1]);
                }
                return joined;
            }
            bool served = graph.FusedBegin((int)GraphFusion.BatchedDenseDecodeAttention, operands, [], [Scale]);
            int batched = SeparateAttention();
            graph.FusedEnd([batched]);
            int separate = SeparateAttention();
            Assert.Equal(Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_DENSE_DECODE_ATTENTION") == "1"
                || Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_DECODE_ATTN") == "1", served);
            graph.Output(batched, Pin(outputs), bytes[0]);
            graph.Output(separate, Pin(reference), bytes[0]);
            for (int step = 0; step < 3; step++)
            {
                for (int s = 0; s < sequences; s++)
                {
                    Half[] mask = slots[s].Mask;
                    int from = 1 + 3 * s, to = from + 17 + step * (9 + s * 3);
                    Array.Fill(mask, Half.NegativeInfinity);
                    for (int t = from; t <= to; t++)
                        if (t % 7 != 0) mask[t] = (Half)(t % 3 == 0 ? -0.125f : 0f);
                }
                Assert.True(graph.Run(inputs, data, bytes), GgmlBasicOps.LastNativeError());
                for (int s = 0; s < sequences; s++)
                {
                    float[] expected = DenseReference(query, s, slots[s]);
                    ReadOnlySpan<float> actual = outputs.AsSpan(s * OutputRow, OutputRow);
                    float ggmlError = MaxError(actual, reference.AsSpan(s * OutputRow, OutputRow));
                    float oracleError = MaxError(actual, expected);
                    Assert.True(ggmlError <= 1e-3f && oracleError <= 1e-3f,
                        $"Slot {s}, replay {step}: max error {ggmlError:E3} against ggml, {oracleError:E3} against scalar attention.");
                }
            }
        }
        finally
        {
            graph.Dispose();
            foreach (nint key in stateKeys) GgmlBasicOps.InvalidateHostBuffer(key);
            foreach (GCHandle pin in pins) pin.Free();
        }
    }

    private sealed record Slot(int First, int Capacity, Half[] K, Half[] V, Half[] Mask);

    private static Half[] Cache(int capacity, Random random)
    {
        var values = new Half[capacity * KvHeads * Dim];
        for (int i = 0; i < values.Length; i++) values[i] = (Half)(random.NextSingle() - 0.5f);
        return values;
    }

    private static float MaxError(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float max = 0f;
        for (int i = 0; i < a.Length; i++) max = MathF.Max(max, MathF.Abs(a[i] - b[i]));
        return max;
    }

    private static float[] DenseReference(float[] q, int sequence, Slot slot)
    {
        var result = new float[OutputRow];
        for (int h = 0; h < Heads; h++)
        {
            int kvBase = ((h / (Heads / KvHeads)) * slot.Capacity + slot.First) * Dim;
            var numerator = new double[Dim];
            double denominator = 0;
            for (int t = 0; t < slot.Mask.Length; t++)
            {
                float bias = (float)slot.Mask[t];
                if (float.IsNegativeInfinity(bias)) continue;
                double dot = 0;
                for (int d = 0; d < Dim; d++)
                    dot += (double)q[sequence * OutputRow + h * Dim + d] * (float)slot.K[kvBase + t * Dim + d];
                double weight = Math.Exp(dot * Scale + bias);  // the fixture's bounded scores keep this sum in range
                denominator += weight;
                for (int d = 0; d < Dim; d++) numerator[d] += weight * (float)slot.V[kvBase + t * Dim + d];
            }
            for (int d = 0; d < Dim; d++) result[h * Dim + d] = (float)(numerator[d] / denominator);
        }
        return result;
    }
}
