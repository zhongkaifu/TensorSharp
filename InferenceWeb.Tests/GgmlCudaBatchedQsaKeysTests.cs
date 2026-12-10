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

public sealed class GgmlCudaBatchedQsaKeysTests
{
    private const int Dim = 128, CacheWidth = 2 * Dim, Capacity = 48, Ratio = 4, RotaryDims = 64;
    private const float Epsilon = 1e-6f, FrequencyBase = 10000000f, FrequencyScale = 0.75f, AttentionFactor = 1.1f;

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(16)]
    public void PackedQsaWritesMatchGgmlPoolingOnReplayedPositions(int sequences)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var graph = new GgmlGraph(1024, replayable: true);
        var random = new Random(448);
        var pins = new List<GCHandle>();
        var stateKeys = new List<nint>();
        var inputs = new List<int>();
        var data = new List<nint>();
        var bytes = new List<long>();
        nint Pin(Array values)
        {
            GCHandle pin = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(pin);
            return pin.AddrOfPinnedObject();
        }
        int Input(Array values, int type, int elementBytes, params long[] shape)
        {
            int node = graph.Leaf(GgmlLeafRole.Input, type, shape, nint.Zero, 0);
            inputs.Add(node);
            data.Add(Pin(values));
            bytes.Add(values.LongLength * elementBytes);
            return node;
        }
        int State(Half[] seed)
        {
            nint key = Pin((Half[])seed.Clone());
            stateKeys.Add(key);
            return graph.Leaf(GgmlLeafRole.State, GgmlType.F16, [CacheWidth, Capacity], key, seed.LongLength * sizeof(ushort));
        }
        try
        {
            var raw = new float[Dim * sequences];
            var weights = new float[Dim];
            for (int i = 0; i < Dim; i++) weights[i] = 0.75f + random.NextSingle();
            int rawInput = Input(raw, GgmlType.F32, sizeof(float), Dim, sequences);
            int norm = Input(weights, GgmlType.F32, sizeof(float), Dim);
            var slots = new Slot[sequences];
            var region = new int[2 + 3 * sequences];
            region[0] = rawInput;
            region[1] = norm;
            for (int s = 0; s < sequences; s++)
            {
                var slot = new Slot();
                var seed = new Half[CacheWidth * Capacity];
                for (int i = 0; i < seed.Length; i++) seed[i] = (Half)(random.NextSingle() - 0.5f);
                slot.Candidate = State(seed);
                slot.Baseline = State(seed);
                slot.Write = Input(slot.WriteRow, GgmlType.I64, sizeof(long), 1);
                slot.Rope = Input(slot.Position, GgmlType.I32, sizeof(int), 1);
                slot.Members = Input(slot.MemberRows, GgmlType.I32, sizeof(int), Ratio);
                slot.Last = Input(slot.LastRow, GgmlType.I64, sizeof(long), 1);
                slots[s] = slot;
                region[2 + 3 * s] = slot.Candidate;
                region[3 + 3 * s] = slot.Write;
                region[4 + 3 * s] = slot.Rope;
            }

            int View(int source, long width, long rows, long rowStride, long offset)
                => graph.Op(GgmlGraphOp.View, [source], [2, width, rows, 1, 1, rowStride, 0, 0, offset]);

            int WriteKeys(Slot slot, int cache, int sequence)
            {
                int row = View(rawInput, Dim, 1, Dim * sizeof(float), sequence * Dim * sizeof(float));
                int zeros = graph.Op(GgmlGraphOp.Scale, [row], [], [0f]);
                int rawWithZeroPool = graph.Op(GgmlGraphOp.Concat, [row, zeros], [0]);
                graph.Effect(graph.Op(GgmlGraphOp.SetRows, cache, rawWithZeroPool, slot.Write));

                int rawCache = View(cache, Dim, Capacity, CacheWidth * sizeof(ushort), 0);
                int gathered = graph.Op(GgmlGraphOp.GetRows, rawCache, slot.Members);
                int Member(int m) => View(gathered, Dim, 1, Dim * sizeof(float), m * Dim * sizeof(float));
                int sum = graph.Op(GgmlGraphOp.Cont, Member(0));
                for (int i = 1; i < Ratio; i++) sum = graph.Op(GgmlGraphOp.Add, sum, Member(i));
                int mean = graph.Op(GgmlGraphOp.Scale, [sum], [], [1f / Ratio]);
                int normalized = graph.Op(GgmlGraphOp.RmsNorm, [mean], [], [Epsilon]);
                int weighted = graph.Op(GgmlGraphOp.Mul, normalized, norm);
                int rotated = graph.Op(GgmlGraphOp.RopeExt, [weighted, slot.Rope], [RotaryDims, 2, 32768],
                    [FrequencyBase, FrequencyScale, 0f, AttentionFactor, 32f, 1f]);
                int pair = graph.Op(GgmlGraphOp.Concat, [Member(Ratio - 1), rotated], [0]);
                return graph.Op(GgmlGraphOp.SetRows, cache, pair, slot.Last);
            }

            bool served = graph.FusedBegin((int)GraphFusion.BatchedQsaKeys, region, [RotaryDims],
                [Epsilon, FrequencyBase, FrequencyScale, AttentionFactor]);
            int effect = -1;
            for (int s = 0; s < sequences; s++)
            {
                effect = WriteKeys(slots[s], slots[s].Candidate, s);
                if (s + 1 < sequences) graph.Effect(effect);
            }
            graph.FusedEnd([effect]);
            graph.Effect(effect);
            for (int s = 0; s < sequences; s++) graph.Effect(WriteKeys(slots[s], slots[s].Baseline, s));
            Assert.Equal(Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_QSA_KEYS") == "1", served);

            foreach (Slot slot in slots)
            {
                long size = slot.Actual.LongLength * sizeof(float);
                graph.Output(graph.Op(GgmlGraphOp.Cast, [slot.Candidate], [GgmlType.F32]), Pin(slot.Actual), size);
                graph.Output(graph.Op(GgmlGraphOp.Cast, [slot.Baseline], [GgmlType.F32]), Pin(slot.Expected), size);
            }
            for (int step = 0; step < 6; step++)
            {
                for (int s = 0; s < sequences; s++)
                {
                    Slot slot = slots[s];
                    int p = 3 + s % Ratio + step;
                    int first = ((p + 1) / Ratio - 1) * Ratio;
                    slot.WriteRow[0] = p;
                    slot.LastRow[0] = first + Ratio - 1;
                    slot.Position[0] = first + s * 4073;
                    for (int i = 0; i < Ratio; i++) slot.MemberRows[i] = first + i;
                    for (int i = 0; i < Dim; i++) raw[s * Dim + i] = random.NextSingle() - 0.5f;
                }
                Assert.True(graph.Run(inputs.ToArray(), data.ToArray(), bytes.ToArray()), GgmlBasicOps.LastNativeError());
                for (int s = 0; s < sequences; s++)
                {
                    Slot slot = slots[s];
                    int row = (int)slot.WriteRow[0] * CacheWidth;
                    float pooledError = 0f;
                    for (int i = 0; i < Dim; i++)
                    {
                        Assert.Equal((float)(Half)raw[s * Dim + i], slot.Actual[row + i]);
                        if (slot.WriteRow[0] != slot.LastRow[0]) Assert.Equal(0f, slot.Actual[row + Dim + i]);
                    }
                    for (int i = 0; i < slot.Actual.Length; i++)
                        pooledError = MathF.Max(pooledError, MathF.Abs(slot.Expected[i] - slot.Actual[i]));
                    Assert.True(pooledError <= 0.002f, $"Slot {s}, replay {step}: indexer cache max error {pooledError:E3}.");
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

    private sealed class Slot
    {
        public readonly long[] WriteRow = new long[1];
        public readonly long[] LastRow = new long[1];
        public readonly int[] Position = new int[1];
        public readonly int[] MemberRows = new int[Ratio];
        public readonly float[] Actual = new float[CacheWidth * Capacity];
        public readonly float[] Expected = new float[CacheWidth * Capacity];
        public int Candidate, Baseline, Write, Rope, Members, Last;
    }
}
