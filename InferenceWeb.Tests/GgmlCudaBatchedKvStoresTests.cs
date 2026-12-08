// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using Xunit;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaBatchedKvStoresTests
{
    private const int Dim = 256, Heads = 2, Width = Dim * Heads;

    private static bool BatchedStoresEnabled
        => Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_DECODE_KV_STORES") == "1"
            || Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_KV_STORES") == "1";

    [GgmlFact(BackendType.GgmlCpu)]
    public void FourQueryHeadsKeepIndependentSlotsOnGgmlCpu() => VerifySharedDecoder(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlCuda)]
    public void FourQueryHeadsCanBatchKvStoresWithoutBatchedAttention() => VerifySharedDecoder(BackendType.GgmlCuda);

    private static void VerifySharedDecoder(BackendType backend)
    {
        using var cacheFormat = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
        string directory = Directory.CreateTempSubdirectory("ts-kv-store-").FullName;
        try
        {
            var builder = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", KeyLength = Dim };
            string model = builder.Write(Path.Combine(directory, "mistral3.gguf"));
            var executor = GgmlGraphExecutor.For(backend == BackendType.GgmlCuda ? GgmlBackendType.Cuda : GgmlBackendType.Cpu);
            long served = executor.BatchedDecodeKvStoresServed;
            bool expectBatchedStores = backend == BackendType.GgmlCuda && BatchedStoresEnabled;
            Assert.Equal(expectBatchedStores, executor.TakesBatchedDecodeKvStores(3, Dim, Dim, Heads, GraphFormat.F16));
            Assert.False(executor.TakesBatchedDenseDecodeAttention(3, Dim, Dim, DenseDecoderSyntheticModelBuilder.NumHeads,
                Heads, GraphFormat.F16));

            SlotParity.AssertBatchedSlotsMatchAlone(() => new Mistral3Model(model, backend), 5e-3,
                $"{backend} Mistral3 4Q/2KV F16 stores");
            Assert.Equal(expectBatchedStores, executor.BatchedDecodeKvStoresServed > served);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(16)]
    public void ReplayedStoresWriteOnlyTheirOwnF16CacheRows(int sequences)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var graph = new GgmlGraph(512, replayable: true);
        var pins = new List<GCHandle>();
        var stateKeys = new List<nint>();
        nint Pin(Array values)
        {
            GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(handle);
            return handle.AddrOfPinnedObject();
        }
        try
        {
            var k = new float[Width * sequences];
            var v = new float[k.Length];
            var slots = new Slot[sequences];
            var nodes = new int[2 + 3 * sequences];
            var inputs = new int[2 + sequences];
            var data = new nint[inputs.Length];
            var bytes = new long[inputs.Length];
            inputs[0] = nodes[0] = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Dim, Heads, sequences], nint.Zero, 0);
            inputs[1] = nodes[1] = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Dim, Heads, sequences], nint.Zero, 0);
            data[0] = Pin(k); data[1] = Pin(v);
            bytes[0] = bytes[1] = k.LongLength * sizeof(float);
            for (int s = 0; s < slots.Length; s++)
            {
                var slot = new Slot(18 + s);
                slots[s] = slot;
                int AddCache(float initial)
                {
                    var seed = new Half[slot.Capacity * Width];
                    Array.Fill(seed, (Half)initial);
                    nint key = Pin(seed);
                    stateKeys.Add(key);
                    return graph.Leaf(GgmlLeafRole.State, GgmlType.F16, [Dim, slot.Capacity, Heads],
                        key, seed.LongLength * sizeof(ushort));
                }
                nodes[2 + 3 * s] = AddCache(0.25f);
                nodes[3 + 3 * s] = AddCache(-0.5f);
                nodes[4 + 3 * s] = inputs[2 + s] = graph.Leaf(GgmlLeafRole.Input, GgmlType.I64, [1], nint.Zero, 0);
                data[2 + s] = Pin(slot.Row);
                bytes[2 + s] = sizeof(long);
            }

            bool served = graph.FusedBegin((int)GraphFusion.BatchedDecodeKvStores, nodes, [], []);
            int effect = -1;
            for (int s = 0; s < sequences; s++)
            {
                int RowAt(int projected) => graph.Op(GgmlGraphOp.View, [projected], [3, Dim, 1, Heads, 1,
                    Dim * sizeof(float), Dim * sizeof(float), 0, s * Width * sizeof(float)]);
                graph.Effect(graph.Op(GgmlGraphOp.SetRows, nodes[2 + 3 * s], RowAt(nodes[0]), inputs[2 + s]));
                effect = graph.Op(GgmlGraphOp.SetRows, nodes[3 + 3 * s], RowAt(nodes[1]), inputs[2 + s]);
                if (s + 1 < sequences) graph.Effect(effect);
            }
            graph.FusedEnd([effect]);
            graph.Effect(effect);
            Assert.Equal(BatchedStoresEnabled, served);

            for (int s = 0; s < slots.Length; s++)
            {
                long length = slots[s].K.LongLength * sizeof(float);
                graph.Output(graph.Op(GgmlGraphOp.Cast, [nodes[2 + 3 * s]], [GgmlType.F32]), Pin(slots[s].K), length);
                graph.Output(graph.Op(GgmlGraphOp.Cast, [nodes[3 + 3 * s]], [GgmlType.F32]), Pin(slots[s].V), length);
            }
            var random = new Random(102);
            foreach (int offset in new[] { 1, 4, 8, 4 })
            {
                for (int s = 0; s < sequences; s++)
                {
                    Slot slot = slots[s];
                    slot.Row[0] = s + offset;
                    for (int i = 0; i < Width; i++)
                    {
                        int src = s * Width + i;
                        k[src] = 2f * random.NextSingle() - 1f;
                        v[src] = 2f * random.NextSingle() - 1f;
                        int dst = (i / Dim * slot.Capacity + (int)slot.Row[0]) * Dim + i % Dim;
                        slot.ExpectedK[dst] = (float)(Half)k[src];
                        slot.ExpectedV[dst] = (float)(Half)v[src];
                    }
                }
                Assert.True(graph.Run(inputs, data, bytes), GgmlBasicOps.LastNativeError());
                for (int s = 0; s < sequences; s++)
                {
                    Slot slot = slots[s];
                    Assert.True(slot.K.AsSpan().SequenceEqual(slot.ExpectedK), $"K cache differs for slot {s}, offset {offset}.");
                    Assert.True(slot.V.AsSpan().SequenceEqual(slot.ExpectedV), $"V cache differs for slot {s}, offset {offset}.");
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
        public Slot(int capacity)
        {
            Capacity = capacity;
            K = new float[capacity * Width];
            V = new float[K.Length];
            ExpectedK = new float[K.Length];
            ExpectedV = new float[K.Length];
            Array.Fill(ExpectedK, 0.25f);
            Array.Fill(ExpectedV, -0.5f);
        }

        public readonly int Capacity;
        public readonly long[] Row = new long[1];
        public readonly float[] K, V, ExpectedK, ExpectedV;
    }
}
