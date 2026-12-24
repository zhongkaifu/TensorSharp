// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// On Hopper and later ggml-cuda launches its kernels programmatically dependent (PDL): a kernel starts while the one before it
/// still runs and waits on the device for that kernel's results. A kernel that read an input ahead of the wait would compute from
/// memory the previous one has not written (upstream fixed two such races, ggml-org/llama.cpp#24030 and #33384), most often in a
/// captured CUDA graph, where the kernels follow each other without the host in between. Which loads end up ahead of the wait is the
/// CUDA compiler's choice, so on Blackwell a build keeps PDL on only if its compiler was checked (ggml_ops_cuda_launch_policy.h):
/// the machine code with eng/validation/cuda-pdl-scan.py, and the results here, with GGML_CUDA_PDL=1 where the build turns it off.
/// A decode step's chain, replayed as one captured graph, has to give the bits its kernels give when each is run and waited for alone.
/// </summary>
public sealed class GgmlCudaDependentLaunchTests
{
    private const int HeadDim = 256, Heads = 8, Hidden = HeadDim * Heads, Window = 256, Layers = 6, Replays = 48;
    private const float Epsilon = 1e-6f, Scale = 1f / 16f;

    private readonly ITestOutputHelper _output;

    public GgmlCudaDependentLaunchTests(ITestOutputHelper output) => _output = output;

    /// <summary>One query row: ggml-cuda's vector attention kernel (GQA ratio 1) and its tensor-core one (ratio 8).</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(8)]
    [InlineData(1)]
    public unsafe void ACapturedDecodeChainAnswersAsItsKernelsAlone(int kvHeads)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var rng = new Random(33384 + kvHeads);
        using var weights = new Weights(rng, kvHeads);
        try
        {
            using var chain = new GgmlGraph(64 * Layers, replayable: true);
            var x = new float[Hidden];
            var chained = new float[Hidden];
            int input = chain.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, 1], 0, 0);
            int stream = input;
            for (int l = 0; l < Layers; l++)
                stream = Residual(chain, weights, l, Attention(chain, weights, l, Product(chain, weights, l, Norm(chain, weights, l, stream))), stream);
            fixed (float* from = x, to = chained)
            {
                chain.Output(stream, (nint)to, Hidden * sizeof(float));
                nint[] data = [(nint)from];
                long[] bytes = [Hidden * sizeof(float)];
                for (int replay = 0; replay < Replays; replay++)
                {
                    for (int i = 0; i < Hidden; i++) x[i] = 2 * rng.NextSingle() - 1;
                    Assert.True(chain.Run([input], data, bytes), GgmlBasicOps.LastNativeError());
                    float[] alone = x;
                    for (int l = 0; l < Layers; l++)
                    {
                        int layer = l;
                        float[] normed = Alone((g, s) => Norm(g, weights, layer, s[0]), alone);
                        float[] query = Alone((g, s) => Product(g, weights, layer, s[0]), normed);
                        float[] attended = Alone((g, s) => Attention(g, weights, layer, s[0]), query);
                        alone = Alone((g, s) => Residual(g, weights, layer, s[0], s[1]), attended, alone);
                    }
                    Assert.True(MemoryMarshal.AsBytes(alone.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(chained.AsSpan())),
                        $"replay {replay}: the captured chain differs from its kernels run one at a time");
                }
            }
            _output.WriteLine($"{Layers} layers, {kvHeads} key heads: {Replays} replays bit-equal");
        }
        finally
        {
            weights.Release();
        }
    }

    private static int Norm(GgmlGraph g, Weights w, int l, int x)
        => g.Op(GgmlGraphOp.Mul, g.Op(GgmlGraphOp.RmsNorm, [x], [], [Epsilon]), g.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [Hidden], w.Gamma[l], Hidden * sizeof(float)));

    private static int Product(GgmlGraph g, Weights w, int l, int x)
        => g.Op(GgmlGraphOp.MulMat, g.Leaf(GgmlLeafRole.Weight, GgmlType.Q8_0, [Hidden, Hidden], w.Query[l], w.MatrixBytes), x);

    private static int Attention(GgmlGraph g, Weights w, int l, int query)
    {
        int q = g.Op(GgmlGraphOp.Reshape, [query], [HeadDim, 1, Heads, 1]);
        int k = g.Leaf(GgmlLeafRole.Weight, GgmlType.F16, [HeadDim, Window, w.KvHeads, 1], w.Keys[l], w.CacheBytes);
        int v = g.Leaf(GgmlLeafRole.Weight, GgmlType.F16, [HeadDim, Window, w.KvHeads, 1], w.Values[l], w.CacheBytes);
        int mask = g.Leaf(GgmlLeafRole.Weight, GgmlType.F16, [Window, 1, 1, 1], w.Mask, Window * sizeof(ushort));
        int attended = g.Op(GgmlGraphOp.FlashAttnExt, [q, k, v, mask], [10], [Scale]);
        return g.Op(GgmlGraphOp.Reshape, [attended], [Hidden, 1]);
    }

    private static int Residual(GgmlGraph g, Weights w, int l, int attended, int stream)
        => g.Op(GgmlGraphOp.Add, g.Op(GgmlGraphOp.MulMat, g.Leaf(GgmlLeafRole.Weight, GgmlType.Q8_0, [Hidden, Hidden], w.Output[l], w.MatrixBytes), attended), stream);

    /// <summary>One stage as a graph of its own: built, run and waited for.</summary>
    private static unsafe float[] Alone(Func<GgmlGraph, int[], int> stage, params float[][] inputs)
    {
        var result = new float[Hidden];
        using var graph = new GgmlGraph(64);
        var leaves = new int[inputs.Length];
        var data = new nint[inputs.Length];
        var bytes = new long[inputs.Length];
        var pins = new GCHandle[inputs.Length];
        try
        {
            for (int i = 0; i < inputs.Length; i++)
            {
                leaves[i] = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [Hidden, 1], 0, 0);
                pins[i] = GCHandle.Alloc(inputs[i], GCHandleType.Pinned);
                data[i] = pins[i].AddrOfPinnedObject();
                bytes[i] = Hidden * sizeof(float);
            }
            int output = stage(graph, leaves);
            fixed (float* to = result)
            {
                graph.Output(output, (nint)to, Hidden * sizeof(float));
                Assert.True(graph.Run(leaves, data, bytes), GgmlBasicOps.LastNativeError());
            }
            return result;
        }
        finally
        {
            foreach (GCHandle pin in pins)
                if (pin.IsAllocated) pin.Free();
        }
    }

    /// <summary>Six layers of random projections and caches, pinned for the graphs that bind them by address.</summary>
    private sealed class Weights : IDisposable
    {
        public readonly int KvHeads;
        public readonly nint[] Gamma = new nint[Layers], Query = new nint[Layers], Output = new nint[Layers], Keys = new nint[Layers], Values = new nint[Layers];
        public readonly nint Mask;
        public readonly long MatrixBytes = (long)Hidden * Hidden / 32 * 34;
        private readonly List<GCHandle> _pins = new();

        public long CacheBytes => (long)HeadDim * Window * KvHeads * sizeof(ushort);

        public Weights(Random rng, int kvHeads)
        {
            KvHeads = kvHeads;
            for (int l = 0; l < Layers; l++)
            {
                var gamma = new float[Hidden];
                for (int i = 0; i < Hidden; i++) gamma[i] = 0.6f + 0.8f * rng.NextSingle();
                Gamma[l] = Pin(gamma);
                Query[l] = Pin(Matrix(rng));
                Output[l] = Pin(Matrix(rng));
                Keys[l] = Pin(Cache(rng));
                Values[l] = Pin(Cache(rng));
            }
            var mask = new Half[Window];
            Array.Fill(mask, Half.NegativeInfinity, 200, Window - 200);
            Mask = Pin(mask);
        }

        /// <summary>Drops the device copies of the arrays about to be unpinned.</summary>
        public void Release()
        {
            foreach (GCHandle pin in _pins) GgmlBasicOps.InvalidateHostBuffer(pin.AddrOfPinnedObject());
        }

        public void Dispose()
        {
            foreach (GCHandle pin in _pins) pin.Free();
            _pins.Clear();
        }

        private nint Pin(Array values)
        {
            _pins.Add(GCHandle.Alloc(values, GCHandleType.Pinned));
            return _pins[^1].AddrOfPinnedObject();
        }

        private byte[] Matrix(Random rng)
        {
            var data = new byte[MatrixBytes];
            rng.NextBytes(data);
            for (long block = 0; block < data.Length; block += 34)
                BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan((int)block), BitConverter.HalfToUInt16Bits((Half)(0.0003f * (1 + block / 34 % 5))));
            return data;
        }

        private Half[] Cache(Random rng)
        {
            var cache = new Half[HeadDim * Window * KvHeads];
            for (int i = 0; i < cache.Length; i++) cache[i] = (Half)(2 * rng.NextSingle() - 1);
            return cache;
        }
    }
}
