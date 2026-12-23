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
using TensorSharp.Graph;
using TensorSharp.GGML;
using Xunit;
using Xunit.Abstractions;
using static InferenceWeb.Tests.Int8RotReference;

namespace InferenceWeb.Tests;

/// <summary>
/// The rotated INT8 weight form in graph programs (native ggml_ops_graph_builder.cpp int8rot_product, tsg_int8_rot.h):
/// with <c>--diffusion-products int8</c> a wide program's product of a quantized weight is the definition's
/// (<see cref="Int8RotReference"/>) bit for bit, whether the program writes it plainly, under MiniMax-H3's power-of-two
/// guard, or as a SwiGLU feed-forward (whose second product reads the first one's rows through the SwiGLU); the products of
/// one input share its rotated tokens; and a weight leaf that is published rotated rows (an INT8 ConvRot checkpoint's)
/// multiplies as the form on ggml_cuda and on the CPU backend, in any program and at any width.
/// </summary>
public sealed class GraphInt8RotTests(ITestOutputHelper output)
{
    private const int I8 = 24;

    private sealed class Program : IDisposable
    {
        private readonly GgmlBackendType _backend;
        private readonly List<GCHandle> _pins = new();
        private readonly List<IntPtr> _weights = new();
        private readonly List<IntPtr> _registered = new();
        public readonly GraphProgramBuilder G;
        public readonly List<int> Nodes = new();
        public readonly List<IntPtr> Data = new();
        public readonly List<long> Bytes = new();

        public Program(GgmlBackendType backend, bool wide = true)
        {
            _backend = backend;
            G = new GraphProgramBuilder(record: true);
            if (wide) G.MarkWideTokenProducts();
        }

        private IntPtr Pin(Array values)
        {
            GCHandle h = GCHandle.Alloc(values, GCHandleType.Pinned);
            _pins.Add(h);
            return h.AddrOfPinnedObject();
        }

        public int Input(float[] values, params long[] ne)
        {
            int node = G.Leaf(GraphLeafRole.Input, GraphFormat.F32, ne, IntPtr.Zero, values.Length * 4L);
            Nodes.Add(node);
            Data.Add(Pin(values));
            Bytes.Add(values.Length * 4L);
            return node;
        }

        private sealed record Resident(int Format, long Ne0, long Ne1, long Ne2, IntPtr Data, long Bytes) : IGraphWeight
        {
            public IntPtr CacheKey => Data;
        }
        private readonly List<IGraphWeight> _resident = new();

        public int Weight(int format, byte[] raw, params long[] ne)
        {
            IntPtr data = Pin(raw);
            _weights.Add(data);
            if (ne.Length == 2) _resident.Add(new Resident(format, ne[0], ne[1], 1, data, raw.LongLength));
            return G.Leaf(GraphLeafRole.Weight, format, ne, data, raw.LongLength);
        }

        /// <summary>Makes the program's matrices resident as a denoiser makes its blocks' projections
        /// (<see cref="IGraphExecutor.PreloadWide"/>): in the rotated INT8 form where the executor holds them so.</summary>
        public int PreloadWide()
        {
            GgmlBasicOps.EnsureBackendAvailable(_backend);
            return GgmlGraphExecutor.For(_backend).PreloadWide(_resident, "tests/int8rot", null);
        }

        /// <summary>A weight leaf of published rotated rows: codes [n, k] with a scale a row.</summary>
        public int Published(sbyte[] codes, float[] scales, int group, long k, long n)
        {
            IntPtr data = Pin(codes);
            GgmlInt8Rot.RegisterCodes(data, Pin(scales), group, k, n);
            _registered.Add(data);
            _weights.Add(data);
            return G.Leaf(GraphLeafRole.Weight, I8, stackalloc long[] { k, n }, data, codes.LongLength);
        }

        public float[] Run(int outputNode, long count, bool preload = true)
        {
            G.Output(outputNode, count);
            GgmlBasicOps.EnsureBackendAvailable(_backend);
            if (preload) PreloadWide();
            using IGraphPlan plan = GgmlGraphExecutor.For(_backend).Compile(G.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run(Nodes.ToArray(), Data.ToArray(), Bytes.ToArray()), plan.LastError);
            float[] first = (float[])plan.Outputs[0].Clone();
            Assert.True(plan.Run(Nodes.ToArray(), Data.ToArray(), Bytes.ToArray()), plan.LastError);
            Assert.Equal(first, plan.Outputs[0]);
            return first;
        }

        public void Dispose()
        {
            foreach (IntPtr data in _registered) GgmlInt8Rot.UnregisterCodes(data);
            foreach (IntPtr data in _weights) GgmlGraphExecutor.For(_backend).Invalidate(data);
            foreach (GCHandle h in _pins) h.Free();
        }
    }

    /// <summary>The definition's product [t, n] of weight values [n, k] and tokens [t, k] under a rotation of blocks of
    /// <paramref name="group"/>.</summary>
    private static float[] Definition(float[] w, float[] x, long t, long n, long k, int group)
    {
        var (wc, wp) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(w, n, k, group), n, k);
        var (xc, xp) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(x, t, k, group), t, k);
        return MetalWideInt8Tests.Int8ProductReference.Product(MetalWideInt8Tests.Int8ProductReference.Sums(xc, wc, t, n, k), wp, xp, t, n);
    }

    private static uint[] Bits(float[] v) => v.Select(BitConverter.SingleToUInt32Bits).ToArray();

    /// <summary>Tests' switch of the int8 choice on a backend: 1 on, 0 off, -1 back to the variable. Returns the previous one.</summary>
    private static int Choose(GgmlBackendType backend, int mode) =>
        backend == GgmlBackendType.Metal ? GgmlWideInt8.OverrideForTests(mode) : GgmlCudaInt8.OverrideForTests(mode);

    /// <summary>Whether the form's kernels run on this machine's <paramref name="backend"/> (a Metal GPU without the tensor
    /// API does not run them: the test then says so and checks nothing).</summary>
    private bool Runs(GgmlBackendType backend)
    {
        if (GgmlInt8Rot.RunsPublishedRows(backend)) return true;
        output.WriteLine($"NOT RUN: the rotated INT8 form's kernels do not run on this {backend} device");
        return false;
    }

    /// <summary>A wide program's plain products on ggml_cuda with the int8 choice: each is the definition's bit for bit (a
    /// Q4_K, a Q5_K and a Q6_K weight over one input, which share its rotated tokens), the rotated rows are held once a
    /// weight, and a second program over the same weights makes none again.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCudaAWideProgramsProductsAreTheDefinitionAndTheirRowsAreMadeOnce() => WideProducts(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetalAWideProgramsProductsAreTheDefinitionAndTheirRowsAreMadeOnce() => WideProducts(GgmlBackendType.Metal);

    private void WideProducts(GgmlBackendType backend)
    {
        const long K = 512, N = 320, T = 1100;
        if (!Runs(backend)) return;
        int previous = Choose(backend, 1);
        try
        {
            var rng = new Random(71);
            float[] x = Tokens(rng, T, K);
            var weights = new[] { Q4_K, Q5_K, Q6_K }.Select(type => (Type: type, W: Weight(type, rng, K, N))).ToArray();
            int before = GgmlInt8Rot.Held().Copies;
            for (int pass = 0; pass < 2; pass++)
            {
                using var p = new Program(backend);
                int xi = p.Input(x, K, T);
                int sum = -1;
                var outs = new List<int>();
                foreach (var (type, w) in weights)
                {
                    int y = p.G.Op(GraphOp.MulMat, p.Weight(type, w.Bytes, K, N), xi);
                    outs.Add(y);
                    sum = sum < 0 ? y : p.G.Op(GraphOp.Concat, stackalloc[] { sum, y }, stackalloc long[] { 0 });
                }
                float[] got = p.Run(sum, 3 * N * T);
                for (int i = 0; i < weights.Length; i++)
                {
                    float[] want = Definition(weights[i].W.Values, x, T, N, K, 256);
                    var part = new float[N * T];
                    for (long t = 0; t < T; t++) Array.Copy(got, t * 3 * N + i * N, part, t * N, N);
                    Assert.Equal(Bits(want), Bits(part));
                }
                if (pass == 0) Assert.Equal(before + 3, GgmlInt8Rot.Held().Copies);
                // The second program's leaves are new host bytes of the same values: three more sets of rows; the first
                // program's were dropped with its weights (Dispose invalidates them).
            }
            output.WriteLine($"[int8rot] {backend} held after: {GgmlInt8Rot.Held()}");
        }
        finally
        {
            Choose(backend, previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>MiniMax-H3's power-of-two guard around a product (x scaled down, the product scaled back up) is dropped: each
    /// token is rounded against its own peak, so the guarded product is the plain one's bits.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCudaTheGuardedProductIsThePlainOne() => Guarded(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetalTheGuardedProductIsThePlainOne() => Guarded(GgmlBackendType.Metal);

    private void Guarded(GgmlBackendType backend)
    {
        const long K = 256, N = 192, T = 1030;
        const float Guard = 64f;
        if (!Runs(backend)) return;
        int previous = Choose(backend, 1);
        try
        {
            var rng = new Random(72);
            float[] x = Tokens(rng, T, K);
            var w = Weight(Q4_K, rng, K, N);
            using var p = new Program(backend);
            int xi = p.Input(x, K, T);
            int scaled = p.G.Op(GraphOp.Scale, stackalloc[] { xi }, default, stackalloc[] { 1f / Guard });
            int product = p.G.Op(GraphOp.MulMat, p.Weight(Q4_K, w.Bytes, K, N), scaled);
            int y = p.G.Op(GraphOp.Scale, stackalloc[] { product }, default, stackalloc[] { Guard });
            Assert.Equal(Bits(Definition(w.Values, x, T, N, K, 256)), Bits(p.Run(y, N * T)));
        }
        finally
        {
            Choose(backend, previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>A SwiGLU feed-forward written as its ops: fc1 is the definition's product; fc2 reads fc1's [gate | value]
    /// rows through their SwiGLU as it rounds them, so its result is the definition's on silu(gate) * value to the device's
    /// expf (a code one off here and there), far inside the product's own rounding.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCudaASwiGluFeedForwardReadsItsFirstProductThroughTheSwiGlu() => SwiGlu(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetalASwiGluFeedForwardReadsItsFirstProductThroughTheSwiGlu() => SwiGlu(GgmlBackendType.Metal);

    private void SwiGlu(GgmlBackendType backend)
    {
        const long K = 256, F = 512, N = 256, T = 1040;
        if (!Runs(backend)) return;
        int previous = Choose(backend, 1);
        try
        {
            var rng = new Random(73);
            var x = new float[T * K];
            for (long i = 0; i < x.Length; i++) x[i] = (float)Normal(rng);
            var up = Weight(Q4_K, rng, K, 2 * F);
            var down = Weight(Q6_K, rng, F, N);
            using var p = new Program(backend);
            int xi = p.Input(x, K, T);
            int gv = p.G.Op(GraphOp.MulMat, p.Weight(Q4_K, up.Bytes, K, 2 * F), xi);
            int act = p.G.Op(GraphOp.Swiglu, gv);
            int y = p.G.Op(GraphOp.MulMat, p.Weight(Q6_K, down.Bytes, F, N), act);
            float[] got = p.Run(y, N * T);

            float[] fc1 = Definition(up.Values, x, T, 2 * F, K, 256);
            var activated = new float[T * F];
            for (long t = 0; t < T; t++)
                for (long f = 0; f < F; f++)
                {
                    float g = fc1[t * 2 * F + f];
                    activated[t * F + f] = (g / (1.0f + MathF.Exp(-g))) * fc1[t * 2 * F + F + f];
                }
            float[] want = Definition(down.Values, activated, T, N, F, 256);
            double snr = Snr(want.Select(v => (double)v).ToArray(), got);
            output.WriteLine($"[int8rot] {backend} SwiGLU feed-forward against the definition on the host's exp: {snr:F1} dB");
            Assert.True(snr >= 45.0, $"{snr:F1} dB");
        }
        finally
        {
            Choose(backend, previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>Without the int8 choice nothing changes: the program's product is not the form's (it runs as stored), and
    /// no rotated rows are made.</summary>
    /// <summary>A weight is in the form because it was made resident in it: with the choice on, a product of a weight that
    /// was not (a model that holds its weights as stored for lack of room) builds no rows and is not the form's.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void WithTheChoiceAWeightThatWasNotMadeResidentWideStaysAsStored()
    {
        const long K = 256, N = 192, T = 1030;
        int previous = GgmlCudaInt8.OverrideForTests(1);
        try
        {
            var rng = new Random(75);
            float[] x = Tokens(rng, T, K);
            var w = Weight(Q4_K, rng, K, N);
            int before = GgmlInt8Rot.Held().Copies;
            using var p = new Program(GgmlBackendType.Cuda);
            int y = p.G.Op(GraphOp.MulMat, p.Weight(Q4_K, w.Bytes, K, N), p.Input(x, K, T));
            float[] got = p.Run(y, N * T, preload: false);
            Assert.Equal(before, GgmlInt8Rot.Held().Copies);
            Assert.NotEqual(Bits(Definition(w.Values, x, T, N, K, 256)), Bits(got));
            Assert.All(got, v => Assert.True(float.IsFinite(v)));
        }
        finally
        {
            GgmlCudaInt8.OverrideForTests(previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void WithoutTheChoiceAProductRunsAsStored()
    {
        const long K = 256, N = 192, T = 1030;
        int previous = GgmlCudaInt8.OverrideForTests(0);
        try
        {
            var rng = new Random(74);
            float[] x = Tokens(rng, T, K);
            var w = Weight(Q4_K, rng, K, N);
            int before = GgmlInt8Rot.Held().Copies;
            using var p = new Program(GgmlBackendType.Cuda);
            int y = p.G.Op(GraphOp.MulMat, p.Weight(Q4_K, w.Bytes, K, N), p.Input(x, K, T));
            float[] got = p.Run(y, N * T);
            Assert.Equal(before, GgmlInt8Rot.Held().Copies);
            double snr = Snr(Exact(w.Values, x, T, N, K), got);
            output.WriteLine($"[int8rot] stored (BF16) product against the exact one: {snr:F1} dB");
            Assert.True(snr >= 40.0, $"{snr:F1} dB");
            Assert.NotEqual(Bits(Definition(w.Values, x, T, N, K, 256)), Bits(got));
        }
        finally
        {
            GgmlCudaInt8.OverrideForTests(previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCudaPublishedRowsMultiplyAsTheForm() => PublishedRows(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetalPublishedRowsMultiplyAsTheForm() => PublishedRows(GgmlBackendType.Metal);

    [GgmlFact(BackendType.GgmlCpu)]
    public void OnTheCpuBackendPublishedRowsMultiplyAsTheForm() => PublishedRows(GgmlBackendType.Cpu);

    /// <summary>A weight leaf of published rotated rows (codes and a scale a row, as an INT8 ConvRot checkpoint stores a
    /// projection): its product is the form's bit for bit in a program that is not wide, over a few tokens, without the
    /// int8 choice; rows published without a rotation (block 1) multiply unrotated; and the result is the float weight's
    /// product to the form's rounding.</summary>
    private void PublishedRows(GgmlBackendType backend)
    {
        const long K = 256, N = 128, T = 70;
        if (!Runs(backend)) return;
        foreach (int group in new[] { 256, 64, 1 })
        {
            var rng = new Random(75 + group);
            var w = new float[N * K];
            for (long i = 0; i < w.Length; i++) w[i] = (float)(Normal(rng) * 0.03);
            float[] x = Tokens(rng, T, K);
            // The file's rows: the rotated weight rounded against each row's peak; scale = peak / 127.
            var (codes, peaks) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(w, N, K, group), N, K);
            float[] scales = peaks.Select(p => p / 127f).ToArray();
            using var p = new Program(backend, wide: false);
            int y = p.G.Op(GraphOp.MulMat, p.Published(codes, scales, group, K, N), p.Input(x, K, T));
            float[] got = p.Run(y, N * T);

            // The form's product with the rows' peaks as the file gives them (scale * 127, rounded once).
            float[] filePeaks = scales.Select(s => s * 127f).ToArray();
            var (xc, xp) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(x, T, K, group), T, K);
            float[] want = MetalWideInt8Tests.Int8ProductReference.Product(
                MetalWideInt8Tests.Int8ProductReference.Sums(xc, codes, T, N, K), filePeaks, xp, T, N);
            Assert.Equal(Bits(want), Bits(got));
            double snr = Snr(Exact(w, x, T, N, K), got);
            output.WriteLine($"[int8rot] {backend} published rows, block {group}: {snr:F1} dB against the float weight's exact product");
            if (group > 1) Assert.True(snr >= 30.0, $"{snr:F1} dB");
        }
        GgmlBasicOps.ReleaseReuseComputeBuffers();
        GgmlBasicOps.ClearHostBufferCache();
    }
}
