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
using Half = System.Half;

namespace InferenceWeb.Tests;

/// <summary>
/// <c>--diffusion-products int8</c>: a LoraLinear region of a WideTokenProducts program runs as one product whose update stays
/// unmerged in the int8 kernel (ggml_cuda: tsg_cuda_int8_rot.cu's cuda_int8_rot_gemm_lora; ggml_metal: tsg_w8a8_lora through
/// metal_int8_rot_gemm_lora), the same algorithm on both backends: the base product exactly as the rotated INT8 form computes
/// it (the weight's rotated rows, the tokens' rotated codes), the update from the unrotated BF16 activations and factors with
/// its shrink rounded to BF16, accumulated in F32 onto the scaled product. The region is one node (the plan says so); with
/// zero ups the lowered product is the weight's own int8 product bit for bit; with real ones the difference from it is the
/// update, to BF16 rounding.
/// </summary>
public sealed class GraphDitInt8LoraTests(ITestOutputHelper output)
{
    // A stacked qkv's layout: three slots of 256 rows, each its part of rank 64; rows enough to be wide.
    private const int In = 256, Out = 768, Slot = 256, Rank = 64, Rows = 1100;

    private sealed class Program : IDisposable
    {
        private readonly GgmlBackendType _backend;
        private readonly List<GCHandle> _pins = new();
        private readonly List<IntPtr> _weights = new();
        public readonly GraphProgramBuilder G;
        public readonly List<int> Nodes = new();
        public readonly List<IntPtr> Data = new();
        public readonly List<long> Bytes = new();

        public Program(GgmlBackendType backend)
        {
            _backend = backend;
            G = new GraphProgramBuilder(record: true);
            G.MarkWideTokenProducts();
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
        private readonly List<IGraphWeight> _wide = new();

        /// <param name="wide">Made resident as a denoiser makes a block's projection (<see cref="IGraphExecutor.PreloadWide"/>):
        /// held as rotated INT8 rows where the executor does so.</param>
        public int Weight(int format, Array raw, long bytes, bool wide, params long[] ne)
        {
            IntPtr data = Pin(raw);
            _weights.Add(data);
            if (wide) _wide.Add(new Resident(format, ne[0], ne[1], 1, data, bytes));
            return G.Leaf(GraphLeafRole.Weight, format, ne, data, bytes);
        }

        public int Weight(int format, Array raw, long bytes, params long[] ne) => Weight(format, raw, bytes, false, ne);

        public float[] Run(int outputNode, long count, out int lowered)
        {
            G.Output(outputNode, count);
            GgmlBasicOps.EnsureBackendAvailable(_backend);
            if (_wide.Count > 0) GgmlGraphExecutor.For(_backend).PreloadWide(_wide, "tests/int8-lora", null);
            using IGraphPlan plan = GgmlGraphExecutor.For(_backend).Compile(G.ToProgram(replayable: true, reorder: false));
            // ggml_cuda serves the region as a fused node of its DiT offload; ggml_metal lowers it (the plans count them apart).
            lowered = _backend == GgmlBackendType.Cuda ? GgmlGraphExecutor.ServedRegions(plan) : GgmlGraphExecutor.LoweredRegions(plan);
            Assert.True(plan.Run(Nodes.ToArray(), Data.ToArray(), Bytes.ToArray()), plan.LastError);
            float[] first = (float[])plan.Outputs[0].Clone();
            Assert.True(plan.Run(Nodes.ToArray(), Data.ToArray(), Bytes.ToArray()), plan.LastError);
            Assert.Equal(first, plan.Outputs[0]);
            return first;
        }

        public void Dispose()
        {
            foreach (IntPtr data in _weights) GgmlGraphExecutor.For(_backend).Invalidate(data);
            foreach (GCHandle h in _pins) h.Free();
        }
    }

    private static float[] Random(Random rng, long n, float scale)
        => Enumerable.Range(0, checked((int)n)).Select(_ => (float)(rng.NextDouble() * 2 - 1) * scale).ToArray();

    private static float Bf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }

    private static ushort Bf16Bits(float v) => (ushort)(BitConverter.SingleToUInt32Bits(Bf16(v)) >> 16);

    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCudaTheUpdateRunsUnmergedInTheInt8Product() => Check(GgmlBackendType.Cuda);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetalTheUpdateRunsUnmergedInTheInt8Product() => Check(GgmlBackendType.Metal);

    /// <summary>The same with the base weight made resident as a block's projection is: it is held as rotated INT8 rows, the
    /// base product is the rotated form's, and the update is added unmerged by that product's kernel.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCudaTheUpdateRunsUnmergedInTheRotatedProduct() => Check(GgmlBackendType.Cuda, rotated: true);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetalTheUpdateRunsUnmergedInTheRotatedProduct() => Check(GgmlBackendType.Metal, rotated: true);

    private void Check(GgmlBackendType backend, bool rotated = false)
    {
        int previous = backend == GgmlBackendType.Metal ? GgmlWideInt8.OverrideForTests(1) : GgmlCudaInt8.OverrideForTests(1);
        try
        {
            if (backend == GgmlBackendType.Metal && !GgmlWideInt8.Read().Runs)
            {
                output.WriteLine("NOT RUN: the Metal int8 route does not run on this GPU");
                return;
            }
            var rng = new Random(5100);
            float[] wv = Random(rng, (long)In * Out, 0.05f).Select(Bf16).ToArray();
            ushort[] wq = wv.Select(Bf16Bits).ToArray();
            float[] x = Random(rng, (long)In * Rows, 2f);
            int slots = Out / Slot;
            var downs = Enumerable.Range(0, slots).Select(_ => Random(rng, Rank * In, 0.1f).Select(v => (float)(Half)v).ToArray()).ToArray();
            var ups = Enumerable.Range(0, slots).Select(_ => Random(rng, Slot * Rank, 0.1f).Select(v => (float)(Half)v).ToArray()).ToArray();
            static ushort[] Bits(float[] v) => v.Select(f => BitConverter.HalfToUInt16Bits((Half)f)).ToArray();

            int Emit(Program p, bool zeroUps)
            {
                int xi = p.Input(x, In, Rows);
                int w = p.Weight(GraphFormat.BF16, wq, wq.Length * 2L, rotated, In, Out);
                var parts = new List<GraphDitRegions.LoraPart>();
                for (int s = 0; s < slots; s++)
                {
                    ushort[] dh = Bits(downs[s]), uh = zeroUps ? new ushort[ups[s].Length] : Bits(ups[s]);
                    parts.Add(new GraphDitRegions.LoraPart(s, p.Weight(GraphFormat.F16, dh, dh.Length * 2L, In, Rank),
                        p.Weight(GraphFormat.F16, uh, uh.Length * 2L, Rank, Slot)));
                }
                return GraphDitRegions.LoraLinear(p.G, xi, w, parts, Out, Slot, Rows);
            }

            float[] zero, real, plain;
            int countZero, countReal;
            using (var p = new Program(backend)) zero = p.Run(Emit(p, true), (long)Out * Rows, out countZero);
            using (var p = new Program(backend)) real = p.Run(Emit(p, false), (long)Out * Rows, out countReal);
            using (var p = new Program(backend))
            {
                int xi = p.Input(x, In, Rows);
                int w = p.Weight(GraphFormat.BF16, wq, wq.Length * 2L, rotated, In, Out);
                plain = p.Run(p.G.Op(GraphOp.MulMat, w, xi), (long)Out * Rows, out _);
            }
            Assert.Equal(1, countZero);
            Assert.Equal(1, countReal);
            if (rotated)
            {
                // The base product is the rotated form's: not the product of rows rounded against their raw peaks.
                int held = GgmlInt8Rot.Held().Copies;
                using var q = new Program(backend);
                float[] unrotated = q.Run(q.G.Op(GraphOp.MulMat, q.Weight(GraphFormat.BF16, wq, wq.Length * 2L, In, Out), q.Input(x, In, Rows)),
                    (long)Out * Rows, out _);
                Assert.Equal(held, GgmlInt8Rot.Held().Copies);
                Assert.NotEqual(unrotated, plain);
            }
            int differ = Enumerable.Range(0, plain.Length).Count(i => BitConverter.SingleToInt32Bits(plain[i]) != BitConverter.SingleToInt32Bits(zero[i]));
            Assert.True(differ == 0, $"{differ} of {plain.Length} values differ from the weight's own int8 product");

            // The update as the route computes it: s = bf16(sum_k bf16(down) bf16(x)), then sum_r bf16(up) s.
            double worst = 0, largest = 0;
            for (int s = 0; s < slots; s++)
            {
                var sh = new double[(long)Rows * Rank];
                System.Threading.Tasks.Parallel.For(0, Rows, t =>
                {
                    for (int r = 0; r < Rank; r++)
                    {
                        double acc = 0;
                        for (int k = 0; k < In; k++) acc += (double)Bf16(downs[s][r * In + k]) * Bf16(x[(long)t * In + k]);
                        sh[(long)t * Rank + r] = Bf16((float)acc);
                    }
                });
                for (int t = 0; t < Rows; t++)
                    for (int j = 0; j < Slot; j++)
                    {
                        double upd = 0, mass = 0;
                        for (int r = 0; r < Rank; r++)
                        {
                            double term = Bf16(ups[s][j * Rank + r]) * sh[(long)t * Rank + r];
                            upd += term;
                            mass += Math.Abs(term);
                        }
                        long i = (long)t * Out + s * Slot + j;
                        double diff = Math.Abs(real[i] - (plain[i] + upd));
                        Assert.True(diff <= 8e-3 * mass + 1e-6 * Math.Abs(plain[i]) + 1e-9,
                            $"t {t} row {s * Slot + j}: got {real[i]}, want {plain[i] + upd}");
                        worst = Math.Max(worst, diff);
                        largest = Math.Max(largest, Math.Abs(upd));
                    }
            }
            output.WriteLine($"{backend}: largest update {largest:E3}, worst difference {worst:E3}");
            Assert.True(largest > 1e-2, "the update is not negligible");
        }
        finally
        {
            if (backend == GgmlBackendType.Metal) GgmlWideInt8.OverrideForTests(previous);
            else GgmlCudaInt8.OverrideForTests(previous);
        }
    }
}
