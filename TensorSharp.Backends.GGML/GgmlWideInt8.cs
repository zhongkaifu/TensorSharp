// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.GGML
{
    /// <summary>
    /// <c>--diffusion-products int8</c> on ggml_metal (native tsg_metal_w8a8.mm): a WideTokenProducts program's wide products
    /// (a bound Q4_K, Q5_K, Q6_K, Q8_0 or BF16 weight over at least 1,024 F32 tokens) on int8 tensor-API GEMMs, with the
    /// arithmetic of the CUDA route: each weight row and each token's activations rounded to int8 against their own peak,
    /// exact int32 sums, an F32 result. A weight's int8 rows are made on its first product and kept on the device up to
    /// <see cref="Keep"/>'s bytes; past them a product makes them into a scratch each time. Only Apple builds compile the
    /// route's file: elsewhere its entry points are absent, the route never runs, and its calls here change nothing.
    /// </summary>
    /// <summary>
    /// The graph builder's convolutions on ggml_metal (MiniMax-H3-Image's VAE encoder, MPSGraph over ggml-metal's buffers):
    /// queued on ggml-metal's command queue between the graph's stretches and waited for once at the graph's end, the
    /// default; or each run between two synchronizations (<c>TS_MPS_CONV_QUEUED=0</c>). The same kernels either way.
    /// </summary>
    public static class GgmlFastConv
    {
        /// <summary>Tests: 1 queues, 0 synchronizes, -1 goes back to the default (the variable). Returns the previous setting.</summary>
        public static int QueuedOverrideForTests(int mode) => GgmlNative.FastConvQueuedOverride(mode);
    }

    public static class GgmlWideInt8
    {
        /// <summary>The route's counters since the process started (<c>TSGgml_WideInt8Status</c>).</summary>
        /// <param name="Runs">The route runs on the process's backend: int8 was chosen, the backend is ggml_metal and the
        /// tensor-API kernels run on its GPU.</param>
        /// <param name="Products">Products that ran on the route.</param>
        /// <param name="Prepared">Weights' int8 rows made (kept or for one product).</param>
        /// <param name="MadeEachTime">Of those, rows made for one product only (past the kept bytes).</param>
        /// <param name="Declined">Wide products of bound weights the route left to ggml (each kind is reported once).</param>
        /// <param name="KeptBytes">Bytes of int8 rows kept now.</param>
        /// <param name="KeptWeights">Weights whose rows are kept now.</param>
        /// <param name="KeepBudget">The bytes the rows may take (<see cref="Keep"/>; -1: unset).</param>
        public readonly record struct Status(bool Runs, long Products, long Prepared, long MadeEachTime, long Declined, long KeptBytes,
            long KeptWeights, long KeepBudget);

        public static Status Read()
        {
            long[] v;
            try { v = GgmlNative.WideInt8Status(); }
            catch (EntryPointNotFoundException) { return default; }   // a build without the route: it never runs
            return new Status(v[0] != 0, v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        }

        /// <summary>Whether the route runs on the process's backend (see <see cref="Status.Runs"/>).</summary>
        public static bool Runs => Read().Runs;

        /// <summary>The bytes of int8 weight rows the route may keep on the device (the diffusion residency plan's share);
        /// negative: what leaves 8 GB of Metal's working set free. Rows kept past a smaller budget are dropped.</summary>
        public static void Keep(long bytes)
        {
            try { GgmlNative.WideInt8Keep(bytes); }
            catch (EntryPointNotFoundException) { }   // a build without the route keeps nothing
        }

        /// <summary>Drops the kept rows and the route's scratch.</summary>
        public static void Release()
        {
            try { GgmlNative.WideInt8Release(); }
            catch (EntryPointNotFoundException) { }   // a build without the route holds nothing
        }

        /// <summary>Tests: 1 runs the route as <c>int8</c> whatever TS_DIFFUSION_PRODUCTS says, 0 turns it off, -1 goes back to
        /// the variable (the process's choice). Returns the previous setting (-1 in a build without the route, where the
        /// setting changes nothing). Not for production code: a process's products are its hosts' <c>--diffusion-products</c>
        /// claim.</summary>
        public static int OverrideForTests(int mode)
        {
            try { return GgmlNative.WideInt8Override(mode); }
            catch (EntryPointNotFoundException) { return -1; }
        }

        /// <summary>
        /// Tests: the route's steps on host data on the process's Metal device: the ggml bytes <paramref name="weight"/> of a
        /// <paramref name="type"/> weight [K, N] to int8 rows and their peaks, the F32 tokens <paramref name="x"/> [T, K] to
        /// int8 rows and peaks, and their product as int32 sums and as the route's F32 result ([T, N] each). Throws when the
        /// probe cannot run (another backend, a shape that is not whole tiles: K % 128, N % 64, T &gt;= 64).
        /// </summary>
        public static (sbyte[] WeightCodes, float[] WeightPeaks, sbyte[] TokenCodes, float[] TokenPeaks, int[] Sums, float[] Product)
            Probe(int type, long k, long n, long t, byte[] weight, float[] x)
        {
            ArgumentNullException.ThrowIfNull(weight);
            ArgumentNullException.ThrowIfNull(x);
            if (x.LongLength < t * k) throw new ArgumentException("x holds fewer than T x K values.", nameof(x));
            var wc = new sbyte[n * k];
            var wp = new float[n];
            var xc = new sbyte[t * k];
            var xp = new float[t];
            var sums = new int[t * n];
            var y = new float[t * n];
            if (!GgmlNative.WideInt8Probe(type, k, n, t, weight, x, wc, wp, xc, xp, sums, y))
                throw new InvalidOperationException("The int8 probe failed: " + GgmlBasicOps.LastNativeError());
            return (wc, wp, xc, xp, sums, y);
        }
    }

    /// <summary>
    /// <c>--diffusion-products int8</c> on ggml_cuda (native tsg_cuda_q4k_gemm.cu, tsg_cuda_int8_mma.cuh): test seams for the
    /// route's kernels. The arithmetic is <see cref="GgmlWideInt8"/>'s, bit for bit: each weight row and each token's
    /// activations rounded to int8 against their own peak, exact int32 sums, <c>float(sum) * (row peak * (token peak / 127^2))</c>.
    /// </summary>
    public static class GgmlCudaInt8
    {
        /// <summary>Tests: 1 runs the DiT's products on the int8 route whatever TS_DIFFUSION_PRODUCTS says, 0 turns it off, -1
        /// goes back to the variable. Returns the previous setting. Not for production code.</summary>
        public static int OverrideForTests(int mode) => GgmlNative.CudaInt8Override(mode);

        /// <summary>
        /// Tests: the route's steps on host data on the current CUDA device: the ggml bytes <paramref name="weight"/> of a
        /// <paramref name="type"/> weight (Q4_K, Q6_K or BF16) [K, N] to int8 rows and their peaks, the F32 tokens
        /// <paramref name="x"/> [T, K] to int8 rows and peaks, and their product through the fused kernel as int32 sums and as
        /// the route's F32 result ([T, N] each). Throws when the probe cannot run (no sm_80 GPU, K not a multiple of 64).
        /// </summary>
        public static (sbyte[] WeightCodes, float[] WeightPeaks, sbyte[] TokenCodes, float[] TokenPeaks, int[] Sums, float[] Product)
            Probe(int type, long k, long n, long t, byte[] weight, float[] x)
        {
            ArgumentNullException.ThrowIfNull(weight);
            ArgumentNullException.ThrowIfNull(x);
            if (x.LongLength < t * k) throw new ArgumentException("x holds fewer than T x K values.", nameof(x));
            var wc = new sbyte[n * k];
            var wp = new float[n];
            var xc = new sbyte[t * k];
            var xp = new float[t];
            var sums = new int[t * n];
            var y = new float[t * n];
            if (!GgmlNative.CudaInt8Probe(type, k, n, t, weight, x, wc, wp, xc, xp, sums, y))
                throw new InvalidOperationException("The CUDA int8 probe did not run.");
            return (wc, wp, xc, xp, sums, y);
        }

        /// <summary>
        /// Tests: a LoRA'd projection's product (the graph's H3_FUSED_LORA_KCAT node, native tsg_cuda_lora_gemm_bf16) on host
        /// data on the current CUDA device, on whichever route the process's products take (<see cref="OverrideForTests"/>):
        /// weight <paramref name="weight"/> (<paramref name="type"/>, [K, N]), the parts' F16 downs [rank, K] and ups [out, rank]
        /// updating rows [offset, offset + out), tokens <paramref name="x"/> [T, K]. Returns the F32 product [T, N].
        /// </summary>
        public static float[] LoraProduct(int type, long k, long n, long t, byte[] weight, float[] x, System.Half[][] downs, System.Half[][] ups,
            long[] ranks, long[] outs, long[] offsets)
        {
            ArgumentNullException.ThrowIfNull(weight);
            ArgumentNullException.ThrowIfNull(x);
            var y = new float[t * n];
            if (!GgmlNative.CudaLoraGemmProbe(type, k, n, t, weight, x, false, downs, ups, ranks, outs, offsets, y))
                throw new InvalidOperationException("The CUDA LoRA product probe did not run.");
            return y;
        }
    }
}
