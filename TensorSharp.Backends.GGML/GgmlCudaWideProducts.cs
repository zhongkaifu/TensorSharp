// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TensorSharp.GGML
{
    /// <summary>
    /// A wide-token program's weight products on ggml_cuda (native tsg_cuda_q4k_gemm.cu, the DiT offload's routes): test
    /// seams for the kernels of a block-quantized weight. A product is W [K, N] (the weight's ggml bytes: Q4_K, Q5_K or Q6_K
    /// with K a multiple of 256) times tokens x [T, K] of F32.
    /// </summary>
    public static class GgmlCudaWideProducts
    {
        /// <summary>Tests: the product on the route the process's products take: the weight dequantized to BF16 as ggml
        /// dequantizes it, the tokens narrowed to BF16, one cuBLAS GEMM with F32 accumulation (or the int8 route under
        /// <see cref="GgmlCudaInt8.OverrideForTests"/>, for the types that have one). Returns [T, N]. Not for production code.</summary>
        public static float[] RouteProductForTests(int type, long k, long n, long t, byte[] weight, float[] x) => Product(type, k, n, t, weight, x, f32: false);

        /// <summary>Tests: the F32 reference product (TS_H3_CUDA_F32_PRODUCTS' form for a quantized weight): the weight as
        /// ggml dequantizes it, not rounded, times the tokens as they are, on a pedantic cuBLAS handle. Also takes Q8_0 (K a
        /// multiple of 32). Returns [T, N]. Not for production code.</summary>
        public static float[] ReferenceProductForTests(int type, long k, long n, long t, byte[] weight, float[] x) => Product(type, k, n, t, weight, x, f32: true);

        private static float[] Product(int type, long k, long n, long t, byte[] weight, float[] x, bool f32)
        {
            ArgumentNullException.ThrowIfNull(weight);
            ArgumentNullException.ThrowIfNull(x);
            if (x.LongLength != t * k) throw new ArgumentException($"x holds {x.LongLength} values, expected {t} x {k}.", nameof(x));
            var y = new float[t * n];
            if (!GgmlNative.CudaQuantGemmProbe(type, k, n, t, weight, x, f32, y))
                throw new InvalidOperationException("The CUDA wide-product probe did not run (no CUDA device of sm_80 or newer, or a shape the kernel does not take).");
            return y;
        }
    }

    internal static partial class GgmlNative
    {
        [LibraryImport(DllName)]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static unsafe partial int TSGgml_CudaQuantGemmProbe(int type, long k, long n, long t, void* w, long wbytes, float* x, int f32,
            float* output);

        internal static unsafe bool CudaQuantGemmProbe(int type, long k, long n, long t, byte[] w, float[] x, bool f32, float[] output)
        {
            fixed (byte* pw = w)
            fixed (float* px = x)
            fixed (float* po = output)
                return TSGgml_CudaQuantGemmProbe(type, k, n, t, pw, w.LongLength, px, f32 ? 1 : 0, po) != 0;
        }
    }
}
