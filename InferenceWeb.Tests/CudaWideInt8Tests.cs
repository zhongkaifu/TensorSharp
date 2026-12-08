// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// <c>--diffusion-products int8</c> on ggml_cuda (native tsg_cuda_q4k_gemm.cu, the fused kernel of tsg_cuda_int8_mma.cuh,
/// <see cref="GgmlCudaInt8"/>): its weight and token rows, int32 sums and F32 products against the definition Metal's route
/// is held to (<see cref="MetalWideInt8Tests.Int8ProductReference"/>), bit for bit; and a LoRA'd projection's product, whose
/// update the int8 route adds unmerged in the same kernel: exactly the definition with a zero update, the definition plus
/// the BF16 update (to BF16 rounding of the shrink) with a real one.
/// </summary>
public sealed class CudaWideInt8Tests(ITestOutputHelper output)
{
    private const int Q4_K = 12, Q6_K = 14, BF16 = 30;

    /// <summary>The route's three steps on ggml_cuda against the definition, exactly: the weight's int8 rows and peaks (its
    /// values as ggml's dequantize_row_* reads them), the tokens' (a zero token, a token with an outlier, counts that leave
    /// partial tiles of tokens and of weight rows), the int32 sums and the F32 product; one shape of a single k tile run and
    /// one of many.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K, 768, 192, 201)]
    [InlineData(Q6_K, 768, 192, 201)]
    [InlineData(BF16, 768, 192, 201)]
    [InlineData(Q4_K, 2048, 640, 300)]
    [InlineData(Q6_K, 2048, 640, 300)]
    [InlineData(BF16, 1024, 512, 129)]
    public void TheRowsSumsAndProductAreTheDefinitionExactly(int type, long K, long N, long T)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        try
        {
            var rng = new Random(type * 31 + (int)K);
            var (bytes, w) = MetalWideInt8Tests.Weight(type, rng, K, N);
            var x = Tokens(rng, T, K);
            var probe = GgmlCudaInt8.Probe(type, K, N, T, bytes, x);

            var (wc, wp) = MetalWideInt8Tests.Int8ProductReference.Rows(w, N, K);
            var (xc, xp) = MetalWideInt8Tests.Int8ProductReference.Rows(x, T, K);
            Assert.Equal(wp.Select(BitConverter.SingleToUInt32Bits), probe.WeightPeaks.Select(BitConverter.SingleToUInt32Bits));
            Assert.Equal(wc, probe.WeightCodes);
            Assert.Equal(xp.Select(BitConverter.SingleToUInt32Bits), probe.TokenPeaks.Select(BitConverter.SingleToUInt32Bits));
            Assert.Equal(xc, probe.TokenCodes);
            int[] sums = MetalWideInt8Tests.Int8ProductReference.Sums(xc, wc, T, N, K);
            Assert.Equal(sums, probe.Sums);
            float[] y = MetalWideInt8Tests.Int8ProductReference.Product(sums, wp, xp, T, N);
            Assert.Equal(y.Select(BitConverter.SingleToUInt32Bits), probe.Product.Select(BitConverter.SingleToUInt32Bits));
            Assert.All(probe.Sums.Skip((int)(7 * N)).Take((int)N), s => Assert.Equal(0, s));
            Assert.Equal(0f, probe.WeightPeaks[5]);
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>
    /// A LoRA'd projection (two parts of rank 32, each updating its own slot of 256 weight rows, the layout of a stacked
    /// qkv's parts) on the int8 route: with zero up factors the product is the definition's bit for bit (the update adds
    /// exact zeros in the kernel); with real ones it is the definition plus the update computed in BF16 as the route computes
    /// it (activations and factors rounded to BF16, the shrink rounded to BF16), to the rounding of the shrink.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K)]
    [InlineData(Q6_K)]
    [InlineData(BF16)]
    public void ALoraProductIsTheDefinitionPlusTheUnmergedUpdate(int type)
    {
        const long K = 768, N = 512, T = 150, R = 32;
        long[] ranks = [R, R], outs = [256, 256], offsets = [0, 256];
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        int previous = GgmlCudaInt8.OverrideForTests(1);
        try
        {
            var rng = new Random(type * 17 + 3);
            var (bytes, w) = MetalWideInt8Tests.Weight(type, rng, K, N);
            var x = Tokens(rng, T, K);
            var downs = new Half[2][];
            var ups = new Half[2][];
            var zeros = new Half[2][];
            for (int p = 0; p < 2; p++)
            {
                downs[p] = Enumerable.Range(0, (int)(R * K)).Select(_ => (Half)((rng.NextDouble() * 2 - 1) * 0.05)).ToArray();
                ups[p] = Enumerable.Range(0, (int)(outs[p] * R)).Select(_ => (Half)((rng.NextDouble() * 2 - 1) * 0.02)).ToArray();
                zeros[p] = new Half[outs[p] * R];
            }

            var (wc, wp) = MetalWideInt8Tests.Int8ProductReference.Rows(w, N, K);
            var (xc, xp) = MetalWideInt8Tests.Int8ProductReference.Rows(x, T, K);
            float[] baseProduct = MetalWideInt8Tests.Int8ProductReference.Product(
                MetalWideInt8Tests.Int8ProductReference.Sums(xc, wc, T, N, K), wp, xp, T, N);

            float[] plain = GgmlCudaInt8.LoraProduct(type, K, N, T, bytes, x, downs, zeros, ranks, outs, offsets);
            Assert.Equal(baseProduct.Select(BitConverter.SingleToUInt32Bits), plain.Select(BitConverter.SingleToUInt32Bits));

            float[] got = GgmlCudaInt8.LoraProduct(type, K, N, T, bytes, x, downs, ups, ranks, outs, offsets);
            // The update as the route computes it: S = bf16(sum_k bf16(down) bf16(x)), then sum_r bf16(up) S.
            double worst = 0, largest = 0;
            for (int p = 0; p < 2; p++)
            {
                var s = new float[T * R];
                for (long t = 0; t < T; t++)
                    for (long r = 0; r < R; r++)
                    {
                        double acc = 0;
                        for (long k = 0; k < K; k++) acc += (double)Bf16((float)downs[p][r * K + k]) * Bf16(x[t * K + k]);
                        s[t * R + r] = Bf16((float)acc);
                    }
                for (long t = 0; t < T; t++)
                    for (long j = 0; j < outs[p]; j++)
                    {
                        long n = offsets[p] + j;
                        double upd = 0, mass = 0;
                        for (long r = 0; r < R; r++)
                        {
                            double term = (double)Bf16((float)ups[p][j * R + r]) * s[t * R + r];
                            upd += term;
                            mass += Math.Abs(term);
                        }
                        double diff = Math.Abs(got[t * N + n] - (baseProduct[t * N + n] + upd));
                        // The shrink's BF16 rounding may differ by one unit (2^-8) where its F32 sums differ in order.
                        double bound = 8e-3 * mass + 1e-6 * Math.Abs(baseProduct[t * N + n]) + 1e-12;
                        Assert.True(diff <= bound, $"t {t} n {n}: got {got[t * N + n]}, want {baseProduct[t * N + n] + upd} (bound {bound})");
                        worst = Math.Max(worst, diff);
                        largest = Math.Max(largest, Math.Abs(upd));
                    }
            }
            output.WriteLine($"type {type}: largest update {largest:E3}, worst difference {worst:E3}");
            Assert.True(largest > 1e-3, "the update is not negligible");
        }
        finally
        {
            GgmlCudaInt8.OverrideForTests(previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>Tokens [T, K] in [-3, 3]; token 7 all zero, token 11 with an outlier.</summary>
    private static float[] Tokens(Random rng, long T, long K)
    {
        var x = new float[T * K];
        for (long i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * 3f;
        Array.Clear(x, (int)(7 * K), (int)K);
        x[11 * K + 5] = 4000f;
        return x;
    }

    /// <summary>An F32 rounded to BF16 (nearest, ties to even) and back.</summary>
    private static float Bf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }
}
