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
using static InferenceWeb.Tests.Int8RotReference;

namespace InferenceWeb.Tests;

/// <summary>
/// The rotated INT8 weight form of <c>--diffusion-products int8</c> on ggml_metal (native tsg_metal_w8a8.mm's
/// metal_int8_rot_*, kernel tsg_rot_rows, <see cref="GgmlInt8Rot"/>): the weight's rotated rows as the host makes them for
/// this backend, the tokens' as the Metal kernels make them, the tensor-API product's int32 sums and F32 result, against
/// the definition (<see cref="Int8RotReference"/>) bit for bit; and the form's accuracy against the exact double-precision
/// product beside the same rounding without the rotation. An M5-class GPU runs them; elsewhere the tests say so.
/// </summary>
public sealed class MetalInt8RotTests(ITestOutputHelper output)
{
    private bool TryProbe(Func<(sbyte[] WeightCodes, float[] WeightPeaks, sbyte[] TokenCodes, float[] TokenPeaks, int[] Sums, float[] Product)> run,
        out (sbyte[] WeightCodes, float[] WeightPeaks, sbyte[] TokenCodes, float[] TokenPeaks, int[] Sums, float[] Product) probe)
    {
        probe = default;
        try { probe = run(); return true; }
        catch (InvalidOperationException e) when (e.Message.Contains("do not run on this GPU", StringComparison.Ordinal)
                                               || e.Message.Contains("not a Metal 4 device", StringComparison.Ordinal)
                                               || e.Message.Contains("without neural accelerators", StringComparison.Ordinal))
        {
            output.WriteLine("NOT RUN: " + e.Message);   // a GPU without the Metal 4 tensor API (an M5-class GPU runs it)
            return false;
        }
    }

    /// <summary>The form's steps on ggml_metal against the definition, exactly, for every weight type the option takes there
    /// (the rows a host thread makes with ggml's own dequantizer), tokens with a zero row and an outlier, an odd token count
    /// that moves the last row tile, blocks of 256 and (a K that 256 does not divide) of 64.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(Q4_K, 768, 192, 201)]
    [InlineData(Q5_K, 768, 192, 201)]
    [InlineData(Q6_K, 768, 192, 201)]
    [InlineData(Q8_0, 768, 192, 201)]
    [InlineData(BF16, 768, 192, 201)]
    [InlineData(Q4_K, 2048, 640, 300)]
    [InlineData(Q8_0, 384, 128, 70)]
    public void TheRotatedRowsSumsAndProductAreTheDefinitionExactly(int type, long K, long N, long T)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Metal), 0);
        try
        {
            var rng = new Random(type * 31 + (int)K);
            int group = Group(K);
            var (bytes, w) = Weight(type, rng, K, N);
            var x = Tokens(rng, T, K);
            if (!TryProbe(() => GgmlInt8Rot.MetalProbe(type, K, N, T, group, bytes, x), out var probe)) return;

            var (wc, wp) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(w, N, K, group), N, K);
            var (xc, xp) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(x, T, K, group), T, K);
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

    /// <summary>What the rotation is for, against the exact double-precision product, on operands with a few values far
    /// above the rest: the same kernels with a block of 1 (the option's arithmetic before the form) beside a block of 256.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TheRotatedProductIsFarCloserToTheExactProductThanTheUnrotatedOne()
    {
        const long K = 1024, N = 256, T = 192;
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Metal), 0);
        try
        {
            var rng = new Random(112);
            var w = new float[K * N];
            for (long i = 0; i < w.Length; i++) w[i] = (float)(Normal(rng) * 0.02);
            for (long n = 0; n < N; n++)
                for (int o = 0; o < 3; o++) w[n * K + rng.Next((int)K)] *= 25f;
            byte[] bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(w.AsSpan()).ToArray();
            var x = new float[T * K];
            var hot = Enumerable.Range(0, 6).Select(_ => rng.Next((int)K)).ToArray();
            for (long t = 0; t < T; t++)
            {
                for (long k = 0; k < K; k++) x[t * K + k] = (float)Normal(rng);
                foreach (int k in hot) x[t * K + k] *= 40f;
            }
            double[] exact = Exact(w, x, T, N, K);
            if (!TryProbe(() => GgmlInt8Rot.MetalProbe(F32, K, N, T, 256, bytes, x), out var rotated)) return;
            var plain = GgmlInt8Rot.MetalProbe(F32, K, N, T, 1, bytes, x);
            double snrRotated = Snr(exact, rotated.Product), snrPlain = Snr(exact, plain.Product);
            output.WriteLine($"[int8rot] ggml_metal product SNR against the exact F64 product: rotated {snrRotated:F1} dB, " +
                             $"unrotated {snrPlain:F1} dB");
            Assert.True(snrRotated >= 33.0, $"rotated SNR {snrRotated:F1} dB");
            Assert.True(snrRotated >= snrPlain + 10.0, $"rotated {snrRotated:F1} dB against unrotated {snrPlain:F1} dB");
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }
}
