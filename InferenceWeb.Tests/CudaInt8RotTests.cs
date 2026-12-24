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
/// The rotated INT8 weight form of <c>--diffusion-products int8</c> on ggml_cuda (native tsg_cuda_int8_rot.cu,
/// <see cref="GgmlInt8Rot"/>): the kernels' rotated weight and token rows, int32 sums and F32 products against the
/// definition (<see cref="Int8RotReference"/>) bit for bit, for every weight type the device dequantizes; the rotation
/// against the explicit Hadamard matrix; and the form's accuracy against the exact double-precision product, beside the
/// same rounding without the rotation, on operands with the outliers a diffusion transformer's rows have.
/// </summary>
public sealed class CudaInt8RotTests(ITestOutputHelper output)
{
    /// <summary>The form's steps on ggml_cuda against the definition, exactly: the weight's rotated int8 rows and peaks (its
    /// values as ggml's dequantize_row_* reads them, rotated), the tokens' (a zero token, a token with an outlier, counts
    /// that leave partial tiles of tokens and of weight rows), the int32 sums and the F32 product. Shapes of one and of many
    /// rotation blocks, a K that 256 does not divide (blocks of 64), one wide enough for the 1024-thread row pass.</summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K, 768, 192, 201)]
    [InlineData(Q5_K, 768, 192, 201)]
    [InlineData(Q6_K, 768, 192, 201)]
    [InlineData(Q8_0, 768, 192, 201)]
    [InlineData(BF16, 768, 192, 201)]
    [InlineData(F16, 768, 192, 201)]
    [InlineData(F32, 768, 192, 201)]
    [InlineData(Q4_K, 2048, 640, 300)]
    [InlineData(Q5_K, 2048, 640, 300)]
    [InlineData(Q6_K, 256, 64, 40)]
    [InlineData(Q8_0, 320, 96, 70)]
    [InlineData(BF16, 1344, 512, 129)]
    [InlineData(Q4_K, 8192, 64, 65)]
    public void TheRotatedRowsSumsAndProductAreTheDefinitionExactly(int type, long K, long N, long T)
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        try
        {
            var rng = new Random(type * 31 + (int)K);
            int group = Group(K);
            var (bytes, w) = Weight(type, rng, K, N);
            var x = Tokens(rng, T, K);
            var probe = GgmlInt8Rot.CudaProbe(type, K, N, T, group, bytes, x);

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
            Assert.All(probe.WeightCodes.Skip((int)(5 * K)).Take((int)K), c => Assert.Equal(0, c));
            Assert.Equal(0f, probe.WeightPeaks[5]);
            // The rotation spread token 11's outlier over its block: its peak is the outlier's sixteenth (a block of 256
            // divides by sqrt(256)), not the outlier.
            Assert.InRange(probe.TokenPeaks[11], 4000f / (float)Math.Sqrt(group) - 30f, 4000f / (float)Math.Sqrt(group) + 30f);
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>The definition's butterflies are the regular Hadamard rotation: rows times the explicit Kronecker-power
    /// matrix in double precision, to single rounding; the rotation is its own inverse and keeps every block's length.</summary>
    [Theory]
    [InlineData(4)]
    [InlineData(16)]
    [InlineData(64)]
    [InlineData(256)]
    public void TheButterfliesAreTheRegularHadamardMatrix(int group)
    {
        const long rows = 3;
        long cols = 2L * group;
        var rng = new Random(group);
        var x = new float[rows * cols];
        for (long i = 0; i < x.Length; i++) x[i] = (float)Normal(rng);
        float[] r = Rotate(x, rows, cols, group);
        double[,] h = Matrix(group);
        for (int i = 0; i < group; i++)
            for (int j = 0; j < group; j++)
            {
                Assert.Equal(h[i, j], h[j, i]);                                   // symmetric
                Assert.Equal(1.0 / Math.Sqrt(group), Math.Abs(h[i, j]), 12);      // regular: every entry +-1 / sqrt(group)
            }
        for (long row = 0; row < rows; row++)
            for (long b = 0; b < cols; b += group)
            {
                double before = 0, after = 0;
                for (int j = 0; j < group; j++)
                {
                    double want = 0;
                    for (int i = 0; i < group; i++) want += x[row * cols + b + i] * h[i, j];
                    double got = r[row * cols + b + j];
                    Assert.True(Math.Abs(want - got) <= 2e-5, $"row {row} block {b} column {j}: {got} against {want}");
                    before += (double)x[row * cols + b + j] * x[row * cols + b + j];
                    after += (double)r[row * cols + b + j] * r[row * cols + b + j];
                }
                Assert.True(Math.Abs(before - after) <= 1e-5 * before, $"norm {after} against {before}");   // orthogonal
            }
        float[] back = Rotate(r, rows, cols, group);
        for (long i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(x[i] - back[i]) <= 2e-5, $"value {i}: {back[i]} after two rotations against {x[i]}");   // an involution
    }

    /// <summary>
    /// What the rotation is for, against the exact double-precision product: weight rows and tokens with a few values far
    /// above the rest (a diffusion transformer's rows: a handful of channels carry tens of times the others' magnitude).
    /// Rounded against their raw peaks (the kernels with a block of 1: the option's arithmetic before the form) such rows
    /// keep few bits for everything else; rotated, a row's peak is a few times its RMS. The same kernels and the same
    /// operands either way.
    /// </summary>
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(Q4_K)]
    [InlineData(Q5_K)]
    [InlineData(BF16)]
    public void TheRotatedProductIsFarCloserToTheExactProductThanTheUnrotatedOne(int type)
    {
        const long K = 1024, N = 256, T = 192;
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        try
        {
            var rng = new Random(type + 99);
            var f = new float[K * N];
            for (long i = 0; i < f.Length; i++) f[i] = (float)(Normal(rng) * 0.02);
            for (long n = 0; n < N; n++)
                for (int o = 0; o < 3; o++) f[n * K + rng.Next((int)K)] *= 25f;       // three outliers a row
            var (bytes, w) = WeightOf(type, f, K, N);
            var x = new float[T * K];
            var hot = Enumerable.Range(0, 6).Select(_ => rng.Next((int)K)).ToArray();   // six channels far above the others
            for (long t = 0; t < T; t++)
            {
                for (long k = 0; k < K; k++) x[t * K + k] = (float)Normal(rng);
                foreach (int k in hot) x[t * K + k] *= 40f;
            }
            double[] exact = Exact(w, x, T, N, K);
            var rotated = GgmlInt8Rot.CudaProbe(type, K, N, T, 256, bytes, x);
            var plain = GgmlInt8Rot.CudaProbe(type, K, N, T, 1, bytes, x);
            double snrRotated = Snr(exact, rotated.Product), snrPlain = Snr(exact, plain.Product);
            output.WriteLine($"[int8rot] type {type}: product SNR against the exact F64 product: rotated {snrRotated:F1} dB, " +
                             $"unrotated {snrPlain:F1} dB");
            // A block's rotated values are near normal: 7 bits against a peak of about 4.5 sigma leave each operand about
            // 40 dB above its rounding, the product of two about 37 dB. Unrotated, the peaks are the outliers (25x and 40x).
            Assert.True(snrRotated >= 33.0, $"rotated SNR {snrRotated:F1} dB");
            Assert.True(snrRotated >= snrPlain + 10.0, $"rotated {snrRotated:F1} dB against unrotated {snrPlain:F1} dB");
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>fc2's tokens are read from fc1's [gate | value] rows through their SwiGLU by the pass that rotates and rounds
    /// them: the codes are the definition's on silu(gate) * value (to the device's expf: a code may differ by one where a
    /// value lies on a rounding boundary), and the product is as close to the exact one as a plain token's.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void TokensAreReadThroughTheSwiGlu()
    {
        const long K = 512, N = 128, T = 100;
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cuda), 0);
        try
        {
            var rng = new Random(5);
            var (bytes, w) = Weight(Q4_K, rng, K, N);
            var gv = new float[T * 2 * K];
            for (long i = 0; i < gv.Length; i++) gv[i] = (float)(Normal(rng) * 2.0);
            var act = new float[T * K];
            for (long t = 0; t < T; t++)
                for (long k = 0; k < K; k++)
                {
                    float g = gv[t * 2 * K + k];
                    act[t * K + k] = (g / (1.0f + MathF.Exp(-g))) * gv[t * 2 * K + K + k];
                }
            var probe = GgmlInt8Rot.CudaProbe(Q4_K, K, N, T, 256, bytes, gv, swiglu: true);
            var (xc, xp) = MetalWideInt8Tests.Int8ProductReference.Rows(Rotate(act, T, K, 256), T, K);
            long off = 0;
            for (long i = 0; i < xc.LongLength; i++)
            {
                int d = Math.Abs(xc[i] - probe.TokenCodes[i]);
                Assert.True(d <= 1, $"code {i}: {probe.TokenCodes[i]} against {xc[i]}");
                off += d;
            }
            Assert.True(off <= xc.LongLength / 200, $"{off} of {xc.LongLength} codes differ");
            for (long t = 0; t < T; t++)
                Assert.True(Math.Abs(xp[t] - probe.TokenPeaks[t]) <= 1e-5 * Math.Max(1f, Math.Abs(xp[t])), $"token {t}: peak {probe.TokenPeaks[t]} against {xp[t]}");
            double snr = Snr(Exact(w, act, T, N, K), probe.Product);
            output.WriteLine($"[int8rot] SwiGLU tokens: {off} of {xc.LongLength} codes one off the definition's; product SNR {snr:F1} dB");
            Assert.True(snr >= 30.0, $"SNR {snr:F1} dB");
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>The ggml bytes of <paramref name="f"/> as a weight of <paramref name="type"/> and its values as ggml
    /// dequantizes them.</summary>
    private static (byte[] Bytes, float[] Values) WeightOf(int type, float[] f, long k, long n)
    {
        if (type == BF16)
        {
            var bytes = new byte[f.Length * 2];
            var values = new float[f.Length];
            for (long i = 0; i < f.Length; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(f[i]);
                bits += 0x7FFFu + ((bits >> 16) & 1u);
                BitConverter.TryWriteBytes(bytes.AsSpan((int)(i * 2)), (ushort)(bits >> 16));
                values[i] = BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
            }
            return (bytes, values);
        }
        var q = new byte[GgmlGgufTensorDequant.GetRowSizeBytes(type, k) * n];
        var src = System.Runtime.InteropServices.GCHandle.Alloc(f, System.Runtime.InteropServices.GCHandleType.Pinned);
        var dst = System.Runtime.InteropServices.GCHandle.Alloc(q, System.Runtime.InteropServices.GCHandleType.Pinned);
        try { Assert.Equal(q.LongLength, GgmlGgufTensorDequant.QuantizeFloat32RowsOrZero(type, src.AddrOfPinnedObject(), dst.AddrOfPinnedObject(), n, k)); }
        finally { src.Free(); dst.Free(); }
        var back = new float[k * n];
        GgmlGgufTensorDequant.DequantizeToFloat32(type, q, 0, back, 0, back.LongLength);
        return (q, back);
    }
}
