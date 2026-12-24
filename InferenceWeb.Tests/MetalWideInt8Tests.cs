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
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// <c>--diffusion-products int8</c> on ggml_metal (native tsg_metal_w8a8.mm, <see cref="GgmlWideInt8"/>): its weight and token
/// rows, int32 sums and F32 products against <see cref="Int8ProductReference"/> (the CUDA route's definition,
/// tsg_cuda_q4k_gemm.cu), bit for bit; the MiniMax-H3-Image denoiser's wide products on the route; the default products
/// unchanged; and the hosts' message.
/// </summary>
public sealed class MetalWideInt8Tests(ITestOutputHelper output)
{
    private const int Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30;

    // ================================================================ the definition

    /// <summary>
    /// The CUDA int8 route's arithmetic on the CPU (tsg_cuda_q4k_gemm.cu): a row (a weight's output row, a token) rounded to
    /// int8 against its own peak magnitude (dequant_q4k_rows_i8, bf16_rows_i8, quant_rows_i8: inv = 127 / peak where the peak
    /// is positive and finite, else 0; rint, clamped to +-127), int32 sums, and the F32 product of scale_i32_f32
    /// (float(sum) * (weight peak * (token peak * (1 / 127^2))), each multiplication rounded once).
    /// </summary>
    internal static class Int8ProductReference
    {
        public static (sbyte[] Codes, float[] Peaks) Rows(float[] values, long rows, long cols)
        {
            var codes = new sbyte[rows * cols];
            var peaks = new float[rows];
            for (long r = 0; r < rows; r++)
            {
                float peak = 0f;
                for (long c = 0; c < cols; c++) peak = MathF.Max(peak, MathF.Abs(values[r * cols + c]));
                peaks[r] = peak;
                float inv = peak > 0f && peak <= 3.0e38f ? 127f / peak : 0f;
                for (long c = 0; c < cols; c++)
                    codes[r * cols + c] = (sbyte)Math.Clamp(MathF.Round(values[r * cols + c] * inv, MidpointRounding.ToEven), -127f, 127f);
            }
            return (codes, peaks);
        }

        public static int[] Sums(sbyte[] tokens, sbyte[] weights, long t, long n, long k)
        {
            var sums = new int[t * n];
            for (long i = 0; i < t; i++)
                for (long j = 0; j < n; j++)
                {
                    long acc = 0;
                    for (long c = 0; c < k; c++) acc += tokens[i * k + c] * weights[j * k + c];
                    sums[i * n + j] = checked((int)acc);
                }
            return sums;
        }

        public static float[] Product(int[] sums, float[] weightPeaks, float[] tokenPeaks, long t, long n)
        {
            float unit = 1f / 16129f;   // 1 / 127^2, rounded once
            var y = new float[t * n];
            for (long i = 0; i < t; i++)
            {
                float sx = tokenPeaks[i] * unit;
                for (long j = 0; j < n; j++) y[i * n + j] = (float)sums[i * n + j] * (weightPeaks[j] * sx);
            }
            return y;
        }
    }

    /// <summary>A [k, n] weight of <paramref name="type"/> (ggml's bytes, quantized by ggml's own row quantizer) and the values
    /// ggml's dequantizer reads from them; outliers in a few rows, one row of zeros.</summary>
    internal static (byte[] Bytes, float[] Values) Weight(int type, Random rng, long k, long n)
    {
        var f = new float[k * n];
        for (long i = 0; i < f.Length; i++) f[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        for (long r = 0; r < n; r += 37) f[r * k + rng.Next((int)k)] = 0.9f;   // a peak far above the row
        Array.Clear(f, (int)(5 * k), (int)k);                                    // row 5: all zero
        byte[] bytes;
        if (type == BF16)
        {
            bytes = new byte[f.Length * 2];
            for (long i = 0; i < f.Length; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits(f[i]);
                bits += 0x7FFFu + ((bits >> 16) & 1u);
                BitConverter.TryWriteBytes(bytes.AsSpan((int)(i * 2)), (ushort)(bits >> 16));
            }
        }
        else
        {
            bytes = new byte[GgmlGgufTensorDequant.GetRowSizeBytes(type, k) * n];
            GCHandle src = GCHandle.Alloc(f, GCHandleType.Pinned), dst = GCHandle.Alloc(bytes, GCHandleType.Pinned);
            try { Assert.Equal(bytes.LongLength, GgmlGgufTensorDequant.QuantizeFloat32RowsOrZero(type, src.AddrOfPinnedObject(), dst.AddrOfPinnedObject(), n, k)); }
            finally { src.Free(); dst.Free(); }
        }
        var values = new float[k * n];
        GgmlGgufTensorDequant.DequantizeToFloat32(type, bytes, 0, values, 0, values.LongLength);
        return (bytes, values);
    }

    /// <summary>The route's three steps on ggml_metal against the definition, exactly: the weight's int8 rows and peaks (its
    /// values as ggml's dequantize_row_* reads them), the tokens' (a zero token, a token with an outlier, an odd count that
    /// moves the last row tile), the int32 sums and the F32 product.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(Q4_K)]
    [InlineData(Q5_K)]
    [InlineData(Q6_K)]
    [InlineData(Q8_0)]
    [InlineData(BF16)]
    public void TheRowsSumsAndProductAreTheDefinitionExactly(int type)
    {
        const long K = 768, N = 192, T = 201;
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Metal), 0);
        try
        {
            var rng = new Random(type * 31 + 7);
            var (bytes, w) = Weight(type, rng, K, N);
            var x = new float[T * K];
            for (long i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * 3f;
            Array.Clear(x, (int)(7 * K), (int)K);   // token 7: all zero
            x[11 * K + 5] = 4000f;                   // token 11: an outlier
            (sbyte[] WeightCodes, float[] WeightPeaks, sbyte[] TokenCodes, float[] TokenPeaks, int[] Sums, float[] Product) probe;
            try { probe = GgmlWideInt8.Probe(type, K, N, T, bytes, x); }
            catch (InvalidOperationException e) when (e.Message.Contains("do not run on this GPU", StringComparison.Ordinal))
            {
                output.WriteLine("NOT RUN: " + e.Message);   // a GPU without the Metal 4 tensor API (an M5-class GPU runs it)
                return;
            }

            var (wc, wp) = Int8ProductReference.Rows(w, N, K);
            var (xc, xp) = Int8ProductReference.Rows(x, T, K);
            Assert.Equal(wp.Select(BitConverter.SingleToUInt32Bits), probe.WeightPeaks.Select(BitConverter.SingleToUInt32Bits));
            Assert.Equal(wc, probe.WeightCodes);
            Assert.Equal(xp.Select(BitConverter.SingleToUInt32Bits), probe.TokenPeaks.Select(BitConverter.SingleToUInt32Bits));
            Assert.Equal(xc, probe.TokenCodes);
            int[] sums = Int8ProductReference.Sums(xc, wc, T, N, K);
            Assert.Equal(sums, probe.Sums);
            float[] y = Int8ProductReference.Product(sums, wp, xp, T, N);
            Assert.Equal(y.Select(BitConverter.SingleToUInt32Bits), probe.Product.Select(BitConverter.SingleToUInt32Bits));
            Assert.All(probe.Sums.Skip((int)(7 * N)).Take((int)N), s => Assert.Equal(0, s));
            Assert.All(probe.WeightCodes.Skip((int)(5 * K)).Take((int)K), c => Assert.Equal(0, c));
            Assert.Equal(0f, probe.WeightPeaks[5]);
        }
        finally
        {
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    /// <summary>The route is ggml_metal's (and CUDA's): on ggml_cpu it never runs, whatever was chosen.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void OnGgmlCpuTheRouteNeverRuns()
    {
        var allocator = new GgmlAllocator(new GgmlContext([0], GgmlBackendType.Cpu), 0);
        int previous = GgmlWideInt8.OverrideForTests(1);
        try { Assert.False(GgmlWideInt8.Read().Runs); }
        finally
        {
            GgmlWideInt8.OverrideForTests(previous);
            GgmlBasicOps.ReleaseReuseComputeBuffers();
            GgmlBasicOps.ClearHostBufferCache();
        }
    }

    // ================================================================ the denoiser

    /// <summary>
    /// MiniMax-H3-Image's denoiser over a thousand rows (<see cref="MiniMaxH3ImageGoldens.Request.Wide"/>): with the route on,
    /// each block's qkv, out, fc1 and fc2 run on it (the token refiner's products have the text's rows only and stay ggml's),
    /// none is declined, the weights are held as rotated INT8 rows made once when the denoiser becomes resident
    /// (<see cref="GgmlInt8Rot"/>) and go with it, and the velocities are the default's to int8 rounding. The default products
    /// are the same bytes before and after a denoiser ran the route. On ggml_cuda the kernels are CUDA's (the choice is
    /// <see cref="GgmlCudaInt8"/>'s seam; Q4_K, Q8_0 and BF16 weights all take the form; it keeps no counters). Where the
    /// route does not run (ggml_cpu), choosing it changes nothing.
    /// </summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void TheDenoisersWideProductsTakeTheRouteAndTheDefaultIsUnchanged()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        foreach (int format in new[] { MiniMaxH3ImageFixture.Q4_K, MiniMaxH3ImageFixture.Q8_0, MiniMaxH3ImageFixture.BF16 })
        {
            using var fx = new MiniMaxH3ImageFixture(format);
            var family = MiniMaxH3ImageFamily.ForDenoiser(fx.DitPath);
            var rq = MiniMaxH3ImageGoldens.Request.Wide;
            List<float[]> before, int8, after;
            using (var plain = new MiniMaxH3ImageDenoiser(fx.DitPath, backend))
                (before, _) = MiniMaxH3ImageGoldens.Run(family, plain, rq, steps: 2);

            // ggml_metal's route counts what it did; ggml_cuda's is switched by its own seam; elsewhere neither exists.
            // With the choice the blocks' projections are held as rotated INT8 rows (tsg_int8_rot.h): every K-quant and BF16
            // one, Q8_0 too on ggml_cuda (the route that rounded stored rows left Q8_0 on MMQ there).
            bool metal = backend == BackendType.GgmlMetal, cuda = backend == BackendType.GgmlCuda;
            int previous = metal ? GgmlWideInt8.OverrideForTests(1) : cuda ? GgmlCudaInt8.OverrideForTests(1) : -1;
            GgmlWideInt8.Status start = metal ? GgmlWideInt8.Read() : default;
            bool runs = metal ? start.Runs : cuda;
            int held = runs ? GgmlInt8Rot.Held().Copies : 0;
            try
            {
                using (var routed = new MiniMaxH3ImageDenoiser(fx.DitPath, backend))
                {
                    if (metal) Assert.Equal(runs, routed.Int8Products);
                    (int8, _) = MiniMaxH3ImageGoldens.Run(family, routed, rq, steps: 2);
                    GgmlWideInt8.Status end = metal ? GgmlWideInt8.Read() : default;
                    // The rows are made once a weight, when the denoiser becomes resident: 2 blocks x 4 projections.
                    if (runs) Assert.Equal(held + MiniMaxH3ImageFixture.Blocks * 4, GgmlInt8Rot.Held().Copies);
                    if (runs && metal)
                    {
                        // Two steps of 2 blocks x 4 products on the int8 kernels; none of the weights' rows is made by the
                        // route that rounds stored rows (measured: Prepared 0 where it had been 8), so it keeps none either.
                        Assert.Equal(2 * MiniMaxH3ImageFixture.Blocks * 4, end.Products - start.Products);
                        Assert.Equal(0, end.Prepared - start.Prepared);
                        Assert.Equal(0, end.MadeEachTime - start.MadeEachTime);
                        Assert.Equal(0, end.Declined - start.Declined);
                        Assert.Equal(0, end.KeptBytes);
                        routed.FinishRequest();
                        Assert.Equal(0, GgmlWideInt8.Read().KeptBytes);
                    }
                    else if (metal)
                        Assert.Equal(start.Products, end.Products);
                }
                // The rows go with the denoiser's weights.
                if (runs) Assert.Equal(held, GgmlInt8Rot.Held().Copies);
            }
            finally
            {
                if (metal) GgmlWideInt8.OverrideForTests(previous);
                else if (cuda) GgmlCudaInt8.OverrideForTests(previous);
            }
            using (var plain = new MiniMaxH3ImageDenoiser(fx.DitPath, backend))
                (after, _) = MiniMaxH3ImageGoldens.Run(family, plain, rq, steps: 2);

            for (int s = 0; s < before.Count; s++)
            {
                Assert.Equal(before[s], after[s]);
                Assert.All(int8[s], v => Assert.True(float.IsFinite(v)));
                if (!runs)
                {
                    Assert.Equal(before[s], int8[s]);
                    continue;
                }
                // The same velocity to the rounding of the activations and weights to 8 bits.
                double dot = 0, na = 0, nb = 0;
                for (long i = 0; i < before[s].LongLength; i++)
                {
                    dot += (double)before[s][i] * int8[s][i];
                    na += (double)before[s][i] * before[s][i];
                    nb += (double)int8[s][i] * int8[s][i];
                }
                double cosine = dot / Math.Sqrt(na * nb);
                output.WriteLine($"{MiniMaxH3ImageFixture.Name(format)} step {s}: cosine {cosine:F6} against the default products");
                Assert.InRange(cosine, 0.995, 1.0);
                Assert.NotEqual(before[s], int8[s]);
            }
        }
    }

    // ================================================================ the hosts

    /// <summary>On ggml_metal the hosts no longer say the products run as stored: int8 takes effect there (the native library
    /// reports a GPU without the tensor API itself); int8-all's VAE part is ggml_cuda's, which they say.</summary>
    [Fact]
    public void TheHostsNoLongerSayInt8RunsAsStoredOnGgmlMetal()
    {
        Assert.Null(DiffusionProductsConfig.IgnoredOn(DiffusionProductsPath.Int8, "ggml_metal"));
        Assert.True(DiffusionProductsConfig.HasInt8Route("ggml_metal"));
        string all = DiffusionProductsConfig.IgnoredOn(DiffusionProductsPath.Int8All, "ggml_metal");
        Assert.Contains("VAE", all);
        Assert.DoesNotContain("run as stored (bf16)", all);
    }
}
