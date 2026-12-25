// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Models.QwenImage;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The whole-VAE graph (<see cref="QwenImageVaeGraph"/>, native TSGgml_QwenVaeRun: the path ggml_cuda, ggml_metal and
/// ggml_vulkan decode and encode on) against the managed path, on the pinned GGML backend and a tiny VAE with the released
/// layout (<see cref="QwenImage21VaeMemoryTests.TinyVaeStore"/>: every block, shortcut, attention and resampling kind, narrow
/// channels; the graph reads each stage's width from its weights). Each direction is built at its first use from weights
/// read straight into the buffers the device binds, and must have run as one graph: a refused graph falls back to the
/// per-convolution path, which would pass a comparison of values alone. The second decode feeds activations far past the
/// F16 range, as the released decoder does (up to 288k): ggml_vulkan multiplies through F16 operands, and its graph scales
/// each convolution's input by a bound computed on the device (native vae_half_safe_input).
/// </summary>
[Collection("CpuPackedGemmIsa")]
public sealed class QwenImage21VaeGraphTests(ITestOutputHelper output)
{
    private static VaeLatent Latent(int seed, int height, int width, float scale)
    {
        var rng = new Random(seed);
        var data = new float[64 * height * width];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        return new VaeLatent(64, height, width, data);
    }

    private static double RelativeL2(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double sq = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"non-finite value at {i}");
            double d = actual[i] - (double)expected[i];
            sq += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(sq / Math.Max(norm, 1e-300));
    }

    // Measured (relative L2 to the managed path; decode at scale 1, at 4e4, encode): ggml_cpu 3.0e-6, 9.3e-7, 1.4e-7;
    // ggml_metal on an M5 Pro 3.8e-6, 1.2e-6, 2.9e-6; ggml_cuda on an A40 1.4e-6, 6.9e-7, 1.5e-7 and on an RTX PRO 4000
    // Blackwell 1.9e-4, 7.0e-7, 5.4e-6 (the same graph: the libraries pick other kernels there); ggml_vulkan 1.9e-3,
    // 1.2e-3, 1.4e-4 (F16 operands). The bounds leave each backend a few times its measured distance (Metal, measured on
    // one chip, gets CUDA's: another generation may pick other kernels too), and a wrong graph is orders of magnitude past
    // them.
    private static double Bound => TestGates.PinnedGgmlBackendType switch
    {
        GgmlBackendType.Vulkan => 5e-3,
        GgmlBackendType.Cuda or GgmlBackendType.Metal => 1e-3,
        _ => 1e-4,
    };

    [Theory]
    [InlineData(1f)]
    [InlineData(4e4f)]   // the first convolutions read values near 2e5
    public void TheWholeGraphDecodesAsTheManagedPath(float latentScale)
    {
        double bound = Bound;
        GgmlBasicOps.EnsureBackendAvailable(TestGates.PinnedGgmlBackendType);
        var store = new QwenImage21VaeMemoryTests.TinyVaeStore(31);
        VaeLatent latent = Latent(32, 3, 4, latentScale);

        Feature expected;
        using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: false, FusedGraph: false)))
            expected = VaeReferenceMath.Decode21Rgba(VaeWeights.Load(store), latent);

        VaeWeights weights = VaeWeights.Load(store);
        Feature actual;
        float[] direct;
        using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: true, FusedGraph: true)))
        {
            actual = VaeReferenceMath.Decode21Rgba(weights, latent);
            // The graph itself, on the input Decode21 hands it: it ran (no per-convolution fallback) and is what Decode21 returned.
            Assert.NotNull(weights.FusedGraph);
            int cells = latent.Height * latent.Width;
            var x = new float[latent.Data.Length];
            for (int c = 0; c < 64; c++)
                for (int i = 0; i < cells; i++)
                    x[c * cells + i] = latent.Data[c * cells + i] * VaeReferenceMath.Qwen21Std[c] + VaeReferenceMath.Qwen21Mean[c];
            Assert.True(weights.FusedGraph.TryDecode(x, latent.Height, latent.Width, out direct, out int h, out int w),
                "the decoder did not run as one graph: " + GgmlBasicOps.LastNativeError("no native error"));
            Assert.Equal((expected.H, expected.W), (h, w));
        }
        try
        {
            Assert.Equal(direct, actual.D);
            double rel = RelativeL2(expected.D, actual.D);
            output.WriteLine($"latent scale {latentScale}: whole graph vs the managed path, relative L2 {rel:E3} (bound {bound:E1}); peak input " +
                             $"{latent.Data.Max(v => Math.Abs(v)) * VaeReferenceMath.Qwen21Std.Max():E2}");
            Assert.True(rel <= bound, $"the whole-VAE graph is {rel:E3} from the managed decode (bound {bound:E1})");
        }
        finally
        {
            weights.FusedGraph?.Dispose();
        }
    }

    [Fact]
    public void TheWholeGraphEncodesAsTheManagedPath()
    {
        GgmlBasicOps.EnsureBackendAvailable(TestGates.PinnedGgmlBackendType);
        var store = new QwenImage21VaeMemoryTests.TinyVaeStore(33);
        var rng = new Random(34);
        const int width = 64, height = 48;
        var pixels = new float[3 * width * height];
        for (int i = 0; i < pixels.Length; i++) pixels[i] = (float)rng.NextDouble();
        var image = new RgbImage(width, height, pixels);

        VaeLatent expected;
        using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: false, FusedGraph: false)))
            expected = VaeReferenceMath.Encode21(VaeWeights.Load(store), image);

        VaeWeights weights = VaeWeights.Load(store);
        VaeLatent actual;
        bool encoderGraph;
        using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: true, FusedGraph: true)))
        {
            actual = VaeReferenceMath.Encode21(weights, image);
            Assert.NotNull(weights.FusedGraph);
            // Only the encoder was asked for: the decoder's weights were not read (each direction is built at its first use).
            encoderGraph = weights.FusedGraph.Prepare(decoder: false);
        }
        try
        {
            double rel = RelativeL2(expected.Data, actual.Data);
            output.WriteLine($"encode: whole graph {(encoderGraph ? "built" : "refused")}, vs the managed path relative L2 {rel:E3}");
            Assert.True(rel <= Bound, $"the encode is {rel:E3} from the managed encode (bound {Bound:E1})");
        }
        finally
        {
            weights.FusedGraph?.Dispose();
        }
    }
}
