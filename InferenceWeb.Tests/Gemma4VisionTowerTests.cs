// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>
/// The Gemma 4 vision tower's graph program (<see cref="Gemma4VisionTower"/>) on every executor against the double-precision
/// reference (<see cref="Gemma4TowerReference"/>) on synthetic projectors: the SigLIP tower with binding activation clamps, an
/// output scale and the standardization, and the unified embedder; in each backend's default arithmetic and in the F32 precision
/// EmbeddingGemma 2 asks for.
/// </summary>
public sealed class Gemma4VisionTowerTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "gemma4-tower-" + Guid.NewGuid().ToString("N"));
    private static readonly Gemma4SyntheticMmprojBuilder.Spec Siglip = new();
    private static readonly Gemma4SyntheticMmprojBuilder.Spec Unified = new() { Unified = true, Hidden = 48, Projection = 40 };

    public Gemma4VisionTowerTests() => Directory.CreateDirectory(_directory);

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, true);
    }

    private string Mmproj(Gemma4SyntheticMmprojBuilder.Spec spec, string name)
        => Gemma4SyntheticMmprojBuilder.Write(Path.Combine(_directory, name + ".gguf"), spec);

    // ================================================================ against the reference, per executor

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ManagedTowerMatchesTheReference(bool unified) => AssertMatches(new CpuAllocator(BlasEnum.DotNet), unified, false, 1e-5);

    [Fact]
    public void ManagedPreciseTowerMatchesTheReference() => AssertMatches(new CpuAllocator(BlasEnum.DotNet), false, true, 1e-5);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void GgmlCpuTowerMatchesTheReference(bool unified, bool precise) => AssertMatches(Ggml(GgmlBackendType.Cpu), unified, precise, 1e-4);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, false, 5e-3)]
    [InlineData(true, false, 5e-3)]
    [InlineData(false, true, 1e-4)]
    public void GgmlMetalTowerMatchesTheReference(bool unified, bool precise, double tolerance)
        => AssertMatches(Ggml(GgmlBackendType.Metal), unified, precise, tolerance);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false, false, 5e-3)]
    [InlineData(true, false, 5e-3)]
    [InlineData(false, true, 1e-4)]
    public void GgmlCudaTowerMatchesTheReference(bool unified, bool precise, double tolerance)
        => AssertMatches(Ggml(GgmlBackendType.Cuda), unified, precise, tolerance);

    [MlxTheory]
    [InlineData(false, false, 5e-3)]
    [InlineData(true, false, 5e-3)]
    [InlineData(false, true, 1e-3)]
    public void MlxTowerMatchesTheReference(bool unified, bool precise, double tolerance)
        => AssertMatches(new MlxAllocator(), unified, precise, tolerance);

    [CudaFact]
    public void DirectCudaTowerMatchesTheReference()
    {
        AssertMatches(new CudaAllocator(0), unified: false, precise: false, 1e-3);
        AssertMatches(new CudaAllocator(0), unified: true, precise: false, 1e-3);
        AssertMatches(new CudaAllocator(0), unified: false, precise: true, 1e-4);
    }

    private void AssertMatches(IAllocator allocator, bool unified, bool precise, double tolerance)
    {
        var spec = unified ? Unified : Siglip;
        int width = unified ? 32 : 24, height = unified ? 24 : 16;
        using var tower = new Gemma4VisionTower(Mmproj(spec, $"tower-{allocator.GetType().Name}-{unified}-{precise}"), allocator,
            inputPixelsInZeroToOneRange: false, requireValidatedFloat32Precision: precise);
        Assert.Equal(unified, tower.IsUnified);
        float[] pixels = Pixels(width, height, 1, signed: !unified);
        using Tensor rows = tower.Encode(pixels, width, height);
        float[] expected = Gemma4TowerReference.Encode(spec, pixels, width, height);
        Assert.Equal(new long[] { expected.Length / spec.Projection, spec.Projection }, rows.Sizes.ToArray());
        AssertClose(expected, Values(rows), tolerance, $"{allocator.GetType().Name} unified={unified} precise={precise}");
    }

    // ================================================================ layouts and programs

    /// <summary>Patches past the last full pooling group of a row or a column take part in attention and are left out of the pool.</summary>
    [Fact]
    public void PatchesPastTheLastGroupAttendAndArePooledOut()
    {
        using var tower = new Gemma4VisionTower(Mmproj(Siglip, "leftover"), new CpuAllocator(BlasEnum.DotNet));
        const int width = 28, height = 20;   // 7 x 5 patches, 3 x 2 tokens of 2 x 2
        float[] pixels = Pixels(width, height, 3, signed: true);
        using Tensor rows = tower.Encode(pixels, width, height);
        Assert.Equal(new long[] { 6, Siglip.Projection }, rows.Sizes.ToArray());
        AssertClose(Gemma4TowerReference.Encode(Siglip, pixels, width, height), Values(rows), 1e-5, "leftover patches");
    }

    /// <summary>[0, 1] pixels recentered by the tower are the [-1, 1] pixels a caller recenters itself.</summary>
    [Fact]
    public void RecenteredPixelsAreTheCallersOwn()
    {
        string path = Mmproj(Siglip, "recenter");
        const int width = 24, height = 16;
        float[] unit = Pixels(width, height, 5, signed: false);
        float[] signedPixels = Array.ConvertAll(unit, v => 2 * v - 1);
        using var raw = new Gemma4VisionTower(path, new CpuAllocator(BlasEnum.DotNet), inputPixelsInZeroToOneRange: true);
        using var normalized = new Gemma4VisionTower(path, new CpuAllocator(BlasEnum.DotNet));
        using Tensor a = raw.Encode(unit, width, height);
        using Tensor b = normalized.Encode(signedPixels, width, height);
        AssertClose(Values(b), Values(a), 1e-6, "recentered");
        AssertClose(Gemma4TowerReference.Encode(Siglip, unit, width, height, recenter: true), Values(a), 1e-5, "recentered vs reference");
    }

    [Fact]
    public void AnImageSplitIntoProgramsIsTheImageInOne()
    {
        var spec = Siglip with { Blocks = 4 };
        using var tower = new Gemma4VisionTower(Mmproj(spec, "parts"), new CpuAllocator(BlasEnum.DotNet));
        float[] pixels = Pixels(24, 16, 7, signed: true);
        using Tensor one = tower.Encode(pixels, 24, 16);
        Assert.Equal(1, tower.LastParts);
        int yields = 0;
        tower.YieldForTests = () => yields++;
        tower.YieldPatches = 1;
        using Tensor split = tower.Encode(pixels, 24, 16);
        Assert.Equal(Gemma4VisionTower.MaxParts, tower.LastParts);
        Assert.Equal(Gemma4VisionTower.MaxParts, yields);
        AssertClose(Values(one), Values(split), 1e-6, "split image");
    }

    /// <summary>A split image yields the GPU lock between its programs outside the tower's lock: another request's encode on the
    /// same tower runs during the yield.</summary>
    [Fact]
    public void AnEncodeDuringASplitImagesYieldRuns()
    {
        var spec = Siglip with { Blocks = 4 };
        using var tower = new Gemma4VisionTower(Mmproj(spec, "yield"), new CpuAllocator(BlasEnum.DotNet));
        float[] pixels = Pixels(24, 16, 5, signed: true), other = Pixels(24, 16, 6, signed: true);
        float[] expected;
        using (Tensor alone = tower.Encode(other, 24, 16)) expected = Values(alone);
        float[] during = null;
        Exception failed = null;
        int started = 0;
        tower.YieldPatches = 1;
        tower.YieldForTests = () =>
        {
            if (Interlocked.Exchange(ref started, 1) != 0) return;
            var thread = new Thread(() =>
            {
                try
                {
                    using Tensor rows = tower.Encode(other, 24, 16);
                    during = Values(rows);
                }
                catch (Exception e)
                {
                    failed = e;
                }
            });
            thread.Start();
            Assert.True(thread.Join(TimeSpan.FromSeconds(60)), "an encode during a split image's yield did not finish");
        };
        using Tensor split = tower.Encode(pixels, 24, 16);
        Assert.Null(failed);
        Assert.NotNull(during);
        AssertClose(expected, during, 1e-6, "encode during the yield");
    }

    /// <summary>The SigLIP tower read from a Hugging Face shard (HF names, [ky][kx][c] patch rows) is the GGUF projector's.</summary>
    [Fact]
    public void ASafetensorsTowerIsTheGgufTower()
    {
        string shard = Gemma4SyntheticMmprojBuilder.WriteSafetensors(Path.Combine(_directory, "st", "model-00011-of-00011.safetensors"), Siglip);
        File.WriteAllText(Path.Combine(_directory, "st", "config.json"),
            $"{{\"vision_config\": {{\"hidden_size\": {Siglip.Hidden}, \"pooling_kernel_size\": {Siglip.Merge}, \"rms_norm_eps\": 1e-6}}}}");
        Assert.True(Gemma4VisionTower.IsSafetensorsProjector(shard));
        using var tower = new Gemma4VisionTower(shard, new CpuAllocator(BlasEnum.DotNet));
        Assert.Equal(Siglip.Merge, tower.NMerge);
        Assert.Equal(new[] { 0f, 0f, 0f }, tower.ImageMean);
        float[] pixels = Pixels(24, 16, 9, signed: true);
        using Tensor rows = tower.Encode(pixels, 24, 16);
        // The shard has no clamp scalars and no output scale (Hugging Face's layers have neither): the reference without them.
        float[] expected = Gemma4TowerReference.EncodeWithoutClamps(Siglip with { OutScale = false }, pixels, 24, 16);
        AssertClose(expected, Values(rows), 1e-5, "safetensors tower");
    }

    [Fact]
    public void AnImageOfFewerPatchesThanAPoolingGroupIsRefused()
    {
        using var tower = new Gemma4VisionTower(Mmproj(Siglip, "tiny"), new CpuAllocator(BlasEnum.DotNet));
        Assert.Throws<ArgumentException>(() => tower.Encode(new float[3 * 4 * 16], 16, 4));
        Assert.Throws<ArgumentException>(() => tower.Encode(new float[3 * 10 * 16], 10, 16));
    }

    // ================================================================ helpers

    private static GgmlAllocator Ggml(GgmlBackendType backend) => new(new GgmlContext([0], backend), 0);

    private static float[] Pixels(int width, int height, int seed, bool signed)
    {
        var data = new float[3 * width * height];
        for (int i = 0; i < data.Length; i++)
        {
            float u = 0.5f + 0.5f * (float)Math.Sin((i + 1) * 0.37 * seed + seed);
            data[i] = signed ? 2 * u - 1 : u;
        }
        return data;
    }

    private static float[] Values(Tensor t)
    {
        using var contiguous = t.IsContiguous() ? null : Ops.NewContiguous(t);
        return (contiguous ?? t).GetElementsAsFloat((int)t.ElementCount());
    }

    private static void AssertClose(float[] expected, float[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.False(float.IsNaN(actual[i]) || float.IsInfinity(actual[i]), $"{what}: non-finite value at {i}");
            diff += (double)(actual[i] - expected[i]) * (actual[i] - expected[i]);
            norm += (double)expected[i] * expected[i];
        }
        double rel = Math.Sqrt(diff / Math.Max(norm, 1e-30));
        Assert.True(rel <= tolerance, $"{what}: relative L2 {rel:E3} from the reference (tolerance {tolerance:E1})");
    }
}
