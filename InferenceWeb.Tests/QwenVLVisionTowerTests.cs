// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;
using TensorSharp.Models;
using TensorSharp.Models.Graph;

namespace InferenceWeb.Tests;

/// <summary>
/// The Qwen-VL vision tower as graph programs (<see cref="QwenVLVisionTower"/>) against an independent double-precision
/// reference (<see cref="QwenVLTowerReference"/>) over synthetic projectors (<see cref="QwenVLSyntheticMmprojBuilder"/>) on
/// every executor: still images and frame pairs, the tanh and erf GELU variants (Qwen 3.5, Qwen3-VL's mergers, the Qwen-Image
/// companion's blocks and mergers), Qwen3-VL's DeepStack rows concatenated or separate, stacked video pairs, an image split
/// into programs over block ranges, and the GGML bindings beside a language model that serves experts from the host. The
/// synthetic towers are wiring and arithmetic fixtures, not encoder-quality ones; the real projectors are measured by
/// benchmarks/VisionEncoderBench.
/// </summary>
public sealed class QwenVLVisionTowerTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "qwenvl-tower-" + Guid.NewGuid().ToString("N"));

    /// <summary>Two blocks of 64 wide (four 16-wide heads), a DeepStack merger after block 0, 64 x 96 images.</summary>
    private static readonly QwenVLSyntheticMmprojBuilder.Spec Small = new()
    {
        ImageSize = 64, Hidden = 64, Intermediate = 96, Heads = 4, Blocks = 2, ProjectionDim = 32, DeepStack = new[] { 0 },
    };

    /// <summary>72-wide heads and F16 product weights (the published towers' head width and format): the shapes
    /// ggml_cuda runs on TensorSharp's tensor-core attention and linear.</summary>
    private static readonly QwenVLSyntheticMmprojBuilder.Spec Wide = new()
    {
        ImageSize = 64, Hidden = 288, Intermediate = 256, Heads = 4, Blocks = 2, ProjectionDim = 64, DeepStack = new[] { 1 }, F16 = true,
    };

    /// <summary><see cref="Wide"/> with BF16 product weights (Qwen3.8's projectors): the CUDA backends hold them as F16.</summary>
    private static readonly QwenVLSyntheticMmprojBuilder.Spec WideBf16 = Wide with { F16 = false, BF16 = true };

    private const int Height = 64, Width = 96;

    public QwenVLVisionTowerTests() => Directory.CreateDirectory(_directory);

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, true);
    }

    private string Mmproj(QwenVLSyntheticMmprojBuilder.Spec spec, string name)
        => QwenVLSyntheticMmprojBuilder.Write(Path.Combine(_directory, name + ".gguf"), spec);

    // ================================================================ against the reference, per executor

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ManagedTowerMatchesTheReference(bool mergerErf, bool qwenImage)
        => AssertMatchesReference(new CpuAllocator(BlasEnum.DotNet), BackendType.Cpu, Small, mergerErf, qwenImage, tolerance: 2e-5);

    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void GgmlCpuTowerMatchesTheReference(bool mergerErf, bool qwenImage)
        => AssertMatchesReference(Ggml(GgmlBackendType.Cpu), BackendType.GgmlCpu, Small, mergerErf, qwenImage, tolerance: 1e-3);

    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void GgmlMetalTowerMatchesTheReference(bool mergerErf, bool qwenImage)
        => AssertMatchesReference(Ggml(GgmlBackendType.Metal), BackendType.GgmlMetal, Small, mergerErf, qwenImage, tolerance: 5e-3);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void GgmlCudaTowerMatchesTheReference(bool mergerErf, bool qwenImage)
        => AssertMatchesReference(Ggml(GgmlBackendType.Cuda), BackendType.GgmlCuda, Small, mergerErf, qwenImage, tolerance: 5e-3);

    /// <summary>72-wide heads and F16 weights on ggml_cuda: the tensor-core attention and linear (F16 operands, F32
    /// accumulation) the tower asks for there.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaTensorCoreTowerMatchesTheReference()
        => AssertMatchesReference(Ggml(GgmlBackendType.Cuda), BackendType.GgmlCuda, Wide, mergerErf: true, qwenImage: false, tolerance: 5e-3);

    [GgmlFact(BackendType.GgmlMetal)]
    public void GgmlMetalWideTowerMatchesTheReference()
        => AssertMatchesReference(Ggml(GgmlBackendType.Metal), BackendType.GgmlMetal, Wide, mergerErf: true, qwenImage: false, tolerance: 5e-3);

    [MlxTheory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void MlxTowerMatchesTheReference(bool mergerErf, bool qwenImage)
        => AssertMatchesReference(new MlxAllocator(), BackendType.Mlx, Small, mergerErf, qwenImage, tolerance: 5e-3);

    [CudaFact]
    public void DirectCudaTowerMatchesTheReference()
        => AssertMatchesReference(new CudaAllocator(0), BackendType.Cuda, Wide, mergerErf: true, qwenImage: false, tolerance: 5e-3);

    /// <summary>A BF16 projector on ggml_cuda: its product weights held as F16, on TensorSharp's tensor-core linear.</summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaBf16TowerMatchesTheReference()
        => AssertMatchesReference(Ggml(GgmlBackendType.Cuda), BackendType.GgmlCuda, WideBf16, mergerErf: true, qwenImage: false, tolerance: 5e-3);

    /// <summary>A BF16 projector on direct CUDA: F32 copies on half-operand GEMMs, where BF16 products had rounded the
    /// activations to BF16.</summary>
    [CudaFact]
    public void DirectCudaBf16TowerMatchesTheReference()
        => AssertMatchesReference(new CudaAllocator(0), BackendType.Cuda, WideBf16, mergerErf: true, qwenImage: false, tolerance: 5e-3);

    // ================================================================ warm-up

    /// <summary>
    /// A host may run the tower's blank warm-up encode after it answers (the server's startup load defers it), so a media
    /// request can come before it, and the warm-up after that request: an image is encoded to the same bits either way.
    /// </summary>
    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaImageIsTheSameBeforeAndAfterTheWarmUp()
        => AssertWarmUpLeavesEncodesUnchanged(() => Ggml(GgmlBackendType.Cuda), BackendType.GgmlCuda, Wide);

    [GgmlFact(BackendType.GgmlMetal)]
    public void GgmlMetalImageIsTheSameBeforeAndAfterTheWarmUp()
        => AssertWarmUpLeavesEncodesUnchanged(() => Ggml(GgmlBackendType.Metal), BackendType.GgmlMetal, Wide);

    private void AssertWarmUpLeavesEncodesUnchanged(Func<IAllocator> allocator, BackendType backend, QwenVLSyntheticMmprojBuilder.Spec spec)
    {
        string path = Mmproj(spec, $"warm-{backend}");
        float[] pixels = Pixels(3), next = Pixels(4);
        float[] warmedImage, warmedPair;
        using (var warmed = new QwenVLVisionTower(path, allocator(), backend, mergerGeluErf: true, blockGeluErf: false,
                   qwenImage21Companion: false, executor: null))
        {
            warmed.WarmUp();
            using (Tensor image = warmed.Encode(pixels, Height, Width)) warmedImage = Values(image);
            using (Tensor pair = warmed.Encode(pixels, next, Height, Width)) warmedPair = Values(pair);
        }

        using var cold = new QwenVLVisionTower(path, allocator(), backend, mergerGeluErf: true, blockGeluErf: false,
            qwenImage21Companion: false, executor: null);
        // The request that came first: the tower sets itself up in its own encode.
        using (Tensor image = cold.Encode(pixels, Height, Width)) Assert.Equal(warmedImage, Values(image));
        // The deferred warm-up runs after it; later encodes are unchanged.
        cold.WarmUp();
        using (Tensor image = cold.Encode(pixels, Height, Width)) Assert.Equal(warmedImage, Values(image));
        using (Tensor pair = cold.Encode(pixels, next, Height, Width)) Assert.Equal(warmedPair, Values(pair));
    }

    /// <summary>
    /// BFloat16ProductsAsF16 holds each BF16 product weight as the F16 of the same value (BF16's 7-bit mantissa fits F16's 10;
    /// a value below F16's normal range takes the nearest subnormal), and leaves the other tensors as they were; off, the
    /// weights keep their BF16 bytes.
    /// </summary>
    [Fact]
    public void Bf16ProductWeightsLoadAsTheSameHalfValues()
    {
        string path = Mmproj(WideBf16, "bf16-weights");
        Dictionary<string, (ulong[] Dims, float[] Data)> stored = QwenVLSyntheticMmprojBuilder.Tensors(WideBf16);
        foreach (bool half in new[] { true, false })
        {
            using var gguf = new GgufFile(path);
            using var weights = new NetworkWeights(new CpuAllocator(BlasEnum.DotNet), BackendType.GgmlCpu) { BFloat16ProductsAsF16 = half };
            weights.LoadGguf(gguf, n => n.StartsWith("v.blk.", StringComparison.Ordinal) || n.StartsWith("mm.", StringComparison.Ordinal));
            int products = 0;
            foreach (string name in weights.Names)
            {
                NetworkWeight w = weights.Get(name);
                if (gguf.Tensors[name].Type != GgmlTensorType.BF16)
                {
                    Assert.True(w.Quantized == null || w.Quantized.GgmlType != (int)GgmlTensorType.F16, $"{name} was not BF16");
                    continue;
                }
                products++;
                Assert.NotNull(w.Quantized);
                Assert.Equal(half ? (int)GgmlTensorType.F16 : (int)GgmlTensorType.BF16, w.Quantized.GgmlType);
                if (!half) continue;
                float[] expected = stored[name].Data;
                Assert.Equal(expected.Length * 2L, w.Quantized.RawBytes);
                var bits = new ushort[expected.Length];
                unsafe
                {
                    ushort* p = (ushort*)w.Quantized.Data;
                    for (int i = 0; i < expected.Length; i++) bits[i] = p[i];
                }
                // Exact in F16's normal range; below it (2^-14) the nearest F16 subnormal, at most half its 2^-24 spacing away.
                for (int i = 0; i < expected.Length; i++)
                {
                    float got = (float)BitConverter.UInt16BitsToHalf(bits[i]);
                    if (Math.Abs(expected[i]) >= MathF.Pow(2, -14))
                        Assert.True(got == expected[i], $"{name}[{i}]: {got} != {expected[i]}");
                    else
                        Assert.True(Math.Abs(got - expected[i]) <= MathF.Pow(2, -25), $"{name}[{i}]: {got} is not the nearest half of {expected[i]}");
                }
            }
            Assert.True(products >= 4, $"only {products} BF16 product weights loaded");
        }
    }

    private void AssertMatchesReference(IAllocator allocator, BackendType backend, QwenVLSyntheticMmprojBuilder.Spec spec, bool mergerErf,
        bool qwenImage, double tolerance)
    {
        string path = Mmproj(spec, $"tower-{backend}");
        // The Qwen-Image companion's activations (erf GELU in the blocks and the mergers) on the synthetic projector, which is not
        // the companion the public constructor validates.
        using var tower = new QwenVLVisionTower(path, allocator, backend, mergerGeluErf: mergerErf || qwenImage, blockGeluErf: qwenImage,
            qwenImage21Companion: false, executor: null);
        Assert.Equal(spec.DeepStack.Length, tower.DeepStackCount);
        tower.ConcatenateDeepStack = true;
        float[] still = Pixels(1), next = Pixels(2);
        bool erf = mergerErf || qwenImage;

        using (Tensor image = tower.Encode(still, Height, Width))
        {
            float[] expected = QwenVLTowerReference.Encode(spec, still, null, Height, Width, qwenImage, erf, withTaps: true);
            Assert.Equal(new long[] { Height / 32 * (Width / 32), spec.ProjectionDim * (1 + spec.DeepStack.Length) }, image.Sizes.ToArray());
            AssertClose(expected, Values(image), tolerance, $"{backend} still image");
        }
        using (Tensor pair = tower.Encode(still, next, Height, Width))
        {
            float[] expected = QwenVLTowerReference.Encode(spec, still, next, Height, Width, qwenImage, erf, withTaps: true);
            AssertClose(expected, Values(pair), tolerance, $"{backend} frame pair");
        }
        // Without the taps the rows are the final merger's.
        tower.ConcatenateDeepStack = false;
        using (Tensor main = tower.Encode(still, Height, Width))
        {
            float[] expected = QwenVLTowerReference.Encode(spec, still, null, Height, Width, qwenImage, erf, withTaps: false);
            AssertClose(expected, Values(main), tolerance, $"{backend} main rows");
        }
    }

    // ================================================================ layouts and programs

    /// <summary>Qwen-Image-2.1's conditioner takes the final merger's rows and each DeepStack merger's as separate tensors:
    /// the same values as the concatenated layout's column blocks.</summary>
    [Fact]
    public void SeparateDeepStackRowsAreTheConcatenatedColumns()
    {
        var spec = Small with { Blocks = 3, DeepStack = new[] { 0, 2 } };
        using var tower = new QwenVLVisionTower(Mmproj(spec, "separate"), new CpuAllocator(BlasEnum.DotNet), BackendType.Cpu, qwenImage21: false,
            mergerGeluErf: true);
        float[] pixels = Pixels(3);
        Tensor[] parts = tower.EncodeWithDeepStack(pixels, Height, Width);
        try
        {
            tower.ConcatenateDeepStack = true;
            using Tensor joined = tower.Encode(pixels, Height, Width);
            float[] all = Values(joined);
            int tokens = Height / 32 * (Width / 32), proj = spec.ProjectionDim, width = proj * 3;
            Assert.Equal(3, parts.Length);
            for (int part = 0; part < 3; part++)
            {
                float[] values = Values(parts[part]);
                Assert.Equal(new long[] { tokens, proj }, parts[part].Sizes.ToArray());
                for (int r = 0; r < tokens; r++)
                    for (int k = 0; k < proj; k++)
                        Assert.Equal(all[r * width + part * proj + k], values[r * proj + k]);
            }
        }
        finally
        {
            foreach (Tensor t in parts) t.Dispose();
        }
    }

    /// <summary>A clip's pairs stacked into one program are each pair encoded alone (attention stays within a pair), on the
    /// managed executor and on ggml_cpu.</summary>
    [Fact]
    public void StackedVideoPairsAreThePairsEncodedAloneManaged() => AssertStackedPairs(new CpuAllocator(BlasEnum.DotNet), BackendType.Cpu, 1e-5f);

    [GgmlFact(BackendType.GgmlCpu)]
    public void StackedVideoPairsAreThePairsEncodedAloneGgmlCpu() => AssertStackedPairs(Ggml(GgmlBackendType.Cpu), BackendType.GgmlCpu, 1e-4f);

    private void AssertStackedPairs(IAllocator allocator, BackendType backend, float tolerance)
    {
        using var tower = new QwenVLVisionTower(Mmproj(Small, $"pairs-{backend}"), allocator, backend, mergerGeluErf: true);
        tower.ConcatenateDeepStack = true;
        var firsts = new List<float[]> { Pixels(1), Pixels(3), Pixels(5) };
        var seconds = new List<float[]> { Pixels(2), Pixels(4), Pixels(6) };
        int patches = Height / 16 * (Width / 16);
        tower.VideoBatchPatches = 3 * patches;
        Tensor[] stacked = tower.EncodeVideoPairs(firsts, seconds, Height, Width);
        try
        {
            Assert.Equal(3, stacked.Length);
            for (int i = 0; i < stacked.Length; i++)
            {
                using Tensor alone = tower.Encode(firsts[i], seconds[i], Height, Width);
                float[] s = Values(stacked[i]), a = Values(alone);
                Assert.Equal(a.Length, s.Length);
                for (int k = 0; k < s.Length; k++)
                    Assert.True(Math.Abs(s[k] - a[k]) <= tolerance * (1 + Math.Abs(a[k])), $"pair {i} stacked/alone differ at {k}: {s[k]} vs {a[k]}");
            }
            Assert.True(MaxAbsDiff(Values(stacked[0]), Values(stacked[1])) > 1e-3f, "distinct frames gave the same rows");
        }
        finally
        {
            foreach (Tensor t in stacked) t.Dispose();
        }
    }

    /// <summary>An image split into programs over block ranges (with DeepStack rows made in an earlier part) is the image in
    /// one program.</summary>
    [Fact]
    public void AnImageSplitIntoProgramsIsTheImageInOne()
    {
        var spec = Small with { Blocks = 4, DeepStack = new[] { 0, 2 } };
        using var tower = new QwenVLVisionTower(Mmproj(spec, "parts"), new CpuAllocator(BlasEnum.DotNet), BackendType.Cpu, mergerGeluErf: true);
        tower.ConcatenateDeepStack = true;
        float[] pixels = Pixels(7);
        using Tensor one = tower.Encode(pixels, Height, Width);
        Assert.Equal(1, tower.LastParts);

        int yields = 0;
        tower.YieldForTests = () => yields++;
        tower.YieldPatches = 1;
        using Tensor split = tower.Encode(pixels, Height, Width);
        Assert.Equal(QwenVLVisionTower.MaxParts, tower.LastParts);
        // Between the programs, and after the last.
        Assert.Equal(QwenVLVisionTower.MaxParts, yields);
        AssertClose(Values(one), Values(split), 1e-6, "split image");
    }

    /// <summary>
    /// A split image yields the GPU lock between its programs, and the request that takes it may encode an image of its own
    /// on the same tower (the server prepares media under that lock). That encode runs during the yield: the tower's lock was
    /// held across it, and the two requests waited on each other for good.
    /// </summary>
    [Fact]
    public void AnEncodeDuringASplitImagesYieldRuns()
    {
        var spec = Small with { Blocks = 4 };
        using var tower = new QwenVLVisionTower(Mmproj(spec, "yield"), new CpuAllocator(BlasEnum.DotNet), BackendType.Cpu);
        float[] pixels = Pixels(5), other = Pixels(6);
        float[] expected;
        using (Tensor alone = tower.Encode(other, Height, Width)) expected = Values(alone);
        float[] during = null;
        Exception failed = null;
        int started = 0;
        tower.YieldPatches = 1;
        tower.YieldForTests = () =>
        {
            if (Interlocked.Exchange(ref started, 1) != 0) return;
            // A failure stays on this test (a thread left waiting would meet the disposed tower later, off the test).
            var thread = new Thread(() =>
            {
                try
                {
                    using Tensor rows = tower.Encode(other, Height, Width);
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
        using Tensor split = tower.Encode(pixels, Height, Width);
        Assert.Equal(QwenVLVisionTower.MaxParts, tower.LastParts);
        Assert.Null(failed);
        Assert.NotNull(during);
        AssertClose(expected, during, 1e-6, "encode during the yield");
    }

    // ================================================================ GGML bindings

    /// <summary>
    /// Beside a language model that serves experts from the host the warm-up binds nothing, a request's encodes bind the
    /// weights and the end of its media drops every binding (the next encode binds them again and answers the same); beside a
    /// model that fits, the warm-up binds the weights and they stay. A binding is a device copy or, on Metal, a zero-copy
    /// wrap whose pages the GPU keeps wired (<see cref="GgmlBasicOps.CachedBufferBytes"/> counts both). The GGML ops keep
    /// resident only tensors of at least 4 KB.
    /// </summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TheTowerKeepsNoBindingsBesideAModelServingExpertsFromTheHostOnMetal() => AssertResidency(GgmlBackendType.Metal, BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void TheTowerKeepsNoBindingsBesideAModelServingExpertsFromTheHostOnCuda() => AssertResidency(GgmlBackendType.Cuda, BackendType.GgmlCuda);

    private void AssertResidency(GgmlBackendType ggml, BackendType backend)
    {
        var allocator = Ggml(ggml);
        string path = Mmproj(Wide, $"residency-{backend}");
        IntPtr[] keys;
        using (var fits = new QwenVLVisionTower(path, allocator, backend) { ServesExpertsFromHostForTests = false })
        {
            fits.WarmUp();
            keys = BindingKeys(fits);
            Assert.True(Bound(keys) > 0, "the warm-up bound none of the tower's weights");
        }
        Assert.Equal(0, Bound(keys));

        using var tight = new QwenVLVisionTower(path, allocator, backend) { ServesExpertsFromHostForTests = true };
        tight.WarmUp();
        keys = BindingKeys(tight);
        Assert.Equal(0, Bound(keys));

        float[] pixels = Pixels(3);
        tight.BeginMediaPreparation();
        tight.BeginMediaPreparation();
        using Tensor first = tight.Encode(pixels, Height, Width);
        long bound = Bound(keys);
        Assert.True(bound > 0, "the encode bound none of the tower's weights");
        tight.EndMediaPreparation();
        Assert.Equal(bound, Bound(keys));
        tight.EndMediaPreparation();
        Assert.Equal(0, Bound(keys));

        using Tensor second = tight.Encode(pixels, Height, Width);
        Assert.Equal(Values(first), Values(second));
        Assert.Equal(bound, Bound(keys));
    }

    /// <summary>The host addresses the GGML executor binds the tower's weights under.</summary>
    private static IntPtr[] BindingKeys(QwenVLVisionTower tower)
        => tower.Weights.Names.Select(n => tower.Weights.Get(n))
            .Select(w => w.Quantized != null ? w.Quantized.Data : TensorComputePrimitives.GetStoragePointer(w.Dense)).ToArray();

    private static long Bound(IntPtr[] keys) => keys.Sum(k => Math.Abs(GgmlBasicOps.CachedBufferBytes(k)));

    // ================================================================ helpers

    private static GgmlAllocator Ggml(GgmlBackendType backend) => new(new GgmlContext([0], backend), 0);

    private static float[] Pixels(int seed)
    {
        var data = new float[3 * Height * Width];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)Math.Sin((i + 1) * 0.013 * seed + seed);
        return data;
    }

    private static float[] Values(Tensor t)
    {
        using var contiguous = t.IsContiguous() ? null : Ops.NewContiguous(t);
        return (contiguous ?? t).GetElementsAsFloat((int)t.ElementCount());
    }

    private static float MaxAbsDiff(float[] a, float[] b)
    {
        float max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    /// <summary>Relative L2 distance of <paramref name="actual"/> from <paramref name="expected"/> within
    /// <paramref name="tolerance"/>.</summary>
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
