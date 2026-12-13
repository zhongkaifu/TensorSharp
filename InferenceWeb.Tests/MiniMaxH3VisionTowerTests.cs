// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.QwenImage;

namespace InferenceWeb.Tests;

/// <summary>
/// MiniMax-H3's vision tower: <see cref="MiniMaxH3VisionEncoder"/> over the Qwen-VL graph tower loaded from a text-encoder
/// GGUF in H3's layout (<see cref="QwenVLSyntheticMmprojBuilder.WriteMiniMaxH3"/>: Hugging Face names, no vision metadata,
/// one Conv3d patch kernel) against the independent double-precision reference (<see cref="QwenVLTowerReference"/>) of the
/// same values under the mmproj names, on every executor: the name mapping, the patch kernel's temporal slices, the
/// hyperparameters read from shapes, the DeepStack mergers at the blocks a 24-block tower taps (5, 11, 17), H3's GELU
/// variants (tanh in the blocks, erf in the mergers) and its pixel mapping (channel-first, clamped, to [-1, 1]); and each
/// backend's weight format. A wiring and arithmetic fixture; the real tower is measured against transformers by
/// eng/minimax-h3-vision-reference.py.
/// </summary>
public sealed class MiniMaxH3VisionTowerTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "h3-vision-tower-" + Guid.NewGuid().ToString("N"));

    /// <summary>24 blocks of 256 wide (H3's sixteen heads, 16 wide), BF16 product weights (H3's format), a 4 x 4 position
    /// grid, the DeepStack mergers where a 24-block Qwen3-VL tower taps them.</summary>
    private static readonly QwenVLSyntheticMmprojBuilder.Spec Spec = new()
    {
        ImageSize = 64, Hidden = 256, Intermediate = 64, Heads = 16, Blocks = 24, ProjectionDim = 32,
        DeepStack = new[] { 5, 11, 17 }, BF16 = true,
    };

    private const int Height = 64, Width = 96;

    public MiniMaxH3VisionTowerTests() => Directory.CreateDirectory(_directory);

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, true);
    }

    [Fact]
    public void ManagedTowerMatchesTheReference() => AssertMatchesReference(new CpuAllocator(BlasEnum.DotNet), BackendType.Cpu, 2e-5);

    [GgmlFact(BackendType.GgmlCpu)]
    public void GgmlCpuTowerMatchesTheReference() => AssertMatchesReference(Ggml(GgmlBackendType.Cpu), BackendType.GgmlCpu, 1e-3);

    [GgmlFact(BackendType.GgmlMetal)]
    public void GgmlMetalTowerMatchesTheReference() => AssertMatchesReference(Ggml(GgmlBackendType.Metal), BackendType.GgmlMetal, 5e-3);

    [GgmlFact(BackendType.GgmlCuda)]
    public void GgmlCudaTowerMatchesTheReference() => AssertMatchesReference(Ggml(GgmlBackendType.Cuda), BackendType.GgmlCuda, 5e-3);

    [MlxFact]
    public void MlxTowerMatchesTheReference() => AssertMatchesReference(new MlxAllocator(), BackendType.Mlx, 5e-3);

    [CudaFact]
    public void DirectCudaTowerMatchesTheReference() => AssertMatchesReference(new CudaAllocator(0), BackendType.Cuda, 5e-3);

    /// <summary>
    /// The weights each backend multiplies (the tower's policy for the backend, built on the managed executor so that no device
    /// is needed): H3's BF16 product weights stay views of the mapped file on the managed executor, ggml_metal, ggml_cuda, MLX
    /// and direct CUDA, F32 copies on ggml_cpu and ggml_vulkan (ggml-cpu's BF16 products round the activations to BF16).
    /// </summary>
    [Theory]
    [InlineData(BackendType.Cpu, (int)GgmlTensorType.BF16, true)]
    [InlineData(BackendType.GgmlMetal, (int)GgmlTensorType.BF16, true)]
    [InlineData(BackendType.Mlx, (int)GgmlTensorType.BF16, true)]
    [InlineData(BackendType.Cuda, (int)GgmlTensorType.BF16, true)]
    [InlineData(BackendType.GgmlCuda, (int)GgmlTensorType.BF16, true)]
    [InlineData(BackendType.GgmlCpu, (int)GgmlTensorType.F32, false)]
    [InlineData(BackendType.GgmlVulkan, (int)GgmlTensorType.F32, false)]
    public void ProductWeightsTakeTheBackendsFormat(BackendType backend, int format, bool mapped)
    {
        string path = QwenVLSyntheticMmprojBuilder.WriteMiniMaxH3(Path.Combine(_directory, $"weights-{backend}.gguf"), Spec);
        using var gguf = new GgufFile(path);
        var allocator = new CpuAllocator(BlasEnum.DotNet);
        using var tower = QwenVLVisionTower.FromMiniMaxH3(gguf, allocator, backend, new ManagedGraphExecutor(allocator));
        foreach (string name in new[] { "v.blk.0.attn_qkv.weight", "v.blk.23.ffn_down.weight", "mm.0.weight", "v.deepstack.17.fc2.weight" })
        {
            NetworkWeight w = tower.Weights.Get(name);
            Assert.Equal(format, w.Quantized?.GgmlType ?? (int)GgmlTensorType.F32);
            Assert.Equal(mapped, w.Quantized != null && !w.OwnsQuantized);
        }
    }

    /// <summary>The towers H3's text encoders carry have 24 or 27 blocks; their DeepStack taps follow the depth.</summary>
    [Fact]
    public void DeepStackTapsFollowTheDepth()
    {
        Assert.Equal(new[] { 8, 16, 24 }, QwenVLVisionTower.MiniMaxH3DeepStackBlocks(27));
        Assert.Equal(new[] { 5, 11, 17 }, QwenVLVisionTower.MiniMaxH3DeepStackBlocks(24));
        Assert.Throws<NotSupportedException>(() => QwenVLVisionTower.MiniMaxH3DeepStackBlocks(12));
    }

    private void AssertMatchesReference(IAllocator allocator, BackendType backend, double tolerance)
    {
        string path = QwenVLSyntheticMmprojBuilder.WriteMiniMaxH3(Path.Combine(_directory, $"tower-{backend}.gguf"), Spec);
        using var gguf = new GgufFile(path);
        using var vision = new MiniMaxH3VisionEncoder(gguf, backend, allocator);
        Assert.Equal(Spec.Blocks, vision.NumBlocks);
        Assert.Equal(Spec.Hidden, vision.Dim);
        Assert.Equal(Spec.ProjectionDim, vision.OutDim);
        RgbImage still = Image(1), next = Image(2);
        int tokens = Height / 32 * (Width / 32), proj = Spec.ProjectionDim, columns = proj * (1 + Spec.DeepStack.Length);

        foreach ((RgbImage second, string what) in new[] { ((RgbImage)null, "still image"), (next, "frame pair") })
        {
            MiniMaxH3VisionOutput output = vision.Encode(still, second);
            Assert.Equal(tokens, output.TokenCount);
            Assert.Equal((Height / 16, Width / 16), (output.GridHeight, output.GridWidth));
            Assert.Equal(Spec.DeepStack.Length, output.DeepStack.Length);
            float[] expected = QwenVLTowerReference.Encode(Spec, MiniMaxH3VisionEncoder.TowerPixels(still),
                second == null ? null : MiniMaxH3VisionEncoder.TowerPixels(second), Height, Width, blockErf: false, mergerErf: true,
                withTaps: true);
            for (int part = 0; part <= Spec.DeepStack.Length; part++)
            {
                var columnsOf = new float[tokens * proj];
                for (int t = 0; t < tokens; t++) Array.Copy(expected, (long)t * columns + part * proj, columnsOf, (long)t * proj, proj);
                AssertClose(columnsOf, part == 0 ? output.Merged : output.DeepStack[part - 1], tolerance,
                    $"{backend} {what} {(part == 0 ? "merged rows" : $"DeepStack tap {part - 1}")}");
            }
        }
    }

    // ================================================================ helpers

    private static GgmlAllocator Ggml(GgmlBackendType backend) => new(new GgmlContext([0], backend), 0);

    /// <summary>An image whose values pass both ends of [0, 1], so the clamp is exercised.</summary>
    private static RgbImage Image(int seed)
    {
        var data = new float[3 * Height * Width];
        for (int i = 0; i < data.Length; i++)
            data[i] = 0.5f + 0.6f * (float)Math.Sin((i + 1) * 0.013 * seed + seed);
        return new RgbImage(Width, Height, data);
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
