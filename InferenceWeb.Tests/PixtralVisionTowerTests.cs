// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;
using Lane = InferenceWeb.Tests.MuseGlimmerVisionTowerTests.Lane;

namespace InferenceWeb.Tests;

/// <summary>
/// The Pixtral vision tower (<see cref="PixtralVisionTower"/>) against an independent double-precision forward of llama.cpp's graph over a
/// synthetic mmproj (<see cref="PixtralVisionSynthetic"/>) on every executor, and its preprocessing (<see cref="PixtralImageProcessor"/>)
/// against sizes and pixels of llama.cpp's own (b13665, <c>mtmd_image_preprocessor_longest_edge</c>).
/// </summary>
public sealed class PixtralVisionTowerTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>
    /// The bound on an image's relative L2 distance to the reference and on its largest difference over the reference's largest value.
    /// The managed executor multiplies in F32; the others round keys and values, or operands, to F16 as their policies say. A rotary
    /// with rows and columns exchanged or with both halves at the same frequencies, a block's patches in another order, the other GELU or
    /// a missing norm weight is at least O(1e-2) on this fixture (<see cref="TheReferenceTellsWrongTowersApart"/>).
    /// </summary>
    private const double Bound = 3e-3;

    /// <summary>Patch grids (across, down): one merged token, a row of them, a column, wider, taller.</summary>
    private static readonly (int W, int H)[] Grids = { (2, 2), (6, 2), (2, 8), (8, 4), (6, 10) };

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-pixtral-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Mmproj(PixtralVisionSynthetic shape)
    {
        Directory.CreateDirectory(_dir);
        return shape.Write(Path.Combine(_dir, Guid.NewGuid().ToString("N") + ".gguf"));
    }

    private static PixtralVisionTower Tower(Lane lane, string mmproj) => new(mmproj, lane.Allocator, lane.Backend);

    private static (int Width, int Height, float[] Pixels) Image((int W, int H) grid, uint seed, int patch = 4)
        => (grid.W * patch, grid.H * patch, MuseGlimmerVisionSynthetic.Pixels(grid.W * patch, grid.H * patch, seed));

    private static float[] Encode(PixtralVisionTower tower, (int Width, int Height, float[] Pixels) image, Action betweenParts = null)
    {
        using Tensor rows = tower.Encode(image.Pixels, image.Width, image.Height, betweenParts);
        Assert.Equal(new long[] { tower.Rows(image.Width, image.Height), tower.ProjectionDim }, rows.Sizes.ToArray());
        return rows.GetElementsAsFloat((int)rows.ElementCount());
    }

    private static double Distance(float[] reference, float[] actual)
    {
        (double l2, double max) = MuseGlimmerVisionTowerTests.Distance(reference, actual);
        return Math.Max(l2, max);
    }

    private void Verify(BackendType backend, double bound = Bound)
    {
        using var lane = new Lane(backend);
        foreach (PixtralVisionSynthetic heads in new[] { PixtralVisionSynthetic.Small, PixtralVisionSynthetic.WideHeads })
            foreach (SyntheticGguf.GgmlType products in new[] { SyntheticGguf.GgmlType.BF16, SyntheticGguf.GgmlType.F16, SyntheticGguf.GgmlType.F32 })
            {
                string mmproj = Mmproj(heads with { Products = products, ProjectorBiases = products == SyntheticGguf.GgmlType.F16 });
                using PixtralVisionTower tower = Tower(lane, mmproj);
                double worst = 0;
                uint seed = 1;
                foreach (var grid in Grids)
                {
                    var image = Image(grid, seed++);
                    worst = Math.Max(worst, Distance(PixtralVisionSynthetic.Reference(mmproj, image.Pixels, image.Width, image.Height), Encode(tower, image)));
                }
                output.WriteLine($"{backend}, {tower.Graph.Executor.GetType().Name}, heads of {tower.HeadDim}, {products} products: worst {worst:E2}");
                Assert.True(worst < bound, $"{backend}, heads of {tower.HeadDim}, {products} products: {worst:E2} from the reference");
            }
    }

    [Fact]
    public void TowerOnTheManagedBackendGivesTheReferenceRows() => Verify(BackendType.Cpu, 1e-5);

    [GgmlFact(BackendType.GgmlCpu)]
    public void TowerOnGgmlCpuGivesTheReferenceRows() => Verify(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void TowerOnGgmlMetalGivesTheReferenceRows() => Verify(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void TowerOnGgmlCudaGivesTheReferenceRows() => Verify(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void TowerOnGgmlVulkanGivesTheReferenceRows() => Verify(BackendType.GgmlVulkan);

    [MlxFact]
    public void TowerOnMlxGivesTheReferenceRows() => Verify(BackendType.Mlx);

    [CudaFact]
    public void TowerOnDirectCudaGivesTheReferenceRows() => Verify(BackendType.Cuda);

    /// <summary>The fixture tells the mistakes apart that a tower could make without failing: each change of the mmproj below is what one of
    /// them amounts to.</summary>
    [Fact]
    public void TheReferenceTellsWrongTowersApart()
    {
        using var lane = new Lane(BackendType.Cpu);
        PixtralVisionSynthetic shape = PixtralVisionSynthetic.Small;
        string mmproj = Mmproj(shape);
        var image = Image((6, 10), 5);
        float[] reference = PixtralVisionSynthetic.Reference(mmproj, image.Pixels, image.Width, image.Height);
        using PixtralVisionTower tower = Tower(lane, mmproj);
        Assert.True(Distance(reference, Encode(tower, image)) < 1e-5);
        // Rows and columns exchanged: the transposed picture's tokens are not the picture's, transposed.
        var turned = new float[image.Pixels.Length];
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < image.Height; y++)
                for (int x = 0; x < image.Width; x++)
                    turned[(c * image.Width + x) * image.Height + y] = image.Pixels[(c * image.Height + y) * image.Width + x];
        float[] other = Encode(tower, (image.Height, image.Width, turned));
        int d = tower.ProjectionDim, across = 3, down = 5;
        double worst = 0;
        for (int y = 0; y < down; y++)
            for (int x = 0; x < across; x++)
                worst = Math.Max(worst, Distance(reference.AsSpan((y * (across + 1) + x) * d, d).ToArray(), other.AsSpan((x * (down + 1) + y) * d, d).ToArray()));
        output.WriteLine($"transposed picture: {worst:E2}");
        Assert.True(worst > 1e-2, $"{worst:E2}");
        // Another base of the rotary, and another eps of the norms.
        foreach ((string key, float value) in new[] { ("clip.rope.freq_base", 100f), ("clip.vision.attention.layer_norm_epsilon", 0.5f) })
        {
            string changed = Mmproj(shape with { Metadata = kv => { kv.RemoveAll(e => e.Key == key); kv.Add(new SyntheticGguf.F32 { Key = key, V = value }); } });
            using PixtralVisionTower wrong = Tower(lane, changed);
            double distance = Distance(reference, Encode(wrong, image));
            output.WriteLine($"{key} {value}: {distance:E2}");
            Assert.True(distance > 1e-2, $"{key}: {distance:E2}");
        }
    }

    /// <summary>The rows are the merged tokens in raster order with the mmproj's break row after each row of them but the last.</summary>
    [Fact]
    public void ABreakRowEndsEachRowOfTokensButTheLast()
    {
        using var lane = new Lane(BackendType.Cpu);
        string mmproj = Mmproj(PixtralVisionSynthetic.Small);
        using PixtralVisionTower tower = Tower(lane, mmproj);
        float[] lineBreak = SyntheticGguf.Gen("v.token_embd.img_break", 0.5f, tower.ProjectionDim).Data;
        foreach (var (grid, rows, breaks) in new[]
        {
            ((2, 2), 1, Array.Empty<int>()), ((8, 2), 4, Array.Empty<int>()), ((2, 6), 5, new[] { 1, 3 }), ((6, 6), 11, new[] { 3, 7 }),
        })
        {
            float[] values = Encode(tower, Image(grid, 3));
            Assert.Equal(rows, values.Length / tower.ProjectionDim);
            Assert.Equal(breaks, Enumerable.Range(0, rows).Where(r => values.AsSpan(r * tower.ProjectionDim, tower.ProjectionDim).SequenceEqual(lineBreak)));
        }
    }

    /// <summary>A large image runs as programs over consecutive blocks when the caller can yield between them, several images take turns on
    /// one tower, and the attention may run in pieces of query rows: the rows stay those of one image alone in one program.</summary>
    [Fact]
    public void PartsPiecesAndOtherImagesLeaveTheRowsAlone()
    {
        foreach (BackendType backend in new[] { BackendType.Cpu, TestGates.PinnedGgmlBackend })
        {
            using var lane = new Lane(backend);
            string mmproj = Mmproj(PixtralVisionSynthetic.Small);
            using PixtralVisionTower tower = Tower(lane, mmproj);
            var (a, b) = (Image((8, 6), 21), Image((4, 10), 22));
            float[] one = Encode(tower, a), otherOne = Encode(tower, b);
            Assert.Equal(1, tower.LastParts);
            Assert.Equal(one, Encode(tower, a));
            tower.YieldPatches = 16;
            int yields = 0;
            float[] parts = Encode(tower, a, () => yields++);
            Assert.Equal((3, 2), (tower.LastParts, yields));
            Assert.Equal(1, tower.PartsFor(48, canYield: false));
            tower.AttentionChunkRows = 10;
            double split = Distance(one, parts), pieces = Distance(one, Encode(tower, a)), other = Distance(otherOne, Encode(tower, b));
            output.WriteLine($"{backend}: in 3 programs {split:E2}, attention in pieces {pieces:E2} and {other:E2}");
            // (A GPU's attention of a few query rows is another kernel than that of many, and ggml-cpu's product of a last odd row than a pair's.)
            double kernels = backend is BackendType.Cpu or BackendType.GgmlCpu ? 1e-5 : 1e-3;
            Assert.True(split <= 1e-6 && pieces <= kernels && other <= kernels, $"{backend}: {split:E2} {pieces:E2} {other:E2}");
        }
    }

    /// <summary>A feed-forward's gated rows have no norm: past 65,504, where an F16 is infinite, they still give the reference's rows on the
    /// executors whose products read rows as F16.</summary>
    [Fact]
    public void GatedRowsPastAnF16GiveTheReferenceRows() => VerifyLargeGatedRows(BackendType.Cpu, TestGates.PinnedGgmlBackend);

    [MlxFact]
    public void GatedRowsPastAnF16GiveTheReferenceRowsOnMlx() => VerifyLargeGatedRows(BackendType.Mlx);

    [CudaFact]
    public void GatedRowsPastAnF16GiveTheReferenceRowsOnDirectCuda() => VerifyLargeGatedRows(BackendType.Cuda);

    private void VerifyLargeGatedRows(params BackendType[] backends)
    {
        foreach (PixtralVisionSynthetic heads in new[] { PixtralVisionSynthetic.Small, PixtralVisionSynthetic.WideHeads })
            foreach (SyntheticGguf.GgmlType products in new[] { SyntheticGguf.GgmlType.BF16, SyntheticGguf.GgmlType.F16 })
            {
                string mmproj = Mmproj(heads with { Products = products, LastGateScale = 1000f });
                var image = Image((8, 6), 31);
                float[] reference = PixtralVisionSynthetic.Reference(mmproj, image.Pixels, image.Width, image.Height, out double largest);
                Assert.True(largest is > 65504 and < 1e8, $"the fixture's gated rows reach {largest:E2}");
                foreach (BackendType backend in backends)
                {
                    using var lane = new Lane(backend);
                    using PixtralVisionTower tower = Tower(lane, mmproj);
                    double distance = Distance(reference, Encode(tower, image));
                    output.WriteLine($"{backend}, heads of {tower.HeadDim}, {products} products, gated rows up to {largest:E2}: {distance:E2}");
                    Assert.True(distance < Bound, $"{backend}, heads of {tower.HeadDim}, {products} products: {distance:E2} from the reference");
                }
            }
    }

    /// <summary>
    /// Beside a text model that serves experts from the host the warm-up places nothing, and the copies of the weights that a request's images
    /// placed are dropped with the last of the requests preparing images; beside one that fits, the warm-up places them and they stay.
    /// (<see cref="GgmlBasicOps.CachedBufferBytes"/> counts a device copy and Metal's wrap of the host's pages alike.)
    /// </summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void CopiesLeaveTheDeviceBesideAModelServingExpertsFromTheHostOnMetal() => VerifyResidency(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void CopiesLeaveTheDeviceBesideAModelServingExpertsFromTheHostOnCuda() => VerifyResidency(BackendType.GgmlCuda);

    private void VerifyResidency(BackendType backend)
    {
        using var lane = new Lane(backend);
        string mmproj = Mmproj(PixtralVisionSynthetic.WideHeads with { Products = SyntheticGguf.GgmlType.BF16 });
        long Bound(PixtralVisionTower tower) => tower.Weights.Names.Select(n => tower.Weights.Get(n))
            .Sum(w => Math.Abs(GgmlBasicOps.CachedBufferBytes(w.Quantized != null ? w.Quantized.Data : TensorComputePrimitives.GetStoragePointer(w.Dense))));

        using (PixtralVisionTower fits = Tower(lane, mmproj))
        {
            fits.ServesExpertsFromHostForTests = false;
            fits.WarmUp();
            Assert.True(Bound(fits) > 0, "the warm-up placed none of the tower's weights");
            fits.BeginMediaPreparation();
            fits.EndMediaPreparation();
            Assert.True(Bound(fits) > 0, "the copies left a device that has room for them");
        }

        using PixtralVisionTower tight = Tower(lane, mmproj);
        tight.ServesExpertsFromHostForTests = true;
        long compute = tight.ComputeBytes((long)tight.ImageProcessor.MaxTokens * 4), whole = tight.ReservedBytes;
        tight.WarmUp();
        Assert.Equal((0L, tight.Weights.BoundBytes + compute), (Bound(tight), whole));
        tight.BeginMediaPreparation();
        tight.BeginMediaPreparation();
        var image = Image((8, 4), 41);
        float[] first = Encode(tight, image);
        long bound = Bound(tight);
        Assert.True(bound > 0, "the image placed none of the tower's weights");
        Assert.Equal(compute, tight.ReservedBytes);
        tight.EndMediaPreparation();
        Assert.Equal(bound, Bound(tight));
        tight.EndMediaPreparation();
        Assert.Equal((0L, whole), (Bound(tight), tight.ReservedBytes));
        Assert.Equal(first, Encode(tight, image));
        Assert.Equal((bound, compute), (Bound(tight), tight.ReservedBytes));
    }

    /// <summary>Where the caches are sized from the device's free memory the tower claims its weights and the largest image's compute, after its
    /// first image only the compute, and nothing once disposed.</summary>
    [Fact]
    public void TheTowerClaimsItsDeviceMemory()
    {
        var backends = new List<BackendType> { BackendType.Cpu, TestGates.PinnedGgmlBackend };
        if (TestGates.CudaSkip == null) backends.Add(BackendType.Cuda);
        foreach (BackendType backend in backends)
        {
            using var lane = new Lane(backend);
            PixtralVisionTower tower = Tower(lane, Mmproj(PixtralVisionSynthetic.Small));
            bool claims = backend is BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.GgmlMetal or BackendType.Cuda;
            long compute = tower.ComputeBytes((long)tower.ImageProcessor.MaxTokens * 4);
            Assert.True(compute > 0);
            Assert.Equal(claims ? tower.Weights.BoundBytes + compute : 0, tower.ReservedBytes);
            Encode(tower, Image((4, 4), 1));
            Assert.Equal(claims ? compute : 0, tower.ReservedBytes);
            tower.Dispose();
            Assert.Equal(0, tower.ReservedBytes);
        }
    }

    /// <summary>A projector this tower does not implement is refused with what it is.</summary>
    [Fact]
    public void AnotherProjectorIsRefused()
    {
        using var lane = new Lane(BackendType.Cpu);
        PixtralVisionSynthetic shape = PixtralVisionSynthetic.Small;
        static Action<List<SyntheticGguf.Kv>> Set(SyntheticGguf.Kv value) => kv => { kv.RemoveAll(e => e.Key == value.Key); kv.Add(value); };
        foreach ((PixtralVisionSynthetic wrong, string says) in new[]
        {
            (shape with { Metadata = Set(new SyntheticGguf.Str { Key = "clip.projector_type", V = "gemma3" }) }, "'gemma3', not 'pixtral'"),
            (shape with { Metadata = Set(new SyntheticGguf.Str { Key = "clip.vision.image_resize_algo", V = "lanczos" }) }, "lanczos"),
            (shape with { Metadata = Set(new SyntheticGguf.Bool { Key = "clip.use_silu", V = false }) }, "SiLU"),
            (shape with { Metadata = Set(new SyntheticGguf.U32 { Key = "clip.vision.attention.head_count", V = 3 }) }, "3 heads"),
            (shape with { Without = "v.token_embd.img_break" }, "v.token_embd.img_break"),
            (shape with { Without = "mm.patch_merger.weight" }, "patch merger"),
            (shape with { Without = "v.blk.2.ffn_up.weight" }, "v.blk.2.ffn_up.weight"),
        })
        {
            string message = Assert.Throws<NotSupportedException>(() => Tower(lane, Mmproj(wrong))).Message;
            Assert.Contains(says, message);
        }
        using PixtralVisionTower tower = Tower(lane, Mmproj(shape));
        Assert.Throws<ArgumentException>(() => tower.Encode(new float[3 * 12 * 8], 12, 8));   // 12 is no multiple of patch * merge
        tower.Dispose();
        Assert.Throws<ObjectDisposedException>(() => tower.Encode(new float[3 * 8 * 8], 8, 8));
    }

    // ---------------------------------------------------------------- preprocessing

    private static PixtralImageProcessor Processor() => new(14, 2, 1540, PixtralVisionSynthetic.Mean, PixtralVisionSynthetic.Std);

    /// <summary>The sizes llama.cpp gives with <c>--image-max-tokens 3025</c>, the model's own limit.</summary>
    [Theory]
    [InlineData(1, 1, 28, 28)]
    [InlineData(28, 28, 28, 28)]
    [InlineData(29, 28, 56, 28)]
    [InlineData(640, 480, 644, 504)]
    [InlineData(777, 1333, 784, 1344)]
    [InlineData(1540, 1540, 1540, 1540)]
    [InlineData(1541, 1541, 1540, 1540)]
    [InlineData(1920, 1080, 1540, 868)]
    [InlineData(3024, 4032, 1176, 1540)]
    [InlineData(3000, 100, 1540, 56)]
    [InlineData(3, 2000, 28, 1540)]
    [InlineData(6000, 2, 1540, 28)]
    public void AnImageGetsTheReferencesSize(int width, int height, int targetWidth, int targetHeight)
        => Assert.Equal((targetWidth, targetHeight), Processor().TargetSize(width, height));

    /// <summary>A side that falls on a half rounds to the even pixel: 3080 x 113 is halved to 56.5, 56 pixels and so two tokens (of 28);
    /// 3080 x 115 to 57.5, 58 and so three.</summary>
    [Fact]
    public void HalvesRoundToEven()
    {
        Assert.Equal((1540, 56), Processor().TargetSize(3080, 113));
        Assert.Equal((1540, 84), Processor().TargetSize(3080, 115));
        Assert.Equal(3025, Processor().MaxTokens);
    }

    /// <summary>
    /// Pixels of llama.cpp's preprocessor for a picture drawn by a formula: enlarged, enlarged and reduced by other amounts a side, reduced, and
    /// not resized. Each case has eight values and the sum of all.
    /// </summary>
    [Fact]
    public void AnImageGetsTheReferencesPixels()
    {
        foreach (var (w, h, tw, th, samples, sum) in new[]
        {
            (37, 23, 56, 28, new[] { (0, 0, 0, -1.811412f), (55, 0, 1, -1.399727f), (0, 27, 2, -0.3648866f), (55, 27, 0, -0.1893364f), (1, 1, 1, -1.129471f), (28, 14, 2, 1.10405f), (18, 5, 0, 1.278245f), (42, 18, 1, 1.583858f) }, 755.415),
            (90, 200, 112, 224, new[] { (0, 0, 0, -1.805056f), (111, 0, 1, 0.4134539f), (0, 223, 2, -0.3263446f), (111, 223, 0, 1.103184f), (1, 1, 1, -1.064463f), (56, 112, 2, 0.6108966f), (37, 44, 0, -1.506677f), (84, 149, 1, 0.7295358f) }, 14006.296),
            (2000, 700, 1540, 560, new[] { (0, 0, 0, -1.76207f), (1539, 0, 1, 0.9297945f), (0, 559, 2, 0.7914214f), (1539, 559, 0, -0.4819804f), (1, 1, 1, -0.7354735f), (770, 280, 2, 0.7722318f), (513, 112, 0, 0.7807329f), (1155, 373, 1, -1.886504f) }, 485654.551),
            (56, 28, 56, 28, new[] { (0, 0, 0, -1.792263f), (55, 0, 1, 0.6191303f), (0, 27, 2, 0.6954504f), (55, 27, 0, -0.2156325f), (1, 1, 1, -0.9416776f), (28, 14, 2, -1.138938f), (18, 5, 0, -0.6973805f), (42, 18, 1, -0.1762814f) }, 838.440),
        })
        {
            var rgba = new byte[4 * w * h];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    for (int c = 0; c < 3; c++) rgba[4 * (y * w + x) + c] = (byte)(x * 7 + y * 13 + c * 29 + x * y % 31 * 5);
                    rgba[4 * (y * w + x) + 3] = 255;
                }
            var (pixels, width, height) = Processor().ProcessRgba(rgba, w, h);
            Assert.Equal((tw, th), (width, height));
            foreach (var (x, y, c, value) in samples) Assert.Equal(value, pixels[(c * th + y) * tw + x], 5e-6f);
            Assert.Equal(sum, pixels.Sum(v => (double)v), 0.02 + 1e-6 * pixels.Length);
        }
    }

    /// <summary>Transparent pixels are over white, as the other families' are.</summary>
    [Fact]
    public void ATransparentImageIsOverWhite()
    {
        byte[] png = MinimalPng(28, 28, (x, y) => x < 14 ? (0, 0, 0, 0) : (0, 0, 0, 255));
        var (pixels, width, height) = Processor().ProcessImage(png);
        Assert.Equal((28, 28), (width, height));
        float white = (1 - PixtralVisionSynthetic.Mean[0]) / PixtralVisionSynthetic.Std[0], black = -PixtralVisionSynthetic.Mean[0] / PixtralVisionSynthetic.Std[0];
        Assert.Equal(white, pixels[0], 1e-5f);
        Assert.Equal(black, pixels[27], 1e-5f);
    }

    /// <summary>An RGBA PNG of <paramref name="pixel"/>'s values.</summary>
    internal static byte[] MinimalPng(int width, int height, Func<int, int, (int R, int G, int B, int A)> pixel)
    {
        var raw = new MemoryStream();
        for (int y = 0; y < height; y++)
        {
            raw.WriteByte(0);
            for (int x = 0; x < width; x++)
            {
                var (r, g, b, a) = pixel(x, y);
                raw.Write(new[] { (byte)r, (byte)g, (byte)b, (byte)a });
            }
        }
        var data = new MemoryStream();
        using (var z = new System.IO.Compression.ZLibStream(data, System.IO.Compression.CompressionLevel.Fastest, leaveOpen: true)) z.Write(raw.ToArray());
        var png = new MemoryStream();
        png.Write(new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
        void Chunk(string type, byte[] body)
        {
            byte[] tagged = System.Text.Encoding.ASCII.GetBytes(type).Concat(body).ToArray();
            Span<byte> word = stackalloc byte[4];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(word, body.Length);
            png.Write(word);
            png.Write(tagged);
            System.Buffers.Binary.BinaryPrimitives.WriteUInt32BigEndian(word, Crc32(tagged));
            png.Write(word);
        }
        var header = new byte[13];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(header, width);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(header.AsSpan(4), height);
        (header[8], header[9]) = (8, 6);
        Chunk("IHDR", header);
        Chunk("IDAT", data.ToArray());
        Chunk("IEND", Array.Empty<byte>());
        return png.ToArray();
    }

    private static uint Crc32(byte[] data)
    {
        uint crc = 0xFFFFFFFF;
        foreach (byte b in data)
        {
            crc ^= b;
            for (int k = 0; k < 8; k++) crc = (crc & 1) != 0 ? 0xEDB88320 ^ (crc >> 1) : crc >> 1;
        }
        return ~crc;
    }
}
