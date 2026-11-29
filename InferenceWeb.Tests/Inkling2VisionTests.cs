// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Inkling 2's vision input: the tower (<see cref="Inkling2VisionTower"/>) against an independent double-precision forward of
/// llama.cpp's graph on a synthetic mmproj (<see cref="Inkling2VisionSynthetic"/>), the real mmproj against rows llama.cpp
/// printed, the preprocessing, and the template's image blocks.
/// </summary>
public sealed class Inkling2VisionTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>
    /// The bound on each grid's relative L2 distance to the reference, and on its largest difference over the reference's
    /// largest value. The managed executor multiplies the F32 weights in F32 (measured under 1e-6); GGML's flash attention
    /// reads F16 keys and values, as llama.cpp's does. A dropped CLS row, layer scale or rotary half, a transposed position
    /// grid or another merge order is O(0.1) or more.
    /// </summary>
    private const double Bound = 3e-3;

    /// <summary>Patch grids (across, down): one block, the position grid's own side (no resampling), wider, taller, and both
    /// resampled.</summary>
    private static readonly (int W, int H)[] Grids = { (2, 2), (4, 4), (6, 4), (2, 8), (8, 6) };

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-ink2-vision-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Mmproj(string name, bool adapterBiases = false)
    {
        Directory.CreateDirectory(_dir);
        return Inkling2VisionSynthetic.Write(Path.Combine(_dir, name + ".gguf"), adapterBiases: adapterBiases);
    }

    private static Inkling2VisionTower Tower(MuseGlimmerVisionTowerTests.Lane lane, string mmproj)
    {
        using var gguf = new GgufFile(mmproj);
        return new Inkling2VisionTower(gguf, lane.Allocator, lane.Backend);
    }

    private void Verify(BackendType backend, bool adapterBiases = false)
    {
        string mmproj = Mmproj(adapterBiases ? "biased" : "plain", adapterBiases);
        using var lane = new MuseGlimmerVisionTowerTests.Lane(backend);
        using Inkling2VisionTower tower = Tower(lane, mmproj);
        int unit = Inkling2VisionSynthetic.Patch;
        foreach ((int gw, int gh) in Grids)
        {
            int width = gw * unit, height = gh * unit;
            float[] pixels = Inkling2VisionSynthetic.Pixels(width, height, (uint)(gw * 31 + gh));
            float[] rows = tower.EncodeToHost(pixels, width, height, out int tokens);
            float[] expected = Inkling2VisionSynthetic.Reference(mmproj, pixels, width, height);
            Assert.Equal(gw * gh / 4, tokens);
            Assert.Equal(expected.Length, rows.Length);
            (double l2, double max) = Distance(rows, expected);
            output.WriteLine($"{backend} {gw}x{gh} patches: relative L2 {l2:E2}, largest difference {max:E2}");
            Assert.True(l2 < Bound && max < Bound, $"{backend} {gw}x{gh}: relative L2 {l2:E2}, largest difference {max:E2}");
        }
    }

    [Fact]
    public void TowerOnTheManagedBackendGivesTheReferenceRows() => Verify(BackendType.Cpu);

    [Fact]
    public void TowerAppliesTheAdapterBiasesWhenTheMmprojHasThem() => Verify(BackendType.Cpu, adapterBiases: true);

    [GgmlFact(BackendType.GgmlCpu)]
    public void TowerOnGgmlCpuGivesTheReferenceRows() => Verify(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void TowerOnGgmlMetalGivesTheReferenceRows() => Verify(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void TowerOnGgmlCudaGivesTheReferenceRows() => Verify(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void TowerOnGgmlVulkanGivesTheReferenceRows() => Verify(BackendType.GgmlVulkan);

    /// <summary>A large image runs as programs over consecutive layer ranges when the caller can yield between them; the rows
    /// are the one program's.</summary>
    [Fact]
    public void TowerSplitIntoPartsGivesTheOneProgramsRows()
    {
        string mmproj = Mmproj("parts");
        using var lane = new MuseGlimmerVisionTowerTests.Lane(BackendType.Cpu);
        using Inkling2VisionTower tower = Tower(lane, mmproj);
        int unit = Inkling2VisionSynthetic.Patch, width = 8 * unit, height = 6 * unit;
        float[] pixels = Inkling2VisionSynthetic.Pixels(width, height, 7);
        float[] whole = tower.EncodeToHost(pixels, width, height, out _);
        Assert.Equal(1, tower.LastParts);
        tower.YieldPatches = 16;
        int yields = 0;
        float[] parts = tower.EncodeToHost(pixels, width, height, out _, () => yields++);
        Assert.Equal(Inkling2VisionSynthetic.Layers, tower.LastParts);
        Assert.Equal(tower.LastParts - 1, yields);
        (double l2, _) = Distance(parts, whole);
        Assert.True(l2 < 1e-5, $"relative L2 {l2:E2}");
    }

    /// <summary>The position grid is resampled with ggml's flagless bilinear interpolate: a grid of the table's side reads it as
    /// it is, and a 2 x 2 grid over a 4 x 4 table reads each 2 x 2 corner's mean (source coordinates 0.5 and 2.5).</summary>
    [Fact]
    public void PositionGridResamplesAsGgmlsBilinearInterpolate()
    {
        const int side = 4, width = 1;
        var table = new float[side * side];
        for (int i = 0; i < table.Length; i++) table[i] = i;
        Assert.Equal(table, Inkling2VisionTower.ResamplePositionTable(table, side, width, side, side));
        float[] half = Inkling2VisionTower.ResamplePositionTable(table, side, width, 2, 2);
        Assert.Equal(new[] { 2.5f, 4.5f, 10.5f, 12.5f }, half);
        // Wider than the table: the edge columns clamp, the rows stay the table's.
        float[] wide = Inkling2VisionTower.ResamplePositionTable(table, side, width, 8, 4);
        Assert.Equal(0f, wide[0]);
        Assert.Equal(3f, wide[7]);
        Assert.Equal(0.25f, wide[1], 5);
        Assert.Equal(4f, wide[8]);
    }

    // ---------------------------------------------------------------- the real mmproj against llama.cpp

    /// <summary>
    /// The real mmproj (<c>mmproj-Inkling-2-Mini-BF16.gguf</c>, <c>TS_TEST_INKLING2_MMPROJ</c>) on llama-mtmd-debug's
    /// "rainbow" input fed to the tower as it is (no preprocessing), square (160 x 160, its position grid resampled from 32 x 32
    /// to 8 x 8) and not (200 x 120: 10 x 6 patches, which a transposed grid would get wrong): the first and last three
    /// values of the first and last three rows, and the sum, as llama.cpp <c>8e23278</c> printed them (`llama-mtmd-debug -p
    /// encode --image rainbow -ngl 0 --no-mmproj-offload`; the 200 x 120 one with the debug tool given a height). llama.cpp
    /// rounds the activations of its BF16 products to BF16 on the CPU, so the values are held to 1e-2 and the sum to 1.
    /// </summary>
    [ModelFact("TS_TEST_INKLING2_MMPROJ")]
    public void RealTowerGivesTheRowsLlamaCppPrinted()
    {
        string mmproj = Environment.GetEnvironmentVariable("TS_TEST_INKLING2_MMPROJ")!;
        if (Directory.Exists(mmproj))
            mmproj = Directory.GetFiles(mmproj, "*mmproj*Inkling*.gguf", SearchOption.AllDirectories)[0];
        using var lane = new MuseGlimmerVisionTowerTests.Lane(BackendType.Cpu);
        using Inkling2VisionTower tower = Tower(lane, mmproj);
        Check(tower, 160, 160, -56.785721, new[]
        {
            new[] { -0.2719, -0.0661, -0.2483, 0.1011, 0.1779, -0.0859 },
            new[] { -0.3234, -0.0592, -0.1735, -0.0658, 0.2664, -0.0012 },
            new[] { -0.3836, 0.0086, -0.1432, -0.0248, 0.4493, 0.0308 },
            new[] { -0.2151, 0.1339, -0.0233, 0.0471, 0.2328, -0.1016 },
            new[] { -0.3045, 0.0767, 0.0285, 0.1708, 0.1292, -0.0248 },
            new[] { -0.0880, 0.2412, 0.1166, 0.1902, -0.1283, 0.0316 },
        });
        Check(tower, 200, 120, -55.740543, new[]
        {
            new[] { -0.2148, 0.0405, -0.2184, 0.0857, 0.2425, -0.0917 },
            new[] { -0.1570, 0.0453, -0.1824, -0.0383, 0.3446, -0.1173 },
            new[] { -0.2378, 0.0245, -0.0754, 0.0059, 0.2247, -0.0498 },
            new[] { -0.2046, 0.0719, 0.0496, 0.0939, 0.2341, -0.1398 },
            new[] { -0.3948, -0.0228, -0.0321, 0.0073, 0.1209, -0.0926 },
            new[] { -0.0321, 0.3832, 0.1343, 0.1936, -0.1107, -0.0465 },
        });

        void Check(Inkling2VisionTower t, int width, int height, double sum, double[][] corners)
        {
            float[] rows = t.EncodeToHost(Rainbow(width, height), width, height, out int tokens);
            int dim = t.ProjectionDim;
            Assert.Equal(width / 40 * (height / 40), tokens);
            double total = 0;
            foreach (float v in rows) total += v;
            output.WriteLine($"{width}x{height}: sum {total:F4} (llama.cpp {sum:F4})");
            Assert.True(Math.Abs(total - sum) < 1.0, $"{width}x{height}: sum {total:F4}, llama.cpp {sum:F4}");
            int[] rowIndex = { 0, 1, 2, tokens - 3, tokens - 2, tokens - 1 };
            for (int r = 0; r < 6; r++)
                for (int j = 0; j < 6; j++)
                {
                    int column = j < 3 ? j : dim - 6 + j;
                    double got = rows[(long)rowIndex[r] * dim + column];
                    Assert.True(Math.Abs(got - corners[r][j]) < 1e-2,
                        $"{width}x{height} row {rowIndex[r]} column {column}: {got:F4}, llama.cpp {corners[r][j]:F4}");
                }
        }
    }

    /// <summary>llama-mtmd-debug's "rainbow" (hue by angle, saturation by distance from the centre) as channel-first [3, h, w]
    /// values in [0, 1], in its float arithmetic.</summary>
    private static float[] Rainbow(int width, int height)
    {
        var px = new float[3 * width * height];
        float cx = width / 2.0f, cy = height / 2.0f;
        float maxDist = MathF.Sqrt(cx * cx + cy * cy);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                float dx = x - cx, dy = y - cy;
                float hue = MathF.Atan2(dy, dx) / (2.0f * 3.14159265f);
                if (hue < 0) hue += 1.0f;
                float sat = MathF.Min(MathF.Sqrt(dx * dx + dy * dy) / maxDist, 1.0f);
                float h6 = hue * 6.0f;
                int i6 = (int)h6;
                float f = h6 - i6, p = 1.0f - sat, q = 1.0f - sat * f, t = 1.0f - sat * (1.0f - f);
                (float r, float g, float b) = (i6 % 6) switch
                {
                    0 => (1f, t, p),
                    1 => (q, 1f, p),
                    2 => (p, 1f, t),
                    3 => (p, q, 1f),
                    4 => (t, p, 1f),
                    _ => (1f, p, q),
                };
                int i = y * width + x;
                px[i] = r;
                px[width * height + i] = g;
                px[2 * width * height + i] = b;
            }
        return px;
    }

    // ---------------------------------------------------------------- preprocessing

    /// <summary>An image keeps its size, padded on the right and the bottom to whole 40-pixel blocks with llama.cpp's value -1
    /// before the normalization; its own pixels are u8 / 255 normalized by 0.5 / 0.5.</summary>
    [Fact]
    public void ProcessorPadsToWholeBlocksWithTheReferencesValue()
    {
        var processor = new Inkling2ImageProcessor();
        const int w = 50, h = 30;
        var rgba = new byte[w * h * 4];
        for (int i = 0; i < w * h; i++)
        {
            rgba[4 * i] = 255;
            rgba[4 * i + 1] = 0;
            rgba[4 * i + 2] = 51;
            rgba[4 * i + 3] = 255;
        }
        var (pixels, width, height) = processor.ProcessRgba(rgba, w, h);
        Assert.Equal((80, 40), (width, height));
        Assert.Equal(2, processor.TokenCount(w, h));
        int plane = width * height;
        Assert.Equal(1f, pixels[0], 5);
        Assert.Equal(-1f, pixels[plane], 5);
        Assert.Equal(51 / 255f / 0.5f - 1f, pixels[2 * plane], 5);
        float pad = (-1f / 255f - 0.5f) / 0.5f;
        Assert.Equal(pad, pixels[w], 5);                        // right of the image, first row
        Assert.Equal(pad, pixels[h * width], 5);                // below it, first column
        Assert.Equal(pad, pixels[2 * plane + plane - 1], 5);    // the last pixel of the last plane
    }

    /// <summary>Above 4096 blocks once padded, an image is scaled to aligned sides under the cap, keeping its aspect
    /// (llama.cpp's calc_size_preserved_ratio); at or under the cap it keeps its size.</summary>
    [Fact]
    public void ProcessorScalesOnlyImagesAboveTheTokenCap()
    {
        var processor = new Inkling2ImageProcessor();
        Assert.Equal((760, 440, false), processor.ContentSize(760, 440));
        Assert.Equal((2560, 2560, false), processor.ContentSize(2560, 2560));   // 64 x 64 blocks: the cap exactly
        var (w, h, resized) = processor.ContentSize(4000, 3000);
        Assert.True(resized);
        Assert.Equal(0, w % 40);
        Assert.Equal(0, h % 40);
        Assert.True(w / 40 * (h / 40) <= 4096, $"{w}x{h}");
        Assert.Equal(4000.0 / 3000, (double)w / h, 1);
    }

    // ---------------------------------------------------------------- the template

    /// <summary>Each image is its own message block before the message's text, after a text block of its time when it has
    /// one, as the published template renders an image content part.</summary>
    [Fact]
    public void TemplateGivesEachImageItsOwnBlock()
    {
        var messages = new List<ChatMessage>
        {
            new() { Role = "system", Content = "S" },
            new()
            {
                Role = "user",
                Content = "Q",
                ImagePaths = new List<string> { "a.jpg", "b.jpg" },
                ImageTimestamps = new List<double?> { 0.0, 4.5 },
            },
            new() { Role = "user", Content = "", ImagePaths = new List<string> { "c.jpg" } },
        };
        string prompt = ChatTemplate.RenderInkling2(messages);
        const string image = "<|content_image|><|unused_200054|><|end_message|>";
        Assert.Equal(
            "<|message_system|><|content_text|>S<|end_message|>" +
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" +
            "<|message_user|><|content_text|>0.0 s<|end_message|><|message_user|>" + image +
            "<|message_user|><|content_text|>4.5 s<|end_message|><|message_user|>" + image +
            "<|message_user|><|content_text|>Q<|end_message|>" +
            "<|message_user|>" + image,
            prompt);
    }

    private static (double L2, double Max) Distance(float[] got, float[] expected)
    {
        double diff = 0, norm = 0, max = 0, scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = got[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
            max = Math.Max(max, Math.Abs(d));
            scale = Math.Max(scale, Math.Abs(expected[i]));
        }
        return (Math.Sqrt(diff / Math.Max(norm, 1e-30)), max / Math.Max(scale, 1e-30));
    }
}
