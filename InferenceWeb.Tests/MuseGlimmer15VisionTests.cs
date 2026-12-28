// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models;
using TensorSharp.Runtime;
using Xunit.Abstractions;
using static InferenceWeb.Tests.MuseGlimmerVisionSynthetic;

namespace InferenceWeb.Tests;

/// <summary>
/// The Muse-Glimmer 1.5 vision projector (<c>muse-glimmer-1.5</c>) against what it changes in 1.0's tower, whose rows the
/// frozen legacy goldens hold (<see cref="MuseGlimmerVisionTowerTests"/>): the position grid read in the image's own order,
/// the patch embedding's two temporal kernels, and the 2 x 2 average of a video pair's patches. Synthetic weights; the real
/// projector is compared with llama.cpp's in docs/perf/muse-glimmer-1.5-comparison.md.
/// </summary>
public sealed class MuseGlimmer15VisionTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateDirectory(Path.Combine(Path.GetTempPath(), "ts-mg15-" + Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string Mmproj(PatchKernels kernels)
    {
        string path = Path.Combine(_dir, kernels + ".gguf");
        return File.Exists(path) ? path : Write(path, products: SyntheticGguf.GgmlType.F32, kernels: kernels);
    }

    /// <summary>The reference's grid_sample for <c>indexing="ij"</c> at (H, W) is its <c>"xy"</c> read at (W, H), so the
    /// frozen reference of the exchanged grid is this grid's.</summary>
    [Fact]
    public unsafe void ThePositionGridIsReadInTheImagesOwnOrder()
    {
        var (hidden, cases) = MuseGlimmerVisionPositionGridTests.Load();
        int compared = 0;
        foreach (var c in cases)
        {
            int gridW = c.GridH, gridH = c.GridW;
            var order = Enumerable.Range(0, gridW * gridH).ToArray();
            float[] table = MuseGlimmerVisionPositionGridTests.Table(c.Side, hidden), actual = new float[order.Length * hidden];
            fixed (float* t = table)
            fixed (float* d = actual)
                MuseGlimmerVisionGrid.ResamplePositionTable(t, c.Side, hidden, gridW, gridH, order, d, transposed: false);
            for (int i = 0; i < actual.Length; i++) Assert.Equal(c.Values[i], actual[i], 1e-6f);
            if (gridW != gridH) compared++;
        }
        Assert.True(compared > 5);
        // A table no larger than the grid is read back as it is: row y, column x.
        var ramp = Enumerable.Range(0, 16).Select(i => (float)i).ToArray();
        var same = new float[16];
        fixed (float* t = ramp)
        fixed (float* d = same)
            MuseGlimmerVisionGrid.ResamplePositionTable(t, 4, 1, 4, 4, Enumerable.Range(0, 16).ToArray(), d, transposed: false);
        Assert.Equal(ramp, same);
    }

    [Fact]
    public void OnTheManagedBackend() => Verify(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCpu)]
    public void OnGgmlCpu() => Verify(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnGgmlMetal() => Verify(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public void OnGgmlCuda() => Verify(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void OnGgmlVulkan() => Verify(BackendType.GgmlVulkan);

    [MlxFact]
    public void OnMlx() => Verify(BackendType.Mlx);

    [CudaFact]
    public void OnDirectCuda() => Verify(BackendType.Cuda);

    private void Verify(BackendType backend)
    {
        // MLX's float products on an M5 round toward zero in 19-bit mantissas (TF32): 2.5e-3 measured where ggml_metal and the
        // managed backend are within 1e-3. ggml_cuda asks cuBLAS for TF32 too, which rounds to nearest: 1.1e-3 on Blackwell cards,
        // just under 1e-3 on Ampere.
        double near = backend switch { BackendType.Mlx => 5e-3, BackendType.GgmlCuda => 2e-3, _ => 1e-3 };
        using var lane = new MuseGlimmerVisionTowerTests.Lane(backend);
        using MuseGlimmerVisionTower tower = MuseGlimmerVisionTowerTests.Tower(lane, Mmproj(PatchKernels.Release15));
        using MuseGlimmerVisionTower release10 = MuseGlimmerVisionTowerTests.Tower(lane, Mmproj(PatchKernels.Release10Summed));
        using MuseGlimmerVisionTower swapped = MuseGlimmerVisionTowerTests.Tower(lane, Mmproj(PatchKernels.Release15Swapped));
        using MuseGlimmerVisionTower folded = MuseGlimmerVisionTowerTests.Tower(lane, Mmproj(PatchKernels.Release15Folded));
        Assert.True(tower.SupportsVideo && !release10.SupportsVideo);

        // A still is both frames of its pair: 1.0's tower over the summed kernel, on square grids (one position order).
        float[] square = Pixels(8 * Patch, 8 * Patch, 3), wide = Pixels(8 * Patch, 4 * Patch, 4);
        Check("still, square grid", release10.EncodeToHost(square, 8 * Patch, 8 * Patch, out _), tower.EncodeToHost(square, 8 * Patch, 8 * Patch, out int tokens), near);
        Assert.Equal(16, tokens);
        double parted = Distance(release10.EncodeToHost(wide, 8 * Patch, 4 * Patch, out _), tower.EncodeToHost(wide, 8 * Patch, 4 * Patch, out _));
        Assert.True(parted > 1e-2, $"1.5's position order should differ from 1.0's on a non-square grid (got {parted:E2})");

        // Video: 16 patches a row. The rows are the reference's (post_ln, average, shuffle, adapter) over the layers' output.
        int w = 8 * Patch, h = 4 * Patch;
        float[] a = Pixels(w, h, 5), b = Pixels(w, h, 6);
        float[] pair = tower.EncodeToHost(a, w, h, out tokens, null, b);
        Assert.Equal(2, tokens);
        Check("pair, against the pooled reference", Reference(tower, a, b, w, h), pair, near);
        Check("pair, kernels and frames exchanged", swapped.EncodeToHost(b, w, h, out _, null, a), pair, near);
        Assert.True(Distance(tower.EncodeToHost(b, w, h, out _, null, a), pair) > 1e-2, "the order of a pair's frames matters");

        // One frame twice needs no second product; a folded kernel sees the pair's average.
        Check("one frame twice", tower.EncodeToHost(a, w, h, out _, null, (float[])a.Clone()), tower.EncodeToHost(a, w, h, out _, null, a), near);
        float[] mean = a.Zip(b, (x, y) => 0.5f * (x + y)).ToArray();
        Check("folded kernel", folded.EncodeToHost(mean, w, h, out _, null, mean), folded.EncodeToHost(a, w, h, out _, null, b), near);

        // A pair split into programs is the pair in one.
        tower.YieldPatches = 8;
        int yields = 0;
        Check("split", pair, tower.EncodeToHost(a, w, h, out _, () => yields++, b), 1e-5);
        Assert.Equal(3, yields);
        Assert.Throws<ArgumentException>(() => tower.EncodeToHost(a, 6 * Patch, 4 * Patch, out _, null, b));

        void Check(string what, float[] expected, float[] actual, double bound)
        {
            double d = Distance(expected, actual);
            output.WriteLine($"{backend}: {what}: {d:E2}");
            Assert.True(d <= bound, $"{backend}: {what}: {d:E3} (bound {bound:E0})");
        }
    }

    private static double Distance(float[] expected, float[] actual)
    {
        var (rel, max) = MuseGlimmerVisionTowerTests.Distance(expected, actual);
        return Math.Max(rel, max);
    }

    /// <summary>The head of the reference (vLLM #75696) in plain loops, over the layers' output of the tower's own graph.</summary>
    private float[] Reference(MuseGlimmerVisionTower tower, float[] a, float[] b, int width, int height)
    {
        int gw = width / Patch, gh = height / Patch, n = gw * gh;
        MuseGlimmerVisionTower.Geometry geo = tower.GeometryOf(gw, gh, video: true);
        float[] pa = MuseGlimmerVisionGrid.Patchify(a, width, height, Patch, geo.Order), pb = MuseGlimmerVisionGrid.Patchify(b, width, height, Patch, geo.Order);
        const int values = 3 * Patch * Patch;
        float[] x = (float[])tower.Graph.Run(net => net.Output(tower.EmitTower(net, net.Input(pa, values, n), geo, 0, Layers, stem: true, head: false,
            net.Input(pb, values, n))))[0].Clone();

        using var gguf = new GgufFile(Mmproj(PatchKernels.Release15));
        float[] weight = Read(gguf, "v.post_ln.weight"), bias = Read(gguf, "v.post_ln.bias");
        var raster = new double[n][];
        for (int i = 0; i < n; i++)
        {
            double[] row = x.Skip(i * Width).Take(Width).Select(v => (double)v).ToArray();
            double mean = row.Average(), sd = Math.Sqrt(row.Select(v => (v - mean) * (v - mean)).Average() + 1e-5);
            raster[geo.Order[i]] = row.Select((v, c) => (v - mean) / sd * weight[c] + bias[c]).ToArray();
        }
        int pw = gw / 2, ph = gh / 2;
        var pooled = new double[pw * ph][];
        for (int y = 0; y < ph; y++)
            for (int xx = 0; xx < pw; xx++)
                pooled[y * pw + xx] = Enumerable.Range(0, Width).Select(c => (raster[2 * y * gw + 2 * xx][c] + raster[2 * y * gw + 2 * xx + 1][c]
                    + raster[(2 * y + 1) * gw + 2 * xx][c] + raster[(2 * y + 1) * gw + 2 * xx + 1][c]) / 4).ToArray();
        var rows = new List<float>();
        for (int y = 0; y < ph / 2; y++)
            for (int xx = 0; xx < pw / 2; xx++)
            {
                double[][] block = { pooled[2 * y * pw + 2 * xx], pooled[2 * y * pw + 2 * xx + 1], pooled[(2 * y + 1) * pw + 2 * xx], pooled[(2 * y + 1) * pw + 2 * xx + 1] };
                var v = new double[4 * Width];
                for (int c = 0; c < Width; c++)
                    for (int s = 0; s < 4; s++) v[c * 4 + s] = block[s][c];
                v = Product(Read(gguf, "mm.0.weight"), v).Select(Gelu).ToArray();
                v = Product(Read(gguf, "mm.1.weight"), v).Select(Gelu).ToArray();
                rows.AddRange(Product(Read(gguf, "mm.2.weight"), v).Select(r => (float)r));
            }
        return rows.ToArray();

        static double[] Product(float[] m, double[] v)
        {
            var r = new double[m.Length / v.Length];
            for (int i = 0; i < r.Length; i++)
                for (int j = 0; j < v.Length; j++) r[i] += m[i * v.Length + j] * v[j];
            return r;
        }
        static double Gelu(double v) => 0.5 * v * (1 + Erf(v / Math.Sqrt(2)));
        static double Erf(double v)
        {
            // The Maclaurin series, whose terms fall below 1e-17 well inside 200 for the |v| < 5 reached here.
            if (Math.Abs(v) > 5) return Math.Sign(v);
            double sum = 0, term = v;
            for (int k = 0; k < 200; k++)
            {
                sum += term / (2 * k + 1);
                term *= -v * v / (k + 1);
            }
            return 2 / Math.Sqrt(Math.PI) * sum;
        }
    }

    private static float[] Read(GgufFile gguf, string name)
    {
        GgufTensorInfo info = gguf.Tensors[name];
        var values = new float[info.NumElements];
        gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
        return values;
    }
}
