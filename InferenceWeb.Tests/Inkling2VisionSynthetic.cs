// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>
/// A small Inkling 2 mmproj (projector type <c>inkling2v</c>) with the real one's tensors and layout at toy sizes, and an
/// independent double-precision forward of its tower (<see cref="Reference"/>) written from llama.cpp's
/// <c>tools/mtmd/models/inkling2v.cpp</c> and its helpers, loop by loop, sharing no code with <see cref="Inkling2VisionTower"/>.
/// </summary>
internal static class Inkling2VisionSynthetic
{
    internal const int Width = 32, Heads = 4, FeedForward = 64, Layers = 3, Side = 4, Patch = 4, Projection = 24, Merge = 2;

    /// <summary>Write the mmproj to <paramref name="path"/> with F32 products (or <paramref name="products"/>).</summary>
    internal static string Write(string path, SyntheticGguf.GgmlType products = SyntheticGguf.GgmlType.F32, bool adapterBiases = false)
    {
        var kv = new List<SyntheticGguf.Kv>
        {
            new SyntheticGguf.Str { Key = "general.architecture", V = "clip" },
            new SyntheticGguf.Bool { Key = "clip.has_vision_encoder", V = true },
            new SyntheticGguf.Str { Key = "clip.vision.projector_type", V = "inkling2v" },
            new SyntheticGguf.U32 { Key = "clip.vision.projection_dim", V = Projection },
            new SyntheticGguf.U32 { Key = "clip.vision.image_size", V = Side * Patch },
            new SyntheticGguf.U32 { Key = "clip.vision.patch_size", V = Patch },
            new SyntheticGguf.U32 { Key = "clip.vision.embedding_length", V = Width },
            new SyntheticGguf.U32 { Key = "clip.vision.feed_forward_length", V = FeedForward },
            new SyntheticGguf.U32 { Key = "clip.vision.block_count", V = Layers },
            new SyntheticGguf.U32 { Key = "clip.vision.attention.head_count", V = Heads },
            new SyntheticGguf.F32 { Key = "clip.vision.attention.layer_norm_epsilon", V = 1e-5f },
            new SyntheticGguf.U32 { Key = "clip.vision.spatial_merge_size", V = Merge },
            new SyntheticGguf.F32Arr { Key = "clip.vision.image_mean", V = new[] { 0.5f, 0.5f, 0.5f } },
            new SyntheticGguf.F32Arr { Key = "clip.vision.image_std", V = new[] { 0.5f, 0.5f, 0.5f } },
        };
        var t = new List<SyntheticGguf.Tensor>
        {
            SyntheticGguf.Gen("v.patch_embd.weight", 0.15f, Patch, Patch, 3, Width),
            SyntheticGguf.Gen("v.position_embd.weight", 0.5f, Width, Side * Side),
            SyntheticGguf.Gen("v.class_embd", 0.5f, Width),
            SyntheticGguf.Gen("v.class_position_embd.weight", 0.5f, Width),
        };
        Norm(t, "v.pre_ln");
        for (int l = 0; l < Layers; l++)
        {
            string p = $"v.blk.{l}.";
            Norm(t, p + "ln1");
            Norm(t, p + "ln2");
            foreach (string n in new[] { "attn_q", "attn_k", "attn_v", "attn_out" })
            {
                t.Add(Product(p + n + ".weight", 0.25f, products, Width, Width));
                t.Add(SyntheticGguf.Gen(p + n + ".bias", 0.05f, Width));
            }
            t.Add(Product(p + "ffn_up.weight", 0.2f, products, Width, FeedForward));
            t.Add(SyntheticGguf.Gen(p + "ffn_up.bias", 0.05f, FeedForward));
            t.Add(Product(p + "ffn_down.weight", 0.15f, products, FeedForward, Width));
            t.Add(SyntheticGguf.Gen(p + "ffn_down.bias", 0.05f, Width));
            // Layer scales well away from 1, so a tower that skips one is visibly off.
            t.Add(SyntheticGguf.GenAround(p + "ls1.weight", 0.6f, 0.2f, Width));
            t.Add(SyntheticGguf.GenAround(p + "ls2.weight", 0.4f, 0.2f, Width));
        }
        t.Add(Product("mm.1.weight", 0.15f, products, Merge * Merge * Width, 2 * Width));
        t.Add(Product("mm.2.weight", 0.2f, products, 2 * Width, Projection));
        if (adapterBiases)
        {
            t.Add(SyntheticGguf.Gen("mm.1.bias", 0.05f, 2 * Width));
            t.Add(SyntheticGguf.Gen("mm.2.bias", 0.05f, Projection));
        }
        SyntheticGguf.Write(path, kv, t);
        return path;
    }

    private static void Norm(List<SyntheticGguf.Tensor> t, string prefix)
    {
        t.Add(SyntheticGguf.GenAround(prefix + ".weight", 1f, 0.1f, Width));
        t.Add(SyntheticGguf.Gen(prefix + ".bias", 0.05f, Width));
    }

    private static SyntheticGguf.Tensor Product(string name, float scale, SyntheticGguf.GgmlType type, params int[] dims)
    {
        SyntheticGguf.Tensor w = SyntheticGguf.Gen(name, scale, dims);
        w.Type = type;
        return w;
    }

    /// <summary>Channel-first [3, height, width] pixels in [-1, 1]: gradients, a ring and seeded noise, so neighbouring patches
    /// differ and the position grid matters.</summary>
    internal static float[] Pixels(int width, int height, uint seed) => MuseGlimmerVisionSynthetic.Pixels(width, height, seed);

    // ---------------------------------------------------------------- the reference

    /// <summary>
    /// The tower's rows [tokens * projection] for channel-first <paramref name="pixels"/> [3, height, width] (sides multiples
    /// of patch * merge), in double precision from the mmproj's weights read as F32: llama.cpp's graph written out as loops.
    /// </summary>
    internal static float[] Reference(string mmproj, float[] pixels, int width, int height)
    {
        using var gguf = new GgufFile(mmproj);
        int c = (int)gguf.GetUint32("clip.vision.embedding_length", 0);
        int heads = (int)gguf.GetUint32("clip.vision.attention.head_count", 0);
        int layers = (int)gguf.GetUint32("clip.vision.block_count", 0);
        int patch = (int)gguf.GetUint32("clip.vision.patch_size", 0);
        int merge = (int)gguf.GetUint32("clip.vision.spatial_merge_size", 0);
        int ffn = (int)gguf.GetUint32("clip.vision.feed_forward_length", 0);
        double eps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
        int d = c / heads, half = d / 2;
        double[] W(string name) => Read(gguf, name);

        int gw = width / patch, gh = height / patch, n = gw * gh, rows = n + 1;
        double[] kernel = W("v.patch_embd.weight");       // [patch * patch * 3, c]: per output channel (ch, ky, kx)
        double[] table = W("v.position_embd.weight");      // [c, side * side]: row py * side + px
        int side = (int)Math.Round(Math.Sqrt(table.Length / c));

        // Patch embedding (the stride-patch conv2d, no bias) plus the resampled position grid; then the CLS row first.
        var x = new double[rows, c];
        for (int py = 0; py < gh; py++)
            for (int px = 0; px < gw; px++)
            {
                int r = 1 + py * gw + px;
                for (int o = 0; o < c; o++)
                {
                    double s = 0;
                    for (int ch = 0; ch < 3; ch++)
                        for (int ky = 0; ky < patch; ky++)
                            for (int kx = 0; kx < patch; kx++)
                                s += kernel[(((long)o * 3 + ch) * patch + ky) * patch + kx]
                                    * pixels[((long)ch * height + py * patch + ky) * width + px * patch + kx];
                    x[r, o] = s + Bilinear(table, side, c, gw, gh, px, py, o);
                }
            }
        double[] cls = W("v.class_embd"), clsPos = W("v.class_position_embd.weight");
        for (int o = 0; o < c; o++) x[0, o] = cls[o] + clsPos[o];
        x = LayerNorm(x, W("v.pre_ln.weight"), W("v.pre_ln.bias"), eps);

        // Rotary positions: the CLS row at 0, the patches 1-indexed by column (first half of each head) and row (second).
        var col = new int[rows];
        var row = new int[rows];
        for (int i = 0; i < n; i++) { col[i + 1] = i % gw + 1; row[i + 1] = i / gw + 1; }

        for (int l = 0; l < layers; l++)
        {
            string p = $"v.blk.{l}.";
            double[,] h = LayerNorm(x, W(p + "ln1.weight"), W(p + "ln1.bias"), eps);
            double[,] q = Linear(h, W(p + "attn_q.weight"), W(p + "attn_q.bias"), c);
            double[,] k = Linear(h, W(p + "attn_k.weight"), W(p + "attn_k.bias"), c);
            double[,] v = Linear(h, W(p + "attn_v.weight"), W(p + "attn_v.bias"), c);
            Rope2D(q, col, row, heads, d, half);
            Rope2D(k, col, row, heads, d, half);
            var att = new double[rows, c];
            double scale = 1.0 / Math.Sqrt(d);
            var score = new double[rows];
            for (int hd = 0; hd < heads; hd++)
                for (int i = 0; i < rows; i++)
                {
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < rows; j++)
                    {
                        double s = 0;
                        for (int e = 0; e < d; e++) s += q[i, hd * d + e] * k[j, hd * d + e];
                        score[j] = s * scale;
                        max = Math.Max(max, score[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < rows; j++) { score[j] = Math.Exp(score[j] - max); sum += score[j]; }
                    for (int e = 0; e < d; e++)
                    {
                        double s = 0;
                        for (int j = 0; j < rows; j++) s += score[j] * v[j, hd * d + e];
                        att[i, hd * d + e] = s / sum;
                    }
                }
            double[,] o1 = Linear(att, W(p + "attn_out.weight"), W(p + "attn_out.bias"), c);
            double[] ls1 = W(p + "ls1.weight"), ls2 = W(p + "ls2.weight");
            for (int i = 0; i < rows; i++)
                for (int e = 0; e < c; e++) x[i, e] += o1[i, e] * ls1[e];
            h = LayerNorm(x, W(p + "ln2.weight"), W(p + "ln2.bias"), eps);
            double[,] up = Linear(h, W(p + "ffn_up.weight"), W(p + "ffn_up.bias"), ffn);
            Gelu(up);
            double[,] down = Linear(up, W(p + "ffn_down.weight"), W(p + "ffn_down.bias"), c);
            for (int i = 0; i < rows; i++)
                for (int e = 0; e < c; e++) x[i, e] += down[i, e] * ls2[e];
        }

        // The CLS row dropped; each merge x merge block's patches side by side, (dx, dy) with dx fastest, patch-outer.
        int bw = gw / merge, bh = gh / merge, tokens = bw * bh, wide = c * merge * merge;
        var merged = new double[tokens, wide];
        for (int by = 0; by < bh; by++)
            for (int bx = 0; bx < bw; bx++)
                for (int dy = 0; dy < merge; dy++)
                    for (int dx = 0; dx < merge; dx++)
                    {
                        int r = 1 + (by * merge + dy) * gw + bx * merge + dx, s = dy * merge + dx;
                        for (int e = 0; e < c; e++) merged[by * bw + bx, s * c + e] = x[r, e];
                    }
        double[] w1 = W("mm.1.weight"), w2 = W("mm.2.weight");
        int mid = w1.Length / wide, projection = w2.Length / mid;
        double[,] a = Linear(merged, w1, gguf.Tensors.ContainsKey("mm.1.bias") ? W("mm.1.bias") : null, mid);
        Gelu(a);
        double[,] outRows = Linear(a, w2, gguf.Tensors.ContainsKey("mm.2.bias") ? W("mm.2.bias") : null, projection);
        var result = new float[(long)tokens * projection];
        for (int i = 0; i < tokens; i++)
            for (int e = 0; e < projection; e++) result[(long)i * projection + e] = (float)outRows[i, e];
        return result;
    }

    private static double[] Read(GgufFile gguf, string name)
    {
        GgufTensorInfo info = gguf.Tensors[name];
        var values = new float[info.NumElements];
        if (info.Type == GgmlTensorType.F32)
            gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
        else
            NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
        return Array.ConvertAll(values, v => (double)v);
    }

    /// <summary>ggml's bilinear interpolate (half-pixel centres, neighbours and weights clamped) of the [c, side * side] table at
    /// patch (px, py) of a gw x gh grid, channel o.</summary>
    private static double Bilinear(double[] table, int side, int c, int gw, int gh, int px, int py, int o)
    {
        if (gw == side && gh == side) return table[((long)py * side + px) * c + o];
        double sx = (px + 0.5) * side / gw - 0.5, sy = (py + 0.5) * side / gh - 0.5;
        int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
        int x1 = Math.Clamp(x0 + 1, 0, side - 1), y1 = Math.Clamp(y0 + 1, 0, side - 1);
        x0 = Math.Clamp(x0, 0, side - 1);
        y0 = Math.Clamp(y0, 0, side - 1);
        double dx = Math.Clamp(sx - x0, 0, 1), dy = Math.Clamp(sy - y0, 0, 1);
        double T(int xx, int yy) => table[((long)yy * side + xx) * c + o];
        return T(x0, y0) * (1 - dx) * (1 - dy) + T(x1, y0) * dx * (1 - dy) + T(x0, y1) * (1 - dx) * dy + T(x1, y1) * dx * dy;
    }

    private static double[,] LayerNorm(double[,] x, double[] w, double[] b, double eps)
    {
        int rows = x.GetLength(0), c = x.GetLength(1);
        var y = new double[rows, c];
        for (int i = 0; i < rows; i++)
        {
            double mean = 0, var = 0;
            for (int e = 0; e < c; e++) mean += x[i, e];
            mean /= c;
            for (int e = 0; e < c; e++) var += (x[i, e] - mean) * (x[i, e] - mean);
            double inv = 1.0 / Math.Sqrt(var / c + eps);
            for (int e = 0; e < c; e++) y[i, e] = (x[i, e] - mean) * inv * w[e] + b[e];
        }
        return y;
    }

    /// <summary>x [rows, in] times the [in, out] weight (ggml layout: out rows of in values), plus the bias.</summary>
    private static double[,] Linear(double[,] x, double[] w, double[] b, int outs)
    {
        int rows = x.GetLength(0), ins = x.GetLength(1);
        var y = new double[rows, outs];
        for (int i = 0; i < rows; i++)
            for (int o = 0; o < outs; o++)
            {
                double s = b?[o] ?? 0;
                for (int e = 0; e < ins; e++) s += w[(long)o * ins + e] * x[i, e];
                y[i, o] = s;
            }
        return y;
    }

    /// <summary>ggml NORM rotary on each head's first half by the column, second half by the row: adjacent pairs (2j, 2j + 1)
    /// of a half turned by pos * 10000^(-2j / half).</summary>
    private static void Rope2D(double[,] x, int[] col, int[] row, int heads, int d, int half)
    {
        for (int i = 0; i < x.GetLength(0); i++)
            for (int hd = 0; hd < heads; hd++)
                for (int part = 0; part < 2; part++)
                {
                    int pos = part == 0 ? col[i] : row[i], at = hd * d + part * half;
                    for (int j = 0; j < half / 2; j++)
                    {
                        double angle = pos * Math.Pow(10000.0, -2.0 * j / half);
                        double cos = Math.Cos(angle), sin = Math.Sin(angle);
                        double a = x[i, at + 2 * j], b = x[i, at + 2 * j + 1];
                        x[i, at + 2 * j] = a * cos - b * sin;
                        x[i, at + 2 * j + 1] = a * sin + b * cos;
                    }
                }
    }

    /// <summary>The exact (erf) GELU in place.</summary>
    private static void Gelu(double[,] x)
    {
        for (int i = 0; i < x.GetLength(0); i++)
            for (int e = 0; e < x.GetLength(1); e++)
                x[i, e] = 0.5 * x[i, e] * (1 + Erf(x[i, e] / Math.Sqrt(2)));
    }

    /// <summary>erf to about 1e-15 (a continued fraction of the complement past 2, the series below).</summary>
    private static double Erf(double z)
    {
        double a = Math.Abs(z);
        if (a < 2.5)
        {
            double term = a, sum = a;
            for (int k = 1; k < 80; k++)
            {
                term *= -a * a / k;
                double add = term / (2 * k + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17) break;
            }
            return Math.Sign(z) * sum * 2 / Math.Sqrt(Math.PI);
        }
        // erfc(a) = exp(-a^2) / sqrt(pi) * 1 / (a + 1/2 / (a + 1 / (a + 3/2 / (a + 2 / (a + ...)))))
        double f = a;
        for (int k = 60; k >= 1; k--) f = a + k / 2.0 / f;
        double erfc = Math.Exp(-a * a) / Math.Sqrt(Math.PI) / f;
        return Math.Sign(z) * (1 - erfc);
    }
}
