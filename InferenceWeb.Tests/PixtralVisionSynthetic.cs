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
/// A small mmproj of projector type <c>pixtral</c> with the tensors and metadata of Mistral 5's, and an independent double-precision
/// forward of its tower (<see cref="Reference"/>) written loop by loop from llama.cpp's <c>tools/mtmd/models/pixtral.cpp</c> and Pixtral's
/// definition of the 2-D rotary, sharing no code with <see cref="PixtralVisionTower"/>.
/// </summary>
internal sealed record PixtralVisionSynthetic
{
    /// <summary>16-wide heads: ggml's and MLX's own attention kernels.</summary>
    internal static readonly PixtralVisionSynthetic Small = new();

    /// <summary>The real tower's 128-wide heads, which TensorSharp's own attention kernels (Metal's tensor API, CUDA's tensor cores) take.</summary>
    internal static readonly PixtralVisionSynthetic WideHeads = new() { Width = 256, Heads = 2, FeedForward = 384 };

    public int Width { get; init; } = 32;
    public int Heads { get; init; } = 2;
    public int FeedForward { get; init; } = 96;
    public int Blocks { get; init; } = 3;
    public int Patch { get; init; } = 4;
    public int Merge { get; init; } = 2;
    public int Projection { get; init; } = 64;
    public int LongestEdge { get; init; } = 96;
    public SyntheticGguf.GgmlType Products { get; init; } = SyntheticGguf.GgmlType.F32;

    /// <summary>Multiplies the gate and the up product of the last block: its gated rows grow by the square, past what an F16 holds, as Mistral 5's
    /// last block's nearly do.</summary>
    public float LastGateScale { get; init; } = 1f;

    /// <summary>Biases on the two projection layers, which the format allows and Mistral 5's file does not have.</summary>
    public bool ProjectorBiases { get; init; }

    /// <summary>Changes the metadata (a refusal's test).</summary>
    public Action<List<SyntheticGguf.Kv>> Metadata { get; init; }

    /// <summary>Leaves a tensor out (a refusal's test).</summary>
    public string Without { get; init; }

    internal static readonly float[] Mean = { 0.48145467f, 0.45782751f, 0.40821072f }, Std = { 0.26862955f, 0.26130259f, 0.27577711f };

    /// <summary>Write the mmproj to <paramref name="path"/>.</summary>
    internal string Write(string path)
    {
        var kv = new List<SyntheticGguf.Kv>
        {
            new SyntheticGguf.Str { Key = "general.architecture", V = "clip" },
            new SyntheticGguf.Bool { Key = "clip.has_vision_encoder", V = true },
            new SyntheticGguf.Str { Key = "clip.projector_type", V = "pixtral" },
            new SyntheticGguf.Bool { Key = "clip.use_silu", V = true },
            new SyntheticGguf.F32 { Key = "clip.rope.freq_base", V = 10000f },
            new SyntheticGguf.U32 { Key = "clip.vision.projection_dim", V = (uint)Projection },
            new SyntheticGguf.U32 { Key = "clip.vision.image_size", V = (uint)LongestEdge },
            new SyntheticGguf.U32 { Key = "clip.vision.preproc_image_size", V = (uint)LongestEdge },
            new SyntheticGguf.Str { Key = "clip.vision.image_resize_algo", V = "bicubic_opencv" },
            new SyntheticGguf.U32 { Key = "clip.vision.patch_size", V = (uint)Patch },
            new SyntheticGguf.U32 { Key = "clip.vision.embedding_length", V = (uint)Width },
            new SyntheticGguf.U32 { Key = "clip.vision.feed_forward_length", V = (uint)FeedForward },
            new SyntheticGguf.U32 { Key = "clip.vision.block_count", V = (uint)Blocks },
            new SyntheticGguf.U32 { Key = "clip.vision.attention.head_count", V = (uint)Heads },
            new SyntheticGguf.F32 { Key = "clip.vision.attention.layer_norm_epsilon", V = 1e-5f },
            new SyntheticGguf.U32 { Key = "clip.vision.spatial_merge_size", V = (uint)Merge },
            new SyntheticGguf.F32Arr { Key = "clip.vision.image_mean", V = Mean },
            new SyntheticGguf.F32Arr { Key = "clip.vision.image_std", V = Std },
        };
        Metadata?.Invoke(kv);
        var t = new List<SyntheticGguf.Tensor>
        {
            SyntheticGguf.Gen("v.patch_embd.weight", 0.15f, Patch, Patch, 3, Width),
            SyntheticGguf.GenAround("v.pre_ln.weight", 1f, 0.2f, Width),
            SyntheticGguf.Gen("v.token_embd.img_break", 0.5f, Projection),
            SyntheticGguf.GenAround("mm.input_norm.weight", 1f, 0.2f, Width),
            SyntheticGguf.Gen("mm.patch_merger.weight", 0.15f, Merge * Merge * Width, Width),
            Product("mm.1.weight", 0.15f, Width, Projection),
            Product("mm.2.weight", 0.15f, Projection, Projection),
        };
        if (ProjectorBiases)
        {
            t.Add(SyntheticGguf.Gen("mm.1.bias", 0.1f, Projection));
            t.Add(SyntheticGguf.Gen("mm.2.bias", 0.1f, Projection));
        }
        for (int l = 0; l < Blocks; l++)
        {
            string p = $"v.blk.{l}.";
            t.Add(SyntheticGguf.GenAround(p + "ln1.weight", 1f, 0.2f, Width));
            t.Add(SyntheticGguf.GenAround(p + "ln2.weight", 1f, 0.2f, Width));
            foreach (string n in new[] { "attn_q", "attn_k", "attn_v", "attn_out" }) t.Add(Product($"{p}{n}.weight", 6f / Width, Width, Width));
            float gated = 6f / Width * (l == Blocks - 1 ? LastGateScale : 1f);
            t.Add(Product(p + "ffn_gate.weight", gated, Width, FeedForward));
            t.Add(Product(p + "ffn_up.weight", gated, Width, FeedForward));
            t.Add(Product(p + "ffn_down.weight", 6f / Width, FeedForward, Width));
        }
        t.RemoveAll(x => x.Name == Without);
        SyntheticGguf.Write(path, kv, t);
        return path;
    }

    private SyntheticGguf.Tensor Product(string name, float scale, params int[] dims)
    {
        SyntheticGguf.Tensor w = SyntheticGguf.Gen(name, scale, dims);
        w.Type = Products;
        return w;
    }

    // ---------------------------------------------------------------- the reference

    /// <summary>
    /// The rows of channel-first <paramref name="pixels"/> [3, height, width] (sides multiples of patch * merge), break rows included, in
    /// double precision from the mmproj's weights read as F32.
    /// </summary>
    internal static float[] Reference(string mmproj, float[] pixels, int width, int height) => Reference(mmproj, pixels, width, height, out _);

    /// <summary><see cref="Reference(string, float[], int, int)"/>, and the largest value among the feed-forwards' gated rows.</summary>
    internal static float[] Reference(string mmproj, float[] pixels, int width, int height, out double largestGated)
    {
        largestGated = 0;
        using var gguf = new GgufFile(mmproj);
        int U(string key) => (int)gguf.GetUint32("clip.vision." + key, 0);
        int c = U("embedding_length"), heads = U("attention.head_count"), blocks = U("block_count"), patch = U("patch_size"), merge = U("spatial_merge_size");
        int d = c / heads;
        double eps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 0), theta = gguf.GetFloat32("clip.rope.freq_base", 0);
        double[] W(string name) => Read(gguf, name);

        int gw = width / patch, gh = height / patch, n = gw * gh;
        double[] kernel = W("v.patch_embd.weight");   // per output channel (ch, ky, kx)
        var x = new double[n, c];
        for (int i = 0; i < n; i++)
            for (int o = 0; o < c; o++)
                for (int ch = 0; ch < 3; ch++)
                    for (int ky = 0; ky < patch; ky++)
                        for (int kx = 0; kx < patch; kx++)
                            x[i, o] += kernel[(((long)o * 3 + ch) * patch + ky) * patch + kx]
                                * pixels[((long)ch * height + i / gw * patch + ky) * width + i % gw * patch + kx];
        x = RmsNorm(x, W("v.pre_ln.weight"), eps);

        // The rotary: pair j of a head turns by freqs[2 j] * row in the first half of the pairs and by freqs[2 j + 1] * column in the
        // second (j counted from the half's start), freqs[i] = theta^(-2 i / d).
        var angles = new double[n, d / 2];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d / 4; j++)
            {
                angles[i, j] = i / gw * Math.Pow(theta, -2.0 * (2 * j) / d);
                angles[i, d / 4 + j] = i % gw * Math.Pow(theta, -2.0 * (2 * j + 1) / d);
            }

        for (int l = 0; l < blocks; l++)
        {
            string p = $"v.blk.{l}.";
            double[,] h = RmsNorm(x, W(p + "ln1.weight"), eps);
            double[,] q = Linear(h, W(p + "attn_q.weight"), null), k = Linear(h, W(p + "attn_k.weight"), null), v = Linear(h, W(p + "attn_v.weight"), null);
            Turn(q, angles, heads);
            Turn(k, angles, heads);
            var att = new double[n, c];
            var score = new double[n];
            for (int hd = 0; hd < heads; hd++)
                for (int i = 0; i < n; i++)
                {
                    double max = double.NegativeInfinity, sum = 0;
                    for (int j = 0; j < n; j++)
                    {
                        score[j] = 0;
                        for (int e = hd * d; e < (hd + 1) * d; e++) score[j] += q[i, e] * k[j, e];
                        score[j] /= Math.Sqrt(d);
                        max = Math.Max(max, score[j]);
                    }
                    for (int j = 0; j < n; j++) sum += score[j] = Math.Exp(score[j] - max);
                    for (int j = 0; j < n; j++)
                        for (int e = hd * d; e < (hd + 1) * d; e++) att[i, e] += score[j] / sum * v[j, e];
                }
            Add(x, Linear(att, W(p + "attn_out.weight"), null));
            h = RmsNorm(x, W(p + "ln2.weight"), eps);
            double[,] gate = Linear(h, W(p + "ffn_gate.weight"), null), up = Linear(h, W(p + "ffn_up.weight"), null);
            for (int i = 0; i < n; i++)
                for (int e = 0; e < up.GetLength(1); e++)
                {
                    up[i, e] *= gate[i, e] / (1 + Math.Exp(-gate[i, e]));
                    largestGated = Math.Max(largestGated, Math.Abs(up[i, e]));
                }
            Add(x, Linear(up, W(p + "ffn_down.weight"), null));
        }

        x = RmsNorm(x, W("mm.input_norm.weight"), eps);
        // torch.nn.functional.unfold of the [c, gh, gw] map: a block's values, a channel's together.
        int bw = gw / merge, bh = gh / merge;
        var merged = new double[bw * bh, c * merge * merge];
        for (int i = 0; i < n; i++)
        {
            int y = i / gw, z = i % gw, block = y / merge * bw + z / merge, cell = y % merge * merge + z % merge;
            for (int e = 0; e < c; e++) merged[block, e * merge * merge + cell] = x[i, e];
        }
        double[,] t = Linear(merged, W("mm.patch_merger.weight"), null);
        t = Linear(t, W("mm.1.weight"), gguf.Tensors.ContainsKey("mm.1.bias") ? W("mm.1.bias") : null);
        for (int i = 0; i < t.GetLength(0); i++)
            for (int e = 0; e < t.GetLength(1); e++)
            {
                double z = t[i, e];
                t[i, e] = 0.5 * z * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (z + 0.044715 * z * z * z)));
            }
        t = Linear(t, W("mm.2.weight"), gguf.Tensors.ContainsKey("mm.2.bias") ? W("mm.2.bias") : null);

        double[] lineBreak = W("v.token_embd.img_break");
        var rows = new List<float>();
        for (int y = 0; y < bh; y++)
        {
            for (int z = 0; z < bw; z++)
                for (int e = 0; e < t.GetLength(1); e++) rows.Add((float)t[y * bw + z, e]);
            if (y + 1 < bh)
                foreach (double e in lineBreak) rows.Add((float)e);
        }
        return rows.ToArray();
    }

    private static double[] Read(GgufFile gguf, string name)
    {
        GgufTensorInfo info = gguf.Tensors[name];
        var values = new float[info.NumElements];
        if (info.Type == GgmlTensorType.F32) gguf.ReadTensorDataToFloat32(info, values, values.LongLength);
        else NativeDequant.DequantizeToFloat32((int)info.Type, gguf.ReadTensorData(info), 0, values, 0, values.LongLength);
        return Array.ConvertAll(values, v => (double)v);
    }

    private static double[,] RmsNorm(double[,] x, double[] w, double eps)
    {
        int rows = x.GetLength(0), c = x.GetLength(1);
        var y = new double[rows, c];
        for (int i = 0; i < rows; i++)
        {
            double square = 0;
            for (int e = 0; e < c; e++) square += x[i, e] * x[i, e];
            for (int e = 0; e < c; e++) y[i, e] = x[i, e] / Math.Sqrt(square / c + eps) * w[e];
        }
        return y;
    }

    /// <summary>x [rows, in] times the weight (ggml's layout: rows of in values, one an output), plus the bias.</summary>
    private static double[,] Linear(double[,] x, double[] w, double[] bias)
    {
        int rows = x.GetLength(0), ins = x.GetLength(1), outs = w.Length / ins;
        var y = new double[rows, outs];
        System.Threading.Tasks.Parallel.For(0, rows, i =>
        {
            for (int o = 0; o < outs; o++)
            {
                double s = bias?[o] ?? 0;
                for (int e = 0; e < ins; e++) s += w[(long)o * ins + e] * x[i, e];
                y[i, o] = s;
            }
        });
        return y;
    }

    private static void Add(double[,] x, double[,] y)
    {
        for (int i = 0; i < x.GetLength(0); i++)
            for (int e = 0; e < x.GetLength(1); e++) x[i, e] += y[i, e];
    }

    /// <summary>The adjacent pairs of each head as complex numbers, turned by the row's angles.</summary>
    private static void Turn(double[,] x, double[,] angles, int heads)
    {
        int d = x.GetLength(1) / heads;
        for (int i = 0; i < x.GetLength(0); i++)
            for (int hd = 0; hd < heads; hd++)
                for (int j = 0; j < d / 2; j++)
                {
                    int at = hd * d + 2 * j;
                    (double sin, double cos) = Math.SinCos(angles[i, j]);
                    (x[i, at], x[i, at + 1]) = (x[i, at] * cos - x[i, at + 1] * sin, x[i, at] * sin + x[i, at + 1] * cos);
                }
    }
}
