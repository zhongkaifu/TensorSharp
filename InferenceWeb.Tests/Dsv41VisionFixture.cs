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
using TensorSharp.Models;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

/// <summary>
/// A small DeepSeek V4.1 vision tower for the 129,280-id V4.1 fixture (<see cref="Dsv41PrefillSplitFixture"/>'s vision variant),
/// written in process in both companion formats the legacy loader takes (docs/design/deepseek-unified.md G11):
/// <list type="bullet">
/// <item>TensorSharp's companion (<c>deepseek41_vision</c>, eng/dsv41-prepare-vision.py's layout: the official
/// <c>vision.*</c> / <c>aligner.*</c> names, the delimiters, the visual router biases <c>layers.N.ffn.gate.bias_vl</c>, the
/// parent's tokenizer fingerprint) with F32 or BF16 tensors: an F32 tower computes in F32, a BF16 one rounds every activation
/// to BF16 as the checkpoint does;</item>
/// <item>llama.cpp's mmproj (<c>clip</c>, projector <c>deepseek41v</c>): the same encoder under clip names, the patch
/// convolution kept F32 and the matrices BF16 (as llama.cpp writes the released one), vectors F32, no router biases (the text
/// GGUF's <c>exp_probs_b_vl</c>), paired with the text model by general.basename / general.version.</item>
/// </list>
/// The BF16 companion and the mmproj hold the same values (every matrix and vector BF16-representable), so both compute the
/// same rows. Geometry: 2 blocks of 64 wide, 4 heads of 16 (2-D rotary of 4 frequencies a half), a SwiGLU MLP of 96, 4 x 4
/// patches (48 values), 2 x 2 merge into rows of 256 (the text model's width). Values are seeded noise that depends only on
/// each tensor's name.
/// </summary>
internal static class Dsv41VisionFixture
{
    public const int Layers = 2;
    public const int Dim = 64;
    public const int Heads = 4;
    public const int Intermediate = 96;
    public const int PatchSize = 4;
    public const int Ratio = 2;
    public const int MaxImageTokens = 1024;
    public const int MinPixels = 64;
    public const float RopeTheta = 10000f;
    public const int TextDim = Dsv41PrefillSplitFixture.Hidden;
    public const int TextLayers = Dsv41PrefillSplitFixture.Layers;

    /// <summary>The companion formats: TensorSharp's with F32 or BF16 tensors, llama.cpp's mmproj (BF16 matrices).</summary>
    public enum Kind { CompanionF32, CompanionBf16, Mmproj }

    /// <summary>The kind's short name (frozen case names, file names).</summary>
    public static string Name(Kind kind) => kind switch
    {
        Kind.CompanionF32 => "companion-f32",
        Kind.CompanionBf16 => "companion-bf16",
        _ => "mmproj",
    };

    /// <summary>Writes the companion of <paramref name="kind"/> into <paramref name="dir"/>; returns its path.</summary>
    public static string Write(string dir, Kind kind)
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, $"deepseek41-vision-{Name(kind)}.gguf");
        if (kind == Kind.Mmproj) SyntheticGguf.Write(path, MmprojMetadata(), MmprojTensors());
        else SyntheticGguf.Write(path, CompanionMetadata(), CompanionTensors(kind == Kind.CompanionBf16));
        return path;
    }

    // ---------------------------------------------------------------- the values

    private static float Bf16(float v)
    {
        uint u = BitConverter.SingleToUInt32Bits(v);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        return BitConverter.UInt32BitsToSingle(u);
    }

    /// <summary>The tensor <paramref name="name"/> (official names) with extents <paramref name="dims"/>, BF16-representable.</summary>
    private static float[] Values(string name, params int[] dims)
    {
        bool norm = name.Contains("norm", StringComparison.Ordinal);
        bool bias = name.EndsWith(".bias", StringComparison.Ordinal);
        float std = norm ? 0.05f : bias ? 0.05f : name.StartsWith("image_", StringComparison.Ordinal) ? 0.3f : 1f / MathF.Sqrt(dims[0]);
        Tensor t = GenAround(name, norm ? 1f : 0f, std * 1.7320508f, dims);
        for (int i = 0; i < t.Data.Length; i++) t.Data[i] = Bf16(t.Data[i]);
        return t.Data;
    }

    /// <summary>Layer <paramref name="layer"/>'s visual router bias, the text fixture's (<c>exp_probs_b_vl</c>).</summary>
    public static float[] RouterBias(int layer) => Dsv41PrefillSplitFixture.VisualRouterBias(layer);

    /// <summary>Every official tensor: name, extents (ggml order) and values.</summary>
    private static IEnumerable<(string Name, int[] Dims, float[] Data)> Official()
    {
        int patch = 3 * PatchSize * PatchSize;
        (string, int[], float[]) T(string name, params int[] dims) => (name, dims, Values(name, dims));
        yield return T("vision.patch_embed.proj.weight", patch, Dim);
        yield return T("vision.patch_embed.proj.bias", Dim);
        for (int l = 0; l < Layers; l++)
        {
            string p = $"vision.blocks.{l}.";
            yield return T(p + "norm1.weight", Dim);
            yield return T(p + "norm2.weight", Dim);
            yield return T(p + "attn.wqkv.weight", Dim, 3 * Dim);
            yield return T(p + "attn.wqkv.bias", 3 * Dim);
            yield return T(p + "attn.wo.weight", Dim, Dim);
            yield return T(p + "attn.wo.bias", Dim);
            yield return T(p + "mlp.w1.weight", Dim, 2 * Intermediate);
            yield return T(p + "mlp.w2.weight", Intermediate, Dim);
        }
        yield return T("vision.norm.weight", Dim);
        yield return T("aligner.w1.weight", Dim * Ratio * Ratio, TextDim);
        yield return T("aligner.w1.bias", TextDim);
        yield return T("aligner.w2.weight", TextDim, TextDim);
        yield return T("aligner.w2.bias", TextDim);
        yield return T("image_start", TextDim);
        yield return T("image_end", TextDim);
        yield return T("image_newline", TextDim);
    }

    private static Tensor Of(string name, int[] dims, float[] data, GgmlType type)
        => new() { Name = name, Dims = dims.Select(d => (ulong)d).ToArray(), Data = data, Type = type };

    // ---------------------------------------------------------------- TensorSharp's companion

    private static List<Kv> CompanionMetadata()
    {
        const string v = "deepseek41.vision.";
        return new List<Kv>
        {
            new Str { Key = "general.architecture", V = "deepseek41_vision" },
            new Str { Key = "general.name", V = "Synthetic DeepSeek V4.1 vision companion" },
            new Str { Key = "general.source.huggingface.repository", V = "synthetic" },
            new Str { Key = "general.source.huggingface.revision", V = "fixture" },
            new U64 { Key = "deepseek41.tokenizer_hash", V = TokenizerHash() },
            new U32 { Key = "deepseek41.hidden_size", V = TextDim },
            new U32 { Key = "deepseek41.num_hidden_layers", V = TextLayers },
            new U32 { Key = "deepseek41.image_token_id", V = Dsv41PrefillSplitFixture.ImageToken },
            new U32 { Key = v + "num_hidden_layers", V = Layers },
            new U32 { Key = v + "hidden_size", V = Dim },
            new U32 { Key = v + "num_attention_heads", V = Heads },
            new U32 { Key = v + "intermediate_size", V = Intermediate },
            new U32 { Key = v + "patch_size", V = PatchSize },
            new F32 { Key = v + "rope_theta", V = RopeTheta },
            new U32 { Key = v + "downsample_ratio", V = Ratio },
            new U32 { Key = v + "max_image_tokens", V = MaxImageTokens },
            new U32 { Key = v + "min_pixels", V = MinPixels },
            new U32 { Key = v + "max_wh_ratio", V = 0 },
            new F32 { Key = v + "rms_norm_eps", V = 1e-6f },
        };
    }

    private static List<Tensor> CompanionTensors(bool bf16)
    {
        var t = Official().Select(o => Of(o.Name, o.Dims, o.Data, bf16 ? GgmlType.BF16 : GgmlType.F32)).ToList();
        for (int l = 0; l < TextLayers; l++)
            t.Add(Of($"layers.{l}.ffn.gate.bias_vl", new[] { Dsv41PrefillSplitFixture.Experts }, RouterBias(l), GgmlType.F32));
        return t;
    }

    /// <summary>The parent text fixture's tokenizer fingerprint (Dsv41EngramData's FNV over the token strings).</summary>
    public static ulong TokenizerHash()
    {
        ulong hash = 14695981039346656037UL;
        foreach (string token in Dsv41PrefillSplitFixture.VisionTokens()) hash = Dsv41EngramData.FingerprintToken(hash, token);
        return hash;
    }

    // ---------------------------------------------------------------- llama.cpp's mmproj

    private static List<Kv> MmprojMetadata() => new()
    {
        new Str { Key = "general.architecture", V = "clip" },
        new Str { Key = "general.name", V = "Synthetic DeepSeek V4.1 mmproj" },
        new Str { Key = "general.basename", V = Dsv41PrefillSplitFixture.VisionBasename },
        new Str { Key = "general.version", V = Dsv41PrefillSplitFixture.VisionVersion },
        new Str { Key = "clip.projector_type", V = "deepseek41v" },
        new Bool { Key = "clip.has_vision_encoder", V = true },
        new Bool { Key = "clip.use_silu", V = true },
        new U32 { Key = "clip.vision.block_count", V = Layers },
        new U32 { Key = "clip.vision.embedding_length", V = Dim },
        new U32 { Key = "clip.vision.attention.head_count", V = Heads },
        new U32 { Key = "clip.vision.feed_forward_length", V = Intermediate },
        new U32 { Key = "clip.vision.patch_size", V = PatchSize },
        new U32 { Key = "clip.vision.projector.scale_factor", V = Ratio },
        new U32 { Key = "clip.vision.image_min_pixels", V = MinPixels },
        new U32 { Key = "clip.vision.projection_dim", V = TextDim },
        new F32 { Key = "clip.vision.attention.layer_norm_epsilon", V = 1e-6f },
        new F32Arr { Key = "clip.vision.image_mean", V = new[] { 0.5f, 0.5f, 0.5f } },
        new F32Arr { Key = "clip.vision.image_std", V = new[] { 0.5f, 0.5f, 0.5f } },
    };

    /// <summary>The official tensors under llama.cpp's clip names: the patch kernel [p, p, 3, dim] in F32, the fused SwiGLU
    /// w1 = [gate; up] split into ffn_gate and ffn_up, matrices BF16, vectors F32.</summary>
    private static List<Tensor> MmprojTensors()
    {
        var official = Official().ToDictionary(o => o.Name, o => (o.Dims, o.Data));
        var t = new List<Tensor>();
        void Add(string name, string from, GgmlType type, int[] dims = null, float[] data = null)
        {
            var (d, values) = official[from];
            t.Add(Of(name, dims ?? d, data ?? values, d.Length == 1 && dims == null ? GgmlType.F32 : type));
        }
        // [3 * p * p, dim] read as the convolution's [p, p, 3, dim]: the same values in the same order.
        Add("v.patch_embd.weight", "vision.patch_embed.proj.weight", GgmlType.F32, new[] { PatchSize, PatchSize, 3, Dim });
        Add("v.patch_embd.bias", "vision.patch_embed.proj.bias", GgmlType.F32);
        for (int l = 0; l < Layers; l++)
        {
            string from = $"vision.blocks.{l}.", to = $"v.blk.{l}.";
            Add(to + "ln1.weight", from + "norm1.weight", GgmlType.F32);
            Add(to + "ln2.weight", from + "norm2.weight", GgmlType.F32);
            Add(to + "attn_qkv.weight", from + "attn.wqkv.weight", GgmlType.BF16);
            Add(to + "attn_qkv.bias", from + "attn.wqkv.bias", GgmlType.F32);
            Add(to + "attn_out.weight", from + "attn.wo.weight", GgmlType.BF16);
            Add(to + "attn_out.bias", from + "attn.wo.bias", GgmlType.F32);
            float[] w1 = official[from + "mlp.w1.weight"].Data;
            int half = Dim * Intermediate;
            Add(to + "ffn_gate.weight", from + "mlp.w1.weight", GgmlType.BF16, new[] { Dim, Intermediate }, w1[..half]);
            Add(to + "ffn_up.weight", from + "mlp.w1.weight", GgmlType.BF16, new[] { Dim, Intermediate }, w1[half..]);
            Add(to + "ffn_down.weight", from + "mlp.w2.weight", GgmlType.BF16);
        }
        Add("v.post_ln.weight", "vision.norm.weight", GgmlType.F32);
        Add("mm.1.weight", "aligner.w1.weight", GgmlType.BF16);
        Add("mm.1.bias", "aligner.w1.bias", GgmlType.F32);
        Add("mm.2.weight", "aligner.w2.weight", GgmlType.BF16);
        Add("mm.2.bias", "aligner.w2.bias", GgmlType.F32);
        Add("v.token_embd.img_start", "image_start", GgmlType.F32);
        Add("v.token_embd.img_end", "image_end", GgmlType.F32);
        Add("v.image_newline", "image_newline", GgmlType.F32);
        return t;
    }

    // ---------------------------------------------------------------- images

    /// <summary>Normalized, BF16-rounded patches [rows * columns, 3, p, p] (as <see cref="DeepSeek41ImageProcessor"/> hands
    /// them) of a seeded image whose values lie in [-1, 1].</summary>
    public static float[] Patches(int rows, int columns, uint seed)
    {
        var values = new float[(long)rows * columns * 3 * PatchSize * PatchSize];
        uint state = seed;
        for (long i = 0; i < values.Length; i++)
        {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            // The processor's pixel arithmetic: byte / 255, centred at 0.5, over 0.5, then BF16.
            float pixel = (state % 256) / 255f;
            values[i] = Bf16((pixel - 0.5f) / 0.5f);
        }
        return values;
    }

    /// <summary>The test images: patch grids (rows, columns) and seeds. A 6 x 8 grid merges to 3 x 4 rows; 5 x 7 pads its
    /// last merged row and column with zero rows; 2 x 3 is one merged row of two.</summary>
    public static readonly (int Rows, int Columns, uint Seed)[] Images = { (6, 8, 0xA341316Cu), (5, 7, 0xC8013EA4u), (2, 3, 0xAD90777Du) };

    /// <summary>The span an image of <paramref name="rows"/> x <paramref name="columns"/> patches takes: START, each merged row
    /// and a NEWLINE, END.</summary>
    public static int SpanRows(int rows, int columns)
        => (rows + Ratio - 1) / Ratio * ((columns + Ratio - 1) / Ratio + 1) + 2;

    private sealed class U64 : Kv { public ulong V; public override void Write(BinaryWriter w) { w.Write(10u); w.Write(V); } }
}
