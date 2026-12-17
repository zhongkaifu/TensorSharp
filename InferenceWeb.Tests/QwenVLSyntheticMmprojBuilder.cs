// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;

namespace InferenceWeb.Tests;

/// <summary>
/// Writes the smallest <c>qwen3vl_merger</c> projector GGUF the Qwen-VL vision
/// encoder accepts: one block, hidden 8, two heads, patch 16, merge 2, and both
/// temporal patch-embedding slices (<c>v.patch_embd.weight</c> / <c>.weight.1</c>),
/// which is what makes it a VIDEO-capable tower rather than a still-image one.
/// The projection width is 8 so the embeddings fit the synthetic Qwen4Exp target
/// fixture (embedding_length 8). Weights are deterministic pseudo-random values:
/// this is a wiring fixture for temporal merging, placeholder expansion and
/// position assignment, not an encoder-quality fixture.
/// </summary>
internal static class QwenVLSyntheticMmprojBuilder
{
    public const int ImageSize = 32;
    public const int PatchSize = 16;
    public const int Hidden = 8;
    public const int Intermediate = 16;
    public const int Heads = 2;
    public const int Blocks = 1;
    public const int ProjectionDim = 8;
    public const int MergeSize = 2;

    private const int Alignment = 32;

    /// <summary>A synthetic tower's shape: the defaults are the one-block video fixture above; <see cref="DeepStack"/> adds
    /// Qwen3-VL's DeepStack mergers after those blocks, <see cref="F16"/> stores the product weights (2-D, rows a multiple of
    /// 32 values) as F16, as the published mmprojs do.</summary>
    internal sealed record Spec
    {
        public int ImageSize { get; init; } = QwenVLSyntheticMmprojBuilder.ImageSize;
        public int PatchSize { get; init; } = QwenVLSyntheticMmprojBuilder.PatchSize;
        public int Hidden { get; init; } = QwenVLSyntheticMmprojBuilder.Hidden;
        public int Intermediate { get; init; } = QwenVLSyntheticMmprojBuilder.Intermediate;
        public int Heads { get; init; } = QwenVLSyntheticMmprojBuilder.Heads;
        public int Blocks { get; init; } = QwenVLSyntheticMmprojBuilder.Blocks;
        public int ProjectionDim { get; init; } = QwenVLSyntheticMmprojBuilder.ProjectionDim;
        public int[] DeepStack { get; init; } = Array.Empty<int>();
        public bool F16 { get; init; }
        /// <summary>The product weights as BF16 (Qwen3.8's projectors) instead.</summary>
        public bool BF16 { get; init; }
    }

    public static string Write(string path) => Write(path, new Spec());

    /// <summary>The tensors of <paramref name="spec"/>'s projector, name to (ggml dims, values as stored: F16-rounded where
    /// <see cref="Spec.F16"/> stores them so).</summary>
    internal static Dictionary<string, (ulong[] Dims, float[] Data)> Tensors(Spec spec)
    {
        var map = new Dictionary<string, (ulong[], float[])>();
        foreach (TensorSpec t in Build(spec))
        {
            float[] data = t.Half ? Array.ConvertAll(t.Data, v => (float)(Half)v)
                : t.BFloat ? Array.ConvertAll(t.Data, v => BitConverter.Int32BitsToSingle(BFloat16Bits(v) << 16)) : t.Data;
            map[t.Name] = (t.Dims, data);
        }
        return map;
    }

    internal static string Write(string path, Spec spec)
    {
        List<TensorSpec> tensors = Build(spec);
        var kv = new List<KvEntry>
        {
            new KvStr { Key = "general.architecture", V = "clip" },
            new KvStr { Key = "general.type", V = "mmproj" },
            new KvStr { Key = "general.name", V = "tiny-qwen3vl-merger-video" },
            new KvBool { Key = "clip.has_vision_encoder", V = true },
            new KvStr { Key = "clip.projector_type", V = "qwen3vl_merger" },
            new KvBool { Key = "clip.use_gelu", V = true },
            new KvU32 { Key = "clip.vision.image_size", V = (uint)spec.ImageSize },
            new KvU32 { Key = "clip.vision.patch_size", V = (uint)spec.PatchSize },
            new KvU32 { Key = "clip.vision.embedding_length", V = (uint)spec.Hidden },
            new KvU32 { Key = "clip.vision.feed_forward_length", V = (uint)spec.Intermediate },
            new KvU32 { Key = "clip.vision.attention.head_count", V = (uint)spec.Heads },
            new KvU32 { Key = "clip.vision.block_count", V = (uint)spec.Blocks },
            new KvU32 { Key = "clip.vision.projection_dim", V = (uint)spec.ProjectionDim },
            new KvU32 { Key = "clip.vision.spatial_merge_size", V = MergeSize },
            new KvF32 { Key = "clip.vision.attention.layer_norm_epsilon", V = 1e-6f },
            new KvF32 { Key = "clip.vision.rope.freq_base", V = 10000f },
            new KvU32 { Key = "general.file_type", V = 0 },
            new KvU32 { Key = "general.quantization_version", V = 2 },
        };

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        WriteGguf(fs, kv, tensors);
        return path;
    }

    /// <summary>
    /// The same tower in MiniMax-H3's text-encoder layout: the Hugging Face <c>visual.*</c> tensors with no vision metadata
    /// (the blocks, the final merger and the DeepStack mergers under their transformers names, the position table as
    /// <c>visual.pos_embed.weight</c>) and the two patch slices as one Conv3d kernel [C_out, C_in, T, P, P] (ggml extents
    /// [P, P, T, 3 C]). <see cref="Spec.DeepStack"/> must be the blocks the depth implies: MiniMax-H3 does not store them.
    /// </summary>
    internal static string WriteMiniMaxH3(string path, Spec spec)
    {
        Dictionary<string, TensorSpec> mmproj = Build(spec).ToDictionary(t => t.Name, StringComparer.Ordinal);
        var tensors = new List<TensorSpec>();
        void Add(string from, string to)
        {
            TensorSpec t = mmproj[from];
            tensors.Add(new TensorSpec { Name = "visual." + to, Dims = t.Dims, Data = t.Data, Half = t.Half, BFloat = t.BFloat });
        }
        foreach (string end in new[] { "weight", "bias" })
        {
            for (int b = 0; b < spec.Blocks; b++)
            {
                Add($"v.blk.{b}.ln1.{end}", $"blocks.{b}.norm1.{end}");
                Add($"v.blk.{b}.ln2.{end}", $"blocks.{b}.norm2.{end}");
                Add($"v.blk.{b}.attn_qkv.{end}", $"blocks.{b}.attn.qkv.{end}");
                Add($"v.blk.{b}.attn_out.{end}", $"blocks.{b}.attn.proj.{end}");
                Add($"v.blk.{b}.ffn_up.{end}", $"blocks.{b}.mlp.linear_fc1.{end}");
                Add($"v.blk.{b}.ffn_down.{end}", $"blocks.{b}.mlp.linear_fc2.{end}");
            }
            Add($"v.post_ln.{end}", $"merger.norm.{end}");
            Add($"mm.0.{end}", $"merger.linear_fc1.{end}");
            Add($"mm.2.{end}", $"merger.linear_fc2.{end}");
            for (int i = 0; i < spec.DeepStack.Length; i++)
            {
                string from = $"v.deepstack.{spec.DeepStack[i]}.", to = $"deepstack_merger_list.{i}.";
                Add(from + "norm." + end, to + "norm." + end);
                Add(from + "fc1." + end, to + "linear_fc1." + end);
                Add(from + "fc2." + end, to + "linear_fc2." + end);
            }
        }
        Add("v.patch_embd.bias", "patch_embed.proj.bias");
        Add("v.position_embd.weight", "pos_embed.weight");
        float[] slice0 = mmproj["v.patch_embd.weight"].Data, slice1 = mmproj["v.patch_embd.weight.1"].Data;
        int pp = spec.PatchSize * spec.PatchSize, planes = 3 * spec.Hidden;
        var conv = new float[2L * planes * pp];
        for (int plane = 0; plane < planes; plane++)
        {
            Array.Copy(slice0, (long)plane * pp, conv, (2L * plane) * pp, pp);
            Array.Copy(slice1, (long)plane * pp, conv, (2L * plane + 1) * pp, pp);
        }
        tensors.Add(new TensorSpec
        {
            Name = "visual.patch_embed.proj.weight",
            Dims = new[] { (ulong)spec.PatchSize, (ulong)spec.PatchSize, 2UL, (ulong)planes },
            Data = conv,
        });
        var kv = new List<KvEntry> { new KvStr { Key = "general.architecture", V = "qwen3vl" } };
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        WriteGguf(fs, kv, tensors);
        return path;
    }

    /// <summary>
    /// A GLM-OCR tower's shape (GLM-5.3 Flash's <c>glm5next</c> mmproj): <see cref="Hidden"/> wide blocks of
    /// <see cref="Heads"/> heads, a <see cref="Intermediate"/>-wide clamped SwiGLU, and a merger to rows of
    /// <see cref="ProjectionDim"/> (the text model's width) through a <see cref="MergerIntermediate"/>-wide SwiGLU. The defaults
    /// are a wiring and arithmetic fixture at the real tower's head width (64) with a clamp the activations reach;
    /// <see cref="Production"/> is the published tower's geometry (24 blocks of 1024, 16 heads, FFN 4096, projection and merger
    /// 6144) for encode-time benches. <see cref="BF16"/> stores every matrix and kernel BF16 (the published mmproj-BF16), the
    /// vectors F32.
    /// </summary>
    internal sealed record GlmOcrSpec
    {
        public int PatchSize { get; init; } = 14;
        public int Hidden { get; init; } = 256;
        public int Intermediate { get; init; } = 512;
        public int Heads { get; init; } = 4;
        public int Blocks { get; init; } = 2;
        public int ProjectionDim { get; init; } = 256;
        public int MergerIntermediate { get; init; } = 512;
        public float SwigluLimit { get; init; } = 3f;
        public bool BF16 { get; init; }
        public string Name { get; init; } = "tiny-glm-ocr";

        /// <summary>The standard deviation the gate and up products give unit inputs: 2 puts a tenth of them past the
        /// fixture's clamp of 3, so the clamp is exercised. The other products give order-one activations, the merger rows of the
        /// text embeddings' order.</summary>
        public float GateUpStd { get; init; } = 2f;

        /// <summary>The published GLM-5.3 Flash mmproj's geometry (its projection and merger width inferred from the file's
        /// size: 1,164,010,080 bytes of BF16 matrices with F32 vectors), clamp 10.</summary>
        public static GlmOcrSpec Production(bool bf16 = true) => new()
        {
            Hidden = 1024, Intermediate = 4096, Heads = 16, Blocks = 24, ProjectionDim = 6144, MergerIntermediate = 6144,
            SwigluLimit = 10f, BF16 = bf16, Name = "glm-ocr-production-widths", GateUpStd = 1f,
        };
    }

    /// <summary>
    /// Writes a GLM-OCR mmproj (<c>clip.projector_type</c> <c>glm5next</c>) in llama.cpp's layout: the two patch-kernel slices,
    /// per block RMS <c>ln1</c>/<c>ln2</c>, the fused biased qkv, per-head <c>attn_q_norm</c>/<c>attn_k_norm</c>, the biased
    /// output and the biased gate / up / down, then <c>v.post_ln</c> and the merger (<c>mm.patch_merger</c> conv kernel
    /// [2, 2, hidden, proj] and bias, <c>mm.model.fc</c>, <c>mm.post_norm</c> weight and bias, <c>mm.gate</c> / <c>mm.up</c> /
    /// <c>mm.down</c>). Values are deterministic per tensor name.
    /// </summary>
    internal static string WriteGlmOcr(string path, GlmOcrSpec spec)
    {
        int c = spec.Hidden, ff = spec.Intermediate, p = spec.PatchSize, proj = spec.ProjectionDim, mff = spec.MergerIntermediate;
        int head = c / spec.Heads;
        float Scale(int inputs, float target) => target * 1.7320508f / MathF.Sqrt(inputs);   // uniform values of that output std
        var tensors = new List<TensorSpec>
        {
            Gen("v.patch_embd.weight", Scale(3 * p * p, 0.7f), p, p, 3, c),
            Gen("v.patch_embd.weight.1", Scale(3 * p * p, 0.7f), p, p, 3, c),
            Gen("v.patch_embd.bias", 0.05f, c),
            Gen("v.post_ln.weight", 0.1f, c, offset: 1f),
            Gen("mm.patch_merger.weight", Scale(4 * c, 1f), 2, 2, c, proj),
            Gen("mm.patch_merger.bias", 0.05f, proj),
            Gen("mm.model.fc.weight", Scale(proj, 1f), proj, proj),
            Gen("mm.post_norm.weight", 0.1f, proj, offset: 1f),
            Gen("mm.post_norm.bias", 0.05f, proj),
            Gen("mm.gate.weight", Scale(proj, spec.GateUpStd), proj, mff),
            Gen("mm.up.weight", Scale(proj, spec.GateUpStd), proj, mff),
            Gen("mm.down.weight", Scale(mff, 0.3f), mff, proj),
        };
        for (int b = 0; b < spec.Blocks; b++)
        {
            string n = $"v.blk.{b}.";
            tensors.Add(Gen(n + "ln1.weight", 0.1f, c, offset: 1f));
            tensors.Add(Gen(n + "attn_qkv.weight", Scale(c, 1f), c, 3 * c));
            tensors.Add(Gen(n + "attn_qkv.bias", 0.05f, 3 * c));
            tensors.Add(Gen(n + "attn_q_norm.weight", 0.2f, head, offset: 1f));
            tensors.Add(Gen(n + "attn_k_norm.weight", 0.2f, head, offset: 1f));
            tensors.Add(Gen(n + "attn_out.weight", Scale(c, 0.5f), c, c));
            tensors.Add(Gen(n + "attn_out.bias", 0.05f, c));
            tensors.Add(Gen(n + "ln2.weight", 0.1f, c, offset: 1f));
            tensors.Add(Gen(n + "ffn_gate.weight", Scale(c, spec.GateUpStd), c, ff));
            tensors.Add(Gen(n + "ffn_gate.bias", 0.05f, ff));
            tensors.Add(Gen(n + "ffn_up.weight", Scale(c, spec.GateUpStd), c, ff));
            tensors.Add(Gen(n + "ffn_up.bias", 0.05f, ff));
            tensors.Add(Gen(n + "ffn_down.weight", Scale(ff, 0.3f), ff, c));
            tensors.Add(Gen(n + "ffn_down.bias", 0.05f, c));
        }
        if (spec.BF16)
            foreach (TensorSpec t in tensors)
                if (t.Dims.Length >= 2) t.BFloat = true;
        var kv = new List<KvEntry>
        {
            new KvStr { Key = "general.architecture", V = "clip" },
            new KvStr { Key = "general.type", V = "mmproj" },
            new KvStr { Key = "general.name", V = spec.Name },
            new KvBool { Key = "clip.has_vision_encoder", V = true },
            new KvStr { Key = "clip.projector_type", V = "glm5next" },
            new KvU32 { Key = "clip.vision.image_size", V = 448 },
            new KvU32 { Key = "clip.vision.patch_size", V = (uint)p },
            new KvU32 { Key = "clip.vision.embedding_length", V = (uint)c },
            new KvU32 { Key = "clip.vision.feed_forward_length", V = (uint)ff },
            new KvU32 { Key = "clip.vision.attention.head_count", V = (uint)spec.Heads },
            new KvU32 { Key = "clip.vision.block_count", V = (uint)spec.Blocks },
            new KvU32 { Key = "clip.vision.projection_dim", V = (uint)proj },
            new KvU32 { Key = "clip.vision.spatial_merge_size", V = MergeSize },
            new KvF32 { Key = "clip.vision.attention.layer_norm_epsilon", V = 1e-5f },
            new KvF32 { Key = "clip.vision.rope.freq_base", V = 10000f },
            new KvF32 { Key = "clip.vision.swiglu_limit", V = spec.SwigluLimit },
            new KvU32 { Key = "general.file_type", V = spec.BF16 ? 32u : 0u },
            new KvU32 { Key = "general.quantization_version", V = 2 },
        };
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        WriteGguf(fs, kv, tensors);
        return path;
    }

    private static List<TensorSpec> Build(Spec spec)
    {
        int hidden = spec.Hidden, ff = spec.Intermediate, patch = spec.PatchSize;
        int gridPerSide = spec.ImageSize / patch;
        int mergedHidden = hidden * MergeSize * MergeSize;
        var tensors = new List<TensorSpec>
        {
            // GGUF dims are ne0-first (the reverse of the row-major managed shape).
            Gen("v.patch_embd.weight", 0.05f, patch, patch, 3, hidden),
            Gen("v.patch_embd.weight.1", 0.05f, patch, patch, 3, hidden),
            Gen("v.patch_embd.bias", 0.05f, hidden),
            Gen("v.position_embd.weight", 0.1f, hidden, gridPerSide * gridPerSide),
            Gen("v.post_ln.weight", 0.1f, hidden, offset: 1f),
            Gen("v.post_ln.bias", 0.05f, hidden),
            Gen("mm.0.weight", 0.1f, mergedHidden, mergedHidden),
            Gen("mm.0.bias", 0.05f, mergedHidden),
            Gen("mm.2.weight", 0.1f, mergedHidden, spec.ProjectionDim),
            Gen("mm.2.bias", 0.05f, spec.ProjectionDim),
        };
        for (int b = 0; b < spec.Blocks; b++)
        {
            string p = $"v.blk.{b}";
            tensors.Add(Gen($"{p}.ln1.weight", 0.1f, hidden, offset: 1f));
            tensors.Add(Gen($"{p}.ln1.bias", 0.05f, hidden));
            tensors.Add(Gen($"{p}.attn_qkv.weight", 0.1f, hidden, 3 * hidden));
            tensors.Add(Gen($"{p}.attn_qkv.bias", 0.05f, 3 * hidden));
            tensors.Add(Gen($"{p}.attn_out.weight", 0.1f, hidden, hidden));
            tensors.Add(Gen($"{p}.attn_out.bias", 0.05f, hidden));
            tensors.Add(Gen($"{p}.ln2.weight", 0.1f, hidden, offset: 1f));
            tensors.Add(Gen($"{p}.ln2.bias", 0.05f, hidden));
            tensors.Add(Gen($"{p}.ffn_up.weight", 0.1f, hidden, ff));
            tensors.Add(Gen($"{p}.ffn_up.bias", 0.05f, ff));
            tensors.Add(Gen($"{p}.ffn_down.weight", 0.1f, ff, hidden));
            tensors.Add(Gen($"{p}.ffn_down.bias", 0.05f, hidden));
        }
        foreach (int b in spec.DeepStack)
        {
            string p = $"v.deepstack.{b}";
            tensors.Add(Gen($"{p}.norm.weight", 0.1f, mergedHidden, offset: 1f));
            tensors.Add(Gen($"{p}.norm.bias", 0.05f, mergedHidden));
            tensors.Add(Gen($"{p}.fc1.weight", 0.1f, mergedHidden, mergedHidden));
            tensors.Add(Gen($"{p}.fc1.bias", 0.05f, mergedHidden));
            tensors.Add(Gen($"{p}.fc2.weight", 0.1f, mergedHidden, spec.ProjectionDim));
            tensors.Add(Gen($"{p}.fc2.bias", 0.05f, spec.ProjectionDim));
        }
        if (spec.F16 || spec.BF16)
            foreach (TensorSpec t in tensors)
                if (t.Dims.Length == 2 && t.Dims[0] % 32 == 0 && t.Name.EndsWith(".weight", StringComparison.Ordinal)
                    && !t.Name.Contains("norm", StringComparison.Ordinal) && !t.Name.Contains("ln", StringComparison.Ordinal)
                    && t.Name != "v.position_embd.weight")
                {
                    t.Half = spec.F16;
                    t.BFloat = !spec.F16;
                }
        return tensors;
    }

    /// <summary>The BF16 bits of <paramref name="value"/>, rounded to nearest even.</summary>
    internal static int BFloat16Bits(float value)
    {
        int bits = BitConverter.SingleToInt32Bits(value);
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF;
    }

    private sealed class TensorSpec
    {
        public string Name = "";
        public ulong[] Dims = Array.Empty<ulong>();
        public float[] Data = Array.Empty<float>();
        public bool Half;
        public bool BFloat;
    }

    private static TensorSpec Gen(string name, float scale, params int[] dims) => Gen(name, scale, 0f, dims);

    private static TensorSpec Gen(string name, float scale, int dim, float offset) => Gen(name, scale, offset, new[] { dim });

    private static TensorSpec Gen(string name, float scale, float offset, int[] dims)
    {
        long n = 1;
        foreach (int d in dims) n *= d;
        uint state = Fnv1a(name) | 1u;
        var data = new float[n];
        for (long i = 0; i < n; i++)
        {
            // xorshift32, mapped to a roughly symmetric value in [-scale, scale].
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            data[i] = offset + scale * ((state & 0xFFFF) / 32767.5f - 1f);
        }
        var ul = new ulong[dims.Length];
        for (int i = 0; i < dims.Length; i++) ul[i] = (ulong)dims[i];
        return new TensorSpec { Name = name, Dims = ul, Data = data };
    }

    private static uint Fnv1a(string text)
    {
        uint h = 2166136261;
        foreach (char c in text) { h ^= c; h *= 16777619; }
        return h;
    }

    private abstract class KvEntry { public string Key = ""; public abstract void Write(BinaryWriter w); }
    private sealed class KvU32 : KvEntry { public uint V; public override void Write(BinaryWriter w) { w.Write((uint)4); w.Write(V); } }
    private sealed class KvF32 : KvEntry { public float V; public override void Write(BinaryWriter w) { w.Write((uint)6); w.Write(V); } }
    private sealed class KvBool : KvEntry { public bool V; public override void Write(BinaryWriter w) { w.Write((uint)7); w.Write(V); } }
    private sealed class KvStr : KvEntry { public string V = ""; public override void Write(BinaryWriter w) { w.Write((uint)8); WriteStr(w, V); } }

    private static void WriteStr(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }

    private static void WriteGguf(Stream fs, List<KvEntry> kv, List<TensorSpec> tensors)
    {
        using var head = new MemoryStream();
        using (var w = new BinaryWriter(head, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(0x46554747u);            // "GGUF"
            w.Write(3u);                      // version
            w.Write((ulong)tensors.Count);
            w.Write((ulong)kv.Count);
            foreach (var e in kv)
            {
                WriteStr(w, e.Key);
                e.Write(w);
            }
            ulong offset = 0;
            foreach (var t in tensors)
            {
                WriteStr(w, t.Name);
                w.Write((uint)t.Dims.Length);
                foreach (ulong d in t.Dims) w.Write(d);
                w.Write(t.Half ? 1u : t.BFloat ? 30u : 0u);    // GGML_TYPE_F16 / GGML_TYPE_BF16 / GGML_TYPE_F32
                w.Write(offset);
                ulong bytes = (ulong)t.Data.Length * (t.Half || t.BFloat ? 2u : sizeof(float));
                offset += (bytes + Alignment - 1) / Alignment * Alignment;
            }
        }

        byte[] headBytes = head.ToArray();
        fs.Write(headBytes, 0, headBytes.Length);
        int pad = (Alignment - headBytes.Length % Alignment) % Alignment;
        for (int i = 0; i < pad; i++) fs.WriteByte(0);

        var zeros = new byte[Alignment];
        foreach (var t in tensors)
        {
            byte[] raw;
            if (t.Half)
            {
                raw = new byte[t.Data.Length * 2];
                for (int i = 0; i < t.Data.Length; i++)
                    BitConverter.TryWriteBytes(raw.AsSpan(2 * i), BitConverter.HalfToUInt16Bits((Half)t.Data[i]));
            }
            else if (t.BFloat)
            {
                raw = new byte[t.Data.Length * 2];
                for (int i = 0; i < t.Data.Length; i++)
                    BitConverter.TryWriteBytes(raw.AsSpan(2 * i), (ushort)BFloat16Bits(t.Data[i]));
            }
            else
            {
                raw = new byte[t.Data.Length * sizeof(float)];
                Buffer.BlockCopy(t.Data, 0, raw, 0, raw.Length);
            }
            fs.Write(raw, 0, raw.Length);
            int tailPad = (Alignment - raw.Length % Alignment) % Alignment;
            if (tailPad > 0) fs.Write(zeros, 0, tailPad);
        }
    }
}
