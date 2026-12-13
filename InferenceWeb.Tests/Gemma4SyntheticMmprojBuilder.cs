// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Text;
using System.Text.Json;

namespace InferenceWeb.Tests;

/// <summary>
/// Synthetic Gemma 4 vision projectors (mmproj GGUF, and the same SigLIP tower as a Hugging Face safetensors shard): the
/// SigLIP tower (<c>gemma4v</c>) with QAT activation clamps that bind (different bounds on q, k and v, shared on gate and up),
/// an output scale on block 1 and the output standardization, or the unified embedder (<c>gemma4uv</c>).
/// </summary>
internal static class Gemma4SyntheticMmprojBuilder
{
    private const int Alignment = 32;

    internal sealed record Spec
    {
        public bool Unified { get; init; }
        public int Hidden { get; init; } = 64;
        public int Intermediate { get; init; } = 96;
        public int Heads { get; init; } = 4;
        public int Blocks { get; init; } = 2;
        public int Patch { get; init; } = 4;
        public int Merge { get; init; } = 2;
        public int Projection { get; init; } = 48;
        public int MaxPosition { get; init; } = 32;
        /// <summary>Product weights stored F16 (2-D, rows a multiple of 32 values).</summary>
        public bool F16 { get; init; }
        /// <summary>Block 1 scales its output (v.blk.1.out_scale.weight; Hugging Face shards have no such tensor).</summary>
        public bool OutScale { get; init; } = true;
    }

    /// <summary>The projector's tensors: name to (ggml extents, values as stored, F16-rounded where <see cref="Spec.F16"/>).</summary>
    internal static Dictionary<string, (long[] Ne, float[] Data)> Tensors(Spec spec)
    {
        var map = new Dictionary<string, (long[], float[])>();
        foreach (Entry e in Build(spec))
            map[e.Name] = (e.Ne, e.Half ? Array.ConvertAll(e.Data, v => (float)(Half)v) : e.Data);
        return map;
    }

    internal static string Write(string path, Spec spec)
    {
        List<Entry> tensors = Build(spec);
        var kv = new List<(string Key, Action<BinaryWriter> Value)>
        {
            ("general.architecture", w => Str(w, "clip")),
            ("clip.vision.projector_type", w => Str(w, spec.Unified ? "gemma4uv" : "gemma4v")),
            ("clip.vision.embedding_length", w => U32(w, spec.Hidden)),
            ("clip.vision.feed_forward_length", w => U32(w, spec.Intermediate)),
            ("clip.vision.attention.head_count", w => U32(w, spec.Heads)),
            ("clip.vision.block_count", w => U32(w, spec.Unified ? 0 : spec.Blocks)),
            ("clip.vision.projection_dim", w => U32(w, spec.Projection)),
            ("clip.vision.patch_size", w => U32(w, spec.Patch)),
            ("clip.vision.projector_scale_factor", w => U32(w, spec.Merge)),
            ("clip.vision.attention.layer_norm_epsilon", w => { w.Write(6u); w.Write(1e-6f); }),
            ("clip.vision.image_mean", w => F32Array(w, spec.Unified ? new[] { 0f, 0f, 0f } : new[] { .5f, .5f, .5f })),
            ("clip.vision.image_std", w => F32Array(w, spec.Unified ? new[] { 1f, 1f, 1f } : new[] { .5f, .5f, .5f })),
        };
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using (var head = new MemoryStream())
        {
            using (var w = new BinaryWriter(head, Encoding.UTF8, leaveOpen: true))
            {
                w.Write(0x46554747u);
                w.Write(3u);
                w.Write((ulong)tensors.Count);
                w.Write((ulong)kv.Count);
                foreach (var (key, value) in kv)
                {
                    WriteStr(w, key);
                    value(w);
                }
                ulong offset = 0;
                foreach (Entry t in tensors)
                {
                    WriteStr(w, t.Name);
                    w.Write((uint)t.Ne.Length);
                    foreach (long d in t.Ne) w.Write((ulong)d);
                    w.Write(t.Half ? 1u : 0u);
                    w.Write(offset);
                    ulong bytes = (ulong)t.Data.Length * (t.Half ? 2u : 4u);
                    offset += (bytes + Alignment - 1) / Alignment * Alignment;
                }
            }
            byte[] bytesOut = head.ToArray();
            fs.Write(bytesOut);
            for (int i = 0; i < (Alignment - bytesOut.Length % Alignment) % Alignment; i++) fs.WriteByte(0);
        }
        foreach (Entry t in tensors)
        {
            byte[] raw = new byte[t.Data.Length * (t.Half ? 2 : 4)];
            if (t.Half)
                for (int i = 0; i < t.Data.Length; i++) BitConverter.TryWriteBytes(raw.AsSpan(2 * i), BitConverter.HalfToUInt16Bits((Half)t.Data[i]));
            else Buffer.BlockCopy(t.Data, 0, raw, 0, raw.Length);
            fs.Write(raw);
            for (int i = 0; i < (Alignment - raw.Length % Alignment) % Alignment; i++) fs.WriteByte(0);
        }
        return path;
    }

    /// <summary>The SigLIP tower of <paramref name="spec"/> as the Hugging Face shard names it (<c>model.encoder.vision_tower.*</c>,
    /// rows [out, in] row-major, the patch kernel's rows [ky][kx][c]), with no clamp scalars (use_clipped_linears false).</summary>
    internal static string WriteSafetensors(string path, Spec spec)
    {
        if (spec.Unified) throw new ArgumentException("the safetensors form is the SigLIP tower's");
        Dictionary<string, (long[] Ne, float[] Data)> t = Tensors(spec with { F16 = false });
        const string tower = "model.encoder.vision_tower.", layer = tower + "encoder.layers.";
        var named = new List<(string Name, long[] Shape, float[] Data)>();
        int p = spec.Patch, h = spec.Hidden, stride = 3 * p * p;
        {
            float[] rows = t["v.patch_embd.weight"].Data;   // [h][c][ky][kx]
            var hf = new float[rows.Length];
            for (int f = 0; f < h; f++)
                for (int ky = 0; ky < p; ky++)
                    for (int kx = 0; kx < p; kx++)
                        for (int c = 0; c < 3; c++)
                            hf[(long)f * stride + ((long)ky * p + kx) * 3 + c] = rows[(long)f * stride + ((long)c * p + ky) * p + kx];
            named.Add((tower + "patch_embedder.input_proj.weight", new long[] { h, stride }, hf));
        }
        named.Add((tower + "patch_embedder.position_embedding_table", new long[] { 2, spec.MaxPosition, h }, t["v.position_embd.weight"].Data));
        named.Add((tower + "std_bias", new long[] { h }, t["v.std_bias"].Data));
        named.Add((tower + "std_scale", new long[] { h }, t["v.std_scale"].Data));
        for (int b = 0; b < spec.Blocks; b++)
        {
            string s = $"{layer}{b}.", d = $"v.blk.{b}.";
            void Put(string to, string from) { var (ne, data) = t[d + from]; named.Add((s + to, ne.Reverse().ToArray(), data)); }
            Put("input_layernorm.weight", "ln1.weight");
            Put("post_attention_layernorm.weight", "attn_post_norm.weight");
            Put("pre_feedforward_layernorm.weight", "ln2.weight");
            Put("post_feedforward_layernorm.weight", "ffn_post_norm.weight");
            Put("self_attn.q_proj.linear.weight", "attn_q.weight");
            Put("self_attn.k_proj.linear.weight", "attn_k.weight");
            Put("self_attn.v_proj.linear.weight", "attn_v.weight");
            Put("self_attn.o_proj.linear.weight", "attn_out.weight");
            Put("self_attn.q_norm.weight", "attn_q_norm.weight");
            Put("self_attn.k_norm.weight", "attn_k_norm.weight");
            Put("mlp.gate_proj.linear.weight", "ffn_gate.weight");
            Put("mlp.up_proj.linear.weight", "ffn_up.weight");
            Put("mlp.down_proj.linear.weight", "ffn_down.weight");
        }
        named.Add(("model.encoder.embed_vision.embedding_projection.weight", new long[] { spec.Projection, h }, t["mm.input_projection.weight"].Data));

        var header = new Dictionary<string, object>();
        long at = 0;
        foreach (var (name, shape, data) in named)
        {
            header[name] = new { dtype = "F32", shape, data_offsets = new[] { at, at + data.Length * 4L } };
            at += data.Length * 4L;
        }
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        fs.Write(BitConverter.GetBytes((ulong)json.Length));
        fs.Write(json);
        foreach (var (_, _, data) in named)
        {
            var raw = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, raw, 0, raw.Length);
            fs.Write(raw);
        }
        return path;
    }

    private sealed record Entry(string Name, long[] Ne, float[] Data, bool Half);

    private static List<Entry> Build(Spec s)
    {
        var list = new List<Entry>();
        void Add(string name, float scale, float offset, params long[] ne)
            => list.Add(new Entry(name, ne, Gen(name, scale, offset, ne), s.F16 && ne.Length == 2 && ne[0] % 32 == 0 && name.EndsWith(".weight")
                && !name.Contains("norm") && !name.StartsWith("v.position")));
        void Scalar(string name, float value) => list.Add(new Entry(name, new long[] { 1 }, new[] { value }, false));
        int h = s.Hidden, d = s.Hidden / s.Heads;
        if (s.Unified)
        {
            int unit = s.Patch * s.Merge, values = 3 * unit * unit;
            Add("v.patch_norm.1.weight", 0.1f, 1f, values);
            Add("v.patch_norm.1.bias", 0.05f, 0f, values);
            Add("v.patch_embd.weight", 0.05f, 0f, unit, unit, 3, h);
            Add("v.patch_embd.bias", 0.05f, 0f, h);
            Add("v.patch_norm.2.weight", 0.1f, 1f, h);
            Add("v.patch_norm.2.bias", 0.05f, 0f, h);
            Add("v.position_embd.weight", 0.2f, 0f, h, s.MaxPosition, 2);
            Add("v.patch_norm.3.weight", 0.1f, 1f, h);
            Add("v.patch_norm.3.bias", 0.05f, 0f, h);
            Add("mm.input_projection.weight", 0.1f, 0f, h, s.Projection);
            return list;
        }
        Add("v.patch_embd.weight", 0.08f, 0f, s.Patch, s.Patch, 3, h);
        Add("v.position_embd.weight", 0.2f, 0f, h, s.MaxPosition, 2);
        for (int b = 0; b < s.Blocks; b++)
        {
            string p = $"v.blk.{b}";
            Add($"{p}.ln1.weight", 0.1f, 1f, h);
            Add($"{p}.attn_q.weight", 0.15f, 0f, h, h);
            Add($"{p}.attn_k.weight", 0.15f, 0f, h, h);
            Add($"{p}.attn_v.weight", 0.15f, 0f, h, h);
            Add($"{p}.attn_q_norm.weight", 0.1f, 1f, d);
            Add($"{p}.attn_k_norm.weight", 0.1f, 1f, d);
            Add($"{p}.attn_out.weight", 0.15f, 0f, h, h);
            Add($"{p}.attn_post_norm.weight", 0.1f, 1f, h);
            Add($"{p}.ln2.weight", 0.1f, 1f, h);
            Add($"{p}.ffn_gate.weight", 0.15f, 0f, h, s.Intermediate);
            Add($"{p}.ffn_up.weight", 0.15f, 0f, h, s.Intermediate);
            Add($"{p}.ffn_down.weight", 0.15f, 0f, s.Intermediate, h);
            Add($"{p}.ffn_post_norm.weight", 0.1f, 1f, h);
            // Clamps that bind: q, k and v take different input bounds, gate and up the same.
            Scalar($"{p}.attn_q.input_min", -0.9f); Scalar($"{p}.attn_q.input_max", 0.8f);
            Scalar($"{p}.attn_q.output_min", -0.6f); Scalar($"{p}.attn_q.output_max", 0.7f);
            Scalar($"{p}.attn_k.input_min", -0.7f); Scalar($"{p}.attn_k.input_max", 0.95f);
            Scalar($"{p}.attn_v.output_min", -0.5f); Scalar($"{p}.attn_v.output_max", 0.55f);
            Scalar($"{p}.ffn_gate.input_min", -1.1f); Scalar($"{p}.ffn_gate.input_max", 1.0f);
            Scalar($"{p}.ffn_up.input_min", -1.1f); Scalar($"{p}.ffn_up.input_max", 1.0f);
            Scalar($"{p}.ffn_down.output_min", -0.4f); Scalar($"{p}.ffn_down.output_max", 0.45f);
            if (b == 1 && s.OutScale) Add($"{p}.out_scale.weight", 0.2f, 1f, h);
        }
        Add("v.std_bias", 0.1f, 0f, h);
        Add("v.std_scale", 0.2f, 1f, h);
        Add("mm.input_projection.weight", 0.1f, 0f, h, s.Projection);
        return list;
    }

    private static float[] Gen(string name, float scale, float offset, long[] ne)
    {
        long n = 1;
        foreach (long e in ne) n *= e;
        uint state = 2166136261;
        foreach (char c in name) { state ^= c; state *= 16777619; }
        state |= 1;
        var data = new float[n];
        for (long i = 0; i < n; i++)
        {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            data[i] = offset + scale * ((state & 0xFFFF) / 32767.5f - 1f);
        }
        return data;
    }

    private static void Str(BinaryWriter w, string s) { w.Write(8u); WriteStr(w, s); }

    private static void U32(BinaryWriter w, int v) { w.Write(4u); w.Write((uint)v); }

    private static void F32Array(BinaryWriter w, float[] values)
    {
        w.Write(9u);   // array
        w.Write(6u);   // of float32
        w.Write((ulong)values.Length);
        foreach (float v in values) w.Write(v);
    }

    private static void WriteStr(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }
}
