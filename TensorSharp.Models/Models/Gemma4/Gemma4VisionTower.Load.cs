// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
#nullable enable
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.Json;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The tower's weights from an mmproj GGUF or from a Hugging Face <c>.safetensors</c> shard (published GGUF conversions of some
    /// Gemma-4-family checkpoints drop the vision tower: <c>google/diffusiongemma-26B-A4B-it</c> ships one only in
    /// <c>model-00011-of-00011.safetensors</c>, under <c>model.encoder.vision_tower.*</c>). Either way the program reads the same
    /// names: <c>v.blk.N.*</c>, the patch kernel as [3 P P, width] rows (<c>v.patch_rows</c>), both position tables as one
    /// [width, 2 positions] table (<c>v.position_rows</c>: the column table, then the row table) and the projection.
    /// </summary>
    public sealed partial class Gemma4VisionTower
    {
        private const string SafetensorsTowerPrefix = "model.encoder.vision_tower.";
        private const string SafetensorsLayerPrefix = SafetensorsTowerPrefix + "encoder.layers.";
        private const string SafetensorsProjectorName = "model.encoder.embed_vision.embedding_projection.weight";

        /// <summary>True when <paramref name="path"/> is read as a safetensors vision tower rather than an mmproj GGUF.</summary>
        internal static bool IsSafetensorsProjector(string? path)
            => !string.IsNullOrEmpty(path) && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);

        // ================================================================ GGUF

        private void LoadGguf(string path)
        {
            using var gguf = new GgufFile(path);
            int nMerge = (int)gguf.GetUint32("clip.vision.projector_scale_factor", 0);
            // llama.cpp's spelling (clip-impl.h KEY_PROJ_SCALE_FACTOR).
            if (nMerge == 0) nMerge = (int)gguf.GetUint32("clip.vision.projector.scale_factor", 0);
            HiddenSize = (int)gguf.GetUint32("clip.vision.embedding_length", 768);
            IntermediateSize = (int)gguf.GetUint32("clip.vision.feed_forward_length", 3072);
            HeadCount = (int)gguf.GetUint32("clip.vision.attention.head_count", 12);
            BlockCount = (int)gguf.GetUint32("clip.vision.block_count", 16);
            Eps = gguf.GetFloat32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
            ProjectionDim = (int)gguf.GetUint32("clip.vision.projection_dim", 2560);
            PatchSize = (int)gguf.GetUint32("clip.vision.patch_size", 16);
            NMerge = nMerge == 0 ? 3 : nMerge;
            ProjectorType = gguf.GetString("clip.vision.projector_type", "gemma4v") ?? "gemma4v";
            ImageMean = gguf.GetFloatArray("clip.vision.image_mean") ?? Array.Empty<float>();
            ImageStd = gguf.GetFloatArray("clip.vision.image_std") ?? Array.Empty<float>();
            if (ProjectorType is not ("gemma4v" or "gemma4uv"))
                throw new InvalidDataException($"'{path}': projector type '{ProjectorType}' is not a Gemma 4 vision tower (gemma4v or gemma4uv).");
            if (IsUnified) BlockCount = 0;
            CheckGeometry(path);

            // q and k in the rotary's channel order (RotaryChannelOrder): their rows' raw blocks reordered as they are read (with
            // the tower's other weights, several at a time: NetworkWeights.LoadGguf's transform), the norms' values below.
            var rotaryOrdered = new HashSet<string>(StringComparer.Ordinal);
            for (int i = 0; i < BlockCount; i++)
                foreach (string linear in new[] { "attn_q", "attn_k" })
                {
                    string name = $"v.blk.{i}.{linear}.weight";
                    GgufTensorInfo info = Tensor(gguf, name);
                    if (info.Shape.Length != 2 || (long)info.Shape[0] != HiddenSize || (long)info.Shape[1] != HiddenSize)
                        throw new InvalidDataException($"'{path}': '{name}' is not [{HiddenSize}, {HiddenSize}].");
                    rotaryOrdered.Add(name);
                }
            int hidden = HiddenSize, heads = HeadCount, headDim = HeadDim;
            Weights.LoadGguf(gguf, name => name == "mm.input_projection.weight" || rotaryOrdered.Contains(name)
                || (name.StartsWith("v.", StringComparison.Ordinal) && name != "v.patch_embd.weight" && name != "v.position_embd.weight"
                    && !IsClampScalar(name) && !IsRotaryOrdered(name)),
                name => rotaryOrdered.Contains(name) ? (RawBytesTransform)(raw => RotaryChannelOrder(raw, raw.Length / hidden, heads, headDim)) : null);
            for (int i = 0; i < BlockCount; i++)
                foreach (string linear in new[] { "attn_q", "attn_k" })
                {
                    string norm = $"v.blk.{i}.{linear}_norm.weight";
                    float[] scale = ReadFloats(gguf, Tensor(gguf, norm));
                    if (scale.Length != HeadDim) throw new InvalidDataException($"'{path}': '{norm}' holds {scale.Length} values, not {HeadDim}.");
                    RotaryChannelOrder(scale, 1, 1, HeadDim);
                    Weights.AddF32(norm, scale, HeadDim);
                }
            foreach (var (name, info) in gguf.Tensors)
            {
                if (!IsClampScalar(name)) continue;
                string linear = name[..name.LastIndexOf('.')];
                float value = ReadFloats(gguf, info)[0];
                _clamps.TryGetValue(linear, out var c);
                if (!_clamps.ContainsKey(linear)) c = (float.MinValue, float.MaxValue, float.MinValue, float.MaxValue);
                if (name.EndsWith(".input_min", StringComparison.Ordinal)) c.InMin = value;
                else if (name.EndsWith(".input_max", StringComparison.Ordinal)) c.InMax = value;
                else if (name.EndsWith(".output_min", StringComparison.Ordinal)) c.OutMin = value;
                else c.OutMax = value;
                _clamps[linear] = c;
            }

            // The patch kernel [P, P, 3, width] (ggml extents) is width rows of [c][ky][kx]: the im2col rows' order.
            GgufTensorInfo patch = Tensor(gguf, "v.patch_embd.weight");
            int unit = IsUnified ? PatchSize * NMerge : PatchSize;
            if (patch.NumElements != 3L * unit * unit * HiddenSize)
                throw new InvalidDataException($"'{path}': v.patch_embd.weight holds {patch.NumElements} values, not 3 x {unit} x {unit} x {HiddenSize}.");
            Weights.LoadF32(gguf, "v.patch_embd.weight", PatchRows, 3L * unit * unit, HiddenSize);

            // The position tables [width, positions, 2] (ggml extents): the column table's rows, then the row table's.
            GgufTensorInfo position = Tensor(gguf, "v.position_embd.weight");
            if (position.Shape.Length < 2 || (long)position.Shape[0] != HiddenSize || position.NumElements % (2L * HiddenSize) != 0)
                throw new InvalidDataException($"'{path}': v.position_embd.weight is not two [{HiddenSize}, positions] tables.");
            _maxPosition = checked((int)(position.NumElements / (2L * HiddenSize)));
            Weights.LoadF32(gguf, "v.position_embd.weight", PositionRows, HiddenSize, 2L * _maxPosition);
            FinishLoad(path);
        }

        /// <summary>The q and k projections and their norms, which load in the rotary's channel order.</summary>
        private static bool IsRotaryOrdered(string name)
            => name.StartsWith("v.blk.", StringComparison.Ordinal) && (name.EndsWith(".attn_q.weight", StringComparison.Ordinal)
                || name.EndsWith(".attn_k.weight", StringComparison.Ordinal) || name.EndsWith(".attn_q_norm.weight", StringComparison.Ordinal)
                || name.EndsWith(".attn_k_norm.weight", StringComparison.Ordinal));

        /// <summary>
        /// The rows of q or k (or its norm's values) in the order the program's 2-D rotary reads a head (EmitBlocks): the second and
        /// third quarters of every head's <paramref name="headDim"/> rows swapped (its own inverse). <paramref name="rowLength"/> is
        /// a row's elements (its bytes for raw blocks).
        /// </summary>
        internal static void RotaryChannelOrder<T>(T[] rows, long rowLength, int heads, int headDim)
            => RotaryChannelOrder(rows.AsSpan(), rowLength, heads, headDim);

        /// <summary><see cref="RotaryChannelOrder{T}(T[], long, int, int)"/> over a span (a tensor's bytes where they were
        /// read).</summary>
        internal static void RotaryChannelOrder<T>(Span<T> rows, long rowLength, int heads, int headDim)
        {
            int quarter = headDim / 4;
            long span = quarter * rowLength;
            if (rows.Length != (long)heads * headDim * rowLength)
                throw new ArgumentException($"{rows.Length} elements are not {heads} heads of {headDim} rows of {rowLength}.");
            int width = checked((int)span);
            var swap = new T[width];
            for (int h = 0; h < heads; h++)
            {
                int second = checked((int)(((long)h * headDim + quarter) * rowLength)), third = second + width;
                rows.Slice(second, width).CopyTo(swap);
                rows.Slice(third, width).CopyTo(rows.Slice(second, width));
                swap.CopyTo(rows.Slice(third, width));
            }
        }

        private static bool IsClampScalar(string name)
            => name.StartsWith("v.blk.", StringComparison.Ordinal) && (name.EndsWith(".input_min", StringComparison.Ordinal)
                || name.EndsWith(".input_max", StringComparison.Ordinal) || name.EndsWith(".output_min", StringComparison.Ordinal)
                || name.EndsWith(".output_max", StringComparison.Ordinal));

        private static GgufTensorInfo Tensor(GgufFile gguf, string name)
            => gguf.Tensors.TryGetValue(name, out GgufTensorInfo? info) ? info : throw new InvalidDataException($"the vision projector has no '{name}'");

        private static float[] ReadFloats(GgufFile gguf, GgufTensorInfo info)
        {
            byte[] raw = gguf.ReadTensorData(info);
            var values = new float[info.NumElements];
            if (info.Type == GgmlTensorType.F32) Buffer.BlockCopy(raw, 0, values, 0, values.Length * sizeof(float));
            else NativeDequant.DequantizeToFloat32((int)info.Type, raw, 0, values, 0, values.LongLength);
            return values;
        }

        private void CheckGeometry(string path)
        {
            // The unified tower has no blocks: its file says 0 feed-forward width and 1 head.
            if (HiddenSize < 1 || ProjectionDim < 1 || PatchSize < 1 || NMerge < 1 || BlockCount < 0
                || (!IsUnified && (BlockCount < 1 || IntermediateSize < 1 || HeadCount < 1 || HiddenSize % HeadCount != 0
                    || HeadDim % 4 != 0)))
                throw new InvalidDataException($"'{path}': an inconsistent Gemma 4 vision tower (width {HiddenSize}, {HeadCount} heads, " +
                    $"ff {IntermediateSize}, {BlockCount} blocks, patch {PatchSize}, pool {NMerge}, projection {ProjectionDim}).");
        }

        /// <summary>Every weight the program reads is there, with the shapes the hyperparameters give.</summary>
        private void FinishLoad(string path)
        {
            void Need(string name, params long[] ne)
            {
                if (!Weights.Contains(name)) throw new InvalidDataException($"'{path}': the vision tower has no '{name}'.");
                long[] have = Weights.Get(name).Ne;
                for (int i = 0; i < ne.Length; i++)
                    if (i >= have.Length || have[i] != ne[i])
                        throw new InvalidDataException($"'{path}': '{name}' is [{string.Join(", ", have)}], not [{string.Join(", ", ne)}].");
            }
            Need("mm.input_projection.weight", HiddenSize, ProjectionDim);
            if (IsUnified)
            {
                long values = 3L * PatchSize * NMerge * PatchSize * NMerge;
                Need("v.patch_norm.1.weight", values);
                Need("v.patch_norm.1.bias", values);
                Need("v.patch_embd.bias", HiddenSize);
                foreach (string norm in new[] { "v.patch_norm.2", "v.patch_norm.3" })
                {
                    Need(norm + ".weight", HiddenSize);
                    Need(norm + ".bias", HiddenSize);
                }
                return;
            }
            for (int i = 0; i < BlockCount; i++)
            {
                string p = $"v.blk.{i}";
                foreach (string norm in new[] { "ln1", "attn_post_norm", "ln2", "ffn_post_norm" }) Need($"{p}.{norm}.weight", HiddenSize);
                Need($"{p}.attn_q_norm.weight", HeadDim);
                Need($"{p}.attn_k_norm.weight", HeadDim);
                foreach (string m in new[] { "attn_q", "attn_k", "attn_v", "attn_out" }) Need($"{p}.{m}.weight", HiddenSize, HiddenSize);
                Need($"{p}.ffn_gate.weight", HiddenSize, IntermediateSize);
                Need($"{p}.ffn_up.weight", HiddenSize, IntermediateSize);
                Need($"{p}.ffn_down.weight", IntermediateSize, HiddenSize);
            }
            _hasStandardization = Weights.Contains("v.std_bias") && Weights.Contains("v.std_scale");
        }

        // ================================================================ safetensors

        private void LoadSafetensors(string path)
        {
            using var st = new SafetensorsFile(path);
            string inputProj = SafetensorsTowerPrefix + "patch_embedder.input_proj.weight";
            if (!st.HasTensor(inputProj))
                throw new InvalidDataException($"'{path}' is not a Gemma-4 vision tower: missing '{inputProj}'. Point --mmproj at the " +
                    $"checkpoint shard that holds '{SafetensorsTowerPrefix}*' (for diffusiongemma-26B-A4B-it that is " +
                    "model-00011-of-00011.safetensors), or at an mmproj GGUF.");
            long[] projShape = st.TensorShape(inputProj);   // [width, 3 P P]
            if (projShape.Length != 2 || projShape[1] % 3 != 0)
                throw new InvalidDataException($"'{inputProj}' must be [width, 3 P P], got [{string.Join(", ", projShape)}].");
            HiddenSize = (int)projShape[0];
            int stride = (int)projShape[1];
            PatchSize = (int)Math.Round(Math.Sqrt(stride / 3.0));
            if (3L * PatchSize * PatchSize != stride) throw new InvalidDataException($"'{inputProj}' rows of {stride} are not 3 P P for an integer P.");

            int blocks = 0;
            while (st.HasTensor($"{SafetensorsLayerPrefix}{blocks}.input_layernorm.weight")) blocks++;
            if (blocks == 0)
                throw new InvalidDataException($"'{path}' has no '{SafetensorsLayerPrefix}0.input_layernorm.weight'; the vision tower's layers are missing.");
            BlockCount = blocks;
            string qNorm = $"{SafetensorsLayerPrefix}0.self_attn.q_norm.weight";
            if (!st.HasTensor(qNorm)) throw new InvalidDataException($"'{path}' is missing '{qNorm}'.");
            int headDim = (int)st.TensorShape(qNorm)[0];
            if (headDim <= 0 || HiddenSize % headDim != 0)
                throw new InvalidDataException($"vision head_dim {headDim} from '{qNorm}' does not divide the width {HiddenSize}.");
            HeadCount = HiddenSize / headDim;
            IntermediateSize = (int)st.TensorShape($"{SafetensorsLayerPrefix}0.mlp.gate_proj.linear.weight")[0];
            if (!st.HasTensor(SafetensorsProjectorName))
                throw new InvalidDataException($"'{path}' has a vision tower but no projector '{SafetensorsProjectorName}'.");
            ProjectionDim = (int)st.TensorShape(SafetensorsProjectorName)[0];
            (int nMerge, float eps) = ReadVisionConfigSidecar(path, HiddenSize);
            NMerge = nMerge;
            Eps = eps;
            ProjectorType = "gemma4v";
            // Trained on raw [0, 1] pixels (processor_config.json: do_normalize false, mean 0, std 1).
            ImageMean = new[] { 0f, 0f, 0f };
            ImageStd = new[] { 1f, 1f, 1f };
            CheckGeometry(path);

            // The patch kernel: Hugging Face rows are [ky][kx][c] (channel fastest); the im2col rows here are [c][ky][kx].
            {
                float[] source = st.ReadFloat32(inputProj);
                var rows = new float[source.Length];
                int p = PatchSize;
                for (long f = 0; f < HiddenSize; f++)
                {
                    long b = f * stride;
                    for (int ky = 0; ky < p; ky++)
                        for (int kx = 0; kx < p; kx++)
                            for (int c = 0; c < 3; c++)
                                rows[b + ((long)c * p + ky) * p + kx] = source[b + ((long)ky * p + kx) * 3 + c];
                }
                Weights.AddF32(PatchRows, rows, stride, HiddenSize);
            }
            // [2, positions, width]: table 0 by the patch's column, table 1 by its row.
            {
                string name = SafetensorsTowerPrefix + "patch_embedder.position_embedding_table";
                long[] shape = st.TensorShape(name);
                if (shape.Length != 3 || shape[0] != 2 || shape[2] != HiddenSize)
                    throw new InvalidDataException($"'{name}' is [{string.Join(", ", shape)}], not [2, positions, {HiddenSize}].");
                _maxPosition = checked((int)shape[1]);
                Weights.AddF32(PositionRows, st.ReadFloat32(name), HiddenSize, 2L * _maxPosition);
            }
            void Put(string to, string from, params long[] ne)
            {
                if (!st.HasTensor(from)) throw new InvalidDataException($"'{path}' is missing '{from}'.");
                float[] values = st.ReadFloat32(from);
                // q and k in the rotary's channel order (RotaryChannelOrder).
                if (IsRotaryOrdered(to))
                {
                    bool norm = ne.Length == 1;   // a norm's [HeadDim] values; else a projection's HiddenSize rows of HiddenSize
                    RotaryChannelOrder(values, norm ? 1 : HiddenSize, norm ? 1 : HeadCount, HeadDim);
                }
                Weights.AddF32(to, values, ne);
            }
            Put("v.std_bias", SafetensorsTowerPrefix + "std_bias", HiddenSize);
            Put("v.std_scale", SafetensorsTowerPrefix + "std_scale", HiddenSize);
            for (int i = 0; i < BlockCount; i++)
            {
                string s = $"{SafetensorsLayerPrefix}{i}.", d = $"v.blk.{i}.";
                // Sandwich norms: ln1 = input_layernorm, attn_post_norm = post_attention_layernorm, ln2 = pre_feedforward_layernorm,
                // ffn_post_norm = post_feedforward_layernorm.
                Put(d + "ln1.weight", s + "input_layernorm.weight", HiddenSize);
                Put(d + "attn_post_norm.weight", s + "post_attention_layernorm.weight", HiddenSize);
                Put(d + "ln2.weight", s + "pre_feedforward_layernorm.weight", HiddenSize);
                Put(d + "ffn_post_norm.weight", s + "post_feedforward_layernorm.weight", HiddenSize);
                // Linear [out, in] row-major: ggml extents [in, out]. The ".linear." segment is the Clippable* wrapper's (no clamp
                // scalars with use_clipped_linears false).
                Put(d + "attn_q.weight", s + "self_attn.q_proj.linear.weight", HiddenSize, HiddenSize);
                Put(d + "attn_k.weight", s + "self_attn.k_proj.linear.weight", HiddenSize, HiddenSize);
                Put(d + "attn_v.weight", s + "self_attn.v_proj.linear.weight", HiddenSize, HiddenSize);
                Put(d + "attn_out.weight", s + "self_attn.o_proj.linear.weight", HiddenSize, HiddenSize);
                Put(d + "attn_q_norm.weight", s + "self_attn.q_norm.weight", HeadDim);
                Put(d + "attn_k_norm.weight", s + "self_attn.k_norm.weight", HeadDim);
                Put(d + "ffn_gate.weight", s + "mlp.gate_proj.linear.weight", HiddenSize, IntermediateSize);
                Put(d + "ffn_up.weight", s + "mlp.up_proj.linear.weight", HiddenSize, IntermediateSize);
                Put(d + "ffn_down.weight", s + "mlp.down_proj.linear.weight", IntermediateSize, HiddenSize);
            }
            Put("mm.input_projection.weight", SafetensorsProjectorName, HiddenSize, ProjectionDim);
            FinishLoad(path);
        }

        /// <summary>pooling_kernel_size and rms_norm_eps from the checkpoint's config.json beside the shard (shapes cannot give them),
        /// where it describes a vision tower of this width; else the Gemma 4 vision values (3, 1e-6), said once.</summary>
        private static (int NMerge, float Eps) ReadVisionConfigSidecar(string shardPath, int towerHidden)
        {
            const int DefaultNMerge = 3;
            const float DefaultEps = 1e-6f;
            string defaults = $"pooling_kernel_size={DefaultNMerge}, rms_norm_eps={DefaultEps.ToString("G", CultureInfo.InvariantCulture)}";
            string? dir = Path.GetDirectoryName(Path.GetFullPath(shardPath));
            string configPath = dir == null ? "config.json" : Path.Combine(dir, "config.json");
            if (!File.Exists(configPath))
            {
                WarnVisionConfigDefaults($"No config.json beside '{shardPath}'; using the Gemma-4 vision values {defaults}.");
                return (DefaultNMerge, DefaultEps);
            }
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
                if (!doc.RootElement.TryGetProperty("vision_config", out var vc))
                {
                    WarnVisionConfigDefaults($"'{configPath}' has no vision_config; assuming {defaults}.");
                    return (DefaultNMerge, DefaultEps);
                }
                // A config.json in a shared model directory may be another model's: taken only for a tower of this width.
                if (!vc.TryGetProperty("hidden_size", out var hs) || !hs.TryGetInt32(out int configHidden) || configHidden != towerHidden)
                {
                    WarnVisionConfigDefaults($"'{configPath}' describes a different vision tower; assuming {defaults}.");
                    return (DefaultNMerge, DefaultEps);
                }
                int nMerge = vc.TryGetProperty("pooling_kernel_size", out var pk) && pk.TryGetInt32(out int pkv) ? pkv : DefaultNMerge;
                float eps = vc.TryGetProperty("rms_norm_eps", out var re) && re.TryGetDouble(out double rev) ? (float)rev : DefaultEps;
                if (nMerge <= 0) throw new InvalidDataException($"'{configPath}' vision_config.pooling_kernel_size must be positive, got {nMerge}.");
                return (nMerge, eps);
            }
            catch (JsonException ex)
            {
                throw new InvalidDataException($"Failed to parse '{configPath}': {ex.Message}", ex);
            }
        }

        private static int s_warnedVisionConfigDefaults;

        private static void WarnVisionConfigDefaults(string message)
        {
            if (System.Threading.Interlocked.Exchange(ref s_warnedVisionConfigDefaults, 1) == 0)
                Console.WriteLine($"[Gemma4VisionTower] {message}");
        }
    }
}
