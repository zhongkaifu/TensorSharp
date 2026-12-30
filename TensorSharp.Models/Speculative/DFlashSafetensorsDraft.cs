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
using System.Text.Json;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// A DFlash2 drafter as its trainer publishes it, one <c>model.safetensors</c> beside its <c>config.json</c>, read as the <c>dflash</c> GGUF
    /// that the loader takes (llama.cpp's names and keys): the tensors stay where they are in the file. For drafters whose configuration says
    /// that they read their target's mixer readouts (<c>dflash_config.tap_mode</c> = <c>readout</c>), as those of Mistral 5 do, for which there
    /// is no GGUF converter. As with a GGUF's header, what the configuration asks for and TensorSharp does not run is refused, never ignored.
    /// </summary>
    internal static class DFlashSafetensorsDraft
    {
        private const string Prefix = DFlashConfig.ArchName + ".";

        /// <summary>The keys of <c>dflash_config</c> that are read here.</summary>
        private static readonly string[] DraftKeys =
        {
            "block_size", "mask_token_id", "target_layer_ids", "tap_mode", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k", "arch",
        };

        private static readonly (string Published, string Gguf)[] GlobalNames =
        {
            ("fc.weight", "fc.weight"), ("hidden_norm.weight", "enc.output_norm.weight"), ("norm.weight", "output_norm.weight"),
            ("candidate_selector.hidden_projection.weight", "selector_hidden.weight"),
            ("candidate_selector.predecessor_codebook", "selector_predecessor.weight"),
            ("candidate_selector.successor_codebook", "selector_successor.weight"),
        };

        private static readonly (string Published, string Gguf)[] LayerNames =
        {
            ("input_layernorm.weight", "attn_norm.weight"), ("self_attn.q_proj.weight", "attn_q.weight"), ("self_attn.k_proj.weight", "attn_k.weight"),
            ("self_attn.v_proj.weight", "attn_v.weight"), ("self_attn.o_proj.weight", "attn_output.weight"),
            ("self_attn.q_norm.weight", "attn_q_norm.weight"), ("self_attn.k_norm.weight", "attn_k_norm.weight"),
            ("attention_conv.base_kernel", "attn_conv_base"), ("attention_conv.kernel_projection.weight", "attn_conv_proj.weight"),
            ("post_attention_layernorm.weight", "ffn_norm.weight"), ("mlp.gate_proj.weight", "ffn_gate.weight"), ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"), ("mlp_conv.base_kernel", "ffn_conv_base"),
            ("mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight"),
        };

        /// <summary>Whether <paramref name="path"/> names a safetensors file beside a DFlash drafter's configuration.</summary>
        internal static bool Names(string path)
        {
            if (!IsSafetensors(path) || ConfigOf(path) is not { } file || !File.Exists(file)) return false;
            try
            {
                using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(file));
                return IsDrafter(config.RootElement);
            }
            catch (JsonException) { return false; }
        }

        internal static bool IsSafetensors(string path) => path != null && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);

        private static string ConfigOf(string path) => Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path)), "config.json");

        private static bool IsDrafter(JsonElement config)
            => config.ValueKind == JsonValueKind.Object && config.TryGetProperty("architectures", out JsonElement names) && names.ValueKind == JsonValueKind.Array
               && names.EnumerateArray().Any(n => n.ValueKind == JsonValueKind.String && n.GetString() is "DFlashDraftModel" or "DFlash2DraftModel");

        internal static GgufFile Open(string path)
        {
            string name = Path.GetFileName(path), file = ConfigOf(path);
            if (!File.Exists(file))
                throw new NotSupportedException($"'{name}' is a safetensors drafter without its config.json: keep the two files in one directory.");
            try
            {
                using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(file));
                if (!IsDrafter(config.RootElement))
                    throw new NotSupportedException($"the config.json beside '{name}' describes no DFlash drafter.");
                Dictionary<string, object> metadata = ReadConfiguration(config.RootElement, name);
                using var weights = new SafetensorsFile(path);
                return GgufFile.OpenMappedView(metadata, Tensors(weights, metadata, name));
            }
            catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or OverflowException
                or IndexOutOfRangeException or EndOfStreamException)
            {
                throw new InvalidDataException($"'{name}' or its config.json is not a valid drafter: {e.Message}", e);
            }
        }

        private static Dictionary<string, object> ReadConfiguration(JsonElement config, string name)
        {
            static bool Set(JsonElement e, string key, out JsonElement value) => e.TryGetProperty(key, out value) && value.ValueKind != JsonValueKind.Null;
            static NotSupportedException Refused(string name, string what) => new($"DFlash drafter '{name}': its config.json asks for {what}, which TensorSharp does not run.");
            int Count(JsonElement e, string key) => e.GetProperty(key).GetInt32() is var n and > 0 ? n : throw new InvalidDataException($"'{name}': {key} is not positive in its config.json.");

            JsonElement draft = config.GetProperty("dflash_config");
            foreach (JsonProperty key in draft.EnumerateObject())
                if (Array.IndexOf(DraftKeys, key.Name) < 0) throw Refused(name, $"dflash_config.{key.Name}");
            string tap = Set(draft, "tap_mode", out JsonElement mode) ? mode.GetString() : null;
            if (tap != "readout")
                throw new NotSupportedException($"DFlash drafter '{name}' reads its target's features as {(tap == null ? "its config.json does not say" : $"'{tap}'")}; a " +
                    "safetensors drafter is read when it takes the mixers' readouts (dflash_config.tap_mode = readout). Others load as the GGUF that llama.cpp's converter writes.");
            if (Set(draft, "arch", out JsonElement arch) && arch.GetString() != "A") throw Refused(name, $"dflash_config.arch = {arch}");
            if (Set(config, "no_rope_layers", out JsonElement unrotated) && unrotated.GetArrayLength() > 0) throw Refused(name, "layers without a rotary (no_rope_layers)");
            if (Set(config, "attention_bias", out JsonElement bias) && bias.GetBoolean()) throw Refused(name, "attention biases");
            if (Set(config, "hidden_act", out JsonElement act) && act.GetString() != "silu") throw Refused(name, $"the activation '{act}'");
            float ropeBase = 10000f;
            if (Set(config, "rope_theta", out JsonElement theta)) ropeBase = theta.GetSingle();
            if (Set(config, "rope_parameters", out JsonElement rope))
            {
                if (Set(rope, "rope_type", out JsonElement type) && type.GetString() != "default") throw Refused(name, $"the rotary '{type}'");
                if (Set(rope, "rope_theta", out theta)) ropeBase = theta.GetSingle();
            }

            int layers = Count(config, "num_hidden_layers");
            var m = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                ["general.architecture"] = DFlashConfig.ArchName,
                ["tokenizer.ggml.mask_token_id"] = draft.GetProperty("mask_token_id").GetInt32(),
            };
            void Add(string key, object value) => m.Add(Prefix + key, value);
            Add("block_count", layers);
            Add("embedding_length", Count(config, "hidden_size"));
            Add("feed_forward_length", Count(config, "intermediate_size"));
            Add("vocab_size", Count(config, "vocab_size"));
            Add("context_length", Count(config, "max_position_embeddings"));
            Add("attention.head_count", Count(config, "num_attention_heads"));
            Add("attention.head_count_kv", Count(config, "num_key_value_heads"));
            Add("attention.key_length", Count(config, "head_dim"));
            Add("attention.value_length", Count(config, "head_dim"));
            Add("attention.layer_norm_rms_epsilon", config.GetProperty("rms_norm_eps").GetSingle());
            Add("rope.freq_base", ropeBase);
            if (Set(config, "is_causal", out JsonElement causal)) Add("attention.causal", causal.GetBoolean());
            if (Set(config, "use_sliding_window", out JsonElement slides) && slides.GetBoolean())
            {
                string[] kinds = config.GetProperty("layer_types").EnumerateArray().Select(t => t.GetString()).ToArray();
                if (kinds.Length != layers || kinds.Any(k => k is not ("sliding_attention" or "full_attention"))) throw Refused(name, "layer_types it does not give for every layer");
                Add("attention.sliding_window", Count(config, "sliding_window"));
                Add("attention.sliding_window_pattern", Array.ConvertAll(kinds, k => k == "sliding_attention"));
            }
            Add("block_size", Count(draft, "block_size"));
            Add("target_layers", draft.GetProperty("target_layer_ids").EnumerateArray().Select(id => id.GetInt32()).ToArray());
            Add("target_layer_count", Count(config, "num_target_layers"));
            Add("target_feature_tap", DFlashConfig.MixerInputTap);
            foreach (string key in new[] { "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k" })
                if (Set(draft, key, out _)) Add(key, Count(draft, key));
            return m;
        }

        /// <summary>Whether the loader holds a tensor of such a file in 8 bits (Q8_0) in place of its own BF16; the rest are widened to F32.</summary>
        internal static bool HeldInEightBits(GgufTensorInfo t) => t.Type == GgmlTensorType.BF16 && t.Shape.Length == 2 && t.Shape[0] % 32 == 0;

        /// <summary>The bytes that the drafter's weights take once loaded.</summary>
        internal static long HeldBytes(string path)
        {
            using GgufFile draft = Open(path);
            return draft.Tensors.Values.Sum(t => HeldInEightBits(t) ? WeightRequant.Q8_0Bytes((long)t.Shape[1], (long)t.Shape[0]) : t.NumElements * sizeof(float));
        }

        private static List<(string, GgufTensorInfo)> Tensors(SafetensorsFile weights, Dictionary<string, object> metadata, string name)
        {
            long Of(string key) => metadata.TryGetValue(Prefix + key, out object value) ? (int)value : 0;
            long hidden = Of("embedding_length"), head = Of("attention.key_length"), queries = head * Of("attention.head_count"), keys = head * Of("attention.head_count_kv");
            long taps = ((int[])metadata[Prefix + "target_layers"]).Length, wide = Of("feed_forward_length"), kernel = Of("conv_kernel_size");
            long rank = Of("selector_rank"), vocab = Of("vocab_size"), groups = hidden / Math.Max(1, Of("conv_group_size"));
            // What the graphs read of each tensor, by the configuration: one of another shape gave them other rows, or bytes past it.
            long[] Expected(string gguf) => gguf switch
            {
                "fc.weight" => [hidden, taps * hidden],
                "selector_hidden.weight" => [rank, hidden],
                "selector_predecessor.weight" or "selector_successor.weight" => [vocab, rank],
                "enc.output_norm.weight" or "output_norm.weight" or "attn_norm.weight" or "ffn_norm.weight" => [hidden],
                "attn_q_norm.weight" or "attn_k_norm.weight" => [head],
                "attn_q.weight" => [queries, hidden],
                "attn_k.weight" or "attn_v.weight" => [keys, hidden],
                "attn_output.weight" => [hidden, queries],
                "ffn_gate.weight" or "ffn_up.weight" => [wide, hidden],
                "ffn_down.weight" => [hidden, wide],
                "attn_conv_base" or "ffn_conv_base" => [2, kernel, hidden],
                "attn_conv_proj.weight" or "ffn_conv_proj.weight" => [2 * kernel * groups, hidden],
                _ => throw new InvalidOperationException($"no shape for {gguf}"),
            };

            int layers = (int)Of("block_count");
            if (layers > weights.Tensors.Count)
                throw new InvalidDataException($"DFlash drafter '{name}': its config.json gives {layers} layers, and the file has {weights.Tensors.Count} tensors.");
            var names = GlobalNames.ToDictionary(n => n.Published, n => n.Gguf, StringComparer.Ordinal);
            for (int l = 0; l < layers; l++)
                foreach ((string published, string gguf) in LayerNames) names.Add($"layers.{l}.{published}", $"blk.{l}.{gguf}");
            var views = new List<(string, GgufTensorInfo)>();
            foreach (SafetensorTensorInfo t in weights.Tensors.Values)
            {
                if (!names.TryGetValue(t.Name, out string gguf))
                    throw new NotSupportedException($"DFlash drafter '{name}' carries tensors TensorSharp's drafter does not implement: {t.Name}.");
                long[] shape = Expected(gguf.StartsWith("blk.", StringComparison.Ordinal) ? gguf[(gguf.IndexOf('.', 4) + 1)..] : gguf);
                if (!t.Shape.AsSpan().SequenceEqual(shape))
                    throw new InvalidDataException($"DFlash drafter '{name}': '{t.Name}' is [{string.Join(", ", t.Shape)}], where its config.json gives [{string.Join(", ", shape)}].");
                views.Add((weights.Path, new GgufTensorInfo
                {
                    Name = gguf,
                    Type = t.Dtype switch
                    {
                        SafetensorDtype.BF16 => GgmlTensorType.BF16, SafetensorDtype.F16 => GgmlTensorType.F16, SafetensorDtype.F32 => GgmlTensorType.F32,
                        _ => throw new NotSupportedException($"DFlash drafter '{name}': '{t.Name}' is {t.Dtype}, not a float tensor."),
                    },
                    Shape = t.Shape.Reverse().Select(n => (ulong)n).ToArray(),
                    Offset = (ulong)(weights.DataOffset + t.Begin),
                }));
            }
            return views;
        }
    }
}
