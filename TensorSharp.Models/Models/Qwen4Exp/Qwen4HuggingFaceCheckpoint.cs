// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TensorSharp.Runtime;

namespace TensorSharp.Models;

/// <summary>Maps a local Qwen4 Hugging Face snapshot onto the shared decoder's tensor layout.</summary>
internal sealed partial class Qwen4HuggingFaceCheckpoint
{
    private const string Architecture = "qwen4exp";
    private const string HfTrunk = "model.language_model.";
    internal const string PleShardPrefix = "hf_ple_shard.";
    internal const string PleScaleKey = Architecture + ".hf_ple_scale";

    private readonly SafetensorsModel _weights;
    private readonly Dictionary<string, object> _metadata = new(StringComparer.Ordinal)
    {
        ["general.architecture"] = Architecture,
    };
    private readonly List<(string Path, GgufTensorInfo Tensor)> _views = new();
    private readonly List<(GgufTensorInfo Tensor, Action<Stream> Write)> _derived = new();
    private long _derivedBytes;
    private int _keyHeads, _valueHeads, _keyHeadDim, _valueHeadDim, _indexDim, _indexHeads;
    private int _hidden, _experts, _expertWidth;
    private bool _modelOpt;

    private Qwen4HuggingFaceCheckpoint(SafetensorsModel weights) => _weights = weights;

    internal static bool TryResolve(string path, out string directory, out string source)
    {
        directory = null;
        source = null;
        if (Directory.Exists(path))
        {
            directory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
            source = directory;
            if (!File.Exists(Path.Combine(directory, "config.json")))
                throw new InvalidDataException($"Hugging Face model directory '{directory}' is missing config.json.");
        }
        else if (path != null && (path.EndsWith(".safetensors.index.json", StringComparison.OrdinalIgnoreCase)
                            || path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)))
        {
            directory = Path.GetDirectoryName(Path.GetFullPath(path));
            if (!File.Exists(Path.Combine(directory, "config.json"))) return false;
            source = Path.GetFullPath(path);
        }
        else return false;

        using var config = ReadJson(Path.Combine(directory, "config.json"));
        if (Text(config.RootElement, "model_type") is "qwen4_moe" or "qwen4_exp") return true;
        if (!Directory.Exists(path) && !source.EndsWith(".index.json", StringComparison.OrdinalIgnoreCase)) return false;
        throw new NotSupportedException($"Unsupported Hugging Face model_type '{Text(config.RootElement, "model_type")}'. " +
            "TensorSharp's Hugging Face decoder loader supports Qwen4 MoE.");
    }

    internal static void ValidateFiles(string directory, string source)
    {
        using var weights = OpenWeights(directory, source);
    }

    private static SafetensorsModel OpenWeights(string directory, string source)
    {
        try
        {
            string index = Path.Combine(directory, "model.safetensors.index.json");
            if (source.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) && File.Exists(index))
            {
                // Model paths may name one of the indexed shards. Resolve it via its weight map.
                using var indexJson = ReadJson(index);
                string shardName = Path.GetFileName(source);
                if (indexJson.RootElement.GetProperty("weight_map").EnumerateObject()
                    .Any(entry => entry.Value.ValueEquals(shardName)))
                    source = index;
            }
            return SafetensorsModel.Open(source);
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException
            or FormatException or OverflowException)
        {
            throw new InvalidDataException($"Invalid Qwen4 safetensors index or shard in '{source}': {e.Message}", e);
        }
    }

    internal static GgufFile Open(string directory, string source)
    {
        try
        {
            using var weights = OpenWeights(directory, source);
            using var config = ReadJson(Path.Combine(directory, "config.json"));
            var checkpoint = new Qwen4HuggingFaceCheckpoint(weights);
            checkpoint.ReadConfiguration(config.RootElement);
            checkpoint.ReadTokenizer(directory);
            string cache = checkpoint.WriteDerivedWeights(directory);
            var views = checkpoint._views.Concat(checkpoint._derived.Select(x => (cache, x.Tensor)));
            return GgufFile.OpenMappedView(checkpoint._metadata, views);
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException
            or FormatException or OverflowException)
        {
            throw new InvalidDataException($"Invalid Qwen4 Hugging Face checkpoint '{source}': {e.Message}", e);
        }
    }

    private void ReadConfiguration(JsonElement root)
    {
        JsonElement text = root.TryGetProperty("text_config", out var nested) ? nested : root;
        if (root.TryGetProperty("quantization_config", out var quant) && quant.ValueKind != JsonValueKind.Null)
        {
            _modelOpt = Text(quant, "quant_method") == "modelopt";
            if (!_modelOpt || Text(quant, "quant_algo") is not ("MIXED_PRECISION" or "NVFP4"))
                throw new NotSupportedException("The Qwen4 Hugging Face loader supports BF16 and ModelOpt NVFP4 weights.");
        }

        int layers = Integer(text, "num_hidden_layers");
        _hidden = Integer(text, "hidden_size");
        _experts = Integer(text, "num_experts");
        _expertWidth = Integer(text, "moe_intermediate_size");
        int attentionDim = Integer(text, "head_dim");
        _keyHeads = Integer(text, "linear_num_key_heads");
        _valueHeads = Integer(text, "linear_num_value_heads");
        _keyHeadDim = Integer(text, "linear_key_head_dim");
        _valueHeadDim = Integer(text, "linear_value_head_dim");
        _indexHeads = Integer(text, "indexer_n_heads");
        _indexDim = Integer(text, "indexer_head_dim");
        if (_valueHeads % _keyHeads != 0 || _keyHeadDim != _valueHeadDim)
            throw new NotSupportedException("Unsupported Qwen4 Gated DeltaNet geometry.");

        JsonElement rope = text.GetProperty("rope_parameters");
        if (Text(rope, "rope_type") is { } ropeType && ropeType != "default")
            throw new NotSupportedException($"Unsupported Qwen4 RoPE type '{ropeType}'.");
        string[] layerTypes = text.GetProperty("layer_types").EnumerateArray().Select(x => x.GetString()).ToArray();
        if (layerTypes.Length != layers || layerTypes.Any(x => x is not ("linear_attention" or "full_attention")))
            throw new InvalidDataException("Qwen4 layer_types must describe every trunk layer.");
        int draftLayers = text.TryGetProperty("mtp_num_hidden_layers", out var draftCount) ? draftCount.GetInt32() : 0;
        if (draftLayers is < 0 or > 1)
            throw new NotSupportedException("The Qwen4 decoder supports at most one MTP layer.");

        AddMeta("block_count", checked(layers + draftLayers));
        AddMeta("nextn_predict_layers", draftLayers);
        AddMeta("embedding_length", _hidden);
        AddMeta("vocab_size", Integer(text, "vocab_size"));
        AddMeta("context_length", Integer(text, "max_position_embeddings"));
        AddMeta("attention.head_count", Integer(text, "num_attention_heads"));
        AddMeta("attention.head_count_kv", Integer(text, "num_key_value_heads"));
        AddMeta("attention.key_length", attentionDim);
        AddMeta("attention.value_length", attentionDim);
        AddMeta("attention.layer_norm_rms_epsilon", Float(text, "rms_norm_eps"));
        AddMeta("expert_count", _experts);
        AddMeta("expert_used_count", Integer(text, "num_experts_per_tok"));
        AddMeta("expert_feed_forward_length", _expertWidth);
        AddMeta("expert_shared_feed_forward_length", Integer(text, "shared_expert_intermediate_size"));
        AddMeta("ssm.conv_kernel", Integer(text, "linear_conv_kernel_dim"));
        AddMeta("ssm.state_size", _keyHeadDim);
        AddMeta("ssm.group_count", _keyHeads);
        AddMeta("ssm.time_step_rank", _valueHeads);
        AddMeta("ssm.inner_size", checked(_valueHeadDim * _valueHeads));
        AddMeta("full_attention_interval", Integer(text, "full_attention_interval"));
        AddMeta("layer_types", layerTypes);
        AddMeta("rope.freq_base", Float(rope, "rope_theta"));
        AddMeta("rope.dimension_count", checked((int)(attentionDim * Float(rope, "partial_rotary_factor"))));
        int[] ropeSections = IntegerArray(rope, "mrope_section");
        if (ropeSections.Length != 3 || ropeSections.Any(x => x < 0))
            throw new InvalidDataException("Qwen4 requires three M-RoPE sections.");
        AddMeta("rope.dimension_sections", new[] { ropeSections[0], ropeSections[1], ropeSections[2], 0 });
        AddMeta("hyper_connection.count", Integer(text, "hc_count"));
        AddMeta("hyper_connection.low_rank", Integer(text, "hc_lowrank"));
        AddMeta("attention.indexer.head_count", _indexHeads);
        AddMeta("attention.indexer.key_length", _indexDim);
        AddMeta("attention.indexer.top_k", Integer(text, "indexer_budget"));
        int ratio = Integer(text, "indexer_compress_ratio");
        AddMeta("attention.compress_ratios", layerTypes.Select(x => x == "linear_attention" ? 0 : ratio)
            .Concat(Enumerable.Repeat(ratio, draftLayers)).ToArray());

        int[] pleLayers = IntegerArray(text, "ple_layer_ids");
        if (pleLayers.Length > 1)
            throw new NotSupportedException("The Qwen4 decoder supports one PLE table.");
        if (pleLayers.Length == 1)
        {
            int layer = pleLayers[0] - 1;
            if ((uint)layer >= (uint)layers || layerTypes[layer] != "linear_attention")
                throw new InvalidDataException("Qwen4 PLE must name a Gated DeltaNet layer.");
            ReadPle(root, text, layer);
        }

        AddOriginal("token_embd.weight", HfTrunk + "embed_tokens.weight");
        AddOriginal("output.weight", _weights.HasTensor("lm_head.weight") ? "lm_head.weight"
            : root.TryGetProperty("tie_word_embeddings", out var tie) && tie.ValueKind == JsonValueKind.True
                ? HfTrunk + "embed_tokens.weight"
                : throw new InvalidDataException("The Qwen4 checkpoint is missing lm_head.weight."));
        PlanMixer("output_hc_", HfTrunk + "hyper_connection_mixer.", block: false);
        for (int layer = 0; layer < layers; layer++)
            PlanLayer($"blk.{layer}.", $"{HfTrunk}layers.{layer}.", layerTypes[layer] == "linear_attention");
        if (draftLayers == 1)
        {
            string output = $"blk.{layers}.";
            PlanLayer(output, "mtp.layers.0.", recurrent: false);
            AddNorm(output + "nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight");
            AddNorm(output + "nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight");
            PlanMixer(output + "nextn.hc_head_", "mtp.hyper_connection_mixer.", block: false);
            AddDraftProjection(output + "nextn.eh_proj.weight");
        }
    }

    private void ReadPle(JsonElement root, JsonElement text, int layer)
    {
        string input = $"{HfTrunk}layers.{layer}.ple.";
        string output = $"blk.{layer}.ple_";
        string embedding = input + "ple_embedding.";
        AddMeta("ple.layers", new[] { layer });
        AddMeta("ple.ngram_size", Integer(text, "ngram_size"));
        AddMeta("ple.heads_per_ngram", Integer(text, "heads_per_ngram"));
        AddMeta("ple.conv_kernel", Integer(text, "ple_conv_kernel_size"));
        var eos = text.GetProperty("eos_token_id");
        AddMeta("ple.eos_token_id", eos.ValueKind == JsonValueKind.Array ? eos.EnumerateArray().Last().GetInt32() : eos.GetInt32());
        if (root.TryGetProperty("image_token_id", out var image)) AddMeta("ple.image_token_id", image.GetInt32());
        AddMeta("ple.layer_multipliers", ReadUInt64(embedding + "layer_multipliers"));
        AddMeta("ple.head_offsets", ReadUInt64(embedding + "ngram_heads_offsets"));
        AddMeta("ple.head_vocab_sizes", ReadUInt64(embedding + "ngram_heads_vocab_sizes"));
        int shards = Integer(text, "split_ngram_parts");
        var first = Get(embedding + "ngram_embedding.shard_0.weight").Info;
        if (first.Shape.Length != 2)
            throw new InvalidDataException("Qwen4 PLE shards must be matrices.");
        AddMeta("embedding_length_per_layer_input", checked((int)first.Shape[1]));
        GgmlTensorType type = first.Dtype == SafetensorDtype.F8_E4M3 ? GgmlTensorType.I8 : GetFloatType(first);
        _metadata.Add(PleScaleKey, first.Dtype == SafetensorDtype.F8_E4M3
            ? ReadScale(embedding + "ngram_embedding.weight_scale") : 1f);
        for (int shard = 0; shard < shards; shard++)
        {
            var tensor = Get(embedding + $"ngram_embedding.shard_{shard}.weight");
            if (tensor.Info.Dtype != first.Dtype || tensor.Info.Shape.Length != 2
                || tensor.Info.Shape[1] != first.Shape[1] || tensor.Info.Shape[0] <= 0)
                throw new InvalidDataException($"Inconsistent Qwen4 PLE shard {shard}.");
            AddMapped(PleShardPrefix + shard, tensor, type, Shape(tensor.Info));
        }
        AddOriginal(output + "key.weight", input + "key_proj.weight");
        AddOriginal(output + "value.weight", input + "value_proj.weight");
        foreach (string kind in new[] { "key", "query", "conv" })
            AddNorm(output + $"norm_{kind}.weight", input + $"norm_{kind}.weight");
        var conv = Get(input + "conv1d.weight");
        AddMapped(output + "conv1d.weight", conv, GetFloatType(conv.Info), SqueezeConv(conv.Info));
    }

    private void ReadTokenizer(string directory)
    {
        string vocabPath = Path.Combine(directory, "tokenizer.json");
        string tokenizerDirectory = File.Exists(vocabPath) ? directory : Path.Combine(directory, "tokenizer-compat");
        using var tokenizer = ReadJson(Path.Combine(tokenizerDirectory, "tokenizer.json"));
        using var config = ReadJson(Path.Combine(tokenizerDirectory, "tokenizer_config.json"));
        var model = tokenizer.RootElement.GetProperty("model");
        if (Text(model, "type") != "BPE" || !model.TryGetProperty("ignore_merges", out var ignore)
            || ignore.ValueKind != JsonValueKind.True)
            throw new NotSupportedException("The Qwen4 checkpoint requires the Qwen4 tiktoken-compatible tokenizer.");
        int vocabSize = (int)_metadata[Architecture + ".vocab_size"];
        var vocab = new string[vocabSize];
        var types = new int[vocabSize];
        foreach (var token in model.GetProperty("vocab").EnumerateObject())
            SetToken(token.Value.GetInt32(), token.Name, 1);
        foreach (var token in tokenizer.RootElement.GetProperty("added_tokens").EnumerateArray())
        {
            int type = token.GetProperty("special").GetBoolean() ? 3 : 4;
            SetToken(token.GetProperty("id").GetInt32(), token.GetProperty("content").GetString(), type);
        }
        for (int i = 0; i < vocab.Length; i++)
            if (vocab[i] == null)
            {
                vocab[i] = $"[PAD{i}]";
                types[i] = 5;
            }

        var merges = model.GetProperty("merges").EnumerateArray().Select(merge => merge.ValueKind == JsonValueKind.String
            ? merge.GetString() : string.Join(" ", merge.EnumerateArray().Select(x => x.GetString()))).ToArray();
        _metadata["tokenizer.ggml.model"] = "gpt2";
        _metadata["tokenizer.ggml.pre"] = "qwen4";
        _metadata["tokenizer.ggml.tokens"] = vocab;
        _metadata["tokenizer.ggml.token_type"] = types;
        _metadata["tokenizer.ggml.merges"] = merges;
        _metadata["tokenizer.ggml.add_bos_token"] = false;
        _metadata["tokenizer.ggml.bos_token_id"] = uint.MaxValue;
        _metadata["tokenizer.ggml.eos_token_id"] = TokenId("eos_token", required: true);
        _metadata["tokenizer.ggml.padding_token_id"] = TokenId("pad_token", required: false);
        string chat = Path.Combine(tokenizerDirectory, "chat_template.jinja");
        _metadata["tokenizer.chat_template"] = File.Exists(chat) ? File.ReadAllText(chat)
            : Text(config.RootElement, "chat_template")
                ?? throw new InvalidDataException("The Qwen4 tokenizer is missing its chat template.");

        void SetToken(int id, string token, int type)
        {
            if ((uint)id >= (uint)vocab.Length || string.IsNullOrEmpty(token)
                || (vocab[id] != null && !string.Equals(vocab[id], token, StringComparison.Ordinal)))
                throw new InvalidDataException($"Invalid Qwen4 vocabulary entry at token ID {id}.");
            vocab[id] = token;
            types[id] = type;
        }

        uint TokenId(string flag, bool required)
        {
            string token = Text(config.RootElement, flag);
            int id = token == null ? -1 : Array.IndexOf(vocab, token);
            if (required && id < 0)
                throw new InvalidDataException($"Qwen4 tokenizer_config.json names an unknown {flag}.");
            return unchecked((uint)id);
        }
    }

    private void AddMeta(string key, object value) => _metadata.Add(Architecture + "." + key, value);

    private static JsonDocument ReadJson(string path)
    {
        try { return JsonDocument.Parse(File.ReadAllBytes(path)); }
        catch (JsonException error)
        {
            throw new InvalidDataException($"Invalid Hugging Face JSON in '{path}': {error.Message}", error);
        }
    }

    private static string Text(JsonElement config, string field) =>
        config.TryGetProperty(field, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static int Integer(JsonElement config, string field)
    {
        int value = config.GetProperty(field).GetInt32();
        if (value <= 0) throw new InvalidDataException($"Qwen4 config field {field} must be positive.");
        return value;
    }

    private static float Float(JsonElement config, string field)
    {
        float value = config.GetProperty(field).GetSingle();
        if (!float.IsFinite(value) || value <= 0f)
            throw new InvalidDataException($"Qwen4 config field {field} must be finite and positive.");
        return value;
    }

    private static int[] IntegerArray(JsonElement config, string field) => config.TryGetProperty(field, out var value)
        && value.ValueKind == JsonValueKind.Array ? value.EnumerateArray().Select(x => x.GetInt32()).ToArray() : Array.Empty<int>();

    private ulong[] ReadUInt64(string name)
    {
        var (file, info) = Get(name);
        if (info.Dtype != SafetensorDtype.I64 || info.Shape.Length != 1)
            throw new InvalidDataException($"Qwen4 tensor {name} must be an int64 vector.");
        var bytes = file.ReadRawBytes(name);
        var values = new ulong[info.Shape[0]];
        for (int i = 0; i < values.Length; i++)
            values[i] = BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(i * sizeof(ulong), sizeof(ulong)));
        return values;
    }

    private float ReadScale(string name)
    {
        var (file, info) = Get(name);
        if (info.NumElements != 1 || info.Dtype != SafetensorDtype.F32)
            throw new InvalidDataException($"Qwen4 tensor {name} must be an F32 scalar.");
        float scalar = file.ReadFloat32(name)[0];
        if (!float.IsFinite(scalar) || scalar < 0f)
            throw new InvalidDataException($"Qwen4 tensor {name} must be finite and non-negative.");
        return scalar;
    }
}
