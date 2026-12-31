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
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Speculative;
using Xunit;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

/// <summary>
/// The block drafters of Mistral 5 (DFlash2, causal in the block): the taps they were trained on, in their trainer's numbering, and the
/// safetensors file with its config.json that they are published as.
/// </summary>
public sealed class NemoChonkDFlashTests : IDisposable
{
    private const int Vocab = 128, Hidden = 64;
    /// <summary>The fixture's mixers and feed-forwards, each counted as a layer (<see cref="NemoChonkSyntheticModelBuilder"/>'s layout).</summary>
    private const int TrainerLayers = 14;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-nemochonk-dflash-" + Guid.NewGuid().ToString("N"));
    private readonly Xunit.Abstractions.ITestOutputHelper _output;

    public NemoChonkDFlashTests(Xunit.Abstractions.ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    private string Target(BackendType backend = BackendType.Cpu)
        => new NemoChonkSyntheticModelBuilder { Vocab = Vocab, EveryPick = backend is BackendType.GgmlVulkan or BackendType.GgmlCuda }.Write(Path.Combine(_dir, "target.gguf"));

    /// <summary>A two-layer drafter over the mixers of blocks 2 and 4 (the trainer's layers 3 and 7) and the output matrix's row (14).</summary>
    private string Draft(string name = "draft", int[] taps = null, uint trainerLayers = TrainerLayers, string tap = "attn_input", Action<List<Kv>, List<SyntheticGguf.Tensor>> edit = null)
        => WriteDraft(Path.Combine(_dir, name + ".gguf"), Vocab, blockSize: 5, slidingWindow: 16, taps, trainerLayers, tap, edit);

    internal static string WriteDraft(string path, int vocab, int blockSize, int slidingWindow, int[] taps = null, uint trainerLayers = TrainerLayers, string tap = "attn_input",
        Action<List<Kv>, List<SyntheticGguf.Tensor>> edit = null)
        => Qwen4ExpSyntheticModelBuilder.WriteDFlash(path, blockSize: blockSize, hidden: Hidden, layers: 2, slidingWindow: slidingWindow, dflash2: true,
            causal: true, targetLayers: taps ?? new[] { 3, 7, TrainerLayers }, vocab: vocab, edit: (kv, tensors) =>
            {
                kv.RemoveAll(k => k.Key is "dflash.logit_scale" or "dflash.final_logit_softcapping");
                if (trainerLayers > 0) kv.Add(new U32 { Key = "dflash.target_layer_count", V = trainerLayers });
                if (tap != null) kv.Add(new Str { Key = "dflash.target_feature_tap", V = tap });
                edit?.Invoke(kv, tensors);
            });

    private static BackendType Backend(string executor) => executor == "managed" ? BackendType.Cpu : executor == "ggml" ? TestGates.PinnedGgmlBackend : BackendType.Mlx;

    private static NemoChonkRuntimeModel Create(string path, BackendType backend, string draft)
        => new(path, backend, draftModelPath: draft) { GraphLoweringEnabled = true };

    [Fact]
    public void ALoadRunsTheWindowsOfItsRequests()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        string target = Target(backend), draft = Draft();
        SpeculativeVerifyWarmupTests.AssertWarmsTheWindows(() => Create(target, backend, draft), classes: backend == BackendType.GgmlCuda);
    }

    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TheDrafterReadsTheReadoutsItWasTrainedOn(string executor) => ReadsTheReadouts(Backend(executor));

    [MlxFact]
    public void TheDrafterReadsTheReadoutsItWasTrainedOnOnMlx() => ReadsTheReadouts(BackendType.Mlx);

    private void ReadsTheReadouts(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string target = Target();
        var reference = NemoChonkReference.Load(target);
        int[] prompt = reference.DecisiveTokens(17);
        var state = new NemoChonkReference.State();
        using NemoChonkRuntimeModel model = Create(target, backend, Draft());
        Assert.Equal(new[] { 2, 4, 8 }, model.DFlashSettings.TargetLayerIds);
        Assert.True(model.DFlashSettings.CausalBlock);
        var speculative = (ISpeculativeModel)model;
        Assert.Null(speculative.SpeculationRefusal);
        Assert.Equal(3 * Hidden, speculative.SpecFeatureSize);
        var features = new float[prompt.Length * 3 * Hidden];
        speculative.SpecForward(prompt, features, new float[Vocab], allLogitsRows: false);
        double worst = 0;
        for (int t = 0; t < prompt.Length; t++)
        {
            reference.Step(state, prompt[t]);
            for (int tap = 0; tap < 3; tap++)
            {
                double[] expected = reference.Readouts[model.DFlashSettings.TargetLayerIds[tap]];
                double off = 0, size = 0;
                for (int i = 0; i < Hidden; i++)
                {
                    double d = features[(t * 3 + tap) * Hidden + i] - expected[i];
                    (off, size) = (off + d * d, size + expected[i] * expected[i]);
                }
                worst = Math.Max(worst, Math.Sqrt(off / size));
            }
        }
        _output.WriteLine($"{backend}: worst readout relL2 {worst:E1}");
        Assert.True(worst <= (backend == BackendType.Cpu ? 2e-5 : backend == BackendType.GgmlCpu ? 1e-4 : 2e-2), $"relL2 {worst:E2}");
    }

    /// <summary>Greedy speculation with the drafter, as a GGUF and as its trainer's files, emits plain greedy decoding's tokens; the blocks run as
    /// graphs.</summary>
    [Theory]
    [InlineData("managed", false)]
    [InlineData("managed", true)]
    [InlineData("ggml", false)]
    [InlineData("ggml", true)]
    public void SpeculationMatchesPlainGreedy(string executor, bool safetensors) => Speculates(Backend(executor), safetensors);

    [MlxFact]
    public void SpeculationMatchesPlainGreedyOnMlx() => Speculates(BackendType.Mlx, safetensors: true);

    private void Speculates(BackendType backend, bool safetensors)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string target = Target(backend), draft = safetensors ? Published(Draft(), SafetensorDtype.BF16) : Draft();
        NemoChonkRuntimeModel created = null;
        SpeculativeRuntimeChecks.AssertBlockDraftMatchesPlainGreedy(() => created = Create(target, backend, draft), $"nemochonk dflash2 {backend}",
            tieTolerance: backend is BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlMetal ? 0 : 2e-2);
        Assert.Null(created.GraphBlockDraftDeclineReason);
        Assert.True(created.GraphBlockDrafts > 0, "no block ran as a graph");
    }

    /// <summary>The engine drafts blocks for one request and for several at once, whose prompts' plain steps feed the drafter.</summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public async Task EngineSpeculationMatchesPlain(string executor)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        BackendType backend = Backend(executor);
        string target = Target(backend), draft = Published(Draft(), SafetensorDtype.BF16);
        await SpeculativeRuntimeChecks.AssertEngineSpeculationMatchesPlain(() => Create(target, backend, draft),
            new SpeculationOptions { Enabled = true, SpeculatorName = SpeculatorRegistry.Block, MaxDraftTokens = 4, MinDraftProb = 0 }, $"nemochonk dflash2 {backend}",
            nearTie: backend is BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlMetal ? 0 : 2e-2, log: _output.WriteLine);
    }

    /// <summary>The published files read as the GGUF of the same drafter: the same configuration, and every tensor's name, shape and bytes.</summary>
    [Fact]
    public void ThePublishedFilesReadAsTheGgufOfTheSameDrafter()
    {
        string gguf = Draft(), published = Published(gguf, SafetensorDtype.F32);
        Assert.Equal(published, DFlashDraftFiles.Resolve(published));
        Assert.True(SpeculativeDraftHeadLoader.IsDFlashDrafter(published));
        using GgufFile expected = new(gguf), actual = DFlashDraftFiles.Open(published);
        Assert.Equal(expected.Tensors.Keys.Order(), actual.Tensors.Keys.Order());
        foreach ((string name, GgufTensorInfo tensor) in expected.Tensors)
        {
            Assert.Equal(tensor.Shape, actual.Tensors[name].Shape);
            Assert.Equal(expected.ReadTensorData(tensor), actual.ReadTensorData(actual.Tensors[name]));
        }
        foreach ((string key, object value) in expected.Metadata)
            if (key != "general.architecture") Assert.Equal(Text(value), Text(actual.Metadata[key]));

        static string Text(object value) => value is Array values ? string.Join(",", values.Cast<object>().Select(Text))
            : value is string or bool ? value.ToString() : Convert.ToSingle(value).ToString("R");
    }

    /// <summary>What a published configuration asks for and this drafter does not run is refused by name.</summary>
    [Theory]
    [InlineData("dflash_config.tap_mode", "\"block_readout\"", "'block_readout'")]
    [InlineData("dflash_config.tap_mode", null, "does not say")]
    [InlineData("dflash_config.arch", "\"B\"", "dflash_config.arch")]
    [InlineData("dflash_config.confidence_head", "true", "dflash_config.confidence_head")]
    [InlineData("no_rope_layers", "[1]", "no_rope_layers")]
    [InlineData("attention_bias", "true", "attention biases")]
    [InlineData("hidden_act", "\"gelu\"", "gelu")]
    [InlineData("rope_parameters", "{\"rope_type\":\"yarn\"}", "yarn")]
    [InlineData("layer_types", "[\"sliding_attention\"]", "layer_types")]
    [InlineData("architectures", "[\"Qwen3ForCausalLM\"]", "no DFlash drafter")]
    public void ConfigurationsItDoesNotRunAreRefused(string key, string? value, string names)
    {
        string published = Published(Draft(), SafetensorDtype.BF16, config =>
        {
            string[] path = key.Split('.');
            JsonObject at = path.Length > 1 ? (JsonObject)config[path[0]] : config;
            if (value == null) at.Remove(path[^1]);
            else at[path[^1]] = JsonNode.Parse(value);
        });
        var refused = Assert.Throws<NotSupportedException>(() => DFlashDraftFiles.Open(published));
        Assert.Contains(names, refused.Message);
    }

    [Fact]
    public void FilesThatAreNotWholeAreRefused()
    {
        string published = Published(Draft(), SafetensorDtype.BF16);
        string config = Path.Combine(Path.GetDirectoryName(published), "config.json"), text = File.ReadAllText(config);
        File.Delete(config);
        Assert.Contains("config.json", Assert.Throws<NotSupportedException>(() => DFlashDraftFiles.Open(published)).Message);
        Assert.Null(DFlashDraftFiles.Resolve(published));
        File.WriteAllText(config, "{");
        Assert.Throws<InvalidDataException>(() => DFlashDraftFiles.Open(published));
        File.WriteAllText(config, text.Replace("\"num_hidden_layers\":2", "\"num_hidden_layers\":1"));
        Assert.Throws<NotSupportedException>(() => DFlashDraftFiles.Open(published));   // the second layer's tensors belong to nothing
    }

    /// <summary>A configuration that gives a tensor another shape than the file has is refused by the tensor's name: read as it says, the drafter's graphs took
    /// other rows of the tensor, or the bytes past it.</summary>
    [Theory]
    [InlineData("hidden_size", "32", "fc.weight")]
    [InlineData("dflash_config.target_layer_ids", "[3]", "fc.weight")]
    [InlineData("num_attention_heads", "1", "q_proj")]
    [InlineData("num_key_value_heads", "7", "k_proj")]
    [InlineData("head_dim", "8", "_proj")]
    [InlineData("intermediate_size", "96", "mlp.")]
    [InlineData("vocab_size", "100", "_codebook")]
    [InlineData("dflash_config.selector_rank", "4", "candidate_selector.")]
    [InlineData("dflash_config.conv_kernel_size", "3", "_conv.")]
    [InlineData("dflash_config.conv_group_size", "8", "kernel_projection")]
    public void AConfigurationOfOtherShapesIsRefused(string key, string value, string names)
    {
        string published = Published(Draft(), SafetensorDtype.BF16, config =>
        {
            string[] path = key.Split('.');
            JsonObject at = path.Length > 1 ? (JsonObject)config[path[0]] : config;
            Assert.NotEqual(value, at[path[^1]].ToJsonString());
            at[path[^1]] = JsonNode.Parse(value);
        });
        string message = Assert.Throws<InvalidDataException>(() => DFlashDraftFiles.Open(published)).Message;
        Assert.Contains(names, message);
        Assert.Contains("config.json", message);
    }

    [Fact]
    public void ADamagedDrafterIsRefused()
    {
        string published = Published(Draft(), SafetensorDtype.BF16, config =>
        {
            config["num_hidden_layers"] = 2_000_000_000;   // (a name a layer took all memory)
            config["use_sliding_window"] = false;
        });
        Assert.Contains("2000000000 layers", Assert.Throws<InvalidDataException>(() => DFlashDraftFiles.Open(published)).Message);
        File.WriteAllBytes(published, new byte[] { 1, 0, 0 });
        Assert.Throws<InvalidDataException>(() => DFlashDraftFiles.Open(published));
        byte[] header = Encoding.UTF8.GetBytes("{\"fc.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0]}}");
        File.WriteAllBytes(published, BitConverter.GetBytes((ulong)header.Length).Concat(header).Concat(new byte[4]).ToArray());
        Assert.Throws<InvalidDataException>(() => DFlashDraftFiles.Open(published));
    }

    /// <summary>Every block embeds the mask token, so one that the embedding has no row for is refused, whatever the drafter's file.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AMaskTokenPastTheEmbeddingIsRefused(bool safetensors)
    {
        string draft = safetensors ? Published(Draft(), SafetensorDtype.BF16, config => config["dflash_config"]["mask_token_id"] = Vocab)
            : Draft(edit: (kv, _) =>
            {
                kv.RemoveAll(k => k.Key == "tokenizer.ggml.mask_token_id");
                kv.Add(new U32 { Key = "tokenizer.ggml.mask_token_id", V = Vocab });
            });
        string message = Assert.Throws<ModelLoadRefusedException>(() => Create(Target(), BackendType.Cpu, draft).Dispose()).Message;
        Assert.Contains($"mask token {Vocab}", message);
    }

    /// <summary>The placement of the experts leaves room for the drafter, which attaches after it, at the width its weights are held in: a published drafter's
    /// BF16 matrices in 8 bits, the rest widened to F32.</summary>
    [Fact]
    public void ADrafterIsCountedAtTheWidthItIsHeldIn()
    {
        string gguf = Draft(), published = Published(gguf, SafetensorDtype.BF16);
        using var file = new GgufFile(gguf);
        long expected = file.Tensors.Values.Sum(t => t.Shape.Length == 2 && t.Shape[0] % 32 == 0 ? (long)(t.Shape[1] * (t.Shape[0] / 32 * 34)) : t.NumElements * 4);
        Assert.Equal(expected, ExpertPlacementPlanner.PendingDFlashDraftBytes(published) - ExpertPlacementPlanner.DFlashRingAllowanceBytes);
        Assert.Equal(0, ExpertPlacementPlanner.PendingDFlashDraftBytes(Path.Combine(_dir, "missing.safetensors")));   // (the attach reports the file)
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void ThePlanCountsTheDrafter()
    {
        string target = Target(), draft = Published(Draft(), SafetensorDtype.BF16);
        long Planned(string path)
        {
            using NemoChonkRuntimeModel model = Create(target, BackendType.GgmlCuda, path);
            return model.PlannedOtherBytesForTests[0];
        }
        Assert.Equal(ExpertPlacementPlanner.PendingDFlashDraftBytes(draft), Planned(draft) - Planned(null));
    }

    /// <summary>A checkpoint with an MTP block of its own: a DFlash drafter named for it drafts, and the block stays in the file; a head of the same kind as the
    /// block's is not read, which the load says.</summary>
    [Fact]
    public void ADraftFileBesideTheModelsOwnMtpBlock()
    {
        var builder = new NemoChonkSyntheticModelBuilder { Vocab = Vocab, Mtp = true };
        string target = builder.Write(Path.Combine(_dir, "with-mtp.gguf"));
        using (NemoChonkRuntimeModel model = Create(target, BackendType.Cpu, Draft()))
        {
            Assert.Equal(DraftHeadKind.Block, model.DraftHeadKind);
            Assert.False(model.HasWeightForTests("blk.8.attn_q.weight"), "the model's own MTP block was loaded beside the drafter");
        }
        string head = new NemoChonkSyntheticModelBuilder { Vocab = Vocab }.WriteHead(Path.Combine(_dir, "head.gguf"));
        TextWriter error = Console.Error;
        var said = new StringWriter();
        Console.SetError(said);
        try
        {
            using NemoChonkRuntimeModel model = Create(target, BackendType.Cpu, head);
            Assert.Equal(DraftHeadKind.PerToken, model.DraftHeadKind);
        }
        finally { Console.SetError(error); }
        Assert.Contains("--draft-model 'head.gguf' is not read", said.ToString());
    }

    /// <summary>A drafter for another count of layers, one that reads a feed-forward, and one that does not say what it reads are refused.</summary>
    [Fact]
    public void DraftersOfOtherTargetsAreRefused()
    {
        string target = Target();
        void Refused(string draft, string names)
            => Assert.Contains(names, Assert.Throws<NotSupportedException>(() => Create(target, BackendType.Cpu, draft).Dispose()).Message);
        Refused(Draft("layers", trainerLayers: 15), "15 layers");
        Refused(Draft("feed-forward", taps: new[] { 4, 7, TrainerLayers }), "layer 4");
        Refused(Draft("unsaid", tap: null), "target");
    }

    /// <summary>A drafter whose header counts this file's blocks takes their numbers as they are.</summary>
    [Fact]
    public void BlockNumbersAreTakenAsTheyAre()
    {
        using NemoChonkRuntimeModel model = Create(Target(), BackendType.Cpu, Draft("blocks", taps: new[] { 2, 4, 8 }, trainerLayers: 0));
        Assert.Equal(new[] { 2, 4, 8 }, model.DFlashSettings.TargetLayerIds);
    }

    // ---------------------------------------------------------------- the published files

    private static readonly (string Gguf, string Published)[] LayerNames =
    {
        ("attn_norm.weight", "input_layernorm.weight"), ("attn_q.weight", "self_attn.q_proj.weight"), ("attn_k.weight", "self_attn.k_proj.weight"),
        ("attn_v.weight", "self_attn.v_proj.weight"), ("attn_output.weight", "self_attn.o_proj.weight"), ("attn_q_norm.weight", "self_attn.q_norm.weight"),
        ("attn_k_norm.weight", "self_attn.k_norm.weight"), ("ffn_norm.weight", "post_attention_layernorm.weight"), ("ffn_gate.weight", "mlp.gate_proj.weight"),
        ("ffn_up.weight", "mlp.up_proj.weight"), ("ffn_down.weight", "mlp.down_proj.weight"), ("attn_conv_base", "attention_conv.base_kernel"),
        ("attn_conv_proj.weight", "attention_conv.kernel_projection.weight"), ("ffn_conv_base", "mlp_conv.base_kernel"),
        ("ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight"),
    };

    private static readonly Dictionary<string, string> GlobalNames = new()
    {
        ["fc.weight"] = "fc.weight", ["enc.output_norm.weight"] = "hidden_norm.weight", ["output_norm.weight"] = "norm.weight",
        ["selector_hidden.weight"] = "candidate_selector.hidden_projection.weight",
        ["selector_predecessor.weight"] = "candidate_selector.predecessor_codebook", ["selector_successor.weight"] = "candidate_selector.successor_codebook",
    };

    /// <summary>The drafter of the GGUF as its trainer publishes one: model.safetensors and config.json in a directory of their own.</summary>
    private string Published(string gguf, SafetensorDtype type, Action<JsonObject> edit = null)
    {
        string directory = Directory.CreateDirectory(Path.Combine(_dir, "published-" + Guid.NewGuid().ToString("N"))).FullName, path = Path.Combine(directory, "model.safetensors");
        using var draft = new GgufFile(gguf);
        uint Count(string key) => draft.GetUint32("dflash." + key);
        var header = new JsonObject();
        var bytes = new MemoryStream();
        foreach (GgufTensorInfo tensor in draft.Tensors.Values)
        {
            string name = tensor.Name.StartsWith("blk.", StringComparison.Ordinal)
                ? $"layers.{tensor.Name.Split('.')[1]}." + LayerNames.Single(n => n.Gguf == tensor.Name[(tensor.Name.IndexOf('.', 4) + 1)..]).Published : GlobalNames[tensor.Name];
            byte[] raw = draft.ReadTensorData(tensor);
            long begin = bytes.Length;
            if (type == SafetensorDtype.F32) bytes.Write(raw);
            else for (int i = 0; i < raw.Length; i += 4) bytes.Write(raw, i + 2, 2);
            header[name] = new JsonObject
            {
                ["dtype"] = type.ToString(), ["shape"] = new JsonArray(tensor.Shape.Reverse().Select(n => (JsonNode)(long)n).ToArray()),
                ["data_offsets"] = new JsonArray(begin, bytes.Length),
            };
        }
        byte[] text = Encoding.UTF8.GetBytes(header.ToJsonString());
        using (FileStream file = File.Create(path))
        {
            file.Write(BitConverter.GetBytes((ulong)text.Length));
            file.Write(text);
            bytes.WriteTo(file);
        }
        var config = new JsonObject
        {
            ["architectures"] = new JsonArray("DFlash2DraftModel"), ["attention_bias"] = false, ["hidden_act"] = "silu", ["model_type"] = "qwen3",
            ["num_hidden_layers"] = Count("block_count"), ["hidden_size"] = Count("embedding_length"), ["intermediate_size"] = Count("feed_forward_length"),
            ["vocab_size"] = Vocab, ["max_position_embeddings"] = 4096, ["num_attention_heads"] = Count("attention.head_count"),
            ["num_key_value_heads"] = Count("attention.head_count_kv"), ["head_dim"] = Count("attention.key_length"),
            ["rms_norm_eps"] = draft.GetFloat32("dflash.attention.layer_norm_rms_epsilon"), ["rope_theta"] = draft.GetFloat32("dflash.rope.freq_base"),
            ["is_causal"] = true, ["use_sliding_window"] = true, ["sliding_window"] = Count("attention.sliding_window"),
            ["layer_types"] = new JsonArray(Enumerable.Range(0, (int)Count("block_count")).Select(_ => (JsonNode)"sliding_attention").ToArray()),
            ["num_target_layers"] = Count("target_layer_count"),
            ["dflash_config"] = new JsonObject
            {
                ["tap_mode"] = "readout", ["arch"] = "A", ["block_size"] = Count("block_size"), ["mask_token_id"] = draft.GetUint32("tokenizer.ggml.mask_token_id"),
                ["target_layer_ids"] = new JsonArray(draft.GetInt32Array("dflash.target_layers").Select(n => (JsonNode)n).ToArray()),
                ["conv_kernel_size"] = Count("conv_kernel_size"), ["conv_group_size"] = Count("conv_group_size"),
                ["selector_rank"] = Count("selector_rank"), ["selector_top_k"] = Count("selector_top_k"),
            },
        };
        edit?.Invoke(config);
        File.WriteAllText(Path.Combine(directory, "config.json"), config.ToJsonString());
        return path;
    }
}
