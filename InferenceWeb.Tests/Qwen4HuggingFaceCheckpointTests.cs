// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Speculative;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

public sealed class Qwen4HuggingFaceCheckpointTests : IDisposable
{
    private const int Hidden = 64;
    private const int KeyHeads = 2;
    private const int ValueHeads = 4;
    private const int StateDim = 32;
    private const int HeadDim = 64;
    private const int HcWidth = 2 * Hidden;
    private const int QkvWidth = (2 * KeyHeads + ValueHeads) * StateDim;
    private const int Experts = 2;
    // E4M3 0.25 keeps the uniform synthetic expert weights from masking token differences.
    private const byte ModelOptBlockScale = 0x28;

    private readonly string _directory = Directory.CreateTempSubdirectory("ts-qwen4-hf-").FullName;
    private readonly EnvScope _env = new();

    public Qwen4HuggingFaceCheckpointTests()
    {
        _env.Set("TENSORSHARP_HF_CACHE", Path.Combine(_directory, "cache"));
        _env.Set("MAX_CONTEXT", "64");
    }

    public void Dispose()
    {
        _env.Dispose();
        Directory.Delete(_directory, recursive: true);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void OpensNativeSnapshotsAndPreservesTensorLayout(bool quantized)
    {
        string directory = Fixture(quantized);
        string requested = quantized ? Path.Combine(directory, "model-00002-of-00002.safetensors") : directory;
        ModelBase.ValidateCheckpointFiles(requested);
        Assert.False(Directory.Exists(Path.Combine(_directory, "cache")));
        var snapshot = Assert.IsType<SafetensorsSnapshot>(ModelArchitectureRegistry.ResolveSafetensorsSnapshot(requested));
        Assert.Equal(directory, snapshot.Directory);
        Assert.Equal(Path.GetFullPath(requested), snapshot.Source);
        Assert.Equal("qwen4exp", snapshot.Architecture.Id);
        using GgufFile checkpoint = snapshot.Adapter.OpenLayout(snapshot.Directory, snapshot.Source);

        Assert.Equal("qwen4exp", checkpoint.GetString("general.architecture"));
        Assert.Equal(quantized ? 3u : 2u, checkpoint.GetUint32("qwen4exp.block_count"));
        Assert.Equal(new[] { "linear_attention", "full_attention" }, checkpoint.GetStringArray("qwen4exp.layer_types"));
        Assert.Equal(quantized ? new[] { 0, 2, 2 } : new[] { 0, 2 },
            checkpoint.GetInt32Array("qwen4exp.attention.compress_ratios"));
        Assert.Equal(new ulong[] { 1, 36967412345671 }, checkpoint.GetUint64Array("qwen4exp.ple.layer_multipliers"));
        var tokenizer = ModelBase.CreateTokenizerFromGguf(checkpoint);
        Assert.Equal(8, tokenizer.VocabSize);
        Assert.Equal(new[] { 0, 1 }, tokenizer.Encode("ab"));
        Assert.Equal("ab", tokenizer.Decode(new List<int> { 0, 1 }));

        Assert.Equal(new[] { -MathF.Exp(0), -MathF.Exp(2), -MathF.Exp(1), -MathF.Exp(3) },
            ReadF32(checkpoint, "blk.0.ssm_a"));
        Assert.All(ReadF32(checkpoint, "blk.1.indexer.q_norm.weight"), value => Assert.Equal(1.25f, value));
        Assert.Equal(new ulong[] { Hidden, HeadDim }, checkpoint.Tensors["blk.1.indexer.k_proj.weight"].Shape);
        Assert.Equal(new ulong[] { Hidden, HeadDim * 2 }, checkpoint.Tensors["blk.1.indexer.q_proj.weight"].Shape);
        var ple = new Qwen4HuggingFacePleTable(checkpoint);
        float[] pleRows = ple.ReadRows(new[] { 2, 0, 3, 1 });
        Assert.Equal(new[] { 3f, 1f, 4f, 2f }, Enumerable.Range(0, 4).Select(i => pleRows[i * 32]));
        var refilled = new float[pleRows.Length];
        Assert.Same(refilled, ple.ReadRows(new[] { 2, 0, 3, 1 }, refilled));
        Assert.Equal(pleRows, refilled);
        Assert.Throws<InvalidDataException>(() => ple.ReadRows(new[] { 4 }));
        if (quantized)
        {
            Assert.True(ple.SupportsPackedRows);
            int[] repeatedAcrossShards = [2, 0, 3, 1, 2];
            int[] packed = ple.ReadPackedRows(repeatedAcrossShards);
            float[] unpacked = Enumerable.Range(0, repeatedAcrossShards.Length * 32)
                .Select(i => ple.Fp8Lookup[(byte)((uint)packed[i / 4] >> (8 * (i % 4)))]).ToArray();
            Assert.Equal(ple.ReadRows(repeatedAcrossShards).Select(BitConverter.SingleToInt32Bits),
                unpacked.Select(BitConverter.SingleToInt32Bits));
            Assert.Throws<InvalidDataException>(() => ple.ReadPackedRows([1, 4]));
        }
        else Assert.False(ple.SupportsPackedRows);

        GgufTensorInfo gate = checkpoint.Tensors["blk.0.ffn_gate_exps.weight"];
        GgufTensorInfo up = checkpoint.Tensors["blk.0.ffn_up_exps.weight"];
        Assert.Equal(new ulong[] { Hidden, Hidden, Experts }, gate.Shape);
        Assert.Equal(gate.Shape, up.Shape);
        if (quantized)
        {
            Assert.Equal(GgmlTensorType.NVFP4, gate.Type);
            Assert.Equal(new[] { 0.5f, 2f }, ReadF32(checkpoint, "blk.0.ffn_gate_exps.scale"));
            byte[] repacked = checkpoint.ReadTensorData(gate);
            Assert.Equal(Enumerable.Repeat(ModelOptBlockScale, 4), repacked.Take(4));
            Assert.Equal(Enumerable.Repeat((byte)0x22, 32), repacked.Skip(4).Take(32));
        }
        else
        {
            Assert.Equal(GgmlTensorType.BF16, gate.Type);
            byte[] gateBytes = checkpoint.ReadTensorData(gate);
            byte[] upBytes = checkpoint.ReadTensorData(up);
            int expertBytes = Hidden * Hidden * sizeof(ushort);
            Assert.Equal(0x3F80, BinaryPrimitives.ReadUInt16LittleEndian(gateBytes));
            Assert.Equal(0x4040, BinaryPrimitives.ReadUInt16LittleEndian(gateBytes.AsSpan(expertBytes)));
            Assert.Equal(0x4000, BinaryPrimitives.ReadUInt16LittleEndian(upBytes));
            Assert.Equal(0x4080, BinaryPrimitives.ReadUInt16LittleEndian(upBytes.AsSpan(expertBytes)));
        }

        string cache = Assert.Single(Directory.EnumerateFiles(Path.Combine(_directory, "cache")));
        DateTime cacheTime = File.GetLastWriteTimeUtc(cache);
        using GgufFile reopened = snapshot.Adapter.OpenLayout(snapshot.Directory, snapshot.Source);
        Assert.Equal(cacheTime, File.GetLastWriteTimeUtc(cache));
        Assert.Equal(checkpoint.ReadTensorData(gate), reopened.ReadTensorData(reopened.Tensors[gate.Name]));
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void GeneratesFromModelOptShardsThroughServerStartup()
    {
        string directory = Fixture(quantized: true);
        var options = ServerOptionsBuilder.Build(
            new[] { "--model", directory, "--backend", "ggml_cpu", "--no-prefix-cache" }, _directory);
        using var server = new ModelService();
        StartupModelLoader.LoadIfConfigured(options, server, "ggml_cpu", NullLogger.Instance);
        Assert.Equal(directory, server.LoadedModelPath);
        AssertDecode(server.Model, quantized: true);

        string incomplete = Path.Combine(_directory, "incomplete");
        Directory.CreateDirectory(incomplete);
        foreach (string filename in new[] { "config.json", "model.safetensors.index.json" })
            File.Copy(Path.Combine(directory, filename), Path.Combine(incomplete, filename));
        ModelBase original = server.Model;
        Assert.Throws<FileNotFoundException>(() => server.LoadModel(incomplete, null, "ggml_cpu"));
        Assert.Same(original, server.Model);
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public void GeneratesFromBf16SafetensorsOnMetal()
    {
        using ModelBase model = ModelBase.Create(Fixture(quantized: false), BackendType.GgmlMetal);
        AssertDecode(model, quantized: false);
    }

    [Fact]
    public void CoalescedPleSkipsSmallOrMostlyUniqueRequestsAndPreservesFloatBits()
    {
        Assert.Null(Qwen4ExpRuntimeModel.PleRowPlan.TryCreate(new int[32]));
        int[] unique = Enumerable.Range(0, 2048).ToArray();
        Assert.Null(Qwen4ExpRuntimeModel.PleRowPlan.TryCreate(unique));
        unique[1] = unique[0]; // One repeated row does not justify expanding the whole request.
        Assert.Null(Qwen4ExpRuntimeModel.PleRowPlan.TryCreate(unique));

        // Half the reads repeat, though each quarter's first 64 rows are distinct across all four quarters.
        int[] distant = Enumerable.Range(0, 1024).Concat(Enumerable.Range(0, 1024).Select(i => (i + 192) % 1024)).ToArray();
        var distantPlan = Assert.IsType<Qwen4ExpRuntimeModel.PleRowPlan>(Qwen4ExpRuntimeModel.PleRowPlan.TryCreate(distant));
        Assert.Equal(1024, distantPlan.UniqueIds.Length);

        int[] order = [2, 2, 0, 2, 1, 3, 1];
        int[] ids = Enumerable.Range(0, 2048).Select(i => order[i % order.Length]).ToArray();
        var plan = Assert.IsType<Qwen4ExpRuntimeModel.PleRowPlan>(Qwen4ExpRuntimeModel.PleRowPlan.TryCreate(ids));
        Assert.Equal(4, plan.UniqueIds.Length);
        Assert.Equal(ids.Length, plan.RequestedRows);
        int[] patterns = [unchecked((int)0x80000000), 0, 0x7FC00011, unchecked((int)0xFFC00022)];
        const int width = 3;
        int Bits(int row, int column) => patterns[(row + column) % patterns.Length];
        var buffer = new float[ids.Length * width];
        for (int i = 0; i < plan.UniqueIds.Length; i++)
            for (int j = 0; j < width; j++) buffer[i * width + j] = BitConverter.Int32BitsToSingle(Bits(plan.UniqueIds[i], j));
        plan.Expand(buffer, width);
        Assert.Equal(ids.SelectMany(row => Enumerable.Range(0, width).Select(j => Bits(row, j))),
            buffer.Select(BitConverter.SingleToInt32Bits));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CoalescedPleRestoresShardedRowsInOrder(bool fp8)
    {
        string directory = Fixture(quantized: fp8);
        var snapshot = Assert.IsType<SafetensorsSnapshot>(ModelArchitectureRegistry.ResolveSafetensorsSnapshot(directory));
        using GgufFile checkpoint = snapshot.Adapter.OpenLayout(snapshot.Directory, snapshot.Source);
        var table = new Qwen4HuggingFacePleTable(checkpoint);
        // Revisit both shards before seeing every distinct row, so forward in-place replication would destroy live rows.
        int[] order = [3, 3, 0, 2, 3, 0, 1];
        int[] ids = Enumerable.Range(0, 2048).Select(i => order[i % order.Length]).ToArray();
        var plan = Assert.IsType<Qwen4ExpRuntimeModel.PleRowPlan>(Qwen4ExpRuntimeModel.PleRowPlan.TryCreate(ids));
        const int width = 32;

        float[] expected = table.ReadRows(ids);
        float[] refilled = new float[ids.Length * width];
        Assert.Same(refilled, table.ReadRows(plan.UniqueIds, refilled, outputRows: plan.RequestedRows));
        plan.Expand(refilled, width);
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), refilled.Select(BitConverter.SingleToInt32Bits));
        if (fp8)
        {
            int[] packed = table.ReadPackedRows(plan.UniqueIds, outputRows: plan.RequestedRows);
            plan.Expand(packed, width / sizeof(int));
            Assert.Equal(table.ReadPackedRows(ids), packed);
        }
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void PackedPlePrefetchKeepsThePrefixAndDeclinesTheWrongRepresentation()
    {
        string directory = Fixture(quantized: true);
        int[] first = Enumerable.Range(0, 18).Select(i => i % 3).ToArray();
        int[] second = Enumerable.Range(0, 19).Select(i => (i + 1) % 4).ToArray();
        int[] third = [second[^1], 3, 0];
        int[] fourth = Enumerable.Range(0, 18).Select(i => (i + third[^1]) % 3).ToArray();
        var reference = Run(false);
        var switched = Run(true);
        Assert.Equal(3, reference.Hits);
        Assert.Equal(1, switched.Hits);
        for (int i = 0; i < reference.Logits.Count; i++)
            Assert.Equal(reference.Logits[i].Select(BitConverter.SingleToInt32Bits), switched.Logits[i].Select(BitConverter.SingleToInt32Bits));

        (List<float[]> Logits, long Hits) Run(bool packed)
        {
            using var model = ModelBase.Create(directory, BackendType.GgmlCpu);
            var runtime = Assert.IsType<Qwen4ExpRuntimeModel>(model);
            runtime.PackedPlePrefillForTests = packed;
            runtime.PrepareNextPrefillChunk(second, first.Length);
            var logits = new List<float[]> { (float[])runtime.ForwardRefill(first).Clone() };
            runtime.PrepareNextPrefillChunk(third, first.Length + second.Length - 1);
            logits.Add((float[])runtime.Forward(second[..^1]).Clone());
            runtime.PackedPlePrefillForTests = false;
            runtime.PrepareNextPrefillChunk(fourth, first.Length + second.Length + third.Length - 2);
            logits.Add((float[])runtime.Forward(third[..^1]).Clone());
            runtime.PackedPlePrefillForTests = packed;
            logits.Add((float[])runtime.Forward(fourth).Clone());
            return (logits, runtime.PlePrefetchHitsForTests);
        }
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void RecycledCudaSlotMatchesAFreshSlot()
    {
        _env.Set("TS_KV_HOLDER_POOL_MAX", "1");
        using ModelBase model = ModelBase.Create(Fixture(quantized: true), BackendType.GgmlCuda);
        var runtime = Assert.IsType<Qwen4ExpRuntimeModel>(model);

        runtime.EnsureSequenceSlot("old", 16);
        float[] old = Forward("old", [0, 1, 3, 0], 0);
        Forward("old", [2], 4);
        runtime.OnSequenceReleased("old");
        Assert.Single(runtime.PooledCapacitiesForTests);

        runtime.EnsureSequenceSlot("recycled", 16);
        Assert.Empty(runtime.PooledCapacitiesForTests);
        runtime.EnsureSequenceSlot("new", 16);
        float[] fresh = Forward("new", [2, 1, 0, 2], 0);
        Assert.False(old.AsSpan().SequenceEqual(fresh));
        Assert.Equal(fresh, Forward("recycled", [2, 1, 0, 2], 0));
        Assert.Equal(Forward("new", [1], 4), Forward("recycled", [1], 4));

        float[] Forward(string requestId, int[] tokens, int start)
        {
            var logits = new float[1][];
            Assert.True(runtime.TryForwardUnified([requestId], [tokens], [start], logits));
            return (float[])logits[0].Clone();
        }
    }

    private static void AssertDecode(ModelBase model, bool quantized)
    {
        var runtime = Assert.IsType<Qwen4ExpRuntimeModel>(model);
        Assert.Equal(quantized ? DraftHeadKind.PerToken : DraftHeadKind.None, runtime.DraftHeadKind);
        Assert.Equal("qwen4exp", model.Config.Architecture);
        float[] prompt = (float[])model.ForwardRefill(new[] { 0, 1, 3, 0 }).Clone();
        float[] next = model.Forward(new[] { 2 });
        Assert.Equal(8, prompt.Length);
        Assert.Equal(prompt.Length, next.Length);
        Assert.All(prompt, value => Assert.True(float.IsFinite(value)));
        Assert.All(next, value => Assert.True(float.IsFinite(value)));
        Assert.False(prompt.AsSpan().SequenceEqual(next));
    }

    private static float[] ReadF32(GgufFile file, string name)
        => MemoryMarshal.Cast<byte, float>(file.ReadTensorData(file.Tensors[name])).ToArray();

    private string Fixture(bool quantized)
    {
        var config = new Dictionary<string, object>
        {
            ["model_type"] = "qwen4_moe",
            ["text_config"] = new
            {
                num_hidden_layers = 2, hidden_size = Hidden, num_experts = Experts, head_dim = HeadDim,
                num_attention_heads = 2, num_key_value_heads = 1, moe_intermediate_size = Hidden,
                shared_expert_intermediate_size = Hidden, num_experts_per_tok = 1, max_position_embeddings = 64,
                linear_num_key_heads = KeyHeads, linear_num_value_heads = ValueHeads, linear_key_head_dim = StateDim,
                linear_value_head_dim = StateDim, linear_conv_kernel_dim = 4, full_attention_interval = 2,
                indexer_n_heads = 2, indexer_head_dim = HeadDim, indexer_budget = 4, indexer_compress_ratio = 2,
                hc_count = 2, hc_lowrank = 8, rms_norm_eps = 1e-6f, vocab_size = 8,
                rope_parameters = new { rope_theta = 10000, partial_rotary_factor = 0.25f, mrope_section = new[] { 3, 3, 2 } },
                layer_types = new[] { "linear_attention", "full_attention" }, ple_layer_ids = new[] { 1 },
                ngram_size = 2, heads_per_ngram = 2, ple_conv_kernel_size = 4, split_ngram_parts = 2, eos_token_id = 3,
                mtp_num_hidden_layers = quantized ? 1 : 0,
            },
        };
        if (quantized) config["quantization_config"] = new { quant_method = "modelopt", quant_algo = "MIXED_PRECISION" };

        string directory = Path.Combine(_directory, "model");
        Directory.CreateDirectory(directory);
        File.WriteAllText(Path.Combine(directory, "config.json"), JsonSerializer.Serialize(config));
        Directory.CreateDirectory(Path.Combine(directory, "tokenizer-compat"));
        File.WriteAllText(Path.Combine(directory, "tokenizer-compat", "tokenizer.json"), """
            {"model":{"type":"BPE","ignore_merges":true,"vocab":{"a":0,"b":1,"c":2},"merges":[]},
             "added_tokens":[{"id":3,"content":"<|im_end|>","special":true},{"id":4,"content":"<|endoftext|>","special":true}]}
            """);
        File.WriteAllText(Path.Combine(directory, "tokenizer-compat", "tokenizer_config.json"),
            """{"eos_token":"<|im_end|>","pad_token":"<|endoftext|>"}""");
        File.WriteAllText(Path.Combine(directory, "tokenizer-compat", "chat_template.jinja"), "{{ messages[0]['content'] }}");

        var tensors = new Dictionary<string, (string Type, long[] Shape, byte[] Data)>(StringComparer.Ordinal);
        const string trunk = "model.language_model.";
        Bf16(trunk + "embed_tokens.weight", 8, Hidden);
        Bf16("lm_head.weight", 8, Hidden);
        Mixer(trunk + "hyper_connection_mixer.", false);

        for (int layer = 0; layer < 2; layer++)
        {
            string prefix = trunk + $"layers.{layer}.";
            Mixer(prefix + "attn_hyper_connection.", true);
            Mixer(prefix + "mlp_hyper_connection.", true);
            Bf16(prefix + "mlp.gate.weight", Experts, Hidden);
            Bf16(prefix + "mlp.shared_expert_gate.weight", 1, Hidden);
            foreach (string projection in new[] { "gate", "up", "down" })
                Bf16(prefix + $"mlp.shared_expert.{projection}_proj.weight", Hidden, Hidden);

            if (quantized)
            {
                for (int expert = 0; expert < Experts; expert++)
                    foreach (string projection in new[] { "gate", "up", "down" })
                    {
                        string name = prefix + $"mlp.experts.{expert}.{projection}_proj.";
                        tensors.Add(name + "weight", ("U8", new long[] { Hidden, Hidden / 2 },
                            Enumerable.Repeat((byte)0x22, Hidden * Hidden / 2).ToArray()));
                        tensors.Add(name + "weight_scale", ("F8_E4M3", new long[] { Hidden, Hidden / 16 },
                            Enumerable.Repeat(ModelOptBlockScale, Hidden * Hidden / 16).ToArray()));
                        tensors.Add(name + "weight_scale_2", ("F32", Array.Empty<long>(), Bytes(new[] { expert == 0 ? 0.5f : 2f })));
                    }
            }
            else Bf16Experts(prefix);
        }

        string linear = trunk + "layers.0.linear_attn.";
        Bf16(linear + "in_proj_qkv.weight", QkvWidth, Hidden);
        Bf16(linear + "in_proj_z.weight", ValueHeads * StateDim, Hidden);
        Bf16(linear + "in_proj_a.weight", ValueHeads, Hidden);
        Bf16(linear + "in_proj_b.weight", ValueHeads, Hidden);
        Bf16(linear + "out_proj.weight", Hidden, ValueHeads * StateDim);
        Bf16(linear + "conv1d.weight", QkvWidth, 1, 4);
        Bf16(linear + "dt_bias", ValueHeads);
        Bf16(linear + "norm.weight", StateDim);
        tensors.Add(linear + "A_log", ("F32", new long[] { ValueHeads }, Bytes(new[] { 0f, 1f, 2f, 3f })));

        string full = trunk + "layers.1.self_attn.";
        Bf16(full + "q_proj.weight", 4 * HeadDim, Hidden);
        Bf16(full + "k_proj.weight", HeadDim, Hidden);
        Bf16(full + "v_proj.weight", HeadDim, Hidden);
        Bf16(full + "o_proj.weight", Hidden, 2 * HeadDim);
        Bf16(full + "indexer.index_qk_proj.weight", 3 * HeadDim, Hidden);
        foreach (string norm in new[] { "q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm" })
            Norm(full + norm + ".weight", HeadDim);
        if (quantized)
        {
            string trunkLayer = trunk + "layers.1.";
            foreach (var (name, tensor) in tensors.Where(pair => pair.Key.StartsWith(trunkLayer, StringComparison.Ordinal)
                && !pair.Key.Contains(".mlp.experts.", StringComparison.Ordinal)).ToArray())
                tensors.Add("mtp.layers.0." + name[trunkLayer.Length..], tensor);
            Bf16Experts("mtp.layers.0.");
            Bf16("mtp.fc_embedding.weight", Hidden, Hidden);
            Bf16("mtp.fc_hidden.weight", Hidden, Hidden);
            Norm("mtp.pre_fc_norm_embedding.weight", Hidden);
            Norm("mtp.pre_fc_norm_hidden.weight", HcWidth);
            Mixer("mtp.hyper_connection_mixer.", block: false);
        }

        string ple = trunk + "layers.0.ple.";
        Bf16(ple + "key_proj.weight", HcWidth, Hidden);
        Bf16(ple + "value_proj.weight", Hidden, Hidden);
        Bf16(ple + "conv1d.weight", HcWidth, 1, 4);
        foreach (string norm in new[] { "norm_key", "norm_query", "norm_conv" }) Norm(ple + norm + ".weight", HcWidth);
        ple += "ple_embedding.";
        tensors.Add(ple + "layer_multipliers", ("I64", new long[] { 2 }, Bytes(new long[] { 1, 36967412345671 })));
        tensors.Add(ple + "ngram_heads_offsets", ("I64", new long[] { 2 }, Bytes(new long[] { 0, 2 })));
        tensors.Add(ple + "ngram_heads_vocab_sizes", ("I64", new long[] { 2 }, Bytes(new long[] { 2, 2 })));
        if (quantized) tensors.Add(ple + "ngram_embedding.weight_scale", ("F32", new long[] { 1 }, Bytes(new[] { 2f })));
        for (int i = 0; i < 2; i++)
        {
            string name = ple + $"ngram_embedding.shard_{i}.weight";
            tensors.Add(name, quantized
                ? ("F8_E4M3", new long[] { 2, 32 }, Enumerable.Repeat((byte)(i == 0 ? 0x30 : 0x3C), 32)
                    .Concat(Enumerable.Repeat((byte)(i == 0 ? 0x38 : 0x40), 32)).ToArray())
                : ("BF16", new long[] { 2, 32 }, Bytes(Enumerable.Repeat(ToBf16(2 * i + 1), 32)
                    .Concat(Enumerable.Repeat(ToBf16(2 * i + 2), 32)).ToArray())));
        }

        if (quantized)
        {
            var map = new Dictionary<string, string>();
            for (int shard = 0; shard < 2; shard++)
            {
                string name = $"model-{shard + 1:D5}-of-00002.safetensors";
                var entries = tensors.Where((_, i) => i % 2 == shard).ToArray();
                foreach (var (tensor, _) in entries) map.Add(tensor, name);
                WriteShard(name, entries);
            }
            File.WriteAllText(Path.Combine(directory, "model.safetensors.index.json"), JsonSerializer.Serialize(new { weight_map = map }));
        }
        else WriteShard("model.safetensors", tensors);
        return directory;

        void WriteShard(string filename, IEnumerable<KeyValuePair<string, (string Type, long[] Shape, byte[] Data)>> entries)
        {
            var header = new Dictionary<string, object>();
            long offset = 0;
            foreach (var (name, tensor) in entries)
            {
                long end = offset + tensor.Data.Length;
                header.Add(name, new { dtype = tensor.Type, shape = tensor.Shape, data_offsets = new[] { offset, end } });
                offset = end;
            }
            byte[] json = JsonSerializer.SerializeToUtf8Bytes(header);
            using var file = new BinaryWriter(File.OpenWrite(Path.Combine(directory, filename)));
            file.Write((ulong)json.Length);
            file.Write(json);
            foreach (var (_, tensor) in entries) file.Write(tensor.Data);
        }

        void Mixer(string prefix, bool block)
        {
            Norm(prefix + "hc_norm.weight", HcWidth);
            Bf16(prefix + "input_mix_weight_down.weight", 8, HcWidth);
            Bf16(prefix + "input_mix_weight_up.weight", HcWidth, 8);
            if (block) Bf16(prefix + "block_inject_weight.weight", 2, HcWidth);
        }

        void Norm(string name, int count)
            => tensors.Add(name, ("BF16", new long[] { count }, Bytes(Enumerable.Repeat(ToBf16(0.25f), count).ToArray())));

        void Bf16Experts(string prefix)
        {
            Bf16(prefix + "mlp.experts.down_proj", Experts, Hidden, Hidden);
            ushort[] fused = Enumerable.Range(1, Experts * 2)
                .SelectMany(i => Enumerable.Repeat(ToBf16(i), Hidden * Hidden)).ToArray();
            tensors.Add(prefix + "mlp.experts.gate_up_proj", ("BF16", new long[] { Experts, Hidden * 2, Hidden }, Bytes(fused)));
        }

        void Bf16(string name, params long[] shape)
        {
            int length = checked((int)shape.Aggregate(1L, (n, d) => n * d));
            ushort[] values = Enumerable.Range(0, length).Select(i => ToBf16((i % 19 - 9) * 0.02f)).ToArray();
            tensors.Add(name, ("BF16", shape, Bytes(values)));
        }
    }

    private static byte[] Bytes<T>(T[] values) where T : struct => MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
    private static ushort ToBf16(float value) => (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16);
}
