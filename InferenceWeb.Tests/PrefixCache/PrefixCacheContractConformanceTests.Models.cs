// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The contract conformance script (DESIGN §14.2 M2) against REAL weights: every
// reuse the family's IPrefixCacheModel offers must continue token for token like
// a cold prefill of the same tokens on the same model and backend.
//
// Opt-in, one model per process, under the Mac model lock:
//   TS_TEST_MODEL_DIR=<dir holding the GGUF>  TS_TEST_GGML_BACKEND=metal
//   flock /tmp/ts-mac-model.lock dotnet test ... --filter "FullyQualifiedName~PrefixCacheContractConformanceTests.Gemma4"
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using InferenceWeb.Tests.PrefixCache.Fakes;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests.PrefixCache;

// The ModelFacts half of PrefixCacheContractConformanceTests; the oracle fakes are in the other part.
[Collection("PrefixCacheModelConformance")]
public sealed partial class PrefixCacheContractConformanceTests
{
    private const string EnvModelDir = "TS_TEST_MODEL_DIR";
    // One pattern per family, shared by the gate and the loader (memory note
    // diffusiongemma-test-gate-was-skipping: a gate and a loader that disagree pass vacuously).
    private const string Gemma4E4B = "gemma-4-e4b-it-q8_0";
    internal const string Qwen35_9B = "qwen3.5-9b-q8_0";
    private const string GptOss20B = "gpt-oss-20b-q8_0|gpt-oss-20b-mxfp4";
    // A40: the whole Qwen 3.8 Flash Next GGUF directory, loaded as a layer split over the GPUs in
    // CUDA_VISIBLE_DEVICES with TENSORSHARP_LAYER_SPLIT_DEGREE set to their count.
    private const string EnvQwen38Dir = "TS_TEST_QWEN38_DIR";
    // The first shard of a split GGUF (the loader follows the rest), in either quant the validation boxes carry.
    private const string Qwen38FlashNext = "qwen3.8-flash-next-ud-q2_k_xl-00001|qwen3.8-flash-next-ud-iq4_xs-00001";
    // The full DeepSeek V4.1 Flash checkpoint's first shard. Its directory also holds the other shards and the
    // DSpark drafter, and the bare family name loaded the drafter.
    private const string EnvDsv41ModelDir = "TS_TEST_DSV41_MODEL_DIR";
    private const string Dsv41Flash = "deepseek-v4.1-flash-q2_k-00001|deepseek-v4.1-flash-q4_k_m-00001";

    [Trait("Category", "PrefixCacheModel")]
    [ModelFact(EnvModelDir, Gemma4E4B)]
    public void Gemma4_E4B_PassesTheConformanceScript()
    {
        using var model = (Gemma4RuntimeModel)Load(Gemma4E4B);
        model.AttachPrefixCache(new RecordingPayloadSink());
        ConformanceSubject subject = TextSubject(model, "gemma4-e4b") with
        {
            // A graph leaves a slot's rows on the device until a sync.
            ExpectDirtyDonations = true,
        };
        ConformanceReport report = PrefixCacheConformanceScript.Run(subject);

        Assert.Contains("capture", report.Ran);
        Assert.Contains("clone x2", report.Ran);
        Assert.Contains("settle then clone", report.Ran);
        Assert.Contains("primary conversion", report.Ran);
        Assert.Contains(report.Ran, r => r.StartsWith("export/import", StringComparison.Ordinal));
    }

    [Trait("Category", "PrefixCacheModel")]
    [ModelFact(EnvModelDir, Qwen35_9B)]
    public void Qwen35_9B_PassesTheConformanceScript()
    {
        using var model = (Qwen35RuntimeModel)Load(Qwen35_9B);
        model.AttachPrefixCache(new RecordingPayloadSink());
        ConformanceSubject subject = TextSubject(model, "qwen35-9b") with
        {
            // A graph leaves a slot's rows and recurrent state on the device until a sync.
            ExpectDirtyDonations = true,
        };
        ConformanceReport report = PrefixCacheConformanceScript.Run(subject);

        Assert.Contains("capture", report.Ran);
        Assert.Contains("clone x2", report.Ran);
        Assert.Contains("donate/return/donate", report.Ran);
        Assert.Contains("settle then clone", report.Ran);
        Assert.Contains("truncate refused (Truncation=None)", report.Ran);
        Assert.Contains("primary conversion", report.Ran);
        Assert.Contains(report.Ran, r => r.StartsWith("batched release", StringComparison.Ordinal));
        Assert.Contains(report.Ran, r => r.StartsWith("export/import", StringComparison.Ordinal));
    }

    [Trait("Category", "PrefixCacheModel")]
    [ModelFact(EnvModelDir, GptOss20B)]
    public void GptOss20B_PassesTheConformanceScript()
    {
        using var model = (GptOssRuntimeModel)Load(GptOss20B);
        model.AttachPrefixCache(new RecordingPayloadSink());
        ConformanceSubject subject = TextSubject(model, "gpt-oss-20b") with
        {
            // A graph leaves a slot's rows on the device until a sync.
            ExpectDirtyDonations = true,
        };
        ConformanceReport report = PrefixCacheConformanceScript.Run(subject);

        // The shared runtime's slots: captures, clones and donated holders, the sliding-window layers' rings moved whole.
        Assert.Contains("capture", report.Ran);
        Assert.Contains("clone x2", report.Ran);
        Assert.Contains("donate/return/donate", report.Ran);
        Assert.Contains("settle then clone", report.Ran);
        Assert.Contains("primary conversion", report.Ran);
        Assert.Contains(report.Ran, r => r.StartsWith("batched release", StringComparison.Ordinal));
        Assert.Contains(report.Ran, r => r.StartsWith("export/import", StringComparison.Ordinal));
    }

    [Trait("Category", "PrefixCacheModel")]
    [ModelFact(EnvQwen38Dir, Qwen38FlashNext)]
    public void Qwen38_FlashNext_PassesTheConformanceScript()
    {
        using var model = (Qwen4ExpRuntimeModel)LoadFrom(EnvQwen38Dir, Qwen38FlashNext);
        model.AttachPrefixCache(new RecordingPayloadSink());
        ConformanceReport report = PrefixCacheConformanceScript.Run(TextSubject(model, "qwen38-flash-next"));

        Assert.Contains("capture", report.Ran);
        Assert.Contains("clone x2", report.Ran);
        Assert.Contains("donate/return/donate", report.Ran);
        Assert.Contains("settle then clone", report.Ran);
        Assert.Contains("truncate refused (Truncation=None)", report.Ran);
        Assert.Contains("primary conversion", report.Ran);
        Assert.Contains(report.Ran, r => r.StartsWith("batched release", StringComparison.Ordinal));
    }

    /// <summary>The script on DeepSeek V4.1's synthetic fixture (written in process, <see cref="DeepSeekGoldens"/>) on the shared
    /// decoder runtime, on the managed backend: slots, clones, donations and the primary conversion of a model whose compressed
    /// caches and compressor states ride beside the KV cache.</summary>
    [Trait("Category", "PrefixCacheModel")]
    [Fact]
    public void DeepSeek41_SyntheticFixture_PassesTheConformanceScript_OnCpu()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-dsv41-prefix-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = DeepSeekGoldens.WriteFixture("v41", dir);
            using var model = Assert.IsType<DeepSeek41RuntimeModel>(DeepSeek41Architecture.CreateRuntimeModel(path, BackendType.Cpu));
            var sink = new RecordingPayloadSink();
            model.AttachPrefixCache(sink);
            ConformanceReport report = PrefixCacheConformanceScript.Run(new ConformanceSubject
            {
                Name = "deepseek41-synthetic",
                Model = model,
                SharedPrefix = new[] { 0, 15, 32, 64, 128, 13, 254, 18, 7, 99, 42, 3, 77, 150, 201, 33 },
                Suffix = new[] { 9, 21, 85, 60, 11, 140, 2, 58 },
                DecodeTokens = 8,
                DonateAfter = 3,
                RewindTokens = 4,
                Log = _output.WriteLine,
            });

            Assert.Contains("capture", report.Ran);
            Assert.Contains("clone x2", report.Ran);
            Assert.Contains("donate/return/donate", report.Ran);
            Assert.Contains("primary conversion", report.Ran);
            Assert.Contains(report.Ran, r => r.StartsWith("batched release", StringComparison.Ordinal));
            _output.WriteLine($"reclaims reported through the sink: {sink.Reports.Count}");
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    /// <summary>The script on GLM-5.3 Flash's frozen synthetic fixture (<see cref="Glm5NextGoldens"/>, written in process) loaded
    /// through its descriptor, which builds the shared decoder runtime's family on the managed backend (stage S10): slots, clones,
    /// donations, the primary conversion and checkpoint files of a model whose KDA states, K = V latent rows and pooled indexer
    /// rows ride beside the cache. The shared prefix (80 tokens) is past the pooled selection's dense budget (67 cells), so every
    /// continuation selects; a recurrent stack refuses an in-range rewind (truncation None).</summary>
    [Trait("Category", "PrefixCacheModel")]
    [Fact]
    public void Glm5Next_SyntheticFixture_PassesTheConformanceScript_OnCpu()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-glm5next-prefix-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Glm5NextGoldens.WriteFixture("g5n", dir);
            using var model = Assert.IsType<Glm5NextRuntimeModel>(ModelBase.Create(path, BackendType.Cpu));
            var sink = new RecordingPayloadSink();
            model.AttachPrefixCache(sink);
            ConformanceReport report = PrefixCacheConformanceScript.Run(new ConformanceSubject
            {
                Name = "glm5next-synthetic",
                Model = model,
                SharedPrefix = Glm5NextGoldens.Tokens(80, 0x5EED80u),
                Suffix = Glm5NextGoldens.Tokens(8, 0x5EED08u),
                DecodeTokens = 8,
                DonateAfter = 3,
                RewindTokens = 4,
                Log = _output.WriteLine,
            });

            Assert.Contains("capture", report.Ran);
            Assert.Contains("clone x2", report.Ran);
            Assert.Contains("donate/return/donate", report.Ran);
            Assert.Contains("truncate refused (Truncation=None)", report.Ran);
            Assert.Contains("primary conversion", report.Ran);
            Assert.Contains(report.Ran, r => r.StartsWith("batched release", StringComparison.Ordinal));
            Assert.Contains(report.Ran, r => r.StartsWith("export/import", StringComparison.Ordinal));
            _output.WriteLine($"reclaims reported through the sink: {sink.Reports.Count}");
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    /// <summary>The same script on the full DeepSeek V4.1 Flash checkpoint, on the shared decoder runtime; gated on its own
    /// variable so no lane loads it by accident.</summary>
    [Trait("Category", "PrefixCacheModel")]
    [ModelFact(EnvDsv41ModelDir, Dsv41Flash)]
    public void DeepSeek41_Flash_PassesTheConformanceScript()
    {
        using var model = (DeepSeek41RuntimeModel)LoadFrom(EnvDsv41ModelDir, Dsv41Flash);
        model.AttachPrefixCache(new RecordingPayloadSink());
        ConformanceReport report = PrefixCacheConformanceScript.Run(TextSubject(model, "deepseek41-flash"));
        Assert.Contains("donate/return/donate", report.Ran);
        Assert.Contains("primary conversion", report.Ran);
    }

    // ------------------------------------------------------------------ helpers

    internal ModelBase Load(string pattern) => LoadFrom(EnvModelDir, pattern);

    private ModelBase LoadFrom(string envVar, string pattern)
    {
        string dir = Environment.GetEnvironmentVariable(envVar);
        string path = TestGates.FindGguf(dir, pattern);
        Assert.True(path != null, $"the gate admitted '{pattern}' but no GGUF under {dir} matches it");
        _output.WriteLine($"loading {path} on {TestGates.PinnedGgmlBackend}");
        return ModelBase.Create(path, TestGates.PinnedGgmlBackend);
    }

    /// <summary>A ~600-token system prompt (past Gemma 4's 512-token window) and a ~60-token first message.</summary>
    private ConformanceSubject TextSubject(ModelBase model, string name, int decodeTokens = 8) => new()
    {
        Name = name,
        Model = model,
        SharedPrefix = model.Tokenizer.Encode(SharedPrefixText(), addSpecial: true).ToArray(),
        Suffix = model.Tokenizer.Encode(
            " First question, and please take it seriously: name three long rivers in Europe, say which" +
            " countries each one flows through, and add one memorable fact about each of them.", addSpecial: false).ToArray(),
        DecodeTokens = decodeTokens,
        DonateAfter = 3,
        RewindTokens = 4,
        Log = _output.WriteLine,
    };

    internal static string SharedPrefixText()
    {
        var sb = new StringBuilder();
        sb.Append("You are a careful assistant running on a phone. Answer briefly and precisely. ");
        for (int i = 0; i < 40; i++)
        {
            sb.Append("Rule ").Append(i + 1).Append(": when the user asks about geography, prefer well-known facts, ")
              .Append("cite the continent, and keep each sentence under twenty words. ");
        }
        sb.Append("Tools: none are available in this session. ");
        return sb.ToString();
    }

    private static List<int> Greedy(ModelBase model, float[] logits, int n)
    {
        var output = new List<int>(n);
        for (int i = 0; i < n; i++)
        {
            if (i > 0) logits = model.Forward(new[] { output[^1] });
            int best = 0;
            for (int v = 1; v < logits.Length; v++)
                if (logits[v] > logits[best]) best = v;
            output.Add(best);
        }
        return output;
    }
}

[CollectionDefinition("PrefixCacheModelConformance", DisableParallelization = true)]
public sealed class PrefixCacheModelConformanceCollection { }
