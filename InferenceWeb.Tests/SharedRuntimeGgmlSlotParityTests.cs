// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.GGML;

namespace InferenceWeb.Tests;

/// <summary>
/// Real two-device GGML slot parity, separate from the managed simulated-placement conformance suite.
/// Teacher-forced logits cover unequal prompts, three-slot decode, one lone slot plus a two-slot cohort,
/// return to three slots, invalid continuation rejection and release. This exercises device TP and slot
/// isolation directly; it does not test InferenceEngine admission or prove scheduler concurrency.
/// </summary>
public sealed class SharedRuntimeGgmlSlotParityTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-ggml-slot-parity-" + Guid.NewGuid().ToString("N"));
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public SharedRuntimeGgmlSlotParityTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("mistral3")]
    [InlineData("hunyuan-dense")]
    [InlineData("qwen3")]
    [InlineData("qwen3vl")]
    public void RealCudaTpSlotsMatchEachSequenceAlone(string family)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = Fixture(family);
        // Both arms use the same backend and TP placement. Compare logits with the existing GGML
        // slot-parity tolerance: batching can change floating-point product/reduction ordering.
        SlotParity.AssertBatchedSlotsMatchAlone(() => Create(family, path), 5e-3,
            $"{family} real ggml_cuda TP=2 F32 slots");
    }

    [GgmlTheory(BackendType.GgmlCuda, Devices = 2)]
    [InlineData("mistral3", false)]
    [InlineData("mistral3", true)]
    [InlineData("hunyuan-dense", false)]
    [InlineData("hunyuan-dense", true)]
    [InlineData("qwen3vl", false)]
    [InlineData("qwen3vl", true)]
    public void RealCudaTpSingletonLogitsSurviveAnotherRequestsForward(string family, bool captureFeatures)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        using var model = Create(family, Fixture(family));
        var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        Assert.True(runtime.HeadSplitByVocabulary, "exercise the shared vocabulary-shard join buffer");
        if (captureFeatures) runtime.CaptureLayersForTests = new[] { 0 };

        int[] firstPrompt = Enumerable.Range(0, 19).Select(i => 65 + (i * 7) % 50).ToArray();
        int[] laterPrompt = Enumerable.Range(0, 27).Select(i => 97 + (i * 5) % 26).ToArray();
        runtime.EnsureSequenceSlot("first", firstPrompt.Length + 2);
        runtime.EnsureSequenceSlot("later", laterPrompt.Length + 2);
        var first = new float[1][];
        var later = new float[1][];
        Assert.True(runtime.TryForwardUnified(new[] { "first" }, new[] { firstPrompt }, new[] { 0 }, first));
        Assert.Equal(model.Config.VocabSize, first[0].Length);
        float[] saved = (float[])first[0].Clone();

        // Keep the ORIGINAL returned array live, as SequenceState.LastLogits does until
        // sampling. Immediate cloning in a numerical-parity test cannot detect this alias.
        Assert.True(runtime.TryForwardUnified(new[] { "later" }, new[] { laterPrompt }, new[] { 0 }, later));
        Assert.NotSame(first[0], later[0]);
        Assert.Equal(saved, first[0]);

        // Teacher-forced decode checks the same ownership after a continuation. This is
        // exact array preservation, so the numerical tolerance of slot parity does not apply.
        Assert.True(runtime.TryForwardUnified(new[] { "first" }, new[] { new[] { 11 } }, new[] { firstPrompt.Length }, first));
        saved = (float[])first[0].Clone();
        Assert.True(runtime.TryForwardUnified(new[] { "later" }, new[] { new[] { 21 } }, new[] { laterPrompt.Length }, later));
        Assert.NotSame(first[0], later[0]);
        Assert.Equal(saved, first[0]);
    }

    private static ModelBase Create(string family, string path)
    {
        // A null group makes the GGML session create the real device group. Passing a
        // SimulatedDeviceGroup here would silently turn this into a different placement test.
        ModelBase model = family switch
        {
            "mistral3" => new Mistral3Model(path, BackendType.GgmlCuda, 2, null, 1),
            "hunyuan-dense" => new HunyuanDenseModel(path, BackendType.GgmlCuda, 2, null, 1),
            "qwen3" => new Qwen3Model(path, BackendType.GgmlCuda, 2, null, 1),
            "qwen3vl" => new Qwen3VLModel(path, BackendType.GgmlCuda, 2, null, 1),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
        try
        {
            Assert.Equal(BackendType.GgmlCuda, model.BackendSession.Backend);
            var group = Assert.IsType<GgmlTensorParallelGroup>(model.BackendSession.TensorParallelGroup);
            Assert.Equal(2, group.Degree);
            Assert.Equal(GgmlBackendType.Cuda, group.Context.BackendType);
            Assert.Equal(2, group.Context.DeviceIds.Distinct().Count());
            Assert.NotSame(group.GetAllocator(0), group.GetAllocator(1));
            Assert.True(Assert.IsAssignableFrom<StandardDecoderModel>(model).RunsRankGraphs,
                "the real GGML tensor-parallel rank-graph path must be active");
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private string Fixture(string family) => (family switch
    {
        "mistral3" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "mistral3", LayerCount = 6, KeyLength = 64,
        },
        "hunyuan-dense" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "hunyuan-dense", PreTokenizer = "hunyuan-dense", IncludeMistralControlTokens = false,
            IncludeQkNorms = true, RopeBase = 10000f, LayerCount = 6, KeyLength = 64,
        },
        "qwen3" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3", PreTokenizer = "qwen2", IncludeMistralControlTokens = false,
            IncludeQkNorms = true, RopeBase = 10000f, LayerCount = 6, KeyLength = 64,
        },
        "qwen3vl" => new DenseDecoderSyntheticModelBuilder
        {
            Architecture = "qwen3vlmoe", PreTokenizer = "qwen2", IncludeMistralControlTokens = false,
            IncludeQkNorms = true, RopeBase = 10000f, LayerCount = 6, KeyLength = 64, MoeExperts = 4, MoeTopK = 2,
        },
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    }).Write(Path.Combine(_dir, family + ".gguf"));
}
