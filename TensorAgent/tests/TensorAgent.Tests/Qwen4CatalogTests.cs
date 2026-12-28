// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Text.Json;
using TensorAgent.Core.Catalog;
using TensorAgent.Core.Hosting;
using TensorAgent.Core.Settings;

namespace TensorAgent.Tests;

/// <summary>
/// Qwen4-35B-A3B on a 48 GB Mac: config/qwen4-35b-a3b.json's UD-Q4_K_XL shards and projector, pinned by size and
/// sha256 at unsloth/Qwen4-35B-A3B-GGUF 3260a77d.
/// </summary>
public sealed class Qwen4CatalogTests
{
    private const string Id = "qwen4-35b-a3b-q4kxl";
    private const string Pin = "/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/";

    private static CatalogModel Model => Assert.Single(ModelCatalog.BuiltIn, m => m.Id == Id);

    [Fact]
    public void TheEntryPinsTheConfigsTwoShardsAndProjector()
    {
        CatalogModel model = Model;
        Assert.Equal(CatalogFamily.Qwen4, model.Family);
        Assert.Equal(CatalogArchitectureKind.MixtureOfExperts, model.Kind);
        Assert.Equal("UD-Q4_K_XL", model.Quantization);

        CatalogFile[] weights = model.WeightFiles.ToArray();
        Assert.Equal(2, weights.Length);
        Assert.Equal(("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24_719_106_144L,
                "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
            (weights[0].FileName, weights[0].Bytes, weights[0].Sha256));
        Assert.Equal(("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11_520_258_240L,
                "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
            (weights[1].FileName, weights[1].Bytes, weights[1].Sha256));
        Assert.All(weights, w =>
        {
            Assert.Contains(Pin + "UD-Q4_K_XL/", w.Url);
            Assert.EndsWith("/" + w.FileName, w.Url);
            Assert.False(w.Optional);
        });

        CatalogFile projector = Assert.IsType<CatalogFile>(model.Projector);
        Assert.Equal(("mmproj-F16.gguf", 899_283_200L, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
            (projector.FileName, projector.Bytes, projector.Sha256));
        Assert.Contains(Pin + "mmproj-F16.gguf", projector.Url);
        Assert.True(projector.Optional);
    }

    /// <summary>The app and the engine preset move to a newer upload together: every file of
    /// config/qwen4-35b-a3b.json is the entry's, at the same URL and hash, and the entry has no other.</summary>
    [Fact]
    public void ItsFilesAreTheEnginePresets()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "TensorSharp.slnx")))
            directory = directory.Parent;
        Assert.NotNull(directory);
        using JsonDocument preset = JsonDocument.Parse(
            File.ReadAllText(Path.Combine(directory.FullName, "config", "qwen4-35b-a3b.json")),
            new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
        JsonElement root = preset.RootElement, variables = root.GetProperty("variables");
        string Url(JsonElement artifact) => Assert.Single(artifact.GetProperty("urls").EnumerateArray()).GetString()!
            .Replace("${repo}", variables.GetProperty("repo").GetString(), StringComparison.Ordinal)
            .Replace("${draftRepo}", variables.GetProperty("draftRepo").GetString(), StringComparison.Ordinal);
        JsonElement model = root.GetProperty("model");
        var expected = new[] { model, root.GetProperty("mmproj"), root.GetProperty("draft-model") }
            .Concat(model.GetProperty("files").EnumerateArray())
            .Select(artifact => (Url(artifact), artifact.GetProperty("sha256").GetString()!));

        Assert.Equal(expected.Order(), Model.Files.Select(f => (f.Url, f.Sha256)).Order());
    }

    /// <summary>The preset's drafter, with the engine's own choice of each window: a fixed gate would turn the
    /// measured-cost policy and prompt lookup off. The drafter earlier builds installed keeps speculating.</summary>
    [Fact]
    public void ItOffersThePresetsDFlash2CompanionAndLeavesTheWindowsToTheEngine()
    {
        CatalogModel model = Model;
        CatalogFile draft = Assert.Single(model.Files, f => f.Role == CatalogFileRole.Draft);
        Assert.Equal(("Qwen4-35B-A3B-DFlash2-Q8_0.gguf", 431_126_016L,
                "17c84eccc8a932aa29a80d9b7458d47d186b2ce22a796a35155a4701a9ad0d62"),
            (draft.FileName, draft.Bytes, draft.Sha256));
        Assert.Equal("https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF/resolve/7be07e1b0043b6de7365249638ff8444041f6c9c/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            draft.Url);
        Assert.True(draft.Optional);
        Assert.Equal(new CatalogEarlierRelease("dflash2-Qwen4-35B-A3B-Q8_0.gguf", 431_124_512L), Assert.Single(draft.Earlier));
        Assert.Null(model.DraftTuning);
    }

    /// <summary>The decode step's sparse-attention kernels read an f16 cache alone, so the app's default of a
    /// quantized one does not apply here.</summary>
    [Theory]
    [InlineData("q8_0")]
    [InlineData("q4_0")]
    public void ItsCacheStaysF16WhateverTheSettingSays(string chosen)
    {
        Assert.Equal("f16", Model.KvCacheDtype);
        Assert.Equal("f16", EngineMemoryPolicy.ResolveKvCacheDtype(Model, new AppSettings { KvCacheDtype = chosen }));
    }

    [Fact]
    public void ItIsADesktopEntryThatReadsTheNgramTableFromTheSsd()
    {
        CatalogModel model = Model;
        Assert.Equal(48, model.MinDeviceMemoryGB);
        // Exactly shard 2, the n-gram table: everything else is the trunk, which stays resident.
        Assert.Equal(model.WeightFiles.Last().Bytes, model.WeightsPagedFromDiskBytes);
        Assert.Equal(24_719_106_144L, model.ResidentWeightsBytes);
        Assert.Equal(32768, model.ContextLength);
        Assert.Equal(10 * 2 * 256 * 2 * 2, model.KvBytesPerToken);
        Assert.True(model.LeanCaches);
        Assert.False(model.Experimental);
        Assert.True(model.SupportsThinking);
        Assert.Equal(CatalogModalities.Image, model.Modalities);
        Assert.Equal("Apache-2.0", model.License);
    }

    /// <summary>The card's non-thinking settings (the app starts with thinking off) and its repetition penalty of 1.0,
    /// where the engine would otherwise apply 1.1.</summary>
    [Fact]
    public void ItSamplesWithTheModelCardsSettings()
    {
        Assert.Equal(new CatalogSampling(0.7f, 20, 0.8f, 0.0f) { RepetitionPenalty = 1.0f }, Model.Sampling);
    }

    [Fact]
    public void ItIsListedWithTheQwenModels()
    {
        Assert.Equal("qwen", ModelBrowser.FamilyId(Model));
        Assert.Equal("Qwen", ModelBrowser.FamilyName(Model));
        Assert.False(ModelCatalog.IsRetired(Id));
        Assert.Contains(ModelCatalog.ForDevice(48), m => m.Id == Id);
        Assert.DoesNotContain(ModelCatalog.ForDevice(32), m => m.Id == Id);
    }
}
