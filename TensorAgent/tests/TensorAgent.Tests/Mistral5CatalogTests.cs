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
/// Mistral 5 Nano (NemoChonk 95B-A7B) on a 48 GB Mac: config/mistral-5-nano.json's UD-IQ2_XXS file, projector and DFlash2
/// drafter, pinned by size and sha256.
/// </summary>
public sealed class Mistral5CatalogTests
{
    private const string Id = "mistral-5-nano-95b-a7b-iq2xxs";

    private static CatalogModel Model => Assert.Single(ModelCatalog.BuiltIn, m => m.Id == Id);

    /// <summary>The app and the engine preset move to a newer upload together: every file of config/mistral-5-nano.json is the
    /// entry's, at the same URL and hash, and the entry has no other.</summary>
    [Fact]
    public void ItsFilesAreTheEnginePresets()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "TensorSharp.slnx")))
            directory = directory.Parent;
        Assert.NotNull(directory);
        using JsonDocument preset = JsonDocument.Parse(
            File.ReadAllText(Path.Combine(directory.FullName, "config", "mistral-5-nano.json")),
            new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
        JsonElement root = preset.RootElement, variables = root.GetProperty("variables");
        string Url(JsonElement artifact) => Assert.Single(artifact.GetProperty("urls").EnumerateArray()).GetString()!
            .Replace("${repo}", variables.GetProperty("repo").GetString(), StringComparison.Ordinal)
            .Replace("${draftRepo}", variables.GetProperty("draftRepo").GetString(), StringComparison.Ordinal);
        JsonElement draft = root.GetProperty("draft-model");
        var expected = new[] { root.GetProperty("model"), root.GetProperty("mmproj"), draft }
            .Concat(draft.GetProperty("files").EnumerateArray())
            .Select(artifact => (Url(artifact), artifact.GetProperty("sha256").GetString()!));

        Assert.Equal(expected.Order(), Model.Files.Select(f => (f.Url, f.Sha256)).Order());
        Assert.Equal((26_760_020_512L, "UD-IQ2_XXS"), (Model.Weights.Bytes, Model.Quantization));
        Assert.True(Model.Projector is { FileName: "mmproj-BF16.gguf", Optional: true });
    }

    /// <summary>The drafter is published as safetensors, which the engine reads with the config.json beside it: it is installed, and
    /// given to the engine, once both files are there.</summary>
    [Fact]
    public void ItsDrafterIsInstalledOnceItsWeightsAndItsConfigurationAre()
    {
        CatalogFile[] files = Model.Files.Where(f => f.Role == CatalogFileRole.Draft).ToArray();
        Assert.Equal(2, files.Length);
        Assert.EndsWith(".safetensors", files[0].FileName);
        Assert.Equal("config.json", files[1].FileName);
        Assert.All(files, f => Assert.True(f.Optional));
        Assert.Null(Model.DraftTuning);

        string root = Path.Combine(Path.GetTempPath(), "tensoragent-mistral5-" + Guid.NewGuid().ToString("N"));
        try
        {
            var store = new ModelStore(root);
            void Install(CatalogFile file)
            {
                Directory.CreateDirectory(store.DirectoryFor(Model));
                using FileStream sparse = File.Create(store.PathFor(Model, file));
                sparse.SetLength(file.Bytes);
            }
            Assert.Null(store.CompanionPath(Model, CatalogFileRole.Draft));
            Install(files[0]);
            Assert.Null(store.CompanionPath(Model, CatalogFileRole.Draft));
            Assert.Equal(files[1].Bytes, store.RemainingBytes(Model, new[] { CatalogFileRole.Draft }) - Model.Weights.Bytes);
            Install(files[1]);
            Assert.Equal(store.PathFor(Model, files[0]), store.CompanionPath(Model, CatalogFileRole.Draft));
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Theory]
    [InlineData("q8_0")]
    [InlineData("q4_0")]
    public void ItsCacheStaysF16WhateverTheSettingSays(string chosen)
    {
        Assert.Equal("f16", Model.KvCacheDtype);
        Assert.Equal("f16", EngineMemoryPolicy.ResolveKvCacheDtype(Model, new AppSettings { KvCacheDtype = chosen }));
    }

    [Fact]
    public void ItIsADesktopEntryWhoseCacheGrowsInItsEightAttentionLayersAlone()
    {
        CatalogModel model = Model;
        Assert.Equal(CatalogFamily.Mistral5, model.Family);
        Assert.Equal(CatalogArchitectureKind.MixtureOfExperts, model.Kind);
        Assert.Equal(48, model.MinDeviceMemoryGB);
        Assert.Equal(0, model.WeightsPagedFromDiskBytes);
        Assert.Equal(32768, model.ContextLength);
        Assert.Equal(10_240, model.KvBytesPerToken);
        Assert.True(model.LeanCaches);
        Assert.False(model.Experimental);
        Assert.True(model.SupportsThinking);
        Assert.Equal(CatalogModalities.Image, model.Modalities);
        Assert.Equal("Mistral 5 Ecosystem Open-Weight License", model.License);
    }

    /// <summary>The model card's settings, which name no top-k and no repetition penalty: the engine's own defaults of 40 and 1.1
    /// must not stand in for them.</summary>
    [Fact]
    public void ItSamplesWithTheModelCardsSettings()
        => Assert.Equal(new CatalogSampling(1.0f, 0, 1.0f, 0.005f) { RepetitionPenalty = 1.0f }, Model.Sampling);

    [Fact]
    public void ItIsListedWithTheMistralModels()
    {
        Assert.Equal("mistral", ModelBrowser.FamilyId(Model));
        Assert.Equal("Mistral", ModelBrowser.FamilyName(Model));
        Assert.False(ModelCatalog.IsRetired(Id));
        Assert.Contains(ModelCatalog.ForDevice(48), m => m.Id == Id);
        Assert.DoesNotContain(ModelCatalog.ForDevice(32), m => m.Id == Id);
    }
}
