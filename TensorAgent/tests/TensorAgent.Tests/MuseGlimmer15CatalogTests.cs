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

namespace TensorAgent.Tests;

/// <summary>Muse-Glimmer 1.5 30B: the files, revision and hashes of config/muse-glimmer-1.5-30b.json, on a 32 GB desktop.</summary>
public sealed class MuseGlimmer15CatalogTests
{
    private const string Id = "muse-glimmer-1.5-30b-q4k";

    private static CatalogModel Model => Assert.Single(ModelCatalog.BuiltIn, m => m.Id == Id);

    [Fact]
    public void TheEntryPinsTheSameFilesAsTheEnginePreset()
    {
        CatalogModel model = Model;
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "TensorSharp.slnx")))
            directory = directory.Parent;
        Assert.NotNull(directory);
        using JsonDocument receipt = JsonDocument.Parse(File.ReadAllText(
            Path.Combine(directory.FullName, "config", "regression", "source-pins.json")));
        JsonElement source = Assert.Single(receipt.RootElement.GetProperty("repositories").EnumerateArray(),
            entry => entry.GetProperty("config").GetString() == "config/muse-glimmer-1.5-30b.json");
        string root = $"https://huggingface.co/{source.GetProperty("repository").GetString()}/resolve/{source.GetProperty("revision").GetString()}/";
        JsonElement[] files = source.GetProperty("files").EnumerateArray().ToArray();
        Assert.Equal(files.Length, model.Files.Count());
        foreach (JsonElement expected in files)
        {
            string path = expected.GetProperty("path").GetString()!;
            CatalogFile file = Assert.Single(model.Files, f => f.FileName == path);
            Assert.Equal(root + path, file.Url);
            Assert.Equal(expected.GetProperty("size_bytes").GetInt64(), file.Bytes);
            Assert.Equal(expected.GetProperty("sha256").GetString(), file.Sha256);
        }
    }

    [Fact]
    public void OnlyTheWeightsAreRequired()
    {
        CatalogModel model = Model;
        Assert.False(model.Weights.Optional);
        Assert.True(model.Projector is { Optional: true });
        Assert.True(Assert.Single(model.Files, f => f.Role == CatalogFileRole.Draft).Optional);
        // The engine's own window for this drafter was the fastest measured, so the entry sets none.
        Assert.Null(model.DraftTuning);
    }

    [Fact]
    public void ItReadsPicturesAndVideoOnADesktop()
    {
        CatalogModel model = Model;
        Assert.Equal(CatalogFamily.MuseGlimmer, model.Family);
        Assert.Equal(CatalogArchitectureKind.Dense, model.Kind);
        Assert.Equal(CatalogModalities.Image | CatalogModalities.Video, model.Modalities);
        Assert.Equal(32, model.MinDeviceMemoryGB);
        Assert.True(model.LeanCaches);
        Assert.True(model.SupportsThinking);
        Assert.False(model.Experimental);
        Assert.Equal("Apache-2.0", model.License);
        // 13 full-attention layers x 2 KV heads x 128 x (K and V) x 2 bytes; the sliding-window layers do not grow.
        Assert.Equal(13 * 2 * 128 * 2 * 2, model.KvBytesPerToken);
    }

    /// <summary>The GGUF's general.sampling.*, and no repetition penalty where the engine would otherwise apply 1.1.</summary>
    [Fact]
    public void ItSamplesAsTheFileRecommends()
        => Assert.Equal(new CatalogSampling(1.0f, 64, 0.95f, 0.0f) { RepetitionPenalty = 1.0f }, Model.Sampling);

    [Fact]
    public void ItIsListedBesideTheFirstRelease()
    {
        Assert.Equal(ModelBrowser.FamilyId(ModelCatalog.Find("muse-glimmer-30b-q4kxl")!), ModelBrowser.FamilyId(Model));
        Assert.False(ModelCatalog.IsRetired(Id));
        Assert.Contains(ModelCatalog.ForDevice(32), m => m.Id == Id);
        Assert.DoesNotContain(ModelCatalog.ForDevice(24), m => m.Id == Id);
    }
}
