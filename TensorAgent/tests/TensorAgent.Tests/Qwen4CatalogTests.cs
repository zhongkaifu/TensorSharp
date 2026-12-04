// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using TensorAgent.Core.Catalog;

namespace TensorAgent.Tests;

/// <summary>
/// Qwen4-35B-A3B on a 48 GB Mac: config/qwen4-35b-a3b.json's UD-Q4_K_XL shards and projector, pinned by size and
/// sha256 at unsloth/Qwen4-35B-A3B-GGUF 85a51187.
/// </summary>
public sealed class Qwen4CatalogTests
{
    private const string Id = "qwen4-35b-a3b-q4kxl";
    private const string Pin = "/resolve/85a51187d937d87d799be9a10fa30732ee31432c/";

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
                "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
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
        // The MTP head is inside the trunk, and the app speculates only with an entry's own draft file.
        Assert.DoesNotContain(model.Files, f => f.Role == CatalogFileRole.Draft);
        Assert.Null(model.DraftTuning);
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
