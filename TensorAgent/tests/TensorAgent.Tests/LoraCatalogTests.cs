// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Net;
using System.Security.Cryptography;
using System.Text.Json;
using TensorAgent.Core.Catalog;
using TensorAgent.Core.Downloads;
using TensorAgent.Core.Settings;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.WanVideo;
using TensorSharp.Runtime;

namespace TensorAgent.Tests;

/// <summary>
/// The LoRA plug-ins the app offers (<see cref="LoraCatalog"/>), the store that keeps them
/// (<see cref="LoraStore"/>) and the rules a choice obeys (<see cref="LoraSelection"/>).
/// </summary>
public sealed class LoraCatalogTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ta-lora-" + Guid.NewGuid().ToString("n"));

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { }
    }

    private static readonly JsonDocumentOptions Jsonc = new() { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true };

    private static string RepoRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !Directory.Exists(Path.Combine(directory.FullName, "config", "lora")))
            directory = directory.Parent;
        Assert.NotNull(directory);
        return directory!.FullName;
    }

    private static string EngineConfigPath(string id) => Path.Combine(RepoRoot(), "config", "lora", id + ".json");

    [Fact]
    public void EveryPlugInIsWellFormed()
    {
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (CatalogLora lora in LoraCatalog.BuiltIn)
        {
            Assert.True(ids.Add(lora.Id), $"duplicate id {lora.Id}");
            Assert.Matches("^[a-z0-9.-]+$", lora.Id);
            CatalogModel? model = ModelCatalog.Find(lora.BaseModelId);
            Assert.True(model is { Family: CatalogFamily.QwenImage or CatalogFamily.MiniMaxH3 or CatalogFamily.MiniMaxH3Image or CatalogFamily.Wan },
                $"{lora.Id}: the base model must be a Qwen-Image, MiniMax-H3, MiniMax-H3-Image or Wan entry");
            Assert.NotEmpty(lora.DisplayName);
            Assert.NotEmpty(lora.Purpose);
            Assert.NotEmpty(lora.License);
            Assert.EndsWith(".safetensors", lora.Weights.FileName);
            Assert.Equal(lora.Files.Count, lora.Files.Select(f => f.FileName).Distinct(StringComparer.OrdinalIgnoreCase).Count());
            foreach (LoraFile file in lora.Files)
            {
                Assert.False(file.FileName.Contains('/'), $"{lora.Id}: file names are bare ({file.FileName})");
                // Pinned to a commit, not a branch: a plug-in is small enough that its
                // publisher re-uploads it, and the hash below would then refuse the download.
                Assert.Matches("^https://huggingface\\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/.+$", file.Url);
                Assert.EndsWith("/" + file.FileName, file.Url);
                Assert.Matches("^[0-9a-f]{64}$", file.Sha256);
                Assert.True(file.Bytes > 1_000, $"{lora.Id}/{file.FileName}: {file.Bytes} bytes");
            }
            Assert.InRange(lora.DefaultStrength, LoraCatalog.MinStrength, LoraCatalog.MaxStrength);
            if (lora.Kind == LoraKind.Speed)
            {
                Assert.True(lora.Steps is > 0, $"{lora.Id}: a speed plug-in says its step count");
                Assert.True(lora.RecipeConfig is not null ^ lora.ConfigFile is not null,
                    $"{lora.Id}: a speed plug-in's schedule comes from exactly one config");
                Assert.False(lora.StrengthAdjustable);
            }
            else
            {
                Assert.Null(lora.Steps);
                Assert.Null(lora.RecipeConfig);
                Assert.Null(lora.ConfigFile);
                Assert.True(lora.StrengthAdjustable);
            }
            if (lora.ConfigFile is { } config)
                Assert.Contains(lora.Files, f => f.FileName == config);
            if (lora.RecipeConfig is not null)
                Assert.Contains("\"sampling\"", LoraCatalog.RecipeText(lora));
            // An entry with the distillation merged in is another of the same model's, distilled as the engine reads it.
            Assert.True(lora.Kind == LoraKind.Speed || lora.DistilledInto.Count == 0, $"{lora.Id}: only a speed plug-in is distilled into an entry");
            foreach (string id in lora.DistilledInto)
            {
                CatalogModel distilled = ModelCatalog.Find(id)!;
                Assert.Equal(model!.Family, distilled.Family);
                Assert.NotEqual(lora.BaseModelId, id);
                Assert.False(lora.AppliesTo(id), $"{lora.Id} is distilled into {id} already");
                if (distilled.Family == CatalogFamily.Wan)
                    Assert.Equal(lora.Steps, WanVideoModel.ParseDistilledSteps(distilled.Weights.FileName));
            }
            // Another adapter of the same plug-in: weights of its own among the files, and an embedded config of its own.
            Assert.Equal(lora.ExtraParts.Count, lora.ExtraParts.Select(p => p.WeightsFile).Distinct(StringComparer.OrdinalIgnoreCase).Count());
            foreach (LoraPart part in lora.ExtraParts)
            {
                Assert.Contains(lora.Files, f => f.FileName == part.WeightsFile);
                Assert.NotEqual(lora.Weights.FileName, part.WeightsFile);
                Assert.EndsWith(".safetensors", part.WeightsFile);
                Assert.NotEqual(lora.RecipeConfig, part.RecipeConfig);
                Assert.NotEmpty(LoraCatalog.RecipeText(part.RecipeConfig));
            }
        }
    }

    /// <summary>The adapters the engine is handed for a plug-in, each with the stem of its config in <c>config/lora/</c>:
    /// the first (its <see cref="CatalogLora.Weights"/>, under <see cref="CatalogLora.RecipeConfig"/> or, without one, its
    /// id), then each of its <see cref="CatalogLora.ExtraParts"/>.</summary>
    private static IEnumerable<(LoraFile Weights, string Config)> PartsOf(CatalogLora lora)
    {
        yield return (lora.Weights, lora.RecipeConfig is { } recipe ? Path.GetFileNameWithoutExtension(recipe) : lora.Id);
        foreach (LoraPart part in lora.ExtraParts)
            yield return (lora.Files.Single(f => f.FileName == part.WeightsFile), Path.GetFileNameWithoutExtension(part.RecipeConfig));
    }

    /// <summary>
    /// The engine's plug-in configs the app deliberately does not offer, and why. Every other config in
    /// <c>config/lora/</c> is a catalog entry; a new config has to be added to one list or the other.
    /// MiniMax-H3-Image follows decision D7 (2026-11-19): the app offers the linoyts pDMD 2-step speed plug-in only.
    /// </summary>
    private static readonly IReadOnlyDictionary<string, string> ConfigsTheAppDoesNotOffer = new Dictionary<string, string>
    {
        ["minimax-h3-image-pdmd-2step-comfy"] =
            "akhaliq's ComfyUI-format conversion of a different pDMD training: on the official stack its pictures carry a fine " +
            "mesh pattern, and the app's speed plug-in is linoyts' (minimax-h3-image-pdmd-2step); kept for ComfyUI parity on the CLI and server",
        ["minimax-h3-image-seedreamstyle"] =
            "a style adapter the CLI and server validated (row parity, a perf arm) but D7 leaves out of the app, which offers pDMD only",
    };

    /// <summary>
    /// The app offers exactly the plug-ins the engine ships configs for, at the same files:
    /// the CLI and server read <c>config/lora/</c>, and a plug-in that answered differently in
    /// the app would be a second, unvalidated recipe. Both directions are checked, for every
    /// adapter of a plug-in the engine takes as several (Wan 2.2 A14B's Lightning pair).
    /// </summary>
    [Fact]
    public void EachPlugInIsTheEnginesOwnConfigAndEveryConfigIsOfferedOrListedAsNot()
    {
        string[] configs = Directory.GetFiles(Path.Combine(RepoRoot(), "config", "lora"), "*.json")
            .Select(Path.GetFileNameWithoutExtension).OrderBy(id => id, StringComparer.Ordinal).ToArray()!;
        Assert.All(ConfigsTheAppDoesNotOffer, p =>
        {
            Assert.Contains(p.Key, configs);
            Assert.Null(LoraCatalog.Find(p.Key));
            Assert.False(string.IsNullOrWhiteSpace(p.Value));
        });
        Assert.Equal(configs.Except(ConfigsTheAppDoesNotOffer.Keys),
            LoraCatalog.BuiltIn.SelectMany(PartsOf).Select(p => p.Config).OrderBy(id => id, StringComparer.Ordinal));

        foreach (CatalogLora lora in LoraCatalog.BuiltIn)
        {
            var parts = PartsOf(lora).ToList();
            // The id is the config's stem; a plug-in of several adapters names each config after itself.
            if (parts.Count == 1)
                Assert.Equal(lora.Id, parts[0].Config);
            else
                Assert.All(parts, p => Assert.StartsWith(lora.Id + "-", p.Config));
            for (int i = 0; i < parts.Count; i++)
            {
                (LoraFile file, string stem) = parts[i];
                using JsonDocument document = JsonDocument.Parse(File.ReadAllText(EngineConfigPath(stem)), Jsonc);
                JsonElement root = document.RootElement;
                Assert.Equal(ModelCatalog.Find(lora.BaseModelId)!.Family switch
                    {
                        CatalogFamily.MiniMaxH3 => LoraCliFlags.MiniMaxH3PluginType,
                        CatalogFamily.MiniMaxH3Image => LoraCliFlags.MiniMaxH3ImagePluginType,
                        CatalogFamily.Wan => LoraCliFlags.WanPluginType,
                        _ => LoraCliFlags.QwenImagePluginType,
                    },
                    root.GetProperty("type").GetString());

                JsonElement weights = root.GetProperty("weights");
                Assert.Equal(file.Url, weights.GetProperty("urls")[0].GetString());
                Assert.Equal(file.Sha256, weights.GetProperty("sha256").GetString());
                Assert.EndsWith("/" + file.FileName, weights.GetProperty("path").GetString());

                float scale = root.TryGetProperty("scale", out JsonElement s) ? s.GetSingle() : 1f;
                Assert.Equal(scale, lora.DefaultStrength);

                bool forwards = root.TryGetProperty("config", out JsonElement forwarded);
                bool samples = root.TryGetProperty("sampling", out JsonElement sampling);
                Assert.Equal(forwards || samples, lora.Kind == LoraKind.Speed);
                if (samples)
                {
                    Assert.Equal(stem + ".json", i == 0 ? lora.RecipeConfig : lora.ExtraParts[i - 1].RecipeConfig);
                    Assert.Equal(sampling.GetProperty("steps").GetInt32(), lora.Steps);
                    // A floor of its own is the config's, the same number.
                    Assert.Equal(sampling.TryGetProperty("min_generation_area", out JsonElement floor) ? floor.GetInt64() : null,
                        lora.MinGenerationArea);
                    // What the engine is handed is the repository's file itself, byte for byte.
                    Assert.Equal(File.ReadAllText(EngineConfigPath(stem)), LoraCatalog.RecipeText(stem + ".json"));
                }
                if (forwards)
                {
                    Assert.Equal(0, i);
                    LoraFile config = Assert.Single(lora.Files, f => f.FileName == lora.ConfigFile);
                    Assert.Equal(config.Url, forwarded.GetProperty("urls")[0].GetString());
                    Assert.Equal(config.Sha256, forwarded.GetProperty("sha256").GetString());
                }
            }
        }
    }

    [Fact]
    public void ThePlugInsAreOfferedOnlyWhereTheirModelIs()
    {
        string[] bases = { LoraCatalog.QwenImage, LoraCatalog.MiniMaxH3Keyframes, LoraCatalog.MiniMaxH3Image, LoraCatalog.WanTi2v, LoraCatalog.WanI2vA14b };
        Assert.All(LoraCatalog.BuiltIn, l => Assert.Contains(l.BaseModelId, bases));
        Assert.Equal(14, LoraCatalog.For(LoraCatalog.QwenImage).Count);
        Assert.Equal(new[] { H3Turbo8, H3Turbo4 }, LoraCatalog.For(LoraCatalog.MiniMaxH3Keyframes).Select(l => l.Id));
        Assert.Equal(new[] { Pdmd }, LoraCatalog.For(LoraCatalog.MiniMaxH3Image).Select(l => l.Id));
        Assert.Equal(new[] { WanTurbo }, LoraCatalog.For(LoraCatalog.WanTi2v).Select(l => l.Id));
        Assert.Equal(new[] { WanLightning }, LoraCatalog.For(LoraCatalog.WanI2vA14b).Select(l => l.Id));
        Assert.Equal(LoraCatalog.BuiltIn.Count, bases.Sum(id => LoraCatalog.For(id).Count));
        Assert.Empty(LoraCatalog.For("gemma-4-e2b-q8"));
        // No phone or tablet reaches the image or video models' tiers, so none is offered a plug-in.
        Assert.DoesNotContain(ModelCatalog.ForDevice(16), m => m.Id == LoraCatalog.QwenImage);
        Assert.All(LoraCatalog.QwenImageTurbo, id => Assert.DoesNotContain(ModelCatalog.ForDevice(16), m => m.Id == id));
        Assert.DoesNotContain(ModelCatalog.ForDevice(16), m => m.Id == LoraCatalog.MiniMaxH3Keyframes);
    }

    /// <summary>
    /// Qwen-Image 2.1 Turbo is step-distilled already, and the engine refuses a plug-in that
    /// brings a second schedule: no speed plug-in applies to a Turbo entry. A plug-in reaches a
    /// Turbo entry only by naming it (<see cref="CatalogLora.AlsoFor"/>). These planner checks
    /// cover both quantizations; real-image validation is separately recorded in the model doc.
    /// </summary>
    [Fact]
    public void ATurboEntryOffersCompatibleAdaptersWithoutASecondSchedule()
    {
        string[] turbos = ModelCatalog.BuiltIn
            .Where(m => m.Family == CatalogFamily.QwenImage && m.ImageVariant == QwenImageVariant.Turbo).Select(m => m.Id).ToArray();
        Assert.Equal(turbos, LoraCatalog.QwenImageTurbo);
        foreach (CatalogLora lora in LoraCatalog.BuiltIn)
        {
            // Another quantization of the same MiniMax-H3-Image checkpoint is the one other entry a plug-in names.
            foreach (string id in lora.AlsoFor)
                Assert.Contains(id, lora.BaseModelId == LoraCatalog.MiniMaxH3Image ? new[] { LoraCatalog.MiniMaxH3ImageQ8 } : turbos);
            if (lora.Kind == LoraKind.Speed || lora.NeedsModelSteps)
                Assert.All(turbos, id => Assert.False(lora.AppliesTo(id), $"{lora.Id} must not apply to {id}"));
        }
        foreach (string id in turbos)
        {
            Assert.Equal(new[] { Film, Grain, Casual, Voxel }, LoraCatalog.For(id).Select(l => l.Id));
            // What the LoRA sheet lists while that entry is loaded.
            Assert.Equal(new[] { Film, Grain, Casual, Voxel }, LoraCatalog.Offered(ModelCatalog.Find(id), ModelCatalog.BuiltIn).Select(l => l.Id));
        }
        // The base model: every plug-in of its own. A chat model or nothing loaded: every plug-in
        // of an offered model.
        Assert.Equal(LoraCatalog.For(LoraCatalog.QwenImage), LoraCatalog.Offered(ModelCatalog.Find(LoraCatalog.QwenImage), ModelCatalog.BuiltIn));
        Assert.Equal(LoraCatalog.BuiltIn, LoraCatalog.Offered(ModelCatalog.Find("gemma-4-e2b-q8"), ModelCatalog.BuiltIn));
        Assert.Equal(LoraCatalog.BuiltIn, LoraCatalog.Offered(null, ModelCatalog.BuiltIn));
        Assert.Empty(LoraCatalog.Offered(null, ModelCatalog.ForDevice(16)));
    }

    [Fact]
    public void ATurboPictureLeavesTheSpeedPlugInOutAndSaysWhy()
    {
        LoraStore store = StoreWith(Viggle, Film, Grain);
        string turbo = LoraCatalog.QwenImageTurbo[0];

        LoraPlan plan = LoraSelection.Plan(
            new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Film, 0.7f) }, turbo, store, editing: false, out string? error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Film Stills" }, plan.Names);
        Assert.Equal(new float?[] { 0.7f }, plan.Specs.Select(s => s.Scale));
        Assert.Equal("Viggle Turbo sits out: Qwen-Image 2.1 Turbo is step-distilled already", plan.SatOut);

        // Alone, the speed plug-in leaves nothing to apply, and the plan still says why.
        plan = LoraSelection.Plan(new[] { new ImageLoraChoice(Viggle, 1f) }, turbo, store, editing: false, out error)!;
        Assert.Null(error);
        Assert.Empty(plan.Specs);
        Assert.Equal("Viggle Turbo sits out: Qwen-Image 2.1 Turbo is step-distilled already", plan.SatOut);

        // The base model takes the same choice whole.
        Assert.Equal(new[] { "Viggle Turbo", "Film Stills" },
            LoraSelection.Plan(new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Film, 0.7f) },
                LoraCatalog.QwenImage, store, editing: false, out _)!.Names);
    }

    [Theory]
    [InlineData("qwen-image-2.1-turbo-q5ks")]
    [InlineData("qwen-image-2.1-turbo-q8-0")]
    public void NewTurboAdaptersKeepTheirStrengthsAndVoxelRequiresAPhoto(string modelId)
    {
        LoraStore store = StoreWith(Casual, Voxel);
        var choices = new[] { new ImageLoraChoice(Casual, 0.8f), new ImageLoraChoice(Voxel, 1f) };

        LoraPlan picture = LoraSelection.Plan(choices, modelId, store, editing: false, out string? error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Casual Phone Photo" }, picture.Names);
        Assert.Equal(0.8f, Assert.Single(picture.Specs).Scale);

        LoraPlan edit = LoraSelection.Plan(choices, modelId, store, editing: true, out error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Casual Phone Photo", "Voxel Style" }, edit.Names);
        Assert.Equal(new float?[] { 0.8f, 1f }, edit.Specs.Select(s => s.Scale));
        // Style/edit adapters must never override official Turbo's own eight-step schedule.
        Assert.All(edit.Specs, spec => Assert.Null(spec.ConfigPath));
        Assert.Equal("lbxstyle", LoraCatalog.Find(Casual)!.Trigger);
        Assert.Equal("Transform the image into a voxel style", LoraCatalog.Find(Voxel)!.Trigger);
    }

    [Fact]
    public void ATurboPictureNamesEveryChosenPlugInNotValidatedThere()
    {
        // Turned on while the base model was loaded, then the Turbo entry: the sheet no longer
        // lists them, and the picture is made without them, so the plan says why for each.
        const string detail = "qwen-image-2.1-detail-enhancer";
        const string remover = "qwen-image-2.1-object-remover";
        LoraStore store = StoreWith(Viggle, Film, detail, remover);
        var choices = new[]
        {
            new ImageLoraChoice(detail, 0.8f), new ImageLoraChoice(Viggle, 1f),
            new ImageLoraChoice(Film, 0.7f), new ImageLoraChoice(remover, 1f),
        };

        LoraPlan plan = LoraSelection.Plan(choices, LoraCatalog.QwenImageTurbo[1], store, editing: true, out string? error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Film Stills" }, plan.Names);
        Assert.Equal("Detail Enhancer sits out: not validated on Qwen-Image 2.1 Turbo; " +
            "Viggle Turbo sits out: Qwen-Image 2.1 Turbo is step-distilled already; " +
            "Object Remover sits out: not validated on Qwen-Image 2.1 Turbo", plan.SatOut);

        // Nothing left to apply: still said.
        plan = LoraSelection.Plan(new[] { new ImageLoraChoice(detail, 0.8f) }, LoraCatalog.QwenImageTurbo[0], store, editing: false, out _)!;
        Assert.Empty(plan.Specs);
        Assert.Equal("Detail Enhancer sits out: not validated on Qwen-Image 2.1 Turbo", plan.SatOut);

        // A model that makes no pictures has no plug-ins to name.
        Assert.Same(LoraPlan.None, LoraSelection.Plan(choices, "gemma-4-e2b-q8", store, editing: true, out _));
    }

    // ---- MiniMax-H3 Turbo ----------------------------------------------------------------

    private const string H3Turbo8 = "minimax-h3-fl2v-turbo-8step";
    private const string Pdmd = "minimax-h3-image-pdmd-2step";

    /// <summary>
    /// MiniMax-H3-Image's one plug-in in the app (decision D7): linoyts' pDMD 2-step, pinned to the file the engine's
    /// config names, offered on both MiniMax-H3-Image entries and nowhere else, carrying the config's floor so a picture
    /// made with it asks for the 1 MP it was distilled at rather than the model's 2048 x 2048.
    /// </summary>
    [Fact]
    public void ThePdmdPlugInIsPinnedOfferedOnBothMiniMaxH3ImageEntriesAndLowersTheTurnArea()
    {
        CatalogLora lora = LoraCatalog.Find(Pdmd)!;
        Assert.Equal(LoraCatalog.MiniMaxH3Image, lora.BaseModelId);
        Assert.Equal(new[] { LoraCatalog.MiniMaxH3ImageQ8 }, lora.AlsoFor);
        Assert.Equal(LoraKind.Speed, lora.Kind);
        Assert.Equal(2, lora.Steps);
        Assert.False(lora.StrengthAdjustable);
        Assert.Equal("MiniMax-H3-Image Community License", lora.License);
        LoraFile weights = Assert.Single(lora.Files);
        Assert.Equal("pytorch_lora_weights.safetensors", weights.FileName);
        Assert.Equal(1_383_680_256, weights.Bytes);
        Assert.Equal("c0a88d9c1de401e50894424a6b9a73e46b4f0d977e181e48642fdcfe98ede435", weights.Sha256);
        Assert.Equal("https://huggingface.co/linoyts/MiniMax-H3-Image-pDMD-2steps/resolve/c07d96e5635311ed007d44654c2f98cc8d6e0a1e/pytorch_lora_weights.safetensors",
            weights.Url);

        var config = TensorSharp.Models.MiniMaxH3Image.MiniMaxH3ImageLoraConfig.Load(EngineConfigPath(Pdmd));
        Assert.Equal(weights.FileName, config.WeightsFileName);
        Assert.Equal(2, config.Contract.Steps);
        Assert.Equal(config.Contract.MinGenerationArea, lora.MinGenerationArea);

        foreach (CatalogModel model in ModelCatalog.BuiltIn)
        {
            bool h3Image = model.Family == CatalogFamily.MiniMaxH3Image;
            Assert.Equal(h3Image, lora.AppliesTo(model.Id));
            // The sheet lists a loaded image or video model's own plug-ins; with a chat model it lists every offered one.
            if (model.IsImageGenerator || model.IsVideoGenerator)
                Assert.Equal(h3Image, LoraCatalog.Offered(model, ModelCatalog.BuiltIn).Any(l => l.Id == Pdmd));
        }

        LoraStore store = StoreWith(Pdmd);
        foreach (string id in new[] { LoraCatalog.MiniMaxH3Image, LoraCatalog.MiniMaxH3ImageQ8 })
        {
            LoraPlan plan = LoraSelection.Plan(new[] { new ImageLoraChoice(Pdmd, 1f) }, id, store, editing: false, out string? error)!;
            Assert.Null(error);
            Assert.Equal(new[] { "pDMD 2-Step" }, plan.Names);
            Assert.Equal(1024, plan.MinGenerationArea);
            Assert.Equal(TensorAgent.Core.Hosting.ImageTurns.DefaultTargetArea, TensorAgent.Core.Hosting.ImageTurns.TurnArea(plan.MinGenerationArea!.Value));
        }
        // Without it the turn keeps the model's floor; other plug-ins declare none.
        Assert.Null(LoraSelection.Plan(Array.Empty<ImageLoraChoice>(), LoraCatalog.MiniMaxH3Image, store, editing: false, out _)!.MinGenerationArea);
        Assert.All(LoraCatalog.BuiltIn.Where(l => l.Id != Pdmd), l => Assert.Null(l.MinGenerationArea));
    }
    private const string H3Turbo4 = "minimax-h3-fl2v-turbo-4step";
    private const string RetiredH3ReferencesEntry = "minimax-h3-ref2va-q4k";

    /// <summary>
    /// The two MiniMax-H3 Turbo plug-ins, pinned to the bytes verified on 2026-10-16 (a
    /// <c>shasum -a 256</c> of the downloaded files matched these), and the engine's own
    /// config for each: the app hands that config over as the plug-in's, so its weights must be
    /// the file it names (the engine ties them by file name) and its step count the one the
    /// sheet shows. The schedule is the config's: the catalog only repeats its steps.
    /// </summary>
    [Theory]
    [InlineData(H3Turbo8, "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors",
        "9b0efe3613b43a84e30febaa43af27432ea9d0711eac7bba904b2556b175f6d4", 8)]
    [InlineData(H3Turbo4, "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors",
        "c3d4a2cf618efea71b9e21a4baaa12d412f1eb6c2b6f86efacaf0ebb6814b689", 4)]
    public void TheMiniMaxH3TurboPlugInsArePinnedAndCarryTheEnginesRecipe(string id, string file, string sha256, int steps)
    {
        CatalogLora lora = LoraCatalog.Find(id)!;
        Assert.Equal(LoraCatalog.MiniMaxH3Keyframes, lora.BaseModelId);
        Assert.Empty(lora.AlsoFor);
        Assert.Equal(LoraKind.Speed, lora.Kind);
        Assert.Equal(steps, lora.Steps);
        Assert.Equal(1f, lora.DefaultStrength);
        Assert.False(lora.StrengthAdjustable);
        Assert.Equal("Apache-2.0", lora.License);
        Assert.Equal(id + ".json", lora.RecipeConfig);
        Assert.Null(lora.ConfigFile);
        LoraFile weights = Assert.Single(lora.Files);
        Assert.Equal(file, weights.FileName);
        Assert.Equal(1_383_677_808, weights.Bytes);
        Assert.Equal(sha256, weights.Sha256);
        Assert.Equal($"https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/a29e57d195f80ead07c89f89e55ecf2911e893c5/{file}", weights.Url);

        MiniMaxH3LoraConfig config = MiniMaxH3LoraConfig.Load(EngineConfigPath(id));
        Assert.Equal(file, config.WeightsFileName);
        Assert.Equal(MiniMaxH3Partition.FirstLastFrame, config.Partition);
        Assert.Equal(steps, config.Recipe.Steps);
        Assert.Equal(lora.DefaultStrength, config.Scale ?? 1f);
    }

    /// <summary>
    /// The Turbo plug-ins are offered on MiniMax-H3's unified catalog row, whose primary FL2VA
    /// denoiser they target; the retired Ref2VA row is no longer in the catalog.
    /// </summary>
    [Fact]
    public void TheTurboPlugInsAreOfferedOnTheUnifiedMiniMaxH3Entry()
    {
        Assert.Equal(new[] { H3Turbo8, H3Turbo4 },
            LoraCatalog.Offered(ModelCatalog.Find(LoraCatalog.MiniMaxH3Keyframes), ModelCatalog.BuiltIn).Select(l => l.Id));
        Assert.Null(ModelCatalog.Find(RetiredH3ReferencesEntry));
        Assert.Empty(LoraCatalog.Offered(ModelCatalog.Find("ltx-2.5-distilled-q4kxl"), ModelCatalog.BuiltIn));
        Assert.DoesNotContain(LoraCatalog.Offered(ModelCatalog.Find(LoraCatalog.QwenImage), ModelCatalog.BuiltIn), l => l.Id.StartsWith("minimax-h3", StringComparison.Ordinal));
        Assert.All(new[] { H3Turbo8, H3Turbo4 }, id =>
        {
            CatalogLora lora = LoraCatalog.Find(id)!;
            Assert.False(lora.AppliesTo(RetiredH3ReferencesEntry));
            Assert.False(lora.AppliesTo(LoraCatalog.QwenImage));
        });
    }

    /// <summary>
    /// One speed plug-in per model: two schedules can only conflict on a model that takes
    /// both. Viggle Turbo (Qwen-Image) and a MiniMax-H3 Turbo are both on at once, each for its
    /// own model's work; the two MiniMax-H3 ones are not.
    /// </summary>
    [Fact]
    public void OnlySpeedPlugInsForTheSameModelExcludeEachOther()
    {
        LoraStore store = StoreWith(Viggle, Pruna, H3Turbo8, H3Turbo4);
        var none = Array.Empty<ImageLoraChoice>();

        Assert.Equal(new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(H3Turbo8, 1f) },
            LoraSelection.Validate(new ImageLoraChoice[] { new(Viggle, 0.4f), new(H3Turbo8, 0.3f) }, none, store, out string? error));
        Assert.Null(error);

        Assert.Null(LoraSelection.Validate(new ImageLoraChoice[] { new(H3Turbo8, 1f), new(H3Turbo4, 1f) }, none, store, out error));
        Assert.Equal("LightX2V Turbo 8-Step and LightX2V Turbo 4-Step both set the number of steps; use one of them.", error);
        Assert.Null(LoraSelection.Validate(new ImageLoraChoice[] { new(Viggle, 1f), new(H3Turbo4, 1f), new(Pruna, 1f) }, none, store, out error));
        Assert.Equal("Viggle Turbo and Pruna 8-Step both set the number of steps; use one of them.", error);

        Assert.True(LoraSelection.ShareAModel(LoraCatalog.Find(H3Turbo8)!, LoraCatalog.Find(H3Turbo4)!));
        Assert.False(LoraSelection.ShareAModel(LoraCatalog.Find(Viggle)!, LoraCatalog.Find(H3Turbo8)!));
    }

    /// <summary>
    /// What a clip is made with, from one choice that holds both families' plug-ins. The
    /// MiniMax-H3 entry takes its FL2VA Turbo and names nothing it skips from Qwen-Image; LTX
    /// and Qwen-Image never name a MiniMax-H3 plug-in. Two H3 speed plug-ins saved by hand, or
    /// one whose files have gone, refuse the clip.
    /// </summary>
    [Fact]
    public void AClipIsPlannedFromTheChoiceForItsOwnModel()
    {
        LoraStore store = StoreWith(Viggle, Film, H3Turbo8, H3Turbo4);
        var choices = new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Film, 0.7f), new ImageLoraChoice(H3Turbo8, 0.2f) };

        LoraPlan clip = LoraSelection.Plan(choices, LoraCatalog.MiniMaxH3Keyframes, store, editing: false, out string? error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "LightX2V Turbo 8-Step" }, clip.Names);
        Assert.Null(clip.SatOut);
        LoraSpec spec = Assert.Single(clip.Specs);
        // Strength 1, whatever was saved; the weights and, as their config, the engine's own plug-in.
        Assert.Equal(1f, spec.Scale);
        Assert.Equal(store.PathFor(LoraCatalog.Find(H3Turbo8)!, LoraCatalog.Find(H3Turbo8)!.Weights), spec.Path);
        Assert.Equal(LoraCatalog.RecipeText(LoraCatalog.Find(H3Turbo8)!), File.ReadAllText(spec.ConfigPath!));
        // The form the engine is handed is one it accepts: the config ties these weights, by file name.
        MiniMaxH3SamplingRecipe recipe = MiniMaxH3LoraConfig.RecipeFor(clip.Specs, MiniMaxH3Partition.FirstLastFrame);
        Assert.Equal(8, recipe.Steps);
        Assert.Equal(LoraCliFlags.MiniMaxH3PluginType, LoraCliFlags.DeclaredPluginType(spec));

        LoraPlan references = LoraSelection.Plan(choices, RetiredH3ReferencesEntry, store, editing: false, out error)!;
        Assert.Null(error);
        Assert.Same(LoraPlan.None, references);

        Assert.Same(LoraPlan.None, LoraSelection.Plan(choices, "ltx-2.5-distilled-q4kxl", store, editing: false, out _));
        LoraPlan picture = LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: false, out _)!;
        Assert.Equal(new[] { "Viggle Turbo", "Film Stills" }, picture.Names);
        Assert.Null(picture.SatOut);
        Assert.Equal("Viggle Turbo sits out: Qwen-Image 2.1 Turbo is step-distilled already",
            LoraSelection.Plan(choices, LoraCatalog.QwenImageTurbo[0], store, editing: false, out _)!.SatOut);

        Assert.Null(LoraSelection.Plan(new[] { new ImageLoraChoice(H3Turbo8, 1f), new ImageLoraChoice(H3Turbo4, 1f) },
            LoraCatalog.MiniMaxH3Keyframes, store, editing: false, out error));
        Assert.Contains("both set the number of steps", error);
        store.Delete(LoraCatalog.Find(H3Turbo4)!);
        Assert.Null(LoraSelection.Plan(new[] { new ImageLoraChoice(H3Turbo4, 1f) },
            LoraCatalog.MiniMaxH3Keyframes, store, editing: false, out error));
        Assert.Equal("LightX2V Turbo 4-Step is turned on but its files are missing. Download it again under LoRAs, or turn it off.", error);
    }

    private const string WanTurbo = "wan-2.2-ti2v-5b-turbo";
    private const string WanLightning = "wan-2.2-i2v-a14b-lightning";

    /// <summary>
    /// Wan 2.2's speed plug-ins: Turbo on the base TI2V 5B checkpoint and Lightning on the base I2V A14B pair, offered only
    /// there (the step-distilled entries and the other Wan checkpoints take none). Lightning is one choice the engine is
    /// handed as two adapters, the high-noise expert's then the low-noise one's, each with the config that names its
    /// expert; both carry the 4-step recipe. The two never share a model, so both can be on.
    /// </summary>
    [Fact]
    public void TheWanSpeedPlugInsAreOfferedOnTheBaseCheckpointsAndLightningIsHandedAsBothExperts()
    {
        Assert.Equal(new[] { WanTurbo }, LoraCatalog.Offered(ModelCatalog.Find(LoraCatalog.WanTi2v), ModelCatalog.BuiltIn).Select(l => l.Id));
        Assert.Equal(new[] { WanLightning }, LoraCatalog.Offered(ModelCatalog.Find(LoraCatalog.WanI2vA14b), ModelCatalog.BuiltIn).Select(l => l.Id));
        foreach (CatalogModel wan in ModelCatalog.BuiltIn.Where(m => m.Family == CatalogFamily.Wan
                     && m.Id is not (LoraCatalog.WanTi2v or LoraCatalog.WanI2vA14b)))
            Assert.Empty(LoraCatalog.Offered(wan, ModelCatalog.BuiltIn));
        Assert.Equal(4, WanVideoModel.ParseDistilledSteps(ModelCatalog.Find("wan2.2-ti2v-5b-turbo-q8")!.Weights.FileName));
        Assert.Equal(4, WanVideoModel.ParseDistilledSteps(ModelCatalog.Find("wan2.2-i2v-a14b-lightx2v-q4km")!.Weights.FileName));
        Assert.Equal(0, WanVideoModel.ParseDistilledSteps(ModelCatalog.Find(LoraCatalog.WanTi2v)!.Weights.FileName));
        Assert.Equal(0, WanVideoModel.ParseDistilledSteps(ModelCatalog.Find(LoraCatalog.WanI2vA14b)!.Weights.FileName));

        LoraStore store = StoreWith(WanTurbo, WanLightning, Viggle);
        var choices = new[] { new ImageLoraChoice(WanTurbo, 0.3f), new ImageLoraChoice(WanLightning, 0.6f), new ImageLoraChoice(Viggle, 1f) };
        Assert.Equal(choices.Select(c => new ImageLoraChoice(c.Id, 1f)),
            LoraSelection.Validate(choices, Array.Empty<ImageLoraChoice>(), store, out string? error));
        Assert.Null(error);
        Assert.False(LoraSelection.ShareAModel(LoraCatalog.Find(WanTurbo)!, LoraCatalog.Find(WanLightning)!));

        LoraPlan ti2v = LoraSelection.Plan(choices, LoraCatalog.WanTi2v, store, editing: false, out error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Turbo 4-Step" }, ti2v.Names);
        Assert.Equal("Lightning 4-Step sits out: made for Wan 2.2 I2V A14B", ti2v.SatOut);
        LoraSpec turbo = Assert.Single(ti2v.Specs);
        CatalogLora turboLora = LoraCatalog.Find(WanTurbo)!;
        Assert.Equal(store.PathFor(turboLora, turboLora.Weights), turbo.Path);
        Assert.Equal(1f, turbo.Scale);
        Assert.Equal(LoraCatalog.RecipeText(turboLora), File.ReadAllText(turbo.ConfigPath!));
        Assert.Equal(new WanLoraConfig(turboLora.Weights.FileName, 4, null, 1f), WanLoraConfig.Load(turbo.ConfigPath!));

        LoraPlan a14b = LoraSelection.Plan(choices, LoraCatalog.WanI2vA14b, store, editing: false, out error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Lightning 4-Step" }, a14b.Names);
        Assert.Equal("Turbo 4-Step sits out: made for Wan 2.2 TI2V 5B", a14b.SatOut);
        CatalogLora lightning = LoraCatalog.Find(WanLightning)!;
        Assert.Equal(new[] { "high_noise_model.safetensors", "low_noise_model.safetensors" }, lightning.Files.Select(f => f.FileName));
        Assert.Equal(2, a14b.Specs.Count);
        for (int expert = 0; expert < 2; expert++)
        {
            LoraSpec half = a14b.Specs[expert];
            Assert.Equal(store.PathFor(lightning, lightning.Files[expert]), half.Path);
            Assert.Equal(1f, half.Scale);
            Assert.Equal(LoraCliFlags.WanPluginType, LoraCliFlags.DeclaredPluginType(half));
            // The engine reads each half's expert and recipe from the config beside it.
            Assert.Equal(new WanLoraConfig(lightning.Files[expert].FileName, 4, expert, 1f), WanLoraConfig.Load(half.ConfigPath!));
        }
        Assert.NotEqual(a14b.Specs[0].ConfigPath, a14b.Specs[1].ConfigPath);
        // The form the engine is handed is one it takes as it is: absolute paths, nothing to expand.
        Assert.Equal(a14b.Specs, LoraCliFlags.Resolve(a14b.Specs));

        // A step-distilled entry has nothing for a speed plug-in to add; the other Wan plug-in was made for another model.
        LoraPlan turboEntry = LoraSelection.Plan(choices, "wan2.2-ti2v-5b-turbo-q8", store, editing: false, out error)!;
        Assert.Null(error);
        Assert.Empty(turboEntry.Specs);
        Assert.Equal("Turbo 4-Step sits out: Wan 2.2 TI2V 5B Turbo is step-distilled already; "
            + "Lightning 4-Step sits out: made for Wan 2.2 I2V A14B", turboEntry.SatOut);
        Assert.Equal("Turbo 4-Step sits out: made for Wan 2.2 TI2V 5B; "
            + "Lightning 4-Step sits out: Wan 2.2 I2V A14B LightX2V is step-distilled already",
            LoraSelection.Plan(choices, "wan2.2-i2v-a14b-lightx2v-q4km", store, editing: false, out _)!.SatOut);
        Assert.Equal("Turbo 4-Step sits out: made for Wan 2.2 TI2V 5B; Lightning 4-Step sits out: made for Wan 2.2 I2V A14B",
            LoraSelection.Plan(choices, "wan2.2-t2v-a14b-q4km", store, editing: false, out _)!.SatOut);
        // Qwen-Image never names a Wan plug-in.
        Assert.Equal(new[] { "Viggle Turbo" }, LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: false, out _)!.Names);
        Assert.Null(LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: false, out _)!.SatOut);

        // Both halves are the plug-in: one gone refuses the clip.
        File.Delete(store.PathFor(lightning, lightning.Files[1]));
        Assert.Null(LoraSelection.Plan(choices, LoraCatalog.WanI2vA14b, store, editing: false, out error));
        Assert.Equal("Lightning 4-Step is turned on but its files are missing. Download it again under LoRAs, or turn it off.", error);
    }

    // ---- the store ---------------------------------------------------------------------

    private sealed class Bytes : HttpMessageHandler
    {
        private readonly Dictionary<string, byte[]> _files;
        public int Requests;
        public Bytes(Dictionary<string, byte[]> files) => _files = files;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Interlocked.Increment(ref Requests);
            return Task.FromResult(_files.TryGetValue(request.RequestUri!.AbsoluteUri, out byte[]? body)
                ? new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(body) }
                : new HttpResponseMessage(HttpStatusCode.NotFound));
        }
    }

    private static LoraFile FileOf(string name, byte[] body, string repo = "test/lora") => new(
        name, $"https://huggingface.co/{repo}/resolve/{new string('a', 40)}/{name}", body.Length,
        Convert.ToHexStringLower(SHA256.HashData(body)));

    private static byte[] Body(int length, byte seed) => Enumerable.Range(0, length).Select(i => (byte)(i * 31 + seed)).ToArray();

    [Fact]
    public async Task ADownloadVerifiesEveryFileAndASpeedPlugInIsHandedItsSchedule()
    {
        byte[] weights = Body(4096, 1);
        CatalogLora viggle = LoraCatalog.Find("qwen-image-2.1-viggle-turbo")! with
        {
            Files = new[] { FileOf("viggle.safetensors", weights) },
        };
        var handler = new Bytes(new() { [viggle.Weights.Url] = weights });
        var store = new LoraStore(_root, new ResumableDownloader(new HttpClient(handler)));
        Assert.Equal(InstallState.NotInstalled, store.StateOf(viggle));

        await store.DownloadAsync(viggle, null, CancellationToken.None);

        Assert.Equal(InstallState.Installed, store.StateOf(viggle));
        LoraSpec spec = store.SpecFor(viggle, strength: 0.3f);
        Assert.True(Path.IsPathFullyQualified(spec.Path));
        Assert.Equal(store.PathFor(viggle, viggle.Weights), spec.Path);
        // A speed plug-in is used at the strength it was trained at, whatever was asked.
        Assert.Equal(viggle.DefaultStrength, spec.Scale);
        // Its schedule is the engine's own config, written beside the weights.
        Assert.NotNull(spec.ConfigPath);
        Assert.Equal(Path.GetDirectoryName(spec.Path), Path.GetDirectoryName(spec.ConfigPath));
        Assert.Equal(LoraCatalog.RecipeText(viggle), File.ReadAllText(spec.ConfigPath!));
        // And asking again is the same spec, which is how the engine sees no change.
        Assert.Equal(spec, store.SpecFor(viggle, 0.3f));

        // A second download of an installed plug-in fetches nothing.
        int requests = handler.Requests;
        await store.DownloadAsync(viggle, null, CancellationToken.None);
        Assert.Equal(requests, handler.Requests);

        store.Delete(viggle);
        Assert.Equal(InstallState.NotInstalled, store.StateOf(viggle));
        Assert.False(Directory.Exists(store.DirectoryFor(viggle)));
    }

    [Fact]
    public async Task AFileThatIsNotThePinnedOneIsNeverInstalled()
    {
        byte[] weights = Body(2048, 2);
        CatalogLora film = LoraCatalog.Find("qwen-image-2.1-film-stills")! with
        {
            Files = new[] { FileOf("film.safetensors", weights) with { Sha256 = new string('0', 64) } },
        };
        var store = new LoraStore(_root, new ResumableDownloader(new HttpClient(new Bytes(new() { [FileOf("film.safetensors", weights).Url] = weights })), maxAttempts: 1));

        await Assert.ThrowsAnyAsync<Exception>(() => store.DownloadAsync(film, null, CancellationToken.None));

        Assert.NotEqual(InstallState.Installed, store.StateOf(film));
        Assert.False(File.Exists(store.PathFor(film, film.Weights)));
    }

    [Fact]
    public async Task ABundleIsHandedTheConfigThatShipsWithIt()
    {
        byte[] weights = Body(3000, 3), pdd = Body(1500, 4);
        CatalogLora funAcc = LoraCatalog.Find("qwen-image-2.1-fun-acc-4step")! with
        {
            Files = new[] { FileOf("bundle.safetensors", weights), FileOf("pdd_config.json", pdd) },
        };
        var store = new LoraStore(_root, new ResumableDownloader(new HttpClient(new Bytes(new()
        {
            [funAcc.Files[0].Url] = weights,
            [funAcc.Files[1].Url] = pdd,
        }))));

        await store.DownloadAsync(funAcc, null, CancellationToken.None);

        LoraSpec spec = store.SpecFor(funAcc, 1f);
        Assert.Equal(Path.Combine(store.DirectoryFor(funAcc), "pdd_config.json"), spec.ConfigPath);
        Assert.Equal(pdd, File.ReadAllBytes(spec.ConfigPath!));
    }

    [Fact]
    public void AStylePlugInTakesTheStrengthChosenAndNeedsNoConfig()
    {
        var store = new LoraStore(_root);
        CatalogLora film = LoraCatalog.Find("qwen-image-2.1-film-stills")!;
        LoraSpec spec = store.SpecFor(film, 0.45f);
        Assert.Equal(0.45f, spec.Scale);
        Assert.Null(spec.ConfigPath);
    }

    // ---- the rules a choice obeys --------------------------------------------------------

    /// <summary>Puts empty-but-correctly-sized files in place, so the store reads the plug-ins as installed.</summary>
    private LoraStore StoreWith(params string[] installed)
    {
        var store = new LoraStore(_root);
        foreach (string id in installed)
        {
            CatalogLora lora = LoraCatalog.Find(id)!;
            Directory.CreateDirectory(store.DirectoryFor(lora));
            foreach (LoraFile file in lora.Files)
            {
                using FileStream stream = File.Create(store.PathFor(lora, file));
                stream.SetLength(file.Bytes);
            }
        }
        return store;
    }

    private const string Viggle = "qwen-image-2.1-viggle-turbo";
    private const string Pruna = "qwen-image-2.1-pruna-8step";
    private const string Film = "qwen-image-2.1-film-stills";
    private const string Grain = "qwen-image-2.1-grainscape";
    private const string Casual = "qwen-image-2.1-casual-phone";
    private const string Voxel = "qwen-image-2.1-voxel-style";

    [Fact]
    public void AChoiceIsCheckedAndNormalisedBeforeItIsSaved()
    {
        LoraStore store = StoreWith(Viggle, Pruna, Film);
        var none = Array.Empty<ImageLoraChoice>();

        List<ImageLoraChoice>? saved = LoraSelection.Validate(new ImageLoraChoice[]
        {
            new(Film, 9f), new(Viggle, 0.2f), new(Film, 0.5f),
        }, none, store, out string? error);
        Assert.Null(error);
        Assert.Equal(new[] { new ImageLoraChoice(Film, LoraCatalog.MaxStrength), new ImageLoraChoice(Viggle, 1f) }, saved);

        Assert.Null(LoraSelection.Validate(new ImageLoraChoice[] { new(Viggle, 1f), new(Pruna, 1f) }, none, store, out error));
        Assert.Contains("both set the number of steps", error);

        Assert.Null(LoraSelection.Validate(new ImageLoraChoice[] { new(Grain, 0.7f) }, none, store, out error));
        Assert.Contains("not downloaded", error);

        Assert.Null(LoraSelection.Validate(new ImageLoraChoice[] { new("no-such-plug-in", 1f) }, none, store, out error));
        Assert.Contains("no LoRA plug-in", error);
    }

    [Fact]
    public void AChoiceKeepsWhatANewerBuildChoseAndThisOneCannotShow()
    {
        LoraStore store = StoreWith(Film);
        var saved = new[] { new ImageLoraChoice("a-plug-in-from-a-newer-build", 0.8f), new ImageLoraChoice(Viggle, 1f) };

        List<ImageLoraChoice>? chosen = LoraSelection.Validate(new[] { new ImageLoraChoice(Film, 0.7f) }, saved, store, out _);

        Assert.Equal(new[] { new ImageLoraChoice(Film, 0.7f), new ImageLoraChoice("a-plug-in-from-a-newer-build", 0.8f) }, chosen);
    }

    /// <summary>
    /// The page sends the whole choice with every change. What it repeats from the saved choice
    /// is kept even when this build cannot check it (a newer build's id, a plug-in whose files
    /// have gone); only what the change adds must be known and downloaded.
    /// </summary>
    [Fact]
    public void AChangeIsCheckedOnlyForWhatItAdds()
    {
        LoraStore store = StoreWith(Film);
        const string newer = "a-plug-in-from-a-newer-build";
        var saved = new[] { new ImageLoraChoice(newer, 0.8f), new ImageLoraChoice(Viggle, 1f) };

        List<ImageLoraChoice>? chosen = LoraSelection.Validate(
            new[] { new ImageLoraChoice(newer, 0.8f), new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Film, 0.7f) },
            saved, store, out string? error);
        Assert.Null(error);
        Assert.Equal(new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Film, 0.7f), new ImageLoraChoice(newer, 0.8f) }, chosen);

        Assert.Null(LoraSelection.Validate(new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Grain, 0.7f) }, saved, store, out error));
        Assert.Contains("Grainscape is not downloaded", error);
        Assert.Null(LoraSelection.Validate(new[] { new ImageLoraChoice("another-unknown-id", 1f) }, saved, store, out error));
        Assert.Contains("no LoRA plug-in called 'another-unknown-id'", error);
    }

    [Fact]
    public void APictureAppliesTheSpeedPlugInFirstAndNamesWhatItApplies()
    {
        LoraStore store = StoreWith(Viggle, Film, Grain);
        var choices = new[]
        {
            new ImageLoraChoice(Grain, 0.6f), new ImageLoraChoice("unknown-to-this-build", 1f),
            new ImageLoraChoice(Viggle, 0.1f), new ImageLoraChoice(Film, 0.7f),
        };

        LoraPlan? plan = LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: true, out string? error);

        Assert.Null(error);
        Assert.Equal(new[] { "Viggle Turbo", "Grainscape", "Film Stills" }, plan!.Names);
        Assert.Equal(new float?[] { 1f, 0.6f, 0.7f }, plan.Specs.Select(s => s.Scale));
        Assert.All(plan.Specs, s => Assert.True(Path.IsPathFullyQualified(s.Path)));

        // Another model's picture applies none of them.
        Assert.Same(LoraPlan.None, LoraSelection.Plan(choices, "gemma-4-e2b-q8", store, editing: true, out _));
    }

    [Fact]
    public void AnEditOnlyPlugInAppliesToEditsAndNotToPicturesMadeFromWords()
    {
        const string exposure = "qwen-image-2.1-natural-exposure";
        LoraStore store = StoreWith(Viggle, exposure);
        var choices = new[] { new ImageLoraChoice(exposure, 1f), new ImageLoraChoice(Viggle, 1f) };

        Assert.Equal(new[] { "Viggle Turbo", "Natural Exposure" },
            LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: true, out _)!.Names);
        Assert.Equal(new[] { "Viggle Turbo" },
            LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: false, out _)!.Names);
    }

    /// <summary>
    /// Object Remover works only at the model's own 40 steps. An edit it applies to is made
    /// without the speed plug-in, and the plan says why; a picture made from words, which it
    /// does not apply to, keeps the speed plug-in.
    /// </summary>
    [Fact]
    public void ASpeedPlugInSitsOutAnEditThatNeedsTheModelsOwnSteps()
    {
        const string remover = "qwen-image-2.1-object-remover";
        LoraStore store = StoreWith(Viggle, remover, Film);
        var choices = new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(remover, 1f), new ImageLoraChoice(Film, 0.7f) };

        LoraPlan edit = LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: true, out string? error)!;
        Assert.Null(error);
        Assert.Equal(new[] { "Object Remover", "Film Stills" }, edit.Names);
        Assert.Equal("Viggle Turbo sits out: Object Remover works only at the model's own steps", edit.SatOut);
        Assert.All(edit.Specs, s => Assert.Null(s.ConfigPath));

        LoraPlan drawing = LoraSelection.Plan(choices, LoraCatalog.QwenImage, store, editing: false, out _)!;
        Assert.Equal(new[] { "Viggle Turbo", "Film Stills" }, drawing.Names);
        Assert.Null(drawing.SatOut);
        Assert.Equal(remover, Assert.Single(LoraCatalog.BuiltIn, l => l.NeedsModelSteps).Id);
    }

    /// <summary>
    /// Pictures in two chats can be prepared at once, and each writes the speed plug-in's
    /// schedule beside its weights: neither may move away the file the other is writing.
    /// </summary>
    [Fact]
    public async Task PicturesPreparedAtOnceAllGetTheSchedule()
    {
        LoraStore store = StoreWith(Viggle);
        CatalogLora viggle = LoraCatalog.Find(Viggle)!;
        using var start = new ManualResetEventSlim();
        Task<LoraSpec>[] prepared = Enumerable.Range(0, 16).Select(i => Task.Run(() =>
        {
            start.Wait();
            // Separate store instances can share the same on-device plug-in directory.
            return (i % 2 == 0 ? store : new LoraStore(store.Root)).SpecFor(viggle, 1f);
        })).ToArray();
        start.Set();
        LoraSpec[] specs = await Task.WhenAll(prepared);

        Assert.Single(specs.Select(s => s.ConfigPath).Distinct());
        Assert.Equal(LoraCatalog.RecipeText(viggle), File.ReadAllText(specs[0].ConfigPath!));
        Assert.Empty(Directory.EnumerateFiles(store.DirectoryFor(viggle), "*.tmp"));
    }

    [Fact]
    public void APlugInTurnedOnButGoneRefusesThePictureInsteadOfSkippingIt()
    {
        LoraStore store = StoreWith(Film);
        Assert.Null(LoraSelection.Plan(new[] { new ImageLoraChoice(Viggle, 1f) }, LoraCatalog.QwenImage, store, editing: false, out string? error));
        Assert.Contains("files are missing", error);

        store = StoreWith(Viggle, Pruna);
        Assert.Null(LoraSelection.Plan(new[] { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Pruna, 1f) },
            LoraCatalog.QwenImage, store, editing: false, out error));
        Assert.Contains("both set the number of steps", error);
    }

    [Fact]
    public void TheChoiceIsSavedWithTheSettingsAndAnOldFileReadsAsNone()
    {
        string path = Path.Combine(_root, "settings.json");
        var settings = new SettingsStore(path);
        Assert.Empty(settings.Load().ImageLoras);

        AppSettings chosen = settings.Load();
        chosen.ImageLoras = new() { new ImageLoraChoice(Viggle, 1f), new ImageLoraChoice(Film, 0.7f) };
        settings.Save(chosen);
        Assert.Contains("\"imageLoras\"", File.ReadAllText(path));
        Assert.Equal(chosen.ImageLoras, settings.Load().ImageLoras);

        // A clone is a copy: changing it leaves the original as it was.
        AppSettings clone = chosen.Clone();
        clone.ImageLoras.Clear();
        Assert.Equal(2, chosen.ImageLoras.Count);

        File.WriteAllText(path, "{\"selectedModelId\":\"gemma-4-e2b-q8\"}");
        Assert.Empty(settings.Load().ImageLoras);
    }

    /// <summary>A hand-edited file's null choice, or null or nameless entries in it, read as nothing chosen.</summary>
    [Fact]
    public void AHandEditedChoiceWithNullsReadsAsWhatItCanSay()
    {
        string path = Path.Combine(_root, "settings.json");
        Directory.CreateDirectory(_root);
        var settings = new SettingsStore(path);

        File.WriteAllText(path, "{\"imageLoras\": null}");
        Assert.Empty(settings.Load().ImageLoras);
        Assert.Empty(settings.Load().Clone().ImageLoras);

        File.WriteAllText(path, "{\"imageLoras\": [null, {\"strength\": 1}, {\"id\": \"" + Film + "\", \"strength\": 0.5}]}");
        Assert.Equal(new[] { new ImageLoraChoice(Film, 0.5f) }, settings.Load().ImageLoras);
    }

    /// <summary>
    /// The page's routes run at once. Each change is a load, a change and a save, and two of
    /// them interleaved used to lose one; as one step under the store's lock, none is lost.
    /// A change that returns null leaves the file alone.
    /// </summary>
    [Fact]
    public async Task ChangesMadeAtOnceAreAllKept()
    {
        var settings = new SettingsStore(Path.Combine(_root, "settings.json"));
        Assert.Equal(settings.Load().MaxTokens, settings.Update(_ => null).MaxTokens);
        Assert.False(File.Exists(settings.Path));

        await Task.WhenAll(Enumerable.Range(0, 32).Select(i => Task.Run(() => settings.Update(s =>
        {
            s.DefaultSkills.Add("skill-" + i);
            return s;
        }))));

        Assert.Equal(32, settings.Load().DefaultSkills.Distinct().Count());
    }
}
