// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Reflection;
using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Ltx25;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.QwenImage21;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Models.WanVideo;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

/// <summary>
/// D04 for the diffusion families: what a diffusion model is loaded with besides its weights and placement (companions, the
/// checkpoint declaration, LoRA plug-ins, request defaults) is one snapshot taken at load (<see cref="DiffusionLoadOptions"/>,
/// <see cref="ModelBase.DiffusionOptions"/>); a host's explicit options win over the environment, which is the compatibility
/// channel read once when a model is made without them; a variable changed after a load changes the next load only; the
/// native products choice is a process setting whose conflicting claim names the first claimant; and each VAE carries its
/// own math switches instead of writing process statics.
/// </summary>
[Collection(EngineEnvironmentCollection.Name)]
public sealed class DiffusionConfigurationScopeTests : IDisposable
{
    private const string W8 = MiniMaxH3LoraFixtures.Weights8;

    private static readonly string[] Variables =
    {
        DiffusionLoadOptions.QwenImageVaeVariable, DiffusionLoadOptions.QwenImageTextEncoderVariable,
        DiffusionLoadOptions.QwenImageMmprojVariable, QwenImageVariantFlag.EnvironmentVariable,
        DiffusionLoadOptions.RetiredQwenImageLoraVariable, DiffusionLoadOptions.VideoTextEncoderVariable,
        DiffusionLoadOptions.VideoVaeVariable, DiffusionLoadOptions.VideoAudioVaeVariable, DiffusionLoadOptions.VideoUpscalerVariable,
        DiffusionLoadOptions.VideoDiffusionVaeVariable, DiffusionLoadOptions.VideoDit2Variable, DiffusionLoadOptions.VideoTokenizerVariable,
        DiffusionLoadOptions.Ltx25IngredientsLoraVariable, LoraCliFlags.EnvironmentVariable,
        DiffusionLoadOptions.DefaultImageWidthVariable, DiffusionLoadOptions.DefaultImageHeightVariable,
        DiffusionLoadOptions.EditNoiseVariable, DiffusionLoadOptions.CpuMemoryCheckVariable,
    };

    private readonly EnvScope _env = new();
    private readonly MiniMaxH3LoraFixtures _fx = new();

    public DiffusionConfigurationScopeTests()
    {
        // A developer's shell must not leak into the loads.
        foreach (string variable in Variables)
            _env.Set(variable, null);
    }

    public void Dispose()
    {
        _env.Dispose();
        _fx.Dispose();
    }

    // ---- the snapshot ------------------------------------------------------------------------

    [Fact]
    public void TheEnvironmentIsReadOnceIntoASnapshotThatALaterChangeDoesNotReach()
    {
        foreach (string variable in Variables)
            _env.Set(variable, "first-" + variable);
        _env.Set(LoraCliFlags.EnvironmentVariable, LoraCliFlags.ToJson(new[] { new LoraSpec("first.safetensors", 0.5f) }));
        _env.Set(DiffusionLoadOptions.CpuMemoryCheckVariable, "0");

        DiffusionLoadOptions snapshot = DiffusionLoadOptions.FromEnvironment();
        foreach (string variable in Variables)
            _env.Set(variable, null);

        Assert.Equal("first-TS_QWEN_IMAGE_VAE", snapshot.QwenImageVae);
        Assert.Equal("first-TS_QWEN_IMAGE_TE", snapshot.QwenImageTextEncoder);
        Assert.Equal("first-TS_QWEN_IMAGE_MMPROJ", snapshot.QwenImageMmproj);
        Assert.Equal("first-TS_QWEN_IMAGE_VARIANT", snapshot.QwenImageVariant);
        Assert.Equal("first-TS_VIDEO_TEXT_ENCODER", snapshot.VideoTextEncoder);
        Assert.Equal("first-TS_VIDEO_VAE", snapshot.VideoVae);
        Assert.Equal("first-TS_VIDEO_AUDIO_VAE", snapshot.VideoAudioVae);
        Assert.Equal("first-TS_VIDEO_UPSCALER", snapshot.VideoUpscaler);
        Assert.Equal("first-TS_VIDEO_DIFFUSION_VAE", snapshot.VideoDiffusionVae);
        Assert.Equal("first-TS_VIDEO_DIT2", snapshot.VideoDit2);
        Assert.Equal("first-TS_VIDEO_TOKENIZER", snapshot.VideoTokenizer);
        Assert.Equal("first-TS_LTX25_INGREDIENTS_LORA", snapshot.Ltx25IngredientsLora);
        Assert.Equal("first-TS_QWEN_IMAGE_WIDTH", snapshot.DefaultImageWidth);
        Assert.Equal("first-TS_QWEN21_EDIT_NOISE", snapshot.EditNoise);
        Assert.False(snapshot.CpuMemoryCheck);
        Assert.Equal(new LoraSpec("first.safetensors", 0.5f), Assert.Single(snapshot.ReadLoras()));

        // The next read takes what the environment says now.
        DiffusionLoadOptions next = DiffusionLoadOptions.FromEnvironment();
        Assert.Null(next.VideoVae);
        Assert.Empty(next.ReadLoras());
        Assert.True(next.CpuMemoryCheck);

        // Every variable is a field: a host that applies a flag standing for one reproduces what the environment gave.
        foreach ((string variable, string? value) in snapshot.ToEnvironment())
            Assert.Equal(value, DiffusionLoadOptions.Default.With(variable, value).ToEnvironment()[variable]);
        Assert.Equal(Variables.OrderBy(v => v, StringComparer.Ordinal), snapshot.ToEnvironment().Keys.OrderBy(v => v, StringComparer.Ordinal));
        Assert.Throws<ArgumentException>(() => DiffusionLoadOptions.Default.With("TS_NOT_A_DIFFUSION_OPTION", "x"));
    }

    [Fact]
    public void AnUnreadablePluginListIsRefusedOnlyByALoadThatTakesPlugins()
    {
        _env.Set(LoraCliFlags.EnvironmentVariable, "{ not json");
        DiffusionLoadOptions options = DiffusionLoadOptions.FromEnvironment();   // a load of any model reads it without failing
        var refused = Assert.Throws<ArgumentException>(() => options.ReadLoras());
        Assert.StartsWith($"{LoraCliFlags.EnvironmentVariable} must be a JSON array", refused.Message, StringComparison.Ordinal);
        Assert.Empty(options.WithLoras(Array.Empty<LoraSpec>()).ReadLoras());   // the host's --lora list replaces it

        // A family that takes plug-ins refuses its load with the variable's own message, as it did reading the variable.
        string model = WriteH3();
        var load = Assert.Throws<ModelLoadRefusedException>(() => new MiniMaxH3Model(model, BackendType.Cpu));
        Assert.Equal("LoRA plug-in refused: " + refused.Message, load.Message);
    }

    // ---- a model's snapshot -------------------------------------------------------------------

    [Fact]
    public void AMiniMaxH3LoadKeepsItsCompanionsAndPluginsAndTheNextLoadTakesTheNewEnvironment()
    {
        string model = WriteH3();
        string vaeA = _fx.WriteText("vae-a.safetensors", ""), vaeB = _fx.WriteText("vae-b.safetensors", "");
        string manifest = Plugin();
        _env.Set(DiffusionLoadOptions.VideoVaeVariable, vaeA);
        _env.Set(LoraCliFlags.EnvironmentVariable, LoraCliFlags.ToJson(new[] { new LoraSpec(manifest) }));

        using var first = new MiniMaxH3Model(model, BackendType.Cpu);
        Assert.Equal(vaeA, first.VaePath);
        Assert.Single(first.LoraSpecs);

        _env.Set(DiffusionLoadOptions.VideoVaeVariable, vaeB);
        _env.Set(LoraCliFlags.EnvironmentVariable, null);
        Assert.Equal(vaeA, first.VaePath);                         // fixed at load
        Assert.Equal(vaeA, first.DiffusionOptions.VideoVae);
        Assert.Single(first.DiffusionOptions.ReadLoras());

        using var second = new MiniMaxH3Model(model, BackendType.Cpu);
        Assert.Equal(vaeB, second.VaePath);                        // the next load takes the change
        Assert.Empty(second.LoraSpecs);
        Assert.Equal(vaeA, first.VaePath);
    }

    [Fact]
    public void ExplicitOptionsWinOverTheEnvironmentThroughTheLoader()
    {
        string model = WriteH3();
        string vaeA = _fx.WriteText("vae-a.safetensors", ""), vaeB = _fx.WriteText("vae-b.safetensors", "");
        _env.Set(DiffusionLoadOptions.VideoVaeVariable, vaeA);

        var options = DiffusionLoadOptions.Default with { VideoVae = vaeB, VideoTextEncoder = _encoder };
        using (ModelBase loaded = ModelBase.Create(model, BackendType.Cpu, ModelPlacementOptions.Default, diffusion: options))
        {
            var h3 = Assert.IsType<MiniMaxH3Model>(loaded);
            Assert.Same(options, h3.DiffusionOptions);
            Assert.Equal(vaeB, h3.VaePath);
        }

        // Explicit options that name nothing are not filled from the environment: the companion is found beside the denoiser.
        using (ModelBase scanned = ModelBase.Create(model, BackendType.Cpu, ModelPlacementOptions.Default,
                   diffusion: DiffusionLoadOptions.Default with { VideoTextEncoder = _encoder }))
            Assert.Equal(Path.Combine(_fx.Dir, "video_vae.safetensors"), ((MiniMaxH3Model)scanned).VaePath);

        // The compatibility overload and a direct construction read the environment, once.
        using (ModelBase legacy = ModelBase.Create(model, BackendType.Cpu))
            Assert.Equal(vaeA, ((MiniMaxH3Model)legacy).VaePath);
    }

    [Fact]
    public void TheServersModelServiceHandsItsOptionsToEveryLoad()
    {
        string model = WriteH3();
        string vaeA = _fx.WriteText("vae-a.safetensors", ""), vaeB = _fx.WriteText("vae-b.safetensors", "");
        _env.Set(DiffusionLoadOptions.VideoVaeVariable, vaeA);
        var options = DiffusionLoadOptions.Default with { VideoVae = vaeB, VideoTextEncoder = _encoder };

        using (var service = new ModelService(NullLogger<ModelService>.Instance) { Diffusion = options })
            Assert.Same(options, service.Diffusion);

        using var lifecycle = new ModelLifecycleService(NullLogger.Instance) { Diffusion = options };
        lifecycle.LoadModel(model, null, "cpu");
        var h3 = Assert.IsType<MiniMaxH3Model>(lifecycle.Model);
        Assert.Same(options, h3.DiffusionOptions);
        Assert.Equal(vaeB, h3.VaePath);

        // Without host options, each load reads the environment as it begins.
        using var compatible = new ModelLifecycleService(NullLogger.Instance);
        compatible.LoadModel(model, null, "cpu");
        Assert.Equal(vaeA, ((MiniMaxH3Model)compatible.Model).VaePath);
    }

    [Fact]
    public void TheServerResolvesItsFlagsFirstAndWritesNothingBack()
    {
        string vae = _fx.WriteText("flag-vae.safetensors", ""), encoder = _fx.WriteText("env-encoder.gguf", "");
        _env.Set(DiffusionLoadOptions.VideoTextEncoderVariable, encoder);
        _env.Set(DiffusionLoadOptions.DefaultImageWidthVariable, "640");
        string[] args = { "--video-vae", vae, "--width", "1536", "--height", "1024", "--qwen-image-variant", "turbo", "--width", "1280" };

        DiffusionLoadOptions options = ServerOptionsBuilder.ResolveDiffusionLoadOptions(args, 0, null, null, out var fromFlags);
        Assert.Equal(Path.GetFullPath(vae), options.VideoVae);
        Assert.Equal(encoder, options.VideoTextEncoder);       // the environment fills what no flag names
        Assert.Equal("1280", options.DefaultImageWidth);       // the flag wins, the last one given
        Assert.Equal("1024", options.DefaultImageHeight);
        Assert.Equal("turbo", options.QwenImageVariant);
        Assert.Null(Environment.GetEnvironmentVariable(DiffusionLoadOptions.VideoVaeVariable));      // nothing written back
        Assert.Equal("640", Environment.GetEnvironmentVariable(DiffusionLoadOptions.DefaultImageWidthVariable));
        Assert.Equal(new[]
        {
            DiffusionLoadOptions.VideoVaeVariable, DiffusionLoadOptions.DefaultImageWidthVariable,
            DiffusionLoadOptions.DefaultImageHeightVariable, QwenImageVariantFlag.EnvironmentVariable,
        }, fromFlags.Select(f => f.Variable));

        // The compatibility applier publishes exactly what the flags give, for integrations that still read the variables.
        Assert.True(ServerOptionsBuilder.ApplyQwenImageCompanionCliFlags(args));
        Assert.Equal(Path.GetFullPath(vae), Environment.GetEnvironmentVariable(DiffusionLoadOptions.VideoVaeVariable));
        Assert.Equal("1280", Environment.GetEnvironmentVariable(DiffusionLoadOptions.DefaultImageWidthVariable));
        Assert.Equal(encoder, Environment.GetEnvironmentVariable(DiffusionLoadOptions.VideoTextEncoderVariable));
    }

    [Fact]
    public void AQwenImageLoadTakesItsDeclarationFromItsOptions()
    {
        BackendType backend = TestGates.PinnedGgmlBackend;
        using var fixture = new QwenImageArchitectureTests.TensorHeader(
            QwenImageArchitectureTests.Version21Tensors("model.diffusion_model.", fused: true), "transformer.gguf",
            new() { ["general.architecture"] = "qwen_image" });
        bool preferManaged = NativeDequant.PreferManaged;
        try
        {
            // The host's declaration wins over the environment's.
            _env.Set(QwenImageVariantFlag.EnvironmentVariable, "turbo");
            var refused = Assert.Throws<ModelLoadRefusedException>(() => ModelBase.Create(fixture.Path, backend,
                ModelPlacementOptions.Default, diffusion: DiffusionLoadOptions.Default with { QwenImageVariant = "lightning" }));
            Assert.EndsWith("not 'lightning'.", refused.Message, StringComparison.Ordinal);

            // A model made without options reads the environment's (here refused) ...
            _env.Set(QwenImageVariantFlag.EnvironmentVariable, "lightning");
            Assert.Throws<ModelLoadRefusedException>(() => new QwenImage21DiffusionModel(fixture.Path, backend));
            // ... and one given options does not: it gets past the declaration to its missing companions.
            var missing = Assert.Throws<FileNotFoundException>(() =>
                new QwenImage21DiffusionModel(fixture.Path, backend, options: DiffusionLoadOptions.Default));
            Assert.Contains("needs its 2.1 VAE", missing.Message, StringComparison.Ordinal);

            // A named companion that does not exist is refused by its variable's name, from the options alone.
            _env.Set(QwenImageVariantFlag.EnvironmentVariable, null);
            string absent = Path.Combine(_fx.Dir, "absent-vae.safetensors");
            var named = Assert.Throws<FileNotFoundException>(() => new QwenImage21DiffusionModel(fixture.Path, backend,
                options: DiffusionLoadOptions.Default with { QwenImageVae = absent }));
            Assert.Contains(DiffusionLoadOptions.QwenImageVaeVariable, named.Message, StringComparison.Ordinal);
            Assert.Equal(absent, named.FileName);
        }
        finally
        {
            // Constructing a model pins the process-global dequant route; restore it.
            NativeDequant.PreferManaged = preferManaged;
        }
    }

    [Fact]
    public void AQwenImageModelsCanvasAndNoiseAreItsSnapshot()
    {
        // The default size: parsed from the load's options once; the canvas reads no environment.
        _env.Set(DiffusionLoadOptions.DefaultImageWidthVariable, "1536");
        _env.Set(DiffusionLoadOptions.DefaultImageHeightVariable, "1024");
        DiffusionLoadOptions loaded = DiffusionLoadOptions.FromEnvironment();
        var family = new QwenImage21Family(BackendType.GgmlCpu, QwenImageVariant.Base)
        {
            DefaultSize = QwenImage21Canvas.DefaultSize(loaded.DefaultImageWidth, loaded.DefaultImageHeight),
        };
        _env.Set(DiffusionLoadOptions.DefaultImageWidthVariable, "640");
        _env.Set(DiffusionLoadOptions.DefaultImageHeightVariable, "640");
        Assert.Equal((1536, 1024), family.ResolveCanvas(new DiffusionRequest { Prompt = "p" }, null).Sampling);
        Assert.Equal((2048, 2048), QwenImage21Canvas.ResolveDimensions(new DiffusionRequest { Prompt = "p" }, null));
        Assert.Equal((640, 640), QwenImage21Canvas.ResolveDimensions(new DiffusionRequest { Prompt = "p" }, null, null,
            QwenImage21Canvas.DefaultSize()));   // what the next load from this environment takes

        // The edit noise: the snapshot's value, checked per request; the environment as it is now is not read.
        QwenImage21DiffusionModel seed = ModelWith(DiffusionLoadOptions.Default with { EditNoise = "seed" });
        _env.Set(DiffusionLoadOptions.EditNoiseVariable, "nonsense");
        Exception run = Record.Exception(() => seed.GenerateImage("p", new QwenImageParams { Width = 512, Height = 512 }));
        Assert.IsType<InvalidOperationException>(run);    // the stand-in has no components; the noise was not refused
        Assert.False(seed.Family.FollowReferences);

        _env.Set(DiffusionLoadOptions.EditNoiseVariable, null);
        QwenImage21DiffusionModel misspelled = ModelWith(DiffusionLoadOptions.Default with { EditNoise = "nonsense" });
        var refused = Assert.Throws<ArgumentException>(() =>
            misspelled.GenerateImage("p", new QwenImageParams { Width = 512, Height = 512 }));
        Assert.Contains(DiffusionLoadOptions.EditNoiseVariable + "='nonsense'", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void AWanLoadTakesItsCompanionsFromItsOptions()
    {
        string root = Directory.CreateTempSubdirectory("ts-wan-scope-").FullName;
        try
        {
            string path = Path.Combine(Directory.CreateDirectory(Path.Combine(root, "dit")).FullName, "dit.gguf");
            SyntheticGguf.Write(path,
                new List<SyntheticGguf.Kv> { new SyntheticGguf.Str { Key = "general.architecture", V = "wan" } },
                new List<SyntheticGguf.Tensor> { SyntheticGguf.Gen("patch_embedding.weight", 0.1f, 2, 2, 1, 16, 8) });
            // Outside the folders the DiT's companion scan searches (its own and its parent, recursively).
            string vae = _fx.WriteText("elsewhere-vae.safetensors", ""), encoder = _fx.WriteText("elsewhere-encoder.gguf", "");

            using (ModelBase model = ModelBase.Create(path, BackendType.Cpu, ModelPlacementOptions.Default,
                       diffusion: DiffusionLoadOptions.Default with { VideoVae = vae, VideoTextEncoder = encoder }))
            {
                var wan = Assert.IsType<WanVideoModel>(model);
                Assert.Equal(vae, wan.VaePath);
                Assert.Equal(encoder, wan.TePath);
            }

            // The same files in the environment, under explicit options that name none, are not read ...
            _env.Set(DiffusionLoadOptions.VideoVaeVariable, vae);
            _env.Set(DiffusionLoadOptions.VideoTextEncoderVariable, encoder);
            Assert.Throws<FileNotFoundException>(() => ModelBase.Create(path, BackendType.Cpu, ModelPlacementOptions.Default,
                diffusion: DiffusionLoadOptions.Default));
            // ... while the compatibility channel reads them once.
            using (ModelBase legacy = ModelBase.Create(path, BackendType.Cpu))
                Assert.Equal(vae, ((WanVideoModel)legacy).VaePath);
        }
        finally
        {
            // A constructor that threw never disposed the DiT it opened; let its stream close.
            GC.Collect();
            GC.WaitForPendingFinalizers();
            try { Directory.Delete(root, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void TheLtxIngredientsReattachReadsTheSnapshotNotTheEnvironment()
    {
        // A loaded LTX model whose load named no adapter, with none beside its checkpoint.
        var ltx = (Ltx25Model)RuntimeHelpers.GetUninitializedObject(typeof(Ltx25Model));
        SetField(typeof(Ltx25Model), ltx, "<CheckpointPath>k__BackingField", Path.Combine(_fx.Dir, "ltx.gguf"));
        SetField(typeof(ModelBase), ltx, $"<{nameof(ModelBase.DiffusionOptions)}>k__BackingField", DiffusionLoadOptions.Default);
        // An adapter named in the environment after the load is not attached (reading it would reach the model's state).
        _env.Set(DiffusionLoadOptions.Ltx25IngredientsLoraVariable, _fx.WriteText("ingredients.safetensors", "not an adapter"));
        Assert.False(ltx.TryLoadIngredientsAdapterIfPresent());
    }

    // ---- the process scope -------------------------------------------------------------------

    [Fact]
    public void TheProductsChoiceIsClaimedOnceAndAConflictNamesTheFirstClaimant()
    {
        Assert.Equal(DiffusionProductsPath.Int8, DiffusionProductsConfig.NativeChoice("INT8"));
        Assert.Equal(DiffusionProductsPath.Int8All, DiffusionProductsConfig.NativeChoice("int8-all"));
        Assert.Equal(DiffusionProductsPath.Bf16, DiffusionProductsConfig.NativeChoice(" int8"));   // the native compare is exact
        Assert.Equal(DiffusionProductsPath.Bf16, DiffusionProductsConfig.NativeChoice(null!));

        string variable = DiffusionProductsConfig.EnvironmentVariable;
        string? inherited = Environment.GetEnvironmentVariable(variable);
        ProcessSettings.ReleaseForTests(DiffusionProductsConfig.ProcessSetting);
        try
        {
            // The server's flag claims the process setting as it publishes it for the native products.
            Assert.True(ServerOptionsBuilder.ApplyDiffusionProductsCliFlag(new[] { DiffusionProductsConfig.Flag, "int8" }));
            Assert.Equal("int8", Environment.GetEnvironmentVariable(variable));
            Assert.True(ProcessSettings.TryGet(DiffusionProductsConfig.ProcessSetting, out string held, out string owner));
            Assert.Equal("int8", held);
            Assert.Equal("TensorSharp.Server's --diffusion-products", owner);
            DiffusionProductsConfig.Claim(DiffusionProductsPath.Int8, "a second claimant of the same value");
            var conflict = Assert.Throws<ProcessSettingConflictException>(() =>
                DiffusionProductsConfig.Claim(DiffusionProductsPath.Bf16, "a later claimant"));
            Assert.Equal("int8", conflict.HeldValue);
            Assert.Equal("TensorSharp.Server's --diffusion-products", conflict.HeldOwner);

            // A load on ggml_cuda that finds another value runs the first one and says who chose it.
            NativeEnvironment.Set(variable, "int8-all");
            string warning = CaptureStderr(() => Assert.False(DiffusionProductsClaim.ForLoad(BackendType.GgmlCuda, "MiniMax-H3")));
            Assert.Contains("a MiniMax-H3 load needs the process setting TS_DIFFUSION_PRODUCTS=int8-all", warning, StringComparison.Ordinal);
            Assert.Contains("TensorSharp.Server's --diffusion-products already initialized it as TS_DIFFUSION_PRODUCTS=int8", warning,
                StringComparison.Ordinal);
            // The same value is no conflict, and off ggml_cuda nothing reads the choice.
            NativeEnvironment.Set(variable, "INT8");
            Assert.True(DiffusionProductsClaim.ForLoad(BackendType.GgmlCuda, "Qwen-Image-2.1"));
            NativeEnvironment.Set(variable, "bf16");
            Assert.True(DiffusionProductsClaim.ForLoad(BackendType.GgmlCpu, "Qwen-Image-2.1"));
            Assert.True(ProcessSettings.TryGet(DiffusionProductsConfig.ProcessSetting, out held, out _));
            Assert.Equal("int8", held);
        }
        finally
        {
            ProcessSettings.ReleaseForTests(DiffusionProductsConfig.ProcessSetting);
            NativeEnvironment.Set(variable, inherited);
        }
    }

    [Fact]
    public async Task EachVaeAppliesItsOwnSwitchesForTheLengthOfItsWork()
    {
        bool gpu = VaeReferenceMath.UseGpuConv, fused = VaeReferenceMath.UseFusedGraph21;
        try
        {
            VaeReferenceMath.UseGpuConv = false;
            VaeReferenceMath.UseFusedGraph21 = false;
            using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: true, FusedGraph: true)))
            {
                Assert.True(VaeReferenceMath.UseGpuConv);
                Assert.True(VaeReferenceMath.UseFusedGraph21);
                Assert.True(await Task.Run(() => VaeReferenceMath.UseGpuConv));   // the work it starts sees them too
                using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: false, FusedGraph: false)))
                    Assert.False(VaeReferenceMath.UseGpuConv);
                Assert.True(VaeReferenceMath.UseGpuConv);
            }
            Assert.False(VaeReferenceMath.UseGpuConv);   // the process default again
            Assert.False(VaeReferenceMath.UseFusedGraph21);
            // Another thread's VAE does not see this one's switches.
            using (VaeReferenceMath.Use(new VaeReferenceMath.Switches(GpuConv: true, FusedGraph: false)))
            {
                bool other = true;
                var thread = new Thread(() => other = VaeReferenceMath.UseGpuConv);
                System.Threading.ExecutionContext.SuppressFlow();
                try { thread.Start(); }
                finally { System.Threading.ExecutionContext.RestoreFlow(); }
                thread.Join();
                Assert.False(other);
            }
        }
        finally
        {
            VaeReferenceMath.UseGpuConv = gpu;
            VaeReferenceMath.UseFusedGraph21 = fused;
        }
    }

    // ---- helpers -----------------------------------------------------------------------------

    /// <summary>The tiny MiniMax-H3 transformer with a video and an audio VAE beside it that its companion scan finds (the
    /// constructor only resolves their paths), and a text encoder (<see cref="_encoder"/>) the scan does not find, which
    /// every load names in its options or the environment.</summary>
    private string WriteH3()
    {
        string model = _fx.WriteTransformer();
        _fx.WriteText("video_vae.safetensors", "");
        _fx.WriteText("audio_vae.safetensors", "");
        _encoder = _fx.WriteText("text-encoder.gguf", "");
        _env.Set(DiffusionLoadOptions.VideoTextEncoderVariable, _encoder);
        return model;
    }

    private string _encoder = "";

    private string Plugin()
    {
        var adapter = new MiniMaxH3LoraFixtures.Adapter().AllTargets(blocks: 2, refinerBlocks: 1, rank: 4, seed: 1);
        _fx.WriteAdapter(adapter, W8);
        return _fx.WriteManifest("turbo-8step.json", W8, steps: 8, name: "Test Turbo 8");
    }

    /// <summary>A Qwen-Image-2.1 model no constructor ran for (<see cref="QwenImage21TurboTests.ModelOf"/>) holding
    /// <paramref name="options"/> as its load snapshot.</summary>
    private static QwenImage21DiffusionModel ModelWith(DiffusionLoadOptions options)
    {
        QwenImage21DiffusionModel model = QwenImage21TurboTests.ModelOf(QwenImageVariant.Base, backend: BackendType.GgmlCpu);
        SetField(typeof(ModelBase), model, $"<{nameof(ModelBase.DiffusionOptions)}>k__BackingField", options);
        return model;
    }

    private static void SetField(Type owner, object target, string field, object? value) =>
        (owner.GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException(owner.Name, field)).SetValue(target, value);

    private static string CaptureStderr(Action action)
    {
        var captured = new StringWriter();
        TextWriter saved = Console.Error;
        try
        {
            Console.SetError(captured);
            action();
        }
        finally { Console.SetError(saved); }
        return captured.ToString();
    }
}
