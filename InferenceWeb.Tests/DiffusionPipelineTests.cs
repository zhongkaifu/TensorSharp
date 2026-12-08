// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source
// tree.
//
// The diffusion runtime's pipeline on a fake family (no weights, no native code): the phases and their order, the
// request's noise stream and its order of draws, the Euler loop, guidance, the sampling contract, masked edits,
// previews, cancellation and residency. The fake's arithmetic is simple enough to redo here independently.
using System.Reflection;
using System.Runtime.CompilerServices;
using TensorSharp.Models.MiniMaxH3Image;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.QwenImage21;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling.Diffusion;

namespace InferenceWeb.Tests;

public sealed class DiffusionPipelineTests
{
    // ---- the fake family: 2 latent channels, 4-pixel cells, 1x1 tokens, rows cell-major (HWC)

    private sealed class FakeComponent : IResidentComponent
    {
        private readonly FakeFamily _family;
        private readonly string _name;

        public FakeComponent(FakeFamily family, string name, long weights, long working)
        {
            _family = family; _name = name; WeightBytes = weights; Working = working;
        }

        public long WeightBytes { get; }
        public long Working { get; }
        public long WorkingBytes(DiffusionWorkload workload) => Working;
        public void ReleaseDevice() => _family.Events.Add($"release {_name}");
        public void ReleaseWorkspace() => _family.Events.Add($"release {_name} workspace");
        public void Dispose() => _family.Events.Add($"dispose {_name}");
    }

    private sealed class FakeConditioner(FakeFamily family) : IConditioner
    {
        private readonly FakeComponent _c = new(family, "conditioner", family.Bytes.Conditioner, family.Bytes.ConditionWork);
        public long WeightBytes => _c.WeightBytes;
        public long WorkingBytes(DiffusionWorkload w)
        {
            WorkloadTextReuse = w.ReuseTextEncoderKv;
            return _c.WorkingBytes(w);
        }
        public void ReleaseDevice() => _c.ReleaseDevice();
        public void ReleaseWorkspace() => _c.ReleaseWorkspace();
        public void Dispose() => _c.Dispose();

        /// <summary>Each encode's <see cref="DiffusionRequest.ReuseTextEncoderKv"/>, and the last workload's.</summary>
        public List<bool> TextReuse { get; } = new();
        public bool WorkloadTextReuse { get; private set; }

        public ConditioningSet Encode(string prompt, IReadOnlyList<PresentedImage> pictures, CancellationToken ct) =>
            Encode(prompt, pictures, false, ct);

        /// <summary>An encode asked for the approximate reuse says its rows are approximate (as one that reused rows would).</summary>
        public ConditioningSet Encode(string prompt, IReadOnlyList<PresentedImage> pictures, bool reuseTextEncoderKv, CancellationToken ct)
        {
            family.Events.Add($"condition '{prompt}' {pictures.Count}");
            TextReuse.Add(reuseTextEncoderKv);
            // One row of width 2: the prompt's length and the pictures' count, so branches differ.
            return new ConditioningSet(new[] { prompt.Length * 0.25f, pictures.Count }, 1, 2) { Approximate = reuseTextEncoderKv };
        }
    }

    private sealed class FakeDenoiser(FakeFamily family) : IDenoiser
    {
        private readonly FakeComponent _c = new(family, "denoiser", family.Bytes.Denoiser, family.Bytes.DenoiseWork);
        private float[] _buffer;
        public long WeightBytes => _c.WeightBytes;
        public long WorkingBytes(DiffusionWorkload w)
        {
            WorkloadReuse = w.ReuseReferenceKv;
            return _c.WorkingBytes(w);
        }
        public void ReleaseDevice() => _c.ReleaseDevice();
        public void ReleaseWorkspace() => _c.ReleaseWorkspace();
        public void Dispose() => _c.Dispose();
        public DenoiserCaps Caps { get; } = new();
        public List<StepState> Steps { get; } = new();

        /// <summary>Each step's <see cref="DenoiseStepInputs.ReuseReferenceKv"/>, and the last workload's.</summary>
        public List<bool> Reuse { get; } = new();
        public bool WorkloadReuse { get; private set; }

        /// <summary>Thrown by the next step (once): a backend failure inside the denoise.</summary>
        public Exception FailNext { get; set; }

        public StepOutput Step(DenoiseStepInputs inputs, AdapterSet adapters, CancellationToken ct)
        {
            if (FailNext is Exception failure)
            {
                FailNext = null;
                throw failure;
            }
            family.Events.Add($"step {inputs.Step.Index}");
            Steps.Add(inputs.Step);
            Reuse.Add(inputs.ReuseReferenceKv);
            // Its own buffer, rewritten by every call, as a graph plan's outputs are.
            if (_buffer?.Length != inputs.Latent.Length) _buffer = new float[inputs.Latent.Length];
            for (int k = 0; k < _buffer.Length; k++)
                _buffer[k] = Velocity(inputs.Latent[k], inputs.Conditioning.Hidden[0], inputs.Step.Index);
            return new StepOutput(_buffer);
        }

        public static float Velocity(float x, float condition, int step) => x * 0.5f - condition + step * 0.125f;
    }

    private sealed class FakeVae(FakeFamily family) : IVaeCodec
    {
        private readonly FakeComponent _c = new(family, "vae", family.Bytes.Vae, family.Bytes.VaeWork);
        public long WeightBytes => _c.WeightBytes;
        public long WorkingBytes(DiffusionWorkload w) => _c.WorkingBytes(w);
        public void ReleaseDevice() => _c.ReleaseDevice();
        public void ReleaseWorkspace() => _c.ReleaseWorkspace();
        public void Dispose() => _c.Dispose();
        public LatentTensor LastDecoded { get; private set; }
        public int Previews { get; private set; }

        public List<RgbImage> Encoded { get; } = new();

        public LatentPosterior Encode(RgbImage image, CancellationToken ct)
        {
            family.Events.Add($"encode {image.Width}x{image.Height}");
            Encoded.Add(image);
            LatentShape shape = family.Geometry.LatentOf(image.Width, image.Height);
            var mean = new float[shape.Count];
            for (int c = 0; c < shape.Channels; c++)
                for (int y = 0; y < shape.Height; y++)
                    for (int x = 0; x < shape.Width; x++)
                        mean[(c * shape.Height + y) * shape.Width + x] = image.Pixels[((y * 4) * image.Width + x * 4) * 3] + c;
            return new LatentPosterior(shape, mean, Enumerable.Repeat(-2f, mean.Length).ToArray());
        }

        public RgbImage Decode(LatentTensor latent, CancellationToken ct)
        {
            family.Events.Add("decode");
            LastDecoded = latent;
            return Paint(latent);
        }

        public RgbImage Preview(LatentTensor latent, int maxSide)
        {
            Previews++;
            return Paint(latent);
        }

        // Each 4x4 pixel block is the first channel of its cell, squashed into [0, 1].
        private static RgbImage Paint(LatentTensor latent)
        {
            LatentShape s = latent.Shape;
            int w = s.Width * 4, h = s.Height * 4;
            var pixels = new float[w * h * 3];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    float v = 1f / (1f + MathF.Exp(-latent.Data[(y / 4) * s.Width + x / 4]));
                    for (int c = 0; c < 3; c++) pixels[(y * w + x) * 3 + c] = v;
                }
            return new RgbImage(w, h, pixels);
        }
    }

    private sealed class RecordingNoise(FakeFamily family, long seed) : INoiseSource
    {
        private readonly TorchCpuRandn _stream = new(unchecked((ulong)seed));

        public float[] Next(long count)
        {
            family.Events.Add($"noise {count}");
            return _stream.Next(count);
        }
    }

    private sealed class FakePolicy(FakeFamily family) : IReferencePolicy
    {
        public PresentedImage ForVision(RgbImage image, int index) => new(image, index);
        public RgbImage ForVae(RgbImage image, int index) => image;

        public RgbImage ForVae(RgbImage image, int index, DiffusionCanvas canvas, DiffusionRequest request)
        {
            if (request.ReferenceFloor is int floor) family.Events.Add($"reference floor {floor}");
            return image;
        }

        public LatentRef FromPosterior(LatentPosterior posterior, int index, INoiseSource noise)
        {
            family.Events.Add($"posterior {index}");
            LatentTensor sample = posterior.Sample(noise.Next(posterior.Shape.Count));
            return new LatentRef(index, posterior.Shape, family.ToRows(sample));
        }

        public void Augment(LatentRef reference, INoiseSource noise)
        {
            family.Events.Add($"augment {reference.Index}");
            float[] eps = noise.Next(reference.Rows.Length);
            for (int i = 0; i < eps.Length; i++) reference.Rows[i] = 0.999f * reference.Rows[i] + 0.001f * eps[i];
        }
    }

    private sealed record FakeBytes(long Conditioner, long Denoiser, long Vae, long ConditionWork, long DenoiseWork, long VaeWork);

    private sealed class FakeFamily : IDiffusionFamily
    {
        public FakeFamily()
        {
            References = new FakePolicy(this);
        }

        public List<string> Events { get; } = new();
        public FakeBytes Bytes { get; init; } = new(18, 40, 1, 1, 3, 1);
        public int Created { get; private set; }
        public FakeConditioner Conditioner { get; private set; }
        public FakeDenoiser Denoiser { get; private set; }
        public FakeVae Vae { get; private set; }

        public string Id => "fake-diffusion";
        public string DisplayName => "Fake";
        public DiffusionGeometry Geometry { get; init; } = new()
        {
            LatentChannels = 2, VaeFactor = 4, Patch = 1, SizeMultiple = 8, DefaultWidth = 32, DefaultHeight = 16, MaxReferences = 2,
        };
        public DiffusionGuidance Guidance { get; init; } = DiffusionGuidance.None;
        public (int Min, int Max)? ReferenceFloorRange { get; init; }
        public bool ReusesReferenceKv { get; init; }
        public bool ReusesTextEncoderKv { get; init; }
        public SamplingRecipe DefaultRecipe { get; init; } = new()
        {
            Schedule = DiffusionSchedule.ComfySimpleOverGrid, Steps = 3, Grid = new[] { 1f, 0.7f, 0.3f, 0f }, Heads = HeadPolicy.GridInterval,
        };
        public IReferencePolicy References { get; }

        public IConditioner CreateConditioner(DiffusionLoad load) { Created++; return Conditioner = new FakeConditioner(this); }
        public IDenoiser CreateDenoiser(DiffusionLoad load) { Created++; return Denoiser = new FakeDenoiser(this); }
        public IVaeCodec CreateVae(DiffusionLoad load) { Created++; return Vae = new FakeVae(this); }
        public INoiseSource Noise(long seed) => new RecordingNoise(this, seed);

        /// <summary>The pictures each request's noise was keyed to.</summary>
        public List<RgbImage[]> NoisePictures { get; } = new();

        public INoiseSource Noise(DiffusionRequest request)
        {
            NoisePictures.Add(request.References.Select(r => r.Image).ToArray());
            return Noise(request.Seed);
        }

        public DiffusionCanvas ResolveCanvas(DiffusionRequest request, EditMask mask)
        {
            if (mask != null)
            {
                var (w, h) = mask.SamplingDimensions(mask.Source.Width, mask.Source.Height, Geometry.SizeMultiple);
                return new DiffusionCanvas((w, h), (mask.Source.Width, mask.Source.Height));
            }
            return DiffusionCanvas.TextToImage(request, Geometry, DisplayName);
        }

        public DiffusionLayout Pack(ConditioningSet text, IReadOnlyList<LatentRef> references, LatentShape target, StepState step)
        {
            int referenceRows = references.Sum(r => r.Rows.Length / Geometry.ValuesPerToken);
            int targetRows = target.Height * target.Width;
            return new DiffusionLayout { Rows = text.Rows + referenceRows + targetRows, TargetStart = text.Rows + referenceRows, TargetRows = targetRows };
        }

        public float[] ToRows(LatentTensor latent) => ToHwc(latent.Data, latent.Shape);

        public LatentTensor FromRows(float[] rows, LatentShape shape)
        {
            var chw = new float[shape.Count];
            int plane = shape.Height * shape.Width;
            for (int c = 0; c < shape.Channels; c++)
                for (int i = 0; i < plane; i++)
                    chw[c * plane + i] = rows[i * shape.Channels + c];
            return new LatentTensor(shape, chw);
        }

        public (float[] Weights, int ValuesPerWeight) MaskRows(float[] cellWeights, LatentShape shape) => (cellWeights, shape.Channels);

        public static float[] ToHwc(float[] chw, LatentShape shape)
        {
            var rows = new float[shape.Count];
            int plane = shape.Height * shape.Width;
            for (int c = 0; c < shape.Channels; c++)
                for (int i = 0; i < plane; i++)
                    rows[i * shape.Channels + c] = chw[c * plane + i];
            return rows;
        }
    }

    private static DiffusionPipeline Pipeline(FakeFamily family, long? spare = null, List<string> log = null)
        => new(family, new DiffusionLoad { Backend = BackendType.Cpu },
            new ResidencyPlanner(() => spare, line => log?.Add(line)), line => log?.Add(line));

    private static RgbImage Picture(int width, int height, Func<int, int, float> value)
    {
        var pixels = new float[width * height * 3];
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                for (int c = 0; c < 3; c++) pixels[(y * width + x) * 3 + c] = value(x, y);
        return new RgbImage(width, height, pixels);
    }

    private static uint[] Bits(float[] values) => values.Select(BitConverter.SingleToUInt32Bits).ToArray();

    // ---- text to image

    [Fact]
    public void TextToImageDrawsOnlyTheTargetNoiseAndRunsTheEulerLoopOnTheRecipesSigmas()
    {
        var family = new FakeFamily();
        var progress = new List<DiffusionProgress>();
        using var pipeline = Pipeline(family);
        DiffusionResult result = pipeline.Run(new DiffusionRequest { Prompt = "a cat", Seed = 1234, Progress = progress.Add });

        // 32x16 pixels: 8x4 cells of 2 channels, drawn once from a fresh generator, as the legacy pipeline did.
        var shape = new LatentShape(2, 1, 4, 8);
        float[] x = FakeFamily.ToHwc(TorchCpuRandn.Normal(shape.Count, 1234), shape);
        float[] sigmas = DiffusionSchedules.ComfySimpleOverGrid(family.DefaultRecipe.Grid, 3);
        float condition = "a cat".Length * 0.25f;
        for (int i = 0; i < 3; i++)
        {
            float dt = sigmas[i + 1] - sigmas[i];
            for (int k = 0; k < x.Length; k++) x[k] += FakeDenoiser.Velocity(x[k], condition, i) * dt;
        }
        Assert.Equal(Bits(family.FromRows(x, shape).Data), Bits(family.Vae.LastDecoded.Data));
        Assert.Equal((32, 16), (result.Image.Width, result.Image.Height));

        Assert.Equal(new[] { "condition 'a cat' 0", "noise 64", "step 0", "step 1", "step 2", "decode" },
            family.Events.Where(e => !e.StartsWith("release")).ToArray());
        Assert.Equal(new[]
        {
            new DiffusionProgress(DiffusionPhase.Prepare), new DiffusionProgress(DiffusionPhase.Condition),
            new DiffusionProgress(DiffusionPhase.Denoise),
            new DiffusionProgress(DiffusionPhase.Denoise, 1, 3), new DiffusionProgress(DiffusionPhase.Denoise, 2, 3),
            new DiffusionProgress(DiffusionPhase.Denoise, 3, 3),
            new DiffusionProgress(DiffusionPhase.Decode), new DiffusionProgress(DiffusionPhase.Composite),
        }, progress);
        Assert.Equal(new[] { (0, 1), (1, 2), (2, 3) }, family.Denoiser.Steps.Select(s => (s.HeadStart, s.HeadStop)));
        Assert.Equal(Bits(sigmas), Bits(result.Recipe.Sigmas));
        Assert.Equal(3, result.Recipe.Steps);
        Assert.Equal(3, result.Timings.Steps.Count);
        Assert.True(result.Residency.KeepsAll);
        Assert.Null(result.Residency.Budget);
    }

    [Fact]
    public void ARunIsReproducibleAndTheSeedChangesIt()
    {
        float[] Run(long seed)
        {
            var family = new FakeFamily();
            using var pipeline = Pipeline(family);
            pipeline.Run(new DiffusionRequest { Prompt = "p", Seed = seed });
            return family.Vae.LastDecoded.Data;
        }
        Assert.Equal(Run(7), Run(7));
        Assert.NotEqual(Run(7), Run(8));
    }

    [Fact]
    public void ComponentsAreMadeOnceAndKeptBetweenRequests()
    {
        var family = new FakeFamily();
        using (var pipeline = Pipeline(family))
        {
            pipeline.Run(new DiffusionRequest { Prompt = "one" });
            pipeline.Run(new DiffusionRequest { Prompt = "two", Width = 16, Height = 8 });
            Assert.Equal(3, family.Created);
            Assert.True(pipeline.IsResident(DiffusionComponent.Denoiser));
            Assert.DoesNotContain(family.Events, e => e.StartsWith("release"));
        }
        Assert.Contains("dispose denoiser", family.Events);
        Assert.Contains("dispose conditioner", family.Events);
    }

    [Fact]
    public void BetweenStepsRunsBeforeEveryStepButTheFirst()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        int calls = 0;
        pipeline.Run(new DiffusionRequest { Prompt = "p" }, default, () =>
        {
            calls++;
            family.Events.Add("checkpoint");
        });
        Assert.Equal(2, calls);
        Assert.Equal(new[] { "step 0", "checkpoint", "step 1", "checkpoint", "step 2" },
            family.Events.Where(e => e.StartsWith("step") || e == "checkpoint").ToArray());
    }

    // ---- refusals

    [Fact]
    public void ADistilledFamilyRefusesGuidanceAndANegativePrompt()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        Assert.Equal("Fake is guidance-distilled: cfg must be 1 (or left unset).",
            Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Cfg = 2f })).Message);
        Assert.Equal("Fake takes no negative prompt.",
            Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { NegativePrompt = "blurry" })).Message);
        Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Steps = -1 }));
        Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Width = 32 }));
        Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Width = 36, Height = 16 }));
        // Refused before any component is made or any noise drawn.
        Assert.Equal(0, family.Created);
        Assert.Empty(family.Events);
        // Whitespace is no negative prompt; guidance 1 is the default.
        pipeline.Run(new DiffusionRequest { Cfg = 1f, NegativePrompt = " " });
    }

    [Fact]
    public void ReferencesBeyondTheFamilysCapAreRefused()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        var picture = new DiffusionReference(Picture(32, 16, (_, _) => .5f));
        var error = Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { References = new[] { picture, picture, picture } }));
        Assert.Equal("Fake takes at most 2 reference images; this request has 3.", error.Message);
        var textOnly = new FakeFamily { Geometry = family.Geometry with { MaxReferences = 0 } };
        using var other = Pipeline(textOnly);
        Assert.Equal("Fake does not edit images; drop the reference images.",
            Assert.Throws<ArgumentException>(() => other.Run(new DiffusionRequest { References = new[] { picture } })).Message);
    }

    // ---- references and the stream's order of draws

    [Fact]
    public void ReferencesDrawTheirPosteriorsBeforeTheTargetNoiseAndAugmentAfterIt()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        var progress = new List<DiffusionPhase>();
        pipeline.Run(new DiffusionRequest
        {
            Prompt = "edit",
            References = new[] { new DiffusionReference(Picture(16, 8, (x, y) => x * .01f)), new DiffusionReference(Picture(8, 16, (_, _) => .2f)) },
            Seed = 5,
            Progress = p => progress.Add(p.Phase),
        });
        Assert.Equal(new[]
        {
            "condition 'edit' 2",
            "encode 16x8", "posterior 0", "noise 16",
            "encode 8x16", "posterior 1", "noise 16",
            "noise 64",
            "augment 0", "noise 16", "augment 1", "noise 16",
            "step 0", "step 1", "step 2", "decode",
        }, family.Events.ToArray());
        Assert.Equal(new[] { DiffusionPhase.Prepare, DiffusionPhase.Condition, DiffusionPhase.EncodeReferences, DiffusionPhase.Denoise },
            progress.Distinct().Take(4));
    }

    [Fact]
    public void AnEditsTargetNoiseIsNotTheTextToImageNoiseAtTheSameSeed()
    {
        // diffusers' order: the posterior samples come first, so an edit never restarts from its source's noise.
        var t2i = new FakeFamily();
        using (var p = Pipeline(t2i)) p.Run(new DiffusionRequest { Seed = 9 });
        var edit = new FakeFamily();
        using (var p = Pipeline(edit))
            p.Run(new DiffusionRequest { Seed = 9, References = new[] { new DiffusionReference(Picture(32, 16, (_, _) => 0f)) } });
        Assert.NotEqual(t2i.Vae.LastDecoded.Data, edit.Vae.LastDecoded.Data);
    }

    // ---- work a later request presents again

    private static DiffusionRequest Edit(string prompt, long seed, params RgbImage[] pictures) => new()
    {
        Prompt = prompt, Seed = seed, References = pictures.Select(p => new DiffusionReference(p)).ToArray(),
    };

    [Fact]
    public void ARepeatedEditReusesItsConditioningAndPosteriorsAndDrawsTheSameBits()
    {
        RgbImage a = Picture(16, 8, (x, y) => x * .01f), b = Picture(8, 16, (_, y) => y * .02f);
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        DiffusionResult first = pipeline.Run(Edit("edit", 5, a, b));
        Assert.False(first.Timings.ReusedConditioning);
        Assert.Equal((0, 2), (first.Timings.ReusedEncodes, first.Timings.RanEncodes));
        family.Events.Clear();

        // Another seed: the stream's draws are the request's own, the encodes are not repeated.
        DiffusionResult second = pipeline.Run(Edit("edit", 6, a, b));
        Assert.DoesNotContain(family.Events, e => e.StartsWith("condition", StringComparison.Ordinal) || e.StartsWith("encode", StringComparison.Ordinal));
        Assert.Equal(new[] { "posterior 0", "noise 16", "posterior 1", "noise 16", "noise 64" }, family.Events.Take(5));
        Assert.True(second.Timings.ReusedConditioning);
        Assert.Equal((2, 0), (second.Timings.ReusedEncodes, second.Timings.RanEncodes));
        Assert.Equal(1, second.Timings.ConditioningRows);

        // The same bits as a pipeline that never saw the first request.
        var fresh = new FakeFamily();
        using var other = Pipeline(fresh);
        other.Run(Edit("edit", 6, a, b));
        Assert.Equal(Bits(fresh.Vae.LastDecoded.Data), Bits(family.Vae.LastDecoded.Data));
        Assert.Equal((1, 1L, 2, 2L), pipeline.MemoStats);
    }

    [Fact]
    public void ANewPromptOrPictureEncodesOnlyWhatChanged()
    {
        RgbImage a = Picture(16, 8, (x, y) => x * .01f), b = Picture(8, 16, (_, y) => y * .02f);
        RgbImage c = Picture(8, 16, (_, y) => y * .03f);
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        pipeline.Run(Edit("edit", 5, a, b));

        family.Events.Clear();
        pipeline.Run(Edit("another edit", 5, a, b));
        Assert.Contains("condition 'another edit' 2", family.Events);
        Assert.DoesNotContain(family.Events, e => e.StartsWith("encode", StringComparison.Ordinal));

        // A new second picture: its own encode; the first picture's posterior is the memo's, and the conditioning (whose
        // pictures changed) is encoded again.
        family.Events.Clear();
        DiffusionResult result = pipeline.Run(Edit("edit", 5, a, c));
        Assert.Contains("condition 'edit' 2", family.Events);
        Assert.Equal(new[] { "encode 8x16" }, family.Events.Where(e => e.StartsWith("encode", StringComparison.Ordinal)));
        Assert.Equal((1, 1), (result.Timings.ReusedEncodes, result.Timings.RanEncodes));
    }

    [Fact]
    public void AMemoHandsOutCopiesAndKeepsItsBounds()
    {
        var memo = new LruMemo<float[]>(2, 64, v => v.LongLength * sizeof(float), v => (float[])v.Clone());
        float[] kept = { 1f, 2f };
        memo.Add("a", kept);
        kept[0] = 9f;                                   // the caller's array is not the memo's
        Assert.True(memo.TryGet("a", out float[] got));
        got[1] = 7f;                                    // nor is what it hands out
        Assert.True(memo.TryGet("a", out float[] again));
        Assert.Equal(new[] { 1f, 2f }, again);
        memo.Add("b", new float[4]);
        memo.Add("c", new float[4]);                    // three entries: the least recent ("a") goes
        Assert.False(memo.TryGet("a", out _));
        memo.Add("d", new float[17]);                   // larger than the byte bound alone: not kept
        Assert.False(memo.TryGet("d", out _));
        Assert.Equal(2, memo.Count);
        Assert.NotEqual(ContentKey.Of(Picture(8, 8, (_, _) => 0f)), ContentKey.Of(Picture(8, 8, (x, _) => x == 7 ? 1e-7f : 0f)));
        Assert.NotEqual(ContentKey.Of("p", new[] { "x", "y" }), ContentKey.Of("p", new[] { "y", "x" }));
    }

    [Fact]
    public void OnlyAFamilyWithAReferenceFloorTakesOneWithinItsRange()
    {
        RgbImage a = Picture(16, 8, (x, y) => x * .01f);
        DiffusionRequest Asking(int floor) => new() { Prompt = "edit", Seed = 5, References = new[] { new DiffusionReference(a) }, ReferenceFloor = floor };
        var plain = new FakeFamily();
        using (var p = Pipeline(plain))
        {
            var error = Assert.Throws<ArgumentException>(() => p.Run(Asking(512)));
            Assert.Equal("Fake scales its references by its own rules; it takes no reference floor.", error.Message);
            Assert.Empty(plain.Events);
        }

        var family = new FakeFamily { ReferenceFloorRange = (256, 1024) };
        using var pipeline = Pipeline(family);
        var low = Assert.Throws<ArgumentException>(() => pipeline.Run(Asking(128)));
        Assert.Equal("Fake's reference floor must be between 256 and 1024 pixels (its own is 1024); got 128.", low.Message);
        Assert.Throws<ArgumentException>(() => pipeline.Run(Asking(1100)));
        Assert.Empty(family.Events);
        pipeline.Run(Asking(512));
        Assert.Equal("reference floor 512", family.Events[0]);
    }

    /// <summary>The approximate reference key/value reuse is an opt-in only a family that declares it takes, for an edit:
    /// every step's inputs and the denoise's workload carry it; the default carries nothing.</summary>
    [Fact]
    public void OnlyAFamilyThatReusesReferenceKeysTakesTheRequestAndEveryStepCarriesIt()
    {
        RgbImage a = Picture(16, 8, (x, y) => x * .01f);
        DiffusionRequest Asking(bool pictures) => new()
        {
            Prompt = "edit", Seed = 5, ReuseReferenceKv = true,
            References = pictures ? new[] { new DiffusionReference(a) } : Array.Empty<DiffusionReference>(),
        };
        var plain = new FakeFamily();
        using (var p = Pipeline(plain))
        {
            var error = Assert.Throws<ArgumentException>(() => p.Run(Asking(true)));
            Assert.Equal("Fake takes no reference key/value reuse; every step computes every row.", error.Message);
            Assert.Empty(plain.Events);
        }

        var family = new FakeFamily { ReusesReferenceKv = true };
        using var pipeline = Pipeline(family);
        var none = Assert.Throws<ArgumentException>(() => pipeline.Run(Asking(false)));
        Assert.Equal("Fake's reference key/value reuse keeps an edit's reference pictures; this request has none.", none.Message);
        Assert.Empty(family.Events);
        pipeline.Run(Asking(true));
        Assert.Equal(3, family.Denoiser.Reuse.Count);
        Assert.All(family.Denoiser.Reuse, Assert.True);
        Assert.True(family.Denoiser.WorkloadReuse);

        family.Denoiser.Reuse.Clear();
        pipeline.Run(new DiffusionRequest { Prompt = "edit", Seed = 5, References = new[] { new DiffusionReference(a) } });
        Assert.All(family.Denoiser.Reuse, Assert.False);
        Assert.False(family.Denoiser.WorkloadReuse);
    }

    /// <summary>The approximate text-encoder key/value reuse is an opt-in only a family that declares it takes, for an edit:
    /// the encode and the condition's workload carry it, the default carries nothing.</summary>
    [Fact]
    public void OnlyAFamilyThatReusesTextEncoderKeysTakesTheRequestAndTheEncodeCarriesIt()
    {
        RgbImage a = Picture(16, 8, (x, y) => x * .01f);
        DiffusionRequest Asking(bool pictures, string prompt = "edit") => new()
        {
            Prompt = prompt, Seed = 5, ReuseTextEncoderKv = true,
            References = pictures ? new[] { new DiffusionReference(a) } : Array.Empty<DiffusionReference>(),
        };
        var plain = new FakeFamily();
        using (var p = Pipeline(plain))
        {
            var error = Assert.Throws<ArgumentException>(() => p.Run(Asking(true)));
            Assert.Equal("Fake takes no text-encoder key/value reuse.", error.Message);
            Assert.Empty(plain.Events);
        }

        var family = new FakeFamily { ReusesTextEncoderKv = true };
        using var pipeline = Pipeline(family);
        var none = Assert.Throws<ArgumentException>(() => pipeline.Run(Asking(false)));
        Assert.Equal("Fake's text-encoder key/value reuse keeps an edit's pictures' rows; this request has none.", none.Message);
        Assert.Empty(family.Events);
        pipeline.Run(Asking(true));
        Assert.Equal(new[] { true }, family.Conditioner.TextReuse);
        Assert.True(family.Conditioner.WorkloadTextReuse);

        pipeline.Run(new DiffusionRequest { Prompt = "another", Seed = 5, References = new[] { new DiffusionReference(a) } });
        Assert.Equal(new[] { true, false }, family.Conditioner.TextReuse);
        Assert.False(family.Conditioner.WorkloadTextReuse);
    }

    /// <summary>A conditioning the approximate reuse made is kept apart: a request without the opt-in encodes its prompt and
    /// pictures again (the fresh bits), one with it takes either, the exact one first.</summary>
    [Fact]
    public void AnApproximateConditioningIsNotHandedToARequestWithoutTheOptIn()
    {
        RgbImage a = Picture(16, 8, (x, y) => x * .01f);
        DiffusionRequest Edit(bool reuse) => new()
        {
            Prompt = "edit", Seed = 5, ReuseTextEncoderKv = reuse, References = new[] { new DiffusionReference(a) },
        };
        var family = new FakeFamily { ReusesTextEncoderKv = true };
        using var pipeline = Pipeline(family);
        Assert.False(pipeline.Run(Edit(true)).Timings.ReusedConditioning);
        Assert.True(pipeline.Run(Edit(true)).Timings.ReusedConditioning);
        Assert.False(pipeline.Run(Edit(false)).Timings.ReusedConditioning);   // the approximate one is not its
        Assert.True(pipeline.Run(Edit(false)).Timings.ReusedConditioning);
        Assert.True(pipeline.Run(Edit(true)).Timings.ReusedConditioning);     // the exact one now
        Assert.Equal(new[] { true, false }, family.Conditioner.TextReuse);
    }

    // ---- guidance and contracts

    [Fact]
    public void AGuidedFamilyRunsBothBranchesAndCombinesThem()
    {
        var family = new FakeFamily { Guidance = DiffusionGuidance.Cfg };
        using var pipeline = Pipeline(family);
        pipeline.Run(new DiffusionRequest { Prompt = "sharp", NegativePrompt = "x", Cfg = 4f, Seed = 2 });
        Assert.Equal(6, family.Denoiser.Steps.Count);
        Assert.Contains("condition 'sharp' 0", family.Events);
        Assert.Contains("condition 'x' 0", family.Events);

        var shape = new LatentShape(2, 1, 4, 8);
        float[] x = FakeFamily.ToHwc(TorchCpuRandn.Normal(shape.Count, 2), shape);
        float[] sigmas = DiffusionSchedules.ComfySimpleOverGrid(family.DefaultRecipe.Grid, 3);
        float positive = "sharp".Length * 0.25f, negative = "x".Length * 0.25f;
        for (int i = 0; i < 3; i++)
        {
            float dt = sigmas[i + 1] - sigmas[i];
            for (int k = 0; k < x.Length; k++)
            {
                float c = FakeDenoiser.Velocity(x[k], positive, i), u = FakeDenoiser.Velocity(x[k], negative, i);
                x[k] += (u + 4f * (c - u)) * dt;
            }
        }
        Assert.Equal(Bits(family.FromRows(x, shape).Data), Bits(family.Vae.LastDecoded.Data));

        // Guidance 1 runs one branch, whatever the negative prompt.
        var single = new FakeFamily { Guidance = DiffusionGuidance.Cfg };
        using var other = Pipeline(single);
        other.Run(new DiffusionRequest { NegativePrompt = "x", Cfg = 1f });
        Assert.Equal(3, single.Denoiser.Steps.Count);
    }

    [Fact]
    public void ASpeedAdaptersContractFixesStepsSigmasAndHeads()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        var contract = new SamplingContract { Name = "fast", Sigmas = new[] { 1f, 0.5f, 0f }, Heads = HeadPolicy.ByStep };
        var adapters = new AdapterSet(new[] { new DiffusionAdapter { Name = "fast", Contract = contract } });
        DiffusionResult result = pipeline.Run(new DiffusionRequest { Adapters = adapters });
        Assert.Equal(2, result.Recipe.Steps);
        Assert.Equal(new[] { 1f, 0.5f, 0f }, result.Recipe.Sigmas);
        Assert.Equal(new[] { "fast" }, result.Recipe.Adapters);
        Assert.Equal(new[] { (1f, 0.5f, 0, 1), (0.5f, 0f, 1, 2) },
            family.Denoiser.Steps.Select(s => (s.Sigma, s.Next, s.HeadStart, s.HeadStop)));
        Assert.Contains("fast samples exactly 2 steps",
            Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Adapters = adapters, Steps = 6 })).Message);
    }

    // ---- masked edits

    [Fact]
    public void AMaskedEditKeepsTheSourceLatentAndPixelsExactlyWhereTheMaskKeeps()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        RgbImage source = Picture(32, 16, (x, y) => (x + 2 * y) / 64f);
        RgbImage mask = Picture(32, 16, (x, _) => x < 16 ? 1f : 0f);   // regenerate the left half, keep the right
        DiffusionResult result = pipeline.Run(new DiffusionRequest
        {
            Prompt = "repaint", Seed = 11,
            References = new[] { new DiffusionReference(source) },
            Mask = new EditMaskOptions { Mask = mask },
        });
        // The source latent is the posterior mean (the reference's own encode: same size as the canvas), never a sample.
        Assert.Single(family.Events, e => e.StartsWith("encode"));
        LatentPosterior mean = new FakeVae(family).Encode(source, default);
        LatentTensor decoded = family.Vae.LastDecoded;
        int plane = decoded.Shape.Height * decoded.Shape.Width;
        for (int c = 0; c < decoded.Shape.Channels; c++)
            for (int y = 0; y < decoded.Shape.Height; y++)
                for (int x = 0; x < decoded.Shape.Width; x++)
                {
                    int i = c * plane + y * decoded.Shape.Width + x;
                    if (x >= 4) Assert.Equal(mean.Mean[i], decoded.Data[i]);
                    else Assert.NotEqual(mean.Mean[i], decoded.Data[i]);
                }
        Assert.Equal((32, 16), (result.Image.Width, result.Image.Height));
        for (int y = 0; y < 16; y++)
            for (int x = 16; x < 32; x++)
                for (int c = 0; c < 3; c++)
                    Assert.Equal(source.Pixels[(y * 32 + x) * 3 + c], result.Image.Pixels[(y * 32 + x) * 3 + c]);
    }

    /// <summary>
    /// A transparent edit presents its references without the hidden RGB of fully transparent pixels, to the encoders and
    /// to the noise alike: flattened over gray for an RGB VAE, as RGBA with gray under alpha 0 for an RGBA VAE. Two sources
    /// that differ only there give the same picture; a default edit still hands the caller's pictures to the noise.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ATransparentEditPresentsItsReferencesWithoutHiddenRgb(bool vaeHasAlpha)
    {
        RgbImage Source(float hidden)
        {
            var pixels = new float[32 * 16 * 3];
            var alpha = new float[32 * 16];
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 32; x++)
                {
                    int i = y * 32 + x;
                    alpha[i] = x < 8 ? 0f : x < 12 ? .5f : 1f;
                    for (int c = 0; c < 3; c++) pixels[i * 3 + c] = x < 8 ? hidden : (x + y + c) / 64f;
                }
            return new RgbImage(32, 16, pixels, alpha);
        }
        RgbImage mask = Picture(32, 16, (x, _) => x < 16 ? 1f : 0f);
        RgbImage other = Picture(16, 16, (x, y) => (x * y) / 256f);
        var runs = new List<(FakeFamily Family, DiffusionResult Result, RgbImage Source)>();
        foreach (float hidden in new[] { 0f, 1f })
        {
            var family = new FakeFamily { Geometry = new FakeFamily().Geometry with { VaeHasAlpha = vaeHasAlpha } };
            using var pipeline = Pipeline(family);
            RgbImage source = Source(hidden);
            runs.Add((family, pipeline.Run(new DiffusionRequest
            {
                Prompt = "repaint", Seed = 5,
                References = new[] { new DiffusionReference(source), new DiffusionReference(other) },
                Mask = new EditMaskOptions { Mask = mask, PreserveSourceAlpha = true },
            }), source));
        }
        foreach (var (family, _, source) in runs)
        {
            RgbImage keyed = Assert.Single(family.NoisePictures)[0];
            Assert.Same(other, family.NoisePictures[0][1]);
            Assert.Equal((32, 16), (keyed.Width, keyed.Height));
            Assert.Equal(.5f, keyed.Pixels[0]);
            if (vaeHasAlpha) Assert.Same(source.Alpha, keyed.Alpha);
            else Assert.Null(keyed.Alpha);
            Assert.All(family.Vae.Encoded, image => Assert.Equal(vaeHasAlpha && image.Width == 32, image.Alpha != null));
        }
        Assert.Equal(Bits(runs[0].Family.NoisePictures[0][0].Pixels), Bits(runs[1].Family.NoisePictures[0][0].Pixels));
        Assert.Equal(runs[0].Family.Vae.Encoded.Count, runs[1].Family.Vae.Encoded.Count);
        for (int i = 0; i < runs[0].Family.Vae.Encoded.Count; i++)
            Assert.Equal(Bits(runs[0].Family.Vae.Encoded[i].Pixels), Bits(runs[1].Family.Vae.Encoded[i].Pixels));
        // Visible pixels and the alpha agree; hidden pixels keep their own source's RGB.
        RgbImage a = runs[0].Result.Image, b = runs[1].Result.Image;
        Assert.Equal(runs[0].Source.Alpha, a.Alpha);
        Assert.Equal(a.Alpha, b.Alpha);
        for (int i = 0; i < a.Alpha.Length; i++)
            for (int c = 0; c < 3; c++)
                if (a.Alpha[i] > 0) Assert.Equal(a.Pixels[i * 3 + c], b.Pixels[i * 3 + c]);
                else Assert.Equal((runs[0].Source.Pixels[i * 3 + c], runs[1].Source.Pixels[i * 3 + c]), (a.Pixels[i * 3 + c], b.Pixels[i * 3 + c]));

        // The default edit is unchanged: the encoders and the noise get the caller's pictures.
        var plain = new FakeFamily { Geometry = new FakeFamily().Geometry with { VaeHasAlpha = vaeHasAlpha } };
        using (var pipeline = Pipeline(plain))
        {
            RgbImage source = Source(1f);
            pipeline.Run(new DiffusionRequest
            {
                Prompt = "repaint", Seed = 5,
                References = new[] { new DiffusionReference(source) },
                Mask = new EditMaskOptions { Mask = mask },
            });
            Assert.Same(source, Assert.Single(plain.NoisePictures)[0]);
            Assert.Same(source, Assert.Single(plain.Vae.Encoded));
        }
    }

    [Fact]
    public void AnEmptyMaskReturnsTheSourceWithoutMakingAComponent()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        RgbImage source = Picture(32, 16, (x, y) => (x * y) / 512f);
        DiffusionResult result = pipeline.Run(new DiffusionRequest
        {
            References = new[] { new DiffusionReference(source) },
            Mask = new EditMaskOptions { Mask = Picture(32, 16, (_, _) => 0f) },
        });
        Assert.Equal(0, family.Created);
        Assert.Empty(family.Events);
        Assert.Null(result.Residency);
        Assert.Equal(source.Pixels, result.Image.Pixels);
        Assert.NotSame(source.Pixels, result.Image.Pixels);
    }

    [Fact]
    public void AFullMaskIsAnUnmaskedEditReturnedOnTheSourceCanvas()
    {
        var family = new FakeFamily();
        RgbImage source = Picture(32, 16, (x, y) => (x + y) / 48f);
        var reference = new[] { new DiffusionReference(source) };
        using (var pipeline = Pipeline(family))
            pipeline.Run(new DiffusionRequest { Seed = 3, References = reference, Mask = new EditMaskOptions { Mask = Picture(32, 16, (_, _) => 1f) } });
        float[] masked = family.Vae.LastDecoded.Data;
        // No source encode beyond the reference's own and no reinjection: the same latent as the unmasked edit.
        Assert.Single(family.Events, e => e.StartsWith("encode"));
        var plain = new FakeFamily();
        using (var pipeline = Pipeline(plain))
            pipeline.Run(new DiffusionRequest { Seed = 3, References = reference });
        Assert.Equal(Bits(plain.Vae.LastDecoded.Data), Bits(masked));
    }

    [Fact]
    public void AMaskWithoutAPictureIsRefused()
    {
        using var pipeline = Pipeline(new FakeFamily());
        Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Mask = new EditMaskOptions { Mask = Picture(32, 16, (_, _) => 1f) } }));
        Assert.Throws<ArgumentException>(() => pipeline.Run(new DiffusionRequest { Mask = new EditMaskOptions { MaskInvert = true } }));
    }

    // ---- previews

    [Fact]
    public void PreviewsDecodeTheCleanEstimateOnQwensInterval()
    {
        var family = new FakeFamily { DefaultRecipe = new FakeFamily().DefaultRecipe with { Grid = new[] { 1f, .8f, .6f, .4f, .2f, 0f }, Steps = 5 } };
        using var pipeline = Pipeline(family);
        var previews = new List<int>();
        pipeline.Run(new DiffusionRequest
        {
            PreviewCount = 2,
            Progress = p => { if (p.IsStep && p.Preview is RgbImage) previews.Add(p.Step); },
        });
        // interval (5 + 2) / 3 = 2: steps 2 and 4 (never the last).
        Assert.Equal(new[] { 2, 4 }, previews);
        Assert.Equal(2, family.Vae.Previews);
        // Without a progress sink nothing is decoded early.
        var quiet = new FakeFamily();
        using var other = Pipeline(quiet);
        other.Run(new DiffusionRequest { PreviewCount = 3 });
        Assert.Equal(0, quiet.Vae.Previews);
    }

    // ---- cancellation

    [Fact]
    public void ACancelledRunReleasesActivationsAndKeepsWeights()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        using var cancel = new CancellationTokenSource();
        Assert.ThrowsAny<OperationCanceledException>(() => pipeline.Run(new DiffusionRequest
        {
            Progress = p => { if (p.IsStep && p.Step == 1) cancel.Cancel(); },
        }, cancel.Token));
        Assert.Equal(new[] { "step 0" }, family.Events.Where(e => e.StartsWith("step")).ToArray());
        Assert.DoesNotContain("decode", family.Events);
        Assert.Contains("release denoiser workspace", family.Events);
        Assert.Contains("release conditioner workspace", family.Events);
        Assert.DoesNotContain("release denoiser", family.Events);
        Assert.True(pipeline.IsResident(DiffusionComponent.Denoiser));
        // The pipeline goes on serving.
        family.Events.Clear();
        pipeline.Run(new DiffusionRequest());
        Assert.Contains("decode", family.Events);
    }

    [Fact]
    public void ACancelledTokenStopsBeforeAnyComponentRuns()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family);
        Assert.ThrowsAny<OperationCanceledException>(() => pipeline.Run(new DiffusionRequest(), new CancellationToken(canceled: true)));
        Assert.DoesNotContain(family.Events, e => e.StartsWith("condition") || e.StartsWith("noise"));
    }

    // ---- cancellation through the image models: a request's token (QwenImageParams.CancellationToken) reaches the runtime

    /// <summary>
    /// Qwen-Image-2.1 (no constructor ran, its pipeline the fake family's): a token cancelled during step 1 stops the picture
    /// before step 2, from the token alone (the step callback does not throw), and the phase workspaces are released.
    /// </summary>
    [Fact]
    public void AQwenImagePictureCancelledDuringAStepStopsBeforeTheNextAndReleasesTheWorkspaces()
    {
        var family = new FakeFamily();
        QwenImage21DiffusionModel model = QwenImage21TurboTests.ModelOf(QwenImageVariant.Base, backend: BackendType.GgmlMetal);
        SetField(typeof(QwenImage21DiffusionModel), model, "_pipeline", Pipeline(family));
        ACancelDuringStepOneStopsBeforeStepTwo(family, p => model.GenerateImage("a cat", p));
    }

    /// <summary>MiniMax-H3-Image, the same: the token reaches its pipeline.</summary>
    [Fact]
    public void AMiniMaxH3ImagePictureCancelledDuringAStepStopsBeforeTheNextAndReleasesTheWorkspaces()
    {
        var family = new FakeFamily();
        var model = (MiniMaxH3ImageDiffusionModel)RuntimeHelpers.GetUninitializedObject(typeof(MiniMaxH3ImageDiffusionModel));
        // What the constructor would have set; the pipeline runs the fake family.
        SetField(typeof(MiniMaxH3ImageDiffusionModel), model, "_family", new MiniMaxH3ImageFamily(MiniMaxH3ImageSampling.ReleaseSigmas));
        SetField(typeof(MiniMaxH3ImageDiffusionModel), model, "_generationLock", new object());
        SetField(typeof(MiniMaxH3ImageDiffusionModel), model, "_adapters", AdapterSet.Empty);
        SetField(typeof(MiniMaxH3ImageDiffusionModel), model, "_pipeline", Pipeline(family));
        ACancelDuringStepOneStopsBeforeStepTwo(family, p => model.GenerateImage("a cat", p));
    }

    private static void ACancelDuringStepOneStopsBeforeStepTwo(FakeFamily family, Func<QwenImageParams, RgbImage> run)
    {
        using var cancel = new CancellationTokenSource();
        var steps = new List<int>();
        var p = new QwenImageParams
        {
            CancellationToken = cancel.Token,
            // Only cancels: a host's step callback used to have to throw to stop a picture.
            OnStep = (step, _, _) => { steps.Add(step); if (step == 1) cancel.Cancel(); },
        };
        Assert.ThrowsAny<OperationCanceledException>(() => run(p));
        Assert.Equal(new[] { 1 }, steps);
        Assert.Equal(new[] { "step 0" }, family.Events.Where(e => e.StartsWith("step")).ToArray());
        Assert.DoesNotContain("decode", family.Events);
        Assert.Contains("release denoiser workspace", family.Events);
        Assert.Contains("release conditioner workspace", family.Events);
        // The weights stay resident, and the model goes on serving.
        Assert.DoesNotContain("release denoiser", family.Events);
        family.Events.Clear();
        RgbImage next = run(new QwenImageParams());
        Assert.Equal(3, family.Events.Count(e => e.StartsWith("step")));
        Assert.Contains("decode", family.Events);
        Assert.Equal((32, 16), (next.Width, next.Height));
    }

    private static void SetField(Type owner, object target, string field, object value) =>
        (owner.GetField(field, BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingFieldException(owner.Name, field))
            .SetValue(target, value);

    // ---- residency

    [Fact]
    public void OnADeviceThatCannotHoldEverythingTheConditionerGoesBeforeTheDenoiserAndComesBackAfterIt()
    {
        // An A40's bf16 numbers (GB): text encoder 18, DiT 40, VAE 1; 46 free with nothing loaded.
        var family = new FakeFamily();
        long held = 0;
        var log = new List<string>();
        var planner = new ResidencyPlanner(() => 46 - held, log.Add);
        using var pipeline = new DiffusionPipeline(family, new DiffusionLoad { Backend = BackendType.GgmlCuda }, planner, log.Add);
        DiffusionResult first = pipeline.Run(new DiffusionRequest { Prompt = "one" });
        Assert.False(first.Residency.KeepsAll);
        Assert.True(first.Residency.Fits);
        int released = family.Events.IndexOf("release conditioner"), step = family.Events.IndexOf("step 0");
        Assert.True(released >= 0 && released < step, string.Join(", ", family.Events));
        Assert.False(pipeline.IsResident(DiffusionComponent.Conditioner));
        Assert.True(pipeline.IsResident(DiffusionComponent.Denoiser));

        // The next request needs the conditioner again: the denoiser (needed later) makes the room, not the VAE.
        held = 40 + 1 + 3 + 1;
        family.Events.Clear();
        DiffusionResult second = pipeline.Run(new DiffusionRequest { Prompt = "two" });
        int denoiserGone = family.Events.IndexOf("release denoiser"), condition = family.Events.IndexOf("condition 'two' 0");
        Assert.True(denoiserGone >= 0 && denoiserGone < condition, string.Join(", ", family.Events));
        Assert.DoesNotContain("release vae", family.Events);
        // Each decision is logged once: the first request's, then the steady state's.
        Assert.Equal(new[]
        {
            "[diffusion-residency] 32x16, 0 reference(s): before Denoise: release the conditioner",
            "[diffusion-residency] 32x16, 0 reference(s): before Condition: release the denoiser; before Denoise: release the conditioner",
        }, log.Where(l => l.StartsWith("[diffusion-residency]")).Select(l => l[..l.IndexOf(" (peak", StringComparison.Ordinal)]));
    }

    [Fact]
    public void APhaseThatFailsIsNoLongerCountedAsResident()
    {
        // A device failure inside the denoise (on the RTX A4500: a compute allocation another process's memory made fail).
        // Which of the denoiser's device copies exist is no longer known: they are released and the next plan does not count
        // them as held, so it is not made against memory the device does not have. A cancelled run keeps its weights.
        // A device that holds everything, so no plan releases anything: a release seen here is the failure's.
        var family = new FakeFamily();
        using var pipeline = Pipeline(family, spare: 100);
        pipeline.Run(new DiffusionRequest { Prompt = "first" });
        Assert.True(pipeline.IsResident(DiffusionComponent.Denoiser));
        Assert.DoesNotContain(family.Events, e => e.StartsWith("release") && !e.EndsWith("workspace"));

        family.Denoiser.FailNext = new InvalidOperationException("graph builder: failed to allocate the graph's compute memory.");
        family.Events.Clear();
        Assert.Throws<InvalidOperationException>(() => pipeline.Run(new DiffusionRequest { Prompt = "fails" }));
        Assert.Equal(new[] { "release denoiser" }, family.Events.Where(e => e.StartsWith("release") && !e.EndsWith("workspace")));
        Assert.False(pipeline.IsResident(DiffusionComponent.Denoiser));
        Assert.True(pipeline.IsResident(DiffusionComponent.Conditioner));
        Assert.True(pipeline.IsResident(DiffusionComponent.Vae));

        family.Events.Clear();
        using var cancel = new CancellationTokenSource();
        Assert.ThrowsAny<OperationCanceledException>(() =>
            pipeline.Run(new DiffusionRequest { Prompt = "cancelled" }, cancel.Token, betweenSteps: cancel.Cancel));
        Assert.Contains("step 0", family.Events);
        Assert.DoesNotContain("release denoiser", family.Events);
        Assert.True(pipeline.IsResident(DiffusionComponent.Denoiser));
    }

    [Fact]
    public void ARequestWhosePhaseCannotFitTheFreeDeviceMemoryIsRefusedBeforeAnyPhaseRuns()
    {
        // The DiT's 40 and its step's 3 on a device with 42 free: no release makes the denoise fit (on ggml-cuda the run
        // would end inside a kernel), so nothing is uploaded or run.
        var family = new FakeFamily();
        var log = new List<string>();
        var planner = new ResidencyPlanner(() => 40, log.Add, freeBytes: () => 42);
        using var pipeline = new DiffusionPipeline(family, new DiffusionLoad { Backend = BackendType.GgmlCuda }, planner, log.Add);
        var error = Assert.Throws<RequestRefusedException>(() => pipeline.Run(new DiffusionRequest { Prompt = "big" }));
        Assert.Contains("cannot run 32x16 on this device: its denoise alone needs", error.Message);
        Assert.DoesNotContain(family.Events, e => e.StartsWith("condition") || e.StartsWith("step") || e.StartsWith("decode"));
        Assert.False(pipeline.IsResident(DiffusionComponent.Conditioner));
        Assert.False(pipeline.IsResident(DiffusionComponent.Denoiser));
        Assert.Contains(log, l => l.StartsWith("[diffusion-residency]") && l.Contains("refused: Denoise needs"));
    }

    [Fact]
    public void APlanOverItsBudgetIsNotRefusedWhileThePhaseFitsTheFreeMemory()
    {
        // The budget keeps headroom (40 of 46 free); the denoise needs 43: over the budget, within the device. Such a run
        // fits (bf16 at 4096x4096 on the A40: 42.6 GiB peak with the plan over its budget), so it runs.
        var family = new FakeFamily();
        var planner = new ResidencyPlanner(() => 40, _ => { }, freeBytes: () => 46);
        using var pipeline = new DiffusionPipeline(family, new DiffusionLoad { Backend = BackendType.GgmlCuda }, planner, _ => { });
        DiffusionResult result = pipeline.Run(new DiffusionRequest { Prompt = "edge" });
        Assert.False(result.Residency.Fits);
        Assert.False(result.Residency.Refused);
        Assert.Contains("step 0", family.Events);
    }

    [Fact]
    public void WithoutAFreeMemoryReadingNothingIsRefused()
    {
        var family = new FakeFamily();
        using var pipeline = Pipeline(family, spare: 10);
        DiffusionResult result = pipeline.Run(new DiffusionRequest());
        Assert.Null(result.Residency.Capacity);
        Assert.False(result.Residency.Refused);
    }

    [Fact]
    public void OnADeviceThatHoldsEverythingNothingIsReleased()
    {
        var family = new FakeFamily();
        var log = new List<string>();
        using var pipeline = Pipeline(family, spare: 94, log: log);
        pipeline.Run(new DiffusionRequest());
        pipeline.Run(new DiffusionRequest());
        Assert.DoesNotContain(family.Events, e => e.StartsWith("release"));
        // One decision, logged once.
        Assert.Single(log, l => l.StartsWith("[diffusion-residency]"));
    }
}
