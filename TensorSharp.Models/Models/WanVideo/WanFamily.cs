// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Wan 2.1 / 2.2 on the diffusion runtime's video pipeline. The family resolves a request into the official recipes (diffusers
// WanPipeline / WanImageToVideoPipeline), as the retired WanVideoPipeline did:
//   - Wan 2.1 T2V: flow shift 3/5/8, cfg 6.0, 16 fps.
//   - Wan 2.2 TI2V-5B: cfg 5.0, shift 5.0, 24 fps; image-to-video replaces the first latent frame with the VAE-encoded image
//     every step and modulates its tokens at timestep 0 (diffusers expand_timesteps).
//   - Wan 2.2 A14B: two DiT experts switched at a timestep boundary (0.9 i2v / 0.875 t2v) with per-expert cfg; image-to-video
//     concatenates a 4-channel first-frame mask and the VAE-encoded [image, zeros...] clip (36-channel input).
// A step-distilled checkpoint or LoRA (Turbo, Lightning, lightx2v, FastWan, ...) replaces the recipe with its step count and no
// guidance. The pipeline runs the phases, the sampler (UniPC or Euler) and the residency; the denoiser runs the guidance.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling.Diffusion;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>A resolved Wan clip: its geometry, recipe and guidance, and what its phases made (conditioning tokens, the cached
    /// guidance delta).</summary>
    internal sealed class WanJob : DiffusionVideoJob
    {
        public required VideoGenerationParams Request { get; init; }
        public required string Prompt { get; init; }
        public required string NegativePrompt { get; init; }
        public required int Width { get; init; }
        public required int Height { get; init; }
        public required int Frames { get; init; }
        public required int Fps { get; init; }
        public required long Seed { get; init; }
        public required float Cfg { get; init; }
        public required float Cfg2 { get; init; }
        public required float Shift { get; init; }
        public required bool UseCfg { get; init; }
        public required bool Euler { get; init; }
        public required bool DualExpert { get; init; }
        public required float BoundaryT { get; init; }
        public required int CfgStride { get; init; }
        public required RgbImage Image { get; init; }

        /// <summary>The DiT's timestep at each step (UniPC's floor(sigma * 1000), Euler's sigma * 1000).</summary>
        public required float[] Timesteps { get; init; }

        public required int LatentChannels { get; init; }
        public required int Lt { get; init; }
        public required int Lh { get; init; }
        public required int Lw { get; init; }
        public required int Seq { get; init; }
        public required int InTok { get; init; }
        public required int ZTok { get; init; }
        public required WanRope Rope { get; init; }

        public bool I2V => Image != null;
        public bool Ti2v { get; init; }

        /// <summary>The conditioning image's tokens: TI2V's first latent frame [ZTok, hw], or A14B's mask and image channels
        /// [InTok - ZTok, Seq] (null for text to video).</summary>
        public float[] ConditionTokens { get; set; }

        /// <summary>The cached guidance delta (cfg cache), or null.</summary>
        public float[] Delta { get; set; }

        /// <summary>A14B image-to-video's model input [InTok, Seq] (the noise channels refreshed each step), or null.</summary>
        public float[] FullInput { get; set; }

        /// <summary>The DiT passes the clip runs (both guidance passes where they run).</summary>
        public int DitPasses { get; init; }
    }

    /// <summary>Wan's hooks on the diffusion runtime's video pipeline.</summary>
    internal sealed class WanFamily : IVideoDiffusionFamily
    {
        private readonly WanVideoModel _model;

        public WanFamily(WanVideoModel model) => _model = model ?? throw new ArgumentNullException(nameof(model));

        public string Id => "wan";
        public string DisplayName => "Wan";

        public IConditioner CreateConditioner(DiffusionLoad load) => new WanConditioner(_model);

        public IDenoiser CreateDenoiser(DiffusionLoad load, string file)
        {
            var experts = _model.HighNoiseGguf != null && _model.LowNoiseGguf != null && !ReferenceEquals(_model.HighNoiseGguf, _model.LowNoiseGguf)
                ? new[] { _model.HighNoiseGguf, _model.LowNoiseGguf }
                : new[] { _model.HighNoiseGguf ?? _model.DitGguf };
            var denoiser = new WanDenoiser(experts, _model.Backend, _model.DirectAllocator);
            denoiser.AdapterBytes = () => _model.Loras?.FactorBytes() ?? 0;
            return denoiser;
        }

        public IResidentComponent CreateVideoCodec(DiffusionLoad load) => new WanVideoCodec(_model);

        public IResidentComponent CreateAudioCodec(DiffusionLoad load) => null;

        public DiffusionVideoJob Prepare(DiffusionVideoRequest request, DiffusionVideoComponents components)
        {
            var p = request.FamilyRequest as VideoGenerationParams ?? new VideoGenerationParams();
            WanVideoModel m = _model;
            WanVariant variant = m.Variant;
            bool ti2v = variant == WanVariant.TI2V, a14b = variant == WanVariant.A14B;
            bool dualExpert = a14b && m.LowNoiseGguf != null && m.HighNoiseGguf != m.LowNoiseGguf;
            int zc = m.LatentChannels, spatial = m.VaeSpatialScale, grid = spatial * WanLayout.PatchH;

            RgbImage image = p.ResolveImage();
            bool i2v = image != null;
            WanLayout.ValidateConditioning(p, i2v, m.SupportsImage, m.RequiresImage);

            // Default resolution follows each model's official recipe: TI2V-5B is a 720p model (1280x704 area), the others the
            // 480p recipe (832x480 area); an image without a size keeps its aspect at the default area.
            int defW = ti2v ? 1280 : 832, defH = ti2v ? 704 : 480;
            int width, height;
            if (i2v && (p.Width <= 0 || p.Height <= 0))
            {
                long area = (long)(p.Width > 0 ? p.Width : defW) * (p.Height > 0 ? p.Height : defH);
                double ar = (double)image.Width / image.Height;
                height = WanLayout.SnapDim((int)Math.Round(Math.Sqrt(area / ar)), grid);
                width = WanLayout.SnapDim((int)Math.Round(Math.Sqrt(area / ar) * ar), grid);
            }
            else
            {
                width = WanLayout.SnapDim(p.Width > 0 ? p.Width : defW, grid);
                height = WanLayout.SnapDim(p.Height > 0 ? p.Height : defH, grid);
            }
            int frames = p.Frames > 0 ? WanLayout.SnapFrames(p.Frames) : (ti2v ? 49 : 33);
            // A step-distilled checkpoint (or LoRA) replaces the whole recipe: a handful of steps and no guidance.
            int distilled = m.DistilledSteps > 0 ? m.DistilledSteps : m.Loras?.DistilledSteps ?? 0;
            int steps = p.Steps > 0 ? p.Steps : distilled > 0 ? distilled : ti2v ? 50 : a14b ? 40 : 30;
            float cfg = p.CfgScale > 0 ? p.CfgScale
                : distilled > 0 ? 1.0f
                : ti2v ? 5.0f
                : a14b ? (i2v ? 3.5f : 4.0f)
                : 6.0f;
            float cfg2 = p.CfgScale2 > 0 ? p.CfgScale2
                : distilled > 0 ? 1.0f
                : a14b ? (i2v ? 3.5f : 3.0f)
                : cfg;
            // FlowMatch shift. Wan 2.2: 5.0 (12.0 for A14B T2V). Wan 2.1: 8.0 for the 1.3B model's videos, else 3.0 at <= 480p
            // and 5.0 above; stills keep the low shift.
            float shift = p.FlowShift > 0 ? p.FlowShift
                : ti2v ? 5.0f
                : a14b ? (i2v ? 5.0f : 12.0f)
                : m.DitDim <= 1536 && frames > 1 ? 8.0f
                : Math.Min(width, height) > 480 ? 5.0f : 3.0f;
            int fps = p.Fps > 0 ? p.Fps : ti2v ? 24 : 16;
            long seed = p.Seed >= 0 ? p.Seed : Random.Shared.NextInt64() & 0x7fffffff;
            string negative = p.NegativePrompt ?? WanLayout.DefaultNegativePrompt;
            bool useCfg = cfg > 1.0f || (dualExpert && cfg2 > 1.0f);
            bool euler = string.Equals(p.Sampler, "euler", StringComparison.OrdinalIgnoreCase);
            float boundaryT = dualExpert ? (p.BoundaryRatio > 0 ? p.BoundaryRatio : i2v ? 0.9f : 0.875f) * 1000f : -1f;

            int lw = width / spatial, lh = height / spatial, lt = 1 + (frames - 1) / WanVaeBase.TemporalScale;
            int hLen = lh / WanLayout.PatchH, wLen = lw / WanLayout.PatchW;
            int seq = lt * hLen * wLen;
            int zTok = zc * WanLayout.PatchH * WanLayout.PatchW;
            int inTok = ti2v || !i2v ? zTok : (zc + 4 + zc) * WanLayout.PatchH * WanLayout.PatchW;

            var (sigmas, timesteps) = euler ? WanSchedule.Euler(steps, shift) : WanSchedule.UniPC(steps, shift);
            int cfgStride = useCfg ? Math.Max(0, p.CfgCacheStride) : 0;
            int passes = steps;
            if (useCfg)
                for (int i = 0; i < steps; i++)
                    if (WanLayout.UsesUncondPass(i, steps, cfgStride)) passes++;

            string family = ti2v ? "2.2-TI2V" : a14b ? "2.2-A14B" : "2.1";
            if ((long)width * height < 300_000)
                Console.WriteLine($"  [wan] WARNING: {width}x{height} is far below Wan's training resolutions " +
                                  $"(480p: 832x480, 720p: 1280x704{(ti2v ? ", the TI2V-5B native recipe" : "")}); " +
                                  "expect soft, distorted results. Prefer generating at a supported resolution " +
                                  "(e.g. --width 480 --height 704 for portrait) and downscaling afterwards.");
            Console.WriteLine($"Wan {family} {(i2v ? "I2V" : "T2V")}: {width}x{height}x{frames}f " +
                              $"({lt}x{hLen}x{wLen} = {seq} tokens), {steps} steps, " +
                              $"{(euler ? "euler" : "unipc")}, cfg {cfg}{(dualExpert ? $"/{cfg2}" : "")}, " +
                              $"shift {shift}, seed {seed}" +
                              (m.Loras != null ? $", LoRA {LoraCliFlags.Describe(m.Loras.Specs)}" : ""));
            if (seq > 8000)
                Console.WriteLine($"  [wan] large request: {passes} DiT passes over {seq} tokens. Self-attention " +
                                  "costs O(tokens^2) and dominates at this size, so halving the frame count or " +
                                  "the frame area makes it ~4x cheaper. A per-pass timing and an ETA follow the " +
                                  "first pass; progress ticks every 30s (TS_WAN_HEARTBEAT_S).");
            if (cfgStride > 1)
                Console.WriteLine($"  [wan] guidance cache: unconditional pass every {cfgStride} steps " +
                                  $"after a {WanLayout.CfgCacheWarmup}-step warm-up (approximate; cfgCacheStride=1 disables)");

            m.JobResolved(passes, useCfg);
            var recipe = new SamplingRecipe
            {
                Schedule = DiffusionSchedule.Explicit,
                Steps = steps,
                Sigmas = sigmas,
                Sampler = euler ? DiffusionSamplerKind.EulerFlow : DiffusionSamplerKind.UniPCFlow,
                Cfg = cfg,
                Owner = "wan",
            };
            var latent = new LatentShape(zc, lt, lh, lw);
            var workload = new DiffusionWorkload(latent, Array.Empty<LatentShape>(), request.Prompt);
            var demands = new List<PhaseDemand> { new(DiffusionPhase.Condition, DiffusionComponent.Conditioner, components.Conditioner.WorkingBytes(workload)) };
            if (i2v) demands.Add(new(DiffusionPhase.EncodeReferences, DiffusionComponent.Vae, components.VideoCodec.WorkingBytes(workload)));
            demands.Add(new(DiffusionPhase.Denoise, DiffusionComponent.Denoiser, DenoiserWorkingBytes(seq)));
            demands.Add(new(DiffusionPhase.Decode, DiffusionComponent.Vae, components.VideoCodec.WorkingBytes(workload)));

            return new WanJob
            {
                Recipe = recipe, Steps = steps, Sigmas = sigmas, DenoiserFile = m.DitPath, Demands = demands,
                GeometryClass = $"{width}x{height}x{frames}", Describe = $"Wan {family} {(i2v ? "I2V" : "T2V")} {width}x{height}x{frames}f",
                Request = p, Prompt = request.Prompt ?? string.Empty, NegativePrompt = negative,
                Width = width, Height = height, Frames = frames, Fps = fps, Seed = seed, Cfg = cfg, Cfg2 = cfg2, Shift = shift,
                UseCfg = useCfg, Euler = euler, DualExpert = dualExpert, BoundaryT = boundaryT, CfgStride = cfgStride, Image = image,
                Timesteps = timesteps, LatentChannels = zc, Lt = lt, Lh = lh, Lw = lw, Seq = seq, InTok = inTok, ZTok = zTok,
                Rope = WanRope.Build(lt, hLen, wLen), Ti2v = ti2v, DitPasses = passes,
                Delta = cfgStride > 1 ? new float[(long)zTok * seq] : null,
            };
        }

        /// <summary>A step's activations at <paramref name="seq"/> tokens (the denoiser's bound; it is made after Prepare).</summary>
        private long DenoiserWorkingBytes(int seq) => 8L * seq * _model.DitDim * sizeof(float);

        public ConditioningSet Condition(DiffusionVideoJob job, IConditioner conditioner, CancellationToken cancellationToken)
        {
            var j = (WanJob)job;
            var te = (WanConditioner)conditioner;
            _model.Report(j.Request, "text-encode", 0, j.Steps, "UMT5-XXL");
            var clock = System.Diagnostics.Stopwatch.StartNew();
            float[] cond = te.EncodePrompt(j.Prompt, cancellationToken);
            float[] negative = j.UseCfg ? te.EncodePrompt(j.NegativePrompt, cancellationToken) : null;
            Console.WriteLine($"  [wan-timing] text-encode: {clock.Elapsed.TotalMilliseconds:F0}ms");
            return new ConditioningSet(cond, WanLayout.TextLen, WanLayout.TextDim) { FamilyState = negative };
        }

        public void EncodeVideo(DiffusionVideoJob job, IResidentComponent videoCodec, Action<DiffusionVideoProgress> report,
            CancellationToken cancellationToken)
        {
            var j = (WanJob)job;
            if (!j.I2V) return;
            var vae = (WanVideoCodec)videoCodec;
            _model.Report(j.Request, "image-encode", 0, j.Steps, "VAE encode");
            var clock = System.Diagnostics.Stopwatch.StartNew();
            RgbImage resized = QwenImage.ImageIO.Resize(j.Image, j.Width, j.Height);
            int zc = j.LatentChannels, hw = (j.Lh / 2) * (j.Lw / 2);
            if (j.Ti2v)
            {
                // TI2V: the image's latent replaces latent frame 0, its tokens modulated at timestep 0.
                float[] pixels = WanLayout.ToPlanarSigned(resized, 1, j.Height, j.Width);
                float[] condLat = vae.Encode(pixels, 1, j.Height, j.Width);   // [48, 1, lh, lw]
                var condTok = new float[(long)j.ZTok * hw];
                WanLayout.Patchify(condLat, condTok, 1, j.Lh, j.Lw, zc, j.ZTok, 0);
                j.ConditionTokens = condTok;
            }
            else
            {
                // A14B: the pixel clip [image, zeros x (frames - 1)] encoded, behind a 4-channel first-frame mask.
                float[] pixels = WanLayout.ToPlanarSigned(resized, j.Frames, j.Height, j.Width);
                float[] imgLat = vae.Encode(pixels, j.Frames, j.Height, j.Width);  // [16, lt, lh, lw]
                int condC = 4 + zc;
                long lhw = (long)j.Lh * j.Lw;
                var cond = new float[(long)condC * j.Lt * lhw];
                for (int c = 0; c < 4; c++)
                    for (long i = 0; i < lhw; i++)
                        cond[(long)c * j.Lt * lhw + i] = 1f;
                Array.Copy(imgLat, 0, cond, 4L * j.Lt * lhw, imgLat.LongLength);
                int condW = condC * WanLayout.PatchH * WanLayout.PatchW;
                var condTok = new float[(long)condW * j.Seq];
                WanLayout.Patchify(cond, condTok, j.Lt, j.Lh, j.Lw, condC, condW, 0);
                j.ConditionTokens = condTok;
                // The model input is [noise 64 | mask + image 80] a token; the conditioning half is constant across steps.
                var full = new float[(long)j.InTok * j.Seq];
                Parallel.For(0, j.Seq, tok => Array.Copy(condTok, (long)tok * condW, full, (long)tok * j.InTok + j.ZTok, condW));
                j.FullInput = full;
            }
            Console.WriteLine($"  [wan-timing] image-encode: {clock.Elapsed.TotalMilliseconds:F0}ms");
        }

        public void EncodeAudio(DiffusionVideoJob job, IResidentComponent audioCodec, CancellationToken cancellationToken) { }

        public DiffusionStreams InitialStreams(DiffusionVideoJob job)
        {
            var j = (WanJob)job;
            // Noise in the [zc, t, h, w] latent order (the reference pipelines'), then patchified: the denoise runs in token space.
            var noise = new float[(long)j.LatentChannels * j.Lt * j.Lh * j.Lw];
            new WanNoise(j.Seed).Fill(noise);
            var x = new float[(long)j.ZTok * j.Seq];
            WanLayout.Patchify(noise, x, j.Lt, j.Lh, j.Lw, j.LatentChannels, j.ZTok, 0);
            return new DiffusionStreams(new Dictionary<string, float[]> { [DiffusionStreams.Primary] = x });
        }

        public DenoiseStepInputs StepInputs(DiffusionVideoJob job, ConditioningSet conditioning, DiffusionStreams state, StepState step)
        {
            var j = (WanJob)job;
            float[] x = state[DiffusionStreams.Primary];
            int i = step.Index;
            float t = j.Timesteps[i];
            bool low = j.DualExpert && t < j.BoundaryT;
            float[] input = x;
            int seq0 = 0;
            if (j.Ti2v && j.I2V)
            {
                // The first frame's tokens run the clean image latent at timestep 0.
                input = (float[])x.Clone();
                Array.Copy(j.ConditionTokens, 0, input, 0, j.ConditionTokens.Length);
                seq0 = (j.Lh / 2) * (j.Lw / 2);
            }
            else if (j.FullInput != null)
            {
                float[] full = j.FullInput;
                Parallel.For(0, j.Seq, tok => Array.Copy(x, (long)tok * j.ZTok, full, (long)tok * j.InTok, j.ZTok));
                input = full;
            }
            var layout = new WanStepLayout
            {
                OnPass = pass => _model.Report(j.Request, "denoise", i + 1, j.Steps, pass),
                Input = input, Seq = j.Seq, Rope = j.Rope, Timestep = t, Seq0 = seq0, Timestep0 = 0f, Expert = low ? 1 : 0,
                Guided = j.UseCfg, Guidance = low ? j.Cfg2 : j.Cfg,
                Unconditional = j.Delta == null || WanLayout.UsesUncondPass(i, j.Steps, j.CfgStride),
                Delta = j.Delta,
            };
            return new DenoiseStepInputs
            {
                Latent = x,
                Conditioning = conditioning,
                Layout = new DiffusionLayout { Rows = j.Seq, TargetStart = 0, TargetRows = j.Seq, FamilyLayout = layout },
                Step = step,
                Recipe = j.Recipe,
            };
        }

        public DiffusionStreams SamplerVelocities(DiffusionVideoJob job, DiffusionStreams state, DenoiseStepInputs inputs, StepOutput output,
            StepState step) => new(new Dictionary<string, float[]> { [DiffusionStreams.Primary] = output.Velocity });

        public RgbImage[] DecodeVideo(DiffusionVideoJob job, DiffusionStreams state, IResidentComponent videoCodec,
            Action<DiffusionVideoProgress> report, CancellationToken cancellationToken)
        {
            var j = (WanJob)job;
            float[] x = state[DiffusionStreams.Primary];
            // TI2V image-to-video: the conditioning frame pinned into the final latent.
            if (j.Ti2v && j.I2V) Array.Copy(j.ConditionTokens, 0, x, 0, j.ConditionTokens.Length);
            var latent = new float[(long)j.LatentChannels * j.Lt * j.Lh * j.Lw];
            WanLayout.Unpatchify(x, latent, j.Lt, j.Lh, j.Lw, j.LatentChannels, j.ZTok);
            var vae = (WanVideoCodec)videoCodec;
            string detail = $"{j.Frames} frames at {j.Width}x{j.Height}";
            _model.Report(j.Request, "vae-decode", j.Steps, j.Steps, detail);
            var clock = System.Diagnostics.Stopwatch.StartNew();
            RgbImage[] frames = vae.Decode(latent, j.Lt, j.Lh, j.Lw, (done, bands) =>
                _model.Report(j.Request, "vae-decode", j.Steps, j.Steps, $"{detail}, band {Math.Min(done + 1, bands)}/{bands}"));
            Console.WriteLine($"  [wan-timing] vae-decode: {clock.Elapsed.TotalMilliseconds:F0}ms");
            WanLayout.AssertFramesAreNotDegenerate(frames);
            return frames;
        }

        public (float[][] Channels, int SampleRate) DecodeAudio(DiffusionVideoJob job, DiffusionStreams state, IResidentComponent audioCodec,
            CancellationToken cancellationToken) => (null, 0);
    }

    /// <summary>Wan's FlowMatch schedules: the sigmas the sampler steps on and the timesteps the DiT reads, in the retired
    /// schedulers' arithmetic.</summary>
    internal static class WanSchedule
    {
        private const int NumTrainTimesteps = 1000;

        /// <summary>FlowMatch Euler with Wan's constant shift (diffusers FlowMatchEulerDiscreteScheduler, no mu): sigma' = shift s /
        /// (1 + (shift - 1) s) over s = linspace(1, 1/N, N), ending at 0; timesteps sigma * 1000.</summary>
        public static (float[] Sigmas, float[] Timesteps) Euler(int steps, float shift)
        {
            var sigmas = new float[steps + 1];
            for (int i = 0; i < steps; i++)
            {
                double s = steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * i / (steps - 1);
                sigmas[i] = (float)(shift * s / (1.0 + (shift - 1.0) * s));
            }
            sigmas[steps] = 0f;
            var timesteps = new float[steps];
            for (int i = 0; i < steps; i++) timesteps[i] = sigmas[i] * 1000f;
            return (sigmas, timesteps);
        }

        /// <summary>UniPC's flow sigmas (diffusers use_flow_sigmas): linspace(1, 1/1000, N + 1)[:-1] with the shift, the first
        /// nudged off 1 (log(1 - sigma) must stay finite), then 0; timesteps floor(sigma * 1000) (diffusers casts to int64).</summary>
        public static (float[] Sigmas, float[] Timesteps) UniPC(int steps, float shift)
        {
            var sigmas = new double[steps + 1];
            for (int i = 0; i < steps; i++)
            {
                double s = 1.0 - i * (1.0 - 1.0 / NumTrainTimesteps) / steps;
                sigmas[i] = shift * s / (1.0 + (shift - 1.0) * s);
            }
            if (Math.Abs(sigmas[0] - 1.0) < 1e-6) sigmas[0] -= 1e-6;
            sigmas[steps] = 0.0;
            var f = new float[steps + 1];
            var timesteps = new float[steps];
            for (int i = 0; i <= steps; i++) f[i] = (float)sigmas[i];
            for (int i = 0; i < steps; i++) timesteps[i] = (long)(sigmas[i] * NumTrainTimesteps);
            return (f, timesteps);
        }
    }
}
