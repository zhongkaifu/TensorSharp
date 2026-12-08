// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Core;
using TensorSharp.Models.Lora;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling.Diffusion;
using TensorSharp.Graph;
using TensorSharp.Models.Video;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>Which Wan generation/checkpoint family a DiT GGUF belongs to.</summary>
    public enum WanVariant
    {
        /// <summary>Wan 2.1 / 2.2 single-DiT text-to-video (16-channel latent, Wan 2.1 VAE).</summary>
        T2V,
        /// <summary>Wan 2.2 A14B two-expert MoE (high-noise + low-noise DiT GGUFs switched at a
        /// timestep boundary; 16-channel T2V or 36-channel I2V input, Wan 2.1 VAE).</summary>
        A14B,
        /// <summary>Wan 2.2 TI2V-5B dense text/image-to-video (48-channel latent, Wan 2.2 VAE,
        /// 16x16x4 compression, 24 fps).</summary>
        TI2V,
    }

    /// <summary>
    /// Wan 2.1 / 2.2 video-generation model on the diffusion runtime's video pipeline (<see cref="DiffusionVideoPipeline"/> with
    /// <see cref="WanFamily"/>: the DiT's predictions are graph programs, <see cref="WanDenoiser"/>). It orchestrates networks that the DiT GGUF
    /// (<c>general.architecture = wan</c>) does <b>not</b> itself contain:
    /// <list type="bullet">
    ///   <item>the Wan DiT diffusion transformer (the loaded <c>_gguf</c>; Wan 2.2 A14B
    ///     models additionally load the second high/low-noise expert GGUF),</item>
    ///   <item>the Wan causal 3D video VAE (wan_2.1_vae.safetensors, or Wan2.2_VAE.safetensors
    ///     for the TI2V-5B model), and</item>
    ///   <item>the UMT5-XXL text encoder (umt5-xxl-encoder GGUF).</item>
    /// </list>
    /// Companions resolve next to the DiT GGUF or via the <c>TS_VIDEO_VAE</c> /
    /// <c>TS_VIDEO_TEXT_ENCODER</c> / <c>TS_VIDEO_DIT2</c> environment variables (what
    /// <c>--video-vae</c> / <c>--video-text-encoder</c> / <c>--video-dit2</c> set). Not an autoregressive
    /// text model; generation is driven through <see cref="GenerateVideo"/>.
    /// Text-to-video works on every variant; supplying <see cref="VideoGenerationParams.Image"/>
    /// generates image-to-video on the Wan 2.2 models (TI2V-5B / I2V-A14B). LoRA plug-ins (<c>--lora</c>, <c>TS_LORAS</c>) are
    /// applied unmerged (<see cref="WanLoraSet"/>).
    /// </summary>
    public sealed class WanVideoModel : ModelBase, IVideoGenerationModel, ILoraPluginHost
    {
        private readonly string _ditPath;
        private readonly string _vaePath;
        private readonly string _tePath;
        private readonly string _dit2Path;   // A14B: the second expert GGUF (or null)
        private GgufFile _gguf2;

        internal GgufFile DitGguf => _gguf;
        internal string DitPath => _ditPath;

        /// <summary>The DiT's width (1536 for the 1.3B model: the flow-shift recipe reads it).</summary>
        internal int DitDim { get; }

        // One clip at a time, and never across a LoRA swap or an unload.
        private readonly object _generationLock = new();
        private DiffusionVideoPipeline _pipeline;
        private bool _disposed;

        /// <summary>The second expert's GGUF mapping (the A14B low- or high-noise transformer's).</summary>
        protected override void AddOwnedHostMemory(System.Collections.Generic.List<(IntPtr Base, long Length)> ranges,
            System.Collections.Generic.List<IntPtr> keys)
            => GgmlOwnerRelease.AddMappings(ranges, _gguf2);
        internal string VaePath => _vaePath;
        internal string TePath => _tePath;
        internal BackendType Backend => _backend;
        internal IAllocator DirectAllocator => _allocator;

        /// <summary>Checkpoint family (see <see cref="WanVariant"/>).</summary>
        public WanVariant Variant { get; }

        /// <summary>Latent channels the DiT denoises (16, or 48 for TI2V-5B).</summary>
        public int LatentChannels { get; }

        /// <summary>DiT input channels (36 for the A14B I2V conditioning concat).</summary>
        public int InputChannels { get; }

        /// <summary>Pixels per latent cell (8, or 16 for TI2V-5B).</summary>
        public int VaeSpatialScale { get; }

        /// <summary>True when generation needs a conditioning image (A14B I2V checkpoints).</summary>
        public bool RequiresImage => Variant == WanVariant.A14B && InputChannels == 36;

        /// <summary>True when the model accepts an optional conditioning image.</summary>
        public bool SupportsImage => Variant == WanVariant.TI2V || RequiresImage;

        /// <summary>A14B two-expert GGUF pair (high-noise expert active above the boundary).</summary>
        internal GgufFile HighNoiseGguf { get; }
        internal GgufFile LowNoiseGguf { get; }

        /// <summary>
        /// Denoising steps a step-distilled checkpoint was trained for; 0 for an
        /// ordinary one. Step distillation (Wan2.2-TI2V-5B-Turbo, Wan2.2-Lightning,
        /// lightx2v, FastWan/DMD) is the difference between a 5-second 720p video
        /// costing 100 DiT passes and costing 4, so the pipeline has to notice — run
        /// a distilled checkpoint on the 50-step CFG recipe and it is 25x slower for
        /// a worse picture, since these models are also trained to run WITHOUT
        /// classifier-free guidance.
        /// </summary>
        public int DistilledSteps { get; }

        /// <summary>
        /// Steps a distilled Wan checkpoint/LoRA advertises in its file name.
        /// "…-4steps-…" / "…8step…" wins; otherwise a distillation marker implies the
        /// 4 steps every published Wan 2.2 distillation recommends. 0 for a base checkpoint. Public so a host can tell, as
        /// the model will, that a checkpoint is step-distilled already (TensorAgent's catalog checks its distilled entries).
        /// </summary>
        public static int ParseDistilledSteps(string fileName)
        {
            if (string.IsNullOrEmpty(fileName)) return 0;
            string n = Path.GetFileNameWithoutExtension(fileName).ToLowerInvariant();
            bool marker = n.Contains("turbo") || n.Contains("distill") || n.Contains("lightning")
                          || n.Contains("lightx2v") || n.Contains("fastwan") || n.Contains("-dmd");
            var m = System.Text.RegularExpressions.Regex.Match(n, @"(\d+)\s*_?steps?\b");
            if (m.Success && int.TryParse(m.Groups[1].Value, out int s) && s > 0 && s <= 16)
                return s;
            return marker ? 4 : 0;
        }

        /// <param name="options">The companions and second expert the host resolved (the model's snapshot,
        /// <see cref="ModelBase.DiffusionOptions"/>); null reads the environment once, now.</param>
        public WanVideoModel(string ggufPath, BackendType backend, DiffusionLoadOptions options = null) : base(ggufPath, backend)
        {
            DiffusionOptions = options ??= DiffusionLoadOptions.FromEnvironment();
            if (backend is not (BackendType.GgmlCuda or BackendType.GgmlCpu or BackendType.GgmlMetal
                or BackendType.GgmlVulkan or BackendType.Cuda or BackendType.Cpu))
                throw new NotSupportedException(
                    "Wan video generation runs on the GGML backends (ggml_cuda, ggml_cpu, ggml_metal, " +
                    $"ggml_vulkan) and the direct cuda / cpu backends; backend '{backend}' is not supported. " +
                    "Pass e.g. --backend ggml_cuda.");

            _ditPath = ggufPath;
            Config = new ModelConfig
            {
                Architecture = "wan",
                VocabSize = 0,
            };

            // The 5D patch embedding [kw, kh, kd, ic, oc] tells the family apart:
            // ic 16 = T2V latent, 36 = A14B I2V (16 latent + 4 mask + 16 image latent),
            // 48 = TI2V-5B's high-compression latent.
            if (!_gguf.Tensors.TryGetValue("patch_embedding.weight", out var patch) || patch.Shape.Length < 5)
                throw new InvalidDataException("Wan DiT GGUF has no 5D patch_embedding.weight tensor.");
            InputChannels = (int)patch.Shape[3];

            string dir = Path.GetDirectoryName(Path.GetFullPath(ggufPath)) ?? ".";
            switch (InputChannels)
            {
                case 48:
                    Variant = WanVariant.TI2V;
                    LatentChannels = 48;
                    VaeSpatialScale = 16;
                    break;
                case 36:
                case 16:
                    LatentChannels = 16;
                    VaeSpatialScale = 8;
                    _dit2Path = ResolveSecondExpert(ggufPath, dir, options.VideoDit2);
                    Variant = _dit2Path != null || InputChannels == 36 ? WanVariant.A14B : WanVariant.T2V;
                    break;
                default:
                    throw new NotSupportedException(
                        $"Unsupported Wan DiT input width {InputChannels} (expected 16, 36 or 48 channels).");
            }

            if (InputChannels == 36 && _dit2Path == null)
                throw new FileNotFoundException(
                    "Wan2.2-I2V-A14B needs BOTH expert GGUFs (…HighNoise… and …LowNoise…). Put them in " +
                    "the same directory (or HighNoise/ + LowNoise/ subdirectories, the QuantStack layout), " +
                    "or name the second expert with --video-dit2 (TS_VIDEO_DIT2).");

            // A14B: assign the loaded + companion GGUFs to their denoising phases by name.
            if (_dit2Path != null)
            {
                _gguf2 = new GgufFile(_dit2Path);
                bool loadedIsHigh = IsHighNoiseName(Path.GetFileName(ggufPath));
                HighNoiseGguf = loadedIsHigh ? _gguf : _gguf2;
                LowNoiseGguf = loadedIsHigh ? _gguf2 : _gguf;
            }

            bool wan22Vae = Variant == WanVariant.TI2V;
            _vaePath = ResolveCompanion(options.VideoVae, dir,
                wan22Vae
                    ? new[] { "Wan2.2_VAE.safetensors", "wan2.2_vae.safetensors", Path.Combine("VAE", "Wan2.2_VAE.safetensors") }
                    : new[] { "wan_2.1_vae.safetensors", "wan2.1_vae.safetensors", Path.Combine("VAE", "wan_2.1_vae.safetensors") },
                n => n.Contains("vae") && n.EndsWith(".safetensors")
                     && n.Contains("2.2") == wan22Vae);
            _tePath = ResolveCompanion(options.VideoTextEncoder, dir,
                new[] { "umt5-xxl-encoder-Q8_0.gguf" },
                n => (n.Contains("umt5") || n.Contains("t5xxl") || n.Contains("t5-xxl")) && n.EndsWith(".gguf"));

            DistilledSteps = ParseDistilledSteps(Path.GetFileName(ggufPath));
            DitDim = _gguf.Tensors.TryGetValue("blocks.0.self_attn.q.weight", out var q0) ? (int)q0.Shape[0] : 0;

            Console.WriteLine($"Wan video ({Variant}): DiT={Path.GetFileName(ggufPath)}");
            if (DistilledSteps > 0)
                Console.WriteLine($"  step-distilled checkpoint detected -> {DistilledSteps} steps, guidance off " +
                                  $"(--diffusion-steps / --cfg override)");
            if (_dit2Path != null)
                Console.WriteLine($"  expert #2    = {_dit2Path}");
            Console.WriteLine($"  VAE          = {_vaePath ?? "<missing>"}");
            Console.WriteLine($"  text-encoder = {_tePath ?? "<missing>"}");

            if (_vaePath == null || _tePath == null)
                throw new FileNotFoundException(
                    "Wan video generation needs companion models next to the DiT GGUF (or via --video-vae / --video-text-encoder): " +
                    (wan22Vae ? "Wan2.2_VAE.safetensors (Wan2.2 TI2V VAE)" : "wan_2.1_vae.safetensors (Comfy-Org/Wan_2.1_ComfyUI_repackaged)") +
                    " and a umt5-xxl encoder GGUF (city96/umt5-xxl-encoder-gguf).");

            // LoRA plug-ins from the host (--lora / TS_LORAS, in the load's options), loaded and checked against the DiT now: a
            // plug-in for another model is a load refusal, not a failed clip. TS_LORAS may also carry another family's plug-ins.
            try
            {
                var specs = options.ReadLoras().Where(AcceptsLora).ToList();
                if (specs.Count > 0) SetLoras(specs);
            }
            catch (Exception e) when (e is ArgumentException or InvalidDataException or FileNotFoundException)
            {
                throw new ModelLoadRefusedException("LoRA plug-in refused: " + e.Message, e);
            }
        }

        private static bool IsHighNoiseName(string name)
        {
            string n = name.ToLowerInvariant().Replace("_", "").Replace("-", "");
            return n.Contains("highnoise");
        }

        private static bool IsLowNoiseName(string name)
        {
            string n = name.ToLowerInvariant().Replace("_", "").Replace("-", "");
            return n.Contains("lownoise");
        }

        // Wan 2.2 A14B ships as two expert GGUFs. Given one, find the other: the same
        // file name with HighNoise <-> LowNoise swapped, searched in the same directory
        // and in sibling HighNoise/ / LowNoise/ directories (the QuantStack repo layout).
        private static string ResolveSecondExpert(string ggufPath, string dir, string configured)
        {
            if (!string.IsNullOrWhiteSpace(configured) && File.Exists(configured)) return configured;

            string name = Path.GetFileName(ggufPath);
            bool isHigh = IsHighNoiseName(name);
            bool isLow = IsLowNoiseName(name);
            if (!isHigh && !isLow) return null;

            var swaps = isHigh
                ? new (string, string)[] { ("HighNoise", "LowNoise"), ("highnoise", "lownoise"), ("high_noise", "low_noise"), ("high-noise", "low-noise"), ("High_Noise", "Low_Noise") }
                : new (string, string)[] { ("LowNoise", "HighNoise"), ("lownoise", "highnoise"), ("low_noise", "high_noise"), ("low-noise", "high-noise"), ("Low_Noise", "High_Noise") };

            string parent = Path.GetDirectoryName(dir);
            var searchDirs = new System.Collections.Generic.List<string> { dir };
            if (parent != null)
            {
                // QuantStack layout: HighNoise/model.gguf next to LowNoise/model.gguf.
                foreach (var sub in Directory.Exists(parent) ? Directory.GetDirectories(parent) : Array.Empty<string>())
                    if (!string.Equals(sub, dir, StringComparison.OrdinalIgnoreCase))
                        searchDirs.Add(sub);
            }

            foreach (var (from, to) in swaps)
            {
                if (!name.Contains(from, StringComparison.Ordinal)) continue;
                string sibling = name.Replace(from, to);
                foreach (var d in searchDirs)
                {
                    string p = Path.Combine(d, sibling);
                    if (File.Exists(p)) return p;
                }
            }

            // Fall back to any GGUF in the search dirs whose name carries the opposite tag.
            foreach (var d in searchDirs)
            {
                if (!Directory.Exists(d)) continue;
                foreach (var f in Directory.EnumerateFiles(d, "*.gguf"))
                {
                    string fn = Path.GetFileName(f);
                    if (string.Equals(f, ggufPath, StringComparison.OrdinalIgnoreCase)) continue;
                    if (isHigh ? IsLowNoiseName(fn) : IsHighNoiseName(fn)) return f;
                }
            }
            return null;
        }

        /// <summary>The companion <paramref name="configured"/> names when that file exists (the load's options), else the
        /// first <paramref name="preferred"/> name beside the DiT or in its parent, else the shortest path there that
        /// <paramref name="match"/> accepts; null when there is none.</summary>
        private static string ResolveCompanion(string configured, string dir, string[] preferred, Func<string, bool> match)
        {
            if (!string.IsNullOrWhiteSpace(configured) && File.Exists(configured)) return configured;
            // Search the DiT's directory, then its parent (the A14B experts commonly sit
            // in HighNoise/ + LowNoise/ subdirectories next to the VAE and text encoder).
            string parent = Path.GetDirectoryName(dir);
            foreach (var d in new[] { dir, parent })
            {
                if (d == null) continue;
                foreach (var name in preferred)
                {
                    string p = Path.Combine(d, name);
                    if (File.Exists(p)) return p;
                }
            }
            foreach (var d in new[] { dir, parent })
            {
                if (d == null || !Directory.Exists(d)) continue;
                foreach (var f in Directory.EnumerateFiles(d, "*", SearchOption.AllDirectories).OrderBy(f => f.Length))
                {
                    if (match(Path.GetFileName(f).ToLowerInvariant())) return f;
                }
            }
            return null;
        }

        /// <summary>Generate a video from a text prompt (plus an optional conditioning image via
        /// <see cref="VideoGenerationParams.Image"/> on the Wan 2.2 models).</summary>
        public GeneratedVideo GenerateVideo(string prompt, VideoGenerationParams p = null)
        {
            ArgumentNullException.ThrowIfNull(prompt);
            lock (_generationLock)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                p ??= new VideoGenerationParams();
                if (Backend is not (BackendType.Cuda or BackendType.Cpu))
                    TensorSharp.GGML.GgmlBasicOps.EnsureBackendAvailable(Backend switch
                    {
                        BackendType.GgmlCuda => TensorSharp.GGML.GgmlBackendType.Cuda,
                        BackendType.GgmlMetal => TensorSharp.GGML.GgmlBackendType.Metal,
                        BackendType.GgmlVulkan => TensorSharp.GGML.GgmlBackendType.Vulkan,
                        _ => TensorSharp.GGML.GgmlBackendType.Cpu,
                    });
                _pipeline ??= new DiffusionVideoPipeline(new WanFamily(this), Load());
                var total = Stopwatch.StartNew();
                // One DiT pass over a 720p/121-frame latent is minutes of device work: without a heartbeat the console and the
                // Web UI go silent for that whole time.
                using var beat = new WanHeartbeat(p, total);
                _beat = beat;
                bool finished = false;
                try
                {
                    DiffusionVideoResult result = _pipeline.Run(new DiffusionVideoRequest
                    {
                        Prompt = prompt,
                        Seed = p.Seed,
                        Adapters = Loras?.AdapterSet ?? AdapterSet.Empty,
                        DecodeAudio = false,
                        FamilyRequest = p,
                        Progress = progress => Report(p, progress),
                    }, p.CancellationToken);
                    var job = (WanJob)result.Job;
                    beat.Report("done", job.Steps, job.Steps, "complete", 0, heartbeat: false);
                    Console.WriteLine($"  [wan-timing] total: {total.Elapsed.TotalSeconds:F1}s");
                    finished = true;
                    return new GeneratedVideo { Frames = result.Frames, Fps = job.Fps, Seed = job.Seed };
                }
                finally
                {
                    _beat = null;
                    // Every Wan network releases its device memory after its phase, as the retired pipeline released all of
                    // it at a request's end. A cancelled clip never leaves the phase it stopped in (the runtime keeps a
                    // cancelled phase's weights resident for the next clip), so a clip that did not finish hands that
                    // memory back here: a cancelled DiT does not hold the GPU while the model waits loaded.
                    if (!finished) ReleaseAfterAnUnfinishedClip();
                    TrimDevicePools();
                }
            }
        }

        /// <summary>Release every network's device memory after a clip that was cancelled or failed; a failure here is logged,
        /// so it never replaces the clip's own exception.</summary>
        private void ReleaseAfterAnUnfinishedClip()
        {
            try { _pipeline?.ReleaseDevice(); }
            catch (Exception e) { Console.WriteLine($"  [wan] releasing the device memory after an unfinished clip failed: {e.Message}"); }
        }

        /// <summary>The runtime's load: the DiT, the text encoder and the VAE this model resolved.</summary>
        private DiffusionLoad Load() => new()
        {
            Backend = Backend,
            Files = new Dictionary<string, string>
            {
                [DiffusionLoad.Denoiser] = _ditPath,
                [DiffusionLoad.TextEncoder] = _tePath,
                [DiffusionLoad.Vae] = _vaePath,
            },
        };

        /// <summary>Return the direct backend's free pool buffers to the device after a clip (the GGML backends' memory goes with
        /// each component after its phase).</summary>
        private void TrimDevicePools()
        {
            if (Backend is not (BackendType.Cuda or BackendType.Cpu)) return;
            DeviceResidency.Synchronize(_allocator);
            DeviceResidency.TrimPool(_allocator);
        }

        /// <summary>The pipeline's denoiser, or null before the first clip (a test seam).</summary>
        internal WanDenoiser LoadedDenoiser => _pipeline?.LoadedDenoiser as WanDenoiser;

        // ---- progress, as the hosts have always read Wan's: text-encode, image-encode, denoise (cond / uncond passes, each step
        // done with an ETA), vae-decode (its bands), done; and heartbeat ticks while a pass or band runs.

        private WanHeartbeat _beat;
        private readonly Stopwatch _stepClock = new();

        /// <summary>A family report: a phase entered or a pass begun.</summary>
        internal void Report(VideoGenerationParams p, string phase, int step, int total, string detail)
        {
            p.CancellationToken.ThrowIfCancellationRequested();
            _beat?.Set(phase, step, total, detail);
        }

        private void Report(VideoGenerationParams p, DiffusionVideoProgress progress)
        {
            if (progress.Phase == DiffusionPhase.Denoise && progress.Step == 0) _stepClock.Restart();
            if (!progress.IsStep) return;
            int step = progress.Step, steps = progress.Total;
            p.OnStep?.Invoke(step, steps);
            WanDenoiser denoiser = LoadedDenoiser;
            var (cond, uncond) = denoiser?.LastPassSeconds ?? (0, 0);
            var (passCount, passSeconds) = denoiser?.PassTotals ?? (0, 0);
            int passes = _lastJobPasses > 0 ? _lastJobPasses : steps;
            // ETA from the mean pass so far (the first carries the weights' upload and the compile, and over-estimates).
            double eta = passCount > 0 ? passSeconds / passCount * (passes - passCount) : -1;
            Console.WriteLine($"  step {step}/{steps} ({_stepClock.Elapsed.TotalSeconds:F1}s" +
                              (uncond > 0 ? $": cond {cond:F1}s + uncond {uncond:F1}s" : "") +
                              $") — {WanLayout.FormatEta(eta)} left");
            _beat?.Report("denoise", step, steps, "step done", eta, heartbeat: false);
            if (step == steps && passCount > 0)
            {
                int served = _lastJobGuided ? 2 * steps - passCount : 0;
                Console.WriteLine($"  [wan] denoise: {passCount} DiT passes, {passSeconds / passCount:F1}s mean" +
                                  (served > 0 ? $" ({served} unconditional passes served from the guidance cache)" : ""));
            }
            _stepClock.Restart();
        }

        private int _lastJobPasses;
        private bool _lastJobGuided;

        /// <summary>The family's resolved clip: its pass count and guidance, for the ETA and the summary.</summary>
        internal void JobResolved(int passes, bool guided) => (_lastJobPasses, _lastJobGuided) = (passes, guided);

        // ---- LoRA plug-ins (ILoraPluginHost)

        public string LoraPluginType => LoraCliFlags.WanPluginType;

        /// <summary>The plug-ins in use, as <see cref="LoraCliFlags.Resolve"/> expands them (empty when none).</summary>
        public IReadOnlyList<LoraSpec> LoraSpecs => Loras?.Specs ?? Array.Empty<LoraSpec>();

        /// <summary>Bare LoRA weights (.safetensors) or a <c>wan-lora</c> plug-in config.</summary>
        public bool AcceptsLora(LoraSpec spec)
        {
            string declared = LoraCliFlags.DeclaredPluginType(spec);
            return declared == null || declared == LoraCliFlags.WanPluginType;
        }

        /// <summary>The loaded plug-ins, or null.</summary>
        internal WanLoraSet Loras { get; private set; }

        /// <summary>
        /// The steps a clip that names none samples with, guidance then off, once <paramref name="specs"/> are the plug-ins in
        /// use (null: the loaded ones): the checkpoint's own distillation, else the plug-ins' (a <c>wan-lora</c> config's
        /// <c>sampling.steps</c>, else a distillation a file or folder name advertises), else 0 for the base recipe. Read from
        /// the configs and names alone, nothing loaded or downloaded, so a host plans a clip (Studio's default steps and
        /// guidance) as it will run. A request's own steps and guidance still win, as on a distilled checkpoint.
        /// </summary>
        /// <exception cref="ArgumentException">A plug-in of another family, or a malformed <c>wan-lora</c> config.</exception>
        /// <exception cref="FileNotFoundException">A named weights or config file is missing.</exception>
        public int DistilledStepsWith(IReadOnlyList<LoraSpec> specs)
        {
            if (specs == null) return DistilledSteps > 0 ? DistilledSteps : Loras?.DistilledSteps ?? 0;
            int steps = 0;
            foreach (LoraSpec spec in specs)
            {
                string declared = LoraCliFlags.DeclaredPluginType(spec);
                if (declared != null && declared != LoraCliFlags.WanPluginType)
                    throw new ArgumentException($"{LoraCliFlags.LoraFlag} {Path.GetFileName(spec.Path)} is a {declared} plug-in; " +
                                                $"Wan ({LoraCliFlags.WanPluginType}) takes {LoraCliFlags.WanPluginType} plug-ins or bare .safetensors weights only.");
                // A config named as --lora is the plug-in itself; otherwise the one beside the weights, if any.
                WanLoraConfig config = declared != null && spec.Path.EndsWith(".json", StringComparison.OrdinalIgnoreCase)
                    ? WanLoraConfig.Load(spec.Path) : WanLoraConfig.Of(spec);
                steps = Math.Max(steps, WanLoraSet.StepsOf(spec, config));
            }
            return DistilledSteps > 0 ? DistilledSteps : steps;
        }

        /// <summary>
        /// Replace the LoRA plug-ins applied to every later clip (an empty list removes them). Each is checked against the
        /// checkpoint's modules and shapes as it loads; a failure leaves the previous set in place. An A14B plug-in whose file or
        /// folder says high_noise or low_noise adapts that expert alone.
        /// </summary>
        public void SetLoras(IReadOnlyList<LoraSpec> specs)
        {
            ArgumentNullException.ThrowIfNull(specs);
            lock (_generationLock)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                WanLoraSet loaded = null;
                if (specs.Count > 0)
                {
                    List<LoraSpec> resolved = LoraCliFlags.Resolve(specs);
                    var experts = new List<WanDenoiserWeights>();
                    try
                    {
                        foreach (GgufFile g in HighNoiseGguf != null && LowNoiseGguf != null ? new[] { HighNoiseGguf, LowNoiseGguf } : new[] { _gguf })
                            experts.Add(new WanDenoiserWeights(g));
                        loaded = WanLoraSet.Load(resolved, experts);
                    }
                    finally
                    {
                        foreach (WanDenoiserWeights w in experts) w.Dispose();
                    }
                    Console.WriteLine($"Wan LoRA: {LoraCliFlags.Describe(resolved)} applied unmerged" +
                                      (loaded.DistilledSteps > 0 ? $" (step-distilled: {loaded.DistilledSteps} steps, guidance off by default)" : ""));
                }
                else if (Loras != null)
                    Console.WriteLine("Wan LoRA: plug-ins removed.");
                WanLoraSet previous = Loras;
                if (previous != null) LoadedDenoiser?.ReleaseLora(previous);
                Loras = loaded;
                previous?.Dispose();
            }
        }

        // ---- IVideoGenerationModel capabilities ----
        // Wan is video-only and takes at most a first-frame image; the reference-conditioning
        // and joint-audio paths belong to other families (MiniMax-H3).
        string IVideoGenerationModel.VideoModelFamily => "wan";
        bool IVideoGenerationModel.SupportsTextToVideo => !RequiresImage;
        int IVideoGenerationModel.DefaultPreviewFrames => 21;
        int IVideoGenerationModel.FrameCountMultiple => 4;
        int IVideoGenerationModel.FrameCountOffset => 1;
        int IVideoGenerationModel.DefaultPreviewFps => Variant == WanVariant.TI2V ? 24 : 16;
        int IVideoGenerationModel.DefaultOutputWidth => Variant == WanVariant.TI2V ? 1280 : 832;
        int IVideoGenerationModel.DefaultOutputHeight => Variant == WanVariant.TI2V ? 704 : 480;
        int IVideoGenerationModel.ResolutionMultiple => Variant == WanVariant.TI2V ? 32 : 16;
        bool IVideoGenerationModel.SupportsAudio => false;
        // A T2V-only checkpoint refuses an image, so it must not invite one (chat would offer a photo that fails).
        bool IVideoGenerationModel.SupportsImageConditioning => SupportsImage;
        bool IVideoGenerationModel.SupportsEndImageConditioning => false;
        bool IVideoGenerationModel.SupportsReferenceConditioning => false;

        // ---- IModelArchitecture autoregressive surface: not applicable ----
        protected override float[] ForwardCore(int[] tokens) =>
            throw new NotSupportedException("WanVideoModel is a video-generation model; use GenerateVideo().");

        protected override void ResetKVCacheCore() { }

        // The diffusion networks load lazily on the first GenerateVideo call.
        public override void WarmUpKernels() { }

        public override void Dispose()
        {
            lock (_generationLock)
            {
                if (_disposed) return;
                _disposed = true;
                _pipeline?.Dispose();
                _pipeline = null;
                Loras?.Dispose();
                Loras = null;
                _gguf2?.Dispose();
                _gguf2 = null;
                base.Dispose();
            }
        }
    }

    /// <summary>
    /// Periodic "still working" ticks for the phases that spend minutes inside one device call (a DiT pass, a VAE band). Ticks
    /// go to the console and, where the caller gave one, to <see cref="VideoGenerationParams.OnProgress"/>: the Web UI turns them
    /// into a live status line. TS_WAN_HEARTBEAT_S sets the interval (default 30; 0 silences the ticks, the phase reports still
    /// fire).
    /// </summary>
    internal sealed class WanHeartbeat : IDisposable
    {
        private readonly VideoGenerationParams _p;
        private readonly Stopwatch _total;
        private readonly System.Threading.Timer _timer;
        private readonly object _lock = new();
        private string _phase = "starting", _detail = "";
        private int _step, _totalSteps;
        private double _eta = -1;
        private Stopwatch _since = Stopwatch.StartNew();

        public WanHeartbeat(VideoGenerationParams p, Stopwatch total)
        {
            _p = p;
            _total = total;
            int seconds = 30;
            string env = Environment.GetEnvironmentVariable("TS_WAN_HEARTBEAT_S");
            if (!string.IsNullOrEmpty(env) && int.TryParse(env, out int v)) seconds = v;
            if (seconds <= 0) return;
            var period = TimeSpan.FromSeconds(seconds);
            _timer = new System.Threading.Timer(_ => Tick(), null, period, period);
        }

        /// <summary>Enter a phase and report it at once; the next ticks describe it.</summary>
        public void Set(string phase, int step, int totalSteps, string detail)
        {
            double eta;
            lock (_lock)
            {
                _phase = phase; _step = step; _totalSteps = totalSteps; _detail = detail;
                _since = Stopwatch.StartNew();
                eta = _eta;
            }
            Report(phase, step, totalSteps, detail, eta, heartbeat: false);
        }

        public void Report(string phase, int step, int totalSteps, string detail, double eta, bool heartbeat)
        {
            lock (_lock) { _eta = eta; }
            _p?.OnProgress?.Invoke(new VideoGenerationProgress
            {
                Phase = phase, Step = step, TotalSteps = totalSteps, Detail = detail,
                ElapsedSeconds = _total.Elapsed.TotalSeconds, EtaSeconds = eta, Heartbeat = heartbeat,
            });
        }

        private void Tick()
        {
            string phase, detail; int step, totalSteps; double inPhase, eta;
            lock (_lock)
            {
                phase = _phase; detail = _detail; step = _step; totalSteps = _totalSteps;
                inPhase = _since.Elapsed.TotalSeconds; eta = _eta;
            }
            Console.WriteLine($"  [wan] …{phase}" +
                              (totalSteps > 0 && phase == "denoise" ? $" step {step}/{totalSteps}" : "") +
                              $" ({detail}) {inPhase:F0}s in this pass, " +
                              $"{_total.Elapsed.TotalSeconds:F0}s total" +
                              (eta > 0 ? $", {WanLayout.FormatEta(eta)} left" : ""));
            Report(phase, step, totalSteps, detail, eta, heartbeat: true);
        }

        public void Dispose() => _timer?.Dispose();
    }
}
