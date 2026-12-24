// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.QwenImage;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling.Diffusion;

namespace TensorSharp.Models.SharedDiffusion
{
    /// <summary>
    /// The generic diffusion runtime: runs a request through a family's components phase by phase
    /// (docs/design/diffusion-runtime.md section 3.4) and owns what no family has to repeat: validation against the
    /// recipe and the adapters' contract, the request's noise stream and its order of draws, residency between phases
    /// and requests (<see cref="ResidencyPlanner"/>), the sampler, guidance, mask reinjection, previews, the final
    /// resize and composite, cancellation and per-phase timings.
    /// <code>
    /// Prepare     validate; resolve the canvas, the references' VAE copies and the mask
    /// Condition   IConditioner.Encode (the vision copies of the references)
    /// EncodeRefs  IVaeCodec.Encode for each reference (posterior samples draw from the stream), and a mask's source
    /// noise       the target noise, then each reference's augmentation, from the same stream
    /// Denoise     for each step: Pack -> IDenoiser.Step (both branches when guided) -> sampler -> mask -> preview
    /// Decode      IVaeCodec.Decode
    /// Composite   resize to the requested size; a masked edit's composite onto its source
    /// </code>
    /// A pipeline serves one loaded model and runs one request at a time (a <see cref="DiffusionJobQueue"/> orders
    /// them). Its components are made on first use (making one maps its weights on the host; nothing reaches the device
    /// until it runs) and stay resident between requests unless the plan releases them.
    /// <para>It also keeps what a later request may present again (<see cref="LruMemo{TValue}"/>): a conditioning by its
    /// prompt and pictures' bytes, a VAE posterior by its picture's bytes. Both are pure functions of those bytes and the
    /// component's weights, so a request that reuses them gets the same bits and skips the phase (and the residency
    /// changes the phase would have made: on a 32 GB Mac the text encoder is not brought back beside the denoiser).</para>
    /// </summary>
    public sealed class DiffusionPipeline : IDisposable
    {
        /// <summary>The longer side, in pixels, previews are decoded at (about).</summary>
        public const int PreviewMaxSide = 384;

        /// <summary>Conditionings kept for later requests (a sixteen-picture edit's is about 340 MB), and their bytes at
        /// most.</summary>
        internal const int ConditioningMemoEntries = 4;
        internal const long ConditioningMemoBytes = 768L << 20;

        /// <summary>VAE posteriors kept for later requests (a 2048x2048 picture's mean and log-variance are 3 MB).</summary>
        internal const int PosteriorMemoEntries = 32;
        internal const long PosteriorMemoBytes = 256L << 20;

        private readonly LruMemo<ConditioningSet> _conditionings = new(ConditioningMemoEntries, ConditioningMemoBytes,
            c => c.Hidden.LongLength * sizeof(float) + (c.Modalities?.LongLength ?? 0) * sizeof(int), CopyOf);
        private readonly LruMemo<LatentPosterior> _posteriors = new(PosteriorMemoEntries, PosteriorMemoBytes,
            p => (p.Mean.LongLength + (p.LogVariance?.LongLength ?? 0)) * sizeof(float), CopyOf);

        private static ConditioningSet CopyOf(ConditioningSet c) =>
            new((float[])c.Hidden.Clone(), c.Rows, c.Width, (int[])c.Modalities?.Clone()) { Approximate = c.Approximate };

        // An approximate conditioning (DiffusionRequest.ReuseTextEncoderKv) is kept under its own key, which only a request that
        // takes the approximation reads (after the exact one): a request without it gets the fresh encode's bits.
        private const string ApproximateKeySuffix = ":approximate";

        private bool Remembered(string key, bool approximate, out ConditioningSet conditioning) =>
            _conditionings.TryGet(key, out conditioning) ||
            (approximate && _conditionings.TryGet(key + ApproximateKeySuffix, out conditioning));

        private void Remember(string key, ConditioningSet conditioning) =>
            _conditionings.Add(conditioning.Approximate ? key + ApproximateKeySuffix : key, conditioning);

        private static LatentPosterior CopyOf(LatentPosterior p) =>
            new(p.Shape, (float[])p.Mean.Clone(), (float[])p.LogVariance?.Clone());

        /// <summary>The memos' sizes and hits (a test seam).</summary>
        internal (int Conditionings, long ConditioningHits, int Posteriors, long PosteriorHits) MemoStats =>
            (_conditionings.Count, _conditionings.Hits, _posteriors.Count, _posteriors.Hits);

        private readonly IDiffusionFamily _family;
        private readonly DiffusionLoad _load;
        private readonly ResidencyPlanner _planner;
        private readonly Action<string> _log;
        private readonly object _gate = new();
        private readonly HashSet<DiffusionComponent> _resident = new();
        private readonly Dictionary<DiffusionComponent, long> _workspaces = new();
        // The component of the phase running now (null between phases).
        private DiffusionComponent? _running;
        private IConditioner _conditioner;
        private IVaeCodec _vae;
        private IDenoiser _denoiser;
        private bool _disposed;

        /// <param name="planner">The residency planner; null plans against the backend's free device memory less its
        /// headroom (<see cref="GpuMemoryBudget.TryGetReservationSpareBytes(BackendType, out long)"/>: the CUDA and Vulkan
        /// backends' device memory, and Metal's recommended working set, a hard ceiling on unified memory past which command
        /// buffers fail; elsewhere everything stays resident).</param>
        /// <param name="log">Where progress lines go (null: the console).</param>
        public DiffusionPipeline(IDiffusionFamily family, DiffusionLoad load, ResidencyPlanner planner = null, Action<string> log = null)
        {
            _family = family ?? throw new ArgumentNullException(nameof(family));
            _load = load ?? throw new ArgumentNullException(nameof(load));
            _log = log ?? Console.WriteLine;
            family.DefaultRecipe.Validate();
            BackendType backend = load.Backend;
            _planner = planner ?? new ResidencyPlanner(
                () => GpuMemoryBudget.TryGetReservationSpareBytes(backend, out long spare) ? spare : null, _log,
                () => GpuMemoryBudget.TryGetReservationFreeBytes(backend, out long free) ? free : null);
        }

        public IDiffusionFamily Family => _family;

        /// <summary>Whether <paramref name="component"/>'s weights are on the device now (as far as the pipeline knows).</summary>
        public bool IsResident(DiffusionComponent component)
        {
            lock (_gate) return _resident.Contains(component);
        }

        /// <summary>
        /// Run one request. <paramref name="cancellationToken"/> is checked between phases, between steps and (by the
        /// codec) between VAE tile rows; <paramref name="betweenSteps"/> runs before every step after the first (a
        /// queue's checkpoint, which may give the model to waiting compute work). A cancelled or failed run releases
        /// the components' activations and keeps their weights resident, except the weights of the phase that failed
        /// (see <see cref="ReleaseFailedPhase"/>). A request the device cannot hold is refused before any phase runs
        /// (<see cref="RequestRefusedException"/>, <see cref="ResidencyPlan.Refused"/>).
        /// </summary>
        public DiffusionResult Run(DiffusionRequest request, CancellationToken cancellationToken = default, Action betweenSteps = null)
        {
            ArgumentNullException.ThrowIfNull(request);
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                var total = Stopwatch.StartNew();
                Report(request, new DiffusionProgress(DiffusionPhase.Prepare));
                Prepared job = Prepare(request);
                if (job.Mask?.IsEmpty == true)
                {
                    _log($"{_family.DisplayName}: empty edit mask; returning the original image without inference.");
                    return new DiffusionResult
                    {
                        Image = job.Mask.UnchangedCopy(),
                        Recipe = job.Effective(request),
                        Timings = new DiffusionTimings { Total = total.Elapsed.TotalSeconds },
                    };
                }
                cancellationToken.ThrowIfCancellationRequested();
                try
                {
                    return Execute(request, job, total, cancellationToken, betweenSteps);
                }
                catch (Exception error)
                {
                    if (error is not OperationCanceledException) ReleaseFailedPhase();
                    ReleaseWorkspaces();
                    throw;
                }
                finally
                {
                    _running = null;
                }
            }
        }

        private DiffusionResult Execute(DiffusionRequest request, Prepared job, Stopwatch total, CancellationToken ct, Action betweenSteps)
        {
            IReferencePolicy policy = _family.References;
            ResidencyPlan plan = PlanResidency(job);
            // --diffusion-products int8: rotated INT8 rows take more than a 4-bit file's. Where a phase does not fit with
            // them, the denoiser holds its weights as stored (the option then runs as it did before the rows) and the
            // request is planned again: the option never refuses what the stored weights can run.
            if (plan.Refused && Denoiser is IWideFormDenoiser wide && wide.HoldAsStored())
            {
                Console.Error.WriteLine($"[diffusion-products] int8: {_family.DisplayName}'s rotated INT8 rows and this request's " +
                    $"memory need about {plan.MinimumPeak / 1e9:0.0} GB of the {(plan.Capacity ?? 0) / 1e9:0.0} GB of device memory free for them; the " +
                    "denoiser's weights stay as stored.");
                plan = PlanResidency(job);
            }
            if (plan.Refused)
                throw new RequestRefusedException(Refusal(job, plan));
            INoiseSource noise = _family.Noise(job.NoiseRequest ?? request);
            job.NoiseRequest = null;   // a cropped edit's whole presented canvas is not needed past the stream's key
            var clock = Stopwatch.StartNew();

            // ---- Condition: text, and the references' vision copies (an earlier request's encode of the same prompt and
            // pictures answers without the phase).
            PresentedImage[] pictures = job.Pictures;
            string[] pictureKeys = pictures.Select(p => ContentKey.Of(p.Image)).ToArray();
            string positiveKey = ContentKey.Of(request.Prompt ?? string.Empty, pictureKeys);
            string negativeKey = job.Guided ? ContentKey.Of(request.NegativePrompt ?? string.Empty, pictureKeys) : null;
            bool approximate = job.ReuseTextEncoderKv;
            bool reusedPositive = Remembered(positiveKey, approximate, out ConditioningSet positive);
            ConditioningSet negative = null;
            bool reusedNegative = !job.Guided || Remembered(negativeKey, approximate, out negative);
            if (!reusedPositive || !reusedNegative)
            {
                EnterPhase(request, DiffusionPhase.Condition, DiffusionComponent.Conditioner, plan);
                IConditioner conditioner = Conditioner;
                if (!reusedPositive)
                {
                    positive = conditioner.Encode(request.Prompt ?? string.Empty, pictures, approximate, ct);
                    Remember(positiveKey, positive);
                }
                if (!reusedNegative)
                {
                    negative = conditioner.Encode(request.NegativePrompt ?? string.Empty, pictures, approximate, ct);
                    Remember(negativeKey, negative);
                }
                LeavePhase(DiffusionComponent.Conditioner, job.Demand(DiffusionPhase.Condition));
            }
            double conditionSeconds = clock.Elapsed.TotalSeconds, vision = positive.VisionSeconds + (negative?.VisionSeconds ?? 0);
            ct.ThrowIfCancellationRequested();

            // ---- EncodeRefs: each reference's posterior (its sample drawn now, before the target noise), a mask's source.
            // A picture an earlier request encoded answers from the memo; the phase runs for the rest.
            clock.Restart();
            var references = new LatentRef[job.Inputs.Length];
            float[] sourceRows = null, maskWeights = null;
            int maskValues = 0, reusedEncodes = 0, ranEncodes = 0;
            if (job.EncodesReferences)
            {
                var posteriors = new LatentPosterior[references.Length];
                var keys = new string[references.Length];
                for (int i = 0; i < references.Length; i++)
                {
                    keys[i] = ContentKey.Of(job.VaeCopies[i]);
                    if (_posteriors.TryGet(keys[i], out posteriors[i])) reusedEncodes++;
                }
                // The posterior mean at the sampling canvas keeps a mask's blend independent of the stream: the first
                // reference's own encode when its VAE copy is that size, else a separate one.
                bool masked = job.Mask is { IsFull: false };
                RgbImage sourceImage = null;
                string sourceKey = null;
                LatentPosterior source = null;
                if (masked)
                {
                    var (w, h) = job.Canvas.Sampling;
                    if (references.Length == 0 || job.VaeCopies[0].Width != w || job.VaeCopies[0].Height != h)
                    {
                        sourceImage = _family.ResizeOutput(job.Inputs[0], w, h);
                        sourceKey = ContentKey.Of(sourceImage);
                        if (_posteriors.TryGet(sourceKey, out source)) reusedEncodes++;
                    }
                }
                // The phase runs only for a picture the memo does not hold; each posterior's sample is drawn as soon as it is
                // known, in reference order, as before.
                bool encodes = posteriors.Any(p => p == null) || (sourceImage != null && source == null);
                if (encodes) EnterPhase(request, DiffusionPhase.EncodeReferences, DiffusionComponent.Vae, plan);
                for (int i = 0; i < references.Length; i++)
                {
                    if (posteriors[i] == null)
                    {
                        ct.ThrowIfCancellationRequested();
                        posteriors[i] = Vae.Encode(job.VaeCopies[i], ct);
                        _posteriors.Add(keys[i], posteriors[i]);
                        ranEncodes++;
                    }
                    references[i] = policy.FromPosterior(posteriors[i], i, noise);
                }
                if (masked)
                {
                    if (sourceImage != null && source == null)
                    {
                        ct.ThrowIfCancellationRequested();
                        source = Vae.Encode(sourceImage, ct);
                        _posteriors.Add(sourceKey, source);
                        ranEncodes++;
                    }
                    source ??= posteriors[0];
                    if (source.Shape != job.Target)
                        throw new InvalidOperationException($"The mask's source encodes to {source.Shape}, not the target's {job.Target}.");
                    sourceRows = _family.ToRows(policy.SourceLatent(source));
                    (maskWeights, maskValues) = _family.MaskRows(job.Mask.LatentWeights(job.Target.Width, job.Target.Height), job.Target);
                }
                if (encodes) LeavePhase(DiffusionComponent.Vae, job.Demand(DiffusionPhase.EncodeReferences));
            }
            double encodeSeconds = clock.Elapsed.TotalSeconds;
            var memoUse = (Rows: positive.Rows, Conditioning: reusedPositive && reusedNegative, Reused: reusedEncodes, Ran: ranEncodes);
            ct.ThrowIfCancellationRequested();

            // ---- The target noise, then the references' augmentation, from the same stream.
            float[] eps = _family.ToRows(new LatentTensor(job.Target, noise.Next(job.Target.Count)));
            foreach (LatentRef reference in references) policy.Augment(reference, noise);
            float[] x = (float[])eps.Clone();

            // ---- Denoise.
            clock.Restart();
            EnterPhase(request, DiffusionPhase.Denoise, DiffusionComponent.Denoiser, plan);
            // Where the device holds every component, the decoder's weights are read on the host while the denoiser computes
            // on the device (IVaeCodec.PrepareDecode: no device call), so the decode does not start with that read.
            Task decoderReady = PrepareDecodeBeside(plan);
            IDenoiser denoiser = Denoiser;
            IDiffusionSampler sampler = job.Recipe.CreateSampler();
            sampler.Reset();
            if (sourceRows != null) EditMask.Reinject(x, sourceRows, eps, maskWeights, maskValues, job.Sigmas[0]);
            int interval = request.PreviewCount > 0 ? Math.Max(1, (job.Steps + request.PreviewCount) / (request.PreviewCount + 1)) : 0;
            var stepSeconds = new double[job.Steps];
            try
            {
                Denoise(request, job, denoiser, sampler, x, eps, positive, negative, references, sourceRows, maskWeights, maskValues,
                    interval, stepSeconds, ct, betweenSteps);
            }
            finally
            {
                // The request's per-request state (a prefix cache's keys and values) goes before the decode needs the room.
                denoiser.FinishRequest();
            }
            LeavePhase(DiffusionComponent.Denoiser, job.Demand(DiffusionPhase.Denoise));
            double denoiseSeconds = clock.Elapsed.TotalSeconds;
            ct.ThrowIfCancellationRequested();

            // ---- Decode.
            clock.Restart();
            EnterPhase(request, DiffusionPhase.Decode, DiffusionComponent.Vae, plan);
            decoderReady.Wait(CancellationToken.None);
            RgbImage image = Vae.Decode(_family.FromRows(x, job.Target), ct);
            LeavePhase(DiffusionComponent.Vae, job.Demand(DiffusionPhase.Decode));
            double decodeSeconds = clock.Elapsed.TotalSeconds;
            return Finish(request, job, total, image, positive, references, plan, conditionSeconds, vision, encodeSeconds, denoiseSeconds,
                stepSeconds, decodeSeconds, clock, memoUse);
        }

        /// <summary>Starts <see cref="IVaeCodec.PrepareDecode"/> on a worker where <paramref name="plan"/> keeps every
        /// component resident (a plan that releases components between phases has no memory to spare for the decoder's
        /// weights during the denoise). The task never faults: a preparation that fails leaves the read, and its error, to
        /// the decode.</summary>
        private Task PrepareDecodeBeside(ResidencyPlan plan)
        {
            if (!plan.KeepsAll) return Task.CompletedTask;
            Action work = Vae.PrepareDecode();   // the codec is made, and prepares what needs this thread, here
            if (work == null) return Task.CompletedTask;
            return Task.Run(() =>
            {
                try { work(); }
                catch (Exception) { }
            });
        }

        private void Denoise(DiffusionRequest request, Prepared job, IDenoiser denoiser, IDiffusionSampler sampler, float[] x, float[] eps,
            ConditioningSet positive, ConditioningSet negative, LatentRef[] references, float[] sourceRows, float[] maskWeights,
            int maskValues, int interval, double[] stepSeconds, CancellationToken ct, Action betweenSteps)
        {
            for (int i = 0; i < job.Steps; i++)
            {
                if (i > 0) betweenSteps?.Invoke();
                ct.ThrowIfCancellationRequested();
                var stepClock = Stopwatch.StartNew();
                float sigma = job.Sigmas[i], next = job.Sigmas[i + 1];
                var (headStart, headStop) = job.Recipe.HeadsFor(i, sigma, next);
                var state = new StepState(i, job.Steps, sigma, next, headStart, headStop);
                float[] velocity = Predict(denoiser, x, positive, references, job, state, ct);
                if (negative != null)
                {
                    // A denoiser may hand back its own output buffer, which its next step rewrites.
                    velocity = (float[])velocity.Clone();
                    float[] unconditional = Predict(denoiser, x, negative, references, job, state, ct);
                    for (int k = 0; k < velocity.Length; k++)
                        velocity[k] = unconditional[k] + job.Cfg * (velocity[k] - unconditional[k]);
                }
                sampler.Step(x, velocity, sigma, next);
                if (sourceRows != null) EditMask.Reinject(x, sourceRows, eps, maskWeights, maskValues, next);
                stepSeconds[i] = stepClock.Elapsed.TotalSeconds;
                string heads = job.Recipe.Heads == HeadPolicy.None ? "" : $" (heads {headStart}..{headStop})";
                _log($"  [diffusion] {_family.Id} step {i + 1}/{job.Steps} sigma {sigma:0.#####} -> {next:0.#####}{heads} {stepSeconds[i]:F2}s");
                RgbImage preview = null;
                if (request.Progress != null && interval > 0 && i + 1 < job.Steps && (i + 1) % interval == 0)
                    preview = Preview(x, velocity, next, sourceRows, eps, maskWeights, maskValues, job);
                Report(request, new DiffusionProgress(DiffusionPhase.Denoise, i + 1, job.Steps, preview));
            }
        }

        private DiffusionResult Finish(DiffusionRequest request, Prepared job, Stopwatch total, RgbImage image, ConditioningSet positive,
            LatentRef[] references, ResidencyPlan plan, double conditionSeconds, double vision, double encodeSeconds, double denoiseSeconds,
            double[] stepSeconds, double decodeSeconds, Stopwatch clock, (int Rows, bool Conditioning, int Reused, int Ran) memoUse)
        {
            // ---- Composite: the requested size, a masked edit's source canvas.
            clock.Restart();
            Report(request, new DiffusionProgress(DiffusionPhase.Composite));
            RgbImage output = job.Mask != null ? job.Mask.Composite(image, _family.ResizeOutput)
                : image.Width == job.Canvas.Output.Width && image.Height == job.Canvas.Output.Height ? image
                : _family.ResizeOutput(image, job.Canvas.Output.Width, job.Canvas.Output.Height);
            double compositeSeconds = clock.Elapsed.TotalSeconds;

            var timings = new DiffusionTimings
            {
                Text = Math.Max(0, conditionSeconds - vision),
                Vision = vision,
                VaeEncode = encodeSeconds,
                Denoise = denoiseSeconds,
                Steps = stepSeconds,
                Decode = decodeSeconds,
                Composite = compositeSeconds,
                Total = total.Elapsed.TotalSeconds,
                ConditioningRows = memoUse.Rows,
                ReusedConditioning = memoUse.Conditioning,
                ReusedEncodes = memoUse.Reused,
                RanEncodes = memoUse.Ran,
            };
            _log($"  [diffusion] {_family.Id} {job.Canvas.Sampling.Width}x{job.Canvas.Sampling.Height}, {positive.Rows} conditioning rows, " +
                 $"{references.Length} reference(s): text {timings.Text:F2}s{(memoUse.Conditioning ? " (reused)" : "")}, vision {timings.Vision:F2}s, " +
                 $"VAE encode {timings.VaeEncode:F2}s{(memoUse.Reused > 0 ? $" ({memoUse.Reused} of {memoUse.Reused + memoUse.Ran} reused)" : "")}, " +
                 $"denoise {timings.Denoise:F2}s ({timings.Denoise / job.Steps:F2}s/step), decode {timings.Decode:F2}s, total {timings.Total:F2}s");
            return new DiffusionResult { Image = output, Recipe = job.Effective(request), Timings = timings, Residency = plan };
        }

        private float[] Predict(IDenoiser denoiser, float[] x, ConditioningSet conditioning, IReadOnlyList<LatentRef> references,
            Prepared job, StepState state, CancellationToken ct)
        {
            DiffusionLayout layout = _family.Pack(conditioning, references, job.Target, state);
            StepOutput output = denoiser.Step(new DenoiseStepInputs
            {
                Latent = x,
                Conditioning = conditioning,
                References = references,
                Layout = layout,
                Step = state,
                Recipe = job.Recipe,
                ReuseReferenceKv = job.ReuseReferenceKv,
            }, job.Adapters, ct);
            if (output.Velocity.Length != x.Length)
                throw new InvalidOperationException($"{_family.DisplayName}'s denoiser predicted {output.Velocity.Length} values for {x.Length} latent values.");
            return output.Velocity;
        }

        private RgbImage Preview(float[] x, float[] velocity, float next, float[] sourceRows, float[] eps, float[] maskWeights,
            int maskValues, Prepared job)
        {
            try
            {
                // The state still holds noise at sigma_next; x0 = x - sigma_next * v is the step's clean estimate.
                float[] clean = EulerFlowSampler.Denoised(x, velocity, next);
                if (sourceRows != null) EditMask.Reinject(clean, sourceRows, eps, maskWeights, maskValues, 0f);
                RgbImage preview = Vae.Preview(_family.FromRows(clean, job.Target), PreviewMaxSide);
                _resident.Add(DiffusionComponent.Vae);
                return job.Mask != null ? job.Mask.Composite(preview) : preview;
            }
            catch (Exception error) when (error is not OperationCanceledException)
            {
                _log($"  [diffusion] preview decode skipped: {error.Message}");
                return null;
            }
        }

        // ---- Prepare

        /// <summary>A validated request: what every later phase reads.</summary>
        private sealed class Prepared
        {
            public SamplingRecipe Recipe;
            public int Steps;
            public float[] Sigmas;
            public float Cfg;
            public bool Guided;
            public AdapterSet Adapters;
            public DiffusionCanvas Canvas;
            public LatentShape Target;
            public EditMask Mask;
            public RgbImage[] Inputs;
            /// <summary>The request with its references as a transparent edit presents them (<see cref="EditMask.ForConditioning"/>),
            /// for the family's noise; null when that is the request itself.</summary>
            public DiffusionRequest NoiseRequest;
            public RgbImage[] VaeCopies;
            public PresentedImage[] Pictures = Array.Empty<PresentedImage>();
            public bool EncodesReferences;
            public bool ReuseReferenceKv;
            public bool ReuseTextEncoderKv;
            public List<PhaseDemand> Demands;
            public long TargetRows, ReferenceRows;

            public long Demand(DiffusionPhase phase) => Demands.FirstOrDefault(d => d.Phase == phase).WorkingBytes;

            public DiffusionEffectiveRecipe Effective(DiffusionRequest request) => new()
            {
                Steps = Steps,
                Sigmas = Sigmas,
                Cfg = Cfg,
                Seed = request.Seed,
                Canvas = Canvas,
                Recipe = Recipe,
                Adapters = Adapters.Adapters.Select(a => a.Name).ToArray(),
            };
        }

        private Prepared Prepare(DiffusionRequest r)
        {
            string name = _family.DisplayName;
            if (r.Steps < 0 || !float.IsFinite(r.Cfg) || r.Cfg < 0)
                throw new ArgumentException("Steps and CFG must be finite and nonnegative (zero selects the model default).");
            IReadOnlyList<DiffusionReference> references = r.References ?? Array.Empty<DiffusionReference>();
            foreach (DiffusionReference reference in references)
                if (reference?.Image == null) throw new ArgumentException("A reference has no image.");
            DiffusionGeometry geometry = _family.Geometry;
            if (references.Count > geometry.MaxReferences)
                throw new ArgumentException(geometry.MaxReferences == 0
                    ? $"{name} does not edit images; drop the reference images."
                    : $"{name} takes at most {geometry.MaxReferences} reference images; this request has {references.Count}.");

            AdapterSet adapters = r.Adapters ?? AdapterSet.Empty;
            adapters.Contract?.Validate(r.Steps, r.Cfg);
            SamplingRecipe recipe = adapters.Contract?.Apply(_family.DefaultRecipe) ?? _family.DefaultRecipe;
            int steps = recipe.ResolveSteps(r.Steps);
            float cfg = r.Cfg > 0 ? r.Cfg : recipe.Cfg;
            if (_family.Guidance == DiffusionGuidance.None)
            {
                if (cfg > 1f) throw new ArgumentException($"{name} is guidance-distilled: cfg must be 1 (or left unset).");
                if (!string.IsNullOrWhiteSpace(r.NegativePrompt)) throw new ArgumentException($"{name} takes no negative prompt.");
            }
            if (r.ReferenceFloor is int floor)
            {
                if (_family.ReferenceFloorRange is not { } range)
                    throw new ArgumentException($"{name} scales its references by its own rules; it takes no reference floor.");
                if (floor < range.Min || floor > range.Max)
                    throw new ArgumentException(
                        $"{name}'s reference floor must be between {range.Min} and {range.Max} pixels (its own is {range.Max}); got {floor}.");
            }
            if (r.ReuseReferenceKv)
            {
                if (!_family.ReusesReferenceKv)
                    throw new ArgumentException($"{name} takes no reference key/value reuse; every step computes every row.");
                if (references.Count == 0)
                    throw new ArgumentException($"{name}'s reference key/value reuse keeps an edit's reference pictures; this request has none.");
            }
            if (r.ReuseTextEncoderKv)
            {
                if (!_family.ReusesTextEncoderKv)
                    throw new ArgumentException($"{name} takes no text-encoder key/value reuse.");
                if (references.Count == 0)
                    throw new ArgumentException($"{name}'s text-encoder key/value reuse keeps an edit's pictures' rows; this request has none.");
            }
            RgbImage first = references.Count > 0 ? references[0].Image : null;
            EditMask mask = r.Mask == null ? null : EditMask.Create(r.Mask, first);
            if (mask is { IsEmpty: false, IsFull: false })
            {
                EditMask asked = mask;
                mask = _family.SampledSelection(r, mask);
                if (!ReferenceEquals(mask, asked) && mask.IsCropped && !asked.IsCropped)
                    _log($"{name}: the selection ({mask.Selection.Width}x{mask.Selection.Height} of {first.Width}x{first.Height}) is too " +
                         $"small to edit on the whole picture; sampling its {mask.Width}x{mask.Height} crop.");
            }
            var job = new Prepared
            {
                Recipe = recipe, Steps = steps, Cfg = cfg,
                Guided = _family.Guidance == DiffusionGuidance.Cfg && cfg > 1f,
                Adapters = adapters, Mask = mask,
                Inputs = references.Select(x => x.Image).ToArray(),
                ReuseReferenceKv = r.ReuseReferenceKv,
                ReuseTextEncoderKv = r.ReuseTextEncoderKv,
            };
            // The canvas is resolved (and a bad size refused) before an empty selection returns its source unchanged.
            job.Canvas = _family.ResolveCanvas(r, mask);
            job.Target = geometry.LatentOf(job.Canvas.Sampling.Width, job.Canvas.Sampling.Height);
            long Rows(LatentShape s) => (long)(s.Height / geometry.Patch) * (s.Width / geometry.Patch);
            job.TargetRows = Rows(job.Target);
            // A schedule shifted by the image's size (Qwen-Image-2.1's) reads the target's denoiser tokens.
            job.Sigmas = recipe.SigmasFor(steps, job.TargetRows);
            if (mask?.IsEmpty == true) return job;
            if (mask != null)
            {
                // A transparent edit presents every reference without its hidden RGB (flattened over gray for an RGB VAE),
                // to the encoders and to a noise stream keyed to the pictures alike.
                bool changed = false;
                for (int i = 0; i < job.Inputs.Length; i++)
                {
                    RgbImage presented = mask.ForConditioning(job.Inputs[i], geometry.VaeHasAlpha);
                    changed |= !ReferenceEquals(presented, job.Inputs[i]);
                    job.Inputs[i] = presented;
                }
                if (changed)
                    job.NoiseRequest = r.WithReferences(job.Inputs.Select((image, i) => references[i] with { Image = image }).ToArray());
                // A selection's canvas (or crop) is the first picture the encoders see; the others keep their own.
                job.Inputs[0] = mask.Sampled(job.Inputs[0]);
            }
            // Both copies of every reference are made (and a bad one refused) before any component runs: the vision copy
            // the conditioner reads, and the VAE copy the encoder reads.
            job.VaeCopies = new RgbImage[job.Inputs.Length];
            job.Pictures = new PresentedImage[job.Inputs.Length];
            for (int i = 0; i < job.Inputs.Length; i++)
            {
                job.Pictures[i] = _family.References.ForVision(job.Inputs[i], i, job.Canvas, r);
                job.VaeCopies[i] = _family.References.ForVae(job.Inputs[i], i, job.Canvas, r);
            }
            job.EncodesReferences = job.Inputs.Length > 0 || mask is { IsFull: false };

            var workload = new DiffusionWorkload(job.Target,
                job.VaeCopies.Select(c => new LatentShape(geometry.LatentChannels, 1, c.Height / geometry.VaeFactor, c.Width / geometry.VaeFactor)).ToArray(),
                r.Prompt ?? string.Empty) { Pictures = job.Pictures, ReuseReferenceKv = r.ReuseReferenceKv, ReuseTextEncoderKv = r.ReuseTextEncoderKv };
            job.Demands = new List<PhaseDemand> { new(DiffusionPhase.Condition, DiffusionComponent.Conditioner, Conditioner.WorkingBytes(workload, DiffusionPhase.Condition)) };
            if (job.EncodesReferences)
                job.Demands.Add(new(DiffusionPhase.EncodeReferences, DiffusionComponent.Vae, Vae.WorkingBytes(workload, DiffusionPhase.EncodeReferences)));
            job.Demands.Add(new(DiffusionPhase.Denoise, DiffusionComponent.Denoiser, Denoiser.WorkingBytes(workload, DiffusionPhase.Denoise)));
            job.Demands.Add(new(DiffusionPhase.Decode, DiffusionComponent.Vae, Vae.WorkingBytes(workload, DiffusionPhase.Decode)));
            job.ReferenceRows = workload.References.Sum(Rows);
            _log($"{name}: {job.Canvas.Sampling.Width}x{job.Canvas.Sampling.Height}" +
                 (job.Canvas.Output != job.Canvas.Sampling ? $" (returned at {job.Canvas.Output.Width}x{job.Canvas.Output.Height})" : "") +
                 $", {recipe.Describe(steps)}, seed {r.Seed}, {job.Inputs.Length} reference(s)" +
                 (mask != null ? ", masked" : "") + (adapters.IsEmpty ? "" : $", adapters {string.Join(", ", adapters.Adapters.Select(a => a.Name))}"));
            return job;
        }

        // ---- residency

        private ResidencyPlan PlanResidency(Prepared job)
        {
            var weights = new Dictionary<DiffusionComponent, long>
            {
                [DiffusionComponent.Conditioner] = Conditioner.WeightBytes,
                [DiffusionComponent.Vae] = Vae.WeightBytes,
                [DiffusionComponent.Denoiser] = Denoiser.WeightBytes,
            };
            string geometryClass = $"{job.Canvas.Sampling.Width}x{job.Canvas.Sampling.Height}, {job.Inputs.Length} reference(s)";
            return _planner.Plan(job.Demands, weights, _resident.ToArray(), new Dictionary<DiffusionComponent, long>(_workspaces), geometryClass);
        }

        /// <summary>
        /// The one-line reason a request the device cannot hold is refused (see <see cref="ResidencyPlan.Refused"/>: one test,
        /// against the device's free memory, for every request). An edit whose text-and-vision encoding or denoising step is
        /// what does not fit names its rows: its references add rows to both phases, and fewer or smaller ones are the remedy
        /// (decision D11).
        /// </summary>
        private string Refusal(Prepared job, ResidencyPlan plan)
        {
            static string Gb(long bytes) => (bytes / 1e9).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture) + " GB";
            if (job.Inputs.Length > 0 && plan.Limiting.Phase is DiffusionPhase.Condition or DiffusionPhase.Denoise)
            {
                string what = plan.Limiting.Phase == DiffusionPhase.Condition ? "the text and vision encoding" : "a denoising step";
                return $"{_family.DisplayName}: this edit is too large for the device. Its {job.Inputs.Length} reference image(s) add " +
                       $"{job.ReferenceRows:N0} rows to the {job.TargetRows:N0} rows of the {job.Canvas.Sampling.Width}x{job.Canvas.Sampling.Height} " +
                       $"picture (and their vision tokens to the prompt), and {what} would need about {Gb(plan.MinimumPeak)} of the " +
                       $"{Gb(plan.Capacity ?? 0)} of device memory free for it. Use fewer or smaller reference images, or a smaller size.";
            }
            string phase = plan.Limiting.Phase switch
            {
                DiffusionPhase.Condition => "text encoding",
                DiffusionPhase.EncodeReferences => "reference encoding",
                DiffusionPhase.Denoise => "denoise",
                DiffusionPhase.Decode => "VAE decode",
                _ => plan.Limiting.Phase.ToString().ToLowerInvariant(),
            };
            string component = plan.Limiting.Component switch
            {
                DiffusionComponent.Conditioner => "text encoder",
                DiffusionComponent.Denoiser => "denoiser",
                DiffusionComponent.Vae => "VAE",
                _ => plan.Limiting.Component.ToString().ToLowerInvariant(),
            };
            var (w, h) = job.Canvas.Sampling;
            return $"{_family.DisplayName} cannot run {w}x{h} on this device: its {phase} alone needs {Gb(plan.MinimumPeak)} " +
                   $"(the {component}'s {Gb(plan.LimitingWeights)} of weights and {Gb(plan.Limiting.WorkingBytes)} of working memory), " +
                   $"more than the {Gb(plan.Capacity ?? 0)} of device memory free for it. Use a smaller size or a smaller " +
                   "quantization, or free the device.";
        }

        /// <summary>Make the plan's releases before <paramref name="phase"/>; <paramref name="component"/> is resident from
        /// here on (its first use uploads it, whether or not the phase finishes).</summary>
        private void EnterPhase(DiffusionRequest request, DiffusionPhase phase, DiffusionComponent component, ResidencyPlan plan)
        {
            foreach (ResidencyRelease release in plan.Before(phase))
            {
                IResidentComponent released = Created(release.Component);
                if (released == null) continue;
                // A weights release drops the workspace too: its cached plans bind the weights.
                released.ReleaseWorkspace();
                _workspaces.Remove(release.Component);
                if (!release.Weights) continue;
                released.ReleaseDevice();
                _resident.Remove(release.Component);
            }
            _resident.Add(component);
            _running = component;
            Report(request, new DiffusionProgress(phase));
        }

        /// <summary>
        /// A phase failed (a device allocation that failed while its component's weights were being bound or uploaded, a
        /// backend error): which of that component's device copies exist is no longer known, so the plan must not count its
        /// weights as held, or the next request is planned against memory it does not have and fails as well (measured on
        /// the RTX A4500: after the text encoder's upload failed for another process's allocation, the next request kept
        /// "everything resident" against a budget inflated by its 15.5 GB). Its copies are released (the weights stay
        /// mapped; the next request uploads them again) and it is no longer resident.
        /// </summary>
        private void ReleaseFailedPhase()
        {
            if (_running is not DiffusionComponent failed) return;
            _running = null;
            try { Created(failed)?.ReleaseDevice(); }
            catch (Exception error) { _log($"  [diffusion] releasing the {failed.ToString().ToLowerInvariant()} after its phase failed: {error.Message}"); }
            _resident.Remove(failed);
            _workspaces.Remove(failed);
        }

        /// <summary>The phase finished: its component keeps its workspace (cached plans) for the next request.</summary>
        private void LeavePhase(DiffusionComponent component, long workingBytes)
        {
            _workspaces[component] = Math.Max(_workspaces.GetValueOrDefault(component), workingBytes);
            _running = null;
            if (Created(component) is { ReleaseAfterPhase: true } released)
            {
                released.ReleaseWorkspace();
                released.ReleaseDevice();
                _workspaces.Remove(component);
                _resident.Remove(component);
            }
        }

        private void ReleaseWorkspaces()
        {
            foreach (DiffusionComponent c in Enum.GetValues<DiffusionComponent>())
            {
                try { Created(c)?.ReleaseWorkspace(); }
                catch (Exception error) { _log($"  [diffusion] releasing the {c.ToString().ToLowerInvariant()}'s workspace failed: {error.Message}"); }
            }
            _workspaces.Clear();
        }

        private static void Report(DiffusionRequest request, DiffusionProgress progress) => request.Progress?.Invoke(progress);

        // ---- components

        private IConditioner Conditioner => _conditioner ??= _family.CreateConditioner(_load)
            ?? throw new InvalidOperationException($"{_family.DisplayName} made no conditioner.");
        private IVaeCodec Vae => _vae ??= _family.CreateVae(_load)
            ?? throw new InvalidOperationException($"{_family.DisplayName} made no VAE.");
        private IDenoiser Denoiser => _denoiser ??= _family.CreateDenoiser(_load)
            ?? throw new InvalidOperationException($"{_family.DisplayName} made no denoiser.");

        private IResidentComponent Created(DiffusionComponent component) => component switch
        {
            DiffusionComponent.Conditioner => _conditioner,
            DiffusionComponent.Vae => _vae,
            DiffusionComponent.Denoiser => _denoiser,
            _ => null,
        };

        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                _denoiser?.Dispose(); _denoiser = null;
                _vae?.Dispose(); _vae = null;
                _conditioner?.Dispose(); _conditioner = null;
                _conditionings.Clear();
                _posteriors.Clear();
                _resident.Clear();
                _workspaces.Clear();
            }
        }
    }
}
