// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;
using TensorSharp.Models.QwenImage;
using TensorSharp.Runtime.Scheduling.Diffusion;

namespace TensorSharp.Models.SharedDiffusion
{
    /// <summary>
    /// A diffusion family on the shared runtime (docs/design/diffusion-runtime.md section 3.2): its geometry, its
    /// components, its default recipe and the layout of its packed sequence. <see cref="DiffusionPipeline"/> owns the
    /// rest: the phases, residency, sampling, guidance, masks and the final composite.
    /// </summary>
    public interface IDiffusionFamily
    {
        /// <summary>The architecture id (logs, refusals).</summary>
        string Id { get; }

        /// <summary>The name refusals use ("MiniMax-H3-Image").</summary>
        string DisplayName { get; }

        DiffusionGeometry Geometry { get; }

        /// <summary>The <see cref="DiffusionRequest.ReferenceFloor"/> values the family takes (the largest is its own
        /// floor), or null when it scales its references by rules a request does not change (the default).</summary>
        (int Min, int Max)? ReferenceFloorRange => null;

        /// <summary>Whether the family's denoiser takes <see cref="DiffusionRequest.ReuseReferenceKv"/> (the default: no).</summary>
        bool ReusesReferenceKv => false;

        /// <summary>Whether the family's conditioner takes <see cref="DiffusionRequest.ReuseTextEncoderKv"/> (the default: no).</summary>
        bool ReusesTextEncoderKv => false;

        DiffusionGuidance Guidance { get; }
        SamplingRecipe DefaultRecipe { get; }
        IReferencePolicy References { get; }

        IConditioner CreateConditioner(DiffusionLoad load);

        /// <summary>The denoiser: emits one step's program(s) and runs them.</summary>
        IDenoiser CreateDenoiser(DiffusionLoad load);

        /// <summary>The VAE: encode and decode programs and their tiling.</summary>
        IVaeCodec CreateVae(DiffusionLoad load);

        /// <summary>The request's noise stream at <paramref name="seed"/> (the CPU torch generator, Philox, ...).</summary>
        INoiseSource Noise(long seed);

        /// <summary>The noise stream <paramref name="request"/> draws from, made after its refusals: <see cref="Noise(long)"/>
        /// at its seed, unless the family's stream also depends on what else the request holds (Qwen-Image-2.1's edits
        /// draw on a stream keyed to their reference pictures as the caller passed them, or, for a transparent edit, as the
        /// encoders see them: without the hidden RGB of fully transparent pixels, <see cref="EditMask.ForConditioning"/>).</summary>
        INoiseSource Noise(DiffusionRequest request) => Noise(request.Seed);

        /// <summary>Where <paramref name="request"/> samples and the size it returns (text to image:
        /// <see cref="DiffusionCanvas.TextToImage"/>; an edit: the family's reference rules). A masked edit returns its
        /// source canvas (<paramref name="mask"/>, null when unmasked) and samples its selection
        /// (<see cref="EditMask.SamplingDimensions"/>).</summary>
        DiffusionCanvas ResolveCanvas(DiffusionRequest request, EditMask mask);

        /// <summary>What a masked edit samples: <paramref name="mask"/> (neither empty nor full) as the request made it, or
        /// its crop (<see cref="EditMask.CropToSelection"/>) when the family cannot edit a selection that small on the whole
        /// picture. The default samples what the request asked for.</summary>
        EditMask SampledSelection(DiffusionRequest request, EditMask mask) => mask;

        /// <summary>The packed sequence of one step: text, then references, then the target (segments, positions,
        /// row timesteps).</summary>
        DiffusionLayout Pack(ConditioningSet text, IReadOnlyList<LatentRef> references, LatentShape target, StepState step);

        /// <summary>A latent (<c>[C, F, H, W]</c>) as the denoiser's token rows.</summary>
        float[] ToRows(LatentTensor latent);

        /// <summary>Token rows back to a latent of <paramref name="shape"/>.</summary>
        LatentTensor FromRows(float[] rows, LatentShape shape);

        /// <summary>A mask's per-cell weights (<see cref="EditMask.LatentWeights"/>, row-major [H, W]) in the token rows'
        /// layout: the weights and how many contiguous row values each covers (1: one weight a value).</summary>
        (float[] Weights, int ValuesPerWeight) MaskRows(float[] cellWeights, LatentShape shape);

        /// <summary>The family's upstream resize filter: the decode to the size the request returns (a generation floor, a
        /// kept source size, a masked edit's selection), and a masked edit's source to the sampling canvas when it is
        /// encoded on its own. The default is <see cref="QwenImage.ImageIO.Resize"/>.</summary>
        RgbImage ResizeOutput(RgbImage image, int width, int height) => QwenImage.ImageIO.Resize(image, width, height);
    }

    /// <summary>
    /// A component the runtime may keep on the device between phases and requests, or release
    /// (<see cref="ResidencyPlanner"/>). Making a component maps its weights on the host; nothing reaches the device
    /// until its first use, so the runtime can make every component a request needs before it plans. Releasing drops
    /// the device copies only: the host mapping of the weights stays, so the next use re-uploads from memory, not from
    /// disk.
    /// </summary>
    public interface IResidentComponent : IDisposable
    {
        /// <summary>Device bytes the component's weights take while resident.</summary>
        long WeightBytes { get; }

        /// <summary>Device bytes the component's activations and compute buffers take for <paramref name="workload"/>.</summary>
        long WorkingBytes(DiffusionWorkload workload);

        /// <summary>The working memory of <paramref name="phase"/>, for a component that runs in more than one (the VAE
        /// encodes references and decodes the result). The default is <see cref="WorkingBytes(DiffusionWorkload)"/>.</summary>
        long WorkingBytes(DiffusionWorkload workload, DiffusionPhase phase) => WorkingBytes(workload);

        /// <summary>Drop the weights' device copies (<c>IGraphExecutor.Invalidate</c> on their leaves).</summary>
        void ReleaseDevice();

        /// <summary>Drop the activations and compute buffers (cached plans); the weights stay resident.</summary>
        void ReleaseWorkspace();

        /// <summary>The component releases its device memory (weights and workspace) after every phase it runs, whatever the
        /// residency plan would keep: a family whose components took turns on the device before it moved to the runtime
        /// (Qwen-Image-2.1's), and whose working memory is not calibrated on every device yet.</summary>
        bool ReleaseAfterPhase => false;
    }

    /// <summary>Text (and, for references, the vision tower) to hidden rows with modality tags.</summary>
    /// <summary>
    /// A denoiser whose executor may hold its blocks' projections in another form than the file's: the GGML executor's
    /// rotated INT8 rows with <c>--diffusion-products int8</c> (a byte a weight, 1.8 times a 4-bit file's rows). The runtime
    /// plans with the form's bytes; where a request's phase then does not fit the device, it asks the denoiser to hold its
    /// weights as stored instead and plans again, so the option never refuses a request the stored weights can run.
    /// </summary>
    public interface IWideFormDenoiser
    {
        /// <summary>Holds the projections as stored from now on: what is resident in the form is released, the next preload
        /// copies the stored bytes, and <see cref="IResidentComponent.WeightBytes"/> counts those. False when nothing
        /// changes (the weights are, or would be, held as stored already).</summary>
        bool HoldAsStored();
    }

    public interface IConditioner : IResidentComponent
    {
        ConditioningSet Encode(string prompt, IReadOnlyList<PresentedImage> pictures, CancellationToken cancellationToken);

        /// <summary>The encode with the request's <see cref="DiffusionRequest.ReuseTextEncoderKv"/>: a conditioner that keeps
        /// an earlier encode's keys and values may reuse them where the result is not the fresh encode's bits (and says so in
        /// <see cref="ConditioningSet.Approximate"/>). The default ignores it.</summary>
        ConditioningSet Encode(string prompt, IReadOnlyList<PresentedImage> pictures, bool reuseTextEncoderKv, CancellationToken cancellationToken) =>
            Encode(prompt, pictures, cancellationToken);
    }

    /// <summary>One step's prediction from the packed sequence.</summary>
    public interface IDenoiser : IResidentComponent
    {
        DenoiserCaps Caps { get; }

        /// <summary>The step's prediction. <see cref="DenoiseStepInputs.Latent"/> is the sampler's state, read only;
        /// the output's arrays may be the denoiser's own buffers, valid until its next step.</summary>
        StepOutput Step(DenoiseStepInputs inputs, AdapterSet adapters, CancellationToken cancellationToken);

        /// <summary>A request's denoising ended (finished, failed or cancelled): drop what the denoiser kept for that request
        /// alone (Qwen-Image-2.1's prefix keys and values), before the decode needs the room. Weights and cached plans stay.</summary>
        void FinishRequest() { }
    }

    /// <summary>The VAE: tiled encode to a posterior, tiled and blended decode, and a cheap preview.</summary>
    public interface IVaeCodec : IResidentComponent
    {
        LatentPosterior Encode(RgbImage image, CancellationToken cancellationToken);

        RgbImage Decode(LatentTensor latent, CancellationToken cancellationToken);

        /// <summary>A reduced decode whose longer side is at most about <paramref name="maxSide"/> pixels.</summary>
        RgbImage Preview(LatentTensor latent, int maxSide);

        /// <summary>
        /// The host-only work that makes ready what the next <see cref="Decode"/> would otherwise read first (the decoder's
        /// weights from disk, in the form its graph binds), or null when there is none (the default). The pipeline calls
        /// this on its own thread when the denoise begins, where the residency plan keeps the VAE beside the denoiser, and
        /// runs the returned work on a worker thread while the denoiser computes on the device; the decode that follows
        /// waits for it. So whatever needs the pipeline's thread (creating the codec's objects, a backend check) belongs in
        /// the call, and the work itself makes no device or backend call.
        /// </summary>
        Action PrepareDecode() => null;
    }

    /// <summary>
    /// How a family conditions on reference pictures: the copy each consumer sees (resize rules), the latent rows a
    /// posterior gives, and the augmentation, each drawing from the request's noise stream in the family's order
    /// (diffusers' MiniMax-H3-Image: every posterior sample, then the target noise, then every augmentation).
    /// </summary>
    public interface IReferencePolicy
    {
        /// <summary>The vision tower's copy of reference <paramref name="index"/>.</summary>
        PresentedImage ForVision(RgbImage image, int index);

        /// <summary>The VAE's copy of reference <paramref name="index"/>.</summary>
        RgbImage ForVae(RgbImage image, int index);

        /// <summary>The vision tower's copy of reference <paramref name="index"/> for a request that samples on
        /// <paramref name="canvas"/> (a family whose references follow the output's size: Qwen-Image-2.1's are conditioned at
        /// about 1 MP, or the output's area if smaller); the default is <see cref="ForVision(RgbImage, int)"/>.</summary>
        PresentedImage ForVision(RgbImage image, int index, DiffusionCanvas canvas) => ForVision(image, index);

        /// <summary>The VAE's copy of reference <paramref name="index"/> for a request that samples on <paramref name="canvas"/>;
        /// the default is <see cref="ForVae(RgbImage, int)"/>.</summary>
        RgbImage ForVae(RgbImage image, int index, DiffusionCanvas canvas) => ForVae(image, index);

        /// <summary>The vision tower's copy for <paramref name="request"/>, which may lower the family's reference floor
        /// (<see cref="DiffusionRequest.ReferenceFloor"/>, validated against <see cref="IDiffusionFamily.ReferenceFloorRange"/>);
        /// the default ignores the request.</summary>
        PresentedImage ForVision(RgbImage image, int index, DiffusionCanvas canvas, DiffusionRequest request) =>
            ForVision(image, index, canvas);

        /// <summary>The VAE's copy for <paramref name="request"/> (see <see cref="ForVision(RgbImage, int, DiffusionCanvas,
        /// DiffusionRequest)"/>); the default ignores the request.</summary>
        RgbImage ForVae(RgbImage image, int index, DiffusionCanvas canvas, DiffusionRequest request) => ForVae(image, index, canvas);

        /// <summary>The reference's token rows from its posterior, drawing the posterior sample from
        /// <paramref name="noise"/> (before the target noise).</summary>
        LatentRef FromPosterior(LatentPosterior posterior, int index, INoiseSource noise);

        /// <summary>Augment a reference's rows in place, drawing from <paramref name="noise"/> (after the target noise).</summary>
        void Augment(LatentRef reference, INoiseSource noise);

        /// <summary>A masked edit's source latent (docs/design/diffusion-runtime.md section 4.5): the posterior's mean in the
        /// space the denoiser works in, so that the kept cells end on it exactly. A family whose VAE hands back normalized
        /// moments needs nothing more (the default); one that normalizes its references' samples itself (MiniMax-H3-Image's
        /// latent statistics) normalizes the mean the same way.</summary>
        LatentTensor SourceLatent(LatentPosterior posterior) => new(posterior.Shape, posterior.Mean);
    }
}
