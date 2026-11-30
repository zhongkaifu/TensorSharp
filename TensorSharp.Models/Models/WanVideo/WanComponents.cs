// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Wan's conditioner (the UMT5-XXL encoder) and video codec (the causal 3-D VAE) as diffusion-runtime components: the existing
// networks (the native whole-graph kernels on the GGML backends, the direct ones on cuda and cpu), made on first use, each
// releasing its device memory after every phase it runs, as the retired pipeline released the text encoder before the image
// encode, the VAE encoder before the DiT and everything at the end of a request.
using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using TensorSharp.Models.Direct;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;
using TensorSharp.Graph;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>What Wan's components share: the model's backend and device, and their device release.</summary>
    internal abstract class WanComponent : IResidentComponent
    {
        protected readonly WanVideoModel Model;
        private DirectContext _context;

        protected WanComponent(WanVideoModel model) => Model = model ?? throw new ArgumentNullException(nameof(model));

        protected bool Direct => Model.Backend is BackendType.Cuda or BackendType.Cpu;

        /// <summary>The component's own direct context on the model's device (cuda, cpu).</summary>
        protected DirectContext Context => _context ??= new DirectContext(Model.DirectAllocator);

        public abstract long WeightBytes { get; }
        public abstract long WorkingBytes(DiffusionWorkload workload);

        /// <summary>After every phase, as the retired pipeline released each network before the next ran.</summary>
        public bool ReleaseAfterPhase => true;

        /// <summary>The network whose device memory this component releases, or null before it is made.</summary>
        protected abstract IDisposable Network { get; }

        public void ReleaseWorkspace() { }

        public void ReleaseDevice()
        {
            if (Network == null) return;
            if (!Direct)
            {
                // This network's device memory and the shared scratch, while no other GGML model runs a step (D02).
                IAllocator device = Model.DirectAllocator;
                Model.RunWhileOtherGgmlModelsAreIdle(() =>
                {
                    DeviceResidency.ReleaseComputeScratch(device);
                    GgmlOwnerRelease.Release(device, Network as IGgmlHostMemoryOwner);
                });
            }
            else if (_context != null)
            {
                // The network's resident weights (unshared ones) and the pool's cached transients.
                _context.ReleaseDeviceResidency();
                DeviceResidency.Synchronize(_context.Allocator);
                DeviceResidency.TrimPool(_context.Allocator);
            }
        }

        protected static long FileBytes(string path)
        {
            try { return string.IsNullOrEmpty(path) ? 0 : new FileInfo(path).Length; }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { return 0; }
        }

        public virtual void Dispose()
        {
            Network?.Dispose();
            _context?.Dispose();
            _context = null;
        }
    }

    /// <summary>The UMT5-XXL text encoder: a prompt to Wan's conditioning, 512 rows of 4096 (zero past the prompt's tokens).</summary>
    internal sealed class WanConditioner : WanComponent, IConditioner
    {
        private IWanTextEncoder _encoder;

        public WanConditioner(WanVideoModel model) : base(model) { }

        private IWanTextEncoder Encoder => _encoder ??= Direct
            ? new WanDirectT5(Context, Model.TePath)
            : new WanTextEncoder(Model.TePath);

        protected override IDisposable Network => _encoder;

        public override long WeightBytes => FileBytes(Model.TePath);

        /// <summary>The encoder's 24 layers over 512 tokens: a few hundred MB of activations.</summary>
        public override long WorkingBytes(DiffusionWorkload workload) => 256L << 20;

        /// <summary>The prompt's conditioning [512, 4096].</summary>
        public float[] EncodePrompt(string prompt, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return Encoder.Encode(prompt ?? string.Empty);
        }

        public ConditioningSet Encode(string prompt, IReadOnlyList<PresentedImage> pictures, CancellationToken cancellationToken) =>
            new(EncodePrompt(prompt, cancellationToken), WanLayout.TextLen, WanLayout.TextDim);

        public override void Dispose()
        {
            base.Dispose();
            _encoder = null;
        }
    }

    /// <summary>The causal 3-D video VAE (Wan 2.1's, or Wan 2.2's for TI2V-5B): the conditioning image's encode and the clip's
    /// banded decode.</summary>
    internal sealed class WanVideoCodec : WanComponent
    {
        private WanVaeBase _vae;

        public WanVideoCodec(WanVideoModel model) : base(model) { }

        internal WanVaeBase Vae => _vae ??= Direct
            ? new WanDirectVae(Context, Model.VaePath)
            : new WanVae(Model.VaePath);

        protected override IDisposable Network => _vae;

        public override long WeightBytes => FileBytes(Model.VaePath);

        /// <summary>A lower bound: the decoded frames on the host plus a band's activations.</summary>
        public override long WorkingBytes(DiffusionWorkload workload) => 512L << 20;

        /// <summary>The conditioning image's latent: pixels [3, t, H, W] in [-1, 1] to the posterior mean [C, lt, lh, lw].</summary>
        public float[] Encode(float[] pixels, int frames, int height, int width) => Vae.Encode(pixels, frames, height, width);

        /// <summary>The clip's frames from the de-patchified latent [C, lt, lh, lw]; <paramref name="onBand"/> hears each band.</summary>
        public RgbImage[] Decode(float[] latent, int lt, int lh, int lw, Action<int, int> onBand) => Vae.Decode(latent, lt, lh, lw, onBand);

        public override void Dispose()
        {
            base.Dispose();
            _vae = null;
        }
    }
}
