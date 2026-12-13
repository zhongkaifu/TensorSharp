// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Qwen3-VL vision tower, used by MiniMax-H3's reference conditioning.
//
// It produces FOUR outputs of width 5120. Output[0] replaces the <|image_pad|>
// embeddings in the language model's input; outputs[1..3] — the "DeepStack" taps
// after vision blocks 8/16/24 — are added residually to the language model's
// hidden states after decoder layers 0, 1 and 2.
//
// The tower is the Qwen-VL family's graph program (QwenVLVisionTower), loaded from
// H3's text-encoder GGUF under its Hugging Face names; this class keeps H3's sizing
// rules and the rows its text encoder reads.
using System;
using TensorSharp.GGML;
using TensorSharp.Models.QwenImage;
using TensorSharp.Runtime;

namespace TensorSharp.Models.MiniMaxH3
{
    /// <summary>Vision-tower outputs for one image: the merged embedding plus the
    /// DeepStack taps, each [tokens][5120].</summary>
    public sealed class MiniMaxH3VisionOutput
    {
        /// <summary>Merged patch embeddings; these replace the image placeholder tokens.</summary>
        public float[] Merged { get; init; }
        /// <summary>DeepStack taps, injected after language layers 0, 1 and 2.</summary>
        public float[][] DeepStack { get; init; }
        /// <summary>Number of merged tokens (one per 2x2 patch block).</summary>
        public int TokenCount { get; init; }
        /// <summary>Pre-merge patch grid, needed for the language model's M-RoPE.</summary>
        public int GridHeight { get; init; }
        public int GridWidth { get; init; }
    }

    /// <summary>One reference image placed in a prompt: where its placeholder tokens
    /// start, and what the vision tower produced for it.</summary>
    public sealed class MiniMaxH3PromptImage
    {
        /// <summary>Index of the first placeholder token this image replaces.</summary>
        public int TokenIndex { get; init; }
        public MiniMaxH3VisionOutput Vision { get; init; }
    }

    /// <summary>
    /// The Qwen3-VL vision tower of MiniMax-H3's text encoder: <see cref="QwenVLVisionTower"/> loaded from the encoder's GGUF
    /// (<see cref="QwenVLVisionTower.FromMiniMaxH3(GgufFile, IAllocator, BackendType)"/>), on the backend's graph executor
    /// (GGML's on the GGML backends, the tensor executors on direct CUDA, MLX and the managed CPU backend).
    /// </summary>
    public sealed class MiniMaxH3VisionEncoder : IDisposable
    {
        public const int PatchSize = 16;
        public const int TemporalPatch = 2;
        public const int SpatialMerge = 2;
        /// <summary>Patch size x spatial merge: every image dimension is a multiple of this.</summary>
        public const int Factor = PatchSize * SpatialMerge;
        /// <summary>Smallest and largest pixel count the reference allows.</summary>
        public const long MinPixels = 56L * 56;
        public const long MaxPixels = 3584L * 3584;

        private readonly QwenVLVisionTower _tower;
        // The GGML backends' callers pass no allocator (the per-op tower ran on the process's backend): the tower's own.
        private readonly GgmlContext _ownedContext;
        private bool _disposed;

        public int Dim => _tower.EmbeddingLength;
        public int Heads => _tower.HeadCount;
        public int HeadDim => _tower.HeadDim;
        public int OutDim => _tower.ProjectionDim;
        public int NumBlocks => _tower.BlockCount;
        public int PatchDim => 3 * TemporalPatch * PatchSize * PatchSize;

        /// <summary>The graph tower (tests, benches).</summary>
        internal QwenVLVisionTower Tower => _tower;

        public MiniMaxH3VisionEncoder(GgufFile gguf) : this(gguf, BackendType.GgmlCuda, null) { }

        /// <param name="allocator">The device's allocator; null on a GGML backend, where the tower makes its own.</param>
        public MiniMaxH3VisionEncoder(GgufFile gguf, BackendType backend, IAllocator allocator)
        {
            ArgumentNullException.ThrowIfNull(gguf);
            if (!gguf.Tensors.ContainsKey("visual.patch_embed.proj.weight"))
                throw new InvalidOperationException(
                    "this text-encoder checkpoint has no vision tower, so reference " +
                    "conditioning is unavailable.");
            if (allocator == null)
            {
                GgmlBackendType ggml = backend switch
                {
                    BackendType.GgmlCuda => GgmlBackendType.Cuda,
                    BackendType.GgmlMetal => GgmlBackendType.Metal,
                    BackendType.GgmlVulkan => GgmlBackendType.Vulkan,
                    BackendType.GgmlCpu => GgmlBackendType.Cpu,
                    _ => throw new ArgumentException($"MiniMax-H3 vision on {backend} needs the device's allocator.", nameof(allocator)),
                };
                _ownedContext = new GgmlContext(new[] { 0 }, ggml);
                allocator = new GgmlAllocator(_ownedContext, 0);
            }
            try
            {
                _tower = QwenVLVisionTower.FromMiniMaxH3(gguf, allocator, backend);
                if (_tower.DeepStackCount != 3 || _tower.PatchSize != PatchSize || _tower.SpatialMergeSize != SpatialMerge
                    || _tower.TemporalPatchSize != TemporalPatch)
                    throw new NotSupportedException($"MiniMax-H3 vision: {_tower.DeepStackCount} DeepStack mergers, patch " +
                        $"{_tower.PatchSize}, merge {_tower.SpatialMergeSize}, temporal {_tower.TemporalPatchSize}");
            }
            catch
            {
                _tower?.Dispose();
                ReleaseOwnedContext();
                throw;
            }
        }

        // ---- preprocessing --------------------------------------------------

        /// <summary>Resize an image to the grid the tower expects: every side a
        /// multiple of 32 (patch 16 x merge 2), with the pixel count clamped into the
        /// reference's allowed band while keeping the aspect ratio.</summary>
        public static RgbImage FitForVision(RgbImage image)
        {
            int w = Snap(image.Width), h = Snap(image.Height);
            long pixels = (long)w * h;
            if (pixels > MaxPixels || pixels < MinPixels)
            {
                double scale = Math.Sqrt((pixels > MaxPixels ? MaxPixels : MinPixels) / (double)pixels);
                w = Snap((int)Math.Round(image.Width * scale));
                h = Snap((int)Math.Round(image.Height * scale));
            }
            return w == image.Width && h == image.Height ? image : QwenImage.ImageIO.Resize(image, w, h);
        }

        private static int Snap(int v)
        {
            int r = (int)Math.Round(v / (double)Factor) * Factor;
            return Math.Max(Factor, r);
        }

        /// <summary>An image's pixels as the tower reads them: channel-first, each value clamped to [0, 1] and mapped to
        /// [-1, 1] (Qwen3-VL's mean and std of 0.5; not CLIP's statistics).</summary>
        public static float[] TowerPixels(RgbImage image)
        {
            int plane = image.Width * image.Height;
            float[] hwc = image.Pixels;
            var chw = new float[3L * plane];
            for (int i = 0; i < plane; i++)
                for (int c = 0; c < 3; c++)
                    chw[(long)c * plane + i] = Math.Clamp(hwc[(long)i * 3 + c], 0f, 1f) * 2f - 1f;
            return chw;
        }

        // ---- encoding -------------------------------------------------------

        /// <summary>Run the tower on one still image.</summary>
        public MiniMaxH3VisionOutput Encode(RgbImage image) => Encode(image, null);

        /// <summary>Run the tower on a video block: two consecutive frames sharing one
        /// set of patches. <paramref name="second"/> null falls back to a still image.</summary>
        public MiniMaxH3VisionOutput Encode(RgbImage first, RgbImage second)
        {
            ArgumentNullException.ThrowIfNull(first);
            ObjectDisposedException.ThrowIf(_disposed, this);
            RgbImage fitted = FitForVision(first);
            RgbImage fittedSecond = second == null
                ? null
                : second.Width == fitted.Width && second.Height == fitted.Height
                    ? second
                    : QwenImage.ImageIO.Resize(second, fitted.Width, fitted.Height);
            int h = fitted.Height, w = fitted.Width;
            Tensor[] rows = _tower.EncodeWithDeepStack(TowerPixels(fitted), fittedSecond == null ? null : TowerPixels(fittedSecond), h, w);
            try
            {
                int tokens = (h / Factor) * (w / Factor);
                long span = (long)tokens * OutDim;
                float[] Read(Tensor t)
                {
                    if (t.ElementCount() != span)
                        throw new InvalidOperationException($"MiniMax-H3 vision: {t.ElementCount()} values, not {tokens} x {OutDim}");
                    return t.GetElementsAsFloat(checked((int)span));
                }
                var deep = new float[rows.Length - 1][];
                for (int i = 0; i < deep.Length; i++) deep[i] = Read(rows[1 + i]);
                return new MiniMaxH3VisionOutput
                {
                    Merged = Read(rows[0]),
                    DeepStack = deep,
                    TokenCount = tokens,
                    GridHeight = h / PatchSize,
                    GridWidth = w / PatchSize,
                };
            }
            finally
            {
                foreach (Tensor t in rows) t.Dispose();
            }
        }

        /// <summary>Bytes the tower's weights take on the device once an encode has bound them.</summary>
        public long DeviceWeightBytes => _tower.Weights.BoundBytes;

        /// <summary>Hand the tower's device copies back (a diffusion pipeline's phase residency); the weights' host bytes stay,
        /// so the next encode binds them again.</summary>
        public void ReleaseDeviceResidency()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _tower.ReleaseDeviceCopies();
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _tower.Dispose();
            ReleaseOwnedContext();
        }

        private void ReleaseOwnedContext()
        {
            if (_ownedContext == null) return;
            // As EmbeddingGemma 2's encoder releases its own context: the pool's host ranges leave the backends' caches first.
            if (ModelBase.LiveGgmlModels > 0)
                ModelBase.RunWhileGgmlModelsAreIdle(null,
                    () => GgmlBasicOps.ReleaseHostRanges(_ownedContext.PoolRanges(), Array.Empty<IntPtr>()));
            else
                GgmlBasicOps.ReleaseHostRanges(_ownedContext.PoolRanges(), Array.Empty<IntPtr>());
            _ownedContext.ReleasePoolForDisposal();
        }
    }
}
