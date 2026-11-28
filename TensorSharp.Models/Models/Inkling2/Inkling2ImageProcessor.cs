// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Threading.Tasks;

namespace TensorSharp.Models
{
    /// <summary>
    /// Preprocessing for the Inkling 2 vision tower, as llama.cpp's <c>mtmd_image_preprocessor_inkling2v</c>
    /// (tools/mtmd/mtmd-image.cpp) does it:
    /// <list type="number">
    /// <item>the image keeps its size: Inkling 2 reads images at their native resolution. Only an image whose padded size is
    /// above <see cref="MaxTokens"/> merged blocks is scaled down, keeping its aspect, to sides that are multiples of
    /// patch * merge (llama.cpp's <c>calc_size_preserved_ratio</c>; bicubic, its default resize);</item>
    /// <item>it is padded on the right and the bottom to multiples of patch * merge (40 pixels), the padding the value -1
    /// before the normalization (the reference fuses the rescale and the normalization and pads first, so a padded pixel is
    /// (-1 / 255 - mean) / std);</item>
    /// <item>u8 / 255, then (x - mean) / std with the mmproj's image_mean / image_std (0.5 / 0.5), channel-first [3, H, W].</item>
    /// </list>
    /// Alpha is composited over white first (the repo-wide convention; stb_image, which llama.cpp uses, drops it, so the two
    /// agree on every opaque image).
    /// </summary>
    public sealed class Inkling2ImageProcessor
    {
        /// <summary>ViT patch size (clip.vision.patch_size): 20.</summary>
        public int PatchSize { get; }

        /// <summary>Merge factor (clip.vision.spatial_merge_size): 2.</summary>
        public int MergeSize { get; }

        /// <summary>Most merged tokens an image takes (llama.cpp's set_limit_image_tokens(1, 4096)).</summary>
        public int MaxTokens { get; }

        /// <summary>patch_size * merge_size: the pixel side of one output token, and the alignment of both sides.</summary>
        public int Align => PatchSize * MergeSize;

        private readonly float[] _imageMean;
        private readonly float[] _imageStd;

        public Inkling2ImageProcessor(int patchSize = 20, int mergeSize = 2, int maxTokens = 4096,
            float[] imageMean = null, float[] imageStd = null)
        {
            if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize));
            if (mergeSize <= 0) throw new ArgumentOutOfRangeException(nameof(mergeSize));
            if (maxTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maxTokens));
            PatchSize = patchSize;
            MergeSize = mergeSize;
            MaxTokens = maxTokens;
            _imageMean = imageMean is { Length: >= 3 } ? new[] { imageMean[0], imageMean[1], imageMean[2] } : new[] { 0.5f, 0.5f, 0.5f };
            _imageStd = imageStd is { Length: >= 3 } ? new[] { imageStd[0], imageStd[1], imageStd[2] } : new[] { 0.5f, 0.5f, 0.5f };
        }

        /// <summary>The size the image is read at before padding: its own, or, above <see cref="MaxTokens"/> blocks once padded,
        /// the aspect-keeping aligned size under the cap (already aligned, so it needs no padding).</summary>
        public (int Width, int Height, bool Resized) ContentSize(int width, int height)
        {
            if (width <= 0 || height <= 0) throw new ArgumentException($"an image of {width}x{height}");
            long maxPixels = (long)MaxTokens * Align * Align;
            if ((long)AlignUp(width) * AlignUp(height) <= maxPixels)
                return (width, height, false);
            // calc_size_preserved_ratio with max_pixels and no longest edge: round to the alignment first (at least one
            // block), then, still above the cap, scale by sqrt(pixels / max) and floor to the alignment.
            int w = Math.Max(Align, RoundTo(width)), h = Math.Max(Align, RoundTo(height));
            if ((long)w * h > maxPixels)
            {
                float beta = MathF.Sqrt((float)height * width / maxPixels);
                h = Math.Max(Align, FloorTo(height / beta));
                w = Math.Max(Align, FloorTo(width / beta));
            }
            return (w, h, true);
        }

        /// <summary>The padded size the tower sees: <see cref="ContentSize"/> rounded up to whole blocks.</summary>
        public (int Width, int Height) TargetSize(int width, int height)
        {
            var (w, h, _) = ContentSize(width, height);
            return (AlignUp(w), AlignUp(h));
        }

        /// <summary>Merged tokens an image of this size becomes.</summary>
        public int TokenCount(int width, int height)
        {
            var (w, h) = TargetSize(width, height);
            return w / Align * (h / Align);
        }

        public (float[] pixels, int width, int height) ProcessImage(string path) => ProcessImageBytes(File.ReadAllBytes(path));

        public (float[] pixels, int width, int height) ProcessImageBytes(byte[] fileBytes)
        {
            byte[] rgba = ImageProcessorUtils.DecodeImageToRGBA(fileBytes, out int srcW, out int srcH);
            return ProcessRgba(rgba, srcW, srcH);
        }

        /// <summary>Channel-first normalized pixels of an RGBA image, padded to whole blocks: [3, height, width].</summary>
        public (float[] pixels, int width, int height) ProcessRgba(byte[] rgba, int srcW, int srcH)
        {
            ArgumentNullException.ThrowIfNull(rgba);
            var (contentW, contentH, resized) = ContentSize(srcW, srcH);
            if (resized)
            {
                // Already aligned: the bicubic resize composites, normalizes and writes the channel-first planes itself.
                float[] scaled = ImageProcessorUtils.ResizeRgbaToChannelFirstBicubic(
                    rgba, srcW, srcH, contentW, contentH, _imageMean, _imageStd);
                return (scaled, contentW, contentH);
            }

            int width = AlignUp(srcW), height = AlignUp(srcH);
            int plane = width * height;
            var pixels = new float[3L * plane];
            byte[] over = ImageProcessorUtils.CompositeOverWhite(rgba, srcW, srcH);
            var pad = new float[3];
            for (int c = 0; c < 3; c++) pad[c] = (-1f / 255f - _imageMean[c]) / _imageStd[c];
            Parallel.For(0, height, y =>
            {
                for (int x = 0; x < width; x++)
                {
                    int i = y * width + x;
                    if (x >= srcW || y >= srcH)
                    {
                        pixels[i] = pad[0];
                        pixels[plane + i] = pad[1];
                        pixels[2 * plane + i] = pad[2];
                        continue;
                    }
                    int p = (y * srcW + x) * 4;
                    pixels[i] = (over[p] / 255f - _imageMean[0]) / _imageStd[0];
                    pixels[plane + i] = (over[p + 1] / 255f - _imageMean[1]) / _imageStd[1];
                    pixels[2 * plane + i] = (over[p + 2] / 255f - _imageMean[2]) / _imageStd[2];
                }
            });
            return (pixels, width, height);
        }

        private int AlignUp(int v) => (v + Align - 1) / Align * Align;
        private int RoundTo(float v) => (int)MathF.Round(v / Align, MidpointRounding.AwayFromZero) * Align;
        private int FloorTo(float v) => (int)MathF.Floor(v / Align) * Align;
    }
}
