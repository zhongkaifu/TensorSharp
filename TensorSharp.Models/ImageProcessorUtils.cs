// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.IO;
using System.Threading.Tasks;
using StbImageSharp;
using TensorSharp.Models.Media;

namespace TensorSharp.Models
{
    internal static class ImageProcessorUtils
    {
        /// <summary>
        /// Decode an image file to RGBA8 for the chat vision processors.
        ///
        /// <para>PNG and JPEG are decoded here, in managed code, exactly as they always were —
        /// in particular WITHOUT applying EXIF orientation, since every vision-model reference
        /// (llama.cpp's stb_image path) ignores it too. Everything else (HEIC/HEIF from an
        /// iPhone, GIF, WebP, BMP, ...) is the platform image provider's business:
        /// Magick.NET on desktop, ImageIO on iOS, via <see cref="MediaCodecs.Image"/>.</para>
        /// </summary>
        internal static byte[] DecodeImageToRGBA(byte[] fileBytes, out int width, out int height)
        {
            if (ImageFormatSniffer.IsPng(fileBytes))
                return PngCodec.Decode(fileBytes, out width, out height);

            if (IsJpeg(fileBytes))
                return DecodeJPEG(fileBytes, out width, out height);

            return MediaCodecs.Image.DecodeRgba(fileBytes, out width, out height);
        }

        internal static (int width, int height) ReadImageDimensions(string imagePath)
        {
            byte[] fileBytes = File.ReadAllBytes(imagePath);

            if (ImageFormatSniffer.IsPng(fileBytes))
                return PngCodec.ReadDimensions(fileBytes);

            if (IsJpeg(fileBytes))
            {
                DecodeJPEG(fileBytes, out int width, out int height);
                return (width, height);
            }

            return MediaCodecs.Image.ReadDimensions(fileBytes);
        }

        private static bool IsJpeg(byte[] fileBytes) =>
            fileBytes.Length >= 2 &&
            fileBytes[0] == 0xFF &&
            fileBytes[1] == 0xD8;

        private static byte[] DecodeJPEG(byte[] data, out int width, out int height)
        {
            try
            {
                ImageResult decoded = ImageResult.FromMemory(data, ColorComponents.RedGreenBlueAlpha);
                width = decoded.Width;
                height = decoded.Height;
                return decoded.Data;
            }
            catch (Exception ex)
            {
                throw new InvalidDataException("Failed to decode JPEG image.", ex);
            }
        }

        internal static byte[] CompositeOverWhite(byte[] rgba, int width, int height)
        {
            byte[] result = new byte[width * height * 4];
            Parallel.For(0, height, y =>
            {
                int srcRow = y * width * 4;
                for (int x = 0; x < width; x++)
                {
                    int pixBase = srcRow + x * 4;
                    int a = rgba[pixBase + 3];
                    if (a == 255)
                    {
                        result[pixBase] = rgba[pixBase];
                        result[pixBase + 1] = rgba[pixBase + 1];
                        result[pixBase + 2] = rgba[pixBase + 2];
                    }
                    else
                    {
                        float alpha = a / 255f;
                        result[pixBase] = (byte)(rgba[pixBase] * alpha + 255 * (1 - alpha));
                        result[pixBase + 1] = (byte)(rgba[pixBase + 1] * alpha + 255 * (1 - alpha));
                        result[pixBase + 2] = (byte)(rgba[pixBase + 2] * alpha + 255 * (1 - alpha));
                    }

                    result[pixBase + 3] = 255;
                }
            });
            return result;
        }

        internal static byte[] BilinearResize(byte[] rgba, int srcW, int srcH, int dstW, int dstH)
        {
            byte[] result = new byte[dstW * dstH * 4];
            double xRatio = (double)srcW / dstW;
            double yRatio = (double)srcH / dstH;

            Parallel.For(0, dstH, dy =>
            {
                double srcY = (dy + 0.5) * yRatio - 0.5;
                int y0 = Math.Max(0, (int)srcY);
                int y1 = Math.Min(srcH - 1, y0 + 1);
                double fy = srcY - y0;

                for (int dx = 0; dx < dstW; dx++)
                {
                    double srcX = (dx + 0.5) * xRatio - 0.5;
                    int x0 = Math.Max(0, (int)srcX);
                    int x1 = Math.Min(srcW - 1, x0 + 1);
                    double fx = srcX - x0;

                    for (int c = 0; c < 3; c++)
                    {
                        double v00 = rgba[(y0 * srcW + x0) * 4 + c];
                        double v01 = rgba[(y0 * srcW + x1) * 4 + c];
                        double v10 = rgba[(y1 * srcW + x0) * 4 + c];
                        double v11 = rgba[(y1 * srcW + x1) * 4 + c];

                        double v = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) +
                                   v10 * (1 - fx) * fy + v11 * fx * fy;
                        result[(dy * dstW + dx) * 4 + c] = (byte)Math.Clamp(v + 0.5, 0, 255);
                    }
                    result[(dy * dstW + dx) * 4 + 3] = 255;
                }
            });

            return result;
        }

        internal static float[] ResizeRgbaToChannelFirstNormalized(byte[] rgba, int srcW, int srcH, int dstW, int dstH)
        {
            int pixels = dstW * dstH;
            float[] result = new float[3 * pixels];
            double xRatio = (double)srcW / dstW;
            double yRatio = (double)srcH / dstH;

            // Screenshots usually arrive at a size that is already a multiple of the patch
            // factor. Every bilinear weight is then 0 or 1 (fx = fy = 0), so the sample is
            // the source pixel itself: composite and normalize it directly.
            if (srcW == dstW && srcH == dstH)
            {
                Parallel.For(0, dstH, dy => NormalizeIdentityRow(rgba, result, dstW, pixels, dy));
                return result;
            }

            Parallel.For(0, dstH, dy => ResizeBilinearRow(rgba, result, srcW, srcH, dstW, pixels, xRatio, yRatio, dy));
            return result;
        }

        // The row bodies run once per image row on every image turn. Optimized up front:
        // as lambdas they stayed tier-0 code for a server's first images (~100 ms per
        // 1344x768 screenshot instead of a few).
        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
        private static void NormalizeIdentityRow(byte[] rgba, float[] result, int dstW, int pixels, int dy)
        {
            int row = dy * dstW;
            for (int dx = 0; dx < dstW; dx++)
            {
                int pixelBase = (row + dx) * 4;
                int dstIdx = row + dx;
                result[dstIdx] = Math.Clamp(CompositeChannelToNormalized(rgba, pixelBase, 0), -1f, 1f);
                result[pixels + dstIdx] = Math.Clamp(CompositeChannelToNormalized(rgba, pixelBase, 1), -1f, 1f);
                result[2 * pixels + dstIdx] = Math.Clamp(CompositeChannelToNormalized(rgba, pixelBase, 2), -1f, 1f);
            }
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveOptimization)]
        private static void ResizeBilinearRow(byte[] rgba, float[] result, int srcW, int srcH, int dstW, int pixels,
            double xRatio, double yRatio, int dy)
        {
            double srcY = (dy + 0.5) * yRatio - 0.5;
            int y0 = Math.Max(0, (int)srcY);
            int y1 = Math.Min(srcH - 1, y0 + 1);
            double fy = srcY - y0;

            for (int dx = 0; dx < dstW; dx++)
            {
                double srcX = (dx + 0.5) * xRatio - 0.5;
                int x0 = Math.Max(0, (int)srcX);
                int x1 = Math.Min(srcW - 1, x0 + 1);
                double fx = srcX - x0;

                int dstIdx = dy * dstW + dx;
                result[dstIdx] = BilinearSampleNormalized(rgba, srcW, x0, y0, x1, y1, fx, fy, 0);
                result[pixels + dstIdx] = BilinearSampleNormalized(rgba, srcW, x0, y0, x1, y1, fx, fy, 1);
                result[2 * pixels + dstIdx] = BilinearSampleNormalized(rgba, srcW, x0, y0, x1, y1, fx, fy, 2);
            }
        }

        private static float BilinearSampleNormalized(byte[] rgba, int srcW, int x0, int y0, int x1, int y1,
            double fx, double fy, int channel)
        {
            float v00 = CompositeChannelToNormalized(rgba, (y0 * srcW + x0) * 4, channel);
            float v01 = CompositeChannelToNormalized(rgba, (y0 * srcW + x1) * 4, channel);
            float v10 = CompositeChannelToNormalized(rgba, (y1 * srcW + x0) * 4, channel);
            float v11 = CompositeChannelToNormalized(rgba, (y1 * srcW + x1) * 4, channel);

            double v = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) +
                       v10 * (1 - fx) * fy + v11 * fx * fy;
            return Math.Clamp((float)v, -1f, 1f);
        }

        private static float CompositeChannelToNormalized(byte[] rgba, int pixelBase, int channel)
        {
            float alpha = rgba[pixelBase + 3] / 255f;
            float composited = rgba[pixelBase + channel] * alpha + 255f * (1f - alpha);
            return composited / 255f * 2f - 1f;
        }

        /// <summary>
        /// Resize (bilinear, composite over white) and normalize to channel-first
        /// [C, H, W] using explicit per-channel mean/std: (pixel/255 - mean) / std.
        /// Used by models whose mmproj declares its own image_mean / image_std
        /// (e.g. the Gemma 4 unified vision embedder with mean=0, std=1 -> [0,1]).
        /// </summary>
        internal static float[] ResizeRgbaToChannelFirstNormalized(
            byte[] rgba, int srcW, int srcH, int dstW, int dstH, float[] mean, float[] std)
        {
            int pixels = dstW * dstH;
            float[] result = new float[3 * pixels];
            double xRatio = (double)srcW / dstW;
            double yRatio = (double)srcH / dstH;

            Parallel.For(0, dstH, dy =>
            {
                double srcY = (dy + 0.5) * yRatio - 0.5;
                int y0 = Math.Max(0, (int)srcY);
                int y1 = Math.Min(srcH - 1, y0 + 1);
                double fy = srcY - y0;

                for (int dx = 0; dx < dstW; dx++)
                {
                    double srcX = (dx + 0.5) * xRatio - 0.5;
                    int x0 = Math.Max(0, (int)srcX);
                    int x1 = Math.Min(srcW - 1, x0 + 1);
                    double fx = srcX - x0;

                    int dstIdx = dy * dstW + dx;
                    for (int c = 0; c < 3; c++)
                    {
                        float v00 = CompositeChannel01(rgba, (y0 * srcW + x0) * 4, c);
                        float v01 = CompositeChannel01(rgba, (y0 * srcW + x1) * 4, c);
                        float v10 = CompositeChannel01(rgba, (y1 * srcW + x0) * 4, c);
                        float v11 = CompositeChannel01(rgba, (y1 * srcW + x1) * 4, c);

                        double v = v00 * (1 - fx) * (1 - fy) + v01 * fx * (1 - fy) +
                                   v10 * (1 - fx) * fy + v11 * fx * fy;
                        result[c * pixels + dstIdx] = (float)((v - mean[c]) / std[c]);
                    }
                }
            });

            return result;
        }

        // Composite an RGBA channel over a white background and rescale to [0, 1].
        private static float CompositeChannel01(byte[] rgba, int pixelBase, int channel)
        {
            float alpha = rgba[pixelBase + 3] / 255f;
            float composited = rgba[pixelBase + channel] * alpha + 255f * (1f - alpha);
            return composited / 255f;
        }

        // ---- bicubic resampling ------------------------------------------------------------
        //
        // The Gemma-4 family's processor declares resample=3 (BICUBIC), and its reference
        // implementation resizes with an ANTIALIASED bicubic: when downscaling, the filter's
        // support widens by 1/scale so every source pixel contributes. Point-sampled bicubic
        // (the naive "read 4x4 neighbours" form) is NOT the same operation and aliases badly on
        // a large downscale, which is the usual case for a photo going to a ~960x624 canvas.
        //
        // This is the PIL/torchvision resampling formulation: a separable two-pass filter with a
        // per-output-pixel footprint and normalized weights, Catmull-Rom-style cubic with a=-0.5.

        private const double BicubicSupport = 2.0;

        private static double CubicFilter(double x)
        {
            // PIL's bicubic kernel (a = -0.5).
            const double a = -0.5;
            x = Math.Abs(x);
            if (x < 1.0)
                return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            if (x < 2.0)
                return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
            return 0.0;
        }

        /// <summary>
        /// Precompute, for one axis, each output pixel's source window and normalized weights.
        /// </summary>
        private static void BuildCubicWeights(int srcSize, int dstSize,
            out int[] bounds, out double[] weights, out int windowSize)
        {
            double scale = (double)srcSize / dstSize;
            double filterScale = Math.Max(1.0, scale);
            double support = BicubicSupport * filterScale;
            windowSize = (int)Math.Ceiling(support) * 2 + 1;

            bounds = new int[dstSize * 2];
            weights = new double[(long)dstSize * windowSize <= int.MaxValue ? dstSize * windowSize : 0];
            if (weights.Length == 0)
                throw new InvalidOperationException($"resize window too large for {srcSize}->{dstSize}.");

            for (int i = 0; i < dstSize; i++)
            {
                double center = (i + 0.5) * scale;
                int xmin = (int)Math.Max(0, Math.Floor(center - support + 0.5));
                int xmax = (int)Math.Min(srcSize, Math.Ceiling(center + support + 0.5));
                int count = xmax - xmin;

                double sum = 0;
                int wBase = i * windowSize;
                for (int k = 0; k < count; k++)
                {
                    double w = CubicFilter((xmin + k + 0.5 - center) / filterScale);
                    weights[wBase + k] = w;
                    sum += w;
                }
                if (sum != 0)
                    for (int k = 0; k < count; k++)
                        weights[wBase + k] /= sum;

                bounds[i * 2] = xmin;
                bounds[i * 2 + 1] = count;
            }
        }

        /// <summary>
        /// Antialiased bicubic resize of an RGBA buffer, compositing over white, into channel-first
        /// [C, H, W] normalized as <c>(pixel/255 - mean) / std</c>.
        ///
        /// The image is stretched to fill exactly <paramref name="dstW"/> x <paramref name="dstH"/>.
        /// It is deliberately NOT letterboxed: the Gemma-4 reference processor derives the target
        /// canvas by flooring each side independently to a multiple of patch*pooling, which already
        /// approximately preserves the aspect ratio, and then resizes into it. Padding to preserve
        /// the ratio exactly would inject black bars that become real, unmasked, pooled patches and
        /// shift every patch's learned position embedding.
        /// </summary>
        internal static float[] ResizeRgbaToChannelFirstBicubic(
            byte[] rgba, int srcW, int srcH, int dstW, int dstH, float[] mean, float[] std)
        {
            BuildCubicWeights(srcW, dstW, out int[] xBounds, out double[] xWeights, out int xWindow);
            BuildCubicWeights(srcH, dstH, out int[] yBounds, out double[] yWeights, out int yWindow);

            // Pass 1: horizontal, into a [3][srcH][dstW] intermediate held at full precision.
            var horizontal = new float[3 * srcH * dstW];
            Parallel.For(0, srcH, sy =>
            {
                long rowBase = (long)sy * srcW;
                for (int dx = 0; dx < dstW; dx++)
                {
                    int xmin = xBounds[dx * 2], count = xBounds[dx * 2 + 1];
                    int wBase = dx * xWindow;
                    double r = 0, g = 0, b = 0;
                    for (int k = 0; k < count; k++)
                    {
                        double w = xWeights[wBase + k];
                        int pixelBase = (int)((rowBase + xmin + k) * 4);
                        r += w * CompositeChannel01(rgba, pixelBase, 0);
                        g += w * CompositeChannel01(rgba, pixelBase, 1);
                        b += w * CompositeChannel01(rgba, pixelBase, 2);
                    }
                    int idx = sy * dstW + dx;
                    horizontal[idx] = (float)r;
                    horizontal[srcH * dstW + idx] = (float)g;
                    horizontal[2 * srcH * dstW + idx] = (float)b;
                }
            });

            // Pass 2: vertical, straight into the channel-first output.
            int outPixels = dstW * dstH;
            var result = new float[3 * outPixels];
            Parallel.For(0, dstH, dy =>
            {
                int ymin = yBounds[dy * 2], count = yBounds[dy * 2 + 1];
                int wBase = dy * yWindow;
                for (int dx = 0; dx < dstW; dx++)
                {
                    for (int c = 0; c < 3; c++)
                    {
                        int plane = c * srcH * dstW;
                        double acc = 0;
                        for (int k = 0; k < count; k++)
                            acc += yWeights[wBase + k] * horizontal[plane + (ymin + k) * dstW + dx];
                        result[c * outPixels + dy * dstW + dx] = (float)((acc - mean[c]) / std[c]);
                    }
                }
            });

            return result;
        }

        /// <summary>RGBA8 to planar RGB, compositing transparent pixels over white.</summary>
        internal static byte[] RgbaToPlanarRgb(byte[] rgba, int width, int height)
        {
            long plane = (long)width * height;
            var planar = new byte[3 * plane];
            Parallel.For(0, height, y =>
            {
                for (int x = 0; x < width; x++)
                {
                    long i = (long)y * width + x;
                    int a = rgba[i * 4 + 3];
                    for (int c = 0; c < 3; c++)
                    {
                        int v = rgba[i * 4 + c];
                        if (a != 255)
                            v = (v * a + 255 * (255 - a) + 127) / 255;
                        planar[c * plane + i] = (byte)v;
                    }
                }
            });
            return planar;
        }

        // ---- torchvision / ATen uint8 antialiased bicubic ---------------------------------

        /// <summary>One axis of ATen's <c>_compute_index_ranges_int16_weights</c>: per
        /// output pixel the first source index, the tap count and int16 weights at
        /// <paramref name="precision"/> fractional bits.</summary>
        internal static void ComputeInt16Weights(int inSize, int outSize,
            out int[] starts, out int[] counts, out short[] weights, out int window, out int precision)
        {
            double scale = (double)inSize / outSize;
            double support = scale >= 1.0 ? 2.0 * scale : 2.0;
            window = (int)Math.Ceiling(support) * 2 + 1;
            double invScale = scale >= 1.0 ? 1.0 / scale : 1.0;

            starts = new int[outSize];
            counts = new int[outSize];
            var wd = new double[(long)outSize * window];
            double wtMax = 0;
            for (int i = 0; i < outSize; i++)
            {
                double center = scale * (i + 0.5);
                long xmin = Math.Max((long)(center - support + 0.5), 0L);
                long xsize = Math.Min((long)(center + support + 0.5), inSize) - xmin;
                xsize = Math.Clamp(xsize, 0, window);
                double total = 0;
                long b = (long)i * window;
                for (int j = 0; j < xsize; j++)
                {
                    double w = BicubicFilter((j + xmin - center + 0.5) * invScale);
                    wd[b + j] = w;
                    total += w;
                }
                if (total != 0)
                    for (int j = 0; j < xsize; j++)
                    {
                        wd[b + j] /= total;
                        wtMax = Math.Max(wtMax, wd[b + j]);
                    }
                starts[i] = (int)xmin;
                counts[i] = (int)xsize;
            }

            // Largest precision whose rounded peak weight still fits int16.
            for (precision = 0; precision < 22; precision++)
            {
                int next = (int)(0.5 + wtMax * (1 << (precision + 1)));
                if (next >= (1 << 15))
                    break;
            }

            weights = new short[wd.Length];
            double one = 1 << precision;
            for (long k = 0; k < wd.Length; k++)
            {
                double v = wd[k] * one;
                weights[k] = (short)(v < 0 ? (int)(-0.5 + v) : (int)(0.5 + v));
            }
        }

        private static double BicubicFilter(double x)
        {
            // ATen HelperInterpCubic::aa_filter, a = -0.5 (Pillow's constant).
            const double a = -0.5;
            x = Math.Abs(x);
            if (x < 1.0)
                return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            if (x < 2.0)
                return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
            return 0.0;
        }

        /// <summary>Antialiased bicubic resize of planar uint8 RGB with torchvision's
        /// CPU uint8 semantics (an axis whose size is unchanged is skipped).</summary>
        internal static byte[] ResizeBicubicAntialiasU8(byte[] planar, int srcW, int srcH, int dstW, int dstH)
        {
            if (srcW == dstW && srcH == dstH)
                return planar;

            byte[] current = planar;
            int curW = srcW;
            if (dstW != srcW)
            {
                ComputeInt16Weights(srcW, dstW, out int[] xs, out int[] xc, out short[] xw, out int xWin, out int xp);
                var horiz = new byte[3L * srcH * dstW];
                int initial = 1 << (xp - 1);
                Parallel.For(0, 3 * srcH, row =>
                {
                    long srcRow = (long)row * srcW;
                    long dstRow = (long)row * dstW;
                    for (int x = 0; x < dstW; x++)
                    {
                        int acc = initial;
                        long wb = (long)x * xWin;
                        int s = xs[x];
                        for (int k = 0; k < xc[x]; k++)
                            acc += current[srcRow + s + k] * xw[wb + k];
                        horiz[dstRow + x] = ClampByte(acc >> xp);
                    }
                });
                current = horiz;
                curW = dstW;
            }

            if (dstH != srcH)
            {
                ComputeInt16Weights(srcH, dstH, out int[] ys, out int[] yc, out short[] yw, out int yWin, out int yp);
                var vert = new byte[3L * dstH * curW];
                int initial = 1 << (yp - 1);
                byte[] input = current;
                Parallel.For(0, 3 * dstH, row =>
                {
                    int c = row / dstH, y = row - c * dstH;
                    long planeBase = (long)c * srcH * curW;
                    long dstRow = (long)row * curW;
                    long wb = (long)y * yWin;
                    int s = ys[y], n = yc[y];
                    for (int x = 0; x < curW; x++)
                    {
                        int acc = initial;
                        for (int k = 0; k < n; k++)
                            acc += input[planeBase + (long)(s + k) * curW + x] * yw[wb + k];
                        vert[dstRow + x] = ClampByte(acc >> yp);
                    }
                });
                current = vert;
            }
            return current;
        }

        private static byte ClampByte(int v) => (byte)(v < 0 ? 0 : v > 255 ? 255 : v);
    }
}
