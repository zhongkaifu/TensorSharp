// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

namespace TensorSharp.Models
{
    /// <summary>
    /// The preprocessing of <see cref="PixtralVisionTower"/>, as mistral_common's <c>ImageEncoder</c> does it (llama.cpp's
    /// <c>mtmd_image_preprocessor_longest_edge</c> with <c>bicubic_opencv</c>):
    /// <list type="number">
    /// <item>an image whose longer side is above <see cref="LongestEdge"/> gets the size that brings it there, each side rounded half to
    /// even; then each side is raised to the next multiple of <see cref="Unit"/> (a merged token's pixels), so the aspect ratio changes by
    /// less than a token. A small image is not enlarged beyond that;</item>
    /// <item>transparent pixels over white;</item>
    /// <item>one resize to that size: OpenCV's INTER_CUBIC on float pixels (a = -0.75, four taps a side whatever the scale, so without
    /// antialiasing; edges repeated). Its overshoots past 0 and 255 are kept;</item>
    /// <item>(v / 255 - mean) / std, channel first.</item>
    /// </list>
    /// llama.cpp caps an image at 2,116 tokens unless <c>--image-max-tokens</c> says otherwise; the model's own limit, one that a square image
    /// of <see cref="LongestEdge"/> meets (3,025 tokens at 1540), is the only one here.
    /// </summary>
    public sealed class PixtralImageProcessor
    {
        private readonly float[] _mean, _std;

        /// <param name="longestEdge">The longest side an image keeps (<c>clip.vision.preproc_image_size</c>).</param>
        public PixtralImageProcessor(int patchSize, int mergeSize, int longestEdge, float[] mean, float[] std)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(patchSize, 1);
            ArgumentOutOfRangeException.ThrowIfLessThan(mergeSize, 1);
            ArgumentOutOfRangeException.ThrowIfLessThan(longestEdge, 1);
            if (mean is not { Length: 3 } || std is not { Length: 3 } || std[0] <= 0 || std[1] <= 0 || std[2] <= 0)
                throw new ArgumentException("an image's mean and std are three values, the std above 0");
            PatchSize = patchSize;
            MergeSize = mergeSize;
            LongestEdge = longestEdge;
            _mean = mean;
            _std = std;
        }

        public int PatchSize { get; }

        public int MergeSize { get; }

        public int LongestEdge { get; }

        /// <summary>The pixels a merged token covers a side.</summary>
        public int Unit => PatchSize * MergeSize;

        /// <summary>The most merged tokens an image makes (a square one of <see cref="LongestEdge"/>).</summary>
        public int MaxTokens => Tokens(LongestEdge) * Tokens(LongestEdge);

        /// <summary>The size an image of <paramref name="width"/> x <paramref name="height"/> pixels is resized to.</summary>
        public (int Width, int Height) TargetSize(int width, int height)
        {
            if (width < 1 || height < 1) throw new ArgumentException($"an image of {width} x {height} pixels");
            double ratio = Math.Max((double)height / LongestEdge, (double)width / LongestEdge);
            if (ratio > 1)
            {
                // (The short side of a thin strip rounds to 0; it keeps a pixel, so a token.)
                width = Math.Max(1, (int)Math.Round(width / ratio, MidpointRounding.ToEven));
                height = Math.Max(1, (int)Math.Round(height / ratio, MidpointRounding.ToEven));
            }
            return (Tokens(width) * Unit, Tokens(height) * Unit);
        }

        private int Tokens(int pixels) => (pixels - 1) / Unit + 1;

        /// <summary>The image file at <paramref name="path"/> as the tower takes it: normalized [3, height, width] pixels.</summary>
        public (float[] Pixels, int Width, int Height) ProcessImage(string path) => ProcessImage(File.ReadAllBytes(path));

        /// <summary><see cref="ProcessImage(string)"/> of a file's bytes.</summary>
        public (float[] Pixels, int Width, int Height) ProcessImage(byte[] file)
        {
            byte[] rgba = ImageProcessorUtils.DecodeImageToRGBA(file, out int width, out int height);
            return ProcessRgba(ImageProcessorUtils.CompositeOverWhite(rgba, width, height), width, height);
        }

        /// <summary>Opaque RGBA pixels as the tower takes them.</summary>
        internal (float[] Pixels, int Width, int Height) ProcessRgba(byte[] rgba, int width, int height)
        {
            var (w, h) = TargetSize(width, height);
            var pixels = new float[3L * w * h];
            Resize(rgba, width, height, pixels, w, h);
            Normalize(pixels, w * h);
            return (pixels, w, h);
        }

        /// <summary>The four source columns (or rows) a destination one reads, and their weights.</summary>
        internal readonly record struct Taps(int[] Index, float[] Weight)
        {
            internal static Taps For(int source, int destination)
            {
                const float a = -0.75f;
                double scale = (double)source / destination;
                var index = new int[4 * destination];
                var weight = new float[4 * destination];
                for (int i = 0; i < destination; i++)
                {
                    float position = (float)((i + 0.5) * scale - 0.5);
                    int floor = (int)MathF.Floor(position);
                    float x = position - floor, y = 1 - x;
                    float w0 = a * x * y * y;
                    float w1 = ((a + 2) * x - (a + 3)) * x * x + 1;
                    float w2 = ((a + 2) * y - (a + 3)) * y * y + 1;
                    weight[4 * i] = w0;
                    weight[4 * i + 1] = w1;
                    weight[4 * i + 2] = w2;
                    weight[4 * i + 3] = 1 - w0 - w1 - w2;
                    for (int k = 0; k < 4; k++) index[4 * i + k] = Math.Clamp(floor + k - 1, 0, source - 1);
                }
                return new Taps(index, weight);
            }
        }

        /// <summary>Destination rows resized by one task: those of a task share the source rows it has already read.</summary>
        private const int RowsPerTask = 32;

        /// <summary>cv2.resize(rgb as float32, INTER_CUBIC): columns, then rows, as [3, height, width] values of 0..255 and what the
        /// filter overshoots.</summary>
        internal static void Resize(byte[] rgba, int sourceWidth, int sourceHeight, float[] pixels, int width, int height)
        {
            if (rgba.LongLength < 4L * sourceWidth * sourceHeight) throw new ArgumentException($"{rgba.Length} bytes for {sourceWidth} x {sourceHeight} RGBA pixels");
            int plane = width * height;
            if (sourceWidth == width && sourceHeight == height)
            {
                Parallel.For(0, height, y => CopyRow(rgba.AsSpan(4 * y * width, 4 * width), pixels, y * width, plane));
                return;
            }
            Taps columns = Taps.For(sourceWidth, width), rows = Taps.For(sourceHeight, height);
            Parallel.For(0, (height + RowsPerTask - 1) / RowsPerTask, task =>
            {
                // The source rows in use, their columns resized: rows of [r.., g.., b..].
                var held = new[] { -1, -1, -1, -1 };
                var lines = new[] { new float[3 * width], new float[3 * width], new float[3 * width], new float[3 * width] };
                Span<int> slot = stackalloc int[4];
                for (int y = task * RowsPerTask; y < Math.Min(height, (task + 1) * RowsPerTask); y++)
                {
                    ReadOnlySpan<int> wanted = rows.Index.AsSpan(4 * y, 4);
                    for (int k = 0; k < 4; k++)
                    {
                        int at = Array.IndexOf(held, wanted[k]);
                        if (at < 0)
                        {
                            for (at = 0; wanted.Contains(held[at]); at++) { }
                            ResizeRow(rgba.AsSpan((int)(4L * wanted[k] * sourceWidth), 4 * sourceWidth), columns, lines[at], width);
                            held[at] = wanted[k];
                        }
                        slot[k] = at;
                    }
                    for (int c = 0; c < 3; c++)
                        Blend(lines[slot[0]].AsSpan(c * width, width), lines[slot[1]].AsSpan(c * width, width), lines[slot[2]].AsSpan(c * width, width),
                            lines[slot[3]].AsSpan(c * width, width), rows.Weight.AsSpan(4 * y, 4), pixels.AsSpan(c * plane + y * width, width));
                }
            });
        }

        private static void CopyRow(ReadOnlySpan<byte> rgba, float[] pixels, int at, int plane)
        {
            for (int x = 0; 4 * x < rgba.Length; x++)
                for (int c = 0; c < 3; c++)
                    pixels[c * plane + at + x] = rgba[4 * x + c];
        }

        // (Optimized from the first call: an image is a few calls of these, which tiering would leave in its slow tier.)
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void ResizeRow(ReadOnlySpan<byte> rgba, Taps columns, float[] line, int width)
        {
            ReadOnlySpan<int> index = columns.Index;
            ReadOnlySpan<float> weight = columns.Weight;
            for (int x = 0; x < width; x++)
            {
                int i0 = 4 * index[4 * x], i1 = 4 * index[4 * x + 1], i2 = 4 * index[4 * x + 2], i3 = 4 * index[4 * x + 3];
                float w0 = weight[4 * x], w1 = weight[4 * x + 1], w2 = weight[4 * x + 2], w3 = weight[4 * x + 3];
                for (int c = 0; c < 3; c++)
                    line[c * width + x] = rgba[i0 + c] * w0 + rgba[i1 + c] * w1 + rgba[i2 + c] * w2 + rgba[i3 + c] * w3;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Blend(ReadOnlySpan<float> a, ReadOnlySpan<float> b, ReadOnlySpan<float> c, ReadOnlySpan<float> d,
            ReadOnlySpan<float> weight, Span<float> result)
        {
            float w0 = weight[0], w1 = weight[1], w2 = weight[2], w3 = weight[3];
            int x = 0;
            ReadOnlySpan<Vector<float>> va = MemoryMarshal.Cast<float, Vector<float>>(a), vb = MemoryMarshal.Cast<float, Vector<float>>(b),
                vc = MemoryMarshal.Cast<float, Vector<float>>(c), vd = MemoryMarshal.Cast<float, Vector<float>>(d);
            Span<Vector<float>> vr = MemoryMarshal.Cast<float, Vector<float>>(result);
            for (int i = 0; i < vr.Length; i++, x += Vector<float>.Count)
                vr[i] = va[i] * w0 + vb[i] * w1 + vc[i] * w2 + vd[i] * w3;
            for (; x < result.Length; x++)
                result[x] = a[x] * w0 + b[x] * w1 + c[x] * w2 + d[x] * w3;
        }

        private void Normalize(float[] pixels, int plane)
            => Parallel.For(0, 3, c => Normalize(pixels.AsSpan(c * plane, plane), _mean[c], _std[c]));

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static void Normalize(Span<float> values, float mean, float std)
        {
            Span<Vector<float>> vectors = MemoryMarshal.Cast<float, Vector<float>>(values);
            var most = new Vector<float>(255f);
            var means = new Vector<float>(mean);
            var stds = new Vector<float>(std);
            foreach (ref Vector<float> v in vectors) v = (v / most - means) / stds;
            foreach (ref float v in values[(vectors.Length * Vector<float>.Count)..]) v = (v / 255f - mean) / std;
        }
    }
}
