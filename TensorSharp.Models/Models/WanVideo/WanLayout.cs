// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Wan's geometry and the host-side transforms of a clip: the latent <-> token layout (2x2 patches), the request's size and
// frame snapping, the conditioning image's pixels, the rotary tables and the timestep sinusoid the denoiser reads, and the
// checks a finished clip passes. Each is the arithmetic the retired WanVideoPipeline and WanDiT ran, unchanged.
using System;
using System.Threading.Tasks;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.Video;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>Wan's fixed shapes and the host transforms its clips go through.</summary>
    internal static class WanLayout
    {
        public const int PatchH = 2;
        public const int PatchW = 2;
        public const int HeadDim = 128;
        public const int FreqDim = 256;
        public const int TextDim = 4096;
        public const int TextLen = WanTextEncoder.TextLen;
        public const float Eps = 1e-6f;

        /// <summary>The official Wan default negative prompt (the reference repo's, diffusers' and stable-diffusion.cpp's; unchanged
        /// in 2.2).</summary>
        public const string DefaultNegativePrompt =
            "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，" +
            "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，" +
            "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

        /// <summary>Leading steps that always run both guidance passes when the guidance cache is on.</summary>
        public const int CfgCacheWarmup = 3;

        /// <summary>Round a spatial side to the DiT/VAE grid (16 px for Wan 2.1: 8x VAE * 2x patch; 32 px for Wan2.2-TI2V).</summary>
        public static int SnapDim(int v, int grid = 16) => Math.Max(grid, (v + grid / 2) / grid * grid);

        /// <summary>Snap a frame count to the VAE's temporal grid (4k + 1).</summary>
        public static int SnapFrames(int f) => Math.Max(1, (f + 2) / 4 * 4 + 1);

        /// <summary>Steps whose guidance delta is recomputed rather than reused: the first <see cref="CfgCacheWarmup"/> steps
        /// (where the frame's structure is decided), the last step, and every <paramref name="stride"/>-th step in between. A
        /// stride of 0 or 1 means every step: the cache is off.</summary>
        public static bool UsesUncondPass(int step, int steps, int stride)
        {
            if (stride <= 1) return true;
            if (step < CfgCacheWarmup || step == steps - 1) return true;
            return (step - CfgCacheWarmup) % stride == 0;
        }

        /// <summary>"~1h 04m" / "~7m 12s" / "~43s"; "ETA unknown" before the first pass finishes.</summary>
        public static string FormatEta(double seconds)
        {
            if (seconds < 0) return "ETA unknown";
            if (seconds >= 3600) return $"~{(int)(seconds / 3600)}h {(int)(seconds % 3600 / 60):00}m";
            if (seconds >= 60) return $"~{(int)(seconds / 60)}m {(int)(seconds % 60):00}s";
            return $"~{seconds:F0}s";
        }

        /// <summary>The frames a Wan checkpoint can pin: at most a first frame, which an I2V-A14B checkpoint requires and a
        /// T2V-only checkpoint refuses. A last frame is refused rather than silently dropped.</summary>
        public static void ValidateConditioning(VideoGenerationParams p, bool hasImage, bool supportsImage, bool requiresImage)
        {
            ArgumentNullException.ThrowIfNull(p);
            if (p.EndImage != null || !string.IsNullOrWhiteSpace(p.EndImagePath))
                throw new NotSupportedException(
                    "Wan takes at most a first-frame image; it cannot pin the last frame. " +
                    "MiniMax-H3 FL2VA or LTX 2.5 can end a clip on an image.");
            if (hasImage && !supportsImage)
                throw new NotSupportedException(
                    "This Wan checkpoint is text-to-video only; image-to-video needs a Wan 2.2 model " +
                    "(Wan2.2-TI2V-5B or Wan2.2-I2V-A14B).");
            if (requiresImage && !hasImage)
                throw new ArgumentException(
                    "Wan2.2-I2V-A14B is an image-to-video model: supply a conditioning image " +
                    "(CLI --image, API \"image\"/\"imagePath\").");
        }

        /// <summary>
        /// [channels, t, lh, lw] planar latent to per-token features written into tokens[tok * tokenStride + channelOffset * 4 ...];
        /// token (tt, hh, ww), feature index kw + 2 kh + 4 c (the flattened patch-embedding kernel's layout).
        /// </summary>
        public static void Patchify(float[] latent, float[] tokens, int lt, int lh, int lw, int channels, int tokenStride, int channelOffset)
        {
            int hLen = lh / 2, wLen = lw / 2;
            long hw = (long)lh * lw;
            for (int tt = 0; tt < lt; tt++)
                for (int hh = 0; hh < hLen; hh++)
                    for (int ww = 0; ww < wLen; ww++)
                    {
                        long tok = ((long)tt * hLen + hh) * wLen + ww;
                        long o = tok * tokenStride + (long)channelOffset * 4;
                        for (int c = 0; c < channels; c++)
                        {
                            long src = ((long)c * lt + tt) * hw;
                            for (int kh = 0; kh < 2; kh++)
                            {
                                long row = src + (long)(hh * 2 + kh) * lw + ww * 2;
                                tokens[o + kh * 2 + c * 4] = latent[row];
                                tokens[o + kh * 2 + c * 4 + 1] = latent[row + 1];
                            }
                        }
                    }
        }

        /// <summary>Tokens back to the [channels, t, lh, lw] planar latent (<see cref="Patchify"/>'s inverse).</summary>
        public static void Unpatchify(float[] tokens, float[] latent, int lt, int lh, int lw, int channels, int tokenStride)
        {
            int hLen = lh / 2, wLen = lw / 2;
            long hw = (long)lh * lw;
            for (int tt = 0; tt < lt; tt++)
                for (int hh = 0; hh < hLen; hh++)
                    for (int ww = 0; ww < wLen; ww++)
                    {
                        long tok = ((long)tt * hLen + hh) * wLen + ww;
                        long o = tok * tokenStride;
                        for (int c = 0; c < channels; c++)
                        {
                            long dst = ((long)c * lt + tt) * hw;
                            for (int kh = 0; kh < 2; kh++)
                            {
                                long row = dst + (long)(hh * 2 + kh) * lw + ww * 2;
                                latent[row] = tokens[o + kh * 2 + c * 4];
                                latent[row + 1] = tokens[o + kh * 2 + c * 4 + 1];
                            }
                        }
                    }
        }

        /// <summary>RgbImage [0, 1] HWC to planar [3, t, H, W] in [-1, 1]: frame 0 is the image, frames 1..t-1 zeros (the "gray"
        /// midpoint the reference pipelines feed the VAE for the unobserved frames).</summary>
        public static float[] ToPlanarSigned(RgbImage img, int t, int height, int width)
        {
            var dst = new float[3L * t * height * width];
            long hwPix = (long)height * width;
            var src = img.Pixels;
            Parallel.For(0, height, y =>
            {
                for (int xpx = 0; xpx < width; xpx++)
                {
                    long q = (long)y * width + xpx;
                    long pIdx = q * 3;
                    dst[q] = src[pIdx] * 2f - 1f;
                    dst[(long)t * hwPix + q] = src[pIdx + 1] * 2f - 1f;
                    dst[2L * t * hwPix + q] = src[pIdx + 2] * 2f - 1f;
                }
            });
            return dst;
        }

        /// <summary>
        /// Fail loudly when the decode produced a uniformly flat (usually black) video. A backend that miscomputes the VAE's conv
        /// GEMMs (the Metal 4 tensor-API mul_mm defect is the known one) yields exactly this, and it is otherwise silent. Four
        /// frames spread over the clip are enough to catch it.
        /// </summary>
        public static void AssertFramesAreNotDegenerate(RgbImage[] frames)
        {
            if (frames == null || frames.Length == 0) return;
            // Spread the samples: a legitimately flat frame (a fade) must not condemn the video, while the corruption flattens all.
            int n = frames.Length;
            foreach (int idx in new[] { 0, n / 3, 2 * n / 3, n - 1 })
            {
                var px = frames[idx].Pixels;
                float min = float.MaxValue, max = float.MinValue;
                long bad = 0;
                foreach (float v in px)
                {
                    if (float.IsNaN(v) || float.IsInfinity(v)) { bad++; continue; }
                    if (v < min) min = v;
                    if (v > max) max = v;
                }
                if (bad == 0 && max - min > 1e-3f) return;   // a real picture; done
            }
            throw new InvalidOperationException(
                "The Wan VAE decoded a uniformly flat video (every sampled frame is a single " +
                "colour, usually black). That is a backend numerics failure, not a sampling " +
                "problem. On Metal the known cause is the Metal 4 tensor-API mul_mm defect in " +
                "the VAE's conv GEMMs: run with TS_WAN_METAL_TENSOR_API=0 (or check that " +
                "GGML_METAL_TENSOR_DISABLE is not being overridden).");
        }

        /// <summary>Wan's sinusoidal_embedding_1d(dim = 256, t): [cos(t w_j) | sin(t w_j)], w_j = 10000^(-j / half).</summary>
        public static void FillSinusoid(float[] dst, float t)
        {
            int half = dst.Length / 2;
            for (int j = 0; j < half; j++)
            {
                float w = MathF.Pow(10000f, -(float)j / half);
                dst[j] = MathF.Cos(t * w);
                dst[half + j] = MathF.Sin(t * w);
            }
        }

        /// <summary>
        /// The head's output features are laid out (p_t, p_h, p_w, c) with the channel fastest (Wan's unpatchify), the input patch
        /// features (c, kh, kw) with kw fastest (the conv kernel's): the velocity reordered into the input layout, so token-space
        /// stepping and <see cref="Unpatchify"/> use one convention. Written into <paramref name="result"/>.
        /// </summary>
        public static void ReorderHeadOutput(ReadOnlySpan<float> outTokens, float[] result, int seq, int oc)
        {
            int outTok = oc * PatchH * PatchW;
            if (outTokens.Length < (long)outTok * seq || result.LongLength < (long)outTok * seq)
                throw new ArgumentException("The head's output and the velocity hold seq tokens of the output width.");
            unsafe
            {
                fixed (float* src = outTokens)
                {
                    IntPtr s = (IntPtr)src;
                    Parallel.For(0, seq, tok =>
                    {
                        float* from = (float*)s + (long)tok * outTok;
                        long dst = (long)tok * outTok;
                        for (int kh = 0; kh < PatchH; kh++)
                            for (int kw = 0; kw < PatchW; kw++)
                                for (int c = 0; c < oc; c++)
                                    result[dst + c * PatchH * PatchW + kh * PatchW + kw] = from[(kh * PatchW + kw) * oc + c];
                    });
                }
            }
        }
    }

    /// <summary>
    /// The 3-D RoPE tables of one (t_len, h_len, w_len) grid in the pair-duplicated [head_dim, seq] layout the denoiser reads
    /// (cos[2i] == cos[2i+1] == cos_i). Axis split 44/42/42 over head_dim 128: pair p &lt; 22 rotates by the frame index, p in
    /// [22, 43) by the row, p in [43, 64) by the column (theta 10000, per-axis exponent 2j / d_axis).
    /// </summary>
    internal sealed class WanRope
    {
        public float[] Cos;   // [head_dim * seq]
        public float[] Sin;

        public static WanRope Build(int tLen, int hLen, int wLen, int headDim = WanLayout.HeadDim)
        {
            int dT = headDim - 2 * (headDim / 3 - headDim / 3 % 2);  // 44 for 128
            int dH = (headDim - dT) / 2;                             // 42
            int dW = dH;
            long seq = (long)tLen * hLen * wLen;
            var cos = new float[seq * headDim];
            var sin = new float[seq * headDim];
            long tok = 0;
            for (int ti = 0; ti < tLen; ti++)
                for (int hi = 0; hi < hLen; hi++)
                    for (int wi = 0; wi < wLen; wi++)
                    {
                        long o = tok * headDim;
                        int p = 0;
                        WriteAxis(cos, sin, o, ref p, dT, ti);
                        WriteAxis(cos, sin, o, ref p, dH, hi);
                        WriteAxis(cos, sin, o, ref p, dW, wi);
                        tok++;
                    }
            return new WanRope { Cos = cos, Sin = sin };
        }

        private static void WriteAxis(float[] cos, float[] sin, long baseOff, ref int pair, int dAxis, int pos)
        {
            int n = dAxis / 2;
            for (int j = 0; j < n; j++)
            {
                double freq = Math.Pow(10000.0, -2.0 * j / dAxis);
                double ang = pos * freq;
                float c = (float)Math.Cos(ang), s = (float)Math.Sin(ang);
                cos[baseOff + 2 * pair] = c; cos[baseOff + 2 * pair + 1] = c;
                sin[baseOff + 2 * pair] = s; sin[baseOff + 2 * pair + 1] = s;
                pair++;
            }
        }
    }

    /// <summary>Wan's noise: a seeded standard-normal stream (System.Random seeded from the seed's two halves, Box-Muller with
    /// the spare kept), drawn in the [channels, t, h, w] latent order as the reference pipelines draw it.</summary>
    internal sealed class WanNoise
    {
        private readonly Random _rng;
        private double _spare;
        private bool _hasSpare;

        public WanNoise(long seed) { _rng = new Random(unchecked((int)(seed ^ (seed >> 32)))); }

        public float Next()
        {
            if (_hasSpare) { _hasSpare = false; return (float)_spare; }
            double u, v, s;
            do
            {
                u = _rng.NextDouble() * 2.0 - 1.0;
                v = _rng.NextDouble() * 2.0 - 1.0;
                s = u * u + v * v;
            } while (s >= 1.0 || s == 0.0);
            double m = Math.Sqrt(-2.0 * Math.Log(s) / s);
            _spare = v * m;
            _hasSpare = true;
            return (float)(u * m);
        }

        public void Fill(float[] values)
        {
            for (long i = 0; i < values.LongLength; i++) values[i] = Next();
        }
    }
}
