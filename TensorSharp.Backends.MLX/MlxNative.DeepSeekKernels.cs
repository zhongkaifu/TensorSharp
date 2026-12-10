// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.MLX
{
    /// <summary>
    /// The Metal kernels of DeepSeek V4/V4.1's IR ops on MLX (MlxGraphExecutor's overrides): <c>GraphOp.QuantRound</c> (bit for
    /// bit TensorSharp.GGML.Native/dsv41_quant.h: integer BF16 rounding, powers of two built from their bits, the one division
    /// precise), <c>GraphOp.PoolMax1d</c> (exact), and the hyper-connections <c>HcComb</c>, <c>HcPre</c>, <c>HcPost</c> in ggml-cpu's
    /// order. MLX compiles custom kernels in safe math.
    /// </summary>
    internal static partial class MlxNative
    {
        private const string QuantRoundHeader = @"
static inline float tsq_bf16(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7f800000u) != 0x7f800000u) b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}
static inline float tsq_pow2(int e) {
    if (e > 127) return INFINITY;
    if (e >= -126) return as_type<float>(uint(e + 127) << 23);
    if (e >= -149) return as_type<float>(1u << uint(e + 149));
    return 0.0f;
}
static inline float tsq_round_even_positive(float v) {
    const float base = metal::floor(v);
    const float fraction = v - base;
    return base + ((fraction > 0.5f || (fraction == 0.5f && (int(base) & 1) != 0)) ? 1.0f : 0.0f);
}
static inline float tsq_e4m3(float v) {
    float m = metal::fabs(v);
    m = m < 448.0f ? m : 448.0f;
    const float clamped = m > 0.015625f ? m : 0.015625f;
    const int e = int((as_type<uint>(clamped) >> 23) & 255u) - 127 + 1;
    const float step = tsq_pow2(e - 4);
    return metal::copysign(tsq_round_even_positive(metal::precise::divide(m, step)) * step, v);
}
static inline float tsq_e2m1(float v) {
    const float m = metal::fabs(v);
    const float r = m <= 0.25f ? 0.0f : m < 0.75f ? 0.5f : m <= 1.25f ? 1.0f : m < 1.75f ? 1.5f
                  : m <= 2.5f ? 2.0f : m < 3.5f ? 3.0f : m <= 5.0f ? 4.0f : 6.0f;
    return metal::copysign(r, v);
}
static inline float tsq_ceil_pow2(float v) {
    const uint b = as_type<uint>(v);
    return tsq_pow2(int((b >> 23) & 255u) - 127 + ((b & 0x7fffffu) != 0 ? 1 : 0));
}
static inline float tsq_scale(float amax, int mode) {
    if (mode == 0) return tsq_ceil_pow2(metal::fmax(amax, 1e-4f) * (1.0f / 448.0f));
    if (mode == 1) return tsq_ceil_pow2(metal::fmax(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f));
    return tsq_e4m3(metal::precise::divide(metal::fmax(amax, 6.0f * 0x1p-9f), 6.0f));
}
";

        // One thread a block of Block values (32, or 16 for NVFP4).
        private const string QuantRoundSource = @"
#pragma clang fp contract(off)
const uint gid = thread_position_in_grid.x;
if (gid >= (uint)(x_shape[0] / Block)) return;
const ulong first = ulong(gid) * ulong(Block);
float v[32];
float amax = 0.0f;
for (int i = 0; i < Block; ++i) {
    v[i] = tsq_bf16(x[first + i]);
    const float m = metal::fabs(v[i]);
    amax = m > amax ? m : amax;
}
const float scale = tsq_scale(amax, Mode);
for (int i = 0; i < Block; ++i) {
    const float normalized = metal::precise::divide(v[i], scale);
    const float coded = Mode == 0 ? tsq_e4m3(normalized) : tsq_e2m1(normalized);
    y[first + i] = tsq_bf16(coded * scale);
}
";

        // One thread a (row, block) of x [rows, width]; the pins (I32, one a row) in the pinned variant.
        private const string PoolMaxBody = @"
const uint gid = thread_position_in_grid.x;
const int rows = x_shape[0], width = x_shape[1];
const int blocks = (width + BlockSize - 1) / BlockSize;
if (gid >= (uint)(rows * blocks)) return;
const uint row = gid / (uint)blocks;
const int b = int(gid % (uint)blocks);
float best = -INFINITY;
const int end = min(width, (b + 1) * BlockSize);
const ulong base = ulong(row) * ulong(width);
for (int c = b * BlockSize; c < end; ++c) {
    const float value = x[base + c];
    best = value > best ? value : best;
}
";
        private const string PoolMaxSource = PoolMaxBody + "y[gid] = best;\n";
        private const string PoolMaxPinnedSource = PoolMaxBody + "y[gid] = pins[row] >= 0 && b == pins[row] / BlockSize ? INFINITY : best;\n";

        // ggml_dsv4_hc_comb, one thread a token (Hc <= 8): the comb logits, softmax over dst plus eps, the dst rows over src,
        // then Iters - 1 times the src columns over dst and the rows again.
        private const string HcCombSource = @"
#pragma clang fp contract(off)
const uint t = thread_position_in_grid.x;
if (t >= (uint)mixes_shape[0]) return;
const float eps = as_type<float>(EpsBits);
const int width = (2 + Hc) * Hc;
const float sc = scale[2];
float c[64];
for (int s = 0; s < Hc; ++s) {
    float mx = -INFINITY;
    for (int d = 0; d < Hc; ++d) {
        const int i = d + Hc * s;
        const float v = mixes[ulong(t) * width + 2 * Hc + i] * sc + base_w[2 * Hc + i];
        c[i] = v;
        mx = v > mx ? v : mx;
    }
    float sum = 0.0f;
    for (int d = 0; d < Hc; ++d) {
        const int i = d + Hc * s;
        const float v = metal::precise::exp(c[i] - mx);
        c[i] = v;
        sum += v;
    }
    const float inv = metal::precise::divide(1.0f, sum);
    for (int d = 0; d < Hc; ++d) c[d + Hc * s] = c[d + Hc * s] * inv + eps;
}
for (int it = 0; it < Iters; ++it) {
    if (it > 0) {
        for (int s = 0; s < Hc; ++s) {
            float sum = eps;
            for (int d = 0; d < Hc; ++d) sum += c[d + Hc * s];
            const float inv = metal::precise::divide(1.0f, sum);
            for (int d = 0; d < Hc; ++d) c[d + Hc * s] *= inv;
        }
    }
    for (int d = 0; d < Hc; ++d) {
        float sum = eps;
        for (int s = 0; s < Hc; ++s) sum += c[d + Hc * s];
        const float inv = metal::precise::divide(1.0f, sum);
        for (int s = 0; s < Hc; ++s) c[d + Hc * s] *= inv;
    }
}
for (int i = 0; i < Hc * Hc; ++i) comb[ulong(t) * (Hc * Hc) + i] = c[i];
";

        // ggml_dsv4_hc_pre, one thread an output element: y[t][i] = sum over h of x[t][h][i] w[t][h].
        private const string HcPreSource = @"
const uint gid = thread_position_in_grid.x;
const int tokens = x_shape[0], hc = x_shape[1], embd = x_shape[2];
if (gid >= (uint)(tokens * embd)) return;
const uint t = gid / (uint)embd, i = gid % (uint)embd;
float sum = 0.0f;
for (int h = 0; h < hc; ++h) sum += x[(ulong(t) * hc + h) * embd + i] * w[ulong(t) * hc + h];
y[gid] = sum;
";

        // ggml_dsv4_hc_post, one thread an output element: y[t][d][i] = x[t][i] post[t][d] + sum over s of
        // residual[t][s][i] comb[t][s][d] (the comb variant), else + residual[t][d][i].
        private const string HcPostBody = @"
const uint gid = thread_position_in_grid.x;
const int tokens = residual_shape[0], hc = residual_shape[1], embd = residual_shape[2];
if (gid >= (uint)(tokens * hc * embd)) return;
const uint i = gid % (uint)embd;
const uint d = (gid / (uint)embd) % (uint)hc;
const uint t = gid / (uint)(embd * hc);
float sum = x[ulong(t) * embd + i] * post[ulong(t) * hc + d];
";
        private const string HcPostSource = HcPostBody + @"
for (int s = 0; s < hc; ++s) sum += residual[(ulong(t) * hc + s) * embd + i] * comb[ulong(t) * hc * hc + d + hc * s];
y[gid] = sum;
";
        private const string HcPostIdentitySource = HcPostBody + @"
sum += residual[(ulong(t) * hc + d) * embd + i];
y[gid] = sum;
";

        private static MlxFastMetalKernel quantRoundKernel, poolMaxKernel, poolMaxPinnedKernel, hcCombKernel, hcPreKernel, hcPostKernel,
            hcPostIdentityKernel;

        private static MlxFastMetalKernel DeepSeekKernel(ref MlxFastMetalKernel slot, string name, string[] inputs, string[] outputs,
            string source, string header)
        {
            lock (fastKernelSync)
            {
                if (!slot.IsValid) slot = CreateFastMetalKernel(name, inputs, outputs, source, header);
                if (!slot.IsValid) throw new NotSupportedException($"Unable to initialize MLX kernel {name}.");
                return slot;
            }
        }

        private const string RoundBf16Source = @"
const uint gid = thread_position_in_grid.x;
if (gid >= (uint)x_shape[0]) return;
y[gid] = tsq_bf16(x[gid]);
";

        private static MlxFastMetalKernel roundBf16Kernel;

        /// <summary>GraphOp.Cast to BF16: x, a 1-D array of <paramref name="values"/> F32 values, each rounded to BF16 (ties to
        /// even), as F32.</summary>
        internal static MlxArray RoundBf16(MlxArray x, int values)
        {
            MlxFastMetalKernel kernel = DeepSeekKernel(ref roundBf16Kernel, "tensorsharp_graph_round_bf16", new[] { "x" }, new[] { "y" },
                RoundBf16Source, QuantRoundHeader);
            return RunGraphKernel(kernel, new[] { x }, new[] { (new[] { values }, "y") }, Array.Empty<(string, int)>(),
                Math.Max(1, values), 1, 256, "RoundBf16")[0];
        }

        /// <summary>GraphOp.QuantRound over x, a 1-D array of <paramref name="values"/> F32 values (whole blocks); the result
        /// in <paramref name="shape"/>.</summary>
        internal static MlxArray QuantRound(MlxArray x, int[] shape, long values, int mode)
        {
            int block = mode == 2 ? 16 : 32;
            int groups = checked((int)(values / block));
            MlxFastMetalKernel kernel = DeepSeekKernel(ref quantRoundKernel, "tensorsharp_graph_quant_round", new[] { "x" }, new[] { "y" },
                QuantRoundSource, QuantRoundHeader);
            return RunGraphKernel(kernel, new[] { x }, new[] { (shape, "y") }, new[] { ("Mode", mode), ("Block", block) },
                Math.Max(1, groups), 1, 256, "QuantRound")[0];
        }

        /// <summary>GraphOp.PoolMax1d: x [rows, width] -> <paramref name="shape"/> ([rows, blocks] in elements); pins I32 [rows]
        /// or none.</summary>
        internal static MlxArray PoolMax1d(MlxArray x, MlxArray? pins, int[] shape, int rows, int width, int blockSize)
        {
            int blocks = (width + blockSize - 1) / blockSize;
            MlxFastMetalKernel kernel = pins.HasValue
                ? DeepSeekKernel(ref poolMaxPinnedKernel, "tensorsharp_graph_pool_max1d_pinned", new[] { "x", "pins" }, new[] { "y" },
                    PoolMaxPinnedSource, string.Empty)
                : DeepSeekKernel(ref poolMaxKernel, "tensorsharp_graph_pool_max1d", new[] { "x" }, new[] { "y" }, PoolMaxSource, string.Empty);
            MlxArray[] inputs = pins.HasValue ? new[] { x, pins.Value } : new[] { x };
            return RunGraphKernel(kernel, inputs, new[] { (shape, "y") }, new[] { ("BlockSize", blockSize) },
                Math.Max(1, checked(rows * blocks)), 1, 256, "PoolMax1d")[0];
        }

        /// <summary>ggml_dsv4_hc_comb: mixes [tokens, (2 + hc) hc], scale [3+], base [(2 + hc) hc] -> [tokens, hc, hc].</summary>
        internal static MlxArray HcComb(MlxArray mixes, MlxArray scale, MlxArray baseW, int tokens, int hc, int iters, float eps)
        {
            MlxFastMetalKernel kernel = DeepSeekKernel(ref hcCombKernel, "tensorsharp_graph_hc_comb", new[] { "mixes", "scale", "base_w" },
                new[] { "comb" }, HcCombSource, string.Empty);
            return RunGraphKernel(kernel, new[] { mixes, scale, baseW }, new[] { (new[] { tokens, hc, hc }, "comb") },
                new[] { ("Hc", hc), ("Iters", iters), ("EpsBits", BitConverter.SingleToInt32Bits(eps)) },
                Math.Max(1, tokens), 1, 64, "HcComb")[0];
        }

        /// <summary>ggml_dsv4_hc_pre: x [tokens, hc, embd], w [tokens, hc] -> [tokens, embd].</summary>
        internal static MlxArray HcPre(MlxArray x, MlxArray w, int tokens, int hc, int embd)
        {
            MlxFastMetalKernel kernel = DeepSeekKernel(ref hcPreKernel, "tensorsharp_graph_hc_pre", new[] { "x", "w" }, new[] { "y" },
                HcPreSource, string.Empty);
            return RunGraphKernel(kernel, new[] { x, w }, new[] { (new[] { tokens, embd }, "y") }, Array.Empty<(string, int)>(),
                Math.Max(1, checked(tokens * embd)), 1, 256, "HcPre")[0];
        }

        /// <summary>ggml_dsv4_hc_post: x [tokens, embd], residual [tokens, hc, embd], post [tokens, hc], comb [tokens, hc, hc]
        /// or none (the identity) -> [tokens, hc, embd].</summary>
        internal static MlxArray HcPost(MlxArray x, MlxArray residual, MlxArray post, MlxArray? comb, int tokens, int hc, int embd)
        {
            MlxFastMetalKernel kernel = comb.HasValue
                ? DeepSeekKernel(ref hcPostKernel, "tensorsharp_graph_hc_post", new[] { "x", "residual", "post", "comb" }, new[] { "y" },
                    HcPostSource, string.Empty)
                : DeepSeekKernel(ref hcPostIdentityKernel, "tensorsharp_graph_hc_post_identity", new[] { "x", "residual", "post" },
                    new[] { "y" }, HcPostIdentitySource, string.Empty);
            MlxArray[] inputs = comb.HasValue ? new[] { x, residual, post, comb.Value } : new[] { x, residual, post };
            return RunGraphKernel(kernel, inputs, new[] { (new[] { tokens, hc, embd }, "y") }, Array.Empty<(string, int)>(),
                Math.Max(1, checked(tokens * hc * embd)), 1, 256, "HcPost")[0];
        }
    }
}
