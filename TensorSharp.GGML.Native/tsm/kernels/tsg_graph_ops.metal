// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// TensorSharp's own graph ops on ggml_metal (tsg_metal_graph_ops.mm), the GGML_OP_CUSTOM nodes the graph builder emits for
// TensorSharp.Graph.GraphOp.QuantRound, GraphOp.PoolMax1d and wide rows' GraphOp.TopK:
//
//   tsg_quant_round_f32   DeepSeek V4.1's trained cache rounding, TensorSharp.GGML.Native/dsv41_quant.h bit for bit: BF16 by
//                         integer rounding, powers of two built from their bits, the one division precise; one thread a block.
//   tsg_pool_max1d_f32    each row's block maxima (fmax: a NaN is passed over, a block of -inf stays -inf), the block holding
//                         the row's pin +inf; one thread a (row, block).
//   tsg_top_k_part/merge  the columns of each row's k <= 32 largest values, largest first, equal ones by column: the best of
//                         each block of columns, then of those. ggml-metal sorts the whole row for it (a block drafter's 15
//                         rows of a 202,048-token vocabulary: 6.9 ms on an M5 Pro). The two passes are tsm_df_tail.metal's
//                         (from Strata, MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors;
//                         tsm/LICENSE-STRATA) with k, the rows' stride and the blocks as arguments.
//
// Compiled in safe math. A device that flushes subnormal F32 values differs from the CPU only for blocks whose largest value is
// below about 1e-37.

struct tsg_quant_args
{
    uint64_t groups;   // blocks of 32 (modes 0, 1) or 16 (mode 2) values
    int32_t mode;
    int32_t pad;
};

struct tsg_pool_args
{
    uint64_t rows;
    int64_t width;
    int64_t blocks;
    int32_t block;
    int32_t has_pins;
};

static inline float tsg_bf16(float v)
{
    uint b = as_type<uint>(v);
    if ((b & 0x7f800000u) != 0x7f800000u) b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(b);
}

// 2^e exactly (ldexpf(1, e)).
static inline float tsg_pow2(int e)
{
    if (e > 127) return INFINITY;
    if (e >= -126) return as_type<float>(uint(e + 127) << 23);
    if (e >= -149) return as_type<float>(1u << uint(e + 149));
    return 0.0f;
}

static inline float tsg_round_even_positive(float v)
{
    const float base = floor(v);
    const float fraction = v - base;
    return base + ((fraction > 0.5f || (fraction == 0.5f && (int(base) & 1) != 0)) ? 1.0f : 0.0f);
}

static inline float tsg_e4m3(float v)
{
    float m = fabs(v);
    m = m < 448.0f ? m : 448.0f;                               // fminf: a NaN saturates too
    const float clamped = m > 0.015625f ? m : 0.015625f;       // a positive normal number below
    const int e = int((as_type<uint>(clamped) >> 23) & 255u) - 127 + 1;   // frexp's exponent
    const float step = tsg_pow2(e - 4);
    return copysign(tsg_round_even_positive(precise::divide(m, step)) * step, v);
}

static inline float tsg_e2m1(float v)
{
    const float m = fabs(v);
    const float r = m <= 0.25f ? 0.0f : m < 0.75f ? 0.5f
                  : m <= 1.25f ? 1.0f : m < 1.75f ? 1.5f
                  : m <= 2.5f  ? 2.0f : m < 3.5f  ? 3.0f
                  : m <= 5.0f  ? 4.0f : 6.0f;
    return copysign(r, v);
}

static inline float tsg_ceil_pow2(float v)
{
    const uint b = as_type<uint>(v);
    return tsg_pow2(int((b >> 23) & 255u) - 127 + ((b & 0x7fffffu) != 0 ? 1 : 0));
}

static inline float tsg_quant_scale(float amax, int mode)
{
    if (mode == 0) return tsg_ceil_pow2(fmax(amax, 1e-4f) * (1.0f / 448.0f));
    if (mode == 1) return tsg_ceil_pow2(fmax(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f));
    return tsg_e4m3(precise::divide(fmax(amax, 6.0f * 0x1p-9f), 6.0f));
}

kernel void tsg_quant_round_f32(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                                constant tsg_quant_args& a [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (gid >= a.groups) return;
    const int block = a.mode == 2 ? 16 : 32;
    const uint64_t first = uint64_t(gid) * uint64_t(block);
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < block; ++i)
    {
        v[i] = tsg_bf16(x[first + i]);
        const float m = fabs(v[i]);
        amax = m > amax ? m : amax;                             // fmaxf: a NaN leaves the maximum alone
    }
    const float scale = tsg_quant_scale(amax, a.mode);
    for (int i = 0; i < block; ++i)
    {
        const float normalized = precise::divide(v[i], scale);
        const float coded = a.mode == 0 ? tsg_e4m3(normalized) : tsg_e2m1(normalized);
        y[first + i] = tsg_bf16(coded * scale);
    }
}

kernel void tsg_pool_max1d_f32(device const float* x [[buffer(0)]], device const int* pins [[buffer(1)]],
                               device float* y [[buffer(2)]], constant tsg_pool_args& a [[buffer(3)]],
                               uint gid [[thread_position_in_grid]])
{
    if (uint64_t(gid) >= a.rows * uint64_t(a.blocks)) return;
    const uint64_t row = uint64_t(gid) / uint64_t(a.blocks);
    const int64_t b = int64_t(uint64_t(gid) % uint64_t(a.blocks));
    float best = -INFINITY;
    const int64_t end = min(a.width, (b + 1) * int64_t(a.block));
    device const float* r = x + row * uint64_t(a.width);
    for (int64_t c = b * int64_t(a.block); c < end; ++c)
    {
        const float v = r[c];
        best = v > best ? v : best;
    }
    const bool pinned = a.has_pins != 0 && pins[row] >= 0 && b == int64_t(pins[row] / a.block);
    y[gid] = pinned ? INFINITY : best;
}

constant constexpr int TSG_TOPK_COLUMNS = 4096, TSG_TOPK_HELD = 2048;   // columns of a block; values the merge holds: blocks * k

struct tsg_top_k_args
{
    int64_t stride;   // values between rows
    int32_t columns;
    int32_t blocks;   // of (columns + blocks - 1) / blocks columns, at most TSG_TOPK_COLUMNS
    int32_t k;
    int32_t pad;
};

static inline bool tsg_ranks_before(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// Threadgroup (row, block), 256 threads: the block's k best, by rank.
kernel void tsg_top_k_part(device const float* x [[buffer(0)]], device float* values [[buffer(1)]], device int* columns [[buffer(2)]],
                           constant tsg_top_k_args& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float held[TSG_TOPK_COLUMNS];
    threadgroup float best[8];
    threadgroup int at[8];
    const int row = int(tg.x), block = int(tg.y), width = (a.columns + a.blocks - 1) / a.blocks;
    const int first = block * width, last = min(first + width, a.columns);
    for (int i = tid; i < width; i += 256) held[i] = first + i < last ? x[long(row) * a.stride + first + i] : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < a.k; ++r)
    {
        float v = -INFINITY;
        int c = 0x7fffffff;
        for (int i = tid; i < width; i += 256)
            if (tsg_ranks_before(held[i], i, v, c)) { v = held[i]; c = i; }
        for (ushort o = 16; o > 0; o >>= 1)
        {
            const float ov = simd_shuffle_xor(v, o);
            const int oc = simd_shuffle_xor(c, o);
            if (tsg_ranks_before(ov, oc, v, c)) { v = ov; c = oc; }
        }
        if (lane == 0) { best[sg] = v; at[sg] = c; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0)
        {
            v = best[0];
            c = at[0];
            for (int s = 1; s < 8; ++s)
                if (tsg_ranks_before(best[s], at[s], v, c)) { v = best[s]; c = at[s]; }
            const int o = (row * a.blocks + block) * a.k + r;
            values[o] = v;
            columns[o] = v == -INFINITY ? -1 : first + c;
            if (v != -INFINITY) held[c] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Threadgroup (row), 256 threads: the k best of the blocks' (a row of fewer finite values repeats column 0).
kernel void tsg_top_k_merge(device const float* values [[buffer(0)]], device const int* columns [[buffer(1)]], device int* out [[buffer(2)]],
                            constant tsg_top_k_args& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float held[TSG_TOPK_HELD];
    threadgroup int column[TSG_TOPK_HELD];
    threadgroup float best[8];
    threadgroup int at[8], place[8];
    const int row = int(tg.x), n = a.blocks * a.k;
    for (int i = tid; i < n; i += 256) { held[i] = values[row * n + i]; column[i] = columns[row * n + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < a.k; ++r)
    {
        float v = -INFINITY;
        int c = 0x7fffffff, p = -1;
        for (int i = tid; i < n; i += 256)
            if (column[i] >= 0 && tsg_ranks_before(held[i], column[i], v, c)) { v = held[i]; c = column[i]; p = i; }
        for (ushort o = 16; o > 0; o >>= 1)
        {
            const float ov = simd_shuffle_xor(v, o);
            const int oc = simd_shuffle_xor(c, o), op = simd_shuffle_xor(p, o);
            if (tsg_ranks_before(ov, oc, v, c)) { v = ov; c = oc; p = op; }
        }
        if (lane == 0) { best[sg] = v; at[sg] = c; place[sg] = p; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0)
        {
            v = best[0];
            c = at[0];
            p = place[0];
            for (int s = 1; s < 8; ++s)
                if (tsg_ranks_before(best[s], at[s], v, c)) { v = best[s]; c = at[s]; p = place[s]; }
            if (p >= 0) column[p] = -1;
            out[row * a.k + r] = p >= 0 ? c : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
