// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt's routed experts in INT8 on the M5's neural accelerators (tsg_metal_prompt_experts.mm), for experts of two block-quantized products with a
// clamped squared ReLU between them (Mistral 5's) and for programs that ask for it (GraphProgram.PromptInt8Activations).
//
//   tsg_ie_round     the rows, 32 inputs at a time against their own peak: code = rint(x 127 / peak), as tsg_int8_rows.metal's.
//   tsg_ie_bundles   the plan: an expert's entries (tsg_prompt_experts.metal) in bundles of up to 128, a threadgroup's work for 32 columns.
//   tsg_ie_up        entries by 32 columns, the activation, and its values as the down product's codes: those columns are one group of its inputs.
//   tsg_ie_down      the down products, in halves over a power of two, for tsg_pe_sum.
//
// A simdgroup multiplies 32 entries by 32 columns, 32 inputs a step (16 where the format has a scale for 16): matmul2d INT8 x INT8 -> INT32 on operands
// in registers, then a fold of the sums by the entry's scale times the column's. Every format read here is a scale times integers below 128. The four
// simdgroups of a threadgroup decode a quarter of 256 inputs of the 32 columns each, into threadgroup memory: 128 entries share one decoding, which is
// most of the work where an expert has a hundred entries, and where it has few the tiles in halves are as fast.
//
// On an M5 Pro, with 10 of 512 experts of 768 x 4,096 a row, a layer of 4,096 rows takes 15.8 ms with IQ2_XXS and IQ1_S weights against 26.2 of those
// (21.9 against 29.5 with IQ2_XS and IQ2_S, 18.0 against 28.8 with IQ3_XXS and IQ3_S, 23.7 against 31.2 with Q3_K and IQ3_XXS), 1,024 rows 7.8 against
// 9.7, 512 rows 6.7 against 7.1. MXFP4 weights are decoded as fast into halves (24.0 against 23.6 ms).
//
// That INT8 tiles pay for experts too is Splash's finding (tsm/NOTICE.md; none of its code was taken).
//
// Compiled once a format: TSG_IE_FMT, the ggml type's number; 0: the kernels that read no weights. With ggml-common.h, whose grids the i-quants index.

#ifndef TSG_IE_FMT
#define TSG_IE_FMT 0
#endif
#define TSG_IE_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TSG_IE_S = 4;   // the simdgroups of a threadgroup, each with 32 entries of the bundle

struct TsgIeArgs
{
    long up_expert, down_expert;                   // bytes an expert
    int H, F, T, routes, experts;                  // as TsgPeArgs
    int up_row, down_row;                          // bytes a row of the stacks
    float limit;                                   // the activation's
};

// Up to 32 S entries of one expert, `first` the first one's place in the sorted entries; `tile`: the number of its first tile of 32.
struct TsgIeBundle { int expert, first, rows, tile; };

static inline ushort2 tsg_ie_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }
static inline ushort tsg_ie_lane_of(ushort quarter, ushort line) { return (quarter & 1) | ((line & 3) << 1) | ((quarter >> 1) << 3) | ((line >> 2) << 4); }

#if TSG_IE_FMT == 0

// The rows as codes, 32 inputs at a time against their own peak: codes [T][H] int8, sizes [T][H / 32] = peak / 127. A threadgroup a row.
kernel void tsg_ie_round(constant TsgIeArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device uint* codes [[buffer(2)]], device float* sizes [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simdgroups [[simdgroups_per_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]])
{
    const uint G = a.H / 32;
    device const packed_float4* from = (device const packed_float4*)(x + ulong(row) * a.H);
    for (uint at = sg * 32 + lane; at < uint(a.H) / 4; at += simdgroups * 32)
    {
        const float4 v = float4(from[at]);
        float peak = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
        TSG_IE_UNROLL for (ushort s = 1; s < 8; s *= 2) peak = max(peak, simd_shuffle_xor(peak, s));
        codes[ulong(row) * (a.H / 4) + at] = as_type<uint>(char4(int4(rint(v * (peak > 0.0f ? 127.0f / peak : 0.0f)))));
        if ((lane & 7) == 0) sizes[ulong(row) * G + at / 8] = peak / 127.0f;
    }
}

// tsg_pe_tiles with bundles: from each block's counts of entries an expert, where they go in the sorted order, the bundles, and the grids of the products
// (the up ones a threadgroup by 32 columns and bundle, the down ones by bundle and 32 columns).
kernel void tsg_ie_bundles(constant TsgIeArgs& a [[buffer(0)]], device uint* counts [[buffer(1)]], device TsgIeBundle* bundles [[buffer(2)]],
                           device uint* grids [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup uint3 before[1024 / 32];
    const int blocks = (a.T * a.routes + 255) / 256, e = tid;
    const uint most = 32 * TSG_IE_S;
    uint rows = 0;
    if (e < a.experts) for (int b = 0; b < blocks; ++b) rows += counts[long(b) * a.experts + e];
    const uint3 n = uint3(rows, (rows + most - 1) / most, (rows + 31) / 32);
    uint3 at = simd_prefix_exclusive_sum(n);   // entries, bundles, tiles
    if (lane == 31) before[sg] = at + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < int(sg); ++i) at += before[i];
    if (e < a.experts)
    {
        for (uint k = 0; k < n.y; ++k) bundles[at.y + k] = TsgIeBundle{ e, int(at.x + k * most), min(int(most), int(rows - k * most)), int(at.z + k * TSG_IE_S) };
        uint first = at.x;
        for (int b = 0; b < blocks; ++b) { const uint c = counts[long(b) * a.experts + e]; counts[long(b) * a.experts + e] = first; first += c; }
    }
    if (tid == 1023)
    {
        at += n;
        grids[0] = uint(a.F) / 32; grids[1] = at.y; grids[2] = 1;
        grids[3] = at.y; grids[4] = uint(a.H) / 32; grids[5] = 1;
    }
}

#else

#define TSG_IE_HALVES (TSG_IE_FMT == 17 || TSG_IE_FMT == 22 || TSG_IE_FMT == 11)   // a scale for 16 inputs

constant constexpr uint TSG_IE_UB = TSG_IE_FMT == 11 ? 110 : TSG_IE_FMT == 16 ? 66 : TSG_IE_FMT == 17 ? 74 : TSG_IE_FMT == 18 ? 98 : TSG_IE_FMT == 19 ? 50
    : TSG_IE_FMT == 21 ? 110 : 82;   // the bytes of 256 inputs

static inline uint tsg_ie_word(device const uchar* p) { return as_type<uint>(uchar4(*(device const packed_uchar4*) p)); }
static inline uint2 tsg_ie_words2(device const uchar* p) { return as_type<uint2>(ushort4(*(device const packed_ushort4*) p)); }   // at an even address
static inline uint tsg_ie_even(uint seven) { return seven | ((popcount(seven) & 1) << 7); }   // the eight signs that seven bits stand for: an even number are set
// Four bytes, none of them 0, negated where a bit of `signs` is set.
static inline uint tsg_ie_signed(uint grid, uint signs)
{
    const uint one = (signs * 0x00204081u) & 0x01010101u;
    return (grid ^ (one * 255u)) + one;
}
static inline uint tsg_ie_less(uint codes, uint by) { return ((codes | 0x80808080u) - by) ^ 0x80808080u; }   // bytes below 128, less `by`'s

// The 32 inputs of group j of a unit as int8, four a word, and their scale (their halves' scales).
static inline float2 tsg_ie_group(device const uchar* u, ushort j, thread uint (&w)[8])
{
#if TSG_IE_FMT == 16
    const uint2 q = tsg_ie_words2(u + 2 + 8 * j);
    TSG_IE_UNROLL for (ushort l = 0; l < 4; ++l)
    {
        const uint2 g = ((constant uint2*) iq2xxs_grid)[(q.x >> (8 * l)) & 255];
        const uint s = tsg_ie_even((q.y >> (7 * l)) & 127);
        w[2 * l] = tsg_ie_signed(g.x, s & 15);
        w[2 * l + 1] = tsg_ie_signed(g.y, s >> 4);
    }
    return float2(float(*(device const half*) u) * 0.125f * float(2 * (q.y >> 28) + 1));
#elif TSG_IE_FMT == 17
    const uint2 q = tsg_ie_words2(u + 2 + 8 * j);
    TSG_IE_UNROLL for (ushort l = 0; l < 4; ++l)
    {
        const uint c = (q[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
        const uint2 g = ((constant uint2*) iq2xs_grid)[c & 511];
        const uint s = tsg_ie_even(c >> 9);
        w[2 * l] = tsg_ie_signed(g.x, s & 15);
        w[2 * l + 1] = tsg_ie_signed(g.y, s >> 4);
    }
    const uint b = u[66 + j];
    return float(*(device const half*) u) * 0.125f * float2(2 * uint2(b & 15, b >> 4) + 1);
#elif TSG_IE_FMT == 22
    const uint q = tsg_ie_word(u + 2 + 4 * j), sign = tsg_ie_word(u + 34 + 4 * j), high = u[66 + j], b = u[74 + j];
    TSG_IE_UNROLL for (ushort l = 0; l < 4; ++l)
    {
        const uint2 g = ((constant uint2*) iq2s_grid)[((q >> (8 * l)) & 255) | (((high >> (2 * l)) & 3) << 8)];
        const uint s = (sign >> (8 * l)) & 255;
        w[2 * l] = tsg_ie_signed(g.x, s & 15);
        w[2 * l + 1] = tsg_ie_signed(g.y, s >> 4);
    }
    return float(*(device const half*) u) * 0.125f * float2(2 * uint2(b & 15, b >> 4) + 1);
#elif TSG_IE_FMT == 19
    // d (2 s + 1) (g - 1 +- 1/8) = d (2 s + 1) / 8 (8 g - 8 +- 1)
    const uint q = tsg_ie_word(u + 2 + 4 * j), high = *(device const ushort*) (u + 34 + 2 * j), less = high & 0x8000 ? 0x09090909u : 0x07070707u;
    TSG_IE_UNROLL for (ushort l = 0; l < 4; ++l)
    {
        const uint g = iq1s_grid_gpu[((q >> (8 * l)) & 255) | (((high >> (3 * l)) & 7) << 8)];
        w[2 * l] = tsg_ie_less((g & 0x0F0F0F0Fu) << 3, less);
        w[2 * l + 1] = tsg_ie_less((g >> 1) & 0x78787878u, less);
    }
    return float2(float(*(device const half*) u) * 0.125f * float(2 * ((high >> 12) & 7) + 1));
#elif TSG_IE_FMT == 18
    const uint sign = tsg_ie_word(u + 66 + 4 * j);
    const uint2 q = tsg_ie_words2(u + 2 + 8 * j);
    TSG_IE_UNROLL for (ushort l = 0; l < 4; ++l)
    {
        const uint c = q[l >> 1] >> (16 * (l & 1)), s = tsg_ie_even((sign >> (7 * l)) & 127);
        w[2 * l] = tsg_ie_signed(iq3xxs_grid[c & 255], s & 15);
        w[2 * l + 1] = tsg_ie_signed(iq3xxs_grid[(c >> 8) & 255], s >> 4);
    }
    return float2(float(*(device const half*) u) * 0.25f * float(2 * (sign >> 28) + 1));
#elif TSG_IE_FMT == 21
    const uint sign = tsg_ie_word(u + 74 + 4 * j), high = u[66 + j];
    const uint2 q = tsg_ie_words2(u + 2 + 8 * j);
    TSG_IE_UNROLL for (ushort i = 0; i < 8; ++i)
        w[i] = tsg_ie_signed(iq3s_grid[((q[i >> 2] >> (8 * (i & 3))) & 255) | (((high >> i) & 1) << 8)], (sign >> (4 * i)) & 15);
    return float2(float(*(device const half*) u) * float(2 * ((u[106 + (j >> 1)] >> (4 * (j & 1))) & 15) + 1));
#elif TSG_IE_FMT == 11
    TSG_IE_UNROLL for (ushort i = 0; i < 8; ++i)
        w[i] = tsg_ie_less(((tsg_ie_word(u + 32 + 32 * (j >> 2) + 4 * i) >> (2 * (j & 3))) & 0x03030303u) | (((tsg_ie_word(u + 4 * i) >> j) & 0x01010101u) << 2), 0x04040404u);
    float2 s;
    TSG_IE_UNROLL for (ushort b = 0; b < 2; ++b)
    {
        const uint i = 2 * j + b, low = i < 8 ? u[96 + i] & 15 : u[88 + i] >> 4;
        s[b] = float(int(low | (((u[104 + (i & 3)] >> (2 * (i >> 2))) & 3) << 4)) - 32);
    }
    return s * float(*(device const half*) (u + 108));
#endif
}

constexpr constant auto kTsgIe32 = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr constant auto kTsgIe16 = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);

// What a tile reads its rows from.
struct TsgIeGathered   // rows of codes anywhere, by the entries: a pointer each (their places worked out in the loop took an eighth of a pass)
{
    device const uint* codes[4]; device const float* sizes[4];   // of lines f * 16 + 8 h + the lane's
    uint4 four(uint g, ushort f) const thread
    {
        uint4 r;
        TSG_IE_UNROLL for (ushort h = 0; h < 2; ++h) TSG_IE_UNROLL for (ushort p = 0; p < 2; ++p) r[p * 2 + h] = codes[f * 2 + h][g * 8 + p * 4];
        return r;
    }
    float4 scales(uint g, ushort f) const thread
    {
        float4 r = 0.0f;
        TSG_IE_UNROLL for (ushort i = 0; i < 4; ++i) if (i / 2 <= f) r[i] = sizes[i][g];
        return r;
    }
};
struct TsgIeTiled     // whole tiles, as the up products leave them
{
    device const uint4* codes; device const float4* sizes;   // from the lane's of the tile on
    uint4 four(uint g, ushort f) const thread { return codes[g * 64 + f * 32]; }
    float4 scales(uint g, ushort) const thread { return sizes[g * 8]; }
};

// Block b of 256 inputs, which the simdgroups have decoded, times a tile's rows, FRAGS halves of 16.
template <ushort FRAGS, typename Rows>
static inline void tsg_ie_block(thread const Rows& rows, uint b, threadgroup const uint4* codes, threadgroup const float* scales, ushort lane, thread float4 (&sums)[8])
{
    const ushort2 at = tsg_ie_lane(lane);
    matmul2d<TSG_IE_HALVES ? kTsgIe16 : kTsgIe32, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto dots = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
    for (ushort j = 0; j < 8; ++j)
    {
        const uint g = b * 8 + j;
        const float4 row = rows.scales(g, FRAGS - 1);
#if TSG_IE_HALVES
        uint4 four[2];
        TSG_IE_UNROLL for (ushort f = 0; f < FRAGS; ++f) four[f] = rows.four(g, f);
        TSG_IE_UNROLL for (ushort p = 0; p < 2; ++p)
        {
            const uint4 v = codes[(j * 32 + lane) * 2 + p];
            TSG_IE_UNROLL for (ushort c = 0; c < 4; ++c) { const char4 e = as_type<char4>(v[c]); TSG_IE_UNROLL for (ushort k = 0; k < 4; ++k) right[c * 4 + k] = e[k]; }
            const float4 c0 = *(threadgroup const float4*)(scales + (2 * j + p) * 32 + at.x), c1 = *(threadgroup const float4*)(scales + (2 * j + p) * 32 + 16 + at.x);
            TSG_IE_UNROLL for (ushort f = 0; f < FRAGS; ++f)
            {
                TSG_IE_UNROLL for (ushort h = 0; h < 2; ++h) { const char4 e = as_type<char4>(four[f][p * 2 + h]); TSG_IE_UNROLL for (ushort k = 0; k < 4; ++k) left[h * 4 + k] = e[k]; }
                op.run(left, right, dots);
                TSG_IE_UNROLL for (ushort i = 0; i < 4; ++i)
                    sums[f * 4 + i] = fma(float4(dots[i * 4], dots[i * 4 + 1], dots[i * 4 + 2], dots[i * 4 + 3]), (i < 2 ? c0 : c1) * row[2 * f + (i & 1)], sums[f * 4 + i]);
            }
        }
#else
        TSG_IE_UNROLL for (ushort p = 0; p < 2; ++p)
        {
            const uint4 v = codes[(j * 32 + lane) * 2 + p];
            TSG_IE_UNROLL for (ushort c = 0; c < 4; ++c) { const char4 e = as_type<char4>(v[c]); TSG_IE_UNROLL for (ushort k = 0; k < 4; ++k) right[p * 16 + c * 4 + k] = e[k]; }
        }
        const float4 c0 = *(threadgroup const float4*)(scales + j * 32 + at.x), c1 = *(threadgroup const float4*)(scales + j * 32 + 16 + at.x);
        TSG_IE_UNROLL for (ushort f = 0; f < FRAGS; ++f)
        {
            const uint4 four = rows.four(g, f);
            TSG_IE_UNROLL for (ushort q = 0; q < 4; ++q) { const char4 e = as_type<char4>(four[q]); TSG_IE_UNROLL for (ushort k = 0; k < 4; ++k) left[q * 4 + k] = e[k]; }
            op.run(left, right, dots);
            TSG_IE_UNROLL for (ushort i = 0; i < 4; ++i)
                sums[f * 4 + i] = fma(float4(dots[i * 4], dots[i * 4 + 1], dots[i * 4 + 2], dots[i * 4 + 3]), (i < 2 ? c0 : c1) * row[2 * f + (i & 1)], sums[f * 4 + i]);
        }
#endif
    }
}

// The products of a simdgroup's tile of a bundle, `rows_here` rows (none: it only decodes for the others), by the 32 matrix rows from `w` on.
template <typename Rows>
static inline void tsg_ie_sums(int rows_here, thread const Rows& rows, uint K, device const uchar* w, uint row_bytes, threadgroup uint4* codes, ushort sg, ushort lane, thread float4 (&sums)[8])
{
    threadgroup float* scales = (threadgroup float*)(codes + 512);
    TSG_IE_UNROLL for (ushort i = 0; i < 8; ++i) sums[i] = 0.0f;
    device const uchar* mine = w + ulong(lane) * row_bytes;
    // Which word of the shared codes a lane's column has for its inputs 4 q ..: the lane that multiplies by it, and its place there.
    ushort to[4];
    TSG_IE_UNROLL for (ushort q = 0; q < 4; ++q) to[q] = tsg_ie_lane_of(q, lane & 7) * 8 + (lane >> 3);
    for (uint b = 0; b < K / 256; ++b)
    {
        if (b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort j = sg; j < 8; j += TSG_IE_S)
        {
            uint v[8];
            const float2 s = tsg_ie_group(mine + b * TSG_IE_UB, j, v);
            threadgroup uint* o = (threadgroup uint*)(codes + j * 64);
            TSG_IE_UNROLL for (ushort q = 0; q < 8; ++q) o[to[q & 3] + (q & 4)] = v[q];
#if TSG_IE_HALVES
            scales[2 * j * 32 + lane] = s.x;
            scales[(2 * j + 1) * 32 + lane] = s.y;
#else
            scales[j * 32 + lane] = s.x;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // (Both barriers above are the same ones for every simdgroup of the threadgroup, whatever its rows: only the products differ.)
        if (rows_here > 16) tsg_ie_block<2>(rows, b, codes, scales, lane, sums);
        else if (rows_here > 0) tsg_ie_block<1>(rows, b, codes, scales, lane, sums);
    }
}

// The up products of a bundle's entries by 32 columns, their bounded squares, and those as the down product's codes: group col0 / 32 of its inputs.
// inner: [tile][F / 32][2][32] uint4 as TsgIeTiled reads them; inner_sizes [tile][F / 32][8] float4.
kernel void tsg_ie_up(constant TsgIeArgs& a [[buffer(0)]], device const uint* codes [[buffer(1)]], device const float* sizes [[buffer(2)]], device const uchar* w [[buffer(3)]],
                      device const TsgIeBundle* bundles [[buffer(4)]], device const int* entry [[buffer(5)]], device uint4* inner [[buffer(6)]], device float4* inner_sizes [[buffer(7)]],
                      threadgroup uint4* shared [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const TsgIeBundle t = bundles[tg.y];
    const int here = t.rows - 32 * sg;
    const ushort2 at = tsg_ie_lane(lane);
    TsgIeGathered rows;
    TSG_IE_UNROLL for (ushort i = 0; i < 4; ++i)
    {
        const ulong row = uint(entry[t.first + min(32 * int(sg) + 8 * i + at.y, t.rows - 1)]) / uint(a.routes);
        rows.codes[i] = codes + row * (a.H / 4) + at.x / 4;
        rows.sizes[i] = sizes + row * (a.H / 32);
    }
    float4 sums[8];
    tsg_ie_sums(here, rows, a.H, w + t.expert * a.up_expert + long(tg.x) * 32 * a.up_row, a.up_row, shared, sg, lane, sums);
    if (here <= 0) return;
    const float inverse_limit = 1.0f / a.limit;
    TSG_IE_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        // (Below 16 this tanh is right to 2e-7 and, of small values, to 3e-4 of them: a sixteenth of what rounding costs them. The precise one took a
        // tenth of the pass.)
        const float4 v = a.limit * fast::tanh(clamp(sums[i] * inverse_limit, 0.0f, 16.0f));
        sums[i] = v * v;
    }
    float4 peak;                                                     // of rows y, y + 8, y + 16, y + 24
    TSG_IE_UNROLL for (ushort r = 0; r < 4; ++r)
    {
        const float4 v = max(sums[(r >> 1) * 4 + (r & 1)], sums[(r >> 1) * 4 + 2 + (r & 1)]);
        peak[r] = max(max(v.x, v.y), max(v.z, v.w));
    }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    const float4 inverse = select(127.0f / peak, float4(0.0f), peak <= 0.0f);
    const ulong g = ulong(t.tile + sg) * (a.F / 32) + tg.x;
    TSG_IE_UNROLL for (ushort f = 0; f < 2; ++f)
    {
        uint4 four;
        TSG_IE_UNROLL for (ushort i = 0; i < 4; ++i) four[i] = as_type<uint>(char4(int4(rint(sums[f * 4 + i] * inverse[2 * f + (i & 1)]))));
        inner[(g * 2 + f) * 32 + lane] = four;
    }
    if (at.x == 0) inner_sizes[g * 8 + at.y] = peak / 127.0f;
}

static inline int tsg_ie_shift(float m) { return (m >= 0x1p-10f && m <= 32768.0f) || m == 0.0f || m > 3.4e38f ? 0 : max(ilogb(m) - 14, -100); }

// The down products, y[entry, n] as halves, 32 columns a power of two.
kernel void tsg_ie_down(constant TsgIeArgs& a [[buffer(0)]], device const uint4* inner [[buffer(1)]], device const float4* inner_sizes [[buffer(2)]], device const uchar* w [[buffer(3)]],
                        device const TsgIeBundle* bundles [[buffer(4)]], device const int* entry [[buffer(5)]], device half* y [[buffer(6)]], device char* powers [[buffer(7)]],
                        threadgroup uint4* shared [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const TsgIeBundle t = bundles[tg.x];
    const int here = t.rows - 32 * sg;
    const ushort2 at = tsg_ie_lane(lane);
    const ulong g = ulong(t.tile + sg) * (a.F / 32);
    TsgIeTiled rows;
    rows.codes = inner + g * 64 + lane; rows.sizes = inner_sizes + g * 8 + at.y;
    float4 sums[8];
    tsg_ie_sums(here, rows, a.F, w + t.expert * a.down_expert + long(tg.y) * 32 * a.down_row, a.down_row, shared, sg, lane, sums);
    if (here <= 0) return;
    float4 peak;
    TSG_IE_UNROLL for (ushort r = 0; r < 4; ++r)
    {
        const float4 v = max(fabs(sums[(r >> 1) * 4 + (r & 1)]), fabs(sums[(r >> 1) * 4 + 2 + (r & 1)]));
        peak[r] = max(max(v.x, v.y), max(v.z, v.w));
    }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    TSG_IE_UNROLL for (ushort r = 0; r < 4; ++r)
    {
        const int row = 8 * r + at.y;
        if (row >= here) continue;
        const int shift = tsg_ie_shift(peak[r]);
        const float by = shift != 0 ? ldexp(1.0f, -shift) : 1.0f;
        const long to = entry[t.first + 32 * sg + row];
        device half* o = y + to * a.H + long(tg.y) * 32 + at.x;
        const ushort i = (r >> 1) * 4 + (r & 1);
        *(device half4*) o = half4(sums[i] * by);
        *(device half4*) (o + 16) = half4(sums[i + 2] * by);
        if ((lane & 9) == 0) powers[to * (a.H / 32) + tg.y] = char(shift);
    }
}
#endif
