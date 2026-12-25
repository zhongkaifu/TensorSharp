// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt step's routed experts on the Metal 4 tensor API (the M5 GPU's neural accelerators): tsg_metal_prompt_experts.mm. The step's
// entries, (row, route) pairs, are sorted by expert and cut into tiles of up to 32 entries of one expert by 32 columns, one
// simdgroup's work each. Its lanes decode the expert's block-quantized weights straight into matmul2d's cooperative right operand
// and load the entries' rows into its left one: nothing goes through threadgroup memory but the scales of eight groups of inputs at
// a time, and no simdgroup waits for another. (Staged in threadgroup memory, as ggml-metal stages both operands for its four
// simdgroups, the same products took 1.4 to 1.6 times as long on an M5 Pro; tiles of 64 entries spilled the registers.) Tiles of one
// simdgroup, weights decoded into a cooperative operand with their codes in the low bits of halves, and experts tiled by expert
// follow Splash (tsm/NOTICE.md; none of its code was taken). The kernels are TensorSharp's own and read the GGUF's blocks as they lie.
//
// The arithmetic is that of the ggml-metal kernels they replace (kernels/mul_mm_tensor.metal's expert product, the GLU,
// kernel_moe_reduce_f32's weighted sum): each weight is ggml's dequantized F32 value rounded once to half, a row's values are
// rounded to halves, the sums are F32 over 32 inputs at a time in the inputs' order, and every step after them rounds as ggml's
// does. The results are the same bits, with two exceptions. ggml-metal decodes Q4_K with a scale it rounds to half first, which
// loses bits (relative error 4e-3 to 7e-3 of a layer's output; 3e-4 to 5e-4 here). And values that a half does not hold with all
// its bits are divided by a power of two before they are rounded, and their products multiplied back: a row x whose largest value lies
// outside [2^-4, 2^15], and a route's activation(gate x) * (up x) where it passes 2^15 or its row lies below 2^-4 (its size is about the
// square of the row's). ggml-metal's halves become infinities there, or lose their bits.
//
// Compiled once a weight format (TSG_PE_FMT: the ggml type's number; 0: the kernels that read no weights), with the tensor-API
// prelude (tsm/tsm_embed.cmake -DMPP=1).

#ifndef TSG_PE_FMT
#define TSG_PE_FMT 0
#endif

// One step's routed experts: `routes` entries a row, entry i = row * routes + slot.
struct TsgPeArgs
{
    long gate_expert, down_expert;   // bytes an expert, of the gate's (and up's) and the down stack
    int H, F;                        // the experts' outer and inner width
    int T, routes, experts;
    int gate_row, down_row;          // bytes a row of those stacks
    int ids_ld;                      // ids between rows
    int activation;                  // 0 silu(gate) * up, 1 gelu(gate) * up (ggml's tanh form)
    float limit;                     // a clamped SwiGLU's (0: none)
    int again;                       // tsg_pe_gated's second pass
    int pad;
};

// A tile: up to 32 entries of one expert, `first` its first place in the sorted entries.
struct TsgPeTile { int expert, first, rows; };

// The power of two that values whose largest is m are divided by before they become halves: 0 while m lies in [2^-4, 2^15] or is an
// infinity; outside, the one that brings it to [2^14, 2^15).
static inline int tsg_pe_shift(float m)
{
    return (m >= 0.0625f && m <= 32768.0f) || m == 0.0f || m > 3.4e38f ? 0 : max(ilogb(m) - 14, -100);
}

#if TSG_PE_FMT == 0

constant constexpr int TSG_PE_ROWS = 32, TSG_PE_BLOCK = 1024;   // entries a tile, and those a threadgroup of the plan counts

// Row t of x as halves, and what its products are multiplied by (1, or the power of two it was divided by). One threadgroup of 256 a row.
kernel void tsg_pe_half_rows(constant TsgPeArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device half* h [[buffer(2)]],
                             device float* scale [[buffer(3)]], uint t [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    device const float* row = x + long(t) * a.H;
    float m = 0.0f;
    for (int e = tid; e < a.H; e += 256) m = fmax(m, fabs(row[e]));
    m = simd_max(m);
    if (lane == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 8; ++i) m = fmax(m, part[i]);
    const int shift = tsg_pe_shift(m);
    if (tid == 0) scale[t] = ldexp(1.0f, shift);
    device half* o = h + long(t) * a.H;
    if (shift == 0) for (int e = tid; e < a.H; e += 256) o[e] = half(row[e]);
    else { const float down = ldexp(1.0f, -shift); for (int e = tid; e < a.H; e += 256) o[e] = half(row[e] * down); }
}

// ---- the plan of a step's routes: the entries sorted by expert (in their own order within one), cut into tiles

kernel void tsg_pe_count(constant TsgPeArgs& a [[buffer(0)]], device const int* ids [[buffer(1)]], device uint* counts [[buffer(2)]],
                         uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint n[TSG_PE_BLOCK];
    for (int e = tid; e < a.experts; e += TSG_PE_BLOCK) atomic_store_explicit(&n[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int i = int(tg) * TSG_PE_BLOCK + tid;
    if (i < a.T * a.routes) atomic_fetch_add_explicit(&n[ids[long(i / a.routes) * a.ids_ld + i % a.routes]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < a.experts; e += TSG_PE_BLOCK) counts[long(tg) * a.experts + e] = atomic_load_explicit(&n[e], memory_order_relaxed);
}

// One threadgroup of 1,024 threads, a thread an expert: counts[block][e] becomes the place of the block's first entry of e, and the
// tiles are listed with the grids of the passes over them.
kernel void tsg_pe_tiles(constant TsgPeArgs& a [[buffer(0)]], device uint* counts [[buffer(1)]], device TsgPeTile* tiles [[buffer(2)]],
                         device uint* grids [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup uint2 before[32];
    const int blocks = (a.T * a.routes + TSG_PE_BLOCK - 1) / TSG_PE_BLOCK, e = tid;
    uint rows = 0;
    if (e < a.experts) for (int b = 0; b < blocks; ++b) rows += counts[long(b) * a.experts + e];
    const uint n = (rows + TSG_PE_ROWS - 1) / TSG_PE_ROWS;
    uint first = simd_prefix_exclusive_sum(rows), tile = simd_prefix_exclusive_sum(n);
    if (lane == 31) before[sg] = uint2(first + rows, tile + n);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < int(sg); ++i) { first += before[i].x; tile += before[i].y; }
    if (e < a.experts)
    {
        for (uint k = 0; k < n; ++k) tiles[tile + k] = TsgPeTile{ e, int(first) + int(k) * TSG_PE_ROWS, min(TSG_PE_ROWS, int(rows) - int(k) * TSG_PE_ROWS) };
        uint at = first;
        for (int b = 0; b < blocks; ++b) { const uint c = counts[long(b) * a.experts + e]; counts[long(b) * a.experts + e] = at; at += c; }
    }
    if (tid == 1023)
    {
        // indirect grids: (tiles, columns of the gate and up / 32), (tiles, columns of the down product / 64), and the first again for
        // tsg_pe_gated's second pass, empty until the first one asks for it
        grids[0] = tile + n; grids[1] = uint(a.F + 31) / 32; grids[2] = 1;
        grids[3] = tile + n; grids[4] = uint(a.H + 63) / 64; grids[5] = 1;
        grids[6] = 0; grids[7] = grids[1]; grids[8] = 1;
    }
}

kernel void tsg_pe_sort(constant TsgPeArgs& a [[buffer(0)]], device const int* ids [[buffer(1)]], device const uint* counts [[buffer(2)]],
                        device int* entry [[buffer(3)]], device uint* peak [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup short id[TSG_PE_BLOCK];
    const int i = int(tg) * TSG_PE_BLOCK + tid, all = a.T * a.routes;
    const short e = i < all ? short(ids[long(i / a.routes) * a.ids_ld + i % a.routes]) : short(-1);
    id[tid] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < 0) return;
    uint rank = 0;
    for (int j = 0; j < int(tid); ++j) rank += id[j] == e;
    const uint place = counts[long(tg) * a.experts + e] + rank;
    entry[place] = i;
    peak[place] = 0;
}

// A row's routes, each times its weight, added in their order with one rounding a route: ggml-metal's kernel_moe_reduce_f32.
kernel void tsg_pe_sum(constant TsgPeArgs& a [[buffer(0)]], device const float4* y [[buffer(1)]], device const float* weight [[buffer(2)]],
                       device float4* out [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const long width = a.H / 4, entry = long(at.y) * a.routes;
    float4 s = 0.0f;
    for (int k = 0; k < a.routes; ++k) s = fma(y[(entry + k) * width + at.x], float4(weight[entry + k]), s);
    out[long(at.y) * width + at.x] = s;
}

#else

constant constexpr int TSG_PE_KS = 32, TSG_PE_C = 32, TSG_PE_FR = 16;   // inputs a step, columns a simdgroup, rows a fragment of a tile

// 4 bytes at an even address, where a Q8_0, Q4_0 or Q6_K block may start.
static inline uint tsg_pe_load4(device const uchar* p)
{
#if TSG_PE_FMT == 12 || TSG_PE_FMT == 13
    return *(device const uint*) p;   // blocks of 144 and 176 bytes
#else
    return as_type<uint>(ushort2(*(device const packed_ushort2*) p));
#endif
}

// Four unsigned byte codes as ggml's values s * code + m, rounded once to half. A code in the low bits of a half is code * 2^-24
// exactly, so two masks make four halves of the four codes, and s holds the scale times 2^24. The product and the sum are exact
// in F32 (at most 24 bits) before the rounding.
static inline half4 tsg_pe_four(uint codes, float s, float m)
{
    const half2 a = as_type<half2>(codes & 0x00FF00FFu), b = as_type<half2>((codes >> 8) & 0x00FF00FFu);
    return half4(fma(float4(a.x, b.x, a.y, b.y), float4(s), float4(m)));
}

#if TSG_PE_FMT == 12 || TSG_PE_FMT == 13
// The scale (times 2^24) and offset of groups of 32 inputs j of a K-quant block, from its header {half d, dmin; uchar scales[12]}.
static inline float2 tsg_pe_scale_min(uint4 h, uint j)
{
    const half2 dm = as_type<half2>(h.x);
    const uint k = 8 * (j & 3);
    uint s, m;
    if (j < 4) { s = (h.y >> k) & 63; m = (h.z >> k) & 63; }
    else
    {
        const uint n = h.w >> k;
        s = (n & 15) | (((h.y >> (k + 6)) & 3) << 4);
        m = ((n >> 4) & 15) | (((h.z >> (k + 6)) & 3) << 4);
    }
    return float2(float(dm.x) * float(s) * 0x1p24f, -(float(dm.y) * float(m)));
}
#endif

// The gate's and up's products as ggml's GLU kernels combine them (kernels/unary.metal).
static inline float4 tsg_pe_gated(float4 g, float4 u, int activation, float limit)
{
    if (limit > 0.0f) { g = min(g, limit); u = clamp(u, -limit, limit); }
    if (activation == 1) return 0.5f * g * (1.0f + precise::tanh(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
    return g / (1.0f + exp(-g)) * u;
}

// A tile is two fragments of 16 rows by 32 columns.
constexpr constant auto tsg_pe_tile_mm = matmul2d_descriptor(TSG_PE_FR, TSG_PE_C, TSG_PE_KS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef float TsgPeSums[2][16];

// What a lane holds of its four columns' codes: words of four inputs, [column][0: inputs x0.., 1: inputs 16 + x0..].
struct TsgPeWords { uint w[8]; };
static inline TsgPeWords tsg_pe_words(thread device const uchar* (&col)[4], int at)
{
    TsgPeWords r;
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
    {
        r.w[2 * c] = tsg_pe_load4(col[c] + at);
        r.w[2 * c + 1] = TSG_PE_FMT == 2 ? r.w[2 * c] : tsg_pe_load4(col[c] + at + 16);   // a Q4_0 byte holds inputs i and 16 + i
    }
    return r;
}

// A unit is 256 inputs, eight groups; its header holds the groups' scales. `groups`: those left of the row from the unit on.
#if TSG_PE_FMT == 8 || TSG_PE_FMT == 2
constant constexpr int TSG_PE_BLOCK32 = TSG_PE_FMT == 8 ? 34 : 18, TSG_PE_UB = 8 * TSG_PE_BLOCK32;   // blocks of 32: a unit may be cut short
struct TsgPeHeader { half d[8]; };
static inline TsgPeHeader tsg_pe_header(device const uchar* u, int groups)
{
    TsgPeHeader h;
#pragma unroll
    for (ushort j = 0; j < 8; ++j) h.d[j] = *(device const half*) (u + TSG_PE_BLOCK32 * min(int(j), groups - 1));
    return h;
}
static inline float2 tsg_pe_scales(thread const TsgPeHeader& h, ushort j)
{
    const float d = float(h.d[j]);
    return float2(d * 0x1p24f, (TSG_PE_FMT == 8 ? -128.0f : -8.0f) * d);
}
#elif TSG_PE_FMT == 12 || TSG_PE_FMT == 13
constant constexpr int TSG_PE_UB = TSG_PE_FMT == 12 ? 144 : 176, TSG_PE_CODES = TSG_PE_FMT == 12 ? 16 : 48;
struct TsgPeHeader { uint4 h; };
static inline TsgPeHeader tsg_pe_header(device const uchar* u, int) { return TsgPeHeader{ uint4(*(device const packed_uint4*) u) }; }
static inline float2 tsg_pe_scales(thread const TsgPeHeader& h, ushort j) { return tsg_pe_scale_min(h.h, j); }
#elif TSG_PE_FMT == 14
constant constexpr int TSG_PE_UB = 210;
struct TsgPeHeader { ushort4 s[2]; half d; };
static inline TsgPeHeader tsg_pe_header(device const uchar* u, int)
{
    TsgPeHeader h;
    h.s[0] = ushort4(*(device const packed_ushort4*) (u + 192));
    h.s[1] = ushort4(*(device const packed_ushort4*) (u + 200));
    h.d = *(device const half*) (u + 208);
    return h;
}
static inline float2 tsg_pe_scales(thread const TsgPeHeader& h, ushort j)   // of a group's two halves
{
    return float2(as_type<char2>(ushort(h.s[j >> 2][j & 3]))) * float(h.d) * 0x1p24f;
}
#endif

// The sums over K of a tile's live entries by the 32 weight rows from rows0; lane l's elements as matmul2d lays the destination out.
// src: the lane's four inputs of each quad of the left operand at step 0, the first fragment's then the second's.
static inline void tsg_pe_tile_sums(thread device const half* (&src)[8], int K, bool two, device const uchar* rows0, int row_bytes,
                                    threadgroup float2* scales, ushort lane, thread TsgPeSums& out)
{
    constexpr int KS = TSG_PE_KS, UB = TSG_PE_UB;
    matmul2d<tsg_pe_tile_mm, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto s0 = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>(), s1 = s0;
#pragma unroll
    for (ushort i = 0; i < 16; ++i) { s0[i] = 0.0f; s1[i] = 0.0f; }
    // Element 16 b + 4 c + e of the right operand is input 16 b + x0 + e of column c0 + 8 c.
    const auto r0 = r.get_multidimensional_index(ushort(0));
    const ushort x0 = r0[0], c0 = r0[1];
    device const uchar* col[4];
#pragma unroll
    for (ushort c = 0; c < 4; ++c) col[c] = rows0 + long(c0 + 8 * c) * row_bytes + x0;
    device const uchar* own = rows0 + long(lane) * row_bytes;
    const int groups = K / KS, units = (groups + 7) / 8;
    TsgPeHeader head = tsg_pe_header(own, groups);
#if TSG_PE_FMT == 8 || TSG_PE_FMT == 2
    TsgPeWords next = tsg_pe_words(col, 2);
#elif TSG_PE_FMT == 12 || TSG_PE_FMT == 13
    TsgPeWords next = tsg_pe_words(col, TSG_PE_CODES), codes;
#if TSG_PE_FMT == 13
    TsgPeWords high = tsg_pe_words(col, 16);
#endif
#else
    TsgPeWords even = tsg_pe_words(col, 0), odd = tsg_pe_words(col, 32), high = tsg_pe_words(col, 128);
#endif
    for (int u = 0; u < units; ++u)
    {
        simdgroup_barrier(mem_flags::mem_threadgroup);   // the last groups have read what this overwrites
#pragma unroll
        for (ushort j = 0; j < 8; ++j) scales[32 * j + lane] = tsg_pe_scales(head, j);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (ushort j = 0; j < 8; ++j)
        {
            const int at = u * UB;   // the lanes' codes are loaded a group or more ahead of their use
#if TSG_PE_FMT == 8 || TSG_PE_FMT == 2
            if (u * 8 + j >= groups) break;
            const TsgPeWords codes = next;
            if (u * 8 + j + 1 < groups) next = tsg_pe_words(col, at + TSG_PE_BLOCK32 * (j + 1) + 2);
#elif TSG_PE_FMT == 12 || TSG_PE_FMT == 13
            if ((j & 1) == 0)
            {
                codes = next;
                if (j < 6) next = tsg_pe_words(col, at + TSG_PE_CODES + 16 * j + 32);
                else if (u + 1 < units) next = tsg_pe_words(col, at + UB + TSG_PE_CODES);
            }
#endif
            if (j == 4 && u + 1 < units) head = tsg_pe_header(own + at + UB, groups - 8 * (u + 1));
#pragma unroll
            for (ushort c = 0; c < 4; ++c)
            {
                const float2 k = scales[32 * j + c0 + 8 * c];
#pragma unroll
                for (ushort b = 0; b < 2; ++b)
                {
                    const ushort q = 2 * c + b;
#if TSG_PE_FMT == 8
                    const half4 v = tsg_pe_four(codes.w[q] ^ 0x80808080u, k.x, k.y);
#elif TSG_PE_FMT == 2
                    const half4 v = tsg_pe_four((b ? codes.w[q] >> 4 : codes.w[q]) & 0x0F0F0F0Fu, k.x, k.y);
#elif TSG_PE_FMT == 12
                    const half4 v = tsg_pe_four((j & 1 ? codes.w[q] >> 4 : codes.w[q]) & 0x0F0F0F0Fu, k.x, k.y);
#elif TSG_PE_FMT == 13
                    const half4 v = tsg_pe_four(((j & 1 ? codes.w[q] >> 4 : codes.w[q]) & 0x0F0F0F0Fu)
                                                | (((high.w[q] >> j) & 0x01010101u) << 4), k.x, k.y);
#else
                    const ushort part = j & 3;
                    const uint low = part & 1 ? odd.w[q] : even.w[q];
                    const uint up = part == 0 ? high.w[q] << 4 : part == 1 ? high.w[q] << 2 : part == 2 ? high.w[q] : high.w[q] >> 2;
                    const float s = b ? k.y : k.x;
                    const half4 v = tsg_pe_four(((part & 2 ? low >> 4 : low) & 0x0F0F0F0Fu) | (up & 0x30303030u), s, s * (-32.0f * 0x1p-24f));
#endif
#pragma unroll
                    for (ushort e = 0; e < 4; ++e) r[ushort(16 * b + 4 * c + e)] = v[e];
                }
            }
#if TSG_PE_FMT == 13
            if (j == 7 && u + 1 < units) high = tsg_pe_words(col, at + UB + 16);
#elif TSG_PE_FMT == 14
            // each set of words is loaded again as soon as it is used up
            const int half_block = j < 4 ? at + 64 : at + UB, half_high = j < 4 ? at + 160 : at + UB + 128;
            if (j < 4 || u + 1 < units)
            {
                if ((j & 3) == 2) even = tsg_pe_words(col, half_block);
                if ((j & 3) == 3) { odd = tsg_pe_words(col, half_block + 32); high = tsg_pe_words(col, half_high); }
            }
#endif
            // Both fragments' rows are loaded before the first product, which hides the second's wait (a quarter of the pass).
            const int step = (u * 8 + j) * KS;
            half4 rows[8];
#pragma unroll
            for (ushort i = 0; i < 8; ++i) rows[i] = *(device const half4*) (src[i] + step);
#pragma unroll
            for (ushort i = 0; i < 16; ++i) l[i] = rows[i >> 2][i & 3];
            op.run(l, r, s0);
            if (two)
            {
#pragma unroll
                for (ushort i = 0; i < 16; ++i) l[i] = rows[4 + (i >> 2)][i & 3];
                op.run(l, r, s1);
            }
        }
    }
#pragma unroll
    for (ushort i = 0; i < 16; ++i) { out[0][i] = s0[i]; out[1][i] = s1[i]; }
}

// Element i of a lane's sums: its column and its row within the fragment; quad i of a lane's left operand: its first input and row.
static inline ushort2 tsg_pe_sum_at(ushort lane, ushort i)
{
    matmul2d<tsg_pe_tile_mm, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto s = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const auto at = s.get_multidimensional_index(i);
    return ushort2(at[0], at[1]);
}
static inline float4 tsg_pe_quad(thread const TsgPeSums& s, ushort i)   // sums 4 i .. 4 i + 3: four columns of one row
{
    const ushort f = i >> 2, e = 4 * (i & 3);
    return float4(s[f][e], s[f][e + 1], s[f][e + 2], s[f][e + 3]);
}
static inline ushort2 tsg_pe_quad_at(ushort lane, ushort i)
{
    matmul2d<tsg_pe_tile_mm, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    const auto at = l.get_multidimensional_index(ushort(4 * i));
    return ushort2(at[0], at[1]);
}

// The experts' gate and up products and the activation between them for every entry, kept as the half rows the down products read:
// h[p, n] for the entry at place p of the sorted entries. Simdgroup 0 the gate and simdgroup 1 the up product of the same 32
// columns. Grid (tiles, F / 32), 64 threads.
// Where an entry's values pass 2^15, or come from a row that was scaled up, the pass leaves the largest of them in peak[p] and a grid
// for a second pass over the tiles, which rounds these entries' values again, divided as tsg_pe_shift(peak[p]) has it.
kernel void tsg_pe_gated(constant TsgPeArgs& a [[buffer(0)]], device const half* x [[buffer(1)]], device const float* scale [[buffer(2)]],
                         device const uchar* gate [[buffer(3)]], device const uchar* up [[buffer(4)]], device const TsgPeTile* tiles [[buffer(5)]],
                         device const int* entry [[buffer(6)]], device half* h [[buffer(7)]], device atomic_uint* peak [[buffer(8)]],
                         device atomic_uint* grids [[buffer(9)]], threadgroup float2* scales [[threadgroup(0)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]])
{
    const TsgPeTile t = tiles[tg.x];
    const int col0 = int(tg.y) * TSG_PE_C;
    if (a.again && !simd_any(int(lane) < t.rows && atomic_load_explicit(&peak[t.first + min(int(lane), t.rows - 1)], memory_order_relaxed) != 0)) return;
    device const half* src[8];
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_quad_at(lane, i & 3);
        src[i] = x + long(entry[t.first + min((i >> 2) * TSG_PE_FR + at.y, t.rows - 1)] / a.routes) * a.H + at.x;
    }
    TsgPeSums sums;
    tsg_pe_tile_sums(src, a.H, t.rows > TSG_PE_FR, (sg == 0 ? gate : up) + t.expert * a.gate_expert + long(col0) * a.gate_row, a.gate_row,
                     scales + sg * 256, lane, sums);
    threadgroup float4* gates = (threadgroup float4*) scales;   // [32][32 / 4]: the scales are done with
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0)
    {
#pragma unroll
        for (ushort i = 0; i < 8; ++i)
        {
            const ushort2 at = tsg_pe_sum_at(lane, 4 * (i & 3));
            gates[(((i >> 2) * TSG_PE_FR + at.y) * TSG_PE_C + at.x) / 4] = tsg_pe_quad(sums, i);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 1) return;
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_sum_at(lane, 4 * (i & 3));
        const int row = (i >> 2) * TSG_PE_FR + at.y;
        if (row >= t.rows) continue;
        const int p = t.first + row;
        const float k = scale[entry[p] / a.routes];
        const float4 v = tsg_pe_gated(gates[(row * TSG_PE_C + at.x) / 4] * k, tsg_pe_quad(sums, i) * k, a.activation, a.limit);
        device half4* kept = (device half4*) (h + long(p) * a.F + col0 + at.x);
        if (a.again)
        {
            const uint largest = atomic_load_explicit(&peak[p], memory_order_relaxed);
            if (largest != 0) *kept = half4(v * ldexp(1.0f, -tsg_pe_shift(as_type<float>(largest))));
            continue;
        }
        *kept = half4(v);
        const float2 m = max(fabs(v.xy), fabs(v.zw));
        const float largest = max(m.x, m.y);
        if (largest > 32768.0f || k < 1.0f)
        {
            atomic_fetch_max_explicit(&peak[p], as_type<uint>(largest), memory_order_relaxed);
            atomic_store_explicit(&grids[6], atomic_load_explicit(&grids[0], memory_order_relaxed), memory_order_relaxed);
        }
    }
}

// The down products of every entry: y[entry, n]. Grid (tiles, H / 64), 64 threads.
kernel void tsg_pe_down(constant TsgPeArgs& a [[buffer(0)]], device const half* h [[buffer(1)]], device const uchar* down [[buffer(2)]],
                        device const TsgPeTile* tiles [[buffer(3)]], device const int* entry [[buffer(4)]], device const uint* peak [[buffer(5)]],
                        device float* y [[buffer(6)]], threadgroup float2* scales [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    const TsgPeTile t = tiles[tg.x];
    const int col0 = int(tg.y) * 2 * TSG_PE_C + sg * TSG_PE_C;
    device const half* src[8];
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_quad_at(lane, i & 3);
        src[i] = h + long(t.first + min((i >> 2) * TSG_PE_FR + at.y, t.rows - 1)) * a.F + at.x;
    }
    TsgPeSums sums;
    tsg_pe_tile_sums(src, a.F, t.rows > TSG_PE_FR, down + t.expert * a.down_expert + long(col0) * a.down_row, a.down_row,
                     scales + sg * 256, lane, sums);
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_sum_at(lane, 4 * (i & 3));
        const int row = (i >> 2) * TSG_PE_FR + at.y;
        if (row >= t.rows) continue;
        const uint largest = peak[t.first + row];
        float4 v = tsg_pe_quad(sums, i);
        if (largest != 0) v *= ldexp(1.0f, tsg_pe_shift(as_type<float>(largest)));
        *(device float4*) (y + long(entry[t.first + row]) * a.H + col0 + at.x) = v;
    }
}
#endif
