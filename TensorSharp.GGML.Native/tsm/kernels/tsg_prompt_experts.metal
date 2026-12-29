// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt step's routed experts on the Metal 4 tensor API (the M5 GPU's neural accelerators): tsg_metal_prompt_experts.mm. The step's
// entries, (row, route) pairs, are sorted by expert and cut into tiles of up to 32 entries of one expert by 32 columns, one
// simdgroup's work each. Its lanes decode the expert's block-quantized weights straight into matmul2d's cooperative right operand
// and load the entries' rows into its left one: nothing goes through threadgroup memory but the scales of eight groups of inputs at
// a time, and no simdgroup waits for another. (Staged in threadgroup memory, as ggml-metal stages both operands for its four
// simdgroups, the same products took 1.4 to 1.6 times as long on an M5 Pro; tiles of 64 entries spilled the registers.)
//
// A tile's rows are one or two fragments of 16. Tiles of one fragment, most of a short prompt's, have a walk over the inputs of their
// own: the compiler flattens a condition around matmul2d's run inside the loop, and every tile pays for two. And the walk stays a
// rolled loop: unrolled over the eight groups of a block it took two-fragment tiles twice as long.
//
// The tiles are listed in their experts' order, whatever their size, and run in that order: the tiles of one expert share one read of
// its weights. In two lists by size, where they were read again, steps of 160 to 1,340 rows took 4 to 8 % longer on an M5 Pro.
//
// Tiles of one simdgroup, weights decoded into a cooperative operand with their codes in the low bits of halves, and experts tiled by
// expert follow Splash (tsm/NOTICE.md; none of its code was taken). The kernels are TensorSharp's own and read the GGUF's blocks as they lie.
//
// The arithmetic is that of the ggml-metal kernels they replace (kernels/mul_mm_tensor.metal's expert product, the GLU,
// kernel_moe_reduce_f32's weighted sum), with one more rounding: each weight is ggml's dequantized F32 value rounded once to half, a
// row's values are rounded to halves, the sums are F32 over 32 inputs at a time in the inputs' order, and the routes' down products
// stay halves until their weighted sum, which reads half the bytes so. Against sums in F64 a layer's result is off by 5.0e-4 to
// 5.8e-4 of its size, ggml-metal's by 4.7e-4 to 5.3e-4, or by 2e-3 to 7e-3 with Q4_K, whose scale ggml-metal rounds to half first.
//
// Values that a half does not hold with all its bits are divided by a power of two before they are rounded, and what comes of them is
// multiplied back: a row x whose largest value lies outside [2^-4, 2^15], a route's activation(gate x) * (up x) where it passes 2^15
// or its row lies below 2^-4 (its size is about the square of the row's), and 32 columns of a down product outside [2^-10, 2^15].
// ggml-metal's halves become infinities there, or lose their bits.
//
// Experts of one projection under a clamped squared ReLU, relu(limit tanh(u / limit))^2 (Mistral 5's), have tsg_pe_squared for tsg_pe_gated.
//
// A dense Q8_0 shared expert joins the same passes (tsg_step_rows.metal's kernels), as in Splash: its gate and up products beside the
// routed ones, its down product beside theirs, and its rows in the sum. Apart it is five dispatches more, two of them behind barriers.
//
// Compiled once a weight format (TSG_PE_FMT: the ggml type's number; 0: the kernels that read no weights), with the tensor-API
// prelude and ggml-common.h, whose grids the i-quants index (tsm/tsm_embed.cmake -DMPP=1).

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
    int activation;                  // 0 silu(gate) * up, 1 gelu(gate) * up (ggml's tanh form), 2 relu(limit tanh(up / limit))^2
    float limit;                     // a clamped SwiGLU's (0: none), or the squared ReLU's
    int again;                       // tsg_pe_gated's second pass
    int shared;                      // the shared expert's inner width, 0: none (its products: tsg_step_rows.metal)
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

constant constexpr int TSG_PE_ROWS = 32;                            // the entries of a tile
constant constexpr int TSG_PE_BLOCK = 256, TSG_PE_EXPERTS = 1024;   // the entries a threadgroup counts, and the experts at most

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
    threadgroup atomic_uint n[TSG_PE_EXPERTS];
    for (int e = tid; e < a.experts; e += TSG_PE_BLOCK) atomic_store_explicit(&n[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int i = int(tg) * TSG_PE_BLOCK + tid;
    if (i < a.T * a.routes) atomic_fetch_add_explicit(&n[ids[long(i / a.routes) * a.ids_ld + i % a.routes]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < a.experts; e += TSG_PE_BLOCK) counts[long(tg) * a.experts + e] = atomic_load_explicit(&n[e], memory_order_relaxed);
}

// One threadgroup of 1,024 threads, a thread an expert: counts[block][e] becomes the place of the block's first entry of e, and the
// tiles are listed in the experts' order, with the grids of the passes over them.
kernel void tsg_pe_tiles(constant TsgPeArgs& a [[buffer(0)]], device uint* counts [[buffer(1)]], device TsgPeTile* tiles [[buffer(2)]],
                         device uint* grids [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup uint2 before[TSG_PE_EXPERTS / 32];
    const int blocks = (a.T * a.routes + TSG_PE_BLOCK - 1) / TSG_PE_BLOCK, e = tid;
    uint rows = 0;
    if (e < a.experts) for (int b = 0; b < blocks; ++b) rows += counts[long(b) * a.experts + e];
    const uint2 n = uint2(rows, (rows + TSG_PE_ROWS - 1) / TSG_PE_ROWS);
    uint2 at = simd_prefix_exclusive_sum(n);   // entries, tiles
    if (lane == 31) before[sg] = at + n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < int(sg); ++i) at += before[i];
    if (e < a.experts)
    {
        for (uint k = 0; k < n.y; ++k) tiles[at.y + k] = TsgPeTile{ e, int(at.x + k * TSG_PE_ROWS), min(TSG_PE_ROWS, int(rows - k * TSG_PE_ROWS)) };
        uint first = at.x;
        for (int b = 0; b < blocks; ++b) { const uint c = counts[long(b) * a.experts + e]; counts[long(b) * a.experts + e] = first; first += c; }
    }
    if (tid == TSG_PE_EXPERTS - 1)
    {
        // The passes' indirect grids: (columns of the gate and up / 32, tiles), of one projection (columns / 64, tiles); (tiles, columns of
        // the down product / 64), and the first again for tsg_pe_gated's second pass, empty until the first one asks for it. (Each pass
        // took less time in its own order.)
        at += n;
        grids[0] = a.activation == 2 ? uint(a.F + 63) / 64 : uint(a.F + 31) / 32; grids[1] = at.y; grids[2] = 1;
        grids[3] = at.y; grids[4] = uint(a.H + 63) / 64; grids[5] = 1;
        grids[6] = grids[0]; grids[7] = 0; grids[8] = 1;
        grids[9] = uint(a.T + 31) / 32; grids[10] = 0; grids[11] = 1;   // the same for the shared expert's (rows / 32, columns / 32)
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

// Each row's share of the shared expert, sigmoid(x . w), with its rows' peaks and scales as tsg_rows_gated_q8 wants to find them.
// One simdgroup a row.
kernel void tsg_pe_share(constant TsgPeArgs& a [[buffer(0)]], device const half* x [[buffer(1)]], device const float* scale [[buffer(2)]],
                         device const float* w [[buffer(3)]], device float* share [[buffer(4)]], device uint* peak [[buffer(5)]],
                         device float* unit [[buffer(6)]], uint t [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    device const half* row = x + long(t) * a.H;
    float s = 0.0f;
    for (int e = 4 * lane; e < a.H; e += 128) s += dot(float4(*(device const half4*) (row + e)), float4(*(device const packed_float4*) (w + e)));
    s = simd_sum(s) * scale[t];
    if (lane == 0) { share[t] = 1.0f / (1.0f + exp(-s)); peak[t] = 0; unit[t] = 1.0f; }
}

// A row's routes, each times its weight, added in their order with one rounding a route, as ggml-metal's kernel_moe_reduce_f32 does, and
// the shared expert last. powers: the powers of two that 32 columns of a product were divided by.
kernel void tsg_pe_sum(constant TsgPeArgs& a [[buffer(0)]], device const half4* y [[buffer(1)]], device const float* weight [[buffer(2)]],
                       device float4* out [[buffer(3)]], device const char* powers [[buffer(4)]], device const float4* shared [[buffer(5)]],
                       device const float* share [[buffer(6)]], uint2 at [[thread_position_in_grid]])
{
    const long width = a.H / 4, entry = long(at.y) * a.routes;
    float4 s = 0.0f;
    for (int k = 0; k < a.routes; ++k)
    {
        const float4 v = float4(y[(entry + k) * width + at.x]) * ldexp(1.0f, int(powers[(entry + k) * (a.H / 32) + at.x / 8]));
        s = fma(v, float4(weight[entry + k]), s);
    }
    if (a.shared > 0) s = fma(shared[long(at.y) * width + at.x], float4(share[at.y]), s);
    out[long(at.y) * width + at.x] = s;
}

#else

constant constexpr int TSG_PE_KS = 32, TSG_PE_C = 32, TSG_PE_FR = 16;   // inputs a step, columns a simdgroup, rows a fragment of a tile
constant bool TSG_PE_LINES [[function_constant(0)]];                    // the tiles read their weights a line at a time first: tsg_pe_lines

// The 4 bytes at p + TSG_PE_UNIT * i. (Loads by a pointer and a short index took 1 to 2 % less of a tile's time than by pointers of
// their own.)
#if TSG_PE_FMT == 12 || TSG_PE_FMT == 13
constant constexpr uint TSG_PE_UNIT = 4;   // blocks of 144 and 176 bytes
static inline uint tsg_pe_load4(device const uchar* p, uint i) { return ((device const uint*) p)[i]; }
#else
constant constexpr uint TSG_PE_UNIT = 2;   // a Q8_0, Q4_0 or Q6_K block may start at any even address
static inline uint tsg_pe_load4(device const uchar* p, uint i) { return as_type<uint>(ushort2(*(device const packed_ushort2*) ((device const ushort*) p + i))); }
#endif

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

#if TSG_PE_FMT == 10 || TSG_PE_FMT == 11 || (TSG_PE_FMT >= 16 && TSG_PE_FMT <= 19) || TSG_PE_FMT == 21 || TSG_PE_FMT == 22 || TSG_PE_FMT == 39
// The formats whose groups of 32 inputs are decoded each from bytes of their own: Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S
// and MXFP4 (block structs and arithmetic: ggml-common.h, ggml-quants.c).
#define TSG_PE_GROUPED 1

// Four grid bytes, value e negated where bit e of `signs` is set, times s = scale * 2^24. (A byte in the low bits of a half: tsg_pe_four.)
static inline half4 tsg_pe_signed(uint grid, uint signs, float s)
{
    const half2 a = as_type<half2>((grid & 0x00FF00FFu) | ((signs & 1) << 15) | ((signs & 4) << 29));
    const half2 b = as_type<half2>(((grid >> 8) & 0x00FF00FFu) | ((signs & 2) << 14) | ((signs & 8) << 28));
    return half4(float4(a.x, b.x, a.y, b.y) * s);
}
// Signs 4 h .. 4 h + 3 of the eight that seven bits stand for: an even number of them are set.
static inline uint tsg_pe_even_signs(uint seven, uint h) { return h == 0 ? seven & 15 : (seven >> 4) | ((popcount(seven) & 1) << 3); }
// Four E2M1 codes in the low bits of a word's bytes, times s = scale * 2^14: an exponent and mantissa in the lowest places of a half's are the
// value times 2^-14, the subnormal one too.
static inline half4 tsg_pe_e2m1(uint codes, float s)
{
    const half2 a = as_type<half2>(((codes & 0x00070007u) << 9) | ((codes & 0x00080008u) << 12));
    const uint odd = codes >> 8;
    const half2 b = as_type<half2>(((odd & 0x00070007u) << 9) | ((odd & 0x00080008u) << 12));
    return half4(float4(a.x, b.x, a.y, b.y) * s);
}
static inline uint tsg_pe_word(device const uchar* p) { return as_type<uint>(uchar4(*(device const packed_uchar4*) p)); }
static inline uint2 tsg_pe_words2(device const uchar* p) { return as_type<uint2>(ushort4(*(device const packed_ushort4*) p)); }   // at an even address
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

#ifndef TSG_PE_GROUPED
// What a lane holds of its four columns' codes: words of four inputs, [column][0: inputs x0.., 1: inputs 16 + x0..].
// col: the first of a column's words from rows0 on, in units of TSG_PE_UNIT bytes; at: the bytes from there on.
struct TsgPeWords { uint w[8]; };
static inline TsgPeWords tsg_pe_words(device const uchar* rows0, thread const uint (&col)[4], int at)
{
    TsgPeWords r;
    const uint o = uint(at) / TSG_PE_UNIT;
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
    {
        r.w[2 * c] = tsg_pe_load4(rows0, col[c] + o);
        r.w[2 * c + 1] = TSG_PE_FMT == 2 ? r.w[2 * c] : tsg_pe_load4(rows0, col[c] + o + 16 / TSG_PE_UNIT);   // a Q4_0 byte holds inputs i and 16 + i
    }
    return r;
}
#endif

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
#elif defined(TSG_PE_GROUPED)
// The header holds the groups' scales as tsg_pe_group_values wants them: (scale, offset) of a group, or the scales of its halves.
constant constexpr int TSG_PE_BLOCK32 = 17;   // of MXFP4
constant constexpr int TSG_PE_UB = TSG_PE_FMT == 10 ? 84 : TSG_PE_FMT == 11 ? 110 : TSG_PE_FMT == 16 ? 66 : TSG_PE_FMT == 17 ? 74 : TSG_PE_FMT == 18 ? 98
    : TSG_PE_FMT == 19 ? 50 : TSG_PE_FMT == 21 ? 110 : TSG_PE_FMT == 22 ? 82 : 8 * TSG_PE_BLOCK32;
struct TsgPeHeader { float2 s[8]; };
static inline float2 tsg_pe_scales(thread const TsgPeHeader& h, ushort j) { return h.s[j]; }
static inline TsgPeHeader tsg_pe_header(device const uchar* u, int groups)
{
    TsgPeHeader h;
#if TSG_PE_FMT == 39
#pragma unroll
    for (ushort j = 0; j < 8; ++j)   // a unit may be cut short
        h.s[j] = as_type<float>(min(uint(u[TSG_PE_BLOCK32 * min(int(j), groups - 1)]) + 14, 254u) << 23);
#elif TSG_PE_FMT == 16 || TSG_PE_FMT == 18
    // The top four bits of a group's signs: scales of (2 s + 1) d / 8, or / 4.
    const float d = float(*(device const half*) u) * (TSG_PE_FMT == 16 ? 0x1p21f : 0x1p22f);
#pragma unroll
    for (ushort j = 0; j < 8; ++j)
        h.s[j] = d * float(2 * (*(device const ushort*) (u + (TSG_PE_FMT == 16 ? 8 + 8 * j : 68 + 4 * j)) >> 12) + 1);
#elif TSG_PE_FMT == 17 || TSG_PE_FMT == 22
    const float d = float(*(device const half*) u) * 0x1p21f;
    const uint2 n = tsg_pe_words2(u + (TSG_PE_FMT == 17 ? 66 : 74));
#pragma unroll
    for (ushort j = 0; j < 8; ++j) { const uint b = n[j >> 2] >> (8 * (j & 3)); h.s[j] = d * float2(2 * uint2(b & 15, (b >> 4) & 15) + 1); }
#elif TSG_PE_FMT == 21
    const float d = float(*(device const half*) u) * 0x1p24f;
    const uint n = tsg_pe_word(u + 106);
#pragma unroll
    for (ushort j = 0; j < 8; ++j) h.s[j] = d * float(2 * ((n >> (4 * j)) & 15) + 1);
#elif TSG_PE_FMT == 19
    const float d = float(*(device const half*) u);
    const ushort4 q[2] = { ushort4(*(device const packed_ushort4*) (u + 34)), ushort4(*(device const packed_ushort4*) (u + 42)) };
#pragma unroll
    for (ushort j = 0; j < 8; ++j)
    {
        const uint k = q[j >> 2][j & 3];
        const float s = d * float(2 * ((k >> 12) & 7) + 1);
        h.s[j] = float2(s * 0x1p24f, s * (k & 0x8000 ? -1.0f - 0.125f : -1.0f + 0.125f));   // IQ1S_DELTA
    }
#endif
    return h;
}

// The inputs x0 .. x0 + 3 (b = 0) and 16 + x0 .. (b = 1) of group j of a weight row's unit u, x0 a multiple of four; k: tsg_pe_scales.
// Q2_K and Q3_K have scales a half of a group, which come with the codes.
static inline void tsg_pe_group_values(device const uchar* u, ushort j, ushort x0, float2 k, thread half4 (&v)[2])
{
    const uint h = (x0 >> 2) & 1, r = x0 >> 3;   // the half of a grid row of eight, and which of the two rows in 16 inputs
#if TSG_PE_FMT == 16
    const uint2 w = tsg_pe_words2(u + 2 + 8 * j);
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint l = 2 * b + r;
        v[b] = tsg_pe_signed(((constant uint*) iq2xxs_grid)[2 * ((w.x >> (8 * l)) & 255) + h], tsg_pe_even_signs((w.y >> (7 * l)) & 127, h), k.x);
    }
#elif TSG_PE_FMT == 17
    const uint2 w = tsg_pe_words2(u + 2 + 8 * j);
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint c = (w[b] >> (16 * r)) & 0xFFFF;
        v[b] = tsg_pe_signed(((constant uint*) iq2xs_grid)[2 * (c & 511) + h], tsg_pe_even_signs(c >> 9, h), k[b]);
    }
#elif TSG_PE_FMT == 22
    const uint q = tsg_pe_word(u + 2 + 4 * j), sign = tsg_pe_word(u + 34 + 4 * j), high = u[66 + j];
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint l = 2 * b + r;
        v[b] = tsg_pe_signed(((constant uint*) iq2s_grid)[2 * (((q >> (8 * l)) & 255) | (((high >> (2 * l)) & 3) << 8)) + h], sign >> (8 * l + 4 * h), k[b]);
    }
#elif TSG_PE_FMT == 19
    const uint q = tsg_pe_word(u + 2 + 4 * j), high = *(device const ushort*) (u + 34 + 2 * j);
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint l = 2 * b + r;
        v[b] = tsg_pe_four((iq1s_grid_gpu[((q >> (8 * l)) & 255) | (((high >> (3 * l)) & 7) << 8)] >> (4 * h)) & 0x0F0F0F0Fu, k.x, k.y);
    }
#elif TSG_PE_FMT == 18
    const uint sign = tsg_pe_word(u + 66 + 4 * j);
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
        v[b] = tsg_pe_signed(iq3xxs_grid[u[2 + 8 * j + 4 * b + (x0 >> 2)]], tsg_pe_even_signs((sign >> (7 * (2 * b + r))) & 127, h), k.x);
#elif TSG_PE_FMT == 21
    const uint sign = tsg_pe_word(u + 74 + 4 * j), high = u[66 + j];
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint i = 4 * b + (x0 >> 2);
        v[b] = tsg_pe_signed(iq3s_grid[uint(u[2 + 8 * j + i]) | (((high >> i) & 1) << 8)], sign >> (4 * i), k.x);
    }
#elif TSG_PE_FMT == 10
    const float2 d = float2(*(device const packed_half2*) (u + 80));
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint s = u[2 * j + b];
        v[b] = tsg_pe_four((tsg_pe_word(u + 16 + 32 * (j >> 2) + 16 * b + x0) >> (2 * (j & 3))) & 0x03030303u, d.x * float(s & 15) * 0x1p24f, -d.y * float(s >> 4));
    }
#elif TSG_PE_FMT == 11
    const float d = float(*(device const half*) (u + 108));
#pragma unroll
    for (ushort b = 0; b < 2; ++b)
    {
        const uint i = 2 * j + b;
        const uint low = i < 8 ? u[96 + i] & 15 : u[88 + i] >> 4;
        const float s = d * float(int(low | (((u[104 + (i & 3)] >> (2 * (i >> 2))) & 3) << 4)) - 32);
        const uint q = (tsg_pe_word(u + 32 + 32 * (j >> 2) + 16 * b + x0) >> (2 * (j & 3))) & 0x03030303u, high = (tsg_pe_word(u + 16 * b + x0) >> j) & 0x01010101u;
        v[b] = tsg_pe_four(q | (high << 2), s * 0x1p24f, -4.0f * s);
    }
#else
    const uint w = tsg_pe_word(u + TSG_PE_BLOCK32 * j + 1 + x0);   // a byte holds inputs i and 16 + i
    v[0] = tsg_pe_e2m1(w, k.x);
    v[1] = tsg_pe_e2m1(w >> 4, k.x);
#endif
}
#endif

// A word of both halves of every 128-byte line that a tile's 32 weight rows have in the unit from byte `at` of a row on. The memory
// moves such a line in one piece where one load instruction asks for both of its halves, and in two where it does not, which a tile's
// own loads (16 bytes a lane, of every eighth row) never do. Read this way first, a gate and up stack of K-quants took 7 to 11 % less
// time for steps of 32 to 360 rows on an M5 Pro. Loads of whole lines, a lane a row, read as fast and lose it again in handing the
// codes to the lanes that decode them.
static inline uint tsg_pe_lines(device const uchar* rows0, int row_bytes, int at, ushort lane)
{
    uint seen = 0;
#pragma unroll
    for (ushort i = 0; i < 2; ++i)
    {
        device const uchar* row = rows0 + long((lane >> 1) + 16 * i) * row_bytes;
        const int skew = int(ulong(row) & 127), first = ((skew + at) & ~127) - skew + 64 * (lane & 1);
#pragma unroll
        for (int n = 0; n < TSG_PE_UB / 128 + 1; ++n) seen |= *(device const uint*) (row + (clamp(first + 128 * n, 0, row_bytes - 4) & ~3));
    }
    return seen;
}

// The sums over K of a tile's entries, of its two fragments or its one, by the 32 weight rows from rows0; lane l's elements as matmul2d
// lays the destination out. src: where the lane's four inputs of each quad of the left operand lie at step 0, in units of four values
// from x on, the first fragment's then the second's.
template <bool TWO>
static inline void tsg_pe_walk(device const half* x, thread const uint (&src)[8], int K, device const uchar* rows0, int row_bytes,
                               threadgroup float2* scales, ushort lane, thread TsgPeSums& out)
{
    matmul2d<tsg_pe_tile_mm, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto s0 = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>(), s1 = s0;
#pragma unroll
    for (ushort i = 0; i < 16; ++i) { s0[i] = 0.0f; s1[i] = 0.0f; }
    // Element 16 b + 4 c + e of the right operand is input 16 b + x0 + e of column c0 + 8 c.
    const auto r0 = r.get_multidimensional_index(ushort(0));
    const ushort x0 = r0[0], c0 = r0[1];
#ifndef TSG_PE_GROUPED
    uint col[4];
#pragma unroll
    for (ushort c = 0; c < 4; ++c) col[c] = (uint(c0 + 8 * c) * uint(row_bytes) + x0) / TSG_PE_UNIT;
    TsgPeWords codes = { }, odd = { }, high = { };   // a K-quant's words hold the codes of two groups or more: loaded once
#endif
    device const uchar* own = rows0 + long(lane) * row_bytes;
    const int groups = K / TSG_PE_KS;
    uint seen = 0;
    for (int g = 0; g < groups; ++g)                 // (rolled: see above)
    {
        const ushort j = g & 7;
        const int at = (g >> 3) * TSG_PE_UB;
        if (j == 0)
        {
            if (TSG_PE_LINES) seen |= tsg_pe_lines(rows0, row_bytes, at, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);   // the last groups have read what this overwrites
            const TsgPeHeader head = tsg_pe_header(own + at, groups - g);
#pragma unroll
            for (ushort i = 0; i < 8; ++i) scales[32 * i + lane] = tsg_pe_scales(head, i);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
#ifdef TSG_PE_GROUPED
#pragma unroll
        for (ushort c = 0; c < 4; ++c)
        {
            half4 v[2];
            tsg_pe_group_values(rows0 + uint(c0 + 8 * c) * uint(row_bytes) + at, j, x0, scales[32 * j + c0 + 8 * c], v);
#pragma unroll
            for (ushort e = 0; e < 4; ++e) { r[ushort(4 * c + e)] = v[0][e]; r[ushort(16 + 4 * c + e)] = v[1][e]; }
        }
#else
#if TSG_PE_FMT == 8 || TSG_PE_FMT == 2
        codes = tsg_pe_words(rows0, col, TSG_PE_BLOCK32 * g + 2);
#elif TSG_PE_FMT == 12 || TSG_PE_FMT == 13
        if ((j & 1) == 0) codes = tsg_pe_words(rows0, col, at + TSG_PE_CODES + 16 * j);
#if TSG_PE_FMT == 13
        if (j == 0) high = tsg_pe_words(rows0, col, at + 16);
#endif
#else
        if ((j & 3) == 0)
        {
            codes = tsg_pe_words(rows0, col, at + 16 * j);
            odd = tsg_pe_words(rows0, col, at + 16 * j + 32);
            high = tsg_pe_words(rows0, col, at + 128 + 8 * j);
        }
#endif
#pragma unroll
        for (ushort q = 0; q < 8; ++q)
        {
            const ushort c = q & 3, b = q >> 2;
            const float2 k = scales[32 * j + c0 + 8 * c];
            const uint w = codes.w[2 * c + b];
#if TSG_PE_FMT == 8
            const half4 v = tsg_pe_four(w ^ 0x80808080u, k.x, k.y);
#elif TSG_PE_FMT == 2
            const half4 v = tsg_pe_four((b ? w >> 4 : w) & 0x0F0F0F0Fu, k.x, k.y);
#elif TSG_PE_FMT == 12
            const half4 v = tsg_pe_four((w >> (4 * (j & 1))) & 0x0F0F0F0Fu, k.x, k.y);
#elif TSG_PE_FMT == 13
            const half4 v = tsg_pe_four(((w >> (4 * (j & 1))) & 0x0F0F0F0Fu) | (((high.w[2 * c + b] >> j) & 0x01010101u) << 4), k.x, k.y);
#else
            const uint low = ((j & 1 ? odd.w[2 * c + b] : w) >> (2 * (j & 2))) & 0x0F0F0F0Fu;
            const float s = b ? k.y : k.x;
            const half4 v = tsg_pe_four(low | (((high.w[2 * c + b] >> (2 * (j & 3))) & 0x03030303u) << 4), s, s * (-32.0f * 0x1p-24f));
#endif
#pragma unroll
            for (ushort e = 0; e < 4; ++e) r[ushort(4 * q + e)] = v[e];
        }
#endif
        // Both fragments' rows are loaded before the first product, which hides the second's wait.
        half4 rows[8];
#pragma unroll
        for (ushort i = 0; i < (TWO ? 8 : 4); ++i) rows[i] = ((device const half4*) x)[src[i] + uint(g) * (TSG_PE_KS / 4)];
#pragma unroll
        for (ushort i = 0; i < 16; ++i) l[i] = rows[i >> 2][i & 3];
        op.run(l, r, s0);
        if (TWO)
        {
#pragma unroll
            for (ushort i = 0; i < 16; ++i) l[i] = rows[4 + (i >> 2)][i & 3];
            op.run(l, r, s1);
        }
    }
#pragma unroll
    for (ushort i = 0; i < 16; ++i) { out[0][i] = s0[i]; out[1][i] = s1[i]; }
    if (TSG_PE_LINES) out[0][0] += float(seen & uint(K >> 30));   // zero, which the compiler cannot know: the words stay read
}
static inline void tsg_pe_tile_sums(int rows, device const half* x, thread const uint (&src)[8], int K, device const uchar* rows0, int row_bytes,
                                    threadgroup float2* scales, ushort lane, thread TsgPeSums& out)
{
    if (rows > TSG_PE_FR) tsg_pe_walk<true>(x, src, K, rows0, row_bytes, scales, lane, out);
    else tsg_pe_walk<false>(x, src, K, rows0, row_bytes, scales, lane, out);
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

// Keeps four values of the entry at place p, whose row was divided by k, at `kept`, as tsg_pe_gated and tsg_pe_squared say.
static inline void tsg_pe_keep(device half4* kept, float4 v, float k, int p, int again, device atomic_uint* peak, device atomic_uint* grids)
{
    if (again)
    {
        const uint largest = atomic_load_explicit(&peak[p], memory_order_relaxed);
        if (largest != 0) *kept = half4(v * ldexp(1.0f, -tsg_pe_shift(as_type<float>(largest))));
        return;
    }
    *kept = half4(v);
    const float2 m = max(fabs(v.xy), fabs(v.zw));
    const float largest = max(m.x, m.y);
    if (largest > 32768.0f || k < 1.0f)
    {
        atomic_fetch_max_explicit(&peak[p], as_type<uint>(largest), memory_order_relaxed);
        atomic_store_explicit(&grids[7], atomic_load_explicit(&grids[1], memory_order_relaxed), memory_order_relaxed);
    }
}

// The experts' gate and up products and the activation between them for every entry, kept as the half rows the down products read:
// h[p, n] for the entry at place p of the sorted entries. Simdgroup 0 the gate and simdgroup 1 the up product of the same 32
// columns. Grid (F / 32, tiles), 64 threads.
// Where an entry's values pass 2^15, or come from a row that was scaled up, the pass leaves the largest of them in peak[p] and a grid
// for a second pass over the tiles, which rounds these entries' values again, divided as tsg_pe_shift(peak[p]) has it.
kernel void tsg_pe_gated(constant TsgPeArgs& a [[buffer(0)]], device const half* x [[buffer(1)]], device const float* scale [[buffer(2)]],
                         device const uchar* gate [[buffer(3)]], device const uchar* up [[buffer(4)]], device const TsgPeTile* tiles [[buffer(5)]],
                         device const int* entry [[buffer(6)]], device half* h [[buffer(7)]], device atomic_uint* peak [[buffer(8)]],
                         device atomic_uint* grids [[buffer(9)]], threadgroup float2* scales [[threadgroup(0)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]])
{
    const TsgPeTile t = tiles[tg.y];
    const int col0 = int(tg.x) * TSG_PE_C;
    if (a.again && !simd_any(int(lane) < t.rows && atomic_load_explicit(&peak[t.first + min(int(lane), t.rows - 1)], memory_order_relaxed) != 0)) return;
    uint src[8];
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_quad_at(lane, i & 3);
        src[i] = (uint(entry[t.first + min((i >> 2) * TSG_PE_FR + at.y, t.rows - 1)] / a.routes) * uint(a.H) + at.x) / 4;
    }
    TsgPeSums sums;
    tsg_pe_tile_sums(t.rows, x, src, a.H, (sg == 0 ? gate : up) + t.expert * a.gate_expert + long(col0) * a.gate_row, a.gate_row,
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
        tsg_pe_keep((device half4*) (h + long(p) * a.F + col0 + at.x), v, k, p, a.again, peak, grids);
    }
}

// The same of experts with one projection: relu(limit tanh(u / limit))^2 of its product, 32 columns a simdgroup. Grid (F / 64, tiles), 64
// threads; `up` is not read.
kernel void tsg_pe_squared(constant TsgPeArgs& a [[buffer(0)]], device const half* x [[buffer(1)]], device const float* scale [[buffer(2)]],
                           device const uchar* gate [[buffer(3)]], device const uchar* up [[buffer(4)]], device const TsgPeTile* tiles [[buffer(5)]],
                           device const int* entry [[buffer(6)]], device half* h [[buffer(7)]], device atomic_uint* peak [[buffer(8)]],
                           device atomic_uint* grids [[buffer(9)]], threadgroup float2* scales [[threadgroup(0)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]])
{
    const TsgPeTile t = tiles[tg.y];
    const int col0 = int(tg.x) * 2 * TSG_PE_C + sg * TSG_PE_C;
    if (a.again && !simd_any(int(lane) < t.rows && atomic_load_explicit(&peak[t.first + min(int(lane), t.rows - 1)], memory_order_relaxed) != 0)) return;
    uint src[8];
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_quad_at(lane, i & 3);
        src[i] = (uint(entry[t.first + min((i >> 2) * TSG_PE_FR + at.y, t.rows - 1)] / a.routes) * uint(a.H) + at.x) / 4;
    }
    TsgPeSums sums;
    tsg_pe_tile_sums(t.rows, x, src, a.H, gate + t.expert * a.gate_expert + long(col0) * a.gate_row, a.gate_row, scales + sg * 256, lane, sums);
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_sum_at(lane, 4 * (i & 3));
        const int row = (i >> 2) * TSG_PE_FR + at.y;
        if (row >= t.rows) continue;
        const int p = t.first + row;
        const float k = scale[entry[p] / a.routes];
        // (Fast math's tanh is not a number from about 44 on and loses the small values.)
        const float4 bounded = a.limit * precise::tanh(clamp(tsg_pe_quad(sums, i) * k / a.limit, 0.0f, 16.0f));
        tsg_pe_keep((device half4*) (h + long(p) * a.F + col0 + at.x), bounded * bounded, k, p, a.again, peak, grids);
    }
}

// Whether quad i of a fragment's sums is four columns from x + 16 (i / 2) on of row y + 8 (i % 2), and which lanes hold the rest of its row: the
// two that differ from this one in bit 0 and in bit 3, and the one that differs in both.
static inline ushort2 tsg_pe_lane(ushort lane) { return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3)); }
kernel void tsg_pe_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]])
{
    matmul2d<tsg_pe_tile_mm, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto s = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const ushort2 at = tsg_pe_lane(lane);
    bool ok = s.get_capacity() == 16;
    for (ushort i = 0; ok && i < 16; ++i)
    {
        const auto e = s.get_multidimensional_index(i);
        ok = s.is_valid_element(i) && ushort(e[0]) == at.x + 16 * (i >> 3) + (i & 3) && ushort(e[1]) == at.y + 8 * ((i >> 2) & 1);
    }
    // What tsg_pe_walk takes of the operands: the right one's elements by its first, and quads of four inputs of one row in the left one.
    const auto r0 = r.get_multidimensional_index(ushort(0));
    ok = ok && l.get_capacity() == 16 && r.get_capacity() == 32;
    for (ushort i = 0; ok && i < 32; ++i)
    {
        const auto e = r.get_multidimensional_index(i);
        ok = r.is_valid_element(i) && e[0] == r0[0] + 16 * (i >> 4) + (i & 3) && e[1] == r0[1] + 8 * ((i >> 2) & 3);
    }
    for (ushort i = 0; ok && i < 16; ++i)
    {
        const auto e = l.get_multidimensional_index(i), quad = l.get_multidimensional_index(ushort(i & 12));
        ok = l.is_valid_element(i) && quad[0] % 4 == 0 && e[0] == quad[0] + (i & 3) && e[1] == quad[1];
    }
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// The power of two that 32 columns of a down product are divided by, by the largest of them. (Down to 2^-10 what a half loses of the small
// ones, 2^-25, is an eighth of what it loses of that one.)
static inline int tsg_pe_product_shift(float m) { return m >= 0x1p-10f && m <= 32768.0f ? 0 : tsg_pe_shift(m); }

// The down products of every entry, y[entry, n], as halves, with those powers of two (and the entry's own, tsg_pe_gated's) in powers. (As
// floats these rows, a step's largest by far, took a prompt's sums twice the time.) Grid (tiles, H / 64), 64 threads.
kernel void tsg_pe_down(constant TsgPeArgs& a [[buffer(0)]], device const half* h [[buffer(1)]], device const uchar* down [[buffer(2)]],
                        device const TsgPeTile* tiles [[buffer(3)]], device const int* entry [[buffer(4)]], device const uint* peak [[buffer(5)]],
                        device half* y [[buffer(6)]], device char* powers [[buffer(7)]], threadgroup float2* scales [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    const TsgPeTile t = tiles[tg.x];
    const int col0 = int(tg.y) * 2 * TSG_PE_C + sg * TSG_PE_C;
    uint src[8];
#pragma unroll
    for (ushort i = 0; i < 8; ++i)
    {
        const ushort2 at = tsg_pe_quad_at(lane, i & 3);
        src[i] = (uint(t.first + min((i >> 2) * TSG_PE_FR + at.y, t.rows - 1)) * uint(a.F) + at.x) / 4;
    }
    TsgPeSums sums;
    tsg_pe_tile_sums(t.rows, h, src, a.F, down + t.expert * a.down_expert + long(col0) * a.down_row, a.down_row, scales + sg * 256, lane, sums);
    const ushort2 at = tsg_pe_lane(lane);   // (tsg_pe_layout)
    float4 most;                            // of the lane's four rows
#pragma unroll
    for (ushort j = 0; j < 4; ++j)
    {
        const ushort i = 2 * j - (j & 1);   // 0, 1, 4, 5: the row's first quad; its second is the next but one
        const float4 m = fmax(fabs(tsg_pe_quad(sums, i)), fabs(tsg_pe_quad(sums, i + 2)));
        most[j] = fmax(fmax(m.x, m.y), fmax(m.z, m.w));
    }
    most = fmax(most, simd_shuffle_xor(most, ushort(1)));
    most = fmax(most, simd_shuffle_xor(most, ushort(8)));
#pragma unroll
    for (ushort j = 0; j < 4; ++j)
    {
        const int row = (j >> 1) * TSG_PE_FR + at.y + 8 * (j & 1);
        if (row >= t.rows) continue;
        const ushort i = 2 * j - (j & 1);
        const uint largest = peak[t.first + row];
        const int shift = tsg_pe_product_shift(most[j]), power = shift + (largest != 0 ? tsg_pe_shift(as_type<float>(largest)) : 0);
        const float by = shift != 0 ? ldexp(1.0f, -shift) : 1.0f;
        const long to = entry[t.first + row];
        device half* o = y + to * a.H + col0 + at.x;
        *(device half4*) o = half4(tsg_pe_quad(sums, i) * by);
        *(device half4*) (o + 16) = half4(tsg_pe_quad(sums, i + 2) * by);
        if ((lane & 9) == 0) powers[to * (a.H / TSG_PE_C) + col0 / TSG_PE_C] = char(clamp(power, -127, 127));
    }
}
#endif
