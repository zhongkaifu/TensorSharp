// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt's dense products in INT8 on the M5's neural accelerators: tsg_metal_int8_rows.mm.
//
//   tsg_ir_round    the rows, once for every matrix that reads them: 32 inputs at a time against their own peak, code = rint(x 127 / peak).
//   tsg_ir_planes   a matrix, once for a chunk's rows: its codes a byte each, where matmul2d's right operand wants them.
//   tsg_ir_tile     a simdgroup computes 32 rows by 32 columns, 32 inputs a step: matmul2d INT8 x INT8 -> INT32 on operands in registers, then a
//                   fold of the 1,024 sums by row share times column share. It reads a matrix's planes, whatever its format; or, for a chunk too
//                   short to pay for them, the matrix as its file has it (Q4_K, Q5_K, IQ4_XS).
//
// ggml-cuda and ggml-cpu round a K-quant product's rows the same way (32 inputs a scale there, 256 here on a CPU); ggml-metal computes them in halves.
// The accelerators do 32 TMAC/s in INT8 on an M5 Pro against 16 in halves, and a run costs them the same for 32 rows as for 16. What is left of it is the
// price of the loads and folds between the runs: 25 to 28 TMAC/s from planes, 17 to 19 from the file's layout, where every 32 rows unpack the
// matrix again (ggml-metal's products of these formats: 10). Making the planes takes as long as 150 to 230 rows' products from them.
//
// Rounded rows, behind each other, for T tiles of 32 rows, G groups of 32 inputs and B blocks of 512:
//   codes   [T][G][2][32] of uint4: the tile's rows by 16, a lane's 16 codes of matmul2d's left operand
//   shares  [T][G][8] of half4: a group's peak as a part of the row's largest, times 512, of rows y, y + 8, y + 16 and y + 24
//   terms   [T][B][2][32] of two half4: a group's scale times the sum of its codes, in units of the row's largest peak (none is above 32), over 16
//           groups, as the left operand of the offsets' product
//   units   [T][8] of float4: the rows' largest peaks
// (Shares in halves instead of scales in floats: half the reading and half the arithmetic of a fold, for 3e-4 of a product's size; the rounding itself
// moves it by 7e-3. The offsets' products add up over the whole row in the accelerator's registers: folding them once a block took 13 to 20% more.)
//
// A matrix's planes, by 32 columns:
//   codes   [G][2][32] of uint4: as the rows', of matmul2d's right operand
//   shares  [G][32] of half: a group's scale as a part of the column's largest
//   offsets [B][2][32] of two half4, for Q4_K and Q5_K: as the rows' terms, the right operand of the offsets' product
//   units   [32] of float: the columns' largest scales
//
// A feed-forward's activation belongs to its up product: the 32 columns of a tile are one group of the down product's inputs, and a lane's values
// lie where that product's left operand wants them. So the tile writes rounded rows, and the F32 ones are never stored.
//
// The ideas are Splash's (tsm/NOTICE.md; none of its code was taken): INT8 tiles of 32 x 32, the offsets as one product in halves, the activation
// at the end of the product.
//
// Compiled once a use: TSG_IR_FMT, a ggml type's number: tsg_ir_planes of that format, and its tile over the file's layout; 0: tsg_ir_round and the
// probe, or with TSG_IR_PLANES the tile over planes, 1 without offsets, 2 with them. TSG_IR_S: the simdgroups of a threadgroup, which take row tiles of
// the same columns, so that they read the same weights at about the same time. TSG_IR_THEN 1: the bounded square and rounded rows.

#ifndef TSG_IR_FMT
#define TSG_IR_FMT 0
#endif
#ifndef TSG_IR_S
#define TSG_IR_S 4
#endif
#ifndef TSG_IR_THEN
#define TSG_IR_THEN 0
#endif
#ifndef TSG_IR_PLANES
#define TSG_IR_PLANES 0
#endif
#define TSG_IR_UNROLL _Pragma("clang loop unroll(full)")

struct TsgIrArgs
{
    uint K, N, rows, stride;    // the matrix, the rows, and floats (tsg_ir_round) or bytes of the matrix from one row to the next
    float limit;                // the activation's
};
constant constexpr float TSG_IR_MOST = 512.0f;                          // a row's largest share
constant constexpr float TSG_IR_BACK = 1.0f / (127.0f * TSG_IR_MOST);   // of a code times its share: its part of the row's unit

// Lane l's elements of the operands, as in tsg_step_tile.metal: four neighbours along the first axis, from .x on, in line .y of eight.
static inline ushort2 tsg_ir_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }
static inline ushort tsg_ir_lane_of(ushort quarter, ushort line) { return (quarter & 1) | ((line & 3) << 1) | ((quarter >> 1) << 3) | ((line >> 2) << 4); }

// The words of 32 columns' planes.
static inline ulong tsg_ir_plane_words(uint G, bool offsets) { return ulong(G) * 272 + (offsets ? ulong((G + 15) / 16) * 256 : 0) + 32; }

#if TSG_IR_FMT == 0 && TSG_IR_PLANES == 0

// Whether a lane finds the elements of a product of M rows by 32 columns over KS inputs where the kernels look for them.
template <typename T, typename D, ushort M, ushort KS>
static inline bool tsg_ir_there(ushort lane)
{
    constexpr auto form = matmul2d_descriptor(M, 32, KS, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<form, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<T, T, D>();
    auto r = op.template get_right_input_cooperative_tensor<T, T, D>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), D>();
    const ushort2 at = tsg_ir_lane(lane);
    const auto there = [&](thread const auto& t, ushort i, uint x, uint y) {
        const auto e = t.get_multidimensional_index(i);
        return t.is_valid_element(i) && uint(e[0]) == x + at.x + i % 4 && uint(e[1]) == y + at.y;
    };
    bool ok = l.get_capacity() == M * KS / 32 && r.get_capacity() == KS && v.get_capacity() == M;
    for (ushort i = 0; ok && i < M; ++i) ok = there(v, i, i / 8 % 2 * 16, i / 16 * 16 + i / 4 % 2 * 8);
    for (ushort i = 0; ok && i < M * KS / 32; ++i) ok = KS == 32 ? there(l, i, i / 8 % 2 * 16, i / 16 * 16 + i / 4 % 2 * 8) : there(l, i, 0, i / 4 * 8);
    for (ushort i = 0; ok && i < KS; ++i) ok = there(r, i, i / 16 * 16, i / 4 % 4 * 8);
    return ok;
}
// Counts the lanes that do not.
kernel void tsg_ir_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    // (These tiles' two products; then the experts', by 32 and by 16 inputs: tsg_int8_experts.metal.)
    if (width != 32 || !tsg_ir_there<int8_t, int32_t, 32, 32>(lane) || !tsg_ir_there<half, float, 32, 16>(lane) || !tsg_ir_there<int8_t, int32_t, 16, 32>(lane)
        || !tsg_ir_there<int8_t, int32_t, 16, 16>(lane))
        atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// A threadgroup is a row (of whole tiles: past the last one zeros), a simdgroup every so many-th 128 of its inputs, a lane four neighbours in one of
// their four groups. `held`: the groups' terms and peaks before their unit is known, then each simdgroup's largest peak.
kernel void tsg_ir_round(constant TsgIrArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device uint* codes [[buffer(2)]], device half* shares [[buffer(3)]],
                         device half* terms [[buffer(4)]], device float* units [[buffer(5)]], threadgroup float* held [[threadgroup(0)]],
                         uint row [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simdgroups [[simdgroups_per_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]])
{
    const uint G = a.K / 32, B = (G + 15) / 16;
    const ushort f = (row >> 4) & 1, h = (row >> 3) & 1, y = row & 7, in_group = lane & 7;
    const bool there = row < a.rows;
    device const packed_float4* from = (device const packed_float4*)(x + ulong(there ? row : 0) * a.stride);
    codes += (ulong(row / 32) * G * 2 + f) * 128 + tsg_ir_lane_of((in_group >> 1 & 1) * 2 + (in_group & 1), y) * 4 + (in_group >> 2) * 2 + h;
    shares += (ulong(row / 32) * G * 8 + y) * 4 + 2 * f + h;
    threadgroup float* peaks = held + G;
    float most = 0.0f;
    for (uint at = sg; at < G / 4; at += simdgroups)
    {
        const uint g = at * 4 + (lane >> 3);
        const float4 v = there ? float4(from[at * 32 + lane]) : float4(0.0f);
        float peak = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
        TSG_IR_UNROLL for (ushort s = 1; s < 8; s *= 2) peak = max(peak, simd_shuffle_xor(peak, s));
        const int4 c = int4(rint(v * (peak > 0.0f ? 127.0f / peak : 0.0f)));
        int sum = c.x + c.y + c.z + c.w;
        TSG_IR_UNROLL for (ushort s = 1; s < 8; s *= 2) sum += simd_shuffle_xor(sum, s);
        codes[ulong(g) * 256] = as_type<uint>(char4(c));
        most = max(most, peak);
        if (in_group == 0) { peaks[g] = peak; held[g] = peak / 127.0f * float(sum); }
    }
    most = simd_max(most);
    if (lane == 0) peaks[G + sg] = most;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float unit = 0.0f;
    for (ushort i = 0; i < simdgroups; ++i) unit = max(unit, peaks[G + i]);
    const float under = unit > 0.0f ? 1.0f / unit : 0.0f;
    terms += (ulong(row / 32) * B * 2 + f) * 256 + h * 4;
    for (uint g = sg * 32 + lane; g < G; g += simdgroups * 32)
    {
        shares[ulong(g) * 32] = half(peaks[g] * under * TSG_IR_MOST);
        terms[ulong(g / 16) * 512 + tsg_ir_lane_of((g >> 2) & 3, y) * 8 + (g & 3)] = half(held[g] * under);
    }
    if (sg == 0 && lane == 0) units[(row / 32 * 8 + y) * 4 + 2 * f + h] = unit;
}

#else

#if TSG_IR_FMT == 8           // Q8_0: eight blocks of a scale and 32 bytes
constant constexpr uint TSG_IR_BLOCK = 272;
#elif TSG_IR_FMT == 12        // Q4_K: scale and offset, their 6-bit factors a group (12 bytes), 4-bit codes
constant constexpr uint TSG_IR_BLOCK = 144, TSG_IR_CODES = 16;
#elif TSG_IR_FMT == 13        // Q5_K: the same, the codes' fifth bits, then their low four
constant constexpr uint TSG_IR_BLOCK = 176, TSG_IR_CODES = 48;
#elif TSG_IR_FMT == 23        // IQ4_XS: scale, its factors' two high bits, their four low ones, 4-bit indices into a table
constant constexpr uint TSG_IR_BLOCK = 136, TSG_IR_CODES = 8;
#endif
#if TSG_IR_PLANES
#define TSG_IR_OFFSETS (TSG_IR_PLANES == 2)
#else
#define TSG_IR_OFFSETS (TSG_IR_FMT == 12 || TSG_IR_FMT == 13)
#endif

#if TSG_IR_FMT == 23
// The values of a byte's two indices, the low one's in the low byte.
#define TSG_IR_V(l) (((l) == 0 ? -127 : (l) == 1 ? -104 : (l) == 2 ? -83 : (l) == 3 ? -65 : (l) == 4 ? -49 : (l) == 5 ? -35 : (l) == 6 ? -22 : (l) == 7 ? -10 : (l) == 8 ? 1 : (l) == 9 ? 13 \
    : (l) == 10 ? 25 : (l) == 11 ? 38 : (l) == 12 ? 53 : (l) == 13 ? 69 : (l) == 14 ? 89 : 113) & 255)
#define TSG_IR_P(l, h) ushort(TSG_IR_V(l) | (TSG_IR_V(h) << 8))
#define TSG_IR_R(h) TSG_IR_P(0, h), TSG_IR_P(1, h), TSG_IR_P(2, h), TSG_IR_P(3, h), TSG_IR_P(4, h), TSG_IR_P(5, h), TSG_IR_P(6, h), TSG_IR_P(7, h), \
    TSG_IR_P(8, h), TSG_IR_P(9, h), TSG_IR_P(10, h), TSG_IR_P(11, h), TSG_IR_P(12, h), TSG_IR_P(13, h), TSG_IR_P(14, h), TSG_IR_P(15, h)
constant ushort TSG_IR_VALUES[256] = { TSG_IR_R(0), TSG_IR_R(1), TSG_IR_R(2), TSG_IR_R(3), TSG_IR_R(4), TSG_IR_R(5), TSG_IR_R(6), TSG_IR_R(7),
    TSG_IR_R(8), TSG_IR_R(9), TSG_IR_R(10), TSG_IR_R(11), TSG_IR_R(12), TSG_IR_R(13), TSG_IR_R(14), TSG_IR_R(15) };
#endif

static inline uint tsg_ir_word(device const uchar* p) { return as_type<uint>(ushort2(*(device const packed_ushort2*) p)); }   // at an even address

#if TSG_IR_FMT != 0
// The scales of a block's eight groups, d s[j], and their offsets (d is taken out: *unit).
struct TsgIrScales { half4 s0, s1; half4 o0, o1; float unit; };
static inline TsgIrScales tsg_ir_scales(device const uchar* u)
{
    TsgIrScales r;
#if TSG_IR_FMT == 8
    float v[8], most = 0.0f;
    TSG_IR_UNROLL for (ushort j = 0; j < 8; ++j) { v[j] = float(*(device const half*)(u + 34 * j)); most = max(most, fabs(v[j])); }
    const float under = most > 0.0f ? 1.0f / most : 0.0f;
    r.s0 = half4(float4(v[0], v[1], v[2], v[3]) * under); r.s1 = half4(float4(v[4], v[5], v[6], v[7]) * under);
    r.unit = most;
#elif TSG_IR_FMT == 23
    const uint2 h = uint2(*(device const packed_uint2*) u);
    const uint low0 = h.y & 0xffffu, low1 = h.y >> 16, top = h.x >> 16;
    const uint4 at4 = uint4(0, 4, 8, 12), at2 = uint4(0, 2, 4, 6);
    r.s0 = half4(((uint4(low0) >> at4) & 15) | (((uint4(top) >> at2) & 3) << 4)) - 32.0h;
    r.s1 = half4(((uint4(low1) >> at4) & 15) | (((uint4(top) >> (at2 + 8)) & 3) << 4)) - 32.0h;
    r.unit = float(as_type<half2>(h.x).x);
#else
    const uint4 h = uint4(*(device const packed_uint4*) u);
    const half2 d = as_type<half2>(h.x);
    const uint2 s = uint2(h.y & 0x3f3f3f3fu, (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u)), m = uint2(h.z & 0x3f3f3f3fu, ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u));
    r.s0 = half4(as_type<uchar4>(s.x)); r.s1 = half4(as_type<uchar4>(s.y));
    r.o0 = half4(as_type<uchar4>(m.x)) * d.y; r.o1 = half4(as_type<uchar4>(m.y)) * d.y;
    r.unit = float(d.x);
#endif
    return r;
}
#endif

constexpr constant auto kTsgIrCodes = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr constant auto kTsgIrTerms = matmul2d_descriptor(32, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

#if TSG_IR_PLANES == 0

// A matrix's planes. A threadgroup is 32 columns, a simdgroup every so many-th 256 inputs, a lane a column; `held`: each simdgroup's largest scales.
kernel void tsg_ir_planes(constant TsgIrArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device uint* planes [[buffer(2)]], threadgroup float* held [[threadgroup(0)]],
                          uint tile [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simdgroups [[simdgroups_per_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]])
{
    const uint G = a.K / 32, B = a.K / 256;
    device const uchar* mine = w + ulong(tile * 32 + lane) * a.stride;
    device uint* codes = planes + tile * tsg_ir_plane_words(G, TSG_IR_OFFSETS);
    device half* shares = (device half*)(codes + G * 256);
    device half* offsets = shares + G * 32;
    device float* units = (device float*)(offsets + (TSG_IR_OFFSETS ? (G + 15) / 16 * 512 : 0));
    float most = 0.0f;
    for (uint b = sg; b < B; b += simdgroups)
    {
        const TsgIrScales s = tsg_ir_scales(mine + b * TSG_IR_BLOCK);
        const half4 m = max(fabs(s.s0), fabs(s.s1));
        most = max(most, fabs(s.unit) * float(max(max(m.x, m.y), max(m.z, m.w))));
    }
    held[sg * 32 + lane] = most;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < simdgroups; ++i) most = max(most, held[i * 32 + lane]);
    if (sg == 0) units[lane] = most;
    const float under = most > 0.0f ? 1.0f / most : 0.0f;
    ushort to[4];
    TSG_IR_UNROLL for (ushort q = 0; q < 4; ++q) to[q] = tsg_ir_lane_of(q, lane & 7) * 4 + (lane >> 3);
    for (uint b = sg; b < B; b += simdgroups)
    {
        device const uchar* u = mine + b * TSG_IR_BLOCK;
        const TsgIrScales s = tsg_ir_scales(u);
        const float by = s.unit * under;
        TSG_IR_UNROLL for (ushort j = 0; j < 8; ++j) shares[(b * 8 + j) * 32 + lane] = half(float(j < 4 ? s.s0[j] : s.s1[j - 4]) * by);
#if TSG_IR_OFFSETS
        device half* o = offsets + ((b / 2 * 2 + (lane >> 4)) * 32) * 8 + (lane >> 3 & 1) * 4;
        *(device half4*)(o + tsg_ir_lane_of((b & 1) * 2, lane & 7) * 8) = s.o0;
        *(device half4*)(o + tsg_ir_lane_of((b & 1) * 2 + 1, lane & 7) * 8) = s.o1;
#endif
        for (ushort j = 0; j < 8; ++j)
        {
            uint4 v[2];
#if TSG_IR_FMT == 8
            TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i) v[i / 4][i % 4] = tsg_ir_word(u + 34 * j + 2 + 4 * i);
#elif TSG_IR_FMT == 23
            const uint4 q = uint4(*(device const packed_uint4*)(u + TSG_IR_CODES + 16 * j));
            TSG_IR_UNROLL for (ushort i = 0; i < 4; ++i)
            {
                const uchar4 e = as_type<uchar4>(q[i]);
                const uint2 p = uint2(uint(TSG_IR_VALUES[e.x]) | (uint(TSG_IR_VALUES[e.y]) << 16), uint(TSG_IR_VALUES[e.z]) | (uint(TSG_IR_VALUES[e.w]) << 16));   // l0 h0 l1 h1, l2 h2 l3 h3
                const uint2 low = p & 0x00ff00ffu, high = (p >> 8) & 0x00ff00ffu;
                v[0][i] = (low.x | (low.x >> 8)) & 0xffffu; v[0][i] |= ((low.y | (low.y >> 8)) & 0xffffu) << 16;
                v[1][i] = (high.x | (high.x >> 8)) & 0xffffu; v[1][i] |= ((high.y | (high.y >> 8)) & 0xffffu) << 16;
            }
#else
            device const packed_uint4* q = (device const packed_uint4*)(u + TSG_IR_CODES + 32 * (j / 2));
            TSG_IR_UNROLL for (ushort p = 0; p < 2; ++p)
            {
                v[p] = (uint4(q[p]) >> (4 * (j & 1))) & 0x0f0f0f0fu;
#if TSG_IR_FMT == 13
                v[p] |= ((uint4(((device const packed_uint4*)(u + 16))[p]) >> j) & 0x01010101u) << 4;
#endif
            }
#endif
            device uint* c = codes + (b * 8 + j) * 256;
            TSG_IR_UNROLL for (ushort p = 0; p < 2; ++p) TSG_IR_UNROLL for (ushort q = 0; q < 4; ++q) c[p * 128 + to[q]] = v[p][q];
        }
    }
}
#endif

// Row tiles tg.x TSG_IR_S + simdgroup by columns 32 tg.y ..; `w`: the matrix, or its planes. In each step the loads of the next one are under way.
kernel void tsg_ir_tile(constant TsgIrArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uint4* codes [[buffer(2)]], device const half4* shares [[buffer(3)]],
                        device const half4* terms [[buffer(4)]], device const float4* units [[buffer(5)]], device uchar* out [[buffer(6)]],
#if TSG_IR_PLANES == 0
                        threadgroup half* shared [[threadgroup(0)]],
#endif
                        uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint tile = tg.x * TSG_IR_S + sg, col0 = tg.y * 32, G = a.K / 32, B = (G + 15) / 16;
    if (tile * 32 >= a.rows) return;
    const ushort2 at = tsg_ir_lane(lane);
    matmul2d<kTsgIrCodes, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto dots = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
#if TSG_IR_OFFSETS
    matmul2d<kTsgIrTerms, execution_simdgroup> offs;
    auto offs_left = offs.template get_left_input_cooperative_tensor<half, half, float>();
    auto offs_right = offs.template get_right_input_cooperative_tensor<half, half, float>();
    auto less = offs.template get_destination_cooperative_tensor<decltype(offs_left), decltype(offs_right), float>();
    TSG_IR_UNROLL for (ushort i = 0; i < 32; ++i) less[i] = 0.0f;
#endif
    codes += ulong(tile) * G * 64 + lane;
    shares += ulong(tile) * G * 8 + at.y;
    terms += (ulong(tile) * B * 64 + lane) * 2;
    float4 sums[8];                                                  // [2 halves of the rows][2 of the columns][2 rows]
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i) sums[i] = 0.0f;
    const auto run = [&](uint4 w0, uint4 w1, uint4 r0, uint4 r1) __attribute__((always_inline)) {
        TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            const char4 e0 = as_type<char4>(w0[c]), e1 = as_type<char4>(w1[c]), f0 = as_type<char4>(r0[c]), f1 = as_type<char4>(r1[c]);
            TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k) { right[c * 4 + k] = e0[k]; right[16 + c * 4 + k] = e1[k]; left[c * 4 + k] = f0[k]; left[16 + c * 4 + k] = f1[k]; }
        }
        op.run(left, right, dots);
    };
#if TSG_IR_PLANES
    device const uint* mine = (device const uint*) w + tg.y * tsg_ir_plane_words(G, TSG_IR_OFFSETS);
    device const uint4* wc = (device const uint4*) mine + lane;
    device const half* ws = (device const half*)(mine + G * 256) + at.x;
    device const half4* wo = (device const half4*)(mine + G * 272) + lane * 2;
    device const float* wu = (device const float*)(mine + G * 272 + (TSG_IR_OFFSETS ? B * 256 : 0)) + at.x;
    struct Ahead { uint4 w0, w1, r0, r1; half4 r, c0, c1; };
    const auto load = [&](uint g) __attribute__((always_inline)) {
        return Ahead{ wc[g * 64], wc[g * 64 + 32], codes[g * 64], codes[g * 64 + 32], shares[g * 8], *(device const half4*)(ws + g * 32), *(device const half4*)(ws + g * 32 + 16) }; };
    Ahead ahead = load(0);
    for (uint g = 0; g < G; ++g)
    {
        const Ahead now = ahead;
        ahead = load(min(g + 1, G - 1));
        run(now.w0, now.w1, now.r0, now.r1);
        TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
            sums[i] = fma(float4(dots[i * 4], dots[i * 4 + 1], dots[i * 4 + 2], dots[i * 4 + 3]), float4(((i & 2) == 0 ? now.c0 : now.c1) * now.r[(i >> 2) * 2 + (i & 1)]), sums[i]);
#if TSG_IR_OFFSETS
        if ((g & 15) != 15 && g + 1 != G) continue;
        const uint b = g / 16;
        const bool there = at.x < 8 || b * 16 + 8 < G;               // half a block of 512 at the end: nobody wrote its last eight groups
        TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            const uint i = (b * 64 + (c >> 1) * 32) * 2 + (c & 1);
            const half4 v = there ? wo[i] : half4(0.0h), t = there ? terms[i] : half4(0.0h);
            TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k) { offs_right[c * 4 + k] = v[k]; offs_left[c * 4 + k] = t[k]; }
        }
        offs.run(offs_left, offs_right, less);
#endif
    }
    const float4 u0 = float4(*(device const packed_float4*) wu), u1 = float4(*(device const packed_float4*)(wu + 16));
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i) sums[i] *= (i & 2) == 0 ? u0 : u1;
#else
    threadgroup half* held = shared + sg * 832;                      // [8 groups][32 columns], [32] float: their blocks' unit, [32 columns][16 groups] the offsets
    threadgroup float* held_units = (threadgroup float*)(held + 256);
    threadgroup half* held_offsets = held + 320;
    device const uchar* mine = w + ulong(col0 + lane) * a.stride;    // the column whose scales the lane unpacks for the simdgroup
    device const uchar* line = w + ulong(col0 + at.y) * a.stride;    // the first of the four whose codes it takes
    for (uint b = 0; b < a.K / 256; ++b)
    {
        const uint base = b * TSG_IR_BLOCK;
        const TsgIrScales s = tsg_ir_scales(mine + base);
        TSG_IR_UNROLL for (ushort j = 0; j < 8; ++j) held[j * 32 + lane] = j < 4 ? s.s0[j] : s.s1[j - 4];
        held_units[lane] = s.unit;
#if TSG_IR_OFFSETS
        threadgroup half4* o = (threadgroup half4*)(held_offsets + lane * 16 + (b & 1) * 8);
        o[0] = s.o0; o[1] = s.o1;
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 part[8];
        TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i) part[i] = 0.0f;
        uint4 low0, low1, high0, high1;
#if TSG_IR_FMT == 13
        TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            device const uint* q = (device const uint*)(line + 8 * c * ulong(a.stride) + base + 16);
            high0[c] = q[at.x / 4]; high1[c] = q[4 + at.x / 4];
        }
#endif
        for (ushort j = 0; j < 8; ++j)
        {
            const uint g = b * 8 + j;
            uint4 w0, w1;
#if TSG_IR_FMT == 8
            TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
            {
                device const uchar* q = line + 8 * c * ulong(a.stride) + base + 34 * j + 2 + at.x;
                w0[c] = tsg_ir_word(q); w1[c] = tsg_ir_word(q + 16);
            }
#elif TSG_IR_FMT == 23
            TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
            {
                const uchar4 e = as_type<uchar4>(((device const uint*)(line + 8 * c * ulong(a.stride) + base + TSG_IR_CODES + 16 * j))[at.x / 4]);
                const uint2 p = uint2(uint(TSG_IR_VALUES[e.x]) | (uint(TSG_IR_VALUES[e.y]) << 16), uint(TSG_IR_VALUES[e.z]) | (uint(TSG_IR_VALUES[e.w]) << 16));
                const uint2 l = p & 0x00ff00ffu, m = (p >> 8) & 0x00ff00ffu;
                w0[c] = ((l.x | (l.x >> 8)) & 0xffffu) | ((l.y | (l.y >> 8)) << 16);
                w1[c] = ((m.x | (m.x >> 8)) & 0xffffu) | ((m.y | (m.y >> 8)) << 16);
            }
#else
            if ((j & 1) == 0)   // two groups' codes share their words
                TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
                {
                    device const uint* q = (device const uint*)(line + 8 * c * ulong(a.stride) + base + TSG_IR_CODES + 16 * j);
                    low0[c] = q[at.x / 4]; low1[c] = q[4 + at.x / 4];
                }
            w0 = (low0 >> (4 * (j & 1))) & 0x0f0f0f0fu; w1 = (low1 >> (4 * (j & 1))) & 0x0f0f0f0fu;
#if TSG_IR_FMT == 13
            w0 |= ((high0 >> j) & 0x01010101u) << 4; w1 |= ((high1 >> j) & 0x01010101u) << 4;
#endif
#endif
            const half4 r = shares[g * 8], c0 = *(threadgroup const half4*)(held + j * 32 + at.x), c1 = *(threadgroup const half4*)(held + j * 32 + 16 + at.x);
            run(w0, w1, codes[g * 64], codes[g * 64 + 32]);
            TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
                part[i] = fma(float4(dots[i * 4], dots[i * 4 + 1], dots[i * 4 + 2], dots[i * 4 + 3]), float4(((i & 2) == 0 ? c0 : c1) * r[(i >> 2) * 2 + (i & 1)]), part[i]);
        }
        const float4 u0 = *(threadgroup const float4*)(held_units + at.x), u1 = *(threadgroup const float4*)(held_units + 16 + at.x);
        TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i) sums[i] = fma(part[i], (i & 2) == 0 ? u0 : u1, sums[i]);
#if TSG_IR_OFFSETS
        const bool whole = (b & 1) == 1, there = whole || at.x < 8;   // (half a block of 512 at the end, as above)
        if (!whole && b + 1 < a.K / 256) continue;
        TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            const half4 v = there ? *(threadgroup const half4*)(held_offsets + (at.y + 8 * c) * 16 + at.x) : half4(0.0h), t = there ? terms[(b / 2 * 64 + (c >> 1) * 32) * 2 + (c & 1)] : half4(0.0h);
            TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k) { offs_right[c * 4 + k] = v[k]; offs_left[c * 4 + k] = t[k]; }
        }
        offs.run(offs_left, offs_right, less);
#endif
    }
#endif
    const float4 unit = units[tile * 8 + at.y];
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        const float u = unit[(i >> 2) * 2 + (i & 1)];
#if TSG_IR_OFFSETS
        sums[i] = (sums[i] * TSG_IR_BACK - float4(less[i * 4], less[i * 4 + 1], less[i * 4 + 2], less[i * 4 + 3])) * u;
#else
        sums[i] *= TSG_IR_BACK * u;
#endif
    }
#if TSG_IR_THEN == 0
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        const uint row = tile * 32 + (i >> 2) * 16 + (i & 1) * 8 + at.y;
        if (row < a.rows) *(device float4*)((device float*)out + ulong(row) * a.N + col0 + (i >> 1 & 1) * 16 + at.x) = sums[i];
    }
#else
    // The bounded square of the values, and what they round to as the next product's rows: its group col0 / 32.
    const float inverse_limit = 1.0f / a.limit;
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        const float4 v = a.limit * fast::tanh(clamp(sums[i] * inverse_limit, 0.0f, 16.0f));   // (see tsg_int8_experts.metal)
        sums[i] = v * v;
    }
    float4 peak;                                                     // of rows y, y + 8, y + 16, y + 24
    TSG_IR_UNROLL for (ushort r = 0; r < 4; ++r)
    {
        const float4 v = max(sums[(r >> 1) * 4 + (r & 1)], sums[(r >> 1) * 4 + 2 + (r & 1)]);
        peak[r] = max(max(v.x, v.y), max(v.z, v.w));
    }
    peak = max(peak, simd_shuffle_xor(peak, 1));
    peak = max(peak, simd_shuffle_xor(peak, 8));
    const float4 inverse = select(127.0f / peak, float4(0.0f), peak <= 0.0f);
    const uint next = a.N / 32, blocks = (next + 15) / 16, group = col0 / 32;
    const ulong tiles = (a.rows + 31) / 32, g = ulong(tile) * next + group, block = ulong(tile) * blocks + group / 16;
    device uint4* to_codes = (device uint4*)out;
    device half4* to_shares = (device half4*)(to_codes + tiles * next * 64);
    device half* to_terms = (device half*)(to_shares + tiles * next * 8);
    device float4* to_units = (device float4*)(to_terms + tiles * blocks * 512);
    int4 sum = 0;
    TSG_IR_UNROLL for (ushort f = 0; f < 2; ++f)
    {
        uint4 four;
        TSG_IR_UNROLL for (ushort i = 0; i < 4; ++i)
        {
            const int4 c = int4(rint(sums[f * 4 + i] * inverse[2 * f + (i & 1)]));
            four[i] = as_type<uint>(char4(c));
            sum[2 * f + (i & 1)] += c.x + c.y + c.z + c.w;
        }
        to_codes[(g * 2 + f) * 32 + lane] = four;
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    if (at.x != 0) return;
    const float most = a.limit * a.limit;
    to_shares[g * 8 + at.y] = half4(peak / most * TSG_IR_MOST);
    TSG_IR_UNROLL for (ushort r = 0; r < 4; ++r)
        to_terms[((block * 2 + (r >> 1)) * 32 + tsg_ir_lane_of((group >> 2) & 3, at.y)) * 8 + (r & 1) * 4 + (group & 3)] = half(peak[r] / (127.0f * most) * float(sum[r]));
    if (group == 0) to_units[tile * 8 + at.y] = float4(most);
#endif
}
#endif
