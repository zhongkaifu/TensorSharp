// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt's dense products in INT8 on the M5's neural accelerators: tsg_metal_int8_rows.mm.
//
//   tsg_ir_round   the rows, once for every matrix that reads them: 32 inputs at a time against their own peak, code = rint(x 127 / peak).
//   tsg_ir_tile    a simdgroup computes 32 rows by 32 columns, 32 inputs a step: matmul2d INT8 x INT8 -> INT32 on operands in registers, then a
//                  fold of the 512 sums by row scale times column scale. The matrix is read as its file has it: Q4_K, Q5_K (whose groups of 32 have
//                  an offset too: a product in halves of the columns' offsets and the rows' sums, 16 groups at a time) and IQ4_XS.
//
// ggml-cuda and ggml-cpu round a K-quant product's rows the same way (32 inputs a scale there, 256 here on a CPU); ggml-metal computes them in halves.
// The accelerators do 32 TMAC/s in INT8 on an M5 Pro against 16 in halves; with a fold every 32 inputs 25 are left. These tiles reach 19, ggml-metal's 10.
//
// Rounded rows, behind each other, for T tiles of 32 rows, G groups of 32 inputs and B blocks of 512:
//   codes  [T][G][2][32] of uint4: the tile's rows by 16, a lane's 16 codes of matmul2d's left operand
//   sizes  [T][G][8] of float4: the scales (peak / 127) of rows y, y + 8, y + 16 and y + 24
//   terms  [T][B][2][32] of two half4: scale times the sum of the codes, over 16 groups, as the left operand of the offsets' product, in units of
//   units  [T][8] of float4: like sizes, the largest peak of a row, so that no term is larger than 32
// (The offsets' products add up over the whole row in the accelerator's registers: folding them once a block took 13 to 20% more.)
//
// A feed-forward's activation belongs to its up product: the 32 columns of a tile are one group of the down product's inputs, and a lane's values
// lie where that product's left operand wants them. So the tile writes rounded rows, and the F32 ones are never stored.
//
// The ideas are Splash's (tsm/NOTICE.md; none of its code was taken): INT8 tiles of 32 x 32, the offsets as one product in halves, the activation
// at the end of the product.
//
// Compiled once a format and use: TSG_IR_FMT (the ggml type's number; 0: tsg_ir_round and the probe), TSG_IR_S the simdgroups of a threadgroup, which
// take row tiles of the same columns, so that they read the same weights at about the same time; TSG_IR_THEN 1: the bounded square and rounded rows.

#ifndef TSG_IR_FMT
#define TSG_IR_FMT 0
#endif
#ifndef TSG_IR_S
#define TSG_IR_S 4
#endif
#ifndef TSG_IR_THEN
#define TSG_IR_THEN 0
#endif
#define TSG_IR_UNROLL _Pragma("clang loop unroll(full)")

struct TsgIrArgs
{
    uint K, N, rows, stride;    // the matrix, the rows, and floats (tsg_ir_round) or bytes of the matrix (tsg_ir_tile) from one row to the next
    float limit;                // the activation's
};

// Lane l's elements of the operands, as in tsg_step_tile.metal: four neighbours along the first axis, from .x on, in line .y of eight.
static inline ushort2 tsg_ir_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }
static inline ushort tsg_ir_lane_of(ushort quarter, ushort line) { return (quarter & 1) | ((line & 3) << 1) | ((quarter >> 1) << 3) | ((line >> 2) << 4); }

#if TSG_IR_FMT == 0

// Counts what a lane finds elsewhere than the kernels look for it.
template <typename T, typename D>
static inline bool tsg_ir_there(ushort lane)
{
    constexpr auto form = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<form, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<T, T, D>();
    auto r = op.template get_right_input_cooperative_tensor<T, T, D>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), D>();
    const ushort2 at = tsg_ir_lane(lane);
    const auto there = [&](thread const auto& t, ushort i, ushort lines) {
        const auto e = t.get_multidimensional_index(i);
        return t.is_valid_element(i) && uint(e[0]) == uint(i / (4 * lines) * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i % (4 * lines) / 4 * 8);
    };
    bool ok = l.get_capacity() == 16 && r.get_capacity() == 32 && v.get_capacity() == 16;
    for (ushort i = 0; ok && i < 16; ++i) ok = there(l, i, 2) && there(v, i, 2);
    for (ushort i = 0; ok && i < 32; ++i) ok = there(r, i, 4);
    return ok;
}
template <typename T, typename D>
static inline bool tsg_ir_there_16(ushort lane)
{
    constexpr auto form = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<form, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<T, T, D>();
    auto r = op.template get_right_input_cooperative_tensor<T, T, D>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), D>();
    const ushort2 at = tsg_ir_lane(lane);
    const auto there = [&](thread const auto& t, ushort i, ushort lines) {
        const auto e = t.get_multidimensional_index(i);
        return t.is_valid_element(i) && uint(e[0]) == uint(i / (4 * lines) * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i % (4 * lines) / 4 * 8);
    };
    bool ok = l.get_capacity() == 8 && r.get_capacity() == 16 && v.get_capacity() == 16;
    for (ushort i = 0; ok && i < 16; ++i) ok = (i >= 8 || there(l, i, 2)) && there(r, i, 4) && there(v, i, 2);
    return ok;
}
kernel void tsg_ir_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    // (32 INT8 inputs: these tiles and the experts'; 16 halves: the offsets' product; 16 INT8 inputs: experts with a scale for each 16.)
    if (width != 32 || !tsg_ir_there<int8_t, int32_t>(lane) || !tsg_ir_there_16<half, float>(lane) || !tsg_ir_there_16<int8_t, int32_t>(lane))
        atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// A threadgroup is a row (of whole tiles: past the last one zeros), a simdgroup every so many-th 128 of its inputs, a lane four neighbours in one of
// their four groups. `held`: the groups' terms before their unit is known, then each simdgroup's largest peak.
kernel void tsg_ir_round(constant TsgIrArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device uint* codes [[buffer(2)]], device float* sizes [[buffer(3)]],
                         device half* terms [[buffer(4)]], device float* units [[buffer(5)]], threadgroup float* held [[threadgroup(0)]],
                         uint row [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort simdgroups [[simdgroups_per_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]])
{
    const uint G = a.K / 32, B = (G + 15) / 16;
    const ushort f = (row >> 4) & 1, h = (row >> 3) & 1, y = row & 7, in_group = lane & 7;
    const bool there = row < a.rows;
    device const packed_float4* from = (device const packed_float4*)(x + ulong(there ? row : 0) * a.stride);
    codes += (ulong(row / 32) * G * 2 + f) * 128 + tsg_ir_lane_of((in_group >> 1 & 1) * 2 + (in_group & 1), y) * 4 + (in_group >> 2) * 2 + h;
    sizes += (ulong(row / 32) * G * 8 + y) * 4 + 2 * f + h;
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
        if (in_group == 0)
        {
            sizes[ulong(g) * 32] = peak / 127.0f;
            held[g] = peak / 127.0f * float(sum);
        }
    }
    most = simd_max(most);
    if (lane == 0) held[G + sg] = most;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float unit = 0.0f;
    for (ushort i = 0; i < simdgroups; ++i) unit = max(unit, held[G + i]);
    terms += (ulong(row / 32) * B * 2 + f) * 256 + h * 4;
    for (uint g = sg * 32 + lane; g < G; g += simdgroups * 32)
        terms[ulong(g / 16) * 512 + tsg_ir_lane_of((g >> 2) & 3, y) * 8 + (g & 3)] = half(unit > 0.0f ? held[g] / unit : 0.0f);
    if (sg == 0 && lane == 0) units[(row / 32 * 8 + y) * 4 + 2 * f + h] = unit;
}

#else

#if TSG_IR_FMT == 12          // Q4_K: scale and offset, their 6-bit factors a group (12 bytes), 4-bit codes
constant constexpr uint TSG_IR_BLOCK = 144, TSG_IR_CODES = 16;
#elif TSG_IR_FMT == 13        // Q5_K: the same, the codes' fifth bits, then their low four
constant constexpr uint TSG_IR_BLOCK = 176, TSG_IR_CODES = 48;
#elif TSG_IR_FMT == 23        // IQ4_XS: scale, its factors' two high bits, their four low ones, 4-bit indices into a table
constant constexpr uint TSG_IR_BLOCK = 136, TSG_IR_CODES = 8;
constant constexpr char TSG_IR_VALUES[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
#endif
#define TSG_IR_OFFSETS (TSG_IR_FMT == 12 || TSG_IR_FMT == 13)

constexpr constant auto kTsgIrCodes = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
constexpr constant auto kTsgIrTerms = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// Four neighbouring codes of one group of 32 in the low bytes of the words that hold them.
static inline uint tsg_ir_codes(uint word, uint high, ushort group)
{
    uint v = (word >> (4 * (group & 1))) & 0x0f0f0f0fu;
#if TSG_IR_FMT == 13
    v |= ((high >> group) & 0x01010101u) << 4;
#endif
    return v;
}

kernel void tsg_ir_tile(constant TsgIrArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const uint4* codes [[buffer(2)]], device const float4* sizes [[buffer(3)]],
                        device const half4* terms [[buffer(4)]], device const float4* units [[buffer(5)]], device uchar* out [[buffer(6)]],
                        threadgroup float* shared [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]])
{
    const uint tile = tg.x * TSG_IR_S + sg, col0 = tg.y * 32, G = a.K / 32, B = (G + 15) / 16;
    if (tile * 32 >= a.rows) return;
    threadgroup float* scales = shared + sg * 512;                   // [8 groups][32 columns]
    threadgroup half* offsets = (threadgroup half*)(scales + 256);   // [32 columns][16 groups]
    const ushort2 at = tsg_ir_lane(lane);
    matmul2d<kTsgIrCodes, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto dots = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
#if TSG_IR_OFFSETS
    matmul2d<kTsgIrTerms, execution_simdgroup> offs;
    auto offs_left = offs.template get_left_input_cooperative_tensor<half, half, float>();
    auto offs_right = offs.template get_right_input_cooperative_tensor<half, half, float>();
    auto less0 = offs.template get_destination_cooperative_tensor<decltype(offs_left), decltype(offs_right), float>();   // (no arrays of these)
    auto less1 = offs.template get_destination_cooperative_tensor<decltype(offs_left), decltype(offs_right), float>();
    TSG_IR_UNROLL for (ushort i = 0; i < 16; ++i) { less0[i] = 0.0f; less1[i] = 0.0f; }
#endif
    float4 sums[8];                                                  // [2 fragments][2 column halves][2 rows]
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i) sums[i] = 0.0f;
    device const uchar* mine = w + ulong(col0 + lane) * a.stride;    // the column whose scales the lane unpacks for the simdgroup
    device const uchar* line = w + ulong(col0 + at.y) * a.stride;    // the first of the four whose codes it takes
    codes += ulong(tile) * G * 64 + lane;
    sizes += ulong(tile) * G * 8 + at.y;
    terms += (ulong(tile) * B * 64 + lane) * 2;
    for (uint b = 0; b < a.K / 256; ++b)
    {
        const uint base = b * TSG_IR_BLOCK;
#if TSG_IR_OFFSETS
        const uint4 h = uint4(*(device const packed_uint4*)(mine + base));
        const half2 d = as_type<half2>(h.x);
        const uint2 s = uint2(h.y & 0x3f3f3f3fu, (h.w & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u)), m = uint2(h.z & 0x3f3f3f3fu, ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u));
        const float4 s0 = float4(as_type<uchar4>(s.x)) * float(d.x), s1 = float4(as_type<uchar4>(s.y)) * float(d.x);
        threadgroup half4* to = (threadgroup half4*)(offsets + lane * 16 + (b & 1) * 8);
        to[0] = half4(as_type<uchar4>(m.x)) * d.y;
        to[1] = half4(as_type<uchar4>(m.y)) * d.y;
#else
        const uint2 h = uint2(*(device const packed_uint2*)(mine + base));
        const float d = float(as_type<half2>(h.x).x);
        const uint low0 = h.y & 0xffffu, low1 = h.y >> 16, top = h.x >> 16;
        const uint4 at4 = uint4(0, 4, 8, 12), at2 = uint4(0, 2, 4, 6);
        const float4 s0 = (float4(((uint4(low0) >> at4) & 15) | (((uint4(top) >> at2) & 3) << 4)) - 32.0f) * d,
                     s1 = (float4(((uint4(low1) >> at4) & 15) | (((uint4(top) >> (at2 + 8)) & 3) << 4)) - 32.0f) * d;
#endif
        TSG_IR_UNROLL for (ushort j = 0; j < 4; ++j) { scales[j * 32 + lane] = s0[j]; scales[(4 + j) * 32 + lane] = s1[j]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint held[8], high[8];
#if TSG_IR_FMT == 13
        TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            device const uint* q = (device const uint*)(line + 8 * c * ulong(a.stride) + base + 16);
            high[c * 2] = q[at.x / 4];
            high[c * 2 + 1] = q[4 + at.x / 4];
        }
#else
        TSG_IR_UNROLL for (ushort c = 0; c < 8; ++c) high[c] = 0;
#endif
        for (ushort j = 0; j < 8; ++j)
        {
#if TSG_IR_FMT == 23
            TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
            {
                const uint v = ((device const uint*)(line + 8 * c * ulong(a.stride) + base + TSG_IR_CODES + 16 * j))[at.x / 4];
                TSG_IR_UNROLL for (ushort p = 0; p < 2; ++p) TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k)
                    right[p * 16 + c * 4 + k] = TSG_IR_VALUES[(v >> (8 * k + 4 * p)) & 15];
            }
            (void) held; (void) high;
#else
            if ((j & 1) == 0)   // two groups' codes share their words
                TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
                {
                    device const uint* q = (device const uint*)(line + 8 * c * ulong(a.stride) + base + TSG_IR_CODES + 16 * j);
                    held[c * 2] = q[at.x / 4];
                    held[c * 2 + 1] = q[4 + at.x / 4];
                }
            TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c) TSG_IR_UNROLL for (ushort p = 0; p < 2; ++p)
            {
                const char4 e = as_type<char4>(tsg_ir_codes(held[c * 2 + p], high[c * 2 + p], j));
                TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k) right[p * 16 + c * 4 + k] = e[k];
            }
#endif
            const uint g = b * 8 + j;
            const float4 row = sizes[g * 8];
            const float4 c0 = *(threadgroup const float4*)(scales + j * 32 + at.x), c1 = *(threadgroup const float4*)(scales + j * 32 + 16 + at.x);
            TSG_IR_UNROLL for (ushort f = 0; f < 2; ++f)
            {
                const uint4 four = codes[g * 64 + f * 32];
                TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k)
                {
                    const char4 e = as_type<char4>(four[k]);
                    TSG_IR_UNROLL for (ushort i = 0; i < 4; ++i) left[k * 4 + i] = e[i];
                }
                op.run(left, right, dots);
                TSG_IR_UNROLL for (ushort i = 0; i < 4; ++i)
                    sums[f * 4 + i] = fma(float4(dots[i * 4], dots[i * 4 + 1], dots[i * 4 + 2], dots[i * 4 + 3]), (i < 2 ? c0 : c1) * row[2 * f + (i & 1)], sums[f * 4 + i]);
            }
        }
#if TSG_IR_OFFSETS
        const bool whole = (b & 1) == 1, there = whole || at.x < 8;   // half a block of 512 at the end: its last eight groups are none
        if (!whole && b + 1 < a.K / 256) continue;
        TSG_IR_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            const half4 v = there ? *(threadgroup const half4*)(offsets + (at.y + 8 * c) * 16 + at.x) : half4(0.0h);
            TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k) offs_right[c * 4 + k] = v[k];
        }
        TSG_IR_UNROLL for (ushort f = 0; f < 2; ++f)
        {
            const half4 t0 = there ? terms[(b / 2 * 64 + f * 32) * 2] : half4(0.0h), t1 = there ? terms[(b / 2 * 64 + f * 32) * 2 + 1] : half4(0.0h);
            TSG_IR_UNROLL for (ushort k = 0; k < 4; ++k) { offs_left[k] = t0[k]; offs_left[4 + k] = t1[k]; }
            if (f == 0) offs.run(offs_left, offs_right, less0);
            else offs.run(offs_left, offs_right, less1);
        }
#endif
    }
#if TSG_IR_OFFSETS
    const float4 row_unit = units[tile * 8 + at.y];
    TSG_IR_UNROLL for (ushort i = 0; i < 4; ++i)
    {
        sums[i] = fma(float4(less0[i * 4], less0[i * 4 + 1], less0[i * 4 + 2], less0[i * 4 + 3]), float4(-row_unit[i & 1]), sums[i]);
        sums[4 + i] = fma(float4(less1[i * 4], less1[i * 4 + 1], less1[i * 4 + 2], less1[i * 4 + 3]), float4(-row_unit[2 + (i & 1)]), sums[4 + i]);
    }
#endif
#if TSG_IR_THEN == 0
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        const uint row = tile * 32 + (i >> 2) * 16 + (i & 1) * 8 + at.y;
        if (row < a.rows) *(device float4*)((device float*)out + ulong(row) * a.N + col0 + (i >> 1 & 1) * 16 + at.x) = sums[i];
    }
#else
    // The bounded square of the values, and what they round to as the next product's rows: its group col0 / 32.
    TSG_IR_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        const float4 v = a.limit * precise::tanh(clamp(sums[i] / a.limit, 0.0f, 16.0f));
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
    const float4 inverse = select(127.0f / peak, float4(0.0f), peak <= 0.0f), scale = peak / 127.0f;
    const uint next = a.N / 32, blocks = (next + 15) / 16, group = col0 / 32;
    const ulong tiles = (a.rows + 31) / 32, g = ulong(tile) * next + group, block = ulong(tile) * blocks + group / 16;
    device uint4* to_codes = (device uint4*)out;
    device float4* to_sizes = (device float4*)(to_codes + tiles * next * 64);
    device half* to_terms = (device half*)(to_sizes + tiles * next * 8);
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
    const float unit = a.limit * a.limit;
    to_sizes[g * 8 + at.y] = scale;
    TSG_IR_UNROLL for (ushort r = 0; r < 4; ++r)
        to_terms[((block * 2 + (r >> 1)) * 32 + tsg_ir_lane_of((group >> 2) & 3, at.y)) * 8 + (r & 1) * 4 + (group & 3)] = half(scale[r] / unit * float(sum[r]));
    if (group == 0) to_units[tile * 8 + at.y] = float4(unit);
#endif
}
#endif
