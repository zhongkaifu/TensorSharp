// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Full attention, softmax(q k^T scale) v without a mask: every row reads every cell (TSG_GRAPH_FULL_ATTENTION, the towers of pictures
// and sound). The keys and values first become halves without gaps, head by head. Then a simdgroup takes 16 rows of one head past
// all the cells, 32 at a time, on the tensor API with every operand in registers: no threadgroup memory and no barrier, so the
// matrix units set the pace. ggml-metal's tensor kernel keeps its tiles in threadgroup memory and takes heads of 64, 128, 192,
// 256, 512 and 576 values; a 72-wide head, the usual one of a picture tower, runs on its 8 x 8 simdgroup matrices. An M5 Pro computes
// 16 such heads of 2,304 rows in 0.9 ms here and in 5.4 ms there. (Tiles of 32 rows took half as long again, and queries kept in
// threadgroup memory were no faster at 64 to 96 values a head and slower at 128.)
//
// The scores of 32 cells become weights against the largest score that the row has met so far. When a larger one comes, by more than
// 8 (e^8 is a half), what the row has summed up is scaled down to it: one pass over the cells, and a row's bits do not depend on the
// other rows.
struct TsgFullAttnHalvesArgs { uint parts, cells, row, head; };   // values from one cell to the next, from one head to the next
struct TsgFullAttnArgs { uint rows, cells, heads, share, q_row, q_head; float scale; };   // `share`: query heads a key/value head

#define TSG_UNROLL _Pragma("clang loop unroll(full)")

static inline half4 tsg_full_attn_half(device const float* x) { return half4(float4(*(device const packed_float4*)x)); }
static inline half4 tsg_full_attn_half(device const half* x) { return half4(*(device const packed_half4*)x); }

// Keys or values [8 parts, cells, heads] as halves [head][cell][value]: a thread takes eight. Grid (parts * cells, heads).
template <typename T>
kernel void tsg_full_attn_halves(constant TsgFullAttnHalvesArgs& a [[buffer(0)]], device const T* x [[buffer(1)]], device half* h [[buffer(2)]],
                                 uint2 at [[thread_position_in_grid]])
{
    device const T* from = x + ulong(at.y) * a.head + ulong(at.x / a.parts) * a.row + at.x % a.parts * 8;
    device packed_half4* to = (device packed_half4*)(h + (ulong(at.y) * a.cells * a.parts + at.x) * 8);
    to[0] = packed_half4(tsg_full_attn_half(from));
    to[1] = packed_half4(tsg_full_attn_half(from + 4));
}
template [[host_name("tsg_full_attn_halves_f32")]] kernel decltype(tsg_full_attn_halves<float>) tsg_full_attn_halves<float>;
template [[host_name("tsg_full_attn_halves_f16")]] kernel decltype(tsg_full_attn_halves<half>) tsg_full_attn_halves<half>;

// A lane's elements of a cooperative matrix: four neighbours along the first axis, from .x on, in line .y of eight; further quads of it
// lie 16 on along the first axis or 8 lines on. The matrices of the kernel below, by the number of a lane's element:
//   16 rows, 32 (16) columns: 8 c + 4 r + i  is column 16 c + x + i of row y + 8 r        a left operand, a result
//   32 rows, 32 (16) columns, turned: 16 c + 4 r + i, the same                             the keys of 32 cells
//   32 rows, 32 columns: 8 c + 4 (r % 2) + 16 (r / 2) + i, the same; 16 columns: 4 r + i   the values of 32 cells
static inline ushort2 tsg_full_attn_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }

template <int N, int K, bool Turned>
struct TsgFullAttnProduct
{
    static constexpr constant matmul2d_descriptor form = matmul2d_descriptor(16, N, K, false, Turned, false, matmul2d_descriptor::mode::multiply_accumulate);
    typedef matmul2d<form, execution_simdgroup> op;
};

template <int N, int K, bool Turned>
static inline bool tsg_full_attn_layout_of(ushort lane)
{
    typename TsgFullAttnProduct<N, K, Turned>::op op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const ushort2 at = tsg_full_attn_lane(lane);
    constexpr ushort columns = Turned ? K : N, lines = (Turned ? N : K) / 8;   // of the right operand
    bool ok = l.get_capacity() == K / 2 && r.get_capacity() == columns * lines / 4 && v.get_capacity() == N / 2;
    for (ushort i = 0; ok && i < K / 2; ++i)
    {
        const auto e = l.get_multidimensional_index(i);
        ok = l.is_valid_element(i) && uint(e[0]) == uint(i / 8 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 % 2 * 8);
    }
    for (ushort i = 0; ok && i < N / 2; ++i)
    {
        const auto e = v.get_multidimensional_index(i);
        ok = v.is_valid_element(i) && uint(e[0]) == uint(i / 8 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 % 2 * 8);
    }
    for (ushort c = 0; ok && c < columns / 16; ++c)
        for (ushort line = 0; ok && line < lines; ++line)
            for (ushort i = 0; ok && i < 4; ++i)
            {
                const ushort n = (Turned || columns == 16 ? c * 16 + line * 4 : c * 8 + line % 2 * 4 + line / 2 * 16) + i;
                const auto e = r.get_multidimensional_index(n);
                ok = r.is_valid_element(n) && uint(e[0]) == uint(c * 16 + at.x + i) && uint(e[1]) == uint(at.y + line * 8);
            }
    return ok;
}

// Tells the host whether this device keeps the matrices so.
kernel void tsg_full_attn_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    const bool ok = width == 32 && tsg_full_attn_layout_of<32, 32, true>(lane) && tsg_full_attn_layout_of<32, 16, true>(lane)
        && tsg_full_attn_layout_of<32, 32, false>(lane) && tsg_full_attn_layout_of<16, 32, false>(lane);
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// Threadgroup (x, y): rows 16 S x and on of head y, S the simdgroups of a threadgroup, which take 16 each. y [D, heads, rows].
template <ushort D>
kernel void tsg_full_attn(constant TsgFullAttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], device const half* k [[buffer(2)]],
                          device const half* v [[buffer(3)]], device float* y [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                          ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]])
{
    constexpr ushort Runs = D / 32, Rest = D % 32;   // of 32 values, then one of 16 whose last ones are zeros
    static_assert(Runs >= 1 && Runs <= 4 && Rest <= 16 && D % 8 == 0, "a head of 32 to 128 values");
    const ushort2 at = tsg_full_attn_lane(lane);
    const uint first = (tg.x * sgs + sg) * 16;
    if (first >= a.rows) return;
    const uint row[2] = { first + at.y, first + at.y + 8 };
    const bool live[2] = { row[0] < a.rows, row[1] < a.rows }, held = at.x < Rest;   // `held`: these columns of the last run exist
    const ulong from = ulong(tg.y / a.share) * a.cells * D + at.x;
    device const half* ks = k + from;
    device const half* vs = v + from;

    // The lane's part of the 16 rows, scaled.
    half4 own[2 * Runs + 1][2];
    TSG_UNROLL for (ushort r = 0; r < 2; ++r)
    {
        device const float* x = q + ulong(tg.y) * a.q_head + ulong(live[r] ? row[r] : first) * a.q_row + at.x;
        TSG_UNROLL for (ushort c = 0; c < 2 * Runs; ++c) own[c][r] = live[r] ? half4(float4(*(device const packed_float4*)(x + 16 * c)) * a.scale) : half4(0.0h);
        own[2 * Runs][r] = live[r] && held ? half4(float4(*(device const packed_float4*)(x + 32 * Runs)) * a.scale) : half4(0.0h);
    }

    typename TsgFullAttnProduct<32, 32, true>::op score;
    typename TsgFullAttnProduct<32, 16, true>::op score_rest;
    typename TsgFullAttnProduct<32, 32, false>::op weigh;
    typename TsgFullAttnProduct<16, 32, false>::op weigh_rest;
    auto queries = score.template get_left_input_cooperative_tensor<half, half, float>();
    auto keys = score.template get_right_input_cooperative_tensor<half, half, float>();
    auto queries_rest = score_rest.template get_left_input_cooperative_tensor<half, half, float>();
    auto keys_rest = score_rest.template get_right_input_cooperative_tensor<half, half, float>();
    auto weights = weigh.template get_left_input_cooperative_tensor<half, half, float>();
    auto values = weigh.template get_right_input_cooperative_tensor<half, half, float>();
    auto values_rest = weigh_rest.template get_right_input_cooperative_tensor<half, half, float>();
    // The weighted sums of the values so far, a run of columns each.
    auto y0 = weigh.template get_destination_cooperative_tensor<decltype(weights), decltype(values), float>();
    auto y1 = y0, y2 = y0, y3 = y0;
    auto y_rest = weigh_rest.template get_destination_cooperative_tensor<decltype(weights), decltype(values_rest), float>();
    TSG_UNROLL for (ushort i = 0; i < 16; ++i) { y0[i] = 0.0f; y1[i] = 0.0f; y2[i] = 0.0f; y3[i] = 0.0f; }
    TSG_UNROLL for (ushort i = 0; i < 8; ++i) y_rest[i] = 0.0f;
    float most[2] = { -1e30f, -1e30f }, total[2] = { 0.0f, 0.0f };   // the row's largest score so far, and this lane's weights of it

    for (uint c = 0; c < a.cells; c += 32)
    {
        const uint4 cell = min(c + at.y + uint4(0, 8, 16, 24), a.cells - 1);
        auto scores = score.template get_destination_cooperative_tensor<decltype(queries), decltype(keys), float>();
        TSG_UNROLL for (ushort i = 0; i < 16; ++i) scores[i] = 0.0f;
        TSG_UNROLL for (ushort run = 0; run < Runs; ++run)
        {
            TSG_UNROLL for (ushort h = 0; h < 2; ++h)
            {
                TSG_UNROLL for (ushort r = 0; r < 2; ++r) TSG_UNROLL for (ushort i = 0; i < 4; ++i) queries[h * 8 + r * 4 + i] = own[2 * run + h][r][i];
                TSG_UNROLL for (ushort j = 0; j < 4; ++j)
                {
                    const half4 x = half4(*(device const packed_half4*)(ks + ulong(cell[j]) * D + run * 32 + h * 16));
                    TSG_UNROLL for (ushort i = 0; i < 4; ++i) keys[h * 16 + j * 4 + i] = x[i];
                }
            }
            score.run(queries, keys, scores);
        }
        if (Rest > 0)
        {
            TSG_UNROLL for (ushort r = 0; r < 2; ++r) TSG_UNROLL for (ushort i = 0; i < 4; ++i) queries_rest[r * 4 + i] = own[2 * Runs][r][i];
            TSG_UNROLL for (ushort j = 0; j < 4; ++j)
            {
                const half4 x = held ? half4(*(device const packed_half4*)(ks + ulong(cell[j]) * D + Runs * 32)) : half4(0.0h);
                TSG_UNROLL for (ushort i = 0; i < 4; ++i) keys_rest[j * 4 + i] = x[i];
            }
            score_rest.run(queries_rest, keys_rest, scores);
        }

        float4 s[2][2];
        float top[2];
        const bool last = c + 32 > a.cells;
        TSG_UNROLL for (ushort r = 0; r < 2; ++r)
        {
            TSG_UNROLL for (ushort h = 0; h < 2; ++h)
            {
                TSG_UNROLL for (ushort i = 0; i < 4; ++i) s[r][h][i] = scores[h * 8 + r * 4 + i];
                if (last) s[r][h] = select(s[r][h], float4(-1e30f), c + at.x + h * 16 + uint4(0, 1, 2, 3) >= a.cells);
            }
            const float4 m = max(s[r][0], s[r][1]);
            top[r] = max(max(m.x, m.y), max(m.z, m.w));
        }
        if (simd_any(top[0] > most[0] + 8.0f || top[1] > most[1] + 8.0f))
        {
            TSG_UNROLL for (ushort r = 0; r < 2; ++r)
            {
                // The lanes of a row differ in bits 0 and 3.
                top[r] = max(top[r], simd_shuffle_xor(top[r], ushort(1)));
                top[r] = max(top[r], simd_shuffle_xor(top[r], ushort(8)));
                const bool grows = top[r] > most[r] + 8.0f;
                const float keep = grows ? exp(most[r] - top[r]) : 1.0f;
                if (grows) most[r] = top[r];
                total[r] *= keep;
                TSG_UNROLL for (ushort h = 0; h < 2; ++h) TSG_UNROLL for (ushort i = 0; i < 4; ++i)
                {
                    const ushort e = h * 8 + r * 4 + i;
                    y0[e] *= keep;
                    if (Runs > 1) y1[e] *= keep;
                    if (Runs > 2) y2[e] *= keep;
                    if (Runs > 3) y3[e] *= keep;
                }
                if (Rest > 0) TSG_UNROLL for (ushort i = 0; i < 4; ++i) y_rest[r * 4 + i] *= keep;
            }
        }
        TSG_UNROLL for (ushort r = 0; r < 2; ++r) TSG_UNROLL for (ushort h = 0; h < 2; ++h)
        {
            const half4 p = half4(exp(s[r][h] - most[r]));
            TSG_UNROLL for (ushort i = 0; i < 4; ++i) weights[h * 8 + r * 4 + i] = p[i];
            total[r] += dot(float4(p), 1.0f);
        }
#define TSG_FULL_ATTN_WEIGH(sums, part) \
        TSG_UNROLL for (ushort j = 0; j < 4; ++j) TSG_UNROLL for (ushort h = 0; h < 2; ++h) \
        { \
            const half4 x = half4(*(device const packed_half4*)(vs + ulong(cell[j]) * D + part * 32 + h * 16)); \
            TSG_UNROLL for (ushort i = 0; i < 4; ++i) values[h * 8 + j % 2 * 4 + j / 2 * 16 + i] = x[i]; \
        } \
        weigh.run(weights, values, sums);
        TSG_FULL_ATTN_WEIGH(y0, 0)
        if (Runs > 1) { TSG_FULL_ATTN_WEIGH(y1, 1) }
        if (Runs > 2) { TSG_FULL_ATTN_WEIGH(y2, 2) }
        if (Runs > 3) { TSG_FULL_ATTN_WEIGH(y3, 3) }
#undef TSG_FULL_ATTN_WEIGH
        if (Rest > 0)
        {
            TSG_UNROLL for (ushort j = 0; j < 4; ++j)
            {
                const half4 x = held ? half4(*(device const packed_half4*)(vs + ulong(cell[j]) * D + Runs * 32)) : half4(0.0h);
                TSG_UNROLL for (ushort i = 0; i < 4; ++i) values_rest[j * 4 + i] = x[i];
            }
            weigh_rest.run(weights, values_rest, y_rest);
        }
    }

    TSG_UNROLL for (ushort r = 0; r < 2; ++r)
    {
        total[r] += simd_shuffle_xor(total[r], ushort(1));
        total[r] += simd_shuffle_xor(total[r], ushort(8));
        if (!live[r]) continue;
        const float by = 1.0f / total[r];
        device float* to = y + (ulong(row[r]) * a.heads + tg.y) * D + at.x;
        TSG_UNROLL for (ushort h = 0; h < 2; ++h)
        {
            const ushort e = h * 8 + r * 4;
            *(device packed_float4*)(to + h * 16) = packed_float4(float4(y0[e], y0[e + 1], y0[e + 2], y0[e + 3]) * by);
            if (Runs > 1) *(device packed_float4*)(to + 32 + h * 16) = packed_float4(float4(y1[e], y1[e + 1], y1[e + 2], y1[e + 3]) * by);
            if (Runs > 2) *(device packed_float4*)(to + 64 + h * 16) = packed_float4(float4(y2[e], y2[e + 1], y2[e + 2], y2[e + 3]) * by);
            if (Runs > 3) *(device packed_float4*)(to + 96 + h * 16) = packed_float4(float4(y3[e], y3[e + 1], y3[e + 2], y3[e + 3]) * by);
        }
        if (Rest > 0 && held) *(device packed_float4*)(to + Runs * 32) = packed_float4(float4(y_rest[r * 4], y_rest[r * 4 + 1], y_rest[r * 4 + 2], y_rest[r * 4 + 3]) * by);
    }
}
#define TSG_FULL_ATTN(D) template [[host_name("tsg_full_attn_" #D)]] kernel decltype(tsg_full_attn<D>) tsg_full_attn<D>;
TSG_FULL_ATTN(64)
TSG_FULL_ATTN(72)
TSG_FULL_ATTN(80)
TSG_FULL_ATTN(96)
TSG_FULL_ATTN(128)
#undef TSG_UNROLL
