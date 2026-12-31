// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// GraphProgram.TokenInt8Activations on ggml_metal (tsg_metal_w4a8.mm): a product W x of an INT4 weight quantized in groups of
// 256 (tsg_int4_groups.h's packed copy) and a step's tokens, each group of 256 of a token's values rounded to int8 against its
// own peak. Such weights are trained with int8 activations at one scale a token (Muse-Glimmer 1.5's INT4 release: asymmetric
// INT4 weights in groups of 256, dynamic per-token symmetric INT8 activations); a scale a group is finer at the same cost,
// since the sums are taken a group at a time anyway (perplexity: GraphProgram.TokenInt8Activations). Exact, but for the final F32
// sums:
//
//   dst[t, n] = sum_g p[t, g] ( s[n, g] * sum_k q[n, g, k] a[t, g, k]  -  z[n, g] * sum_k a[t, g, k] )
//
// with a the token's int8 codes and p their scale, q the weight's 4-bit codes and s, z the group's scale and offset. One token's inner sums run
// on the shader cores (tsg_w4a8_one), more as uint8 x uint4 -> int32 on the Metal 4 tensor API (the M5 GPU's neural
// accelerators, tsg_w4a8_gemm). The operands' types ask for two things:
//   - the 4-bit codes stay in the order the GGUF holds them. A Q4_K block keeps element 64 j + l in the low and element
//     64 j + 32 + l in the high nibble of byte 32 j + l, so nibble i of a group is element 64 j + 32 (i & 1) + l; the token's
//     codes are written in that order (tsg_a8_groups), and the product's terms pair up as they lie;
//   - matmul2d takes 4-bit unsigned codes with unsigned bytes only, so a token's code c is stored as c + 128, which adds
//     128 sum_k q[n, g, k] to a group's integer sum: the packed copy holds a group's sum of codes, and it is taken off exactly.
//
// A row's F32 sum does not depend on the rows beside it: every kernel adds each quarter of the groups in order
// (TSG_W4_SHARES), then the quarters in order. A verify window's rows are the one-token step's bit for bit.
// Compiled with the tensor-API prelude (tsm/tsm_embed.cmake -DMPP=1).

#define TSG_W4_SHARES 4
#define TSG_W4_UNROLL _Pragma("clang loop unroll(full)")

struct TsgW4Args
{
    int M, N, K;      // tokens, weight rows, weight columns
    int ld_x, ld_y;   // floats between tokens of x and of dst
    int band;         // row tiles a band: the threadgroups that run together share weight rows in the cache
    int ld_up;        // tsg_a8_gated_groups: floats between tokens of the other operand
};

// A group of 256 columns of 32 weight rows (tsg_int4_groups.h, kInt4ChunkBytes): the rows' (d, dmin), their two 6-bit codes
// (the group's scale is d * the first, its offset dmin * the second) with the 12 bits of the sum of their 4-bit codes, then
// those codes. A tile of 32 rows is its groups in order.
struct TsgW4Chunk
{
    half2 d[32];
    packed_uchar3 code[32];
    uchar q[32 * 128];
};

// The group's scale, its offset, and what the tokens' + 128 adds to its integer sum.
static inline float3 tsg_w4_head(device const TsgW4Chunk& c, ushort row)
{
    const float2 d = float2(c.d[row]);
    const uint3 e = uint3(uchar3(c.code[row]));
    return float3(d.x * float(e.x & 63), d.y * float(e.y & 63), 128.0f * float((e.x >> 6) | ((e.y >> 6) << 2) | (e.z << 4)));
}

// One group's part of a row's sum: `token` is the token's scale there and that times the sum of its codes (every integer here
// is below 2^24: exact in F32).
static inline float tsg_w4_add(float sum, float3 head, float products, float2 token)
{
    return fma(-head.y, token.y, fma(head.x * token.x, products - head.z, sum));
}

// A group's codes from the simdgroup's values, eight a lane; returns the group's scale (peak / 127) and that times the sum of the codes.
static inline float2 tsg_a8_round(float4 v0, float4 v1, thread int4& c0, thread int4& c1)
{
    const float4 m = fmax(fabs(v0), fabs(v1));
    // fmax drops a NaN, which the sum keeps.
    const float peak = simd_max(fmax(fmax(m.x, m.y), fmax(m.z, m.w))) + 0.0f * simd_sum(dot(v0 + v1, float4(1.0f)));
    const float inv = peak > 0.0f && peak <= 3.0e38f ? 127.0f / peak : 0.0f;
    c0 = int4(clamp(rint(v0 * inv), -127.0f, 127.0f));
    c1 = int4(clamp(rint(v1 * inv), -127.0f, 127.0f));
    const int4 s = c0 + c1;
    return float2(peak / 127.0f, peak / 127.0f * float(simd_sum(s.x + s.y + s.z + s.w)));
}

// One threadgroup a token, a simdgroup a group of 256: the codes + 128 in the weights' nibble order, and in heads[t, g] the
// group's scale (peak / 127) and that times the sum of the codes. A group of zeros has scale 0; one whose peak is not finite
// gives zero codes and a scale that is not finite (its products are NaN). GATED: the tokens are silu(x) * up, a SwiGLU whose
// values only the product reads: a prompt step need not write and read them back in F32 (41 MB a layer at 512 tokens of
// Muse-Glimmer's 19,968).
template <bool GATED>
kernel void tsg_a8_groups(device const float* x [[buffer(0)]], device uchar* codes [[buffer(1)]], device float2* heads [[buffer(2)]],
                          constant TsgW4Args& a [[buffer(3)]], device const float* up [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                          ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]])
{
    if (int(t) >= a.M) return;
    device const float* row = x + long(t) * a.ld_x;
    device uchar* out = codes + long(t) * a.K;
    const int G = a.K / 256, groups = ntg / 32;
    for (int g = sg; g < G; g += groups)
    {
        // Nibbles 8 lane .. 8 lane + 7 are bytes 4 lane .. 4 lane + 3, low and high: two runs of four values, 32 apart.
        const int e = g * 256 + (lane >> 3) * 64 + (lane & 7) * 4;
        float4 lo = float4(row[e], row[e + 1], row[e + 2], row[e + 3]);
        float4 hi = float4(row[e + 32], row[e + 33], row[e + 34], row[e + 35]);
        if (GATED)
        {
            device const float* u = up + long(t) * a.ld_up + e;
            lo = lo / (1.0f + exp(-lo)) * float4(u[0], u[1], u[2], u[3]);
            hi = hi / (1.0f + exp(-hi)) * float4(u[32], u[33], u[34], u[35]);
        }
        int4 cl, ch;
        const float2 head = tsg_a8_round(lo, hi, cl, ch);
        device uchar4* to = (device uchar4*) (out + g * 256 + lane * 8);
        to[0] = uchar4(int4(cl.x, ch.x, cl.y, ch.y) + 128);
        to[1] = uchar4(int4(cl.z, ch.z, cl.w, ch.w) + 128);
        if (lane == 0) heads[long(t) * G + g] = head;
    }
}

// dst for one token, on the shader cores: a threadgroup a tile, a simdgroup one of its shares of the groups, a lane a weight
// row (275 GB/s of weights on an M5 Pro, where the tensor API's tiles below read 265).
kernel void tsg_w4a8_one(device const uchar* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                         device const float2* tokens [[buffer(3)]], constant TsgW4Args& a [[buffer(4)]],
                         threadgroup float* part [[threadgroup(0)]], uint tile [[threadgroup_position_in_grid]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const int G = a.K / 256;
    device const TsgW4Chunk* chunks = (device const TsgW4Chunk*) W + long(tile) * G;
    float out = 0.0f;
    for (int b = sg * G / TSG_W4_SHARES; b < (sg + 1) * G / TSG_W4_SHARES; b++)
    {
        device const TsgW4Chunk& chunk = chunks[b];
        device const uint4* q = (device const uint4*) (chunk.q + lane * 128);
        device const uint4* x = (device const uint4*) (A + b * 256);
        uint acc = 0;
        // Four pieces of 32 codes keep a 16-bit sum: 16 * 15 * 255 = 61200.
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < 2; h++)
        {
            ushort4 lo = ushort4(0), hi = ushort4(0);
            _Pragma("clang loop unroll(full)")
            for (int i = h * 4; i < h * 4 + 4; i++)
            {
                // A 16-bit word of the weights is four codes, against the four bytes of the token's word at its index.
                const uint4 w = q[i], xl = x[2 * i], xh = x[2 * i + 1];
                const ushort4 wl = as_type<ushort4>(w.xy), wh = as_type<ushort4>(w.zw);
                lo += (wl & 15) * ushort4(xl & 255) + ((wl >> 4) & 15) * ushort4((xl >> 8) & 255)
                    + ((wl >> 8) & 15) * ushort4((xl >> 16) & 255) + (wl >> 12) * ushort4(xl >> 24);
                hi += (wh & 15) * ushort4(xh & 255) + ((wh >> 4) & 15) * ushort4((xh >> 8) & 255)
                    + ((wh >> 8) & 15) * ushort4((xh >> 16) & 255) + (wh >> 12) * ushort4(xh >> 24);
            }
            const uint4 s = uint4(lo) + uint4(hi);
            acc += s.x + s.y + s.z + s.w;
        }
        out = tsg_w4_add(out, tsg_w4_head(chunk, lane), float(acc), tokens[b]);
    }
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int s = 1; s < TSG_W4_SHARES; s++) out += part[s * 32 + lane];
    C[int(tile) * 32 + lane] = out;
}

// dst on the tensor API. A simdgroup computes a tile of TM tokens x 32 weight rows, or (SPLIT) one of its shares, which are
// then added in threadgroup memory: a few tokens' product is bound by how fast the weights stream in, and a tile that walks a
// whole row is one stream a simdgroup, its shares four. SGM x SGN tiles a threadgroup. Rows: the last tile of a product moves up to end at M; one of fewer
// than TM tokens reads rows past them (the scratch holds TM) and drops them.
template <int TM, int SGM, int SGN, bool SPLIT>
kernel void tsg_w4a8_gemm(device const uchar* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                          device const float2* tokens [[buffer(3)]], constant TsgW4Args& a [[buffer(4)]],
                          threadgroup float* part [[threadgroup(0)]], uint g [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int TN = 32, BM = TM * SGM, BN = TN * SGN;
    const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM, bnd = max(a.band, 1);
    const int band = int(g) / (bnd * ntiles), in_band = int(g) % (bnd * ntiles), band_rows = min(bnd, mtiles - band * bnd);
    const int tm = band * bnd + in_band % band_rows, tn = in_band / band_rows;
    const int tile = SPLIT ? sg / TSG_W4_SHARES : sg, share = SPLIT ? sg % TSG_W4_SHARES : 0;
    const int n0 = tn * BN + (tile % SGN) * TN;
    const int row_lo = tm * BM + (tile / SGN) * TM;
    if (row_lo >= a.M) return;
    const int row0 = max(min(row_lo, a.M - TM), 0);
    const int G = a.K / 256;
    device const TsgW4Chunk* chunks = (device const TsgW4Chunk*) W + long(n0 / TN) * G;
    constexpr auto desc = matmul2d_descriptor(TM, TN, 256, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Codes = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>;
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> tA((device uint8_t*) A, dextents<int32_t, 2>(a.K, max(a.M, TM)));
    Codes t0((device uchar*) chunks[0].q, dextents<int32_t, 2>(256, TN));
    auto a0 = tA.template slice<256, TM>(0, row0);
    auto b0 = t0.template slice<256, TN>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();
    auto out = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto total = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    // A whole tile adds its shares one after the other, in the order the split ones are added below.
    for (int s = SPLIT ? share : 0; s < (SPLIT ? share + 1 : TSG_W4_SHARES); s++)
    {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < out.get_capacity(); ++i) out[i] = 0.0f;
        for (int b = s * G / TSG_W4_SHARES; b < (s + 1) * G / TSG_W4_SHARES; b++)
        {
            Codes tB((device uchar*) chunks[b].q, dextents<int32_t, 2>(256, TN));
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
            auto xa = tA.template slice<256, TM>(b * 256, row0);
            auto xb = tB.template slice<256, TN>(0, 0);
            op.run(xa, xb, acc);
            // Lane l reads the heads of weight row l and token l: an element takes them from there.
            const float3 head = tsg_w4_head(chunks[b], lane);
            const float2 token = lane < TM ? tokens[long(row0 + lane) * G + b] : float2(0.0f);
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            {
                if (!acc.is_valid_element(i)) continue;
                auto ids = acc.get_multidimensional_index(i);
                out[i] = tsg_w4_add(out[i], simd_shuffle(head, ushort(ids[0])), float(acc[i]), simd_shuffle(token, ushort(ids[1])));
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < total.get_capacity(); ++i) total[i] = s == 0 || SPLIT ? out[i] : total[i] + out[i];
    }
    if (SPLIT)
    {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < total.get_capacity(); ++i)
        {
            if (!total.is_valid_element(i)) continue;
            auto ids = total.get_multidimensional_index(i);
            part[(share * SGM * SGN + tile) * TM * TN + ids[1] * TN + ids[0]] = total[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (share != 0) return;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < total.get_capacity(); ++i)
        {
            if (!total.is_valid_element(i)) continue;
            auto ids = total.get_multidimensional_index(i);
            float t = total[i];
            for (int s = 1; s < TSG_W4_SHARES; s++) t += part[(s * SGM * SGN + tile) * TM * TN + ids[1] * TN + ids[0]];
            total[i] = t;
        }
    }
    const bool whole = row0 == row_lo && row0 + TM <= a.M;
    if (!whole)
    {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < total.get_capacity(); ++i)
        {
            if (!total.is_valid_element(i)) continue;
            auto ids = total.get_multidimensional_index(i);
            const int m = row0 + ids[1];
            if (m >= row_lo && m < a.M) C[long(m) * a.ld_y + n0 + ids[0]] = total[i];
        }
    }
    else
    {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.ld_y, a.M));
        total.store(tC.template slice<TN, TM>(n0, row0));
    }
}

// ---- A prompt's tokens: both operands in registers ----------------------------------------------------------------------------------
//
// tsg_w4a8_gemm lets matmul2d read the codes from memory, one product a group. Here the lanes load them (tsg_int8_rows.metal's tiles, on this
// file's arithmetic): eight runs of 32 inputs add up in the accelerator's INT32 registers before the one fold of their group, and the weights'
// codes are signed bytes, so that the tokens' need no + 128. The integer sums are the same, and so are the F32 ones and their order: a
// token's result does not say which kernel computed it. On an M5 Pro 27 to 29 TMAC/s where tsg_w4a8_gemm makes 21.
//
// Rounded tokens, for T tiles of 32 (past the last token zeros):
//   codes  [T][K / 32][2][32] of uint4: the tile's tokens by 16, a lane's 16 codes of matmul2d's left operand
//   heads  [T][K / 256][8][2] of float4: a group's scales of tokens y, y + 8, y + 16 and y + 24, then those times the sums of their codes

// Lane l's elements of an operand: four neighbours along the first axis, from .x on, in line .y of eight (tsg_int8_rows.metal).
static inline ushort2 tsg_w4_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }
static inline ushort tsg_w4_lane_of(ushort quarter, ushort line) { return (quarter & 1) | ((line & 3) << 1) | ((quarter >> 1) << 3) | ((line >> 2) << 4); }

constexpr constant auto kTsgW4Tile = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// Counts the lanes that do not find the operands' elements there.
kernel void tsg_w4a8_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    matmul2d<kTsgW4Tile, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto dots = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
    const ushort2 at = tsg_w4_lane(lane);
    const auto there = [&](thread const auto& t, ushort i, uint x, uint y) {
        const auto e = t.get_multidimensional_index(i);
        return t.is_valid_element(i) && uint(e[0]) == x + at.x + i % 4 && uint(e[1]) == y + at.y;
    };
    bool ok = width == 32 && left.get_capacity() == 32 && right.get_capacity() == 32 && dots.get_capacity() == 32;
    for (ushort i = 0; ok && i < 32; ++i)
        ok = there(left, i, i / 8 % 2 * 16, i / 16 * 16 + i / 4 % 2 * 8) && there(dots, i, i / 8 % 2 * 16, i / 16 * 16 + i / 4 % 2 * 8) && there(right, i, i / 16 * 16, i / 4 % 4 * 8);
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// tsg_a8_groups for these tiles: a threadgroup a token.
template <bool GATED>
kernel void tsg_a8_tiles(device const float* x [[buffer(0)]], device uint* codes [[buffer(1)]], device float* heads [[buffer(2)]], constant TsgW4Args& a [[buffer(3)]],
                         device const float* up [[buffer(4)]], uint row [[threadgroup_position_in_grid]], ushort groups [[simdgroups_per_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    const int G = a.K / 256;
    const bool there = int(row) < a.M;
    const ulong tile = row / 32, from = there ? row : 0;
    const ushort f = (row >> 4) & 1, h = (row >> 3) & 1, y = row & 7, in32 = lane & 7;
    device const packed_float4* values = (device const packed_float4*)(x + from * a.ld_x);
    device const packed_float4* others = (device const packed_float4*)(up + from * a.ld_up);
    codes += (tile * (G * 8) * 2 + f) * 128 + tsg_w4_lane_of(in32 & 3, y) * 4 + (in32 >> 2) * 2 + h;
    heads += (tile * G * 8 + y) * 8 + 2 * f + h;
    for (int g = sg; g < G; g += groups)
    {
        float4 v0 = there ? float4(values[g * 64 + lane]) : float4(0.0f), v1 = there ? float4(values[g * 64 + 32 + lane]) : float4(0.0f);
        if (GATED && there)
        {
            v0 = v0 / (1.0f + exp(-v0)) * float4(others[g * 64 + lane]);
            v1 = v1 / (1.0f + exp(-v1)) * float4(others[g * 64 + 32 + lane]);
        }
        int4 c0, c1;
        const float2 head = tsg_a8_round(v0, v1, c0, c1);
        const uint at = g * 8 + (lane >> 3);
        codes[ulong(at) * 256] = as_type<uint>(char4(c0));
        codes[ulong(at + 4) * 256] = as_type<uint>(char4(c1));
        if (lane == 0) { heads[ulong(g) * 64] = head.x; heads[ulong(g) * 64 + 4] = head.y; }
    }
}

// A threadgroup is 32 weight rows by as many tiles of tokens as it has simdgroups, which then read the same weights at about the same time.
kernel void tsg_w4a8_tiles(device const uint4* codes [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]], device const float4* tokens [[buffer(3)]],
                           constant TsgW4Args& a [[buffer(4)]], threadgroup float2* heads [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           ushort groups [[simdgroups_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const int tile = tg.x * groups + sg, col = tg.y, G = a.K / 256;
    if (tile * 32 >= a.M) return;
    const ushort2 at = tsg_w4_lane(lane);
    matmul2d<kTsgW4Tile, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto dots = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), int32_t>();
    const auto run = [&](uint4 w0, uint4 w1, uint4 r0, uint4 r1) __attribute__((always_inline)) {
        TSG_W4_UNROLL for (ushort c = 0; c < 4; ++c)
        {
            const char4 e0 = as_type<char4>(w0[c]), e1 = as_type<char4>(w1[c]), f0 = as_type<char4>(r0[c]), f1 = as_type<char4>(r1[c]);
            TSG_W4_UNROLL for (ushort k = 0; k < 4; ++k) { right[c * 4 + k] = e0[k]; right[16 + c * 4 + k] = e1[k]; left[c * 4 + k] = f0[k]; left[16 + c * 4 + k] = f1[k]; }
        }
        op.run(left, right, dots);
    };
    codes += ulong(tile) * (G * 8) * 64 + lane;
    tokens += (ulong(tile) * G * 8 + at.y) * 2;
    device const TsgW4Chunk* chunks = (device const TsgW4Chunk*) W + long(col) * G;
    heads += sg * 32;
    // What two runs read, asked for before the two in front of them are multiplied. Byte 32 j + l of a weight row: elements 64 j + l and 64 j + 32 + l.
    struct Words { uint4 w0, w1, r[4]; };
    const auto load = [&](int n) __attribute__((always_inline)) {
        Words t;
        device const uchar* q = chunks[n >> 2].q + at.y * 128 + 32 * (n & 3) + at.x;
        TSG_W4_UNROLL for (ushort c = 0; c < 4; ++c) { t.w0[c] = *(device const uint*)(q + 1024 * c); t.w1[c] = *(device const uint*)(q + 1024 * c + 16); }
        TSG_W4_UNROLL for (ushort h = 0; h < 4; ++h) t.r[h] = codes[ulong(n) * 128 + 32 * h];
        return t;
    };
    Words ahead = load(0);
    float4 total[8];
    for (int s = 0; s < TSG_W4_SHARES; ++s)
    {
        float4 sums[8];
        TSG_W4_UNROLL for (ushort i = 0; i < 8; ++i) sums[i] = 0.0f;
        for (int b = s * G / TSG_W4_SHARES; b < (s + 1) * G / TSG_W4_SHARES; ++b)
        {
            device const TsgW4Chunk& chunk = chunks[b];
            heads[lane] = tsg_w4_head(chunk, lane).xy;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            TSG_W4_UNROLL for (ushort i = 0; i < 32; ++i) dots[i] = 0;
            for (ushort j = 0; j < 4; ++j)
            {
                const Words now = ahead;
                ahead = load(min(b * 4 + j + 1, G * 4 - 1));
                run(now.w0 & 0x0f0f0f0fu, now.w1 & 0x0f0f0f0fu, now.r[0], now.r[1]);
                run((now.w0 >> 4) & 0x0f0f0f0fu, (now.w1 >> 4) & 0x0f0f0f0fu, now.r[2], now.r[3]);
            }
            float4 scale[2], offset[2];   // of weight rows at.x .. and 16 + at.x ..
            TSG_W4_UNROLL for (ushort i = 0; i < 8; ++i) { const float2 e = heads[at.x + (i & 3) + (i >> 2) * 16]; scale[i >> 2][i & 3] = e.x; offset[i >> 2][i & 3] = e.y; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float4 p = tokens[ulong(b) * 16], ps = tokens[ulong(b) * 16 + 1];
            TSG_W4_UNROLL for (ushort i = 0; i < 8; ++i)
            {
                const ushort t = (i >> 2) * 2 + (i & 1), n = i >> 1 & 1;   // tsg_w4_add on four weight rows
                const float4 d = float4(dots[i * 4], dots[i * 4 + 1], dots[i * 4 + 2], dots[i * 4 + 3]);
                sums[i] = fma(-offset[n], float4(ps[t]), fma(scale[n] * p[t], d, sums[i]));
            }
        }
        TSG_W4_UNROLL for (ushort i = 0; i < 8; ++i) total[i] = s == 0 ? sums[i] : total[i] + sums[i];
    }
    TSG_W4_UNROLL for (ushort i = 0; i < 8; ++i)
    {
        const int row = tile * 32 + (i >> 2) * 16 + (i & 1) * 8 + at.y;
        if (row < a.M) *(device packed_float4*)(C + ulong(row) * a.ld_y + col * 32 + (i >> 1 & 1) * 16 + at.x) = packed_float4(total[i]);
    }
}

template [[host_name("tsg_a8_tiles")]] kernel void tsg_a8_tiles<false>(device const float*, device uint*, device float*, constant TsgW4Args&,
    device const float*, uint, ushort, ushort, ushort);
template [[host_name("tsg_a8_gated_tiles")]] kernel void tsg_a8_tiles<true>(device const float*, device uint*, device float*, constant TsgW4Args&,
    device const float*, uint, ushort, ushort, ushort);
template [[host_name("tsg_a8_groups")]] kernel void tsg_a8_groups<false>(device const float*, device uchar*, device float2*,
    constant TsgW4Args&, device const float*, uint, ushort, ushort, ushort);
template [[host_name("tsg_a8_gated_groups")]] kernel void tsg_a8_groups<true>(device const float*, device uchar*, device float2*,
    constant TsgW4Args&, device const float*, uint, ushort, ushort, ushort);
#define TSG_W4A8(NAME, TM, SGM, SGN, SPLIT) \
    template [[host_name(NAME)]] kernel void tsg_w4a8_gemm<TM, SGM, SGN, SPLIT>(device const uchar*, device const uchar*, device float*, \
        device const float2*, constant TsgW4Args&, threadgroup float*, uint, ushort, ushort);
TSG_W4A8("tsg_w4a8_16", 16, 1, 1, true)
TSG_W4A8("tsg_w4a8_32", 32, 1, 1, true)
TSG_W4A8("tsg_w4a8_wide", 32, 2, 2, false)
