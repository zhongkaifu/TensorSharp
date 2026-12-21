// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// GraphProgram.TokenInt8Activations on ggml_metal (tsg_metal_w4a8.mm): a product W x of an INT4 weight quantized in groups of
// 256 (tsg_int4_groups.h's packed copy) and a step's tokens, each token rounded to int8 against its own peak: the arithmetic
// such weights are trained with (Muse-Glimmer 1.5's INT4 release: asymmetric INT4 weights in groups of 256, dynamic per-token
// symmetric INT8 activations). Exact, but for the final F32 sums:
//
//   dst[t, n] = peak[t] / 127 * sum_g ( s[n, g] * sum_k q[n, g, k] a[t, g, k]  -  z[n, g] * sum_k a[t, g, k] )
//
// with a the token's int8 codes, q the weight's 4-bit codes and s, z the group's scale and offset. One token's inner sums run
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

struct TsgW4Args
{
    int M, N, K;      // tokens, weight rows, weight columns
    int ld_x, ld_y;   // floats between tokens of x and of dst
    int band;         // row tiles a band: the threadgroups that run together share weight rows in the cache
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

// One group's part of a row's sum (every integer here is below 2^24: exact in F32).
static inline float tsg_w4_add(float sum, float3 head, float products, float tokens)
{
    return fma(-head.y, tokens, fma(head.x, products - head.z, sum));
}

// One threadgroup a token: its codes + 128 in the weights' nibble order, scale[t] = peak / 127 and the codes' sums a group.
// A token of zeros, or whose peak is not finite, gives zero codes and scale 0 or its peak (so a NaN stays one).
kernel void tsg_a8_groups(device const float* x [[buffer(0)]], device uchar* codes [[buffer(1)]], device float* scale [[buffer(2)]],
                          device float* sums [[buffer(3)]], constant TsgW4Args& a [[buffer(4)]],
                          uint t [[threadgroup_position_in_grid]], ushort tid [[thread_position_in_threadgroup]],
                          ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32];
    if (int(t) >= a.M) return;
    device const float* row = x + long(t) * a.ld_x;
    const int G = a.K / 256, groups = ntg / 32;
    float m = 0.0f;
    for (int e = tid; e < a.K; e += ntg) m = fmax(m, fabs(row[e]));
    m = simd_max(m);
    if (lane == 0) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = lane < groups ? partial[lane] : 0.0f;
    peak = simd_max(peak);
    const float inv = peak > 0.0f && peak <= 3.0e38f ? 127.0f / peak : 0.0f;
    if (tid == 0) scale[t] = peak / 127.0f;
    device uchar* out = codes + long(t) * a.K;
    // A simdgroup a group of 256: 8 neighbouring nibbles a lane.
    for (int g = sg; g < G; g += groups)
    {
        int s = 0;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 8; i++)
        {
            const int nibble = lane * 8 + i, byte = nibble >> 1;
            const int e = (byte >> 5) * 64 + (nibble & 1) * 32 + (byte & 31);
            const int c = int(clamp(rint(row[g * 256 + e] * inv), -127.0f, 127.0f));
            out[g * 256 + nibble] = uchar(c + 128);
            s += c;
        }
        s = simd_sum(s);
        if (lane == 0) sums[long(t) * G + g] = float(s);
    }
}

// dst for one token, on the shader cores: a threadgroup a tile, a simdgroup one of its shares of the groups, a lane a weight
// row (275 GB/s of weights on an M5 Pro, where the tensor API's tiles below read 265).
kernel void tsg_w4a8_one(device const uchar* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                         device const float* scale [[buffer(3)]], device const float* sums [[buffer(4)]],
                         constant TsgW4Args& a [[buffer(5)]],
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
        out = tsg_w4_add(out, tsg_w4_head(chunk, lane), float(acc), sums[b]);
    }
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    for (int s = 1; s < TSG_W4_SHARES; s++) out += part[s * 32 + lane];
    C[int(tile) * 32 + lane] = out * scale[0];
}

// dst on the tensor API. A simdgroup computes a tile of TM tokens x 32 weight rows, or (SPLIT) one of its shares, which are
// then added in threadgroup memory: a few tokens' product is bound by how fast the weights stream in, and a tile that walks a
// whole row is one stream a simdgroup, its shares four. SGM x SGN tiles a threadgroup. Rows: the last tile of a product moves up to end at M; one of fewer
// than TM tokens reads rows past them (the scratch holds TM) and drops them.
template <int TM, int SGM, int SGN, bool SPLIT>
kernel void tsg_w4a8_gemm(device const uchar* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                          device const float* scale [[buffer(3)]], device const float* sums [[buffer(4)]],
                          constant TsgW4Args& a [[buffer(5)]],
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
            // Lane l reads the head of weight row l and the sum of token l: an element takes them from there.
            const float3 head = tsg_w4_head(chunks[b], lane);
            const float ts = lane < TM ? sums[long(row0 + lane) * G + b] : 0.0f;
            _Pragma("clang loop unroll(full)")
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
            {
                if (!acc.is_valid_element(i)) continue;
                auto ids = acc.get_multidimensional_index(i);
                out[i] = tsg_w4_add(out[i], simd_shuffle(head, ushort(ids[0])), float(acc[i]), simd_shuffle(ts, ushort(ids[1])));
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
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < total.get_capacity(); ++i)
    {
        if (!total.is_valid_element(i)) continue;
        auto ids = total.get_multidimensional_index(i);
        const int n = n0 + ids[0], m = row0 + ids[1];
        total[i] = total[i] * scale[m];
        if (!whole && m >= row_lo && m < a.M) C[long(m) * a.ld_y + n] = total[i];
    }
    if (whole)
    {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.ld_y, a.M));
        total.store(tC.template slice<TN, TM>(n0, row0));
    }
}

#define TSG_W4A8(NAME, TM, SGM, SGN, SPLIT) \
    template [[host_name(NAME)]] kernel void tsg_w4a8_gemm<TM, SGM, SGN, SPLIT>(device const uchar*, device const uchar*, device float*, \
        device const float*, device const float*, constant TsgW4Args&, threadgroup float*, uint, ushort, ushort);
TSG_W4A8("tsg_w4a8_16", 16, 1, 1, true)
TSG_W4A8("tsg_w4a8_32", 32, 1, 1, true)
TSG_W4A8("tsg_w4a8_wide", 32, 2, 2, false)
