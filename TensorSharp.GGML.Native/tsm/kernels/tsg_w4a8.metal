// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// GraphProgram.TokenInt8Activations on ggml_metal (tsg_metal_w4a8.mm): a product W x of an INT4 weight quantized in groups of
// 256 (a Q4_K matrix whose blocks each hold one scale and one offset) and a step's tokens, each token rounded to int8 against
// its own peak: the arithmetic such weights are trained with (Muse-Glimmer 1.5's INT4 release: asymmetric INT4 weights in
// groups of 256, dynamic per-token symmetric INT8 activations). Exact, but for the final F32 sums:
//
//   dst[t, n] = peak[t] / 127 * sum_g ( s[n, g] * sum_k q[n, g, k] a[t, g, k]  -  z[n, g] * sum_k a[t, g, k] )
//
// with a the token's int8 codes, q the weight's 4-bit codes and s, z the block's scale and offset (d * scale code, dmin * min
// code). The inner sums run as uint8 x uint4 -> int32 on the Metal 4 tensor API (the M5 GPU's neural accelerators). The
// operands' types ask for two things:
//   - the 4-bit codes are read where the GGUF holds them. A Q4_K block keeps element 64 j + l in the low and element
//     64 j + 32 + l in the high nibble of byte 32 j + l, so nibble i of a block is element 64 j + 32 (i & 1) + l; the token's
//     codes are written in that order (tsg_a8_groups), and the product's terms pair up as they lie;
//   - matmul2d takes 4-bit unsigned codes with unsigned bytes only, so a token's code c is stored as c + 128, which adds
//     128 * sum_g s[n, g] sum_k q[n, g, k] to every token's sum: one value a weight row, computed once (tsg_w4_rows).
// Compiled with the tensor-API prelude and ggml-common.h (tsm/tsm_embed.cmake -DMPP=1).

struct TsgW4Args
{
    int M, N, K;      // tokens, weight rows, weight columns
    int ld_x, ld_y;   // floats between tokens of x and of dst
    int band;         // row tiles a band: the threadgroups that run together share weight rows in the cache
};

// d * scale code and dmin * min code of a block's first sub-block (every sub-block's, where the route takes the weight).
static inline float2 tsg_w4_scales(device const block_q4_K& b)
{
    return float2(float(b.d) * float(b.scales[0] & 63), float(b.dmin) * float(b.scales[4] & 63));
}

// One threadgroup a weight row: corr[n] (above), and `mixed` counts the blocks whose eight sub-blocks do not share one scale
// and one min code (the weight then keeps ggml's product).
kernel void tsg_w4_rows(device const block_q4_K* w [[buffer(0)]], device float* corr [[buffer(1)]],
                        device atomic_uint* mixed [[buffer(2)]], constant TsgW4Args& a [[buffer(3)]],
                        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    if (int(n) >= a.N) return;
    const int G = a.K / 256;
    device const block_q4_K* row = w + long(n) * G;
    float total = 0.0f;
    uint bad = 0;
    for (int g = lane; g < G; g += 32)
    {
        device const block_q4_K& b = row[g];
        // The 6-bit codes: scales 0-3 and mins 0-3 in the low bits of bytes 0-7, their high two bits and bytes 8-11 the rest.
        const uint s = b.scales[0] & 63, m = b.scales[4] & 63;
        for (int j = 0; j < 4; j++)
        {
            const uint lo = b.scales[j], hi = b.scales[j + 4], rest = b.scales[j + 8];
            bad += uint((lo & 63) != s || (hi & 63) != m || ((rest & 15) | ((lo >> 6) << 4)) != s || ((rest >> 4) | ((hi >> 6) << 4)) != m);
        }
        uint q = 0;
        device const uint* words = (device const uint*) b.qs;
        for (int i = 0; i < 32; i++)
        {
            const uint v = words[i], pairs = (v & 0x0F0F0F0Fu) + ((v >> 4) & 0x0F0F0F0Fu);
            q += (pairs * 0x01010101u) >> 24;
        }
        total += tsg_w4_scales(b).x * float(q);
    }
    corr[n] = 128.0f * simd_sum(total);
    bad = simd_sum(bad);
    if (lane == 0 && bad != 0) atomic_fetch_add_explicit(mixed, bad, memory_order_relaxed);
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
    // A simdgroup a block: 8 neighbouring nibbles a lane.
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

// dst from the codes. A simdgroup computes a tile of TM tokens x TN weight rows; SPLIT > 1: over its share of the blocks, the
// shares added in threadgroup memory (a few tokens' product is bound by how fast the weights stream in: a tile that walks a
// whole row is one stream a simdgroup, its shares are several). SGM x SGN tiles a threadgroup. Rows: the last tile of a
// product moves up to end at M; one of fewer than TM tokens reads rows past them (the scratch holds TM) and drops them.
template <int TM, int TN, int SGM, int SGN, int SPLIT>
kernel void tsg_w4a8_gemm(device const uchar* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* C [[buffer(2)]],
                          device const float* scale [[buffer(3)]], device const float* sums [[buffer(4)]],
                          device const float* corr [[buffer(5)]], constant TsgW4Args& a [[buffer(6)]],
                          threadgroup float* part [[threadgroup(0)]], uint g [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = TM * SGM, BN = TN * SGN, TK = 128;
    const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM, bnd = max(a.band, 1);
    const int band = int(g) / (bnd * ntiles), in_band = int(g) % (bnd * ntiles), band_rows = min(bnd, mtiles - band * bnd);
    const int tm = band * bnd + in_band % band_rows, tn = in_band / band_rows;
    const int tile = sg / SPLIT, share = sg % SPLIT;
    const int n0 = tn * BN + (tile % SGN) * TN;
    const int row_lo = tm * BM + (tile / SGN) * TM;
    if (row_lo >= a.M) return;
    const int row0 = max(min(row_lo, a.M - TM), 0);
    const int G = a.K / 256;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> tA((device uint8_t*) A, dextents<int32_t, 2>(a.K, max(a.M, TM)));
    // A row of blocks as nibbles: 32 of header, then the block's 256 codes.
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> tB((device uchar*) W, dextents<int32_t, 2>(G * 288, a.N));
    auto a0 = tA.template slice<TK, TM>(0, row0);
    auto b0 = tB.template slice<TK, TN>(32, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();
    auto out = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < out.get_capacity(); ++i) out[i] = 0.0f;
    device const block_q4_K* blocks = (device const block_q4_K*) W;
    for (int b = share * G / SPLIT; b < (share + 1) * G / SPLIT; b++)
    {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
        for (int k = 0; k < 256; k += TK)
        {
            auto xa = tA.template slice<TK, TM>(b * 256 + k, row0);
            auto xb = tB.template slice<TK, TN>(b * 288 + 32 + k, n0);
            op.run(xa, xb, acc);
        }
        // Lane l reads the scales of weight row l and the sums of tokens l, l + 32, ...: an element takes them from there.
        const float2 sz = tsg_w4_scales(blocks[long(n0 + lane) * G + b]);
        float ts[(TM + 31) / 32];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < (TM + 31) / 32; j++) ts[j] = lane + 32 * j < TM ? sums[long(row0 + lane + 32 * j) * G + b] : 0.0f;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        {
            if (!acc.is_valid_element(i)) continue;
            auto ids = acc.get_multidimensional_index(i);
            const float2 w = simd_shuffle(sz, ushort(ids[0]));
            out[i] += w.x * float(acc[i]) - w.y * simd_shuffle(ts[ids[1] >> 5], ushort(ids[1] & 31));
        }
    }
    if (SPLIT > 1)
    {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < out.get_capacity(); ++i)
        {
            if (!out.is_valid_element(i)) continue;
            auto ids = out.get_multidimensional_index(i);
            part[(share * SGM * SGN + tile) * TM * TN + ids[1] * TN + ids[0]] = out[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (share != 0) return;
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < out.get_capacity(); ++i)
        {
            if (!out.is_valid_element(i)) continue;
            auto ids = out.get_multidimensional_index(i);
            float t = out[i];
            for (int s = 1; s < SPLIT; s++) t += part[(s * SGM * SGN + tile) * TM * TN + ids[1] * TN + ids[0]];
            out[i] = t;
        }
    }
    const bool whole = row0 == row_lo && row0 + TM <= a.M;
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < out.get_capacity(); ++i)
    {
        if (!out.is_valid_element(i)) continue;
        auto ids = out.get_multidimensional_index(i);
        const int n = n0 + ids[0], m = row0 + ids[1];
        out[i] = (out[i] - corr[n]) * scale[m];
        if (!whole && m >= row_lo && m < a.M) C[long(m) * a.ld_y + n] = out[i];
    }
    if (whole)
    {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.ld_y, a.M));
        out.store(tC.template slice<TN, TM>(n0, row0));
    }
}

#define TSG_W4A8(NAME, TM, TN, SGM, SGN, SPLIT) \
    template [[host_name(NAME)]] kernel void tsg_w4a8_gemm<TM, TN, SGM, SGN, SPLIT>(device const uchar*, device const uchar*, device float*, \
        device const float*, device const float*, device const float*, constant TsgW4Args&, threadgroup float*, uint, ushort, ushort);
TSG_W4A8("tsg_w4a8_8_s4", 8, 32, 1, 1, 4)
TSG_W4A8("tsg_w4a8_8_s8", 8, 32, 1, 1, 8)
TSG_W4A8("tsg_w4a8_16_s4", 16, 32, 1, 1, 4)
TSG_W4A8("tsg_w4a8_16_s8", 16, 32, 1, 1, 8)
TSG_W4A8("tsg_w4a8_32", 32, 32, 2, 2, 1)
