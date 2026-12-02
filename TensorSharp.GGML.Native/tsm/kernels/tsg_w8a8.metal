// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// --diffusion-products int8 on ggml_metal (tsg_metal_w8a8.mm): a wide product W x of a diffusion transformer as 8-bit
// integers on the Metal 4 tensor API (the M5 GPU's neural accelerators), with the arithmetic of the CUDA route
// (tsg_cuda_q4k_gemm.cu, int8_gemm): each weight row and each token's activations rounded to int8 against their own
// peak magnitude, exact int32 sums, one F32 result per element,
//
//   dst[t, n] = float(sum_k a[t, k] w[n, k]) * (wpeak[n] * (tpeak[t] * (1 / 127^2)))
//
// rounded as CUDA's scale_i32_f32 rounds it (each product once). Compiled with the tensor-API prelude and ggml-common.h
// (tsm/tsm_embed.cmake -DMPP=1), in safe math: no reassociation and no contraction the CUDA kernels do not do.

// ---- rounding (tsg_cuda_q4k_gemm.cu i8_rn): v already scaled so that the operand's peak is 127
static inline int8_t tsg_i8_rn(float v)
{
    return int8_t(int(fmin(fmax(rint(v), -127.0f), 127.0f)));
}

// 127 / peak, or 0 for a row of zeros or one whose peak is not finite (CUDA's inv).
static inline float tsg_i8_inv(float peak)
{
    return peak > 0.0f && peak <= 3.0e38f ? 127.0f / peak : 0.0f;
}

// ---- weights: element e of a row as ggml's dequantize_row_<type> computes it in F32 (ggml-quants.c). The K-quants'
// d * q - m is one fused multiply-add, as the C compilers contract it there and nvcc in tsg_cuda_q4k_gemm.cu (q4k_pair).
constant constexpr int TSG_T_F16 = 1, TSG_T_Q8_0 = 8, TSG_T_Q4_K = 12, TSG_T_Q5_K = 13, TSG_T_Q6_K = 14, TSG_T_BF16 = 30;

static inline void tsg_scale_min_k4(int j, device const uint8_t* q, thread uint8_t& d, thread uint8_t& m)
{
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}

template <int TYPE>
static inline float tsg_w_value(device const uint8_t* row, int e)
{
    if (TYPE == TSG_T_Q8_0)
    {
        device const block_q8_0& b = ((device const block_q8_0*) row)[e >> 5];
        return float(b.qs[e & 31]) * float(b.d);
    }
    else if (TYPE == TSG_T_Q4_K)
    {
        device const block_q4_K& b = ((device const block_q4_K*) row)[e >> 8];
        const int w = e & 255, j = w >> 6, hi = (w >> 5) & 1, l = w & 31;
        uint8_t sc, m;
        tsg_scale_min_k4(2 * j + hi, b.scales, sc, m);
        const float d = float(b.d), dmin = float(b.dmin);
        const float d1 = d * float(sc), m1 = dmin * float(m);
        const uint8_t q = b.qs[32 * j + l];
        return fma(d1, float(hi ? (q >> 4) : (q & 0xF)), -m1);
    }
    else if (TYPE == TSG_T_Q5_K)
    {
        device const block_q5_K& b = ((device const block_q5_K*) row)[e >> 8];
        const int w = e & 255, j = w >> 6, hi = (w >> 5) & 1, l = w & 31;
        uint8_t sc, m;
        tsg_scale_min_k4(2 * j + hi, b.scales, sc, m);
        const float d = float(b.d), dmin = float(b.dmin);
        const float d1 = d * float(sc), m1 = dmin * float(m);
        const uint8_t ql = b.qs[32 * j + l];
        const uint8_t u = uint8_t((hi ? 2 : 1) << (2 * j));
        const int q = (hi ? (ql >> 4) : (ql & 0xF)) + ((b.qh[l] & u) ? 16 : 0);
        return fma(d1, float(q), -m1);
    }
    else if (TYPE == TSG_T_Q6_K)
    {
        device const block_q6_K& b = ((device const block_q6_K*) row)[e >> 8];
        const int w = e & 255, n = w >> 7, r = w & 127, quarter = r >> 5, l = r & 31;
        device const uint8_t* ql = b.ql + 64 * n;
        device const uint8_t* qh = b.qh + 32 * n;
        device const int8_t* sc = b.scales + 8 * n;
        const int is = l / 16;
        const uint8_t low = quarter == 0 ? (ql[l] & 0xF) : quarter == 1 ? (ql[l + 32] & 0xF) : quarter == 2 ? (ql[l] >> 4) : (ql[l + 32] >> 4);
        const int q = int8_t(low | (((qh[l] >> (2 * quarter)) & 3) << 4)) - 32;
        return float(b.d) * float(sc[is + 2 * quarter]) * float(q);
    }
    else if (TYPE == TSG_T_F16)
    {
        return float(((device const half*) row)[e]);
    }
    else
    {
        return as_type<float>(uint(((device const ushort*) row)[e]) << 16);   // BF16
    }
}

struct TsgW8Args
{
    long K;          // weights a row
    long row_bytes;  // a row's bytes in its format
    long N;          // rows
};

// Row n (one threadgroup) rounded to int8 against its largest magnitude, which peak[n] receives (CUDA's
// dequant_q4k_rows_i8 / bf16_rows_i8). The row is read twice: once for the peak, once to round.
template <int TYPE>
kernel void tsg_w8_rows(device const uint8_t* w [[buffer(0)]], device int8_t* codes [[buffer(1)]],
                        device float* peak [[buffer(2)]], constant TsgW8Args& a [[buffer(3)]],
                        uint n [[threadgroup_position_in_grid]], ushort tid [[thread_position_in_threadgroup]],
                        ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32];
    if (long(n) >= a.N) return;
    device const uint8_t* row = w + long(n) * a.row_bytes;
    float m = 0.0f;
    for (int e = tid; e < a.K; e += ntg) m = fmax(m, fabs(tsg_w_value<TYPE>(row, e)));
    m = simd_max(m);
    if (lane == 0) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int groups = (ntg + 31) / 32;
    float p = lane < groups ? partial[lane] : 0.0f;
    p = simd_max(p);
    if (tid == 0) peak[n] = p;
    const float inv = tsg_i8_inv(p);
    device int8_t* out = codes + long(n) * a.K;
    for (int e = tid; e < a.K; e += ntg) out[e] = tsg_i8_rn(tsg_w_value<TYPE>(row, e) * inv);
}

template [[host_name("tsg_w8_rows_q8_0")]] kernel void tsg_w8_rows<TSG_T_Q8_0>(device const uint8_t*, device int8_t*, device float*, constant TsgW8Args&, uint, ushort, ushort, ushort, ushort);
template [[host_name("tsg_w8_rows_q4_K")]] kernel void tsg_w8_rows<TSG_T_Q4_K>(device const uint8_t*, device int8_t*, device float*, constant TsgW8Args&, uint, ushort, ushort, ushort, ushort);
template [[host_name("tsg_w8_rows_q5_K")]] kernel void tsg_w8_rows<TSG_T_Q5_K>(device const uint8_t*, device int8_t*, device float*, constant TsgW8Args&, uint, ushort, ushort, ushort, ushort);
template [[host_name("tsg_w8_rows_q6_K")]] kernel void tsg_w8_rows<TSG_T_Q6_K>(device const uint8_t*, device int8_t*, device float*, constant TsgW8Args&, uint, ushort, ushort, ushort, ushort);
template [[host_name("tsg_w8_rows_f16")]] kernel void tsg_w8_rows<TSG_T_F16>(device const uint8_t*, device int8_t*, device float*, constant TsgW8Args&, uint, ushort, ushort, ushort, ushort);
template [[host_name("tsg_w8_rows_bf16")]] kernel void tsg_w8_rows<TSG_T_BF16>(device const uint8_t*, device int8_t*, device float*, constant TsgW8Args&, uint, ushort, ushort, ushort, ushort);

// ---- activations: token t (one threadgroup) of F32 rows `ld` floats apart rounded to int8 against its own peak, which
// peak[t] receives (CUDA's quant_rows_i8 without bias or SwiGLU). A token's values stay in registers between the peak and
// the rounding where the threadgroup holds them (K <= TSG_A8_KEEP * threads), else they are read again.
constant constexpr int TSG_A8_KEEP = 16;

struct TsgA8Args
{
    long K;    // values a token
    long ld;   // floats between tokens
    long T;    // tokens
};

kernel void tsg_a8_rows(device const float* x [[buffer(0)]], device int8_t* codes [[buffer(1)]],
                        device float* peak [[buffer(2)]], constant TsgA8Args& a [[buffer(3)]],
                        uint t [[threadgroup_position_in_grid]], ushort tid [[thread_position_in_threadgroup]],
                        ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32];
    if (long(t) >= a.T) return;
    device const float* row = x + long(t) * a.ld;
    const bool keep = a.K <= long(TSG_A8_KEEP) * ntg;
    float v[TSG_A8_KEEP];
    float m = 0.0f;
    if (keep)
    {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < TSG_A8_KEEP; i++)
        {
            const int e = tid + i * ntg;
            v[i] = e < a.K ? row[e] : 0.0f;
            m = fmax(m, fabs(v[i]));
        }
    }
    else
        for (int e = tid; e < a.K; e += ntg) m = fmax(m, fabs(row[e]));
    m = simd_max(m);
    if (lane == 0) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int groups = (ntg + 31) / 32;
    float p = lane < groups ? partial[lane] : 0.0f;
    p = simd_max(p);
    if (tid == 0) peak[t] = p;
    const float inv = tsg_i8_inv(p);
    device int8_t* out = codes + long(t) * a.K;
    if (keep)
    {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < TSG_A8_KEEP; i++)
        {
            const int e = tid + i * ntg;
            if (e < a.K) out[e] = tsg_i8_rn(v[i] * inv);
        }
    }
    else
        for (int e = tid; e < a.K; e += ntg) out[e] = tsg_i8_rn(row[e] * inv);
}

// ---- the product: dst [N, M] (ggml's [ne0 = N, ne1 = M], `ld` floats a token) from the token codes a [M, K] and the
// weight codes w [N, K]. A threadgroup takes 2 x 2 simdgroups, each a 64 x 32 tile of the output on the tensor API
// (int8 x int8 -> int32, K in steps of 128), threadgroups in bands of `band` row tiles so that the ones running together
// share weight rows in the cache (measured on an M5 Pro at the DiT's shapes: 59-61 TOPS of a 66 TOPS unit; the cooperative
// 64 x 128 tile of 4 simdgroups ties it). N % 64 == 0, K % 128 == 0, M >= 64: the last row tile moves up to end at M and
// stores only the rows it owns. RAW: the int32 sums as they are (tests).
struct TsgGemmArgs
{
    int M, N, K;
    int ld;
    int band;
};

constant constexpr int TSG_TM = 64, TSG_TN = 32, TSG_TK = 128, TSG_SGM = 2, TSG_SGN = 2;

template <bool RAW>
kernel void tsg_w8a8_gemm(device const int8_t* A [[buffer(0)]], device const int8_t* B [[buffer(1)]],
                          device float* C [[buffer(2)]], device const float* wpeak [[buffer(3)]],
                          device const float* tpeak [[buffer(4)]], constant TsgGemmArgs& a [[buffer(5)]],
                          uint g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = TSG_TM * TSG_SGM, BN = TSG_TN * TSG_SGN;
    const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM;
    const int bnd = max(a.band, 1);
    const int band = int(g) / (bnd * ntiles), in_band = int(g) % (bnd * ntiles);
    const int band_rows = min(bnd, mtiles - band * bnd);
    const int tm = band * bnd + in_band % band_rows, tn = in_band / band_rows;
    const int n0 = tn * BN + (sg % TSG_SGN) * TSG_TN;
    const int row_lo = tm * BM + (sg / TSG_SGN) * TSG_TM, row0 = min(row_lo, a.M - TSG_TM);
    constexpr auto desc = matmul2d_descriptor(TSG_TM, TSG_TN, TSG_TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*) A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t*) B, dextents<int32_t, 2>(a.K, a.N));
    auto sa = tA.template slice<TSG_TK, TSG_TM>(0, row0);
    auto sb = tB.template slice<TSG_TK, TSG_TN>(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), int>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k0 = 0; k0 < a.K; k0 += TSG_TK)
    {
        auto xa = tA.template slice<TSG_TK, TSG_TM>(k0, row0);
        auto xb = tB.template slice<TSG_TK, TSG_TN>(k0, n0);
        op.run(xa, xb, acc);
    }
    auto out = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    {
        if (!acc.is_valid_element(i)) continue;
        if (RAW) { out[i] = as_type<float>(acc[i]); continue; }
        auto ids = acc.get_multidimensional_index(i);
        const int n = n0 + ids[0], m = row0 + ids[1];
        const float sx = tpeak[m] * (1.0f / (127.0f * 127.0f));
        out[i] = float(acc[i]) * (wpeak[n] * sx);
    }
    if (row0 == row_lo)
    {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.ld, a.M));
        auto sc = tC.template slice<TSG_TN, TSG_TM>(n0, row0);
        out.store(sc);
    }
    else
    {
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        {
            if (!acc.is_valid_element(i)) continue;
            auto ids = acc.get_multidimensional_index(i);
            const int n = n0 + ids[0], m = row0 + ids[1];
            if (m >= row_lo) C[long(m) * a.ld + n] = out[i];
        }
    }
}

template [[host_name("tsg_w8a8_gemm")]] kernel void tsg_w8a8_gemm<false>(device const int8_t*, device const int8_t*, device float*, device const float*, device const float*, constant TsgGemmArgs&, uint, ushort);
template [[host_name("tsg_w8a8_gemm_i32")]] kernel void tsg_w8a8_gemm<true>(device const int8_t*, device const int8_t*, device float*, device const float*, device const float*, constant TsgGemmArgs&, uint, ushort);
