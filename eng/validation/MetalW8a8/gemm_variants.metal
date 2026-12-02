// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Tuning variants of the int8 product behind --diffusion-products int8 on ggml_metal (gemm_bench.mm runs them; run.sh).
// ga: one simdgroup a TM x TN tile, SG side by side in N; gb: NSG simdgroups cooperatively on a BM x BN tile with band
// ordering (band > 0: row tiles, < 0: column tiles); gc: SGM x SGN simdgroups each on its own TM x TN tile, banded. The
// production kernel (TensorSharp.GGML.Native/tsm/kernels/tsg_w8a8.metal) is gc_64_32_128_2x2 at band 16 with the same
// epilogue. Measured on an M5 Pro at the DiT's shapes: 59-61 TOPS for gc/gb at bands 8-16, 46-56 for the rest; row-major
// tile order without bands halves the cooperative kernels (26 TOPS).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// dst[t, n] (ld) = float(sum_k a[t,k] w[n,k]) * (wpk[n] * (tpk[t] * (1/127^2)))
struct GArgs { int M, N, K, ld, band, mode; };

// ---- variant A: one simdgroup per TMxTN tile, SG simdgroups side by side in N (the naive bench)
template <int TM, int TN, int TK, int SG>
kernel void ga(device const int8_t* A [[buffer(0)]], device const int8_t* B [[buffer(1)]], device float* C [[buffer(2)]],
               device const float* wpk [[buffer(3)]], device const float* tpk [[buffer(4)]], constant GArgs& a [[buffer(5)]],
               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    const int row_lo = int(tg.y) * TM, n0 = (int(tg.x) * SG + sg) * TN;
    if (n0 >= a.N) return;
    const int row0 = min(row_lo, a.M - TM);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t*)B, dextents<int32_t, 2>(a.K, a.N));
    auto sa = tA.template slice<TK, TM>(0, row0);
    auto sb = tB.template slice<TK, TN>(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), int>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k0 = 0; k0 < a.K; k0 += TK)
    {
        auto xa = tA.template slice<TK, TM>(k0, row0);
        auto xb = tB.template slice<TK, TN>(k0, n0);
        op.run(xa, xb, acc);
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    {
        if (!acc.is_valid_element(i)) continue;
        auto ids = acc.get_multidimensional_index(i);
        const int n = n0 + ids[0], m = row0 + ids[1];
        if (m < row_lo) continue;
        const float sx = tpk[m] * (1.0f / (127.0f * 127.0f));
        C[(long)m * a.ld + n] = float(acc[i]) * (wpk[n] * sx);
    }
}

// ---- variant B: NSG simdgroups cooperatively on a BMxBN tile, K step BK; optional band ordering of the tiles
template <int BM, int BN, int BK, int NSG>
kernel void gb(device const int8_t* A [[buffer(0)]], device const int8_t* B [[buffer(1)]], device float* C [[buffer(2)]],
               device const float* wpk [[buffer(3)]], device const float* tpk [[buffer(4)]], constant GArgs& a [[buffer(5)]],
               uint3 tg [[threadgroup_position_in_grid]])
{
    const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM;
    int tn, tm;
    if (a.band > 0)
    {
        // groups of `band` row tiles: consecutive threadgroups walk down a band, then across N
        const int g = int(tg.x);
        const int band = g / (a.band * ntiles), in_band = g % (a.band * ntiles);
        const int band_rows = min(a.band, mtiles - band * a.band);
        tm = band * a.band + in_band % band_rows;
        tn = in_band / band_rows;
    }
    else if (a.band < 0)
    {
        // groups of -band column tiles: walk down M first within a column band
        const int nb = -a.band;
        const int g = int(tg.x);
        const int band = g / (nb * mtiles), in_band = g % (nb * mtiles);
        const int band_cols = min(nb, ntiles - band * nb);
        tn = band * nb + in_band % band_cols;
        tm = in_band / band_cols;
    }
    else { tn = int(tg.x) % ntiles; tm = int(tg.x) / ntiles; }
    const int n0 = tn * BN;
    const int row_lo = tm * BM, row0 = min(row_lo, a.M - BM);
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t*)B, dextents<int32_t, 2>(a.K, a.N));
    auto sa = tA.template slice<BK, BM>(0, row0);
    auto sb = tB.template slice<BK, BN>(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), int>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k0 = 0; k0 < a.K; k0 += BK)
    {
        auto xa = tA.template slice<BK, BM>(k0, row0);
        auto xb = tB.template slice<BK, BN>(k0, n0);
        op.run(xa, xb, acc);
    }
    if (a.mode == 1 && row0 == row_lo)
    {
        // store through a float cooperative tensor
        auto out = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
        _Pragma("clang loop unroll(full)")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        {
            if (!acc.is_valid_element(i)) continue;
            auto ids = acc.get_multidimensional_index(i);
            const int n = n0 + ids[0], m = row0 + ids[1];
            const float sx = tpk[m] * (1.0f / (127.0f * 127.0f));
            out[i] = float(acc[i]) * (wpk[n] * sx);
        }
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.ld, a.M));
        auto sc = tC.template slice<BN, BM>(n0, row0);
        out.store(sc);
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    {
        if (!acc.is_valid_element(i)) continue;
        auto ids = acc.get_multidimensional_index(i);
        const int n = n0 + ids[0], m = row0 + ids[1];
        if (m < row_lo) continue;
        const float sx = tpk[m] * (1.0f / (127.0f * 127.0f));
        C[(long)m * a.ld + n] = float(acc[i]) * (wpk[n] * sx);
    }
}

#define IA(TM, TN, TK, SG) template [[host_name("ga_" #TM "_" #TN "_" #TK "_" #SG)]] kernel void ga<TM, TN, TK, SG>(device const int8_t*, device const int8_t*, device float*, device const float*, device const float*, constant GArgs&, uint3, ushort);
#define IB(BM, BN, BK, NSG) template [[host_name("gb_" #BM "_" #BN "_" #BK "_" #NSG)]] kernel void gb<BM, BN, BK, NSG>(device const int8_t*, device const int8_t*, device float*, device const float*, device const float*, constant GArgs&, uint3);
IA(32, 64, 64, 4)
IA(64, 32, 64, 4)
IA(64, 64, 64, 4)
IA(32, 64, 64, 8)
IB(64, 64, 64, 4)
IB(64, 128, 64, 4)
IB(128, 64, 64, 4)
IB(128, 128, 64, 4)
IB(128, 128, 64, 8)
IB(64, 128, 32, 4)
IB(64, 128, 128, 4)
IB(128, 128, 32, 8)
IB(128, 64, 64, 8)
IB(64, 256, 64, 8)
IB(256, 64, 64, 8)
IB(128, 256, 64, 8)

// ---- variant C: SGM x SGN simdgroups, each a TM x TN tile on its own (execution_simdgroup), K step TK; band ordering
template <int TM, int TN, int TK, int SGM, int SGN>
kernel void gc(device const int8_t* A [[buffer(0)]], device const int8_t* B [[buffer(1)]], device float* C [[buffer(2)]],
               device const float* wpk [[buffer(3)]], device const float* tpk [[buffer(4)]], constant GArgs& a [[buffer(5)]],
               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = TM * SGM, BN = TN * SGN;
    const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM;
    const int g = int(tg.x);
    const int bnd = max(a.band, 1);
    const int band = g / (bnd * ntiles), in_band = g % (bnd * ntiles);
    const int band_rows = min(bnd, mtiles - band * bnd);
    const int tm = band * bnd + in_band % band_rows, tn = in_band / band_rows;
    const int n0 = tn * BN + (sg % SGN) * TN;
    const int row_lo = tm * BM + (sg / SGN) * TM, row0 = min(row_lo, a.M - TM);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t*)B, dextents<int32_t, 2>(a.K, a.N));
    auto sa = tA.template slice<TK, TM>(0, row0);
    auto sb = tB.template slice<TK, TN>(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), int>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k0 = 0; k0 < a.K; k0 += TK)
    {
        auto xa = tA.template slice<TK, TM>(k0, row0);
        auto xb = tB.template slice<TK, TN>(k0, n0);
        op.run(xa, xb, acc);
    }
    auto out = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), float>();
    _Pragma("clang loop unroll(full)")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
    {
        if (!acc.is_valid_element(i)) continue;
        auto ids = acc.get_multidimensional_index(i);
        const int n = n0 + ids[0], m = row0 + ids[1];
        const float sx = tpk[m] * (1.0f / (127.0f * 127.0f));
        out[i] = float(acc[i]) * (wpk[n] * sx);
    }
    if (row0 == row_lo)
    {
        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(a.ld, a.M));
        auto sc = tC.template slice<TN, TM>(n0, row0);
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
            if (m >= row_lo) C[(long)m * a.ld + n] = out[i];
        }
    }
}
#define IC(TM, TN, TK, SGM, SGN) template [[host_name("gc_" #TM "_" #TN "_" #TK "_" #SGM "x" #SGN)]] kernel void gc<TM, TN, TK, SGM, SGN>(device const int8_t*, device const int8_t*, device float*, device const float*, device const float*, constant GArgs&, uint3, ushort);
IC(64, 32, 64, 2, 4)
IC(64, 32, 128, 2, 4)
IC(32, 64, 64, 4, 2)
IC(32, 64, 128, 4, 2)
IC(64, 64, 64, 2, 2)
IC(64, 64, 128, 2, 2)
IC(32, 32, 128, 4, 4)
IC(64, 32, 128, 2, 2)
IB(64, 128, 256, 4)
IB(128, 64, 128, 4)
IB(64, 64, 128, 4)
IB(128, 128, 128, 8)
IB(64, 256, 128, 8)
IB(64, 128, 128, 8)
IB(32, 128, 128, 4)
