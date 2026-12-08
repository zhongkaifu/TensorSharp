// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The tensor API's own rate on this GPU: one TM x TN x TK product run over and over from tiles that stay in the cache
// (peak.mm). M5 Pro: int8 65-66 TOPS, F16 33 TFLOP/s.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct GArgs { int M, N, K, ld, band, mode; };
// The same TMxTN x TK product a.K/TK times from a tile that stays in the cache: the matrix units' rate.
template <typename T, typename Acc, int TM, int TN, int TK>
kernel void peak(device const T* A [[buffer(0)]], device const T* B [[buffer(1)]], device Acc* C [[buffer(2)]],
                 device const float* wpk [[buffer(3)]], device const float* tpk [[buffer(4)]], constant GArgs& a [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device T, dextents<int32_t, 2>, tensor_inline> tA((device T*)A, dextents<int32_t, 2>(TK, TM * 8));
    tensor<device T, dextents<int32_t, 2>, tensor_inline> tB((device T*)B, dextents<int32_t, 2>(TK, TN * 8));
    auto sa = tA.template slice<TK, TM>(0, (sg % 8) * TM);
    auto sb = tB.template slice<TK, TN>(0, (sg / 8) * TN);
    auto acc = op.template get_destination_cooperative_tensor<decltype(sa), decltype(sb), Acc>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
    for (int k0 = 0; k0 < a.K; k0 += TK) op.run(sa, sb, acc);
    Acc s = 0;
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) s += acc[i];
    C[tg.x * 32 + sg] = s;
}
template [[host_name("p_i8_32_64_64")]] kernel void peak<int8_t, int, 32, 64, 64>(device const int8_t*, device const int8_t*, device int*, device const float*, device const float*, constant GArgs&, uint3, ushort);
template [[host_name("p_i8_64_32_128")]] kernel void peak<int8_t, int, 64, 32, 128>(device const int8_t*, device const int8_t*, device int*, device const float*, device const float*, constant GArgs&, uint3, ushort);
template [[host_name("p_i8_16_32_64")]] kernel void peak<int8_t, int, 16, 32, 64>(device const int8_t*, device const int8_t*, device int*, device const float*, device const float*, constant GArgs&, uint3, ushort);
template [[host_name("p_h_32_64_64")]] kernel void peak<half, float, 32, 64, 64>(device const half*, device const half*, device float*, device const float*, device const float*, constant GArgs&, uint3, ushort);
