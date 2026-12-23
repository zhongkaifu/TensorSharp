// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The grouped expert kernels of moe.metal (ported from Strata) for the expert formats Strata's packs do not hold: the
// GSQ-RCO quantizations of DeepSeek V4.1 Flash 1214 mix IQ2_XXS, IQ2_XS and IQ1_M layer by layer, in down as in gate and
// up. The kernels are moe.metal's; this file adds the IQ1_M unit decoder and the instantiations.

// IQ1_M (ggml-common.h block_iq1_m: qs[32], qh[16], scales[8]): per 16 values two 8-value grid rows, each index 8 bits of
// qs and 3 of qh, each row shifted by -1 +/- 1/8 (qh's fourth bit), under one 3-bit scale; the block's f16 scale lies in
// the four scale words' high nibbles. iq1s_grid_gpu holds a grid row's digits + 1 in nibbles, values 0..3 low, 4..7 high.
template <> inline float deq<T_IQ1_M>(device const uchar* b, int ui, thread float* q, threadgroup const uint*) {
    const int ib = ui >> 1, h = ui & 1;
    device const uchar* qs = b + 4 * ib + 2 * h;
    const uint qh = b[32 + 2 * ib + h];
    device const ushort* sc = (device const ushort*)(b + 48);
    const uint2 g = uint2(iq1s_grid_gpu[uint(qs[0]) | ((qh << 8) & 0x700u)], iq1s_grid_gpu[uint(qs[1]) | ((qh << 4) & 0x700u)]);
    const float2 o = float2((qh & 0x08u) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA, (qh & 0x80u) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA);
    for (int r = 0; r < 2; ++r) {
        const uchar4 v = as_type<uchar4>(g[r]);
        const float4 lo = float4(v & uchar4(15)) + o[r], hi = float4(v >> 4) + o[r];
        for (int j = 0; j < 4; ++j) {
            q[8 * r + j] = lo[j];
            q[8 * r + 4 + j] = hi[j];
        }
    }
    const ushort d = ushort((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    return float(as_type<half>(d)) * float(2 * ((uint(sc[ib >> 1]) >> (6 * (ib & 1) + 3 * h)) & 7u) + 1);
}

GU_SET(T_IQ1_M)
DN_SET(T_IQ1_M)
DN_SET(T_IQ2_XXS)
DN_SET(T_IQ2_XS)
