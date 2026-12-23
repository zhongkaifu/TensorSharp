// Ported from Strata (https://github.com/Niko1221/Strata) metal/kernels/moe_mm.metal at 146df3c4.
// MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors; see ../LICENSE-STRATA.
//
// The prompt chunk's grouped expert GEMM (tsm_moe_mm.metal) for the i-quant experts, whose decode costs more than their
// products: a tile is a GROUP of up to MS consecutive 16-row subtiles of ONE expert, and the weights of a TN x TK block are
// decoded once per k step and multiplied with every subtile of the group. tiles[i] = (expert | subtiles << 16, first row);
// each subtile accumulates on its own, so a row's values do not depend on the group it is in.
//   mm_gu6    HS[row][f] = silu(x . gate_f) * (x . up_f), fp32 accumulation, stored as half
//   mm_down6  YE[row][d] = h . down_d, fp32
// Changes from upstream (TensorSharp): only these two kernels and the pair decoders (W8) of IQ2_XXS, IQ2_XS and IQ1_M are
// taken, instantiated for gate / up and for down (DeepSeek V4.1 Flash 1214's GSQ-RCO files mix the three layer by layer);
// the epilogue applies MmArgs.limit (the clamped SwiGLU) as mm_gu3's here does; IQ1_M reads ggml's Metal grid
// (iq1s_grid_gpu) instead of the 64-bit one, which ggml-common.h does not give a Metal library. Compiled after tsm_moe_mm.metal.

static inline float mm_swiglu(float g, float u, uint limit) {
    if (limit != 0u) {   // gate <= L, up in [-L, L], as the host kernels clamp them
        const float L = as_type<float>(limit);
        g = min(g, L);
        u = clamp(u, -L, L);
    }
    return g / (1.0f + exp(-g)) * u;
}

template <> struct W8<T_IQ2_XXS> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 66;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint a0 = rd32(bl + 2 + 8 * ib), a1 = rd32(bl + 2 + 8 * ib + 4);
        const float sc = rdh(bl) * (0.5f + float(a1 >> 28)) * 0.25f;
        const uint i0 = (a0 >> (8 * l)) & 255, i1 = (a0 >> (8 * (l + 2))) & 255;
        const uint s0 = ksg(tab, 512, (a1 >> (7 * l)) & 127), s1 = ksg(tab, 512, (a1 >> (7 * (l + 2))) & 127);
        a = w4_signed(g_iq2xxs(tab, i0, hh), hh ? s0 >> 4 : s0, sc);
        b = w4_signed(g_iq2xxs(tab, i1, hh), hh ? s1 >> 4 : s1, sc);
    }
};
template <> struct W8<T_IQ2_XS> {
    static inline void run(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        device const uchar* bl = row + (k >> 8) * 74;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        device const ushort* q = (device const ushort*)(bl + 2) + 4 * ib;
        const uint v0 = q[l], v1 = q[l + 2];
        const uint scb = bl[66 + ib];
        const float d = rdh(bl);
        const float sc0 = d * (0.5f + float((scb >> (4 * (l >> 1))) & 15)) * 0.25f;
        const float sc1 = d * (0.5f + float((scb >> (4 * ((l + 2) >> 1))) & 15)) * 0.25f;
        const uint s0 = ksg(tab, 1024, v0 >> 9), s1 = ksg(tab, 1024, v1 >> 9);
        a = w4_signed(g_iq2xs(tab, v0 & 511, hh), hh ? s0 >> 4 : s0, sc0);
        b = w4_signed(g_iq2xs(tab, v1 & 511, hh), hh ? s1 >> 4 : s1, sc1);
    }
};
// IQ1_M's four weights k .. k + 3 (k % 4 == 0), in ggml's dequantize_row_iq1_m arithmetic
template <typename P>
static inline half4 iq1m_w4(P row, int k) {
    const P bl = row + (k >> 8) * 56;
    const int ib = (k & 255) >> 5, g = (k & 31) >> 3, hh = (k & 7) >> 2;
    const uint s0 = uint(bl[48]) | (uint(bl[49]) << 8), s1 = uint(bl[50]) | (uint(bl[51]) << 8);
    const uint s2 = uint(bl[52]) | (uint(bl[53]) << 8), s3 = uint(bl[54]) | (uint(bl[55]) << 8);
    const float d = float(as_type<half>(ushort((s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u))));
    const uint sc = uint(((const device ushort*) (bl + 48))[ib >> 1]);
    const float dl = d * float(2u * ((sc >> (6u * uint(ib & 1) + (g < 2 ? 0u : 3u))) & 7u) + 1u);
    const uint qh = (g < 2) ? uint(bl[32 + 2 * ib]) : uint(bl[33 + 2 * ib]);
    const uint idx = uint(bl[4 * ib + g]) | (((g & 1) != 0) ? ((qh << 4u) & 0x700u) : ((qh << 8u) & 0x700u));
    const bool neg = ((g & 1) != 0) ? ((qh & 0x80u) != 0u) : ((qh & 0x08u) != 0u);
    // iq1s_grid_gpu: a grid row's eight digits (-1, 0, 1) + 1, values 0..3 in the bytes' low nibbles, 4..7 in the high ones
    const uint4 digit = (uint4(iq1s_grid_gpu[idx]) >> (uint4(0, 8, 16, 24) + 4u * uint(hh))) & 0xfu;
    return half4(dl * (float4(digit) - (neg ? 1.125f : 0.875f)));
}
template <> struct W8<T_IQ1_M> {
    template <typename P>
    static inline void run(P row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
        (void) tab;
        a = iq1m_w4(row, k);
        b = iq1m_w4(row, k + 16);
    }
};

template <int F, int MS, int TN, int TK, int SG>
kernel void mm_gu6(device const uchar* W [[buffer(0)]], device const half* XS [[buffer(1)]],
                   device half* HS [[buffer(2)]], device const int2* tiles [[buffer(3)]], constant MmArgs& a [[buffer(4)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 16;
    threadgroup float ot[SG][TM * TN];
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, n0 = (int(tg.x) * SG + sg) * TN;
    device const uchar* E = W + ulong(e) * a.gu_stride;
    device const uchar* g0 = E + a.gate_off + ulong(n0) * a.gu_row;
    device const uchar* u0 = E + a.up_off + ulong(n0) * a.gu_row;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)XS, dextents<int32_t, 2>(a.n_embd, 1 << 30));
    auto rg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ru = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA = tX.template slice<TK, TM>(0, row0);
#define MM6_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rg)>, float>()
    auto accg0 = MM6_DST;
    auto accu0 = MM6_DST;
    auto accg1 = MM6_DST;
    auto accu1 = MM6_DST;
    auto accg2 = MM6_DST;
    auto accu2 = MM6_DST;
    auto accg3 = MM6_DST;
    auto accu3 = MM6_DST;
#undef MM6_DST
    for (uint16_t i = 0; i < accg0.get_capacity(); ++i)
        if (accg0.is_valid_element(i)) {
            accg0[i] = 0.0f; accu0[i] = 0.0f;
            if (MS > 1) { accg1[i] = 0.0f; accu1[i] = 0.0f; }
            if (MS > 2) { accg2[i] = 0.0f; accu2[i] = 0.0f; }
            if (MS > 3) { accg3[i] = 0.0f; accu3[i] = 0.0f; }
        }
    for (int k0 = 0; k0 < int(a.n_embd); k0 += TK) {
        const uint16_t cap = rg.get_capacity(), half_cap = cap / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rg.get_multidimensional_index(i);
            const int k = k0 + ix[0], n = ix[1];
            half4 wg, wu, wg2, wu2;
            W8<F>::run(g0 + ulong(n) * a.gu_row, k, tab, wg, wg2);
            W8<F>::run(u0 + ulong(n) * a.gu_row, k, tab, wu, wu2);
            rg[i] = wg.x; rg[i + 1] = wg.y; rg[i + 2] = wg.z; rg[i + 3] = wg.w;
            ru[i] = wu.x; ru[i + 1] = wu.y; ru[i + 2] = wu.z; ru[i + 3] = wu.w;
            const uint16_t j = i + half_cap;
            rg[j] = wg2.x; rg[j + 1] = wg2.y; rg[j + 2] = wg2.z; rg[j + 3] = wg2.w;
            ru[j] = wu2.x; ru[j + 1] = wu2.y; ru[j + 2] = wu2.z; ru[j + 3] = wu2.w;
        }
        tA = tX.template slice<TK, TM>(k0, row0);
        op.run(tA, rg, accg0);
        op.run(tA, ru, accu0);
        if (MS > 1 && nsub > 1) {
            tA = tX.template slice<TK, TM>(k0, row0 + 16);
            op.run(tA, rg, accg1);
            op.run(tA, ru, accu1);
        }
        if (MS > 2 && nsub > 2) {
            tA = tX.template slice<TK, TM>(k0, row0 + 32);
            op.run(tA, rg, accg2);
            op.run(tA, ru, accu2);
        }
        if (MS > 3 && nsub > 3) {
            tA = tX.template slice<TK, TM>(k0, row0 + 48);
            op.run(tA, rg, accg3);
            op.run(tA, ru, accu3);
        }
    }
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot[sg], dextents<int32_t, 2>(TN, TM));
#define MM6_OUT(S, AG, AU) \
    if (MS > S && nsub > S) { \
        for (uint16_t i = 0; i < AG.get_capacity(); ++i) \
            if (AG.is_valid_element(i)) { AG[i] = mm_swiglu(AG[i], AU[i], a.limit); } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        AG.store(tO); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int it = lane; it < TM * TN; it += 32) { \
            const int m = it / TN, f = it - m * TN; \
            HS[ulong(row0 + S * 16 + m) * a.n_ff + n0 + f] = half(ot[sg][it]); \
        } \
    }
    MM6_OUT(0, accg0, accu0)
    MM6_OUT(1, accg1, accu1)
    MM6_OUT(2, accg2, accu2)
    MM6_OUT(3, accg3, accu3)
#undef MM6_OUT
}

template <int F, int MS, int TN, int TK, int SG>
kernel void mm_down6(device const uchar* W [[buffer(0)]], device const half* HS [[buffer(1)]],
                     device float* YE [[buffer(2)]], device const int2* tiles [[buffer(3)]], constant MmArgs& a [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 16;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, n0 = (int(tg.x) * SG + sg) * TN;
    device const uchar* w0 = W + ulong(e) * a.d_stride + a.down_off + ulong(n0) * a.d_row;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)HS, dextents<int32_t, 2>(a.n_ff, 1 << 30));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA = tH.template slice<TK, TM>(0, row0);
#define MM6_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>()
    auto acc0 = MM6_DST;
    auto acc1 = MM6_DST;
    auto acc2 = MM6_DST;
    auto acc3 = MM6_DST;
#undef MM6_DST
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if (MS > 1) acc1[i] = 0.0f;
            if (MS > 2) acc2[i] = 0.0f;
            if (MS > 3) acc3[i] = 0.0f;
        }
    for (int k0 = 0; k0 < int(a.n_ff); k0 += TK) {
        const uint16_t half_cap = rw.get_capacity() / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rw.get_multidimensional_index(i);
            half4 w, w2;
            W8<F>::run(w0 + ulong(ix[1]) * a.d_row, k0 + ix[0], tab, w, w2);
            rw[i] = w.x; rw[i + 1] = w.y; rw[i + 2] = w.z; rw[i + 3] = w.w;
            const uint16_t j = i + half_cap;
            rw[j] = w2.x; rw[j + 1] = w2.y; rw[j + 2] = w2.z; rw[j + 3] = w2.w;
        }
        tA = tH.template slice<TK, TM>(k0, row0);
        op.run(tA, rw, acc0);
        if (MS > 1 && nsub > 1) { tA = tH.template slice<TK, TM>(k0, row0 + 16); op.run(tA, rw, acc1); }
        if (MS > 2 && nsub > 2) { tA = tH.template slice<TK, TM>(k0, row0 + 32); op.run(tA, rw, acc2); }
        if (MS > 3 && nsub > 3) { tA = tH.template slice<TK, TM>(k0, row0 + 48); op.run(tA, rw, acc3); }
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(YE, dextents<int32_t, 2>(a.n_embd, 1 << 30));
    acc0.store(tY.slice(n0, row0));
    if (MS > 1 && nsub > 1) acc1.store(tY.slice(n0, row0 + 16));
    if (MS > 2 && nsub > 2) acc2.store(tY.slice(n0, row0 + 32));
    if (MS > 3 && nsub > 3) acc3.store(tY.slice(n0, row0 + 48));
}

#define TSM_MMGU6(F, M, N, K, S) template [[host_name("mm_gu6_" #F "_" #M "_" #N "_" #K "_" #S)]] kernel decltype(mm_gu6<F, M, N, K, S>) mm_gu6<F, M, N, K, S>;
#define TSM_MMDN6(F, M, N, K, S) template [[host_name("mm_down6_" #F "_" #M "_" #N "_" #K "_" #S)]] kernel decltype(mm_down6<F, M, N, K, S>) mm_down6<F, M, N, K, S>;
TSM_MMGU6(16, 4, 16, 32, 4) TSM_MMGU6(17, 4, 16, 32, 4) TSM_MMGU6(29, 4, 16, 32, 4)
TSM_MMDN6(16, 4, 32, 32, 4) TSM_MMDN6(17, 4, 32, 32, 4) TSM_MMDN6(29, 4, 32, 32, 4)
