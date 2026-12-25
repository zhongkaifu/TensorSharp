#undef kernel
// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A decode step's attention over several sequences at once on ggml_metal, and the store of its K/V rows
// (tsg_metal_decode_attn.mm). Each sequence attends a cache of its own, so ggml runs a flash attention and two set_rows a
// sequence and layer: three kernels one after another, each too small to fill the GPU, behind three barriers. Here one
// dispatch stores every sequence's rows, one computes every sequence's attention and one joins its parts.
//
// The arithmetic is ggml's own: ggml-metal's kernel_flash_attn_ext_vec (kernels/fa_vec_common.metal, embedded unmodified above
// this file and called here as a function) for each sequence with its own cache, mask and window, compiled with ggml-metal's
// options, so a sequence's result is its flash attention's bit for bit. Two things are arranged differently, neither of which
// changes a value: over a long window TSG_Q query heads of a key/value head are the rows of one threadgroup, which reads its
// keys and values once for them (ggml's kernel gives every head a threadgroup, as the host does over a short window), and the
// parts of a cache that hold no cells of a window are not dispatched (they add zeros).
//
// The host compiles one library a shape: TSG_DK, TSG_DV (the head widths), TSG_NE (ggml's elements a thread for them) and
// TSG_Q.

#define TSG_NWG 32   // ggml's parts of a cache (nwg)

struct tsg_attn_lane
{
    device const char * k;
    device const char * v;
    device const char * mask;
    int32_t index;    // the sequence's row of q, of the scratch and of dst
    int32_t args;     // its window's argument block
};

struct tsg_attn_args
{
    uint64_t q_seq;     // bytes between two sequences' queries
    uint64_t tmp_seq;   // bytes of a sequence's parts
    int32_t heads;
    int32_t groups;     // heads / TSG_Q
    int32_t cells;      // cells a part holds a round (32 * nsg)
    int32_t pad;
};

// Grid (parts, groups, sequences), threadgroups of (32, nsg).
kernel void tsg_decode_attn_parts(
        constant ggml_metal_kargs_flash_attn_ext_vec * windows [[buffer(0)]],
        constant tsg_attn_lane * lanes [[buffer(1)]],
        constant tsg_attn_args & a     [[buffer(2)]],
        device const char * q          [[buffer(3)]],
        device       char * tmp        [[buffer(4)]],
        threadgroup  half * shmem      [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]])
{
    constant tsg_attn_lane & lane = lanes[tgpig.z];
    constant ggml_metal_kargs_flash_attn_ext_vec & w = windows[lane.args];
    if ((int) tgpig.x * a.cells >= w.ne11) return;   // no cell of this window: tsg_decode_attn_join reads zeros
    kernel_flash_attn_ext_vec<half, half, half, float, float, float, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4, TSG_DK, TSG_DV, TSG_NE, TSG_Q>(
        w, q + lane.index*a.q_seq, lane.k, lane.v, lane.mask, q, q, tmp + lane.index*a.tmp_seq, q, shmem,
        uint3(0, tgpig.y, tgpig.x), tiisg, sgitg);
}

// kernel_flash_attn_ext_vec_reduce (kernels/fa_aux.metal) for one query head of one sequence: grid (heads, sequences),
// threadgroups of 32 lanes (the parts) by any number of simdgroups (the result's columns).
kernel void tsg_decode_attn_join(
        constant ggml_metal_kargs_flash_attn_ext_vec * windows [[buffer(0)]],
        constant tsg_attn_lane * lanes [[buffer(1)]],
        constant tsg_attn_args & a     [[buffer(2)]],
        device const char * tmp        [[buffer(3)]],
        device       char * dst        [[buffer(4)]],
        uint2  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort nsgs [[simdgroups_per_threadgroup]])
{
    constant tsg_attn_lane & lane = lanes[tgpig.y];
    const uint h = tgpig.x;
    const uint64_t rid = h/TSG_Q + (uint64_t) (h%TSG_Q)*a.groups;   // where the parts' kernel puts the head
    const short iwg = tiisg;
    const bool ran = iwg*a.cells < windows[lane.args].ne11;
    device const char * htmp = tmp + lane.index*a.tmp_seq;

    device const float * ss = (device const float *) htmp + (uint64_t) a.heads*TSG_DV*TSG_NWG;

    float S = ran ? ss[rid*(2*TSG_NWG) + 2*iwg + 0] : 0.0f;
    float M = ran ? ss[rid*(2*TSG_NWG) + 2*iwg + 1] : -FLT_MAX/2;

    const float m  = simd_max(M);
    const float ms = exp(M - m);

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = TSG_DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*TSG_NWG;
    device       float4 * dst4  = (device       float4 *) dst + ((uint64_t) lane.index*a.heads + h)*DV4;

    for (short i = sgitg; i < DV4; i += nsgs) {
        const float4 v = simd_sum((ran ? htmp4[i*TSG_NWG + iwg] : float4(0.0f))*ms);

        if (iwg == 0) {
            dst4[i] = v*S;
        }
    }
}
