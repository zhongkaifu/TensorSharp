// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Hyper-connections in a step of 1 to 16 rows (TSG_GRAPH_STEP_HC_READ, TSG_GRAPH_STEP_HC_WRITE), over tsg_step_tile.metal's sums. A row
// is hc residual streams of n floats. A read norms every stream, x_c = s_c / sqrt(mean(s_c^2) + eps) * gamma_c, and gives the streams'
// gated mean, 1 / hc * sum_c x_c * sigmoid(up_c silu(down x / hc)), and the write's weights inject x; a write adds the block's output b
// to every stream, s_c + b * 2 sigmoid(weight_c / hc), and leaves the sum of every new stream's squares for the next read.
struct TsgHcArgs { uint n, hc, T, rank; float eps; uint out; float unit; };

// One stream of a row a threadgroup, eight simdgroups. `Write`: the stream with the block's output, else its squares alone.
template <bool Write>
kernel void tsg_step_hc_streams(constant TsgHcArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device const float* b [[buffer(2)]],
                                device const float* weights [[buffer(3)]], device float* out [[buffer(4)]], device float* squares [[buffer(5)]],
                                threadgroup float* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint stream = tg.y * a.hc + tg.x;
    const float w = Write ? 2.0f / (1.0f + exp(-weights[stream] * (1.0f / float(a.hc)))) : 0.0f;
    float sum = 0.0f;
    for (uint i = uint(tid) * 4; i < a.n; i += 1024)
    {
        float4 v = float4(*(device const packed_float4*)(s + ulong(stream) * a.n + i));
        if (Write)
        {
            v += float4(*(device const packed_float4*)(b + ulong(tg.y) * a.n + i)) * w;
            *(device packed_float4*)(out + ulong(stream) * a.n + i) = packed_float4(v);
        }
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float all = 0.0f;
#pragma unroll
    for (ushort q = 0; q < 8; ++q) all += parts[q];
    squares[stream] = all;
}
template [[host_name("tsg_step_hc_write")]] kernel decltype(tsg_step_hc_streams<true>) tsg_step_hc_streams<true>;
template [[host_name("tsg_step_hc_squares")]] kernel decltype(tsg_step_hc_streams<false>) tsg_step_hc_streams<false>;

// The normed streams of the rows, four values at once.
struct TsgHcNormed
{
    device const float *s, *gamma, *squares;
    constant TsgHcArgs& a;
    uint row;
    inline float4 at(uint t, uint i) const
    {
        const float factor = 1.0f / sqrt(squares[t * a.hc + i / a.n] / float(a.n) + a.eps);
        return float4(*(device const packed_float4*)(s + ulong(t) * (a.n * a.hc) + i)) * factor * float4(*(device const packed_float4*)(gamma + i));
    }
    inline float4 operator()(ushort f, uint i) const { return row + 8 * f < a.T ? at(row + 8 * f, i) : float4(0.0f); }
};

// silu(down x / hc) [rank, T] and, from the last threadgroup, inject x [hc, T]: 16 columns a threadgroup.
template <ushort F>
kernel void tsg_step_hc_down(constant TsgHcArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device const float* gamma [[buffer(2)]],
                             device const float* squares [[buffer(3)]], device const uchar* down [[buffer(4)]], device const uchar* inject [[buffer(5)]],
                             device float* low [[buffer(6)]], device float* weights [[buffer(7)]], threadgroup float* parts [[threadgroup(0)]],
                             uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint width = a.n * a.hc, row_bytes = width / 32 * 34, c0 = tg * 16;
    const bool rank = c0 < a.rank;
    const uint live = rank ? min(a.rank - c0, 16u) : a.hc;
    float4 sum[F];
    tsg_step_q8_sums<F>(sum, rank ? down + ulong(c0) * row_bytes : inject, row_bytes, live, sg, width / 32,
                        TsgHcNormed{ s, gamma, squares, a, tsg_step_lane(lane).y }, lane);
    tsg_step_share<F>(sum, parts, sg, lane);
    for (uint o = sg * 32 + lane; o < uint(F) * 32; o += 32 * TSG_STEP_S)
    {
        const uint t = o / 4, c = o % 4 * 4;
        if (t >= a.T || c >= live) continue;
        const float4 v = tsg_step_total<F>(parts, t, c), u = v * (1.0f / float(a.hc));
        if (rank) *(device packed_float4*)(low + ulong(t) * a.rank + c0 + c) = packed_float4(u / (1.0f + exp(-u)));
        else *(device packed_float4*)(weights + ulong(t) * a.hc + c) = packed_float4(v);
    }
}
template [[host_name("tsg_step_hc_down_8")]] kernel decltype(tsg_step_hc_down<1>) tsg_step_hc_down<1>;
template [[host_name("tsg_step_hc_down_16")]] kernel decltype(tsg_step_hc_down<2>) tsg_step_hc_down<2>;

// The streams' gated mean, 16 of its columns a threadgroup: hc times TSG_STEP_S simdgroups, a stream's gates from TSG_STEP_S of them.
template <ushort F>
kernel void tsg_step_hc_mix(constant TsgHcArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device const float* gamma [[buffer(2)]],
                            device const float* squares [[buffer(3)]], device const uchar* up [[buffer(4)]], device const float* low [[buffer(5)]],
                            device float* mixed [[buffer(6)]], threadgroup float* parts [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint c0 = tg * 16, stream = sg / TSG_STEP_S, row_bytes = a.rank / 32 * 34;
    float4 sum[F];
    tsg_step_q8_sums<F>(sum, up + ulong(stream * a.n + c0) * row_bytes, row_bytes, 16, sg % TSG_STEP_S, a.rank / 32,
                        TsgDenseRows{ low, a.rank, tsg_step_lane(lane).y, a.T }, lane);
    tsg_step_share<F>(sum, parts, sg, lane);
    const TsgHcNormed x{ s, gamma, squares, a, 0 };
    for (uint o = sg * 32 + lane; o < uint(F) * 32; o += 32 * TSG_STEP_S * a.hc)
    {
        const uint t = o / 4, c = o % 4 * 4;
        if (t >= a.T) continue;
        float4 m = 0.0f;
        for (uint h = 0; h < a.hc; ++h)
            m += x.at(t, h * a.n + c0 + c) / (1.0f + exp(-tsg_step_total<F>(parts + h * TSG_STEP_S * F * 128, t, c)));
        *(device packed_float4*)(mixed + ulong(t) * a.n + c0 + c) = packed_float4(m * (1.0f / float(a.hc)));
    }
}
template [[host_name("tsg_step_hc_mix_8")]] kernel decltype(tsg_step_hc_mix<1>) tsg_step_hc_mix<1>;
template [[host_name("tsg_step_hc_mix_16")]] kernel decltype(tsg_step_hc_mix<2>) tsg_step_hc_mix<2>;
