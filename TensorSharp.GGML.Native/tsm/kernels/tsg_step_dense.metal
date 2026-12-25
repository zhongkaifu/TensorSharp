// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A dense product of a few rows (TSG_GRAPH_DENSE_ROWS): F32 rows [K, T] times a Q8_0 matrix [K, N] -> F32 [N, T], over
// tsg_step_tile.metal's sums. A threadgroup computes 16 columns of every row.
struct TsgDenseArgs { uint K, N, T, row_bytes, ld_x, ld_y; };

struct TsgDenseRows
{
    device const float* x;
    uint ld, row, rows;
    inline float4 operator()(ushort f, uint i) const
    {
        return row + 8 * f < rows ? float4(*(device const packed_float4*)(x + ulong(row + 8 * f) * ld + i)) : float4(0.0f);
    }
};

template <ushort F>
kernel void tsg_step_dense_q8(constant TsgDenseArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const uchar* w [[buffer(2)]],
                              device float* y [[buffer(3)]], threadgroup float* parts [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint c0 = tg * 16, live = min(a.N - c0, 16u);
    float4 sum[F];
    tsg_step_q8_sums<F>(sum, w + ulong(c0) * a.row_bytes, a.row_bytes, live, sg, a.K / 32,
                        TsgDenseRows{ x, a.ld_x, tsg_step_lane(lane).y, a.T }, lane);
    tsg_step_share<F>(sum, parts, sg, lane);
    for (uint o = sg * 32 + lane; o < uint(F) * 32; o += 32 * TSG_STEP_S)
    {
        const uint t = o / 4, c = o % 4 * 4;
        if (t < a.T && c < live) *(device packed_float4*)(y + ulong(t) * a.ld_y + c0 + c) = packed_float4(tsg_step_total<F>(parts, t, c));
    }
}
template [[host_name("tsg_step_dense_q8_8")]] kernel decltype(tsg_step_dense_q8<1>) tsg_step_dense_q8<1>;
template [[host_name("tsg_step_dense_q8_16")]] kernel decltype(tsg_step_dense_q8<2>) tsg_step_dense_q8<2>;
template [[host_name("tsg_step_dense_q8_32")]] kernel decltype(tsg_step_dense_q8<4>) tsg_step_dense_q8<4>;
