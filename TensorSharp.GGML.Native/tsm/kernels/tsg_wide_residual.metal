// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A residual of three streams with constant weights (Mistral 5's wide residual) on ggml_metal (TSG_WIDE_RESIDUAL; tsg_metal_wide.mm runs it): a
// block's output goes into every stream, s_c = keep_c s_c + add_c u, and the next block's inputs are read from them, each
// y = rms_norm(sum over c of read_c s_c) gain. One pass does the write and up to two reads behind it, a threadgroup of 256 a row: as a pass
// each, a read takes the 36 KB a row that the write has just stored back from memory.
struct tsg_wide_args
{
    uint n, rows;             // the values of a stream; the rows
    uint addends;             // of the write: one or two block outputs, or 0: there is no write, the reads take the streams as they are
    uint reads;               // 0 to 2
    uint floats, halves;      // bit i: read i's rows are kept as floats, as the half rows of dense products (tsg_step_rows.metal)
    float eps;
    float keep[3], add[3], read[2][3];
};

kernel void tsg_wide_rows(constant tsg_wide_args& a [[buffer(0)]], device const float* streams [[buffer(1)]], device const float* u [[buffer(2)]],
                          device const float* v [[buffer(3)]], device const float* gain0 [[buffer(4)]], device const float* gain1 [[buffer(5)]],
                          device float* out [[buffer(6)]], device float* y0 [[buffer(7)]], device float* y1 [[buffer(8)]], device half* h0 [[buffer(9)]],
                          device half* h1 [[buffer(10)]], device float* unit0 [[buffer(11)]], device float* unit1 [[buffer(12)]],
                          threadgroup float2* part [[threadgroup(0)]], uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr uint kRun = 1024;   // the values between two that a thread takes, four at a time
    const uint first = 4 * uint(tid);
    if (t >= a.rows)
    {
        // Half rows come in whole tiles of 32: those past the last are zero.
        for (uint e = first; e < a.n; e += kRun)
        {
            if (a.halves & 1) *(device packed_half4*)(h0 + ulong(t) * a.n + e) = packed_half4(0.0h);
            if (a.halves & 2) *(device packed_half4*)(h1 + ulong(t) * a.n + e) = packed_half4(0.0h);
        }
        return;
    }
    const auto four = [](device const float* p) { return float4(*(device const packed_float4*)p); };
    device const float* row = streams + ulong(t) * (3 * a.n);
    device float* to = out + ulong(t) * (3 * a.n);
    u += ulong(t) * a.n;
    v += ulong(t) * a.n;
    float4 mean[2][8];
    float2 squares = 0.0f;
    ushort i = 0;
    for (uint e = first; e < a.n; e += kRun, ++i)
    {
        float4 s[3] = { four(row + e), four(row + a.n + e), four(row + 2 * a.n + e) };
        if (a.addends != 0)
        {
            float4 x = four(u + e);
            if (a.addends == 2) x += four(v + e);
#pragma unroll
            for (ushort c = 0; c < 3; ++c)
            {
                s[c] = s[c] * a.keep[c] + x * a.add[c];
                *(device packed_float4*)(to + c * a.n + e) = packed_float4(s[c]);
            }
        }
#pragma unroll
        for (ushort r = 0; r < 2; ++r)
        {
            if (r >= a.reads) continue;
            const float4 m = s[0] * a.read[r][0] + s[1] * a.read[r][1] + s[2] * a.read[r][2];
            mean[r][i] = m;
            squares[r] += dot(m, m);
        }
    }
    if (a.reads == 0) return;
    squares = simd_sum(squares);
    if (lane == 0) part[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = part[0];
#pragma unroll
    for (ushort p = 1; p < 8; ++p) squares += part[p];
    const float2 unit = 1.0f / sqrt(squares / float(a.n) + a.eps);
    i = 0;
    for (uint e = first; e < a.n; e += kRun, ++i)
#pragma unroll
        for (ushort r = 0; r < 2; ++r)
        {
            if (r >= a.reads) continue;
            const float4 y = mean[r][i] * unit[r] * four((r == 0 ? gain0 : gain1) + e);
            if (a.floats >> r & 1) *(device packed_float4*)((r == 0 ? y0 : y1) + ulong(t) * a.n + e) = packed_float4(y);
            if (a.halves >> r & 1) *(device packed_half4*)((r == 0 ? h0 : h1) + ulong(t) * a.n + e) = packed_half4(half4(y));
        }
    if (tid == 0 && (a.halves & 1)) unit0[t] = 1.0f;
    if (tid == 0 && (a.halves & 2)) unit1[t] = 1.0f;
}
