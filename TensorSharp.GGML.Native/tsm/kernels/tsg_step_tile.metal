// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A few F32 rows times quantized weights on the tensor API, for a decode or verify step (tsg_metal_step.mm).
//
// MPP's matmul2d multiplies whole matrices of 16 rows, 16 columns and 32 inputs with both operands in a simdgroup's registers.
// One pass over the weights therefore serves 16 half rows for the price of one, and the pass costs what reading the weights
// costs. An F32 row takes two of them: what each value rounds to and what that leaves over, after a scale by the power of two
// that brings the largest of the 32 inputs into a half's top binade. Their products, added, are the F32 product to about 1e-7
// of it. A row's value depends neither on the number of rows in the step nor on the rows beside it.
//
// Where a lane finds its elements in those registers is MPP's own choice; the kernels rely on the layout of Apple's GPU
// family 10, and tsg_step_layout tells the host whether this device has it.
struct TsgQ8Block { half scale; packed_char4 q[8]; };   // ggml's block_q8_0

constant ushort TSG_STEP_S [[function_constant(0)]];    // the simdgroups of a threadgroup, each every S-th run of 32 inputs
constant bool TSG_STEP_RAGGED [[function_constant(1)]]; // the weight's rows do not fill the last threadgroup

// Lane l's elements: four neighbours along the first axis, from .x on, in line .y of eight.
static inline ushort2 tsg_step_lane(ushort l)
{
    return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3));
}

constexpr constant auto kTsgStepProduct = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);

// Whether a product of 16 rows, N columns and K inputs keeps its operands where the kernels look for them. Of a lane's elements,
//   left     8 k + 4 r + i  is input 16 k + x + i of row y + 8 r,        i < 4, r < 2, k < K / 16
//   right    N / 2 k + 4 j + i  is input 16 k + x + i of column y + 8 j,  j < N / 8
//   result   8 c + 4 r + i  is column 16 c + x + i of row y + 8 r,       c < N / 16
template <ushort N, ushort K, typename Right, matmul2d_descriptor::mode Mode>
static inline bool tsg_step_layout_of(ushort lane)
{
    constexpr auto product = matmul2d_descriptor(16, N, K, false, true, false, Mode);
    matmul2d<product, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, Right, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, Right, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const ushort2 at = tsg_step_lane(lane);
    bool ok = l.get_capacity() == K / 2 && r.get_capacity() == N * K / 32 && v.get_capacity() == N / 2;
    for (ushort i = 0; ok && i < K / 2; ++i)
    {
        const auto e = l.get_multidimensional_index(i);
        ok = l.is_valid_element(i) && uint(e[0]) == uint(i / 8 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 % 2 * 8);
    }
    for (ushort i = 0; ok && i < N * K / 32; ++i)
    {
        const auto e = r.get_multidimensional_index(i);
        ok = r.is_valid_element(i) && uint(e[0]) == uint(i / (N / 2) * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i % (N / 2) / 4 * 8);
    }
    for (ushort i = 0; ok && i < N / 2; ++i)
    {
        const auto e = v.get_multidimensional_index(i);
        ok = v.is_valid_element(i) && uint(e[0]) == uint(i / 8 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 % 2 * 8);
    }
    return ok;
}
kernel void tsg_step_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    using mode = matmul2d_descriptor::mode;
    const bool ok = width == 32 && tsg_step_layout_of<16, 32, int8_t, mode::multiply>(lane)
        && tsg_step_layout_of<32, 32, half, mode::multiply_accumulate>(lane) && tsg_step_layout_of<16, 32, half, mode::multiply_accumulate>(lane)
        && tsg_step_layout_of<32, 16, half, mode::multiply>(lane) && tsg_step_layout_of<32, 16, int8_t, mode::multiply>(lane);
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// A lane's 8 inputs of a run as halves: h what they round to, g what that leaves over, both times 1 / unit.
struct TsgHalves { half4 h0, h1, g0, g1; float unit; };
static inline TsgHalves tsg_step_halves(float4 x0, float4 x1)
{
    const float4 m4 = fmax(fabs(x0), fabs(x1));
    const float2 m2 = fmax(m4.xy, m4.zw);
    float m = fmax(m2.x, m2.y);
    m = fmax(m, simd_shuffle_xor(m, ushort(1)));   // the lanes of a row differ in bits 0 and 3
    m = fmax(m, simd_shuffle_xor(m, ushort(8)));
    const uint e = clamp(as_type<uint>(m) >> 23, 20u, 240u);
    const float up = as_type<float>((268u - e) << 23);
    const float4 u0 = x0 * up, u1 = x1 * up;
    TsgHalves r;
    r.h0 = half4(u0);
    r.h1 = half4(u1);
    r.g0 = half4(u0 - float4(r.h0));
    r.g1 = half4(u1 - float4(r.h1));
    r.unit = as_type<float>((e - 14u) << 23);
    return r;
}

// Sums of 16 Q8_0 weight rows by F * 8 activation rows over the runs of 32 inputs from `run` on, every TSG_STEP_S-th: sum[f] is
// row 8 f + y, columns x .. x + 3. x(f, i) are four inputs of row 8 f + y from i on; `live` of the 16 weight rows exist.
template <ushort F, typename X>
static inline void tsg_step_q8_sums(thread float4 (&sum)[F], device const uchar* w0, uint row_bytes, uint live, uint run, uint runs,
                                    thread const X& x, ushort lane)
{
    matmul2d<kTsgStepProduct, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, int8_t, float>();
    auto w = op.template get_right_input_cooperative_tensor<half, int8_t, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(w), float>();
    const ushort2 at = tsg_step_lane(lane);
    const ushort in = at.x;
#pragma unroll
    for (ushort f = 0; f < F; ++f) sum[f] = 0.0f;
    for (; run < runs; run += TSG_STEP_S)
    {
        device const uchar* b = w0 + run * 34;
#pragma unroll
        for (ushort j = 0; j < 2; ++j)
        {
            const uint c = TSG_STEP_RAGGED ? min(uint(at.y + 8 * j), live - 1) : uint(at.y + 8 * j);
            device const TsgQ8Block* block = (device const TsgQ8Block*)(b + ulong(c) * row_bytes);
            const char4 lo = block->q[in / 4], hi = block->q[4 + in / 4];
#pragma unroll
            for (ushort i = 0; i < 4; ++i) { w[4 * j + i] = lo[i]; w[8 + 4 * j + i] = hi[i]; }
        }
        float4 scale;
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
        {
            const uint c = TSG_STEP_RAGGED ? min(uint(in + i), live - 1) : uint(in + i);
            scale[i] = ((device const TsgQ8Block*)(b + ulong(c) * row_bytes))->scale;
        }
#pragma unroll
        for (ushort f = 0; f < F; ++f)
        {
            const TsgHalves p = tsg_step_halves(x(f, run * 32 + in), x(f, run * 32 + 16 + in));
#pragma unroll
            for (ushort i = 0; i < 4; ++i) { l[i] = p.h0[i]; l[4 + i] = p.g0[i]; l[8 + i] = p.h1[i]; l[12 + i] = p.g1[i]; }
            op.run(l, w, v);
            sum[f] += (float4(v[0], v[1], v[2], v[3]) + float4(v[4], v[5], v[6], v[7])) * (scale * p.unit);
        }
    }
}

// The sum over the threadgroup's simdgroups, one lane a (row, four columns): rows F * 8, columns 16. parts: S * F * 128 floats.
// Returns the lane's four columns' sum of row `t`, columns `c` on; t is past the rows for a lane without work.
template <ushort F>
static inline void tsg_step_share(thread const float4 (&sum)[F], threadgroup float* parts, ushort sg, ushort lane)
{
    const ushort2 at = tsg_step_lane(lane);
#pragma unroll
    for (ushort f = 0; f < F; ++f) *(threadgroup float4*)(parts + ((sg * F + f) * 8 + at.y) * 16 + at.x) = sum[f];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
template <ushort F>
static inline float4 tsg_step_total(threadgroup const float* parts, uint t, uint c)
{
    float4 s = 0.0f;
    for (ushort q = 0; q < TSG_STEP_S; ++q) s += *(threadgroup const float4*)(parts + ((q * F * 8 + t) * 16 + c));
    return s;
}
