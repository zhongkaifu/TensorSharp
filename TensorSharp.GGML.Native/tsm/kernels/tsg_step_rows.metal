// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Dense products of more rows than tsg_step_tile.metal's (TSG_GRAPH_DENSE_ROWS past 16 rows, of a Q6_K matrix past 8: a prompt's, a wide batch's): a matrix
// [K, N] times rows kept as halves (TSG_GRAPH_HALF_ROWS), which every product of the same rows shares.
//
// A threadgroup computes 32 columns of 32 rows, and its TSG_STEP_S simdgroups share the K inputs, each every S-th run of 32: the
// lanes decode a run's weights into matmul2d's right operand, the matrix units read the rows from memory themselves, and the
// sums stay in the operation's accumulator. (Rows loaded by the lanes, F32 rows, or codes multiplied as integers and scaled
// afterwards took 1.2 to 1.6 times as long on an M5 Pro; so did tiles of 64 rows.) A simdgroup's walk over K takes 1.2 us a run
// however few columns the matrix has, so a narrow one is a matter of sharing K.
//
// An input and a weight are each rounded once to a half: the sums are off by 2e-4 of their terms' root sum of squares, where
// ggml-metal's prompt products, which cut the inputs to ten bits, are off by 4.5e-4.
//
// What a model does to the rows on either side of a product costs a pass over memory each time, and next to nothing in the kernel that
// has them in its registers: a norm before it (tsg_rows_normed), a bias, a residual and a GELU after it (tsg_rows_after).
struct TsgHalvesArgs { uint K, ld, T; };
struct TsgNormedArgs { uint K, ld, T, rms; float eps; };
struct TsgRowsArgs { uint K, N, T, row_bytes, ld_y; };

// The power of two that a row whose largest value is m is divided by before it becomes halves: 0 while m lies in [2^-4, 2^15] or is
// an infinity; outside, the one that brings it to [2^14, 2^15).
static inline int tsg_rows_shift(float m)
{
    return (m >= 0.0625f && m <= 32768.0f) || m == 0.0f || m > 3.4e38f ? 0 : max(ilogb(m) - 14, -100);
}

// Row t of x as halves, and what its products are multiplied by. One threadgroup of 256 a row.
kernel void tsg_rows_halves(constant TsgHalvesArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device half* h [[buffer(2)]],
                            device float* scale [[buffer(3)]], threadgroup float* part [[threadgroup(0)]], uint t [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    device const float* row = x + ulong(t) * a.ld;
    float m = 0.0f;
    for (uint e = uint(tid) * 4; e < a.K; e += 1024)
    {
        const float4 v = fabs(float4(*(device const packed_float4*)(row + e)));
        m = fmax(m, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    m = simd_max(m);
    if (lane == 0) part[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort i = 0; i < 8; ++i) m = fmax(m, part[i]);
    const int shift = tsg_rows_shift(m);
    if (tid == 0) scale[t] = ldexp(1.0f, shift);
    const float down = ldexp(1.0f, -shift);
    for (uint e = uint(tid) * 4; e < a.K; e += 1024) *(device half4*)(h + ulong(t) * a.K + e) = half4(float4(*(device const packed_float4*)(row + e)) * down);
}

// The same of row t normed, about its mean (a layer norm) or about zero, times gamma and plus beta.
constant bool TSG_ROWS_BETA [[function_constant(4)]];
kernel void tsg_rows_normed(constant TsgNormedArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device half* h [[buffer(2)]],
                            device float* scale [[buffer(3)]], device const float* gamma [[buffer(4)]], device const float* beta [[buffer(5)]],
                            threadgroup float* part [[threadgroup(0)]], uint t [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    device const float* row = x + ulong(t) * a.ld;
    const auto four = [](device const float* p) { return float4(*(device const packed_float4*)p); };
    const auto total = [&](float v, ushort at, bool most) {
        v = most ? simd_max(v) : simd_sum(v);
        if (lane == 0) part[at + sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = part[at];
#pragma unroll
        for (ushort i = 1; i < 8; ++i) v = most ? fmax(v, part[at + i]) : v + part[at + i];
        return v;
    };
    float4 sum = 0.0f;
    if (!a.rms) for (uint e = uint(tid) * 4; e < a.K; e += 1024) sum += four(row + e);
    const float mean = a.rms ? 0.0f : total(sum.x + sum.y + sum.z + sum.w, 0, false) / float(a.K);
    float squares = 0.0f;
    for (uint e = uint(tid) * 4; e < a.K; e += 1024) { const float4 v = four(row + e) - mean; squares += dot(v, v); }
    const float factor = 1.0f / sqrt(total(squares, 8, false) / float(a.K) + a.eps);
    const auto value = [&](uint e) { return (four(row + e) - mean) * factor * four(gamma + e) + (TSG_ROWS_BETA ? four(beta + e) : float4(0.0f)); };
    float m = 0.0f;
    for (uint e = uint(tid) * 4; e < a.K; e += 1024) { const float4 v = fabs(value(e)); m = fmax(m, fmax(fmax(v.x, v.y), fmax(v.z, v.w))); }
    const int shift = tsg_rows_shift(total(m, 16, true));
    if (tid == 0) scale[t] = ldexp(1.0f, shift);
    const float down = ldexp(1.0f, -shift);
    for (uint e = uint(tid) * 4; e < a.K; e += 1024) *(device half4*)(h + ulong(t) * a.K + e) = half4(value(e) * down);
}

// Inputs 32 run + in .. + 3 and 32 run + 16 + in .. + 3 of a weight row, as halves.
struct TsgRowsQ8
{
    static inline void read(device const uchar* row, uint run, ushort in, thread half4& lo, thread half4& hi)
    {
        device const TsgQ8Block* b = (device const TsgQ8Block*)(row + run * 34);
        const float d = b->scale;
        lo = half4(float4(char4(b->q[in / 4])) * d);
        hi = half4(float4(char4(b->q[4 + in / 4])) * d);
    }
};
static inline half4 tsg_rows_four(device const float* x) { return half4(float4(*(device const packed_float4*)x)); }
static inline half4 tsg_rows_four(device const half* x) { return half4(*(device const packed_half4*)x); }
static inline half4 tsg_rows_four(device const bfloat* x) { return half4(float4(bfloat4(*(device const packed_bfloat4*)x))); }
template <typename T>
struct TsgRowsFloats
{
    static inline void read(device const uchar* row, uint run, ushort in, thread half4& lo, thread half4& hi)
    {
        device const T* p = (device const T*)row + run * 32 + in;
        lo = tsg_rows_four(p);
        hi = tsg_rows_four(p + 16);
    }
    static inline half4 tail(device const uchar* row, uint run, ushort in) { return tsg_rows_four((device const T*)row + run * 32 + in); }
};
typedef TsgRowsFloats<float> TsgRowsF32;
typedef TsgRowsFloats<half> TsgRowsF16;
typedef TsgRowsFloats<bfloat> TsgRowsBF16;

struct TsgRowsQ6 { };   // in blocks of 256 inputs: tsg_rows_q6_sums

// Sums of 32 rows of halves by `live` <= 32 weight rows over every TSG_STEP_S-th run of 32 inputs from `run` on. Quad q of a lane's sums is
// four columns of one row, from (column, row) = tsg_rows_at(q) on.
typedef float4 TsgRowsSums[8];
constexpr constant auto kTsgRowsProduct = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto kTsgRowsTailProduct = matmul2d_descriptor(32, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant bool TSG_ROWS_TAIL [[function_constant(2)]];   // floats alone: a weight row ends in a run of 16 inputs (a picture tower's 4304)
static inline ushort2 tsg_rows_at(ushort q)
{
    matmul2d<kTsgRowsProduct, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(w), float>();
    const auto e = v.get_multidimensional_index(ushort(4 * q));
    return ushort2(e[0], e[1]);
}
template <typename W>
static inline void tsg_rows_sums(thread TsgRowsSums& sum, device half* rows, uint K, device const uchar* w0, uint row_bytes, uint live, uint run, ushort lane)
{
    matmul2d<kTsgRowsProduct, execution_simdgroup> op;
    const array<int, 2> strides{ 1, int(K) };
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto first = tensor(rows, extents<int, 32, 32>(), strides);
    auto v = op.template get_destination_cooperative_tensor<decltype(first), decltype(w), float>();
#pragma unroll
    for (ushort i = 0; i < 32; ++i) v[i] = 0.0f;
    const ushort2 at = tsg_step_lane(lane);
    for (; run < K / 32; run += TSG_STEP_S)
    {
#pragma unroll
        for (ushort j = 0; j < 4; ++j)
        {
            const uint c = TSG_STEP_RAGGED ? min(uint(at.y + 8 * j), live - 1) : uint(at.y + 8 * j);
            half4 lo, hi;
            W::read(w0 + ulong(c) * row_bytes, run, at.x, lo, hi);
#pragma unroll
            for (ushort i = 0; i < 4; ++i) { w[4 * j + i] = lo[i]; w[16 + 4 * j + i] = hi[i]; }
        }
        auto step = tensor(rows + run * 32, extents<int, 32, 32>(), strides);
        op.run(step, w, v);
    }
    if constexpr (!is_same_v<W, TsgRowsQ8>)
        if (TSG_ROWS_TAIL && run == K / 32)
        {
            matmul2d<kTsgRowsTailProduct, execution_simdgroup> last;
            auto t = last.template get_right_input_cooperative_tensor<half, half, float>();
#pragma unroll
            for (ushort j = 0; j < 4; ++j)
            {
                const half4 x = W::tail(w0 + ulong(TSG_STEP_RAGGED ? min(uint(at.y + 8 * j), live - 1) : uint(at.y + 8 * j)) * row_bytes, run, at.x);
#pragma unroll
                for (ushort i = 0; i < 4; ++i) t[4 * j + i] = x[i];
            }
            auto step = tensor(rows + run * 32, extents<int, 16, 32>(), strides);
            last.run(step, t, v);
        }
#pragma unroll
    for (ushort q = 0; q < 8; ++q) sum[q] = float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
}

// Whether lane (x, y) = tsg_step_lane has the elements of these products, whose left operand lies in memory, where the sums above and below
// take them: element 16 k + 4 j + i of the right operand is input 16 k + x + i of column y + 8 j (i < 4, j < 4; of the tail's, k = 0), and
// element 4 q + i of the result is column tsg_rows_at(q).x + i of row tsg_rows_at(q).y, whichever product adds to it.
kernel void tsg_rows_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    device half* rows = (device half*)wrong;   // asked for its type alone
    matmul2d<kTsgRowsProduct, execution_simdgroup> op;
    matmul2d<kTsgRowsTailProduct, execution_simdgroup> last;
    auto first = tensor(rows, extents<int, 32, 32>(), array<int, 2>{ 1, 32 });
    auto run = tensor(rows, extents<int, 16, 32>(), array<int, 2>{ 1, 32 });
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto t = last.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(first), decltype(w), float>();
    auto u = last.template get_destination_cooperative_tensor<decltype(run), decltype(t), float>();
    const ushort2 at = tsg_step_lane(lane);
    bool ok = width == 32 && w.get_capacity() == 32 && t.get_capacity() == 16 && v.get_capacity() == 32 && u.get_capacity() == 32;
    for (ushort i = 0; ok && i < 32; ++i)
    {
        const auto e = w.get_multidimensional_index(i);
        ok = w.is_valid_element(i) && uint(e[0]) == uint(i / 16 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i % 16 / 4 * 8);
    }
    for (ushort i = 0; ok && i < 16; ++i)
    {
        const auto e = t.get_multidimensional_index(i);
        ok = t.is_valid_element(i) && uint(e[0]) == uint(at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 * 8);
    }
    for (ushort i = 0; ok && i < 32; ++i)
    {
        const auto e = v.get_multidimensional_index(i), f = u.get_multidimensional_index(i);
        const ushort2 quad = tsg_rows_at(i / 4);
        ok = v.is_valid_element(i) && uint(e[0]) == uint(quad.x + i % 4) && uint(e[1]) == uint(quad.y) && u.is_valid_element(i) && f[0] == e[0] && f[1] == e[1];
    }
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// The same by Q6_K rows, over every TSG_STEP_S-th block of 256 inputs from `block` on: {low 4 bits [128], high 2 bits [64], int8 scales [16],
// half d}. In each half of a block the inputs i and 64 + i share a byte of the low bits and i, 32 + i, 64 + i and 96 + i one of the high
// bits, so a lane holds its words over the runs that share them. A code in the low bits of a half is the code times 2^-24, exactly.
// The walk over the runs stays a rolled loop (tsg_prompt_experts.metal). scales: 256 float2s a simdgroup.
struct TsgRowsQ6Words { uint w[8]; };
static inline TsgRowsQ6Words tsg_rows_q6_words(thread device const uchar* (&column)[4], uint at)
{
    TsgRowsQ6Words r;
#pragma unroll
    for (ushort q = 0; q < 8; ++q) r.w[q] = as_type<uint>(ushort2(*(device const packed_ushort2*)(column[q & 3] + at + 16 * (q >> 2))));
    return r;
}
static inline void tsg_rows_q6_sums(thread TsgRowsSums& sum, device half* rows, uint K, device const uchar* w0, uint row_bytes, uint live, uint block,
                                    threadgroup float2* scales, ushort lane)
{
    constexpr uint Bytes = 210;
    matmul2d<kTsgRowsProduct, execution_simdgroup> op;
    const array<int, 2> strides{ 1, int(K) };
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto first = tensor(rows, extents<int, 32, 32>(), strides);
    auto v = op.template get_destination_cooperative_tensor<decltype(first), decltype(w), float>();
#pragma unroll
    for (ushort i = 0; i < 32; ++i) v[i] = 0.0f;
    const ushort2 at = tsg_step_lane(lane);
    device const uchar* column[4];
#pragma unroll
    for (ushort j = 0; j < 4; ++j) column[j] = w0 + ulong(TSG_STEP_RAGGED ? min(uint(at.y + 8 * j), live - 1) : uint(at.y + 8 * j)) * row_bytes + at.x;
    device const uchar* own = w0 + ulong(TSG_STEP_RAGGED ? min(uint(lane), live - 1) : uint(lane)) * row_bytes;
    TsgRowsQ6Words even = { }, odd = { }, high = { };
    for (uint run = block * 8; run < K / 32; ++run)
    {
        const ushort j = run & 7;
        const uint b = (run >> 3) * Bytes;
        if (j == 0)
        {
            simdgroup_barrier(mem_flags::mem_threadgroup);   // the last block's runs have read what this overwrites
            const ushort4 s0 = ushort4(*(device const packed_ushort4*)(own + b + 192)), s1 = ushort4(*(device const packed_ushort4*)(own + b + 200));
            const float d = float(*(device const half*)(own + b + 208)) * 0x1p24f;
#pragma unroll
            for (ushort i = 0; i < 8; ++i) scales[32 * i + lane] = float2(as_type<char2>(i < 4 ? s0[i & 3] : s1[i & 3])) * d;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if ((j & 3) == 0)
        {
            even = tsg_rows_q6_words(column, b + 16 * j);
            odd = tsg_rows_q6_words(column, b + 16 * j + 32);
            high = tsg_rows_q6_words(column, b + 128 + 8 * j);
        }
#pragma unroll
        for (ushort q = 0; q < 8; ++q)
        {
            const float2 k = scales[32 * j + at.y + 8 * (q & 3)];
            const float s = q >> 2 ? k.y : k.x;
            const uint code = (((j & 1 ? odd.w[q] : even.w[q]) >> (2 * (j & 2))) & 0x0F0F0F0Fu) | (((high.w[q] >> (2 * (j & 3))) & 0x03030303u) << 4);
            const half2 c0 = as_type<half2>(code & 0x00FF00FFu), c1 = as_type<half2>((code >> 8) & 0x00FF00FFu);
            const half4 x = half4(fma(float4(c0.x, c1.x, c0.y, c1.y), float4(s), float4(s * (-32.0f * 0x1p-24f))));
#pragma unroll
            for (ushort i = 0; i < 4; ++i) w[ushort(4 * q + i)] = x[i];
        }
        auto part = tensor(rows + run * 32, extents<int, 32, 32>(), strides);
        op.run(part, w, v);
        if (j == 7) run += 8 * (TSG_STEP_S - 1);
    }
#pragma unroll
    for (ushort q = 0; q < 8; ++q) sum[q] = float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
}

// The sum over the threadgroup's simdgroups of quad q, which a simdgroup has where q % TSG_STEP_S is its number. parts: S * 256 float4s.
static inline void tsg_rows_share(thread const TsgRowsSums& sum, threadgroup float4* parts, ushort sg, ushort lane)
{
    if (TSG_STEP_S == 1) return;
#pragma unroll
    for (ushort q = 0; q < 8; ++q) parts[(sg * 8 + q) * 32 + lane] = sum[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
static inline float4 tsg_rows_total(thread const TsgRowsSums& sum, threadgroup const float4* parts, ushort q, ushort lane)
{
    if (TSG_STEP_S == 1) return sum[q];
    float4 s = 0.0f;
    for (ushort p = 0; p < TSG_STEP_S; ++p) s += parts[(p * 8 + q) * 32 + lane];
    return s;
}

// What follows a product in its registers: 1 a bias [N], 2 a residual [N, T], 4 ggml's tanh GELU; 8: the sums are the half rows of the
// next product, whose scales of one are written beside them.
constant ushort TSG_ROWS_THEN [[function_constant(3)]];
static inline float4 tsg_rows_after(float4 v, device const float* bias, device const float* residual)
{
    if (TSG_ROWS_THEN & 1) v += float4(*(device const packed_float4*)bias);
    if (TSG_ROWS_THEN & 2) v += float4(*(device const packed_float4*)residual);
    if (TSG_ROWS_THEN & 4) v /= 1.0f + exp(v * (1.0f + 0.044715f * v * v) * (-2.0f * 0.79788456080286535587989211986876f));   // 1 + tanh u = 2 / (1 + exp(-2 u))
    return v;
}

static inline void tsg_rows_put(device float* to, float4 v) { *(device packed_float4*)to = packed_float4(v); }
static inline void tsg_rows_put(device half* to, float4 v) { *(device packed_half4*)to = packed_half4(half4(clamp(v, -65504.0f, 65504.0f))); }

// y [N, T] = scale[t] * w h[t], and what follows (N then a multiple of four), as floats or as halves. Grid (rows / 32, columns / 32): a matrix's columns are read by every group of rows
// at about the same time, from memory once. h holds whole groups of 32 rows; those past T are multiplied and not stored.
template <typename W, typename Y>
kernel void tsg_rows_dense(constant TsgRowsArgs& a [[buffer(0)]], device half* h [[buffer(1)]], device const uchar* w [[buffer(2)]],
                           device Y* y [[buffer(3)]], device const float* scale [[buffer(4)]], device const float* bias [[buffer(5)]],
                           device const float* residual [[buffer(6)]], device float* ones [[buffer(7)]], threadgroup float4* parts [[threadgroup(0)]],
                           threadgroup float2* scales [[threadgroup(1)]], uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg.x * 32, c0 = tg.y * 32, live = min(a.N - c0, 32u);
    if ((TSG_ROWS_THEN & 8) && c0 == 0 && sg == 0 && r0 + lane < a.T) ones[r0 + lane] = 1.0f;
    device half* rows = h + ulong(r0) * a.K;
    device const uchar* w0 = w + ulong(c0) * a.row_bytes;
    TsgRowsSums sum;
    if constexpr (is_same_v<W, TsgRowsQ6>) tsg_rows_q6_sums(sum, rows, a.K, w0, a.row_bytes, live, sg, scales + sg * 256, lane);
    else tsg_rows_sums<W>(sum, rows, a.K, w0, a.row_bytes, live, sg, lane);
    tsg_rows_share(sum, parts, sg, lane);
#pragma unroll
    for (ushort q = 0; q < 8; ++q)
    {
        const ushort2 at = tsg_rows_at(q);
        const uint t = r0 + at.y;
        if (q % TSG_STEP_S != sg || t >= a.T || at.x >= live) continue;
        const float4 v = tsg_rows_after(tsg_rows_total(sum, parts, q, lane) * scale[t], bias + c0 + at.x, residual + ulong(t) * a.N + c0 + at.x);
        device Y* to = y + ulong(t) * a.ld_y + c0 + at.x;
        if (!TSG_STEP_RAGGED || live - at.x >= 4) tsg_rows_put(to, v);
        else for (uint i = 0; i < live - at.x; ++i) to[i] = Y(clamp(v[i], -float(numeric_limits<Y>::max()), float(numeric_limits<Y>::max())));
    }
}
#define TSG_ROWS_DENSE(name, W) \
    template [[host_name("tsg_rows_dense_" name)]] kernel decltype(tsg_rows_dense<W, float>) tsg_rows_dense<W, float>; \
    template [[host_name("tsg_rows_dense_" name "_halves")]] kernel decltype(tsg_rows_dense<W, half>) tsg_rows_dense<W, half>;
TSG_ROWS_DENSE("q8", TsgRowsQ8)
TSG_ROWS_DENSE("f32", TsgRowsF32)
TSG_ROWS_DENSE("f16", TsgRowsF16)
TSG_ROWS_DENSE("bf16", TsgRowsBF16)
TSG_ROWS_DENSE("q6", TsgRowsQ6)

// The gate and up products of an expert layer's shared expert, two Q8_0 matrices [K, N] (N a multiple of 32), and silu(gate) * up as the half
// rows of its down product, with their scales in unit (tsg_metal_prompt_experts.h: they run beside the routed experts' passes, and
// unit starts as ones and peak as zeros). TSG_STEP_S simdgroups have the gate's sums of the threadgroup's 32 rows and columns and as many
// the up's. Where a row's values pass 2^15, or the row was scaled up, its largest is left in peak and a grid for a second pass (`again`),
// which rounds the row's values divided by a power of two, as tsg_prompt_experts.metal does with a route's.
struct TsgRowsGatedArgs { uint K, N, T, row_bytes, again; };
kernel void tsg_rows_gated_q8(constant TsgRowsGatedArgs& a [[buffer(0)]], device half* h [[buffer(1)]], device const float* scale [[buffer(2)]],
                              device const uchar* gate [[buffer(3)]], device const uchar* up [[buffer(4)]], device half* inner [[buffer(5)]],
                              device float* unit [[buffer(6)]], device atomic_uint* peak [[buffer(7)]], device atomic_uint* grid [[buffer(8)]],
                              threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg.x * 32, c0 = tg.y * 32, own = r0 + lane;
    if (a.again != 0)
    {
        const uint largest = own < a.T ? atomic_load_explicit(&peak[own], memory_order_relaxed) : 0u;
        if (!simd_any(largest != 0)) return;
        if (c0 == 0 && sg == 0 && largest != 0) unit[own] = ldexp(1.0f, tsg_rows_shift(as_type<float>(largest)));
    }
    TsgRowsSums sum;
    tsg_rows_sums<TsgRowsQ8>(sum, h + ulong(r0) * a.K, a.K, (sg < TSG_STEP_S ? gate : up) + ulong(c0) * a.row_bytes, a.row_bytes, 32, sg % TSG_STEP_S, lane);
#pragma unroll
    for (ushort q = 0; q < 8; ++q) parts[(sg * 8 + q) * 32 + lane] = sum[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort q = 0; q < 8; ++q)
    {
        const ushort2 at = tsg_rows_at(q);
        const uint t = r0 + at.y;
        if (q % (2 * TSG_STEP_S) != sg || t >= a.T) continue;
        float4 g = 0.0f, u = 0.0f;
        for (ushort p = 0; p < TSG_STEP_S; ++p) { g += parts[(p * 8 + q) * 32 + lane]; u += parts[((TSG_STEP_S + p) * 8 + q) * 32 + lane]; }
        const float k = scale[t];
        g *= k;
        const float4 v = g / (1.0f + exp(-g)) * (u * k);
        device packed_half4* to = (device packed_half4*)(inner + ulong(t) * a.N + c0 + at.x);
        if (a.again != 0)
        {
            const uint largest = atomic_load_explicit(&peak[t], memory_order_relaxed);
            if (largest != 0) *to = packed_half4(half4(v * ldexp(1.0f, -tsg_rows_shift(as_type<float>(largest)))));
            continue;
        }
        *to = packed_half4(half4(v));
        const float2 m = fmax(fabs(v.xy), fabs(v.zw));
        const float largest = fmax(m.x, m.y);
        if (largest > 32768.0f || k < 1.0f)
        {
            atomic_fetch_max_explicit(&peak[t], as_type<uint>(largest), memory_order_relaxed);
            atomic_store_explicit(&grid[1], a.N / 32, memory_order_relaxed);
        }
    }
}

// The same by a matrix of floats that the matrix units read where it lies, as they do the rows: 64 columns of 64 rows over two
// simdgroups, at 95 % of what the units can do with halves and bfloats. Of an F32 weight they take the first 11 significant bits, which
// is all of one that was a half or a bfloat in its file; the others are off by 4.5e-4 so, as in ggml-metal's products. The operation
// walks K itself, so a product of a few such tiles is faster above.
template <typename W>
constexpr constant auto kTsgRowsDirect = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, is_same_v<W, float>, matmul2d_descriptor::mode::multiply);
template <typename W, typename Y>
kernel void tsg_rows_direct(constant TsgRowsArgs& a [[buffer(0)]], device half* h [[buffer(1)]], device uchar* w [[buffer(2)]],
                            device Y* y [[buffer(3)]], device const float* scale [[buffer(4)]], device const float* bias [[buffer(5)]],
                            device const float* residual [[buffer(6)]], device float* ones [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg.x * 64, c0 = tg.y * 64, own = r0 + sg * 32 + lane;
    if ((TSG_ROWS_THEN & 8) && c0 == 0 && own < a.T) ones[own] = 1.0f;
    auto rows = tensor(h + ulong(r0) * a.K, dextents<int, 2>(a.K, min(a.T - r0, 64u)), array<int, 2>{ 1, int(a.K) });
    auto columns = tensor((device W*)(w + ulong(c0) * a.row_bytes), dextents<int, 2>(a.K, min(a.N - c0, 64u)), array<int, 2>{ 1, int(a.row_bytes / sizeof(W)) });
    matmul2d<kTsgRowsDirect<W>, execution_simdgroups<2>> op;
    auto sum = op.template get_destination_cooperative_tensor<decltype(rows), decltype(columns), float>();
    op.run(rows, columns, sum);
#pragma unroll
    for (ushort q = 0; q < 16; ++q)
    {
        const auto e = sum.get_multidimensional_index(ushort(4 * q));
        const uint c = c0 + uint(e[0]), t = r0 + uint(e[1]);
        if (c >= a.N || t >= a.T) continue;
        const float4 v = float4(sum[4 * q], sum[4 * q + 1], sum[4 * q + 2], sum[4 * q + 3]) * scale[t];
        tsg_rows_put(y + ulong(t) * a.ld_y + c, tsg_rows_after(v, bias + c, residual + ulong(t) * a.N + c));
    }
}
#define TSG_ROWS_DIRECT(name, W) \
    template [[host_name("tsg_rows_direct_" name)]] kernel decltype(tsg_rows_direct<W, float>) tsg_rows_direct<W, float>; \
    template [[host_name("tsg_rows_direct_" name "_halves")]] kernel decltype(tsg_rows_direct<W, half>) tsg_rows_direct<W, half>;
TSG_ROWS_DIRECT("f16", half)
TSG_ROWS_DIRECT("bf16", bfloat)
TSG_ROWS_DIRECT("f32", float)
// Whether a lane has its 64 sums in quads of four columns of one row.
template <typename W>
static inline bool tsg_rows_direct_quads(device half* h, device W* w)
{
    auto rows = tensor(h, dextents<int, 2>(16, 64), array<int, 2>{ 1, 16 });
    auto columns = tensor(w, dextents<int, 2>(16, 64), array<int, 2>{ 1, 16 });
    matmul2d<kTsgRowsDirect<W>, execution_simdgroups<2>> op;
    auto sum = op.template get_destination_cooperative_tensor<decltype(rows), decltype(columns), float>();
    bool ok = sum.get_capacity() == 64;
    for (ushort i = 0; ok && i < 64; ++i)
    {
        const auto e = sum.get_multidimensional_index(i), first = sum.get_multidimensional_index(ushort(i & ~3));
        ok = sum.is_valid_element(i) && e[0] == first[0] + (i & 3) && e[1] == first[1] && first[0] % 4 == 0;
    }
    return ok;
}
kernel void tsg_rows_direct_layout(device atomic_uint* wrong [[buffer(0)]])
{
    device half* rows = (device half*)wrong;
    if (!tsg_rows_direct_quads(rows, rows) || !tsg_rows_direct_quads(rows, (device bfloat*)wrong) || !tsg_rows_direct_quads(rows, (device float*)wrong))
        atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

// Hyper-connections of more than 16 rows (TSG_GRAPH_STEP_HC_READ; tsg_step_hc.metal has the formula and the few rows' kernels):
// the normed streams once as halves, which the down product and the mix both read, and silu(down x / hc) as halves for the up
// product. Neither needs a row's power of two: a normed value is at most sqrt(n) times its gamma, and what a small one loses
// below a half's range is lost against a gate's 1.

// One stream of a row a threadgroup of 256. `Squares`: summed here, else what the write before left.
template <bool Squares>
kernel void tsg_rows_hc_normed(constant TsgHcArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device const float* gamma [[buffer(2)]],
                               device const float* squares [[buffer(3)]], device half* x [[buffer(4)]], threadgroup float* parts [[threadgroup(0)]],
                               uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint stream = tg.y * a.hc + tg.x;
    device const float* row = s + ulong(stream) * a.n;
    float sum = 0.0f;
    if (Squares)
    {
        for (uint i = uint(tid) * 4; i < a.n; i += 1024)
        {
            const float4 v = float4(*(device const packed_float4*)(row + i));
            sum += dot(v, v);
        }
        sum = simd_sum(sum);
        if (lane == 0) parts[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = 0.0f;
#pragma unroll
        for (ushort q = 0; q < 8; ++q) sum += parts[q];
    }
    else sum = squares[stream];
    const float factor = 1.0f / sqrt(sum / float(a.n) + a.eps);
    for (uint i = uint(tid) * 4; i < a.n; i += 1024)
        *(device half4*)(x + ulong(stream) * a.n + i) = half4(float4(*(device const packed_float4*)(row + i)) * factor * float4(*(device const packed_float4*)(gamma + tg.x * a.n + i)));
}
// A write whose streams a read of more than 16 rows takes next: the new streams (tsg_step_hc_write), and from the same pass what
// tsg_rows_hc_normed makes of them for that read, bit for bit. One stream of a row a threadgroup of 256, `Q` quads of it a thread.
template <ushort Q>
kernel void tsg_rows_hc_write_normed(constant TsgHcArgs& a [[buffer(0)]], device const float* s [[buffer(1)]], device const float* b [[buffer(2)]],
                                     device const float* weights [[buffer(3)]], device float* out [[buffer(4)]], device const float* gamma [[buffer(5)]],
                                     device half* x [[buffer(6)]], threadgroup float* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint stream = tg.y * a.hc + tg.x;
    const float w = 2.0f / (1.0f + exp(-weights[stream] * (1.0f / float(a.hc))));
    float4 v[Q];
    float sum = 0.0f;
#pragma unroll
    for (ushort q = 0; q < Q; ++q)
    {
        const uint i = uint(tid) * 4 + 1024 * q;
        if (i >= a.n) continue;
        v[q] = float4(*(device const packed_float4*)(s + ulong(stream) * a.n + i));
        v[q] += float4(*(device const packed_float4*)(b + ulong(tg.y) * a.n + i)) * w;
        *(device packed_float4*)(out + ulong(stream) * a.n + i) = packed_float4(v[q]);
        sum += dot(v[q], v[q]);
    }
    sum = simd_sum(sum);
    if (lane == 0) parts[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
#pragma unroll
    for (ushort q = 0; q < 8; ++q) sum += parts[q];
    const float factor = 1.0f / sqrt(sum / float(a.n) + a.eps);
#pragma unroll
    for (ushort q = 0; q < Q; ++q)
    {
        const uint i = uint(tid) * 4 + 1024 * q;
        if (i < a.n) *(device half4*)(x + ulong(stream) * a.n + i) = half4(v[q] * factor * float4(*(device const packed_float4*)(gamma + tg.x * a.n + i)));
    }
}
template [[host_name("tsg_rows_hc_write_normed_2")]] kernel decltype(tsg_rows_hc_write_normed<2>) tsg_rows_hc_write_normed<2>;
template [[host_name("tsg_rows_hc_write_normed_4")]] kernel decltype(tsg_rows_hc_write_normed<4>) tsg_rows_hc_write_normed<4>;
template [[host_name("tsg_rows_hc_write_normed_8")]] kernel decltype(tsg_rows_hc_write_normed<8>) tsg_rows_hc_write_normed<8>;
template [[host_name("tsg_rows_hc_normed")]] kernel decltype(tsg_rows_hc_normed<false>) tsg_rows_hc_normed<false>;
template [[host_name("tsg_rows_hc_normed_squares")]] kernel decltype(tsg_rows_hc_normed<true>) tsg_rows_hc_normed<true>;

// silu(w x / hc) [N, T] as halves, or (`Weights`: the write's) w x [N, T] itself: a matrix [n hc, N] of the read times the normed streams.
template <typename W, bool Weights>
kernel void tsg_rows_hc_down(constant TsgHcArgs& a [[buffer(0)]], constant uint2& matrix [[buffer(1)]], device half* x [[buffer(2)]],
                             device const uchar* w [[buffer(3)]], device half* low [[buffer(4)]], device float* weights [[buffer(5)]],
                             threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint width = a.n * a.hc, N = matrix.x, row_bytes = matrix.y, r0 = tg.x * 32, c0 = tg.y * 32, live = min(N - c0, 32u);
    TsgRowsSums sum;
    tsg_rows_sums<W>(sum, x + ulong(r0) * width, width, w + ulong(c0) * row_bytes, row_bytes, live, sg, lane);
    tsg_rows_share(sum, parts, sg, lane);
#pragma unroll
    for (ushort q = 0; q < 8; ++q)
    {
        const ushort2 at = tsg_rows_at(q);
        const uint t = r0 + at.y;
        if (q % TSG_STEP_S != sg || t >= a.T || at.x >= live) continue;
        const float4 v = tsg_rows_total(sum, parts, q, lane), u = v * (1.0f / float(a.hc));
        if (Weights) *(device packed_float4*)(weights + ulong(t) * N + c0 + at.x) = packed_float4(v);
        else *(device half4*)(low + ulong(t) * N + c0 + at.x) = half4(u / (1.0f + exp(-u)));
    }
}

// The streams' gated mean, 32 of its columns and 32 rows a threadgroup: hc times TSG_STEP_S simdgroups, a stream's gates from TSG_STEP_S of
// them. parts: hc * TSG_STEP_S * 256 float4s. a.out & 1: as floats; & 2: as the half rows of its dense products (tsg_rows_halves), here all
// over one power of two a.unit, which has the most that a mean of normed streams can be, sqrt(n) times the largest gamma, in a half's range.
template <typename W>
kernel void tsg_rows_hc_mix(constant TsgHcArgs& a [[buffer(0)]], constant uint2& matrix [[buffer(1)]], device const half* x [[buffer(2)]],
                            device const uchar* up [[buffer(3)]], device half* low [[buffer(4)]], device float* mixed [[buffer(5)]], device half* rows [[buffer(6)]],
                            device float* scale [[buffer(7)]], threadgroup float4* parts [[threadgroup(0)]],
                            uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint r0 = tg.x * 32, c0 = tg.y * 32, stream = sg / TSG_STEP_S, row_bytes = matrix.y;
    TsgRowsSums sum;
    tsg_rows_sums<W>(sum, low + ulong(r0) * a.rank, a.rank, up + ulong(stream * a.n + c0) * row_bytes, row_bytes, 32, sg % TSG_STEP_S, lane);
#pragma unroll
    for (ushort q = 0; q < 8; ++q) parts[(sg * 8 + q) * 32 + lane] = sum[q];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort q = sg; q < 8; q += TSG_STEP_S * a.hc)
    {
        const ushort2 at = tsg_rows_at(q);
        const uint t = r0 + at.y;
        if (t >= a.T)
        {
            if (a.out & 2) *(device half4*)(rows + ulong(t) * a.n + c0 + at.x) = 0.0h;
            continue;
        }
        float4 m = 0.0f;
        for (uint h = 0; h < a.hc; ++h)
        {
            float4 g = 0.0f;
            for (ushort p = 0; p < TSG_STEP_S; ++p) g += parts[((h * TSG_STEP_S + p) * 8 + q) * 32 + lane];
            m += float4(*(device const half4*)(x + ulong(t * a.hc + h) * a.n + c0 + at.x)) / (1.0f + exp(-g));
        }
        m *= 1.0f / float(a.hc);
        if (a.out & 1) *(device packed_float4*)(mixed + ulong(t) * a.n + c0 + at.x) = packed_float4(m);
        if (a.out & 2) *(device half4*)(rows + ulong(t) * a.n + c0 + at.x) = half4(m * (1.0f / a.unit));
    }
    if (tg.y == 0 && sg == 0 && r0 + lane < a.T && (a.out & 2)) scale[r0 + lane] = a.unit;
}

#define TSG_ROWS_HC(name, W) \
    template [[host_name("tsg_rows_hc_down_" name)]] kernel decltype(tsg_rows_hc_down<W, false>) tsg_rows_hc_down<W, false>; \
    template [[host_name("tsg_rows_hc_inject_" name)]] kernel decltype(tsg_rows_hc_down<W, true>) tsg_rows_hc_down<W, true>; \
    template [[host_name("tsg_rows_hc_mix_" name)]] kernel decltype(tsg_rows_hc_mix<W>) tsg_rows_hc_mix<W>;
TSG_ROWS_HC("q8", TsgRowsQ8)
TSG_ROWS_HC("f32", TsgRowsF32)
TSG_ROWS_HC("f16", TsgRowsF16)
TSG_ROWS_HC("bf16", TsgRowsBF16)
