// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A gated delta-net layer's mixer over a prompt's rows, in blocks of 16 rows whose products run on the neural accelerators
// (TSG_GRAPH_GDN_BLOCKS and TSG_GRAPH_GDN_OUTPUTS; tsg_metal_step.mm). Of a value head, S is the state (a row for each of the 128 values, a column
// for each entry of a key), g a row's decay and b its beta:
//   d_t = b_t (v_t - g_t S_t-1 k_t),   S_t = g_t S_t-1 + d_t k_t^T,   o_t = S_t q_t
// Over a block, against the state S before it and with P_t = g_0 .. g_t, the residuals r_t = v_t - P_t S k_t give both the updates and what
// they add to the outputs, by coefficients that are the same for all 128 values:
//   d = C r,   o_t = P_t S q_t + (Y r)_t,   S_15 = P_15 S + sum_t R_t d_t k_t^T   (R_t = g_t+1 .. g_15, which C holds)
// so a block is three products, S [K Q]^T, r [C Y]^T and (R d) K, in place of 16 steps that each read and write the state.
// (Splash 1.9.1, Apache-2.0, runs its prompts' recurrence in such blocks too, and in such halves.)
//
// The accelerators multiply halves and add in F32. The state, the residuals and the coefficients each enter as two halves, a value rounded
// to eleven bits and what that left: a head may fall silent after loud values, and its output is normed, so that an error that is small
// beside the loud ones would not be beside what is left. Keys, queries and values are rounded once, for all of their products alike: that
// is another input to the same recurrence, closer to the projections' exact ones than the projections' own error.
//
// Passes: tsg_gdn_blocks_inputs, _solve and _scan over some hundred rows at a time, _history for the convolution's window, and _outputs.

constexpr constant uint TSG_GB_ROWS = 16;    // rows a block
constexpr constant uint TSG_GB_D = 128;      // a head's keys and values
constexpr constant float TSG_GB_UNIT = 16384.0f;   // the coefficients' scale: none is larger than one, as |k|, |q| <= 1 and b <= 1

// T: the prompt's rows. from: the first row of this pass, whose blocks are `last` + 1. silu: the outputs' gate is silu(z), else sigmoid(z).
struct TsgGdnBlocksArgs { uint T, key_heads, value_heads, channels; float eps; uint last, from, silu; };

// A value head's block solved. decay: P_t. parts: the coefficients of residual s in update t (row t) and in output t (row 16 + t),
// times TSG_GB_UNIT, as two halves.
struct TsgGdnSolution { float4 decay[4]; half parts[2][32][16]; };

// ln(1 + exp(x)), precise where exp(x) vanishes beside one too.
static inline float tsg_gb_softplus(float x)
{
    const float e = exp(-fabs(x)), s = e / (2.0f + e), q = s * s;
    const float series = 1.0f + q * (1.0f / 3 + q * (1.0f / 5 + q * (1.0f / 7 + q * (1.0f / 9 + q * (1.0f / 11 + q * (1.0f / 13 + q * (1.0f / 15)))))));
    return max(x, 0.0f) + 2.0f * s * series;
}

// The convolution and its SiLU over the 16 rows of a block, a channel a lane; q's and k's norms; the gates. Rows past the prompt's last are
// zeros. Grid (key heads + value heads / 2, blocks), 256 threads: q (simdgroups 0-3) and k (4-7) of a key head, or two value heads.
//   keys   [block][key head][16 keys, 16 queries][128]      values [block][value head][128][16 rows]
//   gates  [block][value head][16 rows] of (g, b)           tail   the window's next inputs, stored by _history once all have read it
template <typename X>
kernel void tsg_gdn_blocks_inputs(constant TsgGdnBlocksArgs& a [[buffer(0)]], device const X* qkv [[buffer(1)]], device const float* window [[buffer(2)]],
                                  device const float4* taps [[buffer(3)]], device const float* alpha [[buffer(4)]], device const float* beta [[buffer(5)]],
                                  device const float* dt [[buffer(6)]], device const float* rate [[buffer(7)]], device half* keys [[buffer(8)]],
                                  device half4* values [[buffer(9)]], device float2* gates [[buffer(10)]], device float* tail [[buffer(11)]],
                                  uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 part[8][4];
    const bool key = tg.x < a.key_heads;
    const uint first = a.from + tg.y * TSG_GB_ROWS, live = min(a.T - first, TSG_GB_ROWS), i = tid & 127, half_of = tid >> 7;
    const uint head = key ? tg.x : 2 * (tg.x - a.key_heads) + half_of;
    const uint channel = (key ? half_of * a.key_heads + head : 2 * a.key_heads + head) * TSG_GB_D + i;
    float x[TSG_GB_ROWS + 3];
#pragma unroll
    for (uint n = 0; n < 3; ++n) x[n] = first == 0 ? window[channel * 3 + n] : float(qkv[ulong(first + n - 3) * a.channels + channel]);
#pragma unroll
    for (uint n = 0; n < TSG_GB_ROWS; ++n) x[3 + n] = n < live ? float(qkv[ulong(first + n) * a.channels + channel]) : 0.0f;
    if (a.T - first <= TSG_GB_ROWS)
#pragma unroll
        for (uint n = 0; n < 3; ++n) tail[channel * 3 + n] = x[live + n];
    const float4 c = taps[channel];
    float4 y[4];
#pragma unroll
    for (uint q = 0; q < 4; ++q)
    {
        float4 s = c.x * float4(x[4 * q], x[4 * q + 1], x[4 * q + 2], x[4 * q + 3]);
        s = fma(c.y, float4(x[4 * q + 1], x[4 * q + 2], x[4 * q + 3], x[4 * q + 4]), s);
        s = fma(c.z, float4(x[4 * q + 2], x[4 * q + 3], x[4 * q + 4], x[4 * q + 5]), s);
        s = fma(c.w, float4(x[4 * q + 3], x[4 * q + 4], x[4 * q + 5], x[4 * q + 6]), s);
        y[q] = select(float4(0.0f), s / (1.0f + exp(-s)), uint4(4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 3) < live);
    }
    if (key)
    {
#pragma unroll
        for (uint q = 0; q < 4; ++q)
        {
            const float4 s = simd_sum(y[q] * y[q]);
            if ((tid & 31) == 0) part[sg][q] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint of = 4 * half_of;
        device half* to = keys + ((ulong(tg.y) * a.key_heads + head) * 32 + (half_of == 0 ? TSG_GB_ROWS : 0)) * TSG_GB_D + i;
#pragma unroll
        for (uint q = 0; q < 4; ++q)
        {
            const float4 total = (part[of][q] + part[of + 1][q]) + (part[of + 2][q] + part[of + 3][q]);
            const half4 unit = half4(y[q] / max(sqrt(total), a.eps));   // (ggml_l2_norm's)
#pragma unroll
            for (uint n = 0; n < 4; ++n) to[(4 * q + n) * TSG_GB_D] = unit[n];
        }
        return;
    }
    const ulong at = ulong(tg.y) * a.value_heads + head;
#pragma unroll
    for (uint q = 0; q < 4; ++q) values[(at * TSG_GB_D + i) * 4 + q] = half4(clamp(y[q], -65504.0f, 65504.0f));
    if (i < TSG_GB_ROWS)
    {
        const ulong row = ulong(first + i) * a.value_heads + head;
        gates[at * TSG_GB_ROWS + i] = i < live ? float2(exp(tsg_gb_softplus(alpha[row] + dt[head]) * rate[head]), 1.0f / (1.0f + exp(-beta[row]))) : float2(1.0f, 0.0f);
    }
}
template [[host_name("tsg_gdn_blocks_inputs_f32")]] kernel decltype(tsg_gdn_blocks_inputs<float>) tsg_gdn_blocks_inputs<float>;
template [[host_name("tsg_gdn_blocks_inputs_f16")]] kernel decltype(tsg_gdn_blocks_inputs<half>) tsg_gdn_blocks_inputs<half>;

// The window's next inputs. Grid (channels * 3), 256 threads.
kernel void tsg_gdn_blocks_history(device const float* tail [[buffer(0)]], device float* window [[buffer(1)]], uint i [[thread_position_in_grid]]) { window[i] = tail[i]; }

constexpr constant auto kTsgGbOuter = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto kTsgGbUpdate = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// The coefficients of every block: a threadgroup multiplies a key head's 16 keys and queries by the keys, then lane s of 16 follows the
// recurrence for a residual of one at row s, a value head of the key head for each 16 lanes. Grid (key heads, blocks), a simdgroup for
// each two value heads of a key head.
kernel void tsg_gdn_blocks_solve(constant TsgGdnBlocksArgs& a [[buffer(0)]], device half* keys [[buffer(1)]], device const float2* gates [[buffer(2)]],
                                 device TsgGdnSolution* solutions [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    threadgroup float dots[32][TSG_GB_ROWS];   // [t][s]: k_s . k_t, then k_s . q_t
    if (sg == 0)
    {
        device half* rows = keys + (ulong(tg.y) * a.key_heads + tg.x) * 32 * TSG_GB_D;
        const array<int, 2> strides{ 1, int(TSG_GB_D) };
        matmul2d<kTsgGbOuter, execution_simdgroup> op;
        auto first = tensor(rows, extents<int, 16, 16>(), strides);
        auto all = tensor(rows, extents<int, 16, 32>(), strides);
        auto v = op.template get_destination_cooperative_tensor<decltype(first), decltype(all), float>();
#pragma unroll
        for (ushort e = 0; e < 16; ++e) v[e] = 0.0f;
#pragma unroll
        for (uint h = 0; h < TSG_GB_D / 16; ++h)
        {
            auto l = tensor(rows + 16 * h, extents<int, 16, 16>(), strides);
            auto r = tensor(rows + 16 * h, extents<int, 16, 32>(), strides);
            op.run(l, r, v);
        }
        const ushort2 at = tsg_step_lane(lane);
#pragma unroll
        for (ushort e = 0; e < 16; ++e) dots[(e >> 3) * 16 + at.x + (e & 3)][at.y + ((e >> 2) & 1) * 8] = v[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint head = tg.x + (2 * sg + (lane >> 4)) * a.key_heads, s = lane & 15;
    if (head >= a.value_heads) return;
    const ulong at = ulong(tg.y) * a.value_heads + head;
    device const float2* gate = gates + at * TSG_GB_ROWS;
    device TsgGdnSolution& to = solutions[at];
    float update[TSG_GB_ROWS], output[TSG_GB_ROWS], reached = 1.0f;
#pragma unroll
    for (uint t = 0; t < TSG_GB_ROWS; ++t)
    {
        const float2 g = gate[t];
        reached *= g.x;
        if (s == t) ((device float*) to.decay)[t] = reached;
        float held = 0.0f, read = 0.0f;
#pragma unroll
        for (uint j = 0; j < t; ++j)
        {
            update[j] *= g.x;
            held = fma(dots[t][j], update[j], held);
            read = fma(dots[16 + t][j], update[j], read);
        }
        update[t] = g.y * ((s == t ? 1.0f : 0.0f) - held);
        output[t] = fma(dots[16 + t][t], update[t], read);
    }
#pragma unroll
    for (uint t = 0; t < 2 * TSG_GB_ROWS; ++t)
    {
        const float v = (t < TSG_GB_ROWS ? update[t] : output[t - TSG_GB_ROWS]) * TSG_GB_UNIT;
        const half high = half(v);
        to.parts[0][t][s] = high;
        to.parts[1][t][s] = half(v - float(high));
    }
}

// The power of two that brings magnitudes of at most `most` to [2^14, 2^15), and its inverse.
static inline float tsg_gb_scale(float most, thread float& inverse)
{
    const uint exponent = clamp(as_type<uint>(most) >> 23, 15u, 254u);
    inverse = as_type<float>((exponent - 14) << 23);
    return as_type<float>(min(268u - exponent, 254u) << 23);
}

// The state over the blocks, 16 of a head's 128 values a simdgroup, which works alone. Its state lives in the sums of the update's products,
// four tensors of 32 columns, times a power of two that keeps it within a half's range: a block adds at most the sum of a value's
// residuals to an entry, as the coefficients' keys stay within one. The elements that a lane holds of one product's sums are those it
// needs of the next one's left operand (tsg_step_layout), so nothing moves between lanes. Grid (value heads * 8), 32 threads.
kernel void tsg_gdn_blocks_scan(constant TsgGdnBlocksArgs& a [[buffer(0)]], device half* keys [[buffer(1)]], device const half4* values [[buffer(2)]],
                                device TsgGdnSolution* solutions [[buffer(3)]], device float* state [[buffer(4)]], device half4* outputs [[buffer(5)]],
                                uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
#pragma clang fp reassociate(off)
    const ushort2 at = tsg_step_lane(lane);
    const uint head = tg / 8, row0 = tg % 8 * 16 + at.y;
    matmul2d<kTsgGbOuter, execution_simdgroup> outer;
    matmul2d<kTsgGbUpdate, execution_simdgroup> add;
    const array<int, 2> by_row{ 1, int(TSG_GB_D) }, by_solution{ 1, int(TSG_GB_ROWS) };
    typedef decltype(tensor(keys, extents<int, 16, 32>(), by_row)) Both;
    typedef decltype(tensor(keys, extents<int, 32, 16>(), by_row)) Columns;
    auto high = outer.template get_left_input_cooperative_tensor<half, half, float>();
    auto low = outer.template get_left_input_cooperative_tensor<half, half, float>();
    auto add_high = add.template get_left_input_cooperative_tensor<half, half, float>();
    auto add_low = add.template get_left_input_cooperative_tensor<half, half, float>();
#define TSG_GB_SUMS add.template get_destination_cooperative_tensor<decltype(add_high), Columns, float>()
    auto s0 = TSG_GB_SUMS, s1 = TSG_GB_SUMS, s2 = TSG_GB_SUMS, s3 = TSG_GB_SUMS;
#undef TSG_GB_SUMS
#define TSG_GB_EACH(F) F(0, s0) F(1, s1) F(2, s2) F(3, s3)
    // Elements 8 c + 4 r + e of tensor G: columns 32 G + 16 c + at.x + e of rows row0 + 8 r.
#define TSG_GB_CELL(G, e) (device float4*) (state + (ulong(head * TSG_GB_D + row0 + (((e) >> 2) & 1) * 8)) * TSG_GB_D + 32 * (G) + ((e) >> 3) * 16 + at.x)
    float bound = 0.0f, inverse;
#define TSG_GB_LOAD(G, S) \
    _Pragma("unroll") for (ushort e = 0; e < 16; e += 4) \
    { \
        const float4 v = *TSG_GB_CELL(G, e), m = fabs(v); \
        bound = max(bound, max(max(m.x, m.y), max(m.z, m.w))); \
        S[e] = v.x; S[e + 1] = v.y; S[e + 2] = v.z; S[e + 3] = v.w; \
    }
    TSG_GB_EACH(TSG_GB_LOAD)
    bound = simd_max(bound);
    const float into = tsg_gb_scale(bound, inverse);
#define TSG_GB_INTO(G, S) _Pragma("unroll") for (ushort e = 0; e < 16; ++e) S[e] *= into;
    TSG_GB_EACH(TSG_GB_INTO)
    const uint blocks = a.last + 1;
    device half* block_keys = keys + ulong(head % a.key_heads) * 32 * TSG_GB_D;
    device const half4* block_values = values + ulong(head * TSG_GB_D + row0) * 4 + at.x / 4;
    device half4* block_outputs = outputs + ulong(head * TSG_GB_D + row0) * 4 + at.x / 4;
    device TsgGdnSolution* solution = solutions + head;
    for (uint b = 0; b < blocks; ++b)
    {
        // S k_t and S q_t.
        auto reads = outer.template get_destination_cooperative_tensor<decltype(high), Both, float>();
#pragma unroll
        for (ushort e = 0; e < 16; ++e) reads[e] = 0.0f;
#define TSG_GB_READ(G, S) \
        _Pragma("unroll") for (ushort c = 0; c < 2; ++c) \
        { \
            _Pragma("unroll") for (ushort e = 0; e < 8; ++e) \
            { \
                const float v = S[8 * c + e]; \
                const half h = half(v); \
                high[e] = h; \
                low[e] = half(v - float(h)); \
            } \
            auto both = tensor(block_keys + 32 * G + 16 * c, extents<int, 16, 32>(), by_row); \
            outer.run(low, both, reads); \
            outer.run(high, both, reads); \
        }
        TSG_GB_EACH(TSG_GB_READ)
        // The residuals, then the updates and what they add to the outputs.
        const float4 decay = solution->decay[at.x / 4];
        float4 r[2], o[2];
        float most = 0.0f;
#pragma unroll
        for (ushort i = 0; i < 2; ++i)
        {
            const float4 held = float4(reads[4 * i], reads[4 * i + 1], reads[4 * i + 2], reads[4 * i + 3]) * inverse;
            r[i] = fma(-decay, held, float4(block_values[i * 32]));
            o[i] = decay * (float4(reads[8 + 4 * i], reads[9 + 4 * i], reads[10 + 4 * i], reads[11 + 4 * i]) * inverse);
            const float4 m = fabs(r[i]);
            most = max(most, max(max(m.x, m.y), max(m.z, m.w)));
        }
        most = simd_max(most);
        float unit;
        const float scale = tsg_gb_scale(most, unit);
#pragma unroll
        for (ushort i = 0; i < 2; ++i)
        {
            const float4 v = r[i] * scale;
            const half4 h = half4(v), l = half4(v - float4(h));
#pragma unroll
            for (ushort e = 0; e < 4; ++e) { high[4 * i + e] = h[e]; low[4 * i + e] = l[e]; }
        }
        auto solved = outer.template get_destination_cooperative_tensor<decltype(high), Both, float>();
#pragma unroll
        for (ushort e = 0; e < 16; ++e) solved[e] = 0.0f;
        {
            auto h = tensor((device half*) solution->parts[0], extents<int, 16, 32>(), by_solution);
            auto l = tensor((device half*) solution->parts[1], extents<int, 16, 32>(), by_solution);
            outer.run(low, l, solved);
            outer.run(low, h, solved);
            outer.run(high, l, solved);
            outer.run(high, h, solved);
        }
        unit *= 1.0f / TSG_GB_UNIT;
#pragma unroll
        for (ushort i = 0; i < 2; ++i)
        {
            o[i] = fma(float4(solved[8 + 4 * i], solved[9 + 4 * i], solved[10 + 4 * i], solved[11 + 4 * i]), unit, o[i]);
            block_outputs[i * 32] = half4(clamp(o[i], -65504.0f, 65504.0f));
        }
        // The state after the block.
        const float end = solution->decay[3].w;
        bound = bound * end + 16.0f * most;
        float next;
        const float next_scale = tsg_gb_scale(bound, next), keep = end * min(inverse * next_scale, MAXFLOAT);
        inverse = next;
#pragma unroll
        for (ushort e = 0; e < 8; ++e)
        {
            const float v = solved[e] * unit * next_scale;
            const half h = half(v);
            add_high[e] = h;
            add_low[e] = half(v - float(h));
        }
#define TSG_GB_ADD(G, S) \
        { \
            _Pragma("unroll") for (ushort e = 0; e < 16; ++e) S[e] *= keep; \
            auto columns = tensor(block_keys + 32 * G, extents<int, 32, 16>(), by_row); \
            add.run(add_low, columns, S); \
            add.run(add_high, columns, S); \
        }
        TSG_GB_EACH(TSG_GB_ADD)
        block_keys += ulong(a.key_heads) * 32 * TSG_GB_D;
        block_values += ulong(a.value_heads) * TSG_GB_D * 4;
        block_outputs += ulong(a.value_heads) * TSG_GB_D * 4;
        solution += a.value_heads;
    }
#define TSG_GB_STORE(G, S) _Pragma("unroll") for (ushort e = 0; e < 16; e += 4) *TSG_GB_CELL(G, e) = float4(S[e], S[e + 1], S[e + 2], S[e + 3]) * inverse;
    TSG_GB_EACH(TSG_GB_STORE)
}

// y = o / sqrt(mean(o^2) + eps) * gamma * gate(z), with o the scan's over sqrt(128): as F32 rows, or, behind a sigmoid, as the halves that a
// dense product takes (tsg_rows_halves: whole tiles of 32 rows, those past T zeros, and each row's scale), all over the power of two that
// brings the largest value they can have, sqrt(128) times gamma's, to [2^14, 2^15). Grid (value heads, blocks), 128 threads.
static inline void tsg_gb_put(device float* y, float v) { *y = v; }
static inline void tsg_gb_put(device half* y, float v) { *y = half(v); }
template <typename Z, typename Y>
kernel void tsg_gdn_blocks_outputs(constant TsgGdnBlocksArgs& a [[buffer(0)]], device const half4* o [[buffer(1)]], device const Z* z [[buffer(2)]],
                                   device const float* gamma [[buffer(3)]], device Y* y [[buffer(4)]], device float* scale [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                   ushort sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 part[4][4];
    threadgroup float most[4];
    constexpr bool halves = is_same_v<Y, half>;
    const uint first = tg.y * TSG_GB_ROWS, live = first < a.T ? min(a.T - first, TSG_GB_ROWS) : 0;
    const uint width = a.value_heads * TSG_GB_D, column = tg.x * TSG_GB_D + tid;
    if (halves)
        for (uint n = live; n < TSG_GB_ROWS; ++n) y[ulong(first + n) * width + column] = 0;
    if (live == 0) return;
    device const half4* from = o + ((ulong(tg.y) * a.value_heads + tg.x) * TSG_GB_D + tid) * 4;
    float4 v[4];
#pragma unroll
    for (uint q = 0; q < 4; ++q)
    {
        v[q] = float4(from[q]);
        const float4 s = simd_sum(v[q] * v[q]);
        if ((tid & 31) == 0) part[sg][q] = s;
    }
    if (halves)
    {
        const float m = simd_max(fabs(gamma[tid]));
        if ((tid & 31) == 0) most[sg] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm = gamma[tid] / sqrt(float(TSG_GB_D));
    if (halves)
    {
        const float bound = max(max(most[0], most[1]), max(most[2], most[3])) * sqrt(float(TSG_GB_D));
        const int shift = bound > 0.0f && bound < 3.4e38f ? clamp(ilogb(bound) - 14, -100, 100) : 0;
        norm = ldexp(norm, -shift);
        if (tg.x == 0 && tid < live) scale[first + tid] = ldexp(1.0f, shift);
    }
#pragma unroll
    for (uint q = 0; q < 4; ++q)
    {
        const float4 total = (part[0][q] + part[1][q]) + (part[2][q] + part[3][q]);
        const float4 u = v[q] * rsqrt(total / float(TSG_GB_D * TSG_GB_D) + a.eps) * norm;
#pragma unroll
        for (uint n = 0; n < 4; ++n)
            if (4 * q + n < live)
            {
                const ulong at = ulong(first + 4 * q + n) * width + column;
                const float gate = float(z[at]);
                tsg_gb_put(y + at, (a.silu != 0 ? u[n] * gate : u[n]) / (1.0f + exp(-gate)));
            }
    }
}
#define TSG_GB_OUTPUTS(name, Z, Y) template [[host_name("tsg_gdn_blocks_outputs_" name)]] kernel decltype(tsg_gdn_blocks_outputs<Z, Y>) tsg_gdn_blocks_outputs<Z, Y>;
TSG_GB_OUTPUTS("f32", float, float)
TSG_GB_OUTPUTS("f16", half, float)
TSG_GB_OUTPUTS("f32_halves", float, half)
TSG_GB_OUTPUTS("f16_halves", half, half)

// Whether the products above keep a lane's elements where the kernels look for them, which is where tsg_step_layout_of has them, with
// right operands in memory. Every lane that finds one elsewhere adds to `wrong`.
template <typename Left, typename Sums>
static inline bool tsg_gb_layout_of(thread const Left& l, thread const Sums& v, ushort lane)
{
    const ushort2 at = tsg_step_lane(lane);
    bool ok = l.get_capacity() == 8 && v.get_capacity() == 16;
    for (ushort i = 0; ok && i < 16; ++i)
    {
        if (i < 8)
        {
            const auto e = l.get_multidimensional_index(i);
            ok = l.is_valid_element(i) && uint(e[0]) == uint(at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 * 8);
        }
        const auto e = v.get_multidimensional_index(i);
        ok = ok && v.is_valid_element(i) && uint(e[0]) == uint(i / 8 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i / 4 % 2 * 8);
    }
    return ok;
}
kernel void tsg_gdn_blocks_layout(device atomic_uint* wrong [[buffer(0)]], device half* some [[buffer(1)]], ushort lane [[thread_index_in_simdgroup]],
                                  ushort width [[threads_per_simdgroup]])
{
    matmul2d<kTsgGbOuter, execution_simdgroup> outer;
    matmul2d<kTsgGbUpdate, execution_simdgroup> add;
    const array<int, 2> strides{ 1, int(TSG_GB_D) };
    auto rows = tensor(some, extents<int, 16, 16>(), strides);
    auto both = tensor(some, extents<int, 16, 32>(), strides);
    auto columns = tensor(some, extents<int, 32, 16>(), strides);
    auto l = outer.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = add.template get_left_input_cooperative_tensor<half, half, float>();
    auto reads = outer.template get_destination_cooperative_tensor<decltype(l), decltype(both), float>();
    auto dots = outer.template get_destination_cooperative_tensor<decltype(rows), decltype(both), float>();
    auto state = add.template get_destination_cooperative_tensor<decltype(r), decltype(columns), float>();
    if (width != 32 || !tsg_gb_layout_of(l, reads, lane) || !tsg_gb_layout_of(l, dots, lane) || !tsg_gb_layout_of(r, state, lane))
        atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}
