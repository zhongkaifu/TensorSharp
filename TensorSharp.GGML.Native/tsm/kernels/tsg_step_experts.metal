// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A mixture-of-experts layer in a step of 1 to 16 rows (TSG_GRAPH_STEP_MOE), over tsg_step_tile.metal's products: the router, the
// routes and their weights, each picked expert down(silu(gate x) * (up x)) of every row that picked it, the weighted sum of a
// row's experts, and the shared expert under its gate. An expert's weights are read once for up to eight rows.

// ---- rows prepared for a K-quant's tile

// A row of K inputs as halves: what each input rounds to, what that leaves over (both times a power of two of the input's block of
// 256), the sums of each group of 32 over 32 in the same two parts, then the blocks' powers of two as floats.
static constexpr uint tsg_step_prepared(uint K) { return (2 * K + 2 * (K / 32) + 2 * (K / 256) + 7) & ~7u; }

struct TsgSplitArgs { uint K, ld; };
kernel void tsg_step_split(constant TsgSplitArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device half* out [[buffer(2)]],
                           uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    device const float* r = x + ulong(tg.y) * a.ld + tg.x * 256;
    device half* h = out + ulong(tg.y) * tsg_step_prepared(a.K);
    float v[8], m = 0.0f;
#pragma unroll
    for (ushort g = 0; g < 8; ++g) { v[g] = r[g * 32 + lane]; m = fmax(m, fabs(v[g])); }
    const uint e = clamp(as_type<uint>(simd_max(m)) >> 23, 20u, 240u);
    const float up = as_type<float>((268u - e) << 23);
#pragma unroll
    for (ushort g = 0; g < 8; ++g)
    {
        const float u = v[g] * up;
        const half a0 = half(u);
        const uint i = tg.x * 256 + g * 32 + lane;
        h[i] = a0;
        h[a.K + i] = half(u - float(a0));
        const float s = simd_sum(u) * 0.03125f;
        if (lane == 0)
        {
            const half b = half(s);
            h[2 * a.K + tg.x * 8 + g] = b;
            h[2 * a.K + a.K / 32 + tg.x * 8 + g] = half(s - float(b));
        }
    }
    if (lane == 0) ((device float*)(h + 2 * a.K + 2 * (a.K / 32)))[tg.x] = as_type<float>((e - 14u) << 23);
}

// ---- sums of N weight rows by up to eight prepared rows

// A lane reads the prepared row of its line of the tile (`live`: there is one), blocks `block`, + step, .. of it.
struct TsgPrepared
{
    device const half* row;
    uint K;
    bool live;
    inline half4 high(uint i) const { return live ? *(device const half4*)(row + i) : half4(0.0h); }
    inline half4 low(uint i) const { return live ? *(device const half4*)(row + K + i) : half4(0.0h); }
    inline half4 high_sums(uint g) const { return live ? *(device const half4*)(row + 2 * K + g) : half4(0.0h); }
    inline half4 low_sums(uint g) const { return live ? half4(*(device const packed_half4*)(row + 2 * K + K / 32 + g)) : half4(0.0h); }
    inline float unit(uint b) const { return live ? ((device const float*)(row + 2 * K + 2 * (K / 32)))[b] : 0.0f; }
};

constexpr constant auto kTsgStepOffsets = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);

// Q4_K (Bits 4) and Q5_K (Bits 5): d scale q - dm min, a group of 32 one 6-bit scale and one 6-bit min. A code times its scale stays
// below 2,048, and that integer in the bits of a half is the integer times 2^-24, exactly: one integer product serves two weights,
// and only d is left to multiply by, once a block.
template <ushort Bits, ushort N>
static inline void tsg_step_k_sums(thread float4 (&sum)[N / 16], device const uchar* w0, uint row_bytes, uint block, uint step, thread const TsgPrepared& x, ushort lane)
{
    constexpr uint Bytes = Bits == 4 ? 144 : 176;
    constexpr auto product = matmul2d_descriptor(16, N, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<product, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(w), float>();
    matmul2d<kTsgStepOffsets, execution_simdgroup> om;
    auto ls = om.template get_left_input_cooperative_tensor<half, half, float>();
    auto wm = om.template get_right_input_cooperative_tensor<half, half, float>();
    auto vm = om.template get_destination_cooperative_tensor<decltype(ls), decltype(wm), float>();
    const ushort2 at = tsg_step_lane(lane);
    const ushort in = at.x;
#pragma unroll
    for (ushort r = 0; r < N / 16; ++r) sum[r] = 0.0f;
    for (uint b = block; b < x.K / 256; b += step)
    {
        uint2 sc[N / 8], mn[N / 8], fifth[N / 8];
#pragma unroll
        for (ushort j = 0; j < N / 8; ++j)
        {
            device const uchar* p = w0 + ulong(at.y + 8 * j) * row_bytes + b * Bytes;
            const uint3 h = uint3(*(device const packed_uint3*)(p + 4));
            sc[j] = uint2(h.x & 0x3f3f3f3fu, (h.z & 0x0f0f0f0fu) | ((h.x >> 2) & 0x30303030u));
            mn[j] = uint2(h.y & 0x3f3f3f3fu, ((h.z >> 4) & 0x0f0f0f0fu) | ((h.y >> 2) & 0x30303030u));
            if (Bits == 5) fifth[j] = uint2(*(device const uint*)(p + 16 + in), *(device const uint*)(p + 32 + in));
        }
#pragma unroll
        for (ushort i = 0; i < N / 2; ++i) v[i] = 0.0f;
#pragma unroll
        for (ushort c = 0; c < 4; ++c)
        {
            uint2 q[N / 8];
#pragma unroll
            for (ushort j = 0; j < N / 8; ++j)
            {
                device const uchar* p = w0 + ulong(at.y + 8 * j) * row_bytes + b * Bytes + (Bits == 4 ? 16 : 48) + 32 * c + in;
                q[j] = uint2(*(device const uint*) p, *(device const uint*)(p + 16));
            }
#pragma unroll
            for (ushort h = 0; h < 2; ++h)
            {
                const ushort g = 2 * c + h;
                const uint i0 = b * 256 + g * 32 + in;
                const half4 a0 = x.high(i0), a1 = x.high(i0 + 16), z0 = x.low(i0), z1 = x.low(i0 + 16);
#pragma unroll
                for (ushort i = 0; i < 4; ++i) { l[i] = a0[i]; l[4 + i] = z0[i]; l[8 + i] = a1[i]; l[12 + i] = z1[i]; }
#pragma unroll
                for (ushort j = 0; j < N / 8; ++j)
                {
                    const uint s = (sc[j][g >> 2] >> (8 * (g & 3))) & 0xffu;
                    uint2 even = (q[j] >> (4 * h)) & 0x000f000fu, odd = (q[j] >> (8 + 4 * h)) & 0x000f000fu;
                    if (Bits == 5)
                    {
                        const uint2 bit = fifth[j] >> g;
                        even |= (bit & 0x00010001u) << 4;
                        odd |= (bit >> 4) & 0x00100010u;
                    }
                    even *= s;
                    odd *= s;
                    const half2 e0 = as_type<half2>(even.x), o0 = as_type<half2>(odd.x), e1 = as_type<half2>(even.y), o1 = as_type<half2>(odd.y);
                    w[4 * j] = e0.x; w[4 * j + 1] = o0.x; w[4 * j + 2] = e0.y; w[4 * j + 3] = o0.y;
                    w[N / 2 + 4 * j] = e1.x; w[N / 2 + 4 * j + 1] = o1.x; w[N / 2 + 4 * j + 2] = e1.y; w[N / 2 + 4 * j + 3] = o1.y;
                }
                op.run(l, w, v);
            }
        }
        // the offsets: each group's min, as 1 + min / 64, by the sum of its inputs
        const bool some = in < 8;
        const half4 s0 = some ? x.high_sums(b * 8 + in) : half4(0.0h), s1 = some ? x.low_sums(b * 8 + in) : half4(0.0h);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) { ls[i] = s0[i]; ls[4 + i] = s1[i]; }
#pragma unroll
        for (ushort j = 0; j < 4; ++j)
        {
            const uint m = j < N / 8 && some ? mn[min(int(j), N / 8 - 1)][in / 4] : 0u;
            const half2 ev = as_type<half2>(((m & 0x00ff00ffu) << 4) | 0x3c003c00u), od = as_type<half2>((((m >> 8) & 0x00ff00ffu) << 4) | 0x3c003c00u);
            wm[4 * j] = ev.x; wm[4 * j + 1] = od.x; wm[4 * j + 2] = ev.y; wm[4 * j + 3] = od.y;
        }
        om.run(ls, wm, vm);
        float all = dot(float4(s0) + float4(s1), float4(1.0f));
        all += simd_shuffle_xor(all, ushort(1));
        all += simd_shuffle_xor(all, ushort(8));
        const float k = x.unit(b);
#pragma unroll
        for (ushort r = 0; r < N / 16; ++r)
        {
            float4 d, dm;
#pragma unroll
            for (ushort i = 0; i < 4; ++i)
            {
                const half2 dd = *(device const half2*)(w0 + ulong(16 * r + in + i) * row_bytes + b * Bytes);
                d[i] = dd.x;
                dm[i] = dd.y;
            }
            const float4 p = float4(v[8 * r], v[8 * r + 1], v[8 * r + 2], v[8 * r + 3]) + float4(v[8 * r + 4], v[8 * r + 5], v[8 * r + 6], v[8 * r + 7]);
            const float4 q = float4(vm[8 * r], vm[8 * r + 1], vm[8 * r + 2], vm[8 * r + 3]) + float4(vm[8 * r + 4], vm[8 * r + 5], vm[8 * r + 6], vm[8 * r + 7]);
            sum[r] += p * (d * (k * 0x1p24f)) - (q - all) * (dm * (k * 2048.0f));
        }
    }
}

// Q6_K: d scale (q - 32), a group of 16 one 8-bit scale. A code by its scale does not fit a half; the codes go in as bytes, and a
// run's sums of 16 inputs are scaled. A block is 210 bytes, so nothing is aligned to more than two.
template <ushort N>
static inline void tsg_step_q6_sums(thread float4 (&sum)[N / 16], device const uchar* w0, uint row_bytes, uint block, uint step, thread const TsgPrepared& x, ushort lane)
{
    static_assert(N == 32, "matmul2d takes 16 inputs a run with 32 columns");
    constexpr uint Bytes = 210;
    matmul2d<kTsgStepOffsets, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, int8_t, float>();
    auto w = op.template get_right_input_cooperative_tensor<half, int8_t, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(w), float>();
    const ushort2 at = tsg_step_lane(lane);
    const ushort in = at.x;
    sum[0] = sum[1] = 0.0f;
    for (uint b = block; b < x.K / 256; b += step)
    {
        ushort4 scales[2][4][2];
        float4 d[2];
#pragma unroll
        for (ushort r = 0; r < 2; ++r)
#pragma unroll
            for (ushort i = 0; i < 4; ++i)
            {
                device const uchar* p = w0 + ulong(16 * r + in + i) * row_bytes + b * Bytes;
                scales[r][i][0] = ushort4(*(device const packed_ushort4*)(p + 192));
                scales[r][i][1] = ushort4(*(device const packed_ushort4*)(p + 200));
                d[r][i] = *(device const half*)(p + 208);
            }
        float4 part[2] = { float4(0.0f), float4(0.0f) };
#pragma unroll
        for (ushort o = 0; o < 4; ++o)   // half a block's inputs, of them the first or the last 16 of each 32
        {
            const ushort p2 = o >> 1, h = o & 1;
            uint q0[4], q1[4], top[4];
#pragma unroll
            for (ushort j = 0; j < 4; ++j)
            {
                device const uchar* p = w0 + ulong(at.y + 8 * j) * row_bytes + b * Bytes + 16 * h + in;
                q0[j] = as_type<uint>(ushort2(*(device const packed_ushort2*)(p + 64 * p2)));
                q1[j] = as_type<uint>(ushort2(*(device const packed_ushort2*)(p + 64 * p2 + 32)));
                top[j] = as_type<uint>(ushort2(*(device const packed_ushort2*)(p + 128 + 32 * p2)));
            }
#pragma unroll
            for (ushort s = 0; s < 4; ++s)
            {
                const uint i0 = b * 256 + 128 * p2 + 32 * s + 16 * h + in;
                const half4 a0 = x.high(i0), z0 = x.low(i0);
#pragma unroll
                for (ushort i = 0; i < 4; ++i) { l[i] = a0[i]; l[4 + i] = z0[i]; }
#pragma unroll
                for (ushort j = 0; j < 4; ++j)
                {
                    const uint q = (((s & 1 ? q1[j] : q0[j]) >> (4 * (s >> 1))) & 0x0f0f0f0fu) | (((top[j] >> (2 * s)) & 0x03030303u) << 4);
                    const char4 c = as_type<char4>(((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
#pragma unroll
                    for (ushort i = 0; i < 4; ++i) w[4 * j + i] = c[i];
                }
                op.run(l, w, v);
                const ushort g = 8 * p2 + 2 * s + h;
#pragma unroll
                for (ushort r = 0; r < 2; ++r)
                {
                    float4 k;
#pragma unroll
                    for (ushort i = 0; i < 4; ++i) k[i] = float(as_type<char2>(scales[r][i][g >> 3][(g >> 1) & 3])[g & 1]);
                    part[r] += (float4(v[8 * r], v[8 * r + 1], v[8 * r + 2], v[8 * r + 3]) + float4(v[8 * r + 4], v[8 * r + 5], v[8 * r + 6], v[8 * r + 7])) * k;
                }
            }
        }
        const float k = x.unit(b);
        sum[0] += part[0] * (d[0] * k);
        sum[1] += part[1] * (d[1] * k);
    }
}

template <ushort Bits, ushort N>
static inline void tsg_step_expert_sums(thread float4 (&sum)[N / 16], device const uchar* w0, uint row_bytes, uint block, uint step, thread const TsgPrepared& x, ushort lane)
{
    if constexpr (Bits == 6) tsg_step_q6_sums<N>(sum, w0, row_bytes, block, step, x, lane);
    else tsg_step_k_sums<Bits, N>(sum, w0, row_bytes, block, step, x, lane);
}

// ---- the routes

// Up to eight of the step's (row, route) pairs that picked one expert: pair = row * routes + route.
struct TsgMoeTile { ushort expert, rows, pair[8]; };

struct TsgSelectArgs { uint T, E, R, normalize, ld, gated_groups, down_groups; float least, scale; };

// One threadgroup of a simdgroup a row: the softmax of a row's logits, its R <= 32 largest in falling order (a tie to the lower expert) and
// their weights (over their sum where `normalize`), then the pairs gathered into tiles, and the grids of the two passes over them.
// V: float4s of logits a lane holds, E <= 128 V. picks: T * R <= 128 of them, rounded up to 32; starts: T.
template <ushort V>
kernel void tsg_step_select(constant TsgSelectArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]], device float* weights [[buffer(2)]],
                            device TsgMoeTile* tiles [[buffer(3)]], device uint* grids [[buffer(4)]], threadgroup uint* picks [[threadgroup(0)]],
                            threadgroup uint* starts [[threadgroup(1)]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint first = sg * a.R, pairs = a.T * a.R;
    {
        device const float* row = logits + ulong(sg) * a.ld;
        float4 v[V];
        float most = -INFINITY;
#pragma unroll
        for (ushort i = 0; i < V; ++i)
        {
            const uint4 at = uint4(0, 32, 64, 96) + i * 128 + lane;
            v[i] = float4(at.x < a.E ? row[at.x] : -INFINITY, at.y < a.E ? row[at.y] : -INFINITY, at.z < a.E ? row[at.z] : -INFINITY, at.w < a.E ? row[at.w] : -INFINITY);
            most = fmax(most, fmax(fmax(v[i].x, v[i].y), fmax(v[i].z, v[i].w)));
        }
        most = simd_max(most);
        float all = 0.0f;
#pragma unroll
        for (ushort i = 0; i < V; ++i) { v[i] = exp(v[i] - most); all += dot(v[i], float4(1.0f)); }
        const float inverse = 1.0f / simd_sum(all);
        float mine = 0.0f, sum = 0.0f;
        for (uint r = 0; r < a.R; ++r)
        {
            float best = -1.0f;
#pragma unroll
            for (ushort i = 0; i < V; ++i) best = fmax(best, fmax(fmax(v[i].x, v[i].y), fmax(v[i].z, v[i].w)));
            const float top = simd_max(best);
            uint expert = 0xffffffffu;
            if (best == top)
#pragma unroll
                for (short i = V - 1; i >= 0; --i)
#pragma unroll
                    for (short c = 3; c >= 0; --c) expert = v[i][c] == top ? uint(i * 128 + c * 32 + lane) : expert;
            const uint chosen = simd_min(expert);
            if (expert == chosen && chosen < a.E) v[expert / 128][expert / 32 % 4] = -1.0f;   // none among NaNs
            const float p = top * inverse;
            sum += p;
            if (lane == r) mine = p;
            if (lane == 0) picks[first + r] = min(chosen, a.E - 1);
        }
        if (lane < a.R) weights[first + lane] = mine / (a.normalize != 0 ? fmax(sum, a.least) : 1.0f) * a.scale;
        if (sg == 0)
            for (uint q = pairs + lane; q < ((pairs + 31) & ~31u); q += 32) picks[q] = 0xffffffffu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A simdgroup looks for its own row's pairs among all of them, a lane at every 32nd.
    uint others[4];
#pragma unroll
    for (ushort i = 0; i < 4; ++i) others[i] = i * 32 < pairs ? picks[i * 32 + lane] : 0xffffffffu;
    uint starting = 0;
    for (uint r = 0; r < a.R; ++r)
    {
        const uint p = first + r, expert = picks[p];
        uint before = 0;
#pragma unroll
        for (ushort i = 0; i < 4; ++i) before += others[i] == expert && i * 32u + lane < p ? 1 : 0;
        starting |= simd_sum(before) % 8 == 0 ? 1u << r : 0u;
    }
    if (lane == 0) starts[sg] = popcount(starting);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = simd_sum(lane < sg ? starts[lane] : 0u);
    for (uint r = 0; r < a.R; ++r)
    {
        if ((starting >> r & 1) == 0) continue;
        const uint p = first + r, expert = picks[p];
        device TsgMoeTile& t = tiles[n++];
        uint rows = 0;
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
        {
            const bool same = others[i] == expert && i * 32u + lane >= p;
            const uint k = rows + simd_prefix_exclusive_sum(same ? 1u : 0u);
            if (same && k < 8) t.pair[k] = ushort(i * 32 + lane);
            rows += simd_sum(same ? 1u : 0u);
        }
        if (lane == 0) { t.expert = ushort(expert); t.rows = ushort(min(rows, 8u)); }
    }
    if (sg == 0)
    {
        const uint count = simd_sum(lane < a.T ? starts[lane] : 0u);
        if (lane == 0)
        {
            grids[0] = a.gated_groups; grids[1] = count; grids[2] = 1;
            grids[3] = a.down_groups; grids[4] = count; grids[5] = 1;
        }
    }
}
template [[host_name("tsg_step_select_1")]] kernel decltype(tsg_step_select<1>) tsg_step_select<1>;
template [[host_name("tsg_step_select_2")]] kernel decltype(tsg_step_select<2>) tsg_step_select<2>;
template [[host_name("tsg_step_select_4")]] kernel decltype(tsg_step_select<4>) tsg_step_select<4>;
template [[host_name("tsg_step_select_8")]] kernel decltype(tsg_step_select<8>) tsg_step_select<8>;

// ---- the routed experts

struct TsgExpertArgs { ulong expert_bytes; uint K, N, R, row_bytes; };

// silu(gate x) * (up x) of a tile's rows, N of the F columns a threadgroup: S simdgroups the gate's sums and S the up's, each every
// S-th block of the inputs. x: the step's rows, prepared; inner: F32 [F, pairs].
template <ushort Bits, ushort N, ushort S>
kernel void tsg_step_gated(constant TsgExpertArgs& a [[buffer(0)]], device const half* x [[buffer(1)]], device const uchar* gate [[buffer(2)]],
                           device const uchar* up [[buffer(3)]], device const TsgMoeTile* tiles [[buffer(4)]], device float* inner [[buffer(5)]],
                           threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const TsgMoeTile t = tiles[tg.y];
    const ushort2 at = tsg_step_lane(lane);
    const bool live = at.y < t.rows;
    const uint pair = live ? t.pair[at.y] : 0;
    float4 sum[N / 16];
    tsg_step_expert_sums<Bits, N>(sum, (sg < S ? gate : up) + ulong(t.expert) * a.expert_bytes + ulong(tg.x * N) * a.row_bytes, a.row_bytes, sg % S, S,
                                  TsgPrepared{ x + ulong(pair / a.R) * tsg_step_prepared(a.K), a.K, live }, lane);
#pragma unroll
    for (ushort r = 0; r < N / 16; ++r) parts[(sg * (N / 16) + r) * 32 + lane] = sum[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live || sg >= N / 16) return;
    float4 g = 0.0f, u = 0.0f;
#pragma unroll
    for (ushort q = 0; q < S; ++q)
    {
        g += parts[(q * (N / 16) + sg) * 32 + lane];
        u += parts[((S + q) * (N / 16) + sg) * 32 + lane];
    }
    *(device packed_float4*)(inner + ulong(pair) * a.N + tg.x * N + at.x + 16 * sg) = packed_float4(g / (1.0f + exp(-g)) * u);
}

// down(inner) of a tile's rows, N of the H columns a threadgroup. inner: F32 rows, prepared, a pair each; out: F32 [H, pairs].
template <ushort Bits, ushort N, ushort S>
kernel void tsg_step_down(constant TsgExpertArgs& a [[buffer(0)]], device const half* inner [[buffer(1)]], device const uchar* down [[buffer(2)]],
                          device const TsgMoeTile* tiles [[buffer(4)]], device float* out [[buffer(5)]], threadgroup float4* parts [[threadgroup(0)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const TsgMoeTile t = tiles[tg.y];
    const ushort2 at = tsg_step_lane(lane);
    const bool live = at.y < t.rows;
    const uint pair = live ? t.pair[at.y] : 0;
    float4 sum[N / 16];
    tsg_step_expert_sums<Bits, N>(sum, down + ulong(t.expert) * a.expert_bytes + ulong(tg.x * N) * a.row_bytes, a.row_bytes, sg, S,
                                  TsgPrepared{ inner + ulong(pair) * tsg_step_prepared(a.K), a.K, live }, lane);
    if (S > 1)
    {
#pragma unroll
        for (ushort r = 0; r < N / 16; ++r) parts[(sg * (N / 16) + r) * 32 + lane] = sum[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live || sg >= N / 16) return;
        float4 s = 0.0f;
#pragma unroll
        for (ushort q = 0; q < S; ++q) s += parts[(q * (N / 16) + sg) * 32 + lane];
        *(device packed_float4*)(out + ulong(pair) * a.N + tg.x * N + at.x + 16 * sg) = packed_float4(s);
        return;
    }
    if (!live) return;
#pragma unroll
    for (ushort r = 0; r < N / 16; ++r) *(device packed_float4*)(out + ulong(pair) * a.N + tg.x * N + at.x + 16 * r) = packed_float4(sum[r]);
}
#define TSG_STEP_GATED(B, S) template [[host_name("tsg_step_gated_" #B "_32_" #S)]] kernel decltype(tsg_step_gated<B, 32, S>) tsg_step_gated<B, 32, S>;
#define TSG_STEP_DOWN(B, S) template [[host_name("tsg_step_down_" #B "_32_" #S)]] kernel decltype(tsg_step_down<B, 32, S>) tsg_step_down<B, 32, S>;
#define TSG_STEP_EXPERTS(B) TSG_STEP_GATED(B, 8) TSG_STEP_GATED(B, 4) TSG_STEP_GATED(B, 2) TSG_STEP_GATED(B, 1) TSG_STEP_DOWN(B, 2) TSG_STEP_DOWN(B, 1)
TSG_STEP_EXPERTS(4) TSG_STEP_EXPERTS(5) TSG_STEP_EXPERTS(6)

// ---- the small products around them

// F32 rows [K, T] by an F32 matrix [K, N] of a few rows (a router, a shared expert's gate): four of its rows a threadgroup, whose
// TSG_STEP_S simdgroups take every TSG_STEP_S-th run of 128 inputs. Q: groups of four rows of x.
struct TsgFloatRowsArgs { uint K, N, T, ld_x, ld_y; };
template <ushort Q>
kernel void tsg_step_float_rows(constant TsgFloatRowsArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]],
                                device float* y [[buffer(3)]], threadgroup float4* parts [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint c0 = tg * 4, live = min(a.N - c0, 4u);
    float4 s[4 * Q];
#pragma unroll
    for (ushort t = 0; t < 4 * Q; ++t) s[t] = 0.0f;
    for (uint k = sg * 128 + lane * 4; k < a.K; k += 128 * TSG_STEP_S)
    {
        float4x4 m;
#pragma unroll
        for (ushort c = 0; c < 4; ++c) m[c] = float4(*(device const packed_float4*)(w + ulong(c0 + min(uint(c), live - 1)) * a.K + k));
#pragma unroll
        for (ushort t = 0; t < 4 * Q; ++t)
            if (t < a.T) s[t] += float4(*(device const packed_float4*)(x + ulong(t) * a.ld_x + k)) * m;
    }
#pragma unroll
    for (ushort t = 0; t < 4 * Q; ++t)
    {
        const float4 r = simd_sum(s[t]);
        if (lane == 0) parts[sg * 4 * Q + t] = r;
    }
    if (TSG_STEP_S > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= a.T) return;
    float4 r = 0.0f;
    for (ushort q = 0; q < TSG_STEP_S; ++q) r += parts[q * 4 * Q + lane];
#pragma unroll
    for (ushort c = 0; c < 4; ++c)
        if (c < live) y[ulong(lane) * a.ld_y + c0 + c] = r[c];
}
template [[host_name("tsg_step_float_rows_4")]] kernel decltype(tsg_step_float_rows<1>) tsg_step_float_rows<1>;
template [[host_name("tsg_step_float_rows_8")]] kernel decltype(tsg_step_float_rows<2>) tsg_step_float_rows<2>;
template [[host_name("tsg_step_float_rows_16")]] kernel decltype(tsg_step_float_rows<4>) tsg_step_float_rows<4>;

// silu(gate x) * (up x) of a dense Q8_0 pair, 16 of the N columns a threadgroup: F32 [N, T] of the F32 rows x.
template <ushort F>
kernel void tsg_step_dense_gated_q8(constant TsgDenseArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const uchar* gate [[buffer(2)]],
                                    device const uchar* up [[buffer(3)]], device float* y [[buffer(4)]], threadgroup float* parts [[threadgroup(0)]],
                                    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint c0 = tg * 16, live = min(a.N - c0, 16u);
    float4 sum[F];
    tsg_step_q8_sums<F>(sum, (sg < TSG_STEP_S ? gate : up) + ulong(c0) * a.row_bytes, a.row_bytes, live, sg % TSG_STEP_S, a.K / 32,
                        TsgDenseRows{ x, a.ld_x, tsg_step_lane(lane).y, a.T }, lane);
    tsg_step_share<F>(sum, parts, sg, lane);
    for (uint o = sg * 32 + lane; o < uint(F) * 32; o += 64 * TSG_STEP_S)
    {
        const uint t = o / 4, c = o % 4 * 4;
        if (t >= a.T || c >= live) continue;
        const float4 g = tsg_step_total<F>(parts, t, c), u = tsg_step_total<F>(parts + uint(TSG_STEP_S) * F * 128, t, c);
        *(device packed_float4*)(y + ulong(t) * a.ld_y + c0 + c) = packed_float4(g / (1.0f + exp(-g)) * u);
    }
}
template [[host_name("tsg_step_dense_gated_q8_8")]] kernel decltype(tsg_step_dense_gated_q8<1>) tsg_step_dense_gated_q8<1>;
template [[host_name("tsg_step_dense_gated_q8_16")]] kernel decltype(tsg_step_dense_gated_q8<2>) tsg_step_dense_gated_q8<2>;

// A row's experts by their weights, summed in the routes' order, and the shared expert by the sigmoid of its gate.
struct TsgCombineArgs { uint H, R, shared; };
kernel void tsg_step_combine(constant TsgCombineArgs& a [[buffer(0)]], device const float* products [[buffer(1)]], device const float* weights [[buffer(2)]],
                             device const float* shared [[buffer(3)]], device const float* gate [[buffer(4)]], device float* out [[buffer(5)]],
                             uint2 at [[thread_position_in_grid]])
{
    const ulong pair = ulong(at.y) * a.R;
    const uint c = at.x * 4;
    float4 s = 0.0f;
    for (uint r = 0; r < a.R; ++r) s += float4(*(device const packed_float4*)(products + (pair + r) * a.H + c)) * weights[pair + r];
    if (a.shared != 0) s += float4(*(device const packed_float4*)(shared + ulong(at.y) * a.H + c)) * (1.0f / (1.0f + exp(-gate[at.y])));
    *(device packed_float4*)(out + ulong(at.y) * a.H + c) = packed_float4(s);
}
