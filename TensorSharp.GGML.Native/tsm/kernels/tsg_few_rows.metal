// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Block-quantized weights of a decode or verify step of up to 64 rows: tsg_metal_few_rows.mm.
//
//   * The routed experts of two projections with a clamped squared ReLU between them, down(relu(limit tanh(up x / limit))^2) (Mistral 5's).
//   * Dense products of two rows and more with Q4_K, Q5_K and Q6_K matrices, and that activation behind them.
//   * What stands around the experts: the picks of a router and their weights, and an RMS norm of the experts' sum.
//
// A step this short waits for the memory. ggml-metal's row-by-row kernels read an expert again for every row that picked it, at about half
// the memory's speed. Here a tile is one expert with every row that picked it, and its weights are read once:
//
//   one row        tsg_fe_one. A lane keeps 32 inputs of the row in registers and walks down the weight rows; F32 sums. It reads
//                  240 to 265 GB/s on an M5 Pro (ggml-metal's kernel about 120).
//   2 to 8 rows    tsg_fe_tile. matmul2d on operands in registers, 32 weight rows a simdgroup; an F32 row goes in as two rows of halves, what
//                  each value rounds to and what that leaves over (tsg_step_tile.metal tells why that is F32's product to about 1e-7).
//                  One pass over the weights whatever the rows, 1.4 times as long as tsg_fe_one's; more rows of an expert are more tiles. A dense
//                  matrix is one expert that every row picked.
//
// The weights of every format but MXFP4 are integers below 2,048 times one scale a block of 256: such an integer in the bits of a half is
// that integer times 2^-24, exactly, so neither kernel rounds a weight. An MXFP4 value is a half as it is.
//
// Which lane holds which inputs is free as long as both operands agree: a lane of tsg_fe_tile takes eight neighbours of a group of 32, the
// eight that one grid row of an i-quant stands for, and looks up half of what it would with the operands' own order.
//
// The idea of a tile per expert with a column kernel for few rows and a matrix kernel for more is Splash's (tsm/NOTICE.md; none of its code was taken).
//
// Compiled once a weight format, width and place: TSG_FE_FMT (the ggml type's number; 0: the kernels that read no weights), TSG_FE_K the inputs,
// TSG_FE_S the simdgroups of a threadgroup, TSG_FE_N the weight rows of one, TSG_FE_USE what the product is: 0 an expert's down projection, 1 its up
// projection with the activation, 2 a dense product.

#ifndef TSG_FE_FMT
#define TSG_FE_FMT 0
#endif

struct TsgFeArgs
{
    ulong expert_bytes;          // bytes an expert
    uint K, N, routes, row_bytes;   // the stack's inputs and outputs, the routes a row (1: x has a row of its own for every pair), bytes a weight row
    float limit;                 // the activation's
    uint rows, pairs, width;     // the step's, and the experts' outer width
    uint ids_row;                // ids from one row's routes to the next's: a router's picks are the first of a longer line
    float unit;                  // a dense product's: the power of two that brings its rows into a half's range
};

// One expert and the pairs (row * routes + slot) it computes.
struct TsgFeTile { ushort expert, rows, pair[8]; };

// The inner rows of tiles of several rows are halves times this: values up to 256 (a limit of 16) fill a half. What a value's rounding leaves over is
// 2,048 times that, half a unit of its last place: an activation is F32's down to 1e-6, and to 2^-43 below.
static inline float tsg_fe_inner_unit(float limit) { return 32768.0f / (limit * limit); }
constant constexpr float TSG_FE_REST = 2048.0f;

// Lane l's elements of matmul2d's operands, as in tsg_step_tile.metal: four neighbours along the first axis, from .x on, in line .y of eight.
static inline ushort2 tsg_fe_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }
constexpr constant auto kTsgFeProduct = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto kTsgFeTwoSums = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);   // a Q6_K tile's

#if TSG_FE_FMT == 0

// Counts what a lane finds elsewhere than tsg_fe_tile looks for it (tsg_step_tile.metal's tsg_step_layout_of).
kernel void tsg_fe_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]])
{
    matmul2d<kTsgFeProduct, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const ushort2 at = tsg_fe_lane(lane);
    const auto there = [&](thread const auto& t, ushort i, ushort lines) {   // element i: `lines` lines of four, the next sixteen of the first axis behind them
        const auto e = t.get_multidimensional_index(i);
        return t.is_valid_element(i) && uint(e[0]) == uint(i / (4 * lines) * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i % (4 * lines) / 4 * 8);
    };
    bool ok = width == 32 && l.get_capacity() == 16 && r.get_capacity() == 32 && v.get_capacity() == 16;
    for (ushort i = 0; ok && i < 16; ++i) ok = there(l, i, 2) && there(v, i, 2);
    for (ushort i = 0; ok && i < 32; ++i) ok = there(r, i, 4);
    // The 32 rows of two sums: the second sixteen behind the first.
    matmul2d<kTsgFeTwoSums, execution_simdgroup> two;
    auto l2 = two.template get_left_input_cooperative_tensor<half, half, float>();
    auto r2 = two.template get_right_input_cooperative_tensor<half, half, float>();
    auto v2 = two.template get_destination_cooperative_tensor<decltype(l2), decltype(r2), float>();
    const auto in_two = [&](thread const auto& t, ushort i) {
        const auto e = t.get_multidimensional_index(i);
        return t.is_valid_element(i) && uint(e[0]) == uint(i % 16 / 8 * 16 + at.x + i % 4) && uint(e[1]) == uint(at.y + i % 8 / 4 * 8 + i / 16 * 16);
    };
    ok = ok && l2.get_capacity() == 32 && r2.get_capacity() == 32 && v2.get_capacity() == 32;
    for (ushort i = 0; ok && i < 32; ++i) ok = in_two(l2, i) && there(r2, i, 4) && in_two(v2, i);
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

constant constexpr uint TSG_FE_PAIRS = 1024;   // of a step, at most

// The step's pairs as tiles: those whose expert no other row picked first, then an expert's rows by eight, with the grids of the passes over
// them. One threadgroup, a thread a pair. `together` 0: a tile for every pair.
kernel void tsg_fe_plan(constant TsgFeArgs& a [[buffer(0)]], device const int* ids [[buffer(1)]], device TsgFeTile* ones [[buffer(2)]],
                        device TsgFeTile* shared [[buffer(3)]], device uint* grids [[buffer(4)]], constant uint4& groups [[buffer(5)]],
                        constant uint& together [[buffer(6)]], uint i [[thread_index_in_threadgroup]])
{
    threadgroup short id[TSG_FE_PAIRS];
    threadgroup ushort first[TSG_FE_PAIRS];      // the tile that a pair starts among its kind
    threadgroup atomic_uint count[2];
    const short e = i < a.pairs ? short(ids[i / a.routes * a.ids_row + i % a.routes]) : short(-1);
    id[i] = e;
    if (i < 2) atomic_store_explicit(&count[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint same = 0, rank = 0;
    if (e >= 0 && together != 0) for (uint j = 0; j < a.pairs; ++j) { const uint hit = id[j] == e; same += hit; rank += j < i ? hit : 0; }
    const bool alone = same < 2, starts = e >= 0 && (alone || rank % 8 == 0);
    if (starts)
    {
        first[i] = ushort(atomic_fetch_add_explicit(&count[alone ? 0 : 1], 1u, memory_order_relaxed));
        device TsgFeTile& t = (alone ? ones : shared)[first[i]];
        t.expert = ushort(e);
        t.rows = ushort(alone ? 1 : min(same - rank, 8u));
        for (ushort k = 0; k < 8; ++k) t.pair[k] = ushort(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (e >= 0 && !starts)
    {
        uint seen = 0, at = i;
        for (uint j = 0; j < i; ++j) if (id[j] == e) { if (seen == rank / 8 * 8) at = j; ++seen; }
        shared[first[at]].pair[rank % 8] = ushort(i);
    }
    if (i == 0)
        for (uint k = 0; k < 4; ++k)   // up and down, each over the lone rows and over the shared experts
        {
            grids[3 * k] = groups[k];
            grids[3 * k + 1] = atomic_load_explicit(&count[k & 1], memory_order_relaxed);
            grids[3 * k + 2] = 1;
        }
}

// The power of two that brings the largest value of each row into a half's top binade.
kernel void tsg_fe_units(constant TsgFeArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device float* unit [[buffer(2)]],
                         uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    device const packed_float4* r = (device const packed_float4*)(x + ulong(row) * a.K);
    float4 m = 0.0f;
    for (uint i = lane; i < a.K / 4; i += 32) m = fmax(m, fabs(float4(r[i])));
    const uint e = clamp(as_type<uint>(simd_max(max(max(m.x, m.y), max(m.z, m.w)))) >> 23, 20u, 240u);
    if (lane == 0) unit[row] = as_type<float>((268u - e) << 23);
}

// F32 rows [K, T] by an F32 matrix [K, N], a router's logits: eight rows by four of the matrix's a threadgroup, whose simdgroups take the runs of 128 inputs in turn.
struct TsgFeLogitsArgs { uint K, N, rows, ld; };
kernel void tsg_fe_logits(constant TsgFeLogitsArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]], device float* y [[buffer(3)]],
                          threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort groups [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const uint first = tg.y * 8, live = min(a.rows - first, 8u);
    device const float* rows = x + ulong(first) * a.ld;
    device const float* columns = w + ulong(tg.x * 4) * a.K;
    float4 s[8];
#pragma unroll
    for (ushort t = 0; t < 8; ++t) s[t] = 0.0f;
    for (uint k = sg * 128 + lane * 4; k < a.K; k += 128 * uint(groups))
    {
        float4x4 m;
#pragma unroll
        for (ushort c = 0; c < 4; ++c) m[c] = float4(*(device const packed_float4*)(columns + ulong(c) * a.K + k));
#pragma unroll
        for (ushort t = 0; t < 8; ++t) if (t < live) s[t] += float4(*(device const packed_float4*)(rows + ulong(t) * a.ld + k)) * m;
    }
#pragma unroll
    for (ushort t = 0; t < 8; ++t)
    {
        const float4 r = simd_sum(s[t]);
        if (lane == 0) parts[sg * 8 + t] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0 || lane >= live) return;
    float4 r = 0.0f;
    for (ushort q = 0; q < groups; ++q) r += parts[q * 8 + lane];
    *(device packed_float4*)(y + ulong(first + lane) * a.N + tg.x * 4) = packed_float4(r);
}

// A step's picks, a threadgroup of one simdgroup a row: of its E logits the `routes` with the largest rank, in falling order (a tie to the lower expert),
// and what each weighs: its score, over the picked ones' sum where `normalize`, times `scale`. The rank is the score and the bias, or the logit and the bias.
struct TsgFeRouteArgs { uint E, routes, gating, bias, normalize, ld; float least, scale; };
constant constexpr uint TSG_FE_SOFTMAX = 0, TSG_FE_SIGMOID = 1, TSG_FE_SQRT_SOFTPLUS = 2;        // GraphMoeGating
constant constexpr uint TSG_FE_BIASED_SCORES = 1, TSG_FE_BIASED_LOGITS = 2;                      // GraphMoeRoutingParams.SelectionBias
template <ushort V>   // float4s a lane holds: E <= 128 V
kernel void tsg_fe_route(constant TsgFeRouteArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]], device const float* bias [[buffer(2)]],
                         device int* ids [[buffer(3)]], device float* weights [[buffer(4)]], uint t [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]])
{
    constexpr float kNever = -0x1p127f, kLeast = -0x1p126f;   // no expert, or one picked before; what a rank is at least
    device const float* row = logits + ulong(t) * a.ld;
    float4 score[V], rank[V];
    float most = kNever;
#pragma unroll
    for (ushort i = 0; i < V; ++i)
    {
        const uint4 at = uint4(0, 32, 64, 96) + i * 128 + lane;
        const bool4 is = at < a.E;
        const uint4 from = select(uint4(0), at, is);
        const float4 l = float4(row[from.x], row[from.y], row[from.z], row[from.w]);
        const float4 b = a.bias != 0 ? float4(bias[from.x], bias[from.y], bias[from.z], bias[from.w]) : float4(0.0f);
        score[i] = select(float4(kNever), l, is);
        rank[i] = select(float4(kNever), a.bias == TSG_FE_BIASED_LOGITS ? fmax(l + b, kLeast) : b, is);
        most = fmax(most, fmax(fmax(score[i].x, score[i].y), fmax(score[i].z, score[i].w)));
    }
    float inverse = 1.0f;
    if (a.gating == TSG_FE_SOFTMAX)
    {
        most = simd_max(most);
        float all = 0.0f;
#pragma unroll
        for (ushort i = 0; i < V; ++i) { score[i] = exp(score[i] - most); all += dot(score[i], float4(1.0f)); }
        inverse = 1.0f / simd_sum(all);
    }
#pragma unroll
    for (ushort i = 0; i < V; ++i)
    {
        if (a.gating == TSG_FE_SOFTMAX) score[i] *= inverse;
        else if (a.gating == TSG_FE_SIGMOID) score[i] = 1.0f / (1.0f + exp(-score[i]));
        else score[i] = sqrt(select(log(1.0f + exp(score[i])), score[i], score[i] > 32.0f));
        if (a.bias != TSG_FE_BIASED_LOGITS) rank[i] = select(fmax(score[i] + rank[i], kLeast), float4(kNever), rank[i] == kNever);
    }
    float weight = 0.0f, sum = 0.0f;
    uint pick = 0;
    for (uint r = 0; r < a.routes; ++r)
    {
        float best = kNever;
#pragma unroll
        for (ushort i = 0; i < V; ++i) best = fmax(best, fmax(fmax(rank[i].x, rank[i].y), fmax(rank[i].z, rank[i].w)));
        const float top = simd_max(best);
        uint expert = 0xffffffffu;
        if (best == top)
#pragma unroll
            for (short i = V - 1; i >= 0; --i)
#pragma unroll
                for (short c = 3; c >= 0; --c) expert = rank[i][c] == top ? uint(i * 128 + c * 32 + lane) : expert;
        const uint chosen = simd_min(expert);
        float s = 0.0f;
        if (expert == chosen && chosen < a.E) { s = score[expert / 128][expert / 32 % 4]; rank[expert / 128][expert / 32 % 4] = kNever; }
        s = simd_sum(s);
        sum += s;
        if (lane == r) { weight = s; pick = min(chosen, a.E - 1); }
    }
    if (lane >= a.routes) return;
    ids[t * a.routes + lane] = int(pick);
    weights[t * a.routes + lane] = weight / (a.normalize != 0 ? fmax(sum, a.least) : 1.0f) * a.scale;
}
template [[host_name("tsg_fe_route_1")]] kernel decltype(tsg_fe_route<1>) tsg_fe_route<1>;
template [[host_name("tsg_fe_route_2")]] kernel decltype(tsg_fe_route<2>) tsg_fe_route<2>;
template [[host_name("tsg_fe_route_4")]] kernel decltype(tsg_fe_route<4>) tsg_fe_route<4>;
template [[host_name("tsg_fe_route_8")]] kernel decltype(tsg_fe_route<8>) tsg_fe_route<8>;

// A row's experts by their weights, added in the router's order.
kernel void tsg_fe_sum(constant TsgFeArgs& a [[buffer(0)]], device const float4* y [[buffer(1)]], device const float* weight [[buffer(2)]],
                       device float4* out [[buffer(3)]], uint2 at [[thread_position_in_grid]])
{
    const ulong width = a.width / 4, first = ulong(at.y) * a.routes;
    float4 s = 0.0f;
    for (uint k = 0; k < a.routes; ++k) s = fma(y[(first + k) * width + at.x], float4(weight[first + k]), s);
    out[ulong(at.y) * width + at.x] = s;
}

// The same sums normed: rms_norm(sum) gain, `unit` the norm's epsilon. One threadgroup of 256 a row.
kernel void tsg_fe_sum_normed(constant TsgFeArgs& a [[buffer(0)]], device const float4* y [[buffer(1)]], device const float* weight [[buffer(2)]],
                              device float4* out [[buffer(3)]], device const packed_float4* gain [[buffer(4)]], threadgroup float* part [[threadgroup(0)]],
                              uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]])
{
    const uint width = a.width / 4;
    const ulong first = ulong(t) * a.routes;
    const auto sum = [&](uint c) {
        float4 s = 0.0f;
        for (uint k = 0; k < a.routes; ++k) s = fma(y[(first + k) * width + c], float4(weight[first + k]), s);
        return s;
    };
    float4 mine = 0.0f;   // (a row of up to 1,024 values is summed once, a longer one's further values again below)
    float squares = 0.0f;
    for (uint c = tid; c < width; c += 256) { const float4 s = sum(c); if (c == tid) mine = s; squares += dot(s, s); }
    squares = simd_sum(squares);
    if (lane == 0) part[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = 0.0f;
#pragma unroll
    for (ushort i = 0; i < 8; ++i) squares += part[i];
    const float by = 1.0f / sqrt(squares / float(a.width) + a.unit);
    for (uint c = tid; c < width; c += 256) out[ulong(t) * width + c] = (c == tid ? mine : sum(c)) * by * float4(gain[c]);
}

#else

constant bool TSG_FE_DIRECT [[function_constant(0)]];   // tsg_fe_one over a step of one row: tile t is its route t, `tiles` its ids

// ---- a weight row's codes

static inline uint tsg_fe_word(device const uchar* p) { return as_type<uint>(ushort2(*(device const packed_ushort2*) p)); }       // at an even address
static inline uint2 tsg_fe_words(device const uchar* p) { return as_type<uint2>(ushort4(*(device const packed_ushort4*) p)); }

// The signs of eight values of which an even number is negative, by the first seven: value e's at bit 15 - (e / 2) mod 2 - .. of a word; a
// shift left by e / 2 brings values e = 0, 2 (4, 6; 1, 3; 5, 7) to the sign bits of two halves. Below, by the eight bits themselves.
static inline uint tsg_fe_signs(uint eight)
{
    // values 0, 2 -> bits 15, 31; 1, 3 -> 14, 30; 4, 6 -> 13, 29; 5, 7 -> 12, 28
    return ((eight & 0x01u) << 15) | ((eight & 0x04u) << 29) | ((eight & 0x02u) << 13) | ((eight & 0x08u) << 27)
         | ((eight & 0x10u) << 9) | ((eight & 0x40u) << 23) | ((eight & 0x20u) << 7) | ((eight & 0x80u) << 21);
}
constant uint kTsgFeSigns[128] = {
#define TSG_FE_S1(b) (((uint(b) & 0x01u) << 15) | ((uint(b) & 0x04u) << 29) | ((uint(b) & 0x02u) << 13) | ((uint(b) & 0x08u) << 27) \
    | ((uint(b) & 0x10u) << 9) | ((uint(b) & 0x40u) << 23) | ((uint(b) & 0x20u) << 7) \
    | (((uint(b) ^ (uint(b) >> 1) ^ (uint(b) >> 2) ^ (uint(b) >> 3) ^ (uint(b) >> 4) ^ (uint(b) >> 5) ^ (uint(b) >> 6)) & 1u) << 28))
#define TSG_FE_S4(b) TSG_FE_S1(b), TSG_FE_S1((b) + 1), TSG_FE_S1((b) + 2), TSG_FE_S1((b) + 3)
#define TSG_FE_S16(b) TSG_FE_S4(b), TSG_FE_S4((b) + 4), TSG_FE_S4((b) + 8), TSG_FE_S4((b) + 12)
    TSG_FE_S16(0), TSG_FE_S16(16), TSG_FE_S16(32), TSG_FE_S16(48), TSG_FE_S16(64), TSG_FE_S16(80), TSG_FE_S16(96), TSG_FE_S16(112)
};

// Eight magnitudes, a byte each, times an integer, with their signs: integers in the bits of halves.
static inline void tsg_fe_eight(uint2 bytes, uint s, uint signs, thread half4& a, thread half4& b)
{
    const half2 e0 = as_type<half2>((bytes.x & 0x00ff00ffu) * s | (signs & 0x80008000u)), o0 = as_type<half2>(((bytes.x >> 8) & 0x00ff00ffu) * s | ((signs << 1) & 0x80008000u));
    const half2 e1 = as_type<half2>((bytes.y & 0x00ff00ffu) * s | ((signs << 2) & 0x80008000u)), o1 = as_type<half2>(((bytes.y >> 8) & 0x00ff00ffu) * s | ((signs << 3) & 0x80008000u));
    a = half4(e0.x, o0.x, e0.y, o0.y);
    b = half4(e1.x, o1.x, e1.y, o1.y);
}

// What a format gives:
//   TSG_FE_BYTES   bytes a block of 256 weights; TSG_FE_D where its F16 scale lies (none: -1); TSG_FE_ONE what an integer code is of the scale, times 2^24
//   TsgFeGroup     the bytes behind the eight weights o of a group of 32: tsg_fe_group(block, group, o), one load for every o with the same
//                  o % TSG_FE_PARTS (1 unless said)
//   tsg_fe_step    the integer that the eight weights o of a group have in common (Q3_K: plus 32)
//   tsg_fe_codes   those eight by `s`: integers in the bits of halves
//   tsg_fe_offset  what each of the eight has besides its code, of the scale (IQ1_S, Q2_K); in the codes already where TSG_FE_WHOLE
#if TSG_FE_FMT == 16   // IQ2_XXS: 8 bytes a group, four grid rows and four times seven signs with a 4-bit scale
constant constexpr int TSG_FE_BYTES = 66, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p21f;
struct TsgFeGroup { uint2 q; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort) { return { tsg_fe_words(u + 2 + 8 * j) }; }
static inline uint tsg_fe_step(TsgFeGroup g, ushort) { return 2 * (g.q.y >> 28) + 1; }
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint s, thread half4& a, thread half4& b)
{
    tsg_fe_eight(((constant uint2*) iq2xxs_grid)[(g.q.x >> (8 * o)) & 255], s, kTsgFeSigns[(g.q.y >> (7 * o)) & 127], a, b);
}
#elif TSG_FE_FMT == 17   // IQ2_XS: 16 bits for eight weights (9 of a grid row, 7 of signs), a 4-bit scale for sixteen
constant constexpr int TSG_FE_BYTES = 74, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p21f;
struct TsgFeGroup { uint2 q; uint s; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort) { return { tsg_fe_words(u + 2 + 8 * j), u[66 + j] }; }
static inline uint tsg_fe_step(TsgFeGroup g, ushort o) { return 2 * ((g.s >> (4 * (o >> 1))) & 15) + 1; }
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint s, thread half4& a, thread half4& b)
{
    const uint c = (g.q[o >> 1] >> (16 * (o & 1))) & 0xffff;
    tsg_fe_eight(((constant uint2*) iq2xs_grid)[c & 511], s, kTsgFeSigns[c >> 9], a, b);
}
#elif TSG_FE_FMT == 22   // IQ2_S: 10 bits of a grid row and 8 signs for eight weights, a 4-bit scale for sixteen
constant constexpr int TSG_FE_BYTES = 82, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p21f;
struct TsgFeGroup { uint q, signs; ushort high, s; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort) { return { tsg_fe_word(u + 2 + 4 * j), tsg_fe_word(u + 34 + 4 * j), u[66 + j], u[74 + j] }; }
static inline uint tsg_fe_step(TsgFeGroup g, ushort o) { return 2 * ((uint(g.s) >> (4 * (o >> 1))) & 15) + 1; }
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint s, thread half4& a, thread half4& b)
{
    const uint row = ((g.q >> (8 * o)) & 255) | (((uint(g.high) >> (2 * o)) & 3) << 8);
    tsg_fe_eight(((constant uint2*) iq2s_grid)[row], s, tsg_fe_signs((g.signs >> (8 * o)) & 255), a, b);
}
#elif TSG_FE_FMT == 19   // IQ1_S: 11 bits of a grid row of {-1, 0, 1} for eight weights, and a 3-bit scale with an offset of an eighth for 32
#define TSG_FE_OFFSET 1
constant constexpr int TSG_FE_BYTES = 50, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p21f;   // the codes are eighths
struct TsgFeGroup { uint q, high; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort) { return { tsg_fe_word(u + 2 + 4 * j), *(device const ushort*) (u + 34 + 2 * j) }; }
static inline uint tsg_fe_step(TsgFeGroup g, ushort) { return 2 * ((g.high >> 12) & 7) + 1; }
static inline half tsg_fe_offset(TsgFeGroup g) { return g.high & 0x8000 ? -9.0h : -7.0h; }   // 8 (code - 1) -+ 1
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint s, thread half4& a, thread half4& b)
{
    // A grid word holds values e of the first four in its bytes' low nibbles and of the last four in the high ones: 0, 1 or 2.
    const uint w = iq1s_grid_gpu[((g.q >> (8 * o)) & 255) | (((g.high >> (3 * o)) & 7) << 8)];
    const uint s8 = 8 * s;
    const half2 e0 = as_type<half2>((w & 0x00030003u) * s8), o0 = as_type<half2>(((w >> 8) & 0x00030003u) * s8);
    const half2 e1 = as_type<half2>(((w >> 4) & 0x00030003u) * s8), o1 = as_type<half2>(((w >> 12) & 0x00030003u) * s8);
    a = half4(e0.x, o0.x, e0.y, o0.y);
    b = half4(e1.x, o1.x, e1.y, o1.y);
}
#elif TSG_FE_FMT == 18   // IQ3_XXS: 8 bits of a grid row for four weights; for 32 four times seven signs with a 4-bit scale
constant constexpr int TSG_FE_BYTES = 98, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p22f;
struct TsgFeGroup { uint2 q; uint signs; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort) { return { tsg_fe_words(u + 2 + 8 * j), tsg_fe_word(u + 66 + 4 * j) }; }
static inline uint tsg_fe_step(TsgFeGroup g, ushort) { return 2 * (g.signs >> 28) + 1; }
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint s, thread half4& a, thread half4& b)
{
    const uint two = g.q[o >> 1] >> (16 * (o & 1));
    tsg_fe_eight(uint2(iq3xxs_grid[two & 255], iq3xxs_grid[(two >> 8) & 255]), s, kTsgFeSigns[(g.signs >> (7 * o)) & 127], a, b);
}
#elif TSG_FE_FMT == 21   // IQ3_S: 9 bits of a grid row for four weights, 8 signs for eight, a 4-bit scale for 32
constant constexpr int TSG_FE_BYTES = 110, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p24f;
struct TsgFeGroup { uint2 q; uint signs; ushort high, s; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort)
{
    return { tsg_fe_words(u + 2 + 8 * j), tsg_fe_word(u + 74 + 4 * j), u[66 + j], ushort((u[106 + j / 2] >> (4 * (j & 1))) & 15) };
}
static inline uint tsg_fe_step(TsgFeGroup g, ushort) { return 2 * uint(g.s) + 1; }
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint s, thread half4& a, thread half4& b)
{
    const uint two = g.q[o >> 1] >> (16 * (o & 1)), high = uint(g.high) >> (2 * o);
    tsg_fe_eight(uint2(iq3s_grid[(two & 255) | ((high & 1) << 8)], iq3s_grid[((two >> 8) & 255) | ((high & 2) << 7)]), s, tsg_fe_signs((g.signs >> (8 * o)) & 255), a, b);
}
#elif TSG_FE_FMT == 11   // Q3_K: d scale (q - 4), q's low two bits in 64 bytes, its high bit in 32, a signed 6-bit scale for sixteen
constant constexpr int TSG_FE_BYTES = 110, TSG_FE_D = 108;
constant constexpr float TSG_FE_ONE = 0x1p24f;
#define TSG_FE_PARTS 4
struct TsgFeGroup { uint2 low, high; uint s; ushort j; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort o)
{
    // Scales k = 2 j and 2 j + 1 of sixteen: four low bits in byte k % 8 (its high nibble from the eighth on), two high bits in byte 8 + k % 4.
    const ushort k = 2 * j;
    const uint low = uint(*(device const ushort*) (u + 96 + (k & 7))) >> (4 * (k >> 3)), top = uint(*(device const ushort*) (u + 104 + (k & 3))) >> (2 * (k >> 2));
    return { tsg_fe_words(u + 32 + 32 * (j >> 2) + 8 * o), tsg_fe_words(u + 8 * o), (low & 0x0f0f) | ((top & 0x0303) << 4), j };
}
static inline uint tsg_fe_step(TsgFeGroup g, ushort o) { return (g.s >> (8 * (o >> 1))) & 63; }
static inline void tsg_fe_codes(TsgFeGroup g, ushort, uint s, thread half4& a, thread half4& b)
{
    const uint2 q = ((g.low >> (2 * (g.j & 3))) & 0x03030303u) | (((g.high >> g.j) & 0x01010101u) << 2);
    const half k = half(int(s) - 32) * 0x1p-24h;   // an integer below 128 in magnitude after the product
    a = (half4(as_type<uchar4>(q.x)) - 4.0h) * k;
    b = (half4(as_type<uchar4>(q.y)) - 4.0h) * k;
}
#elif TSG_FE_FMT == 10   // Q2_K: d scale q - dmin min, 4-bit scales and mins for sixteen: tsg_fe_one alone, a tile would need the mins' sums
#define TSG_FE_ONLY_ONE 1
constant constexpr int TSG_FE_BYTES = 84, TSG_FE_D = 80;
constant constexpr float TSG_FE_ONE = 0x1p24f;
#elif TSG_FE_FMT == 12 || TSG_FE_FMT == 13   // Q4_K, Q5_K: d scale q - dmin min, 6-bit scales and mins for 32; the groups 2 k and 2 k + 1 share bytes
#define TSG_FE_MINS 1    // for tsg_fe_tile alone: ggml-metal's kernels read these matrices at the memory's speed for one row
constant constexpr int TSG_FE_BYTES = TSG_FE_FMT == 12 ? 144 : 176, TSG_FE_D = 0;
constant constexpr float TSG_FE_ONE = 0x1p24f;
struct TsgFeHead { uint2 scales, fifth; };   // of a block: its eight scales a byte each, and for the eight weights o of a group the fifth bits, bit g of a byte group g's
static inline TsgFeHead tsg_fe_head(device const uchar* u, ushort o)
{
    const uint3 h = uint3(*(device const packed_uint3*) (u + 4));
    return { uint2(h.x & 0x3f3f3f3fu, (h.z & 0x0f0f0f0fu) | ((h.x >> 2) & 0x30303030u)), TSG_FE_FMT == 13 ? *(device const uint2*) (u + 16 + 8 * o) : uint2(0u) };
}
static inline uint2 tsg_fe_two(device const uchar* u, ushort g0, ushort o) { return *(device const uint2*) (u + (TSG_FE_FMT == 13 ? 48 : 16) + 16 * g0 + 8 * o); }
static inline void tsg_fe_codes(TsgFeHead head, uint2 two, ushort g, thread half4& a, thread half4& b)
{
    const uint s = (head.scales[g >> 2] >> (8 * (g & 3))) & 0xffu, h = 4 * (g & 1);
    uint2 even = (two >> h) & 0x000f000fu, odd = (two >> (8 + h)) & 0x000f000fu;
    if (TSG_FE_FMT == 13) { const uint2 bit = head.fifth >> g; even |= (bit & 0x00010001u) << 4; odd |= (bit >> 4) & 0x00100010u; }
    const half4 e = as_type<half4>(even * s), r = as_type<half4>(odd * s);   // 31 times 63 at most
    a = half4(e.x, r.x, e.y, r.y);
    b = half4(e.z, r.z, e.w, r.w);
}
#elif TSG_FE_FMT == 14   // Q6_K: d scale (q - 32), q's low four bits in 128 bytes, its high two in 64, a signed 8-bit scale for sixteen: a tile of its own
constant constexpr int TSG_FE_BYTES = 210, TSG_FE_D = 208;
constant constexpr float TSG_FE_ONE = 0x1p24f;
#elif TSG_FE_FMT == 39   // MXFP4: blocks of 32, an exponent byte and an E2M1 code a weight, i and 16 + i sharing a byte
#define TSG_FE_VALUES 1  // the codes are the weights themselves
constant constexpr int TSG_FE_BYTES = 136, TSG_FE_D = -1;
constant constexpr float TSG_FE_ONE = 1.0f;
#define TSG_FE_PARTS 2
struct TsgFeGroup { uint q[2]; uint e; };
static inline TsgFeGroup tsg_fe_group(device const uchar* u, ushort j, ushort o)
{
    device const uchar* p = u + 17 * j;
    return { { as_type<uint>(uchar4(*(device const packed_uchar4*) (p + 1 + 8 * (o & 1)))), as_type<uint>(uchar4(*(device const packed_uchar4*) (p + 5 + 8 * (o & 1)))) }, p[0] };
}
static inline uint tsg_fe_step(TsgFeGroup g, ushort) { return g.e; }
static inline half4 tsg_fe_e2m1(uint codes, float s)
{
    // An exponent and mantissa in the lowest places of a half's are the value times 2^-14, the subnormal one too.
    const half2 a = as_type<half2>(((codes & 0x00070007u) << 9) | ((codes & 0x00080008u) << 12));
    const uint odd = codes >> 8;
    const half2 b = as_type<half2>(((odd & 0x00070007u) << 9) | ((odd & 0x00080008u) << 12));
    return half4(float4(a.x, b.x, a.y, b.y) * s);
}
static inline void tsg_fe_codes(TsgFeGroup g, ushort o, uint e, thread half4& a, thread half4& b)
{
    const uint shift = 4 * (o >> 1);   // the low nibbles are inputs 0 .. 15
    const float s = as_type<float>(min(e + 14, 254u) << 23);   // 2^(e - 127), and the 2^14 above
    a = tsg_fe_e2m1((g.q[0] >> shift) & 0x0f0f0f0fu, s);
    b = tsg_fe_e2m1((g.q[1] >> shift) & 0x0f0f0f0fu, s);
}
#endif

#ifndef TSG_FE_PARTS
#define TSG_FE_PARTS 1
#endif

#if defined(TSG_FE_VALUES)
static inline float tsg_fe_scale(device const uchar*) { return 1.0f; }
#else
static inline float tsg_fe_scale(device const uchar* u) { return float(*(device const half*) (u + TSG_FE_D)) * TSG_FE_ONE; }
#endif

// relu(limit tanh(u / limit))^2
static inline float4 tsg_fe_activation(float4 u, float limit)
{
    const float4 t = limit * precise::tanh(clamp(u / limit, 0.0f, 16.0f));
    return t * t;
}

#if !defined(TSG_FE_MINS) && TSG_FE_FMT != 14
constant constexpr uint TSG_FE_G = TSG_FE_K / 32;   // groups a weight row

// ---- one row: tile tg.y, weight rows tg.x * TSG_FE_N on

// What a lane loads of a weight row's block for its 32 inputs, where those lie (four from tsg_fe_input(g, i) on, i < 8), and their product
// with the weights; `part`: sums of the lane's inputs, by sixteen (Q2_K and Q3_K: by eight).
#if TSG_FE_FMT == 10 || TSG_FE_FMT == 11
// The inputs whose codes share eight bytes: 8 o + 32 k + i of a half h of a block, k < 4, i < 8. Each k has a scale of its own.
struct TsgFeRow { uint2 low, high; uint4 step, mins; float d, dm; ushort h; };
static inline uint tsg_fe_input(uint g, ushort i) { return (g / 8) * 256 + ((g >> 2) & 1) * 128 + (g & 3) * 8 + (i >> 1) * 32 + (i & 1) * 4; }
static inline TsgFeRow tsg_fe_row(device const uchar* u, ushort g)
{
    TsgFeRow r;
    const ushort o = g & 3, h = g >> 2, half16 = o >> 1;   // scales 8 h + 2 k + o / 2
    r.h = h;
    r.d = float(*(device const half*) (u + TSG_FE_D)) * TSG_FE_ONE;
#if TSG_FE_FMT == 10
    r.low = tsg_fe_words(u + 16 + 32 * h + 8 * o);
    r.high = 0u;
    const uint2 w = tsg_fe_words(u + 8 * h) >> (8 * half16);
    const uint4 k = uint4(w.x, w.x >> 16, w.y, w.y >> 16);
    r.step = k & 15u;
    r.mins = (k >> 4) & 15u;
    r.dm = float(*(device const half*) (u + 82));
#else
    r.low = tsg_fe_words(u + 32 + 32 * h + 8 * o);
    r.high = tsg_fe_words(u + 8 * o);
    const uint2 w = tsg_fe_words(u + 96) >> (8 * half16 + 4 * h);
    const uint t = tsg_fe_word(u + 104) >> (8 * half16 + 4 * h);   // two bits each: (2 k + o / 2) % 4 the byte, 2 h + k / 2 the place
    r.step = (uint4(w.x, w.x >> 16, w.y, w.y >> 16) & 15u) | ((uint4(t, t >> 16, t >> 2, t >> 18) & 3u) << 4);
    r.mins = 0u;
    r.dm = 0.0f;
#endif
    return r;
}
static inline float tsg_fe_dot(TsgFeRow r, thread const float4 (&v)[8], float4 part)
{
    float4 q;
#pragma unroll
    for (ushort k = 0; k < 4; ++k)
    {
        uint2 c = (r.low >> (2 * k)) & 0x03030303u;
        if (TSG_FE_FMT == 11) c |= ((r.high >> (4 * r.h + k)) & 0x01010101u) << 2;
        half4 a0, a1;
        tsg_fe_eight(c, 1u, 0u, a0, a1);
        const float4 s = fma(float4(a0), v[2 * k], float4(a1) * v[2 * k + 1]);
        q[k] = s.x + s.y + s.z + s.w;
    }
#if TSG_FE_FMT == 10
    return dot(q, float4(r.step)) * r.d - dot(part, float4(r.mins)) * r.dm;
#else
    return dot(q - part * 0x1p-22f, float4(r.step) - 32.0f) * r.d;   // q - 4
#endif
}
#else
struct TsgFeRow { TsgFeGroup g[TSG_FE_PARTS]; float d; };
static inline uint tsg_fe_input(uint g, ushort i) { return g * 32 + 4 * i; }
static inline TsgFeRow tsg_fe_row(device const uchar* u, ushort g)
{
    TsgFeRow r;
#pragma unroll
    for (ushort o = 0; o < TSG_FE_PARTS; ++o) r.g[o] = tsg_fe_group(u, g, o);
    r.d = tsg_fe_scale(u);
    return r;
}
static inline float tsg_fe_dot(TsgFeRow r, thread const float4 (&v)[8], float4 part)
{
    float4 s[2] = { float4(0.0f), float4(0.0f) };   // by sixteen inputs
#pragma unroll
    for (ushort o = 0; o < 4; ++o)
    {
        const TsgFeGroup g = r.g[o % TSG_FE_PARTS];
        half4 a0, a1;
#ifdef TSG_FE_VALUES
        tsg_fe_codes(g, o, tsg_fe_step(g, o), a0, a1);
#else
        tsg_fe_codes(g, o, 1u, a0, a1);
#endif
        s[o >> 1] = fma(float4(a0), v[2 * o], s[o >> 1]);
        s[o >> 1] = fma(float4(a1), v[2 * o + 1], s[o >> 1]);
    }
    float2 q = float2(s[0].x + s[0].y + s[0].z + s[0].w, s[1].x + s[1].y + s[1].z + s[1].w);
#ifdef TSG_FE_OFFSET
    q += (part.xy + part.zw) * (float(tsg_fe_offset(r.g[0])) * 0x1p-24f);
#endif
#ifdef TSG_FE_VALUES
    return q.x + q.y;
#else
    return dot(q, float2(tsg_fe_step(r.g[0], 0), tsg_fe_step(r.g[0], 2))) * r.d;
#endif
}
#endif

// The threadgroup's lanes hold the 32 inputs of TSG_FE_B weight rows' groups at a time, one each, and walk down the expert by TSG_FE_B: lane p has group
// p % G of the (p / G)-th. A simdgroup's lanes belong to one or two of them.
constant constexpr uint TSG_FE_B = 32 * TSG_FE_S >= TSG_FE_G ? 32 * TSG_FE_S / TSG_FE_G : 1, TSG_FE_AHEAD = 4;

kernel void tsg_fe_one(constant TsgFeArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const uchar* w [[buffer(2)]],
                       device const uchar* tiles [[buffer(4)]], device float* out [[buffer(5)]], threadgroup float* parts [[threadgroup(0)]],
                       uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    uint expert, pair;
    if (TSG_FE_DIRECT) { expert = uint(((device const int*) tiles)[tg.y]); pair = tg.y; }
    else { device const TsgFeTile* t = (device const TsgFeTile*) tiles + tg.y; expert = t->expert; pair = t->pair[0]; }
    const uint p = sg * 32 + lane, group = p % TSG_FE_G, mine = p / TSG_FE_G;
    const uint c0 = sg * 32 / TSG_FE_G, c1 = (sg * 32 + 31) / TSG_FE_G;
    float4 v[8], part;
    device const float* in = x + ulong(pair / a.routes) * a.K;
#pragma unroll
    for (ushort i = 0; i < 8; ++i) v[i] = float4(*(device const packed_float4*)(in + tsg_fe_input(group, i)));
#pragma unroll
    for (ushort i = 0; i < 4; ++i) part[TSG_FE_FMT == 10 || TSG_FE_FMT == 11 ? i : (i >> 1) | ((i & 1) << 1)] = dot(v[2 * i] + v[2 * i + 1], float4(1.0f));
    device const uchar* w0 = w + ulong(expert) * a.expert_bytes + ulong(tg.x * TSG_FE_N + mine) * a.row_bytes + (group / 8) * TSG_FE_BYTES;
    const bool low = mine == c0;
    for (uint c = 0; c < TSG_FE_N / TSG_FE_B; c += TSG_FE_AHEAD)
    {
        TsgFeRow r[TSG_FE_AHEAD];
#pragma unroll
        for (ushort u = 0; u < TSG_FE_AHEAD; ++u) r[u] = tsg_fe_row(w0 + (c + u) * (TSG_FE_B * a.row_bytes), group % 8);
#pragma unroll
        for (ushort u = 0; u < TSG_FE_AHEAD; ++u)
        {
            const float q = tsg_fe_dot(r[u], v, part);
            const float2 sum = c0 == c1 ? float2(simd_sum(q), 0.0f) : simd_sum(select(float2(0.0f, q), float2(q, 0.0f), low));
            if (lane == 0)
            {
                threadgroup float* at = parts + (c + u) * TSG_FE_B * TSG_FE_S + sg;
                at[c0 * TSG_FE_S] = sum.x;
                if (c0 != c1) at[c1 * TSG_FE_S] = sum.y;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = p; c < TSG_FE_N / 4; c += 32 * TSG_FE_S)
    {
        float4 s = 0.0f;
#pragma unroll
        for (ushort i = 0; i < 4; ++i)
        {
            const uint n = 4 * c + i, b = n % TSG_FE_B;
            for (uint q = b * TSG_FE_G / 32; q <= ((b + 1) * TSG_FE_G - 1) / 32; ++q) s[i] += parts[n * TSG_FE_S + q];
        }
#if TSG_FE_USE == 1
        s = tsg_fe_activation(s, a.limit);
#endif
        *(device packed_float4*)(out + ulong(pair) * a.N + tg.x * TSG_FE_N + 4 * c) = packed_float4(s);
    }
}

#endif

// ---- up to eight rows: tile tg.y, or the rows of a dense product; weight rows 32 tg.x on

#if TSG_FE_FMT == 14

// The same of a dense Q6_K matrix. A weight takes thirteen bits with its scale, two more than a half holds: a product sums the codes of 32 inputs, those
// of its first sixteen into one set of rows and of the other sixteen into a second (kTsgFeTwoSums), and each sum takes its scale afterwards.
kernel void tsg_fe_tile(constant TsgFeArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const uchar* w [[buffer(2)]],
                        device float* out [[buffer(5)]], threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const ushort2 at = tsg_fe_lane(lane);
    const ushort in = at.x, o = in / 4, mine = in >= 8 ? 16 : 0;   // the eight inputs of 32 this lane has, 2 in .., and the set of rows they go to
    const uint pair = at.y;
    const bool live = pair < a.rows;
    device const float* row = x + (live ? ulong(pair) * a.width : 0);
    device const uchar* w0 = w + ulong(tg.x * 32) * a.row_bytes;
    matmul2d<kTsgFeTwoSums, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
#pragma unroll
    for (ushort i = 0; i < 16; ++i) l[16 - mine + i] = 0.0h;
    float4 sum[2] = { float4(0.0f), float4(0.0f) };
    for (uint b = sg; b < TSG_FE_K / 256; b += TSG_FE_S)
    {
        device const uchar* u = w0 + b * TSG_FE_BYTES;
        char4 scale[2][4][4];   // [columns of four][column][scales of four]
        float4 d[2];
#pragma unroll
        for (ushort c = 0; c < 2; ++c)
#pragma unroll
            for (ushort i = 0; i < 4; ++i)
            {
                device const uchar* q = u + ulong(16 * c + in + i) * a.row_bytes + 192;
                const uint2 s0 = tsg_fe_words(q), s1 = tsg_fe_words(q + 8);
                scale[c][i][0] = as_type<char4>(s0.x); scale[c][i][1] = as_type<char4>(s0.y); scale[c][i][2] = as_type<char4>(s1.x); scale[c][i][3] = as_type<char4>(s1.y);
                d[c][i] = float(*(device const half*) (q + 16));
            }
        float4 total[2] = { float4(0.0f), float4(0.0f) };
        for (ushort h = 0; h < 2; ++h)   // the halves of a block, whose high bits lie together
        {
            uint2 low[2][4], high[4];
#pragma unroll
            for (ushort j = 0; j < 4; ++j)
            {
                device const uchar* q = u + ulong(at.y + 8 * j) * a.row_bytes;
                low[0][j] = tsg_fe_words(q + 64 * h + 8 * o);
                low[1][j] = tsg_fe_words(q + 64 * h + 32 + 8 * o);
                high[j] = tsg_fe_words(q + 128 + 32 * h + 8 * o);
            }
#pragma unroll
            for (ushort k = 0; k < 4; ++k)
            {
                const uint i0 = b * 256 + h * 128 + k * 32 + 2 * in;
                half4 a0 = 0.0h, a1 = 0.0h, z0 = 0.0h, z1 = 0.0h;
                float group = 0.0f;
                if (live)
                {
                    const float4 x0 = float4(*(device const packed_float4*)(row + i0)) * a.unit, x1 = float4(*(device const packed_float4*)(row + i0 + 4)) * a.unit, both = x0 + x1;
                    a0 = half4(x0); a1 = half4(x1); z0 = half4((x0 - float4(a0)) * TSG_FE_REST); z1 = half4((x1 - float4(a1)) * TSG_FE_REST);
                    group = both.x + both.y + both.z + both.w;
                }
#pragma unroll
                for (ushort i = 0; i < 4; ++i) { l[mine + i] = a0[i]; l[mine + 4 + i] = z0[i]; l[mine + 8 + i] = a1[i]; l[mine + 12 + i] = z1[i]; }
#pragma unroll
                for (ushort j = 0; j < 4; ++j)
                {
                    const uint2 four = low[k & 1][j] >> (4 * (k >> 1)), two = high[j] >> (2 * k);
                    const half4 e = as_type<half4>((four & 0x000f000fu) | ((two & 0x00030003u) << 4)), f = as_type<half4>(((four >> 8) & 0x000f000fu) | ((two >> 4) & 0x00300030u));
                    r[4 * j] = e.x; r[4 * j + 1] = f.x; r[4 * j + 2] = e.y; r[4 * j + 3] = f.y;
                    r[16 + 4 * j] = e.z; r[17 + 4 * j] = f.z; r[18 + 4 * j] = e.w; r[19 + 4 * j] = f.w;
                }
                op.run(l, r, v);
                // The codes are 32 more than what they stand for: that often each sixteen inputs' sum goes back.
                group += simd_shuffle_xor(group, ushort(1));
                const float beside = simd_shuffle_xor(group, ushort(8));
                const float2 less = (mine != 0 ? float2(beside, group) : float2(group, beside)) * (32.0f * 0x1p-24f);
                const ushort g = h * 2 + k / 2, s = 2 * (k & 1);
#pragma unroll
                for (ushort c = 0; c < 2; ++c)
                {
                    const auto product = [&](ushort from) {
                        return fma(float4(v[from + 4], v[from + 5], v[from + 6], v[from + 7]), 1.0f / TSG_FE_REST, float4(v[from], v[from + 1], v[from + 2], v[from + 3]));
                    };
                    const float4 s0 = float4(scale[c][0][g][s], scale[c][1][g][s], scale[c][2][g][s], scale[c][3][g][s]);
                    const float4 s1 = float4(scale[c][0][g][s + 1], scale[c][1][g][s + 1], scale[c][2][g][s + 1], scale[c][3][g][s + 1]);
                    total[c] += (product(8 * c) - less.x) * s0 + (product(16 + 8 * c) - less.y) * s1;
                }
            }
        }
        sum[0] += total[0] * d[0];
        sum[1] += total[1] * d[1];
    }
    parts[(sg * 2) * 32 + lane] = sum[0];
    parts[(sg * 2 + 1) * 32 + lane] = sum[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) return;
    for (ushort c = sg; c < 2; c += TSG_FE_S)
    {
        float4 s = 0.0f;
        for (ushort q = 0; q < TSG_FE_S; ++q) s += parts[(q * 2 + c) * 32 + lane];
        s *= TSG_FE_ONE / a.unit;
        if (a.limit > 0.0f) s = tsg_fe_activation(s, a.limit);
        *(device packed_float4*)(out + ulong(pair) * a.N + tg.x * 32 + in + 16 * c) = packed_float4(s);
    }
}

#elif !defined(TSG_FE_ONLY_ONE)
kernel void tsg_fe_tile(constant TsgFeArgs& a [[buffer(0)]], device const float* x [[buffer(1)]], device const uchar* w [[buffer(2)]],
                        device const float* unit [[buffer(3)]], device const TsgFeTile* tiles [[buffer(4)]], device float* out [[buffer(5)]],
                        threadgroup float4* parts [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]])
{
    const ushort2 at = tsg_fe_lane(lane);
    const ushort in = at.x, o = in / 4;   // the eight inputs of a group this lane has: 2 in ..
#if TSG_FE_USE == 2
    const uint pair = at.y, expert = 0;
    const bool live = pair < a.rows;
    device const float* row = x + (live ? ulong(pair) * a.width : 0);   // past the last row the first one's values, times zero
    const float up = live ? a.unit : 0.0f, back = 1.0f / a.unit;
#else
    device const TsgFeTile& t = tiles[tg.y];
    const bool live = at.y < t.rows;
    const uint pair = t.pair[live ? at.y : 0], expert = t.expert;
#endif
#if TSG_FE_USE == 1
    device const float* row = x + ulong(pair / a.routes) * a.K;
    const float up = live ? unit[pair / a.routes] : 0.0f, back = live ? 1.0f / up : 0.0f;
#elif TSG_FE_USE == 0
    device const half* row = (device const half*) (x + ulong(pair) * a.K);   // what the values round to, then what that leaves over
    const float back = live ? 1.0f / tsg_fe_inner_unit(a.limit) : 0.0f;
#endif
    device const uchar* w0 = w + ulong(expert) * a.expert_bytes + ulong(tg.x * 32) * a.row_bytes;
    matmul2d<kTsgFeProduct, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto v = op.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    float4 sum[2] = { float4(0.0f), float4(0.0f) };
    for (uint b = sg; b < TSG_FE_K / 256; b += TSG_FE_S)
    {
        device const uchar* u = w0 + b * TSG_FE_BYTES;
#pragma unroll
        for (ushort i = 0; i < 16; ++i) v[i] = 0.0f;
#ifdef TSG_FE_MINS
        TsgFeHead head[4];
#pragma unroll
        for (ushort j = 0; j < 4; ++j) head[j] = tsg_fe_head(u + ulong(at.y + 8 * j) * a.row_bytes, o);
        float4 group[2];   // the sums of this row's inputs over each group
#endif
        for (ushort g0 = 0; g0 < 8; g0 += 2)
        {
#ifdef TSG_FE_MINS
            uint2 two[4];
#pragma unroll
            for (ushort j = 0; j < 4; ++j) two[j] = tsg_fe_two(u + ulong(at.y + 8 * j) * a.row_bytes, g0, o);
#else
            TsgFeGroup g[2][4];
#pragma unroll
            for (ushort h = 0; h < 2; ++h)
#pragma unroll
                for (ushort j = 0; j < 4; ++j) g[h][j] = tsg_fe_group(u + ulong(at.y + 8 * j) * a.row_bytes, g0 + h, o);
#endif
#pragma unroll
            for (ushort h = 0; h < 2; ++h)
            {
                const uint i0 = b * 256 + (g0 + h) * 32 + 2 * in;
                half4 a0 = 0.0h, a1 = 0.0h, z0 = 0.0h, z1 = 0.0h;
#ifdef TSG_FE_MINS
                group[g0 >> 2][(g0 & 2) + h] = 0.0f;
#endif
                if (live || (TSG_FE_USE == 2 && TSG_FE_FMT == 12))   // (a dead row's inputs are times zero: a tenth less time without the branch for Q4_K, 3% more for Q5_K)
                {
#if TSG_FE_USE != 0
                    const float4 x0 = float4(*(device const packed_float4*)(row + i0)) * up, x1 = float4(*(device const packed_float4*)(row + i0 + 4)) * up;
                    a0 = half4(x0); a1 = half4(x1); z0 = half4((x0 - float4(a0)) * TSG_FE_REST); z1 = half4((x1 - float4(a1)) * TSG_FE_REST);
#ifdef TSG_FE_MINS
                    const float4 both = x0 + x1;
                    group[g0 >> 2][(g0 & 2) + h] = both.x + both.y + both.z + both.w;
#endif
#else
                    a0 = *(device const half4*)(row + i0); a1 = *(device const half4*)(row + i0 + 4);
                    z0 = *(device const half4*)(row + a.K + i0); z1 = *(device const half4*)(row + a.K + i0 + 4);
#endif
                }
#pragma unroll
                for (ushort i = 0; i < 4; ++i) { l[i] = a0[i]; l[4 + i] = z0[i]; l[8 + i] = a1[i]; l[12 + i] = z1[i]; }
#pragma unroll
                for (ushort j = 0; j < 4; ++j)
                {
                    half4 w0, w1;
#ifdef TSG_FE_MINS
                    tsg_fe_codes(head[j], two[j], g0 + h, w0, w1);
#else
                    const uint s = tsg_fe_step(g[h][j], o);
                    tsg_fe_codes(g[h][j], o, s, w0, w1);
#endif
#ifdef TSG_FE_OFFSET
                    const half off = tsg_fe_offset(g[h][j]) * half(s) * 0x1p-24h;
                    w0 += off; w1 += off;
#endif
#pragma unroll
                    for (ushort i = 0; i < 4; ++i) { r[4 * j + i] = w0[i]; r[16 + 4 * j + i] = w1[i]; }
                }
                op.run(l, r, v);
            }
        }
#ifdef TSG_FE_MINS
#pragma unroll
        for (ushort k = 0; k < 2; ++k)   // the lanes of a row differ in bits 0 and 3
        {
            group[k] += simd_shuffle_xor(group[k], ushort(1));
            group[k] += simd_shuffle_xor(group[k], ushort(8));
        }
#endif
#pragma unroll
        for (ushort c = 0; c < 2; ++c)
        {
            float4 d;
#pragma unroll
            for (ushort i = 0; i < 4; ++i)
            {
                device const uchar* q = u + ulong(16 * c + in + i) * a.row_bytes;
#ifdef TSG_FE_MINS
                const uint4 h = uint4(*(device const packed_uint4*) q);   // d and dmin, then the scales and the mins
                const half2 both = as_type<half2>(h.x);
                const uint m0 = h.z & 0x3f3f3f3fu, m1 = ((h.w >> 4) & 0x0f0f0f0fu) | ((h.z >> 2) & 0x30303030u);
                sum[c][i] -= (dot(float4(as_type<uchar4>(m0)), group[0]) + dot(float4(as_type<uchar4>(m1)), group[1])) * float(both.y);
                d[i] = float(both.x) * TSG_FE_ONE;
#else
                d[i] = tsg_fe_scale(q);
#endif
            }
            sum[c] += fma(float4(v[8 * c + 4], v[8 * c + 5], v[8 * c + 6], v[8 * c + 7]), 1.0f / TSG_FE_REST, float4(v[8 * c], v[8 * c + 1], v[8 * c + 2], v[8 * c + 3])) * d;
        }
    }
    parts[(sg * 2) * 32 + lane] = sum[0];
    parts[(sg * 2 + 1) * 32 + lane] = sum[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live) return;
    for (ushort c = sg; c < 2; c += TSG_FE_S)
    {
        float4 s = 0.0f;
        for (ushort q = 0; q < TSG_FE_S; ++q) s += parts[(q * 2 + c) * 32 + lane];
        s *= back;
        const uint n = tg.x * 32 + in + 16 * c;
#if TSG_FE_USE == 1
        s = tsg_fe_activation(s, a.limit) * tsg_fe_inner_unit(a.limit);
        const half4 high = half4(s);
        device half* to = (device half*) (out + ulong(pair) * a.N);
        *(device half4*)(to + n) = high;
        *(device half4*)(to + a.N + n) = half4((s - float4(high)) * TSG_FE_REST);
#else
#if TSG_FE_USE == 2
        if (a.limit > 0.0f) s = tsg_fe_activation(s, a.limit);   // the activation behind a feed-forward's first matrix
#endif
        *(device packed_float4*)(out + ulong(pair) * a.N + n) = packed_float4(s);
#endif
    }
}
#endif

#endif
