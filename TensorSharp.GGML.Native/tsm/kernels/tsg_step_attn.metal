// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The attention of a step of few rows, every sequence's at once (tsg_metal_step_attn.h): from the packed projections to the gated
// output, over caches of halves that each sequence keeps for itself. Three dispatches: the rows' queries and keys normed and turned,
// the keys and values stored in their cells; the rows against the cached cells, in shares of cells; the shares put together.
// A fourth kernel keeps the pooled keys that a layer with an index of its blocks selects them by.

struct TsgStepAttnArgs
{
    uint rows, heads, kv_heads;     // the step's rows and a row's heads
    uint ld_q, ld_k, ld_v, ld_g;    // floats between two rows of the queries, keys, values and gates
    uint head;                      // floats between two query heads, and between two gates
    uint gated;                     // 0: the output as it is
    uint turned;                    // the columns the rotary turns: pairs of a column and the one half as many further on
    float eps, base, freq, amp;
    float scale;                    // of the scores
    uint share;                     // the cells of a share, a multiple of 32
};
struct TsgStepAttnLane { ulong k, v, cells; uint first, rows, capacity, pad; };   // a sequence: its caches, its rows' cells, its rows in the step
struct TsgStepAttnTile { ushort lane, first, rows, pad; };                       // rows of the step that go over their sequence's cells together

// Four neighbouring columns from 4 * i of a normed head, turned at `position`; `o` are those they pair with.
static inline float4 tsg_step_attn_turn(float4 z, float4 o, uint i, float position, uint turned, float base, float freq, float amp)
{
    const uint pairs = turned / 8;
    if (i >= 2 * pairs) return z;
    const uint j = i < pairs ? i : i - pairs;
    const float4 angle = position * pow(base, -2.0f * (float4(0, 1, 2, 3) + 4.0f * float(j)) / float(turned)) * freq;
    const float4 c = cos(angle) * amp, s = sin(angle) * amp;
    return i < pairs ? z * c - o * s : z * c + o * s;
}

// One simdgroup a head and row, the key heads behind the query heads. Queries go to [kv head][row][head of its group][D], times the
// scores' scale; keys, and the values beside them, to the row's cell of its sequence's caches.
template <int D>
kernel void tsg_step_attn_prep(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                               device const float* q_norm [[buffer(3)]], device const float* k_norm [[buffer(4)]],
                               device const int* positions [[buffer(5)]], device half4* queries [[buffer(6)]],
                               constant TsgStepAttnArgs& a [[buffer(7)]], constant TsgStepAttnLane* lanes [[buffer(8)]],
                               constant uchar* lane_of [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
                               ushort at [[thread_index_in_simdgroup]])
{
    constexpr int P = D / 128;   // a thread's vectors of four columns
    const uint head = g.x, row = g.y;
    const bool key = head >= a.heads;
    const uint kv = key ? head - a.heads : head / (a.heads / a.kv_heads);
    device const float4* from = (device const float4*) (key ? k + ulong(row) * a.ld_k + kv * D : q + ulong(row) * a.ld_q + head * a.head);
    device const float4* weight = (device const float4*) (key ? k_norm : q_norm);
    float4 y[P];
    float sum = 0.0f;
    for (int p = 0; p < P; p++)
    {
        y[p] = from[at + p * 32];
        sum += dot(y[p], y[p]);
    }
    const float unit = 1.0f / sqrt(simd_sum(sum) / D + a.eps);

    device half4* to;
    if (key)
    {
        constant TsgStepAttnLane& l = lanes[lane_of[row]];
        const ulong cell = ulong(((device const long*) l.cells)[row - l.first]) + ulong(kv) * l.capacity;
        to = (device half4*) l.k + cell * (D / 4);
        device half4* values = (device half4*) l.v + cell * (D / 4);
        device const float4* value = (device const float4*) (v + ulong(row) * a.ld_v + kv * D);
        for (int p = 0; p < P; p++) values[at + p * 32] = half4(value[at + p * 32]);
    }
    else
    {
        const uint group = a.heads / a.kv_heads;
        to = queries + ((ulong(kv) * a.rows + row) * group + head % group) * (D / 4);
    }
    for (int p = 0; p < P; p++)
    {
        const uint i = at + p * 32, pairs = a.turned / 8;
        const uint other = i < pairs ? i + pairs : i < 2 * pairs ? i - pairs : i;
        const float4 z = tsg_step_attn_turn(y[p] * unit * weight[i], from[other] * unit * weight[other], i, float(positions[row]), a.turned, a.base, a.freq, a.amp);
        to[i] = half4(key ? z : z * a.scale);
    }
}

// Lane l's elements of a product's matrices: four neighbours along the first axis, from .x on, in line .y of eight (tsg_step_tile.metal).
static inline ushort2 tsg_step_attn_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }

constexpr constant auto kTsgStepAttnScore = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto kTsgStepAttnWeigh = matmul2d_descriptor(16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// Threadgroups (tile, key/value head, share). The tile's query heads of one key/value head lie side by side as up to 64 lines. Each 16
// of them are the business of D / 128 simdgroups, a simdgroup 128 of a head's columns: it multiplies its columns of 32 cells' keys, adds
// the others' part of the scores, weighs the cells (a softmax as it goes) and adds up its columns of their values in registers.
template <int D>
kernel void tsg_step_attn_tiles(device const half* q [[buffer(0)]], device float* parts [[buffer(1)]], device float* tails [[buffer(2)]],
                                constant TsgStepAttnArgs& a [[buffer(3)]], constant TsgStepAttnLane* lanes [[buffer(4)]],
                                constant TsgStepAttnTile* tiles [[buffer(5)]], threadgroup float4* part_scores [[threadgroup(0)]],
                                uint3 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]])
{
    constexpr int C = 32, SIDES = D / 128;
    const TsgStepAttnTile t = tiles[g.x];
    constant TsgStepAttnLane& l = lanes[t.lane];
    const int group = int(a.heads / a.kv_heads), kv = int(g.y), live = int(t.rows) * group, side = sg % SIDES;
    device const long* cells = (device const long*) l.cells + (t.first - l.first);
    const int end = int(cells[t.rows - 1]) + 1, from = int(g.z * a.share), to = min(from + int(a.share), end);
    if (from >= end) return;
    // A thread's two lines, eight apart; those past the tile's are zeros.
    const ushort2 at = tsg_step_attn_lane(lane);
    const int2 line = sg / SIDES * 16 + int(at.y) + int2(0, 8), held = min(line, live - 1);
    const int2 last = int2(int(cells[held.x / group]), int(cells[held.y / group])) + 1;   // a row sees the cells up to its own
    const half2 lives = half2(line < live);
    q += (ulong(kv) * a.rows + t.first) * group * D + side * 128 + at.x;
    device const half4* q0 = (device const half4*) (q + held.x * D);
    device const half4* q1 = (device const half4*) (q + held.y * D);
    device const half* k = (device const half*) l.k + ulong(kv) * l.capacity * D + side * 128 + at.x;
    device const half* v = (device const half*) l.v + ulong(kv) * l.capacity * D + side * 128 + at.x;

    matmul2d<kTsgStepAttnScore, execution_simdgroup> score;
    matmul2d<kTsgStepAttnWeigh, execution_simdgroup> weigh;
    auto lq = score.template get_left_input_cooperative_tensor<half, half, float>();
    auto rk = score.template get_right_input_cooperative_tensor<half, half, float>();
    auto lp = weigh.template get_left_input_cooperative_tensor<half, half, float>();
    auto rv = weigh.template get_right_input_cooperative_tensor<half, half, float>();
    auto o0 = weigh.template get_destination_cooperative_tensor<decltype(lp), decltype(rv), float>();   // 32 columns of the sums each
    auto o1 = o0, o2 = o0, o3 = o0;
    _Pragma("clang loop unroll(full)")
    for (ushort i = 0; i < 16; ++i) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    float2 most = -1e30f, total = 0.0f;
    ushort turn = 0;
    for (int c = from; c < to; c += C, turn ^= 1)
    {
        const int4 row = min(c + int(at.y) + int4(0, 8, 16, 24), int(l.capacity) - 1);   // cells past a row's own weigh nothing
        auto s = score.template get_destination_cooperative_tensor<decltype(lq), decltype(rk), float>();
        _Pragma("clang loop unroll(full)")
        for (ushort i = 0; i < 16; ++i) s[i] = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (ushort run = 0; run < 4; ++run)
        {
            _Pragma("clang loop unroll(full)")
            for (ushort h = 0; h < 2; ++h)
            {
                const half4 x0 = q0[run * 8 + h * 4] * lives.x, x1 = q1[run * 8 + h * 4] * lives.y;
                _Pragma("clang loop unroll(full)")
                for (ushort i = 0; i < 4; ++i) { lq[h * 8 + i] = x0[i]; lq[h * 8 + 4 + i] = x1[i]; }
                _Pragma("clang loop unroll(full)")
                for (ushort j = 0; j < 4; ++j)
                {
                    const half4 y = *(device const half4*) (k + ulong(row[j]) * D + run * 32 + h * 16);
                    _Pragma("clang loop unroll(full)")
                    for (ushort i = 0; i < 4; ++i) rk[h * 16 + j * 4 + i] = y[i];
                }
            }
            score.run(lq, rk, s);
        }
        float4 z[2][2];   // [columns from 16 * .][line]
        _Pragma("clang loop unroll(full)")
        for (ushort i = 0; i < 16; ++i) z[i / 8][i / 4 % 2][i % 4] = s[i];
        if (SIDES > 1)
        {
            // Two turns' room: a simdgroup is one barrier ahead of another at most.
            threadgroup float4* mine = part_scores + ((turn * sgs + sg) * 32 + lane) * 4;
            mine[0] = z[0][0]; mine[1] = z[0][1]; mine[2] = z[1][0]; mine[3] = z[1][1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 other[4];
            threadgroup const float4* its = part_scores + ((turn * sgs + (sg ^ 1)) * 32 + lane) * 4;
            other[0] = its[0]; other[1] = its[1]; other[2] = its[2]; other[3] = its[3];
            z[0][0] += other[0]; z[0][1] += other[1]; z[1][0] += other[2]; z[1][1] += other[3];
        }
        const int4 cell = c + int(at.x) + int4(0, 1, 2, 3);
        z[0][0] = select(z[0][0], float4(-1e30f), cell >= last.x);
        z[0][1] = select(z[0][1], float4(-1e30f), cell >= last.y);
        z[1][0] = select(z[1][0], float4(-1e30f), cell + 16 >= last.x);
        z[1][1] = select(z[1][1], float4(-1e30f), cell + 16 >= last.y);
        const float4 a0 = max(z[0][0], z[1][0]), a1 = max(z[0][1], z[1][1]);
        const float2 b0 = max(a0.xy, a0.zw), b1 = max(a1.xy, a1.zw);
        float2 m = float2(max(b0.x, b0.y), max(b1.x, b1.y));
        m = max(m, simd_shuffle_xor(m, ushort(1)));   // the lanes that share a line differ in bits 0 and 3
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        // A line's running largest score moves only when it grows by more than 8 (e^8 fits in a half).
        const bool2 grows = m > most + 8.0f;
        const float2 keep = select(float2(1.0f), exp(most - m), grows);
        most = select(most, m, grows);
        if (simd_any(any(grows)))
        {
            _Pragma("clang loop unroll(full)")
            for (ushort i = 0; i < 16; ++i)
            {
                const float by = i / 4 % 2 == 0 ? keep.x : keep.y;
                o0[i] *= by; o1[i] *= by; o2[i] *= by; o3[i] *= by;
            }
        }
        float2 sum = 0.0f;
        _Pragma("clang loop unroll(full)")
        for (ushort h = 0; h < 2; ++h)
        {
            _Pragma("clang loop unroll(full)")
            for (ushort r = 0; r < 2; ++r)
            {
                const half4 p = half4(exp(z[h][r] - most[r]));   // the sum adds what the product multiplies
                _Pragma("clang loop unroll(full)")
                for (ushort i = 0; i < 4; ++i) lp[h * 8 + r * 4 + i] = p[i];
                sum[r] += dot(float4(p), 1.0f);
            }
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        total = total * keep + sum;
#define TSG_STEP_ATTN_WEIGH(o, columns) \
        _Pragma("clang loop unroll(full)") \
        for (ushort n = 0; n < 4; ++n) \
        { \
            device const half4* y = (device const half4*) (v + ulong(row[n]) * D + columns); \
            const half4 y0 = y[0], y1 = y[4]; \
            _Pragma("clang loop unroll(full)") \
            for (ushort i = 0; i < 4; ++i) { rv[n / 2 * 16 + n % 2 * 4 + i] = y0[i]; rv[n / 2 * 16 + 8 + n % 2 * 4 + i] = y1[i]; } \
        } \
        weigh.run(lp, rv, o);
        TSG_STEP_ATTN_WEIGH(o0, 0)
        TSG_STEP_ATTN_WEIGH(o1, 32)
        TSG_STEP_ATTN_WEIGH(o2, 64)
        TSG_STEP_ATTN_WEIGH(o3, 96)
    }
    // [share][kv head][row][head of its group]: the sums [D], and the largest score with the weights' sum.
    const ulong base = (ulong(g.z) * a.kv_heads + kv) * a.rows * group + t.first * group;
    _Pragma("clang loop unroll(full)")
    for (ushort r = 0; r < 2; ++r)
    {
        if (line[r] >= live) continue;
        if (at.x == 0 && side == 0)
        {
            tails[(base + line[r]) * 2] = most[r];
            tails[(base + line[r]) * 2 + 1] = total[r];
        }
        device float4* sums = (device float4*) (parts + (base + line[r]) * D + side * 128 + at.x);
        _Pragma("clang loop unroll(full)")
        for (ushort h = 0; h < 2; ++h)
        {
            const ushort i = h * 8 + r * 4;
            sums[h * 4] = float4(o0[i], o0[i + 1], o0[i + 2], o0[i + 3]);
            sums[8 + h * 4] = float4(o1[i], o1[i + 1], o1[i + 2], o1[i + 3]);
            sums[16 + h * 4] = float4(o2[i], o2[i + 1], o2[i + 2], o2[i + 3]);
            sums[24 + h * 4] = float4(o3[i], o3[i + 1], o3[i + 2], o3[i + 3]);
        }
    }
}

// One simdgroup a head and row: its shares' sums, each at its own largest score, over the sum of all weights, times the gate's sigmoid.
template <int D>
kernel void tsg_step_attn_merge(device const float* parts [[buffer(0)]], device const float* tails [[buffer(1)]], device const float* gates [[buffer(2)]],
                                device float* out [[buffer(3)]], constant TsgStepAttnArgs& a [[buffer(4)]], constant TsgStepAttnLane* lanes [[buffer(5)]],
                                constant uchar* lane_of [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]], ushort at [[thread_index_in_simdgroup]])
{
    constexpr uint SHARES = 32;   // kShares, tsg_metal_step_attn.mm
    const uint head = g.x, row = g.y, group = a.heads / a.kv_heads;
    constant TsgStepAttnLane& l = lanes[lane_of[row]];
    const uint shares = min(SHARES, uint(((device const long*) l.cells)[row - l.first]) / a.share + 1);
    const ulong each = ulong(a.heads) * a.rows, mine = (ulong(head / group) * a.rows + row) * group + head % group;
    float most = -1e30f, sum = 0.0f, weight[SHARES];
    for (uint s = 0; s < shares; s++) most = max(most, tails[(s * each + mine) * 2]);
    for (uint s = 0; s < shares; s++)
    {
        weight[s] = exp(tails[(s * each + mine) * 2] - most);
        sum += weight[s] * tails[(s * each + mine) * 2 + 1];
    }
    const float unit = 1.0f / sum;
    device const float4* gate = (device const float4*) (gates + ulong(row) * a.ld_g + head * a.head);
    device float4* to = (device float4*) (out + (ulong(row) * a.heads + head) * D);
    for (uint i = at; i < D / 4; i += 32)
    {
        float4 y = 0.0f;
        for (uint s = 0; s < shares; s++) y += weight[s] * ((device const float4*) (parts + (s * each + mine) * D))[i];
        y *= unit;
        to[i] = a.gated != 0 ? y / (1.0f + exp(-gate[i])) : y;
    }
}

#define TSG_STEP_ATTN(D) \
template [[host_name("tsg_step_attn_prep_" #D)]] kernel void tsg_step_attn_prep<D>(device const float*, device const float*, device const float*, device const float*, \
    device const float*, device const int*, device half4*, constant TsgStepAttnArgs&, constant TsgStepAttnLane*, constant uchar*, uint2, ushort); \
template [[host_name("tsg_step_attn_tiles_" #D)]] kernel void tsg_step_attn_tiles<D>(device const half*, device float*, device float*, constant TsgStepAttnArgs&, \
    constant TsgStepAttnLane*, constant TsgStepAttnTile*, threadgroup float4*, uint3, ushort, ushort, ushort); \
template [[host_name("tsg_step_attn_merge_" #D)]] kernel void tsg_step_attn_merge<D>(device const float*, device const float*, device const float*, device float*, \
    constant TsgStepAttnArgs&, constant TsgStepAttnLane*, constant uchar*, uint2, ushort);
TSG_STEP_ATTN(128)
TSG_STEP_ATTN(256)

struct TsgStepIndexArgs { uint ratio, turned; float eps, base, freq, amp; };
struct TsgStepIndexLane { ulong cache, cells, positions; uint first, rows, blocks, pad; };   // blocks: the last ones complete behind its rows, whose first positions these are

// One simdgroup a row: its raw key [128] and, where the row completes a block of `ratio` cells, the block's key (the mean of its
// cells' raw keys, normed and turned at the block's first position), else zeros: [raw | block] as halves in the row's cell of its
// sequence's cache [256]. A block's cells before the step's come from the cache, the step's own from its rows, rounded as the cache is.
kernel void tsg_step_index_keys(device const float4* raw [[buffer(0)]], device const float4* norm [[buffer(1)]], constant TsgStepIndexArgs& a [[buffer(2)]],
                                constant TsgStepIndexLane* lanes [[buffer(3)]], constant uchar* lane_of [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]], ushort at [[thread_index_in_simdgroup]])
{
    constant TsgStepIndexLane& l = lanes[lane_of[row]];
    device const long* cells = (device const long*) l.cells;
    device half4* cache = (device half4*) l.cache;
    const int r = int(row - l.first);
    const long cell = cells[r];
    device half4* to = cache + ulong(cell) * 64;
    to[at] = half4(raw[ulong(row) * 32 + at]);
    if ((cell + 1) % a.ratio != 0)
    {
        to[32 + at] = 0.0h;
        return;
    }
    float4 sum = 0.0f;
    for (int i = int(a.ratio) - 1; i >= 0; --i)
        sum += float4(i <= r ? half4(raw[ulong(row - i) * 32 + at]) : cache[ulong(cell - i) * 64 + at]);
    sum *= 1.0f / float(a.ratio);
    const float unit = 1.0f / sqrt(simd_sum(dot(sum, sum)) / 128.0f + a.eps);
    const float4 y = sum * unit * norm[at];
    const uint pairs = a.turned / 8;
    const uint block = uint((cell + 1) / a.ratio) - 1;
    const int position = ((device const int*) l.positions)[block + l.blocks - uint((cells[l.rows - 1] + 1) / a.ratio)];
    to[32 + at] = half4(tsg_step_attn_turn(y, simd_shuffle(y, ushort(at < pairs ? at + pairs : at < 2 * pairs ? at - pairs : at)), at, float(position), a.turned, a.base, a.freq, a.amp));
}
