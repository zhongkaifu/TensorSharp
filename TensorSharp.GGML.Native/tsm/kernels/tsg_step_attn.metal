// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The attention of a step of few rows, every sequence's at once (tsg_metal_step_attn.h): from the packed projections to the gated
// output, over caches of halves that each sequence keeps for itself. Three dispatches: the rows' queries and keys normed and turned,
// the keys and values stored in their cells; the rows against the cached cells, in shares of cells; the shares put together.
// A layer with an index of its blocks (four cells each) selects those that a row sees: three more kernels turn the rows' index queries,
// score the blocks' keys and mark the best, or list them for a row whose sequence has many more: it goes over its list alone, so that its
// work does not grow with the cells before it. The last kernel keeps those keys.

struct TsgStepAttnArgs
{
    uint rows, heads, kv_heads;     // the step's rows and a row's heads
    uint ld_q, ld_k, ld_v, ld_g;    // floats between two rows of the queries, keys, values and gates
    uint head;                      // floats between two query heads, and between two gates
    uint gated;                     // 0: the output as it is
    uint turned;                    // the columns the rotary turns: pairs of a column and the one half as many further on
    float eps, base, freq, amp;
    float scale;                    // of the scores
    uint share;                     // the cells of a share, a multiple of 32: twice, four times ... as many where 32 shares do not reach a row's own cell
    uint ld_a, ask;                 // floats between two rows of the index queries, and between two of a row's four
    uint kept;                      // the most blocks of a row
    uint words;                     // of 32 blocks each, between two rows' marks (32 times as many scores)
    uint listed_from;               // a row that ends here or further on goes over the list of its blocks [kept + 1]
    uint list_share;                // and the cells of a share of it, a multiple of 32
};
struct TsgStepAttnLane { ulong k, v, cells, index; uint first, rows, capacity, pad; };   // a sequence: its caches, its rows' cells, its rows in the step
struct TsgStepAttnTile { ushort lane, first, rows, pad; };                       // rows of the step that go over their sequence's cells together

// The caches are halves, and a row sees the cells up to its own (DENSE), or those of them whose blocks are marked for it (SELECTED). RING:
// they are rings of floats, as a drafter keeps them, and `spans` says which cells a row sees: from the first of the pair on as many as
// the second, round the ring's end. LISTED: one row and its blocks by their list, the cells of one after those of another.
enum TsgStepAttnKind { DENSE, RING, SELECTED, LISTED };
template <int KIND> static inline half4 tsg_step_attn_cached(ulong cache, ulong at)
{
    return KIND == RING ? half4(*(device const float4*) (cache + at * 4)) : *(device const half4*) (cache + at * 2);
}
template <int KIND> static inline void tsg_step_attn_keep(ulong cache, ulong at, float4 y)
{
    if (KIND == RING) *(device float4*) (cache + at * 4) = y;
    else *(device half4*) (cache + at * 2) = half4(y);
}
// One past the last cell that a row sees, or the ring's end where its cells go round it.
static inline int tsg_step_attn_end(int2 span, uint capacity) { return min(span.x + span.y, int(capacity)); }
// The cells of a share for a row that ends at `end`: so that a row's sums are cut alike whatever rows are beside it.
static inline uint tsg_step_attn_share(uint share, uint end)
{
    while (share * 32 < end) share *= 2;
    return share;
}

// The cells in the list of a row that ends at `end`: of the blocks it keeps, and of the one that its cell leaves open.
static inline uint tsg_step_attn_listed(uint kept, uint end) { return (min(end / 4, kept) + (end % 4 != 0)) * 4; }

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

// One simdgroup a head and row, the key heads behind the query heads (none for keys alone). Queries go to [kv head][row][head of its group][D], times the
// scores' scale; keys, and the values beside them, to the row's cell of its sequence's caches.
template <int D, int KIND>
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
    const uint group = max(1u, a.heads / a.kv_heads);
    const uint kv = key ? head - a.heads : head / group;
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

    constant TsgStepAttnLane& l = lanes[lane_of[row]];
    const ulong cell = key ? (ulong(((device const long*) l.cells)[row - l.first]) + ulong(kv) * l.capacity) * D : 0;
    device half4* to = queries + ((ulong(kv) * a.rows + row) * group + head % group) * (D / 4);
    if (key)
    {
        device const float4* value = (device const float4*) (v + ulong(row) * a.ld_v + kv * D);
        for (int p = 0; p < P; p++) tsg_step_attn_keep<KIND>(l.v, cell + (at + p * 32) * 4, value[at + p * 32]);
    }
    for (int p = 0; p < P; p++)
    {
        const uint i = at + p * 32, pairs = a.turned / 8;
        const uint other = i < pairs ? i + pairs : i < 2 * pairs ? i - pairs : i;
        const float4 z = tsg_step_attn_turn(y[p] * unit * weight[i], from[other] * unit * weight[other], i, float(positions[row]), a.turned, a.base, a.freq, a.amp);
        if (key) tsg_step_attn_keep<KIND>(l.k, cell + i * 4, z);
        else to[i] = half4(z * a.scale);
    }
}

// Lane l's elements of a product's matrices: four neighbours along the first axis, from .x on, in line .y of eight (tsg_step_tile.metal).
static inline ushort2 tsg_step_attn_lane(ushort l) { return ushort2(((l >> 3) & 1) * 8 + (l & 1) * 4, ((l >> 4) & 1) * 4 + ((l >> 1) & 3)); }

constexpr constant auto kTsgStepAttnScore = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr constant auto kTsgStepAttnWeigh = matmul2d_descriptor(16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

// Threadgroups (tile, key/value head, share). The tile's query heads of one key/value head lie side by side as up to 64 lines. Each 16
// of them are the business of D / 128 simdgroups, a simdgroup 128 of a head's columns: it multiplies its columns of 32 cells' keys, adds
// the others' part of the scores, weighs the cells (a softmax as it goes) and adds up its columns of their values in registers. SELECTED:
// 32 cells without a block of any of the tile's rows are passed over, and a row's sums are what they are without the other rows' blocks.
// LISTED: `marks` are the rows' lists, and the 32 cells are those of the next eight blocks of the tile's one row.
template <int D, int KIND>
kernel void tsg_step_attn_tiles(device const half* q [[buffer(0)]], device float* parts [[buffer(1)]], device float* tails [[buffer(2)]],
                                constant TsgStepAttnArgs& a [[buffer(3)]], constant TsgStepAttnLane* lanes [[buffer(4)]],
                                constant TsgStepAttnTile* tiles [[buffer(5)]], device const int2* spans [[buffer(6)]],
                                device const uint* marks [[buffer(7)]], threadgroup float4* part_scores [[threadgroup(0)]],
                                uint3 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]])
{
    constexpr int C = 32, SIDES = D / 128;
    const TsgStepAttnTile t = tiles[g.x];
    constant TsgStepAttnLane& l = lanes[t.lane];
    const int group = int(a.heads / a.kv_heads), kv = int(g.y), live = int(t.rows) * group, side = sg % SIDES;
    device const long* cells = (device const long*) l.cells + (t.first - l.first);
    int end = 0;
    if (KIND == RING) for (int r = 0; r < int(t.rows); r++) end = max(end, tsg_step_attn_end(spans[t.first + r], l.capacity));
    else end = int(cells[t.rows - 1]) + 1;
    if (KIND == LISTED)
    {
        marks += ulong(t.first) * (a.kept + 1);
        end = int(tsg_step_attn_listed(a.kept, uint(end)));
    }
    const int share = int(KIND == LISTED ? a.list_share : tsg_step_attn_share(a.share, uint(end))), from = int(g.z) * share, to = min(from + share, end);
    if (from >= end) return;
    // A thread's two lines, eight apart; those past the tile's are zeros.
    const ushort2 at = tsg_step_attn_lane(lane);
    const int2 line = sg / SIDES * 16 + int(at.y) + int2(0, 8), held = min(line, live - 1);
    // The cells that the lines' rows see: from `first` on, `last` of them, or the ones up to a row's own.
    int2 first = 0, last;
    if (KIND == RING)
    {
        const int2 s0 = spans[t.first + held.x / group], s1 = spans[t.first + held.y / group];
        first = int2(s0.x, s1.x);
        last = int2(s0.y, s1.y);
    }
    else last = int2(int(cells[held.x / group]), int(cells[held.y / group])) + 1;
    const half2 lives = half2(line < live);
    q += (ulong(kv) * a.rows + t.first) * group * D + side * 128 + at.x;
    device const half4* q0 = (device const half4*) (q + held.x * D);
    device const half4* q1 = (device const half4*) (q + held.y * D);
    const ulong columns = ulong(kv) * l.capacity * D + side * 128 + at.x;   // of the lane's in a cell's key and value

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
    uint2 own = 0;    // SELECTED: the marks of the lines' rows for 128 cells, and those of any row of the tile
    uint tile = 0;
    for (int c = from; c < to; c += C)
    {
        int4 row = c + int(at.y) + int4(0, 8, 16, 24);
        uint2 bits = 0;
        if (KIND == SELECTED)
        {
            const uint word = uint(c) / 128, byte = uint(c) / 32 % 4 * 8;
            if (byte == 0)
            {
                own.x = marks[ulong(t.first + held.x / group) * a.words + word];
                own.y = marks[ulong(t.first + held.y / group) * a.words + word];
                tile = simd_or(marks[ulong(t.first + uint(lane) % t.rows) * a.words + word]);
            }
            const uint some = (tile >> byte) & 255;
            if (some == 0) continue;
            bits = (own >> byte) & 255;
            // A block of none of the rows is not read: the first of theirs once more in its place.
            const int4 block = int(at.y) / 4 + int4(0, 2, 4, 6);
            row = select(row - (block - int(ctz(some))) * 4, row, ((int4(some) >> block) & 1) != 0);
        }
        if (KIND == LISTED)
        {
            row = select(c + int(at.y) % 4, row, row < to);   // past the list's end the first of these once more
            row = int4(marks[row.x / 4], marks[row.y / 4], marks[row.z / 4], marks[row.w / 4]) * 4 + int(at.y) % 4;
        }
        row = min(row, int(l.capacity) - 1);   // cells past a row's own weigh nothing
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
                    const half4 y = tsg_step_attn_cached<KIND>(l.k, columns + ulong(row[j]) * D + run * 32 + h * 16);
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
            turn ^= 1;
        }
        _Pragma("clang loop unroll(full)")
        for (ushort h = 0; h < 2; ++h)
        {
            int4 cell = c + int(at.x) + h * 16 + int4(0, 1, 2, 3);
            if (KIND == LISTED) cell = cell.x < to ? int(marks[cell.x / 4]) * 4 + int4(0, 1, 2, 3) : INT_MAX;
            int4 x = cell, y = cell;   // the cells of the lines' spans they are
            if (KIND == RING)
            {
                x += select(int4(-first.x), int4(int(l.capacity) - first.x), cell < first.x);
                y += select(int4(-first.y), int4(int(l.capacity) - first.y), cell < first.y);
            }
            bool2 out = false;
            if (KIND == SELECTED) out = ((bits >> (h * 4 + at.x / 4)) & 1) == 0;   // the four cells are a block
            z[h][0] = select(z[h][0], float4(-1e30f), x >= last.x || (KIND == RING && cell >= int(l.capacity)) || out.x);
            z[h][1] = select(z[h][1], float4(-1e30f), y >= last.y || (KIND == RING && cell >= int(l.capacity)) || out.y);
        }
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
#define TSG_STEP_ATTN_WEIGH(o, from_column) \
        _Pragma("clang loop unroll(full)") \
        for (ushort n = 0; n < 4; ++n) \
        { \
            const ulong y = columns + ulong(row[n]) * D + from_column; \
            const half4 y0 = tsg_step_attn_cached<KIND>(l.v, y), y1 = tsg_step_attn_cached<KIND>(l.v, y + 16); \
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
template <int D, int KIND>
kernel void tsg_step_attn_merge(device const float* parts [[buffer(0)]], device const float* tails [[buffer(1)]], device const float* gates [[buffer(2)]],
                                device float* out [[buffer(3)]], constant TsgStepAttnArgs& a [[buffer(4)]], constant TsgStepAttnLane* lanes [[buffer(5)]],
                                constant uchar* lane_of [[buffer(6)]], device const int2* spans [[buffer(7)]],
                                uint2 g [[threadgroup_position_in_grid]], ushort at [[thread_index_in_simdgroup]])
{
    constexpr uint SHARES = 32;   // kShares, tsg_metal_step_attn.mm
    const uint head = g.x, row = g.y, group = a.heads / a.kv_heads;
    constant TsgStepAttnLane& l = lanes[lane_of[row]];
    int end = 0;
    if (KIND == RING) end = tsg_step_attn_end(spans[row], l.capacity);
    else end = int(((device const long*) l.cells)[row - l.first]) + 1;
    const bool listed = KIND == SELECTED && uint(end) >= a.listed_from;
    if (listed) end = int(tsg_step_attn_listed(a.kept, uint(end)));
    const uint share = listed ? a.list_share : tsg_step_attn_share(a.share, uint(end)), shares = min(SHARES, (uint(end) + share - 1) / share);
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

#define TSG_STEP_ATTN_TILES(D, KIND, NAME) \
template [[host_name("tsg_step_attn_tiles_" NAME)]] kernel void tsg_step_attn_tiles<D, KIND>(device const half*, device float*, device float*, constant TsgStepAttnArgs&, \
    constant TsgStepAttnLane*, constant TsgStepAttnTile*, device const int2*, device const uint*, threadgroup float4*, uint3, ushort, ushort, ushort);
#define TSG_STEP_ATTN(D, KIND, NAME) \
TSG_STEP_ATTN_TILES(D, KIND, NAME) \
template [[host_name("tsg_step_attn_prep_" NAME)]] kernel void tsg_step_attn_prep<D, KIND>(device const float*, device const float*, device const float*, device const float*, \
    device const float*, device const int*, device half4*, constant TsgStepAttnArgs&, constant TsgStepAttnLane*, constant uchar*, uint2, ushort); \
template [[host_name("tsg_step_attn_merge_" NAME)]] kernel void tsg_step_attn_merge<D, KIND>(device const float*, device const float*, device const float*, device float*, \
    constant TsgStepAttnArgs&, constant TsgStepAttnLane*, constant uchar*, device const int2*, uint2, ushort);
TSG_STEP_ATTN(128, DENSE, "128")
TSG_STEP_ATTN(256, DENSE, "256")
TSG_STEP_ATTN(128, RING, "128_ring")
TSG_STEP_ATTN(256, RING, "256_ring")
TSG_STEP_ATTN(128, SELECTED, "128_selected")
TSG_STEP_ATTN(256, SELECTED, "256_selected")
TSG_STEP_ATTN_TILES(128, LISTED, "128_listed")
TSG_STEP_ATTN_TILES(256, LISTED, "256_listed")

// What a row is to see of a layer with an index: heads of 128, four a row, over the keys of its blocks of four cells, each behind the raw
// key in the block's last cell of the sequence's index cache [256 a cell].
constexpr constant int kTsgIndexHeads = 4, kTsgIndexBlock = 4, kTsgScoreBlocks = 64;   // the last: of a threadgroup's scores

// One simdgroup a head and row: its query normed and turned, as halves [row][head][128].
kernel void tsg_step_attn_ask(device const float* x [[buffer(0)]], device const float4* norm [[buffer(1)]], device const int* positions [[buffer(2)]],
                              device half4* asks [[buffer(3)]], constant TsgStepAttnArgs& a [[buffer(4)]],
                              uint2 g [[threadgroup_position_in_grid]], ushort at [[thread_index_in_simdgroup]])
{
    const float4 y = ((device const float4*) (x + ulong(g.y) * a.ld_a + g.x * a.ask))[at];
    const float unit = 1.0f / sqrt(simd_sum(dot(y, y)) / 128.0f + a.eps);
    const float4 z = y * unit * norm[at];
    const uint pairs = a.turned / 8;
    asks[(g.y * kTsgIndexHeads + g.x) * 32 + at] = half4(tsg_step_attn_turn(z, simd_shuffle(z, ushort(at < pairs ? at + pairs : at < 2 * pairs ? at - pairs : at)),
                                                                            at, float(positions[g.y]), a.turned, a.base, a.freq, a.amp));
}

// Threadgroups (sequence, kTsgScoreBlocks of its blocks), a simdgroup for every four rows, whose heads are its 16 lines: a row's score of a block is
// the sum of the positive ones of its heads' products with the block's key.
kernel void tsg_step_attn_score(device const half* asks [[buffer(0)]], device float* scores [[buffer(1)]], constant TsgStepAttnArgs& a [[buffer(2)]],
                                constant TsgStepAttnLane* lanes [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int C = 32, CELLS = kTsgIndexBlock;
    constant TsgStepAttnLane& l = lanes[g.x];
    const int live = int(l.rows) * kTsgIndexHeads, blocks = int(((device const long*) l.cells)[l.rows - 1] + 1) / CELLS;
    const int from = int(g.y) * kTsgScoreBlocks, to = min(from + kTsgScoreBlocks, blocks);
    if (int(sg) * 16 >= live) return;
    const ushort2 at = tsg_step_attn_lane(lane);
    const int2 line = int(sg) * 16 + int(at.y) + int2(0, 8), held = min(line, live - 1);
    const half2 lives = half2(line < live);
    asks += ulong(l.first) * kTsgIndexHeads * 128 + at.x;
    device const half4* q0 = (device const half4*) (asks + held.x * 128);
    device const half4* q1 = (device const half4*) (asks + held.y * 128);
    matmul2d<kTsgStepAttnScore, execution_simdgroup> score;
    auto lq = score.template get_left_input_cooperative_tensor<half, half, float>();
    auto rk = score.template get_right_input_cooperative_tensor<half, half, float>();
    for (int b = from; b < to; b += C)
    {
        const int4 block = min(b + int(at.y) + int4(0, 8, 16, 24), blocks - 1);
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
                    const half4 y = *(device const half4*) (l.index + (ulong(block[j] * CELLS + CELLS - 1) * 256 + 128 + at.x + run * 32 + h * 16) * 2);
                    _Pragma("clang loop unroll(full)")
                    for (ushort i = 0; i < 4; ++i) rk[h * 16 + j * 4 + i] = y[i];
                }
            }
            score.run(lq, rk, s);
        }
        _Pragma("clang loop unroll(full)")
        for (ushort h = 0; h < 2; ++h)
        {
            _Pragma("clang loop unroll(full)")
            for (ushort r = 0; r < 2; ++r)
            {
                float4 z = max(float4(s[h * 8 + r * 4], s[h * 8 + r * 4 + 1], s[h * 8 + r * 4 + 2], s[h * 8 + r * 4 + 3]), 0.0f);
                z += simd_shuffle_xor(z, ushort(2));   // the lanes that hold a row's four heads differ in bits 1 and 2
                z += simd_shuffle_xor(z, ushort(4));
                const int to_row = line[r] / kTsgIndexHeads, column = b + h * 16 + at.x;
                if (line[r] < live && line[r] % kTsgIndexHeads == 0 && column < blocks)
                    ((device float4*) (scores + (ulong(l.first) + to_row) * a.words * 32 + column))[0] = z;
            }
        }
    }
}

// One threadgroup of 128 threads a row: the marks of the blocks it sees, 32 a word. Of those complete at its cell the a.kept of the
// highest scores, of equal ones the earlier, and the block that its cell leaves open. The lowest score kept is found eight bits at a time.
// A row that goes by its list gets the numbers of those blocks in their order instead.
kernel void tsg_step_attn_mark(device const uint* scores [[buffer(0)]], device uint* marks [[buffer(1)]], constant TsgStepAttnArgs& a [[buffer(2)]],
                               constant TsgStepAttnLane* lanes [[buffer(3)]], constant uchar* lane_of [[buffer(4)]],
                               device uint* lists [[buffer(5)]],
                               uint row [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                               ushort at [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    constexpr int THREADS = 128, SIMDS = THREADS / 32;
    threadgroup atomic_uint bins[256];
    threadgroup uint said[2 * SIMDS];
    constant TsgStepAttnLane& l = lanes[lane_of[row]];
    device const long* cells = (device const long*) l.cells;
    const int cell = int(cells[row - l.first]), blocks = (cell + 1) / kTsgIndexBlock, words = int(cells[l.rows - 1]) / (32 * kTsgIndexBlock) + 1;
    scores += ulong(row) * a.words * 32;
    marks += ulong(row) * a.words;
    const bool listed = uint(cell) + 1 >= a.listed_from;
    lists += ulong(row) * (a.kept + 1);
    // A score that is no less than zero orders as its bits do.
    const auto key = [&](int block) { return scores[block] & 0x7FFFFFFF; };
    uint least = 0, wanted = 0, equal = 0;   // the keys above `least` are kept and, where more than `wanted` are equal to it, the first of those
    if (blocks > int(a.kept))
    {
        uint low = ~0u, high = 0;
        for (int i = t; i < blocks; i += THREADS)
        {
            low = min(low, key(i));
            high = max(high, key(i));
        }
        low = simd_min(low);
        high = simd_max(high);
        if (at == 0) { said[2 * sg] = low; said[2 * sg + 1] = high; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 0; s < SIMDS; s++) { low = min(low, said[2 * s]); high = max(high, said[2 * s + 1]); }
        wanted = a.kept;
        equal = uint(blocks);
        uint width = 32 - clz(low ^ high);   // the bits in which the keys left differ
        least = (high >> width) << width;
        while (width > 0 && equal > wanted)
        {
            const uint shift = max(width, 8u) - 8;
            for (int i = 0; i < 256 / THREADS; i++) atomic_store_explicit(&bins[t * (256 / THREADS) + i], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = t; i < blocks; i += THREADS)
            {
                const uint k = key(i);
                if (k >> width == least >> width) atomic_fetch_add_explicit(&bins[(k - least) >> shift], 1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The bin, from the highest down, in which the wanted-th key is. Every simdgroup finds it for itself.
            uint mine[8], sum = 0;
            for (int i = 0; i < 8; i++) sum += mine[i] = atomic_load_explicit(&bins[255 - (at * 8 + i)], memory_order_relaxed);
            uint above = simd_prefix_exclusive_sum(sum);
            uint3 found = 0;   // bin, the keys above it, its own
            for (int i = 0; i < 8; i++)
            {
                if (above < wanted && above + mine[i] >= wanted) found = uint3(255 - (at * 8 + i), above, mine[i]);
                above += mine[i];
            }
            found = simd_or(found);
            least += found.x << shift;
            wanted -= found.y;
            equal = found.z;
            width = shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const bool all = equal <= wanted;   // of the keys equal to the least (or, in a bin that is kept whole, from it on)
    uint before = 0, already = 0;       // equal keys of earlier words, and blocks in the list
    if (!all || listed) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int base = 0; base < words; base += THREADS)
    {
        const int word = base + t;
        uint marked = 0, same = 0;
        for (int i = 0; i < 32 && word * 32 + i < blocks; i++)
        {
            const uint k = key(word * 32 + i);
            marked |= uint(k > least || (all && k == least)) << i;
            same |= uint(k == least) << i;
        }
        if (!all)
        {
            const uint count = popcount(same);
            uint ahead = simd_prefix_exclusive_sum(count);
            if (at == 31) said[sg] = ahead + count;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int s = 0; s < int(sg); s++) ahead += said[s];
            uint sum = 0;
            for (int s = 0; s < SIMDS; s++) sum += said[s];
            ahead += before;
            before += sum;
            const uint room = wanted > ahead ? wanted - ahead : 0;
            while (popcount(same) > room) same &= ~(0x80000000u >> clz(same));
            marked |= same;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if ((cell + 1) % kTsgIndexBlock != 0 && blocks / 32 == word) marked |= 1u << (blocks % 32);
        if (!listed)
        {
            if (word < words) marks[word] = marked;
            continue;
        }
        const uint count = popcount(marked);
        uint to = simd_prefix_exclusive_sum(count), sum = 0;
        if (at == 31) said[sg] = to + count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int s = 0; s < int(sg); s++) to += said[s];
        for (int s = 0; s < SIMDS; s++) sum += said[s];
        for (to += already; marked != 0; marked &= marked - 1) lists[to++] = word * 32 + ctz(marked);
        already += sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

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
