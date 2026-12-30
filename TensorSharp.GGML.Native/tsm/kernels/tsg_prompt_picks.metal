// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The pools of a prompt's rows by an index of them on the tensor API (tsg_metal_prompt_picks.h; TSG_GRAPH_PROMPT_PICKS): each row's scores
// of every pool that it sees, the sum over the index's heads of max(q k, 0) times the head's weight, and its best ones.
//
// Scores (tsg_prompt_picks_score): a threadgroup takes a tile of 64 rows and 64 pools, a head after the other, and adds the heads up in its
// registers. The products read their operands themselves, from halves that were laid side by side before (tsg_prompt_picks_queries with the
// size of the heads' weights in them, tsg_prompt_picks_keys): nothing goes through threadgroup memory, and no simdgroup waits for another.
//
// The rows of a step that has only a few (tsg_prompt_picks_step) are scored in floats, from the keys where they stand.
//
// Best ones (tsg_prompt_picks_top): a row a threadgroup. A sample of the scores says from what value on about two to three times as many
// are left as it wants; those go to threadgroup memory in the one reading of the row, and are told apart there. A row that wants more than
// find room there (tsg_prompt_picks_many) counts its scores in bins between the ends of such a sample, and tells apart those of the bin at
// the edge. A row whose sample misled it, or with more equal scores at the edge than fit, finds the edge by its scores' bits over the whole
// row. Of equal scores the pool of the lower number goes first.

constant ushort HEADS [[function_constant(0)]];      // of the index, at most 32
constant bool MASKED [[function_constant(1)]];       // what a row sees is given by values, which are added to the scores
constant bool LISTED [[function_constant(2)]];       // a list says in which rows of a table the pools' keys stand; else they stand one after the other
constant bool WIDE [[function_constant(3)]];         // the keys are floats
constant ushort TOGETHER [[function_constant(4)]];   // tsg_prompt_picks_step: rows that share a reading of the keys
constant constexpr ushort DIMS = 128;                // of a head

struct TsgPicksArgs {
    uint rows, pools, top;                    // of the step; keys; picks a row
    uint first, stride;                       // the part's first row; from one row's scores to the next, a multiple of 64
    uint q_row, q_head, w_row, k_row, m_row;  // in values: from one row's queries to the next, one head's; one row's weights; one key; one row of the mask
    int start;                                // not MASKED: row r sees the pools whose
    uint cells;                               // `cells` cells all lie at or before start + r
};

#define TSG_UNROLL _Pragma("clang loop unroll(full)")

// The pools a row sees whole: the first so many.
static inline uint tsg_seen(constant TsgPicksArgs& a, uint row) { return min(a.pools, uint(max(a.start + int(row) + 1, 0)) / a.cells); }

// 16 values a thread. Rows past the last are zeros, up to a whole tile.
kernel void tsg_prompt_picks_queries(constant TsgPicksArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* w [[buffer(2)]],
                                     device half* out [[buffer(3)]], device uint* below [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    const bool live = at.y < a.rows;
    const uint row = live ? at.y : 0, head = at.x / (DIMS / 16);
    device const float* weights = w + ulong(row) * a.w_row;
    device const packed_float4* x = (device const packed_float4*)(q + ulong(row) * a.q_row + ulong(head) * a.q_head + at.x % (DIMS / 16) * 16);
    device half4* to = (device half4*)(out + ulong(at.y) * HEADS * DIMS + at.x * 16);
    const float size = live ? abs(weights[head]) : 0.0f;
    TSG_UNROLL for (ushort i = 0; i < 4; ++i) to[i] = half4(float4(x[i]) * size);
    if (at.x != 0) return;
    uint negative = 0;   // a bit a head: its weight is below zero
    for (ushort h = 0; h < HEADS; ++h) negative |= live && weights[h] < 0.0f ? 1u << h : 0u;
    below[at.y] = negative;
}

kernel void tsg_prompt_picks_keys(constant TsgPicksArgs& a [[buffer(0)]], device const half* k [[buffer(1)]], device const int* rows [[buffer(2)]],
                                  device half* out [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    const bool live = at.y < a.pools;
    const ulong from = ulong(LISTED ? uint(rows[live ? at.y : 0]) : live ? at.y : 0) * a.k_row + at.x * 16;
    device half4* to = (device half4*)(out + ulong(at.y) * DIMS + at.x * 16);
    TSG_UNROLL for (ushort i = 0; i < 4; ++i) {
        const half4 x = WIDE ? half4(float4(((device const packed_float4*)((device const float*)k + from))[i])) : half4(((device const packed_half4*)(k + from))[i]);
        to[i] = live ? x : half4(0.0h);
    }
}

kernel void tsg_prompt_picks_score(constant TsgPicksArgs& a [[buffer(0)]], device half* q [[buffer(1)]], device half* k [[buffer(2)]],
                                   device const uint* below [[buffer(3)]], device const half* mask [[buffer(4)]], device float* scores [[buffer(5)]],
                                   uint2 tg [[threadgroup_position_in_grid]]) {
    const uint row = a.first + tg.y * 64, pool = tg.x * 64;
    // What the last of the rows sees bounds the pools that are scored.
    if (pool >= (MASKED ? a.pools : tsg_seen(a, min(row + 64, a.rows) - 1))) return;
    typedef tensor<device half, dextents<int, 2>, tensor_inline> Operand;
    const int q_step = int(HEADS) * DIMS, k_step = DIMS;
    const auto queries = [&](uint at) { return Operand(q + ulong(row) * q_step + at, dextents<int, 2>(64, 64), array<int, 2>{1, q_step}); };
    const auto keys = [&](uint at) { return Operand(k + ulong(pool) * k_step + at, dextents<int, 2>(64, 64), array<int, 2>{1, k_step}); };
    constexpr auto product = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<product, execution_simdgroups<4>> op;
    typedef decltype(queries(0).template slice<64, 64>(0, 0)) Tile;
    auto all = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    auto one = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    TSG_UNROLL for (ushort i = 0; i < all.get_capacity(); ++i) all[i] = 0.0f;
    for (ushort h = 0; h < HEADS; ++h) {
        TSG_UNROLL for (ushort i = 0; i < one.get_capacity(); ++i) one[i] = 0.0f;
        for (uint at = 0; at < DIMS; at += 64) {
            auto x = queries(h * DIMS + at).template slice<64, 64>(0, 0);
            auto y = keys(at).template slice<64, 64>(0, 0);
            op.run(x, y, one);
        }
        TSG_UNROLL for (ushort i = 0; i < one.get_capacity(); ++i) {
            const uint r = one.is_valid_element(i) ? uint(one.get_multidimensional_index(i)[1]) : 0;
            all[i] += as_type<float>(as_type<uint>(max(one[i], 0.0f)) ^ (below[row + r] >> h) << 31);
        }
    }
    if (MASKED) TSG_UNROLL for (ushort i = 0; i < all.get_capacity(); ++i) if (all.is_valid_element(i)) {
        const auto e = all.get_multidimensional_index(i);
        const uint r = row + uint(e[1]), p = pool + uint(e[0]);
        if (r < a.rows && p < a.pools) all[i] += float(mask[ulong(r) * a.m_row + p]);
    }
    tensor<device float, dextents<int, 2>, tensor_inline> out(scores + ulong(tg.y) * 64 * a.stride + pool, dextents<int, 2>(64, 64), array<int, 2>{1, int(a.stride)});
    auto to = out.template slice<64, 64>(0, 0);
    all.store(to);
}

// The scores of a step of few rows: a simdgroup takes 128 of the pools for TOGETHER rows, a lane four dimensions of every key.
kernel void tsg_prompt_picks_step(constant TsgPicksArgs& a [[buffer(0)]], device const float* q [[buffer(1)]], device const float* w [[buffer(2)]],
                                  device const half* k [[buffer(3)]], device const int* listed [[buffer(4)]], device const half* mask [[buffer(5)]],
                                  device float* scores [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint kPools = 128, kKeys = 8;
    const uint first = tg.y * TOGETHER;
    const uint seen = MASKED ? a.pools : tsg_seen(a, min(first + TOGETHER, a.rows) - 1), end = min((tg.x + 1) * kPools, seen);
    float4 x[32]; float size[32];   // HEADS * TOGETHER of them
    TSG_UNROLL for (ushort r = 0; r < TOGETHER; ++r) {
        const uint row = min(first + r, a.rows - 1);
        TSG_UNROLL for (ushort h = 0; h < HEADS; ++h) {
            x[r * HEADS + h] = ((device const packed_float4*)(q + ulong(row) * a.q_row + ulong(h) * a.q_head))[lane];
            size[r * HEADS + h] = w[ulong(row) * a.w_row + h];
        }
    }
    for (uint p = tg.x * kPools; p < end; p += kKeys) {
        float4 key[kKeys];
        TSG_UNROLL for (ushort i = 0; i < kKeys; ++i) {
            const ulong from = ulong(LISTED ? uint(listed[min(p + i, a.pools - 1)]) : min(p + i, a.pools - 1)) * a.k_row + lane * 4;
            key[i] = WIDE ? float4(*(device const packed_float4*)((device const float*)k + from)) : float4(half4(*(device const packed_half4*)(k + from)));
        }
        TSG_UNROLL for (ushort r = 0; r < TOGETHER; ++r) TSG_UNROLL for (ushort i = 0; i < kKeys; ++i) {
            float score = 0.0f;
            TSG_UNROLL for (ushort h = 0; h < HEADS; ++h) score += max(simd_sum(dot(x[r * HEADS + h], key[i])), 0.0f) * size[r * HEADS + h];
            const uint row = first + r;
            if (lane == i && row < a.rows && p + i < a.pools) scores[ulong(row) * a.stride + p + i] = MASKED ? score + float(mask[ulong(row) * a.m_row + p + i]) : score;
        }
    }
}

constant constexpr uint kThreads = 256, kKept = 2048, kBins = 2048, kSample = 2048, kEdge = 256;

// Bits that stand in the order of the values.
static inline uint tsg_in_order(float x) { const uint u = as_type<uint>(x); return (u & 0x80000000u) != 0 ? ~u : u | 0x80000000u; }

struct TsgTeam {
    uint tid; ushort lane, sg;
    threadgroup atomic_uint* bins;     // [kBins]
    threadgroup uint* shared;          // [16]
    void meet() const { threadgroup_barrier(mem_flags::mem_threadgroup); }
    // Everyone's: the least and the greatest of the lanes' values.
    float2 range(float low, float high) const {
        low = simd_min(low); high = simd_max(high);
        if (lane == 0) { shared[sg * 2] = as_type<uint>(low); shared[sg * 2 + 1] = as_type<uint>(high); }
        meet();
        TSG_UNROLL for (ushort i = 0; i < 8; ++i) { low = min(low, as_type<float>(shared[i * 2])); high = max(high, as_type<float>(shared[i * 2 + 1])); }
        meet();
        return float2(low, high);
    }
    void clear(uint n) const { for (uint i = tid; i < n; i += kThreads) atomic_store_explicit(bins + i, 0u, memory_order_relaxed); meet(); }
    void count(uint bin) const { atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed); }
    // The highest bin with at least `rank` counted from the top down to it, and how many lie above it and in it. (0 and all above where fewer are.)
    uint3 bin_of(uint n, uint rank) const {
        meet();
        const uint each = n / kThreads, top = n - 1 - tid * each;
        uint mine = 0;
        for (uint j = 0; j < each; ++j) mine += atomic_load_explicit(bins + (top - j), memory_order_relaxed);
        uint above = simd_prefix_exclusive_sum(mine);
        const uint all = simd_sum(mine);
        if (lane == 0) shared[sg] = all;
        meet();
        TSG_UNROLL for (ushort i = 0; i < 8; ++i) above += i < sg ? shared[i] : 0;
        uint3 found = uint3(0, above + mine, 0);
        bool here = above < rank && above + mine >= rank;
        if (here) for (uint j = 0; j < each; ++j) {
            const uint c = atomic_load_explicit(bins + (top - j), memory_order_relaxed);
            if (above + c >= rank) { found = uint3(top - j, above, c); break; }
            above += c;
        }
        meet();
        if (here) { shared[8] = found.x; shared[9] = found.y; shared[10] = found.z; }
        else if (tid == kThreads - 1 && found.y < rank) { shared[8] = 0; shared[9] = found.y; shared[10] = 0; }
        meet();
        found = uint3(shared[8], shared[9], shared[10]);
        meet();
        return found;
    }
};

// By the bits of the scores: the edge's value, eight at a time, each over the whole row.
static inline void tsg_picks_by_bits(thread const TsgTeam& team, device const float* score, device int* out, uint n, uint top) {
    const uint tid = team.tid;
    const ushort lane = team.lane, sg = team.sg;
    threadgroup uint* shared = team.shared;
    uint high_bits = 0, above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        team.clear(kThreads);
        for (uint i = tid; i < n; i += kThreads) {
            const float x = score[i];
            const uint u = x > -INFINITY ? tsg_in_order(x) : 0u;
            if (shift == 24 || u >> (shift + 8) == high_bits) team.count(u >> shift & 255u);
        }
        const uint3 edge = team.bin_of(kThreads, top - above);
        high_bits = high_bits << 8 | edge.x;
        above += edge.y;
    }
    // Those above it, and the first of its equals. A row that sees too few has -inf (0) there: no pick.
    const uint share = (n + kThreads - 1) / kThreads, begin = min(tid * share, n), stop = min(begin + share, n);
    uint more = 0, same = 0;
    for (uint i = begin; i < stop; ++i) {
        const float x = score[i];
        const uint u = x > -INFINITY ? tsg_in_order(x) : 0u;
        more += u > high_bits;
        same += u == high_bits;
    }
    uint at = simd_prefix_exclusive_sum(more), equal = simd_prefix_exclusive_sum(same);
    const uint all_more = simd_sum(more), all_same = simd_sum(same);
    if (lane == 0) { shared[sg * 2] = all_more; shared[sg * 2 + 1] = all_same; }
    team.meet();
    TSG_UNROLL for (ushort i = 0; i < 8; ++i) if (i < sg) { at += shared[i * 2]; equal += shared[i * 2 + 1]; }
    equal += above;
    for (uint i = begin; i < stop; ++i) {
        const float x = score[i];
        const uint u = x > -INFINITY ? tsg_in_order(x) : 0u;
        if (u > high_bits) out[at++] = int(i);
        else if (u == high_bits) { if (equal < top) out[equal] = high_bits != 0 ? int(i) : -1; ++equal; }
    }
}

// A threadgroup a row: its best pools, `top` of them, in no order; -1 where it sees fewer.
kernel void tsg_prompt_picks_top(constant TsgPicksArgs& a [[buffer(0)]], device const float* scores [[buffer(1)]], device int* picks [[buffer(2)]],
                                 threadgroup atomic_uint* bins [[threadgroup(0)]], threadgroup float* value [[threadgroup(1)]], threadgroup uint* pool [[threadgroup(2)]],
                                 threadgroup uint* shared [[threadgroup(3)]], threadgroup atomic_uint* counters [[threadgroup(4)]],
                                 uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = a.first + tg;
    if (row >= a.rows) return;
    device const float* score = scores + ulong(tg) * a.stride;
    device int* out = picks + ulong(row) * a.top;
    const uint n = MASKED ? a.pools : tsg_seen(a, row);
    if (!MASKED && n <= a.top) {
        for (uint i = tid; i < a.top; i += kThreads) out[i] = i < n ? int(i) : -1;
        return;
    }
    const TsgTeam team{tid, lane, sg, bins, shared};
    // From what value on: about halfway between as many as it wants and as many as there is room for.
    float from = -INFINITY;
    if (n > kKept) {
        float low = INFINITY, high = -INFINITY, x[kSample / kThreads];
        TSG_UNROLL for (uint i = 0; i < kSample / kThreads; ++i) {
            x[i] = score[ulong(i * kThreads + tid) * n / kSample];
            if (x[i] > -INFINITY) { low = min(low, x[i]); high = max(high, x[i]); }
        }
        const float2 ends = team.range(low, high);
        if (ends.x < ends.y) {
            const float scale = float(kBins - 1) / (ends.y - ends.x);
            team.clear(kBins);
            TSG_UNROLL for (uint i = 0; i < kSample / kThreads; ++i) if (x[i] > -INFINITY) team.count(min(uint((x[i] - ends.x) * scale), kBins - 1));
            const uint want = max(ulong(1), ulong(a.top + kKept) / 2 * kSample / n);
            from = ends.x + float(team.bin_of(kBins, want).x) / scale;
        }
    }
    // Those from there on, in the one reading of the row.
    if (tid == 0) for (ushort i = 0; i < 3; ++i) atomic_store_explicit(counters + i, 0u, memory_order_relaxed);
    team.meet();
    float low = INFINITY, high = -INFINITY;
    for (uint i = tid * 16; i < n; i += kThreads * 16) {
        // Four reads on their way at a time: one at a time a thread waits for memory most of its life.
        float4 x[4]; bool4 take[4];
        uint mine = 0;
        TSG_UNROLL for (ushort j = 0; j < 4; ++j) x[j] = ((device const float4*)(score + i))[j];
        TSG_UNROLL for (ushort j = 0; j < 4; ++j) {
            take[j] = x[j] >= from && x[j] > -INFINITY && i + j * 4 + uint4(0, 1, 2, 3) < n;
            mine += uint(take[j].x) + uint(take[j].y) + uint(take[j].z) + uint(take[j].w);
        }
        if (mine == 0) continue;
        uint at = atomic_fetch_add_explicit(counters, mine, memory_order_relaxed);
        TSG_UNROLL for (ushort j = 0; j < 4; ++j) TSG_UNROLL for (ushort e = 0; e < 4; ++e) if (take[j][e]) {
            if (at < kKept) { value[at] = x[j][e]; pool[at] = i + j * 4 + e; low = min(low, x[j][e]); high = max(high, x[j][e]); }
            ++at;
        }
    }
    const float2 ends = team.range(low, high);
    const uint kept = atomic_load_explicit(counters, memory_order_relaxed);
    bool settled = false;
    if (kept <= a.top && from == -INFINITY) {             // all it sees (`from` is no number where the sample held infinities)
        for (uint i = tid; i < a.top; i += kThreads) out[i] = i < kept ? int(pool[i]) : -1;
        return;
    }
    if (kept >= a.top && kept <= kKept) {
        const float scale = ends.x < ends.y ? float(kBins - 1) / (ends.y - ends.x) : 0.0f;
        const auto bin_of = [&](float x) { return min(uint((x - ends.x) * scale), kBins - 1); };
        team.clear(kBins);
        for (uint i = tid; i < kept; i += kThreads) team.count(bin_of(value[i]));
        const uint3 edge = team.bin_of(kBins, a.top);
        if (edge.z <= kEdge) {
            // Those above the edge's bin are in; of those in it, the best.
            for (uint i = tid; i < kept; i += kThreads) {
                const uint b = bin_of(value[i]);
                if (b > edge.x) out[atomic_fetch_add_explicit(counters + 1, 1u, memory_order_relaxed)] = int(pool[i]);
                else if (b == edge.x) atomic_store_explicit(bins + atomic_fetch_add_explicit(counters + 2, 1u, memory_order_relaxed), i, memory_order_relaxed);
            }
            team.meet();
            if (tid < edge.z) {
                const uint mine = atomic_load_explicit(bins + tid, memory_order_relaxed);
                uint better = 0;
                for (uint i = 0; i < edge.z; ++i) {
                    const uint other = atomic_load_explicit(bins + i, memory_order_relaxed);
                    better += value[other] > value[mine] || (value[other] == value[mine] && pool[other] < pool[mine]);
                }
                if (better < a.top - edge.y) out[edge.y + better] = int(pool[mine]);
            }
            settled = true;
        }
    }
    if (settled) return;
    tsg_picks_by_bits(team, score, out, n, a.top);
}

// The same where it wants more than find room in threadgroup memory. Its bins cover the ends of a sample; what lies beyond them counts at the ends.
kernel void tsg_prompt_picks_many(constant TsgPicksArgs& a [[buffer(0)]], device const float* scores [[buffer(1)]], device int* picks [[buffer(2)]],
                                  threadgroup atomic_uint* bins [[threadgroup(0)]], threadgroup uint* shared [[threadgroup(1)]], threadgroup atomic_uint* counters [[threadgroup(2)]],
                                  uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = a.first + tg;
    if (row >= a.rows) return;
    device const float* score = scores + ulong(tg) * a.stride;
    device int* out = picks + ulong(row) * a.top;
    const uint n = MASKED ? a.pools : tsg_seen(a, row);
    if (!MASKED && n <= a.top) {
        for (uint i = tid; i < a.top; i += kThreads) out[i] = i < n ? int(i) : -1;
        return;
    }
    const TsgTeam team{tid, lane, sg, bins, shared};
    float low = INFINITY, high = -INFINITY;
    TSG_UNROLL for (uint i = 0; i < kSample / kThreads; ++i) {
        const float x = score[ulong(i * kThreads + tid) * n / kSample];
        if (x > -INFINITY) { low = min(low, x); high = max(high, x); }
    }
    const float2 ends = team.range(low, high);
    const float scale = float(kBins - 1) / (ends.y - ends.x);
    if (ends.x < ends.y && ends.y < INFINITY && scale < INFINITY) {
        const auto bin_of = [&](float4 x) { return uint4(clamp((x - ends.x) * scale, 0.0f, float(kBins - 1))); };
        team.clear(kBins);
        for (uint i = tid * 16; i < n; i += kThreads * 16) {
            float4 x[4];
            TSG_UNROLL for (ushort j = 0; j < 4; ++j) x[j] = ((device const float4*)(score + i))[j];
            TSG_UNROLL for (ushort j = 0; j < 4; ++j) {
                const uint4 bin = bin_of(x[j]);
                TSG_UNROLL for (ushort e = 0; e < 4; ++e) if (x[j][e] > -INFINITY && i + j * 4 + e < n) team.count(bin[e]);
            }
        }
        const uint3 edge = team.bin_of(kBins, a.top);
        const bool every = edge.y + edge.z < a.top;   // it sees fewer than it may pick
        if (every || edge.z <= kEdge) {
            // Those above the edge's bin are in; of those in it, the best.
            if (tid == 0) for (ushort i = 0; i < 2; ++i) atomic_store_explicit(counters + i, 0u, memory_order_relaxed);
            team.meet();
            for (uint i = tid * 16; i < n; i += kThreads * 16) {
                float4 x[4]; bool4 take[4], near[4];
                uint mine = 0;
                TSG_UNROLL for (ushort j = 0; j < 4; ++j) x[j] = ((device const float4*)(score + i))[j];
                TSG_UNROLL for (ushort j = 0; j < 4; ++j) {
                    const uint4 bin = bin_of(x[j]);
                    const bool4 live = x[j] > -INFINITY && i + j * 4 + uint4(0, 1, 2, 3) < n;
                    take[j] = live && (every || bin > edge.x);
                    near[j] = live && !take[j] && bin == edge.x;
                    mine += uint(take[j].x) + uint(take[j].y) + uint(take[j].z) + uint(take[j].w);
                }
                uint at = mine != 0 ? atomic_fetch_add_explicit(counters, mine, memory_order_relaxed) : 0;
                TSG_UNROLL for (ushort j = 0; j < 4; ++j) TSG_UNROLL for (ushort e = 0; e < 4; ++e) {
                    if (take[j][e]) out[at++] = int(i + j * 4 + e);
                    if (near[j][e]) {
                        const uint slot = atomic_fetch_add_explicit(counters + 1, 1u, memory_order_relaxed);
                        atomic_store_explicit(bins + slot, i + j * 4 + e, memory_order_relaxed);
                        atomic_store_explicit(bins + kEdge + slot, as_type<uint>(x[j][e]), memory_order_relaxed);
                    }
                }
            }
            team.meet();
            if (every) for (uint i = edge.y + tid; i < a.top; i += kThreads) out[i] = -1;
            else if (tid < edge.z) {
                const uint mine = atomic_load_explicit(bins + tid, memory_order_relaxed);
                const float x = as_type<float>(atomic_load_explicit(bins + kEdge + tid, memory_order_relaxed));
                uint better = 0;
                for (uint i = 0; i < edge.z; ++i) {
                    const float y = as_type<float>(atomic_load_explicit(bins + kEdge + i, memory_order_relaxed));
                    better += y > x || (y == x && atomic_load_explicit(bins + i, memory_order_relaxed) < mine);
                }
                if (better < a.top - edge.y) out[edge.y + better] = int(mine);
            }
            return;
        }
    }
    tsg_picks_by_bits(team, score, out, n, a.top);
}
