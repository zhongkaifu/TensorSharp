// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The attention of a prompt's rows over F16 caches on the tensor API (tsg_metal_prompt_attn.h; TSG_GRAPH_PROMPT_ATTENTION): each row over
// the cells chosen for it (tsg_prompt_attn_list, then tsg_prompt_attn), or over every cell its mask leaves it (tsg_prompt_attn alone).
//
// A threadgroup takes 32 fused rows of a key/value head, ROWS of the step's by its HEADS query heads, over the cells that any of them
// sees; a cell that a row does not see has no weight in it. Neighbouring rows choose much the same cells: four neighbours of an
// 11,000-token prompt chose 1.1 to 1.7 times one row's between them. Cells come in blocks of four, as the runtime chooses them.
//
// The threadgroup's simdgroups, one for 32 of the head's dimensions, share the work in two ways. Of every 16 cells times their
// number, each scores 16 over the whole head: the keys come from the cache as the lanes' registers want them, the queries from
// threadgroup memory. Then each sums its own 32 dimensions of the values over all of the cells, in its registers from one step to the
// next. So a key is read once for 32 fused rows, a value too, and nothing but the weights goes through memory in between.
//
// The softmax is ggml's: weights against a reference that moves only when a row's best score passes it by more than 8 (e^8 is a half).

constant ushort RUNS [[function_constant(0)]];       // simdgroups a threadgroup: a head's dimensions / 32, an even number
constant ushort HEADS [[function_constant(1)]];      // the fused rows of one of the step's rows: its share of query heads, up to a power of two
constant bool LISTED [[function_constant(2)]];       // over the lists' cells
constant bool MASKED [[function_constant(3)]];       // the mask is given by its values, which are added to the scores
constant ushort ROWS = 32 / HEADS;

struct TsgPromptAttnArgs {
    uint rows, heads, share, width;       // the step's rows; query heads, and those of a key/value head; from one tile's list to the next
    int start, floor;                     // not MASKED: row r sees the cells [floor, start + r]
    uint cells;                           // the window's, a row of the mask
    uint k_row, k_head, v_row, v_head;    // the caches' steps in halves, by cell and by head
    uint q_row, q_head;                   // the queries' in floats, by row and by head
    float scale;
};

struct TsgPromptListArgs {
    uint rows, cells, width, blocks;      // the step's rows, the window's cells; from one tile's list to the next; blocks a pass
    uint top, pools, pool_cells, extras;  // picks a row, of so many pools of so many cells (0: a pick is a cell itself); further cells a row
    uint pick_row, score_row, pool_row, extra_row;   // steps in values from one row to the next (score_row 0: no scores)
    int start, floor;                     // as above
};

#define TSG_UNROLL _Pragma("clang loop unroll(full)")
constant constexpr uint kListThreads = 256;

// The cells some rows of a tile chose, a word a block: bit 4 r + c is cell c of the block in the tile's row r.
struct TsgKept {
    threadgroup atomic_uint* words; uint first, end;     // the pass's blocks
    uint at, bits;                                       // not written yet: a pool's cells are mostly one block's
    void flush() { if (bits != 0) atomic_fetch_or_explicit(words + (at - first), bits, memory_order_relaxed); bits = 0; }
    void keep(uint cell, ushort r) {
        const uint block = cell / 4;
        if (block < first || block >= end) return;
        if (block != at) { flush(); at = block; }
        bits |= 1u << (r * 4 + cell % 4);
    }
};

// A tile's cells as an ascending list of (block, its cells by row). A row's are those its picks name, unless the pick's score is -inf or
// NaN, and its further ones, each where the mask is open: what GGML_OP_TOP_K_MASK leaves of a mask's row.
kernel void tsg_prompt_attn_list(constant TsgPromptListArgs& a [[buffer(0)]], device const int* picks [[buffer(1)]],
                                 device const float* scores [[buffer(2)]], device const int* pools [[buffer(3)]],
                                 device const int* extras [[buffer(4)]], device const half* mask [[buffer(5)]],
                                 device uint2* list [[buffer(6)]], device uint* count [[buffer(7)]],
                                 threadgroup atomic_uint* words [[threadgroup(0)]], threadgroup uint* counts [[threadgroup(1)]],
                                 uint tile [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    device uint2* mine = list + ulong(tile) * a.width;
    const uint blocks = (a.cells + 3) / 4, step = max(a.pool_cells, 1u);
    uint base = 0;
    for (uint first = 0; first < blocks && base < a.width; first += a.blocks) {
        const uint held = min(a.blocks, blocks - first);
        for (uint w = tid; w < held; w += kListThreads) atomic_store_explicit(words + w, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        TsgKept kept{words, first, first + held, ~0u, 0u};
        for (ushort r = 0; r < ROWS; ++r) {
            const uint row = tile * ROWS + r;
            if (row >= a.rows) break;
            device const half* open = mask + ulong(row) * a.cells;
            const uint low = MASKED ? 0u : uint(a.floor), high = MASKED ? a.cells : min(a.cells, uint(a.start) + row + 1);
            device const int* named = picks + ulong(row) * a.pick_row;
            device const float* score = scores + ulong(row) * a.score_row;
            for (uint i = tid; i < a.top; i += kListThreads) {
                const int pick = named[i];
                if (uint(pick) >= a.pools || (a.score_row != 0 && !(score[pick] > -INFINITY))) continue;
                for (uint j = 0; j < step; ++j) {
                    const uint cell = uint(a.pool_cells != 0 ? pools[ulong(pick) * a.pool_row + j] : pick);
                    if (cell >= low && cell < high && (!MASKED || open[cell] > -INFINITY)) kept.keep(cell, r);
                }
            }
            for (uint i = tid; i < a.extras; i += kListThreads) {
                const uint cell = uint(extras[ulong(row) * a.extra_row + i]);
                if (cell >= low && cell < high && (!MASKED || open[cell] > -INFINITY)) kept.keep(cell, r);
            }
        }
        kept.flush();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint share = (held + kListThreads - 1) / kListThreads, lo = min(tid * share, held), hi = min(lo + share, held);
        uint found = 0;
        for (uint w = lo; w < hi; ++w) found += atomic_load_explicit(words + w, memory_order_relaxed) != 0;
        uint at = base + simd_prefix_exclusive_sum(found);
        const uint all = simd_sum(found);
        if (lane == 0) counts[sg] = all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < kListThreads / 32; ++i) {
            if (i < sg) at += counts[i];
            base += counts[i];
        }
        for (uint w = lo; w < hi && at < a.width; ++w)
            if (const uint cells = atomic_load_explicit(words + w, memory_order_relaxed); cells != 0) mine[at++] = uint2(first + w, cells);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) count[tile] = min(base, a.width);
}

template <int Columns, bool Turned>
struct TsgPromptProduct {
    static constexpr constant matmul2d_descriptor form =
        matmul2d_descriptor(32, Columns, 32, false, Turned, false, matmul2d_descriptor::mode::multiply_accumulate);
    typedef matmul2d<form, execution_simdgroup> op;
};
typedef TsgPromptProduct<16, true>::op TsgPromptScore;   // 32 fused rows by 16 cells, over 32 dimensions of the head
typedef TsgPromptProduct<32, false>::op TsgPromptSum;    // 32 fused rows by 32 dimensions of the head, over 32 cells

// A lane's elements of the products' matrices: four neighbours along the first axis, from .x on, in line .y of eight; further quads of it
// lie 16 on along the first axis or 8 lines on. By the number of a lane's element, i of a quad:
//   32 rows, 32 columns: 16 (r / 2) + 8 c + 4 (r % 2) + i  is column 16 c + x + i of row 8 r + y   the left operands, the sums, the values
//   32 rows, 16 columns: 4 r + i, the same                                                         the scores
//   16 cells by 32 dimensions, turned: 8 c + 4 l + i  is dimension 16 c + x + i of cell 8 l + y    the keys
static inline ushort2 tsg_prompt_lane(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4, ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <typename Tensor>
static inline bool tsg_prompt_keeps(thread Tensor& t, ushort2 at, ushort columns, ushort lines) {
    bool ok = t.get_capacity() == columns * lines / 32;
    for (ushort l = 0; ok && l < lines / 8; ++l)
        for (ushort c = 0; ok && c < columns / 16; ++c)
            for (ushort i = 0; ok && i < 4; ++i) {
                const ushort n = (lines == 32 ? l / 2 * (columns / 2) + c * 8 + l % 2 * 4 : c * 8 + l * 4) + i;
                const auto e = t.get_multidimensional_index(n);
                ok = t.is_valid_element(n) && uint(e[0]) == uint(c * 16 + at.x + i) && uint(e[1]) == uint(l * 8 + at.y);
            }
    return ok;
}

// Tells the host whether this device keeps the matrices so.
kernel void tsg_prompt_attn_layout(device atomic_uint* wrong [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort width [[threads_per_simdgroup]]) {
    const ushort2 at = tsg_prompt_lane(lane);
    TsgPromptScore score;
    TsgPromptSum sum;
    auto sq = score.get_left_input_cooperative_tensor<half, half, float>();
    auto sk = score.get_right_input_cooperative_tensor<half, half, float>();
    auto s = score.get_destination_cooperative_tensor<decltype(sq), decltype(sk), float>();
    auto w = sum.get_left_input_cooperative_tensor<half, half, float>();
    auto sv = sum.get_right_input_cooperative_tensor<half, half, float>();
    auto o = sum.get_destination_cooperative_tensor<decltype(w), decltype(sv), float>();
    const bool ok = width == 32 && tsg_prompt_keeps(sq, at, 32, 32) && tsg_prompt_keeps(sk, at, 32, 16) && tsg_prompt_keeps(s, at, 16, 32)
        && tsg_prompt_keeps(w, at, 32, 32) && tsg_prompt_keeps(sv, at, 32, 32) && tsg_prompt_keeps(o, at, 32, 32);
    if (!ok) atomic_fetch_add_explicit(wrong, 1, memory_order_relaxed);
}

static inline uint4 tsg_pack(half4 x, half4 y) { return uint4(as_type<uint2>(x), as_type<uint2>(y)); }
struct TsgPair { half4 x[2]; };
static inline TsgPair tsg_unpack(uint4 w) { return TsgPair{{as_type<half4>(w.xy), as_type<half4>(w.zw)}}; }

// Threadgroup (x, y): rows ROWS x and on over key/value head y, RUNS simdgroups. y [head's dimensions, query heads, rows].
kernel void tsg_prompt_attn(constant TsgPromptAttnArgs& a [[buffer(0)]], device const float* q [[buffer(1)]],
                            device const half* k [[buffer(2)]], device const half* v [[buffer(3)]],
                            device const uint2* lists [[buffer(4)]], device const uint* counts [[buffer(5)]],
                            device const half* mask [[buffer(6)]], device float* y [[buffer(7)]],
                            threadgroup uint4* staged [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint4* queries = staged;                                         // [32 dimensions][quarter of the rows][lane]
    threadgroup uint4* weights = queries + RUNS * 4 * 32;                        // [16 cells][half of the rows][lane]
    threadgroup float4* tops = (threadgroup float4*)(weights + RUNS * 2 * 32);   // [simdgroup][row of a quarter], by quarter
    const ushort2 at = tsg_prompt_lane(lane);
    const uint tile = tg.x * ROWS, last = min(tile + ROWS, a.rows) - 1, D = RUNS * 32;
    device const half* keys = k + ulong(tg.y) * a.k_head;
    device const half* values = v + ulong(tg.y) * a.v_head;
    // This lane's fused rows, one of each quarter.
    uint row[4], head[4];
    ushort shift[4];                                                             // the row's bits in a list's entry
    bool live[4];
    TSG_UNROLL for (ushort i = 0; i < 4; ++i) {
        const ushort r = at.y + 8 * i;
        row[i] = tile + r / HEADS;
        head[i] = tg.y * a.share + r % HEADS;
        shift[i] = r / HEADS * 4;
        live[i] = row[i] < a.rows && r % HEADS < a.share;
        half4 x[2] = {half4(0.0h), half4(0.0h)};
        if (live[i]) TSG_UNROLL for (ushort c = 0; c < 2; ++c)
            x[c] = half4(float4(*(device const packed_float4*)(q + ulong(head[i]) * a.q_head + ulong(row[i]) * a.q_row + sg * 32 + c * 16 + at.x)) * a.scale);
        queries[(sg * 4 + i) * 32 + lane] = tsg_pack(x[0], x[1]);
    }

    // The tile's cells: entry e of its list, (block, its cells by row), or every block from the first cell that a row of it sees to the last.
    int low = MASKED ? 0 : a.floor, high = min(MASKED ? int(a.cells) - 1 : a.start + int(last), int(a.cells) - 1);
    if (MASKED && !LISTED) {
        threadgroup int2* ends = (threadgroup int2*)tops;
        int first = high + 1, end = -1;
        for (uint r = tile; r <= last; ++r)
            for (uint c = sg * 32 + lane; c < a.cells; c += D)
                if (mask[ulong(r) * a.cells + c] > -INFINITY) { first = min(first, int(c)); end = max(end, int(c)); }
        first = simd_min(first);
        end = simd_max(end);
        if (lane == 0) ends[sg] = int2(first, end);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < RUNS; ++i) { first = min(first, ends[i].x); end = max(end, ends[i].y); }
        low = first;
        high = end;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint2* list = lists + ulong(tg.x) * a.width;
    const uint n = LISTED ? counts[tg.x] : high < low ? 0u : uint(high / 4 - low / 4 + 1);
    // The cell a lane reads for cell c of an entry: one that no row sees is another of the tile's, so what lies in the cache there never matters.
    const auto cell_of = [&](uint e, ushort c) -> uint {
        if (!LISTED) return uint(clamp((low / 4 + int(min(e, n - 1))) * 4 + int(c), low, high));
        const uint2 entry = list[e < n ? e : 0u];
        uint seen = entry.y | entry.y >> 16;
        seen = (seen | seen >> 8);
        seen = (seen | seen >> 4) & 15u;
        return entry.x * 4 + ((seen >> c & 1u) != 0 ? uint(c) : ctz(seen));
    };

    TsgPromptScore score;
    TsgPromptSum sum;
    auto sq = score.get_left_input_cooperative_tensor<half, half, float>();
    auto sk = score.get_right_input_cooperative_tensor<half, half, float>();
    auto w = sum.get_left_input_cooperative_tensor<half, half, float>();
    auto sv = sum.get_right_input_cooperative_tensor<half, half, float>();
    auto o = sum.get_destination_cooperative_tensor<decltype(w), decltype(sv), float>();
    TSG_UNROLL for (ushort i = 0; i < 32; ++i) o[i] = 0.0f;
    float4 most = -1e30f, total = 0.0f;                                          // by quarter: the reference, and the sum of the weights
    for (uint e = 0; e < n; e += RUNS * 4) {
        // Sixteen cells' scores.
        const uint own = e + sg * 4;
        auto s = score.get_destination_cooperative_tensor<decltype(sq), decltype(sk), float>();
        TSG_UNROLL for (ushort i = 0; i < 16; ++i) s[i] = 0.0f;
        if (own < n) {
            device const half* key[2];
            TSG_UNROLL for (ushort l = 0; l < 2; ++l) key[l] = keys + ulong(cell_of(own + l * 2 + at.y / 4, at.y % 4)) * a.k_row + at.x;
            for (ushort run = 0; run < RUNS; ++run) {
                TSG_UNROLL for (ushort i = 0; i < 4; ++i) {
                    const TsgPair x = tsg_unpack(queries[(run * 4 + i) * 32 + lane]);
                    TSG_UNROLL for (ushort c = 0; c < 2; ++c) TSG_UNROLL for (ushort j = 0; j < 4; ++j) sq[i / 2 * 16 + c * 8 + i % 2 * 4 + j] = x.x[c][j];
                }
                TSG_UNROLL for (ushort l = 0; l < 2; ++l) TSG_UNROLL for (ushort c = 0; c < 2; ++c) {
                    const half4 x = half4(*(device const packed_half4*)(key[l] + run * 32 + c * 16));
                    TSG_UNROLL for (ushort j = 0; j < 4; ++j) sk[c * 8 + l * 4 + j] = x[j];
                }
                score.run(sq, sk, s);
            }
        }
        // Their weights.
        const uint b = own + at.x / 4;
        const uint2 entry = !LISTED ? uint2(uint(low / 4) + b, 0u) : b < n ? list[b] : uint2(0u);
        float4 x[4], top;
        TSG_UNROLL for (ushort i = 0; i < 4; ++i) {
            const int4 cell = int(entry.x * 4) + int4(0, 1, 2, 3);
            const bool4 seen = live[i] && (LISTED ? (uint4(entry.y >> shift[i]) & uint4(1, 2, 4, 8)) != 0
                                                  : cell >= low && cell <= (MASKED ? high : min(high, a.start + int(row[i]))));
            float4 to = float4(s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]);
            if (MASKED) TSG_UNROLL for (ushort j = 0; j < 4; ++j) if (seen[j]) to[j] += float(mask[ulong(row[i]) * a.cells + uint(cell[j])]);
            x[i] = select(float4(-1e30f), to, seen);
            top[i] = max(max(x[i].x, x[i].y), max(x[i].z, x[i].w));
        }
        top = max(top, simd_shuffle_xor(top, ushort(1)));
        top = max(top, simd_shuffle_xor(top, ushort(8)));
        if (at.x == 0) tops[sg * 8 + at.y] = top;
        half4 p[4];
        const auto weigh = [&]() {
            TSG_UNROLL for (ushort i = 0; i < 4; ++i) p[i] = select(half4(0.0h), half4(fast::exp(x[i] - most[i])), x[i] > -1e29f);
            TSG_UNROLL for (ushort h = 0; h < 2; ++h) weights[(sg * 2 + h) * 32 + lane] = tsg_pack(p[h * 2], p[h * 2 + 1]);
        };
        if (e != 0) weigh();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 best = tops[at.y];
        TSG_UNROLL for (ushort i = 1; i < RUNS; ++i) best = max(best, tops[i * 8 + at.y]);
        const bool4 moved = best > most + 8.0f;
        if (e == 0 || simd_any(any(moved))) {                                    // (all simdgroups find the same)
            const float4 keep = select(float4(1.0f), fast::exp(most - best), moved);
            most = select(most, best, moved);
            total *= keep;
            TSG_UNROLL for (ushort i = 0; i < 4; ++i) TSG_UNROLL for (ushort c = 0; c < 2; ++c) TSG_UNROLL for (ushort j = 0; j < 4; ++j)
                o[i / 2 * 16 + c * 8 + i % 2 * 4 + j] *= keep[i];
            weigh();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        TSG_UNROLL for (ushort i = 0; i < 4; ++i) total[i] += dot(float4(p[i]), 1.0f);
        // This simdgroup's dimensions of the values, 32 cells at a time.
        for (ushort t = 0; t < RUNS / 2; ++t) {
            if (e + t * 8 >= n) break;
            TSG_UNROLL for (ushort c = 0; c < 2; ++c) TSG_UNROLL for (ushort h = 0; h < 2; ++h) {
                const TsgPair z = tsg_unpack(weights[((t * 2 + c) * 2 + h) * 32 + lane]);
                TSG_UNROLL for (ushort r = 0; r < 2; ++r) TSG_UNROLL for (ushort j = 0; j < 4; ++j) w[h * 16 + c * 8 + r * 4 + j] = z.x[r][j];
            }
            TSG_UNROLL for (ushort l = 0; l < 4; ++l) {
                device const half* value = values + ulong(cell_of(e + t * 8 + l * 2 + at.y / 4, at.y % 4)) * a.v_row + sg * 32 + at.x;
                TSG_UNROLL for (ushort c = 0; c < 2; ++c) {
                    const half4 z = half4(*(device const packed_half4*)(value + c * 16));
                    TSG_UNROLL for (ushort j = 0; j < 4; ++j) sv[l / 2 * 16 + c * 8 + l % 2 * 4 + j] = z[j];
                }
            }
            sum.run(w, sv, o);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The rows' whole weight, from every simdgroup's cells.
    total += simd_shuffle_xor(total, ushort(1));
    total += simd_shuffle_xor(total, ushort(8));
    if (at.x == 0) tops[sg * 8 + at.y] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = tops[at.y];
    TSG_UNROLL for (ushort i = 1; i < RUNS; ++i) total += tops[i * 8 + at.y];
    TSG_UNROLL for (ushort i = 0; i < 4; ++i) if (live[i]) TSG_UNROLL for (ushort c = 0; c < 2; ++c) {
        const ushort j = i / 2 * 16 + c * 8 + i % 2 * 4;
        const float4 x = float4(o[j], o[j + 1], o[j + 2], o[j + 3]);
        *(device packed_float4*)(y + (ulong(row[i]) * a.heads + head[i]) * D + sg * 32 + c * 16 + at.x) = packed_float4(total[i] > 0.0f ? x / total[i] : 0.0f);
    }
}
