// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_step_attn.h; the kernels are tsm/kernels/tsg_step_attn.metal.
#include "tsg_metal_step_attn.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

#include "tsg_step_attn_source.inc"

namespace
{
    constexpr const char* kWho = "step attention";
    constexpr std::int64_t kIndexWidth = tsg::kMetalStepAttnIndexWidth, kIndexHeads = tsg::kMetalStepAttnIndexHeads, kBlock = tsg::kMetalStepAttnBlock;
    constexpr std::int64_t kLines = 64;               // the query heads of a tile, over one key/value head
    constexpr std::int64_t kShares = 32;              // the most shares of a row's cells (tsg_step_attn_merge)
    constexpr std::int64_t kShareCells = 128, kWideShareCells = 512, kWideThreadgroups = 40;
    constexpr std::int64_t kListShare = 192;          // cells of a share of a row's list of blocks, or twice as many, and so on
    constexpr std::int64_t kWordCells = 32 * kBlock, kScoreBlocks = 64;   // of a word of a row's marks, and of a threadgroup's scores
    constexpr std::int64_t kWindow = std::int64_t(1) << 20;   // the most cells of a cache that rows see
    constexpr std::size_t kLanes = tsg::kMetalStepAttnLanes, kRows = kLanes * tsg::kMetalStepAttnRows;
    constexpr NSUInteger kSimd = 32;

    // tsg_step_attn.metal's argument blocks, byte for byte.
    struct Args
    {
        std::uint32_t rows, heads, kv_heads, ld_q, ld_k, ld_v, ld_g, head, gated, turned;
        float eps, base, freq, amp, scale;
        std::uint32_t share, ld_a, ask, kept, words, listed_from, list_share;
    };
    struct Lane { std::uint64_t k, v, cells, index; std::uint32_t first, rows, capacity, pad; };
    struct Tile { std::uint16_t lane, first, rows, pad; };
    struct IndexArgs { std::uint32_t ratio, turned; float eps, base, freq, amp; };
    struct IndexLane { std::uint64_t cache, cells, positions; std::uint32_t first, rows, blocks, pad; };
    static_assert(sizeof(Args) == 88 && sizeof(Lane) == 48 && sizeof(Tile) == 8 && sizeof(IndexArgs) == 24 && sizeof(IndexLane) == 40, "tsg_step_attn.metal");
    static_assert(kLanes * sizeof(Lane) <= 4096 && kLanes * sizeof(IndexLane) <= 4096 && kRows <= 4096, "a table goes in the encoder's own bytes");

    // In pairs, for heads of 128 and of 256: what every attention has, its tiles and their merge by what its rows see; then an index's own.
    enum Kernel { PREP = 0, TILES = 2, RING_TILES = 4, SELECTED_TILES = 6, LISTED_TILES = 8, MERGE = 10, RING_MERGE = 12, INDEX = 14, ASK, SCORE, MARK };

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgStepAttnSource,
                                         { "tsg_step_attn_prep_128", "tsg_step_attn_prep_256",
                                           "tsg_step_attn_tiles_128", "tsg_step_attn_tiles_256",
                                           "tsg_step_attn_tiles_128_ring", "tsg_step_attn_tiles_256_ring",
                                           "tsg_step_attn_tiles_128_selected", "tsg_step_attn_tiles_256_selected",
                                           "tsg_step_attn_tiles_128_listed", "tsg_step_attn_tiles_256_listed",
                                           "tsg_step_attn_merge_128", "tsg_step_attn_merge_256",
                                           "tsg_step_attn_merge_128_ring", "tsg_step_attn_merge_256_ring",
                                           "tsg_step_index_keys", "tsg_step_attn_ask", "tsg_step_attn_score", "tsg_step_attn_mark" },
                                         256, kSimd, "a step's attention runs as ggml's ops" };
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    std::size_t halves(std::int64_t n) { return static_cast<std::size_t>(n) * 2; }

    // The cells of a share for a row that ends at `end`, from `share` on (tsg_step_attn_share), and the shares it then has.
    std::int64_t share_to(std::int64_t share, std::int64_t end) { while (share * kShares < end) share *= 2; return share; }
    std::int64_t shares_to(std::int64_t share, std::int64_t end) { share = share_to(share, end); return (end + share - 1) / share; }

    // Where a selecting row ends that goes over the list of its own blocks instead of its sequence's cells: far enough that those cost more. In a
    // product of sixteen lines a list has the query heads of its row alone, the sequence's cells those of as many rows as fit. The rule knows only
    // the layer's shape and the row's own cell, so that a row's sums are the same beside any others.
    std::int64_t listed_from(const tsg_metal_step_attn& a)
    {
        const std::int64_t group = a.heads / a.kv_heads, lines = (group + 15) / 16 * 16;
        return a.kept > 0 ? a.kept * kBlock * lines / group * 5 / 4 + 1 : std::int64_t(UINT32_MAX);
    }
    std::int64_t list_cells(const tsg_metal_step_attn& a) { return (a.kept + 1) * kBlock; }

    // One past the last cell that each of the step's rows sees in this run, by its inputs, which are in place when it is encoded; empty
    // where the host cannot read them.
    std::vector<std::int64_t> row_ends(const tsg_metal_step_attn& a)
    {
        std::vector<std::int64_t> ends;
        if (a.ring)
        {
            if (!tsg::metal_host_visible(a.spans)) return {};
            const auto* spans = static_cast<const std::int32_t*>(a.spans->data);
            for (std::int64_t i = 0; i < ggml_nelements(a.spans); i += 2) ends.push_back(std::min(a.window, std::int64_t(spans[i]) + spans[i + 1]));
            return ends;
        }
        for (const auto& l : a.lanes)
        {
            if (!tsg::metal_host_visible(l.cells)) return {};
            const auto* cells = static_cast<const std::int64_t*>(l.cells->data);
            for (std::int64_t r = 0; r < l.cells->ne[0]; r++) ends.push_back(std::min(a.window, cells[r] + 1));
        }
        return ends;
    }

    // How a node's work is cut: the rows of a tile (those of one sequence whose query heads over a key/value head fit its lines, and whose
    // shares are of the same size), and the cells of a share. A step of one sequence always takes the smallest share that a row's own cells
    // allow: many cores work on it, and the sums of a row are the same in a step of any rows. A wide step takes shares that leave some forty
    // threadgroups, for fewer sums to join. A ring's shares stay small in a step of any width: measured up to three times as fast as wide
    // ones while a ring fills, and at worst a fifteenth slower.
    struct Plan
    {
        std::int64_t rows = 0, group, tile_rows, share = kShareCells, shares = 0, cells = 1;   // shares: the most of a row; cells: up to the last that a row sees
        std::int64_t listed = UINT32_MAX;   // where a row ends that goes by its list: none where the host does not know the rows' ends
        std::vector<Tile> tiles, lists;     // lists: of one row each

        explicit Plan(const tsg_metal_step_attn& a, const std::vector<std::int64_t>& ends) : group(a.heads / a.kv_heads), tile_rows(kLines / group)
        {
            for (const auto& l : a.lanes) rows += l.cells->ne[0];
            for (const std::int64_t end : ends) cells = std::max(cells, end);
            if (ends.empty()) cells = a.window;
            else listed = listed_from(a);
            if (wide(a))
                while (share < kWideShareCells && uncut(a) * a.kv_heads * cells > kWideThreadgroups * share) share *= 2;
            if (ends.empty()) share = share_to(share, cells);   // whatever the rows' ends, their shares are of this size
            std::int64_t first = 0;
            for (std::size_t i = 0; i < a.lanes.size(); i++)
                for (const std::int64_t past = first + a.lanes[i].cells->ne[0]; first < past;)
                {
                    const auto end = [&](std::int64_t row) { return ends.empty() ? cells : ends[static_cast<std::size_t>(row)]; };
                    if (!ends.empty() && end(first) >= listed)
                    {
                        lists.push_back({ static_cast<std::uint16_t>(i), static_cast<std::uint16_t>(first++), 1, 0 });
                        continue;
                    }
                    std::int64_t n = 1;
                    while (n < tile_rows && first + n < past && (ends.empty() || end(first + n) < listed)
                           && share_to(share, end(first + n)) == share_to(share, end(first))) n++;
                    for (std::int64_t r = 0; r < n; r++) shares = std::max(shares, shares_to(share, end(first + r)));
                    tiles.push_back({ static_cast<std::uint16_t>(i), static_cast<std::uint16_t>(first), static_cast<std::uint16_t>(n), 0 });
                    first += n;
                }
        }
        static bool wide(const tsg_metal_step_attn& a) { return a.lanes.size() > 1 && !a.ring; }
        // The tiles of the step where no row's shares are larger than another's.
        static std::int64_t uncut(const tsg_metal_step_attn& a)
        {
            const std::int64_t rows = kLines / (a.heads / a.kv_heads);
            std::int64_t n = 0;
            for (const auto& l : a.lanes) n += (l.cells->ne[0] + rows - 1) / rows;
            return n;
        }
    };

    // The node's rows behind the output's, of heads * D floats each, with room for the rows wherever in the window they end: the queries as
    // halves, the shares' sums and their tails of two floats, and for a selection the index queries as halves, the blocks' scores and marks and,
    // where rows may end far enough, the lists.
    struct Room
    {
        std::int64_t rows = 0, shares, words, queries, sums, tails, asks, scores, marks, lists;
        explicit Room(const tsg_metal_step_attn& a)
        {
            for (const auto& l : a.lanes) rows += l.cells->ne[0];
            const std::int64_t width = std::int64_t(a.heads) * a.head_dim;
            const auto of = [&](std::int64_t share) { return std::min(kShares, (a.window + share - 1) / share); };
            const auto floats_in = [&](std::int64_t n) { return (n + width - 1) / width; };
            shares = !Plan::wide(a) ? of(kShareCells) : std::max(of(kWideShareCells), std::min(of(kShareCells), kWideThreadgroups / (Plan::uncut(a) * a.kv_heads) + 1));
            const bool listed = a.kept > 0 && a.window >= listed_from(a);
            if (listed) shares = std::max(shares, shares_to(kListShare, list_cells(a)));
            words = a.kept > 0 ? (a.window + kWordCells - 1) / kWordCells : 0;
            queries = (rows + 1) / 2;
            sums = shares * rows;
            tails = floats_in(sums * a.heads * 2);
            asks = a.kept > 0 ? floats_in(rows * kIndexHeads * kIndexWidth / 2) : 0;
            scores = floats_in(rows * words * 32);
            marks = floats_in(rows * words);
            lists = listed ? floats_in(rows * (a.kept + 1)) : 0;
        }
        std::int64_t behind() const { return queries + sums + tails + asks + scores + marks + lists; }
    };

    void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

    // A node's operands and its sequences, as its dispatches bind them.
    struct Operands
    {
        enum { Q, K, V, Q_NORM, K_NORM, POSITIONS, GATES, ASKS, ASK_NORM, COUNT };
        const tsg_metal_step_attn& a;
        std::int64_t rows = 0;
        ggml_metal_buffer_id in[COUNT] = {}, spans = {};
        std::uint32_t ld[COUNT] = {}, head = 0, ask = 0;   // floats between two rows, and between two query heads (an index's)
        std::vector<tsg::metal::Range> reads, caches;    // what the caches' new rows are made of, and the caches
        std::vector<tsg::metal::Range> asked, indexes;   // what a selection's queries are made of, and the sequences' indexes
        std::vector<tsg::metal::Range> own;              // the sequences' own cells: every kernel but the index queries' reads them
        std::vector<ggml_metal_buffer_id> k, v, cells, index;
        std::vector<std::uint8_t> lane_of;

        Operands(const ggml_tensor* node, const tsg_metal_step_attn& step) : a(step)
        {
            using namespace tsg::metal;
            for (std::size_t i = 0; i < a.lanes.size(); i++)
            {
                const auto& l = a.lanes[i];
                k.push_back(bytes_of(l.k, kWho));
                v.push_back(bytes_of(l.v, kWho));
                cells.push_back(bytes_of(l.cells, kWho));
                caches.push_back(range_of(k.back(), ggml_nbytes(l.k)));
                caches.push_back(range_of(v.back(), ggml_nbytes(l.v)));
                if (a.kept > 0)
                {
                    index.push_back(bytes_of(l.index, kWho));
                    indexes.push_back(range_of(index.back(), ggml_nbytes(l.index)));
                }
                own.push_back(range_of(cells.back(), ggml_nbytes(l.cells)));
                lane_of.insert(lane_of.end(), static_cast<std::size_t>(l.cells->ne[0]), static_cast<std::uint8_t>(i));
            }
            reads = own;
            rows = static_cast<std::int64_t>(lane_of.size());
            static constexpr int kKeys[] = { K, V, K_NORM, POSITIONS };   // the operands of keys and values alone
            for (int s = 0; s < (a.heads == 0 ? 4 : GATES + (a.gated ? 1 : 0) + (a.kept > 0 ? 2 : 0)); s++)
            {
                const int i = a.heads == 0 ? kKeys[s] : s >= GATES && !a.gated ? s + 1 : s;
                const ggml_tensor* t = node->src[s];
                require(t != nullptr, "a node without its operands");
                if (i == ASKS)
                {
                    require(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == kIndexWidth && t->ne[1] == kIndexHeads && t->ne[2] == rows && t->ne[3] == 1,
                            "an operand of another shape");
                    ld[i] = static_cast<std::uint32_t>(t->nb[2] / sizeof(float));
                    ask = static_cast<std::uint32_t>(t->nb[1] / sizeof(float));
                }
                else if (i == Q || i == K || i == V || i == GATES)
                {
                    const bool queries = i == Q || i == GATES;
                    if (i == Q) head = static_cast<std::uint32_t>(t->nb[1] / sizeof(float));
                    require(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] == floats(queries ? head : a.head_dim) && t->ne[0] == a.head_dim
                            && t->ne[1] == (queries ? a.heads : a.kv_heads) && t->ne[2] == rows && t->ne[3] == 1, "an operand of another shape");
                    ld[i] = static_cast<std::uint32_t>(t->nb[2] / sizeof(float));
                }
                else require(ggml_is_contiguous(t) && t->type == (i == POSITIONS ? GGML_TYPE_I32 : GGML_TYPE_F32)
                                 && ggml_nelements(t) == (i == POSITIONS ? rows : i == ASK_NORM ? kIndexWidth : a.head_dim),
                             "an operand of another shape");
                in[i] = bytes_of(t, kWho);
                if (i != ASKS && i != ASK_NORM) reads.push_back(range_of(in[i], ggml_nbytes(t)));
                if (i >= ASKS || i == POSITIONS) asked.push_back(range_of(in[i], ggml_nbytes(t)));
            }
            if (a.ring && a.heads > 0) spans = bytes_of(a.spans, kWho);
        }

        Args args(std::int64_t share, std::int64_t words = 0, std::int64_t listed = UINT32_MAX) const
        {
            return { static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(a.heads), static_cast<std::uint32_t>(a.kv_heads), ld[Q], ld[K], ld[V], ld[GATES], head,
                     a.gated ? 1u : 0u, static_cast<std::uint32_t>(a.turned), a.eps, a.base, a.freq, a.amp, a.scale, static_cast<std::uint32_t>(share),
                     ld[ASKS], ask, static_cast<std::uint32_t>(a.kept), static_cast<std::uint32_t>(words), static_cast<std::uint32_t>(listed),
                     static_cast<std::uint32_t>(share_to(kListShare, list_cells(a))) };
        }
        // A kernel for the node's heads.
        int of(Kernel kernel) const { return kernel + (a.head_dim == 256 ? 1 : 0); }

        // The sequences for a kernel, which reaches their cells and of the rest what it says it does: the ranges of its dispatch name that.
        enum Reach : int { CELLS = 0, CACHES = 1, INDEX = 2 };
        API_AVAILABLE(macos(13.0), ios(16.0))
        void bind_lanes(id<MTLComputeCommandEncoder> enc, NSUInteger at, int reach) const
        {
            Lane table[kLanes];
            tsg::metal::Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
            std::uint32_t first = 0;
            for (std::size_t i = 0; i < a.lanes.size(); i++)
            {
                const std::uint32_t n = static_cast<std::uint32_t>(a.lanes[i].cells->ne[0]);
                const bool cache = (reach & CACHES) != 0;
                table[i] = { cache ? address(k[i]) : 0, cache ? address(v[i]) : 0, address(cells[i]), (reach & INDEX) != 0 ? address(index[i]) : 0, first, n,
                             static_cast<std::uint32_t>(a.lanes[i].k->ne[1]), 0 };
                first += n;
            }
            [enc setBytes:table length:a.lanes.size() * sizeof(Lane) atIndex:at];
        }

        // The rows' keys and values into their cells and, for an attention, their queries into `queries`.
        API_AVAILABLE(macos(13.0), ios(16.0))
        void prepare(State& s, ggml_metal_device_t dev, const Args& args, ggml_metal_buffer_id queries, const std::vector<tsg::metal::Range>& writes) const
        {
            using namespace tsg::metal;
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
            [enc setComputePipelineState:s.pipelines[of(PREP)]];
            for (int i = Q; i <= POSITIONS; i++) bind(enc, a.heads == 0 && i == Q ? in[K] : a.heads == 0 && i == Q_NORM ? in[K_NORM] : in[i], i);
            bind(enc, queries, 6);
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            bind_lanes(enc, 8, CACHES);
            [enc setBytes:lane_of.data() length:lane_of.size() atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.heads + a.kv_heads), static_cast<NSUInteger>(rows), 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];
        }

        // The marks of the blocks that each row sees, over the first `last` cells, or their list: its index queries, the blocks' scores, the best of them.
        API_AVAILABLE(macos(13.0), ios(16.0))
        void select(State& s, ggml_metal_device_t dev, const Args& args, ggml_metal_buffer_id asks, ggml_metal_buffer_id scores, ggml_metal_buffer_id marks,
                    const ggml_metal_buffer_id* lists, std::int64_t last) const
        {
            using namespace tsg::metal;
            const Range asks_range = range_of(asks, halves(rows * kIndexHeads * kIndexWidth)), scores_range = range_of(scores, floats(rows * args.words * 32));
            const NSUInteger n = static_cast<NSUInteger>(rows);
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, asked, { asks_range });
            [enc setComputePipelineState:s.pipelines[ASK]];
            bind(enc, in[ASKS], 0);
            bind(enc, in[ASK_NORM], 1);
            bind(enc, in[POSITIONS], 2);
            bind(enc, asks, 3);
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(kIndexHeads), n, 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];

            std::int64_t most = 0;
            for (const auto& l : a.lanes) most = std::max(most, l.cells->ne[0]);
            std::vector<Range> from = indexes;
            from.insert(from.end(), own.begin(), own.end());
            from.push_back(asks_range);
            enc = node_encoder().next(dev, from, { scores_range });
            [enc setComputePipelineState:s.pipelines[SCORE]];
            bind(enc, asks, 0);
            bind(enc, scores, 1);
            [enc setBytes:&args length:sizeof(args) atIndex:2];
            bind_lanes(enc, 3, INDEX);
            [enc dispatchThreadgroups:MTLSizeMake(a.lanes.size(), static_cast<NSUInteger>(std::max<std::int64_t>(1, (last / kBlock + kScoreBlocks - 1) / kScoreBlocks)), 1)
                threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>((most * kIndexHeads + 15) / 16) * kSimd, 1, 1)];

            std::vector<Range> chosen{ range_of(marks, floats(rows * args.words)) };
            if (lists != nullptr) chosen.push_back(range_of(*lists, floats(rows * (a.kept + 1))));
            from = own;
            from.push_back(scores_range);
            enc = node_encoder().next(dev, from, chosen);
            [enc setComputePipelineState:s.pipelines[MARK]];
            bind(enc, scores, 0);
            bind(enc, marks, 1);
            [enc setBytes:&args length:sizeof(args) atIndex:2];
            bind_lanes(enc, 3, CELLS);
            [enc setBytes:lane_of.data() length:lane_of.size() atIndex:4];
            bind(enc, lists != nullptr ? *lists : marks, 5);   // written for the rows that go by them alone
            [enc dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(4 * kSimd, 1, 1)];
        }
    };

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_attention(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_step_attn& a)
    {
        using namespace tsg::metal;
        require(tsg::metal_step_attn_takes(a) && a.heads > 0, "a layer of another shape");
        const Plan plan(a, row_ends(a));
        const Room room(a);
        const std::int64_t D = a.head_dim, width = a.heads * D, rows = plan.rows, words = a.kept > 0 ? (plan.cells + kWordCells - 1) / kWordCells : 0;
        const std::int64_t by_list = plan.lists.empty() ? 0 : shares_to(kListShare, list_cells(a)), shares = std::max(plan.shares, by_list);
        require(node->ne[0] == width && node->ne[1] == rows + room.behind() && shares <= room.shares, "a step of other rows");
        const Operands with(node, a);
        const Args args = with.args(plan.share, words, plan.listed);

        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        std::int64_t next_row = rows;
        const auto behind = [&](std::int64_t n) { ggml_metal_buffer_id r = out; r.offs += floats(next_row * width); next_row += n; return r; };
        const ggml_metal_buffer_id queries = behind(room.queries), sums = behind(room.sums), tails = behind(room.tails), asks = behind(room.asks), scores = behind(room.scores),
                                   marks = behind(room.marks), lists = behind(room.lists);
        const Range held = range_of(queries, halves(rows * width));
        const std::vector<Range> parts{ range_of(sums, floats(shares * rows * width)), range_of(tails, floats(shares * rows * a.heads * 2)) };

        std::vector<Range> writes = with.caches;
        writes.push_back(held);
        with.prepare(s, dev, args, queries, writes);

        // Which cells a row sees: its own say it, or a ring's spans.
        const ggml_metal_buffer_id seen = a.ring ? with.spans : with.cells[0];
        std::vector<Range> sees = with.own;
        if (a.ring) sees.push_back(range_of(seen, ggml_nbytes(a.spans)));
        if (a.kept > 0) with.select(s, dev, args, asks, scores, marks, by_list > 0 ? &lists : nullptr, plan.cells);
        std::vector<Range> reads = with.caches;
        reads.push_back(held);
        reads.insert(reads.end(), sees.begin(), sees.end());
        if (a.kept > 0) reads.push_back(range_of(marks, floats(rows * words)));
        if (by_list > 0) reads.push_back(range_of(lists, floats(rows * (a.kept + 1))));
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, parts);
        bind(enc, queries, 0);
        bind(enc, sums, 1);
        bind(enc, tails, 2);
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        with.bind_lanes(enc, 4, Operands::CACHES);
        bind(enc, seen, 6);
        // Tiles over their cells in so many shares: a tile's simdgroups are D / 128 for every 16 lines, and as many tiles go at a time as the
        // encoder's own bytes hold.
        const auto over = [&](int kernel, const std::vector<Tile>& tiles, std::int64_t in, ggml_metal_buffer_id chosen)
        {
            if (tiles.empty()) return;
            std::int64_t most = 0;
            for (const Tile& t : tiles) most = std::max<std::int64_t>(most, t.rows);
            const NSUInteger simdgroups = static_cast<NSUInteger>((most * plan.group + 15) / 16 * (D / 128));
            [enc setComputePipelineState:s.pipelines[kernel]];
            [enc setThreadgroupMemoryLength:simdgroups * 2 * kSimd * 64 atIndex:0];
            bind(enc, chosen, 7);
            for (std::size_t from = 0; from < tiles.size(); from += 512)
            {
                const std::size_t count = std::min<std::size_t>(512, tiles.size() - from);
                [enc setBytes:tiles.data() + from length:count * sizeof(Tile) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(count, static_cast<NSUInteger>(a.kv_heads), static_cast<NSUInteger>(in)) threadsPerThreadgroup:MTLSizeMake(simdgroups * kSimd, 1, 1)];
            }
        };
        over(with.of(a.ring ? RING_TILES : a.kept > 0 ? SELECTED_TILES : TILES), plan.tiles, plan.shares, a.kept > 0 ? marks : queries);   // what is chosen: read by a selection alone
        over(with.of(LISTED_TILES), plan.lists, by_list, lists);

        reads = parts;
        reads.insert(reads.end(), sees.begin(), sees.end());
        if (a.gated) reads.push_back(range_of(with.in[Operands::GATES], ggml_nbytes(node->src[Operands::GATES])));
        enc = node_encoder().next(dev, reads, { range_of(out, floats(rows * width)) });
        [enc setComputePipelineState:s.pipelines[with.of(a.ring ? RING_MERGE : MERGE)]];
        bind(enc, sums, 0);
        bind(enc, tails, 1);
        bind(enc, a.gated ? with.in[Operands::GATES] : sums, 2);   // (read where there are gates)
        bind(enc, out, 3);
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        with.bind_lanes(enc, 5, Operands::CELLS);
        [enc setBytes:with.lane_of.data() length:with.lane_of.size() atIndex:6];
        bind(enc, seen, 7);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.heads), static_cast<NSUInteger>(rows), 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_keys(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_step_attn& a)
    {
        require(tsg::metal_step_attn_takes(a) && a.heads == 0, "keys of another shape");
        const Operands with(node, a);
        with.prepare(s, dev, with.args(kShareCells), with.in[Operands::K], with.caches);   // (no heads, no queries)
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_index(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_step_index& a)
    {
        using namespace tsg::metal;
        require(tsg::metal_step_index_takes(a), "an index of another shape");
        const ggml_tensor *raw = node->src[0], *norm = node->src[1];
        IndexLane table[kLanes];
        std::vector<ggml_metal_buffer_id> cache, cells, positions;
        std::vector<Range> reads{ range_of(bytes_of(raw, kWho), ggml_nbytes(raw)), range_of(bytes_of(norm, kWho), ggml_nbytes(norm)) }, writes;
        std::vector<std::uint8_t> lane_of;
        for (std::size_t i = 0; i < a.lanes.size(); i++)
        {
            const auto& l = a.lanes[i];
            cache.push_back(bytes_of(l.cache, kWho));
            cells.push_back(bytes_of(l.cells, kWho));
            positions.push_back(l.positions != nullptr ? bytes_of(l.positions, kWho) : ggml_metal_buffer_id{});
            writes.push_back(range_of(cache.back(), ggml_nbytes(l.cache)));
            reads.push_back(range_of(cells.back(), ggml_nbytes(l.cells)));
            if (l.positions != nullptr) reads.push_back(range_of(positions.back(), ggml_nbytes(l.positions)));
            lane_of.insert(lane_of.end(), static_cast<std::size_t>(l.cells->ne[0]), static_cast<std::uint8_t>(i));
        }
        require(raw->type == GGML_TYPE_F32 && ggml_is_contiguous(raw) && ggml_nelements(raw) == kIndexWidth * static_cast<std::int64_t>(lane_of.size())
                && norm->type == GGML_TYPE_F32 && ggml_is_contiguous(norm) && ggml_nelements(norm) == kIndexWidth, "an operand of another shape");
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
        std::uint32_t first = 0;
        for (std::size_t i = 0; i < a.lanes.size(); i++)
        {
            const auto& l = a.lanes[i];
            const std::uint32_t n = static_cast<std::uint32_t>(l.cells->ne[0]);
            table[i] = { address(cache[i]), address(cells[i]), l.positions != nullptr ? address(positions[i]) : 0, first, n,
                         l.positions != nullptr ? static_cast<std::uint32_t>(ggml_nelements(l.positions)) : 0, 0 };
            first += n;
        }
        const IndexArgs args{ static_cast<std::uint32_t>(a.ratio), static_cast<std::uint32_t>(a.turned), a.eps, a.base, a.freq, a.amp };
        [enc setComputePipelineState:s.pipelines[INDEX]];
        bind(enc, bytes_of(raw, kWho), 0);
        bind(enc, bytes_of(norm, kWho), 1);
        [enc setBytes:&args length:sizeof(args) atIndex:2];
        [enc setBytes:table length:a.lanes.size() * sizeof(IndexLane) atIndex:3];
        [enc setBytes:lane_of.data() length:lane_of.size() atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(first, 1, 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];
    }

    bool turns(int turned, std::int64_t width) { return turned >= 0 && turned % 8 == 0 && turned <= width; }
    bool cells_of(const ggml_tensor* t) { return t != nullptr && t->type == GGML_TYPE_I64 && ggml_is_contiguous(t) && ggml_nelements(t) == t->ne[0] && t->ne[0] >= 1 && t->ne[0] <= tsg::kMetalStepAttnRows; }
}

namespace tsg
{
bool metal_step_attn_available(ggml_backend* backend) { return metal_step_takes_part(METAL_STEP_ATTENTION) && metal_step_attn_runs(backend); }

bool metal_step_attn_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr || !metal_step_runs(backend)) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.pipelines.ready(dev); }
}

bool metal_step_attn_takes_heads(int head_dim, int heads, int kv_heads)
{
    return (head_dim == 128 || head_dim == 256) && kv_heads >= 1 && heads >= kv_heads && heads + kv_heads <= 1024 && heads % kv_heads == 0
        && heads / kv_heads <= kLines;
}

bool metal_step_attn_takes(const tsg_metal_step_attn& a)
{
    if (!turns(a.turned, a.head_dim) || a.lanes.empty() || a.lanes.size() > kLanes || a.window < 1 || a.window > kWindow) return false;
    if ((a.heads == 0 && !a.ring) || a.kept < 0 || (a.kept > 0 && (a.ring || a.turned > kIndexWidth))) return false;
    if (!metal_step_attn_takes_heads(a.head_dim, a.heads == 0 ? a.kv_heads : a.heads, a.kv_heads)) return false;   // no query heads: keys and values alone
    std::int64_t rows = 0;
    for (const auto& l : a.lanes)
    {
        if (!cells_of(l.cells)) return false;
        for (const ggml_tensor* c : { l.k, l.v })
            if (c == nullptr || c->type != GGML_TYPE_F16 || !ggml_is_contiguous(c) || c->ne[0] != a.head_dim || c->ne[1] != l.k->ne[1]
                || c->ne[2] != a.kv_heads || c->ne[3] != 1)
                return false;
        if (l.k->ne[1] < l.cells->ne[0] || (a.ring && l.k->ne[1] != a.window)) return false;
        if (a.kept > 0 && (l.index == nullptr || l.index->type != GGML_TYPE_F16 || !ggml_is_contiguous(l.index) || l.index->ne[0] != 2 * kIndexWidth
                           || ggml_nelements(l.index) != 2 * kIndexWidth * l.k->ne[1]))
            return false;
        rows += l.cells->ne[0];
    }
    return !a.ring || a.heads == 0 || (a.spans != nullptr && a.spans->type == GGML_TYPE_I32 && ggml_is_contiguous(a.spans) && ggml_nelements(a.spans) == 2 * rows);
}

std::int64_t metal_step_attn_rows(const tsg_metal_step_attn& a) { return Room(a).behind(); }

bool metal_step_index_takes(const tsg_metal_step_index& a)
{
    if (a.ratio < 1 || a.ratio > 64 || !turns(a.turned, kIndexWidth) || a.lanes.empty() || a.lanes.size() > kLanes) return false;
    for (const auto& l : a.lanes)
        if (!cells_of(l.cells) || l.cache == nullptr || l.cache->type != GGML_TYPE_F16 || !ggml_is_contiguous(l.cache) || l.cache->ne[0] != 2 * kIndexWidth
            || (l.positions != nullptr && (l.positions->type != GGML_TYPE_I32 || !ggml_is_contiguous(l.positions))))
            return false;
    return true;
}

bool metal_step_attn_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
    if (desc == nullptr || desc->object == nullptr
        || (desc->kind != TSG_METAL_STEP_ATTENTION && desc->kind != TSG_METAL_STEP_INDEX_KEYS && desc->kind != TSG_METAL_STEP_KEYS))
    {
        set_last_error("step attention: not one of its nodes");
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        @autoreleasepool
        {
            require(dev != nullptr && s.pipelines.ready(dev), "the kernels are not available");
            if (@available(macOS 13.0, iOS 16.0, *))
            {
                if (desc->kind == TSG_METAL_STEP_ATTENTION) run_attention(s, dev, node, *static_cast<const tsg_metal_step_attn*>(desc->object));
                else if (desc->kind == TSG_METAL_STEP_KEYS) run_keys(s, dev, node, *static_cast<const tsg_metal_step_attn*>(desc->object));
                else run_index(s, dev, node, *static_cast<const tsg_metal_step_index*>(desc->object));
            }
            metal::node_encoder().encoded();
            s.nodes.fetch_add(1, std::memory_order_relaxed);
        }
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string(kWho) + ": " + e.what());
        std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
        return false;
    }
    if (wait) metal::node_encoder().wait();
    return !(wait && metal::node_encoder().failed());
}

std::int64_t metal_step_attn_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
