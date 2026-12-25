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
    constexpr std::int64_t kIndexWidth = 128;
    constexpr std::int64_t kLines = 64;               // the query heads of a tile, over one key/value head
    constexpr std::int64_t kShares = 32;              // the most shares of a row's cells (tsg_step_attn_merge)
    constexpr std::int64_t kShareCells = 128, kWideShareCells = 512, kWideThreadgroups = 40;
    constexpr std::int64_t kWindow = std::int64_t(1) << 20;   // the most cells of a cache that rows see
    constexpr std::size_t kLanes = tsg::kMetalStepAttnLanes, kRows = kLanes * tsg::kMetalStepAttnRows;
    constexpr NSUInteger kSimd = 32;

    // tsg_step_attn.metal's argument blocks, byte for byte.
    struct Args
    {
        std::uint32_t rows, heads, kv_heads, ld_q, ld_k, ld_v, ld_g, head, gated, turned;
        float eps, base, freq, amp, scale;
        std::uint32_t share;
    };
    struct Lane { std::uint64_t k, v, cells; std::uint32_t first, rows, capacity, pad; };
    struct Tile { std::uint16_t lane, first, rows, pad; };
    struct IndexArgs { std::uint32_t ratio, turned; float eps, base, freq, amp; };
    struct IndexLane { std::uint64_t cache, cells, positions; std::uint32_t first, rows, blocks, pad; };
    static_assert(sizeof(Args) == 64 && sizeof(Lane) == 40 && sizeof(Tile) == 8 && sizeof(IndexArgs) == 24 && sizeof(IndexLane) == 40, "tsg_step_attn.metal");
    static_assert(kLanes * sizeof(Lane) <= 4096 && kLanes * sizeof(IndexLane) <= 4096 && kRows <= 4096, "a table goes in the encoder's own bytes");

    enum Kernel { PREP, TILES, MERGE, WIDE, RING = 2 * WIDE, INDEX = 4 * WIDE };   // the first three for heads of 128, then for heads of 256, then both over rings

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgStepAttnSource,
                                         { "tsg_step_attn_prep_128", "tsg_step_attn_tiles_128", "tsg_step_attn_merge_128",
                                           "tsg_step_attn_prep_256", "tsg_step_attn_tiles_256", "tsg_step_attn_merge_256",
                                           "tsg_step_attn_prep_128_ring", "tsg_step_attn_tiles_128_ring", "tsg_step_attn_merge_128_ring",
                                           "tsg_step_attn_prep_256_ring", "tsg_step_attn_tiles_256_ring", "tsg_step_attn_merge_256_ring",
                                           "tsg_step_index_keys" },
                                         256, kSimd, "a step's attention runs as ggml's ops" };
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    std::size_t halves(std::int64_t n) { return static_cast<std::size_t>(n) * 2; }

    // How a node's work over the first `cells` of its caches is cut: the rows of a tile (those of one sequence whose query heads over a
    // key/value head fit its lines), and the cells of a share. A step of one sequence always takes the smallest share that its cells allow:
    // many cores work on it, and the sums of a row are the same in a step of any rows. A wide step takes shares that leave some forty
    // threadgroups, for fewer sums to join. A ring's shares stay small in a step of any width: measured up to three times as fast as wide
    // ones while a ring fills, and at worst a fifteenth slower.
    struct Plan
    {
        std::int64_t rows = 0, group, tile_rows, tiles = 0, share, shares;
        Plan(const tsg_metal_step_attn& a, std::int64_t cells) : group(a.heads / a.kv_heads), tile_rows(kLines / group)
        {
            for (const auto& l : a.lanes)
            {
                rows += l.cells->ne[0];
                tiles += (l.cells->ne[0] + tile_rows - 1) / tile_rows;
            }
            share = std::max(kShareCells, (cells + kShares - 1) / kShares);
            if (wide(a))
                while (share < kWideShareCells && tiles * a.kv_heads * cells > kWideThreadgroups * share) share *= 2;
            share = (share + 31) / 32 * 32;
            shares = (cells + share - 1) / share;
        }
        static bool wide(const tsg_metal_step_attn& a) { return a.lanes.size() > 1 && !a.ring; }
        // The node's rows behind the output's, of heads * D floats each: the queries as halves, the shares' sums, and their tails of two floats.
        std::int64_t queries() const { return (rows + 1) / 2; }
        std::int64_t sums() const { return shares * rows; }
        std::int64_t tails(const tsg_metal_step_attn& a) const { const std::int64_t width = a.heads * a.head_dim; return (sums() * a.heads * 2 + width - 1) / width; }

        // Room for the rows wherever in the window they end: as many shares as any of its cells take.
        static Plan largest(const tsg_metal_step_attn& a)
        {
            Plan plan(a, a.window);
            const auto of = [&](std::int64_t share) { return std::min(kShares, (a.window + share - 1) / share); };
            plan.shares = !wide(a) ? of(kShareCells) : std::max(of(kWideShareCells), std::min(of(kShareCells), kWideThreadgroups / (plan.tiles * a.kv_heads) + 1));
            return plan;
        }
        std::int64_t behind(const tsg_metal_step_attn& a) const { return queries() + sums() + tails(a); }
    };

    // The cells up to the last that a row of this run sees, by the step's inputs, which are in place when it is encoded; the window where
    // the host cannot read them.
    std::int64_t cells_seen(const tsg_metal_step_attn& a)
    {
        std::int64_t end = 1;
        if (a.ring)
        {
            if (!tsg::metal_host_visible(a.spans)) return a.window;
            const auto* spans = static_cast<const std::int32_t*>(a.spans->data);
            for (std::int64_t i = 0; i < ggml_nelements(a.spans); i += 2) end = std::max<std::int64_t>(end, std::int64_t(spans[i]) + spans[i + 1]);
        }
        else
            for (const auto& l : a.lanes)
            {
                if (!tsg::metal_host_visible(l.cells)) return a.window;
                end = std::max(end, static_cast<const std::int64_t*>(l.cells->data)[l.cells->ne[0] - 1] + 1);
            }
        return std::min(end, a.window);
    }

    void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

    // A node's operands and its sequences, as its dispatches bind them.
    struct Operands
    {
        enum { Q, K, V, Q_NORM, K_NORM, POSITIONS, GATES, COUNT };
        const tsg_metal_step_attn& a;
        std::int64_t rows = 0;
        ggml_metal_buffer_id in[COUNT] = {}, spans = {};
        std::uint32_t ld[COUNT] = {}, head = 0;   // floats between two rows, and between two query heads
        std::vector<tsg::metal::Range> reads, caches;
        std::vector<ggml_metal_buffer_id> k, v, cells;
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
                reads.push_back(range_of(cells.back(), ggml_nbytes(l.cells)));
                lane_of.insert(lane_of.end(), static_cast<std::size_t>(l.cells->ne[0]), static_cast<std::uint8_t>(i));
            }
            rows = static_cast<std::int64_t>(lane_of.size());
            static constexpr int kKeys[] = { K, V, K_NORM, POSITIONS };   // the operands of keys and values alone
            for (int s = 0; s < (a.heads == 0 ? 4 : a.gated ? COUNT : COUNT - 1); s++)
            {
                const int i = a.heads == 0 ? kKeys[s] : s;
                const ggml_tensor* t = node->src[s];
                require(t != nullptr, "a node without its operands");
                if (i == Q || i == K || i == V || i == GATES)
                {
                    const bool queries = i == Q || i == GATES;
                    if (i == Q) head = static_cast<std::uint32_t>(t->nb[1] / sizeof(float));
                    require(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] == floats(queries ? head : a.head_dim) && t->ne[0] == a.head_dim
                            && t->ne[1] == (queries ? a.heads : a.kv_heads) && t->ne[2] == rows && t->ne[3] == 1, "an operand of another shape");
                    ld[i] = static_cast<std::uint32_t>(t->nb[2] / sizeof(float));
                }
                else require(ggml_is_contiguous(t) && t->type == (i == POSITIONS ? GGML_TYPE_I32 : GGML_TYPE_F32) && ggml_nelements(t) == (i == POSITIONS ? rows : a.head_dim),
                             "an operand of another shape");
                in[i] = bytes_of(t, kWho);
                reads.push_back(range_of(in[i], ggml_nbytes(t)));
            }
            if (a.ring && a.heads > 0) spans = bytes_of(a.spans, kWho);
        }

        Args args(std::int64_t share) const
        {
            return { static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(a.heads), static_cast<std::uint32_t>(a.kv_heads), ld[Q], ld[K], ld[V], ld[GATES], head,
                     a.gated ? 1u : 0u, static_cast<std::uint32_t>(a.turned), a.eps, a.base, a.freq, a.amp, a.scale, static_cast<std::uint32_t>(share) };
        }
        int kernels() const { return (a.head_dim == 256 ? WIDE : 0) + (a.ring ? RING : 0); }

        API_AVAILABLE(macos(13.0), ios(16.0))
        void bind_lanes(id<MTLComputeCommandEncoder> enc, NSUInteger index) const
        {
            Lane table[kLanes];
            tsg::metal::Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
            std::uint32_t first = 0;
            for (std::size_t i = 0; i < a.lanes.size(); i++)
            {
                const std::uint32_t n = static_cast<std::uint32_t>(a.lanes[i].cells->ne[0]);
                table[i] = { address(k[i]), address(v[i]), address(cells[i]), first, n, static_cast<std::uint32_t>(a.lanes[i].k->ne[1]), 0 };
                first += n;
            }
            [enc setBytes:table length:a.lanes.size() * sizeof(Lane) atIndex:index];
        }

        // The rows' keys and values into their cells and, for an attention, their queries into `queries`.
        API_AVAILABLE(macos(13.0), ios(16.0))
        void prepare(State& s, ggml_metal_device_t dev, const Args& args, ggml_metal_buffer_id queries, const std::vector<tsg::metal::Range>& writes) const
        {
            using namespace tsg::metal;
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
            [enc setComputePipelineState:s.pipelines[kernels() + PREP]];
            for (int i = Q; i <= POSITIONS; i++) bind(enc, a.heads == 0 && i == Q ? in[K] : a.heads == 0 && i == Q_NORM ? in[K_NORM] : in[i], i);
            bind(enc, queries, 6);
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            bind_lanes(enc, 8);
            [enc setBytes:lane_of.data() length:lane_of.size() atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.heads + a.kv_heads), static_cast<NSUInteger>(rows), 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];
        }
    };

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_attention(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_step_attn& a)
    {
        using namespace tsg::metal;
        require(tsg::metal_step_attn_takes(a) && a.heads > 0, "a layer of another shape");
        const Plan plan(a, cells_seen(a)), most_plan = Plan::largest(a);
        const std::int64_t D = a.head_dim, width = a.heads * D, rows = plan.rows;
        require(node->ne[0] == width && node->ne[1] == rows + most_plan.behind(a) && plan.shares <= most_plan.shares, "a step of other rows");
        const Operands with(node, a);
        const Args args = with.args(plan.share);
        std::vector<Tile> tiles;
        for (std::size_t i = 0, first = 0; i < a.lanes.size(); first += static_cast<std::size_t>(a.lanes[i].cells->ne[0]), i++)
            for (std::int64_t r = 0, n = a.lanes[i].cells->ne[0]; r < n; r += plan.tile_rows)
                tiles.push_back({ static_cast<std::uint16_t>(i), static_cast<std::uint16_t>(first + r), static_cast<std::uint16_t>(std::min(plan.tile_rows, n - r)), 0 });

        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        auto behind = [&](std::int64_t row) { ggml_metal_buffer_id r = out; r.offs += floats(row * width); return r; };
        const ggml_metal_buffer_id queries = behind(rows), sums = behind(rows + plan.queries()), tails = behind(rows + plan.queries() + plan.sums());
        const Range held = range_of(queries, halves(rows * width));
        const std::vector<Range> parts{ range_of(sums, floats(plan.sums() * width)), range_of(tails, floats(plan.sums() * a.heads * 2)) };

        std::vector<Range> writes = with.caches;
        writes.push_back(held);
        with.prepare(s, dev, args, queries, writes);

        // Which cells a row sees: its own say it, or a ring's spans.
        const ggml_metal_buffer_id seen = a.ring ? with.spans : with.cells[0];
        const Range seen_range = range_of(seen, ggml_nbytes(a.ring ? a.spans : a.lanes[0].cells));
        std::vector<Range> reads = with.caches;
        reads.push_back(held);
        reads.push_back(seen_range);
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, parts);
        [enc setComputePipelineState:s.pipelines[with.kernels() + TILES]];
        bind(enc, queries, 0);
        bind(enc, sums, 1);
        bind(enc, tails, 2);
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        with.bind_lanes(enc, 4);
        bind(enc, seen, 6);
        // A tile's simdgroups: D / 128 for every 16 lines. As many tiles at a time as the encoder's own bytes hold.
        std::int64_t most = 0;
        for (const Tile& t : tiles) most = std::max<std::int64_t>(most, t.rows);
        const NSUInteger simdgroups = static_cast<NSUInteger>((most * plan.group + 15) / 16 * (D / 128));
        [enc setThreadgroupMemoryLength:simdgroups * 2 * kSimd * 64 atIndex:0];
        for (std::size_t from = 0; from < tiles.size(); from += 512)
        {
            const std::size_t count = std::min<std::size_t>(512, tiles.size() - from);
            [enc setBytes:tiles.data() + from length:count * sizeof(Tile) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(count, static_cast<NSUInteger>(a.kv_heads), static_cast<NSUInteger>(plan.shares)) threadsPerThreadgroup:MTLSizeMake(simdgroups * kSimd, 1, 1)];
        }

        reads = parts;
        reads.push_back(seen_range);
        if (a.gated) reads.push_back(range_of(with.in[Operands::GATES], ggml_nbytes(node->src[Operands::GATES])));
        enc = node_encoder().next(dev, reads, { range_of(out, floats(rows * width)) });
        [enc setComputePipelineState:s.pipelines[with.kernels() + MERGE]];
        bind(enc, sums, 0);
        bind(enc, tails, 1);
        bind(enc, with.in[a.gated ? Operands::GATES : Operands::Q], 2);
        bind(enc, out, 3);
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        with.bind_lanes(enc, 5);
        [enc setBytes:with.lane_of.data() length:with.lane_of.size() atIndex:6];
        bind(enc, seen, 7);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(a.heads), static_cast<NSUInteger>(rows), 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_keys(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_step_attn& a)
    {
        require(tsg::metal_step_attn_takes(a) && a.heads == 0, "keys of another shape");
        const Operands with(node, a);
        with.prepare(s, dev, with.args(kShareCells), tsg::metal::bytes_of(node, kWho), with.caches);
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
    if (a.heads == 0 && !a.ring) return false;
    if (!metal_step_attn_takes_heads(a.head_dim, a.heads == 0 ? a.kv_heads : a.heads, a.kv_heads)) return false;   // no query heads: keys and values alone
    std::int64_t rows = 0;
    for (const auto& l : a.lanes)
    {
        if (!cells_of(l.cells)) return false;
        for (const ggml_tensor* c : { l.k, l.v })
            if (c == nullptr || c->type != (a.ring ? GGML_TYPE_F32 : GGML_TYPE_F16) || !ggml_is_contiguous(c) || c->ne[0] != a.head_dim || c->ne[1] != l.k->ne[1]
                || c->ne[2] != a.kv_heads || c->ne[3] != 1)
                return false;
        if (l.k->ne[1] < l.cells->ne[0] || (a.ring && l.k->ne[1] != a.window)) return false;
        rows += l.cells->ne[0];
    }
    return !a.ring || a.heads == 0 || (a.spans != nullptr && a.spans->type == GGML_TYPE_I32 && ggml_is_contiguous(a.spans) && ggml_nelements(a.spans) == 2 * rows);
}

std::int64_t metal_step_attn_rows(const tsg_metal_step_attn& a) { return Plan::largest(a).behind(a); }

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
