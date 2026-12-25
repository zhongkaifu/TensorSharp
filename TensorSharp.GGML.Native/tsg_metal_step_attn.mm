// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_step_attn.h; the kernels are tsm/kernels/tsg_step_attn.metal.
#include "tsg_metal_step_attn.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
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
    constexpr std::int64_t kShareCells = 128;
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

    enum Kernel { PREP, TILES, MERGE, WIDE, INDEX = 2 * WIDE };   // the first three for heads of 128, then for heads of 256

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgStepAttnSource,
                                         { "tsg_step_attn_prep_128", "tsg_step_attn_tiles_128", "tsg_step_attn_merge_128",
                                           "tsg_step_attn_prep_256", "tsg_step_attn_tiles_256", "tsg_step_attn_merge_256", "tsg_step_index_keys" },
                                         256, kSimd, "a step's attention runs as ggml's ops" };
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    std::size_t halves(std::int64_t n) { return static_cast<std::size_t>(n) * 2; }

    // How a node's work is cut: the rows of a tile (those of one sequence whose query heads over a key/value head fit its lines), and the
    // cells of a share. A step of one sequence always takes the smallest share that its cells allow: many cores work on it, and the sums
    // of a row are the same in a step of any rows. A wide step takes shares that leave some forty threadgroups, for fewer sums to join.
    struct Plan
    {
        std::int64_t rows = 0, group, tile_rows, tiles = 0, share, shares;
        explicit Plan(const tsg_metal_step_attn& a) : group(a.heads / a.kv_heads), tile_rows(kLines / group)
        {
            for (const auto& l : a.lanes)
            {
                rows += l.cells->ne[0];
                tiles += (l.cells->ne[0] + tile_rows - 1) / tile_rows;
            }
            share = std::max(kShareCells, (a.window + kShares - 1) / kShares);
            if (a.lanes.size() > 1)
                while (share < 4 * kShareCells && tiles * a.kv_heads * a.window > 40 * share) share *= 2;
            share = (share + 31) / 32 * 32;
            shares = (a.window + share - 1) / share;
        }
        // The node's rows behind the output's, of heads * D floats each: the queries as halves, the shares' sums, and their tails of two floats.
        std::int64_t queries() const { return (rows + 1) / 2; }
        std::int64_t sums() const { return shares * rows; }
        std::int64_t tails(const tsg_metal_step_attn& a) const { const std::int64_t width = a.heads * a.head_dim; return (sums() * a.heads * 2 + width - 1) / width; }
    };

    void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_attention(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_step_attn& a)
    {
        using namespace tsg::metal;
        require(tsg::metal_step_attn_takes(a), "a layer of another shape");
        const Plan plan(a);
        const std::int64_t D = a.head_dim, width = a.heads * D, rows = plan.rows;
        require(node->ne[0] == width && node->ne[1] == rows + plan.queries() + plan.sums() + plan.tails(a), "a step of other rows");
        // q, k, v, the norms' weights, the positions, the gates.
        ggml_metal_buffer_id in[7];
        std::uint32_t ld[7] = {};
        std::vector<Range> reads;
        for (int i = 0; i < (a.gated ? 7 : 6); i++)
        {
            const ggml_tensor* t = node->src[i];
            require(t != nullptr, "a node without its operands");
            const std::int64_t heads = i == 1 || i == 2 ? a.kv_heads : a.heads;
            if (i < 3 || i == 6)
            {
                const std::size_t head = i == 1 || i == 2 ? floats(D) : node->src[0]->nb[1];
                require(t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] == head && t->ne[0] == D && t->ne[1] == heads && t->ne[2] == rows && t->ne[3] == 1,
                        "an operand of another shape");
                ld[i] = static_cast<std::uint32_t>(t->nb[2] / sizeof(float));
            }
            else require(ggml_is_contiguous(t) && t->type == (i == 5 ? GGML_TYPE_I32 : GGML_TYPE_F32) && ggml_nelements(t) == (i == 5 ? rows : D), "an operand of another shape");
            in[i] = bytes_of(t, kWho);
            reads.push_back(range_of(in[i], ggml_nbytes(t)));
        }
        const Args args{ static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(a.heads), static_cast<std::uint32_t>(a.kv_heads), ld[0], ld[1], ld[2], ld[6],
                         static_cast<std::uint32_t>(node->src[0]->nb[1] / sizeof(float)), a.gated ? 1u : 0u, static_cast<std::uint32_t>(a.turned),
                         a.eps, a.base, a.freq, a.amp, a.scale, static_cast<std::uint32_t>(plan.share) };

        // The sequences, their rows and the tiles.
        std::vector<ggml_metal_buffer_id> k, v, cells;
        std::vector<Range> caches;
        std::vector<std::uint8_t> lane_of;
        std::vector<Tile> tiles;
        for (std::size_t i = 0; i < a.lanes.size(); i++)
        {
            const auto& l = a.lanes[i];
            k.push_back(bytes_of(l.k, kWho));
            v.push_back(bytes_of(l.v, kWho));
            cells.push_back(bytes_of(l.cells, kWho));
            caches.push_back(range_of(k.back(), ggml_nbytes(l.k)));
            caches.push_back(range_of(v.back(), ggml_nbytes(l.v)));
            reads.push_back(range_of(cells.back(), ggml_nbytes(l.cells)));
            const std::int64_t first = static_cast<std::int64_t>(lane_of.size()), n = l.cells->ne[0];
            for (std::int64_t r = 0; r < n; r += plan.tile_rows)
                tiles.push_back({ static_cast<std::uint16_t>(i), static_cast<std::uint16_t>(first + r), static_cast<std::uint16_t>(std::min(plan.tile_rows, n - r)), 0 });
            lane_of.insert(lane_of.end(), static_cast<std::size_t>(n), static_cast<std::uint8_t>(i));
        }
        auto bind_lanes = [&](id<MTLComputeCommandEncoder> enc, NSUInteger index) {
            Lane table[kLanes];
            Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
            std::uint32_t first = 0;
            for (std::size_t i = 0; i < a.lanes.size(); i++)
            {
                const std::uint32_t n = static_cast<std::uint32_t>(a.lanes[i].cells->ne[0]);
                table[i] = { address(k[i]), address(v[i]), address(cells[i]), first, n, static_cast<std::uint32_t>(a.lanes[i].k->ne[1]), 0 };
                first += n;
            }
            [enc setBytes:table length:a.lanes.size() * sizeof(Lane) atIndex:index];
        };

        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        auto behind = [&](std::int64_t row) { ggml_metal_buffer_id r = out; r.offs += floats(row * width); return r; };
        const ggml_metal_buffer_id queries = behind(rows), sums = behind(rows + plan.queries()), tails = behind(rows + plan.queries() + plan.sums());
        const Range held = range_of(queries, halves(rows * width));
        const std::vector<Range> parts{ range_of(sums, floats(plan.sums() * width)), range_of(tails, floats(plan.sums() * a.heads * 2)) };
        const NSUInteger n = static_cast<NSUInteger>(rows), heads = static_cast<NSUInteger>(a.heads), kv_heads = static_cast<NSUInteger>(a.kv_heads);
        const int kernels = D == 256 ? WIDE : 0;

        std::vector<Range> writes = caches;
        writes.push_back(held);
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        [enc setComputePipelineState:s.pipelines[kernels + PREP]];
        for (int i = 0; i < 6; i++) bind(enc, in[i], i);
        bind(enc, queries, 6);
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        bind_lanes(enc, 8);
        [enc setBytes:lane_of.data() length:lane_of.size() atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(heads + kv_heads, n, 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];

        reads = caches;
        reads.push_back(held);
        enc = node_encoder().next(dev, reads, parts);
        [enc setComputePipelineState:s.pipelines[kernels + TILES]];
        bind(enc, queries, 0);
        bind(enc, sums, 1);
        bind(enc, tails, 2);
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        bind_lanes(enc, 4);
        // A tile's simdgroups: D / 128 for every 16 lines. As many tiles at a time as the encoder's own bytes hold.
        std::int64_t most = 0;
        for (const Tile& t : tiles) most = std::max<std::int64_t>(most, t.rows);
        const NSUInteger simdgroups = static_cast<NSUInteger>((most * plan.group + 15) / 16 * (D / 128));
        [enc setThreadgroupMemoryLength:simdgroups * 2 * kSimd * 64 atIndex:0];
        for (std::size_t from = 0; from < tiles.size(); from += 512)
        {
            const std::size_t count = std::min<std::size_t>(512, tiles.size() - from);
            [enc setBytes:tiles.data() + from length:count * sizeof(Tile) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(count, kv_heads, static_cast<NSUInteger>(plan.shares)) threadsPerThreadgroup:MTLSizeMake(simdgroups * kSimd, 1, 1)];
        }

        reads = parts;
        if (a.gated) reads.push_back(range_of(in[6], ggml_nbytes(node->src[6])));
        enc = node_encoder().next(dev, reads, { range_of(out, floats(rows * width)) });
        [enc setComputePipelineState:s.pipelines[kernels + MERGE]];
        bind(enc, sums, 0);
        bind(enc, tails, 1);
        bind(enc, a.gated ? in[6] : in[0], 2);
        bind(enc, out, 3);
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        bind_lanes(enc, 5);
        [enc setBytes:lane_of.data() length:lane_of.size() atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(heads, n, 1) threadsPerThreadgroup:MTLSizeMake(kSimd, 1, 1)];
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

bool metal_step_attn_takes(const tsg_metal_step_attn& a)
{
    if ((a.head_dim != 128 && a.head_dim != 256) || a.kv_heads < 1 || a.heads < a.kv_heads || a.heads % a.kv_heads != 0 || a.heads / a.kv_heads > kLines
        || a.heads + a.kv_heads > 1024 || !turns(a.turned, a.head_dim) || a.window < 1 || a.window > (std::int64_t(1) << 20) || a.lanes.empty() || a.lanes.size() > kLanes)
        return false;
    for (const auto& l : a.lanes)
    {
        if (!cells_of(l.cells)) return false;
        for (const ggml_tensor* c : { l.k, l.v })
            if (c == nullptr || c->type != GGML_TYPE_F16 || !ggml_is_contiguous(c) || c->ne[0] != a.head_dim || c->ne[1] != l.k->ne[1] || c->ne[2] != a.kv_heads || c->ne[3] != 1)
                return false;
        if (l.k->ne[1] < l.cells->ne[0]) return false;
    }
    return true;
}

std::int64_t metal_step_attn_rows(const tsg_metal_step_attn& a)
{
    const Plan plan(a);
    return plan.queries() + plan.sums() + plan.tails(a);
}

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
    if (desc == nullptr || desc->object == nullptr || (desc->kind != TSG_METAL_STEP_ATTENTION && desc->kind != TSG_METAL_STEP_INDEX_KEYS))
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
