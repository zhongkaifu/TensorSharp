// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_delta_product.h; the kernels are tsm/kernels/tsg_delta_product.metal.
#include "tsg_delta_product.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_stream.h"
#include "tsg_metal_step.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsg_delta_product_source.inc"

namespace
{
    constexpr const char* kWho = "delta product";
    constexpr std::int64_t kKeys = tsg::kDeltaProductKeys, kValues = tsg::kDeltaProductValues, kUpdates = tsg::kDeltaProductUpdates, kTaps = tsg::kDeltaProductTaps;
    constexpr std::int64_t kBlock = 16;               // a prompt's tokens a block (tsg_delta_product.metal)
    // The blocks of a prompt's pass; two passes are in flight. Few, as each kernel then finds what the one before it made in the GPU's caches:
    // 4,096 rows of 24 heads take 3.75 ms on an M5 Pro at 3 to 8 blocks, 5 ms at 32.
    constexpr std::int64_t kPass = 4;
    constexpr std::size_t kSequences = 64;            // of a dispatch
    constexpr NSUInteger kGroups = 8, kLanes = 32;

    // tsg_delta_product.metal's argument blocks, byte for byte.
    struct Args
    {
        std::uint32_t heads, rows, from, blocks, ld[6];
        float key_eps, out_eps, decay_min;
    };
    struct Sequence
    {
        std::uint64_t window, state, saved, history, follows;
        std::uint32_t first, rows, saved_rows, kept;
    };
    static_assert(sizeof(Args) == 52 && sizeof(Sequence) == 56 && kSequences * sizeof(Sequence) <= 4096, "tsg_delta_product.metal");

    enum Kernel
    {
        ROWS, WINDOW_8, WINDOW_16, FOLD, INPUTS_F32, INPUTS_F16, HISTORY_F32, HISTORY_F16, SCAN, OUTPUTS_F32, OUTPUTS_F16, OUTPUTS_F32_HALVES, OUTPUTS_F16_HALVES,
        WINDOW_8_TREE, WINDOW_16_TREE, FOLD_TREE
    };

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgDeltaProductSource,
                                         { "tsg_dp_step_rows", "tsg_dp_step_window_8", "tsg_dp_step_window_16", "tsg_dp_step_fold", "tsg_dp_prompt_inputs_f32",
                                           "tsg_dp_prompt_inputs_f16", "tsg_dp_prompt_window_f32", "tsg_dp_prompt_window_f16", "tsg_dp_prompt_scan",
                                           "tsg_dp_prompt_outputs_f32", "tsg_dp_prompt_outputs_f16", "tsg_dp_prompt_outputs_f32_halves",
                                           "tsg_dp_prompt_outputs_f16_halves", "tsg_dp_step_window_8_tree", "tsg_dp_step_window_16_tree", "tsg_dp_step_fold_tree" },
                                         kGroups * kLanes, kLanes, "delta-product layers run as ggml's ops" };
        id<MTLBuffer> paths = nil;   // what the last commit without a node kept (outside a stream it has ended when the next one comes)
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    std::int64_t channels_of(std::int64_t heads) { return heads * (kKeys * (1 + kUpdates) + kValues * kUpdates); }
    std::int64_t blocks_of(std::int64_t rows) { return (rows + kBlock - 1) / kBlock; }
    bool is_prompt(const tsg_delta_product_sequence& l) { return !l.is_window() && l.rows > 1; }

    ggml_metal_buffer_id cells(const tsg_delta_product_cells& c)
    {
        if (c.leaf == nullptr) throw std::runtime_error("a node without its sequence's memory");
        ggml_metal_buffer_id b = tsg::metal::bytes_of(c.leaf, kWho);
        b.offs += c.offset;
        return b;
    }
    ggml_metal_buffer_id at(ggml_metal_buffer_id b, std::size_t bytes)
    {
        b.offs += bytes;
        return b;
    }

    // What the passes of a step's prompts keep behind the outputs: for each of `blocks` blocks its keys, values, gates and outputs.
    struct Scratch
    {
        std::int64_t blocks = 0;
        std::size_t block[4], from[4], bytes = 0;
        explicit Scratch(const tsg_delta_product& d)
        {
            for (const tsg_delta_product_sequence& l : d.sequences)
                if (is_prompt(l)) blocks += blocks_of(l.rows);
            blocks = std::min(blocks, 2 * kPass);
            const std::size_t heads = static_cast<std::size_t>(d.heads), half = sizeof(std::uint16_t);
            block[0] = heads * (kBlock * (kUpdates + 1)) * kKeys * half;
            block[1] = heads * kValues * (kBlock * kUpdates) * half;
            block[2] = heads * 64 * sizeof(float);
            block[3] = heads * kValues * kBlock * half;
            for (int i = 0; i < 4; i++)
            {
                from[i] = bytes;
                bytes += block[i] * static_cast<std::size_t>(blocks);
            }
        }
    };

    // One sequence of the step and where its memory is.
    struct Member
    {
        const tsg_delta_product_sequence* layer;
        std::int64_t first;
        ggml_metal_buffer_id window{}, state{}, saved{}, history{}, follows{};
        std::size_t follows_bytes = 0;
        Member(const tsg_delta_product_sequence& l, std::int64_t row) : layer(&l), first(row)
        {
            window = cells(l.window);
            state = cells(l.state);
            if (!l.is_window()) return;
            saved = cells(l.saved);
            history = cells(l.history);
            if (l.follows == nullptr) return;
            follows = tsg::metal::bytes_of(l.follows, kWho);
            follows_bytes = ggml_nbytes(l.follows);
        }
        bool branches() const { return follows.metal != nullptr; }
        // Its window and state, and its planes.
        void live(std::int64_t heads, std::vector<tsg::metal::Range>& to) const
        {
            to.push_back(tsg::metal::range_of(window, floats(3 * channels_of(heads))));
            to.push_back(tsg::metal::range_of(state, floats(kKeys * kValues * heads)));
        }
        void planes(std::int64_t heads, std::vector<tsg::metal::Range>& to) const
        {
            to.push_back(tsg::metal::range_of(saved, floats((channels_of(heads) + (1 + kUpdates) * heads) * layer->saved_rows)));
            to.push_back(tsg::metal::range_of(history, floats((3 + layer->rows) * channels_of(heads))));
        }
        // What its rows follow, where they branch.
        void order(std::vector<tsg::metal::Range>& to) const
        {
            if (branches()) to.push_back(tsg::metal::range_of(follows, follows_bytes));
        }
    };

    // Whether the windows of a node branch: all of them, or none.
    bool branches(const std::vector<Member>& windows)
    {
        const std::size_t n = static_cast<std::size_t>(std::count_if(windows.begin(), windows.end(), [](const Member& m) { return m.branches(); }));
        if (n != 0 && n != windows.size()) throw std::runtime_error("windows of which some branch");
        return n != 0;
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void bind_table(id<MTLComputeCommandEncoder> enc, const std::vector<Member>& members, std::size_t from, std::size_t count, NSUInteger index)
    {
        Sequence table[kSequences];
        tsg::metal::Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
        for (std::size_t i = 0; i < count; i++)
        {
            const Member& m = members[from + i];
            table[i] = { address(m.window), address(m.state), m.saved.metal != nullptr ? address(m.saved) : 0, m.history.metal != nullptr ? address(m.history) : 0,
                         m.branches() ? address(m.follows) : 0, static_cast<std::uint32_t>(m.first), static_cast<std::uint32_t>(m.layer->rows),
                         static_cast<std::uint32_t>(m.layer->saved_rows), static_cast<std::uint32_t>(m.layer->kept) };
        }
        [enc setBytes:table length:count * sizeof(Sequence) atIndex:index];
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_layer(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_delta_product& d, const tsg_dsv4_fused_desc& desc)
    {
        using namespace tsg::metal;
        const std::int64_t heads = d.heads, K = heads * kKeys, V = heads * kValues, channels = channels_of(heads);
        std::vector<Member> singles, windows, prompts;
        std::int64_t rows = 0, widest = 0;
        for (const tsg_delta_product_sequence& l : d.sequences)
        {
            if (l.rows < 1 || (l.is_window() && (l.rows > tsg::kDeltaProductWindow || l.rows > l.saved_rows))) throw std::runtime_error("a window of other rows");
            (l.is_window() ? windows : l.rows == 1 ? singles : prompts).emplace_back(l, rows);
            if (l.is_window()) widest = std::max<std::int64_t>(widest, l.rows);
            rows += l.rows;
        }
        const Scratch scratch(d);
        if (rows == 0 || node->ne[0] != V || node->type != GGML_TYPE_F32 || ggml_nbytes(node) < floats(V * rows) + scratch.bytes)
            throw std::runtime_error("a step of other sequences");

        // The projections' rows, then what every row shares.
        const std::int64_t width[6] = { K, kUpdates * K, kUpdates * V, V, heads, kUpdates * heads }, elements[4] = { kTaps * channels, heads, heads, V };
        ggml_metal_buffer_id operands[10];
        Range ranges[10];
        Args args{};
        args.heads = static_cast<std::uint32_t>(heads);
        args.out_eps = desc.f0;
        args.key_eps = desc.f1;
        args.decay_min = d.decay_min;
        for (int i = 0; i < 10; i++)
        {
            const ggml_tensor* t = node->src[i];
            if (t == nullptr || t->type != GGML_TYPE_F32) throw std::runtime_error("a node without its operands");
            if (i < 6 ? t->nb[0] != sizeof(float) || t->ne[0] != width[i] || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1
                      : !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i - 6])
                throw std::runtime_error("an operand of another shape");
            if (i < 6) args.ld[i] = static_cast<std::uint32_t>(t->nb[1] / sizeof(float));
            operands[i] = bytes_of(t, kWho);
            ranges[i] = range_of(operands[i], ggml_nbytes(t));
        }
        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        const auto out_rows = [&](std::int64_t first, std::int64_t count) { return range_from(out, floats(first * V), floats(count * V)); };

        // The rows of their own, and the verify windows.
        const bool tree = branches(windows);
        for (const bool window : { false, true })
        {
            const std::vector<Member>& members = window ? windows : singles;
            for (std::size_t from = 0; from < members.size(); from += kSequences)
            {
                const std::size_t count = std::min(kSequences, members.size() - from);
                std::vector<Range> reads(ranges, ranges + 10), writes;
                for (std::size_t i = from; i < from + count; i++)
                {
                    members[i].live(heads, window ? reads : writes);
                    if (window) members[i].planes(heads, writes);
                    members[i].order(reads);
                    writes.push_back(out_rows(members[i].first, members[i].layer->rows));
                }
                id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
                [enc setComputePipelineState:s.pipelines[!window ? ROWS : widest <= 8 ? tree ? WINDOW_8_TREE : WINDOW_8 : tree ? WINDOW_16_TREE : WINDOW_16]];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                for (int i = 0; i < 10; i++) bind(enc, operands[i], 1 + i);
                bind_table(enc, members, from, count, 11);
                bind(enc, out, 12);
                const NSUInteger room = widest <= 8 ? 8 : 16;
                [enc setThreadgroupMemoryLength:window ? room * 796 + room * room * 12 : 3344 atIndex:0];   // tsg_dp_window_shared, tsg_dp_row
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(heads), count, 1) threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups, 1, 1)];
            }
        }
        if (prompts.empty()) return;

        // The prompts, in waves of up to kPass blocks, one run of blocks of each sequence at most. A wave's inputs are made while the one before
        // it is scanned, and its outputs while the next one is.
        struct Unit { const Member* m; std::int64_t block, blocks, slot; };
        std::vector<std::vector<Unit>> waves;
        {
            std::vector<std::int64_t> done(prompts.size(), 0);
            for (bool more = true; more;)
            {
                more = false;
                std::vector<Unit> wave;
                std::int64_t taken = 0;
                const std::int64_t base = waves.size() % 2 == 0 ? 0 : kPass;
                for (std::size_t i = 0; i < prompts.size(); i++)
                {
                    const std::int64_t left = blocks_of(prompts[i].layer->rows) - done[i], take = std::min(left, kPass - taken);
                    if (take > 0)
                    {
                        wave.push_back({ &prompts[i], done[i], take, base + taken });
                        done[i] += take;
                        taken += take;
                    }
                    more = more || take < left;
                }
                waves.push_back(std::move(wave));
            }
        }
        const ggml_metal_buffer_id kept = at(out, floats(V * rows));
        const auto slot = [&](const Unit& u, int part) { return at(kept, scratch.from[part] + scratch.block[part] * static_cast<std::size_t>(u.slot)); };
        const auto slot_range = [&](const Unit& u, int part) { return range_of(slot(u, part), scratch.block[part] * static_cast<std::size_t>(u.blocks)); };
        const auto operand = [&](const Unit& u, int i) { return i < 6 ? at(operands[i], floats(u.m->first * args.ld[i])) : operands[i]; };
        const auto args_of = [&](const Unit& u) {
            Args a = args;
            a.rows = static_cast<std::uint32_t>(u.m->layer->rows);
            a.from = static_cast<std::uint32_t>(u.block * kBlock);
            a.blocks = static_cast<std::uint32_t>(u.blocks);
            return a;
        };
        const auto inputs = [&](const Unit& u) {
            const Args a = args_of(u);
            // The first block alone reads the window. Later ones would wait for the kernel that writes it (history).
            const ggml_metal_buffer_id window = u.block == 0 ? u.m->window : operand(u, 0);
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { ranges[0], ranges[1], ranges[2], ranges[4], ranges[5], ranges[6], ranges[7], ranges[8],
                u.block == 0 ? range_of(window, floats(3 * channels)) : ranges[0] }, { slot_range(u, 0), slot_range(u, 1), slot_range(u, 2) });
            [enc setComputePipelineState:s.pipelines[INPUTS_F32]];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            for (int i = 0; i < 3; i++) bind(enc, operand(u, i), 1 + i);
            bind(enc, window, 4);
            bind(enc, operand(u, 4), 5);
            bind(enc, operand(u, 5), 6);
            for (int i = 6; i < 9; i++) bind(enc, operands[i], 1 + i);
            for (int part = 0; part < 3; part++) bind(enc, slot(u, part), 10 + part);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(6 * heads), static_cast<NSUInteger>(u.blocks), 1) threadsPerThreadgroup:MTLSizeMake(4 * kLanes, 1, 1)];
        };
        const auto scan = [&](const Unit& u) {
            const Args a = args_of(u);
            const Range cells_of = range_of(u.m->state, floats(kKeys * V));
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { slot_range(u, 0), slot_range(u, 1), slot_range(u, 2), cells_of }, { cells_of, slot_range(u, 3) });
            [enc setComputePipelineState:s.pipelines[SCAN]];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            for (int part = 0; part < 3; part++) bind(enc, slot(u, part), 1 + part);
            bind(enc, u.m->state, 4);
            bind(enc, slot(u, 3), 5);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(8 * heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(2 * kLanes, 1, 1)];
        };
        const auto history = [&](const Unit& u) {
            const Args a = args_of(u);
            const Range window = range_of(u.m->window, floats(3 * channels));
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { ranges[0], ranges[1], ranges[2], window }, { window });
            [enc setComputePipelineState:s.pipelines[HISTORY_F32]];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            for (int i = 0; i < 3; i++) bind(enc, operand(u, i), 1 + i);
            bind(enc, u.m->window, 4);
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(channels), 1, 1) threadsPerThreadgroup:MTLSizeMake(kGroups * kLanes, 1, 1)];
        };
        const auto outputs = [&](const Unit& u) {
            const Args a = args_of(u);
            const std::int64_t first = u.m->first + u.block * kBlock, count = std::min<std::int64_t>(u.m->layer->rows - u.block * kBlock, u.blocks * kBlock);
            const ggml_metal_buffer_id y = at(out, floats(u.m->first * V));
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { slot_range(u, 3), ranges[3], ranges[9] }, { range_from(y, floats((first - u.m->first) * V), floats(count * V)) });
            [enc setComputePipelineState:s.pipelines[OUTPUTS_F32]];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, slot(u, 3), 1);
            bind(enc, operand(u, 3), 2);
            bind(enc, operands[9], 3);
            bind(enc, y, 4);
            bind(enc, y, 5);   // (a scale is a half row's)
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(heads), static_cast<NSUInteger>(u.blocks), 1) threadsPerThreadgroup:MTLSizeMake(2 * kLanes, 1, 1)];
        };
        for (const Unit& u : waves[0]) inputs(u);
        for (std::size_t w = 0; w < waves.size(); w++)
        {
            if (w > 0)
                for (const Unit& u : waves[w - 1]) outputs(u);
            for (const Unit& u : waves[w]) scan(u);
            for (const Unit& u : waves[w])
                if (u.block == 0) history(u);
            if (w + 1 < waves.size())
                for (const Unit& u : waves[w + 1]) inputs(u);
        }
        for (const Unit& u : waves.back()) outputs(u);
    }

    // `paths`: the rows that the windows with a path keep (a commit without a node).
    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_commit(State& s, ggml_metal_device_t dev, const tsg_delta_product& d, float key_eps, const std::vector<std::int32_t>& paths = {})
    {
        using namespace tsg::metal;
        std::vector<Member> members;
        bool along = false;
        for (const tsg_delta_product_sequence& l : d.sequences)
        {
            if (!l.is_window() || l.kept < 1 || l.kept > l.rows || l.rows > l.saved_rows) throw std::runtime_error("a commit of other rows");
            members.emplace_back(l, 0);
            along |= l.path >= 0;
        }
        if (along)
        {
            // The first rows of the windows that keep those are a path as well.
            std::vector<std::int32_t> rows = paths;
            const std::size_t given = rows.size();
            for (std::int32_t r = 0; r < tsg::kDeltaProductWindow; r++) rows.push_back(r);
            s.paths = [(__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev) newBufferWithBytes:rows.data() length:rows.size() * sizeof(std::int32_t)
                                                                                           options:MTLResourceStorageModeShared];
            if (s.paths == nil) throw std::runtime_error("no room for the kept rows");
            tsg::metal_stream_keep((__bridge void*) s.paths);
            for (Member& m : members)
            {
                const std::size_t from = m.layer->path >= 0 ? static_cast<std::size_t>(m.layer->path) : given, kept = static_cast<std::size_t>(m.layer->kept);
                if (m.branches() || kept > static_cast<std::size_t>(tsg::kDeltaProductWindow) || (m.layer->path >= 0 && from + kept > given))
                    throw std::runtime_error("a commit of other paths");
                m.follows.metal = (__bridge void*) s.paths;
                m.follows.offs = from * sizeof(std::int32_t);
                m.follows_bytes = kept * sizeof(std::int32_t);
            }
        }
        const bool tree = branches(members);
        Args args{};
        args.heads = static_cast<std::uint32_t>(d.heads);
        args.key_eps = key_eps;
        for (std::size_t from = 0; from < members.size(); from += kSequences)
        {
            const std::size_t count = std::min(kSequences, members.size() - from);
            std::vector<Range> reads, writes;
            for (std::size_t i = from; i < from + count; i++)
            {
                members[i].planes(d.heads, reads);
                members[i].order(reads);
                members[i].live(d.heads, writes);
            }
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
            [enc setComputePipelineState:s.pipelines[tree ? FOLD_TREE : FOLD]];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            bind_table(enc, members, from, count, 1);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.heads), count, 1) threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups, 1, 1)];
        }
    }

    // `encode` puts a node's kernels behind what is encoded; false, with the last error, where it could not.
    template <class Encode>
    bool encoded(ggml_backend* backend, Encode encode)
    {
        State& s = state();
        try
        {
            std::lock_guard<std::mutex> lock(s.mu);
            ggml_metal_device_t dev = tsg::metal::device_of(backend);
            @autoreleasepool
            {
                if (dev == nullptr || !s.pipelines.ready(dev)) throw std::runtime_error("the kernels are not available");
                encode(s, dev);
                tsg::metal::node_encoder().encoded();
                s.nodes.fetch_add(1, std::memory_order_relaxed);
            }
            return true;
        }
        catch (const std::exception& e)
        {
            tsg::set_last_error(std::string(kWho) + ": " + e.what());
            std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
            return false;
        }
    }
}

namespace tsg
{
bool metal_delta_product_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr || !metal_step_takes_part(METAL_STEP_DELTA_NET)) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.pipelines.ready(dev); }
}

std::int64_t metal_delta_product_rows(const tsg_delta_product& step)
{
    const std::size_t row = floats(step.heads * kValues);
    return static_cast<std::int64_t>((Scratch(step).bytes + row - 1) / row);
}

bool metal_delta_product_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
    const bool ok = encoded(backend, [&](State& s, ggml_metal_device_t dev) {
        if (desc == nullptr || desc->object == nullptr || (desc->kind != TSG_DELTA_PRODUCT && desc->kind != TSG_DELTA_PRODUCT_COMMIT))
            throw std::runtime_error("not one of its nodes");
        const auto& d = *static_cast<const tsg_delta_product*>(desc->object);
        if (@available(macOS 13.0, iOS 16.0, *))
        {
            if (desc->kind == TSG_DELTA_PRODUCT) run_layer(s, dev, node, d, *desc);
            else run_commit(s, dev, d, desc->f1);
        }
    });
    if (ok && wait) metal::node_encoder().wait();
    return ok && !(wait && metal::node_encoder().failed());
}

bool metal_delta_product_commit(ggml_backend* backend, const tsg_delta_product& windows, float key_eps, const std::vector<std::int32_t>& paths)
{
    return encoded(backend, [&](State& s, ggml_metal_device_t dev) {
        if (@available(macOS 13.0, iOS 16.0, *)) run_commit(s, dev, windows, key_eps, paths);
    });
}

std::int64_t metal_delta_product_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
