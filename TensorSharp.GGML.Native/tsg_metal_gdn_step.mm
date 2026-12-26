// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_gdn_step.h; the kernels are tsm/kernels/tsg_gdn_step.metal.
#include "tsg_metal_gdn_step.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

#include "tsg_gdn_step_source.inc"

namespace
{
    constexpr const char* kWho = "delta-net step";
    constexpr std::int64_t kWidth = 128;          // a head's keys and values
    constexpr std::int64_t kWindowRows = 16, kKeyShare = 4;
    constexpr std::size_t kSequences = tsg::kMetalGdnStepSequences;
    constexpr NSUInteger kGroups = 8, kLanes = 32;   // the simdgroups of a value head (of a row's fewer where a threadgroup has no room for them)

    // tsg_gdn_step.metal's argument blocks, byte for byte.
    struct Args
    {
        std::uint32_t rows, key_heads, value_heads, ld_qkv, ld_z, ld_alpha, ld_beta, sigmoid_gate;
        float l2_eps, rms_eps;
    };
    struct Sequence
    {
        std::uint64_t window, state, saved, history;
        std::uint32_t first, rows, saved_rows, kept;
    };
    struct Copy { std::uint64_t from, to, floats; };
    static_assert(sizeof(Args) == 40 && sizeof(Sequence) == 48 && sizeof(Copy) == 24, "tsg_gdn_step.metal");
    static_assert(kSequences * sizeof(Sequence) <= 4096, "a table goes in the encoder's own bytes");

    enum Kernel { ROWS_8, ROWS_4, ROWS_2, WINDOW_8, WINDOW_16, FOLD, COPIES };

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgGdnStepSource,
                                         { "tsg_gdn_step_rows_8", "tsg_gdn_step_rows_4", "tsg_gdn_step_rows_2", "tsg_gdn_step_window_8", "tsg_gdn_step_window_16",
                                           "tsg_gdn_step_fold", "tsg_gdn_step_copies" },
                                         kGroups * kLanes, kLanes, "a step's delta-net layers run as ggml's ops" };
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    // The threads that a test leaves a threadgroup, as another GPU would (TSGgml_MetalDeltaNetStepTestThreads); 0: the pipeline's own limit.
    std::atomic<int> g_test_threads{0};

    // The kernel of a row's step whose threadgroup, `share` value heads of one key head, has room on this device, the one of the most
    // simdgroups a head; -1 where none has. The first simdgroups take q, k and each head's v, one each.
    int rows_kernel(const State& s, std::int64_t share)
    {
        const int most = g_test_threads.load(std::memory_order_acquire);
        for (int k = ROWS_8; k <= ROWS_2; k++)
        {
            const std::int64_t groups = share * static_cast<std::int64_t>(kGroups >> (k - ROWS_8));
            const NSUInteger room = most > 0 ? static_cast<NSUInteger>(most) : s.pipelines[k].maxTotalThreadsPerThreadgroup;
            if (groups >= 2 + share && kLanes * static_cast<NSUInteger>(groups) <= room) return k;
        }
        return -1;
    }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    ggml_metal_buffer_id cells(const tsg_metal_gdn_cells& c)
    {
        if (c.leaf == nullptr) throw std::runtime_error("a node without its sequence's memory");
        ggml_metal_buffer_id b = tsg::metal::bytes_of(c.leaf, kWho);
        b.offs += c.offset;
        return b;
    }

    // The memory of a node's or a commit's sequences: what of it a dispatch reads and writes, and the tables the kernels take.
    struct Sequences
    {
        struct Bound { ggml_metal_buffer_id window, state, saved, history; };
        std::vector<Bound> bound;
        std::vector<tsg::metal::Range> cells_, planes;   // windows and states; saved planes and histories
        const tsg_metal_gdn_step& d;

        Sequences(const tsg_metal_gdn_step& step, bool windows) : d(step)
        {
            using tsg::metal::range_of;
            const std::int64_t V = d.value_heads * kWidth, channels = 2 * d.key_heads * kWidth + V;
            for (const tsg_metal_gdn_layer& l : d.layers)
            {
                bound.push_back({ cells(l.window), cells(l.state), {}, {} });
                cells_.push_back(range_of(bound.back().window, floats(3 * channels)));
                cells_.push_back(range_of(bound.back().state, floats(kWidth * V)));
                if (!windows) continue;
                bound.back().saved = cells(l.saved);
                bound.back().history = cells(l.history);
                planes.push_back(range_of(bound.back().saved, floats((channels + 2 * d.value_heads) * l.saved_rows)));
                planes.push_back(range_of(bound.back().history, floats((3 + l.rows) * channels)));
            }
        }

        // The table of `count` of them from `from` on, the rows of the first one of these at row 0 of the step.
        API_AVAILABLE(macos(13.0), ios(16.0))
        void bind(id<MTLComputeCommandEncoder> enc, std::size_t from, std::size_t count, NSUInteger index) const
        {
            Sequence table[kSequences];
            tsg::metal::Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
            std::uint32_t first = 0;
            for (std::size_t i = 0; i < count; i++)
            {
                const Bound& b = bound[from + i];
                const tsg_metal_gdn_layer& l = d.layers[from + i];
                table[i] = { address(b.window), address(b.state), b.saved.metal != nullptr ? address(b.saved) : 0, b.history.metal != nullptr ? address(b.history) : 0,
                             first, static_cast<std::uint32_t>(l.rows), static_cast<std::uint32_t>(l.saved_rows), static_cast<std::uint32_t>(l.kept) };
                first += static_cast<std::uint32_t>(l.rows);
            }
            [enc setBytes:table length:count * sizeof(Sequence) atIndex:index];
        }
    };

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_step(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_gdn_step& d, bool windows)
    {
        using namespace tsg::metal;
        const std::int64_t K = d.key_heads * kWidth, V = d.value_heads * kWidth;
        std::int64_t rows = 0, widest = 0;
        for (const tsg_metal_gdn_layer& l : d.layers)
        {
            if (windows ? !tsg::metal_gdn_step_takes_window(l.rows, l.saved_rows) : l.rows != 1) throw std::runtime_error("a window of other rows");
            rows += l.rows;
            widest = std::max<std::int64_t>(widest, l.rows);
        }
        if (d.layers.empty() || d.layers.size() > kSequences || node->ne[0] != V || node->ne[1] != (windows ? 2 : 1) * rows)
            throw std::runtime_error("a step of other sequences");
        const int kernel = !windows ? rows_kernel(s, d.value_heads / d.key_heads) : widest <= 8 ? WINDOW_8 : WINDOW_16;
        if (kernel < 0) throw std::runtime_error("a threadgroup here has no room for a key head's value heads");

        // The operands that every row shares or has one of.
        const std::int64_t width[4] = { 2 * K + V, V, d.value_heads, d.value_heads }, elements[4] = { 4 * (2 * K + V), d.value_heads, d.value_heads, kWidth };
        ggml_metal_buffer_id operands[8];
        std::uint32_t ld[4];
        std::vector<Range> reads;
        for (int i = 0; i < 8; i++)
        {
            const ggml_tensor* t = node->src[i];
            if (t == nullptr || t->type != GGML_TYPE_F32) throw std::runtime_error("a node without its operands");
            if (i < 4 ? t->nb[0] != sizeof(float) || t->ne[0] != width[i] || t->ne[1] != rows || t->ne[2] != 1 || t->ne[3] != 1
                      : !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i - 4])
                throw std::runtime_error("an operand of another shape");
            if (i < 4) ld[i] = static_cast<std::uint32_t>(t->nb[1] / sizeof(float));
            operands[i] = bytes_of(t, kWho);
            reads.push_back(range_of(operands[i], ggml_nbytes(t)));
        }
        const Args args{ static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(d.key_heads), static_cast<std::uint32_t>(d.value_heads), ld[0], ld[1], ld[2], ld[3],
                         d.sigmoid_gate ? 1u : 0u, d.eps, d.eps };
        const ggml_metal_buffer_id out = bytes_of(node, kWho);

        // A row of its own moves its sequence's window and state on; a verify window reads them and writes what the commit needs.
        const Sequences sequences(d, windows);
        std::vector<Range> writes = windows ? sequences.planes : sequences.cells_;
        writes.push_back(range_of(out, floats(V * node->ne[1])));
        if (windows) reads.insert(reads.end(), sequences.cells_.begin(), sequences.cells_.end());
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        [enc setComputePipelineState:s.pipelines[kernel]];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        for (int i = 0; i < 8; i++) bind(enc, operands[i], 1 + i);
        sequences.bind(enc, 0, d.layers.size(), 9);
        bind(enc, out, 10);
        const NSUInteger count = d.layers.size();
        if (!windows)
        {
            [enc setThreadgroupMemoryLength:32 * 16 * 2 + 32 * 16 * 8 + 32 atIndex:0];   // tsg_gdn_step_shared
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.key_heads), count, 1)
                threadsPerThreadgroup:MTLSizeMake(kLanes * (kGroups >> (kernel - ROWS_8)) * static_cast<NSUInteger>(d.value_heads / d.key_heads), 1, 1)];
            return;
        }
        std::uint32_t paths[kWindowRows];   // a chain: every row behind all of those before it
        for (int r = 0; r < kWindowRows; r++) paths[r] = (2u << r) - 1;
        [enc setBytes:paths length:sizeof(paths) atIndex:11];
        const NSUInteger room = kernel == WINDOW_8 ? 8 : 16;
        [enc setThreadgroupMemoryLength:(room * 1024 + room * room * 4 + room * 8 + 15) / 16 * 16 atIndex:0];   // tsg_gdn_window_shared
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.value_heads), count, 1) threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups, 1, 1)];
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_commit(State& s, ggml_metal_device_t dev, const tsg_metal_gdn_step& d, const std::vector<tsg_metal_gdn_copy>& copies)
    {
        using namespace tsg::metal;
        for (const tsg_metal_gdn_layer& l : d.layers)
            if (!tsg::metal_gdn_step_takes_window(l.rows, l.saved_rows) || l.kept < 1 || l.kept > l.rows) throw std::runtime_error("a commit of other rows");
        const Sequences sequences(d, /*windows =*/ true);
        std::vector<Range> reads = sequences.planes, writes = sequences.cells_;
        std::vector<std::pair<ggml_metal_buffer_id, ggml_metal_buffer_id>> moved;
        for (const tsg_metal_gdn_copy& c : copies)
        {
            if (c.floats < 4 || c.floats % 4 != 0) throw std::runtime_error("a copy of other cells");
            moved.emplace_back(cells(c.from), cells(c.to));
            reads.push_back(range_of(moved.back().first, floats(c.floats)));
            writes.push_back(range_of(moved.back().second, floats(c.floats)));
        }
        // The windows and the copies share nothing: one dispatch after another without a barrier.
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        if (!d.layers.empty())
        {
            const Args args{ 0, static_cast<std::uint32_t>(d.key_heads), static_cast<std::uint32_t>(d.value_heads), 0, 0, 0, 0, 0, 0.0f, 0.0f };
            std::uint32_t path[kWindowRows];
            for (std::uint32_t r = 0; r < kWindowRows; r++) path[r] = r;
            [enc setComputePipelineState:s.pipelines[FOLD]];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBytes:path length:sizeof(path) atIndex:2];
            for (std::size_t from = 0; from < d.layers.size(); from += kSequences)
            {
                const std::size_t count = std::min(kSequences, d.layers.size() - from);
                sequences.bind(enc, from, count, 1);
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.value_heads), count, 1) threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups, 1, 1)];
            }
        }
        constexpr std::size_t kCopies = 64;
        for (std::size_t from = 0; from < moved.size(); from += kCopies)
        {
            const std::size_t count = std::min(kCopies, moved.size() - from);
            Copy table[kCopies];
            Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
            std::int64_t most = 0;
            for (std::size_t i = 0; i < count; i++)
            {
                const std::int64_t n = copies[from + i].floats;
                table[i] = { address(moved[from + i].first), address(moved[from + i].second), static_cast<std::uint64_t>(n) };
                most = std::max(most, n);
            }
            [enc setComputePipelineState:s.pipelines[COPIES]];
            [enc setBytes:table length:count * sizeof(Copy) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((most + 1023) / 1024), count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // `encode(state, device)` under the lock, for a layer of the kernels' shape.
    template <typename Encode>
    bool encoded(ggml_backend* backend, const tsg_metal_gdn_step& d, const Encode& encode)
    {
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        try
        {
            ggml_metal_device_t dev = tsg::metal::device_of(backend);
            if (dev == nullptr || !tsg::metal_gdn_step_takes(kWidth, kWidth, d.key_heads, d.value_heads, 4)) throw std::runtime_error("a layer of another shape");
            @autoreleasepool
            {
                if (!s.pipelines.ready(dev)) throw std::runtime_error("the kernels are not available");
                if (@available(macOS 13.0, iOS 16.0, *)) encode(s, dev);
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
bool metal_gdn_step_available(ggml_backend* backend) { return metal_step_takes_part(METAL_STEP_DELTA_NET) && metal_gdn_step_runs(backend); }

bool metal_gdn_step_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.pipelines.ready(dev); }
}

bool metal_gdn_step_takes(std::int64_t dk, std::int64_t dv, std::int64_t key_heads, std::int64_t value_heads, std::int64_t taps)
{
    return dk == kWidth && dv == kWidth && taps == 4 && key_heads >= 1 && value_heads >= key_heads && value_heads % key_heads == 0
        && value_heads / key_heads <= kKeyShare && value_heads <= 1024;
}

bool metal_gdn_step_has_room(ggml_backend* backend, std::int64_t key_heads, std::int64_t value_heads)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.pipelines.ready(dev) && rows_kernel(s, value_heads / key_heads) >= 0; }
}

bool metal_gdn_step_takes_window(std::int64_t rows, std::int64_t saved_rows) { return rows >= 1 && rows <= kWindowRows && rows <= saved_rows && saved_rows <= 4096; }

bool metal_gdn_step_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
    if (desc == nullptr || desc->object == nullptr || (desc->kind != TSG_METAL_GDN_ROWS && desc->kind != TSG_METAL_GDN_WINDOWS))
    {
        set_last_error("delta-net step: not one of its nodes");
        return false;
    }
    const auto& d = *static_cast<const tsg_metal_gdn_step*>(desc->object);
    const bool ok = encoded(backend, d, [&](State& s, ggml_metal_device_t dev) {
        if (@available(macOS 13.0, iOS 16.0, *)) run_step(s, dev, node, d, desc->kind == TSG_METAL_GDN_WINDOWS);
    });
    if (ok && wait) metal::node_encoder().wait();
    return ok && !(wait && metal::node_encoder().failed());
}

bool metal_gdn_step_commit(ggml_backend* backend, const tsg_metal_gdn_step& windows, const std::vector<tsg_metal_gdn_copy>& copies)
{
    return encoded(backend, windows, [&](State& s, ggml_metal_device_t dev) {
        if (@available(macOS 13.0, iOS 16.0, *)) run_commit(s, dev, windows, copies);
    });
}

std::int64_t metal_gdn_step_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg

// For tests: a row's step runs as on a GPU that gives a threadgroup `threads` threads (0: this one's own limit). Returns the last value.
TSG_EXPORT int TSGgml_MetalDeltaNetStepTestThreads(int threads) { return g_test_threads.exchange(std::max(0, threads), std::memory_order_acq_rel); }
