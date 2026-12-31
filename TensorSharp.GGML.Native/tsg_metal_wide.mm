// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_wide_residual.h; the kernel is tsm/kernels/tsg_wide_residual.metal.
#include "tsg_wide_residual.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsg_wide_residual_source.inc"

namespace
{
    constexpr const char* kWho = "wide residual";
    constexpr std::int64_t kStreams = tsg::kWideStreams, kTile = 32;
    constexpr NSUInteger kThreads = 256;

    // tsg_wide_residual.metal's arguments, byte for byte.
    struct Args
    {
        std::uint32_t n, rows, addends, reads, floats, halves;
        float eps, keep[3], add[3], read[2][3];
    };
    static_assert(sizeof(Args) == 76, "tsg_wide_residual.metal");

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgWideResidualSource, { "tsg_wide_rows" }, kThreads, 32, "the streams are written and read by ggml's ops" };
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    std::int64_t whole_tiles(std::int64_t rows) { return (rows + kTile - 1) / kTile * kTile; }
    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_wide_residual& w)
    {
        using namespace tsg::metal;
        const std::int64_t width = kStreams * w.n;
        if (w.rows < 1 || w.addends < 0 || w.addends > 2 || w.reads < 0 || w.reads > 2 || node->type != GGML_TYPE_F32 || ggml_nbytes(node) < w.bytes())
            throw std::runtime_error("a node of another shape");
        const auto operand = [&](int i, std::int64_t count) {
            const ggml_tensor* t = node->src[i];
            if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != count) throw std::runtime_error("an operand of another shape");
            return bytes_of(t, kWho);
        };
        const ggml_metal_buffer_id out = bytes_of(node, kWho), streams = operand(0, width * w.rows);
        const auto part = [&](std::size_t at) { ggml_metal_buffer_id b = out; b.offs += at; return b; };
        std::vector<Range> reads{ range_of(streams, floats(width * w.rows)) }, writes;
        // Buffers that a pass does not touch are bound to something that it does.
        ggml_metal_buffer_id bound[12];
        std::fill(bound, bound + 12, streams);
        for (int i = 0; i < w.addends; i++)
        {
            bound[1 + i] = operand(1 + i, w.n * w.rows);
            reads.push_back(range_of(bound[1 + i], floats(w.n * w.rows)));
        }
        if (w.addends != 0)
        {
            bound[5] = out;
            writes.push_back(range_of(out, floats(width * w.rows)));
        }
        for (int i = 0; i < w.reads; i++)
        {
            bound[3 + i] = operand(1 + w.addends + i, w.n);
            reads.push_back(range_of(bound[3 + i], floats(w.n)));
            // The half rows' scales lie behind them.
            const std::size_t scales = w.half_bytes != 0 ? static_cast<std::size_t>(w.n * whole_tiles(w.rows)) * sizeof(std::uint16_t) : 0;
            if ((w.floats >> i & 1u) != 0)
            {
                bound[6 + i] = part(w.read_at(i));
                writes.push_back(range_of(bound[6 + i], floats(w.n * w.rows)));
            }
            if ((w.halves >> i & 1u) == 0) continue;
            if (scales == 0) throw std::runtime_error("half rows of too few rows");
            bound[8 + i] = part(w.halves_at(i));
            bound[10 + i] = part(w.halves_at(i) + scales);
            writes.push_back(range_of(bound[8 + i], scales + floats(w.rows)));
        }
        if (writes.empty()) return;   // nobody reads any of it

        Args a{};
        a.n = static_cast<std::uint32_t>(w.n);
        a.rows = static_cast<std::uint32_t>(w.rows);
        a.addends = static_cast<std::uint32_t>(w.addends);
        a.reads = static_cast<std::uint32_t>(w.reads);
        a.floats = w.floats;
        a.halves = w.halves;
        a.eps = w.eps;
        for (int c = 0; c < 3; c++)
        {
            a.keep[c] = w.keep[c];
            a.add[c] = w.add[c];
            for (int i = 0; i < 2; i++) a.read[i][c] = w.read[i][c];
        }
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        [enc setComputePipelineState:s.pipelines[0]];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        for (int i = 0; i < 12; i++) bind(enc, bound[i], 1 + i);
        [enc setThreadgroupMemoryLength:8 * 2 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(w.halves != 0 ? whole_tiles(w.rows) : w.rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreads, 1, 1)];
    }
}

namespace tsg
{
std::size_t metal_wide_half_bytes(std::int64_t hidden, std::int64_t rows)
{
    // (From the first row count that a product takes as halves: metal_step_takes_rows, K-quants.)
    return hidden % 32 == 0 && rows > 8 ? static_cast<std::size_t>(hidden * metal_step_half_rows(hidden, rows)) * sizeof(std::uint16_t) : 0;
}

bool metal_wide_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr || !metal_step_takes_part(METAL_STEP_HC)) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.pipelines.ready(dev); }
}

bool metal_wide_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    try
    {
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (desc == nullptr || desc->object == nullptr || desc->kind != TSG_WIDE_RESIDUAL) throw std::runtime_error("not one of its nodes");
        std::lock_guard<std::mutex> lock(s.mu);
        ggml_metal_device_t dev = metal::device_of(backend);
        @autoreleasepool
        {
            if (dev == nullptr || !s.pipelines.ready(dev)) throw std::runtime_error("the kernel is not available");
            if (@available(macOS 13.0, iOS 16.0, *)) run(s, dev, node, *static_cast<const tsg_wide_residual*>(desc->object));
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

std::int64_t metal_wide_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
