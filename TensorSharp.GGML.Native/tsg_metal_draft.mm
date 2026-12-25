// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_draft.h; the kernels are tsm/kernels/tsg_draft.metal.
#include "tsg_metal_draft.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
#include "ggml_ops_internal.h"
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

#include "tsg_draft_source.inc"

namespace
{
    constexpr const char* kWho = "drafter step";
    constexpr NSUInteger kLanes = 32, kConvThreads = 64;

    // tsg_draft.metal's argument blocks, byte for byte.
    struct ConvArgs { std::uint32_t hidden, block, taps, group, stride; };
    struct WalkArgs { std::uint32_t k, rank, positions, requests; };

    enum Kernel { CONV, WALK };

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgDraftSource, { "tsg_draft_conv", "tsg_draft_walk" }, kConvThreads, kLanes,
                                         "a drafter's convolutions and its walk run as ggml's ops" };
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }
    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }

    // The bytes of an F32 operand of `n` values without gaps.
    ggml_metal_buffer_id operand(const ggml_tensor* t, std::int64_t n)
    {
        if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != n) throw std::runtime_error("an operand of another shape");
        return tsg::metal::bytes_of(t, kWho);
    }

    void run_conv(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const std::int64_t hidden = node->ne[0], rows = node->ne[1], taps = d.i1, group = d.i2, stride = d.i4;
        if (!tsg::metal_draft_takes_conv(hidden, taps, group) || d.i0 < 1 || (d.i3 != 0 && d.i3 != 1) || stride < 2 * taps * (hidden / group)) throw std::runtime_error("a convolution of another shape");
        const ggml_metal_buffer_id x = operand(node->src[0], hidden * rows), base = operand(node->src[2], 2 * taps * hidden), out = bytes_of(node, kWho);
        ggml_metal_buffer_id deltas = operand(node->src[1], stride * rows), filter = base;
        deltas.offs += floats(d.i3 * taps * (hidden / group));
        filter.offs += floats(d.i3 * taps * hidden);
        const ConvArgs args{ u32(hidden), u32(d.i0), u32(taps), u32(group), u32(stride) };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(x, floats(hidden * rows)), range_of(deltas, floats(stride * rows - d.i3 * taps * (hidden / group))), range_of(base, floats(2 * taps * hidden)) },
                                                               { range_of(out, floats(hidden * rows)) });
        [enc setComputePipelineState:s.pipelines[CONV]];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        bind(enc, x, 1);
        bind(enc, deltas, 2);
        bind(enc, filter, 3);
        bind(enc, out, 4);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(hidden / 4), static_cast<NSUInteger>(rows), 1) threadsPerThreadgroup:MTLSizeMake(kConvThreads, 1, 1)];
    }

    void run_walk(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const std::int64_t k = d.i0, rank = d.i1, positions = d.i2, requests = d.i3, rows = positions * requests;
        if (!tsg::metal_draft_takes_walk(k, rank) || positions < 1 || requests < 1 || node->ne[0] != requests || node->ne[1] != 2 * positions) throw std::runtime_error("a walk of another shape");
        const std::int64_t values[6] = { k * rows, k * rows, k * rows * rank, positions > 1 ? k * rows * rank : 0, rows * rank, requests * rank };
        ggml_metal_buffer_id in[6];
        std::vector<Range> reads;
        for (int i = 0; i < 6; i++)
        {
            // A block of one draft has no predecessors but its anchor.
            in[i] = values[i] == 0 ? in[2] : operand(node->src[i], values[i]);
            reads.push_back(range_of(in[i], floats(values[i])));
        }
        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        const WalkArgs args{ u32(k), u32(rank), u32(positions), u32(requests) };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, { range_of(out, floats(2 * rows)) });
        [enc setComputePipelineState:s.pipelines[WALK]];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        for (int i = 0; i < 6; i++) bind(enc, in[i], 1 + i);
        bind(enc, out, 7);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(requests), 1, 1) threadsPerThreadgroup:MTLSizeMake(kLanes, 1, 1)];
    }
}

namespace tsg
{
bool metal_draft_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr || !metal_step_takes_part(METAL_STEP_DRAFT)) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.pipelines.ready(dev); }
}

bool metal_draft_takes_conv(std::int64_t hidden, std::int64_t taps, std::int64_t group)
{
    return hidden >= 4 && hidden <= 65536 && taps >= 1 && taps <= 16 && group >= 4 && group % 4 == 0 && hidden % group == 0;
}

bool metal_draft_takes_walk(std::int64_t k, std::int64_t rank) { return k >= 1 && k <= 32 && 32 % k == 0 && rank >= 4 && rank % 4 == 0 && rank <= 8192; }

bool metal_draft_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (dev == nullptr || desc == nullptr) throw std::runtime_error("not one of its nodes");
        @autoreleasepool
        {
            if (!s.pipelines.ready(dev)) throw std::runtime_error("the kernels are not available");
            switch (desc->kind)
            {
            case TSG_GRAPH_DRAFT_CONV: run_conv(s, dev, node, *desc); break;
            case TSG_GRAPH_DRAFT_WALK: run_walk(s, dev, node, *desc); break;
            default: throw std::runtime_error("not one of its nodes");
            }
            metal::node_encoder().encoded();
            s.nodes.fetch_add(1, std::memory_order_relaxed);
            if (wait) metal::node_encoder().wait();
        }
        return !(wait && metal::node_encoder().failed());
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string(kWho) + ": " + e.what());
        std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
        return false;
    }
}

std::int64_t metal_draft_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
