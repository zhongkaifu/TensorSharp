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
    constexpr std::int64_t kWindowRows = 16, kSequences = 64, kKeyShare = 4;
    constexpr NSUInteger kGroups = 8, kLanes = 32;   // the simdgroups of a value head

    // tsg_gdn_step.metal's argument blocks, byte for byte.
    struct Args
    {
        std::uint32_t rows, key_heads, value_heads, ld_qkv, ld_z, ld_alpha, ld_beta, saved_rows, kept, sigmoid_gate;
        float l2_eps, rms_eps;
    };
    static_assert(sizeof(Args) == 48, "tsg_gdn_step_args");
    struct Table { std::uint64_t p[kSequences]; };

    enum Kernel { ROWS, WINDOW_8, WINDOW_16, FOLD, KERNELS };
    constexpr const char* kNames[KERNELS] = { "tsg_gdn_step_rows", "tsg_gdn_step_window_8", "tsg_gdn_step_window_16", "tsg_gdn_step_fold" };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLComputePipelineState> pipelines[KERNELS] = {};
        int ready = 0;   // 0 untried, 1 the kernels run here, -1 they do not
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    // Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.ready != 0 && s.device == device) return s.ready > 0;
        s.device = device;
        s.ready = -1;
        if (@available(macOS 13.0, iOS 16.0, *)) {}
        else return false;   // no device addresses
        // Matrix products of a simdgroup, and its lanes' shuffles: what ggml-metal needs of a device for its own matrix kernels.
        if (![device supportsFamily:MTLGPUFamilyApple7]) return false;
        try
        {
            NSError* error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgGdnStepSource] options:tsg::metal::ggml_options(dev) error:&error];
            if (library == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
            for (int k = 0; k < KERNELS; k++)
            {
                id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:kNames[k]]];
                s.pipelines[k] = f != nil ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
                if (s.pipelines[k] == nil) throw std::runtime_error(std::string(kNames[k]) + ": " + (error ? error.localizedDescription.UTF8String : "no such kernel"));
                if (s.pipelines[k].maxTotalThreadsPerThreadgroup < kGroups * kLanes || s.pipelines[k].threadExecutionWidth != kLanes)
                    throw std::runtime_error(std::string(kNames[k]) + " has no room for its simdgroups here");
            }
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: a step's delta-net layers run as ggml's ops.\n", kWho, e.what());
            return false;
        }
        s.ready = 1;
        return true;
    }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    ggml_metal_buffer_id at(ggml_metal_buffer_id b, std::size_t offset) { b.offs += offset; return b; }
    ggml_metal_buffer_id cells(const tsg_metal_gdn_cells& c)
    {
        if (c.leaf == nullptr) throw std::runtime_error("a node without its sequence's memory");
        return at(tsg::metal::bytes_of(c.leaf, kWho), c.offset);
    }

    // The operands that ROWS and WINDOW share, checked, and the arguments they give.
    struct Operands
    {
        ggml_metal_buffer_id bytes[8];
        std::vector<tsg::metal::Range> ranges;
        Args args{};
        Operands(const ggml_tensor* node, const tsg_metal_gdn_step& d)
        {
            const std::int64_t K = d.key_heads * kWidth, V = d.value_heads * kWidth, n = d.rows;
            const std::int64_t width[4] = { 2 * K + V, V, d.value_heads, d.value_heads }, elements[4] = { 4 * (2 * K + V), d.value_heads, d.value_heads, kWidth };
            std::uint32_t ld[4];
            for (int i = 0; i < 8; i++)
            {
                const ggml_tensor* t = node->src[i];
                if (t == nullptr || t->type != GGML_TYPE_F32) throw std::runtime_error("a node without its operands");
                if (i < 4 ? t->nb[0] != sizeof(float) || t->ne[0] != width[i] || t->ne[1] != n || t->ne[2] != 1 || t->ne[3] != 1
                          : !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i - 4])
                    throw std::runtime_error("an operand of another shape");
                if (i < 4) ld[i] = static_cast<std::uint32_t>(t->nb[1] / sizeof(float));
                bytes[i] = tsg::metal::bytes_of(t, kWho);
                ranges.push_back(tsg::metal::range_of(bytes[i], ggml_nbytes(t)));
            }
            args = { static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(d.key_heads), static_cast<std::uint32_t>(d.value_heads), ld[0], ld[1], ld[2], ld[3],
                     static_cast<std::uint32_t>(d.saved_rows), 0, d.sigmoid_gate ? 1u : 0u, d.eps, d.eps };
        }
        void bind(id<MTLComputeCommandEncoder> enc) const
        {
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            for (int i = 0; i < 8; i++) tsg::metal::bind(enc, bytes[i], 1 + i);
        }
    };

    API_AVAILABLE(macos(13.0), ios(16.0))
    void run_rows(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_gdn_step& d)
    {
        using namespace tsg::metal;
        const Operands in(node, d);
        const std::int64_t V = d.value_heads * kWidth, channels = 2 * d.key_heads * kWidth + V;
        if (node->ne[0] != V || node->ne[1] != d.rows || static_cast<int>(d.layers.size()) != d.rows) throw std::runtime_error("a step of other sequences");
        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        std::vector<Range> writes{ range_of(out, floats(V * d.rows)) };
        std::vector<ggml_metal_buffer_id> windows, states;
        for (const tsg_metal_gdn_layer& l : d.layers)
        {
            windows.push_back(cells(l.window));
            states.push_back(cells(l.state));
            writes.push_back(range_of(windows.back(), floats(3 * channels)));
            writes.push_back(range_of(states.back(), floats(kWidth * V)));
        }
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, in.ranges, writes);
        [enc setComputePipelineState:s.pipelines[ROWS]];
        in.bind(enc);
        Table window_table{}, state_table{};
        Addresses address(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
        for (int i = 0; i < d.rows; i++)
        {
            window_table.p[i] = address(windows[static_cast<std::size_t>(i)]);
            state_table.p[i] = address(states[static_cast<std::size_t>(i)]);
        }
        [enc setBytes:&window_table length:sizeof(window_table) atIndex:9];
        [enc setBytes:&state_table length:sizeof(state_table) atIndex:10];
        bind(enc, out, 11);
        [enc setThreadgroupMemoryLength:32 * 16 * 2 + 32 * 16 * 8 + 32 atIndex:0];   // tsg_gdn_step_shared
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.key_heads), static_cast<NSUInteger>(d.rows), 1)
            threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups * static_cast<NSUInteger>(d.value_heads / d.key_heads), 1, 1)];
    }

    void run_window(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_metal_gdn_step& d)
    {
        using namespace tsg::metal;
        const Operands in(node, d);
        const std::int64_t K = d.key_heads * kWidth, V = d.value_heads * kWidth, channels = 2 * K + V, n = d.rows;
        if (node->ne[0] != V || node->ne[1] != 2 * n || d.layers.size() != 1 || d.saved_rows < n) throw std::runtime_error("a window of other rows");
        const tsg_metal_gdn_layer& l = d.layers[0];
        const ggml_metal_buffer_id out = bytes_of(node, kWho), window = cells(l.window), state = cells(l.state), saved = cells(l.saved), history = cells(l.history);
        std::vector<Range> reads = in.ranges;
        reads.push_back(range_of(window, floats(3 * channels)));
        reads.push_back(range_of(state, floats(kWidth * V)));
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, { range_of(out, floats(2 * V * n)), range_of(saved, floats((channels + 2 * d.value_heads) * d.saved_rows)),
                                                                             range_of(history, floats((3 + n) * channels)) });
        const NSUInteger width = n <= 8 ? 8 : 16;
        [enc setComputePipelineState:s.pipelines[width == 8 ? WINDOW_8 : WINDOW_16]];
        in.bind(enc);
        std::uint32_t paths[kWindowRows];   // a chain: every row behind all of those before it
        for (int r = 0; r < kWindowRows; r++) paths[r] = (2u << r) - 1;
        bind(enc, window, 9);
        bind(enc, state, 10);
        bind(enc, out, 11);
        bind(enc, saved, 12);
        bind(enc, history, 13);
        [enc setBytes:paths length:sizeof(paths) atIndex:14];
        bind(enc, at(out, floats(V * n)), 15);
        [enc setThreadgroupMemoryLength:(width * 1024 + width * width * 4 + width * 8 + 15) / 16 * 16 atIndex:0];   // tsg_gdn_window_shared
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.value_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups, 1, 1)];
    }

    void run_fold(State& s, ggml_metal_device_t dev, const tsg_metal_gdn_step& d)
    {
        using namespace tsg::metal;
        const std::int64_t V = d.value_heads * kWidth, channels = 2 * d.key_heads * kWidth + V;
        if (d.kept < 1 || d.kept > d.rows || d.rows > d.saved_rows || d.rows > kWindowRows) throw std::runtime_error("a commit of other rows");
        struct Bound { ggml_metal_buffer_id window, state, saved, history; };
        std::vector<Bound> bound;
        std::vector<Range> reads, writes;
        for (const tsg_metal_gdn_layer& l : d.layers)
        {
            bound.push_back({ cells(l.window), cells(l.state), cells(l.saved), cells(l.history) });
            reads.push_back(range_of(bound.back().saved, floats((channels + 2 * d.value_heads) * d.saved_rows)));
            reads.push_back(range_of(bound.back().history, floats((3 + d.rows) * channels)));
            writes.push_back(range_of(bound.back().window, floats(3 * channels)));
            writes.push_back(range_of(bound.back().state, floats(kWidth * V)));
        }
        // The layers share nothing: one after another without a barrier.
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        const Args args{ static_cast<std::uint32_t>(d.rows), static_cast<std::uint32_t>(d.key_heads), static_cast<std::uint32_t>(d.value_heads), 0, 0, 0, 0,
                         static_cast<std::uint32_t>(d.saved_rows), static_cast<std::uint32_t>(d.kept), 0, 0.0f, 0.0f };
        std::uint32_t path[kWindowRows];
        for (std::uint32_t r = 0; r < kWindowRows; r++) path[r] = r;
        [enc setComputePipelineState:s.pipelines[FOLD]];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBytes:path length:sizeof(path) atIndex:3];
        for (const Bound& b : bound)
        {
            bind(enc, b.saved, 1);
            bind(enc, b.history, 2);
            bind(enc, b.state, 4);
            bind(enc, b.window, 5);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(d.value_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(kLanes * kGroups, 1, 1)];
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
    @autoreleasepool { return ready(s, dev); }
}

bool metal_gdn_step_takes(std::int64_t dk, std::int64_t dv, std::int64_t key_heads, std::int64_t value_heads, std::int64_t taps, std::int64_t rows, bool window)
{
    return dk == kWidth && dv == kWidth && taps == 4 && key_heads >= 1 && value_heads >= key_heads && value_heads % key_heads == 0
        && value_heads / key_heads <= kKeyShare && value_heads <= 1024 && rows >= 1 && rows <= (window ? kWindowRows : kSequences);
}

bool metal_gdn_step_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (dev == nullptr || desc == nullptr || desc->object == nullptr) throw std::runtime_error("not one of its nodes");
        const auto& d = *static_cast<const tsg_metal_gdn_step*>(desc->object);
        if (!metal_gdn_step_takes(kWidth, kWidth, d.key_heads, d.value_heads, 4, d.rows, desc->kind != TSG_METAL_GDN_ROWS)) throw std::runtime_error("a layer of another shape");
        @autoreleasepool
        {
            if (!ready(s, dev)) throw std::runtime_error("the kernels are not available");
            if (@available(macOS 13.0, iOS 16.0, *))
            {
                switch (desc->kind)
                {
                case TSG_METAL_GDN_ROWS: run_rows(s, dev, node, d); break;
                case TSG_METAL_GDN_WINDOW: run_window(s, dev, node, d); break;
                case TSG_METAL_GDN_FOLD: run_fold(s, dev, d); break;
                default: throw std::runtime_error("not one of its nodes");
                }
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

std::int64_t metal_gdn_step_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
