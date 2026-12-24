// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_prompt_experts.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command
// queue, a tensor's MTLBuffer), as tsg_metal_gqa_attn.mm does.
#include "tsg_metal_prompt_experts.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "tsg_prompt_experts_source.inc"

namespace
{
    constexpr std::int64_t kTileRows = 32;   // the entries of a tile (tsg_prompt_experts.metal: TSG_PE_ROWS)
    constexpr std::int64_t kBlock = 1024;    // the entries a threadgroup of the plan counts (TSG_PE_BLOCK)

    // tsg_prompt_experts.metal's argument block, byte for byte.
    struct Args
    {
        std::int64_t gate_expert, down_expert;
        std::int32_t H, F, T, routes, experts, gate_row, down_row, ids_ld, activation;
        float limit;
        std::int32_t again = 0, pad = 0;
    };
    static_assert(sizeof(Args) == 64, "TsgPeArgs");

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        int state = 0;                                  // 0 untried, 1 ready, -1 not here
        std::map<int, id<MTLLibrary>> libraries;        // by weight format (0: the kernels that read no weights)
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        std::map<std::pair<int, bool>, bool> usable;    // by weight format and (true) down weights
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
        std::atomic<long long> nodes{0};
    };
    State& state() { static State s; return s; }
    std::atomic<int> g_enabled{1};

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // The kernels of one weight format, compiled on first use. Under s.mu.
    id<MTLLibrary> library(State& s, int format)
    {
        auto it = s.libraries.find(format);
        if (it != s.libraries.end()) return it->second;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
        options.preprocessorMacros = @{ @"TSG_PE_FMT" : @(format) };
        NSError* error = nil;
        id<MTLLibrary> l = [s.device newLibraryWithSource:[NSString stringWithUTF8String:kTsgPromptExpertsSource] options:options error:&error];
        if (l == nil)
            throw std::runtime_error("prompt experts: the kernels of weight format " + std::to_string(format) + ": "
                                     + (error ? error.localizedDescription.UTF8String : "?"));
        return s.libraries[format] = l;
    }

    // `threads`: what a threadgroup of it is dispatched with. Under s.mu.
    id<MTLComputePipelineState> pipeline(State& s, int format, const char* name, NSUInteger threads)
    {
        const std::string key = std::to_string(format) + name;
        auto it = s.pipelines.find(key);
        if (it != s.pipelines.end()) return it->second;
        id<MTLFunction> f = [library(s, format) newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (f == nil) throw std::runtime_error(std::string("prompt experts: no kernel ") + name);
        NSError* error = nil;
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("prompt experts: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        if (p.maxTotalThreadsPerThreadgroup < threads || p.threadExecutionWidth != 32)
            throw std::runtime_error(std::string("prompt experts: ") + name + " runs in " + std::to_string(p.maxTotalThreadsPerThreadgroup)
                                     + " threads a threadgroup, " + std::to_string(p.threadExecutionWidth) + " a simdgroup here");
        return s.pipelines[key] = p;
    }

    // The node's kernels, in the order they run.
    struct Kernels { id<MTLComputePipelineState> halves, count, tiles, sort, gated, down, sum; };
    id<MTLComputePipelineState> gated_kernel(State& s, int format) { return pipeline(s, format, "tsg_pe_gated", 64); }
    id<MTLComputePipelineState> down_kernel(State& s, int format) { return pipeline(s, format, "tsg_pe_down", 64); }
    Kernels kernels(State& s, int gate_format, int down_format)
    {
        return { pipeline(s, 0, "tsg_pe_half_rows", 256), pipeline(s, 0, "tsg_pe_count", kBlock), pipeline(s, 0, "tsg_pe_tiles", kBlock),
                 pipeline(s, 0, "tsg_pe_sort", kBlock), gated_kernel(s, gate_format), down_kernel(s, down_format), pipeline(s, 0, "tsg_pe_sum", 256) };
    }

    // An M5-class GPU (ggml's rule for its own tensor kernels), or any Metal 4 device with TS_METAL_TENSOR_ENABLE=1, that compiles the
    // kernels. Under s.mu.
    bool ready(State& s, id<MTLDevice> device)
    {
        if (s.state != 0 && s.device == device) return s.state > 0;
        s.device = device;
        s.pipelines.clear();
        s.usable.clear();
        s.libraries.clear();
        s.state = -1;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"]
            || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        if (![device supportsFamily:(MTLGPUFamily)5002] || (!recent && !(force != nullptr && force[0] == '1'))) return false;
        try
        {
            (void) kernels(s, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[prompt experts] %s: routed experts run on ggml-metal's kernels.\n", e.what());
            return false;
        }
        s.state = 1;
        return true;
    }

    // Bytes of a tensor in its MTLBuffer.
    struct Place
    {
        id<MTLBuffer> buffer;
        NSUInteger offset;
        Place at(std::size_t bytes) const { return { buffer, offset + bytes }; }
    };
    Place place(const ggml_tensor* t)
    {
        ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        if (buffer == nullptr) throw std::runtime_error("prompt experts: an unbound tensor");
        const ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), t);
        if (bid.metal == nullptr) throw std::runtime_error("prompt experts: a tensor outside every Metal buffer");
        if (bid.offs % 4 != 0) throw std::runtime_error("prompt experts: an operand off a 4-byte boundary");
        return { (__bridge id<MTLBuffer>) bid.metal, bid.offs };
    }

    // The node's memory: its results, then what its passes leave for one another, by byte offset.
    struct Layout
    {
        std::int64_t blocks;
        std::size_t bytes = 0;
        std::size_t out, halves, scale, counts, tiles, grids, order, peak, inner, products;
        Layout(std::int64_t H, std::int64_t F, std::int64_t T, std::int64_t routes, std::int64_t experts)
        {
            const std::int64_t entries = T * routes;
            blocks = (entries + kBlock - 1) / kBlock;
            const auto take = [&](std::int64_t n) {
                const std::size_t here = bytes;
                bytes += (static_cast<std::size_t>(n) + 255) & ~std::size_t(255);
                return here;
            };
            out = take(H * T * 4);
            halves = take(H * T * 2);
            scale = take(T * 4);
            counts = take(blocks * experts * 4);
            tiles = take((entries / kTileRows + experts + 1) * 12);
            grids = take(3 * 12);
            order = take(entries * 4);
            peak = take(entries * 4);
            inner = take(entries * F * 2);
            products = take(entries * H * 4);
        }
    };

    // The arguments at 0 and the operands from 1 on, in their order.
    void set(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> kernel, const Args& a, std::initializer_list<Place> operands)
    {
        [enc setComputePipelineState:kernel];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        NSUInteger index = 1;
        for (const Place& p : operands) [enc setBuffer:p.buffer offset:p.offset atIndex:index++];
    }
    void groups(id<MTLComputeCommandEncoder> enc, std::int64_t count, NSUInteger threads)
    {
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    void tiled(id<MTLComputeCommandEncoder> enc, const Place& grid)
    {
        [enc setThreadgroupMemoryLength:4096 atIndex:0];   // two simdgroups' scales, then the gate's sums (tsg_pe_gated)
        [enc dispatchThreadgroupsWithIndirectBuffer:grid.buffer indirectBufferOffset:grid.offset threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

namespace tsg
{
bool metal_prompt_experts_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal_device(backend);
    if (dev == nullptr || g_enabled.load(std::memory_order_relaxed) == 0) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev));
    }
}

void metal_prompt_experts_enable(int on) { g_enabled.store(on != 0 ? 1 : 0, std::memory_order_relaxed); }

bool metal_prompt_experts_reads(const ggml_tensor* stack, bool down)
{
    switch (stack->type)
    {
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: break;
    default: return false;
    }
    if (stack->ne[0] % ggml_blck_size(stack->type) != 0 || stack->nb[0] != ggml_type_size(stack->type)
        || stack->nb[1] != ggml_row_size(stack->type, stack->ne[0]) || stack->view_offs % 4 != 0)   // where a buffer may be bound
        return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.state <= 0) return false;
    // A graph that finds a kernel missing keeps ggml's products, where a node it had built would fail.
    auto [known, first] = s.usable.try_emplace({ static_cast<int>(stack->type), down }, false);
    if (!first) return known->second;
    @autoreleasepool
    {
        try
        {
            (void) (down ? down_kernel(s, stack->type) : gated_kernel(s, stack->type));
            known->second = true;
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[prompt experts] %s: experts of this format run on ggml-metal's kernels.\n", e.what());
        }
    }
    return known->second;
}

std::int64_t metal_prompt_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes, std::int64_t experts)
{
    const std::int64_t row = width * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(Layout(width, inner, rows, routes, experts).bytes) + row - 1) / row - rows;
}

bool metal_prompt_experts_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("prompt experts: not a Metal backend");
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        if (d == nullptr || d->magic != TSG_DSV4_FUSED_MAGIC || d->kind != TSG_GRAPH_PROMPT_EXPERTS)
            throw std::runtime_error("prompt experts: a node of another kind");
        const ggml_tensor *x = node->src[0], *ids = node->src[1], *weights = node->src[2], *gate = node->src[3], *up = node->src[4], *down = node->src[5];
        const std::int64_t H = gate->ne[0], F = gate->ne[1], experts = gate->ne[2], T = ids->ne[1], routes = ids->ne[0];
        const Layout l(H, F, T, routes, experts);
        if (x->ne[0] != H || ggml_nrows(x) != T || down->ne[0] != F || down->ne[1] != H || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("prompt experts: a node of another shape");
        const Args a{ static_cast<std::int64_t>(gate->nb[2]), static_cast<std::int64_t>(down->nb[2]), static_cast<std::int32_t>(H),
                      static_cast<std::int32_t>(F), static_cast<std::int32_t>(T), static_cast<std::int32_t>(routes), static_cast<std::int32_t>(experts),
                      static_cast<std::int32_t>(gate->nb[1]), static_cast<std::int32_t>(down->nb[1]),
                      static_cast<std::int32_t>(ids->nb[1] / sizeof(std::int32_t)), d->i0, d->f0 };

        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            if (!ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev)))
                throw std::runtime_error("prompt experts: the kernels are not available");
            // Whatever may throw comes before the encoder.
            const Kernels k = kernels(s, gate->type, down->type);
            const Place own = place(node), rows = place(x), picks = place(ids), shares = place(weights), wg = place(gate), wu = place(up), wd = place(down);
            const Place halves = own.at(l.halves), scale = own.at(l.scale), counts = own.at(l.counts), tiles = own.at(l.tiles), grids = own.at(l.grids),
                        order = own.at(l.order), peak = own.at(l.peak), inner = own.at(l.inner), products = own.at(l.products);

            id<MTLCommandBuffer> shared = wait ? nil : (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
            id<MTLCommandBuffer> cb = shared != nil ? shared : [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];   // serial: each pass reads what the one before wrote
            set(enc, k.halves, a, { rows, halves, scale });
            groups(enc, T, 256);
            set(enc, k.count, a, { picks, counts });
            groups(enc, l.blocks, kBlock);
            set(enc, k.tiles, a, { counts, tiles, grids });
            groups(enc, 1, kBlock);
            set(enc, k.sort, a, { picks, counts, order, peak });
            groups(enc, l.blocks, kBlock);
            const auto gated = [&](std::int32_t again, std::size_t grid) {
                Args b = a;
                b.again = again;
                set(enc, k.gated, b, { halves, scale, wg, wu, tiles, order, inner, peak, grids });
                tiled(enc, grids.at(grid));
            };
            gated(0, 0);
            gated(1, 24);   // of no tiles, unless values left a half's range
            set(enc, k.down, a, { inner, wd, tiles, order, peak, products });
            tiled(enc, grids.at(12));
            set(enc, k.sum, a, { products, shares, own });
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H / 4), static_cast<NSUInteger>(T), 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, static_cast<NSUInteger>(H / 4)), 1, 1)];
            [enc endEncoding];
            s.nodes.fetch_add(1, std::memory_order_relaxed);
            if (shared != nil)
            {
                tsg::metal_stream_encoded(1);
                return true;
            }
            State* sp = &s;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusError)
                {
                    std::fprintf(stderr, "[prompt experts] a command buffer failed: %s\n",
                                 done.error ? done.error.localizedDescription.UTF8String : "?");
                    sp->failed.store(true, std::memory_order_release);
                }
            }];
            [cb commit];
            s.last = cb;
            if (wait) [cb waitUntilCompleted];
            return !wait || cb.status != MTLCommandBufferStatusError;
        }
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[prompt experts] %s\n", e.what());
        return false;
    }
}

bool metal_prompt_experts_finish()
{
    State& s = state();
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        last = s.last;
        s.last = nil;
    }
    if (last != nil) [last waitUntilCompleted];
    return !s.failed.exchange(false, std::memory_order_acq_rel);
}

long long metal_prompt_experts_count() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
