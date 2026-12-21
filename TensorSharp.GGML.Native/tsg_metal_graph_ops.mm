// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_graph_ops.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command
// queue, a tensor's MTLBuffer), as tsg_metal_dit_segments.mm does; the kernels are tsm/kernels/tsg_graph_ops.metal.
#include "tsg_metal_graph_ops.h"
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
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsg_graph_ops_source.inc"

namespace
{
    // tsg_graph_ops.metal's argument blocks, byte for byte.
    struct QuantArgs
    {
        std::uint64_t groups;
        std::int32_t mode, pad;
    };
    static_assert(sizeof(QuantArgs) == 16, "tsg_quant_args");

    struct PoolArgs
    {
        std::uint64_t rows;
        std::int64_t width, blocks;
        std::int32_t block, has_pins;
    };
    static_assert(sizeof(PoolArgs) == 32, "tsg_pool_args");

    struct TopKArgs
    {
        std::int64_t stride;
        std::int32_t columns, blocks, k, pad;
    };
    static_assert(sizeof(TopKArgs) == 24, "tsg_top_k_args");
    constexpr std::int64_t kTopKColumns = 4096;   // TSG_TOPK_COLUMNS

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        id<MTLCommandBuffer> last = nil;
        id<MTLBuffer> candidates = nil;   // the top-k's block winners: values, then columns
        std::vector<id<MTLBuffer>> retired;   // outgrown ones a stream may still read, until its graph is done
        std::atomic<bool> failed{false};
        bool said = false;
    };
    State& state() { static State s; return s; }

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // Under s.mu. Safe math: no reassociation and no contraction, the division precise in the source.
    bool library_ready(State& s, id<MTLDevice> device)
    {
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        MTLCompileOptions* options = [MTLCompileOptions new];
        if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgGraphOpsSource]
                                                      options:options error:&error];
        if (library == nil)
        {
            if (!s.said)
            {
                s.said = true;
                std::fprintf(stderr, "[graph ops] TensorSharp's Metal graph-op kernels do not compile here (%s).\n",
                             error ? error.localizedDescription.UTF8String : "?");
            }
            return false;
        }
        s.library = library;
        s.library_state = 1;
        return true;
    }

    id<MTLComputePipelineState> pipeline(State& s, const char* name)
    {
        auto it = s.pipelines.find(name);
        if (it != s.pipelines.end()) return it->second;
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (f == nil) throw std::runtime_error(std::string("graph ops: no kernel ") + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("graph ops: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    // The MTLBuffer and offset of a ggml-metal tensor's bytes (tsg_metal_dit_segments.mm's tensor_id).
    ggml_metal_buffer_id tensor_id(const ggml_tensor* t)
    {
        ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        if (buffer == nullptr) throw std::runtime_error("graph ops: an unbound tensor");
        ggml_tensor view{};
        view.type = GGML_TYPE_I8;
        view.ne[0] = static_cast<std::int64_t>(ggml_nbytes(t));
        view.ne[1] = view.ne[2] = view.ne[3] = 1;
        view.nb[0] = 1;
        view.nb[1] = view.nb[2] = view.nb[3] = ggml_nbytes(t);
        view.buffer = buffer;
        view.data = t->data;
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), &view);
        if (bid.metal == nullptr) throw std::runtime_error("graph ops: a tensor outside every Metal buffer");
        return bid;
    }

    void bind(id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& r, int index)
    {
        [enc setBuffer:(__bridge id<MTLBuffer>) r.metal offset:r.offs atIndex:index];
    }
}

namespace tsg
{
bool metal_graph_ops_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal_device(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev));
    }
}

bool metal_top_k_takes(std::int64_t columns, std::int64_t k)
{
    return columns > 1024 && columns <= kTopKColumns * 128 && k >= 1 && k <= 16;
}

bool metal_graph_ops_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("graph ops: not a Metal backend");
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        if (d == nullptr || d->magic != TSG_DSV4_FUSED_MAGIC) throw std::runtime_error("graph ops: not an owned node");
        const ggml_tensor* x = node->src[0];
        const ggml_type result = d->kind == TSG_GRAPH_TOP_K ? GGML_TYPE_I32 : GGML_TYPE_F32;
        if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || node->type != result || !ggml_is_contiguous(node))
            throw std::runtime_error("graph ops: an owned node reads contiguous F32 values and writes contiguous results");

        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device)) throw std::runtime_error("graph ops: the kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const ggml_metal_buffer_id x_id = tensor_id(x), o_id = tensor_id(node);
            // In the graph's stream (tsg_metal_stream.h), else a command buffer of its own.
            id<MTLCommandBuffer> shared = wait ? nil : (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
            id<MTLCommandBuffer> cb = shared != nil ? shared : [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            std::uint64_t threads = 0;
            id<MTLComputePipelineState> pso = nil;
            if (d->kind == TSG_GRAPH_QUANT_ROUND)
            {
                if (d->i0 < 0 || d->i0 > 2) throw std::runtime_error("graph ops: QuantRound's mode is 0, 1 or 2");
                const std::int64_t block = d->i0 == 2 ? 16 : 32;
                if (x->ne[0] % block != 0 || ggml_nelements(node) != ggml_nelements(x))
                    throw std::runtime_error("graph ops: QuantRound's rows are no whole blocks");
                const QuantArgs args{ static_cast<std::uint64_t>(ggml_nelements(x) / block), d->i0, 0 };
                pso = pipeline(s, "tsg_quant_round_f32");
                [enc setComputePipelineState:pso];
                bind(enc, x_id, 0);
                bind(enc, o_id, 1);
                [enc setBytes:&args length:sizeof(args) atIndex:2];
                threads = args.groups;
            }
            else if (d->kind == TSG_GRAPH_POOL_MAX_1D)
            {
                const ggml_tensor* pins = node->src[1];
                const std::int64_t width = x->ne[0], blocks = node->ne[0], rows = ggml_nrows(x);
                if (d->i0 < 1 || blocks != (width + d->i0 - 1) / d->i0 || ggml_nrows(node) != rows)
                    throw std::runtime_error("graph ops: PoolMax1d's result is not the rows' blocks");
                if (pins != nullptr && (pins->type != GGML_TYPE_I32 || !ggml_is_contiguous(pins) || ggml_nelements(pins) < rows))
                    throw std::runtime_error("graph ops: PoolMax1d's pins are not contiguous I32, one a row");
                const PoolArgs args{ static_cast<std::uint64_t>(rows), width, blocks, d->i0, pins != nullptr ? 1 : 0 };
                pso = pipeline(s, "tsg_pool_max1d_f32");
                [enc setComputePipelineState:pso];
                bind(enc, x_id, 0);
                bind(enc, pins != nullptr ? tensor_id(pins) : x_id, 1);
                bind(enc, o_id, 2);
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                threads = args.rows * static_cast<std::uint64_t>(blocks);
            }
            else if (d->kind == TSG_GRAPH_TOP_K)
            {
                const std::int64_t columns = x->ne[0], rows = ggml_nrows(x), blocks = (columns + kTopKColumns - 1) / kTopKColumns;
                if (!tsg::metal_top_k_takes(columns, d->i0) || node->ne[0] != d->i0 || ggml_nrows(node) != rows)
                    throw std::runtime_error("graph ops: a top-k the kernels do not take");
                const TopKArgs args{ columns, static_cast<std::int32_t>(columns), static_cast<std::int32_t>(blocks), d->i0, 0 };
                const NSUInteger held = static_cast<NSUInteger>(rows * blocks * d->i0) * sizeof(float);
                if (s.candidates == nil || s.candidates.length < 2 * held)
                {
                    if (shared != nil && s.candidates != nil) s.retired.push_back(s.candidates);   // the stream may still read it
                    s.candidates = [device newBufferWithLength:2 * held options:MTLResourceStorageModePrivate];
                }
                [enc setComputePipelineState:pipeline(s, "tsg_top_k_part")];
                bind(enc, x_id, 0);
                [enc setBuffer:s.candidates offset:0 atIndex:1];
                [enc setBuffer:s.candidates offset:held atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), static_cast<NSUInteger>(blocks), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:pipeline(s, "tsg_top_k_merge")];
                [enc setBuffer:s.candidates offset:0 atIndex:0];
                [enc setBuffer:s.candidates offset:held atIndex:1];
                bind(enc, o_id, 2);
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            else
                throw std::runtime_error("graph ops: an owned node of kind " + std::to_string(d->kind));
            if (threads > 0xffffffffull) throw std::runtime_error("graph ops: more than 2^32 threads");
            if (threads > 0)
            {
                const NSUInteger width = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
                [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(threads), 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            }
            [enc endEncoding];
            if (shared != nil)
            {
                tsg::metal_stream_encoded(1);
                return true;
            }
            State* sp = &s;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusError) sp->failed.store(true, std::memory_order_release);
            }];
            [cb commit];
            s.last = cb;
            if (wait)
            {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError)
                    throw std::runtime_error(std::string("graph ops: a command buffer failed: ")
                                             + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            }
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[graph ops] %s\n", e.what());
        return false;
    }
}

bool metal_graph_ops_finish()
{
    State& s = state();
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        last = s.last;
        s.last = nil;
        s.retired.clear();
    }
    if (last != nil) [last waitUntilCompleted];
    return !s.failed.exchange(false, std::memory_order_acq_rel);
}
} // namespace tsg
