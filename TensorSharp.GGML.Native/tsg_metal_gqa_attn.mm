// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_gqa_attn.h.
#include "tsg_metal_gqa_attn.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "tsg_metal_compile_options.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsg_gqa_attn_source.inc"

namespace
{
    constexpr std::int64_t kHead = 128, kQueries = 64, kCells = 64;   // the kernels' head width, and a threadgroup's tile
    constexpr std::int64_t kThreadgroups = 48;                        // what fills a 20-core GPU; a cache is cut in shares to reach it
    constexpr std::int64_t kMaxShares = 16;

    // tsg_gqa_attn.metal's argument block, byte for byte.
    struct Args
    {
        std::int32_t T, H, HKV, cells, shares, has_mask;
        float scale;
        std::int32_t pad;
        std::uint64_t q1, q2, k1, k2, v1, v2, m1;
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        id<MTLBuffer> scratch = nil;              // the F16 queries, then the shares' results and tails
        std::vector<id<MTLBuffer>> retired;       // outgrown ones the stream may still read, until its graph is done
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
    };
    State& state() { static State s; return s; }

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // Under s.mu: tsg_metal_w4a8.mm's rule.
    bool library_ready(State& s, id<MTLDevice> device)
    {
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"]
            || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        if (![device supportsFamily:(MTLGPUFamily)5002] || (!recent && !(force != nullptr && force[0] == '1'))) return false;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
        if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
        else tsg_disable_legacy_metal_fast_math(options);
        NSError* error = nil;
        s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgGqaAttnSource] options:options error:&error];
        if (s.library == nil)
        {
            std::fprintf(stderr, "[gqa attention] the kernels do not compile here (%s): attention runs on ggml-metal's.\n",
                         error ? error.localizedDescription.UTF8String : "?");
            return false;
        }
        s.library_state = 1;
        return true;
    }

    id<MTLComputePipelineState> pipeline(State& s, const char* name)
    {
        auto it = s.pipelines.find(name);
        if (it != s.pipelines.end()) return it->second;
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (f == nil) throw std::runtime_error(std::string("gqa attention: no kernel ") + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("gqa attention: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    void bind(id<MTLComputeCommandEncoder> enc, const ggml_tensor* t, int index)
    {
        ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        if (buffer == nullptr) throw std::runtime_error("gqa attention: an unbound tensor");
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), t);
        if (bid.metal == nullptr) throw std::runtime_error("gqa attention: a tensor outside every Metal buffer");
        [enc setBuffer:(__bridge id<MTLBuffer>) bid.metal offset:bid.offs atIndex:index];
    }
}

namespace tsg
{
bool metal_gqa_attention_available(ggml_backend* backend)
{
    static const bool off = [] { const char* v = std::getenv("TS_METAL_GQA_ATTENTION"); return v != nullptr && v[0] == '0'; }();
    ggml_metal_device_t dev = metal_device(backend);
    if (off || dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev));
    }
}

bool metal_gqa_attention_takes(const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v, const ggml_tensor* mask)
{
    if (q == nullptr || k == nullptr || v == nullptr) return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
    if (q->ne[0] != kHead || k->ne[0] != kHead || v->ne[0] != kHead || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1) return false;
    const std::int64_t tokens = q->ne[1], heads = q->ne[2], groups = k->ne[2], cells = k->ne[1];
    if (groups != v->ne[2] || cells != v->ne[1] || cells <= 0 || cells % kCells != 0 || heads < 2 * groups || heads % groups != 0) return false;
    if (q->nb[0] != sizeof(float) || k->nb[0] != 2 || v->nb[0] != 2 || k->nb[1] < kHead * 2 || v->nb[1] < kHead * 2) return false;
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[0] != cells || mask->ne[1] < tokens || mask->ne[2] != 1
                            || mask->ne[3] != 1 || mask->nb[0] != 2)) return false;
    // The kernels index a head's rows in int32.
    return tokens * heads * kHead < (std::int64_t(1) << 31) && cells * kHead < (std::int64_t(1) << 31);
}

bool metal_gqa_attention_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("gqa attention: not a Metal backend");
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        const ggml_tensor *q = node->src[0], *k = node->src[1], *v = node->src[2], *mask = node->src[3];
        if (d == nullptr || d->magic != TSG_DSV4_FUSED_MAGIC || d->kind != TSG_GRAPH_GQA_ATTENTION
            || !metal_gqa_attention_takes(q, k, v, mask) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)
            || node->ne[0] != kHead || node->ne[1] != q->ne[2] || node->ne[2] != q->ne[1])
            throw std::runtime_error("gqa attention: a node of another shape");
        const std::int64_t tokens = q->ne[1], heads = q->ne[2], groups = k->ne[2], cells = k->ne[1];
        const std::int64_t rows = tokens * (heads / groups), tiles = (rows + kQueries - 1) / kQueries;
        // At least four turns a share: its start costs about one.
        const std::int64_t shares = std::clamp<std::int64_t>((kThreadgroups + tiles * groups - 1) / (tiles * groups), 1,
                                                             std::clamp<std::int64_t>(cells / kCells / 4, 1, kMaxShares));
        const Args a{ static_cast<std::int32_t>(tokens), static_cast<std::int32_t>(heads), static_cast<std::int32_t>(groups),
                      static_cast<std::int32_t>(cells), static_cast<std::int32_t>(shares), mask != nullptr ? 1 : 0, d->f0, 0,
                      q->nb[1], q->nb[2], k->nb[1] / 2, k->nb[2] / 2, v->nb[1] / 2, v->nb[2] / 2, mask != nullptr ? mask->nb[1] : 0 };
        const auto aligned = [](std::int64_t bytes) { return (static_cast<NSUInteger>(bytes) + 255) & ~NSUInteger(255); };
        const NSUInteger parts_at = aligned(tokens * heads * kHead * 2);
        const NSUInteger tails_at = parts_at + (shares > 1 ? aligned(shares * tokens * heads * kHead * 4) : 0);
        const NSUInteger need = tails_at + aligned(shares * tokens * heads * 8);

        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device)) throw std::runtime_error("gqa attention: the kernels are not available");
            if (s.scratch == nil || s.scratch.length < need)
            {
                if (s.scratch != nil) s.retired.push_back(s.scratch);
                s.scratch = [device newBufferWithLength:need options:MTLResourceStorageModePrivate];
                if (s.scratch == nil) throw std::runtime_error("gqa attention: no device memory for its scratch");
            }
            id<MTLCommandBuffer> shared = wait ? nil : (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
            id<MTLCommandBuffer> cb = shared != nil ? shared : [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];   // serial: each pass reads what the one before wrote
            [enc setComputePipelineState:pipeline(s, "tsg_gqa_queries_d128")];
            bind(enc, q, 0);
            [enc setBuffer:s.scratch offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tokens), static_cast<NSUInteger>(groups), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:pipeline(s, "tsg_gqa_attn_d128")];
            [enc setBuffer:s.scratch offset:0 atIndex:0];
            bind(enc, k, 1);
            bind(enc, v, 2);
            if (mask != nullptr) bind(enc, mask, 3);
            else [enc setBuffer:s.scratch offset:0 atIndex:3];
            if (shares > 1) [enc setBuffer:s.scratch offset:parts_at atIndex:4];
            else bind(enc, node, 4);
            [enc setBuffer:s.scratch offset:tails_at atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(kQueries * kCells + kQueries + 4) * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tiles), static_cast<NSUInteger>(groups), static_cast<NSUInteger>(shares))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (shares > 1)
            {
                [enc setComputePipelineState:pipeline(s, "tsg_gqa_merge_d128")];
                [enc setBuffer:s.scratch offset:parts_at atIndex:0];
                [enc setBuffer:s.scratch offset:tails_at atIndex:1];
                bind(enc, node, 2);
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), static_cast<NSUInteger>(groups), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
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
                    throw std::runtime_error(std::string("gqa attention: a command buffer failed: ")
                                             + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            }
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[gqa attention] %s\n", e.what());
        return false;
    }
}

bool metal_gqa_attention_finish()
{
    State& s = state();
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        last = s.last;
        s.last = nil;
        if (last == nil) s.retired.clear();   // the graph's stream has ended
    }
    if (last != nil)
    {
        [last waitUntilCompleted];
        std::lock_guard<std::mutex> lock(s.mu);
        s.retired.clear();
    }
    return !s.failed.exchange(false, std::memory_order_acq_rel);
}

void metal_gqa_attention_release_scratch()
{
    (void) metal_gqa_attention_finish();
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.scratch = nil;
}
} // namespace tsg
