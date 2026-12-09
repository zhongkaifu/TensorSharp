// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_dit_segments.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command
// queue, a tensor's MTLBuffer), as tsg_metal_w8a8.mm does; the kernels are tsm/kernels/tsg_dit_segments.metal.
#include "tsg_metal_dit_segments.h"
#include "ggml_ops_dit_offload.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#import <Foundation/Foundation.h>
#include "tsg_metal_compile_options.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsg_dit_segments_source.inc"

namespace
{
    // tsg_dit_segments.metal's argument block, byte for byte.
    struct SegArgs
    {
        std::int64_t hidden, a_rs, m_rs, u_rs, o_rs;
        std::int32_t nseg, i0, i1, pad;
    };
    static_assert(sizeof(SegArgs) == 56, "tsg_dit_seg_args");

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
        bool said = false;
    };
    State& state() { static State s; return s; }

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // Under s.mu. Safe math, as the int8 kernels: no reassociation, and the source turns contraction off.
    bool library_ready(State& s, id<MTLDevice> device)
    {
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        MTLCompileOptions* options = [MTLCompileOptions new];
        if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
        else tsg_disable_legacy_metal_fast_math(options);
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgDitSegSource]
                                                      options:options error:&error];
        if (library == nil)
        {
            if (!s.said)
            {
                s.said = true;
                std::fprintf(stderr, "[dit-segments] the segment kernels do not compile here (%s); the regions run their ops.\n",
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
        if (f == nil) throw std::runtime_error(std::string("dit-segments: no kernel ") + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("dit-segments: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    // The MTLBuffer and offset of a ggml-metal tensor's bytes (tsg_metal_w8a8.mm's tensor_id).
    ggml_metal_buffer_id tensor_id(const ggml_tensor* t)
    {
        ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        if (buffer == nullptr) throw std::runtime_error("dit-segments: an unbound tensor");
        ggml_tensor view{};
        view.type = GGML_TYPE_I8;
        view.ne[0] = static_cast<std::int64_t>(ggml_nbytes(t));
        view.ne[1] = view.ne[2] = view.ne[3] = 1;
        view.nb[0] = 1;
        view.nb[1] = view.nb[2] = view.nb[3] = ggml_nbytes(t);
        view.buffer = buffer;
        view.data = t->data;
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), &view);
        if (bid.metal == nullptr) throw std::runtime_error("dit-segments: a tensor outside every Metal buffer");
        return bid;
    }

    void bind(id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& r, int index)
    {
        [enc setBuffer:(__bridge id<MTLBuffer>) r.metal offset:r.offs atIndex:index];
    }

    std::int64_t rows_of(const ggml_tensor* t) { return static_cast<std::int64_t>(t->nb[1] / sizeof(float)); }
}

namespace tsg
{
bool metal_dit_segments_available(ggml_backend* backend)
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

bool metal_dit_segments_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("dit-segments: not a Metal backend");
        const H3FusedParams p = h3_fused_params(node);
        const bool modulate = p.kind == H3_FUSED_SEG_MODULATE;
        if (!modulate && p.kind != H3_FUSED_SEG_RESIDUAL) throw std::runtime_error("dit-segments: not a segment node");
        // n (modulate) or base (residual), mods, [u]: F32 rows.
        const ggml_tensor* a = node->src[0];
        const ggml_tensor* mods = node->src[1];
        const ggml_tensor* u = modulate ? nullptr : node->src[2];
        const std::int64_t hidden = node->ne[0], rows = node->ne[1];
        std::vector<std::int32_t> segs(static_cast<std::size_t>(4 * (p.nseg > 0 ? p.nseg : 1)));
        const int nseg = h3_merge_segments(static_cast<const std::int32_t*>(p.segments), p.nseg, segs.data());
        if (nseg < 1) throw std::runtime_error("dit-segments: an empty segment table");

        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device)) throw std::runtime_error("dit-segments: the kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const ggml_metal_buffer_id a_id = tensor_id(a), m_id = tensor_id(mods), o_id = tensor_id(node);
            const ggml_metal_buffer_id u_id = u != nullptr ? tensor_id(u) : a_id;
            // float4 lanes where every row and every operand starts on 16 bytes (the same values either way).
            const bool wide = hidden % 4 == 0 && rows_of(a) % 4 == 0 && rows_of(mods) % 4 == 0 && rows_of(node) % 4 == 0
                && (u == nullptr || rows_of(u) % 4 == 0) && a_id.offs % 16 == 0 && m_id.offs % 16 == 0 && o_id.offs % 16 == 0
                && u_id.offs % 16 == 0;
            const std::int64_t lanes = wide ? 4 : 1;
            SegArgs args{ hidden / lanes, rows_of(a) / lanes, rows_of(mods) / lanes, u != nullptr ? rows_of(u) / lanes : 0,
                          rows_of(node) / lanes, nseg, p.a, p.b, 0 };
            const char* name = modulate ? (wide ? "tsg_dit_seg_modulate_f32_4" : "tsg_dit_seg_modulate_f32")
                                        : (wide ? "tsg_dit_seg_residual_f32_4" : "tsg_dit_seg_residual_f32");
            id<MTLComputePipelineState> pso = pipeline(s, name);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            bind(enc, a_id, 1);
            bind(enc, m_id, 2);
            bind(enc, o_id, 3);
            [enc setBytes:segs.data() length:static_cast<NSUInteger>(nseg) * 4 * sizeof(std::int32_t) atIndex:4];
            if (!modulate) bind(enc, u_id, 5);
            const NSUInteger threads = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc endEncoding];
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
                    throw std::runtime_error(std::string("dit-segments: a command buffer failed: ")
                                             + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            }
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[dit-segments] %s\n", e.what());
        return false;
    }
}

bool metal_dit_segments_finish()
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
} // namespace tsg
