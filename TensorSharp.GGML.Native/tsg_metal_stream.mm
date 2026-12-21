// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_stream.h. Uses ggml-metal's unchanged device and op-encoder helpers at the build revision.
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#include "ggml-metal/ggml-metal-ops.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace
{
    // The nodes a command buffer holds: the first ones few, so that the device starts early, then as many as ggml-metal's.
    constexpr int kFirstNodes = 48;
    constexpr int kNodes = 256;

    struct Stream
    {
        std::mutex mu;
        ggml_metal_device_t device = nullptr;   // the open stream's (null: closed)
        id<MTLCommandBuffer> open = nil, last = nil;
        int encoded = 0, budget = kFirstNodes;
        std::atomic<bool> failed{false};
    };
    Stream& stream() { static Stream s; return s; }

    // Under s.mu.
    id<MTLCommandBuffer> buffer(Stream& s)
    {
        if (s.open == nil)
        {
            s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(s.device) commandBufferWithUnretainedReferences];
            [s.open enqueue];
        }
        return s.open;
    }

    // Under s.mu.
    void submit(Stream& s)
    {
        if (s.open == nil) return;
        Stream* sp = &s;
        [s.open addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError)
            {
                std::fprintf(stderr, "[metal stream] a command buffer failed: %s\n",
                             done.error ? done.error.localizedDescription.UTF8String : "?");
                sp->failed.store(true, std::memory_order_release);
            }
        }];
        [s.open commit];
        s.last = s.open;
        s.open = nil;
        s.encoded = 0;
        s.budget = kNodes;
    }

    // Under s.mu.
    void count(Stream& s, int nodes)
    {
        s.encoded += nodes;
        if (s.encoded >= s.budget) submit(s);
    }
}

namespace tsg
{
bool metal_stream_begin(ggml_backend* backend)
{
    // TS_METAL_STREAM=0 submits every stretch and kernel by itself (measurements).
    static const bool off = [] { const char* v = std::getenv("TS_METAL_STREAM"); return v != nullptr && v[0] == '0'; }();
    if (off || backend == nullptr || !ggml_backend_is_metal(backend)) return false;
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device != nullptr) return false;
    s.device = static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    s.encoded = 0;
    s.budget = kFirstNodes;
    s.failed.store(false, std::memory_order_release);
    ggml_metal_device_rsets_keep_alive(s.device);   // the buffers stay wired, as for ggml-metal's own graphs
    return true;
}

bool metal_stream_active()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.device != nullptr;
}

void* metal_stream_buffer()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device == nullptr) return nullptr;
    @autoreleasepool { return (__bridge void*) buffer(s); }
}

bool metal_stream_ggml(ggml_cgraph* graph, int from, int to)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.device == nullptr)
    {
        set_last_error("metal stream: no open stream");
        return false;
    }
    bool ok = true;
    @autoreleasepool
    {
        ggml_metal_op_t ops = ggml_metal_op_init(s.device, (__bridge ggml_metal_cmd_buf_t) buffer(s), graph,
                                                 ggml_metal_device_get_fusion_info(s.device), from, to,
                                                 /*use_concurrency =*/ true, /*use_capture =*/ false, /*debug_graph =*/ 0);
        const int n = ggml_metal_op_n_nodes(ops);
        for (int i = 0; i < n;)
        {
            const int taken = ggml_metal_op_encode(ops, i);
            if (taken <= 0)
            {
                ok = false;
                break;
            }
            i += taken;
        }
        ggml_metal_op_free(ops);
        count(s, n);
    }
    if (!ok) set_last_error("metal stream: ggml-metal could not encode a node");
    return ok;
}

void metal_stream_encoded(int nodes)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { count(s, nodes); }
}

void metal_stream_submit(bool wait)
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        submit(s);
        if (wait && s.last != nil) [s.last waitUntilCompleted];
    }
}

bool metal_stream_end()
{
    Stream& s = stream();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        submit(s);
        if (s.last != nil) [s.last waitUntilCompleted];
        s.last = nil;
        s.device = nullptr;
    }
    return !s.failed.load(std::memory_order_acquire);
}
} // namespace tsg
