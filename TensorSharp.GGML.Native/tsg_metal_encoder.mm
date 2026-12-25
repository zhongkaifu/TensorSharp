// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_encoder.h.
#include "tsg_metal_encoder.h"
#include "tsg_metal_stream.h"
#include <algorithm>
#include <cstdio>

namespace tsg::metal
{
namespace
{
    bool overlaps(const std::vector<Range>& ranges, const Range& r)
    {
        return std::any_of(ranges.begin(), ranges.end(), [&](const Range& o) { return o.buffer == r.buffer && o.begin < r.end && r.begin < o.end; });
    }
}

id<MTLComputeCommandEncoder> NodeEncoder::next(ggml_metal_device_t dev, std::initializer_list<Range> reads, std::initializer_list<Range> writes)
{
    std::lock_guard<std::mutex> lock(mu_);
    if (encoder_ == nil)
    {
        id<MTLCommandBuffer> shared = (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
        if (shared == nil) open_ = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
        encoder_ = [(shared != nil ? shared : open_) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        nodes_ = 0;
        reads_.clear();
        writes_.clear();
    }
    else if (std::any_of(writes.begin(), writes.end(), [&](const Range& r) { return overlaps(writes_, r) || overlaps(reads_, r); })
             || std::any_of(reads.begin(), reads.end(), [&](const Range& r) { return overlaps(writes_, r); }))
    {
        [encoder_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
        reads_.clear();
        writes_.clear();
    }
    reads_.insert(reads_.end(), reads.begin(), reads.end());
    writes_.insert(writes_.end(), writes.begin(), writes.end());
    return encoder_;
}

void NodeEncoder::encoded()
{
    std::lock_guard<std::mutex> lock(mu_);
    nodes_++;
}

void NodeEncoder::end_locked()
{
    if (encoder_ == nil) return;
    [encoder_ endEncoding];
    encoder_ = nil;
    if (open_ == nil)
    {
        tsg::metal_stream_encoded(nodes_);
        return;
    }
    [open_ addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status == MTLCommandBufferStatusError)
        {
            std::fprintf(stderr, "[metal nodes] a command buffer failed: %s\n", done.error ? done.error.localizedDescription.UTF8String : "?");
            node_encoder().failed_.store(true, std::memory_order_release);
        }
    }];
    [open_ commit];
    last_ = open_;
    open_ = nil;
}

void NodeEncoder::end()
{
    std::lock_guard<std::mutex> lock(mu_);
    @autoreleasepool { end_locked(); }
}

void NodeEncoder::wait()
{
    std::lock_guard<std::mutex> lock(mu_);
    @autoreleasepool
    {
        end_locked();
        if (tsg::metal_stream_active()) tsg::metal_stream_submit(/*wait =*/ true);
        else if (last_ != nil) [last_ waitUntilCompleted];
    }
}

bool NodeEncoder::finish()
{
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(mu_);
        @autoreleasepool { end_locked(); }
        last = last_;
        last_ = nil;
    }
    if (last != nil) [last waitUntilCompleted];
    return !failed_.exchange(false, std::memory_order_acq_rel);
}

NodeEncoder& node_encoder()
{
    static NodeEncoder e;
    return e;
}
} // namespace tsg::metal

void tsg::metal_nodes_flush() { metal::node_encoder().end(); }
bool tsg::metal_nodes_finish() { return metal::node_encoder().finish(); }
