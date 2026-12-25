// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The encoder that consecutive nodes of TensorSharp's own share on ggml_metal (Objective-C++ only), whichever file their
// kernels are in: concurrent, with a barrier only where a dispatch reads what one before it wrote, or writes what one before
// it reads or wrote. It lives in the graph's stream when one is open (tsg_metal_stream.h), else in a command buffer of its own.
#pragma once

#include "tsg_metal_common.h"
#include <atomic>
#include <initializer_list>
#include <mutex>
#include <vector>

namespace tsg::metal
{
// The bytes of a buffer that a dispatch reads or writes.
struct Range { void* buffer; std::size_t begin, end; };
inline Range range_of(const ggml_metal_buffer_id& id, std::size_t bytes) { return { id.metal, id.offs, id.offs + bytes }; }

class NodeEncoder
{
public:
    // The encoder for a dispatch that reads and writes these ranges, behind the ones it depends on. The caller encodes that one
    // dispatch (or several that need no order among themselves) before it asks again.
    id<MTLComputeCommandEncoder> next(ggml_metal_device_t dev, std::initializer_list<Range> reads, std::initializer_list<Range> writes)
    {
        return next(dev, reads.begin(), reads.size(), writes.begin(), writes.size());
    }
    id<MTLComputeCommandEncoder> next(ggml_metal_device_t dev, const std::vector<Range>& reads, const std::vector<Range>& writes)
    {
        return next(dev, reads.data(), reads.size(), writes.data(), writes.size());
    }
    // The node whose dispatches were encoded is complete.
    void encoded();
    // Ends the encoder, before anyone else encodes in the graph's command buffer; submits a command buffer of its own.
    void end();
    // Ends it, and waits for everything encoded so far (measurements).
    void wait();
    // Ends it, and waits for its last own command buffer; false when one of them failed on the device since the last call.
    bool finish();
    bool failed() const { return failed_.load(std::memory_order_acquire); }

private:
    id<MTLComputeCommandEncoder> next(ggml_metal_device_t dev, const Range* reads, std::size_t nreads, const Range* writes, std::size_t nwrites);
    void end_locked();
    std::mutex mu_;
    id<MTLCommandBuffer> open_ = nil, last_ = nil;
    id<MTLComputeCommandEncoder> encoder_ = nil;
    int nodes_ = 0;
    std::vector<Range> reads_, writes_;   // since the last barrier
    std::atomic<bool> failed_{false};
};

NodeEncoder& node_encoder();
} // namespace tsg::metal
