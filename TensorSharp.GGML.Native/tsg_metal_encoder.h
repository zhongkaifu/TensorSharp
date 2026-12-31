// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The encoder that consecutive nodes of TensorSharp's own share on ggml_metal (Objective-C++ only), whichever file their
// kernels are in. It lives in the graph's stream when one is open (tsg_metal_stream.h), else in a command buffer of its own.
//
// A kernel is not encoded where its node is: it is recorded, with the bytes it reads and writes, and takes its place in the
// first phase that none of its operands forbids and that is not before its node's last one: a node's own order puts beside
// each other what fits together. The kernels of a phase run side by side in a concurrent encoder, and one barrier stands
// between two phases. A layer whose experts read what its mixer does not write (Mistral 5) runs both chains beside each other
// that way, and the device drains once for a phase instead of once for a kernel: an ordinary product of a decode step spends
// 10 us of its 40 to 100 filling and draining the cores.
//
// ggml's own nodes between them go the same way (`ggml`): ggml-metal's op encoder writes to the recorder as to an encoder, and its
// kernels run beside the others.
#pragma once

#include "tsg_metal_common.h"
#include <atomic>
#include <cstdint>
#include <deque>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>

@class TsgKernelRecorder;
struct ggml_cgraph;

namespace tsg::metal
{
// The bytes of a buffer that a dispatch reads or writes, and where it is bound when that is before the first of them.
struct Range { void* buffer; std::size_t begin, end, base = SIZE_MAX; };
inline Range range_of(const ggml_metal_buffer_id& id, std::size_t bytes) { return { id.metal, id.offs, id.offs + bytes }; }
// Those from `at` on of what is bound at `id`.
inline Range range_from(const ggml_metal_buffer_id& id, std::size_t at, std::size_t bytes) { return { id.metal, id.offs + at, id.offs + at + bytes, id.offs }; }

class NodeEncoder
{
public:
    // The encoder for a dispatch that reads and writes these ranges, behind the ones it depends on. The caller encodes that one
    // dispatch (or several that need no order among themselves) before it asks again, and sets all of its state: what an
    // earlier kernel set is not there. The ranges name every byte that another kernel of the graph may write or read: one that
    // binds a buffer outside of them runs by itself, behind every kernel before it and before every later one.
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
    // ggml's nodes [from, to) of a graph: ggml-metal's op encoder writes to the recorder, with its own kernels, arguments and fusions,
    // and each kernel takes its place by the bytes of its nodes' operands and results. False where it could not encode a node.
    bool ggml(ggml_metal_device_t dev, ggml_cgraph* graph, int from, int to);
    // Encodes what was recorded and ends the encoder, before anyone else encodes in the graph's command buffer; submits a
    // command buffer of its own.
    void end();
    // Ends it, and waits for everything encoded so far (measurements).
    void wait();
    // Ends it, and waits for its last own command buffer; false when one of them failed on the device since the last call.
    bool finish();
    // The diagnostic's level 3: what the kernels recorded from here on are called.
    void name(std::string what);
    bool failed() const { return failed_.load(std::memory_order_acquire); }

    // The kernels encoded so far, the phases they ran in, and how many bound a buffer that none of their ranges named (tests).
    struct Counts { long kernels = 0, phases = 0, undeclared = 0; };
    Counts counts();

private:
    // One recorded kernel: its calls, the node it is of, and the most bytes that a kernel of that node reads in this phase (whose nodes start
    // with the largest).
    struct Kernel { std::uint32_t first, last; std::size_t reads; int name, kind; long node; };
    // Kernels that run side by side, and what they read and write in all; a fence lets no later kernel join it or pass it.
    struct Phase { std::vector<Range> reads, writes; std::vector<Kernel> kernels; bool fence = false; };

    id<MTLComputeCommandEncoder> next(ggml_metal_device_t dev, const Range* reads, std::size_t nreads, const Range* writes, std::size_t nwrites);
    // Under mu_: a kernel of `node` whose calls begin at `first` takes its place (`bytes`: how much it reads); its calls end at `last`.
    void open_kernel(long node, int kind, std::uint32_t first, const Range* reads, std::size_t nreads, const Range* writes, std::size_t nwrites, std::size_t bytes);
    void close_kernel(std::uint32_t last);
    void close_kernel();
    void encode_phase();
    void end_locked();
    std::mutex mu_;
    ggml_metal_device_t dev_ = nullptr;
    TsgKernelRecorder* recorder_ = nil;
    std::deque<Phase> phases_;    // not encoded yet, in order
    int open_phase_ = -1;         // the one that holds the kernel being recorded
    long gone_ = 0, last_phase_ = 0, last_node_ = -1;   // the phases taken out of phases_; the last recorded kernel's, counted with those; its node
    id<MTLCommandBuffer> open_ = nil, last_ = nil;
    id<MTLComputeCommandEncoder> encoder_ = nil;
    int nodes_ = 0, encoded_ = 0;   // the nodes recorded and not reported to the stream, the kernels in encoder_
    std::vector<Range> declared_;   // the ranges of the kernel being recorded
    Counts counts_;
    std::vector<std::string> names_;   // name()
    std::atomic<bool> failed_{false};
};

NodeEncoder& node_encoder();
} // namespace tsg::metal
