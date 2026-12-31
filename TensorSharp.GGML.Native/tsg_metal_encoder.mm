// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_encoder.h.
#include "tsg_metal_encoder.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include "ggml-metal/ggml-metal-fusion.h"
#include "ggml-metal/ggml-metal-ops.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>

namespace tsg::metal
{
namespace
{
    // The phases that a kernel may still join: about two layers of a decode step. The first of them is encoded once one more
    // is needed, so the device starts while the graph is recorded.
    constexpr std::size_t kPhasesAhead = 16;
    // The kernels of one encoder: then the stream may submit its command buffer.
    constexpr int kKernelsAnEncoder = 48;

    enum class Does : std::uint8_t { Pipeline, Buffer, Bytes, ThreadgroupMemory, Resource, Address, Barrier, Threadgroups, Threads, Indirect };
    bool dispatches(Does d) { return d == Does::Threadgroups || d == Does::Threads || d == Does::Indirect; }

    struct Call
    {
        Does does;
        std::uint8_t index;
        void* object;       // the pipeline or the buffer; whoever encodes keeps it until the graph has run
        std::size_t at;     // the offset in the buffer (of an Address, which is no call: what the kernel reaches), or in the recorder's bytes
        std::size_t size;   // the bytes set, the threadgroup memory, or how a resource is used
        MTLSize grid, group;
    };

    bool overlaps(const std::vector<Range>& ranges, const Range& r)
    {
        return std::any_of(ranges.begin(), ranges.end(), [&](const Range& o) { return o.buffer == r.buffer && o.begin < r.end && r.begin < o.end; });
    }

    std::atomic<int> g_kind{0};    // metal_nodes_kind
    std::atomic<long> g_node{0};   // how often it was called

    // TS_METAL_PHASES=0 (measurements): a kernel goes no further ahead than the last phase, as nodes follow each other.
    bool reorders()
    {
        static const bool on = [] { const char* v = std::getenv("TS_METAL_PHASES"); return v == nullptr || v[0] != '0'; }();
        return on;
    }
}
} // namespace tsg::metal

// Stands in for the encoder: takes the calls TensorSharp's kernels make of one, and makes them again on the real one.
@interface TsgKernelRecorder : NSObject
{
@public
    std::vector<tsg::metal::Call> calls;
    std::vector<std::uint8_t> bytes;
}
- (void)replayFrom:(std::uint32_t)first to:(std::uint32_t)last on:(id<MTLComputeCommandEncoder>)encoder;
@end

@implementation TsgKernelRecorder
using tsg::metal::Call;
using tsg::metal::Does;

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state
{
    calls.push_back({ Does::Pipeline, 0, (__bridge void*) state, 0, 0, {}, {} });
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
    calls.push_back({ Does::Buffer, static_cast<std::uint8_t>(index), (__bridge void*) buffer, offset, 0, {}, {} });
}
- (void)setBytes:(const void*)data length:(NSUInteger)length atIndex:(NSUInteger)index
{
    const std::size_t at = (bytes.size() + 15) / 16 * 16;
    bytes.resize(at + length);
    std::memcpy(bytes.data() + at, data, length);
    calls.push_back({ Does::Bytes, static_cast<std::uint8_t>(index), nullptr, at, length, {}, {} });
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
    calls.push_back({ Does::ThreadgroupMemory, static_cast<std::uint8_t>(index), nullptr, 0, length, {}, {} });
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
    calls.push_back({ Does::Resource, 0, (__bridge void*) resource, 0, usage, {}, {} });
}
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group
{
    calls.push_back({ Does::Threadgroups, 0, nullptr, 0, 0, grid, group });
}
- (void)dispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group
{
    calls.push_back({ Does::Threads, 0, nullptr, 0, 0, grid, group });
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset threadsPerThreadgroup:(MTLSize)group
{
    calls.push_back({ Does::Indirect, 0, (__bridge void*) buffer, offset, 0, {}, group });
}
// What ggml-metal's op encoder asks of an encoder besides: barriers, before a node or between the kernels of one (NodeEncoder::ggml), and its end.
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
{
    (void) scope;
    calls.push_back({ Does::Barrier, 0, nullptr, 0, 0, {}, {} });
}
- (void)endEncoding {}

- (void)replayFrom:(std::uint32_t)first to:(std::uint32_t)last on:(id<MTLComputeCommandEncoder>)encoder
{
    for (std::uint32_t i = first; i < last; i++)
    {
        const Call& c = calls[i];
        switch (c.does)
        {
        case Does::Pipeline: [encoder setComputePipelineState:(__bridge id<MTLComputePipelineState>) c.object]; break;
        case Does::Buffer: [encoder setBuffer:(__bridge id<MTLBuffer>) c.object offset:c.at atIndex:c.index]; break;
        case Does::Bytes: [encoder setBytes:bytes.data() + c.at length:c.size atIndex:c.index]; break;
        case Does::ThreadgroupMemory: [encoder setThreadgroupMemoryLength:c.size atIndex:c.index]; break;
        case Does::Resource: [encoder useResource:(__bridge id<MTLResource>) c.object usage:static_cast<MTLResourceUsage>(c.size)]; break;
        case Does::Address:
        case Does::Barrier: break;
        case Does::Threadgroups: [encoder dispatchThreadgroups:c.grid threadsPerThreadgroup:c.group]; break;
        case Does::Threads: [encoder dispatchThreads:c.grid threadsPerThreadgroup:c.group]; break;
        case Does::Indirect:
            [encoder dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) c.object indirectBufferOffset:c.at threadsPerThreadgroup:c.group];
            break;
        }
    }
}
@end

// Stands in for the command buffer that ggml-metal's op encoder opens its encoder in, which is all that it asks of one.
@interface TsgRecorderBuffer : NSObject
{
@public
    TsgKernelRecorder* recorder;
}
@end

@implementation TsgRecorderBuffer
- (id)computeCommandEncoderWithDispatchType:(MTLDispatchType)type
{
    (void) type;
    return recorder;
}
- (id)computeCommandEncoder { return recorder; }
@end

namespace tsg::metal
{
id<MTLComputeCommandEncoder> NodeEncoder::next(ggml_metal_device_t dev, const Range* reads, std::size_t nreads, const Range* writes, std::size_t nwrites)
{
    std::lock_guard<std::mutex> lock(mu_);
    close_kernel();
    if (recorder_ == nil) recorder_ = [TsgKernelRecorder new];
    dev_ = dev;
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < nreads; i++) bytes += reads[i].end - reads[i].begin;
    open_kernel(g_node.load(std::memory_order_relaxed), g_kind.load(std::memory_order_relaxed), static_cast<std::uint32_t>(recorder_->calls.size()), reads, nreads, writes, nwrites, bytes);
    return (id<MTLComputeCommandEncoder>) recorder_;
}

void NodeEncoder::open_kernel(long node, int kind, std::uint32_t first, const Range* reads, std::size_t nreads, const Range* writes, std::size_t nwrites, std::size_t bytes)
{
    if (phases_.size() >= kPhasesAhead)
        @autoreleasepool { encode_phase(); }
    // Behind the last phase that writes what this kernel touches, or reads what it writes.
    std::size_t at = phases_.size();
    const std::size_t from = !reorders() && !phases_.empty() ? phases_.size() - 1 : node == last_node_ ? static_cast<std::size_t>(std::max(0L, last_phase_ - gone_)) : 0;
    for (; at > from; at--)
    {
        const Phase& before = phases_[at - 1];
        if (before.fence || std::any_of(writes, writes + nwrites, [&](const Range& r) { return overlaps(before.writes, r) || overlaps(before.reads, r); })
            || std::any_of(reads, reads + nreads, [&](const Range& r) { return overlaps(before.writes, r); }))
            break;
    }
    if (at == phases_.size()) phases_.emplace_back();
    last_node_ = node;
    last_phase_ = gone_ + static_cast<long>(at);
    Phase& phase = phases_[at];
    for (Kernel& k : phase.kernels) if (k.node == node) bytes = k.reads = std::max(bytes, k.reads);
    phase.kernels.push_back({ first, first, bytes, static_cast<int>(names_.size()) - 1, kind, node });
    phase.reads.insert(phase.reads.end(), reads, reads + nreads);
    phase.writes.insert(phase.writes.end(), writes, writes + nwrites);
    open_phase_ = static_cast<int>(at);
    declared_.assign(reads, reads + nreads);
    declared_.insert(declared_.end(), writes, writes + nwrites);
}

bool NodeEncoder::ggml(ggml_metal_device_t dev, ggml_cgraph* graph, int from, int to)
{
    std::lock_guard<std::mutex> lock(mu_);
    close_kernel();
    if (recorder_ == nil) recorder_ = [TsgKernelRecorder new];
    dev_ = dev;
    std::vector<ggml_tensor*> work;   // the nodes that ggml_metal_op_init counts
    for (int i = from; i < to; i++)
    {
        ggml_tensor* t = ggml_graph_node(graph, i);
        if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) work.push_back(t);
    }
    const auto bytes_at = [](const ggml_tensor* t, std::size_t bytes) {
        const ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        return range_of(ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), t), bytes);
    };
    @autoreleasepool
    {
        TsgRecorderBuffer* buffer = [TsgRecorderBuffer new];
        buffer->recorder = recorder_;
        struct Free { void operator()(ggml_metal_op_t held) const { ggml_metal_op_free(held); } };
        const std::unique_ptr<std::remove_pointer_t<ggml_metal_op_t>, Free> ops(ggml_metal_op_init(dev, (__bridge ggml_metal_cmd_buf_t) buffer, graph, ggml_metal_device_get_fusion_info(dev),
                                                                                                   from, to, /*use_concurrency =*/ true, /*use_capture =*/ false, /*debug_graph =*/ 0));
        std::vector<Call>& calls = recorder_->calls;
        std::vector<Range> reads, writes;
        const int n = ggml_metal_op_n_nodes(ops.get());
        bool ok = n == static_cast<int>(work.size());
        for (int i = 0; ok && i < n;)
        {
            const auto first = static_cast<std::uint32_t>(calls.size());
            const int taken = ggml_metal_op_encode(ops.get(), i);
            if (taken <= 0)
            {
                ok = false;
                break;
            }
            // What the nodes that it fused, or the one, read and write: a result among them that a later one takes is no operand.
            const auto group = work.begin() + i, behind = group + taken;
            reads.clear();
            writes.clear();
            std::size_t bytes = 0;
            for (auto t = group; t != behind; ++t)
            {
                for (const ggml_tensor* s : (*t)->src)
                {
                    if (s == nullptr || std::find(group, behind, s) != behind) continue;
                    reads.push_back(bytes_at(s, ggml_nbytes(s)));
                    bytes += (*t)->op == GGML_OP_GET_ROWS && s == (*t)->src[0] ? ggml_nbytes(*t) : ggml_nbytes(s);
                }
                // Behind a result's bytes ggml-metal keeps what its kernels need besides.
                writes.push_back(bytes_at(*t, (*t)->view_src != nullptr ? ggml_nbytes(*t) : ggml_backend_buft_get_alloc_size((*t)->buffer->buft, *t)));
            }
            if (tsg::metal_stream_stats() == 3)
            {
                std::string what = "ggml";
                for (auto t = group; t != behind; ++t) what += std::string(" ") + ggml_op_desc(*t);
                if (const ggml_tensor* w = (*group)->src[0]; w != nullptr) what += std::string(" ") + ggml_type_name(w->type) + " " + std::to_string(w->ne[0]) + "x" + std::to_string((*group)->ne[0]);
                names_.push_back(std::move(what));
            }
            // Its kernels, which its barriers part: each has what was set for the ones before it, and they keep their order.
            const long node = g_node.fetch_add(1, std::memory_order_relaxed) + 1;
            const auto last = static_cast<std::uint32_t>(calls.size());
            for (std::uint32_t begin = first, at = first; at <= last; at++)
            {
                if (at < last && calls[at].does != Does::Barrier) continue;
                if (!std::any_of(calls.begin() + begin, calls.begin() + at, [](const Call& c) { return dispatches(c.does); })) continue;   // (a barrier before the node: its bytes tell)
                auto start = begin;
                if (begin != first)
                {
                    start = static_cast<std::uint32_t>(calls.size());
                    for (std::uint32_t c = first; c < at; c++)
                        if (c >= begin || !dispatches(calls[c].does)) calls.push_back(Call(calls[c]));
                }
                open_kernel(node, -1, start, reads.data(), reads.size(), writes.data(), writes.size(), bytes);
                close_kernel(begin != first ? static_cast<std::uint32_t>(calls.size()) : at);
                begin = at + 1;
            }
            i += taken;
            nodes_ += taken;   // (an encoder may end with them, and the stream count what it submits)
        }
        nodes_ += to - from - n;   // the views among them
        return ok;
    }
}

// Under mu_: the kernel being recorded has made its calls.
void NodeEncoder::close_kernel()
{
    if (open_phase_ >= 0) close_kernel(static_cast<std::uint32_t>(recorder_->calls.size()));
}

void NodeEncoder::close_kernel(std::uint32_t last)
{
    Phase& phase = phases_[static_cast<std::size_t>(std::exchange(open_phase_, -1))];
    Kernel& k = phase.kernels.back();
    k.last = last;
    const auto calls = recorder_->calls.begin();
    // (A kernel of ggml's touches what its nodes say, by which ggml-metal places its own barriers, but may bind a buffer from its start and keep the
    // operands' places among its arguments: the addends of a fused sum. There the buffer alone tells.)
    const bool ggmls = k.kind < 0;
    const bool declared = std::all_of(calls + k.first, calls + k.last, [&](const Call& c) {
        if ((c.does != Does::Buffer && c.does != Does::Indirect && c.does != Does::Address) || c.object == nullptr) return true;
        return std::any_of(declared_.begin(), declared_.end(),
                           [&](const Range& r) { return r.buffer == c.object && (ggmls || r.base == c.at || (r.begin <= c.at && c.at < std::max(r.end, r.begin + 1))); });
    });
    if (declared) return;
    // Nobody can tell what it waits for, or who for it: a phase of its own, which no later kernel passes.
    if (counts_.undeclared++ == 0) std::fprintf(stderr, "[metal nodes] a kernel of node kind %d bound memory it had not named: it runs by itself\n", k.kind);
    const Kernel alone = k;
    phase.kernels.pop_back();
    if (phases_.back().kernels.empty()) phases_.pop_back();
    phases_.emplace_back();
    phases_.back().kernels.push_back(alone);
    phases_.back().fence = true;
}

// Under mu_: the first recorded phase goes in the encoder, behind a barrier unless it is the encoder's first.
void NodeEncoder::encode_phase()
{
    Phase phase = std::move(phases_.front());
    phases_.pop_front();
    gone_++;
    if (encoder_ == nil)
    {
        id<MTLCommandBuffer> shared = (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
        if (shared == nil && open_ == nil) open_ = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev_) commandBuffer];
        encoder_ = [(shared != nil ? shared : open_) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encoded_ = 0;
    }
    else
        [encoder_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
    // The device hands out a kernel's threadgroups once it has handed out all of the kernel's before it: the small ones fill
    // the cores that the large one leaves idle at its end. A node's own kernels keep its order, which knows more than bytes
    // tell: the scan of a delta-product mixer takes its rows one after another and is late unless it starts first (4 % of a
    // prompt of Mistral 5).
    std::stable_sort(phase.kernels.begin(), phase.kernels.end(), [](const Kernel& a, const Kernel& b) { return a.reads > b.reads; });
    for (const Kernel& k : phase.kernels) [recorder_ replayFrom:k.first to:k.last on:encoder_];
    encoded_ += static_cast<int>(phase.kernels.size());
    counts_.kernels += static_cast<long>(phase.kernels.size());
    counts_.phases++;
    const bool alone = tsg::metal_stream_stats() == 3 && open_ == nil;
    if (alone)
    {
        std::string label;
        for (const Kernel& k : phase.kernels) label += (label.empty() ? "" : " | ") + (k.name >= 0 ? names_[static_cast<std::size_t>(k.name)] : std::string("?"));
        tsg::metal_stream_label(label.c_str());
    }
    // A stream submits what it holds from time to time, between two encoders.
    if (!alone && (open_ != nil || encoded_ < kKernelsAnEncoder || phases_.empty())) return;
    [encoder_ endEncoding];
    encoder_ = nil;
    tsg::metal_stream_encoded(std::exchange(nodes_, 0));
}

void address_taken(id<MTLComputeCommandEncoder> enc, void* buffer, std::size_t offset)
{
    if ([(id) enc isKindOfClass:[TsgKernelRecorder class]]) ((TsgKernelRecorder*) enc)->calls.push_back({ Does::Address, 0, buffer, offset, 0, {}, {} });
}

void NodeEncoder::name(std::string what)
{
    std::lock_guard<std::mutex> lock(mu_);
    names_.push_back(std::move(what));
}

void NodeEncoder::encoded()
{
    std::lock_guard<std::mutex> lock(mu_);
    nodes_++;
}

void NodeEncoder::end_locked()
{
    close_kernel();
    while (!phases_.empty()) encode_phase();
    if (recorder_ != nil)
    {
        recorder_->calls.clear();
        recorder_->bytes.clear();
    }
    names_.clear();
    if (encoder_ == nil) return;
    [encoder_ endEncoding];
    encoder_ = nil;
    const int nodes = std::exchange(nodes_, 0);
    if (open_ == nil)
    {
        tsg::metal_stream_encoded(nodes);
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

NodeEncoder::Counts NodeEncoder::counts()
{
    std::lock_guard<std::mutex> lock(mu_);
    return counts_;
}

NodeEncoder& node_encoder()
{
    static NodeEncoder e;
    return e;
}
} // namespace tsg::metal

void tsg::metal_nodes_flush() { metal::node_encoder().end(); }
// (The diagnostic's level 2 times each stretch of ggml's nodes in a command buffer of its own.)
bool tsg::metal_nodes_join() { return metal::reorders() && metal_stream_stats() != 2; }
bool tsg::metal_nodes_ggml(ggml_backend* backend, ggml_cgraph* graph, int from, int to)
{
    try
    {
        if (metal::node_encoder().ggml(metal::device_of(backend), graph, from, to)) return true;
        set_last_error("metal nodes: ggml-metal could not encode a node");
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string("metal nodes: ") + e.what());
    }
    return false;
}
void tsg::metal_nodes_name(std::string what) { metal::node_encoder().name(std::move(what)); }
void tsg::metal_nodes_kind(int kind)
{
    metal::g_kind.store(kind, std::memory_order_relaxed);
    metal::g_node.fetch_add(1, std::memory_order_relaxed);
}
bool tsg::metal_nodes_finish() { return metal::node_encoder().finish(); }
long tsg::metal_nodes_count(int which)
{
    const metal::NodeEncoder::Counts c = metal::node_encoder().counts();
    return which == 0 ? c.kernels : which == 1 ? c.phases : c.undeclared;
}
