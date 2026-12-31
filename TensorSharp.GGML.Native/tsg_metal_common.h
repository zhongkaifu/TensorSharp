// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// What TensorSharp's Metal kernels need of ggml-metal at the build revision, for the files that encode them (Objective-C++
// only): its device behind a backend, the MTLBuffer and offset of a tensor's bytes, and the descriptor of one of
// TensorSharp's own graph nodes. ggml-metal's helpers are used unchanged.
#pragma once

#include "ggml_ops_dsv4_fused.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tsg::metal
{
// ggml-metal's device behind a backend; null for any other backend.
inline ggml_metal_device_t device_of(ggml_backend_t backend)
{
    if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
    return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
}

// The descriptor of one of TensorSharp's own nodes (owned_node in ggml_ops_graph_builder.cpp); null for any other node.
inline const tsg_dsv4_fused_desc* own_desc(const ggml_tensor* node)
{
    if (node == nullptr || node->op != GGML_OP_CUSTOM) return nullptr;
    const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
    const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
    return d != nullptr && d->magic == TSG_DSV4_FUSED_MAGIC ? d : nullptr;
}

// The MTLBuffer and offset of a tensor's bytes (a view's from its own first byte on). Throws, naming the caller, for a tensor
// without memory in a Metal buffer.
inline ggml_metal_buffer_id bytes_of(const ggml_tensor* t, const char* who)
{
    ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
    if (buffer == nullptr) throw std::runtime_error(std::string(who) + ": an unbound tensor");
    ggml_tensor view{};
    view.type = GGML_TYPE_I8;
    view.ne[0] = static_cast<std::int64_t>(ggml_nbytes(t));
    view.ne[1] = view.ne[2] = view.ne[3] = 1;
    view.nb[0] = 1;
    view.nb[1] = view.nb[2] = view.nb[3] = ggml_nbytes(t);
    view.buffer = buffer;
    view.data = t->data;
    const ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), &view);
    if (bid.metal == nullptr) throw std::runtime_error(std::string(who) + ": a tensor outside every Metal buffer");
    return bid;
}

inline void bind(id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& r, int index)
{
    [enc setBuffer:(__bridge id<MTLBuffer>) r.metal offset:r.offs atIndex:static_cast<NSUInteger>(index)];
}

// The threads that a threadgroup of a kernel may have here, which the GPU, its compiler and the registers that the kernel takes decide.
// Tests lower it for the kernels whose names begin with some letters, as another GPU would (TSGgml_MetalTestThreads).
struct TestRoom
{
    std::atomic<int> threads{0}, changes{0};   // threads: 0 for the kernels' own
    std::string kernels;                       // written while threads is 0
};
inline TestRoom& test_room() { static TestRoom r; return r; }
inline NSUInteger room_of(const std::string& kernel, id<MTLComputePipelineState> p)
{
    const TestRoom& test = test_room();
    const int most = test.threads.load(std::memory_order_acquire);
    const NSUInteger own = p.maxTotalThreadsPerThreadgroup;
    return most > 0 && kernel.compare(0, test.kernels.size(), test.kernels) == 0 ? std::min(static_cast<NSUInteger>(most), own) : own;
}

// The compile options ggml-metal gives its own libraries (ggml-metal-device.m): the default math mode (fast), language 4.0
// where the device has the tensor API. A kernel that follows one of ggml-metal's statement for statement needs the same.
inline MTLCompileOptions* ggml_options(ggml_metal_device_t dev)
{
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (ggml_metal_device_get_props(dev)->has_tensor) options.languageVersion = (MTLLanguageVersion) (4 << 16);
    return options;
}

// The pipelines of one embedded source file, compiled at their first use on a device. Under the caller's lock.
class Pipelines
{
public:
    // Every kernel has room for `threads` threads a threadgroup and simdgroups of `lanes`; `otherwise` says what happens on a device
    // where one does not.
    Pipelines(const char* who, const char* source, std::vector<const char*> names, NSUInteger threads, NSUInteger lanes, const char* otherwise)
        : who_(who), source_(source), otherwise_(otherwise), names_(std::move(names)), threads_(threads), lanes_(lanes) {}

    // Whether the kernels run on this device; said once on stderr when they do not compile there.
    bool ready(ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (answer_ != 0 && device_ == device) return answer_ > 0;
        device_ = device;
        answer_ = -1;
        pipelines_.clear();
        if (@available(macOS 13.0, iOS 16.0, *)) {}
        else return false;   // no device addresses
        // Matrix products of a simdgroup, and its lanes' shuffles: what ggml-metal needs of a device for its own matrix kernels.
        if (![device supportsFamily:MTLGPUFamilyApple7]) return false;
        try
        {
            NSError* error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source_] options:ggml_options(dev) error:&error];
            if (library == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
            for (const char* name : names_)
            {
                id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
                id<MTLComputePipelineState> p = f != nil ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
                if (p == nil) throw std::runtime_error(std::string(name) + ": " + (error ? error.localizedDescription.UTF8String : "no such kernel"));
                if (p.maxTotalThreadsPerThreadgroup < threads_ || p.threadExecutionWidth != lanes_)
                    throw std::runtime_error(std::string(name) + " has no room for its simdgroups here");
                pipelines_.push_back(p);
            }
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: %s.\n", who_, e.what(), otherwise_);
            return false;
        }
        answer_ = 1;
        return true;
    }

    id<MTLComputePipelineState> operator[](int kernel) const { return pipelines_[static_cast<std::size_t>(kernel)]; }
    NSUInteger room(int kernel) const { return room_of(names_[static_cast<std::size_t>(kernel)], (*this)[kernel]); }   // of its threadgroups, in threads

private:
    const char *who_, *source_, *otherwise_;
    std::vector<const char*> names_;
    NSUInteger threads_, lanes_;
    id<MTLDevice> device_ = nil;
    std::vector<id<MTLComputePipelineState>> pipelines_;
    int answer_ = 0;   // 0 untried, 1 the kernels run here, -1 they do not
};

// Whether a kernel that looks where this device keeps a cooperative matrix's elements finds them where the kernels beside it expect
// them: it counts what lies elsewhere in buffer(0), in one threadgroup of one simdgroup. Throws when it does not run.
// In a queue of its own: ggml's runs command buffers in their order, and behind a graph that is being encoded there (its buffer has
// its place, tsg_metal_stream.h) this one would be waited for without end.
inline bool probe_passes(ggml_metal_device_t dev, id<MTLComputePipelineState> probe, NSUInteger threads = 32)
{
    id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
    id<MTLBuffer> wrong = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
    if (wrong == nil) throw std::runtime_error("no memory");
    *static_cast<std::uint32_t*>(wrong.contents) = 0;
    id<MTLCommandBuffer> commands = [[device newCommandQueue] commandBuffer];
    if (commands == nil) throw std::runtime_error("no queue for the layout probe");
    id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
    [enc setComputePipelineState:probe];
    [enc setBuffer:wrong offset:0 atIndex:0];
    [enc setBuffer:wrong offset:128 atIndex:1];   // (tensors that are only asked for their layout)
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("the layout probe did not run");
    return *static_cast<const std::uint32_t*>(wrong.contents) == 0;
}

// Buffers a kernel reaches through device addresses in its argument tables: each is made resident for the encoder once.
// (tsg_metal_encoder.mm) A kernel reads or writes memory at that offset through an address: known to the nodes' encoder where `enc` is its.
void address_taken(id<MTLComputeCommandEncoder> enc, void* buffer, std::size_t offset);

class Addresses
{
public:
    Addresses(id<MTLComputeCommandEncoder> enc, MTLResourceUsage usage) : enc_(enc), usage_(usage) {}
    API_AVAILABLE(macos(13.0), ios(16.0))
    std::uint64_t operator()(const ggml_metal_buffer_id& r)
    {
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>) r.metal;
        bool seen = false;
        for (int i = 0; i < count_ && !seen; i++) seen = used_[i] == buffer;
        if (!seen)
        {
            if (count_ < kKept) used_[count_++] = buffer;
            [enc_ useResource:buffer usage:usage_];
        }
        address_taken(enc_, r.metal, r.offs);
        return buffer.gpuAddress + r.offs;
    }

private:
    static constexpr int kKept = 128;
    id<MTLComputeCommandEncoder> enc_;
    MTLResourceUsage usage_;
    id<MTLBuffer> used_[kKept];
    int count_ = 0;
};
} // namespace tsg::metal
