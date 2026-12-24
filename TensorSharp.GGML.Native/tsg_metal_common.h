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
#include <stdexcept>
#include <string>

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

// The compile options ggml-metal gives its own libraries (ggml-metal-device.m): the default math mode (fast), language 4.0
// where the device has the tensor API. A kernel that follows one of ggml-metal's statement for statement needs the same.
inline MTLCompileOptions* ggml_options(ggml_metal_device_t dev)
{
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (ggml_metal_device_get_props(dev)->has_tensor) options.languageVersion = (MTLLanguageVersion) (4 << 16);
    return options;
}

// Buffers a kernel reaches through device addresses in its argument tables: each is made resident for the encoder once.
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
