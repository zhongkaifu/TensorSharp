// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_gdn.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command queue, a
// tensor's MTLBuffer), as tsg_metal_graph_ops.mm does; the kernels are tsm/kernels/tsg_gdn_decode.metal.
#include "tsg_metal_gdn.h"
#include "tsg_metal_common.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "tsg_gdn_decode_source.inc"

namespace
{
    // tsg_gdn_decode.metal's argument blocks, byte for byte.
    struct Table
    {
        std::uint64_t p[TSG_GDN_BATCH_MAX];
    };
    static_assert(sizeof(Table) == 8 * TSG_GDN_BATCH_MAX, "tsg_gdn_table");

    struct ConvArgs
    {
        std::uint64_t x_row;
        std::int32_t channels, n;
    };
    static_assert(sizeof(ConvArgs) == 16, "tsg_gdn_conv_args");

    struct ScanArgs
    {
        std::int64_t q_head, q_seq, k_head, k_seq, v_head, v_seq, g_head, g_seq, b_head, b_seq;
        std::int32_t k_heads, v_heads;
    };
    static_assert(sizeof(ScanArgs) == 88, "tsg_gdn_scan_args");

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::pair<std::string, int>, id<MTLComputePipelineState>> pipelines;
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
        bool said = false;
    };
    State& state() { static State s; return s; }

    // Under s.mu. ggml-metal's compile options (ggml-metal-device.m): the default math mode (fast), language 4.0 where the
    // device has the tensor API, so the kernels' arithmetic is ggml-metal's.
    bool library_ready(State& s, ggml_metal_device_t dev, id<MTLDevice> device)
    {
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        if (@available(macOS 13.0, iOS 16.0, *)) {}
        else return false;   // no device addresses
        MTLCompileOptions* options = tsg::metal::ggml_options(dev);
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgGdnDecodeSource]
                                                      options:options error:&error];
        if (library == nil)
        {
            if (!s.said)
            {
                s.said = true;
                std::fprintf(stderr, "[delta-net decode] TensorSharp's Metal kernels do not compile here (%s): each sequence's "
                                     "delta-net step runs as ggml's ops.\n", error ? error.localizedDescription.UTF8String : "?");
            }
            return false;
        }
        s.library = library;
        s.library_state = 1;
        return true;
    }

    // A kernel specialized by its function constants (taps for the convolution, S_v for the scan).
    id<MTLComputePipelineState> pipeline(State& s, const char* name, int constant)
    {
        const auto key = std::make_pair(std::string(name), constant);
        auto it = s.pipelines.find(key);
        if (it != s.pipelines.end()) return it->second;
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        const std::int32_t taps = constant;
        const std::int16_t sv = static_cast<std::int16_t>(constant);
        [values setConstantValue:&taps type:MTLDataTypeInt atIndex:0];
        [values setConstantValue:&sv type:MTLDataTypeShort atIndex:1];
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:values error:&error];
        if (f == nil)
            throw std::runtime_error(std::string("delta-net decode: no kernel ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("delta-net decode: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[key] = p;
        return p;
    }

    ggml_metal_buffer_id tensor_id(const ggml_tensor* t) { return tsg::metal::bytes_of(t, "delta-net decode"); }
    using tsg::metal::bind;
    using tsg::metal::device_of;

    // The sequences' windows or states as device addresses; each distinct buffer is made resident for the encoder (read and
    // written).
    Table leaves(id<MTLComputeCommandEncoder> enc, const tsg_metal_gdn_batch& b) API_AVAILABLE(macos(13.0), ios(16.0))
    {
        Table t{};
        tsg::metal::Addresses at(enc, MTLResourceUsageRead | MTLResourceUsageWrite);
        for (int i = 0; i < b.n; i++) t.p[i] = at(tensor_id(b.leaf[i])) + b.offset[i];
        return t;
    }

    bool f32_rows(const ggml_tensor* t) { return t != nullptr && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float); }
}

namespace tsg
{
bool metal_gdn_decode_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return library_ready(s, dev, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev));
    }
}

bool metal_gdn_decode_takes(std::int64_t taps, std::int64_t dk, std::int64_t dv)
{
    return taps >= 2 && taps <= 8 && dk == dv && dv >= 32 && dv <= 128 && dv % 32 == 0 && (dv / 32) != 3;
}

bool metal_gdn_decode_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    try
    {
        ggml_metal_device_t dev = device_of(backend);
        if (dev == nullptr) throw std::runtime_error("delta-net decode: not a Metal backend");
        const tsg_dsv4_fused_desc* d = tsg::metal::own_desc(node);
        if (d == nullptr || d->object == nullptr)
            throw std::runtime_error("delta-net decode: not a batched delta-net node");
        const auto& batch = *static_cast<const tsg_metal_gdn_batch*>(d->object);
        if (batch.n < 1 || batch.n > TSG_GDN_BATCH_MAX) throw std::runtime_error("delta-net decode: no sequences");
        if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node))
            throw std::runtime_error("delta-net decode: the result is not contiguous F32");

        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, dev, device)) throw std::runtime_error("delta-net decode: the kernels are not available");
            if (@available(macOS 13.0, iOS 16.0, *))
            {
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
                // In the graph's stream (tsg_metal_stream.h), else a command buffer of its own.
                id<MTLCommandBuffer> shared = wait ? nil : (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
                id<MTLCommandBuffer> cb = shared != nil ? shared : [queue commandBuffer];
                struct Encoding
                {
                    id<MTLComputeCommandEncoder> enc;
                    ~Encoding() { end(); }   // a failure's way out, too: Metal aborts the process over an encoder released open
                    void end()
                    {
                        if (enc != nil) [enc endEncoding];
                        enc = nil;
                    }
                } encoding{ [cb computeCommandEncoder] };
                id<MTLComputeCommandEncoder> enc = encoding.enc;
                const Table table = leaves(enc, batch);
                if (d->kind == TSG_GDN_DECODE_CONVS)
                {
                    // x [channels, n] (rows at any stride), kernel [taps, channels] -> [channels, n]
                    const ggml_tensor *x = node->src[0], *kern = node->src[1];
                    const std::int64_t channels = x->ne[0], taps = kern->ne[0];
                    if (!f32_rows(x) || x->ne[1] != batch.n || kern->type != GGML_TYPE_F32 || !ggml_is_contiguous(kern)
                        || kern->ne[1] != channels || node->ne[0] != channels || node->ne[1] != batch.n || taps < 2 || taps > 8)
                        throw std::runtime_error("delta-net decode: a convolution the kernel does not take");
                    const ConvArgs args{ static_cast<std::uint64_t>(x->nb[1] / sizeof(float)), static_cast<std::int32_t>(channels), batch.n };
                    id<MTLComputePipelineState> pso = pipeline(s, "tsg_gdn_decode_conv", static_cast<int>(taps));
                    const NSUInteger width = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
                    [enc setComputePipelineState:pso];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    bind(enc, tensor_id(x), 1);
                    bind(enc, tensor_id(kern), 2);
                    bind(enc, tensor_id(node), 3);
                    [enc setBytes:&table length:sizeof(table) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(channels) + width - 1) / width, static_cast<NSUInteger>(batch.n), 1)
                        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                }
                else if (d->kind == TSG_GDN_DECODE_SCANS)
                {
                    // q, k [dk, kHeads, 1, n], v [dv, vHeads, 1, n], g, beta [1, vHeads, 1, n] -> [dv, vHeads, n]
                    const ggml_tensor *q = node->src[0], *k = node->src[1], *v = node->src[2], *g = node->src[3], *beta = node->src[4];
                    const std::int64_t dk = q->ne[0], kHeads = q->ne[1], dv = v->ne[0], vHeads = v->ne[1];
                    for (const ggml_tensor* t : { q, k, v, g, beta })
                        if (!f32_rows(t) || t->ne[2] != 1 || t->ne[3] != batch.n)
                            throw std::runtime_error("delta-net decode: a scan operand the kernel does not take");
                    if (!metal_gdn_decode_takes(4, dk, dv) || k->ne[0] != dk || k->ne[1] != kHeads || kHeads < 1 || vHeads % kHeads != 0
                        || g->ne[0] != 1 || g->ne[1] != vHeads || beta->ne[0] != 1 || beta->ne[1] != vHeads
                        || node->ne[0] != dv || node->ne[1] != vHeads || node->ne[2] != batch.n)
                        throw std::runtime_error("delta-net decode: a scan the kernel does not take");
                    constexpr std::size_t f = sizeof(float);
                    const ScanArgs args{
                        static_cast<std::int64_t>(q->nb[1] / f), static_cast<std::int64_t>(q->nb[3] / f),
                        static_cast<std::int64_t>(k->nb[1] / f), static_cast<std::int64_t>(k->nb[3] / f),
                        static_cast<std::int64_t>(v->nb[1] / f), static_cast<std::int64_t>(v->nb[3] / f),
                        static_cast<std::int64_t>(g->nb[1] / f), static_cast<std::int64_t>(g->nb[3] / f),
                        static_cast<std::int64_t>(beta->nb[1] / f), static_cast<std::int64_t>(beta->nb[3] / f),
                        static_cast<std::int32_t>(kHeads), static_cast<std::int32_t>(vHeads) };
                    const int nsg = static_cast<int>(dv / 32);   // ggml-metal's choice (ggml_metal_library_get_pipeline_gated_delta_net)
                    const std::string name = "tsg_gdn_decode_scan_" + std::to_string(nsg);
                    [enc setComputePipelineState:pipeline(s, name.c_str(), static_cast<int>(dv))];
                    [enc setBytes:&args length:sizeof(args) atIndex:0];
                    bind(enc, tensor_id(q), 1);
                    bind(enc, tensor_id(k), 2);
                    bind(enc, tensor_id(v), 3);
                    bind(enc, tensor_id(g), 4);
                    bind(enc, tensor_id(beta), 5);
                    bind(enc, tensor_id(node), 6);
                    [enc setBytes:&table length:sizeof(table) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(dv / nsg), static_cast<NSUInteger>(vHeads), static_cast<NSUInteger>(batch.n))
                        threadsPerThreadgroup:MTLSizeMake(32, static_cast<NSUInteger>(nsg), 1)];
                }
                else
                    throw std::runtime_error("delta-net decode: a node of kind " + std::to_string(d->kind));
                encoding.end();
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
                        throw std::runtime_error(std::string("delta-net decode: a command buffer failed: ")
                                                 + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
                }
            }
            else
                throw std::runtime_error("delta-net decode: no device addresses before macOS 13");
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[delta-net decode] %s\n", e.what());
        return false;
    }
}

bool metal_gdn_decode_finish()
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
