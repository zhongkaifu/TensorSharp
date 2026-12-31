// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_w4a8.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command queue, a
// tensor's MTLBuffer), as tsg_metal_w8a8.mm does; the kernels are tsm/kernels/tsg_w4a8.metal.
#include "tsg_metal_w4a8.h"
#include "tsg_metal_common.h"
#include "tsg_metal_stream.h"
#include "tsg_int4_groups.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml_ops_internal.h"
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

#include "tsg_w4a8_source.inc"

namespace
{
    constexpr int kBand = 16;        // tsg_w4a8_wide's row tiles that run together
    constexpr int kSplitRows = 64;   // to here a 32-token tile over the groups' shares, beyond it whole tiles
    constexpr int kTiles = 4;        // of 32 tokens, a threadgroup of tsg_w4a8_tiles

    // tsg_w4a8.metal's argument block, byte for byte.
    struct Args { std::int32_t M, N, K, ld_x, ld_y, band, ld_up; };

    // Device memory of the route's own as a ggml-metal buffer, which ggml's residency set keeps wired (tsg_metal_w8a8.mm's Mem).
    struct Mem
    {
        ggml_backend_buffer_t buffer = nullptr;
        std::size_t bytes = 0;
        void free()
        {
            if (buffer != nullptr) ggml_backend_buffer_free(buffer);
            buffer = nullptr;
            bytes = 0;
        }
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        int tiles_state = 0;     // tsg_w4a8_tiles, the same: asked as a graph is built (metal_w4a8_available)
        int test_room = 0;       // the state of tsg::metal::test_room() that tiles_state holds for
        std::atomic<long> tiled{0};
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        Mem scratch;   // the tokens' codes [T, K] and heads [T, K / 256] (tsg_a8_groups)
        // The open encoder of consecutive products, in the graph's stream (tsg_metal_stream.h) or a command buffer of its own
        // (open), the products it holds, and the activations the scratch holds.
        id<MTLCommandBuffer> open = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        int encoded = 0;
        const void* held_x = nullptr;
        const void* held_up = nullptr;   // the SwiGLU's other operand, when the scratch holds one
        std::int64_t held_rows = 0, held_K = 0, held_ld = 0;
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
        bool said_running = false;
    };
    State& state() { static State s; return s; }

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // The tensor-API library on this device: an M5-class GPU (ggml's rule for its own tensor kernels), or any Metal 4 device
    // with TS_METAL_TENSOR_ENABLE=1, and the source compiles. Under s.mu.
    bool library_ready(State& s, id<MTLDevice> device)
    {
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        s.tiles_state = 0;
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
        s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgW4a8Source] options:options error:&error];
        if (s.library == nil)
        {
            std::fprintf(stderr, "[int4 products] the int8 x int4 kernels do not compile here (%s): INT4 weights in groups of 256 "
                                 "run as ggml's Q4_K.\n", error ? error.localizedDescription.UTF8String : "?");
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
        if (f == nil) throw std::runtime_error(std::string("w4a8: no kernel ") + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("w4a8: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    // Whether tsg_w4a8_tiles finds the operands' elements where it looks for them: where a cooperative matrix keeps them is the device's
    // choice. tsg_w4a8_wide asks for each one's place and runs everywhere. Compiles kernels and waits for the device: not while a graph
    // is encoded. Under s.mu.
    void ask_for_tiles(State& s, ggml_metal_device_t dev)
    {
        if (const int room = tsg::metal::test_room().changes.load(std::memory_order_acquire); room != s.test_room)
        {
            s.test_room = room;   // (another GPU, to a test)
            s.tiles_state = 0;
        }
        if (s.tiles_state != 0) return;
        s.tiles_state = -1;
        try
        {
            const bool room = tsg::metal::room_of("tsg_w4a8_tiles", pipeline(s, "tsg_w4a8_tiles")) >= 32 * kTiles
                && pipeline(s, "tsg_a8_tiles").maxTotalThreadsPerThreadgroup >= 256 && pipeline(s, "tsg_a8_gated_tiles").maxTotalThreadsPerThreadgroup >= 256;
            if (room && tsg::metal::probe_passes(dev, pipeline(s, "tsg_w4a8_layout"))) s.tiles_state = 1;
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[int4 products] %s: prompts keep the kernel before.\n", e.what());
        }
    }

    void grow(ggml_backend_t backend, Mem& m, std::size_t need, const char* what)
    {
        if (m.buffer != nullptr && m.bytes >= need) return;
        m.free();
        m.buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), need);
        if (m.buffer == nullptr)
            throw std::runtime_error(std::string("w4a8: the ") + what + " (" + std::to_string(need) + " bytes) could not be allocated");
        ggml_backend_buffer_set_usage(m.buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        m.bytes = need;
    }

    // The MTLBuffer and offset of `bytes` at `data` in a ggml-metal buffer.
    ggml_metal_buffer_id region(ggml_backend_buffer_t buffer, void* data, std::size_t bytes)
    {
        if (buffer == nullptr) throw std::runtime_error("w4a8: an unbound tensor");
        ggml_tensor view{};
        view.type = GGML_TYPE_I8;
        view.ne[0] = static_cast<std::int64_t>(bytes);
        view.ne[1] = view.ne[2] = view.ne[3] = 1;
        view.nb[0] = 1;
        view.nb[1] = view.nb[2] = view.nb[3] = bytes;
        view.buffer = buffer;
        view.data = data;
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), &view);
        if (bid.metal == nullptr) throw std::runtime_error("w4a8: a tensor outside every Metal buffer");
        return bid;
    }
    ggml_metal_buffer_id region(const Mem& m, std::size_t at, std::size_t bytes)
    {
        return region(m.buffer, static_cast<char*>(ggml_backend_buffer_get_base(m.buffer)) + at, bytes);
    }
    ggml_metal_buffer_id tensor_id(const ggml_tensor* t)
    {
        return region(t->view_src != nullptr ? t->view_src->buffer : t->buffer, t->data, ggml_nbytes(t));
    }

    void bind(id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& r, int index)
    {
        [enc setBuffer:(__bridge id<MTLBuffer>) r.metal offset:r.offs atIndex:index];
    }

    std::size_t aligned(std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); }

    void watch(State& s, id<MTLCommandBuffer> cb)
    {
        State* sp = &s;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError)
            {
                std::fprintf(stderr, "[int4 products] a command buffer failed: %s\n",
                             done.error ? done.error.localizedDescription.UTF8String : "?");
                sp->failed.store(true, std::memory_order_release);
            }
        }];
    }

    // Under s.mu.
    void submit(State& s)
    {
        if (s.encoder == nil) return;
        [s.encoder endEncoding];
        s.encoder = nil;
        s.held_x = nullptr;
        if (s.open == nil)
        {
            tsg::metal_stream_encoded(s.encoded);
            return;
        }
        watch(s, s.open);
        [s.open commit];
        s.last = s.open;
        s.open = nil;
    }

    const tsg::Int4Groups* weight_of(const ggml_tensor* node)
    {
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        return d != nullptr && d->magic == TSG_DSV4_FUSED_MAGIC && d->kind == TSG_GRAPH_INT4_PRODUCT
            ? static_cast<const tsg::Int4Groups*>(d->object) : nullptr;
    }
}

namespace tsg
{
bool metal_w4a8_available(ggml_backend* backend)
{
    // TS_GROUPED_INT4=0 keeps ggml's products (measurements, and the tests' reference).
    static const bool off = [] { const char* v = std::getenv("TS_GROUPED_INT4"); return v != nullptr && v[0] == '0'; }();
    ggml_metal_device_t dev = metal_device(backend);
    if (off || dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        if (!library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev))) return false;
        ask_for_tiles(s, dev);
        return true;
    }
}

bool metal_w4a8_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("w4a8: not a Metal backend");
        const Int4Groups* w = weight_of(node);
        const ggml_tensor* x = node->src[0];
        if (w == nullptr || x == nullptr) throw std::runtime_error("w4a8: not an INT4 product");
        const std::int64_t K = w->K, N = w->N, M = x->ne[1], G = K / 256;
        if (x->type != GGML_TYPE_F32 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float)
            || node->type != GGML_TYPE_F32 || node->ne[0] != N || node->ne[1] != M || !ggml_is_contiguous(node))
            throw std::runtime_error("w4a8: an INT4 product of another shape");
        const std::int64_t ld_x = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
        const ggml_tensor* up = node->src[1];   // the tokens are silu(x) * up (int4_product)
        if (up != nullptr && (up->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, up) || up->nb[0] != sizeof(float)))
            throw std::runtime_error("w4a8: a gated product's operands differ");
        @autoreleasepool
        {
            if (!library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev)))
                throw std::runtime_error("w4a8: the kernels are not available");
            const bool tiles = M > kSplitRows && s.tiles_state > 0, wide = !tiles && M > kSplitRows && N % 64 == 0;
            // A tile's rows at least, and a prompt's to the last tile's end: what lies behind the last token is read (and dropped).
            const std::int64_t held = tiles ? (M + 31) / 32 * 32 : std::max<std::int64_t>(M, 32);
            const std::size_t heads_at = aligned(static_cast<std::size_t>(held * K));
            const std::size_t need = heads_at + static_cast<std::size_t>(held * G) * 2 * sizeof(float);
            if (s.scratch.bytes < need)
            {
                // The old scratch is still read.
                submit(s);
                if (tsg::metal_stream_active()) tsg::metal_stream_submit(/*wait =*/ true);
                if (s.last != nil) [s.last waitUntilCompleted];
                grow(backend, s.scratch, need, "token codes");
            }
            if (s.encoder == nil)
            {
                id<MTLCommandBuffer> shared = (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
                if (shared == nil) s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
                s.encoder = [(shared != nil ? shared : s.open) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                s.encoded = 0;
                s.held_x = nullptr;
            }
            s.encoded++;
            id<MTLComputeCommandEncoder> enc = s.encoder;
            const ggml_metal_buffer_id codes = region(s.scratch, 0, heads_at), heads = region(s.scratch, heads_at, need - heads_at);
            Args a{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                    static_cast<std::int32_t>(ld_x), static_cast<std::int32_t>(node->nb[1] / sizeof(float)), kBand,
                    static_cast<std::int32_t>(up != nullptr ? up->nb[1] / sizeof(float) : 0) };
            // Products of the same tokens (a layer's query, key, value and gate) round them once.
            const void* up_data = up != nullptr ? up->data : nullptr;
            if (s.held_x != x->data || s.held_up != up_data || s.held_rows != M || s.held_K != K || s.held_ld != ld_x)
            {
                // The products before may still read the codes, or have written these activations.
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:pipeline(s, tiles ? (up != nullptr ? "tsg_a8_gated_tiles" : "tsg_a8_tiles")
                                                               : (up != nullptr ? "tsg_a8_gated_groups" : "tsg_a8_groups"))];
                bind(enc, tensor_id(x), 0);
                bind(enc, codes, 1);
                bind(enc, heads, 2);
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                bind(enc, tensor_id(up != nullptr ? up : x), 4);
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tiles ? held : M), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                s.held_x = x->data;
                s.held_up = up_data;
                s.held_rows = M;
                s.held_K = K;
                s.held_ld = ld_x;
            }
            const std::int64_t tm = M == 1 ? 1 : wide ? 64 : M <= 16 ? 16 : 32, tn = wide ? 64 : 32;
            [enc setComputePipelineState:pipeline(s, M == 1 ? "tsg_w4a8_one" : tiles ? "tsg_w4a8_tiles" : wide ? "tsg_w4a8_wide" : tm == 16 ? "tsg_w4a8_16" : "tsg_w4a8_32")];
            bind(enc, codes, 0);
            bind(enc, region(w->buffer, ggml_backend_buffer_get_base(w->buffer), w->bytes), 1);
            bind(enc, tensor_id(node), 2);
            bind(enc, heads, 3);
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            if (tiles)
            {
                s.tiled++;
                [enc setThreadgroupMemoryLength:kTiles * 32 * 2 * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((M + 32 * kTiles - 1) / (32 * kTiles)), static_cast<NSUInteger>(N / 32), 1)
                    threadsPerThreadgroup:MTLSizeMake(32 * kTiles, 1, 1)];
            }
            else
            {
                [enc setThreadgroupMemoryLength:wide ? 16 : static_cast<NSUInteger>(4 * tm * 32) * sizeof(float) atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N / tn) * ((M + tm - 1) / tm)), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (node->data == s.held_x || node->data == s.held_up) s.held_x = nullptr;   // the result took the memory of the tokens it held
            if (!s.said_running)
            {
                s.said_running = true;
                std::fprintf(stderr, "[int4 products] ggml_metal: INT4 weights in groups of 256 (Q4_K blocks of one scale and one offset), packed on the "
                                     "device, multiply each token's activations as int8 on the tensor API.\n");
            }
            if (wait)
            {
                submit(s);
                if (tsg::metal_stream_active()) tsg::metal_stream_submit(/*wait =*/ true);
                else [s.last waitUntilCompleted];
            }
        }
        return !(wait && s.failed.load(std::memory_order_acquire));
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[int4 products] %s\n", e.what());
        return false;
    }
}

void metal_w4a8_flush()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { submit(s); }
}

bool metal_w4a8_finish()
{
    State& s = state();
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool { submit(s); }
        last = s.last;
        s.last = nil;
    }
    if (last != nil) [last waitUntilCompleted];
    return !s.failed.exchange(false, std::memory_order_acq_rel);
}

void metal_w4a8_release_scratch()
{
    (void) metal_w4a8_finish();
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.scratch.free();
}

long metal_w4a8_tiled() { return state().tiled.load(std::memory_order_relaxed); }
} // namespace tsg
