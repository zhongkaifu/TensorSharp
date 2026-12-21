// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_w4a8.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command queue, a
// tensor's MTLBuffer), as tsg_metal_w8a8.mm does; the kernels are tsm/kernels/tsg_w4a8.metal.
#include "tsg_metal_w4a8.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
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
#include <tuple>

#include "tsg_w4a8_source.inc"

namespace
{
    // The fewest tokens the route takes. ggml-metal multiplies one token by the whole model in the time the memory takes to
    // deliver it; from two on its cost climbs with the tokens where the route's stays flat to 16.
    constexpr std::int64_t kMinRows = 4;
    constexpr int kTiledRows = 32;   // from here the 32 x 32 tile in bands, below it 8 or 16 tokens over split blocks
    constexpr int kBand = 16;

    // tsg_w4a8.metal's argument block, byte for byte.
    struct Args { std::int32_t M, N, K, ld_x, ld_y, band; };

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

    // What is known of a weight, by its data address and shape: whether it is a group-256 INT4 matrix, and its rows'
    // corrections (corr, tsg_w4_rows), at `at` of a block several weights share.
    using Key = std::tuple<const void*, std::int64_t, std::int64_t>;
    struct Weight
    {
        bool grouped = false;
        int block = -1;
        std::size_t at = 0;
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        std::map<Key, Weight> weights;
        std::vector<Mem> corrections;
        Mem scratch;   // the tokens' codes [T, K], scales [T] and group sums [T, K / 256]
        // The open command buffer (consecutive products), and the activations its scratch holds.
        id<MTLCommandBuffer> open = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        const void* held_x = nullptr;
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
        if (s.open == nil) return;
        [s.encoder endEncoding];
        watch(s, s.open);
        [s.open commit];
        s.last = s.open;
        s.open = nil;
        s.encoder = nil;
        s.held_x = nullptr;
    }

    Key key_of(const ggml_tensor* w) { return { w->data, w->ne[0], w->ne[1] }; }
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
        return library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev));
    }
}

bool metal_w4a8_shape(const ggml_tensor* node)
{
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32) return false;
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (w == nullptr || x == nullptr || w->type != GGML_TYPE_Q4_K || w->op != GGML_OP_NONE || x->type != GGML_TYPE_F32) return false;
    if (w->ne[0] % 256 != 0 || w->ne[1] % 64 != 0 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
    if (x->ne[1] < kMinRows || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0) return false;
    if (node->nb[0] != sizeof(float) || node->nb[1] % sizeof(float) != 0) return false;
    // The kernels index in int32.
    return x->ne[1] * w->ne[0] < (std::int64_t(1) << 31) && x->ne[1] * w->ne[1] < (std::int64_t(1) << 31)
        && w->ne[0] / 256 * 288 < (std::int64_t(1) << 31);
}

std::unordered_set<const ggml_tensor*> metal_w4a8_take(ggml_backend* backend, const std::vector<ggml_tensor*>& nodes)
{
    std::unordered_set<const ggml_tensor*> taken;
    if (nodes.empty() || !metal_w4a8_available(backend)) return taken;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        @autoreleasepool
        {
            // The weights not read yet, each once.
            std::vector<const ggml_tensor*> fresh;
            std::size_t need = 0;
            for (const ggml_tensor* node : nodes)
            {
                const ggml_tensor* w = node->src[0];
                if (w->buffer == nullptr || w->data == nullptr
                    || ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) != ggml_backend_get_device(backend)) continue;
                auto [it, added] = s.weights.try_emplace(key_of(w));
                if (!added) continue;
                it->second.block = static_cast<int>(s.corrections.size());
                it->second.at = need;
                need += aligned(static_cast<std::size_t>(w->ne[1]) * sizeof(float));
                fresh.push_back(w);
            }
            if (!fresh.empty())
            {
                Mem corr;
                grow(backend, corr, need, "INT4 weights' row corrections");
                s.corrections.push_back(corr);
                id<MTLBuffer> mixed = [s.device newBufferWithLength:fresh.size() * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
                std::fill_n(static_cast<std::uint32_t*>(mixed.contents), fresh.size(), 0u);
                id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(metal_device(backend));
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:pipeline(s, "tsg_w4_rows")];
                for (std::size_t i = 0; i < fresh.size(); i++)
                {
                    const ggml_tensor* w = fresh[i];
                    const Args a{ 0, static_cast<std::int32_t>(w->ne[1]), static_cast<std::int32_t>(w->ne[0]), 0, 0, 0 };
                    bind(enc, tensor_id(w), 0);
                    bind(enc, region(corr, s.weights[key_of(w)].at, static_cast<std::size_t>(w->ne[1]) * sizeof(float)), 1);
                    [enc setBuffer:mixed offset:i * sizeof(std::uint32_t) atIndex:2];
                    [enc setBytes:&a length:sizeof(a) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(w->ne[1]), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError)
                    throw std::runtime_error(std::string("w4a8: reading the weights failed: ")
                                             + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
                for (std::size_t i = 0; i < fresh.size(); i++)
                    s.weights[key_of(fresh[i])].grouped = static_cast<const std::uint32_t*>(mixed.contents)[i] == 0;
            }
        }
    }
    catch (const std::exception& e)
    {
        // Nothing half-read is kept: the products run as ggml's, and the next graph tries again.
        for (auto it = s.weights.begin(); it != s.weights.end();) it = it->second.grouped ? std::next(it) : s.weights.erase(it);
        std::fprintf(stderr, "[int4 products] %s; the graph keeps ggml's products.\n", e.what());
        return taken;
    }
    for (const ggml_tensor* node : nodes)
    {
        auto it = s.weights.find(key_of(node->src[0]));
        if (it != s.weights.end() && it->second.grouped) taken.insert(node);
    }
    return taken;
}

bool metal_w4a8_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("w4a8: not a Metal backend");
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        const std::int64_t K = w->ne[0], N = w->ne[1], M = x->ne[1], G = K / 256;
        const std::int64_t ld_x = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
        auto known = s.weights.find(key_of(w));
        if (known == s.weights.end() || !known->second.grouped) throw std::runtime_error("w4a8: a weight that was not taken");
        @autoreleasepool
        {
            if (!library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev)))
                throw std::runtime_error("w4a8: the kernels are not available");
            // A tile's rows at least: a short window's last rows are read (and dropped).
            const std::int64_t held = std::max<std::int64_t>(M, 16);
            const std::size_t scales_at = aligned(static_cast<std::size_t>(held * K));
            const std::size_t sums_at = scales_at + aligned(static_cast<std::size_t>(held) * sizeof(float));
            const std::size_t need = sums_at + static_cast<std::size_t>(held * G) * sizeof(float);
            if (s.scratch.bytes < need)
            {
                submit(s);
                if (s.last != nil) [s.last waitUntilCompleted];   // the old scratch is still read
                grow(backend, s.scratch, need, "token codes");
            }
            if (s.open == nil)
            {
                s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
                s.encoder = [s.open computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                s.held_x = nullptr;
            }
            id<MTLComputeCommandEncoder> enc = s.encoder;
            const ggml_metal_buffer_id codes = region(s.scratch, 0, scales_at), scales = region(s.scratch, scales_at, sums_at - scales_at);
            const ggml_metal_buffer_id sums = region(s.scratch, sums_at, need - sums_at);
            Args a{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                    static_cast<std::int32_t>(ld_x), static_cast<std::int32_t>(node->nb[1] / sizeof(float)), kBand };
            // Products of the same tokens (a layer's query, key, value and gate) round them once.
            if (s.held_x != x->data || s.held_rows != M || s.held_K != K || s.held_ld != ld_x)
            {
                // The products before may still read the codes, or have written these activations.
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:pipeline(s, "tsg_a8_groups")];
                bind(enc, tensor_id(x), 0);
                bind(enc, codes, 1);
                bind(enc, scales, 2);
                bind(enc, sums, 3);
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                s.held_x = x->data;
                s.held_rows = M;
                s.held_K = K;
                s.held_ld = ld_x;
            }
            const bool tiled = M >= kTiledRows;
            const int tm = tiled ? 32 : M <= 8 ? 8 : 16, split = tiled ? 1 : K > 8192 ? 8 : 4;
            const char* name = tiled ? "tsg_w4a8_32" : tm == 8 ? (split == 8 ? "tsg_w4a8_8_s8" : "tsg_w4a8_8_s4")
                                                               : (split == 8 ? "tsg_w4a8_16_s8" : "tsg_w4a8_16_s4");
            const std::int64_t bm = tiled ? 64 : tm, bn = tiled ? 64 : 32;
            [enc setComputePipelineState:pipeline(s, name)];
            bind(enc, codes, 0);
            bind(enc, tensor_id(w), 1);
            bind(enc, tensor_id(node), 2);
            bind(enc, scales, 3);
            bind(enc, sums, 4);
            bind(enc, region(s.corrections[static_cast<std::size_t>(known->second.block)], known->second.at,
                             static_cast<std::size_t>(N) * sizeof(float)), 5);
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc setThreadgroupMemoryLength:split > 1 ? static_cast<NSUInteger>(split * tm * 32) * sizeof(float) : 16 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N / bn) * ((M + bm - 1) / bm)), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(tiled ? 128 : 32 * split), 1, 1)];
            if (node->data == s.held_x) s.held_x = nullptr;   // the result took the memory of the tokens it held
            if (!s.said_running)
            {
                s.said_running = true;
                std::fprintf(stderr, "[int4 products] ggml_metal: INT4 weights in groups of 256 (Q4_K blocks of one scale and one offset) "
                                     "multiply each token's activations as int8 on the tensor API.\n");
            }
            if (wait)
            {
                submit(s);
                [s.last waitUntilCompleted];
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

void metal_w4a8_forget()
{
    (void) metal_w4a8_finish();
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.weights.clear();
    for (Mem& m : s.corrections) m.free();
    s.corrections.clear();
    s.scratch.free();
}

void metal_w4a8_release_scratch()
{
    (void) metal_w4a8_finish();
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.scratch.free();
}
} // namespace tsg
