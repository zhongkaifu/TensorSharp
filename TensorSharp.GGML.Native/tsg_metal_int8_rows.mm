// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_int8_rows.h; the kernels are tsm/kernels/tsg_int8_rows.metal.
#include "tsg_metal_int8_rows.h"
#include "tsg_metal_encoder.h"
#include "ggml_ops_internal.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "tsg_int8_rows_source.inc"

namespace
{
    using tsg::metal::Range;

    constexpr const char* kWho = "INT8 products";
    constexpr std::int64_t kBlock = 256, kGroup = 32, kTile = 32;
    constexpr NSUInteger kSimdgroups = 4, kRoundSimdgroups = 8;   // of a threadgroup

    // tsg_int8_rows.metal's arguments, byte for byte.
    struct Args
    {
        std::uint32_t K, N, rows, stride;
        float limit;
    };
    static_assert(sizeof(Args) == 20, "TsgIrArgs");

    // Where the parts of rounded rows lie.
    struct Layout
    {
        std::size_t codes = 0, sizes, terms, units, bytes;
        Layout(std::int64_t width, std::int64_t rows)
        {
            const std::size_t tiles = static_cast<std::size_t>((rows + kTile - 1) / kTile), groups = static_cast<std::size_t>(width / kGroup), blocks = (groups + 15) / 16;
            sizes = tiles * groups * 1024;
            terms = sizes + tiles * groups * 128;
            units = terms + tiles * blocks * 1024;
            bytes = units + tiles * 128;
        }
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        int state = 0;                              // 0 untried, 1 ready, -1 not here
        id<MTLComputePipelineState> round;
        std::map<std::pair<int, bool>, id<MTLComputePipelineState>> tiles;   // by weight format, the bounded square behind it; nil: it does not compile
        std::atomic<std::int64_t> products{0};
    };
    State& state() { static State s; return s; }

    id<MTLComputePipelineState> pipeline(State& s, NSDictionary* macros, const char* name, NSUInteger threads)
    {
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
        options.preprocessorMacros = macros;
        NSError* error = nil;
        id<MTLLibrary> l = [s.device newLibraryWithSource:[NSString stringWithUTF8String:kTsgInt8RowsSource] options:options error:&error];
        if (l == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
        id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:name]];
        id<MTLComputePipelineState> p = f != nil ? [s.device newComputePipelineStateWithFunction:f error:&error] : nil;
        if (p == nil) throw std::runtime_error(std::string(name) + ": " + (error ? error.localizedDescription.UTF8String : "no such kernel"));
        if (tsg::metal::room_of(name, p) < threads || p.threadExecutionWidth != 32) throw std::runtime_error(std::string(name) + " has no room for its simdgroups here");
        return p;
    }

    // An M5-class GPU (ggml's rule for its own tensor kernels), or any Metal 4 device with TS_METAL_TENSOR_ENABLE=1, that keeps a cooperative matrix's elements
    // where the kernels look for them. Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.state != 0 && s.device == device) return s.state > 0;
        s.device = device;
        s.tiles.clear();
        s.state = -1;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"] || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        if (![device supportsFamily:(MTLGPUFamily)5002] || (!recent && !(force != nullptr && force[0] == '1'))) return false;
        try
        {
            if (!tsg::metal::probe_passes(dev, pipeline(s, @{}, "tsg_ir_layout", 32))) throw std::runtime_error("this GPU keeps a cooperative matrix's elements elsewhere");
            s.round = pipeline(s, @{}, "tsg_ir_round", 32 * kRoundSimdgroups);
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: prompts take their products in halves.\n", kWho, e.what());
            return false;
        }
        s.state = 1;
        return true;
    }

    id<MTLComputePipelineState> tile_kernel(State& s, ggml_type type, bool squared)   // under s.mu
    {
        auto [known, fresh] = s.tiles.try_emplace({ static_cast<int>(type), squared }, nil);
        if (fresh)
        {
            try
            {
                known->second = pipeline(s, @{ @"TSG_IR_FMT" : @(static_cast<int>(type)), @"TSG_IR_S" : @(static_cast<int>(kSimdgroups)), @"TSG_IR_THEN" : @(squared ? 1 : 0) }, "tsg_ir_tile", 32 * kSimdgroups);
            }
            catch (const std::exception& e)
            {
                std::fprintf(stderr, "[%s] %s matrices: %s; prompts take their products in halves.\n", kWho, ggml_type_name(type), e.what());
            }
        }
        return known->second;
    }

    ggml_metal_buffer_id aligned(const ggml_tensor* t, std::size_t to)
    {
        const ggml_metal_buffer_id b = tsg::metal::bytes_of(t, kWho);
        if (b.offs % to != 0) throw std::runtime_error("an operand off its boundary");
        return b;
    }
    ggml_metal_buffer_id part(ggml_metal_buffer_id b, std::size_t at) { b.offs += at; return b; }
    std::uint32_t u32(std::size_t v) { return static_cast<std::uint32_t>(v); }

    void run_rows(State& s, ggml_metal_device_t dev, const ggml_tensor* node)
    {
        using namespace tsg::metal;
        const ggml_tensor* x = node->src[0];
        const std::int64_t K = x->ne[0], rows = x->ne[1];
        const Layout l(K, rows);
        if (x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0 || K % kBlock != 0 || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("rows of another shape");
        const ggml_metal_buffer_id bx = aligned(x, 4), own = aligned(node, 16);
        const Args a{ u32(static_cast<std::size_t>(K)), 0, u32(static_cast<std::size_t>(rows)), u32(x->nb[1] / sizeof(float)), 0.0f };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(bx, ggml_nbytes(x)) }, { range_of(own, l.bytes) });
        [enc setComputePipelineState:s.round];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, bx, 1);
        bind(enc, part(own, l.codes), 2);
        bind(enc, part(own, l.sizes), 3);
        bind(enc, part(own, l.terms), 4);
        bind(enc, part(own, l.units), 5);
        [enc setThreadgroupMemoryLength:(static_cast<NSUInteger>(K / kGroup) + kRoundSimdgroups) * sizeof(float) atIndex:0];   // K / 32 is a multiple of 8
        const NSUInteger simdgroups = std::min(kRoundSimdgroups, static_cast<NSUInteger>(K / (4 * kGroup)));
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows + kTile - 1) / kTile * kTile), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * simdgroups, 1, 1)];
    }

    void run_product(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *w = node->src[0], *x = node->src[1];
        const std::int64_t K = w->ne[0], N = w->ne[1], rows = d.i0;
        const bool squared = d.f0 > 0.0f;
        const Layout in(K, rows), next(N, rows);
        id<MTLComputePipelineState> tile = tile_kernel(s, w->type, squared);
        if (tile == nil || rows < 1 || x->type != GGML_TYPE_I8 || ggml_nbytes(x) < in.bytes
            || (squared ? node->type != GGML_TYPE_I8 || N % kBlock != 0 || ggml_nbytes(node) < next.bytes : node->type != GGML_TYPE_F32 || node->ne[0] != N || node->ne[1] != rows))
            throw std::runtime_error("a product of another shape");
        const ggml_metal_buffer_id bw = aligned(w, 4), bx = aligned(x, 16), own = aligned(node, 16);
        const Args a{ u32(static_cast<std::size_t>(K)), u32(static_cast<std::size_t>(N)), u32(static_cast<std::size_t>(rows)), u32(w->nb[1]), d.f0 };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(bw, ggml_nbytes(w)), range_of(bx, in.bytes) }, { range_of(own, squared ? next.bytes : ggml_nbytes(node)) });
        [enc setComputePipelineState:tile];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, bw, 1);
        bind(enc, part(bx, in.codes), 2);
        bind(enc, part(bx, in.sizes), 3);
        bind(enc, part(bx, in.terms), 4);
        bind(enc, part(bx, in.units), 5);
        bind(enc, own, 6);
        [enc setThreadgroupMemoryLength:2048 * kSimdgroups atIndex:0];
        const NSUInteger tiles = static_cast<NSUInteger>((rows + kTile - 1) / kTile);
        [enc dispatchThreadgroups:MTLSizeMake((tiles + kSimdgroups - 1) / kSimdgroups, static_cast<NSUInteger>(N / kTile), 1) threadsPerThreadgroup:MTLSizeMake(32 * kSimdgroups, 1, 1)];
    }
}

namespace tsg
{
std::int64_t metal_int8_bytes(std::int64_t width, std::int64_t rows) { return static_cast<std::int64_t>(Layout(width, rows).bytes); }

bool metal_int8_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev); }
}

bool metal_int8_takes(const ggml_tensor* w, bool squared)
{
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_IQ4_XS) || w->ne[0] % kBlock != 0 || w->ne[1] % (squared ? kBlock : kTile) != 0
        || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != ggml_type_size(w->type) || w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->view_offs % 4 != 0
        || w->ne[0] / kGroup + static_cast<std::int64_t>(kRoundSimdgroups) > 8192)   // (the rounding's threadgroup memory)
        return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.state > 0 && tile_kernel(s, w->type, squared) != nil; }
}

bool metal_int8_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    try
    {
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (desc == nullptr || (desc->kind != TSG_METAL_INT8_ROWS && desc->kind != TSG_METAL_INT8_DENSE)) throw std::runtime_error("not its node");
        std::lock_guard<std::mutex> lock(s.mu);
        ggml_metal_device_t dev = metal::device_of(backend);
        @autoreleasepool
        {
            if (dev == nullptr || !ready(s, dev)) throw std::runtime_error("the kernels are not available");
            if (desc->kind == TSG_METAL_INT8_ROWS) run_rows(s, dev, node);
            else
            {
                run_product(s, dev, node, *desc);
                s.products.fetch_add(1, std::memory_order_relaxed);
            }
            metal::node_encoder().encoded();
        }
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string(kWho) + ": " + e.what());
        std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
        return false;
    }
    if (wait) metal::node_encoder().wait();
    return !(wait && metal::node_encoder().failed());
}

std::int64_t metal_int8_products() { return state().products.load(std::memory_order_relaxed); }
} // namespace tsg
