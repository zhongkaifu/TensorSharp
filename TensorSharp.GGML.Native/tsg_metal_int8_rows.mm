// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_int8_rows.h; the kernels are tsm/kernels/tsg_int8_rows.metal.
#include "tsg_metal_int8_rows.h"
#include "tsg_metal_encoder.h"
#include "ggml_ops_internal.h"
#include <algorithm>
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
    constexpr NSUInteger kSimdgroups = 4, kRoundSimdgroups = 8, kPlaneSimdgroups = 8;   // of a threadgroup

    // The rows from which on a chunk is faster with the matrix unpacked for it. On an M5 Pro, 256, 512 and 1,024 rows by Q4_K or Q5_K 3072 x 4608 (us): 236, 417
    // and 799 from the file's layout; from planes, their making (83 to 93) counted, 250, 384 and 670.
    constexpr std::int64_t kPlaneRows = 512;

    // The matrices that the kernels read, from so many weights on. `direct`: a tile reads the file's layout too, for chunks of fewer rows. (Q8_0 has tiles in
    // halves, tsg_metal_step.h, that are as fast as such a tile, and as planes are where the matrix is small: rounding its rows costs what they save.)
    struct Format { ggml_type type; bool offsets, direct; std::int64_t weights; };
    constexpr Format kFormats[] = { { GGML_TYPE_Q4_K, true, true, 0 }, { GGML_TYPE_Q5_K, true, true, 0 }, { GGML_TYPE_IQ4_XS, false, true, 0 }, { GGML_TYPE_Q8_0, false, false, std::int64_t(1) << 22 } };
    const Format* format_of(ggml_type type)
    {
        for (const Format& f : kFormats) if (f.type == type) return &f;
        return nullptr;
    }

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
        std::size_t codes = 0, shares, terms, units, bytes;
        Layout(std::int64_t width, std::int64_t rows)
        {
            const std::size_t tiles = static_cast<std::size_t>((rows + kTile - 1) / kTile), groups = static_cast<std::size_t>(width / kGroup), blocks = (groups + 15) / 16;
            shares = tiles * groups * 1024;
            terms = shares + tiles * groups * 64;
            units = terms + tiles * blocks * 1024;
            bytes = units + tiles * 128;
        }
    };

    // The bytes of a matrix's planes (tsg_ir_plane_words).
    std::size_t planes_bytes(std::int64_t K, std::int64_t N, bool offsets)
    {
        const std::size_t groups = static_cast<std::size_t>(K / kGroup);
        return static_cast<std::size_t>(N / kTile) * (groups * 1088 + (offsets ? (groups + 15) / 16 * 1024 : 0) + 128);
    }

    enum Kernel { kPlanes, kTile32, kTile32Squared };   // of a format
    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        int state = 0;                              // 0 untried, 1 ready, -1 not here
        id<MTLComputePipelineState> round;
        std::map<std::pair<int, Kernel>, id<MTLComputePipelineState>> kernels;   // by format: a ggml type's, or -1 and -2, planes without and with offsets; nil: it does not compile
        std::atomic<std::int64_t> products{0}, matrices{0};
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
        s.kernels.clear();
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

    // Under s.mu. `format`: a ggml type's number, or -1 and -2, the tiles over planes without and with offsets.
    id<MTLComputePipelineState> kernel(State& s, int format, Kernel which)
    {
        auto [known, fresh] = s.kernels.try_emplace({ format, which }, nil);
        if (fresh)
        {
            try
            {
                NSDictionary* macros = @{ @"TSG_IR_FMT" : @(std::max(format, 0)), @"TSG_IR_PLANES" : @(std::max(-format, 0)), @"TSG_IR_S" : @(static_cast<int>(kSimdgroups)),
                                          @"TSG_IR_THEN" : @(which == kTile32Squared ? 1 : 0) };
                known->second = which == kPlanes ? pipeline(s, macros, "tsg_ir_planes", 32 * kPlaneSimdgroups) : pipeline(s, macros, "tsg_ir_tile", 32 * kSimdgroups);
            }
            catch (const std::exception& e)
            {
                std::fprintf(stderr, "[%s] %s: %s; prompts take their products in halves.\n", kWho, format < 0 ? "planes" : ggml_type_name(static_cast<ggml_type>(format)), e.what());
            }
        }
        return known->second;
    }
    id<MTLComputePipelineState> tile_kernel(State& s, const Format& f, bool planes, bool squared) { return kernel(s, !planes ? f.type : f.offsets ? -2 : -1, squared ? kTile32Squared : kTile32); }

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
        bind(enc, part(own, l.shares), 3);
        bind(enc, part(own, l.terms), 4);
        bind(enc, part(own, l.units), 5);
        [enc setThreadgroupMemoryLength:(static_cast<NSUInteger>(K / kGroup) * 2 + kRoundSimdgroups) * sizeof(float) atIndex:0];   // K / 32 is a multiple of 8
        const NSUInteger simdgroups = std::min(kRoundSimdgroups, static_cast<NSUInteger>(K / (4 * kGroup)));
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((rows + kTile - 1) / kTile * kTile), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * simdgroups, 1, 1)];
    }

    void run_planes(State& s, ggml_metal_device_t dev, const ggml_tensor* node)
    {
        using namespace tsg::metal;
        const ggml_tensor* w = node->src[0];
        const Format* f = format_of(w->type);
        const std::int64_t K = w->ne[0], N = w->ne[1];
        id<MTLComputePipelineState> planes = f != nullptr ? kernel(s, f->type, kPlanes) : nil;
        if (planes == nil || ggml_nbytes(node) < planes_bytes(K, N, f->offsets)) throw std::runtime_error("planes of another shape");
        const ggml_metal_buffer_id bw = aligned(w, 4), own = aligned(node, 16);
        const Args a{ u32(static_cast<std::size_t>(K)), u32(static_cast<std::size_t>(N)), 0, u32(w->nb[1]), 0.0f };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(bw, ggml_nbytes(w)) }, { range_of(own, ggml_nbytes(node)) });
        [enc setComputePipelineState:planes];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, bw, 1);
        bind(enc, own, 2);
        const NSUInteger simdgroups = std::min(kPlaneSimdgroups, static_cast<NSUInteger>(K / kBlock));
        [enc setThreadgroupMemoryLength:128 * simdgroups atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / kTile), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * simdgroups, 1, 1)];
    }

    void run_product(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *w = node->src[0], *x = node->src[1], *planes = node->src[2];
        const Format* f = format_of(w->type);
        const std::int64_t K = w->ne[0], N = w->ne[1], rows = d.i0;
        const bool squared = d.f0 > 0.0f;
        const Layout in(K, rows), next(N, rows);
        id<MTLComputePipelineState> tile = f != nullptr && (planes != nullptr || f->direct) ? tile_kernel(s, *f, planes != nullptr, squared) : nil;
        if (tile == nil || rows < 1 || x->type != GGML_TYPE_I8 || ggml_nbytes(x) < in.bytes || (planes != nullptr && ggml_nbytes(planes) < planes_bytes(K, N, f->offsets))
            || (squared ? node->type != GGML_TYPE_I8 || N % kBlock != 0 || ggml_nbytes(node) < next.bytes : node->type != GGML_TYPE_F32 || node->ne[0] != N || node->ne[1] != rows))
            throw std::runtime_error("a product of another shape");
        const ggml_tensor* from = planes != nullptr ? planes : w;
        const ggml_metal_buffer_id bw = aligned(from, planes != nullptr ? 16 : 4), bx = aligned(x, 16), own = aligned(node, 16);
        const Args a{ u32(static_cast<std::size_t>(K)), u32(static_cast<std::size_t>(N)), u32(static_cast<std::size_t>(rows)), u32(w->nb[1]), d.f0 };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(bw, ggml_nbytes(from)), range_of(bx, in.bytes) }, { range_of(own, squared ? next.bytes : ggml_nbytes(node)) });
        [enc setComputePipelineState:tile];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, bw, 1);
        bind(enc, part(bx, in.codes), 2);
        bind(enc, part(bx, in.shares), 3);
        bind(enc, part(bx, in.terms), 4);
        bind(enc, part(bx, in.units), 5);
        bind(enc, own, 6);
        if (planes == nullptr) [enc setThreadgroupMemoryLength:1664 * kSimdgroups atIndex:0];
        const NSUInteger tiles = static_cast<NSUInteger>((rows + kTile - 1) / kTile);
        [enc dispatchThreadgroups:MTLSizeMake((tiles + kSimdgroups - 1) / kSimdgroups, static_cast<NSUInteger>(N / kTile), 1) threadsPerThreadgroup:MTLSizeMake(32 * kSimdgroups, 1, 1)];
    }
}

namespace tsg
{
std::int64_t metal_int8_bytes(std::int64_t width, std::int64_t rows) { return static_cast<std::int64_t>(Layout(width, rows).bytes); }
std::int64_t metal_int8_planes_bytes(const ggml_tensor* w) { return static_cast<std::int64_t>(planes_bytes(w->ne[0], w->ne[1], format_of(w->type)->offsets)); }
bool metal_int8_unpacks(const ggml_tensor* w, std::int64_t rows) { return rows >= kPlaneRows && format_of(w->type) != nullptr; }

bool metal_int8_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev); }
}

bool metal_int8_takes(const ggml_tensor* w, std::int64_t rows, bool squared)
{
    const Format* f = format_of(w->type);
    const bool planes = metal_int8_unpacks(w, rows);
    if (f == nullptr || rows < kMetalInt8Rows || (!planes && !f->direct) || ggml_nelements(w) < f->weights || w->ne[0] % kBlock != 0 || w->ne[1] % (squared ? kBlock : kTile) != 0
        || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != ggml_type_size(w->type) || w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->view_offs % 4 != 0
        || w->ne[0] / kGroup * 2 + static_cast<std::int64_t>(kRoundSimdgroups) > 8192)   // (the rounding's threadgroup memory)
        return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.state > 0 && (!planes || kernel(s, f->type, kPlanes) != nil) && tile_kernel(s, *f, planes, squared) != nil; }
}

bool metal_int8_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    try
    {
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (desc == nullptr || (desc->kind != TSG_METAL_INT8_ROWS && desc->kind != TSG_METAL_INT8_DENSE && desc->kind != TSG_METAL_INT8_PLANES)) throw std::runtime_error("not its node");
        std::lock_guard<std::mutex> lock(s.mu);
        ggml_metal_device_t dev = metal::device_of(backend);
        @autoreleasepool
        {
            if (dev == nullptr || !ready(s, dev)) throw std::runtime_error("the kernels are not available");
            if (desc->kind == TSG_METAL_INT8_ROWS) run_rows(s, dev, node);
            else if (desc->kind == TSG_METAL_INT8_PLANES)
            {
                run_planes(s, dev, node);
                s.matrices.fetch_add(1, std::memory_order_relaxed);
            }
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
std::int64_t metal_int8_matrices() { return state().matrices.load(std::memory_order_relaxed); }
} // namespace tsg
