// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_few_rows.h; the kernels are tsm/kernels/tsg_few_rows.metal.
#include "tsg_metal_few_rows.h"
#include "tsg_metal_encoder.h"
#include "ggml_ops_internal.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "tsg_few_rows_source.inc"

namespace
{
    using tsg::metal::Range;

    constexpr const char* kWho = "few-row products";
    constexpr std::int64_t kBlock = 256, kGroup = 32, kTileColumns = 32;
    constexpr std::int64_t kPairs = 1024, kLeastPairs = 256;   // of a step, at most, and where the device gives a threadgroup fewer threads
    constexpr std::size_t kGrid = 3 * sizeof(std::uint32_t), kTileBytes = 10 * sizeof(std::uint16_t);   // an indirect grid; TsgFeTile

    // tsg_few_rows.metal's arguments, byte for byte.
    struct Args
    {
        std::uint64_t expert_bytes;
        std::uint32_t K, N, routes, row_bytes;
        float limit;
        std::uint32_t rows, pairs, width, ids_row;
        float unit;
    };
    static_assert(sizeof(Args) == 48, "TsgFeArgs");
    struct LogitsArgs { std::uint32_t K, N, rows, ld; };
    struct RouteArgs { std::uint32_t E, routes, gating, bias, normalize, ld; float least, scale; };
    constexpr std::int64_t kExperts = 1024, kRoutes = 32;   // what a simdgroup of tsg_fe_route holds of a row

    // How a stack of `inputs` a weight row is walked: by simdgroups of 32 lanes, a lane 32 inputs of a weight row.
    struct Walk { int simdgroups = 0, columns = 0; };
    Walk walk_of(std::int64_t inputs)
    {
        const std::int64_t groups = inputs / kGroup;
        for (int s = 1; s <= 8; s++)
        {
            if (32 * s % groups != 0) continue;
            bool two = true;   // the kernel splits a simdgroup's sum between two weight rows at most
            for (int i = 0; i < s; i++) two = two && (i * 32 + 31) / groups - i * 32 / groups < 2;
            if (two) return { s, 32 * s / groups > 1 ? 64 : 32 };
        }
        return {};
    }
    int tile_simdgroups(std::int64_t inputs) { return static_cast<int>(std::min<std::int64_t>(4, inputs / kBlock)); }

    bool one_only(int type) { return type == GGML_TYPE_Q2_K; }   // no kernel for tiles of several rows

    enum Use { Down, Up, Dense };   // TSG_FE_USE

    struct Kernels { id<MTLComputePipelineState> direct, one, tile; Walk walk; int tiled = 0; };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        int state = 0;                              // 0 untried, 1 ready, -1 not here
        id<MTLComputePipelineState> plan, units, sum, normed, logits, routes[4];   // (routes: of up to 128, 256, 512 and 1,024 experts)
        std::map<std::tuple<int, std::int64_t, bool>, Kernels> stacks;   // by weight format, inputs, the up projection
        std::map<std::tuple<int, std::int64_t, bool>, bool> usable;
        std::map<std::tuple<int, std::int64_t, int>, id<MTLComputePipelineState>> dense;   // by weight format, inputs, simdgroups; nil: it does not compile
        std::atomic<std::int64_t> nodes{0}, products{0}, routers{0};
    };
    State& state() { static State s; return s; }
    std::atomic<int> g_enabled{1};

    id<MTLLibrary> library(State& s, NSDictionary* macros)
    {
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
        options.preprocessorMacros = macros;
        NSError* error = nil;
        id<MTLLibrary> l = [s.device newLibraryWithSource:[NSString stringWithUTF8String:kTsgFewRowsSource] options:options error:&error];
        if (l == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
        return l;
    }
    id<MTLComputePipelineState> pipeline(State& s, id<MTLLibrary> l, const char* name, NSUInteger threads, bool direct = false)
    {
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&direct type:MTLDataTypeBool atIndex:0];
        NSError* error = nil;
        id<MTLFunction> f = [l newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:constants error:&error];
        id<MTLComputePipelineState> p = f != nil ? [s.device newComputePipelineStateWithFunction:f error:&error] : nil;
        if (p == nil) throw std::runtime_error(std::string(name) + ": " + (error ? error.localizedDescription.UTF8String : "no such kernel"));
        if (p.maxTotalThreadsPerThreadgroup < threads || p.threadExecutionWidth != 32) throw std::runtime_error(std::string(name) + " has no room for its simdgroups here");
        return p;
    }

    id<MTLLibrary> library_of(State& s, int type, std::int64_t inputs, int simdgroups, int columns, Use use)
    {
        return library(s, @{ @"TSG_FE_FMT" : @(type), @"TSG_FE_K" : @(static_cast<int>(inputs)), @"TSG_FE_S" : @(simdgroups), @"TSG_FE_N" : @(columns), @"TSG_FE_USE" : @(static_cast<int>(use)) });
    }

    // The kernels of one stack, compiled on first use. Under s.mu.
    const Kernels& kernels(State& s, int type, std::int64_t inputs, bool up)
    {
        const auto key = std::make_tuple(type, inputs, up);
        if (const auto it = s.stacks.find(key); it != s.stacks.end()) return it->second;
        Kernels k;
        k.walk = walk_of(inputs);
        if (k.walk.simdgroups == 0) throw std::runtime_error("weight rows of a length they do not walk");
        const auto of = [&](int simdgroups, int columns) { return library_of(s, type, inputs, simdgroups, columns, up ? Up : Down); };
        const NSUInteger threads = 32 * static_cast<NSUInteger>(k.walk.simdgroups);
        id<MTLLibrary> walked = of(k.walk.simdgroups, k.walk.columns);
        k.direct = pipeline(s, walked, "tsg_fe_one", threads, true);
        k.one = pipeline(s, walked, "tsg_fe_one", threads);
        if (!one_only(type))
        {
            k.tiled = tile_simdgroups(inputs);
            k.tile = pipeline(s, k.tiled == k.walk.simdgroups ? walked : of(k.tiled, k.walk.columns), "tsg_fe_tile", 32 * static_cast<NSUInteger>(k.tiled));
        }
        return s.stacks[key] = k;
    }

    // The simdgroups that share the inputs of 32 columns of a dense matrix: those that took least on an M5 Pro.
    int dense_simdgroups(const ggml_tensor* w)
    {
        return static_cast<int>(std::min<std::int64_t>(w->ne[1] > 4096 || w->type == GGML_TYPE_Q6_K ? 4 : 2, w->ne[0] / kBlock));
    }

    // A dense matrix's kernel, compiled on first use; nil where it does not compile. Under s.mu.
    id<MTLComputePipelineState> dense_kernel(State& s, const ggml_tensor* w)
    {
        const int simdgroups = dense_simdgroups(w);
        auto [known, fresh] = s.dense.try_emplace({ static_cast<int>(w->type), w->ne[0], simdgroups }, nil);
        if (fresh)
        {
            try { known->second = pipeline(s, library_of(s, w->type, w->ne[0], simdgroups, kTileColumns, Dense), "tsg_fe_tile", 32 * static_cast<NSUInteger>(simdgroups)); }
            catch (const std::exception& e)
            {
                std::fprintf(stderr, "[%s] %s matrices: %s; their products run on ggml-metal's kernels.\n", kWho, ggml_type_name(w->type), e.what());
            }
        }
        return known->second;
    }

    // An M5-class GPU (ggml's rule for its own tensor kernels), or any Metal 4 device with TS_METAL_TENSOR_ENABLE=1, that keeps a cooperative matrix's elements
    // where the kernels look for them. Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.state != 0 && s.device == device) return s.state > 0;
        s.device = device;
        s.stacks.clear();
        s.usable.clear();
        s.dense.clear();
        s.state = -1;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"] || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        if (![device supportsFamily:(MTLGPUFamily)5002] || (!recent && !(force != nullptr && force[0] == '1'))) return false;
        try
        {
            id<MTLLibrary> plain = library(s, @{});
            s.plan = pipeline(s, plain, "tsg_fe_plan", static_cast<NSUInteger>(kLeastPairs));
            s.units = pipeline(s, plain, "tsg_fe_units", 32);
            s.sum = pipeline(s, plain, "tsg_fe_sum", 32);
            s.normed = pipeline(s, plain, "tsg_fe_sum_normed", 256);
            s.logits = pipeline(s, plain, "tsg_fe_logits", 128);
            for (int i = 0; i < 4; i++) s.routes[i] = pipeline(s, plain, ("tsg_fe_route_" + std::to_string(1 << i)).c_str(), 32);
            if (!tsg::metal::probe_passes(dev, pipeline(s, plain, "tsg_fe_layout", 32))) throw std::runtime_error("this GPU keeps a cooperative matrix's elements elsewhere");
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: they run on ggml-metal's kernels.\n", kWho, e.what());
            return false;
        }
        s.state = 1;
        return true;
    }

    // The pairs of a step that the plan has threads for. Under s.mu, after ready.
    std::int64_t most_pairs(const State& s) { return std::min(kPairs, static_cast<std::int64_t>(tsg::metal::room_of("tsg_fe_plan", s.plan))); }

    // The node's memory: its results, then what its passes leave each other.
    struct Layout
    {
        std::size_t bytes = 0;
        std::size_t out, units, ones, shared, grids, inner, products;
        Layout(std::int64_t H, std::int64_t F, std::int64_t rows, std::int64_t routes)
        {
            const std::size_t pairs = static_cast<std::size_t>(rows * routes);
            const auto take = [&](std::size_t n) { const std::size_t at = bytes; bytes += (n + 255) & ~std::size_t(255); return at; };
            out = take(static_cast<std::size_t>(H * rows) * 4);
            units = take(static_cast<std::size_t>(rows) * 4);
            ones = take(pairs * kTileBytes);
            shared = take(pairs * kTileBytes);
            grids = take(4 * kGrid);
            inner = take(pairs * static_cast<std::size_t>(F) * 4);
            products = take(pairs * static_cast<std::size_t>(H) * 4);
        }
    };

    ggml_metal_buffer_id aligned(const ggml_tensor* t)
    {
        const ggml_metal_buffer_id b = tsg::metal::bytes_of(t, kWho);
        if (b.offs % 4 != 0) throw std::runtime_error("an operand off a 4-byte boundary");
        return b;
    }

    void run_dense(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *w = node->src[0], *x = node->src[1];
        const std::int64_t K = w->ne[0], N = w->ne[1], rows = x->ne[1];
        id<MTLComputePipelineState> tile = dense_kernel(s, w);
        if (tile == nil || x->type != GGML_TYPE_F32 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0
            || node->ne[0] != N || node->ne[1] != rows || !(d.f0 > 0.0f) || !(d.f1 >= 0.0f))
            throw std::runtime_error("a node of another shape");
        const ggml_metal_buffer_id bw = aligned(w), bx = aligned(x), own = aligned(node);
        const auto u32 = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };
        const Args a{ 0, u32(K), u32(N), 1, u32(static_cast<std::int64_t>(w->nb[1])), d.f1, u32(rows), u32(rows), u32(static_cast<std::int64_t>(x->nb[1] / sizeof(float))), 0, d.f0 };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(bw, ggml_nbytes(w)), range_of(bx, ggml_nbytes(x)) }, { range_of(own, ggml_nbytes(node)) });
        [enc setComputePipelineState:tile];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, bx, 1);
        bind(enc, bw, 2);
        bind(enc, bx, 3);   // (the kernel's other uses read units and tiles there)
        bind(enc, bx, 4);
        bind(enc, own, 5);
        [enc setThreadgroupMemoryLength:4096 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N / kTileColumns), static_cast<NSUInteger>((rows + 7) / 8), 1)
            threadsPerThreadgroup:MTLSizeMake(32 * static_cast<NSUInteger>(dense_simdgroups(w)), 1, 1)];
    }

    void run_routes(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *x = node->src[0], *router = node->src[1], *bias = node->src[2];
        const std::int64_t K = router->ne[0], E = router->ne[1], rows = x->ne[1], routes = d.i0;
        const std::size_t picks = static_cast<std::size_t>(rows * routes) * 4, scores = static_cast<std::size_t>(E * rows) * 4;
        if (!tsg::metal_few_routes_takes(router, rows, routes) || x->type != GGML_TYPE_F32 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float)
            || x->nb[1] % sizeof(float) != 0 || node->type != GGML_TYPE_I32 || node->ne[0] != routes || ggml_nbytes(node) < 2 * picks + scores || d.i1 < 0 || d.i1 > 2
            || (d.i2 != 0) != (bias != nullptr) || (bias != nullptr && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || ggml_nelements(bias) != E)))
            throw std::runtime_error("a router of another shape");
        const auto u32 = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };
        const ggml_metal_buffer_id bx = aligned(x), br = aligned(router), own = aligned(node);
        const auto part = [&](std::size_t at) { ggml_metal_buffer_id b = own; b.offs += at; return b; };
        const Range logits = range_of(part(2 * picks), scores);
        {
            const LogitsArgs a{ u32(K), u32(E), u32(rows), u32(static_cast<std::int64_t>(x->nb[1] / sizeof(float))) };
            const NSUInteger simdgroups = static_cast<NSUInteger>(std::max<std::int64_t>(1, std::min<std::int64_t>(4, K / 128)));
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(bx, ggml_nbytes(x)), range_of(br, ggml_nbytes(router)) }, { logits });
            [enc setComputePipelineState:s.logits];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, bx, 1);
            bind(enc, br, 2);
            bind(enc, part(2 * picks), 3);
            [enc setThreadgroupMemoryLength:simdgroups * 8 * 4 * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(E / 4), static_cast<NSUInteger>((rows + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(32 * simdgroups, 1, 1)];
        }
        const RouteArgs a{ u32(E), u32(routes), u32(d.i1), u32(d.i2), d.i3 != 0 ? 1u : 0u, u32(E), d.f0, d.f1 };
        const ggml_metal_buffer_id bb = bias != nullptr ? aligned(bias) : part(2 * picks);
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { logits, range_of(bb, static_cast<std::size_t>(E) * 4) }, { range_of(own, 2 * picks) });
        [enc setComputePipelineState:s.routes[E <= 128 ? 0 : E <= 256 ? 1 : E <= 512 ? 2 : 3]];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, part(2 * picks), 1);
        bind(enc, bb, 2);
        bind(enc, own, 3);
        bind(enc, part(picks), 4);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void run(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *x = node->src[0], *ids = node->src[1], *weights = node->src[2], *up = node->src[3], *down = node->src[4], *gain = node->src[5];
        const std::int64_t H = up->ne[0], F = up->ne[1], routes = ids->ne[0], rows = ids->ne[1], pairs = rows * routes;
        const Layout l(H, F, rows, routes);
        if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != H * rows || down->ne[0] != F || down->ne[1] != H || pairs > most_pairs(s) || ids->nb[1] % 4 != 0
            || !ggml_is_contiguous(weights) || ggml_nbytes(node) < l.bytes
            || (gain != nullptr && (gain->type != GGML_TYPE_F32 || !ggml_is_contiguous(gain) || ggml_nelements(gain) != H)))
            throw std::runtime_error("a node of another shape");
        const Kernels ku = kernels(s, up->type, H, true), kd = kernels(s, down->type, F, false);
        const ggml_metal_buffer_id bx = aligned(x), bi = aligned(ids), bw = aligned(weights), bu = aligned(up), bd = aligned(down), own = aligned(node);
        const auto part = [&](std::size_t at) { ggml_metal_buffer_id b = own; b.offs += at; return b; };
        const ggml_metal_buffer_id units = part(l.units), ones = part(l.ones), shared = part(l.shared), grids = part(l.grids), inner = part(l.inner), products = part(l.products);
        const std::size_t n = static_cast<std::size_t>(pairs);
        const Range rx = range_of(bx, ggml_nbytes(x)), ri = range_of(bi, ggml_nbytes(ids)), rw = range_of(bw, n * 4), rup = range_of(bu, ggml_nbytes(up)), rdown = range_of(bd, ggml_nbytes(down)),
                    rout = range_of(own, static_cast<std::size_t>(H * rows) * 4), rplan = range_of(units, l.inner - l.units), rinner = range_of(inner, n * static_cast<std::size_t>(F) * 4),
                    rproducts = range_of(products, n * static_cast<std::size_t>(H) * 4);
        const auto u32 = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };
        const Args first{ up->nb[2], u32(H), u32(F), u32(routes), u32(static_cast<std::int64_t>(up->nb[1])), d.f0, u32(rows), u32(pairs), u32(H), u32(static_cast<std::int64_t>(ids->nb[1] / 4)), 0.0f };
        const Args second{ down->nb[2], u32(F), u32(H), 1, u32(static_cast<std::int64_t>(down->nb[1])), d.f0, u32(rows), u32(pairs), u32(H), 0, 0.0f };

        NodeEncoder& encoder = node_encoder();
        id<MTLComputeCommandEncoder> enc = nil;
        const bool alone = rows == 1;
        if (!alone)
        {
            enc = encoder.next(dev, { rx, ri }, { rplan });
            [enc setComputePipelineState:s.plan];
            [enc setBytes:&first length:sizeof(first) atIndex:0];
            bind(enc, bi, 1);
            bind(enc, ones, 2);
            bind(enc, shared, 3);
            bind(enc, grids, 4);
            const std::uint32_t groups[4] = { u32(F / ku.walk.columns), u32(F / kTileColumns), u32(H / kd.walk.columns), u32(H / kTileColumns) };
            const std::uint32_t together = ku.tile != nil && kd.tile != nil ? 1 : 0;
            [enc setBytes:groups length:sizeof(groups) atIndex:5];
            [enc setBytes:&together length:sizeof(together) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(pairs), 1, 1)];
            [enc setComputePipelineState:s.units];
            bind(enc, bx, 1);
            bind(enc, units, 2);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        // One projection over the step's tiles, in one pass.
        const auto project = [&](const Kernels& k, const Args& a, const ggml_metal_buffer_id& from, const ggml_metal_buffer_id& stack, const ggml_metal_buffer_id& to, int grid) {
            [enc setComputePipelineState:alone ? k.direct : k.one];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, from, 1);
            bind(enc, stack, 2);
            bind(enc, units, 3);
            bind(enc, alone ? bi : ones, 4);
            bind(enc, to, 5);
            [enc setThreadgroupMemoryLength:4096 atIndex:0];
            const MTLSize threads = MTLSizeMake(32 * static_cast<NSUInteger>(k.walk.simdgroups), 1, 1);
            if (alone)
            {
                [enc dispatchThreadgroups:MTLSizeMake(a.N / static_cast<NSUInteger>(k.walk.columns), static_cast<NSUInteger>(pairs), 1) threadsPerThreadgroup:threads];
                return;
            }
            const auto indirect = [&](int g, MTLSize t) {
                [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) grids.metal indirectBufferOffset:grids.offs + static_cast<std::size_t>(g) * kGrid threadsPerThreadgroup:t];
            };
            indirect(grid, threads);
            if (ku.tile == nil || kd.tile == nil) return;
            [enc setComputePipelineState:k.tile];
            bind(enc, shared, 4);
            indirect(grid + 1, MTLSizeMake(32 * static_cast<NSUInteger>(k.tiled), 1, 1));
        };
        enc = encoder.next(dev, { rx, ri, rup, rplan }, { rinner });
        project(ku, first, bx, bu, inner, 0);
        enc = encoder.next(dev, { rinner, ri, rdown, rplan }, { rproducts });
        project(kd, second, inner, bd, products, 2);
        if (gain != nullptr)
        {
            const ggml_metal_buffer_id bg = aligned(gain);
            Args last = first;
            last.unit = d.f1;
            enc = encoder.next(dev, { rproducts, rw, range_of(bg, ggml_nbytes(gain)) }, { rout });
            [enc setComputePipelineState:s.normed];
            [enc setBytes:&last length:sizeof(last) atIndex:0];
            bind(enc, products, 1);
            bind(enc, bw, 2);
            bind(enc, own, 3);
            bind(enc, bg, 4);
            [enc setThreadgroupMemoryLength:8 * sizeof(float) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }
        enc = encoder.next(dev, { rproducts, rw }, { rout });
        [enc setComputePipelineState:s.sum];
        [enc setBytes:&first length:sizeof(first) atIndex:0];
        bind(enc, products, 1);
        bind(enc, bw, 2);
        bind(enc, own, 3);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H / 4), static_cast<NSUInteger>(rows), 1) threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(std::min<std::int64_t>(H / 4, 64)), 1, 1)];
    }
}

namespace tsg
{
bool metal_few_rows_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev); }
}

std::int64_t metal_few_experts_pairs()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.state > 0 ? most_pairs(s) : 0;
}

void metal_few_experts_enable(int on) { g_enabled.store(on != 0 ? 1 : 0, std::memory_order_relaxed); }

bool metal_few_experts_read(const ggml_tensor* up, const ggml_tensor* down)
{
    const std::int64_t H = up->ne[0], F = up->ne[1];
    if (g_enabled.load(std::memory_order_relaxed) == 0 || down->ne[0] != F || down->ne[1] != H || H % kBlock != 0 || F % kBlock != 0) return false;
    for (const ggml_tensor* t : { up, down })
    {
        switch (t->type)
        {
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_MXFP4: break;
        default: return false;
        }
        const Walk w = walk_of(t->ne[0]);
        if (w.simdgroups == 0 || t->ne[1] % w.columns != 0 || t->ne[1] % kTileColumns != 0 || t->nb[0] != ggml_type_size(t->type) || t->nb[1] != ggml_row_size(t->type, t->ne[0])
            || t->view_offs % 4 != 0 || t->ne[2] > INT16_MAX)
            return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.state <= 0) return false;
    // A graph that finds a kernel missing keeps ggml's products, where a node it had built would fail.
    const auto usable = [&](const ggml_tensor* t, bool first) {
        auto [known, fresh] = s.usable.try_emplace({ static_cast<int>(t->type), t->ne[0], first }, false);
        if (!fresh) return known->second;
        @autoreleasepool
        {
            try
            {
                (void) kernels(s, t->type, t->ne[0], first);
                known->second = true;
            }
            catch (const std::exception& e)
            {
                std::fprintf(stderr, "[%s] %s experts: %s; they run on ggml-metal's kernels.\n", kWho, ggml_type_name(t->type), e.what());
            }
        }
        return known->second;
    };
    return usable(up, true) && usable(down, false);
}

std::int64_t metal_few_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes)
{
    const std::int64_t row = width * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(Layout(width, inner, rows, routes).bytes) + row - 1) / row - rows;
}

bool metal_few_routes_takes(const ggml_tensor* router, std::int64_t rows, std::int64_t routes)
{
    // One row's router ggml-metal runs beside the products of that row, in their encoder: a node of its own ends it (+7 us a layer, M5 Pro).
    return router->type == GGML_TYPE_F32 && ggml_is_contiguous(router) && router->ne[2] == 1 && router->ne[3] == 1 && router->ne[0] >= 32 && router->ne[0] % 4 == 0
        && router->ne[1] % 4 == 0 && router->ne[1] <= kExperts && routes >= 1 && routes <= std::min(kRoutes, router->ne[1]) && rows >= 2 && rows <= kMetalFewExpertsRows;
}

std::int64_t metal_few_routes_rows(std::int64_t experts, std::int64_t rows, std::int64_t routes) { return (experts * rows + routes - 1) / routes; }

bool metal_few_dense_takes(const ggml_tensor* w, std::int64_t rows)
{
    // Of two rows ggml-metal has a Q4_K matrix in 68 us where the node takes 73 ([3072, 9216] on an M5 Pro), and a Q5_K one in 66 where it takes 49.
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q5_K && w->type != GGML_TYPE_Q6_K) || rows < (w->type == GGML_TYPE_Q4_K ? 3 : 2)
        || rows > (w->type == GGML_TYPE_Q6_K ? kMetalFewQ6Rows : kMetalFewDenseRows) || (w->type == GGML_TYPE_Q6_K && w->ne[1] > kMetalFewQ6Columns) || w->ne[0] % kBlock != 0
        || w->ne[1] % kTileColumns != 0
        || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != ggml_type_size(w->type) || w->nb[1] != ggml_row_size(w->type, w->ne[0]) || w->view_offs % 4 != 0)
        return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return s.state > 0 && dense_kernel(s, w) != nil; }
}

float metal_few_dense_unit(float most) { return most > 0.0f && most < 0x1p100f ? std::ldexp(1.0f, 14 - std::ilogb(most)) : 0.0f; }   // `most` comes to 2^14 .. 2^15

bool metal_few_rows_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    try
    {
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (desc == nullptr || (desc->kind != TSG_METAL_FEW_EXPERTS && desc->kind != TSG_METAL_FEW_DENSE && desc->kind != TSG_METAL_FEW_ROUTES)) throw std::runtime_error("not its node");
        std::lock_guard<std::mutex> lock(s.mu);
        ggml_metal_device_t dev = metal::device_of(backend);
        @autoreleasepool
        {
            if (dev == nullptr || !ready(s, dev)) throw std::runtime_error("the kernels are not available");
            const bool dense = desc->kind == TSG_METAL_FEW_DENSE, routes = desc->kind == TSG_METAL_FEW_ROUTES;
            if (dense) run_dense(s, dev, node, *desc);
            else if (routes) run_routes(s, dev, node, *desc);
            else run(s, dev, node, *desc);
            metal::node_encoder().encoded();
            (dense ? s.products : routes ? s.routers : s.nodes).fetch_add(1, std::memory_order_relaxed);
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

std::int64_t metal_few_experts_nodes() { return state().nodes.load(std::memory_order_relaxed); }
std::int64_t metal_few_dense_nodes() { return state().products.load(std::memory_order_relaxed); }
std::int64_t metal_few_routes_nodes() { return state().routers.load(std::memory_order_relaxed); }
} // namespace tsg
