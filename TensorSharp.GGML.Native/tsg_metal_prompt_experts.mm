// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_prompt_experts.h.
#include "tsg_metal_prompt_experts.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step_rows.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "tsg_prompt_experts_source.inc"
#include "tsg_int8_experts_source.inc"

namespace
{
    using tsg::metal::Range;

    constexpr const char* kWho = "prompt experts";
    constexpr std::int64_t kTile = 32;          // the entries of a tile, at most (tsg_prompt_experts.metal: TSG_PE_ROWS)
    constexpr std::int64_t kBlock = 256;        // the entries a threadgroup of the plan counts (TSG_PE_BLOCK)
    constexpr NSUInteger kExperts = 1024;       // the experts at most (TSG_PE_EXPERTS)
    constexpr std::size_t kGrid = 3 * sizeof(std::uint32_t);   // an indirect grid; the node has four: gated, down, gated again, the shared expert's gated again

    // tsg_prompt_experts.metal's argument block, byte for byte.
    struct Args
    {
        std::int64_t gate_expert, down_expert;
        std::int32_t H, F, T, routes, experts, gate_row, down_row, ids_ld, activation;
        float limit;
        std::int32_t again = 0, shared = 0;
    };
    static_assert(sizeof(Args) == 64, "TsgPeArgs");

    // tsg_int8_experts.metal's, and a formula of its own for the plan.
    struct Int8Args
    {
        std::int64_t up_expert, down_expert;
        std::int32_t H, F, T, routes, experts, up_row, down_row;
        float limit;
    };
    static_assert(sizeof(Int8Args) == 48, "TsgIeArgs");
    constexpr NSUInteger kInt8Threads = 4 * 32, kInt8Shared = 512 * 16 + 16 * 32 * 4;   // four simdgroups' (TSG_IE_S) decoded weights and their scales
    // An expert's entries, on average, from which on a layer with a stack of this format is faster so.
    std::int64_t int8_entries(ggml_type format) { return format == GGML_TYPE_IQ1_S || format == GGML_TYPE_IQ2_XXS ? 8 : format == GGML_TYPE_Q3_K ? 30 : 12; }

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        int state = 0;                                  // 0 untried, 1 ready, -1 not here
        std::map<int, id<MTLLibrary>> libraries;        // by weight format (0: the kernels that read no weights)
        std::map<std::tuple<int, std::string, bool>, id<MTLComputePipelineState>> pipelines;   // by weight format, kernel, TSG_PE_LINES
        std::map<std::tuple<int, tsg::MetalExperts, bool>, bool> usable;   // by weight format, what they are read as, (true) rows long enough for lines
        std::map<int, id<MTLLibrary>> int8_libraries;   // the same for tsg_int8_experts.metal
        std::map<std::pair<int, std::string>, id<MTLComputePipelineState>> int8_pipelines;
        std::map<std::pair<int, int>, bool> int8_usable;   // by the stacks' formats
        std::atomic<long long> nodes{0}, int8_nodes{0};
    };
    State& state() { static State s; return s; }
    std::atomic<int> g_enabled{1};

    // The kernels of one weight format, compiled on first use. Under s.mu.
    id<MTLLibrary> compile(State& s, const char* source, NSString* macro, int format)
    {
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)(4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
        options.preprocessorMacros = @{ macro : @(format) };
        NSError* error = nil;
        id<MTLLibrary> l = [s.device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
        if (l == nil)
            throw std::runtime_error("the kernels of weight format " + std::to_string(format) + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        return l;
    }
    id<MTLLibrary> library(State& s, int format)
    {
        auto it = s.libraries.find(format);
        if (it != s.libraries.end()) return it->second;
        return s.libraries[format] = compile(s, kTsgPromptExpertsSource, @"TSG_PE_FMT", format);
    }
    id<MTLComputePipelineState> int8_pipeline(State& s, int format, const char* name, NSUInteger threads)
    {
        const auto key = std::make_pair(format, std::string(name));
        auto it = s.int8_pipelines.find(key);
        if (it != s.int8_pipelines.end()) return it->second;
        auto from = s.int8_libraries.find(format);
        if (from == s.int8_libraries.end()) from = s.int8_libraries.emplace(format, compile(s, kTsgInt8ExpertsSource, @"TSG_IE_FMT", format)).first;
        id<MTLFunction> f = [from->second newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (f == nil) throw std::runtime_error(std::string("no kernel ") + name);
        NSError* error = nil;
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil) throw std::runtime_error(std::string("pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        if (p.maxTotalThreadsPerThreadgroup < threads || p.threadExecutionWidth != 32)
            throw std::runtime_error(std::string(name) + " runs in " + std::to_string(p.maxTotalThreadsPerThreadgroup) + " threads a threadgroup here");
        return s.int8_pipelines[key] = p;
    }

    // `threads`: what a threadgroup of it is dispatched with; `lines`: see reads_lines. Under s.mu.
    id<MTLComputePipelineState> pipeline(State& s, int format, const char* name, NSUInteger threads, bool lines = false)
    {
        const auto key = std::make_tuple(format, std::string(name), lines);
        auto it = s.pipelines.find(key);
        if (it != s.pipelines.end()) return it->second;
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&lines type:MTLDataTypeBool atIndex:0];
        NSError* error = nil;
        id<MTLFunction> f = [library(s, format) newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:constants error:&error];
        if (f == nil) throw std::runtime_error(std::string("no kernel ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil) throw std::runtime_error(std::string("pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        if (p.maxTotalThreadsPerThreadgroup < threads || p.threadExecutionWidth != 32)
            throw std::runtime_error(std::string(name) + " runs in " + std::to_string(p.maxTotalThreadsPerThreadgroup) + " threads a threadgroup, "
                                     + std::to_string(p.threadExecutionWidth) + " a simdgroup here");
        return s.pipelines[key] = p;
    }

    // Whether tiles over weight rows of `inputs` read them a line at a time first (tsg_prompt_experts.metal: tsg_pe_lines): while they
    // wait for the memory. Past 32 entries an expert they have more to compute, and rows of 512 inputs gained nothing.
    constexpr std::int64_t kLineInputs = 1024;
    bool reads_lines(std::int64_t inputs, std::int64_t entries, std::int64_t experts) { return inputs >= kLineInputs && entries <= 32 * experts; }

    // The node's kernels, in the order they run.
    struct Kernels { id<MTLComputePipelineState> halves, count, tiles, share, sort, gated, down, sum; };
    constexpr int kSquared = 2;   // the node's activation (TsgPeArgs)
    id<MTLComputePipelineState> products_kernel(State& s, int format, tsg::MetalExperts as, bool lines)
    {
        return pipeline(s, format, as == tsg::MetalExperts::Down ? "tsg_pe_down" : as == tsg::MetalExperts::Squared ? "tsg_pe_squared" : "tsg_pe_gated", 64, lines);
    }
    Kernels kernels(State& s, int gate_format, bool gate_lines, int down_format, bool down_lines, tsg::MetalExperts gate_as = tsg::MetalExperts::Gated)
    {
        return { pipeline(s, 0, "tsg_pe_half_rows", 256), pipeline(s, 0, "tsg_pe_count", kBlock), pipeline(s, 0, "tsg_pe_tiles", kExperts),
                 pipeline(s, 0, "tsg_pe_share", 32), pipeline(s, 0, "tsg_pe_sort", kBlock), products_kernel(s, gate_format, gate_as, gate_lines),
                 products_kernel(s, down_format, tsg::MetalExperts::Down, down_lines), pipeline(s, 0, "tsg_pe_sum", 256) };
    }

    // An M5-class GPU (ggml's rule for its own tensor kernels), or any Metal 4 device with TS_METAL_TENSOR_ENABLE=1, that compiles the
    // kernels. Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.state != 0 && s.device == device) return s.state > 0;
        s.device = device;
        s.pipelines.clear();
        s.usable.clear();
        s.libraries.clear();
        s.int8_pipelines.clear();
        s.int8_usable.clear();
        s.int8_libraries.clear();
        s.state = -1;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"]
            || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        if (![device supportsFamily:(MTLGPUFamily)5002] || (!recent && !(force != nullptr && force[0] == '1'))) return false;
        try
        {
            (void) kernels(s, GGML_TYPE_Q8_0, false, GGML_TYPE_Q8_0, false);
            if (!tsg::metal::probe_passes(dev, pipeline(s, GGML_TYPE_Q8_0, "tsg_pe_layout", 32))) throw std::runtime_error("this GPU keeps a cooperative matrix's elements elsewhere");
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: routed experts run on ggml-metal's kernels.\n", kWho, e.what());
            return false;
        }
        s.state = 1;
        return true;
    }

    // Bytes of a tensor in its MTLBuffer, as an operand and as what a dispatch depends on.
    struct Place
    {
        ggml_metal_buffer_id id;
        std::size_t bytes;
        Range range() const { return tsg::metal::range_of(id, bytes); }
    };
    Place place(const ggml_tensor* t)
    {
        const ggml_metal_buffer_id bid = tsg::metal::bytes_of(t, kWho);
        if (bid.offs % 4 != 0) throw std::runtime_error("an operand off a 4-byte boundary");
        return { bid, ggml_nbytes(t) };
    }

    // The node's memory: its results, then what its passes leave for one another.
    struct Layout
    {
        struct Part { std::size_t at, bytes; };
        std::int64_t blocks;
        std::size_t bytes = 0;
        Part out, halves, scale, counts, tiles, grids, order, peak, inner, products, powers, shared_inner, shared_unit, shared_peak, shared_out, share;
        Layout(std::int64_t H, std::int64_t F, std::int64_t T, std::int64_t routes, std::int64_t experts, std::int64_t shared)
        {
            const std::int64_t entries = T * routes, whole = (T + 31) / 32 * 32;   // whole: the shared expert's products read the rows in tiles of 32
            blocks = (entries + kBlock - 1) / kBlock;
            const auto take = [&](std::int64_t n) {
                const Part here{ bytes, static_cast<std::size_t>(n) };
                bytes += (here.bytes + 255) & ~std::size_t(255);
                return here;
            };
            out = take(H * T * 4);
            halves = take(H * (shared > 0 ? whole : T) * 2);
            scale = take(T * 4);
            counts = take(blocks * experts * 4);
            tiles = take(std::min(entries, entries / kTile + experts) * 12);   // an expert's last one may be short
            grids = take(4 * static_cast<std::int64_t>(kGrid));
            order = take(entries * 4);
            peak = take(entries * 4);
            inner = take(entries * F * 2);
            products = take(entries * H * 2);
            powers = take(entries * (H / kTile));
            shared_inner = take(whole * shared * 2);
            shared_unit = take(shared > 0 ? T * 4 : 0);
            shared_peak = take(shared > 0 ? T * 4 : 0);
            shared_out = take(shared > 0 ? H * T * 4 : 0);
            share = take(shared > 0 ? T * 4 : 0);
        }
    };

    struct Int8Layout
    {
        using Part = Layout::Part;
        std::int64_t blocks;
        std::size_t bytes = 0;
        Part out, codes, sizes, counts, bundles, grids, order, peak, inner, inner_sizes, products, powers;
        Int8Layout(std::int64_t H, std::int64_t F, std::int64_t T, std::int64_t routes, std::int64_t experts)
        {
            const std::int64_t entries = T * routes, tiles = std::min(entries, entries / kTile + experts), groups = F / 32;
            blocks = (entries + kBlock - 1) / kBlock;
            const auto take = [&](std::int64_t n) {
                const Part here{ bytes, static_cast<std::size_t>(n) };
                bytes += (here.bytes + 255) & ~std::size_t(255);
                return here;
            };
            out = take(H * T * 4);
            codes = take(H * T);
            sizes = take(H / 32 * T * 4);
            counts = take(blocks * experts * 4);
            bundles = take(tiles * 16);
            grids = take(2 * static_cast<std::int64_t>(kGrid));
            order = take(entries * 4);
            peak = take(entries * 4);
            inner = take(tiles * groups * 2 * 32 * 16);
            inner_sizes = take(tiles * groups * 8 * 16);
            products = take(entries * H * 2);
            powers = take(entries * (H / kTile));
        }
    };

    // The arguments at 0 and the operands from 1 on, in their order.
    template <typename A>
    void set(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> kernel, const A& a, std::initializer_list<ggml_metal_buffer_id> operands)
    {
        [enc setComputePipelineState:kernel];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        int index = 1;
        for (const ggml_metal_buffer_id& id : operands) tsg::metal::bind(enc, id, index++);
    }
    void groups(id<MTLComputeCommandEncoder> enc, std::int64_t count, NSUInteger threads)
    {
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void run_int8(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        const ggml_tensor *x = node->src[0], *ids = node->src[1], *weights = node->src[2], *up = node->src[3], *down = node->src[5];
        const std::int64_t H = up->ne[0], F = up->ne[1], experts = up->ne[2], T = ids->ne[1], routes = ids->ne[0];
        const Int8Layout l(H, F, T, routes, experts);
        if (d.i0 != kSquared || d.i1 != 0 || !(d.f0 > 0.0f) || x->type != GGML_TYPE_F32 || x->ne[0] != H || !ggml_is_contiguous(x) || ggml_nrows(x) != T || down->ne[0] != F || down->ne[1] != H
            || down->ne[2] != experts || H % kBlock != 0 || F % kBlock != 0 || H > 4 * 256 || experts > static_cast<std::int64_t>(kExperts) || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("a node of another shape");
        const auto i32 = [](std::int64_t v) { return static_cast<std::int32_t>(v); };
        const std::int64_t up_row = static_cast<std::int64_t>(up->nb[1]), down_row = static_cast<std::int64_t>(down->nb[1]);
        const Int8Args a{ static_cast<std::int64_t>(up->nb[2]), static_cast<std::int64_t>(down->nb[2]), i32(H), i32(F), i32(T), i32(routes), i32(experts), i32(up_row), i32(down_row), d.f0 };
        const Args plan{ a.up_expert, a.down_expert, a.H, a.F, a.T, a.routes, a.experts, a.up_row, a.down_row, i32(static_cast<std::int64_t>(ids->nb[1] / sizeof(std::int32_t))), d.i0, d.f0 };
        // Whatever may throw comes before the first dispatch.
        id<MTLComputePipelineState> count = pipeline(s, 0, "tsg_pe_count", kBlock), sort = pipeline(s, 0, "tsg_pe_sort", kBlock), sum = pipeline(s, 0, "tsg_pe_sum", 256),
                                    round = int8_pipeline(s, 0, "tsg_ie_round", 256), bundle = int8_pipeline(s, 0, "tsg_ie_bundles", kExperts),
                                    first = int8_pipeline(s, up->type, "tsg_ie_up", kInt8Threads), second = int8_pipeline(s, down->type, "tsg_ie_down", kInt8Threads);
        const Place rows = place(x), picks = place(ids), shares = place(weights), wu = place(up), wd = place(down);
        const ggml_metal_buffer_id own = place(node).id;
        const auto here = [&](const Layout::Part& p) { ggml_metal_buffer_id b = own; b.offs += p.at; return Place{ b, p.bytes }; };
        const Place out = here(l.out), codes = here(l.codes), sizes = here(l.sizes), counts = here(l.counts), bundles = here(l.bundles), grids = here(l.grids), order = here(l.order),
                    peak = here(l.peak), inner = here(l.inner), inner_sizes = here(l.inner_sizes), products = here(l.products), powers = here(l.powers);
        const auto bundled = [&](id<MTLComputeCommandEncoder> enc, std::size_t n) {
            [enc setThreadgroupMemoryLength:kInt8Shared atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) grids.id.metal indirectBufferOffset:grids.id.offs + n * kGrid
                                  threadsPerThreadgroup:MTLSizeMake(kInt8Threads, 1, 1)];
        };

        tsg::metal::NodeEncoder& encoder = tsg::metal::node_encoder();
        id<MTLComputeCommandEncoder> enc = encoder.next(dev, { rows.range(), picks.range() }, { codes.range(), sizes.range(), counts.range() });
        set(enc, round, a, { rows.id, codes.id, sizes.id });
        groups(enc, T, static_cast<NSUInteger>(std::min<std::int64_t>(256, (H / 4 + 31) / 32 * 32)));
        set(enc, count, plan, { picks.id, counts.id });
        groups(enc, l.blocks, kBlock);
        enc = encoder.next(dev, { counts.range() }, { counts.range(), bundles.range(), grids.range() });
        set(enc, bundle, a, { counts.id, bundles.id, grids.id });
        groups(enc, 1, kExperts);
        enc = encoder.next(dev, { picks.range(), counts.range() }, { order.range(), peak.range() });
        set(enc, sort, plan, { picks.id, counts.id, order.id, peak.id });
        groups(enc, l.blocks, kBlock);
        enc = encoder.next(dev, { codes.range(), sizes.range(), wu.range(), bundles.range(), order.range(), grids.range() }, { inner.range(), inner_sizes.range() });
        set(enc, first, a, { codes.id, sizes.id, wu.id, bundles.id, order.id, inner.id, inner_sizes.id });
        bundled(enc, 0);
        enc = encoder.next(dev, { inner.range(), inner_sizes.range(), wd.range(), bundles.range(), order.range(), grids.range() }, { products.range(), powers.range() });
        set(enc, second, a, { inner.id, inner_sizes.id, wd.id, bundles.id, order.id, products.id, powers.id });
        bundled(enc, 1);
        enc = encoder.next(dev, { products.range(), powers.range(), shares.range() }, { out.range() });
        set(enc, sum, plan, { products.id, shares.id, out.id, powers.id, out.id, out.id });   // (without a shared expert it reads neither of the last two)
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H / 4), static_cast<NSUInteger>(T), 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, static_cast<NSUInteger>(H / 4)), 1, 1)];
    }

    void run(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        const ggml_tensor *x = node->src[0], *ids = node->src[1], *weights = node->src[2], *gate = node->src[3], *up = node->src[4], *down = node->src[5];
        const bool has_shared = d.i1 != 0;
        const ggml_tensor *shared_gate = node->src[6], *shared_up = node->src[7], *shared_down = node->src[8], *shared_scale = node->src[9];
        if (has_shared && (shared_gate == nullptr || shared_up == nullptr || shared_down == nullptr || shared_scale == nullptr)) throw std::runtime_error("a shared expert without its matrices");
        const std::int64_t H = gate->ne[0], F = gate->ne[1], experts = gate->ne[2], T = ids->ne[1], routes = ids->ne[0], shared = has_shared ? shared_gate->ne[1] : 0;
        const Layout l(H, F, T, routes, experts, shared);
        const bool half_rows = x->type == GGML_TYPE_F16;   // as TSG_GRAPH_HALF_ROWS has them: whole tiles of 32 rows, then the rows' scales
        const std::int64_t given = half_rows ? (T + 31) / 32 * 32 : T;
        if (x->ne[0] != H || !ggml_is_contiguous(x) || (half_rows ? ggml_nbytes(x) < static_cast<std::size_t>(given * H * 2 + T * 4) : ggml_nrows(x) != T) || down->ne[0] != F
            || down->ne[1] != H || experts > static_cast<std::int64_t>(kExperts) || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("a node of another shape");
        if (has_shared && (!tsg::metal::shared_expert_takes(shared_gate->type, H, shared) || !ggml_are_same_shape(shared_gate, shared_up) || shared_up->type != shared_gate->type
            || shared_down->type != shared_gate->type || shared_down->ne[0] != shared || shared_down->ne[1] != H || shared_scale->type != GGML_TYPE_F32 || ggml_nelements(shared_scale) != H))
            throw std::runtime_error("a shared expert of another shape");
        const Args a{ static_cast<std::int64_t>(gate->nb[2]), static_cast<std::int64_t>(down->nb[2]), static_cast<std::int32_t>(H),
                      static_cast<std::int32_t>(F), static_cast<std::int32_t>(T), static_cast<std::int32_t>(routes), static_cast<std::int32_t>(experts),
                      static_cast<std::int32_t>(gate->nb[1]), static_cast<std::int32_t>(down->nb[1]),
                      static_cast<std::int32_t>(ids->nb[1] / sizeof(std::int32_t)), d.i0, d.f0, 0, static_cast<std::int32_t>(shared) };
        // Whatever may throw comes before the first dispatch.
        const Kernels k = kernels(s, gate->type, reads_lines(H, T * routes, experts), down->type, reads_lines(F, T * routes, experts),
                                  d.i0 == kSquared ? tsg::MetalExperts::Squared : tsg::MetalExperts::Gated);
        const Place rows = place(x), picks = place(ids), shares = place(weights), wg = place(gate), wu = place(up), wd = place(down);
        const ggml_metal_buffer_id own = place(node).id;
        const auto here = [&](const Layout::Part& p) { ggml_metal_buffer_id b = own; b.offs += p.at; return Place{ b, p.bytes }; };
        const auto part_of = [&](const Place& of, std::int64_t from, std::int64_t bytes) { ggml_metal_buffer_id b = of.id; b.offs += static_cast<std::size_t>(from); return Place{ b, static_cast<std::size_t>(bytes) }; };
        const Place halves = half_rows ? part_of(rows, 0, given * H * 2) : here(l.halves), scale = half_rows ? part_of(rows, given * H * 2, T * 4) : here(l.scale);
        const Place out = here(l.out), counts = here(l.counts), tiles = here(l.tiles), grids = here(l.grids), order = here(l.order),
                    peak = here(l.peak), inner = here(l.inner), products = here(l.products), powers = here(l.powers);
        tsg::metal::SharedExpert e;
        std::vector<Range> shared_reads, shared_marks, shared_rows, shared_sums;   // the gate's row; what its passes leave each other; their matrices
        Place share = out, shared_out = out;
        if (has_shared)
        {
            const Place sg = place(shared_gate), su = place(shared_up), sd = place(shared_down), sw = place(shared_scale), unit = here(l.shared_unit), largest = here(l.shared_peak), gated = here(l.shared_inner);
            share = here(l.share);
            shared_out = here(l.shared_out);
            e = { H, shared, T, halves.id, scale.id, sg.id, su.id, sd.id, gated.id, unit.id, largest.id, grids.id, shared_out.id };
            e.again.offs += 3 * kGrid;
            shared_marks = { unit.range(), largest.range() };
            shared_reads = { sg.range(), su.range() };
            shared_rows = { gated.range() };
            shared_sums = { sd.range() };
        }
        const auto joined = [](std::initializer_list<Range> some, std::initializer_list<const std::vector<Range>*> more) {
            std::vector<Range> all(some);
            for (const std::vector<Range>* m : more) all.insert(all.end(), m->begin(), m->end());
            return all;
        };
        // Over the tiles: the threadgroups that grid n counts, of two simdgroups.
        const auto tiled = [&](id<MTLComputeCommandEncoder> enc, std::size_t n) {
            // Two simdgroups' scales, then the gate's sums (tsg_pe_gated): 4 KB. Asked for twice that, tiles took 1 % less time on an M5 Pro.
            [enc setThreadgroupMemoryLength:8192 atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) grids.id.metal indirectBufferOffset:grids.id.offs + n * kGrid
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        // A pass is what runs at a time: its dispatches need no order among themselves.
        tsg::metal::NodeEncoder& encoder = tsg::metal::node_encoder();
        id<MTLComputeCommandEncoder> enc = half_rows ? encoder.next(dev, { picks.range() }, { counts.range() })
                                                     : encoder.next(dev, { rows.range(), picks.range() }, { halves.range(), scale.range(), counts.range() });
        if (!half_rows)
        {
            set(enc, k.halves, a, { rows.id, halves.id, scale.id });
            groups(enc, T, 256);
        }
        set(enc, k.count, a, { picks.id, counts.id });
        groups(enc, l.blocks, kBlock);
        enc = encoder.next(dev, joined({ counts.range(), halves.range(), scale.range(), (has_shared ? place(shared_scale) : scale).range() }, {}),
                           joined({ counts.range(), tiles.range(), grids.range(), share.range() }, { &shared_marks }));
        set(enc, k.tiles, a, { counts.id, tiles.id, grids.id });
        groups(enc, 1, kExperts);
        if (has_shared)
        {
            set(enc, k.share, a, { halves.id, scale.id, place(shared_scale).id, share.id, e.peak, e.unit });
            groups(enc, T, 32);
        }
        enc = encoder.next(dev, { picks.range(), counts.range() }, { order.range(), peak.range() });
        set(enc, k.sort, a, { picks.id, counts.id, order.id, peak.id });
        groups(enc, l.blocks, kBlock);
        for (std::int32_t again = 0; again < 2; ++again)   // the second time over no tiles, unless values left a half's range
        {
            Args b = a;
            b.again = again;
            enc = encoder.next(dev, joined({ halves.range(), scale.range(), wg.range(), wu.range(), tiles.range(), order.range(), grids.range() }, { &shared_reads }),
                               joined({ inner.range(), peak.range(), grids.range() }, { &shared_rows, &shared_marks }));
            set(enc, k.gated, b, { halves.id, scale.id, wg.id, wu.id, tiles.id, order.id, inner.id, peak.id, grids.id });
            tiled(enc, again != 0 ? 2 : 0);
            if (has_shared) tsg::metal::encode_shared_expert_gated(enc, e, again != 0);
        }
        enc = encoder.next(dev, joined({ inner.range(), wd.range(), tiles.range(), order.range(), peak.range(), grids.range() }, { &shared_rows, &shared_sums, &shared_marks }),
                           { products.range(), powers.range(), shared_out.range() });
        set(enc, k.down, a, { inner.id, wd.id, tiles.id, order.id, peak.id, products.id, powers.id });
        tiled(enc, 1);
        if (has_shared) tsg::metal::encode_shared_expert_down(enc, e);
        enc = encoder.next(dev, { products.range(), powers.range(), shares.range(), shared_out.range(), share.range() }, { out.range() });
        set(enc, k.sum, a, { products.id, shares.id, out.id, powers.id, shared_out.id, share.id });
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(H / 4), static_cast<NSUInteger>(T), 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(256, static_cast<NSUInteger>(H / 4)), 1, 1)];
    }
}

namespace tsg
{
bool metal_prompt_experts_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr || g_enabled.load(std::memory_order_relaxed) == 0) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return ready(s, dev);
    }
}

void metal_prompt_experts_enable(int on) { g_enabled.store(on != 0 ? 1 : 0, std::memory_order_relaxed); }

bool metal_prompt_experts_reads(const ggml_tensor* stack, MetalExperts as)
{
    switch (stack->type)
    {
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: break;
    case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_MXFP4: break;
    default: return false;
    }
    if (stack->ne[0] % ggml_blck_size(stack->type) != 0 || stack->nb[0] != ggml_type_size(stack->type)
        || stack->nb[1] != ggml_row_size(stack->type, stack->ne[0]) || stack->view_offs % 4 != 0)   // where a buffer may be bound
        return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.state <= 0) return false;
    // A graph that finds a kernel missing keeps ggml's products, where a node it had built would fail.
    const bool wide = stack->ne[0] >= kLineInputs;
    auto [known, first] = s.usable.try_emplace({ static_cast<int>(stack->type), as, wide }, false);
    if (!first) return known->second;
    @autoreleasepool
    {
        try
        {
            for (const bool lines : { false, true })
                if (wide || !lines) (void) products_kernel(s, stack->type, as, lines);
            known->second = true;
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: experts of this format run on ggml-metal's kernels.\n", kWho, e.what());
        }
    }
    return known->second;
}

bool metal_int8_experts_takes(const ggml_tensor* up, const ggml_tensor* down, std::int64_t rows, std::int64_t routes)
{
    const auto read = [](const ggml_tensor* w) {
        switch (w->type)
        {
        case GGML_TYPE_Q3_K: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: break;
        default: return false;
        }
        return w->ne[0] % kBlock == 0 && w->ne[1] % 32 == 0 && w->ne[3] == 1 && w->nb[0] == ggml_type_size(w->type) && w->nb[1] == ggml_row_size(w->type, w->ne[0]) && w->view_offs % 4 == 0;
    };
    if (!read(up) || !read(down) || up->ne[0] > 4 * 256 || up->ne[2] > static_cast<std::int64_t>(kExperts)
        || rows * routes < std::max(int8_entries(up->type), int8_entries(down->type)) * up->ne[2])
        return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.state <= 0) return false;
    auto [known, first] = s.int8_usable.try_emplace({ static_cast<int>(up->type), static_cast<int>(down->type) }, false);
    if (!first) return known->second;
    @autoreleasepool
    {
        try
        {
            (void) int8_pipeline(s, 0, "tsg_ie_round", 256);
            (void) int8_pipeline(s, 0, "tsg_ie_bundles", kExperts);
            (void) int8_pipeline(s, up->type, "tsg_ie_up", kInt8Threads);
            (void) int8_pipeline(s, down->type, "tsg_ie_down", kInt8Threads);
            known->second = true;
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] INT8: %s; experts of these formats run in halves.\n", kWho, e.what());
        }
    }
    return known->second;
}

std::int64_t metal_int8_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes, std::int64_t experts)
{
    const std::int64_t row = width * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(Int8Layout(width, inner, rows, routes, experts).bytes) + row - 1) / row - rows;
}

bool metal_prompt_experts_shares(int type, std::int64_t width, std::int64_t inner) { return metal::shared_expert_takes(type, width, inner); }

std::int64_t metal_prompt_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes, std::int64_t experts, std::int64_t shared)
{
    const std::int64_t row = width * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(Layout(width, inner, rows, routes, experts, shared).bytes) + row - 1) / row - rows;
}

bool metal_prompt_experts_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* d = metal::own_desc(node);
        if (dev == nullptr || d == nullptr || d->kind != TSG_GRAPH_PROMPT_EXPERTS) throw std::runtime_error("not its node");
        @autoreleasepool
        {
            if (!ready(s, dev)) throw std::runtime_error("the kernels are not available");
            if (d->i2 != 0) run_int8(s, dev, node, *d);
            else run(s, dev, node, *d);
            metal::node_encoder().encoded();
            s.nodes.fetch_add(1, std::memory_order_relaxed);
            if (d->i2 != 0) s.int8_nodes.fetch_add(1, std::memory_order_relaxed);
            if (wait) metal::node_encoder().wait();
        }
        return !(wait && metal::node_encoder().failed());
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string(kWho) + ": " + e.what());
        std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
        return false;
    }
}

long long metal_prompt_experts_count() { return state().nodes.load(std::memory_order_relaxed); }
long long metal_int8_experts_count() { return state().int8_nodes.load(std::memory_order_relaxed); }
} // namespace tsg
