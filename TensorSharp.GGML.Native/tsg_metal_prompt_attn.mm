// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_prompt_attn.h; the kernels are tsm/kernels/tsg_prompt_attn.metal.
#include "tsg_metal_prompt_attn.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include "tsg_prompt_attn_source.inc"

namespace
{
    constexpr const char* kWho = "prompt attention";
    constexpr const char* kOtherwise = "a prompt's attention runs on ggml-metal's kernels";
    constexpr NSUInteger kLanes = 32, kListThreads = 256;
    constexpr std::int64_t kFusedRows = 32;          // of a threadgroup: rows of the step by query heads of a key/value head
    constexpr std::int64_t kMostDimensions = 256;    // of a head: a simdgroup takes 32, and has 3,200 bytes of a threadgroup's 32 KB
    constexpr std::uint32_t kListBlocks = 7168;      // blocks of cells a pass of the lists' kernel, a word each
    constexpr std::size_t kLine = 128;

    // tsg_prompt_attn.metal's argument blocks, byte for byte.
    struct Args
    {
        std::uint32_t rows, heads, share, width;
        std::int32_t start, floor;
        std::uint32_t cells, k_row, k_head, v_row, v_head, q_row, q_head;
        float scale;
    };
    struct ListArgs
    {
        std::uint32_t rows, cells, width, blocks, top, pools, pool_cells, extras, pick_row, score_row, pool_row, extra_row;
        std::int32_t start, floor;
    };

    // What an attention is to the kernels, by its shape.
    struct Shape
    {
        std::int64_t runs, heads, rows, tiles;       // simdgroups a threadgroup; fused rows of a row; rows a tile; tiles
        std::int64_t width = 0;                      // the entries a tile's list has room for: 0 without picks
        explicit Shape(const tsg::MetalPromptAttention& a)
        {
            const std::int64_t share = a.q->ne[2] / a.k->ne[2];
            runs = a.q->ne[0] / 32;
            heads = a.picks != nullptr ? 4 : 1;      // (an entry has room for the cells of 8 rows)
            while (heads < share) heads *= 2;
            rows = kFusedRows / heads;
            tiles = (a.q->ne[1] + rows - 1) / rows;
            if (a.picks == nullptr) return;
            const std::int64_t row = a.picks->ne[0] * (a.pools != nullptr ? a.pools->ne[0] : 1) + (a.extras != nullptr ? a.extras->ne[0] : 0);
            width = std::min((a.k->ne[1] + 3) / 4, rows * row);
        }
        std::size_t list_bytes() const { return static_cast<std::size_t>(tiles * width) * 2 * sizeof(std::uint32_t); }
        std::size_t count_bytes() const { return static_cast<std::size_t>(tiles) * sizeof(std::uint32_t); }
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        std::map<std::tuple<std::string, int, int, bool, bool>, id<MTLComputePipelineState>> pipelines;
        int ready = 0;   // 0 untried, 1 the kernels run on `device`, -1 they do not
        bool withdrawn = false;   // one that a node asked for cannot be made there: graphs built from then on have ggml's ops
        std::atomic<std::int64_t> nodes{0}, chosen{0};
    };
    State& state() { static State s; return s; }

    // Under s.mu.
    id<MTLComputePipelineState> pipeline(State& s, const char* name, const Shape& shape, bool listed, bool masked, NSUInteger threads)
    {
        const auto key = std::make_tuple(std::string(name), static_cast<int>(shape.runs), static_cast<int>(shape.heads), listed, masked);
        if (auto it = s.pipelines.find(key); it != s.pipelines.end()) return it->second;
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        const std::uint16_t runs = static_cast<std::uint16_t>(shape.runs), heads = static_cast<std::uint16_t>(shape.heads);
        [constants setConstantValue:&runs type:MTLDataTypeUShort atIndex:0];
        [constants setConstantValue:&heads type:MTLDataTypeUShort atIndex:1];
        [constants setConstantValue:&listed type:MTLDataTypeBool atIndex:2];
        [constants setConstantValue:&masked type:MTLDataTypeBool atIndex:3];
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:constants error:&error];
        id<MTLComputePipelineState> p = f != nil ? [s.device newComputePipelineStateWithFunction:f error:&error] : nil;
        s.withdrawn = p == nil || p.maxTotalThreadsPerThreadgroup < threads || p.threadExecutionWidth != kLanes;
        if (p == nil) throw std::runtime_error(std::string(name) + ": " + (error ? error.localizedDescription.UTF8String : "no such kernel"));
        if (s.withdrawn) throw std::runtime_error(std::string(name) + " has no room for its simdgroups here");
        return s.pipelines[key] = p;
    }

    // Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.ready != 0 && s.device == device) return s.ready > 0;
        s.device = device;
        s.library = nil;
        s.pipelines.clear();
        s.ready = -1;
        if (!ggml_metal_device_get_props(dev)->has_tensor) return false;
        try
        {
            MTLCompileOptions* options = tsg::metal::ggml_options(dev);
            // Infinities and NaNs of a mask and of the picks' scores are told apart from other values.
            if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
            else throw std::runtime_error("the system is too old");
            NSError* error = nil;
            s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgPromptAttnSource] options:options error:&error];
            if (s.library == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
            tsg::MetalPromptAttention any;
            ggml_tensor q{}, k{};
            q.ne[0] = kMostDimensions;
            q.ne[1] = q.ne[2] = k.ne[1] = k.ne[2] = 1;
            any.q = &q;
            any.k = &k;
            if (!tsg::metal::probe_passes(dev, pipeline(s, "tsg_prompt_attn_layout", Shape(any), false, false, kLanes)))
                throw std::runtime_error("this GPU keeps a cooperative matrix's elements elsewhere");
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: %s.\n", kWho, e.what(), kOtherwise);
            return false;
        }
        s.ready = 1;
        return true;
    }

    // Whole values from one row to the next, and from one head to the next.
    bool strided(const ggml_tensor* t, ggml_type type)
    {
        if (t == nullptr || t->type != type || t->ne[0] < 1 || t->ne[1] < 1 || t->ne[2] < 1 || t->ne[3] != 1) return false;
        const std::size_t size = ggml_type_size(type);
        return t->nb[0] == size && t->nb[1] % size == 0 && t->nb[2] % size == 0 && t->nb[1] / size <= UINT32_MAX && t->nb[2] / size <= UINT32_MAX;
    }
    bool table(const ggml_tensor* t, ggml_type type)   // rows of values, one after the other
    {
        return strided(t, type) && t->ne[2] == 1 && t->ne[0] <= INT32_MAX && t->nb[1] / t->nb[0] >= static_cast<std::size_t>(t->ne[0]);
    }

    std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }
    std::uint32_t step(const ggml_tensor* t, int axis) { return t == nullptr ? 0 : static_cast<std::uint32_t>(t->nb[axis] / t->nb[0]); }
    std::size_t result_bytes(const tsg::MetalPromptAttention& a) { return static_cast<std::size_t>(a.q->ne[0] * a.q->ne[1] * a.q->ne[2]) * sizeof(float); }
    std::size_t lines(std::size_t bytes) { return (bytes + kLine - 1) / kLine * kLine; }

    // The attention of a node: its operands stand in the order of the struct's fields, those that are there.
    tsg::MetalPromptAttention attention_of(const ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        tsg::MetalPromptAttention a;
        a.q = node->src[0];
        a.k = node->src[1];
        a.v = node->src[2];
        a.mask = node->src[3];
        int at = 4;
        ggml_tensor** chosen[] = { &a.picks, &a.scores, &a.pools, &a.extras };
        for (int i = 0; i < 4; i++)
            if ((d.i3 >> i & 1) != 0) *chosen[i] = node->src[at++];
        return a;
    }

    void run(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const tsg::MetalPromptAttention a = attention_of(node, d);
        if (!tsg::metal_prompt_attention_takes(a) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[0] != a.q->ne[0]
            || node->ne[1] != a.q->ne[2] || node->ne[2] != a.q->ne[1] + tsg::metal_prompt_attention_rows(a))
            throw std::runtime_error("an attention of another shape");
        const Shape shape(a);
        const std::int64_t rows = a.q->ne[1], heads = a.q->ne[2], cells = a.k->ne[1], kv_heads = a.k->ne[2];
        const bool listed = a.picks != nullptr, masked = d.i2 != 1;   // (a causal mask given by its pattern is not read)
        const auto all = [](const ggml_tensor* t) { return range_of(bytes_of(t, kWho), ggml_nbytes(t)); };

        const ggml_metal_buffer_id out = bytes_of(node, kWho), queries = bytes_of(a.q, kWho), mask = masked ? bytes_of(a.mask, kWho) : queries;
        ggml_metal_buffer_id lists = out, counts = out;
        if (listed)
        {
            lists.offs += lines(out.offs + result_bytes(a)) - out.offs;
            counts.offs = lists.offs + lines(shape.list_bytes());
            const auto bytes_or = [&](const ggml_tensor* t) { return bytes_of(t != nullptr ? t : a.picks, kWho); };
            const std::uint32_t blocks = std::min(kListBlocks, u32((cells + 3) / 4));
            const ListArgs args{ u32(rows), u32(cells), u32(shape.width), blocks, u32(a.picks->ne[0]),
                                 u32(a.pools != nullptr ? a.pools->ne[1] : a.scores != nullptr ? a.scores->ne[0] : cells),
                                 a.pools != nullptr ? u32(a.pools->ne[0]) : 0, a.extras != nullptr ? u32(a.extras->ne[0]) : 0,
                                 step(a.picks, 1), step(a.scores, 1), step(a.pools, 1), step(a.extras, 1), d.i0, d.i1 };
            std::vector<Range> reads{ all(a.picks) };
            for (const ggml_tensor* t : { a.scores, a.pools, a.extras, masked ? a.mask : nullptr })
                if (t != nullptr) reads.push_back(all(t));
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, { range_of(lists, shape.list_bytes()), range_of(counts, shape.count_bytes()) });
            [enc setComputePipelineState:pipeline(s, "tsg_prompt_attn_list", shape, true, masked, kListThreads)];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            bind(enc, bytes_of(a.picks, kWho), 1);
            bind(enc, bytes_or(a.scores), 2);
            bind(enc, bytes_or(a.pools), 3);
            bind(enc, bytes_or(a.extras), 4);
            bind(enc, bytes_or(masked ? a.mask : nullptr), 5);
            bind(enc, lists, 6);
            bind(enc, counts, 7);
            [enc setThreadgroupMemoryLength:(blocks + 3) / 4 * 16 atIndex:0];
            [enc setThreadgroupMemoryLength:kListThreads / kLanes * sizeof(std::uint32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(shape.tiles), 1, 1) threadsPerThreadgroup:MTLSizeMake(kListThreads, 1, 1)];
        }

        const Args args{ u32(rows), u32(heads), u32(heads / kv_heads), u32(shape.width), d.i0, d.i1, u32(cells),
                         step(a.k, 1), step(a.k, 2), step(a.v, 1), step(a.v, 2), step(a.q, 1), step(a.q, 2), d.f0 };
        std::vector<Range> reads{ all(a.q), all(a.k), all(a.v) };
        if (listed) reads.insert(reads.end(), { range_of(lists, shape.list_bytes()), range_of(counts, shape.count_bytes()) });
        if (masked) reads.push_back(all(a.mask));
        const NSUInteger threads = kLanes * static_cast<NSUInteger>(shape.runs);
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, { range_of(out, result_bytes(a)) });
        [enc setComputePipelineState:pipeline(s, "tsg_prompt_attn", shape, listed, masked, threads)];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        bind(enc, queries, 1);
        bind(enc, bytes_of(a.k, kWho), 2);
        bind(enc, bytes_of(a.v, kWho), 3);
        bind(enc, lists, 4);
        bind(enc, counts, 5);
        bind(enc, mask, 6);
        bind(enc, out, 7);
        [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(shape.runs) * (2048 + 1024 + 128) atIndex:0];   // queries, weights, best scores
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(shape.tiles), static_cast<NSUInteger>(kv_heads), 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
}

namespace tsg
{
bool metal_prompt_attention_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev) && !s.withdrawn; }
}

bool metal_prompt_attention_withdrawn()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.withdrawn;
}

bool metal_prompt_attention_available(ggml_backend* backend) { return metal_step_takes_part(METAL_STEP_PROMPT_ATTENTION) && metal_prompt_attention_runs(backend); }

MetalPromptAttention metal_prompt_attention_of(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask)
{
    if (mask == nullptr || mask->op != GGML_OP_TOP_K_MASK) return { q, k, v, mask };
    return { q, k, v, mask->src[0], mask->src[1], mask->src[2], mask->src[3], mask->src[4] };
}

bool metal_prompt_attention_takes(const MetalPromptAttention& a)
{
    if (!strided(a.q, GGML_TYPE_F32) || !strided(a.k, GGML_TYPE_F16) || !strided(a.v, GGML_TYPE_F16) || !ggml_are_same_shape(a.k, a.v)) return false;
    const std::int64_t D = a.q->ne[0], rows = a.q->ne[1], heads = a.q->ne[2], cells = a.k->ne[1], kv_heads = a.k->ne[2];
    if (D % 64 != 0 || D > kMostDimensions || a.k->ne[0] != D || heads % kv_heads != 0 || heads / kv_heads > (a.picks != nullptr ? 16 : 32)
        || std::max(rows, cells) >= INT32_MAX / 2)
        return false;
    if (!table(a.mask, GGML_TYPE_F16) || !ggml_is_contiguous(a.mask) || a.mask->ne[0] != cells || a.mask->ne[1] < rows) return false;
    const auto of_rows = [&](const ggml_tensor* t, ggml_type type) { return table(t, type) && t->ne[1] >= rows; };
    return a.picks == nullptr
        || (of_rows(a.picks, GGML_TYPE_I32) && (a.scores == nullptr || of_rows(a.scores, GGML_TYPE_F32)) && (a.pools == nullptr || table(a.pools, GGML_TYPE_I32))
            && (a.extras == nullptr || of_rows(a.extras, GGML_TYPE_I32)));
}

std::int64_t metal_prompt_attention_rows(const MetalPromptAttention& a)
{
    if (a.picks == nullptr) return 0;
    // (The lists start on a whole line of memory, wherever the node lies.)
    const Shape shape(a);
    const std::size_t row = static_cast<std::size_t>(a.q->ne[0] * a.q->ne[2]) * sizeof(float);
    return static_cast<std::int64_t>((lines(shape.list_bytes()) + shape.count_bytes() + kLine + row - 1) / row);
}

bool metal_prompt_attention_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (dev == nullptr || desc == nullptr || desc->kind != TSG_GRAPH_PROMPT_ATTENTION) throw std::runtime_error("not one of its nodes");
        @autoreleasepool
        {
            if (!ready(s, dev)) throw std::runtime_error("the kernels are not available");
            run(s, dev, node, *desc);
            metal::node_encoder().encoded();
            s.nodes.fetch_add(1, std::memory_order_relaxed);
            if (attention_of(node, *desc).picks != nullptr) s.chosen.fetch_add(1, std::memory_order_relaxed);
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

std::int64_t metal_prompt_attention_nodes(bool chosen_cells)
{
    State& s = state();
    return (chosen_cells ? s.chosen : s.nodes).load(std::memory_order_relaxed);
}
} // namespace tsg
