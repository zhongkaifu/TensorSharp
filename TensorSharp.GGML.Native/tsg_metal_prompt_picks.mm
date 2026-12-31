// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_prompt_picks.h; the kernels are tsm/kernels/tsg_prompt_picks.metal.
#include "tsg_metal_prompt_picks.h"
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
#include <vector>

#include "tsg_prompt_picks_source.inc"

namespace
{
    constexpr const char* kWho = "prompt picks";
    constexpr const char* kOtherwise = "a prompt's index is scored by ggml-metal's kernels";
    constexpr const char* kStep = "tsg_prompt_picks_step";
    constexpr NSUInteger kLanes = 32, kScoreThreads = 128, kTopThreads = 256, kPackThreads = 256;
    constexpr std::int64_t kTile = 64;              // rows and pools of a threadgroup of the scores
    constexpr std::int64_t kDimensions = 128, kMostHeads = 32;
    constexpr std::int64_t kMostHeld = 1024;        // picks: half of what tsg_prompt_picks_top has room for, as a sample of a row's scores aims in between. From there on tsg_prompt_picks_many
    constexpr std::int64_t kMostPicks = 65536;
    constexpr std::int64_t kStepRows = 16;          // up to so many rows are scored one by one, from the operands where they stand
    constexpr std::int64_t kStepPools = 128;        // of a simdgroup then
    constexpr std::int64_t kStepVectors = 16;       // heads of its rows together
    // Of scores at a time, those that are picked from beside the next ones: as fast as any size from 6 to 48 MiB on an M5 Pro.
    constexpr std::size_t kPartBytes = std::size_t(12) << 20;
    constexpr std::size_t kLine = 128;
    constexpr NSUInteger kTopBytes[] = { 2048 * 4, 2048 * 4, 2048 * 4, 16 * 4, 4 * 4 }, kManyBytes[] = { 2048 * 4, 16 * 4, 4 * 4 };

    // tsg_prompt_picks.metal's argument block, byte for byte.
    struct Args
    {
        std::uint32_t rows, pools, top, first, stride, q_row, q_head, w_row, k_row, m_row;
        std::int32_t start;
        std::uint32_t cells;
    };

    std::size_t lines(std::size_t bytes) { return (bytes + kLine - 1) / kLine * kLine; }
    std::int64_t tiles(std::int64_t n) { return (n + kTile - 1) / kTile * kTile; }
    std::int64_t pools_of(const tsg::MetalPromptPicks& p) { return p.rows != nullptr ? p.rows->ne[0] : p.keys->ne[2]; }
    bool few(const tsg::MetalPromptPicks& p) { return p.q->ne[2] <= kStepRows; }
    // Rows of a step that share a reading of the keys.
    std::int64_t together(const tsg::MetalPromptPicks& p) { return few(p) ? std::clamp<std::int64_t>(kStepVectors / p.q->ne[1], 1, p.q->ne[2]) : 1; }

    // The node's memory behind its picks, a whole line each.
    struct Layout
    {
        std::int64_t rows, pools, part;               // whole tiles of the step's rows (few: just those) and pools; rows whose scores are kept at a time
        std::size_t queries, keys, signs, scores;     // bytes; `scores` those of a part
        int parts;                                    // that take turns
        explicit Layout(const tsg::MetalPromptPicks& p)
            : rows(few(p) ? p.q->ne[2] : tiles(p.q->ne[2])), pools(tiles(pools_of(p)))
        {
            const std::size_t row = static_cast<std::size_t>(pools) * sizeof(float);
            if (few(p))
            {
                part = rows;
                queries = keys = signs = 0;
                scores = static_cast<std::size_t>(rows) * row;
                parts = 1;
                return;
            }
            part = std::clamp(static_cast<std::int64_t>(kPartBytes / row) / kTile * kTile, kTile, rows);
            queries = lines(static_cast<std::size_t>(rows * p.q->ne[1] * p.q->ne[0]) * sizeof(std::uint16_t));
            keys = lines(static_cast<std::size_t>(pools * p.q->ne[0]) * sizeof(std::uint16_t));
            signs = lines(static_cast<std::size_t>(rows) * sizeof(std::uint32_t));
            scores = static_cast<std::size_t>(part) * row;
            parts = part < rows ? 2 : 1;
        }
        std::size_t bytes() const { return queries + keys + signs + static_cast<std::size_t>(parts) * scores; }
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        std::map<std::tuple<std::string, int, bool, bool, bool, int>, id<MTLComputePipelineState>> pipelines;
        int ready = 0;            // 0 untried, 1 the kernels run on `device`, -1 they do not
        bool withdrawn = false;   // one that a node asked for cannot be made there: graphs built from then on have ggml's ops
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    // Under s.mu.
    id<MTLComputePipelineState> pipeline(State& s, const char* name, const tsg::MetalPromptPicks& p, bool masked, NSUInteger threads)
    {
        const std::uint16_t heads = static_cast<std::uint16_t>(p.q->ne[1]), rows = std::string(name) == kStep ? static_cast<std::uint16_t>(together(p)) : 1;
        const bool listed = p.rows != nullptr, wide = p.keys->type == GGML_TYPE_F32;
        const auto key = std::make_tuple(std::string(name), static_cast<int>(heads), masked, listed, wide, static_cast<int>(rows));
        if (auto it = s.pipelines.find(key); it != s.pipelines.end()) return it->second;
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&heads type:MTLDataTypeUShort atIndex:0];
        [constants setConstantValue:&masked type:MTLDataTypeBool atIndex:1];
        [constants setConstantValue:&listed type:MTLDataTypeBool atIndex:2];
        [constants setConstantValue:&wide type:MTLDataTypeBool atIndex:3];
        [constants setConstantValue:&rows type:MTLDataTypeUShort atIndex:4];
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:constants error:&error];
        id<MTLComputePipelineState> made = f != nil ? [s.device newComputePipelineStateWithFunction:f error:&error] : nil;
        s.withdrawn = made == nil || made.maxTotalThreadsPerThreadgroup < threads || made.threadExecutionWidth != kLanes;
        if (made == nil) throw std::runtime_error(std::string(name) + ": " + (error ? error.localizedDescription.UTF8String : "no such kernel"));
        if (s.withdrawn) throw std::runtime_error(std::string(name) + " has no room for its simdgroups here");
        return s.pipelines[key] = made;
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
            // Infinities of a mask and NaNs of the scores are told apart from other values.
            if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
            else throw std::runtime_error("the system is too old");
            NSError* error = nil;
            s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgPromptPicksSource] options:options error:&error];
            if (s.library == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
            // Those of Qwen4's index, made now: a device without room for them keeps ggml's ops from its first graph on.
            ggml_tensor q{}, keys{}, rows{};
            q.ne[1] = 4;
            q.ne[2] = kStepRows + 1;
            keys.type = GGML_TYPE_F16;
            tsg::MetalPromptPicks usual;
            usual.q = &q;
            usual.keys = &keys;
            usual.rows = &rows;
            for (const char* name : { "tsg_prompt_picks_queries", "tsg_prompt_picks_keys" }) pipeline(s, name, usual, false, kPackThreads);
            pipeline(s, "tsg_prompt_picks_score", usual, false, kScoreThreads);
            pipeline(s, "tsg_prompt_picks_top", usual, false, kTopThreads);
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: %s.\n", kWho, e.what(), kOtherwise);
            return false;
        }
        s.ready = 1;
        return true;
    }

    // Whole values from one of any dimension to the next.
    bool strided(const ggml_tensor* t, ggml_type type)
    {
        if (t == nullptr || t->type != type || t->ne[0] < 1 || t->ne[1] < 1 || t->ne[2] < 1 || t->ne[3] != 1) return false;
        const std::size_t size = ggml_type_size(type);
        return t->nb[0] == size && t->nb[1] % size == 0 && t->nb[2] % size == 0 && t->nb[1] / size <= UINT32_MAX && t->nb[2] / size <= UINT32_MAX;
    }

    std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }
    std::uint32_t step(const ggml_tensor* t, int axis) { return static_cast<std::uint32_t>(t->nb[axis] / t->nb[0]); }

    tsg::MetalPromptPicks picks_of(const ggml_tensor* node)
    {
        tsg::MetalPromptPicks p;
        p.q = node->src[0];
        p.keys = node->src[1];
        p.weights = node->src[2];
        p.mask = node->src[3];
        p.rows = node->src[4];
        p.top = node->ne[0];
        return p;
    }

    void run(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const tsg::MetalPromptPicks p = picks_of(node);
        if (!tsg::metal_prompt_picks_takes(p) || node->type != GGML_TYPE_I32 || !ggml_is_contiguous(node)
            || node->ne[1] != p.q->ne[2] + tsg::metal_prompt_picks_rows(p))
            throw std::runtime_error("picks of another shape");
        const Layout l(p);
        const std::int64_t rows = p.q->ne[2], pools = pools_of(p), heads = p.q->ne[1], dims = p.q->ne[0];
        const bool masked = d.i2 < 1 || d.i1 != 0;   // (a causal mask given by its pattern is not read)
        const auto all = [](const ggml_tensor* t) { return range_of(bytes_of(t, kWho), ggml_nbytes(t)); };

        const ggml_metal_buffer_id out = bytes_of(node, kWho);
        const std::size_t picked = static_cast<std::size_t>(p.top) * sizeof(std::int32_t);   // a row
        const auto behind = [&](std::size_t bytes) { ggml_metal_buffer_id at = out; at.offs = lines(out.offs + static_cast<std::size_t>(rows) * picked) + bytes; return at; };
        const ggml_metal_buffer_id queries = behind(0), keys = behind(l.queries), signs = behind(l.queries + l.keys);
        Args args{ u32(rows), u32(pools), u32(p.top), 0, u32(l.pools), step(p.q, 2), step(p.q, 1), step(p.weights, 1),
                   step(p.keys, p.rows != nullptr ? 1 : 2), masked ? step(p.mask, 1) : 0, d.i0, u32(std::max(d.i2, 1)) };
        const auto dispatch = [&](id<MTLComputeCommandEncoder> enc, const char* name, std::initializer_list<ggml_metal_buffer_id> buffers, NSUInteger threads)
        {
            [enc setComputePipelineState:pipeline(s, name, p, masked, threads)];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            NSUInteger at = 1;
            for (const ggml_metal_buffer_id& b : buffers) bind(enc, b, at++);
        };

        // The best of the scores of the rows from args.first on.
        const auto best = [&](const ggml_metal_buffer_id& scores, const Range& scored, std::int64_t mine)
        {
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { scored }, { range_from(out, static_cast<std::size_t>(args.first) * picked, static_cast<std::size_t>(mine) * picked) });
            const bool many = p.top > kMostHeld;
            dispatch(enc, many ? "tsg_prompt_picks_many" : "tsg_prompt_picks_top", { scores, out }, kTopThreads);
            NSUInteger at = 0;
            for (const NSUInteger bytes : many ? std::vector<NSUInteger>(std::begin(kManyBytes), std::end(kManyBytes)) : std::vector<NSUInteger>(std::begin(kTopBytes), std::end(kTopBytes)))
                [enc setThreadgroupMemoryLength:bytes atIndex:at++];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(mine), 1, 1) threadsPerThreadgroup:MTLSizeMake(kTopThreads, 1, 1)];
        };
        // What a kernel has no use for is bound to something that it has.
        const auto rows_or = [&](const ggml_metal_buffer_id& none) { return p.rows != nullptr ? bytes_of(p.rows, kWho) : none; };
        const auto mask_or = [&](const ggml_metal_buffer_id& none) { return masked ? bytes_of(p.mask, kWho) : none; };
        if (few(p))
        {
            const ggml_metal_buffer_id scores = behind(0);
            const Range scored = range_of(scores, l.scores);
            std::vector<Range> reads{ all(p.q), all(p.weights), all(p.keys) };
            if (p.rows != nullptr) reads.push_back(all(p.rows));
            if (masked) reads.push_back(all(p.mask));
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, { scored });
            dispatch(enc, kStep, { bytes_of(p.q, kWho), bytes_of(p.weights, kWho), bytes_of(p.keys, kWho), rows_or(scores), mask_or(scores), scores }, kLanes);
            const std::int64_t at_once = together(p);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((pools + kStepPools - 1) / kStepPools), static_cast<NSUInteger>((rows + at_once - 1) / at_once), 1)
                threadsPerThreadgroup:MTLSizeMake(kLanes, 1, 1)];
            best(scores, scored, rows);
            return;
        }

        // The operands as halves, side by side: 16 values a thread.
        const auto groups = [](std::int64_t across) { const NSUInteger w = static_cast<NSUInteger>(std::min<std::int64_t>(across, 32)); return MTLSizeMake(w, kPackThreads / w, 1); };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { all(p.q), all(p.weights) }, { range_of(queries, l.queries), range_of(signs, l.signs) });
        dispatch(enc, "tsg_prompt_picks_queries", { bytes_of(p.q, kWho), bytes_of(p.weights, kWho), queries, signs }, kPackThreads);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(heads * dims / 16), static_cast<NSUInteger>(l.rows), 1) threadsPerThreadgroup:groups(heads * dims / 16)];
        std::vector<Range> reads{ all(p.keys) };
        if (p.rows != nullptr) reads.push_back(all(p.rows));
        enc = node_encoder().next(dev, reads, { range_of(keys, l.keys) });
        dispatch(enc, "tsg_prompt_picks_keys", { bytes_of(p.keys, kWho), rows_or(keys), keys }, kPackThreads);
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(dims / 16), static_cast<NSUInteger>(l.pools), 1) threadsPerThreadgroup:groups(dims / 16)];

        // A part's scores beside the picks from those of the part before it.
        reads = { range_of(queries, l.queries), range_of(keys, l.keys), range_of(signs, l.signs) };
        if (masked) reads.push_back(all(p.mask));
        for (std::int64_t first = 0, turn = 0; first < rows; first += l.part, turn++)
        {
            const ggml_metal_buffer_id scores = behind(l.queries + l.keys + l.signs + static_cast<std::size_t>(turn % l.parts) * l.scores);
            const Range scored = range_of(scores, l.scores);
            args.first = u32(first);
            enc = node_encoder().next(dev, reads, { scored });
            dispatch(enc, "tsg_prompt_picks_score", { queries, keys, signs, mask_or(scores), scores }, kScoreThreads);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(l.pools / kTile), static_cast<NSUInteger>(std::min(l.part, l.rows - first) / kTile), 1)
                threadsPerThreadgroup:MTLSizeMake(kScoreThreads, 1, 1)];
            best(scores, scored, std::min(l.part, rows - first));
        }
    }
}

namespace tsg
{
bool metal_prompt_picks_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev) && !s.withdrawn; }
}

bool metal_prompt_picks_withdrawn()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.withdrawn;
}

bool metal_prompt_picks_available(ggml_backend* backend) { return metal_step_takes_part(METAL_STEP_PROMPT_PICKS) && metal_prompt_picks_runs(backend); }

MetalPromptPicks metal_prompt_picks_of(const ggml_tensor* picks)
{
    MetalPromptPicks p;
    if (picks == nullptr || picks->type != GGML_TYPE_I32) return p;
    const ggml_tensor* best = picks;
    if (best->op == GGML_OP_VIEW && best->view_offs == 0 && best->src[0] != nullptr && best->src[0]->op == GGML_OP_ARGSORT && best->nb[1] == best->src[0]->nb[1])
    {
        if (best->src[0]->op_params[0] != GGML_SORT_ORDER_DESC) return p;
        best = best->src[0];
    }
    else if (const tsg_dsv4_fused_desc* own = metal::own_desc(best); best->op != GGML_OP_TOP_K && (own == nullptr || own->kind != TSG_GRAPH_TOP_K)) return p;
    ggml_tensor* scores = best->src[0];
    if (scores == nullptr || scores->op != GGML_OP_LIGHTNING_INDEXER) return p;
    p.scores = scores;
    p.top = picks->ne[0];
    p.q = scores->src[0];
    p.keys = scores->src[1];
    p.weights = scores->src[2];
    p.mask = scores->src[3];
    // Keys gathered from a table of halves (the cache) are read there.
    const ggml_tensor* k = p.keys;
    if (k->op == GGML_OP_RESHAPE && k->src[0] != nullptr) k = k->src[0];
    if (k->op == GGML_OP_GET_ROWS && k->ne[2] == 1 && k->ne[3] == 1 && (k->src[0]->type == GGML_TYPE_F16 || k->src[0]->type == GGML_TYPE_F32))
    {
        p.keys = k->src[0];
        p.rows = k->src[1];
    }
    return p;
}

bool metal_prompt_picks_takes(const MetalPromptPicks& p)
{
    if (!strided(p.q, GGML_TYPE_F32) || !strided(p.weights, GGML_TYPE_F32) || !strided(p.mask, GGML_TYPE_F16) || p.keys == nullptr
        || !strided(p.keys, p.keys->type == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16))
        return false;
    const std::int64_t heads = p.q->ne[1], rows = p.q->ne[2];
    if (p.q->ne[0] != kDimensions || heads > kMostHeads || p.keys->ne[0] != kDimensions) return false;
    // Rows of a table, one behind the other, or the pools' own [D, 1, pools].
    if (p.rows != nullptr ? !strided(p.rows, GGML_TYPE_I32) || p.rows->ne[1] != 1 || p.rows->ne[2] != 1 || p.keys->ne[2] != 1 : p.keys->ne[1] != 1) return false;
    const std::int64_t pools = pools_of(p);
    return p.top >= 1 && p.top <= std::min(pools, kMostPicks) && std::max(rows, pools) < INT32_MAX / 2
        && p.weights->ne[0] == heads && p.weights->ne[1] >= rows && p.weights->ne[2] == 1 && p.mask->ne[0] == pools && p.mask->ne[1] >= rows && p.mask->ne[2] == 1;
}

std::int64_t metal_prompt_picks_rows(const MetalPromptPicks& p)
{
    // (It starts on a whole line of memory, wherever the node lies.)
    const std::size_t row = static_cast<std::size_t>(p.top) * sizeof(std::int32_t);
    return static_cast<std::int64_t>((Layout(p).bytes() + kLine + row - 1) / row);
}

bool metal_prompt_picks_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (dev == nullptr || desc == nullptr || desc->kind != TSG_GRAPH_PROMPT_PICKS) throw std::runtime_error("not one of its nodes");
        @autoreleasepool
        {
            if (!ready(s, dev)) throw std::runtime_error("the kernels are not available");
            run(s, dev, node, *desc);
            metal::node_encoder().encoded();
            s.nodes.fetch_add(1, std::memory_order_relaxed);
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

std::int64_t metal_prompt_picks_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
