// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_kq.h; the kernels are tsm/kernels/tsg_kq.metal.
#include "tsg_metal_kq.h"
#include "tsg_metal_common.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "tsg_kq_source.inc"

namespace
{
    constexpr const char* kWho = "routed experts";
    constexpr std::int64_t kMaxRows = 16, kMaxPairs = 128;
    constexpr int kSimdgroups = 2;   // a threadgroup

    // tsg_kq.metal's argument block and plan entry, byte for byte.
    struct Args
    {
        std::int32_t M, N, K, routes, ld_ids, x_routes, ld_xr, ld_xm, ld_yr, ld_ym, row_bytes, experts;
        std::uint64_t expert_bytes;
    };
    struct Plan
    {
        std::int32_t count, pair[2], expert;
    };
    static_assert(sizeof(Args) == 56 && sizeof(Plan) == 16, "tsg_kq.metal's blocks");

    // The bytes of a buffer that a dispatch reads or writes.
    struct Range { void* buffer; std::size_t begin, end; };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        // The step's sharing (tsg_kq_plan), and whose it is: a layer's gate, up and down products pick by the same ids.
        id<MTLBuffer> plan = nil;
        const ggml_tensor* planned = nullptr;
        long planned_graph = 0;
        // The open encoder of consecutive products, in the graph's stream (tsg_metal_stream.h) or a command buffer of its own
        // (open), the products it holds, and what they read and write since its last barrier: a dispatch that touches none of
        // it the other way runs beside them (a layer's gate and up products read the same rows and write their own).
        id<MTLCommandBuffer> open = nil, last = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        int encoded = 0;
        std::vector<Range> reads, writes;
        std::atomic<bool> failed{false};
        std::atomic<std::int64_t> products{0};
    };
    State& state() { static State s; return s; }

    std::atomic<int> g_mode{-1};   // -1: TS_METAL_MOE_GROUPED, or the GPU's default
    int mode_for(int gpu_family)
    {
        const int m = g_mode.load(std::memory_order_acquire);
        if (m >= 0) return m;
        static const int env = [] {
            const char* e = std::getenv("TS_METAL_MOE_GROUPED");
            return e == nullptr || e[0] == '\0' ? -1 : e[0] == '0' ? 0 : 1;
        }();
#if TARGET_OS_OSX
        return env >= 0 ? env : gpu_family >= 10 ? 1 : 0;   // Apple10: the M5's GPU cores (measured on an M5 Pro)
#else
        (void) gpu_family;   // an iPhone's A19 has the same cores and was not measured
        return env >= 0 ? env : 0;
#endif
    }

    // Under s.mu. The kernels follow ggml-metal's expression by expression, compiled with its options.
    bool library_ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.plan = nil;
        s.planned = nullptr;
        NSError* error = nil;
        s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgKqSource] options:tsg::metal::ggml_options(dev) error:&error];
        if (s.library != nil) s.plan = [device newBufferWithLength:kMaxPairs * sizeof(Plan) options:MTLResourceStorageModePrivate];
        s.library_state = s.plan != nil ? 1 : -1;
        if (s.library_state < 0)
            std::fprintf(stderr, "[%s] TensorSharp's Metal kernels do not compile here (%s): a step's experts run as ggml's.\n", kWho,
                         error ? error.localizedDescription.UTF8String : "no memory");
        return s.library_state > 0;
    }

    id<MTLComputePipelineState> pipeline(State& s, const std::string& name)
    {
        auto it = s.pipelines.find(name);
        if (it != s.pipelines.end()) return it->second;
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (f == nil) throw std::runtime_error(std::string(kWho) + ": no kernel " + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil) throw std::runtime_error(std::string(kWho) + ": pipeline " + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    Range range_of(const ggml_metal_buffer_id& id, std::size_t bytes) { return { id.metal, id.offs, id.offs + bytes }; }

    // Under s.mu.
    void submit(State& s)
    {
        if (s.encoder == nil) return;
        [s.encoder endEncoding];
        s.encoder = nil;
        if (s.open == nil)
        {
            tsg::metal_stream_encoded(s.encoded);
            return;
        }
        State* sp = &s;
        [s.open addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError)
            {
                std::fprintf(stderr, "[%s] a command buffer failed: %s\n", kWho, done.error ? done.error.localizedDescription.UTF8String : "?");
                sp->failed.store(true, std::memory_order_release);
            }
        }];
        [s.open commit];
        s.last = s.open;
        s.open = nil;
    }

    // Under s.mu: the encoder for a dispatch that reads and writes these ranges, behind the ones it depends on.
    id<MTLComputeCommandEncoder> encoder(State& s, ggml_metal_device_t dev, std::initializer_list<Range> reads, const Range& write)
    {
        auto overlaps = [](const std::vector<Range>& ranges, const Range& r) {
            return std::any_of(ranges.begin(), ranges.end(), [&](const Range& o) { return o.buffer == r.buffer && o.begin < r.end && r.begin < o.end; });
        };
        if (s.encoder == nil)
        {
            id<MTLCommandBuffer> shared = (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
            if (shared == nil) s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
            s.encoder = [(shared != nil ? shared : s.open) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            s.encoded = 0;
            s.reads.clear();
            s.writes.clear();
        }
        else if (overlaps(s.writes, write) || overlaps(s.reads, write)
                 || std::any_of(reads.begin(), reads.end(), [&](const Range& r) { return overlaps(s.writes, r); }))
        {
            [s.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            s.reads.clear();
            s.writes.clear();
        }
        s.reads.insert(s.reads.end(), reads.begin(), reads.end());
        s.writes.push_back(write);
        return s.encoder;
    }

    // The kernel of a stack's type and columns, the weight rows a simdgroup computes; null where there is none.
    struct Kernel { const char* name; int rows; };
    Kernel kernel_of(int type, std::int64_t K)
    {
        switch (type)
        {
        case GGML_TYPE_Q5_K: return K <= 512 ? Kernel{ "tsg_kq_q5_k_narrow", 4 } : Kernel{ "tsg_kq_q5_k", 2 };
        case GGML_TYPE_Q6_K: return { "tsg_kq_q6_k", 4 };
        default: return { nullptr, 0 };
        }
    }

    // TS_METAL_MOE_GROUPED_STATS=1 (a diagnostic): how many distinct experts a step's pairs pick, by rows of the step.
    // It waits for the graph's work before every experts product to read the ids, so the step is slow under it.
    bool sharing_stats()
    {
        static const bool on = [] { const char* e = std::getenv("TS_METAL_MOE_GROUPED_STATS"); return e != nullptr && e[0] == '1'; }();
        return on;
    }

    // Under s.mu, after the product was encoded.
    void note_sharing(State& s, const ggml_metal_buffer_id& ids, const Args& a)
    {
        static std::map<int, std::array<long long, 3>> by_rows;   // rows -> products, pairs, distinct experts
        static long long seen = 0;
        submit(s);
        if (tsg::metal_stream_active()) tsg::metal_stream_submit(/*wait =*/ true);
        else if (s.last != nil) [s.last waitUntilCompleted];
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>) ids.metal;
        if (buffer.contents == nullptr) return;
        const auto* v = reinterpret_cast<const std::int32_t*>(static_cast<const char*>(buffer.contents) + ids.offs);
        std::vector<std::int32_t> picked;
        for (int m = 0; m < a.M; m++)
            for (int r = 0; r < a.routes; r++) picked.push_back(v[m * a.ld_ids + r]);
        std::sort(picked.begin(), picked.end());
        const long long distinct = std::unique(picked.begin(), picked.end()) - picked.begin();
        auto& row = by_rows[a.M];
        row[0]++;
        row[1] += static_cast<long long>(a.M) * a.routes;
        row[2] += distinct;
        if (++seen % 512 == 0)
            for (const auto& [rows, t] : by_rows)
                std::fprintf(stderr, "[%s] sharing: rows %d products %lld pairs %lld distinct %lld\n", kWho, rows, t[0], t[1], t[2]);
    }
}

namespace tsg
{
void metal_kq_set_mode(int m) { g_mode.store(m >= 0 && m <= 2 ? m : -1, std::memory_order_release); }

int metal_kq_mode() { return g_mode.load(std::memory_order_acquire); }

bool metal_kq_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr || mode_for(ggml_metal_device_get_props(dev)->gpu_family) == 0) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return library_ready(s, dev); }
}

bool metal_kq_takes_experts(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t routes, std::int64_t rows)
{
    const std::int64_t block_bytes = type == GGML_TYPE_Q5_K ? 176 : type == GGML_TYPE_Q6_K ? 210 : 0;
    // The kernels hold rows, columns and a row's bytes in int32, and find an expert's pairs among at most 128.
    if (block_bytes == 0 || K < 256 || K % 256 != 0 || K >= (std::int64_t(1) << 24) || N < 1 || N >= (std::int64_t(1) << 30)
        || row_bytes != K / 256 * block_bytes || routes < 1 || rows < 1 || rows > kMaxRows || routes * rows > kMaxPairs)
        return false;
    if (g_mode.load(std::memory_order_acquire) == 2) return true;
    if (type == GGML_TYPE_Q5_K) return K <= 512 || rows >= 5;
    return K <= 512 && rows >= 3;
}

bool metal_kq_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* d = metal::own_desc(node);
        const ggml_tensor *w = node->src[0], *x = node->src[1], *ids = node->src[2];
        if (dev == nullptr || d == nullptr || d->kind != TSG_GRAPH_KQ_EXPERTS || w == nullptr || x == nullptr || ids == nullptr)
            throw std::runtime_error(std::string(kWho) + ": not a product of experts");
        const std::int64_t K = w->ne[0], N = w->ne[1], M = ids->ne[1], routes = ids->ne[0];
        const Kernel kernel = kernel_of(w->type, K);
        if (kernel.name == nullptr || w->ne[3] != 1 || routes * M > kMaxPairs || M > kMaxRows || x->type != GGML_TYPE_F32 || x->ne[0] != K
            || (x->ne[1] != 1 && x->ne[1] != routes) || x->ne[2] != M || x->ne[3] != 1 || x->nb[0] != sizeof(float)
            || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(std::int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1
            || node->type != GGML_TYPE_F32 || node->ne[0] != N || node->ne[1] != routes || node->ne[2] != M || !ggml_is_contiguous(node))
            throw std::runtime_error(std::string(kWho) + ": a product of another shape");
        @autoreleasepool
        {
            if (!library_ready(s, dev)) throw std::runtime_error(std::string(kWho) + ": the kernels are not available");
            const ggml_metal_buffer_id x_id = metal::bytes_of(x, kWho), w_id = metal::bytes_of(w, kWho), y_id = metal::bytes_of(node, kWho),
                                       ids_id = metal::bytes_of(ids, kWho);
            const Range x_range = range_of(x_id, ggml_nbytes(x)), y_range = range_of(y_id, ggml_nbytes(node)), ids_range = range_of(ids_id, ggml_nbytes(ids)),
                        plan_range{ (__bridge void*) s.plan, 0, s.plan.length };
            const Args a{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                          static_cast<std::int32_t>(routes), static_cast<std::int32_t>(ids->nb[1] / sizeof(std::int32_t)),
                          static_cast<std::int32_t>(x->ne[1]), static_cast<std::int32_t>(x->nb[1] / sizeof(float)),
                          static_cast<std::int32_t>(x->nb[2] / sizeof(float)), static_cast<std::int32_t>(node->nb[1] / sizeof(float)),
                          static_cast<std::int32_t>(node->nb[2] / sizeof(float)), static_cast<std::int32_t>(w->nb[1]),
                          static_cast<std::int32_t>(w->ne[2]), static_cast<std::uint64_t>(w->nb[2]) };
            const NSUInteger pairs = static_cast<NSUInteger>(M * routes);
            const long graph = metal_stream_graph();
            if (M > 1 && (graph == 0 || s.planned != ids || s.planned_graph != graph))
            {
                id<MTLComputeCommandEncoder> enc = encoder(s, dev, { ids_range }, plan_range);
                [enc setComputePipelineState:pipeline(s, "tsg_kq_plan")];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                metal::bind(enc, ids_id, 1);
                [enc setBuffer:s.plan offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                s.planned = ids;
                s.planned_graph = graph;
            }
            id<MTLComputeCommandEncoder> enc = encoder(s, dev, { x_range, ids_range, plan_range, range_of(w_id, ggml_nbytes(w)) }, y_range);
            [enc setComputePipelineState:pipeline(s, kernel.name)];
            metal::bind(enc, x_id, 0);
            metal::bind(enc, w_id, 1);
            metal::bind(enc, y_id, 2);
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:s.plan offset:0 atIndex:4];
            metal::bind(enc, ids_id, 5);
            const std::int64_t tile = kernel.rows * kSimdgroups;
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N + tile - 1) / tile), pairs, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * kSimdgroups, 1, 1)];
            s.encoded++;
            if (sharing_stats()) note_sharing(s, ids_id, a);
            s.products.fetch_add(1, std::memory_order_relaxed);
            if (wait)
            {
                submit(s);
                if (metal_stream_active()) metal_stream_submit(/*wait =*/ true);
                else if (s.last != nil) [s.last waitUntilCompleted];
            }
        }
        return !(wait && s.failed.load(std::memory_order_acquire));
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
        return false;
    }
}

void metal_kq_flush()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { submit(s); }
}

bool metal_kq_finish()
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

std::int64_t metal_kq_products() { return state().products.load(std::memory_order_relaxed); }
} // namespace tsg
