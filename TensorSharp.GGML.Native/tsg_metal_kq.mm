// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_kq.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command queue, a
// tensor's MTLBuffer), as tsg_metal_w4a8.mm does; the kernels are tsm/kernels/tsg_kq.metal.
#include "tsg_metal_kq.h"
#include "tsg_metal_stream.h"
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
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tsg_kq_source.inc"

namespace
{
    // The rows of a step whose experts the kernels take.
    constexpr std::int64_t kMaxRows = 16;

    // tsg_kq.metal's argument block, byte for byte.
    struct IdArgs
    {
        std::int32_t M, N, K, routes, ld_ids, x_routes, ld_xr, ld_xm, ld_yr, ld_ym, row_bytes, experts;
        std::uint64_t expert_bytes;
    };

    // The kind of one of TensorSharp's own graph nodes; 0 for any other node.
    int kind_of(const ggml_tensor* node)
    {
        if (node == nullptr || node->op != GGML_OP_CUSTOM) return 0;
        const auto* p = reinterpret_cast<const ggml_custom_op_params*>(node->op_params);
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(p->userdata);
        return d != nullptr && d->magic == TSG_DSV4_FUSED_MAGIC ? d->kind : 0;
    }

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        bool matrix_lanes = false;   // an 8 x 8 simdgroup matrix's elements lie in the lanes as the matrix kernel reads them
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        // The open encoder of consecutive products, in the graph's stream (tsg_metal_stream.h) or a command buffer of its own
        // (open), and the products it holds.
        id<MTLCommandBuffer> open = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        int encoded = 0;
        // What the open encoder's products read and write since its last barrier: a product that touches none of it the
        // other way runs beside them (a layer's gate and up products read the same rows and write their own).
        struct Range { void* buffer; std::size_t begin, end; };
        std::vector<Range> reads, writes;
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
        std::atomic<std::int64_t> products{0};
        bool said_running = false;
    };
    State& state() { static State s; return s; }

    // Which kernel takes a step's routed experts: 0 none (ggml's MUL_MAT_ID; the default: on Qwen4-35B-A3B the steps were
    // slower with either kernel, see tsg_metal_kq.h), 1 the matrix kernel, 2 the per-row kernel. From TS_METAL_MOE_GROUPED
    // (matrix | rows) until tsg::metal_kq_set_mode says otherwise.
    std::atomic<int> g_mode{-1};
    int mode()
    {
        int m = g_mode.load(std::memory_order_acquire);
        if (m >= 0) return m;
        const char* e = std::getenv("TS_METAL_MOE_GROUPED");
        m = e == nullptr ? 0 : std::strcmp(e, "matrix") == 0 ? 1 : std::strcmp(e, "rows") == 0 ? 2 : 0;
        g_mode.store(m, std::memory_order_release);
        return m;
    }

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // The kernels on this device: the source compiles and the device lays simdgroup matrices out as the matrix kernel reads
    // them. Under s.mu.
    bool library_ready(State& s, id<MTLDevice> device)
    {
        if (s.library_state != 0 && s.device == device) return s.library_state > 0;
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        MTLCompileOptions* options = [MTLCompileOptions new];
        if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
        else tsg_disable_legacy_metal_fast_math(options);
        NSError* error = nil;
        s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgKqSource] options:options error:&error];
        if (s.library == nil)
        {
            std::fprintf(stderr, "[block-quant experts] the kernels do not compile here (%s): a step's routed experts run as ggml's.\n",
                         error ? error.localizedDescription.UTF8String : "?");
            return false;
        }
        // The matrix kernel fills simdgroup matrices from registers: the lanes' elements must lie where it puts them
        // (tsg_kq_lanes multiplies two known matrices). Checked once, on a command buffer of its own.
        s.matrix_lanes = false;
        if (id<MTLFunction> f = [s.library newFunctionWithName:@"tsg_kq_lanes"])
        {
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:f error:&error];
            id<MTLBuffer> out = [device newBufferWithLength:32 * sizeof(std::int32_t) options:MTLResourceStorageModeShared];
            id<MTLCommandQueue> queue = [device newCommandQueue];
            if (p != nil && out != nil && queue != nil)
            {
                std::memset(out.contents, 0, out.length);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p];
                [enc setBuffer:out offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                const auto* ok = static_cast<const std::int32_t*>(out.contents);
                s.matrix_lanes = cb.status == MTLCommandBufferStatusCompleted && std::all_of(ok, ok + 32, [](std::int32_t v) { return v == 1; });
            }
        }
        if (!s.matrix_lanes)
        {
            std::fprintf(stderr, "[block-quant experts] this GPU lays a simdgroup matrix out another way than the kernels read it: a "
                                 "step's routed experts run as ggml's.\n");
            return false;
        }
        s.library_state = 1;
        return true;
    }

    id<MTLComputePipelineState> pipeline(State& s, const std::string& name)
    {
        auto it = s.pipelines.find(name);
        if (it != s.pipelines.end()) return it->second;
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (f == nil) throw std::runtime_error("block-quant experts: no kernel " + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error("block-quant experts: pipeline " + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    // The MTLBuffer and offset of a tensor's bytes in its ggml-metal buffer.
    ggml_metal_buffer_id tensor_id(const ggml_tensor* t)
    {
        ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        if (buffer == nullptr) throw std::runtime_error("block-quant experts: an unbound tensor");
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), t);
        if (bid.metal == nullptr) throw std::runtime_error("block-quant experts: a tensor outside every Metal buffer");
        return bid;
    }

    // The bytes of its buffer a tensor spans (a view's strides included).
    State::Range range_of(const ggml_metal_buffer_id& id, const ggml_tensor* t)
    {
        std::size_t bytes = ggml_is_quantized(t->type) ? static_cast<std::size_t>(t->ne[1]) * t->nb[1] : t->nb[0];
        for (int i = ggml_is_quantized(t->type) ? 2 : 0; i < GGML_MAX_DIMS; i++)
            bytes += static_cast<std::size_t>(std::max<std::int64_t>(t->ne[i], 1) - 1) * t->nb[i];
        return { id.metal, id.offs, id.offs + bytes };
    }

    bool overlaps(const std::vector<State::Range>& ranges, const State::Range& r)
    {
        for (const State::Range& o : ranges)
            if (o.buffer == r.buffer && o.begin < r.end && r.begin < o.end) return true;
        return false;
    }

    void bind(id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& r, int index)
    {
        [enc setBuffer:(__bridge id<MTLBuffer>) r.metal offset:r.offs atIndex:index];
    }

    void watch(State& s, id<MTLCommandBuffer> cb)
    {
        State* sp = &s;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError)
            {
                std::fprintf(stderr, "[block-quant experts] a command buffer failed: %s\n",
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

    // The format's kernel name, the columns its blocks hold and the columns of a step; null for a type without kernels.
    const char* format_of(int type, std::int64_t& block, std::int64_t& block_bytes)
    {
        switch (type)
        {
        case GGML_TYPE_Q8_0: block = 32; block_bytes = 34; return "q8_0";
        case GGML_TYPE_Q4_K: block = 256; block_bytes = 144; return "q4_k";
        case GGML_TYPE_Q5_K: block = 256; block_bytes = 176; return "q5_k";
        case GGML_TYPE_Q6_K: block = 256; block_bytes = 210; return "q6_k";
        default: return nullptr;
        }
    }

    // A weight [K, N] of a format with kernels, and rows of activations the kernels take.
    bool shape_ok(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t rows)
    {
        std::int64_t block = 0, block_bytes = 0;
        if (format_of(type, block, block_bytes) == nullptr || K <= 0 || N <= 0 || K % block != 0 || row_bytes != K / block * block_bytes)
            return false;
        // The kernels hold rows, columns and a row's bytes in int32.
        if (N >= (std::int64_t(1) << 30) || K >= (std::int64_t(1) << 24)) return false;
        // From two rows on: a one-row step's pairs pick different experts, which ggml-metal's mat-vec kernels read as fast.
        return rows >= 2 && rows <= kMaxRows;
    }

    // TS_METAL_MOE_GROUPED_STATS=1 (a diagnostic): how many distinct experts a step's pairs pick, by rows of the step.
    // It waits for the graph's work before every experts product to read the ids, so the step is slow under it.
    bool sharing_stats()
    {
        static const bool on = [] { const char* e = std::getenv("TS_METAL_MOE_GROUPED_STATS"); return e != nullptr && e[0] == '1'; }();
        return on;
    }

    // Under s.mu, after the product was encoded.
    void note_sharing(State& s, const ggml_metal_buffer_id& ids, const IdArgs& a)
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
        if (++seen % 492 == 0)   // every four steps of a 41-layer model: running totals, a line a window size
            for (const auto& [rows, t] : by_rows)
                std::fprintf(stderr, "[block-quant experts] sharing: rows %d products %lld pairs %lld distinct %lld\n", rows, t[0], t[1], t[2]);
    }

    // The simdgroups that share a tile's steps: the product's own number, from its columns alone, so that a row's sums are
    // added in one order whatever the rows of the step (a tile's steps are K / 32, or K / 16 for Q6_K).
    int simdgroups_of(std::int64_t K)
    {
        return K >= 1024 ? 4 : K >= 256 ? 2 : 1;
    }
}

namespace tsg
{
bool metal_kq_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal_device(backend);
    if (mode() == 0 || dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev));
    }
}

bool metal_kq_takes_experts(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t routes, std::int64_t rows)
{
    // The kernel finds an expert's pairs among at most 128.
    return routes >= 1 && routes * rows <= 128 && shape_ok(type, K, N, row_bytes, rows);
}

bool metal_kq_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("block-quant experts: not a Metal backend");
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        const ggml_tensor* ids = node->src[2];
        if (kind_of(node) != TSG_GRAPH_KQ_EXPERTS || w == nullptr || x == nullptr || ids == nullptr)
            throw std::runtime_error("block-quant experts: a product without its operands");
        const std::int64_t K = w->ne[0], N = w->ne[1], M = ids->ne[1], routes = ids->ne[0];
        std::int64_t block = 0, block_bytes = 0;
        const char* format = format_of(w->type, block, block_bytes);
        if (format == nullptr || !metal_kq_takes_experts(w->type, K, N, static_cast<std::int64_t>(w->nb[1]), routes, M) || w->ne[3] != 1
            || x->type != GGML_TYPE_F32 || x->ne[0] != K || (x->ne[1] != 1 && x->ne[1] != routes) || x->ne[2] != M || x->ne[3] != 1
            || x->nb[0] != sizeof(float) || ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(std::int32_t) || ids->ne[2] != 1
            || ids->ne[3] != 1 || node->type != GGML_TYPE_F32 || node->ne[0] != N || node->ne[1] != routes || node->ne[2] != M
            || !ggml_is_contiguous(node))
            throw std::runtime_error("block-quant experts: a product of another shape");
        @autoreleasepool
        {
            if (!library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev)))
                throw std::runtime_error("block-quant experts: the kernels are not available");
            const ggml_metal_buffer_id x_id = tensor_id(x), w_id = tensor_id(w), y_id = tensor_id(node), ids_id = tensor_id(ids);
            const State::Range x_range = range_of(x_id, x), w_range = range_of(w_id, w), y_range = range_of(y_id, node),
                               ids_range = range_of(ids_id, ids);
            if (s.encoder == nil)
            {
                id<MTLCommandBuffer> shared = (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
                if (shared == nil) s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
                s.encoder = [(shared != nil ? shared : s.open) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                s.encoded = 0;
                s.reads.clear();
                s.writes.clear();
            }
            else
            {
                // A product before may have written these activations (products with nothing of ggml's between them), or
                // read what this one writes: it then runs behind them.
                if (overlaps(s.writes, x_range) || overlaps(s.writes, ids_range) || overlaps(s.writes, w_range)
                    || overlaps(s.writes, y_range) || overlaps(s.reads, y_range))
                {
                    [s.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    s.reads.clear();
                    s.writes.clear();
                }
            }
            s.reads.push_back(x_range);
            s.reads.push_back(ids_range);
            s.reads.push_back(w_range);
            s.writes.push_back(y_range);
            s.encoded++;
            id<MTLComputeCommandEncoder> enc = s.encoder;
            const bool by_rows = mode() == 2;
            const int sg = simdgroups_of(K);
            const int rows = M <= 2 ? 2 : M <= 4 ? 4 : M <= 8 ? 8 : 16;
            const IdArgs a{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                            static_cast<std::int32_t>(routes), static_cast<std::int32_t>(ids->nb[1] / sizeof(std::int32_t)),
                            static_cast<std::int32_t>(x->ne[1]), static_cast<std::int32_t>(x->nb[1] / sizeof(float)),
                            static_cast<std::int32_t>(x->nb[2] / sizeof(float)), static_cast<std::int32_t>(node->nb[1] / sizeof(float)),
                            static_cast<std::int32_t>(node->nb[2] / sizeof(float)), static_cast<std::int32_t>(w->nb[1]),
                            static_cast<std::int32_t>(w->ne[2]), static_cast<std::uint64_t>(w->nb[2]) };
            [enc setComputePipelineState:pipeline(s, std::string("tsg_kq_") + format + (by_rows ? "_experts" + std::to_string(rows) : "_experts_mma"))];
            // The simdgroups' sums: the matrix kernel's 4 tiles of 8 weight rows by 8 pairs, or `rows` pairs of 32 weight rows.
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(std::max(16, sg * (by_rows ? rows * 32 : 4 * 64) * static_cast<int>(sizeof(float)))) atIndex:0];
            bind(enc, x_id, 0);
            bind(enc, w_id, 1);
            bind(enc, y_id, 2);
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            bind(enc, ids_id, 4);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N + 31) / 32), static_cast<NSUInteger>(M * routes), 1)
                threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(sg * 32), 1, 1)];
            if (sharing_stats()) note_sharing(s, ids_id, a);
            s.products.fetch_add(1, std::memory_order_relaxed);
            if (!s.said_running)
            {
                s.said_running = true;
                std::fprintf(stderr, "[block-quant experts] ggml_metal: the routed experts of a step of 2 to %lld rows are read once an "
                                     "expert, not once a (row, route) pair (TS_METAL_MOE_GROUPED=%s).\n",
                             static_cast<long long>(kMaxRows), by_rows ? "rows" : "matrix");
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
        std::fprintf(stderr, "[block-quant experts] %s\n", e.what());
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

std::int64_t metal_kq_products()
{
    return state().products.load(std::memory_order_relaxed);
}

void metal_kq_set_mode(int m) { g_mode.store(m == 1 || m == 2 ? m : 0, std::memory_order_release); }
int metal_kq_mode() { return mode(); }
} // namespace tsg
