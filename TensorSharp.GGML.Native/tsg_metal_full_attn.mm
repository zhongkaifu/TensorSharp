// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_full_attn.h; the kernels are tsm/kernels/tsg_full_attn.metal.
#include "tsg_metal_full_attn.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_step.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

#include "tsg_full_attn_source.inc"

namespace
{
    constexpr const char* kWho = "full attention";
    constexpr NSUInteger kLanes = 32, kMaxSimdgroups = 8;
    constexpr std::int64_t kTileRows = 16;   // a simdgroup's
    constexpr std::size_t kLine = 128;

    // tsg_full_attn.metal's argument blocks, byte for byte.
    struct HalvesArgs { std::uint32_t parts, cells, row, head; };
    struct Args { std::uint32_t rows, cells, heads, share, q_row, q_head; float scale; };

    enum Kernel { LAYOUT, HALVES_F32, HALVES_F16, WIDTHS };
    constexpr std::int64_t kWidths[] = { 64, 72, 80, 96, 128 };

    struct State
    {
        std::mutex mu;
        tsg::metal::Pipelines pipelines{ kWho, kTsgFullAttnSource,
                                         { "tsg_full_attn_layout", "tsg_full_attn_halves_f32", "tsg_full_attn_halves_f16",
                                           "tsg_full_attn_64", "tsg_full_attn_72", "tsg_full_attn_80", "tsg_full_attn_96", "tsg_full_attn_128" },
                                         kLanes * kMaxSimdgroups, kLanes, "attention without a mask runs on ggml-metal's kernels" };
        id<MTLDevice> device = nil;   // the one `runs` is about
        bool runs = false;
        std::atomic<std::int64_t> nodes{0};
    };
    State& state() { static State s; return s; }

    // The kernel of a head width; -1: none.
    int width_kernel(std::int64_t d)
    {
        for (int i = 0; i < static_cast<int>(sizeof(kWidths) / sizeof(kWidths[0])); i++)
            if (kWidths[i] == d) return WIDTHS + i;
        return -1;
    }

    // Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        if (!ggml_metal_device_get_props(dev)->has_tensor || !s.pipelines.ready(dev)) return false;
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.device == device) return s.runs;
        s.device = device;
        s.runs = tsg::metal::probe_passes(dev, s.pipelines[LAYOUT]);
        if (!s.runs) std::fprintf(stderr, "[%s] this GPU keeps a cooperative matrix's elements elsewhere: attention without a mask runs on ggml-metal's kernels.\n", kWho);
        return s.runs;
    }

    // Rows [D, n, heads] without gaps between the values, whole values from one to the next.
    bool rows_of(const ggml_tensor* t, bool halves)
    {
        if (t == nullptr || t->ne[3] != 1 || (t->type != GGML_TYPE_F32 && !(halves && t->type == GGML_TYPE_F16))) return false;
        const std::size_t size = ggml_type_size(t->type);
        return t->nb[0] == size && t->nb[1] % size == 0 && t->nb[2] % size == 0 && t->nb[1] / size <= UINT32_MAX && t->nb[2] / size <= UINT32_MAX;
    }

    std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }
    std::uint32_t step(const ggml_tensor* t, int axis) { return static_cast<std::uint32_t>(t->nb[axis] / t->nb[0]); }
    std::size_t result_bytes(const ggml_tensor* q) { return static_cast<std::size_t>(q->ne[0] * q->ne[1] * q->ne[2]) * sizeof(float); }
    std::size_t halves_bytes(const ggml_tensor* k) { return static_cast<std::size_t>(k->ne[0] * k->ne[1] * k->ne[2]) * sizeof(std::uint16_t); }
    std::size_t lines(std::size_t bytes) { return (bytes + kLine - 1) / kLine * kLine; }

    void run(State& s, ggml_metal_device_t dev, ggml_tensor* node, float scale)
    {
        using namespace tsg::metal;
        const ggml_tensor *q = node->src[0], *k = node->src[1], *v = node->src[2];
        if (!tsg::metal_full_attention_takes(q, k, v) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || node->ne[0] != q->ne[0] || node->ne[1] != q->ne[2]
            || node->ne[2] != q->ne[1] + tsg::metal_full_attention_rows(q, k))
            throw std::runtime_error("an attention of another shape");
        const std::int64_t d = q->ne[0], rows = q->ne[1], heads = q->ne[2], cells = k->ne[1], kv_heads = k->ne[2];
        const ggml_metal_buffer_id out = bytes_of(node, kWho), queries = bytes_of(q, kWho);
        const std::size_t kept = halves_bytes(k);
        ggml_metal_buffer_id halves[2] = { out, out };
        halves[0].offs += lines(out.offs + result_bytes(q)) - out.offs;
        halves[1].offs = halves[0].offs + lines(kept);

        const ggml_tensor* from[2] = { k, v };
        const ggml_metal_buffer_id in[2] = { bytes_of(k, kWho), bytes_of(v, kWho) };
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(in[0], ggml_nbytes(k)), range_of(in[1], ggml_nbytes(v)) },
                                                               { range_of(halves[0], kept), range_of(halves[1], kept) });
        for (int i = 0; i < 2; i++)
        {
            const HalvesArgs args{ u32(d / 8), u32(cells), step(from[i], 1), step(from[i], 2) };
            [enc setComputePipelineState:s.pipelines[from[i]->type == GGML_TYPE_F32 ? HALVES_F32 : HALVES_F16]];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            bind(enc, in[i], 1);
            bind(enc, halves[i], 2);
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(d / 8 * cells), static_cast<NSUInteger>(kv_heads), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // As few simdgroups a threadgroup as keep the GPU full (measured on an M5 Pro): they share nothing.
        const std::int64_t tiles = (rows + kTileRows - 1) / kTileRows, all = tiles * heads;
        const std::int64_t together = std::min<std::int64_t>(all > 1024 ? 2 : all > 256 ? 4 : kMaxSimdgroups, tiles);
        const Args args{ u32(rows), u32(cells), u32(heads), u32(heads / kv_heads), step(q, 1), step(q, 2), scale };
        enc = node_encoder().next(dev, { range_of(queries, ggml_nbytes(q)), range_of(halves[0], kept), range_of(halves[1], kept) }, { range_of(out, result_bytes(q)) });
        [enc setComputePipelineState:s.pipelines[width_kernel(d)]];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        bind(enc, queries, 1);
        bind(enc, halves[0], 2);
        bind(enc, halves[1], 3);
        bind(enc, out, 4);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((tiles + together - 1) / together), static_cast<NSUInteger>(heads), 1)
            threadsPerThreadgroup:MTLSizeMake(kLanes * static_cast<NSUInteger>(together), 1, 1)];
    }
}

namespace tsg
{
bool metal_full_attention_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev); }
}

bool metal_full_attention_available(ggml_backend* backend) { return metal_step_takes_part(METAL_STEP_FULL_ATTENTION) && metal_full_attention_runs(backend); }

const ggml_tensor* metal_full_attention_operand(const ggml_tensor* rows)
{
    return rows != nullptr && rows->op == GGML_OP_CPY && rows->type == GGML_TYPE_F16 && ggml_is_contiguous(rows) && rows->src[0] != nullptr
            && rows->src[0]->type == GGML_TYPE_F32 && ggml_are_same_shape(rows, rows->src[0]) && rows_of(rows->src[0], false)
        ? rows->src[0] : rows;
}

bool metal_full_attention_takes(const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v)
{
    return rows_of(q, false) && rows_of(k, true) && rows_of(v, true) && width_kernel(q->ne[0]) >= 0 && k->ne[0] == q->ne[0] && ggml_are_same_shape(k, v)
        && q->ne[1] >= 1 && k->ne[1] >= 1 && k->ne[2] >= 1 && q->ne[2] >= k->ne[2] && q->ne[2] % k->ne[2] == 0
        && std::max(q->ne[1], k->ne[1]) < (std::int64_t(1) << 28) && q->ne[0] / 8 * k->ne[1] < (std::int64_t(1) << 31);
}

std::int64_t metal_full_attention_rows(const ggml_tensor* q, const ggml_tensor* k)
{
    // (The halves start on whole lines of memory, wherever the node lies.)
    const std::size_t row = static_cast<std::size_t>(q->ne[0] * q->ne[2]) * sizeof(float);
    return static_cast<std::int64_t>((2 * lines(halves_bytes(k)) + kLine + row - 1) / row);
}

bool metal_full_attention_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* desc = metal::own_desc(node);
        if (dev == nullptr || desc == nullptr || desc->kind != TSG_GRAPH_FULL_ATTENTION) throw std::runtime_error("not one of its nodes");
        @autoreleasepool
        {
            if (!ready(s, dev)) throw std::runtime_error("the kernels are not available");
            run(s, dev, node, desc->f0);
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

std::int64_t metal_full_attention_nodes() { return state().nodes.load(std::memory_order_relaxed); }
} // namespace tsg
