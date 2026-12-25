// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_decode_attn.h; the kernels are tsm/kernels/tsg_decode_attn.metal and tsg_decode_kv.metal, over ggml-metal's
// kernels/fa_vec_common.metal.
#include "tsg_metal_decode_attn.h"
#include "tsg_metal_common.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include "ggml-metal/ggml-metal-impl.h"
#include "ggml-metal/ggml-metal-tuning.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#include "tsg_decode_attn_source.inc"

namespace
{
    constexpr const char* kWho = "batched decode attention";
    constexpr int kParts = 32;            // ggml's parts of a cache (nwg), TSG_NWG
    constexpr int kSmallArguments = 4096; // what setBytes takes

    // tsg_decode_attn.metal's and tsg_decode_kv.metal's argument blocks, byte for byte.
    struct Lane
    {
        std::uint64_t k, v, mask;
        std::int32_t index, window;
    };
    static_assert(sizeof(Lane) == 32, "tsg_attn_lane");
    struct AttnArgs
    {
        std::uint64_t q_seq, tmp_seq;
        std::int32_t heads, groups, cells, pad;
    };
    static_assert(sizeof(AttnArgs) == 32, "tsg_attn_args");
    struct KvLane
    {
        std::uint64_t k, v, row, cells;
    };
    static_assert(sizeof(KvLane) == 32, "tsg_kv_lane");
    struct KvArgs
    {
        std::int32_t dk, dv, heads, pad;
    };
    struct RowLane
    {
        std::uint64_t cache, cells;
    };
    static_assert(sizeof(RowLane) == 16, "tsg_row_lane");
    struct RowArgs
    {
        std::int32_t width, cache_width, column, rows;
    };
    static_assert(sizeof(Lane) * TSG_GDN_BATCH_MAX <= kSmallArguments && sizeof(KvLane) * TSG_GDN_BATCH_MAX <= kSmallArguments, "a table is an argument");

    using Shape = std::array<int, 4>;   // dk, dv, ne (ggml's elements a thread), q (query heads a threadgroup)

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        int usable = 0;   // 0 untried, 1 the kernels compile, -1 not here
        std::map<Shape, id<MTLLibrary>> libraries;
        std::map<std::tuple<Shape, std::string, int>, id<MTLComputePipelineState>> pipelines;   // by kernel and nsg
        id<MTLBuffer> parts = nil;                 // the attentions' partial results, one node's at a time
        std::vector<id<MTLBuffer>> retired;        // smaller ones that the graph which outgrew them may still read
        long graph = 0;                            // the stream's graph they belong to
        // The open encoder of consecutive nodes, in the graph's stream or a command buffer of its own (open).
        id<MTLCommandBuffer> open = nil, last = nil;
        id<MTLComputeCommandEncoder> encoder = nil;
        int encoded = 0;
        std::atomic<bool> failed{false};
        bool said = false;
    };
    State& state() { static State s; return s; }

    // Under s.mu. Null (once with a line saying why) when the source does not compile here.
    id<MTLLibrary> library(State& s, ggml_metal_device_t dev, const Shape& shape)
    {
        auto it = s.libraries.find(shape);
        if (it != s.libraries.end()) return it->second;
        MTLCompileOptions* options = tsg::metal::ggml_options(dev);
        options.preprocessorMacros = @{ @"TSG_DK" : @(shape[0]), @"TSG_DV" : @(shape[1]), @"TSG_NE" : @(shape[2]), @"TSG_Q" : @(shape[3]) };
        NSError* error = nil;
        id<MTLLibrary> lib = [s.device newLibraryWithSource:[NSString stringWithUTF8String:kTsgDecodeAttnSource] options:options error:&error];
        if (lib == nil && !s.said)
        {
            s.said = true;
            std::fprintf(stderr, "[%s] TensorSharp's Metal kernels do not compile here (%s): every sequence attends as ggml's op.\n", kWho,
                         error ? error.localizedDescription.UTF8String : "?");
        }
        s.libraries[shape] = lib;
        return lib;
    }

    bool usable(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (s.usable != 0 && s.device == device) return s.usable > 0;
        s.device = device;
        s.libraries.clear();
        s.pipelines.clear();
        s.parts = nil;
        s.usable = -1;
        if (@available(macOS 13.0, iOS 16.0, *)) {}
        else return false;   // no device addresses
        if (library(s, dev, Shape{ 128, 128, 1, 1 }) == nil) return false;
        s.usable = 1;
        return true;
    }

    id<MTLComputePipelineState> pipeline(State& s, ggml_metal_device_t dev, const Shape& shape, const char* name, int nsg)
    {
        const auto key = std::make_tuple(shape, std::string(name), nsg);
        auto it = s.pipelines.find(key);
        if (it != s.pipelines.end()) return it->second;
        id<MTLLibrary> lib = library(s, dev, shape);
        if (lib == nil) throw std::runtime_error(std::string(kWho) + ": the kernels do not compile for this shape");
        // ggml's function constants (ggml_metal_library_get_pipeline_flash_attn_ext_vec) for a masked attention.
        MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
        const bool yes = true, no = false;
        const std::int32_t ns10 = shape[0], ns20 = shape[1], n = nsg, nwg = kParts;
        [values setConstantValue:&yes type:MTLDataTypeBool atIndex:FC_FLASH_ATTN_EXT_VEC + 0];
        for (int i = 1; i <= 6; i++) [values setConstantValue:&no type:MTLDataTypeBool atIndex:static_cast<NSUInteger>(FC_FLASH_ATTN_EXT_VEC + i)];
        [values setConstantValue:&ns10 type:MTLDataTypeInt atIndex:FC_FLASH_ATTN_EXT_VEC + 20];
        [values setConstantValue:&ns20 type:MTLDataTypeInt atIndex:FC_FLASH_ATTN_EXT_VEC + 21];
        [values setConstantValue:&n type:MTLDataTypeInt atIndex:FC_FLASH_ATTN_EXT_VEC + 22];
        [values setConstantValue:&nwg type:MTLDataTypeInt atIndex:FC_FLASH_ATTN_EXT_VEC + 23];
        NSError* error = nil;
        id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:values error:&error];
        if (f == nil) throw std::runtime_error(std::string(kWho) + ": no kernel " + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil) throw std::runtime_error(std::string(kWho) + ": pipeline " + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[key] = p;
        return p;
    }

    // The threadgroup memory of ggml's kernel (fa_vec_smem in ggml_metal_op_flash_attn_ext) for `q` queries a threadgroup.
    std::size_t kernel_memory(std::int64_t dk, std::int64_t dv, int nsg, int q)
    {
        const std::size_t halves = static_cast<std::size_t>(GGML_PAD(dk, 128) + 4 * OP_FLASH_ATTN_EXT_VEC_NCPSG + 2 * GGML_PAD(dv, 128)) * q * nsg;
        return GGML_PAD(halves * sizeof(ggml_fp16_t), 16);
    }

    // The query heads of a key/value head that one threadgroup serves (TSG_Q): one, ggml's own arrangement, or two that read its
    // keys and values once. Two pay where many heads read a long window: on an M5 Pro, from 1,024 keys on, the attention takes
    // 18-44% less time with 16 heads a key/value head and up to 12% less with 8, but not with 4. Over a shorter window they
    // take 1.4-3 times as long, and more heads a threadgroup longer still: too few threadgroups to fill the GPU. ggml's own
    // tuning draws the line at the same length.
    int heads_a_threadgroup(const ggml_metal_device_props* props, std::int64_t dk, std::int64_t dv, int nsg, std::int64_t heads_a_kv, std::int64_t keys)
    {
        const bool shared = props->gpu_family >= 10 && keys >= ggml_metal_tuning::FA_VEC_NE11_BUCKETS[0] && heads_a_kv >= 8 && heads_a_kv % 2 == 0
            && kernel_memory(dk, dv, nsg, 2) <= props->max_theadgroup_memory_size;
        return shared ? 2 : 1;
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
        State* sp = &s;
        [s.open addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) sp->failed.store(true, std::memory_order_release);
        }];
        [s.open commit];
        s.last = s.open;
        s.open = nil;
    }

    // Under s.mu: the encoder of the next node, behind what the open one holds.
    id<MTLComputeCommandEncoder> encoder(State& s, ggml_metal_device_t dev)
    {
        if (s.encoder == nil)
        {
            id<MTLCommandBuffer> shared = (__bridge id<MTLCommandBuffer>) tsg::metal_stream_buffer();
            if (shared == nil) s.open = [(__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev) commandBuffer];
            s.encoder = [(shared != nil ? shared : s.open) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            s.encoded = 0;
        }
        else
            [s.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        s.encoded++;
        return s.encoder;
    }

    // One dispatch's sequences: their windows run the same number of simdgroups a threadgroup and fit one argument table.
    struct Chunk
    {
        Shape shape;
        int nsg;
        std::vector<Lane> lanes;
        std::vector<ggml_metal_kargs_flash_attn_ext_vec> windows;
        std::int64_t keys = 0;   // the longest window
    };

    API_AVAILABLE(macos(13.0), ios(16.0))
    void encode_attention(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc* d)
    {
        const auto& batch = *static_cast<const tsg_decode_attn_batch*>(d->object);
        const ggml_tensor* q = node->src[0];
        if (batch.n < 1 || batch.n > TSG_GDN_BATCH_MAX) throw std::runtime_error(std::string(kWho) + ": no sequences");
        const std::int64_t dk = q->ne[0], heads = q->ne[1], kv_heads = batch.lane[0].k->ne[2], dv = batch.lane[0].v->ne[0];
        if (q->type != GGML_TYPE_F32 || !ggml_is_contiguous(q) || q->ne[2] != batch.n || q->ne[3] != 1 || node->type != GGML_TYPE_F32
            || !ggml_is_contiguous(node) || node->ne[0] != dv * heads || node->ne[1] != batch.n || !tsg::metal_decode_attn_takes(dk, dv, heads, kv_heads))
            throw std::runtime_error(std::string(kWho) + ": an attention of another shape");
        const ggml_metal_device_props* props = ggml_metal_device_get_props(dev);

        // The dispatches: windows by the simdgroups ggml gives them, the elements a thread its tuning picks for one query row,
        // and at most a table of argument blocks each.
        std::vector<Chunk> chunks;
        id<MTLComputeCommandEncoder> enc = encoder(s, dev);
        tsg::metal::Addresses at(enc, MTLResourceUsageRead);
        for (int i = 0; i < batch.n; i++)
        {
            const tsg_decode_attn_lane& l = batch.lane[i];
            if (l.keys < 1 || l.keys % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0 || l.first < 0 || l.first + l.keys > l.k->ne[1]
                || l.first + l.keys > l.v->ne[1] || l.mask->type != GGML_TYPE_F16 || l.mask->ne[0] < l.keys)
                throw std::runtime_error(std::string(kWho) + ": a window the kernel does not take");
            int nsg = 1;
            while (2 * kParts * nsg * OP_FLASH_ATTN_EXT_VEC_NCPSG < l.keys && nsg < 4) nsg *= 2;
            auto cfg = ggml_metal_tuning::fa_vec_pick(props->gpu_family, GGML_TYPE_F16, static_cast<int>(dk), static_cast<int>(dv), l.keys, 1);
            if (kernel_memory(dk, dv, nsg, cfg.Q) > props->max_theadgroup_memory_size)
                cfg = ggml_metal_tuning::fa_vec_baseline_cfg(static_cast<int>(dk), static_cast<int>(dv));
            const int share = heads_a_threadgroup(props, dk, dv, nsg, heads / kv_heads, l.keys);

            ggml_metal_kargs_flash_attn_ext_vec w{};
            w.ne01 = share;                                              // a group's heads as ggml's query rows, under one mask row
            w.ne02 = static_cast<std::int32_t>(heads / share);
            w.ne03 = 1;
            w.nb01 = static_cast<std::uint64_t>(dk) * sizeof(float);
            w.nb02 = w.nb01 * static_cast<std::uint64_t>(share);
            w.nb03 = w.nb02 * static_cast<std::uint64_t>(w.ne02);
            w.ne11 = static_cast<std::int32_t>(l.keys);
            w.ne_12_2 = static_cast<std::int32_t>(kv_heads);
            w.ne_12_3 = 1;
            w.ns10 = static_cast<std::int32_t>(dk);
            w.nb11 = l.k->nb[1];
            w.nb12 = l.k->nb[2];
            w.nb13 = l.k->nb[3];
            w.ns20 = static_cast<std::int32_t>(dv);
            w.nb21 = l.v->nb[1];
            w.nb22 = l.v->nb[2];
            w.nb23 = l.v->nb[3];
            w.ne31 = w.ne32 = w.ne33 = 1;
            w.nb31 = w.nb32 = w.nb33 = 0;
            w.ne1 = w.ne02;
            w.ne2 = share;
            w.ne3 = 1;
            w.scale = d->f0;
            w.m0 = w.m1 = 1.0f;
            w.n_head_log2 = 1;

            const Shape shape{ static_cast<int>(dk), static_cast<int>(dv), cfg.NE, share };
            Chunk* c = nullptr;
            int window = -1;
            for (Chunk& have : chunks)
            {
                if (have.shape != shape || have.nsg != nsg) continue;
                for (std::size_t j = 0; j < have.windows.size() && window < 0; j++)
                    if (std::memcmp(&have.windows[j], &w, sizeof(w)) == 0) window = static_cast<int>(j);
                if (window < 0 && (have.windows.size() + 1) * sizeof(w) > kSmallArguments) continue;
                c = &have;
                break;
            }
            if (c == nullptr)
            {
                chunks.push_back({ shape, nsg, {}, {}, 0 });
                c = &chunks.back();
            }
            if (window < 0)
            {
                window = static_cast<int>(c->windows.size());
                c->windows.push_back(w);
            }
            Lane lane;
            lane.k = at(tsg::metal::bytes_of(l.k, kWho)) + static_cast<std::uint64_t>(l.first) * l.k->nb[1];
            lane.v = at(tsg::metal::bytes_of(l.v, kWho)) + static_cast<std::uint64_t>(l.first) * l.v->nb[1];
            lane.mask = at(tsg::metal::bytes_of(l.mask, kWho));
            lane.index = i;
            lane.window = window;
            c->lanes.push_back(lane);
            c->keys = std::max(c->keys, l.keys);
        }

        AttnArgs a{};
        a.q_seq = static_cast<std::uint64_t>(dk * heads) * sizeof(float);
        a.tmp_seq = static_cast<std::uint64_t>(heads * kParts * (dv + 2)) * sizeof(float);
        a.heads = static_cast<std::int32_t>(heads);
        const std::size_t need = static_cast<std::size_t>(a.tmp_seq) * static_cast<std::size_t>(batch.n);
        // The stream's command buffers retain nothing, and its next graph begins after the last one ended (metal_stream_begin).
        if (const long graph = tsg::metal_stream_graph(); graph != 0 && graph != s.graph)
        {
            s.retired.clear();
            s.graph = graph;
        }
        if (s.parts == nil || s.parts.length < need)
        {
            // At least twice the size: requests that arrive one after another do not each leave a buffer behind.
            const std::size_t room = std::max<std::size_t>(need, s.parts != nil ? 2 * s.parts.length : 0);
            if (s.parts != nil) s.retired.push_back(s.parts);
            s.parts = [s.device newBufferWithLength:room options:MTLResourceStorageModePrivate];
            if (s.parts == nil) throw std::runtime_error(std::string(kWho) + ": no device memory for its partial results");
        }
        const ggml_metal_buffer_id q_id = tsg::metal::bytes_of(q, kWho), y_id = tsg::metal::bytes_of(node, kWho);
        auto args_of = [&](const Chunk& c) {
            AttnArgs x = a;
            x.groups = static_cast<std::int32_t>(heads / c.shape[3]);
            x.cells = OP_FLASH_ATTN_EXT_VEC_NCPSG * c.nsg;
            return x;
        };
        for (const Chunk& c : chunks)
        {
            const AttnArgs x = args_of(c);
            [enc setComputePipelineState:pipeline(s, dev, c.shape, "tsg_decode_attn_parts", c.nsg)];
            [enc setBytes:c.windows.data() length:c.windows.size() * sizeof(c.windows[0]) atIndex:0];
            [enc setBytes:c.lanes.data() length:c.lanes.size() * sizeof(Lane) atIndex:1];
            [enc setBytes:&x length:sizeof(x) atIndex:2];
            tsg::metal::bind(enc, q_id, 3);
            [enc setBuffer:s.parts offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:kernel_memory(dk, dv, c.nsg, c.shape[3]) atIndex:0];
            const std::int64_t parts = std::min<std::int64_t>(kParts, (c.keys + x.cells - 1) / x.cells);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(parts), static_cast<NSUInteger>(x.groups), c.lanes.size())
                threadsPerThreadgroup:MTLSizeMake(32, static_cast<NSUInteger>(c.nsg), 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (const Chunk& c : chunks)
        {
            const AttnArgs x = args_of(c);
            [enc setComputePipelineState:pipeline(s, dev, c.shape, "tsg_decode_attn_join", c.nsg)];
            [enc setBytes:c.windows.data() length:c.windows.size() * sizeof(c.windows[0]) atIndex:0];
            [enc setBytes:c.lanes.data() length:c.lanes.size() * sizeof(Lane) atIndex:1];
            [enc setBytes:&x length:sizeof(x) atIndex:2];
            [enc setBuffer:s.parts offset:0 atIndex:3];
            tsg::metal::bind(enc, y_id, 4);
            // A simdgroup a column of the result, as many as a threadgroup may hold.
            const std::int64_t columns = std::min<std::int64_t>(dv / 4, 32);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(heads), c.lanes.size(), 1)
                threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(32 * columns), 1, 1)];
        }
    }

    const Shape kAnyShape{ 128, 128, 1, 1 };   // the library of the kernels that do not depend on it

    API_AVAILABLE(macos(13.0), ios(16.0))
    void encode_rows(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc* d)
    {
        const auto& batch = *static_cast<const tsg_decode_row_batch*>(d->object);
        const bool write = d->kind == TSG_METAL_DECODE_ROW_WRITES;
        const ggml_tensor* values = write ? node->src[0] : node;
        const std::int64_t rows = write ? 1 : ggml_nelements(batch.lane[0].cells), cache_width = batch.lane[0].cache->ne[0];
        if (batch.n < 1 || batch.n > TSG_GDN_BATCH_MAX || values->type != GGML_TYPE_F32 || !ggml_is_contiguous(values) || values->ne[2] != 1
            || values->ne[3] != 1 || values->ne[1] != rows * batch.n || d->i0 < 0 || d->i0 + values->ne[0] > cache_width)
            throw std::runtime_error(std::string(kWho) + ": rows of another shape");
        id<MTLComputeCommandEncoder> enc = encoder(s, dev);
        tsg::metal::Addresses cache(enc, write ? MTLResourceUsageRead | MTLResourceUsageWrite : MTLResourceUsageRead), cells(enc, MTLResourceUsageRead);
        RowLane lanes[TSG_GDN_BATCH_MAX];
        for (int i = 0; i < batch.n; i++)
            lanes[i] = { cache(tsg::metal::bytes_of(batch.lane[i].cache, kWho)), cells(tsg::metal::bytes_of(batch.lane[i].cells, kWho)) };
        const RowArgs a{ static_cast<std::int32_t>(values->ne[0]), static_cast<std::int32_t>(cache_width), d->i0, static_cast<std::int32_t>(rows) };
        id<MTLComputePipelineState> pso = pipeline(s, dev, kAnyShape, write ? "tsg_decode_row_write" : "tsg_decode_row_read", 1);
        [enc setComputePipelineState:pso];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBytes:lanes length:static_cast<NSUInteger>(batch.n) * sizeof(RowLane) atIndex:1];
        tsg::metal::bind(enc, tsg::metal::bytes_of(values, kWho), 2);
        const NSUInteger width = static_cast<NSUInteger>(values->ne[0]);
        [enc dispatchThreads:MTLSizeMake(width, static_cast<NSUInteger>(rows), static_cast<NSUInteger>(batch.n))
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(width, std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup)), 1, 1)];
    }

    API_AVAILABLE(macos(13.0), ios(16.0))
    void encode_store(State& s, ggml_metal_device_t dev, const ggml_tensor* node, const tsg_dsv4_fused_desc* d)
    {
        const auto& batch = *static_cast<const tsg_decode_kv_batch*>(d->object);
        const ggml_tensor *k = node->src[0], *v = node->src[1];
        if (batch.n < 1 || batch.n > TSG_GDN_BATCH_MAX) throw std::runtime_error(std::string(kWho) + ": no sequences");
        for (const ggml_tensor* t : { k, v })
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[1] != k->ne[1] || t->ne[2] != batch.n || t->ne[3] != 1)
                throw std::runtime_error(std::string(kWho) + ": K/V rows of another shape");
        id<MTLComputeCommandEncoder> enc = encoder(s, dev);
        tsg::metal::Addresses written(enc, MTLResourceUsageRead | MTLResourceUsageWrite), read(enc, MTLResourceUsageRead);
        KvLane lanes[TSG_GDN_BATCH_MAX];
        for (int i = 0; i < batch.n; i++)
        {
            const tsg_decode_kv_lane& l = batch.lane[i];
            lanes[i] = { written(tsg::metal::bytes_of(l.k, kWho)), written(tsg::metal::bytes_of(l.v, kWho)), read(tsg::metal::bytes_of(l.cell, kWho)),
                         static_cast<std::uint64_t>(l.k->ne[1]) };
        }
        const KvArgs a{ static_cast<std::int32_t>(k->ne[0]), static_cast<std::int32_t>(v->ne[0]), static_cast<std::int32_t>(k->ne[1]), 0 };
        id<MTLComputePipelineState> pso = pipeline(s, dev, kAnyShape, "tsg_decode_kv_store", 1);
        [enc setComputePipelineState:pso];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        [enc setBytes:lanes length:static_cast<NSUInteger>(batch.n) * sizeof(KvLane) atIndex:1];
        tsg::metal::bind(enc, tsg::metal::bytes_of(k, kWho), 2);
        tsg::metal::bind(enc, tsg::metal::bytes_of(v, kWho), 3);
        const NSUInteger columns = static_cast<NSUInteger>(std::max(k->ne[0], v->ne[0]));
        [enc dispatchThreads:MTLSizeMake(columns, static_cast<NSUInteger>(k->ne[1]), static_cast<NSUInteger>(batch.n))
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(columns, std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup)), 1, 1)];
    }
}

namespace tsg
{
bool metal_decode_attn_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return usable(s, dev); }
}

bool metal_decode_attn_takes(std::int64_t dk, std::int64_t dv, std::int64_t heads, std::int64_t kv_heads)
{
    // The widths ggml-metal instantiates its F16 few-query kernel for (kernels/fa_vec_f16.metal) with K as wide as V.
    const bool width = dk == dv && (dk == 32 || dk == 64 || dk == 96 || dk == 128 || dk == 192 || dk == 256 || dk == 512);
    return width && kv_heads >= 1 && heads >= kv_heads && heads % kv_heads == 0 && heads <= 256;
}

bool metal_decode_attn_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* d = metal::own_desc(node);
        if (dev == nullptr || d == nullptr || d->object == nullptr) throw std::runtime_error(std::string(kWho) + ": not one of its nodes");
        @autoreleasepool
        {
            if (!usable(s, dev)) throw std::runtime_error(std::string(kWho) + ": the kernels are not available");
            if (@available(macOS 13.0, iOS 16.0, *))
            {
                if (d->kind == TSG_METAL_DECODE_ATTENTION) encode_attention(s, dev, node, d);
                else if (d->kind == TSG_METAL_DECODE_KV_STORE) encode_store(s, dev, node, d);
                else if (d->kind == TSG_METAL_DECODE_ROW_WRITES || d->kind == TSG_METAL_DECODE_ROW_READS) encode_rows(s, dev, node, d);
                else throw std::runtime_error(std::string(kWho) + ": a node of kind " + std::to_string(d->kind));
            }
            if (wait)
            {
                submit(s);
                if (metal_stream_active()) metal_stream_submit(/*wait =*/ true);
                else [s.last waitUntilCompleted];
            }
        }
        return !(wait && s.failed.load(std::memory_order_acquire));
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[%s] %s\n", kWho, e.what());
        @autoreleasepool { submit(s); }
        return false;
    }
}

void metal_decode_attn_flush()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { submit(s); }
}

bool metal_decode_attn_finish()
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
} // namespace tsg
