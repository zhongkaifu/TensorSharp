// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_step.h; the kernels are tsm/kernels/tsg_step_*.metal.
#include "tsg_metal_step.h"
#include "tsg_metal_step_rows.h"
#include "tsg_metal_encoder.h"
#include "tsg_metal_stream.h"
#include "ggml_ops_internal.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "tsg_step_source.inc"

namespace
{
    constexpr const char* kWho = "step kernels";
    constexpr std::int64_t kDenseRows = 16;      // the rows of a step that the dense kernels take
    constexpr std::int64_t kBlockRows = 8;       // the rows of a K-quant product that stay the few-row kernels' (tsg_metal_few_rows.h) or ggml-metal's
    constexpr std::int64_t kTileColumns = 16;    // the weight rows of a threadgroup
    constexpr std::int64_t kMoeRows = 16, kMoePairs = 128, kMoeExperts = 1024, kMoeRoutes = 32;   // tsg_step_select's bounds
    constexpr std::int64_t kExpertColumns = 32;  // the weight rows of a threadgroup of an expert product
    constexpr std::int64_t kRowTile = 32;        // the rows, and the weight rows, of a threadgroup of tsg_step_rows.metal
    constexpr std::int64_t kHcBlock = 1024;      // the rows of a prompt's hyper-connection read that it makes halves of at a time, where no write left them
    constexpr std::int64_t kGdnRows = 16, kGdnWidth = 128, kGdnPass = 512;   // tsg_gdn_blocks.metal: a block's rows, a head's width; about the rows of a pass
    constexpr std::size_t kGdnSolution = 2112;   // sizeof(TsgGdnSolution)

    // The kernels' argument blocks, byte for byte: tsg_step_dense.metal, tsg_step_experts.metal.
    struct DenseArgs { std::uint32_t K, N, T, row_bytes, ld_x, ld_y; };
    struct HalvesArgs { std::uint32_t K, ld, T; };                  // tsg_step_rows.metal
    struct NormedArgs { std::uint32_t K, ld, T, rms; float eps; };
    struct RowsArgs { std::uint32_t K, N, T, row_bytes, ld_y; float limit, unit; };
    struct RowsGatedArgs { std::uint32_t K, N, T, row_bytes, again; };
    struct SplitArgs { std::uint32_t K, ld; };
    struct SelectArgs { std::uint32_t T, E, R, normalize, ld, gated_groups, down_groups; float least, scale; };
    struct ExpertArgs { std::uint64_t expert_bytes; std::uint32_t K, N, R, row_bytes; };
    struct FloatRowsArgs { std::uint32_t K, N, T, ld_x, ld_y; };
    struct CombineArgs { std::uint32_t H, R, shared; };
    struct HcArgs { std::uint32_t n, hc, T, rank; float eps; std::uint32_t out; float unit; };   // tsg_step_hc.metal
    struct MoeTile { std::uint16_t expert, rows, pair[8]; };
    struct GdnArgs { std::uint32_t T, key_heads, value_heads, channels; float eps; std::uint32_t last, from, silu; };   // tsg_gdn_blocks.metal

    // The kernels of one product for steps of more and more rows, whose simdgroups share a threadgroup's sums.
    struct Family { const char* names[2]; };
    constexpr Family kDense{ { "tsg_step_dense_q8_8", "tsg_step_dense_q8_16" } }, kDenseGated{ { "tsg_step_dense_gated_q8_8", "tsg_step_dense_gated_q8_16" } },
        kHcDown{ { "tsg_step_hc_down_8", "tsg_step_hc_down_16" } }, kHcMix{ { "tsg_step_hc_mix_8", "tsg_step_hc_mix_16" } };
    // simdgroups: that share a sum (0: not looked for yet); sums: of a threadgroup.
    struct Sharing
    {
        id<MTLComputePipelineState> kernels[2];
        int simdgroups = 0, sums = 1;
        NSUInteger together() const { return static_cast<NSUInteger>(simdgroups * sums); }
        MTLSize threads() const { return MTLSizeMake(32 * together(), 1, 1); }   // of a threadgroup
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int ready = 0;   // 0 untried, 1 the kernels run here, -1 they do not
        int gdn_blocks = 0;   // the same of tsg_gdn_blocks.metal's, where the others run
        bool withdrawn = false;   // a kernel that a node asked for cannot be made here: graphs built from then on have ggml's ops
        bool direct = false;  // and tsg_rows_direct keeps its sums where it looks for them; else the other tiles take its products
        std::map<std::tuple<std::string, int, bool, bool, int, bool>, id<MTLComputePipelineState>> pipelines;   // by kernel and Constants
        std::map<std::tuple<const void*, int, int, int, bool>, Sharing> sharing;   // by what `sharing_kernels` and `sharing_experts` are asked
        int test_room = 0;   // the state of tsg::metal::test_room() that these hold for
        std::atomic<std::int64_t> nodes{0}, ngram_nodes{0}, gdn_layers{0};
    };
    State& state() { static State s; return s; }

    std::atomic<int> g_parts{-1};   // -1: TS_METAL_STEP_KERNELS, or all
    int parts()
    {
        const int m = g_parts.load(std::memory_order_acquire);
        if (m >= 0) return m;
        static const int env = [] {
            const char* e = std::getenv("TS_METAL_STEP_KERNELS");
            return e == nullptr || e[0] == '\0' ? static_cast<int>(tsg::METAL_STEP_ALL) : static_cast<int>(std::strtol(e, nullptr, 0));
        }();
        return env;
    }

    std::runtime_error withdraw(State& s, const std::string& why)
    {
        s.withdrawn = true;
        return std::runtime_error(why);
    }

    bool has_room(const std::string& name, id<MTLComputePipelineState> p, int simdgroups)
    {
        return tsg::metal::room_of(name, p) >= static_cast<NSUInteger>(32 * simdgroups) && p.threadExecutionWidth == 32;
    }

    // Under s.mu. A kernel of the library whose TSG_STEP_S is `simdgroups`, whatever room its threadgroups have. then: what follows a dense
    // product (tsg_rows_after), or that normed rows have a beta; low: in tiles of 16 rows (TSG_ROWS_SHORT).
    id<MTLComputePipelineState> compiled(State& s, const std::string& name, int simdgroups, bool ragged, bool tail = false, int then = 0, bool low = false)
    {
        const auto key = std::make_tuple(name, simdgroups, ragged, tail, then, low);
        auto it = s.pipelines.find(key);
        if (it != s.pipelines.end()) return it->second;
        MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
        const std::uint16_t sums = static_cast<std::uint16_t>(simdgroups);
        [constants setConstantValue:&sums type:MTLDataTypeUShort atIndex:0];
        [constants setConstantValue:&ragged type:MTLDataTypeBool atIndex:1];
        [constants setConstantValue:&tail type:MTLDataTypeBool atIndex:2];
        const std::uint16_t after = static_cast<std::uint16_t>(then);
        const bool beta = then != 0;
        [constants setConstantValue:&after type:MTLDataTypeUShort atIndex:3];
        [constants setConstantValue:&beta type:MTLDataTypeBool atIndex:4];
        [constants setConstantValue:&low type:MTLDataTypeBool atIndex:5];
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()] constantValues:constants error:&error];
        if (f == nil) throw withdraw(s, "no kernel " + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil) throw withdraw(s, "pipeline " + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        return s.pipelines[key] = p;
    }

    // The same with room for `groups` simdgroups a threadgroup (0: TSG_STEP_S of them).
    id<MTLComputePipelineState> pipeline(State& s, const std::string& name, int simdgroups, bool ragged, int groups = 0, bool tail = false, int then = 0, bool low = false)
    {
        id<MTLComputePipelineState> p = compiled(s, name, simdgroups, ragged, tail, then, low);
        if (has_room(name, p, groups > 0 ? groups : simdgroups)) return p;
        throw withdraw(s, name + " runs in " + std::to_string(tsg::metal::room_of(name, p)) + " threads a threadgroup, "
                              + std::to_string(p.threadExecutionWidth) + " a simdgroup here");
    }

    // Under s.mu. Kernels whose threadgroups have `sums` sums, each shared by `most` simdgroups or, where they have no room for so many,
    // by half as many, and so on: on an M5 Pro, where the numbers were measured, there is room for the 1,024 threads of the largest. The
    // kernels of one product take the same number, so that a row's sums have the same bits whatever rows the step has.
    const Sharing& sharing_kernels(State& s, const Family& family, int most, int sums, bool ragged)
    {
        Sharing& k = s.sharing[{ &family, 0, most, sums, ragged }];
        k.sums = sums;
        for (int n = most; k.simdgroups == 0; n /= 2)
        {
            bool room = true;
            for (int i = 0; i < 2; ++i)
            {
                k.kernels[i] = n > 1 ? compiled(s, family.names[i], n, ragged) : pipeline(s, family.names[i], 1, ragged, sums);   // (which throws)
                room = room && has_room(family.names[i], k.kernels[i], n * sums);
            }
            if (room) k.simdgroups = n;
        }
        return k;
    }

    // Whether this device keeps a cooperative matrix's elements where the kernels expect them, by the kernel that looks (tsg_step_layout,
    // tsg_gdn_blocks_layout).
    bool layout_matches(State& s, ggml_metal_device_t dev, const char* probe) { return tsg::metal::probe_passes(dev, pipeline(s, probe, 1, false)); }

    // Under s.mu.
    bool ready(State& s, ggml_metal_device_t dev)
    {
        id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
        if (const int room = tsg::metal::test_room().changes.load(std::memory_order_acquire); room != s.test_room)
        {
            s.test_room = room;   // (another GPU, to a test)
            s.sharing.clear();
            s.withdrawn = false;
        }
        if (s.ready != 0 && s.device == device) return s.ready > 0;
        s.device = device;
        s.pipelines.clear();
        s.sharing.clear();
        s.library = nil;
        s.ready = -1;
        s.gdn_blocks = 0;
        s.direct = false;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"] || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        if (![device supportsFamily:(MTLGPUFamily) 5002] || (!recent && !(force != nullptr && force[0] == '1'))) return false;
        try
        {
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = (MTLLanguageVersion) (4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
            NSError* error = nil;
            s.library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgStepSource] options:options error:&error];
            if (s.library == nil) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "the kernels do not compile");
            if (!layout_matches(s, dev, "tsg_step_layout") || !layout_matches(s, dev, "tsg_rows_layout"))
                throw std::runtime_error("this GPU keeps a cooperative matrix's elements elsewhere");
            // (Asked here, as a graph is built: a run's command buffers hold their places in the queue, before a probe's.)
            s.direct = tsg::metal::probe_passes(dev, pipeline(s, "tsg_rows_direct_layout", 1, false, 2), 64);
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "[%s] %s: a step's products run on ggml-metal's kernels.\n", kWho, e.what());
            return false;
        }
        s.ready = 1;
        return true;
    }

    // Under s.mu, where ready() holds: tsg_gdn_blocks.metal's kernels run here.
    bool gdn_blocks_ready(State& s, ggml_metal_device_t dev)
    {
        if (s.gdn_blocks != 0) return s.gdn_blocks > 0;
        s.gdn_blocks = -1;
        const bool withdrawn = s.withdrawn;
        try
        {
            if (!layout_matches(s, dev, "tsg_gdn_blocks_layout")) throw std::runtime_error("this GPU keeps a cooperative matrix's elements elsewhere");
            s.gdn_blocks = 1;
        }
        catch (const std::exception& e)
        {
            s.withdrawn = withdrawn;   // (the other kernels run)
            std::fprintf(stderr, "[%s] %s: a prompt's delta-net layers run row by row.\n", kWho, e.what());
        }
        return s.gdn_blocks > 0;
    }

    // The simdgroups that share a threadgroup's sums: few, as each adds to the sums' reduction, but enough of them on the GPU at
    // a time to keep the weights' reads going (measured on an M5 Pro, eng/metal-step-bench).
    int dense_simdgroups(std::int64_t K, std::int64_t N)
    {
        const std::int64_t tiles = (N + kTileColumns - 1) / kTileColumns, most = std::min<std::int64_t>(32, K / 32);
        std::int64_t s = K >= 1024 && K <= 2048 ? 8 : 4;
        while (tiles * s < 256 && s < most) s *= 2;
        return static_cast<int>(std::max<std::int64_t>(1, std::min(s, most)));
    }

    std::size_t floats(std::int64_t n) { return static_cast<std::size_t>(n) * sizeof(float); }
    ggml_metal_buffer_id at(ggml_metal_buffer_id b, std::size_t offset) { b.offs += offset; return b; }

    // The F32 rows x (`ld` floats apart) times the Q8_0 matrix w [K, N], to rows of N floats.
    void encode_dense(State& s, ggml_metal_device_t dev, const ggml_metal_buffer_id& x_id, std::int64_t ld, const ggml_metal_buffer_id& w_id,
                      const ggml_metal_buffer_id& y_id, std::int64_t K, std::int64_t N, std::int64_t T)
    {
        const Sharing& kernels = sharing_kernels(s, kDense, dense_simdgroups(K, N), 1, N % kTileColumns != 0);
        const int row_groups = T <= 8 ? 1 : 2;
        const DenseArgs a{ static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(T), static_cast<std::uint32_t>(K / 32 * 34),
                           static_cast<std::uint32_t>(ld), static_cast<std::uint32_t>(N) };
        id<MTLComputeCommandEncoder> enc = tsg::metal::node_encoder().next(dev, { tsg::metal::range_of(x_id, floats((T - 1) * ld + K)), tsg::metal::range_of(w_id, static_cast<std::size_t>(N * (K / 32 * 34))) },
                                                                            { tsg::metal::range_of(y_id, floats(N * T)) });
        [enc setComputePipelineState:kernels.kernels[row_groups - 1]];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        tsg::metal::bind(enc, x_id, 1);
        tsg::metal::bind(enc, w_id, 2);
        tsg::metal::bind(enc, y_id, 3);
        [enc setThreadgroupMemoryLength:kernels.together() * static_cast<NSUInteger>(row_groups) * 512 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((N + kTileColumns - 1) / kTileColumns), 1, 1) threadsPerThreadgroup:kernels.threads()];
    }

    // ---- more rows than the few-row kernels': a prompt's, a wide batch's (tsg_step_rows.metal)

    std::int64_t tiles(std::int64_t n) { return (n + kRowTile - 1) / kRowTile; }
    std::size_t halves(std::int64_t n) { return static_cast<std::size_t>(n) * 2; }

    // A weight type of tsg_step_rows.metal's kernels and the bytes of K of its weights; null and 0 for any other. K-quants for dense
    // products alone.
    bool k_quant(int type) { return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K; }
    const char* rows_type(int type)
    {
        return type == GGML_TYPE_Q8_0 ? "q8" : type == GGML_TYPE_F32 ? "f32" : type == GGML_TYPE_F16 ? "f16" : type == GGML_TYPE_BF16 ? "bf16" : type == GGML_TYPE_Q6_K ? "q6"
            : type == GGML_TYPE_Q5_K ? "q5k" : type == GGML_TYPE_Q4_K ? "q4k" : nullptr;
    }
    // The bytes of a weight row of K inputs, 0 where the kernels do not take it: runs of 32 inputs, of which floats may end in a half.
    std::int64_t rows_type_bytes(int type, std::int64_t K)
    {
        if (K % 16 == 0 && (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) return K * (type == GGML_TYPE_F32 ? 4 : 2);
        if (type == GGML_TYPE_Q8_0) return K % 32 == 0 ? K / 32 * 34 : 0;
        return k_quant(type) && K % 256 == 0 ? K / 256 * (type == GGML_TYPE_Q6_K ? 210 : type == GGML_TYPE_Q5_K ? 176 : 144) : 0;
    }

    // The simdgroups that share a threadgroup's K inputs, a K-quant matrix's in whole blocks: as few as keep the GPU full, and a step's of one
    // tile of rows enough to keep the weights' reads going (measured on an M5 Pro, eng/metal-step-bench).
    int rows_simdgroups(int type, std::int64_t K, std::int64_t N, std::int64_t T)
    {
        const std::int64_t groups = tiles(N) * tiles(T);
        const bool q6 = type == GGML_TYPE_Q6_K;
        const std::int64_t s = !k_quant(type) ? groups > 1536 ? 1 : groups > 640 ? 2 : groups > 48 ? 4 : 8
            : T > kRowTile ? groups > (q6 ? 1536 : 128) ? 1 : groups > 64 ? 2 : 4 : groups > 48 && groups <= 512 && (!q6 || K < 3072) ? 2 : 4;
        return static_cast<int>(std::max<std::int64_t>(1, std::min(s, K / (k_quant(type) ? 256 : 32))));
    }

    // Whether a float matrix's product runs where the matrix lies (tsg_rows_direct): of tiles enough to fill the GPU, for fewer share K.
    // (On an M5 Pro 2,048 inputs to 256 columns of 1,200 rows took 47 us there and 57 in the other tiles, of 624 rows 40 and 30.)
    bool rows_direct(int type, std::int64_t N, std::int64_t T)
    {
        return (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F32) && N % 4 == 0 && ((N + 63) / 64) * ((T + 63) / 64) >= 64;
    }

    // TSG_GRAPH_HALF_ROWS: [K, T] halves in whole tiles of rows, then each row's scale.
    void run_half_rows(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *x = node->src[0], *gamma = node->src[1], *beta = node->src[2];
        if (x == nullptr || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 || x->ne[0] % 16 != 0 || node->type != GGML_TYPE_F16
            || node->ne[0] != x->ne[0] || node->ne[1] != tsg::metal_step_half_rows(x->ne[0], x->ne[1]) || !ggml_is_contiguous(node))
            throw std::runtime_error("rows of another shape");
        const std::int64_t K = x->ne[0], T = x->ne[1];
        const HalvesArgs a{ static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(x->nb[1] / sizeof(float)), static_cast<std::uint32_t>(T) };
        const ggml_metal_buffer_id from = bytes_of(x, kWho), to = bytes_of(node, kWho), scales = at(to, halves(K * tiles(T) * kRowTile));
        const Range rows = range_of(from, (T - 1) * x->nb[1] + floats(K)), result = range_of(to, ggml_nbytes(node));
        id<MTLComputeCommandEncoder> enc = nil;
        if (d.i0 == 0)
        {
            enc = node_encoder().next(dev, { rows }, { result });
            [enc setComputePipelineState:pipeline(s, "tsg_rows_halves", 1, false, 8)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setThreadgroupMemoryLength:8 * sizeof(float) atIndex:0];
        }
        else
        {
            for (const ggml_tensor* t : { gamma, beta })
                if (t == nullptr ? t == gamma : t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != K) throw std::runtime_error("a norm of another shape");
            const NormedArgs n{ a.K, a.ld, a.T, d.i0 == 2 ? 1u : 0u, d.f0 };
            const ggml_metal_buffer_id by = bytes_of(gamma, kWho), plus = beta != nullptr ? bytes_of(beta, kWho) : by;
            enc = node_encoder().next(dev, { rows, range_of(by, floats(K)), range_of(plus, floats(K)) }, { result });
            [enc setComputePipelineState:pipeline(s, "tsg_rows_normed", 1, false, 8, false, beta != nullptr ? 1 : 0)];
            [enc setBytes:&n length:sizeof(n) atIndex:0];
            bind(enc, by, 4);
            bind(enc, plus, 5);
            [enc setThreadgroupMemoryLength:24 * sizeof(float) atIndex:0];
        }
        bind(enc, from, 1);
        bind(enc, to, 2);
        bind(enc, scales, 3);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // The matrix w [K, N] times the T rows of a TSG_GRAPH_HALF_ROWS node, and what follows.
    void run_dense_halves(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *w = node->src[0], *x = node->src[1];
        const ggml_tensor *bias = (d.i1 & tsg::METAL_STEP_ROWS_BIAS) != 0 ? node->src[2] : nullptr;
        const ggml_tensor *residual = (d.i1 & tsg::METAL_STEP_ROWS_RESIDUAL) != 0 ? node->src[bias != nullptr ? 3 : 2] : nullptr;
        const std::int64_t K = w->ne[0], N = w->ne[1], T = d.i2 > 0 ? d.i2 : node->ne[1];
        const bool half_sums = node->type == GGML_TYPE_F16, next = d.i2 > 0;   // next: the half rows of the next product
        if (w->ne[2] != 1 || w->ne[3] != 1 || (node->type != GGML_TYPE_F32 && !half_sums) || node->ne[0] != N || !ggml_is_contiguous(node) || !ggml_is_contiguous(x)
            || !tsg::metal_step_takes_rows(w->type, K, N, static_cast<std::int64_t>(w->nb[1]), T) || x->ne[0] != K || x->ne[1] != tsg::metal_step_half_rows(K, T)
            || (next && (!half_sums || node->ne[1] != tsg::metal_step_half_rows(N, T))) || (d.i1 != 0 && N % 4 != 0)
            || ((d.i1 & tsg::METAL_STEP_ROWS_SQUARED) != 0 && (!next || !(d.f0 > 0.0f && d.f0 < 0x1p50f))))
            throw std::runtime_error("a dense product of another shape");
        const std::pair<const ggml_tensor*, std::int64_t> added[] = { { bias, N }, { residual, N * T } };
        for (const auto& [t, n] : added)
            if (t != nullptr && (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != n)) throw std::runtime_error("a dense product with a sum of another shape");
        const RowsArgs a{ static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(T), static_cast<std::uint32_t>(w->nb[1]), static_cast<std::uint32_t>(N), d.f0,
                          (d.i1 & tsg::METAL_STEP_ROWS_SQUARED) != 0 ? std::ldexp(1.0f, 14 - std::ilogb(d.f0 * d.f0)) : 1.0f };   // squares below 2^15
        const bool direct = s.direct && rows_direct(w->type, N, T);
        const int groups = direct ? 2 : rows_simdgroups(w->type, K, N, T), then = d.i1 | (next ? 8 : 0);
        const ggml_metal_buffer_id h = bytes_of(x, kWho), weights = bytes_of(w, kWho), y = bytes_of(node, kWho), b = bias != nullptr ? bytes_of(bias, kWho) : h, r = residual != nullptr ? bytes_of(residual, kWho) : h;
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(h, ggml_nbytes(x)), range_of(weights, static_cast<std::size_t>(N) * w->nb[1]), range_of(b, bias != nullptr ? floats(N) : 1),
            range_of(r, residual != nullptr ? floats(N * T) : 1) }, { range_of(y, ggml_nbytes(node)) });
        const std::string kernel = std::string(direct ? "tsg_rows_direct_" : "tsg_rows_dense_") + rows_type(w->type) + (half_sums ? "_halves" : "");
        [enc setComputePipelineState:direct ? pipeline(s, kernel, 1, false, 2, false, then)
                                            : pipeline(s, kernel, groups, N % kRowTile != 0, 0, K % 32 != 0, then, k_quant(w->type) && T <= kRowTile / 2)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, h, 1);
        bind(enc, weights, 2);
        bind(enc, y, 3);
        bind(enc, at(h, halves(K * tiles(T) * kRowTile)), 4);
        bind(enc, b, 5);
        bind(enc, r, 6);
        bind(enc, next ? at(y, halves(N * tiles(T) * kRowTile)) : y, 7);
        if (direct)
        {
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((T + 63) / 64), static_cast<NSUInteger>((N + 63) / 64), 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(groups) * 4096 atIndex:0];
        if (k_quant(w->type)) [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(groups) * 2048 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tiles(T)), static_cast<NSUInteger>(tiles(N)), 1) threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(32 * groups), 1, 1)];
    }

    void run_dense(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        const ggml_tensor *w = node->src[0], *x = node->src[1];
        if (w != nullptr && x != nullptr && x->type == GGML_TYPE_F16) return run_dense_halves(s, dev, node, d);
        if (w == nullptr || x == nullptr || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != w->ne[0] || x->ne[2] != 1 || x->ne[3] != 1
            || w->ne[2] != 1 || w->ne[3] != 1 || node->type != GGML_TYPE_F32 || node->ne[0] != w->ne[1] || node->ne[1] != x->ne[1] || !ggml_is_contiguous(node)
            || !tsg::metal_step_takes_dense(w->type, w->ne[0], w->ne[1], static_cast<std::int64_t>(w->nb[1]), x->ne[1]))
            throw std::runtime_error("a dense product of another shape");
        encode_dense(s, dev, tsg::metal::bytes_of(x, kWho), static_cast<std::int64_t>(x->nb[1] / sizeof(float)), tsg::metal::bytes_of(w, kWho),
                     tsg::metal::bytes_of(node, kWho), w->ne[0], w->ne[1], x->ne[1]);
    }

    // ---- a prompt's delta-net mixer in blocks of 16 rows (tsg_gdn_blocks.metal)

    std::int64_t gdn_blocks(std::int64_t rows) { return (rows + kGdnRows - 1) / kGdnRows; }

    // The blocks of a pass: rows enough that its launches cost little, few enough that what lies between its kernels stays in the caches.
    std::int64_t gdn_pass_blocks(std::int64_t rows)
    {
        const std::int64_t passes = std::max<std::int64_t>(1, (rows + kGdnPass / 2) / kGdnPass);
        return (gdn_blocks(rows) + passes - 1) / passes;
    }

    // What a TSG_GRAPH_GDN_BLOCKS node holds: every block's outputs, then a pass's keys, values, gates and solutions, then the window's
    // next inputs. In bytes, each part on 256.
    struct GdnLayout
    {
        std::size_t keys, values, gates, solutions, tail, bytes;
        explicit GdnLayout(const tsg::MetalStepGdn& g)
        {
            const std::size_t pass = static_cast<std::size_t>(gdn_pass_blocks(g.rows)), hk = static_cast<std::size_t>(g.key_heads), hv = static_cast<std::size_t>(g.value_heads);
            bytes = halves(gdn_blocks(g.rows) * kGdnRows * g.value_heads * kGdnWidth);
            const auto place = [&](std::size_t n) { const std::size_t from = (bytes + 255) & ~std::size_t(255); bytes = from + n; return from; };
            keys = place(pass * halves(static_cast<std::int64_t>(hk) * 2 * kGdnRows * kGdnWidth));
            values = place(pass * halves(static_cast<std::int64_t>(hv) * kGdnRows * kGdnWidth));
            gates = place(pass * hv * kGdnRows * 2 * sizeof(float));
            solutions = place(pass * hv * kGdnSolution);
            tail = place((2 * hk + hv) * kGdnWidth * 3 * sizeof(float));
        }
    };

    // TSG_GRAPH_GDN_BLOCKS: the recurrence's outputs, as its scan leaves them, with the state and the convolution's window moved on.
    void run_gdn_blocks(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const tsg::MetalStepGdn g{ d.i0, d.i1, d.i2 };
        const std::int64_t hk = g.key_heads, hv = g.value_heads, T = g.rows, V = hv * kGdnWidth, channels = 2 * hk * kGdnWidth + V;
        const std::int64_t elements[] = { channels * T, hv * T, hv * T, 4 * channels, hv, hv, 3 * channels, kGdnWidth * V };
        for (int i = 0; i < 8; ++i)
            if (const ggml_tensor* t = node->src[i]; t == nullptr || (t->type != GGML_TYPE_F32 && !(i == 0 && t->type == GGML_TYPE_F16)) || !ggml_is_contiguous(t) || ggml_nelements(t) != elements[i])
                throw std::runtime_error("a delta-net layer of another shape");
        const GdnLayout l(g);
        if (!tsg::metal_step_takes_gdn(g) || !gdn_blocks_ready(s, dev) || node->type != GGML_TYPE_F16 || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("a delta-net layer the kernels do not take");
        const bool half_rows = node->src[0]->type == GGML_TYPE_F16;
        const ggml_metal_buffer_id qkv = bytes_of(node->src[0], kWho), alpha = bytes_of(node->src[1], kWho), beta = bytes_of(node->src[2], kWho), taps = bytes_of(node->src[3], kWho),
            dt = bytes_of(node->src[4], kWho), rate = bytes_of(node->src[5], kWho), window = bytes_of(node->src[6], kWho), state = bytes_of(node->src[7], kWho), out = bytes_of(node, kWho),
            keys = at(out, l.keys), values = at(out, l.values), gates = at(out, l.gates), solutions = at(out, l.solutions), tail = at(out, l.tail);
        const std::int64_t all = gdn_blocks(T), pass = gdn_pass_blocks(T);
        const NSUInteger solvers = static_cast<NSUInteger>((hv / hk + 1) / 2);
        for (std::int64_t first = 0; first < all; first += pass)
        {
            const std::int64_t blocks = std::min(pass, all - first), from = first * kGdnRows, rows = std::min(T - from, blocks * kGdnRows);
            const bool last = first + blocks == all;
            const GdnArgs a{ static_cast<std::uint32_t>(T), static_cast<std::uint32_t>(hk), static_cast<std::uint32_t>(hv), static_cast<std::uint32_t>(channels), d.f0,
                             static_cast<std::uint32_t>(blocks - 1), static_cast<std::uint32_t>(from), 0 };
            const Range rkeys = range_of(keys, halves(blocks * hk * 2 * kGdnRows * kGdnWidth)), rvalues = range_of(values, halves(blocks * V * kGdnRows)),
                rgates = range_of(gates, floats(blocks * hv * kGdnRows * 2)), rsolutions = range_of(solutions, static_cast<std::size_t>(blocks * hv) * kGdnSolution),
                rtail = range_of(tail, floats(channels * 3)), rwindow = range_of(window, floats(channels * 3)), rstate = range_of(state, floats(kGdnWidth * V));
            const std::int64_t before = from == 0 ? 0 : 3;   // the convolution's rows of the pass before
            const std::size_t value = half_rows ? sizeof(std::uint16_t) : sizeof(float);
            const Range rqkv = range_from(qkv, static_cast<std::size_t>((from - before) * channels) * value, static_cast<std::size_t>((rows + before) * channels) * value);

            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { rqkv, rwindow, range_of(taps, floats(4 * channels)), range_of(alpha, floats(T * hv)), range_of(beta, floats(T * hv)),
                range_of(dt, floats(hv)), range_of(rate, floats(hv)) }, { rkeys, rvalues, rgates, rtail });
            [enc setComputePipelineState:pipeline(s, half_rows ? "tsg_gdn_blocks_inputs_f16" : "tsg_gdn_blocks_inputs_f32", 1, false, 8)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, qkv, 1); bind(enc, window, 2); bind(enc, taps, 3); bind(enc, alpha, 4); bind(enc, beta, 5); bind(enc, dt, 6); bind(enc, rate, 7);
            bind(enc, keys, 8); bind(enc, values, 9); bind(enc, gates, 10); bind(enc, tail, 11);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hk + hv / 2), static_cast<NSUInteger>(blocks), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc = node_encoder().next(dev, { rkeys, rgates }, { rsolutions });
            [enc setComputePipelineState:pipeline(s, "tsg_gdn_blocks_solve", 1, false, static_cast<int>(solvers))];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, keys, 1); bind(enc, gates, 2); bind(enc, solutions, 3);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hk), static_cast<NSUInteger>(blocks), 1) threadsPerThreadgroup:MTLSizeMake(32 * solvers, 1, 1)];
            if (last)
            {
                enc = node_encoder().next(dev, { rtail }, { rwindow });
                [enc setComputePipelineState:pipeline(s, "tsg_gdn_blocks_history", 1, false, 8)];
                bind(enc, tail, 0); bind(enc, window, 1);
                [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(channels * 3), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            const ggml_metal_buffer_id to = at(out, halves(from * V));
            enc = node_encoder().next(dev, { rkeys, rvalues, rsolutions, rstate }, { rstate, range_of(to, halves(blocks * kGdnRows * V)) });
            [enc setComputePipelineState:pipeline(s, "tsg_gdn_blocks_scan", 1, false)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, keys, 1); bind(enc, values, 2); bind(enc, solutions, 3); bind(enc, state, 4); bind(enc, to, 5);
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(V / 16), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        s.gdn_layers.fetch_add(1, std::memory_order_relaxed);
    }

    // TSG_GRAPH_GDN_OUTPUTS: the mixer's rows [V, T] from such a node's outputs, or the halves that a dense product of them takes.
    void run_gdn_outputs(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *o = node->src[0], *z = node->src[1], *gamma = node->src[2];
        const std::int64_t hv = d.i0, T = d.i1, V = hv * kGdnWidth;
        const bool half_rows = node->type == GGML_TYPE_F16, half_gates = z != nullptr && z->type == GGML_TYPE_F16;
        if (o == nullptr || z == nullptr || gamma == nullptr || o->type != GGML_TYPE_F16 || (z->type != GGML_TYPE_F32 && !half_gates) || gamma->type != GGML_TYPE_F32 || (half_rows && d.i2 != 0)
            || !ggml_is_contiguous(o) || !ggml_is_contiguous(z) || !ggml_is_contiguous(gamma) || !ggml_is_contiguous(node) || ggml_nelements(z) != V * T || ggml_nelements(gamma) != kGdnWidth
            || node->ne[0] != V || node->ne[1] != (half_rows ? tsg::metal_step_half_rows(V, T) : T) || (!half_rows && node->type != GGML_TYPE_F32)
            || ggml_nbytes(o) < halves(gdn_blocks(T) * kGdnRows * V))
            throw std::runtime_error("delta-net outputs of another shape");
        const std::int64_t blocks = half_rows ? tiles(T) * (kRowTile / kGdnRows) : gdn_blocks(T);
        const GdnArgs a{ static_cast<std::uint32_t>(T), 0, static_cast<std::uint32_t>(hv), 0, d.f0, static_cast<std::uint32_t>(blocks - 1), 0, d.i2 != 0 ? 1u : 0u };
        const ggml_metal_buffer_id from = bytes_of(o, kWho), gate = bytes_of(z, kWho), norm = bytes_of(gamma, kWho), to = bytes_of(node, kWho);
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(from, halves(gdn_blocks(T) * kGdnRows * V)), range_of(gate, ggml_nbytes(z)), range_of(norm, floats(kGdnWidth)) },
            { range_of(to, ggml_nbytes(node)) });
        [enc setComputePipelineState:pipeline(s, std::string("tsg_gdn_blocks_outputs_") + (half_gates ? "f16" : "f32") + (half_rows ? "_halves" : ""), 1, false, 4)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, from, 1); bind(enc, gate, 2); bind(enc, norm, 3); bind(enc, to, 4);
        bind(enc, half_rows ? at(to, halves(V * tiles(T) * kRowTile)) : to, 5);
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hv), static_cast<NSUInteger>(blocks), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // ---- a step's expert layer (TSG_GRAPH_STEP_MOE)

    int k_bits(int type) { return type == GGML_TYPE_Q4_K ? 4 : type == GGML_TYPE_Q5_K ? 5 : type == GGML_TYPE_Q6_K ? 6 : 0; }

    // The halves of a prepared row of K inputs (tsg_step_prepared).
    std::int64_t prepared(std::int64_t K) { return (2 * K + 2 * (K / 32) + 2 * (K / 256) + 7) & ~std::int64_t(7); }

    // The simdgroups that share an expert product's sums: every other one of its blocks each at two, and so on.
    int expert_simdgroups(std::int64_t K, int most)
    {
        int s = most;
        while (s > 1 && K / 256 < s) s /= 2;
        return s;
    }

    // As `sharing_kernels`, of the experts' products in a K-quant `type`, whose kernels have the number in their names.
    const Sharing& sharing_experts(State& s, const char* name, int type, int most, int sums)
    {
        Sharing& k = s.sharing[{ name, type, most, sums, false }];
        k.sums = sums;
        for (int n = most; k.simdgroups == 0; n /= 2)
        {
            const std::string kernel = std::string(name) + std::to_string(k_bits(type)) + "_" + std::to_string(kExpertColumns) + "_" + std::to_string(n);
            k.kernels[0] = n > 1 ? compiled(s, kernel, 1, false) : pipeline(s, kernel, 1, false, sums);
            if (has_room(kernel, k.kernels[0], n * sums)) k.simdgroups = n;
        }
        return k;
    }

    // What lies between the passes, behind the node's output rows.
    struct MoeLayout
    {
        std::size_t logits, weights, tiles, grids, x, inner, inner_halves, products, shared_inner, shared, gate, bytes;
        explicit MoeLayout(const tsg::MetalStepMoe& m)
        {
            const std::int64_t pairs = m.rows * m.routes;
            std::size_t end = floats(m.hidden * m.rows);
            const auto place = [&](std::size_t n) { const std::size_t from = (end + 255) & ~std::size_t(255); end = from + n; return from; };
            logits = place(floats(m.experts * m.rows));
            weights = place(floats(pairs));
            tiles = place(static_cast<std::size_t>(pairs) * sizeof(MoeTile));
            grids = place(6 * sizeof(std::uint32_t));
            x = place(static_cast<std::size_t>(m.rows * prepared(m.hidden)) * 2);
            inner = place(floats(pairs * m.inner));
            inner_halves = place(static_cast<std::size_t>(pairs * prepared(m.inner)) * 2);
            products = place(floats(pairs * m.hidden));
            shared_inner = place(floats(m.rows * m.shared_inner));
            shared = place(m.shared_inner > 0 ? floats(m.rows * m.hidden) : 0);
            gate = place(m.shared_inner > 0 ? floats(m.rows) : 0);
            bytes = end;
        }
    };

    void run_moe(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *x = node->src[0], *router = node->src[1], *gate = node->src[2], *up = node->src[3], *down = node->src[4];
        const bool has_router = (d.i2 & tsg::METAL_STEP_MOE_ROUTER) != 0, has_shared = (d.i2 & tsg::METAL_STEP_MOE_SHARED) != 0;
        const ggml_tensor *shared_gate = node->src[5], *shared_up = node->src[6], *shared_down = node->src[7], *shared_scale = node->src[8];
        if (x == nullptr || router == nullptr || gate == nullptr || up == nullptr || down == nullptr
            || (has_shared && (shared_gate == nullptr || shared_up == nullptr || shared_down == nullptr || shared_scale == nullptr)))
            throw std::runtime_error("an expert layer without its operands");
        tsg::MetalStepMoe m;
        m.hidden = gate->ne[0]; m.inner = gate->ne[1]; m.experts = gate->ne[2]; m.rows = d.i0; m.routes = d.i1;
        m.gate_type = gate->type; m.down_type = down->type;
        m.gate_row_bytes = static_cast<std::int64_t>(gate->nb[1]); m.gate_expert_bytes = static_cast<std::int64_t>(gate->nb[2]);
        m.down_row_bytes = static_cast<std::int64_t>(down->nb[1]); m.down_expert_bytes = static_cast<std::int64_t>(down->nb[2]);
        m.shared_inner = has_shared ? shared_gate->ne[1] : 0;
        const MoeLayout l(m);
        if (!tsg::metal_step_takes_moe(m) || x->ne[0] != m.hidden || x->ne[1] != m.rows || node->ne[0] != m.hidden || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("an expert layer of another shape");
        const std::int64_t H = m.hidden, F = m.inner, E = m.experts, T = m.rows, R = m.routes, P = T * R, ld = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
        const auto u = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };
        const auto count = [](std::int64_t v) { return static_cast<NSUInteger>(v); };
        NodeEncoder& encoder = node_encoder();
        const ggml_metal_buffer_id x_id = bytes_of(x, kWho), out = bytes_of(node, kWho), router_id = bytes_of(router, kWho);
        const Range x_rows = range_of(x_id, floats((T - 1) * ld + H));
        const auto here = [&](std::size_t from, std::size_t n) { return range_of(at(out, from), n); };
        const Range logits = has_router ? here(l.logits, floats(E * T)) : range_of(router_id, ggml_nbytes(router)), weights = here(l.weights, floats(P)),
                    tiles = here(l.tiles, static_cast<std::size_t>(P) * sizeof(MoeTile)), grids = here(l.grids, 6 * sizeof(std::uint32_t)),
                    halves = here(l.x, static_cast<std::size_t>(T * prepared(H)) * 2), inner = here(l.inner, floats(P * F)),
                    inner_halves = here(l.inner_halves, static_cast<std::size_t>(P * prepared(F)) * 2), products = here(l.products, floats(P * H)),
                    shared_inner = here(l.shared_inner, floats(T * m.shared_inner)), shared = here(l.shared, has_shared ? floats(T * H) : 0),
                    gates = here(l.gate, has_shared ? floats(T) : 0), result = here(0, floats(T * H));
        const auto start = [&](std::initializer_list<Range> reads, std::initializer_list<Range> writes, id<MTLComputePipelineState> kernel, const void* args, std::size_t bytes) {
            id<MTLComputeCommandEncoder> enc = encoder.next(dev, reads, writes);
            [enc setComputePipelineState:kernel];
            [enc setBytes:args length:bytes atIndex:0];
            return enc;
        };
        const auto split = [&](const ggml_metal_buffer_id& from, const Range& reads, std::int64_t row, std::size_t to, const Range& writes, std::int64_t K, std::int64_t rows) {
            const SplitArgs a{ u(K), u(row) };
            id<MTLComputeCommandEncoder> enc = start({ reads }, { writes }, pipeline(s, "tsg_step_split", 1, false), &a, sizeof(a));
            bind(enc, from, 1);
            bind(enc, at(out, to), 2);
            [enc dispatchThreadgroups:MTLSizeMake(count(K / 256), count(rows), 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };
        const auto float_rows = [&](const ggml_tensor* w, std::int64_t N, std::size_t to, const Range& writes) {
            const FloatRowsArgs a{ u(H), u(N), u(T), u(ld), u(N) };
            const int groups = expert_simdgroups(H, 4), row_groups = T <= 4 ? 4 : T <= 8 ? 8 : 16;
            id<MTLComputeCommandEncoder> enc = start({ x_rows, range_of(bytes_of(w, kWho), floats(H * N)) }, { writes },
                                                     pipeline(s, "tsg_step_float_rows_" + std::to_string(row_groups), groups, false), &a, sizeof(a));
            bind(enc, x_id, 1);
            bind(enc, bytes_of(w, kWho), 2);
            bind(enc, at(out, to), 3);
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(groups * row_groups) * 16 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(count((N + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(32 * groups), 1, 1)];
        };

        split(x_id, x_rows, ld, l.x, halves, H, T);
        if (has_router) float_rows(router, E, l.logits, logits);
        if (has_shared) float_rows(shared_scale, 1, l.gate, gates);

        const int gated_groups = expert_simdgroups(H, 8), down_groups = expert_simdgroups(F, 2);
        {
            const SelectArgs a{ u(T), u(E), u(R), (d.i2 & tsg::METAL_STEP_MOE_NORMALIZE) != 0 ? 1u : 0u,
                                has_router ? u(E) : static_cast<std::uint32_t>(router->nb[1] / sizeof(float)), u(F / kExpertColumns), u(H / kExpertColumns), d.f0, d.f1 };
            id<MTLComputeCommandEncoder> enc = start({ logits }, { weights, tiles, grids },
                                                     pipeline(s, E <= 128 ? "tsg_step_select_1" : E <= 256 ? "tsg_step_select_2" : E <= 512 ? "tsg_step_select_4" : "tsg_step_select_8",
                                                              1, false, static_cast<int>(kMoeRows)), &a, sizeof(a));
            bind(enc, has_router ? at(out, l.logits) : router_id, 1);
            bind(enc, at(out, l.weights), 2);
            bind(enc, at(out, l.tiles), 3);
            bind(enc, at(out, l.grids), 4);
            [enc setThreadgroupMemoryLength:kMoePairs * sizeof(std::uint32_t) atIndex:0];
            [enc setThreadgroupMemoryLength:kMoeRows * sizeof(std::uint32_t) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(count(32 * T), 1, 1)];
        }
        if (has_shared)
        {
            const std::int64_t N = m.shared_inner;
            const Sharing& kernels = sharing_kernels(s, kDenseGated, std::min(dense_simdgroups(H, 2 * N), 16), 2, N % kTileColumns != 0);
            const int row_groups = T <= 8 ? 1 : 2;
            const DenseArgs a{ u(H), u(N), u(T), u(H / 32 * 34), u(ld), u(N) };
            id<MTLComputeCommandEncoder> enc = start({ x_rows, range_of(bytes_of(shared_gate, kWho), ggml_nbytes(shared_gate)), range_of(bytes_of(shared_up, kWho), ggml_nbytes(shared_up)) },
                                                     { shared_inner }, kernels.kernels[row_groups - 1], &a, sizeof(a));
            bind(enc, x_id, 1);
            bind(enc, bytes_of(shared_gate, kWho), 2);
            bind(enc, bytes_of(shared_up, kWho), 3);
            bind(enc, at(out, l.shared_inner), 4);
            [enc setThreadgroupMemoryLength:kernels.together() * static_cast<NSUInteger>(row_groups) * 512 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(count((N + kTileColumns - 1) / kTileColumns), 1, 1) threadsPerThreadgroup:kernels.threads()];
        }
        const auto experts = [&](const char* name, int type, int most, int sums, const ExpertArgs& a, std::size_t from, const Range& reads,
                                 std::initializer_list<const ggml_tensor*> stacks, std::size_t to, const Range& writes, std::size_t grid) {
            const ggml_tensor *first = *stacks.begin(), *last = *(stacks.end() - 1);
            const Sharing& kernel = sharing_experts(s, name, type, most, sums);
            id<MTLComputeCommandEncoder> enc = start({ reads, tiles, grids, range_of(bytes_of(first, kWho), ggml_nbytes(first)), range_of(bytes_of(last, kWho), ggml_nbytes(last)) }, { writes },
                                                     kernel.kernels[0], &a, sizeof(a));
            bind(enc, at(out, from), 1);
            int index = 2;
            for (const ggml_tensor* stack : stacks) bind(enc, bytes_of(stack, kWho), index++);
            bind(enc, at(out, l.tiles), 4);
            bind(enc, at(out, to), 5);
            [enc setThreadgroupMemoryLength:kernel.together() * static_cast<NSUInteger>(kExpertColumns / 16) * 512 atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) out.metal indirectBufferOffset:out.offs + l.grids + grid
                                  threadsPerThreadgroup:kernel.threads()];
        };
        experts("tsg_step_gated_", gate->type, gated_groups, 2, { static_cast<std::uint64_t>(gate->nb[2]), u(H), u(F), u(R), static_cast<std::uint32_t>(gate->nb[1]) },
                l.x, halves, { gate, up }, l.inner, inner, 0);
        split(at(out, l.inner), inner, F, l.inner_halves, inner_halves, F, P);
        if (has_shared)
            encode_dense(s, dev, at(out, l.shared_inner), m.shared_inner, bytes_of(shared_down, kWho), at(out, l.shared), m.shared_inner, H, T);
        experts("tsg_step_down_", down->type, down_groups, 1, { static_cast<std::uint64_t>(down->nb[2]), u(F), u(H), u(R), static_cast<std::uint32_t>(down->nb[1]) },
                l.inner_halves, inner_halves, { down }, l.products, products, 3 * sizeof(std::uint32_t));
        {
            const CombineArgs a{ u(H), u(R), has_shared ? 1u : 0u };
            id<MTLComputeCommandEncoder> enc = start({ products, weights, shared, gates }, { result }, pipeline(s, "tsg_step_combine", 1, false, 8), &a, sizeof(a));
            bind(enc, at(out, l.products), 1);
            bind(enc, at(out, l.weights), 2);
            bind(enc, at(out, has_shared ? l.shared : l.products), 3);
            bind(enc, at(out, has_shared ? l.gate : l.weights), 4);
            bind(enc, out, 5);
            [enc dispatchThreads:MTLSizeMake(count(H / 4), count(T), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // ---- a step's hyper-connections (TSG_GRAPH_STEP_HC_READ, TSG_GRAPH_STEP_HC_WRITE)

    std::size_t lines(std::size_t n) { return (n + 255) & ~std::size_t(255); }

    // Streams of more rows than the few-row kernels' as tsg_rows_hc_streams leaves them, from byte `from` of a node on: every stream's unit and factor,
    // and the streams as halves, in the whole tiles of rows that the products take.
    struct HcHalves
    {
        std::size_t units = 0, factors = 0, streams = 0, end = 0;
        HcHalves(const tsg::MetalStepHc& h, std::int64_t rows, std::size_t from)
        {
            units = lines(from);
            factors = lines(units + floats(h.hc * rows));
            streams = lines(factors + floats(h.hc * rows));
            end = streams + halves(h.hidden * h.hc * tiles(rows) * kRowTile);
        }
    };
    // Those of a write, behind the streams as floats where it leaves them too.
    HcHalves hc_left(const tsg::MetalStepHc& h, int leaves) { return HcHalves(h, h.rows, (leaves & tsg::METAL_STEP_HC_FLOATS) != 0 ? floats(h.hidden * h.hc * h.rows) : 0); }

    // Behind a read's mix: the write's weights, the gates' low-rank inputs, the streams' squares or, past the few rows, their halves where no
    // write left them, and the mix as the halves that its dense products take.
    struct HcLayout
    {
        std::size_t weights, low, squares, own, mix, bytes;
        explicit HcLayout(const tsg::MetalStepHc& h)
        {
            std::size_t end = floats(h.hidden * h.rows);
            const auto place = [&](std::size_t n) { const std::size_t from = lines(end); end = from + n; return from; };
            weights = place(floats(h.hc * h.rows));
            const bool few = h.rows <= kDenseRows;
            low = place(few ? floats(h.rank * h.rows) : halves(h.rank * tiles(at_a_time(h)) * kRowTile));
            squares = place(few ? floats(h.hc * h.rows) : 0);
            own = place(few || h.given ? 0 : HcHalves(h, at_a_time(h), 0).end);
            mix = place(few || (h.leaves & tsg::METAL_STEP_HC_HALVES) == 0 ? 0 : halves(h.hidden * tsg::metal_step_half_rows(h.hidden, h.rows)));
            bytes = end;
        }
        static std::int64_t at_a_time(const tsg::MetalStepHc& h) { return h.given ? h.rows : std::min(h.rows, kHcBlock); }
    };

    void encode_hc_streams(State& s, ggml_metal_device_t dev, const HcArgs& a, const char* name, const ggml_metal_buffer_id& streams, const ggml_metal_buffer_id& block,
                           const ggml_metal_buffer_id& weights, const ggml_metal_buffer_id& out, const ggml_metal_buffer_id& squares, bool write)
    {
        using namespace tsg::metal;
        const std::size_t row = floats(static_cast<std::int64_t>(a.n) * a.hc), all = row * a.T;
        id<MTLComputePipelineState> kernel = pipeline(s, name, 1, false, 8);
        id<MTLComputeCommandEncoder> enc = write
            ? node_encoder().next(dev, { range_of(streams, all), range_of(block, floats(static_cast<std::int64_t>(a.n) * a.T)), range_of(weights, floats(static_cast<std::int64_t>(a.hc) * a.T)) },
                                  { range_of(out, all), range_of(squares, floats(static_cast<std::int64_t>(a.hc) * a.T)) })
            : node_encoder().next(dev, { range_of(streams, all) }, { range_of(squares, floats(static_cast<std::int64_t>(a.hc) * a.T)) });
        [enc setComputePipelineState:kernel];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, streams, 1);
        bind(enc, block, 2);
        bind(enc, weights, 3);
        bind(enc, out, 4);
        bind(enc, squares, 5);
        [enc setThreadgroupMemoryLength:8 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(a.hc, a.T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // The pass over the streams of T rows (tsg_rows_hc_streams), `then` what it does: the operands it has no use for stay unset.
    enum HcPassPart { HC_FROM_HALVES = 1, HC_ADDS_BLOCK = 2, HC_LEAVES_FLOATS = 4, HC_LEAVES_HALVES = 8 };
    struct HcPass { ggml_metal_buffer_id streams, units, block, weights, floats, halves, new_units, factors; };
    void encode_hc_pass(State& s, ggml_metal_device_t dev, const tsg::MetalStepHc& h, std::int64_t T, float eps, int then, const HcPass& p)
    {
        using namespace tsg::metal;
        const std::size_t all = floats(h.hidden * h.hc * T), few = floats(h.hc * T);
        const HcArgs a{ static_cast<std::uint32_t>(h.hidden), static_cast<std::uint32_t>(h.hc), static_cast<std::uint32_t>(T), 0, eps, 0, 0.0f };
        struct Operand { ggml_metal_buffer_id id; std::size_t bytes; bool used, written; };
        const Operand operands[] = {
            { p.streams, (then & HC_FROM_HALVES) != 0 ? all / 2 : all, true, false }, { p.units, few, (then & HC_FROM_HALVES) != 0, false },
            { p.block, floats(h.hidden * T), (then & HC_ADDS_BLOCK) != 0, false }, { p.weights, few, (then & HC_ADDS_BLOCK) != 0, false },
            { p.floats, all, (then & HC_LEAVES_FLOATS) != 0, true }, { p.halves, all / 2, (then & HC_LEAVES_HALVES) != 0, true },
            { p.new_units, few, (then & HC_LEAVES_HALVES) != 0, true }, { p.factors, few, (then & HC_LEAVES_HALVES) != 0, true } };
        std::vector<Range> reads, writes;
        for (const Operand& o : operands)
            if (o.used) (o.written ? writes : reads).push_back(range_of(o.id, o.bytes));
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, reads, writes);
        [enc setComputePipelineState:pipeline(s, h.hidden <= 2048 ? "tsg_rows_hc_streams_2" : h.hidden <= 4096 ? "tsg_rows_hc_streams_4" : "tsg_rows_hc_streams_8", 1, false, 8, false, then)];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        int index = 1;
        for (const Operand& o : operands) bind(enc, o.used ? o.id : p.streams, index++);
        [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(h.hc / 2 * 8) * 4 * sizeof(float) atIndex:0];   // (eight sums of each two streams at the most)
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // The write whose node t is, of these rows and streams, leaves halves.
    bool hc_leaves_halves(const ggml_tensor* t, const tsg::MetalStepHc& h)
    {
        const tsg_dsv4_fused_desc* d = tsg::metal::own_desc(t);
        return d != nullptr && d->kind == TSG_GRAPH_STEP_HC_WRITE && d->i0 == h.hidden && d->i1 == h.hc && d->i5 == h.rows && (d->i4 & tsg::METAL_STEP_HC_HALVES) != 0;
    }

    void run_hc_write(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *streams = node->src[0], *block = node->src[1], *weights = node->src[2];
        if (streams == nullptr || block == nullptr || weights == nullptr) throw std::runtime_error("a hyper-connection write without its operands");
        const bool given = d.i3 == 2;
        const tsg::MetalStepHc h{ d.i0, d.i1, 32, d.i5, given, d.i4 };
        const std::int64_t width = h.hidden * h.hc;
        const std::size_t all = floats(width * h.rows);
        if (!tsg::metal_step_takes_hc(h) || (given ? !hc_leaves_halves(streams, h) : ggml_nbytes(streams) != all) || ggml_nbytes(block) != floats(h.hidden * h.rows)
            || ggml_nbytes(weights) != floats(h.hc * h.rows) || node->ne[0] != width || node->ne[1] < tsg::metal_step_hc_write_rows(h))
            throw std::runtime_error("a hyper-connection write of another shape");
        const ggml_metal_buffer_id out = bytes_of(node, kWho), x = bytes_of(streams, kWho), b = bytes_of(block, kWho), w = bytes_of(weights, kWho);
        if (!tsg::metal_step_hc_in_halves(h))
        {
            const HcArgs a{ static_cast<std::uint32_t>(h.hidden), static_cast<std::uint32_t>(h.hc), static_cast<std::uint32_t>(h.rows), 0, d.f0, 0, 0.0f };
            return encode_hc_streams(s, dev, a, "tsg_step_hc_write", x, b, w, out, at(out, all), true);
        }
        HcPass p{ x, { }, b, w, out, { }, { }, { } };
        int then = HC_ADDS_BLOCK | ((d.i4 & tsg::METAL_STEP_HC_FLOATS) != 0 ? HC_LEAVES_FLOATS : 0);
        if (given)
        {
            const HcHalves before = hc_left(h, own_desc(streams)->i4);
            then |= HC_FROM_HALVES;
            p.streams = at(x, before.streams);
            p.units = at(x, before.units);
        }
        if ((d.i4 & tsg::METAL_STEP_HC_HALVES) != 0)
        {
            const HcHalves left = hc_left(h, d.i4);
            then |= HC_LEAVES_HALVES;
            p.halves = at(out, left.streams);
            p.new_units = at(out, left.units);
            p.factors = at(out, left.factors);
        }
        encode_hc_pass(s, dev, h, h.rows, d.f0, then, p);
    }

    // Behind a TSG_GRAPH_STEP_NGRAM node's streams: every row's gate and factor, two floats a stream, and the rows that will be the sequences'
    // histories.
    struct NgramLayout
    {
        std::size_t gates, pasts, past, bytes;   // `past`: of a sequence
        NgramLayout(const tsg::MetalStepHc& h, const tsg::MetalStepNgram& l)
        {
            const std::int64_t width = h.hidden * h.hc;
            gates = lines(floats(width * h.rows));
            pasts = lines(gates + 2 * floats(h.hc * h.rows));
            past = floats(width * (l.taps - 1) * l.distance);
            bytes = pasts + l.sequences.size() * past;
        }
    };

    // tsg_step_ngram.metal's argument block, byte for byte.
    struct NgramArgs { std::uint32_t n, hc, first, rows, taps, distance, past; float eps, floor; };

    void run_ngram(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const auto* l = static_cast<const tsg::MetalStepNgram*>(d.object);
        for (int i = 0; i < 7; i++)
            if (l == nullptr || node->src[i] == nullptr) throw std::runtime_error("an n-gram layer without its operands");
        const ggml_tensor *streams = node->src[0], *value = node->src[1], *key = node->src[2];
        const tsg::MetalStepHc h{ d.i0, d.i1, 32, ggml_nelements(value) / d.i0 };
        const std::int64_t width = h.hidden * h.hc, past_rows = (l->taps - 1) * l->distance;
        const std::size_t all = floats(width * h.rows);
        const NgramLayout layout(h, *l);
        bool fits = tsg::metal_step_takes_ngram(h, *l) && ggml_nbytes(streams) == all && ggml_nbytes(key) == all && ggml_nbytes(node->src[6]) == floats(width * l->taps)
            && ggml_nbytes(node) >= layout.bytes;
        for (int i = 3; i < 6; i++) fits = fits && ggml_nbytes(node->src[i]) == floats(width);
        for (const auto& q : l->sequences) fits = fits && ggml_nbytes(q.past) == layout.past;
        if (!fits) throw std::runtime_error("an n-gram layer of another shape");

        const auto whole = [](const ggml_tensor* t) { return range_of(bytes_of(t, kWho), ggml_nbytes(t)); };
        const ggml_metal_buffer_id out = bytes_of(node, kWho), gates = at(out, layout.gates);
        const Range gated = range_of(gates, 2 * floats(h.hc * h.rows));
        const ggml_tensor *gamma = node->src[5], *taps = node->src[6];
        NgramArgs a{ static_cast<std::uint32_t>(h.hidden), static_cast<std::uint32_t>(h.hc), 0, static_cast<std::uint32_t>(h.rows), static_cast<std::uint32_t>(l->taps),
                     static_cast<std::uint32_t>(l->distance), static_cast<std::uint32_t>(past_rows), l->eps, l->floor };
        id<MTLComputeCommandEncoder> enc = nil;
        const auto start = [&](std::initializer_list<Range> reads, std::initializer_list<Range> writes, const char* name, int simdgroups) {
            enc = node_encoder().next(dev, reads, writes);
            [enc setComputePipelineState:pipeline(s, name, 1, false, simdgroups)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
        };
        start({ whole(streams), whole(value), whole(key), whole(node->src[3]), whole(node->src[4]) }, { gated }, "tsg_ngram_gates", 8);
        NSUInteger index = 1;
        for (const ggml_tensor* t : { streams, value, key, static_cast<const ggml_tensor*>(node->src[3]), static_cast<const ggml_tensor*>(node->src[4]) }) bind(enc, bytes_of(t, kWho), index++);
        bind(enc, gates, index);
        [enc setThreadgroupMemoryLength:8 * 4 * sizeof(float) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(h.hc), static_cast<NSUInteger>(h.rows), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const auto four_a_thread = [&](std::int64_t grid_rows) {
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(width / 4), static_cast<NSUInteger>(grid_rows), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        std::int64_t first = 0;
        for (std::size_t i = 0; i < l->sequences.size(); i++)
        {
            const auto& q = l->sequences[i];
            const ggml_metal_buffer_id kept = at(out, layout.pasts + i * layout.past);
            a.first = static_cast<std::uint32_t>(first);
            a.rows = static_cast<std::uint32_t>(q.rows);
            start({ whole(streams), whole(value), gated, whole(gamma), whole(taps), whole(q.past) }, { range_from(out, floats(width * first), floats(width * q.rows)) }, "tsg_ngram_rows", 8);
            index = 1;
            for (const ggml_metal_buffer_id& b : { bytes_of(streams, kWho), bytes_of(value, kWho), gates, bytes_of(gamma, kWho), bytes_of(taps, kWho), bytes_of(q.past, kWho), out })
                bind(enc, b, index++);
            four_a_thread(q.rows);
            start({ whole(value), gated, whole(gamma), whole(q.past) }, { range_of(kept, layout.past) }, "tsg_ngram_past", 8);
            index = 1;
            for (const ggml_metal_buffer_id& b : { bytes_of(value, kWho), gates, bytes_of(gamma, kWho), bytes_of(q.past, kWho), kept }) bind(enc, b, index++);
            four_a_thread(past_rows);
            first += q.rows;
        }
        for (std::size_t i = 0; i < l->sequences.size(); i++)
        {
            const ggml_metal_buffer_id kept = at(out, layout.pasts + i * layout.past);
            enc = node_encoder().next(dev, { range_of(kept, layout.past) }, { whole(l->sequences[i].past) });
            [enc setComputePipelineState:pipeline(s, "tsg_ngram_kept", 1, false, 8)];
            bind(enc, kept, 0);
            bind(enc, bytes_of(l->sequences[i].past, kWho), 1);
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(width * past_rows / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // A read of more rows than the few-row kernels': of the halves that a write left, all at once, else a block of rows at a time, of halves it
    // makes of the floats first. The down product and beside it the write's weights, then the mix as floats, as the halves of its dense
    // products over the power of two d.f1, or as both.
    void encode_hc_read_rows(State& s, ggml_metal_device_t dev, const tsg::MetalStepHc& h, const HcLayout& l, const tsg_dsv4_fused_desc& d, const ggml_tensor* streams,
                             const ggml_tensor* gamma, const ggml_tensor* down, const ggml_tensor* inject, const ggml_tensor* up, const ggml_metal_buffer_id& out)
    {
        using namespace tsg::metal;
        struct Matrix { std::uint32_t N, row_bytes; };
        const std::int64_t width = h.hidden * h.hc, block = HcLayout::at_a_time(h);
        const HcHalves in = h.given ? hc_left(h, own_desc(streams)->i4) : HcHalves(h, block, 0);
        const ggml_metal_buffer_id x = bytes_of(streams, kWho), from_halves = h.given ? x : at(out, l.own), low = at(out, l.low), g = bytes_of(gamma, kWho);
        const ggml_metal_buffer_id half = at(from_halves, in.streams), factors = at(from_halves, in.factors);
        const auto grid = [](std::int64_t N, std::int64_t T) { return MTLSizeMake(static_cast<NSUInteger>(tiles(T)), static_cast<NSUInteger>(tiles(N)), 1); };
        for (std::int64_t from = 0; from < h.rows; from += block)
        {
            const std::int64_t T = std::min(block, h.rows - from);
            const HcArgs a{ static_cast<std::uint32_t>(h.hidden), static_cast<std::uint32_t>(h.hc), static_cast<std::uint32_t>(T), static_cast<std::uint32_t>(h.rank), d.f0,
                            static_cast<std::uint32_t>(d.i4), d.f1 };
            const ggml_metal_buffer_id mixed = at(out, floats(h.hidden * from)), weights = at(out, l.weights + floats(h.hc * from));
            const ggml_metal_buffer_id mix = at(out, l.mix + halves(h.hidden * from)), scales = at(out, l.mix + halves(h.hidden * tiles(h.rows) * kRowTile) + floats(from));
            if (!h.given) encode_hc_pass(s, dev, h, T, d.f0, HC_LEAVES_HALVES, { at(x, floats(width * from)), { }, { }, { }, { }, half, at(from_halves, in.units), factors });
            const Range half_streams = range_of(half, halves(width * T)), their_factors = range_of(factors, floats(h.hc * T)), gammas = range_of(g, floats(width)),
                        half_low = range_of(low, halves(h.rank * T));
            for (const ggml_tensor* w : { down, inject })
            {
                const std::int64_t N = w->ne[1];
                const Matrix m{ static_cast<std::uint32_t>(N), static_cast<std::uint32_t>(w->nb[1]) };
                constexpr int kGroups = 8;   // (few and long threadgroups: the more share one, the sooner the last is done)
                const ggml_metal_buffer_id matrix = bytes_of(w, kWho), to = w == down ? low : weights;
                id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { half_streams, their_factors, gammas, range_of(matrix, ggml_nbytes(w)) },
                                                                       { w == down ? half_low : range_of(weights, floats(h.hc * T)) });
                [enc setComputePipelineState:pipeline(s, std::string(w == down ? "tsg_rows_hc_down_" : "tsg_rows_hc_inject_") + rows_type(w->type), kGroups, N % kRowTile != 0)];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBytes:&m length:sizeof(m) atIndex:1];
                int index = 2;
                for (const ggml_metal_buffer_id& b : { half, factors, g, matrix, to, to }) bind(enc, b, index++);   // (each kernel writes one of the two)
                [enc setThreadgroupMemoryLength:kGroups * 4096 atIndex:0];
                [enc dispatchThreadgroups:grid(N, T) threadsPerThreadgroup:MTLSizeMake(32 * kGroups, 1, 1)];
            }
            const bool as_floats = (d.i4 & tsg::METAL_STEP_HC_FLOATS) != 0, as_halves = (d.i4 & tsg::METAL_STEP_HC_HALVES) != 0;
            const int each = static_cast<int>(std::max<std::int64_t>(1, std::min(8 / h.hc, h.rank / 32))), groups = each * static_cast<int>(h.hc);
            const Matrix m{ static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(up->nb[1]) };
            const ggml_metal_buffer_id matrix = bytes_of(up, kWho);
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { half_streams, their_factors, gammas, half_low, range_of(matrix, ggml_nbytes(up)) },
                                                                   { range_of(mixed, as_floats ? floats(h.hidden * T) : 0), range_of(mix, as_halves ? halves(h.hidden * tiles(T) * kRowTile) : 0),
                                                                     range_of(scales, as_halves ? floats(T) : 0) });
            [enc setComputePipelineState:pipeline(s, std::string("tsg_rows_hc_mix_") + rows_type(up->type), each, false, groups)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBytes:&m length:sizeof(m) atIndex:1];
            int index = 2;
            for (const ggml_metal_buffer_id& b : { half, factors, g, matrix, low, as_floats ? mixed : mix, as_halves ? mix : mixed, as_halves ? scales : mixed }) bind(enc, b, index++);
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(groups) * 4096 atIndex:0];
            [enc dispatchThreadgroups:grid(h.hidden, T) threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(32 * groups), 1, 1)];
        }
    }

    void run_hc_read(State& s, ggml_metal_device_t dev, ggml_tensor* node, const tsg_dsv4_fused_desc& d)
    {
        using namespace tsg::metal;
        const ggml_tensor *streams = node->src[0], *gamma = node->src[1], *down = node->src[2], *inject = node->src[3], *up = node->src[4];
        if (streams == nullptr || gamma == nullptr || down == nullptr || inject == nullptr || up == nullptr) throw std::runtime_error("a hyper-connection read without its operands");
        const tsg::MetalStepHc h{ d.i0, d.i1, d.i2, d.i5, d.i3 == 2, d.i4 };
        const HcLayout l(h);
        const std::int64_t width = h.hidden * h.hc;
        const std::size_t all = floats(width * h.rows), few = floats(h.hc * h.rows);
        if (!tsg::metal_step_takes_hc(h) || (h.given ? !hc_leaves_halves(streams, h) : ggml_nbytes(streams) != all) || ggml_nbytes(gamma) != floats(width) || down->ne[0] != width || down->ne[1] != h.rank
            || inject->ne[0] != width || inject->ne[1] != h.hc || up->ne[0] != h.rank || up->ne[1] != width || ggml_nbytes(node) < l.bytes)
            throw std::runtime_error("a hyper-connection read of another shape");
        const HcArgs a{ static_cast<std::uint32_t>(h.hidden), static_cast<std::uint32_t>(h.hc), static_cast<std::uint32_t>(h.rows), static_cast<std::uint32_t>(h.rank), d.f0, 1, 1.0f };
        const ggml_metal_buffer_id x = bytes_of(streams, kWho), g = bytes_of(gamma, kWho), out = bytes_of(node, kWho);
        if (tsg::metal_step_hc_in_halves(h)) return encode_hc_read_rows(s, dev, h, l, d, streams, gamma, down, inject, up, out);
        const ggml_metal_buffer_id squares = d.i3 != 0 ? at(x, all) : at(out, l.squares), low = at(out, l.low), weights = at(out, l.weights);
        if (d.i3 == 0) encode_hc_streams(s, dev, a, "tsg_step_hc_squares", x, x, x, squares, squares, false);
        const Sharing &downs = sharing_kernels(s, kHcDown, static_cast<int>(std::min<std::int64_t>(32, width / 32)), 1, true),
                      &mixes = sharing_kernels(s, kHcMix, static_cast<int>(std::min<std::int64_t>(4, h.rank / 32)), static_cast<int>(h.hc), false);
        const int F = h.rows <= 8 ? 1 : 2;
        {
            id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(x, all), range_of(g, floats(width)), range_of(squares, few), range_of(bytes_of(down, kWho), ggml_nbytes(down)),
                                                                          range_of(bytes_of(inject, kWho), ggml_nbytes(inject)) }, { range_of(low, floats(h.rank * h.rows)), range_of(weights, few) });
            [enc setComputePipelineState:downs.kernels[F - 1]];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            bind(enc, x, 1);
            bind(enc, g, 2);
            bind(enc, squares, 3);
            bind(enc, bytes_of(down, kWho), 4);
            bind(enc, bytes_of(inject, kWho), 5);
            bind(enc, low, 6);
            bind(enc, weights, 7);
            [enc setThreadgroupMemoryLength:downs.together() * static_cast<NSUInteger>(F) * 512 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(h.rank / kTileColumns + 1), 1, 1) threadsPerThreadgroup:downs.threads()];
        }
        id<MTLComputeCommandEncoder> enc = node_encoder().next(dev, { range_of(x, all), range_of(g, floats(width)), range_of(squares, few), range_of(bytes_of(up, kWho), ggml_nbytes(up)),
                                                                      range_of(low, floats(h.rank * h.rows)) }, { range_of(out, floats(h.hidden * h.rows)) });
        [enc setComputePipelineState:mixes.kernels[F - 1]];
        [enc setBytes:&a length:sizeof(a) atIndex:0];
        bind(enc, x, 1);
        bind(enc, g, 2);
        bind(enc, squares, 3);
        bind(enc, bytes_of(up, kWho), 4);
        bind(enc, low, 5);
        bind(enc, out, 6);
        [enc setThreadgroupMemoryLength:mixes.together() * static_cast<NSUInteger>(F) * 512 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(h.hidden / kTileColumns), 1, 1) threadsPerThreadgroup:mixes.threads()];
    }
}

namespace tsg
{
void metal_step_set_parts(int mask) { g_parts.store(mask >= 0 ? mask : -1, std::memory_order_release); }

int metal_step_parts() { return g_parts.load(std::memory_order_acquire); }

bool metal_step_takes_part(MetalStepPart part) { return (parts() & part) != 0; }

bool metal_step_available(ggml_backend* backend, MetalStepPart part) { return metal_step_takes_part(part) && metal_step_runs(backend); }

bool metal_step_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev) && !s.withdrawn; }
}

bool metal_step_withdrawn()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.withdrawn;
}

bool metal_step_takes_dense(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t rows)
{
    // The kernels hold a row's bytes and a row's columns in 32 bits and write four columns at a time.
    return type == GGML_TYPE_Q8_0 && K >= 32 && K % 32 == 0 && K < (std::int64_t(1) << 24) && N >= 1 && N % 4 == 0 && N < (std::int64_t(1) << 30)
        && row_bytes == K / 32 * 34 && rows >= 2 && rows <= kDenseRows;   // one row alone is faster on ggml's own kernel
}

bool metal_step_takes_rows(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t rows)
{
    // A K-quant matrix from where ggml-metal's products become its prompt's, which round the rows further and read the matrix's blocks slower.
    const std::int64_t bytes = rows_type_bytes(type, K);
    return rows > (k_quant(type) ? kBlockRows : kDenseRows) && bytes > 0 && row_bytes == bytes && K >= 128 && N >= 1 && rows * std::max(K, N) < (std::int64_t(1) << 31);
}

std::int64_t metal_step_half_rows(std::int64_t K, std::int64_t rows)
{
    return tiles(rows) * kRowTile + (static_cast<std::int64_t>(floats(rows)) + 2 * K - 1) / (2 * K);
}

bool metal_step_gdn_runs(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal::device_of(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool { return ready(s, dev) && gdn_blocks_ready(s, dev) && !s.withdrawn; }
}

bool metal_step_takes_gdn(const MetalStepGdn& g)
{
    return g.key_heads >= 1 && g.value_heads >= 2 && g.value_heads % 2 == 0 && g.value_heads % g.key_heads == 0 && g.value_heads / g.key_heads <= 64 && g.rows > kDenseRows
        && g.rows * (2 * g.key_heads + g.value_heads) * kGdnWidth < (std::int64_t(1) << 31);
}

std::int64_t metal_step_gdn_rows(const MetalStepGdn& g)
{
    const std::size_t row = halves(g.value_heads * kGdnWidth);
    return static_cast<std::int64_t>((GdnLayout(g).bytes + row - 1) / row);
}

bool metal_step_takes_moe(const MetalStepMoe& m)
{
    const int gate_bits = k_bits(m.gate_type), down_bits = k_bits(m.down_type);
    if (gate_bits == 0 || down_bits == 0) return false;
    // One row alone fills an eighth of every tile: ggml's own products take 10 us a layer less there (Qwen4-35B-A3B on an M5 Pro),
    // and this node 0.1 ms a step less from two rows on, 3.3 ms with eight.
    if (m.rows < 2) return false;
    // Whole stacks of whole rows, a tile's 32 columns at a time, and what tsg_step_select holds in a threadgroup.
    return m.hidden >= 256 && m.hidden % 256 == 0 && m.hidden < (std::int64_t(1) << 20) && m.inner >= 256 && m.inner % 256 == 0 && m.inner < (std::int64_t(1) << 20)
        && m.experts >= m.routes && m.experts <= kMoeExperts && m.rows <= kMoeRows && m.routes >= 1 && m.routes <= kMoeRoutes
        && m.rows * m.routes <= kMoePairs
        && m.gate_row_bytes == static_cast<std::int64_t>(ggml_row_size(static_cast<ggml_type>(m.gate_type), m.hidden)) && m.gate_expert_bytes == m.gate_row_bytes * m.inner
        && m.down_row_bytes == static_cast<std::int64_t>(ggml_row_size(static_cast<ggml_type>(m.down_type), m.inner)) && m.down_expert_bytes == m.down_row_bytes * m.hidden
        && (m.shared_inner == 0 || (metal_step_takes_dense(GGML_TYPE_Q8_0, m.hidden, m.shared_inner, m.hidden / 32 * 34, m.rows)
                                    && metal_step_takes_dense(GGML_TYPE_Q8_0, m.shared_inner, m.hidden, m.shared_inner / 32 * 34, m.rows)));
}

std::int64_t metal_step_moe_rows(const MetalStepMoe& m)
{
    const std::int64_t row = m.hidden * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(MoeLayout(m).bytes) + row - 1) / row - m.rows;
}

bool metal_step_takes_hc(const MetalStepHc& h)
{
    // Whole tiles of whole streams; a threadgroup of 1,024 threads has room for four simdgroups of each of eight streams.
    // Past the few rows a stream lies in the registers of one of 256.
    return h.hidden >= 256 && h.hidden % 32 == 0 && h.hidden < (metal_step_hc_in_halves(h) ? 8193 : std::int64_t(1) << 20) && h.hc >= 4 && h.hc <= 8 && h.hc % 4 == 0
        && h.rank >= 32 && h.rank % 32 == 0 && h.rank < (std::int64_t(1) << 20) && h.rows >= 1 && h.rows * h.hidden * h.hc < (std::int64_t(1) << 31);
}

bool metal_step_takes_hc_weights(const MetalStepHc& h, int type, std::int64_t K, std::int64_t row_bytes)
{
    return h.rows <= kDenseRows ? type == GGML_TYPE_Q8_0 && row_bytes == K / 32 * 34
                                : type != GGML_TYPE_Q6_K && K % 32 == 0 && rows_type_bytes(type, K) != 0 && row_bytes == rows_type_bytes(type, K);
}

std::int64_t metal_step_hc_read_rows(const MetalStepHc& h)
{
    const std::int64_t row = h.hidden * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(HcLayout(h).bytes) + row - 1) / row - h.rows;
}

std::size_t metal_step_hc_weights_at(const MetalStepHc& h) { return HcLayout(h).weights; }

std::size_t metal_step_hc_halves_at(const MetalStepHc& h) { return HcLayout(h).mix; }

bool metal_step_hc_in_halves(const MetalStepHc& h) { return h.rows > kDenseRows; }

std::int64_t metal_step_hc_write_rows(const MetalStepHc& h)
{
    const std::int64_t width = h.hc * h.hidden, row = width * static_cast<std::int64_t>(sizeof(float));
    if (!metal_step_hc_in_halves(h)) return h.rows + (h.hc * h.rows + width - 1) / width;
    return (h.leaves & METAL_STEP_HC_HALVES) == 0 ? h.rows : (static_cast<std::int64_t>(hc_left(h, h.leaves).end) + row - 1) / row;
}

bool metal_step_takes_ngram(const MetalStepHc& h, const MetalStepNgram& l)
{
    if (!metal_step_takes_hc(h) || !metal_step_hc_in_halves(h) || l.taps < 2 || l.taps > 16 || l.distance < 1 || l.distance > 64 || l.sequences.empty()) return false;
    std::int64_t rows = 0;
    for (const auto& s : l.sequences)
    {
        if (s.rows < 1 || s.past == nullptr) return false;
        rows += s.rows;
    }
    return rows == h.rows;
}

std::int64_t metal_step_ngram_rows(const MetalStepHc& h, const MetalStepNgram& l)
{
    const std::int64_t row = h.hc * h.hidden * static_cast<std::int64_t>(sizeof(float));
    return (static_cast<std::int64_t>(NgramLayout(h, l).bytes) + row - 1) / row - h.rows;
}

namespace metal
{
bool shared_expert_takes(int type, std::int64_t hidden, std::int64_t inner)
{
    return type == GGML_TYPE_Q8_0 && hidden % 32 == 0 && inner % kRowTile == 0 && hidden >= kRowTile && inner >= kRowTile && hidden < (std::int64_t(1) << 20)
        && inner < (std::int64_t(1) << 20);
}

void encode_shared_expert_gated(id<MTLComputeCommandEncoder> enc, const SharedExpert& e, bool again)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    // (A threadgroup's memory holds the sums of eight simdgroups, half of them the gate's.)
    const int groups = std::min(4, rows_simdgroups(GGML_TYPE_Q8_0, e.hidden, 2 * e.inner, e.rows));
    const RowsGatedArgs a{ static_cast<std::uint32_t>(e.hidden), static_cast<std::uint32_t>(e.inner), static_cast<std::uint32_t>(e.rows),
                           static_cast<std::uint32_t>(rows_type_bytes(GGML_TYPE_Q8_0, e.hidden)), again ? 1u : 0u };
    [enc setComputePipelineState:pipeline(s, "tsg_rows_gated_q8", groups, false, 2 * groups)];
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    int index = 1;
    for (const ggml_metal_buffer_id& id : { e.x, e.scale, e.gate, e.up, e.gated, e.unit, e.peak, e.again }) bind(enc, id, index++);
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(2 * groups) * 4096 atIndex:0];
    const MTLSize threads = MTLSizeMake(static_cast<NSUInteger>(64 * groups), 1, 1);
    if (again) [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>) e.again.metal indirectBufferOffset:e.again.offs threadsPerThreadgroup:threads];
    else [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tiles(e.rows)), static_cast<NSUInteger>(tiles(e.inner)), 1) threadsPerThreadgroup:threads];
}

void encode_shared_expert_down(id<MTLComputeCommandEncoder> enc, const SharedExpert& e)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    const int groups = rows_simdgroups(GGML_TYPE_Q8_0, e.inner, e.hidden, e.rows);
    const RowsArgs a{ static_cast<std::uint32_t>(e.inner), static_cast<std::uint32_t>(e.hidden), static_cast<std::uint32_t>(e.rows),
                      static_cast<std::uint32_t>(rows_type_bytes(GGML_TYPE_Q8_0, e.inner)), static_cast<std::uint32_t>(e.hidden) };
    [enc setComputePipelineState:pipeline(s, "tsg_rows_dense_q8", groups, false)];
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    int index = 1;
    for (const ggml_metal_buffer_id& id : { e.gated, e.down, e.out, e.unit, e.out, e.out, e.out }) bind(enc, id, index++);   // (nothing follows the product)
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(groups) * 4096 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(tiles(e.rows)), static_cast<NSUInteger>(tiles(e.hidden)), 1)
        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(32 * groups), 1, 1)];
}
} // namespace metal

bool metal_step_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    try
    {
        ggml_metal_device_t dev = metal::device_of(backend);
        const tsg_dsv4_fused_desc* d = metal::own_desc(node);
        if (dev == nullptr || d == nullptr) throw std::runtime_error("not one of its nodes");
        @autoreleasepool
        {
            if (!ready(s, dev)) throw std::runtime_error("the kernels are not available");
            switch (d->kind)
            {
            case TSG_GRAPH_DENSE_ROWS: run_dense(s, dev, node, *d); break;
            case TSG_GRAPH_HALF_ROWS: run_half_rows(s, dev, node, *d); break;
            case TSG_GRAPH_STEP_MOE: run_moe(s, dev, node, *d); break;
            case TSG_GRAPH_STEP_HC_READ: run_hc_read(s, dev, node, *d); break;
            case TSG_GRAPH_STEP_HC_WRITE: run_hc_write(s, dev, node, *d); break;
            case TSG_GRAPH_STEP_NGRAM: run_ngram(s, dev, node, *d); break;
            case TSG_GRAPH_GDN_BLOCKS: run_gdn_blocks(s, dev, node, *d); break;
            case TSG_GRAPH_GDN_OUTPUTS: run_gdn_outputs(s, dev, node, *d); break;
            default: throw std::runtime_error("not one of its nodes");
            }
            metal::node_encoder().encoded();
            s.nodes.fetch_add(1, std::memory_order_relaxed);
            if (d->kind == TSG_GRAPH_STEP_NGRAM) s.ngram_nodes.fetch_add(1, std::memory_order_relaxed);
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

std::int64_t metal_step_nodes(bool ngram) { return (ngram ? state().ngram_nodes : state().nodes).load(std::memory_order_relaxed); }

std::int64_t metal_step_gdn_layers() { return state().gdn_layers.load(std::memory_order_relaxed); }
} // namespace tsg

// For tests, while no graph runs: the few-row and the delta-net kernels whose names begin with `kernels` run as on a GPU that gives them
// `threads` threads a threadgroup (0: this one's own limits for all).
TSG_EXPORT void TSGgml_MetalTestThreads(int threads, const char* kernels)
{
    tsg::metal::TestRoom& room = tsg::metal::test_room();
    room.threads.store(0, std::memory_order_release);
    room.kernels = kernels != nullptr ? kernels : "";
    room.threads.store(std::max(0, threads), std::memory_order_release);
    room.changes.fetch_add(1, std::memory_order_acq_rel);
}
