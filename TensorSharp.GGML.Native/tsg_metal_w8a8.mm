// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_metal_w8a8.h. Uses ggml-metal's unchanged device helpers at the build revision (its MTLDevice, its command
// queue, a tensor's MTLBuffer), as tsm/tsm_moe.mm does; the kernels are tsm/kernels/tsg_w8a8.metal.
//
// Measured on an M5 Pro (20-core GPU) at MiniMax-H3-Image's DiT shapes (K x N = 5376 x 21504, 7168 x 5376, 5376 x 28672,
// 14336 x 5376) and 4,160 / 7,820 tokens: the int8 product 59-61 TOPS, where ggml-metal's mul_mm of the same Q4_K / Q6_K
// weights over F32 activations runs 20.0-21.4 TFLOP/s and of Q8_0 21.8-23.7; the tensor unit itself peaks near 66 TOPS
// (int8) and 33 TFLOP/s (F16) on cache-resident tiles. eng/validation/MetalW8a8/run.sh reproduces the table.
#include "tsg_metal_w8a8.h"
#include "tsg_int8_rot.h"
#include "ggml_ops_internal.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal/ggml-metal-device.h"
#import <Foundation/Foundation.h>
#include "tsg_metal_compile_options.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "tsg_w8a8_source.inc"

namespace
{
    constexpr std::int64_t kDefaultMinRows = 1024;   // MiniMax-H3's wide products (h3_cublas_min_rows' default)
    constexpr int kTK = 128, kBN = 64, kBM = 128, kTM = 64;   // tsg_w8a8.metal's tile
    constexpr int kBand = 16;                                 // row tiles a band (measured: 8 and 16 tie, 4 trails on fc2)

    // The kernels' argument blocks (tsg_w8a8.metal), byte for byte.
    struct W8Args { std::int64_t K, row_bytes, N; };
    struct A8Args { std::int64_t K, ld, T, copy; };
    struct GemmArgs { std::int32_t M, N, K, ld, band; };
    struct CastArgs { std::int64_t n, f32; };
    struct ShrinkArgs { std::int32_t M, N, K, ld; };
    struct LoraArgs { std::int32_t nparts; std::int32_t row0[3], rows[3], rank[3]; std::int64_t s_off[3], u_off[3]; };
    struct RotArgs { std::int64_t K, ld, T; std::int32_t group, swiglu; };
    static_assert(sizeof(LoraArgs) == 88, "TsgLoraArgs");

    // Device memory the route owns, as ggml-metal buffers: ggml's residency sets keep them wired between command buffers
    // (a bare MTLBuffer is resident only while a command buffer uses it, and the OS compressed 20 GB of int8 rows between
    // products: steps ran 1.6-3.1 s instead of 1.55 s).
    struct Mem
    {
        ggml_backend_buffer_t buffer = nullptr;
        std::size_t bytes = 0;
        void free()
        {
            if (buffer != nullptr) ggml_backend_buffer_free(buffer);
            buffer = nullptr;
            bytes = 0;
        }
    };

    // A weight's int8 rows: by its data address, format and shape. The rows [N, K] at 0, the peaks [N] F32 after them.
    using Key = std::tuple<const void*, int, std::int64_t, std::int64_t>;
    struct Kept
    {
        Mem mem;
        std::size_t peaks_at = 0;
    };

    struct State
    {
        std::mutex mu;
        id<MTLDevice> device = nil;
        id<MTLLibrary> library = nil;
        int library_state = 0;   // 0 untried, 1 ready, -1 not here
        std::map<std::string, id<MTLComputePipelineState>> pipelines;
        std::map<Key, Kept> kept;
        std::size_t kept_bytes = 0;
        std::int64_t keep_budget = -1;   // TSGgml_WideInt8Keep; -1: unset (what fits under the working set less a reserve)
        // Scratch: the tokens' codes and peaks, and a weight's rows made for one product (past the kept budget); for a
        // LoRA'd product the tokens as BF16, the factors as BF16 and the shrink.
        Mem act, act_peaks, wscratch, wscratch_peaks, act_bf16, factors, shrink;
        Mem rot;   // the rotated INT8 form's tokens after their rotation, F32 [T, K] (tsg_rot_rows)
        id<MTLCommandBuffer> last = nil;
        std::atomic<bool> failed{false};
        // Counters (TSGgml_WideInt8Status).
        std::atomic<long long> products{0}, prepared{0}, made_each_time{0}, declined{0};
        bool said_running = false, said_scratch = false;
        std::set<std::string> said_declined;
    };
    State& state() { static State s; return s; }

    // -1: TS_DIFFUSION_PRODUCTS decides; 0 / 1: TSGgml_WideInt8Override (tests).
    std::atomic<int> g_override{-1};

    bool ieq(const char* a, const char* b)
    {
        for (; *a != '\0' && *b != '\0'; ++a, ++b)
        {
            char x = *a, y = *b;
            if (x >= 'A' && x <= 'Z') x = static_cast<char>(x - 'A' + 'a');
            if (y >= 'A' && y <= 'Z') y = static_cast<char>(y - 'A' + 'a');
            if (x != y) return false;
        }
        return *a == *b;
    }

    // ggml types the weight kernels read (tsg_w8a8.metal tsg_w_value).
    const char* weight_kernel(ggml_type t)
    {
        switch (t)
        {
        case GGML_TYPE_Q8_0: return "tsg_w8_rows_q8_0";
        case GGML_TYPE_Q4_K: return "tsg_w8_rows_q4_K";
        case GGML_TYPE_Q5_K: return "tsg_w8_rows_q5_K";
        case GGML_TYPE_Q6_K: return "tsg_w8_rows_q6_K";
        case GGML_TYPE_BF16: return "tsg_w8_rows_bf16";
        case GGML_TYPE_F16: return "tsg_w8_rows_f16";
        default: return nullptr;
        }
    }

    // The formats a DiT's wide projections come in (F16 and F32 weights are LoRA factors, VAE and AdaLN projections: they
    // keep ggml's products, as on CUDA).
    bool route_type(ggml_type t)
    {
        return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_BF16;
    }

    ggml_metal_device_t metal_device(ggml_backend_t backend)
    {
        if (backend == nullptr || !ggml_backend_is_metal(backend)) return nullptr;
        return static_cast<ggml_metal_device_t>(ggml_backend_get_device(backend)->context);
    }

    // The tensor-API library on this device: an M5-class GPU (ggml's rule for its own tensor kernels), or any Metal 4 device
    // with TS_METAL_TENSOR_ENABLE=1, and the source compiles. Under s.mu.
    bool library_ready(State& s, id<MTLDevice> device, std::string* why)
    {
        if (s.library_state != 0 && s.device == device)
        {
            if (s.library_state < 0 && why != nullptr) *why = "the tensor-API kernels do not run on this GPU";
            return s.library_state > 0;
        }
        s.device = device;
        s.pipelines.clear();
        s.library = nil;
        s.library_state = -1;
        NSString* name = device.name;
        const bool recent = [name containsString:@"M5"] || [name containsString:@"M6"] || [name containsString:@"A19"]
            || [name containsString:@"A20"];
        const char* force = std::getenv("TS_METAL_TENSOR_ENABLE");
        std::string reason;
        if (![device supportsFamily:(MTLGPUFamily)5002]) reason = "not a Metal 4 device";
        else if (!recent && !(force != nullptr && force[0] == '1'))
            reason = "a GPU without neural accelerators (an M5-class GPU runs it; TS_METAL_TENSOR_ENABLE=1 tries this one)";
        else
        {
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion = (MTLLanguageVersion)(4 << 16);   // MTLLanguageVersion4_0, absent in older SDKs
            if (@available(macOS 15.0, iOS 18.0, *)) options.mathMode = MTLMathModeSafe;
            else tsg_disable_legacy_metal_fast_math(options);
            NSError* error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:kTsgW8a8Source]
                                                          options:options error:&error];
            if (library == nil)
                reason = std::string("the int8 kernels do not compile: ") + (error ? error.localizedDescription.UTF8String : "?");
            else
            {
                s.library = library;
                s.library_state = 1;
            }
        }
        if (why != nullptr) *why = reason;
        return s.library_state > 0;
    }

    id<MTLComputePipelineState> pipeline(State& s, const char* name)
    {
        auto it = s.pipelines.find(name);
        if (it != s.pipelines.end()) return it->second;
        NSError* error = nil;
        id<MTLFunction> f = [s.library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (f == nil) throw std::runtime_error(std::string("w8a8: no kernel ") + name);
        id<MTLComputePipelineState> p = [s.device newComputePipelineStateWithFunction:f error:&error];
        if (p == nil)
            throw std::runtime_error(std::string("w8a8: pipeline ") + name + ": " + (error ? error.localizedDescription.UTF8String : "?"));
        s.pipelines[name] = p;
        return p;
    }

    // A ggml-metal buffer of at least `need` bytes on the backend's default buffer type (Metal's private memory, in a
    // residency set ggml keeps wired).
    bool alloc(ggml_backend_t backend, Mem& m, std::size_t need)
    {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), need);
        if (b == nullptr) return false;
        ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        m.buffer = b;
        m.bytes = need;
        return true;
    }

    void grow(ggml_backend_t backend, Mem& m, std::size_t need, const char* what)
    {
        if (m.buffer != nullptr && m.bytes >= need) return;
        m.free();
        if (!alloc(backend, m, need))
            throw std::runtime_error(std::string("w8a8: the ") + what + " scratch (" + std::to_string(need) + " bytes) could not be allocated");
    }

    // The MTLBuffer and offset of `bytes` at `offset` into a ggml-metal buffer.
    ggml_metal_buffer_id region(ggml_backend_buffer_t buffer, std::size_t offset, std::size_t bytes)
    {
        ggml_tensor view{};
        view.type = GGML_TYPE_I8;
        view.ne[0] = static_cast<std::int64_t>(bytes);
        view.ne[1] = view.ne[2] = view.ne[3] = 1;
        view.nb[0] = 1;
        view.nb[1] = view.nb[2] = view.nb[3] = bytes;
        view.buffer = buffer;
        view.data = static_cast<char*>(ggml_backend_buffer_get_base(buffer)) + offset;
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), &view);
        if (bid.metal == nullptr) throw std::runtime_error("w8a8: a region outside its Metal buffer");
        return bid;
    }
    ggml_metal_buffer_id region(const Mem& m, std::size_t offset = 0) { return region(m.buffer, offset, m.bytes - offset); }

    void bind(id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& r, int index)
    {
        [enc setBuffer:(__bridge id<MTLBuffer>) r.metal offset:r.offs atIndex:index];
    }

    // The MTLBuffer and offset of a ggml-metal tensor's bytes (tsm_moe.mm's buffer_at).
    ggml_metal_buffer_id tensor_id(const ggml_tensor* t)
    {
        ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
        if (buffer == nullptr) throw std::runtime_error("w8a8: an unbound tensor");
        ggml_tensor view{};
        view.type = GGML_TYPE_I8;
        view.ne[0] = static_cast<std::int64_t>(ggml_nbytes(t));
        view.ne[1] = view.ne[2] = view.ne[3] = 1;
        view.nb[0] = 1;
        view.nb[1] = view.nb[2] = view.nb[3] = ggml_nbytes(t);
        view.buffer = buffer;
        view.data = t->data;
        ggml_metal_buffer_id bid = ggml_metal_buffer_get_id(static_cast<ggml_metal_buffer_t>(buffer->context), &view);
        if (bid.metal == nullptr) throw std::runtime_error("w8a8: a tensor outside every Metal buffer");
        return bid;
    }

    // Under s.mu: whether `bytes` more int8 rows may be kept.
    bool may_keep(State& s, std::size_t bytes)
    {
        if (s.keep_budget >= 0) return s.kept_bytes + bytes <= static_cast<std::size_t>(s.keep_budget);
        // Unset: keep while 8 GB of the recommended working set stays free (as the CUDA route keeps its rows).
        const std::size_t reserve = std::size_t(8) << 30;
        const std::size_t limit = static_cast<std::size_t>(s.device.recommendedMaxWorkingSetSize);
        const std::size_t used = static_cast<std::size_t>(s.device.currentAllocatedSize);
        return used + bytes + reserve <= limit;
    }

    void encode_weight_rows(State& s, id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& w, ggml_type type,
                            std::int64_t K, std::int64_t N, const ggml_metal_buffer_id& codes, const ggml_metal_buffer_id& peaks)
    {
        const char* name = weight_kernel(type);
        if (name == nullptr) throw std::runtime_error(std::string("w8a8: no weight kernel for ") + ggml_type_name(type));
        W8Args a{ K, static_cast<std::int64_t>(ggml_row_size(type, K)), N };
        [enc setComputePipelineState:pipeline(s, name)];
        bind(enc, w, 0);
        bind(enc, codes, 1);
        bind(enc, peaks, 2);
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(N), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // `copy` (optional): the tokens' values as BF16 [T, K] (a LoRA'd product's shrink operand).
    void encode_token_rows(State& s, id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& x, std::int64_t K,
                           std::int64_t ld, std::int64_t T, const ggml_metal_buffer_id& codes, const ggml_metal_buffer_id& peaks,
                           const ggml_metal_buffer_id* copy = nullptr)
    {
        A8Args a{ K, ld, T, copy != nullptr ? 1 : 0 };
        [enc setComputePipelineState:pipeline(s, "tsg_a8_rows")];
        bind(enc, x, 0);
        bind(enc, codes, 1);
        bind(enc, peaks, 2);
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        bind(enc, copy != nullptr ? *copy : codes, 4);
        // TSG_A8_KEEP (16) values a thread: 1024 threads keep up to 16,384 in registers.
        const NSUInteger threads = K > 8192 ? 1024 : K > 4096 ? 512 : 256;
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    void encode_gemm(State& s, id<MTLComputeCommandEncoder> enc, bool raw, const ggml_metal_buffer_id& act,
                     const ggml_metal_buffer_id& wcodes, const ggml_metal_buffer_id& dst, const ggml_metal_buffer_id& wpeaks,
                     const ggml_metal_buffer_id& tpeaks, std::int64_t M, std::int64_t N, std::int64_t K, std::int64_t ld)
    {
        GemmArgs a{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                    static_cast<std::int32_t>(ld), kBand };
        [enc setComputePipelineState:pipeline(s, raw ? "tsg_w8a8_gemm_i32" : "tsg_w8a8_gemm")];
        bind(enc, act, 0);
        bind(enc, wcodes, 1);
        bind(enc, dst, 2);
        bind(enc, wpeaks, 3);
        bind(enc, tpeaks, 4);
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        const NSUInteger groups = static_cast<NSUInteger>((N / kBN) * ((M + kBM - 1) / kBM));
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // The rotated INT8 form's tokens: x rows (or the SwiGLU of [gate | value] rows) rotated in blocks of `group` into rot.
    void encode_rot_rows(State& s, id<MTLComputeCommandEncoder> enc, const ggml_metal_buffer_id& x, const ggml_metal_buffer_id& rot,
                         std::int64_t K, std::int64_t ld, std::int64_t T, int group, bool swiglu)
    {
        RotArgs a{ K, ld, T, group, swiglu ? 1 : 0 };
        [enc setComputePipelineState:pipeline(s, "tsg_rot_rows")];
        bind(enc, x, 0);
        bind(enc, rot, 1);
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(K / group), static_cast<NSUInteger>(T), 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(group / 4), 1, 1)];
    }

    ggml_metal_buffer_id plain(id<MTLBuffer> b)
    {
        ggml_metal_buffer_id r{};
        r.metal = (__bridge void*) b;
        r.offs = 0;
        return r;
    }

    // Peaks after the rows, 256-byte aligned.
    std::size_t peaks_offset(std::int64_t rows_bytes) { return (static_cast<std::size_t>(rows_bytes) + 255) & ~std::size_t(255); }

    // The shape rules of the kernels (tsg_w8a8.metal): whole 128-deep K steps, whole 64-wide column tiles, a full row tile,
    // and int32 indices.
    bool kernel_shape(std::int64_t K, std::int64_t N, std::int64_t M)
    {
        return K % kTK == 0 && N % kBN == 0 && M >= kTM && K * M < (std::int64_t(1) << 31) && N * M < (std::int64_t(1) << 31)
               && K * N < (std::int64_t(1) << 40);
    }

    // The weight's int8 rows: kept, made now and kept, or made into the scratch for this product. True when they are to be
    // made (encode_weight_rows) before the product. Under s.mu.
    bool weight_rows(State& s, ggml_backend_t backend, const ggml_tensor* w, ggml_metal_buffer_id& wcodes,
                     ggml_metal_buffer_id& wpeaks)
    {
        const std::int64_t K = w->ne[0], N = w->ne[1];
        const Key key{ w->data, static_cast<int>(w->type), K, N };
        const std::size_t at = peaks_offset(N * K);
        const std::size_t bytes = at + static_cast<std::size_t>(N) * sizeof(float);
        auto it = s.kept.find(key);
        if (it != s.kept.end())
        {
            wcodes = region(it->second.mem.buffer, 0, at);
            wpeaks = region(it->second.mem.buffer, it->second.peaks_at, static_cast<std::size_t>(N) * sizeof(float));
            return false;
        }
        Kept k;
        if (may_keep(s, bytes) && alloc(backend, k.mem, bytes))
        {
            k.peaks_at = at;
            s.kept_bytes += k.mem.bytes;
            wcodes = region(k.mem.buffer, 0, at);
            wpeaks = region(k.mem.buffer, at, static_cast<std::size_t>(N) * sizeof(float));
            s.kept.emplace(key, k);
        }
        else
        {
            grow(backend, s.wscratch, bytes, "weight code");
            wcodes = region(s.wscratch.buffer, 0, at);
            wpeaks = region(s.wscratch.buffer, at, static_cast<std::size_t>(N) * sizeof(float));
            s.made_each_time.fetch_add(1, std::memory_order_relaxed);
            if (!s.said_scratch)
            {
                s.said_scratch = true;
                std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: %.1f GB of weight rows are kept on the "
                                     "device (all the memory allows); the other weights' rows are made for each product.\n",
                             s.kept_bytes / 1e9);
            }
        }
        return true;
    }

    void note_declined(State& s, const ggml_tensor* w, const ggml_tensor* x, const char* why)
    {
        s.declined.fetch_add(1, std::memory_order_relaxed);
        const std::string key = std::string(ggml_type_name(w->type)) + ":" + std::to_string(w->ne[0]) + "x" + std::to_string(w->ne[1])
                                + ":" + why;
        std::lock_guard<std::mutex> lock(s.mu);
        if (!s.said_declined.insert(key).second) return;
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: a %s %lldx%lld product (%s, %lld rows) runs as stored: %s\n",
                     ggml_type_name(w->type), static_cast<long long>(w->ne[0]), static_cast<long long>(w->ne[1]),
                     w->name[0] != '\0' ? w->name : "unnamed", static_cast<long long>(x->ne[1]), why);
    }
} // namespace

namespace tsg
{
bool metal_wide_int8_chosen()
{
    const int o = g_override.load(std::memory_order_acquire);
    if (o >= 0) return o > 0;
    static const bool chosen = [] {
        const char* v = std::getenv("TS_DIFFUSION_PRODUCTS");
        return v != nullptr && (ieq(v, "int8") || ieq(v, "int8-all"));
    }();
    return chosen;
}

bool metal_wide_int8_enabled(ggml_backend* backend)
{
    if (!metal_wide_int8_chosen()) return false;
    ggml_metal_device_t dev = metal_device(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    static bool said = false;
    std::string why;
    @autoreleasepool
    {
        if (library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev), &why)) return true;
    }
    if (!said)
    {
        said = true;
        std::fprintf(stderr, "[diffusion-products] int8 does not run on this ggml_metal device (%s): a diffusion model's products "
                             "run as stored (bf16).\n", why.c_str());
    }
    return false;
}

bool metal_wide_int8_takes(const ggml_tensor* w, const ggml_tensor* x, std::int64_t min_rows)
{
    if (w == nullptr || x == nullptr || !route_type(w->type)) return false;
    const ggml_tensor* bound = w->view_src != nullptr ? w->view_src : w;
    if (bound->op != GGML_OP_NONE || !ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) return false;
    if (x->type != GGML_TYPE_F32 || x->ne[0] != w->ne[0] || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0) return false;
    if (x->ne[1] < (min_rows > 0 ? min_rows : kDefaultMinRows)) return false;
    return kernel_shape(w->ne[0], w->ne[1], x->ne[1]);
}

bool metal_wide_int8_wants(const ggml_tensor* node, std::int64_t min_rows)
{
    if (node->op != GGML_OP_MUL_MAT || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) return false;
    const ggml_tensor* w = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (w == nullptr || x == nullptr) return false;
    if (metal_wide_int8_takes(w, x, min_rows)) return true;
    // A wide product of a bound weight the route leaves to ggml: say which, once.
    const ggml_tensor* bound = w->view_src != nullptr ? w->view_src : w;
    if (bound->op == GGML_OP_NONE && x->type == GGML_TYPE_F32 && x->ne[1] >= (min_rows > 0 ? min_rows : kDefaultMinRows)
        && w->ne[0] >= 1024 && w->ne[1] >= 1024)
    {
        const char* why = !route_type(w->type) ? "the int8 route takes Q4_K, Q5_K, Q6_K, Q8_0 and BF16 weights"
                          : !kernel_shape(w->ne[0], w->ne[1], x->ne[1]) ? "its shape is not whole 128 x 64 tiles"
                          : "its operands are not plain rows";
        note_declined(state(), w, x, why);
    }
    return false;
}

bool metal_wide_int8_run(ggml_backend* backend, ggml_tensor* node, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("w8a8: not a Metal backend");
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        const std::int64_t K = w->ne[0], N = w->ne[1], M = x->ne[1];
        const std::int64_t ld_x = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
        const std::int64_t ld_y = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device, nullptr)) throw std::runtime_error("w8a8: the int8 kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const ggml_metal_buffer_id w_id = tensor_id(w), x_id = tensor_id(x), y_id = tensor_id(node);

            grow(backend, s.act, static_cast<std::size_t>(M * K), "token code");
            grow(backend, s.act_peaks, static_cast<std::size_t>(M) * sizeof(float), "token peak");

            ggml_metal_buffer_id wcodes{}, wpeaks{};
            const bool make = weight_rows(s, backend, w, wcodes, wpeaks);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (make)
            {
                encode_weight_rows(s, enc, w_id, w->type, K, N, wcodes, wpeaks);
                s.prepared.fetch_add(1, std::memory_order_relaxed);
            }
            const ggml_metal_buffer_id act = region(s.act), tpeaks = region(s.act_peaks);
            encode_token_rows(s, enc, x_id, K, ld_x, M, act, tpeaks);
            encode_gemm(s, enc, false, act, wcodes, y_id, wpeaks, tpeaks, M, N, K, ld_y);
            [enc endEncoding];
            State* sp = &s;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusError) sp->failed.store(true, std::memory_order_release);
            }];
            [cb commit];
            s.last = cb;
            s.products.fetch_add(1, std::memory_order_relaxed);
            if (!s.said_running)
            {
                s.said_running = true;
                std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: the DiT's wide products run as int8 tensor-API GEMMs "
                                     "(each weight row and token rounded to 8 bits against its own peak, exact int32 sums, F32 "
                                     "result); weight rows are kept up to %s.\n",
                             s.keep_budget >= 0 ? (std::to_string(s.keep_budget / 1000000) + " MB").c_str()
                                                : "what leaves 8 GB of the working set free");
            }
            if (wait)
            {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError)
                    throw std::runtime_error(std::string("w8a8: a command buffer failed: ")
                                             + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            }
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: %s\n", e.what());
        return false;
    }
}

bool metal_wide_int8_lora_takes(const ggml_tensor* w, const ggml_tensor* x, std::int64_t min_rows,
                                 const ggml_tensor* const* downs, const ggml_tensor* const* ups, const int* slots, int nparts,
                                 std::int64_t slot_rows)
{
    if (!metal_wide_int8_takes(w, x, min_rows) || nparts <= 0 || nparts > 3) return false;
    if (slot_rows <= 0 || slot_rows % kBN != 0) return false;
    const std::int64_t K = w->ne[0], N = w->ne[1];
    for (int i = 0; i < nparts; i++)
    {
        const ggml_tensor* d = downs[i];
        const ggml_tensor* u = ups[i];
        if ((d->type != GGML_TYPE_F16 && d->type != GGML_TYPE_F32) || u->type != d->type || !ggml_is_contiguous(d)
            || !ggml_is_contiguous(u) || d->ne[0] != K || u->ne[0] != d->ne[1] || u->ne[1] != slot_rows || d->ne[2] != 1
            || u->ne[2] != 1 || d->ne[1] % 64 != 0 || slots[i] < 0 || (slots[i] + 1) * slot_rows > N)
            return false;
        if (d->ne[1] * x->ne[1] >= (std::int64_t(1) << 31)) return false;
    }
    return true;
}

bool metal_wide_int8_lora_run(ggml_backend* backend, ggml_tensor* node, int mask, std::int64_t slot_rows, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("w8a8: not a Metal backend");
        const ggml_tensor* w = node->src[0];
        const ggml_tensor* x = node->src[1];
        const std::int64_t K = w->ne[0], N = w->ne[1], M = x->ne[1];
        const std::int64_t ld_x = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
        const std::int64_t ld_y = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
        const ggml_tensor* downs[3] = {};
        const ggml_tensor* ups[3] = {};
        int slots[3] = {}, nparts = 0;
        for (int slot = 0; slot < 3; slot++)
        {
            if ((mask & (1 << slot)) == 0) continue;
            if (nparts == 3 || node->src[2 + 2 * nparts] == nullptr) throw std::runtime_error("w8a8: a LoRA node without its factors");
            downs[nparts] = node->src[2 + 2 * nparts];
            ups[nparts] = node->src[3 + 2 * nparts];
            slots[nparts++] = slot;
        }
        if (!metal_wide_int8_lora_takes(w, x, 1, downs, ups, slots, nparts, slot_rows))
            throw std::runtime_error("w8a8: a LoRA'd product the int8 route does not take");
        // The factors' and the shrink's places: part p's down [rank, K] and up [rows, rank] as BF16 in s.factors, its
        // shrink [M, rank] in s.shrink, each 256-byte aligned.
        auto up256 = [](std::size_t b) { return (b + 255) & ~std::size_t(255); };
        std::size_t dAt[3], uAt[3], sAt[3], fBytes = 0, sBytes = 0;
        LoraArgs la{};
        la.nparts = nparts;
        for (int i = 0; i < nparts; i++)
        {
            const std::int64_t rank = downs[i]->ne[1];
            dAt[i] = fBytes; fBytes = up256(fBytes + static_cast<std::size_t>(rank * K) * 2);
            uAt[i] = fBytes; fBytes = up256(fBytes + static_cast<std::size_t>(slot_rows * rank) * 2);
            sAt[i] = sBytes; sBytes = up256(sBytes + static_cast<std::size_t>(M * rank) * 2);
            la.row0[i] = static_cast<std::int32_t>(slots[i] * slot_rows);
            la.rows[i] = static_cast<std::int32_t>(slot_rows);
            la.rank[i] = static_cast<std::int32_t>(rank);
            la.s_off[i] = static_cast<std::int64_t>(sAt[i] / 2);
            la.u_off[i] = static_cast<std::int64_t>(uAt[i] / 2);
        }
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device, nullptr)) throw std::runtime_error("w8a8: the int8 kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const ggml_metal_buffer_id w_id = tensor_id(w), x_id = tensor_id(x), y_id = tensor_id(node);

            grow(backend, s.act, static_cast<std::size_t>(M * K), "token code");
            grow(backend, s.act_peaks, static_cast<std::size_t>(M) * sizeof(float), "token peak");
            grow(backend, s.act_bf16, static_cast<std::size_t>(M * K) * 2, "token BF16");
            grow(backend, s.factors, fBytes, "LoRA factor");
            grow(backend, s.shrink, sBytes, "LoRA shrink");
            ggml_metal_buffer_id wcodes{}, wpeaks{};
            const bool make = weight_rows(s, backend, w, wcodes, wpeaks);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (make)
            {
                encode_weight_rows(s, enc, w_id, w->type, K, N, wcodes, wpeaks);
                s.prepared.fetch_add(1, std::memory_order_relaxed);
            }
            const ggml_metal_buffer_id act = region(s.act), tpeaks = region(s.act_peaks), xb = region(s.act_bf16);
            encode_token_rows(s, enc, x_id, K, ld_x, M, act, tpeaks, &xb);
            for (int i = 0; i < nparts; i++)
            {
                const std::int64_t rank = downs[i]->ne[1];
                const ggml_metal_buffer_id dbf = region(s.factors.buffer, dAt[i], static_cast<std::size_t>(rank * K) * 2);
                const ggml_metal_buffer_id ubf = region(s.factors.buffer, uAt[i], static_cast<std::size_t>(slot_rows * rank) * 2);
                const ggml_metal_buffer_id sbf = region(s.shrink.buffer, sAt[i], static_cast<std::size_t>(M * rank) * 2);
                for (int f = 0; f < 2; f++)
                {
                    const ggml_tensor* t = f == 0 ? downs[i] : ups[i];
                    CastArgs c{ ggml_nelements(t), t->type == GGML_TYPE_F32 ? 1 : 0 };
                    [enc setComputePipelineState:pipeline(s, "tsg_bf16_cast")];
                    bind(enc, tensor_id(t), 0);
                    bind(enc, f == 0 ? dbf : ubf, 1);
                    [enc setBytes:&c length:sizeof(c) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((c.n + 255) / 256), 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                ShrinkArgs sh{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(rank), static_cast<std::int32_t>(K),
                               static_cast<std::int32_t>(rank) };
                [enc setComputePipelineState:pipeline(s, "tsg_lora_shrink")];
                bind(enc, xb, 0);
                bind(enc, dbf, 1);
                bind(enc, sbf, 2);
                [enc setBytes:&sh length:sizeof(sh) atIndex:3];
                const NSUInteger groups = static_cast<NSUInteger>((rank / kBN) * ((M + kBM - 1) / kBM));
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            GemmArgs ga{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                         static_cast<std::int32_t>(ld_y), kBand };
            [enc setComputePipelineState:pipeline(s, "tsg_w8a8_lora")];
            bind(enc, act, 0);
            bind(enc, wcodes, 1);
            bind(enc, y_id, 2);
            bind(enc, wpeaks, 3);
            bind(enc, tpeaks, 4);
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            bind(enc, region(s.shrink), 6);
            bind(enc, region(s.factors), 7);
            [enc setBytes:&la length:sizeof(la) atIndex:8];
            const NSUInteger groups = static_cast<NSUInteger>((N / kBN) * ((M + kBM - 1) / kBM));
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            State* sp = &s;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                if (done.status == MTLCommandBufferStatusError) sp->failed.store(true, std::memory_order_release);
            }];
            [cb commit];
            s.last = cb;
            s.products.fetch_add(1, std::memory_order_relaxed);
            if (wait)
            {
                [cb waitUntilCompleted];
                if (cb.status == MTLCommandBufferStatusError)
                    throw std::runtime_error(std::string("w8a8: a command buffer failed: ")
                                             + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            }
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: %s\n", e.what());
        return false;
    }
}

bool metal_int8_rot_available(ggml_backend* backend)
{
    ggml_metal_device_t dev = metal_device(backend);
    if (dev == nullptr) return false;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    @autoreleasepool
    {
        return library_ready(s, (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev), nullptr);
    }
}

bool metal_int8_rot_shape(std::int64_t K, std::int64_t N, std::int64_t T) { return kernel_shape(K, N, T); }

namespace
{
    // Commits a command buffer of the route's as metal_wide_int8_run does. Under s.mu.
    void commit(State& s, id<MTLCommandBuffer> cb, bool wait)
    {
        State* sp = &s;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusError) sp->failed.store(true, std::memory_order_release);
        }];
        [cb commit];
        s.last = cb;
        if (wait)
        {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError)
                throw std::runtime_error(std::string("int8 rows: a command buffer failed: ")
                                         + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
        }
    }

    ggml_metal_buffer_id shifted(ggml_metal_buffer_id r, std::size_t bytes)
    {
        r.offs += bytes;
        return r;
    }
}

bool metal_int8_rot_tokens(ggml_backend* backend, ggml_tensor* node, int group, bool swiglu, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("int8 rows: not a Metal backend");
        const ggml_tensor* x = node->src[0];
        if (x == nullptr || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0)
            throw std::runtime_error("int8 rows: the tokens are not F32 rows");
        const std::int64_t K = swiglu ? x->ne[0] / 2 : x->ne[0], T = x->ne[1];
        const std::int64_t ld = static_cast<std::int64_t>(x->nb[1] / sizeof(float));
        if ((group != 1 && group < 4) || K % group != 0 || ggml_nelements(node) < int8_rot_tokens_bytes(K, T) || (group == 1 && swiglu))
            throw std::runtime_error("int8 rows: a tokens node of the wrong size or rotation");
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device, nullptr)) throw std::runtime_error("int8 rows: the int8 kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const ggml_metal_buffer_id x_id = tensor_id(x), codes = tensor_id(node);
            const ggml_metal_buffer_id peaks = shifted(codes, static_cast<std::size_t>(int8_rot_tokens_peaks_at(K, T)));
            if (group > 1) grow(backend, s.rot, static_cast<std::size_t>(T * K) * sizeof(float), "rotated token");
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (group > 1)
            {
                const ggml_metal_buffer_id rot = region(s.rot);
                encode_rot_rows(s, enc, x_id, rot, K, ld, T, group, swiglu);
                encode_token_rows(s, enc, rot, K, K, T, codes, peaks);
            }
            else
                encode_token_rows(s, enc, x_id, K, ld, T, codes, peaks);   // unrotated published rows: the tokens as they are
            [enc endEncoding];
            commit(s, cb, wait);
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: %s\n", e.what());
        return false;
    }
}

bool metal_int8_rot_gemm(ggml_backend* backend, ggml_tensor* node, const Int8Rot* weight, bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("int8 rows: not a Metal backend");
        const ggml_tensor* tokens = node->src[0];
        if (weight == nullptr || tokens == nullptr || weight->buffer == nullptr) throw std::runtime_error("int8 rows: a product without its rows");
        const std::int64_t K = weight->K, N = weight->N, M = node->ne[1];
        const std::int64_t ld_y = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
        if (!kernel_shape(K, N, M) || node->ne[0] != N) throw std::runtime_error("int8 rows: a product that is not whole tiles");
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device, nullptr)) throw std::runtime_error("int8 rows: the int8 kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const ggml_metal_buffer_id act = tensor_id(tokens);
            const ggml_metal_buffer_id tpeaks = shifted(act, static_cast<std::size_t>(int8_rot_tokens_peaks_at(K, M)));
            const std::size_t peaks_at = static_cast<std::size_t>(static_cast<const char*>(weight->peaks) - static_cast<const char*>(weight->codes));
            const ggml_metal_buffer_id wcodes = region(weight->buffer, 0, peaks_at);
            const ggml_metal_buffer_id wpeaks = region(weight->buffer, peaks_at, static_cast<std::size_t>(N) * sizeof(float));
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_gemm(s, enc, false, act, wcodes, tensor_id(node), wpeaks, tpeaks, M, N, K, ld_y);
            [enc endEncoding];
            commit(s, cb, wait);
            s.products.fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: %s\n", e.what());
        return false;
    }
}

bool metal_int8_rot_lora_takes(const ggml_tensor* x, std::int64_t K, std::int64_t N, std::int64_t slot_rows, int mask,
                               const std::int64_t* ranks, int nparts)
{
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (nparts <= 0 || nparts > 3 || mask <= 0 || mask >= 8 || slot_rows <= 0 || slot_rows % kBN != 0) return false;
    int n = 0;
    for (int slot = 0; slot < 3; slot++)
    {
        if ((mask & (1 << slot)) == 0) continue;
        if (n >= nparts || ranks[n] <= 0 || ranks[n] % kBN != 0 || (slot + 1) * slot_rows > N) return false;
        n++;
    }
    return n == nparts && kernel_shape(K, N, x->ne[1]);
}

bool metal_int8_rot_gemm_lora(ggml_backend* backend, ggml_tensor* node, const Int8Rot* weight, int mask, std::int64_t slot_rows,
                              bool wait)
{
    try
    {
        ggml_metal_device_t dev = metal_device(backend);
        if (dev == nullptr) throw std::runtime_error("int8 rows: not a Metal backend");
        const ggml_tensor* tokens = node->src[0];
        const ggml_tensor* x = node->src[1];
        if (weight == nullptr || tokens == nullptr || x == nullptr) throw std::runtime_error("int8 rows: a LoRA'd product without its operands");
        const std::int64_t K = weight->K, N = weight->N, M = node->ne[1];
        const std::int64_t ld_y = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
        const ggml_tensor* downs[3] = {};
        const ggml_tensor* ups[3] = {};
        std::int64_t ranks[3] = {};
        int slots[3] = {}, nparts = 0;
        for (int slot = 0; slot < 3; slot++)
        {
            if ((mask & (1 << slot)) == 0) continue;
            if (nparts == 3 || node->src[2 + 2 * nparts] == nullptr) throw std::runtime_error("int8 rows: a LoRA node without its factors");
            downs[nparts] = node->src[2 + 2 * nparts];
            ups[nparts] = node->src[3 + 2 * nparts];
            ranks[nparts] = downs[nparts]->ne[1];
            slots[nparts++] = slot;
        }
        if (!metal_int8_rot_lora_takes(x, K, N, slot_rows, mask, ranks, nparts))
            throw std::runtime_error("int8 rows: a LoRA'd product that is not whole tiles");
        auto up256 = [](std::size_t b) { return (b + 255) & ~std::size_t(255); };
        std::size_t dAt[3], uAt[3], sAt[3], fBytes = 0, sBytes = 0;
        LoraArgs la{};
        la.nparts = nparts;
        for (int i = 0; i < nparts; i++)
        {
            const std::int64_t rank = ranks[i];
            dAt[i] = fBytes; fBytes = up256(fBytes + static_cast<std::size_t>(rank * K) * 2);
            uAt[i] = fBytes; fBytes = up256(fBytes + static_cast<std::size_t>(slot_rows * rank) * 2);
            sAt[i] = sBytes; sBytes = up256(sBytes + static_cast<std::size_t>(M * rank) * 2);
            la.row0[i] = static_cast<std::int32_t>(slots[i] * slot_rows);
            la.rows[i] = static_cast<std::int32_t>(slot_rows);
            la.rank[i] = static_cast<std::int32_t>(rank);
            la.s_off[i] = static_cast<std::int64_t>(sAt[i] / 2);
            la.u_off[i] = static_cast<std::int64_t>(uAt[i] / 2);
        }
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            if (!library_ready(s, device, nullptr)) throw std::runtime_error("int8 rows: the int8 kernels are not available");
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            grow(backend, s.act_bf16, static_cast<std::size_t>(M * K) * 2, "token BF16");
            grow(backend, s.factors, fBytes, "LoRA factor");
            grow(backend, s.shrink, sBytes, "LoRA shrink");
            const ggml_metal_buffer_id act = tensor_id(tokens);
            const ggml_metal_buffer_id tpeaks = shifted(act, static_cast<std::size_t>(int8_rot_tokens_peaks_at(K, M)));
            const std::size_t peaks_at = static_cast<std::size_t>(static_cast<const char*>(weight->peaks) - static_cast<const char*>(weight->codes));
            const ggml_metal_buffer_id wcodes = region(weight->buffer, 0, peaks_at);
            const ggml_metal_buffer_id wpeaks = region(weight->buffer, peaks_at, static_cast<std::size_t>(N) * sizeof(float));
            const ggml_metal_buffer_id xb = region(s.act_bf16);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            auto cast = [&](const ggml_metal_buffer_id& src, const ggml_metal_buffer_id& dst, std::int64_t n, bool f32) {
                CastArgs c{ n, f32 ? 1 : 0 };
                [enc setComputePipelineState:pipeline(s, "tsg_bf16_cast")];
                bind(enc, src, 0);
                bind(enc, dst, 1);
                [enc setBytes:&c length:sizeof(c) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n + 255) / 256), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            cast(tensor_id(x), xb, M * K, true);   // the unrotated activations, as the shrink reads them
            for (int i = 0; i < nparts; i++)
            {
                const std::int64_t rank = ranks[i];
                const ggml_metal_buffer_id dbf = region(s.factors.buffer, dAt[i], static_cast<std::size_t>(rank * K) * 2);
                const ggml_metal_buffer_id ubf = region(s.factors.buffer, uAt[i], static_cast<std::size_t>(slot_rows * rank) * 2);
                const ggml_metal_buffer_id sbf = region(s.shrink.buffer, sAt[i], static_cast<std::size_t>(M * rank) * 2);
                cast(tensor_id(downs[i]), dbf, ggml_nelements(downs[i]), downs[i]->type == GGML_TYPE_F32);
                cast(tensor_id(ups[i]), ubf, ggml_nelements(ups[i]), ups[i]->type == GGML_TYPE_F32);
                ShrinkArgs sh{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(rank), static_cast<std::int32_t>(K),
                               static_cast<std::int32_t>(rank) };
                [enc setComputePipelineState:pipeline(s, "tsg_lora_shrink")];
                bind(enc, xb, 0);
                bind(enc, dbf, 1);
                bind(enc, sbf, 2);
                [enc setBytes:&sh length:sizeof(sh) atIndex:3];
                const NSUInteger groups = static_cast<NSUInteger>((rank / kBN) * ((M + kBM - 1) / kBM));
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            GemmArgs ga{ static_cast<std::int32_t>(M), static_cast<std::int32_t>(N), static_cast<std::int32_t>(K),
                         static_cast<std::int32_t>(ld_y), kBand };
            [enc setComputePipelineState:pipeline(s, "tsg_w8a8_lora")];
            bind(enc, act, 0);
            bind(enc, wcodes, 1);
            bind(enc, tensor_id(node), 2);
            bind(enc, wpeaks, 3);
            bind(enc, tpeaks, 4);
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            bind(enc, region(s.shrink), 6);
            bind(enc, region(s.factors), 7);
            [enc setBytes:&la length:sizeof(la) atIndex:8];
            const NSUInteger groups = static_cast<NSUInteger>((N / kBN) * ((M + kBM - 1) / kBM));
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            commit(s, cb, wait);
            s.products.fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }
    catch (const std::exception& e)
    {
        set_last_error(e.what());
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_metal: %s\n", e.what());
        return false;
    }
}

bool metal_wide_int8_finish()
{
    State& s = state();
    id<MTLCommandBuffer> last = nil;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        last = s.last;
        s.last = nil;
    }
    if (last != nil) [last waitUntilCompleted];
    return !s.failed.exchange(false, std::memory_order_acq_rel);
}

void metal_wide_int8_forget()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.kept.empty()) return;
    if (s.last != nil) [s.last waitUntilCompleted];
    for (auto& kv : s.kept) kv.second.mem.free();
    s.kept.clear();
    s.kept_bytes = 0;
}

void metal_wide_int8_forget_range(const void* base, std::size_t bytes)
{
    if (base == nullptr || bytes == 0) return;
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    const auto* lo = static_cast<const char*>(base);
    const auto* hi = lo + bytes;
    bool waited = false;
    for (auto it = s.kept.begin(); it != s.kept.end();)
    {
        const auto* p = static_cast<const char*>(std::get<0>(it->first));
        if (p >= lo && p < hi)
        {
            if (!waited && s.last != nil) [s.last waitUntilCompleted];
            waited = true;
            s.kept_bytes -= it->second.mem.bytes;
            it->second.mem.free();
            it = s.kept.erase(it);
        }
        else
            ++it;
    }
}

void metal_wide_int8_release()
{
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.last != nil) [s.last waitUntilCompleted];
    s.last = nil;
    for (auto& kv : s.kept) kv.second.mem.free();
    s.kept.clear();
    s.kept_bytes = 0;
    s.act.free();
    s.act_peaks.free();
    s.wscratch.free();
    s.wscratch_peaks.free();
    s.act_bf16.free();
    s.factors.free();
    s.shrink.free();
    s.rot.free();
    s.said_scratch = false;
}
} // namespace tsg

// ---- exports

// The bytes of int8 weight rows the route may keep on the device (the diffusion residency plan's share; < 0: what leaves
// 8 GB of the working set free). Rows already kept past a smaller budget are dropped.
TSG_EXPORT void TSGgml_WideInt8Keep(std::int64_t bytes)
{
    State& s = state();
    {
        std::lock_guard<std::mutex> lock(s.mu);
        s.keep_budget = bytes;
        if (bytes < 0 || s.kept_bytes <= static_cast<std::size_t>(bytes)) return;
    }
    tsg::metal_wide_int8_forget();
}

// Drops the kept rows and the scratch.
TSG_EXPORT void TSGgml_WideInt8Release() { tsg::metal_wide_int8_release(); }

// Tests: -1 reads TS_DIFFUSION_PRODUCTS (the default), 0 turns the route off, 1 on (as int8). Returns the previous value.
TSG_EXPORT int TSGgml_WideInt8Override(int mode)
{
    return g_override.exchange(mode < 0 ? -1 : mode > 0 ? 1 : 0, std::memory_order_acq_rel);
}

// out (n entries): [0] the route runs on the process's backend (1/0), [1] products run, [2] weights' rows made, [3] of them
// made for one product (past the kept budget), [4] wide products declined, [5] bytes of rows kept, [6] kept weights,
// [7] the keep budget (-1 unset). Returns how many were written.
TSG_EXPORT int TSGgml_WideInt8Status(std::int64_t* out, int n)
{
    if (out == nullptr || n <= 0) return 0;
    State& s = state();
    std::int64_t v[8];
    v[0] = tsg::g_backend_type == tsg::BACKEND_TYPE_METAL && tsg::metal_wide_int8_enabled(g_backend) ? 1 : 0;
    v[1] = s.products.load();
    v[2] = s.prepared.load();
    v[3] = s.made_each_time.load();
    v[4] = s.declined.load();
    {
        std::lock_guard<std::mutex> lock(s.mu);
        v[5] = static_cast<std::int64_t>(s.kept_bytes);
        v[6] = static_cast<std::int64_t>(s.kept.size());
        v[7] = s.keep_budget;
    }
    const int k = n < 8 ? n : 8;
    for (int i = 0; i < k; i++) out[i] = v[i];
    return k;
}

// Tests: the route's three steps on host data, on the process's Metal backend's device: weight `w` (`type`, K x N, its
// ggml bytes) to int8 rows (wcodes [N, K], wpeak [N]), tokens x (F32 [T, K]) to int8 rows (xcodes [T, K], xpeak [T]), and
// their product as int32 sums (sums [T, N]) and as the route's F32 result (out [T, N]). Any output may be null. 1 on
// success, 0 with the last error.
TSG_EXPORT int TSGgml_WideInt8Probe(int type, std::int64_t K, std::int64_t N, std::int64_t T, const void* w, std::int64_t wbytes,
                                    const float* x, std::int8_t* wcodes, float* wpeak, std::int8_t* xcodes, float* xpeak,
                                    std::int32_t* sums, float* out)
{
    try
    {
        if (tsg::g_backend_type != tsg::BACKEND_TYPE_METAL || g_backend == nullptr)
            throw std::runtime_error("w8a8 probe: the process's backend is not ggml_metal");
        ggml_metal_device_t dev = metal_device(g_backend);
        const ggml_type t = static_cast<ggml_type>(type);
        if (weight_kernel(t) == nullptr) throw std::runtime_error("w8a8 probe: no weight kernel for this type");
        if (wbytes < static_cast<std::int64_t>(ggml_row_size(t, K) * N)) throw std::runtime_error("w8a8 probe: too few weight bytes");
        if (!kernel_shape(K, N, T)) throw std::runtime_error("w8a8 probe: the shape is not whole tiles (K % 128, N % 64, T >= 64)");
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            std::string why;
            if (!library_ready(s, device, &why)) throw std::runtime_error("w8a8 probe: " + why);
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const MTLResourceOptions shared = MTLResourceStorageModeShared;
            id<MTLBuffer> bw = [device newBufferWithBytes:w length:static_cast<std::size_t>(wbytes) options:shared];
            id<MTLBuffer> bx = [device newBufferWithBytes:x length:static_cast<std::size_t>(T * K) * sizeof(float) options:shared];
            id<MTLBuffer> bwc = [device newBufferWithLength:static_cast<std::size_t>(N * K) options:shared];
            id<MTLBuffer> bwp = [device newBufferWithLength:static_cast<std::size_t>(N) * sizeof(float) options:shared];
            id<MTLBuffer> bxc = [device newBufferWithLength:static_cast<std::size_t>(T * K) options:shared];
            id<MTLBuffer> bxp = [device newBufferWithLength:static_cast<std::size_t>(T) * sizeof(float) options:shared];
            id<MTLBuffer> bs = [device newBufferWithLength:static_cast<std::size_t>(T * N) * sizeof(float) options:shared];
            id<MTLBuffer> bo = [device newBufferWithLength:static_cast<std::size_t>(T * N) * sizeof(float) options:shared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_weight_rows(s, enc, plain(bw), t, K, N, plain(bwc), plain(bwp));
            encode_token_rows(s, enc, plain(bx), K, K, T, plain(bxc), plain(bxp));
            encode_gemm(s, enc, true, plain(bxc), plain(bwc), plain(bs), plain(bwp), plain(bxp), T, N, K, N);
            encode_gemm(s, enc, false, plain(bxc), plain(bwc), plain(bo), plain(bwp), plain(bxp), T, N, K, N);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError)
                throw std::runtime_error(std::string("w8a8 probe: the command buffer failed: ")
                                         + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            if (wcodes != nullptr) std::memcpy(wcodes, bwc.contents, static_cast<std::size_t>(N * K));
            if (wpeak != nullptr) std::memcpy(wpeak, bwp.contents, static_cast<std::size_t>(N) * sizeof(float));
            if (xcodes != nullptr) std::memcpy(xcodes, bxc.contents, static_cast<std::size_t>(T * K));
            if (xpeak != nullptr) std::memcpy(xpeak, bxp.contents, static_cast<std::size_t>(T) * sizeof(float));
            if (sums != nullptr) std::memcpy(sums, bs.contents, static_cast<std::size_t>(T * N) * sizeof(std::int32_t));
            if (out != nullptr) std::memcpy(out, bo.contents, static_cast<std::size_t>(T * N) * sizeof(float));
        }
        tsg::clear_last_error();
        return 1;
    }
    catch (const std::exception& e)
    {
        tsg::set_last_error(e.what());
        return 0;
    }
}

// Tests: the rotated INT8 form's steps on host data, on the process's Metal backend's device: weight `w` (ggml `type`,
// [K, N], its bytes) to rotated int8 rows on the host (tsg::int8_rot_convert_host, as the form makes them for ggml_metal),
// tokens x (F32 [T, K], or [T, 2K] rows of [gate | value] with swiglu) to rotated int8 rows by the kernels (xcodes [T, K],
// xpeak [T]), and their product as int32 sums (sums [T, N]) and as the form's F32 result (out [T, N]). Any output may be
// null. 1 on success, 0 with the last error.
TSG_EXPORT int TSGgml_MetalInt8RotProbe(int type, std::int64_t K, std::int64_t N, std::int64_t T, int group, const void* w,
                                        std::int64_t wbytes, const float* x, int swiglu, std::int8_t* wcodes, float* wpeak,
                                        std::int8_t* xcodes, float* xpeak, std::int32_t* sums, float* out)
{
    try
    {
        if (tsg::g_backend_type != tsg::BACKEND_TYPE_METAL || g_backend == nullptr)
            throw std::runtime_error("int8 rows probe: the process's backend is not ggml_metal");
        ggml_metal_device_t dev = metal_device(g_backend);
        if (!tsg::int8_rot_takes(type, K, N) || wbytes < static_cast<std::int64_t>(ggml_row_size(static_cast<ggml_type>(type), K) * N))
            throw std::runtime_error("int8 rows probe: not a weight the form takes");
        if (!kernel_shape(K, N, T) || group < 1 || K % group != 0)
            throw std::runtime_error("int8 rows probe: the shape is not whole tiles (K % 128, N % 64, T >= 64)");
        std::vector<std::int8_t> hostCodes(static_cast<std::size_t>(N * K));
        std::vector<float> hostPeaks(static_cast<std::size_t>(N));
        tsg::Int8RotSource source;
        source.type = type;
        source.data = w;
        if (!tsg::int8_rot_convert_host(source, K, N, group, hostCodes.data(), hostPeaks.data()))
            throw std::runtime_error("int8 rows probe: the weight could not be converted");
        const std::int64_t xk = swiglu ? 2 * K : K;
        State& s = state();
        std::lock_guard<std::mutex> lock(s.mu);
        @autoreleasepool
        {
            id<MTLDevice> device = (__bridge id<MTLDevice>) ggml_metal_device_get_obj(dev);
            std::string why;
            if (!library_ready(s, device, &why)) throw std::runtime_error("int8 rows probe: " + why);
            id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
            const MTLResourceOptions shared = MTLResourceStorageModeShared;
            id<MTLBuffer> bx = [device newBufferWithBytes:x length:static_cast<std::size_t>(T * xk) * sizeof(float) options:shared];
            id<MTLBuffer> br = [device newBufferWithLength:static_cast<std::size_t>(T * K) * sizeof(float) options:shared];
            id<MTLBuffer> bwc = [device newBufferWithBytes:hostCodes.data() length:hostCodes.size() options:shared];
            id<MTLBuffer> bwp = [device newBufferWithBytes:hostPeaks.data() length:hostPeaks.size() * sizeof(float) options:shared];
            id<MTLBuffer> bxc = [device newBufferWithLength:static_cast<std::size_t>(T * K) options:shared];
            id<MTLBuffer> bxp = [device newBufferWithLength:static_cast<std::size_t>(T) * sizeof(float) options:shared];
            id<MTLBuffer> bs = [device newBufferWithLength:static_cast<std::size_t>(T * N) * sizeof(float) options:shared];
            id<MTLBuffer> bo = [device newBufferWithLength:static_cast<std::size_t>(T * N) * sizeof(float) options:shared];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (group >= 4) encode_rot_rows(s, enc, plain(bx), plain(br), K, xk, T, group, swiglu != 0);
            encode_token_rows(s, enc, group >= 4 ? plain(br) : plain(bx), K, K, T, plain(bxc), plain(bxp));
            encode_gemm(s, enc, true, plain(bxc), plain(bwc), plain(bs), plain(bwp), plain(bxp), T, N, K, N);
            encode_gemm(s, enc, false, plain(bxc), plain(bwc), plain(bo), plain(bwp), plain(bxp), T, N, K, N);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError)
                throw std::runtime_error(std::string("int8 rows probe: the command buffer failed: ")
                                         + (cb.error ? cb.error.localizedDescription.UTF8String : "?"));
            if (wcodes != nullptr) std::memcpy(wcodes, hostCodes.data(), hostCodes.size());
            if (wpeak != nullptr) std::memcpy(wpeak, hostPeaks.data(), hostPeaks.size() * sizeof(float));
            if (xcodes != nullptr) std::memcpy(xcodes, bxc.contents, static_cast<std::size_t>(T * K));
            if (xpeak != nullptr) std::memcpy(xpeak, bxp.contents, static_cast<std::size_t>(T) * sizeof(float));
            if (sums != nullptr) std::memcpy(sums, bs.contents, static_cast<std::size_t>(T * N) * sizeof(std::int32_t));
            if (out != nullptr) std::memcpy(out, bo.contents, static_cast<std::size_t>(T * N) * sizeof(float));
        }
        tsg::clear_last_error();
        return 1;
    }
    catch (const std::exception& e)
    {
        tsg::set_last_error(e.what());
        return 0;
    }
}
