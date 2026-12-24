// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml_ops_scaled_products.h"
#include "ggml-alloc.h"
#include "ggml_ops_head_norm.h"
#if defined(TSG_GGML_USE_METAL)
#include "ggml-metal.h"
#endif
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "ggml_ops_flash_attn_guard.h"
#include "ggml_ops_bonsai.h"
#include "ggml_ops_host_read_gate.h"
#include "ggml_ops_cpu_graph.h"

#if defined(_WIN32)
#define TSG_EXPORT extern "C" __declspec(dllexport)
#elif defined(__clang__) || defined(__GNUC__)
#define TSG_EXPORT extern "C" __attribute__((visibility("default")))
#else
#define TSG_EXPORT extern "C"
#endif

// ---------------------------------------------------------------------------
// Memory pool: reuse GGML context buffers to avoid per-op allocation overhead
// ---------------------------------------------------------------------------
namespace ggml_pool
{
    constexpr std::size_t k_pool_buffer_size = 32 * 1024 * 1024;
    constexpr int k_pool_initial_count = 8;
    constexpr int k_pool_max_count = 32;

    struct PoolEntry
    {
        void* ptr = nullptr;
        std::size_t size = 0;
    };

    PoolEntry acquire(std::size_t required_size);
    void release(PoolEntry e);
    void ensure_initial_pool();
}

// ---------------------------------------------------------------------------
// Internal shared types, globals, and helpers
namespace tsg
{
    // --- Tensor descriptor structs ---

    struct TensorView2DDesc
    {
        void* data;
        int dim0;
        int dim1;
        int stride0;
        int stride1;
        std::int64_t raw_bytes;
    };

    struct TensorView3DDesc
    {
        void* data;
        int dim0;
        int dim1;
        int dim2;
        int stride0;
        int stride1;
        int stride2;
        std::int64_t raw_bytes;
    };

    struct TensorView4DDesc
    {
        void* data;
        int ne0;
        int ne1;
        int ne2;
        int ne3;
        std::int64_t nb1;
        std::int64_t nb2;
        std::int64_t nb3;
        std::int64_t raw_bytes;
    };

    struct ContiguousTensorDesc
    {
        void* data;
        std::int64_t element_count;
        int element_type;
    };

    struct QuantizedWeightDesc
    {
        void* data;
        int ggml_type;
        std::int64_t ne0;
        std::int64_t ne1;
        std::int64_t raw_bytes;
    };

    // --- Data type constants ---

    constexpr int TSG_DTYPE_F32 = 0;
    constexpr int TSG_DTYPE_I32 = 3;

    // --- Op-code enumerations ---

    enum class UnaryOpCode : int
    {
        Neg = 1, Exp = 2, Log = 3, Sqrt = 4, Relu = 5,
        Sigmoid = 6, Tanh = 7, SiLU = 8, Step = 9,
        Abs = 10, Sign = 11, GELU = 12, GELUErf = 13,
    };

    enum class FusedActMulOpCode : int
    {
        SiLUMul = 1, GELUMul = 2, SigmoidMul = 3,
    };

    enum class BinaryTensorOpCode : int
    {
        Add = 1, Sub = 2, Mul = 3, Div = 4,
    };

    enum class BinaryScalarOpCode : int
    {
        Add = 1, Sub = 2, ReverseSub = 3,
        Mul = 4, Div = 5, ReverseDiv = 6,
    };

    enum class ActivationGradOpCode : int
    {
        Relu = 1, Sigmoid = 2, Tanh = 3, SiLU = 4,
    };

    enum class NormOpCode : int
    {
        LayerNorm = 1, RmsNorm = 2,
    };

    enum class ReductionOpCode : int
    {
        Sum = 1, Mean = 2,
    };

    enum class IndexReductionOpCode : int
    {
        Argmin = 1, Argmax = 2,
    };

    // --- Tensor binding helpers ---

    struct TensorBinding
    {
        ggml_tensor* storage = nullptr;
        ggml_tensor* tensor = nullptr;
        std::size_t raw_bytes = 0;
    };

    struct HostPtrBinding
    {
        TensorBinding binding;
        ggml_backend_buffer_t buffer = nullptr;
    };

    // --- Global state ---

    extern thread_local std::string g_last_error;
    // A one-shot that can be UN-shot. This was a std::once_flag, which is exactly
    // right for "initialise the backend once" and exactly wrong for the one thing
    // that turned out to be needed: on Metal a refused command buffer latches
    // has_error inside ggml-metal, and the ONLY way to clear it is to build the
    // backend again. A once_flag cannot be reset, so recovery was impossible in
    // process and an iPhone that had been sent to the background at the wrong
    // moment stayed broken until it was force-quit. See TSGgml_RecreateBackend.
    extern std::mutex g_backend_init_mutex;
    extern bool g_backend_initialized;
    extern int g_backend_type;

    enum class CachedBufferMode
    {
        HostPtr,
        DeviceCopy,
    };

    struct CachedHostBuffer {
        ggml_backend_buffer_t buffer = nullptr;
        std::size_t bytes = 0;
        std::size_t buffer_size = 0;
        CachedBufferMode mode = CachedBufferMode::HostPtr;
        // Allocation size (0 = never) that has been through the backend's
        // init_tensor for this buffer. Every later graph binds a FRESH
        // ggml_tensor to the same buffer and address, and re-running
        // init_tensor is not free: ggml-cuda zeroes a quantized tensor's
        // padding with a cudaMemset, so a 600-weight prefill graph issued 600
        // of them re-zeroing padding that has been zero since the weight was
        // first uploaded.
        //
        // Matched on the ALLOC size rather than a bare flag: that is what
        // decides how much padding init_tensor would zero, so skipping it for
        // a larger tensor would leave the extra padding holding whatever the
        // allocator last put there - which a quantized matmul reads as NaN.
        std::size_t initialized_alloc_size = 0;
        // Address the first successful bind resolved to (the device copy's base,
        // or the host pointer for a zero-copy wrap). Recording it lets a repeat
        // bind attach with two assignments and no backend calls at all.
        void* bound_addr = nullptr;
        // Where this entry's device copy starts in `buffer`. Non-zero only for a
        // slice of a buffer shared by several keys (TSGgml_ZeroDeviceCopies: one
        // allocation for a request slot's caches instead of one per layer), whose
        // owners are counted in DeviceState::shared_buffer_refs. Use
        // cached_buffer_addr / release_cached_buffer_locked, never the buffer's
        // base or ggml_backend_buffer_free, on host-cache entries.
        std::size_t offset = 0;
    };

    // --- Multi-device (tensor-parallel) state -------------------------------
    //
    // The bridge historically owned a single ggml backend (`g_backend`). Tensor
    // parallelism needs one backend per GPU, each with its own buffer caches:
    // a *replicated* weight (an RMSNorm alpha, say) has one host pointer but
    // must have a distinct device-resident copy per rank, so a single
    // pointer-keyed cache would hand rank 1 a buffer that lives on rank 0's GPU.
    //
    // Every rank's state therefore lives in its own DeviceState slot, and the
    // active slot is selected per *thread* (`g_active_rank`). Single-device runs
    // never leave rank 0, so the layout is identical to the old singleton.
    //
    // `g_backend` is kept as a macro that resolves to the active slot's backend
    // (see below) so the ~500 existing use sites keep working unchanged.
    constexpr int TSG_MAX_DEVICES = 16;

    struct DeviceState
    {
        ggml_backend_t backend = nullptr;
        // Explicit-F32 Spark projections share this rank's CUDA stream while
        // keeping their private cuBLAS math policy out of the ordinary backend.
        // The sidecar must be released before backend replacement/teardown.
        ggml_backend_t spark_float32_backend = nullptr;
        std::mutex spark_float32_mutex;
        // Inkling 2's fused-op backend over this rank's ggml-cuda backend (made at its first use; null where it cannot
        // be made, and not asked again until the backend is released). One per rank, released with the backend as the
        // Spark sidecar is: a layer split runs each stage's graphs on its own rank's backend.
        ggml_backend_t inkling_fused_backend = nullptr;
        bool inkling_fused_made = false;
        std::mutex inkling_fused_mutex;
        // Index into the ggml device list this slot was initialized from
        // (== the CUDA/Vulkan ordinal). -1 until initialized.
        int device_index = -1;

        std::mutex host_buffer_cache_mutex;
        std::unordered_map<void*, CachedHostBuffer> host_buffer_cache;
        std::mutex preloaded_buffer_cache_mutex;
        std::unordered_map<void*, CachedHostBuffer> preloaded_buffer_cache;

        std::unordered_set<void*> offloadable_keys;
        std::list<void*> offloadable_lru;
        std::unordered_map<void*, std::list<void*>::iterator> offloadable_lru_map;
        std::int64_t offloadable_resident_bytes = 0;
        std::int64_t offloadable_budget = 0;

        std::int64_t device_copy_resident_bytes = 0;
        std::int64_t device_copy_budget_bytes = 0;

        // Host-cache entries sharing one device buffer (slices at their offsets),
        // by buffer: the last entry released frees it. Guarded by
        // host_buffer_cache_mutex.
        std::unordered_map<ggml_backend_buffer_t, int> shared_buffer_refs;
    };

    extern DeviceState g_device_states[TSG_MAX_DEVICES];
    // Number of initialized device slots. 1 for the classic single-device path. The slots (and their backends) stay
    // until TSGgml_Shutdown, so the loops over every rank's caches and the rank checks read this; whether ranks past 0 are
    // in use is multi_device_live().
    extern std::atomic<int> g_device_count;
    // The multi-device contexts not retired yet: every multi-device init over two or more ranks (TSGgml_TensorParallelInit,
    // TSGgml_MultiDeviceInit, TSGgml_TensorParallelInitLoopback) adds one, the owner of its context gives it back
    // (TSGgml_ReleaseMultiDevice: GgmlContext.ReleasePoolForDisposal, the disposal of its tensor-parallel group), and a
    // teardown (TSGgml_Shutdown) clears them and starts a new epoch, so a context from before it gives back nothing.
    extern std::atomic<int> g_live_multi_device_contexts;
    extern std::atomic<std::int64_t> g_device_epoch;
    // Whether a context over several device slots may still run. The single-device paths (fused kernels, the prompt
    // conveyor, the device-copy shortcuts that address one device's copy of a key) gate on its absence. They had gated on
    // g_device_count, which stays at its peak until TSGgml_Shutdown: one multi-device context turned them off for the rest
    // of the process, every later single-device model and test included. A count, not the last init's identity: one
    // multi-device context retired while another is still live (a second tensor-parallel model made beside the first, then
    // disposed) leaves them off until the other is retired too.
    inline bool multi_device_live()
    {
        return g_live_multi_device_contexts.load(std::memory_order_acquire) > 0
            && g_device_count.load(std::memory_order_acquire) > 1;
    }
    // Active rank for the calling thread. Per-thread so a rank worker pool can
    // drive several GPUs concurrently without stepping on each other.
    extern thread_local int g_active_rank;

    // Cluster-wide tensor-parallel geometry, for a run split across NODES.
    // g_device_count is this process's share; these two describe the whole
    // group. Both stay at their defaults for a single-node run, where the
    // helpers below then reduce to the local values exactly.
    //
    // These exist because expert parallelism is sharded GLOBALLY: the managed
    // side slices the expert stack by the cluster degree, so a kernel that
    // derived its geometry from the LOCAL degree declared a tensor with more
    // experts than the bytes bound to it and let the router address the
    // difference - uninitialised VRAM, silently, on every multi-node MoE token.
    extern std::atomic<int> g_tp_global_degree;   // 0 = single node
    extern std::atomic<int> g_tp_rank_offset;     // this node's first global rank

    // Cluster degree, falling back to the local one when nothing set it.
    inline int tp_global_degree(int local_degree)
    {
        const int g = g_tp_global_degree.load(std::memory_order_relaxed);
        return g > 0 ? g : local_degree;
    }

    // This thread's rank within the whole group.
    inline int tp_global_rank()
    {
        return g_tp_rank_offset.load(std::memory_order_relaxed) + g_active_rank;
    }

    inline DeviceState& dev() { return g_device_states[g_active_rank]; }
    inline DeviceState& dev(int rank) { return g_device_states[rank]; }
    inline ggml_backend_t& active_backend() { return g_device_states[g_active_rank].backend; }

    // Scoped rank switch — restores the previous rank on destruction so an early
    // return or a thrown exception cannot leave the thread pointed at the wrong GPU.
    struct ScopedRank
    {
        int previous;
        explicit ScopedRank(int rank) : previous(g_active_rank) { g_active_rank = rank; }
        ~ScopedRank() { g_active_rank = previous; }
        ScopedRank(const ScopedRank&) = delete;
        ScopedRank& operator=(const ScopedRank&) = delete;
    };

    // --- MoE expert weight offload state ---
    //
    // When a host data pointer is registered as offloadable (via
    // TSGgml_RegisterOffloadable, typically driven by C# for MoE expert
    // weights), its CachedHostBuffer entry participates in an LRU that is
    // bounded by g_offloadable_budget (set via TSGgml_SetOffloadableBudget).
    // Entries past the budget are evicted from the tail of the LRU at the
    // next cache-miss insert, which frees the MTLBuffer wrapper and releases
    // Metal's claim on the underlying mmap pages so the OS may reclaim them.
    // All of these are guarded by g_host_buffer_cache_mutex.
    // (per-rank; see DeviceState)

    // --- Device-copy VRAM budget (discrete-GPU backends, e.g. CUDA) ---
    //
    // When g_device_copy_budget_bytes > 0, try_get_cacheable_tensor_buffer
    // refuses to create a NEW device-local copy buffer once the resident
    // device-copy total would exceed the budget; the caller's bind falls back
    // to the per-graph upload path (the tensor streams to the GPU each graph
    // instead of becoming resident). This prevents VRAM oversubscription: on
    // Windows WDDM an oversubscribed working set is transparently paged
    // between VRAM and system RAM on every command submission, which measured
    // far slower than explicit per-step streaming for diffusion decode.
    // 0 = unlimited (correct when everything fits).
    // Both guarded by g_host_buffer_cache_mutex.
    // (per-rank; see DeviceState)

    // --- Backend constants ---

    // Compatibility shims: the pre-TP bridge referenced these as plain globals.
    // Routing them through the active DeviceState keeps every existing use site
    // (~500 across the op files) correct on both the single-device and the
    // tensor-parallel paths without touching them.
#define g_backend                       (::tsg::active_backend())
#define g_host_buffer_cache_mutex       (::tsg::dev().host_buffer_cache_mutex)
#define g_host_buffer_cache             (::tsg::dev().host_buffer_cache)
#define g_preloaded_buffer_cache_mutex  (::tsg::dev().preloaded_buffer_cache_mutex)
#define g_preloaded_buffer_cache        (::tsg::dev().preloaded_buffer_cache)
#define g_offloadable_keys              (::tsg::dev().offloadable_keys)
#define g_offloadable_lru               (::tsg::dev().offloadable_lru)
#define g_offloadable_lru_map           (::tsg::dev().offloadable_lru_map)
#define g_offloadable_resident_bytes    (::tsg::dev().offloadable_resident_bytes)
#define g_offloadable_budget            (::tsg::dev().offloadable_budget)
#define g_device_copy_resident_bytes    (::tsg::dev().device_copy_resident_bytes)
#define g_device_copy_budget_bytes      (::tsg::dev().device_copy_budget_bytes)
#define g_shared_buffer_refs            (::tsg::dev().shared_buffer_refs)

    // A host-cache entry's device address (its buffer's base plus its slice offset).
    inline void* cached_buffer_addr(const CachedHostBuffer& entry)
    {
        void* base = entry.buffer != nullptr ? ggml_backend_buffer_get_base(entry.buffer) : nullptr;
        return base != nullptr ? static_cast<char*>(base) + entry.offset : nullptr;
    }

    // --diffusion-products int8 on ggml_metal keeps a weight's int8 rows by the weight's data address (tsg_metal_w8a8.h):
    // a device copy (or zero-copy wrap) about to be freed drops the rows kept for weights inside it.
#if defined(TSG_GGML_USE_METAL)
    void metal_wide_int8_forget_range(const void* base, std::size_t bytes);
#else
    inline void metal_wide_int8_forget_range(const void*, std::size_t) {}
#endif
    inline void note_device_copy_freeing(ggml_backend_buffer_t buffer)
    {
        if (buffer != nullptr)
            metal_wide_int8_forget_range(ggml_backend_buffer_get_base(buffer), ggml_backend_buffer_get_size(buffer));
    }

    // Free a host-cache entry's buffer, or drop its share of a shared one (the
    // last share frees it). Caller holds host_buffer_cache_mutex.
    inline void release_cached_buffer_locked(CachedHostBuffer& entry)
    {
        if (entry.buffer == nullptr)
            return;
        auto shared = g_shared_buffer_refs.find(entry.buffer);
        if (shared != g_shared_buffer_refs.end())
        {
            if (--shared->second <= 0)
            {
                g_shared_buffer_refs.erase(shared);
                note_device_copy_freeing(entry.buffer);
                ggml_backend_buffer_free(entry.buffer);
            }
        }
        else
        {
            note_device_copy_freeing(entry.buffer);
            ggml_backend_buffer_free(entry.buffer);
        }
        entry.buffer = nullptr;
    }

    constexpr int BACKEND_TYPE_METAL = 1;
    constexpr int BACKEND_TYPE_CPU = 2;
    constexpr int BACKEND_TYPE_CUDA = 3;
    constexpr int BACKEND_TYPE_VULKAN = 4;

    // --- Async dispatch state ---
    //
    // When async compute is enabled (TSGgml_SetAsyncCompute(1)) per-op kernels can
    // skip the trailing ggml_backend_synchronize and ggml_backend_tensor_get *iff*
    // they used a host-mapped (zero-copy) result binding on the Metal backend.
    //
    // Skipping the sync lets the next op submit its command buffer while the previous
    // one is still running on the GPU. Metal serialises command buffers in queue
    // order, so subsequent ops still observe correct data, and host code that needs
    // to read the result must call ts_metal_host_read_barrier() (exposed to C# via
    // TSGgml_HostReadBarrier and invoked automatically from
    // TensorComputePrimitives.GetFloatPointer).
    //
    // This is the same pattern llama.cpp uses on Metal: ggml_metal_graph_compute
    // returns immediately after committing its command buffer and only blocks on
    // an explicit ggml_backend_synchronize call (see ggml-metal-context.m).

    extern std::atomic<bool> g_async_compute_enabled;
    // Process-wide, like the queue it stands for; see ggml_ops_host_read_gate.h.
    extern HostReadGate g_pending_gpu_work;

    // The matrix types whose products ggml-cuda may run with 4-bit activations: on GPUs with block-scaled FP4 tensor cores
    // (CC 12.x) its MMQ quantizes the activation rows of an NVFP4 or MXFP4 product to that format (W4A4) unless the op asks
    // for GGML_PREC_Q8 on src[1] (mmq.cu, ggml_cuda_mmq_get_prec_src1, at bb877c0c), while its matvec (MMVQ, up to 8 rows)
    // quantizes them to 8 bits. An 8-bit activation request (a graph's, the MoE prefill's) names the FP4 types it covers
    // as a mask of these bits; fp4_activation_bit gives a matrix type's (0 for every other type).
    constexpr int TSG_Q8_ACTIVATIONS_NVFP4 = 1;
    constexpr int TSG_Q8_ACTIVATIONS_MXFP4 = 2;
    constexpr int TSG_Q8_ACTIVATIONS_FP4 = TSG_Q8_ACTIVATIONS_NVFP4 | TSG_Q8_ACTIVATIONS_MXFP4;

    inline int fp4_activation_bit(ggml_type type)
    {
        return type == GGML_TYPE_NVFP4 ? TSG_Q8_ACTIVATIONS_NVFP4 : type == GGML_TYPE_MXFP4 ? TSG_Q8_ACTIVATIONS_MXFP4 : 0;
    }

    // True iff we're allowed to defer the sync after this op:
    //   - async mode is on,
    //   - the result was bound zero-copy (host memory directly mapped to a Metal
    //     buffer, so the GPU writes are visible to the host once the command
    //     buffer retires),
    //   - the active backend is Metal (other backends are not exercised under
    //     this lazy-sync model yet).
    inline bool can_defer_sync(bool result_used_zero_copy)
    {
        if (!result_used_zero_copy) return false;
        if (!g_async_compute_enabled.load(std::memory_order_acquire)) return false;
        return g_backend_type == BACKEND_TYPE_METAL;
    }

    inline void mark_pending_gpu_work()
    {
        g_pending_gpu_work.mark_pending();
    }

    // TS_GGML_PRODUCT_RANGE (a diagnostic, off unless set): every graph runs one node at a time (the node profiler's path,
    // graph_node_profile_enabled) and, before each MUL_MAT / MUL_MAT_ID, the magnitude of its F32 operands is read back:
    // the largest |x| of the rows (src1) and of an F32 activation src0, the elements past F16's 65504 and the largest
    // |sum| of a 32-element block (what a q8_1 quantization of the rows stores in F16), by the step's width as ggml-vulkan
    // picks its kernel (one row, 2..8 rows: matrix-vector; more: matrix-matrix, F16 operands). Sites are keyed by the
    // product, its weight's type and shape and what made its rows (through layout ops; "norm" for a normalization's output,
    // with or without its weight and bias). "1" prints the table to stderr; any other value is a file it rewrites.
    bool product_range_enabled();
    ggml_status product_range_compute(ggml_backend_t backend, ggml_cgraph* graph);

    // Bumped once per GGML_LOG_LEVEL_ERROR line ggml emits (see
    // filtered_ggml_log), and latched when one of those lines shows up while we
    // are draining an op's GPU work.
    extern std::atomic<std::uint64_t> g_ggml_error_count;
    extern std::atomic<bool> g_backend_compute_failed;

    // A command buffer that dies on the GPU — Metal's
    // kIOGPUCommandBufferCallbackErrorOutOfMemory, say — is reported to the ggml
    // log and NOWHERE else, because the call that discovers it,
    // ggml_backend_synchronize, returns void. Worse, ggml_backend_graph_compute is
    // compute_async + synchronize and returns the status captured BEFORE that
    // synchronize (ggml-backend.cpp:455-459), while ggml_metal_graph_compute
    // commits its command buffers and returns GGML_STATUS_SUCCESS without waiting
    // for them. So the graph whose command buffer died still reports SUCCESS, its
    // op hands back undefined results, ggml-metal latches its own has_error, and
    // the first thing to actually fail is the NEXT graph — which is why the
    // exception used to name an innocent bystander (the embedding get_rows that
    // opens the following forward).
    //
    // These two drop-ins keep ggml's signatures and return values and add the one
    // thing missing: any error ggml logs while a compute or a drain is in flight
    // belongs to that command buffer, so latch it. The flag is sticky because the
    // backend is — ggml-metal clears has_error only by being recreated. That is what
    // TSGgml_RecreateBackend exists for, and it is the only thing that clears this.
    inline ggml_status compute_graph(ggml_backend_t backend, ggml_cgraph* graph)
    {
        if (product_range_enabled()) return product_range_compute(backend, graph);
        // ggml-cpu: a compute outside the graph runtime runs on the thread pool for its products' width.
        if (g_backend_type == BACKEND_TYPE_CPU) cpu_pools_select_for(backend, graph);
        const std::uint64_t before = g_ggml_error_count.load(std::memory_order_acquire);
        const ggml_status status = ggml_backend_graph_compute(backend, graph);
        if (g_ggml_error_count.load(std::memory_order_acquire) != before)
            g_backend_compute_failed.store(true, std::memory_order_release);
        return status;
    }

    // w · x for a per-op product of a weight whose host bytes are `key` (TSGgml_AddmmQuantF32 and the fused per-op ops
    // over quantized weights), as the graph builder's weight_product computes it in a graph: x rotated first when the
    // weight carries a Bonsai2 PRISM transform; on ggml-cpu, TensorSharp's product for a weight ggml-cpu has no fast
    // kernel for (cpu_weight_product: BF16 weights on ARM64 over unrounded F32 activations, NVFP4 from two rows with
    // ggml's bits); else ggml's MUL_MAT. So a per-op path and a graph run one product per weight on every backend (the
    // per-op DFlash drafter's head and the graph drafter's, GraphBlockDraftTests).
    inline ggml_tensor* weight_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, const void* key)
    {
        if (g_backend_type == BACKEND_TYPE_CPU && !(bonsai_any_transform() && bonsai_weight_has_transform(key)))
            if (ggml_tensor* r = cpu_weight_product(ctx, w, x)) return r;
        return bonsai_mul_mat(ctx, w, x, key);
    }

    // ggml-vulkan's products of several rows (a MUL_MAT of more than 8 rows, a MUL_MAT_ID of more than 8 tokens) read F32
    // operands as F16 on a device with F16 arithmetic, where a value past 65504 is infinite (its F32 shaders are built only
    // for devices without F16, and supports_op refuses an F32 operand request). A product of rows that are not normalized (a
    // gated MLP's intermediate, a residual stream) takes each row divided by s = max(1, |row| / 4096) there and multiplies the
    // product's row by s: the same values in exact arithmetic, the same bits for a row within that norm (s is exactly 1), and
    // for one beyond it no value past 4096 nor 32-value block sum (a q8_1 quantization's F16 sum) past 23170 (the graph IR's
    // GraphCapabilities.HalfOperandProducts with StandardDecoderModel.HalfSafeRows). Elsewhere, and for one row, the product as
    // it is. TS_GGML_VULKAN_HALF_SAFE_ROWS=0 (an A/B switch, also read by GgmlGraphExecutor) leaves the rows as they are.
    inline bool half_operand_rows(std::int64_t rows)
    {
        static const bool off = [] { const char* e = std::getenv("TS_GGML_VULKAN_HALF_SAFE_ROWS"); return e != nullptr && std::strcmp(e, "0") == 0; }();
        return g_backend_type == BACKEND_TYPE_VULKAN && rows > 1 && !off;
    }

    // Rows x divided by their scale s = max(1, |row| / 4096), and s [1, ne1, ne2, ne3].
    inline std::pair<ggml_tensor*, ggml_tensor*> half_safe_rows(ggml_context* ctx, ggml_tensor* x)
    {
        if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
        constexpr float norm = 4096.0f;
        ggml_tensor* norm_over = ggml_sqrt(ctx, ggml_scale(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, x)), 1.0f / (norm * norm)));
        ggml_tensor* scale = ggml_clamp(ctx, norm_over, 1.0f, std::numeric_limits<float>::max());
        return { ggml_div(ctx, x, scale), scale };
    }

    // w · x over rows x that are not normalized (half_operand_rows).
    inline ggml_tensor* unnormalized_mul_mat(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x)
    {
        if (!half_operand_rows(x->ne[1] * x->ne[2] * x->ne[3])) return tsg_mul_mat(ctx, w, x);
        auto [rows, scale] = half_safe_rows(ctx, x);
        return ggml_mul(ctx, tsg_mul_mat(ctx, w, rows), scale);
    }

    // Whether a gated activation can pass F16's 65504: not a SwiGLU clamped below 255 (|silu(min(g, L)) * clamp(u, -L, L)| <=
    // L^2 < 65504: DeepSeek V4.1, GLM-5.3 Flash), nor GPT-OSS's SwiGLU-OAI (clamped likewise); the graph IR's SwigluMayPassHalf.
    inline bool activation_may_pass_half(bool oai, float swiglu_limit)
    {
        return !oai && !(swiglu_limit > 0.0f && static_cast<double>(swiglu_limit) * swiglu_limit < 65504.0);
    }

    // The experts w (MUL_MAT_ID by ids [K, tokens]) over activations x [ff, K, tokens] that are not normalized: each route's
    // row through half_safe_rows, the route's output [n, K, tokens] times its scale (half_operand_rows).
    inline ggml_tensor* unnormalized_mul_mat_id(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, ggml_tensor* ids)
    {
        if (!half_operand_rows(ids->ne[1])) return tsg_mul_mat_id(ctx, w, x, ids);
        auto [rows, scale] = half_safe_rows(ctx, x);
        return ggml_mul(ctx, tsg_mul_mat_id(ctx, w, rows, ids), scale);
    }

    // Same, for the paths that submit asynchronously and drain separately.
    inline void sync_backend(ggml_backend_t backend)
    {
        const std::uint64_t before = g_ggml_error_count.load(std::memory_order_acquire);
        ggml_backend_synchronize(backend);
        if (g_ggml_error_count.load(std::memory_order_acquire) != before)
            g_backend_compute_failed.store(true, std::memory_order_release);
    }

    // Standard end-of-op finalisation. Either records that the GPU still has work in
    // flight (lazy-sync path) or syncs and copies the result back to the caller's
    // buffer (eager path, used when the result is not host-mapped or when async
    // mode is disabled).
    inline void finalize_compute(
        bool result_used_zero_copy,
        ggml_tensor* result_storage,
        void* result_data,
        std::size_t result_bytes)
    {
        if (can_defer_sync(result_used_zero_copy))
        {
            mark_pending_gpu_work();
            return;
        }
        sync_backend(g_backend);
        if (!result_used_zero_copy &&
            result_storage != nullptr &&
            result_data != nullptr &&
            result_bytes > 0)
        {
            ggml_backend_tensor_get(result_storage, result_data, 0, result_bytes);
        }
    }

    // Same as finalize_compute() but for ops that already drained their own data
    // back to the host inside the impl (e.g. a partial argmax download). They just
    // need to remember to either sync or mark-pending depending on async mode.
    inline void finalize_compute_no_download()
    {
        if (g_async_compute_enabled.load(std::memory_order_acquire) && g_backend_type == BACKEND_TYPE_METAL)
        {
            mark_pending_gpu_work();
            return;
        }
        sync_backend(g_backend);
    }

    // Variant for ops whose result lives in a ggml-owned backend buffer (no
    // zero-copy host binding) and therefore *must* be copied back to the caller's
    // host buffer. In async mode we queue an async blit-download on the Metal
    // command queue, which returns immediately; the next op (or an explicit host
    // read barrier) will observe the data once the queued blit retires. In eager
    // mode we sync and copy back synchronously.
    inline void finalize_compute_with_download(
        ggml_tensor* result_storage,
        void* result_data,
        std::size_t result_bytes)
    {
        if (g_async_compute_enabled.load(std::memory_order_acquire) && g_backend_type == BACKEND_TYPE_METAL)
        {
            if (result_storage != nullptr && result_data != nullptr && result_bytes > 0)
            {
                ggml_backend_tensor_get_async(g_backend, result_storage, result_data, 0, result_bytes);
            }
            mark_pending_gpu_work();
            return;
        }
        sync_backend(g_backend);
        if (result_storage != nullptr && result_data != nullptr && result_bytes > 0)
        {
            ggml_backend_tensor_get(result_storage, result_data, 0, result_bytes);
        }
    }

    // Drains pending GPU work if any. Called from C# right before host code wants
    // to read tensor data (via Storage.EnsureHostReadable). On return, all work
    // marked before the call has completed, even when another thread was already
    // draining it (on Metal, while one thread at a time submits to the backend:
    // see ggml_ops_host_read_gate.h). Returns true when this call ran the sync.
    //
    // The check stays inline (two atomic loads); the drain is out of line in
    // ggml_ops_core.cpp so ~200 call sites do not each carry the lock.
    bool host_read_barrier_drain();

    // ggml_ops_unwritten_pages.cpp: the bytes lie in one of the managed allocator's anonymous mappings and no page of them has
    // ever been touched, so they are zero. False where that is not known (and off Linux).
    bool never_written(const void* data, std::size_t bytes);


    inline bool host_read_barrier()
    {
        if (g_pending_gpu_work.idle())
            return false;
        return host_read_barrier_drain();
    }

    // Test builds count every cached buffer released (freed, or handed to an
    // allocator that may free it) while marked work is still pending: such work
    // can be a queued download still reading it, so each release follows a
    // host_read_barrier. Read by TSGgml_TestUndrainedCacheReleases.
#if defined(TSG_GGML_TEST_DIAGNOSTICS)
    extern std::atomic<int> g_test_undrained_cache_releases;
    inline void test_note_cache_release()
    {
        if (!g_pending_gpu_work.idle())
            g_test_undrained_cache_releases.fetch_add(1, std::memory_order_relaxed);
    }
#else
    inline void test_note_cache_release() {}
#endif

    // --- RAII handles ---

    struct ContextHandle
    {
        ggml_context* value = nullptr;

        explicit ContextHandle(ggml_context* ctx) : value(ctx) {}
        ~ContextHandle() { if (value) ggml_free(value); }

        ContextHandle(const ContextHandle&) = delete;
        ContextHandle& operator=(const ContextHandle&) = delete;
    };

    struct PooledContextHandle
    {
        ggml_context* value = nullptr;
        ggml_pool::PoolEntry pool_entry;

        PooledContextHandle() = default;

        bool init(std::size_t required_size)
        {
            pool_entry = ggml_pool::acquire(required_size);
            if (pool_entry.ptr == nullptr)
                return false;
            ggml_init_params params = {};
            params.mem_size = pool_entry.size;
            params.mem_buffer = pool_entry.ptr;
            params.no_alloc = true;
            value = ggml_init(params);
            if (value == nullptr)
            {
                ggml_pool::release(pool_entry);
                pool_entry = {};
                return false;
            }
            return true;
        }

        ~PooledContextHandle()
        {
            if (value != nullptr)
            {
                ggml_free(value);
                value = nullptr;
            }
            if (pool_entry.ptr != nullptr)
            {
                ggml_pool::release(pool_entry);
                pool_entry = {};
            }
        }

        PooledContextHandle(const PooledContextHandle&) = delete;
        PooledContextHandle& operator=(const PooledContextHandle&) = delete;

        // Movable so a caller can hand ownership to something that outlives the
        // call — the tensor-parallel driver runs a graph after the function that
        // built it has returned, and the graph's context has to survive that.
        PooledContextHandle(PooledContextHandle&& other) noexcept
            : value(other.value), pool_entry(other.pool_entry)
        {
            other.value = nullptr;
            other.pool_entry = {};
        }

        PooledContextHandle& operator=(PooledContextHandle&& other) noexcept
        {
            if (this != &other)
            {
                if (value != nullptr) ggml_free(value);
                if (pool_entry.ptr != nullptr) ggml_pool::release(pool_entry);
                value = other.value;
                pool_entry = other.pool_entry;
                other.value = nullptr;
                other.pool_entry = {};
            }
            return *this;
        }
    };

    struct BufferHandle
    {
        ggml_backend_buffer_t value = nullptr;

        explicit BufferHandle(ggml_backend_buffer_t buffer) : value(buffer) {}

        ~BufferHandle()
        {
            if (value != nullptr)
                ggml_backend_buffer_free(value);
        }

        BufferHandle(const BufferHandle&) = delete;
        BufferHandle& operator=(const BufferHandle&) = delete;

        BufferHandle(BufferHandle&& other) noexcept : value(other.value)
        {
            other.value = nullptr;
        }

        BufferHandle& operator=(BufferHandle&& other) noexcept
        {
            if (this != &other)
            {
                if (value != nullptr)
                    ggml_backend_buffer_free(value);
                value = other.value;
                other.value = nullptr;
            }
            return *this;
        }
    };

    // --- Template helpers (must be in header) ---

    template <std::size_t N>
    bool is_non_overlapping_fast_to_slow(const std::array<int, N>& sizes, const std::array<int, N>& strides)
    {
        std::int64_t required_stride = 1;
        for (std::size_t i = 0; i < N; ++i)
        {
            if (sizes[i] <= 0 || strides[i] < 0)
                return false;
            if (sizes[i] == 1)
                continue;
            if (strides[i] < required_stride)
                return false;
            required_stride = static_cast<std::int64_t>(strides[i]) * sizes[i];
        }
        return true;
    }

    // --- Error helpers ---

    void set_last_error(const std::string& message);
    void clear_last_error();

    // A whole-model loader declining a load (not enough VRAM, a --tp layout the
    // devices cannot hold, a missing shard): print the line to stderr exactly as
    // before AND keep it as the thread's last error, so the managed side can put
    // the reason in the exception it throws instead of "see stderr". The hosts
    // turn that exception into one error line and a documented exit code; a
    // pointer at scrollback is useless once the process has exited.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 1, 2)))
#endif
    void report_load_refusal(const char* format, ...);

    // --- VRAM allocation diagnostics (TS_GGML_LOG_VRAM=1) ---
    //
    // Logs each device-buffer allocation with a tag plus the device's current
    // free/total memory so operators (and CI) can attribute VRAM growth to the
    // subsystem that caused it: weight preload, per-tensor device copies (KV
    // cache / activations), the reuse gallocr, persistent decode/verify graph
    // buffers, and graph-compute pool growth (visible as the free-memory delta
    // between the *-begin / *-end markers). Zero overhead when the env var is
    // unset (single static bool check).
    bool vram_log_enabled();
    void vram_log(const char* tag, std::int64_t bytes);

    // TS_GGML_LOG_VRAM=2 additionally breaks a persistent graph buffer down by
    // tensor. A whole-model graph allocated with ggml_backend_alloc_ctx_tensors
    // gives every intermediate its own slot, so a single "500 MB" line hides
    // which tensor shape actually owns the buffer; this aggregates the still
    // unbound (= about to be allocated) tensors by name, largest first, so the
    // per-layer offender is named rather than guessed at. Call it on the graph's
    // context immediately BEFORE the allocation.
    bool vram_log_verbose();
    void vram_log_ctx_breakdown(const char* tag, ggml_context* ctx, int top_n);

    // --- Backend management ---

    ggml_backend_t create_backend_instance(int backend_type);
    // Create a backend bound to a specific GPU ordinal (tensor parallelism).
    // device_index < 0 takes the first available device.
    ggml_backend_t create_backend_instance_on_device(int backend_type, int device_index);
    // Number of GPUs the backend type can address (1 for CPU/Metal).
    int gpu_device_count(int backend_type);
    void initialize_backend();
    bool ensure_backend(int backend_type);
    bool ensure_backend();
    bool can_initialize_backend(int backend_type);
    bool backend_supports_op(ggml_tensor* op);

    // ggml_ssm_conv for any channel count. ggml-cuda runs the op only for a
    // multiple of 128 channels (its supports_op says so and its kernel asserts),
    // which real checkpoints satisfy and small synthetic models do not. The
    // convolution is depthwise, so zero channels change nothing: pad both inputs
    // to the next multiple, convolve, and keep the real channels. A shape the
    // backend accepts gets the plain op, so real models build the same graph.
    inline ggml_tensor* ssm_conv_any(ggml_context* ctx, ggml_tensor* sx, ggml_tensor* c)
    {
        ggml_tensor* conv = ggml_ssm_conv(ctx, sx, c);
        const int64_t channels = sx->ne[1];
        const int64_t padded = (channels + 127) / 128 * 128;
        if (padded == channels || backend_supports_op(conv))
            return conv;
        ggml_tensor* sxp = ggml_pad(ctx, ggml_is_contiguous(sx) ? sx : ggml_cont(ctx, sx), 0, static_cast<int>(padded - channels), 0, 0);
        ggml_tensor* cp = ggml_pad(ctx, ggml_is_contiguous(c) ? c : ggml_cont(ctx, c), 0, static_cast<int>(padded - channels), 0, 0);
        ggml_tensor* wide = ggml_ssm_conv(ctx, sxp, cp); // [padded, n_t, n_s]
        return ggml_cont(ctx, ggml_view_3d(ctx, wide, channels, wide->ne[1], wide->ne[2], wide->nb[1], wide->nb[2], 0));
    }

    // ggml_flash_attn_ext for the active backend, or the explicit attention
    // when the backend has no kernel for this exact shape (warned once per
    // site). Use this instead of a bare ggml_flash_attn_ext in any graph that
    // is computed directly on g_backend: see ggml_ops_flash_attn_guard.h.
    inline ggml_tensor* flash_attn_ext_guarded(
        ggml_context* ctx, const char* site,
        ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
        float scale, float max_bias, float logit_softcap,
        ggml_tensor* sinks = nullptr, ggml_prec prec = GGML_PREC_UNDEFINED)
    {
        return tsg_flash_attn_ext_guarded(ctx, g_backend, site, q, k, v, mask,
            scale, max_bias, logit_softcap, sinks, prec);
    }

    // --- Tensor parallelism (ggml_ops_tensor_parallel.cpp) ---

    // Resolve the backend's collective-communication entry points for the
    // initialized rank set. False when the backend provides none.
    bool tp_comm_ensure();
    // Behavioural pre-flight of the NCCL device collective on the given CUDA
    // devices (ggml_ops_tp_probe.cu, CUDA builds only): runs one small
    // AllReduce end to end on private streams with a bounded wait and checks
    // the sums that come back. Some hosts (virtualized cloud instances)
    // advertise P2P that never delivers, and NCCL's first collective then
    // spins forever. Returns 1 when the collective works, 0 when it hangs or
    // corrupts (the caller reroutes to the pinned-host "internal" AllReduce),
    // -1 when the probe does not apply (Windows, NCCL absent, disabled).
    int tp_probe_cuda_collective(const int* device_indices, int count);
    // TensorSharp-owned NCCL F32 transport, without upstream's BF16 narrowing.
    // 1 = submitted, 0 = unavailable (safe to fall back), -1 = execution failed.
    // The TP communicator mutex serializes these calls and teardown.
    int tp_cuda_allreduce_f32(ggml_backend_t* backends, ggml_tensor** tensors, int count);
    void tp_cuda_allreduce_f32_free();
    // TensorSharp's exact F32 all-reduce over peer memory (no NCCL): 1 summed, 0 not usable here (nothing queued), -1 failed.
    int tp_p2p_allreduce_f32(ggml_backend_t* backends, ggml_tensor** tensors, int count);
    // One exchange of the ranks' partials the devices drive through pinned host memory (events order them; the host only
    // queues): 1 queued, 0 not applicable (not ggml-cuda, a layout it does not take, no pinned memory), -1 failed.
    struct TpExchangeLayout;
    int tp_pinned_exchange(ggml_backend_t* backends, ggml_tensor** nodes, int count, const TpExchangeLayout* layouts);
    // The group's devices finished everything queued (every rank synchronized): its small exchanges' block sets are free
    // again, so the next exchanges queue no waits for their earlier readers.
    void tp_pinned_exchange_quiesced(ggml_backend_t* backends, int count);
    void tp_pinned_exchange_free();
    // A 2-D device-to-host copy queued on a ggml-cuda backend's stream (cudaMemcpy2DAsync): 1 queued, 0 not a CUDA backend,
    // -1 failed (the last error says why).
    int tp_cuda_get_2d_async(ggml_backend_t backend, void* dst, std::size_t dpitch, const void* src, std::size_t spitch,
                             std::size_t width, std::size_t height);
    void tp_p2p_allreduce_free();

    // The CUDA runtime ordinal of the GPU behind ggml-cuda device `device` (GGML_CUDA_DEVICES can expose more ggml devices
    // than GPUs; tsg_cuda_device.cuh), for C++ code that cannot include ggml-cuda's headers.
    int cuda_device_ordinal(int device);

    // Behavioural check that peer copies between the given devices actually
    // deliver data (some hosts advertise P2P that never completes). 1 = ok,
    // 0 = advertised but broken, -1 = not applicable. Must be called before the
    // process creates its first NCCL communicator for its verdict to be
    // actionable — NCCL caches NCCL_P2P_DISABLE at that point.
    int tp_probe_cuda_peer_access(const int* device_indices, int count);
#if defined(TSG_CUDA_VMM_PEER_GUARD)
    // Whether ggml-cuda's VMM pool, sharing a chunk on any of these devices with
    // every peer-capable GPU, would exceed CUDA's per-GPU peer limit. Tested on a
    // scratch chunk that is freed again (ggml_ops_cuda_vmm_peer_guard.cpp).
    bool cuda_vmm_pool_grant_exceeds_peer_limit(const int* device_indices, int count);
    // Bit d set: the cuMemSetAccess wrapper itself downgraded a refused pool
    // grant on device d (the probe above does not set these).
    std::uint64_t cuda_vmm_peer_guard_handled_mask();
#endif
    // On hosts where that limit keeps ggml's pool memory private to each GPU,
    // NCCL's in-process P2P direct mode must not touch it: sets
    // NCCL_P2P_DIRECT_DISABLE=1 unless NCCL runs without P2P or the operator
    // chose. Call before the process creates its first NCCL communicator.
    void tp_cuda_respect_vmm_peer_limit(const int* device_indices, int count);
#if defined(TSG_GGML_USE_CUDA)
    // Choose the collective before a CUDA backend creates its communicator:
    // NCCL without P2P where peer copies are advertised but broken, the VMM
    // peer limit respected, and the internal / host reduction where NCCL does
    // not work at all. An explicit GGML_CUDA_ALLREDUCE skips the choice.
    void tp_cuda_prepare_collective(const int* device_indices, int count);
#endif
    // Release the collective context and every rank's AllReduce scratch buffer.
    void tp_comm_free();
    // In-place device AllReduce (sum) over one contiguous F32 tensor per rank.
    bool tp_device_allreduce(ggml_tensor** tensors);

    // True when the backend's collective really reduces (verified once with a
    // one-element AllReduce), false when every call would fall through to the
    // host reduction.
    bool tp_device_allreduce_usable();
    // In-place host AllReduce (sum) over one contiguous F32 buffer per rank.
    void tp_host_allreduce(float** buffers, int n, std::int64_t count);
    void tp_host_allreduce_mt(float** buffers, int n, std::int64_t count);

    // --- Fused tensor-parallel graph execution --------------------------------
    //
    // A fused single-GPU kernel builds one ggml graph for the whole model (or a
    // whole layer). Tensor parallelism needs the same graph per rank, cut at the
    // points where a row-parallel projection produces a *partial* sum that the
    // ranks must add together before anything non-linear touches it.
    //
    // TpRankPlan is that cut: one rank's already-built graph plus the node
    // indices where it must pause. The driver (tp_execute_plans) then runs the
    // schedule llama.cpp's meta backend uses — submit segment k on every rank
    // asynchronously, AllReduce the segment's partials on-device, move to k+1 —
    // so the activations never leave VRAM and the host issues 2*L graph launches
    // per token instead of ~L*30 op round trips.
    //
    // HostMoeSegment (MoE CPU offload, --n-cpu-moe) is the second kind of pause
    // the same graph can need, so it is declared here rather than down in the
    // MoE section: a TpRankPlan carries the offloaded layers' seams and the two
    // schedules merge into one seg_end list. Its own contract is documented
    // under "Whole-model decode graph segmentation for MoE CPU offload" below.
    struct HostMoeSegment
    {
        int layer = 0;

        // --- graph tensors ---
        // Read back from the accelerator after the segment ends.
        ggml_tensor* moe_in = nullptr;     // F32 [hidden, seq]
        ggml_tensor* sel_ids = nullptr;    // I32 [n_used, seq]
        ggml_tensor* weights = nullptr;    // F32 [n_used, seq] (or [1, n_used, seq])
        // Written by the host before the next segment runs. Must be flagged BOTH
        // input and output: ggml-alloc pre-allocates inputs but still frees them
        // after their last consumer, and this one is written from outside the
        // graph, so it has to stay pinned for the whole pass.
        ggml_tensor* moe_out = nullptr;    // F32 [hidden, seq]
        // Optional on-GPU reference chain (TS_HOST_MOE_VERIFY=1).
        ggml_tensor* verify_gpu = nullptr;
        // The tensor the step's graph reads as the layer's output: a view of moe_out of its own (the graph builder's pauses
        // share their moe_out rows), or moe_out's sum with the tier part. The graph builder drops a pause whose result no
        // output, effect or later pause reads (drop_unread_host_moe). Null: the pause is always kept.
        ggml_tensor* result = nullptr;

        // --- host expert weights (never uploaded) ---
        void* gate_data = nullptr;  int gate_type = 0;  std::int64_t gate_ne0 = 0, gate_ne1 = 0, gate_bytes = 0;
        void* up_data = nullptr;    int up_type = 0;    std::int64_t up_ne0 = 0,   up_ne1 = 0,   up_bytes = 0;
        void* down_data = nullptr;  int down_type = 0;  std::int64_t down_ne0 = 0, down_ne1 = 0, down_bytes = 0;
        const float* gate_bias = nullptr;
        const float* up_bias = nullptr;
        const float* down_bias = nullptr;
        // The SwiGLU projections' outer scales in original expert order, one vector per stack.
        std::array<const float*, 3> expert_scales{};

        bool has_expert_scales() const { return expert_scales[0] || expert_scales[1] || expert_scales[2]; }

        int activation = 0;          // tsg MoE activation enum (see moe_ffn_host_experts)
        // activation 3 only (relu(up)^2, the up projection in the gate slot): each route's scale of its up product,
        // applied before the square (F32 [n_used, seq], read back with the weights; Nemotron-H's NVFP4 experts). Null: none.
        ggml_tensor* up_scales = nullptr;
        float oai_alpha = 1.702f;
        float oai_limit = 7.0f;
        // activation 0 only: > 0 clamps before silu(gate) * up as DeepSeek V4.1 does
        // (gate to (-inf, limit], up to [-limit, limit]); the host decode kernel and the
        // general host evaluation (moe_ffn_host_experts) honour it, the accelerator tiers
        // do not (the graph builder keeps a clamped layer off them).
        float swiglu_limit = 0.0f;

        int num_experts = 0;
        int n_used = 0;
        int seq_len = 1;             // 1 for autoregressive decode, C for DiffusionGemma blocks
        bool independent_decode_rows = false; // preserve scalar expert arithmetic in a decode batch
        // The FP4 types (TSG_Q8_ACTIVATIONS_* bits) whose expert products keep 8-bit activations: the graph's request.
        int q8_fp4_activations = 0;
        int hidden = 0;
        int n_ff = 0;

        // --- tensor parallelism ---
        // Under TP the offloaded layer is computed ONCE, on the host, from the
        // unsharded expert weights: the host backend is a single mutex-guarded
        // thread pool, so splitting the matmul across ranks would serialize
        // anyway while costing an extra download per rank. What differs is
        // where the one result goes, and that depends on whether the graph
        // still reduces it downstream:
        //
        //   tp_reduced = 1  the layer's MoE output feeds a later AllReduce
        //                   (Qwen3.5: moe_out + Megatron shared expert). Rank 0
        //                   gets the full value, every other rank gets zeros, so
        //                   the collective sums to exactly the single-GPU value.
        //   tp_reduced = 0  nothing reduces it (Gemma 4 skips the MoE partial
        //                   when the layer is offloaded). Every rank gets the
        //                   full value.
        //
        // Ignored outside tp_execute_plans.
        int tp_reduced = 0;

        // --- priority-ranked accelerator tier (ggml_ops_moe_hot_tier.cpp) ---
        // Non-null: routes whose expert the tier holds run on the accelerator
        // inside the graph (host_moe_build_hot_part); the host computes only the
        // rest. The seam writes hot_slot (I32 [n_used, seq], tier slots) and
        // hot_weight (F32 [1, n_used, seq], the route weight or 0) before the
        // segment that consumes them.
        struct MoeHotTier* hot_tier = nullptr;
        // A prompt span of a tier with a pinned window whose experts the routed-expert kernels take (tsg_routed_ffn.h): the seam
        // computes the tier's routes too, beside the ones it streams, into moe_out, and the graph has no tier part (hot_slot and
        // the rest below stay null). A graph's tier part computes a product a route whether the tier holds it or not, and its
        // rows take device memory for the whole pass.
        bool tier_at_seam = false;
        ggml_tensor* hot_slot = nullptr;
        ggml_tensor* hot_weight = nullptr;
        ggml_tensor* hot_scales = nullptr; // F32 [1, slots, 3], outer scales in current slot order
        std::array<ggml_tensor*, 3> hot_scale_views{};
        // Verify-width overlap (host_moe_build_hot_part with overlap_routes > 0):
        // up to hot_b window misses a row are read in the background while the
        // accelerator computes the routes it already holds, and computed after a
        // second cut (an io_wait segment) through hot_slot_b / hot_weight_b
        // (I32 [hot_b, seq] / F32 [1, hot_b, seq]).
        int hot_b = 0;
        ggml_tensor* hot_slot_b = nullptr;
        ggml_tensor* hot_weight_b = nullptr;
        // The second cut itself: no host experts, the seam only waits for the
        // background reads (and is skipped, with no extra synchronize, when this
        // pass deferred none). moe_in = sel_ids = weights = the tensor it ends at.
        bool io_wait = false;
        // The F32 [hidden, seq] sum of the tier's routes when it is ONE group (no
        // io_wait cut): every node up to it in the next segment depends only on what
        // the seam has already uploaded, never on moe_out, so the seam launches that
        // slice on the accelerator before it computes the cold routes on the host and
        // the two run at the same time (host_moe_execute_segments).
        ggml_tensor* hot_out = nullptr;
        // TensorSharp Metal (tsm/tsm_moe.h): the tier's routes computed at the seam by the grouped expert kernels,
        // into this pinned F32 [hidden, seq] input, instead of MUL_MAT_ID in the next segment. Null otherwise.
        ggml_tensor* tsm_hot = nullptr;
        // A prompt span of a tiered layer on unified memory that the seam computes whole through Magnitude's prompt
        // conveyor (host_moe_prompt_conveyor: the held routes from the slots, the cold experts read a group at a time into
        // staging, all on the grouped GEMM, written into moe_out). The graph has no tier part then (hot_tier stays null),
        // and no prefetch stages the layer. Null otherwise.
        struct MoeHotTier* prompt_tier = nullptr;
        // The NEXT layer's router logits from this layer's FFN input (F32 [num_experts, seq], pinned), computed in
        // this segment so the seam can read the next tier's predicted misses ahead (moe_hot_tier_prefetch,
        // Strata's read-ahead). Null when the next layer has no window or TS_MOE_TIER_PREFETCH=0.
        ggml_tensor* pred_next = nullptr;

        // A device operation in place of host experts (no host work, no transfers): the cut follows the last of
        // device_inputs in graph order, and device_op encodes its work on the accelerator's queue right after that
        // segment is submitted, before the next one, which reads what it writes (the graph builder's prompt-width GDN,
        // hyper-connection and selected-attention operations on TensorSharp's Metal kernels). False with set_last_error on
        // a failure.
        std::function<bool(ggml_backend_t)> device_op;
        const char* device_name = "device op";   // what TS_GGML_NODE_PROFILE's prompt-pass report calls it
        std::vector<ggml_tensor*> device_inputs;
        // What it writes (tensors bound outside the allocator): no node before the cut may read them, which
        // host_moe_build_segment_ends checks - a node order that put a reader first would read stale values.
        std::vector<ggml_tensor*> device_outputs;
        // It writes nothing but device_outputs (no state): the graph builder drops it where nothing reads them, as it drops a
        // pause whose result nothing reads (drop_unread_host_moe). False: it always runs.
        bool device_pure = false;
    };

    // Page-locked host copies of the experts a discrete tier does not hold in a fixed slot (ggml_ops_moe_pinned_window.cpp):
    // expert e's part p at base[p] + place_of[e] * stride[p] (place_of -1: only the file holds it, beside a slot it may have).
    // Where the host has no room for all of them (`spills`), the places are a cache of the file: a step's missed expert that
    // no place holds is read into the place used longest ago.
    struct BatchFile;
    class FileBatch;
    struct MoeHostPlaces
    {
        ggml_backend_buffer_t buffer = nullptr;
        std::uint8_t* base[3] = {};
        std::size_t stride[3] = {};
        int num_experts = 0;
        bool profiled = false;               // the tier's fixed experts came from a routing profile
        std::vector<std::int32_t> place_of;
        std::vector<std::int32_t> order;     // the experts as the load packed them, most-routed first
        std::vector<std::int32_t> ranking;   // `order`, then the experts left in the file, most-routed first
        std::uint64_t id = 0;                // this layer's, in this load (an address comes back)
        // Demoted experts' copies from their slots into places, queued by moe_pinned_window_trade: {slot, place}. They run on the
        // device's second stream, `traded` recorded behind them; `trading`: they may still run, and whoever fills a slot, reads
        // a place on the seams' own stream, or writes a place from the host waits for `traded` first.
        std::vector<std::pair<int, int>> trades;
        ggml_backend_event_t traded = nullptr;
        bool trading = false;
        bool spills = false;                 // fewer places than experts without a fixed slot
        std::vector<std::int32_t> owner_of;  // the expert each place holds, or -1
        std::vector<std::uint64_t> used;     // `clock` when a step last routed to each place's expert
        std::uint64_t clock = 0;
        std::uint64_t ahead_from = 0;        // places used after this are read by a queued read-ahead (MoeHotTier::ahead_pending)
        std::shared_ptr<BatchFile> file[3];  // where the experts without a place are read from, and each stack's offset there
        std::uint64_t file_at[3] = {};
        std::vector<std::shared_ptr<FileBatch>> reading;   // the read-ahead filling each place, until somebody saw it end
        const std::uint8_t* at(int part, int expert) const
        {
            return base[part] + static_cast<std::size_t>(place_of[static_cast<std::size_t>(expert)]) * stride[part];
        }
        MoeHostPlaces() = default;
        MoeHostPlaces(const MoeHostPlaces&) = delete;
        MoeHostPlaces& operator=(const MoeHostPlaces&) = delete;
        ~MoeHostPlaces();
    };

    // One layer's accelerator expert slots: `fixed` slots hold the layer's
    // most-routed experts for the tier's lifetime; the rest form a window that
    // the seams fill on demand (least recently used first), reading the expert
    // straight into the slot. slot_of maps a routed id to its slot or -1.
    // Owned by the registry in ggml_ops_moe_hot_tier.cpp.
    struct MoeHotTier
    {
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        bool cpu_visible = false;         // slots writable from the host (unified memory)
        const void* source[3] = {};       // mapped gate / up / down stacks
        int type[3] = {};
        std::size_t stride[3] = {};       // bytes of one expert per part
        std::size_t offset[3] = {};       // part offsets inside `buffer`
        int num_experts = 0, count = 0, fixed = 0;
        std::vector<std::int32_t> slot_of;
        std::vector<std::int32_t> expert_of;
        std::vector<std::uint64_t> last_use, step_used;
        std::uint64_t clock = 0, step = 0;
        std::uint64_t hits = 0, misses = 0, overflow = 0;
        std::uint64_t deferred = 0;       // misses read in the background (verify overlap)
        // Read-ahead on unified memory (moe_hot_tier_prefetch): window slots being read for the predicted routes of this
        // layer's next step. That step's seam waits for the ones it routes to and drops the rest, whose slots stay taken until
        // what a reader had under way has landed. slot_of names their expert meanwhile.
        struct SlotRead { int slot; std::shared_ptr<FileBatch> batch; bool dropped; };
        std::vector<SlotRead> reading;
        bool ahead_asked = false;                 // this layer's next step has its read-ahead
        std::shared_ptr<BatchFile> file[3];       // the stacks' file and their offsets in it, once resolved
        std::uint64_t file_at[3] = {};
        // The slots a pinned window's read-ahead filled, until the next step counts its hits.
        std::vector<int> prefetched;
        // Adaptive fixed slots (TS_MOE_TIER_ADAPT, discrete VRAM): decayed route counts per
        // expert; every few seams the hottest host-served experts take the coldest slots.
        std::vector<float> heat;
        std::uint64_t adapt_calls = 0;
        // Discrete device with pinned host copies (ggml_ops_moe_pinned_window.cpp): the window's slots are filled by DMA from
        // `places`, and a slot's role (fixed or window) moves between slots as experts are promoted and demoted.
        std::shared_ptr<MoeHostPlaces> places;
        std::vector<int> fixed_slots, window_slots;
        std::vector<std::pair<int, int>> fills;   // (expert, slot) this step claimed, queued once its plan is written
        bool ahead_pending = false;               // predicted experts are being copied into slots (moe_pinned_window_prefetch)
        float heat_unit = 1.0f;                   // what one route adds to `heat` now
        // The prompt-width cold-route split for this tier's layer (moe_prompt_cold_mode's values), -1: the process default.
        // Set by a test on one model's tiers (TSGgml_MoeHotTierSetPromptMode), never by a process-wide switch.
        int prompt_mode = -1;
    };

    bool moe_tier_adapt_enabled();   // TS_MOE_TIER_ADAPT: a tier's slots follow the routes
    // The pinned window (ggml_ops_moe_pinned_window.cpp), for tiers with `places`.
    bool moe_pinned_window_enabled();
    std::shared_ptr<MoeHostPlaces> moe_host_places_take(const void* gate);
    void moe_host_places_drop(const void* gate);   // packed, never taken by a tier (null: all)
    void moe_pinned_window_open(MoeHotTier& tier);
    void moe_pinned_window_claim(MoeHotTier& tier, const std::int32_t* ids, std::size_t routes, bool prompt,
        const std::vector<std::int32_t>& skipped, std::uint64_t step);
    void moe_pinned_window_fill(MoeHotTier& tier);
    // Counts the step's routes and exchanges roles where a window expert has become hotter than a fixed one; the exchanges made.
    int moe_pinned_window_adapt(MoeHotTier& tier, const std::int32_t* ids, int rows, int used);
    // Queues the copies of the experts the exchanges demoted into their places; every adapt is followed by one, before anything
    // else touches the tier.
    void moe_pinned_window_trade(MoeHotTier& tier);
    // Whether the routes past the window can be streamed from the places, and doing it: their sum into hm.moe_out, on the device.
    bool moe_pinned_window_streams(const MoeHotTier& tier, const HostMoeSegment& hm);
    bool moe_pinned_window_stream(MoeHotTier& tier, const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        const std::uint8_t* pad, int cold_used, const HostMoeSegment* following);
    // Whether a span's held routes are computed at the seam as well (HostMoeSegment::tier_at_seam; read per graph build), and
    // doing it: every route of the span, `ids` and `weights` [n_used, seq] whole and what the split left of them (cold_*).
    bool moe_pinned_window_takes_span(const MoeHotTier& tier, const HostMoeSegment& hm);
    bool moe_pinned_window_span(MoeHotTier& tier, const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        const std::int32_t* cold_ids, const float* cold_weights, const std::uint8_t* cold_pad, int cold_used, const HostMoeSegment* following);
    // Reads what a span of `rows` rows over `tier` will likely take from the file, while the device computes up to its seam; the
    // stream above does the same for `following`, the pass's next seam, once its own reads are under way.
    void moe_pinned_window_span_ahead(const MoeHotTier& tier, int rows, int used);
    // Copies the experts the next seam's rows will likely route (their predicted router logits) and `tier` does not hold into its
    // least recently used window slots, while the device computes up to that seam (moe_hot_tier_prefetch, for a pinned window).
    void moe_pinned_window_prefetch(MoeHotTier& tier, const float* logits, int T);
    void moe_pinned_window_release_staging();
    void moe_pinned_window_quiesce(ggml_backend_t backend);   // no copy is in flight on that backend's second stream
    // The open file behind a mapped address and the offset there; fd -1 where it is not known (read the mapping instead).
    std::pair<int, std::uint64_t> moe_mapped_source(const void* p);

    using MulMatIdFn = ggml_tensor* (*)(ggml_context*, ggml_tensor*, ggml_tensor*, ggml_tensor*);
    MoeHotTier* moe_hot_tier_find(const void* gate_source);
    // Prompt-batch expert prefetch (ggml_ops_moe.cpp): the next offloaded layer's stacks staged on a thread.
    bool moe_stage_prefetch_enabled();
    void moe_stage_prefetch_start(const HostMoeSegment& hm);
    void moe_stage_prefetch_join();
    void moe_stage_prefetch_retire();
    bool moe_stage_prefetch_take(const void* gate, const void* up, const void* down, ggml_backend_buffer_t& buf,
                                 std::size_t offset[3], std::size_t bytes[3]);
    long long moe_stage_prefetch_hits();
    void moe_stage_prefetch_release();
    // Decode / verify routes the route tail skip dropped in this process (ggml_ops_moe_hot_tier.cpp).
    long long moe_tail_skipped_routes();
    // Strata's read-ahead into a tier's window (ggml_ops_moe_hot_tier.cpp): the experts each row's top
    // moe_tier_prefetch_k() predicted logits name that `tier` does not hold are read into its least recently used
    // window slots in the background; the tier's next seam waits for those it routes to. Exact: a slot holds the expert's bytes.
    int moe_tier_prefetch_k();
    // Every row's top moe_tier_prefetch_k() experts `tier` holds in no slot, as (best logit over the rows, expert), likeliest first.
    void moe_tier_guesses(const MoeHotTier& tier, const float* logits, int T, std::vector<std::pair<float, int>>& guesses);
    void moe_tier_prefetch_count(int reads);
    void moe_hot_tier_prefetch(MoeHotTier& tier, const float* logits, int T);

    // A buffer type over `inner` that keeps the one buffer its owner freed last and hands it to the owner's next
    // allocation it serves (ggml_ops_buffer_reuse.cpp): a graph slot rebuilt for every prompt chunk reuses its arena
    // instead of mapping and making resident a new one each time. One per owner; release it after the owner's
    // allocator is freed (buffers still out are freed when they come back).
    struct ReuseBufferType;
    ReuseBufferType* reuse_buffer_type_new(ggml_backend_buffer_type_t inner);
    ggml_backend_buffer_type_t reuse_buffer_type_get(ReuseBufferType* type);
    ggml_backend_buffer_type_t reuse_buffer_type_inner(const ReuseBufferType* type);
    // The bytes of every reusing type's kept arena (diagnostics: TSGgml_SharedArenaBytes).
    long long kept_arena_bytes();
    // Frees the kept buffer.
    void reuse_buffer_type_trim(ReuseBufferType* type);
    void reuse_buffer_type_release(ReuseBufferType* type);
    void moe_hot_tier_bind(const MoeHotTier& tier, int part, ggml_tensor* tensor);
    // Builds the accelerator half of a tiered layer: allocates hm's hot_slot /
    // hot_weight inputs and returns the F32 [hidden, seq] sum of the tier's
    // routes. The caller adds it to hm.moe_out.
    // With overlap_routes > 0 (and a window the host can write) the tier's routes
    // are built as two groups split by a second cut: *wait_out receives that cut's
    // io_wait segment, which the caller appends right after hm; graph is where
    // the first group is expanded so it precedes the cut.
    ggml_tensor* host_moe_build_hot_part(ggml_context* ctx, HostMoeSegment& hm, ggml_tensor* moe_in,
        MoeHotTier& tier, MulMatIdFn mul_mat_id = nullptr, int overlap_routes = 0,
        ggml_cgraph* graph = nullptr, HostMoeSegment* wait_out = nullptr);
    // At the seam: uploads hot_slot / hot_weight and returns the routes left for
    // the host, padded to one count per row (weight 0). cold_used == 0 means the
    // tier held every route. `following` (null: none): the pass's next seam, whose predicted experts are read behind this one's.
    bool host_moe_split_hot_routes(const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        std::vector<std::int32_t>& cold_ids, std::vector<float>& cold_weights, std::vector<std::uint8_t>& cold_pad,
        int& cold_used, const HostMoeSegment* following = nullptr);
    void moe_routing_count(const void* gate_source, int num_experts, const std::int32_t* ids, std::size_t count);
    bool moe_record_device_routes();
    void moe_set_record_device_routes(bool on);
    void moe_hot_tier_on_drop(const void* ptr);
    void moe_hot_tier_release();
    // Explicitly read host expert cache (ggml_ops_moe_expert_io.cpp): resolves
    // each mapped expert slice to a cached copy, reading misses together; a
    // pointer outside every registered mapping resolves to itself.
    void host_expert_io_resolve(const void* const* sources, const std::size_t* bytes, int count,
        const std::uint8_t** resolved);
    // Read slices ahead into cache slots on a background team and return at once
    // (Strata's lookahead); the next resolve waits for the batch before reading any
    // slot. Slices already cached are skipped. Callers hold the resolver's lock
    // (host_moe_prefetch_experts takes it). Stats: slices read ahead, and how many
    // of them a later resolve used.
    void host_expert_io_prefetch(const void* const* sources, const std::size_t* bytes, int count);
    void host_expert_io_prefetch_stats(std::uint64_t& reads, std::uint64_t& used);
    // Bytes read from the model file by the file batches (ggml_ops_file_batches.h), added to the statistics.
    void host_expert_io_count_read(std::size_t bytes);
    // Prefill streaming: read `ranges` (offsets from source_base, a registered
    // mapping) straight into CPU-visible accelerator memory at destination_base +
    // offset, in parallel. False when source_base is not registered.
    // Read expert slices (mapped addresses) into `destinations`, the misses of
    // one seam together; a slice outside every registered mapping is copied from
    // the mapping. False when a read failed (the destination is then undefined).
    bool host_expert_io_read_slices(const void* const* sources, const std::size_t* bytes,
        std::uint8_t* const* destinations, int count);
    // The same reads on a background team: returns at once; wait_async blocks
    // until they are done (false: some read failed, and the destinations were
    // then copied from the mapping instead). One batch is in flight at a time.
    void host_expert_io_read_slices_async(const void* const* sources, const std::size_t* bytes,
        std::uint8_t* const* destinations, int count);
    bool host_expert_io_async_pending();
    bool host_expert_io_wait_async();
    // Fixed-size rows of a registered mapping, one pread each, packed into dst (TSGgml_HostReadRows).
    bool host_expert_io_read_rows(const std::uint8_t* table, std::size_t row_bytes, const std::int32_t* rows, int count,
        std::uint8_t* dst);
    bool host_expert_io_read_ranges(const void* source_base,
        const std::vector<std::pair<std::size_t, std::size_t>>& ranges, std::uint8_t* destination_base);
    // Rows a tiered layer splits between its accelerator tier and the host
    // decode kernel (in blocks of its row limit); wider batches stream the whole
    // layer instead, which explicit reads make cheap from this width up.
    constexpr int kHostMoeHotTierMaxRows = 64;
    // A tier with on-demand window slots in host-writable memory (unified memory) keeps splitting prompt chunks up to
    // this width: its fixed slots hold nearly every route a prompt makes and the window reads the rest, while streaming
    // first stages the whole layer (~0.7 GB a layer of Flash Next's ISTA Q2_0, ~1.3 s a chunk on an M5 Pro, whatever
    // its width). Measured cold TTFT, 88-473 token prompts: 1.35-1.4 s streamed, 0.33-0.76 s split; 900 / 1770 /
    // 3500 tokens: 1.76-2.0 / 2.7 / 5.2 s against 1.33-1.55 / 2.55 / 5.1-5.3 s.
    constexpr int kHostMoeHotTierWindowMaxRows = 2048;
    // The widest span `tier` still splits: TS_HOST_MOE_TIER_MAX_ROWS, else kHostMoeHotTierWindowMaxRows for a
    // host-writable tier with window slots, and otherwise (a discrete GPU's tier has no window, so a wide span's misses
    // run on the host) the span width just below the one the seam starts streaming at (moe_stream_rows_threshold),
    // and never below kHostMoeHotTierMaxRows. A span the tier does not split and the seam does not stream runs every
    // route on the host: with the split ending at 64 rows and streaming starting at 128, ggml_cuda Flash Next spent
    // 1.1-1.4 s on a 73-76 token prompt (0.27-0.29 s at 64) and 2.2 s on 120 tokens; split up to 127 rows, 0.55-0.77 s.
    // A wider span streams the layer. Read per graph build.
    int host_moe_tier_max_rows(const MoeHotTier& tier);
    // A prompt-width span (from moe_stream_rows_threshold) of a tiered layer on a discrete device (moe_prompt_conveyor_backend):
    // the tier keeps its routes and the seam computes the cold ones on the device (moe_prompt_cold_span: the whole-stack stream
    // or the prompt conveyor, each cold expert once), instead of the span streaming the layer's whole routed set (or, where
    // that does not fit beside the tier, every route running on the host). TS_HOST_MOE_PROMPT_COLD=0 (or a tier's test mode 0)
    // keeps the old way. Read per graph build.
    bool host_moe_tier_takes_prompt(const MoeHotTier& tier, const HostMoeSegment& hm);
    // The backends the prompt conveyor serves (moe_routes_on_device: pinned host staging through the device's host buffer
    // type, async uploads, the grouped products): discrete ggml_cuda and ggml_vulkan devices.
    bool moe_prompt_conveyor_backend();
    // A discrete ggml_vulkan device's free and total bytes from its VRAM heap's VK_EXT_memory_budget reading
    // (ggml_ops_vulkan_memory.cpp); false where ggml's own report answers (another backend, an integrated device, no budget
    // extension, TS_VULKAN_MEMORY_PROBE=0).
    bool try_vulkan_device_memory(ggml_backend_dev_t dev, std::size_t& free_sz, std::size_t& total_sz);
    // Whether the step's graph allocator placed `t` (its buffer and data are set): a boundary or tier-part tensor whose
    // consumers reach no output of the step is not placed, and nothing may write it.
    bool host_moe_tensor_placed(const ggml_tensor* t);
    // The seam's memory guards. A host-MoE seam reads and writes the step graph's own tensors (sel_ids, moe_in, weights,
    // moe_out, the tier part's slots and weights): one the allocator did not place has no memory, and ggml aborts the
    // process on a read or write of it (ggml_backend_tensor_get/set: "tensor buffer not set"). The seam instead computes
    // a layer whose tier part is missing untiered, skips one whose result nothing reads, and fails a step whose inputs or
    // tier part it must use have no memory as a graph's compute allocation fails ("failed to allocate the graph's compute
    // memory"), which the runtime frees memory for and retries. Counters: 0 layers computed untiered, 1 seams skipped,
    // 2 steps failed, 3 MoE-stream graph allocations the device refused (TSGgml_HostMoeSeamGuards).
    void host_moe_seam_count(int which);
    // Tests: forced faults (TSGgml_HostMoeInjectSeamFaults); each call consumes one injected fault of its kind.
    enum HostMoeSeamFault
    {
        kSeamFaultTierUnplaced = 1,     // the tier part reads as not placed
        kSeamFaultInputsUnplaced = 2,   // the seam's inputs read as not placed (moe_out placed)
        kSeamFaultStagingAlloc = 3,     // the prompt conveyor's device staging allocation fails
        kSeamFaultStreamAlloc = 4,      // a MoE-stream graph allocation fails (alloc_graph_moe_stream_gallocr)
        kSeamFaultSwapSourceEvicted = 5,   // a tier swap's source pages read as not in memory (tier_adapt skips the swap)
        kSeamFaultPinnedUnavailable = 6,   // discrete Vulkan's pinned transfer memory is unavailable (the transfers wait)
        kSeamFaultStreamNoRoom = 7,     // a MoE-stream graph's memory plan finds no room (plan_moe_stream_memory)
        kSeamFaultGroupedStagingAlloc = 8,  // a grouped stream's group staging allocation fails (it takes smaller groups)
        kSeamFaultStreamUnpinned = 9,   // a tiered prompt span's stream finds its stacks not page-locked (prompt_cold_span_impl)
        kSeamFaultFileRead = 10,        // a read of a pinned window's experts from the file fails (moe_pinned_window_claim, _stream)
        kSeamFaultKinds = 11,
    };
    bool host_moe_seam_fault(int kind);
    // The cold routes of a tiered prompt span (ids / weights / pad [cold_used, seq] from host_moe_split_hot_routes, x
    // [hidden, seq]) into out [hidden, seq], each cold expert read once and computed on the device or the host, whichever
    // the measured split gives it (ggml_ops_moe.cpp). False, with nothing written, where it does not apply.
    bool moe_prompt_cold_routes(const HostMoeSegment& hm, const float* x, const std::int32_t* ids, const float* weights,
                                const std::uint8_t* pad, int cold_used, float* out);
    // The tiered seam's entry for those cold routes (the same arguments): with TS_HOST_MOE_PROMPT_COLD unset on ggml_cuda, the
    // span's whole-stack stream (moe_ffn_prefill_graph_impl from page-locked stacks) where its memory plan fits now, its stacks
    // lock and its estimate at the measured stream rate beats the conveyor's at the measured conveyor rate; otherwise, and for
    // an explicit device / split / host, moe_prompt_cold_routes. False, with nothing written, where neither applies.
    bool moe_prompt_cold_span(const HostMoeSegment& hm, const float* x, const std::int32_t* ids, const float* weights,
                              const std::uint8_t* pad, int cold_used, float* out);
    // Whether a whole (untiered) host layer's prompt-width span goes through the prompt conveyor as a tier with no hot part:
    // one discrete device, experts the mapping serves from their file; by default the layers the model marked
    // (TSGgml_MoeWholeLayerPromptStacks) on ggml_vulkan; TS_HOST_MOE_WHOLE_LAYER_PROMPT=1 every whole host layer, =0 none.
    bool moe_whole_layer_prompt_conveyor(const HostMoeSegment& hm);
    // The prompt conveyor's cached file sources (fd and offset of a mapped expert stack) for host bytes a release covers, or
    // all of them: a later mapping at those addresses is another file or another base.
    void moe_mapped_sources_forget(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans);
    void moe_mapped_sources_forget_all();
    // The whole host layers marked for the prompt conveyor whose gate stacks a release covers, or all of them.
    void moe_whole_layer_stacks_forget(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans);
    void moe_whole_layer_stacks_forget_all();
    // TS_HOST_MOE_PROMPT_COLD (moe_prompt_cold_mode; a tier's test mode, MoeHotTier::prompt_mode): what a tiered layer's
    // prompt-width span on a discrete device does with the routes its tier does not hold.
    enum PromptColdMode
    {
        kPromptColdOff = 0,      // "0" / "off": the span leaves the tier (no tier part) and streams the layer's routed experts
        kPromptColdSplit = 1,    // "split": the measured device/host split of the cold experts
        kPromptColdHost = 2,     // "host": every cold expert on the host
        kPromptColdDevice = 3,   // "device": every cold expert through the prompt conveyor
        kPromptColdAuto = 4,     // unset: per layer and step, the whole-stack stream or the conveyor (moe_prompt_cold_span)
    };
    int moe_prompt_cold_mode();
    // Frees the device staging a prompt pass's split used (end of host_moe_execute_segments); nothing when none ran.
    void moe_prompt_cold_release_device();
    // The span width from which an offloaded MoE layer streams its routed experts to the accelerator.
    int moe_stream_rows_threshold();
    // A prompt-width span of a tiered layer on Metal's unified memory, of separate SwiGLU gate and up stacks, that the seam
    // computes through the prompt conveyor (HostMoeSegment::prompt_tier): a span of 128 rows or more (past
    // TS_HOST_MOE_TIER_MAX_ROWS where that is set) whose experts Strata's grouped GEMM takes (Q2_0, tsm::moe_mm_supported).
    // Not with TS_HOST_MOE_PROMPT_COLD=0 (or a tier's test mode 0). Read per graph build.
    bool host_moe_tier_conveys_prompt(const MoeHotTier& tier, const HostMoeSegment& hm);
    // The seam's half (ggml_ops_moe_hot_tier.cpp): every route of hm's span into hm.moe_out, the held ones from the tier's
    // slots and the cold experts conveyed, queued on the accelerator ahead of the next segment. False, with nothing left
    // queued, where it does not apply (the caller then computes the layer as an untiered one).
    // `following`: the pass's next seam, whose likely experts are asked for behind the span's (as
    // moe_prompt_conveyor_prefetch does); null: none read ahead.
    bool host_moe_prompt_conveyor(const HostMoeSegment& hm, const HostMoeSegment* following, ggml_backend_t backend);
    // Reads ahead the cold experts `next` (a conveyed span: prompt_tier set) will likely route, on a thread, while the
    // accelerator works up to its seam (Magnitude's cross-layer prefetch for prompt groups); its conveyor takes them.
    // TS_HOST_MOE_STAGE_PREFETCH=0 turns it off with the layer staging it replaces.
    void moe_prompt_conveyor_prefetch(const HostMoeSegment& next, ggml_backend_t backend);
    // Frees the conveyor's staging and read-ahead buffer (end of a prompt pass, and with the tiers).
    void moe_prompt_conveyor_release();
    // Adds a conveyed span to the prompt cold-route counters (TSGgml_MoePromptColdCounters): its routes, experts and bytes
    // read on the device's side.
    void moe_prompt_cold_note(long long device_routes, long long device_experts, long long device_bytes);
    bool host_expert_io_active();
    // Descriptor and file offset of [p, p + bytes) inside a registered mapping (TSGgml_HostExpertIoRegister), or fd -1.
    std::pair<int, std::uint64_t> host_expert_io_source(const void* p, std::size_t bytes);
    // Unregisters the mapping that holds `ptr` (TSGgml_HostExpertIoUnregister: its owner names it).
    void host_expert_io_on_drop(const void* ptr);
    // Host bytes [begin, end) released by their owner (TSGgml_ReleaseHostRanges; TSGgml_InvalidateHostBuffer names one buffer
    // by its start, end == begin): a registered mapping goes only where the range is all of it - the mapping itself released.
    // A range inside a mapping that stays (a weight's device copies dropped, its bytes still mapped) leaves the registration,
    // whose file and cached experts are still those bytes.
    void host_expert_io_on_release(std::uintptr_t begin, std::uintptr_t end);
    void host_expert_io_release();

    // How a segment boundary's partials are laid out (GraphOp.AllReduce's optional parameters), so the exchange may move less
    // than every partial; the sum stays the meaning. width > 0: a gather - each row of the partial is `groups` groups of
    // `degree` shares of `width` floats, this rank's share at `rank` (its rank among the group's: a multi-node group's global
    // rank) and zeros elsewhere. root >= 0: a broadcast - rank `root`'s partial holds the value, every other rank's zeros.
    struct TpExchangeLayout
    {
        std::int64_t width = 0;
        std::int64_t groups = 1;
        int degree = 0;
        int rank = 0;
        int root = -1;
    };

    struct TpRankPlan
    {
        // Optional TensorSharp wrapper sharing this rank's underlying device stream.
        ggml_backend_t backend = nullptr;
        // The device this plan runs on, or -1 for its rank index. A ranked run's plans are one group's: consecutive
        // devices from plans[0]'s (a hybrid placement's stage of devices [first, first + ranks) inside the context).
        int device = -1;
        // Some upstream device collectives compress large F32 tensors to BF16.
        // Precision-sensitive graph families require exact F32 transport instead.
        bool allreduce_f32 = false;
        ggml_cgraph* graph = nullptr;
        // Exclusive end node index of each segment; the last entry is n_nodes.
        std::vector<int> seg_end;
        // Partial tensor to reduce after segment k (size == seg_end.size()-1).
        // May be null at a boundary that exists only to hand a layer's MoE to
        // the host — see host_moe below.
        std::vector<ggml_tensor*> ar_tensor;
        // Each boundary's partial layout (empty, or one per ar_tensor entry): see TpExchangeLayout.
        std::vector<TpExchangeLayout> ar_layout;
        // MoE CPU offload under tensor parallelism. The offloaded layers' seams
        // are boundaries too, so the two segment schedules are MERGED into the
        // one seg_end above rather than nested: host_moe_at[k] is the index into
        // host_moe of the seam that runs after segment k, or -1 when segment k
        // ends in an AllReduce only. Filled by tp_plan_segments from host_moe,
        // which the kernel sets before planning.
        std::vector<HostMoeSegment> host_moe;
        std::vector<int> host_moe_at;
        // Optional result download, performed after the final synchronize.
        ggml_tensor* out_tensor = nullptr;
        void* out_host = nullptr;
        std::size_t out_bytes = 0;
        // Additional post-execution downloads (e.g. the per-layer GDN states a
        // whole-model prefill graph leaves behind), performed with out_tensor.
        struct ExtraDownload { ggml_tensor* tensor; void* host; std::size_t bytes; };
        std::vector<ExtraDownload> extra_out;

        void clear()
        {
            backend = nullptr;
            device = -1;
            allreduce_f32 = false;
            graph = nullptr;
            seg_end.clear();
            ar_tensor.clear();
            ar_layout.clear();
            host_moe.clear();
            host_moe_at.clear();
            out_tensor = nullptr;
            out_host = nullptr;
            out_bytes = 0;
            extra_out.clear();
        }
        bool valid() const { return graph != nullptr && !seg_end.empty(); }
    };

    // Fill plan.seg_end from the graph positions of plan.ar_tensor's nodes (or
    // of `boundary`, when the node that ends a segment is a no-op view of the
    // partial rather than the partial itself). Returns false when a boundary
    // tensor is absent from the graph, which means the caller recorded a node
    // the builder did not emit.
    bool tp_plan_segments(TpRankPlan& plan, const std::vector<ggml_tensor*>& boundary);

    // Run one segmented graph per rank. `plans[r]` must describe rank r of the
    // group (device plans[0]->device + r, or rank r of the context when the
    // plans carry no device) and all ranks must agree on the segment count. A
    // group of devices other than the context's whole set reduces through host
    // staging: the context's collective spans all of its devices. Returns false (with the last error
    // set) when a submission or a collective fails.
    /// Cross-node AllReduce hook: sums `data` element-wise across every node
    /// of the cluster and leaves the result in place on all of them. Returns
    /// false to abort the forward pass. Null for a single-node run.
    using TpDistributedAllReduce = bool (*)(void* user, float* data, int count);

    bool tp_execute_plans(TpRankPlan** plans, int rank_count,
                          TpDistributedAllReduce cross_node = nullptr,
                          void* cross_node_user = nullptr);

    // True when the fused TP path is usable: more than one rank and a device
    // collective to reduce with. Without a collective every segment boundary
    // would cost a host round trip, which is exactly what this path exists to
    // remove, so the caller should fall back to the generic per-op forward.
    bool tp_fused_available(int rank_count, bool distributed = false);

    // ------------------------------------------------------------------
    // MoE CPU offload (--n-cpu-moe / --cpu-moe)
    // ------------------------------------------------------------------
    // Routed-expert FFN evaluated on the host ggml CPU backend, reading the
    // stacked per-expert GGUF blocks zero-copy out of their mmap. Implemented
    // in ggml_ops_moe.cpp next to the accelerator version so both share one
    // graph builder and stay numerically identical.
    //
    // The whole-model decode graphs call this between segments: the GPU graph
    // pauses after producing the layer's post-attention norm and its router
    // decision, the host multiplies the selected experts, and the result is
    // uploaded into the graph's moe_out input before the next segment runs.
    //
    //   hidden_in         [seq_len * hidden_dim] F32, host
    //   hidden_out        [seq_len * hidden_dim] F32, host (written)
    //   selected_experts  [seq_len * n_used]     I32, host
    //   routing_weights   [seq_len * n_used]     F32, host
    //   gate/up/down      stacked [ne0, ne1, num_experts] quantized blocks.
    //                     up_data == nullptr selects the fused gate_up layout
    //                     (Gemma 4 / DiffusionGemma) or, for ReLU^2, the single
    //                     projection Nemotron-H uses.
    //   *_bias            optional per-expert bias, host F32; null to skip.
    //   activation_type   0 swiglu split, 1 swiglu OAI, 2 geglu split,
    //                     3 relu(up)^2 — same enum the fused MoE kernel takes.
    //
    // Returns false with the last error set on any failure; callers fall back
    // to the accelerator path rather than producing wrong output.
    bool moe_ffn_host_experts(
        const float* hidden_in,
        float* hidden_out,
        int seq_len,
        int hidden_dim,
        int n_ff,
        int num_experts,
        int n_used,
        const std::int32_t* selected_experts,
        const float* routing_weights,
        void* gate_data, int gate_type, std::int64_t gate_ne0, std::int64_t gate_ne1, std::int64_t gate_bytes,
        void* up_data,   int up_type,   std::int64_t up_ne0,   std::int64_t up_ne1,   std::int64_t up_bytes,
        void* down_data, int down_type, std::int64_t down_ne0, std::int64_t down_ne1, std::int64_t down_bytes,
        const float* gate_bias, const float* up_bias, const float* down_bias,
        int activation_type, float oai_alpha, float oai_limit,
        // Whether a prefill-sized batch may be evaluated on the accelerator with
        // the experts streamed in for that one graph instead of on the host (the
        // experts are never left resident either way). False under tensor
        // parallelism, which needs the single host evaluation over the unsharded
        // stack. See moe_offload_stream_batch_threshold.
        bool allow_device_stream = true,
        // activation 3 only: each route's scale of its up product before the
        // square, F32 [seq_len, n_used] as routing_weights; null for none.
        const float* route_up_scales = nullptr,
        const std::array<const float*, 3>& expert_scales = {}, int q8_fp4_activations = 0,
        // activation 0 only: > 0 clamps the gate to (-inf, limit] and the up
        // product to [-limit, limit] first (HostMoeSegment::swiglu_limit).
        float swiglu_limit = 0.0f);

    ggml_tensor* apply_moe_expert_scale(ggml_context* ctx, ggml_tensor* product,
        ggml_tensor* scales, ggml_tensor* ids);

    // ------------------------------------------------------------------
    // Host page-locking for the streamed-expert path (see ggml_ops_host_pin.cu)
    // ------------------------------------------------------------------
    // Page-locks the host range holding an offloaded expert stack so the H2D
    // stream DMAs instead of trickling through the driver's staging buffer:
    // measured 9.3 -> 55.6 GB/s on PCIe 5.0 x16 with the GGUF mmap. Costs no
    // extra host memory (the mmap's own pages are locked) and ~65 ms/GiB once -
    // except where the driver locks no read-only mapping: there the mapping is
    // made private and each locked page is copied, its locked bytes in anonymous
    // memory (0.49 s/GiB on an A40 VM), freed with the lock (tsg_host_mapping.h).
    // Returns false when pinning is disabled, over budget, or unsupported, in
    // which case the caller simply gets the slower pageable copy.
    //
    // host_pin_split cuts [ptr, ptr + bytes) into (offset, length) pieces that
    // each lie inside ONE registration, or in none. Expert stacks of one mmap
    // share their boundary pages, so a stack pinned after its neighbour is
    // registered as separate gap-filling pieces - and a cudaMemcpy* whose source
    // spans two registrations fails with cudaErrorInvalidValue. Every copy out of
    // a range that may be pinned goes through it.
#if defined(TSG_GGML_USE_CUDA)
    bool host_pin_range(const void* ptr, std::size_t bytes);
    void host_pin_split(const void* ptr, std::size_t bytes,
                        std::vector<std::pair<std::size_t, std::size_t>>& pieces);
    std::size_t host_pinned_bytes();
    // Whether every byte of [ptr, ptr + bytes) lies in ranges already page-locked (no registration is made). Unlike
    // host_pin_range it answers after the budget stopped pinning: what was locked before stays usable.
    bool host_pin_covers(const void* ptr, std::size_t bytes);
    // Tests: the pin budget in bytes (< 0: the default again), and pinning resumed after a budget stop.
    void host_pin_budget_for_tests(long long bytes);
    void host_pin_release_all();
    // Forgets every registration that overlaps `ranges` (sorted, disjoint: an owner's memory going away), unregistering
    // those this module made.
    void host_pin_release_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& ranges);
#else
    inline bool host_pin_range(const void*, std::size_t) { return false; }
    inline void host_pin_split(const void*, std::size_t bytes,
                               std::vector<std::pair<std::size_t, std::size_t>>& pieces)
    {
        pieces.assign(1, {std::size_t(0), bytes});
    }
    inline std::size_t host_pinned_bytes() { return 0; }
    inline bool host_pin_covers(const void*, std::size_t) { return false; }
    inline void host_pin_budget_for_tests(long long) {}
    inline void host_pin_release_all() {}
    inline void host_pin_release_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>&) {}
#endif

    // Worker-thread count for the host MoE matmul (--cpu-moe-threads). Zero
    // clears the explicit override. Must be an
    // explicit call rather than an environment variable: .NET's
    // Environment.SetEnvironmentVariable does not write the native environment
    // on Linux, so std::getenv here never observed the flag.
    void moe_set_host_thread_count(int threads);

    // Only the explicit native/CLI override, or zero when unset. Model-specific
    // backends can apply their own automatic count and environment precedence
    // without accidentally inheriting the generic host-MoE default policy.
    int host_moe_explicit_thread_count();

    // Default worker count for a host-side expert matmul: half the usable CPU
    // parallelism, capped at 64 (the decode-side matmul is one token wide, so
    // beyond a few dozen workers each extra thread is a barrier participant,
    // not bandwidth). Shared so every host-MoE caller picks the same number.
    int host_moe_default_thread_count();

    // Free the persistent host MoE backend (thread pool). Called from the
    // backend teardown path so a model reload does not leak worker threads.
    void moe_ffn_host_release();

    // CPU parallelism this process can ACTUALLY use: hardware_concurrency
    // clamped by the scheduler affinity mask and by the cgroup CPU quota.
    //
    // Containers routinely report every host thread (96) while granting a
    // fraction of them (a 23.8-CPU quota). ggml's worker pool spins at its
    // per-node barriers, so oversubscribing a quota does not slow down in
    // proportion — it collapses: every barrier waits for threads the scheduler
    // will not run until the cgroup refills, which costs whole timeslices. On
    // the 4x-oversubscribed case measured here that turned a 7.5 ms offloaded
    // DeepSeek V4 layer into a 330 ms one (4.5 s per token, 25x slower than the
    // same run with a quota-sized pool).
    int available_cpu_parallelism();

    // ------------------------------------------------------------------
    // Whole-model decode graph segmentation for MoE CPU offload
    // ------------------------------------------------------------------
    // Every whole-model decode kernel (Qwen3.5/3.6, Gemma 4 MoE, GPT-OSS,
    // DiffusionGemma) runs a token as ONE accelerator graph. That is worth
    // roughly 3x over per-layer dispatch, so an offloaded layer must not cost
    // the model its fused graph.
    //
    // The shape below keeps it. For each offloaded layer the builder omits the
    // routed-expert mul_mat_id chain and instead emits three outputs — the MoE
    // input, the router's top-k ids and its final routing weights — plus one
    // `moe_out` tensor the host fills. Execution then alternates:
    //
    //   [accelerator segment] -> read moe_in/ids/weights -> [host expert matmul]
    //   -> upload moe_out -> [accelerator segment] -> ...
    //
    // Attention, norms, the router, any shared/dense expert and the LM head all
    // stay in the accelerator graph. Each boundary costs one synchronize plus
    // (seq*hidden + 2*seq*n_used) values over the bus, which is noise next to
    // the host matmul it exists to feed.
    //
    // This is the same segmented-replay mechanism tp_execute_plans uses for
    // tensor parallelism, factored out so all four kernels share one
    // implementation (and one place where the seam can be got wrong).
    // HostMoeSegment itself is declared above, next to TpRankPlan: a tensor-
    // parallel plan carries the offloaded layers' seams, so the two segment
    // schedules merge into one and the type has to precede both.

    // TS_HOST_MOE_VERIFY=1: build the on-GPU expert chain alongside the host one
    // and print their divergence per layer. Only for A/B validating the seam on
    // a model that also fits in VRAM; it defeats the memory saving by design.
    bool host_moe_verify_enabled();

    // Node index of `t` in `graph`, or -1 when the builder never emitted it.
    int host_moe_graph_node_index(ggml_cgraph* graph, ggml_tensor* t);

    // ------------------------------------------------------------------
    // Whole-model graph profiler (TS_GGML_NODE_PROFILE)
    // ------------------------------------------------------------------
    // Drop-in for ggml_backend_graph_compute in the whole-model kernels. Unset,
    // it IS ggml_backend_graph_compute — same call, no branch worth measuring.
    // Set to 1 it runs the graph one node at a time with a synchronize around
    // each, accumulates the cost per op type (and per (op, shape) for the worst
    // offenders) and dumps a table every TS_GGML_NODE_PROFILE_EVERY calls
    // (default 64). Set to "types", it also splits MUL_MAT / MUL_MAT_ID by
    // weight type.
    //
    // The per-node synchronize is itself ~5-10 us, so the profiled total runs
    // well above the real graph time; the dump prints both so the launch tax is
    // visible rather than hidden. What it is for is the SHAPE of the cost — which
    // op type owns the graph — which is exactly what a "we are 0.7x llama.cpp"
    // gap needs before anything is rewritten.
    bool graph_node_profile_enabled();
    // Nodes a caller executes itself, outside ggml (a vendor library, a TensorSharp
    // kernel). `wants` picks them from the graph before it runs; `run` executes one
    // synchronously after everything before it has finished, and returns false to
    // decline, in which case ggml runs that node after all (or, for a
    // GGML_OP_CUSTOM node ggml cannot run, the graph fails with GGML_STATUS_FAILED). Sources and the result
    // keep the buffers ggml's allocator gave them, so nothing else changes.
    struct NodeOffload
    {
        bool (*wants)(const ggml_tensor* node, void* ctx) = nullptr;
        bool (*run)(ggml_tensor* node, void* ctx) = nullptr;
        void* ctx = nullptr;
        // run encodes its work on the backend's own queue behind what is already submitted (ggml-metal: the queue and the
        // buffers' hazard tracking order it): the stretches between offloaded nodes are then submitted without a wait and
        // nothing waits before run. The caller synchronizes, and waits for run's own work, when the graph is done.
        bool queued = false;
        // A queued run's own work, waited for (null: nothing to wait for beyond the backend's synchronize); false when some
        // of it failed on the device since the last call.
        bool (*finish)(void* ctx) = nullptr;
        // A queued run that gathers consecutive nodes in one submission (null: every run submits its own): submits what is
        // gathered, called before ggml's next stretch and at the graph's end.
        void (*flush)(void* ctx) = nullptr;
        // Runs ggml's nodes [from, to) of the graph in the backend's place, behind what `run` encoded (null: the backend's
        // graph compute): ggml_metal's stream (tsg_metal_stream.h). For a queued offload.
        ggml_status (*stretch)(ggml_cgraph* graph, int from, int to, void* ctx) = nullptr;
    };
    // A GGML_OP_FLASH_ATTN_EXT node on cuDNN's fused SDPA (ggml_cuda with cuDNN; see
    // ggml_ops_minimax_h3.cpp): whether cuDNN can take the node (F32 Q, F16 K/V, no
    // mask, sinks, bias or softcap), and its execution into the node's own buffer,
    // false when cuDNN declines so that the caller leaves the node to ggml. For a
    // NodeOffload of another model's graph.
    bool cudnn_sdpa_node_wants(const ggml_tensor* node);
    bool cudnn_sdpa_node_run(ggml_tensor* node);
    // With `offload`, the profiler times an offloaded node under "<OP>:offload".
    ggml_status graph_compute_profiled(ggml_backend_t backend, ggml_cgraph* graph, const char* tag,
                                       const NodeOffload* offload = nullptr);
    // The node profile's buckets (op, or op:type[:shape]) as totals: a snapshot at a pass's start, and the pass's own
    // share printed as the difference at its end (a prompt pass's segments by op and projection).
    using NodeProfileTotals = std::map<std::string, std::pair<double, long long>>;
    NodeProfileTotals node_profile_totals();
    void node_profile_print_since(const NodeProfileTotals& before, const char* label, int top);
    // Runs `graph` with `offload`'s nodes executed by the caller and the stretches
    // between them as ggml graph views (the mechanism graph_compute_fast_conv uses),
    // through the node profiler when TS_GGML_NODE_PROFILE is set.
    ggml_status graph_compute_offload(ggml_backend_t backend, ggml_cgraph* graph, const char* tag,
                                      const NodeOffload& offload);
#if defined(TSG_GGML_USE_METAL)
    void metal_set_extra_command_buffers(ggml_backend_t backend, int n);
#endif

    // Platform convolution offload for the VAEs (MPSGraph on Metal, cuDNN on
    // CUDA). ggml lowers conv2d to im2col + mul_mat, which dominates a VAE graph
    // and materialises 9x the input for a 3x3 kernel; the vendor libraries
    // convolve directly. fast_conv_enabled() says whether to emit un-lowered
    // CONV_2D nodes, and graph_compute_fast_conv() executes such a graph.
    // A single-image F32 VAE can prefer CUDA offload when cuDNN is available.
    // The environment override still wins; other callers remain opt-in on CUDA.
    bool fast_conv_enabled(bool prefer_cuda = false);
    // The CONV_2D geometry the vendor dispatch takes (equal X/Y stride and
    // padding, no dilation). graph_compute_fast_conv leaves any other CONV_2D
    // node to ggml's own kernel, which is no F32 path on ggml_metal or
    // ggml_cuda: a caller that needs F32 must not emit one there.
    constexpr bool fast_conv_geometry(int s0, int s1, int p0, int p1, int d0, int d1)
    {
        return s0 > 0 && s0 == s1 && p0 >= 0 && p0 == p1 && d0 == 1 && d1 == 1;
    }
    // Upstream CONV_2D uses op_params[0..6]. TensorSharp's vendor dispatch
    // reserves the next word to prohibit reduced-precision conversion.
    constexpr int k_conv_full_precision_param = 7;
    // With `queued` on ggml_metal (the graph builder's programs: MiniMax-H3-Image's VAE encoder), the stretches and the
    // convolutions are submitted without a wait between them and the graph is waited for once at its end (unprofiled runs;
    // TS_MPS_CONV_QUEUED=0 keeps the synchronous loop). The same kernels over the same operands either way.
    ggml_status graph_compute_fast_conv(ggml_cgraph* graph, const char* tag, bool queued = false);

    // ------------------------------------------------------------------
    // Whole-model kernel phase timer (TS_GGML_PHASE_TIMING)
    // ------------------------------------------------------------------
    // A prefill kernel is graph build -> weight bind -> buffer alloc -> input
    // upload -> compute -> result download, and only the compute part scales
    // with the token count. When a prefill is fast at 2048 tokens and slow at
    // 512 the cost is in the other five, and this says which. Zero cost when the
    // env var is unset (one relaxed atomic load per mark).
    bool phase_timing_enabled();
    void phase_timing_report(const char* tag, const char* const* phases, const double* ms, int count);

    struct PhaseTimer
    {
        explicit PhaseTimer(const char* tag) : tag_(tag), on_(phase_timing_enabled())
        {
            if (on_) last_ = now();
        }

        void mark(const char* phase)
        {
            if (!on_ || count_ >= kMaxPhases) return;
            const double t = now();
            phases_[count_] = phase;
            ms_[count_] = t - last_;
            last_ = t;
            ++count_;
        }

        ~PhaseTimer()
        {
            if (on_ && count_ > 0) phase_timing_report(tag_, phases_, ms_, count_);
        }

        PhaseTimer(const PhaseTimer&) = delete;
        PhaseTimer& operator=(const PhaseTimer&) = delete;

    private:
        static double now();
        static constexpr int kMaxPhases = 12;
        const char* tag_;
        bool on_;
        double last_ = 0.0;
        int count_ = 0;
        const char* phases_[kMaxPhases] = {};
        double ms_[kMaxPhases] = {};
    };

    // Turn recorded segments into node cut points. The cut for a segment goes
    // after the last of its boundary tensors, whichever order the expander
    // emitted them in; `seg_end` ends with the graph's node count so the tail
    // after the final offloaded layer runs too. Returns false (last error set)
    // when a boundary tensor is missing or the segments are not in graph order —
    // either would silently feed the host stale values.
    bool host_moe_build_segment_ends(
        ggml_cgraph* graph,
        const std::vector<HostMoeSegment>& segments,
        std::vector<int>& seg_end,
        const char* kernel_name);

    // An input whose values are still being read when the graph starts (TSGgml_GraphLateInputs): `node` is the first graph
    // node that reads it, and `land` waits for the values and queues their upload.
    struct HostMoeLateInput { int node; std::function<bool()> land; };

    // The rows a TSGgml_HostTableRowsBegin handle reads, once they are there; null (last error set) where the read failed.
    const std::vector<float>* host_table_rows_wait(void* read);

    // Execute `graph` as the alternating accelerator/host sequence described
    // above. `seg_end` must come from host_moe_build_segment_ends. `backend`
    // runs the accelerator segments; null means g_backend. A graph computed on
    // a wrapper backend (the graph builder's graph_backend) passes that one, so
    // the slices see the same kernels. `offload`: nodes of the graph that
    // `backend` cannot run (TensorSharp's own graph ops on ggml_metal or
    // ggml_vulkan), run its way inside every accelerator slice, the stretches
    // between them as ggml views (graph_compute_offload); a queued offload's
    // work is finished before the host reads a slice's results. `late` (by node;
    // not with the event seams): inputs landed right before the first node that
    // reads each, the nodes before it already submitted.
    bool host_moe_execute_segments(
        ggml_cgraph* graph,
        const std::vector<HostMoeSegment>& segments,
        const std::vector<int>& seg_end,
        const char* kernel_name,
        ggml_backend_t backend = nullptr,
        const NodeOffload* offload = nullptr,
        const std::vector<HostMoeLateInput>* late = nullptr);

    // One seam, split so tensor parallelism can reuse it. `compute` downloads
    // the segment's inputs from the ACTIVE rank and leaves the expert result in
    // `out` (resized to hidden*seq_len) without uploading; `upload` pushes a
    // result into the active rank's moe_out, and `zero` fills it with zeros for
    // the ranks that must not contribute (see HostMoeSegment::tp_reduced).
    // Staged copies of a seam's inputs, valid until the next
    // host_moe_compute_segment call on the same thread. Only the diagnostics
    // want them; pass nullptr otherwise.
    struct HostMoeStagedInputs
    {
        const float* moe_in = nullptr;
        const std::int32_t* sel_ids = nullptr;
        const float* weights = nullptr;
    };
    // after_split (tiered layers only): called once the tier's slot ids and weights
    // are uploaded and before the host computes the cold routes, so the caller can
    // launch the accelerator's half (HostMoeSegment::hot_out) to run alongside.
    bool host_moe_overlap_enabled();
    bool host_moe_compute_segment(const HostMoeSegment& hm, std::vector<float>& out, const char* kernel_name,
                                  HostMoeStagedInputs* staged = nullptr,
                                  bool allow_device_stream = true,
                                  void (*after_split)(void*) = nullptr, void* after_split_ctx = nullptr,
                                  // Non-null: the caller accepts the result written into hm.moe_out on the device (set
                                  // true then, `out` left as it was; a pinned window's tier, ggml_ops_moe_pinned_window.cpp).
                                  bool* in_place = nullptr,
                                  // The pass's next seam, whose tier's file experts a span reads ahead of it (null: none).
                                  const HostMoeSegment* following = nullptr);

    // One-token routed experts on the host (ggml_ops_host_moe_decode.cpp): ggml's
    // CPU dot kernels on a team woken once per layer instead of a ggml graph per
    // layer. Returns false, touching nothing, for a segment it does not cover
    // (seq_len > 1, biases, fused gate_up, another activation, a type without
    // CPU dot traits); the caller then keeps the graph path. TS_HOST_MOE_DECODE=0
    // turns it off for A/B runs.
    // Activation 3 (relu(s up)^2 over one projection, the up rows in the gate slot): `up_scales` holds each
    // route's s ([seq_len, n_used] as weights), null for 1.
    bool host_moe_decode_experts(const HostMoeSegment& hm, const float* x, const std::int32_t* ids,
                                 const float* weights, float* out, const std::uint8_t* skip = nullptr,
                                 const float* up_scales = nullptr);
    // Bounded independent decode rows (1..8), one team dispatch per layer.
    // Dot products and expert summation order remain identical to solo decode.
    // Unsupported input returns false without writing any output row.
    // `ahead`: experts (of ahead->hm's layer, possibly another one) whose gate/up/down
    // slices are read ahead into the explicitly read cache (host_expert_io_prefetch)
    // once this call's own slices are resolved, so the reads overlap its compute.
    // Keyed exactly as a later call resolves them; a no-op when the cache is off.
    struct HostMoePrefetch
    {
        const HostMoeSegment* hm = nullptr;
        const std::int32_t* ids = nullptr;
        int count = 0;
    };
    bool host_moe_decode_experts_rows(const HostMoeSegment& hm, const float* x, const std::int32_t* ids,
                                     const float* weights, float* out, const std::uint8_t* skip = nullptr,
                                     const HostMoePrefetch* ahead = nullptr, const float* up_scales = nullptr);
    void prefetch_mapped_ranges(const std::uint8_t* base,
                               const std::vector<std::pair<std::size_t, std::size_t>>& ranges);
    void host_moe_decode_release();
    // Monotonic totals of the host expert kernel (host_moe_decode_experts_rows): time in ns,
    // calls, and expert slots it computed. For telemetry.
    void host_moe_decode_counters(long long* ns, long long* calls, long long* slots);

    // The host scratch of the last multi-row host-expert graph (moe_ffn_execute_on_cpu) in bytes, its rows, and the largest
    // scratch so far.
    void host_moe_scratch_counters(long long* last, long long* rows, long long* largest);
    void host_moe_upload_segment(const HostMoeSegment& hm, const float* data);
    void host_moe_zero_segment(const HostMoeSegment& hm);
    // A discrete ggml_vulkan device alone (pinned memory belongs to device 0): the host's round trips between graph slices
    // (host-MoE seams, TensorSharp's own graph ops on the host) queue their transfers through pinned memory on the backend's
    // own command buffer instead of waiting on a fence each. Where pinned memory is unavailable (kSeamFaultPinnedUnavailable
    // in tests) they wait, as everywhere else.
    bool vulkan_queued_transfers(ggml_backend_t backend);
    // A seam's write of `bytes` of `data` into `t` at `offset` (the tier plan: slots, weights, scales; an adaptive swap's
    // expert). While a pass on ggml_cuda or a discrete ggml_vulkan device queues its seams' transfers (host_moe_execute_segments,
    // HostMoeSeamIo) it goes through pinned memory into the backend's command buffer, in front of the nodes that read
    // it; else ggml_backend_tensor_set.
    void host_moe_seam_set(ggml_tensor* t, const void* data, std::size_t bytes, std::size_t offset = 0);
    // The most bytes one seam's adaptation round can copy into `tier` (its swaps' experts); 0 where it never swaps.
    std::size_t moe_hot_tier_swap_bytes(const MoeHotTier& tier);
    // Passes that queued their seams' transfers so (process total; TSGgml_HostMoeSeamIoPasses).
    long long host_moe_seam_io_passes();

    // Memoized static device properties. ggml_backend_dev_get_props also
    // refreshes free/total device memory, which some backends answer with an
    // expensive query — ggml-vulkan on Windows re-enumerates the physical
    // devices and reads the WDDM memory budget, ~4 ms per call. The binding
    // predicates (prefers_device_local_cache / host_ptr_buffer_capable) run
    // hundreds of times per decode-graph build, which turned that into
    // ~1.5 s/token on Vulkan. They only need the type/caps fields, which are
    // immutable per device, so cache those once.
    struct DeviceStaticProps
    {
        enum ggml_backend_dev_type type;
        bool buffer_from_host_ptr;
    };
    DeviceStaticProps get_device_static_props(ggml_backend_dev_t dev);

    // Allocate the unallocated (compute/intermediate) tensors of `ctx` into a
    // persistent, reusable backend buffer instead of freshly allocating a new
    // backend buffer on every call. Mirrors ggml_backend_alloc_ctx_tensors but
    // keeps the underlying buffer cached (grown on demand) across calls, which
    // avoids the ~20 ms/call Metal buffer allocation that dominates per-layer
    // prefill. Returns true on success. The caller must NOT free the buffer;
    // it is owned by the cache and released in TSGgml_Shutdown. Safe only when
    // the previous graph that used the buffer has been synchronized before the
    // next graph_compute (the per-layer prefill host_read_barrier guarantees
    // this). Returns false (caller should fall back to the stock allocator) if
    // the required size exceeds a single backend buffer's maximum.
    // Supplying the final graph lets Metal share only attention workspaces;
    // ordinary activations/state retain unique slots in the same cached slab.
    bool alloc_ctx_tensors_reuse(ggml_context* ctx, ggml_cgraph* graph = nullptr);
    // Free the cached reuse buffer (called from TSGgml_Shutdown).
    void free_reuse_compute_buffer();

    // Free the active rank's fused-op sidecars (the Spark F32 backend and Inkling 2's fused-op backend) before its backend
    // is replaced or freed; the plural form frees every rank's.
    void free_spark_float32_backend();
    void free_spark_float32_backends();

    // Allocate a graph's intermediates into a persistent, reused gallocr (grown on
    // demand, never freed per call) — for large multi-token fused graphs (e.g. the
    // MTP MoE verify) whose per-call gallocr alloc/free would fragment Metal VRAM.
    // Returns false if unavailable (caller falls back to its own gallocr).
    bool alloc_graph_reuse_gallocr(ggml_cgraph* graph);

    // Same, but backed by a SEPARATE persistent allocator reserved for the
    // MoE-offload streaming graphs. They run nested inside a partially executed
    // outer graph, so they must not re-plan the allocator that outer graph's
    // tensors are placed in. See alloc_graph_in_gallocr_slot.
    bool alloc_graph_moe_stream_gallocr(ggml_cgraph* graph);
    struct MoeStreamMemoryPlan
    {
        std::size_t required = 0;
        std::size_t free = 0;
        std::size_t reusable = 0;
        const char* reason = "unavailable";
    };
    // Measures without allocating accelerator memory. Includes every expert
    // tensor and graph temporary, and accounts for this rank's retained buffer.
    bool plan_moe_stream_memory(ggml_cgraph* graph, MoeStreamMemoryPlan& plan);
    // Run Metal's backend graph optimizer before any graph allocation. Direct
    // backend graph_compute calls do not invoke this hook themselves.
    //
    // The shared allocators (alloc_graph_reuse_gallocr / alloc_graph_moe_stream_gallocr)
    // call this for every graph they place, so a whole-model kernel gets it for
    // free. Paths that allocate with ggml_backend_alloc_ctx_tensors directly (the
    // persistent captured graphs, the small-N bump-allocated ones) still have to
    // call it themselves, before that allocation.
    void optimize_graph_for_metal(ggml_context* ctx, ggml_cgraph* graph);

    // Some whole-model graphs are executed as ORDERED SLICES of their node array
    // (ggml_graph_view): the host-MoE seams stop at a node INDEX to run an
    // offloaded expert on the CPU, the tensor-parallel driver reduces at recorded
    // cut points, and the vendor-conv runner pulls out CONV_2D nodes one at a
    // time. Metal's graph_optimize PERMUTES gf->nodes[], so on such a graph it
    // would move work across a seam whose position is an index — the host would
    // then read an activation the GPU has not produced yet, which shows up as
    // wrong numbers rather than a failure.
    //
    // A builder that will slice its graph holds one of these across the
    // allocation (and across any explicit optimize_graph_for_metal call);
    // the optimizer then leaves that graph's order alone. Construct with the
    // condition itself — `SuppressGraphReorder keep_order(tp_mode || !host_moe.empty());`
    // — so the guard reads as the reason it exists.
    struct SuppressGraphReorder
    {
        explicit SuppressGraphReorder(bool active);
        ~SuppressGraphReorder();
        SuppressGraphReorder(const SuppressGraphReorder&) = delete;
        SuppressGraphReorder& operator=(const SuppressGraphReorder&) = delete;

    private:
        bool active_;
    };

    // Per-thread caches of objects that own backend buffers (the fused
    // prefill-attention and the paged-attention sessions). Each thread uses its
    // own cache, so concurrent callers (tensor-parallel rank workers, batching
    // threads) never share a graph, but the caches are owned by this registry
    // rather than by a thread_local: a thread_local destructor runs inside the
    // DLL's thread detach on Windows, where cudaFree fails ("CUDA-capable
    // device(s) is/are busy or unavailable") and ggml aborts the process. A
    // thread's exit only retires its cache, and the cache is freed on an ordinary
    // thread: by free_retired() at the next call that uses the same kind of
    // cache, on any thread, or by release_all() from a model unload
    // (TSGgml_ClearHostBufferCache) or TSGgml_Shutdown.
    //
    // A cached call costs an atomic load and an uncontended lock, with no
    // allocation after the thread's first call.
    template <typename Cache>
    class ThreadCacheRegistry
    {
    public:
        struct Slot
        {
            // Held by the owning thread for a whole call, and by a release.
            std::mutex mutex;
            Cache cache;
        };

        // One registry per cache type. Never destroyed: a static destructor
        // freeing what is left at process exit would fail exactly like the
        // thread_local one did.
        static ThreadCacheRegistry& instance()
        {
            static ThreadCacheRegistry* registry = new ThreadCacheRegistry();
            return *registry;
        }

        // The calling thread's slot, registered on the thread's first call.
        Slot& this_thread()
        {
            thread_local Holder holder;
            if (!holder.slot)
            {
                auto slot = std::make_shared<Slot>();
                std::lock_guard<std::mutex> lock(mutex_);
                live_.push_back(slot);
                holder.slot = std::move(slot);
            }
            return *holder.slot;
        }

        // Frees the caches of threads that have exited; their last references
        // are dropped here, outside the registry lock.
        void free_retired()
        {
            if (!any_retired_.load(std::memory_order_acquire))
                return;
            std::vector<std::shared_ptr<Slot>> retired;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                retired.swap(retired_);
                any_retired_.store(false, std::memory_order_relaxed);
            }
            host_read_barrier();
        }

        // Frees the retired caches and calls release(cache) on every live
        // thread's cache under its lock, so a thread inside a call finishes it
        // first; its next call builds what it needs again. The first barrier
        // follows the swap, like free_retired's: a thread that retired just
        // before it can still have GPU work queued on the caches freed at
        // return. It runs again under each slot lock: on Metal async a call that
        // finished while this waited can still have GPU work queued on the
        // buffers it frees.
        template <typename Release>
        void release_all(Release&& release)
        {
            std::vector<std::shared_ptr<Slot>> live, retired;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                live = live_;
                retired.swap(retired_);
                any_retired_.store(false, std::memory_order_relaxed);
            }
            host_read_barrier();
            for (auto& slot : live)
            {
                std::lock_guard<std::mutex> slot_lock(slot->mutex);
                host_read_barrier();
                release(slot->cache);
            }
        }

        // Calls visit(cache) on every cache, live and retired (diagnostics).
        template <typename Visit>
        void for_each(Visit&& visit)
        {
            std::vector<std::shared_ptr<Slot>> all;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                all = live_;
                all.insert(all.end(), retired_.begin(), retired_.end());
            }
            for (auto& slot : all)
            {
                std::lock_guard<std::mutex> slot_lock(slot->mutex);
                visit(static_cast<const Cache&>(slot->cache));
            }
        }

    private:
        // The calling thread's reference. On thread exit it hands the slot to
        // the retired list without touching the cache.
        struct Holder
        {
            std::shared_ptr<Slot> slot;

            ~Holder()
            {
                if (slot)
                    instance().retire(std::move(slot));
            }
        };

        void retire(std::shared_ptr<Slot> slot)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            live_.erase(std::remove(live_.begin(), live_.end(), slot), live_.end());
            retired_.push_back(std::move(slot));
            any_retired_.store(true, std::memory_order_release);
        }

        std::mutex mutex_;
        std::vector<std::shared_ptr<Slot>> live_;
        std::vector<std::shared_ptr<Slot>> retired_;
        std::atomic<bool> any_retired_{false};
    };

    // What an atexit handler does with a cache of backend buffers that is still
    // populated when the process exits. On Windows a DLL's atexit handlers run
    // inside its process detach, where cudaFree fails, and elsewhere they can run
    // after the CUDA runtime's own teardown ("driver shutting down"); either way
    // ggml aborts a process that has finished its work. So the cache gives up its
    // entries without freeing them, and the process exit reclaims the memory.
    // Metal is the exception: its device's static deleter, which runs after these
    // handlers, asserts that no buffer is left in its residency set, and freeing
    // there is safe. A model unload or TSGgml_Shutdown is what frees these caches
    // while the backend is alive.
    template <typename Cache>
    void release_cache_at_exit(Cache& cache)
    {
#if !defined(TSG_GGML_USE_METAL)
        static_cast<void>(new Cache(std::move(cache)));
#endif
        cache.clear();
    }

    // Free the cached reuse gallocr (called from TSGgml_Shutdown / backend reset).
    void free_reuse_gallocr();
    long long release_moe_stream_gallocr();
    // Free every thread's cached prefill-attention and paged-attention sessions
    // (defined in ggml_ops_norm_attn.cpp and ggml_ops_paged_attention.cpp; called
    // from TSGgml_ClearHostBufferCache and TSGgml_Shutdown so their CUDA buffers
    // are released before driver teardown).
    void free_prefill_attn_sessions();
    void free_paged_attn_sessions();

    // --- Size / layout queries ---

    std::size_t required_raw_bytes(const TensorView2DDesc& desc);
    std::size_t required_raw_bytes(const TensorView3DDesc& desc);
    std::size_t required_raw_bytes(const TensorView4DDesc& desc);
    std::size_t logical_bytes(const TensorView2DDesc& desc);
    std::size_t logical_bytes(const TensorView3DDesc& desc);
    std::size_t logical_bytes(const TensorView4DDesc& desc);
    std::size_t logical_row_bytes(const TensorView2DDesc& desc);
    std::size_t raw_row_bytes(const TensorView2DDesc& desc);

    constexpr std::size_t k_ggml_cuda_max_copy_bytes = static_cast<std::size_t>(std::numeric_limits<int>::max());

    TensorView2DDesc slice_rows_2d(const TensorView2DDesc& desc, int row_start, int row_count);
    int limit_rows_for_cuda_copy(int current_limit, const TensorView2DDesc& desc);

    // --- Validation ---

    bool validate_desc(const TensorView2DDesc& desc, const char* name);
    bool validate_desc(const TensorView3DDesc& desc, const char* name);
    bool validate_desc(const TensorView4DDesc& desc, const char* name);
    bool validate_desc(const ContiguousTensorDesc& desc, const char* name);
    bool read_i32_values(std::vector<std::int32_t>& output, const ContiguousTensorDesc& desc, const char* name);

    // --- Layout queries ---

    bool can_map_standard_view(const TensorView2DDesc& desc);
    bool can_map_standard_view(const TensorView3DDesc& desc);
    bool can_map_standard_view(const TensorView4DDesc& desc);
    bool can_map_m2_direct(const TensorView2DDesc& desc);
    bool can_map_m2_direct(const TensorView3DDesc& desc);

    // --- Pointer / buffer utilities ---

    bool is_pointer_aligned(const void* ptr, std::size_t alignment);
    std::size_t get_host_ptr_alignment(ggml_backend_t backend, ggml_backend_dev_t dev);
    bool prefers_device_local_cache(ggml_backend_dev_t dev);
    bool can_use_host_ptr_buffer(ggml_backend_t backend, ggml_backend_dev_t dev, const void* ptr, std::size_t size);
    bool host_ptr_buffer_capable(ggml_backend_t backend, ggml_backend_dev_t dev, const void* ptr, std::size_t size);
    // Returns true when a cached backend buffer was actually freed. Callers that
    // must invalidate downstream state keyed on that buffer use the result to skip
    // the work when the pointer had no device copy to begin with.
    bool invalidate_cached_buffer(void* data);

    // The device copies an entry point has bound but not yet written. try_get_cacheable_tensor_buffer (and
    // try_bind_cached_tensor over it) publishes a new device copy, marked initialised, BEFORE any byte reaches it
    // (out_needs_upload): a later bind of the same host bytes is a cache hit that uploads nothing. An entry point that
    // queues its uploads for after the graph is allocated, and then returns early (a failed compute allocation, an
    // unsupported op, an exception), would leave those copies holding uninitialised device memory that every later
    // graph reads as the weights: measured on MiniMax-H3, one request that failed for VRAM turned every later picture
    // of the same server into noise. Such an entry point records each key it must still fill (`add`) and calls
    // `commit` once the uploads are written; on any other way out the destructor invalidates them, so the next bind
    // allocates and uploads afresh.
    class PendingDeviceCopies
    {
    public:
        PendingDeviceCopies() = default;
        PendingDeviceCopies(const PendingDeviceCopies&) = delete;
        PendingDeviceCopies& operator=(const PendingDeviceCopies&) = delete;
        ~PendingDeviceCopies() { abandon(); }

        void add(const void* key) { if (key != nullptr) keys_.push_back(const_cast<void*>(key)); }
        // The uploads are written: the copies hold the weights from here on.
        void commit() noexcept { keys_.clear(); }
        std::size_t size() const noexcept { return keys_.size(); }
        // Drop every copy still unwritten (the destructor does this on an early return or an exception).
        void abandon() noexcept
        {
            for (void* key : keys_)
            {
                try { invalidate_cached_buffer(key); }
                catch (...) {}
            }
            keys_.clear();
        }

    private:
        std::vector<void*> keys_;
    };

    // The cached-buffer epoch (ggml_ops_core.cpp): it moves when a path frees or replaces a cached device/host-pointer
    // buffer that a persisted graph holds (key registered through PersistedBindings), or on a bulk clear (key null).
    std::uint64_t cached_buffer_epoch();
    void note_cached_buffer_released(const void* key);
    void persisted_key_hold(const void* key);
    void persisted_key_drop(const void* key);

    // A persisted graph's cached bindings: keep() registers the cache keys the graph was bound to and records the
    // epoch; still_bound() is false once any registered key's buffer was freed or replaced since, and the graph must be
    // rebuilt instead of replayed (a replay would run over released device memory).
    struct PersistedBindings
    {
        std::vector<const void*> keys;
        std::uint64_t epoch = 0;
        bool held = false;

        void keep(const std::vector<const void*>& bound)
        {
            release();
            keys = bound;
            for (const void* k : keys) persisted_key_hold(k);
            held = true;
            epoch = cached_buffer_epoch();
        }
        void release()
        {
            if (held)
                for (const void* k : keys) persisted_key_drop(k);
            keys.clear();
            held = false;
        }
        bool still_bound() const { return held && epoch == cached_buffer_epoch(); }
    };
    // The host memory one owner releases (TSGgml_ReleaseHostRanges): a model's GGUF mappings, its memory pool's blocks,
    // buffers it allocated. Spans [begin, end), sorted and merged, so contains() is a binary search.
    struct HostRanges
    {
        std::vector<std::pair<std::uintptr_t, std::uintptr_t>> spans;

        void add(const void* base, std::uint64_t length)
        {
            if (base == nullptr || length == 0) return;
            const auto b = reinterpret_cast<std::uintptr_t>(base);
            spans.emplace_back(b, b + static_cast<std::uintptr_t>(length));
        }
        void seal()
        {
            std::sort(spans.begin(), spans.end());
            std::vector<std::pair<std::uintptr_t, std::uintptr_t>> merged;
            for (const auto& s : spans)
                if (!merged.empty() && s.first <= merged.back().second) merged.back().second = std::max(merged.back().second, s.second);
                else merged.push_back(s);
            spans.swap(merged);
        }
        bool contains(const void* p) const
        {
            if (p == nullptr || spans.empty()) return false;
            const auto a = reinterpret_cast<std::uintptr_t>(p);
            auto it = std::upper_bound(spans.begin(), spans.end(), std::make_pair(a, UINTPTR_MAX));
            return it != spans.begin() && a < std::prev(it)->second;
        }
    };
    // Per-module halves of TSGgml_ReleaseHostRanges: drop what each keeps keyed inside the ranges.
    void moe_hot_tier_drop_ranges(const HostRanges& ranges);

    // allow_unified_weight: when true the prefers_device_local_cache gate is
    // bypassed and only raw capability (host_ptr_buffer_capable) is required.
    // Set by the read-only-weight path on unified-memory Metal so weights are
    // wrapped zero-copy instead of duplicated into a device-local copy.
    bool try_get_host_ptr_buffer(
        ggml_backend_t backend, ggml_backend_dev_t dev,
        void* data, std::size_t bytes, bool cacheable,
        ggml_backend_buffer_t& out_buffer,
        bool allow_unified_weight = false);

    // THE KEY, AND THE CALLER'S DUTY. A cached device copy (and its initialised
    // flag and bound address) is keyed by the address of the host bytes and their
    // size, nothing else: no content check, no owner, no generation. It outlives
    // the call or graph that made it, until TSGgml_InvalidateHostBuffer(data)
    // (managed: IGraphExecutor.Invalidate, GgmlBasicOps.InvalidateHostBuffer) or a
    // whole-cache clear drops it. So whoever frees, re-pins or rewrites host bytes
    // that were bound here invalidates them first. Otherwise the next bytes of
    // the same size at that address bind the old copy and compute with the old
    // values, and nothing reports it. Such bytes can be a managed array pinned
    // again at a reused address, a recycled GgmlMemoryPool block, or a reused
    // native allocation. A model's own weights are freed by its dispose, which
    // clears the whole cache (ModelBase.Dispose). The owners that free weights or
    // LoRA factors while a model lives invalidate them first: NetworkWeights.Release,
    // the MiniMax-H3 and MiniMax-H3-Image LoRA sets and the H3-Image denoiser.
    bool try_get_cacheable_tensor_buffer(
        ggml_backend_t backend, ggml_backend_dev_t dev,
        ggml_tensor* tensor, void* data, std::size_t bytes,
        ggml_backend_buffer_t& out_buffer, void*& out_addr, bool& out_needs_upload,
        enum ggml_backend_buffer_usage usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Bind `tensor` to the cached device buffer for `data`, doing the lookup and
    // the attach in one step. Returns false when there is no usable cached
    // buffer (the caller falls back to a host-pointer wrap or an upload).
    //
    // The reason this exists rather than callers pairing
    // try_get_cacheable_tensor_buffer with ggml_backend_tensor_alloc: the second
    // half of that pair runs the backend's init_tensor every time, and for a
    // quantized weight ggml-cuda's init_tensor issues a cudaMemset to zero the
    // block padding. A whole-model prefill graph binds ~600 weights per call, so
    // that was ~600 memsets per prefill (7.5 ms on a 30-layer Gemma 4 — half the
    // gap to llama.cpp at 512 tokens) re-zeroing padding that has been zero since
    // the weight was first uploaded. The cache entry remembers that it has been
    // initialized, and repeat binds attach directly. The flag lives in the entry,
    // so freeing/evicting the buffer clears it with the rest.
    bool try_bind_cached_tensor(
        ggml_backend_t backend, ggml_backend_dev_t dev,
        ggml_tensor* tensor, void* data, std::size_t bytes, bool& out_needs_upload,
        enum ggml_backend_buffer_usage usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    void prefault_host_ranges(void* base, const std::int64_t* offsets, const std::int64_t* lengths, int count);
    bool sync_cached_buffer_to_host(void* data, std::size_t bytes);

    // --- Tensor binding creation ---

    TensorBinding create_standard_binding(ggml_context* ctx, const TensorView2DDesc& desc);
    TensorBinding create_standard_binding(ggml_context* ctx, const TensorView3DDesc& desc);
    TensorBinding create_standard_binding(ggml_context* ctx, const TensorView4DDesc& desc);
    TensorBinding create_contiguous_binding(ggml_context* ctx, const ContiguousTensorDesc& desc);
    TensorBinding create_direct_m2_binding(ggml_context* ctx, const TensorView2DDesc& desc);
    TensorBinding create_direct_m2_binding(ggml_context* ctx, const TensorView3DDesc& desc);

    std::vector<float> pack_m2(const TensorView2DDesc& desc);
    std::vector<float> pack_m2(const TensorView3DDesc& desc);
    std::vector<float> pack_standard(const TensorView2DDesc& desc);
    std::vector<float> pack_standard(const TensorView3DDesc& desc);

    TensorBinding create_packed_m2_binding(ggml_context* ctx, const TensorView2DDesc& desc, std::vector<float>& packed);
    TensorBinding create_packed_m2_binding(ggml_context* ctx, const TensorView3DDesc& desc, std::vector<float>& packed);
    TensorBinding create_packed_standard_binding(ggml_context* ctx, const TensorView2DDesc& desc, std::vector<float>& packed);
    TensorBinding create_packed_standard_binding(ggml_context* ctx, const TensorView3DDesc& desc, std::vector<float>& packed);

    void upload_binding(const TensorBinding& binding, const void* data, std::size_t size);

    // Map a preloaded weight's opaque cache key back to the host bytes it stands
    // for. Uploading straight from a cache key would dereference a GCHandle;
    // every upload path that may be handed one must go through this first.
    const void* resolve_upload_source(const void* data);

    // --- Zero-copy host-pointer bindings ---

    bool create_binding_from_host_ptr_2d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView2DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer);

    bool create_binding_from_host_ptr_direct_m2_2d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView2DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer);

    bool create_binding_from_host_ptr_3d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView3DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer);

    bool create_binding_from_host_ptr_direct_m2_3d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView3DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer);

    bool create_binding_from_host_ptr_4d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView4DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer);

    bool create_binding_from_host_ptr_contiguous(
        ggml_context* ctx, ggml_backend_t backend, const ContiguousTensorDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer);

    // --- Shape queries ---

    inline bool same_shape(const TensorView4DDesc& lhs, const TensorView4DDesc& rhs)
    {
        return lhs.ne0 == rhs.ne0 && lhs.ne1 == rhs.ne1 &&
            lhs.ne2 == rhs.ne2 && lhs.ne3 == rhs.ne3;
    }

    inline bool same_shape_with_last_dim_reduced(const TensorView4DDesc& result, const TensorView4DDesc& src)
    {
        return result.ne0 == 1 && result.ne1 == src.ne1 &&
            result.ne2 == src.ne2 && result.ne3 == src.ne3;
    }

    inline bool can_repeat(const TensorView4DDesc& repeated, const TensorView4DDesc& target)
    {
        return (target.ne0 % repeated.ne0) == 0 &&
            (target.ne1 % repeated.ne1) == 0 &&
            (target.ne2 % repeated.ne2) == 0 &&
            (target.ne3 % repeated.ne3) == 0;
    }

    inline bool is_vector_like(const TensorView4DDesc& desc, std::int64_t width)
    {
        return desc.ne0 == width && desc.ne1 == 1 && desc.ne2 == 1 && desc.ne3 == 1;
    }

    inline std::int64_t flat_row_count(const TensorView4DDesc& desc)
    {
        return static_cast<std::int64_t>(desc.ne1) * desc.ne2 * desc.ne3;
    }

    // --- Small binding helpers ---

    inline TensorBinding create_scalar_binding(ggml_context* ctx)
    {
        ggml_tensor* tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        return { tensor, tensor, sizeof(float) };
    }

    inline TensorBinding create_matrix_binding(ggml_context* ctx, std::int64_t cols, std::int64_t rows)
    {
        ggml_tensor* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        return { tensor, tensor, static_cast<std::size_t>(cols * rows * static_cast<std::int64_t>(sizeof(float))) };
    }

    // --- Tensor reshape helpers ---

    inline ggml_tensor* flatten_to_rows(ggml_context* ctx, ggml_tensor* tensor, std::int64_t cols, std::int64_t rows)
    {
        return ggml_reshape_2d(ctx, tensor, cols, rows);
    }

    ggml_tensor* sum_rows_to_feature_vector(ggml_context* ctx, ggml_tensor* tensor);

    // --- Op-code dispatch helpers ---

    ggml_tensor* make_unary_tensor(ggml_context* ctx, UnaryOpCode op, ggml_tensor* src);
    ggml_tensor* make_fused_act_mul_tensor(ggml_context* ctx, FusedActMulOpCode op, ggml_tensor* a, ggml_tensor* b);
    ggml_tensor* make_binary_tensor(ggml_context* ctx, BinaryTensorOpCode op, ggml_tensor* lhs, ggml_tensor* rhs);
    ggml_tensor* make_norm_tensor(ggml_context* ctx, NormOpCode op, ggml_tensor* src, float eps);
    ggml_tensor* make_reduction_tensor(ggml_context* ctx, ReductionOpCode op, ggml_tensor* src);

    // --- Cross-entropy label buffer ---

    bool build_cross_entropy_label_buffer(
        std::vector<float>& labels,
        const ContiguousTensorDesc& target_indices_desc,
        std::int64_t rows, std::int64_t cols, float label_smooth);

} // namespace tsg
