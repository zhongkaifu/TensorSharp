// MoE FFN prefill kernel using ggml_mul_mat_id.
//
// This kernel collapses an entire MoE FFN forward pass — gate + up projections,
// SwiGLU activation, down projection, expert weighting, and per-token expert
// aggregation — into ONE GGML graph dispatch per layer per ubatch, regardless
// of how many experts are active.
//
// llama.cpp's `build_moe_ffn` is the reference: it builds the same graph using
// 2-3 `ggml_mul_mat_id` ops per layer (one for gate_up, one for down, plus an
// optional split when gate_up is fused). TensorSharp's previous MoE prefill
// path issued ~3 GGML graph submissions per active expert per layer (~3000+
// dispatches per pp2048 forward on GPT-OSS). This kernel collapses that to
// O(1) dispatches per layer.
//
// Three activation modes are supported:
//   - SwiGLU split: out = silu(gate) * up         (Qwen35, generic MoE)
//   - SwiGLU OAI : out = clamp_silu(gate, alpha)  (GPT-OSS specific variant)
//                  * (clamp(up, ±limit) + 1)
//   - GEGLU split: out = gelu(gate) * up          (Gemma 4 MoE; tanh-approx
//                                                  GELU matching llama.cpp's
//                                                  GGML_GLU_OP_GEGLU)
//   - ReLU squared: out = relu(up)^2              (Nemotron-H MoE)
//
// Two weight layouts are supported:
//   - Fused gate_up: gate weight has ne1 = 2*n_ff, up_data is null.
//   - Separate gate / up: each has ne1 = n_ff, up_data is non-null.
//
// All quantized weights are passed as a single contiguous block with a base
// pointer + total bytes. The expected layout is the per-expert quantized data
// stacked along the expert dimension (matching the original GGUF on-disk layout
// for `_exps.weight` tensors), so for mmap'd models there is zero extra copy
// cost — the C# layer simply passes the base pointer of expert 0.

#include "ggml_ops_internal.h"
#include "ggml_ops_moe_stream_memory.h"
#include "dsv41_engram_io.h"
#if defined(TSG_GGML_USE_METAL)
#include "tsm/tsm_moe.h"
#endif
extern "C" int TSGgml_MoeOffloadCounters(long long* out, int capacity);

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
// ggml_graph_view: host_moe_execute_segments runs [i0, i1) slices of an
// already-built whole-model decode graph, pausing at each offloaded layer for
// the host expert matmul. Same internal API the tensor-parallel executor uses.
#include "ggml-impl.h"

#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <map>
#include <atomic>
#include <ctime>
#include <unordered_set>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

#ifdef __linux__
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace tsg;

namespace tsg
{
    int available_cpu_parallelism()
    {
        const unsigned hw = std::thread::hardware_concurrency();
        int n = hw > 0 ? static_cast<int>(hw) : 1;

#ifdef __linux__
        // Affinity mask: taskset / cpuset cgroups pin the process to a subset.
        {
            cpu_set_t set;
            CPU_ZERO(&set);
            if (sched_getaffinity(0, sizeof(set), &set) == 0)
            {
                const int c = CPU_COUNT(&set);
                if (c > 0 && c < n)
                    n = c;
            }
        }

        // CFS bandwidth quota: the count the scheduler will actually let run
        // concurrently, which is what a spinning worker pool must not exceed.
        long quota = -1;
        long period = 0;
        if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r"))   // cgroup v2
        {
            char q[64] = { 0 };
            long p = 0;
            if (std::fscanf(f, "%63s %ld", q, &p) == 2 && std::strcmp(q, "max") != 0)
            {
                quota = std::atol(q);
                period = p;
            }
            std::fclose(f);
        }
        if (quota <= 0)                                            // cgroup v1
        {
            if (FILE* f = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r"))
            {
                if (std::fscanf(f, "%ld", &quota) != 1) quota = -1;
                std::fclose(f);
            }
            if (FILE* f = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r"))
            {
                if (std::fscanf(f, "%ld", &period) != 1) period = 0;
                std::fclose(f);
            }
        }
        if (quota > 0 && period > 0)
        {
            // Floor: a fractional CPU cannot carry a spinning worker, it can
            // only make every other worker wait for it at the next barrier.
            int c = static_cast<int>(quota / period);
            if (c < 1) c = 1;
            if (c < n) n = c;
        }
#endif

        return n < 1 ? 1 : n;
    }
}

namespace
{
        // ------------------------------------------------------------------
        // MoE CPU offload (llama.cpp's --n-cpu-moe / --cpu-moe equivalent)
        // ------------------------------------------------------------------
        // A dedicated, persistent ggml CPU backend used to run the routed-expert
        // FFN of layers the caller asked to keep in system RAM. It is separate
        // from g_backend (which stays on the accelerator for everything else)
        // and from the CPU backend ggml_ops_core may create when the *whole*
        // model runs on the CPU.
        //
        // Persisting it matters: ggml_backend_cpu_init allocates a thread pool,
        // and the offload path is entered once per offloaded layer per forward
        // (~32x per token for a --n-cpu-moe 32 run), so a per-call init would
        // dominate the very cost this feature exists to pay down.
        std::mutex g_moe_cpu_backend_mutex;
        ggml_backend_t g_moe_cpu_backend = nullptr;
        ggml_threadpool_t g_moe_cpu_threadpool = nullptr;

        // ONE host MoE runs at a time. The backend is a singleton with a shared
        // work buffer and a shared thread pool, so two callers computing on it
        // concurrently corrupt each other — which is exactly what a tensor-
        // parallel MoE layer does: RunPerRank drives every rank at once, and
        // with the experts offloaded each rank asks this backend for its slice.
        // (It crashed in the GPT-OSS expert-parallel path; every other caller
        // was single-threaded by luck rather than by design.) Serializing costs
        // nothing real: the pool already owns every core it is allowed to use.
        std::mutex g_moe_cpu_compute_mutex;

        // Spark's post-expert RMSNorm graph has large token x expert
        // intermediates. Opt in to retaining one CPU arena across layers and
        // chunks, independently of the accelerator's per-rank allocators. The
        // native process environment is latched when this library is loaded;
        // changing .NET's environment after load does not enable this path.
        const bool g_spark_reuse_cpu_moe_scratch = []() {
            const char* value = std::getenv("TS_MUSE_SPARK_REUSE_CPU_MOE_SCRATCH");
            return value != nullptr && std::strcmp(value, "1") == 0;
        }();
        ggml_gallocr_t g_spark_cpu_moe_gallocr = nullptr;
        bool g_spark_cpu_moe_arena_logged = false;
        std::uint64_t g_spark_cpu_moe_reused_calls = 0;

        // Caller holds g_moe_cpu_compute_mutex. No ggml_context or caller-owned
        // weight/activation buffers are retained; only scratch storage/plans.
        bool alloc_spark_cpu_moe_scratch(ggml_backend_t cpu, ggml_cgraph* graph)
        {
            if (g_spark_cpu_moe_gallocr == nullptr)
                g_spark_cpu_moe_gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
            if (g_spark_cpu_moe_gallocr != nullptr &&
                ggml_gallocr_alloc_graph(g_spark_cpu_moe_gallocr, graph))
                return true;
            // Upstream alloc_graph fails during reserve, before binding graph
            // tensors. Discard the failed arena and let this graph use the
            // existing fresh-allocation path; host wrappers remain untouched.
            if (g_spark_cpu_moe_gallocr != nullptr)
                ggml_gallocr_free(g_spark_cpu_moe_gallocr);
            g_spark_cpu_moe_gallocr = nullptr;
            return false;
        }

        // Set by TSGgml_SetHostMoeThreads (the --cpu-moe-threads flag). It
        // cannot travel through TS_CPU_MOE_THREADS alone: .NET's
        // Environment.SetEnvironmentVariable writes only the managed
        // environment on Linux, so std::getenv here never sees it and the flag
        // silently did nothing.
        std::atomic<int> g_moe_cpu_threads_override{ 0 };

        int moe_cpu_thread_count()
        {
            const int forced = g_moe_cpu_threads_override.load(std::memory_order_relaxed);
            if (forced > 0)
                return forced;
            if (const char* e = std::getenv("TS_CPU_MOE_THREADS"))
            {
                const int n = std::atoi(e);
                if (n > 0)
                    return n;
            }
            // available_cpu_parallelism, not hardware_concurrency: on a
            // cgroup-limited host the two differ by 4x and a pool sized to the
            // latter spends its life waiting at barriers (see the header).
            const int avail = available_cpu_parallelism();
            // Leave the REST OF THE PROCESS room, not just one core. The old
            // avail-1 assumed a single other busy thread; a hosted run has a GPU
            // submission thread per rank plus Kestrel and the scheduler, and
            // .NET sizes its own pool from the machine's CPU count rather than
            // the cgroup quota. Sized to the quota, the MoE pool then leaves the
            // scheduler nowhere to run those threads and every barrier waits out
            // whole timeslices.
            //
            // Measured, gemma-4-26B-A4B --tp 2 --cpu-moe on a 95-CPU quota
            // (TensorSharp.Server, 128-token generation): 71 threads 8.2 tok/s,
            // 64 threads 20.7, 56 threads 21.2 — a cliff, not a slope. The CLI,
            // which has far fewer background threads, is FLAT from 16 to 94
            // (prefill 49-62 tok/s), so the pool gains nothing above ~32 anyway
            // and capping it costs ~3% there while removing a 3x hazard.
            //
            // Small hosts keep almost everything: there the pool IS the machine
            // and the background threads are few. --cpu-moe-threads overrides.
            if (avail <= 2) return 1;
            if (avail <= 8) return avail - 1;

            // ABSOLUTE CAP, independent of how many CPUs the host has. An
            // offloaded layer at decode is ONE token wide: a few MB of expert
            // rows read from RAM and a handful of ggml ops. That is memory-bound
            // work with a barrier after every op, so past a few dozen workers
            // each extra thread adds a barrier participant and buys no
            // bandwidth — and once the pool spans both sockets of a 2-socket
            // machine it starts costing cross-socket traffic as well.
            //
            // Measured on a 2x Xeon 6952P (192 cores / 384 threads, 6 NUMA
            // nodes), gemma-4-26B-A4B --cpu-moe, ms of host matmul per 30
            // offloaded layers (lower is better):
            //
            //   threads |  8  | 16 |  32  |  64  | 96 | 192
            //   ms      | 45  | 35 | 17.6 | 17.3 | 26 | 120
            //
            // The old `avail / 2` rule picks 192 on that host and pays 7x. It
            // only looked safe because every box tested before had a cgroup
            // quota that clamped it into the flat part of the curve.
            const int n = avail / 2;
            return n > 64 ? 64 : n;
        }

        // Build (or rebuild) the pool the host MoE runs on. Owned here rather
        // than left to ggml's per-call default because of `poll`.
        //
        // ggml's default worker pool SPINS at every barrier. That is a good
        // trade when the process owns the machine, and a cliff when it does not:
        // this backend shares its cgroup quota with the accelerator submission
        // threads and, in TensorSharp.Server, with Kestrel and the scheduler. A
        // pool sized to the quota then leaves the scheduler no room to run those
        // threads, so every barrier waits out whole timeslices. Measured on the
        // 26B MoE at --tp 2 --cpu-moe: 7.0 tok/s spinning at the quota-sized
        // default against 19.8 with a pool that leaves headroom. poll = 0 makes
        // the workers block on a condvar instead, so oversubscription now costs
        // a wake-up rather than collapsing.
        void rebuild_moe_cpu_threadpool_locked()
        {
            if (g_moe_cpu_backend == nullptr)
                return;
            ggml_threadpool_params tpp = ggml_threadpool_params_default(moe_cpu_thread_count());
            tpp.poll = 0;
            ggml_threadpool_t pool = ggml_threadpool_new(&tpp);
            if (pool == nullptr)
            {
                // Fall back to ggml's own pool; the thread count still applies.
                ggml_backend_cpu_set_n_threads(g_moe_cpu_backend, moe_cpu_thread_count());
                return;
            }
            ggml_backend_cpu_set_threadpool(g_moe_cpu_backend, pool);
            ggml_backend_cpu_set_n_threads(g_moe_cpu_backend, moe_cpu_thread_count());
            if (g_moe_cpu_threadpool != nullptr)
                ggml_threadpool_free(g_moe_cpu_threadpool);
            g_moe_cpu_threadpool = pool;
        }

        ggml_backend_t moe_cpu_backend()
        {
            std::lock_guard<std::mutex> lock(g_moe_cpu_backend_mutex);
            if (g_moe_cpu_backend == nullptr)
            {
                g_moe_cpu_backend = ggml_backend_cpu_init();
                rebuild_moe_cpu_threadpool_locked();
            }
            return g_moe_cpu_backend;
        }

        // Bind a read-only weight tensor to its host data via the cacheable buffer
        // path when possible (so subsequent calls hit the cached backend buffer),
        // otherwise via the host-pointer mapped buffer (zero-copy on Metal /
        // unified memory), otherwise fall back to a pending CPU upload after the
        // backend buffer is allocated.
        struct WeightUploadInfo
        {
            ggml_tensor* tensor = nullptr;
            void* host_data = nullptr;
            std::size_t bytes = 0;
            bool needs_upload = false;
        };

        bool bind_readonly_weight_3d(
            ggml_context* ctx,
            ggml_backend_t backend,
            ggml_backend_dev_t dev,
            void* host_data,
            std::size_t bytes,
            ggml_tensor* tensor,
            std::vector<WeightUploadInfo>& uploads,
            std::vector<BufferHandle>& ephem_buffers,
            bool stream_only = false,
            PendingDeviceCopies* pending = nullptr)
        {
            if (tensor == nullptr || host_data == nullptr || bytes == 0)
                return false;

            // MoE CPU offload, large-batch path: the caller wants these experts
            // computed on the accelerator but NOT resident there. Both binding
            // shortcuts below would defeat that -- the cacheable buffer keeps a
            // permanent per-tensor VRAM copy (offload would save nothing), and
            // the host-pointer buffer makes the kernel read the experts over the
            // bus element-by-element instead of as one bulk upload. Go straight
            // to the deferred upload, which lands in the REUSED graph buffer and
            // is therefore bounded by the largest single layer, not the model.
            if (stream_only)
            {
                uploads.push_back({tensor, host_data, bytes, true});
                return true;
            }

            if (dev != nullptr && bytes >= 4096)
            {
                ggml_backend_buffer_t buf = nullptr;
                void* addr = nullptr;
                bool needs_upload = false;
                if (try_get_cacheable_tensor_buffer(backend, dev, tensor, host_data, bytes, buf, addr, needs_upload))
                {
                    if (ggml_backend_tensor_alloc(buf, tensor, addr) == GGML_STATUS_SUCCESS)
                    {
                        if (needs_upload)
                        {
                            uploads.push_back({tensor, host_data, bytes, true});
                            if (pending != nullptr) pending->add(host_data);
                        }
                        return true;
                    }
                    invalidate_cached_buffer(host_data);
                }
            }

            if (bytes >= 4096)
            {
                ggml_backend_buffer_t buf = nullptr;
                if (try_get_host_ptr_buffer(backend, dev, host_data, bytes, false, buf))
                {
                    ephem_buffers.emplace_back(buf);
                    if (ggml_backend_tensor_alloc(buf, tensor, host_data) == GGML_STATUS_SUCCESS)
                    {
                        return true;
                    }
                }
            }

            // Fall back to deferred upload after backend buffer allocation.
            uploads.push_back({tensor, host_data, bytes, true});
            return true;
        }

        // Build the chain of adds that aggregates the per-expert outputs along
        // the n_used dimension. Equivalent to:
        //   for u = 0..n_used-1: out += weighted[:, u, :]
        // but expressed as a chain of ggml_add over views so the scheduler can
        // see it as a single graph.
        ggml_tensor* build_expert_aggregation(
            ggml_context* ctx,
            ggml_tensor* weighted,
            int hidden_dim,
            int n_used,
            int seq_len)
        {
            std::vector<ggml_tensor*> views(n_used);
            for (int u = 0; u < n_used; ++u)
            {
                views[u] = ggml_view_2d(
                    ctx,
                    weighted,
                    static_cast<std::int64_t>(hidden_dim),
                    static_cast<std::int64_t>(seq_len),
                    weighted->nb[2],
                    static_cast<std::size_t>(u) * weighted->nb[1]);
                if (views[u] == nullptr)
                    return nullptr;
            }
            ggml_tensor* acc = views[0];
            for (int u = 1; u < n_used; ++u)
            {
                acc = ggml_add(ctx, acc, views[u]);
                if (acc == nullptr)
                    return nullptr;
            }
            return acc;
        }

        // Activation modes for the fused MoE prefill kernel.
        enum MoEActivation : int
        {
            MOE_ACT_SWIGLU_SPLIT = 0, // silu(gate) * up
            MOE_ACT_SWIGLU_OAI   = 1, // gpt-oss clamped variant
            MOE_ACT_GEGLU_SPLIT  = 2, // gelu(gate) * up   (Gemma 4 MoE)
            MOE_ACT_RELU_SQUARED = 3, // relu(up)^2        (Nemotron-H MoE)
        };

    // Parameter bag for the unified MoE FFN graph builder. The two public
    // entry points (the original `MoEFFNPrefill` writing to `hidden_out` and
    // the Gemma 4 residual-fused variant writing through
    // `residual_in_out += rms_norm(moe_out, post_norm_w)`) only differ in the
    // graph node sequence after the per-expert aggregation, so the body is
    // shared and parameterised through this struct.
    struct MoEFFNGraphParams
    {
        // Common inputs
        float* hidden_in = nullptr;
        int seq_len = 0;
        int hidden_dim = 0;
        int n_ff = 0;
        int num_experts = 0;
        int n_used = 0;
        const std::int32_t* selected_experts = nullptr;
        const float* routing_weights = nullptr;

        void* gate_data = nullptr;
        int gate_type = 0;
        std::int64_t gate_ne0 = 0;
        std::int64_t gate_ne1 = 0;
        std::int64_t gate_total_bytes = 0;

        void* up_data = nullptr;
        int up_type = 0;
        std::int64_t up_ne0 = 0;
        std::int64_t up_ne1 = 0;
        std::int64_t up_total_bytes = 0;

        void* down_data = nullptr;
        int down_type = 0;
        std::int64_t down_ne0 = 0;
        std::int64_t down_ne1 = 0;
        std::int64_t down_total_bytes = 0;

        const float* gate_bias = nullptr;
        const float* up_bias = nullptr;
        const float* down_bias = nullptr;
        std::array<const float*, 3> expert_scales{};

        // Optional f32 [seq_len, n_used] multiplier on the single expert projection of
        // the ReLU-squared activation, applied to the matmul output BEFORE the
        // activation (and before any bias). A quantized projection whose true weight
        // is (blocks x scale) - NVFP4's scale2 - needs its scale here: relu^2(s*z) is
        // s^2*relu^2(z), so deferring s into the routing weights squares a value 1/s
        // too large, which overflows the activation's quantized copy for s ~1e-5.
        // Per ROUTE rather than per expert so a caller can give a route it
        // neutralises (weight 0) the scale of the expert it points that route at.
        const float* route_up_scales = nullptr;

        // Muse Spark normalizes each scaled expert output before routing/sum.
        // This is not the post-aggregation norm used by Gemma's residual path.
        const float* post_expert_norm = nullptr;
        float post_expert_norm_eps = 1e-8f;

        int activation_type = 0;
        float oai_alpha = 1.702f;
        float oai_limit = 7.0f;
        // MOE_ACT_SWIGLU_SPLIT only: > 0 clamps the gate to (-inf, limit] and the up product to [-limit, limit] before
        // silu(gate) * up (DeepSeek V4.1's experts; HostMoeSegment::swiglu_limit).
        float swiglu_limit = 0.0f;

        // Output mode A: write moe_out to a dedicated buffer (no residual fold).
        // Used by the standalone TSGgml_MoEFFNPrefillSwiGLUQuantF32.
        float* hidden_out = nullptr;

        // Output mode B (Gemma 4 residual variant): the kernel computes
        //   residual_in_out += rms_norm(moe_out, eps) * post_norm_w
        // entirely on-device. Both pointers must be non-null and post_norm_w
        // must point to a hidden_dim-element F32 weight vector. eps is the
        // RMSNorm epsilon (ModelConfig.Eps in C#).
        float* residual_in_out = nullptr;
        const float* post_norm_w = nullptr;
        float post_norm_eps = 1e-6f;

        // MoE CPU offload: run this layer's expert matmuls on the host ggml CPU
        // backend, reading the stacked expert weights zero-copy out of the GGUF
        // mmap instead of uploading them to the accelerator. Set per layer by
        // the caller from MoeCpuOffloadConfig.IsLayerOnCpu(layer).
        bool run_on_cpu = false;

        // Whether run_on_cpu may be satisfied by streaming the experts to the
        // accelerator for one graph instead of computing them on the host (see
        // moe_offload_stream_batch_threshold). Cleared by tensor parallelism,
        // where the offloaded layer is deliberately evaluated once on the host
        // over the UNSHARDED expert stack and the ranks differ only in where
        // the single result lands (HostMoeSegment::tp_reduced).
        bool allow_device_stream = true;
        // The FP4 types (TSG_Q8_ACTIVATIONS_* bits) whose expert products keep 8-bit activations.
        int q8_fp4_activations = 0;

        // A tiered prompt span's cold routes offered to the stream (prompt_cold_span_impl): set, only the whole stream - its
        // memory plan fits now and the stacks are page-locked - computes them. Anything else computes nothing, returns 0 with
        // no error and stores why (kStreamDeclined*); the plan's reading, the page-locking time and the bytes streamed land
        // in the others when they are set.
        int* stream_declined = nullptr;
        MoeStreamMemoryPlan* stream_plan = nullptr;
        double* stream_pin_ms = nullptr;
        std::size_t* stream_bytes = nullptr;
        // With stream_declined: once the plan fits and the stacks are locked, return 1 with nothing uploaded or computed (the
        // load-time locking, TSGgml_MoeTierStreamPrelock).
        bool stream_lock_only = false;
        // With stream_declined: device bytes the runtime will still allocate beside the stream (the step graphs, the caches'
        // growth), taken from the free bytes the plan reads before it fits: the load-time locking plans against the room the
        // serving allocations leave, not the room the load sees.
        std::size_t stream_reserve = 0;
    };

    // Why a stream offered a tiered prompt span's cold routes did not take them (MoEFFNGraphParams::stream_declined).
    constexpr int kStreamDeclinedNotStreamed = 1;   // the span would not stream (no accelerator, under the threshold)
    constexpr int kStreamDeclinedNoRoom = 2;        // its memory plan finds no room, or the device refused the graph
    constexpr int kStreamDeclinedNotPinned = 3;     // the stacks could not be page-locked

    // MoE CPU offload: the batch size at or above which an offloaded layer is
    // computed on the accelerator with its experts streamed in for that one
    // graph, rather than on the host.
    //
    // Offload exists to keep the experts OUT of VRAM, and at decode (one token)
    // the host is the right answer: the matmul is tiny and streaming hundreds of
    // MB per layer per token would be absurd. Prefill inverts that -- the upload
    // is a FIXED cost per layer that the whole batch amortizes, and the
    // arithmetic is what the GPU is for. llama.cpp makes the same trade in its
    // scheduler (ggml_backend_sched_backend_id_from_cur ->
    // ggml_backend_cuda_device_offload_op), which is the entire reason its
    // prefill with -ncmoe stays 4-8x ahead of a host-only seam.
    //
    // The crossover is where (expert bytes / PCIe bandwidth) meets
    // (batch * per-token host matmul). Measured on gemma-4-26B-A4B --cpu-moe,
    // RTX 3080 Laptop + i7-11800H (12.1 GiB of experts, ~8 GB/s pageable H2D,
    // best of 3, prefill ms, lower is better):
    //
    //   batch |  32  |  64  | 128  | 256
    //   host  |  580 | 1081 | 2309 | 4266
    //   strm  | 1857 | 1234 | 1254 | 1329
    //
    // i.e. streaming LOSES 3.2x at 32 and 1.1x at 64, then wins 1.8x at 128 and
    // 3.2x at 256. llama.cpp's own constant here is 32, which on this box is on
    // the wrong side of its own crossover; 128 sits just past it with margin and
    // still catches every real prefill (chunked at ubatch 256/512) while leaving
    // small block-decode batches -- DiffusionGemma's denoising blocks -- on the
    // host where they belong.
    //
    // 0 disables the device path (TS_HOST_MOE_DEVICE_MIN_BATCH=0), restoring
    // host-only offload.
    int moe_offload_stream_batch_threshold()
    {
        static const int s_threshold = []() {
            if (const char* e = std::getenv("TS_HOST_MOE_DEVICE_MIN_BATCH"))
            {
                const int n = std::atoi(e);
                if (n >= 0)
                    return n;
            }
            return 128;
        }();
        // Experts read explicitly (pread into the staging tensor) stream several
        // times faster than faulted-in mappings, so streaming pays off sooner:
        // from just past the width a tiered layer still splits on the host.
        if (std::getenv("TS_HOST_MOE_DEVICE_MIN_BATCH") == nullptr && host_expert_io_active())
            return std::min(s_threshold, kHostMoeHotTierMaxRows + 1);
        return s_threshold;
    }

    // ------------------------------------------------------------------
    // Streamed-expert upload (MoE CPU offload, prefill-sized batches)
    // ------------------------------------------------------------------
    // An offloaded layer above the batch threshold is computed on the
    // accelerator with its experts pushed over the bus for that one graph. Two
    // things decide how long that push takes, and both are handled here:
    //
    //  1. WHICH BYTES. Only the experts this batch actually routes to are
    //     needed. llama.cpp's scheduler does the same (ggml-backend.cpp builds
    //     a used-expert bitset from the ids tensor and copies consecutive runs);
    //     the saving is large at the small batches speculative verification and
    //     lightly-loaded serving produce, and nil at 512 tokens where every
    //     expert is drawn at least once. A trailing pad matches llama.cpp's:
    //     MMQ reads a tile past the last row it needs, and whatever the reused
    //     graph buffer happened to hold there could decode to NaN.
    //
    //  2. HOW FAST. See host_pin_range: page-locking the mmap turns a 9.3 GB/s
    //     staged copy into a 55.6 GB/s DMA on PCIe 5.0.
    //
    // The copies are issued with ggml_backend_tensor_set_async and land on the
    // backend's own stream, so they are ordered before the compute that follows
    // without a host round trip per tensor (the old code synchronized three
    // times per offloaded layer).
    struct ExpertRuns
    {
        // [first, last] inclusive expert index runs, in ascending order.
        std::vector<std::pair<int, int>> runs;
        int used = 0;
    };

    void build_expert_runs(const std::int32_t* ids, std::size_t count, int num_experts, ExpertRuns& out)
    {
        out.runs.clear();
        out.used = 0;
        if (ids == nullptr || count == 0 || num_experts <= 0)
            return;

        static thread_local std::vector<std::uint8_t> s_seen;
        s_seen.assign(static_cast<std::size_t>(num_experts), 0);
        for (std::size_t i = 0; i < count; ++i)
        {
            const std::int32_t e = ids[i];
            if (e >= 0 && e < num_experts && !s_seen[static_cast<std::size_t>(e)])
            {
                s_seen[static_cast<std::size_t>(e)] = 1;
                ++out.used;
            }
        }
        int run_start = -1;
        for (int e = 0; e < num_experts; ++e)
        {
            if (s_seen[static_cast<std::size_t>(e)])
            {
                if (run_start < 0)
                    run_start = e;
            }
            else if (run_start >= 0)
            {
                out.runs.emplace_back(run_start, e - 1);
                run_start = -1;
            }
        }
        if (run_start >= 0)
            out.runs.emplace_back(run_start, num_experts - 1);
    }

    // Fault mapped byte ranges in on many threads at once. The copy that streams
    // experts to the accelerator reads its source on ONE thread (ggml-metal's
    // set_tensor_async is a newBufferWithBytes memcpy, CUDA's a pageable copy),
    // and against an SSD-backed mapping that thread pays every page fault in
    // turn: 0.7 GB/s measured on an M5 Pro streaming Qwen3.8-Flash-Next's
    // offloaded experts, 30 s of a 1818-token prefill whose GPU work took 1 s.
    // Faulted in concurrently first, the copy reads from the page cache. Nothing
    // is pinned or copied here; the pages stay evictable.
    void prefetch_mapped_ranges_impl(const std::uint8_t* base,
                                const std::vector<std::pair<std::size_t, std::size_t>>& ranges)
    {
        static tsg_dsv41::engram_io_pool s_pool(16);
        constexpr std::size_t kChunk = std::size_t(4) << 20;
        constexpr std::size_t kStride = 4096;   // at most one touch per page on any host
        // Read by the pool's workers: an ordinary local, never thread_local.
        std::vector<std::pair<std::size_t, std::size_t>> tasks;
        for (const auto& r : ranges)
            for (std::size_t o = 0; o < r.second; o += kChunk)
                tasks.emplace_back(r.first + o, std::min(kChunk, r.second - o));
        std::atomic<std::uint64_t> sink{0};
        s_pool.run(tasks.size(), [&](std::size_t i) {
            const volatile std::uint8_t* p = base + tasks[i].first;
            const std::size_t n = tasks[i].second;
            std::uint64_t sum = 0;
            for (std::size_t k = 0; k < n; k += kStride) sum += p[k];
            sum += p[n - 1];
            sink.fetch_add(sum, std::memory_order_relaxed);
        });
    }

    // The fixed slots of a layer's accelerator tier as a source for prefill staging:
    // their base for `part` (gate / up / down) when the tier mirrors exactly this
    // stack in host-visible memory with the staging tensor's per-expert layout, else
    // null. Only fixed slots: a window slot may be refilled while it is read.
    const std::uint8_t* tier_staging_source(const MoeHotTier* tier, int part, const ggml_tensor* tensor,
        const void* host_data, int num_experts, std::size_t stride)
    {
        if (tier == nullptr || part < 0 || part > 2 || !tier->cpu_visible || tier->buffer == nullptr
            || tier->fixed <= 0 || tier->source[part] != host_data || tier->num_experts != num_experts
            || tier->stride[part] != stride || tier->type[part] != static_cast<int>(tensor->type)
            || tier->slot_of.size() != static_cast<std::size_t>(num_experts))
            return nullptr;
        auto* base = static_cast<const std::uint8_t*>(ggml_backend_buffer_get_base(tier->buffer));
        return base != nullptr ? base + tier->offset[part] : nullptr;
    }

    // Prefill staging on unified memory with a tiered layer: the routed experts the
    // tier's fixed slots hold are copied from those slots (memory bandwidth), and only
    // the rest is read from the file (13-14 GB/s on an M5 Pro SSD). The staged bytes -
    // and so the arithmetic that reads them - are the same either way. Returns the
    // bytes staged, or 0 when the explicit reads failed (the caller then falls back).
    std::size_t stage_experts_from_tier(const std::uint8_t* tier_base, const MoeHotTier& tier,
        const void* host_data, std::size_t total_bytes, std::size_t stride, int num_experts,
        const ExpertRuns& runs, std::uint8_t* dst)
    {
        static thread_local std::vector<std::pair<std::size_t, std::size_t>> s_reads;
        static thread_local std::vector<std::pair<int, int>> s_copies;   // expert, slot
        s_reads.clear();
        s_copies.clear();
        auto fixed_slot = [&](int e) {
            const int slot = tier.slot_of[static_cast<std::size_t>(e)];
            return slot >= 0 && slot < tier.fixed ? slot : -1;
        };
        const std::size_t pad = stride < 512 ? stride : 512;
        for (const auto& run : runs.runs)
        {
            int e = run.first;
            while (e <= run.second)
            {
                const int slot = fixed_slot(e);
                if (slot >= 0) { s_copies.emplace_back(e, slot); ++e; continue; }
                const int first = e;
                while (e <= run.second && fixed_slot(e) < 0) ++e;
                s_reads.emplace_back(static_cast<std::size_t>(first) * stride,
                    static_cast<std::size_t>(e - first) * stride);
            }
            // MMQ tile overrun guard, as the plain path keeps it.
            if (run.second < num_experts - 1)
            {
                const std::size_t off = static_cast<std::size_t>(run.second + 1) * stride;
                const std::size_t len = std::min(pad, total_bytes - off);
                if (!s_reads.empty() && s_reads.back().first + s_reads.back().second == off)
                    s_reads.back().second += len;
                else
                    s_reads.emplace_back(off, len);
            }
        }
        std::size_t staged = 0;
        for (const auto& r : s_reads) staged += r.second;
        if (!s_reads.empty() && !host_expert_io_read_ranges(host_data, s_reads, dst))
            return 0;
        // The tier's per-expert stride equals the staging tensor's (tier_staging_source checked it).
        // The workers read the copy list through this pointer: a thread_local named inside
        // the lambda would be each worker's own (empty) instance.
        const std::vector<std::pair<int, int>>* copies = &s_copies;
        static tsg_dsv41::engram_io_pool s_copy_pool(8);
        if (!copies->empty())
            s_copy_pool.run(copies->size(), [&](std::size_t i) {
            const auto& c = (*copies)[i];
            std::memcpy(dst + static_cast<std::size_t>(c.first) * stride,
                tier_base + static_cast<std::size_t>(c.second) * stride, stride);
        });
        return staged + s_copies.size() * stride;
    }

    // ---- Prompt-batch expert prefetch (unified memory) ----
    //
    // A prompt-sized batch on an offloaded layer stages the experts it routes before its MoE graph can run, and the
    // accelerator waits meanwhile: ~20 ms a layer for Flash Next's ISTA Q2_0 on an M5 Pro (0.6 GB of tier copies and
    // file reads), ~1 s of every 4096-token chunk. A prompt routes nearly every expert of every layer, so the next
    // offloaded layer's stacks are staged whole, on a thread, while the accelerator runs the segment before it; the MoE
    // graph then binds them and stages nothing. Same bytes, same arithmetic. One buffer, the size the staging tensors
    // had in the graph's own allocation: a layer's prefetch starts only once the previous layer's MoE has computed (it
    // is synchronous), so it reuses that layer's buffer - two buffers ran a 48 GB Mac's Metal out of memory on a 16K
    // prompt. TS_HOST_MOE_STAGE_PREFETCH=0 stages each layer when it runs.
    namespace
    {
        struct StagePrefetch
        {
            ggml_backend_buffer_t buf = nullptr;
            std::size_t capacity = 0;
            const void* src[3] = {};
            std::size_t bytes[3] = {}, offset[3] = {};
            std::thread worker;
            bool ok = false, active = false;
        };
        StagePrefetch g_stage_prefetch[1];
        std::atomic<long long> g_stage_prefetch_hits{0};

        bool stage_prefetch_cpu_visible(ggml_backend_buffer_t b)
        {
            const char* name = ggml_backend_buft_name(ggml_backend_buffer_get_type(b));
            return ggml_backend_buffer_is_host(b)
                || (name != nullptr && std::strncmp(name, "MTL", 3) == 0 && std::strstr(name, "_Private") == nullptr
                    && std::strstr(name, "_Mapped") == nullptr);
        }

        // One stack whole: the experts the tier's fixed slots hold copied from them, the rest read from the file.
        bool stage_prefetch_stack(const MoeHotTier* tier, int part, int type, const void* host, std::size_t bytes,
                                  int num_experts, std::uint8_t* dst)
        {
            if (num_experts <= 0 || bytes % static_cast<std::size_t>(num_experts) != 0) return false;
            const std::size_t stride = bytes / static_cast<std::size_t>(num_experts);
            ExpertRuns all;
            all.runs.emplace_back(0, num_experts - 1);
            all.used = num_experts;
            if (tier != nullptr && tier->cpu_visible && tier->buffer != nullptr && tier->fixed > 0
                && tier->source[part] == host && tier->num_experts == num_experts && tier->stride[part] == stride
                && tier->type[part] == type && tier->slot_of.size() == static_cast<std::size_t>(num_experts))
            {
                auto* base = static_cast<const std::uint8_t*>(ggml_backend_buffer_get_base(tier->buffer)) + tier->offset[part];
                return stage_experts_from_tier(base, *tier, host, bytes, stride, num_experts, all, dst) != 0;
            }
            std::vector<std::pair<std::size_t, std::size_t>> whole{{0, bytes}};
            return host_expert_io_read_ranges(host, whole, dst);
        }
    }

    bool stage_prefetch_enabled_impl()
    {
        const char* e = std::getenv("TS_HOST_MOE_STAGE_PREFETCH");
        return !(e && e[0] == '0') && g_backend_type == BACKEND_TYPE_METAL;
    }

    void stage_prefetch_join_impl()
    {
        for (StagePrefetch& s : g_stage_prefetch)
            if (s.worker.joinable()) s.worker.join();
    }

    void stage_prefetch_start_impl(const HostMoeSegment& hm)
    {
        if (!stage_prefetch_enabled_impl() || hm.gate_data == nullptr || hm.down_data == nullptr || hm.num_experts <= 0
            || hm.gate_bytes <= 0 || hm.down_bytes <= 0 || (hm.up_data != nullptr && hm.up_bytes <= 0))
            return;
        for (const StagePrefetch& s : g_stage_prefetch)
            if (s.active && s.src[0] == hm.gate_data) return;   // staged or staging already
        // The previous layer's MoE has computed (moe_stage_prefetch_start runs after it), so its stacks can go.
        StagePrefetch& s = g_stage_prefetch[0];
        if (s.worker.joinable()) s.worker.join();
        s.active = false;
        auto align = [](std::size_t n) { return (n + 255) / 256 * 256; };
        const std::size_t gb = static_cast<std::size_t>(hm.gate_bytes);
        const std::size_t ub = hm.up_data ? static_cast<std::size_t>(hm.up_bytes) : 0;
        const std::size_t db = static_cast<std::size_t>(hm.down_bytes);
        const std::size_t total = align(gb) + align(ub) + align(db);
        if (s.buf == nullptr || s.capacity < total)
        {
            if (s.buf) ggml_backend_buffer_free(s.buf);
            s.buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g_backend), total);
            s.capacity = s.buf ? total : 0;
            if (s.buf && !stage_prefetch_cpu_visible(s.buf)) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; s.capacity = 0; }
            if (s.buf == nullptr) return;
        }
        s.src[0] = hm.gate_data; s.src[1] = hm.up_data; s.src[2] = hm.down_data;
        s.bytes[0] = gb; s.bytes[1] = ub; s.bytes[2] = db;
        s.offset[0] = 0; s.offset[1] = align(gb); s.offset[2] = align(gb) + align(ub);
        s.ok = false;
        s.active = true;
        const MoeHotTier* tier = moe_hot_tier_find(hm.gate_data);
        const int types[3] = {hm.gate_type, hm.up_type, hm.down_type};
        const int n = hm.num_experts;
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(s.buf));
        StagePrefetch* sp = &s;
        s.worker = std::thread([sp, tier, types0 = types[0], types1 = types[1], types2 = types[2], n, base]() {
            const int t[3] = {types0, types1, types2};
            bool ok = true;
            for (int p = 0; p < 3 && ok; ++p)
                if (sp->src[p] != nullptr && sp->bytes[p] > 0)
                    ok = stage_prefetch_stack(tier, p, t[p], sp->src[p], sp->bytes[p], n, base + sp->offset[p]);
            sp->ok = ok;
        });
    }

    // The MoE graph's lookup: the buffer and offsets of this layer's prefetched stacks (waiting for the staging to
    // finish), or false. A miss joins any staging in flight - the caller stages through the same I/O and copy pools.
    bool stage_prefetch_take_impl(const void* gate, const void* up, const void* down, ggml_backend_buffer_t& buf,
                                 std::size_t offset[3], std::size_t bytes[3])
    {
        for (StagePrefetch& s : g_stage_prefetch)
        {
            if (!s.active || s.src[0] != gate || s.src[1] != up || s.src[2] != down) continue;
            if (s.worker.joinable()) s.worker.join();
            s.active = false;   // taken: the next start may reuse it only after this layer's compute (it is synchronous)
            if (!s.ok) break;
            buf = s.buf;
            for (int p = 0; p < 3; ++p) { offset[p] = s.offset[p]; bytes[p] = s.bytes[p]; }
            g_stage_prefetch_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        stage_prefetch_join_impl();
        return false;
    }

    long long stage_prefetch_hits_impl() { return g_stage_prefetch_hits.load(std::memory_order_relaxed); }

    // A streamed MoE graph that no prefetch staged for (a tiered layer's overflow routes at a prompt width, or a
    // prefetch miss) stages into the same one buffer instead of a whole stack of its own in the graph's allocation:
    // waits for any staging in flight (whose layer then misses and stages again), and hands out the buffer, grown to
    // `bytes`, with the stacks' offsets. Only the routed experts' ranges are then written. False when the buffer
    // cannot be had (not unified memory, or the allocation failed).
    std::atomic<long long> g_stage_borrows{0};
    bool stage_prefetch_borrow_impl(const std::size_t bytes[3], ggml_backend_buffer_t& buf, std::size_t offset[3])
    {
        if (!stage_prefetch_enabled_impl() || g_backend == nullptr) return false;
        StagePrefetch& s = g_stage_prefetch[0];
        if (s.worker.joinable()) s.worker.join();
        s.active = false;
        s.src[0] = s.src[1] = s.src[2] = nullptr;
        auto align = [](std::size_t n) { return (n + 255) / 256 * 256; };
        const std::size_t total = align(bytes[0]) + align(bytes[1]) + align(bytes[2]);
        if (s.buf == nullptr || s.capacity < total)
        {
            if (s.buf) ggml_backend_buffer_free(s.buf);
            s.buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g_backend), total);
            s.capacity = s.buf ? total : 0;
            if (s.buf && !stage_prefetch_cpu_visible(s.buf)) { ggml_backend_buffer_free(s.buf); s.buf = nullptr; s.capacity = 0; }
            if (s.buf == nullptr) return false;
        }
        offset[0] = 0; offset[1] = align(bytes[0]); offset[2] = align(bytes[0]) + align(bytes[1]);
        buf = s.buf;
        g_stage_borrows.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Shutdown: the staging threads joined and their buffers freed before the device goes (a Metal buffer outliving
    // its device trips ggml-metal's residency-set assert at exit).
    void stage_prefetch_release_impl()
    {
        stage_prefetch_join_impl();
        for (StagePrefetch& s : g_stage_prefetch)
        {
            if (s.buf) ggml_backend_buffer_free(s.buf);
            s.buf = nullptr;
            s.capacity = 0;
            s.active = false;
        }
    }

    // Push a stacked expert weight to the device, restricted to `runs` when the
    // stacked layout is known to be contiguous per expert. Returns the bytes
    // actually transferred. `tier` / `part`: the layer's accelerator tier and which
    // stack this is (0 gate, 1 up, 2 down), whose fixed slots stage for free.
    std::size_t stream_expert_weight(
        ggml_backend_t backend,
        ggml_tensor* tensor,
        const void* host_data,
        std::size_t total_bytes,
        int num_experts,
        const ExpertRuns& runs,
        const MoeHotTier* tier = nullptr,
        int part = -1)
    {
        if (tensor == nullptr || host_data == nullptr || total_bytes == 0)
            return 0;

        // Page-locking is a CUDA driver call: only worth doing — and only safe
        // to do — when the accelerator this streams to IS CUDA. On a Vulkan or
        // Metal run cudaHostRegister would spin up a CUDA primary context (and
        // its VRAM) for a device nothing is using.
        const bool pinned = (g_backend_type == BACKEND_TYPE_CUDA) &&
                            host_pin_range(host_data, total_bytes);

        // TS_HOST_MOE_TIMING=2: per-weight transfer rate. Needs a synchronize
        // after each tensor, so it changes what it measures — only for finding
        // out whether the pin actually took.
        static const int s_probe = []() {
            const char* e = std::getenv("TS_HOST_MOE_TIMING");
            return (e != nullptr && e[0] == '2') ? 1 : 0;
        }();
        std::chrono::steady_clock::time_point t_probe;
        if (s_probe)
            t_probe = std::chrono::steady_clock::now();

        // TS_HOST_MOE_EXPERT_FILTER=0 sends the whole stack every time (the
        // A/B for "is a partially-populated expert buffer to blame").
        static const bool s_filter = []() {
            const char* e = std::getenv("TS_HOST_MOE_EXPERT_FILTER");
            return !(e != nullptr && e[0] == '0');
        }();

        const std::size_t stride = num_experts > 0 ? tensor->nb[2] : 0;
        const bool per_expert_ok =
            s_filter &&
            num_experts > 0 && stride > 0 &&
            stride * static_cast<std::size_t>(num_experts) == total_bytes &&
            !runs.runs.empty() &&
            runs.used < num_experts;

        // (offset, length) of every copy this weight needs.
        static thread_local std::vector<std::pair<std::size_t, std::size_t>> s_ranges;
        s_ranges.clear();
        if (!per_expert_ok)
        {
            s_ranges.emplace_back(0, total_bytes);
        }
        else
        {
            const std::size_t pad = stride < 512 ? stride : 512;
            for (const auto& run : runs.runs)
            {
                const std::size_t offset = static_cast<std::size_t>(run.first) * stride;
                std::size_t len = static_cast<std::size_t>(run.second - run.first + 1) * stride;
                if (run.second < num_experts - 1)
                    len += pad;                   // MMQ tile overrun guard
                if (offset + len > total_bytes)
                    len = total_bytes - offset;
                s_ranges.emplace_back(offset, len);
            }
        }

        // Unified memory: when the staging tensor is CPU-visible accelerator memory
        // and the weight's mapping is registered for explicit reads, read the
        // ranges straight into it on the I/O team (13-14 GB/s on an M5 Pro SSD,
        // against ~3.5 GB/s for faulting the mapping in and copying it).
        static const bool s_direct_read = []() {
            const char* e = std::getenv("TS_HOST_MOE_STREAM_PREAD");
            return !(e != nullptr && e[0] == '0');
        }();
        if (s_direct_read && !pinned && tensor->data != nullptr && tensor->buffer != nullptr)
        {
            const char* name = ggml_backend_buft_name(ggml_backend_buffer_get_type(tensor->buffer));
            const bool cpu_visible = ggml_backend_buffer_is_host(tensor->buffer)
                || (name != nullptr && std::strncmp(name, "MTL", 3) == 0 && std::strstr(name, "_Private") == nullptr
                    && std::strstr(name, "_Mapped") == nullptr);
            if (cpu_visible)
            {
                if (per_expert_ok)
                    if (const std::uint8_t* tier_base = tier_staging_source(tier, part, tensor, host_data, num_experts, stride))
                        if (const std::size_t staged = stage_experts_from_tier(tier_base, *tier, host_data, total_bytes,
                                stride, num_experts, runs, static_cast<std::uint8_t*>(tensor->data)))
                            return staged;
                std::size_t total = 0;
                for (const auto& r : s_ranges) total += r.second;
                if (host_expert_io_read_ranges(host_data, s_ranges, static_cast<std::uint8_t*>(tensor->data)))
                    return total;
            }
        }

        // A page-locked range is resident already.
        if (!pinned)
            prefetch_mapped_ranges(static_cast<const std::uint8_t*>(host_data), s_ranges);

        // One copy per registration piece (see host_pin_split): a source that
        // spans two page-locked registrations is rejected by cudaMemcpyAsync.
        static thread_local std::vector<std::pair<std::size_t, std::size_t>> s_pieces;
        std::size_t sent = 0;
        for (const auto& r : s_ranges)
        {
            const std::uint8_t* src = static_cast<const std::uint8_t*>(host_data) + r.first;
            host_pin_split(src, r.second, s_pieces);
            for (const auto& piece : s_pieces)
                ggml_backend_tensor_set_async(backend, tensor, src + piece.first,
                    r.first + piece.first, piece.second);
            sent += r.second;
        }

        if (s_probe)
        {
            tsg::sync_backend(backend);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_probe).count();
            static thread_local int s_n = 0;
            if (s_n++ < 12)
            {
                std::fprintf(stderr, "[HOSTMOE-COPY] %s pinned=%d copies=%d %.1f MiB in %.2f ms = %.1f GB/s\n",
                    ggml_get_name(tensor), pinned ? 1 : 0,
                    per_expert_ok ? (int) runs.runs.size() : 1,
                    sent / 1048576.0, ms, sent / 1e9 / (ms / 1000.0));
                std::fflush(stderr);
            }
        }
        return sent;
    }

    // Execute an already-built MoE FFN graph on the host CPU backend.
    //
    // Every buffer this path touches is host memory the caller already owns, so
    // each large tensor is wrapped zero-copy with ggml_backend_cpu_buffer_from_ptr:
    //   * gate / up / down: the stacked per-expert GGUF blocks, still mmap'd.
    //     Nothing is copied and nothing is uploaded, which is precisely the VRAM
    //     that offload is buying back.
    //   * hidden_in / hidden_out: the caller's F32 activation tensors.
    // Only the tiny ids / routing-weight / bias tensors and the graph's
    // intermediates get a real allocation.
    //
    // Note this deliberately does NOT go through try_get_cacheable_tensor_buffer:
    // that cache is keyed on the host pointer and would hand back an accelerator
    // buffer previously created for the same weight, silently putting the bytes
    // back in VRAM.
    struct MoECpuGraphBinding
    {
        ggml_tensor* post_expert_norm_t = nullptr;
        ggml_tensor* hidden_t = nullptr;
        ggml_tensor* hidden_out_t = nullptr;
        ggml_tensor* post_norm_w_t = nullptr;
        ggml_tensor* gate_w = nullptr;
        ggml_tensor* up_w = nullptr;
        ggml_tensor* down_w = nullptr;
        ggml_tensor* ids_t = nullptr;
        ggml_tensor* weights_t = nullptr;
        ggml_tensor* gate_bias_t = nullptr;
        ggml_tensor* up_bias_t = nullptr;
        ggml_tensor* down_bias_t = nullptr;
        ggml_tensor* route_up_scale_t = nullptr;
        std::array<ggml_tensor*, 3> expert_scales{};
        std::int64_t gate_bias_dim = 0;
        std::size_t hidden_bytes = 0;
        float* out_buffer_ptr = nullptr;
    };

    void upload_expert_scales(const std::array<ggml_tensor*, 3>& tensors, const MoEFFNGraphParams& p)
    {
        for (std::size_t i = 0; i < tensors.size(); ++i)
            if (tensors[i] != nullptr)
                ggml_backend_tensor_set(tensors[i], p.expert_scales[i], 0, ggml_nbytes(tensors[i]));
    }

    // The host scratch of moe_ffn_execute_on_cpu's last graph, that graph's rows and the largest scratch
    // (tsg::host_moe_scratch_counters).
    std::atomic<long long> g_host_moe_scratch_last{ 0 }, g_host_moe_scratch_rows{ 0 }, g_host_moe_scratch_largest{ 0 };

    void note_host_moe_scratch(std::size_t bytes, int rows)
    {
        const long long b = static_cast<long long>(bytes);
        g_host_moe_scratch_last.store(b, std::memory_order_relaxed);
        g_host_moe_scratch_rows.store(rows, std::memory_order_relaxed);
        long long seen = g_host_moe_scratch_largest.load(std::memory_order_relaxed);
        while (b > seen && !g_host_moe_scratch_largest.compare_exchange_weak(seen, b, std::memory_order_relaxed)) { }
    }

    struct GallocrHandle
    {
        ggml_gallocr_t value = nullptr;
        explicit GallocrHandle(ggml_gallocr_t g) : value(g) {}
        ~GallocrHandle() { if (value != nullptr) ggml_gallocr_free(value); }
        GallocrHandle(const GallocrHandle&) = delete;
        GallocrHandle& operator=(const GallocrHandle&) = delete;
    };

    int moe_ffn_execute_on_cpu(
        ggml_context* ctx,
        ggml_cgraph* graph,
        const MoEFFNGraphParams& p,
        const MoECpuGraphBinding& b)
    {
        const auto t_enter = std::chrono::steady_clock::now();
        // Acquire before backend lookup as release/reconfiguration can otherwise
        // retire the returned backend before this call acquires its compute lock.
        // Every owner uses compute -> backend lock order.
        std::lock_guard<std::mutex> compute_lock(g_moe_cpu_compute_mutex);
        ggml_backend_t cpu = moe_cpu_backend();
        if (cpu == nullptr)
        {
            set_last_error("MoE CPU offload: failed to initialise the host ggml CPU backend.");
            return 0;
        }
        // Held for the whole body: the scratch allocation, the host-pointer
        // wraps and the compute all run against the one shared backend.

        // The accelerator may still have writes in flight targeting hidden_in
        // (the previous layer's output) and the routing arrays. The host is
        // about to read them directly, so drain first.
        host_read_barrier();

        std::vector<BufferHandle> buffers;
        auto wrap_host = [&](ggml_tensor* t, void* data, std::size_t bytes) -> bool
        {
            if (t == nullptr || data == nullptr || bytes == 0)
                return false;

            // ggml_backend_cpu_buffer_from_ptr ASSERTS TENSOR_ALIGNMENT (32) on
            // the pointer -- it aborts the process, it does not return null. A
            // stacked expert tensor inside a memory-mapped GGUF lands wherever
            // its row size puts it, and quantized rows are not multiples of 32
            // bytes (an IQ4_XS row of 2816 elements is 11 blocks = 1496 bytes),
            // so gemma-4-26B-A4B-IQ4_XS aborted here on the first --n-cpu-moe
            // decode. Wrap an aligned window that CONTAINS the tensor and give
            // the tensor its true address: only the buffer constructor is
            // picky, ggml's CPU kernels load unaligned. Aligning DOWN cannot
            // leave the mapping -- the mmap base is page-aligned, so a pointer
            // within 31 bytes of it is already aligned -- and the lead bytes
            // are never read.
            const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(data);
            const std::uintptr_t base = raw & ~static_cast<std::uintptr_t>(TENSOR_ALIGNMENT - 1);
            const std::size_t lead = static_cast<std::size_t>(raw - base);

            ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(
                reinterpret_cast<void*>(base), bytes + lead);
            if (buf == nullptr)
                return false;
            buffers.emplace_back(buf);
            return ggml_backend_tensor_alloc(buf, t, data) == GGML_STATUS_SUCCESS;
        };

        if (!wrap_host(b.hidden_t, p.hidden_in, b.hidden_bytes) ||
            !wrap_host(b.hidden_out_t, b.out_buffer_ptr, b.hidden_bytes) ||
            !wrap_host(b.gate_w, p.gate_data, static_cast<std::size_t>(p.gate_total_bytes)) ||
            !wrap_host(b.down_w, p.down_data, static_cast<std::size_t>(p.down_total_bytes)))
        {
            set_last_error("MoE CPU offload: failed to wrap a host buffer for the expert weights.");
            return 0;
        }
        if (b.up_w != nullptr &&
            !wrap_host(b.up_w, p.up_data, static_cast<std::size_t>(p.up_total_bytes)))
        {
            set_last_error("MoE CPU offload: failed to wrap the up-projection host buffer.");
            return 0;
        }

        bool reused_scratch = false;
        if (g_spark_reuse_cpu_moe_scratch && p.post_expert_norm != nullptr)
        {
            // All uploads precede graph execution, including late-consumed
            // learned scales. Protect them from arena lifetime/in-place reuse.
            // Large inputs and weights remain externally bound, not copied.
            for (auto* leaf : { b.hidden_t, b.gate_w, b.up_w, b.down_w, b.ids_t,
                    b.weights_t, b.gate_bias_t, b.up_bias_t, b.down_bias_t,
                    b.post_norm_w_t, b.post_expert_norm_t, b.route_up_scale_t })
                if (leaf != nullptr) ggml_set_input(leaf);
            ggml_set_output(b.hidden_out_t);
            reused_scratch = alloc_spark_cpu_moe_scratch(cpu, graph);
        }
        // Other calls place the graph's intermediates with a graph allocator of their own, freed with the call: each
        // node over the bytes of nodes it no longer needs, not every tensor in a place of its own
        // (ggml_backend_alloc_ctx_tensors, the fallback). The uploaded parameters are flagged input and output by the
        // graph's builder (never freed or overwritten); the wrapped host buffers above are not the allocator's. GLM-5.3
        // Flash's hosted layer at --tp 4 --n-cpu-moe 4 (4,096 rows, 2,048-wide experts, top 8, the clamped SwiGLU)
        // took 2,752 MiB of fresh host memory a call the old way: the serving session's peak RSS.
        GallocrHandle placed(nullptr);
        if (!reused_scratch)
        {
            placed.value = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
            if (placed.value != nullptr && !ggml_gallocr_alloc_graph(placed.value, graph))
            {
                ggml_gallocr_free(placed.value);
                placed.value = nullptr;
            }
        }
        BufferHandle scratch(reused_scratch || placed.value != nullptr ? nullptr : ggml_backend_alloc_ctx_tensors(ctx, cpu));
        if (!reused_scratch && placed.value == nullptr && scratch.value == nullptr)
        {
            set_last_error("MoE CPU offload: failed to allocate the host scratch buffer.");
            return 0;
        }
        note_host_moe_scratch(reused_scratch ? ggml_gallocr_get_buffer_size(g_spark_cpu_moe_gallocr, 0)
            : placed.value != nullptr ? ggml_gallocr_get_buffer_size(placed.value, 0)
            : ggml_backend_buffer_get_size(scratch.value), p.seq_len);

        ggml_backend_tensor_set(b.ids_t, p.selected_experts, 0,
            static_cast<std::size_t>(p.seq_len) *
            static_cast<std::size_t>(p.n_used) * sizeof(std::int32_t));
        ggml_backend_tensor_set(b.weights_t, p.routing_weights, 0,
            static_cast<std::size_t>(p.seq_len) *
            static_cast<std::size_t>(p.n_used) * sizeof(float));
        if (b.route_up_scale_t != nullptr)
            ggml_backend_tensor_set(b.route_up_scale_t, p.route_up_scales, 0,
                static_cast<std::size_t>(p.seq_len) *
                static_cast<std::size_t>(p.n_used) * sizeof(float));
        upload_expert_scales(b.expert_scales, p);

        if (b.post_expert_norm_t != nullptr)
            ggml_backend_tensor_set(b.post_expert_norm_t, p.post_expert_norm, 0,
                static_cast<std::size_t>(p.hidden_dim) * sizeof(float));

        if (b.post_norm_w_t != nullptr)
        {
            ggml_backend_tensor_set(b.post_norm_w_t, p.post_norm_w, 0,
                static_cast<std::size_t>(p.hidden_dim) * sizeof(float));
        }
        if (b.gate_bias_t != nullptr)
        {
            ggml_backend_tensor_set(b.gate_bias_t, p.gate_bias, 0,
                static_cast<std::size_t>(b.gate_bias_dim) *
                static_cast<std::size_t>(p.num_experts) * sizeof(float));
        }
        if (b.up_bias_t != nullptr)
        {
            ggml_backend_tensor_set(b.up_bias_t, p.up_bias, 0,
                static_cast<std::size_t>(p.n_ff) *
                static_cast<std::size_t>(p.num_experts) * sizeof(float));
        }
        if (b.down_bias_t != nullptr)
        {
            ggml_backend_tensor_set(b.down_bias_t, p.down_bias, 0,
                static_cast<std::size_t>(p.hidden_dim) *
                static_cast<std::size_t>(p.num_experts) * sizeof(float));
        }

        // TS_HOST_MOE_TIMING=1: where an offloaded layer's wall clock goes.
        // Split out because "the host matmul is slow" and "the per-call scratch
        // allocation is slow" want completely different fixes.
        static const bool s_timing = []() {
            const char* e = std::getenv("TS_HOST_MOE_TIMING");
            return e != nullptr && e[0] == '1';
        }();
        const auto t_compute = std::chrono::steady_clock::now();
        const ggml_status status = tsg::compute_graph(cpu, graph);
        if (s_timing)
        {
            const auto t_end = std::chrono::steady_clock::now();
            static thread_local double acc_setup = 0.0, acc_compute = 0.0;
            static thread_local int acc_calls = 0;
            acc_setup += std::chrono::duration<double, std::milli>(t_compute - t_enter).count();
            acc_compute += std::chrono::duration<double, std::milli>(t_end - t_compute).count();
            if (++acc_calls % 30 == 0)
            {
                std::fprintf(stderr, "[HOSTMOE-TIME] seq=%d calls=%d setup=%.1f ms compute=%.1f ms\n",
                    p.seq_len, acc_calls, acc_setup, acc_compute);
                std::fflush(stderr);
                acc_setup = acc_compute = 0.0;
            }
        }
        if (status != GGML_STATUS_SUCCESS)
        {
            set_last_error("MoE CPU offload: host graph compute failed.");
            return 0;
        }

        if (reused_scratch) ++g_spark_cpu_moe_reused_calls;
        if (reused_scratch && !g_spark_cpu_moe_arena_logged)
        {
            std::fprintf(stderr, "[muse-spark-cpu-moe-scratch] reuse=1 backend=CPU rows=%d hidden=%d ffn=%d used=%d allocated_bytes=%zu\n",
                p.seq_len, p.hidden_dim, p.n_ff, p.n_used,
                ggml_gallocr_get_buffer_size(g_spark_cpu_moe_gallocr, 0));
            std::fflush(stderr);
            g_spark_cpu_moe_arena_logged = true;
        }

        // hidden_out_t was wrapped around the caller's buffer, so the result is
        // already where the caller expects it - no download, no barrier.
        clear_last_error();
        return 1;
    }

    int moe_ffn_prefill_graph_impl(const MoEFFNGraphParams& p)
    {
        float* const hidden_in = p.hidden_in;
        const int seq_len = p.seq_len;
        const int hidden_dim = p.hidden_dim;
        const int n_ff = p.n_ff;
        const int num_experts = p.num_experts;
        const int n_used = p.n_used;
        const std::int32_t* const selected_experts = p.selected_experts;
        const float* const routing_weights = p.routing_weights;
        void* const gate_data = p.gate_data;
        const int gate_type = p.gate_type;
        const std::int64_t gate_ne0 = p.gate_ne0;
        const std::int64_t gate_ne1 = p.gate_ne1;
        const std::int64_t gate_total_bytes = p.gate_total_bytes;
        void* const up_data = p.up_data;
        const int up_type = p.up_type;
        const std::int64_t up_ne0 = p.up_ne0;
        const std::int64_t up_ne1 = p.up_ne1;
        const std::int64_t up_total_bytes = p.up_total_bytes;
        void* const down_data = p.down_data;
        const int down_type = p.down_type;
        const std::int64_t down_ne0 = p.down_ne0;
        const std::int64_t down_ne1 = p.down_ne1;
        const std::int64_t down_total_bytes = p.down_total_bytes;
        const float* const gate_bias = p.gate_bias;
        const float* const up_bias = p.up_bias;
        const float* const down_bias = p.down_bias;
        const int activation_type = p.activation_type;
        const float oai_alpha = p.oai_alpha;
        const float oai_limit = p.oai_limit;
        const float swiglu_limit = p.swiglu_limit;
        float* const hidden_out = p.hidden_out;
        float* const residual_in_out = p.residual_in_out;
        const float* const post_norm_w = p.post_norm_w;
        const float post_norm_eps = p.post_norm_eps;
        // Output mode B (residual fold) is selected when both the residual
        // buffer and the post-norm weight are supplied. Mutually exclusive
        // with mode A.
        const bool residual_mode = (residual_in_out != nullptr) && (post_norm_w != nullptr);
        const bool standalone_mode = (hidden_out != nullptr) && !residual_mode;
        if (!ensure_backend()) return 0;

        // --- Argument validation ---
        if (!residual_mode && !standalone_mode)
        {
            set_last_error("MoE prefill: caller must supply either hidden_out (standalone) or both residual_in_out and post_norm_w (residual mode).");
            return 0;
        }
        if (residual_mode && hidden_out != nullptr)
        {
            set_last_error("MoE prefill: residual_in_out and hidden_out are mutually exclusive output modes.");
            return 0;
        }
        if (hidden_in == nullptr || selected_experts == nullptr || routing_weights == nullptr)
        {
            set_last_error("MoE prefill: null host pointer for input/ids/weights.");
            return 0;
        }
        if (seq_len <= 0 || hidden_dim <= 0 || n_ff <= 0 || num_experts <= 0 || n_used <= 0)
        {
            set_last_error("MoE prefill: invalid shape parameter (must all be > 0).");
            return 0;
        }
        if (n_used > num_experts)
        {
            set_last_error("MoE prefill: n_used cannot exceed num_experts.");
            return 0;
        }
        if (residual_mode && !std::isfinite(post_norm_eps))
        {
            set_last_error("MoE prefill: post_norm_eps must be a finite positive value.");
            return 0;
        }

        const bool single_projection_activation = (activation_type == MOE_ACT_RELU_SQUARED);
        const bool fused_gate_up = (up_data == nullptr) && !single_projection_activation;
        const std::int64_t expected_gate_ne1 = fused_gate_up
            ? static_cast<std::int64_t>(2) * n_ff
            : static_cast<std::int64_t>(n_ff);

        if (gate_data == nullptr ||
            gate_ne0 != static_cast<std::int64_t>(hidden_dim) ||
            gate_ne1 != expected_gate_ne1 ||
            gate_total_bytes <= 0)
        {
            set_last_error("MoE prefill: gate weight pointer/shape mismatch.");
            return 0;
        }
        if (single_projection_activation && up_data != nullptr)
        {
            set_last_error("MoE prefill: ReLU-squared activation expects up_data to be null; pass the up projection as gate_data.");
            return 0;
        }
        if (!fused_gate_up && !single_projection_activation &&
            (up_ne0 != static_cast<std::int64_t>(hidden_dim) ||
             up_ne1 != static_cast<std::int64_t>(n_ff) ||
             up_total_bytes <= 0))
        {
            set_last_error("MoE prefill: up weight pointer/shape mismatch.");
            return 0;
        }
        if (down_data == nullptr ||
            down_ne0 != static_cast<std::int64_t>(n_ff) ||
            down_ne1 != static_cast<std::int64_t>(hidden_dim) ||
            down_total_bytes <= 0)
        {
            set_last_error("MoE prefill: down weight pointer/shape mismatch.");
            return 0;
        }

        const std::size_t hidden_bytes =
            static_cast<std::size_t>(seq_len) *
            static_cast<std::size_t>(hidden_dim) * sizeof(float);

        // --- Context allocation ---
        // Conservative size to fit graph nodes + ephemeral tensor headers for
        // up to ~16 active experts in the aggregation chain.
        const std::size_t ctx_size = 4 * 1024 * 1024;
        PooledContextHandle context;
        if (!context.init(ctx_size))
        {
            set_last_error("MoE prefill: failed to acquire ggml context.");
            return 0;
        }
        ggml_context* ctx = context.value;

        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);

        // --- Tensor allocation ---
        // Hidden state tensors are 2D [hidden_dim, seq_len] (column-major as
        // ggml expects; ne0 is the innermost / leading dim and seq_len is the
        // outer dim, matching the row-major C# layout
        //   hidden[s * hidden_dim + d]
        // which equals ggml's hidden_t[d, s]).
        ggml_tensor* hidden_t = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F32, hidden_dim, seq_len);
        // In standalone mode this holds the MoE output. In residual mode the
        // residual buffer (passed in by the caller, holds the dense FFN output
        // we add the normed MoE result to) plays the same structural role.
        ggml_tensor* hidden_out_t = ggml_new_tensor_2d(
            ctx, GGML_TYPE_F32, hidden_dim, seq_len);

        // Residual-mode-only weight: F32 [hidden_dim] post_ffw_norm_2.weight,
        // multiplied with rms_norm(moe_out) before the residual add.
        ggml_tensor* post_norm_w_t = nullptr;
        if (residual_mode)
        {
            post_norm_w_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_dim);
        }

        ggml_tensor* gate_w = ggml_new_tensor_3d(
            ctx, static_cast<ggml_type>(gate_type),
            gate_ne0, gate_ne1, num_experts);
        ggml_tensor* up_w = nullptr;
        if (!fused_gate_up && !single_projection_activation)
        {
            up_w = ggml_new_tensor_3d(
                ctx, static_cast<ggml_type>(up_type),
                up_ne0, up_ne1, num_experts);
        }
        ggml_tensor* down_w = ggml_new_tensor_3d(
            ctx, static_cast<ggml_type>(down_type),
            down_ne0, down_ne1, num_experts);

        // ids: i32 [n_used, seq_len] — innermost dim n_used so memory layout
        // matches selected_experts[s * n_used + u].
        ggml_tensor* ids_t = ggml_new_tensor_2d(
            ctx, GGML_TYPE_I32, n_used, seq_len);

        // routing weights: [1, n_used, seq_len] — broadcasting scalar per
        // (token, used-expert) slot. Layout matches routing_weights[s * n_used + u].
        ggml_tensor* weights_t = ggml_new_tensor_3d(
            ctx, GGML_TYPE_F32, 1, n_used, seq_len);

        // Optional per-route pre-activation scale, same [1, n_used, seq_len] shape
        // (see MoEFFNGraphParams::route_up_scales). Only the single-projection
        // activation defines which projection it scales.
        if (p.route_up_scales != nullptr && !single_projection_activation)
        {
            set_last_error("MoE prefill: route_up_scales is only defined for the single-projection ReLU-squared activation.");
            return 0;
        }
        ggml_tensor* route_up_scale_t = p.route_up_scales != nullptr
            ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, seq_len) : nullptr;
        std::array<ggml_tensor*, 3> expert_scales{};
        for (std::size_t i = 0; i < expert_scales.size(); ++i)
        {
            if (p.expert_scales[i] == nullptr) continue;
            expert_scales[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, num_experts);
            ggml_set_input(expert_scales[i]);
            ggml_set_output(expert_scales[i]);
        }

        // Optional per-expert biases. ggml_add_id consumes a 2D [bias_dim, num_experts]
        // f32 tensor and adds bias[:, ids[u, t]] to result[:, u, t].
        if (p.post_expert_norm != nullptr &&
            (!std::isfinite(p.post_expert_norm_eps) || p.post_expert_norm_eps <= 0.0f))
        {
            set_last_error("MoE prefill: post-expert RMSNorm epsilon must be finite and positive.");
            return 0;
        }
        ggml_tensor* post_expert_norm_t = p.post_expert_norm != nullptr
            ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_dim) : nullptr;
        ggml_tensor* gate_bias_t = nullptr;
        ggml_tensor* up_bias_t = nullptr;
        ggml_tensor* down_bias_t = nullptr;
        const std::int64_t gate_bias_dim = fused_gate_up
            ? static_cast<std::int64_t>(2) * n_ff
            : static_cast<std::int64_t>(n_ff);
        if (gate_bias != nullptr)
        {
            gate_bias_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gate_bias_dim, num_experts);
        }
        if (!fused_gate_up && !single_projection_activation && up_bias != nullptr)
        {
            up_bias_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ff, num_experts);
        }
        if (down_bias != nullptr)
        {
            down_bias_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_dim, num_experts);
        }

        if (hidden_t == nullptr || hidden_out_t == nullptr ||
            gate_w == nullptr || down_w == nullptr ||
            ids_t == nullptr || weights_t == nullptr ||
            (!fused_gate_up && !single_projection_activation && up_w == nullptr))
        {
            set_last_error("MoE prefill: failed to create ggml tensors.");
            return 0;
        }

        // Keep every small host-uploaded parameter out of the allocator's free
        // list. A graph allocator frees a leaf after its last consumer node and
        // may place a later activation on top of it, which is safe only while
        // every node runs on its own. Backends fuse nodes: ggml-cuda runs
        // {mul_mat_id, add_id, mul_mat_id, add_id, swiglu} as ONE MMVQ kernel for
        // a small token batch, reading the gate/up biases while it writes the
        // activation, and its overlap check skips leafs because llama.cpp's biases
        // are weights, never compute memory. Unpinned, the activation landed on the
        // gate bias and the kernel overwrote the bias it was reading: wrong, run-to-
        // run different expert outputs (gpt-oss batched decode of 2-7 sequences).
        // An output flag is the allocator's "never free"; these tensors are a few
        // hundred KB at most. The hidden input is not pinned: it can be tokens x
        // hidden large, and every kernel that reads it (the expert matmuls)
        // quantizes or gathers it before writing anything.
        for (ggml_tensor* uploaded : { ids_t, weights_t, gate_bias_t, up_bias_t, down_bias_t, post_norm_w_t, post_expert_norm_t, route_up_scale_t })
        {
            if (uploaded != nullptr)
            {
                ggml_set_input(uploaded);
                ggml_set_output(uploaded);
            }
        }

        // --- Build graph ---
        // Reshape input to [hidden_dim, 1, seq_len] so mul_mat_id can broadcast
        // it across the n_used expert slots per token.
        ggml_tensor* cur_3d = ggml_reshape_3d(ctx, hidden_t, hidden_dim, 1, seq_len);
        if (cur_3d == nullptr)
        {
            set_last_error("MoE prefill: failed to reshape input.");
            return 0;
        }

        ggml_tensor* gate_proj = nullptr;
        ggml_tensor* up_proj = nullptr;

        if (single_projection_activation)
        {
            gate_proj = tsg_mul_mat_id(ctx, gate_w, cur_3d, ids_t);
            if (gate_proj == nullptr)
            {
                set_last_error("MoE prefill: ggml_mul_mat_id(up) failed.");
                return 0;
            }
            if (route_up_scale_t != nullptr)
            {
                // [n_ff, n_used, seq_len] x [1, n_used, seq_len]: one scalar per route.
                gate_proj = ggml_mul(ctx, gate_proj, route_up_scale_t);
                if (gate_proj == nullptr)
                {
                    set_last_error("MoE prefill: route up-scale multiply failed.");
                    return 0;
                }
            }
            if (gate_bias_t != nullptr)
            {
                gate_proj = ggml_add_id(ctx, gate_proj, gate_bias_t, ids_t);
                if (gate_proj == nullptr)
                {
                    set_last_error("MoE prefill: ggml_add_id(up_bias) failed.");
                    return 0;
                }
            }
        }
        else if (fused_gate_up)
        {
            // gate_w shape: [hidden_dim, 2*n_ff, num_experts]
            // result shape: [2*n_ff, n_used, seq_len]
            ggml_tensor* gate_up = tsg_mul_mat_id(ctx, gate_w, cur_3d, ids_t);
            if (gate_up == nullptr)
            {
                set_last_error("MoE prefill: ggml_mul_mat_id(gate_up) failed.");
                return 0;
            }
            if (gate_bias_t != nullptr)
            {
                gate_up = ggml_add_id(ctx, gate_up, gate_bias_t, ids_t);
                if (gate_up == nullptr)
                {
                    set_last_error("MoE prefill: ggml_add_id(gate_up_bias) failed.");
                    return 0;
                }
            }
            // Split into two views over the leading dim.
            // gate = view at offset 0, up = view at offset n_ff * nb[0].
            gate_proj = ggml_view_3d(ctx, gate_up,
                static_cast<std::int64_t>(n_ff),
                gate_up->ne[1],
                gate_up->ne[2],
                gate_up->nb[1],
                gate_up->nb[2],
                0);
            up_proj = ggml_view_3d(ctx, gate_up,
                static_cast<std::int64_t>(n_ff),
                gate_up->ne[1],
                gate_up->ne[2],
                gate_up->nb[1],
                gate_up->nb[2],
                static_cast<std::size_t>(n_ff) * gate_up->nb[0]);
        }
        else
        {
            gate_proj = tsg_mul_mat_id(ctx, gate_w, cur_3d, ids_t);
            up_proj = tsg_mul_mat_id(ctx, up_w, cur_3d, ids_t);
            if (gate_proj == nullptr || up_proj == nullptr)
            {
                set_last_error("MoE prefill: failed to build gate/up projections.");
                return 0;
            }
            if (gate_bias_t != nullptr)
            {
                gate_proj = ggml_add_id(ctx, gate_proj, gate_bias_t, ids_t);
            }
            if (up_bias_t != nullptr)
            {
                up_proj = ggml_add_id(ctx, up_proj, up_bias_t, ids_t);
            }
        }

        if (gate_proj == nullptr || (!single_projection_activation && up_proj == nullptr))
        {
            set_last_error("MoE prefill: failed to build gate/up projections.");
            return 0;
        }
        gate_proj = tsg::apply_moe_expert_scale(ctx, gate_proj, expert_scales[0], ids_t);
        up_proj = tsg::apply_moe_expert_scale(ctx, up_proj, expert_scales[1], ids_t);

        ggml_tensor* activated = nullptr;
        switch (activation_type)
        {
            case MOE_ACT_SWIGLU_SPLIT:
                if (swiglu_limit > 0.0f)
                {
                    gate_proj = ggml_clamp(ctx, gate_proj, -INFINITY, swiglu_limit);
                    up_proj = ggml_clamp(ctx, up_proj, -swiglu_limit, swiglu_limit);
                }
                activated = ggml_swiglu_split(ctx, gate_proj, up_proj);
                break;
            case MOE_ACT_SWIGLU_OAI:
                activated = ggml_swiglu_oai(ctx, gate_proj, up_proj, oai_alpha, oai_limit);
                break;
            case MOE_ACT_GEGLU_SPLIT:
                activated = ggml_geglu_split(ctx, gate_proj, up_proj);
                break;
            case MOE_ACT_RELU_SQUARED:
            {
                ggml_tensor* relu_out = ggml_relu(ctx, gate_proj);
                if (relu_out == nullptr)
                {
                    set_last_error("MoE prefill: ReLU activation node creation failed.");
                    return 0;
                }
                activated = ggml_sqr(ctx, relu_out);
                break;
            }
            default:
                set_last_error("MoE prefill: unknown activation_type.");
                return 0;
        }

        if (activated == nullptr)
        {
            set_last_error("MoE prefill: activation node creation failed.");
            return 0;
        }

        // Down projection: [hidden_dim, n_used, seq_len]
        ggml_tensor* down_proj = tsg::activation_may_pass_half(activation_type == MOE_ACT_SWIGLU_OAI, swiglu_limit)
            ? tsg::unnormalized_mul_mat_id(ctx, down_w, activated, ids_t) : tsg_mul_mat_id(ctx, down_w, activated, ids_t);
        if (down_proj == nullptr)
        {
            set_last_error("MoE prefill: ggml_mul_mat_id(down) failed.");
            return 0;
        }
        down_proj = tsg::apply_moe_expert_scale(ctx, down_proj, expert_scales[2], ids_t);

        if (down_bias_t != nullptr)
        {
            down_proj = ggml_add_id(ctx, down_proj, down_bias_t, ids_t);
            if (down_proj == nullptr)
            {
                set_last_error("MoE prefill: ggml_add_id(down_bias) failed.");
                return 0;
            }
        }

        // Apply per-(token,expert) routing weights via broadcast multiply.
        // The norm reduces hidden_dim independently for each (token, expert).
        // Moving it after the weighted sum, or scaling after RMSNorm, changes
        // the model. Match llama.cpp build_moe_ffn's post_exp_norm ordering.
        if (post_expert_norm_t != nullptr)
        {
            down_proj = ggml_mul(ctx, down_proj, post_expert_norm_t);
            down_proj = ggml_rms_norm(ctx, down_proj, p.post_expert_norm_eps);
        }
        ggml_tensor* weighted = ggml_mul(ctx, down_proj, weights_t);
        if (weighted == nullptr)
        {
            set_last_error("MoE prefill: routing weight multiply failed.");
            return 0;
        }

        // Aggregate experts: sum across the n_used dim → [hidden_dim, seq_len].
        ggml_tensor* moe_out = build_expert_aggregation(ctx, weighted, hidden_dim, n_used, seq_len);
        if (moe_out == nullptr)
        {
            set_last_error("MoE prefill: expert aggregation failed.");
            return 0;
        }

        ggml_tensor* output = nullptr;
        if (residual_mode)
        {
            // Gemma 4 MoE post-aggregation chain:
            //   residual += rms_norm(moe_out, eps) * post_ffw_norm_2.weight
            //
            // The MoE output, its RMSNorm and the residual add (`moeOut → postMoeNormed →
            // mlpOut += postMoeNormed`) as one fused graph dispatch instead of three. The RMSNorm
            // reduces along ne0 (hidden_dim per token) which is exactly the
            // unweighted RMSNorm Gemma 4 expects on the MoE output before
            // the post_ffw_norm_2 weighted scale.
            //
            // ggml_rms_norm operates along the leading dim (ne0); `moe_out`
            // is [hidden_dim, seq_len], so each column (token) is normalised
            // independently.  ggml_mul broadcasts the 1-D post_norm weight
            // across the seq_len dimension, identical semantics to ollama /
            // llama.cpp's RMSNorm-with-weight pattern (ggml_rms_norm + ggml_mul
            // is the canonical idiom because no fused op exists).
            ggml_tensor* moe_normed = ggml_rms_norm(ctx, moe_out, post_norm_eps);
            if (moe_normed == nullptr)
            {
                set_last_error("MoE prefill: post-norm RMSNorm node creation failed.");
                return 0;
            }
            moe_normed = ggml_mul(ctx, moe_normed, post_norm_w_t);
            if (moe_normed == nullptr)
            {
                set_last_error("MoE prefill: post-norm weight multiply failed.");
                return 0;
            }

            // hidden_out_t holds the residual (dense FFN output) value here:
            // it's bound below to `residual_in_out`. The graph reads it,
            // adds the normed MoE result, and writes the sum back over the
            // same backend buffer (in-place residual fold).
            ggml_tensor* added = ggml_add(ctx, hidden_out_t, moe_normed);
            if (added == nullptr)
            {
                set_last_error("MoE prefill: residual add failed.");
                return 0;
            }
            output = ggml_cpy(ctx, added, hidden_out_t);
        }
        else
        {
            output = ggml_cpy(ctx, moe_out, hidden_out_t);
        }
        if (output == nullptr)
        {
            set_last_error("MoE prefill: output copy node creation failed.");
            return 0;
        }
        ggml_set_output(output);

        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 1024, false);
        if (graph == nullptr)
        {
            set_last_error("MoE prefill: failed to create graph.");
            return 0;
        }
        ggml_build_forward_expand(graph, output);

        if (p.q8_fp4_activations != 0)
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
            {
                ggml_tensor* node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_MUL_MAT_ID && (p.q8_fp4_activations & fp4_activation_bit(node->src[0]->type)) != 0
                    && !ggml_prec_set_src(node, GGML_PREC_Q8, 1))
                {
                    set_last_error("MoE prefill: an FP4 product refused the q8 activation precision.");
                    return 0;
                }
            }

        // --- MoE CPU offload: host compute, or accelerator with streamed experts ---
        // An offloaded layer never gets a PERMANENT device copy of its experts.
        // How it is evaluated still depends on the batch: at decode the host
        // wins outright, but for a prefill-sized batch the upload is amortized
        // over every token in it and computing on the accelerator is several
        // times faster end to end. `stream_experts` picks the second; the branch
        // below (taken before any accelerator binding) is the first.
        const int stream_threshold = moe_offload_stream_batch_threshold();
        bool stream_experts =
            p.run_on_cpu &&
            p.allow_device_stream &&
            stream_threshold > 0 &&
            seq_len >= stream_threshold &&
            dev != nullptr && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        if (p.stream_declined != nullptr && !stream_experts)
        {
            *p.stream_declined = kStreamDeclinedNotStreamed;
            return 0;
        }

        // The host takes a few hundred rows in about the time the stream would. On a wider step, stream smaller batches of
        // this layer's expert work when the full batch does not fit.
        constexpr int kHostFallbackRows = 512;
        const bool host_fallback = p.run_on_cpu && seq_len <= kHostFallbackRows;
        // The preceding segment has already written KV and recurrent state. Shrink only this layer's token-independent
        // expert work, reusing the input and routes the segment already produced: batches of a quarter of the rows (at
        // least kHostFallbackRows), each planned again, so a batch of up to kHostFallbackRows rows that still does not fit
        // runs on the host.
        auto stream_in_batches = [&]() -> int
        {
            const int batch = std::max(kHostFallbackRows, seq_len / 4);
            for (int row = 0; row < seq_len; row += batch)
            {
                MoEFFNGraphParams part = p;
                const std::size_t values = static_cast<std::size_t>(row) * hidden_dim;
                const std::size_t routes = static_cast<std::size_t>(row) * n_used;
                part.seq_len = std::min(batch, seq_len - row);
                part.hidden_in += values;
                if (residual_mode) part.residual_in_out += values;
                else part.hidden_out += values;
                part.selected_experts += routes;
                part.routing_weights += routes;
                if (p.route_up_scales != nullptr) part.route_up_scales += routes;
                if (!moe_ffn_prefill_graph_impl(part)) return 0;
                host_read_barrier();
            }
            return 1;
        };
        if (stream_experts)
        {
            // A complete expert stack plus scratch must fit even though uploads are filtered to the experts routed in this
            // batch; where it does not, the layer's rows run on the host (a batch of up to kHostFallbackRows rows, and Spark,
            // which evaluates an offloaded layer once on the pinned device, rank 0 under TP) or in smaller batches (a wider
            // one). Every family's short step is checked: Qwen4-35B-A3B UD-Q4_K_XL with 17 GB of resident experts on a 24 GB
            // A5000 found no 480 MB for a 132-row step of four new requests, and the step failed them all. A wider batch is
            // checked too: it had allocated first and fallen back after the device refused, and DeepSeek V4.1 1214 tiered on
            // an A40 (four 8K prompts at once) asked ggml-vulkan for its last layer's whole stacks, 5.0 GiB, for each 560-row
            // replay span, 7 refused allocations a run (two driver errors each), before computing the rows on the host.
            MoeStreamMemoryPlan plan;
            const bool fits = plan_moe_stream_memory(graph, plan);
            if (p.stream_declined != nullptr)
            {
                // A tiered prompt span's cold routes go to the stream only whole, from page-locked stacks (the copies DMA from
                // the host's pages): otherwise the seam's cold path takes them, never the host or smaller batches. Locked here,
                // once the plan fits, so a layer that cannot stream locks nothing.
                if (p.stream_plan != nullptr) *p.stream_plan = plan;
                const bool fits_after = fits && (p.stream_reserve == 0 || (plan.free >= p.stream_reserve
                    && moe_stream_memory_fits(plan.required, plan.free - p.stream_reserve, plan.reusable)));
                if (!fits_after)
                {
                    *p.stream_declined = kStreamDeclinedNoRoom;
                    return 0;
                }
                // A stack locked before (at load, TSGgml_MoeTierStreamPrelock) stays usable after the budget stopped pinning.
                auto locked = [](const void* data, std::int64_t bytes) {
                    const std::size_t n = static_cast<std::size_t>(bytes);
                    return host_pin_covers(data, n) || host_pin_range(data, n);
                };
                const auto t_pin = std::chrono::steady_clock::now();
                const bool pinned = g_backend_type == BACKEND_TYPE_CUDA && !host_moe_seam_fault(kSeamFaultStreamUnpinned)
                    && locked(gate_data, gate_total_bytes) && (up_data == nullptr || locked(up_data, up_total_bytes))
                    && locked(down_data, down_total_bytes);
                if (p.stream_pin_ms != nullptr)
                    *p.stream_pin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pin).count();
                if (!pinned)
                {
                    *p.stream_declined = kStreamDeclinedNotPinned;
                    return 0;
                }
                if (p.stream_lock_only)
                    return 1;
            }
            const bool no_room = !fits && std::strcmp(plan.reason, "insufficient-headroom") == 0;
            const bool batches = !host_fallback && p.post_expert_norm == nullptr && no_room;
            // A wider batch whose plan could not be made (no reading) is still tried whole, as before.
            if (p.post_expert_norm != nullptr || host_fallback) stream_experts = fits;
            struct LastDecision { const char* reason = nullptr; std::size_t required = 0, reusable = 0; };
            static thread_local LastDecision last[TSG_MAX_DEVICES];
            auto& previous = last[tsg::g_active_rank];
            // Spark's every decision (its benchmark parses them); another family's only when its rows do not stream whole.
            const bool report = p.post_expert_norm != nullptr || !stream_experts || batches;
            if (report && (previous.reason != plan.reason || previous.required != plan.required || previous.reusable != plan.reusable))
            {
                std::fprintf(stderr, "[%s] rank=%d rows=%d decision=%s reason=%s required=%zu free=%zu reusable=%zu\n",
                    p.post_expert_norm != nullptr ? "muse-spark-stream" : "moe-stream", tsg::g_active_rank, seq_len,
                    batches ? "batches" : stream_experts ? "stream" : "cpu", plan.reason, plan.required, plan.free, plan.reusable);
                std::fflush(stderr);
                previous = { plan.reason, plan.required, plan.reusable };
            }
            if (batches) return stream_in_batches();
        }

        if (p.run_on_cpu && !stream_experts)
        {
            MoECpuGraphBinding b;
            b.post_expert_norm_t = post_expert_norm_t;
            b.hidden_t = hidden_t;
            b.hidden_out_t = hidden_out_t;
            b.post_norm_w_t = post_norm_w_t;
            b.gate_w = gate_w;
            b.up_w = up_w;
            b.down_w = down_w;
            b.ids_t = ids_t;
            b.weights_t = weights_t;
            b.gate_bias_t = gate_bias_t;
            b.up_bias_t = up_bias_t;
            b.down_bias_t = down_bias_t;
            b.route_up_scale_t = route_up_scale_t;
            b.expert_scales = expert_scales;
            b.gate_bias_dim = gate_bias_dim;
            b.hidden_bytes = hidden_bytes;
            b.out_buffer_ptr = residual_mode ? residual_in_out : hidden_out;
            return moe_ffn_execute_on_cpu(ctx, graph, p, b);
        }

        // --- Bind tensors to backend memory ---
        // hidden_in / hidden_out (or residual_in_out): try zero-copy host-pointer
        // mapping first (saves ~hidden_bytes upload + download per call on
        // Metal). The cached host-ptr buffer path reuses the same Metal buffer
        // across calls when the C# Tensor's underlying storage pointer is
        // stable.
        std::vector<BufferHandle> ephem_buffers;
        std::vector<WeightUploadInfo> uploads;
        tsg::PendingDeviceCopies pending;  // cached device copies bound below and not yet written: dropped unless committed after the upload
        bool hidden_in_zero_copy = false;
        bool hidden_out_zero_copy = false;
        // The output buffer in residual mode is the residual_in_out pointer;
        // in standalone mode it's hidden_out. Same shape (seq_len*hidden_dim
        // F32) and same kernel write pattern, so the binding code below is
        // identical.
        float* const out_buffer_ptr = residual_mode ? residual_in_out : hidden_out;

        if (dev != nullptr && hidden_bytes >= 4096)
        {
            // cacheable=false: a cached host-ptr buffer cross-pollinates with
            // every other op that touches the same C# Tensor.Storage pointer
            // (because the cache is keyed on the host data pointer, not the
            // ggml_tensor identity), and the resulting Metal buffer reuse
            // degrades scheduler decisions in practice. Pay the small per-call
            // wrap cost; the freed buffers are released by BufferHandle's
            // destructor at the end of the call.
            ggml_backend_buffer_t buf_in = nullptr;
            if (try_get_host_ptr_buffer(g_backend, dev, hidden_in, hidden_bytes, false, buf_in))
            {
                ephem_buffers.emplace_back(buf_in);
                if (ggml_backend_tensor_alloc(buf_in, hidden_t, hidden_in) == GGML_STATUS_SUCCESS)
                {
                    hidden_in_zero_copy = true;
                }
            }

            ggml_backend_buffer_t buf_out = nullptr;
            if (try_get_host_ptr_buffer(g_backend, dev, out_buffer_ptr, hidden_bytes, false, buf_out))
            {
                ephem_buffers.emplace_back(buf_out);
                if (ggml_backend_tensor_alloc(buf_out, hidden_out_t, out_buffer_ptr) == GGML_STATUS_SUCCESS)
                {
                    hidden_out_zero_copy = true;
                }
            }
        }

        // Quantized expert weights: cacheable read-only path (reused across
        // calls), falling back to host-ptr mapping or deferred upload.
        // `stream_experts` skips both shortcuts (see bind_readonly_weight_3d)
        // and records the tensor for the streamed upload below.
        // A layer the seam loop prefetched (moe_stage_prefetch_start): bind its staged stacks, stage nothing here.
        bool prefetched = false;
        if (stream_experts)
        {
            const bool has_up = !fused_gate_up && !single_projection_activation;
            ggml_backend_buffer_t pbuf = nullptr;
            std::size_t poff[3] = {}, pbytes[3] = {};
            if (stage_prefetch_take_impl(gate_data, has_up ? up_data : nullptr, down_data, pbuf, poff, pbytes)
                && pbytes[0] == ggml_nbytes(gate_w) && pbytes[2] == ggml_nbytes(down_w)
                && (!has_up || (up_w != nullptr && pbytes[1] == ggml_nbytes(up_w))))
            {
                auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(pbuf));
                prefetched = ggml_backend_tensor_alloc(pbuf, gate_w, base + poff[0]) == GGML_STATUS_SUCCESS
                    && (!has_up || ggml_backend_tensor_alloc(pbuf, up_w, base + poff[1]) == GGML_STATUS_SUCCESS)
                    && ggml_backend_tensor_alloc(pbuf, down_w, base + poff[2]) == GGML_STATUS_SUCCESS;
                if (!prefetched)
                {
                    set_last_error("MoE prefill: could not bind the prefetched expert stacks.");
                    return 0;
                }
            }
        }
        if (!prefetched && stream_experts)
        {
            const bool has_up = !fused_gate_up && !single_projection_activation;
            const std::size_t want[3] = {ggml_nbytes(gate_w), has_up && up_w != nullptr ? ggml_nbytes(up_w) : 0,
                                         ggml_nbytes(down_w)};
            ggml_backend_buffer_t sbuf = nullptr;
            std::size_t soff[3] = {};
            if (stage_prefetch_borrow_impl(want, sbuf, soff))
            {
                // Allocated here, so the graph's allocator leaves them out; the uploads below write the routed
                // experts' ranges straight into them.
                auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(sbuf));
                if (ggml_backend_tensor_alloc(sbuf, gate_w, base + soff[0]) != GGML_STATUS_SUCCESS
                    || (want[1] > 0 && ggml_backend_tensor_alloc(sbuf, up_w, base + soff[1]) != GGML_STATUS_SUCCESS)
                    || ggml_backend_tensor_alloc(sbuf, down_w, base + soff[2]) != GGML_STATUS_SUCCESS)
                {
                    set_last_error("MoE prefill: could not bind the expert staging buffer.");
                    return 0;
                }
            }
        }
        if (!prefetched)
        {
        bind_readonly_weight_3d(ctx, g_backend, dev, gate_data,
            static_cast<std::size_t>(gate_total_bytes), gate_w, uploads, ephem_buffers,
            stream_experts, &pending);
        if (!fused_gate_up && !single_projection_activation)
        {
            bind_readonly_weight_3d(ctx, g_backend, dev, up_data,
                static_cast<std::size_t>(up_total_bytes), up_w, uploads, ephem_buffers,
                stream_experts, &pending);
        }
        bind_readonly_weight_3d(ctx, g_backend, dev, down_data,
            static_cast<std::size_t>(down_total_bytes), down_w, uploads, ephem_buffers,
            stream_experts, &pending);
        }

        // Allocate any tensors not bound above (hidden in/out fallback, ids,
        // weights, biases, and all per-graph intermediates) into the persistent,
        // reused gallocr buffer rather than a FRESH device buffer per call. A
        // per-call alloc+free of the multi-hundred-MB MoE scratch fragments VRAM
        // and — on the near-full 16 GB GPU this MoE model runs on — forces the
        // device-resident expert-weight copies to be evicted and re-streamed every
        // forward (the 40×/forward alloc churn was the dominant prefill cost).
        // The reused buffer is grown once to the largest seen graph and kept; it's
        // shared across ops but prefill is serialized under the GPU compute lock.
        // Falls back to per-call allocation when the backend has no reuse path.
        BufferHandle backend_buffer(nullptr);
        // A streamed layer's expert stacks, input and routes are leaves this graph's allocator places (the prefetch's
        // staging buffer aside): kept for the whole graph. Freed after their last read, the allocator put the following
        // nodes over them, and ggml-cuda's fused gate/up/GLU MMQ kernel (one kernel for the three nodes) then wrote the
        // GLU output over the gate stack while still reading it: ggml's fusion overlap check skips leaves, which it takes
        // for weights in their own buffers. Qwen4-35B-A3B UD-IQ4_XS with --n-cpu-moe 20 on an A5000: every prompt of 128
        // rows or more decoded NaN. Graph outputs are never freed, so nothing is placed over them.
        if (stream_experts)
            for (ggml_tensor* leaf : { hidden_t, gate_w, up_w, down_w, ids_t, weights_t })
                if (leaf != nullptr) ggml_set_output(leaf);
        // A streamed offload graph runs BETWEEN two slices of the outer
        // whole-model graph, whose tensors are placed in the shared reuse
        // allocator; re-planning that allocator here would move them out from
        // under the nodes still to come. Use the allocator kept for this path.
        const bool graph_allocated = stream_experts
            ? alloc_graph_moe_stream_gallocr(graph)
            : alloc_graph_reuse_gallocr(graph);
        if (!graph_allocated)
        {
            backend_buffer.value = ggml_backend_alloc_ctx_tensors(ctx, g_backend);
            if (backend_buffer.value == nullptr)
            {
                if (stream_experts)
                {
                    if (p.stream_declined != nullptr)
                    {
                        *p.stream_declined = kStreamDeclinedNoRoom;
                        return 0;
                    }
                    if (host_fallback)
                    {
                        MoEFFNGraphParams on_host = p;
                        on_host.allow_device_stream = false;
                        return moe_ffn_prefill_graph_impl(on_host);
                    }
                    // The plan found room (or had no reading) and the device still refused.
                    return stream_in_batches();
                }
                set_last_error("MoE prefill: failed to allocate backend buffer for graph tensors.");
                return 0;
            }
        }
        // Drain pending GPU work before the upcoming CPU memcpys so we don't
        // race with in-flight zero-copy GPU writes targeting `hidden_in` /
        // `selected_experts` / `routing_weights` from the previous op.
        host_read_barrier();

        // TS_HOST_MOE_TIMING=1 covers the streamed path too: "how many bytes
        // crossed the bus and how long the graph took" is the whole story of an
        // offloaded prefill, and it is the number to watch when tuning
        // TS_HOST_MOE_DEVICE_MIN_BATCH.
        static const bool s_stream_timing = []() {
            const char* e = std::getenv("TS_HOST_MOE_TIMING");
            return e != nullptr && e[0] == '1';
        }();
        const auto t_upload = std::chrono::steady_clock::now();
        std::size_t streamed_bytes = 0;

        ExpertRuns expert_runs;
        if (stream_experts)
        {
            const std::size_t id_count =
                static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(n_used);
            build_expert_runs(selected_experts, id_count, num_experts, expert_runs);
        }

        for (const WeightUploadInfo& u : uploads)
        {
            if (!u.needs_upload || u.tensor == nullptr || u.host_data == nullptr || u.bytes == 0)
                continue;
            if (stream_experts &&
                (u.tensor == gate_w || u.tensor == up_w || u.tensor == down_w))
            {
                // A tiered layer's fixed slots already hold its hottest experts.
                const MoeHotTier* tier = moe_hot_tier_find(gate_data);
                const int part = u.tensor == gate_w ? 0 : u.tensor == up_w ? 1 : 2;
                streamed_bytes += stream_expert_weight(
                    g_backend, u.tensor, u.host_data, u.bytes, num_experts, expert_runs, tier, part);
            }
            else
            {
                ggml_backend_tensor_set(u.tensor, u.host_data, 0, u.bytes);
            }
        }
        pending.commit();

        if (!hidden_in_zero_copy)
        {
            ggml_backend_tensor_set(hidden_t, hidden_in, 0, hidden_bytes);
        }

        // In residual mode the kernel reads the residual value out of
        // hidden_out_t (so it can add the normed MoE result to it). When the
        // backend buffer is host-mapped we already see the caller's data; if
        // not, we have to push the residual to device first.
        if (residual_mode && !hidden_out_zero_copy)
        {
            ggml_backend_tensor_set(hidden_out_t, residual_in_out, 0, hidden_bytes);
        }

        // post_ffw_norm_2.weight is small (hidden_dim * 4B). Upload directly
        // each call - reusing the cacheable-tensor path for it would require
        // the C# layer to keep the pointer stable across the model's lifetime
        // and to use a separate ggml_tensor identity per layer to avoid
        // cross-layer aliasing in the buffer cache. Easier and just as cheap
        // to push the few KB over the bus on every call.
        if (post_norm_w_t != nullptr)
        {
            ggml_backend_tensor_set(post_norm_w_t, post_norm_w, 0,
                static_cast<std::size_t>(hidden_dim) * sizeof(float));
        }

        // ids and routing weights are always small; copy from C# host arrays.
        if (post_expert_norm_t != nullptr)
            ggml_backend_tensor_set(post_expert_norm_t, p.post_expert_norm, 0,
                static_cast<std::size_t>(hidden_dim) * sizeof(float));
        ggml_backend_tensor_set(ids_t, selected_experts, 0,
            static_cast<std::size_t>(seq_len) *
            static_cast<std::size_t>(n_used) * sizeof(std::int32_t));
        ggml_backend_tensor_set(weights_t, routing_weights, 0,
            static_cast<std::size_t>(seq_len) *
            static_cast<std::size_t>(n_used) * sizeof(float));
        if (route_up_scale_t != nullptr)
            ggml_backend_tensor_set(route_up_scale_t, p.route_up_scales, 0,
                static_cast<std::size_t>(seq_len) *
                static_cast<std::size_t>(n_used) * sizeof(float));
        upload_expert_scales(expert_scales, p);

        // Per-expert biases: small (n_experts × ffn_dim or hidden_dim × 4 bytes).
        // Upload directly from the caller's host arrays each call.
        if (gate_bias_t != nullptr)
        {
            ggml_backend_tensor_set(gate_bias_t, gate_bias, 0,
                static_cast<std::size_t>(gate_bias_dim) *
                static_cast<std::size_t>(num_experts) * sizeof(float));
        }
        if (up_bias_t != nullptr)
        {
            ggml_backend_tensor_set(up_bias_t, up_bias, 0,
                static_cast<std::size_t>(n_ff) *
                static_cast<std::size_t>(num_experts) * sizeof(float));
        }
        if (down_bias_t != nullptr)
        {
            ggml_backend_tensor_set(down_bias_t, down_bias, 0,
                static_cast<std::size_t>(hidden_dim) *
                static_cast<std::size_t>(num_experts) * sizeof(float));
        }

        const auto t_compute = std::chrono::steady_clock::now();
        // A plain streamed layer of Q2_0 experts on Metal: Strata's grouped expert GEMM (tsm::moe_mm_encode) on the
        // staged stacks instead of the graph's three MUL_MAT_ID - gate, up and SwiGLU in one pass on the matrix units,
        // the down projection, then each token's weighted sum in route order into hidden_out_t.
        bool experts_on_tsm = false;
#if defined(TSG_GGML_USE_METAL)
        if (stream_experts && standalone_mode && activation_type == 0 && up_w != nullptr && !fused_gate_up
            && !single_projection_activation && gate_bias_t == nullptr && up_bias_t == nullptr && down_bias_t == nullptr
            && post_expert_norm_t == nullptr && route_up_scale_t == nullptr && !expert_scales[0] && !expert_scales[1] && !expert_scales[2]
            && tsm::moe_mm_supported(g_backend, gate_type, up_type, down_type, hidden_dim, n_ff, num_experts, n_used))
        {
            experts_on_tsm = tsm::moe_mm_encode(g_backend, hidden_t, ids_t, weights_t, gate_w, up_w, down_w, hidden_out_t,
                seq_len, hidden_dim, n_ff, num_experts, n_used, true, swiglu_limit);
            if (!experts_on_tsm)
            {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true))
                    std::fprintf(stderr, "[tsm] prompt experts fall back to MUL_MAT_ID: %s\n", g_last_error.c_str());
            }
        }
#endif
        ggml_status status = experts_on_tsm ? GGML_STATUS_SUCCESS : tsg::compute_graph(g_backend, graph);
        if (status != GGML_STATUS_SUCCESS)
        {
            set_last_error("MoE prefill: ggml_backend_graph_compute failed.");
            return 0;
        }
        if (p.stream_bytes != nullptr) *p.stream_bytes = streamed_bytes;
        if (s_stream_timing && stream_experts)
        {
            const auto t_end = std::chrono::steady_clock::now();
            static thread_local double acc_up = 0.0, acc_gpu = 0.0, acc_mb = 0.0;
            static thread_local int acc_calls = 0;
            acc_up += std::chrono::duration<double, std::milli>(t_compute - t_upload).count();
            acc_gpu += std::chrono::duration<double, std::milli>(t_end - t_compute).count();
            acc_mb += streamed_bytes / 1048576.0;
            if (++acc_calls % 30 == 0)
            {
                std::fprintf(stderr,
                    "[HOSTMOE-STREAM] seq=%d calls=%d experts=%d/%d bytes=%.0f MiB issue=%.1f ms (%.1f GB/s) gpu=%.1f ms pinned=%.1f GiB\n",
                    seq_len, acc_calls, expert_runs.used, num_experts, acc_mb,
                    acc_up, acc_mb / 1024.0 / (acc_up / 1000.0), acc_gpu,
                    host_pinned_bytes() / 1073741824.0);
                std::fflush(stderr);
                acc_up = acc_gpu = acc_mb = 0.0;
            }
        }

        // Result publish. With a zero-copy host-mapped output buffer, the
        // backend has already written into the host-visible memory and we
        // only need to mark pending GPU work for the next host barrier.
        // Otherwise queue an async blit download (Metal) or sync+copy back.
        // out_buffer_ptr is hidden_out (standalone) or residual_in_out
        // (residual mode); the kernel wrote into the same backend tensor
        // (hidden_out_t) in both cases so the finalize path is identical.
        if (hidden_out_zero_copy)
        {
            finalize_compute(true, hidden_out_t, out_buffer_ptr, hidden_bytes);
        }
        else
        {
            finalize_compute_with_download(hidden_out_t, out_buffer_ptr, hidden_bytes);
        }

        clear_last_error();
        return 1;
    }

    // Backwards-compatible thin wrapper: invokes the unified graph builder
    // in standalone mode (writes moe_out to a dedicated buffer, no residual
    // fold). Kept for the existing call sites in C# (Qwen 3.5 / GPT-OSS /
    // the original Gemma 4 MoE non-residual path) that haven't been
    // restructured to pass a residual tensor.
    // ---- Prompt-width offloaded layers streamed in expert groups (discrete devices) ----
    //
    // A prompt-sized batch on an offloaded layer runs on the accelerator with its routed experts streamed in
    // (moe_ffn_prefill_graph_impl, stream_experts): the layer's WHOLE gate, up and down stacks were leaves of that graph,
    // placed by the rank's persistent moe-stream allocator with the chunk's MUL_MAT_ID scratch, and kept for the
    // process. DeepSeek V4.1 1017 on four A40s (--n-cpu-moe 2): 3.6 GiB of stacks a layer, ~4.8 GiB more on each
    // hosting stage once a prompt ran, where the legacy engine (its host experts on the ggml CPU backend) grew 0.45 GiB.
    //
    // Here the stacks go to the device a group of experts at a time, through one staging buffer of at most
    // kGroupedStagingBytes a rank. The chunk's input rows are uploaded once; each group gathers the rows of the routes
    // that name one of its experts (a route at a time: no product of a route outside the group), runs the same nodes on
    // them as the whole-stack graph (gate and up MUL_MAT_ID, the activation, down, the route weight), and writes each
    // route's weighted output to that route's row of a [hidden, n_used, rows] tensor (SET_ROWS). The routes are summed
    // last, by the whole-stack graph's own aggregation (build_expert_aggregation: route 0 + route 1, then + route 2, ...),
    // and downloaded once. The bytes streamed are the same: the routed experts' ranges. Only the plain layouts take it
    // (separate gate and up, no biases, no per-route scales); a tiered layer, unified memory and a stack within the
    // staging bound keep the whole-stack graph.
    namespace
    {
        constexpr std::size_t kGroupedStagingBytes = std::size_t(512) << 20;
        // A group's MUL_MAT_ID batch is padded to this many routes (weight 0, written to scratch rows): ggml-cuda takes a
        // vector kernel for a batch of up to 8 tokens and MMQ above, as the whole-stack graph of a prompt always does.
        constexpr int kGroupedMinRoutes = 32;

        struct GroupedStreamSlot
        {
            std::mutex mutex;
            ggml_backend_t backend = nullptr;
            ggml_backend_buffer_t staging = nullptr;   // one group's gate, up and down stacks
            std::size_t staging_size = 0;
            ggml_backend_buffer_t io = nullptr;        // the chunk's input rows, its routes' outputs and the summed output
            std::size_t io_size = 0;
        };
        GroupedStreamSlot g_grouped_slots[TSG_MAX_DEVICES];
        std::atomic<long long> g_grouped_calls{0};
        std::atomic<long long> g_grouped_shrunk{0};   // grouped streams that took smaller groups than they wanted

        bool grouped_buffer(ggml_backend_t backend, ggml_backend_buffer_t& buf, std::size_t& size, std::size_t want)
        {
            if (buf != nullptr && size >= want) return true;
            if (buf != nullptr) ggml_backend_buffer_free(buf);
            buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), want);
            size = buf != nullptr ? want : 0;
            return buf != nullptr;
        }

        std::size_t grouped_align(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }
    }

    // Experts a group of a prompt-width offloaded layer takes (0: the layer keeps the whole-stack graph), within
    // `staging_bytes` (0: kGroupedStagingBytes); `force` takes it whatever the stack's size (tests).
    int moe_grouped_experts_per_group(const MoEFFNGraphParams& p, std::size_t staging_bytes, bool force)
    {
        if (!p.run_on_cpu || !p.allow_device_stream || p.hidden_out == nullptr || p.residual_in_out != nullptr
            || g_backend == nullptr || (g_backend_type != BACKEND_TYPE_CUDA && g_backend_type != BACKEND_TYPE_VULKAN))
            return 0;
        const int threshold = moe_offload_stream_batch_threshold();
        if (threshold <= 0 || p.seq_len < threshold || p.num_experts <= 1 || p.n_used <= 0)
            return 0;
        if (p.activation_type != MOE_ACT_SWIGLU_SPLIT && p.activation_type != MOE_ACT_SWIGLU_OAI
            && p.activation_type != MOE_ACT_GEGLU_SPLIT)
            return 0;
        if (p.up_data == nullptr || p.gate_bias != nullptr || p.up_bias != nullptr || p.down_bias != nullptr
            || p.route_up_scales != nullptr || p.post_expert_norm != nullptr
            || p.expert_scales[0] != nullptr || p.expert_scales[1] != nullptr || p.expert_scales[2] != nullptr || p.q8_fp4_activations != 0)
            return 0;
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev == nullptr || !prefers_device_local_cache(dev) || moe_hot_tier_find(p.gate_data) != nullptr)
            return 0;
        const std::int64_t n = p.num_experts;
        if (p.gate_total_bytes % n != 0 || p.up_total_bytes % n != 0 || p.down_total_bytes % n != 0)
            return 0;
        const std::size_t per_expert = static_cast<std::size_t>((p.gate_total_bytes + p.up_total_bytes + p.down_total_bytes) / n);
        const std::size_t total = per_expert * static_cast<std::size_t>(n);
        const std::size_t bound = staging_bytes > 0 ? staging_bytes : kGroupedStagingBytes;
        if (!force && total <= bound)
            return 0;
        const std::size_t per_group = std::max<std::size_t>(1, bound / std::max<std::size_t>(per_expert, 1));
        return static_cast<int>(std::min<std::size_t>(per_group, static_cast<std::size_t>(n)));
    }

    // The grouped evaluation (see above). 1 on success; 0 with the error set.
    int moe_ffn_stream_grouped_impl(const MoEFFNGraphParams& p, int experts_per_group)
    {
        if (!ensure_backend()) return 0;
        const int seq = p.seq_len, hidden = p.hidden_dim, n_used = p.n_used, n_exp = p.num_experts;
        int epg = std::max(1, std::min(experts_per_group, n_exp));
        const std::size_t gs = static_cast<std::size_t>(p.gate_total_bytes / n_exp);
        const std::size_t us = static_cast<std::size_t>(p.up_total_bytes / n_exp);
        const std::size_t ds = static_cast<std::size_t>(p.down_total_bytes / n_exp);
        const std::size_t route_rows = static_cast<std::size_t>(n_used) * static_cast<std::size_t>(seq);
        const auto t_begin = std::chrono::steady_clock::now();

        GroupedStreamSlot& slot = g_grouped_slots[tsg::g_active_rank];
        std::lock_guard<std::mutex> slot_lock(slot.mutex);
        if (slot.backend != g_backend)
        {
            // A new backend (model reload): the old one freed its buffers on teardown (moe_ffn_host_release).
            slot.staging = nullptr; slot.staging_size = 0;
            slot.io = nullptr; slot.io_size = 0;
            slot.backend = g_backend;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        const std::size_t align = std::max<std::size_t>(ggml_backend_buft_get_alignment(buft), 256);

        // The persistent tensors: the chunk's input rows, every route's weighted output (and the padding routes' scratch
        // rows), the summed output; one group's stacks.
        ContextHandle fixed(ggml_init({ ggml_tensor_overhead() * 8 + 1024, nullptr, true }));
        if (fixed.value == nullptr) { set_last_error("MoE grouped stream: context failed."); return 0; }
        ggml_tensor* x_t = ggml_new_tensor_2d(fixed.value, GGML_TYPE_F32, hidden, seq);
        ggml_tensor* acc_t = ggml_new_tensor_2d(fixed.value, GGML_TYPE_F32, hidden,
            static_cast<std::int64_t>(route_rows) + kGroupedMinRoutes);
        ggml_tensor* out_t = ggml_new_tensor_2d(fixed.value, GGML_TYPE_F32, hidden, seq);
        ggml_tensor* gate_w = ggml_new_tensor_3d(fixed.value, static_cast<ggml_type>(p.gate_type), p.gate_ne0, p.gate_ne1, epg);
        ggml_tensor* up_w = ggml_new_tensor_3d(fixed.value, static_cast<ggml_type>(p.up_type), p.up_ne0, p.up_ne1, epg);
        ggml_tensor* down_w = ggml_new_tensor_3d(fixed.value, static_cast<ggml_type>(p.down_type), p.down_ne0, p.down_ne1, epg);
        if (gate_w->nb[2] != gs || up_w->nb[2] != us || down_w->nb[2] != ds)
        {
            set_last_error("MoE grouped stream: an expert stack's stride is not its bytes per expert.");
            return 0;
        }
        const std::size_t io_off[3] = { 0, grouped_align(ggml_backend_buft_get_alloc_size(buft, x_t), align),
            0 };
        const std::size_t io_acc_end = io_off[1] + grouped_align(ggml_backend_buft_get_alloc_size(buft, acc_t), align);
        const std::size_t io_size = io_acc_end + grouped_align(ggml_backend_buft_get_alloc_size(buft, out_t), align);
        // One group's stacks of `k` experts: gate, then up, then down (the bytes a buffer type allocates for each, which on
        // ggml-cuda pads a quantized stack's last row).
        std::size_t st_off[3] = { 0, 0, 0 }, st_up_end = 0, st_size = 0;
        auto size_staging = [&](int k) -> bool
        {
            ContextHandle sizing(ggml_init({ ggml_tensor_overhead() * 4 + 256, nullptr, true }));
            if (sizing.value == nullptr) return false;
            ggml_tensor* g = ggml_new_tensor_3d(sizing.value, static_cast<ggml_type>(p.gate_type), p.gate_ne0, p.gate_ne1, k);
            ggml_tensor* u = ggml_new_tensor_3d(sizing.value, static_cast<ggml_type>(p.up_type), p.up_ne0, p.up_ne1, k);
            ggml_tensor* d = ggml_new_tensor_3d(sizing.value, static_cast<ggml_type>(p.down_type), p.down_ne0, p.down_ne1, k);
            st_off[1] = grouped_align(ggml_backend_buft_get_alloc_size(buft, g), align);
            st_up_end = st_off[1] + grouped_align(ggml_backend_buft_get_alloc_size(buft, u), align);
            st_size = st_up_end + grouped_align(ggml_backend_buft_get_alloc_size(buft, d), align);
            return true;
        };
        if (!size_staging(epg))
        {
            set_last_error("MoE grouped stream: context failed.");
            return 0;
        }
        if (!grouped_buffer(g_backend, slot.io, slot.io_size, io_size))
        {
            set_last_error("MoE grouped stream: the device could not allocate the staging buffers.");
            return 0;
        }
        // A device without room for a whole group's staging streams smaller groups, down to one expert, as the tiered
        // layers' cold routes do (moe_ffn_device_routes_impl): the same routes and bytes in more, smaller uploads. A prompt
        // step of Qwen4-35B-A3B UD-Q4_K_M at MAX_CONTEXT=262144 with 12.4 GB of an A5000 free (every routed expert on the
        // host) had no room for the 512 MiB group and failed its request with HTTP 500; v2026.12.07 aborted the server there.
        const int wanted = epg;
        while (tsg::host_moe_seam_fault(tsg::kSeamFaultGroupedStagingAlloc)
               || !grouped_buffer(g_backend, slot.staging, slot.staging_size, st_size))
        {
            const int fewer = std::max(1, epg / 2);
            if (epg <= 1 || !size_staging(fewer))
            {
                set_last_error("MoE grouped stream: the device could not allocate the staging buffers.");
                return 0;
            }
            epg = fewer;
        }
        if (epg < wanted)
        {
            static std::atomic<bool> s_warned{false};
            if (!s_warned.exchange(true))
            {
                std::fprintf(stderr, "[moe-offload] a prompt step's streamed experts found no device room for a group of %d "
                    "experts; they stream in groups of %d (%.1f MiB of staging) instead, which uploads the same bytes in more, "
                    "smaller copies. Said once per process.\n", wanted, epg, st_size / 1048576.0);
                std::fflush(stderr);
            }
            g_grouped_shrunk.fetch_add(1, std::memory_order_relaxed);
        }
        auto* io_base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(slot.io));
        auto* st_base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(slot.staging));
        if (ggml_backend_tensor_alloc(slot.io, x_t, io_base + io_off[0]) != GGML_STATUS_SUCCESS
            || ggml_backend_tensor_alloc(slot.io, acc_t, io_base + io_off[1]) != GGML_STATUS_SUCCESS
            || ggml_backend_tensor_alloc(slot.io, out_t, io_base + io_acc_end) != GGML_STATUS_SUCCESS)
        {
            set_last_error("MoE grouped stream: could not bind the chunk's tensors.");
            return 0;
        }

        // Queued device work may still read the shared buffers; then the chunk's rows go up once.
        host_read_barrier();
        ggml_backend_tensor_set(x_t, p.hidden_in, 0, static_cast<std::size_t>(hidden) * seq * sizeof(float));

        // Every route by group, in route order (row, then slot).
        const int n_groups = (n_exp + epg - 1) / epg;
        std::vector<int> group_count(static_cast<std::size_t>(n_groups) + 1, 0);
        for (std::size_t r = 0; r < route_rows; ++r)
        {
            const int e = p.selected_experts[r];
            if (e < 0 || e >= n_exp)
            {
                set_last_error("MoE grouped stream: a routed expert id is outside the layer.");
                return 0;
            }
            ++group_count[static_cast<std::size_t>(e / epg) + 1];
        }
        for (int g = 0; g < n_groups; ++g) group_count[static_cast<std::size_t>(g) + 1] += group_count[static_cast<std::size_t>(g)];
        std::vector<std::int32_t> by_group(route_rows);
        {
            std::vector<int> fill(group_count.begin(), group_count.end() - 1);
            for (std::size_t r = 0; r < route_rows; ++r)
                by_group[static_cast<std::size_t>(fill[static_cast<std::size_t>(p.selected_experts[r] / epg)]++)] = static_cast<std::int32_t>(r);
        }

        std::vector<std::int32_t> rows, dst, ids;
        std::vector<float> weights;
        std::size_t streamed = 0;
        for (int g = 0; g < n_groups; ++g)
        {
            const int begin = group_count[static_cast<std::size_t>(g)], end = group_count[static_cast<std::size_t>(g) + 1];
            if (end == begin) continue;
            const int e0 = g * epg, ng = std::min(epg, n_exp - e0);
            const int routes = end - begin, padded = std::max(routes, kGroupedMinRoutes);
            rows.assign(static_cast<std::size_t>(padded), 0);
            dst.resize(static_cast<std::size_t>(padded));
            ids.assign(static_cast<std::size_t>(padded), 0);
            weights.assign(static_cast<std::size_t>(padded), 0.0f);
            for (int j = 0; j < routes; ++j)
            {
                const std::int32_t r = by_group[static_cast<std::size_t>(begin + j)];
                rows[static_cast<std::size_t>(j)] = r / n_used;
                dst[static_cast<std::size_t>(j)] = r;
                ids[static_cast<std::size_t>(j)] = p.selected_experts[r] - e0;
                weights[static_cast<std::size_t>(j)] = p.routing_weights[r];
            }
            for (int j = routes; j < padded; ++j)
            {
                // Padding: row 0 through the group's first routed expert, weight 0, into a scratch row past the routes.
                ids[static_cast<std::size_t>(j)] = ids[0];
                dst[static_cast<std::size_t>(j)] = static_cast<std::int32_t>(route_rows) + (j - routes);
            }

            PooledContextHandle context;
            if (!context.init(ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(64, false) + 4096))
            {
                set_last_error("MoE grouped stream: graph context failed.");
                return 0;
            }
            ggml_context* ctx = context.value;
            ggml_tensor* gw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.gate_type), p.gate_ne0, p.gate_ne1, ng);
            ggml_tensor* uw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.up_type), p.up_ne0, p.up_ne1, ng);
            ggml_tensor* dw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.down_type), p.down_ne0, p.down_ne1, ng);
            if (ggml_backend_tensor_alloc(slot.staging, gw, st_base + st_off[0]) != GGML_STATUS_SUCCESS
                || ggml_backend_tensor_alloc(slot.staging, uw, st_base + st_off[1]) != GGML_STATUS_SUCCESS
                || ggml_backend_tensor_alloc(slot.staging, dw, st_base + st_up_end) != GGML_STATUS_SUCCESS)
            {
                set_last_error("MoE grouped stream: could not bind a group's stacks.");
                return 0;
            }
            ggml_tensor* rows_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
            ggml_tensor* ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, padded);
            ggml_tensor* w_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, padded);
            ggml_tensor* dst_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
            for (ggml_tensor* t : { rows_t, ids_t, w_t, dst_t }) { ggml_set_input(t); ggml_set_output(t); }

            // The whole-stack graph's nodes, a route a row: [hidden, 1, routes] in, [hidden, 1, routes] weighted out.
            ggml_tensor* cur = ggml_reshape_3d(ctx, ggml_get_rows(ctx, x_t, rows_t), hidden, 1, padded);
            ggml_tensor* gate = tsg_mul_mat_id(ctx, gw, cur, ids_t);
            ggml_tensor* up = tsg_mul_mat_id(ctx, uw, cur, ids_t);
            ggml_tensor* act = nullptr;
            switch (p.activation_type)
            {
                case MOE_ACT_SWIGLU_SPLIT:
                    if (p.swiglu_limit > 0.0f)
                    {
                        gate = ggml_clamp(ctx, gate, -INFINITY, p.swiglu_limit);
                        up = ggml_clamp(ctx, up, -p.swiglu_limit, p.swiglu_limit);
                    }
                    act = ggml_swiglu_split(ctx, gate, up);
                    break;
                case MOE_ACT_SWIGLU_OAI: act = ggml_swiglu_oai(ctx, gate, up, p.oai_alpha, p.oai_limit); break;
                default: act = ggml_geglu_split(ctx, gate, up); break;
            }
            ggml_tensor* weighted = ggml_mul(ctx, tsg::activation_may_pass_half(p.activation_type == MOE_ACT_SWIGLU_OAI, p.swiglu_limit)
                ? tsg::unnormalized_mul_mat_id(ctx, dw, act, ids_t) : tsg_mul_mat_id(ctx, dw, act, ids_t), w_t);
            ggml_tensor* written = ggml_set_rows(ctx, acc_t, ggml_reshape_2d(ctx, weighted, hidden, padded), dst_t);
            if (written == nullptr)
            {
                set_last_error("MoE grouped stream: a group's nodes could not be built.");
                return 0;
            }
            ggml_set_output(written);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 64, false);
            ggml_build_forward_expand(graph, written);
            // Between two slices of the whole-model graph, as the whole-stack graph: the allocator kept for this path.
            if (!alloc_graph_moe_stream_gallocr(graph))
            {
                set_last_error("MoE grouped stream: could not allocate a group's graph.");
                return 0;
            }
            ggml_backend_tensor_set(rows_t, rows.data(), 0, rows.size() * sizeof(std::int32_t));
            ggml_backend_tensor_set(ids_t, ids.data(), 0, ids.size() * sizeof(std::int32_t));
            ggml_backend_tensor_set(w_t, weights.data(), 0, weights.size() * sizeof(float));
            ggml_backend_tensor_set(dst_t, dst.data(), 0, dst.size() * sizeof(std::int32_t));
            ExpertRuns runs;
            build_expert_runs(ids.data(), ids.size(), ng, runs);
            streamed += stream_expert_weight(g_backend, gw, static_cast<const std::uint8_t*>(p.gate_data) + e0 * gs, ng * gs, ng, runs);
            streamed += stream_expert_weight(g_backend, uw, static_cast<const std::uint8_t*>(p.up_data) + e0 * us, ng * us, ng, runs);
            streamed += stream_expert_weight(g_backend, dw, static_cast<const std::uint8_t*>(p.down_data) + e0 * ds, ng * ds, ng, runs);
            if (tsg::compute_graph(g_backend, graph) != GGML_STATUS_SUCCESS)
            {
                set_last_error("MoE grouped stream: a group's compute failed.");
                return 0;
            }
        }

        // The routes summed as the whole-stack graph sums them, then the one download.
        PooledContextHandle context;
        if (!context.init(ggml_tensor_overhead() * (static_cast<std::size_t>(n_used) * 2 + 8) + ggml_graph_overhead_custom(64, false) + 4096))
        {
            set_last_error("MoE grouped stream: graph context failed.");
            return 0;
        }
        ggml_context* ctx = context.value;
        ggml_tensor* routes3 = ggml_view_3d(ctx, acc_t, hidden, n_used, seq, acc_t->nb[1],
            acc_t->nb[1] * static_cast<std::size_t>(n_used), 0);
        ggml_tensor* summed = build_expert_aggregation(ctx, routes3, hidden, n_used, seq);
        ggml_tensor* output = summed != nullptr ? ggml_cpy(ctx, summed, out_t) : nullptr;
        if (output == nullptr)
        {
            set_last_error("MoE grouped stream: the routes' sum could not be built.");
            return 0;
        }
        ggml_set_output(output);
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(graph, output);
        if (!alloc_graph_moe_stream_gallocr(graph) || tsg::compute_graph(g_backend, graph) != GGML_STATUS_SUCCESS)
        {
            set_last_error("MoE grouped stream: the routes' sum failed.");
            return 0;
        }
        finalize_compute_with_download(out_t, p.hidden_out, static_cast<std::size_t>(hidden) * seq * sizeof(float));
        g_grouped_calls.fetch_add(1, std::memory_order_relaxed);

        static const bool s_timing = []() { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] == '1'; }();
        if (s_timing)
        {
            static thread_local double acc_ms = 0.0, acc_mb = 0.0;
            static thread_local int acc_calls = 0;
            acc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin).count();
            acc_mb += streamed / 1048576.0;
            if (++acc_calls % 30 == 0)
            {
                std::fprintf(stderr, "[HOSTMOE-GROUPED] rank=%d seq=%d calls=%d groups=%d of %d experts staging=%.0f MiB io=%.0f MiB "
                    "bytes=%.0f MiB %.1f ms (%.1f GB/s)\n", tsg::g_active_rank, seq, acc_calls, n_groups, epg,
                    slot.staging_size / 1048576.0, slot.io_size / 1048576.0, acc_mb, acc_ms, acc_mb / 1024.0 / (acc_ms / 1000.0));
                std::fflush(stderr);
                acc_ms = acc_mb = 0.0;
            }
        }
        clear_last_error();
        return 1;
    }

    void moe_pinned_conveyor_release();

    // Set when the prompt split staged experts on the device since the last release (moe_prompt_cold_release_device).
    std::atomic<bool> g_prompt_cold_device_used{false};

    void moe_grouped_stream_release()
    {
        moe_pinned_conveyor_release();
        for (GroupedStreamSlot& slot : g_grouped_slots)
        {
            std::lock_guard<std::mutex> lock(slot.mutex);
            if (slot.staging != nullptr) ggml_backend_buffer_free(slot.staging);
            if (slot.io != nullptr) ggml_backend_buffer_free(slot.io);
            slot.staging = nullptr; slot.staging_size = 0;
            slot.io = nullptr; slot.io_size = 0;
            slot.backend = nullptr;
        }
    }

    // ---- A tiered layer's prompt-width cold routes on a discrete device ----
    //
    // A prompt span of a layer whose experts a device tier partly holds: the tier's routes run on the device from its slots
    // (host_moe_build_hot_part, in the next segment); the rest, the cold routes, are computed here, each cold expert read once
    // for the span. By default every cold expert is streamed to the device through Magnitude's prompt conveyor
    // (moe_routes_on_device). TS_HOST_MOE_PROMPT_COLD=split takes Magnitude's split of a step's misses between the device and
    // the host instead (magnitudedev/magnitude, Apache-2.0, inference/engine/cost-model/src/expert_lines.rs
    // ExpertLines::serve_decode): the experts ordered fewest routes first, the host takes the first C, the device streams
    // the rest, and C minimises max(T_device(N - C), T_host(C)) under costs measured on this machine (an expert on the device
    // costs its bytes, one on the host its routes); both sides run at once, the host on a worker thread with the ggml CPU
    // backend over the mapped stacks (moe_routes_on_host). Not the default: the assignment follows timing, so a route's
    // arithmetic, and greedy text at a near-tie, varies from run to run. Either way each route is computed once (one route a
    // row, no padding routes) and its weighted output summed into its row in the row's route order.
    //
    // Before: a span wider than the tier splits (127 rows on ggml_cuda) left the tier unused and ran EVERY route on the
    // ggml CPU backend (the whole-stack stream does not fit beside a tier); a narrower one ran its cold routes with the
    // decode kernel in blocks of 8 rows, each block reading its experts again. DeepSeek V4.1 GSQ-RCO IQ2_XXS on an A40
    // (40 tiered layers, 78% of routes held): see artifacts/magnitude-port/dsv41-gaps-report.md.
    //
    // TS_HOST_MOE_PROMPT_COLD: device (default: every cold expert streamed, reproducible arithmetic), split (the measured
    // device/host split), host (every cold expert on the host), 0 (off: the decode kernel's blocks / the ggml CPU graph as
    // before). Read per call.

    // Wrap host memory as a ggml CPU buffer holding `t` at `data` (moe_ffn_execute_on_cpu's alignment rule: an aligned
    // window that contains the tensor, the tensor at its true address).
    bool wrap_host_tensor(std::vector<BufferHandle>& buffers, ggml_tensor* t, void* data, std::size_t bytes)
    {
        if (t == nullptr || data == nullptr || bytes == 0) return false;
        const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(data);
        const std::uintptr_t base = raw & ~static_cast<std::uintptr_t>(TENSOR_ALIGNMENT - 1);
        const std::size_t lead = static_cast<std::size_t>(raw - base);
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(reinterpret_cast<void*>(base), bytes + lead);
        if (buf == nullptr) return false;
        buffers.emplace_back(buf);
        return ggml_backend_tensor_alloc(buf, t, data) == GGML_STATUS_SUCCESS;
    }

    // One route a row on the host (the ggml CPU backend over the mapped stacks): p.seq_len routes, p.n_used 1, p.hidden_in
    // [hidden, routes] (each route's input row), p.selected_experts / p.routing_weights one a route; p.hidden_out [hidden,
    // routes] receives each route's weighted output. The whole-stack graph's nodes (gate and up MUL_MAT_ID, the clamps, the
    // activation, down, the weight). 1 on success; 0 with the error set.
    int moe_routes_on_host(const MoEFFNGraphParams& p)
    {
        const int R = p.seq_len, hidden = p.hidden_dim;
        if (R <= 0 || p.n_used != 1 || p.up_data == nullptr || p.hidden_in == nullptr || p.hidden_out == nullptr)
        {
            set_last_error("MoE host routes: one route a row over separate gate and up stacks.");
            return 0;
        }
        std::lock_guard<std::mutex> compute_lock(g_moe_cpu_compute_mutex);
        ggml_backend_t cpu = moe_cpu_backend();
        if (cpu == nullptr)
        {
            set_last_error("MoE host routes: failed to initialise the host ggml CPU backend.");
            return 0;
        }
        ContextHandle context(ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(64, false) + 4096, nullptr, true }));
        ggml_context* ctx = context.value;
        if (ctx == nullptr) { set_last_error("MoE host routes: context failed."); return 0; }
        ggml_tensor* x_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, 1, R);
        ggml_tensor* gw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.gate_type), p.gate_ne0, p.gate_ne1, p.num_experts);
        ggml_tensor* uw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.up_type), p.up_ne0, p.up_ne1, p.num_experts);
        ggml_tensor* dw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.down_type), p.down_ne0, p.down_ne1, p.num_experts);
        ggml_tensor* ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, R);
        ggml_tensor* w_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, R);
        ggml_tensor* out_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, 1, R);
        ggml_tensor* gate = tsg_mul_mat_id(ctx, gw, x_t, ids_t);
        ggml_tensor* up = tsg_mul_mat_id(ctx, uw, x_t, ids_t);
        ggml_tensor* act = nullptr;
        switch (p.activation_type)
        {
            case MOE_ACT_SWIGLU_SPLIT:
                if (p.swiglu_limit > 0.0f)
                {
                    gate = ggml_clamp(ctx, gate, -INFINITY, p.swiglu_limit);
                    up = ggml_clamp(ctx, up, -p.swiglu_limit, p.swiglu_limit);
                }
                act = ggml_swiglu_split(ctx, gate, up);
                break;
            case MOE_ACT_SWIGLU_OAI: act = ggml_swiglu_oai(ctx, gate, up, p.oai_alpha, p.oai_limit); break;
            case MOE_ACT_GEGLU_SPLIT: act = ggml_geglu_split(ctx, gate, up); break;
            default:
                set_last_error("MoE host routes: unsupported activation.");
                return 0;
        }
        ggml_tensor* weighted = ggml_mul(ctx, tsg_mul_mat_id(ctx, dw, act, ids_t), w_t);
        ggml_tensor* output = ggml_cpy(ctx, weighted, out_t);
        ggml_set_output(output);
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(graph, output);

        std::vector<BufferHandle> buffers;
        const std::size_t act_bytes = static_cast<std::size_t>(hidden) * R * sizeof(float);
        if (!wrap_host_tensor(buffers, x_t, p.hidden_in, act_bytes)
            || !wrap_host_tensor(buffers, out_t, p.hidden_out, act_bytes)
            || !wrap_host_tensor(buffers, gw, p.gate_data, static_cast<std::size_t>(p.gate_total_bytes))
            || !wrap_host_tensor(buffers, uw, p.up_data, static_cast<std::size_t>(p.up_total_bytes))
            || !wrap_host_tensor(buffers, dw, p.down_data, static_cast<std::size_t>(p.down_total_bytes)))
        {
            set_last_error("MoE host routes: failed to wrap a host buffer.");
            return 0;
        }
        BufferHandle scratch(ggml_backend_alloc_ctx_tensors(ctx, cpu));
        if (scratch.value == nullptr)
        {
            set_last_error("MoE host routes: failed to allocate the host scratch buffer.");
            return 0;
        }
        ggml_backend_tensor_set(ids_t, p.selected_experts, 0, static_cast<std::size_t>(R) * sizeof(std::int32_t));
        ggml_backend_tensor_set(w_t, p.routing_weights, 0, static_cast<std::size_t>(R) * sizeof(float));
        if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
        {
            set_last_error("MoE host routes: the host compute failed.");
            return 0;
        }
        return 1;
    }

    // The device's share of the cold routes: Magnitude's prompt conveyor (inference/engine/executor/src/experts/watcher/
    // scratch.rs: a group's cold experts each read once into host records, converted onto the device round by round,
    // the next round read while the device works). The routed experts are packed a group at a time - as many as the
    // grouped stream's staging holds - into one of two pinned host buffers by a pool of copy threads (the page faults of
    // the mapping taken in parallel), copied to the device staging by DMA, and computed there (gate and up MUL_MAT_ID,
    // the clamps and activation, down, the route weight: the grouped stream's nodes); the next group is read meanwhile.
    // p is the route list's (n_used 1, seq_len routes, hidden_in their rows); hidden_out receives each route's weighted
    // output. 1 on success; 0 with the error set (nothing is left queued).
    // The file behind a mapped address (Linux, /proc/self/maps): the conveyor reads a mapped expert with pread on the
    // file, many requests in flight (Magnitude's read workers, inference/crates/seismic-io), where faulting the mapping
    // reads it a page at a time - the A40 VM's NVMe volume: 4 MB preads on 16 threads 11.3 GB/s cold, one thread's faults
    // 2.5 GB/s (eng/io-read-probe.py). Files are opened once and kept for the process (a mapping's file outlives a model
    // only if the same path is mapped again, which then reads the same bytes).
    struct MappedSource { std::uintptr_t start = 0, end = 0; std::uint64_t file_offset = 0; int fd = -1; };
    std::mutex g_mapped_sources_mutex;
    std::vector<MappedSource> g_mapped_sources;

    // A cached source stays valid only while the same file is mapped at the same address. A model's release drops the entries
    // of its ranges (tsg::moe_mapped_sources_forget, from TSGgml_ReleaseHostRanges / TSGgml_ClearHostBufferCache), and a hit
    // is checked against the bytes at the address before it is used: a later mapping placed over a released one's addresses
    // (another model, or the same file at another base) read the old offsets - the conveyor computed a second model's experts
    // from the wrong bytes (DeepSeek V4.1 fixture on ggml_vulkan: an untiered model then a tiered one in one process, rows
    // 1.5 relL2 from the reference in every other run).
    void close_mapped_source_locked(MappedSource& m)
    {
#if defined(__linux__)
        if (m.fd >= 0) close(m.fd);
#endif
        m.fd = -1;
    }

    // fd and file offset of `p`, or fd -1 (no file mapping found, not Linux, or TS_HOST_MOE_PROMPT_COLD_READ=copy).
    std::pair<int, std::uint64_t> mapped_source_of(const void* p)
    {
#if defined(__linux__)
        static const bool s_pread = [] {
            const char* e = std::getenv("TS_HOST_MOE_PROMPT_COLD_READ");
            return e == nullptr || std::strcmp(e, "copy") != 0;
        }();
        if (!s_pread) return { -1, 0 };
        const auto a = reinterpret_cast<std::uintptr_t>(p);
        std::lock_guard<std::mutex> lock(g_mapped_sources_mutex);
        for (auto it = g_mapped_sources.begin(); it != g_mapped_sources.end(); ++it)
        {
            if (a < it->start || a >= it->end) continue;
            const std::uint64_t at = it->file_offset + (a - it->start);
            unsigned char probe[64];
            const std::size_t n = std::min<std::size_t>(sizeof(probe), it->end - a);
            if (pread(it->fd, probe, n, static_cast<off_t>(at)) == static_cast<ssize_t>(n) && std::memcmp(probe, p, n) == 0)
                return { it->fd, at };
            close_mapped_source_locked(*it);   // stale: resolved again below
            g_mapped_sources.erase(it);
            break;
        }
        FILE* f = std::fopen("/proc/self/maps", "r");
        if (f == nullptr) return { -1, 0 };
        char line[4096];
        MappedSource found;
        char path[4096] = {};
        while (std::fgets(line, sizeof(line), f) != nullptr)
        {
            unsigned long long start = 0, end = 0, offset = 0, inode = 0;
            char perms[8] = {}, dev[32] = {};
            path[0] = 0;
            if (std::sscanf(line, "%llx-%llx %7s %llx %31s %llu %4095s", &start, &end, perms, &offset, dev, &inode, path) < 6)
                continue;
            if (a < start || a >= end) continue;
            if (inode == 0 || path[0] != '/') break;   // anonymous memory: no file to read
            found.start = static_cast<std::uintptr_t>(start);
            found.end = static_cast<std::uintptr_t>(end);
            found.file_offset = offset;
            break;
        }
        std::fclose(f);
        if (found.end == 0) return { -1, 0 };
        found.fd = open(path, O_RDONLY | O_CLOEXEC);
        if (found.fd < 0) return { -1, 0 };
        // Entries this mapping now covers belong to mappings that are gone.
        for (auto it = g_mapped_sources.begin(); it != g_mapped_sources.end();)
            if (it->start < found.end && found.start < it->end) { close_mapped_source_locked(*it); it = g_mapped_sources.erase(it); }
            else ++it;
        g_mapped_sources.push_back(found);
        return { found.fd, found.file_offset + (a - found.start) };
#else
        (void)p;
        return { -1, 0 };
#endif
    }

    struct PinnedConveyor
    {
        std::mutex mutex;
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_t host[2] = {};
        std::size_t size = 0;
    };
    PinnedConveyor g_pinned_conveyor[TSG_MAX_DEVICES];

    void moe_pinned_conveyor_release()
    {
        for (PinnedConveyor& c : g_pinned_conveyor)
        {
            std::lock_guard<std::mutex> lock(c.mutex);
            for (ggml_backend_buffer_t& b : c.host)
                if (b != nullptr) { ggml_backend_buffer_free(b); b = nullptr; }
            c.size = 0;
            c.backend = nullptr;
        }
    }

    // ggml-vulkan's pinned host buffers are entries of its static instance (vk_instance.host_allocations, each holding a
    // device buffer view), and that instance's destructor runs at process exit, after the device and the driver have gone:
    // a process that ended with the conveyor's halves still allocated segfaulted there, every time (Flash Next and DeepSeek
    // V4.1 tiered loads on an A40, after their last request; with TS_HOST_MOE_PROMPT_COLD=0 the same runs exited 0). The
    // halves are kept between prompt passes (reallocating pinned memory every pass costs time), so they are freed by an
    // exit handler instead, registered after ggml-vulkan's statics were constructed and so run before their destructors.
    // CUDA's pinned memory needs no such handler (the driver reclaims it, and freeing it after the driver's own teardown
    // aborts), and TSGgml_Shutdown frees the halves while the backend is alive (moe_grouped_stream_release).
    // The handler never waits: a conveyor another thread holds (a process told to exit in the middle of a prompt pass, a
    // server stopped during a prefill) is skipped and keeps its halves, where a lock taken outright had blocked the exit
    // until that pass ended and then freed halves the pass could take again.
    void moe_pinned_conveyor_release_unheld()
    {
        for (PinnedConveyor& c : g_pinned_conveyor)
        {
            std::unique_lock<std::mutex> lock(c.mutex, std::try_to_lock);
            if (!lock.owns_lock()) continue;
            for (ggml_backend_buffer_t& b : c.host)
                if (b != nullptr) { ggml_backend_buffer_free(b); b = nullptr; }
            c.size = 0;
            c.backend = nullptr;
        }
    }

    // TS_HOST_MOE_NEED_LOG=1: what the host's decode steps need of the expert stacks it computes from (a tiered layer's cold
    // routes, an untiered host layer's every route): the distinct experts a step routes to and their bytes, summed over the
    // process and printed every 256 decode seams with the wall clock, to set against the bytes the process reads (a memory
    // cgroup that cannot hold the host experts reads them again from disk). Decode only: spans of up to 4 rows.
    void host_moe_need_note(const HostMoeSegment& hm, const std::int32_t* ids, const std::uint8_t* pad, int used, int rows)
    {
        static const bool s_on = [] { const char* e = std::getenv("TS_HOST_MOE_NEED_LOG"); return e != nullptr && e[0] == '1'; }();
        if (!s_on || rows <= 0 || rows > 4 || used <= 0 || hm.num_experts <= 0) return;
        static std::atomic<long long> s_calls{0}, s_routes{0}, s_experts{0}, s_bytes{0};
        const long long expert_bytes = (hm.gate_bytes + hm.up_bytes + hm.down_bytes) / hm.num_experts;
        int seen[64];
        int distinct = 0, routes = 0;
        for (int i = 0; i < used * rows; ++i)
        {
            if (pad != nullptr && pad[i] != 0) continue;
            const int e = ids[i];
            if (e < 0 || e >= hm.num_experts) continue;
            ++routes;
            bool dup = false;
            for (int j = 0; j < distinct && !dup; ++j) dup = seen[j] == e;
            if (!dup && distinct < 64) seen[distinct++] = e;
        }
        s_routes.fetch_add(routes, std::memory_order_relaxed);
        s_experts.fetch_add(distinct, std::memory_order_relaxed);
        const long long bytes = s_bytes.fetch_add(static_cast<long long>(distinct) * expert_bytes, std::memory_order_relaxed)
            + static_cast<long long>(distinct) * expert_bytes;
        const long long calls = s_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (calls % 256 == 0)
        {
            const std::time_t now = std::time(nullptr);
            char stamp[16];
            std::strftime(stamp, sizeof(stamp), "%H:%M:%S", std::localtime(&now));
            std::fprintf(stderr, "[host-moe-need] %s decode seams %lld, routes %lld, distinct experts %lld, %.3f GB (expert %.2f MB)\n",
                stamp, calls, s_routes.load(std::memory_order_relaxed), s_experts.load(std::memory_order_relaxed), bytes / 1e9,
                expert_bytes / 1e6);
        }
    }

    void moe_pinned_conveyor_free_at_exit()
    {
#if defined(TSG_GGML_USE_VULKAN)
        static std::once_flag s_registered;
        if (g_backend_type == BACKEND_TYPE_VULKAN)
            std::call_once(s_registered, [] { std::atexit([] { moe_pinned_conveyor_release_unheld(); }); });
#endif
    }

    int moe_routes_on_device(const MoEFFNGraphParams& p)
    {
        if (!ensure_backend()) return 0;
        const int R = p.seq_len, hidden = p.hidden_dim, n_exp = p.num_experts;
        const std::size_t gs = static_cast<std::size_t>(p.gate_total_bytes / n_exp);
        const std::size_t us = static_cast<std::size_t>(p.up_total_bytes / n_exp);
        const std::size_t ds = static_cast<std::size_t>(p.down_total_bytes / n_exp);
        const std::size_t per_expert = gs + us + ds;
        // Experts a group takes: a kGroupedStagingBytes group, fewer where the device has no room for its staging (below).
        int epg = static_cast<int>(std::max<std::size_t>(1, std::min<std::size_t>(kGroupedStagingBytes / per_expert, n_exp)));
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        ggml_backend_buffer_type_t host_buft = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
        if (R <= 0 || p.n_used != 1 || host_buft == nullptr)
        {
            set_last_error("MoE device routes: needs one route a row and a pinned host buffer type.");
            return 0;
        }

        // The device's experts, packed: group g holds packed[g * epg ..]; a route's id is its expert's index in its group.
        std::vector<int> packed;
        std::vector<int> slot_of(static_cast<std::size_t>(n_exp), -1);
        for (int r = 0; r < R; ++r)
        {
            const int e = p.selected_experts[r];
            if (e < 0 || e >= n_exp) { set_last_error("MoE device routes: an expert id is outside the layer."); return 0; }
            if (slot_of[static_cast<std::size_t>(e)] < 0)
            {
                slot_of[static_cast<std::size_t>(e)] = static_cast<int>(packed.size());
                packed.push_back(e);
            }
        }
        int n_groups = (static_cast<int>(packed.size()) + epg - 1) / epg;

        GroupedStreamSlot& slot = g_grouped_slots[tsg::g_active_rank];
        std::lock_guard<std::mutex> slot_lock(slot.mutex);
        if (slot.backend != g_backend)
        {
            slot.staging = nullptr; slot.staging_size = 0;
            slot.io = nullptr; slot.io_size = 0;
            slot.backend = g_backend;
        }
        PinnedConveyor& conveyor = g_pinned_conveyor[tsg::g_active_rank];
        std::lock_guard<std::mutex> conveyor_lock(conveyor.mutex);
        if (conveyor.backend != g_backend)
        {
            conveyor.host[0] = conveyor.host[1] = nullptr;
            conveyor.size = 0;
            conveyor.backend = g_backend;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        const std::size_t align = std::max<std::size_t>(ggml_backend_buft_get_alignment(buft), 256);

        ContextHandle fixed(ggml_init({ ggml_tensor_overhead() * 64 + 1024, nullptr, true }));
        if (fixed.value == nullptr) { set_last_error("MoE device routes: context failed."); return 0; }
        ggml_tensor* x_t = ggml_new_tensor_2d(fixed.value, GGML_TYPE_F32, hidden, R);
        ggml_tensor* acc_t = ggml_new_tensor_2d(fixed.value, GGML_TYPE_F32, hidden, static_cast<std::int64_t>(R) + kGroupedMinRoutes);
        const std::size_t io_acc = grouped_align(ggml_backend_buft_get_alloc_size(buft, x_t), align);
        const std::size_t io_size = io_acc + grouped_align(ggml_backend_buft_get_alloc_size(buft, acc_t), align);
        // The staging: a group's gate, up and down stacks, each part contiguous (packed experts). On the device each part
        // takes its tensor's allocation size (ggml-cuda pads a quantized tensor's rows and zeroes the padding when a tensor is
        // bound: a product's tile reads past the last expert there); in the pinned host buffers the parts are packed.
        std::size_t st_off[3], h_off[3];
        std::size_t st_size = 0, h_size = 0;
        // The staging of `experts` experts a group: each part's offsets, on the device and in the pinned host buffers.
        auto size_staging = [&](int experts) -> bool {
            ggml_tensor* full[3] = {
                ggml_new_tensor_3d(fixed.value, static_cast<ggml_type>(p.gate_type), p.gate_ne0, p.gate_ne1, experts),
                ggml_new_tensor_3d(fixed.value, static_cast<ggml_type>(p.up_type), p.up_ne0, p.up_ne1, experts),
                ggml_new_tensor_3d(fixed.value, static_cast<ggml_type>(p.down_type), p.down_ne0, p.down_ne1, experts) };
            if (full[0] == nullptr || full[1] == nullptr || full[2] == nullptr
                || full[0]->nb[2] != gs || full[1]->nb[2] != us || full[2]->nb[2] != ds)
                return false;
            st_size = h_size = 0;
            for (int part = 0; part < 3; ++part)
            {
                st_off[part] = st_size;
                st_size += grouped_align(ggml_backend_buft_get_alloc_size(buft, full[part]), align);
                h_off[part] = h_size;
                h_size += grouped_align(ggml_nbytes(full[part]), 64);
            }
            return true;
        };
        if (!size_staging(epg))
        {
            set_last_error("MoE device routes: an expert stack's stride is not its bytes per expert.");
            return 0;
        }
        if (tsg::host_moe_seam_fault(tsg::kSeamFaultStagingAlloc) || !grouped_buffer(g_backend, slot.io, slot.io_size, io_size))
        {
            set_last_error("MoE device routes: the device could not allocate the staging buffers.");
            return 0;
        }
        // A device without room for a whole group's staging (several prompts' compute beside the tier) streams smaller
        // groups, down to one expert, rather than leaving the span's cold routes to the host.
        while (!grouped_buffer(g_backend, slot.staging, slot.staging_size, st_size))
        {
            const int fewer = std::max(1, epg / 2);
            if (epg <= 1 || !size_staging(fewer))
            {
                set_last_error("MoE device routes: the device could not allocate the staging buffers.");
                return 0;
            }
            epg = fewer;
            n_groups = (static_cast<int>(packed.size()) + epg - 1) / epg;
        }
        if (conveyor.size < h_size)
        {
            for (ggml_backend_buffer_t& b : conveyor.host)
                if (b != nullptr) { ggml_backend_buffer_free(b); b = nullptr; }
            conveyor.size = 0;
            moe_pinned_conveyor_free_at_exit();
            for (ggml_backend_buffer_t& b : conveyor.host)
                if ((b = ggml_backend_buft_alloc_buffer(host_buft, h_size)) == nullptr)
                {
                    set_last_error("MoE device routes: the pinned host staging could not be allocated.");
                    return 0;
                }
            conveyor.size = h_size;
        }
        auto* io_base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(slot.io));
        auto* st_base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(slot.staging));
        if (ggml_backend_tensor_alloc(slot.io, x_t, io_base) != GGML_STATUS_SUCCESS
            || ggml_backend_tensor_alloc(slot.io, acc_t, io_base + io_acc) != GGML_STATUS_SUCCESS)
        {
            set_last_error("MoE device routes: could not bind the routes' tensors.");
            return 0;
        }
        host_read_barrier();
        ggml_backend_tensor_set(x_t, p.hidden_in, 0, static_cast<std::size_t>(hidden) * R * sizeof(float));

        // Read group g's experts into pinned buffer b: every part a chunk list, the chunks read (pread on the mapping's file)
        // or copied (from the mapping) by the pool.
        static tsg_dsv41::engram_io_pool s_pool(16);
        const std::uint8_t* src[3] = { static_cast<const std::uint8_t*>(p.gate_data), static_cast<const std::uint8_t*>(p.up_data),
            static_cast<const std::uint8_t*>(p.down_data) };
        const std::size_t stride[3] = { gs, us, ds };
        auto read_group = [&](int g, int b) {
            auto* dst = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(conveyor.host[b]));
            const int first = g * epg, count = std::min(epg, static_cast<int>(packed.size()) - first);
            constexpr std::size_t kChunk = std::size_t(4) << 20;
            struct Chunk { const std::uint8_t* from; std::uint8_t* to; std::size_t n; int fd; std::uint64_t at; };
            std::vector<Chunk> chunks;
            for (int part = 0; part < 3; ++part)
            {
                const auto [fd, base_at] = mapped_source_of(src[part]);
                for (int i = 0; i < count; ++i)
                {
                    const std::size_t rel = static_cast<std::size_t>(packed[static_cast<std::size_t>(first + i)]) * stride[part];
                    std::uint8_t* to = dst + h_off[part] + static_cast<std::size_t>(i) * stride[part];
                    for (std::size_t o = 0; o < stride[part]; o += kChunk)
                        chunks.push_back({ src[part] + rel + o, to + o, std::min(kChunk, stride[part] - o), fd,
                                           base_at + rel + o });
                }
            }
            s_pool.run(chunks.size(), [&](std::size_t k) {
                const Chunk& c = chunks[k];
#if defined(__linux__)
                if (c.fd >= 0)
                {
                    std::size_t done = 0;
                    while (done < c.n)
                    {
                        const ssize_t got = pread(c.fd, c.to + done, c.n - done, static_cast<off_t>(c.at + done));
                        if (got <= 0) break;
                        done += static_cast<std::size_t>(got);
                    }
                    if (done == c.n) return;
                    // A short or failed read: the mapping's bytes instead (a fault reports the error, as before).
                }
#endif
                std::memcpy(c.to, c.from, c.n);
            });
        };

        // Each group's routes, in route order.
        std::vector<std::vector<int>> group_routes(static_cast<std::size_t>(n_groups));
        for (int r = 0; r < R; ++r)
            group_routes[static_cast<std::size_t>(slot_of[static_cast<std::size_t>(p.selected_experts[r])] / epg)].push_back(r);

        std::thread reader;
        bool read_failed = false;
        auto start_read = [&](int g) {
            reader = std::thread([&, g]() {
                try { read_group(g, g % 2); } catch (...) { read_failed = true; }
            });
        };
        if (n_groups > 0) start_read(0);
        std::vector<std::int32_t> rows, dst, ids;
        std::vector<float> weights;
        std::size_t streamed = 0;
        int failed = 0;
        for (int g = 0; g < n_groups && !failed; ++g)
        {
            reader.join();
            if (read_failed) { set_last_error("MoE device routes: reading a group's experts failed."); failed = 1; break; }
            const int first = g * epg, ng = std::min(epg, static_cast<int>(packed.size()) - first);
            // The group's stacks onto the device (queued on the backend's stream, before the group's compute).
            auto* host = static_cast<const std::uint8_t*>(ggml_backend_buffer_get_base(conveyor.host[g % 2]));
            PooledContextHandle context;
            if (!context.init(ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(64, false) + 4096))
            {
                set_last_error("MoE device routes: graph context failed.");
                failed = 1;
                break;
            }
            ggml_context* ctx = context.value;
            ggml_tensor* gw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.gate_type), p.gate_ne0, p.gate_ne1, ng);
            ggml_tensor* uw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.up_type), p.up_ne0, p.up_ne1, ng);
            ggml_tensor* dw = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(p.down_type), p.down_ne0, p.down_ne1, ng);
            if (ggml_backend_tensor_alloc(slot.staging, gw, st_base + st_off[0]) != GGML_STATUS_SUCCESS
                || ggml_backend_tensor_alloc(slot.staging, uw, st_base + st_off[1]) != GGML_STATUS_SUCCESS
                || ggml_backend_tensor_alloc(slot.staging, dw, st_base + st_off[2]) != GGML_STATUS_SUCCESS)
            {
                set_last_error("MoE device routes: could not bind a group's stacks.");
                failed = 1;
                break;
            }
            ggml_backend_tensor_set_async(g_backend, gw, host + h_off[0], 0, gs * ng);
            ggml_backend_tensor_set_async(g_backend, uw, host + h_off[1], 0, us * ng);
            ggml_backend_tensor_set_async(g_backend, dw, host + h_off[2], 0, ds * ng);
            streamed += per_expert * ng;
            // The next group's read overlaps this group's copies and products (the other pinned buffer: its last copies,
            // group g - 1's, were complete once that group's compute returned).
            if (g + 1 < n_groups) start_read(g + 1);

            const std::vector<int>& list = group_routes[static_cast<std::size_t>(g)];
            const int routes = static_cast<int>(list.size()), padded = std::max(routes, kGroupedMinRoutes);
            rows.assign(static_cast<std::size_t>(padded), 0);
            dst.resize(static_cast<std::size_t>(padded));
            ids.assign(static_cast<std::size_t>(padded), 0);
            weights.assign(static_cast<std::size_t>(padded), 0.0f);
            for (int j = 0; j < routes; ++j)
            {
                const int r = list[static_cast<std::size_t>(j)];
                rows[static_cast<std::size_t>(j)] = r;
                dst[static_cast<std::size_t>(j)] = r;
                ids[static_cast<std::size_t>(j)] = slot_of[static_cast<std::size_t>(p.selected_experts[r])] - first;
                weights[static_cast<std::size_t>(j)] = p.routing_weights[r];
            }
            for (int j = routes; j < padded; ++j)
            {
                ids[static_cast<std::size_t>(j)] = ids[0];
                dst[static_cast<std::size_t>(j)] = R + (j - routes);
            }
            ggml_tensor* rows_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
            ggml_tensor* ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, padded);
            ggml_tensor* w_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, padded);
            ggml_tensor* dst_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, padded);
            for (ggml_tensor* t : { rows_t, ids_t, w_t, dst_t }) { ggml_set_input(t); ggml_set_output(t); }
            ggml_tensor* cur = ggml_reshape_3d(ctx, ggml_get_rows(ctx, x_t, rows_t), hidden, 1, padded);
            ggml_tensor* gate = tsg_mul_mat_id(ctx, gw, cur, ids_t);
            ggml_tensor* up = tsg_mul_mat_id(ctx, uw, cur, ids_t);
            ggml_tensor* act = nullptr;
            switch (p.activation_type)
            {
                case MOE_ACT_SWIGLU_SPLIT:
                    if (p.swiglu_limit > 0.0f)
                    {
                        gate = ggml_clamp(ctx, gate, -INFINITY, p.swiglu_limit);
                        up = ggml_clamp(ctx, up, -p.swiglu_limit, p.swiglu_limit);
                    }
                    act = ggml_swiglu_split(ctx, gate, up);
                    break;
                case MOE_ACT_SWIGLU_OAI: act = ggml_swiglu_oai(ctx, gate, up, p.oai_alpha, p.oai_limit); break;
                default: act = ggml_geglu_split(ctx, gate, up); break;
            }
            ggml_tensor* weighted = ggml_mul(ctx, tsg::activation_may_pass_half(p.activation_type == MOE_ACT_SWIGLU_OAI, p.swiglu_limit)
                ? tsg::unnormalized_mul_mat_id(ctx, dw, act, ids_t) : tsg_mul_mat_id(ctx, dw, act, ids_t), w_t);
            ggml_tensor* written = ggml_set_rows(ctx, acc_t, ggml_reshape_2d(ctx, weighted, hidden, padded), dst_t);
            ggml_set_output(written);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 64, false);
            ggml_build_forward_expand(graph, written);
            if (!alloc_graph_moe_stream_gallocr(graph))
            {
                set_last_error("MoE device routes: could not allocate a group's graph.");
                failed = 1;
                break;
            }
            ggml_backend_tensor_set(rows_t, rows.data(), 0, rows.size() * sizeof(std::int32_t));
            ggml_backend_tensor_set(ids_t, ids.data(), 0, ids.size() * sizeof(std::int32_t));
            ggml_backend_tensor_set(w_t, weights.data(), 0, weights.size() * sizeof(float));
            ggml_backend_tensor_set(dst_t, dst.data(), 0, dst.size() * sizeof(std::int32_t));
            if (tsg::compute_graph(g_backend, graph) != GGML_STATUS_SUCCESS)
            {
                set_last_error("MoE device routes: a group's compute failed.");
                failed = 1;
                break;
            }
        }
        if (reader.joinable()) reader.join();
        g_prompt_cold_device_used.store(true, std::memory_order_relaxed);
        if (failed)
        {
            sync_backend(g_backend);   // nothing of this call stays queued against the buffers
            return 0;
        }
        // Each route's weighted output, its rows [0, R) of the accumulator.
        finalize_compute_with_download(acc_t, p.hidden_out, static_cast<std::size_t>(hidden) * R * sizeof(float));
        g_grouped_calls.fetch_add(1, std::memory_order_relaxed);
        (void)streamed;
        return 1;
    }

    // The split's measured costs, per rank: an expert streamed to the device costs its bytes at dev_ns_per_byte (the link,
    // the staging and the grouped products together), a route on the host host_ns_per_route (its share of reading the
    // expert and its products). Priors until a span measured them: ~8 GB/s pageable copies; ~0.15 ms an IQ2 route of
    // DeepSeek V4.1's experts (71 MFLOP) on a few dozen host threads.
    struct PromptColdCosts
    {
        double dev_ns_per_byte = 0.125;
        double host_ns_per_route = 150e3;
        bool dev_measured = false, host_measured = false;
    };
    PromptColdCosts g_prompt_cold_costs[TSG_MAX_DEVICES];
    std::mutex g_prompt_cold_costs_mutex;
    // Process totals (TSGgml_MoePromptColdCounters): spans, routes on the host, routes on the device, experts on the host,
    // experts streamed to the device, their bytes.
    std::atomic<long long> g_prompt_cold_counters[6];

}  // namespace

namespace tsg
{
    void host_moe_scratch_counters(long long* last, long long* rows, long long* largest)
    {
        if (last) *last = g_host_moe_scratch_last.load(std::memory_order_relaxed);
        if (rows) *rows = g_host_moe_scratch_rows.load(std::memory_order_relaxed);
        if (largest) *largest = g_host_moe_scratch_largest.load(std::memory_order_relaxed);
    }

    bool moe_prompt_conveyor_backend()
    {
        // ggml_vulkan as ggml_cuda: its host buffer type is pinned memory the device copies from (ggml_vk_host_malloc), so
        // ggml_backend_tensor_set_async from it records a buffer copy on the transfer queue that the group's compute waits on
        // (ggml_vk_submit_transfer_ctx); its MUL_MAT_ID, clamps, GLUs and SET_ROWS take the grouped stream's nodes. A tier the
        // host can write (unified memory) never comes here (host_moe_tier_takes_prompt).
        // On ggml_vulkan the tiers' prompt spans need it: without it (TS_HOST_MOE_PROMPT_COLD=0) a tiered layer's span leaves the
        // tier and runs the old untiered way, slower than no tier at all (A40, Flash Next Q2_0 with 16 GiB of VRAM headroom:
        // text_short TTFT 14.8 s and prefill_8k 42.1 s with tiers and no conveyor, 8.0 / 24.8 s untiered, 3.9 / 17.9 s with
        // both; DeepSeek V4.1 IQ2_XXS: 47.6 / 141.0 s, 48.8 / 136.3 s, 22.9 / 68.7 s).
        return g_backend_type == BACKEND_TYPE_CUDA || g_backend_type == BACKEND_TYPE_VULKAN;
    }

    int moe_prompt_cold_mode()
    {
        // Default (unset): every cold expert on the device, through the whole-stack stream or the prompt conveyor as each
        // layer's span measures (moe_prompt_cold_span). The measured split assigns experts to the host by timing, so a
        // route's arithmetic (the device's products or the host's) - and with it greedy text at a near-tie - varied from run
        // to run; on the A40 VM (8.5 CPUs) it was no faster than the device alone (text_short 17.8 s against 17.5 s).
        // TS_HOST_MOE_PROMPT_COLD: device (the conveyor only), split, host, 0 (off: the span leaves the tier). Read per call.
        const char* e = std::getenv("TS_HOST_MOE_PROMPT_COLD");
        if (e == nullptr || e[0] == 0) return kPromptColdAuto;
        if (std::strcmp(e, "device") == 0) return kPromptColdDevice;
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return kPromptColdOff;
        if (std::strcmp(e, "host") == 0) return kPromptColdHost;
        if (std::strcmp(e, "split") == 0) return kPromptColdSplit;
        return kPromptColdAuto;
    }
}  // namespace tsg

namespace
{

    // The prompt cold mode of hm's layer: its tier's test mode, else TS_HOST_MOE_PROMPT_COLD.
    int prompt_cold_mode_of(const HostMoeSegment& hm)
    {
        const MoeHotTier* tier = moe_hot_tier_find(hm.gate_data);
        return tier != nullptr && tier->prompt_mode >= 0 ? tier->prompt_mode : tsg::moe_prompt_cold_mode();
    }

    // Whether the prompt conveyor computes hm's experts: separate gate and up stacks, no biases or scales, the SwiGLU / GeGLU
    // activations, whole experts per stack.
    bool prompt_cold_layout(const HostMoeSegment& hm, int cold_used)
    {
        if (hm.up_data == nullptr || hm.gate_bias != nullptr || hm.up_bias != nullptr || hm.down_bias != nullptr
            || hm.has_expert_scales() || hm.up_scales != nullptr || hm.q8_fp4_activations != 0
            || (hm.activation != MOE_ACT_SWIGLU_SPLIT && hm.activation != MOE_ACT_SWIGLU_OAI && hm.activation != MOE_ACT_GEGLU_SPLIT))
            return false;
        const int n_exp = hm.num_experts;
        return hm.seq_len > 0 && cold_used > 0 && n_exp > 0 && hm.gate_bytes % n_exp == 0 && hm.up_bytes % n_exp == 0
            && hm.down_bytes % n_exp == 0;
    }

    // The cold routes of a tiered span (see above): ids / weights / pad [cold_used, T] as host_moe_split_hot_routes laid them
    // out, x [hidden, T]; out [hidden, T] receives their sum. False (nothing written) where the layout is not one this
    // covers; the caller then keeps its own path.
    bool prompt_cold_routes_impl(const HostMoeSegment& hm, const float* x, const std::int32_t* ids, const float* w,
                                 const std::uint8_t* pad, int cold_used, float* out)
    {
        const int mode = prompt_cold_mode_of(hm);
        if (mode == kPromptColdOff || g_backend == nullptr || !tsg::moe_prompt_conveyor_backend()) return false;
        if (!prompt_cold_layout(hm, cold_used)) return false;
        const int T = hm.seq_len, hidden = hm.hidden, n_exp = hm.num_experts;
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t expert_bytes = static_cast<std::size_t>((hm.gate_bytes + hm.up_bytes + hm.down_bytes) / n_exp);

        // The routes (pads dropped), each expert's count.
        struct Route { std::int32_t row, expert; float weight; };
        static thread_local std::vector<Route> routes;
        static thread_local std::vector<int> count;
        routes.clear();
        count.assign(static_cast<std::size_t>(n_exp), 0);
        for (int r = 0; r < T; ++r)
            for (int k = 0; k < cold_used; ++k)
            {
                const std::size_t i = static_cast<std::size_t>(r) * cold_used + k;
                if (pad != nullptr && pad[i]) continue;
                const int e = ids[i];
                if (e < 0 || e >= n_exp) return false;
                routes.push_back({ r, e, w[i] });
                ++count[static_cast<std::size_t>(e)];
            }
        std::fill(out, out + static_cast<std::size_t>(hidden) * T, 0.0f);
        if (routes.empty()) return true;

        // The split: experts fewest routes first, the host taking the first C.
        static thread_local std::vector<int> experts;
        experts.clear();
        for (int e = 0; e < n_exp; ++e) if (count[static_cast<std::size_t>(e)] > 0) experts.push_back(e);
        std::stable_sort(experts.begin(), experts.end(), [&](int a, int b) { return count[a] < count[b]; });
        const int N = static_cast<int>(experts.size());
        PromptColdCosts costs;
        {
            std::lock_guard<std::mutex> lock(g_prompt_cold_costs_mutex);
            costs = g_prompt_cold_costs[tsg::g_active_rank];
        }
        int C = 0;
        if (mode == kPromptColdHost) C = N;
        else if (mode == kPromptColdSplit)
        {
            const double dev_expert_ns = costs.dev_ns_per_byte * static_cast<double>(expert_bytes);
            double host_ns = 0, best = dev_expert_ns * N;
            for (int c = 1; c <= N; ++c)
            {
                host_ns += costs.host_ns_per_route * count[static_cast<std::size_t>(experts[c - 1])];
                const double makespan = std::max(host_ns, dev_expert_ns * (N - c));
                if (makespan < best) { best = makespan; C = c; }
            }
        }
        static thread_local std::vector<std::uint8_t> on_host;
        on_host.assign(static_cast<std::size_t>(n_exp), 0);
        for (int c = 0; c < C; ++c) on_host[static_cast<std::size_t>(experts[c])] = 1;

        // Each side's routes in route order: their rows gathered, ids, weights; where each route's output lands.
        struct Side
        {
            std::vector<float> x, y, weight;
            std::vector<std::int32_t> expert;
            std::size_t routes = 0;
        };
        // (Static thread-locals: the worker below reaches this thread's through the pointer, never by name.)
        static thread_local Side sides[2];   // 0 device, 1 host
        Side* const side = sides;
        static thread_local std::vector<std::int32_t> slot_of_route;   // index into its side
        slot_of_route.resize(routes.size());
        for (Side& s : sides) { s.routes = 0; s.expert.clear(); s.weight.clear(); }
        for (std::size_t i = 0; i < routes.size(); ++i)
        {
            Side& s = side[on_host[static_cast<std::size_t>(routes[i].expert)]];
            slot_of_route[i] = static_cast<std::int32_t>(s.routes++);
            s.expert.push_back(routes[i].expert);
            s.weight.push_back(routes[i].weight);
        }
        for (Side& s : sides)
        {
            s.x.resize(s.routes * hidden);
            s.y.resize(s.routes * hidden);
        }
        for (std::size_t i = 0; i < routes.size(); ++i)
        {
            Side& s = side[on_host[static_cast<std::size_t>(routes[i].expert)]];
            std::memcpy(s.x.data() + static_cast<std::size_t>(slot_of_route[i]) * hidden,
                x + static_cast<std::size_t>(routes[i].row) * hidden, static_cast<std::size_t>(hidden) * sizeof(float));
        }

        auto params = [&](Side& s) {
            MoEFFNGraphParams p;
            p.hidden_in = s.x.data();
            p.hidden_out = s.y.data();
            p.seq_len = static_cast<int>(s.routes);
            p.hidden_dim = hidden;
            p.n_ff = hm.n_ff;
            p.num_experts = n_exp;
            p.n_used = 1;
            p.selected_experts = s.expert.data();
            p.routing_weights = s.weight.data();
            p.gate_data = hm.gate_data; p.gate_type = hm.gate_type; p.gate_ne0 = hm.gate_ne0; p.gate_ne1 = hm.gate_ne1; p.gate_total_bytes = hm.gate_bytes;
            p.up_data = hm.up_data; p.up_type = hm.up_type; p.up_ne0 = hm.up_ne0; p.up_ne1 = hm.up_ne1; p.up_total_bytes = hm.up_bytes;
            p.down_data = hm.down_data; p.down_type = hm.down_type; p.down_ne0 = hm.down_ne0; p.down_ne1 = hm.down_ne1; p.down_total_bytes = hm.down_bytes;
            p.activation_type = hm.activation;
            p.oai_alpha = hm.oai_alpha;
            p.oai_limit = hm.oai_limit;
            p.swiglu_limit = hm.activation == MOE_ACT_SWIGLU_SPLIT ? hm.swiglu_limit : 0.0f;
            p.run_on_cpu = true;
            p.allow_device_stream = true;
            return p;
        };

        // The host's share on a worker thread (the ggml CPU backend's pool does the work), the device's here.
        const int rank = tsg::g_active_rank;
        int host_ok = 1;
        std::string host_error;
        double host_ms = 0;
        std::thread host_thread;
        if (side[1].routes > 0)
        {
            Side* const host_side = side + 1;
            // The host's experts (the first C), each part's slice: faulted in concurrently before the products read them
            // (prefetch_mapped_ranges), as the mapped stream does, rather than one page at a time by the compute threads.
            std::array<std::vector<std::pair<std::size_t, std::size_t>>, 3> host_ranges;
            const std::size_t part_stride[3] = { static_cast<std::size_t>(hm.gate_bytes / n_exp),
                static_cast<std::size_t>(hm.up_bytes / n_exp), static_cast<std::size_t>(hm.down_bytes / n_exp) };
            for (int part = 0; part < 3; ++part)
                for (int c = 0; c < C; ++c)
                    host_ranges[part].emplace_back(static_cast<std::size_t>(experts[c]) * part_stride[part], part_stride[part]);
            // host_ranges moves into the worker: this block ends before the worker is joined.
            host_thread = std::thread([&, rank, host_side, host_ranges = std::move(host_ranges)]() {
                tsg::g_active_rank = rank;
                const auto th = std::chrono::steady_clock::now();
                const void* parts[3] = { hm.gate_data, hm.up_data, hm.down_data };
                for (int part = 0; part < 3; ++part)
                    prefetch_mapped_ranges_impl(static_cast<const std::uint8_t*>(parts[part]), host_ranges[part]);
                host_ok = moe_routes_on_host(params(*host_side));
                if (!host_ok) host_error = tsg::g_last_error;
                host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
            });
        }
        int dev_ok = 1;
        double dev_ms = 0;
        std::size_t dev_experts = 0;
        if (side[0].routes > 0)
        {
            const auto td = std::chrono::steady_clock::now();
            dev_ok = moe_routes_on_device(params(side[0]));
            dev_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
            dev_experts = static_cast<std::size_t>(N - C);
        }
        if (host_thread.joinable()) host_thread.join();
        if (!dev_ok)                            // the error is set; the caller computes the span its own way
        {
            static std::atomic<int> s_noted{0};
            if (s_noted.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[host-moe] layer %d (%d rows): the prompt conveyor failed (%s); the span's cold routes take "
                    "the seam's other path\n", hm.layer, T, g_last_error.c_str());
            return false;
        }
        if (!host_ok) { set_last_error(host_error); return false; }

        g_prompt_cold_counters[0].fetch_add(1, std::memory_order_relaxed);
        g_prompt_cold_counters[1].fetch_add(static_cast<long long>(side[1].routes), std::memory_order_relaxed);
        g_prompt_cold_counters[2].fetch_add(static_cast<long long>(side[0].routes), std::memory_order_relaxed);
        g_prompt_cold_counters[3].fetch_add(C, std::memory_order_relaxed);
        g_prompt_cold_counters[4].fetch_add(static_cast<long long>(dev_experts), std::memory_order_relaxed);
        g_prompt_cold_counters[5].fetch_add(static_cast<long long>(dev_experts * expert_bytes), std::memory_order_relaxed);

        // Each route's output into its row, in the row's route order.
        for (std::size_t i = 0; i < routes.size(); ++i)
        {
            const Side& s = side[on_host[static_cast<std::size_t>(routes[i].expert)]];
            const float* y = s.y.data() + static_cast<std::size_t>(slot_of_route[i]) * hidden;
            float* o = out + static_cast<std::size_t>(routes[i].row) * hidden;
            for (int j = 0; j < hidden; ++j) o[j] += y[j];
        }

        // The measured costs (an even blend with what was known: one span's noise moves the split a little).
        {
            std::lock_guard<std::mutex> lock(g_prompt_cold_costs_mutex);
            PromptColdCosts& c = g_prompt_cold_costs[rank];
            if (dev_experts > 0 && dev_ms > 0)
            {
                const double v = dev_ms * 1e6 / (static_cast<double>(dev_experts) * expert_bytes);
                c.dev_ns_per_byte = c.dev_measured ? 0.5 * (c.dev_ns_per_byte + v) : v;
                c.dev_measured = true;
            }
            if (side[1].routes > 0 && host_ms > 0)
            {
                const double v = host_ms * 1e6 / static_cast<double>(side[1].routes);
                c.host_ns_per_route = c.host_measured ? 0.5 * (c.host_ns_per_route + v) : v;
                c.host_measured = true;
            }
        }
        static const bool s_timing = []() { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] != '0'; }();
        if (s_timing)
        {
            std::fprintf(stderr, "[HOSTMOE-PROMPT-COLD] layer=%d rows=%d routes=%zu experts=%d | host %d experts %zu routes %.1f ms"
                " | device %zu experts %zu routes %.1f MiB %.1f ms | total %.1f ms\n", hm.layer, T, routes.size(), N, C,
                side[1].routes, host_ms, dev_experts, side[0].routes, dev_experts * expert_bytes / 1048576.0, dev_ms,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stderr);
        }
        clear_last_error();
        return true;
    }

    // ---- A tiered prompt span's cold routes: the whole-stack stream or the prompt conveyor ----------------------------
    // With TS_HOST_MOE_PROMPT_COLD unset (a tier's mode -1 or kPromptColdAuto), the seam of a tiered layer's prompt-width span
    // on ggml_cuda gives the routes its tier does not hold to the whole-stack stream (moe_ffn_prefill_graph_impl: the layer's
    // stacks as the leaves of one graph, the routed experts uploaded by DMA from page-locked host memory, then MUL_MAT_ID)
    // when all three hold, and to the prompt conveyor (prompt_cold_routes_impl: each cold expert read with pread into pinned
    // staging, then uploaded) otherwise:
    //   1. the stream fits on the device now, by its own memory plan (plan_moe_stream_memory, complete stacks included), so a
    //      span given to it never runs on the host or in smaller batches;
    //   2. its stacks are page-locked (host_pin_range: at load where the plan fits then, TSGgml_MoeTierStreamPrelock, else here
    //      on the first such span; only ggml_cuda locks host memory);
    //   3. its estimate - the bytes it uploads (each routed cold expert once) at the measured stream rate - is below the
    //      conveyor's, the cold experts' bytes at the measured conveyor rate.
    // A rate is a path's wall time at the seam per byte it moved (page-locking excluded), blended evenly with what was known;
    // each path's first call per device is not counted (one-time costs: the conveyor's staging allocation, the stream
    // allocator's growth, kernels loading). No rate is assumed: until a path has one, the spans measure it - the stream's first
    // where the layer's stacks were locked at load (its span then costs no locking), otherwise the conveyor's first, then the
    // stream's where 1 and 2 hold. Qwen4-35B-A3B UD-Q4_K_M with the 16 GB tiered plan on an RTX A5000
    // (1,885-token prompt, 7 host threads): the conveyor took 55-68 ms a layer for 330-375 MiB of cold experts (pread from
    // the page cache into pinned staging, then the DMA), the stream of the same layer's routed set 20-23 ms from page-locked
    // stacks. DeepSeek V4.1 on an A40 (3.0-3.7 GB stacks, 2.5 GB free) fails 1 and keeps the conveyor.
    struct PromptStreamChoice
    {
        double stream_ns_per_byte = 0, cold_ns_per_byte = 0;
        int stream_calls = 0, cold_calls = 0;   // timed calls; the first of each is not counted
        bool held = false;                      // set by the test seam: the spans' timings leave the rates as they are
        int first_path = 0;                     // the first span's path since the rates were (re)set: 1 stream, 2 conveyor
    };
    PromptStreamChoice g_prompt_choice[TSG_MAX_DEVICES];
    std::mutex g_prompt_choice_mutex;
    // Process totals (TSGgml_MoePromptStreamChoiceCounters): spans the choice saw, spans the stream computed, spans the
    // conveyor computed, stream choices its memory plan found no room for, stream choices whose stacks did not lock, bytes the
    // streamed spans page-locked themselves (none where the load locked the stacks), stream choices that found no room though
    // their stacks were page-locked (at load, or by an earlier span).
    std::atomic<long long> g_prompt_choice_counters[7];

    void prompt_choice_first(int path)
    {
        std::lock_guard<std::mutex> lock(g_prompt_choice_mutex);
        int& first = g_prompt_choice[tsg::g_active_rank].first_path;
        if (first == 0) first = path;
    }

    void prompt_choice_time(bool stream, double ms, double bytes)
    {
        if (!(ms > 0) || !(bytes > 0)) return;
        std::lock_guard<std::mutex> lock(g_prompt_choice_mutex);
        PromptStreamChoice& c = g_prompt_choice[tsg::g_active_rank];
        if (c.held) return;
        int& calls = stream ? c.stream_calls : c.cold_calls;
        double& rate = stream ? c.stream_ns_per_byte : c.cold_ns_per_byte;
        const double v = ms * 1e6 / bytes;
        if (calls == 1) rate = v;
        else if (calls > 1) rate = 0.5 * (rate + v);
        ++calls;
    }

    bool prompt_cold_span_impl(const HostMoeSegment& hm, const float* x, const std::int32_t* ids, const float* w,
                               const std::uint8_t* pad, int cold_used, float* out)
    {
        const bool choose = prompt_cold_mode_of(hm) == kPromptColdAuto && g_backend != nullptr
            && g_backend_type == BACKEND_TYPE_CUDA && prompt_cold_layout(hm, cold_used);
        if (!choose) return prompt_cold_routes_impl(hm, x, ids, w, pad, cold_used, out);

        // The span's cold experts: the conveyor reads each once, and the stream uploads each once (its pads repeat a row's own
        // cold expert or the span's first one).
        const int T = hm.seq_len, n_exp = hm.num_experts;
        static thread_local std::vector<std::uint8_t> seen;
        seen.assign(static_cast<std::size_t>(n_exp), 0);
        int experts = 0;
        for (std::size_t i = 0, n = static_cast<std::size_t>(T) * cold_used; i < n; ++i)
        {
            const int e = ids[i];
            if (e < 0 || e >= n_exp) return prompt_cold_routes_impl(hm, x, ids, w, pad, cold_used, out);
            if (!seen[static_cast<std::size_t>(e)]) { seen[static_cast<std::size_t>(e)] = 1; ++experts; }
        }
        const double expert_bytes = static_cast<double>((hm.gate_bytes + hm.up_bytes + hm.down_bytes) / n_exp);
        const double bytes = experts * expert_bytes;

        PromptStreamChoice c;
        {
            std::lock_guard<std::mutex> lock(g_prompt_choice_mutex);
            c = g_prompt_choice[tsg::g_active_rank];
        }
        const bool stream_known = c.stream_calls >= 2, cold_known = c.cold_calls >= 2;
        const double est_stream = bytes * c.stream_ns_per_byte * 1e-6, est_cold = bytes * c.cold_ns_per_byte * 1e-6;   // ms
        // Measured, the lower estimate. Unmeasured, the stream first where the load locked this layer's stacks (its span costs
        // no locking), else the conveyor first (it takes any span), then the stream.
        const bool locked = !stream_known && host_pin_covers(hm.gate_data, static_cast<std::size_t>(hm.gate_bytes))
            && host_pin_covers(hm.up_data, static_cast<std::size_t>(hm.up_bytes))
            && host_pin_covers(hm.down_data, static_cast<std::size_t>(hm.down_bytes));
        const bool want_stream = stream_known && cold_known ? est_stream < est_cold : !stream_known && (locked || cold_known);
        g_prompt_choice_counters[0].fetch_add(1, std::memory_order_relaxed);
        static std::atomic<bool> s_logged{false};
        if (stream_known && cold_known && !s_logged.exchange(true))
        {
            std::fprintf(stderr, "[host-moe] tiered prompt spans: layer %d (%d rows, %d cold experts, %.1f MiB): the whole-stack stream "
                "est %.1f ms (%.2f GB/s measured) vs the cold path est %.1f ms (%.2f GB/s measured): %s. Chosen per layer and "
                "prompt step (TS_HOST_MOE_PROMPT_COLD unset); the stream also needs its memory plan to fit and its stacks "
                "page-locked.\n", hm.layer, T, experts, bytes / 1048576.0, est_stream, 1.0 / c.stream_ns_per_byte, est_cold,
                1.0 / c.cold_ns_per_byte, want_stream ? "the stream" : "the cold path");
            std::fflush(stderr);
        }
        static const bool s_timing = []() { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] != '0'; }();

        if (want_stream)
        {
            MoEFFNGraphParams p;
            p.hidden_in = const_cast<float*>(x);
            p.hidden_out = out;
            p.seq_len = T;
            p.hidden_dim = hm.hidden;
            p.n_ff = hm.n_ff;
            p.num_experts = n_exp;
            p.n_used = cold_used;
            p.selected_experts = ids;
            p.routing_weights = w;
            p.gate_data = hm.gate_data; p.gate_type = hm.gate_type; p.gate_ne0 = hm.gate_ne0; p.gate_ne1 = hm.gate_ne1; p.gate_total_bytes = hm.gate_bytes;
            p.up_data = hm.up_data; p.up_type = hm.up_type; p.up_ne0 = hm.up_ne0; p.up_ne1 = hm.up_ne1; p.up_total_bytes = hm.up_bytes;
            p.down_data = hm.down_data; p.down_type = hm.down_type; p.down_ne0 = hm.down_ne0; p.down_ne1 = hm.down_ne1; p.down_total_bytes = hm.down_bytes;
            p.activation_type = hm.activation;
            p.oai_alpha = hm.oai_alpha;
            p.oai_limit = hm.oai_limit;
            p.swiglu_limit = hm.activation == MOE_ACT_SWIGLU_SPLIT ? hm.swiglu_limit : 0.0f;
            p.run_on_cpu = true;
            p.allow_device_stream = true;
            int declined = 0;
            MoeStreamMemoryPlan plan;
            double pin_ms = 0;
            std::size_t streamed = 0;
            p.stream_declined = &declined;
            p.stream_plan = &plan;
            p.stream_pin_ms = &pin_ms;
            p.stream_bytes = &streamed;
            const std::size_t pinned_before = host_pinned_bytes();
            const auto t0 = std::chrono::steady_clock::now();
            const int ok = moe_ffn_prefill_graph_impl(p);
            const std::size_t pinned_after = host_pinned_bytes();
            if (pinned_after > pinned_before)
                g_prompt_choice_counters[5].fetch_add(static_cast<long long>(pinned_after - pinned_before), std::memory_order_relaxed);
            if (ok) host_read_barrier();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() - pin_ms;
            if (ok)
            {
                g_prompt_choice_counters[1].fetch_add(1, std::memory_order_relaxed);
                prompt_choice_first(1);
                prompt_choice_time(true, ms, static_cast<double>(streamed));
                if (s_timing)
                {
                    std::fprintf(stderr, "[HOSTMOE-PROMPT-STREAM] layer=%d rows=%d experts=%d %.1f MiB %.1f ms (page-locking %.1f ms) "
                        "| est stream %.1f ms, cold path %.1f ms\n", hm.layer, T, experts, streamed / 1048576.0, ms, pin_ms,
                        stream_known ? est_stream : -1.0, cold_known ? est_cold : -1.0);
                    std::fflush(stderr);
                }
                clear_last_error();
                return true;
            }
            if (s_timing && declined != 0)
            {
                // Every declined span, for counting (the lines below are warn-once): locked=1 where the stacks were locked.
                const bool was_locked = host_pin_covers(hm.gate_data, static_cast<std::size_t>(hm.gate_bytes))
                    && host_pin_covers(hm.up_data, static_cast<std::size_t>(hm.up_bytes))
                    && host_pin_covers(hm.down_data, static_cast<std::size_t>(hm.down_bytes));
                std::fprintf(stderr, "[HOSTMOE-PROMPT-STREAM] layer=%d rows=%d declined=%s locked=%d required=%.1f MiB free=%.1f MiB "
                    "reusable=%.1f MiB\n", hm.layer, T, declined == kStreamDeclinedNoRoom ? "no-room"
                    : declined == kStreamDeclinedNotPinned ? "not-locked" : "not-streamed", was_locked ? 1 : 0,
                    plan.required / 1048576.0, plan.free / 1048576.0, plan.reusable / 1048576.0);
            }
            if (declined == kStreamDeclinedNoRoom)
            {
                g_prompt_choice_counters[3].fetch_add(1, std::memory_order_relaxed);
                if (host_pin_covers(hm.gate_data, static_cast<std::size_t>(hm.gate_bytes))
                    && host_pin_covers(hm.up_data, static_cast<std::size_t>(hm.up_bytes))
                    && host_pin_covers(hm.down_data, static_cast<std::size_t>(hm.down_bytes)))
                {
                    g_prompt_choice_counters[6].fetch_add(1, std::memory_order_relaxed);
                    static std::atomic<bool> s_locked_noted{false};
                    if (!s_locked_noted.exchange(true))
                        std::fprintf(stderr, "[host-moe] layer %d (%d rows): its expert stacks are page-locked but the whole-stack "
                            "stream does not fit now (%.1f MiB required, %.1f MiB free, %.1f MiB reusable); the cold path takes the "
                            "span\n", hm.layer, T, plan.required / 1048576.0, plan.free / 1048576.0, plan.reusable / 1048576.0);
                }
                static std::atomic<bool> s_noted{false};
                if (!s_noted.exchange(true))
                    std::fprintf(stderr, "[host-moe] layer %d (%d rows): the whole-stack stream does not fit now (%s: %.1f MiB "
                        "required, %.1f MiB free, %.1f MiB reusable); the cold path takes the span\n", hm.layer, T, plan.reason,
                        plan.required / 1048576.0, plan.free / 1048576.0, plan.reusable / 1048576.0);
            }
            else if (declined == kStreamDeclinedNotPinned)
            {
                g_prompt_choice_counters[4].fetch_add(1, std::memory_order_relaxed);
                static std::atomic<bool> s_noted{false};
                if (!s_noted.exchange(true))
                    std::fprintf(stderr, "[host-moe] layer %d (%d rows): the whole-stack stream's expert stacks could not be "
                        "page-locked (host pinning off, over its budget or refused); the cold path takes the span\n", hm.layer, T);
            }
            else
            {
                static std::atomic<int> s_noted{0};
                if (s_noted.fetch_add(1, std::memory_order_relaxed) < 4)
                    std::fprintf(stderr, "[host-moe] layer %d (%d rows): the whole-stack stream failed (%s); the cold path takes "
                        "the span\n", hm.layer, T, declined != 0 ? "it would not stream" : g_last_error.c_str());
            }
            std::fflush(stderr);
        }

        const auto t0 = std::chrono::steady_clock::now();
        if (!prompt_cold_routes_impl(hm, x, ids, w, pad, cold_used, out)) return false;
        g_prompt_choice_counters[2].fetch_add(1, std::memory_order_relaxed);
        prompt_choice_first(2);
        prompt_choice_time(false, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), bytes);
        return true;
    }

    int moe_ffn_prefill_swiglu_quant_f32_impl(
        float* hidden_in,
        float* hidden_out,
        int seq_len,
        int hidden_dim,
        int n_ff,
        int num_experts,
        int n_used,
        const std::int32_t* selected_experts,
        const float* routing_weights,
        void* gate_data, int gate_type, std::int64_t gate_ne0, std::int64_t gate_ne1, std::int64_t gate_total_bytes,
        void* up_data,   int up_type,   std::int64_t up_ne0,   std::int64_t up_ne1,   std::int64_t up_total_bytes,
        void* down_data, int down_type, std::int64_t down_ne0, std::int64_t down_ne1, std::int64_t down_total_bytes,
        const float* gate_bias,
        const float* up_bias,
        const float* down_bias,
        int activation_type,
        float oai_alpha,
        float oai_limit,
        int run_on_cpu,
        const float* post_expert_norm = nullptr,
        float post_expert_norm_eps = 1e-8f)
    {
        MoEFFNGraphParams p;
        p.post_expert_norm = post_expert_norm;
        p.post_expert_norm_eps = post_expert_norm_eps;
        p.hidden_in = hidden_in;
        p.hidden_out = hidden_out;
        p.seq_len = seq_len;
        p.hidden_dim = hidden_dim;
        p.n_ff = n_ff;
        p.num_experts = num_experts;
        p.n_used = n_used;
        p.selected_experts = selected_experts;
        p.routing_weights = routing_weights;
        p.gate_data = gate_data;
        p.gate_type = gate_type;
        p.gate_ne0 = gate_ne0;
        p.gate_ne1 = gate_ne1;
        p.gate_total_bytes = gate_total_bytes;
        p.up_data = up_data;
        p.up_type = up_type;
        p.up_ne0 = up_ne0;
        p.up_ne1 = up_ne1;
        p.up_total_bytes = up_total_bytes;
        p.down_data = down_data;
        p.down_type = down_type;
        p.down_ne0 = down_ne0;
        p.down_ne1 = down_ne1;
        p.down_total_bytes = down_total_bytes;
        p.gate_bias = gate_bias;
        p.up_bias = up_bias;
        p.down_bias = down_bias;
        p.activation_type = activation_type;
        p.oai_alpha = oai_alpha;
        p.oai_limit = oai_limit;
        p.run_on_cpu = run_on_cpu != 0;
        // The per-op entry points may stream their experts too, but ONLY
        // outside tensor parallelism: under TP they are driven through
        // RunPerRank, where every rank would stream its own copy of the
        // same unsharded expert layer to its own device at once. A single
        // device is the case that matters here — it is the path GPT-OSS
        // takes at prefill (no fused whole-model prefill graph, hence no
        // seam), and leaving it host-only cost gpt-oss-20b
        // 4-10x against llama.cpp on every offloaded prefill.
        p.allow_device_stream =
            !tsg::multi_device_live();
        if (post_expert_norm != nullptr)
        {
            // Only the dedicated Muse Spark ABI supplies this weight. Its
            // offloaded layers execute once, including under TP; resident
            // per-rank expert slices use run_on_cpu=false. Keep the other
            // models' TP prohibition and require explicit Spark opt-in.
            const char* enabled = std::getenv("TS_MUSE_SPARK_STREAM_EXPERTS");
            p.allow_device_stream = enabled != nullptr && std::strcmp(enabled, "1") == 0;
        }
        return moe_ffn_prefill_graph_impl(p);
    }

} // namespace

namespace tsg
{
    ggml_tensor* apply_moe_expert_scale(ggml_context* ctx, ggml_tensor* product,
        ggml_tensor* scales, ggml_tensor* ids)
    {
        if (scales == nullptr) return product;
        // Each route's product times its expert's scale, as graph ops. ggml-cuda before 1.2.0 fused this reshape, repeat,
        // gather and multiply into its NVFP4 products (ggml_cuda_get_mul_mat_id_scale); 1.2.0 replaced that fusion with the
        // per-expert weight-scale operand of ggml_mul_mat_id_ext, which these products leave unset
        // (ggml_ops_scaled_products.h), so on ggml-cuda the four ops now run on their own.
        const auto experts = ggml_nelements(scales);
        ggml_tensor* table = ggml_reshape_3d(ctx, scales, 1, experts, 1);
        ggml_tensor* rows = ggml_repeat_4d(ctx, table, 1, experts, ids->ne[1], 1);
        return ggml_mul(ctx, product, ggml_get_rows(ctx, rows, ids));
    }

    int moe_stream_rows_threshold() { return moe_offload_stream_batch_threshold(); }
    bool moe_stage_prefetch_enabled() { return stage_prefetch_enabled_impl(); }
    void moe_stage_prefetch_start(const HostMoeSegment& hm) { stage_prefetch_start_impl(hm); }
    void moe_stage_prefetch_join() { stage_prefetch_join_impl(); }
    // A pass's end: the staging threads joined and every stack its seams did not take retired. A later pass (another
    // model's, whose experts may be mapped at the same addresses) stages its own; it never takes one staged for this.
    void moe_stage_prefetch_retire()
    {
        stage_prefetch_join_impl();
        for (StagePrefetch& s : g_stage_prefetch)
        {
            s.active = false;
            s.src[0] = s.src[1] = s.src[2] = nullptr;
        }
    }
    bool moe_stage_prefetch_take(const void* gate, const void* up, const void* down, ggml_backend_buffer_t& buf,
                                 std::size_t offset[3], std::size_t bytes[3])
    { return stage_prefetch_take_impl(gate, up, down, buf, offset, bytes); }
    long long moe_stage_prefetch_hits() { return stage_prefetch_hits_impl(); }
    void moe_stage_prefetch_release() { stage_prefetch_release_impl(); }

    void prefetch_mapped_ranges(const std::uint8_t* base,
        const std::vector<std::pair<std::size_t, std::size_t>>& ranges)
    {
        prefetch_mapped_ranges_impl(base, ranges);
    }

    // Host-side routed-expert FFN, shared by the standalone MoE op (when the
    // caller passes run_on_cpu) and by the whole-model decode graphs' CPU
    // offload segments. Declared in ggml_ops_internal.h; see there for the
    // buffer contract.
    //
    // Routing is decided by the caller — the whole-model graphs keep the router
    // on the accelerator and hand down the ids/weights they computed — so the
    // host and device paths select the same experts with the same weights and
    // differ only in where the three matmuls run.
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
        bool allow_device_stream,
        const float* route_up_scales,
        const std::array<const float*, 3>& expert_scales, int q8_fp4_activations,
        float swiglu_limit)
    {
        MoEFFNGraphParams p;
        // The graph builder takes a mutable input pointer because the
        // accelerator path may bind it as a zero-copy read-write buffer; the
        // host path only ever reads it.
        p.hidden_in = const_cast<float*>(hidden_in);
        p.hidden_out = hidden_out;
        p.seq_len = seq_len;
        p.hidden_dim = hidden_dim;
        p.n_ff = n_ff;
        p.num_experts = num_experts;
        p.n_used = n_used;
        p.selected_experts = selected_experts;
        p.routing_weights = routing_weights;
        p.gate_data = gate_data;
        p.gate_type = gate_type;
        p.gate_ne0 = gate_ne0;
        p.gate_ne1 = gate_ne1;
        p.gate_total_bytes = gate_bytes;
        p.up_data = up_data;
        p.up_type = up_type;
        p.up_ne0 = up_ne0;
        p.up_ne1 = up_ne1;
        p.up_total_bytes = up_bytes;
        p.down_data = down_data;
        p.down_type = down_type;
        p.down_ne0 = down_ne0;
        p.down_ne1 = down_ne1;
        p.down_total_bytes = down_bytes;
        p.gate_bias = gate_bias;
        p.up_bias = up_bias;
        p.down_bias = down_bias;
        p.activation_type = activation_type;
        p.oai_alpha = oai_alpha;
        p.oai_limit = oai_limit;
        p.run_on_cpu = true;
        p.allow_device_stream = allow_device_stream;
        p.route_up_scales = route_up_scales;
        p.expert_scales = expert_scales;
        p.q8_fp4_activations = q8_fp4_activations;
        p.swiglu_limit = activation_type == 0 ? swiglu_limit : 0.0f;
        // A prompt-width layer whose stacks exceed the staging bound streams them a group of experts at a time.
        if (const int per_group = moe_grouped_experts_per_group(p, 0, false))
            return moe_ffn_stream_grouped_impl(p, per_group) != 0;
        return moe_ffn_prefill_graph_impl(p) != 0;
    }

    bool moe_prompt_cold_routes(const HostMoeSegment& hm, const float* x, const std::int32_t* ids, const float* weights,
                                const std::uint8_t* pad, int cold_used, float* out)
    {
        return prompt_cold_routes_impl(hm, x, ids, weights, pad, cold_used, out);
    }

    bool moe_prompt_cold_span(const HostMoeSegment& hm, const float* x, const std::int32_t* ids, const float* weights,
                              const std::uint8_t* pad, int cold_used, float* out)
    {
        return prompt_cold_span_impl(hm, x, ids, weights, pad, cold_used, out);
    }

    void moe_mapped_sources_forget(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans)
    {
        std::lock_guard<std::mutex> lock(g_mapped_sources_mutex);
        for (auto it = g_mapped_sources.begin(); it != g_mapped_sources.end();)
        {
            bool overlaps = false;
            for (const auto& s : spans) overlaps |= it->start < s.second && s.first < it->end;
            if (overlaps) { close_mapped_source_locked(*it); it = g_mapped_sources.erase(it); }
            else ++it;
        }
    }

    void moe_mapped_sources_forget_all()
    {
        std::lock_guard<std::mutex> lock(g_mapped_sources_mutex);
        for (MappedSource& m : g_mapped_sources) close_mapped_source_locked(m);
        g_mapped_sources.clear();
    }

    std::atomic<int> g_whole_layer_prompt_override{ -2 };   // TSGgml_MoeWholeLayerPromptMode: -2 none, else the mode
    std::mutex g_whole_layer_stacks_mutex;
    std::unordered_set<const void*> g_whole_layer_stacks;  // gate stacks of the whole host layers marked for the conveyor

    bool moe_whole_layer_prompt_conveyor(const HostMoeSegment& hm)
    {
        // By default only the layers the model marked (TSGgml_MoeWholeLayerPromptStacks: whole host layers whose experts the
        // host's page cache cannot hold), on ggml_vulkan. Where the cache holds them the stream path's uploads from cached pages
        // are faster: Qwen3.8 Flash Next --n-cpu-moe 18 on an A40 (16 GiB of host experts, cached), ABBA x3 with the conveyor
        // on every whole layer: an 8K prompt 13.4 -> 20.2 s, at C=4 49.3 -> 69.9 s. Not ggml_cuda: its stream path's rows are
        // the resident layers' exactly while the conveyor's grouped products round elsewhere (9.1e-3 from them on the V4.1
        // fixture; on the Qwen4Exp streamed-prefill check the prompt row 2.26e-2 from F32 against the resident span's 1.46e-2,
        // 1.55x, past its 1.25x share). TS_HOST_MOE_WHOLE_LAYER_PROMPT: 1 every whole host layer on either backend, 0 none.
        static const int s_env = [] {
            const char* e = std::getenv("TS_HOST_MOE_WHOLE_LAYER_PROMPT");
            if (e == nullptr || e[0] == 0) return -1;
            return e[0] == '0' ? 0 : 1;
        }();
        const int forced = g_whole_layer_prompt_override.load(std::memory_order_relaxed);
        const int mode = forced != -2 ? forced : s_env;
        bool on = mode > 0;
        if (mode < 0 && g_backend_type == BACKEND_TYPE_VULKAN)
        {
            std::lock_guard<std::mutex> lock(g_whole_layer_stacks_mutex);
            on = g_whole_layer_stacks.count(hm.gate_data) != 0;
        }
        // One device: a mesh's stages plan whole host layers without tiers, and the conveyor has not run on one.
        if (!on || !moe_prompt_conveyor_backend() || tsg::multi_device_live())
            return false;
        // Only experts the mapping serves from their file, which the conveyor reads with many preads in flight: packed copies
        // in pinned host memory already stream to the device at the bus's rate, and the conveyor would copy them once more.
        return mapped_source_of(hm.gate_data).first >= 0 && (hm.up_data == nullptr || mapped_source_of(hm.up_data).first >= 0)
            && mapped_source_of(hm.down_data).first >= 0;
    }

    void moe_whole_layer_stacks_forget(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans)
    {
        std::lock_guard<std::mutex> lock(g_whole_layer_stacks_mutex);
        for (auto it = g_whole_layer_stacks.begin(); it != g_whole_layer_stacks.end();)
        {
            const auto a = reinterpret_cast<std::uintptr_t>(*it);
            bool inside = false;
            for (const auto& s : spans) inside |= a >= s.first && a < s.second;
            it = inside ? g_whole_layer_stacks.erase(it) : std::next(it);
        }
    }

    void moe_whole_layer_stacks_forget_all()
    {
        std::lock_guard<std::mutex> lock(g_whole_layer_stacks_mutex);
        g_whole_layer_stacks.clear();
    }

    void moe_prompt_cold_note(long long device_routes, long long device_experts, long long device_bytes)
    {
        g_prompt_cold_counters[0].fetch_add(1, std::memory_order_relaxed);
        g_prompt_cold_counters[2].fetch_add(device_routes, std::memory_order_relaxed);
        g_prompt_cold_counters[4].fetch_add(device_experts, std::memory_order_relaxed);
        g_prompt_cold_counters[5].fetch_add(device_bytes, std::memory_order_relaxed);
    }

    std::pair<int, std::uint64_t> moe_mapped_source(const void* p) { return mapped_source_of(p); }

    void moe_prompt_cold_release_device()
    {
        moe_pinned_window_release_staging();
        if (!g_prompt_cold_device_used.exchange(false, std::memory_order_relaxed)) return;
        // The device staging and the routes' rows (the pinned host buffers stay: host memory, reused by the next pass).
        GroupedStreamSlot& slot = g_grouped_slots[tsg::g_active_rank];
        std::lock_guard<std::mutex> lock(slot.mutex);
        if (slot.backend != g_backend) return;
        if (slot.staging != nullptr) ggml_backend_buffer_free(slot.staging);
        if (slot.io != nullptr) ggml_backend_buffer_free(slot.io);
        slot.staging = nullptr; slot.staging_size = 0;
        slot.io = nullptr; slot.io_size = 0;
    }

    // The worker count the host expert matmul uses by default, so other
    // host-MoE callers (DeepSeek V4 drives its own ggml CPU backend through
    // the scheduler rather than through this seam) inherit the same measured
    // rule instead of re-deriving one.
    int host_moe_default_thread_count()
    {
        return moe_cpu_thread_count();
    }

    int host_moe_explicit_thread_count()
    {
        return g_moe_cpu_threads_override.load(std::memory_order_relaxed);
    }

    void moe_set_host_thread_count(int threads)
    {
        g_moe_cpu_threads_override.store(threads > 0 ? threads : 0, std::memory_order_relaxed);
        // The pool latches its thread count at creation, so rebuild it when one
        // already exists (the flag is parsed before the model loads, but a
        // reload must not keep the previous run's count either).
        {
            std::lock_guard<std::mutex> compute_lock(g_moe_cpu_compute_mutex);
            std::lock_guard<std::mutex> lock(g_moe_cpu_backend_mutex);
            rebuild_moe_cpu_threadpool_locked();
        }
        // The one-token decode team latches its size the same way: drop it, and
        // the next offloaded decode builds it at the new count.
        host_moe_decode_release();
    }

    void moe_ffn_host_release()
    {
        // Give the locked expert pages back first: a model reload maps a new
        // GGUF, and leaving the previous one pinned would charge its bytes to
        // the pin budget forever.
        host_pin_release_all();
        host_moe_decode_release();
        moe_grouped_stream_release();
        std::lock_guard<std::mutex> compute_lock(g_moe_cpu_compute_mutex);
        std::lock_guard<std::mutex> lock(g_moe_cpu_backend_mutex);
        if (g_spark_cpu_moe_gallocr != nullptr)
        {
            ggml_gallocr_free(g_spark_cpu_moe_gallocr);
            g_spark_cpu_moe_gallocr = nullptr;
        }
        g_spark_cpu_moe_arena_logged = false;
        g_spark_cpu_moe_reused_calls = 0;
        if (g_moe_cpu_backend != nullptr)
        {
            ggml_backend_free(g_moe_cpu_backend);
            g_moe_cpu_backend = nullptr;
        }
        if (g_moe_cpu_threadpool != nullptr)
        {
            ggml_threadpool_free(g_moe_cpu_threadpool);
            g_moe_cpu_threadpool = nullptr;
        }
    }

    // ------------------------------------------------------------------
    // Whole-model decode graph segmentation (see ggml_ops_internal.h)
    // ------------------------------------------------------------------
    bool host_moe_verify_enabled()
    {
        static const bool s_on = []() {
            const char* e = std::getenv("TS_HOST_MOE_VERIFY");
            return e != nullptr && e[0] == '1';
        }();
        return s_on;
    }

    int host_moe_graph_node_index(ggml_cgraph* graph, ggml_tensor* t)
    {
        if (graph == nullptr || t == nullptr)
            return -1;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i)
            if (ggml_graph_node(graph, i) == t)
                return i;
        return -1;
    }

    bool host_moe_build_segment_ends(
        ggml_cgraph* graph,
        const std::vector<HostMoeSegment>& segments,
        std::vector<int>& seg_end,
        const char* kernel_name)
    {
        seg_end.clear();
        if (segments.empty())
            return true;
        if (graph == nullptr)
        {
            set_last_error(std::string(kernel_name) + ": host-MoE segmentation needs a built graph.");
            return false;
        }

        const int n_nodes = ggml_graph_n_nodes(graph);
        seg_end.reserve(segments.size() + 1);
        for (const HostMoeSegment& hm : segments)
        {
            if (hm.device_op)
            {
                // The operation runs after the last node it reads. An input that is a leaf (the span's input, or an
                // earlier device operation's output bound outside the allocator) is whole before the pass or before
                // any later operation, so it places no cut: two operations in a row (a scatter, then the next
                // half-layer's read) run with an empty segment between them.
                int cut = seg_end.empty() ? 0 : seg_end.back();
                bool any_node = false;
                for (ggml_tensor* t : hm.device_inputs)
                {
                    const int i = host_moe_graph_node_index(graph, t);
                    if (i < 0 && (t == nullptr || t->op != GGML_OP_NONE))
                    {
                        set_last_error(std::string(kernel_name) + ": a device operation's input is missing from the graph.");
                        seg_end.clear();
                        return false;
                    }
                    if (i >= 0) any_node = true;
                    if (i + 1 > cut) cut = i + 1;
                }
                if (hm.device_inputs.empty() || (!seg_end.empty() && (cut < seg_end.back() || (any_node && cut == seg_end.back()))))
                {
                    set_last_error(std::string(kernel_name) + ": host-MoE segments are not in graph order.");
                    seg_end.clear();
                    return false;
                }
                seg_end.push_back(cut);
                continue;
            }
            // A leaf (an input, or a device operation's output bound outside the allocator) is whole before the
            // pass, or before any segment after the operation: only computed tensors place the cut.
            auto placed = [&](const ggml_tensor* t, int i) { return i >= 0 || (t != nullptr && t->op == GGML_OP_NONE); };
            const int i_in = host_moe_graph_node_index(graph, hm.moe_in);
            const int i_id = host_moe_graph_node_index(graph, hm.sel_ids);
            const int i_w  = host_moe_graph_node_index(graph, hm.weights);
            if (!placed(hm.moe_in, i_in) || !placed(hm.sel_ids, i_id) || !placed(hm.weights, i_w)
                || (i_in < 0 && i_id < 0 && i_w < 0))
            {
                set_last_error(std::string(kernel_name) + ": host-MoE boundary tensor missing from the graph.");
                seg_end.clear();
                return false;
            }
            int cut = (i_in > i_id ? (i_in > i_w ? i_in : i_w) : (i_id > i_w ? i_id : i_w)) + 1;
            if (hm.verify_gpu != nullptr)
            {
                const int i_v = host_moe_graph_node_index(graph, hm.verify_gpu);
                if (i_v + 1 > cut) cut = i_v + 1;
            }
            if (hm.up_scales != nullptr)   // read back with the weights
            {
                const int i_s = host_moe_graph_node_index(graph, hm.up_scales);
                if (i_s + 1 > cut) cut = i_s + 1;
            }
            if (hm.pred_next != nullptr)   // the read-ahead's guess is read at this seam: it precedes the cut
            {
                const int i_p = host_moe_graph_node_index(graph, hm.pred_next);
                if (i_p + 1 > cut) cut = i_p + 1;
            }
            if (!seg_end.empty() && cut <= seg_end.back())
            {
                set_last_error(std::string(kernel_name) + ": host-MoE segments are not in graph order.");
                seg_end.clear();
                return false;
            }
            seg_end.push_back(cut);
        }
        seg_end.push_back(n_nodes);
        // A device operation's outputs are read only after it runs.
        for (std::size_t k = 0; k < segments.size(); ++k)
        {
            const std::vector<ggml_tensor*>& outs = segments[k].device_outputs;
            if (!segments[k].device_op || outs.empty()) continue;
            for (int i = 0; i < seg_end[k]; ++i)
            {
                const ggml_tensor* node = ggml_graph_node(graph, i);
                for (const ggml_tensor* src : node->src)
                {
                    if (src == nullptr) continue;
                    const ggml_tensor* base = src->view_src ? src->view_src : src;
                    if (std::find(outs.begin(), outs.end(), base) != outs.end())
                    {
                        set_last_error(std::string(kernel_name) + ": node " + std::to_string(i) + " (" + ggml_op_desc(node)
                            + ") reads a device operation's output before the operation runs (cut " + std::to_string(seg_end[k]) + ").");
                        seg_end.clear();
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // ---- ggml_cuda and discrete ggml_vulkan: a decode seam's transfers queued through pinned memory --------------------
    // On ggml_cuda each of a seam's transfers waited for a stream of its own (ggml_backend_cuda_buffer_set_tensor, _get_tensor and
    // _memset_tensor synchronize cudaStreamPerThread): the ids, weights and read-ahead scores read, the plan's slots and weights
    // written, moe_out cleared, 10 to 50 us each and all of them with the device idle. DeepSeek V4.1 Flash 1214 IQ2_XXS over
    // two MIG slices of an RTX PRO 6000: 3 to 4 ms of a 19-layer stage's 26 ms decode pass. Queued, they join the segment's
    // submit and its one synchronize, as below.
    //
    // ggml-vulkan's synchronous tensor_set / tensor_get on device-local memory each record a copy in a command buffer of their
    // own on the transfer queue and block on a fence (ggml_vk_buffer_write_2d / _read_2d: vkWaitForFences, a sleeping wait);
    // a tiered decode seam made six to eight of them (its ids, input and weights read, the tier plan's slots, weights and
    // scales written, moe_out uploaded). From and into the device's pinned host memory (its host buffer type,
    // ggml_vk_host_malloc) ggml_backend_tensor_get_async / _set_async record the copy in the backend's own compute command
    // buffer instead, without a wait: a segment's reads join its submit and its one synchronize, the tier plan's writes go in
    // front of the tier part's nodes and moe_out's upload in front of the next segment's (ggml_backend_vk_graph_compute opens
    // every graph with a full barrier, behind which its nodes read what the copies wrote). The bytes are the same, so the
    // results are. Decode and verify widths only (the prompt spans' transfers are a sliver of their work); one device
    // (pinned memory belongs to device 0; vulkan_queued_transfers). Without pinned memory the transfers wait, as before.
    bool vulkan_queued_transfers(ggml_backend_t backend)
    {
        if (g_backend_type != BACKEND_TYPE_VULKAN || backend == nullptr || tsg::g_device_count.load(std::memory_order_acquire) > 1)
            return false;
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        return dev != nullptr && get_device_static_props(dev).type == GGML_BACKEND_DEVICE_TYPE_GPU;
    }

    namespace
    {
        constexpr int kSeamIoMaxRows = 64;
        constexpr std::size_t kSeamIoAlign = 256;

        struct SeamIoArena
        {
            std::mutex mutex;
            ggml_backend_t backend = nullptr;
            ggml_backend_buffer_t buffer = nullptr;
            std::size_t size = 0;
        };
        SeamIoArena g_seam_io_arenas[TSG_MAX_DEVICES];   // by rank: the stages of a layer split take turns within a step

        // The backends whose seams queue their transfers: every ggml_cuda device (page-locked memory is all devices'), and a
        // discrete ggml_vulkan one alone.
        bool seam_io_queues(ggml_backend_t backend)
        {
            return backend != nullptr && (g_backend_type == BACKEND_TYPE_CUDA || vulkan_queued_transfers(backend));
        }

        std::atomic<long long> g_seam_io_passes{0};   // passes that queued their seams' transfers (TSGgml_HostMoeSeamIoPasses)

        // ggml-vulkan frees its pinned allocations with its static instance at exit, after the device: a buffer still held
        // then faults (as the prompt conveyor's halves did, 3c4e3a28). Freed first; skipped while a pass holds the arena.
        void seam_io_arena_free_at_exit()
        {
            for (SeamIoArena& arena : g_seam_io_arenas)
            {
                std::unique_lock<std::mutex> lock(arena.mutex, std::try_to_lock);
                if (!lock.owns_lock()) continue;
                if (arena.buffer != nullptr) ggml_backend_buffer_free(arena.buffer);
                arena.buffer = nullptr;
                arena.size = 0;
                arena.backend = nullptr;
            }
        }

        std::size_t seam_io_round(std::size_t bytes) { return (bytes + kSeamIoAlign - 1) / kSeamIoAlign * kSeamIoAlign; }
        std::size_t seam_io_bytes(const ggml_tensor* t) { return t != nullptr ? seam_io_round(ggml_nbytes(t)) : 0; }
    }

    struct HostMoeSeamIo
    {
        ggml_backend_t backend = nullptr;
        ggml_backend_buffer_type_t device_buft = nullptr;
        std::uint8_t* base = nullptr;
        std::size_t size = 0, used = 0;
        // The inputs read for the seam `pre` behind its segment (host_moe_seam_io_read), in the arena until the next seam.
        const HostMoeSegment* pre = nullptr;
        const std::int32_t* ids = nullptr;
        const float* moe_in = nullptr;
        const float* weights = nullptr;
        const float* up_scales = nullptr;
        const float* pred_next = nullptr;

        void* take(std::size_t bytes)
        {
            bytes = seam_io_round(bytes);
            if (used + bytes > size) return nullptr;
            void* p = base + used;
            used += bytes;
            return p;
        }

        // A tensor ggml's asynchronous copies take: one of the backend's own device buffers (ggml-cuda's and ggml-vulkan's
        // get/set_tensor_async assert the buffer type).
        bool takes(const ggml_tensor* t) const
        {
            if (!host_moe_tensor_placed(t)) return false;
            const ggml_tensor* b = t->view_src != nullptr ? t->view_src : t;
            return ggml_backend_buffer_get_type(b->buffer) == device_buft;
        }
    };

    namespace
    {
        thread_local HostMoeSeamIo* t_seam_io = nullptr;

        // The pass's seam I/O, or null for the synchronous transfers: seam_io_queues' backends, decode and verify widths, a
        // pinned arena of the size the pass's widest seam needs.
        bool seam_io_begin(HostMoeSeamIo& io, std::unique_lock<std::mutex>& hold, const std::vector<HostMoeSegment>& segments,
                           ggml_backend_t backend)
        {
            if (segments.empty() || !seam_io_queues(backend) || host_moe_seam_fault(kSeamFaultPinnedUnavailable))
                return false;
            // (On ggml_cuda an adaptive swap's experts keep their own copies: page-locked sources need no staging.)
            const bool cuda = g_backend_type == BACKEND_TYPE_CUDA;
            // (The fused-op backend, which runs a graph with TensorSharp's own nodes, is no device's: it names no host memory.)
            ggml_backend_dev_t dev = ggml_backend_get_device(cuda ? g_backend : backend);
            std::size_t need = 0;
            for (const HostMoeSegment& hm : segments)
            {
                if (hm.device_op || hm.io_wait) continue;
                if (hm.seq_len > kSeamIoMaxRows) return false;
                const std::size_t act = seam_io_round(static_cast<std::size_t>(hm.hidden) * hm.seq_len * sizeof(float));
                const std::size_t routes = seam_io_round(static_cast<std::size_t>(hm.n_used) * hm.seq_len * sizeof(float));
                need = std::max(need, 2 * act + 4 * routes + seam_io_bytes(hm.hot_slot) + seam_io_bytes(hm.hot_weight)
                    + seam_io_bytes(hm.hot_scales) + seam_io_bytes(hm.hot_slot_b) + seam_io_bytes(hm.hot_weight_b)
                    + seam_io_bytes(hm.pred_next)
                    + (hm.hot_tier != nullptr && !cuda ? seam_io_round(moe_hot_tier_swap_bytes(*hm.hot_tier)) + 8 * kSeamIoAlign : 0));
            }
            if (need == 0) return false;
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
            if (host_buft == nullptr) return false;
            SeamIoArena& a = g_seam_io_arenas[g_active_rank];
            hold = std::unique_lock<std::mutex>(a.mutex);
            if (a.buffer != nullptr && ((!cuda && a.backend != backend) || a.size < need))
            {
                // Nothing of the last pass is in flight (it ended on a synchronize), but another backend's might be. (CUDA's
                // page-locked memory is no backend's, and the last one may be gone.)
                if (!cuda && a.backend != nullptr) sync_backend(a.backend);
                ggml_backend_buffer_free(a.buffer);
                a.buffer = nullptr;
                a.size = 0;
            }
            if (a.buffer == nullptr)
            {
                static std::once_flag s_exit;
                std::call_once(s_exit, [] { std::atexit(seam_io_arena_free_at_exit); });
                const std::size_t size = std::max<std::size_t>(need, 1u << 20);
                a.buffer = ggml_backend_buft_alloc_buffer(host_buft, size);
                // ggml falls back to an ordinary CPU buffer when it cannot pin: its copies would stage and wait.
                if (a.buffer != nullptr && ggml_backend_buffer_get_type(a.buffer) != host_buft)
                {
                    ggml_backend_buffer_free(a.buffer);
                    a.buffer = nullptr;
                }
                if (a.buffer == nullptr)
                {
                    static std::atomic<bool> warned{false};
                    if (!warned.exchange(true))
                        std::fprintf(stderr, "[host-moe] no pinned host memory for the seams' transfers (%zu bytes); "
                            "each seam reads and writes the device synchronously\n", size);
                    hold.unlock();
                    return false;
                }
                a.size = ggml_backend_buffer_get_size(a.buffer);
                a.backend = backend;
            }
            io.backend = backend;
            io.device_buft = ggml_backend_get_default_buffer_type(backend);
            io.base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(a.buffer));
            io.size = a.size;
            io.used = 0;
            return true;
        }

        // Queues the reads of a seam's inputs (ids, input, weights, up scales) behind the segment that produced them; the
        // caller's synchronize completes them. A tensor without memory is left to host_moe_compute_segment's guards.
        void host_moe_seam_io_read(HostMoeSeamIo& io, const HostMoeSegment& hm)
        {
            io.used = 0;
            io.pre = nullptr;
            io.ids = nullptr; io.moe_in = io.weights = io.up_scales = io.pred_next = nullptr;
            // (A pinned window's tier computes every route on the device: the host reads the rows only where that fails.)
            const bool rows = hm.hot_tier == nullptr || !moe_pinned_window_streams(*hm.hot_tier, hm);
            if (!io.takes(hm.sel_ids) || (rows && !io.takes(hm.moe_in)) || !io.takes(hm.weights)
                || (hm.up_scales != nullptr && !io.takes(hm.up_scales)))
                return;
            const std::size_t acts = static_cast<std::size_t>(hm.hidden) * hm.seq_len * sizeof(float);
            const std::size_t routes = static_cast<std::size_t>(hm.n_used) * hm.seq_len * sizeof(float);
            void* ids = io.take(routes);
            void* x = rows ? io.take(acts) : nullptr;
            void* w = io.take(routes);
            void* s = hm.up_scales != nullptr ? io.take(routes) : nullptr;
            if (ids == nullptr || (rows && x == nullptr) || w == nullptr || (hm.up_scales != nullptr && s == nullptr))
            {
                io.used = 0;
                return;
            }
            ggml_backend_tensor_get_async(io.backend, hm.sel_ids, ids, 0, routes);
            if (rows) ggml_backend_tensor_get_async(io.backend, hm.moe_in, x, 0, acts);
            ggml_backend_tensor_get_async(io.backend, hm.weights, w, 0, routes);
            if (s != nullptr) ggml_backend_tensor_get_async(io.backend, hm.up_scales, s, 0, routes);
            if (hm.pred_next != nullptr && io.takes(hm.pred_next))
                if (void* p = io.take(ggml_nbytes(hm.pred_next)))
                {
                    ggml_backend_tensor_get_async(io.backend, hm.pred_next, p, 0, ggml_nbytes(hm.pred_next));
                    io.pred_next = static_cast<const float*>(p);
                }
            io.pre = &hm;
            io.ids = static_cast<const std::int32_t*>(ids);
            io.moe_in = static_cast<const float*>(x);
            io.weights = static_cast<const float*>(w);
            io.up_scales = static_cast<const float*>(s);
        }

        // The seam's input `t` into `dst`: what host_moe_seam_io_read queued for this seam (complete since the caller's
        // synchronize), else a synchronous read.
        void seam_get(const HostMoeSegment& hm, const ggml_tensor* t, void* dst, std::size_t bytes)
        {
            const HostMoeSeamIo* io = t_seam_io;
            const void* pre = nullptr;
            if (io != nullptr && io->pre == &hm)
                pre = t == hm.sel_ids ? static_cast<const void*>(io->ids) : t == hm.moe_in ? static_cast<const void*>(io->moe_in)
                    : t == hm.weights ? static_cast<const void*>(io->weights) : t == hm.up_scales ? static_cast<const void*>(io->up_scales)
                    : t == hm.pred_next ? static_cast<const void*>(io->pred_next) : nullptr;
            if (pre != nullptr) std::memcpy(dst, pre, bytes);
            else ggml_backend_tensor_get(t, dst, 0, bytes);
        }
    }

    long long host_moe_seam_io_passes() { return g_seam_io_passes.load(std::memory_order_relaxed); }

    void host_moe_seam_set(ggml_tensor* t, const void* data, std::size_t bytes, std::size_t offset)
    {
        HostMoeSeamIo* io = t_seam_io;
        void* p = io != nullptr && io->takes(t) ? io->take(bytes) : nullptr;
        if (p == nullptr)
        {
            ggml_backend_tensor_set(t, data, offset, bytes);
            return;
        }
        std::memcpy(p, data, bytes);
        ggml_backend_tensor_set_async(io->backend, t, p, offset, bytes);
    }

    // host_moe_seam_set of zeros.
    static void host_moe_seam_zero(ggml_tensor* t, std::size_t bytes)
    {
        HostMoeSeamIo* io = t_seam_io;
        void* p = io != nullptr && io->takes(t) ? io->take(bytes) : nullptr;
        if (p == nullptr)
        {
            ggml_backend_tensor_memset(t, 0, 0, bytes);
            return;
        }
        std::memset(p, 0, bytes);
        ggml_backend_tensor_set_async(io->backend, t, p, 0, bytes);
    }

    bool host_moe_compute_segment(const HostMoeSegment& hm, std::vector<float>& out, const char* kernel_name,
                                  HostMoeStagedInputs* staged, bool allow_device_stream,
                                  void (*after_split)(void*), void* after_split_ctx, bool* in_place, const HostMoeSegment* following)
    {
        if (in_place != nullptr) *in_place = false;
        if (hm.moe_in == nullptr || hm.sel_ids == nullptr ||
            hm.weights == nullptr || hm.moe_out == nullptr)
        {
            set_last_error(std::string(kernel_name) + ": incomplete host-MoE segment binding.");
            return false;
        }

        // Scratch reused across layers, tokens and ranks. The shapes are fixed
        // for a given model, so after the first token these never reallocate.
        static thread_local std::vector<float> s_moe_in;
        static thread_local std::vector<float> s_weights;
        static thread_local std::vector<std::int32_t> s_ids;

        const std::size_t act_count = static_cast<std::size_t>(hm.hidden) * static_cast<std::size_t>(hm.seq_len);
        const std::size_t route_count = static_cast<std::size_t>(hm.n_used) * static_cast<std::size_t>(hm.seq_len);
        s_moe_in.resize(act_count);
        s_ids.resize(route_count);
        s_weights.resize(route_count);
        out.resize(act_count);

        // The graph tensors the seam reads must have memory (host_moe_seam_count): ggml aborts the process on a read of one
        // the step's allocator did not place. Where nothing reads the layer's result either (moe_out not placed), the seam
        // has nothing to compute; otherwise the step fails as a graph's compute allocation does, and the runtime frees
        // memory and retries it.
        const bool inputs_placed = host_moe_tensor_placed(hm.sel_ids) && host_moe_tensor_placed(hm.moe_in)
            && host_moe_tensor_placed(hm.weights) && !host_moe_seam_fault(kSeamFaultInputsUnplaced);
        if (!inputs_placed)
        {
            // (A placed tier part would run on what the seam had not written: the step fails instead.)
            const bool tier_part_placed = hm.hot_tier != nullptr && (host_moe_tensor_placed(hm.tsm_hot)
                || host_moe_tensor_placed(hm.hot_slot) || host_moe_tensor_placed(hm.hot_weight));
            if (!host_moe_tensor_placed(hm.moe_out) && !tier_part_placed)
            {
                host_moe_seam_count(1);
                std::fill(out.begin(), out.end(), 0.0f);
                return true;
            }
            host_moe_seam_count(2);
            set_last_error(std::string(kernel_name) + ": failed to allocate the graph's compute memory (layer "
                + std::to_string(hm.layer) + "'s host-MoE seam: its inputs have no device memory).");
            return false;
        }

        // The caller synchronized the segment that produced these, so the reads
        // see its results (or the reads it queued behind it: seam_get).
        seam_get(hm, hm.sel_ids, s_ids.data(), route_count * sizeof(std::int32_t));
        moe_routing_count(hm.gate_data, hm.num_experts, s_ids.data(), route_count);

        // A prompt span whose held routes are the seam's too: all of the layer on the device, into moe_out. Where that fails (or
        // the caller wants the host's result) the layer runs as an untiered one below.
        if (hm.tier_at_seam && in_place != nullptr)
        {
            if (!host_moe_tensor_placed(hm.moe_out)) { *in_place = true; return true; }   // nothing reads it
            seam_get(hm, hm.weights, s_weights.data(), route_count * sizeof(float));
            static thread_local std::vector<std::int32_t> s_cold_ids;
            static thread_local std::vector<float> s_cold_w;
            static thread_local std::vector<std::uint8_t> s_cold_pad;
            int cold_used = 0;
            g_last_error.clear();
            if (!host_moe_split_hot_routes(hm, s_ids.data(), s_weights.data(), s_cold_ids, s_cold_w, s_cold_pad, cold_used, following))
            {
                set_last_error(std::string(kernel_name) + ": "
                    + (g_last_error.empty() ? std::string("routed expert id outside the tiered layer.") : g_last_error));
                return false;
            }
            host_moe_need_note(hm, s_cold_ids.data(), s_cold_pad.data(), cold_used, hm.seq_len);
            const bool done = moe_pinned_window_span(*hm.hot_tier, hm, s_ids.data(), s_weights.data(), s_cold_ids.data(), s_cold_w.data(),
                s_cold_pad.data(), cold_used, following);
            moe_pinned_window_adapt(*hm.hot_tier, s_ids.data(), hm.seq_len, hm.n_used);
            if (done)
            {
                *in_place = true;
                clear_last_error();
                return true;
            }
            static std::atomic<int> s_noted{0};
            if (s_noted.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[host-moe] layer %d (%d rows): %s The layer runs untiered\n", hm.layer, hm.seq_len, g_last_error.c_str());
        }

        // A tier part the graph does not hold (its sum reaches no output the step computes, so the allocator placed none of
        // it): nothing reads it, and its inputs have no memory to write. The layer runs as an untiered one (whose result,
        // equally unread when moe_out is not placed, the seam does not upload: host_moe_upload_segment).
        const bool hot_placed = (hm.tsm_hot != nullptr ? host_moe_tensor_placed(hm.tsm_hot)
            : hm.hot_slot != nullptr && hm.hot_weight != nullptr && host_moe_tensor_placed(hm.hot_slot) && host_moe_tensor_placed(hm.hot_weight))
            && !(hm.hot_tier != nullptr && host_moe_seam_fault(kSeamFaultTierUnplaced));
        if (hm.hot_tier != nullptr && !hm.tier_at_seam && !hot_placed)
        {
            host_moe_seam_count(0);
            // The injected fault leaves the tier part in the graph: it then runs over slot 0 at weight 0, not over whatever its
            // unwritten inputs hold (a random slot is an illegal access on a device).
            for (ggml_tensor* input : { hm.hot_slot, hm.hot_weight })
                if (input != nullptr && host_moe_tensor_placed(input)) ggml_backend_tensor_memset(input, 0, 0, ggml_nbytes(input));
            static std::atomic<int> s_noted{0};
            if (s_noted.fetch_add(1, std::memory_order_relaxed) < 4)
                std::fprintf(stderr, "[host-moe] %s: layer %d (%d rows): the tier part is not in the step's graph (moe_out %s); "
                    "the seam computes the layer untiered\n", kernel_name, hm.layer, hm.seq_len,
                    host_moe_tensor_placed(hm.moe_out) ? "placed" : "not placed");
        }
        if (hm.hot_tier != nullptr && !hm.tier_at_seam && hot_placed)
        {
            // Tiered layer: the accelerator computes the tier's routes from its
            // compact copy (in the next segment, or - tsm_hot - by the grouped
            // kernels the split encodes); only the rest run here.
            // A pinned window's tier: the device computes every route (its window's copies, then the span's stream), and the
            // span's rows and result stay there. The host path below stays for what neither takes.
            const bool pinned = in_place != nullptr && moe_pinned_window_streams(*hm.hot_tier, hm);
            if (!pinned) seam_get(hm, hm.moe_in, s_moe_in.data(), act_count * sizeof(float));
            seam_get(hm, hm.weights, s_weights.data(), route_count * sizeof(float));
            static thread_local std::vector<std::int32_t> s_cold_ids;
            static thread_local std::vector<float> s_cold_w;
            static thread_local std::vector<std::uint8_t> s_cold_pad;
            int cold_used = 0;
            g_last_error.clear();
            const bool split_ok = host_moe_split_hot_routes(hm, s_ids.data(), s_weights.data(), s_cold_ids, s_cold_w, s_cold_pad, cold_used, following);
            if (!split_ok)
            {
                set_last_error(std::string(kernel_name) + ": "
                    + (g_last_error.empty() ? std::string("routed expert id outside the tiered layer.") : g_last_error));
                return false;
            }
            if (after_split != nullptr) after_split(after_split_ctx);
            host_moe_need_note(hm, s_cold_ids.data(), s_cold_pad.data(), cold_used, hm.seq_len);
            if (pinned)
            {
                bool done = !host_moe_tensor_placed(hm.moe_out);
                if (!done && cold_used == 0)
                {
                    host_moe_seam_zero(hm.moe_out, act_count * sizeof(float));
                    done = true;
                }
                else if (!done)
                {
                    done = moe_pinned_window_stream(*hm.hot_tier, hm, s_cold_ids.data(), s_cold_w.data(), s_cold_pad.data(), cold_used, following);
                    if (!done)
                    {
                        static std::atomic<int> s_noted{0};
                        if (s_noted.fetch_add(1, std::memory_order_relaxed) < 8)
                            std::fprintf(stderr, "[host-moe] layer %d (%d rows): %s The host computes the span's other routes\n",
                                hm.layer, hm.seq_len, g_last_error.c_str());
                        seam_get(hm, hm.moe_in, s_moe_in.data(), act_count * sizeof(float));
                    }
                }
                moe_pinned_window_adapt(*hm.hot_tier, s_ids.data(), hm.seq_len, hm.n_used);
                if (done)
                {
                    *in_place = true;
                    clear_last_error();
                    return true;
                }
            }
            if (cold_used == 0)
            {
                std::fill(out.begin(), out.end(), 0.0f);
                return true;
            }
            HostMoeSegment cold = hm;
            cold.n_used = cold_used;
            cold.hot_tier = nullptr;
            // A prompt-width span on a discrete CUDA or Vulkan device (host_moe_tier_takes_prompt kept the tier on it): each cold
            // expert once on the device, through the whole-stack stream or the conveyor (moe_prompt_cold_span).
            const int prompt_from = moe_offload_stream_batch_threshold();
            if (allow_device_stream && prompt_from > 0 && cold.seq_len >= prompt_from
                && moe_prompt_cold_span(cold, s_moe_in.data(), s_cold_ids.data(), s_cold_w.data(), s_cold_pad.data(),
                                        cold_used, out.data()))
            {
                host_read_barrier();
                return true;
            }
            // A prompt-width span's overflow (the routes neither the slots nor the window took) runs on the
            // accelerator, its experts staged by explicit reads: the decode kernel's blocks of 8 rows read every
            // overflow expert again for each block, 3.2-3.7 s a 1024-token span of Strata's records prompt (6,300
            // overflow routes a pass) against ~1.4 s streaming the whole layer.
            const int stream_from = moe_offload_stream_batch_threshold();
            bool wide = allow_device_stream && g_backend_type == BACKEND_TYPE_METAL && stream_from > 0
                && cold.seq_len >= stream_from;
            if (wide)
            {
                // ggml-metal's MUL_MAT_ID map kernel exists for these routes-a-row counts only (kernel_mul_mm_id_map0
                // instantiations, upstream ggml-metal.metal): a row's overflow is padded up to the next one with
                // weight-0 copies of a route it already has. None that large: the host computes them.
                static const int kMetalIdRoutes[] = {1, 2, 4, 5, 6, 8, 9, 10, 16, 22};
                int routes = -1;
                for (int r : kMetalIdRoutes) if (r >= cold_used) { routes = r; break; }
                wide = routes > 0;
                if (wide && routes > cold_used)
                {
                    static thread_local std::vector<std::int32_t> s_wide_ids;
                    static thread_local std::vector<float> s_wide_w;
                    const std::size_t rows = static_cast<std::size_t>(cold.seq_len);
                    s_wide_ids.resize(rows * routes);
                    s_wide_w.assign(rows * routes, 0.0f);
                    for (std::size_t r = 0; r < rows; ++r)
                        for (int k = 0; k < routes; ++k)
                        {
                            const std::size_t from = r * cold_used + (k < cold_used ? k : 0);
                            s_wide_ids[r * routes + k] = s_cold_ids[from];
                            if (k < cold_used) s_wide_w[r * routes + k] = s_cold_w[from];
                        }
                    s_cold_ids.swap(s_wide_ids);
                    s_cold_w.swap(s_wide_w);
                    cold_used = routes;
                    cold.n_used = routes;
                }
            }
            if (!wide && host_moe_decode_experts(cold, s_moe_in.data(), s_cold_ids.data(), s_cold_w.data(), out.data(),
                    s_cold_pad.data()))
                return true;
            // Up to the tier's row limit: the decode kernel in blocks of its own
            // row limit (each row keeps its solo reductions), reading through the
            // host expert cache rather than faulting the mapping.
            if (!wide)
            {
                constexpr int kBlock = 8;
                bool all = cold.seq_len > 1;
                for (int r0 = 0; all && r0 < cold.seq_len; r0 += kBlock)
                {
                    HostMoeSegment block = cold;
                    block.seq_len = std::min(kBlock, cold.seq_len - r0);
                    const std::size_t a = static_cast<std::size_t>(r0) * cold.hidden;
                    const std::size_t w = static_cast<std::size_t>(r0) * cold_used;
                    all = host_moe_decode_experts_rows(block, s_moe_in.data() + a, s_cold_ids.data() + w,
                        s_cold_w.data() + w, out.data() + a, s_cold_pad.data() + w);
                }
                if (all) return true;
            }
            const bool ok = moe_ffn_host_experts(
                s_moe_in.data(), out.data(), cold.seq_len, cold.hidden, cold.n_ff,
                cold.num_experts, cold.n_used, s_cold_ids.data(), s_cold_w.data(),
                cold.gate_data, cold.gate_type, cold.gate_ne0, cold.gate_ne1, cold.gate_bytes,
                cold.up_data,   cold.up_type,   cold.up_ne0,   cold.up_ne1,   cold.up_bytes,
                cold.down_data, cold.down_type, cold.down_ne0, cold.down_ne1, cold.down_bytes,
                cold.gate_bias, cold.up_bias, cold.down_bias,
                cold.activation, cold.oai_alpha, cold.oai_limit, allow_device_stream, nullptr, cold.expert_scales,
                cold.q8_fp4_activations, cold.swiglu_limit);
            if (ok) host_read_barrier();
            return ok;
        }

        seam_get(hm, hm.moe_in, s_moe_in.data(), act_count * sizeof(float));
        seam_get(hm, hm.weights, s_weights.data(), route_count * sizeof(float));
        host_moe_need_note(hm, s_ids.data(), nullptr, hm.n_used, hm.seq_len);
        // The one-projection relu(up)^2 experts' per-route up scales: only the general host evaluation applies them (the
        // decode kernels take activations 0 and 2, so they decline these segments).
        static thread_local std::vector<float> s_up_scales;
        const float* up_scales = nullptr;
        if (hm.up_scales != nullptr)
        {
            if (!host_moe_tensor_placed(hm.up_scales))
            {
                host_moe_seam_count(2);
                set_last_error(std::string(kernel_name) + ": failed to allocate the graph's compute memory (layer "
                    + std::to_string(hm.layer) + "'s host-MoE seam: its up scales have no device memory).");
                return false;
            }
            s_up_scales.resize(route_count);
            seam_get(hm, hm.up_scales, s_up_scales.data(), route_count * sizeof(float));
            up_scales = s_up_scales.data();
        }

        if (staged != nullptr)
        {
            staged->moe_in = s_moe_in.data();
            staged->sel_ids = s_ids.data();
            staged->weights = s_weights.data();
        }

        // A whole host layer's prompt-width span on a discrete device: the layer as a tier with no hot part - every routed
        // expert read once from its file (many preads in flight) and streamed to the device through the prompt conveyor
        // (moe_prompt_cold_routes), its routes on the device's grouped products - rather than the stream path's uploads from
        // the mapping, which faults the experts in a page at a time. DeepSeek V4.1 GSQ-RCO IQ2_XXS on an A40 whose 55 GB
        // cgroup cannot cache the 93 GiB of host experts, 31 whole host layers on ggml_vulkan (ABBA x3): an 8K prompt 220 ->
        // 104 s, a 1,948-token one 59.3 -> 27.4 s, decode within noise, and the paired NLL identical at every position.
        // Declined (a layout the conveyor does not take, packed experts, no staging), the span runs below as before.
        const int whole_from = moe_offload_stream_batch_threshold();
        if (staged == nullptr && allow_device_stream && whole_from > 0 && hm.seq_len >= whole_from && up_scales == nullptr
            && moe_whole_layer_prompt_conveyor(hm)
            && moe_prompt_cold_routes(hm, s_moe_in.data(), s_ids.data(), s_weights.data(), nullptr, hm.n_used, out.data()))
        {
            host_read_barrier();
            return true;
        }

        if (host_moe_decode_experts(hm, s_moe_in.data(), s_ids.data(), s_weights.data(), out.data(), nullptr, up_scales))
            return true;
        if (hm.independent_decode_rows && hm.seq_len > 1)
        {
            if (host_moe_decode_experts_rows(hm, s_moe_in.data(), s_ids.data(), s_weights.data(), out.data(), nullptr, nullptr,
                    up_scales))
                return true;
            // Concurrent decode rows have independent routing and must retain
            // the solo expert dot products. A multi-token prefill kernel can
            // choose different reductions, as well as miss the fast decode team.
            HostMoeSegment row = hm;
            row.seq_len = 1;
            bool all_rows = true;
            for (int i = 0; i < hm.seq_len; ++i)
                if (!host_moe_decode_experts(row, s_moe_in.data() + (size_t)i * hm.hidden,
                    s_ids.data() + (size_t)i * hm.n_used, s_weights.data() + (size_t)i * hm.n_used,
                    out.data() + (size_t)i * hm.hidden, nullptr,
                    up_scales != nullptr ? up_scales + (size_t)i * hm.n_used : nullptr)) { all_rows = false; break; }
            if (all_rows) return true;
        }

        const bool ok = moe_ffn_host_experts(
            s_moe_in.data(), out.data(),
            hm.seq_len, hm.hidden, hm.n_ff,
            hm.num_experts, hm.n_used,
            s_ids.data(), s_weights.data(),
            hm.gate_data, hm.gate_type, hm.gate_ne0, hm.gate_ne1, hm.gate_bytes,
            hm.up_data,   hm.up_type,   hm.up_ne0,   hm.up_ne1,   hm.up_bytes,
            hm.down_data, hm.down_type, hm.down_ne0, hm.down_ne1, hm.down_bytes,
            hm.gate_bias, hm.up_bias, hm.down_bias,
            hm.activation, hm.oai_alpha, hm.oai_limit,
            allow_device_stream, up_scales, hm.expert_scales, hm.q8_fp4_activations, hm.swiglu_limit);
        // A batch that took the device stream publishes its result through
        // finalize_compute_with_download, which on Metal with async compute only
        // QUEUES a blit into `out`. The seam reads `out` as soon as this returns
        // - into the next segment's moe_out - so without this drain it uploaded
        // whatever the previous layer left there: a short prefill passed on the
        // previous layer's expert output outright, a long one raced the blit.
        if (ok)
            host_read_barrier();
        return ok;
    }

#if defined(TSG_GGML_USE_METAL)
    // A prompt-width offloaded layer on Metal whose stacks the prefetch staged whole (stage_prefetch_start_impl):
    // Strata's grouped expert GEMM (tsm::moe_mm_encode) reads the seam's input, ids and weights where the segment left
    // them and writes moe_out in place. The other way round trip four copies of a layer's activations (the input
    // downloaded, uploaded into the streamed graph, its output downloaded, then uploaded as moe_out: ~4 ms a layer at
    // 4096 rows of Flash Next) for the same kernels and arithmetic. Synchronous, as the streamed graph is: the next
    // layer's prefetch reuses the staging buffer once this returns. TS_METAL_MOE_MM_SEAM=0 keeps the round trip.
    std::atomic<long long> g_moe_mm_seam_layers{0};
    bool host_moe_prompt_mm(const HostMoeSegment& hm, ggml_backend_t backend)
    {
        const char* e = std::getenv("TS_METAL_MOE_MM_SEAM");
        if ((e && e[0] == '0') || g_backend_type != BACKEND_TYPE_METAL || backend == nullptr) return false;
        const int stream_from = moe_offload_stream_batch_threshold();
        if (stream_from <= 0 || hm.seq_len < stream_from) return false;
        if (hm.hot_tier != nullptr || hm.verify_gpu != nullptr || hm.tp_reduced != 0 || hm.activation != 0
            || hm.up_data == nullptr || hm.gate_bias != nullptr || hm.up_bias != nullptr
            || hm.down_bias != nullptr || hm.has_expert_scales())
            return false;
        const std::int64_t T = hm.seq_len, acts = static_cast<std::int64_t>(hm.hidden) * T;
        const std::int64_t routes = static_cast<std::int64_t>(hm.n_used) * T;
        auto flat = [](const ggml_tensor* t, ggml_type type, std::int64_t n) {
            return t != nullptr && t->type == type && ggml_is_contiguous(t) && ggml_nelements(t) == n;
        };
        if (!flat(hm.moe_in, GGML_TYPE_F32, acts) || !flat(hm.moe_out, GGML_TYPE_F32, acts)
            || !flat(hm.sel_ids, GGML_TYPE_I32, routes) || !flat(hm.weights, GGML_TYPE_F32, routes))
            return false;
        if (hm.gate_ne0 != hm.hidden || hm.gate_ne1 != hm.n_ff || hm.up_ne0 != hm.hidden || hm.up_ne1 != hm.n_ff
            || hm.down_ne0 != hm.n_ff || hm.down_ne1 != hm.hidden)
            return false;
        if (!tsm::moe_mm_supported(backend, hm.gate_type, hm.up_type, hm.down_type, hm.hidden, hm.n_ff, hm.num_experts,
                                   hm.n_used))
            return false;
        ggml_backend_buffer_t buf = nullptr;
        std::size_t off[3] = {}, bytes[3] = {};
        if (!stage_prefetch_take_impl(hm.gate_data, hm.up_data, hm.down_data, buf, off, bytes)) return false;
        ggml_init_params ip{};
        ip.mem_size = 4 * ggml_tensor_overhead();
        ip.no_alloc = true;
        ggml_context* ctx = ggml_init(ip);
        if (ctx == nullptr) return false;
        ggml_tensor* g = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(hm.gate_type), hm.gate_ne0, hm.gate_ne1, hm.num_experts);
        ggml_tensor* u = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(hm.up_type), hm.up_ne0, hm.up_ne1, hm.num_experts);
        ggml_tensor* d = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(hm.down_type), hm.down_ne0, hm.down_ne1, hm.num_experts);
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(buf));
        bool ok = ggml_nbytes(g) == bytes[0] && ggml_nbytes(u) == bytes[1] && ggml_nbytes(d) == bytes[2]
            && ggml_backend_tensor_alloc(buf, g, base + off[0]) == GGML_STATUS_SUCCESS
            && ggml_backend_tensor_alloc(buf, u, base + off[1]) == GGML_STATUS_SUCCESS
            && ggml_backend_tensor_alloc(buf, d, base + off[2]) == GGML_STATUS_SUCCESS;
        if (ok)
            ok = tsm::moe_mm_encode(backend, hm.moe_in, hm.sel_ids, hm.weights, g, u, d, hm.moe_out,
                                    hm.seq_len, hm.hidden, hm.n_ff, hm.num_experts, hm.n_used, true, hm.swiglu_limit);
        ggml_free(ctx);
        if (!ok)
        {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true))
                std::fprintf(stderr, "[tsm] prompt experts at the seam fall back to the streamed graph: %s\n",
                    g_last_error.c_str());
            return false;
        }
        // The routing statistics the host path keeps (the expert tiers' adaptation reads them).
        static thread_local std::vector<std::int32_t> s_ids;
        s_ids.resize(static_cast<std::size_t>(routes));
        ggml_backend_tensor_get(hm.sel_ids, s_ids.data(), 0, s_ids.size() * sizeof(std::int32_t));
        moe_routing_count(hm.gate_data, hm.num_experts, s_ids.data(), s_ids.size());
        g_moe_mm_seam_layers.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
#endif

    // TS_HOST_MOE_OVERLAP=0 runs a tiered seam's accelerator half after the host's
    // (the A/B for the overlap in host_moe_execute_segments).
    bool host_moe_overlap_enabled()
    {
        static const bool s_on = [] {
            const char* e = std::getenv("TS_HOST_MOE_OVERLAP");
            return e == nullptr || e[0] != '0';
        }();
        return s_on;
    }

    namespace
    {
        std::atomic<long long> g_seam_guard_counts[4];
        std::atomic<int> g_seam_faults[kSeamFaultKinds];
    }

    void host_moe_seam_count(int which)
    {
        if (which >= 0 && which < 4) g_seam_guard_counts[which].fetch_add(1, std::memory_order_relaxed);
    }

    bool host_moe_seam_fault(int kind)
    {
        if (kind <= 0 || kind >= kSeamFaultKinds) return false;
        std::atomic<int>& left = g_seam_faults[kind];
        int n = left.load(std::memory_order_relaxed);
        while (n > 0)
            if (left.compare_exchange_weak(n, n - 1, std::memory_order_relaxed)) return true;
        return false;
    }

    bool host_moe_tensor_placed(const ggml_tensor* t)
    {
        if (t == nullptr) return false;
        const ggml_tensor* base = t->view_src != nullptr ? t->view_src : t;
        return base->buffer != nullptr && t->data != nullptr;
    }

    void host_moe_upload_segment(const HostMoeSegment& hm, const float* data)
    {
        // A segment whose result no output of the step reads has no placed moe_out (see host_moe_compute_segment).
        if (!host_moe_tensor_placed(hm.moe_out)) return;
        const std::size_t act_count = static_cast<std::size_t>(hm.hidden) * static_cast<std::size_t>(hm.seq_len);
        host_moe_seam_set(hm.moe_out, data, act_count * sizeof(float));
    }

    void host_moe_zero_segment(const HostMoeSegment& hm)
    {
        if (!host_moe_tensor_placed(hm.moe_out)) return;   // nothing reads it (host_moe_upload_segment)
        static thread_local std::vector<float> s_zeros;
        const std::size_t act_count = static_cast<std::size_t>(hm.hidden) * static_cast<std::size_t>(hm.seq_len);
        if (s_zeros.size() < act_count)
            s_zeros.assign(act_count, 0.0f);
        ggml_backend_tensor_set(hm.moe_out, s_zeros.data(), 0, act_count * sizeof(float));
    }

#if defined(TSG_GGML_USE_METAL)
    // A seamed pass whose seams all compute their held routes with the grouped kernels (tsm_hot), as a decode step or
    // verify window on Metal does: the seams hand over on a shared event instead of a submit and a wait each (see
    // tsm::seams_*). The segments are enqueued two ahead of the seam the host is at, so encoding them overlaps the
    // accelerator; each host turn runs the same split and host experts as host_moe_compute_segment.
    bool host_moe_seams_eligible(const std::vector<HostMoeSegment>& segments, const std::vector<int>& seg_end,
                                 ggml_backend_t backend, bool debug)
    {
        if (debug || segments.empty() || seg_end.size() != segments.size() + 1 || !tsm::seams_enabled(backend))
            return false;
        for (const HostMoeSegment& hm : segments)
            if (hm.tsm_hot == nullptr || hm.hot_tier == nullptr || hm.io_wait || hm.verify_gpu != nullptr
                || !tsm::seams_host_visible(hm.sel_ids) || !tsm::seams_host_visible(hm.moe_in)
                || !tsm::seams_host_visible(hm.weights) || !tsm::seams_host_visible(hm.moe_out))
                return false;
        return true;
    }

    bool host_moe_execute_seams(ggml_cgraph* graph, const std::vector<HostMoeSegment>& segments,
                                const std::vector<int>& seg_end, const char* kernel_name, ggml_backend_t backend,
                                double* acc_gpu, double* acc_host, double* acc_up, const NodeOffload* offload)
    {
        using clock = std::chrono::steady_clock;
        auto ms_since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
        const bool timing = acc_gpu != nullptr;
        const int n_seams = static_cast<int>(segments.size());
        // Whatever an earlier op left pending drains now: nothing may wait on the queue while the pass holds it.
        host_read_barrier();
        if (!tsm::seams_begin(backend, n_seams))
            return false;
        // One command buffer per segment (TS_METAL_SEAM_N_CB, default 0 extra): the segments are enqueued two ahead,
        // so a second encoding thread hides nothing here, and ggml-metal's split of each ~120-node segment at node 64
        // fell between a GDN layer's delta net and its state write-back - ggml-metal's GDN cache fusion, which writes
        // the state straight into the cache, cannot cross a command buffer. One-row passes -1.9 ms on Flash Next
        // (M5 Pro); verify widths keep every row's state, which that fusion does not cover, so they are unchanged.
        static const int seam_n_cb = [] {
            const char* e = std::getenv("TS_METAL_SEAM_N_CB");
            return e != nullptr && e[0] != '\0' ? std::atoi(e) : 0;
        }();
        struct CommandBuffers
        {
            ggml_backend_t b;
            ~CommandBuffers() { metal_set_extra_command_buffers(b, 1); }   // the backend's own setting
        } restore_command_buffers{backend};
        metal_set_extra_command_buffers(backend, seam_n_cb);
        int enqueued = 0;   // chunks enqueued: chunk c = [seg_end[c-1], seg_end[c]), followed by seam c when c < n_seams
        auto enqueue_next = [&]() -> bool {
            const int c = enqueued;
            const int b = c == 0 ? 0 : seg_end[c - 1], e = seg_end[c];
            if (e > b)
            {
                // A queued offload's nodes (TensorSharp's Metal kernels) go on the same queue between the chunk's stretches,
                // without a wait: nothing may wait on the queue while the pass holds it.
                ggml_cgraph view = ggml_graph_view(graph, b, e);
                if ((offload != nullptr ? graph_compute_offload(backend, &view, kernel_name, *offload)
                                        : ggml_backend_graph_compute_async(backend, &view)) != GGML_STATUS_SUCCESS)
                {
                    set_last_error(std::string(kernel_name) + ": host-MoE segment execution failed.");
                    return false;
                }
            }
            if (c < n_seams)
            {
                const HostMoeSegment& hm = segments[c];
                if (!tsm::seams_enqueue(c, *hm.hot_tier, hm.moe_in, hm.sel_ids, hm.weights, hm.tsm_hot, hm.hidden,
                                        hm.n_ff, hm.seq_len, hm.n_used, hm.swiglu_limit))
                    return false;
            }
            ++enqueued;
            return true;
        };
        static thread_local std::vector<float> s_out;
        bool ok = true;
        for (int i = 0; i < 2 && ok && enqueued <= n_seams; ++i) ok = enqueue_next();
        for (int k = 0; ok && k < n_seams; ++k)
        {
            const auto t_wait = timing ? clock::now() : clock::time_point{};
            ok = tsm::seams_wait(k);
            if (timing) *acc_gpu += ms_since(t_wait);
            if (!ok) break;
            const HostMoeSegment& hm = segments[k];
            const auto t_host = timing ? clock::now() : clock::time_point{};
            // The split writes the plan and releases the kernels (seams_active); the host's routes follow on the CPU
            // (no device stream: the queue is held by this pass's waits).
            ok = host_moe_compute_segment(hm, s_out, kernel_name, nullptr, false, nullptr, nullptr, nullptr,
                k + 1 < n_seams ? &segments[k + 1] : nullptr);
            if (timing) *acc_host += ms_since(t_host);
            if (!ok) break;
            // (The split asked for the next tier's predicted misses too - Strata's read-ahead: they are read behind this
            // layer's while the accelerator runs its tier routes, so the next seam finds them in place.)
            const auto t_up = timing ? clock::now() : clock::time_point{};
            host_moe_upload_segment(hm, s_out.data());
            tsm::seams_release_out();
            if (timing) *acc_up += ms_since(t_up);
            if (enqueued <= n_seams) ok = enqueue_next();
        }
        while (ok && enqueued <= n_seams) ok = enqueue_next();
        tsm::seams_end(!ok);
        const auto t_sync = timing ? clock::now() : clock::time_point{};
        sync_backend(backend);
        // The offload's last kernel may still run behind ggml's own work.
        if (offload != nullptr && offload->finish != nullptr && !offload->finish(offload->ctx) && ok)
        {
            set_last_error(std::string(kernel_name) + ": a node the host-MoE seams offloaded failed on the device.");
            ok = false;
        }
        if (timing) *acc_gpu += ms_since(t_sync);
        return ok && !g_backend_compute_failed.load(std::memory_order_acquire);
    }
#endif

    bool host_moe_execute_segments(
        ggml_cgraph* graph,
        const std::vector<HostMoeSegment>& segments,
        const std::vector<int>& seg_end,
        const char* kernel_name,
        ggml_backend_t backend,
        const NodeOffload* offload,
        const std::vector<HostMoeLateInput>* late)
    {
        if (backend == nullptr)
            backend = g_backend;
        if (graph == nullptr || seg_end.empty())
        {
            set_last_error(std::string(kernel_name) + ": empty host-MoE segment plan.");
            return false;
        }

        // One result buffer reused across layers and tokens; the seam helper
        // owns the input staging. Shapes are fixed for a given model, so after
        // the first token neither reallocates.
        static thread_local std::vector<float> s_moe_out;

        // TS_HOST_MOE_DEBUG=1: print the segment plan and each seam's activation
        // norms. An all-zero moe_in means the cut fired before the layer actually
        // produced it — the failure mode this seam is easiest to get wrong in.
        static const bool s_debug = []() {
            const char* e = std::getenv("TS_HOST_MOE_DEBUG");
            return e != nullptr && e[0] == '1';
        }();
        static int s_debug_calls = 0;
        const bool debug_this_call = s_debug && s_debug_calls < 3;
        if (debug_this_call)
        {
            ++s_debug_calls;
            std::fprintf(stderr, "[HOSTMOE-DBG] %s: %d nodes, %d segments, cuts=",
                kernel_name, ggml_graph_n_nodes(graph), (int) segments.size());
            for (int c : seg_end) std::fprintf(stderr, "%d ", c);
            std::fprintf(stderr, "\n");
        }

        // TS_HOST_MOE_TIMING=3: where a segmented pass goes - accelerator slices
        // (each one a submit and a wait), the host experts, and the transfers
        // between them - summed over 32 passes of the same width.
        static const bool s_pass_timing = []() {
            const char* e = std::getenv("TS_HOST_MOE_TIMING");
            return e != nullptr && e[0] == '3';
        }();
        using pass_clock = std::chrono::steady_clock;
        // One accumulator per width class (decode, verify-sized, prefill-sized):
        // a speculative session alternates widths every step.
        struct PassAcc { double gpu = 0, host = 0, up = 0, total = 0; int passes = 0, seq = -1; long long c0[9] = {}; };
        // One accumulator per decode/verify width (1-8; a speculative session's windows change width nearly every
        // step, so a shared one never reached its print) and one for prompt widths.
        static thread_local PassAcc s_acc[10];
        const int pass_seq = segments.empty() ? 0 : segments[0].seq_len;
        PassAcc& acc = s_acc[pass_seq <= 1 ? 1 : pass_seq <= 8 ? pass_seq : 9];
        double& s_acc_gpu = acc.gpu; double& s_acc_host = acc.host; double& s_acc_up = acc.up;
        double& s_acc_total = acc.total; int& s_acc_passes = acc.passes; int& s_acc_seq = acc.seq;
        const auto t_pass = s_pass_timing ? pass_clock::now() : pass_clock::time_point{};
        // The route counters as the report's first pass starts (taken after it, a prompt pass - reported alone - read 0).
        if (s_pass_timing && (s_acc_passes == 0 || pass_seq != s_acc_seq)) TSGgml_MoeOffloadCounters(acc.c0, 9);
        auto ms_since = [](pass_clock::time_point t) {
            return std::chrono::duration<double, std::milli>(pass_clock::now() - t).count();
        };
        // TS_GGML_NODE_PROFILE: a prompt-width pass reports its wall time and the TS device operations between its
        // segments (the segments themselves go to the node profile), so a prompt chunk's time is attributed.
        static thread_local double s_prof_device_op_ms = 0;
        static thread_local int s_prof_device_ops = 0;
        static thread_local std::map<std::string, std::pair<double, int>> s_prof_device_by_name;
        struct ProfPassReport
        {
            bool on; int seq; pass_clock::time_point t0;
            NodeProfileTotals nodes0 = on ? node_profile_totals() : NodeProfileTotals{};
            ~ProfPassReport()
            {
                if (!on) return;
                std::fprintf(stderr, "[node-profile] host-MoE pass T=%d: %.1f ms wall, TS device ops %.1f ms over %d\n", seq,
                             std::chrono::duration<double, std::milli>(pass_clock::now() - t0).count(),
                             s_prof_device_op_ms, s_prof_device_ops);
                for (const auto& kv : s_prof_device_by_name)
                    std::fprintf(stderr, "    %-12s %8.1f ms over %d\n", kv.first.c_str(), kv.second.first, kv.second.second);
                node_profile_print_since(nodes0, "this pass's segments", 40);
                s_prof_device_op_ms = 0;
                s_prof_device_ops = 0;
                s_prof_device_by_name.clear();
            }
        } prof_report{graph_node_profile_enabled() && pass_seq >= 64, pass_seq, pass_clock::now()};

        // Prompt-sized passes: stage the next offloaded layer's experts while the accelerator runs (see
        // moe_stage_prefetch_start); every staging thread is joined before this returns.
        struct PrefetchJoin { ~PrefetchJoin() { moe_stage_prefetch_retire(); } } prefetch_join;
        const int stream_threshold = moe_offload_stream_batch_threshold();
        // The next host-expert segment at or after i (device operations have no experts to stage).
        auto next_host = [&](std::size_t i) {
            while (i < segments.size() && segments[i].device_op) ++i;
            return i;
        };
        auto prefetchable = [&](std::size_t i) {
            return i < segments.size() && !segments[i].io_wait && stream_threshold > 0
                && segments[i].seq_len >= stream_threshold && segments[i].verify_gpu == nullptr
                && segments[i].hot_tier == nullptr    // a tiered layer splits: it stages nothing
                && segments[i].prompt_tier == nullptr;   // nor does one the conveyor computes (it reads its cold experts)
        };
        const bool prefetch = moe_stage_prefetch_enabled() && !debug_this_call;
        // Host segment `i` where its tier's spans stream from page-locked places (which may spill to the file).
        auto spills_ahead = [&](std::size_t i) -> const HostMoeSegment* {
            return !debug_this_call && i < segments.size() && !segments[i].io_wait && segments[i].verify_gpu == nullptr
                && segments[i].hot_tier != nullptr && segments[i].hot_tier->places != nullptr ? &segments[i] : nullptr;
        };
        // The next host segment's experts read ahead: a streamed layer staged whole, a conveyed span's likely cold experts, a
        // pinned window's likely file experts.
        auto stage_next = [&](std::size_t i) {
            if (i >= segments.size()) return;
            if (prefetch && prefetchable(i)) moe_stage_prefetch_start(segments[i]);
            else if (prefetch && segments[i].prompt_tier != nullptr && !segments[i].io_wait) moe_prompt_conveyor_prefetch(segments[i], backend);
            else if (spills_ahead(i) != nullptr) moe_pinned_window_span_ahead(*segments[i].hot_tier, segments[i].seq_len, segments[i].n_used);
        };
#if defined(TSG_GGML_USE_METAL)
        // A prompt pass may run its experts on the tensor-API GEMM: its scratch goes with the pass, and the conveyor's staging
        // with it, once the reads and the kernels that use it have ended - on an early return too.
        struct PromptExpertScope
        {
            bool on;
            ~PromptExpertScope()
            {
                if (!on) return;
                moe_prompt_conveyor_release();
                tsm::moe_mm_release();
            }
        } prompt_expert_scope{ pass_seq > 8 };
#endif
        stage_next(next_host(0));

        // ggml_cuda and discrete ggml_vulkan: the seams' transfers queued through pinned memory (HostMoeSeamIo), installed for this thread's
        // split and upload while the pass runs. The pass ends on a synchronize (an early return too), so no copy it queued
        // outlives it or the arena's hold.
        HostMoeSeamIo seam_io;
        std::unique_lock<std::mutex> seam_io_hold;
        const bool queued_io = !debug_this_call && !graph_node_profile_enabled()
            && seam_io_begin(seam_io, seam_io_hold, segments, backend);
        struct SeamIoScope
        {
            HostMoeSeamIo* prev; bool on; ggml_backend_t backend;
            ~SeamIoScope() { if (!on) return; t_seam_io = prev; sync_backend(backend); }
        } seam_io_scope{t_seam_io, queued_io, backend};
        if (queued_io)
        {
            t_seam_io = &seam_io;
            g_seam_io_passes.fetch_add(1, std::memory_order_relaxed);
        }

        // An accelerator slice [a, b) of the graph. `wait`: the host reads what it wrote next, so it is complete on return,
        // a queued offload's own work included; otherwise it is submitted without a wait where the backend allows. Under
        // TS_GGML_NODE_PROFILE it runs profiled (synchronously). With `offload` the nodes the backend cannot run go the
        // offload's way and the stretches between them run as ggml views (graph_compute_offload, which profiles them too).
        std::size_t late_at = 0;
        const std::size_t late_count = late != nullptr ? late->size() : 0;
        std::function<bool(int, int, bool)> run_slice = [&](int a, int b, bool wait) -> bool {
            // Inputs still being read land before the first node that reads them, the nodes before it submitted already.
            while (late_at < late_count && (*late)[late_at].node < b)
            {
                const HostMoeLateInput& input = (*late)[late_at];
                ++late_at;   // the slice in front of it holds no late input
                if (input.node > a)
                {
                    if (!run_slice(a, input.node, /*wait*/ false)) return false;
                    a = input.node;
                }
                if (!input.land()) return false;
            }
            ggml_cgraph view = ggml_graph_view(graph, a, b);
            ggml_status status;
            if (offload != nullptr)
            {
                status = graph_compute_offload(backend, &view, kernel_name, *offload);
                if (status == GGML_STATUS_SUCCESS && wait)
                {
                    sync_backend(backend);
                    if (offload->finish != nullptr && !offload->finish(offload->ctx))
                    {
                        set_last_error(std::string(kernel_name) + ": a node the host-MoE segment offloaded failed on the device.");
                        return false;
                    }
                }
                if (status != GGML_STATUS_SUCCESS)
                {
                    // The offloaded node's own error (graph ops: ...) says more than a generic one: keep it.
                    set_last_error(std::string(kernel_name) + ": host-MoE segment execution failed"
                                   + (g_last_error.empty() ? std::string(".") : ": " + g_last_error));
                    return false;
                }
                return true;
            }
            if (graph_node_profile_enabled())
                status = graph_compute_profiled(backend, &view, kernel_name);
            else
                status = wait ? tsg::compute_graph(backend, &view) : ggml_backend_graph_compute_async(backend, &view);
            if (status != GGML_STATUS_SUCCESS)
            {
                set_last_error(std::string(kernel_name) + ": host-MoE segment execution failed.");
                return false;
            }
            return true;
        };

        int begin = 0;
#if defined(TSG_GGML_USE_METAL)
        // The event seams submit their slices ahead without a wait: a graph with nodes ggml-metal cannot run (TensorSharp's
        // own graph ops) takes them only through a queued offload, and not under the node profile, which waits per node.
        const bool seamed = (offload == nullptr || (offload->queued && !graph_node_profile_enabled()))
            && host_moe_seams_eligible(segments, seg_end, backend, debug_this_call);
        if (seamed)
        {
            if (!host_moe_execute_seams(graph, segments, seg_end, kernel_name, backend,
                    s_pass_timing ? &s_acc_gpu : nullptr, s_pass_timing ? &s_acc_host : nullptr,
                    s_pass_timing ? &s_acc_up : nullptr, offload))
                return false;
        }
#else
        const bool seamed = false;
#endif
        for (std::size_t seg = seamed ? seg_end.size() : 0; seg < seg_end.size(); ++seg)
        {
            const int end = seg_end[seg];
            // An overlap cut (HostMoeSegment::io_wait) with no background reads in
            // flight is not a cut at all: run on to the next one in the same submit.
            if (seg < segments.size() && segments[seg].io_wait && !host_expert_io_async_pending())
                continue;
            if (seg < segments.size() && segments[seg].device_op)
            {
                // Submitted without a wait: the operation is queued behind the segment (the queue and the buffers'
                // hazard tracking order it) and the next segment behind it. Under TS_GGML_NODE_PROFILE the segment
                // runs profiled (synchronously) and the operation is timed on its own, so a prompt chunk's ops and
                // the TS kernels between them are attributed instead of hidden in one asynchronous span.
                const bool prof = graph_node_profile_enabled();
                if (end > begin && !run_slice(begin, end, /*wait*/ false))
                    return false;
                begin = end;
                const auto t_op = pass_clock::now();
                if (!segments[seg].device_op(backend))
                {
                    sync_backend(backend);
                    return false;
                }
                if (prof)
                {
                    // The operation's own command buffers, which ggml's synchronize does not wait for: their GPU time
                    // goes to the operation, not to the next segment's first node.
                    sync_backend(backend);
#if defined(TSG_GGML_USE_METAL)
                    tsm::wait_last();
#endif
                    const double op_ms = ms_since(t_op);
                    s_prof_device_op_ms += op_ms;
                    ++s_prof_device_ops;
                    auto& by = s_prof_device_by_name[segments[seg].device_name ? segments[seg].device_name : "device op"];
                    by.first += op_ms;
                    ++by.second;
                }
                continue;
            }
            // Queued I/O: the seam's inputs read behind its segment, one synchronize for both.
            const bool read_behind = queued_io && seg < segments.size() && !segments[seg].io_wait;
            if (end > begin || read_behind)
            {
                const auto t_gpu = s_pass_timing ? pass_clock::now() : pass_clock::time_point{};
                if (end > begin && !run_slice(begin, end, /*wait*/ !read_behind))
                    return false;
                if (read_behind)
                {
                    host_moe_seam_io_read(seam_io, segments[seg]);
                    sync_backend(backend);
                    if (offload != nullptr && offload->finish != nullptr && !offload->finish(offload->ctx))
                    {
                        set_last_error(std::string(kernel_name) + ": a node the host-MoE segment offloaded failed on the device.");
                        return false;
                    }
                }
                if (s_pass_timing) s_acc_gpu += ms_since(t_gpu);
            }
            begin = end;

            if (seg >= segments.size())
                continue;

            // ggml_backend_graph_compute above already synchronized, so the
            // helper's reads see this segment's results.
            const HostMoeSegment& hm = segments[seg];
            if (hm.io_wait)
            {
                // The accelerator has computed the routes its slots held; the misses
                // read meanwhile must be whole before the next segment reads them.
                const auto t_wait = s_pass_timing ? pass_clock::now() : pass_clock::time_point{};
                host_expert_io_wait_async();
                if (s_pass_timing) s_acc_host += ms_since(t_wait);
                continue;
            }

            // Prefill-sized batch: evaluate the layer on the accelerator with
            // its experts streamed in, reading and writing the whole-model
            // graph's own tensors. Nothing to download, nothing to upload.
            // (The verify chain wants the host result to compare against, so it
            // keeps the staged path.)
            HostMoeStagedInputs staged;
            // A tiered seam launches the accelerator's half of the layer (every node of
            // the next segment up to hot_out: the tier's routes, and whatever else the
            // graph placed before them, none of which reads moe_out) as soon as the
            // seam has uploaded its slot ids, then computes the cold routes on the host
            // while that runs - Strata's split, where neither side waits for the other.
            // Same nodes, same order, same stream: the results are bit-identical.
            struct HotLaunch { ggml_backend_t backend; ggml_cgraph* graph; int begin, end; bool launched; const NodeOffload* offload; };
            HotLaunch hot{backend, graph, end, -1, false, offload};
            if (hm.hot_out != nullptr && host_moe_overlap_enabled() && hm.verify_gpu == nullptr && !debug_this_call)
            {
                const int next_end = seg + 1 < seg_end.size() ? seg_end[seg + 1] : ggml_graph_n_nodes(graph);
                for (int i = end; i < next_end; ++i)
                    if (ggml_graph_node(graph, i) == hm.hot_out) { hot.end = i + 1; break; }
                // (A part that reads an input still being read runs with its slice, which lands it.)
                if (late_at < late_count && (*late)[late_at].node < hot.end) hot.end = -1;
                // Queued I/O (ggml_vulkan, whose offload runs a stretch and waits): a tier part none of whose nodes the
                // offload takes is submitted without a wait behind the plan's copies, and runs beside the host's routes.
                if (queued_io && hot.offload != nullptr && !hot.offload->queued && hot.end > hot.begin)
                {
                    bool offloaded = false;
                    for (int i = hot.begin; i < hot.end && !offloaded; ++i)
                        offloaded = hot.offload->wants(ggml_graph_node(graph, i), hot.offload->ctx);
                    if (!offloaded) hot.offload = nullptr;
                }
            }
            auto launch_hot = [](void* p) {
                auto* h = static_cast<HotLaunch*>(p);
                ggml_cgraph view = ggml_graph_view(h->graph, h->begin, h->end);
                // With an offload its nodes go its way (queued on ggml_metal: still no wait; the slice that follows waits).
                h->launched = (h->offload != nullptr ? graph_compute_offload(h->backend, &view, "host-MoE hot launch", *h->offload)
                                                     : ggml_backend_graph_compute_async(h->backend, &view)) == GGML_STATUS_SUCCESS;
            };
            const auto t_host = s_pass_timing ? pass_clock::now() : pass_clock::time_point{};
#if defined(TSG_GGML_USE_METAL)
            // A tiered prompt span the conveyor takes: every route computed on the accelerator into moe_out, nothing to
            // upload. Declined (its plan or staging failed), the layer runs as an untiered one below.
            const std::size_t after = next_host(seg + 1);
            const HostMoeSegment* following = prefetch && after < segments.size() && !segments[after].io_wait ? &segments[after] : nullptr;
            if (!debug_this_call && hm.prompt_tier != nullptr && host_moe_prompt_conveyor(hm, following, backend))
            {
                if (s_pass_timing) s_acc_host += ms_since(t_host);
                stage_next(next_host(seg + 1));
                continue;
            }
            if (!debug_this_call && hot.end <= hot.begin && host_moe_prompt_mm(hm, backend))
            {
                if (s_pass_timing) s_acc_host += ms_since(t_host);
                stage_next(next_host(seg + 1));
                continue;
            }
#endif
            bool in_place = false;
            if (!host_moe_compute_segment(hm, s_moe_out, kernel_name,
                                          debug_this_call ? &staged : nullptr, true,
                                          hot.end > hot.begin ? +launch_hot : nullptr, &hot,
                                          debug_this_call || hm.verify_gpu != nullptr ? nullptr : &in_place,
                                          spills_ahead(next_host(seg + 1))))
            {
                if (hot.launched) sync_backend(backend);
                return false;
            }
            if (s_pass_timing) s_acc_host += ms_since(t_host);
            if (hot.launched) begin = hot.end;   // the next slice starts after what already ran
            // This layer's experts are computed: stage the next one's while the accelerator runs on.
            stage_next(next_host(seg + 1));
            if (hm.pred_next != nullptr && hm.hot_tier != nullptr && !debug_this_call)
                if (const std::size_t next = next_host(seg + 1); next < segments.size() && segments[next].hot_tier != nullptr
                    && host_moe_tensor_placed(hm.pred_next))
                {
                    static thread_local std::vector<float> s_pred;
                    s_pred.resize(static_cast<std::size_t>(hm.num_experts) * hm.seq_len);
                    seam_get(hm, hm.pred_next, s_pred.data(), s_pred.size() * sizeof(float));
                    MoeHotTier& ahead = *segments[next].hot_tier;
                    if (ahead.places != nullptr) moe_pinned_window_prefetch(ahead, s_pred.data(), hm.seq_len);
                    else moe_hot_tier_prefetch(ahead, s_pred.data(), hm.seq_len);
                }
            // The seam's exchanged experts go to the host behind the next layer's predicted ones.
            if (hm.hot_tier != nullptr && hm.hot_tier->places != nullptr) moe_pinned_window_trade(*hm.hot_tier);
            if (in_place) continue;   // moe_out written on the device

            const std::size_t act_count = static_cast<std::size_t>(hm.hidden) * static_cast<std::size_t>(hm.seq_len);
            const std::size_t route_count = static_cast<std::size_t>(hm.n_used) * static_cast<std::size_t>(hm.seq_len);

            if (hm.verify_gpu != nullptr && host_moe_tensor_placed(hm.verify_gpu))
            {
                static thread_local std::vector<float> s_ref;
                s_ref.resize(act_count);
                ggml_backend_tensor_get(hm.verify_gpu, s_ref.data(), 0, act_count * sizeof(float));
                double num = 0.0, den = 0.0, maxabs = 0.0;
                for (std::size_t i = 0; i < act_count; ++i)
                {
                    const double dlt = (double) s_moe_out[i] - (double) s_ref[i];
                    num += dlt * dlt;
                    den += (double) s_ref[i] * (double) s_ref[i];
                    const double ad = dlt < 0 ? -dlt : dlt;
                    if (ad > maxabs) maxabs = ad;
                }
                static int s_vcalls = 0;
                if (s_vcalls < 24)
                {
                    ++s_vcalls;
                    std::fprintf(stderr,
                        "[HOSTMOE-VERIFY] %s layer=%d relL2=%.5f maxAbsDiff=%.6f host[0..2]=%.5f,%.5f,%.5f gpu[0..2]=%.5f,%.5f,%.5f\n",
                        kernel_name, hm.layer, den > 0 ? std::sqrt(num / den) : 0.0, maxabs,
                        s_moe_out[0], s_moe_out[1], s_moe_out[2],
                        s_ref[0], s_ref[1], s_ref[2]);
                    std::fflush(stderr);
                }
            }

            const auto t_up = s_pass_timing ? pass_clock::now() : pass_clock::time_point{};
            host_moe_upload_segment(hm, s_moe_out.data());
            if (s_pass_timing) s_acc_up += ms_since(t_up);

            if (debug_this_call)
            {
                double nin = 0.0, nout = 0.0;
                for (std::size_t i = 0; i < act_count; ++i)
                {
                    nin += (double) staged.moe_in[i] * staged.moe_in[i];
                    nout += (double) s_moe_out[i] * s_moe_out[i];
                }
                std::fprintf(stderr,
                    "[HOSTMOE-DBG]   seg=%d layer=%d seq=%d |in|=%.4f |out|=%.4f ids[0..3]=%d,%d,%d,%d w[0..1]=%.4f,%.4f\n",
                    (int) seg, hm.layer, hm.seq_len, std::sqrt(nin), std::sqrt(nout),
                    staged.sel_ids[0], route_count > 1 ? staged.sel_ids[1] : -1,
                    route_count > 2 ? staged.sel_ids[2] : -1, route_count > 3 ? staged.sel_ids[3] : -1,
                    staged.weights[0], route_count > 1 ? staged.weights[1] : 0.0f);
                std::fflush(stderr);
            }
        }
        // A prompt pass whose cold routes went to the device: its staging goes with the pass (the next step's graphs, a new
        // request's slot, may need the memory; the next prompt pass allocates it again).
        moe_prompt_cold_release_device();
        if (s_pass_timing)
        {
            const int seq = segments.empty() ? 0 : segments[0].seq_len;
            if (seq != s_acc_seq && s_acc_passes > 0)
            {
                s_acc_gpu = s_acc_host = s_acc_up = s_acc_total = 0;
                s_acc_passes = 0;
            }
            s_acc_seq = seq;
            s_acc_total += ms_since(t_pass);
            // Decode/verify widths report over 32 passes; a prompt pass (one a chunk, rare) reports on its own.
            const int report_every = seq > 8 ? 1 : 32;
            if (++s_acc_passes == report_every)
            {
                // Tier routes over the passes (the seams' expert counters): held, read into a window slot first, and
                // left to the host; the bytes the reads took.
                long long c1[9] = {};
                TSGgml_MoeOffloadCounters(c1, 9);
                const double n = report_every;
                std::fprintf(stderr,
                    "[HOSTMOE-PASS] %s seq=%d segments=%zu per pass: total %.2f ms = accelerator %.2f + host experts %.2f "
                    "(incl. input download) + upload %.2f + other %.2f | routes held %.1f, window reads %.2f (%.2f MB), "
                    "host %.2f%s\n",
                    kernel_name, seq, segments.size(), s_acc_total / n, s_acc_gpu / n, s_acc_host / n, s_acc_up / n,
                    (s_acc_total - s_acc_gpu - s_acc_host - s_acc_up) / n,
                    (c1[0] - acc.c0[0]) / n, (c1[1] - acc.c0[1]) / n, (c1[8] - acc.c0[8]) / n / 1048576.0,
                    (c1[7] - acc.c0[7]) / n, seamed ? " (event seams)" : "");
                std::fflush(stderr);
                s_acc_gpu = s_acc_host = s_acc_up = s_acc_total = 0;
                s_acc_passes = 0;
            }
        }
        return true;
    }
}

extern "C"
{
    // Prompt-sized MoE layers whose experts the seam loop had staged ahead (moe_stage_prefetch_start), process total.
    TSG_EXPORT long long TSGgml_MoeStagePrefetchHits()
    {
        return tsg::moe_stage_prefetch_hits();
    }

    // Test hook: the prompt-width offloaded layers whose experts ran on Strata's grouped GEMM at the seam
    // (host_moe_prompt_mm), process total.
    TSG_EXPORT long long TSGgml_MoeMmSeamLayers()
    {
#if defined(TSG_GGML_USE_METAL)
        return g_moe_mm_seam_layers.load(std::memory_order_relaxed);
#else
        return 0;
#endif
    }

    // Streamed MoE graphs that staged into the one staging buffer without a prefetch (a tiered layer's prompt-width
    // overflow, or a prefetch miss), process total.
    TSG_EXPORT long long TSGgml_MoeStageBorrows()
    {
        return g_stage_borrows.load(std::memory_order_relaxed);
    }

    // Read-only observability; does not create a backend/arena or alter its
    // lifetime. Counts successful Spark CPU-offload dispatches using this arena.
    TSG_EXPORT int TSGgml_GetMuseSparkCpuMoeScratchState(
        std::uint64_t* allocated_bytes, std::uint64_t* successful_calls)
    {
        if (allocated_bytes == nullptr || successful_calls == nullptr) return 0;
        try
        {
            std::lock_guard<std::mutex> lock(g_moe_cpu_compute_mutex);
            *allocated_bytes = g_spark_cpu_moe_gallocr == nullptr ? 0 :
                ggml_gallocr_get_buffer_size(g_spark_cpu_moe_gallocr, 0);
            *successful_calls = g_spark_cpu_moe_reused_calls;
            return 1;
        }
        catch (...) { return 0; }
    }

    // Worker threads for the host-side MoE matmul (--cpu-moe-threads). 0 =
    // default (available_cpu_parallelism() - 1). Safe to call before any
    // backend exists; it re-applies to a live one.
    TSG_EXPORT void TSGgml_SetHostMoeThreads(int threads)
    {
        try { tsg::moe_set_host_thread_count(threads); }
        catch (...) { /* thread count is advisory; never fail the caller */ }
    }

    // Fused MoE FFN prefill (Mixture-of-Experts SwiGLU FFN).
    //
    // Computes the standard MoE FFN body in a single GGML graph dispatch:
    //   for each token t and used expert u with weight w_{t,u}:
    //     gate = W_gate[expert_id(t,u)] @ hidden[t]
    //     up   = W_up  [expert_id(t,u)] @ hidden[t]   (or split from fused gate_up)
    //     act  = swiglu(gate, up)                     (split or oai variant)
    //     down = W_down[expert_id(t,u)] @ act
    //   moe_out[t] = sum_u w_{t,u} * down_{t,u}
    //
    // hidden_in / hidden_out: contiguous f32 of size seq_len * hidden_dim. The
    //                         caller owns both buffers; the kernel writes only
    //                         `hidden_out` (it does NOT add to a residual).
    // selected_experts:        i32 [seq_len, n_used] in row-major layout
    //                          (selected_experts[t * n_used + u] is the expert
    //                          index used by token t for slot u).
    // routing_weights:         f32 [seq_len, n_used] in the same layout.
    // gate / up / down weights: stacked per-expert quantized blocks with the
    //                          on-disk GGUF layout for `_exps.weight` tensors,
    //                          i.e. [ne0, ne1, num_experts] contiguous. For
    //                          mmap'd models the C# layer passes the base
    //                          pointer of expert 0 for free; otherwise the
    //                          caller stacks them at model load time.
    // up_data == nullptr:      indicates a fused gate_up weight (gate_ne1 must
    //                          be 2 * n_ff), except for activation_type=3
    //                          where gate_data is the single up projection.
    //                          Mirrors llama.cpp's gate_up_exps path where
    //                          supported.
    // activation_type:         0 = silu(gate) * up (regular SwiGLU split)
    //                          1 = swiglu_oai (gpt-oss clamped variant). Uses
    //                              oai_alpha and oai_limit.
    //                          2 = gelu(gate) * up (Gemma 4 MoE GEGLU split).
    TSG_EXPORT int TSGgml_MoEFFNPrefillSwiGLUQuantF32(
        float* hidden_in,
        float* hidden_out,
        int seq_len,
        int hidden_dim,
        int n_ff,
        int num_experts,
        int n_used,
        const std::int32_t* selected_experts,
        const float* routing_weights,
        void* gate_data, int gate_type, std::int64_t gate_ne0, std::int64_t gate_ne1, std::int64_t gate_total_bytes,
        void* up_data,   int up_type,   std::int64_t up_ne0,   std::int64_t up_ne1,   std::int64_t up_total_bytes,
        void* down_data, int down_type, std::int64_t down_ne0, std::int64_t down_ne1, std::int64_t down_total_bytes,
        const float* gate_bias,
        const float* up_bias,
        const float* down_bias,
        int activation_type,
        float oai_alpha,
        float oai_limit,
        int run_on_cpu)
    {
        try
        {
            return moe_ffn_prefill_swiglu_quant_f32_impl(
                hidden_in, hidden_out, seq_len, hidden_dim, n_ff,
                num_experts, n_used, selected_experts, routing_weights,
                gate_data, gate_type, gate_ne0, gate_ne1, gate_total_bytes,
                up_data,   up_type,   up_ne0,   up_ne1,   up_total_bytes,
                down_data, down_type, down_ne0, down_ne1, down_total_bytes,
                gate_bias, up_bias, down_bias,
                activation_type, oai_alpha, oai_limit, run_on_cpu);
        }
        catch (const std::exception& ex)
        {
            set_last_error(ex.what());
            return 0;
        }
        catch (...)
        {
            set_last_error("Unknown error in MoE FFN prefill.");
            return 0;
        }
    }

    // An offloaded layer's experts for a prompt-width batch as the graph runtime's host-expert seam evaluates them
    // (moe_ffn_host_experts: the accelerator with the routed experts streamed in, the host below the stream threshold),
    // SwiGLU split with an optional clamp. staging_bytes < 0: the whole-stack graph; 0: the seam's own choice (expert
    // groups past the staging bound); > 0: expert groups within that many bytes, whatever the stack's size. 1 on success.
    TSG_EXPORT int TSGgml_MoEFFNHostExpertsF32(
        const float* hidden_in, float* hidden_out, int seq_len, int hidden_dim, int n_ff, int num_experts, int n_used,
        const std::int32_t* selected_experts, const float* routing_weights,
        void* gate_data, int gate_type, std::int64_t gate_ne0, std::int64_t gate_ne1, std::int64_t gate_total_bytes,
        void* up_data,   int up_type,   std::int64_t up_ne0,   std::int64_t up_ne1,   std::int64_t up_total_bytes,
        void* down_data, int down_type, std::int64_t down_ne0, std::int64_t down_ne1, std::int64_t down_total_bytes,
        float swiglu_limit, long long staging_bytes)
    {
        try
        {
            if (staging_bytes == 0)
                return moe_ffn_host_experts(hidden_in, hidden_out, seq_len, hidden_dim, n_ff, num_experts, n_used,
                    selected_experts, routing_weights,
                    gate_data, gate_type, gate_ne0, gate_ne1, gate_total_bytes,
                    up_data, up_type, up_ne0, up_ne1, up_total_bytes,
                    down_data, down_type, down_ne0, down_ne1, down_total_bytes,
                    nullptr, nullptr, nullptr, MOE_ACT_SWIGLU_SPLIT, 1.702f, 7.0f, true, nullptr, {}, 0, swiglu_limit) ? 1 : 0;
            MoEFFNGraphParams p;
            p.hidden_in = const_cast<float*>(hidden_in);
            p.hidden_out = hidden_out;
            p.seq_len = seq_len; p.hidden_dim = hidden_dim; p.n_ff = n_ff; p.num_experts = num_experts; p.n_used = n_used;
            p.selected_experts = selected_experts; p.routing_weights = routing_weights;
            p.gate_data = gate_data; p.gate_type = gate_type; p.gate_ne0 = gate_ne0; p.gate_ne1 = gate_ne1; p.gate_total_bytes = gate_total_bytes;
            p.up_data = up_data; p.up_type = up_type; p.up_ne0 = up_ne0; p.up_ne1 = up_ne1; p.up_total_bytes = up_total_bytes;
            p.down_data = down_data; p.down_type = down_type; p.down_ne0 = down_ne0; p.down_ne1 = down_ne1; p.down_total_bytes = down_total_bytes;
            p.activation_type = MOE_ACT_SWIGLU_SPLIT;
            p.swiglu_limit = swiglu_limit;
            p.run_on_cpu = true;
            p.allow_device_stream = true;
            if (staging_bytes < 0)
                return moe_ffn_prefill_graph_impl(p);
            const int per_group = moe_grouped_experts_per_group(p, static_cast<std::size_t>(staging_bytes), true);
            if (per_group <= 0)
            {
                set_last_error("MoE host experts: this layer, batch or device does not stream in expert groups.");
                return 0;
            }
            return moe_ffn_stream_grouped_impl(p, per_group);
        }
        catch (const std::exception& ex)
        {
            set_last_error(ex.what());
            return 0;
        }
        catch (...)
        {
            set_last_error("Unknown error in MoE host experts.");
            return 0;
        }
    }

    // Prompt-width offloaded layers this process streamed in expert groups (moe_ffn_stream_grouped_impl).
    // The prompt-width cold-route split's totals (prompt_cold_routes_impl): spans, host routes, device routes, host experts,
    // device experts, device bytes. Writes min(capacity, 6); returns the count written.
    TSG_EXPORT int TSGgml_MoePromptColdCounters(long long* out, int capacity)
    {
        if (out == nullptr || capacity <= 0) return 0;
        const int n = capacity < 6 ? capacity : 6;
        for (int i = 0; i < n; ++i) out[i] = g_prompt_cold_counters[i].load(std::memory_order_relaxed);
        return n;
    }

    // Process totals of the tiered prompt spans' choice (prompt_cold_span_impl): spans the choice saw, spans the whole-stack
    // stream computed, spans the conveyor computed, stream choices whose memory plan found no room, stream choices whose stacks
    // did not lock, bytes the streamed spans page-locked themselves, stream choices that found no room though their stacks
    // were page-locked. Monotonic.
    TSG_EXPORT int TSGgml_MoePromptStreamChoiceCounters(long long* out, int capacity)
    {
        if (out == nullptr || capacity <= 0) return 0;
        const int n = capacity < 7 ? capacity : 7;
        for (int i = 0; i < n; ++i) out[i] = g_prompt_choice_counters[i].load(std::memory_order_relaxed);
        return n;
    }

    // The calling thread's device's measured rates of the choice: the stream's and the conveyor's ns per byte (0 until
    // measured), each one's timed calls (a rate counts from the second), and the path of the first span since the rates were
    // last set or cleared (1 the stream, 2 the conveyor, 0 none yet).
    TSG_EXPORT int TSGgml_MoePromptStreamRates(double* out, int capacity)
    {
        if (out == nullptr || capacity <= 0) return 0;
        PromptStreamChoice c;
        {
            std::lock_guard<std::mutex> lock(g_prompt_choice_mutex);
            c = g_prompt_choice[tsg::g_active_rank];
        }
        const double values[5] = { c.stream_calls >= 2 ? c.stream_ns_per_byte : 0.0, c.cold_calls >= 2 ? c.cold_ns_per_byte : 0.0,
            static_cast<double>(c.stream_calls), static_cast<double>(c.cold_calls), static_cast<double>(c.first_path) };
        const int n = capacity < 5 ? capacity : 5;
        for (int i = 0; i < n; ++i) out[i] = values[i];
        return n;
    }

    // Load-time page-locking for the tiered prompt spans' whole-stack stream (ModelBase.LockTieredStacksForPromptStreaming, after
    // the tier plan and the device uploads, before the model serves). For the tiered layer whose gate stack is at `gate`, on
    // ggml_cuda with the choice on (TS_HOST_MOE_PROMPT_COLD unset, a tier's mode -1 or 4), one device: the stream graph a prompt
    // span of `rows` rows (at least the stream threshold) builds over the layer's stacks is planned with the per-span choice's
    // own test (plan_moe_stream_memory, moe_stream_memory_fits) against the room the serving allocations will leave: the
    // device's free bytes now less `reserve` (what the runtime still allocates beside the stream: its step graphs and the
    // caches' growth); the stream's own buffer does not exist at load and is part of the plan's required bytes, so it counts
    // only what is reusable then (nothing, unless a stream ran before). Where it fits the stacks are page-locked under the
    // usual rails (the pin budget, half of MemAvailable a range). Nothing is uploaded or computed; the experts' activation does
    // not change the plan's buffers (SwiGLU is planned). out[4]: bytes newly locked, then the plan's required, free and reusable
    // bytes. Returns 1 locked, 2 the stream does not fit now, 3 not locked (budget or refused), 0 not applicable (no tier,
    // another backend, the choice forced off, a mesh), -1 an error (TSGgml_GetLastError).
    TSG_EXPORT int TSGgml_MoeTierStreamPrelock(void* gate, void* up, void* down, int gate_type, int up_type, int down_type,
        long long hidden, long long n_ff, long long gate_bytes, long long up_bytes, long long down_bytes, int num_experts,
        int n_used, int rows, long long reserve, long long* out, int capacity)
    {
        if (out != nullptr)
            for (int i = 0; i < capacity; ++i) out[i] = 0;
        try
        {
            if (g_backend == nullptr || g_backend_type != BACKEND_TYPE_CUDA || tsg::multi_device_live())
                return 0;
            const MoeHotTier* tier = moe_hot_tier_find(gate);
            if (tier == nullptr)
                return 0;
            const int mode = tier->prompt_mode >= 0 ? tier->prompt_mode : tsg::moe_prompt_cold_mode();
            if (mode != kPromptColdAuto)
                return 0;
            if (up == nullptr || down == nullptr || hidden <= 0 || n_ff <= 0 || num_experts <= 0 || n_used <= 0
                || n_used > num_experts || rows <= 0 || gate_bytes <= 0 || up_bytes <= 0 || down_bytes <= 0 || reserve < 0)
            {
                set_last_error("MoE stream prelock: invalid layer.");
                return -1;
            }
            const int threshold = moe_offload_stream_batch_threshold();
            if (threshold <= 0)
                return 0;
            const int T = std::max(rows, threshold);
            // The graph's inputs are planned, never read: zeroed rows and routes to expert 0.
            std::vector<float> x(static_cast<std::size_t>(T) * hidden, 0.0f), y(x.size(), 0.0f);
            std::vector<std::int32_t> ids(static_cast<std::size_t>(T) * n_used, 0);
            std::vector<float> w(ids.size(), 0.0f);
            MoEFFNGraphParams p;
            p.hidden_in = x.data();
            p.hidden_out = y.data();
            p.seq_len = T;
            p.hidden_dim = static_cast<int>(hidden);
            p.n_ff = static_cast<int>(n_ff);
            p.num_experts = num_experts;
            p.n_used = n_used;
            p.selected_experts = ids.data();
            p.routing_weights = w.data();
            p.gate_data = gate; p.gate_type = gate_type; p.gate_ne0 = hidden; p.gate_ne1 = n_ff; p.gate_total_bytes = gate_bytes;
            p.up_data = up; p.up_type = up_type; p.up_ne0 = hidden; p.up_ne1 = n_ff; p.up_total_bytes = up_bytes;
            p.down_data = down; p.down_type = down_type; p.down_ne0 = n_ff; p.down_ne1 = hidden; p.down_total_bytes = down_bytes;
            p.activation_type = MOE_ACT_SWIGLU_SPLIT;
            p.run_on_cpu = true;
            p.allow_device_stream = true;
            int declined = 0;
            MoeStreamMemoryPlan plan;
            p.stream_declined = &declined;
            p.stream_plan = &plan;
            p.stream_lock_only = true;
            p.stream_reserve = static_cast<std::size_t>(reserve);
            const std::size_t before = host_pinned_bytes();
            g_last_error.clear();
            const int ok = moe_ffn_prefill_graph_impl(p);
            const std::size_t after = host_pinned_bytes();
            const long long values[4] = { after > before ? static_cast<long long>(after - before) : 0,
                static_cast<long long>(plan.required), static_cast<long long>(plan.free), static_cast<long long>(plan.reusable) };
            if (out != nullptr)
                for (int i = 0; i < capacity && i < 4; ++i) out[i] = values[i];
            if (ok) { clear_last_error(); return 1; }
            if (declined == kStreamDeclinedNoRoom) return 2;
            if (declined == kStreamDeclinedNotPinned) return 3;
            if (declined == kStreamDeclinedNotStreamed) return 0;
            return -1;
        }
        catch (const std::exception& ex)
        {
            set_last_error(std::string("MoE stream prelock: ") + ex.what());
            return -1;
        }
    }

    // Test seam: the host pin budget in bytes (< 0: the default again, TS_HOST_MOE_PIN_MAX_MB or 60% of the memory limit); a set
    // also lets pinning resume after a budget stop. Ranges already locked stay locked.
    TSG_EXPORT void TSGgml_HostPinBudgetForTests(long long bytes)
    {
        tsg::host_pin_budget_for_tests(bytes);
    }

    // Test seam: the calling thread's device's rates as measured (ns per byte, both > 0) and held there (the spans' timings do
    // not move them, so each span's choice is the rates'), or, with either <= 0, unmeasured and no longer held (the next spans
    // measure them again).
    TSG_EXPORT void TSGgml_MoePromptStreamRatesForTests(double stream_ns_per_byte, double cold_ns_per_byte)
    {
        std::lock_guard<std::mutex> lock(g_prompt_choice_mutex);
        PromptStreamChoice& c = g_prompt_choice[tsg::g_active_rank];
        c = PromptStreamChoice();
        if (stream_ns_per_byte > 0 && cold_ns_per_byte > 0)
        {
            c.stream_ns_per_byte = stream_ns_per_byte;
            c.cold_ns_per_byte = cold_ns_per_byte;
            c.stream_calls = c.cold_calls = 2;
            c.held = true;
        }
    }

    // Test seam: n bytes at p read the way the prompt conveyor reads a mapped expert (pread on the file behind the mapping, the
    // source cached by address). 1 read, 0 when p has no file source (anonymous memory, not Linux), -1 a failed read.
    TSG_EXPORT int TSGgml_MoeMappedSourceReadForTests(const void* p, void* out, int n)
    {
#if defined(__linux__)
        if (p == nullptr || out == nullptr || n <= 0) return -1;
        const auto [fd, at] = mapped_source_of(p);
        if (fd < 0) return 0;
        return pread(fd, out, static_cast<std::size_t>(n), static_cast<off_t>(at)) == n ? 1 : -1;
#else
        (void)p; (void)out; (void)n;
        return 0;
#endif
    }

    // Marks (on != 0) or unmarks the whole host layers, by their gate stacks, whose prompt-width spans take the prompt conveyor
    // (tsg::moe_whole_layer_prompt_conveyor): a model whose host experts its host's page cache cannot hold. A release of the
    // stacks' bytes (TSGgml_ReleaseHostRanges, TSGgml_ClearHostBufferCache) unmarks them.
    TSG_EXPORT void TSGgml_MoeWholeLayerPromptStacks(const void* const* gates, int n, int on)
    {
        if (gates == nullptr || n <= 0) return;
        std::lock_guard<std::mutex> lock(tsg::g_whole_layer_stacks_mutex);
        for (int i = 0; i < n; ++i)
            if (gates[i] != nullptr) { if (on) tsg::g_whole_layer_stacks.insert(gates[i]); else tsg::g_whole_layer_stacks.erase(gates[i]); }
    }

    // Test seam: whether a whole host layer's prompt-width span takes the prompt conveyor (tsg::moe_whole_layer_prompt_conveyor):
    // 1 every whole host layer (a conveyor backend: discrete CUDA or Vulkan), 0 none, -1 back to TS_HOST_MOE_WHOLE_LAYER_PROMPT
    // and the default (the marked layers, on ggml_vulkan).
    TSG_EXPORT void TSGgml_MoeWholeLayerPromptMode(int mode)
    {
        tsg::g_whole_layer_prompt_override.store(mode < 0 ? -2 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
    }

    // Passes whose host-MoE seams queued their transfers through pinned memory (ggml_cuda, discrete ggml_vulkan: HostMoeSeamIo),
    // process total.
    TSG_EXPORT long long TSGgml_HostMoeSeamIoPasses()
    {
        return tsg::host_moe_seam_io_passes();
    }

    // The host-MoE seams' memory guards (tsg::host_moe_seam_count): layers computed untiered because the step's graph held
    // no tier part, seams skipped because nothing read their result, steps failed because a seam's tensors had no memory,
    // MoE-stream graph allocations the device refused (alloc_graph_moe_stream_gallocr). Writes min(capacity, 4); returns the
    // count written.
    TSG_EXPORT int TSGgml_HostMoeSeamGuards(long long* out, int capacity)
    {
        if (out == nullptr || capacity <= 0) return 0;
        const int n = capacity < 4 ? capacity : 4;
        for (int i = 0; i < n; ++i) out[i] = tsg::g_seam_guard_counts[i].load(std::memory_order_relaxed);
        return n;
    }

    // Tests: the next `count` checks of fault `kind` (tsg::HostMoeSeamFault) fail as their allocation or placement would;
    // count 0 clears it. Returns 0, or -1 for an unknown kind.
    TSG_EXPORT int TSGgml_HostMoeInjectSeamFaults(int kind, int count)
    {
        if (kind <= 0 || kind >= tsg::kSeamFaultKinds) return -1;
        tsg::g_seam_faults[kind].store(count > 0 ? count : 0, std::memory_order_relaxed);
        return 0;
    }

    TSG_EXPORT long long TSGgml_MoeGroupedStreamCalls()
    {
        return g_grouped_calls.load(std::memory_order_relaxed);
    }

    // Grouped streams that found no device room for their group's staging and streamed smaller groups.
    TSG_EXPORT long long TSGgml_MoeGroupedStreamShrunk()
    {
        return g_grouped_shrunk.load(std::memory_order_relaxed);
    }

    // Separate ABI keeps every existing model's entry point unchanged.
    TSG_EXPORT int TSGgml_MuseSparkMoEFFNQuantF32(
        float* hidden_in, float* hidden_out, int seq_len, int hidden_dim, int n_ff,
        int num_experts, int n_used, const std::int32_t* selected_experts, const float* routing_weights,
        void* gate_data, int gate_type, std::int64_t gate_ne0, std::int64_t gate_ne1, std::int64_t gate_total_bytes,
        void* up_data, int up_type, std::int64_t up_ne0, std::int64_t up_ne1, std::int64_t up_total_bytes,
        void* down_data, int down_type, std::int64_t down_ne0, std::int64_t down_ne1, std::int64_t down_total_bytes,
        const float* gate_bias, const float* up_bias, const float* down_bias,
        int activation_type, float oai_alpha, float oai_limit, int run_on_cpu,
        const float* post_expert_norm, float post_expert_norm_eps)
    {
        try
        {
            if (post_expert_norm == nullptr)
            {
                set_last_error("Muse Spark MoE: post-expert norm weight is required.");
                return 0;
            }
            return moe_ffn_prefill_swiglu_quant_f32_impl(
                hidden_in, hidden_out, seq_len, hidden_dim, n_ff,
                num_experts, n_used, selected_experts, routing_weights,
                gate_data, gate_type, gate_ne0, gate_ne1, gate_total_bytes,
                up_data, up_type, up_ne0, up_ne1, up_total_bytes,
                down_data, down_type, down_ne0, down_ne1, down_total_bytes,
                gate_bias, up_bias, down_bias, activation_type, oai_alpha, oai_limit,
                run_on_cpu, post_expert_norm, post_expert_norm_eps);
        }
        catch (const std::exception& ex) { set_last_error(ex.what()); return 0; }
        catch (...) { set_last_error("Unknown error in Muse Spark MoE."); return 0; }
    }

}
