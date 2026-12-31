// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
#include "ggml_ops_internal.h"
#include "tsg_host_mapping.h"
#include "ggml_ops_cpu_graph.h"
#include "ggml_ops_attention_alloc.h"
#include "ggml_ops_graph_alloc.h"
#include "ggml_ops_moe_stream_memory.h"
#include "bonsai_quant.h"
#include "ggml_ops_graph_optimize.h"
#include "ggml_ops_cuda_launch_policy.h"
#include "tsg_cuda_resident_copy.h"
#include "tsg_ggml_revision.h"
#include "tsg_int4_groups.h"
#include "tsg_int8_rot.h"
#if defined(TSG_GGML_USE_CUDA)
#include "tsg_cuda_int8_rot.h"
#endif
#if defined(TSG_GGML_USE_METAL)
#include "tsg_metal_w8a8.h"
#include "tsg_metal_w4a8.h"
#include "tsg_metal_gqa_attn.h"
#include "tsg_metal_stream.h"
#endif

#if defined(TSG_GGML_USE_METAL)
#include "ggml-backend-impl.h"
#include "ggml-metal/ggml-metal-context.h"   // ggml_metal_set_n_cb (metal_set_extra_command_buffers)
#endif

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif

#if defined(TSG_GGML_USE_CUDA)
#include <cuda_runtime.h>
#if defined(_WIN32)
#include <dxgi.h>
#endif
// Queued one-shot work in a device's shared compute memory (ggml_ops_dsv4_fused.cu): see alloc_graph_in_gallocr_slot.
void tsg_cuda_oneshot_wait(ggml_backend_t backend);
#endif

#if defined(GGML_USE_VULKAN)
#include "ggml-vulkan.h"
#endif

#include "ggml-impl.h"   // ggml_graph_view, for the node profiler

#include <chrono>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <thread>

// ============================================================================
// ggml_pool implementation
// ============================================================================
namespace ggml_pool
{
    static std::mutex g_pool_mutex;
    static std::vector<PoolEntry> g_pool;

    static void* pool_alloc(std::size_t size)
    {
        if (size == 0)
            return nullptr;
        return std::malloc(size);
    }

    static void pool_free(void* ptr)
    {
        if (ptr != nullptr)
            std::free(ptr);
    }

    // A request larger than the standard buffer gets a buffer of its own size,
    // pooled like the rest when released. Refusing it made every such caller
    // fail: GPT-OSS's token-batched decode asks for 64 MiB and never ran.
    PoolEntry acquire(std::size_t required_size)
    {
        if (required_size == 0)
            return {};
        std::lock_guard<std::mutex> lock(g_pool_mutex);
        for (auto it = g_pool.begin(); it != g_pool.end(); ++it)
        {
            if (it->size >= required_size)
            {
                PoolEntry e = *it;
                g_pool.erase(it);
                return e;
            }
        }
        const std::size_t size = std::max(required_size, k_pool_buffer_size);
        void* ptr = pool_alloc(size);
        if (ptr == nullptr)
            return {};
        return { ptr, size };
    }

    void release(PoolEntry e)
    {
        if (e.ptr == nullptr)
            return;
        std::lock_guard<std::mutex> lock(g_pool_mutex);
        if (static_cast<int>(g_pool.size()) < k_pool_max_count)
        {
            g_pool.push_back(e);
        }
        else
        {
            pool_free(e.ptr);
        }
    }

    void ensure_initial_pool()
    {
        std::lock_guard<std::mutex> lock(g_pool_mutex);
        for (int i = static_cast<int>(g_pool.size()); i < k_pool_initial_count; ++i)
        {
            void* ptr = pool_alloc(k_pool_buffer_size);
            if (ptr == nullptr)
                break;
            g_pool.push_back({ ptr, k_pool_buffer_size });
        }
    }
}

// ============================================================================
// tsg namespace: global state definitions and helper implementations
// ============================================================================
namespace tsg
{
    // --- Global state definitions ---

    thread_local std::string g_last_error;
    std::mutex g_backend_init_mutex;
    bool g_backend_initialized = false;
    int g_backend_type = 0;
    // The CPU backend's thread pools, one per backend instance ever created. They
    // used to be a function-local "process-lifetime" static, which was true while a
    // backend was created exactly once; TSGgml_RecreateBackend creates another, so
    // TSGgml_Shutdown frees them after the backend that used them is gone.
    std::vector<ggml_threadpool_t> g_cpu_pools;

    DeviceState g_device_states[TSG_MAX_DEVICES];
    std::atomic<int> g_device_count{1};
    std::atomic<int> g_live_multi_device_contexts{0};
    std::atomic<std::int64_t> g_device_epoch{1};
    thread_local int g_active_rank = 0;
    // Vulkan device index requested via TSGgml_SetVulkanDeviceIndex. Must be set
    // before the first backend init (create_backend_instance runs once under
    // g_backend_init_mutex); later calls with a different index fail. Indices are
    // positions in ggml-vulkan's enumeration order (after any
    // GGML_VK_VISIBLE_DEVICES filtering applied at process launch).
    std::atomic<int> g_vulkan_device_index{0};

    // The host-buffer / preload / offload / device-copy-budget state now lives
    // per rank in DeviceState (see ggml_ops_internal.h); the old global names
    // are macros onto the active slot.

    // Async dispatch state. The default is eager-sync;
    // C# enables async at backend init time via TSGgml_SetAsyncCompute(1).
    std::atomic<bool> g_async_compute_enabled{false};
    HostReadGate g_pending_gpu_work;

    // The states that queued work on the device reads or writes (mark_pending_device_work). Added before the mark that makes it pending; a
    // drain forgets it before its sync, which covers what had been submitted by then. Whoever finds nothing here asks for a drain
    // under way (HostReadGate::host_bytes_pending) afterwards: one that has emptied the list has said so before.
    static std::mutex g_queued_states_mutex;
    static std::vector<HostRange> g_queued_states;

    void mark_pending_device_work(const std::vector<HostRange>& states)
    {
        {
            std::lock_guard<std::mutex> lock(g_queued_states_mutex);
            g_queued_states.insert(g_queued_states.end(), states.begin(), states.end());
        }
        g_pending_gpu_work.mark_pending_on_device();
    }

    bool device_work_pending_on(const std::vector<HostRange>& states)
    {
        // By where they begin, each with how far the ones up to it reach.
        std::vector<std::pair<std::uintptr_t, std::uintptr_t>> spans;
        spans.reserve(states.size());
        for (const HostRange& s : states)
        {
            const auto at = reinterpret_cast<std::uintptr_t>(s.data);
            spans.emplace_back(at, at + s.bytes);
        }
        std::sort(spans.begin(), spans.end());
        for (std::size_t i = 1; i < spans.size(); i++) spans[i].second = std::max(spans[i].second, spans[i - 1].second);
        std::lock_guard<std::mutex> lock(g_queued_states_mutex);
        return std::any_of(g_queued_states.begin(), g_queued_states.end(), [&](const HostRange& queued) {
            const auto from = reinterpret_cast<std::uintptr_t>(queued.data);
            const auto next = std::partition_point(spans.begin(), spans.end(), [&](const auto& s) { return s.first < from + queued.bytes; });
            return next != spans.begin() && std::prev(next)->second > from;
        });
    }

    static void forget_queued_states()
    {
        std::lock_guard<std::mutex> lock(g_queued_states_mutex);
        g_queued_states.clear();
    }

    bool host_read_barrier_for(const void* data, std::size_t bytes)
    {
        if (g_pending_gpu_work.idle()) return false;
        const auto from = reinterpret_cast<std::uintptr_t>(data);
        const auto queued = [&] {
            std::lock_guard<std::mutex> lock(g_queued_states_mutex);
            return std::any_of(g_queued_states.begin(), g_queued_states.end(), [&](const HostRange& s) {
                const auto at = reinterpret_cast<std::uintptr_t>(s.data);
                return at < from + std::max<std::size_t>(bytes, 1) && from < at + s.bytes;
            });
        };
        if (!queued() && !g_pending_gpu_work.host_bytes_pending()) return false;
        return host_read_barrier_drain();
    }

    // host_read_barrier's slow path. g_backend is the calling thread's active
    // rank's backend; it is null only after a teardown, which resets the gate.
    bool host_read_barrier_drain()
    {
        return g_pending_gpu_work.drain([] {
            forget_queued_states();
            if (g_backend != nullptr)
                sync_backend(g_backend);
#if defined(TSG_GGML_USE_METAL)
            // A graph queued in TensorSharp's own command buffers is none of ggml-metal's: a failure of it is the next
            // graph's to answer for, and latched beside ggml-metal's (tsg_metal_stream.h).
            metal_stream_settle();
#endif
        });
    }

#if defined(TSG_GGML_TEST_DIAGNOSTICS)
    std::atomic<int> g_test_undrained_cache_releases{0};
#endif

    static bool is_truthy_env(const char* value)
    {
        return value != nullptr &&
            (std::strcmp(value, "1") == 0 ||
             std::strcmp(value, "true") == 0 ||
             std::strcmp(value, "TRUE") == 0 ||
             std::strcmp(value, "True") == 0 ||
             std::strcmp(value, "yes") == 0 ||
             std::strcmp(value, "YES") == 0 ||
             std::strcmp(value, "on") == 0 ||
             std::strcmp(value, "ON") == 0);
    }

    // ggml's DEBUG channel is where the CUDA backend reports whether a graph is
    // being CUDA-graph-captured ("CUDA graph warmup complete" / "... reset"),
    // which is not otherwise observable and is worth ~19 ms per replay on a
    // 3765-node graph under WDDM. Off by default because it is chatty.
    static bool ggml_debug_log_enabled()
    {
        static const bool v = []{
            const char* e = std::getenv("TS_GGML_LOG_DEBUG");
            return is_truthy_env(e);
        }();
        return v;
    }

    // ggml reports the interesting failures — a Metal command buffer that died
    // with kIOGPUCommandBufferCallbackErrorOutOfMemory, a backend that has
    // latched its sticky error state — only through this log callback, which used
    // to go to stderr and nowhere else. The op that then returns 0 says nothing
    // more than "graph execution failed", so the .NET exception named whichever
    // op happened to run next (an embedding get_rows, say) and the real cause was
    // visible only to whoever was watching the console. Keep the most recent
    // error text so a failing op can hand it to the caller.
    //
    // Process-global rather than thread_local like g_last_error: ggml logs from
    // whichever thread encodes or synchronizes the command buffer, so scoping the
    // capture to the failing thread would usually capture nothing.
    std::mutex g_ggml_error_log_mutex;
    // Errors since the last op succeeded — what set_last_error() appends.
    std::string g_ggml_error_log;
    // The same text, but never cleared: once the backend has failed, the op that
    // saw it has long since returned and its window is gone.
    std::string g_ggml_failure_log;
    constexpr std::size_t kGgmlErrorLogCap = 1024;
    std::atomic<std::uint64_t> g_ggml_error_count{0};
    std::atomic<bool> g_backend_compute_failed{false};
    // clear_last_error() runs on every successful op — hundreds per forward — and
    // the capture is empty on all but the failing path, so the lock is worth
    // skipping. Set only by capture_ggml_error, cleared only under the lock.
    std::atomic<bool> g_ggml_error_log_dirty{false};

    static void append_capped(std::string& target, const std::string& line)
    {
        if (target.size() >= kGgmlErrorLogCap)
            return;
        if (!target.empty())
            target += " | ";
        target += line;
    }

    static void capture_ggml_error(const char* text)
    {
        std::string line(text);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r'))
            line.pop_back();
        if (line.empty())
            return;

        {
            std::lock_guard<std::mutex> lock(g_ggml_error_log_mutex);
            append_capped(g_ggml_error_log, line);
            append_capped(g_ggml_failure_log, line);
        }
        g_ggml_error_log_dirty.store(true, std::memory_order_release);

        // Bumped last so compute_graph()/sync_backend()'s before/after comparison
        // never observes a count for text it cannot yet read.
        g_ggml_error_count.fetch_add(1, std::memory_order_release);
    }

    void forget_backend_failure()
    {
        g_backend_compute_failed.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lock(g_ggml_error_log_mutex);
        g_ggml_failure_log.clear();
    }

    static void filtered_ggml_log(enum ggml_log_level level, const char* text, void* user_data)
    {
        (void) user_data;
        if (level == GGML_LOG_LEVEL_DEBUG && !ggml_debug_log_enabled())
            return;
        if (level == GGML_LOG_LEVEL_ERROR && text != nullptr)
            capture_ggml_error(text);
        std::fputs(text, stderr);
        std::fflush(stderr);
    }

    static void configure_ggml_logging()
    {
        ggml_log_set(filtered_ggml_log, nullptr);
    }

    // --- Error helpers ---

    void set_last_error(const std::string& message)
    {
        g_last_error = message;

        // Whatever ggml logged since the last op succeeded IS the cause of this
        // failure — append it rather than making the operator go find the console.
        if (!g_ggml_error_log_dirty.load(std::memory_order_acquire))
            return;

        std::lock_guard<std::mutex> lock(g_ggml_error_log_mutex);
        if (!g_ggml_error_log.empty())
        {
            g_last_error += " ggml: ";
            g_last_error += g_ggml_error_log;
        }
    }

    void report_load_refusal(const char* format, ...)
    {
        char stack_buffer[1024];
        va_list args;
        va_start(args, format);
        va_list copy;
        va_copy(copy, args);
        int needed = std::vsnprintf(stack_buffer, sizeof(stack_buffer), format, args);
        va_end(args);

        std::string message;
        if (needed < 0)
        {
            message = format;
        }
        else if ((size_t) needed < sizeof(stack_buffer))
        {
            message.assign(stack_buffer, (size_t) needed);
        }
        else
        {
            message.resize((size_t) needed + 1);
            std::vsnprintf(&message[0], message.size(), format, copy);
            message.resize((size_t) needed);
        }
        va_end(copy);

        std::fputs(message.c_str(), stderr);
        if (message.empty() || message.back() != '\n')
            std::fputc('\n', stderr);
        std::fflush(stderr);

        while (!message.empty() && (message.back() == '\n' || message.back() == '\r'))
            message.pop_back();
        set_last_error(message);
    }

    void clear_last_error()
    {
        g_last_error.clear();

        // An op that succeeded is the point past which older ggml chatter can no
        // longer explain a failure, so the capture window starts again here.
        if (!g_ggml_error_log_dirty.load(std::memory_order_acquire))
            return;

        std::lock_guard<std::mutex> lock(g_ggml_error_log_mutex);
        g_ggml_error_log.clear();
        g_ggml_error_log_dirty.store(false, std::memory_order_release);
    }

#if defined(GGML_USE_VULKAN)
    // ggml-vulkan's device query calls ggml_vk_instance_init(), which throws a
    // vk::SystemError when no usable driver is present. Only ggml_backend_vk_reg()
    // catches that; every other entry point (get_device_count, vk_init,
    // get_device_description) lets it escape. Escaping a C++ exception through our
    // extern "C" boundary into the .NET runtime means std::terminate and a core
    // dump, so a host that merely lacks a working ICD looked like a TensorSharp
    // crash. Funnel all Vulkan probing through here and turn the failure into an
    // ordinary "no devices" answer plus a diagnostic the managed side can surface.
    //
    // The most common cause on GPU containers is a missing libEGL.so.1: NVIDIA's
    // Vulkan ICD dlopens it from vk_icdGetInstanceProcAddr and reports no driver
    // when it is absent, which is why the hint names it.
    int vk_device_count_guarded()
    {
        try
        {
            return ggml_backend_vk_get_device_count();
        }
        catch (const std::exception& e)
        {
            set_last_error(
                std::string("Vulkan initialization failed: ") + e.what() +
                ". No usable Vulkan driver was found. On NVIDIA containers this is "
                "usually a missing GLVND EGL library -- install libegl1 (and libgl1 / "
                "libglvnd0) so the NVIDIA Vulkan ICD can load. Diagnose with "
                "VK_LOADER_DEBUG=all.");
            return 0;
        }
        catch (...)
        {
            set_last_error(
                "Vulkan initialization failed with an unknown error. No usable Vulkan "
                "driver was found. On NVIDIA containers this is usually a missing GLVND "
                "EGL library -- install libegl1 so the NVIDIA Vulkan ICD can load.");
            return 0;
        }
    }

    ggml_backend_t vk_init_guarded(int device_index)
    {
        try
        {
            return ggml_backend_vk_init(static_cast<size_t>(device_index));
        }
        catch (const std::exception& e)
        {
            set_last_error(std::string("ggml-vulkan backend initialization failed for device ") +
                std::to_string(device_index) + ": " + e.what());
            return nullptr;
        }
        catch (...)
        {
            set_last_error("ggml-vulkan backend initialization failed for device " +
                std::to_string(device_index) + " with an unknown error.");
            return nullptr;
        }
    }
#endif

    // --- VRAM allocation diagnostics (TS_GGML_LOG_VRAM=1) ---

    bool vram_log_enabled()
    {
        static const bool enabled = []{
            const char* e = std::getenv("TS_GGML_LOG_VRAM");
            return e != nullptr && (e[0] == '1' || e[0] == '2');
        }();
        return enabled;
    }

    void vram_log(const char* tag, std::int64_t bytes)
    {
        if (!vram_log_enabled())
            return;
        std::size_t free_b = 0, total_b = 0;
        if (g_backend != nullptr)
        {
            ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
            if (dev != nullptr)
                ggml_backend_dev_memory(dev, &free_b, &total_b);
        }
        std::fprintf(stderr, "[TSVRAM] %-32s %9.1f MB | dev free %9.1f / %9.1f MB\n",
            tag, bytes / (1024.0 * 1024.0),
            free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    // --- Backend management ---

    // Enumerate the GPU devices a backend type can use, in ggml registration
    // order. Used both by TSGgml_GetGpuDeviceCount (so C# can size a TP group)
    // and by create_backend_instance_on_device.
    static std::vector<ggml_backend_dev_t> enumerate_gpu_devices(int backend_type)
    {
        std::vector<ggml_backend_dev_t> out;
#if defined(GGML_USE_CUDA)
        if (backend_type == BACKEND_TYPE_CUDA)
        {
            if (!configure_cuda_launch_policy())
            {
                set_last_error("Failed to set the CUDA launch compatibility policy.");
                return out;
            }
            const size_t n = ggml_backend_dev_count();
            for (size_t i = 0; i < n; ++i)
            {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (d == nullptr)
                    continue;
                // GPU or IGPU: ggml-cuda classifies a device by
                // cudaDeviceProp.integrated, and some virtualized hosts
                // (observed: RunPod RTX PRO 6000, driver 595.91) report
                // integrated=1 for a discrete datacenter card. Filtering on
                // GPU alone then silently drops every CUDA device - and the
                // caller falls back to whatever the registry lists next
                // (ggml-vulkan), so a server asked for ggml_cuda ran on
                // Vulkan. The registry-name check below is the real gate.
                const enum ggml_backend_dev_type dt = ggml_backend_dev_type(d);
                if (dt != GGML_BACKEND_DEVICE_TYPE_GPU && dt != GGML_BACKEND_DEVICE_TYPE_IGPU)
                    continue;
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
                // Only ggml-cuda devices: a mixed CUDA+Vulkan build registers both.
                if (reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), GGML_CUDA_NAME) != 0)
                    continue;
                out.push_back(d);
            }
        }
#endif
        (void) backend_type;
        return out;
    }

    int gpu_device_count(int backend_type)
    {
#if defined(GGML_USE_CUDA)
        if (backend_type == BACKEND_TYPE_CUDA)
            return static_cast<int>(enumerate_gpu_devices(backend_type).size());
#endif
#if defined(GGML_USE_VULKAN)
        if (backend_type == BACKEND_TYPE_VULKAN)
            return vk_device_count_guarded();
#endif
        (void) backend_type;
        return 1;
    }

    // Create a backend bound to a specific GPU ordinal. device_index < 0 keeps
    // the "first available device" behaviour.
    ggml_backend_t create_backend_instance_on_device(int backend_type, int device_index)
    {
        if (device_index < 0)
            return create_backend_instance(backend_type);

        if (backend_type == BACKEND_TYPE_CUDA)
        {
#if defined(GGML_USE_CUDA)
            const auto devices = enumerate_gpu_devices(backend_type);
            if (device_index >= static_cast<int>(devices.size()))
            {
                set_last_error("CUDA device index " + std::to_string(device_index) +
                    " is out of range: " + std::to_string(devices.size()) + " device(s) available.");
                return nullptr;
            }
            ggml_backend_t backend = ggml_backend_dev_init(devices[device_index], nullptr);
            if (backend == nullptr)
                set_last_error("ggml-cuda backend initialization failed for device " + std::to_string(device_index) + ".");
            return backend;
#else
            set_last_error("The ggml-cuda backend is not available in this build.");
            return nullptr;
#endif
        }

        if (backend_type == BACKEND_TYPE_VULKAN)
        {
#if defined(GGML_USE_VULKAN)
            if (device_index >= vk_device_count_guarded())
            {
                set_last_error("Vulkan device index " + std::to_string(device_index) + " is out of range.");
                return nullptr;
            }
            return vk_init_guarded(device_index);
#else
            set_last_error("The ggml-vulkan backend is not available in this build.");
            return nullptr;
#endif
        }

        // CPU / Metal have a single logical device; anything past rank 0 would
        // just be a second view of the same hardware.
        if (device_index != 0)
        {
            set_last_error("The selected GGML backend exposes a single device; rank " +
                std::to_string(device_index) + " cannot be initialized.");
            return nullptr;
        }
        return create_backend_instance(backend_type);
    }

    ggml_backend_t create_backend_instance(int backend_type)
    {
        if (backend_type == BACKEND_TYPE_METAL)
        {
#if defined(TSG_GGML_USE_METAL)
            ggml_backend_t backend = ggml_backend_metal_init();
            if (backend == nullptr)
                set_last_error("ggml-metal backend initialization failed.");
            return backend;
#else
            set_last_error("The ggml-metal backend is not available in this build.");
            return nullptr;
#endif
        }

        if (backend_type == BACKEND_TYPE_CPU)
        {
            ggml_backend_t backend = ggml_backend_cpu_init();
            if (backend == nullptr)
            {
                set_last_error("ggml-cpu backend initialization failed.");
                return backend;
            }
            // The prompt and decode pools (ggml_ops_cpu_graph.cpp): every physical core for prompts (one fewer on a hybrid
            // Apple CPU), two fewer for decode there; TS_GGML_CPU_THREADS / TS_GGML_CPU_DECODE_THREADS override.
            cpu_pools_create(backend, g_cpu_pools);
            return backend;
        }

        if (backend_type == BACKEND_TYPE_CUDA)
        {
#if defined(GGML_USE_CUDA)
            // ggml_backend_dev_by_type(GPU) returns the registry's FIRST GPU
            // device of ANY backend. In a CUDA+Vulkan build that has picked
            // the ggml-vulkan device, so a server asked for ggml_cuda ran
            // every graph on Vulkan (observed on RTX PRO 6000: the CUDA
            // banner printed, the managed label said GgmlCuda, and the
            // executing backend name was Vulkan0). Use the same
            // registry-name-filtered enumeration the multi-GPU path uses.
            const auto cuda_devices = enumerate_gpu_devices(BACKEND_TYPE_CUDA);
            ggml_backend_dev_t device = cuda_devices.empty() ? nullptr : cuda_devices.front();
            if (device == nullptr)
            {
                set_last_error("No GGML GPU device is available for ggml-cuda.");
                return nullptr;
            }

            ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
            if (backend == nullptr)
                set_last_error("ggml-cuda backend initialization failed.");
            return backend;
#else
            set_last_error("The ggml-cuda backend is not available in this build.");
            return nullptr;
#endif
        }

        if (backend_type == BACKEND_TYPE_VULKAN)
        {
#if defined(GGML_USE_VULKAN)
            // Init by the Vulkan-specific API rather than dev_by_type(GPU): when
            // several GPU backends are compiled into one binary (CUDA + Vulkan),
            // dev_by_type returns the first registered GPU device, which is
            // ggml-cuda's. The CUDA branch above keeps that behaviour; here the
            // Vulkan device must be picked explicitly.
            const int device_count = vk_device_count_guarded();
            if (device_count <= 0)
            {
                // Keep the guard's diagnostic when it explained *why* the driver
                // is unusable; a bare "no device" would throw that away.
                if (g_last_error.empty())
                    set_last_error("No Vulkan device is available for ggml-vulkan.");
                return nullptr;
            }

            const int device_index = g_vulkan_device_index.load(std::memory_order_acquire);
            if (device_index < 0 || device_index >= device_count)
            {
                set_last_error("Vulkan device index " + std::to_string(device_index) +
                    " is out of range: " + std::to_string(device_count) + " Vulkan device(s) available.");
                return nullptr;
            }

            return vk_init_guarded(device_index);
#else
            set_last_error("The ggml-vulkan backend is not available in this build.");
            return nullptr;
#endif
        }

        set_last_error("Unknown GGML backend type requested.");
        return nullptr;
    }

    void initialize_backend()
    {
        clear_last_error();
        configure_ggml_logging();
        g_backend = create_backend_instance(g_backend_type);
        if (g_backend == nullptr)
            return;
        ggml_pool::ensure_initial_pool();
    }

    bool ensure_backend(int backend_type)
    {
        if (backend_type != BACKEND_TYPE_METAL &&
            backend_type != BACKEND_TYPE_CPU &&
            backend_type != BACKEND_TYPE_CUDA &&
            backend_type != BACKEND_TYPE_VULKAN)
        {
            set_last_error("Invalid GGML backend type.");
            return false;
        }

        if (g_backend_type == 0)
            g_backend_type = backend_type;
        else if (g_backend_type != backend_type)
        {
            set_last_error("A different GGML backend was already initialized in this process.");
            return false;
        }

        {
            // Once, exactly as std::call_once did -- including the part where an
            // initialize_backend that RETURNS having failed is not tried again, so a
            // machine with no usable device does not pay for the attempt on every op.
            // TSGgml_RecreateBackend is the only thing that puts this back.
            std::lock_guard<std::mutex> guard(g_backend_init_mutex);
            if (!g_backend_initialized)
            {
                initialize_backend();
                g_backend_initialized = true;
            }
        }
        return g_backend != nullptr;
    }

    bool ensure_backend()
    {
        const int backend_type = (g_backend_type == 0) ? BACKEND_TYPE_METAL : g_backend_type;
        return ensure_backend(backend_type);
    }

    bool can_initialize_backend(int backend_type)
    {
        // Lightweight availability check: report only compile-time support so we
        // don't spin up the actual GGML device (Metal MTLDevice / CUDA driver) at
        // process start — important when a non-GGML backend (MLX, direct CUDA) is
        // selected, otherwise the unrelated GGML init logs leak into that run.
        // Real init still happens lazily via ensure_backend when a GGML backend
        // is actually selected, and surfaces a clear error then if it fails.
        clear_last_error();
        if (backend_type == BACKEND_TYPE_CPU)
            return true;

        if (backend_type == BACKEND_TYPE_METAL)
        {
#if defined(TSG_GGML_USE_METAL)
            return true;
#else
            set_last_error("The ggml-metal backend is not available in this build.");
            return false;
#endif
        }

        if (backend_type == BACKEND_TYPE_CUDA)
        {
#if defined(GGML_USE_CUDA)
            return true;
#else
            set_last_error("The ggml-cuda backend is not available in this build.");
            return false;
#endif
        }

        if (backend_type == BACKEND_TYPE_VULKAN)
        {
#if defined(GGML_USE_VULKAN)
            return true;
#else
            set_last_error("The ggml-vulkan backend is not available in this build.");
            return false;
#endif
        }

        set_last_error("Invalid GGML backend type.");
        return false;
    }

    bool backend_supports_op(ggml_tensor* op)
    {
        return op != nullptr && g_backend != nullptr && ggml_backend_supports_op(g_backend, op);
    }

#if defined(TSG_GGML_USE_METAL)
    // ggml-metal encodes a graph on the calling thread's command buffer plus n extra ones (the backend starts with 1:
    // the caller encodes MAX(64, n_nodes/10) nodes and commits while a second thread encodes the rest). Not exported
    // by the backend interface; ggml-metal's own context function, ggml unchanged.
    void metal_set_extra_command_buffers(ggml_backend_t backend, int n)
    {
        if (backend != nullptr && ggml_backend_is_metal(backend))
            ggml_metal_set_n_cb(static_cast<ggml_metal_t>(backend->context), n);
    }
#endif

    // --- Size / layout queries ---

    std::size_t required_raw_bytes(const TensorView2DDesc& desc)
    {
        const std::int64_t max_offset =
            (static_cast<std::int64_t>(desc.dim0) - 1) * desc.stride0 +
            (static_cast<std::int64_t>(desc.dim1) - 1) * desc.stride1;
        return static_cast<std::size_t>((max_offset + 1) * sizeof(float));
    }

    std::size_t required_raw_bytes(const TensorView3DDesc& desc)
    {
        const std::int64_t max_offset =
            (static_cast<std::int64_t>(desc.dim0) - 1) * desc.stride0 +
            (static_cast<std::int64_t>(desc.dim1) - 1) * desc.stride1 +
            (static_cast<std::int64_t>(desc.dim2) - 1) * desc.stride2;
        return static_cast<std::size_t>((max_offset + 1) * sizeof(float));
    }

    std::size_t required_raw_bytes(const TensorView4DDesc& desc)
    {
        const std::int64_t max_offset =
            (static_cast<std::int64_t>(desc.ne0) - 1) +
            (static_cast<std::int64_t>(desc.ne1) - 1) * (desc.nb1 / static_cast<std::int64_t>(sizeof(float))) +
            (static_cast<std::int64_t>(desc.ne2) - 1) * (desc.nb2 / static_cast<std::int64_t>(sizeof(float))) +
            (static_cast<std::int64_t>(desc.ne3) - 1) * (desc.nb3 / static_cast<std::int64_t>(sizeof(float)));
        return static_cast<std::size_t>((max_offset + 1) * sizeof(float));
    }

    std::size_t logical_bytes(const TensorView2DDesc& desc)
    {
        return static_cast<std::size_t>(desc.dim0) * desc.dim1 * sizeof(float);
    }

    std::size_t logical_row_bytes(const TensorView2DDesc& desc)
    {
        return static_cast<std::size_t>(desc.dim1) * sizeof(float);
    }

    std::size_t logical_bytes(const TensorView3DDesc& desc)
    {
        return static_cast<std::size_t>(desc.dim0) * desc.dim1 * desc.dim2 * sizeof(float);
    }

    std::size_t logical_bytes(const TensorView4DDesc& desc)
    {
        return static_cast<std::size_t>(desc.ne0) * desc.ne1 * desc.ne2 * desc.ne3 * sizeof(float);
    }

    std::size_t raw_row_bytes(const TensorView2DDesc& desc)
    {
        TensorView2DDesc row_desc = desc;
        row_desc.dim0 = 1;
        return required_raw_bytes(row_desc);
    }

    TensorView2DDesc slice_rows_2d(const TensorView2DDesc& desc, int row_start, int row_count)
    {
        TensorView2DDesc slice = desc;
        slice.data = static_cast<char*>(desc.data) +
            static_cast<std::size_t>(row_start) *
            static_cast<std::size_t>(desc.stride0) *
            sizeof(float);
        slice.dim0 = row_count;
        slice.raw_bytes = static_cast<std::int64_t>(required_raw_bytes(slice));
        return slice;
    }

    int limit_rows_for_cuda_copy(int current_limit, const TensorView2DDesc& desc)
    {
        if (current_limit <= 0)
            return 0;
        const std::size_t per_row_bytes = std::max(logical_row_bytes(desc), raw_row_bytes(desc));
        if (per_row_bytes == 0 || per_row_bytes > k_ggml_cuda_max_copy_bytes)
            return 0;
        const int limit = static_cast<int>(k_ggml_cuda_max_copy_bytes / per_row_bytes);
        return std::min(current_limit, std::max(1, limit));
    }

    // --- Validation ---

    bool validate_desc(const TensorView2DDesc& desc, const char* name)
    {
        if (desc.data == nullptr)
        {
            set_last_error(std::string("Null pointer passed for ") + name + '.');
            return false;
        }
        if (desc.dim0 <= 0 || desc.dim1 <= 0)
        {
            set_last_error(std::string("Invalid tensor shape passed for ") + name + '.');
            return false;
        }
        if (desc.stride0 < 0 || desc.stride1 < 0)
        {
            set_last_error(std::string("Negative tensor strides are not supported for ") + name + '.');
            return false;
        }
        if (desc.raw_bytes <= 0 || (desc.raw_bytes % static_cast<std::int64_t>(sizeof(float))) != 0)
        {
            set_last_error(std::string("Invalid raw byte size passed for ") + name + '.');
            return false;
        }
        if (static_cast<std::size_t>(desc.raw_bytes) < required_raw_bytes(desc))
        {
            set_last_error(std::string("Raw byte span is too small for ") + name + '.');
            return false;
        }
        return true;
    }

    bool validate_desc(const TensorView3DDesc& desc, const char* name)
    {
        if (desc.data == nullptr)
        {
            set_last_error(std::string("Null pointer passed for ") + name + '.');
            return false;
        }
        if (desc.dim0 <= 0 || desc.dim1 <= 0 || desc.dim2 <= 0)
        {
            set_last_error(std::string("Invalid tensor shape passed for ") + name + '.');
            return false;
        }
        if (desc.stride0 < 0 || desc.stride1 < 0 || desc.stride2 < 0)
        {
            set_last_error(std::string("Negative tensor strides are not supported for ") + name + '.');
            return false;
        }
        if (desc.raw_bytes <= 0 || (desc.raw_bytes % static_cast<std::int64_t>(sizeof(float))) != 0)
        {
            set_last_error(std::string("Invalid raw byte size passed for ") + name + '.');
            return false;
        }
        if (static_cast<std::size_t>(desc.raw_bytes) < required_raw_bytes(desc))
        {
            set_last_error(std::string("Raw byte span is too small for ") + name + '.');
            return false;
        }
        return true;
    }

    bool validate_desc(const TensorView4DDesc& desc, const char* name)
    {
        if (desc.data == nullptr)
        {
            set_last_error(std::string("Null pointer passed for ") + name + '.');
            return false;
        }
        if (desc.ne0 <= 0 || desc.ne1 <= 0 || desc.ne2 <= 0 || desc.ne3 <= 0)
        {
            set_last_error(std::string("Invalid tensor shape passed for ") + name + '.');
            return false;
        }
        if (desc.nb1 <= 0 || desc.nb2 <= 0 || desc.nb3 <= 0)
        {
            set_last_error(std::string("Invalid tensor strides passed for ") + name + '.');
            return false;
        }
        if ((desc.nb1 % static_cast<std::int64_t>(sizeof(float))) != 0
            || (desc.nb2 % static_cast<std::int64_t>(sizeof(float))) != 0
            || (desc.nb3 % static_cast<std::int64_t>(sizeof(float))) != 0)
        {
            set_last_error(std::string("Tensor byte strides must be multiples of sizeof(float) for ") + name + '.');
            return false;
        }
        if (desc.raw_bytes <= 0 || (desc.raw_bytes % static_cast<std::int64_t>(sizeof(float))) != 0)
        {
            set_last_error(std::string("Invalid raw byte size passed for ") + name + '.');
            return false;
        }
        if (static_cast<std::size_t>(desc.raw_bytes) < required_raw_bytes(desc))
        {
            set_last_error(std::string("Raw byte span is too small for ") + name + '.');
            return false;
        }
        return true;
    }

    bool validate_desc(const ContiguousTensorDesc& desc, const char* name)
    {
        if (desc.data == nullptr)
        {
            set_last_error(std::string("Null pointer passed for ") + name + '.');
            return false;
        }
        if (desc.element_count <= 0)
        {
            set_last_error(std::string("Invalid element count passed for ") + name + '.');
            return false;
        }
        if (desc.element_type != TSG_DTYPE_F32 && desc.element_type != TSG_DTYPE_I32)
        {
            set_last_error(std::string("Unsupported contiguous tensor element type passed for ") + name + '.');
            return false;
        }
        return true;
    }

    bool read_i32_values(std::vector<std::int32_t>& output, const ContiguousTensorDesc& desc, const char* name)
    {
        output.resize(static_cast<std::size_t>(desc.element_count));
        if (desc.element_type == TSG_DTYPE_I32)
        {
            const std::int32_t* raw = static_cast<const std::int32_t*>(desc.data);
            std::copy(raw, raw + output.size(), output.begin());
            return true;
        }
        if (desc.element_type == TSG_DTYPE_F32)
        {
            const float* raw = static_cast<const float*>(desc.data);
            for (std::size_t i = 0; i < output.size(); ++i)
                output[i] = static_cast<std::int32_t>(raw[i]);
            return true;
        }
        set_last_error(std::string("Unsupported element type for ") + name + '.');
        return false;
    }

    // --- Layout queries ---

    bool can_map_standard_view(const TensorView2DDesc& desc)
    {
        return desc.stride1 == 1 &&
            is_non_overlapping_fast_to_slow<2>({ desc.dim1, desc.dim0 }, { desc.stride1, desc.stride0 });
    }

    bool can_map_standard_view(const TensorView3DDesc& desc)
    {
        return desc.stride2 == 1 &&
            is_non_overlapping_fast_to_slow<3>({ desc.dim2, desc.dim1, desc.dim0 }, { desc.stride2, desc.stride1, desc.stride0 });
    }

    bool can_map_standard_view(const TensorView4DDesc& desc)
    {
        const auto stride1 = static_cast<int>(desc.nb1 / static_cast<std::int64_t>(sizeof(float)));
        const auto stride2 = static_cast<int>(desc.nb2 / static_cast<std::int64_t>(sizeof(float)));
        const auto stride3 = static_cast<int>(desc.nb3 / static_cast<std::int64_t>(sizeof(float)));
        return is_non_overlapping_fast_to_slow<4>({ desc.ne0, desc.ne1, desc.ne2, desc.ne3 }, { 1, stride1, stride2, stride3 });
    }

    bool can_map_m2_direct(const TensorView2DDesc& desc)
    {
        return desc.stride0 == 1 &&
            desc.stride1 >= desc.dim0 &&
            is_non_overlapping_fast_to_slow<2>({ desc.dim0, desc.dim1 }, { desc.stride0, desc.stride1 });
    }

    bool can_map_m2_direct(const TensorView3DDesc& desc)
    {
        return desc.stride1 == 1 &&
            desc.stride2 >= desc.dim1 &&
            is_non_overlapping_fast_to_slow<3>({ desc.dim1, desc.dim2, desc.dim0 }, { desc.stride1, desc.stride2, desc.stride0 });
    }

    // --- Pointer / buffer utilities ---

    bool is_pointer_aligned(const void* ptr, std::size_t alignment)
    {
        return ptr != nullptr && (alignment <= 1 || (reinterpret_cast<std::uintptr_t>(ptr) % alignment) == 0);
    }

    std::size_t get_host_ptr_alignment(ggml_backend_t backend, ggml_backend_dev_t dev)
    {
        if (dev != nullptr)
        {
            if (ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev))
                return ggml_backend_buft_get_alignment(buft);
        }
        return 16384;
    }

#if defined(TSG_GGML_USE_METAL)
    namespace
    {
        constexpr std::size_t kCacheLine = 128;

        // ggml-metal's buffer type (the context) with another alignment: its buffers are ggml-metal's own.
        ggml_backend_buffer_type_t metal_type(ggml_backend_buffer_type_t t) { return static_cast<ggml_backend_buffer_type_t>(t->context); }
        ggml_backend_buffer_type_t whole_lines(ggml_backend_buffer_type_t metal)
        {
            static ggml_backend_buffer_type lines = [metal] {
                ggml_backend_buffer_type t = {};
                t.iface.get_name = [](ggml_backend_buffer_type_t t) { return ggml_backend_buft_name(metal_type(t)); };
                t.iface.alloc_buffer = [](ggml_backend_buffer_type_t t, std::size_t size) { return ggml_backend_buft_alloc_buffer(metal_type(t), size); };
                t.iface.get_alignment = [](ggml_backend_buffer_type_t) { return kCacheLine; };
                t.iface.get_max_size = [](ggml_backend_buffer_type_t t) { return ggml_backend_buft_get_max_size(metal_type(t)); };
                t.iface.get_alloc_size = [](ggml_backend_buffer_type_t t, const ggml_tensor* tensor) { return ggml_backend_buft_get_alloc_size(metal_type(t), tensor); };
                t.iface.is_host = [](ggml_backend_buffer_type_t t) { return ggml_backend_buft_is_host(metal_type(t)); };
                t.device = metal->device;
                t.context = metal;
                return t;
            }();
            return &lines;
        }
    }
#endif

    ggml_gallocr_t new_graph_allocator(ggml_backend_t backend)
    {
        ggml_backend_buffer_type_t type = ggml_backend_get_default_buffer_type(backend);
#if defined(TSG_GGML_USE_METAL)
        if (g_backend_type == BACKEND_TYPE_METAL && !ggml_backend_is_cpu(backend)) type = whole_lines(type);
#endif
        return ggml_gallocr_new(type);
    }

    DeviceStaticProps get_device_static_props(ggml_backend_dev_t dev)
    {
        static std::mutex s_mutex;
        static std::unordered_map<ggml_backend_dev_t, DeviceStaticProps> s_cache;
        std::lock_guard<std::mutex> lock(s_mutex);
        auto it = s_cache.find(dev);
        if (it != s_cache.end())
            return it->second;
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        DeviceStaticProps s{ props.type, props.caps.buffer_from_host_ptr };
        s_cache.emplace(dev, s);
        return s;
    }

    bool prefers_device_local_cache(ggml_backend_dev_t dev)
    {
        if (dev == nullptr)
            return false;
        // Upstream ggml's ggml_backend_dev_props has no `integrated` field (that was an
        // ollama-fork extension). On the backends we use the field was effectively always
        // 0 anyway -- the Metal backend reports type=GPU and never set it -- so the
        // discrete-GPU test reduces to "is this a GPU device".
        //
        // NOTE: This governs the binding policy for *read-write* tensors
        // (activations, KV cache). For those, even on unified-memory Metal we
        // keep the device-local + explicit upload/download path because the
        // zero-copy host-ptr path for read-write tensors is not exercised on
        // Metal (it relies on a lazy-sync model that the per-op activation
        // bindings here don't fully honour). Large *read-only weights* are
        // handled separately and ARE wrapped zero-copy on Metal -- see the
        // unified-memory weight branch in try_get_cacheable_tensor_buffer,
        // which is where the model-weight memory duplication is avoided.
        //
        // Integrated GPUs count as GPUs here. Upstream ggml now reports them as
        // GGML_BACKEND_DEVICE_TYPE_IGPU (ggml-vulkan for iGPUs behind e.g.
        // --gpu-device, ggml-cuda for Tegra). Excluding IGPU broke the preload
        // contract: TSGgml_PreloadQuantizedWeight early-returns success when
        // this predicate is false WITHOUT caching anything, the managed side
        // then releases the host weight copies, and the first forward's cache
        // miss dereferenced the opaque GCHandle cache key as if it were weight
        // bytes -> access violation on Intel iGPUs (their UMA device buffers
        // work exactly like discrete ones for our binding purposes).
        const enum ggml_backend_dev_type type = get_device_static_props(dev).type;
        return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }

    // Capability-only test: can this host pointer be wrapped as a device-visible
    // buffer at all (backend supports buffer_from_host_ptr and the pointer meets
    // the buffer-type alignment)? Unlike can_use_host_ptr_buffer this does NOT
    // consult prefers_device_local_cache, so it returns true on unified-memory
    // Metal. Used by the read-only-weight zero-copy path; read-write activation
    // bindings continue to gate on can_use_host_ptr_buffer.
    bool host_ptr_buffer_capable(ggml_backend_t backend, ggml_backend_dev_t dev, const void* ptr, std::size_t size)
    {
        if (dev == nullptr || ptr == nullptr || size == 0)
            return false;
        if (!get_device_static_props(dev).buffer_from_host_ptr)
            return false;
        const std::size_t alignment = get_host_ptr_alignment(backend, dev);
        return is_pointer_aligned(ptr, alignment);
    }

    bool can_use_host_ptr_buffer(ggml_backend_t backend, ggml_backend_dev_t dev, const void* ptr, std::size_t size)
    {
        if (prefers_device_local_cache(dev))
            return false;
        return host_ptr_buffer_capable(backend, dev, ptr, size);
    }

    // `bytes` of host memory as a buffer of the device, or null where it cannot be one. ggml-metal answers memory Metal does not
    // wrap (pages that are not mapped, or may not be read) with a buffer that has no context: its first use would follow the null
    // pointer, and so would its own free.
    static ggml_backend_buffer_t wrap_host_memory(ggml_backend_dev_t dev, void* data, std::size_t bytes)
    {
        ggml_backend_buffer_t buffer = ggml_backend_dev_buffer_from_host_ptr(dev, data, bytes, bytes);
#if defined(TSG_GGML_USE_METAL)
        if (buffer != nullptr && buffer->context == nullptr)
        {
            buffer->iface.free_buffer = nullptr;
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
#endif
        return buffer;
    }

    // Hint to the OS that the given file-backed mmap region is no longer
    // needed. Pairs with offloadable LRU eviction: once Metal's MTLBuffer
    // wrapper has been freed, calling MADV_DONTNEED tells the kernel it
    // may immediately reclaim those pages without waiting for memory
    // pressure. On the next access the pages page-fault back in from SSD.
    // The range is rounded outward to whole page boundaries; for our use
    // case (GGUF tensors aligned on 32-byte block boundaries in a file
    // mmap'd read-only) the rounding may overlap adjacent tensors, which
    // is fine — they're also file-backed and will page back in on next
    // touch. Safe on Apple Silicon (16 KB pages) and Linux.
    void advise_pages_dont_need(void* data, std::size_t bytes)
    {
#if defined(__APPLE__) || defined(__linux__)
        if (data == nullptr || bytes == 0)
            return;
        const long page_size = sysconf(_SC_PAGESIZE);
        if (page_size <= 0)
            return;
        const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(data);
        const std::uintptr_t aligned_addr = addr & ~(static_cast<std::uintptr_t>(page_size) - 1);
        const std::size_t prefix = static_cast<std::size_t>(addr - aligned_addr);
        const std::size_t total = bytes + prefix;
        const std::size_t mask = static_cast<std::size_t>(page_size) - 1;
        const std::size_t rounded = (total + mask) & ~mask;
        (void)madvise(reinterpret_cast<void*>(aligned_addr), rounded, MADV_DONTNEED);
#else
        (void)data;
        (void)bytes;
#endif
    }

    // --- The cached-buffer epoch ---
    //
    // A persisted graph (a captured CUDA graph above all) holds the device addresses of the cached copies it was bound
    // to. A graph cache that keeps graphs across calls registers those cache keys (PersistedBindings), and every path
    // below that frees or replaces the buffer of a registered key, or clears the caches wholesale, moves this epoch; the
    // cache then rebuilds instead of replaying over released memory. The DFlash inject did replay over released memory
    // on CUDA, after its per-op fallback replaced a copy its cached graphs were bound to. Frees of keys no persisted
    // graph holds (per-step activations, say) leave the epoch alone, so the caches do not rebuild every step.
    static std::atomic<std::uint64_t> g_cached_buffer_epoch{0};
    static std::mutex g_persisted_keys_mutex;
    static std::unordered_map<const void*, int> g_persisted_keys;

    std::uint64_t cached_buffer_epoch() { return g_cached_buffer_epoch.load(std::memory_order_acquire); }

    void note_cached_buffer_released(const void* key)
    {
        if (key != nullptr)
        {
            std::lock_guard<std::mutex> lock(g_persisted_keys_mutex);
            if (g_persisted_keys.find(key) == g_persisted_keys.end())
                return;
        }
        g_cached_buffer_epoch.fetch_add(1, std::memory_order_acq_rel);
    }

    void persisted_key_hold(const void* key)
    {
        if (key == nullptr) return;
        std::lock_guard<std::mutex> lock(g_persisted_keys_mutex);
        ++g_persisted_keys[key];
    }

    void persisted_key_drop(const void* key)
    {
        if (key == nullptr) return;
        std::lock_guard<std::mutex> lock(g_persisted_keys_mutex);
        auto it = g_persisted_keys.find(key);
        if (it != g_persisted_keys.end() && --it->second <= 0)
            g_persisted_keys.erase(it);
    }

    // --- Device-copy budget accounting (caller holds g_host_buffer_cache_mutex) ---

    static void device_copy_account_remove_locked(const CachedHostBuffer& entry)
    {
        if (entry.mode != CachedBufferMode::DeviceCopy)
            return;
        const std::int64_t sz = static_cast<std::int64_t>(entry.buffer_size);
        g_device_copy_resident_bytes = g_device_copy_resident_bytes >= sz
            ? g_device_copy_resident_bytes - sz : 0;
    }

    // --- Offloadable LRU helpers (caller holds g_host_buffer_cache_mutex) ---

    void offloadable_lru_remove_locked(void* key)
    {
        auto it = g_offloadable_lru_map.find(key);
        if (it == g_offloadable_lru_map.end())
            return;
        g_offloadable_lru.erase(it->second);
        g_offloadable_lru_map.erase(it);
    }

    void offloadable_lru_touch_locked(void* key)
    {
        auto it = g_offloadable_lru_map.find(key);
        if (it == g_offloadable_lru_map.end())
            return;
        g_offloadable_lru.erase(it->second);
        g_offloadable_lru.push_front(key);
        it->second = g_offloadable_lru.begin();
    }

    void offloadable_lru_insert_front_locked(void* key)
    {
        offloadable_lru_remove_locked(key);
        g_offloadable_lru.push_front(key);
        g_offloadable_lru_map[key] = g_offloadable_lru.begin();
    }

    // Drop an offloadable LRU entry: removes the cache entry, frees the
    // backend buffer wrapper (releasing Metal's claim on the underlying
    // host pages), and hints the OS that the pages can be reclaimed now.
    // Returns the number of bytes freed.
    std::size_t offloadable_evict_one_locked()
    {
        if (g_offloadable_lru.empty())
            return 0;
        void* key = g_offloadable_lru.back();
        g_offloadable_lru.pop_back();
        g_offloadable_lru_map.erase(key);

        auto cit = g_host_buffer_cache.find(key);
        if (cit == g_host_buffer_cache.end())
            return 0;
        std::size_t freed = cit->second.bytes;
        device_copy_account_remove_locked(cit->second);
        release_cached_buffer_locked(cit->second);
        g_host_buffer_cache.erase(cit);
        note_cached_buffer_released(key);
        advise_pages_dont_need(key, freed);
        if (g_offloadable_resident_bytes >= static_cast<std::int64_t>(freed))
            g_offloadable_resident_bytes -= static_cast<std::int64_t>(freed);
        else
            g_offloadable_resident_bytes = 0;
        return freed;
    }

    void offloadable_evict_to_budget_locked()
    {
        if (g_offloadable_budget <= 0)
            return;
        while (g_offloadable_resident_bytes > g_offloadable_budget && !g_offloadable_lru.empty())
        {
            if (offloadable_evict_one_locked() == 0)
                break;
        }
    }

    bool invalidate_cached_buffer(void* data)
    {
        if (data == nullptr)
            return false;

        // ggml-cpu's repacked copy (graphs bound to it keep theirs; the next graph repacks the new bytes).
        cpu_repack_forget(data);
        int4_groups_forget(data);
        int8_rot_forget(data);

        {
            std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
            auto it = g_preloaded_buffer_cache.find(data);
            if (it != g_preloaded_buffer_cache.end())
            {
                tsg::note_device_copy_freeing(it->second.buffer);
                ggml_backend_buffer_free(it->second.buffer);
                g_preloaded_buffer_cache.erase(it);
                note_cached_buffer_released(data);
                return true;
            }
        }

        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            if (it == g_host_buffer_cache.end())
                return false;
            offloadable_lru_remove_locked(data);
            if (g_offloadable_keys.count(data))
            {
                if (g_offloadable_resident_bytes >= static_cast<std::int64_t>(it->second.bytes))
                    g_offloadable_resident_bytes -= static_cast<std::int64_t>(it->second.bytes);
                else
                    g_offloadable_resident_bytes = 0;
            }
            device_copy_account_remove_locked(it->second);
            release_cached_buffer_locked(it->second);
            g_host_buffer_cache.erase(it);
        }
        note_cached_buffer_released(data);
        return true;
    }

    bool try_get_host_ptr_buffer(
        ggml_backend_t backend, ggml_backend_dev_t dev,
        void* data, std::size_t bytes, bool cacheable,
        ggml_backend_buffer_t& out_buffer,
        bool allow_unified_weight)
    {
        out_buffer = nullptr;
        const bool capable = allow_unified_weight
            ? host_ptr_buffer_capable(backend, dev, data, bytes)
            : can_use_host_ptr_buffer(backend, dev, data, bytes);
        if (!capable)
            return false;

        if (cacheable)
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            if (it != g_host_buffer_cache.end() &&
                it->second.bytes == bytes &&
                it->second.mode == CachedBufferMode::HostPtr)
            {
                out_buffer = it->second.buffer;
                if (g_offloadable_keys.count(data))
                    offloadable_lru_touch_locked(data);
                return true;
            }
        }

        out_buffer = wrap_host_memory(dev, data, bytes);
        if (out_buffer == nullptr)
            return false;

        if (cacheable)
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            g_host_buffer_cache[data] = {
                out_buffer, bytes,
                ggml_backend_buffer_get_size(out_buffer),
                CachedBufferMode::HostPtr
            };
            if (g_offloadable_keys.count(data))
            {
                offloadable_lru_insert_front_locked(data);
                g_offloadable_resident_bytes += static_cast<std::int64_t>(bytes);
                // Evict from the tail of the LRU; the just-inserted entry is
                // at the front and is safe (it's the one the caller will use
                // for the in-progress graph build). Eviction of other tail
                // entries frees their MTLBuffer wrappers; any kernel whose
                // graph computed earlier has already released the references
                // it captured at build time.
                offloadable_evict_to_budget_locked();
            }
        }

        return true;
    }

    bool try_get_cacheable_tensor_buffer(
        ggml_backend_t backend, ggml_backend_dev_t dev,
        ggml_tensor* tensor, void* data, std::size_t bytes,
        ggml_backend_buffer_t& out_buffer, void*& out_addr, bool& out_needs_upload,
        enum ggml_backend_buffer_usage usage)
    {
        out_buffer = nullptr;
        out_addr = nullptr;
        out_needs_upload = false;

        if (backend == nullptr || dev == nullptr || tensor == nullptr || data == nullptr || bytes == 0)
            return false;

        // Read-only model weights on a unified-memory backend (Metal on Apple
        // Silicon) are wrapped zero-copy around their host/mmap pointer rather
        // than copied into a device-local buffer. This is THE fix for model
        // weight memory blow-up: a 12 GB Q8_0 model otherwise pays ~12 GB of
        // dirty anonymous device copies ON TOP of the 12 GB GGUF mmap (~24 GB,
        // swapping on a 24 GB box). The weight bytes are read-only and the
        // GGUF mmap stays alive for the model's lifetime, so the wrap is safe.
        //
        // Restricted to USAGE_WEIGHTS: small read-write tensors (KV cache,
        // activations) are bound with USAGE_COMPUTE and keep the device-local
        // copy path, whose explicit upload/download is what the Metal kernels
        // here rely on for correctness.
        const bool unified_weight =
            usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            g_backend_type == BACKEND_TYPE_METAL &&
            host_ptr_buffer_capable(backend, dev, data, bytes);

        const bool use_device_copy = prefers_device_local_cache(dev) && !unified_weight;

        {
            std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
            auto it = g_preloaded_buffer_cache.find(data);
            if (it != g_preloaded_buffer_cache.end())
            {
                const std::size_t required_size = ggml_backend_buffer_get_alloc_size(it->second.buffer, tensor);
                if (it->second.bytes == bytes &&
                    required_size <= it->second.buffer_size)
                {
                    out_buffer = it->second.buffer;
                    out_addr = ggml_backend_buffer_get_base(out_buffer);
                    return true;
                }
                // A preloaded weight losing its device copy means every later use
                // re-uploads it — a silent multi-hundred-MB per-call cost on a big
                // LM head. Make it visible rather than merely slow.
                if (vram_log_enabled())
                {
                    std::fprintf(stderr,
                        "[TSVRAM] preloaded weight dropped: cached %zu B / buffer %zu B, requested %zu B, need %zu B\n",
                        it->second.bytes, it->second.buffer_size, bytes, required_size);
                    std::fflush(stderr);
                }
                tsg::note_device_copy_freeing(it->second.buffer);
                ggml_backend_buffer_free(it->second.buffer);
                g_preloaded_buffer_cache.erase(it);
                note_cached_buffer_released(data);
            }
        }

        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            if (it != g_host_buffer_cache.end())
            {
                const bool mode_matches =
                    (use_device_copy && it->second.mode == CachedBufferMode::DeviceCopy) ||
                    (!use_device_copy && it->second.mode == CachedBufferMode::HostPtr);
                const std::size_t required_size = ggml_backend_buffer_get_alloc_size(it->second.buffer, tensor);

                if (mode_matches &&
                    it->second.bytes == bytes &&
                    required_size <= it->second.buffer_size)
                {
                    out_buffer = it->second.buffer;
                    out_addr = use_device_copy ? cached_buffer_addr(it->second) : data;
                    return true;
                }
#if defined(TSG_GGML_USE_METAL)
                // As TSGgml_InvalidateHostBuffer: work queued on the copy may still run.
                if (g_backend_type == BACKEND_TYPE_METAL) host_read_barrier_for(data, it->second.bytes);
#endif
                device_copy_account_remove_locked(it->second);
                release_cached_buffer_locked(it->second);
                g_host_buffer_cache.erase(it);
                note_cached_buffer_released(data);
            }
        }

        if (use_device_copy)
        {
            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
            if (buft == nullptr)
                return false;
            const std::size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

            // Device-copy budget: refuse to create a NEW resident copy past the
            // budget so VRAM is never oversubscribed (the caller streams the
            // tensor through the per-graph upload path instead). Existing cache
            // hits returned above are unaffected.
            {
                std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
                if (g_device_copy_budget_bytes > 0 &&
                    g_device_copy_resident_bytes + static_cast<std::int64_t>(alloc_size) > g_device_copy_budget_bytes)
                {
                    return false;
                }
            }

            // CONTRACT: out_needs_upload == true means "this buffer has never been
            // written". The entry is published in g_host_buffer_cache below BEFORE
            // any bytes reach the device, and CachedHostBuffer carries no "was
            // filled" bit — a later cache HIT therefore reports needs_upload ==
            // false unconditionally. So a caller that takes this branch MUST upload
            // before it can abandon the graph it is building: bailing out in between
            // (a VRAM guard, a gallocr failure) leaves a hot entry backing
            // uninitialised device memory that every later graph accepts as valid,
            // and reads of it are silent — freshly mapped VRAM is zeros, so the model
            // computes to a plausible finite answer that is simply wrong. Bind sites
            // that can abandon a built graph (WanBind::bind in ggml_ops_wan.cpp)
            // therefore fill the tensor inline here rather than queueing it for a
            // later loop.
            out_buffer = ggml_backend_buft_alloc_buffer(buft, alloc_size);
            if (out_buffer == nullptr)
                return false;
            ggml_backend_buffer_set_usage(out_buffer, usage);
            out_addr = ggml_backend_buffer_get_base(out_buffer);
            out_needs_upload = true;

            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            g_host_buffer_cache[data] = {
                out_buffer, bytes,
                ggml_backend_buffer_get_size(out_buffer),
                CachedBufferMode::DeviceCopy
            };
            g_device_copy_resident_bytes += static_cast<std::int64_t>(ggml_backend_buffer_get_size(out_buffer));
            if (vram_log_enabled())
            {
                char tag[96];
                std::snprintf(tag, sizeof(tag), "devcopy(total=%.1fMB)",
                    g_device_copy_resident_bytes / (1024.0 * 1024.0));
                vram_log(tag, static_cast<std::int64_t>(ggml_backend_buffer_get_size(out_buffer)));
            }
            return true;
        }

        if (!try_get_host_ptr_buffer(backend, dev, data, bytes, true, out_buffer, unified_weight))
            return false;

        out_addr = data;
        return true;
    }

    // Mark a cached entry as having been through the backend's init_tensor, so
    // the next graph that binds the same weight can attach directly. Looks in
    // both caches because a weight can be in either (preloaded vs. bound on
    // first use); the flag rides along with the entry, so an eviction clears it.
    namespace
    {
        void mark_cached_buffer_initialized(void* data, ggml_backend_buffer_t buffer, std::size_t alloc_size)
        {
            {
                std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
                auto it = g_preloaded_buffer_cache.find(data);
                if (it != g_preloaded_buffer_cache.end() && it->second.buffer == buffer)
                {
                    it->second.initialized_alloc_size = alloc_size;
                    return;
                }
            }
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            if (it != g_host_buffer_cache.end() && it->second.buffer == buffer)
                it->second.initialized_alloc_size = alloc_size;
        }

        bool cached_buffer_is_initialized(void* data, ggml_backend_buffer_t buffer, std::size_t alloc_size)
        {
            {
                std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
                auto it = g_preloaded_buffer_cache.find(data);
                if (it != g_preloaded_buffer_cache.end() && it->second.buffer == buffer)
                    return it->second.initialized_alloc_size == alloc_size;
            }
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            return it != g_host_buffer_cache.end() && it->second.buffer == buffer
                && it->second.initialized_alloc_size == alloc_size;
        }
    }

    namespace
    {
        // Repeat bind: the weight is already resident, already initialised, and
        // the address it resolved to last time is recorded. Attaching is then two
        // assignments — which is what llama.cpp effectively does by binding its
        // weights once at load and never touching them again.
        //
        // This exists because the slow path is not slow for any one reason, it is
        // slow ~450 times: try_get_cacheable_tensor_buffer takes two mutexes and
        // asks the backend for an allocation size, then ggml_backend_tensor_alloc
        // runs the backend's init_tensor (a cudaMemset over the quant padding on
        // ggml-cuda). At ~17 us a weight that is 8 ms per prefill on a 30-layer
        // Gemma 4 — 13% of the call, and pure repetition.
        bool try_attach_bound_tensor(ggml_tensor* tensor, void* data, std::size_t bytes)
        {
            auto attach = [&](std::unordered_map<void*, CachedHostBuffer>& cache) {
                auto it = cache.find(data);
                if (it == cache.end() || it->second.bytes != bytes ||
                    it->second.bound_addr == nullptr || it->second.initialized_alloc_size == 0)
                    return false;
                tensor->buffer = it->second.buffer;
                tensor->data = it->second.bound_addr;
                return true;
            };
            {
                std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
                if (attach(g_preloaded_buffer_cache)) return true;
            }
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            return attach(g_host_buffer_cache);
        }

        void record_bound_addr(void* data, ggml_backend_buffer_t buffer, void* addr)
        {
            {
                std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
                auto it = g_preloaded_buffer_cache.find(data);
                if (it != g_preloaded_buffer_cache.end() && it->second.buffer == buffer)
                {
                    it->second.bound_addr = addr;
                    return;
                }
            }
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            if (it != g_host_buffer_cache.end() && it->second.buffer == buffer)
                it->second.bound_addr = addr;
        }
    }

    bool try_bind_cached_tensor(
        ggml_backend_t backend, ggml_backend_dev_t dev,
        ggml_tensor* tensor, void* data, std::size_t bytes, bool& out_needs_upload,
        enum ggml_backend_buffer_usage usage)
    {
        out_needs_upload = false;

        // The overwhelmingly common case: this weight was bound by an earlier
        // graph and nothing has evicted it since.
        if (try_attach_bound_tensor(tensor, data, bytes))
            return true;

        ggml_backend_buffer_t buf = nullptr;
        void* addr = nullptr;
        if (!try_get_cacheable_tensor_buffer(backend, dev, tensor, data, bytes, buf, addr, out_needs_upload, usage))
            return false;

        const std::size_t alloc_size = ggml_backend_buffer_get_alloc_size(buf, tensor);

        // Already initialised at this alloc size (the entry just had no recorded
        // address yet, e.g. it was created by the weight preload): attach without
        // running init_tensor again.
        if (!out_needs_upload && cached_buffer_is_initialized(data, buf, alloc_size))
        {
            tensor->buffer = buf;
            tensor->data = addr;
            record_bound_addr(data, buf, addr);
            return true;
        }

        if (ggml_backend_tensor_alloc(buf, tensor, addr) != GGML_STATUS_SUCCESS)
        {
            invalidate_cached_buffer(data);
            return false;
        }
        mark_cached_buffer_initialized(data, buf, alloc_size);
        // Only a bind that needed no upload is safe to short-circuit next time;
        // one that did needs the upload_list entry the caller builds from
        // out_needs_upload.
        if (!out_needs_upload)
            record_bound_addr(data, buf, addr);
        return true;
    }

    // --- Reusable compute buffer for per-graph intermediate tensors ---
    //
    // Per-layer Gemma4 prefill builds a fresh ggml graph each layer and used to
    // allocate a fresh Metal backend buffer for its intermediate activations on
    // every call. That allocation (ggml_backend_alloc_ctx_tensors -> Metal
    // newBufferWithLength of ~100-150 MB for a 512-token chunk) costs ~20 ms and
    // ran 42x per chunk, dominating prefill wall time. The buffer's contents are
    // fully overwritten by each graph_compute (every intermediate is produced
    // before it is consumed), and the per-layer host_read_barrier drains the
    // previous layer's GPU work before the next graph runs, so a single buffer
    // can be safely reused (re-packed via ggml_tallocr) across calls.
    //
    // Under tensor parallelism each rank drives its own backend, so the cached
    // buffer is per rank: a single shared slot would see the backend change on
    // every rank switch and free/realloc the buffer twice per layer.
    struct ReuseComputeSlot
    {
        std::mutex mutex;
        ggml_backend_buffer_t buf = nullptr;
        std::size_t size = 0;
        ggml_backend_t backend = nullptr;
    };
    static ReuseComputeSlot g_reuse_compute_slots[TSG_MAX_DEVICES];
#define g_reuse_compute_mutex   (g_reuse_compute_slots[::tsg::g_active_rank].mutex)
#define g_reuse_compute_buf     (g_reuse_compute_slots[::tsg::g_active_rank].buf)
#define g_reuse_compute_size    (g_reuse_compute_slots[::tsg::g_active_rank].size)
#define g_reuse_compute_backend (g_reuse_compute_slots[::tsg::g_active_rank].backend)

    // Persistent graph allocator for the large multi-token fused graphs (e.g. the
    // MTP MoE verify). Those used to ggml_gallocr_new()/ggml_gallocr_free() a
    // ~400 MB device buffer on EVERY call; on Metal that per-call alloc+free of a
    // large shared (vm_allocate) buffer fragments the device VM over hundreds of
    // verify steps until a contiguous allocation fails (OOM). A single gallocr
    // reused across calls grows its buffer once and keeps it, eliminating the
    // churn (and the per-call ~20 ms Metal allocation). Reset on backend swap.
    struct ReuseGallocrSlot
    {
        std::mutex mutex;
        ggml_gallocr_t gallocr = nullptr;
        ggml_backend_t backend = nullptr;
        std::size_t last_logged_size = 0;
    };
    static ReuseGallocrSlot g_reuse_gallocr_slots[TSG_MAX_DEVICES];
#define g_reuse_gallocr_mutex   (g_reuse_gallocr_slots[::tsg::g_active_rank].mutex)
#define g_reuse_gallocr         (g_reuse_gallocr_slots[::tsg::g_active_rank].gallocr)
#define g_reuse_gallocr_backend (g_reuse_gallocr_slots[::tsg::g_active_rank].backend)

    // A SECOND, independent set of slots for the MoE-offload streaming graphs.
    // Those are built and run *inside* a partially executed outer graph (the
    // host-MoE seam cuts the whole-model graph and evaluates the offloaded layer
    // between two slices), and ggml_gallocr_alloc_graph re-plans the allocator
    // it is handed for whatever graph it is given -- re-planning the outer
    // graph's allocator mid-pass moves the tensors that graph's remaining nodes
    // still point at. Symptom is not a wrong number but a hard
    // GGML_ASSERT(device >= 0 && device < info.device_count) once a relocated
    // tensor is read back through a stale buffer.
    static ReuseGallocrSlot g_moe_stream_gallocr_slots[TSG_MAX_DEVICES];

    bool alloc_graph_in_gallocr_slot(ggml_cgraph* graph, ReuseGallocrSlot* slots, const char* log_tag);

    void free_reuse_compute_buffer()
    {
        for (int r = 0; r < TSG_MAX_DEVICES; ++r)
        {
            auto& slot = g_reuse_compute_slots[r];
            std::lock_guard<std::mutex> lock(slot.mutex);
            if (slot.buf != nullptr)
            {
                ggml_backend_buffer_free(slot.buf);
                slot.buf = nullptr;
            }
            slot.size = 0;
            slot.backend = nullptr;
        }
    }

    void free_reuse_gallocr()
    {
        ReuseGallocrSlot* const all[] = { g_reuse_gallocr_slots, g_moe_stream_gallocr_slots };
        for (ReuseGallocrSlot* slots : all)
        {
            for (int r = 0; r < TSG_MAX_DEVICES; ++r)
            {
                auto& slot = slots[r];
                std::lock_guard<std::mutex> lock(slot.mutex);
                if (slot.gallocr != nullptr)
                {
                    ggml_gallocr_free(slot.gallocr);
                    slot.gallocr = nullptr;
                }
                slot.backend = nullptr;
                slot.last_logged_size = 0;
            }
        }
    }

    // Frees the MoE-offload streaming graphs' allocators (alloc_graph_moe_stream_gallocr) between steps, when a step or a
    // new request's slot needs their memory; the next streamed prompt span grows one again. Their arena holds a whole
    // layer's streamed expert stacks beside the span's intermediates (the stacks are graph outputs, never overlapped) and
    // outlived the prompt: Qwen4-35B-A3B UD-Q4_K_XL with 9 host-served layers on a 24 GB A5000 had 17 MB free after a
    // 16K-token prompt, and eight new requests' first decode step failed. Returns the bytes freed.
    long long release_moe_stream_gallocr()
    {
        long long bytes = 0;
        for (int r = 0; r < TSG_MAX_DEVICES; ++r)
        {
            auto& slot = g_moe_stream_gallocr_slots[r];
            std::lock_guard<std::mutex> lock(slot.mutex);
            if (slot.gallocr == nullptr) continue;
            bytes += static_cast<long long>(ggml_gallocr_get_buffer_size(slot.gallocr, 0));
            ggml_gallocr_free(slot.gallocr);
            slot.gallocr = nullptr;
            slot.backend = nullptr;
            slot.last_logged_size = 0;
        }
        return bytes;
    }

    // Allocate `graph`'s intermediates into a persistent, reused gallocr (grown on
    // demand). Returns false if the gallocr could not be created/allocated, in
    // which case the caller should fall back to its own gallocr or per-op path.
    // The caller must NOT free the gallocr; it lives for the backend's lifetime.
    bool alloc_graph_reuse_gallocr(ggml_cgraph* graph)
    {
        return alloc_graph_in_gallocr_slot(graph, g_reuse_gallocr_slots, "reuse-gallocr");
    }

    bool alloc_graph_moe_stream_gallocr(ggml_cgraph* graph)
    {
        // A refusal is counted (TSGgml_HostMoeSeamGuards [3]): the device's, or a test's (TSGgml_HostMoeInjectSeamFaults).
        if (host_moe_seam_fault(kSeamFaultStreamAlloc) || !alloc_graph_in_gallocr_slot(graph, g_moe_stream_gallocr_slots, "moe-stream-gallocr"))
        {
            host_moe_seam_count(3);
            return false;
        }
        return true;
    }

    bool plan_moe_stream_memory(ggml_cgraph* graph, MoeStreamMemoryPlan& plan)
    {
        plan = {};
        if (g_backend == nullptr || graph == nullptr) return false;
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU)
        {
            plan.reason = "no-accelerator";
            return false;
        }
        auto& slot = g_moe_stream_gallocr_slots[::tsg::g_active_rank];
        std::lock_guard<std::mutex> lock(slot.mutex);
        ggml_gallocr_t measure = new_graph_allocator(g_backend);
        if (measure == nullptr) return false;
        // A fresh measuring allocator is essential: reserve_n_size frees the
        // allocator's old buffer, and must not touch the reusable live buffer.
        ggml_gallocr_reserve_n_size(measure, graph, nullptr, nullptr, &plan.required);
        ggml_gallocr_free(measure);
        if (slot.backend == g_backend && slot.gallocr != nullptr)
            plan.reusable = ggml_gallocr_get_buffer_size(slot.gallocr, 0);
        std::size_t total = 0;
        ggml_backend_dev_memory(dev, &plan.free, &total);
        if (total == 0)
        {
            plan.reason = "memory-query-unavailable";
            return false;
        }
        // The measured graph includes complete expert stacks even when only
        // selected experts will be uploaded. ggml releases the old allocation
        // before growing it, so only the growth must fit currently free VRAM.
        // (Tests: a plan that finds no room, TSGgml_HostMoeInjectSeamFaults.)
        const bool fits = moe_stream_memory_fits(plan.required, plan.free, plan.reusable) && !host_moe_seam_fault(kSeamFaultStreamNoRoom);
        plan.reason = fits ? "fits" : "insufficient-headroom";
        return fits;
    }

    bool alloc_graph_in_gallocr_slot(ggml_cgraph* graph, ReuseGallocrSlot* slots, const char* log_tag)
    {
        if (g_backend == nullptr || graph == nullptr || slots == nullptr)
            return false;

        // Deliberately does NOT reorder for Metal here, even though this is the one
        // place that would cover every whole-model kernel at once. It measured
        // slower on Gemma 4; see optimize_graph_for_metal below for the numbers.
        ReuseGallocrSlot& slot = slots[::tsg::g_active_rank];
        std::lock_guard<std::mutex> lock(slot.mutex);
        if (slot.backend != g_backend)
        {
            // Backend swapped (model reload). The old backend freed its buffers on
            // teardown, so drop the stale handle rather than freeing through it.
            slot.gallocr = nullptr;
            slot.backend = g_backend;
        }
        if (slot.gallocr == nullptr)
        {
            slot.gallocr = new_graph_allocator(g_backend);
            if (slot.gallocr == nullptr)
                return false;
        }
        // ggml_gallocr_alloc_graph reuses the existing buffer when the new graph
        // fits and grows (reallocates) it only when a larger graph appears. The
        // growth frees the old buffer first (ggml_gallocr_reserve_n_impl), and on
        // Metal async an earlier op's queued download can still be reading it
        // (finalize_compute_with_download from a tensor this allocator placed), so
        // drain before handing the allocator a graph.
        host_read_barrier();
#if defined(TSG_GGML_USE_CUDA)
        // A one-shot graph builder graph that returned with its work queued in this memory (a kept-output stage), or a
        // hand-off copy still reading its kept output, lands first: the caller uploads its inputs into the memory next, through
        // a stream that work is not ordered with (ggml_backend_tensor_set). The per-op and fused paths share the memory too.
        if (slots == g_reuse_gallocr_slots && g_backend_type == BACKEND_TYPE_CUDA) ::tsg_cuda_oneshot_wait(g_backend);
#endif
#if defined(TSG_GGML_TEST_DIAGNOSTICS)
        if (ggml_gallocr_get_buffer_size(slot.gallocr, 0) != 0)
            test_note_cache_release();
#endif
        // Replan lifetimes/aliases for this graph while retaining the backing
        // buffer. alloc_graph alone can keep a larger previous graph's plan;
        // after a long->short request that changed CUDA routing-fusion alias
        // eligibility, changing normalization rounding and amplified MoE logits.
        // It also cannot infer every dependency change from node counts/sizes.
        bool ok = alloc_graph_with_current_plan(slot.gallocr, graph);
        if (!ok)
        {
            // A FAILED alloc leaves the allocator POISONED, and because this one
            // is persistent the poison outlives the call. ggml_gallocr_reserve_n
            // first re-plans node_allocs/leaf_allocs for the new (larger) graph
            // and frees the old buffer, and only then tries to allocate the new
            // one; on OOM it returns false with galloc->buffers[i] == NULL while
            // the plan still claims every tensor is placed.
            //
            // The next call is the trap: model graphs have a FIXED topology
            // (node/leaf counts depend on the layer stack, not the token count),
            // so a shorter prompt yields the same node count with no-larger
            // tensors -> ggml_gallocr_needs_realloc() returns false -> the
            // reserve is skipped -> ggml_gallocr_init_tensor() dereferences the
            // NULL buffer. That is the 0xC0000005 / SIGSEGV of issue #113: one
            // OOM on a long prompt crashed the process on the NEXT request.
            //
            // There is no ggml API to inspect or repair that state, so drop the
            // allocator; the next call builds a fresh one and re-reserves from
            // scratch. The failed reserve already freed the buffer this owned,
            // so nothing extra is lost by throwing away the bookkeeping.
            ggml_gallocr_free(slot.gallocr);
            slot.gallocr = nullptr;
            return false;
        }
        if (vram_log_enabled())
        {
            const std::size_t size = ggml_gallocr_get_buffer_size(slot.gallocr, 0);
            if (size != slot.last_logged_size)
            {
                slot.last_logged_size = size;
                vram_log(log_tag, static_cast<std::int64_t>(size));
            }
        }
        return true;
    }

    // Depth rather than a bool: a builder can hold the guard across a nested
    // allocation (the MoE-offload streaming graph is built inside one).
    static thread_local int g_graph_reorder_suppress_depth = 0;

    SuppressGraphReorder::SuppressGraphReorder(bool active)
        : active_(active)
    {
        if (active_)
            ++g_graph_reorder_suppress_depth;
    }

    SuppressGraphReorder::~SuppressGraphReorder()
    {
        if (active_)
            --g_graph_reorder_suppress_depth;
    }

    // Kept an explicit per-kernel call rather than folded into the shared allocator,
    // because the reorder is a per-architecture trade rather than a free win. Wiring
    // it in for everyone does raise concurrency exactly as advertised — gemma-4-E4B
    // pp512 went from 44 of 1061 nodes encoded concurrently to 127, past llama.cpp's
    // 120 — and still measured SLOWER, reproducibly, with the A/B order alternated so
    // thermal drift could not fake it:
    //
    //   gemma-4-E4B  pp512  2281 -> 2254 t/s   tg128  46.0 -> 44.8 tok/s
    //   Qwen3.5-9B   pp512  1280 -> 1305 t/s   tg128  31.4 -> 31.8 tok/s
    //   Qwen3.6-A3B  pp512  1740 -> 1802 t/s   tg128  77.5 -> 83.9 tok/s
    //
    // Removing barriers is not free: the reordered schedule interleaves ops that were
    // adjacent, widening the live set the caches have to hold. So each kernel opts in
    // where it measures faster, instead of Gemma 4 paying to buy Qwen3.6 its 8%.
    void optimize_graph_for_metal(ggml_context* ctx, ggml_cgraph* graph)
    {
#if defined(TSG_GGML_USE_METAL)
        // A/B escape hatch. TS_METAL_GRAPH_OPTIMIZE=0 restores the unreordered order
        // for isolating a regression to it.
        static const bool s_enabled = []() {
            const char* e = std::getenv("TS_METAL_GRAPH_OPTIMIZE");
            return !(e != nullptr && e[0] == '0');
        }();
        if (!s_enabled)
            return;

        // This graph will be executed as ordered slices; see SuppressGraphReorder.
        if (g_graph_reorder_suppress_depth > 0)
            return;
        // Direct tsg::compute_graph() calls do not run the backend
        // optimizer. Match ggml's scheduler path for Metal, where this hook
        // reorders alias-aware nodes and applies supported graph fusions.
        // This must run before gallocr/context allocation because reordering
        // after lifetime planning can invalidate the allocator's alias plan.
        if (g_backend_type == BACKEND_TYPE_METAL &&
            g_backend != nullptr &&
            graph != nullptr &&
            g_backend->iface.graph_optimize != nullptr)
        {
            tsg_optimize_graph_with_alloc_dependencies(g_backend, ctx, graph);
        }
#else
        (void) ctx;
        (void) graph;
#endif
    }

    bool alloc_ctx_tensors_reuse(ggml_context* ctx, ggml_cgraph* graph)
    {
        if (g_backend == nullptr || ctx == nullptr)
            return false;

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        if (buft == nullptr)
            return false;

        const bool reuse_attention = graph != nullptr && g_backend_type == BACKEND_TYPE_METAL;
        const std::size_t needed = reuse_attention ? 0 : ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        if (!reuse_attention && needed == 0)
            return true; // every tensor already has a buffer (all inputs pre-bound)

        const std::size_t max_size = ggml_backend_buft_get_max_size(buft);
        if (needed > max_size)
            return false; // would require splitting across buffers; caller falls back

        std::lock_guard<std::mutex> lock(g_reuse_compute_mutex);

        // A backend swap (model reload) invalidates the cached buffer. The old
        // backend already freed its buffers on teardown, so just drop the stale
        // handle rather than freeing through the dead backend.
        if (g_reuse_compute_backend != g_backend)
        {
            g_reuse_compute_buf = nullptr;
            g_reuse_compute_size = 0;
            g_reuse_compute_backend = g_backend;
        }

        // The optional graph-aware planner supplies its actual packed size to
        // this same retained-buffer policy. Ordinary tensors still have unique
        // slots, and only completed attention workspaces may share addresses.
        const auto acquire_buffer = [&](std::size_t required_bytes) -> ggml_backend_buffer_t
        {
            if (required_bytes > max_size)
                return nullptr;
            if (g_reuse_compute_buf == nullptr || g_reuse_compute_size < required_bytes)
            {
                // Grow with slack rounded up to a 64 MiB boundary. The graph's
                // intermediate footprint creeps up by sub-MB amounts every decode step
                // (the attention scratch scales with the growing context), so allocating
                // exactly `required_bytes` reallocates the buffer on EVERY step. On Metal each
                // realloc frees+allocs a multi-hundred-MB shared (vm_allocate) buffer;
                // doing that hundreds of times fragments the device VM until a large
                // contiguous allocation (e.g. the MTP verify graph) can no longer be
                // satisfied -> kIOGPUCommandBufferCallbackErrorOutOfMemory even though
                // total free bytes remain. Rounding to 64 MiB makes the buffer grow in
                // rare, big steps and be reused unchanged across thousands of decodes.
                std::size_t alloc_size = required_bytes;
                const std::size_t slab = static_cast<std::size_t>(64) * 1024 * 1024;
                alloc_size = ((alloc_size + slab - 1) / slab) * slab;
                if (alloc_size > max_size) alloc_size = max_size; // never exceed a single buffer
                if (alloc_size < required_bytes) alloc_size = required_bytes;
                if (g_reuse_compute_buf != nullptr)
                {
                    // On Metal async an earlier op's queued download can still be
                    // reading a result it left in this buffer.
                    host_read_barrier();
                    test_note_cache_release();
                    ggml_backend_buffer_free(g_reuse_compute_buf);
                }
                g_reuse_compute_buf = ggml_backend_buft_alloc_buffer(buft, alloc_size);
                if (g_reuse_compute_buf == nullptr)
                {
                    g_reuse_compute_size = 0;
                    return nullptr;
                }
                g_reuse_compute_size = alloc_size;
                ggml_backend_buffer_set_usage(g_reuse_compute_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (vram_log_enabled())
                    vram_log("reuse-compute-buf(grew)", static_cast<std::int64_t>(alloc_size));
            }
            return g_reuse_compute_buf;
        };
        if (reuse_attention)
            return alloc_ctx_tensors_with_attention_reuse(ctx, graph, g_backend, acquire_buffer) != nullptr;
        if (acquire_buffer(needed) == nullptr)
            return false;

        // Re-pack this graph's unallocated tensors into the cached buffer. Mirrors
        // ggml-alloc.c's alloc_tensor_range exactly (the size query above used the
        // identical iteration, so everything fits a single buffer here).
        ggml_tallocr tallocr = ggml_tallocr_new(g_reuse_compute_buf);
        for (ggml_tensor* t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t))
        {
            ggml_status status = GGML_STATUS_SUCCESS;
            if (t->data == nullptr)
            {
                if (t->view_src == nullptr)
                    status = ggml_tallocr_alloc(&tallocr, t);
                else if (t->buffer == nullptr)
                    status = ggml_backend_view_init(t);
            }
            else if (t->view_src != nullptr && t->buffer == nullptr)
            {
                status = ggml_backend_view_init(t);
            }
            if (status != GGML_STATUS_SUCCESS)
                return false;
        }
        return true;
    }

    // A download into host pages that were never touched (holder buffers built
    // device-authoritative) runs at page-fault speed: the driver's staging copy
    // faults every 4 KiB page from one thread, ~1-2 GB/s. Faulting the destination
    // from several threads first measured 704 MB in 500 ms -> 113 ms on an RTX 5090
    // host. Each page is faulted by a write that changes nothing (an atomic OR of 0):
    // the kernel serves those from many threads side by side, where MADV_POPULATE_WRITE,
    // as before, took 0.80 s a GiB against 0.22 (4 KiB pages, 16 threads, best of 5, an
    // EPYC 7443 container on Linux 6.8). Huge pages stay the host pool's opt-in
    // (TS_GGML_HOST_HUGEPAGES=1).
    void prefault_host_ranges(void* base, const std::int64_t* offsets, const std::int64_t* lengths, int count)
    {
#if defined(__linux__)
        constexpr std::int64_t kMinBytes = 4ll << 20;
        constexpr std::int64_t kPerThread = 2ll << 20;
        constexpr std::int64_t kPage = 4096;
        std::int64_t total = 0;
        for (int i = 0; i < count; i++)
            total += std::max<std::int64_t>(0, lengths[i]);
        if (base == nullptr || total < kMinBytes)
            return;
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency() / 2);
        const int threads = static_cast<int>(std::min<std::int64_t>({16, hw, total / kPerThread}));
        if (threads < 2)
            return;
        auto touch = [&](std::int64_t begin, std::int64_t end) {
            // Map the [begin, end) share of the concatenated ranges back to addresses.
            std::int64_t pos = 0;
            for (int i = 0; i < count && pos < end; i++)
            {
                const std::int64_t len = std::max<std::int64_t>(0, lengths[i]);
                const std::int64_t lo = std::max(begin, pos), hi = std::min(end, pos + len);
                if (lo < hi)
                {
                    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(static_cast<char*>(base) + offsets[i] + (lo - pos));
                    const std::uintptr_t b = a + static_cast<std::uintptr_t>(hi - lo);
                    for (std::uintptr_t q = a; q < b; q = (q & ~static_cast<std::uintptr_t>(kPage - 1)) + kPage)
                    {
#if defined(__x86_64__)
                        // (Written out: a compiler may turn an atomic OR of 0 into a load, which faults no page in for writing.)
                        __asm__ __volatile__("lock; orb $0, (%0)" : : "r"(q) : "memory", "cc");
#else
                        __atomic_fetch_or(reinterpret_cast<unsigned char*>(q), static_cast<unsigned char>(0), __ATOMIC_RELAXED);
#endif
                    }
                }
                pos += len;
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(static_cast<std::size_t>(threads - 1));
        for (int t = 1; t < threads; t++)
            pool.emplace_back(touch, total * t / threads, total * (t + 1) / threads);
        touch(0, total / threads);
        for (auto& th : pool)
            th.join();
#else
        (void)base; (void)offsets; (void)lengths; (void)count;
#endif
    }

    bool sync_cached_buffer_to_host(void* data, std::size_t bytes)
    {
        if (data == nullptr || bytes == 0)
            return true;

        ggml_backend_buffer_t buffer = nullptr;
        std::size_t buffer_offset = 0;
        CachedBufferMode mode = CachedBufferMode::HostPtr;
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(data);
            if (it == g_host_buffer_cache.end())
                return true;
            // Size mismatch means the C# pool recycled this host pointer for a
            // larger tensor (typical: KV-cache resize). The cached Metal buffer
            // belongs to the previous, smaller occupant — its contents are
            // stale relative to the new tensor's host memory, so syncing it
            // back would corrupt freshly-initialized data. Treat it as
            // "nothing to sync"; try_get_cacheable_tensor_buffer rebuilds the
            // binding when the next kernel uses this address.
            //
            // We do not eagerly ggml_backend_buffer_free the stale buffer here:
            // pending Metal command buffers may still hold references under
            // async compute, and freeing would race with their completion.
            // try_get_cacheable_tensor_buffer evicts on demand (after the size
            // check there) when it next encounters this address.
            if (bytes > it->second.bytes)
                return true;
            buffer = it->second.buffer;
            buffer_offset = it->second.offset;
            mode = it->second.mode;
        }

        if (mode != CachedBufferMode::DeviceCopy || buffer == nullptr)
            return true;

        PooledContextHandle context;
        if (!context.init(64 * 1024))
            return false;

        ggml_tensor* tensor = ggml_new_tensor_1d(context.value, GGML_TYPE_I8, static_cast<std::int64_t>(bytes));
        if (tensor == nullptr)
            return false;

        void* addr = ggml_backend_buffer_get_base(buffer);
        if (addr != nullptr)
            addr = static_cast<char*>(addr) + buffer_offset;
        if (addr == nullptr)
            return false;

        ggml_status status = ggml_backend_tensor_alloc(buffer, tensor, addr);
        if (status != GGML_STATUS_SUCCESS)
            return false;

        const std::int64_t zero = 0, length = static_cast<std::int64_t>(bytes);
        prefault_host_ranges(data, &zero, &length, 1);
        ggml_backend_tensor_get(tensor, data, 0, bytes);
        tsg::sync_backend(g_backend);
        return true;
    }

    // --- Tensor binding creation ---

    TensorBinding create_standard_binding(ggml_context* ctx, const TensorView2DDesc& desc)
    {
        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, desc.raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        ggml_tensor* view = ggml_view_2d(ctx, base, desc.dim1, desc.dim0, static_cast<std::size_t>(desc.stride0) * sizeof(float), 0);
        return { base, view, static_cast<std::size_t>(desc.raw_bytes) };
    }

    TensorBinding create_standard_binding(ggml_context* ctx, const TensorView3DDesc& desc)
    {
        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, desc.raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        ggml_tensor* view = ggml_view_3d(ctx, base, desc.dim2, desc.dim1, desc.dim0,
            static_cast<std::size_t>(desc.stride1) * sizeof(float),
            static_cast<std::size_t>(desc.stride0) * sizeof(float), 0);
        return { base, view, static_cast<std::size_t>(desc.raw_bytes) };
    }

    TensorBinding create_standard_binding(ggml_context* ctx, const TensorView4DDesc& desc)
    {
        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, desc.raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        ggml_tensor* view = ggml_view_4d(ctx, base, desc.ne0, desc.ne1, desc.ne2, desc.ne3,
            static_cast<std::size_t>(desc.nb1),
            static_cast<std::size_t>(desc.nb2),
            static_cast<std::size_t>(desc.nb3), 0);
        return { base, view, static_cast<std::size_t>(desc.raw_bytes) };
    }

    TensorBinding create_direct_m2_binding(ggml_context* ctx, const TensorView2DDesc& desc)
    {
        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, desc.raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        ggml_tensor* view = ggml_view_2d(ctx, base, desc.dim0, desc.dim1, static_cast<std::size_t>(desc.stride1) * sizeof(float), 0);
        return { base, view, static_cast<std::size_t>(desc.raw_bytes) };
    }

    TensorBinding create_direct_m2_binding(ggml_context* ctx, const TensorView3DDesc& desc)
    {
        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, desc.raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        ggml_tensor* view = ggml_view_3d(ctx, base, desc.dim1, desc.dim2, desc.dim0,
            static_cast<std::size_t>(desc.stride2) * sizeof(float),
            static_cast<std::size_t>(desc.stride0) * sizeof(float), 0);
        return { base, view, static_cast<std::size_t>(desc.raw_bytes) };
    }

    std::vector<float> pack_m2(const TensorView2DDesc& desc)
    {
        const float* data = static_cast<const float*>(desc.data);
        std::vector<float> packed(static_cast<std::size_t>(desc.dim0) * desc.dim1);
        for (int row = 0; row < desc.dim0; ++row)
            for (int col = 0; col < desc.dim1; ++col)
                packed[(static_cast<std::size_t>(col) * desc.dim0) + row] =
                    data[(static_cast<std::size_t>(row) * desc.stride0) + (static_cast<std::size_t>(col) * desc.stride1)];
        return packed;
    }

    std::vector<float> pack_m2(const TensorView3DDesc& desc)
    {
        const float* data = static_cast<const float*>(desc.data);
        std::vector<float> packed(static_cast<std::size_t>(desc.dim0) * desc.dim1 * desc.dim2);
        for (int batch = 0; batch < desc.dim0; ++batch)
            for (int row = 0; row < desc.dim1; ++row)
                for (int col = 0; col < desc.dim2; ++col)
                    packed[((static_cast<std::size_t>(batch) * desc.dim2 + col) * desc.dim1) + row] =
                        data[(static_cast<std::size_t>(batch) * desc.stride0) +
                             (static_cast<std::size_t>(row) * desc.stride1) +
                             (static_cast<std::size_t>(col) * desc.stride2)];
        return packed;
    }

    std::vector<float> pack_standard(const TensorView2DDesc& desc)
    {
        const float* data = static_cast<const float*>(desc.data);
        std::vector<float> packed(static_cast<std::size_t>(desc.dim0) * desc.dim1);
        for (int row = 0; row < desc.dim0; ++row)
            for (int col = 0; col < desc.dim1; ++col)
                packed[(static_cast<std::size_t>(row) * desc.dim1) + col] =
                    data[(static_cast<std::size_t>(row) * desc.stride0) + (static_cast<std::size_t>(col) * desc.stride1)];
        return packed;
    }

    std::vector<float> pack_standard(const TensorView3DDesc& desc)
    {
        const float* data = static_cast<const float*>(desc.data);
        std::vector<float> packed(static_cast<std::size_t>(desc.dim0) * desc.dim1 * desc.dim2);
        for (int batch = 0; batch < desc.dim0; ++batch)
            for (int row = 0; row < desc.dim1; ++row)
                for (int col = 0; col < desc.dim2; ++col)
                    packed[((static_cast<std::size_t>(batch) * desc.dim1 + row) * desc.dim2) + col] =
                        data[(static_cast<std::size_t>(batch) * desc.stride0) +
                             (static_cast<std::size_t>(row) * desc.stride1) +
                             (static_cast<std::size_t>(col) * desc.stride2)];
        return packed;
    }

    TensorBinding create_packed_m2_binding(ggml_context* ctx, const TensorView2DDesc& desc, std::vector<float>& packed)
    {
        packed = pack_m2(desc);
        ggml_tensor* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, desc.dim0, desc.dim1);
        return { tensor, tensor, packed.size() * sizeof(float) };
    }

    TensorBinding create_packed_m2_binding(ggml_context* ctx, const TensorView3DDesc& desc, std::vector<float>& packed)
    {
        packed = pack_m2(desc);
        ggml_tensor* tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, desc.dim1, desc.dim2, desc.dim0);
        return { tensor, tensor, packed.size() * sizeof(float) };
    }

    TensorBinding create_packed_standard_binding(ggml_context* ctx, const TensorView2DDesc& desc, std::vector<float>& packed)
    {
        packed = pack_standard(desc);
        ggml_tensor* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, desc.dim1, desc.dim0);
        return { tensor, tensor, packed.size() * sizeof(float) };
    }

    TensorBinding create_packed_standard_binding(ggml_context* ctx, const TensorView3DDesc& desc, std::vector<float>& packed)
    {
        packed = pack_standard(desc);
        ggml_tensor* tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, desc.dim2, desc.dim1, desc.dim0);
        return { tensor, tensor, packed.size() * sizeof(float) };
    }

    // --- Quantized-weight cache keys ---
    //
    // A preloaded quantized weight is identified to the bridge by its *cache
    // key*, not by its host pointer: once C# has pinned the weight it hands us
    // an opaque GCHandle so the device copy survives the host buffer being
    // released. Every lookup path is keyed on it.
    //
    // The hazard is the miss path. If a lookup ever fails — the entry was
    // evicted, or the buffer was rebuilt at a different size — the caller falls
    // back to "upload the weight from `data`", and `data` is the GCHandle. That
    // dereferences an address that is not weight memory and segfaults inside
    // cudaMemcpyAsync.
    //
    // So record what each key actually stands for at preload time and resolve
    // it back before any upload. Registration is the only thing that makes an
    // upload from a key safe, and it makes the miss path merely slow (a
    // re-upload) instead of fatal.
    //
    // For a weight under 4 KiB the miss path is the ONLY path: the binders
    // consult the device caches only from 4096 bytes up (their
    // `raw_bytes >= 4096` gates), so such a weight is uploaded from its key on
    // every call. The managed side releases the host bytes as soon as the
    // preload returns (freed, or the GGUF unmapped), and resolving the key to
    // them read released memory: an access violation in addmm_quant on a
    // Q8_0 [64 x 32] projection (2176 bytes). Those keys resolve to a private
    // copy made here instead; they are small by definition.
    constexpr std::size_t k_uncached_weight_bytes = 4096;

    std::mutex g_cache_key_mutex;
    std::unordered_map<const void*, const void*> g_cache_key_host_data;
    std::unordered_map<const void*, std::unique_ptr<std::uint8_t[]>> g_cache_key_copies;

    void register_cache_key(const void* cache_key, const void* host_data, std::size_t bytes)
    {
        if (cache_key == nullptr || host_data == nullptr || cache_key == host_data)
            return;
        std::unique_ptr<std::uint8_t[]> copy;
        if (bytes < k_uncached_weight_bytes)
        {
            copy.reset(new std::uint8_t[bytes]);
            std::memcpy(copy.get(), host_data, bytes);
            host_data = copy.get();
        }
        std::lock_guard<std::mutex> lock(g_cache_key_mutex);
        g_cache_key_host_data[cache_key] = host_data;
        if (copy)
            g_cache_key_copies[cache_key] = std::move(copy);
        else
            g_cache_key_copies.erase(cache_key);
    }

    void forget_cache_keys()
    {
        std::lock_guard<std::mutex> lock(g_cache_key_mutex);
        g_cache_key_host_data.clear();
        g_cache_key_copies.clear();
    }

    // The opaque cache keys of one owner's preloaded weights: those in `keys`, and those whose host bytes lie inside
    // `ranges`. Appends them to `out` (their device copies are keyed by them) and forgets them.
    void forget_cache_keys_of(const HostRanges& ranges, const std::unordered_set<const void*>& keys, std::vector<void*>& out)
    {
        std::lock_guard<std::mutex> lock(g_cache_key_mutex);
        for (auto it = g_cache_key_host_data.begin(); it != g_cache_key_host_data.end();)
        {
            const bool owned = keys.count(it->first) != 0 || ranges.contains(it->first)
                || (g_cache_key_copies.count(it->first) == 0 && ranges.contains(it->second));
            if (!owned) { ++it; continue; }
            out.push_back(const_cast<void*>(it->first));
            g_cache_key_copies.erase(it->first);
            it = g_cache_key_host_data.erase(it);
        }
    }

    // Number of uploads that had to be redirected — i.e. preloaded weights whose
    // device copy was not found. Each one is a silent re-upload of a whole
    // weight, so a non-zero count is a performance signal as well as the thing
    // that used to be a crash. Reported under TS_GGML_LOG_VRAM=1. A weight under
    // 4 KiB is not counted: it has no device copy to find, and its upload from
    // the private copy is the designed path.
    std::atomic<std::int64_t> g_cache_key_redirects{0};

    const void* resolve_upload_source(const void* data)
    {
        {
            std::lock_guard<std::mutex> lock(g_cache_key_mutex);
            // Fast path: nothing registered (no preloads yet, CPU backend, ...).
            if (g_cache_key_host_data.empty())
                return data;
            auto it = g_cache_key_host_data.find(data);
            if (it == g_cache_key_host_data.end())
                return data;
            if (g_cache_key_copies.find(data) != g_cache_key_copies.end())
                return it->second;
            data = it->second;
        }

        const std::int64_t n = g_cache_key_redirects.fetch_add(1) + 1;
        if (vram_log_enabled() && (n == 1 || (n % 1000) == 0))
        {
            std::fprintf(stderr,
                "[TSVRAM] quantized weight upload fell back to host bytes (%lld so far) — "
                "its preloaded device copy was not found\n", static_cast<long long>(n));
            std::fflush(stderr);
        }
        return data;
    }

    void upload_binding(const TensorBinding& binding, const void* data, std::size_t size)
    {
        // A quantized weight arrives here as its cache key when its device copy
        // was expected to be resident; map it back to the real bytes.
        data = resolve_upload_source(data);

        // Async mode safety: ggml_backend_tensor_set on a shared (host-mapped)
        // backend buffer is a CPU memcpy. If the source `data` is host memory that
        // a previously-committed-but-not-yet-completed Metal command buffer is
        // still writing to (e.g. the output of a prior zero-copy op), the memcpy
        // races with the GPU write and reads partial data.
        //
        // Draining pending work here is conservative — it converts every upload
        // into a sync point. Ops that bind their inputs zero-copy don't reach
        // this path, so they still chain freely; only ops that actually copy
        // host data into a backend buffer pay the sync. For prefill on Metal the
        // common path (matmul / addmm_quant / elementwise ops) is zero-copy, so
        // this is rarely hit in steady state.
        host_read_barrier();
        ggml_backend_tensor_set(binding.storage, data, 0, size);
    }

    // --- Zero-copy host-pointer bindings ---

    bool create_binding_from_host_ptr_2d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView2DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer)
    {
        std::size_t raw_bytes = static_cast<std::size_t>(desc.raw_bytes);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!can_use_host_ptr_buffer(backend, dev, desc.data, raw_bytes)) return false;
        out_buffer = wrap_host_memory(dev, desc.data, raw_bytes);
        if (out_buffer == nullptr) return false;

        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        if (base == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_status st = ggml_backend_tensor_alloc(out_buffer, base, const_cast<void*>(desc.data));
        if (st != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_tensor* view = ggml_view_2d(ctx, base, desc.dim1, desc.dim0, static_cast<std::size_t>(desc.stride0) * sizeof(float), 0);
        if (view == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        out_binding = { base, view, raw_bytes };
        return true;
    }

    bool create_binding_from_host_ptr_direct_m2_2d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView2DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer)
    {
        std::size_t raw_bytes = static_cast<std::size_t>(desc.raw_bytes);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!can_use_host_ptr_buffer(backend, dev, desc.data, raw_bytes)) return false;
        out_buffer = wrap_host_memory(dev, desc.data, raw_bytes);
        if (out_buffer == nullptr) return false;

        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        if (base == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_status st = ggml_backend_tensor_alloc(out_buffer, base, const_cast<void*>(desc.data));
        if (st != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_tensor* view = ggml_view_2d(ctx, base, desc.dim0, desc.dim1, static_cast<std::size_t>(desc.stride1) * sizeof(float), 0);
        if (view == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        out_binding = { base, view, raw_bytes };
        return true;
    }

    bool create_binding_from_host_ptr_3d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView3DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer)
    {
        std::size_t raw_bytes = static_cast<std::size_t>(desc.raw_bytes);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!can_use_host_ptr_buffer(backend, dev, desc.data, raw_bytes)) return false;
        out_buffer = wrap_host_memory(dev, desc.data, raw_bytes);
        if (out_buffer == nullptr) return false;

        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        if (base == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_status st = ggml_backend_tensor_alloc(out_buffer, base, const_cast<void*>(desc.data));
        if (st != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_tensor* view = ggml_view_3d(ctx, base, desc.dim2, desc.dim1, desc.dim0,
            static_cast<std::size_t>(desc.stride1) * sizeof(float),
            static_cast<std::size_t>(desc.stride0) * sizeof(float), 0);
        if (view == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        out_binding = { base, view, raw_bytes };
        return true;
    }

    bool create_binding_from_host_ptr_direct_m2_3d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView3DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer)
    {
        std::size_t raw_bytes = static_cast<std::size_t>(desc.raw_bytes);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!can_use_host_ptr_buffer(backend, dev, desc.data, raw_bytes)) return false;
        out_buffer = wrap_host_memory(dev, desc.data, raw_bytes);
        if (out_buffer == nullptr) return false;

        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        if (base == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_status st = ggml_backend_tensor_alloc(out_buffer, base, const_cast<void*>(desc.data));
        if (st != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_tensor* view = ggml_view_3d(ctx, base, desc.dim1, desc.dim2, desc.dim0,
            static_cast<std::size_t>(desc.stride2) * sizeof(float),
            static_cast<std::size_t>(desc.stride0) * sizeof(float), 0);
        if (view == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        out_binding = { base, view, raw_bytes };
        return true;
    }

    bool create_binding_from_host_ptr_4d(
        ggml_context* ctx, ggml_backend_t backend, const TensorView4DDesc& desc,
        TensorBinding& out_binding, ggml_backend_buffer_t& out_buffer)
    {
        std::size_t raw_bytes = static_cast<std::size_t>(desc.raw_bytes);
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (!can_use_host_ptr_buffer(backend, dev, desc.data, raw_bytes)) return false;
        out_buffer = wrap_host_memory(dev, desc.data, raw_bytes);
        if (out_buffer == nullptr) return false;

        ggml_tensor* base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, raw_bytes / static_cast<std::int64_t>(sizeof(float)));
        if (base == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_status st = ggml_backend_tensor_alloc(out_buffer, base, const_cast<void*>(desc.data));
        if (st != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        ggml_tensor* view = ggml_view_4d(ctx, base, desc.ne0, desc.ne1, desc.ne2, desc.ne3,
            static_cast<std::size_t>(desc.nb1),
            static_cast<std::size_t>(desc.nb2),
            static_cast<std::size_t>(desc.nb3), 0);
        if (view == nullptr) { ggml_backend_buffer_free(out_buffer); out_buffer = nullptr; return false; }

        out_binding = { base, view, raw_bytes };
        return true;
    }

    // --- Tensor reshape helpers ---

    // --- Op-code dispatch helpers ---

    ggml_tensor* make_unary_tensor(ggml_context* ctx, UnaryOpCode op, ggml_tensor* src)
    {
        switch (op)
        {
        case UnaryOpCode::Neg:     return ggml_neg(ctx, src);
        case UnaryOpCode::Exp:     return ggml_exp(ctx, src);
        case UnaryOpCode::Log:     return ggml_log(ctx, src);
        case UnaryOpCode::Sqrt:    return ggml_sqrt(ctx, src);
        case UnaryOpCode::Relu:    return ggml_relu(ctx, src);
        case UnaryOpCode::Sigmoid: return ggml_sigmoid(ctx, src);
        case UnaryOpCode::Tanh:    return ggml_tanh(ctx, src);
        case UnaryOpCode::SiLU:    return ggml_silu(ctx, src);
        case UnaryOpCode::Step:    return ggml_step(ctx, src);
        case UnaryOpCode::Abs:     return ggml_abs(ctx, src);
        case UnaryOpCode::Sign:    return ggml_sgn(ctx, src);
        case UnaryOpCode::GELU:    return ggml_gelu(ctx, src);
        case UnaryOpCode::GELUErf: return ggml_gelu_erf(ctx, src);
        default:
            set_last_error("Unsupported unary ggml op code.");
            return nullptr;
        }
    }

    ggml_tensor* make_fused_act_mul_tensor(ggml_context* ctx, FusedActMulOpCode op, ggml_tensor* a, ggml_tensor* b)
    {
        switch (op)
        {
        case FusedActMulOpCode::SiLUMul:    return ggml_mul(ctx, ggml_silu(ctx, a), b);
        case FusedActMulOpCode::GELUMul:    return ggml_mul(ctx, ggml_gelu(ctx, a), b);
        case FusedActMulOpCode::SigmoidMul: return ggml_mul(ctx, a, ggml_sigmoid(ctx, b));
        default:
            set_last_error("Unsupported fused activation-multiply ggml op code.");
            return nullptr;
        }
    }

    ggml_tensor* make_binary_tensor(ggml_context* ctx, BinaryTensorOpCode op, ggml_tensor* lhs, ggml_tensor* rhs)
    {
        switch (op)
        {
        case BinaryTensorOpCode::Add: return ggml_add(ctx, lhs, rhs);
        case BinaryTensorOpCode::Sub: return ggml_sub(ctx, lhs, rhs);
        case BinaryTensorOpCode::Mul: return ggml_mul(ctx, lhs, rhs);
        case BinaryTensorOpCode::Div: return ggml_div(ctx, lhs, rhs);
        default:
            set_last_error("Unsupported binary ggml op code.");
            return nullptr;
        }
    }

    ggml_tensor* make_norm_tensor(ggml_context* ctx, NormOpCode op, ggml_tensor* src, float eps)
    {
        switch (op)
        {
        case NormOpCode::LayerNorm: return ggml_norm(ctx, src, eps);
        case NormOpCode::RmsNorm:   return ggml_rms_norm(ctx, src, eps);
        default:
            set_last_error("Unsupported norm ggml op code.");
            return nullptr;
        }
    }

    ggml_tensor* make_reduction_tensor(ggml_context* ctx, ReductionOpCode op, ggml_tensor* src)
    {
        switch (op)
        {
        case ReductionOpCode::Sum:  return ggml_sum_rows(ctx, src);
        case ReductionOpCode::Mean: return ggml_mean(ctx, src);
        default:
            set_last_error("Unsupported reduction ggml op code.");
            return nullptr;
        }
    }

    // --- Cross-entropy label buffer ---

    // ------------------------------------------------------------------
    // Whole-model graph profiler (TS_GGML_NODE_PROFILE) — see the header.
    // ------------------------------------------------------------------
    // The node profile's own switch; graph_node_profile_enabled also holds under TS_GGML_PRODUCT_RANGE, whose probe needs
    // the same one-node-at-a-time runs (but not the profile's tables).
    static bool node_profile_requested()
    {
        static const bool on = []{
            const char* e = std::getenv("TS_GGML_NODE_PROFILE");
            return e != nullptr && e[0] != '0';
        }();
        return on;
    }

    bool graph_node_profile_enabled()
    {
        return node_profile_requested() || product_range_enabled();
    }

    // ------------------------------------------------------------------
    // Product operand magnitudes (TS_GGML_PRODUCT_RANGE) - see the header.
    // ------------------------------------------------------------------
    bool product_range_enabled()
    {
        static const bool on = []{
            const char* e = std::getenv("TS_GGML_PRODUCT_RANGE");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        return on;
    }

    namespace
    {
        // One width class's magnitudes: the largest |x|, the elements past F16's 65504, the non-finite ones and the
        // largest |sum| of a 32-element block along a row.
        struct RangeWidth
        {
            double max = 0.0, block_sum = 0.0;
            long long products = 0, over = 0, nonfinite = 0;
        };

        struct RangeSite
        {
            RangeWidth width[3];          // one row, 2..8 rows (matrix-vector), more (matrix-matrix)
            double src0_max = 0.0;        // an F32 activation src0 (also read as F16 by a matrix-matrix kernel)
            std::unordered_map<const void*, int> weights;   // a weight's ordinal (first seen first): a layer proxy
            int worst_ordinal = -1;       // the weight whose rows held the largest matrix-matrix |x|
            long long worst_rows = 0;
        };

        struct RangeState
        {
            std::mutex mu;
            std::map<std::string, RangeSite> sites;
            long long probed = 0;
            std::chrono::steady_clock::time_point written{};
        };

        RangeState& range_state()
        {
            static RangeState s;
            return s;
        }

        bool layout_op(ggml_op op)
        {
            return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE
                || op == GGML_OP_CONT || op == GGML_OP_CPY || op == GGML_OP_DUP;
        }

        const ggml_tensor* through_layout(const ggml_tensor* t)
        {
            while (t != nullptr && layout_op(t->op) && t->src[0] != nullptr) t = t->src[0];
            return t;
        }

        bool norm_op(const ggml_tensor* t)
        {
            return t != nullptr && (t->op == GGML_OP_RMS_NORM || t->op == GGML_OP_NORM || t->op == GGML_OP_L2_NORM
                                    || t->op == GGML_OP_GROUP_NORM);
        }

        std::string op_label(const ggml_tensor* t)
        {
            if (t == nullptr) return "-";
            if (t->op == GGML_OP_NONE) return "input";
            if (t->op == GGML_OP_UNARY) return std::string("UNARY:") + ggml_unary_op_name(ggml_get_unary_op(t));
            if (t->op == GGML_OP_GLU) return std::string("GLU:") + ggml_glu_op_name(ggml_get_glu_op(t));
            if (t->op == GGML_OP_CUSTOM && t->name[0] != '\0') return std::string("CUSTOM:") + t->name;
            return ggml_op_name(t->op);
        }

        // What made a product's rows: "norm" for a normalization's output (also times its weight, plus its bias), else
        // the op and its operands' ops, through layout ops.
        std::string producer_label(const ggml_tensor* x)
        {
            const ggml_tensor* p = through_layout(x);
            if (p == nullptr) return "-";
            if (norm_op(p)) return "norm";
            auto normed = [](const ggml_tensor* t) {
                t = through_layout(t);
                if (norm_op(t)) return true;
                if (t != nullptr && t->op == GGML_OP_MUL)
                    return norm_op(through_layout(t->src[0])) || norm_op(through_layout(t->src[1]));
                return false;
            };
            if ((p->op == GGML_OP_MUL || p->op == GGML_OP_ADD) && (normed(p->src[0]) || normed(p->src[1]))) return "norm";
            std::string label = op_label(p);
            if (p->op != GGML_OP_NONE)
            {
                label += "(" + op_label(through_layout(p->src[0]));
                if (p->src[1] != nullptr) label += "," + op_label(through_layout(p->src[1]));
                label += ")";
            }
            return label;
        }

        // The F32 elements of `t` (any strides) as the device holds them; false when they cannot be read.
        bool read_f32(const ggml_tensor* t, std::vector<float>& out)
        {
            if (t == nullptr || t->type != GGML_TYPE_F32 || t->data == nullptr) return false;
            const ggml_backend_buffer_t buf = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
            if (buf == nullptr) return false;
            const std::size_t bytes = ggml_nbytes(t);
            std::vector<char> raw(bytes);
            ggml_backend_tensor_get(const_cast<ggml_tensor*>(t), raw.data(), 0, bytes);
            out.resize(static_cast<std::size_t>(ggml_nelements(t)));
            std::size_t k = 0;
            for (std::int64_t i3 = 0; i3 < t->ne[3]; i3++)
                for (std::int64_t i2 = 0; i2 < t->ne[2]; i2++)
                    for (std::int64_t i1 = 0; i1 < t->ne[1]; i1++)
                    {
                        const char* row = raw.data() + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                        for (std::int64_t i0 = 0; i0 < t->ne[0]; i0++)
                        {
                            float v;
                            std::memcpy(&v, row + i0 * t->nb[0], sizeof(float));
                            out[k++] = v;
                        }
                    }
            return true;
        }

        void range_write(RangeState& s)
        {
            static const char* target = std::getenv("TS_GGML_PRODUCT_RANGE");
            const bool to_stderr = target == nullptr || std::strcmp(target, "1") == 0;
            std::string path = to_stderr ? std::string() : std::string(target);
            FILE* f = to_stderr ? stderr : std::fopen((path + ".tmp").c_str(), "w");
            if (f == nullptr) return;
            std::vector<std::pair<std::string, const RangeSite*>> rows;
            for (const auto& kv : s.sites) rows.emplace_back(kv.first, &kv.second);
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
                const double am = std::max(a.second->width[2].max, a.second->width[1].max);
                const double bm = std::max(b.second->width[2].max, b.second->width[1].max);
                return am != bm ? am > bm : a.second->width[0].max > b.second->width[0].max;
            });
            std::fprintf(f, "[product-range] %lld products probed, %zu sites; per width (1 row | 2-8 rows | >8 rows): max |x| "
                            "(products, elements > 65504, non-finite), max |32-block sum|; src0 F32 activation max; the worst "
                            ">8-row weight's ordinal / weights (rows)\n", s.probed, rows.size());
            for (const auto& [key, site] : rows)
            {
                std::fprintf(f, "%s\n", key.c_str());
                for (int w = 0; w < 3; w++)
                {
                    const RangeWidth& r = site->width[w];
                    if (r.products == 0) continue;
                    std::fprintf(f, "    %-6s max %.4g (%lld, over %lld, nonfinite %lld) bsum %.4g\n", w == 0 ? "1" : w == 1 ? "2-8" : ">8",
                                 r.max, r.products, r.over, r.nonfinite, r.block_sum);
                }
                if (site->src0_max > 0.0) std::fprintf(f, "    src0 F32 max %.4g\n", site->src0_max);
                if (site->worst_ordinal >= 0)
                    std::fprintf(f, "    worst weight #%d of %zu (%lld rows)\n", site->worst_ordinal, site->weights.size(), site->worst_rows);
            }
            std::fflush(f);
            if (!to_stderr)
            {
                std::fclose(f);
                std::rename((path + ".tmp").c_str(), path.c_str());
            }
        }

        void range_flush_at_exit()
        {
            RangeState& s = range_state();
            std::lock_guard<std::mutex> lock(s.mu);
            range_write(s);
        }

        void range_probe(const ggml_tensor* node)
        {
            if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) return;
            const ggml_tensor* w = node->src[0];
            const ggml_tensor* x = node->src[1];
            if (w == nullptr || x == nullptr || x->type != GGML_TYPE_F32) return;
            static std::vector<float> values;
            if (!read_f32(x, values)) return;
            // ggml-vulkan's matrix-vector kernels: a MUL_MAT of up to 8 rows (one batch), a MUL_MAT_ID of up to 8 tokens.
            const std::int64_t rows = node->op == GGML_OP_MUL_MAT_ID ? node->src[2]->ne[1] : x->ne[1];
            const bool batched = node->op == GGML_OP_MUL_MAT && x->ne[2] * x->ne[3] > 1;
            const int width = rows == 1 ? 0 : (rows <= 8 && !batched) || (node->op == GGML_OP_MUL_MAT_ID && rows <= 8) ? 1 : 2;
            RangeWidth r;
            r.products = 1;
            const std::int64_t n0 = x->ne[0];
            for (std::size_t i = 0; i < values.size(); i++)
            {
                const float v = values[i];
                if (!std::isfinite(v)) { r.nonfinite++; continue; }
                const double a = std::fabs(static_cast<double>(v));
                if (a > r.max) r.max = a;
                if (a > 65504.0) r.over++;
            }
            for (std::size_t row = 0; row * n0 < values.size(); row++)
                for (std::int64_t b = 0; b < n0; b += 32)
                {
                    double sum = 0.0;
                    for (std::int64_t i = b; i < std::min<std::int64_t>(b + 32, n0); i++)
                    {
                        const float v = values[row * n0 + i];
                        if (std::isfinite(v)) sum += v;
                    }
                    r.block_sum = std::max(r.block_sum, std::fabs(sum));
                }
            double src0_max = 0.0;
            if (w->type == GGML_TYPE_F32 && through_layout(w) != nullptr && through_layout(w)->op != GGML_OP_NONE)
            {
                static std::vector<float> a;
                if (read_f32(w, a))
                    for (float v : a)
                        if (std::isfinite(v)) src0_max = std::max(src0_max, std::fabs(static_cast<double>(v)));
            }
            char shape[96];
            std::snprintf(shape, sizeof(shape), "[%lld,%lld,%lld]", static_cast<long long>(w->ne[0]),
                          static_cast<long long>(w->ne[1]), static_cast<long long>(w->ne[2]));
            const bool weight = through_layout(w) != nullptr && through_layout(w)->op == GGML_OP_NONE;
            const std::string key = std::string(ggml_op_name(node->op)) + " " + (weight ? "w=" : "a=") + ggml_type_name(w->type)
                + shape + " <- " + producer_label(x);

            RangeState& s = range_state();
            std::lock_guard<std::mutex> lock(s.mu);
            RangeSite& site = s.sites[key];
            RangeWidth& into = site.width[width];
            into.products++;
            into.over += r.over;
            into.nonfinite += r.nonfinite;
            into.block_sum = std::max(into.block_sum, r.block_sum);
            int ordinal = -1;
            if (weight)
            {
                const void* id = through_layout(w)->data;
                auto it = site.weights.find(id);
                ordinal = it != site.weights.end() ? it->second : (site.weights[id] = static_cast<int>(site.weights.size()));
            }
            if (r.max > into.max)
            {
                into.max = r.max;
                if (width == 2) { site.worst_ordinal = ordinal; site.worst_rows = rows; }
            }
            site.src0_max = std::max(site.src0_max, src0_max);
            s.probed++;
            static bool registered = (std::atexit(range_flush_at_exit), true);
            (void) registered;
            const auto now = std::chrono::steady_clock::now();
            if (now - s.written > std::chrono::seconds(5))
            {
                s.written = now;
                range_write(s);
            }
        }
    }

    ggml_status product_range_compute(ggml_backend_t backend, ggml_cgraph* graph)
    {
        const int n = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n; i++)
        {
            ggml_tensor* node = ggml_graph_node(graph, i);
            ggml_backend_synchronize(backend);
            range_probe(node);
            ggml_cgraph view = ggml_graph_view(graph, i, i + 1);
            if (g_backend_type == BACKEND_TYPE_CPU) cpu_pools_select_for(backend, &view);
            const std::uint64_t before = g_ggml_error_count.load(std::memory_order_acquire);
            const ggml_status status = ggml_backend_graph_compute(backend, &view);
            if (g_ggml_error_count.load(std::memory_order_acquire) != before)
                g_backend_compute_failed.store(true, std::memory_order_release);
            if (status != GGML_STATUS_SUCCESS) return status;
        }
        return GGML_STATUS_SUCCESS;
    }

    namespace
    {
        struct NodeProfileBucket
        {
            double us = 0.0;
            std::int64_t calls = 0;
            std::string shape;   // widest shape seen, for the per-op detail line
            double shape_us = 0.0;
        };

        struct NodeProfileState
        {
            std::mutex mu;
            std::unordered_map<std::string, NodeProfileBucket> buckets;
            double total_us = 0.0;
            std::int64_t graphs = 0;
            int nodes = 0;
        };

        NodeProfileState& node_profile_state()
        {
            static NodeProfileState s;
            return s;
        }

        int node_profile_every()
        {
            static const int every = []{
                const char* e = std::getenv("TS_GGML_NODE_PROFILE_EVERY");
                int v = (e != nullptr) ? std::atoi(e) : 0;
                return v > 0 ? v : 64;
            }();
            return every;
        }

        std::string node_shape_label(const ggml_tensor* t)
        {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "[%lld,%lld,%lld]",
                          static_cast<long long>(t->ne[0]),
                          static_cast<long long>(t->ne[1]),
                          static_cast<long long>(t->ne[2]));
            return std::string(buf);
        }
    }


    // True when the process-global GGML backend is ggml-metal ("MTL0", "MTL1", ...).
    static bool backend_is_metal()
    {
        const char* name = g_backend != nullptr ? ggml_backend_name(g_backend) : nullptr;
        return name != nullptr && std::strncmp(name, "MTL", 3) == 0;
    }

    // Wan VAE convolutions on MPSGraph (tsg_metal_mps_conv.mm). ggml lowers conv2d
    // to im2col + mul_mat, which is 74.6% of a VAE decode and moves 9x the input
    // before the GEMM starts; Apple's tuned convolution runs the same shapes 6-14x
    // faster and reaches the matrix units WITHOUT ggml's mul_mm kernel, whose Metal 4
    // tensor path corrupts this graph. TS_VAE_MPS_CONV=0 opts out.
    #if defined(TSG_GGML_USE_METAL)
    extern "C" bool tsg_mps_conv2d_available(void);
    extern "C" bool tsg_mps_conv2d(const void* w, int wIsF16, int kw, int kh, int ic, int oc,
                                   const float* x, int W, int H, int T,
                                   int stride, int pad,
                                   float* dst, int OW, int OH);
    extern "C" void tsg_mps_conv2d_release(void);
    extern "C" bool tsg_mps_conv2d_tensors(ggml_backend_t backend, const ggml_tensor* kern, const ggml_tensor* act,
                                           ggml_tensor* dst, int stride, int pad);
    extern "C" bool tsg_mps_conv2d_tensors_queued(ggml_backend_t backend, const ggml_tensor* kern, const ggml_tensor* act,
                                                  ggml_tensor* dst, int stride, int pad);
    extern "C" bool tsg_mps_conv2d_queued_finish(void);
    #endif

    #if defined(TSG_HAVE_CUDNN)
    // The CUDA twin (tsg_cuda_cudnn_conv.cu). On an L4 the im2col lowering is 46% of
    // a VAE decode against only 24.5% for the GEMM, so cuBLAS speed does not help --
    // the materialisation itself is the cost. TS_VAE_CUDNN_CONV=0 opts out.
    extern "C" bool tsg_cudnn_conv2d_available(void);
    extern "C" bool tsg_cudnn_conv2d(const void* w, int wIsF16, int kw, int kh, int ic, int oc,
                                     const void* x, int W, int H, int T,
                                     int stride, int pad,
                                     void* dst, int OW, int OH, bool full_precision);
    extern "C" void tsg_cudnn_conv2d_release(void);
    // MiniMax-H3's attention on cuDNN SDPA (tsg_cuda_cudnn_sdpa.cu): plans and scratch.
    extern "C" void tsg_cudnn_sdpa_release(void);
    #endif
    #if defined(TSG_GGML_USE_CUDA)
    // MiniMax-H3's Q4_K projections on cuBLAS (tsg_cuda_q4k_gemm.cu): handle and scratch.
    extern "C" void tsg_cuda_q4k_gemm_release(void);
    #endif

    // True when the process-global GGML backend is ggml-cuda.
    static bool backend_is_cuda()
    {
        const char* name = g_backend != nullptr ? ggml_backend_name(g_backend) : nullptr;
        return name != nullptr && std::strncmp(name, "CUDA", 4) == 0;
    }

    // True when a VAE should emit single CONV_2D nodes for a vendor
    // convolution library to execute instead of ggml's im2col + mul_mat lowering.
    bool fast_conv_enabled(bool prefer_cuda)
    {
    #if defined(TSG_GGML_USE_METAL)
        if (backend_is_metal())
        {
            static const bool on = []{
                const char* e = std::getenv("TS_VAE_MPS_CONV");
                if (e != nullptr && e[0] == '0') return false;
                return tsg_mps_conv2d_available();
            }();
            return on;
        }
    #endif
    #if defined(TSG_HAVE_CUDNN)
        if (backend_is_cuda())
        {
            // CUDA remains opt-in unless this graph explicitly prefers it.
            //
            // cuDNN convolves directly and so removes ggml's im2col lowering AND the
            // band tiling that exists to bound its scratch. That is a win on a short
            // clip and a large loss on a long one, because this route executes each
            // convolution OUTSIDE the graph: run_conv_fast is bracketed by a
            // ggml_backend_synchronize and a stream sync, so the cost is
            // (convolutions x host round trip), and the convolution count scales with
            // the temporal chunk count while the graph submission does not.
            //
            // Measured, RTX 3080 Laptop 16 GB, 1088x832 isolated decode
            // (benchmarks/WanVideoBench vae-decode ... cuda):
            //     17 frames  (5 chunks):   33.8 s cuDNN  vs  39.8 s ggml   (1.18x WIN)
            //     121 frames (31 chunks): 1327.9 s cuDNN vs 294.4 s ggml   (4.51x LOSS)
            // Outputs agree (mean 0.435643 vs 0.435646; the diffusers oracle passes at
            // 80.2 dB either way) -- this is purely a scheduling cost. ggml's path
            // scales linearly with frames; this one does not, because ~197
            // convolutions per temporal chunk become ~12 200 host synchronisations at
            // 121 frames, on a device that is already paging at that size.
            //
            // Qwen-Image-2.1's single-frame F32 VAE opts in locally: its 1024px
            // decode measured 3.98 s with cuDNN vs 36.94 s with F32 im2col on the
            // same RTX 3080 Laptop. Do not let that preference enable long Wan
            // clips or older VAEs in the same process. An explicit 0 always wins.
            static const int setting = []{
                const char* e = std::getenv("TS_VAE_CUDNN_CONV");
                return e == nullptr ? -1 : e[0] == '0' ? 0 : 1;
            }();
            if (setting == 0 || (setting < 0 && !prefer_cuda)) return false;
            static const bool available = tsg_cudnn_conv2d_available();
            return available;
        }
    #endif
        (void) prefer_cuda;
        return false;
    }


    // Run one CONV_2D node through the backend's convolution library (MPSGraph on
    // Metal, cuDNN on CUDA). ggml's kernel is [KW,KH,IC,OC] F16 and
    // the activation [W,H,IC,T] F32, which are MPS OIHW / NCHW byte for byte, so the
    // operands go across as they lie. Returns false for anything unsupported, and
    // the caller then lets ggml execute the node normally.
    static bool run_conv_fast(ggml_tensor* node)
    {
        ggml_tensor* kern = node->src[0];
        ggml_tensor* act  = node->src[1];
        if (kern == nullptr || act == nullptr) return false;
        const bool kernF16 = kern->type == GGML_TYPE_F16;
        if ((!kernF16 && kern->type != GGML_TYPE_F32) || act->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32)
            return false;
        if (!ggml_is_contiguous(kern) || !ggml_is_contiguous(act) || !ggml_is_contiguous(node))
            return false;

        const int32_t* op = (const int32_t*) node->op_params;
        const int s0 = op[0], s1 = op[1], p0 = op[2], p1 = op[3], d0 = op[4], d1 = op[5];
        if (!fast_conv_geometry(s0, s1, p0, p1, d0, d1)) return false;   // square stride/pad only

        const int kw = (int) kern->ne[0], kh = (int) kern->ne[1];
        const int ic = (int) kern->ne[2], oc = (int) kern->ne[3];
        const int W  = (int) act->ne[0],  H  = (int) act->ne[1], T = (int) act->ne[3];
        const int OW = (int) node->ne[0], OH = (int) node->ne[1];
        if ((int) act->ne[2] != ic || (int) node->ne[2] != oc || (int) node->ne[3] != T) return false;

    #if defined(TSG_HAVE_CUDNN)
        if (backend_is_cuda())
        {
            // ggml tensor data is already a device pointer here, so cuDNN reads and
            // writes ggml's own buffers -- no staging, no copies.
            return tsg_cudnn_conv2d(kern->data, kernF16 ? 1 : 0, kw, kh, ic, oc,
                                    act->data, W, H, T, s0, p0,
                                    node->data, OW, OH, node->op_params[k_conv_full_precision_param] != 0);
        }
    #endif
    #if defined(TSG_GGML_USE_METAL)
        if (backend_is_metal())
        {
            // The operands where ggml-metal holds them (no host staging); host copies serve what that declines.
            if (tsg_mps_conv2d_tensors(g_backend, kern, act, node, s0, p0)) return true;
            std::vector<std::uint8_t> kbuf((std::size_t) ggml_nbytes(kern));
            std::vector<float> ah((std::size_t) ggml_nelements(act));
            std::vector<float> oh((std::size_t) ggml_nelements(node));
            ggml_backend_tensor_get(kern, kbuf.data(), 0, kbuf.size());
            ggml_backend_tensor_get(act,  ah.data(), 0, ah.size() * sizeof(float));
            if (!tsg_mps_conv2d(kbuf.data(), kernF16 ? 1 : 0, kw, kh, ic, oc,
                                ah.data(), W, H, T, s0, p0,
                                oh.data(), OW, OH))
                return false;
            ggml_backend_tensor_set(node, oh.data(), 0, oh.size() * sizeof(float));
            return true;
        }
    #endif
        (void) kw; (void) kh; (void) ic; (void) oc; (void) W; (void) H; (void) T; (void) OW; (void) OH;
        return false;
    }


    // Execute a graph with every CONV_2D node handed to the platform convolution
    // library (MPSGraph on Metal, cuDNN on CUDA) and the stretches between them
    // left to ggml. Running node ranges through ggml_graph_view is the same
    // mechanism graph_compute_profiled uses, so it is safe against gallocr's
    // buffer reuse.
    // -1: TS_MPS_CONV_QUEUED decides (the default, queued unless it is 0); 0 / 1: TSGgml_FastConvQueuedOverride (tests).
    std::atomic<int> g_fast_conv_queued_override{-1};

    ggml_status graph_compute_fast_conv(ggml_cgraph* graph, const char* tag, bool queued)
    {
    #if defined(TSG_GGML_USE_METAL)
        // Queued on ggml_metal: the stretches submitted without a wait and each convolution encoded on ggml-metal's own
        // queue behind them (tsg_mps_conv2d_tensors_queued), the graph waited for once at its end, so the device does not
        // idle while the host encodes the next stretch or convolution: MiniMax-H3-Image's sticker edit, 201 encoder tiles of
        // 34 convolutions each, 17.9 -> 15.4 s on an M5 Pro, the same bytes. Unprofiled runs only; TS_MPS_CONV_QUEUED=0
        // keeps the synchronous loop.
        static const bool queuedOff = [] {
            const char* e = std::getenv("TS_MPS_CONV_QUEUED");
            return e != nullptr && e[0] == '0';
        }();
        const int forced = g_fast_conv_queued_override.load(std::memory_order_acquire);
        if (forced >= 0) queued = queued && forced == 1;
        else queued = queued && !queuedOff;
        if (queued && backend_is_metal() && !graph_node_profile_enabled())
        {
            const int n = ggml_graph_n_nodes(graph);
            auto stretch = [&](int a, int b) {
                ggml_cgraph view = ggml_graph_view(graph, a, b);
                const std::uint64_t before = g_ggml_error_count.load(std::memory_order_acquire);
                const ggml_status st = ggml_backend_graph_compute_async(g_backend, &view);
                if (g_ggml_error_count.load(std::memory_order_acquire) != before)
                    g_backend_compute_failed.store(true, std::memory_order_release);
                return st;
            };
            int from = 0;
            ggml_status status = GGML_STATUS_SUCCESS;
            for (int i = 0; i < n && status == GGML_STATUS_SUCCESS; i++)
            {
                ggml_tensor* node = ggml_graph_node(graph, i);
                if (node->op != GGML_OP_CONV_2D) continue;
                if (i > from) status = stretch(from, i);
                if (status != GGML_STATUS_SUCCESS) break;
                const int32_t* op = (const int32_t*) node->op_params;
                const ggml_tensor* kern = node->src[0];
                const ggml_tensor* act = node->src[1];
                // run_conv_fast's shapes: F16/F32 kernel, F32 activation and result, all contiguous, square stride and pad.
                const bool takes = kern != nullptr && act != nullptr && (kern->type == GGML_TYPE_F16 || kern->type == GGML_TYPE_F32)
                    && act->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && ggml_is_contiguous(kern)
                    && ggml_is_contiguous(act) && ggml_is_contiguous(node) && fast_conv_geometry(op[0], op[1], op[2], op[3], op[4], op[5])
                    && act->ne[2] == kern->ne[2] && node->ne[2] == kern->ne[3] && node->ne[3] == act->ne[3];
                if (!takes || !tsg_mps_conv2d_tensors_queued(g_backend, node->src[0], node->src[1], node, op[0], op[2]))
                {
                    // Not one the queued path takes: synchronize and run it as the synchronous loop does.
                    tsg::sync_backend(g_backend);
                    if (!tsg_mps_conv2d_queued_finish()) { status = GGML_STATUS_FAILED; break; }
                    if (!run_conv_fast(node))
                    {
                        ggml_cgraph one = ggml_graph_view(graph, i, i + 1);
                        status = tsg::compute_graph(g_backend, &one);
                    }
                }
                from = i + 1;
            }
            if (status == GGML_STATUS_SUCCESS && from < n) status = stretch(from, n);
            tsg::sync_backend(g_backend);
            if (!tsg_mps_conv2d_queued_finish() && status == GGML_STATUS_SUCCESS) status = GGML_STATUS_FAILED;
            return status;
        }
    #endif
        const int n = ggml_graph_n_nodes(graph);
        // TS_GGML_NODE_PROFILE also covers this path: it does not go through
        // graph_compute_profiled (the convolutions are executed outside the graph),
        // so without this the vendor-conv route is the one shape that cannot be
        // profiled — exactly the one whose split between library and graph time
        // decides whether the vendor library is worth it.
        const bool prof = graph_node_profile_enabled();
        double convUs = 0.0, graphUs = 0.0;
        int convs = 0, fallbacks = 0;
        auto now = [] { return std::chrono::steady_clock::now(); };
        const auto tAll = now();

        int from = 0;
        for (int i = 0; i < n; i++)
        {
            ggml_tensor* node = ggml_graph_node(graph, i);
            if (node->op != GGML_OP_CONV_2D) continue;

            if (i > from)
            {
                ggml_cgraph view = ggml_graph_view(graph, from, i);
                const auto t0 = now();
                const ggml_status st = tsg::compute_graph(g_backend, &view);
                if (st != GGML_STATUS_SUCCESS) return st;
                if (prof) { tsg::sync_backend(g_backend); graphUs += std::chrono::duration<double, std::micro>(now() - t0).count(); }
            }
            tsg::sync_backend(g_backend);
            const auto t1 = now();
            if (!run_conv_fast(node))
            {
                // Unsupported shape: let ggml run just this node.
                ggml_cgraph one = ggml_graph_view(graph, i, i + 1);
                const ggml_status st = tsg::compute_graph(g_backend, &one);
                if (st != GGML_STATUS_SUCCESS) return st;
                if (prof) { tsg::sync_backend(g_backend); fallbacks++; }
            }
            if (prof) { convUs += std::chrono::duration<double, std::micro>(now() - t1).count(); convs++; }
            from = i + 1;
        }
        if (from < n)
        {
            ggml_cgraph view = ggml_graph_view(graph, from, n);
            const auto t0 = now();
            const ggml_status st = tsg::compute_graph(g_backend, &view);
            if (st != GGML_STATUS_SUCCESS) return st;
            if (prof) { tsg::sync_backend(g_backend); graphUs += std::chrono::duration<double, std::micro>(now() - t0).count(); }
        }
        if (prof)
        {
            const double totalUs = std::chrono::duration<double, std::micro>(now() - tAll).count();
            std::printf("[fast-conv] %s: %d nodes, %d convolutions (%d fell back to ggml) | "
                        "vendor conv %.0f ms (%.1f%%) | rest of graph %.0f ms (%.1f%%) | total %.0f ms\n",
                        tag != nullptr ? tag : "graph", n, convs, fallbacks,
                        convUs / 1000.0, 100.0 * convUs / totalUs,
                        graphUs / 1000.0, 100.0 * graphUs / totalUs,
                        totalUs / 1000.0);
            std::fflush(stdout);
        }
        return GGML_STATUS_SUCCESS;
    }

    namespace
    {
        // The unprofiled offload loop: ggml views between the offloaded nodes.
        ggml_status compute_split(ggml_backend_t backend, ggml_cgraph* graph, const NodeOffload& off)
        {
            const int n = ggml_graph_n_nodes(graph);
            // A queued offload (NodeOffload::queued): every stretch is submitted without a wait and the node's own work is
            // queued behind it; the caller synchronizes at the end.
            auto stretch = [&](int a, int b) {
                if (off.queued)
                {
                    // Views alone (a reshape between two offloaded products) are no work: no submission, and none that would
                    // part the products.
                    bool work = false;
                    for (int i = a; i < b && !work; i++)
                    {
                        const ggml_op op = ggml_graph_node(graph, i)->op;
                        work = op != GGML_OP_NONE && op != GGML_OP_VIEW && op != GGML_OP_RESHAPE && op != GGML_OP_PERMUTE
                            && op != GGML_OP_TRANSPOSE;
                    }
                    if (!work) return GGML_STATUS_SUCCESS;
                }
                if (off.queued && off.stretch != nullptr) return off.stretch(graph, a, b, off.ctx);   // (which ends what has to end before them)
                if (off.flush != nullptr) off.flush(off.ctx);
                ggml_cgraph view = ggml_graph_view(graph, a, b);
                if (!off.queued) return tsg::compute_graph(backend, &view);
                const std::uint64_t before = g_ggml_error_count.load(std::memory_order_acquire);
                const ggml_status st = ggml_backend_graph_compute_async(backend, &view);
                if (g_ggml_error_count.load(std::memory_order_acquire) != before)
                    g_backend_compute_failed.store(true, std::memory_order_release);
                return st;
            };
            int from = 0;
            for (int i = 0; i < n; i++)
            {
                ggml_tensor* node = ggml_graph_node(graph, i);
                if (!off.wants(node, off.ctx)) continue;
                if (i > from)
                {
                    const ggml_status st = stretch(from, i);
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
                if (!off.queued) tsg::sync_backend(backend);
                if (!off.run(node, off.ctx))
                {
                    // A declined node ggml has no kernel for (the caller's own fused
                    // GGML_OP_CUSTOM nodes) fails the graph rather than reaching ggml.
                    if (node->op == GGML_OP_CUSTOM) return GGML_STATUS_FAILED;
                    const ggml_status st = stretch(i, i + 1);
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
                from = i + 1;
            }
            if (from < n)
            {
                const ggml_status st = stretch(from, n);
                if (st != GGML_STATUS_SUCCESS) return st;
            }
            if (off.flush != nullptr) off.flush(off.ctx);
            return GGML_STATUS_SUCCESS;
        }
    }

    ggml_status graph_compute_offload(ggml_backend_t backend, ggml_cgraph* graph, const char* tag,
                                      const NodeOffload& offload)
    {
        if (graph_node_profile_enabled())
            return graph_compute_profiled(backend, graph, tag, &offload);
        return compute_split(backend, graph, offload);
    }

    ggml_status graph_compute_profiled(ggml_backend_t backend, ggml_cgraph* graph, const char* tag,
                                       const NodeOffload* offload)
    {
        // TS_GGML_NODE_PROFILE_TAG=<substring> profiles only the graphs whose tag
        // contains it (e.g. "verify"), so a decode-dominated run does not bury
        // the graph of interest; the others run unprofiled.
        {
            static const char* want = std::getenv("TS_GGML_NODE_PROFILE_TAG");
            if (want != nullptr && want[0] != '\0' && graph_node_profile_enabled()
                && (tag == nullptr || std::strstr(tag, want) == nullptr))
                return offload != nullptr ? compute_split(backend, graph, *offload) : tsg::compute_graph(backend, graph);
        }
        if (!graph_node_profile_enabled())
            return offload != nullptr ? compute_split(backend, graph, *offload) : tsg::compute_graph(backend, graph);

        const int n = ggml_graph_n_nodes(graph);
        std::vector<double> per_node(static_cast<std::size_t>(n), 0.0);
        std::vector<char> outside(static_cast<std::size_t>(n), 0);

        tsg::sync_backend(backend);
        const auto t_start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; i++)
        {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_status st = GGML_STATUS_SUCCESS;
            ggml_tensor* node = ggml_graph_node(graph, i);
            const bool wanted = offload != nullptr && offload->wants(node, offload->ctx);
            if (wanted && offload->run(node, offload->ctx))
                outside[static_cast<std::size_t>(i)] = 1;
            else if (wanted && node->op == GGML_OP_CUSTOM)
                return GGML_STATUS_FAILED;   // as compute_split: no ggml kernel to fall back to
            else
            {
                ggml_cgraph view = ggml_graph_view(graph, i, i + 1);
                st = tsg::compute_graph(backend, &view);
            }
            tsg::sync_backend(backend);
            const auto t1 = std::chrono::steady_clock::now();
            if (st != GGML_STATUS_SUCCESS)
                return st;
            per_node[static_cast<std::size_t>(i)] =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        const auto t_end = std::chrono::steady_clock::now();

        NodeProfileState& s = node_profile_state();
        std::lock_guard<std::mutex> lock(s.mu);
        // TS_GGML_NODE_PROFILE=types splits the matmuls by weight type, which is
        // what decides their kernel (and so how their cost grows with columns);
        // =shapes also by the weight's rows x columns (which projection it is).
        static const int by_type = []{
            const char* e = std::getenv("TS_GGML_NODE_PROFILE");
            if (e == nullptr) return 0;
            return std::strcmp(e, "shapes") == 0 ? 2 : std::strcmp(e, "types") == 0 ? 1 : 0;
        }();
        for (int i = 0; i < n; i++)
        {
            ggml_tensor* node = ggml_graph_node(graph, i);
            const double us = per_node[static_cast<std::size_t>(i)];
            std::string key = ggml_op_name(node->op);
            if (by_type && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && node->src[0] != nullptr)
            {
                key += std::string(":") + ggml_type_name(node->src[0]->type);
                if (by_type == 2)
                    key += ":" + std::to_string(node->src[0]->ne[0]) + "x" + std::to_string(node->src[0]->ne[1]);
            }
            if (by_type && node->op == GGML_OP_CUSTOM && node->name[0] != '\0')
            {
                key = node->name;
                if (by_type == 2 && node->src[0] != nullptr && ggml_is_quantized(node->src[0]->type))
                    key += std::string(":") + ggml_type_name(node->src[0]->type) + ":" + std::to_string(node->src[0]->ne[0]) + "x" + std::to_string(node->src[0]->ne[1]);
            }
            if (outside[static_cast<std::size_t>(i)])
                key += ":offload";
            NodeProfileBucket& b = s.buckets[key];
            b.us += us;
            b.calls++;
            if (us > b.shape_us) { b.shape_us = us; b.shape = node_shape_label(node); }
        }
        s.total_us += std::chrono::duration<double, std::micro>(t_end - t_start).count();
        s.graphs++;
        s.nodes = n;

        if (node_profile_requested() && s.graphs % node_profile_every() == 0)
        {
            std::vector<std::pair<std::string, NodeProfileBucket>> sorted(s.buckets.begin(), s.buckets.end());
            std::sort(sorted.begin(), sorted.end(),
                      [](const auto& a, const auto& b) { return a.second.us > b.second.us; });
            std::fprintf(stderr, "[node-profile] %s: %lld graphs x %d nodes, %.3f ms/graph (profiled, includes a synchronize per node)\n",
                        tag != nullptr ? tag : "graph",
                        static_cast<long long>(s.graphs), s.nodes,
                        s.total_us / 1000.0 / static_cast<double>(s.graphs));
            for (std::size_t i = 0; i < sorted.size() && i < (by_type == 2 ? 96u : 24u); i++)
            {
                const NodeProfileBucket& b = sorted[i].second;
                std::fprintf(stderr, "    %-18s %8.3f ms/graph  %6.1f%%  %6lld nodes/graph  worst %s\n",
                            sorted[i].first.c_str(),
                            b.us / 1000.0 / static_cast<double>(s.graphs),
                            100.0 * b.us / s.total_us,
                            static_cast<long long>(b.calls / s.graphs),
                            b.shape.c_str());
            }
            std::fflush(stdout);
        }
        return GGML_STATUS_SUCCESS;
    }

    NodeProfileTotals node_profile_totals()
    {
        NodeProfileState& s = node_profile_state();
        std::lock_guard<std::mutex> lock(s.mu);
        NodeProfileTotals out;
        for (const auto& kv : s.buckets) out[kv.first] = { kv.second.us, kv.second.calls };
        return out;
    }

    void node_profile_print_since(const NodeProfileTotals& before, const char* label, int top)
    {
        std::vector<std::pair<std::string, std::pair<double, long long>>> d;
        double tot = 0;
        for (const auto& kv : node_profile_totals())
        {
            auto it = before.find(kv.first);
            const double us = kv.second.first - (it != before.end() ? it->second.first : 0.0);
            const long long n = kv.second.second - (it != before.end() ? it->second.second : 0);
            if (n <= 0) continue;
            d.push_back({ kv.first, { us, n } });
            tot += us;
        }
        std::sort(d.begin(), d.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        std::fprintf(stderr, "[node-profile] %s: graph nodes %.1f ms (each synchronized)\n", label, tot / 1000.0);
        for (int i = 0; i < (int)d.size() && i < top; i++)
            std::fprintf(stderr, "    %-30s %8.1f ms over %lld\n", d[i].first.c_str(), d[i].second.first / 1000.0, d[i].second.second);
    }

    // ------------------------------------------------------------------
    // Whole-model kernel phase timer (TS_GGML_PHASE_TIMING) - see the header.
    // ------------------------------------------------------------------
    bool phase_timing_enabled()
    {
        static const bool on = []{
            const char* e = std::getenv("TS_GGML_PHASE_TIMING");
            return e != nullptr && e[0] != '0';
        }();
        return on;
    }

    double PhaseTimer::now()
    {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void phase_timing_report(const char* tag, const char* const* phases, const double* ms, int count)
    {
        double total = 0.0;
        for (int i = 0; i < count; i++) total += ms[i];
        std::string line = "[phase] ";
        line += (tag != nullptr ? tag : "kernel");
        char buf[64];
        std::snprintf(buf, sizeof(buf), " total=%.2fms", total);
        line += buf;
        for (int i = 0; i < count; i++)
        {
            std::snprintf(buf, sizeof(buf), " %s=%.2f", phases[i], ms[i]);
            line += buf;
        }
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
    }

} // namespace tsg

// ============================================================================
// Exported utility functions
// ============================================================================

using namespace tsg;

TSG_EXPORT const char* TSGgml_GetLastError()
{
    return g_last_error.c_str();
}

// The width of the thread pool ggml_cpu's next compute runs on (ggml_ops_cpu_graph.h), 0 on any other backend.
TSG_EXPORT int TSGgml_CpuPoolThreads()
{
    return g_backend_type == BACKEND_TYPE_CPU && g_backend != nullptr ? tsg::cpu_pool_threads(g_backend) : 0;
}

// Whether ggml_cpu copies the quantized weights products read into ggml-cpu's repacked layouts (TS_GGML_CPU_REPACK).
TSG_EXPORT int TSGgml_CpuRepacksWeights()
{
    return tsg::cpu_repack_enabled() ? 1 : 0;
}

// Whether a GPU command buffer has failed at any point in this process, together
// with what ggml said about it. Latched by sync_backend() (ggml_ops_internal.h)
// rather than reported by the op that hit it, because the op that drains a dead
// command buffer returns SUCCESS — ggml_backend_synchronize has no way to say
// otherwise — and only the NEXT graph fails.
//
// It does not clear by itself. On Metal the backend latches its own has_error and
// recovers only by being recreated -- which TSGgml_RecreateBackend now does, and is
// the only thing that clears this flag. Callers that cannot rebuild (every host
// except the iOS app, so far) should still read it as terminal.
TSG_EXPORT int TSGgml_HasBackendFailure()
{
    return g_backend_compute_failed.load(std::memory_order_acquire) ? 1 : 0;
}

TSG_EXPORT const char* TSGgml_GetBackendFailureText()
{
    // Copied into a thread_local so the caller reads a stable buffer while the
    // log keeps growing behind the mutex.
    static thread_local std::string snapshot;
    {
        std::lock_guard<std::mutex> lock(g_ggml_error_log_mutex);
        snapshot = g_ggml_failure_log;
    }
    return snapshot.c_str();
}

// Graph builds that ran an attention as explicit ops because the backend has no
// flash-attention kernel for its shape (ggml_ops_flash_attn_guard.h). Lets a
// test prove the shape it drives really took the fallback.
TSG_EXPORT int64_t TSGgml_FlashAttnFallbackCount()
{
    return static_cast<int64_t>(tsg_flash_attn_fallback_count());
}

// The upstream ggml this library was compiled against ("ggml 1.3.0 (v1.3.0, <commit>)", CMakeLists.txt): builds fetch
// ggml's newest release by default, so a run reports which one it carries.
TSG_EXPORT const char* TSGgml_GgmlRevision()
{
    return TSG_GGML_REVISION;
}

TSG_EXPORT int TSGgml_IsMetalAvailable()
{
    clear_last_error();
    return can_initialize_backend(BACKEND_TYPE_METAL) ? 1 : 0;
}

TSG_EXPORT int TSGgml_CanInitializeBackend(int backendType)
{
    clear_last_error();
    return can_initialize_backend(backendType) ? 1 : 0;
}

TSG_EXPORT int TSGgml_IsBackendAvailable(int backendType)
{
    clear_last_error();
    return ensure_backend(backendType) ? 1 : 0;
}

// Selects which Vulkan device ggml-vulkan initializes on (multi-GPU hosts, e.g.
// an iGPU next to a discrete GPU). Must be called before the first GGML op /
// TSGgml_IsBackendAvailable; once the backend singleton exists the device can
// no longer change, so a differing late call fails instead of silently
// binding to the wrong GPU.
TSG_EXPORT int TSGgml_SetVulkanDeviceIndex(int deviceIndex)
{
    clear_last_error();
    if (deviceIndex < 0)
    {
        set_last_error("Vulkan device index must be non-negative.");
        return 0;
    }

    if (g_backend != nullptr &&
        g_backend_type == BACKEND_TYPE_VULKAN &&
        g_vulkan_device_index.load(std::memory_order_acquire) != deviceIndex)
    {
        set_last_error("The ggml-vulkan backend was already initialized on a different device.");
        return 0;
    }

    g_vulkan_device_index.store(deviceIndex, std::memory_order_release);
    return 1;
}

TSG_EXPORT int TSGgml_GetVulkanDeviceCount()
{
    clear_last_error();
#if defined(GGML_USE_VULKAN)
    return vk_device_count_guarded();
#else
    set_last_error("The ggml-vulkan backend is not available in this build.");
    return 0;
#endif
}

TSG_EXPORT int TSGgml_GetVulkanDeviceDescription(int deviceIndex, char* description, int descriptionSize)
{
    clear_last_error();
    if (description == nullptr || descriptionSize <= 0)
    {
        set_last_error("Invalid description buffer.");
        return 0;
    }
#if defined(GGML_USE_VULKAN)
    if (deviceIndex < 0 || deviceIndex >= vk_device_count_guarded())
    {
        set_last_error("Vulkan device index " + std::to_string(deviceIndex) + " is out of range.");
        return 0;
    }
    ggml_backend_vk_get_device_description(deviceIndex, description, static_cast<size_t>(descriptionSize));
    return 1;
#else
    (void) deviceIndex;
    set_last_error("The ggml-vulkan backend is not available in this build.");
    return 0;
#endif
}

TSG_EXPORT void* TSGgml_AlignedAlloc(size_t size)
{
    if (size == 0)
        return nullptr;
    const size_t alignment = 16384;
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(size, alignment);
#else
    if (posix_memalign(&ptr, alignment, size) != 0)
        return nullptr;
#endif
    return ptr;
}

TSG_EXPORT void TSGgml_AlignedFree(void* ptr)
{
    if (ptr == nullptr)
        return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

// Tensor-parallel graphs held across calls, defined in their own kernels.
// TSGgml_Shutdown releases them while the backends are still alive.
extern "C" void TSGgml_Qwen35GdnDropTpGraphs();
extern "C" void TSGgml_ReleaseFusedFfnTpGraphs();
extern "C" void TSGgml_DFlashResetCaches();

// The graph caches every family keeps by shape or by host address (persistent decode and draft graphs, prefill and
// paged-attention sessions, per-rank graphs, vendor library workspaces, the Q4_K GEMM's derived weights): dropped when a
// model releases its memory, so none replays over a device copy that went with it or that a later model's bytes now
// occupy. None holds state a live model needs: each rebuilds on its next call.
TSG_EXPORT void TSGgml_ResetSharedGraphCaches()
{
    host_read_barrier();
    // Drop the persistent graphs first: they bind weights resident by host pointer (shared via
    // these caches), so freeing the caches below would leave them pointing at freed device
    // memory. The persistent graphs TSGgml_InvalidateHostBuffer drops when
    // it frees ONE device copy; this wipe frees all of them. They used to survive a
    // model unload until TSGgml_Shutdown. Their keys are raw host addresses (DFlash:
    // drafter weight + ring row, Gemma 4: norm weight + KV), so a model
    // loaded afterwards whose allocations landed on the old addresses replayed a graph
    // bound to freed MTLBuffers. Each rebuilds on its next call.
    TSGgml_DFlashResetCaches();
    // Per-shape graphs that hold no state between calls, so another live model
    // simply rebuilds its own. Nothing else released them before thread or
    // process teardown, where freeing a CUDA buffer aborts on Windows (see
    // ThreadCacheRegistry in ggml_ops_internal.h).
    tsg::free_prefill_attn_sessions();
    tsg::free_paged_attn_sessions();
    TSGgml_Qwen35GdnDropTpGraphs();
    // The vendor convolution library holds a handle, its engine tables and a
    // workspace on the device. The VAE ENCODER runs before the DiT, so leaving them
    // resident charges the whole denoise for memory only the decode needs.
#if defined(TSG_HAVE_CUDNN)
    tsg_cudnn_conv2d_release();
    tsg_cudnn_sdpa_release();
#endif
#if defined(TSG_GGML_USE_CUDA)
    tsg_cuda_q4k_gemm_release();
    tsg::cuda_int8_rot_release();
#endif
}

TSG_EXPORT void TSGgml_ClearHostBufferCache()
{
    // Everything below frees buffers a deferred command buffer may still be reading
    // (see TSGgml_ReleaseReuseComputeBuffers). Two atomic loads and no write when
    // nothing is pending. The whole-process wipe: every model's device copies go, so only the last model of the process
    // (ModelBase.Dispose), a component that holds the only model, or backend shutdown may call it; a model that leaves
    // others live releases its own memory instead (TSGgml_ReleaseHostRanges).
    host_read_barrier();
    TSGgml_ResetSharedGraphCaches();
    forget_cache_keys();
    // ggml-cpu's repacked weight copies and the packed INT4 ones (graphs still bound to one keep it until they are freed).
    tsg::cpu_repack_clear();
    tsg::int4_groups_clear();
    tsg::int8_rot_clear();
    // Host-MoE streaming page-locks the expert stacks it streams (cudaHostRegister
    // on the GGUF mapping, or on a private copy of it). Like everything else here
    // the release is process-wide. Left registered, a model's ranges outlive its
    // unload: the driver keeps them for addresses a later mapping reuses, and the
    // next copy from there fails with cudaErrorInvalidValue (a second model in one
    // test process did exactly that). A model still loaded locks its ranges again
    // at its next streamed prefill.
    tsg::host_pin_release_all();
    // The prompt conveyor's file sources keyed by mapped addresses (tsg::moe_mapped_sources_forget).
    tsg::moe_mapped_sources_forget_all();
    tsg::moe_whole_layer_stacks_forget_all();

    // Every rank owns its own device copies; clear all of them.
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        {
            std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
            for (auto& [ptr, cached] : g_preloaded_buffer_cache)
            {
                tsg::note_device_copy_freeing(cached.buffer);
                ggml_backend_buffer_free(cached.buffer);
            }
            g_preloaded_buffer_cache.clear();
        }

        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            for (auto& [ptr, cached] : g_host_buffer_cache)
                release_cached_buffer_locked(cached);
            g_host_buffer_cache.clear();
            g_shared_buffer_refs.clear();
            tsg::note_cached_buffer_released(nullptr);
            g_offloadable_lru.clear();
            g_offloadable_lru_map.clear();
            g_offloadable_resident_bytes = 0;
            g_device_copy_resident_bytes = 0;
            // The budget belongs to the model whose load configured it (model
            // unload clears this cache); don't let it leak onto the next model.
            g_device_copy_budget_bytes = 0;
        }
    }
}

// Tear down the process-global GGML backend and any state that holds device
// resource references. Must be called before the process's C runtime
// finalisers run. The .NET host wires this onto AppDomain.ProcessExit /
// IHostApplicationLifetime.ApplicationStopped so SIGINT-driven shutdowns
// reach it.
//
// Why this exists: on macOS the ggml-metal backend's device singleton is a
// C++ static unique_ptr whose deleter asserts that the device's resource set
// is empty (ggml-metal-device.m:608: GGML_ASSERT([rsets->data count] == 0)).
// Without an explicit free, g_backend (and the MTLBuffer wrappers it holds
// via g_host_buffer_cache / g_preloaded_buffer_cache) outlives the .NET host
// and the assertion fires inside __cxa_finalize_ranges, aborting the
// process. Freeing the backend here drains every Metal command buffer and
// releases the resource-set entries before the device deleter runs.
// One teardown at a time. TSGgml_Shutdown is reached from three places that can
// overlap: AgentAppHost.Dispose, the ProcessExit hook the app installs, and
// TSGgml_RecreateBackend on a recovery. Two of them inside ggml_backend_free on the
// same context at once is a double free, and "the user quit the app while it was
// rebuilding the engine" is an ordinary way to get there. Recursive, because the
// recreate holds it across its call to the shutdown.
static std::recursive_mutex g_teardown_mutex;

TSG_EXPORT void TSGgml_Shutdown()
{
    std::lock_guard<std::recursive_mutex> teardown(g_teardown_mutex);
#if defined(TSG_GGML_USE_METAL)
    // TensorSharp's own command buffers (tsg_metal_stream.h) read what is freed from here on. The backend does not wait for them,
    // and one that is held back is not even submitted yet.
    if (g_backend_type == BACKEND_TYPE_METAL)
    {
        host_read_barrier();
        tsg::metal_stream_reset();   // what failed there is not the next backend's to answer for
    }
#endif
    // Tear the TP communicator down first: it holds NCCL communicators and
    // pinned staging buffers that reference every rank's backend.
    tp_comm_free();
    forget_cache_keys();

    const int ranks = tsg::g_device_count.load(std::memory_order_acquire);
    for (int r = 0; r < ranks; ++r)
    {
        tsg::ScopedRank rank(r);
        {
            std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
            for (auto& [ptr, cached] : g_preloaded_buffer_cache)
            {
                tsg::note_device_copy_freeing(cached.buffer);
                ggml_backend_buffer_free(cached.buffer);
            }
            g_preloaded_buffer_cache.clear();
        }

        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            for (auto& [ptr, cached] : g_host_buffer_cache)
                release_cached_buffer_locked(cached);
            g_host_buffer_cache.clear();
            g_shared_buffer_refs.clear();
            g_offloadable_keys.clear();
            g_offloadable_lru.clear();
            g_offloadable_lru_map.clear();
            g_offloadable_resident_bytes = 0;
            g_offloadable_budget = 0;
            g_device_copy_resident_bytes = 0;
            g_device_copy_budget_bytes = 0;
        }
    }

    // Release the reusable per-graph compute buffer + gallocr before the backend
    // they were allocated from is torn down. Both free every rank's slot.
    free_reuse_compute_buffer();
    free_reuse_gallocr();
    // Tensor-parallel graphs parked between "build" and "execute", plus the
    // persistent per-rank decode graphs. They own backend buffers, and letting
    // static destructors free them after the CUDA driver has shut down aborts
    // the process ("CUDA error: driver shutting down").
    TSGgml_Qwen35GdnDropTpGraphs();
    TSGgml_ReleaseFusedFfnTpGraphs();
    // The whole-model graph caches: each parks a ggml context + backend buffer that must be released before the
    // backend is.
    TSGgml_DFlashResetCaches();
#if defined(TSG_GGML_USE_METAL)
    // MPS owns a separate command queue, staging buffers and compiled graphs.
    // Its release function waits for its mutex-protected synchronous invocation
    // before dropping them, independently of ggml's backend buffers.
    tsg_mps_conv2d_release();
    // The int8 products' kept weight rows and scratch (--diffusion-products int8, tsg_metal_w8a8.h).
    tsg::metal_wide_int8_release();
    // The INT4 products' and the grouped-query attention's scratch (tsg_metal_w4a8.h, tsg_metal_gqa_attn.h).
    tsg::metal_w4a8_release_scratch();
    tsg::metal_gqa_attention_release_scratch();
#endif
    // Their weights' device copies (tsg_int4_groups.h), before the backends go; the rotated INT8 rows too (tsg_int8_rot.h).
    tsg::int4_groups_clear();
    tsg::int8_rot_clear();
#if defined(TSG_HAVE_CUDNN)
    // cuDNN owns a device handle and scratch independently of ggml. Release
    // them before backend teardown, including callers that skip model disposal.
    tsg_cudnn_conv2d_release();
    tsg_cudnn_sdpa_release();
#endif
#if defined(TSG_GGML_USE_CUDA)
    tsg_cuda_q4k_gemm_release();
    tsg::cuda_int8_rot_release();
#endif
    // Release every thread's cached prefill-attention and paged-attention
    // sessions, including those of threads that have exited, while their
    // backends and the CUDA driver are alive. They are owned by a process-wide
    // registry (ThreadCacheRegistry in ggml_ops_internal.h), so nothing frees them
    // at thread or process exit; a thread still inside a call finishes it first.
    free_prefill_attn_sessions();
    free_paged_attn_sessions();
    // MoE CPU offload keeps a persistent ggml CPU backend (and its worker thread
    // pool) for the host-side expert matmuls. It is independent of g_backend, so
    // it has to be released explicitly or the threads outlive the shutdown.
    tsg::moe_ffn_host_release();
    // Accelerator expert tiers hold device buffers (Metal residency sets) that
    // must go before the backend and device do.
    tsg::moe_stage_prefetch_release();
    tsg::moe_hot_tier_release();
    tsg::host_expert_io_release();
    tsg::bonsai_clear_backend();
    tsg::free_spark_float32_backends();

    for (int r = 0; r < ranks; ++r)
    {
        tsg::ScopedRank rank(r);
        if (g_backend != nullptr)
        {
            tsg::sync_backend(g_backend);
            ggml_backend_free(g_backend);
            g_backend = nullptr;
        }
        tsg::dev(r).device_index = -1;
    }
    tsg::cpu_repack_clear();
    // After the backend: a CPU backend still references its pool until it is freed.
    tsg::cpu_pools_forget_all();
    for (ggml_threadpool_t pool : tsg::g_cpu_pools)
        ggml_threadpool_free(pool);
    tsg::g_cpu_pools.clear();
    tsg::g_device_count.store(1, std::memory_order_release);
    tsg::g_live_multi_device_contexts.store(0, std::memory_order_release);
    tsg::g_device_epoch.fetch_add(1, std::memory_order_acq_rel);
    // Every backend was synchronized before it was freed above.
    g_pending_gpu_work.reset();
    forget_queued_states();
}

// Throw the GPU backend away and build it again, in this process.
//
// The failure this exists for belongs to iOS. An app that is not frontmost may not
// submit work to the GPU, and a command buffer committed a moment after the user
// swipes away comes back with
// kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted ("Insufficient
// Permission (to submit GPU work from background)"). ggml-metal's reaction is to
// latch has_error, and its own comment says the backend must be recreated to clear
// it -- so one badly-timed submission did not cost a token, it cost the model for the
// rest of the process. Every message after it failed too, and the only cure was
// force-quitting the app. On a phone that is the whole app.
//
// Reloading the weights was not enough and it took a device to show why: g_backend is
// a process global that a model load never touches, so the "repaired" engine was the
// same poisoned one with new weights in it. This is the missing half.
//
// The caller must release the loaded model FIRST. Its tensors live in buffers this
// frees, and freeing them twice is a crash rather than an error. The order that works
// is: unload the model, recreate the backend, load the model again.
//
// Returns 1 when a working backend is standing afterwards.
TSG_EXPORT int TSGgml_RecreateBackend()
{
    std::lock_guard<std::recursive_mutex> teardown(g_teardown_mutex);
    clear_last_error();

    const int backend_type = tsg::g_backend_type;
    if (backend_type == 0)
    {
        // Nothing was ever initialised, so there is nothing to repair and the next op
        // will build one anyway.
        return 1;
    }

    // The full teardown, reused rather than reimplemented: it drains every command
    // buffer, releases the caches that hold MTLBuffer wrappers, and frees the backend
    // in the order the Metal device's deleter asserts on.
    TSGgml_Shutdown();

    // Teardown collapses the device group to one rank. ScopedRank cleanup restores
    // this thread's former selection, which may now name a removed rank. Recreate
    // the single backend in slot zero before a later model rebuilds its group.
    // The caller has already unloaded its model and stopped its rank workers.
    tsg::g_active_rank = 0;

    {
        std::lock_guard<std::mutex> guard(tsg::g_backend_init_mutex);
        tsg::g_backend_initialized = false;
    }
    // Shutdown leaves the TYPE alone on purpose; the app is not switching backends,
    // it is replacing the one it has with an identical, healthy one.
    tsg::g_backend_type = backend_type;

    // Cleared only here. Anything latched belonged to the backend that has just been
    // freed, and keeping it would make the new one look broken from its first graph.
    tsg::forget_backend_failure();

    if (!tsg::ensure_backend(backend_type))
        return 0;
    return 1;
}

// Release the reusable per-graph compute buffer + gallocr WITHOUT tearing down the
// backend. The diffusion denoise loops (Qwen-Image-2.1, Wan) grow the persistent reuse
// gallocr; at high resolution that buffer grows to a few GB and would otherwise stay
// resident through the final VAE decode, competing with its im2col scratch for the
// (19 GB) Metal working set. The pipeline calls this after the denoise loop, before
// Vae.Decode, to hand that scratch back; the next graph re-creates the gallocr on demand.
// The device bytes the shared compute arenas of the active rank hold now, for a caller that accounts device memory: [0] the
// one-shot graphs' reused allocator (a prompt step's arena), [1] the per-op reuse buffer, [2] the MoE-offload streaming
// graphs' allocator, [3] 0 (no graph slot keeps an arena). Returns how many entries it wrote.
TSG_EXPORT int TSGgml_SharedArenaBytes(long long* out, int capacity)
{
    if (out == nullptr || capacity <= 0) return 0;
    long long values[4] = {};
    {
        auto& slot = g_reuse_gallocr_slots[::tsg::g_active_rank];
        std::lock_guard<std::mutex> lock(slot.mutex);
        if (slot.gallocr != nullptr && slot.backend == g_backend)
            values[0] = static_cast<long long>(ggml_gallocr_get_buffer_size(slot.gallocr, 0));
    }
    {
        auto& slot = g_reuse_compute_slots[::tsg::g_active_rank];
        std::lock_guard<std::mutex> lock(slot.mutex);
        values[1] = slot.buf != nullptr ? static_cast<long long>(slot.size) : 0;
    }
    {
        auto& slot = g_moe_stream_gallocr_slots[::tsg::g_active_rank];
        std::lock_guard<std::mutex> lock(slot.mutex);
        if (slot.gallocr != nullptr && slot.backend == g_backend)
            values[2] = static_cast<long long>(ggml_gallocr_get_buffer_size(slot.gallocr, 0));
    }
    const int n = capacity < 4 ? capacity : 4;
    for (int i = 0; i < n; ++i) out[i] = values[i];
    return n;
}

// Frees the MoE-offload streaming graphs' allocator (tsg::release_moe_stream_gallocr) and returns the bytes freed: what a
// caller that is about to need device memory (a concurrent request's state, a run's compute) can get back first. Called
// between steps.
TSG_EXPORT long long TSGgml_ReleaseKeptArenas()
{
    return tsg::release_moe_stream_gallocr();
}

// TSGgml_SharedArenaBytes for the device of `rank` (a mesh's tensor-parallel rank or layer-split stage), the calling thread's rank
// unchanged; 0 where that rank has no backend.
TSG_EXPORT int TSGgml_SharedArenaBytesOfRank(int rank, long long* out, int capacity)
{
    if (rank < 0 || rank >= tsg::TSG_MAX_DEVICES || rank >= tsg::g_device_count.load(std::memory_order_acquire)
        || tsg::dev(rank).backend == nullptr)
        return 0;
    tsg::ScopedRank scoped(rank);
    return TSGgml_SharedArenaBytes(out, capacity);
}

TSG_EXPORT void TSGgml_ReleaseReuseComputeBuffers()
{
    // Drain first. Under async compute the last graph's command buffer is still
    // reading the very scratch this frees, and Metal commits that read whenever
    // it gets round to it - long after the free returned. The barrier is two
    // atomic loads and no write when nothing was deferred.
    host_read_barrier();
    free_reuse_compute_buffer();
    free_reuse_gallocr();
    // MiniMax-H3's CUDA attention and projection scratch (~3 GB at 20k tokens) is
    // phase scratch too; both re-create it on their next call.
#if defined(TSG_HAVE_CUDNN)
    tsg_cudnn_sdpa_release();
#endif
#if defined(TSG_GGML_USE_CUDA)
    tsg_cuda_q4k_gemm_release();
    tsg::cuda_int8_rot_release();
#endif
#if defined(TSG_GGML_USE_METAL)
    // Explicit phase/model scratch release also returns the vendor convolution
    // staging allocations; preserve reuse within a VAE encode/decode phase.
    tsg_mps_conv2d_release();
    // The int8 products' kept weight rows and scratch (--diffusion-products int8, tsg_metal_w8a8.h).
    tsg::metal_wide_int8_release();
    // The INT4 products' and the grouped-query attention's scratch (tsg_metal_w4a8.h, tsg_metal_gqa_attn.h).
    tsg::metal_w4a8_release_scratch();
    tsg::metal_gqa_attention_release_scratch();
#endif
}

// Mark a host data pointer as eligible for the MoE expert offload LRU.
// Once registered, subsequent cache lookups for that pointer update an LRU,
// and cache misses that grow the resident byte total beyond the configured
// budget trigger eviction from the LRU tail. Registration is sticky — call
// TSGgml_ClearOffloadableState to reset (typically on model unload).
TSG_EXPORT void TSGgml_RegisterOffloadable(void* key)
{
    if (key == nullptr)
        return;
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        g_offloadable_keys.insert(key);
    }
}

// Set the byte ceiling for offloadable cache residency. Zero (or negative)
// disables eviction (registered entries still participate in the LRU but
// nothing is freed).
TSG_EXPORT void TSGgml_SetOffloadableBudget(int64_t bytes)
{
    // Per-rank budget: each GPU holds its own slice of the expert weights, so
    // the caller's ceiling applies to every rank independently.
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        g_offloadable_budget = bytes > 0 ? bytes : 0;
        offloadable_evict_to_budget_locked();
    }
}

// Clear the offloadable registry, LRU, and byte accounting. Does NOT touch
// the underlying CachedHostBuffer entries — they remain reachable via
// g_host_buffer_cache and will be freed by TSGgml_ClearHostBufferCache or
// when the process exits.
TSG_EXPORT void TSGgml_ClearOffloadableState()
{
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        g_offloadable_keys.clear();
        g_offloadable_lru.clear();
        g_offloadable_lru_map.clear();
        g_offloadable_resident_bytes = 0;
        g_offloadable_budget = 0;
    }
}

#if !defined(TSG_GGML_USE_CUDA)
// A build without CUDA has no contexts to open (tsg_cuda_contexts.cu) and no kernels to load.
TSG_EXPORT int TSGgml_OpenCudaContexts(const int* devices, int count)
{
    (void)devices; (void)count;
    return 0;
}

TSG_EXPORT void TSGgml_PrepareCudaEnvironment() {}

// tsg_cuda_kernels_ahead.cu
TSG_EXPORT int TSGgml_CudaKernelsUsed(std::int64_t* offsets, int capacity)
{
    (void)offsets; (void)capacity;
    return 0;
}

TSG_EXPORT int TSGgml_LoadCudaKernels(int device, const std::int64_t* offsets, int count)
{
    (void)device; (void)offsets; (void)count;
    return 0;
}
#endif

namespace
{
#if defined(TSG_GGML_USE_CUDA)
    struct CudaDevice
    {
        int ordinal;                // -1: ask ggml
        std::size_t dedicated;      // the adapter's own memory in bytes, 0 when not known
    };

    // Bytes of memory that belong to the adapter behind a CUDA ordinal, or 0 where
    // that cannot be told: off Windows, or for a device no display adapter matches
    // (one outside WDDM has no LUID).
    std::size_t adapter_dedicated_bytes(int ordinal)
    {
#if defined(_WIN32)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, ordinal) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return 0;
        }
        IDXGIFactory1* factory = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || factory == nullptr)
            return 0;
        std::size_t dedicated = 0;
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; dedicated == 0 && factory->EnumAdapters1(i, &adapter) == S_OK; ++i)
        {
            DXGI_ADAPTER_DESC1 desc{};
            static_assert(sizeof(desc.AdapterLuid) == sizeof(prop.luid), "adapter LUID size");
            if (SUCCEEDED(adapter->GetDesc1(&desc))
                && std::memcmp(&desc.AdapterLuid, prop.luid, sizeof(prop.luid)) == 0)
                dedicated = desc.DedicatedVideoMemory;
            adapter->Release();
            adapter = nullptr;
        }
        factory->Release();
        return dedicated;
#else
        (void)ordinal;
        return 0;
#endif
    }
#endif

#if defined(TSG_GGML_USE_CUDA)
    // The CUDA ordinal of a ggml-cuda device that has a GPU (or a MIG instance) of its own, or -1. ggml-cuda registers
    // its devices in CUDA's order; their bus ids only confirm it. Looked up by the bus id alone, the two MIG instances
    // of one GPU were both its first: a layer split over them read the first one's free memory for each stage and cut
    // its prompt steps to that.
    int cuda_ordinal_of(ggml_backend_dev_t dev, const char* bus_id)
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const int count = reg != nullptr ? static_cast<int>(ggml_backend_reg_dev_count(reg)) : 0;
        for (int i = 0; i < count; ++i)
        {
            if (ggml_backend_reg_dev_get(reg, static_cast<std::size_t>(i)) != dev) continue;
            char of[32] = {};
            if (cudaDeviceGetPCIBusId(of, sizeof(of), i) != cudaSuccess)
            {
                (void)cudaGetLastError();
                break;
            }
            bool same = std::strlen(of) == std::strlen(bus_id);
            for (std::size_t c = 0; same && of[c] != 0; ++c)
                same = std::tolower(static_cast<unsigned char>(of[c])) == std::tolower(static_cast<unsigned char>(bus_id[c]));
            if (same) return i;
            break;
        }
        int resolved = -1;
        if (cudaDeviceGetByPCIBusId(&resolved, bus_id) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return -1;
        }
        return resolved;
    }
#endif

    // cudaMemGetInfo for a discrete CUDA device, or false where ggml's query must
    // answer. On Linux ggml's query also runs cudaGetDeviceProperties (~1.7 ms) to
    // detect a unified-memory device, and the serving path asks for free VRAM
    // around every request; that property cannot change, so it is resolved once.
    bool try_discrete_cuda_memory(ggml_backend_dev_t dev, std::size_t& free_sz, std::size_t& total_sz)
    {
#if defined(TSG_GGML_USE_CUDA)
        if (g_backend_type != BACKEND_TYPE_CUDA)
            return false;
        static std::mutex mutex;
        static std::unordered_map<ggml_backend_dev_t, CudaDevice> devices;
        int ordinal = -1;
        std::size_t dedicated = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = devices.find(dev);
            if (it == devices.end())
            {
                int resolved = -1;
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(dev, &props);
                // ggml reports system memory for unified-memory devices and when
                // GGML_CUDA_ENABLE_UNIFIED_MEMORY is set; a virtual device id
                // ("<bus id>-vN") shares its GPU. Leave all of those to ggml.
                // On Windows ggml has no such report: an integrated device gets the same
                // cudaMemGetInfo reading a discrete one does, system memory counted in,
                // so it is corrected by its adapter's own memory below as well.
#if defined(_WIN32)
                const bool measured = props.type == GGML_BACKEND_DEVICE_TYPE_GPU || props.type == GGML_BACKEND_DEVICE_TYPE_IGPU;
#else
                const bool measured = props.type == GGML_BACKEND_DEVICE_TYPE_GPU;
#endif
                if (measured && props.device_id != nullptr
                    && std::strstr(props.device_id, "-v") == nullptr
                    && std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") == nullptr)
                    resolved = cuda_ordinal_of(dev, props.device_id);
                it = devices.emplace(dev, CudaDevice{ resolved, resolved >= 0 ? adapter_dedicated_bytes(resolved) : 0 }).first;
            }
            ordinal = it->second.ordinal;
            dedicated = it->second.dedicated;
        }
        if (ordinal < 0)
            return false;
        int previous = -1;
        if (cudaGetDevice(&previous) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }
        if (previous != ordinal && cudaSetDevice(ordinal) != cudaSuccess)
        {
            (void)cudaGetLastError();
            return false;
        }
        const bool ok = cudaMemGetInfo(&free_sz, &total_sz) == cudaSuccess;
        if (!ok)
            (void)cudaGetLastError();
        // Under WDDM the reading can also count the system memory the driver may back
        // device allocations with. A device whose own memory is full then still shows
        // room, and what lands there runs at system-memory speed. Report the adapter's
        // own memory, less everything in use. A device with little memory of its own
        // lives in system memory altogether, and its reading stands.
        if (ok && dedicated < total_sz && dedicated >= total_sz / 2)
        {
            const std::size_t used = total_sz - free_sz;
            total_sz = dedicated;
            free_sz = used < dedicated ? dedicated - used : 0;
        }
        if (previous != ordinal)
            cudaSetDevice(previous);
        return ok;
#else
        (void)dev; (void)free_sz; (void)total_sz;
        return false;
#endif
    }
}

// Current free/total memory of the active backend's device, in bytes. For the
// CUDA backend this is physical VRAM; C# uses it to size weight preloading and
// the device-copy budget so VRAM is never oversubscribed. Returns 0 on failure
// (e.g. CPU backend), leaving free/total untouched.
TSG_EXPORT int TSGgml_DeviceMemoryInfo(int64_t* free_bytes, int64_t* total_bytes)
{
    if (!ensure_backend() || free_bytes == nullptr || total_bytes == nullptr)
        return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    if (dev == nullptr)
        return 0;
    std::size_t free_sz = 0, total_sz = 0;
    if (!try_discrete_cuda_memory(dev, free_sz, total_sz) && !tsg::try_vulkan_device_memory(dev, free_sz, total_sz))
        ggml_backend_dev_memory(dev, &free_sz, &total_sz);
    if (total_sz == 0)
        return 0;
    *free_bytes = static_cast<int64_t>(free_sz);
    *total_bytes = static_cast<int64_t>(total_sz);
    return 1;
}


// TSGgml_DeviceMemoryInfo for the device of `rank` (a tensor-parallel rank's or a layer-split stage's GPU), the calling thread's
// rank unchanged. 0 where that rank has no backend yet (nothing is initialized for it here).
TSG_EXPORT int TSGgml_DeviceMemoryInfoOfRank(int rank, int64_t* free_bytes, int64_t* total_bytes)
{
    if (rank < 0 || rank >= TSG_MAX_DEVICES || rank >= tsg::g_device_count.load(std::memory_order_acquire)
        || tsg::dev(rank).backend == nullptr)
        return 0;
    tsg::ScopedRank scoped(rank);
    return TSGgml_DeviceMemoryInfo(free_bytes, total_bytes);
}

TSG_EXPORT void TSGgml_InvalidateHostBuffer(void* ptr)
{
#if defined(TSG_GGML_USE_METAL)
    // A command buffer keeps no reference to the copy it uses, and a recurrent state's commit may still be queued on it.
    if (g_backend_type == BACKEND_TYPE_METAL) host_read_barrier_for(ptr, 1);
#endif
    // The same host pointer can be resident on several ranks (a replicated
    // weight, or an activation the TP forward round-robins); drop all of them.
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        invalidate_cached_buffer(ptr);
    }

    tsg::moe_hot_tier_on_drop(ptr);
    tsg::host_expert_io_on_release(reinterpret_cast<std::uintptr_t>(ptr), reinterpret_cast<std::uintptr_t>(ptr));
}


// One owner releases its host memory - a model's GGUF mappings, its memory pool's blocks, buffers it allocated
// ([bases[i], bases[i] + lengths[i])) - and the opaque cache keys of its preloaded weights (`keys`): drop everything kept
// for those bytes on every rank, and nothing else. TSGgml_InvalidateHostBuffer for each device copy keyed inside the
// ranges (or by one of the keys), as for one key; then each module's entries for host bytes inside the ranges (ggml-cpu
// repacks, tensor-parallel meta residents, MoE hot tiers, host-expert files, Qwen-Image-2.1 graphs, page locks,
// offloadable registrations, cache-key resolutions). Another live model keeps its device copies, the plans bound to them
// and its device-resident state: TSGgml_ClearHostBufferCache frees all of them, which only the last owner may do. Returns
// how many device copies were dropped.
TSG_EXPORT int TSGgml_ReleaseHostRanges(const void* const* bases, const std::uint64_t* lengths, int nranges,
                                        void* const* keys, int nkeys)
{
    try
    {
        host_read_barrier();
        tsg::HostRanges ranges;
        for (int i = 0; i < nranges; ++i) ranges.add(bases[i], lengths[i]);
        ranges.seal();
        std::unordered_set<const void*> explicit_keys;
        for (int i = 0; i < nkeys; ++i) if (keys[i] != nullptr) explicit_keys.insert(keys[i]);

        // The keys of every device copy (and zero-copy wrap) this owner's bytes have, on every rank.
        std::vector<void*> drop;
        for (const void* k : explicit_keys) drop.push_back(const_cast<void*>(k));
        tsg::forget_cache_keys_of(ranges, explicit_keys, drop);
        for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
        {
            tsg::ScopedRank rank(r);
            {
                std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
                for (const auto& [ptr, cached] : g_preloaded_buffer_cache)
                    if (ranges.contains(ptr)) drop.push_back(ptr);
            }
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            for (const auto& [ptr, cached] : g_host_buffer_cache)
                if (ranges.contains(ptr)) drop.push_back(ptr);
            // Offloadable registrations of these bytes (their copies go below; an unregistered key never had one).
            for (auto it = g_offloadable_keys.begin(); it != g_offloadable_keys.end();)
            {
                if (!ranges.contains(*it)) { ++it; continue; }
                tsg::offloadable_lru_remove_locked(*it);
                it = g_offloadable_keys.erase(it);
            }
        }
        std::sort(drop.begin(), drop.end());
        drop.erase(std::unique(drop.begin(), drop.end()), drop.end());
        int dropped = 0;
        for (void* key : drop)
        {
            bool had = false;
            for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire) && !had; ++r)
            {
                tsg::ScopedRank rank(r);
                std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
                had = g_host_buffer_cache.count(key) != 0;
            }
            TSGgml_InvalidateHostBuffer(key);
            dropped += had ? 1 : 0;
        }

        tsg::cpu_repack_forget_ranges(ranges.spans);
        tsg::int4_groups_forget_ranges(ranges.spans);
        tsg::int8_rot_forget_ranges(ranges.spans);
        tsg::moe_hot_tier_drop_ranges(ranges);
        for (const auto& span : ranges.spans) tsg::host_expert_io_on_release(span.first, span.second);
        tsg::host_pin_release_ranges(ranges.spans);
        tsg::moe_mapped_sources_forget(ranges.spans);
        tsg::moe_whole_layer_stacks_forget(ranges.spans);
        clear_last_error();
        return dropped;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
}

// A block of host memory goes back to the system (GgmlMemoryPool), and its addresses may be the next mapping's: what is kept for its bytes,
// a device copy or a zero-copy wrap keyed inside [base, base + bytes) on any rank, goes first. Left behind, whatever was mapped there next
// found it under its own key, took a copy of the same size for its own newest bytes and a wrap for its own pages. Called for every such
// block, so it looks at the buffer caches alone; an owner that releases all it has calls TSGgml_ReleaseHostRanges. Returns how many went.
TSG_EXPORT int TSGgml_ForgetHostBlock(const void* base, std::uint64_t bytes)
{
    if (base == nullptr || bytes == 0) return 0;
    try
    {
        const auto from = reinterpret_cast<std::uintptr_t>(base);
        std::vector<void*> keys;
        for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
        {
            tsg::ScopedRank rank(r);
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            for (const auto& [ptr, cached] : g_host_buffer_cache)
                if (reinterpret_cast<std::uintptr_t>(ptr) - from < bytes) keys.push_back(ptr);
        }
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (void* key : keys) TSGgml_InvalidateHostBuffer(key);
        return static_cast<int>(keys.size());
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return -1;
    }
}

// Host bytes the host-expert streams hold page-locked (cudaHostRegister by host_pin_range), process total; 0 off CUDA.
TSG_EXPORT long long TSGgml_HostPinnedBytes()
{
    return static_cast<long long>(tsg::host_pinned_bytes());
}

TSG_EXPORT int TSGgml_SyncHostBuffer(void* ptr, size_t size)
{
    // Queued work (an overlapped graph step, Metal's lazy sync) may still write what this downloads.
    host_read_barrier();
    bool any = false;
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        any |= sync_cached_buffer_to_host(ptr, size);
    }
    if (any)
    {
        clear_last_error();
        return 1;
    }
    set_last_error("Failed to synchronize cached GGML device buffer back to host memory.");
    return 0;
}

// Range variants of TSGgml_SyncHostBuffer / re-upload, for a caller that edits a
// FEW rows of a large cached tensor on the host - Gemma 4 restoring the sliding-
// window rows a rejected speculative verify evicted. The whole-buffer pair
// (sync everything down, invalidate, re-upload everything on the next bind)
// moved the entire K/V cache for a 16 KB edit; these move only the ranges. A
// tensor with no device copy (a zero-copy host wrap, or a CPU backend) needs
// nothing: its host memory IS what the device reads.
static bool cached_buffer_ranges(void* base, const std::int64_t* offsets, const std::int64_t* lengths, int count, bool to_host)
{
    if (base == nullptr || count <= 0)
        return true;

    ggml_backend_buffer_t buffer = nullptr;
    std::size_t buffer_offset = 0;
    tsg::CachedBufferMode mode = tsg::CachedBufferMode::HostPtr;
    std::size_t cached_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        auto it = g_host_buffer_cache.find(base);
        if (it == g_host_buffer_cache.end())
            return true;
        buffer = it->second.buffer;
        buffer_offset = it->second.offset;
        mode = it->second.mode;
        cached_bytes = it->second.bytes;
    }
    if (mode != tsg::CachedBufferMode::DeviceCopy || buffer == nullptr)
        return true;

    for (int i = 0; i < count; ++i)
    {
        if (offsets[i] < 0 || lengths[i] < 0 ||
            static_cast<std::size_t>(offsets[i] + lengths[i]) > cached_bytes)
        {
            // The cached copy belongs to a previous, smaller occupant of this host
            // address (a K/V resize); the next bind rebuilds it from host memory.
            return true;
        }
    }

    tsg::PooledContextHandle context;
    if (!context.init(64 * 1024))
        return false;
    ggml_tensor* tensor = ggml_new_tensor_1d(context.value, GGML_TYPE_I8, static_cast<std::int64_t>(cached_bytes));
    if (tensor == nullptr)
        return false;
    void* addr = ggml_backend_buffer_get_base(buffer);
    if (addr != nullptr)
        addr = static_cast<char*>(addr) + buffer_offset;
    if (addr == nullptr)
        return false;
    if (ggml_backend_tensor_alloc(buffer, tensor, addr) != GGML_STATUS_SUCCESS)
        return false;

    if (to_host)
        tsg::prefault_host_ranges(base, offsets, lengths, count);
    // Pending GPU work may still be writing (or reading) this buffer; drain it
    // before touching the bytes either way.
    tsg::host_read_barrier();
    for (int i = 0; i < count; ++i)
    {
        if (lengths[i] == 0)
            continue;
        char* host = static_cast<char*>(base) + offsets[i];
        if (to_host)
            ggml_backend_tensor_get(tensor, host, static_cast<std::size_t>(offsets[i]), static_cast<std::size_t>(lengths[i]));
        else
            ggml_backend_tensor_set(tensor, host, static_cast<std::size_t>(offsets[i]), static_cast<std::size_t>(lengths[i]));
    }
    tsg::sync_backend(g_backend);
    return true;
}

TSG_EXPORT int TSGgml_SyncHostBufferRanges(void* ptr, const std::int64_t* offsets, const std::int64_t* lengths, int count)
{
    host_read_barrier();   // as TSGgml_SyncHostBuffer
    bool ok = true;
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        ok &= cached_buffer_ranges(ptr, offsets, lengths, count, /*to_host=*/true);
    }
    if (ok)
    {
        clear_last_error();
        return 1;
    }
    set_last_error("Failed to synchronize a range of a cached GGML device buffer back to host memory.");
    return 0;
}

// Downloads ranges of SRC's cached device copy into DST, another host buffer, at
// its own offsets: what the device holds, for tests, with SRC's own bytes left as
// they are. No barrier: the caller has waited for the work that wrote those ranges
// (TSGgml_HostReadBarrierFor: a recurrent state's commit may still be queued), and
// nothing may write them or free either side meanwhile. Single device only.
// 1 copied, 0 no matching device copy, -1 failure.
TSG_EXPORT int TSGgml_DownloadDeviceCopyRanges(const void* src_key, void* dst,
    const std::int64_t* src_offsets, const std::int64_t* dst_offsets, const std::int64_t* lengths, int count)
{
    try
    {
        if (src_key == nullptr || dst == nullptr || count <= 0 ||
            src_offsets == nullptr || dst_offsets == nullptr || lengths == nullptr)
            return 0;
        if (tsg::multi_device_live())
            return -1;
        ggml_backend_buffer_t buffer = nullptr;
        std::size_t buffer_offset = 0;
        tsg::CachedBufferMode mode = tsg::CachedBufferMode::HostPtr;
        std::size_t cached_bytes = 0;
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            auto it = g_host_buffer_cache.find(const_cast<void*>(src_key));
            if (it == g_host_buffer_cache.end())
                return 0;
            buffer = it->second.buffer;
            buffer_offset = it->second.offset;
            mode = it->second.mode;
            cached_bytes = it->second.bytes;
        }
        if (mode != tsg::CachedBufferMode::DeviceCopy || buffer == nullptr)
            return 0;
        for (int i = 0; i < count; ++i)
            if (src_offsets[i] < 0 || dst_offsets[i] < 0 || lengths[i] < 0 ||
                static_cast<std::size_t>(src_offsets[i] + lengths[i]) > cached_bytes)
                return 0;
        void* addr = ggml_backend_buffer_get_base(buffer);
        if (addr != nullptr)
            addr = static_cast<char*>(addr) + buffer_offset;
        if (addr == nullptr)
            return -1;
        ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, /*no_alloc=*/true };
        ggml_context* ctx = ggml_init(ip);
        if (ctx == nullptr)
            return -1;
        ggml_tensor* tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<std::int64_t>(cached_bytes));
        bool ok = tensor != nullptr && ggml_backend_tensor_alloc(buffer, tensor, addr) == GGML_STATUS_SUCCESS;
        if (ok)
        {
            tsg::prefault_host_ranges(dst, dst_offsets, lengths, count);
            for (int i = 0; i < count; ++i)
                if (lengths[i] > 0)
                    ggml_backend_tensor_get(tensor, static_cast<char*>(dst) + dst_offsets[i],
                        static_cast<std::size_t>(src_offsets[i]), static_cast<std::size_t>(lengths[i]));
        }
        ggml_free(ctx);
        return ok ? 1 : -1;
    }
    catch (...) { return -1; }
}

TSG_EXPORT int TSGgml_UploadHostBufferRanges(void* ptr, const std::int64_t* offsets, const std::int64_t* lengths, int count)
{
    bool ok = true;
    for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire); ++r)
    {
        tsg::ScopedRank rank(r);
        ok &= cached_buffer_ranges(ptr, offsets, lengths, count, /*to_host=*/false);
    }
    if (ok)
    {
        clear_last_error();
        return 1;
    }
    set_last_error("Failed to upload a range of host memory into a cached GGML device buffer.");
    return 0;
}

// Zero the existing device copies of host buffers (a recycled slot's recurrent states) on their own devices, through each owning
// buffer's memset (ggml_backend_tensor_memset; ggml-cuda and ggml-vulkan implement it, a buffer without one is written zeros through
// set_tensor, ggml's own fallback), so a reset uploads nothing. Every rank's cache is visited (a layer split keeps each stage's
// copies in its own device's cache). Keys without a device copy are skipped: their next bind uploads the host bytes, which the
// caller zeroes. Copies that lie beside each other are cleared together, the room behind a copy asked for whole with it (its
// slice of a shared allocation, TSGgml_ZeroDeviceCopies: nothing reads it): Qwen4-35B-A3B's states are 95 keys a slot, and each
// memset waits for its stream (ggml-cuda) or is a submission of its own (ggml-vulkan). Returns 1 and the number of ranges cleared
// when every listed copy on every rank was zeroed; 0 when a key's entry is not a device copy of at least that size, on any rank,
// in which case some ranks' copies may already be zeroed and the caller's ordinary reset rewrites all of them.
TSG_EXPORT int TSGgml_ZeroExistingDeviceCopies(void* const* keys, const std::int64_t* lengths, int count)
{
    if (keys == nullptr || lengths == nullptr || count <= 0)
        return 0;
    for (int i = 0; i < count; ++i)
        if (keys[i] == nullptr || lengths[i] <= 0)
            return 0;
#if defined(TSG_GGML_USE_CUDA) && defined(GGML_USE_CUDA)
    // ggml-cuda's memset selects the copy's device and leaves it selected: restore the caller's.
    int previous_device = -1;
    if (cudaGetDevice(&previous_device) != cudaSuccess)
        previous_device = -1;
#endif
    bool zeroed = true;
    int cleared = 0;
    try
    {
        tsg::host_read_barrier();
        struct Range { ggml_backend_buffer_t buffer; char* address; std::size_t bytes; };
        std::vector<Range> ranges;
        ranges.reserve(static_cast<std::size_t>(count));
        for (int r = 0; r < tsg::g_device_count.load(std::memory_order_acquire) && zeroed; ++r)
        {
            tsg::ScopedRank rank(r);
            // A layer-split step that was given up between two stages has left the first one's work queued, which writes the states it
            // carries: behind the zeros, which ggml-cuda sets on a stream of their own.
            if (g_backend != nullptr)
                tsg::sync_backend(g_backend);
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            ranges.clear();
            for (int i = 0; i < count; ++i)
            {
                auto it = g_host_buffer_cache.find(keys[i]);
                if (it == g_host_buffer_cache.end())
                    continue;
                const auto& entry = it->second;
                const auto bytes = static_cast<std::uint64_t>(lengths[i]);
                char* address = static_cast<char*>(tsg::cached_buffer_addr(entry));
                if (entry.mode != tsg::CachedBufferMode::DeviceCopy || entry.buffer == nullptr || bytes > entry.bytes
                    || address == nullptr)
                {
                    zeroed = false;
                    break;
                }
                char* base = static_cast<char*>(ggml_backend_buffer_get_base(entry.buffer));
                const std::size_t size = ggml_backend_buffer_get_size(entry.buffer);
                if (address < base || static_cast<std::size_t>(address - base) > size
                    || bytes > size - static_cast<std::size_t>(address - base))
                {
                    zeroed = false;
                    break;
                }
                std::size_t room = static_cast<std::size_t>(bytes);
                if (room == entry.bytes)
                    room = std::max(room, std::min(entry.buffer_size, size - static_cast<std::size_t>(address - base)));
                ranges.push_back({ entry.buffer, address, room });
            }
            if (!zeroed)
                break;
            std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
                return a.buffer != b.buffer ? std::less<>()(a.buffer, b.buffer) : std::less<>()(a.address, b.address);
            });
            std::size_t joined = 0;
            for (std::size_t i = 1; i < ranges.size(); ++i)
            {
                Range& last = ranges[joined];
                const Range& next = ranges[i];
                if (next.buffer == last.buffer && next.address <= last.address + last.bytes)
                    last.bytes = std::max(last.bytes, static_cast<std::size_t>(next.address - last.address) + next.bytes);
                else
                    ranges[++joined] = next;
            }
            if (!ranges.empty())
                ranges.resize(joined + 1);
            for (const Range& range : ranges)
            {
                ++cleared;
                // A byte tensor over the range, bound to the buffer that owns it (the backend memsets it on its own device).
                ggml_tensor view{};
                view.type = GGML_TYPE_I8;
                view.ne[0] = static_cast<std::int64_t>(range.bytes);
                view.ne[1] = view.ne[2] = view.ne[3] = 1;
                view.nb[0] = 1;
                view.nb[1] = view.nb[2] = view.nb[3] = range.bytes;
                view.buffer = range.buffer;
                view.data = range.address;
                ggml_backend_tensor_memset(&view, 0, 0, range.bytes);
            }
        }
    }
    catch (...) { zeroed = false; }
#if defined(TSG_GGML_USE_CUDA) && defined(GGML_USE_CUDA)
    if (previous_device >= 0)
        cudaSetDevice(previous_device);
#endif
    return zeroed ? 1 + cleared : 0;
}

// Apply a list of state slices to mirrors already held by the CUDA cache. A decline (0)
// leaves every destination alone, so the caller can run its original commit program.
// Once any launch is attempted, a failure (-1) is fatal to that commit.
TSG_EXPORT int TSGgml_CopyResidentF32State(const TsgResidentF32Copy* copies, int count)
{
#if defined(TSG_GGML_USE_CUDA) && defined(GGML_USE_CUDA)
    constexpr int MaxCopies = 512;
    ggml_backend_t backend = g_backend;
    if (copies == nullptr || count <= 0 || count > MaxCopies || backend == nullptr
        || tsg::multi_device_live() || !ggml_backend_is_cuda(backend))
        return 0;
    bool attempted = false;
    try
    {
        const std::uint64_t errors = g_ggml_error_count.load(std::memory_order_acquire);
        const bool drained = tsg::host_read_barrier();
        const auto type = ggml_backend_get_default_buffer_type(backend);
        std::array<TsgCudaResidentF32Copy, MaxCopies> resolved;
        struct AddressRange { std::uintptr_t begin, end; };
        std::array<AddressRange, MaxCopies> reads, writes;
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        auto resolve = [type](void* key, std::int64_t offset, std::uint64_t row_bytes, std::uint64_t rows,
                             std::int64_t stride, AddressRange& range) {
            if (key == nullptr || offset < 0 || stride < 0 || offset % 4 != 0 || stride % 4 != 0
                || (rows > 1 && static_cast<std::uint64_t>(stride) < row_bytes))
                return false;
            const auto it = g_host_buffer_cache.find(key);
            if (it == g_host_buffer_cache.end()) return false;
            const auto& entry = it->second;
            if (entry.mode != tsg::CachedBufferMode::DeviceCopy || entry.buffer == nullptr
                || ggml_backend_buffer_get_type(entry.buffer) != type)
                return false;

            const std::size_t size = ggml_backend_buffer_get_size(entry.buffer);
            if (entry.offset > size) return false;
            const std::uint64_t bytes = std::min(entry.bytes, size - entry.offset);
            const auto start = static_cast<std::uint64_t>(offset);
            if (start > bytes || row_bytes > bytes - start
                || (rows > 1 && rows - 1 > (bytes - start - row_bytes) / static_cast<std::uint64_t>(stride)))
                return false;

            const auto base = reinterpret_cast<std::uintptr_t>(tsg::cached_buffer_addr(entry));
            const std::uint64_t extent = start + (rows - 1) * static_cast<std::uint64_t>(stride) + row_bytes;
            if (base == 0 || base % 4 != 0 || extent > std::numeric_limits<std::uintptr_t>::max() - base)
                return false;
            range = { base + static_cast<std::uintptr_t>(start), base + static_cast<std::uintptr_t>(extent) };
            return true;
        };
        auto overlaps = [](const AddressRange& a, const AddressRange& b) {
            return a.begin < b.end && b.begin < a.end;
        };
        for (int i = 0; i < count; ++i)
        {
            const auto& copy = copies[i];
            if (copy.row_bytes <= 0 || copy.row_bytes % 4 != 0 || copy.rows <= 0) return 0;
            const auto width = static_cast<std::uint64_t>(copy.row_bytes);
            const auto rows = static_cast<std::uint64_t>(copy.rows);
            if (!resolve(copy.source, copy.source_offset, width, rows, copy.source_stride, reads[i])
                || !resolve(copy.target, copy.target_offset, width, rows, copy.target_stride, writes[i])
                || overlaps(reads[i], writes[i]))
                return 0;
            for (int j = 0; j < i; ++j)
                if (overlaps(writes[j], reads[i]) || overlaps(reads[j], writes[i]) || overlaps(writes[j], writes[i]))
                    return 0;

            const auto* source = reinterpret_cast<const char*>(reads[i].begin);
            auto* target = reinterpret_cast<char*>(writes[i].begin);
            if (rows == 1 || (copy.source_stride == copy.row_bytes && copy.target_stride == copy.row_bytes))
                resolved[i] = { source, target, width * rows, 1, 0, 0 };
            else
                resolved[i] = { source, target, width, rows, static_cast<std::uint64_t>(copy.source_stride),
                    static_cast<std::uint64_t>(copy.target_stride) };
        }

        // All ranges belong to the active device's default CUDA buffer type. Use its
        // ordinal from a resident pointer and order against any work on ggml's stream.
        if (!drained) tsg::sync_backend(backend);
        if (g_ggml_error_count.load(std::memory_order_acquire) != errors) return 0;
        cudaPointerAttributes attributes{};
        int previous = -1;
        if (cudaPointerGetAttributes(&attributes, resolved[0].source) != cudaSuccess
            || (attributes.type != cudaMemoryTypeDevice && attributes.type != cudaMemoryTypeManaged)
            || attributes.device < 0 || cudaGetDevice(&previous) != cudaSuccess)
            return 0;
        const bool switched = attributes.device != previous;
        if (switched && cudaSetDevice(attributes.device) != cudaSuccess) return 0;

        attempted = true;
        const cudaError_t status = tsg_cuda_copy_resident_f32(resolved.data(), count);
        const cudaError_t restored = switched ? cudaSetDevice(previous) : cudaSuccess;
        if (status != cudaSuccess || restored != cudaSuccess)
        {
            g_backend_compute_failed.store(true, std::memory_order_release);
            set_last_error(std::string("CUDA resident state copy failed: ")
                + cudaGetErrorString(status == cudaSuccess ? restored : status));
            return -1;
        }
        clear_last_error();
        return 1;
    }
    catch (...)
    {
        if (!attempted) return 0;
        g_backend_compute_failed.store(true, std::memory_order_release);
        set_last_error("CUDA resident state copy failed after launch.");
        return -1;
    }
#else
    (void)copies; (void)count;
    return 0;
#endif
}

// Copy row ranges into a host-keyed device copy, creating it WITHOUT uploading its
// own host bytes when absent. The source is either another key's resident device
// copy (src_is_host == false) or host memory (src_is_host == true). Either way the
// destination's host bytes are left untouched, so the caller owns the contract that
// the destination is device-authoritative until it synchronizes them back. When
// zero_dst != 0 the destination is cleared first so bytes outside the copied ranges
// read as zero. Single-device only. Returns 1 on success and 0 (nothing changed for
// an existing destination) otherwise.
static int copy_ranges_into_device_copy(
    const void* src, bool src_is_host, std::int64_t src_bytes, void* dst_key, std::int64_t dst_bytes,
    const std::int64_t* src_offsets, const std::int64_t* dst_offsets, const std::int64_t* lengths,
    int count, int zero_dst, const char* what)
{
    auto error = [what](const char* message) {
        set_last_error(std::string(what) + ": " + message);
        return 0;
    };
    if (src == nullptr || dst_key == nullptr || src == dst_key || src_bytes <= 0 || dst_bytes <= 0 ||
        count < 0 || (count > 0 && (src_offsets == nullptr || dst_offsets == nullptr || lengths == nullptr)))
        return error("invalid arguments.");
    if (!ensure_backend() || g_backend == nullptr || tsg::multi_device_live())
        return error("requires a single initialized device backend.");
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    if (dev == nullptr || !prefers_device_local_cache(dev))
        return error("backend has no device-local copies.");
    for (int i = 0; i < count; ++i)
    {
        if (src_offsets[i] < 0 || dst_offsets[i] < 0 || lengths[i] < 0 ||
            src_offsets[i] + lengths[i] > src_bytes || dst_offsets[i] + lengths[i] > dst_bytes)
            return error("range outside a buffer.");
    }

    ggml_backend_buffer_t src_buffer = nullptr;
    ggml_backend_buffer_t dst_buffer = nullptr;
    std::size_t src_offset = 0, dst_offset = 0;
    bool created = false;
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        if (!src_is_host)
        {
            auto source = g_host_buffer_cache.find(const_cast<void*>(src));
            if (source == g_host_buffer_cache.end() || source->second.mode != CachedBufferMode::DeviceCopy ||
                source->second.bytes != static_cast<std::size_t>(src_bytes) || source->second.buffer == nullptr)
                return error("source has no resident device copy.");
            src_buffer = source->second.buffer;
            src_offset = source->second.offset;
        }
        auto dst = g_host_buffer_cache.find(dst_key);
        if (dst != g_host_buffer_cache.end())
        {
            // Replacing a differently sized copy would free memory a persistent
            // graph may still reference; the caller's invalidating path owns that.
            if (dst->second.mode != CachedBufferMode::DeviceCopy ||
                dst->second.bytes != static_cast<std::size_t>(dst_bytes) || dst->second.buffer == nullptr)
                return error("destination has an incompatible cached buffer.");
            dst_buffer = dst->second.buffer;
            dst_offset = dst->second.offset;
        }
    }

    if (dst_buffer == nullptr)
    {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        if (buft == nullptr)
            return 0;
        // Later binds compare the typed tensor's allocation size, which can add
        // one padded row for quantized types; leave room for it.
        const std::size_t alloc_size = static_cast<std::size_t>(dst_bytes) + 4096;
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            if (g_device_copy_budget_bytes > 0 &&
                g_device_copy_resident_bytes + static_cast<std::int64_t>(alloc_size) > g_device_copy_budget_bytes)
                return error("device-copy budget exhausted.");
        }
        dst_buffer = ggml_backend_buft_alloc_buffer(buft, alloc_size);
        if (dst_buffer == nullptr)
            return error("device allocation failed.");
        ggml_backend_buffer_set_usage(dst_buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        created = true;
    }

    auto fail = [&](const char* message) {
        if (created)
            ggml_backend_buffer_free(dst_buffer);
        return error(message);
    };

    tsg::PooledContextHandle context;
    if (!context.init(64 * 1024))
        return fail("context allocation failed.");
    ggml_tensor* src_t = src_is_host ? nullptr : ggml_new_tensor_1d(context.value, GGML_TYPE_I8, src_bytes);
    ggml_tensor* dst_t = ggml_new_tensor_1d(context.value, GGML_TYPE_I8, dst_bytes);
    if ((!src_is_host && (src_t == nullptr ||
            ggml_backend_tensor_alloc(src_buffer, src_t,
                static_cast<char*>(ggml_backend_buffer_get_base(src_buffer)) + src_offset) != GGML_STATUS_SUCCESS)) ||
        dst_t == nullptr ||
        ggml_backend_tensor_alloc(dst_buffer, dst_t,
            static_cast<char*>(ggml_backend_buffer_get_base(dst_buffer)) + dst_offset) != GGML_STATUS_SUCCESS)
        return fail("binding the device buffers failed.");

    // Kernels still in flight may write the source rows or read the destination.
    tsg::host_read_barrier();
    tsg::sync_backend(g_backend);
    if (zero_dst != 0)
        ggml_backend_tensor_memset(dst_t, 0, 0, static_cast<std::size_t>(dst_bytes));
    for (int i = 0; i < count; ++i)
    {
        if (lengths[i] == 0)
            continue;
        if (src_is_host)
        {
            ggml_backend_tensor_set(dst_t, static_cast<const std::uint8_t*>(src) + src_offsets[i],
                static_cast<std::size_t>(dst_offsets[i]), static_cast<std::size_t>(lengths[i]));
            continue;
        }
        ggml_tensor* from = ggml_view_1d(context.value, src_t, lengths[i], static_cast<std::size_t>(src_offsets[i]));
        ggml_tensor* to = ggml_view_1d(context.value, dst_t, lengths[i], static_cast<std::size_t>(dst_offsets[i]));
        if (from == nullptr || to == nullptr ||
            ggml_backend_view_init(from) != GGML_STATUS_SUCCESS || ggml_backend_view_init(to) != GGML_STATUS_SUCCESS)
            return fail("view creation failed.");
        ggml_backend_tensor_copy(from, to);
    }
    tsg::sync_backend(g_backend);

    if (created)
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        if (g_host_buffer_cache.find(dst_key) != g_host_buffer_cache.end())
        {
            ggml_backend_buffer_free(dst_buffer);
            return error("destination was bound concurrently.");
        }
        g_host_buffer_cache[dst_key] = {
            dst_buffer, static_cast<std::size_t>(dst_bytes),
            ggml_backend_buffer_get_size(dst_buffer),
            CachedBufferMode::DeviceCopy
        };
        g_device_copy_resident_bytes += static_cast<std::int64_t>(ggml_backend_buffer_get_size(dst_buffer));
    }
    clear_last_error();
    return 1;
}

// Device-to-device copy between two host-keyed device copies, for prefix-cache
// checkpoints and clones whose source rows already live on the device. Copying
// through the host costs a download, a host copy and a re-upload of every row
// (gigabytes per long-context request); this moves only device memory. The source
// must have a resident DeviceCopy entry of exactly src_bytes.
TSG_EXPORT int TSGgml_CopyDeviceCopyRanges(
    void* src_key, std::int64_t src_bytes, void* dst_key, std::int64_t dst_bytes,
    const std::int64_t* src_offsets, const std::int64_t* dst_offsets, const std::int64_t* lengths,
    int count, int zero_dst)
{
    return copy_ranges_into_device_copy(src_key, /*src_is_host=*/false, src_bytes, dst_key, dst_bytes,
        src_offsets, dst_offsets, lengths, count, zero_dst, "copy_device_copy_ranges");
}

// Upload host row ranges straight into another key's device copy: a clone of a
// host-resident checkpoint lands on the device in one transfer, instead of a host
// copy of every row followed by the clone's own upload at its first bind.
TSG_EXPORT int TSGgml_UploadToDeviceCopyRanges(
    const void* src_host, std::int64_t src_bytes, void* dst_key, std::int64_t dst_bytes,
    const std::int64_t* src_offsets, const std::int64_t* dst_offsets, const std::int64_t* lengths,
    int count, int zero_dst)
{
    return copy_ranges_into_device_copy(src_host, /*src_is_host=*/true, src_bytes, dst_key, dst_bytes,
        src_offsets, dst_offsets, lengths, count, zero_dst, "upload_to_device_copy_ranges");
}

// Zero-filled device copies for `count` host keys at once, as slices of shared
// device buffers (one per run of keys up to the buffer type's max size): a new
// request slot's caches or states, whose host bytes are dead rows or zeros. Keyed
// one at a time (TSGgml_UploadToDeviceCopyRanges, zero_dst) each key cost an
// allocation, a memset and two backend syncs: ~80 per Qwen 3.5 slot, 0.7 ms each
// on ggml-vulkan. Keys that already have a cached buffer, or that alone exceed the
// buffer type's max size, are left alone and flagged in `skipped` for the caller's
// per-key path. Returns the number of keys given a shared slice, or -1 on failure
// (nothing registered). Works on the caller's active rank (TSGgml_SetActiveRank):
// its backend, its cache - a tensor-parallel rank primes its own share there.
TSG_EXPORT int TSGgml_ZeroDeviceCopies(void* const* keys, const std::int64_t* bytes, int count, std::uint8_t* skipped)
{
    if (keys == nullptr || bytes == nullptr || count <= 0)
        return 0;
    if (!ensure_backend() || g_backend == nullptr)
    {
        set_last_error("zero_device_copies: requires an initialized device backend on the active rank.");
        return -1;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    if (dev == nullptr || !prefers_device_local_cache(dev))
    {
        set_last_error("zero_device_copies: backend has no device-local copies.");
        return -1;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
    if (buft == nullptr)
        return -1;
    const std::size_t alignment = std::max<std::size_t>(ggml_backend_buft_get_alignment(buft), 256);
    const std::size_t max_size = ggml_backend_buft_get_max_size(buft);
    auto align_up = [alignment](std::size_t v) { return (v + alignment - 1) / alignment * alignment; };

    // The keys to place, each with room for one padded row past its bytes (later
    // binds compare a typed tensor's allocation size), as the per-key path leaves.
    std::vector<int> pending;
    std::vector<std::size_t> slice(static_cast<std::size_t>(count), 0);
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        for (int i = 0; i < count; ++i)
        {
            if (skipped != nullptr) skipped[i] = 0;
            if (keys[i] == nullptr || bytes[i] <= 0)
                continue;
            const std::size_t size = align_up(static_cast<std::size_t>(bytes[i]) + 4096);
            if (g_host_buffer_cache.find(keys[i]) != g_host_buffer_cache.end() || size > max_size)
            {
                if (skipped != nullptr) skipped[i] = 1;
                continue;
            }
            slice[static_cast<std::size_t>(i)] = size;
            pending.push_back(i);
        }
    }

    // Runs of keys that fit one buffer each.
    struct Group
    {
        std::size_t total = 0;
        std::vector<std::pair<int, std::size_t>> members;
        ggml_backend_buffer_t buffer = nullptr;
    };
    std::vector<Group> groups;
    for (int i : pending)
    {
        const std::size_t size = slice[static_cast<std::size_t>(i)];
        if (groups.empty() || groups.back().total + size > max_size)
            groups.emplace_back();
        groups.back().members.emplace_back(i, groups.back().total);
        groups.back().total += size;
    }
    std::size_t total = 0;
    for (const Group& g : groups) total += g.total;
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        if (g_device_copy_budget_bytes > 0 &&
            g_device_copy_resident_bytes + static_cast<std::int64_t>(total) > g_device_copy_budget_bytes)
        {
            set_last_error("zero_device_copies: device-copy budget exhausted.");
            return -1;
        }
    }
    for (Group& g : groups)
    {
        g.buffer = ggml_backend_buft_alloc_buffer(buft, g.total);
        if (g.buffer == nullptr)
        {
            for (Group& h : groups)
                if (h.buffer != nullptr) ggml_backend_buffer_free(h.buffer);
            set_last_error("zero_device_copies: device allocation failed.");
            return -1;
        }
        ggml_backend_buffer_set_usage(g.buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_backend_buffer_clear(g.buffer, 0);
    }

    int placed = 0;
    std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
    for (Group& g : groups)
    {
        int owners = 0;
        for (const auto& [i, offset] : g.members)
        {
            // Bound by another thread since the scan: keep that one.
            if (g_host_buffer_cache.find(keys[i]) != g_host_buffer_cache.end())
            {
                if (skipped != nullptr) skipped[i] = 1;
                continue;
            }
            CachedHostBuffer entry;
            entry.buffer = g.buffer;
            entry.bytes = static_cast<std::size_t>(bytes[i]);
            entry.buffer_size = slice[static_cast<std::size_t>(i)];
            entry.mode = CachedBufferMode::DeviceCopy;
            entry.offset = offset;
            g_host_buffer_cache[keys[i]] = entry;
            g_device_copy_resident_bytes += static_cast<std::int64_t>(entry.buffer_size);
            ++owners;
            ++placed;
        }
        if (owners == 0)
            ggml_backend_buffer_free(g.buffer);
        else
            g_shared_buffer_refs[g.buffer] = owners;
    }
    clear_last_error();
    return placed;
}

// One tensor of a request slot copied into another slot's (TSGgml_CopySlotTensors): the first `head_bytes` of each of its
// `heads` equal parts, which lie from_bytes / heads apart in the source and to_bytes / heads apart in the target.
struct TsgSlotTensorCopy
{
    void* from;
    void* to;
    std::int64_t from_bytes;
    std::int64_t to_bytes;
    std::int64_t heads;
    std::int64_t head_bytes;
    std::int32_t group;      // device copies made for one group share buffers, which go when the group's last tensor does
    std::int32_t reserved;
};

#if defined(TSG_GGML_USE_METAL)
namespace
{
    // Device buffers a copy works with, made side by side: `host` wrapped where it lies, or `size` bytes of new memory. Freed
    // with this unless taken over.
    struct CopyBuffers
    {
        struct Buffer
        {
            std::size_t size = 0;
            void* host = nullptr;
            ggml_backend_buffer_t buffer = nullptr;
        };
        std::vector<Buffer> all;
        ggml_backend_dev_t dev = nullptr;
        ggml_backend_buffer_type_t type = nullptr;

        CopyBuffers() = default;
        CopyBuffers(const CopyBuffers&) = delete;
        CopyBuffers& operator=(const CopyBuffers&) = delete;
        ~CopyBuffers()
        {
            for (Buffer& b : all)
                if (b.buffer != nullptr) ggml_backend_buffer_free(b.buffer);
        }

        bool make()
        {
            // (Each makes its pages the device's, 3 to 7 ms for a slot of 400 MB on one thread.)
            dispatch_apply_f(all.size(), DISPATCH_APPLY_AUTO, this, [](void* context, std::size_t i) {
                auto& self = *static_cast<CopyBuffers*>(context);
                Buffer& b = self.all[i];
                b.buffer = b.host != nullptr ? wrap_host_memory(self.dev, b.host, b.size)
                                             : ggml_backend_buft_alloc_buffer(self.type, b.size);
            });
            return std::all_of(all.begin(), all.end(), [](const Buffer& b) { return b.buffer != nullptr; });
        }
    };

    int copy_slot_tensors(const TsgSlotTensorCopy* copies, int count, bool to_host, std::int64_t host_bytes)
    {
        const auto whole_words = [](std::int64_t v) { return v % 4 == 0; };   // (a blit's offsets and lengths)
        const auto address = [](const void* p) { return static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(p)); };
        // What graphs read and write in the host's memory stays there, whatever becomes of the slot's other tensors.
        const auto on_host = [](std::int64_t bytes) { return bytes < static_cast<std::int64_t>(kLeastStateDeviceCopyBytes); };
        for (int i = 0; i < count; ++i)
        {
            const TsgSlotTensorCopy& c = copies[i];
            if (c.from == nullptr || c.to == nullptr || c.heads <= 0 || c.head_bytes <= 0 || c.from_bytes % c.heads != 0
                || c.to_bytes % c.heads != 0 || c.head_bytes > c.from_bytes / c.heads || c.head_bytes > c.to_bytes / c.heads
                || !whole_words(c.from_bytes / c.heads) || !whole_words(c.to_bytes / c.heads) || !whole_words(c.head_bytes)
                || !whole_words(address(c.from)) || !whole_words(address(c.to)))
                return 0;
        }
        // Queued work may still be writing the source, or reading a target that is written in place.
        host_read_barrier();

        CopyBuffers buffers;
        buffers.dev = ggml_backend_get_device(g_backend);
        buffers.type = ggml_backend_get_default_buffer_type(g_backend);
        const std::size_t alignment = std::max<std::size_t>(ggml_backend_buft_get_alignment(buffers.type), 256);
        const std::size_t max_size = ggml_backend_buft_get_max_size(buffers.type);
        constexpr std::size_t kPadding = 4096;   // (past the bytes, as every other route leaves: a later bind compares the allocation's size)
        const auto slice = [alignment](std::int64_t bytes) { return (static_cast<std::size_t>(bytes) + kPadding + alignment - 1) / alignment * alignment; };

        // Where a side's bytes are: in the device copy the cache has (`buffer`), in buffers.all[at] (from `offset` of a new one), or
        // only on the host.
        struct Side
        {
            ggml_backend_buffer_t buffer = nullptr;
            void* data = nullptr;
            int at = -1;
            std::size_t offset = 0;
            bool made = false;
        };
        std::vector<Side> from(static_cast<std::size_t>(count)), to(static_cast<std::size_t>(count));
        {
            std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
            // A tensor's newest bytes are its device copy's where it has one, as a graph that binds it finds them. One of another
            // size is another tensor's, which had this address before.
            const auto find = [](void* key, std::int64_t bytes, Side& side) {
                side.data = key;
                const auto it = g_host_buffer_cache.find(key);
                if (it == g_host_buffer_cache.end() || it->second.mode != CachedBufferMode::DeviceCopy) return true;
                side.buffer = it->second.buffer;
                side.data = cached_buffer_addr(it->second);
                return side.data != nullptr && it->second.bytes == static_cast<std::size_t>(bytes);
            };
            for (int i = 0; i < count; ++i)
                if (!find(copies[i].from, copies[i].from_bytes, from[i]) || !find(copies[i].to, copies[i].to_bytes, to[i])
                    || ((to_host || on_host(copies[i].to_bytes) || to[i].buffer == nullptr) && g_host_buffer_cache.count(copies[i].to) != 0)
                    || (on_host(copies[i].from_bytes) && from[i].buffer != nullptr))
                    return 0;

            // The new device copies, several to a buffer. A buffer is freed with the last of its tensors: those that are replaced
            // apart (a slot's caches when it grows, not its states) do not share one. Nor does a group take one buffer alone: they
            // are made side by side.
            constexpr std::size_t kBuffer = std::size_t{ 96 } << 20;
            std::map<std::int32_t, int> open;
            for (int i = 0; i < count && !to_host; ++i)
            {
                if (to[i].buffer != nullptr || on_host(copies[i].to_bytes)) continue;
                const std::size_t size = slice(copies[i].to_bytes);
                if (size > max_size) return 0;
                auto it = open.find(copies[i].group);
                if (it == open.end() || buffers.all[it->second].size + size > std::min(kBuffer, max_size))
                {
                    it = open.insert_or_assign(copies[i].group, static_cast<int>(buffers.all.size())).first;
                    buffers.all.emplace_back();
                }
                to[i].made = true;
                to[i].at = it->second;
                to[i].offset = buffers.all[it->second].size;
                buffers.all[it->second].size += size;
            }
        }
        const std::size_t made = buffers.all.size();

        // Small tensors are the host's to copy (a wrap costs more), and so are targets on the host that begin inside a page: the
        // device shares no cache line with what lies before them.
        static const std::int64_t page = sysconf(_SC_PAGESIZE);
        const auto by_host = [&](const TsgSlotTensorCopy& c) {
            return c.heads * c.head_bytes <= host_bytes || on_host(c.to_bytes) || (to_host && address(c.to) % page != 0);
        };
        const auto wrap = [&buffers](std::int64_t bytes, Side& side) {
            if (side.buffer != nullptr || side.at >= 0) return;
            side.at = static_cast<int>(buffers.all.size());
            CopyBuffers::Buffer& b = buffers.all.emplace_back();
            b.size = static_cast<std::size_t>(bytes);
            b.host = side.data;
        };
        for (int i = 0; i < count; ++i)
        {
            if (by_host(copies[i])) continue;
            wrap(copies[i].from_bytes, from[i]);
            wrap(copies[i].to_bytes, to[i]);
        }
        if (!buffers.make()) return 0;
        for (std::size_t b = 0; b < made; ++b)
            ggml_backend_buffer_set_usage(buffers.all[b].buffer, GGML_BACKEND_BUFFER_USAGE_COMPUTE);

        // The runs: a tensor's heads, and zeros in what a new copy holds past them (no kernel reads what the memory held before).
        std::vector<ggml_tensor> tensors(2 * static_cast<std::size_t>(count));
        std::vector<StreamRun> runs, by_host_runs;
        const auto tensor_of = [&buffers](ggml_tensor& t, Side& side, std::int64_t bytes) {
            if (side.at >= 0) side.buffer = buffers.all[side.at].buffer;
            if (side.made) side.data = static_cast<char*>(ggml_backend_buffer_get_base(side.buffer)) + side.offset;
            t = ggml_tensor{};
            t.type = GGML_TYPE_I8;
            t.ne[0] = bytes;
            t.ne[1] = t.ne[2] = t.ne[3] = 1;
            t.nb[0] = 1;
            t.nb[1] = t.nb[2] = t.nb[3] = static_cast<std::size_t>(bytes);
            t.buffer = side.buffer;
            t.data = side.data;
            return side.buffer == nullptr || metal_host_visible(&t);
        };
        for (int i = 0; i < count; ++i)
        {
            const TsgSlotTensorCopy& c = copies[i];
            ggml_tensor &source = tensors[2 * i], &target = tensors[2 * i + 1];
            const std::int64_t room = c.to_bytes + (to[i].made ? static_cast<std::int64_t>(kPadding) : 0);
            if (!tensor_of(source, from[i], c.from_bytes) || !tensor_of(target, to[i], room)) return 0;
            const std::int64_t from_head = c.from_bytes / c.heads, to_head = c.to_bytes / c.heads;
            auto& list = by_host(c) ? by_host_runs : runs;
            for (std::int64_t h = 0; h < c.heads; ++h)
                list.push_back({ &source, static_cast<std::size_t>(h * from_head), &target, static_cast<std::size_t>(h * to_head),
                                 static_cast<std::size_t>(c.head_bytes) });
            for (std::int64_t h = 0; h < c.heads && to[i].made; ++h)
            {
                const std::int64_t begin = h * to_head + c.head_bytes, end = h + 1 < c.heads ? (h + 1) * to_head : room;
                if (end > begin) runs.push_back({ nullptr, 0, &target, static_cast<std::size_t>(begin), static_cast<std::size_t>(end - begin) });
            }
        }
        if (!metal_stream_copy(g_backend, runs.data(), runs.size())) return 0;
        for (const StreamRun& run : by_host_runs)
            std::memcpy(static_cast<char*>(run.to->data) + run.to_offset, static_cast<const char*>(run.from->data) + run.from_offset, run.bytes);
        // A small target of a slot that runs has no new device copy whose zeros graphs would find past the rows: its own bytes there
        // are whatever that memory held before.
        for (int i = 0; i < count && !to_host; ++i)
        {
            const TsgSlotTensorCopy& c = copies[i];
            const std::int64_t to_head = c.to_bytes / c.heads;
            for (std::int64_t h = 0; h < c.heads && on_host(c.to_bytes) && to_head > c.head_bytes; ++h)
                std::memset(static_cast<char*>(c.to) + h * to_head + c.head_bytes, 0, static_cast<std::size_t>(to_head - c.head_bytes));
        }
        if (made == 0)
        {
            clear_last_error();
            return 1;
        }

        // The new copies are the targets' from here on: all of them, or none (the caller then goes through the host).
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        for (int i = 0; i < count; ++i)
            if (to[i].made && g_host_buffer_cache.count(copies[i].to) != 0) return 0;
        for (int i = 0; i < count; ++i)
        {
            if (!to[i].made) continue;
            CachedHostBuffer entry;
            entry.buffer = to[i].buffer;
            entry.bytes = static_cast<std::size_t>(copies[i].to_bytes);
            entry.buffer_size = slice(copies[i].to_bytes);
            entry.mode = CachedBufferMode::DeviceCopy;
            entry.offset = to[i].offset;
            g_host_buffer_cache[copies[i].to] = entry;
            g_device_copy_resident_bytes += static_cast<std::int64_t>(entry.buffer_size);
            ++g_shared_buffer_refs[entry.buffer];
        }
        for (std::size_t b = 0; b < made; ++b) buffers.all[b].buffer = nullptr;
        clear_last_error();
        return 1;
    }
}
#endif

// A slot's caches and recurrent states copied by the device in one go, on ggml_metal, where a tensor's device copy is host memory
// too but not the tensor's own. Each source is read where its newest bytes are: its device copy, or the host's bytes of one that
// has none (a checkpoint no request ran on), wrapped for the copy. The targets are written where they will be read: their
// device copies, made here for the tensors that have none, or with `to_host` the tensors' own bytes (a slot kept for later). One
// too small for graphs to bind a device copy of it (kLeastStateDeviceCopyBytes) is read and written in its own bytes.
// What a new device copy, or such a small one of a slot that runs, holds past the bytes copied is zeroed.
//
// Through the host the same rows were written twice, into the new tensor and again into its device copy when the first graph
// bound it, and held twice from then on: 24 to 40 and 37 to 53 ms for the 480 MB of a 13K-token prefix of Qwen4-35B-A3B on an
// M5 Pro, where this takes about 9.
//
// Tensors of which at most `host_bytes` move are copied by the host, between the same places.
//
// 1: done, and the device has finished. 0: not done (another backend, a tensor bound at another size, no room, a run that is no
// whole number of words). No tensor has a device copy it did not have, and at most the rows to copy were written (and a small one's
// zeros past them), in targets that are written in place: the caller's copy through the host writes them all.
TSG_EXPORT int TSGgml_CopySlotTensors(const TsgSlotTensorCopy* copies, int count, int to_host, std::int64_t host_bytes)
{
#if defined(TSG_GGML_USE_METAL)
    if (copies == nullptr || count <= 0 || g_backend == nullptr || g_backend_type != BACKEND_TYPE_METAL || multi_device_live())
        return 0;
    try
    {
        return copy_slot_tensors(copies, count, to_host != 0, host_bytes);
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
#else
    (void)copies; (void)count; (void)to_host; (void)host_bytes;
    return 0;
#endif
}

// A request cache some of whose rows move (TSGgml_MoveCacheRows): `heads` equal parts of rows of `row_bytes`, position p in row
// p, or in a ring in row p % `ring`.
struct TsgMovedCache
{
    void* data;              // the cache tensor's host address, by which its device copy is known
    std::int64_t bytes;
    std::int64_t heads;
    std::int64_t row_bytes;
    std::int64_t ring;       // 0: no ring
};

// Rows of request caches moved within them, in every head: position from[i] to position to[i], in that order. A verify whose
// proposals branch keeps a path of its rows, which are where a chain's would be but for those of a branch: a few rows of every
// layer, written by this thread where the caches' newest bytes are host memory (ggml_cpu's own; ggml_metal's device copies too).
//
// 1: done. 0: nothing was moved (another backend, a cache whose newest bytes are the device's alone, rows past its end).
TSG_EXPORT int TSGgml_MoveCacheRows(const TsgMovedCache* caches, int count, const std::int64_t* from, const std::int64_t* to, int rows)
try
{
    if (caches == nullptr || count <= 0 || from == nullptr || to == nullptr || rows <= 0 || g_backend == nullptr
        || (g_backend_type != BACKEND_TYPE_METAL && g_backend_type != BACKEND_TYPE_CPU) || multi_device_live())
        return 0;
    // Queued work may still be writing the rows.
    host_read_barrier();
    std::vector<char*> data(static_cast<std::size_t>(count));
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        for (int i = 0; i < count; ++i)
        {
            const TsgMovedCache& c = caches[i];
            if (c.data == nullptr || c.heads <= 0 || c.row_bytes <= 0 || c.ring < 0 || c.bytes <= 0
                || c.bytes % c.heads != 0 || (c.bytes / c.heads) % c.row_bytes != 0)
                return 0;
            const std::int64_t cells = c.bytes / c.heads / c.row_bytes;
            if (c.ring > cells) return 0;
            for (int r = 0; r < rows; ++r)
                for (const std::int64_t p : { from[r], to[r] })
                    if (p < 0 || (c.ring > 0 ? p % c.ring : p) >= cells) return 0;
            data[static_cast<std::size_t>(i)] = static_cast<char*>(c.data);
            const auto it = g_host_buffer_cache.find(c.data);
            if (it == g_host_buffer_cache.end() || it->second.mode != CachedBufferMode::DeviceCopy) continue;
            const char* name = ggml_backend_buft_name(ggml_backend_buffer_get_type(it->second.buffer));
            if (it->second.bytes != static_cast<std::size_t>(c.bytes)
                || !(ggml_backend_buffer_is_host(it->second.buffer)
                     || (name != nullptr && std::strncmp(name, "MTL", 3) == 0 && std::strstr(name, "_Private") == nullptr)))
                return 0;
            data[static_cast<std::size_t>(i)] = static_cast<char*>(cached_buffer_addr(it->second));
            if (data[static_cast<std::size_t>(i)] == nullptr) return 0;
        }
    }
    for (int i = 0; i < count; ++i)
    {
        const TsgMovedCache& c = caches[i];
        const std::int64_t part = c.bytes / c.heads;
        const auto cell = [&c](std::int64_t p) { return (c.ring > 0 ? p % c.ring : p) * c.row_bytes; };
        for (std::int64_t h = 0; h < c.heads; ++h)
        {
            char* head = data[static_cast<std::size_t>(i)] + h * part;
            for (int r = 0; r < rows; ++r)
                std::memmove(head + cell(to[r]), head + cell(from[r]), static_cast<std::size_t>(c.row_bytes));
        }
    }
    return 1;
}
catch (const std::exception& ex)   // before the first row moved
{
    set_last_error(ex.what());
    return 0;
}

// Diagnostic: the host-byte size recorded for `key`'s cached buffer, negated for
// a zero-copy HostPtr entry, or 0 when nothing is cached for it.
TSG_EXPORT std::int64_t TSGgml_CachedBufferBytes(void* key)
{
    if (key == nullptr)
        return 0;
    std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
    auto it = g_host_buffer_cache.find(key);
    if (it == g_host_buffer_cache.end())
        return 0;
    const auto bytes = static_cast<std::int64_t>(it->second.bytes);
    return it->second.mode == CachedBufferMode::DeviceCopy ? bytes : -bytes;
}

// Upload the complete host bytes of `key` into a device copy, creating the copy
// when absent, so later device-to-device clones can read it. Reuses an exact
// entry in place (re-uploading it). Returns 1 on success.
TSG_EXPORT int TSGgml_EnsureDeviceCopyFromHost(void* key, std::int64_t bytes)
{
    if (key == nullptr || bytes <= 0)
        return 0;
    if (!ensure_backend() || g_backend == nullptr || tsg::multi_device_live())
        return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    if (dev == nullptr || !prefers_device_local_cache(dev))
        return 0;
    tsg::PooledContextHandle context;
    if (!context.init(64 * 1024))
        return 0;
    ggml_tensor* t = ggml_new_tensor_1d(context.value, GGML_TYPE_I8, bytes);
    if (t == nullptr)
        return 0;
    ggml_backend_buffer_t buffer = nullptr;
    void* addr = nullptr;
    bool needs_upload = false;
    if (!try_get_cacheable_tensor_buffer(g_backend, dev, t, key, static_cast<std::size_t>(bytes),
            buffer, addr, needs_upload, GGML_BACKEND_BUFFER_USAGE_COMPUTE) || buffer == nullptr)
        return 0;
    if (ggml_backend_tensor_alloc(buffer, t, addr) != GGML_STATUS_SUCCESS)
        return 0;
    tsg::host_read_barrier();
    ggml_backend_tensor_set(t, key, 0, static_cast<std::size_t>(bytes));
    tsg::sync_backend(g_backend);
    return 1;
}

// Diagnostic: total bytes of device-local COPY buffers currently resident in the
// host-buffer cache (CachedBufferMode::DeviceCopy). On Metal these are the
// activation/KV buffers that the per-op and fused kernels duplicate on-device
// (read-only weights are wrapped zero-copy as HostPtr and are excluded). Used by
// the diffusion multi-turn regression test to assert the prompt K/V device copies
// are reclaimed across blocks/turns instead of accumulating (the OOM regression).
TSG_EXPORT int64_t TSGgml_DeviceCopyCacheResidentBytes()
{
    std::int64_t total = 0;
    std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
    for (const auto& kv : g_host_buffer_cache)
    {
        if (kv.second.mode == CachedBufferMode::DeviceCopy)
            total += static_cast<std::int64_t>(kv.second.buffer_size);
    }
    return total;
}

// Read-only current-rank probe. In particular, do NOT call the cacheable binder:
// probing an absent entry must not allocate a new, uninitialised device copy.
// Presence does not itself prove upload completion. The caller must invoke this
// only after the uploading operation has completed successfully.
TSG_EXPORT int TSGgml_HasResidentDeviceCopy(void* key, int64_t raw_bytes)
{
    if (key == nullptr || raw_bytes <= 0 || g_backend == nullptr)
        return 0;
    const auto bytes = static_cast<std::uint64_t>(raw_bytes);
    auto matches = [bytes](const CachedHostBuffer& entry) {
        return entry.mode == CachedBufferMode::DeviceCopy && entry.bytes == bytes &&
            entry.buffer != nullptr && ggml_backend_buffer_get_base(entry.buffer) != nullptr;
    };
    {
        std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
        auto it = g_preloaded_buffer_cache.find(key);
        if (it != g_preloaded_buffer_cache.end() && matches(it->second)) return 1;
    }
    {
        std::lock_guard<std::mutex> lock(g_host_buffer_cache_mutex);
        auto it = g_host_buffer_cache.find(key);
        if (it != g_host_buffer_cache.end() && matches(it->second)) return 1;
    }
    return 0;
}

// Diagnostic: the active backend device's memory accounting. On Metal `total`
// is recommendedMaxWorkingSetSize and `free` is total - currentAllocatedSize, so
// (total - free) is the bytes Metal currently has resident (weights + KV + every
// live compute/graph buffer). Lets a test see how close a run is to the working-
// set ceiling and which fix actually moves the needle. Returns 0 on success.
TSG_EXPORT int TSGgml_GetBackendMemory(int64_t* free_bytes, int64_t* total_bytes)
{
    if (free_bytes != nullptr) *free_bytes = 0;
    if (total_bytes != nullptr) *total_bytes = 0;
    if (!ensure_backend() || g_backend == nullptr)
        return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    if (dev == nullptr)
        return 0;
    std::size_t f = 0, t = 0;
    ggml_backend_dev_memory(dev, &f, &t);
    if (free_bytes != nullptr) *free_bytes = static_cast<std::int64_t>(f);
    if (total_bytes != nullptr) *total_bytes = static_cast<std::int64_t>(t);
    return 1;
}

// Returns 1 if the active backend's device is an integrated GPU (unified-memory
// iGPU: Intel UHD / AMD APU via ggml-vulkan, Tegra via ggml-cuda), else 0. ggml
// reports these as GGML_BACKEND_DEVICE_TYPE_IGPU (see ggml-vulkan device_type()).
// The managed startup warmup uses this to skip the heavy multi-token prefill
// warmup on memory-bandwidth-bound integrated GPUs, where a 2048-token fused
// prefill takes minutes and makes the server look hung during initialization.
TSG_EXPORT int TSGgml_IsActiveDeviceIntegrated()
{
    if (!ensure_backend() || g_backend == nullptr)
        return 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    if (dev == nullptr)
        return 0;
    return get_device_static_props(dev).type == GGML_BACKEND_DEVICE_TYPE_IGPU ? 1 : 0;
}

// Toggle the lazy-sync code path on the per-op kernels. When enabled, ops that
// wrote their result to host-mapped memory (zero-copy) on the Metal backend skip
// the trailing ggml_backend_synchronize so the next op's command buffer can be
// queued while the previous one is still running on the GPU.
//
// C# enables this once at backend init (see GgmlBasicOps.SetAsyncCompute) and
// pairs it with a barrier in TensorComputePrimitives.GetFloatPointer so that
// host-side reads always see fully-flushed data.
TSG_EXPORT void TSGgml_SetAsyncCompute(int enabled)
{
    bool desired = enabled != 0;
    bool previous = g_async_compute_enabled.exchange(desired, std::memory_order_acq_rel);

    // When async is being turned off, drain any pending GPU work so subsequent
    // host reads don't see stale data.
    if (previous && !desired)
        host_read_barrier();
}

TSG_EXPORT int TSGgml_GetAsyncCompute()
{
    return g_async_compute_enabled.load(std::memory_order_acquire) ? 1 : 0;
}

// Drain pending GPU work iff any was deferred, waiting out a drain another
// thread is running. Returns 1 when this call synchronized the backend, 0 when
// there was nothing to do or another thread's drain covered it. Safe to call
// from any thread; cheap when there's no pending work (two atomic loads).
TSG_EXPORT int TSGgml_HostReadBarrier()
{
    return host_read_barrier() ? 1 : 0;
}

// The same for host code that takes these bytes alone (host_read_barrier_for): a commit of a recurrent state still queued on
// the device holds up whoever reads that state, not a step's host-made inputs.
TSG_EXPORT int TSGgml_HostReadBarrierFor(const void* data, long long bytes)
{
    return host_read_barrier_for(data, bytes > 0 ? static_cast<std::size_t>(bytes) : 0) ? 1 : 0;
}

#if defined(TSG_GGML_TEST_DIAGNOSTICS)
// Diagnostic only: cached buffers released while marked GPU work was still
// pending (see test_note_cache_release). Never reset; tests compare counts.
TSG_EXPORT int TSGgml_TestUndrainedCacheReleases()
{
    return g_test_undrained_cache_releases.load(std::memory_order_relaxed);
}

// Diagnostic only: marks GPU work pending for the barrier, as an op whose result
// is still queued (a graph's on Metal with async compute) leaves it, so a test can
// drive the releases that must wait for the barrier on a backend that queues
// nothing itself. Returns 0 when no backend is available.
TSG_EXPORT int TSGgml_TestMarkPendingGpuWork()
{
    clear_last_error();
    if (!ensure_backend())
        return 0;
    mark_pending_gpu_work();
    return 1;
}

// Diagnostic only: places a two-node graph of `elements` floats per tensor with
// one of the shared allocators every op draws on, the retained compute buffer
// (gallocr == 0) or the retained gallocr (gallocr != 0). A graph larger than any
// before it makes the allocator free its old buffer and allocate a bigger one.
// Returns the allocator's buffer size afterwards, or 0 when it failed.
TSG_EXPORT std::int64_t TSGgml_TestReuseAllocate(std::int64_t elements, int gallocr)
{
    clear_last_error();
    if (elements <= 0 || !ensure_backend())
        return 0;
    PooledContextHandle context;
    if (!context.init(1024 * 1024))
        return 0;
    ggml_tensor* input = ggml_new_tensor_1d(context.value, GGML_TYPE_F32, elements);
    ggml_set_input(input);
    ggml_tensor* output = ggml_scale(context.value, input, 2.0f);
    ggml_set_output(output);
    ggml_cgraph* graph = ggml_new_graph(context.value);
    ggml_build_forward_expand(graph, output);
    if (gallocr != 0)
    {
        if (!alloc_graph_reuse_gallocr(graph))
            return 0;
        std::lock_guard<std::mutex> lock(g_reuse_gallocr_mutex);
        return static_cast<std::int64_t>(ggml_gallocr_get_buffer_size(g_reuse_gallocr, 0));
    }
    if (!alloc_ctx_tensors_reuse(context.value, graph))
        return 0;
    std::lock_guard<std::mutex> lock(g_reuse_compute_mutex);
    return static_cast<std::int64_t>(g_reuse_compute_size);
}
#endif

TSG_EXPORT int TSGgml_PreloadQuantizedWeight(
    void* cache_key, void* host_data, int ggml_type,
    int64_t ne0, int64_t ne1, int64_t raw_bytes)
{
    try
    {
        if (!ensure_backend())
            return 0;

        if (cache_key == nullptr || host_data == nullptr || ne0 <= 0 || ne1 <= 0 || raw_bytes <= 0)
        {
            set_last_error("Invalid arguments for quantized weight preload.");
            return 0;
        }

        // Register before any early return: from here on the managed side may
        // hand this key to an op, and every path that could upload from it must
        // be able to resolve it back to the real weight bytes.
        register_cache_key(cache_key, host_data, static_cast<std::size_t>(raw_bytes));

        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev == nullptr)
        {
            set_last_error("No GGML backend device is available for quantized weight preload.");
            return 0;
        }

        if (!prefers_device_local_cache(dev))
        {
            clear_last_error();
            return 1;
        }

        const std::size_t bytes = static_cast<std::size_t>(raw_bytes);
        const enum ggml_type qtype = static_cast<enum ggml_type>(ggml_type);

        PooledContextHandle context;
        if (!context.init(64 * 1024))
        {
            set_last_error("Failed to create GGML context for quantized weight preload.");
            return 0;
        }

        ggml_tensor* tensor = ggml_new_tensor_2d(context.value, qtype, ne0, ne1);
        if (tensor == nullptr)
        {
            set_last_error("Failed to create GGML tensor for quantized weight preload.");
            return 0;
        }

        {
            std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
            auto it = g_preloaded_buffer_cache.find(cache_key);
            if (it != g_preloaded_buffer_cache.end())
            {
                const std::size_t required_size = ggml_backend_buffer_get_alloc_size(it->second.buffer, tensor);
                if (it->second.bytes == bytes &&
                    required_size <= it->second.buffer_size)
                {
                    clear_last_error();
                    return 1;
                }
                tsg::note_device_copy_freeing(it->second.buffer);
                ggml_backend_buffer_free(it->second.buffer);
                g_preloaded_buffer_cache.erase(it);
                tsg::note_cached_buffer_released(cache_key);
            }
        }

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        if (buft == nullptr)
        {
            set_last_error("Failed to get GGML backend buffer type for quantized weight preload.");
            return 0;
        }

        const std::size_t alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, alloc_size);
        if (buffer == nullptr)
        {
            // A ggml tensor must live in ONE backend buffer, and some devices cap
            // a single buffer well below total VRAM (ggml-vulkan rejects anything
            // above the driver's maxBufferSize; WSL's dzn layer caps it under
            // 3 GB, which e.g. Gemma E4B's Q8_0 per_layer_token_embd exceeds).
            // When the failed request is larger than the buffer type's advertised
            // max size, report "too large to preload" (2) so the managed side
            // keeps the host copy and serves the weight through its host-gather
            // fallback instead of failing the whole model load. Failures at or
            // below the advertised max stay hard errors (genuine OOM).
            if (alloc_size > ggml_backend_buft_get_max_size(buft))
            {
                clear_last_error();
                return 2;
            }
            set_last_error("Failed to allocate GGML backend buffer for quantized weight preload.");
            return 0;
        }

        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        void* addr = ggml_backend_buffer_get_base(buffer);
        if (addr == nullptr)
        {
            ggml_backend_buffer_free(buffer);
            set_last_error("Failed to get GGML backend buffer base for quantized weight preload.");
            return 0;
        }

        const ggml_status alloc_status = ggml_backend_tensor_alloc(buffer, tensor, addr);
        if (alloc_status != GGML_STATUS_SUCCESS)
        {
            ggml_backend_buffer_free(buffer);
            set_last_error("Failed to bind GGML tensor to backend buffer during quantized weight preload.");
            return 0;
        }

        ggml_backend_tensor_set(tensor, host_data, 0, bytes);
        tsg::sync_backend(g_backend);

        {
            std::lock_guard<std::mutex> lock(g_preloaded_buffer_cache_mutex);
            g_preloaded_buffer_cache[cache_key] = {
                buffer, bytes,
                ggml_backend_buffer_get_size(buffer),
                CachedBufferMode::DeviceCopy
            };
        }


        if (vram_log_enabled())
        {
            static std::atomic<std::int64_t> s_preload_total{0};
            const std::int64_t total = s_preload_total.fetch_add(
                static_cast<std::int64_t>(alloc_size)) + static_cast<std::int64_t>(alloc_size);
            char tag[96];
            std::snprintf(tag, sizeof(tag), "preload-weight(total=%.1fMB)", total / (1024.0 * 1024.0));
            vram_log(tag, static_cast<std::int64_t>(alloc_size));
        }

        clear_last_error();
        return 1;
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
    catch (...)
    {
        set_last_error("Unknown error while preloading quantized weight.");
        return 0;
    }
}

TSG_EXPORT size_t TSGgml_RowSize(int ggml_type, int64_t ne)
{
    if (tsg_bonsai_quant_type(ggml_type))
        return tsg_bonsai_row_size(ggml_type, ne);
    if (ggml_type < 0 || ggml_type >= GGML_TYPE_COUNT || ne <= 0)
        return 0;
    const enum ggml_type t = static_cast<enum ggml_type>(ggml_type);
    const int64_t bs = ggml_blck_size(t);
    if (bs <= 0 || ne % bs != 0)
        return 0;
    return ggml_row_size(t, ne);
}

TSG_EXPORT int TSGgml_DequantizeToF32(int ggml_type, const void* src, int64_t num_elements, float* dst)
{
    if (src == nullptr || dst == nullptr || num_elements < 0)
        return -1;
    if (num_elements == 0)
        return 0;
    if (tsg_bonsai_quant_type(ggml_type))
        return tsg_bonsai_dequantize(ggml_type, src, num_elements, dst);
    if (ggml_type < 0 || ggml_type >= GGML_TYPE_COUNT)
        return -2;
    const int64_t block_size = ggml_blck_size(static_cast<enum ggml_type>(ggml_type));
    if (block_size <= 0 || num_elements % block_size != 0)
        return -1;
    if (ggml_type == GGML_TYPE_F32)
    {
        std::memcpy(dst, src, static_cast<size_t>(num_elements) * sizeof(float));
        return 0;
    }
    const struct ggml_type_traits* traits = ggml_get_type_traits(static_cast<enum ggml_type>(ggml_type));
    if (traits != nullptr && traits->to_float != nullptr)
    {
        traits->to_float(src, dst, num_elements);
        return 0;
    }
    if (ggml_type == GGML_TYPE_Q8_K)
    {
        dequantize_row_q8_K(static_cast<const block_q8_K*>(src), dst, num_elements);
        return 0;
    }
    return -2;
}

TSG_EXPORT int TSGgml_TranscodeBonsaiToQ2_0(int ggml_type, const void* src, int64_t num_elements, void* dst)
{
    return tsg_bonsai_transcode_q2_0(ggml_type, src, num_elements, dst);
}

// Tests: whether the graph builder's convolutions run queued on ggml_metal (tsg::graph_compute_fast_conv's `queued`): -1
// TS_MPS_CONV_QUEUED decides (the default), 0 synchronous, 1 queued. Returns the previous setting.
TSG_EXPORT int TSGgml_FastConvQueuedOverride(int mode)
{
    return tsg::g_fast_conv_queued_override.exchange(mode < 0 ? -1 : mode > 0 ? 1 : 0, std::memory_order_acq_rel);
}
