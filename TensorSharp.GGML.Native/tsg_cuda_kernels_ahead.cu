// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The CUDA kernels a start uses, loaded ahead of their first launch on the later starts.
//
// CUDA puts a kernel on the device when something first asks for it (CUDA_MODULE_LOADING=LAZY, its default), and this library
// holds some ten thousand of them: the first step of a warm-up asks for one after another, on the thread that launches it.
// Which ones a start uses is known once it has run: the launch stub nvcc makes for a kernel gets its handle once, before its
// first launch (crt/host_runtime.h: __cudaGetKernel), and that call is bound to the wrapper below at link time (ld --wrap; no
// upstream source is involved). The host keeps the list beside its other start-up records (StartupKernels) and has the next
// start load those kernels on a thread of its own while the weights go up.
//
// Built only where the toolkit's stubs work that way and the linker can wrap (TSG_CUDA_KERNELS_AHEAD); elsewhere the list is
// empty.
#include "ggml_ops_internal.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <vector>

#if defined(TSG_CUDA_KERNELS_AHEAD)
#include <dlfcn.h>

namespace
{
    // The kernels' host stubs, in the order of their first use. Touched once a kernel, never by a launch.
    struct UsedKernels
    {
        std::mutex mutex;
        std::vector<const void*> stubs;
    };

    UsedKernels& used_kernels()
    {
        static UsedKernels* used = new UsedKernels;   // (alive for a launch at the process's end)
        return *used;
    }

    // Where this library lies: a stub is recorded by its distance from there.
    const char* library_base()
    {
        static const char* base = []() -> const char*
        {
            Dl_info info{};
            return dladdr(reinterpret_cast<const void*>(&used_kernels), &info) != 0 ? static_cast<const char*>(info.dli_fbase) : nullptr;
        }();
        return base;
    }
}

extern "C" cudaError_t __real___cudaGetKernel(cudaKernel_t* kernel, const void* stub);
extern "C" cudaError_t __wrap___cudaGetKernel(cudaKernel_t* kernel, const void* stub)
{
    try
    {
        UsedKernels& used = used_kernels();
        std::lock_guard<std::mutex> lock(used.mutex);
        used.stubs.push_back(stub);
    }
    catch (...) {}
    return __real___cudaGetKernel(kernel, stub);
}
#endif

// The kernels this process has used so far, by their stubs' distance from the library's start (the same in every process that
// loads the same file), in the order of their first use. Returns how many there are; writes at most `capacity`.
TSG_EXPORT int TSGgml_CudaKernelsUsed(std::int64_t* offsets, int capacity)
{
#if defined(TSG_CUDA_KERNELS_AHEAD)
    const char* base = library_base();
    if (base == nullptr) return 0;
    UsedKernels& used = used_kernels();
    std::lock_guard<std::mutex> lock(used.mutex);
    for (std::size_t i = 0; offsets != nullptr && i < used.stubs.size() && i < static_cast<std::size_t>(capacity > 0 ? capacity : 0); i++)
        offsets[i] = static_cast<const char*>(used.stubs[i]) - base;
    return static_cast<int>(used.stubs.size());
#else
    (void)offsets; (void)capacity;
    return 0;
#endif
}

// Load the kernels at `offsets` on CUDA device `device`, on the calling thread. Returns how many are loaded; an offset that is
// no kernel's stub is passed over.
TSG_EXPORT int TSGgml_LoadCudaKernels(int device, const std::int64_t* offsets, int count)
{
    int loaded = 0;
#if defined(TSG_CUDA_KERNELS_AHEAD)
    const char* base = library_base();
    if (base == nullptr || offsets == nullptr || cudaSetDevice(device) != cudaSuccess)
    {
        (void)cudaGetLastError();
        return 0;
    }
    for (int i = 0; i < count; i++)
    {
        cudaFuncAttributes attributes{};
        // Asking for a kernel's attributes puts it on the device.
        if (cudaFuncGetAttributes(&attributes, base + offsets[i]) == cudaSuccess) loaded++;
        else (void)cudaGetLastError();
    }
#else
    (void)device; (void)offsets; (void)count;
#endif
    return loaded;
}
