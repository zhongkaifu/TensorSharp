// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The CUDA contexts of the devices a load is about to use, opened ahead of their first use.
//
// The first CUDA call that needs a device makes its context: 0.25-0.6 s of the driver's work, which a load met on its own
// thread wherever that call happened to be (the caches of Gemma 4 26B-A4B: 0.32 s on an RTX PRO 4000; the first tensor read
// of Qwen4-35B-A3B: 0.59 s), after it had spent as long on work that needs no device: the file headers, the tokenizer, the
// page-cache check. Called on a thread of its own when the load starts (GgmlBasicOps.OpenCudaContexts), the two overlap; a
// thread that needs the device meanwhile waits in the driver for the same context.
//
// Only the CUDA runtime is called: ggml's backend is initialized where it was, by the thread that loads. What that thread
// writes to the environment on the way it writes before (TSGgml_PrepareCudaEnvironment): the C library's environment may not
// be written while another thread, here one in the driver, may be reading it.
#include "ggml_ops_cuda_launch_policy.h"
#include "ggml_ops_internal.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>

// Every environment variable this library sets for ggml-cuda on one device, now: the calls that would set them later find them
// set. A value the user gave stays. (Tensor parallelism sets more, for ggml-cuda's collectives and NCCL: no device is opened
// ahead of it.)
TSG_EXPORT void TSGgml_PrepareCudaEnvironment()
{
    try { (void)tsg::configure_cuda_launch_policy(); }
    catch (...) {}
#if !defined(_WIN32)
    (void)setenv("GGML_CUDA_REGISTER_HOST", "1", 0);   // the gate TSGgml_RegisterPinnedHostBuffer opens
#endif
}

// Open the contexts of `devices` (CUDA's own numbering). Returns how many are open; a device that cannot be (none visible, no
// memory for a context) is left to the load's own first call, which reports it.
TSG_EXPORT int TSGgml_OpenCudaContexts(const int* devices, int count)
{
    int opened = 0;
    for (int i = 0; devices != nullptr && i < count; i++)
    {
        std::size_t free_bytes = 0, total_bytes = 0;
        // cudaSetDevice makes the primary context by itself from CUDA 12 on, before that the first call that needs it does.
        if (cudaSetDevice(devices[i]) == cudaSuccess && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) opened++;
        else (void)cudaGetLastError();
    }
    return opened;
}
