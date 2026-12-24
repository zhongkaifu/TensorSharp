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
// Only the CUDA runtime is called: ggml's backend and its settings are initialized where they were, by the thread that loads.
#include "ggml_ops_internal.h"

#include <cuda_runtime.h>

#include <cstddef>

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
