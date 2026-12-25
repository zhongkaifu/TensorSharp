// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "ggml_ops_cuda_launch_policy.h"
#include <cstdio>
#include <cstdlib>
#include <mutex>

#ifdef TSG_GGML_USE_CUDA
#include <cuda.h>
#endif

namespace tsg {
CudaPdlDefaultResult apply_cuda_pdl_default(bool keep) {
    if (keep || std::getenv("GGML_CUDA_PDL") != nullptr)
        return CudaPdlDefaultResult::Unchanged;
#ifdef _WIN32
    const int status = _putenv_s("GGML_CUDA_PDL", "0");
#else
    const int status = setenv("GGML_CUDA_PDL", "0", 0);
#endif
    return status == 0 ? CudaPdlDefaultResult::Disabled : CudaPdlDefaultResult::Error;
}

bool configure_cuda_launch_policy() {
#ifdef TSG_GGML_USE_CUDA
    static std::once_flag once;
    static bool success = true;
    std::call_once(once, [] {
        if (std::getenv("GGML_CUDA_PDL") != nullptr) return;
        // Driver queries neither create a CUDA context nor initialize ggml's
        // device registry. On an RTX 5090, a build with CUDA 13.4 (ggml da8e2a54,
        // 2026-10-26) gave wrong logits in captured graphs with PDL on and exact
        // ones with it off.
        if (cuInit(0) != CUDA_SUCCESS) return; // normal backend discovery reports unavailable devices
        int count = 0;
        if (cuDeviceGetCount(&count) != CUDA_SUCCESS) return;
        bool keep = true;
        for (int i = 0; i < count; ++i) {
            CUdevice device;
            int major = 0, minor = 0;
            if (cuDeviceGet(&device, i) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) == CUDA_SUCCESS &&
                cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) == CUDA_SUCCESS)
                // TSG_CUDA_COMPILER_*: the compiler that made this library's kernels (CMakeLists.txt)
                keep = keep && keeps_cuda_dependent_launch(TSG_CUDA_COMPILER_MAJOR, TSG_CUDA_COMPILER_MINOR, major, minor);
        }
        const auto result = apply_cuda_pdl_default(keep);
        success = result != CudaPdlDefaultResult::Error;
        if (result == CudaPdlDefaultResult::Disabled) {
            // A notice, not a diagnostic: stdout, beside the hosts' other load notices (ModelBase's "Backend: ..."). On
            // stderr it broke the documented refusal contract on every SM12 host (exit 2 and exactly one stderr line, which
            // only ggml's own device list may precede: USAGE.md "Exit codes").
            // The compiler is 0.0 where nvcc did not make this GPU's machine code (CMakeLists.txt).
            char compiler[32] = "";
            if (TSG_CUDA_COMPILER_MAJOR > 0) std::snprintf(compiler, sizeof(compiler), " built with CUDA %d.%d", TSG_CUDA_COMPILER_MAJOR, TSG_CUDA_COMPILER_MINOR);
            std::fprintf(stdout, "[CUDA] Kernels%s are not checked for programmatic dependent launch on this GPU: "
                                 "default GGML_CUDA_PDL=0; CUDA graphs remain enabled.\n", compiler);
            std::fflush(stdout);
        }
    });
    return success;
#else
    return true;
#endif
}
}
