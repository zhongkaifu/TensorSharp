// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// What GGML_CUDA_PDL is once the real CUDA backend is up (configure_cuda_launch_policy, ggml_ops_cuda_launch_policy.cpp):
//   default   unset before: the compiler that built the library and the visible devices decide (keeps_cuda_dependent_launch):
//             still unset, ggml's default, or "0".
//   pdl0|pdl1 an explicit setting survives.
// Usage: <test> default|pdl0|pdl1. Exit 77 when no CUDA backend is available.
#include "ggml_ops_cuda_launch_policy.h"
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
int TSGgml_IsBackendAvailable(int);
void TSGgml_Shutdown();
}

static bool keeps_default() {
    int count = 0;
    bool keep = true;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGetCount(&count) != CUDA_SUCCESS) return true;
    for (int i = 0; i < count; ++i) {
        CUdevice device;
        int major = 0, minor = 0;
        if (cuDeviceGet(&device, i) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS) continue;
        std::printf("device %d: compute capability %d.%d\n", i, major, minor);
        keep = keep && tsg::keeps_cuda_dependent_launch(TSG_CUDA_COMPILER_MAJOR, TSG_CUDA_COMPILER_MINOR, major, minor);
    }
    return keep;
}

int main(int argc, char** argv) {
    const bool by_default = argc == 2 && !std::strcmp(argv[1], "default");
    if (argc != 2 || (!by_default && std::strcmp(argv[1], "pdl0") && std::strcmp(argv[1], "pdl1"))) return 2;
    const char* value = by_default ? nullptr : argv[1] + 3;
#ifdef _WIN32
    if (_putenv_s("GGML_CUDA_PDL", value ? value : "")) return 1;
#else
    if (value ? setenv("GGML_CUDA_PDL", value, 1) : unsetenv("GGML_CUDA_PDL")) return 1;
#endif
    if (!TSGgml_IsBackendAvailable(3)) return 77;
    if (by_default && !keeps_default()) value = "0";
    const char* actual = std::getenv("GGML_CUDA_PDL");
    TSGgml_Shutdown();
    const bool same = value ? actual && !std::strcmp(actual, value) : actual == nullptr;
    std::printf("%s %s: GGML_CUDA_PDL is %s, expected %s (built with CUDA %d.%d)\n", same ? "PASS" : "FAIL", argv[1], actual ? actual : "unset",
                value ? value : "unset", TSG_CUDA_COMPILER_MAJOR, TSG_CUDA_COMPILER_MINOR);
    return same ? 0 : 1;
}
