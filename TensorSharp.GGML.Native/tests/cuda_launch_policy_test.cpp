// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Who decides about ggml-cuda's programmatic dependent launch (PDL) on compute capability 12: the compiler that built the kernels.
// Where its output was checked the library keeps ggml's default (on); elsewhere it sets GGML_CUDA_PDL=0, unless the user set the
// variable. No device needed. Usage: <test> compilers|keep|unset|0|1.
#include "ggml_ops_cuda_launch_policy.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int compilers() {
    const struct { int compiler_major, compiler_minor, capability_major, capability_minor; bool keep; } expected[] = {
        {13, 0, 12, 0, true}, {13, 2, 12, 0, true},   // scanned: sm_120 kernels of 13.0.88 and 13.2.86
        {13, 4, 12, 0, true},                         // and of 13.4.92, the release packages' compiler (release-binaries.yml)
        {13, 1, 12, 0, false}, {13, 3, 12, 0, false}, {13, 5, 12, 0, false}, {14, 0, 12, 0, false}, {14, 2, 12, 0, false}, {0, 0, 12, 0, false}, // never scanned
        {13, 0, 12, 1, false}, {13, 2, 12, 1, false}, {13, 4, 12, 1, false}, // GB10: no sm_121 kernel was scanned
        {13, 4, 8, 6, true}, {13, 4, 9, 0, true}, {13, 4, 10, 0, true},      // other architectures keep ggml's default
    };
    int wrong = 0;
    for (const auto & e : expected) {
        if (tsg::keeps_cuda_dependent_launch(e.compiler_major, e.compiler_minor, e.capability_major, e.capability_minor) == e.keep) continue;
        std::printf("FAIL CUDA %d.%d on compute capability %d.%d: expected %s\n", e.compiler_major, e.compiler_minor,
                    e.capability_major, e.capability_minor, e.keep ? "ggml's default" : "off");
        ++wrong;
    }
    if (wrong == 0) std::printf("PASS CUDA compilers\n");
    return wrong == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    if (!std::strcmp(argv[1], "compilers")) return compilers();
    const bool keep = !std::strcmp(argv[1], "keep");
    const bool unset = keep || !std::strcmp(argv[1], "unset");
    if (!unset && std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1")) return 2;
#ifdef _WIN32
    if (_putenv_s("GGML_CUDA_PDL", unset ? "" : argv[1])) return 1;
#else
    if (unset ? unsetenv("GGML_CUDA_PDL") : setenv("GGML_CUDA_PDL", argv[1], 1)) return 1;
#endif
    const auto result = tsg::apply_cuda_pdl_default(keep);
    const char* value = std::getenv("GGML_CUDA_PDL");
    if (unset && !keep) {
        if (result != tsg::CudaPdlDefaultResult::Disabled || !value || std::strcmp(value, "0")) return 1;
        if (tsg::apply_cuda_pdl_default(false) != tsg::CudaPdlDefaultResult::Unchanged) return 1;
    } else {
        if (result != tsg::CudaPdlDefaultResult::Unchanged) return 1;
        if (unset ? value != nullptr : (!value || std::strcmp(value, argv[1]))) return 1;
    }
    std::printf("PASS CUDA launch policy %s\n", argv[1]);
    return 0;
}
