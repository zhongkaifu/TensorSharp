// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

namespace tsg {
// On Hopper and later ggml-cuda starts a kernel while the one before it still runs (programmatic dependent launch, PDL), and the
// kernel waits on the device for that one's results. It is safe while no kernel reads such a result above its wait, and which loads
// end up there is the CUDA compiler's choice. So on compute capability 12 a library keeps ggml's default (on) only where the kernels
// that nvcc (major.minor) made for that architecture were checked: sm_120 from CUDA 13.0 and 13.2. The release packages are built with
// 13.4, which is not checked yet. Add a compiler after a clean eng/validation/cuda-pdl-scan.py of a library it built and a run of
// GgmlCudaDependentLaunchTests with GGML_CUDA_PDL=1 (eng/validation/README-qwen-native-scales.md).
// Other architectures keep ggml's default, as they always have.
constexpr bool keeps_cuda_dependent_launch(int compiler_major, int compiler_minor, int capability_major, int capability_minor) {
    if (capability_major != 12) return true;
    return capability_minor == 0 && compiler_major == 13 && (compiler_minor == 0 || compiler_minor == 2);
}

enum class CudaPdlDefaultResult { Unchanged, Disabled, Error };

// Separate environment policy from hardware discovery so explicit settings
// can be checked without a CUDA device.
CudaPdlDefaultResult apply_cuda_pdl_default(bool keep);

// Call before ggml's first CUDA device registration/enumeration. The upstream
// launch helpers cache their environment setting on first use.
bool configure_cuda_launch_policy();
}
