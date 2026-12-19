#pragma once

// A ggml-cuda device index is a CUDA runtime ordinal only while every ggml device is its own GPU. GGML_CUDA_DEVICES=N
// exposes N devices over the GPUs present (ggml assigns index i the GPU i % GPUs) and ggml selects one through
// ggml_cuda_set_device, which maps the index. TensorSharp's kernels and hand-offs take the same index from a backend
// context (ggml_backend_cuda_context::device), so every CUDA runtime call they make with it maps it the same way here:
// cudaSetDevice(context->device) named no device for an index past the GPUs ("invalid device ordinal", and CUDA_CHECK
// aborted the process). An ordinal the runtime itself returned (cudaGetDevice, cudaPointerGetAttributes) is already a
// GPU's and is used as it is.

#include "tsg_cuda_ggml_common.cuh"

// The CUDA runtime ordinal of the GPU behind ggml-cuda device `device`. An index ggml does not know is returned as it is,
// so the runtime call it reaches reports it.
static inline int tsg_cuda_ordinal(int device)
{
    const ggml_cuda_device_info & info = ggml_cuda_info();
    return device >= 0 && device < info.device_count ? info.devices[device].physical_device : device;
}

// cudaSetDevice for a ggml-cuda device index.
static inline cudaError_t tsg_cuda_set_device(int device)
{
    return cudaSetDevice(tsg_cuda_ordinal(device));
}

// Whether two ggml-cuda devices are one GPU (emulated devices share it): memory of one is the other's, a copy between
// them is a device copy, and neither peer access nor an NCCL rank of its own exists between them.
static inline bool tsg_cuda_same_gpu(int a, int b)
{
    return tsg_cuda_ordinal(a) == tsg_cuda_ordinal(b);
}
