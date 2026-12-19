// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

namespace
{
    __global__ void byte_lookup(const std::uint8_t* packed, const std::uint32_t* table, std::uint32_t* output, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) output[i] = table[packed[i]];
    }
}

void tsg_cuda_byte_lookup(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* ctx = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(ctx->device));
    const int count = static_cast<int>(ggml_nelements(dst));
    constexpr int threads = 256;
    byte_lookup<<<(count - 1) / threads + 1, threads, 0, ctx->stream(ctx->device, 0)>>>(
        static_cast<const std::uint8_t*>(dst->src[0]->data), static_cast<const std::uint32_t*>(dst->src[1]->data),
        static_cast<std::uint32_t*>(dst->data), count);
    CUDA_CHECK(cudaGetLastError());
}
