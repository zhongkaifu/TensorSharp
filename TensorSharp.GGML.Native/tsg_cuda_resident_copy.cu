// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "tsg_cuda_resident_copy.h"

#include <algorithm>
#include <cuda_runtime.h>

namespace {
constexpr int BatchCopies = 64;

struct CopyBatch {
    TsgCudaResidentF32Copy copies[BatchCopies];
};

static_assert(sizeof(CopyBatch) <= 4096, "resident copies fit in a CUDA kernel parameter batch");

template <typename Word>
__device__ void copy_rows(const TsgCudaResidentF32Copy& copy)
{
    const std::uint64_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint64_t step = gridDim.x * blockDim.x;
    const std::uint64_t width = copy.row_bytes / sizeof(Word);
    if (copy.rows == 1)
    {
        auto* src = reinterpret_cast<const Word*>(copy.source);
        auto* dst = reinterpret_cast<Word*>(copy.target);
        for (std::uint64_t i = first; i < width; i += step)
            dst[i] = src[i];
        return;
    }
    for (std::uint64_t i = first; i < copy.rows * width; i += step)
    {
        const std::uint64_t row = i / width;
        const std::uint64_t col = i % width;
        auto* src = reinterpret_cast<const Word*>(copy.source + row * copy.source_stride);
        auto* dst = reinterpret_cast<Word*>(copy.target + row * copy.target_stride);
        dst[col] = src[col];
    }
}

__global__ void copy_resident_f32(CopyBatch batch)
{
    const auto& copy = batch.copies[blockIdx.y];
    const std::uint64_t alignment = reinterpret_cast<std::uintptr_t>(copy.source)
        | reinterpret_cast<std::uintptr_t>(copy.target) | copy.row_bytes | copy.source_stride | copy.target_stride;
    if (alignment % alignof(uint4) == 0)
        copy_rows<uint4>(copy);
    else
        copy_rows<std::uint32_t>(copy);
}
} // namespace

cudaError_t tsg_cuda_copy_resident_f32(const TsgCudaResidentF32Copy* copies, int count) noexcept
{
    cudaError_t status = cudaSuccess;
    for (int first = 0; first < count; first += BatchCopies)
    {
        const int size = std::min(BatchCopies, count - first);
        CopyBatch batch{};
        std::copy_n(copies + first, size, batch.copies);
        copy_resident_f32<<<dim3(32, size), 256, 0, cudaStreamPerThread>>>(batch);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
    }
    // Drain even if a later launch failed, while every cache entry is held by the caller.
    const cudaError_t completed = cudaStreamSynchronize(cudaStreamPerThread);
    return status == cudaSuccess ? completed : status;
}
