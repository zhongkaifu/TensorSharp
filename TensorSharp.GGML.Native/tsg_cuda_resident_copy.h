// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cstdint>

// Source and target are exact host cache keys. All offsets and strides are in bytes.
struct TsgResidentF32Copy {
    void* source;
    void* target;
    std::int64_t source_offset;
    std::int64_t target_offset;
    std::int64_t row_bytes;
    std::int64_t rows;
    std::int64_t source_stride;
    std::int64_t target_stride;
};

#if defined(TSG_GGML_USE_CUDA)
#include <cuda_runtime_api.h>

struct TsgCudaResidentF32Copy {
    const char* source;
    char* target;
    std::uint64_t row_bytes;
    std::uint64_t rows;
    std::uint64_t source_stride;
    std::uint64_t target_stride;
};

// The caller selects the CUDA device, orders earlier work, and holds the cache lock.
cudaError_t tsg_cuda_copy_resident_f32(const TsgCudaResidentF32Copy* copies, int count) noexcept;
#endif
