// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_dflash_top16.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cstdint>

namespace tsg_dflash_top16
{
    namespace
    {
        using RankKey = std::uint64_t;
        using BlockSort = cub::BlockRadixSort<RankKey, threads, keys_per_thread>;

        __device__ RankKey rank_key(float value, std::uint32_t token)
        {
            auto bits = __float_as_uint(value);
            // CUB radix order puts the two encodings of zero in the same rank.
            if ((bits & 0x7fffffffu) == 0) bits = 0;
            const std::uint32_t rank = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
            // Descending radix sorts are stable. Give an earlier token priority on equal logits.
            return (static_cast<RankKey>(rank) << 32) | (0xffffffffu - token);
        }

        __global__ void select_tiles(const float* logits, RankKey* workspace)
        {
            __shared__ BlockSort::TempStorage storage;
            RankKey keys[keys_per_thread];
            const int row = blockIdx.y;
            const int tile_start = blockIdx.x * tile;
            const int thread_start = threadIdx.x * keys_per_thread;
            const float* values = logits + row * vocabulary;
            for (int i = 0; i < keys_per_thread; ++i)
            {
                const int token = tile_start + threadIdx.x + i * threads;
                keys[i] = token < vocabulary ? rank_key(values[token], token) : 0;
            }
            BlockSort(storage).SortDescending(keys);
            if (thread_start < picks)
            {
                RankKey* output = workspace + (row * tiles + blockIdx.x) * picks + thread_start;
                for (int i = 0; i < keys_per_thread; ++i) output[i] = keys[i];
            }
        }

        __global__ void merge_tiles(const RankKey* workspace, std::int32_t* indices)
        {
            __shared__ BlockSort::TempStorage storage;
            RankKey keys[keys_per_thread];
            const int row = blockIdx.x;
            const int thread_start = threadIdx.x * keys_per_thread;
            const RankKey* candidates = workspace + row * tiles * picks;
            for (int i = 0; i < keys_per_thread; ++i)
            {
                const int candidate = threadIdx.x + i * threads;
                keys[i] = candidate < tiles * picks ? candidates[candidate] : 0;
            }
            BlockSort(storage).SortDescending(keys);
            if (thread_start < picks)
            {
                std::int32_t* output = indices + row * picks + thread_start;
                for (int i = 0; i < keys_per_thread; ++i)
                    output[i] = static_cast<std::int32_t>(0xffffffffu - static_cast<std::uint32_t>(keys[i]));
            }
        }
    }

    void compute(ggml_tensor* dst, ggml_backend_t backend)
    {
        auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
        CUDA_CHECK(tsg_cuda_set_device(context->device));
        const auto stream = context->stream(context->device, 0);
        const ggml_tensor* src = dst->src[0];
        const int rows = static_cast<int>(src->ne[1]);
        auto* indices = static_cast<std::int32_t*>(dst->data);
        auto* workspace = reinterpret_cast<RankKey*>(indices + rows * picks);
        select_tiles<<<dim3(tiles, rows), threads, 0, stream>>>(static_cast<const float*>(src->data), workspace);
        CUDA_CHECK(cudaGetLastError());
        merge_tiles<<<rows, threads, 0, stream>>>(workspace, indices);
        CUDA_CHECK(cudaGetLastError());
    }
}
