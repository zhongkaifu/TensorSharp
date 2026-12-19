// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_cuda_greedy_head.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

#include <climits>

namespace
{
    constexpr int threads = 128;
    constexpr int lanes = 32;
    constexpr int warps = threads / lanes;

    struct Candidate
    {
        uint32_t key;
        int id;
    };
    static_assert(sizeof(Candidate) == 2 * sizeof(int32_t));

    __device__ Candidate best_of(Candidate a, Candidate b)
    {
        return (b.key > a.key || (b.key == a.key && b.id < a.id)) ? b : a;
    }

    __device__ Candidate warp_best(Candidate best)
    {
        for (int offset = lanes / 2; offset > 0; offset /= 2)
        {
            Candidate peer{__shfl_down_sync(0xffffffffu, best.key, offset),
                           __shfl_down_sync(0xffffffffu, best.id, offset)};
            best = best_of(best, peer);
        }
        return best;
    }

    __device__ Candidate block_best(Candidate best)
    {
        __shared__ Candidate warp_results[warps];
        best = warp_best(best);
        if (threadIdx.x % lanes == 0) warp_results[threadIdx.x / lanes] = best;
        __syncthreads();
        if (threadIdx.x < lanes)
            best = warp_best(threadIdx.x < warps ? warp_results[threadIdx.x] : Candidate{0, INT_MAX});
        return best;
    }

    // Keep the host's ordered comparison. A leading NaN wins, later NaNs lose, ties pick the lower id.
    // Suppression assigns -inf before comparing (which also handles a NaN or +inf at a masked id).
    template <bool Masked>
    __global__ void greedy_head_tiles(const float* logits, const float* mask, Candidate* partials, int vocab)
    {
        const int row = blockIdx.y;
        const int start = blockIdx.x * TSG_CUDA_GREEDY_TILE;
        const int end = min(start + TSG_CUDA_GREEDY_TILE, vocab);
        const float* values = logits + static_cast<int64_t>(row) * vocab;
        Candidate best{0, INT_MAX};
        for (int i = start + threadIdx.x; i < end; i += threads)
        {
            float value = values[i];
            if constexpr (Masked)
            {
                const uint32_t bias = __float_as_uint(mask[i]);
                if (bias == 0xff800000u) value = -INFINITY;
                else if ((bias & 0x7fffffffu) != 0) value += mask[i];
            }
            uint32_t bits = __float_as_uint(value);
            const uint32_t magnitude = bits & 0x7fffffffu;
            if (magnitude > 0x7f800000u) bits = i == 0 ? 0x7f800000u : 0xff800000u;
            if (magnitude == 0) bits = 0;
            // The integer order preserves subnormals even on devices compiling float comparisons with FTZ.
            const uint32_t key = (bits >> 31) != 0 ? ~bits : (bits ^ 0x80000000u);
            best = best_of(best, {key, i});
        }
        best = block_best(best);
        if (threadIdx.x == 0) partials[row * gridDim.x + blockIdx.x] = best;
    }

    __global__ void greedy_head_merge(const Candidate* partials, int tiles, int32_t* ids)
    {
        const int row = blockIdx.x;
        Candidate best{0, INT_MAX};
        for (int tile = threadIdx.x; tile < tiles; tile += threads)
            best = best_of(best, partials[row * tiles + tile]);
        best = block_best(best);
        if (threadIdx.x == 0) ids[row] = best.id;
    }
}

void tsg_cuda_greedy_head_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    const ggml_tensor* logits = dst->src[0];
    const ggml_tensor* mask = dst->src[1];
    int vocab = static_cast<int>(logits->ne[0]);
    int rows = static_cast<int>(logits->ne[1]);
    int tiles = (vocab + TSG_CUDA_GREEDY_TILE - 1) / TSG_CUDA_GREEDY_TILE;
    auto* ids = static_cast<int32_t*>(dst->data);
    auto* partials = reinterpret_cast<Candidate*>(ids + ((rows + 1) & ~1));
    const dim3 grid(tiles, rows);
    if (mask != nullptr)
        greedy_head_tiles<true><<<grid, threads, 0, stream>>>(
            static_cast<const float*>(logits->data), static_cast<const float*>(mask->data), partials, vocab);
    else
        greedy_head_tiles<false><<<grid, threads, 0, stream>>>(
            static_cast<const float*>(logits->data), nullptr, partials, vocab);
    CUDA_CHECK(cudaGetLastError());
    greedy_head_merge<<<rows, threads, 0, stream>>>(partials, tiles, ids);
    CUDA_CHECK(cudaGetLastError());
}
