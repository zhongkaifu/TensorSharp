// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math_constants.h>
#include <mma.h>

namespace tsg_qsa_prefill_pipeline
{
    constexpr int rows = 32;
    constexpr int pools = 64;
    constexpr int threads = 512;
    constexpr int width = 128;
    constexpr int heads = 4;
    constexpr int warp_size = 32;
    constexpr int mma_size = 16;
    constexpr int tile_heads = rows * heads;
    constexpr int head_warps = tile_heads / mma_size;
    constexpr int vectors = width / 8;
    constexpr int query_bytes = tile_heads * width * sizeof(__nv_bfloat16);
    constexpr int key_bytes = pools * width * sizeof(__nv_bfloat16);
    constexpr int dot_bytes = (threads / warp_size) * mma_size * mma_size * sizeof(float);
    constexpr int shared_bytes = query_bytes + 2 * key_bytes + dot_bytes;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    template <int Entities>
    __device__ __forceinline__ int stage_vector(int i)
    {
        constexpr int tile_vectors = mma_size / 8;
        const int entity = i / vectors;
        const int feature = i % vectors;
        return (feature / tile_vectors * Entities + entity) * tile_vectors + feature % tile_vectors;
    }

    __device__ __forceinline__ void load_keys(__nv_bfloat16* stage, const __nv_bfloat16* keys,
                                             int first_pool, int pool_count)
    {
        auto* dest = reinterpret_cast<uint4*>(stage);
        const auto* source = reinterpret_cast<const uint4*>(keys);
        for (int i = threadIdx.x; i < pools * vectors; i += threads)
        {
            const bool valid = first_pool + i / vectors < pool_count;
            const uint4* from = source + (valid ? static_cast<int64_t>(first_pool) * vectors + i : 0);
            const unsigned to = static_cast<unsigned>(__cvta_generic_to_shared(dest + stage_vector<pools>(i)));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                :: "r"(to), "l"(from), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    __device__ __forceinline__ void wait_for_keys()
    {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }
#endif

    // While Tensor Cores read one key stage, the next tile moves into the other.
    // The head, dot-product and masking arithmetic retains the ordinary BF16 score order.
    __global__ void __launch_bounds__(threads) score(const __nv_bfloat16* query, const __nv_bfloat16* keys,
        const float* weights, const half* visibility, float* output, int pool_count, int row_count,
        int start, int floor, int block_size)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace nvcuda;
        extern __shared__ __align__(32) unsigned char storage[];
        auto* query_tile = reinterpret_cast<__nv_bfloat16*>(storage);
        auto* key_tiles = reinterpret_cast<__nv_bfloat16*>(storage + query_bytes);
        auto* dots = reinterpret_cast<float*>(storage + query_bytes + 2 * key_bytes);

        const int tile_count = (pool_count - 1) / pools + 1;
        const int tiles_per_split = (tile_count - 1) / gridDim.y + 1;
        const int first_tile = blockIdx.y * tiles_per_split;
        const int last_tile = min(tile_count, first_tile + tiles_per_split);
        if (first_tile >= last_tile) return;

        const int first_row = blockIdx.x * rows;
        const int warp = threadIdx.x / warp_size, lane = threadIdx.x % warp_size;
        const int first_head = (warp % head_warps) * mma_size;
        const int key_offset = (warp / head_warps) * 2 * mma_size;
        float* warp_dots = dots + warp * mma_size * mma_size;

        load_keys(key_tiles, keys, first_tile * pools, pool_count);
        const auto* query_vectors = reinterpret_cast<const uint4*>(query);
        auto* staged_query = reinterpret_cast<uint4*>(query_tile);
        for (int i = threadIdx.x; i < tile_heads * vectors; i += threads)
        {
            const int row = first_row + i / (vectors * heads);
            staged_query[stage_vector<tile_heads>(i)] = row < row_count
                ? query_vectors[static_cast<int64_t>(first_row) * heads * vectors + i] : make_uint4(0, 0, 0, 0);
        }
        wait_for_keys();

        for (int tile = first_tile; tile < last_tile; ++tile)
        {
            const int stage = (tile - first_tile) & 1;
            const auto* key_tile = key_tiles + stage * pools * width;
            const int first_pool = tile * pools;
            const bool has_next = tile + 1 < last_tile;
            if (has_next)
                load_keys(key_tiles + (stage ^ 1) * pools * width, keys, first_pool + pools, pool_count);

            wmma::fragment<wmma::accumulator, mma_size, mma_size, mma_size, float> lo, hi;
            wmma::fill_fragment(lo, 0.f);
            wmma::fill_fragment(hi, 0.f);
#pragma unroll
            for (int d = 0; d < width; d += mma_size)
            {
                wmma::fragment<wmma::matrix_a, mma_size, mma_size, mma_size, __nv_bfloat16, wmma::row_major> kl, kh;
                wmma::fragment<wmma::matrix_b, mma_size, mma_size, mma_size, __nv_bfloat16, wmma::col_major> q;
                // In feature-tiled storage adjacent 16-value rows of one MMA tile
                // sit together in shared memory. Global loads still read whole 16-byte vectors.
                const int key_start = d * pools + key_offset * mma_size;
                const int query_start = d * tile_heads + first_head * mma_size;
                wmma::load_matrix_sync(kl, key_tile + key_start, mma_size);
                wmma::load_matrix_sync(kh, key_tile + key_start + mma_size * mma_size, mma_size);
                wmma::load_matrix_sync(q, query_tile + query_start, mma_size);
                wmma::mma_sync(lo, kl, q, lo);
                wmma::mma_sync(hi, kh, q, hi);
            }

#pragma unroll
            for (int part = 0; part < 2; ++part)
            {
                wmma::store_matrix_sync(warp_dots, part == 0 ? lo : hi, mma_size, wmma::mem_col_major);
                __syncwarp();
#pragma unroll
                for (int r = lane / mma_size; r < mma_size / heads; r += 2)
                {
                    const int row = first_row + first_head / heads + r;
                    const int pool = first_pool + key_offset + part * mma_size + lane % mma_size;
                    if (row >= row_count || pool >= pool_count) continue;
                    float sum = 0.f;
#pragma unroll
                    for (int h = 0; h < heads; ++h)
                    {
                        const float d = warp_dots[(r * heads + h) * mma_size + lane % mma_size];
                        sum += fmaxf(d, 0.f) * weights[row * heads + h];
                    }
                    const int64_t index = static_cast<int64_t>(row) * pool_count + pool;
                    const int64_t open = block_size > 0 ? (static_cast<int64_t>(start) + row + 1) / block_size : 0;
                    const float mask = block_size > 0 ? (pool >= floor && pool < open ? 0.f : -CUDART_INF_F)
                                                      : __half2float(visibility[index]);
                    output[index] = sum + mask;
                }
                __syncwarp();
            }

            if (has_next) wait_for_keys();
        }
#endif
    }
}
