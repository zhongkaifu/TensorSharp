// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_qsa_keys.h"
#include "tsg_cuda_qsa_prefill_pipeline.cuh"
#include "../TensorSharp.Backends.Cuda/native/kernels/tensorsharp_qsa_topk.cuh"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"
#include "../TensorSharp.Backends.Cuda/native/kernels/tensorsharp_graph_qsa_attention.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <algorithm>
#include <cuda_bf16.h>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <math_constants.h>
#include <mma.h>

namespace tsg_qsa_topk
{
    // ggml ranks the full raw row and then compacts only visible winners.
    __global__ void select512(const float* scores, const int64_t* positions, int32_t* cells, int pools, int window, int cell_stride)
    {
        select512_impl<true>(scores, positions, cells, cells + static_cast<int64_t>(gridDim.x) * cell_stride,
            pools, window, cell_stride);
    }
}

namespace
{
    constexpr int width = 128;
    constexpr int cache_width = 2 * width;
    constexpr int ratio = 4;
    constexpr int warp_size = 32;
    constexpr int values_per_lane = width / warp_size;

    constexpr int prefill_threads = 128;
    constexpr int picks_per_thread = 4;
    constexpr int decode_compact_window = prefill_threads * 32 * ratio;
    constexpr int decode_top_k = prefill_threads * picks_per_thread;
    constexpr int decode_sort_items = 32;
    constexpr int decode_sort_pools = prefill_threads * decode_sort_items;
    constexpr int index_heads = 4;
    constexpr int decode_score_warps = 8;
    constexpr int decode_keys_per_warp = 8;
    constexpr int decode_score_keys = decode_score_warps * decode_keys_per_warp;
    constexpr int index_mma_size = 16;
    constexpr int bf16_index_rows = 32;
    constexpr int bf16_index_pools = 64;
    constexpr int bf16_index_threads = 512;

    // Keep 128 query heads resident in shared memory while walking a range
    // of pooled keys. Tensor Cores multiply BF16 inputs and accumulate F32.
    __global__ void __launch_bounds__(bf16_index_threads) qsa_prefill_index_bf16(
        const __nv_bfloat16* query, const __nv_bfloat16* key, const float* weights, const half* visibility,
        float* output, int pools, int rows, int start, int floor, int block_size)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace nvcuda;
        constexpr int vectors = width / 8;
        constexpr int n_warps = bf16_index_threads / warp_size;
        constexpr int heads_per_tile = bf16_index_rows * index_heads;
        constexpr int warps_per_key_group = heads_per_tile / index_mma_size;
        constexpr int row_heads_per_warp = index_mma_size / index_heads;
        constexpr int scratch_bytes = bf16_index_pools * width * sizeof(__nv_bfloat16);
        static_assert(scratch_bytes == n_warps * index_mma_size * index_mma_size * sizeof(float));
        __shared__ __align__(32) __nv_bfloat16 query_tile[heads_per_tile * width];
        __shared__ __align__(32) char scratch[scratch_bytes];
        auto* key_tile = reinterpret_cast<__nv_bfloat16*>(scratch);
        auto* warp_dots = reinterpret_cast<float*>(scratch) + (threadIdx.x / warp_size) * index_mma_size * index_mma_size;

        const int row_base = blockIdx.x * bf16_index_rows;
        const int warp = threadIdx.x / warp_size, lane = threadIdx.x % warp_size;
        const int first_head = (warp % warps_per_key_group) * index_mma_size;
        const int key_offset = (warp / warps_per_key_group) * 2 * index_mma_size;
        const auto* query_vectors = reinterpret_cast<const uint4*>(query);
        auto* staged_query = reinterpret_cast<uint4*>(query_tile);
        for (int i = threadIdx.x; i < heads_per_tile * vectors; i += bf16_index_threads)
        {
            const int row = row_base + i / (vectors * index_heads);
            staged_query[i] = row < rows ? query_vectors[static_cast<int64_t>(row_base) * index_heads * vectors + i]
                                         : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        const int key_tiles = (pools - 1) / bf16_index_pools + 1;
        const int tiles_per_split = (key_tiles - 1) / gridDim.y + 1;
        const int first_tile = blockIdx.y * tiles_per_split;
        const int last_tile = min(key_tiles, first_tile + tiles_per_split);
        const auto* key_vectors = reinterpret_cast<const uint4*>(key);
        auto* staged_keys = reinterpret_cast<uint4*>(key_tile);
        for (int t = first_tile; t < last_tile; ++t)
        {
            const int pool_base = t * bf16_index_pools;
            for (int i = threadIdx.x; i < bf16_index_pools * vectors; i += bf16_index_threads)
            {
                const int pool = pool_base + i / vectors;
                staged_keys[i] = pool < pools ? key_vectors[static_cast<int64_t>(pool_base) * vectors + i]
                                              : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            wmma::fragment<wmma::accumulator, index_mma_size, index_mma_size, index_mma_size, float> lo, hi;
            wmma::fill_fragment(lo, 0.f);
            wmma::fill_fragment(hi, 0.f);
#pragma unroll
            for (int d = 0; d < width; d += index_mma_size)
            {
                wmma::fragment<wmma::matrix_a, index_mma_size, index_mma_size, index_mma_size, __nv_bfloat16, wmma::row_major>
                    k_lo, k_hi;
                wmma::fragment<wmma::matrix_b, index_mma_size, index_mma_size, index_mma_size, __nv_bfloat16, wmma::col_major> q;
                wmma::load_matrix_sync(k_lo, key_tile + key_offset * width + d, width);
                wmma::load_matrix_sync(k_hi, key_tile + (key_offset + index_mma_size) * width + d, width);
                wmma::load_matrix_sync(q, query_tile + first_head * width + d, width);
                wmma::mma_sync(lo, k_lo, q, lo);
                wmma::mma_sync(hi, k_hi, q, hi);
            }
            // The key tile is dead. Reuse its storage for each warp's
            // transpose, so adjacent lanes read adjacent pool scores.
            __syncthreads();
#pragma unroll
            for (int half_tile = 0; half_tile < 2; ++half_tile)
            {
                wmma::store_matrix_sync(warp_dots, half_tile == 0 ? lo : hi, index_mma_size, wmma::mem_col_major);
                __syncwarp();
#pragma unroll
                for (int r = lane / index_mma_size; r < row_heads_per_warp; r += 2)
                {
                    const int row = row_base + first_head / index_heads + r;
                    const int pool = pool_base + key_offset + half_tile * index_mma_size + lane % index_mma_size;
                    if (row >= rows || pool >= pools) continue;
                    float sum = 0.f;
#pragma unroll
                    for (int h = 0; h < index_heads; ++h)
                    {
                        const float d = warp_dots[(r * index_heads + h) * index_mma_size + lane % index_mma_size];
                        sum += fmaxf(d, 0.f) * weights[row * index_heads + h];
                    }
                    const int64_t index = static_cast<int64_t>(row) * pools + pool;
                    const int64_t open = block_size > 0 ? (static_cast<int64_t>(start) + row + 1) / block_size : 0;
                    const float mask = block_size > 0 ? (pool >= floor && pool < open ? 0.f : -CUDART_INF_F)
                                                      : __half2float(visibility[index]);
                    output[index] = sum + mask;
                }
                __syncwarp();
            }
            __syncthreads();
        }
#endif
    }

    // A single index query has four F32 heads. Each warp scores eight pooled rows in
    // the order supplied by the row map. Widen the four F16 values per lane in registers,
    // keeping the ordinary indexer's FP32 products and warp reduction.
    __global__ void qsa_decode_scores_vec(const float* query, const half* cache, const int32_t* key_rows,
        const float* weights, const half* visibility, float* output, int pools, int64_t key_stride)
    {
        __shared__ __align__(16) float query_tile[index_heads * width];
        __shared__ float scores[decode_score_keys];
        const int tid = threadIdx.x, warp = tid / warp_size, lane = tid % warp_size;
        const int first = blockIdx.x * decode_score_keys;
        for (int i = tid; i < index_heads * width; i += blockDim.x)
            query_tile[i] = query[i];
        __syncthreads();

        float4 q[index_heads];
#pragma unroll
        for (int head = 0; head < index_heads; ++head)
            q[head] = *reinterpret_cast<const float4*>(&query_tile[head * width + lane * values_per_lane]);

        for (int k = 0; k < decode_keys_per_warp; ++k)
        {
            const int local = warp * decode_keys_per_warp + k, pool = first + local;
            if (pool >= pools) break;
            const auto* key = reinterpret_cast<const half2*>(cache + static_cast<int64_t>(key_rows[pool]) * key_stride);
            const float2 ab = __half22float2(key[lane * 2]), cd = __half22float2(key[lane * 2 + 1]);
            float score = 0.0f;
#pragma unroll
            for (int head = 0; head < index_heads; ++head)
            {
                float dot = 0.0f;
                ggml_cuda_mad(dot, q[head].x, ab.x);
                ggml_cuda_mad(dot, q[head].y, ab.y);
                ggml_cuda_mad(dot, q[head].z, cd.x);
                ggml_cuda_mad(dot, q[head].w, cd.y);
                dot = warp_reduce_sum<warp_size>(dot);
                if (lane == 0)
                    score += (dot > 0.0f ? dot : 0.0f) * weights[head];
            }
            if (lane == 0)
                scores[local] = score;
        }

        __syncthreads();
        if (tid < decode_score_keys && first + tid < pools)
            output[first + tid] = scores[tid] + __half2float(visibility[first + tid]);
    }

    struct alignas(8) DecodeKey4 { half2 ab, cd; };

    // Each warp reads its query from cache and scores a small group of pooled keys without a CTA barrier.
    // Interleave the four head reductions while keeping each dot's FMA sequence and XOR tree.
    template<int warps, int keys_per_warp>
    __global__ void qsa_decode_scores_tiled(const float4* query, const half* cache, const int32_t* key_rows,
        const float* weights, const half* visibility, float* output, int pools, int64_t key_stride)
    {
        const int warp = threadIdx.x / warp_size, lane = threadIdx.x % warp_size;
        const int first = (blockIdx.x * warps + warp) * keys_per_warp;
        if (first >= pools) return;
        float4 q[index_heads];
#pragma unroll
        for (int h = 0; h < index_heads; ++h)
            q[h] = query[h * warp_size + lane];

        for (int k = 0; k < keys_per_warp && first + k < pools; ++k)
        {
            const int pool = first + k;
            const auto key = reinterpret_cast<const DecodeKey4*>(cache + static_cast<int64_t>(key_rows[pool]) * key_stride)[lane];
            const float2 ab = __half22float2(key.ab), cd = __half22float2(key.cd);
            float dots[index_heads] = {};
#pragma unroll
            for (int h = 0; h < index_heads; ++h)
            {
                ggml_cuda_mad(dots[h], q[h].x, ab.x);
                ggml_cuda_mad(dots[h], q[h].y, ab.y);
                ggml_cuda_mad(dots[h], q[h].z, cd.x);
                ggml_cuda_mad(dots[h], q[h].w, cd.y);
            }
#pragma unroll
            for (int offset = warp_size / 2; offset != 0; offset /= 2)
#pragma unroll
                for (int h = 0; h < index_heads; ++h)
                    dots[h] += ggml_cuda_shfl_xor(dots[h], offset, warp_size);

            if (lane == 0)
            {
                float score = 0.f;
#pragma unroll
                for (int h = 0; h < index_heads; ++h)
                    score += (dots[h] > 0.f ? dots[h] : 0.f) * weights[h];
                output[pool] = score + __half2float(visibility[pool]);
            }
        }
    }

    // Retain exactly the upstream TopKMask's selected blocks, ordered by cell. The
    // QSA region has a purely causal mask and its extra cells are the incomplete block.
    __global__ void qsa_compact_selected_cells(const int32_t* picks, int pick_stride, int pick_count,
        const float* scores, int score_stride, const int64_t* positions, int window,
        int32_t* output, int32_t* counts, int cell_stride)
    {
        const int row = blockIdx.x, tid = threadIdx.x;
        const int64_t position = positions[row];
        auto* cells = output + static_cast<int64_t>(row) * cell_stride;
        if (position < 0 || position >= window)
        {
            if (counts != nullptr)
            {
                if (tid == 0) counts[row] = 0;
            }
            else
                for (int c = tid; c < cell_stride; c += blockDim.x) cells[c] = -1;
            return;
        }
        const int complete = static_cast<int>(position + 1) / ratio;
        const int tail = static_cast<int>(position + 1) % ratio;
        constexpr int invalid = INT_MAX;
        int blocks[picks_per_thread];
        int valid = 0;
        for (int i = 0; i < picks_per_thread; ++i)
        {
            const int index = tid * picks_per_thread + i;
            const int pick = index < pick_count ? picks[static_cast<int64_t>(row) * pick_stride + index] : -1;
            if (pick >= 0 && pick < complete && scores[static_cast<int64_t>(row) * score_stride + pick] > -CUDART_INF_F)
            {
                blocks[i] = pick;
                ++valid;
            }
            else blocks[i] = invalid;
        }
        using Sort = cub::BlockRadixSort<int, prefill_threads, picks_per_thread>;
        __shared__ Sort::TempStorage scratch;
        __shared__ int selected;
        if (tid == 0) selected = 0;
        __syncthreads();
        if (valid != 0) atomicAdd(&selected, valid);
        Sort(scratch).Sort(blocks);
        for (int i = 0; i < picks_per_thread; ++i)
        {
            if (blocks[i] == invalid) break;
            const int write = (tid * picks_per_thread + i) * ratio;
            for (int c = 0; c < ratio; ++c) cells[write + c] = blocks[i] * ratio + c;
        }
        __syncthreads();
        if (tid < tail) cells[selected * ratio + tid] = complete * ratio + tid;
        const int n = selected * ratio + tail;
        if (counts != nullptr)
        {
            if (tid == 0) counts[row] = n;
        }
        else
            for (int c = n + tid; c < cell_stride; c += blockDim.x) cells[c] = -1;
    }

    using DecodeCellScan = cub::BlockScan<int, prefill_threads>;

    __device__ __forceinline__ void emit_decode_cells(unsigned int blocks, int complete, int tail,
        int32_t* cells, int cell_stride, bool aligned, DecodeCellScan::TempStorage& scratch)
    {
        static_assert(ratio == 4);
        const int tid = threadIdx.x;
        int offset, selected;
        DecodeCellScan(scratch).ExclusiveSum(__popc(blocks), offset, selected);
        for (; blocks != 0; blocks &= blocks - 1)
        {
            const int block = tid * 32 + __ffs(blocks) - 1;
            const int first = block * ratio;
            if (aligned)
                reinterpret_cast<int4*>(cells)[offset] = make_int4(first, first + 1, first + 2, first + 3);
            else
                for (int c = 0; c < ratio; ++c) cells[offset * ratio + c] = first + c;
            ++offset;
        }
        if (tid < tail) cells[selected * ratio + tid] = complete * ratio + tid;
        for (int c = selected * ratio + tail + tid; c < cell_stride; c += blockDim.x) cells[c] = -1;
    }

    // TopK returns distinct block IDs. For a short enough cache, a bit per ID and
    // a prefix sum emit the same sorted cells without sorting the 512 picks.
    __global__ void qsa_compact_decode_cells(const int32_t* picks, int pick_count, const float* scores,
        const int64_t* positions, int window, int32_t* cells, int cell_stride)
    {
        const int tid = threadIdx.x;
        const int64_t position = positions[0];
        if (position < 0 || position >= window)
        {
            for (int c = tid; c < cell_stride; c += blockDim.x) cells[c] = -1;
            return;
        }
        const int complete = static_cast<int>(position + 1) / ratio;
        const int tail = static_cast<int>(position + 1) % ratio;
        __shared__ unsigned int picked[prefill_threads];
        picked[tid] = 0;
        __syncthreads();
        for (int i = tid; i < pick_count; i += blockDim.x)
        {
            const int pick = picks[i];
            if (pick >= 0 && pick < complete && scores[pick] > -CUDART_INF_F)
                atomicOr(&picked[pick / 32], 1u << (pick % 32));
        }
        __syncthreads();

        __shared__ DecodeCellScan::TempStorage scratch;
        emit_decode_cells(picked[tid], complete, tail, cells, cell_stride, true, scratch);
    }

    __global__ void qsa_decode_stable_top_k(const float* scores, const int64_t* positions, int pools,
        int window, int32_t* cells, int cell_stride)
    {
        const int tid = threadIdx.x;
        const int64_t position = positions[0];
        if (position < 0 || position >= window)
        {
            for (int c = tid; c < cell_stride; c += blockDim.x) cells[c] = -1;
            return;
        }
        const int complete = static_cast<int>(position + 1) / ratio;
        const int tail = static_cast<int>(position + 1) % ratio;
        using Sort = cub::BlockRadixSort<float, prefill_threads, decode_sort_items, int>;
        __shared__ union
        {
            Sort::TempStorage sort;
            DecodeCellScan::TempStorage scan;
        } scratch;
        __shared__ unsigned int picked[prefill_threads];

        // Match CUB DeviceRadixSort's stable descending order from ascending
        // column IDs, including its equivalence of the two signs of zero.
        float keys[decode_sort_items];
        int columns[decode_sort_items];
        for (int i = 0; i < decode_sort_items; ++i)
        {
            const int column = tid * decode_sort_items + i;
            columns[i] = column;
            keys[i] = column < pools ? scores[column] : -CUDART_INF_F;
        }
        Sort(scratch.sort).SortDescendingBlockedToStriped(keys, columns);
        picked[tid] = 0;
        __syncthreads();
        // As in the unfused graph, invalid winners use up rank positions.
        for (int i = 0; i < decode_top_k / prefill_threads; ++i)
        {
            const int column = columns[i];
            if (column < complete && keys[i] > -CUDART_INF_F)
                atomicOr(&picked[column / 32], 1u << (column % 32));
        }
        __syncthreads();
        const bool aligned = reinterpret_cast<uintptr_t>(cells) % alignof(int4) == 0;
        emit_decode_cells(picked[tid], complete, tail, cells, cell_stride, aligned, scratch.scan);
    }

    __global__ void qsa_indexed_decode_mask(const int32_t* cells, std::uint16_t* mask, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) mask[i] = cells[i] < 0 ? 0xFC00 : 0x0000;
    }

    __global__ void __launch_bounds__(TS_QSA_WARPS * 32) qsa_paired_coalesced_f16_d256(
        const float* q, const half* keys, const half* values, const int* cells, const int* count,
        float* out, int cap, int heads, int kv_heads, float scale, int stride, int rows)
    {
        ts_graph_qsa_attn_mma_f16_d256_impl<true, true>(q, keys, values, cells, count, out, cap, heads, kv_heads, scale, stride, rows);
    }

    struct QsaArgs
    {
        struct Slot
        {
            half* cache;
            const std::int64_t* write_row;
            const std::int32_t* rotary_position;
            std::int64_t capacity;
        };
        const float* raw;
        const float* norm;
        float* effect;
        int rotary_dims;
        float epsilon, theta_scale, frequency_scale, attention_factor;
        Slot slots[TSG_QSA_KEY_SEQUENCES];
    };

    // A warp writes one independent slot and pools its last complete block, matching the replayable GGML graph.
    // The current row's key is read from registers after F16 rounding when that row completes the block.
    __global__ void batched_qsa_store_pool(QsaArgs args)
    {
        const int sequence = blockIdx.x, lane = threadIdx.x;
        const QsaArgs::Slot& slot = args.slots[sequence];
        if (sequence == 0 && lane == 0) *args.effect = 0.0f;
        const std::int64_t p = *slot.write_row;
        if (p < 0 || p >= slot.capacity) return;
        half* row = slot.cache + p * cache_width;
        const float* raw = args.raw + sequence * width;
        const std::int64_t last = p - ((p + 1) % ratio);
        const std::int64_t first = last + 1 - ratio;

        float square_sum = 0.0f;
        float mean[values_per_lane];
#pragma unroll
        for (int i = 0; i < values_per_lane; i++)
        {
            const int col = lane * values_per_lane + i;
            const half key = __float2half_rn(raw[col]);
            row[col] = key;
            if (last != p) row[width + col] = __float2half_rn(raw[col] * 0.0f);

            if (first >= 0)
            {
                float sum = __half2float(slot.cache[first * cache_width + col]);
#pragma unroll
                for (int j = 1; j < ratio - 1; j++)
                    sum += __half2float(slot.cache[(first + j) * cache_width + col]);
                sum += __half2float(last == p ? key : slot.cache[last * cache_width + col]);
                mean[i] = sum * (1.0f / ratio);
                square_sum += mean[i] * mean[i];
            }
        }
        if (first < 0) return;
        const float inverse_rms = rsqrtf(warp_reduce_sum<warp_size>(square_sum) / width + args.epsilon);
        __shared__ float normalized[width];
#pragma unroll
        for (int i = 0; i < values_per_lane; i++)
        {
            const int col = lane * values_per_lane + i;
            normalized[col] = (mean[i] * inverse_rms) * args.norm[col];
        }
        __syncwarp();

        half* pooled = slot.cache + last * cache_width + width;
        const int pairs = args.rotary_dims / 2;
        const float position = static_cast<float>(*slot.rotary_position);
        for (int i = lane; i < pairs; i += warp_size)
        {
            const float angle = args.frequency_scale * (position * powf(args.theta_scale, static_cast<float>(i)));
            const float c = cosf(angle) * args.attention_factor;
            const float s = sinf(angle) * args.attention_factor;
            const float x = normalized[i], y = normalized[i + pairs];
            pooled[i] = __float2half_rn(x * c - y * s);
            pooled[i + pairs] = __float2half_rn(x * s + y * c);
        }
        for (int i = args.rotary_dims + lane; i < width; i += warp_size)
            pooled[i] = __float2half_rn(normalized[i]);
    }
}

bool tsg_qsa_decode_stable_top_k_supported(ggml_backend_t backend, int64_t pools)
{
#if defined(GGML_CUDA_USE_CUB) && CCCL_VERSION == 3002000
    // The pinned ggml calls stable CUB argsort for eligible single rows with
    // this CCCL. A different build can choose an unordered DeviceTopK instead.
#ifdef GGML_CUDA_TOP_K_NROWS_THRESHOLD
    if (GGML_CUDA_TOP_K_NROWS_THRESHOLD < 1) return false;
#endif
#ifdef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
    if (pools <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC) return false;
#endif
#ifdef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
    if (pools > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) return false;
#endif
    if (backend == nullptr || pools <= 1024 || pools > decode_sort_pools) return false;
    const auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    return ggml_cuda_info().devices[context->device].cc == GGML_CUDA_CC_BLACKWELL;
#else
    (void)backend;
    (void)pools;
    return false;
#endif
}

void tsg_qsa_keys_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const auto* batch = static_cast<const tsg_qsa_key_batch*>(desc->object);
    QsaArgs args{};
    args.raw = static_cast<const float*>(dst->src[0]->data);
    args.norm = static_cast<const float*>(dst->src[1]->data);
    args.effect = static_cast<float*>(dst->data);
    args.rotary_dims = batch->rotary_dims;
    args.epsilon = batch->epsilon;
    args.theta_scale = batch->theta_scale;
    args.frequency_scale = batch->frequency_scale;
    args.attention_factor = batch->attention_factor;
    for (int i = 0; i < batch->sequences; i++)
    {
        const auto& slot = batch->slots[i];
        GGML_ASSERT(slot.cache->data != nullptr && slot.write_row->data != nullptr && slot.rotary_position->data != nullptr);
        args.slots[i] = { static_cast<half*>(slot.cache->data), static_cast<const std::int64_t*>(slot.write_row->data),
            static_cast<const std::int32_t*>(slot.rotary_position->data), slot.cache->ne[1] };
    }
    batched_qsa_store_pool<<<batch->sequences, warp_size, 0, context->stream(context->device, 0)>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void tsg_qsa_selected_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const int cell_stride = desc->i0;
    if (desc->kind == TSG_CUDA_QSA_INDEX_SCORES)
    {
        GGML_ASSERT(dst->ne[1] == 1);
        const int pools = static_cast<int>(dst->ne[0]);
        const auto query = static_cast<const float*>(dst->src[0]->data);
        const auto cache = static_cast<const half*>(dst->src[1]->data);
        const auto key_rows = static_cast<const int32_t*>(dst->src[2]->data);
        const auto weights = static_cast<const float*>(dst->src[3]->data);
        const auto mask = static_cast<const half*>(dst->src[4]->data);
        const auto output = static_cast<float*>(dst->data);
        const auto stride = static_cast<int64_t>(dst->src[1]->nb[1] / sizeof(half));
        static const bool tiled = [] {
            const char* option = std::getenv("TS_GGML_CUDA_QSA_DECODE_TILE");
            return option == nullptr || std::strcmp(option, "0") != 0;
        }();
        const int cc = ggml_cuda_info().devices[context->device].cc;
        if (tiled && cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_RUBIN && pools >= 2048
            && reinterpret_cast<uintptr_t>(query) % alignof(float4) == 0
            && reinterpret_cast<uintptr_t>(cache) % alignof(DecodeKey4) == 0
            && stride % (sizeof(DecodeKey4) / sizeof(half)) == 0)
        {
            auto q = reinterpret_cast<const float4*>(query);
            if (pools >= 32768)
                qsa_decode_scores_tiled<8, 4><<<(pools - 1) / 32 + 1, 8 * warp_size, 0, stream>>>(
                    q, cache, key_rows, weights, mask, output, pools, stride);
            else
                qsa_decode_scores_tiled<4, 2><<<(pools - 1) / 8 + 1, 4 * warp_size, 0, stream>>>(
                    q, cache, key_rows, weights, mask, output, pools, stride);
        }
        else
            qsa_decode_scores_vec<<<(pools - 1) / decode_score_keys + 1, decode_score_warps * warp_size, 0, stream>>>(
                query, cache, key_rows, weights, mask, output, pools, stride);
    }
    else if (desc->kind == TSG_CUDA_QSA_PREFILL_INDEX_BF16)
    {
        const int pools = static_cast<int>(dst->ne[0]), rows = static_cast<int>(dst->ne[1]);
        const int row_blocks = (rows - 1) / bf16_index_rows + 1;
        const int key_tiles = (pools - 1) / bf16_index_pools + 1;
        const auto& device = ggml_cuda_info().devices[context->device];
        const int target_ctas = 2 * device.nsm;
        int splits = 1;
        while (splits < 64 && splits < key_tiles && row_blocks * splits < target_ctas) splits *= 2;
        // Wide 4K-row prompts benefit from shorter, independently scheduled key ranges.
        const int pipeline_splits = rows >= 4096 && pools >= 4096 ? std::max(splits, 8) : splits;
        const auto* query = static_cast<const __nv_bfloat16*>(dst->src[0]->data);
        const auto* key = static_cast<const __nv_bfloat16*>(dst->src[1]->data);
        const auto* weights = static_cast<const float*>(dst->src[2]->data);
        const auto* visibility = static_cast<const half*>(dst->src[3]->data);
        auto* output = static_cast<float*>(dst->data);
        const char* pipeline_option = std::getenv("TS_GGML_CUDA_PREFILL_INDEX_PIPELINE");
        bool pipelined = device.cc == GGML_CUDA_CC_BLACKWELL && device.smpbo >= tsg_qsa_prefill_pipeline::shared_bytes &&
            key_tiles > pipeline_splits && pipeline_option != nullptr && std::strcmp(pipeline_option, "1") == 0;
        if (pipelined && cudaFuncSetAttribute(tsg_qsa_prefill_pipeline::score, cudaFuncAttributeMaxDynamicSharedMemorySize,
                tsg_qsa_prefill_pipeline::shared_bytes) != cudaSuccess)
        {
            (void)cudaGetLastError();
            pipelined = false;
        }
        if (pipelined)
            tsg_qsa_prefill_pipeline::score<<<dim3(row_blocks, pipeline_splits), bf16_index_threads,
                tsg_qsa_prefill_pipeline::shared_bytes, stream>>>(query, key, weights, visibility, output, pools, rows,
                    desc->i0, desc->i1, desc->i2);
        else
            qsa_prefill_index_bf16<<<dim3(row_blocks, splits), bf16_index_threads, 0, stream>>>(query, key, weights,
                visibility, output, pools, rows, desc->i0, desc->i1, desc->i2);
    }
    else if (desc->kind == TSG_CUDA_QSA_PREFILL_TOP_K)
    {
        const auto* scores = dst->src[0];
        const int rows = static_cast<int>(dst->ne[1]);
        tsg_qsa_topk::select512<<<rows, tsg_qsa_topk::threads, 0, stream>>>(
            static_cast<const float*>(scores->data), static_cast<const int64_t*>(dst->src[1]->data),
            static_cast<int32_t*>(dst->data), static_cast<int>(scores->ne[0]), desc->i1, cell_stride);
    }
    else if (desc->kind == TSG_CUDA_QSA_DECODE_STABLE_TOP_K)
    {
        const auto* scores = dst->src[0];
        qsa_decode_stable_top_k<<<1, prefill_threads, 0, stream>>>(static_cast<const float*>(scores->data),
            static_cast<const int64_t*>(dst->src[1]->data), static_cast<int>(scores->ne[0]), desc->i1,
            static_cast<int32_t*>(dst->data), cell_stride);
    }
    else if (desc->kind == TSG_CUDA_QSA_COMPACT)
    {
        const ggml_tensor* picks = dst->src[0];
        const ggml_tensor* scores = dst->src[1];
        const int rows = static_cast<int>(dst->ne[1]);
        auto* cells = static_cast<int32_t*>(dst->data);
        const bool indexed_decode = desc->i2 != 0;
        if (indexed_decode && desc->i1 <= decode_compact_window && picks->op == GGML_OP_TOP_K && picks->src[0] == scores
            && reinterpret_cast<uintptr_t>(cells) % alignof(int4) == 0
            && ggml_cuda_info().devices[context->device].cc == GGML_CUDA_CC_BLACKWELL)
        {
            qsa_compact_decode_cells<<<1, prefill_threads, 0, stream>>>(static_cast<const int32_t*>(picks->data),
                static_cast<int>(picks->ne[0]), static_cast<const float*>(scores->data),
                static_cast<const int64_t*>(dst->src[2]->data), desc->i1, cells, cell_stride);
        }
        else
        {
            qsa_compact_selected_cells<<<rows, prefill_threads, 0, stream>>>(static_cast<const int32_t*>(picks->data),
                static_cast<int>(picks->nb[1] / sizeof(int32_t)), static_cast<int>(picks->ne[0]),
                static_cast<const float*>(scores->data), static_cast<int>(scores->nb[1] / sizeof(float)),
                static_cast<const int64_t*>(dst->src[2]->data), desc->i1, cells,
                indexed_decode ? nullptr : cells + static_cast<int64_t>(rows) * cell_stride, cell_stride);
        }
    }
    else if (desc->kind == TSG_CUDA_QSA_DECODE_MASK)
    {
        const int cells = static_cast<int>(dst->ne[0]);
        constexpr int threads = 256;
        qsa_indexed_decode_mask<<<(cells + threads - 1) / threads, threads, 0, stream>>>(
            static_cast<const int32_t*>(dst->src[0]->data), static_cast<std::uint16_t*>(dst->data), cells);
    }
    else
    {
        GGML_ASSERT(desc->kind == TSG_CUDA_QSA_PREFILL_ATTN);
        const char* pair_option = std::getenv("TS_GGML_CUDA_QSA_PREFILL_PAIR");
        const bool pair_prefill = pair_option != nullptr && std::strcmp(pair_option, "1") == 0;
        const auto* q = static_cast<const float*>(dst->src[0]->data);
        const ggml_tensor* k = dst->src[1];
        const auto* keys = static_cast<const half*>(k->data);
        const auto* values = static_cast<const half*>(dst->src[2]->data);
        const int rows = static_cast<int>(dst->ne[2]);
        const int cap = static_cast<int>(k->ne[1]);
        const int heads = static_cast<int>(dst->ne[1]);
        const int kv_heads = static_cast<int>(k->ne[2]);
        const auto* cells = static_cast<const int32_t*>(dst->src[3]->data);
        const auto* count = cells + static_cast<int64_t>(rows) * cell_stride;
        auto* out = static_cast<float*>(dst->data);
        constexpr int threads = TS_QSA_WARPS * 32;
        const int cc = ggml_cuda_info().devices[context->device].cc;
        const char* coalesced_option = std::getenv("TS_GGML_CUDA_QSA_PREFILL_COALESCED_KV");
        const bool coalesced = cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_BLACKWELL + 100
            && heads == 8 * kv_heads && (coalesced_option == nullptr || std::strcmp(coalesced_option, "0") != 0);
        if (pair_prefill && heads == 8 * kv_heads)
        {
            const dim3 grid(kv_heads, (rows + 1) / 2);
            if (coalesced)
                qsa_paired_coalesced_f16_d256<<<grid, threads, 0, stream>>>(
                    q, keys, values, cells, count, out, cap, heads, kv_heads, desc->f0, cell_stride, rows);
            else
                ts_graph_qsa_attn_pair_f16_d256<<<grid, threads, 0, stream>>>(
                    q, keys, values, cells, count, out, cap, heads, kv_heads, desc->f0, cell_stride, rows);
        }
        else if (coalesced)
            ts_graph_qsa_attn_coalesced_f16_d256<<<dim3(kv_heads, rows), threads, 0, stream>>>(
                q, keys, values, cells, count, out, cap, heads, kv_heads, desc->f0, cell_stride);
        else
            ts_graph_qsa_attn_mma_f16_d256<<<dim3(kv_heads, rows), threads, 0, stream>>>(
                q, keys, values, cells, count, out, cap, heads, kv_heads, desc->f0, cell_stride);
    }
    CUDA_CHECK(cudaGetLastError());
}
