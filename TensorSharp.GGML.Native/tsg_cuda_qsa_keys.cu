// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_qsa_keys.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/common.cuh"
#include "../TensorSharp.Backends.Cuda/native/kernels/tensorsharp_graph_qsa_attention.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <climits>
#include <cstdint>
#include <cstring>
#include <mma.h>
#include <math_constants.h>

namespace
{
    constexpr int width = 128;
    constexpr int cache_width = 2 * width;
    constexpr int ratio = 4;
    constexpr int warp_size = 32;
    constexpr int values_per_lane = width / warp_size;

    constexpr int prefill_threads = 128;
    constexpr int picks_per_thread = 4;
    constexpr int index_heads = 4;
    constexpr int score_warps = 4;
    constexpr int score_tile = 16;
    constexpr int score_keys = score_tile * score_warps;
    constexpr int score_rows = score_tile;
    constexpr float score_residual_scale = 4096.0f;
    constexpr int decode_score_warps = 8;
    constexpr int decode_keys_per_warp = 8;
    constexpr int decode_score_keys = decode_score_warps * decode_keys_per_warp;

    __device__ float qsa_scalar_score(const float* query, const half* key, const float* weights)
    {
        float score = 0.0f;
        for (int head = 0; head < index_heads; ++head)
        {
            float dot = 0.0f;
            for (int c = 0; c < width; ++c)
                dot = fmaf(query[head * width + c], __half2float(key[c]), dot);
            score = fmaf(fmaxf(dot, 0.0f), weights[head], score);
        }
        return score;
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

    // Score an original F16 KV view directly. Treat four heads of four consecutive queries
    // as the sixteen rows of each MMA. Keep the query residual in a second F16 fragment
    // with power-of-two scaling to preserve small F32 differences used by top-k.
    __global__ void qsa_prefill_scores_mma(const float* query, const half* cache, const int32_t* key_rows,
        const float* weights, const half* visibility, float* output, int rows, int pools, int64_t key_stride)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        namespace wmma = nvcuda::wmma;
        __shared__ __align__(32) half q_hi[score_rows * index_heads][width];
        __shared__ __align__(32) half q_lo[score_rows * index_heads][width];
        __shared__ __align__(32) half k_tiles[score_warps][score_tile][score_tile];
        __shared__ __align__(32) float scores[score_warps][score_tile][score_tile];
        const int tid = threadIdx.x, warp = tid / warp_size, lane = tid % warp_size;
        const int first_row = blockIdx.y * score_rows, first_key = blockIdx.x * score_keys;
        bool needs_scalar = false;
        for (int i = tid; i < score_rows * index_heads * width; i += blockDim.x)
        {
            const int matrix_row = i / width, c = i % width;
            const int r = first_row + matrix_row / index_heads;
            const float x = r < rows ? query[static_cast<int64_t>(first_row) * index_heads * width + i] : 0.0f;
            // A rounded half residual scaled by 4096 fits for inputs up to this bound.
            needs_scalar |= !isfinite(x) || fabsf(x) > score_residual_scale;
            const half hi = __float2half_rn(x);
            q_hi[matrix_row][c] = hi;
            q_lo[matrix_row][c] = __float2half_rn((x - __half2float(hi)) * score_residual_scale);
        }
        if (__syncthreads_or(needs_scalar))
        {
            for (int i = tid; i < score_rows * score_keys; i += blockDim.x)
            {
                const int r = first_row + i / score_keys, p = first_key + i % score_keys;
                if (r >= rows || p >= pools) continue;
                const int64_t at = static_cast<int64_t>(r) * pools + p;
                const half* key = cache + static_cast<int64_t>(key_rows[p]) * key_stride;
                output[at] = qsa_scalar_score(query + static_cast<int64_t>(r) * index_heads * width, key,
                    weights + r * index_heads) + __half2float(visibility[at]);
            }
            return;
        }

        constexpr int batches = score_rows * index_heads / score_tile;
        using accumulator = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
        accumulator products_hi[batches], products_lo[batches];
        for (int b = 0; b < batches; ++b)
        {
            wmma::fill_fragment(products_hi[b], 0.0f);
            wmma::fill_fragment(products_lo[b], 0.0f);
        }

        const int key_in_warp = lane / 2, col_in_tile = (lane % 2) * 8;
        const int load_key = first_key + warp * score_tile + key_in_warp;
        const half* key = load_key < pools ? cache + static_cast<int64_t>(key_rows[load_key]) * key_stride : nullptr;
        for (int d = 0; d < width; d += score_tile)
        {
            // Two lanes stage one indexed key; the four query tiles reuse it.
            const uint4 packed = key != nullptr ? *reinterpret_cast<const uint4*>(key + d + col_in_tile) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&k_tiles[warp][key_in_warp][col_in_tile]) = packed;
            __syncwarp();
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_fragment;
            wmma::load_matrix_sync(k_fragment, &k_tiles[warp][0][0], score_tile);
#pragma unroll
            for (int b = 0; b < batches; ++b)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_fragment;
                wmma::load_matrix_sync(q_fragment, &q_hi[b * score_tile][d], width);
                wmma::mma_sync(products_hi[b], q_fragment, k_fragment, products_hi[b]);
                wmma::load_matrix_sync(q_fragment, &q_lo[b * score_tile][d], width);
                wmma::mma_sync(products_lo[b], q_fragment, k_fragment, products_lo[b]);
            }
            __syncwarp();
        }

#pragma unroll
        for (int b = 0; b < batches; ++b)
        {
            for (int i = 0; i < products_hi[b].num_elements; ++i)
                products_hi[b].x[i] = fmaf(products_lo[b].x[i], 1.0f / score_residual_scale, products_hi[b].x[i]);
            wmma::store_matrix_sync(&scores[warp][0][0], products_hi[b], score_tile, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < score_tile * score_tile / index_heads; i += warp_size)
            {
                const int r = first_row + b * (score_tile / index_heads) + i / score_tile;
                const int p = first_key + warp * score_tile + i % score_tile;
                if (r >= rows || p >= pools) continue;
                const float* weight = weights + r * index_heads;
                float score = 0.0f;
                bool finite = true;
                for (int h = 0; h < index_heads; ++h)
                {
                    const float dot = scores[warp][(i / score_tile) * index_heads + h][i % score_tile];
                    finite &= isfinite(dot);
                    score = fmaf(fmaxf(dot, 0.0f), weight[h], score);
                }
                if (!finite)
                {
                    const half* row = cache + static_cast<int64_t>(key_rows[p]) * key_stride;
                    score = qsa_scalar_score(query + static_cast<int64_t>(r) * index_heads * width, row, weight);
                }
                const int64_t at = static_cast<int64_t>(r) * pools + p;
                output[at] = score + __half2float(visibility[at]);
            }
            __syncwarp();
        }
#else
        (void)query; (void)cache; (void)key_rows; (void)weights; (void)visibility; (void)output;
        (void)rows; (void)pools; (void)key_stride;
#endif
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

    __global__ void qsa_indexed_decode_mask(const int32_t* cells, std::uint16_t* mask, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count) mask[i] = cells[i] < 0 ? 0xFC00 : 0x0000;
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

void tsg_qsa_keys_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(cudaSetDevice(context->device));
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
    CUDA_CHECK(cudaSetDevice(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const int cell_stride = desc->i0;
    if (desc->kind == TSG_CUDA_QSA_INDEX_SCORES)
    {
        const int pools = static_cast<int>(dst->ne[0]), rows = static_cast<int>(dst->ne[1]);
        const auto* query = static_cast<const float*>(dst->src[0]->data);
        const auto* cache = static_cast<const half*>(dst->src[1]->data);
        const auto* key_rows = static_cast<const int32_t*>(dst->src[2]->data);
        const auto* weights = static_cast<const float*>(dst->src[3]->data);
        const auto* visibility = static_cast<const half*>(dst->src[4]->data);
        auto* scores = static_cast<float*>(dst->data);
        const int64_t key_stride = static_cast<int64_t>(dst->src[1]->nb[1] / sizeof(half));
        if (rows == 1)
        {
            const int blocks = (pools - 1) / decode_score_keys + 1;
            qsa_decode_scores_vec<<<blocks, decode_score_warps * warp_size, 0, stream>>>(
                query, cache, key_rows, weights, visibility, scores, pools, key_stride);
        }
        else
        {
            const dim3 grid((pools - 1) / score_keys + 1, (rows - 1) / score_rows + 1);
            qsa_prefill_scores_mma<<<grid, score_warps * warp_size, 0, stream>>>(
                query, cache, key_rows, weights, visibility, scores, rows, pools, key_stride);
        }
    }
    else if (desc->kind == TSG_CUDA_QSA_COMPACT)
    {
        const ggml_tensor* picks = dst->src[0];
        const ggml_tensor* scores = dst->src[1];
        const int rows = static_cast<int>(dst->ne[1]);
        auto* cells = static_cast<int32_t*>(dst->data);
        const bool indexed_decode = desc->i2 != 0;
        qsa_compact_selected_cells<<<rows, prefill_threads, 0, stream>>>(static_cast<const int32_t*>(picks->data),
            static_cast<int>(picks->nb[1] / sizeof(int32_t)), static_cast<int>(picks->ne[0]),
            static_cast<const float*>(scores->data), static_cast<int>(scores->nb[1] / sizeof(float)),
            static_cast<const int64_t*>(dst->src[2]->data), desc->i1, cells,
            indexed_decode ? nullptr : cells + static_cast<int64_t>(rows) * cell_stride, cell_stride);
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
        const ggml_tensor* k = dst->src[1];
        const int rows = static_cast<int>(dst->ne[2]);
        const auto* cells = static_cast<const int32_t*>(dst->src[3]->data);
        ts_graph_qsa_attn_mma_f16_d256<<<dim3(k->ne[2], rows), 128, 0, stream>>>(
            static_cast<const float*>(dst->src[0]->data), static_cast<const half*>(k->data),
            static_cast<const half*>(dst->src[2]->data), cells, cells + static_cast<int64_t>(rows) * cell_stride,
            static_cast<float*>(dst->data), static_cast<int>(k->ne[1]), static_cast<int>(dst->ne[1]),
            static_cast<int>(k->ne[2]), desc->f0, cell_stride);
    }
    CUDA_CHECK(cudaGetLastError());
}
