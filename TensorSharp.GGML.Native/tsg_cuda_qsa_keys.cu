// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_qsa_keys.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/common.cuh"

#include <cstdint>
#include <cstring>

namespace
{
    constexpr int width = 128;
    constexpr int cache_width = 2 * width;
    constexpr int ratio = 4;
    constexpr int warp_size = 32;
    constexpr int values_per_lane = width / warp_size;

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
