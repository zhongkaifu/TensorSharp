// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_decode_attention.h"
#include "ggml_ops_dsv4_fused.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

#include <cstring>

namespace
{
    constexpr int head_width = 256;
    constexpr int heads = 16;
    constexpr int heads_per_kv = 8;
    constexpr int lanes = 32;
    constexpr int warps = head_width / lanes;

    struct AttentionArgs
    {
        struct Window
        {
            const half* k;
            const half* v;
            const half* mask;
            std::size_t k_head_stride, v_head_stride;
            int keys;
        };
        const float* q;
        float* output;
        float scale;
        Window windows[TSG_DECODE_ATTENTION_SEQUENCES];
    };

    // One block per sequence and query head. Compute the masked scores with one warp per key, stabilize by the maximum,
    // then use each thread for one output component so the read of each V row is contiguous. The same tensor covers all
    // slots; their lengths and cache base addresses can differ, and the replayed mask determines which rows are visible.
    __global__ void __launch_bounds__(head_width, 2) batched_dense_decode_attention(AttentionArgs args)
    {
        const int h = blockIdx.x, sequence = blockIdx.y;
        const int d = threadIdx.x, warp = d / lanes, lane = d % lanes;
        const int kv_head = h / heads_per_kv;
        const AttentionArgs::Window& window = args.windows[sequence];
        const half* k = window.k + kv_head * window.k_head_stride;
        const half* v = window.v + kv_head * window.v_head_stride;
        const float* q = args.q + (sequence * heads + h) * head_width;
        float* output = args.output + (sequence * heads + h) * head_width;

        __shared__ float scores[TSG_DECODE_ATTENTION_KEYS], reductions[warps];
        __shared__ int first_key[warps], last_key[warps];
        float query[warps];
#pragma unroll
        for (int i = 0; i < warps; i++) query[i] = q[i * lanes + lane];
        float local_max = -INFINITY;
        int local_first = window.keys, local_last = -1;
        for (int t = warp; t < window.keys; t += warps)
        {
            const float bias = __half2float(window.mask[t]);
            if (bias == -INFINITY)
            {
                if (lane == 0) scores[t] = -INFINITY;
                continue;
            }
            const half* key = k + t * head_width;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < warps; i++)
                dot = fmaf(query[i], __half2float(key[i * lanes + lane]), dot);
            dot = warp_reduce_sum<lanes>(dot);
            if (lane == 0)
            {
                const float score = dot * args.scale + bias;
                scores[t] = score;
                local_max = fmaxf(local_max, score);
                local_first = min(local_first, t);
                local_last = t;
            }
        }
        if (lane == 0)
        {
            reductions[warp] = local_max;
            first_key[warp] = local_first;
            last_key[warp] = local_last;
        }
        __syncthreads();
        float max_score = -INFINITY;
        int first = window.keys, last = -1;
#pragma unroll
        for (int i = 0; i < warps; i++)
        {
            max_score = fmaxf(max_score, reductions[i]);
            first = min(first, first_key[i]);
            last = max(last, last_key[i]);
        }
        if (max_score == -INFINITY)
        {
            output[d] = 0.0f;
            return;
        }
        __syncthreads();

        float sum = 0.0f;
        for (int t = first + d; t <= last; t += head_width)
        {
            const float weight = expf(scores[t] - max_score);
            scores[t] = weight;
            sum += weight;
        }
        sum = warp_reduce_sum<lanes>(sum);
        if (lane == 0) reductions[warp] = sum;
        __syncthreads();
        float denominator = 0.0f;
#pragma unroll
        for (int i = 0; i < warps; i++) denominator += reductions[i];
        float value = 0.0f;
        for (int t = first; t <= last; t++)
        {
            const float weight = scores[t];
            if (weight != 0.0f)
                value = fmaf(weight, __half2float(v[t * head_width + d]), value);
        }
        output[d] = value / denominator;
    }
}

void tsg_decode_attention_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const auto* batch = static_cast<const tsg_decode_attention_batch*>(desc->object);
    AttentionArgs args{};
    args.q = static_cast<const float*>(dst->src[0]->data);
    args.output = static_cast<float*>(dst->data);
    args.scale = desc->f0;
    for (int i = 0; i < batch->sequences; i++)
    {
        const auto& window = batch->windows[i];
        GGML_ASSERT(window.k->data != nullptr && window.v->data != nullptr && window.mask->data != nullptr);
        args.windows[i] = {
            reinterpret_cast<const half*>(static_cast<const char*>(window.k->data) + window.k_offset),
            reinterpret_cast<const half*>(static_cast<const char*>(window.v->data) + window.v_offset),
            static_cast<const half*>(window.mask->data),
            window.k->nb[2] / sizeof(half), window.v->nb[2] / sizeof(half), static_cast<int>(window.mask->ne[0])
        };
    }
    batched_dense_decode_attention<<<dim3(heads, batch->sequences), head_width, 0, context->stream(context->device, 0)>>>(args);
    CUDA_CHECK(cudaGetLastError());
}
