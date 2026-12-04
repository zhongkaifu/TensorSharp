// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_gdn_prefill.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-cuda/common.cuh"

#include <cmath>
#include <cstring>

namespace
{
    constexpr int width = TSG_GDN_PREFILL_STATE_WIDTH;
    constexpr int columns_per_warp = 4;
    constexpr int lanes_per_column = 32 / columns_per_warp;
    constexpr int state_values_per_lane = width / lanes_per_column;

    struct ScanSequence
    {
        const float* q;
        const float* k;
        const float* v;
        const float* gate;
        const float* beta;
        float* state;
        std::int64_t q_head, q_row, v_head, v_row, gate_head, gate_row;
        int first, count;
    };

    struct ScanBatch
    {
        ScanSequence sequences[TSG_GDN_PREFILL_MAX_SEQUENCES];
        float* scores;
        int heads, key_heads;
        float scale;
    };
    static_assert(sizeof(ScanBatch) <= 4096, "CUDA kernel parameters must fit on all supported GPUs");

    // Match the scalar-gated FP32 recurrence and warp reduction of ggml's gated_delta_net_cuda.
    // Every lane owns the same state elements for all of its sequence's tokens.
    __global__ void __launch_bounds__(128, 2) gdn_prefill_scans(const ScanBatch args)
    {
        const ScanSequence sequence = args.sequences[blockIdx.y];
        const int head = blockIdx.x;
        const int key_head = head % args.key_heads;
        const int lane_in_column = threadIdx.x % lanes_per_column;
        const int column = (blockIdx.z * blockDim.y + threadIdx.y) * columns_per_warp + threadIdx.x / lanes_per_column;
        float* state = sequence.state + (head * width + column) * width;
        float* scores = args.scores + (static_cast<std::int64_t>(sequence.first) * args.heads + head) * width;

        float state_shard[state_values_per_lane];
#pragma unroll
        for (int i = 0; i < state_values_per_lane; i++)
            state_shard[i] = state[i * lanes_per_column + lane_in_column];

        for (int row = 0; row < sequence.count; row++)
        {
            const float* q = sequence.q + row * sequence.q_row + key_head * sequence.q_head;
            const float* k = sequence.k + row * sequence.q_row + key_head * sequence.q_head;
            const float* v = sequence.v + row * sequence.v_row + head * sequence.v_head;
            const std::int64_t gate_offset = row * sequence.gate_row + head * sequence.gate_head;
            const float beta = sequence.beta[gate_offset];
            float cached_key[state_values_per_lane], cached_query[state_values_per_lane];
#pragma unroll
            for (int i = 0; i < state_values_per_lane; i++)
            {
                const int at = i * lanes_per_column + lane_in_column;
                cached_key[i] = k[at];
                cached_query[i] = q[at];
            }

            const float decay = expf(sequence.gate[gate_offset]);
            float key_state = 0.0f;
#pragma unroll
            for (int i = 0; i < state_values_per_lane; i++)
                key_state += state_shard[i] * cached_key[i];
            key_state = warp_reduce_sum<lanes_per_column>(key_state);
            const float delta = (v[column] - decay * key_state) * beta;

            float attention = 0.0f;
#pragma unroll
            for (int i = 0; i < state_values_per_lane; i++)
            {
                state_shard[i] = decay * state_shard[i] + cached_key[i] * delta;
                attention += state_shard[i] * cached_query[i];
            }
            attention = warp_reduce_sum<lanes_per_column>(attention);
            if (lane_in_column == 0) scores[column] = attention * args.scale;
            scores += width * args.heads;
        }

#pragma unroll
        for (int i = 0; i < state_values_per_lane; i++)
            state[i * lanes_per_column + lane_in_column] = state_shard[i];
    }

    std::int64_t floats(std::size_t bytes) { return static_cast<std::int64_t>(bytes / sizeof(float)); }
}

void tsg_gdn_prefill_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(cudaSetDevice(context->device));
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* descriptor = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const auto& batch = *static_cast<const tsg_gdn_prefill_batch*>(descriptor->object);
    ScanBatch args{};
    args.scores = static_cast<float*>(dst->data);
    args.heads = batch.heads;
    args.key_heads = batch.key_heads;
    args.scale = 1.0f / std::sqrt(static_cast<float>(width));
    for (int i = 0; i < batch.count; i++)
    {
        const auto& s = batch.sequences[i];
        args.sequences[i] = {
            static_cast<const float*>(s.q->data), static_cast<const float*>(s.k->data), static_cast<const float*>(s.v->data),
            static_cast<const float*>(s.gate->data), static_cast<const float*>(s.beta->data), static_cast<float*>(s.state->data),
            floats(s.q->nb[1]), floats(s.q->nb[2]), floats(s.v->nb[1]), floats(s.v->nb[2]),
            floats(s.beta->nb[1]), floats(s.beta->nb[2]), s.first, s.count,
        };
    }
    const int nsm = ggml_cuda_info().devices[context->device].nsm;
    int warps = 4;
    while (warps > 1 && batch.heads * batch.count * (width / (columns_per_warp * warps)) < nsm) warps /= 2;
    const dim3 grid(batch.heads, batch.count, width / (columns_per_warp * warps));
    gdn_prefill_scans<<<grid, dim3(32, warps), 0, context->stream(context->device, 0)>>>(args);
    CUDA_CHECK(cudaGetLastError());
}
