// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_gdn_prefill.h"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"
#include "ggml-cuda/unary.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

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

    constexpr int conv_threads = 128;
    constexpr int conv_tile_rows = 16;
    constexpr int conv_lanes = 32;
    constexpr int conv_heads_per_block = conv_threads / conv_lanes;
    static_assert(width == 4 * conv_lanes);

    // Load adjacent channels from the projection as-is. Only the first tile reads the retained
    // history. Every subsequent tile starts from preceding rows of the projection.
    template<int Taps>
    __global__ void prefill_causal_conv_silu(const float* input, const float* history, const float* weights, float* out,
                                             int channels, int rows, std::int64_t pitch)
    {
        const int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) return;

        constexpr int past = Taps - 1;
        const int first = blockIdx.y * conv_tile_rows;
        const int end = min(first + conv_tile_rows, rows);
        const auto channel_history = static_cast<std::int64_t>(channel) * past;
        const auto channel_weights = static_cast<std::int64_t>(channel) * Taps;
        float values[Taps], taps[Taps];
#pragma unroll
        for (int tap = 0; tap < Taps; ++tap)
        {
            const int row = first + tap - past;
            values[tap] = row < 0 ? history[channel_history + tap] : input[row * pitch + channel];
            taps[tap] = weights[channel_weights + tap];
        }

        for (int row = first; row < end; ++row)
        {
            float value = 0.0f;
#pragma unroll
            for (int tap = 0; tap < Taps; ++tap)
                value = __fmaf_rn(values[tap], taps[tap], value);
            // The upstream SSM convolution adds a zero bias before its SiLU.
            out[static_cast<std::int64_t>(row) * channels + channel] = ggml_cuda_op_silu_single(__fadd_rn(value, 0.0f));

            if (row + 1 == end) break;
#pragma unroll
            for (int tap = 0; tap < past; ++tap)
                values[tap] = values[tap + 1];
            values[past] = input[(row + 1) * pitch + channel];
        }
        if (end == rows)
        {
            float* next = out + static_cast<std::int64_t>(rows) * channels + channel_history;
#pragma unroll
            for (int tap = 0; tap < past; ++tap)
                next[tap] = values[tap + 1];
        }
    }

    template<int Taps>
    __device__ __forceinline__ float4 prefill_conv_row(const float* input, const float* history, int row, int channel,
                                                       std::int64_t pitch)
    {
        constexpr int past = Taps - 1;
        if (row < 0)
        {
            const float* old = history + static_cast<std::int64_t>(channel) * past + row + past;
            return make_float4(old[0], old[past], old[2 * past], old[3 * past]);
        }
        const float* x = input + row * pitch + channel;
        if ((reinterpret_cast<std::uintptr_t>(x) & (alignof(float4) - 1)) == 0)
            return *reinterpret_cast<const float4*>(x);
        return make_float4(x[0], x[1], x[2], x[3]);
    }

    // One warp produces a 128-wide head with the same four adjacent values per lane and
    // FP32 reduction as ggml's vectorized rms_norm + scale. Every head has an independent
    // convolution, so V uses the same tiles without entering the warp reduction.
    template<int Taps>
    __global__ void prefill_causal_conv_silu_l2(const float* input, const float* history, const float* weights, float* out,
        int channels, int rows, std::int64_t pitch, int normalized_heads, float rms_eps, float l2_scale)
    {
        constexpr int past = Taps - 1;
        const int head = blockIdx.x * conv_heads_per_block + threadIdx.x / conv_lanes;
        if (head >= channels / width) return;
        const int channel = head * width + 4 * (threadIdx.x % conv_lanes);
        const int normalized_width = normalized_heads * width;
        const bool normalize = head < normalized_heads;
        const int dst_width = normalize ? normalized_width : channels - normalized_width;
        float* dst = normalize ? out + channel :
            out + static_cast<std::int64_t>(normalized_width) * rows + channel - normalized_width;
        const int first = blockIdx.y * conv_tile_rows;
        const int end = min(first + conv_tile_rows, rows);
        float4 values[Taps], filter[Taps];
#pragma unroll
        for (int tap = 0; tap < Taps; ++tap)
        {
            values[tap] = prefill_conv_row<Taps>(input, history, first + tap - past, channel, pitch);
            const float* w = weights + static_cast<std::int64_t>(channel) * Taps + tap;
            filter[tap] = make_float4(w[0], w[Taps], w[2 * Taps], w[3 * Taps]);
        }
        for (int row = first; row < end; ++row)
        {
            float4 result = make_float4(0, 0, 0, 0);
#pragma unroll
            for (int tap = 0; tap < Taps; ++tap)
            {
                const float4 x = values[tap], w = filter[tap];
                result.x = __fmaf_rn(x.x, w.x, result.x);
                result.y = __fmaf_rn(x.y, w.y, result.y);
                result.z = __fmaf_rn(x.z, w.z, result.z);
                result.w = __fmaf_rn(x.w, w.w, result.w);
            }
            result.x = ggml_cuda_op_silu_single(__fadd_rn(result.x, 0.0f));
            result.y = ggml_cuda_op_silu_single(__fadd_rn(result.y, 0.0f));
            result.z = ggml_cuda_op_silu_single(__fadd_rn(result.z, 0.0f));
            result.w = ggml_cuda_op_silu_single(__fadd_rn(result.w, 0.0f));
            if (normalize)
            {
                float squares = 0.0f;
                squares += result.x * result.x + result.y * result.y + result.z * result.z + result.w * result.w;
                const float scale = rsqrtf(warp_reduce_sum<conv_lanes>(squares) / width + rms_eps);
                result.x = (scale * result.x) * l2_scale;
                result.y = (scale * result.y) * l2_scale;
                result.z = (scale * result.z) * l2_scale;
                result.w = (scale * result.w) * l2_scale;
            }
            *reinterpret_cast<float4*>(dst + static_cast<std::int64_t>(row) * dst_width) = result;
            if (row + 1 == end) break;
#pragma unroll
            for (int tap = 0; tap < past; ++tap)
                values[tap] = values[tap + 1];
            values[past] = prefill_conv_row<Taps>(input, history, row + 1, channel, pitch);
        }
        if (end == rows)
        {
            float* next = out + static_cast<std::int64_t>(rows) * channels + static_cast<std::int64_t>(channel) * past;
#pragma unroll
            for (int tap = 0; tap < past; ++tap)
            {
                const float4 x = values[tap + 1];
                next[tap] = x.x;
                next[past + tap] = x.y;
                next[2 * past + tap] = x.z;
                next[3 * past + tap] = x.w;
            }
        }
    }

    std::int64_t floats(std::size_t bytes) { return static_cast<std::int64_t>(bytes / sizeof(float)); }
}

void tsg_gdn_prefill_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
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

void tsg_prefill_causal_conv_silu_cuda_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const ggml_tensor* input = dst->src[0];
    const ggml_tensor* history = dst->src[1];
    const ggml_tensor* weights = dst->src[2];
    const int channels = static_cast<int>(input->ne[0]);
    const int rows = static_cast<int>(input->ne[1]);
    const auto stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    if (desc->i0 > 0)
    {
        const dim3 grid((channels / width - 1) / conv_heads_per_block + 1, (rows - 1) / conv_tile_rows + 1);
        auto launch = [&](auto count)
        {
            prefill_causal_conv_silu_l2<decltype(count)::value><<<grid, conv_threads, 0, stream>>>(
                static_cast<const float*>(input->data), static_cast<const float*>(history->data), static_cast<const float*>(weights->data),
                static_cast<float*>(dst->data), channels, rows, floats(input->nb[1]), desc->i0, desc->f0 / width,
                1.0f / std::sqrt(static_cast<float>(width)));
        };
        if (weights->ne[0] == 3) launch(std::integral_constant<int, 3>{});
        else launch(std::integral_constant<int, 4>{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid((channels - 1) / conv_threads + 1, (rows - 1) / conv_tile_rows + 1);
    auto launch = [&](auto count)
    {
        prefill_causal_conv_silu<decltype(count)::value><<<grid, conv_threads, 0, stream>>>(
            static_cast<const float*>(input->data), static_cast<const float*>(history->data),
            static_cast<const float*>(weights->data), static_cast<float*>(dst->data), channels, rows, floats(input->nb[1]));
    };
    switch (weights->ne[0])
    {
        case  2: launch(std::integral_constant<int,  2>{}); break;
        case  3: launch(std::integral_constant<int,  3>{}); break;
        case  4: launch(std::integral_constant<int,  4>{}); break;
        case  5: launch(std::integral_constant<int,  5>{}); break;
        case  7: launch(std::integral_constant<int,  7>{}); break;
        case  9: launch(std::integral_constant<int,  9>{}); break;
        case 15: launch(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("unsupported causal convolution width");
    }
    CUDA_CHECK(cudaGetLastError());
}
