// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_q4_expert_down.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/unary.cuh"
#include "tsg_cuda_device.cuh"
#include "tsg_cuda_vec_dot.cuh"

#include <cstdint>

namespace tsg_q4_expert_down
{
    namespace
    {
        using Q4 = tsg_cuda_vec_dot::dot<GGML_TYPE_Q4_K>;
        using Iq4 = tsg_cuda_vec_dot::dot<GGML_TYPE_IQ4_XS>;
        constexpr int warp = 32;
        constexpr int q4_blocks = inner / QK_K;
        constexpr int q8_blocks = inner / QK8_1;
        constexpr int lanes_per_q4_block = QI4_K / Q4::vdr;
        static_assert(q4_blocks * lanes_per_q4_block == warp);
        static_assert(q8_values == QK8_1 && q8_bytes == sizeof(block_q8_1));

        constexpr int gate_up_rows_per_block = 4;
        constexpr int gate_up_blocks = hidden / QK_K;
        constexpr int lanes_per_iq4_block = QI4_XS / Iq4::vdr;
        constexpr int iq4_blocks_per_warp = warp / lanes_per_iq4_block;
        static_assert(gate_up_blocks == 2 * iq4_blocks_per_warp);

        __device__ __forceinline__ float2 c1_iq4_dot(const block_iq4_xs* up, const block_iq4_xs* gate,
                                                   const block_q8_1* input, int weight_block, int chunk)
        {
            return make_float2(__fadd_rn(0.0f, Iq4::f(up, input, weight_block, chunk)),
                               __fadd_rn(0.0f, Iq4::f(gate, input, weight_block, chunk)));
        }

        __device__ __forceinline__ float c1_iq4_sum(float first, float second)
        {
            // Fold the two active logical warps before the same XOR reduction. The
            // pinned small-K path also adds the zero partials from its two idle warps.
            return warp_reduce_sum<warp>(__fadd_rn(__fadd_rn(__fadd_rn(first, second), 0.0f), 0.0f));
        }

        __global__ void __launch_bounds__(gate_up_rows_per_block * warp, 1) iq4_gate_up_c1(
            const block_iq4_xs* gate, const block_iq4_xs* up, const block_q8_1* input,
            const std::int32_t* ids, float* output)
        {
            const int lane = threadIdx.x;
            const int route = blockIdx.y;
            const int row_in_tile = threadIdx.y;
            const int row = blockIdx.x * gate_up_rows_per_block + row_in_tile;
            const int block = lane / lanes_per_iq4_block;
            const int chunk = (lane % lanes_per_iq4_block) * Iq4::vdr;
            const int weight_block = (ids[route] * inner + row) * gate_up_blocks + block;
            const auto* activation = input + block * (QK_K / QK8_1);
            const float2 first = c1_iq4_dot(up, gate, activation, weight_block, chunk);
            const float2 second = c1_iq4_dot(up, gate, activation + hidden / (2 * QK8_1),
                weight_block + iq4_blocks_per_warp, chunk);
            const float projected = c1_iq4_sum(first.x, second.x);
            const float gated = c1_iq4_sum(first.y, second.y);
            if (lane == row_in_tile)
                output[route * inner + row] = projected * ggml_cuda_op_silu_single(gated);
        }

        // Match the pinned MMVQ lane association, then fold the eight selected experts in
        // router order. Each warp owns one expert and a tile of adjacent output channels.
        template<int output_columns_per_block>
        __global__ void weighted_expert_down(const block_q4_K* experts, const block_q8_1* input,
                                             const std::int32_t* ids, std::int64_t ids_pitch,
                                             const float* weights, float* output)
        {
            __shared__ float products[output_columns_per_block][routes];
            const int route = threadIdx.y;
            const int lane = threadIdx.x;
            const int token = blockIdx.y;
            const int first_column = blockIdx.x * output_columns_per_block;
            const int expert = ids[token * ids_pitch + route];
            const int block = lane / lanes_per_q4_block;
            const int packed_index = (lane % lanes_per_q4_block) * Q4::vdr;
            const block_q8_1* activation = input + (token * routes + route) * q8_blocks + block * (QK_K / QK8_1);

#pragma unroll
            for (int column = 0; column < output_columns_per_block; ++column)
            {
                const int weight_block = ((expert * hidden + first_column + column) * q4_blocks) + block;
                float sum = 0.0f;
                sum += Q4::f(experts, activation, weight_block, packed_index);
                sum = warp_reduce_sum<warp>(sum);
                if (lane == 0) products[column][route] = sum;
            }
            __syncthreads();

            if (route == 0 && lane < output_columns_per_block)
            {
                const float* row = weights + token * routes;
                // The stock CUDA reduction rounds route zero before the loop. Explicit
                // intrinsics preserve the same contraction when this loop is unrolled.
                float sum = __fmul_rn(products[lane][0], row[0]);
#pragma unroll
                for (int i = 1; i < routes; ++i)
                    sum = __fmaf_rn(products[lane][i], row[i], sum);
                output[token * hidden + first_column + lane] = sum;
            }
        }

        cudaStream_t stream_for(ggml_backend_t backend)
        {
            auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
            CUDA_CHECK(tsg_cuda_set_device(context->device));
            return context->stream(context->device, 0);
        }
    }

    bool supports(ggml_backend_t backend, const ggml_tensor* experts, const ggml_tensor* input, const ggml_tensor* ids)
    {
        if (backend == nullptr) return false;
        const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
        const int cc = ggml_cuda_info().devices[context->device].cc;
        return cc == GGML_CUDA_CC_BLACKWELL && input->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(experts->type, cc)
            && !ggml_cuda_should_use_mmq_few(experts, input, ids, tsg_cuda_product_without_precision_request(), cc);
    }

    void quantize(ggml_tensor* dst, ggml_backend_t backend)
    {
        static_assert(inner % MATRIX_ROW_PADDING == 0 && hidden % MATRIX_ROW_PADDING == 0);
        const ggml_tensor* input = dst->src[0];
        quantize_row_q8_1_cuda(input->data, GGML_TYPE_F32, dst->data, input->ne[0],
            input->nb[1] / sizeof(float), input->nb[2] / sizeof(float), input->nb[3] / sizeof(float),
            input->ne[0], input->ne[1], input->ne[2], input->ne[3], stream_for(backend));
        CUDA_CHECK(cudaGetLastError());
    }

    void gate_up(ggml_tensor* dst, ggml_backend_t backend)
    {
        iq4_gate_up_c1<<<dim3(inner / gate_up_rows_per_block, routes), dim3(warp, gate_up_rows_per_block), 0,
                       stream_for(backend)>>>(static_cast<const block_iq4_xs*>(dst->src[0]->data),
            static_cast<const block_iq4_xs*>(dst->src[1]->data), static_cast<const block_q8_1*>(dst->src[2]->data),
            static_cast<const std::int32_t*>(dst->src[3]->data), static_cast<float*>(dst->data));
        CUDA_CHECK(cudaGetLastError());
    }

    template<int columns>
    void launch(ggml_tensor* dst, cudaStream_t stream)
    {
        const ggml_tensor* ids = dst->src[2];
        const auto ids_pitch = static_cast<std::int64_t>(ids->nb[1] / sizeof(std::int32_t));
        weighted_expert_down<columns><<<dim3(hidden / columns, static_cast<int>(dst->ne[1])),
                                        dim3(warp, routes), 0, stream>>>(
            static_cast<const block_q4_K*>(dst->src[0]->data), static_cast<const block_q8_1*>(dst->src[1]->data),
            static_cast<const std::int32_t*>(ids->data), ids_pitch,
            static_cast<const float*>(dst->src[3]->data), static_cast<float*>(dst->data));
    }

    void compute(ggml_tensor* dst, ggml_backend_t backend)
    {
        const cudaStream_t stream = stream_for(backend);
        if (dst->ne[1] == 1) launch<4>(dst, stream);
        else launch<2>(dst, stream);
        CUDA_CHECK(cudaGetLastError());
    }
}
