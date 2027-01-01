// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_gdn_shared_projection.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml_ops_dsv4_fused.h"
#include "tsg_cuda_device.cuh"
#include "tsg_cuda_vec_dot.cuh"

#include <cstring>

namespace tsg_gdn_shared_projection
{
    constexpr int product_floats = qkv_channels + beta_channels;
    constexpr int scratch_bytes = hidden / QK8_1 * sizeof(block_q8_1);
    static_assert(hidden % MATRIX_ROW_PADDING == 0 && scratch_bytes % sizeof(float) == 0);
    static_assert(product_floats * sizeof(float) % alignof(block_q8_1) == 0);

    namespace
    {
        using Q5 = tsg_cuda_vec_dot::dot<GGML_TYPE_Q5_K>;
        using Q8 = tsg_cuda_vec_dot::dot<GGML_TYPE_Q8_0>;
        constexpr int projection_warps = 4;
        constexpr int q5_blocks_per_row = hidden / QK_K;
        constexpr int q5_dot_lanes = QI5_K / Q5::vdr;
        constexpr int q8_blocks_per_row = hidden / QK8_0;
        constexpr int q8_dot_lanes = QI8_0 / Q8::vdr;
        static_assert(q5_blocks_per_row == 8 && q5_dot_lanes == 16 && q8_blocks_per_row == 64 && q8_dot_lanes == 4);
        static_assert(qkv_channels % projection_warps == 0 && beta_channels % projection_warps == 0);

        __global__ void gdn_q5_q8_decode_matvec(const block_q5_K* qkv, const block_q8_0* beta,
                                               const block_q8_1* quantized, float* output)
        {
            const int row = blockIdx.x * projection_warps + threadIdx.y;
            const int lane = threadIdx.x;
            float partial[projection_warps];
            // Each lane computes the four partials combined by the stock MMVQ CTA. Keep its summation order.
            if (row < qkv_channels)
            {
                const int iq = lane % q5_dot_lanes * Q5::vdr;
                const int first = lane / q5_dot_lanes;
                const auto* weight_row = qkv + row * q5_blocks_per_row;
#pragma unroll
                for (int i = 0; i < projection_warps; ++i)
                {
                    const int block = first + 2 * i;
                    partial[i] = 0.0f + Q5::f(weight_row, quantized + block * (QK_K / QK8_1), block, iq);
                }
            }
            else
            {
                const int iq = lane % q8_dot_lanes * Q8::vdr;
                const int first = lane / q8_dot_lanes;
                const auto* weight_row = beta + (row - qkv_channels) * q8_blocks_per_row;
#pragma unroll
                for (int i = 0; i < projection_warps; ++i)
                {
                    const int block = first + i * WARP_SIZE / q8_dot_lanes;
                    const int second = block + q8_blocks_per_row / 2;
                    partial[i] = 0.0f + Q8::f(weight_row, quantized + block, block, iq);
                    partial[i] += Q8::f(weight_row, quantized + second, second, iq);
                }
            }
            const float sum = warp_reduce_sum<WARP_SIZE>(((partial[0] + partial[1]) + partial[2]) + partial[3]);
            if (lane == 0) output[row] = sum;
        }
    }

    int buffer_floats() { return product_floats + scratch_bytes / sizeof(float); }

    bool supports(ggml_backend_t backend, const ggml_tensor* input, const ggml_tensor* qkv, const ggml_tensor* beta)
    {
        if (backend == nullptr) return false;
        const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
        const int cc = ggml_cuda_info().devices[context->device].cc;
        return cc == GGML_CUDA_CC_BLACKWELL && ggml_cuda_should_use_mmvq(qkv->type, cc, 1) &&
            ggml_cuda_should_use_mmvq(beta->type, cc, 1) && !ggml_cuda_should_use_mmq_few(qkv, input, nullptr, tsg_cuda_product_without_precision_request(), cc) &&
            !ggml_cuda_should_use_mmq_few(beta, input, nullptr, tsg_cuda_product_without_precision_request(), cc);
    }

    void compute(ggml_tensor* dst, ggml_backend_t backend)
    {
        ggml_custom_op_params params;
        std::memcpy(&params, dst->op_params, sizeof(params));
        const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
        auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
        CUDA_CHECK(tsg_cuda_set_device(context->device));
        const auto stream = context->stream(context->device, 0);
        const auto* input = dst->src[0];
        auto* output = static_cast<float*>(dst->data);
        auto* quantized = reinterpret_cast<char*>(output + product_floats);
        // The tail is graph-owned workspace and stays private to this captured projection.
        quantize_row_q8_1_cuda(input->data, GGML_TYPE_F32, quantized, hidden,
            input->nb[1] / sizeof(float), input->nb[2] / sizeof(float), input->nb[3] / sizeof(float), hidden, 1, 1, 1, stream);

        if (desc->i1 != 0)
        {
            const dim3 threads(WARP_SIZE, projection_warps);
            gdn_q5_q8_decode_matvec<<<product_floats / projection_warps, threads, 0, stream>>>(
                static_cast<const block_q5_K*>(dst->src[1]->data), static_cast<const block_q8_0*>(dst->src[2]->data),
                reinterpret_cast<const block_q8_1*>(quantized), output);
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        const auto project = [&](const ggml_tensor* weight, float* result, int channels) {
            ggml_tensor product = *dst;
            product.data = result;
            product.ne[0] = channels;
            product.nb[1] = product.nb[2] = product.nb[3] = channels * sizeof(float);
            ggml_cuda_op_mul_mat_vec_q(*context, weight, input, &product, static_cast<const char*>(weight->data), nullptr,
                quantized, result, 0, channels, 1, hidden, stream);
        };
        project(dst->src[1], output, qkv_channels);
        project(dst->src[2], output + qkv_channels, beta_channels);
    }
}
