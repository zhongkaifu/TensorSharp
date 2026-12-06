// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_gdn_shared_projection.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"

namespace tsg_gdn_shared_projection
{
    constexpr int product_floats = qkv_channels + beta_channels;
    constexpr int scratch_bytes = hidden / QK8_1 * sizeof(block_q8_1);
    static_assert(hidden % MATRIX_ROW_PADDING == 0 && scratch_bytes % sizeof(float) == 0);
    static_assert(product_floats * sizeof(float) % alignof(block_q8_1) == 0);

    int buffer_floats() { return product_floats + scratch_bytes / sizeof(float); }

    bool supports(ggml_backend_t backend, const ggml_tensor* input, const ggml_tensor* qkv, const ggml_tensor* beta)
    {
        if (backend == nullptr) return false;
        const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
        const int cc = ggml_cuda_info().devices[context->device].cc;
        return cc == GGML_CUDA_CC_BLACKWELL && ggml_cuda_should_use_mmvq(qkv->type, cc, 1) &&
            ggml_cuda_should_use_mmvq(beta->type, cc, 1) && !ggml_cuda_should_use_mmq_few(qkv, input, nullptr, cc) &&
            !ggml_cuda_should_use_mmq_few(beta, input, nullptr, cc);
    }

    void compute(ggml_tensor* dst, ggml_backend_t backend)
    {
        auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
        CUDA_CHECK(cudaSetDevice(context->device));
        const auto stream = context->stream(context->device, 0);
        const auto* input = dst->src[0];
        auto* output = static_cast<float*>(dst->data);
        auto* quantized = reinterpret_cast<char*>(output + product_floats);
        // The tail is graph-owned workspace and stays private to this captured projection.
        quantize_row_q8_1_cuda(static_cast<const float*>(input->data), quantized, hidden,
            input->nb[1] / sizeof(float), input->nb[2] / sizeof(float), input->nb[3] / sizeof(float), hidden, 1, 1, 1, stream);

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
