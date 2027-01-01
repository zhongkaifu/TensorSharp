// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_grouped_products.h: a launch whose blocks are the rows of several matrices, four warps a row of quantized weights, as ggml-cuda's
// one-column mat-vec lays them out on an Ampere or newer GPU (ggml_cuda_mmvq_kernel in ggml-cuda/mmvq.cu); rows of float weights, a warp a part of
// tsg_cuda_rows_order.cuh, share a block.
#include "tsg_grouped_products.h"

#include <cuda_runtime.h>

#ifdef TSG_GGML_USE_CUDA
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "tsg_cuda_ggml_common.cuh"
#include "ggml-cuda/quantize.cuh"
#include "tsg_cuda_device.cuh"
#include "tsg_cuda_rows_order.cuh"
#include "tsg_cuda_vec_dot.cuh"
#include "tsg_rowinv.h"

#include <algorithm>
#include <climits>
#include <cstring>

namespace
{
    constexpr int kWarps = 4, kLanes = 32, kMost = tsg_grouped_products::kMost, kMostRows = static_cast<int>(tsg::kGroupedProductsMostRows);

    struct Matrix
    {
        const char* weights;
        float* out;                  // [outputs, rows]
        int first;                   // its first block of the launch
        int type, outputs;
        int step;                    // from one matrix row to the next: blocks of the format, or bytes of float weights
    };
    struct Args
    {
        const float* x;              // [inputs, rows]
        const block_q8_1* codes;     // the same rows in 8 bits
        int inputs, rows;
        int part, part_shift;        // of float weights: the inputs summed at a time, and log2 of a row's parts
        Matrix of[kMost];
    };

    // relu(limit tanh(x / limit))^2
    __device__ __forceinline__ float bounded_square(float x, float limit)
    {
        const float y = fmaxf(limit * tanhf(x / limit), 0.0f);
        return y * y;
    }

    // Rows of bounded squares in 8 bits, 32 inputs a scale, as ggml-cuda rounds the rows of its mat-vecs (quantize_q8_1 in ggml-cuda/quantize.cu).
    __global__ void __launch_bounds__(256, 1) round_bounded_squares(const float* x, block_q8_1* codes, int inputs, float limit)
    {
        const int at = static_cast<int>(blockDim.x * blockIdx.x + threadIdx.x), row = blockIdx.y;
        if (at >= inputs) return;
        const float value = bounded_square(x[static_cast<std::int64_t>(row) * inputs + at], limit);
        const float peak = warp_reduce_max<QK8_1>(value), unit = peak / 127.0f;
        const std::int8_t code = peak == 0.0f ? 0 : roundf(value / unit);
        const int sum = warp_reduce_sum<QK8_1, true>(static_cast<int>(code));
        block_q8_1& out = codes[(static_cast<std::int64_t>(row) * inputs + at) / QK8_1];
        out.qs[at % QK8_1] = code;
        if (at % QK8_1 == 0) out.ds = make_half2(unit, unit * sum);
    }

    // A lane's part of a quantized matrix row times each input row. The lanes of a warp go round as often as each other: where the row ends within a warp's
    // blocks, those past its end take the last block for nothing. (Left to leave the loop earlier, as in ggml-cuda's kernel, they reached the block's barrier on
    // their own: behind a switch over formats, nvcc 13.2 neither joins a warp again nor keeps a __syncwarp there, and the four warps' sums were read too soon.)
    template <ggml_type kType, int kColumns>
    __device__ __forceinline__ void quantized_row(const Matrix& w, const Args& a, int row, float (&sums)[kColumns])
    {
        using Dot = tsg_cuda_vec_dot::dot<kType>;
        constexpr int qk = ggml_cuda_type_traits<kType>::qk, qi = ggml_cuda_type_traits<kType>::qi, share = qi / Dot::vdr, blocks_a_warp = kLanes / share;
        static_assert(kLanes % share == 0);
        const int lane = threadIdx.x, first = row * w.step, at = Dot::vdr * (lane % share), blocks = a.inputs / qk;
        for (int from = threadIdx.y * blocks_a_warp; from < blocks; from += kWarps * blocks_a_warp)
        {
            const int b = min(from + lane / share, blocks - 1);
            const bool within = from + lane / share < blocks;
#pragma unroll
            for (int j = 0; j < kColumns; ++j)
                if (kColumns == 1 || j < a.rows)
                {
                    // (Chosen after the sum, so that the product and the sum are one rounding as in ggml-cuda's kernel.)
                    const float sum = sums[j] + Dot::f(w.weights, &a.codes[j * (a.inputs / QK8_1) + b * (qk / QK8_1)], first + b, at);
                    sums[j] = within ? sum : sums[j];
                }
        }
    }

    // The formats of the launch: K-quants and Q8_0 (0), or every one that cuda_grouped_products_take names (1).
    template <int kColumns, int kFormats>
    __global__ void __launch_bounds__(kWarps * kLanes, 1) grouped_rows(const Args a)
    {
        const int lane = threadIdx.x, warp = threadIdx.y;
        Matrix w = a.of[0];
#pragma unroll
        for (int i = 1; i < kMost; ++i)
            if (static_cast<int>(blockIdx.x) >= a.of[i].first) w = a.of[i];
        int row = static_cast<int>(blockIdx.x) - w.first;

        __shared__ float partial[kWarps][kColumns][kLanes];
        float sums[kColumns] = {};
        switch (w.type)
        {
        case GGML_TYPE_Q4_K: quantized_row<GGML_TYPE_Q4_K, kColumns>(w, a, row, sums); break;
        case GGML_TYPE_Q5_K: quantized_row<GGML_TYPE_Q5_K, kColumns>(w, a, row, sums); break;
        case GGML_TYPE_Q6_K: quantized_row<GGML_TYPE_Q6_K, kColumns>(w, a, row, sums); break;
        case GGML_TYPE_Q8_0: quantized_row<GGML_TYPE_Q8_0, kColumns>(w, a, row, sums); break;
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        {
            // Several matrix rows a block, a warp a part of each; the parts of a row are summed in their order.
            const int shift = a.part_shift, parts = 1 << shift, lines = kWarps >> shift, line = row * lines + (warp >> shift);
            const int begin = (warp & (parts - 1)) * a.part, end = begin + a.part < a.inputs ? begin + a.part : a.inputs;
            if (line < w.outputs)
                tsg_rows_narrow_part<kColumns, true, false>(w.weights + static_cast<std::int64_t>(line) * w.step, w.type, a.x, a.inputs, a.rows, begin, end, lane, sums);
            if (lane == 0)
#pragma unroll
                for (int j = 0; j < kColumns; ++j) partial[warp][j][0] = sums[j];
            __syncthreads();
            if (lane < a.rows && warp < lines && row * lines + warp < w.outputs)
            {
                float total = partial[warp << shift][lane][0];
                for (int q = 1; q < parts; ++q) total = total + partial[(warp << shift) + q][lane][0];
                w.out[static_cast<std::int64_t>(lane) * w.outputs + row * lines + warp] = total;
            }
            return;
        }
        default:
            if constexpr (kFormats > 0)
            {
                switch (w.type)
                {
                case GGML_TYPE_Q2_K: quantized_row<GGML_TYPE_Q2_K, kColumns>(w, a, row, sums); break;
                case GGML_TYPE_Q3_K: quantized_row<GGML_TYPE_Q3_K, kColumns>(w, a, row, sums); break;
                case GGML_TYPE_Q4_0: quantized_row<GGML_TYPE_Q4_0, kColumns>(w, a, row, sums); break;
                case GGML_TYPE_IQ3_XXS: quantized_row<GGML_TYPE_IQ3_XXS, kColumns>(w, a, row, sums); break;
                case GGML_TYPE_IQ3_S: quantized_row<GGML_TYPE_IQ3_S, kColumns>(w, a, row, sums); break;
                case GGML_TYPE_IQ4_NL: quantized_row<GGML_TYPE_IQ4_NL, kColumns>(w, a, row, sums); break;
                case GGML_TYPE_IQ4_XS: quantized_row<GGML_TYPE_IQ4_XS, kColumns>(w, a, row, sums); break;
                default: break;
                }
            }
            break;
        }
        // The lanes of the four warps, then a warp's lanes.
        if (warp > 0)
#pragma unroll
            for (int j = 0; j < kColumns; ++j) partial[warp][j][lane] = sums[j];
        __syncthreads();
        if (warp > 0) return;
#pragma unroll
        for (int j = 0; j < kColumns; ++j)
        {
#pragma unroll
            for (int other = 1; other < kWarps; ++other) sums[j] += partial[other][j][lane];
            sums[j] = warp_reduce_sum<kLanes, true>(sums[j]);
            if (lane == 0 && j < a.rows) w.out[static_cast<std::int64_t>(j) * w.outputs + row] = sums[j];
        }
    }

    bool floating(int type) { return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16; }

    // Whether a launch of formats 0 has this one.
    bool usual(int type) { return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || floating(type); }

    template <int kFormats>
    void launch(const Args& a, int blocks, cudaStream_t stream)
    {
        const dim3 block(kLanes, kWarps);
        if (a.rows == 1) grouped_rows<1, kFormats><<<blocks, block, 0, stream>>>(a);
        else grouped_rows<kMostRows, kFormats><<<blocks, block, 0, stream>>>(a);
    }

    std::size_t code_bytes(std::int64_t inputs, std::int64_t rows) { return static_cast<std::size_t>(inputs / QK8_1 * rows) * sizeof(block_q8_1); }
    constexpr std::size_t kAlign = 128;
}

namespace tsg
{
bool cuda_grouped_products_take(ggml_backend* backend, int type, std::int64_t inputs, int part)
{
    if (inputs < 256 || inputs % 256 != 0 || inputs > 32768) return false;
    // The rows' four warps are ggml-cuda's own layout there (and floats may go along on any device that the others run on).
    if (!tsg_rowinv_mmvq::supported(backend, GGML_TYPE_Q4_K)) return false;
    if (floating(type))
    {
        const std::int64_t parts = part > 0 ? (inputs + part - 1) / part : 0;
        return part % 64 == 0 && (parts == 1 || parts == 2 || parts == 4);
    }
    switch (type)
    {
    case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_0: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        return true;
    default:
        return usual(type);
    }
}

std::size_t cuda_grouped_products_work(std::int64_t inputs, std::int64_t rows) { return code_bytes(inputs, rows) + kAlign; }

void cuda_grouped_products_run(ggml_tensor* node, ggml_backend* backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, node->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    GGML_ASSERT(desc != nullptr && desc->kind == TSG_GROUPED_PRODUCTS && desc->object != nullptr);
    const tsg_grouped_products& of = *static_cast<const tsg_grouped_products*>(desc->object);
    const ggml_tensor* x = node->src[0];
    GGML_ASSERT(of.count >= 1 && of.count <= kMost && of.rows >= 1 && of.rows <= kMostRows && of.inputs % 256 == 0);
    GGML_ASSERT(x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(x) == of.inputs * of.rows);
    GGML_ASSERT(node->type == GGML_TYPE_F32 && ggml_nbytes(node) >= static_cast<std::size_t>(of.floats) * sizeof(float) + cuda_grouped_products_work(of.inputs, of.rows));

    auto* out = static_cast<float*>(node->data);
    auto* codes = reinterpret_cast<block_q8_1*>(GGML_PAD(reinterpret_cast<std::uintptr_t>(out + of.floats), kAlign));
    Args a{};
    a.x = static_cast<const float*>(x->data);
    a.codes = codes;
    a.inputs = static_cast<int>(of.inputs);
    a.rows = static_cast<int>(of.rows);
    a.part = of.part;
    while (of.part > 0 && (static_cast<std::int64_t>(of.part) << a.part_shift) < of.inputs) ++a.part_shift;
    int blocks = 0;
    bool rounds = false, all_usual = true;
    for (int i = 0; i < kMost; ++i)
    {
        Matrix& m = a.of[i];
        if (i >= of.count)
        {
            m.first = INT_MAX;
            continue;
        }
        const ggml_tensor* w = node->src[1 + i];
        const bool plain = floating(w->type);
        GGML_ASSERT(w->ne[0] == of.inputs && w->ne[2] == 1 && w->ne[3] == 1 && w->nb[1] == ggml_row_size(w->type, w->ne[0]) && (!plain || of.limit == 0.0f));
        m.weights = static_cast<const char*>(w->data);
        m.out = out + of.at[i];
        m.first = blocks;
        m.type = w->type;
        m.outputs = static_cast<int>(w->ne[1]);
        m.step = static_cast<int>(plain ? w->nb[1] : w->nb[1] / ggml_type_size(w->type));
        GGML_ASSERT(!plain || (of.part > 0 && kWarps >> a.part_shift > 0));
        const int per = plain ? kWarps >> a.part_shift : 1;
        blocks += (m.outputs + per - 1) / per;
        rounds |= !plain;
        all_usual &= usual(w->type);
    }
    if (rounds && of.limit > 0.0f)
        round_bounded_squares<<<dim3(static_cast<unsigned>((of.inputs + 255) / 256), static_cast<unsigned>(of.rows)), 256, 0, stream>>>(a.x, codes, a.inputs, of.limit);
    else if (rounds)
        quantize_row_q8_1_cuda(x->data, x->type, codes, of.inputs, of.inputs, of.inputs * of.rows, of.inputs * of.rows, of.inputs, of.rows, 1, 1, stream);
    if (all_usual) launch<0>(a, blocks, stream);
    else launch<1>(a, blocks, stream);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace tsg
#endif
