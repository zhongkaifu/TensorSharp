// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_wide_residual.h: a write of three residual streams and the normed reads behind it, a block a row, with the reads' sums in
// registers between the two passes that an RMS norm takes.
#include "tsg_wide_residual.h"

#include <cuda_runtime.h>

#ifdef TSG_GGML_USE_CUDA
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

#include <cstring>

namespace
{
    constexpr int kStreams = static_cast<int>(tsg::kWideStreams), kMostThreads = 1024, kMostWarps = kMostThreads / 32;

    struct Args
    {
        const float4* streams;       // [3 columns, rows], four floats a column
        const float4* from[2];       // the block outputs that are written
        const float4* gain[2];       // the reads' norm weights
        float4* out;                 // the streams behind the write
        float4* read[2];
        int columns;                 // of a stream
        float mean, eps;             // 1 / n
        float keep[kStreams], add[kStreams], weights[2][kStreams];
    };

    __device__ __forceinline__ float4 scaled(float4 x, float s) { return make_float4(x.x * s, x.y * s, x.z * s, x.w * s); }
    __device__ __forceinline__ float4 plus_scaled(float4 sum, float4 x, float s)
    {
        return make_float4(fmaf(x.x, s, sum.x), fmaf(x.y, s, sum.y), fmaf(x.z, s, sum.z), fmaf(x.w, s, sum.w));
    }
    __device__ __forceinline__ float squares(float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; }

    // `kColumns` columns a thread.
    template <int kAddends, int kReads, int kColumns>
    __global__ void __launch_bounds__(kMostThreads) wide_rows(const Args a)
    {
        const int thread = threadIdx.x, lane = thread & 31;
        const std::size_t row = blockIdx.x;
        const float4* streams = a.streams + row * (kStreams * a.columns);
        float4 made[kReads > 0 ? kReads : 1][kColumns];
        float sums[kReads > 0 ? kReads : 1] = {};
#pragma unroll
        for (int c = 0; c < kColumns; c++)
        {
            const int column = thread + c * blockDim.x;
            if (column >= a.columns)
            {
#pragma unroll
                for (int i = 0; i < kReads; i++) made[i][c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                continue;
            }
            float4 s[kStreams];
#pragma unroll
            for (int r = 0; r < kStreams; r++) s[r] = streams[r * a.columns + column];
            if constexpr (kAddends > 0)
            {
                float4 u = a.from[0][row * a.columns + column];
                if constexpr (kAddends > 1) u = plus_scaled(a.from[1][row * a.columns + column], u, 1.0f);
#pragma unroll
                for (int r = 0; r < kStreams; r++)
                {
                    s[r] = plus_scaled(scaled(u, a.add[r]), s[r], a.keep[r]);
                    a.out[row * (kStreams * a.columns) + r * a.columns + column] = s[r];
                }
            }
#pragma unroll
            for (int i = 0; i < kReads; i++)
            {
                made[i][c] = plus_scaled(plus_scaled(scaled(s[0], a.weights[i][0]), s[1], a.weights[i][1]), s[2], a.weights[i][2]);
                sums[i] += squares(made[i][c]);
            }
        }
        if constexpr (kReads > 0)
        {
            // Each warp's sum of squares, then the sum of those, by every warp for itself.
            __shared__ float warps[kReads][kMostWarps];
#pragma unroll
            for (int i = 0; i < kReads; i++)
            {
                const float sum = warp_reduce_sum<32>(sums[i]);
                if (lane == 0) warps[i][thread >> 5] = sum;
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < kReads; i++)
            {
                const float sum = warp_reduce_sum<32>(lane < static_cast<int>(blockDim.x >> 5) ? warps[i][lane] : 0.0f);
                const float unit = rsqrtf(sum * a.mean + a.eps);
#pragma unroll
                for (int c = 0; c < kColumns; c++)
                {
                    const int column = thread + c * blockDim.x;
                    if (column >= a.columns) continue;
                    const float4 g = a.gain[i][column], x = made[i][c];
                    a.read[i][row * a.columns + column] = make_float4(x.x * unit * g.x, x.y * unit * g.y, x.z * unit * g.z, x.w * unit * g.w);
                }
            }
        }
    }

    template <int kAddends, int kReads>
    void launch(const Args& a, int rows, cudaStream_t stream)
    {
        const int columns = a.columns <= kMostThreads ? 1 : 2, threads = ((a.columns + columns - 1) / columns + 31) / 32 * 32;
        if (columns == 1) wide_rows<kAddends, kReads, 1><<<rows, threads, 0, stream>>>(a);
        else wide_rows<kAddends, kReads, 2><<<rows, threads, 0, stream>>>(a);
    }
}

namespace tsg
{
void cuda_wide_run(ggml_tensor* node, ggml_backend* backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, node->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    GGML_ASSERT(desc != nullptr && desc->kind == TSG_WIDE_RESIDUAL && desc->object != nullptr);
    const tsg_wide_residual& w = *static_cast<const tsg_wide_residual*>(desc->object);
    GGML_ASSERT(w.addends >= 0 && w.addends <= 2 && w.reads >= 0 && w.reads <= 2 && w.addends + w.reads > 0 && w.halves == 0);
    GGML_ASSERT(node->type == GGML_TYPE_F32 && ggml_nbytes(node) >= w.bytes());
    const auto operand = [&](int i, std::int64_t floats) {
        const ggml_tensor* t = node->src[i];
        GGML_ASSERT(t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == floats
                    && reinterpret_cast<std::uintptr_t>(t->data) % sizeof(float4) == 0);
        return static_cast<const float4*>(t->data);
    };
    Args a{};
    a.streams = operand(0, kStreams * w.n * w.rows);
    a.out = static_cast<float4*>(node->data);
    for (int i = 0; i < w.addends; i++) a.from[i] = operand(1 + i, w.n * w.rows);
    for (int i = 0; i < w.reads; i++)
    {
        a.gain[i] = operand(1 + w.addends + i, w.n);
        a.read[i] = reinterpret_cast<float4*>(static_cast<char*>(node->data) + w.read_at(i));
        std::memcpy(a.weights[i], w.read[i], sizeof(a.weights[i]));
    }
    a.columns = static_cast<int>(w.n / 4);
    a.mean = 1.0f / static_cast<float>(w.n);
    a.eps = w.eps;
    std::memcpy(a.keep, w.keep, sizeof(a.keep));
    std::memcpy(a.add, w.add, sizeof(a.add));
    const int rows = static_cast<int>(w.rows);
    switch (3 * w.addends + w.reads)
    {
    case 1: launch<0, 1>(a, rows, stream); break;
    case 2: launch<0, 2>(a, rows, stream); break;
    case 3: launch<1, 0>(a, rows, stream); break;
    case 4: launch<1, 1>(a, rows, stream); break;
    case 5: launch<1, 2>(a, rows, stream); break;
    case 6: launch<2, 0>(a, rows, stream); break;
    case 7: launch<2, 1>(a, rows, stream); break;
    default: launch<2, 2>(a, rows, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace tsg
#endif
