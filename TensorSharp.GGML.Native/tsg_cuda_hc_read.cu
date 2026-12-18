// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// CUDA implementation inspired by SGLang's decode HC tiling (Apache-2.0):
// https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/kernels/ops/gemm/hc_mix.py
// The split-K tiles write FP32 partials. A fixed-order reduction rounds SiLU to BF16 once before the up projection.
// Stream sequencing provides the phase barriers for ordinary launches and CUDA graph replay.

#include "tsg_cuda_hc_read.h"

#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"

#include <cuda_bf16.h>
#include <mma.h>
#include <cstdlib>
#include <cstring>

namespace
{
    using namespace tsg_hc_read;
    using Bf16 = __nv_bfloat16;
    constexpr int warp = 32;
    constexpr int warps = 8;
    constexpr int threads = warps * warp;
    constexpr int tile = 16;
    constexpr int cols_per_cta = 2 * tile;
    constexpr int up_chunk = 64;
    constexpr int vec = sizeof(int4) / sizeof(Bf16);

    constexpr int thin_q6_group = QI6_K / VDR_Q6_K_Q8_1_MMVQ;
    constexpr int thin_q6_warps = 4;
    constexpr int thin_q6_rows_per_block = thin_q6_warps * warp / thin_q6_group;
    constexpr int thin_q6_padded_rank = GGML_PAD(rank, MATRIX_ROW_PADDING);
    static_assert(rank == QK_K && warp == 2 * thin_q6_group && width % thin_q6_rows_per_block == 0);

    __global__ void hc_thin_q6_prepare(const float* input, block_q8_1* quantized)
    {
        const int i = threadIdx.x;
        const int lane = i % QK8_1;
        // Match ggml's scale with +0 bias, SiLU, and the stock Q8_1 rounding and reductions.
        const float x = ggml_cuda_op_silu_single(fmaf(input[i], 1.0f / groups, 0.0f));
        const float amax = warp_reduce_max<QK8_1>(fabsf(x));
        const float d = amax / 127.0f;
        const int8_t q = amax == 0.0f ? 0 : roundf(x / d);
        const int sum = warp_reduce_sum<QK8_1>(static_cast<int>(q));
        auto& block = quantized[i / QK8_1];
        block.qs[lane] = q;
        if (lane == 0) block.ds = make_half2(d, d * sum);
        // Single-row thin Q6 reads exactly these rank/QK8_1 blocks. The padded tail is unused.
    }

    __global__ void hc_thin_q6_up(const block_q6_K* weights, const block_q8_1* activation, float* output)
    {
        const int lane = threadIdx.x % thin_q6_group;
        const int group = threadIdx.y * (warp / thin_q6_group) + threadIdx.x / thin_q6_group;
        const int row = blockIdx.x * thin_q6_rows_per_block + group;
        const int packed_index = lane * VDR_Q6_K_Q8_1_MMVQ;
        // Stock small-K MMVQ reads one K block in the lower half of warp zero. Its
        // other contributions are +0 before the same XOR tree within those 16 lanes.
        float part = __fadd_rn(0.0f, vec_dot_q6_K_q8_1(weights, activation, row, packed_index));
        part = warp_reduce_sum<thin_q6_group>(part);
        if (lane == row % thin_q6_warps) output[row] = part;
    }

    template<int tokens>
    __global__ void hc_thin_q6_up_batched(const block_q6_K* weights, const block_q8_1* activations, float* output)
    {
        constexpr int blocks_per_activation = thin_q6_padded_rank / QK8_1;
        constexpr int stock_rows_per_block = 2;
        const int lane = threadIdx.x % thin_q6_group;
        const int group = threadIdx.y * (warp / thin_q6_group) + threadIdx.x / thin_q6_group;
        const int row = blockIdx.x * thin_q6_rows_per_block + group;
        const int packed_index = lane * VDR_Q6_K_Q8_1_MMVQ;
        // Each activation retains the stock MMVQ tree and its own independent output.
        // C2/C4 stock MMVQ stores from lanes 0 and 1 for its two channels per block.
#pragma unroll
        for (int t = 0; t < tokens; ++t)
        {
            float part = __fadd_rn(0.0f, vec_dot_q6_K_q8_1(weights, activations + t * blocks_per_activation, row, packed_index));
            part = warp_reduce_sum<thin_q6_group>(part);
            if (lane == row % stock_rows_per_block) output[t * width + row] = part;
        }
    }

    // Match the contiguous F32 ggml scatter, 512-thread float4 RMSNorm, and subsequent gamma product.
    // Carry the rounded residual in registers between the two stores, so the norm never reloads it.
    constexpr int prefill_norm_threads = hidden / 4;
    template<bool row_order>
    __global__ void hc_prefill_scatter_norm(const float4* __restrict__ residual, const float4* __restrict__ block,
        const float* __restrict__ inject, const float4* __restrict__ gamma, float4* __restrict__ streams,
        float4* __restrict__ normalized, float eps)
    {
        __shared__ float scratch[prefill_norm_threads / WARP_SIZE];
        const int row = row_order ? blockIdx.x / groups : blockIdx.x;
        const int group = row_order ? blockIdx.x % groups : blockIdx.y;
        const int i = threadIdx.x;
        const int offset = (row * groups + group) * prefill_norm_threads + i;
        const float4 b = block[row * prefill_norm_threads + i], res = residual[offset];
        const float p = 2.0f * (1.0f / (1.0f + expf(-((1.0f / groups) * inject[row * groups + group]))));
        const float4 value = make_float4(b.x * p + res.x, b.y * p + res.y, b.z * p + res.z, b.w * p + res.w);
        streams[offset] = value;
        float squares = 0.0f;
        squares += value.x * value.x + value.y * value.y + value.z * value.z + value.w * value.w;
        const float sum = block_reduce<block_reduce_method::SUM, prefill_norm_threads>(squares, scratch);
        const float scale = rsqrtf(sum / hidden + eps);
        const float4 g = gamma[group * prefill_norm_threads + i];
        normalized[offset] = make_float4((scale * value.x) * g.x, (scale * value.y) * g.y,
            (scale * value.z) * g.z, (scale * value.w) * g.w);
    }

    // Like vLLM's small-row HC up epilogue, keep the stream gates on chip and store only their mixed output.
    // Keep ggml's 128-thread BF16-by-F32 GEMV reduction and the order of its separate gated mean.
    constexpr int up_gemv_threads = rank / 2;
    constexpr int up_gemv_warps = up_gemv_threads / warp;

    __global__ void hc_up_gemv_mix(const float* norm, const float2* lo, const nv_bfloat162* weights, float* mixed)
    {
        const int col = blockIdx.x;
        const int thread = threadIdx.x;
        const float2 activation = lo[thread];
        __shared__ float partial[groups][up_gemv_warps];

#pragma unroll
        for (int g = 0; g < groups; ++g)
        {
            const nv_bfloat162 weight = weights[(g * hidden + col) * up_gemv_threads + thread];
            float dot = 0.0f;
            ggml_cuda_mad(dot, weight.x, activation.x);
            ggml_cuda_mad(dot, weight.y, activation.y);
            dot = warp_reduce_sum<warp>(dot);
            if (thread % warp == 0) partial[g][thread / warp] = dot;
        }
        __syncthreads();

        if (thread < warp)
        {
            float sum = 0.0f;
#pragma unroll
            for (int g = 0; g < groups; ++g)
            {
                const float dot = warp_reduce_sum<warp>(thread < up_gemv_warps ? partial[g][thread] : 0.0f);
                if (thread == 0)
                    sum += norm[g * hidden + col] * (1.0f / (1.0f + expf(-dot)));
            }
            if (thread == 0) mixed[col] = (1.0f / groups) * sum;
        }
    }

    __device__ __forceinline__ float block_sum(float x, float* warp_sums)
    {
        const int t = threadIdx.x;
        x = warp_reduce_sum<warp>(x);
        if (t % warp == 0) warp_sums[t / warp] = x;
        __syncthreads();
        if (t < warp)
        {
            x = t < warps ? warp_sums[t] : 0.0f;
            x = warp_reduce_sum<warp>(x);
            if (t == 0) warp_sums[0] = x;
        }
        __syncthreads();
        return warp_sums[0];
    }

    // One CTA per residual stream per row. In the scatter variant, keep the F32 residual for the next
    // scatter and use the same registers to start its read. The inject projection uses F32 normalization.
    template <bool Scatter>
    __global__ void hc_norm_and_inject(const float* x, const float* gamma, const Bf16* inject_weights,
                                      Bf16* norm, float* inject_parts, int rows, float eps, const float* block,
                                      const float* previous_inject, float* residual)
    {
        const int row = blockIdx.x;
        const int group = blockIdx.y;
        const int group_offset = group * hidden;
        Bf16* out = norm + row * width + group_offset;
        if (row >= rows)
        {
            for (int i = threadIdx.x; i < hidden; i += threads) out[i] = __float2bfloat16(0.0f);
            return;
        }
        x += row * width + group_offset;
        gamma += group_offset;
        inject_weights += group_offset;
        float gate = 0.0f;
        if constexpr (Scatter)
        {
            gate = 2.0f * (1.0f / (1.0f + expf(-previous_inject[row * groups + group] * (1.0f / groups))));
            block += row * hidden;
            residual += row * width + group_offset;
        }
        float x_values[hidden / threads];
        float ss = 0.0f;
#pragma unroll
        for (int v = 0; v < hidden / threads; ++v)
        {
            const int i = v * threads + threadIdx.x;
            x_values[v] = x[i];
            if constexpr (Scatter)
            {
                x_values[v] = fmaf(block[i], gate, x_values[v]);
                residual[i] = x_values[v];
            }
            ss += x_values[v] * x_values[v];
        }
        __shared__ float rms_warps[warps];
        const float inv_rms = rsqrtf(block_sum(ss, rms_warps) / hidden + eps);
        float sums[groups] = {};
#pragma unroll
        for (int v = 0; v < hidden / threads; ++v)
        {
            const int i = v * threads + threadIdx.x;
            const float xn = x_values[v] * inv_rms * gamma[i];
            out[i] = __float2bfloat16(xn);
#pragma unroll
            for (int c = 0; c < groups; ++c)
                sums[c] += xn * __bfloat162float(inject_weights[c * width + i]);
        }
        __shared__ float inject_warps[groups][warps];
        const int lane = threadIdx.x % warp;
        const int w = threadIdx.x / warp;
#pragma unroll
        for (int c = 0; c < groups; ++c)
        {
            const float part = warp_reduce_sum<warp>(sums[c]);
            if (lane == 0) inject_warps[c][w] = part;
        }
        __syncthreads();
        if (w < groups)
        {
            const float part = warp_reduce_sum<warp>(lane < warps ? inject_warps[w][lane] : 0.0f);
            if (lane == 0) inject_parts[(row * groups + group) * groups + w] = part;
        }
    }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    namespace wmma = nvcuda::wmma;
    using TileA = wmma::fragment<wmma::matrix_a, tile, tile, tile, Bf16, wmma::row_major>;
    using TileB = wmma::fragment<wmma::matrix_b, tile, tile, tile, Bf16, wmma::col_major>;
    using TileOut = wmma::fragment<wmma::accumulator, tile, tile, tile, float>;

    template <bool Async>
    __device__ __forceinline__ void copy_bf16_vector(Bf16* dst, const Bf16* src)
    {
        if constexpr (Async)
        {
            const auto shared = static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(shared), "l"(src) : "memory");
        }
        else
            *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(src);
    }

    __device__ __forceinline__ void hc_commit_tile()
    {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    template <int Remaining>
    __device__ __forceinline__ void hc_wait_tile()
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(Remaining) : "memory");
    }

    // Both operands are held as contiguous reduction vectors in shared memory. The physically row-major weight
    // matrix is the column-major right operand of the product [16 tokens, K] by [K, 16 output columns].
    template <int Chunk, int Stride>
    __device__ __forceinline__ void hc_mma(TileOut& out, const Bf16* x, const Bf16* weights)
    {
#pragma unroll
        for (int k = 0; k < Chunk; k += tile)
        {
            TileA a;
            TileB b;
            wmma::load_matrix_sync(a, x + k, Stride);
            wmma::load_matrix_sync(b, weights + k, Stride);
            wmma::mma_sync(out, a, b, out);
        }
    }

    constexpr int up_stride = up_chunk + tile;
    constexpr int up_tile_values = (max_rows + groups * cols_per_cta) * up_stride;

    template <bool Async>
    __device__ __forceinline__ void load_up_tile(Bf16* storage, const Bf16* lo, const Bf16* weights, int n, int k)
    {
        constexpr int vectors_per_row = up_chunk / vec;
        Bf16* tile_w = storage + max_rows * up_stride;
        for (int v = threadIdx.x; v < max_rows * vectors_per_row; v += threads)
        {
            const int row = v / vectors_per_row;
            const int col = v % vectors_per_row * vec;
            copy_bf16_vector<Async>(storage + row * up_stride + col, lo + row * rank + k + col);
        }
        for (int v = threadIdx.x; v < groups * cols_per_cta * vectors_per_row; v += threads)
        {
            const int col = v / vectors_per_row;
            const int out = (col / cols_per_cta) * hidden + n + col % cols_per_cta;
            const int j = v % vectors_per_row * vec;
            copy_bf16_vector<Async>(tile_w + col * up_stride + j, weights + out * rank + k + j);
        }
        if constexpr (Async) hc_commit_tile();
    }
#endif

    // CTA [16 rows, 32 rank columns, 256 reduction elements]. Four warps split K inside the CTA for each
    // group of 16 columns. Separate CTAs split the full 8192-element reduction across the device.
    template <bool Async>
    __global__ void hc_down_split(const Bf16* norm, const Bf16* weights, float* partials)
    {
#if __CUDA_ARCH__ >= 800
        constexpr int stride = down_chunk + tile;
        constexpr int warp_chunk = down_chunk / (warps / 2);
        constexpr int vectors_per_row = down_chunk / vec;
        __shared__ __align__(32) Bf16 tile_x[max_rows * stride], tile_w[cols_per_cta * stride];
        __shared__ __align__(32) float tile_out[warps * tile * tile];
        const int n = blockIdx.x * cols_per_cta;
        const int k = blockIdx.y * down_chunk;
        for (int v = threadIdx.x; v < max_rows * vectors_per_row; v += threads)
        {
            const int row = v / vectors_per_row;
            const int col = v % vectors_per_row * vec;
            copy_bf16_vector<Async>(tile_x + row * stride + col, norm + row * width + k + col);
        }
        for (int v = threadIdx.x; v < cols_per_cta * vectors_per_row; v += threads)
        {
            const int col = v / vectors_per_row;
            const int j = v % vectors_per_row * vec;
            copy_bf16_vector<Async>(tile_w + col * stride + j, weights + (n + col) * width + k + j);
        }
        if constexpr (Async)
        {
            hc_commit_tile();
            hc_wait_tile<0>();
        }
        __syncthreads();
        const int w = threadIdx.x / warp;
        const int sub_n = (w % 2) * tile;
        const int sub_k = (w / 2) * warp_chunk;
        TileOut acc;
        wmma::fill_fragment(acc, 0.0f);
        hc_mma<warp_chunk, stride>(acc, tile_x + sub_k, tile_w + sub_n * stride + sub_k);
        wmma::store_matrix_sync(tile_out + w * tile * tile, acc, tile, wmma::mem_row_major);
        __syncthreads();
        for (int i = threadIdx.x; i < max_rows * cols_per_cta; i += threads)
        {
            const int row = i / cols_per_cta;
            const int col = i % cols_per_cta;
            const int j = (col / tile) * tile * tile + row * tile + col % tile;
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < warps / 2; ++s) sum += tile_out[j + s * 2 * tile * tile];
            partials[(blockIdx.y * max_rows + row) * rank + n + col] = sum;
        }
#endif
    }

    __global__ void hc_reduce_and_activate(const float* partials, const float* inject_parts, Bf16* lo, float* inject, int rows)
    {
        const int row = blockIdx.x;
        const int j = threadIdx.x;
        if (row >= rows)
        {
            lo[row * rank + j] = __float2bfloat16(0.0f);
            return;
        }
        float x = 0.0f;
#pragma unroll
        for (int s = 0; s < down_splits; ++s) x += partials[(s * max_rows + row) * rank + j];
        x *= 1.0f / groups;
        lo[row * rank + j] = __float2bfloat16(x / (1.0f + __expf(-x)));
        if (j < groups)
        {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < groups; ++c) sum += inject_parts[(row * groups + c) * groups + j];
            inject[row * groups + j] = sum;
        }
    }

    // Keep the same 32 hidden columns from all four streams in one CTA, so the four sigmoid-weighted
    // products are consumed by the mean epilogue instead of materializing [8192, rows] gates.
    template <bool Async>
    __global__ void hc_up_gate_mean(const Bf16* lo, const Bf16* weights, const Bf16* norm, float* mixed, int rows)
    {
#if __CUDA_ARCH__ >= 800
        // The async variant prefetches the next rank slice while Tensor Cores consume the current
        // one. Reuse the staging storage for the epilogue to keep the static allocation below 48 KiB.
        __shared__ __align__(32) Bf16 tiles[(Async ? 2 : 1) * up_tile_values];
        __shared__ __align__(32) float separate_out[Async ? 1 : warps * tile * tile];
        float* tile_out = Async ? reinterpret_cast<float*>(tiles) : separate_out;
        const int n = blockIdx.x * cols_per_cta;
        const int w = threadIdx.x / warp;
        TileOut acc;
        wmma::fill_fragment(acc, 0.0f);
        if constexpr (Async) load_up_tile<true>(tiles, lo, weights, n, 0);
#pragma unroll
        for (int k = 0; k < rank; k += up_chunk)
        {
            Bf16* current = tiles;
            if constexpr (Async)
            {
                const int stage = (k / up_chunk) % 2;
                current += stage * up_tile_values;
                if (k + up_chunk < rank)
                {
                    load_up_tile<true>(tiles + (1 - stage) * up_tile_values, lo, weights, n, k + up_chunk);
                    hc_wait_tile<1>();
                }
                else
                    hc_wait_tile<0>();
            }
            else
                load_up_tile<false>(current, lo, weights, n, k);
            __syncthreads();
            hc_mma<up_chunk, up_stride>(acc, current, current + (max_rows + w * tile) * up_stride);
            __syncthreads();
        }
        wmma::store_matrix_sync(tile_out + w * tile * tile, acc, tile, wmma::mem_row_major);
        __syncthreads();
        for (int i = threadIdx.x; i < rows * cols_per_cta; i += threads)
        {
            const int row = i / cols_per_cta;
            const int col = i % cols_per_cta;
            const int j = (col / tile) * tile * tile + row * tile + col % tile;
            float sum = 0.0f;
#pragma unroll
            for (int g = 0; g < groups; ++g)
            {
                const float gate = tile_out[j + g * 2 * tile * tile];
                const float xn = __bfloat162float(norm[row * width + g * hidden + n + col]);
                sum += xn / (1.0f + __expf(-gate));
            }
            mixed[row * hidden + n + col] = sum * (1.0f / groups);
        }
#endif
    }
}

bool tsg_hc_read::supported(ggml_backend_t backend)
{
    if (!ggml_backend_is_cuda(backend)) return false;
    const auto* ctx = static_cast<const ggml_backend_cuda_context*>(backend->context);
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_RUBIN
        && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

bool tsg_hc_read::thin_q6_up_supported(ggml_backend_t backend)
{
    if (!supported(backend)) return false;
    const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
    return ggml_cuda_info().devices[context->device].cc == GGML_CUDA_CC_BLACKWELL;
}

int tsg_hc_read::thin_q6_up_floats(int tokens)
{
    constexpr int bytes = thin_q6_padded_rank / QK8_1 * sizeof(block_q8_1);
    static_assert(bytes % sizeof(float) == 0);
    return tokens * (width + bytes / sizeof(float));
}

void tsg_hc_read::compute(ggml_tensor* dst, ggml_backend_t backend)
{
    ggml_custom_op_params params;
    std::memcpy(&params, dst->op_params, sizeof(params));
    const auto* d = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    auto* ctx = static_cast<ggml_backend_cuda_context*>(backend->context);
    const int rows = d->i0;
    CUDA_CHECK(tsg_cuda_set_device(ctx->device));
    const cudaStream_t stream = ctx->stream(ctx->device, 0);
    float* buffer = static_cast<float*>(dst->data);
    const auto f32 = [](const ggml_tensor* t) { return static_cast<const float*>(t->data); };
    const auto bf16 = [](const ggml_tensor* t) { return static_cast<const Bf16*>(t->data); };
    if (d->kind == thin_q6_up_kind)
    {
        const auto* input = dst->src[0];
        const int tokens = static_cast<int>(input->ne[1]);
        auto* quantized = reinterpret_cast<block_q8_1*>(buffer + width * tokens);
        if (d->i1 != 0)
            hc_thin_q6_prepare<<<1, rank, 0, stream>>>(f32(input), quantized);
        else
            quantize_row_q8_1_cuda(f32(input), GGML_TYPE_F32, quantized, rank,
                input->nb[1] / sizeof(float), input->nb[2] / sizeof(float), input->nb[3] / sizeof(float),
                thin_q6_padded_rank, tokens, 1, 1, stream);
        const auto* weights = static_cast<const block_q6_K*>(dst->src[1]->data);
        constexpr int blocks = width / thin_q6_rows_per_block;
        const dim3 threads(warp, thin_q6_warps);
        if (tokens == 1) hc_thin_q6_up<<<blocks, threads, 0, stream>>>(weights, quantized, buffer);
        else if (tokens == 2) hc_thin_q6_up_batched<2><<<blocks, threads, 0, stream>>>(weights, quantized, buffer);
        else hc_thin_q6_up_batched<4><<<blocks, threads, 0, stream>>>(weights, quantized, buffer);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (d->kind == prefill_norm_kind)
    {
        static const bool row_order = [] {
            const char* option = std::getenv("TS_GGML_CUDA_HC_PREFILL_ROW_ORDER");
            return option == nullptr || std::strcmp(option, "0") != 0;
        }();
        const auto residual = reinterpret_cast<const float4*>(f32(dst->src[0]));
        const auto block = reinterpret_cast<const float4*>(f32(dst->src[1]));
        const auto gamma = reinterpret_cast<const float4*>(f32(dst->src[3]));
        const auto streams = reinterpret_cast<float4*>(buffer);
        const auto normalized = reinterpret_cast<float4*>(buffer + rows * width);
        // At wide prompt sizes, adjacent CTAs can reuse the same block output from L2.
        if (row_order && rows >= 2048)
            hc_prefill_scatter_norm<true><<<rows * groups, prefill_norm_threads, 0, stream>>>(
                residual, block, f32(dst->src[2]), gamma, streams, normalized, d->f0);
        else
            hc_prefill_scatter_norm<false><<<dim3(rows, groups), prefill_norm_threads, 0, stream>>>(
                residual, block, f32(dst->src[2]), gamma, streams, normalized, d->f0);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (d->kind == up_gemv_kind)
    {
        hc_up_gemv_mix<<<hidden, up_gemv_threads, 0, stream>>>(f32(dst->src[0]),
            reinterpret_cast<const float2*>(dst->src[2]->data),
            reinterpret_cast<const nv_bfloat162*>(dst->src[1]->data), buffer);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (d->kind == scatter_kind)
    {
        hc_norm_and_inject<true><<<dim3(max_rows, groups), threads, 0, stream>>>(f32(dst->src[0]), f32(dst->src[3]),
            bf16(dst->src[4]), reinterpret_cast<Bf16*>(buffer + scatter_norm_offset), buffer + scatter_inject_part_offset,
            rows, d->f0, f32(dst->src[1]), f32(dst->src[2]), buffer);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const Bf16* norm;
    const float* inject_parts;
    if (dst->src[5] != nullptr)
    {
        const auto* scattered = f32(dst->src[5]);
        norm = reinterpret_cast<const Bf16*>(scattered + scatter_norm_offset);
        inject_parts = scattered + scatter_inject_part_offset;
    }
    else
    {
        auto* norm_out = reinterpret_cast<Bf16*>(buffer + norm_offset);
        auto* inject_out = buffer + inject_part_offset;
        hc_norm_and_inject<false><<<dim3(max_rows, groups), threads, 0, stream>>>(f32(dst->src[0]), f32(dst->src[1]),
            bf16(dst->src[3]), norm_out, inject_out, rows, d->f0, nullptr, nullptr, nullptr);
        norm = norm_out;
        inject_parts = inject_out;
    }
    auto* lo = reinterpret_cast<Bf16*>(buffer + lo_offset);
    static const bool async_tiles = [] {
        const char* opt = std::getenv("TS_GGML_CUDA_HC_ASYNC_TILES");
        if (opt == nullptr) opt = std::getenv("TS_Q4E_CUDA_HC_ASYNC_TILES");
        return opt != nullptr && std::strcmp(opt, "1") == 0;
    }();
    const dim3 down_grid(rank / cols_per_cta, down_splits);
    if (async_tiles)
        hc_down_split<true><<<down_grid, threads, 0, stream>>>(norm, bf16(dst->src[2]), buffer + down_offset);
    else
        hc_down_split<false><<<down_grid, threads, 0, stream>>>(norm, bf16(dst->src[2]), buffer + down_offset);
    hc_reduce_and_activate<<<max_rows, rank, 0, stream>>>(buffer + down_offset, inject_parts, lo, buffer + inject_offset, rows);
    if (async_tiles)
        hc_up_gate_mean<true><<<hidden / cols_per_cta, threads, 0, stream>>>(lo, bf16(dst->src[4]), norm, buffer, rows);
    else
        hc_up_gate_mean<false><<<hidden / cols_per_cta, threads, 0, stream>>>(lo, bf16(dst->src[4]), norm, buffer, rows);
    CUDA_CHECK(cudaGetLastError());
}
