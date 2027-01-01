// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#include "tsg_cuda_q6_greedy_screen.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "tsg_cuda_device.cuh"
#include "tsg_cuda_vec_dot.cuh"

#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <math_constants.h>

namespace
{
    constexpr int hidden = TSG_CUDA_Q6_GREEDY_HIDDEN;
    constexpr int vocab = TSG_CUDA_Q6_GREEDY_VOCAB;
    constexpr int blocks_per_row = hidden / QK_K;
    constexpr int threads = 256;
    constexpr int reduction_blocks = 256;
    constexpr int rescore_blocks = 4096;
    constexpr int candidate_limit = 16384;
    constexpr std::size_t weight_blocks = std::size_t(vocab) * blocks_per_row;
    constexpr std::size_t bits_bytes = weight_blocks * 96;
    constexpr std::size_t scales_bytes = weight_blocks * 16;
    constexpr std::size_t delta_bytes = weight_blocks * sizeof(half);
    constexpr std::size_t scales_offset = bits_bytes;
    constexpr std::size_t delta_offset = scales_offset + scales_bytes;
    constexpr std::size_t bounds_offset = delta_offset + delta_bytes;
    constexpr std::size_t packed_bytes = bounds_offset + std::size_t(vocab) * sizeof(float);
    using Q6 = tsg_cuda_vec_dot::dot<GGML_TYPE_Q6_K>;
    constexpr int lanes_per_q6 = QI6_K / Q6::vdr;
    static_assert(sizeof(block_q6_K) == 210 && packed_bytes == 227461120);
    static_assert(lanes_per_q6 * blocks_per_row == 4 * WARP_SIZE);

    struct Candidate
    {
        uint32_t key;
        int32_t id;
    };

    struct InputNorm
    {
        float value;
        bool finite;
    };

    struct Scratch
    {
        int32_t result;
        int32_t count;
        Candidate seed;
        float seed_value;
        InputNorm norm;
        block_q8_1 quant[hidden / QK8_1];
        float scores[vocab];
        float upper[vocab];
        int32_t candidates[candidate_limit];
        Candidate partial[reduction_blocks];
    };
    static_assert(offsetof(Scratch, result) == 0 && sizeof(Scratch) % sizeof(int32_t) == 0);

    __device__ Candidate key_for(float value, int id)
    {
        uint32_t bits = __float_as_uint(value);
        const uint32_t magnitude = bits & 0x7fffffffu;
        // The sampler's first maximum keeps a leading NaN and ignores later ones. Signed zeros tie.
        if (magnitude > 0x7f800000u) bits = id == 0 ? 0x7f800000u : 0xff800000u;
        if (magnitude == 0) bits = 0;
        return {(bits >> 31) != 0 ? ~bits : (bits ^ 0x80000000u), id};
    }

    __device__ Candidate best_of(Candidate a, Candidate b)
    {
        return b.key > a.key || (b.key == a.key && b.id < a.id) ? b : a;
    }

    template<bool Last, bool Survivors>
    __global__ void pick(Scratch* scratch)
    {
        __shared__ Candidate partial[threads];
        const int lane = threadIdx.x;
        const bool sparse = Survivors && scratch->count <= candidate_limit;
        const int rows = Last ? reduction_blocks : sparse ? scratch->count : vocab;
        const int prior_work = gridDim.x * threads;
        Candidate best{0, INT_MAX};
        for (int i = blockIdx.x * threads + lane; i < rows; i += prior_work)
        {
            const Candidate candidate = Last ? scratch->partial[i] :
                key_for(scratch->scores[i], sparse ? scratch->candidates[i] : i);
            best = best_of(best, candidate);
        }
        partial[lane] = best;
        __syncthreads();
        for (int offset = threads / 2; offset > 0; offset /= 2)
        {
            if (lane < offset) partial[lane] = best_of(partial[lane], partial[lane + offset]);
            __syncthreads();
        }
        if (lane == 0)
        {
            if constexpr (!Last) scratch->partial[blockIdx.x] = partial[0];
            else if constexpr (Survivors) scratch->result = partial[0].id;
            else scratch->seed = partial[0];
        }
    }

    __global__ void input_norm(const float* input, Scratch* scratch)
    {
        __shared__ float sums[threads];
        __shared__ int nonfinite[threads];
        float sum = 0.0f;
        int bad = 0;
        for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        {
            const block_q8_1& block = scratch->quant[i / QK8_1];
            const float value = __low2float(block.ds) * block.qs[i % QK8_1];
            bad |= !isfinite(input[i]) || !isfinite(value);
            sum = __fmaf_ru(value, value, sum);
        }
        sums[threadIdx.x] = sum;
        nonfinite[threadIdx.x] = bad;
        __syncthreads();
        for (int offset = threads / 2; offset > 0; offset /= 2)
        {
            if (threadIdx.x < offset)
            {
                sums[threadIdx.x] = __fadd_ru(sums[threadIdx.x], sums[threadIdx.x + offset]);
                nonfinite[threadIdx.x] |= nonfinite[threadIdx.x + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) scratch->norm = {__fsqrt_ru(sums[0]), nonfinite[0] == 0};
    }

    __device__ __forceinline__ unsigned spread_low_nibble(unsigned bits)
    {
        // Move the four low bits into four bytes for the signed dp4a operands.
        return ((bits & 15u) * 0x00204081u) & 0x01010101u;
    }

    __device__ __forceinline__ int midpoint_codes(unsigned low, unsigned middle, unsigned high)
    {
        const unsigned lanes = (spread_low_nibble(low) << 4) |
            (spread_low_nibble(middle) << 5) | (spread_low_nibble(high) << 6);
        return __vsub4(lanes, 0x39393939u); // Twice the signed midpoint of each eight-code bucket.
    }

    __global__ void screen(const uint8_t* bits, const int8_t* scales, const half* deltas,
                           const float* bounds, Scratch* scratch)
    {
        const int lane = threadIdx.x % WARP_SIZE;
        const int row = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
        if (row >= vocab) return;
        float sum = 0.0f;
        if (scratch->norm.finite)
        {
            for (int block = 0; block < blocks_per_row; block++)
            {
                const std::size_t at = std::size_t(row) * blocks_per_row + block;
                const uint8_t* plane = bits + 96 * at;
                const unsigned low = plane[lane], middle = plane[lane + 32], high = plane[lane + 64];
                const int first = midpoint_codes(low, middle, high);
                const int second = midpoint_codes(low >> 4, middle >> 4, high >> 4);
                const auto& x = scratch->quant[block * (QK_K / QK8_1) + lane / 4];
                const auto* activation = reinterpret_cast<const int*>(x.qs) + 2 * (lane % 4);
                const int dot = __dp4a(second, activation[1], __dp4a(first, activation[0], 0));
                const float dequant = __half2float(deltas[at]) * (0.5f * __low2float(x.ds));
                sum = fmaf(dequant, static_cast<float>(dot * scales[16 * at + lane / 2]), sum);
            }
            sum = warp_reduce_sum<WARP_SIZE>(sum);
        }
        if (lane == 0)
        {
            scratch->scores[row] = sum;
            scratch->upper[row] = scratch->norm.finite ?
                __fadd_ru(sum, __fmul_ru(scratch->norm.value, bounds[row])) : CUDART_INF_F;
        }
    }

    template<bool Seed>
    __global__ void exact_scores(const block_q6_K* weights, Scratch* scratch)
    {
        __shared__ float partial[3][WARP_SIZE];
        const int lane = threadIdx.x % WARP_SIZE;
        const int warp = threadIdx.x / WARP_SIZE;
        const bool sparse = !Seed && scratch->count <= candidate_limit;
        const int rows = Seed ? 1 : sparse ? scratch->count : vocab;
        const int block = threadIdx.x / lanes_per_q6;
        const int kqs = (threadIdx.x % lanes_per_q6) * Q6::vdr;
        for (int i = blockIdx.x; i < rows; i += gridDim.x)
        {
            const int row = Seed ? scratch->seed.id : sparse ? scratch->candidates[i] : i;
            const block_q6_K* weight = weights + std::size_t(row) * blocks_per_row;
            const block_q8_1* x = scratch->quant + block * (QK_K / QK8_1);
            // One original Q6 MMVQ partial per thread, then its ordered cross-warp and butterfly sums.
            float sum = __fadd_rn(0.0f, Q6::f(weight, x, block, kqs));
            if (warp > 0) partial[warp - 1][lane] = sum;
            __syncthreads();
            if (warp == 0)
            {
                for (int other = 0; other < 3; other++) sum = __fadd_rn(sum, partial[other][lane]);
                sum = warp_reduce_sum<WARP_SIZE>(sum);
                if (lane == 0)
                {
                    if constexpr (Seed) scratch->seed_value = sum;
                    else scratch->scores[i] = sum;
                }
            }
            if constexpr (!Seed) __syncthreads();
        }
    }

    __global__ void collect(Scratch* scratch)
    {
        const int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (!scratch->norm.finite || !isfinite(scratch->seed_value))
        {
            if (row == 0) scratch->count = vocab;
            return;
        }
        const bool keep = row < vocab && (row == scratch->seed.id || !(scratch->upper[row] < scratch->seed_value));
        const unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (!keep) return;
        const int lane = threadIdx.x % WARP_SIZE;
        const int first = __ffs(mask) - 1;
        int start = lane == first ? atomicAdd(&scratch->count, __popc(mask)) : 0;
        start = __shfl_sync(mask, start, first);
        const int index = start + __popc(mask & ((1u << lane) - 1));
        // Overflow selects the full scorer, so this compact list needs a fixed allocation for graph replay.
        if (index < candidate_limit) scratch->candidates[index] = row;
    }

    int raw_code(const block_q6_K& block, int i)
    {
        const int half_block = i / 128;
        const int group = (i % 128) / 32;
        const int lane = i % 32;
        const int low = (block.ql[half_block * 64 + group % 2 * 32 + lane] >> (4 * (group / 2))) & 15;
        const int high = (block.qh[half_block * 32 + lane] >> (2 * group)) & 3;
        return low + 16 * high;
    }
}

std::size_t tsg_cuda_q6_greedy_screen_bytes()
{
    return packed_bytes;
}

bool tsg_cuda_q6_greedy_screen_pack(const void* raw, std::size_t raw_bytes, void* packed, std::size_t bytes)
{
    if (raw == nullptr || packed == nullptr || raw_bytes != weight_blocks * sizeof(block_q6_K) || bytes != packed_bytes ||
        reinterpret_cast<std::uintptr_t>(raw) % alignof(block_q6_K) != 0)
        return false;
    const auto* weights = static_cast<const block_q6_K*>(raw);
    auto* bits = static_cast<uint8_t*>(packed);
    constexpr double unit = 0x1p-24;
    // Each dot path has fewer than 64 single-precision rounding steps after its exact integer products.
    constexpr double gamma = 64 * unit / (1 - 64 * unit);
    std::memset(bits, 0, bits_bytes);
    for (int row = 0; row < vocab; row++)
    {
        double full_norm2 = 0, screen_norm2 = 0, error_norm2 = 0;
        for (int k = 0; k < blocks_per_row; k++)
        {
            const std::size_t at = std::size_t(row) * blocks_per_row + k;
            const auto& block = weights[at];
            const float delta = __half2float(block.d);
            if (!std::isfinite(delta)) return false;
            std::memcpy(bits + scales_offset + 16 * at, block.scales, 16);
            std::memcpy(bits + delta_offset + sizeof(half) * at, &block.d, sizeof(half));
            for (int i = 0; i < QK_K; i++)
            {
                const int code = raw_code(block, i);
                const int top = code >> 3;
                for (int bit = 0; bit < 3; bit++)
                    bits[96 * at + 32 * bit + i / 8] |= ((top >> bit) & 1) << (i % 8);
                const double scale = static_cast<double>(delta) * block.scales[i / 16];
                const double full = scale * (code - 32);
                const double approximate = scale * (8 * top - 28.5);
                const double difference = full - approximate;
                full_norm2 += full * full;
                screen_norm2 += approximate * approximate;
                error_norm2 += difference * difference;
            }
        }
        const double bound = std::sqrt(error_norm2) + gamma * (std::sqrt(full_norm2) + std::sqrt(screen_norm2));
        const float rounded = std::nextafter(static_cast<float>(bound), std::numeric_limits<float>::infinity());
        std::memcpy(bits + bounds_offset + sizeof(float) * row, &rounded, sizeof(float));
    }
    return true;
}

std::int64_t tsg_cuda_q6_greedy_screen_slots()
{
    return sizeof(Scratch) / sizeof(int32_t);
}

bool tsg_cuda_q6_greedy_screen_supported(ggml_backend_t backend)
{
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || ggml_cuda_info().device_count != 1) return false;
    const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
    const int cc = ggml_cuda_info().devices[context->device].cc;
    return cc == GGML_CUDA_CC_BLACKWELL && ggml_cuda_should_use_mmvq(GGML_TYPE_Q6_K, cc, 1);
}

bool tsg_cuda_q6_greedy_screen_supported(ggml_backend_t backend, const ggml_tensor* weights, const ggml_tensor* input)
{
    return tsg_cuda_q6_greedy_screen_supported(backend) &&
        !ggml_cuda_should_use_mmq_few(weights, input, nullptr, tsg_cuda_product_without_precision_request(), GGML_CUDA_CC_BLACKWELL);
}

void tsg_cuda_q6_greedy_screen_compute(ggml_tensor* dst, ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    const auto* weights = static_cast<const block_q6_K*>(dst->src[0]->data);
    const auto* input = static_cast<const float*>(dst->src[1]->data);
    const auto* packed = static_cast<const uint8_t*>(dst->src[2]->data);
    auto* scratch = static_cast<Scratch*>(dst->data);

    quantize_row_q8_1_cuda(input, GGML_TYPE_F32, scratch->quant, hidden, hidden, hidden, hidden, hidden, 1, 1, 1, stream);
    input_norm<<<1, threads, 0, stream>>>(input, scratch);
    screen<<<(vocab + 3) / 4, 128, 0, stream>>>(packed, reinterpret_cast<const int8_t*>(packed + scales_offset),
        reinterpret_cast<const half*>(packed + delta_offset), reinterpret_cast<const float*>(packed + bounds_offset), scratch);
    pick<false, false><<<reduction_blocks, threads, 0, stream>>>(scratch);
    pick<true, false><<<1, threads, 0, stream>>>(scratch);
    exact_scores<true><<<1, 128, 0, stream>>>(weights, scratch);
    CUDA_CHECK(cudaMemsetAsync(&scratch->count, 0, sizeof(scratch->count), stream));
    collect<<<(vocab + threads - 1) / threads, threads, 0, stream>>>(scratch);
    exact_scores<false><<<rescore_blocks, 128, 0, stream>>>(weights, scratch);
    pick<false, true><<<reduction_blocks, threads, 0, stream>>>(scratch);
    pick<true, true><<<1, threads, 0, stream>>>(scratch);
    CUDA_CHECK(cudaGetLastError());
}
