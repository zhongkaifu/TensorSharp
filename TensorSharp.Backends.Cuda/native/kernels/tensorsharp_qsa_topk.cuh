// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#pragma once

#include <cub/block/block_radix_sort.cuh>
#include <climits>
#include <cstdint>

namespace tsg_qsa_topk
{
    constexpr int threads = 512;
    constexpr int width = 512;
    constexpr int candidate_capacity = 4096;
    constexpr int bins = 256;
    constexpr int replicas = 4;
    constexpr int warp_size = 32;
    constexpr int warps = threads / warp_size;
    constexpr int cells_per_pool = 4;

    using SortColumns = cub::BlockRadixSort<int, threads, 1>;

    struct Candidate
    {
        uint32_t key;
        int column;
    };

    struct Workspace
    {
        union
        {
            Candidate candidates[candidate_capacity];
            SortColumns::TempStorage sort;
        };
        int histogram[replicas][bins];
        int winners[width];
        uint32_t minimum[warps];
        uint32_t maximum[warps];
        int output_count;
        int staged_count;
        int bucket;
        int rank;
        int population;
        int digit;
        int next_rank;
        uint32_t prefix;
        uint32_t mask;
        int shift;
        uint32_t tie_prefix;
        uint32_t tie_mask;
        uint32_t tie_limit;
    };

    // Both signs of zero are one order key (they tie, the lower column first, as the IR's TopK and ggml_cuda's wide top-k
    // have them). ggml ranks the raw row (RankRaw: every block, as its TopK before TopKMask); direct CUDA only visible blocks.
    template <bool RankRaw>
    __device__ __forceinline__ uint32_t ordered(float score)
    {
        const uint32_t bits = score == 0.0f ? 0u : __float_as_uint(score);
        return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    }

    // A monotone coarse partition that spends its bins on typical attention
    // scores, including signed zero and extreme exponents. The exact FP32 key
    // is kept for every refinement, including overfull bins.
    __device__ __forceinline__ int bucket(uint32_t key)
    {
        const bool positive = (key >> 31) != 0;
        const uint32_t magnitude = (positive ? key : ~key) & 0x7fffffffu;
        const int exponent_and_fraction = static_cast<int>(magnitude >> 21);
        const int bin = max(0, min(127, exponent_and_fraction - 448));
        return positive ? 128 + bin : 127 - bin;
    }

    template <bool RankRaw>
    __device__ __forceinline__ bool keep_ranked(int column, uint32_t key, int complete)
    {
        if constexpr (RankRaw)
            return column < complete && key > 0x007fffffu && key <= 0xff800000u;
        return true; // Direct CUDA has already restricted the ranked interval.
    }

    __device__ __forceinline__ void count_digit(Workspace& work, int digit, bool include)
    {
        const unsigned mask = __ballot_sync(0xffffffffu, include);
        if (include)
        {
            const unsigned peers = __match_any_sync(mask, digit);
            const int lane = threadIdx.x % warp_size;
            if (lane == __ffs(peers) - 1)
                atomicAdd(&work.histogram[(threadIdx.x / warp_size) % replicas][digit], __popc(peers));
        }
    }

    __device__ __forceinline__ int reserve(int* count, bool include)
    {
        const unsigned mask = __ballot_sync(0xffffffffu, include);
        if (mask == 0) return 0;
        const int lane = threadIdx.x % warp_size;
        const int leader = __ffs(mask) - 1;
        int start = 0;
        if (lane == leader) start = atomicAdd(count, __popc(mask));
        start = __shfl_sync(0xffffffffu, start, leader);
        return start + __popc(mask & ((uint32_t{1} << lane) - 1));
    }

    __device__ __forceinline__ void clear_histogram(Workspace& work)
    {
        for (int i = threadIdx.x; i < replicas * bins; i += threads)
            work.histogram[i / bins][i % bins] = 0;
        __syncthreads();
    }

    template <bool Ascending>
    __device__ __forceinline__ int select_digit(Workspace& work)
    {
        // Store a descending or ascending inclusive scan in lane order, so
        // exactly one thread owns the digit that contains the current rank.
        const int tid = threadIdx.x;
        const int lane = tid % warp_size;
        int previous = 0, count = 0;
        __syncthreads();
        if (tid < bins)
        {
            const int digit = Ascending ? tid : bins - 1 - tid;
#pragma unroll
            for (int r = 0; r < replicas; ++r) count += work.histogram[r][digit];
            int cumulative = count;
#pragma unroll
            for (int offset = 1; offset < warp_size; offset *= 2)
            {
                const int left = __shfl_up_sync(0xffffffffu, cumulative, offset);
                if (lane >= offset) cumulative += left;
            }
            previous = cumulative - count;
            if (lane == warp_size - 1) work.minimum[tid / warp_size] = cumulative;
        }
        __syncthreads();
        if (tid < bins)
        {
            for (int w = 0; w < tid / warp_size; ++w) previous += work.minimum[w];
            if (previous < work.rank && previous + count >= work.rank)
            {
                // Readers must compare against the same rank before the
                // winner modifies it for the next digit.
                work.digit = Ascending ? tid : bins - 1 - tid;
                work.population = count;
                work.next_rank = work.rank - previous;
            }
        }
        __syncthreads();
        if (tid == 0) work.rank = work.next_rank;
        __syncthreads();
        const int digit = work.digit;
        __syncthreads();
        return digit;
    }

    __device__ __forceinline__ void begin_refinement(Workspace& work, uint32_t minimum, uint32_t maximum)
    {
        const int lane = threadIdx.x % warp_size, warp = threadIdx.x / warp_size;
#pragma unroll
        for (int offset = warp_size / 2; offset != 0; offset /= 2)
        {
            minimum = min(minimum, __shfl_down_sync(0xffffffffu, minimum, offset));
            maximum = max(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
        }
        if (lane == 0)
        {
            work.minimum[warp] = minimum;
            work.maximum[warp] = maximum;
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            for (int w = 1; w < warps; ++w)
            {
                minimum = min(minimum, work.minimum[w]);
                maximum = max(maximum, work.maximum[w]);
            }
            const uint32_t differing_bits = minimum ^ maximum;
            work.shift = differing_bits == 0 ? -8 : (31 - __clz(differing_bits)) & ~7;
            work.mask = work.shift == 24 ? 0u : 0xffffffffu << (work.shift + 8);
            work.prefix = minimum & work.mask;
        }
        __syncthreads();
    }

    template <bool RankRaw, bool Staged, bool Tie>
    __device__ __forceinline__ void refine(Workspace& work, const float* scores, int length)
    {
        const int starting_shift = Tie ? (31 - __clz(static_cast<uint32_t>(length - 1))) & ~7 : work.shift;
        if (Tie && threadIdx.x == 0)
        {
            work.tie_prefix = 0;
            // Every column has zero bits above the first active digit. Keep
            // them fixed when deriving the inclusive upper column bound.
            work.tie_mask = starting_shift == 24 ? 0u : 0xffffffffu << (starting_shift + 8);
            work.tie_limit = 0xffffffffu;
        }
        if (Tie) __syncthreads();
        for (int shift = starting_shift; shift >= 0 && work.rank != work.population; shift -= 8)
        {
            clear_histogram(work);
            const uint32_t prefix = work.prefix, mask = work.mask;
            const uint32_t tie_prefix = Tie ? work.tie_prefix : 0;
            const uint32_t tie_mask = Tie ? work.tie_mask : 0;
            const int size = Staged ? work.staged_count : length;
            for (int base = 0; base < size; base += threads)
            {
                const int i = base + threadIdx.x;
                Candidate value{};
                if (i < size)
                    value = Staged ? work.candidates[i] : Candidate{ordered<RankRaw>(scores[i]), i};
                const bool include = i < size && (Staged || bucket(value.key) == work.bucket) &&
                    (Tie ? value.key == prefix && (static_cast<uint32_t>(value.column) & tie_mask) == tie_prefix
                         : (value.key & mask) == prefix);
                const uint32_t key = Tie ? static_cast<uint32_t>(value.column) : value.key;
                count_digit(work, (key >> shift) & 255u, include);
            }
            const uint32_t digit = select_digit<Tie>(work);
            if (threadIdx.x == 0)
            {
                if (Tie)
                {
                    work.tie_prefix |= digit << shift;
                    work.tie_mask |= 255u << shift;
                    work.tie_limit = work.tie_prefix | ~work.tie_mask;
                }
                else
                {
                    work.prefix |= digit << shift;
                    work.mask |= 255u << shift;
                }
            }
            __syncthreads();
        }
    }

    // Select up to 512 four-cell QSA blocks, keeping lower columns at the
    // boundary. Each backend retains its ordering and visibility policy.
    template <bool RankRaw, typename Positions>
    __device__ __forceinline__ void select512_impl(const float* scores, const Positions* positions, int32_t* cells,
        int32_t* counts, int pools, int window, int cell_stride)
    {
        __shared__ Workspace work;
        const int row = blockIdx.x, tid = threadIdx.x;
        const int64_t position = positions[row];
        if (position < 0 || position >= window)
        {
            if (tid == 0) counts[row] = 0;
            return;
        }

        const int complete = static_cast<int>(position + 1) / cells_per_pool;
        const int tail = static_cast<int>(position + 1) % cells_per_pool;
        int32_t* out = cells + static_cast<int64_t>(row) * cell_stride;
        if constexpr (!RankRaw)
        {
            if (complete <= width)
            {
                for (int cell = tid; cell <= position; cell += threads) out[cell] = cell;
                if (tid == 0) counts[row] = static_cast<int>(position + 1);
                return;
            }
        }
        const int columns = RankRaw ? pools : complete;
        const float* row_scores = scores + static_cast<int64_t>(row) * pools;
        if (tid == 0)
        {
            work.rank = width;
            work.output_count = 0;
            work.staged_count = 0;
            work.tie_limit = 0xffffffffu;
        }
        clear_histogram(work);
        for (int base = 0; base < columns; base += threads)
        {
            const int column = base + tid;
            const uint32_t key = column < columns ? ordered<RankRaw>(row_scores[column]) : 0;
            count_digit(work, bucket(key), column < columns);
        }

        const int cutoff_bucket = select_digit<false>(work);
        const bool take_bucket = work.rank == work.population;
        const bool staged = !take_bucket && work.population <= candidate_capacity;
        if (tid == 0) work.bucket = cutoff_bucket;
        if (staged || take_bucket)
        {
            uint32_t minimum = 0xffffffffu, maximum = 0;
            for (int base = 0; base < columns; base += threads)
            {
                const int column = base + tid;
                const uint32_t key = column < columns ? ordered<RankRaw>(row_scores[column]) : 0;
                const int digit = bucket(key);
                const bool keep = column < columns && keep_ranked<RankRaw>(column, key, complete) &&
                    (take_bucket ? digit >= cutoff_bucket : digit > cutoff_bucket);
                const int slot = reserve(&work.output_count, keep);
                if (keep) work.winners[slot] = column;
                if (staged)
                {
                    const bool stage = column < columns && digit == cutoff_bucket;
                    const int offset = reserve(&work.staged_count, stage);
                    if (stage)
                    {
                        work.candidates[offset] = {key, column};
                        minimum = min(minimum, key);
                        maximum = max(maximum, key);
                    }
                }
            }
            if (staged) begin_refinement(work, minimum, maximum);
        }
        else if (tid == 0)
        {
            work.shift = 24;
            work.mask = 0;
            work.prefix = 0;
        }
        __syncthreads();

        if (!take_bucket)
        {
            if (staged) refine<RankRaw, true, false>(work, row_scores, columns);
            else refine<RankRaw, false, false>(work, row_scores, columns);
            if (work.rank < work.population)
            {
                if (staged) refine<RankRaw, true, true>(work, row_scores, columns);
                else refine<RankRaw, false, true>(work, row_scores, columns);
            }
            const int size = staged ? work.staged_count : columns;
            const uint32_t mask = work.mask, prefix = work.prefix, tie_limit = work.tie_limit;
            for (int base = 0; base < size; base += threads)
            {
                const int i = base + tid;
                Candidate value{};
                if (i < size) value = staged ? work.candidates[i] : Candidate{ordered<RankRaw>(row_scores[i]), i};
                const int digit = bucket(value.key);
                const uint32_t key = value.key & mask;
                const bool take = key > prefix || (key == prefix && static_cast<uint32_t>(value.column) <= tie_limit);
                const bool keep = i < size && keep_ranked<RankRaw>(value.column, value.key, complete) &&
                    (staged ? take : digit > cutoff_bucket || (digit == cutoff_bucket && take));
                const int slot = reserve(&work.output_count, keep);
                if (keep) work.winners[slot] = value.column;
            }
            __syncthreads();
        }

        const int count = work.output_count;
        int picked[1] = {tid < count ? work.winners[tid] : INT_MAX};
        SortColumns(work.sort).Sort(picked);
        if (tid < count)
            for (int c = 0; c < cells_per_pool; ++c) out[tid * cells_per_pool + c] = picked[0] * cells_per_pool + c;
        if (tid < tail) out[count * cells_per_pool + tid] = complete * cells_per_pool + tid;
        if (tid == 0) counts[row] = count * cells_per_pool + tail;
    }
}
