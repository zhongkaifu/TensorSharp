// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cuda_fp16.h>
#include <climits>
#include <cstdint>

// Sparse grouped-query attention over a caller's selected ascending KV cells.
// The direct graph executor and the GGML CUDA prefill route use this same kernel.
#define TS_QSA_HD 256
#define TS_QSA_WARPS 4
#define TS_QSA_LDS (TS_QSA_HD + 8)   // halves a shared row holds: 528 B, so ldmatrix's eight rows hit distinct banks

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ts_graph_qsa_ldsm_x4(uint32_t (&r)[4], const __half* p)
{
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ts_graph_qsa_ldsm_x4_trans(uint32_t (&r)[4], const __half* p)
{
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ts_graph_qsa_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ts_graph_qsa_pack(float lo, float hi)
{
    const half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// A lane stages half of one selected cell. For paired queries, adjacent lanes load alternating
// vectors of the same cell so each global load fills a 32-byte sector.
template <bool Pair>
__device__ __forceinline__ void ts_graph_qsa_stage(__half (*sm)[TS_QSA_LDS], const __half* __restrict__ cache, size_t head,
    int cell, int lane)
{
    const int j = Pair ? lane >> 1 : lane & 15;
    const int part = Pair ? lane & 1 : lane >> 4;
    constexpr int offset = Pair ? 8 : 128;
    constexpr int stride = Pair ? 2 : 1;
    uint4* dst = reinterpret_cast<uint4*>(&sm[j][part * offset]);
    if (cell < 0)
    {
#pragma unroll
        for (int s = 0; s < 16; ++s)
            dst[s * stride] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int4* src = reinterpret_cast<const int4*>(cache + (head + (size_t)cell) * TS_QSA_HD + part * offset);
    int4 w[16];
#pragma unroll
    for (int s = 0; s < 16; ++s)
        w[s] = src[s * stride];
#pragma unroll
    for (int s = 0; s < 16; ++s)
        dst[s * stride] = make_uint4((uint32_t)w[s].x, (uint32_t)w[s].y, (uint32_t)w[s].z, (uint32_t)w[s].w);
}

// Consecutive lanes gather contiguous 16-byte vectors from each cell. Preserve the shared
// tile and its cell order, including zero-filled cells in the final partial tile.
template <bool Pair, bool Async = false>
__device__ __forceinline__ void ts_graph_qsa_stage_wide(__half (*sm)[TS_QSA_LDS], const __half* __restrict__ cache,
    size_t head, const int* list, int base, int n, int merged_cell, int lane)
{
    constexpr int lanes_per_cell = Pair ? 8 : 16;
    constexpr int cells_per_warp = 32 / lanes_per_cell;
    const int column = (lane % lanes_per_cell) * 8;
#pragma unroll
    for (int stripe = 0; stripe < 16 / cells_per_warp; ++stripe)
    {
        const int row = lane / lanes_per_cell + stripe * cells_per_warp;
        uint4* dst = reinterpret_cast<uint4*>(&sm[row][column]);
        // The paired merge assigns one cell to each adjacent lane pair. Read
        // its ID before changing to the contiguous gather's lane ownership.
        const int cell = Pair ? __shfl_sync(0xffffffffu, merged_cell, 2 * row)
            : (base + row < n ? list[base + row] : -1);
        if constexpr (Async)
        {
            const int bytes = cell >= 0 ? 16 : 0;
            const uint4* src = reinterpret_cast<const uint4*>(
                cache + (head + (size_t)(cell >= 0 ? cell : 0)) * TS_QSA_HD + column);
#pragma unroll
            for (int v = 0; v < 32 / lanes_per_cell; ++v)
            {
                const int offset = v * lanes_per_cell;
                const auto shared_address = static_cast<unsigned>(__cvta_generic_to_shared(dst + offset));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                    :: "r"(shared_address), "l"(src + offset), "r"(bytes) : "memory");
            }
        }
        else if (cell >= 0)
        {
            const uint4* src = reinterpret_cast<const uint4*>(cache + (head + (size_t)cell) * TS_QSA_HD + column);
#pragma unroll
            for (int v = 0; v < 32 / lanes_per_cell; ++v)
                dst[v * lanes_per_cell] = src[v * lanes_per_cell];
        }
        else
        {
#pragma unroll
            for (int v = 0; v < 32 / lanes_per_cell; ++v)
                dst[v * lanes_per_cell] = make_uint4(0, 0, 0, 0);
        }
    }
    if constexpr (Async)
        asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ int ts_graph_qsa_lower_block(const int* cells, int blocks, int cell)
{
    int lo = 0;
    int hi = blocks;
    while (lo < hi)
    {
        const int mid = lo + (hi - lo) / 2;
        if (cells[mid * 4] < cell) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// The compact QSA lists hold sorted four-cell blocks followed by at most one partial block. Partition the larger
// list by rank and cut the other at the same cell boundaries so every warp walks a separate ordered interval.
struct TsQsaPairTiles
{
    const int* first;
    const int* second;
    int first_count;
    int second_count;
    int first_next;
    int second_next;
    int first_end;
    int second_end;

    __device__ static __forceinline__ TsQsaPairTiles partition(const int* first, int first_count,
        const int* second, int second_count, int warp)
    {
        const int first_blocks = (first_count + 3) / 4;
        const int second_blocks = (second_count + 3) / 4;
        const bool use_first = first_blocks >= second_blocks;
        const int blocks = use_first ? first_blocks : second_blocks;
        const int* pivot = use_first ? first : second;
        const int start = blocks * warp / TS_QSA_WARPS;
        const int end = blocks * (warp + 1) / TS_QSA_WARPS;
        const int low_cell = warp == 0 ? 0 : (start < blocks ? pivot[start * 4] : INT_MAX);
        const int high_cell = end < blocks ? pivot[end * 4] : INT_MAX;
        return {first, second, first_count, second_count,
            use_first ? start : ts_graph_qsa_lower_block(first, first_blocks, low_cell),
            use_first ? ts_graph_qsa_lower_block(second, second_blocks, low_cell) : start,
            use_first ? end : ts_graph_qsa_lower_block(first, first_blocks, high_cell),
            use_first ? ts_graph_qsa_lower_block(second, second_blocks, high_cell) : end};
    }

    __device__ __forceinline__ bool more() const
    {
        return first_next < first_end || second_next < second_end;
    }

    __device__ __forceinline__ int next(int tile_cell, unsigned& first_mask, unsigned& second_mask)
    {
        int cell = -1;
        int a = first_next < first_end ? first[first_next * 4] : INT_MAX;
        int b = second_next < second_end ? second[second_next * 4] : INT_MAX;
#pragma unroll
        for (int block = 0; block < 4; ++block)
        {
            const int base = min(a, b);
            if (base == INT_MAX) break;
            int a_len = 0, b_len = 0;
            if (a == base)
            {
                a_len = min(4, first_count - 4 * first_next);
                ++first_next;
                a = first_next < first_end ? first[first_next * 4] : INT_MAX;
            }
            if (b == base)
            {
                b_len = min(4, second_count - 4 * second_next);
                ++second_next;
                b = second_next < second_end ? second[second_next * 4] : INT_MAX;
            }
            if (tile_cell / 4 == block && tile_cell % 4 < max(a_len, b_len))
                cell = base + tile_cell % 4;
            first_mask |= ((1u << a_len) - 1) << (block * 4);
            second_mask |= ((1u << b_len) - 1) << (block * 4);
        }
        return cell;
    }
};
#endif

template <bool Pair, bool WideGather = false>
__device__ __forceinline__ void ts_graph_qsa_attn_mma_f16_d256_impl(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ cells,
    const int* __restrict__ count, float* __restrict__ out, int cap, int heads, int kvHeads, float scale, int cellStride, int rows)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if __CUDA_ARCH__ == 1200
    constexpr bool PrefetchValues = WideGather && !Pair;
#else
    constexpr bool PrefetchValues = false;
#endif
    __shared__ __align__(16) __half smQ[16][TS_QSA_LDS];
    __shared__ __align__(16) __half smKV[TS_QSA_WARPS][16][TS_QSA_LDS];
    __shared__ float smM[TS_QSA_WARPS][16], smL[TS_QSA_WARPS][16], smInv[16];

    const int kvh = blockIdx.x, t = Pair ? blockIdx.y * 2 : blockIdx.y;
    const int G = Pair ? 8 : heads / kvHeads;
    const int n = count[t];
    const int* list = cells + (size_t)t * cellStride;
    const size_t head = (size_t)kvh * cap;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

    // Paired query tokens put their eight heads in separate halves of the tensor-core tile.
    for (int u = tid; u < 16 * (TS_QSA_HD / 4); u += blockDim.x)
    {
        const int r = u / (TS_QSA_HD / 4), c4 = (u % (TS_QSA_HD / 4)) * 4;
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int query = Pair ? t + r / 8 : t;
        const int query_head = Pair ? r % 8 : r;
        if (Pair ? query < rows : r < G)
            f = *reinterpret_cast<const float4*>(q + ((size_t)query * heads + kvh * G + query_head) * TS_QSA_HD + c4);
        *reinterpret_cast<uint2*>(&smQ[r][c4]) = make_uint2(ts_graph_qsa_pack(f.x, f.y), ts_graph_qsa_pack(f.z, f.w));
    }
    __syncthreads();

    float o[TS_QSA_HD / 8][4];
#pragma unroll
    for (int dt = 0; dt < TS_QSA_HD / 8; ++dt)
        o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float mRow[2] = { -INFINITY, -INFINITY }, lRow[2] = { 0.0f, 0.0f };
    const float sl2 = scale * 1.4426950408889634f;
    __half (*sm)[TS_QSA_LDS] = smKV[warp];
    TsQsaPairTiles pair{};
    if constexpr (Pair)
    {
        const int second_count = t + 1 < rows ? count[t + 1] : 0;
        const int* second = second_count > 0 ? list + cellStride : list;
        pair = TsQsaPairTiles::partition(list, n, second, second_count, warp);
    }
    const int nChunks = (n + 15) >> 4;
    for (int ch = warp; Pair ? pair.more() : ch < nChunks; ch += TS_QSA_WARPS)
    {
        const int base = ch << 4;
        unsigned first_mask = 0, second_mask = 0;
        int cell = -1;
        if constexpr (Pair)
            cell = pair.next(lane >> 1, first_mask, second_mask);
        else if constexpr (!WideGather)
        {
            const int pick = base + (lane & 15);
            cell = pick < n ? list[pick] : -1;
        }
        if constexpr (WideGather)
            ts_graph_qsa_stage_wide<Pair>(sm, kc, head, list, base, n, cell, lane);
        else
            ts_graph_qsa_stage<Pair>(sm, kc, head, cell, lane);
        __syncwarp();
        float s[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
#pragma unroll
        for (int kk = 0; kk < TS_QSA_HD; kk += 16)
        {
            uint32_t a[4], b[4];
            ts_graph_qsa_ldsm_x4(a, &smQ[(lane & 7) + ((lane >> 3) & 1) * 8][kk + (lane >> 4) * 8]);
            ts_graph_qsa_ldsm_x4(b, &sm[(lane & 7) + (lane >> 4) * 8][kk + ((lane >> 3) & 1) * 8]);
            ts_graph_qsa_mma(s[0], a, b[0], b[1]);
            ts_graph_qsa_mma(s[1], a, b[2], b[3]);
        }
        // The score MMA has consumed the K tile. Reuse its shared memory for V while computing softmax.
        if constexpr (PrefetchValues)
        {
            __syncwarp();
            ts_graph_qsa_stage_wide<Pair, true>(sm, vc, head, list, base, n, cell, lane);
        }
        // Column 2 tig + (e & 1) of tile h is cell base + 8 h + 2 tig + (e & 1); e < 2 is head g, else g + 8.
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const int offset = 8 * h + 2 * tig + (e & 1);
                const bool visible = Pair ? (((e < 2 ? first_mask : second_mask) >> offset) & 1u) != 0 : base + offset < n;
                s[h][e] = visible ? s[h][e] * sl2 : -INFINITY;
            }
        float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mN0 = fmaxf(mRow[0], mx0), mN1 = fmaxf(mRow[1], mx1);
        const float c0 = Pair && mN0 == -INFINITY ? 1.0f : exp2f(mRow[0] - mN0);
        const float c1 = Pair && mN1 == -INFINITY ? 1.0f : exp2f(mRow[1] - mN1);
        mRow[0] = mN0;
        mRow[1] = mN1;
        float pr[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e)
            {
                const float m = e < 2 ? mN0 : mN1;
                pr[h][e] = Pair && m == -INFINITY ? 0.0f : exp2f(s[h][e] - m);
            }
        float sum0 = pr[0][0] + pr[0][1] + pr[1][0] + pr[1][1];
        float sum1 = pr[0][2] + pr[0][3] + pr[1][2] + pr[1][3];
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        lRow[0] = lRow[0] * c0 + sum0;
        lRow[1] = lRow[1] * c1 + sum1;
#pragma unroll
        for (int dt = 0; dt < TS_QSA_HD / 8; ++dt)
        {
            o[dt][0] *= c0; o[dt][1] *= c0;
            o[dt][2] *= c1; o[dt][3] *= c1;
        }
        const uint32_t pa[4] = { ts_graph_qsa_pack(pr[0][0], pr[0][1]), ts_graph_qsa_pack(pr[0][2], pr[0][3]),
                                 ts_graph_qsa_pack(pr[1][0], pr[1][1]), ts_graph_qsa_pack(pr[1][2], pr[1][3]) };
        if constexpr (PrefetchValues)
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        else
        {
            __syncwarp();
            if constexpr (WideGather)
                ts_graph_qsa_stage_wide<Pair>(sm, vc, head, list, base, n, cell, lane);
            else
                ts_graph_qsa_stage<Pair>(sm, vc, head, cell, lane);
        }
        __syncwarp();
#pragma unroll
        for (int dt = 0; dt < TS_QSA_HD / 8; dt += 2)
        {
            uint32_t b[4];
            ts_graph_qsa_ldsm_x4_trans(b, &sm[(lane & 7) + ((lane >> 3) & 1) * 8][dt * 8 + (lane >> 4) * 8]);
            ts_graph_qsa_mma(o[dt], pa, b[0], b[1]);
            ts_graph_qsa_mma(o[dt + 1], pa, b[2], b[3]);
        }
        __syncwarp();
    }

    // Merge the warps: each scales its output to the block's maximum and adds it in turn.
    __syncthreads();
    if (tig == 0)
    {
        smM[warp][g] = mRow[0];
        smM[warp][g + 8] = mRow[1];
        smL[warp][g] = lRow[0];
        smL[warp][g + 8] = lRow[1];
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < TS_QSA_WARPS; ++w)
    {
        M0 = fmaxf(M0, smM[w][g]);
        M1 = fmaxf(M1, smM[w][g + 8]);
    }
    const float f0 = mRow[0] == -INFINITY ? 0.0f : exp2f(mRow[0] - M0);
    const float f1 = mRow[1] == -INFINITY ? 0.0f : exp2f(mRow[1] - M1);
    float* smO = reinterpret_cast<float*>(&smKV[0][0][0]);   // [16][TS_QSA_LDS] floats over the staging tiles
#pragma unroll
    for (int w = 0; w < TS_QSA_WARPS; ++w)
    {
        if (warp == w)
        {
#pragma unroll
            for (int dt = 0; dt < TS_QSA_HD / 8; ++dt)
            {
                const int d = dt * 8 + 2 * tig;
                float2* r0 = reinterpret_cast<float2*>(&smO[g * TS_QSA_LDS + d]);
                float2* r1 = reinterpret_cast<float2*>(&smO[(g + 8) * TS_QSA_LDS + d]);
                float2 v0 = make_float2(o[dt][0] * f0, o[dt][1] * f0), v1 = make_float2(o[dt][2] * f1, o[dt][3] * f1);
                if (w > 0)
                {
                    const float2 p0 = *r0, p1 = *r1;
                    v0.x += p0.x; v0.y += p0.y;
                    v1.x += p1.x; v1.y += p1.y;
                }
                *r0 = v0;
                *r1 = v1;
            }
        }
        __syncthreads();
    }
    if (tid < 16)
    {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < TS_QSA_WARPS; ++w)
            M = fmaxf(M, smM[w][tid]);
        float L = 0.0f;
#pragma unroll
        for (int w = 0; w < TS_QSA_WARPS; ++w)
            L += smM[w][tid] == -INFINITY ? 0.0f : smL[w][tid] * exp2f(smM[w][tid] - M);
        smInv[tid] = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    const int active = Pair && t + 1 < rows ? 2 * G : G;
    for (int u = tid; u < active * TS_QSA_HD; u += blockDim.x)
    {
        const int r = u / TS_QSA_HD, d = u % TS_QSA_HD;
        const int query = Pair ? t + r / 8 : t;
        const int query_head = Pair ? r % 8 : r;
        out[((size_t)query * heads + kvh * G + query_head) * TS_QSA_HD + d] = smO[r * TS_QSA_LDS + d] * smInv[r];
    }
#else
    (void)q; (void)kc; (void)vc; (void)cells; (void)count; (void)out; (void)cap; (void)heads; (void)kvHeads; (void)scale;
    (void)cellStride; (void)rows;
#endif
}

extern "C" __global__ void __launch_bounds__(TS_QSA_WARPS * 32) ts_graph_qsa_attn_mma_f16_d256(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ cells,
    const int* __restrict__ count, float* __restrict__ out, int cap, int heads, int kvHeads, float scale, int cellStride)
{
    ts_graph_qsa_attn_mma_f16_d256_impl<false>(q, kc, vc, cells, count, out, cap, heads, kvHeads, scale, cellStride, 0);
}

extern "C" __global__ void __launch_bounds__(TS_QSA_WARPS * 32) ts_graph_qsa_attn_pair_f16_d256(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ cells,
    const int* __restrict__ count, float* __restrict__ out, int cap, int heads, int kvHeads, float scale, int cellStride, int rows)
{
    ts_graph_qsa_attn_mma_f16_d256_impl<true>(q, kc, vc, cells, count, out, cap, heads, kvHeads, scale, cellStride, rows);
}

// Keep the independent query tiles and their softmax order while coalescing the K/V gathers.
extern "C" __global__ void __launch_bounds__(TS_QSA_WARPS * 32) ts_graph_qsa_attn_coalesced_f16_d256(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ cells,
    const int* __restrict__ count, float* __restrict__ out, int cap, int heads, int kvHeads, float scale, int cellStride)
{
    ts_graph_qsa_attn_mma_f16_d256_impl<false, true>(q, kc, vc, cells, count, out, cap, heads, kvHeads, scale, cellStride, 0);
}
