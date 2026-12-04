// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cuda_fp16.h>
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

// Listed cells base .. base + 15 of one KV head (head: its first row) into sm[16][LDS], zero past n: lane & 15 takes a cell,
// lane >> 4 half of its dims.
__device__ __forceinline__ void ts_graph_qsa_stage(__half (*sm)[TS_QSA_LDS], const __half* __restrict__ cache, size_t head,
    const int* __restrict__ list, int base, int n, int lane)
{
    const int j = lane & 15, part = lane >> 4;
    uint4* dst = reinterpret_cast<uint4*>(&sm[j][part * 128]);
    const int i = base + j;
    if (i >= n)
    {
#pragma unroll
        for (int s = 0; s < 16; ++s)
            dst[s] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int4* src = reinterpret_cast<const int4*>(cache + (head + (size_t)list[i]) * TS_QSA_HD + part * 128);
    int4 w[16];
#pragma unroll
    for (int s = 0; s < 16; ++s)
        w[s] = src[s];
#pragma unroll
    for (int s = 0; s < 16; ++s)
        dst[s] = make_uint4((uint32_t)w[s].x, (uint32_t)w[s].y, (uint32_t)w[s].z, (uint32_t)w[s].w);
}
#endif

extern "C" __global__ void __launch_bounds__(TS_QSA_WARPS * 32) ts_graph_qsa_attn_mma_f16_d256(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ cells,
    const int* __restrict__ count, float* __restrict__ out, int cap, int heads, int kvHeads, float scale, int cellStride)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) __half smQ[16][TS_QSA_LDS];
    __shared__ __align__(16) __half smKV[TS_QSA_WARPS][16][TS_QSA_LDS];
    __shared__ float smM[TS_QSA_WARPS][16], smL[TS_QSA_WARPS][16], smInv[16];

    const int kvh = blockIdx.x, t = blockIdx.y;
    const int G = heads / kvHeads;
    const int n = count[t];
    const int* list = cells + (size_t)t * cellStride;
    const size_t head = (size_t)kvh * cap;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

    // The group's query heads as F16 rows, rows G..15 zero.
    for (int u = tid; u < 16 * (TS_QSA_HD / 4); u += blockDim.x)
    {
        const int r = u / (TS_QSA_HD / 4), c4 = (u % (TS_QSA_HD / 4)) * 4;
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < G)
            f = *reinterpret_cast<const float4*>(q + ((size_t)t * heads + kvh * G + r) * TS_QSA_HD + c4);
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
    const int nChunks = (n + 15) >> 4;
    for (int ch = warp; ch < nChunks; ch += TS_QSA_WARPS)
    {
        const int base = ch << 4;
        ts_graph_qsa_stage(sm, kc, head, list, base, n, lane);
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
        // Column 2 tig + (e & 1) of tile h is cell base + 8 h + 2 tig + (e & 1); e < 2 is head g, else g + 8.
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                s[h][e] = base + 8 * h + 2 * tig + (e & 1) < n ? s[h][e] * sl2 : -INFINITY;
        float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mN0 = fmaxf(mRow[0], mx0), mN1 = fmaxf(mRow[1], mx1);
        const float c0 = exp2f(mRow[0] - mN0), c1 = exp2f(mRow[1] - mN1);
        mRow[0] = mN0;
        mRow[1] = mN1;
        float pr[2][4];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                pr[h][e] = exp2f(s[h][e] - (e < 2 ? mN0 : mN1));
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
        __syncwarp();
        ts_graph_qsa_stage(sm, vc, head, list, base, n, lane);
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
    for (int u = tid; u < G * TS_QSA_HD; u += blockDim.x)
    {
        const int r = u / TS_QSA_HD, d = u % TS_QSA_HD;
        out[((size_t)t * heads + kvh * G + r) * TS_QSA_HD + d] = smO[r * TS_QSA_LDS + d] * smInv[r];
    }
#else
    (void)q; (void)kc; (void)vc; (void)cells; (void)count; (void)out; (void)cap; (void)heads; (void)kvHeads; (void)scale;
    (void)cellStride;
#endif
}
