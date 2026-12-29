// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "ggml.h"

// The one order in which TensorSharp sums a float weight row times an input row (GraphProductPrecision.ExactRows), for its kernels of a few columns
// (ggml_ops_dsv4_fused.cu's TSG_GRAPH_ROWS_PRODUCT, tsg_cuda_grouped_products.cu): K in parts, a warp a part; in a part lane l sums its pairs
// k = 2l, 2l + 1, 2l + 64, ... with fmaf, the lanes then by shuffle-down halving; the parts' sums in their order, which the callers do.

static __device__ __forceinline__ float tsg_rows_load(const char * w, int type, int64_t k) {
    if (type == GGML_TYPE_F32) return reinterpret_cast<const float *>(w)[k];
    if (type == GGML_TYPE_F16) return __half2float(reinterpret_cast<const half *>(w)[k]);
    return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t *>(w)[k]) << 16);
}

static __device__ __forceinline__ float2 tsg_rows_load_pair(const char * w, int type, int64_t k) {
    if (type == GGML_TYPE_F32) return *reinterpret_cast<const float2 *>(w + k * 4);
    const uint32_t bits = *reinterpret_cast<const uint32_t *>(w + k * 2);
    if (type == GGML_TYPE_F16) {
        const half2 h = *reinterpret_cast<const half2 *>(&bits);
        return __half22float2(h);
    }
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000u));
}

// A warp's sums over one part [begin, end) of weight row wr (a lane's fmaf chain over its pairs, then the shuffle tree): lane 0
// holds each column's sum. AHEAD: a whole part's weights are loaded before its chain, in 64 registers.
template <int COLS, bool PAIRS, bool AHEAD = true>
static __device__ __forceinline__ void tsg_rows_narrow_part(const char * wr, int type, const float * x, int64_t k, int64_t c,
        int64_t begin, int64_t end, int lane, float (&acc)[COLS]) {
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[j] = 0.0f;
    if constexpr (PAIRS) {
        // K even: every pair is whole (begin and the stride are even).
        if (AHEAD && end - begin == 2048) {
            // A whole part: the lane's 32 weight pairs loaded before its chain (all in flight at once; a lane's FMAs keep their
            // order, so the same values). A decode step's 24 hyper-connection mixes over 20,480 inputs had taken 13 us a launch
            // against the legacy's 7 at the loop's eight loads in flight.
            float2 wv[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) wv[i] = tsg_rows_load_pair(wr, type, begin + 2 * lane + 64 * i);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int64_t at = begin + 2 * lane + 64 * i;
#pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    if (j >= c) break;
                    const float2 xp = __ldg(reinterpret_cast<const float2 *>(x + j * k + at));
                    acc[j] = fmaf(wv[i].x, xp.x, acc[j]);
                    acc[j] = fmaf(wv[i].y, xp.y, acc[j]);
                }
            }
        } else {
#pragma unroll 8
            for (int64_t at = begin + 2 * lane; at < end; at += 64) {
                const float2 wp = tsg_rows_load_pair(wr, type, at);
#pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    if (j >= c) break;
                    const float2 xp = __ldg(reinterpret_cast<const float2 *>(x + j * k + at));
                    acc[j] = fmaf(wp.x, xp.x, acc[j]);
                    acc[j] = fmaf(wp.y, xp.y, acc[j]);
                }
            }
        }
    } else {
#pragma unroll 4
        for (int64_t at = begin + 2 * lane; at < end; at += 64) {
            const bool second = at + 1 < end;
            const float w0 = tsg_rows_load(wr, type, at);
            const float w1 = second ? tsg_rows_load(wr, type, at + 1) : 0.0f;
#pragma unroll
            for (int j = 0; j < COLS; ++j) {
                if (j >= c) break;
                acc[j] = fmaf(w0, __ldg(x + j * k + at), acc[j]);
                if (second) acc[j] = fmaf(w1, __ldg(x + j * k + at + 1), acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < COLS; ++j)
        for (int shift = 16; shift > 0; shift /= 2) acc[j] += __shfl_down_sync(0xffffffff, acc[j], shift);
}
