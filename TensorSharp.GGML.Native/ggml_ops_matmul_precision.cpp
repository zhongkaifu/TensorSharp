// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "ggml_ops_matmul_precision.h"
#include "ggml_ops_dsv4_fused.h"
#include <climits>
#include <cstdlib>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64)
#include <emmintrin.h>
#define TSG_PAIRED_DOT_SSE2 1
#endif
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define TSG_PAIRED_DOT_X86_WIDE 1
#endif

namespace {
float paired_f32_dot_base(const float * a, const float * b, int count) {
    // Keep neighboring products in the same accumulator, as the owned CUDA
    // kernel does. Separating alternating signs into SIMD lanes can build
    // large same-sign partials and discard small F32 source residuals before
    // the final cancellation (e.g. [3 + 2^-16, -3] repeated 2048 times).
    // ggml's own F32 dot (vec_dot_f32) does separate them on x86: on AVX2
    // (four accumulators of eight lanes) a 4096-value [3 + 2^-16, -3] row
    // gives each lane 128 same-sign products, partials near 384 whose F32
    // spacing (2^-15) drops the 2^-16 residuals. NEON, SSE2 and the scalar
    // code take the same pairing: lane l of accumulator j adds products 8j+2l
    // and 8j+2l+1 of each 32-value block, and the four accumulators and their
    // lanes are summed in the same order. x86 hosts with AVX2 or AVX-512 take
    // the wider variants below, which pair the same way.
    int i = 0;
#if defined(__aarch64__)
    float32x4_t sums[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (; i + 31 < count; i += 32) {
        for (int j = 0; j < 4; ++j) {
            const auto x = vmulq_f32(vld1q_f32(a + i + 8*j), vld1q_f32(b + i + 8*j));
            const auto y = vmulq_f32(vld1q_f32(a + i + 8*j + 4), vld1q_f32(b + i + 8*j + 4));
            sums[j] = vaddq_f32(sums[j], vpaddq_f32(x, y));
        }
    }
    double total = vaddvq_f32(vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3])));
#elif defined(TSG_PAIRED_DOT_SSE2)
    __m128 sums[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
    for (; i + 31 < count; i += 32) {
        for (int j = 0; j < 4; ++j) {
            const __m128 x = _mm_mul_ps(_mm_loadu_ps(a + i + 8*j), _mm_loadu_ps(b + i + 8*j));
            const __m128 y = _mm_mul_ps(_mm_loadu_ps(a + i + 8*j + 4), _mm_loadu_ps(b + i + 8*j + 4));
            // (x0+x1, x2+x3, y0+y1, y2+y3), NEON's vpaddq_f32 in SSE2.
            const __m128 pairs = _mm_add_ps(_mm_shuffle_ps(x, y, _MM_SHUFFLE(2, 0, 2, 0)),
                                            _mm_shuffle_ps(x, y, _MM_SHUFFLE(3, 1, 3, 1)));
            sums[j] = _mm_add_ps(sums[j], pairs);
        }
    }
    float lanes[4];
    _mm_storeu_ps(lanes, _mm_add_ps(_mm_add_ps(sums[0], sums[1]), _mm_add_ps(sums[2], sums[3])));
    double total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#else
    float sums[4][4] = {};
    for (; i + 31 < count; i += 32) {
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 4; ++l) {
                const int k = i + 8*j + 2*l;
                const float first = a[k] * b[k], second = a[k + 1] * b[k + 1];
                sums[j][l] += first + second;
            }
        }
    }
    float lanes[4];
    for (int l = 0; l < 4; ++l) lanes[l] = (sums[0][l] + sums[1][l]) + (sums[2][l] + sums[3][l]);
    double total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
    for (; i < count; ++i) total += double(a[i]) * b[i];
    return float(total);
}

#if defined(TSG_PAIRED_DOT_X86_WIDE)
// The same neighbor pairing on wider x86 vectors (GgmlOps is built for the x86-64 baseline, so these are selected at run
// time): each lane adds a pair of neighboring products, shuffled together within 128-bit lanes as the SSE2 path does,
// into four independent accumulators. The 128-bit pairing alone ran the explicit F32 products 1.4-2.3x slower than
// ggml's AVX2/AVX-512 vec_dot_f32 (EPYC 7352, Xeon Gold 6342). The lane order differs from the SSE2/NEON path, so the
// last bits can differ by ISA; the residual-keeping pairing does not.
// The last pairs (fewer than one vector of them) in double, still neighbor by neighbor.
double paired_f32_tail(const float * a, const float * b, int i, int count) {
    double tail = 0;
    for (; i + 1 < count; i += 2) tail += double(a[i]) * b[i] + double(a[i + 1]) * b[i + 1];
    if (i < count) tail += double(a[i]) * b[i];
    return tail;
}

// Four lanes of pair sums to one value, as the SSE2 path reduces its last four.
inline double paired_f32_reduce4(__m128 r) {
    alignas(16) float lanes[4];
    _mm_store_ps(lanes, r);
    return (double(lanes[0]) + lanes[1]) + (double(lanes[2]) + lanes[3]);
}

__attribute__((target("avx2")))
float paired_f32_dot_avx2(const float * a, const float * b, int count) {
    __m256 sums[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    int i = 0;
    for (; i + 63 < count; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(a + i + 16*j), _mm256_loadu_ps(b + i + 16*j));
            const __m256 y = _mm256_mul_ps(_mm256_loadu_ps(a + i + 16*j + 8), _mm256_loadu_ps(b + i + 16*j + 8));
            // (x0+x1, x2+x3, y0+y1, y2+y3 | x4+x5, x6+x7, y4+y5, y6+y7)
            sums[j] = _mm256_add_ps(sums[j], _mm256_hadd_ps(x, y));
        }
    }
    for (; i + 15 < count; i += 16) {
        const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 y = _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        sums[0] = _mm256_add_ps(sums[0], _mm256_hadd_ps(x, y));
    }
    const __m256 t = _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3]));
    const double total = paired_f32_reduce4(_mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
    return float(i < count ? total + paired_f32_tail(a, b, i, count) : total);
}

// Per 128-bit lane: (x0+x1, x2+x3, y0+y1, y2+y3), as the SSE2 path pairs.
__attribute__((target("avx512f")))
inline __m512 paired_f32_pairs512(__m512 x, __m512 y) {
    return _mm512_add_ps(_mm512_shuffle_ps(x, y, _MM_SHUFFLE(2, 0, 2, 0)), _mm512_shuffle_ps(x, y, _MM_SHUFFLE(3, 1, 3, 1)));
}

__attribute__((target("avx512f")))
float paired_f32_dot_avx512(const float * a, const float * b, int count) {
    __m512 sums[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    int i = 0;
    for (; i + 127 < count; i += 128) {
        for (int j = 0; j < 4; ++j) {
            const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(a + i + 32*j), _mm512_loadu_ps(b + i + 32*j));
            const __m512 y = _mm512_mul_ps(_mm512_loadu_ps(a + i + 32*j + 16), _mm512_loadu_ps(b + i + 32*j + 16));
            sums[j] = _mm512_add_ps(sums[j], paired_f32_pairs512(x, y));
        }
    }
    for (; i + 31 < count; i += 32) {
        const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 y = _mm512_mul_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        sums[0] = _mm512_add_ps(sums[0], paired_f32_pairs512(x, y));
    }
    const __m512 t = _mm512_add_ps(_mm512_add_ps(sums[0], sums[1]), _mm512_add_ps(sums[2], sums[3]));
    const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(t), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1)));
    const double total = paired_f32_reduce4(_mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
    return float(i < count ? total + paired_f32_tail(a, b, i, count) : total);
}
#endif

using paired_dot_fn = float (*)(const float *, const float *, int);

// AVX-512 where the CPU has it (TS_CPU_DISABLE_AVX512=1 keeps it off, as for the managed kernels: CI pins x64 runs to
// AVX2), then AVX2, else the baseline above.
paired_dot_fn select_paired_f32_dot() {
#if defined(TSG_PAIRED_DOT_X86_WIDE)
    __builtin_cpu_init();
    const char * no512 = std::getenv("TS_CPU_DISABLE_AVX512");
    if (__builtin_cpu_supports("avx512f") && !(no512 != nullptr && no512[0] == '1')) return paired_f32_dot_avx512;
    if (__builtin_cpu_supports("avx2")) return paired_f32_dot_avx2;
#endif
    return paired_f32_dot_base;
}

float paired_f32_dot(const float * a, const float * b, int count) {
    static const paired_dot_fn dot = select_paired_f32_dot();
    return dot(a, b, count);
}

float read_weight(const ggml_tensor * t, size_t offset) {
    const auto * p = static_cast<const char *>(t->data) + offset;
    switch (t->type) {
        case GGML_TYPE_F32: { float v; std::memcpy(&v, p, sizeof(v)); return v; }
        case GGML_TYPE_F16: { ggml_fp16_t v; std::memcpy(&v, p, sizeof(v)); return ggml_fp16_to_fp32(v); }
        case GGML_TYPE_BF16: { ggml_bf16_t v; std::memcpy(&v, p, sizeof(v)); return ggml_bf16_to_fp32(v); }
        default: GGML_ABORT("TensorSharp precise matmul requires floating-point weights");
    }
}

void compute_cpu(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const auto * desc = static_cast<const tsg_dsv4_fused_desc *>(userdata);
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const bool indexed = desc->kind == TSG_MATMUL_ID_F32;
    const int64_t count = ggml_nelements(dst);
    const bool vector_dot = a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float)
        && b->nb[0] == sizeof(float) && a->ne[0] <= INT_MAX;
    // Keep each worker's rows adjacent. Interleaving individual outputs makes
    // workers repeatedly invalidate one another's output cache lines.
    const int64_t first = count * ith / nth, end = count * (ith + 1) / nth;
    for (int64_t index = first; index < end; ++index) {
        int64_t rest = index;
        const int64_t row = rest % dst->ne[0]; rest /= dst->ne[0];
        const int64_t column = rest % dst->ne[1]; rest /= dst->ne[1];
        const int64_t i2 = rest % dst->ne[2], i3 = rest / dst->ne[2];
        size_t ao, bo;
        if (indexed) {
            const auto * ids = dst->src[2];
            int32_t expert;
            std::memcpy(&expert, static_cast<const char *>(ids->data) + column * ids->nb[0] + i2 * ids->nb[1], sizeof(expert));
            GGML_ASSERT(expert >= 0 && expert < a->ne[2]);
            ao = row * a->nb[1] + expert * a->nb[2];
            bo = (column % b->ne[1]) * b->nb[1] + i2 * b->nb[2];
        } else {
            ao = row * a->nb[1] + (i2 / (b->ne[2] / a->ne[2])) * a->nb[2]
                + (i3 / (b->ne[3] / a->ne[3])) * a->nb[3];
            bo = column * b->nb[1] + i2 * b->nb[2] + i3 * b->nb[3];
        }
        float value;
        if (vector_dot) {
            value = paired_f32_dot(reinterpret_cast<const float *>(static_cast<const char *>(a->data) + ao),
                reinterpret_cast<const float *>(static_cast<const char *>(b->data) + bo), int(a->ne[0]));
        } else {
            // Unusual strides and mixed weight formats use the portable
            // reference path with an extended accumulator.
            double sum = 0;
            for (int64_t k = 0; k < a->ne[0]; ++k)
                sum += double(read_weight(a, ao + k * a->nb[0])) * read_weight(b, bo + k * b->nb[0]);
            value = float(sum);
        }
        std::memcpy(static_cast<char *>(dst->data) + row * dst->nb[0] + column * dst->nb[1]
            + i2 * dst->nb[2] + i3 * dst->nb[3], &value, sizeof(value));
    }
}

ggml_tensor * create(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, ggml_tensor * ids) {
    GGML_ASSERT(a && b && b->type == GGML_TYPE_F32 && a->ne[0] == b->ne[0]);
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16);
    static tsg_dsv4_fused_desc ordinary = [] { tsg_dsv4_fused_desc d; d.kind = TSG_MATMUL_F32; return d; }();
    static tsg_dsv4_fused_desc indexed = [] { tsg_dsv4_fused_desc d; d.kind = TSG_MATMUL_ID_F32; return d; }();
    ggml_tensor * args[] = {a, b, ids};
    if (ids) {
        GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
        GGML_ASSERT(a->ne[3] == 1 && b->ne[3] == 1 && ids->ne[1] == b->ne[2]);
        GGML_ASSERT(ids->ne[0] % b->ne[1] == 0);
        return ggml_custom_4d(ctx, GGML_TYPE_F32, a->ne[1], ids->ne[0], b->ne[2], 1,
            args, 3, compute_cpu, GGML_N_TASKS_MAX, &indexed);
    }
    GGML_ASSERT(b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, a->ne[1], b->ne[1], b->ne[2], b->ne[3],
        args, 2, compute_cpu, GGML_N_TASKS_MAX, &ordinary);
}
} // namespace

extern "C" ggml_tensor * tsg_matmul_f32(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    return create(ctx, a, b, nullptr);
}
extern "C" ggml_tensor * tsg_matmul_id_f32(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, ggml_tensor * ids) {
    return create(ctx, a, b, ids);
}
extern "C" void tsg_matmul_require_f32(ggml_context * ctx, ggml_tensor * node) {
    GGML_ASSERT(node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID);
    auto * custom = create(ctx, node->src[0], node->src[1], node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr);
    GGML_ASSERT(ggml_are_same_shape(node, custom));
    node->op = custom->op;
    // Obtain the callback parameter representation from ggml's public custom
    // constructor instead of writing private precision slots in op_params.
    std::memcpy(node->op_params, custom->op_params, sizeof(node->op_params));
}
