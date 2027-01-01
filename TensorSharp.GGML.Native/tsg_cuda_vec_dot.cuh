// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml-cuda/vecdotq.cuh"

// ggml-cuda's dot of a type's row with activations in 8 bits, and how many 32-bit words of weights a thread takes a call of it (its "vec dot ratio"), for
// the kernels that sum a product in the order of ggml-cuda's one-column mat-vec. ggml 1.4.0 keeps that number in a table per architecture
// (ggml-cuda/mmvq-config-*.cuh); for one column they all have the values below, as the constants of 1.3.0 did. The bits of the sums depend on it: the
// tests that hold these kernels to ggml's own products would show a table that changed.
namespace tsg_cuda_vec_dot
{
    template <ggml_type type> struct dot;
#define TSG_CUDA_VEC_DOT(T, F, V)                                                                                  \
    template <> struct dot<T>                                                                                      \
    {                                                                                                              \
        static constexpr int vdr = V;                                                                              \
        static __device__ __forceinline__ float f(const void* __restrict__ vx, const block_q8_1* __restrict__ y,   \
                                                  const int& kbx, const int& kqs)                                  \
        {                                                                                                          \
            return F<V>(vx, y, kbx, kqs);                                                                          \
        }                                                                                                          \
    };
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q4_0, vec_dot_q4_0_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q4_1, vec_dot_q4_1_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q5_0, vec_dot_q5_0_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q5_1, vec_dot_q5_1_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q8_0, vec_dot_q8_0_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q2_K, vec_dot_q2_K_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q3_K, vec_dot_q3_K_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q4_K, vec_dot_q4_K_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q5_K, vec_dot_q5_K_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q6_K, vec_dot_q6_K_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ2_XXS, vec_dot_iq2_xxs_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ2_XS, vec_dot_iq2_xs_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ2_S, vec_dot_iq2_s_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ3_XXS, vec_dot_iq3_xxs_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ3_S, vec_dot_iq3_s_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ1_S, vec_dot_iq1_s_q8_1, 1)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ1_M, vec_dot_iq1_m_q8_1, 1)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ4_NL, vec_dot_iq4_nl_q8_1, 2)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ4_XS, vec_dot_iq4_xs_q8_1, 4)
#undef TSG_CUDA_VEC_DOT
}
