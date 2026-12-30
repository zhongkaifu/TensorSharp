// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml-cuda/vecdotq.cuh"

// ggml-cuda's mat-vec dot of a type and its values a thread takes a call (get_vec_dot_q_cuda, get_vdr_mmvq in ggml-cuda/mmvq.cu), for the kernels
// that compute a matrix's product with one row as ggml-cuda's one-column mat-vec does (tsg_cuda_rowinv.cu, tsg_cuda_grouped_products.cu).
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
            return F(vx, y, kbx, kqs);                                                                             \
        }                                                                                                          \
    };
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q4_0, vec_dot_q4_0_q8_1, VDR_Q4_0_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q4_1, vec_dot_q4_1_q8_1, VDR_Q4_1_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q5_0, vec_dot_q5_0_q8_1, VDR_Q5_0_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q5_1, vec_dot_q5_1_q8_1, VDR_Q5_1_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q8_0, vec_dot_q8_0_q8_1, VDR_Q8_0_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q2_K, vec_dot_q2_K_q8_1, VDR_Q2_K_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q3_K, vec_dot_q3_K_q8_1, VDR_Q3_K_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q4_K, vec_dot_q4_K_q8_1, VDR_Q4_K_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q5_K, vec_dot_q5_K_q8_1, VDR_Q5_K_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_Q6_K, vec_dot_q6_K_q8_1, VDR_Q6_K_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ2_XXS, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ2_XS, vec_dot_iq2_xs_q8_1, VDR_IQ2_XS_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ2_S, vec_dot_iq2_s_q8_1, VDR_IQ2_S_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ3_XXS, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ3_S, vec_dot_iq3_s_q8_1, VDR_IQ3_S_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ1_S, vec_dot_iq1_s_q8_1, VDR_IQ1_S_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ1_M, vec_dot_iq1_m_q8_1, VDR_IQ1_M_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ4_NL, vec_dot_iq4_nl_q8_1, VDR_IQ4_NL_Q8_1_MMVQ)
    TSG_CUDA_VEC_DOT(GGML_TYPE_IQ4_XS, vec_dot_iq4_xs_q8_1, VDR_IQ4_XS_Q8_1_MMVQ)
#undef TSG_CUDA_VEC_DOT
}
