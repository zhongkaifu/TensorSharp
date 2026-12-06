// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

inline constexpr int TSG_BATCHED_QSA_KEYS = 95;
inline constexpr int TSG_CUDA_QSA_COMPACT = 109;
inline constexpr int TSG_CUDA_QSA_PREFILL_ATTN = 110;
inline constexpr int TSG_CUDA_QSA_DECODE_MASK = 111;
inline constexpr int TSG_CUDA_QSA_INDEX_SCORES = 112;
inline constexpr int TSG_CUDA_QSA_PREFILL_INDEX_BF16 = 118;
inline constexpr int TSG_CUDA_QSA_PREFILL_TOP_K = 119;
inline constexpr int TSG_CUDA_QSA_DECODE_STABLE_TOP_K = 128;
inline constexpr int TSG_QSA_KEY_SEQUENCES = 16;

struct tsg_qsa_key_batch
{
    struct slot
    {
        ggml_tensor* cache;
        ggml_tensor* write_row;
        ggml_tensor* rotary_position;
    };
    int sequences;
    int rotary_dims;
    float epsilon;
    float theta_scale;
    float frequency_scale;
    float attention_factor;
    slot slots[TSG_QSA_KEY_SEQUENCES];
};

void tsg_qsa_keys_cuda_compute(ggml_tensor* dst, ggml_backend_t backend);
void tsg_qsa_selected_cuda_compute(ggml_tensor* dst, ggml_backend_t backend);
bool tsg_qsa_decode_stable_top_k_supported(ggml_backend_t backend, int64_t pools);
