// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>

inline constexpr int TSG_DENSE_DECODE_ATTENTION = 94;
inline constexpr int TSG_DECODE_ATTENTION_SEQUENCES = 16;
inline constexpr int TSG_DECODE_ATTENTION_KEYS = 2304;

struct tsg_decode_attention_batch
{
    struct window
    {
        ggml_tensor* k;
        ggml_tensor* v;
        ggml_tensor* mask;
        std::size_t k_offset;
        std::size_t v_offset;
    };
    int sequences;
    window windows[TSG_DECODE_ATTENTION_SEQUENCES];
};

void tsg_decode_attention_cuda_compute(ggml_tensor* dst, ggml_backend_t backend);
