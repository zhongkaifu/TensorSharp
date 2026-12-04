// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

inline constexpr int TSG_BATCHED_DECODE_KV_STORES = 102;
inline constexpr int TSG_KV_STORE_SEQUENCES = 16;

struct tsg_kv_store_batch
{
    struct slot
    {
        ggml_tensor* key_cache;
        ggml_tensor* value_cache;
        ggml_tensor* write_row;
    };
    int sequences;
    slot slots[TSG_KV_STORE_SEQUENCES];
};

void tsg_kv_store_cuda_compute(ggml_tensor* dst, ggml_backend_t backend);
