// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

constexpr int TSG_GDN_PREFILL_MAX_SEQUENCES = 16;
constexpr int TSG_GDN_PREFILL_MAX_TOKENS = 63;
constexpr int TSG_GDN_PREFILL_STATE_WIDTH = 128;
constexpr int TSG_GDN_PREFILL_SCANS = 108;
constexpr int TSG_PREFILL_CAUSAL_CONV_SILU = 113;

struct tsg_gdn_prefill_sequence
{
    ggml_tensor* q;
    ggml_tensor* k;
    ggml_tensor* v;
    ggml_tensor* gate;
    ggml_tensor* beta;
    ggml_tensor* state;
    int first;
    int count;
};

struct tsg_gdn_prefill_batch
{
    tsg_gdn_prefill_sequence sequences[TSG_GDN_PREFILL_MAX_SEQUENCES];
    int count = 0;
    int heads = 0;
    int key_heads = 0;
};

#ifdef TSG_GGML_USE_CUDA
void tsg_gdn_prefill_cuda_compute(ggml_tensor* dst, ggml_backend_t backend);
void tsg_prefill_causal_conv_silu_cuda_compute(ggml_tensor* dst, ggml_backend_t backend);
#endif
