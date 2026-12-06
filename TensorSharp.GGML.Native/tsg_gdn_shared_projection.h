// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#pragma once

#include "ggml-backend.h"

namespace tsg_gdn_shared_projection
{
    inline constexpr int kind_id = 125;
    inline constexpr int hidden = 2048;
    inline constexpr int qkv_channels = 12288;
    inline constexpr int beta_channels = 64;

    int buffer_floats();
    bool supports(ggml_backend_t backend, const ggml_tensor* input, const ggml_tensor* qkv, const ggml_tensor* beta);
    void compute(ggml_tensor* dst, ggml_backend_t backend);
}
