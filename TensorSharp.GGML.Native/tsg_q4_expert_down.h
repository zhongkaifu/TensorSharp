// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#pragma once

#include "ggml-backend.h"

namespace tsg_q4_expert_down
{
    inline constexpr int quantize_kind = 122;
    inline constexpr int down_kind = 123;
    inline constexpr int c1_gate_up_kind = 126;
    inline constexpr int inner = 512;
    inline constexpr int hidden = 2048;
    inline constexpr int routes = 8;
    inline constexpr int expert_count = 256;
    inline constexpr int q8_values = 32;
    inline constexpr int q8_bytes = 36;

    inline int scratch_bytes(int rows) { return inner / q8_values * q8_bytes * routes * rows; }
    bool supports(ggml_backend_t backend, const ggml_tensor* experts, const ggml_tensor* input, const ggml_tensor* ids);
    void quantize(ggml_tensor* dst, ggml_backend_t backend);
    void gate_up(ggml_tensor* dst, ggml_backend_t backend);
    void compute(ggml_tensor* dst, ggml_backend_t backend);
}
