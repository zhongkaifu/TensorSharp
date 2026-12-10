// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#pragma once

#include "ggml-backend.h"

namespace tsg_hc_read
{
    constexpr int kind = 96;
    constexpr int scatter_kind = 97;
    constexpr int up_gemv_kind = 114;
    constexpr int prefill_norm_kind = 120;
    constexpr int thin_q6_up_kind = 124;
    constexpr int hidden = 2048;
    constexpr int groups = 4;
    constexpr int rank = 256;
    constexpr int max_rows = 16;
    constexpr int min_rows = 9;
    constexpr int min_prefill_rows = 128;
    constexpr int max_prefill_rows = 4096;
    constexpr int width = hidden * groups;
    constexpr int down_chunk = 256;
    constexpr int down_splits = width / down_chunk;

    // The first two regions are the F32 graph results. The remaining storage belongs to the custom node
    // so concurrently retained CUDA graphs have independent scratch and capture needs no allocation.
    constexpr int inject_offset = hidden * max_rows;
    constexpr int down_offset = inject_offset + groups * max_rows;
    constexpr int lo_offset = down_offset + down_splits * max_rows * rank;
    constexpr int prepared_read_floats = lo_offset + max_rows * rank / 2;
    constexpr int inject_part_offset = prepared_read_floats;
    constexpr int norm_offset = inject_part_offset + max_rows * groups * groups;
    constexpr int buffer_floats = norm_offset + max_rows * width / 2;

    // The scatter project's residual view occupies the beginning of this buffer. The following read consumes
    // the two private tails when it uses the same F32 gamma and BF16 injection weight.
    constexpr int scatter_inject_part_offset = max_rows * width;
    constexpr int scatter_norm_offset = scatter_inject_part_offset + max_rows * groups * groups;
    constexpr int scatter_buffer_floats = scatter_norm_offset + max_rows * width / 2;

    bool supported(ggml_backend_t backend);
    bool thin_q6_up_supported(ggml_backend_t backend);
    int thin_q6_up_floats(int tokens);
    void compute(ggml_tensor* dst, ggml_backend_t backend);
}
