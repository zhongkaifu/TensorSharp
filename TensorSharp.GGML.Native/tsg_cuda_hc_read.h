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
    constexpr int hidden = 2048;
    constexpr int groups = 4;
    constexpr int rank = 256;
    constexpr int max_rows = 16;
    constexpr int min_rows = 9;
    constexpr int width = hidden * groups;
    constexpr int down_chunk = 256;
    constexpr int down_splits = width / down_chunk;

    // The first two regions are the F32 graph results. The remaining storage belongs to the custom node
    // so concurrently retained CUDA graphs have independent scratch and capture needs no allocation.
    constexpr int inject_offset = hidden * max_rows;
    constexpr int inject_part_offset = inject_offset + groups * max_rows;
    constexpr int norm_offset = inject_part_offset + max_rows * groups * groups;
    constexpr int down_offset = norm_offset + max_rows * width / 2;
    constexpr int lo_offset = down_offset + down_splits * max_rows * rank;
    constexpr int buffer_floats = lo_offset + max_rows * rank / 2;

    bool supported(ggml_backend_t backend);
    void compute(ggml_tensor* dst, ggml_backend_t backend);
}
