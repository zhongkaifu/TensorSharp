// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once

#include <cstdint>

#include "ggml-backend.h"

inline constexpr int TSG_CUDA_GREEDY_TILE = 4096;
inline constexpr int TSG_CUDA_GREEDY_MAX_ROWS = 64;
inline constexpr int TSG_CUDA_GREEDY_HEAD = 104;

// I32 slots. The first slots hold the selected ids, followed by aligned float/id pairs.
inline int64_t tsg_cuda_greedy_head_slots(int64_t vocab, int64_t rows)
{
    const int64_t tiles = (vocab + TSG_CUDA_GREEDY_TILE - 1) / TSG_CUDA_GREEDY_TILE;
    return ((rows + 1) & ~int64_t{1}) + 2 * rows * tiles;
}

void tsg_cuda_greedy_head_compute(ggml_tensor* dst, ggml_backend_t backend);
