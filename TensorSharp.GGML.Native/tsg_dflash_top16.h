// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#pragma once

#include "ggml-backend.h"

namespace tsg_dflash_top16
{
    inline constexpr int kind = 121;
    inline constexpr int vocabulary = 248320;
    inline constexpr int picks = 16;
    inline constexpr int max_rows = 8;
    inline constexpr int threads = 256;
    inline constexpr int keys_per_thread = 8;
    inline constexpr int tile = threads * keys_per_thread;
    inline constexpr int tiles = (vocabulary + tile - 1) / tile;
    static_assert(tiles * picks <= tile);

    // I32 result followed by the graph-owned scratch as 64-bit keys. The result has 16
    // indices per row, so the tail starts at an aligned 64-bit address.
    inline constexpr int storage_indices_per_row = picks + 2 * tiles * picks;

    void compute(ggml_tensor* dst, ggml_backend_t backend);
}
