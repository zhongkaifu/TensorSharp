// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The device copies of INT4 weights quantized in groups of 256, for the products of GraphProgram.TokenInt8Activations
// (TSG_GRAPH_INT4_PRODUCT). A GGUF stores such a matrix losslessly as Q4_K whose 256-value blocks repeat one (scale, min) pair
// of 6-bit codes eight times. TensorSharp's kernels read a copy packed for them in the matrix's place: nothing of the Q4_K
// bytes goes to the device, and a step streams 135 bytes a group where Q4_K takes 144, in the order the products read them.
//
//   a matrix [K, N]: its tiles of 32 rows in order
//   a tile: its K / 256 groups in order, each a chunk of 4320 bytes:
//     32 pairs of F16 (d, dmin)
//     32 triples of bytes: the 6-bit codes c0 and c1 (a row's scale is d * c0, its offset dmin * c1) and the 12-bit sum of the
//       row's 4-bit codes, S: c0 | (S & 3) << 6, c1 | (S >> 2 & 3) << 6, S >> 4
//     32 rows of 128 bytes of 4-bit codes, in the Q4_K block's order
//
// Measured on an M5 Pro (20-core GPU): a 16-token product reads such tiles at 265 GB/s where it read the same weight's Q4_K
// rows, 3.7 KB apart, at 216.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer;

namespace tsg
{
constexpr int kInt4TileRows = 32;
constexpr std::size_t kInt4ChunkBytes = 32 * 4 + 32 * 3 + 32 * 128;

struct Int4Groups
{
    std::int64_t K = 0, N = 0;
    ggml_backend_buffer* buffer = nullptr;   // the packed matrix alone
    std::size_t bytes = 0;

    Int4Groups() = default;
    Int4Groups(const Int4Groups&) = delete;
    Int4Groups& operator=(const Int4Groups&) = delete;
    ~Int4Groups();
};

// Whether the backend has kernels that read the packed copies.
bool int4_groups_available(ggml_backend* backend);

// The packed copy of the Q4_K matrix [K, N] a graph's weight leaf binds under `key` (its host bytes, or a cache key that
// resolves to them), made on first use and kept until it is forgotten. Null for a matrix that is not all groups of 256 or not
// whole tiles, and where the device has no room (said once): the product then runs as the backend runs Q4_K.
std::shared_ptr<const Int4Groups> int4_groups_of(ggml_backend* backend, const void* key, std::int64_t K, std::int64_t N);

// The weights under these keys were released, or their bytes changed. A graph that still holds a copy keeps it alive.
void int4_groups_forget(const void* key);
void int4_groups_forget_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans);
void int4_groups_clear();
} // namespace tsg
