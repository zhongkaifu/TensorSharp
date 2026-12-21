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
// ggml_cuda's copies are laid out for its tensor cores and shared memory instead: 4288 bytes a chunk (134 a group), without
// the sums (tsg_cuda_int4_groups.cuh). They are packed on the device, from Q4_K bytes that are there only while it runs.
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

// A gate and an up matrix of one shape (TSG_GRAPH_INT4_GATED_PRODUCT).
struct Int4Pair
{
    const Int4Groups* gate = nullptr;
    const Int4Groups* up = nullptr;
};

// Whether the backend has kernels that read the packed copies.
bool int4_groups_available(ggml_backend* backend);

// The packed copy of the Q4_K matrix [K, N] a graph's weight leaf binds under `key` (its host bytes, or a cache key that
// resolves to them), made on first use and kept until it is forgotten. Null for a matrix that is not all groups of 256 or not
// whole tiles, and where the device has no room (said once): the product then runs as the backend runs Q4_K. On ggml_cuda also
// for a weight whose Q4_K bytes are on a device already (a tensor-parallel rank's slice, uploaded so by its loader): a second
// copy would double it, and its host bytes may be gone or never have been there.
std::shared_ptr<const Int4Groups> int4_groups_of(ggml_backend* backend, const void* key, std::int64_t K, std::int64_t N);

// For a loader that writes the model files' bytes to the device itself (ggml_ops_weight_files.cpp). Whether a weight of this
// type and shape is one it may hand over, and the handing over: `q4k` holds the matrix's Q4_K bytes on the device and is the
// caller's again when this returns. False (nothing kept) for a matrix that is not all groups of 256, or without device memory for
// the copy.
bool int4_groups_takes_device_bytes(ggml_backend* backend, int type, std::int64_t K, std::int64_t N);
bool int4_groups_from_device_bytes(ggml_backend* backend, const void* key, std::int64_t K, std::int64_t N, const void* q4k);

// The weights under these keys were released, or their bytes changed. A graph that still holds a copy keeps it alive.
void int4_groups_forget(const void* key);
void int4_groups_forget_ranges(const std::vector<std::pair<std::uintptr_t, std::uintptr_t>>& spans);
void int4_groups_clear();
// The packed copies held, and their device bytes.
int int4_groups_census(std::int64_t& bytes);
} // namespace tsg
