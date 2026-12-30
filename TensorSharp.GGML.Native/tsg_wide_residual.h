// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A residual of three streams with constant weights (Mistral 5's wide residual): GraphFusion.WideWrite, a block's output into every stream,
// and up to two GraphFusion.WideReads of the streams it leaves, the next block's normed inputs, as one node of TensorSharp's own and one
// pass over the rows, on ggml_metal (tsg_metal_wide.mm, tsm/kernels/tsg_wide_residual.metal; no neural accelerators needed) and ggml_cuda
// (tsg_cuda_wide.cu). As ggml's ops a write and a read are some twenty passes over the streams, 36 KB a row each: of 3.9 s for a prompt of
// 1,735 rows on an M5 Pro, 1.2 s went into them; of 0.94 s for 2,048 rows on an A40, 0.22 s.
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

enum tsg_wide_residual_kind : std::int32_t
{
    // The streams [3 n, rows], then the write's one or two block outputs [n, rows], then each read's norm weight [n] -> the streams after the
    // write [3 n, rows], if there is one, and what its reads made of them (tsg_wide_residual::read_at). The object: a tsg_wide_residual.
    TSG_WIDE_RESIDUAL = 137,
};

struct tsg_wide_residual
{
    std::int64_t n = 0, rows = 0;
    int addends = 0;               // 0: no write
    int reads = 0;
    unsigned floats = 0, halves = 0;   // bit i: read i's rows are wanted as floats, as half rows (ggml_metal: tsg_metal_step.h, metal_step_half_rows)
    float most[2] = { -1.0f, -1.0f };  // the largest value that a read can have (under 0: not looked up): half rows hold no more than their range
    std::size_t half_bytes = 0;    // the room a read has for its half rows, behind its floats (0: it makes none)
    float eps = 0.0f;
    float keep[3] = {}, add[3] = {}, read[2][3] = {};

    // Where the node keeps its parts, in bytes: the streams, then each read's rows.
    std::size_t row_bytes() const { return static_cast<std::size_t>(n * rows) * sizeof(float); }
    std::size_t read_at(int i) const { return (addends != 0 ? 3 * row_bytes() : 0) + static_cast<std::size_t>(i) * (row_bytes() + half_bytes); }
    std::size_t halves_at(int i) const { return read_at(i) + row_bytes(); }
    std::size_t bytes() const { return read_at(reads); }
};

namespace tsg
{
constexpr std::int64_t kWideStreams = 3, kWideMostHidden = 8192;
// The shape of the residuals that the kernels take.
inline bool wide_residual_takes(std::int64_t hidden, std::int64_t streams)
{
    return streams == kWideStreams && hidden >= 4 && hidden % 4 == 0 && hidden <= kWideMostHidden;
}

#if defined(TSG_GGML_USE_METAL)
// The kernel compiles on this backend's device, and TS_METAL_STEP_KERNELS takes it (tsg_metal_step.h's METAL_STEP_HC).
bool metal_wide_available(ggml_backend* backend);
// tsg_wide_residual::half_bytes for these rows: 0 where they are too few for dense products to take them as halves.
std::size_t metal_wide_half_bytes(std::int64_t hidden, std::int64_t rows);
bool metal_wide_run(ggml_backend* backend, ggml_tensor* node, bool wait);
std::int64_t metal_wide_nodes();   // diagnostics: encoded since the process started
#endif
#if defined(TSG_GGML_USE_CUDA)
// Launches a node on the stream of a ggml-cuda backend (a desc's cuda_compute).
void cuda_wide_run(ggml_tensor* node, ggml_backend* cuda_backend);
#endif
} // namespace tsg
