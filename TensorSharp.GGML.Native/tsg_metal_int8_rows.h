// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt's dense products in INT8 on ggml_metal, for the programs that ask for it (GraphProgram.PromptInt8Activations): the rows rounded once, 32
// inputs a scale, for every matrix that reads them, and products of 32 rows by 32 columns on the neural accelerators of an M5
// (tsm/kernels/tsg_int8_rows.metal tells how). A chunk of many rows reads a matrix unpacked once for all of them. On an M5 Pro of 20 cores and
// 4,096 rows, the unpacking counted: Q8_0 26 TMAC/s against 15 in halves (tsg_metal_step.h); Q4_K and Q5_K 24, IQ4_XS 25 against 10 in ggml-metal's.
//
// The rounding moves a product by about 0.7% of its size (random rows; ggml-cuda and ggml-cpu round every K-quant product alike), which is
// why a family opts in, and why only prompts take it: a verify window has to give what plain decode steps give.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

enum tsg_metal_int8_rows_kind : std::int32_t
{
    // F32 rows src[0] [K, rows], whatever lies between them -> their rounded form, I8 [metal_int8_bytes(K, rows)].
    TSG_METAL_INT8_ROWS = 141,
    // Matrix src[0] [K, N] and i0 rounded rows src[1] of K values -> F32 [N, rows]; with a limit f0 > 0 the product's bounded square,
    // relu(f0 tanh(y / f0))^2, as rounded rows of N values, I8 [metal_int8_bytes(N, rows)]. src[2], where there is one: the matrix's planes.
    TSG_METAL_INT8_DENSE = 142,
    // Matrix src[0] -> its planes, I8 [metal_int8_planes_bytes(src[0])].
    TSG_METAL_INT8_PLANES = 146,
};

namespace tsg
{
// The rows from which on a product is one of these: more than any step that has to agree with a decode step's has.
constexpr std::int64_t kMetalInt8Rows = 17;

std::int64_t metal_int8_bytes(std::int64_t width, std::int64_t rows);
std::int64_t metal_int8_planes_bytes(const ggml_tensor* w);

// The kernels run on this backend: an M5-class GPU, or another Metal 4 device with TS_METAL_TENSOR_ENABLE=1.
bool metal_int8_available(ggml_backend* backend);

// Whether they take this matrix for so many rows, with the bounded square behind it (`squared`) or without. Compiles the kernels on the first ask,
// after metal_int8_available.
bool metal_int8_takes(const ggml_tensor* w, std::int64_t rows, bool squared);
// Whether that product reads the matrix's planes: rows enough to pay for them, or a format whose tile reads nothing else.
bool metal_int8_unpacks(const ggml_tensor* w, std::int64_t rows);

bool metal_int8_run(ggml_backend* backend, ggml_tensor* node, bool wait);
// Diagnostics, since the process started: the products encoded, or the matrices unpacked for them.
std::int64_t metal_int8_products();
std::int64_t metal_int8_matrices();
} // namespace tsg
