// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt's dense products in INT8 on ggml_metal, for the programs that ask for it (GraphProgram.PromptInt8Activations): the rows rounded once, 32
// inputs a scale, for every matrix that reads them, and products of 32 rows by 32 columns on the neural accelerators of an M5
// (tsm/kernels/tsg_int8_rows.metal tells how). For Q4_K, Q5_K and IQ4_XS matrices they take half the time of ggml-metal's products in halves
// (19.5, 18.6 and 14 to 15 TMAC/s against 9.7 to 10.5 on an M5 Pro of 20 cores).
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
    // relu(f0 tanh(y / f0))^2, as rounded rows of N values, I8 [metal_int8_bytes(N, rows)].
    TSG_METAL_INT8_DENSE = 142,
};

namespace tsg
{
// The rows from which on a product is one of these: more than any step that has to agree with a decode step's has.
constexpr std::int64_t kMetalInt8Rows = 17;

std::int64_t metal_int8_bytes(std::int64_t width, std::int64_t rows);

// The kernels run on this backend: an M5-class GPU, or another Metal 4 device with TS_METAL_TENSOR_ENABLE=1.
bool metal_int8_available(ggml_backend* backend);

// Whether they take this matrix, with the bounded square behind it (`squared`) or without. Compiles the kernel on the first ask, after
// metal_int8_available.
bool metal_int8_takes(const ggml_tensor* w, bool squared);

bool metal_int8_run(ggml_backend* backend, ggml_tensor* node, bool wait);
std::int64_t metal_int8_products();   // diagnostics: encoded since the process started
} // namespace tsg
