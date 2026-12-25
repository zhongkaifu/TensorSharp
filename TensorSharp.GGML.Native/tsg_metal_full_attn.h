// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Full attention on ggml_metal's tensor API: every row over every key, without a mask, as the towers of pictures and sound compute it
// (tsm/kernels/tsg_full_attn.metal, which says why). A node of TensorSharp's own (TSG_GRAPH_FULL_ATTENTION), encoded with its
// neighbours (tsg_metal_encoder.h). It rounds the keys and values to halves itself, so it reads what a cast to F16 would have read.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels run on this backend: a Metal device whose tensor API ggml-metal uses (an M5-class GPU, or another Metal 4 device with
// TS_METAL_TENSOR_ENABLE=1), and TS_METAL_STEP_KERNELS (tsg_metal_step.h) takes them. The second whatever that says.
bool metal_full_attention_available(ggml_backend* backend);
bool metal_full_attention_runs(ggml_backend* backend);

// The rows [D, cells, heads] behind a cast to F16 that is all their graph wants of them, F32 with any strides; else the tensor itself.
const ggml_tensor* metal_full_attention_operand(const ggml_tensor* rows);

// Whether the kernels take softmax(q k^T scale) v: q F32 [D, rows, H], k and v F16 or F32 [D, cells, HKV], H a multiple of HKV,
// D of 64, 72, 80, 96 or 128. From what number of rows is the caller's choice.
bool metal_full_attention_takes(const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v);

// The rows of the node [D, H, rows + these]: behind the result [D, H, rows] the keys and values as halves.
std::int64_t metal_full_attention_rows(const ggml_tensor* q, const ggml_tensor* k);

// Encodes a TSG_GRAPH_FULL_ATTENTION node behind what is already encoded. With `wait`, submits and waits. False (with the last error)
// when it could not be encoded.
bool metal_full_attention_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the nodes encoded since the process started.
std::int64_t metal_full_attention_nodes();
} // namespace tsg
