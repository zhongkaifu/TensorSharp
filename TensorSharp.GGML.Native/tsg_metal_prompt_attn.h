// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The masked attention of a prompt's rows over F16 key/value caches on ggml_metal's tensor API (tsm/kernels/tsg_prompt_attn.metal,
// which says how): over every cell that a row's mask leaves it, or over the cells that a GGML_OP_TOP_K_MASK chooses for it, without
// that mask. A node of TensorSharp's own (TSG_GRAPH_PROMPT_ATTENTION), encoded with its neighbours (tsg_metal_encoder.h). ggml is not
// changed.
//
// On an M5 Pro (20-core GPU), the ten layers of Qwen4-35B-A3B that choose at most 512 blocks of four cells a row (16 query heads of 256,
// 2 key/value heads): 4,096 rows 46 ms, 4,096 rows behind 4,096 87 ms, on the cells that a prompt's rows chose. ggml-metal's flash
// attention takes 127 ms for the first.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// softmax(q k^T scale + mask) v: q F32 [D, rows, H] and k, v F16 [D, cells, HKV], of any strides.
struct MetalPromptAttention
{
    ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr;
    ggml_tensor *mask = nullptr;                                                                // F16 [cells, rows]
    ggml_tensor *picks = nullptr, *scores = nullptr, *pools = nullptr, *extras = nullptr;       // what a TOP_K_MASK over it chooses by (the last three optional)
};
// The attention under `mask`, which may be such a TOP_K_MASK node.
MetalPromptAttention metal_prompt_attention_of(ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask);

// The kernels run on this backend: a Metal device whose tensor API ggml-metal uses (an M5-class GPU, or another Metal 4 device with
// TS_METAL_TENSOR_ENABLE=1), and TS_METAL_STEP_KERNELS (tsg_metal_step.h) takes them. The second whatever that says.
bool metal_prompt_attention_available(ggml_backend* backend);
bool metal_prompt_attention_runs(ggml_backend* backend);
bool metal_prompt_attention_withdrawn();   // as metal_step_withdrawn (tsg_metal_step.h)

// Whether the kernels take it: D of 64, 128, 192 or 256, H a multiple of HKV of at most 32 times it (16 with picks). From what number
// of rows is the caller's choice.
bool metal_prompt_attention_takes(const MetalPromptAttention& a);

// The rows of the node [D, H, rows + these]: behind the result [D, H, rows] the lists of the chosen cells; 0 without picks.
std::int64_t metal_prompt_attention_rows(const MetalPromptAttention& a);

// Encodes a TSG_GRAPH_PROMPT_ATTENTION node behind what is already encoded. With `wait`, submits and waits. False (with the last error)
// when it could not be encoded.
bool metal_prompt_attention_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the nodes encoded since the process started, all of them or those with picks.
std::int64_t metal_prompt_attention_nodes(bool chosen_cells);
} // namespace tsg
