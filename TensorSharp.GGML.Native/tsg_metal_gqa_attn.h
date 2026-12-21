// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Grouped-query attention over an F16 cache on ggml_metal's tensor API (tsm/kernels/tsg_gqa_attn.metal, which says why): the
// query heads of a key/value head read it once together, where ggml-metal's kernels read it once a query head and 32 tokens,
// or once a query for a verify window. A node of TensorSharp's own (TSG_GRAPH_GQA_ATTENTION), encoded between the stretches of
// ggml's nodes as the INT4 products are (tsg_metal_w4a8.h). ggml is not changed.
//
// Measured on an M5 Pro (20-core GPU) at Muse-Glimmer's shape (32 query heads, 2 key/value heads, 128 wide), a layer over a
// cache of 20,480 cells: 512 tokens 12.4 ms (17.2 with 32 queries a threadgroup, the tile ggml's kernel has), 16 tokens 0.50 ms.
#pragma once

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels compile on this backend: a Metal backend whose device has the tensor API's matrix units (an M5-class GPU, or
// another Metal 4 device with TS_METAL_TENSOR_ENABLE=1), unless TS_METAL_GQA_ATTENTION=0.
bool metal_gqa_attention_available(ggml_backend* backend);

// Whether the kernels take softmax(q k^T * scale + mask) v: q F32 [128, T, H], k and v F16 [128, cells, HKV] with cells a
// multiple of 64 and H a multiple of HKV of at least twice it, mask null or F16 [cells, >= T].
bool metal_gqa_attention_takes(const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v, const ggml_tensor* mask);

// Encodes a TSG_GRAPH_GQA_ATTENTION node behind what is already encoded, in the graph's stream when one is open
// (tsg_metal_stream.h), else in a command buffer of its own, committed here. With `wait`, on its own, and waits for it. False
// (with the last error) when it could not be encoded.
bool metal_gqa_attention_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Waits for the last command buffer of its own; false when one of them failed on the device since the last call.
bool metal_gqa_attention_finish();

void metal_gqa_attention_release_scratch();
} // namespace tsg
