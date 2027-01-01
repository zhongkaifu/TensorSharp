// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A step's routed experts on ggml_metal: ggml_mul_mat_id over a stack of Q6_K experts (read as the model file holds them:
// nothing is repacked or copied) for the rows of a verify window or a batched step, at most 16. ggml-metal computes every
// (row, route) pair with a mat-vec kernel, which reads an expert again for every row that picks it; this kernel reads an expert
// once for two pairs. The values are ggml-metal's bit for bit (tsm/kernels/tsg_kq.metal says how).
//
// ggml is not changed: a product is a node of TensorSharp's own (TSG_GRAPH_KQ_EXPERTS), encoded between the stretches of
// ggml's nodes (tsg::NodeOffload), in the graph's shared command buffers (tsg_metal_stream.h).
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// Which products the route takes: 0 none; 1 those the kernels were measured faster on (metal_kq_takes_experts), the default
// on a Mac with an M5-class GPU; 2 every shape the kernels compute (tests). TS_METAL_MOE_GROUPED=0 | 1 sets it for any GPU.
// A graph built before a change keeps the nodes it was built with.
void metal_kq_set_mode(int mode);
int metal_kq_mode();

// The route runs on this backend: a Metal backend whose GPU the default is on for (or a mode set), where the kernels compile.
bool metal_kq_available(ggml_backend* backend);

// Whether the route takes a product of routed experts (ggml_mul_mat_id): a stack of experts [K, N] of this ggml type with
// `row_bytes` between an expert's rows, `routes` of them a row, `rows` rows: a rule fixed at build time over the product's
// shape alone. Measured on an M5 Pro against ggml 1.4.0 (eng/metal-kquant-bench): Q6_K rows of at most 512 columns from five
// rows on (1.1-1.3x ggml-metal's kernel); Q4_K, Q5_K and Q8_0 gain nothing.
bool metal_kq_takes_experts(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t routes, std::int64_t rows);

// Encodes a TSG_GRAPH_KQ_EXPERTS node (src[0] the experts [K, N, E], src[1] F32 inputs [K, 1 or routes, M], src[2] I32 ids
// [routes, M]) behind what is already encoded, in the encoder that TensorSharp's nodes share (tsg_metal_encoder.h). With
// `wait`, submits and waits. False (with the last error) when it could not be encoded.
bool metal_kq_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the products encoded since the process started.
std::int64_t metal_kq_products();
} // namespace tsg
