// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A step's routed experts on ggml_metal: ggml_mul_mat_id over a stack of Q5_K or Q6_K experts (read as the model file holds
// them: nothing is repacked or copied) for the 1 to 16 rows of a decode step, a verify window or a batched step. ggml-metal
// computes every (row, route) pair with a mat-vec kernel, which leaves half of its lanes idle over a Q5_K row of at most 512
// columns and reads an expert again for every row that picks it; these kernels use all lanes and read an expert once for two
// pairs. The values are ggml-metal's bit for bit (tsm/kernels/tsg_kq.metal says how).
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
// shape alone. Measured on an M5 Pro (eng/metal-kquant-bench): Q5_K rows of at most 512 columns from one row on (1.8-2.5x
// ggml-metal's kernel), wider ones from five (1.1-1.2x), Q6_K rows of at most 512 columns from three (1.2-1.4x); Q4_K and
// Q8_0 gain nothing.
bool metal_kq_takes_experts(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t routes, std::int64_t rows);

// Encodes a TSG_GRAPH_KQ_EXPERTS node (src[0] the experts [K, N, E], src[1] F32 inputs [K, 1 or routes, M], src[2] I32 ids
// [routes, M]) behind what is already encoded; consecutive products share an encoder, which metal_kq_flush ends (before
// ggml's next stretch), in the graph's stream when one is open (tsg_metal_stream.h), else in a command buffer of its own,
// submitted then. With `wait`, submits and waits. False (with the last error) when it could not be encoded.
bool metal_kq_run(ggml_backend* backend, ggml_tensor* node, bool wait);
void metal_kq_flush();

// Waits for the route's last command buffer; false when one of them failed on the device since the last call.
bool metal_kq_finish();

// Diagnostics: the products encoded since the process started.
std::int64_t metal_kq_products();
} // namespace tsg
