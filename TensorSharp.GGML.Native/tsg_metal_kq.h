// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A step's routed experts on ggml_metal: ggml_mul_mat_id over a stack of Q8_0, Q4_K, Q5_K or Q6_K experts (read as the model
// file holds them: nothing is repacked or copied) for the 2 to 16 rows of a verify window or a batched decode step, every
// expert the step picks read once for all the (row, route) pairs that pick it. ggml-metal's mat-vec kernels read an expert
// once a pair. Kernels and their arithmetic (ggml-metal's few-row F32 one): tsm/kernels/tsg_kq.metal. A pair's bits do not
// depend on the pairs beside it.
//
// ggml is not changed: a product is a node of TensorSharp's own (TSG_GRAPH_KQ_EXPERTS), encoded between the stretches of
// ggml's nodes (tsg::NodeOffload), in the graph's shared command buffers (tsg_metal_stream.h).
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// Off by default (measured on an M5 Pro, Qwen4-35B-A3B UD-Q4_K_XL, 2026-12-24): a verify window's pairs pick 1.3 (2 rows)
// to 2.1 (8 rows) times as many experts as are distinct and the kernels read the distinct ones in less GPU time than
// ggml-metal reads the pairs, but a step was 2.5-4 ms SLOWER at 2-5 rows and level at 8. The suspected cause, not
// isolated yet: a graph with nodes of TensorSharp's own runs through the Metal stream, whose stretches are encoded on the
// calling thread (eng/metal-kquant-bench/README.md has the numbers).
// TS_METAL_MOE_GROUPED=matrix | rows (or metal_kq_set_mode) turns a kernel on.
//
// The route runs on this backend: a Metal backend whose GPU lays simdgroup matrices out as the matrix kernel reads them
// (checked once on the device), with a kernel turned on.
bool metal_kq_available(ggml_backend* backend);

// The kernel that takes a step's experts: 0 none (the default), 1 the matrix kernel (up to eight pairs of an expert in one
// pass of simdgroup matrices; ggml-metal's few-row arithmetic), 2 the per-row kernel (a lane a weight row; ggml-metal's
// mat-vec accuracy). For tests and measurements; a graph built before a change keeps the nodes it was built with.
void metal_kq_set_mode(int mode);
int metal_kq_mode();

// Whether the route takes a product of routed experts (ggml_mul_mat_id): a stack of experts [K, N] of this ggml type with
// `row_bytes` between an expert's rows, `routes` of them a row, `rows` rows: the build-time rule, a function of the
// product's shape alone (fixed, never timed at run time).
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
