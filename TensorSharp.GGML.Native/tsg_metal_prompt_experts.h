// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt step's routed experts on ggml_metal (TSG_GRAPH_PROMPT_EXPERTS): the gate and up products of the experts each row picked,
// the activation, the down products, the route weights and the sum of a row's routes, as one node of TensorSharp's own on the Metal 4
// tensor API (the M5 GPU's neural accelerators). The kernels, tsm/kernels/tsg_prompt_experts.metal, state the arithmetic. ggml is
// not changed: the graph builder puts the node in place of ggml's (try_lower_prompt_experts), and a run encodes it between the
// stretches of ggml's nodes (tsg::NodeOffload).
//
// Measured against ggml-metal's kernels (ggml v1.3.0) on an M5 Pro: eng/metal-prompt-bench/README.md.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels run on this backend: a Metal backend whose device compiles them (an M5-class GPU, or another Metal 4 device with
// TS_METAL_TENSOR_ENABLE=1).
bool metal_prompt_experts_available(ggml_backend* backend);

// Test hook: 0 keeps ggml's products (the tests' reference), 1 the default.
void metal_prompt_experts_enable(int on);

// Whether the kernels read this stack of experts [K, N, experts] as gate and up weights, or (`down`) as down weights: Q8_0, Q4_0,
// Q4_K, Q5_K or Q6_K. Compiles them on the first ask, after metal_prompt_experts_available.
bool metal_prompt_experts_reads(const ggml_tensor* stack, bool down);

// The F32 rows of `width` the node holds past its `rows` results: the rows as halves, the plan of the routes and what stands
// between its products, all in the graph's memory.
std::int64_t metal_prompt_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes, std::int64_t experts);

// Encodes the node behind what is already encoded: in the graph's stream when one is open (tsg_metal_stream.h), else in a
// command buffer of its own, submitted. With `wait`, complete on return (the node profiler). False (with the last error) when
// it could not be encoded.
bool metal_prompt_experts_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Waits for the nodes' last command buffer; false when one of them failed on the device since the last call.
bool metal_prompt_experts_finish();

// The nodes encoded so far (tests).
long long metal_prompt_experts_count();
} // namespace tsg
