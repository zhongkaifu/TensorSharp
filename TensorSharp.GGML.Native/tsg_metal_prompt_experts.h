// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt step's routed experts on ggml_metal (TSG_GRAPH_PROMPT_EXPERTS): the gate and up products (or the one up product) of the experts each row picked,
// the activation, the down products, the route weights and the sum of a row's routes, as one node of TensorSharp's own on the Metal 4
// tensor API (the M5 GPU's neural accelerators). A dense Q8_0 shared expert under a gate of its own runs in the same passes, beside the routed ones,
// and is added in the last (its kernels: tsg_metal_step_rows.h). The kernels, tsm/kernels/tsg_prompt_experts.metal, state the arithmetic; those of
// tsg_int8_experts.metal, for programs that take prompts in INT8 (GraphProgram.PromptInt8Activations), round the products' rows to it. ggml is
// not changed: the graph builder puts the node in place of ggml's (try_lower_prompt_experts), and a run encodes it between the
// stretches of ggml's nodes (tsg::NodeOffload), on the encoder that TensorSharp's own nodes share (tsg_metal_encoder.h).
//
// Measured against ggml-metal's kernels (ggml v1.4.0) on an M5 Pro: eng/metal-prompt-bench/README.md.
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

// What the kernels read a stack of experts [K, N, experts] as: gate and up weights of a GLU, the up weights of experts of one projection (a
// clamped squared ReLU between it and the down product), or down weights.
enum class MetalExperts { Gated, Squared, Down };

// Whether they read this stack so: Q8_0, Q4_0, Q2_K to Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or MXFP4. Compiles them on the first
// ask, after metal_prompt_experts_available.
bool metal_prompt_experts_reads(const ggml_tensor* stack, MetalExperts as);

// Whether the node's passes take a shared expert of this type, gate and up [width, inner] and down [inner, width] (a rule over the shape
// alone; where tsg_metal_step.h's dense kernels run).
bool metal_prompt_experts_shares(int type, std::int64_t width, std::int64_t inner);

// The F32 rows of `width` the node holds past its `rows` results: the rows as halves, the plan of the routes and what stands
// between its products, all in the graph's memory. `shared`: the shared expert's inner width, 0 without one.
std::int64_t metal_prompt_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes, std::int64_t experts, std::int64_t shared);

// Whether so many entries of these stacks, up and down products with a clamped squared ReLU between them, are for the INT8 kernels (the node's i2 = 1;
// F32 rows): IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or Q3_K, and enough entries an expert that its weights are decoded once for many. Compiles them
// on the first ask, after metal_prompt_experts_available. And the F32 rows that such a node holds past its results.
bool metal_int8_experts_takes(const ggml_tensor* up, const ggml_tensor* down, std::int64_t rows, std::int64_t routes);
std::int64_t metal_int8_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes, std::int64_t experts);

// Encodes the node on the shared encoder. With `wait`, complete on return (the node profiler). False (with the last error) when it
// could not be encoded, or failed on the device while waiting.
bool metal_prompt_experts_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// The nodes encoded so far, and those of them in INT8 (tests).
long long metal_prompt_experts_count();
long long metal_int8_experts_count();
} // namespace tsg
