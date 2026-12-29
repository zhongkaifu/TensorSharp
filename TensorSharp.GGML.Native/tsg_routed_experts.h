// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The routed experts of a mixture layer without a gate matrix (Mistral 5's), and each row's weighted sum of them, as one node on ggml_cuda
// (tsg_cuda_routed_experts.cu): sum over a row's routes of weight * down(relu(limit tanh(up(x) / limit))^2).
//
// ggml's ops make seven passes of it, with every route's 4,096 activations in memory as floats between them. A decode step of ten routes is so
// short a product (a matrix of 4096 x 768 at two bits is 0.8 MB) that ggml-cuda's kernels spend most of it waiting for one load after another:
// a layer of Mistral 5's experts takes 60 to 76 us on an A40, here 45 to 55, and a prompt's 1,637 rows 3.7 ms here.
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

enum tsg_routed_experts_kind : std::int32_t
{
    // x F32 [hidden, rows], the routes' experts I32 [used, rows], their weights F32 [used rows], the stacks up [hidden, inner, experts] and
    // down [inner, hidden, experts] -> F32 [hidden, rows + cuda_routed_experts_work_rows]: the sums, then room to work in. desc: f0 the limit (0: no tanh),
    // i0 RoutedExperts::alone.
    TSG_ROUTED_EXPERTS = 140,
};

namespace tsg
{
struct RoutedExperts
{
    std::int64_t hidden = 0, inner = 0, experts = 0, rows = 0, used = 0;
    int up = 0, down = 0;          // ggml_type
    bool alone = false;            // every row as a step of its own computes it, however many there are (up to 8 rows are that anyway)
};

#if defined(TSG_GGML_USE_CUDA)
// Whether the kernels take such experts on the backend's device.
bool cuda_routed_experts_take(ggml_backend* backend, const RoutedExperts& of);
// Rows of `hidden` floats behind the sums for the kernels to work in.
std::int64_t cuda_routed_experts_work_rows(ggml_backend* backend, const RoutedExperts& of);
// Launches a node on the stream of a ggml-cuda backend (a desc's cuda_compute).
void cuda_routed_experts_run(ggml_tensor* node, ggml_backend* cuda_backend);
#endif
} // namespace tsg
