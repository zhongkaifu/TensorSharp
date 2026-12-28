// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The small stages of a DFlash2 drafter's block on ggml_metal, as nodes of TensorSharp's own (tsm/kernels/tsg_draft.metal): the dynamic
// grouped convolutions (GraphFusion.DFlashConv) and the greedy walk through the candidates' lattice (GraphFusion.DFlashSelectorWalk).
// They run on every Apple GPU that ggml-metal runs on, in the encoder that TensorSharp's nodes share (tsg_metal_encoder.h).
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels compile on this backend's device, and TS_METAL_STEP_KERNELS (tsg_metal_step.h) takes them.
bool metal_draft_available(ggml_backend* backend);

// Whether they take a convolution of this shape, or a walk of `k` candidates of `rank` values a position.
bool metal_draft_takes_conv(std::int64_t hidden, std::int64_t taps, std::int64_t group);
bool metal_draft_takes_walk(std::int64_t k, std::int64_t rank);

// Encodes one of the nodes behind what is already encoded. With `wait`, submits and waits. False (with the last error) when it could
// not be encoded.
bool metal_draft_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the nodes encoded since the process started.
std::int64_t metal_draft_nodes();
} // namespace tsg
