// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The shared expert of an expert layer past 16 rows on ggml_metal (Objective-C++ only): two passes that the node of the layer's routed
// experts (tsg_metal_prompt_experts.h) encodes among its own, over the kernels of a step's dense products (tsg_metal_step.h,
// tsm/kernels/tsg_step_rows.metal).
#pragma once

#include "tsg_metal_common.h"
#include <cstdint>

namespace tsg::metal
{
struct SharedExpert
{
    std::int64_t hidden = 0, inner = 0, rows = 0;          // inner a multiple of 32
    ggml_metal_buffer_id x, scale;                         // the rows as halves, in whole tiles of 32 rows, and what each one's products are multiplied by
    ggml_metal_buffer_id gate, up, down;                   // Q8_0, [hidden, inner] twice and [inner, hidden]
    ggml_metal_buffer_id gated, unit, peak;                // between the passes: halves like the rows, F32 [rows] (ones before the first), U32 [rows] (zeros)
    ggml_metal_buffer_id again;                            // the grid of the first pass's second run, {tiles of rows, 0 until it is wanted, 1}
    ggml_metal_buffer_id out;                              // F32 [hidden, rows]
};
// Whether the kernels take matrices of this shape (a rule over it alone).
bool shared_expert_takes(int type, std::int64_t hidden, std::int64_t inner);
// Each encodes one dispatch on an encoder whose barriers are the caller's. The first pass's second run goes by its grid. Where
// tsg::metal_step_available held for METAL_STEP_DENSE; they throw where a pipeline cannot be made.
void encode_shared_expert_gated(id<MTLComputeCommandEncoder> enc, const SharedExpert& e, bool again);
void encode_shared_expert_down(id<MTLComputeCommandEncoder> enc, const SharedExpert& e);
} // namespace tsg::metal
