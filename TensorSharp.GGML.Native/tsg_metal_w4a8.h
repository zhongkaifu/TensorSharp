// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// GraphProgram.TokenInt8Activations on ggml_metal: a program's products of INT4 weights quantized in groups of 256 (the
// packed copies of tsg_int4_groups.h) with each token's activations rounded to int8, every 256 against their own peak, on int8 x int4
// tensor-API GEMMs (the M5 GPU's neural accelerators), a one-token step's on the shader cores. Kernels in
// tsm/kernels/tsg_w4a8.metal, which states the arithmetic. ggml is not changed: a product is a node of TensorSharp's own
// (TSG_GRAPH_INT4_PRODUCT), encoded between the stretches of ggml's nodes (tsg::NodeOffload).
//
// Measured on an M5 Pro (20-core GPU) at Muse-Glimmer 1.5 30B's shapes: 54 to 58 TOPS from 512 tokens (ggml-metal's mul_mm of
// the same weights 20), and 265 GB/s of weights from 2 to 16 tokens, 275 at one (a 16-token verify window's products take
// 1.05 times a one-token step's).
#pragma once

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The route runs on this backend: a Metal backend whose device compiles the kernels (an M5-class GPU, or another Metal 4
// device with TS_METAL_TENSOR_ENABLE=1), unless TS_GROUPED_INT4=0.
bool metal_w4a8_available(ggml_backend* backend);

// Encodes a TSG_GRAPH_INT4_PRODUCT node behind what is already encoded; consecutive products share an encoder, which
// metal_w4a8_flush ends (before ggml's next stretch), in the graph's stream when one is open (tsg_metal_stream.h), else in a
// command buffer of its own, submitted then. With `wait`, submits and waits. False (with the last error) when it could not be
// encoded.
bool metal_w4a8_run(ggml_backend* backend, ggml_tensor* node, bool wait);
void metal_w4a8_flush();

// Waits for the route's last command buffer; false when one of them failed on the device since the last call.
bool metal_w4a8_finish();

void metal_w4a8_release_scratch();

// The products of more than 64 tokens encoded so far with both operands in registers (tsg_w4a8_tiles; tests).
long metal_w4a8_tiled();
} // namespace tsg
