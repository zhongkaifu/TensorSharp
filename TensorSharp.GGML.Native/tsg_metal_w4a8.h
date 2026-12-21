// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// GraphProgram.TokenInt8Activations on ggml_metal: a program's products of INT4 weights quantized in groups of 256 (Q4_K
// matrices whose blocks each hold one scale and one offset, which is how a group-256 quantization-aware-trained checkpoint is
// stored losslessly) with each token's activations rounded to int8 against its own peak, on int8 x int4 tensor-API GEMMs (the
// M5 GPU's neural accelerators). Kernels in tsm/kernels/tsg_w4a8.metal, which states the arithmetic. The weights are read
// where they are: no second copy. ggml is not changed: a product the route takes stays a MUL_MAT of the graph, encoded on
// ggml-metal's own queue between the stretches of ggml's nodes (tsg::NodeOffload), and one it declines runs as ggml runs it.
//
// Measured on an M5 Pro (20-core GPU) at Muse-Glimmer 1.5 30B's shapes: 42-46 TOPS from 128 tokens (ggml-metal's mul_mm of
// the same weights 20), and 200-215 GB/s of weights at 16 tokens as at 8 (a 16-token verify window costs what an 8-token one
// does).
#pragma once

#include <unordered_set>
#include <vector>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The route runs on this backend: a Metal backend whose device compiles the kernels (an M5-class GPU, or another Metal 4
// device with TS_METAL_TENSOR_ENABLE=1).
bool metal_w4a8_available(ggml_backend* backend);

// The node is a product the kernels can compute, by types and shapes: MUL_MAT of a Q4_K matrix leaf [K, N] (K % 256 == 0,
// N % 64 == 0) and at least kMetalW4a8MinRows tokens of plain F32 rows, into plain F32 rows.
bool metal_w4a8_shape(const ggml_tensor* node);

// Of the products in `nodes` (metal_w4a8_shape, their weights bound to device memory), those whose weights are group-256
// INT4 matrices. A weight is read once, on the device, and the answer is kept by its address (with one correction a weight
// row: 4 bytes in 144 K / 256).
std::unordered_set<const ggml_tensor*> metal_w4a8_take(ggml_backend* backend, const std::vector<ggml_tensor*>& nodes);

// Encodes the node's product behind what is already submitted; consecutive products share a command buffer, which
// metal_w4a8_flush submits (before ggml's next stretch). With `wait`, submits and waits. False (with the last error) when it
// could not be encoded.
bool metal_w4a8_run(ggml_backend* backend, ggml_tensor* node, bool wait);
void metal_w4a8_flush();

// Waits for the route's last command buffer; false when one of them failed on the device since the last call.
bool metal_w4a8_finish();

// Weights were released: what is known of them goes (another may take their addresses), and the scratch.
void metal_w4a8_forget();
void metal_w4a8_release_scratch();
} // namespace tsg
