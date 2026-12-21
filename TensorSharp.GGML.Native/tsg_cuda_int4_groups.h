// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// GraphProgram.TokenInt8Activations on ggml_cuda (sm_80 and newer): the products of packed group-256 INT4 weights
// (tsg_int4_groups.h) with each group of 256 of a token's activations rounded to int8 against its own peak, on the int8 tensor
// cores. Kernels, the packed layout and the arithmetic: tsg_cuda_int4_groups.cuh.
//
// The fused-op backend launches the nodes the graph builder emits for them on ggml-cuda's stream (ggml_ops_dsv4_fused.cu):
// TSG_GRAPH_INT8_TOKENS writes the tokens' codes, once for every product of the same tokens, into compute memory;
// TSG_GRAPH_INT4_PRODUCT multiplies by them, and products of one codes node that stand next to each other share a launch (a
// small matrix beside large ones then costs its tiles, not a kernel); TSG_GRAPH_INT4_GATED_PRODUCT is a gate and an up
// product under a SwiGLU and writes the activated rows alone.
//
// One tensor-core GEMM serves every step, a lone token's too: the weights are read whole at least once a step, and it streams
// them at 90% of the memory's rate. RTX A5000 (768 GB/s), eng/validation/CudaW4a8, milliseconds for the products of
// Muse-Glimmer 1.5 30B's 52 layers with the tokens' rounding, against ggml-cuda's products of the Q4_K matrices:
//
//   tokens        1     8    16    32    64   128    512   2048
//   packed     20.2  20.4  20.6  21.7  28.5  54.9    200    740
//   ggml-cuda  22.1  24.3  26.2  41.6  59.1  98.5    351   1329
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels run on this backend: ggml-cuda's, on a device with int8 tensor cores for them, unless TS_GROUPED_INT4=0.
bool cuda_int4_available(ggml_backend* backend);

// Bytes of the packed copy of a matrix [K, N] (K a multiple of 256, N of 32).
std::size_t cuda_int4_packed_bytes(std::int64_t K, std::int64_t N);

// Packs the Q4_K matrix [K, N] at the device address `q4k` into `packed` (cuda_int4_packed_bytes) on the calling thread's own
// stream, and waits for it. False when a block holds more than one (scale, min) pair.
bool cuda_int4_pack(ggml_backend* backend, const void* q4k, void* packed, std::int64_t K, std::int64_t N);

// Bytes of the codes of M tokens of K values: TSG_GRAPH_INT8_TOKENS's I8 result.
std::int64_t cuda_int8_tokens_bytes(std::int64_t K, std::int64_t M);

// The nodes' launches. cuda_int4_products launches nodes[0] and the products of its codes that follow it directly, of `count`
// nodes; returns how many it launched.
void cuda_int8_tokens(ggml_tensor* node, ggml_backend* backend);
int cuda_int4_products(ggml_tensor* const* nodes, int count, ggml_backend* backend);
void cuda_int4_gated(ggml_tensor* node, ggml_backend* backend);
} // namespace tsg
