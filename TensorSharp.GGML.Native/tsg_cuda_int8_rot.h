// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Rotated INT8 weights (tsg_int8_rot.h) on ggml_cuda, sm_80 and newer: the kernels that make a weight's rotated rows on
// the device from its stored bytes, the kernel that rotates and rounds the tokens of a product's input in one pass, and the
// int8 tensor-core product with the scales in its epilogue (tsg_cuda_int8_mma.cuh). All on ggml-cuda's own stream, so
// nothing waits between them and the graph's other nodes.
//
// One kernel, rotq_rows, serves both operands: a block per row loads the row's K values into shared memory (a token's F32
// values, or their SwiGLU; a weight row dequantized from its Q4_K, Q5_K, Q6_K or Q8_0 blocks as ggml dequantizes them, or
// from F16 / BF16 / F32), runs the block Hadamard rotation there as radix-4 butterflies (four passes for a block of 256),
// reduces the peak and writes the int8 codes. A row is read once and nothing F32 of it is written.
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
struct Int8Rot;

// The kernels run on this backend: ggml-cuda's, on a device with int8 tensor cores for them (sm_80 or newer).
bool cuda_int8_rot_available(ggml_backend* backend);

// Whether the device dequantizes this ggml type itself (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K); other types are made on
// the host (tsg_int8_rot.cpp).
bool cuda_int8_rot_converts(int type);

// The widest row (K) the device's shared memory holds for the rotation.
std::int64_t cuda_int8_rot_max_k(ggml_backend* backend);

// The rows of the stored weight [K, N] at the device address `stored`, rotated in blocks of `group` and rounded: codes
// [N, K] and peaks [N] (F32 bits) at device addresses. Waits for it. False when a kernel could not run.
bool cuda_int8_rot_convert(ggml_backend* backend, int type, const void* stored, std::int64_t K, std::int64_t N, int group,
                           void* codes, void* peaks);

// The nodes' launches (ggml_ops_dit_offload.cpp): H3_FUSED_I8ROT_TOKENS over src[0] (F32 rows of K, or 2K with swiglu) and
// H3_FUSED_I8ROT_GEMM over src[0] (a tokens node) and `weight`. False when the launch failed.
bool cuda_int8_rot_tokens(ggml_backend* backend, ggml_tensor* node, int group, bool swiglu);
bool cuda_int8_rot_gemm(ggml_backend* backend, ggml_tensor* node, const Int8Rot* weight);

// A LoRA'd projection in the form: the product of H3_FUSED_I8ROT_GEMM with the update added, unmerged, by the product's
// own kernel (tsg_cuda_int8_mma.cuh's extension): the node's src[1] is x (the F32 rows the tokens were made from, read
// through their SwiGLU with `swiglu`), then (down, up) per part, down [K, rank] and up [rank, slot_rows] in ggml's order
// (F16 or F32), part i updating the weight rows of the i-th slot set in `mask`. The activations and the factors go to
// BF16, the shrink s = down act is rounded to BF16 from F32 sums (cuBLAS, on ggml-cuda's stream), and sum_r s up
// accumulates in F32 onto the scaled int8 product: the update never meets a weight row's rounding.
bool cuda_int8_rot_lora_takes(std::int64_t N, std::int64_t slot_rows, int mask, const std::int64_t* ranks, int nparts);
bool cuda_int8_rot_gemm_lora(ggml_backend* backend, ggml_tensor* node, const Int8Rot* weight, int mask, std::int64_t slot_rows,
                             bool swiglu);

// Frees the LoRA route's scratch and cuBLAS handles (the pipeline's workspace release).
void cuda_int8_rot_release();
} // namespace tsg
