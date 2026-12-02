// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// --diffusion-products int8 on ggml_metal: a diffusion transformer's wide weight products on int8 tensor-API GEMMs (the
// M5 GPU's neural accelerators), with the CUDA route's arithmetic (tsg_cuda_q4k_gemm.cu, int8_gemm): each weight row and
// each token's activations rounded to int8 against their own peak, exact int32 sums, an F32 result. Kernels in
// tsm/kernels/tsg_w8a8.metal; the work is encoded on ggml-metal's own command queue between the graph's segments
// (tsg::graph_compute_offload with NodeOffload::queued), into the product node's own buffer, so ggml's allocator, hazard
// tracking and queue order everything as if ggml had run the node. ggml is not changed.
//
// Which products: in a WideTokenProducts program (MiniMax-H3-Image's denoiser), a MUL_MAT of a bound Q4_K, Q5_K, Q6_K,
// Q8_0 or BF16 weight [K, N] (K % 128 == 0, N % 64 == 0) and F32 activations of at least `min_rows` tokens. Every other
// product, and every product when the tensor API does not run here, runs as stored; the first of each kind says so once.
//
// A weight's int8 rows are made on its first product and kept on the device, keyed by its data address, while the bytes
// the caller allowed (TSGgml_WideInt8Keep: the diffusion residency plan's share) last; past them a product makes its
// weight's rows into a scratch each time (the same values). They are dropped when weights get new device copies or are
// released, and with the scratch by TSGgml_WideInt8Release (the denoiser's workspace release).
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// TS_DIFFUSION_PRODUCTS is int8 or int8-all (read once, as the CUDA products read it).
bool metal_wide_int8_chosen();

// The int8 route runs on this backend: chosen, a Metal backend, and the tensor-API kernels compile here (an M5-class GPU,
// or TS_METAL_TENSOR_ENABLE=1 on another Metal 4 device). Says once why not when chosen and it cannot.
bool metal_wide_int8_enabled(ggml_backend* backend);

// Whether the route takes the product of weight w and activations x (the build-time view: the operands' types and
// shapes; w must be a bound weight). min_rows <= 0: 1024.
bool metal_wide_int8_takes(const ggml_tensor* w, const ggml_tensor* x, std::int64_t min_rows);

// Whether the route takes this graph node (a MUL_MAT that metal_wide_int8_takes); a declined wide product of a bound
// weight is reported once per format and shape.
bool metal_wide_int8_wants(const ggml_tensor* node, std::int64_t min_rows);

// Encodes the node's product on the backend's queue (behind what is already submitted) and commits it; with `wait`, waits
// for it. False (with the last error) when it could not be encoded; nothing is committed then.
bool metal_wide_int8_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Waits for the route's last command buffer; false when one of them failed on the device since the last call.
bool metal_wide_int8_finish();

// The weights' int8 rows are stale (weights got new device copies or were released): drop them.
void metal_wide_int8_forget();

// Drop the kept rows and the scratch (the denoiser's workspace release, a model's teardown).
void metal_wide_int8_release();
} // namespace tsg
