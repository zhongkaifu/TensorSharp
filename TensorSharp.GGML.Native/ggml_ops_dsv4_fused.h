// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ---------------------------------------------------------------------------
// Fused DeepSeek V4 (Flash) ops, injected into the ggml graph as
// GGML_OP_CUSTOM nodes and executed by a small TensorSharp-owned ggml-backend
// that launches CUDA kernels on the paired ggml-cuda backend's stream. This
// keeps all custom-kernel work inside the TensorSharp native project — the
// vendored ggml tree is used strictly through its public backend API.
//
// Each fused node's op_params carry a ggml_custom_op_params whose userdata
// points at a tsg_dsv4_fused_desc (owned by the graph build result). The
// descs double as the dispatch table for both the CUDA launcher and the CPU
// reference fallback.
// ---------------------------------------------------------------------------

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

enum tsg_dsv4_fused_kind : int32_t
{
    TSG_DSV4_FUSED_COMPRESS      = 1,
    TSG_DSV4_FUSED_ATTN_PREP     = 2,
    TSG_DSV4_FUSED_ATTN_FINISH   = 3,
    TSG_DSV4_FUSED_MOE_TOPK      = 4,
    TSG_DSV4_FUSED_MOE_WEIGHTS   = 5,
    TSG_DSV4_FUSED_EXPERT_REDUCE = 6,
    TSG_DSV4_FUSED_SWIGLU_CLAMP  = 7,
    TSG_DSV4_FUSED_HC_GATES      = 8,
    TSG_DSV4_FUSED_TOPK_MASK     = 9,
    TSG_DSV4_FUSED_TOPK_SELECT   = 10,
    TSG_DSV4_FUSED_KGATHER       = 11,
    // F32 contiguous src[0] -> same shape F32, including BF16 rounding.
    // i0: 0=FP8/E8M0 block32, 1=FP4/E8M0 block32, 2=FP4/E4M3 block16.
    TSG_DSV41_FUSED_QUANT        = 12,
    // src[0] F32 [nKV, nt] masked index scores; src[1] I32 positions[nt].
    // dst F32 [ceil(nKV/i0), nt], i0=block size; newest block pinned +inf.
    TSG_DSV41_CANDIDATE_SCORES   = 13,
    // src[0] pooled F32 scores, src[1] I32 top-k block IDs.
    // dst F16 [nKV,nt] additive mask (0/-inf), i0=block size.
    TSG_DSV41_CANDIDATE_MASK     = 14,
    TSG_MATMUL_F32              = 15,
    TSG_MATMUL_ID_F32           = 16,
    TSG_ATTN_F32_PARTIAL        = 17,
    TSG_ATTN_F32_FINISH         = 18,
    TSG_ATTN_F32_SOFTMAX        = 19,
    TSG_ATTN_MASK_COMPACT       = 20,
    TSG_MATMUL_Q8_F32           = 21,
    // Indexed Q2_K/Q4_K gate/up strip; i0=unsplit rows, i1=first row.
    TSG_MATMUL_ID_QUANT_STRIP   = 22,
    TSG_MATMUL_ID_QUANT_PAIR    = 23,
    // Unmasked F32 vision attention. Inputs [D,N,H,B], output [D,H,N,B].
    // Cooperatively stage K/V tiles across queries; softmax stays F32.
    TSG_ATTN_VISION_F32         = 24,
    // 25: retired (the removed Qwen4Exp engine's prefill expert reduce); the number is not reused.
    // V4.1 routed-MoE tensor parallelism: src x[embedding,tokens],
    // weights[1,used,tokens], ids I32[used,tokens] -> dst[embedding,tokens].
    // `object` is the TP executor's layer; on the CUDA backend the node is
    // enqueued across every rank without a host synchronization
    // (device_launch), on the CPU backend it runs host_compute.
    TSG_DSV41_TP_MOE            = 26,
    // MiniMax-M3 sparse attention (ggml_ops_minimax_msa.h): src q, iq, k, v,
    // idx caches, I32 positions -> dst F32 1-D, the [head_dim, n_head, nt]
    // result followed by the CUDA workspace. i0 block, i1 topk, i2 local
    // blocks, i3 index precision, f0 kq scale. The CPU backend runs the
    // node's own callback; CUDA runs desc.cuda_compute.
    TSG_MSA_ATTENTION           = 27,
    // TSG_ATTN_VISION_F32 on tensor cores: F16 Q/K/V operands, F32 scores,
    // softmax and output. Same inputs and output layout.
    TSG_ATTN_VISION_MMA         = 28,
    // A vision-tower linear on tensor cores (tsg_linear_f16): src F16 w [K, N], F32 x [K, T] -> dst F32 1-D, the
    // [N, T] product followed by the F16 copy of x it multiplies. CUDA runs desc.cuda_compute (cuBLAS, F32
    // accumulation); the CPU backend runs the node's own F32 reference.
    TSG_VISION_LINEAR_F16       = 29,
    // TensorSharp's own graph ops, which the graph builder emits for the IR on every backend (ggml has no such op): the
    // CPU backend runs tsg_dsv4_fused_cpu, the fused-op backend the CUDA kernels below, ggml_metal TensorSharp's Metal
    // kernels (tsg_metal_graph_ops.h) and ggml_vulkan tsg_dsv4_fused_cpu on the host. Not DeepSeek's legacy kinds: these
    // stay when kinds 1-14 go.
    // GraphOp.QuantRound: F32 contiguous src[0] -> F32 of its shape, rounded as TSG_DSV41_FUSED_QUANT (dsv41_quant.h);
    // i0 the mode (0 FP8/E8M0 block 32, 1 MXFP4 block 32, 2 NVFP4 block 16).
    TSG_GRAPH_QUANT_ROUND       = 30,
    // GraphOp.PoolMax1d: F32 contiguous src[0] [ne0, rows...] and an optional I32 src[1] (one pin a row) -> F32
    // [ceil(ne0 / i0), rows...]: each block's maximum (fmaxf; a block of -inf stays -inf), the block holding column
    // pins[row] +inf (a negative pin pins nothing).
    TSG_GRAPH_POOL_MAX_1D       = 31,
    // GraphOp.MulMat at GraphProductPrecision.ExactRows on ggml_cuda: a float weight src[0] [K, N] (F32, F16 or BF16,
    // contiguous rows) times F32 columns src[1] [K, C] (contiguous) -> F32 1-D: the product [N, C] first, then (K over more
    // than one part) the parts' products. Every output is reduced in one fixed order whatever C: K in parts of i0 values; in a
    // part lane l of 32 sums its pairs k = 2l, 2l + 1, 2l + 64, 2l + 65, ... in order with fmaf, the lanes then by
    // shuffle-down halving (16, 8, 4, 2, 1); the parts' sums in order. A column's value then does not depend on the columns
    // beside it (a request's on its companions in a step), and a tile of columns reads each weight once
    // (tsg_rows_product_order_f32 is the CPU reference of the same order).
    TSG_GRAPH_ROWS_PRODUCT      = 32,
    // GraphOp.TopK on ggml_cuda over wide rows (more than 1,024 columns, more than one row: where ggml's argsort takes CUB's
    // segmented sort, which reads a count back to the host and so waits for the device mid-graph): F32 contiguous src[0]
    // [ncols, rows] -> I32 [i0, rows], each row's i0 largest values' columns in descending order, equal values by column
    // (the lower first: a stable descending sort's head). A radix select of the i0-th value, then a sort of the picks; no
    // host round trip. i0 <= TSG_TOP_K_MAX.
    TSG_GRAPH_TOP_K             = 33,
};

#define TSG_TOP_K_MAX 2048

// TSG_GRAPH_ROWS_PRODUCT's part size (its i0) and the parts of K values.
#define TSG_ROWS_PRODUCT_PART 2048
static inline int64_t tsg_rows_product_parts(int64_t k, int64_t part) { return (k + part - 1) / part; }

#define TSG_DSV4_FUSED_MAGIC 0x5453445356344655ull  // "TSDSV4FU"

struct tsg_dsv4_fused_desc
{
    uint64_t magic = TSG_DSV4_FUSED_MAGIC;
    int32_t  kind = 0;
    int32_t  i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    int32_t  i4 = 0, i5 = 0;   // kinds that need more integers (Inkling 2's attention)
    float    f0 = 0.0f, f1 = 0.0f;
    // TSG_DSV41_TP_MOE only. Function pointers keep the fused backend free of
    // a link dependency on the TP executor. Neither hook lets an exception out
    // (one a rank graph throws included): the executor records the failure
    // and turns dst into NaNs.
    void *   object = nullptr;
    void   (*host_compute)(void * object, struct ggml_tensor * dst) = nullptr;
    void   (*device_launch)(void * object, struct ggml_tensor * dst, void * cuda_stream, int device) = nullptr;
    // TSG_MSA_ATTENTION only: launches the node on the paired ggml-cuda
    // backend's stream, with the workspace in the node's own tail. Kept a
    // pointer for the same reason as the TP hooks: no link dependency from
    // this backend.
    void   (*cuda_compute)(struct ggml_tensor * dst, ggml_backend_t cuda_backend) = nullptr;
};

// CPU reference implementation (ggml_custom_op_t signature); used when a
// fused node is scheduled onto the CPU backend.
void tsg_dsv4_fused_cpu(struct ggml_tensor * dst, int ith, int nth, void * userdata);

#ifdef TSG_GGML_USE_CUDA
// NVIDIA BF16 GEMM requires Ampere or newer. Check the backend's physical
// device, including virtual-backend mappings, without assuming device zero.
bool tsg_dsv4_cuda_supports_native_bf16(ggml_backend_t cuda_backend);

// Create a fused-op backend bound to `cuda_backend`'s device and stream.
// The returned backend claims GGML_OP_CUSTOM nodes carrying a
// tsg_dsv4_fused_desc AND everything `cuda_backend`'s device supports, so it
// REPLACES that backend in ggml_backend_sched rather than joining it: the
// scheduler then keeps a device's whole subgraph in one split. Ordinary nodes
// are forwarded to `cuda_backend` as graph views and fused nodes launch
// directly, all asynchronously on that backend's stream.
// The cuda_backend must outlive the returned backend.
ggml_backend_t tsg_dsv4_fused_backend_init(ggml_backend_t cuda_backend);
// As above, but nullptr instead of aborting when the device cannot create the backend's private
// cuBLAS handle (no device memory left): for backends made per request or per graph.
ggml_backend_t tsg_dsv4_fused_backend_try_init(ggml_backend_t cuda_backend);

// Diagnostics for TS_DSV4_PERF>=3: how the device subgraph was submitted.
// `views` counts the forwarded runs of ordinary nodes (each one a separate
// ggml-cuda submission, and therefore a separate CUDA-graph launch or capture),
// `fused` the custom kernels launched between them, and `nodes` every node the
// scheduler handed this backend. Reset before a forward, read after it.
struct tsg_dsv4_fused_counters
{
    unsigned long long calls = 0, views = 0, fused = 0, nodes = 0;
    double submit_ms = 0.0;
};
void tsg_dsv4_fused_counters_reset();
tsg_dsv4_fused_counters tsg_dsv4_fused_counters_read();
#endif
