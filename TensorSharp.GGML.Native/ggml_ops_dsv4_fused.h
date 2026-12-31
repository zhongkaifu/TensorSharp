// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ---------------------------------------------------------------------------
// TensorSharp's own fused ops (first written for DeepSeek V4, now the graph
// builder's, Inkling's, MiniMax's, GLM's and the vision towers'), injected into
// the ggml graph as GGML_OP_CUSTOM nodes and executed by a small
// TensorSharp-owned ggml-backend that launches CUDA kernels on the paired
// ggml-cuda backend's stream. This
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
    // 1-14 and 26: retired with the legacy DeepSeek V4 / V4.1 executors (stage S11 of docs/design/deepseek-unified.md: the
    // compressor, attention prep/finish, MoE top-k/weights/reduce, clamped SwiGLU, hyper-connection gates, top-k mask/select,
    // the raw-cache gather, the trained-cache quantization, the candidate scores and mask, and routed-MoE tensor parallelism);
    // the numbers are not reused.
    TSG_MATMUL_F32              = 15,
    TSG_MATMUL_ID_F32           = 16,
    TSG_ATTN_F32_PARTIAL        = 17,
    TSG_ATTN_F32_FINISH         = 18,
    TSG_ATTN_F32_SOFTMAX        = 19,
    TSG_ATTN_MASK_COMPACT       = 20,
    TSG_MATMUL_Q8_F32           = 21,
    // 22-23: retired (the quantized expert row strips, TSG_MATMUL_ID_QUANT_STRIP and _PAIR, which tensor-parallel
    // shards of the removed Qwen4Exp engine and GLM-5.3 Flash native executor used); the numbers are not reused.
    // Unmasked F32 vision attention. Inputs [D,N,H,B], output [D,H,N,B].
    // Cooperatively stage K/V tiles across queries; softmax stays F32.
    TSG_ATTN_VISION_F32         = 24,
    // 25: retired (the removed Qwen4Exp engine's prefill expert reduce); the number is not reused.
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
    // kernels (tsg_metal_graph_ops.h) and ggml_vulkan tsg_dsv4_fused_cpu on the host.
    // GraphOp.QuantRound: F32 contiguous src[0] -> F32 of its shape, each value BF16-rounded and then rounded to the trained
    // cache quantization of its block (dsv41_quant.h); i0 the mode (0 FP8/E8M0 block 32, 1 MXFP4 block 32, 2 NVFP4 block 16).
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
    // host round trip. i0 <= TSG_TOP_K_MAX. i1 = tsg_top_k_parts > 1: a row's blocks each take the best of a part of its columns,
    // which the node holds behind its results ([i0, rows * (1 + i1)]), and one block the best of those.
    TSG_GRAPH_TOP_K             = 33,
    // A product of GraphProgram.TokenInt8Activations: F32 tokens src[0] [K, M] (strided rows) times the packed group-256 INT4
    // matrix `object` (tsg::Int4Groups [K, N], tsg_int4_groups.h) -> F32 [N, M], each group of 256 of a
    // token's values rounded to int8 against its own peak. A row's value does not depend on M. On ggml_cuda src[0] is a
    // TSG_GRAPH_INT8_TOKENS node, the tokens rounded once for all their products; on ggml_metal a src[1] makes the tokens
    // silu(src[0]) * src[1].
    TSG_GRAPH_INT4_PRODUCT      = 34,
    // Grouped-query attention on ggml_metal (tsg_metal_gqa_attn.h): softmax(q k^T f0 + mask) v, F32 queries src[0] [D, T, H],
    // F16 keys and values src[1], src[2] [D, cells, HKV], an optional F16 mask src[3] [cells, >= T] -> F32 [D, H, T].
    TSG_GRAPH_GQA_ATTENTION     = 35,
    // ggml_cuda: F32 tokens src[0] [K, M] -> their int8 codes, and the codes' scale and sum a group of 256 (I8,
    // tsg_cuda_int4_groups.h).
    TSG_GRAPH_INT8_TOKENS       = 36,
    // ggml_cuda: silu(gate) * up of two INT4 products of the codes src[0] (`object`: tsg::Int4Pair) -> F32 [N, M].
    TSG_GRAPH_INT4_GATED_PRODUCT = 37,
    // ggml_metal (tsg_metal_kq.h): ggml_mul_mat_id of few rows. A stack of Q5_K or Q6_K experts src[0] [K, N, E], F32 inputs
    // src[1] [K, 1 or routes, M] and I32 ids src[2] [routes, M] -> F32 [N, routes, M]; an expert is decoded once for two of the
    // (row, route) pairs that pick it, and every pair has the bits of ggml-metal's own kernel.
    TSG_GRAPH_KQ_EXPERTS        = 38,
    // A prompt step's routed experts on ggml_metal (tsg_metal_prompt_experts.h; no other backend builds the node): F32 rows src[0] [H, T]
    // (or [H, 1, T]; or the F16 half rows of a TSG_GRAPH_HALF_ROWS node), I32 routes src[1] [routes, T], F32 route weights src[2] [1, routes, T], gate and up stacks src[3], src[4]
    // [H, F, experts] of one type, down stack src[5] [F, H, experts] -> F32 [H, T + metal_prompt_experts_rows], the layer's output in its
    // first T rows: the sum over a row's routes, in their order, of weight * down(activation(gate) * up). i0 the activation: 0 SwiGLU,
    // clamped at f0 when positive, 1 GeGLU. With i1 1 (src[0] then half rows) plus sigmoid(x . src[9]) times a dense Q8_0 shared expert's
    // rows, its gate, up and down src[6..8] and the gate's F32 row src[9] [H].
    TSG_GRAPH_PROMPT_EXPERTS    = 39,
    // (40 to 54 are Inkling 2's, tsg_inkling_fused.h; 90 to 152 nodes of ggml_cuda or ggml_metal alone, in headers of their own.)
    // A dense product on ggml_metal's tensor API (tsg_metal_step.h; no other backend builds the node) -> F32 [N, T]: of a few rows, a
    // Q8_0 matrix src[0] [K, N] times F32 rows src[1] [K, T] (strided rows); of more, a Q8_0, Q6_K, F32, F16 or BF16 matrix times the T
    // rows of a TSG_GRAPH_HALF_ROWS node src[1], then i1's (tsg::MetalStepRows) bias and residual, the next sources, and GELU; with
    // i2 > 0 as the TSG_GRAPH_HALF_ROWS node of those T = i2 rows.
    TSG_GRAPH_DENSE_ROWS        = 160,
    // The expert layer of a step of few rows on ggml_metal's tensor API (tsg_metal_step.h; no other backend builds the node): F32 rows
    // src[0] [H, T] (strided rows), src[1] the router: its F32 matrix [H, E] (i2 & 1) or the rows' logits [E, T]; the stacks gate and up
    // src[2], src[3] [H, F, E] of one K-quant and down src[4] [F, H, E]; with i2 & 4 a dense Q8_0 shared expert gate, up, down
    // src[5..7] and its gate's F32 row src[8] [H] -> F32 [H, T + scratch], the layer's output in its first T rows: over a row's i1 most
    // probable experts, in falling order, the sum of weight * down(silu(gate x) * (up x)), plus sigmoid(src[8] x) * the shared expert.
    // i0 T; a weight is the expert's softmax probability, over the picks' sum (at least f0) where i2 & 2, times f1.
    TSG_GRAPH_STEP_MOE          = 161,
    // A hyper-connection's read and write on ggml_metal's tensor API (tsg_metal_step.h; no other backend
    // builds them), i0 the streams' width n, i1 their number hc, i5 the rows T. The read: F32 streams src[0] [hc n, T], gammas src[1]
    // [hc n], down src[2] [hc n, i2], inject src[3] [hc n, hc] and up src[4] [i2, hc n] (Q8_0; past 16 rows also F32, F16, BF16), f0 the
    // norm's eps; i3 1: src[0] is the output of a write whose node has the streams' squares behind it (up to 16 rows), 2: src[0] is the
    // node of a write that leaves halves -> F32 [n, T + scratch], the streams' gated mean in its first T rows (unless i4, past 16 rows, is
    // 2), the write's weights [hc, T] at metal_step_hc_weights_at; with i4 & 2 the mean as the half rows of a TSG_GRAPH_HALF_ROWS node, over
    // the power of two f1, at metal_step_hc_halves_at.
    TSG_GRAPH_STEP_HC_READ      = 162,
    // The write: F32 streams src[0] [hc n, T], or with i3 2 the halves of the write whose node src[0] is, the block's output src[1] [n, T]
    // and weights src[2] [hc, T] -> F32 [hc n, metal_step_hc_write_rows]: the streams plus src[1] * 2 sigmoid(weight / hc) in its first T rows,
    // then every stream's sum of squares [hc, T]. Past 16 rows, without the squares: those rows with i4 & 1, and with i4 & 2 the streams as
    // halves, for a read of eps f0 (the C# side never sees them).
    TSG_GRAPH_STEP_HC_WRITE     = 163,
    // The small stages of a DFlash2 drafter's block on ggml_metal (tsg_metal_draft.h; no other backend builds the nodes). The dynamic
    // grouped convolution of blocks of i0 rows: F32 rows src[0] [K, T], the rows' deltas src[1] [i4, T] and the filter src[2] [K, i1, 2]
    // -> F32 [K, T]; i1 taps, groups of i2 channels, i3 the side (0 the sublayer's input, 1 its output).
    TSG_GRAPH_DRAFT_CONV        = 164,
    // The greedy walk through the lattice of i0 candidates of rank i1 at i2 positions of i3 requests (a position's rows are its
    // requests'): F32 unary scores src[0] and token ids src[1] [i0, i2 i3], the candidates' successor and predecessor rows src[2] and
    // src[3] [i1, i0 i2 i3], the projected rows src[4] [i1, i2 i3] and the anchors' predecessor rows src[5] [i1, i3] -> F32 [i3, 2 i2]:
    // every position's ids, then the probabilities of its choices.
    TSG_GRAPH_DRAFT_WALK        = 165,
    // F32 rows src[0] [K, T] (strided rows) as halves, for the products of more than a few rows (TSG_GRAPH_DENSE_ROWS) -> F16
    // [K, metal_step_half_rows]: the rows in whole tiles of 32, then the F32 scale [T] a row's products are multiplied by. i0 1 or 2: the
    // rows after a layer norm or an RMS norm of eps f0, times src[1] [K] and, given src[2] [K], plus it.
    TSG_GRAPH_HALF_ROWS         = 166,
    // The gated delta-net mixer over the i2 rows T of a prompt, with i0 key heads and i1 value heads of 128 (tsg_metal_step.h; no other
    // backend builds the nodes): the projections' rows src[0] [channels, T] as F32 or F16, alphas src[1] and betas src[2] [i1, T], the
    // convolution's taps src[3] [4, channels], dt src[4] and rates src[5] [i1], its window src[6] [3, channels] and the state src[7]
    // [128, 128, i1], both moved on in place, f0 the norms' eps -> F16 [128 i1, metal_step_gdn_rows]: the recurrence's outputs as its
    // scan leaves them, for TSG_GRAPH_GDN_OUTPUTS alone.
    TSG_GRAPH_GDN_BLOCKS        = 167,
    // Its rows, normed and gated by sigmoid (i2 1: SiLU): such a node src[0], the gates' rows src[1] [128 i0, i1] as F32 or F16 and the norm's
    // weight src[2] [128] -> F32 [128 i0, i1], i0 the value heads and i1 the rows, or F16, behind a sigmoid: the TSG_GRAPH_HALF_ROWS node of
    // those rows (a sigmoid bounds them, which gives their scale).
    TSG_GRAPH_GDN_OUTPUTS       = 168,
    // Attention of every row over every key, without a mask, on ggml_metal (tsg_metal_full_attn.h; no other backend builds the node):
    // softmax(q k^T f0) v of q = src[0] F32 [D, T, H], k = src[1] and v = src[2], F16 or F32 [D, cells, HKV], all of any strides
    // -> F32 [D, H, T + metal_full_attention_rows], the result in the first T rows and the kernels' halves of k and v behind it.
    TSG_GRAPH_FULL_ATTENTION    = 169,
    // Attention of a prompt's rows over F16 caches on ggml_metal (tsg_metal_prompt_attn.h; no other backend builds the node): softmax(q
    // k^T f0 + mask) v of q = src[0] F32 [D, T, H], k = src[1], v = src[2] F16 [D, cells, HKV], of any strides, and the mask src[3]
    // F16 [cells, T]; over the cells of a GGML_OP_TOP_K_MASK over that mask, the operands of it that i3 has a bit for follow: 1 the
    // picks, 2 their scores, 4 the pools they name, 8 a row's further cells. With i2 1 the mask is causal, a row t seeing the cells
    // [i1, i0 + t], and is not read (TSGgml_GraphCausalMasks sets the three at each run). -> F32 [D, H, T +
    // metal_prompt_attention_rows], the result in the first T rows and the lists of the chosen cells behind it.
    TSG_GRAPH_PROMPT_ATTENTION  = 170,
    // The best of an index's pools for each row of a prompt, on ggml_metal (tsg_metal_prompt_picks.h; no other backend builds the node): of
    // GGML_OP_LIGHTNING_INDEXER's scores by its operands, queries src[0] F32 [D, heads, T], keys src[1] F16 or F32 [D, 1, pools], heads'
    // weights src[2] [heads, T] and mask src[3] F16 [pools, T], or with src[4] I32 [pools] the keys in those rows of a table src[1]
    // [D, any]. The mask as TSG_GRAPH_PROMPT_ATTENTION's, by i0, i1 and i2, here of pools of i2 cells. -> I32 [top, T +
    // metal_prompt_picks_rows], in no order, -1 where a row sees fewer than top; what the kernels work with behind the first T rows.
    TSG_GRAPH_PROMPT_PICKS      = 171,
    // GraphFusion.NgramLayer on ggml_metal (tsg_metal_step.h, tsg_step_ngram.metal): the streams src[0] [n * hc, T] with what a row's n-grams
    // add to them, by the products of their embeddings, values src[1] [n, T] and keys src[2] [n * hc, T], the gammas src[3], src[4] and
    // src[5] of the keys', the streams' and the gated values' norms and the taps src[6] [n * hc, taps]; n = i0, hc = i1. Its object, a
    // MetalStepNgram, has the sequences' rows and histories, which move on past the step inside the node. -> F32 [n * hc, T +
    // metal_step_ngram_rows]: the new streams.
    TSG_GRAPH_STEP_NGRAM        = 172,
};

#define TSG_TOP_K_MAX 2048
// The parts of a row of `columns` whose `k` largest TSG_GRAPH_TOP_K looks for (ggml_cuda): more than one for a few of a vocabulary's, over which one
// block a row counts for long (0.76 ms for 32 of 262,144 on an A40).
static inline int tsg_top_k_parts(int64_t columns, int64_t k) {
    const int64_t parts = columns / 16384;
    return k > 64 || parts < 2 ? 1 : (int) (parts > TSG_TOP_K_MAX / 64 ? TSG_TOP_K_MAX / 64 : parts);
}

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
    // The node's own state, for the kinds that carry one (the graph builder's batched kernels' tables, Inkling 2's batches).
    void *   object = nullptr;
    // TSG_MSA_ATTENTION only: launches the node on the paired ggml-cuda
    // backend's stream, with the workspace in the node's own tail. A pointer
    // keeps this backend free of a link dependency on the MSA sources.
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
#endif
