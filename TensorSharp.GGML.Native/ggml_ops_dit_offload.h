// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ============================================================================
// The diffusion-transformer offload: the nodes of a DiT's ggml graph that run
// outside ggml on ggml_cuda, and the graph run that executes them
// (ggml_ops_dit_offload.cpp). TensorSharp-owned; ggml is not changed.
//
//   * cuDNN's fused SDPA for the GGML_OP_FLASH_ATTN_EXT nodes it takes;
//   * wide BF16 and Q4_K weight products on cuBLAS (or int8 tensor cores), and
//     TS_H3_CUDA_F32_PRODUCTS' pedantic F32 products;
//   * the fused stages (tsg_cuda_h3_fused.cu, tsg_cuda_cudnn_sdpa.cu,
//     tsg_cuda_q4k_gemm.cu), each one GGML_OP_CUSTOM node made by
//     h3_fused_node, with int8 products left unscaled for the one fused reader
//     that takes them (h3_deferrable).
//
// MiniMax-H3's native graphs (ggml_ops_minimax_h3.cpp) build these nodes by hand;
// the generic graph builder (ggml_ops_graph_builder.cpp) serves GraphFusion's DiT
// regions as the same nodes. Both run them through dit_offload_compute.
// ============================================================================
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

#if defined(TSG_GGML_USE_CUDA)
extern "C" int tsg_h3_fused_max_segments(void);
extern "C" void tsg_cuda_f16_gemm_forget_weights(void);
extern "C" void tsg_cuda_q4k_gemm_forget_weights(void);
#if defined(TSG_HAVE_CUDNN)
extern "C" bool tsg_cudnn_sdpa_prepare(int64_t heads, int64_t seq, int64_t head_dim);
extern "C" bool tsg_cudnn_sdpa_prepare_batched(int64_t heads, int64_t seq, int64_t head_dim, int64_t batch);
#endif
#endif

namespace tsg
{
// ---------------------------------------------------------------------------
// Fused DiT stages (ggml_cuda only; tsg_cuda_h3_fused.cu).
//
// Each stands in the graph as one GGML_OP_CUSTOM node with the stage's real inputs
// as sources, so the allocator sizes and orders it like any other node, and
// graph_compute_offload executes it; ggml itself never runs one (they are only
// built when the offload will). Parameters ride in op_params after ggml's own
// ggml_custom_op_params (24 bytes):
//   H3_FUSED_ATTENTION  q, k, v [D, H, S] views, q_norm, k_norm, cos, signed sin,
//                       qkv bias (nullable) -> the attention output [D*H, S]
//                       (h3_attend's `merged`)
//   H3_FUSED_LORA_GEMM  w (Q4_K), x, then (down, up) per LoRA part -> (W + sum of
//                       up*down on each part's rows) x on cuBLAS BF16; a = which of
//                       up to three equal row slots carry a part, b = slot rows,
//                       f0 = 1 when x is fc1's [gate | value] and the GEMM reads its
//                       SwiGLU
//   H3_FUSED_LORA_KCAT  w (Q4_K, Q6_K or BF16), x, then (down, up) per LoRA part -> W x plus each part's
//                       up (down x) on its rows, unmerged, on cuBLAS BF16 (tsg_cuda_lora_gemm_bf16): a
//                       dequantized W takes the update in its GEMM ([W | up] [x ; down x]), a BF16 W's
//                       parts expand into dst; a, b and f0 as H3_FUSED_LORA_GEMM's
//   H3_FUSED_F16_GEMM   w (F16), x, x bias (nullable) -> W act(x) on cuBLAS, act being
//                       x + bias or, with f0 = 1, SwiGLU(x + bias) (the video VAE); a BF16
//                       w, no bias, is a BF16 DiT's fc2 over fc1's [gate | value]
//                       (tsg_cuda_bf16_gemm, cuBLAS BF16 or int8)
//   H3_FUSED_SCALED_RESIDUAL base, mm, bias, scale -> base + (mm + bias) * scale
//   H3_FUSED_MODULATE   x, norm weight, mods -> RMSNorm(x)*w modulated per segment
//   H3_FUSED_RESIDUAL   base, mm, bias, delta, mods -> base + (delta+(mm+bias))*gate
//   H3_FUSED_SEG_MODULATE  n, mods -> (n + n*scale) + shift per segment, n being ggml's RMSNorm(x)*w (a = shift, b = scale)
//   H3_FUSED_SEG_RESIDUAL  base, mods, u -> base + u*gate per segment, u being the update ggml's ops made (a = gate)
//   H3_FUSED_PAIR_ROTARY   x [D, heads, rows] (a = heads; any head and row strides), cos, sin [D/2, rows] -> [D * heads, rows]:
//                       per head out[j] = x[2j] cos[j] - x[2j+1] sin[j], out[D/2 + j] = x[2j+1] cos[j] + x[2j] sin[j]
// TS_H3_FUSED=0 builds the unfused graph. The two SEG kinds are the ops of GraphDitRegions' AdaLnModulate and GatedResidual
// bit for bit, each multiply and add rounded on its own (ggml_ops_graph_builder.cpp try_lower_dit_segments); they run on
// ggml_cuda (tsg_cuda_h3_fused.cu) and ggml_metal (tsg_metal_dit_segments.mm), for any number of segments up to
// kH3SegmentNodeMax. PAIR_ROTARY is GraphFusion.PairRotary's ops bit for bit the same way (try_lower_pair_rotary), on
// ggml_metal, where the ops' rows of one value cost a threadgroup each.
// ---------------------------------------------------------------------------
//
// The rotated INT8 weight form of --diffusion-products int8 (tsg_int8_rot.h; ggml_cuda, and the CPU backend's reference):
//   H3_FUSED_I8ROT_TOKENS  x (F32 rows of K values or, with f0 = 1, fc1's [gate | value] rows of 2K read through their
//                          SwiGLU) -> each token rotated in blocks of b and rounded to int8 against its own peak: an I8
//                          node of int8_rot_tokens_bytes(K, T) bytes, made once for every product that reads x
//   H3_FUSED_I8ROT_GEMM    a tokens node, and in `segments` the weight's tsg::Int8Rot (its rotated rows, made once when
//                          the model loads and kept in the stored weight's place) -> W x, F32 [N, T]
enum H3FusedKind : std::int32_t { H3_FUSED_NONE = 0, H3_FUSED_ATTENTION = 1, H3_FUSED_MODULATE = 2, H3_FUSED_RESIDUAL = 3,
                                   H3_FUSED_LORA_GEMM = 4, H3_FUSED_F16_GEMM = 5, H3_FUSED_SCALED_RESIDUAL = 6,
                                   H3_FUSED_LORA_KCAT = 7, H3_FUSED_SEG_MODULATE = 8, H3_FUSED_SEG_RESIDUAL = 9,
                                   H3_FUSED_PAIR_ROTARY = 10, H3_FUSED_I8ROT_TOKENS = 11, H3_FUSED_I8ROT_GEMM = 12 };

// The segments a SEG node's table may hold (an edit's packed sequence: a text run a picture block and a run between them,
// the references, the target). The kernels take them by value.
constexpr int kH3SegmentNodeMax = 64;

// A segment table's rows {start, end, column, 0} with each run of neighbours that share a column made one (the same column
// for every row, so the same values): the rows the SEG kernels look a row's column up in. `out` holds 4 * n ints. Returns
// the rows written.
inline int h3_merge_segments(const std::int32_t* in, int n, std::int32_t* out)
{
    int m = 0;
    for (int i = 0; i < n; i++)
    {
        const std::int32_t start = in[4 * i], end = in[4 * i + 1], col = in[4 * i + 2];
        if (end <= start) continue;
        if (m > 0 && out[4 * (m - 1) + 2] == col && out[4 * (m - 1) + 1] == start)
        {
            out[4 * (m - 1) + 1] = end;
            continue;
        }
        out[4 * m] = start;
        out[4 * m + 1] = end;
        out[4 * m + 2] = col;
        out[4 * m + 3] = 0;
        m++;
    }
    return m;
}

struct H3FusedParams
{
    std::int32_t kind;
    std::int32_t a, b;          // rot, bias head stride | shift, scale | gate
    float f0, f1, f2;           // eps, V scale, attention scale | eps | SwiGLU input
    const void* segments;       // TSGH3DitSegment[nseg] (the forward's descriptor)
    std::int32_t nseg;
    std::int32_t c;             // attention: distance between the q, k and v biases (0 = D*H)
};
constexpr std::size_t kH3FusedParamsOffset = 24;   // after ggml_custom_op_params
static_assert(kH3FusedParamsOffset + sizeof(H3FusedParams) <= GGML_MAX_OP_PARAMS, "fused params fit op_params");

// The parameters of a fused node (kind H3_FUSED_NONE for any other node).
H3FusedParams h3_fused_params(const ggml_tensor* node);

inline bool h3_segment_kind(std::int32_t kind) { return kind == H3_FUSED_SEG_MODULATE || kind == H3_FUSED_SEG_RESIDUAL; }

// The kinds TensorSharp's Metal DiT kernels run (tsg_metal_dit_segments.h): the SEG kinds and the pair rotary.
inline bool h3_metal_kind(std::int32_t kind) { return h3_segment_kind(kind) || kind == H3_FUSED_PAIR_ROTARY; }

// Whether the graph holds a node of those kinds.
bool h3_has_metal_nodes(ggml_cgraph* graph);

inline bool h3_int8rot_kind(std::int32_t kind) { return kind == H3_FUSED_I8ROT_TOKENS || kind == H3_FUSED_I8ROT_GEMM; }

struct Int8Rot;

// The rotated INT8 form's nodes: the tokens of x (F32 [K, T], or [2K, T] with swiglu) rotated in blocks of `group` and
// rounded, and their product with `weight` ([N, T]). The offload runs them on ggml_cuda and on the CPU backend; a graph
// holds them only where the builder found the form available (ggml_ops_graph_builder.cpp int8rot_product).
ggml_tensor* h3_int8rot_tokens_node(ggml_context* ctx, ggml_tensor* x, int group, bool swiglu);
ggml_tensor* h3_int8rot_gemm_node(ggml_context* ctx, ggml_tensor* tokens, const Int8Rot* weight, std::int64_t T);
// The product with a LoRA update unmerged in its kernel (ggml_cuda: tsg_cuda_int8_rot.h cuda_int8_rot_gemm_lora): `lora` is
// x (the rows the tokens were made from) then (down, up) per part; a = the slots with a part, b = the slot rows, f0 = 1
// where x is fc1's [gate | value] read through its SwiGLU.
ggml_tensor* h3_int8rot_lora_node(ggml_context* ctx, ggml_tensor* tokens, const Int8Rot* weight, std::int64_t T,
                                  const std::vector<ggml_tensor*>& lora, int mask, std::int64_t slot_rows, bool swiglu);

// A fused node of ne0 x ne1 F32 over `srcs` (null entries allowed); see above.
ggml_tensor* h3_fused_node(ggml_context* ctx, std::int64_t ne0, std::int64_t ne1,
                           const std::vector<ggml_tensor*>& srcs, const H3FusedParams& p);

// The fused stages are built (ggml_cuda, TS_H3_FUSED not 0).
bool h3_fused_enabled();

// cuDNN's fused SDPA serves the attentions it takes (ggml_cuda with cuDNN, TS_H3_CUDNN_ATTENTION not 0).
bool h3_cudnn_attention_enabled();

// TS_H3_CUDA_F32_PRODUCTS=1: the weight products of a wide graph in F32 on a pedantic cuBLAS handle (ggml_cuda only), the
// block-quantized weights' included (dequantized per call): the F32 reference of the faster routes.
bool h3_f32_products_enabled();

#if defined(TSG_GGML_USE_CUDA)
// Q4_K and BF16 products on cuBLAS BF16 (ggml_cuda, sm_80+, TS_H3_CUBLAS_MATMUL not 0) from this many rows
// (TS_H3_CUBLAS_MIN_ROWS, 1024).
bool h3_cublas_matmul_enabled();
std::int64_t h3_cublas_min_rows();

// Whether a DiT projection being built will run on cuBLAS BF16 or, with --diffusion-products int8, on the int8 route
// (it then needs no q8_1 overflow guard; int8 takes Q6_K weights too), under MiniMax-H3's routes.
bool h3_q4k_gemm_takes(const ggml_tensor* w, const ggml_tensor* x);

// The same under a program's own routes (null: MiniMax-H3's): the predicate the run applies to the product
// (dit_offload_compute), so a guard dropped at build time is dropped only where the run takes the product.
struct DitWideRoutes;
bool h3_wide_quant_takes(const ggml_tensor* w, const ggml_tensor* x, const DitWideRoutes* routes);

// Whether a block-quantized `down` over the SwiGLU of the [gate | value] rows `gv` runs as one fused node on cuBLAS BF16
// under `routes` (null: MiniMax-H3's): H3_FUSED_F16_GEMM over the quantized weight with f0 = 1, its GEMM reading the SwiGLU
// as it narrows gv (ggml_cuda with the fused stages and the cuBLAS route on, gv wide enough; not under
// --diffusion-products int8, whose SwigluFfn form is h3_int8_swiglu_ffn_takes, nor TS_H3_CUDA_F32_PRODUCTS).
bool h3_wide_swiglu_takes(const ggml_tensor* down, const ggml_tensor* gv, const DitWideRoutes* routes);

// Whether a projection with LoRA parts runs them unmerged in its own GEMM (H3_FUSED_LORA_KCAT): a Q4_K, Q6_K or BF16 w on
// the BF16 route or, with --diffusion-products int8, in the int8 kernel (sm_80+, TS_H3_CUBLAS_MATMUL not 0, at least
// h3_cublas_min_rows rows, not TS_H3_CUDA_F32_PRODUCTS), while the FP8 DiT route and TS_H3_INT8_GEMM=lt are off (a LoraLinear
// then runs its unmerged ops beside those routes' base products).
bool h3_lora_kcat_takes(const ggml_tensor* w, const ggml_tensor* x);

// Whether a SwiGLU MLP of Q4_K / Q6_K weights (fc1 `gu`, fc2 `down`) over x runs as fc1's int8 product and an fc2 that
// applies the SwiGLU as it rounds its input (H3_FUSED_F16_GEMM over a quantized weight): --diffusion-products int8 on
// ggml_cuda's wide route, x wide enough.
bool h3_int8_swiglu_ffn_takes(const ggml_tensor* gu, const ggml_tensor* down, const ggml_tensor* x);

// The products of `graph` an int8 GEMM may leave as int32 sums for their one fused reader.
std::unordered_set<const ggml_tensor*> h3_deferrable(ggml_cgraph* graph);
#endif

// The wide routes a program's family measured (GgmlWideTokenRoutes, registered for its profile); a program without them
// takes MiniMax-H3's: Q4_K and BF16 products of at least h3_cublas_min_rows() rows on cuBLAS BF16, cuDNN for contiguous
// queries.
struct DitWideRoutes
{
    std::int64_t min_rows = 0;      // products take cuBLAS BF16 from this many rows (0: h3_cublas_min_rows())
    bool q6k = false;               // Q6_K weights take it as well as Q4_K (tsg_cuda_q6k_gemm_bf16)
    bool q5k = false;               // Q5_K weights take it too (tsg_cuda_q5k_gemm_bf16)
    bool strided_attention = false; // cuDNN also takes a query that is a strided view
    bool float_weights_on_ggml = false;   // BF16 weights keep ggml's products
};

// Runs `graph` with the DiT offload: cuDNN attention wherever it takes a node, the fused nodes, and with
// `wide_token_products` the cuBLAS/int8 weight products (and TS_H3_CUDA_F32_PRODUCTS' F32 ones) on `routes` (null:
// MiniMax-H3's); when nothing is offloaded, the graph as it is (profiled under TS_GGML_NODE_PROFILE). Fails a run that
// left an int8 product unscaled and never read. Synchronous.
ggml_status dit_offload_compute(ggml_backend_t backend, ggml_cgraph* graph, const char* tag, bool wide_token_products,
                                const DitWideRoutes* routes = nullptr);
} // namespace tsg
