// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// A quantized matrix's product with 2 to 64 columns (a speculative verify window, a batched decode step) whose every column
// is the bits ggml-cuda's one-column mat-vec (mul_mat_vec_q, ncols_dst 1) gives that column alone, in one pass over the
// matrix (row_invariant in ggml_ops_graph_builder.cpp). ggml-cuda's own kernels round a column by the columns beside it:
// its mat-vec takes another warp layout from five columns, few-row MMQ from three to six over rows of 2,048 values or
// more, MMQ from nine. The columns' activations are quantized to q8_1 as ggml-cuda quantizes them (quantize_row_q8_1_cuda).
namespace tsg_rowinv_mmvq
{
    inline constexpr int quantize_kind = 150;
    inline constexpr int product_kind = 151;

    /// Whether the kernel computes products of <paramref name="type"/> on <paramref name="backend"/>'s device as its one-column
    /// mat-vec does: a block type with ggml-cuda's mat-vec dot, on a device whose one-column layout is four warps of a row
    /// (NVIDIA Ampere and newer, not DGX Spark or Jetson Orin, which take other layouts).
    bool supported(ggml_backend_t backend, ggml_type type);

    /// Bytes of the q8_1 rows of <paramref name="columns"/> columns of <paramref name="values"/> values (ggml-cuda's padding).
    std::size_t quantized_bytes(std::int64_t values, std::int64_t columns);

    /// dst (I8): src[0]'s columns (F32 or BF16 [values, columns]) quantized to q8_1 rows.
    void quantize(ggml_tensor* dst, ggml_backend_t backend);

    /// dst (F32 [rows, columns]): src[0] (the quantized matrix [values, rows]) times src[1] (quantize's rows).
    void product(ggml_tensor* dst, ggml_backend_t backend);
}

// A row-invariant step's attention (row_invariant in ggml_ops_graph_builder.cpp): each query row of an attention of several
// rows runs as its own one-row ggml-cuda flash attention over the step's window and the row's mask, the attention the
// one-row step at that position runs (ggml-cuda tiles an attention's queries and splits its keys by the query rows). One
// graph node launches the rows' attentions in order; a row's result is the node's row, and the F16 copies of K and V a row's
// attention makes (a cache of another type) go past its own row, which the later rows overwrite.
namespace tsg_rowinv_attention
{
    inline constexpr int kind = 152;

    /// The node's state: a one-row flash-attention node (the rows' operands, parameters and result shape, never built
    /// into the graph) and the rows.
    struct rows
    {
        ggml_tensor* proto = nullptr;
        std::int64_t count = 0;
    };

    /// Bytes a row's attention writes past its own result (its F16 K and V), with alignment slack.
    std::size_t extra_bytes(ggml_backend_t backend, const ggml_tensor* proto);

    /// Whether ggml-cuda runs <paramref name="proto"/> (a one-row FLASH_ATTN_EXT node) as flash attention.
    bool supported(ggml_backend_t backend, const ggml_tensor* proto);

    /// dst: the rows' results [dv, heads, rows] (then the scratch); src: q [d, rows, heads], k, v, mask [keys, rows], sinks.
    void compute(ggml_tensor* dst, ggml_backend_t backend);
}
