// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A decode step's attention over several sequences at once on ggml_metal, and the store of its K/V rows, as nodes of
// TensorSharp's own (GraphFusion.BatchedDenseDecodeAttention, GraphFusion.BatchedDecodeKvStores): every sequence keeps its own
// cache, reached through a table of device addresses. ggml-metal runs a flash attention (two kernels, a barrier between them)
// and two set_rows a sequence and layer, each too small to fill the GPU and most behind a barrier of their own; one dispatch
// a stage serves every sequence. A sequence's values are its own flash attention's bit for bit: the kernels
// (tsm/kernels/tsg_decode_attn.metal) call ggml-metal's unmodified kernel source. ggml is not changed.
#pragma once

#include "tsg_gdn_batch.h"

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

enum tsg_metal_decode_kind : int32_t
{
    // q [d, heads, n] -> [dv * heads, n]: sequence i's one query row over its window (tsg_decode_attn_batch), times the desc's f0.
    TSG_METAL_DECODE_ATTENTION = 120,
    // k [dk, kvHeads, n], v [dv, kvHeads, n] -> an effect: sequence i's rows written to their cell of its caches
    // (tsg_decode_kv_batch).
    TSG_METAL_DECODE_KV_STORE = 121,
    // rows [width, n] -> an effect: row i written to its cell of sequence i's cache [cacheWidth, cells], from column i0 on
    // (tsg_decode_row_batch, an I64 cell each).
    TSG_METAL_DECODE_ROW_WRITES = 122,
    // -> [width, rows * n]: the first `width` columns of each sequence's cells (tsg_decode_row_batch, I32 [rows] each).
    TSG_METAL_DECODE_ROW_READS = 123,
};

// A window: `keys` cells of the F16 caches [d, cells, kvHeads] from `first` on, and the additive F16 mask [keys].
struct tsg_decode_attn_lane
{
    ggml_tensor *k = nullptr, *v = nullptr, *mask = nullptr;
    std::int64_t first = 0, keys = 0;
};
struct tsg_decode_attn_batch
{
    int n = 0;
    tsg_decode_attn_lane lane[TSG_GDN_BATCH_MAX];
};

// The caches and the scalar I64 cell the row goes to.
struct tsg_decode_kv_lane
{
    ggml_tensor *k = nullptr, *v = nullptr, *cell = nullptr;
};
struct tsg_decode_kv_batch
{
    int n = 0;
    tsg_decode_kv_lane lane[TSG_GDN_BATCH_MAX];
};

// One cache of a sequence and the cells written or read.
struct tsg_decode_row_batch
{
    int n = 0;
    struct { ggml_tensor *cache = nullptr, *cells = nullptr; } lane[TSG_GDN_BATCH_MAX];
};

namespace tsg
{
// The kernels compile on this backend's device (and its buffers have device addresses).
bool metal_decode_attn_available(ggml_backend* backend);

// The shapes the attention takes: ggml-metal's few-query kernel for these head widths, query heads in whole groups of the
// key/value heads. A window's keys must be a multiple of 32.
bool metal_decode_attn_takes(std::int64_t dk, std::int64_t dv, std::int64_t heads, std::int64_t kv_heads);

// Encodes one of these nodes in the graph's stream, or, with `wait` or no stream, in a command buffer of its own that `wait`
// waits for. Consecutive nodes share an encoder, which metal_decode_attn_flush ends (before anything else encodes). False (with
// the last error) when it could not be encoded.
bool metal_decode_attn_run(ggml_backend* backend, ggml_tensor* node, bool wait);
void metal_decode_attn_flush();

// Waits for the last node submitted outside a stream; false when a command buffer failed.
bool metal_decode_attn_finish();
} // namespace tsg
