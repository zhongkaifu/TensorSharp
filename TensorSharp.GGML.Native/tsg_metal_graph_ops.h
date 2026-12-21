// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// TensorSharp's own graph ops on ggml_metal: the graph builder's GGML_OP_CUSTOM nodes for GraphOp.QuantRound and
// GraphOp.PoolMax1d (TSG_GRAPH_QUANT_ROUND, TSG_GRAPH_POOL_MAX_1D in ggml_ops_dsv4_fused.h), each one kernel
// (tsm/kernels/tsg_graph_ops.metal) encoded on ggml-metal's own command queue between the graph's stretches
// (tsg::graph_compute_offload with NodeOffload::queued), into the node's own buffer, as the DiT segments are
// (tsg_metal_dit_segments.h): ggml's allocator, the queue and the buffers' hazard tracking order everything. ggml is not changed.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels compile on this backend (a Metal backend; said once when they do not).
bool metal_graph_ops_available(ggml_backend* backend);

// Whether the top-k kernels take rows of `columns` values and k picks (GraphOp.TopK over a vocabulary-wide row).
bool metal_top_k_takes(std::int64_t columns, std::int64_t k);

// Encodes an owned node's kernel behind what is already encoded: in the graph's stream when one is open (tsg_metal_stream.h),
// else in a command buffer of its own on the backend's queue, committed here. With `wait`, on its own, and waits for it. False (with the last error) when it could not be encoded; nothing is committed then.
bool metal_graph_ops_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Waits for the last command buffer of its own (an open stream has ended before); false when one of them failed on the device since the last call.
bool metal_graph_ops_finish();
} // namespace tsg
