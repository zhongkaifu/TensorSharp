// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A diffusion transformer's per-segment AdaLN modulation and gated residual on ggml_metal: the graph's
// H3_FUSED_SEG_MODULATE / H3_FUSED_SEG_RESIDUAL nodes (ggml_ops_graph_builder.cpp try_lower_dit_segments), each one kernel
// a row (tsm/kernels/tsg_dit_segments.metal) in place of a segment's view, MUL and ADDs and the CONCATs that joined the
// segments, with the ops' arithmetic bit for bit. The work is encoded on ggml-metal's own command queue between the graph's
// stretches (tsg::graph_compute_offload with NodeOffload::queued), into the node's own buffer, as the int8 products are
// (tsg_metal_w8a8.h): ggml's allocator, hazard tracking and queue order everything. ggml is not changed.
//
// And GraphFusion.PairRotary the same way: the graph's H3_FUSED_PAIR_ROTARY nodes (try_lower_pair_rotary), one thread a
// pair in place of the ops' stride-2 views, MULs, SUB, ADD and CONCAT over rows of one value, bit for bit.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// The kernels compile on this backend (a Metal backend; said once when they do not).
bool metal_dit_segments_available(ggml_backend* backend);

// Encodes a SEG_MODULATE, SEG_RESIDUAL or PAIR_ROTARY node on the backend's queue (behind what is already submitted) and
// commits it; with `wait`, waits for it. False (with the last error) when it could not be encoded; nothing is committed then.
bool metal_dit_segments_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Waits for the last command buffer; false when one of them failed on the device since the last call.
bool metal_dit_segments_finish();
} // namespace tsg
