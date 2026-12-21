// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// One graph's work on ggml_metal in shared command buffers: ggml's own nodes, encoded by ggml-metal's unchanged op encoder
// (ggml_metal_op_init on a command buffer of the caller's, as ggml-metal's graph compute uses it), and TensorSharp's kernels
// for the nodes between them (tsg_metal_w4a8.h, tsg_metal_graph_ops.h). Submitting every stretch and every kernel by itself
// leaves the GPU idle between command buffers: a 16-token verify step of Muse-Glimmer 1.5 30B is some 420 of them, 22 of its
// 87 ms on an M5 Pro. The encoders follow each other in graph order, and the buffers' hazard tracking orders their work.
//
// A graph opens the stream (metal_stream_begin), its nodes encode in order, and metal_stream_end submits the rest, waits and
// answers whether the device ran all of it. A command buffer is submitted every few hundred nodes, so the device works while
// the next ones are encoded.
#pragma once

struct ggml_backend;
struct ggml_cgraph;

namespace tsg
{
// Opens the stream for one graph on this Metal backend. False (another graph holds it, or no Metal device): the graph's
// nodes then submit on their own.
bool metal_stream_begin(ggml_backend* backend);
bool metal_stream_active();

// The command buffer the next encoder goes in (an id<MTLCommandBuffer>, kept by the stream; references are not retained:
// what an encoder binds lives until metal_stream_end). The caller ends its encoder before anyone else encodes.
void* metal_stream_buffer();

// ggml's nodes [from, to) of the graph. False (with the last error) when they could not be encoded.
bool metal_stream_ggml(ggml_cgraph* graph, int from, int to);

// `nodes` of the graph were encoded in the open command buffer by the caller, whose encoder has ended.
void metal_stream_encoded(int nodes);

// Submits what is encoded; waits for it, too, with `wait` (the stream stays open).
void metal_stream_submit(bool wait);

// Submits, waits and closes the stream; false when a command buffer failed on the device.
bool metal_stream_end();
} // namespace tsg
