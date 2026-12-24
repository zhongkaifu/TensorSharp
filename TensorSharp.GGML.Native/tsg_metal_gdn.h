// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A gated delta-net layer's decode step over several sequences on ggml-metal (tsg_gdn_batch.h's TSG_GDN_DECODE_CONVS and
// TSG_GDN_DECODE_SCANS as TensorSharp-owned nodes, run between the graph's stretches like tsg_metal_graph_ops.h's): one
// dispatch for every sequence's convolution and one for every sequence's scan, each sequence's window and state read and
// updated in place through a table of device addresses. The kernels (tsm/kernels/tsg_gdn_decode.metal) follow ggml-metal's
// ssm_conv and gated_delta_net statement for statement and are compiled with ggml-metal's options: the results equal the
// per-sequence ops' bit for bit.
#pragma once

#include "tsg_gdn_batch.h"

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

// A node's per-sequence windows or states, in sequence order: a state leaf and the byte its cells start at (a recurrent
// state lies behind one row's outputs in its slot's backing buffer).
struct tsg_metal_gdn_batch
{
    int n = 0;
    ggml_tensor* leaf[TSG_GDN_BATCH_MAX] = {};
    std::size_t offset[TSG_GDN_BATCH_MAX] = {};
};

namespace tsg
{
// The kernels compile on this backend's device (and its buffers have device addresses).
bool metal_gdn_decode_available(ggml_backend* backend);

// The scan's state widths (dk = dv = S_v, a multiple of 32 up to 128) and the convolution's taps (2..8).
bool metal_gdn_decode_takes(std::int64_t taps, std::int64_t dk, std::int64_t dv);

// Encodes one node (its desc's kind and object: tsg_metal_gdn_batch) in the graph's stream, or, with `wait` or no stream, in a
// command buffer of its own that `wait` waits for. False (with the last error) when it could not.
bool metal_gdn_decode_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Waits for the last node submitted outside a stream; false when a command buffer failed.
bool metal_gdn_decode_finish();
} // namespace tsg
