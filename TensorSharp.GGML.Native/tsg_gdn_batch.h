// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ---------------------------------------------------------------------------
// A gated delta-net layer's decode step over several sequences at once on ggml-cuda (GraphFusion.DeltaNetDecodeConvs,
// GraphFusion.DeltaNetDecodeScans): GGML_OP_CUSTOM nodes whose tsg_dsv4_fused_desc names one of the kinds below and carries
// tsg_gdn_cuda_compute as its cuda_compute hook, so the TensorSharp fused-op backend (ggml_ops_dsv4_fused.cu) launches them
// on the ggml-cuda stream between the graph's ordinary runs. Each sequence's conv window and recurrent state is a tensor of
// its own (its slot's), so ggml's batched ssm_conv and gated_delta_net, which read one contiguous state per batch, cannot take
// them: per sequence, a decode step ran some twenty kernels a layer (Qwen4-35B-A3B at 16 streams: 10,800 kernels a step).
// The vendored ggml is used through its public API only.
// ---------------------------------------------------------------------------
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

enum tsg_gdn_kind : int32_t
{
    // x [channels, n] (each sequence's row, the rows at any stride), kernel [taps, channels] -> [channels, n]: each row's
    // causal convolution over [its sequence's window | the row] (no activation); every window [taps - 1, channels] advances
    // past its row in place. The windows are the desc object's leaves, in sequence order.
    TSG_GDN_DECODE_CONVS = 90,
    // q, k [dk, kHeads, 1, n], v [dv, vHeads, 1, n], g, beta [1, vHeads, 1, n] (heads and sequences at any strides)
    // -> y [dv, vHeads, n]: each sequence's one delta-rule step (ggml_gated_delta_net's, head h reading q and k head h mod
    // kHeads, the output scaled by 1 / sqrt(dv)) on its state [dk, dv, vHeads] (ggml's transposed columns), updated in place.
    // The states are the desc object's leaves, in sequence order.
    TSG_GDN_DECODE_SCANS = 91,
    TSG_GDN_DECODE_ACTIVATED_CONVS = 92,
    TSG_GDN_DECODE_PACKED_SCANS = 93,
    TSG_GDN_DECODE_OUTPUT_NORM = 100,
    TSG_PLE_DECODE_CONVS = 105,
    TSG_PREFILL_ROW_JOIN = 107,
};

// The most sequences one node takes.
#define TSG_GDN_BATCH_MAX 64
inline constexpr int TSG_PREFILL_ROW_JOIN_MAX = 16;

// A node's per-sequence leaves (windows or states), in sequence order.
struct tsg_gdn_batch
{
    int n = 0;
    struct ggml_tensor * leaf[TSG_GDN_BATCH_MAX] = {};
};

// The state widths the scan kernel is built for (dk = dv).
inline bool tsg_gdn_scan_supported(int64_t dk, int64_t dv) { return dk == 128 && dv == 128; }

#ifdef TSG_GGML_USE_CUDA
void tsg_gdn_cuda_compute(struct ggml_tensor * dst, ggml_backend_t cuda_backend);
#endif
