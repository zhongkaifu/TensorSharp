// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#pragma once

#include "ggml-backend.h"
#include <vector>

// Switch ggml-cuda's own CUDA graph capture off for the node runs whose first nodes are `keys` (tsg_cuda_graph_keys.cu):
// for a caller that captures those runs itself.
void tsg_cuda_disable_graphs(ggml_backend_t cuda_backend, const void * const * keys, int count);

// Temporarily suppress nested ggml-cuda capture. An eager fallback and a later graph at the same node address
// retain ggml-cuda's normal graph policy.
class TsgCudaGraphCaptureScope
{
public:
    TsgCudaGraphCaptureScope(ggml_backend_t backend, const std::vector<const void*>& keys);
    ~TsgCudaGraphCaptureScope() { restore(); }
    TsgCudaGraphCaptureScope(const TsgCudaGraphCaptureScope&) = delete;
    TsgCudaGraphCaptureScope& operator=(const TsgCudaGraphCaptureScope&) = delete;
    void restore();

private:
    ggml_backend_t backend;
    std::vector<const void*> suspended;
};

// Whether ggml-cuda runs every node of `graph` without synchronizing its stream, so a stream capture can record it:
// ggml-cuda's own rule (no MUL_MAT_ID on the fallback that sorts the expert ids on the host).
bool tsg_cuda_graph_capturable(ggml_backend_t cuda_backend, const struct ggml_cgraph * graph);

// Diagnostics, read-only: ggml-cuda's graph table of `cuda_backend` (its records, keyed by a run's first node): out[0] records,
// out[1] the bytes their node properties and node lists hold, out[2] CUDA graph instances, out[3] records enabled. Call it while
// the backend runs nothing (the table is ggml-cuda's, unsynchronized). Returns 0 without CUDA graphs.
int tsg_cuda_graph_census(ggml_backend_t cuda_backend, long long * out);

// Drop ggml-cuda's records keyed by `keys` (the nodes of a graph TensorSharp frees) from `cuda_backend`'s graph table, with their
// CUDA graph instances, once the backend has finished its queued work. ggml-cuda keeps a record a run it was handed (keyed by the
// run's first node: a tensor-parallel rank's graph is a run a segment between its exchanges) until 10 s after its last use; a
// freed graph's records are never used again. Returns the records dropped.
int tsg_cuda_forget_graphs(ggml_backend_t cuda_backend, const void * const * keys, int count);
