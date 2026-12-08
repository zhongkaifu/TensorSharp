// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <unordered_map>
#include <vector>

// The allocation dependencies a backend's graph optimizer asks for: each node mapped to the tensors that must stay
// allocated until it has been computed.
using tsg_alloc_dependencies = std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>>;

// Runs the backend's graph optimizer (reorders and fusions) on graph and collects the allocation dependencies it asks
// for into dependencies, filling ggml's optimize parameters by field (their layout differs between ggml revisions:
// upstream added add_scratch after add_alloc_dep). A backend asking for scheduler scratch is refused. No-op without an
// optimizer.
void tsg_collect_graph_optimize_dependencies(ggml_backend_t backend, ggml_cgraph * graph, tsg_alloc_dependencies & dependencies);

// Direct-compute equivalent of the scheduler's allocation-dependency sink.
// Call before allocation. Dependency views belong to ctx and remain valid for
// exactly the same lifetime as the graph. A tight metadata budget falls back
// to retaining the affected storage through the end of the graph.
void tsg_optimize_graph_with_alloc_dependencies(ggml_backend_t backend, ggml_context * ctx, ggml_cgraph * graph);

// The allocation dependencies of ggml-metal's fusions alone, without the backend's reorder: ggml-metal fuses a
// graph's chains when it encodes them whatever order they are in, and a fused kernel reads inputs the allocator
// would otherwise hand to a node that runs concurrently with it. No-op off Metal builds.
void tsg_add_metal_fusion_alloc_dependencies(ggml_context * ctx, ggml_cgraph * graph);

// Keeps ggml-metal from fusing a chain step whose other operand is a node of the same fused kernel. ggml-metal fuses
// NORM/RMS_NORM + MUL (+ ADD) into one kernel that writes only the chain's last node and reads each step's other operand
// from memory. Since ggml a142ec95 (llama/32300, in v1.1.1) a step may read the previous node as either operand, and
// nothing refuses a step whose other operand is the chain's own norm: n + n * s (Wan's AdaLN modulation, n = norm(x))
// fused as NORM + MUL + ADD and added whatever n's memory held, as the fused kernel never writes n. Such an operand
// (the norm of n + n * s or n * s + n; a node a MUL or ADD reads as both operands) is flagged an output, which
// ggml_can_fuse_subgraph_ext refuses to fuse through: the chain runs as its separate kernels. A node so flagged can be
// an intermediate only of a fusion that reads it unwritten, so no sound fusion is lost (a chain whose other operands are
// weights still fuses). Call after allocation: an output's memory is never reused, so a flag set before would keep the
// node's to the graph's end. Returns the number of nodes flagged; no-op (0) off Metal builds.
int tsg_refuse_metal_self_reading_fusions(ggml_cgraph * graph);
