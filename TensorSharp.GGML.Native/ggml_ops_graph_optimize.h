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
// for into dependencies, filling ggml's optimize parameters by field. A backend asking for scheduler scratch is refused
// here (no context to make it in): only ggml-cuda asks (ggml >= 1.3), and this is the Metal embedding path's. No-op
// without an optimizer.
void tsg_collect_graph_optimize_dependencies(ggml_backend_t backend, ggml_cgraph * graph, tsg_alloc_dependencies & dependencies);

// The tensors a backend's optimizer had TensorSharp make that did not fit the graph's context (scheduler scratch, see
// tsg_optimize_graph_with_alloc_dependencies): a backend keeps pointers to them for as long as it runs the graph, so the
// graph's owner keeps this beside the graph and drops both together. Empty (no allocation) unless the context was full.
class tsg_graph_optimize_storage {
public:
    tsg_graph_optimize_storage() = default;
    tsg_graph_optimize_storage(const tsg_graph_optimize_storage &) = delete;
    tsg_graph_optimize_storage & operator=(const tsg_graph_optimize_storage &) = delete;
    ~tsg_graph_optimize_storage();
    // A context with room for one more tensor's metadata (no data).
    ggml_context * context();
    // The nodes the optimizer's requests put in the graph for the allocator (tsg_drop_allocation_nodes takes them out).
    std::vector<const ggml_tensor *> allocation_nodes;
private:
    std::vector<ggml_context *> contexts_;
};

// Direct-compute equivalent of the ggml scheduler's handling of a backend's graph optimizer (ggml_backend_sched_split_graph).
// Call before allocation. What the optimizer asks for is put in graph as OP_NONE nodes the allocator reads and the
// backends skip:
// - an allocation dependency (add_alloc_dep: keep a tensor until a node has run): a view after that node whose sources
//   are the kept tensors;
// - scheduler scratch (add_scratch, ggml >= 1.3: nbytes of the backend's compute memory from before `first` runs until
//   `last` has run; ggml-cuda's fused RMS_NORM -> MUL also writes its rows as q8_1 there for the quantized products that
//   read them): a 1-d I8 tensor made in ctx (in storage when ctx is full), put before `first` and released by a dependency
//   at `last`, as the scheduler does.
// Views and scratch belong to ctx, or to storage once ctx is full, and stay valid as long as the graph. A graph without
// the node slots for them (or a full ctx and no storage) keeps the dependencies' tensors to the end of the graph instead
// and gives the scratch no memory (0 bytes, which the backend takes as no scratch: ggml-cuda's products then quantize
// their inputs themselves, as without it), as does a request whose `first` is not a node of the graph or whose `last`
// runs before it. Scratch requested with a full ctx and no storage is refused (std::runtime_error).
void tsg_optimize_graph_with_alloc_dependencies(ggml_backend_t backend, ggml_context * ctx, ggml_cgraph * graph,
                                                tsg_graph_optimize_storage * storage = nullptr);

// Once graph is allocated: takes the nodes tsg_optimize_graph_with_alloc_dependencies put in it out again, and returns how
// many. They say when memory is taken and given back and compute nothing, but ggml-cuda only fuses nodes that follow each
// other: the release of one fusion's scratch inside another chain kept that chain's kernels apart (Gemma 4 26B-A4B: 60 norms
// apart from their weights and every experts' weighted sum, 90 kernels a decode step). ggml's scheduler has such nodes in the
// graph it allocates, never in one it computes.
int tsg_drop_allocation_nodes(ggml_cgraph * graph, const tsg_graph_optimize_storage & storage);

// The allocation dependencies of ggml-metal's fusions alone, without the backend's reorder: ggml-metal fuses a
// graph's chains when it encodes them whatever order they are in, and a fused kernel reads inputs the allocator
// would otherwise hand to a node that runs concurrently with it. No-op off Metal builds.
void tsg_add_metal_fusion_alloc_dependencies(ggml_context * ctx, ggml_cgraph * graph);

// ggml's allocator hands a result's memory on as soon as its last reader has its place in the graph. Where kernels run as early as what
// they read allows, ahead of the graph's order (tsg_metal_encoder.h), the node that is given the memory waits for those readers although
// it reads nothing of theirs. This keeps each result's memory until `nodes` more nodes behind its last reader have their places, or as
// many as take `bytes` of a buffer of that type together, temporaries included: the graph takes no more than those bytes besides what it
// took (and what the allocator's order loses). `ahead`: whether a node's kernels may run ahead of the order; memory is handed on at once
// where the next one's may not. Before the allocation; the nodes that say so are storage's (tsg_drop_allocation_nodes takes them out
// again). Returns how many results it keeps; 0 also where the graph has no room for those nodes.
int tsg_reuse_memory_late(ggml_backend_buffer_type_t type, ggml_context * ctx, ggml_cgraph * graph, tsg_graph_optimize_storage & storage,
                          const std::vector<bool> & ahead, int nodes, size_t bytes);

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
