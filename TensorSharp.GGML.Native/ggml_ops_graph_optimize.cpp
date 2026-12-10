// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "ggml_ops_graph_optimize.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(TSG_GGML_USE_METAL)
#include "ggml-metal/ggml-metal-fusion.h"
#endif

namespace {
    using Dependencies = tsg_alloc_dependencies;

    // `until` null: past the graph's last node (see tsg_collect_graph_optimize_dependencies), kept to the end.
    void add_dependency(void * data, ggml_tensor * tensor, ggml_tensor * until) {
        if (!tensor) throw std::runtime_error("Backend optimizer requested a null allocation dependency");
        auto & keep = (*static_cast<Dependencies *>(data))[until];
        if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) keep.push_back(tensor);
    }

    void insert_dependencies(ggml_context * ctx, ggml_cgraph * graph, const Dependencies & dependencies);

    // Upstream ggml added add_scratch to the optimize parameters (between add_alloc_dep and user_data): a backend may ask
    // the scheduler's allocator for shared scratch. TensorSharp allocates its graphs itself and keeps no such reservations,
    // so a backend that asks is refused by name rather than handed a null pointer. No backend asks yet.
    ggml_tensor * refuse_scratch(void *, size_t nbytes, ggml_tensor *, ggml_tensor *) {
        throw std::runtime_error("Backend optimizer requested " + std::to_string(nbytes) +
                                 " bytes of scheduler scratch, which TensorSharp's graph allocation does not provide");
    }

    // Set add_scratch where the ggml revision has it; older revisions have no such field.
    template <typename Params>
    auto set_scratch(Params & params, int) -> decltype(params.add_scratch = refuse_scratch, void()) {
        params.add_scratch = refuse_scratch;
    }
    template <typename Params>
    void set_scratch(Params &, long) {}
}

void tsg_collect_graph_optimize_dependencies(ggml_backend_t backend, ggml_cgraph * graph, tsg_alloc_dependencies & dependencies) {
    if (!backend || !graph || !backend->iface.graph_optimize) return;
    // By field, not position: the struct's layout differs between ggml revisions.
    ggml_backend_graph_optimize_params params{};
    params.add_alloc_dep = add_dependency;
    params.user_data = &dependencies;
    set_scratch(params, 0);
    // A backend may name the node after a fused chain as the end of its inputs' lifetimes, nodes[n_nodes] for a chain that
    // closes the graph: that slot is cleared, so the request reads null (to the end) rather than a stale pointer, which could
    // name another node of this graph.
    if (graph->n_nodes < graph->size) graph->nodes[graph->n_nodes] = nullptr;
    backend->iface.graph_optimize(backend, graph, &params);
}

void tsg_optimize_graph_with_alloc_dependencies(ggml_backend_t backend, ggml_context * ctx, ggml_cgraph * graph) {
    if (!backend || !graph || !backend->iface.graph_optimize) return;
    Dependencies dependencies;
    tsg_collect_graph_optimize_dependencies(backend, graph, dependencies);
    insert_dependencies(ctx, graph, dependencies);
}

void tsg_add_metal_fusion_alloc_dependencies(ggml_context * ctx, ggml_cgraph * graph) {
#if defined(TSG_GGML_USE_METAL)
    if (!graph) return;
    Dependencies dependencies;
    ggml_metal_fusion_add_alloc_deps(&dependencies, add_dependency, graph);
    insert_dependencies(ctx, graph, dependencies);
#else
    (void)ctx; (void)graph;
#endif
}

int tsg_refuse_metal_self_reading_fusions(ggml_cgraph * graph) {
#if defined(TSG_GGML_USE_METAL)
    if (!graph) return 0;
    const auto is_norm = [](const ggml_tensor * t) { return t->op == GGML_OP_NORM || t->op == GGML_OP_RMS_NORM; };
    int refused = 0;
    const auto refuse = [&refused](ggml_tensor * t) {
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) return;
        t->flags |= GGML_TENSOR_FLAG_OUTPUT;
        ++refused;
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (node->op != GGML_OP_MUL && node->op != GGML_OP_ADD) continue;
        ggml_tensor * a = node->src[0];
        ggml_tensor * b = node->src[1];
        if (!a || !b) continue;
        // One node read as both operands (n * n after a norm, a product added to itself): if the step fuses after it,
        // the kernel reads the node it never wrote as the step's other operand.
        if (a == b) {
            if (is_norm(a) || a->op == GGML_OP_MUL || a->op == GGML_OP_ADD) refuse(a);
            continue;
        }
        // NORM + MUL + ADD whose ADD reads the norm itself beside the product: n + n * s, n * s + n.
        if (node->op != GGML_OP_ADD) continue;
        for (int s = 0; s < 2; ++s) {
            const ggml_tensor * product = node->src[s];
            ggml_tensor * norm = node->src[1 - s];
            if (product->op == GGML_OP_MUL && is_norm(norm) && (product->src[0] == norm || product->src[1] == norm))
                refuse(norm);
        }
    }
    return refused;
#else
    (void)graph;
    return 0;
#endif
}

namespace {
void insert_dependencies(ggml_context * ctx, ggml_cgraph * graph, const Dependencies & dependencies) {
    if (dependencies.empty()) return;

    std::unordered_set<ggml_tensor *> nodes(graph->nodes, graph->nodes + graph->n_nodes);
    // Gallocr never reuses an OUTPUT tensor's storage: the base is retained as well as its view (pinning a view alone does
    // not keep the underlying allocation from reuse by another alias).
    auto keep_to_end = [](const std::vector<ggml_tensor *> & keep) {
        for (auto * tensor : keep)
            for (auto * storage = tensor; storage; storage = storage->view_src)
                ggml_set_output(storage);
    };
    size_t count = 0;
    for (const auto & entry : dependencies) {
        // A dependency until a node past the graph's end: ggml-cuda's top-k MoE fusion (at bb877c0) keeps its chain's inputs
        // until the node after the chain, nodes[i + chain], which for a chain closing the graph is nodes[n_nodes] (the slot
        // tsg_collect_graph_optimize_dependencies cleared; a leaf if the node array is full). Kept to the end instead: a
        // V4.1 prompt chunk whose last layer's experts were dead (its route weights an effect) ended on that chain and failed.
        if (!nodes.count(entry.first)) continue;
        count += (entry.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }
    for (const auto & entry : dependencies) {
        if (nodes.count(entry.first)) continue;
        keep_to_end(entry.second);
        // Said once (the ops kept, the graph's last node): which chain closed a graph.
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            std::string ops;
            for (size_t k = 0; k < entry.second.size() && k < 16; ++k)
                ops += std::string(k ? " " : "") + ggml_op_desc(entry.second[k]);
            std::fprintf(stderr, "[graph optimize] the backend kept %zu tensors (%s) until a node past the graph's end (its last: %s); "
                                 "kept to the end instead\n", entry.second.size(), ops.c_str(),
                         graph->n_nodes > 0 ? ggml_op_desc(graph->nodes[graph->n_nodes - 1]) : "none");
        }
    }
    const size_t tensor_overhead = ggml_tensor_overhead();
    const bool graph_room = count <= size_t(graph->size - graph->n_nodes);
    const bool context_room = ctx && ggml_used_mem(ctx) <= ggml_get_mem_size(ctx) &&
        count <= (ggml_get_mem_size(ctx) - ggml_used_mem(ctx)) / tensor_overhead;
    if (!graph_room || !context_room) {
        for (const auto & entry : dependencies) keep_to_end(entry.second);
        return;
    }

    std::vector<ggml_tensor *> original(graph->nodes, graph->nodes + graph->n_nodes);
    graph->n_nodes = 0;
    for (auto * node : original) {
        graph->nodes[graph->n_nodes++] = node;
        const auto found = dependencies.find(node);
        if (found == dependencies.end()) continue;
        const auto & keep = found->second;
        for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
            // ggml_view_tensor is an OP_NONE metadata view. Its source edges
            // extend allocator lifetimes without adding computation, just as
            // in upstream ggml_backend_sched's allocation graph.
            auto * dep = ggml_view_tensor(ctx, keep[k]);
            for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); ++s)
                dep->src[s] = keep[k + s];
            ggml_set_name(dep, "tsg.optimizer_allocation_dependency");
            graph->nodes[graph->n_nodes++] = dep;
        }
    }
}
}
