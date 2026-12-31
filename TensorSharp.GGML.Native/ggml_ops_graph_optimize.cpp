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
#include <cstdint>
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

    // One scheduler scratch a backend asked for: allocated before `first` runs, released once `last` has run.
    struct Scratch { ggml_tensor * tensor; ggml_tensor * first; ggml_tensor * last; };

    // What tsg_optimize_graph_with_alloc_dependencies collects from the backend's optimizer.
    struct Requests {
        Dependencies dependencies;               // add_alloc_dep's, and each scratch's release at its `last`
        std::vector<Scratch> scratch;            // add_scratch's, in request order
        ggml_context * ctx = nullptr;            // where scratch is made while it has room
        tsg_graph_optimize_storage * storage = nullptr;   // where it is made once ctx is full
    };

    void add_request_dependency(void * data, ggml_tensor * tensor, ggml_tensor * until) {
        add_dependency(&static_cast<Requests *>(data)->dependencies, tensor, until);
    }

    bool has_room_for_tensor(ggml_context * ctx) {
        return ctx && ggml_used_mem(ctx) <= ggml_get_mem_size(ctx) &&
               ggml_get_mem_size(ctx) - ggml_used_mem(ctx) >= ggml_tensor_overhead();
    }

    // Where a tensor the optimizer's requests need is made: the graph's context while it has room, then the storage.
    ggml_context * home(ggml_context * ctx, tsg_graph_optimize_storage * storage) {
        return has_room_for_tensor(ctx) ? ctx : storage ? storage->context() : nullptr;
    }

    // The scheduler's add_scratch (ggml-backend.cpp, ggml_backend_sched_split_graph): a 1-d I8 tensor of nbytes that is no
    // node of the graph yet; insert_requests places it before `first` and releases it after `last`. ggml-cuda keeps
    // pointers to it (the producer's extra) for as long as it runs the graph, so it lives as long as the graph's context.
    ggml_tensor * grant_scratch(void * data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
        auto & requests = *static_cast<Requests *>(data);
        if (nbytes == 0 || nbytes > size_t(INT64_MAX) || !first)
            throw std::runtime_error("Backend optimizer requested " + std::to_string(nbytes) +
                                     " bytes of scheduler scratch without a size or a first node");
        ggml_context * where = home(requests.ctx, requests.storage);
        if (!where)
            throw std::runtime_error("Backend optimizer requested " + std::to_string(nbytes) +
                                     " bytes of scheduler scratch, and the graph's context has no room for it");
        ggml_tensor * scratch = ggml_new_tensor_1d(where, GGML_TYPE_I8, int64_t(nbytes));
        ggml_format_name(scratch, "tsg.scratch-%zu (%s)", requests.scratch.size(), first->name);
        requests.scratch.push_back({scratch, first, last});
        // The scratch has no other user: the dependency at `last` is what releases it.
        add_dependency(&requests.dependencies, scratch, last);
        return scratch;
    }

    // Upstream ggml added add_scratch to the optimize parameters (between add_alloc_dep and user_data): a backend may ask
    // the scheduler's allocator for shared scratch. A caller with no context to make it in refuses it by name rather than
    // handing back a null pointer.
    ggml_tensor * refuse_scratch(void *, size_t nbytes, ggml_tensor *, ggml_tensor *) {
        throw std::runtime_error("Backend optimizer requested " + std::to_string(nbytes) +
                                 " bytes of scheduler scratch, which this graph allocation does not provide");
    }

    // Set add_scratch where the ggml revision has it; older revisions have no such field.
    template <typename Params>
    auto set_scratch(Params & params, ggml_tensor * (*handler)(void *, size_t, ggml_tensor *, ggml_tensor *), int)
        -> decltype(params.add_scratch = handler, void()) {
        params.add_scratch = handler;
    }
    template <typename Params>
    void set_scratch(Params &, ggml_tensor * (*)(void *, size_t, ggml_tensor *, ggml_tensor *), long) {}

    // By field, not position: the struct's layout differs between ggml revisions. A backend may name the node after a
    // fused chain as the end of its inputs' lifetimes, nodes[n_nodes] for a chain that closes the graph: that slot is
    // cleared, so the request reads null (to the end) rather than a stale pointer, which could name another node of this
    // graph.
    void run_optimizer(ggml_backend_t backend, ggml_cgraph * graph,
                       void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
                       ggml_tensor * (*add_scratch)(void *, size_t, ggml_tensor *, ggml_tensor *), void * user_data) {
        ggml_backend_graph_optimize_params params{};
        params.add_alloc_dep = add_alloc_dep;
        params.user_data = user_data;
        set_scratch(params, add_scratch, 0);
        if (graph->n_nodes < graph->size) graph->nodes[graph->n_nodes] = nullptr;
        backend->iface.graph_optimize(backend, graph, &params);
    }

    void insert_dependencies(ggml_context * ctx, ggml_cgraph * graph, const Dependencies & dependencies);
    void insert_requests(ggml_context * ctx, tsg_graph_optimize_storage * storage, ggml_cgraph * graph,
                         Dependencies & dependencies, std::vector<Scratch> & scratch);
}

tsg_graph_optimize_storage::~tsg_graph_optimize_storage() {
    for (auto * ctx : contexts_) ggml_free(ctx);
}

ggml_context * tsg_graph_optimize_storage::context() {
    if (contexts_.empty() || !has_room_for_tensor(contexts_.back())) {
        constexpr size_t tensors = 64;
        ggml_context * ctx = ggml_init({tensors * ggml_tensor_overhead(), nullptr, true});
        if (!ctx) throw std::runtime_error("graph optimize: cannot make a context for the backend's scratch");
        contexts_.push_back(ctx);
    }
    return contexts_.back();
}

void tsg_collect_graph_optimize_dependencies(ggml_backend_t backend, ggml_cgraph * graph, tsg_alloc_dependencies & dependencies) {
    if (!backend || !graph || !backend->iface.graph_optimize) return;
    run_optimizer(backend, graph, add_dependency, refuse_scratch, &dependencies);
}

void tsg_optimize_graph_with_alloc_dependencies(ggml_backend_t backend, ggml_context * ctx, ggml_cgraph * graph,
                                                tsg_graph_optimize_storage * storage) {
    if (!backend || !graph || !backend->iface.graph_optimize) return;
    Requests requests;
    requests.ctx = ctx;
    requests.storage = storage;
    run_optimizer(backend, graph, add_request_dependency, grant_scratch, &requests);
    insert_requests(ctx, storage, graph, requests.dependencies, requests.scratch);
}

int tsg_drop_allocation_nodes(ggml_cgraph * graph, const tsg_graph_optimize_storage & storage) {
    if (!graph || storage.allocation_nodes.empty()) return 0;
    const std::unordered_set<const ggml_tensor *> dropped(storage.allocation_nodes.begin(), storage.allocation_nodes.end());
    const auto end = std::remove_if(graph->nodes, graph->nodes + graph->n_nodes,
                                    [&dropped](const ggml_tensor * node) { return dropped.count(node) != 0; });
    const int count = graph->n_nodes - int(end - graph->nodes);
    graph->n_nodes -= count;
    return count;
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

int tsg_reuse_memory_late(ggml_backend_buffer_type_t type, ggml_context * ctx, ggml_cgraph * graph, tsg_graph_optimize_storage & storage,
                          const std::vector<bool> & ahead, int nodes, size_t bytes) {
    const int n = graph ? graph->n_nodes : 0;
    const auto root = [](ggml_tensor * t) {
        while (t->view_src) t = t->view_src;
        return t;
    };
    // The last node that reads each result or a view of it, in the order of the results, and what the nodes have taken so far.
    std::vector<std::pair<ggml_tensor *, int>> results;
    std::unordered_map<ggml_tensor *, size_t> place;
    std::vector<size_t> taken(size_t(n) + 1, 0);
    const auto read = [&](ggml_tensor * t, int at) {
        t = root(t);
        if (t->data || t->buffer || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) return;
        const auto [found, fresh] = place.emplace(t, results.size());
        if (fresh) results.emplace_back(t, at);
        else results[found->second].second = at;
    };
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = graph->nodes[i];
        read(node, i);
        for (auto * src : node->src)
            if (src) read(src, i);
        taken[size_t(i) + 1] = taken[size_t(i)] + (node->view_src || node->data ? 0 : ggml_backend_buft_get_alloc_size(type, node));
    }
    // Every eighth node gives memory back, so that few nodes say it. One that would take more than is left does so behind it.
    Dependencies until;
    int kept = 0;
    for (const auto & [tensor, at] : results) {
        if (!ahead[size_t(at)]) continue;
        int end = at;
        while (end + 1 < n && ahead[size_t(end) + 1] && (end - at < nodes || (end + 1) % 8 != 0) && taken[size_t(end) + 2] - taken[size_t(at) + 1] <= bytes) ++end;
        if (end == at) continue;
        until[graph->nodes[end]].push_back(tensor);
        ++kept;
    }
    size_t count = 0;
    for (const auto & entry : until) count += (entry.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    if (count == 0 || count > size_t(graph->size - n)) return 0;
    std::vector<Scratch> none;
    insert_requests(ctx, &storage, graph, until, none);
    return kept;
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
// Gallocr never reuses an OUTPUT tensor's storage: the base is retained as well as its view (pinning a view alone does
// not keep the underlying allocation from reuse by another alias).
void keep_to_end(const std::vector<ggml_tensor *> & keep) {
    for (auto * tensor : keep)
        for (auto * storage = tensor; storage; storage = storage->view_src)
            ggml_set_output(storage);
}

// A scratch the graph cannot place gets no memory: 0 bytes, which ggml-cuda's producer never writes (its rows do not fit)
// and its readers never find written, so the products quantize their inputs themselves. It is no node of the graph and its
// release is dropped, so the allocator never sees it.
void give_no_memory(Dependencies & dependencies, const Scratch & scratch) {
    scratch.tensor->ne[0] = 0;
    for (auto & entry : dependencies) {
        auto & keep = entry.second;
        keep.erase(std::remove(keep.begin(), keep.end(), scratch.tensor), keep.end());
    }
}

void say_once_scratch_without_memory(size_t count, const char * why) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr, "[graph optimize] %zu scheduler scratch request(s) of the backend got no memory (%s); the graph runs "
                             "without them\n", count, why);
}

void insert_requests(ggml_context * ctx, tsg_graph_optimize_storage * storage, ggml_cgraph * graph,
                     Dependencies & dependencies, std::vector<Scratch> & scratch) {
    if (dependencies.empty() && scratch.empty()) return;

    std::unordered_map<ggml_tensor *, int> position;
    for (int i = 0; i < graph->n_nodes; ++i) position.emplace(graph->nodes[i], i);

    // A scratch is placed before its `first`, a node of the graph, and released after its `last`, which must not run
    // before it (the scheduler asserts both). One whose `last` is past the graph's end (null or not a node) is kept to the
    // end like any such dependency.
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> placed;
    size_t misplaced = 0;
    for (const auto & request : scratch) {
        const auto first = position.find(request.first);
        const auto last = request.last ? position.find(request.last) : position.end();
        if (first == position.end() || (last != position.end() && last->second < first->second)) {
            give_no_memory(dependencies, request);
            ++misplaced;
            continue;
        }
        placed[request.first].push_back(request.tensor);
    }
    if (misplaced) say_once_scratch_without_memory(misplaced, "its first node is not in the graph or runs after its last");
    size_t scratch_nodes = 0;
    for (const auto & entry : placed) scratch_nodes += entry.second.size();

    size_t count = 0;
    for (const auto & entry : dependencies) {
        // A dependency until a node past the graph's end: ggml-cuda's top-k MoE fusion (at bb877c0) keeps its chain's inputs
        // until the node after the chain, nodes[i + chain], which for a chain closing the graph is nodes[n_nodes] (the slot
        // tsg_collect_graph_optimize_dependencies cleared; a leaf if the node array is full). Kept to the end instead: a
        // V4.1 prompt chunk whose last layer's experts were dead (its route weights an effect) ended on that chain and failed.
        if (!position.count(entry.first)) continue;
        count += (entry.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }
    for (const auto & entry : dependencies) {
        if (position.count(entry.first) || entry.second.empty()) continue;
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
    // The views need ctx (or the storage); the scratch tensors exist already, but every one needs a slot in the graph.
    const size_t tensor_overhead = ggml_tensor_overhead();
    const bool graph_room = count + scratch_nodes <= size_t(graph->size - graph->n_nodes);
    const bool context_room = count == 0 || storage || (ctx && ggml_used_mem(ctx) <= ggml_get_mem_size(ctx) &&
        count <= (ggml_get_mem_size(ctx) - ggml_used_mem(ctx)) / tensor_overhead);
    if (!graph_room || !context_room) {
        for (const auto & entry : placed)
            for (auto * tensor : entry.second) give_no_memory(dependencies, {tensor, entry.first, nullptr});
        if (scratch_nodes) say_once_scratch_without_memory(scratch_nodes, "no room in the graph or its context");
        for (const auto & entry : dependencies) keep_to_end(entry.second);
        return;
    }

    std::vector<ggml_tensor *> original(graph->nodes, graph->nodes + graph->n_nodes);
    graph->n_nodes = 0;
    const auto place = [graph, storage](ggml_tensor * tensor) {
        graph->nodes[graph->n_nodes++] = tensor;
        if (storage) storage->allocation_nodes.push_back(tensor);
    };
    for (auto * node : original) {
        // Before the node: the allocator gives a scratch its memory here, as the scheduler puts it right before its first
        // user. Its only other edge is its release, below at its `last`.
        if (const auto first = placed.find(node); first != placed.end())
            for (auto * tensor : first->second) place(tensor);
        graph->nodes[graph->n_nodes++] = node;
        const auto found = dependencies.find(node);
        if (found == dependencies.end()) continue;
        const auto & keep = found->second;
        for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
            // ggml_view_tensor is an OP_NONE metadata view. Its source edges
            // extend allocator lifetimes without adding computation, just as
            // in upstream ggml_backend_sched's allocation graph.
            auto * dep = ggml_view_tensor(home(ctx, storage), keep[k]);
            for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); ++s)
                dep->src[s] = keep[k + s];
            ggml_set_name(dep, "tsg.optimizer_allocation_dependency");
            place(dep);
        }
    }
}

void insert_dependencies(ggml_context * ctx, ggml_cgraph * graph, const Dependencies & dependencies) {
    Dependencies copy = dependencies;
    std::vector<Scratch> none;
    insert_requests(ctx, nullptr, graph, copy, none);
}
}
