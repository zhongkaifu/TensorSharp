// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
#include "ggml_ops_graph_optimize.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
struct request { std::vector<ggml_tensor *> keep; ggml_tensor * until; };
request * active = nullptr;
void require(bool ok, const char * message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void optimizer(ggml_backend_t, ggml_cgraph *, ggml_backend_graph_optimize_params * params) {
    for (auto * kept : active->keep) {
        params->add_alloc_dep(params->user_data, kept, active->until);
        params->add_alloc_dep(params->user_data, kept, active->until); // duplicate must not create another edge
    }
}
void fused_read(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * data) {
    const auto * kept = static_cast<const ggml_tensor *>(data);
    const auto * a = static_cast<const float *>(kept->data);
    const auto * x = static_cast<const float *>(src->data);
    auto * y = static_cast<float *>(dst->data);
    for (int64_t i = ith; i < ggml_nelements(dst); i += nth) y[i] = x[i] + a[i];
}

void lifetime_test(ggml_backend_t backend, int mode, bool view) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    auto * a = ggml_sqr(ctx, input);
    auto * kept = view ? ggml_view_1d(ctx, a, 1024, 0) : a;
    auto * b = ggml_scale(ctx, kept, 2.0f);
    auto * c = ggml_scale(ctx, b, 3.0f);
    // A fused backend still reads a after its last formal graph consumer b.
    // Its extra allocator dependency is the sole protection against aliasing.
    auto * output = ggml_map_custom1(ctx, c, fused_read, 4, kept);
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    const int original_count = graph->n_nodes;
    request req{{kept}, output}; active = &req;
    const int original_size = graph->size;
    if (mode == 1) graph->size = graph->n_nodes; // force graph-capacity fallback
    tsg_optimize_graph_with_alloc_dependencies(backend, mode == 2 ? nullptr : ctx, graph);
    graph->size = original_size;
    if (mode == 0) {
        require(graph->n_nodes == original_count + 1, "dependency was not inserted or duplicate was retained");
        auto * dep = graph->nodes[graph->n_nodes - 1];
        require(dep->op == GGML_OP_NONE && dep->src[0] == kept && dep->src[1] == nullptr,
                "allocation dependency is not a no-op source view");
        require((a->flags & GGML_TENSOR_FLAG_OUTPUT) == 0, "ordinary dependency pinned storage for entire graph");
    } else {
        require(graph->n_nodes == original_count, "fallback grew graph past capacity");
        require((a->flags & GGML_TENSOR_FLAG_OUTPUT) != 0, "fallback failed to retain storage base");
    }
    auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(ggml_gallocr_alloc_graph(allocator, graph), "graph allocation");
    require(a->data != b->data && a->data != c->data, "fused input reused before its final read");
    std::vector<float> values(1024), actual(1024);
    for (int i = 0; i < 1024; ++i) values[i] = float(i % 37 - 18) / 16.0f;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compute with allocation dependencies");
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (int i = 0; i < 1024; ++i)
        require(std::abs(actual[i] - 7 * values[i] * values[i]) < 1e-6, "fused read observed overwritten storage");
    ggml_gallocr_free(allocator);
    ggml_free(ctx);
}

void grouped_dependencies_test(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    auto * output = ggml_sqr(ctx, input);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    request req{{}, output};
    for (int i = 0; i < GGML_MAX_SRC + 3; ++i) req.keep.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
    active = &req;
    tsg_optimize_graph_with_alloc_dependencies(backend, ctx, graph);
    require(graph->n_nodes == 3, "dependencies exceeding source capacity were not split");
    for (int i = 0; i < GGML_MAX_SRC + 3; ++i)
        require(graph->nodes[1 + i / GGML_MAX_SRC]->src[i % GGML_MAX_SRC] == req.keep[i], "lost dependency source");
    // A dependency until a tensor that is no node of the graph (ggml-cuda's top-k MoE fusion names nodes[n_nodes] for a
    // chain closing the graph) keeps its tensors to the end: output-flagged, no node added.
    req.until = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    tsg_optimize_graph_with_alloc_dependencies(backend, ctx, graph);
    require(graph->n_nodes == 3, "out-of-graph dependency added a node");
    for (auto * kept : req.keep)
        require((kept->flags & GGML_TENSOR_FLAG_OUTPUT) != 0, "out-of-graph dependency did not keep its tensor to the end");
    ggml_free(ctx);
}

// Scheduler scratch (ggml >= 1.3, add_scratch): ggml-cuda's fused RMS_NORM -> MUL writes q8_1 rows there that later
// products read. Here a custom op at `first` writes 5 * x into the scratch and one at `last` adds it, three nodes later,
// with the intermediates in between allocated while the scratch must stay intact. Like ggml-cuda, the ops use the scratch
// only when it holds the rows (a scratch given no memory is ignored).
constexpr int64_t scratch_count = 1024;
struct scratch_request { ggml_tensor * first; ggml_tensor * last; ggml_tensor * granted; };
scratch_request * scratch_active = nullptr;
void scratch_optimizer(ggml_backend_t, ggml_cgraph *, ggml_backend_graph_optimize_params * params) {
    scratch_active->granted = params->add_scratch(params->user_data, scratch_count * sizeof(float), scratch_active->first,
                                                  scratch_active->last);
}
bool scratch_usable(const ggml_tensor * scratch) {
    return scratch && scratch->data && ggml_nbytes(scratch) >= size_t(scratch_count) * sizeof(float);
}
void scratch_write(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * data) {
    const auto * request = static_cast<const scratch_request *>(data);
    const auto * x = static_cast<const float *>(src->data);
    auto * y = static_cast<float *>(dst->data);
    auto * keep = scratch_usable(request->granted) ? static_cast<float *>(request->granted->data) : nullptr;
    for (int64_t i = ith; i < ggml_nelements(dst); i += nth) {
        y[i] = x[i];
        if (keep) keep[i] = 5 * x[i];
    }
}
void scratch_read(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * data) {
    const auto * request = static_cast<const scratch_request *>(data);
    const auto * x = static_cast<const float *>(src->data);
    auto * y = static_cast<float *>(dst->data);
    const auto * keep = scratch_usable(request->granted) ? static_cast<const float *>(request->granted->data) : nullptr;
    for (int64_t i = ith; i < ggml_nelements(dst); i += nth) y[i] = x[i] + (keep ? keep[i] : 0.0f);
}
// A scale the allocator cannot run in place (MAP_CUSTOM1), so each intermediate takes memory of its own: freed scratch
// memory would be handed to one.
void scale_apart(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * data) {
    const float factor = *static_cast<const float *>(data);
    const auto * x = static_cast<const float *>(src->data);
    auto * y = static_cast<float *>(dst->data);
    for (int64_t i = ith; i < ggml_nelements(dst); i += nth) y[i] = factor * x[i];
}
bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const auto * a0 = static_cast<const char *>(a->data);
    const auto * b0 = static_cast<const char *>(b->data);
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}
int index_of(const ggml_cgraph * graph, const ggml_tensor * node) {
    for (int i = 0; i < graph->n_nodes; ++i) if (graph->nodes[i] == node) return i;
    return -1;
}

// placement: 0 first..last in order, 1 no slot in the graph, 2 `first` not a node, 3 `last` before `first`, 4 `last` null.
// home: 0 the graph's context, 1 a full context and a storage, 2 a full context and no storage (refused).
void scratch_test(ggml_backend_t backend, int placement, int home) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * full = ggml_init({0, nullptr, true});
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, scratch_count);
    auto * a = ggml_sqr(ctx, input);
    scratch_request request{};
    auto * first = ggml_map_custom1(ctx, a, scratch_write, 1, &request);
    static float factors[3] = {2.0f, 3.0f, 0.5f};
    auto * b = ggml_map_custom1(ctx, first, scale_apart, 1, &factors[0]);
    auto * c = ggml_map_custom1(ctx, b, scale_apart, 1, &factors[1]);
    auto * d = ggml_map_custom1(ctx, c, scale_apart, 1, &factors[2]);
    auto * last = ggml_map_custom1(ctx, d, scratch_read, 1, &request);
    auto * output = ggml_scale(ctx, last, 1.0f);
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    const int original_count = graph->n_nodes;
    const std::vector<ggml_tensor *> built(graph->nodes, graph->nodes + graph->n_nodes);
    request.first = placement == 2 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : placement == 3 ? last : first;
    request.last = placement == 3 ? first : placement == 4 ? nullptr : last;
    scratch_active = &request;
    tsg_graph_optimize_storage storage;
    const int original_size = graph->size;
    if (placement == 1) graph->size = graph->n_nodes;
    try {
        tsg_optimize_graph_with_alloc_dependencies(backend, home == 0 ? ctx : full, graph, home == 1 ? &storage : nullptr);
    } catch (const std::runtime_error &) {
        require(home == 2, "scratch refused with room for it");
        graph->size = original_size;
        ggml_free(full);
        ggml_free(ctx);
        return;
    }
    require(home != 2, "scratch granted from a full context without a storage");
    graph->size = original_size;
    auto * scratch = request.granted;
    require(scratch && scratch->type == GGML_TYPE_I8 && scratch->op == GGML_OP_NONE, "scratch is not a 1-d I8 tensor");
    const bool placed = placement == 0 || placement == 4;
    if (placed) {
        require(ggml_nbytes(scratch) == scratch_count * sizeof(float), "scratch lost its size");
        require(graph->n_nodes == original_count + 1 + (placement == 0), "scratch or its release not inserted");
        require(index_of(graph, scratch) == index_of(graph, first) - 1, "scratch is not right before its first node");
        if (placement == 0) {
            auto * release = graph->nodes[index_of(graph, last) + 1];
            require(release->op == GGML_OP_NONE && release->src[0] == scratch, "scratch is not released after its last node");
            require((scratch->flags & GGML_TENSOR_FLAG_OUTPUT) == 0, "scratch kept to the end");
        } else {
            require((scratch->flags & GGML_TENSOR_FLAG_OUTPUT) != 0, "scratch until past the end not kept to the end");
        }
    } else {
        require(ggml_nbytes(scratch) == 0, "unplaceable scratch kept memory");
        require(graph->n_nodes == original_count && index_of(graph, scratch) < 0, "unplaceable scratch inserted");
    }
    auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    require(ggml_gallocr_alloc_graph(allocator, graph), "graph allocation");
    if (placed) {
        require(scratch->data != nullptr, "scratch not allocated");
        for (auto * live : {first, b, c, d, last})
            require(!overlaps(scratch, live), "scratch shares memory with a node it must outlive");
    }
    // The storage knows what was put in for the allocator. Taken out, the graph is the one that was built, and the scratch keeps
    // its memory (computed below).
    if (home == 1) {
        require(tsg_drop_allocation_nodes(graph, storage) == int(placed) + int(placement == 0), "the allocator's nodes were not dropped");
        require(std::equal(built.begin(), built.end(), graph->nodes, graph->nodes + graph->n_nodes), "the built graph was not restored");
        require(tsg_drop_allocation_nodes(graph, storage) == 0, "a node was dropped twice");
    }
    std::vector<float> values(scratch_count), actual(scratch_count);
    for (int64_t i = 0; i < scratch_count; ++i) values[i] = float(i % 29 - 14) / 8.0f;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "compute with scratch");
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    // 3x from the scales, 5x from the scratch where the graph has it.
    const float factor = placed ? 8.0f : 3.0f;
    for (int64_t i = 0; i < scratch_count; ++i)
        require(std::abs(actual[i] - factor * values[i] * values[i]) < 1e-5f, "scratch read observed overwritten memory");
    ggml_gallocr_free(allocator);
    ggml_free(full);
    ggml_free(ctx);
}

// The Metal embedding path's collector has no context to make scratch in: refused by name.
void scratch_refused_by_collector_test(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024 * 1024, nullptr, true});
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    auto * output = ggml_sqr(ctx, input);
    auto * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, output);
    scratch_request request{output, output, nullptr};
    scratch_active = &request;
    tsg_alloc_dependencies dependencies;
    bool refused = false;
    try { tsg_collect_graph_optimize_dependencies(backend, graph, dependencies); }
    catch (const std::runtime_error &) { refused = true; }
    require(refused, "collector granted scratch it cannot place");
    ggml_free(ctx);
}
} // namespace

int main() {
    auto backend = ggml_backend_cpu_init();
    require(backend != nullptr, "CPU backend");
    ggml_backend_cpu_set_n_threads(backend, 4);
    auto original = backend->iface.graph_optimize;
    backend->iface.graph_optimize = optimizer;
    for (int mode = 0; mode < 3; ++mode)
        for (bool view : {false, true}) lifetime_test(backend, mode, view);
    grouped_dependencies_test(backend);
    backend->iface.graph_optimize = scratch_optimizer;
    for (int placement = 0; placement < 5; ++placement)
        for (int home = 0; home < 3; ++home) scratch_test(backend, placement, home);
    scratch_refused_by_collector_test(backend);
    backend->iface.graph_optimize = original;
    ggml_backend_free(backend);
    std::puts("PASS: direct graph optimizer retains fused inputs and views and places scheduler scratch, including the fallbacks");
}
