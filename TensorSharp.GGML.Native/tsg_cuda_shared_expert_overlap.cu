// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the root of this repository.

#include "tsg_shared_expert_overlap.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "tsg_cuda_ggml_common.cuh"
#include "ggml_ops_dsv4_fused.h"
#include "ggml_ops_scaled_products.h"
#include "tsg_cuda_graph_keys.h"

#include <array>
#include <cstring>
#include <memory>
#include <vector>

namespace
{
    struct SharedBranch
    {
        ggml_context* context = nullptr;
        ggml_cgraph* graph = nullptr;
        ggml_backend_t backend = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t start = nullptr, done = nullptr;
        std::array<ggml_tensor*, 4> inputs{}, outputs{};

        ~SharedBranch()
        {
            if (done != nullptr) cudaEventDestroy(done);
            if (start != nullptr) cudaEventDestroy(start);
            if (context != nullptr) ggml_free(context);
        }
    };
}

struct TsgSharedExpertOverlap
{
    ggml_backend_t backend = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<std::unique_ptr<SharedBranch>> branches;

    ~TsgSharedExpertOverlap()
    {
        branches.clear();
        if (backend != nullptr) ggml_backend_free(backend);
    }
};

TsgSharedExpertOverlap* tsg_shared_expert_overlap_new(ggml_backend_t main_backend)
{
    auto* main = static_cast<ggml_backend_cuda_context*>(main_backend->context);
    const int cc = ggml_cuda_info().devices[main->device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_BLACKWELL || cc >= GGML_CUDA_CC_RUBIN) return nullptr;

    // The alternate backend owns a separate CUDA stream and temporary allocations. Ordinary ggml
    // graph evaluation on the main context can reuse its scratch immediately after submission.
    auto overlap = std::make_unique<TsgSharedExpertOverlap>();
    overlap->backend = ggml_backend_cuda_init(main->device);
    if (overlap->backend == nullptr) return nullptr;
    auto* side = static_cast<ggml_backend_cuda_context*>(overlap->backend->context);
    overlap->stream = side->stream(side->device, 0);
    return overlap.release();
}

void tsg_shared_expert_overlap_free(TsgSharedExpertOverlap* overlap) { delete overlap; }

void* tsg_shared_expert_overlap_add(TsgSharedExpertOverlap* overlap, ggml_tensor* x, ggml_tensor* gate,
                                    ggml_tensor* up, ggml_tensor* down)
{
    auto branch = std::make_unique<SharedBranch>();
    constexpr int graph_slots = 16;
    branch->context = ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_slots, false), nullptr, true});
    if (branch->context == nullptr) return nullptr;
    branch->backend = overlap->backend;
    branch->stream = overlap->stream;
    if (cudaEventCreateWithFlags(&branch->start, cudaEventDisableTiming) != cudaSuccess
        || cudaEventCreateWithFlags(&branch->done, cudaEventDisableTiming) != cudaSuccess)
        return nullptr;

    // Only local leaf headers enter the subgraph. They are rebound to the same device weights
    // and activations before submission, while the usual GGML ops retain their arithmetic.
    const std::array<ggml_tensor*, 4> source = { x, gate, up, down };
    for (std::size_t i = 0; i < source.size(); ++i)
        branch->inputs[i] = ggml_new_tensor_2d(branch->context, source[i]->type, source[i]->ne[0], source[i]->ne[1]);
    const auto& in = branch->inputs;
    auto& out = branch->outputs;
    out[0] = tsg_mul_mat(branch->context, in[1], in[0]);
    out[1] = tsg_mul_mat(branch->context, in[2], in[0]);
    out[2] = ggml_swiglu_split(branch->context, out[0], out[1]);
    out[3] = tsg_mul_mat(branch->context, in[3], out[2]);
    branch->graph = ggml_new_graph_custom(branch->context, graph_slots, false);
    ggml_build_forward_expand(branch->graph, out[3]);
    const void* key = ggml_graph_node(branch->graph, 0);
    tsg_cuda_disable_graphs(overlap->backend, &key, 1);

    overlap->branches.push_back(std::move(branch));
    return overlap->branches.back().get();
}

void tsg_shared_expert_overlap_compute(ggml_tensor* result, ggml_backend_t backend)
{
    ggml_custom_op_params params;
    std::memcpy(&params, result->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    const auto* branch = static_cast<const SharedBranch*>(desc->object);
    auto* main = static_cast<ggml_backend_cuda_context*>(backend->context);
    const cudaStream_t stream = main->stream(main->device, 0);
    if (desc->kind == TSG_SHARED_EXPERT_JOIN)
    {
        CUDA_CHECK(cudaStreamWaitEvent(stream, branch->done));
        return;
    }

    for (std::size_t i = 0; i < branch->inputs.size(); ++i)
    {
        branch->inputs[i]->buffer = result->src[i]->buffer;
        branch->inputs[i]->data = result->src[i]->data;
    }
    auto* base = static_cast<char*>(result->data);
    auto* scratch = base + ggml_nbytes(branch->outputs.back());
    for (std::size_t i = 0; i < branch->outputs.size() - 1; ++i)
    {
        ggml_tensor* out = branch->outputs[i];
        out->buffer = result->buffer;
        out->data = scratch;
        scratch += ggml_nbytes(out);
    }
    GGML_ASSERT(scratch <= base + ggml_nbytes(result));
    branch->outputs.back()->buffer = result->buffer;
    branch->outputs.back()->data = base;

    cudaStreamCaptureStatus capturing;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capturing));
    CUDA_CHECK(cudaEventRecord(branch->start, stream));
    CUDA_CHECK(cudaStreamWaitEvent(branch->stream, branch->start));
    GGML_ASSERT(ggml_backend_graph_compute_async(branch->backend, branch->graph) == GGML_STATUS_SUCCESS);
    CUDA_CHECK(cudaEventRecord(branch->done, branch->stream));
    // In eager execution the parent may take an error path before reaching the join. Keep its
    // normal completion and error barriers sufficient by queuing the wait before returning.
    if (capturing != cudaStreamCaptureStatusActive) CUDA_CHECK(cudaStreamWaitEvent(stream, branch->done));
}
