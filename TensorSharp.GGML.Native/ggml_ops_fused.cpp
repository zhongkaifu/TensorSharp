// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
#include "ggml_ops_internal.h"
#include <tuple>
#include "ggml_ops_attention_precision.h"
#include "ggml_ops_matmul_precision.h"
#include "ggml_ops_dsv4_fused.h"
#include "embedding_cpu_matmul.h"
#include "embedding_cpu_attention.h"
#if defined(TSG_GGML_USE_METAL)
#include "ggml_gemma4_audio_metal_precision.h"
#endif
#include <limits>

using namespace tsg;

namespace {

// ============================================================================
// Fused RMSNorm + Quantized MatMul: single GPU dispatch for two ops.
// result = matmul(rms_norm(input, norm_weight, eps), quant_weight)
// ============================================================================

// Per-rank parking for a tensor-parallel FFN graph: the driver runs it after
// this function returns, so the pooled context and the backend buffer have to
// outlive the call. Recycled when that rank builds its next one.
namespace
{
    struct FfnTpPending
    {
        PooledContextHandle context;
        BufferHandle buffer{ nullptr };
        std::vector<BufferHandle> host_ptr_buffers;
        std::vector<float> packed_input;
        tsg::TpRankPlan plan;

        void reset()
        {
            plan.clear();
            host_ptr_buffers.clear();
            packed_input.clear();
            buffer = BufferHandle(nullptr);
            context = PooledContextHandle();
        }
    };
    // Deliberately leaked (as the legacy Muse-Glimmer graph's g_mg_tp was): a static
    // destructor freeing a parked buffer at process exit aborts on ggml_cuda.
    // TSGgml_ReleaseFusedFfnTpGraphs is the release path.
    FfnTpPending* const g_ffn_tp = new FfnTpPending[tsg::TSG_MAX_DEVICES];
}

namespace
{
    // Byte ceiling for the activation set of ONE fused FFN graph. The op is
    // row-splittable, so a prompt whose single-shot graph would exceed this is
    // walked in slabs instead of demanding one enormous device buffer -- the
    // 27B/1073-token multimodal prefill that motivated this asked for 645 MiB
    // in a single cudaMalloc and died. Override with TS_GGML_FFN_GRAPH_BUDGET_MB
    // (0 disables slabbing entirely).
    std::size_t ffn_graph_budget_bytes()
    {
        static const std::size_t s_budget = []() -> std::size_t {
            const char* e = std::getenv("TS_GGML_FFN_GRAPH_BUDGET_MB");
            if (e != nullptr && e[0] != '\0')
            {
                char* end = nullptr;
                const long long mb = std::strtoll(e, &end, 10);
                if (end != e && mb >= 0)
                    return static_cast<std::size_t>(mb) * 1024ull * 1024ull;
            }
            return 512ull * 1024ull * 1024ull;
        }();
        return s_budget;
    }

    // Largest row slab whose graph activations fit the budget, clamped to
    // [1, rows]. `bytes_per_row` is the caller's per-row activation footprint.
    int ffn_rows_per_slab(int rows, std::size_t bytes_per_row)
    {
        const std::size_t budget = ffn_graph_budget_bytes();
        if (budget == 0 || bytes_per_row == 0)
            return rows;
        const std::size_t fit = budget / bytes_per_row;
        if (fit == 0)
            return 1;
        return fit >= static_cast<std::size_t>(rows) ? rows : static_cast<int>(fit);
    }
}

// ============================================================================
// Fully fused dense SwiGLU FFN with residual add: single GGML graph dispatch.
//
// residual += down_W ^T @ ( silu(gate_part) * up_part ),
//   where [gate_part | up_part] = gate_up_W ^T @ rms_norm(input, normW, eps)
//
// Combines what was previously 3 separate native dispatches:
//   1) FusedRmsNormMatMulQuant  (norm + gate_up matmul)
//   2) SiLUMul / SiLUMulSplit   (activation + multiply)
//   3) FusedMatMulQuantAdd      (down matmul + residual add)
// into a single GGML graph. Saves 2 graph builds, 2 backend allocations and
// 2 host<->backend syncs per FFN per layer per forward call. On Metal this
// dramatically lowers Metal command-buffer overhead which dominates FFN time
// for moderate sequence lengths.
static int fused_ffn_swiglu_quant_f32_slab(
    const TensorView2DDesc& residual_desc,
    const TensorView2DDesc& input_desc,
    void* norm_weight_data,
    int norm_weight_count,
    float eps,
    const QuantizedWeightDesc& gate_up_quant,
    const QuantizedWeightDesc& down_quant,
    int half_dim,
    int tp_degree,
    void** tp_plan_out,
    int* alloc_failed_out)
{
    if (alloc_failed_out != nullptr)
        *alloc_failed_out = 0;
    if (!ensure_backend())
        return 0;

    // Tensor-parallel build mode: the down projection is row-parallel, so its
    // output is this rank's partial sum and the residual add has to wait for the
    // ranks to agree. Build the graph, mark that cut, hand it back.
    // Plan mode needs BOTH a place to put the plan and a group that actually
        // spans ranks. The degree alone is not enough: one local rank per node is
        // a legitimate distributed shape. Nor is the pointer alone - this entry is
        // marshalled as `out IntPtr`, so C# hands it a non-null slot on EVERY call,
        // including a plain single-GPU decode. Gating on the pointer by itself put
        // that decode into plan mode: the graph was built, never executed, and the
        // caller read an untouched logits buffer - fluent-looking <pad> spam at
        // thousands of tokens/sec because no compute had happened at all.
        const bool tp_mode = tp_plan_out != nullptr &&
            (tp_degree > 1 || tsg::tp_global_degree(tp_degree) > 1);
    if (tp_mode)
    {
        *tp_plan_out = nullptr;
        g_ffn_tp[tsg::g_active_rank].reset();
    }

    if (!validate_desc(residual_desc, "residual") || !validate_desc(input_desc, "input"))
        return 0;

    if (norm_weight_data == nullptr || norm_weight_count <= 0)
    {
        set_last_error("fused_ffn_swiglu: invalid norm weight.");
        return 0;
    }

    if (gate_up_quant.data == nullptr || gate_up_quant.ne0 <= 0 || gate_up_quant.ne1 <= 0 || gate_up_quant.raw_bytes <= 0)
    {
        set_last_error("fused_ffn_swiglu: invalid gate_up weight descriptor.");
        return 0;
    }
    if (down_quant.data == nullptr || down_quant.ne0 <= 0 || down_quant.ne1 <= 0 || down_quant.raw_bytes <= 0)
    {
        set_last_error("fused_ffn_swiglu: invalid down weight descriptor.");
        return 0;
    }

    const int rows = input_desc.dim0;
    const int hidden = input_desc.dim1;
    const int gate_up_out = static_cast<int>(gate_up_quant.ne1);
    const int down_in = static_cast<int>(down_quant.ne0);
    const int down_out = static_cast<int>(down_quant.ne1);

    if (residual_desc.dim0 != rows || residual_desc.dim1 != hidden)
    {
        set_last_error("fused_ffn_swiglu: residual shape mismatch.");
        return 0;
    }
    if (norm_weight_count != hidden)
    {
        set_last_error("fused_ffn_swiglu: norm_weight_count != hidden.");
        return 0;
    }
    if (gate_up_quant.ne0 != hidden)
    {
        set_last_error("fused_ffn_swiglu: gate_up.ne0 != hidden.");
        return 0;
    }
    if (gate_up_out != 2 * half_dim)
    {
        set_last_error("fused_ffn_swiglu: gate_up.ne1 != 2*half_dim.");
        return 0;
    }
    if (down_in != half_dim || down_out != hidden)
    {
        set_last_error("fused_ffn_swiglu: down weight shape mismatch.");
        return 0;
    }

    const std::size_t ctx_size = 4 * 1024 * 1024;
    PooledContextHandle context;
    if (!context.init(ctx_size))
    {
        set_last_error("fused_ffn_swiglu: failed to create ggml context.");
        return 0;
    }

    std::vector<BufferHandle> host_ptr_buffers;
    bool use_zero_copy = can_map_standard_view(input_desc) && can_map_standard_view(residual_desc);

    TensorBinding residual_binding;
    TensorBinding input_binding;
    std::vector<float> packed_input;

    if (use_zero_copy)
    {
        ggml_backend_buffer_t res_buf = nullptr;
        ggml_backend_buffer_t inp_buf = nullptr;
        const bool res_ok = create_binding_from_host_ptr_2d(context.value, g_backend, residual_desc, residual_binding, res_buf);
        const bool inp_ok = res_ok && create_binding_from_host_ptr_2d(context.value, g_backend, input_desc, input_binding, inp_buf);

        if (res_ok && inp_ok)
        {
            host_ptr_buffers.emplace_back(res_buf);
            host_ptr_buffers.emplace_back(inp_buf);
        }
        else
        {
            if (inp_buf != nullptr) ggml_backend_buffer_free(inp_buf);
            if (res_buf != nullptr) ggml_backend_buffer_free(res_buf);
            use_zero_copy = false;
            residual_binding = create_standard_binding(context.value, residual_desc);
            input_binding = can_map_standard_view(input_desc)
                ? create_standard_binding(context.value, input_desc)
                : create_packed_standard_binding(context.value, input_desc, packed_input);
        }
    }
    else
    {
        residual_binding = create_standard_binding(context.value, residual_desc);
        input_binding = can_map_standard_view(input_desc)
            ? create_standard_binding(context.value, input_desc)
            : create_packed_standard_binding(context.value, input_desc, packed_input);
    }

    ggml_tensor* norm_w_tensor = ggml_new_tensor_1d(context.value, GGML_TYPE_F32, norm_weight_count);

    ggml_type gate_up_type = static_cast<ggml_type>(gate_up_quant.ggml_type);
    ggml_tensor* gate_up_tensor = ggml_new_tensor_2d(context.value, gate_up_type, gate_up_quant.ne0, gate_up_quant.ne1);
    TensorBinding gate_up_binding_w = { gate_up_tensor, gate_up_tensor, static_cast<std::size_t>(gate_up_quant.raw_bytes) };

    ggml_type down_type = static_cast<ggml_type>(down_quant.ggml_type);
    ggml_tensor* down_tensor = ggml_new_tensor_2d(context.value, down_type, down_quant.ne0, down_quant.ne1);
    TensorBinding down_binding_w = { down_tensor, down_tensor, static_cast<std::size_t>(down_quant.raw_bytes) };

    if (residual_binding.storage == nullptr || input_binding.storage == nullptr ||
        norm_w_tensor == nullptr || gate_up_tensor == nullptr || down_tensor == nullptr)
    {
        set_last_error("fused_ffn_swiglu: failed to allocate ggml tensors.");
        return 0;
    }

    auto try_cache_quant = [](ggml_tensor* t, const QuantizedWeightDesc& q, bool& bound, bool& needs_upload) {
        bound = false;
        needs_upload = false;
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev == nullptr || q.raw_bytes < 4096)
            return;
        ggml_backend_buffer_t buf = nullptr;
        void* addr = nullptr;
        if (try_get_cacheable_tensor_buffer(g_backend, dev, t,
                q.data, static_cast<std::size_t>(q.raw_bytes),
                buf, addr, needs_upload))
        {
            ggml_status st = ggml_backend_tensor_alloc(buf, t, addr);
            bound = (st == GGML_STATUS_SUCCESS);
            if (!bound) invalidate_cached_buffer(q.data);
        }
    };

    bool gate_up_bound = false, gate_up_needs_upload = false;
    try_cache_quant(gate_up_tensor, gate_up_quant, gate_up_bound, gate_up_needs_upload);

    bool down_bound = false, down_needs_upload = false;
    try_cache_quant(down_tensor, down_quant, down_bound, down_needs_upload);

    // Norm weight cache.
    bool norm_bound = false, norm_needs_upload = false;
    std::size_t norm_bytes = static_cast<std::size_t>(norm_weight_count) * sizeof(float);
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev != nullptr && norm_bytes >= 4096)
        {
            ggml_backend_buffer_t buf = nullptr;
            void* addr = nullptr;
            if (try_get_cacheable_tensor_buffer(g_backend, dev, norm_w_tensor,
                    norm_weight_data, norm_bytes,
                    buf, addr, norm_needs_upload))
            {
                ggml_status st = ggml_backend_tensor_alloc(buf, norm_w_tensor, addr);
                norm_bound = (st == GGML_STATUS_SUCCESS);
                if (!norm_bound) invalidate_cached_buffer(norm_weight_data);
            }
        }
    }

    // Build graph.
    ggml_tensor* contiguous_input = ggml_cont(context.value, input_binding.tensor);
    ggml_tensor* contiguous_residual = ggml_cont(context.value, residual_binding.tensor);

    ggml_tensor* normed = ggml_rms_norm(context.value, contiguous_input, eps);
    ggml_tensor* scaled = ggml_mul(context.value, normed, norm_w_tensor);

    ggml_tensor* scaled_2d = (rows == 1)
        ? ggml_reshape_2d(context.value, scaled, hidden, 1)
        : scaled;

    // gate_up = scaled @ gate_up_W^T -> ggml semantics: ne0=gate_up_out, ne1=rows
    ggml_tensor* gate_up_mm = tsg::weight_mul_mat(context.value, gate_up_binding_w.tensor, scaled_2d, gate_up_quant.data);

    const std::size_t gu_row_bytes = static_cast<std::size_t>(gate_up_out) * sizeof(float);
    const std::size_t half_bytes = static_cast<std::size_t>(half_dim) * sizeof(float);

    ggml_tensor* gate_view = ggml_view_2d(context.value, gate_up_mm,
        half_dim, rows, gu_row_bytes, 0);
    ggml_tensor* up_view = ggml_view_2d(context.value, gate_up_mm,
        half_dim, rows, gu_row_bytes, half_bytes);

    // silu(gate) * up in ONE node straight off the strided halves. The GLU op
    // only needs ggml_is_contiguous_1 (rows contiguous, arbitrary row stride),
    // which a [half_dim, rows] view of the packed gate_up output satisfies on
    // every backend (CPU ops.cpp, ggml-cuda/unary.cu, ggml-metal, ggml-vulkan
    // all read src->nb[1]). The previous cont/cont/silu/mul chain materialized
    // FOUR extra [rows, half_dim] F32 tensors -- at 1073 rows x 17408 that is
    // 285 MiB of activations and 3 extra kernel launches per layer.
    ggml_tensor* swiglu = ggml_swiglu_split(context.value, gate_view, up_view);

    ggml_tensor* swiglu_2d = (rows == 1)
        ? ggml_reshape_2d(context.value, swiglu, half_dim, 1)
        : swiglu;

    // The SwiGLU is not normalized: tsg::half_safe_rows where products of several rows read F16 operands (tsg::half_operand_rows).
    ggml_tensor* down_rows = swiglu_2d;
    ggml_tensor* down_rms = nullptr;
    if (tsg::half_operand_rows(rows)) std::tie(down_rows, down_rms) = tsg::half_safe_rows(context.value, swiglu_2d);
    ggml_tensor* down_mm = tsg::weight_mul_mat(context.value, down_binding_w.tensor, down_rows, down_quant.data);
    if (down_rms != nullptr) down_mm = ggml_mul(context.value, down_mm, down_rms);

    ggml_tensor* down_flat = ggml_reshape_1d(context.value, down_mm, static_cast<int64_t>(rows) * hidden);
    ggml_tensor* res_flat = ggml_reshape_1d(context.value, contiguous_residual, static_cast<int64_t>(rows) * hidden);
    ggml_tensor* added = ggml_add(context.value, res_flat, down_flat);

    ggml_tensor* output_tensor = ggml_cpy(context.value, added, residual_binding.tensor);
    if (output_tensor == nullptr)
    {
        set_last_error("fused_ffn_swiglu: failed to create output cpy node.");
        return 0;
    }

    ggml_set_output(output_tensor);
    // The residual base is both a graph input (its cont feeds the add) and the
    // destination of the terminal cpy. Marking it OUTPUT keeps ggml_gallocr from
    // recycling its memory for a later intermediate (ggml-alloc.c
    // ggml_gallocr_free_node skips OUTPUT tensors) and from picking it as an
    // in-place target.
    ggml_set_output(residual_binding.storage);

    ggml_cgraph* graph = ggml_new_graph(context.value);
    if (graph == nullptr)
    {
        set_last_error("fused_ffn_swiglu: failed to create graph.");
        return 0;
    }
    ggml_build_forward_expand(graph, output_tensor);

    // Allocate the activations out of the persistent, liveness-planning gallocr
    // instead of one fresh device buffer per call. ggml_backend_alloc_ctx_tensors
    // has no notion of liveness: it sums EVERY tensor in the context, so a
    // 1073-row FFN asked for 595 MiB in a single cudaMalloc, per layer, per
    // forward -- both the OOM in the multimodal prefill and a per-layer
    // alloc/free that fragments VRAM and stalls the driver. gallocr reuses one
    // grown-once buffer across every call and only holds the live set (~2.4x
    // less here). TP build mode parks the graph for deferred execution, so it
    // keeps its own buffer -- a shared allocator would be re-planned out from
    // under the parked graph.
    BufferHandle buffer(nullptr);
    if (tp_mode || !alloc_graph_reuse_gallocr(graph))
    {
        buffer.value = ggml_backend_alloc_ctx_tensors(context.value, g_backend);
        if (buffer.value == nullptr)
        {
            if (alloc_failed_out != nullptr)
                *alloc_failed_out = 1;
            set_last_error("fused_ffn_swiglu: failed to allocate backend buffer.");
            return 0;
        }
    }

    // Drain the previous call's GPU work before overwriting the shared buffer
    // (no-op on the eager-sync path and on the per-call fallback).
    host_read_barrier();

    if (!use_zero_copy)
    {
        upload_binding(residual_binding, residual_desc.data, residual_binding.raw_bytes);
        if (packed_input.empty())
            upload_binding(input_binding, input_desc.data, input_binding.raw_bytes);
        else
            upload_binding(input_binding, packed_input.data(), input_binding.raw_bytes);
    }

    if (!gate_up_bound || gate_up_needs_upload)
        upload_binding(gate_up_binding_w, gate_up_quant.data, gate_up_binding_w.raw_bytes);
    if (!down_bound || down_needs_upload)
        upload_binding(down_binding_w, down_quant.data, down_binding_w.raw_bytes);
    if (!norm_bound || norm_needs_upload)
    {
        TensorBinding tmp = { norm_w_tensor, norm_w_tensor, norm_bytes };
        upload_binding(tmp, norm_weight_data, norm_bytes);
    }

    if (tp_mode)
    {
        auto& pending = g_ffn_tp[tsg::g_active_rank];
        pending.plan.clear();
        pending.plan.graph = graph;
        pending.plan.ar_tensor.push_back(down_mm);
        if (!tp_plan_segments(pending.plan, pending.plan.ar_tensor))
        {
            pending.reset();
            return 0;
        }
        // Zero-copy bindings write the result straight into the caller's host
        // memory; otherwise the driver copies it back after the last segment.
        if (!use_zero_copy)
        {
            pending.plan.out_tensor = residual_binding.storage;
            pending.plan.out_host = residual_desc.data;
            pending.plan.out_bytes = residual_binding.raw_bytes;
        }
        pending.context = std::move(context);
        pending.buffer = std::move(buffer);
        pending.host_ptr_buffers = std::move(host_ptr_buffers);
        pending.packed_input = std::move(packed_input);
        *tp_plan_out = &pending.plan;
        clear_last_error();
        return 1;
    }

    ggml_status status = tsg::compute_graph(g_backend, graph);
    if (status != GGML_STATUS_SUCCESS)
    {
        set_last_error("fused_ffn_swiglu: graph execution failed.");
        return 0;
    }
    finalize_compute(use_zero_copy, residual_binding.storage, residual_desc.data, residual_binding.raw_bytes);
    // Drain the queued async download before the per-call fallback buffer frees
    // (no-op on the reuse-gallocr path, where buffer.value == nullptr).
    if (buffer.value != nullptr) host_read_barrier();

    clear_last_error();
    return 1;
}

// Row-slabbed driver for the fused SwiGLU FFN. Every row is independent, so a
// prompt whose single-shot activation set would exceed the graph budget (or
// whose allocation fails outright on a loaded GPU) is walked in slabs instead of
// failing the turn. TP build mode parks one graph per call and is never slabbed.
int fused_ffn_swiglu_quant_f32_impl(
    const TensorView2DDesc& residual_desc,
    const TensorView2DDesc& input_desc,
    void* norm_weight_data,
    int norm_weight_count,
    float eps,
    const QuantizedWeightDesc& gate_up_quant,
    const QuantizedWeightDesc& down_quant,
    int half_dim,
    int tp_degree,
    void** tp_plan_out)
{
    // Plan mode needs BOTH a place to put the plan and a group that actually
        // spans ranks. The degree alone is not enough: one local rank per node is
        // a legitimate distributed shape. Nor is the pointer alone - this entry is
        // marshalled as `out IntPtr`, so C# hands it a non-null slot on EVERY call,
        // including a plain single-GPU decode. Gating on the pointer by itself put
        // that decode into plan mode: the graph was built, never executed, and the
        // caller read an untouched logits buffer - fluent-looking <pad> spam at
        // thousands of tokens/sec because no compute had happened at all.
        const bool tp_mode = tp_plan_out != nullptr &&
            (tp_degree > 1 || tsg::tp_global_degree(tp_degree) > 1);
    const int rows = input_desc.dim0;
    if (tp_mode || rows <= 1 || half_dim <= 0 || input_desc.dim1 <= 0)
    {
        return fused_ffn_swiglu_quant_f32_slab(residual_desc, input_desc, norm_weight_data,
            norm_weight_count, eps, gate_up_quant, down_quant, half_dim, tp_degree, tp_plan_out, nullptr);
    }

    // Live activation set per row under gallocr: the residual base and its cont
    // stay live across the whole graph, the norm chain reuses one hidden-sized
    // slot, and the peak adds gate_up (2*half) + swiglu (half). Budget against
    // that rather than the un-reused sum so a comfortably-fitting prompt is
    // still done in one dispatch.
    const std::size_t bytes_per_row = sizeof(float) * (
        3ull * static_cast<std::size_t>(input_desc.dim1) +
        3ull * static_cast<std::size_t>(half_dim));

    int slab = ffn_rows_per_slab(rows, bytes_per_row);
    int start = 0;
    while (start < rows)
    {
        const int count = std::min(slab, rows - start);
        int alloc_failed = 0;
        if (fused_ffn_swiglu_quant_f32_slab(
                slice_rows_2d(residual_desc, start, count),
                slice_rows_2d(input_desc, start, count),
                norm_weight_data, norm_weight_count, eps,
                gate_up_quant, down_quant, half_dim, 1, nullptr, &alloc_failed) != 0)
        {
            start += count;
            continue;
        }
        // Only an ALLOCATION failure is retryable: the slab died before its
        // graph ran, so its rows of `residual` are untouched and narrowing is
        // exact. A compute failure may have partially written them, and
        // re-running would add the FFN output twice -- fail the call instead.
        if (alloc_failed == 0 || slab <= 1)
            return 0;
        slab = std::max(1, slab / 2);
    }
    clear_last_error();
    return 1;
}

// Release every rank's parked tensor-parallel FFN graph.
TSG_EXPORT void TSGgml_ReleaseFusedFfnTpGraphs()
{
    for (int r = 0; r < tsg::TSG_MAX_DEVICES; ++r)
    {
        if (g_ffn_tp[r].plan.graph == nullptr && g_ffn_tp[r].context.value == nullptr)
            continue;
        tsg::ScopedRank rank(r);
        g_ffn_tp[r].reset();
    }
}

// ============================================================================
// Fused dense FFN PROJECTION (no residual fold). Writes the FFN output to a
// separate tensor so callers that apply a post-activation norm before the
// residual add (e.g. Gemma 4's post_ffw_norm) can run it on the small output:
//
//   output = down_W^T @ ( act(gate_part) * up_part ),
//     [gate_part | up_part] = gate_up_W^T @ rms_norm(input, normW, eps)
//   act = (act_type == 1) ? gelu(tanh approx) : silu
//
// Like fused_ffn_swiglu_quant_f32_impl this keeps the large [rows, 2*half_dim]
// gate_up intermediate resident on the device (the dominant prefill cost on the
// GGML CUDA backend), but returns the projection instead of folding it into a
// residual. rms_norm uses the same loaded weight as Ops.RMSNorm, so the result
// is identical to the unfused norm+gate_up+act+down chain for any model whose
// norm-weight convention is already baked into the stored weight (Gemma 4
// included).
// ============================================================================
int fused_ffn_act_project_quant_f32_impl(
    const TensorView2DDesc& output_desc,
    const TensorView2DDesc& input_desc,
    void* norm_weight_data,
    int norm_weight_count,
    float eps,
    const QuantizedWeightDesc& gate_up_quant,
    const QuantizedWeightDesc& down_quant,
    int half_dim,
    int act_type)
{
    if (!ensure_backend())
        return 0;

    if (!validate_desc(output_desc, "output") || !validate_desc(input_desc, "input"))
        return 0;

    if (norm_weight_data == nullptr || norm_weight_count <= 0)
    {
        set_last_error("fused_ffn_act: invalid norm weight.");
        return 0;
    }
    if (gate_up_quant.data == nullptr || gate_up_quant.ne0 <= 0 || gate_up_quant.ne1 <= 0 || gate_up_quant.raw_bytes <= 0)
    {
        set_last_error("fused_ffn_act: invalid gate_up weight descriptor.");
        return 0;
    }
    if (down_quant.data == nullptr || down_quant.ne0 <= 0 || down_quant.ne1 <= 0 || down_quant.raw_bytes <= 0)
    {
        set_last_error("fused_ffn_act: invalid down weight descriptor.");
        return 0;
    }

    const int rows = input_desc.dim0;
    const int hidden = input_desc.dim1;
    const int gate_up_out = static_cast<int>(gate_up_quant.ne1);
    const int down_in = static_cast<int>(down_quant.ne0);
    const int down_out = static_cast<int>(down_quant.ne1);

    if (output_desc.dim0 != rows || output_desc.dim1 != hidden)
    {
        set_last_error("fused_ffn_act: output shape mismatch.");
        return 0;
    }
    if (norm_weight_count != hidden)
    {
        set_last_error("fused_ffn_act: norm_weight_count != hidden.");
        return 0;
    }
    if (gate_up_quant.ne0 != hidden)
    {
        set_last_error("fused_ffn_act: gate_up.ne0 != hidden.");
        return 0;
    }
    if (gate_up_out != 2 * half_dim)
    {
        set_last_error("fused_ffn_act: gate_up.ne1 != 2*half_dim.");
        return 0;
    }
    if (down_in != half_dim || down_out != hidden)
    {
        set_last_error("fused_ffn_act: down weight shape mismatch.");
        return 0;
    }

    const std::size_t ctx_size = 4 * 1024 * 1024;
    PooledContextHandle context;
    if (!context.init(ctx_size))
    {
        set_last_error("fused_ffn_act: failed to create ggml context.");
        return 0;
    }

    std::vector<BufferHandle> host_ptr_buffers;
    bool use_zero_copy = can_map_standard_view(input_desc) && can_map_standard_view(output_desc);

    TensorBinding output_binding;
    TensorBinding input_binding;
    std::vector<float> packed_input;

    if (use_zero_copy)
    {
        ggml_backend_buffer_t out_buf = nullptr;
        ggml_backend_buffer_t inp_buf = nullptr;
        const bool out_ok = create_binding_from_host_ptr_2d(context.value, g_backend, output_desc, output_binding, out_buf);
        const bool inp_ok = out_ok && create_binding_from_host_ptr_2d(context.value, g_backend, input_desc, input_binding, inp_buf);

        if (out_ok && inp_ok)
        {
            host_ptr_buffers.emplace_back(out_buf);
            host_ptr_buffers.emplace_back(inp_buf);
        }
        else
        {
            if (inp_buf != nullptr) ggml_backend_buffer_free(inp_buf);
            if (out_buf != nullptr) ggml_backend_buffer_free(out_buf);
            use_zero_copy = false;
            output_binding = create_standard_binding(context.value, output_desc);
            input_binding = can_map_standard_view(input_desc)
                ? create_standard_binding(context.value, input_desc)
                : create_packed_standard_binding(context.value, input_desc, packed_input);
        }
    }
    else
    {
        output_binding = create_standard_binding(context.value, output_desc);
        input_binding = can_map_standard_view(input_desc)
            ? create_standard_binding(context.value, input_desc)
            : create_packed_standard_binding(context.value, input_desc, packed_input);
    }

    ggml_tensor* norm_w_tensor = ggml_new_tensor_1d(context.value, GGML_TYPE_F32, norm_weight_count);

    ggml_type gate_up_type = static_cast<ggml_type>(gate_up_quant.ggml_type);
    ggml_tensor* gate_up_tensor = ggml_new_tensor_2d(context.value, gate_up_type, gate_up_quant.ne0, gate_up_quant.ne1);
    TensorBinding gate_up_binding_w = { gate_up_tensor, gate_up_tensor, static_cast<std::size_t>(gate_up_quant.raw_bytes) };

    ggml_type down_type = static_cast<ggml_type>(down_quant.ggml_type);
    ggml_tensor* down_tensor = ggml_new_tensor_2d(context.value, down_type, down_quant.ne0, down_quant.ne1);
    TensorBinding down_binding_w = { down_tensor, down_tensor, static_cast<std::size_t>(down_quant.raw_bytes) };

    if (output_binding.storage == nullptr || input_binding.storage == nullptr ||
        norm_w_tensor == nullptr || gate_up_tensor == nullptr || down_tensor == nullptr)
    {
        set_last_error("fused_ffn_act: failed to allocate ggml tensors.");
        return 0;
    }

    auto try_cache_quant = [](ggml_tensor* t, const QuantizedWeightDesc& q, bool& bound, bool& needs_upload) {
        bound = false;
        needs_upload = false;
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev == nullptr || q.raw_bytes < 4096)
            return;
        ggml_backend_buffer_t buf = nullptr;
        void* addr = nullptr;
        if (try_get_cacheable_tensor_buffer(g_backend, dev, t,
                q.data, static_cast<std::size_t>(q.raw_bytes),
                buf, addr, needs_upload))
        {
            ggml_status st = ggml_backend_tensor_alloc(buf, t, addr);
            bound = (st == GGML_STATUS_SUCCESS);
            if (!bound) invalidate_cached_buffer(q.data);
        }
    };

    bool gate_up_bound = false, gate_up_needs_upload = false;
    try_cache_quant(gate_up_tensor, gate_up_quant, gate_up_bound, gate_up_needs_upload);

    bool down_bound = false, down_needs_upload = false;
    try_cache_quant(down_tensor, down_quant, down_bound, down_needs_upload);

    bool norm_bound = false, norm_needs_upload = false;
    std::size_t norm_bytes = static_cast<std::size_t>(norm_weight_count) * sizeof(float);
    {
        ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
        if (dev != nullptr && norm_bytes >= 4096)
        {
            ggml_backend_buffer_t buf = nullptr;
            void* addr = nullptr;
            if (try_get_cacheable_tensor_buffer(g_backend, dev, norm_w_tensor,
                    norm_weight_data, norm_bytes,
                    buf, addr, norm_needs_upload))
            {
                ggml_status st = ggml_backend_tensor_alloc(buf, norm_w_tensor, addr);
                norm_bound = (st == GGML_STATUS_SUCCESS);
                if (!norm_bound) invalidate_cached_buffer(norm_weight_data);
            }
        }
    }

    // Build graph: rms_norm -> mul(gamma) -> gate_up matmul -> act*up -> down matmul -> cpy(output).
    ggml_tensor* contiguous_input = ggml_cont(context.value, input_binding.tensor);
    ggml_tensor* normed = ggml_rms_norm(context.value, contiguous_input, eps);
    ggml_tensor* scaled = ggml_mul(context.value, normed, norm_w_tensor);

    ggml_tensor* scaled_2d = (rows == 1)
        ? ggml_reshape_2d(context.value, scaled, hidden, 1)
        : scaled;

    ggml_tensor* gate_up_mm = tsg::weight_mul_mat(context.value, gate_up_binding_w.tensor, scaled_2d, gate_up_quant.data);

    const std::size_t gu_row_bytes = static_cast<std::size_t>(gate_up_out) * sizeof(float);
    const std::size_t half_bytes = static_cast<std::size_t>(half_dim) * sizeof(float);

    ggml_tensor* gate_view = ggml_view_2d(context.value, gate_up_mm, half_dim, rows, gu_row_bytes, 0);
    ggml_tensor* up_view = ggml_view_2d(context.value, gate_up_mm, half_dim, rows, gu_row_bytes, half_bytes);

    // act(gate) * up as one GLU node off the strided halves (see the note in
    // fused_ffn_swiglu_quant_f32_slab): three fewer [rows, half_dim] F32
    // intermediates and three fewer kernel launches.
    ggml_tensor* glu = (act_type == 1)
        ? ggml_geglu_split(context.value, gate_view, up_view)
        : ggml_swiglu_split(context.value, gate_view, up_view);

    ggml_tensor* glu_2d = (rows == 1)
        ? ggml_reshape_2d(context.value, glu, half_dim, 1)
        : glu;

    // The GLU is not normalized: tsg::half_safe_rows where products of several rows read F16 operands (tsg::half_operand_rows).
    ggml_tensor* down_rows = glu_2d;
    ggml_tensor* down_rms = nullptr;
    if (tsg::half_operand_rows(rows)) std::tie(down_rows, down_rms) = tsg::half_safe_rows(context.value, glu_2d);
    ggml_tensor* down_mm = tsg::weight_mul_mat(context.value, down_binding_w.tensor, down_rows, down_quant.data);
    if (down_rms != nullptr) down_mm = ggml_mul(context.value, down_mm, down_rms);

    ggml_tensor* down_flat = ggml_reshape_1d(context.value, down_mm, static_cast<int64_t>(rows) * hidden);
    ggml_tensor* output_node = ggml_cpy(context.value, down_flat, output_binding.tensor);
    if (output_node == nullptr)
    {
        set_last_error("fused_ffn_act: failed to create output cpy node.");
        return 0;
    }
    ggml_set_output(output_node);
    // The output base is written by the terminal cpy and read back afterwards;
    // keep gallocr from recycling it (see fused_ffn_swiglu_quant_f32_slab).
    ggml_set_output(output_binding.storage);

    ggml_cgraph* graph = ggml_new_graph(context.value);
    if (graph == nullptr)
    {
        set_last_error("fused_ffn_act: failed to create graph.");
        return 0;
    }
    ggml_build_forward_expand(graph, output_node);

    // Persistent, liveness-planning allocator instead of a fresh per-call device
    // buffer (see fused_ffn_swiglu_quant_f32_slab).
    BufferHandle buffer(nullptr);
    if (!alloc_graph_reuse_gallocr(graph))
    {
        buffer.value = ggml_backend_alloc_ctx_tensors(context.value, g_backend);
        if (buffer.value == nullptr)
        {
            set_last_error("fused_ffn_act: failed to allocate backend buffer.");
            return 0;
        }
    }

    host_read_barrier();

    // Output is write-only; never upload it. Upload input + weights as needed.
    if (!use_zero_copy)
    {
        if (packed_input.empty())
            upload_binding(input_binding, input_desc.data, input_binding.raw_bytes);
        else
            upload_binding(input_binding, packed_input.data(), input_binding.raw_bytes);
    }
    if (!gate_up_bound || gate_up_needs_upload)
        upload_binding(gate_up_binding_w, gate_up_quant.data, gate_up_binding_w.raw_bytes);
    if (!down_bound || down_needs_upload)
        upload_binding(down_binding_w, down_quant.data, down_binding_w.raw_bytes);
    if (!norm_bound || norm_needs_upload)
    {
        TensorBinding tmp = { norm_w_tensor, norm_w_tensor, norm_bytes };
        upload_binding(tmp, norm_weight_data, norm_bytes);
    }

    ggml_status status = tsg::compute_graph(g_backend, graph);
    if (status != GGML_STATUS_SUCCESS)
    {
        set_last_error("fused_ffn_act: graph execution failed.");
        return 0;
    }
    finalize_compute(use_zero_copy, output_binding.storage, output_desc.data, output_binding.raw_bytes);
    if (buffer.value != nullptr) host_read_barrier();

    clear_last_error();
    return 1;
}

// ============================================================================
// Shared vision-block subgraph builders.
//
// These build the attention / MLP residual subgraph INTO an existing ggml
// context (no compute, no buffer alloc) and return the new residual-stream
// tensor (2D, [hidden, rows] in ggml layout). The whole-encoder graph of MiniMax M3's
// Qwen-style ViT (fused_vision_encoder_f32_impl) builds its blocks from these.
// ============================================================================

// ----------------------------------------------------------------------------
// Vision-encoder attention: flash on CPU/Metal, explicit F32 SDPA on CUDA and
// Vulkan.
//
// The vision head_dim (72; hidden 1152 / 16 heads for both the Qwen3-VL and
// SigLIP towers) is excluded from every ggml-cuda tensor-core and vec
// flash-attention kernel, so ggml_flash_attn_ext lands on the generic tile
// kernel, which on fast-fp16 NVIDIA GPUs accumulates in F16 and ignores
// GGML_PREC_F32. Over a 4000+ patch bidirectional attention row that loses
// enough precision to visibly corrupt a subset of tokens (measured on the
// Qwen3.5 27-block encoder: per-token cosine vs the CPU backend down to 0.81
// on the worst rows, and the corrupted embeddings derail the language model
// entirely). Padding the KV length to FATTN_KQ_STRIDE and masking, i.e. the
// exact llama.cpp calling convention, reproduces the same bits, so this is
// kernel numerics, not a tail/oob bug.
//
// On CUDA/Vulkan the attention is therefore built as explicit
// mul_mat(F32-prec) + soft_max + mul_mat, with the query axis chunked so the
// [kv, chunk, heads] score tensor stays bounded (~256 MB) instead of the full
// O(patches^2) blow-up that motivated flash here in the first place. The CPU
// and Metal flash kernels compute in F32 and match the reference, so they
// keep the (faster, memory-free) flash path.
//
// Layouts: q_perm/k_perm are [head_dim, rows, heads] permuted views, v_3d is
// [head_dim, heads, rows]. Returns a [head_dim, heads, rows] node, the same
// logical shape ggml_flash_attn_ext produces, so callers cont+reshape
// identically on either path.
// ----------------------------------------------------------------------------
ggml_tensor* build_vision_attention(
    ggml_context* ctx,
    ggml_tensor* q_perm, ggml_tensor* k_perm, ggml_tensor* v_3d,
    int rows, int num_heads, int head_dim, float attn_scale)
{
    if (g_backend_type != BACKEND_TYPE_CUDA && g_backend_type != BACKEND_TYPE_VULKAN)
    {
        ggml_tensor* v_perm = ggml_permute(ctx, v_3d, 0, 2, 1, 3); // [hd, rows, heads]
        return flash_attn_ext_guarded(ctx, "vision attention", q_perm, k_perm, v_perm, nullptr,
            attn_scale, 0.0f, 0.0f, nullptr, GGML_PREC_F32);
    }

    ggml_tensor* q_cont = ggml_cont(ctx, q_perm); // [hd, rows, heads]
    ggml_tensor* k_cont = ggml_cont(ctx, k_perm); // [hd, rows, heads]
    // V transposed for the probs matmul: [rows, hd, heads].
    ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, v_3d, 1, 2, 0, 3));

    // Bound the [rows, chunk, heads] F32 score tensor to ~256 MB per chunk.
    // TS_VISION_ATTN_BUDGET_MB overrides for A/B debugging (e.g. huge = single chunk).
    static const int64_t score_budget_mb = []{
        const char* e = std::getenv("TS_VISION_ATTN_BUDGET_MB");
        return e != nullptr ? std::atoll(e) : 256ll; }();
    const int64_t score_budget_bytes = score_budget_mb * 1024 * 1024;
    int64_t chunk = score_budget_bytes /
        (static_cast<int64_t>(rows) * num_heads * static_cast<int64_t>(sizeof(float)));
    if (chunk < 256) chunk = 256;
    if (chunk > rows) chunk = rows;

    // Write each query tile into one output allocation, in graph order. Chained
    // concatenation copied every preceding tile again at each step and held
    // those growing outputs live alongside attention scratch. The writes have
    // the same F32 results and retain the dependency chain required for gallocr
    // to reuse the score buffer between tiles.
    const bool ordered_writes = g_backend_type == BACKEND_TYPE_CUDA;
    ggml_tensor* out = ordered_writes
        ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, rows, num_heads) : nullptr;
    for (int64_t start = 0; start < rows; start += chunk)
    {
        const int64_t len = std::min<int64_t>(chunk, rows - start);
        ggml_tensor* q_c = (len == rows)
            ? q_cont
            : ggml_view_3d(ctx, q_cont, head_dim, len, num_heads,
                q_cont->nb[1], q_cont->nb[2], static_cast<std::size_t>(start) * q_cont->nb[1]);
        // Materialize the chunk view before the matmul. ggml-vulkan feeds a
        // non-contiguous F32 src1 through its internal F16 conversion path,
        // which mangles this offset view (ne1 < nb2/nb1) — the encoder output
        // turns into scrambled patches ("glitchy pixels" descriptions) on any
        // image large enough to need more than one chunk. An explicit cont
        // goes through the (correct) CPY op instead, is numerically identical
        // on every backend, and costs a few MB of scratch per chunk.
        if (len != rows)
            q_c = ggml_cont(ctx, q_c);

        ggml_tensor* scores = tsg_mul_mat(ctx, k_cont, q_c); // [rows(kv), len, heads]
        ggml_prec_set_acc(scores, GGML_PREC_F32);
        ggml_tensor* probs = ggml_soft_max_ext(ctx, scores, nullptr, attn_scale, 0.0f);
        ggml_tensor* out_c = tsg_mul_mat(ctx, vt, probs);    // [hd, len, heads]
        if (ordered_writes)
            out = ggml_set_inplace(ctx, out, out_c, out->nb[1], out->nb[2], out->nb[3],
                static_cast<std::size_t>(start) * out->nb[1]);
        else out = out == nullptr ? out_c : ggml_concat(ctx, out, out_c, 1);
    }

    return ggml_permute(ctx, out, 0, 2, 1, 3); // [hd, heads, rows]
}

// The residual stream as a block's input: graph intermediates are already contiguous, so only a
// leaf (the bound input, possibly host-mapped) or a strided view is copied.
static ggml_tensor* vision_block_input(ggml_context* ctx, ggml_tensor* cur)
{
    return cur->op == GGML_OP_NONE || !ggml_is_contiguous(cur) ? ggml_cont(ctx, cur) : cur;
}

// x + bias with the bias row broadcast by the add itself, the same sums without a materialized repeat.
static ggml_tensor* vision_add_bias(ggml_context* ctx, ggml_tensor* x, ggml_tensor* bias, int width)
{
    return ggml_add(ctx, x, ggml_reshape_2d(ctx, bias, width, 1));
}

// w x + bias (+ residual), F32 weights.
static ggml_tensor* vision_linear_bias(ggml_context* ctx, ggml_tensor* w, ggml_tensor* x, ggml_tensor* bias, int width,
    ggml_tensor* residual = nullptr)
{
    ggml_tensor* y = vision_add_bias(ctx, tsg_mul_mat(ctx, w, x), bias, width);
    return residual != nullptr ? ggml_add(ctx, residual, y) : y;
}

// LN + QKV(+bias) + split + NeoX RoPE from the cos/sin tables (rows x half_dim, block order) + attention +
// out(+bias) + residual.
static ggml_tensor* build_vision_attn_subgraph(
    ggml_context* ctx, ggml_tensor* cur,
    ggml_tensor* ln_w_t, ggml_tensor* ln_b_t, float eps,
    ggml_tensor* qkv_w_t, ggml_tensor* qkv_b_t,
    ggml_tensor* out_w_t, ggml_tensor* out_b_t,
    ggml_tensor* cos_t, ggml_tensor* sin_t,
    int rows, int hidden, int num_heads, int head_dim, int half_dim,
    float attn_scale)
{
    const int triple_hidden = 3 * hidden;
    ggml_tensor* inp = vision_block_input(ctx, cur);

    // LayerNorm
    ggml_tensor* normed = ggml_norm(ctx, inp, eps);
    ggml_tensor* ln_scaled = ggml_mul(ctx, normed, ln_w_t);
    ggml_tensor* ln_out = ggml_add(ctx, ln_scaled, ln_b_t);

    // QKV projection + bias
    ggml_tensor* ln_2d = (rows == 1) ? ggml_reshape_2d(ctx, ln_out, hidden, 1) : ln_out;
    ggml_tensor* qkv_biased = vision_linear_bias(ctx, qkv_w_t, ln_2d, qkv_b_t, triple_hidden);

    // Split Q, K, V
    std::size_t row_bytes = static_cast<std::size_t>(triple_hidden) * sizeof(float);
    std::size_t d_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    ggml_tensor* q_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv_biased, hidden, rows, row_bytes, 0));
    ggml_tensor* k_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv_biased, hidden, rows, row_bytes, d_bytes));
    ggml_tensor* v_raw = ggml_cont(ctx, ggml_view_2d(ctx, qkv_biased, hidden, rows, row_bytes, 2 * d_bytes));

    ggml_tensor* q_3d = ggml_reshape_3d(ctx, q_raw, head_dim, num_heads, rows);
    ggml_tensor* k_3d = ggml_reshape_3d(ctx, k_raw, head_dim, num_heads, rows);
    ggml_tensor* cos_3d = ggml_reshape_3d(ctx, cos_t, half_dim, 1, rows);
    ggml_tensor* sin_3d = ggml_reshape_3d(ctx, sin_t, half_dim, 1, rows);

    std::size_t head_row_bytes = static_cast<std::size_t>(head_dim) * sizeof(float);
    std::size_t half_bytes_local = static_cast<std::size_t>(half_dim) * sizeof(float);
    auto apply_rope = [&](ggml_tensor* x_3d) -> ggml_tensor* {
        ggml_tensor* x_lo = ggml_view_3d(ctx, x_3d, half_dim, num_heads, rows,
            head_row_bytes, head_row_bytes * num_heads, 0);
        ggml_tensor* x_hi = ggml_view_3d(ctx, x_3d, half_dim, num_heads, rows,
            head_row_bytes, head_row_bytes * num_heads, half_bytes_local);
        ggml_tensor* lo_c = ggml_cont(ctx, x_lo);
        ggml_tensor* hi_c = ggml_cont(ctx, x_hi);
        ggml_tensor* lo_cos = ggml_mul(ctx, lo_c, cos_3d);
        ggml_tensor* hi_sin = ggml_mul(ctx, hi_c, sin_3d);
        ggml_tensor* out_lo = ggml_sub(ctx, lo_cos, hi_sin);
        ggml_tensor* lo_sin = ggml_mul(ctx, lo_c, sin_3d);
        ggml_tensor* hi_cos = ggml_mul(ctx, hi_c, cos_3d);
        ggml_tensor* out_hi = ggml_add(ctx, lo_sin, hi_cos);
        return ggml_concat(ctx, out_lo, out_hi, 0);
    };

    ggml_tensor* q_roped = apply_rope(q_3d);
    ggml_tensor* k_roped = apply_rope(k_3d);
    ggml_tensor* v_3d = ggml_reshape_3d(ctx, v_raw, head_dim, num_heads, rows);

    ggml_tensor* q_perm = ggml_permute(ctx, q_roped, 0, 2, 1, 3);
    ggml_tensor* k_perm = ggml_permute(ctx, k_roped, 0, 2, 1, 3);

    ggml_tensor* attn_out = build_vision_attention(ctx, q_perm, k_perm, v_3d,
        rows, num_heads, head_dim, attn_scale);
    ggml_tensor* attn_flat = ggml_reshape_2d(ctx,
        ggml_is_contiguous(attn_out) ? attn_out : ggml_cont(ctx, attn_out), hidden, rows);

    // Residual add (2D [hidden, rows] — equivalent to the flattened add).
    return vision_linear_bias(ctx, out_w_t, attn_flat, out_b_t, hidden, inp);
}

// LN + up(+bias) + exact (erf) GELU + down(+bias) + residual.
static ggml_tensor* build_vision_mlp_subgraph(
    ggml_context* ctx, ggml_tensor* cur,
    ggml_tensor* ln_w_t, ggml_tensor* ln_b_t, float eps,
    ggml_tensor* up_w_t, ggml_tensor* up_b_t,
    ggml_tensor* down_w_t, ggml_tensor* down_b_t,
    int rows, int hidden, int dff)
{
    ggml_tensor* inp = vision_block_input(ctx, cur);

    ggml_tensor* normed = ggml_norm(ctx, inp, eps);
    ggml_tensor* scaled = ggml_mul(ctx, normed, ln_w_t);
    ggml_tensor* ln_out = ggml_add(ctx, scaled, ln_b_t);

    ggml_tensor* ln_2d = (rows == 1) ? ggml_reshape_2d(ctx, ln_out, hidden, 1) : ln_out;
    ggml_tensor* fc1_gelu = ggml_gelu_erf(ctx, vision_linear_bias(ctx, up_w_t, ln_2d, up_b_t, dff));

    ggml_tensor* fc1_2d = (rows == 1) ? ggml_reshape_2d(ctx, fc1_gelu, dff, 1) : fc1_gelu;
    return vision_linear_bias(ctx, down_w_t, fc1_2d, down_b_t, hidden, inp);
}

} // namespace

TSG_EXPORT int TSGgml_FusedFFNSwiGLUQuantF32(
    TensorView2DDesc residual,
    TensorView2DDesc input,
    void* norm_weight_data,
    int norm_weight_count,
    float eps,
    void* gate_up_data,
    int gate_up_ggml_type,
    std::int64_t gate_up_ne0,
    std::int64_t gate_up_ne1,
    std::int64_t gate_up_raw_bytes,
    void* down_data,
    int down_ggml_type,
    std::int64_t down_ne0,
    std::int64_t down_ne1,
    std::int64_t down_raw_bytes,
    int half_dim,
    // Tensor parallelism: with tp_degree > 1 the weights are this rank's shards
    // (gate_up column-parallel, down row-parallel) and the call returns a plan
    // cut at the down projection instead of running the graph.
    int tp_degree, void** tp_plan_out)
{
    try
    {
        QuantizedWeightDesc gate_up_quant;
        gate_up_quant.data = gate_up_data;
        gate_up_quant.ggml_type = gate_up_ggml_type;
        gate_up_quant.ne0 = gate_up_ne0;
        gate_up_quant.ne1 = gate_up_ne1;
        gate_up_quant.raw_bytes = gate_up_raw_bytes;

        QuantizedWeightDesc down_quant;
        down_quant.data = down_data;
        down_quant.ggml_type = down_ggml_type;
        down_quant.ne0 = down_ne0;
        down_quant.ne1 = down_ne1;
        down_quant.raw_bytes = down_raw_bytes;

        return fused_ffn_swiglu_quant_f32_impl(
            residual, input, norm_weight_data, norm_weight_count, eps,
            gate_up_quant, down_quant, half_dim, tp_degree, tp_plan_out);
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
    catch (...)
    {
        set_last_error("Unknown error in fused FFN swiGLU.");
        return 0;
    }
}

// Fused dense FFN projection (norm + gate_up + act*up + down) -> output, no
// residual fold. act_type: 0 = SiLU (SwiGLU), 1 = GELU tanh (GeGLU, Gemma 4).
TSG_EXPORT int TSGgml_FusedFFNActProjectQuantF32(
    TensorView2DDesc output,
    TensorView2DDesc input,
    void* norm_weight_data,
    int norm_weight_count,
    float eps,
    void* gate_up_data,
    int gate_up_ggml_type,
    std::int64_t gate_up_ne0,
    std::int64_t gate_up_ne1,
    std::int64_t gate_up_raw_bytes,
    void* down_data,
    int down_ggml_type,
    std::int64_t down_ne0,
    std::int64_t down_ne1,
    std::int64_t down_raw_bytes,
    int half_dim,
    int act_type)
{
    try
    {
        QuantizedWeightDesc gate_up_quant;
        gate_up_quant.data = gate_up_data;
        gate_up_quant.ggml_type = gate_up_ggml_type;
        gate_up_quant.ne0 = gate_up_ne0;
        gate_up_quant.ne1 = gate_up_ne1;
        gate_up_quant.raw_bytes = gate_up_raw_bytes;

        QuantizedWeightDesc down_quant;
        down_quant.data = down_data;
        down_quant.ggml_type = down_ggml_type;
        down_quant.ne0 = down_ne0;
        down_quant.ne1 = down_ne1;
        down_quant.raw_bytes = down_raw_bytes;

        return fused_ffn_act_project_quant_f32_impl(
            output, input, norm_weight_data, norm_weight_count, eps,
            gate_up_quant, down_quant, half_dim, act_type);
    }
    catch (const std::exception& ex)
    {
        set_last_error(ex.what());
        return 0;
    }
    catch (...)
    {
        set_last_error("Unknown error in fused FFN act-project.");
        return 0;
    }
}

// ============================================================================
// Whole vision encoder of MiniMax M3's Qwen-style ViT: ALL transformer blocks as ONE
// device graph, the residual kept device-resident (gallocr liveness-reuse bounds the
// activation peak) and ONE sync at the end. LayerNorm with bias, cos/sin-table NeoX
// RoPE, exact (erf) GELU MLP, F32 weights.
//
// Weight pointer arrays are block-major (index [b]); all blocks share identical
// shapes.
// ============================================================================
static int fused_vision_encoder_f32_impl(
    const TensorView2DDesc& hidden_desc,
    int block_count, float eps, float attn_scale,
    int num_patches, int num_heads, int head_dim, int half_dim,
    const float* cos_table, const float* sin_table,
    const float* const* ln1_w, const float* const* ln1_b,
    const float* const* qkv_w, const float* const* qkv_b,
    const float* const* out_w, const float* const* out_b,
    const float* const* ln2_w, const float* const* ln2_b,
    const float* const* up_w,  const float* const* up_b,
    const float* const* down_w, const float* const* down_b,
    int ln_dim,
    int qkv_ne0, int qkv_ne1, std::size_t qkv_bytes, int qkv_b_dim,
    int out_ne0, int out_ne1, std::size_t out_bytes, int out_b_dim,
    int up_ne0, int up_ne1, std::size_t up_bytes, int up_b_dim,
    int down_ne0, int down_ne1, std::size_t down_bytes, int down_b_dim)
{
    if (static_cast<std::int64_t>(hidden_desc.dim0) != num_patches || cos_table == nullptr || sin_table == nullptr)
    {
        set_last_error("vision_encoder: inconsistent patch count or missing rotary tables.");
        return 0;
    }
    if (!ensure_backend()) return 0;
    if (!validate_desc(hidden_desc, "hidden")) return 0;
    if (block_count <= 0 || block_count > 128) { set_last_error("vision_encoder: bad block_count"); return 0; }

    const int rows = hidden_desc.dim0;     // numPatches
    const int hidden = hidden_desc.dim1;   // hiddenSize
    const int dff = up_ne1;                // intermediate_size
    const std::size_t cos_sin_elems = static_cast<std::size_t>(num_patches) * half_dim;

    // ctx holds only tensor metadata (no_alloc) + the graph node array. ~block_count
    // blocks x ~42 nodes + ~12 weight leaves ≈ <1 MB even at 128 blocks; 32 MB is the
    // pool's max slot size.
    const std::size_t ctx_size = static_cast<std::size_t>(32) * 1024 * 1024;
    PooledContextHandle context;
    if (!context.init(ctx_size)) { set_last_error("vision_encoder: ctx init failed."); return 0; }
    ggml_context* ctx = context.value;

    // Residual-stream binding (zero-copy host-mapped when possible).
    std::vector<BufferHandle> host_ptr_buffers;
    bool use_zero_copy = can_map_standard_view(hidden_desc);
    TensorBinding hidden_binding;
    if (use_zero_copy)
    {
        ggml_backend_buffer_t buf = nullptr;
        if (!create_binding_from_host_ptr_2d(ctx, g_backend, hidden_desc, hidden_binding, buf))
        {
            use_zero_copy = false;
            hidden_binding = create_standard_binding(ctx, hidden_desc);
        }
        else
            host_ptr_buffers.emplace_back(buf);
    }
    else
        hidden_binding = create_standard_binding(ctx, hidden_desc);
    if (!hidden_binding.storage) { set_last_error("vision_encoder: hidden bind failed."); return 0; }

    // cos/sin tables: shared across all blocks. Uploaded after gallocr alloc, so mark as
    // inputs (gallocr never reuses input memory → upload stays valid).
    ggml_tensor* cos_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cos_sin_elems);
    ggml_tensor* sin_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cos_sin_elems);
    if (!cos_t || !sin_t) { set_last_error("vision_encoder: cos/sin alloc failed."); return 0; }
    ggml_set_input(cos_t);
    ggml_set_input(sin_t);

    ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
    struct HostBinding { ggml_tensor* tensor; const void* data; std::size_t bytes; };
    std::vector<HostBinding> upload_list;
    // Cache a weight device-resident (own buffer, persists across encodes); on a
    // cache miss bind it as a gallocr input leaf and upload after alloc.
    auto bind_w = [&](ggml_tensor* t, const void* data, std::size_t bytes) {
        if (t == nullptr || data == nullptr) return;
        if (bytes >= 4096 && dev != nullptr)
        {
            ggml_backend_buffer_t buf = nullptr; void* addr = nullptr; bool need = false;
            if (try_get_cacheable_tensor_buffer(g_backend, dev, t, const_cast<void*>(data), bytes, buf, addr, need))
            {
                if (ggml_backend_tensor_alloc(buf, t, addr) == GGML_STATUS_SUCCESS)
                {
                    // A later allocation failure must not publish an unfilled
                    // resident weight that the per-block fallback will reuse.
                    if (need) { host_read_barrier(); ggml_backend_tensor_set(t, resolve_upload_source(data), 0, bytes); }
                    return;
                }
                invalidate_cached_buffer(const_cast<void*>(data));
            }
        }
        ggml_set_input(t);
        upload_list.push_back({ t, data, bytes });
    };

    ggml_tensor* cur = hidden_binding.tensor;
    for (int b = 0; b < block_count; b++)
    {
        ggml_tensor* ln1w_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ln_dim);
        ggml_tensor* ln1b_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ln_dim);
        ggml_tensor* qkvw_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkv_ne0, qkv_ne1);
        ggml_tensor* qkvb_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, qkv_b_dim);
        ggml_tensor* outw_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, out_ne0, out_ne1);
        ggml_tensor* outb_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_b_dim);
        ggml_tensor* ln2w_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ln_dim);
        ggml_tensor* ln2b_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ln_dim);
        ggml_tensor* upw_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, up_ne0, up_ne1);
        ggml_tensor* upb_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, up_b_dim);
        ggml_tensor* downw_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, down_ne0, down_ne1);
        ggml_tensor* downb_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, down_b_dim);
        if (!ln1w_t || !qkvw_t || !outw_t || !ln2w_t || !upw_t || !downw_t)
        { set_last_error("vision_encoder: block tensor alloc failed."); return 0; }

        bind_w(ln1w_t, ln1_w[b], static_cast<std::size_t>(ln_dim) * sizeof(float));
        bind_w(ln1b_t, ln1_b[b], static_cast<std::size_t>(ln_dim) * sizeof(float));
        // A weight byte count other than the F32 extent would rebuild the cached copy.
        if (qkv_bytes != ggml_nbytes(qkvw_t) || out_bytes != ggml_nbytes(outw_t) ||
            up_bytes != ggml_nbytes(upw_t) || down_bytes != ggml_nbytes(downw_t))
        { set_last_error("vision_encoder: linear weight byte counts are not their F32 extents."); return 0; }
        bind_w(qkvw_t, qkv_w[b], qkv_bytes);
        bind_w(qkvb_t, qkv_b[b], static_cast<std::size_t>(qkv_b_dim) * sizeof(float));
        bind_w(outw_t, out_w[b], out_bytes);
        bind_w(outb_t, out_b[b], static_cast<std::size_t>(out_b_dim) * sizeof(float));
        bind_w(ln2w_t, ln2_w[b], static_cast<std::size_t>(ln_dim) * sizeof(float));
        bind_w(ln2b_t, ln2_b[b], static_cast<std::size_t>(ln_dim) * sizeof(float));
        bind_w(upw_t, up_w[b], up_bytes);
        bind_w(upb_t, up_b[b], static_cast<std::size_t>(up_b_dim) * sizeof(float));
        bind_w(downw_t, down_w[b], down_bytes);
        bind_w(downb_t, down_b[b], static_cast<std::size_t>(down_b_dim) * sizeof(float));

        cur = build_vision_attn_subgraph(ctx, cur, ln1w_t, ln1b_t, eps,
            qkvw_t, qkvb_t, outw_t, outb_t, cos_t, sin_t,
            rows, hidden, num_heads, head_dim, half_dim, attn_scale);
        cur = build_vision_mlp_subgraph(ctx, cur, ln2w_t, ln2b_t, eps,
            upw_t, upb_t, downw_t, downb_t, rows, hidden, dff);
    }

    ggml_tensor* output = ggml_cpy(ctx, cur, hidden_binding.tensor);
    if (!output) { set_last_error("vision_encoder: output cpy failed."); return 0; }
    ggml_set_output(output);

    ggml_cgraph* graph = ggml_new_graph_custom(ctx, static_cast<std::size_t>(block_count) * 200 + 512, false);
    if (!graph) { set_last_error("vision_encoder: graph creation failed."); return 0; }
    ggml_build_forward_expand(graph, output);

    // Dedicated gallocr (freed below): liveness-reuse bounds the activation peak
    // to ~max-concurrent (not the 27-block sum). Freed each encode so the encoder
    // buffer is not held resident while the language model decodes.
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_backend));
    if (galloc == nullptr || !ggml_gallocr_alloc_graph(galloc, graph))
    {
        if (galloc != nullptr) ggml_gallocr_free(galloc);
        set_last_error("vision_encoder: gallocr allocation failed.");
        return 0;
    }

    if (!use_zero_copy)
        upload_binding(hidden_binding, hidden_desc.data, hidden_binding.raw_bytes);
    for (auto& u : upload_list)
        ggml_backend_tensor_set(u.tensor, resolve_upload_source(u.data), 0, u.bytes);
    ggml_backend_tensor_set(cos_t, cos_table, 0, cos_sin_elems * sizeof(float));
    ggml_backend_tensor_set(sin_t, sin_table, 0, cos_sin_elems * sizeof(float));

    // TS_GGML_NODE_PROFILE times the tower's nodes too (each node synchronized, so totals are inflated).
    ggml_status status = graph_node_profile_enabled()
        ? graph_compute_profiled(g_backend, graph, "minimax-m3-vision", nullptr)
        : tsg::compute_graph(g_backend, graph);
    if (status != GGML_STATUS_SUCCESS) { ggml_gallocr_free(galloc); set_last_error("vision_encoder: graph compute failed."); return 0; }
    finalize_compute(use_zero_copy, hidden_binding.storage, hidden_desc.data, hidden_binding.raw_bytes);

    ggml_gallocr_free(galloc);
    clear_last_error();
    return 1;
}

// MiniMax M3's vision tower (exact GELU) as one graph: fused_vision_encoder_f32_impl.
TSG_EXPORT int TSGgml_Qwen21VisionEncoderF32(
    TensorView2DDesc hidden,
    int block_count, float eps, float attn_scale,
    int num_patches, int num_heads, int head_dim, int half_dim,
    const float* cos_table, const float* sin_table,
    const float* const* ln1_w, const float* const* ln1_b,
    const float* const* qkv_w, const float* const* qkv_b,
    const float* const* out_w, const float* const* out_b,
    const float* const* ln2_w, const float* const* ln2_b,
    const float* const* up_w,  const float* const* up_b,
    const float* const* down_w, const float* const* down_b,
    int ln_dim,
    int qkv_ne0, int qkv_ne1, std::int64_t qkv_bytes, int qkv_b_dim,
    int out_ne0, int out_ne1, std::int64_t out_bytes, int out_b_dim,
    int up_ne0, int up_ne1, std::int64_t up_bytes, int up_b_dim,
    int down_ne0, int down_ne1, std::int64_t down_bytes, int down_b_dim)
{
    try {
        return fused_vision_encoder_f32_impl(hidden, block_count, eps, attn_scale,
            num_patches, num_heads, head_dim, half_dim, cos_table, sin_table,
            ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b,
            ln_dim,
            qkv_ne0, qkv_ne1, static_cast<std::size_t>(qkv_bytes), qkv_b_dim,
            out_ne0, out_ne1, static_cast<std::size_t>(out_bytes), out_b_dim,
            up_ne0, up_ne1, static_cast<std::size_t>(up_bytes), up_b_dim,
            down_ne0, down_ne1, static_cast<std::size_t>(down_bytes), down_b_dim);
    }
    catch (const std::exception& ex) { set_last_error(ex.what()); return 0; }
    catch (...) { set_last_error("Unknown error in fused vision encoder."); return 0; }
}
