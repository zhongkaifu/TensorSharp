// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
#pragma once

#include "ggml_ops_internal.h"

#ifdef TSG_GGML_USE_CUDA
// On-device causal-mask fill (ggml_ops_mask.cu): generate the verify kernel's
// [kvLen, N] F16 causal(+windowed) masks straight into their device buffers,
// eliminating the host fill + H2D upload. Bit-identical to the host path.
extern "C" bool tsg_cuda_fill_causal_mask_f16(
    void* mask_dev, int kvLen, int N, int nPast, int window, int validLen);
extern "C" bool tsg_cuda_sync_stream0(void);
// Fill a graph input on the stream that reads it.
bool tsg_cuda_fill_graph_causal_mask_f16(ggml_backend_t backend, ggml_tensor* mask, int start, int floor, int block_size);
// Highest visible NVIDIA compute capability, ggml's encoding (8.6 -> 860).
// Used by kv_window_needs_cuda_flash_attn_copy to mirror ggml-cuda's
// device-dependent flash-attention kernel choice.
extern "C" int tsg_cuda_max_compute_capability(void);
#endif

// ============================================================================
// Shared pieces of the fused transformer kernels, used by the per-model
// translation units (ggml_ops_transformer.cpp,
// ggml_ops_gemma4_*.cpp, ggml_ops_transformer_prefill.cpp): KV-cache sizing
// and circular-window views, flash-attention padding/mask helpers, async
// input upload, and the C# layer-descriptor structs. Header-only (inline)
// so every TU compiles the exact definitions it had when these lived in a
// single file.
// ============================================================================
namespace tsg
{
    // Bytes occupied by a [kv_heads, cache_size, head_dim] cache tensor of the
    // given GGML type. Uses ggml_row_size so block-quantized layouts (Q8_0) are
    // accounted for correctly: a Q8_0 row of 256 elements occupies 8 blocks * 34
    // bytes = 272 bytes (vs. 256 raw bytes if we used a fractional 1.0625 value).
    inline std::size_t kv_cache_bytes(int kv_heads, int cache_size, int head_dim, int kv_cache_type = GGML_TYPE_F32)
    {
        const std::size_t row_bytes = ggml_row_size(static_cast<ggml_type>(kv_cache_type), head_dim);
        return static_cast<std::size_t>(kv_heads) *
               static_cast<std::size_t>(cache_size) *
               row_bytes;
    }

    inline constexpr int kFlashAttnKvStride = 256;

    // Upload one captured-decode INPUT tensor without a per-copy stream sync.
    // On CUDA the copy is queued on the backend stream (ordered ahead of the graph
    // replay that reads it; the post-compute download syncs the stream), so we drop
    // the redundant cudaStreamSynchronize that the synchronous setter issues per
    // call — meaningful when a decode token refreshes ~2*num_layers small inputs.
    // CUDA pageable host->device async is host-synchronous w.r.t. the source, so a
    // caller's transient buffer (e.g. a per-layer mask vector) is safe to free right
    // after this returns. Non-CUDA backends fall back to the synchronous setter.
    inline void decode_input_set_async(ggml_tensor* tensor, const void* data, std::size_t bytes)
    {
        if (tensor == nullptr || data == nullptr || bytes == 0)
            return;
        if (g_backend_type == BACKEND_TYPE_CUDA)
            ggml_backend_tensor_set_async(g_backend, tensor, data, 0, bytes);
        else
            ggml_backend_tensor_set(tensor, data, 0, bytes);
    }

    // Descending-score, compact indices for routed FFNs that gather and normalize their
    // weights before accumulating experts in routing-slot order. ggml_top_k
    // permits unordered indices; CUDA's single-row CUB implementation can return
    // the same expert set in different orders for identical scores. That changes
    // both floating-point normalization and the subsequent weighted reduction.
    // Sort before either operation. Materialize the argsort view so existing
    // [n_used, tokens] reshapes retain the compact layout of ggml_top_k.
    // Equal-score tie order follows the backend's argsort implementation.
    inline ggml_tensor* ordered_moe_top_k(
        ggml_context* ctx, ggml_tensor* scores, int n_used)
    {
        return ggml_cont(ctx, ggml_argsort_top_k(ctx, scores, n_used));
    }

    // Does a [head_dim, length, kv_heads] window that starts at row `start_idx`
    // of a `cache_size`-row cache have to be MATERIALISED before ggml-cuda's
    // flash attention may read it?
    //
    // ggml-cuda's flash-attention VEC kernel - the one it selects for a
    // SINGLE-ROW decode (fattn.cu `ggml_cuda_get_best_fattn_kernel`, Q->ne[1] == 1
    // on Ada+ with an unquantized KV cache) - returns wrong results when K/V is a
    // view whose ne[1] is a truncated prefix of a longer axis, i.e. one where
    // nb[2] != ne[1]*nb[1]. That is exactly the shape every caller of
    // view_kv_cache_window produces once the live sequence is shorter than the
    // allocated cache: the KV-head stride jumps over the rows the window skips.
    //
    // Measured on Muse-Glimmer (52-token prompt, 8192-row cache, 256-row padded
    // window, 32 query heads over 2 KV heads, F16 cache): with the strided view
    // the first full-attention layer's flash-attention output came back with
    // sum 195.95 against 78.31 for the materialised window, from BYTE-IDENTICAL
    // K, V, Q and mask (verified by hashing the logical window out of the cache
    // after the graph ran), and the error compounded through the remaining layers
    // into a different token stream - fluent but wrong. Forcing the same layer
    // onto the non-flash soft_max path, or widening the window until it covers
    // the whole cache, both reproduce the materialised result.
    //
    // The two narrowings below are what keep this from taxing every decode:
    //
    //  * `length % kFlashAttnKvStride != 0` - ggml-cuda can only choose the vec
    //    kernel when K->ne[1] is a multiple of FATTN_KQ_STRIDE (fattn.cu,
    //    `can_use_vector_kernel`). A window sized to the exact live length lands
    //    on the MMA/tile kernels instead, and those honour the strides: the same
    //    Muse-Glimmer prefill (52 query rows, MMA, same strided 256-row window)
    //    produced bit-identical hidden states with and without the copy.
    //
    //  * head dims the vec kernel has no instance for - it needs
    //    Q->ne[0] <= 256, a multiple of 64, and not 192 (same predicate). This is
    //    what keeps the 512/576-dim MLA attention, whose KV length is ALWAYS
    //    padded to the stride, off the copy.
    //
    //  * `fattn_query_rows != 1` - every vec selection for an UNQUANTIZED K/V in
    //    ggml_cuda_get_best_fattn_kernel requires Q->ne[1] == 1, except Volta's
    //    `Q->ne[1] * gqa_ratio_eff <= 2`, which admits 2 rows only when the
    //    gqa_ratio is odd - i.e. MHA - and every multi-row caller here (verify,
    //    prefill, batched) is GQA. Multi-row graphs land on the MMA/tile kernels,
    //    which honour the strides (measured: see above). Callers whose window is
    //    not read by flash attention at all (materialising ggml_cpy gathers, the
    //    draft head's explicit soft_max attention, concat inputs) pass 0.
    //
    //  * F32 caches - launch_fattn converts a non-F16 K/V to F16 BEFORE the
    //    kernel runs (need_f16_K/V for every vec instance), and the conversion
    //    (to_fp16_nc_cuda / the contiguously-allocated fast path) honours the
    //    source strides, so the kernel never sees the truncated view's nb[2].
    //    Only an F16 cache is handed to the vec kernel with its raw strides.
    //
    //  * block-quantized caches - ggml_cuda_cpy has no q8_0->q8_0 / q4_0->q4_0
    //    kernel, so ggml_cont of such a window ABORTS the process. Those caches
    //    keep the raw view. (They also take the vec kernel's quantized path for
    //    Q->ne[1] <= 2; whether that path shares the fault is checked empirically
    //    per model - the F16 default cache is what every shipped config uses.)
    //
    // NOTE ON THE PREDICATE: it has to be "the window is a sub-range of the
    // cache", NOT `!ggml_is_contiguous(view)`. ggml_is_contiguous_n SKIPS
    // dimensions whose ne is 1, so with a SINGLE KV head - which is what every
    // rank holds under --tp 2 - a truncated window reports itself contiguous and
    // the guard would let the bad shape straight through. --tp 2 reproduced the
    // identical wrong token stream until this predicate stopped consulting
    // ggml_is_contiguous.
    //
    //  * `fattn_gqa_ratio` - THE narrowing that matters at long context, and the
    //    reason this predicate takes a parameter no other caller needs. It is
    //    n_query_heads / n_kv_heads of the flash-attention op that reads the
    //    window, or 0 when the caller does not know. ggml-cuda only reaches its
    //    VEC branch for an unquantized K/V when
    //        cc >= GGML_CUDA_CC_ADA_LOVELACE (890)
    //        && Q->ne[1] == 1 && Q->ne[3] == 1
    //        && !(gqa_ratio > 4 && K->ne[1] >= 8192)
    //    (fattn.cu, ggml_cuda_get_best_fattn_kernel). The `!gqa_opt_applies`
    //    escape one line below it cannot fire for a GQA model with a mask and a
    //    stride-aligned window, so with gqa_ratio >= 2 everything outside that
    //    condition lands on BEST_FATTN_KERNEL_MMA_F16 - the kernel the prefill
    //    path already proves stride-correct. Concretely, for Muse-Glimmer
    //    (gqa_ratio 16) the copy was being taken on EVERY decode step at EVERY
    //    context length while the kernel it guards against is only selected
    //    below 8192 KV rows, and never at all on Turing/Ampere. At 124K that is
    //    26 x 63.6 MB of pure-waste copy per token (3.3 GB of traffic) plus the
    //    same again pinned in the persistent graph's buffer.
    //
    //    CALLER CONTRACT: pass a non-zero ratio only when the flash-attention op
    //    that reads this window has a MASK and `max_bias == 0`. Both are part of
    //    `gqa_opt_applies`, and without them ggml can reach the vec kernel through
    //    the `!gqa_opt_applies && Q->ne[1] == 1` branch even on Turing/Ampere.
    //    Callers that pass 0 keep the old unconditional behaviour.
    //
    // Restricted to CUDA: Metal, Vulkan and CPU were never affected and keep
    // their exact graphs.
    inline bool kv_window_needs_cuda_flash_attn_copy(
        int head_dim, int cache_size, int start_idx, int length, int kv_cache_type,
        int fattn_query_rows, int fattn_gqa_ratio = 0)
    {
        if (g_backend_type != BACKEND_TYPE_CUDA)
            return false;
        // A ratio of -1: the window is read by a kernel of the family's own that takes strided views (Inkling 2's fused
        // attention, StandardDecoderModel.AttendsStridedWindows), not by flash attention.
        if (fattn_gqa_ratio < 0)
            return false;
        // Diagnostic kill-switch (TS_KV_FATTN_COPY=0): hand flash attention the
        // raw strided views again. This is how the fault is REPRODUCED for an
        // A/B inside one binary - never set it in production.
        static const bool copy_enabled = [] {
            const char* e = std::getenv("TS_KV_FATTN_COPY");
            return e == nullptr || e[0] != '0';
        }();
        if (!copy_enabled)
            return false;
        if (fattn_query_rows != 1)
            return false;                               // vec needs Q->ne[1] == 1
        if (start_idx == 0 && length >= cache_size)
            return false;                               // window IS the cache
        if (length % kFlashAttnKvStride != 0)
            return false;                               // vec kernel unreachable
        if (head_dim > 256 || head_dim % 64 != 0 || head_dim == 192)
            return false;                               // no vec instance
        if (static_cast<ggml_type>(kv_cache_type) != GGML_TYPE_F16)
            return false;                               // F32 is converted with
                                                        // stride-aware kernels;
                                                        // quantized can't be cont'd
#ifdef TSG_GGML_USE_CUDA
        // TS_KV_FATTN_COPY=force pins the old unconditional copy, so a field
        // failure after an ExternalProjects/ggml bump that moves the kernel
        // selection can be worked around without a rebuild.
        static const bool copy_forced = [] {
            const char* e = std::getenv("TS_KV_FATTN_COPY");
            return e != nullptr && std::strcmp(e, "force") == 0;
        }();
        if (!copy_forced && fattn_gqa_ratio >= 2)
        {
            // gqa_opt_applies holds (gqa_ratio >= 2, a mask is always present on
            // these paths, max_bias 0, length % 256 == 0 checked above, and every
            // nb is 16-aligned because head_dim % 64 == 0 on an F16 cache), so
            // ggml-cuda's only route to the VEC kernel is the Ada+ branch.
            const int cc = tsg_cuda_max_compute_capability();
            if (cc >= 750 && cc < 890)
                return false;                           // Turing/Ampere -> MMA_F16
            if (cc >= 890 && fattn_gqa_ratio > 4 && length >= 8192)
                return false;                           // Ada+ -> MMA_F16 (fattn.cu)
        }
#endif
        return true;
    }

    // `fattn_query_rows`: ne[1] of the Q tensor of the ggml_flash_attn_ext that
    // reads this window DIRECTLY, 0 if no flash-attention op does (the window
    // feeds a cpy/concat/soft_max chain instead). Defaults to 1 - the shape every
    // single-token decode graph has, and the only one ggml-cuda's vec kernel (the
    // one that misreads truncated views; see kv_window_needs_cuda_flash_attn_copy)
    // can be selected for with an F16/F32 cache.
    inline ggml_tensor* view_kv_cache_window(
        ggml_context* ctx,
        ggml_tensor* cache,
        int head_dim,
        int cache_size,
        int kv_heads,
        int start_idx,
        int length,
        int kv_cache_type = GGML_TYPE_F32,
        int fattn_query_rows = 1,
        // n_query_heads / n_kv_heads of the flash-attention op that reads this
        // window; 0 = unknown, which keeps the conservative always-copy
        // behaviour. See kv_window_needs_cuda_flash_attn_copy.
        int fattn_gqa_ratio = 0)
    {
        if (ctx == nullptr || cache == nullptr || head_dim <= 0 || cache_size <= 0 || kv_heads <= 0 || length <= 0)
            return nullptr;

        start_idx %= cache_size;
        if (start_idx < 0)
            start_idx += cache_size;

        // ggml_row_size handles block-quantized types (Q8_0) correctly: a row of
        // 256 Q8_0 elements is 8 blocks * 34 bytes = 272 bytes, not 256/1.0625.
        // For linear types it reduces to head_dim * sizeof(elem).
        const std::size_t nb1 = ggml_row_size(static_cast<ggml_type>(kv_cache_type), head_dim);
        const std::size_t nb2 = static_cast<std::size_t>(cache_size) * nb1;

        if (start_idx + length <= cache_size)
        {
            ggml_tensor* window = ggml_view_3d(
                ctx,
                cache,
                head_dim,
                length,
                kv_heads,
                nb1,
                nb2,
                static_cast<std::size_t>(start_idx) * nb1);
            if (window != nullptr &&
                kv_window_needs_cuda_flash_attn_copy(head_dim, cache_size, start_idx, length, kv_cache_type,
                                                     fattn_query_rows, fattn_gqa_ratio))
            {
                // See kv_window_needs_cuda_flash_attn_copy above. One copy of the
                // window per affected cache per forward; it only fires when the
                // window is a strict sub-range, so a full-cache read costs nothing.
                window = ggml_cont(ctx, window);
            }
            return window;
        }

        const int tail_length = cache_size - start_idx;
        const int head_length = length - tail_length;
        ggml_tensor* tail = ggml_view_3d(
            ctx,
            cache,
            head_dim,
            tail_length,
            kv_heads,
            nb1,
            nb2,
            static_cast<std::size_t>(start_idx) * nb1);
        ggml_tensor* head = ggml_view_3d(ctx, cache, head_dim, head_length, kv_heads, nb1, nb2, 0);
        if (tail == nullptr || head == nullptr)
            return nullptr;

        // GPU concat kernels only implement F32 inputs. Wrapped circular windows may
        // come from F16/Q8_0 KV caches, so materialize both slices as F32 first.
        if (static_cast<ggml_type>(kv_cache_type) != GGML_TYPE_F32)
        {
            ggml_tensor* tail_f32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, tail_length, kv_heads);
            ggml_tensor* head_f32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_dim, head_length, kv_heads);
            if (tail_f32 == nullptr || head_f32 == nullptr)
                return nullptr;

            tail = ggml_cpy(ctx, tail, tail_f32);
            head = ggml_cpy(ctx, head, head_f32);
        }

        return ggml_concat(ctx, tail, head, 1);
    }
}
