// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

// ============================================================================
// Priority-ranked accelerator tier for host-offloaded routed experts, and the
// routing counters that rank them.
//
// A layer whose experts run on the host (MoE CPU offload) can keep a compact
// device copy of its most frequently routed experts. At the host seam the
// routes split: a route whose expert is in the tier is computed by the
// accelerator, inside the same token graph, from the compact copy; every other
// route runs on the host as before. The two partial sums meet in the graph.
// This is the "fixed region" of an expert cache whose members are chosen by a
// calibrated routing priority (NInfer's Flash Next expert cache uses the same
// idea on CUDA); on unified memory it also decides which experts occupy RAM:
// a whole wired layer pins all of its experts, used or not, while a tier pins
// only the ones that are routed most.
//
// The tier is keyed by the mapped address of the layer's gate weight, which is
// what every host seam already carries, so a model opts in by registering its
// tiers after loading and by building the accelerator half with
// host_moe_build_hot_part. The tier never changes routing or route weights.
//
// Routing counters (also keyed by the gate address) accumulate every routed
// id a host seam sees. A model reads them back to persist a routing profile,
// which is what the next load ranks its tier members by.
// ============================================================================

#include "ggml_ops_internal.h"
#if defined(TSG_GGML_USE_METAL)
#include "tsm/tsm_moe.h"
#endif

// ggml_ops_moe_expert_io.cpp
TSG_EXPORT void TSGgml_HostExpertIoStats(long long* stats4);
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <string>
#include <memory>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <thread>
#include <cmath>

#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tsg
{
    namespace
    {
        std::mutex g_tier_mutex;
        std::vector<std::unique_ptr<MoeHotTier>> g_tiers;
        std::size_t g_tier_bytes = 0;

        std::mutex g_count_mutex;
        std::unordered_map<const void*, std::vector<std::uint64_t>> g_counts;

        // Totals of tiers already freed (under g_tier_mutex), so the process counters stay monotonic
        // across a model's unload: TSGgml_MoeOffloadCounters reports retired + live.
        std::uint64_t g_retired_hits = 0, g_retired_misses = 0, g_retired_overflow = 0, g_retired_deferred = 0;

        void free_tier(MoeHotTier& tier)
        {
            g_retired_hits += tier.hits; g_retired_misses += tier.misses;
            g_retired_overflow += tier.overflow; g_retired_deferred += tier.deferred;
            tier.hits = tier.misses = tier.overflow = tier.deferred = 0;
            if (tier.buffer != nullptr)
            {
                // A graph replayed after this point would read freed memory; the
                // owners drop their persistent graphs through the same
                // invalidation hook that calls this.
                if (tier.backend != nullptr) sync_backend(tier.backend);
                ggml_backend_buffer_free(tier.buffer);
                tier.buffer = nullptr;
            }
        }

        // Clean file-backed pages of a copied expert are now a duplicate of the
        // tier; let the VM reclaim them first so RAM goes to experts that are
        // still read from the mapping.
        void release_source_pages(const void* begin, std::size_t bytes)
        {
#if defined(__APPLE__)
            static const long page = sysconf(_SC_PAGESIZE);
            if (page <= 0 || begin == nullptr || bytes == 0) return;
            auto start = reinterpret_cast<std::uintptr_t>(begin);
            auto end = start + bytes;
            // Only whole pages inside this expert: a neighbour may share an edge page.
            start = (start + page - 1) / page * page;
            end = end / page * page;
            if (end > start)
                madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
#else
            (void)begin; (void)bytes;
#endif
        }
    }

    // Read per graph build (once a layer), so a test can toggle it.
    int host_moe_tier_max_rows(const MoeHotTier& tier)
    {
        if (const char* e = std::getenv("TS_HOST_MOE_TIER_MAX_ROWS"))
        {
            const int n = std::atoi(e);
            if (n >= 0) return n;
        }
        if (tier.cpu_visible && tier.count > tier.fixed) return kHostMoeHotTierWindowMaxRows;
        // Up to where streaming starts, so no span width falls between the two paths onto the host.
        return std::max(kHostMoeHotTierMaxRows, moe_stream_rows_threshold() - 1);
    }

    bool host_moe_tier_takes_prompt(const MoeHotTier& tier, const HostMoeSegment& hm)
    {
        const int from = moe_stream_rows_threshold();
        const int mode = tier.prompt_mode >= 0 ? tier.prompt_mode : moe_prompt_cold_mode();
        if (tier.cpu_visible || g_backend_type != BACKEND_TYPE_CUDA || mode == 0 || from <= 0
            || hm.seq_len < from || hm.up_data == nullptr)
            return false;
        // The tier's routes need no transfer, and the cold experts are each read once: fewer bytes than the whole-stack
        // streamed graph, which uploaded every routed expert of the span (the tier's included) and, where the stacks did not
        // fit beside the tier (DeepSeek V4.1 on an A40: 3.0-3.7 GB a layer, 2.5 GB free), ran every route on the host.
        return true;
    }

    MoeHotTier* moe_hot_tier_find(const void* gate_source)
    {
        if (gate_source == nullptr || g_backend == nullptr) return nullptr;
        std::lock_guard<std::mutex> lock(g_tier_mutex);
        for (const auto& tier : g_tiers)
            if (tier->source[0] == gate_source && tier->backend == g_backend)
                return tier.get();
        return nullptr;
    }

    void moe_hot_tier_bind(const MoeHotTier& tier, int part, ggml_tensor* tensor)
    {
        if (tensor == nullptr || part < 0 || part > 2 || tier.buffer == nullptr)
            throw std::invalid_argument("MoE hot tier: invalid binding.");
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
        if (ggml_nbytes(tensor) != tier.stride[part] * static_cast<std::size_t>(tier.count))
            throw std::invalid_argument("MoE hot tier: compact tensor shape does not match its tier.");
        if (ggml_backend_tensor_alloc(tier.buffer, tensor, base + tier.offset[part]) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("MoE hot tier: could not bind the compact expert tensor.");
    }

    ggml_tensor* host_moe_build_hot_part(ggml_context* ctx, HostMoeSegment& hm, ggml_tensor* moe_in,
        MoeHotTier& tier, MulMatIdFn mul_mat_id, int overlap_routes, ggml_cgraph* graph, HostMoeSegment* wait_out)
    {
        const int T = hm.seq_len, n_used = hm.n_used;
        hm.hot_tier = &tier;
        auto pinned_input = [&](ggml_tensor* t) {
            // Written by the host at the seam, read by a later segment: inputs that
            // must also stay pinned for the whole pass (see moe_out).
            ggml_set_input(t);
            ggml_set_output(t);
            return t;
        };
#if defined(TSG_GGML_USE_METAL)
        // A decode step or verify window on Metal: the seam computes the held routes itself (tsm_moe), each slot's
        // rows read once for every row of the window that routes to it.
        if (!hm.has_expert_scales() && tsm::moe_supported(g_backend, tier, hm.hidden, hm.n_ff, T, n_used))
        {
            hm.tsm_hot = pinned_input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hm.hidden, T));
            return hm.tsm_hot;
        }
#endif
        hm.hot_slot = pinned_input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T));
        hm.hot_weight = pinned_input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, T));
        auto& scales = hm.hot_scale_views;
        if (hm.has_expert_scales())
        {
            hm.hot_scales = pinned_input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, tier.count, scales.size()));
            for (std::size_t i = 0; i < scales.size(); ++i)
                if (hm.expert_scales[i] != nullptr)
                    scales[i] = ggml_view_2d(ctx, hm.hot_scales, 1, tier.count, hm.hot_scales->nb[1], i * hm.hot_scales->nb[2]);
        }
        ggml_tensor* w[3] = {
            ggml_new_tensor_3d(ctx, static_cast<ggml_type>(tier.type[0]), hm.hidden, hm.n_ff, tier.count),
            ggml_new_tensor_3d(ctx, static_cast<ggml_type>(tier.type[1]), hm.hidden, hm.n_ff, tier.count),
            ggml_new_tensor_3d(ctx, static_cast<ggml_type>(tier.type[2]), hm.n_ff, hm.hidden, tier.count),
        };
        for (int p = 0; p < 3; ++p) moe_hot_tier_bind(tier, p, w[p]);
        if (mul_mat_id == nullptr) mul_mat_id = ggml_mul_mat_id;

        ggml_tensor* x = ggml_reshape_3d(ctx, moe_in, hm.hidden, 1, T);
        auto routes = [&](ggml_tensor* slot, ggml_tensor* weight, int n) {
            ggml_tensor* gate = mul_mat_id(ctx, w[0], x, slot);
            ggml_tensor* up = mul_mat_id(ctx, w[1], x, slot);
            gate = apply_moe_expert_scale(ctx, gate, scales[0], slot);
            up = apply_moe_expert_scale(ctx, up, scales[1], slot);
            if (hm.swiglu_limit > 0.0f)
            {
                // DeepSeek V4.1's clamped SwiGLU, as the host kernels compute it: gate <= L, up in [-L, L], then silu(gate) * up.
                gate = ggml_clamp(ctx, gate, -FLT_MAX, hm.swiglu_limit);
                up = ggml_clamp(ctx, up, -hm.swiglu_limit, hm.swiglu_limit);
            }
            ggml_tensor* activation = hm.hot_scales != nullptr ? ggml_swiglu_split(ctx, gate, up)
                : ggml_mul(ctx, ggml_silu(ctx, gate), up);
            ggml_tensor* down = mul_mat_id(ctx, w[2], activation, slot);   // [hidden, n, T]
            down = apply_moe_expert_scale(ctx, down, scales[2], slot);
            down = ggml_mul(ctx, down, weight);
            ggml_tensor* sum = ggml_view_2d(ctx, down, hm.hidden, T, down->nb[2], 0);
            for (int k = 1; k < n; ++k)
                sum = ggml_add(ctx, sum, ggml_view_2d(ctx, down, hm.hidden, T, down->nb[2],
                    static_cast<std::size_t>(k) * down->nb[1]));
            return sum;
        };
        ggml_tensor* sum = routes(hm.hot_slot, hm.hot_weight, n_used);

        // Verify-width overlap: the routes above cover what the tier holds when the
        // seam runs; up to overlap_routes window misses a row are read in the
        // background meanwhile and computed below, after a second cut that only
        // waits for those reads.
        // A null graph: the caller orders the first group before the cut itself (the wait segment ends at it).
        const bool overlap = overlap_routes > 0 && wait_out != nullptr
            && tier.count > tier.fixed && tier.cpu_visible && tier.count >= n_used + overlap_routes;
        if (!overlap)
        {
            hm.hot_out = sum;
            return sum;
        }
        if (graph != nullptr) ggml_build_forward_expand(graph, sum);       // the first group precedes the cut
        *wait_out = HostMoeSegment{};
        wait_out->io_wait = true;
        wait_out->layer = hm.layer;
        wait_out->seq_len = T;
        wait_out->moe_in = wait_out->sel_ids = wait_out->weights = sum;
        hm.hot_b = overlap_routes;
        hm.hot_slot_b = pinned_input(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, overlap_routes, T));
        hm.hot_weight_b = pinned_input(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, overlap_routes, T));
        return ggml_add(ctx, sum, routes(hm.hot_slot_b, hm.hot_weight_b, overlap_routes));
    }

    // ---- adaptive fixed slots (Strata's adaptive expert cache) -------------------------
    // A tier's fixed slots come from the routing profile: the long-run hottest experts, which
    // need not be this conversation's. Measured on an RTX 5090 (UD-Q2_K_XL, 23 GB of slots):
    // the same prompts decoded 10-40% faster once the profile had seen them. So on discrete
    // VRAM, where a tier has no window, the seams keep a decayed route count per expert and
    // every kAdaptEvery calls swap up to kAdaptSwaps clearly hotter host-served experts into
    // the coldest slots, copied from the (warm) mapping between segments. The slots' bytes
    // change, their addresses do not, so built graphs stay valid. A route's numerics follow
    // its placement (slot: the accelerator's kernels; host: the decode kernel), so with this
    // on, greedy text depends on what was generated before. TS_MOE_TIER_ADAPT=1 turns it on.
    namespace
    {
        constexpr int kAdaptEvery = 32;        // seam calls of a layer between rounds
        constexpr int kAdaptSwaps = 2;         // at most this many swaps a layer a round
        constexpr float kAdaptDecay = 0.75f;   // per round
        constexpr float kAdaptPrior = 4.0f;    // a profile-chosen slot's starting heat
        constexpr float kAdaptMinHeat = 2.0f;  // an incoming expert's evidence floor
        constexpr float kAdaptMargin = 1.5f;   // incoming heat > margin x outgoing + 1
        // Every layer's swaps since the last release: the tiers themselves are freed when
        // their mapping is dropped, before the model reports.
        std::atomic<std::uint64_t> g_adapt_swaps{0};
        std::atomic<std::uint64_t> g_adapt_swaps_total{0};   // never reset (telemetry)

        // On unless TS_MOE_TIER_ADAPT=0. Read per call (one getenv a layer a step), so a test
        // process can toggle it.
        bool tier_adapt_enabled()
        {
            const char* e = std::getenv("TS_MOE_TIER_ADAPT");
            return e == nullptr || e[0] != '0';
        }

        // A slot's bytes from the host mapping, one copy per page-locked registration piece (host_pin_split): a source
        // that spans two registrations is rejected by cudaMemcpy (invalid argument), and ggml-cuda aborts the process.
        // A prompt's streamed experts pin parts of the same mapping: a tier swap after a 16K-token prompt of
        // Qwen4-35B-A3B UD-Q4_K_XL (tiered on a 24 GB A5000) aborted so.
        void tier_set_from_host(ggml_tensor* view, const std::uint8_t* src, std::size_t offset, std::size_t bytes)
        {
            static thread_local std::vector<std::pair<std::size_t, std::size_t>> s_pieces;
            host_pin_split(src, bytes, s_pieces);
            for (const auto& piece : s_pieces)
                ggml_backend_tensor_set(view, src + piece.first, offset + piece.first, piece.second);
        }

        void tier_copy_expert(MoeHotTier& tier, int expert, int slot)
        {
            auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
            for (int p = 0; p < 3; ++p)
            {
                ggml_tensor view{};
                view.type = GGML_TYPE_I8;
                view.ne[0] = static_cast<std::int64_t>(tier.stride[p]) * tier.count;
                view.ne[1] = view.ne[2] = view.ne[3] = 1;
                view.nb[0] = 1; view.nb[1] = view.nb[2] = view.nb[3] = static_cast<std::size_t>(view.ne[0]);
                view.buffer = tier.buffer;
                view.data = base + tier.offset[p];
                const auto* src = static_cast<const std::uint8_t*>(tier.source[p])
                    + static_cast<std::size_t>(expert) * tier.stride[p];
                tier_set_from_host(&view, src, static_cast<std::size_t>(slot) * tier.stride[p], tier.stride[p]);
            }
        }

        void tier_adapt(MoeHotTier& tier, const std::int32_t* ids, std::size_t routes)
        {
            if (tier.cpu_visible || tier.fixed <= 0 || tier.fixed >= tier.num_experts) return;
            if (tier.heat.empty())
            {
                tier.heat.assign(tier.num_experts, 0.0f);
                for (int s = 0; s < tier.fixed; ++s)
                    if (tier.expert_of[s] >= 0) tier.heat[tier.expert_of[s]] = kAdaptPrior;
            }
            for (std::size_t i = 0; i < routes; ++i) tier.heat[ids[i]] += 1.0f;
            if (++tier.adapt_calls % kAdaptEvery != 0) return;
            // The hottest experts without a slot, and the coldest slots, kAdaptSwaps of each.
            int in[kAdaptSwaps], out[kAdaptSwaps];
            for (int k = 0; k < kAdaptSwaps; ++k) in[k] = out[k] = -1;
            for (int e = 0; e < tier.num_experts; ++e)
            {
                if (tier.slot_of[e] >= 0) continue;
                for (int k = 0; k < kAdaptSwaps; ++k)
                    if (in[k] < 0 || tier.heat[e] > tier.heat[in[k]])
                    {
                        for (int j = kAdaptSwaps - 1; j > k; --j) in[j] = in[j - 1];
                        in[k] = e;
                        break;
                    }
            }
            for (int s = 0; s < tier.fixed; ++s)
            {
                const int e = tier.expert_of[s];
                for (int k = 0; k < kAdaptSwaps; ++k)
                    if (out[k] < 0 || tier.heat[e] < tier.heat[tier.expert_of[out[k]]])
                    {
                        for (int j = kAdaptSwaps - 1; j > k; --j) out[j] = out[j - 1];
                        out[k] = s;
                        break;
                    }
            }
            for (int k = 0; k < kAdaptSwaps; ++k)
            {
                if (in[k] < 0 || out[k] < 0) break;
                const int slot = out[k], incoming = in[k], outgoing = tier.expert_of[slot];
                if (tier.heat[incoming] < kAdaptMinHeat || tier.heat[incoming] <= kAdaptMargin * tier.heat[outgoing] + 1.0f)
                    break;
                tier_copy_expert(tier, incoming, slot);
                tier.slot_of[outgoing] = -1;
                tier.slot_of[incoming] = slot;
                tier.expert_of[slot] = incoming;
                g_adapt_swaps.fetch_add(1, std::memory_order_relaxed);
                g_adapt_swaps_total.fetch_add(1, std::memory_order_relaxed);
            }
            for (float& h : tier.heat) h *= kAdaptDecay;
        }
    }

    // Strata's route tail skip (STRATA_ROUTE_TAIL_SKIP, on by default there since 0.1.42; on by default here by the
    // user's decision of 2026-11-08): a row's route to a missed expert - one the tier does not hold at the start of a
    // decode or verify step - at rank TS_MOE_ROUTE_TAIL_SKIP or lower (0-based, the router's descending top-k; default
    // 7, the 8th to 10th of 10) contributes nothing (no renormalization, as Strata), decided for each row alone: a row's
    // sum does not depend on what its batchmates route (it had been decided by every row of the step, so a row's tail
    // route counted beside a row that routed the same expert higher). A missed expert no row routes higher is neither
    // read nor computed. Answers become approximate (Strata: KL 0.003-0.006 against the exact
    // run, ~98% top-1 agreement on 2-3-bit packs). Not applied at prompt widths, when the tier holds every expert, or
    // when it holds TS_MOE_TAIL_SKIP_MAX_CACHED percent of them or more (default 90). Read per step: a test toggles it.
    namespace
    {
        std::atomic<long long> g_tail_skipped{0};   // routes skipped (moe_tail_skipped_routes)

        int route_tail_skip_rank(const MoeHotTier& tier, int T, int n_used)
        {
            const char* e = std::getenv("TS_MOE_ROUTE_TAIL_SKIP");
            const int rank = e ? std::atoi(e) : 7;
            constexpr int kMaxWindowRows = 8;   // decode and verify windows (DFlash2's widest is 8 rows)
            if (rank <= 0 || rank >= n_used || T > kMaxWindowRows) return 0;
            const char* m = std::getenv("TS_MOE_TAIL_SKIP_MAX_CACHED");
            const int max_cached = m ? std::atoi(m) : 90;
            if (tier.count >= tier.num_experts
                || static_cast<long long>(tier.count) * 100 >= static_cast<long long>(max_cached) * tier.num_experts)
                return 0;
            return rank;
        }
    }

    long long moe_tail_skipped_routes() { return g_tail_skipped.load(std::memory_order_relaxed); }

    // ---- read-ahead (Strata's ExpertStream::ahead) ------------------------------------------------------------
    // Strata guesses the next layer's routing from this layer's FFN input (the next layer's router applied to it, on
    // the GPU beside this layer's router) and reads the experts it names that the arena lacks while the GPU computes,
    // so the next layer's host turn finds them in place. Here the guess is HostMoeSegment::pred_next and the reads go
    // to the next tier's window slots on the background I/O team, issued as soon as this seam has released the
    // accelerator; the next tier's seam waits for them before it looks up its routes. A guessed expert is copied byte
    // for byte, so the answers are those without the read-ahead. TS_MOE_TIER_PREFETCH=<k>: each row's top k guesses
    // (0 turns it off); read per call, so a test toggles it.
    namespace
    {
        std::atomic<long long> g_prefetch_reads{0}, g_prefetch_hits{0}, g_prefetch_failed{0};
        constexpr int kPrefetchDefaultK = 6;    // Strata's default on a Mac with room (STRATA_METAL_PREFETCH)
        constexpr int kPrefetchMaxK = 16;

        // The read-ahead batch the tier's next seam must wait for: done (or failed and undone) before the seam reads
        // the slots. Called at the start of that seam's split, on the thread that issued it.
        void tier_prefetch_settle(MoeHotTier& tier)
        {
            if (tier.prefetch_pending.empty()) return;
            if (!host_expert_io_wait_async())
            {
                // A failed read leaves its slot undefined: empty every slot of the batch; their routes take the
                // ordinary miss path.
                for (int v : tier.prefetch_pending)
                {
                    if (tier.expert_of[v] >= 0) tier.slot_of[tier.expert_of[v]] = -1;
                    tier.expert_of[v] = -1;
                    tier.last_use[v] = 0;
                }
                g_prefetch_failed.fetch_add(static_cast<long long>(tier.prefetch_pending.size()), std::memory_order_relaxed);
            }
            else
                tier.prefetched = tier.prefetch_pending;
            tier.prefetch_pending.clear();
        }
    }

    long long g_prefetch_reads_value() { return g_prefetch_reads.load(std::memory_order_relaxed); }
    long long g_prefetch_hits_value() { return g_prefetch_hits.load(std::memory_order_relaxed); }
    long long g_prefetch_failed_value() { return g_prefetch_failed.load(std::memory_order_relaxed); }

    int moe_tier_prefetch_k()
    {
        const char* e = std::getenv("TS_MOE_TIER_PREFETCH");
        const int k = e ? std::atoi(e) : kPrefetchDefaultK;
        return k <= 0 ? 0 : std::min(k, kPrefetchMaxK);
    }

    void moe_hot_tier_prefetch(MoeHotTier& tier, const float* logits, int T)
    {
        const int k = moe_tier_prefetch_k();
        if (k <= 0 || logits == nullptr || T <= 0 || !tier.cpu_visible || tier.count <= tier.fixed)
            return;
        // One background batch at a time (the I/O team's): a batch still in flight is left to finish.
        if (!tier.prefetch_pending.empty() || host_expert_io_async_pending())
            return;
        const int n = tier.num_experts;
        // Every row's top k guesses, most likely first by the best logit over the rows (Strata's order).
        static thread_local std::vector<std::pair<float, int>> s_guess;
        static thread_local std::vector<int> s_top;
        s_guess.clear();
        for (int r = 0; r < T; ++r)
        {
            const float* lg = logits + static_cast<std::size_t>(r) * n;
            s_top.clear();
            for (int e = 0; e < n; ++e)
            {
                if (static_cast<int>(s_top.size()) < k) { s_top.push_back(e); continue; }
                int m = 0;
                for (int j = 1; j < k; ++j) if (lg[s_top[j]] < lg[s_top[m]]) m = j;
                if (lg[e] > lg[s_top[m]]) s_top[m] = e;
            }
            for (int e : s_top)
            {
                if (tier.slot_of[e] >= 0) continue;   // held already (fixed or window)
                auto it = std::find_if(s_guess.begin(), s_guess.end(), [e](const auto& g) { return g.second == e; });
                if (it == s_guess.end()) s_guess.emplace_back(lg[e], e);
                else it->first = std::max(it->first, lg[e]);
            }
        }
        if (s_guess.empty()) return;
        std::sort(s_guess.begin(), s_guess.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        // At most half the window a step, so the read-ahead never pushes out what the window holds for the rest.
        const std::size_t limit = std::min<std::size_t>(s_guess.size(), static_cast<std::size_t>((tier.count - tier.fixed) / 2));
        static thread_local std::vector<const void*> s_src;
        static thread_local std::vector<std::size_t> s_len;
        static thread_local std::vector<std::uint8_t*> s_dst;
        s_src.clear(); s_len.clear(); s_dst.clear();
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
        for (std::size_t g = 0; g < limit; ++g)
        {
            const int e = s_guess[g].second;
            int victim = -1;   // the least recently used window slot not taken by this batch
            for (int s2 = tier.fixed; s2 < tier.count; ++s2)
            {
                if (std::find(tier.prefetch_pending.begin(), tier.prefetch_pending.end(), s2) != tier.prefetch_pending.end())
                    continue;
                if (victim < 0 || tier.last_use[s2] < tier.last_use[victim]) victim = s2;
            }
            if (victim < 0) break;
            if (tier.expert_of[victim] >= 0) tier.slot_of[tier.expert_of[victim]] = -1;
            tier.expert_of[victim] = e;
            tier.slot_of[e] = victim;
            tier.last_use[victim] = ++tier.clock;
            tier.prefetch_pending.push_back(victim);
            for (int p = 0; p < 3; ++p)
            {
                s_src.push_back(static_cast<const std::uint8_t*>(tier.source[p]) + static_cast<std::size_t>(e) * tier.stride[p]);
                s_len.push_back(tier.stride[p]);
                s_dst.push_back(base + tier.offset[p] + static_cast<std::size_t>(victim) * tier.stride[p]);
            }
        }
        if (s_src.empty()) return;
        g_prefetch_reads.fetch_add(static_cast<long long>(tier.prefetch_pending.size()), std::memory_order_relaxed);
        host_expert_io_read_slices_async(s_src.data(), s_len.data(), s_dst.data(), static_cast<int>(s_src.size()));
    }

    bool host_moe_split_hot_routes(const HostMoeSegment& hm, const std::int32_t* ids, const float* weights,
        std::vector<std::int32_t>& cold_ids, std::vector<float>& cold_weights, std::vector<std::uint8_t>& cold_pad,
        int& cold_used)
    {
        MoeHotTier& tier = *hm.hot_tier;
        const int T = hm.seq_len, n_used = hm.n_used;
        const std::size_t routes = static_cast<std::size_t>(T) * n_used;
        for (std::size_t i = 0; i < routes; ++i)
            if (ids[i] < 0 || ids[i] >= tier.num_experts)
            {
                set_last_error("routed expert id outside the tiered layer.");
                return false;
            }
        // Every tier-part tensor written below must have memory (host_moe_seam_count): the seam checked the slots and their
        // weights; the scales and the second part's slots are checked here, before anything changed.
        if (hm.tsm_hot == nullptr)
            for (const ggml_tensor* t : { hm.hot_scales, hm.hot_slot_b, hm.hot_weight_b })
                if (t != nullptr && !host_moe_tensor_placed(t))
                {
                    host_moe_seam_count(2);
                    set_last_error("failed to allocate the graph's compute memory (layer " + std::to_string(hm.layer)
                        + "'s tier part has a tensor without device memory).");
                    return false;
                }
        // The read-ahead the previous seam issued for this step: complete before anything reads the slots.
        tier_prefetch_settle(tier);
        if (!tier.prefetched.empty())
        {
            long long hit = 0;
            for (int v : tier.prefetched)
                for (std::size_t i = 0; i < routes; ++i)
                    if (tier.expert_of[v] == ids[i]) { ++hit; break; }
            g_prefetch_hits.fetch_add(hit, std::memory_order_relaxed);
            tier.prefetched.clear();
        }
        // Between segments: nothing the accelerator still runs reads the slots.
        if (tier_adapt_enabled()) tier_adapt(tier, ids, routes);

        // The tail skip, decided against the slots as the step starts (before the window reads below): each route of a
        // missed expert at a low rank (s_skip_route), and the missed experts every route of which is one (s_skip: not read).
        static thread_local std::vector<std::int32_t> s_skip;        // skipped experts (a step routes a few dozen)
        static thread_local std::vector<std::uint8_t> s_skip_route;  // 1: the route contributes nothing
        s_skip.clear();
        s_skip_route.assign(routes, 0);
        if (const int skip_rank = route_tail_skip_rank(tier, T, n_used); skip_rank > 0)
        {
            for (std::size_t i = 0; i < routes; ++i)
                if (tier.slot_of[ids[i]] < 0 && static_cast<int>(i % n_used) >= skip_rank) s_skip_route[i] = 1;
            for (std::size_t i = 0; i < routes; ++i)
            {
                const int e = ids[i];
                if (!s_skip_route[i] || std::find(s_skip.begin(), s_skip.end(), e) != s_skip.end()) continue;
                bool tail_only = true;
                for (std::size_t j = 0; j < routes && tail_only; ++j)
                    if (ids[j] == e && !s_skip_route[j]) tail_only = false;
                if (tail_only) s_skip.push_back(e);
            }
        }
        auto skipped = [&](int e) {
            return !s_skip.empty() && std::find(s_skip.begin(), s_skip.end(), e) != s_skip.end();
        };
        {
            long long n = 0;
            for (std::size_t i = 0; i < routes; ++i) n += s_skip_route[i];
            if (n > 0) g_tail_skipped.fetch_add(n, std::memory_order_relaxed);
        }

        // Window: give every routed expert that has no slot one, evicting the
        // least recently used window slot this step does not use, and read all
        // of this step's misses together straight into their slots. Routes left
        // without a slot (a step wider than the window) run on the host.
        const std::uint64_t step = ++tier.step;
        for (std::size_t i = 0; i < routes; ++i)
        {
            const int slot = tier.slot_of[ids[i]];
            if (slot >= 0 && tier.step_used[slot] != step)
            {
                tier.step_used[slot] = step;
                tier.last_use[slot] = ++tier.clock;
                ++tier.hits;
            }
        }
        // With an overlap group (hm.hot_b), a miss whose every row still has room
        // in it is read in the background instead: the accelerator computes the
        // routes it already holds meanwhile, and these after the io_wait cut.
        static thread_local std::vector<int> s_deferred;      // slots being read in the background
        static thread_local std::vector<int> s_row_b;         // deferred routes a row has
        s_deferred.clear();
        s_row_b.assign(T, 0);
        auto is_deferred = [&](int slot) {
            return std::find(s_deferred.begin(), s_deferred.end(), slot) != s_deferred.end();
        };
        if (tier.count > tier.fixed && tier.cpu_visible)
        {
            static thread_local std::vector<const void*> s_src, a_src;
            static thread_local std::vector<std::size_t> s_len, a_len;
            static thread_local std::vector<std::uint8_t*> s_dst, a_dst;
            static thread_local std::vector<int> s_loaded;
            s_src.clear(); s_len.clear(); s_dst.clear(); s_loaded.clear();
            a_src.clear(); a_len.clear(); a_dst.clear();
            auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
            for (std::size_t i = 0; i < routes; ++i)
            {
                const int e = ids[i];
                if (tier.slot_of[e] >= 0 || skipped(e)) continue;
                int victim = -1;
                for (int s2 = tier.fixed; s2 < tier.count; ++s2)
                    if (tier.step_used[s2] != step && (victim < 0 || tier.last_use[s2] < tier.last_use[victim]))
                        victim = s2;
                if (victim < 0) { ++tier.overflow; break; }
                if (tier.expert_of[victim] >= 0) tier.slot_of[tier.expert_of[victim]] = -1;
                tier.expert_of[victim] = e;
                tier.slot_of[e] = victim;
                tier.step_used[victim] = step;
                tier.last_use[victim] = ++tier.clock;
                ++tier.misses;
                bool defer = hm.hot_b > 0;
                for (int r = 0; r < T && defer; ++r)
                    for (int k = 0; k < n_used; ++k)
                        if (ids[static_cast<std::size_t>(r) * n_used + k] == e && s_row_b[r] >= hm.hot_b) { defer = false; break; }
                if (defer)
                {
                    for (int r = 0; r < T; ++r)
                        for (int k = 0; k < n_used; ++k)
                            if (ids[static_cast<std::size_t>(r) * n_used + k] == e) ++s_row_b[r];
                    s_deferred.push_back(victim);
                    ++tier.deferred;
                }
                else
                    s_loaded.push_back(victim);
                for (int p = 0; p < 3; ++p)
                {
                    const void* src = static_cast<const std::uint8_t*>(tier.source[p]) + static_cast<std::size_t>(e) * tier.stride[p];
                    std::uint8_t* dst = base + tier.offset[p] + static_cast<std::size_t>(victim) * tier.stride[p];
                    (defer ? a_src : s_src).push_back(src);
                    (defer ? a_len : s_len).push_back(tier.stride[p]);
                    (defer ? a_dst : s_dst).push_back(dst);
                }
            }
            if (!s_src.empty() && !host_expert_io_read_slices(s_src.data(), s_len.data(), s_dst.data(),
                    static_cast<int>(s_src.size())))
            {
                // A failed read leaves those slots undefined: empty them, and
                // their routes run on the host from the mapping instead.
                for (int v : s_loaded)
                {
                    tier.slot_of[tier.expert_of[v]] = -1;
                    tier.expert_of[v] = -1;
                    tier.last_use[v] = 0;
                }
            }
            // The background batch starts once the reads the first group needs are in.
            if (!a_src.empty())
                host_expert_io_read_slices_async(a_src.data(), a_len.data(), a_dst.data(), static_cast<int>(a_src.size()));
        }

        static thread_local std::vector<std::int32_t> s_slots, s_slots_b;
        static thread_local std::vector<float> s_hot_w, s_hot_w_b;
        static thread_local std::vector<int> s_cold_count;
        s_slots.assign(routes, 0);
        s_hot_w.assign(routes, 0.0f);
        s_cold_count.assign(T, 0);
        const std::size_t routes_b = static_cast<std::size_t>(T) * hm.hot_b;
        s_slots_b.assign(routes_b, 0);
        s_hot_w_b.assign(routes_b, 0.0f);
        int first_cold = -1;
        cold_used = 0;
        for (int r = 0; r < T; ++r)
        {
            const std::int32_t* row = ids + static_cast<std::size_t>(r) * n_used;
            std::int32_t* row_slots = s_slots.data() + static_cast<std::size_t>(r) * n_used;
            std::int32_t* row_b = s_slots_b.data() + static_cast<std::size_t>(r) * hm.hot_b;
            int nb = 0;
            // A route that the tier does not hold (or whose slot is still being
            // read) still needs a valid slot for the accelerator's mul_mat_id, with
            // weight 0. It takes a slot no other route of this row uses (ggml-cuda's
            // batched MUL_MAT_ID breaks on an expert repeated within a token) and no
            // slot a background read is writing (0 x a half-written NaN is NaN).
            int next_free = 0;
            for (int k = 0; k < n_used; ++k)
            {
                const std::size_t i = static_cast<std::size_t>(r) * n_used + k;
                const int slot = tier.slot_of[row[k]];
                // A skipped route whose expert another row reads: its own slot, weight 0 (0 x a whole slot adds nothing).
                if (slot >= 0 && !is_deferred(slot)) { row_slots[k] = slot; s_hot_w[i] = s_skip_route[i] ? 0.0f : weights[i]; continue; }
                if (slot >= 0)
                {
                    row_b[nb] = slot;
                    s_hot_w_b[static_cast<std::size_t>(r) * hm.hot_b + nb] = s_skip_route[i] ? 0.0f : weights[i];
                    ++nb;
                }
                for (;;)
                {
                    // The graph hook only binds tiers with >= n_used slots, so a free
                    // one always exists; the wrap is a guard, never a duplicate path.
                    if (next_free >= tier.count) { next_free = 0; break; }
                    bool taken = is_deferred(next_free);
                    for (int j = 0; j < n_used && !taken; ++j)
                        taken = tier.slot_of[row[j]] == next_free;
                    for (int j = 0; j < k && !taken; ++j)
                        taken = row_slots[j] == next_free;
                    if (!taken) break;
                    ++next_free;
                }
                row_slots[k] = next_free++;
                if (slot >= 0) continue;          // deferred: computed in the second group
                if (s_skip_route[i]) continue;    // the tail skip: weight 0, nothing to compute
                ++s_cold_count[r];
                if (first_cold < 0) first_cold = row[k];
            }
            // The second group's unused entries: weight 0 on distinct slots of this
            // row's first group (just read there), every slot whole by then.
            for (int k = 0; k < n_used && nb < hm.hot_b; ++k)
            {
                const int slot = row_slots[k];
                if (s_hot_w[static_cast<std::size_t>(r) * n_used + k] == 0.0f) continue;
                bool dup = false;
                for (int j = 0; j < nb && !dup; ++j) dup = row_b[j] == slot;
                if (!dup) row_b[nb++] = slot;
            }
            for (int cand = 0; nb < hm.hot_b && cand < tier.count; ++cand)
            {
                bool dup = false;
                for (int j = 0; j < nb && !dup; ++j) dup = row_b[j] == cand;
                if (!dup) row_b[nb++] = cand;
            }
            cold_used = std::max(cold_used, s_cold_count[r]);
        }
#if defined(TSG_GGML_USE_METAL)
        if (hm.tsm_hot != nullptr)
        {
            // Every route the tier holds now (the window's reads above are complete): its slot; the rest -1, which
            // the host computes below.
            static thread_local std::vector<std::int32_t> s_tsm_slots;
            s_tsm_slots.resize(routes);
            for (std::size_t i = 0; i < routes; ++i) s_tsm_slots[i] = tier.slot_of[ids[i]];   // skipped: -1, no host route
            // A seamed pass enqueued this seam's kernels ahead: the plan is all they still need.
            if (tsm::seams_active())
                tsm::seams_write_plan(hm.hidden, hm.n_ff, T, n_used, s_tsm_slots.data(), weights);
            else if (!tsm::moe_encode(g_backend, tier, hm.moe_in, hm.tsm_hot, hm.hidden, hm.n_ff, T, n_used,
                    s_tsm_slots.data(), weights, hm.swiglu_limit))
                return false;
        }
        else
#endif
        {
        ggml_backend_tensor_set(hm.hot_slot, s_slots.data(), 0, routes * sizeof(std::int32_t));
        ggml_backend_tensor_set(hm.hot_weight, s_hot_w.data(), 0, routes * sizeof(float));
        if (hm.hot_scales != nullptr)
        {
            static thread_local std::vector<float> slot_scales;
            slot_scales.resize(hm.expert_scales.size() * tier.count);
            for (std::size_t i = 0; i < hm.expert_scales.size(); ++i)
            {
                float* values = slot_scales.data() + i * tier.count;
                if (hm.expert_scales[i] == nullptr)
                    std::fill_n(values, tier.count, 1.0f);
                else
                    for (int slot = 0; slot < tier.count; ++slot)
                    {
                        const int expert = tier.expert_of[slot];
                        values[slot] = expert >= 0 ? hm.expert_scales[i][expert] : 1.0f;
                    }
            }
            ggml_backend_tensor_set(hm.hot_scales, slot_scales.data(), 0, ggml_nbytes(hm.hot_scales));
        }
        }
        if (hm.hot_b > 0)
        {
            ggml_backend_tensor_set(hm.hot_slot_b, s_slots_b.data(), 0, routes_b * sizeof(std::int32_t));
            ggml_backend_tensor_set(hm.hot_weight_b, s_hot_w_b.data(), 0, routes_b * sizeof(float));
        }

        cold_ids.clear();
        cold_weights.clear();
        cold_pad.clear();
        if (cold_used == 0) return true;
        // Rows share one route count on the host kernels: pad a short row with a
        // cold expert it already reads (or the batch's first cold expert), weight 0.
        cold_ids.resize(static_cast<std::size_t>(T) * cold_used);
        cold_weights.assign(static_cast<std::size_t>(T) * cold_used, 0.0f);
        cold_pad.assign(static_cast<std::size_t>(T) * cold_used, 0);
        for (int r = 0; r < T; ++r)
        {
            const std::int32_t* row = ids + static_cast<std::size_t>(r) * n_used;
            int n = 0, pad = first_cold;
            for (int k = 0; k < n_used; ++k)
            {
                const int e = row[k];
                if (tier.slot_of[e] >= 0 || s_skip_route[static_cast<std::size_t>(r) * n_used + k]) continue;
                if (n == 0) pad = e;
                cold_ids[static_cast<std::size_t>(r) * cold_used + n] = e;
                cold_weights[static_cast<std::size_t>(r) * cold_used + n] = weights[static_cast<std::size_t>(r) * n_used + k];
                ++n;
            }
            for (; n < cold_used; ++n)
            {
                cold_ids[static_cast<std::size_t>(r) * cold_used + n] = pad;
                cold_pad[static_cast<std::size_t>(r) * cold_used + n] = 1;
            }
        }
        return true;
    }

#if defined(TSG_GGML_USE_METAL)
    // ---- Magnitude's prompt conveyor on unified memory --------------------------------------------------------------
    // magnitudedev/magnitude (Apache-2.0), inference/engine/executor/src/experts/watcher/scratch.rs and STUDY section 3: on
    // unified memory a prompt group reads only the union of its routed cold experts, each once, straight into GPU-visible
    // staging records (no RAM tier, no copy), half the staging at a time while the other half computes, from files reopened
    // with F_NOCACHE / F_RDAHEAD 0 by a pool of readers (ggml_ops_moe_expert_io.cpp's explicit reads).
    //
    // Here: a prompt span of a tiered layer (by default one of 128 rows or more of Q2_0 experts, where the window split and the
    // stream had run it) keeps its tier. The routes of the experts its slots hold (fixed or window) run
    // from the slots; the cold experts the span is likely to route were read ahead while the accelerator worked up to the
    // seam (moe_prompt_conveyor_prefetch, Magnitude's cross-layer prefetch for prompt groups), and the rest are read a group
    // at a time into one half of a staging buffer while the accelerator computes the passes before. Every route runs on
    // Strata's grouped expert GEMM (tsm conveyor_*); the span's most-routed cold experts seed the window for the decode after it.
    // Before, a span up to the window split (kHostMoeHotTierWindowMaxRows) read its misses into the window and computed the
    // tier's routes on MUL_MAT_ID (the rest streamed), and a wider one streamed the layer whole: the next layer's stacks staged into a buffer the size of a layer (~0.72 GB for Flash Next's
    // ISTA Q2_0), the experts the fixed slots hold copied over from them and the rest read from the file, then the GEMM over
    // all of it. Past the split the arithmetic is the stream's (the same kernels on the same rows of the same expert bytes, the
    // routes summed in route order once), so such a span answers bit for bit as it did; up to it the grouped GEMM's replaces
    // MUL_MAT_ID's. Formats the grouped GEMM does not take run the same passes on ggml-metal's MUL_MAT_ID
    // (conveyor_generic_pass) where TS_HOST_MOE_PROMPT_COLD=device asks for it, the old paths otherwise.
    // TS_HOST_MOE_PROMPT_COLD=0 keeps the old paths for every format.
    namespace
    {
        constexpr int kConveyorGroup = 32;   // cold experts a staging half holds (~44 MB of Flash Next's Q2_0)
        // The narrowest prompt span the conveyor takes by default (Q2_0 tiers): Flash Next on the M5 Pro, a 1,955-row span
        // conveyed against split through the window (ab/flashnext-abba).
        constexpr int kConveyorMinRows = 128;

        struct ConveyorStaging
        {
            ggml_backend_t backend = nullptr;
            ggml_backend_buffer_t buf = nullptr;
            std::size_t capacity = 0;
            void* pending[2] = {};   // the last pass that read each half (tsm handles)
            ggml_backend_buffer_t acc = nullptr;   // the MUL_MAT_ID passes' routes (conveyor_generic_pass)
            std::size_t acc_capacity = 0;
        };
        ConveyorStaging g_conveyor;
        std::mutex g_conveyor_mutex;

        // Magnitude's cross-layer speculative prefetch for prompt groups (STUDY section 3: an expert is read ahead when the
        // chance the group routes it, p = 1 - (1 - share)^(rows x routes a row), passes the break-even): while the accelerator
        // works through a conveyed span and the segments up to the next one, the next tiered layer's cold experts the span
        // will likely route are read into a buffer of their own, so its seam finds them in place and conveys only the rest.
        // One buffer: the next prefetch waits for the pass that read it (`reader`) before writing.
        struct ConveyorPrefetch
        {
            ggml_backend_t backend = nullptr;
            ggml_backend_buffer_t buf = nullptr;
            std::size_t capacity = 0;
            const void* gate = nullptr;        // the layer it reads for (its gate stack)
            std::vector<int> experts;          // what it holds, in buffer order
            std::size_t part_off[3] = {}, stride[3] = {};
            std::thread worker;
            bool ok = false;
            bool active = false;               // started for `gate` and not yet taken by its span
            void* reader = nullptr;            // the pass that last read the buffer (tsm handle)
            long long reads = 0, used = 0;     // experts read ahead, and of them routed (process totals)
        };
        ConveyorPrefetch g_conveyor_prefetch;
        constexpr double kPrefetchBreakEven = 0.5;    // read ahead at p >= this
        constexpr std::size_t kPrefetchMaxBytes = std::size_t(768) << 20;

        void conveyor_prefetch_join(ConveyorPrefetch& f)
        {
            if (f.worker.joinable()) f.worker.join();
        }

        void conveyor_settle_halves(ConveyorStaging& c)
        {
            for (void*& h : c.pending)
                if (h != nullptr) { tsm::wait_handle(h); tsm::release_handle(h); h = nullptr; }
        }

        std::size_t conveyor_align(std::size_t n) { return (n + 255) / 256 * 256; }
    }

    bool host_moe_tier_conveys_prompt(const MoeHotTier& tier, const HostMoeSegment& hm)
    {
        if (g_backend_type != BACKEND_TYPE_METAL || !tier.cpu_visible || tier.buffer == nullptr) return false;
        const int mode = tier.prompt_mode >= 0 ? tier.prompt_mode : moe_prompt_cold_mode();
        const int from = moe_stream_rows_threshold();
        if (mode == 0 || from <= 0 || hm.seq_len < from) return false;
        if (hm.up_data == nullptr || hm.activation != 0 || hm.has_expert_scales() || hm.up_scales != nullptr
            || hm.gate_bias != nullptr || hm.up_bias != nullptr || hm.down_bias != nullptr || hm.q8_nvfp4_activations)
            return false;
        if (hm.gate_ne0 != hm.hidden || hm.gate_ne1 != hm.n_ff || hm.up_ne0 != hm.hidden || hm.up_ne1 != hm.n_ff
            || hm.down_ne0 != hm.n_ff || hm.down_ne1 != hm.hidden)
            return false;
        if (tier.num_experts != hm.num_experts || tier.type[0] != hm.gate_type || tier.type[1] != hm.up_type
            || tier.type[2] != hm.down_type || tier.stride[0] != tier.stride[1]
            || tier.source[0] != hm.gate_data || tier.source[1] != hm.up_data || tier.source[2] != hm.down_data)
            return false;
        // By default where Strata's grouped GEMM takes the experts (Q2_0, measured on Flash Next) from kConveyorMinRows rows: the
        // window split below that. Other formats run every pass on ggml-metal's MUL_MAT_ID (conveyor_generic_pass), which no real
        // model has measured yet: only where asked for (TS_HOST_MOE_PROMPT_COLD=device, or a tier's test mode 3), past the
        // window's split (host_moe_tier_max_rows). TS_HOST_MOE_TIER_MAX_ROWS moves the split either way (tests).
        const char* e = std::getenv("TS_HOST_MOE_PROMPT_COLD");
        const bool asked = tier.prompt_mode == 3 || (e != nullptr && std::strcmp(e, "device") == 0);
        const bool grouped = tsm::moe_mm_supported(g_backend, hm.gate_type, hm.up_type, hm.down_type, hm.hidden, hm.n_ff,
                                                   hm.num_experts, hm.n_used);
        if (!asked && !grouped) return false;
        const bool split_set = std::getenv("TS_HOST_MOE_TIER_MAX_ROWS") != nullptr;
        const int widest_split = asked || split_set ? host_moe_tier_max_rows(tier) : kConveyorMinRows - 1;
        return hm.seq_len > widest_split;
    }

    namespace
    {
        // A pass's expert stacks as ggml tensors over the buffer they sit in: [ne0, ne1, slots] at base + off[p], expert s at
        // base + off[p] + s * stride[p].
        struct ConveyorPassWeights
        {
            ggml_backend_buffer_t buffer = nullptr;
            std::uint8_t* base = nullptr;
            std::size_t off[3] = {};
            int slots = 0;
        };

        // The span on ggml-metal's MUL_MAT_ID, for formats the grouped GEMM does not take: each pass's routes (one route a
        // row, its input row gathered) through gate and up, the clamps and SwiGLU, down and the route weight, written to the
        // route's row of `acc` (F32 [hidden, T * n_used]); then every row's routes summed in route order (the streamed
        // layer's aggregation: route 0 + route 1, then + route 2, ...) into moe_out. Asynchronous: the caller reads the next
        // group while a pass runs, then synchronizes before the next one (the passes share the MoE-stream allocator).
        bool conveyor_generic_pass(const HostMoeSegment& hm, ggml_backend_t backend, const ConveyorPassWeights& w,
                                   const std::vector<std::int32_t>& rows, const std::vector<std::int32_t>& slots,
                                   const std::vector<float>& wts, const std::vector<std::int32_t>& entries, ggml_tensor* acc)
        {
            const int R = static_cast<int>(rows.size());
            if (R == 0) return true;
            PooledContextHandle context;
            if (!context.init(ggml_tensor_overhead() * 48 + ggml_graph_overhead_custom(64, false) + 4096))
            {
                set_last_error("MoE prompt conveyor: graph context failed.");
                return false;
            }
            ggml_context* ctx = context.value;
            const std::int64_t ne[3][2] = { { hm.gate_ne0, hm.gate_ne1 }, { hm.up_ne0, hm.up_ne1 }, { hm.down_ne0, hm.down_ne1 } };
            const int types[3] = { hm.gate_type, hm.up_type, hm.down_type };
            ggml_tensor* wt[3];
            for (int p = 0; p < 3; ++p)
            {
                wt[p] = ggml_new_tensor_3d(ctx, static_cast<ggml_type>(types[p]), ne[p][0], ne[p][1], w.slots);
                if (ggml_backend_tensor_alloc(w.buffer, wt[p], w.base + w.off[p]) != GGML_STATUS_SUCCESS)
                {
                    set_last_error("MoE prompt conveyor: could not bind a pass's expert stacks.");
                    return false;
                }
            }
            ggml_tensor* rows_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
            ggml_tensor* ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, R);
            ggml_tensor* w_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, R);
            ggml_tensor* dst_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
            for (ggml_tensor* t : { rows_t, ids_t, w_t, dst_t }) { ggml_set_input(t); ggml_set_output(t); }
            ggml_tensor* x = ggml_view_2d(ctx, hm.moe_in, hm.hidden, hm.seq_len, static_cast<std::size_t>(hm.hidden) * sizeof(float), 0);
            ggml_tensor* cur = ggml_reshape_3d(ctx, ggml_get_rows(ctx, x, rows_t), hm.hidden, 1, R);
            ggml_tensor* gate = ggml_mul_mat_id(ctx, wt[0], cur, ids_t);
            ggml_tensor* up = ggml_mul_mat_id(ctx, wt[1], cur, ids_t);
            if (hm.swiglu_limit > 0.0f)
            {
                gate = ggml_clamp(ctx, gate, -INFINITY, hm.swiglu_limit);
                up = ggml_clamp(ctx, up, -hm.swiglu_limit, hm.swiglu_limit);
            }
            ggml_tensor* act = ggml_swiglu_split(ctx, gate, up);
            ggml_tensor* weighted = ggml_mul(ctx, ggml_mul_mat_id(ctx, wt[2], act, ids_t), w_t);   // [hidden, 1, R]
            ggml_tensor* written = ggml_set_rows(ctx, acc, ggml_reshape_2d(ctx, weighted, hm.hidden, R), dst_t);
            ggml_set_output(written);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 64, false);
            ggml_build_forward_expand(graph, written);
            if (!alloc_graph_moe_stream_gallocr(graph))
            {
                set_last_error("MoE prompt conveyor: could not allocate a pass's graph.");
                return false;
            }
            ggml_backend_tensor_set(rows_t, rows.data(), 0, rows.size() * sizeof(std::int32_t));
            ggml_backend_tensor_set(ids_t, slots.data(), 0, slots.size() * sizeof(std::int32_t));
            ggml_backend_tensor_set(w_t, wts.data(), 0, wts.size() * sizeof(float));
            ggml_backend_tensor_set(dst_t, entries.data(), 0, entries.size() * sizeof(std::int32_t));
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS)
            {
                set_last_error("MoE prompt conveyor: a pass's compute failed.");
                return false;
            }
            return true;
        }

        // Every row's routes of `acc` summed in route order into moe_out.
        bool conveyor_generic_end(const HostMoeSegment& hm, ggml_backend_t backend, ggml_tensor* acc)
        {
            PooledContextHandle context;
            if (!context.init(ggml_tensor_overhead() * (2 * hm.n_used + 8) + ggml_graph_overhead_custom(4 * hm.n_used + 16, false) + 4096))
            {
                set_last_error("MoE prompt conveyor: graph context failed.");
                return false;
            }
            ggml_context* ctx = context.value;
            const std::size_t row = static_cast<std::size_t>(hm.hidden) * sizeof(float);
            ggml_tensor* sum = nullptr;
            for (int k = 0; k < hm.n_used; ++k)
            {
                ggml_tensor* v = ggml_view_2d(ctx, acc, hm.hidden, hm.seq_len, row * hm.n_used, row * k);
                sum = sum == nullptr ? v : ggml_add(ctx, sum, v);
            }
            if (hm.n_used == 1) sum = ggml_cont(ctx, sum);
            ggml_tensor* out = ggml_view_2d(ctx, hm.moe_out, hm.hidden, hm.seq_len, row, 0);
            ggml_tensor* written = ggml_cpy(ctx, sum, out);
            ggml_set_output(written);
            ggml_cgraph* graph = ggml_new_graph_custom(ctx, 4 * hm.n_used + 16, false);
            ggml_build_forward_expand(graph, written);
            if (!alloc_graph_moe_stream_gallocr(graph) || tsg::compute_graph(backend, graph) != GGML_STATUS_SUCCESS)
            {
                set_last_error("MoE prompt conveyor: the routes' sum failed.");
                return false;
            }
            return true;
        }
    }

    bool host_moe_prompt_conveyor(const HostMoeSegment& hm, ggml_backend_t backend)
    {
        MoeHotTier* found = hm.prompt_tier;
        // A tensor of the seam the step's graph holds no memory for: the caller's path handles it (an untiered layer).
        if (found == nullptr || backend == nullptr || !host_moe_tensor_placed(hm.moe_out) || !host_moe_tensor_placed(hm.moe_in)
            || !host_moe_tensor_placed(hm.sel_ids) || !host_moe_tensor_placed(hm.weights))
            return false;
        MoeHotTier& tier = *found;
        const auto t0 = std::chrono::steady_clock::now();
        const int T = hm.seq_len, n_used = hm.n_used, n_exp = hm.num_experts;
        const std::size_t entries = static_cast<std::size_t>(T) * n_used;
        static thread_local std::vector<std::int32_t> ids;
        static thread_local std::vector<float> weights;
        ids.resize(entries);
        weights.resize(entries);
        ggml_backend_tensor_get(hm.sel_ids, ids.data(), 0, entries * sizeof(std::int32_t));
        ggml_backend_tensor_get(hm.weights, weights.data(), 0, entries * sizeof(float));
        for (std::int32_t e : ids) if (e < 0 || e >= n_exp) return false;
        // A read-ahead batch still writing window slots completes first; then nothing writes the slots during the span.
        tier_prefetch_settle(tier);
        tier.prefetched.clear();

        // Each expert's pass and its index there: held experts read their tier slot (pass 0); the cold ones, ascending, go
        // kConveyorGroup to a group, each group read into a staging half (passes 1..), each expert at its place in the group.
        static thread_local std::vector<int> count, local, pass_of;
        static thread_local std::vector<int> cold;
        count.assign(static_cast<std::size_t>(n_exp), 0);
        for (std::int32_t e : ids) ++count[static_cast<std::size_t>(e)];
        local.assign(static_cast<std::size_t>(n_exp), -1);
        pass_of.assign(static_cast<std::size_t>(n_exp), -1);
        cold.clear();
        // The experts read ahead for this layer (moe_prompt_conveyor_prefetch): a pass of their own, from the prefetch buffer.
        std::lock_guard<std::mutex> lock(g_conveyor_mutex);
        ConveyorPrefetch& f = g_conveyor_prefetch;
        conveyor_prefetch_join(f);
        const bool ahead = f.ok && f.gate == hm.gate_data && f.backend == backend && f.buf != nullptr
            && f.stride[0] == tier.stride[0] && f.stride[1] == tier.stride[1] && f.stride[2] == tier.stride[2];
        static thread_local std::vector<int> ahead_slot;   // per expert: its place in the prefetch buffer, or -1
        ahead_slot.assign(static_cast<std::size_t>(n_exp), -1);
        if (ahead)
            for (std::size_t j = 0; j < f.experts.size(); ++j) ahead_slot[static_cast<std::size_t>(f.experts[j])] = static_cast<int>(j);
        int held_experts = 0, ahead_experts = 0;
        std::size_t held_routes = 0;
        for (int e = 0; e < n_exp; ++e)
        {
            if (count[static_cast<std::size_t>(e)] == 0) continue;
            const int slot = tier.slot_of[static_cast<std::size_t>(e)];
            if (slot >= 0)
            {
                pass_of[static_cast<std::size_t>(e)] = 0;
                local[static_cast<std::size_t>(e)] = slot;
                ++held_experts;
                held_routes += static_cast<std::size_t>(count[static_cast<std::size_t>(e)]);
                continue;
            }
            if (ahead_slot[static_cast<std::size_t>(e)] >= 0)
            {
                pass_of[static_cast<std::size_t>(e)] = 1;
                local[static_cast<std::size_t>(e)] = ahead_slot[static_cast<std::size_t>(e)];
                ++ahead_experts;
                continue;
            }
            const int k = static_cast<int>(cold.size());
            pass_of[static_cast<std::size_t>(e)] = 2 + k / kConveyorGroup;
            local[static_cast<std::size_t>(e)] = k % kConveyorGroup;
            cold.push_back(e);
        }
        const int groups = (static_cast<int>(cold.size()) + kConveyorGroup - 1) / kConveyorGroup;
        if (ahead) { f.reads += static_cast<long long>(f.experts.size()); f.used += ahead_experts; }

        // The plan: the passes in order - the held experts (by slot), the ones read ahead (by place), then the cold groups
        // (each expert at its place in its group) - each expert's entries in route order padded to whole 16-row tiles:
        // moe_mm_encode's layout but for the order of the experts.
        constexpr int kTm = 16;
        static thread_local std::vector<std::vector<int>> by_pass;   // per pass: its experts in index order
        by_pass.assign(static_cast<std::size_t>(groups) + 2, {});
        for (int s2 = 0; s2 < tier.count; ++s2)
        {
            const int e = tier.expert_of[static_cast<std::size_t>(s2)];
            if (e >= 0 && count[static_cast<std::size_t>(e)] > 0) by_pass[0].push_back(e);
        }
        if (ahead)
            for (int e : f.experts)
                if (count[static_cast<std::size_t>(e)] > 0 && pass_of[static_cast<std::size_t>(e)] == 1) by_pass[1].push_back(e);
        for (int e : cold) by_pass[static_cast<std::size_t>(pass_of[static_cast<std::size_t>(e)])].push_back(e);
        // The staging: two halves of kConveyorGroup experts, each [gate | up | down] (each part one run).
        ConveyorStaging& c = g_conveyor;
        const std::size_t stride[3] = { tier.stride[0], tier.stride[1], tier.stride[2] };
        std::size_t part_off[3], half = 0;
        for (int p = 0; p < 3; ++p) { part_off[p] = half; half += conveyor_align(stride[p] * kConveyorGroup); }
        if (groups > 0 && (c.buf == nullptr || c.backend != backend || c.capacity < 2 * half))
        {
            conveyor_settle_halves(c);
            if (c.buf != nullptr) ggml_backend_buffer_free(c.buf);
            c.buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), 2 * half);
            c.capacity = c.buf != nullptr ? 2 * half : 0;
            c.backend = backend;
            const char* name = c.buf != nullptr ? ggml_backend_buft_name(ggml_backend_buffer_get_type(c.buf)) : nullptr;
            if (c.buf != nullptr && !(ggml_backend_buffer_is_host(c.buf)
                    || (name != nullptr && std::strncmp(name, "MTL", 3) == 0 && std::strstr(name, "_Private") == nullptr
                        && std::strstr(name, "_Mapped") == nullptr)))
            {
                ggml_backend_buffer_free(c.buf);
                c.buf = nullptr;
                c.capacity = 0;
            }
            if (c.buf == nullptr) return false;
        }
        auto* staging = c.buf != nullptr ? static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(c.buf)) : nullptr;
        const std::uint8_t* source[3] = { static_cast<const std::uint8_t*>(hm.gate_data),
            static_cast<const std::uint8_t*>(hm.up_data), static_cast<const std::uint8_t*>(hm.down_data) };
        double read_ms = 0;
        std::size_t read_bytes = 0;
        static thread_local std::vector<const void*> src;
        static thread_local std::vector<std::size_t> len;
        static thread_local std::vector<std::uint8_t*> dst;
        // Group g's experts read into staging half `base` (false: a read failed).
        // Magnitude's prompt groups seed the bank by rank: the span's most-routed cold experts (read ahead or conveyed) are copied
        // into the window slots the span does not read, the least recently used first, as their bytes arrive, so the decode steps
        // after a prompt find them in place - as the window split had left the prompt's misses there. A slot this span's held
        // pass reads is never one of them, and the plan above is built: the copies change what later steps read, not this span.
        static thread_local std::vector<int> seed_slot;     // per expert: the window slot it seeds, or -1
        seed_slot.assign(static_cast<std::size_t>(n_exp), -1);
        if (tier.count > tier.fixed)
        {
            static thread_local std::vector<int> victims;
            static thread_local std::vector<std::pair<int, int>> ranked;
            victims.clear();
            ranked.clear();
            for (int s2 = tier.fixed; s2 < tier.count; ++s2)
            {
                const int old = tier.expert_of[static_cast<std::size_t>(s2)];
                if (old < 0 || count[static_cast<std::size_t>(old)] == 0) victims.push_back(s2);
            }
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return tier.last_use[static_cast<std::size_t>(a)] < tier.last_use[static_cast<std::size_t>(b)]; });
            for (int e = 0; e < n_exp; ++e)
                if (count[static_cast<std::size_t>(e)] > 0 && pass_of[static_cast<std::size_t>(e)] >= 1)
                    ranked.emplace_back(count[static_cast<std::size_t>(e)], e);
            std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second); });
            const std::size_t n = std::min(victims.size(), ranked.size());
            for (std::size_t i = 0; i < n; ++i) seed_slot[static_cast<std::size_t>(ranked[i].second)] = victims[i];
        }
        auto* tier_base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
        int seeded = 0;
        // Expert e's gate / up / down bytes at parts[] (host-visible staging) into its window slot, if it seeds one.
        auto seed = [&](int e, const std::uint8_t* const parts[3]) {
            const int slot = seed_slot[static_cast<std::size_t>(e)];
            if (slot < 0) return;
            for (int p = 0; p < 3; ++p)
                std::memcpy(tier_base + tier.offset[p] + static_cast<std::size_t>(slot) * tier.stride[p], parts[p], tier.stride[p]);
            const int old = tier.expert_of[static_cast<std::size_t>(slot)];
            if (old >= 0) tier.slot_of[static_cast<std::size_t>(old)] = -1;
            tier.expert_of[static_cast<std::size_t>(slot)] = e;
            tier.slot_of[static_cast<std::size_t>(e)] = slot;
            tier.last_use[static_cast<std::size_t>(slot)] = ++tier.clock;
            ++seeded;
        };
        if (ahead)
        {
            auto* fb = static_cast<const std::uint8_t*>(ggml_backend_buffer_get_base(f.buf));
            for (int e : by_pass[1])
            {
                const std::size_t j = static_cast<std::size_t>(local[static_cast<std::size_t>(e)]);
                const std::uint8_t* parts[3] = { fb + f.part_off[0] + j * f.stride[0], fb + f.part_off[1] + j * f.stride[1],
                    fb + f.part_off[2] + j * f.stride[2] };
                seed(e, parts);
            }
        }
        auto read_group = [&](int g, std::uint8_t* base) {
            const std::vector<int>& members = by_pass[static_cast<std::size_t>(g) + 2];
            src.clear(); len.clear(); dst.clear();
            for (std::size_t j = 0; j < members.size(); ++j)
                for (int p = 0; p < 3; ++p)
                {
                    src.push_back(source[p] + static_cast<std::size_t>(members[j]) * stride[p]);
                    len.push_back(stride[p]);
                    dst.push_back(base + part_off[p] + j * stride[p]);
                    read_bytes += stride[p];
                }
            const auto tr = std::chrono::steady_clock::now();
            const bool done = host_expert_io_read_slices(src.data(), len.data(), dst.data(), static_cast<int>(src.size()));
            read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
            if (!done) { set_last_error("MoE prompt conveyor: reading a group's experts failed."); return false; }
            for (std::size_t j = 0; j < members.size(); ++j)
            {
                const std::uint8_t* parts[3] = { base + part_off[0] + j * stride[0], base + part_off[1] + j * stride[1],
                    base + part_off[2] + j * stride[2] };
                seed(members[j], parts);
            }
            return true;
        };
        const bool use_mm = tsm::moe_mm_supported(backend, hm.gate_type, hm.up_type, hm.down_type, hm.hidden, hm.n_ff,
                                                  hm.num_experts, hm.n_used);
        if (!use_mm)
        {
            // ggml-metal's MUL_MAT_ID (conveyor_generic_pass): each pass's routes one a row; the passes share the MoE-stream
            // allocator, so each waits for the one before it (the next group's reads overlap it).
            const std::size_t acc_bytes = static_cast<std::size_t>(hm.hidden) * entries * sizeof(float);
            if (c.acc == nullptr || c.acc_capacity < acc_bytes)
            {
                if (c.acc != nullptr) { sync_backend(backend); ggml_backend_buffer_free(c.acc); }
                c.acc = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), acc_bytes);
                c.acc_capacity = c.acc != nullptr ? acc_bytes : 0;
                if (c.acc == nullptr) { set_last_error("MoE prompt conveyor: the routes' accumulator could not be allocated."); return false; }
            }
            ContextHandle actx(ggml_init({ ggml_tensor_overhead() * 2 + 256, nullptr, true }));
            if (actx.value == nullptr) return false;
            ggml_tensor* acc = ggml_new_tensor_2d(actx.value, GGML_TYPE_F32, hm.hidden, static_cast<std::int64_t>(entries));
            if (ggml_backend_tensor_alloc(c.acc, acc, ggml_backend_buffer_get_base(c.acc)) != GGML_STATUS_SUCCESS) return false;
            static thread_local std::vector<std::int32_t> g_rows, g_slots, g_entries;
            static thread_local std::vector<float> g_wts;
            auto routes_of = [&](int pass) {
                g_rows.clear(); g_slots.clear(); g_entries.clear(); g_wts.clear();
                for (std::size_t i = 0; i < entries; ++i)
                {
                    const int e = ids[i];
                    if (pass_of[static_cast<std::size_t>(e)] != pass) continue;
                    g_rows.push_back(static_cast<std::int32_t>(i / static_cast<std::size_t>(n_used)));
                    g_slots.push_back(local[static_cast<std::size_t>(e)]);
                    g_entries.push_back(static_cast<std::int32_t>(i));
                    g_wts.push_back(weights[i]);
                }
            };
            bool ok = true;
            bool queued = false;
            auto launch = [&](int pass, const ConveyorPassWeights& w) {
                routes_of(pass);
                if (g_rows.empty()) return true;
                if (queued) sync_backend(backend);
                queued = conveyor_generic_pass(hm, backend, w, g_rows, g_slots, g_wts, g_entries, acc);
                return queued;
            };
            ConveyorPassWeights held_w;
            held_w.buffer = tier.buffer;
            held_w.base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier.buffer));
            for (int p = 0; p < 3; ++p) held_w.off[p] = tier.offset[p];
            held_w.slots = tier.count;
            ok = launch(0, held_w);
            if (ok && ahead && !by_pass[1].empty())
            {
                ConveyorPassWeights ahead_w;
                ahead_w.buffer = f.buf;
                ahead_w.base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(f.buf));
                for (int p = 0; p < 3; ++p) ahead_w.off[p] = f.part_off[p];
                ahead_w.slots = static_cast<int>(f.experts.size());
                ok = launch(1, ahead_w);
            }
            for (int g = 0; ok && g < groups; ++g)
            {
                std::uint8_t* base = staging + static_cast<std::size_t>(g % 2) * half;
                ok = read_group(g, base);   // overlaps the pass before; its half's last reader (g - 2) has completed
                if (!ok) break;
                ConveyorPassWeights gw;
                gw.buffer = c.buf;
                gw.base = base;
                for (int p = 0; p < 3; ++p) gw.off[p] = part_off[p];
                gw.slots = kConveyorGroup;
                ok = launch(2 + g, gw);
            }
            if (queued) sync_backend(backend);
            if (ok) ok = conveyor_generic_end(hm, backend, acc);
            if (!ok)
            {
                f.ok = f.active = false;
                return false;
            }
            if (f.gate == hm.gate_data) f.ok = f.active = false;
            moe_routing_count(hm.gate_data, n_exp, ids.data(), entries);
            tier.hits += static_cast<std::uint64_t>(held_experts);
            moe_prompt_cold_note(static_cast<long long>(entries - held_routes), static_cast<long long>(cold.size()) + ahead_experts,
                                 static_cast<long long>(read_bytes + static_cast<std::size_t>(ahead_experts) * (stride[0] + stride[1] + stride[2])));
            return true;
        }

        static thread_local std::vector<int> first_row;   // per expert: its first row
        first_row.assign(static_cast<std::size_t>(n_exp), 0);
        static thread_local std::vector<int> tile_range;  // per pass: first tile, then the end
        tile_range.assign(static_cast<std::size_t>(groups) + 3, 0);
        static thread_local std::vector<std::int32_t> tiles;
        tiles.clear();
        int rows = 0;
        for (std::size_t pass = 0; pass < by_pass.size(); ++pass)
        {
            tile_range[pass] = static_cast<int>(tiles.size() / 2);
            for (int e : by_pass[pass])
            {
                first_row[static_cast<std::size_t>(e)] = rows;
                const int n = count[static_cast<std::size_t>(e)], nt = (n + kTm - 1) / kTm;
                for (int t = 0; t < nt; ++t) { tiles.push_back(local[static_cast<std::size_t>(e)]); tiles.push_back(rows + t * kTm); }
                rows += nt * kTm;
            }
        }
        tile_range[by_pass.size()] = static_cast<int>(tiles.size() / 2);
        static thread_local std::vector<std::int32_t> tok, pos, fill;
        static thread_local std::vector<float> row_w;
        tok.assign(static_cast<std::size_t>(rows), -1);
        row_w.assign(static_cast<std::size_t>(rows), 0.0f);
        pos.resize(entries);
        fill.assign(static_cast<std::size_t>(n_exp), 0);
        for (std::size_t i = 0; i < entries; ++i)
        {
            const int e = ids[i];
            const int row = first_row[static_cast<std::size_t>(e)] + fill[static_cast<std::size_t>(e)]++;
            tok[static_cast<std::size_t>(row)] = static_cast<std::int32_t>(i / static_cast<std::size_t>(n_used));
            row_w[static_cast<std::size_t>(row)] = weights[i];
            pos[i] = row;
        }
        tsm::ConveyorPlan plan;
        plan.tok = tok.data(); plan.weight = row_w.data(); plan.pos = pos.data(); plan.tiles = tiles.data();
        plan.rows = rows; plan.n_tiles = static_cast<int>(tiles.size() / 2); plan.T = T; plan.hidden = hm.hidden;
        plan.n_ff = hm.n_ff; plan.n_used = n_used;

        if (!tsm::conveyor_begin(backend, hm.moe_in, plan)) return false;
        bool ok = true;
        void* held_pass = nullptr;
        if (tile_range[1] > tile_range[0])
        {
            tsm::ConveyorWeights w;
            w.buffer = tier.buffer;
            w.base = ggml_backend_buffer_get_base(tier.buffer);
            w.bytes = ggml_backend_buffer_get_size(tier.buffer);
            w.gate_off = tier.offset[0]; w.up_off = tier.offset[1]; w.down_off = tier.offset[2];
            w.gu_stride = tier.stride[0]; w.d_stride = tier.stride[2];
            held_pass = tsm::conveyor_pass(backend, w, tile_range[0], tile_range[1], hm.swiglu_limit);
            ok = held_pass != nullptr;
        }
        if (ok && tile_range[2] > tile_range[1])
        {
            tsm::ConveyorWeights w;
            w.buffer = f.buf;
            w.base = ggml_backend_buffer_get_base(f.buf);
            w.bytes = f.capacity;
            w.gate_off = f.part_off[0]; w.up_off = f.part_off[1]; w.down_off = f.part_off[2];
            w.gu_stride = f.stride[0]; w.d_stride = f.stride[2];
            void* pass = tsm::conveyor_pass(backend, w, tile_range[1], tile_range[2], hm.swiglu_limit);
            ok = pass != nullptr;
            if (f.reader != nullptr) tsm::release_handle(f.reader);
            f.reader = pass;   // the next prefetch writes the buffer once this pass has read it
        }
        // The cold groups: each read into a staging half once the pass before last (the half's previous reader) completes,
        // so each group's reads overlap the accelerator's work on the held routes and the group before it.
        for (int g = 0; ok && g < groups; ++g)
        {
            const int h = g % 2;
            if (c.pending[h] != nullptr) { tsm::wait_handle(c.pending[h]); tsm::release_handle(c.pending[h]); c.pending[h] = nullptr; }
            std::uint8_t* base = staging + static_cast<std::size_t>(h) * half;
            ok = read_group(g, base);
            if (!ok) break;
            tsm::ConveyorWeights w;
            w.buffer = c.buf;
            w.base = base;
            w.bytes = half;
            w.gate_off = part_off[0]; w.up_off = part_off[1]; w.down_off = part_off[2];
            w.gu_stride = stride[0]; w.d_stride = stride[2];
            c.pending[h] = tsm::conveyor_pass(backend, w, tile_range[static_cast<std::size_t>(g) + 2],
                                              tile_range[static_cast<std::size_t>(g) + 3], hm.swiglu_limit);
            ok = c.pending[h] != nullptr;
        }
        if (ok) ok = tsm::conveyor_end(backend, hm.moe_out);
        if (held_pass != nullptr) tsm::release_handle(held_pass);
        if (!ok)
        {
            // Nothing of the span may stay queued against the staging or the plan: the caller computes the layer another way.
            conveyor_settle_halves(c);
            tsm::wait_last();
            f.ok = f.active = false;   // nothing of the span's plan survives: what the buffer holds is read again if wanted
            return false;
        }
        if (f.gate == hm.gate_data) f.ok = f.active = false;   // taken (the buffer stays until its reader completes: f.reader)
        moe_routing_count(hm.gate_data, n_exp, ids.data(), entries);
        tier.hits += static_cast<std::uint64_t>(held_experts);
        // The cold experts' bytes the span read: its groups', and those of the experts it took from the read-ahead.
        moe_prompt_cold_note(static_cast<long long>(entries - held_routes), static_cast<long long>(cold.size()) + ahead_experts,
                             static_cast<long long>(read_bytes + static_cast<std::size_t>(ahead_experts) * (stride[0] + stride[1] + stride[2])));
        static const bool s_timing = []() { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] != '0'; }();
        if (s_timing)
        {
            std::fprintf(stderr, "[HOSTMOE-PROMPT-COLD] layer=%d rows=%d routes=%zu experts=%d | host 0 experts 0 routes 0.0 ms"
                " | device %zu experts %zu routes %.1f MiB %.1f ms | total %.1f ms | held %d experts %zu routes, read ahead %d "
                "of %zu, %d seeded into the window (conveyor, %d groups)\n", hm.layer, T, entries,
                held_experts + ahead_experts + static_cast<int>(cold.size()), cold.size() + static_cast<std::size_t>(ahead_experts),
                entries - held_routes, read_bytes / 1048576.0, read_ms,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), held_experts,
                held_routes, ahead_experts, ahead ? f.experts.size() : std::size_t(0), seeded, groups);
            std::fflush(stderr);
        }
        return true;
    }

    void moe_prompt_conveyor_prefetch(const HostMoeSegment& next, ggml_backend_t backend)
    {
        MoeHotTier* found = next.prompt_tier;
        if (found == nullptr || backend == nullptr || next.seq_len <= 0) return;
        std::lock_guard<std::mutex> lock(g_conveyor_mutex);
        ConveyorPrefetch& f = g_conveyor_prefetch;
        if (f.active && f.gate == next.gate_data) return;   // read ahead already (or reading)
        conveyor_prefetch_join(f);
        f.active = false;
        const MoeHotTier& tier = *found;
        const int n_exp = tier.num_experts;
        // The experts outside the slots, each with the chance the span routes it at least once, from this load's routing counts
        // (an expert's share with one route of prior each, so the first prompt reads as uniform routing): p = 1 - exp(-rows x
        // routes a row x share). Read ahead at the break-even or past it, the likeliest first, within kPrefetchMaxBytes.
        std::vector<std::uint64_t> counts;
        {
            std::lock_guard<std::mutex> count_lock(g_count_mutex);
            auto it = g_counts.find(next.gate_data);
            if (it != g_counts.end()) counts = it->second;
        }
        double total = 0;
        for (std::uint64_t v : counts) total += static_cast<double>(v);
        const double routes = static_cast<double>(next.seq_len) * next.n_used;
        std::vector<std::pair<double, int>> pick;
        for (int e = 0; e < n_exp; ++e)
        {
            if (tier.slot_of[static_cast<std::size_t>(e)] >= 0) continue;
            const double c = static_cast<std::size_t>(e) < counts.size() ? static_cast<double>(counts[static_cast<std::size_t>(e)]) : 0.0;
            const double share = (c + 1.0) / (total + n_exp);
            const double p = 1.0 - std::exp(-routes * share);
            if (p >= kPrefetchBreakEven) pick.emplace_back(p, e);
        }
        if (pick.empty()) return;
        std::sort(pick.begin(), pick.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        const std::size_t stride[3] = { tier.stride[0], tier.stride[1], tier.stride[2] };
        const std::size_t per = stride[0] + stride[1] + stride[2];
        std::size_t n = std::min(pick.size(), std::max<std::size_t>(1, kPrefetchMaxBytes / per));
        // The buffer: [gate | up | down] x n, each part one run (the grouped GEMM's addressing, as the staging halves).
        std::size_t off[3], bytes = 0;
        for (int p = 0; p < 3; ++p) { off[p] = bytes; bytes += conveyor_align(stride[p] * n); }
        // The last pass that read the buffer completes before it is rewritten or freed.
        if (f.reader != nullptr) { tsm::wait_handle(f.reader); tsm::release_handle(f.reader); f.reader = nullptr; }
        if (f.buf == nullptr || f.backend != backend || f.capacity < bytes)
        {
            if (f.buf != nullptr) ggml_backend_buffer_free(f.buf);
            f.buf = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), bytes);
            f.capacity = f.buf != nullptr ? bytes : 0;
            f.backend = backend;
            const char* name = f.buf != nullptr ? ggml_backend_buft_name(ggml_backend_buffer_get_type(f.buf)) : nullptr;
            if (f.buf != nullptr && !(ggml_backend_buffer_is_host(f.buf)
                    || (name != nullptr && std::strncmp(name, "MTL", 3) == 0 && std::strstr(name, "_Private") == nullptr
                        && std::strstr(name, "_Mapped") == nullptr)))
            {
                ggml_backend_buffer_free(f.buf);
                f.buf = nullptr;
                f.capacity = 0;
            }
            if (f.buf == nullptr) return;
        }
        f.experts.clear();
        for (std::size_t j = 0; j < n; ++j) f.experts.push_back(pick[j].second);
        std::sort(f.experts.begin(), f.experts.end());
        for (int p = 0; p < 3; ++p) { f.part_off[p] = off[p]; f.stride[p] = stride[p]; }
        f.gate = next.gate_data;
        f.ok = false;
        f.active = true;
        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(f.buf));
        const std::uint8_t* source[3] = { static_cast<const std::uint8_t*>(next.gate_data),
            static_cast<const std::uint8_t*>(next.up_data), static_cast<const std::uint8_t*>(next.down_data) };
        std::vector<const void*> src;
        std::vector<std::size_t> len;
        std::vector<std::uint8_t*> dst;
        for (std::size_t j = 0; j < n; ++j)
            for (int p = 0; p < 3; ++p)
            {
                src.push_back(source[p] + static_cast<std::size_t>(f.experts[j]) * stride[p]);
                len.push_back(stride[p]);
                dst.push_back(base + off[p] + j * stride[p]);
            }
        ConveyorPrefetch* fp = &f;
        f.worker = std::thread([fp, src = std::move(src), len = std::move(len), dst = std::move(dst)]() {
            fp->ok = host_expert_io_read_slices(src.data(), len.data(), dst.data(), static_cast<int>(src.size()));
        });
        // The flag the conveyor checks is set by the reader; f.ok was cleared above, so a failed read is never taken.
    }

    void moe_prompt_conveyor_release()
    {
        std::lock_guard<std::mutex> lock(g_conveyor_mutex);
        {
            ConveyorPrefetch& f = g_conveyor_prefetch;
            conveyor_prefetch_join(f);
            if (f.reader != nullptr) { tsm::wait_handle(f.reader); tsm::release_handle(f.reader); f.reader = nullptr; }
            if (f.buf != nullptr) ggml_backend_buffer_free(f.buf);
            f.buf = nullptr;
            f.capacity = 0;
            f.ok = f.active = false;
            f.gate = nullptr;
            f.experts.clear();
            static const bool s_timing = []() { const char* e = std::getenv("TS_HOST_MOE_TIMING"); return e != nullptr && e[0] != '0'; }();
            if (s_timing && f.reads > 0)
                std::fprintf(stderr, "[HOSTMOE-PROMPT-AHEAD] read ahead %lld experts, %lld of them routed (process totals)\n",
                    f.reads, f.used);
        }
        ConveyorStaging& c = g_conveyor;
        conveyor_settle_halves(c);
        if (c.acc != nullptr)
        {
            if (c.backend != nullptr) sync_backend(c.backend);
            ggml_backend_buffer_free(c.acc);
            c.acc = nullptr;
            c.acc_capacity = 0;
        }
        if (c.buf == nullptr) return;
        // The span's last passes (the combine reads no staging) are complete once the halves settled.
        ggml_backend_buffer_free(c.buf);
        c.buf = nullptr;
        c.capacity = 0;
        c.backend = nullptr;
    }
#else
    bool host_moe_tier_conveys_prompt(const MoeHotTier&, const HostMoeSegment&) { return false; }
    bool host_moe_prompt_conveyor(const HostMoeSegment&, ggml_backend_t) { return false; }
    void moe_prompt_conveyor_prefetch(const HostMoeSegment&, ggml_backend_t) {}
    void moe_prompt_conveyor_release() {}
#endif

    void moe_hot_tier_release()
    {
        moe_prompt_conveyor_release();
        std::lock_guard<std::mutex> lock(g_tier_mutex);
        const std::uint64_t swaps = g_adapt_swaps.exchange(0, std::memory_order_relaxed);
        if (tier_adapt_enabled())
        {
            const char* e = std::getenv("TS_MOE_TIER_STATS");
            if (e != nullptr && e[0] == '1')
                std::fprintf(stderr, "[moe-tier] adaptive slots: %llu swaps\n", static_cast<unsigned long long>(swaps));
        }
        for (auto& tier : g_tiers) free_tier(*tier);
        g_tiers.clear();
        g_tier_bytes = 0;
    }

    // Set while a model whose routing profile does not yet cover every layer runs a
    // plan that keeps some MoE layers on the accelerator: those layers have no host
    // seam, so their graphs hand their router ids to the counters instead.
    static std::atomic<bool> g_record_device_routes{false};
    bool moe_record_device_routes() { return g_record_device_routes.load(std::memory_order_relaxed); }
    void moe_set_record_device_routes(bool on) { g_record_device_routes.store(on, std::memory_order_relaxed); }

    void moe_routing_count(const void* gate_source, int num_experts, const std::int32_t* ids, std::size_t count)
    {
        if (gate_source == nullptr || ids == nullptr || num_experts <= 0 || count == 0) return;
        std::lock_guard<std::mutex> lock(g_count_mutex);
        auto& counts = g_counts[gate_source];
        if (counts.size() != static_cast<std::size_t>(num_experts)) counts.assign(num_experts, 0);
        for (std::size_t i = 0; i < count; ++i)
            if (ids[i] >= 0 && ids[i] < num_experts) ++counts[ids[i]];
    }

    void moe_hot_tier_drop_ranges(const HostRanges& ranges)
    {
        {
            std::lock_guard<std::mutex> lock(g_tier_mutex);
            for (auto it = g_tiers.begin(); it != g_tiers.end();)
            {
                auto& tier = **it;
                if (ranges.contains(tier.source[0]) || ranges.contains(tier.source[1]) || ranges.contains(tier.source[2]))
                {
                    g_tier_bytes -= ggml_backend_buffer_get_size(tier.buffer);
                    free_tier(tier);
                    it = g_tiers.erase(it);
                }
                else ++it;
            }
        }
        std::lock_guard<std::mutex> lock(g_count_mutex);
        for (auto it = g_counts.begin(); it != g_counts.end();)
            it = ranges.contains(it->first) ? g_counts.erase(it) : std::next(it);
    }

    void moe_hot_tier_on_drop(const void* ptr)
    {
        if (ptr == nullptr) return;
        {
            std::lock_guard<std::mutex> lock(g_tier_mutex);
            for (auto it = g_tiers.begin(); it != g_tiers.end();)
            {
                auto& tier = **it;
                if (tier.source[0] == ptr || tier.source[1] == ptr || tier.source[2] == ptr)
                {
                    g_tier_bytes -= ggml_backend_buffer_get_size(tier.buffer);
                    free_tier(tier);
                    it = g_tiers.erase(it);
                }
                else ++it;
            }
        }
        std::lock_guard<std::mutex> lock(g_count_mutex);
        g_counts.erase(ptr);
    }
}

// Give one host-offloaded layer accelerator expert slots: `count` fixed slots
// holding `experts` (most-routed first, no repeats) for the tier's lifetime,
// plus `window` slots the seams fill on demand. Returns 1 on success; 0 leaves
// the layer without a tier (every route keeps running on the host). Replaces
// an existing tier for the same gate address; call before graphs that use the
// layer are built, or drop them (TSGgml_InvalidateHostBuffer) first.
TSG_EXPORT int TSGgml_MoeHotTierRegister(
    void* gate, void* up, void* down,
    int gate_type, int up_type, int down_type,
    long long gate_bytes, long long up_bytes, long long down_bytes,
    int num_experts, const int* experts, int count, int window, int release_source)
{
    using namespace tsg;
    try
    {
        if (g_backend == nullptr || gate == nullptr || up == nullptr || down == nullptr
            || num_experts <= 0 || count < 0 || window < 0 || count + window <= 0
            || count + window > num_experts || (count > 0 && experts == nullptr)
            || gate_bytes <= 0 || up_bytes <= 0 || down_bytes <= 0
            || gate_bytes % num_experts || up_bytes % num_experts || down_bytes % num_experts)
        {
            set_last_error("MoE hot tier: invalid registration.");
            return 0;
        }
        moe_hot_tier_on_drop(gate);   // replace, and keep the counters keyed below fresh
        auto tier = std::make_unique<MoeHotTier>();
        tier->backend = g_backend;
        const int slots = count + window;
        void* source[3] = {gate, up, down};
        const int types[3] = {gate_type, up_type, down_type};
        const long long bytes[3] = {gate_bytes, up_bytes, down_bytes};
        std::size_t total = 0;
        for (int p = 0; p < 3; ++p)
        {
            if (types[p] < 0 || types[p] >= GGML_TYPE_COUNT)
            {
                set_last_error("MoE hot tier: unknown weight type.");
                return 0;
            }
            tier->source[p] = source[p];
            tier->type[p] = types[p];
            tier->stride[p] = static_cast<std::size_t>(bytes[p]) / num_experts;
            total = (total + 255) / 256 * 256;
            tier->offset[p] = total;
            // Backends may allocate more than the raw bytes (ggml-cuda pads the end of
            // a quantized matrix for its MMQ kernels): leave room after every part.
            constexpr std::size_t kPartSlack = std::size_t(1) << 20;
            total += tier->stride[p] * static_cast<std::size_t>(slots) + kPartSlack;
        }
        tier->num_experts = num_experts;
        tier->count = slots;
        tier->fixed = count;
        tier->slot_of.assign(num_experts, -1);
        tier->expert_of.assign(slots, -1);
        tier->last_use.assign(slots, 0);
        tier->step_used.assign(slots, 0);
        for (int s = 0; s < count; ++s)
        {
            const int e = experts[s];
            if (e < 0 || e >= num_experts || tier->slot_of[e] >= 0)
            {
                set_last_error("MoE hot tier: expert list has an out-of-range or repeated id.");
                return 0;
            }
            tier->slot_of[e] = s;
            tier->expert_of[s] = e;
        }
        tier->buffer = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(g_backend), total);
        if (tier->buffer == nullptr)
        {
            set_last_error("MoE hot tier: the accelerator could not allocate the compact expert buffer.");
            return 0;
        }
        ggml_backend_buffer_set_usage(tier->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // The window is filled from the host between segments, so it needs slots
        // the CPU can write in place: a host buffer, or Metal shared (unified)
        // memory. Elsewhere only the fixed slots are used.
        {
            const char* name = ggml_backend_buft_name(ggml_backend_buffer_get_type(tier->buffer));
            tier->cpu_visible = ggml_backend_buffer_is_host(tier->buffer)
                || (name != nullptr && std::strncmp(name, "MTL", 3) == 0 && std::strstr(name, "_Private") == nullptr
                    && std::strstr(name, "_Mapped") == nullptr);
            if (!tier->cpu_visible) tier->count = tier->fixed;
        }
        if (tier->count == 0)
        {
            set_last_error("MoE hot tier: no fixed experts and no host-writable window.");
            return 0;
        }

        auto* base = static_cast<std::uint8_t*>(ggml_backend_buffer_get_base(tier->buffer));
        if (tier->cpu_visible)
        {
            // Read the fixed experts straight into their slots (explicit reads
            // when the mapping is registered, otherwise copied from it).
            std::vector<const void*> src;
            std::vector<std::size_t> len;
            std::vector<std::uint8_t*> dst;
            for (int p = 0; p < 3; ++p)
                for (int s = 0; s < count; ++s)
                {
                    src.push_back(static_cast<const std::uint8_t*>(source[p])
                        + static_cast<std::size_t>(experts[s]) * tier->stride[p]);
                    len.push_back(tier->stride[p]);
                    dst.push_back(base + tier->offset[p] + static_cast<std::size_t>(s) * tier->stride[p]);
                }
            if (!src.empty() && !host_expert_io_read_slices(src.data(), len.data(), dst.data(), static_cast<int>(src.size())))
            {
                set_last_error("MoE hot tier: reading the fixed experts failed.");
                ggml_backend_buffer_free(tier->buffer);
                return 0;
            }
            if (release_source)
                for (std::size_t i = 0; i < src.size(); ++i) release_source_pages(src[i], len[i]);
        }
        else
        {
            // Fault the selected experts in on many threads first: a page fault per
            // 16 KB on one copying thread runs far below the SSD's rate.
            std::vector<std::pair<std::size_t, std::size_t>> ranges;
            for (int p = 0; p < 3; ++p)
            {
                ranges.clear();
                for (int s = 0; s < count; ++s)
                    ranges.emplace_back(static_cast<std::size_t>(experts[s]) * tier->stride[p], tier->stride[p]);
                std::sort(ranges.begin(), ranges.end());
                prefetch_mapped_ranges(static_cast<const std::uint8_t*>(source[p]), ranges);
                ggml_tensor view{};
                view.type = GGML_TYPE_I8;
                view.ne[0] = static_cast<std::int64_t>(tier->stride[p]) * slots;
                view.ne[1] = view.ne[2] = view.ne[3] = 1;
                view.nb[0] = 1; view.nb[1] = view.nb[2] = view.nb[3] = static_cast<std::size_t>(view.ne[0]);
                view.buffer = tier->buffer;
                view.data = base + tier->offset[p];
                for (int s = 0; s < count; ++s)
                {
                    const auto* src = static_cast<const std::uint8_t*>(source[p])
                        + static_cast<std::size_t>(experts[s]) * tier->stride[p];
                    tier_set_from_host(&view, src, static_cast<std::size_t>(s) * tier->stride[p], tier->stride[p]);
                    if (release_source) release_source_pages(src, tier->stride[p]);
                }
            }
        }
        std::lock_guard<std::mutex> lock(g_tier_mutex);
        g_tier_bytes += ggml_backend_buffer_get_size(tier->buffer);
        g_tiers.push_back(std::move(tier));
        return 1;
    }
    catch (const std::exception& e)
    {
        set_last_error(std::string("MoE hot tier: ") + e.what());
        return 0;
    }
}

// (fixed hits + window hits, window misses, routes left to the host) over every tier.
// hits, window reads, overflow steps, window reads done in the background.
TSG_EXPORT void TSGgml_MoeHotTierStats(long long* stats4)
{
    if (stats4 == nullptr) return;
    std::lock_guard<std::mutex> lock(tsg::g_tier_mutex);
    stats4[0] = stats4[1] = stats4[2] = stats4[3] = 0;
    for (const auto& t : tsg::g_tiers)
    {
        stats4[0] += static_cast<long long>(t->hits);
        stats4[1] += static_cast<long long>(t->misses);
        stats4[2] += static_cast<long long>(t->overflow);
        stats4[3] += static_cast<long long>(t->deferred);
    }
}

// Read-ahead counters since the process started: [0] experts read ahead, [1] of those a route used at the next
// step, [2] read-ahead reads that failed (their slots emptied). TS_MOE_TIER_PREFETCH sets the guesses a row.
TSG_EXPORT void TSGgml_MoeTierPrefetchStats(long long* stats3)
{
    if (stats3 == nullptr) return;
    stats3[0] = tsg::g_prefetch_reads_value();
    stats3[1] = tsg::g_prefetch_hits_value();
    stats3[2] = tsg::g_prefetch_failed_value();
}

// Free the tier of the layer whose gate stack is mapped at `gate` (null: every
// tier). The caller must already have dropped the graphs that bind it.
TSG_EXPORT void TSGgml_MoeHotTierRelease(const void* gate)
{
    tsg::host_expert_io_wait_async();   // a read-ahead may still write into the slots about to go
    if (gate == nullptr) { tsg::moe_hot_tier_release(); return; }
    std::lock_guard<std::mutex> lock(tsg::g_tier_mutex);
    for (auto it = tsg::g_tiers.begin(); it != tsg::g_tiers.end();)
    {
        if ((*it)->source[0] == gate)
        {
            tsg::g_tier_bytes -= ggml_backend_buffer_get_size((*it)->buffer);
            tsg::free_tier(**it);
            it = tsg::g_tiers.erase(it);
        }
        else ++it;
    }
}

// Process totals of MoE expert offload, monotonic across model unloads, for telemetry
// (tensorsharp.moe.* instruments). Touches no backend, only TensorSharp's own counters:
//   [0] routes the accelerator tiers held (fixed + window hits)
//   [1] routes whose expert a window slot read from storage first (window misses)
//   [2] routes computed by the host instead (tier overflow)
//   [3] window reads done in the background (verify overlap)
//   [4] adaptive slot swaps (TS_MOE_TIER_ADAPT)
//   [5] host expert kernel time, ns      [6] host expert kernel calls
//   [7] host-computed expert slots       [8] bytes the explicit expert I/O read
// Writes min(capacity, 9) values; returns the number written.
TSG_EXPORT int TSGgml_MoeOffloadCounters(long long* out, int capacity)
{
    if (out == nullptr || capacity <= 0) return 0;
    long long v[9] = {};
    {
        std::lock_guard<std::mutex> lock(tsg::g_tier_mutex);
        v[0] = static_cast<long long>(tsg::g_retired_hits);
        v[1] = static_cast<long long>(tsg::g_retired_misses);
        v[2] = static_cast<long long>(tsg::g_retired_overflow);
        v[3] = static_cast<long long>(tsg::g_retired_deferred);
        for (const auto& t : tsg::g_tiers)
        {
            v[0] += static_cast<long long>(t->hits);
            v[1] += static_cast<long long>(t->misses);
            v[2] += static_cast<long long>(t->overflow);
            v[3] += static_cast<long long>(t->deferred);
        }
    }
    v[4] = static_cast<long long>(tsg::g_adapt_swaps_total.load(std::memory_order_relaxed));
    tsg::host_moe_decode_counters(&v[5], &v[6], &v[7]);
    long long io[4] = {};
    TSGgml_HostExpertIoStats(io);
    v[8] = io[2];
    const int n = capacity < 9 ? capacity : 9;
    for (int i = 0; i < n; ++i) out[i] = v[i];
    return n;
}

// Test seam: the prompt-width cold-route split's mode (0 off, 1 split, 2 host, 3 device; -1 the process default) for the
// tier of the layer whose gate stack is mapped at `gate`. 1 when that tier exists.
TSG_EXPORT int TSGgml_MoeHotTierSetPromptMode(const void* gate, int mode)
{
    tsg::MoeHotTier* tier = tsg::moe_hot_tier_find(gate);
    if (tier == nullptr) return 0;
    tier->prompt_mode = mode < -1 || mode > 3 ? -1 : mode;
    return 1;
}

TSG_EXPORT long long TSGgml_MoeHotTierTotalBytes()
{
    std::lock_guard<std::mutex> lock(tsg::g_tier_mutex);
    return static_cast<long long>(tsg::g_tier_bytes);
}

// Routed-id counts the host seams saw for the layer whose gate weight is
// mapped at `gate`. Writes min(capacity, experts) counts; returns the number
// of experts counted (0 when the layer never reached a host seam).
TSG_EXPORT int TSGgml_MoeRoutingCounts(const void* gate, unsigned long long* counts, int capacity)
{
    std::lock_guard<std::mutex> lock(tsg::g_count_mutex);
    auto it = tsg::g_counts.find(gate);
    if (it == tsg::g_counts.end()) return 0;
    const int n = static_cast<int>(it->second.size());
    if (counts != nullptr)
        for (int i = 0; i < std::min(n, capacity); ++i) counts[i] = it->second[i];
    return n;
}

TSG_EXPORT void TSGgml_MoeRoutingRecordDevice(int on)
{
    tsg::moe_set_record_device_routes(on != 0);
}

// Count router ids a graph computed for an accelerator-resident layer (no host seam counts them): the shared
// runtime hands each resident layer's top-K ids to the counters while a profiling load records device routes.
TSG_EXPORT void TSGgml_MoeRoutingCount(const void* gate, int num_experts, const std::int32_t* ids, long long count)
{
    if (count > 0) tsg::moe_routing_count(gate, num_experts, ids, static_cast<std::size_t>(count));
}

TSG_EXPORT void TSGgml_MoeRoutingReset(const void* gate)
{
    std::lock_guard<std::mutex> lock(tsg::g_count_mutex);
    if (gate == nullptr) tsg::g_counts.clear();
    else tsg::g_counts.erase(gate);
}

#ifdef TSG_GGML_TEST_HOOKS
// Test hook: decode / verify routes the route tail skip dropped in this process (host_moe_split_hot_routes).
// Kept out of the production ABI manifest's TSG_EXPORT scan.
#ifndef TSG_TEST_EXPORT
#define TSG_TEST_EXPORT TSG_EXPORT
#endif
extern "C" TSG_TEST_EXPORT long long TSGgml_MoeTailSkippedRoutes()
{
    return tsg::moe_tail_skipped_routes();
}
#endif
