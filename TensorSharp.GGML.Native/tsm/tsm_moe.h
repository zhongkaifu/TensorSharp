// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// TensorSharp Metal (tsm): a tiered MoE layer's accelerator half - the routes its slots hold - computed by the grouped
// expert kernels ported from Strata (tsm/kernels, MIT, tsm/LICENSE-STRATA) instead of ggml-metal's MUL_MAT_ID. The work
// is encoded on ggml-metal's own command queue at the layer's host seam, so it runs after the segment that produced
// the layer's input and before the segment that reads its output, without a host round trip of its own: the queue
// orders it, and ggml-metal's buffers are hazard-tracked.
//
// Each distinct slot's gate/up/down rows are read once and applied to every row of the window that routes to it
// (ggml-metal reads them once per (row, route)): on an M5 Pro, ISTA Q2_0, the experts of a 1-row step cost 6.9 ms of
// GPU time through MUL_MAT_ID (89 GB/s) and 16.2 ms in a 4-row verify window.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_backend;
struct ggml_backend_buffer;

namespace tsg { struct MoeHotTier; }

namespace tsm
{
    // TS_METAL_MOE=0 keeps ggml's MUL_MAT_ID for the tier's routes.
    bool moe_enabled();

    // Whether the kernels take this tier's formats and shapes for a window of T rows on this backend.
    bool moe_supported(ggml_backend* backend, const tsg::MoeHotTier& tier, int hidden, int n_ff, int T, int n_used);

    // Encodes (and commits, without waiting) out[t] = sum over the held routes of row t, in route order, of
    // weight * down(silu(gate x_t) * up x_t), x = moe_in [hidden, T], out = [hidden, T] F32 (with swiglu_limit > 0 DeepSeek
    // V4.1's clamped SwiGLU: gate x_t <= limit, up x_t in [-limit, limit] before the product). slots[i] is route i's tier
    // slot, or -1 for a route the host computes. Both tensors must live in ggml-metal buffers. False with
    // set_last_error on a failure; nothing is committed then.
    bool moe_encode(ggml_backend* backend, const tsg::MoeHotTier& tier, const ggml_tensor* moe_in, ggml_tensor* out,
                    int hidden, int n_ff, int T, int n_used, const std::int32_t* slots, const float* weights,
                    float swiglu_limit = 0.0f);

    // ---- Seams on a shared event (Strata's host turns, metal/src/mtl_rt.mm run_graph_seg, over ggml's queue).
    //
    // A seamed pass otherwise ends each segment with a submit and a wait, and the accelerator idles while the host
    // wakes, reads the routes, encodes the held routes and the next segment and commits them. Here the segments are
    // enqueued ahead and each seam is a command buffer of its own on ggml-metal's queue:
    //
    //   xprep (reads moe_in: hazard tracking orders it after the segment) | signal A | wait B | moe_gu, moe_down over
    //   the routes the slots hold | wait C | the same over the rest | combine (writes `out`, which the next segment
    //   reads: orders it after)
    //
    // The host spins until A, reads the routes, writes the plan of the ones it can compute now and signals B; it waits
    // for the experts being read, computes the routes no slot holds into moe_out, plans the rest and signals C. Same
    // kernels, and the combine adds a row's routes in their own order: bit-identical to moe_encode.
    // TS_METAL_SEAM_EVENTS=0 keeps a submit and a wait per seam.
    bool seams_enabled(ggml_backend* backend);
    // Whether the host can read and write t in place (a shared ggml-metal buffer): a seam's host turn must not need a
    // blit, which would queue behind the pass's own waits.
    bool seams_host_visible(const ggml_tensor* t);
    // Starts a pass of n_seams seams on this thread; false (with the last error) when the event cannot be made.
    bool seams_begin(ggml_backend* backend, int n_seams);
    // Whether this thread is inside a seamed pass (the route split writes the plan instead of encoding).
    bool seams_active();
    // Enqueues seam `seam`'s command buffer, right after the segment that ends at it.
    bool seams_enqueue(int seam, const tsg::MoeHotTier& tier, const ggml_tensor* moe_in, const ggml_tensor* sel_ids,
                       const ggml_tensor* weights, ggml_tensor* out, int hidden, int n_ff, int T, int n_used,
                       float swiglu_limit = 0.0f);
    // Spins until the accelerator has finished the segment before `seam`, whose host turn then runs; false when a
    // command buffer failed.
    bool seams_wait(int seam);
    // The current seam's routes whose slots are whole now (slots[i], -1: not yet): their kernels run while the host waits
    // for the others' experts. Once a seam, before seams_write_plan.
    void seams_release_held(int hidden, int n_ff, int T, int n_used, const std::int32_t* slots, const float* weights);
    // The current seam's plan (slots[i] = route i's tier slot, or -1), staged until the host releases the seam.
    void seams_write_plan(int hidden, int n_ff, int T, int n_used, const std::int32_t* slots, const float* weights);
    // The current seam's host routes are in moe_out: its plan is written and its kernels, and then the next segment,
    // run.
    void seams_release_out();
    // Ends the pass. `failed`: releases every wait still pending so the queue drains (the results are void).
    void seams_end(bool failed);
    // Passes that ran to the end in this process (a test proves the path engaged).
    long long seams_pass_count();

    // Fill a graph's F16 input from its causal descriptor on the queue that runs the graph.
    bool causal_mask_encode(ggml_backend* backend, ggml_tensor* mask, int start, int floor, int block_size);

    // ---- A GDN layer's recurrence for a prompt chunk (tsm/kernels/tsm_gdn_prompt.metal, ported from Strata's
    // gdn_prompt.metal): conv + SiLU + q/k L2 norms + gates, the state scan, the gated RMS norm - three dispatches in
    // place of ggml's transpose, concat, ssm_conv, q/k/v copies, head repeat, gated delta net and norm. The span cuts
    // its graph after the layer's input projections and encodes these on ggml-metal's queue between the two segments
    // (hazard tracking orders them); the conv history and the recurrent state (ggml's layout) are updated in place.
    // TS_METAL_GDN_PROMPT=0 keeps ggml's ops.
    struct GdnPromptIO
    {
        const ggml_tensor* qkv = nullptr;      // [channels, T]: q | k | v
        const ggml_tensor* z = nullptr;        // [h_v * 128, T]
        const ggml_tensor* alpha = nullptr;    // [h_v, T]
        const ggml_tensor* beta = nullptr;     // [h_v, T]
        const ggml_tensor* conv_w = nullptr;   // [4, channels]
        const ggml_tensor* dt = nullptr;       // [h_v]
        const ggml_tensor* a = nullptr;        // [h_v]
        const ggml_tensor* norm_w = nullptr;   // [128]
        ggml_tensor* conv_state = nullptr;     // [3, channels], updated in place
        ggml_tensor* ssm_state = nullptr;      // [128, 128, h_v], updated in place
        ggml_tensor* y = nullptr;              // [h_v * 128, T], written
        int T = 0, h_k = 0, h_v = 0, channels = 0;
        float eps = 0.0f;
    };
    // Whether the kernels take this layer's shapes (128-wide heads, a 4-tap conv) on this backend.
    bool gdn_prompt_supported(ggml_backend* backend, int head_k_dim, int head_v_dim, int h_k, int h_v, int d_conv);
    // Encodes and commits (without waiting) the layer's three passes. False with set_last_error on a failure.
    bool gdn_prompt_encode(ggml_backend* backend, const GdnPromptIO& io);
    // Prompt chunks whose GDN layers ran on these kernels (a test proves the path engaged).
    long long gdn_prompt_count();

    // ---- A prompt chunk's hyper-connection element-wise passes (tsm/kernels/tsm_hc_prompt.metal, after Strata's
    // gr_epi_up / gr_norm_h): one pass each in place of ggml's chains, encoded between graph segments like the GDN
    // kernels. Tensors F32 and contiguous. TS_METAL_HC_PROMPT=0 keeps ggml's ops.
    bool hc_prompt_supported(ggml_backend* backend);
    // mixed [n, T] = (sum over the hc streams of xn * sigmoid(G)) / hc; xn and G [hc * n, T].
    bool hc_mix_encode(ggml_backend* backend, const ggml_tensor* xn, const ggml_tensor* G, ggml_tensor* mixed,
                       int n_embd, int hc, int T);
    // out [hc * n, T] = res + b (x) 2 sigmoid(inject / hc); b [n, T], inject [hc, T]; out may be res.
    bool hc_scatter_encode(ggml_backend* backend, const ggml_tensor* res, const ggml_tensor* b, const ggml_tensor* inject,
                           ggml_tensor* out, int n_embd, int hc, int T);
    // Hyper-connection passes that ran on these kernels (a test proves the path engaged).
    long long hc_prompt_count();

    // ---- A QSA layer's cell selection for a prompt chunk (tsm/kernels/tsm_qsa_prompt.metal): the per-token block
    // scores (relu, head sum, bias) and a radix select of the `width` best allowed cells, written as the attention
    // mask, in place of ggml's gather of every cell's score, two transposes and a top-k sort over [cells, T].
    // scores F32 [B, H, T], bias F32 [B, T], cell_blocks I32 [cells], masks F16 [cells, T]. Cutoff ties are taken
    // lowest cell first. TS_METAL_QSA_SELECT=0 keeps ggml's ops.
    // mask_out (F16 [cells, T]) and / or idx (I32 [width, T], each token's chosen cells ascending) with cnt (I32 [T]);
    // either may be null.
    bool qsa_select_supported(ggml_backend* backend);
    bool qsa_select_encode(ggml_backend* backend, const ggml_tensor* scores, const ggml_tensor* bias,
                           const ggml_tensor* cell_blocks, const ggml_tensor* mask_in, ggml_tensor* mask_out,
                           ggml_tensor* idx, ggml_tensor* cnt, int T, int n_cells, int n_blocks, int heads, int width);
    // Selections that ran on these kernels (a test proves the path engaged).
    long long qsa_select_count();

    // ---- A QSA layer's attention for a prompt chunk over each token's chosen cells only (tsm_qsa_attn), instead of
    // every cell of the window: one threadgroup per (token, kv head), the kv head's query heads as the rows of the
    // products. q F32 [D, T, H]; k, v the F16 caches [D, cells, kv heads] (any row / head strides); idx and cnt from
    // qsa_select_encode; mask_in F16 [cells, T] (each chosen cell's own mask value is added); out F32 [D, H, T] (ggml's
    // flash-attention layout). D = 256, up to 16 query heads a kv head. TS_METAL_QSA_ATTN=0 keeps ggml's flash
    // attention; TS_METAL_QSA_ATTN_MIN_CELLS (default 8192 on the tensor API, 12288 otherwise) is the narrowest window.
    bool qsa_attn_supported(ggml_backend* backend, int head_dim, int n_head, int n_head_kv, int kv_type, int n_cells);
    // Whether it runs on the Metal 4 tensor API here (tsm_qsa_attn_mm: an M5-class device; TS_METAL_QSA_ATTN_MM=0 keeps
    // the simdgroup kernel). The default window threshold is 8192 cells then, 12288 otherwise.
    bool qsa_attn_tensor_api(ggml_backend* backend);
    bool qsa_attn_encode(ggml_backend* backend, const ggml_tensor* q, const ggml_tensor* k, const ggml_tensor* v,
                         const ggml_tensor* idx, const ggml_tensor* cnt, const ggml_tensor* mask_in, ggml_tensor* out,
                         int T, int n_head, int n_head_kv, int n_cells, int width, float scale);
    long long qsa_attn_count();
    // A selection given as its attention mask (F16 [cells, T]: the chosen cells finite, the rest -inf) as
    // qsa_attn_encode's lists: idx I32 [width, T], each token's finite cells ascending, and cnt I32 [T].
    bool qsa_compact_encode(ggml_backend* backend, const ggml_tensor* mask, ggml_tensor* idx, ggml_tensor* cnt,
                            int T, int n_cells, int width);
    // A compatible TOP_K_MASK can provide the same ordered cells from its inputs, without allocating its result.
    bool qsa_compact_picks_supported(const ggml_tensor* selection);
    bool qsa_compact_picks_encode(ggml_backend* backend, const ggml_tensor* selection, ggml_tensor* idx,
                                  ggml_tensor* cnt, int width);
    // The narrowest window qsa_attn_supported takes, for tests (0: the default and TS_METAL_QSA_ATTN_MIN_CELLS).
    void qsa_attn_set_min_cells(int cells);

    // A prompt chunk's routed experts on Strata's grouped GEMM (tsm/kernels/tsm_moe_mm.metal, the Metal 4 tensor API):
    // the (token, expert) entries sorted by expert into 16-row tiles, gate+up+SwiGLU in one pass, down, then each
    // token's weighted sum in route order. Q2_0 gate/up/down stacks in one Metal buffer; TS_METAL_MOE_MM=0 turns it off.
    bool moe_mm_enabled();
    bool moe_mm_supported(ggml_backend* backend, int gate_type, int up_type, int down_type, int hidden, int n_ff,
                          int n_expert, int n_used);
    // x / out F32 [hidden, T]; ids I32 and wts F32 [n_used, T]; gate / up [hidden, n_ff, n_expert], down [n_ff, hidden,
    // n_expert]. wait: return only once the output is written. swiglu_limit > 0: DeepSeek V4.1's clamped SwiGLU (gate <=
    // limit, up in [-limit, limit] before silu(gate) * up). False with the last error set.
    bool moe_mm_encode(ggml_backend* backend, const ggml_tensor* x, const ggml_tensor* ids, const ggml_tensor* wts,
                       const ggml_tensor* gate, const ggml_tensor* up, const ggml_tensor* down, ggml_tensor* out,
                       int T, int hidden, int n_ff, int n_expert, int n_used, bool wait, float swiglu_limit = 0.0f);
    long long moe_mm_count();

    // ---- A tiered layer's prompt span on the same grouped GEMM, its cold experts conveyed (Magnitude's prompt conveyor on
    // unified memory; ggml_ops_moe_hot_tier.cpp host_moe_prompt_conveyor plans it). The host lays the span's (token, route)
    // entries out as moe_mm_encode's plan would - each expert's entries in route order, padded to 16-row tiles - but with
    // the experts in passes: first the ones the tier's slots hold, then the cold ones a group at a time, each tile naming
    // its expert's index in the weights its pass reads (a tier slot, or a staging slot the host has just read the expert
    // into). Each route's products are moe_mm_encode's (the same kernels on the same rows of the same expert bytes) and the
    // combine sums every route of a row in route order once all passes ran, so the span answers bit for bit as moe_mm_encode
    // over the layer's whole stacks.
    struct ConveyorPlan
    {
        const std::int32_t* tok = nullptr;     // [rows] each row's token, -1 on a padding row
        const float* weight = nullptr;         // [rows] each row's route weight
        const std::int32_t* pos = nullptr;     // [T * n_used] each entry's row
        const std::int32_t* tiles = nullptr;   // [2 * n_tiles] (expert index in its pass's weights, first row): conveyor_tiles
        int rows = 0, n_tiles = 0, T = 0, hidden = 0, n_ff = 0, n_used = 0;
    };
    // The kernels a span's formats run on, by the 16-row subtiles of one expert that share a tile: 1 for Q2_0 (mm_gu3 / mm_down3,
    // each decoding its weights), 4 for gate = up and down of IQ2_XXS, IQ2_XS or IQ1_M (mm_gu6 / mm_down6: the tile's
    // subtiles multiply one decode), 0 for formats none takes. conveyor_supported: and the device runs them at these shapes.
    int conveyor_group(int gate_type, int up_type, int down_type);
    bool conveyor_supported(ggml_backend* backend, int gate_type, int up_type, int down_type, int hidden, int n_ff,
                            int n_expert, int n_used);
    // Appends the tiles of an expert with `entries` routes at `index` of its pass's weights, from row `rows` on (moved past
    // them).
    inline void conveyor_tiles(int index, int entries, int group, int& rows, std::vector<std::int32_t>& tiles)
    {
        for (int left = (entries + 15) / 16; left > 0; left -= group)
        {
            const int n = left < group ? left : group;
            tiles.push_back(group > 1 ? index | (n << 16) : index);
            tiles.push_back(rows);
            rows += 16 * n;
        }
    }
    // A pass's weights: gate / up / down rows of `type` in one ggml-metal buffer, expert e's at base + {gate, up, down}_off +
    // e * {gu, gu, d}_stride. base is the host-visible address inside `buffer` the offsets count from.
    struct ConveyorWeights
    {
        ggml_backend_buffer* buffer = nullptr;
        const void* base = nullptr;
        std::size_t bytes = 0;   // from base: the extent the pass may read
        std::size_t gate_off = 0, up_off = 0, down_off = 0, gu_stride = 0, d_stride = 0;
        int type[3] = { 42, 42, 42 };
    };
    // Writes the plan and commits the gather of x (F32 [hidden, T], a ggml-metal tensor) into the span's fp16 rows. False
    // with the last error set (nothing is committed then).
    bool conveyor_begin(ggml_backend* backend, const ggml_tensor* x, const ConveyorPlan& plan);
    // Host-visible bytes of one ggml-metal buffer the accelerator copies into another once a pass has read them.
    struct ConveyorCopy
    {
        ggml_backend_buffer* from_buffer = nullptr;
        const void* from = nullptr;
        ggml_backend_buffer* to_buffer = nullptr;
        void* to = nullptr;
        std::size_t bytes = 0;
    };
    // Commits the gate/up and down GEMMs of tiles [tile_begin, tile_end) on `w`, then `copies`; returns the retained command
    // buffer (wait_handle / release_handle), or null with the last error set.
    void* conveyor_pass(ggml_backend* backend, const ConveyorWeights& w, int tile_begin, int tile_end, float swiglu_limit,
                        const std::vector<ConveyorCopy>* copies = nullptr);
    // Commits the combine into out (F32 [hidden, T], a ggml-metal tensor): each row's routes in route order. Without a wait:
    // ggml-metal's queue runs it before the next segment, which reads out.
    bool conveyor_end(ggml_backend* backend, ggml_tensor* out);
    long long conveyor_count();

    // Drops moe_mm_encode's scratch (~0.8 GB at a 4096-row chunk of Flash Next): called once a prompt pass is done, so
    // decode does not carry it.
    void moe_mm_release();
    // Waits for the last command buffer a tsm encoder committed (ggml's synchronize does not cover them).
    void wait_last();

    // Copies srcs[i] into dsts[i] (the same byte counts, Metal buffers) in one blit pass on ggml-metal's queue, behind the
    // work already committed there, without waiting: the speculative state snapshot before a verify window, which a host
    // copy made wait for the accelerator and then memcpy ~115 MB (Flash Next, ~2 ms a step). Returns a retained handle
    // of its command buffer, or null with the last error set (the caller copies on the host then).
    void* copy_async(ggml_backend* backend, const ggml_tensor* const* srcs, const ggml_tensor* const* dsts, int n);
    // Waits for a copy_async handle's copies to complete; release_handle drops it (null is a no-op for both).
    void wait_handle(void* handle);
    bool handle_done(void* handle);       // its command buffer has completed (null: true)
    double handle_gpu_ms(void* handle);   // waits, then its command buffer's time on the accelerator
    void release_handle(void* handle);

    // ---- A prompt chunk's hyper-connection read in one pass on the matrix units (tsm/kernels/tsm_hc_read.metal, after
    // Strata's gr_norm_h / gemm_f16 / gr_epi_down / gemm_hc_up): xn = rms_norm(each stream) * gamma in fp16, the down
    // projection and the injection weights in one GEMM, silu(down / hc), and the up projection whose epilogue mixes
    // the streams, in place of ggml's norm, three matmuls and element-wise passes. The weights are dequantized to fp16
    // a chunk. TS_METAL_HC_READ=0 keeps the ggml path.
    struct HcReadIO
    {
        const ggml_tensor* res = nullptr;       // F32 [n_embd * hc, T], the residual (read only)
        const ggml_tensor* gamma = nullptr;     // F32 [n_embd * hc]
        const ggml_tensor* w_down = nullptr;    // [n_embd * hc, lr]
        const ggml_tensor* w_inject = nullptr;  // [n_embd * hc, hc]
        const ggml_tensor* w_up = nullptr;      // [lr, n_embd * hc]
        ggml_tensor* mixed = nullptr;           // F32 [n_embd, T], written
        ggml_tensor* inject = nullptr;          // F32 [hc, T], written
        int T = 0, n_embd = 0, hc = 0, lr = 0;
        float eps = 0.0f;
    };
    // Whether the kernels take these weight types (F32, F16, BF16, Q8_0) and shapes on this backend.
    bool hc_read_supported(ggml_backend* backend, int down_type, int inject_type, int up_type, int n_embd, int hc, int lr);
    bool hc_read_encode(ggml_backend* backend, const HcReadIO& io);
    long long hc_read_count();

    // ---- The end of a DFlash2 draft (tsm/kernels/tsm_df_tail.metal): the target's q5_K output head over the block's
    // proposal rows on the matrix units, the top-16 of each row, and the candidate selector's transition lattice over
    // q4_K codebooks of rank 256, in one command buffer behind the draft graph on ggml-metal's queue, in place of
    // ggml's per-row head, a vocabulary-wide top-k and the selector's small ops. The outputs are the ggml path's: the
    // candidates [gamma][16] and the lattice (16 anchor scores, then a [16 predecessor][16 candidate] matrix per later
    // position). TS_METAL_DF_TAIL=0 keeps the ggml path.
    struct DfTailIO
    {
        const ggml_tensor* h = nullptr;      // F32 [hidden, rows], the final normed rows; the proposals are rows 1..gamma
        const ggml_tensor* ph = nullptr;     // F32 [rank, gamma], the selector's hidden projection (scaled)
        const ggml_tensor* head = nullptr;   // q5_K [hidden, vocab]
        const ggml_tensor* pred = nullptr;   // q4_K [rank, vocab], the predecessor codebook
        const ggml_tensor* succ = nullptr;   // q4_K [rank, vocab], the successor codebook
        int gamma = 0, anchor = 0;
        float head_scale = 1.0f, pred_scale = 1.0f, succ_scale = 1.0f, logit_scale = 1.0f, softcap = 0.0f;
        int* cand_out = nullptr;             // host [gamma * 16]
        float* scores_out = nullptr;         // host [16 + 16 * 16 * (gamma - 1)]
        float* logits_out = nullptr;         // optional host [gamma * vocab] (the probe)
    };
    bool df_tail_enabled();
    bool df_tail_supported(ggml_backend* backend, int head_type, int hidden, int vocab, int rank, int top_k,
                           int pred_type, int succ_type, int gamma);
    // Encodes and commits the tail, waits for it, and copies the outputs to the host arrays.
    bool df_tail_run(ggml_backend* backend, const DfTailIO& io);
    long long df_tail_count();
}
