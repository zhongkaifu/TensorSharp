// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A gated delta-product layer (Mistral 5's recurrent layers), from its projections to its gated, normed output, for every sequence of a
// step as one node of TensorSharp's own (GraphFusion.DeltaProduct), and the commit of verify windows (GraphFusion.DeltaProductCommit), on
// ggml_metal (tsg_metal_delta_product.mm, tsm/kernels/tsg_delta_product.metal) and ggml_cuda (tsg_cuda_delta_product.cu). As ggml's ops a
// layer is some fifty nodes, which lay every update out as a row of a square delta net: of 3.9 s for a prompt of 1,735 rows on an M5 Pro,
// 1.9 s went into them; of 12.4 ms for a decode step on an A40, some 1.5 ms.
//
// Of a head, with the state S [64 values, 128 keys], a token decays S by g and makes three updates of it, then reads it:
//   S = g S;   S = S + b_u (v_u - S k_u) k_u^T for u = 1, 2, 3;   o = S q / sqrt(128),   y = rms_norm(o silu(z)) w
// where [q | k_1 k_2 k_3 | v_1 v_2 v_3] are the projections behind a causal convolution of four taps and a SiLU, q and the keys divided by
// sqrt(|x|^2 + eps), g = exp(softplus(alpha + dt) a) and b = sigmoid(beta).
//
// A verify window's row r needs S_r q_r, and S_r is S_-1 behind the updates of the rows up to it. Going back over them from x = q_r,
// c = b (k . x) is what an update adds of its value, x - c k what is left to read before it, and g x before the token's decay; so
// S_r q_r = S_-1 x + sum c v, and all rows take one pass over a state that stays as it was. The commit makes the kept rows' updates. The
// rows up to it are those that a row follows: in a window whose proposals branch, not all of the rows before it.
// (A prompt's scan with the state in registers, and the tokens of a head in order, follow DwarfStar's kernels for this model, MIT.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_backend;

enum tsg_delta_product_kind : std::int32_t
{
    // The queries [128 heads, rows], keys [384 heads, rows], values [192 heads, rows], the gate [64 heads, rows], alpha [heads, rows] and beta
    // [3 heads, rows] (F32 rows at any stride), the taps [4, channels], dt and a [heads], the norm's weight [64 heads] -> [64 heads, rows], then
    // what the passes over a prompt keep between them (metal_delta_product_rows). A sequence without saved planes moves its window and state on
    // past its rows; one with them is a verify window, which reads both and writes its planes and history. i0: heads. f0, f1: the output's and
    // the keys' eps. The object: a tsg_delta_product.
    TSG_DELTA_PRODUCT = 135,
    // Each sequence's state and window over the kept rows of its verify window -> [1].
    TSG_DELTA_PRODUCT_COMMIT = 136,
};

// Cells that a node reads or writes through its object: a state leaf and the byte they start at.
struct tsg_delta_product_cells
{
    ggml_tensor* leaf = nullptr;
    std::size_t offset = 0;
};

struct tsg_delta_product_sequence
{
    // The convolution's inputs [3, channels], oldest first (channels: the queries of every head, then each update's keys, then each update's
    // values); the state [128, 64, heads]; and of a verify window its saved planes (the convolution's outputs [channels, saved rows], the
    // decays' logs [heads, saved rows], the betas [3 heads, saved rows]) and its history [3 + rows, channels].
    tsg_delta_product_cells window, state, saved, history;
    // Of a verify window whose proposals branch: where the convolution finds each row's four inputs, oldest first, as columns of the history
    // (0 to 2: the inputs before the window; 3 + r: its row r), I32 [rows, 4]. The newest is the row's own, the one before it that of the row
    // it follows. In the commit of such a window: the rows it keeps, each following the one before, I32 [kept]. An input of the graph, which
    // the node reads when it runs; null for a chain.
    ggml_tensor* follows = nullptr;
    int rows = 1;
    int saved_rows = 0;   // the room of a saved plane
    int kept = 0;         // of a commit
    int path = -1;        // of a commit without a node: where the rows it keeps begin in the call's paths (-1: they are its first ones)
    bool is_window() const { return saved.leaf != nullptr; }
};

struct tsg_delta_product
{
    int heads = 0;
    float decay_min = 0.0f;   // the least log decay, where it is negative
    std::vector<tsg_delta_product_sequence> sequences;   // a step's, one after the other in its rows; a commit's: a sequence's window on one layer each
};

namespace tsg
{
constexpr std::int64_t kDeltaProductKeys = 128, kDeltaProductValues = 64, kDeltaProductUpdates = 3, kDeltaProductTaps = 4;
constexpr std::int64_t kDeltaProductWindow = 16;   // the most rows of a verify window
// The shape of the layers that the kernels take.
inline bool delta_product_takes(std::int64_t key_dim, std::int64_t value_dim, std::int64_t updates, std::int64_t taps, std::int64_t heads)
{
    return key_dim == kDeltaProductKeys && value_dim == kDeltaProductValues && updates == kDeltaProductUpdates && taps == kDeltaProductTaps
        && heads >= 1 && heads <= 256;
}

#if defined(TSG_GGML_USE_METAL)
// The kernels compile on this backend's device, and TS_METAL_STEP_KERNELS takes them (tsg_metal_step.h's METAL_STEP_DELTA_NET). They need no
// neural accelerators.
bool metal_delta_product_available(ggml_backend* backend);
// The rows [64 heads] a node has behind the outputs' for these sequences.
std::int64_t metal_delta_product_rows(const tsg_delta_product& step);
// Encodes one of the nodes behind what is already encoded. With `wait`, submits and waits. False (with the last error) when it could
// not be encoded.
bool metal_delta_product_run(ggml_backend* backend, ggml_tensor* node, bool wait);
// The commit of windows, which TSG_DELTA_PRODUCT_COMMIT is in a graph, without one: encoded in the open stream's command buffer or in
// one of its own. `paths` holds the rows that windows with a `path` keep.
bool metal_delta_product_commit(ggml_backend* backend, const tsg_delta_product& windows, float key_eps, const std::vector<std::int32_t>& paths);
// Diagnostics: the nodes encoded since the process started.
std::int64_t metal_delta_product_nodes();
#endif
#if defined(TSG_GGML_USE_CUDA)
// Launches one of the nodes on the stream of a ggml-cuda backend (a desc's cuda_compute).
void cuda_delta_product_run(ggml_tensor* node, ggml_backend* cuda_backend);
#endif
} // namespace tsg
