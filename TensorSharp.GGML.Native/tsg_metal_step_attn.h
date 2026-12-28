// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The attention of a step of few rows on ggml_metal, over dense caches: from the projections of a layer to its gated output, for
// every sequence of the step as one node of TensorSharp's own (GraphFusion.StepAttention), over all the cells of a row or those that a
// layer with an index of its blocks selects for it; the same of a drafter's block over its rings (GraphFusion.RingStepAttention), and
// rows' keys and values into them alone (GraphFusion.RingKeys); and the keys of an index (GraphFusion.BatchedQsaKeys). As ggml's ops
// they are some fifteen nodes, twice as many with a selection and most of them again for every sequence, and the few rows' scores and
// sums run on the shader cores; the kernels (tsm/kernels/tsg_step_attn.metal) multiply on the neural accelerators of an M5-class GPU.
// The output is the ops' to about 3e-4 of its size, what the halves that the kernels and ggml-metal's flash attention both multiply
// leave of it. A sequence alone in its step has a row's bits depend neither on the other rows nor on their number, and a row that a
// selection leaves all its cells has the bits it has without one.
//
// The nodes reach the sequences' caches and cells through the object of their desc and a table of device addresses, and share the
// encoder of tsg_metal_encoder.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_backend;

enum tsg_metal_step_attn_kind : std::int32_t
{
    // Queries [D, heads, n] and keys and values [D, kv heads, n] (rows at any stride), the norms' weights [D], positions [n], then the
    // gates like the queries where the object says so, then for a selection the index queries [128, 4, n] and their norm [128]
    // -> [D * heads, n + metal_step_attn_rows], the output's rows first (the others are the kernels' own). The rows are those of the
    // object's sequences, one after another; their keys and values go to their cells.
    TSG_METAL_STEP_ATTENTION = 124,
    // Raw keys [128, n] and a norm's weight [128] -> [1]: every row's key in its cell of its sequence's cache, and the key of the block it
    // completes beside it.
    TSG_METAL_STEP_INDEX_KEYS = 125,
    // Keys and values [D, kv heads, n], the keys' norm [D] and positions [n] -> [1]: every row's in its cell of its sequence's rings (an
    // object without heads).
    TSG_METAL_STEP_KEYS = 126,
};

struct tsg_metal_step_attn
{
    struct Lane { ggml_tensor *k = nullptr, *v = nullptr, *cells = nullptr, *index = nullptr; };   // caches [D, capacity, kv heads], the cells of its rows, its index [256, capacity]
    int heads = 0, kv_heads = 0, head_dim = 0, turned = 0;                       // turned: the columns the rotary turns
    bool gated = false;
    float eps = 0.0f, base = 0.0f, freq = 1.0f, amp = 1.0f, scale = 1.0f;
    std::int64_t window = 0;   // cells: no row's is past them (a ring's are all it has)
    // The caches are halves and a row sees the cells up to its own; or they are rings of floats, and a row the cells from the first of
    // its pair [2, n] on, as many as the second, round the ring's end.
    bool ring = false;
    ggml_tensor* spans = nullptr;
    // With an index a row sees, of its sequence's blocks of four cells that are complete at its own, the `kept` that its index queries score
    // highest (the sum of the heads' positive products with the block's key, of equal scores the earlier block), and the cells behind them.
    int kept = 0;
    std::vector<Lane> lanes;
};

struct tsg_metal_step_index
{
    struct Lane { ggml_tensor *cache = nullptr, *cells = nullptr, *positions = nullptr; };   // [256, capacity], the cells of its rows, its blocks' first positions
    int ratio = 0, turned = 0;
    float eps = 0.0f, base = 0.0f, freq = 1.0f, amp = 1.0f;
    std::vector<Lane> lanes;
};

namespace tsg
{
// The kernels run on this backend's device, and TS_METAL_STEP_KERNELS (tsg_metal_step.h) takes them; the second whatever that says.
bool metal_step_attn_available(ggml_backend* backend);
bool metal_step_attn_runs(ggml_backend* backend);

constexpr int kMetalStepAttnLanes = 64;   // the most sequences of a node
constexpr int kMetalStepAttnRows = 16;    // the most rows of a sequence
constexpr int kMetalStepAttnIndexWidth = 128, kMetalStepAttnIndexHeads = 4, kMetalStepAttnBlock = 4;   // an index's keys, a row's queries of it, a block's cells

// Whether they take a layer of this shape, a rule over the shape alone, and heads of such a one; and the rows a node of so many has
// behind the output's, enough for every cell of its window.
bool metal_step_attn_takes(const tsg_metal_step_attn& a);
bool metal_step_attn_takes_heads(int head_dim, int heads, int kv_heads);
std::int64_t metal_step_attn_rows(const tsg_metal_step_attn& a);
bool metal_step_index_takes(const tsg_metal_step_index& a);

// Encodes one of the nodes behind what is already encoded. With `wait`, submits and waits. False (with the last error) when it could
// not be encoded.
bool metal_step_attn_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the nodes encoded since the process started.
std::int64_t metal_step_attn_nodes();
} // namespace tsg
