// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A gated delta-net layer in a step of few rows on ggml_metal: its whole mixer, from the projections to the gated output, for every
// sequence of the step as one node of TensorSharp's own (GraphFusion.DeltaNetStep), and the commit of the sequences' verify windows over
// all of their layers. As ggml's ops a row's mixer is some fifteen nodes, and a window keeps a state of 2 MB a row for the commit to
// choose from; here a window reads the state once and leaves it as it was, whatever its rows, and the commit steps the kept ones on it.
// The kernels (tsm/kernels/tsg_gdn_step.metal) need no neural accelerators; the results are the ops' to about 5e-7, and a row's bits
// depend neither on the other rows of its step nor on their number.
//
// The nodes reach the sequences' own memory (windows, states, a window's saved rows) through the object of their desc and a table of
// device addresses, and share the encoder of tsg_metal_encoder.h.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_backend;

enum tsg_metal_gdn_step_kind : std::int32_t
{
    // qkv [channels, n], z [V, n], alpha and beta [vHeads, n] (rows at any stride), the taps [4, channels], dt and a [vHeads], the
    // norm's weight [128] -> [V, n]: one row of each of n sequences (the object's layers), whose window and state move on past it.
    TSG_METAL_GDN_ROWS = 130,
    // The same operands of the n rows of the sequences' verify windows, one window after another -> [V, 2 n], the output's rows first
    // (the others are the kernel's own). A layer of the object is a sequence: its window and state are read, its rows' scan inputs and
    // [window | their convolution inputs] are written to its saved planes and its history.
    TSG_METAL_GDN_WINDOWS = 131,
};

// Cells that a node reads or writes through its object: a state leaf and the byte they start at.
struct tsg_metal_gdn_cells
{
    ggml_tensor* leaf = nullptr;
    std::size_t offset = 0;
};

struct tsg_metal_gdn_layer
{
    // [3, channels], oldest first; [128, 128, vHeads]; q and k [K, saved rows], v [V, saved rows], the gates before their exponential
    // and the betas [vHeads, saved rows], one after another; [3 + rows, channels].
    tsg_metal_gdn_cells window, state, saved, history;
    int rows = 1;         // of its window
    int saved_rows = 0;   // the room of a saved plane
    int kept = 0;         // of a commit
};

struct tsg_metal_gdn_step
{
    int key_heads = 0, value_heads = 0;
    bool sigmoid_gate = false;
    float eps = 0.0f;
    std::vector<tsg_metal_gdn_layer> layers;   // a node's: a sequence each; a commit's: a sequence's window on one layer each
};

// Floats that a commit takes along: from one state's cells to another's.
struct tsg_metal_gdn_copy
{
    tsg_metal_gdn_cells from, to;
    std::int64_t floats = 0;
};

namespace tsg
{
// The kernels compile on this backend's device, and TS_METAL_STEP_KERNELS (tsg_metal_step.h) takes them.
bool metal_gdn_step_available(ggml_backend* backend);
bool metal_gdn_step_runs(ggml_backend* backend);   // the same whatever the mask

// Whether they take a layer of this shape, and windows of so many rows on it.
bool metal_gdn_step_takes(std::int64_t dk, std::int64_t dv, std::int64_t key_heads, std::int64_t value_heads, std::int64_t taps);
bool metal_gdn_step_takes_window(std::int64_t rows, std::int64_t saved_rows);
// Whether a threadgroup of this device holds a key head's value heads, which a row of each sequence is computed in.
bool metal_gdn_step_has_room(ggml_backend* backend, std::int64_t key_heads, std::int64_t value_heads);
constexpr std::int64_t kMetalGdnStepSequences = 64;   // the most sequences of a node

// Encodes one of the nodes behind what is already encoded. With `wait`, submits and waits. False (with the last error) when it could
// not be encoded.
bool metal_gdn_step_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Encodes the commit of verify windows, any number of them on any layers of one shape: each state and convolution window after the
// first `kept` rows of its window, and the copies. False (with the last error) when it could not be encoded.
bool metal_gdn_step_commit(ggml_backend* backend, const tsg_metal_gdn_step& windows, const std::vector<tsg_metal_gdn_copy>& copies);

// Diagnostics: the nodes and the commits encoded since the process started.
std::int64_t metal_gdn_step_nodes();
} // namespace tsg
