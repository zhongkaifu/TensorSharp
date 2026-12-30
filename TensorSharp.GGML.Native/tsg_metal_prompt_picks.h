// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The pools that an index picks for each row of a step, on ggml_metal's tensor API (tsm/kernels/tsg_prompt_picks.metal, which says
// how): the best of what GGML_OP_LIGHTNING_INDEXER scores, without keeping the scores. A node of TensorSharp's own
// (TSG_GRAPH_PROMPT_PICKS) that a prompt's attention over chosen cells reads (tsg_metal_prompt_attn.h), or a mask of them
// (GraphFusion.IndexPicks, a step's of one row as well). ggml is not changed.
//
// On an M5 Pro (20-core GPU), 4,096 rows of Qwen4-35B-A3B's index (4 heads of 128, the best 512) over 15,360 pools (61,440 cells) take
// 3.2 ms. ggml-metal's scores and top-k took 20 ms more, on the average of a 118K-token prompt's steps, and 480 MB of a step's memory.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
struct MetalPromptPicks
{
    ggml_tensor *q = nullptr, *keys = nullptr, *weights = nullptr, *mask = nullptr;   // as ggml_lightning_indexer takes them
    ggml_tensor *rows = nullptr;             // where there is one: `keys` is a table [D, any], and this says which of its rows are the pools' keys
    const ggml_tensor *scores = nullptr;     // the indexer's node
    std::int64_t top = 0;                    // so many a row
};
// What a node picks, one that takes the best of such scores: ggml's top-k, the front of its sort, or TensorSharp's (TSG_GRAPH_TOP_K).
// Nothing (`scores` null) of any other.
MetalPromptPicks metal_prompt_picks_of(const ggml_tensor* picks);

// The kernels run on this backend, as metal_prompt_attention_available and its likes say (the part METAL_STEP_PROMPT_PICKS).
bool metal_prompt_picks_available(ggml_backend* backend);
bool metal_prompt_picks_runs(ggml_backend* backend);
bool metal_prompt_picks_withdrawn();

// Whether the kernels take it: heads of 128 (the only ones ggml-metal's indexer takes), at most 32, at most 65,536 of the pools a row, keys of
// halves or floats.
bool metal_prompt_picks_takes(const MetalPromptPicks& p);

// The rows of the node [top, rows + these]: behind the picks [top, rows] what the kernels lay out and the scores of the rows at work.
std::int64_t metal_prompt_picks_rows(const MetalPromptPicks& p);

// Encodes a TSG_GRAPH_PROMPT_PICKS node behind what is already encoded. With `wait`, submits and waits. False (with the last error) when it
// could not be encoded.
bool metal_prompt_picks_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the nodes encoded since the process started.
std::int64_t metal_prompt_picks_nodes();
} // namespace tsg
