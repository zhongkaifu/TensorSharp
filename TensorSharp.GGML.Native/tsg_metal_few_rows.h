// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Block-quantized weights of a decode or verify step on ggml_metal, read once for every eight rows of a step (tsm/kernels/tsg_few_rows.metal tells how),
// as three nodes of TensorSharp's own:
//
//   * The routed experts of up to 64 rows, for experts of two projections with a clamped squared ReLU between them (Mistral 5's): up, activation, down
//     and the weighted sum of a row's routes. Up to eight rows that picked an expert share one read of it, at 240 to 280 GB/s of an M5 Pro's memory,
//     where ggml-metal's row-by-row kernels read it for each row at about half that. Longer steps have tsg_metal_prompt_experts.h's node, which reads
//     every expert as a prompt's: 73 ms a step of 24 rows where this one takes 59, 111 to 97 of 48 and 128 to 121 of 64 (Mistral 5 Nano, UD-IQ2_XXS).
//   * Their router: its product, the picks and what they weigh, so that a layer's kernels all go through one encoder (tsg_metal_encoder.h), which runs what
//     does not wait for each other side by side.
//   * A dense product of 2 to 48 rows and a Q4_K or Q5_K matrix, or of 2 to 8 and a Q6_K one, eight rows a pass over it. On an M5 Pro ggml-metal's matrix-matrix kernels, which round
//     the rows to halves, take 1.1 to 1.5 times as long up to 16 rows, about twice as long up to 32 and as long at 64.
#pragma once

#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

enum tsg_metal_few_rows_kind : std::int32_t
{
    // F32 rows src[0] [H, 1, rows], their routes src[1] (I32 [routes, rows]) and the routes' weights src[2] (F32), up stack src[3] [H, F, experts]
    // and down stack src[4] [F, H, experts] -> F32 [H, rows + metal_few_experts_rows]: the sums, then what the passes leave each other. f0: the limit. With a
    // gain src[5] [H] the sums come normed, rms_norm(sum) gain with the epsilon f1.
    TSG_METAL_FEW_EXPERTS = 138,
    // Matrix src[0] [K, N] and F32 rows src[1] [K, rows] -> F32 [N, rows]. f0: metal_few_dense_unit of the rows. f1: where over 0, the bounded square
    // relu(f1 tanh(u / f1))^2 of each product u in its place.
    TSG_METAL_FEW_DENSE = 139,
    // F32 rows src[0] [K, rows] and a router's F32 matrix src[1] [K, E], and where i2 is not 0 an F32 bias src[2] [E] of the scores (1) or the logits (2) that
    // rank the experts -> I32 [routes, 2 rows + metal_few_routes_rows]: every row's picks, the bits of their F32 weights, then the logits. i0: the routes; i1:
    // the GraphMoeGating; i3: whether the weights are over their sum, at least f0; f1: their scale.
    TSG_METAL_FEW_ROUTES = 145,
};

namespace tsg
{
constexpr std::int64_t kMetalFewExpertsRows = 64, kMetalFewDenseRows = 48, kMetalFewQ6Rows = 8;   // a step's at most
constexpr std::int64_t kMetalFewQ6Columns = 8192;   // of a Q6_K matrix: ggml-metal's kernel reads a large one faster (95,744 in 624 us of 7 rows, not 739), but in an encoder of its own

// The kernels run on this backend: an M5-class GPU, or another Metal 4 device with TS_METAL_TENSOR_ENABLE=1.
bool metal_few_rows_available(ggml_backend* backend);

// Whether they read these stacks: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K or MXFP4, of widths they are written for. Compiles them on the
// first ask, after metal_few_rows_available.
bool metal_few_experts_read(const ggml_tensor* up, const ggml_tensor* down);

// The most pairs of a row and an expert that a step's node takes: 1,024, or as many threads as this device gives a threadgroup. After metal_few_rows_available.
std::int64_t metal_few_experts_pairs();

// The F32 rows of `width` that the node holds past its results.
std::int64_t metal_few_experts_rows(std::int64_t width, std::int64_t inner, std::int64_t rows, std::int64_t routes);

// Whether a router of that shape is for the node, and the I32 rows of `routes` that it holds past the picks and the weights.
bool metal_few_routes_takes(const ggml_tensor* router, std::int64_t rows, std::int64_t routes);
std::int64_t metal_few_routes_rows(std::int64_t experts, std::int64_t rows, std::int64_t routes);

// Whether a dense product of that many rows is for the node: a format and a shape it is written for, and rows enough to be faster than ggml-metal's
// kernels. Compiles its kernel on the first ask, after metal_few_rows_available.
bool metal_few_dense_takes(const ggml_tensor* w, std::int64_t rows);
float metal_few_dense_unit(float most);   // of rows whose largest magnitude is at most that

bool metal_few_rows_run(ggml_backend* backend, ggml_tensor* node, bool wait);

void metal_few_experts_enable(int on);   // test hook: 0 keeps ggml's products of experts
std::int64_t metal_few_experts_nodes();  // diagnostics: encoded since the process started
std::int64_t metal_few_dense_nodes();
std::int64_t metal_few_routes_nodes();
} // namespace tsg
