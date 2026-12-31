// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Products of a step on ggml_metal's tensor API. First a decode or verify step's: a few F32 rows (a token of each request, a window of
// drafted tokens) times quantized weights, read as the model file holds them. ggml-metal computes a step of 2 to 8 rows on the
// shader cores and pays for every row; these kernels (tsm/kernels/tsg_step_*.metal) multiply on the GPU's neural accelerators
// with both operands in registers, where up to 16 rows cost the one pass over the weights that a single row needs. The values
// are the F32 products to about 1e-7, and a row's bits depend neither on how many rows the step has nor on the others. A row
// alone stays with ggml's matrix-vector kernels, but for the hyper-connections, which are fewer passes here.
//
// Past 16 rows (a prompt, a wide batch) the matrix units read the rows from memory, as halves: 0.6 to 0.7 of the time of
// ggml-metal's own tensor kernels for a wide matrix, a sixth for a narrow one, and half their rounding error.
//
// ggml is not changed: a product is a node of TensorSharp's own, encoded between the stretches of ggml's nodes
// (tsg::NodeOffload) in the graph's shared command buffers (tsg_metal_stream.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_backend;

namespace tsg
{
// What the route takes, a bit each. All of it by default where metal_step_available answers true; TS_METAL_STEP_KERNELS=0 turns
// it off, another number takes the parts of that mask (measurements). A graph built before a change keeps its nodes.
enum MetalStepPart : int
{
    METAL_STEP_DENSE = 1,       // products with dense Q8_0 matrices, past 16 rows F32 and BF16 ones too (TSG_GRAPH_DENSE_ROWS, TSG_GRAPH_HALF_ROWS)
    METAL_STEP_MOE = 2,         // whole expert layers (TSG_GRAPH_STEP_MOE)
    METAL_STEP_HC = 4,          // hyper-connections (TSG_GRAPH_STEP_HC_READ, TSG_GRAPH_STEP_HC_WRITE)
    METAL_STEP_DELTA_NET = 8,   // gated delta-net layers: kernels of tsg_metal_gdn_step.h, for every Apple GPU ggml-metal runs on, and
                                // where the kernels here run a prompt's rows in blocks (TSG_GRAPH_GDN_BLOCKS, TSG_GRAPH_GDN_OUTPUTS)
    METAL_STEP_DRAFT = 16,      // a DFlash2 drafter's convolutions and selector walk: kernels of tsg_metal_draft.h, for every Apple GPU too
    METAL_STEP_ATTENTION = 32,  // the attention of a step's few rows over dense caches, from the projections to the gated output, and the
                                // keys of an index of its blocks: kernels of tsg_metal_step_attn.h
    METAL_STEP_FULL_ATTENTION = 64,   // attention without a mask, of more rows than a step's few (a picture tower's): kernels of
                                      // tsg_metal_full_attn.h, on the tensor API too
    METAL_STEP_PROMPT_ATTENTION = 128,   // the attention of a prompt's rows over F16 caches, a causal one or over chosen cells: kernels
                                         // of tsg_metal_prompt_attn.h, on the tensor API too
    METAL_STEP_PROMPT_PICKS = 256,       // the cells chosen for those rows by an index of their pools: kernels of tsg_metal_prompt_picks.h
    METAL_STEP_PROMPT_INT8 = 512,        // a prompt's products with dense K-quants in INT8, in programs that ask for it: tsg_metal_int8_rows.h
    METAL_STEP_ALL = 1023,
};
void metal_step_set_parts(int mask);   // -1: the default
int metal_step_parts();
bool metal_step_takes_part(MetalStepPart part);   // by the mask alone

// The part (of the first three) runs on this backend: a Metal GPU of the M5's generation (or a Metal 4 device with
// TS_METAL_TENSOR_ENABLE=1, ggml's own rule) that compiles the kernels and keeps a product's operands where they expect them. Said
// once on stderr when it does not.
bool metal_step_available(ggml_backend* backend, MetalStepPart part);
bool metal_step_runs(ggml_backend* backend);   // the same whatever the mask
bool metal_step_withdrawn();   // a step asked for a kernel that this device does not run: it failed, and graphs built since are without them

// Whether the dense kernels take `rows` rows times a matrix [K, N] of this ggml type with `row_bytes` a row: a rule over the
// shape alone, fixed when the graph is built.
bool metal_step_takes_dense(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t rows);

// The same for more rows than those, a prompt's or many requests' (tsg_step_rows.metal; a Q4_K, Q5_K or Q6_K matrix from 9 rows on; K a
// multiple of 32, of a float matrix of 16): the product then takes its rows as halves, a TSG_GRAPH_HALF_ROWS node [K, metal_step_half_rows]
// of the F32 rows [K, rows] that every product of the same rows shares.
bool metal_step_takes_rows(int type, std::int64_t K, std::int64_t N, std::int64_t row_bytes, std::int64_t rows);
std::int64_t metal_step_half_rows(std::int64_t K, std::int64_t rows);
// What such a product of N % 4 == 0 columns adds or applies before it writes its rows (TSG_GRAPH_DENSE_ROWS, i1), in this order.
enum MetalStepRows
{
    METAL_STEP_ROWS_BIAS = 1,        // an F32 vector [N]
    METAL_STEP_ROWS_RESIDUAL = 2,    // F32 rows [N, T]
    METAL_STEP_ROWS_GELU = 4,        // ggml's tanh GELU
    METAL_STEP_ROWS_SQUARED = 16,    // relu(limit tanh(y / limit))^2, limit the node's f0: as the next product's half rows alone
};

// A prompt's gated delta-net mixer in blocks of 16 rows (tsg_gdn_blocks.metal): heads of 128, a convolution of 4 taps, a sigmoid or a SiLU gate.
struct MetalStepGdn { std::int64_t key_heads = 0, value_heads = 0, rows = 0; };
bool metal_step_gdn_runs(ggml_backend* backend);            // the device runs the kernels, whatever the mask
bool metal_step_takes_gdn(const MetalStepGdn& g);           // a rule over the shape alone
std::int64_t metal_step_gdn_rows(const MetalStepGdn& g);   // the rows [value_heads * 128] of halves of a TSG_GRAPH_GDN_BLOCKS node
std::int64_t metal_step_gdn_layers();                      // diagnostics: such nodes encoded since the process started

// The expert layer of a step: `rows` rows of `hidden` floats, `routes` of `experts` experts each.
struct MetalStepMoe
{
    std::int64_t hidden = 0, inner = 0, experts = 0, rows = 0, routes = 0;
    int gate_type = 0, down_type = 0;                     // ggml types: of the gate and up stacks, of the down stack
    std::int64_t gate_row_bytes = 0, gate_expert_bytes = 0, down_row_bytes = 0, down_expert_bytes = 0;
    std::int64_t shared_inner = 0;                        // the shared expert's width; 0: none
};
constexpr int METAL_STEP_MOE_ROUTER = 1, METAL_STEP_MOE_NORMALIZE = 2, METAL_STEP_MOE_SHARED = 4;   // TSG_GRAPH_STEP_MOE's i2
// Whether the kernels take it, a rule over the shape alone; and the rows its node has behind the output's, for what lies between
// the passes.
bool metal_step_takes_moe(const MetalStepMoe& m);
std::int64_t metal_step_moe_rows(const MetalStepMoe& m);

// A hyper-connection of a step: `rows` rows of `hc` streams of `hidden` floats, a gate of `rank`. Past 16 rows a write leaves its streams as halves
// for the read and the write behind it (`given`: these streams come so), and as floats for whatever else reads them; a read leaves its mix as
// floats, as the rows of a TSG_GRAPH_HALF_ROWS node, or as both.
enum MetalStepHcLeaves { METAL_STEP_HC_FLOATS = 1, METAL_STEP_HC_HALVES = 2 };
struct MetalStepHc { std::int64_t hidden = 0, hc = 0, rank = 0, rows = 0; bool given = false; int leaves = METAL_STEP_HC_FLOATS; };
bool metal_step_takes_hc(const MetalStepHc& h);
bool metal_step_takes_hc_weights(const MetalStepHc& h, int type, std::int64_t K, std::int64_t row_bytes);   // a matrix of the read
bool metal_step_hc_in_halves(const MetalStepHc& h);            // more rows than those 16
std::int64_t metal_step_hc_read_rows(const MetalStepHc& h);    // the rows of `hidden` floats a read's node has behind the mix
std::size_t metal_step_hc_weights_at(const MetalStepHc& h);    // where in it the write's weights begin, in bytes
std::size_t metal_step_hc_halves_at(const MetalStepHc& h);     // and the mix as half rows
std::int64_t metal_step_hc_write_rows(const MetalStepHc& h);   // the rows of hc * hidden floats of a write's node

// The n-gram layer of more than 16 rows (TSG_GRAPH_STEP_NGRAM): each sequence's rows of the step, one sequence's behind the other's, and
// its history F32 [hidden * hc, (taps - 1) * distance].
struct MetalStepNgram
{
    struct Sequence { std::int64_t rows = 0; ggml_tensor* past = nullptr; };
    std::vector<Sequence> sequences;
    std::int64_t taps = 0, distance = 0;
    float eps = 0.0f, floor = 0.0f;
};
bool metal_step_takes_ngram(const MetalStepHc& h, const MetalStepNgram& l);           // a rule over the shapes alone
std::int64_t metal_step_ngram_rows(const MetalStepHc& h, const MetalStepNgram& l);   // the rows its node has behind the streams

// Encodes one of the route's nodes behind what is already encoded, in the encoder TensorSharp's nodes share
// (tsg_metal_encoder.h). With `wait`, submits and waits. False (with the last error) when it could not be encoded.
bool metal_step_run(ggml_backend* backend, ggml_tensor* node, bool wait);

// Diagnostics: the nodes encoded since the process started, all of them or the n-gram layers' alone.
std::int64_t metal_step_nodes(bool ngram = false);
} // namespace tsg
