// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The products of one or two rows with several matrices as one node on ggml_cuda (tsg_cuda_grouped_products.cu), for the programs that ask for it
// (GraphProgram.GroupedRowProducts): the rows are rounded to 8 bits once, and one launch passes over all of the matrices, a block a matrix row,
// each as ggml-cuda's one-column mat-vec computes it alone, bit for bit.
//
// ggml rounds the rows again for every product and launches each one behind the last. A layer of Mistral 5's recurrent kind takes six products of one row,
// twelve launches; a decode step of the whole model has some 400 products, on an A40 a third of its time is launches and their tails.
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct ggml_backend;

enum tsg_grouped_products_kind : std::int32_t
{
    // x F32 [inputs, rows], then the matrices [inputs, n] -> F32 [floats]: each matrix's product [n, rows], in turn, then room to work in. The
    // object: a tsg_grouped_products.
    TSG_GROUPED_PRODUCTS = 144,
};

struct tsg_grouped_products
{
    static constexpr int kMost = 8;   // matrices
    std::int64_t inputs = 0, rows = 0;
    std::int64_t floats = 0;          // of all products
    int count = 0;
    int part = 0;                     // of a float matrix: the inputs summed at a time (tsg_cuda_rows_order.cuh)
    float limit = 0.0f;               // over 0: the matrices take relu(limit tanh(x / limit))^2
    std::int64_t at[kMost] = {};      // each product's first float
};

namespace tsg
{
// A block of the launch sums every input row it holds beside one matrix row, which costs little while the weights' way from memory is what takes the time.
// With more rows the sums do, and ggml-cuda's products of several rows (tiles of int8 on the tensor cores) are ahead: a verify step of Mistral 5 on an A40
// took 9.8 ms grouped against 10.6 at 2 rows, 14.8 against 13.9 at 4 and 24.8 against 18.9 at 8.
constexpr std::int64_t kGroupedProductsMostRows = 2;

#if defined(TSG_GGML_USE_CUDA)
// Whether the kernel takes a matrix of this format (a ggml_type) with rows of `inputs` values on the backend's device.
bool cuda_grouped_products_take(ggml_backend* backend, int type, std::int64_t inputs, int part);
// The room behind the products, in bytes.
std::size_t cuda_grouped_products_work(std::int64_t inputs, std::int64_t rows);
// Launches a node on the stream of a ggml-cuda backend (a desc's cuda_compute).
void cuda_grouped_products_run(ggml_tensor* node, ggml_backend* cuda_backend);
#endif
} // namespace tsg
