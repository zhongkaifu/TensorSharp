// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A prompt span's routed experts on ggml_cuda (tsg_cuda_routed_ffn.cu): of each route (a token, one of its experts, the route's
// weight) weight * down(silu(gate(x)) * up(x)), the SwiGLU clamped as DeepSeek V4.1's where a limit is given.
//
// ggml's products of a stack of experts serve every type and shape one node at a time. ggml-cuda has no int8 matrix kernel for
// IQ1_M (it dequantizes each expert a span uses to halves for cuBLAS, twice as long as IQ2_XXS's products), and the graph holds
// every route's gate, up, activation and down at once. Here a span's routes are ordered by expert on the host, which has
// read them anyway, and run in batches of bounded memory; a block copies 16 weight rows' blocks into shared memory while it
// decodes the ones before into the int8 tensor cores' operand registers, gate's and up's beside each other, and multiplies them
// by up to 64 tokens. 12,288 routes to 64 experts of 5120 x 2304 on a 24 GB MIG slice of an RTX PRO 6000 Blackwell, against
// ggml's products: IQ1_M 25.1 ms (41.3), IQ2_XXS 15.6 (21.5), IQ2_XS 22.2 (28.1).
//
// Tokens are rounded to int8 in blocks of 32 values against their peak, integer sums a block, F32 between blocks: the numbers of
// ggml-cuda's quantized products. IQ1_M's take what the rounding leaves in a second int8 part, and are closer to the exact
// products than ggml's of halves. A route's result does not depend on the routes computed beside it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_backend;

namespace tsg
{
    // An expert's three matrices in device memory: expert e's part p at w[p] + e * stride[p] (p: gate, up, down).
    struct RoutedFfnStacks
    {
        const void* w[3] = {};
        std::size_t stride[3] = {};
        int type[3] = {};           // ggml_type
        int hidden = 0, n_ff = 0;
        float limit = 0.0f;         // > 0: gate <= limit, |up| <= limit
    };

    struct RoutedFfnRoute
    {
        std::int32_t expert;        // the stacks' index
        std::int32_t row;           // the token
        std::int32_t to;            // the output row (cuda_routed_ffn_rows)
        float weight;
    };

    // Whether the kernels take experts of these types and sizes on the backend's device.
    bool cuda_routed_ffn_takes(ggml_backend* backend, const int type[3], int hidden, int n_ff);

    // Bytes of device memory a call works in, 256-byte aligned; it keeps nothing there. `sums`: cuda_routed_ffn_sums's.
    std::size_t cuda_routed_ffn_work_bytes(int hidden, int n_ff, bool sums);

    // Each route's weighted output into row `to` of `rows` [hidden, ...]. x: F32 [hidden, tokens], contiguous. Queued on the
    // backend's stream; the routes are read before the call returns.
    void cuda_routed_ffn_rows(ggml_backend* backend, const RoutedFfnStacks& stacks, const float* x, const std::vector<RoutedFfnRoute>& routes,
        float* rows, void* work);

    // The sum of each token's weighted outputs into `out` [hidden, tokens] (zero where a token has no route), added in the
    // order of the stacks' index whatever tokens stand beside it.
    void cuda_routed_ffn_sums(ggml_backend* backend, const RoutedFfnStacks& stacks, const float* x, const std::vector<RoutedFfnRoute>& routes,
        float* out, int tokens, void* work);

    // out[token] = (add ? out[token] : 0) + the token's rows, in order: `rows_of` [depth, tokens], `depth` rows a token, a
    // negative one ends a token's list. work: cuda_routed_ffn_fold_bytes of device memory.
    std::size_t cuda_routed_ffn_fold_bytes(int depth, int tokens);
    void cuda_routed_ffn_fold(ggml_backend* backend, const float* rows, int hidden, const std::int32_t* rows_of, int depth, int tokens,
        float* out, bool add, void* work);
}
