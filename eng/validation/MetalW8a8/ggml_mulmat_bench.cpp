// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// ggml-metal's own MUL_MAT at MiniMax-H3-Image's DiT shapes, for the int8 route's comparison: Q4_K, Q6_K, Q8_0 and F16
// weights over F32 activations of 4,160 and 7,820 tokens, best of four timed computes (wall clock, synchronized). Built
// against an unchanged ggml (run.sh links a TensorSharp.GGML.Native build's static libraries). M5 Pro at ggml bb877c0:
// Q4_K / Q6_K 19.8-21.4 TFLOP/s, Q8_0 21.8-23.7, F16 20.5-23.7.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    ggml_backend_t be = ggml_backend_metal_init();
    std::vector<int> Ms = {4160, 7820};
    int shapes[][2] = { {5376, 21504}, {7168, 5376}, {5376, 28672}, {14336, 5376} };
    ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16 };
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 0.02f);
    for (int M : Ms) for (auto& s : shapes) for (ggml_type t : types) {
        int K = s[0], N = s[1];
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* w = ggml_new_tensor_2d(ctx, t, K, N);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor* y = ggml_mul_mat(ctx, w, x);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        std::vector<float> wf((size_t)K * N); for (auto& v : wf) v = nd(rng);
        std::vector<uint8_t> wq(ggml_nbytes(w));
        ggml_quantize_chunk(t, wf.data(), wq.data(), 0, N, K, nullptr);
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        std::vector<float> xf((size_t)K * M); for (auto& v : xf) v = nd(rng) * 50;
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        double best = 1e9;
        for (int it = 0; it < 5; it++) {
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(be, gf);
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (it > 0 && ms < best) best = ms;
        }
        printf("ggml M=%5d K=%5d N=%5d %-5s %8.3f ms %6.1f T(FL)OPS\n", M, K, N, ggml_type_name(t), best, 2.0 * M * N * K / best / 1e9);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}
