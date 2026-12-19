// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

// Times an NVFP4 MoE block with per-expert weight scales on an unchanged ggml-cuda, in the graph forms TensorSharp can emit:
//   graph: each expert product, then its expert's scale as reshape, repeat, get_rows and mul (tsg::apply_moe_expert_scale);
//          ggml-cuda before 1.2.0 fused those four ops into its NVFP4 products (ggml_cuda_get_mul_mat_id_scale); from 1.2.0
//          the product is ggml_mul_mat_id_ext without a weight scale (tsg_mul_mat_id), as TensorSharp builds it;
//   ext:   the scale as ggml_mul_mat_id_ext's per-expert weight-scale operand (ggml >= 1.2, -DTSG_BENCH_MUL_MAT_ID_EXT=1).
// A block: gate and up products (scaled), SwiGLU, the down product (scaled), times the routing weights. Weights do not fit in
// L2 (the experts of several layers are distinct tensors), so a decode step streams them as a model's does.
//
// Build against a TensorSharp.GGML.Native build tree's static ggml libraries (unchanged ggml), e.g.
//   g++ -O2 -std=c++17 -fopenmp [-DTSG_BENCH_MUL_MAT_ID_EXT=1] -I$GGML/include GgmlNvfp4MoeScaleBench.cpp -o moe-scale-bench \
//     -L$BUILD -Wl,--start-group -lggml -lggml-cpu -lggml-cuda -lggml-base -Wl,--end-group \
//     -L/usr/local/cuda/lib64 -lcudart -lcublas -lcublasLt -L/usr/local/cuda/lib64/stubs -lcuda -lpthread -ldl
// Usage: moe-scale-bench <form: graph|ext> <hidden> <ff> <experts> <used> <layers> <tokens csv> [iterations]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    struct Layer { ggml_tensor *gate, *up, *down, *gate_scale, *up_scale, *down_scale; };

    ggml_tensor* scaled(ggml_context* ctx, bool ext, ggml_tensor* w, ggml_tensor* x, ggml_tensor* ids, ggml_tensor* scale)
    {
#if defined(TSG_BENCH_MUL_MAT_ID_EXT)
        if (ext) return ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr);
        // ggml >= 1.2 refuses ggml_mul_mat_id on NVFP4: the block product as TensorSharp builds it (tsg_mul_mat_id in
        // ggml_ops_scaled_products.h), ggml_mul_mat_id_ext with the weight-scale operand cleared.
        static ggml_tensor marker = []
        {
            ggml_tensor t{};
            t.type = GGML_TYPE_F32;
            for (int i = 0; i < GGML_MAX_DIMS; ++i) { t.ne[i] = 1; t.nb[i] = sizeof(float); }
            return t;
        }();
        ggml_tensor* product = ggml_mul_mat_id_ext(ctx, w, x, ids, &marker, nullptr);
        product->src[3] = nullptr;
#else
        (void)ext;
        ggml_tensor* product = ggml_mul_mat_id(ctx, w, x, ids);
#endif
        const int64_t experts = ggml_nelements(scale);
        ggml_tensor* table = ggml_reshape_3d(ctx, scale, 1, experts, 1);
        ggml_tensor* rows = ggml_repeat_4d(ctx, table, 1, experts, ids->ne[1], 1);
        return ggml_mul(ctx, product, ggml_get_rows(ctx, rows, ids));
    }

    // Quantized weights: one chunk of 256 random rows quantized once per row length, its bytes repeated over every tensor (the
    // values do not change a kernel's speed; quantizing several GiB on the host would take minutes).
    void fill_quantized(ggml_tensor* t, std::mt19937& rng)
    {
        static std::vector<std::pair<int64_t, std::vector<uint8_t>>> chunks;
        const int64_t row = t->ne[0], rows = ggml_nrows(t);
        const size_t row_bytes = ggml_row_size(t->type, row);
        std::vector<uint8_t>* chunk = nullptr;
        for (auto& c : chunks) if (c.first == row) chunk = &c.second;
        if (chunk == nullptr)
        {
            std::normal_distribution<float> n(0.0f, 0.02f);
            std::vector<float> src(static_cast<size_t>(row) * 256);
            for (float& v : src) v = n(rng);
            chunks.emplace_back(row, std::vector<uint8_t>(row_bytes * 256));
            chunk = &chunks.back().second;
            ggml_quantize_chunk(t->type, src.data(), chunk->data(), 0, 256, row, nullptr);
        }
        for (int64_t r0 = 0; r0 < rows; r0 += 256)
        {
            const int64_t nr = std::min<int64_t>(256, rows - r0);
            ggml_backend_tensor_set(t, chunk->data(), row_bytes * r0, row_bytes * nr);
        }
    }
}

int main(int argc, char** argv)
{
    if (argc < 8)
    {
        std::fprintf(stderr, "usage: %s <graph|ext> <hidden> <ff> <experts> <used> <layers> <tokens csv> [iterations]\n", argv[0]);
        return 2;
    }
    const bool ext = std::strcmp(argv[1], "ext") == 0;
#if !defined(TSG_BENCH_MUL_MAT_ID_EXT)
    if (ext) { std::fprintf(stderr, "built without ggml_mul_mat_id_ext (-DTSG_BENCH_MUL_MAT_ID_EXT=1, ggml >= 1.2)\n"); return 2; }
#endif
    const int64_t hidden = std::atoll(argv[2]), ff = std::atoll(argv[3]), experts = std::atoll(argv[4]), used = std::atoll(argv[5]);
    const int layers = std::atoi(argv[6]);
    std::vector<int64_t> token_counts;
    { std::stringstream ss(argv[7]); std::string s; while (std::getline(ss, s, ',')) token_counts.push_back(std::atoll(s.c_str())); }
    const int iterations = argc > 8 ? std::atoi(argv[8]) : 20;

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) { std::fprintf(stderr, "no CUDA backend\n"); return 1; }

    ggml_init_params wp = { ggml_tensor_overhead() * 8 * layers + 1024, nullptr, true };
    ggml_context* wctx = ggml_init(wp);
    std::vector<Layer> L(layers);
    for (Layer& l : L)
    {
        l.gate = ggml_new_tensor_3d(wctx, GGML_TYPE_NVFP4, hidden, ff, experts);
        l.up = ggml_new_tensor_3d(wctx, GGML_TYPE_NVFP4, hidden, ff, experts);
        l.down = ggml_new_tensor_3d(wctx, GGML_TYPE_NVFP4, ff, hidden, experts);
        l.gate_scale = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, experts);
        l.up_scale = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, experts);
        l.down_scale = ggml_new_tensor_1d(wctx, GGML_TYPE_F32, experts);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sd(0.5f, 2.0f);
    for (Layer& l : L)
    {
        fill_quantized(l.gate, rng); fill_quantized(l.up, rng); fill_quantized(l.down, rng);
        for (ggml_tensor* s : { l.gate_scale, l.up_scale, l.down_scale })
        {
            std::vector<float> v(experts);
            for (float& x : v) x = sd(rng);
            ggml_backend_tensor_set(s, v.data(), 0, v.size() * sizeof(float));
        }
    }
    std::printf("form %s hidden %lld ff %lld experts %lld used %lld layers %d (weights %.1f MiB)\n", ext ? "ext" : "graph",
                (long long)hidden, (long long)ff, (long long)experts, (long long)used, layers,
                ggml_backend_buffer_get_size(wbuf) / 1048576.0);

    for (int64_t tokens : token_counts)
    {
        ggml_init_params gp = { ggml_tensor_overhead() * (64 * layers + 64) + ggml_graph_overhead_custom(4096, false), nullptr, true };
        ggml_context* ctx = ggml_init(gp);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden, 1, tokens);
        ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, tokens);
        ggml_tensor* weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, used, tokens);
        ggml_set_input(x); ggml_set_input(ids); ggml_set_input(weights);
        ggml_cgraph* graph = ggml_new_graph_custom(ctx, 4096, false);
        for (Layer& l : L)
        {
            ggml_tensor* gate = scaled(ctx, ext, l.gate, x, ids, l.gate_scale);
            ggml_tensor* up = scaled(ctx, ext, l.up, x, ids, l.up_scale);
            ggml_tensor* act = ggml_swiglu_split(ctx, gate, up);
            ggml_tensor* down = scaled(ctx, ext, l.down, act, ids, l.down_scale);
            ggml_tensor* out = ggml_mul(ctx, down, weights);
            ggml_set_output(out);
            ggml_build_forward_expand(graph, out);
        }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(galloc, graph)) { std::fprintf(stderr, "allocation failed\n"); return 1; }
        std::vector<float> xv(hidden * tokens), wv(used * tokens, 1.0f / used);
        std::normal_distribution<float> n(0.0f, 1.0f);
        for (float& v : xv) v = n(rng);
        std::vector<int32_t> iv(used * tokens);
        for (int64_t t = 0; t < tokens; t++)
        {
            std::vector<int32_t> all(experts);
            for (int32_t e = 0; e < experts; e++) all[e] = e;
            std::shuffle(all.begin(), all.end(), rng);
            for (int64_t u = 0; u < used; u++) iv[t * used + u] = all[u];
        }
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(ids, iv.data(), 0, iv.size() * sizeof(int32_t));
        ggml_backend_tensor_set(weights, wv.data(), 0, wv.size() * sizeof(float));
        for (int i = 0; i < 3; i++) ggml_backend_graph_compute(backend, graph);
        ggml_backend_synchronize(backend);
        std::vector<double> us;
        for (int i = 0; i < iterations; i++)
        {
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, graph);
            ggml_backend_synchronize(backend);
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(us.begin(), us.end());
        std::printf("tokens %4lld: median %9.1f us a graph (%7.1f us a layer), min %9.1f, nodes %d\n", (long long)tokens,
                    us[us.size() / 2], us[us.size() / 2] / layers, us.front(), ggml_graph_n_nodes(graph));
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_free(backend);
    return 0;
}
