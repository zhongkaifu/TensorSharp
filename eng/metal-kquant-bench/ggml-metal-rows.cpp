// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// ggml-metal's own kernels on the shapes eng/metal-kquant-bench/metal-kquant-bench.mm times, for the comparison that decides
// which products TensorSharp's block-quant kernels take: ggml_mul_mat of a Q8_0 / Q4_K / Q5_K / Q6_K weight [2048, N] and
// 1..16 F32 rows, and ggml_mul_mat_id over a stack of 256 experts [2048, 512] with 8 routes a row, through the unchanged
// ggml in a built libGgmlOps (link it from an unmodified-main build for the "before" numbers). Random blocks with finite
// scales; wall time of a synchronous graph compute, best of five (a compute's fixed cost of ~0.1 ms is in it).
//
//   clang++ -std=c++17 -O2 -I <repo>/ExternalProjects/ggml/include ggml-metal-rows.cpp -L <build> -lGgmlOps \
//       -Wl,-rpath,<build> -o /tmp/ggmlrows && /tmp/ggmlrows [weight MB, default 400] [dense]      (run it alone on the machine)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void fill(ggml_type type, std::vector<uint8_t>& w, std::mt19937& rng)
{
    for (size_t i = 0; i + 4 <= w.size(); i += 4) { uint32_t v = rng(); memcpy(&w[i], &v, 4); }
    const size_t bb = ggml_type_size(type);
    const uint16_t d = 0x1400 /* ~1e-3 as F16 bits 0x1400 = 2^-10 */, m = 0x9000 /* -2^-11 */;
    for (size_t b = 0; b + bb <= w.size(); b += bb)
    {
        if (type == GGML_TYPE_Q8_0) memcpy(&w[b], &d, 2);
        else if (type == GGML_TYPE_Q6_K) memcpy(&w[b + 208], &d, 2);
        else { memcpy(&w[b], &d, 2); memcpy(&w[b + 2], &m, 2); }
    }
}

int main(int argc, char** argv)
{
    const long mb = argc > 1 ? atol(argv[1]) : 400;
    ggml_backend_t backend = ggml_backend_metal_init();
    if (backend == nullptr) { fprintf(stderr, "no Metal backend\n"); return 1; }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const ggml_type types[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K };
    for (int experts = 0; experts < (argc > 2 ? 1 : 2); experts++)   // a third argument: the dense products alone
        for (ggml_type type : types)
        {
            const int64_t K = 2048, E = experts ? 256 : 1, routes = 8;
            const size_t row_bytes = ggml_row_size(type, K);
            const int64_t N = experts ? 512 : (int64_t) ((mb << 20) / row_bytes / 32 * 32);
            std::vector<uint8_t> wdata((size_t) N * E * row_bytes);
            fill(type, wdata, rng);
            for (int M : { 1, 2, 3, 4, 5, 8, 9, 12, 16 })
            {
                ggml_init_params ip{ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(ip);
                ggml_tensor* w = experts ? ggml_new_tensor_3d(ctx, type, K, N, E) : ggml_new_tensor_2d(ctx, type, K, N);
                ggml_tensor* x = experts ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, M) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                ggml_tensor* ids = experts ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes, M) : nullptr;
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(w, wdata.data(), 0, wdata.size());
                std::vector<float> xs((size_t) K * M);
                for (float& v : xs) v = nd(rng);
                ggml_backend_tensor_set(x, xs.data(), 0, xs.size() * 4);
                size_t distinct = 0;
                if (experts)
                {
                    std::vector<int32_t> id((size_t) routes * M);
                    std::vector<char> used((size_t) E, 0);
                    for (int r = 0; r < M; r++)
                    {
                        std::vector<int> pick;
                        while ((int64_t) pick.size() < routes) { int e = (int) (rng() % (unsigned) E); if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e); }
                        for (int j = 0; j < routes; j++) { id[(size_t) r * routes + j] = pick[j]; distinct += !used[pick[j]]; used[pick[j]] = 1; }
                    }
                    ggml_backend_tensor_set(ids, id.data(), 0, id.size() * 4);
                }
                ggml_init_params gp{ ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
                ggml_context* gctx = ggml_init(gp);
                ggml_tensor* y = experts ? ggml_mul_mat_id(gctx, w, x, ids) : ggml_mul_mat(gctx, w, x);
                ggml_cgraph* gf = ggml_new_graph(gctx);
                ggml_build_forward_expand(gf, y);
                ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(ga, gf);
                double best = 1e9;
                for (int i = 0; i < 7; i++)
                {
                    const double t0 = now();
                    ggml_backend_graph_compute(backend, gf);
                    const double t = now() - t0;
                    if (i >= 2) best = std::min(best, t);
                }
                if (experts)
                    printf("ggml-metal %s experts [%lld, %lld] x %lld routes, %2d rows: %zu of %lld pairs' experts distinct: %7.3f ms  %4.0f GB/s of pairs\n",
                           ggml_type_name(type), (long long) K, (long long) N, (long long) routes, M, distinct, (long long) (routes * M), best * 1e3,
                           (double) routes * M * N * row_bytes / best / 1e9);
                else
                    printf("ggml-metal %s [%lld, %lld] rows %2d: %7.3f ms  %4.0f GB/s\n", ggml_type_name(type), (long long) K, (long long) N, M, best * 1e3,
                           (double) wdata.size() / best / 1e9);
                fflush(stdout);
                ggml_gallocr_free(ga);
                ggml_free(gctx);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }
    ggml_backend_free(backend);
    return 0;
}
