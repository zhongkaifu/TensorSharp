// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The unified runtime's inverse rotary (TensorSharp.Graph.GraphOp.RopeExt at the negated positions) against what the legacy
// DeepSeek graph called for the attention output (ggml_rope_ext_back at the positions), on one ggml backend: both over the
// last 64 dims of 512-wide heads (a strided view) and over contiguous rows, NORMAL and NEOX pairs, the raw layers' parameters
// (no YaRN) and the compressed layers' (YaRN with the attention factor that cancels ggml's magnitude scaling), positions from
// 0 to 2^20. Reports the largest difference and fails unless the two are equal bit for bit (or the backend has no kernel for
// one of them, reported as not run, exit 77 when nothing ran). On CUDA the two may part by the rounding of one product:
// ggml-cuda compiles with -use_fast_math (--fmad=true), and in rope.cu's backward instance (sin_theta *= -1) nvcc may
// contract x0*cos - x1*sin into an FMA around the other product than in the forward one. sinf/cosf are odd/even there
// (probed: no asymmetric angle among the test's), and a replica of rope_norm's arithmetic built with --fmad=false is
// bit for bit; with --fmad=true 378 of 2560 values part, by up to 5.7e-8 of the peak (sm_120). The two then differ by at
// most an F32 rounding of x0*cos or x1*sin plus one of the result: on CUDA they are held to 2^-21 of the peak.
//
//   GgmlOpsRopeInverseTest cpu|metal|cuda|vulkan
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#if defined(TSG_TEST_METAL)
#include "ggml-metal.h"
#endif
#if defined(TSG_TEST_CUDA)
#include "ggml-cuda.h"
#endif
#if defined(TSG_TEST_VULKAN)
#include "ggml-vulkan.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace
{
    struct Params { float base, scale, ext, attn, fast, slow; int orig; };

    Params raw() { return { 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0 }; }
    Params yarn()
    {
        const float s = 1.0f / 16.0f;
        return { 160000.0f, s, 1.0f, 1.0f / (1.0f + 0.1f * std::log(1.0f / s)), 32.0f, 1.0f, 65536 };
    }

    // ok: 1 equal, 2 within `allowance` of the peak, 0 differ, -1 not supported.
    int check(ggml_backend_t backend, int mode, const Params& p, bool view, double allowance, double& worst)
    {
        const int head = 512, d = 64, heads = 4;
        const std::vector<int32_t> pos = { 0, 1, 2, 7, 15, 4095, 65535, 65536, 300001, 1048575 };
        const int rows = static_cast<int>(pos.size());
        ggml_init_params ip{ 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x = view ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head, heads, rows) : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, heads, rows);
        ggml_tensor* pp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        ggml_tensor* pn = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        ggml_tensor* tail = view ? ggml_view_3d(ctx, x, d, heads, rows, x->nb[1], x->nb[2], (head - d) * sizeof(float)) : x;
        ggml_tensor* back = ggml_rope_ext_back(ctx, tail, pp, nullptr, d, mode, p.orig, p.base, p.scale, p.ext, p.attn, p.fast, p.slow);
        ggml_tensor* neg = ggml_rope_ext(ctx, tail, pn, nullptr, d, mode, p.orig, p.base, p.scale, p.ext, p.attn, p.fast, p.slow);
        if (!ggml_backend_supports_op(backend, back) || !ggml_backend_supports_op(backend, neg))
        {
            ggml_free(ctx);
            return -1;
        }
        back = ggml_cont(ctx, back);
        neg = ggml_cont(ctx, neg);
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, back);
        ggml_build_forward_expand(graph, neg);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> xv(static_cast<std::size_t>(ggml_nelements(x)));
        std::mt19937 rng(1234 + mode + (view ? 10 : 0));
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& v : xv) v = normal(rng);
        std::vector<int32_t> nv(pos.size());
        for (std::size_t i = 0; i < pos.size(); i++) nv[i] = -pos[i];
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(pp, pos.data(), 0, ggml_nbytes(pp));
        ggml_backend_tensor_set(pn, nv.data(), 0, ggml_nbytes(pn));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "graph compute failed\n");
            std::exit(1);
        }
        std::vector<float> a(static_cast<std::size_t>(ggml_nelements(back))), b(a.size());
        ggml_backend_tensor_get(back, a.data(), 0, ggml_nbytes(back));
        ggml_backend_tensor_get(neg, b.data(), 0, ggml_nbytes(neg));
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        bool equal = true;
        double peak = 0;
        for (std::size_t i = 0; i < a.size(); i++)
        {
            peak = std::fmax(peak, std::fabs(a[i]));
            worst = std::fmax(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
            if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) equal = false;
        }
        if (peak > 0) worst /= peak;
        return equal ? 1 : worst <= allowance ? 2 : 0;
    }
}

int main(int argc, char** argv)
{
    const std::string which = argc > 1 ? argv[1] : "cpu";
    ggml_backend_t backend = nullptr;
    if (which == "cpu") backend = ggml_backend_cpu_init();
#if defined(TSG_TEST_METAL)
    else if (which == "metal") backend = ggml_backend_metal_init();
#endif
#if defined(TSG_TEST_CUDA)
    else if (which == "cuda") backend = ggml_backend_cuda_init(0);
#endif
#if defined(TSG_TEST_VULKAN)
    else if (which == "vulkan") backend = ggml_backend_vk_get_device_count() > 0 ? ggml_backend_vk_init(0) : nullptr;
#endif
    if (backend == nullptr)
    {
        std::printf("rope-inverse %s: backend unavailable (not run)\n", which.c_str());
        return 77;
    }
    // CUDA: one product's FMA rounding (header). Everywhere else bit for bit.
    const double allowance = which == "cuda" ? std::ldexp(1.0, -21) : 0.0;
    int ran = 0, failed = 0;
    for (int mode : { 0, 2 })
        for (bool y : { false, true })
            for (bool view : { false, true })
            {
                double worst = 0;
                const int r = check(backend, mode, y ? yarn() : raw(), view, allowance, worst);
                std::printf("rope-inverse %s mode %d %s %s: %s", ggml_backend_name(backend), mode, y ? "yarn" : "raw",
                            view ? "tail view" : "contiguous",
                            r < 0 ? "not run (no kernel)\n" : r == 1 ? "rope_ext(-p) == rope_ext_back(p) bit for bit\n"
                            : r == 2 ? "within one FMA rounding" : "DIFFER");
                if (r == 0 || r == 2) std::printf(", largest difference %.3g of the peak (allowed %.3g)\n", worst, allowance);
                if (r >= 0) ran++;
                if (r == 0) failed++;
            }
    ggml_backend_free(backend);
    if (ran == 0) return 77;
    return failed == 0 ? 0 : 1;
}
