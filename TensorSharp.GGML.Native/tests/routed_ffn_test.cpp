// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The routed experts' CUDA kernels (tsg_routed_ffn.h) against the same arithmetic in F64 on the host: ggml's own dequantized
// weights, the tokens rounded to int8 in blocks of 32 as the kernels define it (in two parts for IQ1_M). Then that the kernels are
// no further than ggml-cuda's MUL_MAT_ID from the products of the tokens as they are, that a route's bits do not depend on the routes
// computed beside it, the sums of a token's routes, and (with `bench`) the time beside MUL_MAT_ID.
#include "tsg_routed_ffn.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace
{
    void require(bool condition, const std::string& message)
    {
        if (condition) return;
        std::fprintf(stderr, "%s\n", message.c_str());
        std::exit(1);
    }

    std::mt19937_64 g_random(20261222);

    // `experts` matrices [K, M] of any codes the type has (every bit pattern of the three is a weight), their scales near `d`.
    std::vector<std::uint8_t> random_stack(ggml_type type, int K, int M, int experts, float d)
    {
        const std::size_t block = ggml_type_size(type);
        std::vector<std::uint8_t> bytes(ggml_row_size(type, K) * M * experts);
        for (std::uint8_t& b : bytes) b = static_cast<std::uint8_t>(g_random());
        std::uniform_real_distribution<float> scale(0.5f * d, 2.0f * d);
        for (std::size_t at = 0; at < bytes.size(); at += block)
        {
            const ggml_fp16_t h = ggml_fp32_to_fp16(scale(g_random));
            if (type != GGML_TYPE_IQ1_M) { std::memcpy(&bytes[at], &h, 2); continue; }
            // The scale lies in the top 4 bits of the block's last 4 words, lowest first.
            for (int i = 0; i < 4; ++i)
            {
                std::uint16_t word;
                std::memcpy(&word, &bytes[at + 48 + 2 * i], 2);
                word = static_cast<std::uint16_t>((word & 0x0FFF) | (((h >> (4 * i)) & 0xF) << 12));
                std::memcpy(&bytes[at + 48 + 2 * i], &word, 2);
            }
        }
        return bytes;
    }

    // x in blocks of 32 as int8 codes of its peak's 127th; with two parts, what that leaves in codes of 1/254 of one.
    std::vector<double> rounded(const float* x, int K, int parts)
    {
        std::vector<double> out(static_cast<std::size_t>(K));
        for (int b = 0; b < K; b += 32)
        {
            float peak = 0.0f;
            for (int i = 0; i < 32; ++i) peak = std::max(peak, std::fabs(x[b + i]));
            const float per = peak > 1e-30f ? 127.0f / peak : 0.0f;
            for (int i = 0; i < 32; ++i)
            {
                const float first = std::rint(x[b + i] * per);
                double& to = out[static_cast<std::size_t>(b + i)];
                to = first * static_cast<double>(peak / 127.0f);
                if (parts == 2) to += std::rint(std::fma(x[b + i], per, -first) * 254.0f) * static_cast<double>(peak / (127.0f * 254.0f));
            }
        }
        return out;
    }

    struct Case
    {
        ggml_type type[3];
        int hidden, n_ff, experts, tokens, used;
        float limit;
    };

    struct Device
    {
        ggml_backend_t backend;
        std::vector<ggml_backend_buffer_t> held;
        ~Device() { for (ggml_backend_buffer_t b : held) ggml_backend_buffer_free(b); }
        // Device memory holding `bytes` (`size` of it, uninitialized past them).
        char* memory(std::size_t size, const void* bytes = nullptr, std::size_t count = 0)
        {
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), std::max<std::size_t>(size, 256));
            require(b != nullptr, "device memory");
            held.push_back(b);
            if (bytes != nullptr)
            {
                ggml_tensor view = as_bytes(b, count);
                ggml_backend_tensor_set(&view, bytes, 0, count);
            }
            return static_cast<char*>(ggml_backend_buffer_get_base(b));
        }
        std::vector<float> read(const char* at, std::size_t floats)
        {
            for (ggml_backend_buffer_t b : held)
                if (ggml_backend_buffer_get_base(b) == at)
                {
                    std::vector<float> out(floats);
                    ggml_tensor view = as_bytes(b, floats * sizeof(float));
                    ggml_backend_synchronize(backend);
                    ggml_backend_tensor_get(&view, out.data(), 0, floats * sizeof(float));
                    return out;
                }
            require(false, "reading unknown memory");
            return {};
        }
        static ggml_tensor as_bytes(ggml_backend_buffer_t b, std::size_t n)
        {
            ggml_tensor view{};
            view.type = GGML_TYPE_I8;
            view.ne[0] = static_cast<std::int64_t>(n);
            view.ne[1] = view.ne[2] = view.ne[3] = 1;
            view.nb[0] = 1;
            view.nb[1] = view.nb[2] = view.nb[3] = n;
            view.buffer = b;
            view.data = ggml_backend_buffer_get_base(b);
            return view;
        }
    };

    struct Inputs
    {
        std::vector<std::uint8_t> w[3];
        std::vector<float> x;
        std::vector<tsg::RoutedFfnRoute> routes;
        tsg::RoutedFfnStacks stacks;
        char* x_at = nullptr;
    };

    Inputs inputs_of(Device& device, const Case& c)
    {
        Inputs in;
        in.stacks.hidden = c.hidden;
        in.stacks.n_ff = c.n_ff;
        in.stacks.limit = c.limit;
        for (int p = 0; p < 3; ++p)
        {
            const int K = p == 2 ? c.n_ff : c.hidden, M = p == 2 ? c.hidden : c.n_ff;
            in.w[p] = random_stack(c.type[p], K, M, c.experts, c.type[p] == GGML_TYPE_IQ1_M ? 0.01f : 0.0005f);
            in.stacks.w[p] = device.memory(in.w[p].size(), in.w[p].data(), in.w[p].size());
            in.stacks.stride[p] = in.w[p].size() / static_cast<std::size_t>(c.experts);
            in.stacks.type[p] = c.type[p];
        }
        std::normal_distribution<float> normal(0.0f, 1.0f);
        in.x.resize(static_cast<std::size_t>(c.hidden) * c.tokens);
        for (float& v : in.x) v = normal(g_random);
        // A block of zeros and an outlier: what rounding against a block's peak must take.
        std::fill_n(in.x.begin() + 64, 32, 0.0f);
        in.x[static_cast<std::size_t>(c.hidden)] = 300.0f;
        in.x_at = device.memory(in.x.size() * sizeof(float), in.x.data(), in.x.size() * sizeof(float));
        // Skewed routes: some experts get hundreds, some one, some none; a token's experts differ.
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        for (int token = 0; token < c.tokens; ++token)
        {
            std::vector<int> taken;
            while (static_cast<int>(taken.size()) < std::min(c.used, c.experts))
            {
                const float u = uniform(g_random);
                const int e = std::min(c.experts - 1, static_cast<int>(u * u * c.experts));
                if (std::find(taken.begin(), taken.end(), e) != taken.end()) continue;
                taken.push_back(e);
                in.routes.push_back({ e, token, static_cast<std::int32_t>(in.routes.size()), 0.05f + uniform(g_random) });
            }
        }
        return in;
    }

    // ggml's three products of every route [hidden, routes], unweighted, and the shortest of `runs` times (ms). Empty: no room.
    std::vector<float> ggml_products(ggml_backend_t backend, const Case& c, const Inputs& in, int runs, double& best)
    {
        ggml_context* ctx = ggml_init({ ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true });
        ggml_tensor* w[3];
        for (int p = 0; p < 3; ++p) w[p] = ggml_new_tensor_3d(ctx, c.type[p], p == 2 ? c.n_ff : c.hidden, p == 2 ? c.hidden : c.n_ff, c.experts);
        ggml_tensor* x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.hidden, 1, c.tokens);
        ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.used, c.tokens);
        ggml_tensor* gate = ggml_mul_mat_id(ctx, w[0], x, ids), * up = ggml_mul_mat_id(ctx, w[1], x, ids);
        if (c.limit > 0.0f)
        {
            gate = ggml_clamp(ctx, gate, -INFINITY, c.limit);
            up = ggml_clamp(ctx, up, -c.limit, c.limit);
        }
        ggml_tensor* down = ggml_mul_mat_id(ctx, w[2], ggml_mul(ctx, ggml_silu(ctx, gate), up), ids);
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, down);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> out;
        best = 1e9;
        if (buffer != nullptr)
        {
            for (int p = 0; p < 3; ++p) ggml_backend_tensor_set(w[p], in.w[p].data(), 0, in.w[p].size());
            ggml_backend_tensor_set(x, in.x.data(), 0, in.x.size() * sizeof(float));
            std::vector<std::int32_t> of;
            for (const tsg::RoutedFfnRoute& route : in.routes) of.push_back(route.expert);
            ggml_backend_tensor_set(ids, of.data(), 0, of.size() * sizeof(std::int32_t));
            for (int i = 0; i < runs; ++i)
            {
                const auto t0 = std::chrono::steady_clock::now();
                require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "ggml's products");
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            out.resize(static_cast<std::size_t>(ggml_nelements(down)));
            ggml_backend_tensor_get(down, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buffer);
        }
        ggml_free(ctx);
        return out;
    }

    void check(ggml_backend_t backend, const Case& c)
    {
        const std::string name = std::string(ggml_type_name(c.type[0])) + "/" + ggml_type_name(c.type[1]) + "/" + ggml_type_name(c.type[2])
            + " " + std::to_string(c.hidden) + "x" + std::to_string(c.n_ff) + ", " + std::to_string(c.tokens) + " tokens";
        Device device{ backend, {} };
        const Inputs in = inputs_of(device, c);
        const int types[3] = { c.type[0], c.type[1], c.type[2] };
        require(tsg::cuda_routed_ffn_takes(backend, types, c.hidden, c.n_ff), name + ": not taken");
        const std::size_t R = in.routes.size(), hidden = static_cast<std::size_t>(c.hidden);
        char* work = device.memory(std::max(tsg::cuda_routed_ffn_work_bytes(c.hidden, c.n_ff, true), tsg::cuda_routed_ffn_fold_bytes(c.used, c.tokens)));
        char* rows = device.memory(R * hidden * sizeof(float));
        tsg::cuda_routed_ffn_rows(backend, in.stacks, reinterpret_cast<const float*>(in.x_at), in.routes, reinterpret_cast<float*>(rows), work);
        const std::vector<float> got = device.read(rows, R * hidden);

        // F64 on ggml's dequantized weights; a sample of the routes. The bound is relative to the sum of the products' magnitudes.
        std::vector<float> w[3];
        for (int p = 0; p < 3; ++p)
        {
            const int K = p == 2 ? c.n_ff : c.hidden, M = p == 2 ? c.hidden : c.n_ff;
            w[p].resize(static_cast<std::size_t>(K) * M * c.experts);
            ggml_get_type_traits(c.type[p])->to_float(in.w[p].data(), w[p].data(), static_cast<std::int64_t>(w[p].size()));
        }
        const double limit = c.limit > 0.0f ? c.limit : INFINITY;
        double unused = 0.0;
        const std::vector<float> ggml = ggml_products(backend, c, in, 1, unused);
        require(ggml.size() == R * hidden, name + ": no room for ggml's products");
        // weight * down(silu(gate(x)) * up(x)) of a route, the operands rounded to int8 or as they are.
        const int parts_x = c.type[0] == GGML_TYPE_IQ1_M || c.type[1] == GGML_TYPE_IQ1_M ? 2 : 1, parts_act = c.type[2] == GGML_TYPE_IQ1_M ? 2 : 1;
        auto product = [&](const tsg::RoutedFfnRoute& route, bool int8) {
            const float* token = &in.x[static_cast<std::size_t>(route.row) * hidden];
            const std::vector<double> x = int8 ? rounded(token, c.hidden, parts_x) : std::vector<double>(token, token + hidden);
            std::vector<double> act(static_cast<std::size_t>(c.n_ff));
            for (int m = 0; m < c.n_ff; ++m)
            {
                double y[2] = {};
                for (int p = 0; p < 2; ++p)
                {
                    const float* row = &w[p][(static_cast<std::size_t>(route.expert) * c.n_ff + m) * hidden];
                    for (int k = 0; k < c.hidden; ++k) y[p] += row[k] * x[static_cast<std::size_t>(k)];
                }
                const double gate = std::min(y[0], limit), up = std::max(-limit, std::min(y[1], limit));
                act[static_cast<std::size_t>(m)] = gate / (1.0 + std::exp(-gate)) * up;
            }
            if (int8) act = rounded(std::vector<float>(act.begin(), act.end()).data(), c.n_ff, parts_act);
            std::vector<double> out(hidden);
            for (int h = 0; h < c.hidden; ++h)
            {
                const float* row = &w[2][(static_cast<std::size_t>(route.expert) * c.hidden + h) * c.n_ff];
                double sum = 0.0;
                for (int k = 0; k < c.n_ff; ++k) sum += row[k] * act[static_cast<std::size_t>(k)];
                out[static_cast<std::size_t>(h)] = sum * route.weight;
            }
            return out;
        };
        double worst = 0.0;
        // Against the unrounded products, over the sampled routes: the squared error, and the size along them (1: unbiased).
        double size = 0.0, off[2] = {}, along[2] = {};
        const std::size_t step = std::max<std::size_t>(1, R / 48);
        for (std::size_t r = 0; r < R; r += step)
        {
            const std::vector<double> want = product(in.routes[r], true), exact = product(in.routes[r], false);
            double gap = 0.0, whole = 0.0;
            for (std::size_t h = 0; h < hidden; ++h)
            {
                const double mine = got[r * hidden + h], theirs = double(ggml[r * hidden + h]) * in.routes[r].weight;
                gap += (mine - want[h]) * (mine - want[h]);
                whole += want[h] * want[h];
                size += exact[h] * exact[h];
                off[0] += (mine - exact[h]) * (mine - exact[h]);
                off[1] += (theirs - exact[h]) * (theirs - exact[h]);
                along[0] += mine * exact[h];
                along[1] += theirs * exact[h];
            }
            worst = std::max(worst, std::sqrt(gap / whole));
        }
        // (The host's act differs from the device's in its last bits, and with it now and then by one int8 step.)
        std::printf("%-46s %5zu routes: worst relative L2 %.2e; from the unrounded products %.3e (ggml %.3e), along them %.6f (ggml %.6f)\n",
            name.c_str(), R, worst, std::sqrt(off[0] / size), std::sqrt(off[1] / size), along[0] / size, along[1] / size);
        require(worst < 2e-3, name + ": the kernels are not the reference's products");
        require(std::sqrt(off[0]) <= 1.05 * std::sqrt(off[1]) + 1e-4 * std::sqrt(size), name + ": further from the unrounded products than ggml's");

        // Other routes beside a route, another order, half as many: its bits stay.
        std::vector<tsg::RoutedFfnRoute> some;
        for (std::size_t r = 0; r < R; r += 2) some.push_back(in.routes[R - 1 - r]);
        char* again = device.memory(R * hidden * sizeof(float));
        tsg::cuda_routed_ffn_rows(backend, in.stacks, reinterpret_cast<const float*>(in.x_at), some, reinterpret_cast<float*>(again), work);
        const std::vector<float> other = device.read(again, R * hidden);
        for (const tsg::RoutedFfnRoute& route : some)
            require(std::memcmp(&other[static_cast<std::size_t>(route.to) * hidden], &got[static_cast<std::size_t>(route.to) * hidden], hidden * sizeof(float)) == 0,
                name + ": a route's output depends on the routes beside it");

        // A token's sum, in the experts' order; a token without routes is zero. Then the same through the fold.
        std::vector<tsg::RoutedFfnRoute> most(in.routes.begin(), in.routes.end());
        most.erase(std::remove_if(most.begin(), most.end(), [](const auto& r) { return r.row == 1; }), most.end());
        std::vector<float> want(static_cast<std::size_t>(c.tokens) * hidden, 0.0f);
        std::vector<tsg::RoutedFfnRoute> ordered = most;
        std::stable_sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) { return a.expert < b.expert; });
        int depth = 0;
        std::vector<int> count(static_cast<std::size_t>(c.tokens), 0);
        std::vector<std::int32_t> rows_of(static_cast<std::size_t>(c.tokens) * c.used, -1);
        for (const tsg::RoutedFfnRoute& route : ordered)
        {
            for (std::size_t h = 0; h < hidden; ++h)
                want[static_cast<std::size_t>(route.row) * hidden + h] += got[static_cast<std::size_t>(route.to) * hidden + h];
            int& k = count[static_cast<std::size_t>(route.row)];
            rows_of[static_cast<std::size_t>(k++) * c.tokens + route.row] = route.to;
            depth = std::max(depth, k);
        }
        char* out = device.memory(want.size() * sizeof(float));
        tsg::cuda_routed_ffn_sums(backend, in.stacks, reinterpret_cast<const float*>(in.x_at), most, reinterpret_cast<float*>(out), c.tokens, work);
        const std::vector<float> sums = device.read(out, want.size());
        double gap = 0.0, whole = 0.0;
        for (std::size_t i = 0; i < want.size(); ++i) { gap += std::pow(double(sums[i]) - want[i], 2); whole += double(want[i]) * want[i]; }
        require(std::sqrt(gap / whole) < 1e-6, name + ": the sums differ from the rows'");
        for (std::size_t h = 0; h < hidden; ++h) require(sums[hidden + h] == 0.0f, name + ": a token without routes is not zero");
        tsg::cuda_routed_ffn_fold(backend, reinterpret_cast<const float*>(rows), c.hidden, rows_of.data(), depth, c.tokens, reinterpret_cast<float*>(out), false, work);
        require(device.read(out, want.size()) == want, name + ": the fold is not the rows' sum in order");
        tsg::cuda_routed_ffn_fold(backend, reinterpret_cast<const float*>(rows), c.hidden, rows_of.data(), depth, c.tokens, reinterpret_cast<float*>(out), true, work);
        for (const tsg::RoutedFfnRoute& route : ordered)
            for (std::size_t h = 0; h < hidden; ++h)
                want[static_cast<std::size_t>(route.row) * hidden + h] += got[static_cast<std::size_t>(route.to) * hidden + h];
        require(device.read(out, want.size()) == want, name + ": the fold does not add to what was there");
    }

    // DeepSeek V4.1 Flash 1214's experts: the kernels beside ggml's products of the same routes.
    void bench(ggml_backend_t backend, const Case& c)
    {
        Device device{ backend, {} };
        const Inputs in = inputs_of(device, c);
        const std::size_t R = in.routes.size();
        char* work = device.memory(tsg::cuda_routed_ffn_work_bytes(c.hidden, c.n_ff, true));
        char* out = device.memory(static_cast<std::size_t>(c.tokens) * c.hidden * sizeof(float));
        double best = 1e9;
        for (int i = 0; i < 5; ++i)
        {
            ggml_backend_synchronize(backend);
            const auto t0 = std::chrono::steady_clock::now();
            tsg::cuda_routed_ffn_sums(backend, in.stacks, reinterpret_cast<const float*>(in.x_at), in.routes, reinterpret_cast<float*>(out), c.tokens, work);
            ggml_backend_synchronize(backend);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        double ggml_best = 0.0;
        (void)ggml_products(backend, c, in, 3, ggml_best);
        std::printf("bench %s/%s/%s, %zu routes of %d experts: %.1f ms, ggml's three products %.1f ms\n", ggml_type_name(c.type[0]),
            ggml_type_name(c.type[1]), ggml_type_name(c.type[2]), R, c.experts, best, ggml_best);
    }
}

int main(int argc, char** argv)
{
    if (ggml_backend_cuda_get_device_count() == 0) { std::printf("no CUDA device\n"); return 77; }
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    require(backend != nullptr, "CUDA backend");
    constexpr ggml_type M1 = GGML_TYPE_IQ1_M, XXS = GGML_TYPE_IQ2_XXS, XS = GGML_TYPE_IQ2_XS;
    const int taken[3] = { M1, M1, M1 }, other[3] = { M1, GGML_TYPE_Q4_K, M1 };
    if (!tsg::cuda_routed_ffn_takes(backend, taken, 256, 256)) { std::printf("this device has no int8 tensor-core step\n"); return 77; }
    require(!tsg::cuda_routed_ffn_takes(backend, other, 256, 256), "Q4_K is not one of its types");
    require(!tsg::cuda_routed_ffn_takes(backend, taken, 288, 256), "288 is not whole blocks");
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0)
    {
        for (const ggml_type t : { M1, XXS, XS }) bench(backend, { { t, t, t }, 5120, 2304, 64, 2048, 6, 10.0f });
        ggml_backend_free(backend);
        return 0;
    }
    for (const ggml_type a : { M1, XXS, XS })
        for (const ggml_type b : { M1, XXS, XS })
            check(backend, { { a, b, a == M1 ? XS : a == XXS ? M1 : XXS }, 512, 256, 7, 65, 3, 10.0f });
    for (const ggml_type t : { M1, XXS, XS })
    {
        check(backend, { { t, t, t }, 256, 512, 5, 1500, 4, 0.0f });       // several batches, whole tiles, no clamp
        check(backend, { { t, t, t }, 5120, 2304, 3, 40, 2, 10.0f });      // DeepSeek V4.1 Flash's experts
    }
    ggml_backend_free(backend);
    std::printf("ok\n");
    return 0;
}
