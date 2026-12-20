// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

// The host MoE decode kernel (TSGgml_HostExpertRowsClamped / TSGgml_HostExpertRowsAct: the one-row cold routes of a tiered
// seam) timed on one MoE layer of a real GGUF, its routed experts read from the model's mapping, with and without
// accelerator work beside it:
//
//   none      the kernel alone (no backend made)
//   idle      the backend made and idle
//   thread    another thread computes a graph on the backend back to back (its submits and fence waits run all along)
//   overlap   each call as a tiered decode seam runs it: a graph submitted without a wait, the kernel, then a synchronize
//   ggml      the same layer as ggml's own CPU graph (MUL_MAT_ID gate and up, SwiGLU, MUL_MAT_ID down, the routes' weighted
//             sum) on ggml-cpu with --threads threads: what llama.cpp runs for a layer whose experts stay on the CPU
//
// The graph is `--graph-products` products of a resident F16 [hidden, 8192] weight with one row (about a tier part's
// device time at 4: ~0.4 ms on an A40). Every expert the calls route to is read once before timing (no disk reads timed).
//
// Build (Linux, against the libGgmlOps.so of a TensorSharp build; ggml's API is exported from it):
//   g++ -O2 -std=c++17 -I ExternalProjects/ggml/include eng/host-moe-kernel-bench.cpp -L BIN -lGgmlOps -Wl,-rpath,BIN -lpthread
// Run:
//   ./a.out --gguf <first shard> --layer 10 --backend Vulkan0|CUDA0|none --mode none,idle,thread,overlap [--routes 2]
//           [--experts 64] [--calls 2000] [--graph-products 4] [--limit 10] [--threads 7] [--gap-us 0]
// --gap-us sleeps that long between calls (as a decode step's accelerator segment does between two host layers).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" int TSGgml_HostExpertRowsClamped(const void* gate, const void* up, const void* down, int gate_type, int up_type,
                                            int down_type, int num_experts, int hidden, int n_ff, int n_used, int rows,
                                            const float* x, const std::int32_t* ids, const float* weights,
                                            const std::uint8_t* skip, float* out, float limit);

namespace
{
    struct Stack { const std::uint8_t* data = nullptr; int type = 0; std::int64_t ne0 = 0, ne1 = 0, ne2 = 0; std::size_t bytes = 0; };

    // A tensor of the model by name, found in whichever shard holds it (a sharded GGUF names its siblings -0000N-of-0000M).
    bool find_tensor(const std::string& first, const std::string& name, Stack& out)
    {
        std::vector<std::string> shards{first};
        const auto at = first.find("-00001-of-");
        if (at != std::string::npos)
        {
            const int n = std::atoi(first.substr(at + 10, 5).c_str());
            for (int i = 2; i <= n; ++i)
            {
                char idx[16];
                std::snprintf(idx, sizeof(idx), "%05d", i);
                std::string s = first;
                s.replace(at + 1, 5, idx);
                shards.push_back(s);
            }
        }
        for (const std::string& path : shards)
        {
            ggml_context* meta = nullptr;
            gguf_init_params ip{true, &meta};
            gguf_context* g = gguf_init_from_file(path.c_str(), ip);
            if (g == nullptr) continue;
            const std::int64_t id = gguf_find_tensor(g, name.c_str());
            if (id >= 0)
            {
                ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
                const std::size_t offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
                const int fd = open(path.c_str(), O_RDONLY);
                struct stat st{};
                fstat(fd, &st);
                void* map = mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
                close(fd);
                if (map == MAP_FAILED) { std::fprintf(stderr, "mmap %s failed\n", path.c_str()); std::exit(1); }
                out.data = static_cast<const std::uint8_t*>(map) + offset;
                out.type = t->type;
                out.ne0 = t->ne[0]; out.ne1 = t->ne[1]; out.ne2 = t->ne[2];
                out.bytes = ggml_nbytes(t);
                gguf_free(g);
                ggml_free(meta);
                return true;
            }
            gguf_free(g);
            ggml_free(meta);
        }
        return false;
    }

    double median(std::vector<double> v)
    {
        if (v.empty()) return 0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
}

int main(int argc, char** argv)
{
    std::string gguf, backend_name = "none", modes = "none,idle,thread,overlap";
    int layer = 10, routes = 2, n_experts = 64, calls = 2000, products = 4, threads = 0, gap_us = 0;
    float limit = 10.0f;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--gguf") gguf = v;
        else if (k == "--layer") layer = std::atoi(v.c_str());
        else if (k == "--backend") backend_name = v;
        else if (k == "--mode") modes = v;
        else if (k == "--routes") routes = std::atoi(v.c_str());
        else if (k == "--experts") n_experts = std::atoi(v.c_str());
        else if (k == "--calls") calls = std::atoi(v.c_str());
        else if (k == "--graph-products") products = std::atoi(v.c_str());
        else if (k == "--limit") limit = static_cast<float>(std::atof(v.c_str()));
        else if (k == "--threads") threads = std::atoi(v.c_str());
        else if (k == "--gap-us") gap_us = std::atoi(v.c_str());
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (gguf.empty()) { std::fprintf(stderr, "--gguf is required\n"); return 2; }

    Stack gate, up, down;
    const std::string p = "blk." + std::to_string(layer) + ".";
    if (!find_tensor(gguf, p + "ffn_gate_exps.weight", gate) || !find_tensor(gguf, p + "ffn_up_exps.weight", up)
        || !find_tensor(gguf, p + "ffn_down_exps.weight", down))
    {
        std::fprintf(stderr, "layer %d's expert stacks not found\n", layer);
        return 1;
    }
    const int hidden = static_cast<int>(gate.ne0), n_ff = static_cast<int>(gate.ne1), num_experts = static_cast<int>(gate.ne2);
    std::printf("layer %d: %d experts, hidden %d, n_ff %d, types %s/%s/%s, %.2f MB an expert\n", layer, num_experts, hidden, n_ff,
                ggml_type_name(static_cast<ggml_type>(gate.type)), ggml_type_name(static_cast<ggml_type>(up.type)),
                ggml_type_name(static_cast<ggml_type>(down.type)),
                (gate.bytes + up.bytes + down.bytes) / static_cast<double>(num_experts) / 1e6);

    // The experts the calls route to, read once (page cache, mapped) before timing.
    std::mt19937 rng(1234);
    std::vector<int> set(num_experts);
    for (int e = 0; e < num_experts; ++e) set[e] = e;
    std::shuffle(set.begin(), set.end(), rng);
    set.resize(std::min(n_experts, num_experts));
    volatile std::uint64_t sink = 0;
    for (int e : set)
        for (const Stack* s : {&gate, &up, &down})
        {
            const std::size_t per = s->bytes / num_experts;
            const std::uint8_t* b = s->data + per * e;
            for (std::size_t o = 0; o < per; o += 4096) sink += b[o];
        }

    std::vector<float> x(hidden), out(hidden), w(routes);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (float& v : x) v = nd(rng);
    for (int k = 0; k < routes; ++k) w[k] = 0.3f / (k + 1);
    std::vector<std::int32_t> ids_all(static_cast<std::size_t>(calls) * routes);
    for (int c = 0; c < calls; ++c)
        for (int k = 0; k < routes; ++k)
        {
            int e;
            bool dup;
            do
            {
                e = set[rng() % set.size()];
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids_all[static_cast<std::size_t>(c) * routes + j] == e;
            } while (dup);
            ids_all[static_cast<std::size_t>(c) * routes + k] = e;
        }

    // The accelerator's graph: `products` products of a resident F16 weight with one row.
    ggml_backend_t be = nullptr;
    ggml_context* gctx = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_backend_buffer_t gbuf = nullptr;
    if (backend_name != "none")
    {
        be = ggml_backend_init_by_name(backend_name.c_str(), nullptr);
        if (be == nullptr) { std::fprintf(stderr, "backend %s not available\n", backend_name.c_str()); return 1; }
        ggml_init_params ip{ggml_tensor_overhead() * (products * 2 + 8) + ggml_graph_overhead(), nullptr, true};
        gctx = ggml_init(ip);
        ggml_tensor* W = ggml_new_tensor_2d(gctx, GGML_TYPE_F16, hidden, 8192);
        ggml_tensor* v = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, hidden, 1);
        graph = ggml_new_graph(gctx);
        for (int i = 0; i < products; ++i) ggml_build_forward_expand(graph, ggml_mul_mat(gctx, W, v));
        gbuf = ggml_backend_alloc_ctx_tensors(gctx, be);
        std::vector<std::uint16_t> wh(static_cast<std::size_t>(hidden) * 8192, 0x3c00);   // 1.0
        ggml_backend_tensor_set(W, wh.data(), 0, wh.size() * 2);
        ggml_backend_tensor_set(v, x.data(), 0, x.size() * 4);
        for (int i = 0; i < 20; ++i) ggml_backend_graph_compute(be, graph);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) ggml_backend_graph_compute(be, graph);
        std::printf("graph: %d products of [%d, 8192] F16, %.3f ms a compute (synchronous)\n", products, hidden,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100);
    }

    auto kernel = [&](int c) {
        const int ok = TSGgml_HostExpertRowsClamped(gate.data, up.data, down.data, gate.type, up.type, down.type, num_experts, hidden,
                                                    n_ff, routes, 1, x.data(), ids_all.data() + static_cast<std::size_t>(c) * routes,
                                                    w.data(), nullptr, out.data(), limit);
        if (!ok) { std::fprintf(stderr, "the kernel declined the layer\n"); std::exit(1); }
    };
    for (int c = 0; c < 50; ++c) kernel(c % calls);   // warm the team

    // ggml's own CPU graph of the layer (mode "ggml"), over the same mapped stacks, built once and recomputed per call.
    ggml_backend_t cpu = nullptr;
    ggml_context* cctx = nullptr;
    ggml_cgraph* cgraph = nullptr;
    ggml_tensor *c_x = nullptr, *c_ids = nullptr, *c_w = nullptr, *c_out = nullptr;
    std::vector<ggml_backend_buffer_t> cbufs;
    if (modes.find("ggml") != std::string::npos)
    {
        cpu = ggml_backend_cpu_init();
        if (threads > 0) ggml_backend_cpu_set_n_threads(cpu, threads);
        ggml_init_params ip{ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
        cctx = ggml_init(ip);
        auto stack = [&](const Stack& st) {
            ggml_tensor* t = ggml_new_tensor_3d(cctx, static_cast<ggml_type>(st.type), st.ne0, st.ne1, st.ne2);
            ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(const_cast<std::uint8_t*>(st.data), st.bytes);
            ggml_backend_tensor_alloc(b, t, const_cast<std::uint8_t*>(st.data));
            cbufs.push_back(b);
            return t;
        };
        ggml_tensor* g_e = stack(gate);
        ggml_tensor* u_e = stack(up);
        ggml_tensor* d_e = stack(down);
        c_x = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, hidden, 1, 1);
        c_ids = ggml_new_tensor_2d(cctx, GGML_TYPE_I32, routes, 1);
        c_w = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, 1, routes, 1);
        ggml_tensor* g = ggml_mul_mat_id(cctx, g_e, c_x, c_ids);            // [n_ff, routes, 1]
        ggml_tensor* u = ggml_mul_mat_id(cctx, u_e, c_x, c_ids);
        ggml_tensor* h = ggml_swiglu_split(cctx, g, u);
        ggml_tensor* d = ggml_mul_mat_id(cctx, d_e, h, c_ids);              // [hidden, routes, 1]
        ggml_tensor* wd = ggml_mul(cctx, d, c_w);
        ggml_tensor* sum = ggml_view_2d(cctx, wd, hidden, 1, wd->nb[1], 0);
        for (int k = 1; k < routes; ++k)
            sum = ggml_add(cctx, sum, ggml_view_2d(cctx, wd, hidden, 1, wd->nb[1], static_cast<std::size_t>(k) * wd->nb[1]));
        c_out = sum;
        cgraph = ggml_new_graph(cctx);
        ggml_build_forward_expand(cgraph, c_out);
        ggml_backend_buffer_t io = ggml_backend_alloc_ctx_tensors(cctx, cpu);   // the inputs and the graph's intermediates
        cbufs.push_back(io);
        ggml_backend_tensor_set(c_x, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(c_w, w.data(), 0, w.size() * sizeof(float));
    }
    auto ggml_call = [&](int c) {
        ggml_backend_tensor_set(c_ids, ids_all.data() + static_cast<std::size_t>(c) * routes, 0, static_cast<std::size_t>(routes) * 4);
        ggml_backend_graph_compute(cpu, cgraph);
        ggml_backend_tensor_get(c_out, out.data(), 0, out.size() * sizeof(float));
    };
    if (cpu != nullptr)
        for (int c = 0; c < 50; ++c) ggml_call(c % calls);

    std::string rest = modes;
    while (!rest.empty())
    {
        const auto comma = rest.find(',');
        const std::string mode = rest.substr(0, comma);
        rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        if (mode == "ggml")
        {
            std::vector<double> t(static_cast<std::size_t>(calls));
            for (int c = 0; c < calls; ++c)
            {
                if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
                const auto t0 = std::chrono::steady_clock::now();
                ggml_call(c);
                t[c] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            }
            double mean = 0;
            for (double v : t) mean += v;
            mean /= calls;
            std::printf("%-8s ggml-cpu graph median %8.1f us, mean %8.1f us (%.1f us a route), %d threads\n", mode.c_str(), median(t), mean,
                        mean / routes, threads);
            std::fflush(stdout);
            continue;
        }
        if (be == nullptr && mode != "none") { std::printf("%-8s skipped (no backend)\n", mode.c_str()); continue; }
        std::atomic<bool> stop{false};
        std::atomic<long long> graphs{0};
        std::thread load;
        if (mode == "thread")
            load = std::thread([&] { while (!stop.load()) { ggml_backend_graph_compute(be, graph); graphs.fetch_add(1); } });
        std::vector<double> kern(static_cast<std::size_t>(calls)), total(static_cast<std::size_t>(calls));
        for (int c = 0; c < calls; ++c)
        {
            if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
            const auto t0 = std::chrono::steady_clock::now();
            if (mode == "overlap") ggml_backend_graph_compute_async(be, graph);
            const auto t1 = std::chrono::steady_clock::now();
            kernel(c);
            const auto t2 = std::chrono::steady_clock::now();
            if (mode == "overlap") ggml_backend_synchronize(be);
            const auto t3 = std::chrono::steady_clock::now();
            kern[c] = std::chrono::duration<double, std::micro>(t2 - t1).count();
            total[c] = std::chrono::duration<double, std::micro>(t3 - t0).count();
        }
        stop = true;
        if (load.joinable()) load.join();
        double mean = 0;
        for (double v : kern) mean += v;
        mean /= calls;
        std::printf("%-8s kernel median %8.1f us, mean %8.1f us (%.1f us a route); a call with its graph median %8.1f us%s\n",
                    mode.c_str(), median(kern), mean, mean / routes, median(total),
                    mode == "thread" ? (" (" + std::to_string(graphs.load()) + " graphs beside)").c_str() : "");
        std::fflush(stdout);
    }
    for (ggml_backend_buffer_t b : cbufs) ggml_backend_buffer_free(b);
    if (cctx != nullptr) ggml_free(cctx);
    if (cpu != nullptr) ggml_backend_free(cpu);
    if (gbuf != nullptr) ggml_backend_buffer_free(gbuf);
    if (gctx != nullptr) ggml_free(gctx);
    if (be != nullptr) ggml_backend_free(be);
    (void)sink;
    return 0;
}
