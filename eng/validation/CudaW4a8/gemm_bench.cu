// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// gemm_bench: TensorSharp's products of group-256 INT4 weights and int8 tokens against ggml-cuda's own products of the same
// Q4_K matrices, over a decoder layer's (Muse-Glimmer 1.5's: q, k, v and the attention gate of one input; the attention output;
// gate and up of one input, and their SwiGLU; down). LAYERS layers of random grouped weights lie one behind another, so every
// product streams its weights from the device memory as a model's step does. A line is the median of `reps` runs, the tokens'
// rounding included.
//
//   gemm_bench [T,T,...] [reps] [filter]     milliseconds a layer (and a step of 52 layers), TOPS, GB/s of weights
//
//   ggml, ggml+glu    ggml-cuda, without and with its gate/up/GLU fusion
//   route             tsg_cuda_int4_groups.h, as the graph builder's nodes launch it: its tiles by T
//   p<tile>           tsg_cuda_int4_groups.cuh at one tile (PACKED_TILES)
//
// Every arm's products are checked against the host's plain evaluation of the arithmetic on sampled elements, and the route's
// against the bits it computes for a token alone.
#include "tsg_cuda_int4_groups.cuh"
#include "tsg_cuda_int4_groups.h"
#include "tsg_int4_groups.h"
#include "ggml_ops_dsv4_fused.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "tsg_cuda_device.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

namespace ig = tsg_int4_groups;
using ig::GROUP;
constexpr int W_BLOCK = ig::Q4K_BYTES;

// What tsg_cuda_int4_groups.cu takes from the rest of the native library.
void tsg_dsv4_fused_cpu(ggml_tensor*, int, int, void*) {}
tsg::Int4Groups::~Int4Groups() {}

namespace {

__device__ uint32_t mix(uint64_t i, uint32_t seed)
{
    uint32_t h = (uint32_t) i * 2654435761u ^ (uint32_t) (i >> 32) * 40503u ^ seed;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; h *= 0x27d4eb2du; h ^= h >> 16;
    return h;
}

__global__ void fill_weights(char* w, long long blocks, uint32_t seed)
{
    for (long long b = blockIdx.x * (long long) blockDim.x + threadIdx.x; b < blocks; b += (long long) gridDim.x * blockDim.x)
    {
        uint32_t* h = (uint32_t*) (w + b * W_BLOCK);
        const uint32_t r = mix(b * 37, seed), s = 20 + r % 44, m = 10 + (r >> 8) % 54;
        *(__half2*) h = __floats2half2_rn(1e-4f * (1.0f + (r >> 16) / 65536.0f), 8e-4f * (1.0f + (r & 0xFFFF) / 65536.0f));
        h[1] = (s | (s >> 4) << 6) * 0x01010101u;
        h[2] = (m | (m >> 4) << 6) * 0x01010101u;
        h[3] = ((s & 15u) | (m & 15u) << 4) * 0x01010101u;
        for (int i = 0; i < 32; i++) h[4 + i] = mix(b * 37 + 1 + i, seed);
    }
}

__global__ void fill_tokens(float* x, long long n, uint32_t seed)
{
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const float u = (mix(i, seed) & 0xFFFFFF) / 16777216.0f - 0.5f;
        x[i] = u * u * u * 40.0f;
    }
}

template <class C, bool GATED>
void packed_as(const ig::Args& in, cudaStream_t stream)
{
    ig::Args p = in;
    static bool ready = false;
    if (!ready) { CK(cudaFuncSetAttribute((ig::gemm<C, GATED>), cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM)); ready = true; }
    int tiles = 0;
    const int BN = GATED ? C::BN / 2 : C::BN;
    for (int i = 0; i < p.nparts; i++) { p.tiles[i] = tiles; tiles += (p.part[i].N + BN - 1) / BN; }
    p.tiles[p.nparts] = tiles;
    ig::gemm<C, GATED><<<tiles * ((p.T + C::BM - 1) / C::BM), C::THREADS, C::SMEM, stream>>>(p);
}
template <class C>
void packed(const ig::Args& p, cudaStream_t stream)
{
    if (p.part[0].up == nullptr) packed_as<C, false>(p, stream);
    else packed_as<C, true>(p, stream);
}
struct Packed { const char* name; void (*run)(const ig::Args&, cudaStream_t); };
#ifndef PACKED_TILES   // tokens x weight rows, warps over each, stages
#define PACKED_TILES \
    { "p16x128m1n4s3", packed<ig::Cfg<16, 128, 1, 4, 3>> }, \
    { "p32x128m1n4s3", packed<ig::Cfg<32, 128, 1, 4, 3>> }, \
    { "p64x128m2n4s3", packed<ig::Cfg<64, 128, 2, 4, 3>> }, \
    { "p96x128m2n4s3", packed<ig::Cfg<96, 128, 2, 4, 3>> }, \
    { "p128x128m2n4s3", packed<ig::Cfg<128, 128, 2, 4, 3>> }
#endif
const Packed kPacked[] = { PACKED_TILES };

// Median milliseconds of `reps` runs of f after two warm-ups.
double timed(const std::function<void()>& f, int reps)
{
    f(); f();
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int i = 0; i < reps; i++)
    {
        const auto a = std::chrono::steady_clock::now();
        f();
        CK(cudaDeviceSynchronize());
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

struct Mat { int N, K; char* w; char* packed; };

// A codes, product or gated node over device memory, as the graph builder makes it.
struct Node
{
    ggml_tensor t{};
    tsg_dsv4_fused_desc d;
    Node(int kind, void* data, long long ne0, long long ne1, ggml_tensor* src, const void* object)
    {
        t.type = kind == TSG_GRAPH_INT8_TOKENS ? GGML_TYPE_I8 : GGML_TYPE_F32;
        t.op = GGML_OP_CUSTOM;
        t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = t.ne[3] = 1;
        t.nb[0] = ggml_type_size(t.type); t.nb[1] = t.nb[2] = t.nb[3] = t.nb[0] * ne0;
        t.src[0] = src;
        t.data = data;
        d.kind = kind;
        d.object = const_cast<void*>(object);
        ggml_custom_op_params p{ tsg_dsv4_fused_cpu, 1, &d };
        std::memcpy(t.op_params, &p, sizeof(p));
    }
    Node(const Node&) = delete;
};

} // namespace

int main(int argc, char** argv)
{
    std::vector<int> Ts = { 1, 4, 8, 16, 32, 64, 128, 512, 2048 };
    if (argc > 1)
    {
        Ts.clear();
        for (char* s = std::strtok(argv[1], ","); s != nullptr; s = std::strtok(nullptr, ",")) Ts.push_back(std::atoi(s));
    }
    const int reps = argc > 2 ? std::atoi(argv[2]) : 9;
    const std::string filter = argc > 3 ? argv[3] : "";
    const int LAYERS = 4, STEP = 52;
    const int maxT = *std::max_element(Ts.begin(), Ts.end());

    // The layer's products: input group, weight rows, columns.
    struct Shape { int input, N, K; };
    const int H = 6656, F = 19968, A = 4096;
    const Shape shapes[] = { { 0, A, H }, { 0, 256, H }, { 0, 256, H }, { 0, A, H }, { 1, H, A }, { 2, F, H }, { 2, F, H }, { 3, H, F } };
    const int inputK[] = { H, A, H, F };
    const int nshapes = sizeof(shapes) / sizeof(shapes[0]);
    std::vector<std::vector<Mat>> layers(LAYERS);
    size_t weightBytes = 0;
    double packSeconds = 0;
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    for (int l = 0; l < LAYERS; l++)
        for (int i = 0; i < nshapes; i++)
        {
            Mat m{ shapes[i].N, shapes[i].K, nullptr, nullptr };
            const long long blocks = (long long) m.N * m.K / GROUP;
            CK(cudaMalloc(&m.w, blocks * W_BLOCK));
            fill_weights<<<1024, 256>>>(m.w, blocks, 77 + l * 16 + i);
            CK(cudaMalloc(&m.packed, tsg::cuda_int4_packed_bytes(m.K, m.N)));
            CK(cudaDeviceSynchronize());
            const auto start = std::chrono::steady_clock::now();
            const bool all = tsg::cuda_int4_pack(backend, m.w, m.packed, m.K, m.N);
            packSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            if (!all) { std::printf("WRONG: a weight taken for one of mixed blocks\n"); return 1; }
            layers[l].push_back(m);
            if (l == 0) weightBytes += blocks * W_BLOCK;
        }
    float *x, *y;
    CK(cudaMalloc(&x, (size_t) maxT * F * 4));
    CK(cudaMalloc(&y, (size_t) maxT * F * 4 * 2));
    fill_tokens<<<1024, 256>>>(x, (long long) maxT * F, 5);
    CK(cudaDeviceSynchronize());

    char* pcodes;
    float2* pheads;
    CK(cudaMalloc(&pcodes, (size_t) (maxT + 16) * F));
    CK(cudaMalloc(&pheads, (size_t) (maxT + 16) * (F / GROUP) * 8));

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("packed at %.1f GB/s\n", LAYERS * 1e-9 * weightBytes / packSeconds);
    std::printf("%s, %d SMs; %.1f MB of weights a layer\n", prop.name, prop.multiProcessorCount, weightBytes / 1e6);
    double macs = 0;
    for (const Shape& s : shapes) macs += (double) s.N * s.K;

    const std::vector<std::vector<int>> groups = { { 0, 1, 2, 3 }, { 4 }, { 5, 6 }, { 7 } };

    // ggml-cuda: a graph of the same LAYERS layers, products and SwiGLU, on the weights where they are.
    const bool with_ggml = std::getenv("NO_GGML") == nullptr;

    for (int T : Ts)
    {
        auto line = [&](const char* name, double ms, double bytes = 1.0) {
            std::printf("T %5d %-16s %9.4f ms/layer %8.2f ms/step %7.1f TOPS %7.1f GB/s\n", T, name, ms, ms * STEP,
                        2 * macs * T / (ms * 1e-3) / 1e12, bytes * weightBytes / (ms * 1e-3) / 1e9);
            std::fflush(stdout);
        };
        if (with_ggml)
            for (int glu = 0; glu < 2; glu++)
            {
                ggml_init_params ip{ (size_t) 16 << 20, nullptr, true };
                ggml_context* ctx = ggml_init(ip);
                ggml_context* wctx = ggml_init(ip);
                std::vector<ggml_tensor*> xs;
                ggml_backend_buffer_t xbuf;
                for (int i = 0; i < 4; i++) xs.push_back(ggml_new_tensor_2d(wctx, GGML_TYPE_F32, inputK[i], T));
                xbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
                ggml_context* mctx = ggml_init(ip);
                ggml_cgraph* gr = ggml_new_graph(ctx);
                ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
                for (int l = 0; l < LAYERS; l++)
                {
                    std::vector<ggml_tensor*> r;
                    for (int i = 0; i < nshapes; i++)
                    {
                        ggml_tensor* w = ggml_new_tensor_2d(mctx, GGML_TYPE_Q4_K, shapes[i].K, shapes[i].N);
                        w->data = layers[l][i].w;
                        w->buffer = xbuf;   // a CUDA buffer of the device; only its type is read
                        r.push_back(ggml_mul_mat(ctx, w, xs[shapes[i].input]));
                    }
                    for (int i = 0; i < 5; i++) ggml_build_forward_expand(gr, r[i]);
                    if (glu) ggml_build_forward_expand(gr, ggml_swiglu_split(ctx, r[5], r[6]));
                    else { ggml_build_forward_expand(gr, r[5]); ggml_build_forward_expand(gr, r[6]); }
                    ggml_build_forward_expand(gr, r[7]);
                }
                ggml_gallocr_t ga = ggml_gallocr_new(buft);
                ggml_gallocr_alloc_graph(ga, gr);
                static uint64_t uid = 1000;
                gr->uid = uid++;
                line(glu ? "ggml+glu" : "ggml", timed([&] { ggml_backend_graph_compute_async(backend, gr); ggml_backend_synchronize(backend); }, reps) / LAYERS);
                ggml_gallocr_free(ga);
                ggml_backend_buffer_free(xbuf);
                ggml_free(mctx); ggml_free(wctx); ggml_free(ctx);
            }
        // An arm: rounding a product group's tokens, and the group's products into y (its matrices one behind
        // another; gate and up as one SwiGLU'd matrix where the tile gates).
        struct Arm { std::string name; std::function<void(int)> tokens; std::function<void(int, const std::vector<int>&)> run; };
        std::vector<Arm> arms;
        const int P = (T + 15) / 16 * 16;
        for (const Packed& v : kPacked)
            arms.push_back({ v.name,
                [&](int K) {
                    ig::quantize_tokens<<<(T * (K / GROUP) + 7) / 8, 256>>>(x, K, pcodes, pheads, T, K / GROUP, P);
                },
                [&, v](int l, const std::vector<int>& gr) {
                    ig::Args p;
                    p.a = pcodes; p.heads = pheads; p.T = T; p.P = P; p.G = shapes[gr[0]].K / GROUP;
                    float* out = y;
                    for (int i : gr)
                    {
                        const Mat& m = layers[l][i];
                        if (gr.size() == 2 && p.nparts == 1) { p.part[0].up = m.packed; break; }
                        p.part[p.nparts].w = m.packed; p.part[p.nparts].N = m.N; p.part[p.nparts].ldd = m.N; p.part[p.nparts].dst = out;
                        p.nparts++;
                        out += (long long) m.N * T;
                    }
                    v.run(p, nullptr);
                } });
        char* routeCodes;
        CK(cudaMalloc(&routeCodes, tsg::cuda_int8_tokens_bytes(F, T)));
        // The products of T tokens of K values from x (after `tokens`), of one group's matrices of layer l.
        auto routeTokens = [&](const float* from, int K, int rows) {
            Node in(TSG_GRAPH_INT4_PRODUCT, const_cast<float*>(from), K, rows, nullptr, nullptr);
            Node out(TSG_GRAPH_INT8_TOKENS, routeCodes, tsg::cuda_int8_tokens_bytes(K, rows), 1, &in.t, nullptr);
            tsg::cuda_int8_tokens(&out.t, backend);
        };
        auto routeProducts = [&](int l, const std::vector<int>& gr, int rows) {
            Node codes(TSG_GRAPH_INT8_TOKENS, routeCodes, 1, 1, nullptr, nullptr);
            ggml_backend_buffer base[4]{};
            tsg::Int4Groups w[4];
            for (size_t i = 0; i < gr.size(); i++)
            {
                const Mat& m = layers[l][gr[i]];
                base[i].iface.get_base = [](ggml_backend_buffer_t b) { return b->context; };
                base[i].size = 1;
                base[i].context = m.packed;
                w[i].K = m.K; w[i].N = m.N; w[i].buffer = &base[i];
            }
            if (gr.size() == 2)
            {
                const tsg::Int4Pair pair{ &w[0], &w[1] };
                Node n(TSG_GRAPH_INT4_GATED_PRODUCT, y, w[0].N, rows, &codes.t, &pair);
                tsg::cuda_int4_gated(&n.t, backend);
                return;
            }
            std::vector<std::unique_ptr<Node>> nodes;
            std::vector<ggml_tensor*> at;
            float* out = y;
            for (size_t i = 0; i < gr.size(); i++)
            {
                nodes.push_back(std::make_unique<Node>(TSG_GRAPH_INT4_PRODUCT, out, w[i].N, rows, &codes.t, &w[i]));
                at.push_back(&nodes.back()->t);
                out += w[i].N * (long long) rows;
            }
            if (tsg::cuda_int4_products(at.data(), (int) at.size(), backend) != (int) at.size()) std::abort();
        };
        arms.push_back({ "route", [&](int K) { routeTokens(x, K, T); }, [&](int l, const std::vector<int>& gr) { routeProducts(l, gr, T); } });
        line("(rounding)", timed([&] { for (int l = 0; l < LAYERS; l++) for (int K : inputK) routeTokens(x, K, T); }, reps) / LAYERS);
        for (const Arm& v : arms)
        {
            const int BM = v.name == "route" ? 1 << 20 : std::atoi(v.name.c_str() + 1);
            if (!filter.empty() && v.name.find(filter) != 0) continue;
            if (T >= 4 * BM * 8 && BM < 64 && filter.empty()) continue;
            // The arithmetic, on sampled elements of layer 0.
            double worst = 0;
            for (const auto& gr : groups)
            {
                const int K = shapes[gr[0]].K;
                v.tokens(K);
                v.run(0, gr);
                CK(cudaDeviceSynchronize());
                std::vector<float> xr(K);
                std::vector<char> wr((size_t) K / GROUP * W_BLOCK);
                // Row n of w times token t (xr): the value and the magnitude of what it sums.
                auto element = [&](const Mat& m, int n, double& mag) {
                    CK(cudaMemcpy(wr.data(), m.w + n * (long long) wr.size(), wr.size(), cudaMemcpyDeviceToHost));
                    double sum = 0;
                    mag = 0;
                    for (int g = 0; g < K / GROUP; g++)
                    {
                        const unsigned char* b = (const unsigned char*) wr.data() + g * W_BLOCK;
                        ggml_fp16_t h[2];
                        std::memcpy(h, b, 4);
                        const float sc = ggml_fp16_to_fp32(h[0]) * (b[4] & 63), z = ggml_fp16_to_fp32(h[1]) * (b[8] & 63);
                        float peak = 0;
                        for (int e = 0; e < GROUP; e++) peak = std::max(peak, std::fabs(xr[g * GROUP + e]));
                        const double p = peak / 127.0f;
                        long long qa = 0, as = 0;
                        for (int e = 0; e < GROUP; e++)
                        {
                            const int byte = (e / 64) * 32 + (e % 32), code = (e % 64) < 32 ? b[16 + byte] & 15 : b[16 + byte] >> 4;
                            const int c = (int) std::max(-127.0f, std::min(127.0f, std::rint(xr[g * GROUP + e] * (peak > 0 ? 127.0f / peak : 0.0f))));
                            qa += (long long) code * c;
                            as += c;
                        }
                        sum += p * ((double) sc * qa - (double) z * as);
                        mag += p * (std::fabs((double) sc * qa) + std::fabs((double) z * as));
                    }
                    return sum;
                };
                const bool gated = gr.size() == 2;
                long long at = 0;
                for (int i : gr)
                {
                    const int N = shapes[i].N;
                    for (int s = 0; s < 24; s++)
                    {
                        const int t = s < 2 ? (s == 0 ? 0 : T - 1) : (int) ((s * 7919LL) % T), n = s < 2 ? (s == 0 ? 0 : N - 1) : (int) ((s * 104729LL + 13 * i) % N);
                        float got;
                        CK(cudaMemcpy(&got, y + at + (long long) t * N + n, 4, cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(xr.data(), x + (long long) t * K, K * 4, cudaMemcpyDeviceToHost));
                        double mag, want = element(layers[0][i], n, mag);
                        if (gated)
                        {
                            double um;
                            const double u = element(layers[0][gr[1]], n, um), sig = 1 / (1 + std::exp(-want));
                            mag = std::fabs(u) * mag + std::fabs(want * sig) * um;
                            want = want * sig * u;
                        }
                        worst = std::max(worst, std::fabs(got - want) / mag);
                    }
                    if (gated) break;
                    at += (long long) N * T;
                }
            }
            // A token's products beside T - 1 others, and alone.
            bool alone = true;
            if (v.name == "route" && T > 1)
                for (const auto& gr : groups)
                {
                    const int K = shapes[gr[0]].K, t = T * 3 / 4, N = shapes[gr[0]].N;
                    std::vector<float> beside(N), one(N);
                    v.tokens(K);
                    v.run(0, gr);
                    ggml_backend_synchronize(backend);
                    CK(cudaMemcpy(beside.data(), y + (long long) t * N, N * 4, cudaMemcpyDeviceToHost));
                    routeTokens(x + (long long) t * K, K, 1);
                    routeProducts(0, gr, 1);
                    ggml_backend_synchronize(backend);
                    CK(cudaMemcpy(one.data(), y, N * 4, cudaMemcpyDeviceToHost));
                    alone &= std::memcmp(beside.data(), one.data(), N * 4) == 0;
                }
            const double ms = timed([&] {
                for (int l = 0; l < LAYERS; l++)
                    for (const auto& gr : groups) { v.tokens(shapes[gr[0]].K); v.run(l, gr); }
            }, reps) / LAYERS;
            if (v.name == "route" && T <= 64)
            {
                // As a decode step or a verify window runs: every launch in one captured CUDA graph. (Launched one by one, small
                // kernels take as long as the host needs to submit them.)
                auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
                cudaStream_t stream = context->stream(context->device, 0);
                cudaGraph_t graph;
                cudaGraphExec_t exec;
                CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                for (int step = 0; step < 13; step++)
                    for (int l = 0; l < LAYERS; l++)
                        for (const auto& gr : groups) { v.tokens(shapes[gr[0]].K); v.run(l, gr); }
                CK(cudaStreamEndCapture(stream, &graph));
                CK(cudaGraphInstantiate(&exec, graph, 0));
                line("route, captured", timed([&] { CK(cudaGraphLaunch(exec, stream)); }, reps) / (13 * LAYERS), 134.0 / W_BLOCK);
                CK(cudaGraphExecDestroy(exec));
                CK(cudaGraphDestroy(graph));
            }
            char name[64];
            std::snprintf(name, sizeof(name), "%s%s", v.name.c_str(), worst < 2e-6 && alone ? "" : " WRONG");
            line(name, ms, 134.0 / W_BLOCK);
            if (std::getenv("SHAPES"))
                for (const auto& gr : groups)
                {
                    const double g = timed([&] { for (int l = 0; l < LAYERS; l++) v.run(l, gr); }, reps) / LAYERS;
                    double m = 0;
                    for (int i : gr) m += (double) shapes[i].N * shapes[i].K;
                    std::printf("        %d x %d: %9.4f ms %7.1f TOPS %7.1f GB/s\n", shapes[gr[0]].N, shapes[gr[0]].K, g, 2 * m * T / (g * 1e-3) / 1e12,
                                m * 134 / GROUP / (g * 1e-3) / 1e9);
                }
        }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(routeCodes));
    }
    return 0;
}
