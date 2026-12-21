// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_cuda_int4_groups.h. The codes of M tokens of K values (G = K / 256 groups, P = M rounded up to 16) lie in one block:
// [G, P] F32 pairs (a group's scale, and that times its codes' sum), padded to 256 bytes; [P, K] int8 values. A packed matrix is followed
// by 256 bytes, where the pack counts the blocks that are not one group.

#include "tsg_cuda_int4_groups.h"
#include "tsg_cuda_int4_groups.cuh"
#include "tsg_int4_groups.h"
#include "ggml-backend-impl.h"
#include "ggml_ops_dsv4_fused.h"
#include "tsg_cuda_device.cuh"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

using namespace tsg_int4_groups;

namespace
{
    // The backend's CUDA ordinal, current on this thread.
    int select(ggml_backend_t backend)
    {
        const int device = static_cast<ggml_backend_cuda_context*>(backend->context)->device;
        CUDA_CHECK(tsg_cuda_set_device(device));
        return tsg_cuda_ordinal(device);
    }

    cudaStream_t stream_of(ggml_backend_t backend)
    {
        auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
        return context->stream(context->device, 0);
    }

    // Shared memory past the default cap is granted a kernel and a device once.
    template <class Kernel>
    void grant(Kernel kernel, int bytes, int device, std::vector<char>& granted)
    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (granted.size() <= static_cast<std::size_t>(device)) granted.resize(device + 1);
        if (granted[device]) return;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        granted[device] = 1;
    }

    std::int64_t padded(std::int64_t M) { return (M + 15) / 16 * 16; }
    std::int64_t heads_bytes(std::int64_t K, std::int64_t M) { return (K / GROUP * padded(M) * 8 + 255) / 256 * 256; }

    template <class C, bool GATED>
    void launch(Args& p, int device, cudaStream_t stream)
    {
        constexpr int BN = GATED ? C::BN / 2 : C::BN;
        static std::vector<char> granted;
        grant(gemm<C, GATED>, C::SMEM, device, granted);
        int tiles = 0;
        for (int i = 0; i < p.nparts; i++)
        {
            p.tiles[i] = tiles;
            tiles += (p.part[i].N + BN - 1) / BN;
        }
        p.tiles[p.nparts] = tiles;
        gemm<C, GATED><<<static_cast<unsigned>(tiles * ((p.T + C::BM - 1) / C::BM)), C::THREADS, C::SMEM, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }

    // The tiles by the tokens they hold: a tile's time hardly depends on how many of its rows are tokens, so a step's last
    // tokens take a tile of their own size. (RTX A5000; more stages or smaller weight tiles measured slower throughout.)
    template <bool GATED>
    void launch_tiles(Args p, int device, cudaStream_t stream)
    {
        const int tail = p.T % 128;
        if (p.T > 128 && tail != 0 && tail <= 96)
        {
            Args head = p;
            head.T = p.T - tail;
            launch<Cfg<128, 128, 2, 4, 3>, GATED>(head, device, stream);
            p.a += static_cast<long long>(head.T) * p.G * GROUP;
            p.heads += head.T;
            for (int i = 0; i < p.nparts; i++) p.part[i].dst += head.T * p.part[i].ldd;
            p.T = tail;
        }
        if (p.T <= 16) launch<Cfg<16, 128, 1, 4, 3>, GATED>(p, device, stream);
        else if (p.T <= 64) launch<Cfg<32, 128, 1, 4, 3>, GATED>(p, device, stream);
        else if (p.T <= 96) launch<Cfg<96, 128, 2, 4, 3>, GATED>(p, device, stream);
        else launch<Cfg<128, 128, 2, 4, 3>, GATED>(p, device, stream);
    }

    // Bytes of a packed matrix.
    std::int64_t matrix_of(std::int64_t K, std::int64_t N) { return N / UNIT * (K / GROUP) * UNIT_BYTES; }

    const char* units_of(const tsg::Int4Groups* w) { return static_cast<const char*>(ggml_backend_buffer_get_base(w->buffer)); }

    // The tokens' side of the products of M tokens by matrices of K columns.
    Args args_of(const ggml_tensor* codes, std::int64_t K, std::int64_t M)
    {
        const char* at = static_cast<const char*>(codes->data);
        Args p;
        p.heads = reinterpret_cast<const float2*>(at);
        p.a = at + heads_bytes(K, M);
        p.T = static_cast<int>(M);
        p.P = static_cast<int>(padded(M));
        p.G = static_cast<int>(K / GROUP);
        return p;
    }

    Part part_of(const tsg::Int4Groups* w, const tsg::Int4Groups* up, ggml_tensor* dst)
    {
        Part part;
        part.w = units_of(w);
        part.up = up != nullptr ? units_of(up) : nullptr;
        part.dst = static_cast<float*>(dst->data);
        part.ldd = static_cast<long long>(dst->nb[1] / sizeof(float));
        part.N = static_cast<int>(w->N);
        return part;
    }

    // The node's descriptor where it is an INT4 product.
    const tsg_dsv4_fused_desc* product_desc(const ggml_tensor* node)
    {
        if (node->op != GGML_OP_CUSTOM) return nullptr;
        ggml_custom_op_params params;
        std::memcpy(&params, node->op_params, sizeof(params));
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
        return params.fun == tsg_dsv4_fused_cpu && d != nullptr && d->magic == TSG_DSV4_FUSED_MAGIC && d->kind == TSG_GRAPH_INT4_PRODUCT
            ? d : nullptr;
    }
}

namespace tsg
{
bool cuda_int4_available(ggml_backend* backend)
{
    static const bool off = []() { const char* e = std::getenv("TS_GROUPED_INT4"); return e != nullptr && std::strcmp(e, "0") == 0; }();
    if (off || backend == nullptr || !ggml_backend_is_cuda(backend)) return false;
    static std::mutex mutex;
    static std::vector<signed char> known;   // by CUDA ordinal: 1 the kernels run, -1 not
    const int device = tsg_cuda_ordinal(static_cast<ggml_backend_cuda_context*>(backend->context)->device);
    std::lock_guard<std::mutex> lock(mutex);
    if (known.size() <= static_cast<std::size_t>(device)) known.resize(device + 1);
    if (known[device] == 0)
    {
        int major = 0;
        known[device] = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 8 ? 1 : -1;
    }
    return known[device] > 0;
}

std::size_t cuda_int4_packed_bytes(std::int64_t K, std::int64_t N) { return static_cast<std::size_t>(matrix_of(K, N)) + 256; }

bool cuda_int4_pack(ggml_backend* backend, const void* q4k, void* packed, std::int64_t K, std::int64_t N)
{
    (void) select(backend);
    const cudaStream_t stream = cudaStreamPerThread;
    auto* mixed = reinterpret_cast<unsigned int*>(static_cast<char*>(packed) + matrix_of(K, N));
    unsigned int count = 1;
    CUDA_CHECK(cudaMemsetAsync(mixed, 0, sizeof(count), stream));
    pack_q4k<<<static_cast<unsigned>(N / UNIT * (K / GROUP)), UNIT, 0, stream>>>(static_cast<const char*>(q4k), static_cast<char*>(packed),
        static_cast<int>(K / GROUP), mixed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(&count, mixed, sizeof(count), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return count == 0;
}

std::int64_t cuda_int8_tokens_bytes(std::int64_t K, std::int64_t M) { return heads_bytes(K, M) + padded(M) * K; }

void cuda_int8_tokens(ggml_tensor* node, ggml_backend* backend)
{
    const ggml_tensor* x = node->src[0];
    const std::int64_t K = x->ne[0], M = x->ne[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && reinterpret_cast<std::uintptr_t>(x->data) % 16 == 0
                && K % GROUP == 0 && ggml_nelements(node) >= cuda_int8_tokens_bytes(K, M));
    (void) select(backend);
    constexpr int WARPS = 8;
    const int G = static_cast<int>(K / GROUP);
    char* at = static_cast<char*>(node->data);
    quantize_tokens<<<static_cast<unsigned>((M * G + WARPS - 1) / WARPS), WARPS * 32, 0, stream_of(backend)>>>(static_cast<const float*>(x->data),
        static_cast<long long>(x->nb[1] / sizeof(float)), at + heads_bytes(K, M), reinterpret_cast<float2*>(at), static_cast<int>(M), G,
        static_cast<int>(padded(M)));
    CUDA_CHECK(cudaGetLastError());
}

int cuda_int4_products(ggml_tensor* const* nodes, int count, ggml_backend* backend)
{
    const int device = select(backend);
    const cudaStream_t stream = stream_of(backend);
    const ggml_tensor* codes = nodes[0]->src[0];
    Args p = args_of(codes, static_cast<const Int4Groups*>(product_desc(nodes[0])->object)->K, nodes[0]->ne[1]);
    int n = 0;
    for (; n < count; n++)
    {
        const tsg_dsv4_fused_desc* d = product_desc(nodes[n]);
        if (d == nullptr || nodes[n]->src[0] != codes) break;
        if (p.nparts == MAX_PARTS)
        {
            launch_tiles<false>(p, device, stream);
            p.nparts = 0;
        }
        p.part[p.nparts++] = part_of(static_cast<const Int4Groups*>(d->object), nullptr, nodes[n]);
    }
    launch_tiles<false>(p, device, stream);
    return n;
}

void cuda_int4_gated(ggml_tensor* node, ggml_backend* backend)
{
    ggml_custom_op_params params;
    std::memcpy(&params, node->op_params, sizeof(params));
    const auto* pair = static_cast<const Int4Pair*>(static_cast<const tsg_dsv4_fused_desc*>(params.userdata)->object);
    const int device = select(backend);
    Args p = args_of(node->src[0], pair->gate->K, node->ne[1]);
    p.nparts = 1;
    p.part[0] = part_of(pair->gate, pair->up, node);
    launch_tiles<true>(p, device, stream_of(backend));
}
} // namespace tsg
