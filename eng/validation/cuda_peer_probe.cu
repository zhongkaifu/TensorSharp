// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// cuda_peer_probe: does peer-to-peer between every pair of visible CUDA devices work on this box, independently of TensorSharp?
// (docs/design/glm53flash-unified.md S8: the runtime's stage hand-offs and tensor-parallel exchanges go through page-locked host
// buffers because a peer self-test it once ran corrupted results on the A40 VMs; this tells the box's peer path from our test.)
//
// Per ordered pair (a, b): cudaDeviceCanAccessPeer; then, with peer access enabled both ways, (1) cudaMemcpyPeerAsync of a known
// pattern a -> b and back, verified on the host; (2) a kernel on b reading a's buffer directly (a load over the link) and one on b
// writing into a's buffer (a store over the link), verified; (3) the same copies with peer access NOT enabled (the driver stages
// them through the host) as the control; bandwidth of each path (64 MiB, after a warm-up). Every result is printed; the exit code
// is 0 when every enabled-peer check matched its pattern, 1 otherwise. Nothing is left enabled.
//
// Build: nvcc -O2 -o cuda_peer_probe eng/validation/cuda_peer_probe.cu        Run: ./cuda_peer_probe [MiB=64]
//
// WARNING: on a box whose peer path is broken this can leave a GPU needing a reset. On the 4x A40 VM (2026-12-14, driver
// 595.112.07) the first enabled-peer copy 0 -> 1 failed with "unspecified launch failure" and GPU 1 then reported "GPU requires
// reset" (nvidia-smi ERR!) until it was reset: run it alone, on a box you may reset, and stop at the first failure.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Any CUDA call that fails counts against the verdict (a faulted peer copy surfaces as a later call's error).
static bool g_failed = false;
#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) {                                                                                    \
            std::printf("    %s failed: %s\n", #x, cudaGetErrorString(e_));                                         \
            std::fflush(stdout);                                                                                    \
            g_failed = true;                                                                                        \
            return false;                                                                                           \
        }                                                                                                           \
    } while (0)

__global__ void fill(unsigned* p, size_t n, unsigned seed)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (unsigned)(i * 2654435761u) ^ seed;
}

// Reads `src` (another device's memory when peer access is on) and writes into `dst` (any device's).
__global__ void copy_kernel(const unsigned* src, unsigned* dst, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}

static size_t mismatches(const std::vector<unsigned>& host, size_t n, unsigned seed)
{
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += host[i] != ((unsigned)(i * 2654435761u) ^ seed);
    return bad;
}

static bool check(int a, int b, size_t bytes, bool peer, bool& ok)
{
    size_t n = bytes / sizeof(unsigned);
    unsigned *pa = nullptr, *pb = nullptr;
    std::vector<unsigned> host(n);
    CK(cudaSetDevice(a));
    CK(cudaMalloc(&pa, bytes));
    CK(cudaSetDevice(b));
    CK(cudaMalloc(&pb, bytes));
    if (peer) {
        CK(cudaSetDevice(a));
        cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { std::printf("    enable %d->%d: %s\n", a, b, cudaGetErrorString(e)); ok = false; return false; }
        cudaGetLastError();
        CK(cudaSetDevice(b));
        e = cudaDeviceEnablePeerAccess(a, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { std::printf("    enable %d->%d: %s\n", b, a, cudaGetErrorString(e)); ok = false; return false; }
        cudaGetLastError();
    }
    const char* how = peer ? "peer on " : "peer off";
    // (1) copies a -> b -> host, then b -> a -> host
    unsigned seed = 0x9E3779B9u ^ (unsigned)(a * 16 + b);
    CK(cudaSetDevice(a));
    fill<<<256, 256>>>(pa, n, seed);
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(b));
    CK(cudaMemset(pb, 0, bytes));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyPeer(pb, b, pa, a, bytes));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(host.data(), pb, bytes, cudaMemcpyDeviceToHost));
    size_t bad1 = mismatches(host, n, seed);
    // timing (warm, 5 copies)
    CK(cudaSetDevice(a));
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < 5; r++) CK(cudaMemcpyPeer(pb, b, pa, a, bytes));
    CK(cudaSetDevice(b));
    CK(cudaDeviceSynchronize());
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // (2) a kernel on b loads a's memory directly / stores into it (only meaningful with peer access on)
    size_t bad2 = 0, bad3 = 0;
    if (peer) {
        unsigned seed2 = seed ^ 0x5bd1e995u;
        CK(cudaSetDevice(a));
        fill<<<256, 256>>>(pa, n, seed2);
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(b));
        CK(cudaMemset(pb, 0, bytes));
        copy_kernel<<<256, 256>>>(pa, pb, n);   // load over the link
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(host.data(), pb, bytes, cudaMemcpyDeviceToHost));
        bad2 = mismatches(host, n, seed2);
        unsigned seed3 = seed ^ 0xC2B2AE35u;
        fill<<<256, 256>>>(pb, n, seed3);
        CK(cudaSetDevice(a));
        CK(cudaMemset(pa, 0, bytes));
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(b));
        copy_kernel<<<256, 256>>>(pb, pa, n);   // store over the link
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(a));
        CK(cudaMemcpy(host.data(), pa, bytes, cudaMemcpyDeviceToHost));
        bad3 = mismatches(host, n, seed3);
    }
    std::printf("  %d -> %d %s: memcpyPeer %s (%zu of %zu words wrong), %.2f GB/s%s",
        a, b, how, bad1 ? "WRONG" : "ok", bad1, n, 5.0 * bytes / s / 1e9, peer ? "" : "\n");
    if (peer)
        std::printf("; kernel load over the link %s (%zu wrong), kernel store over the link %s (%zu wrong)\n",
            bad2 ? "WRONG" : "ok", bad2, bad3 ? "WRONG" : "ok", bad3);
    if (peer && (bad1 || bad2 || bad3)) ok = false;
    if (peer) {
        cudaSetDevice(a); cudaDeviceDisablePeerAccess(b); cudaGetLastError();
        cudaSetDevice(b); cudaDeviceDisablePeerAccess(a); cudaGetLastError();
    }
    cudaSetDevice(a); cudaFree(pa);
    cudaSetDevice(b); cudaFree(pb);
    return true;
}

int main(int argc, char** argv)
{
    size_t mib = argc > 1 ? (size_t)std::atoi(argv[1]) : 64;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) { std::printf("need 2+ CUDA devices (%d)\n", count); return 2; }
    int driver = 0, runtime = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    std::printf("cuda_peer_probe: %d devices, driver API %d, runtime %d, %zu MiB a copy\n", count, driver, runtime, mib);
    for (int d = 0; d < count; d++) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        std::printf("  device %d: %s, PCI %04x:%02x:%02x\n", d, p.name, p.pciDomainID, p.pciBusID, p.pciDeviceID);
    }
    std::printf("cudaDeviceCanAccessPeer / P2P attributes (access, native atomics, performance rank):\n");
    for (int a = 0; a < count; a++)
        for (int b = 0; b < count; b++) {
            if (a == b) continue;
            int can = 0, atomics = 0, rank = 0, access = 0;
            cudaDeviceCanAccessPeer(&can, a, b);
            cudaDeviceGetP2PAttribute(&access, cudaDevP2PAttrAccessSupported, a, b);
            cudaDeviceGetP2PAttribute(&atomics, cudaDevP2PAttrNativeAtomicSupported, a, b);
            cudaDeviceGetP2PAttribute(&rank, cudaDevP2PAttrPerformanceRank, a, b);
            std::printf("  %d -> %d: canAccessPeer %d, access %d, atomics %d, rank %d\n", a, b, can, access, atomics, rank);
        }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool ok = true;
    std::printf("copies and direct kernel access:\n");
    for (int a = 0; a < count; a++)
        for (int b = 0; b < count; b++) {
            if (a == b) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, a, b);
            check(a, b, mib << 20, false, ok);
            if (can && !g_failed) check(a, b, mib << 20, true, ok);
            if (g_failed) { ok = false; goto done; }   // a faulted device: nothing later on it is meaningful
        }
done:
    std::printf("verdict: %s\n", ok ? "every enabled peer path returned its pattern" : "AN ENABLED PEER PATH RETURNED WRONG DATA OR FAILED");
    return ok ? 0 : 1;
}
