// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// vram_hold: occupy device memory from a separate process so a larger GPU reports the free memory of a smaller one
// (for example a 24 GB RTX A5000 standing in for a 16 GB RTX 5060 Ti). The bytes are allocated with cudaMalloc and
// written once, so the driver has committed them, and stay held until the process gets SIGINT/SIGTERM.
//
//   nvcc -O2 -o vram_hold vram_hold.cu
//   ./vram_hold --free-mib 15600 [--device 0] [--ready FILE]   # hold until cudaMemGetInfo reports <= 15,600 MiB free
//   ./vram_hold --hold-mib 8300  [--device 0] [--ready FILE]   # hold a fixed amount
//
// The process's own CUDA context counts toward what it holds. Total memory (cudaMemGetInfo's second value) does not
// change: code that sizes from the total, not the free bytes, still sees the larger card.
#include <cuda_runtime.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vector>

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

static size_t mib(size_t bytes) { return bytes >> 20; }

int main(int argc, char** argv)
{
    long long freeTargetMiB = -1, holdMiB = -1;
    int device = 0;
    const char* ready = nullptr;
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "--free-mib") && i + 1 < argc) freeTargetMiB = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--hold-mib") && i + 1 < argc) holdMiB = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) device = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ready") && i + 1 < argc) ready = argv[++i];
        else { fprintf(stderr, "usage: %s (--free-mib N | --hold-mib N) [--device D] [--ready FILE]\n", argv[0]); return 2; }
    }
    if ((freeTargetMiB < 0) == (holdMiB < 0)) { fprintf(stderr, "give exactly one of --free-mib, --hold-mib\n"); return 2; }
    if (cudaSetDevice(device) != cudaSuccess || cudaFree(0) != cudaSuccess) { fprintf(stderr, "no CUDA device %d\n", device); return 1; }

    size_t freeBytes = 0, totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    printf("device %d: total %zu MiB, free %zu MiB after this process's context\n", device, mib(totalBytes), mib(freeBytes));

    std::vector<void*> blocks;
    size_t held = 0;
    const size_t want = holdMiB >= 0 ? (size_t)holdMiB << 20 : 0;
    // Big chunks first, then smaller ones so the final free figure lands within a few MiB of the target.
    for (size_t chunk = 1024ull << 20; chunk >= (2ull << 20); chunk >>= 1)
    {
        for (;;)
        {
            cudaMemGetInfo(&freeBytes, &totalBytes);
            bool more = holdMiB >= 0 ? held + chunk <= want
                                      : freeBytes >= ((size_t)freeTargetMiB << 20) + chunk;
            if (!more) break;
            void* p = nullptr;
            if (cudaMalloc(&p, chunk) != cudaSuccess) { cudaGetLastError(); break; }
            cudaMemset(p, 0, chunk);
            blocks.push_back(p);
            held += chunk;
        }
    }
    cudaDeviceSynchronize();
    cudaMemGetInfo(&freeBytes, &totalBytes);
    printf("holding %zu MiB in %zu blocks; device free now %zu MiB of %zu MiB\n", mib(held), blocks.size(), mib(freeBytes), mib(totalBytes));
    fflush(stdout);
    if (ready)
    {
        FILE* f = fopen(ready, "w");
        if (f) { fprintf(f, "held_mib=%zu free_mib=%zu total_mib=%zu\n", mib(held), mib(freeBytes), mib(totalBytes)); fclose(f); }
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    while (!g_stop) pause();
    for (void* p : blocks) cudaFree(p);
    return 0;
}
