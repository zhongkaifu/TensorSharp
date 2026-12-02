// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// gemm_bench KERNELS.metal NAMES [M,M,...] [SHAPES 0..3] [BANDS]: times int8 GEMM kernels (gemm_variants.metal) at
// MiniMax-H3-Image's DiT shapes (K x N: 0 = 5376 x 21504 qkv, 1 = 7168 x 5376 out, 2 = 5376 x 28672 fc1, 3 = 14336 x 5376
// fc2) and checks 400 outputs of each against an exact CPU sum and the CUDA route's epilogue, bit for bit.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <random>
struct GArgs { int M, N, K, ld, band, mode; };
static double run(id<MTLCommandQueue> q, id<MTLComputePipelineState> p, NSArray* bufs, GArgs a, MTLSize grid, MTLSize tg, int iters) {
  double best = 1e9;
  for (int it = 0; it < iters; it++) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    for (int i = 0; i < (int)bufs.count; i++) [e setBuffer:bufs[i] offset:0 atIndex:i];
    [e setBytes:&a length:sizeof(a) atIndex:bufs.count];
    [e dispatchThreadgroups:grid threadsPerThreadgroup:tg]; [e endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { printf("error %s\n", cb.error.localizedDescription.UTF8String); return -1; }
    double t = cb.GPUEndTime - cb.GPUStartTime;
    if (it > 0 && t < best) best = t;
  }
  return best;
}
int main(int argc, char** argv) {
  @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.languageVersion = (MTLLanguageVersion)(4 << 16);
    o.mathMode = MTLMathModeSafe;
    id<MTLLibrary> lib = [d newLibraryWithSource:src options:o error:&err];
    if (!lib) { printf("compile: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [d newCommandQueue];
    std::vector<int> Ms = {4160, 7820};
    if (argc > 3) { Ms.clear(); for (char* s = strtok(argv[3], ","); s; s = strtok(nullptr, ",")) Ms.push_back(atoi(s)); }
    int shapes[][2] = { {5376, 21504}, {7168, 5376}, {5376, 28672}, {14336, 5376} };   // K, N
    std::vector<std::string> names;
    for (char* s = strtok(argv[2], ","); s; s = strtok(nullptr, ",")) names.push_back(s);
    int bands[] = {0, 4, 8, 16, -4, -8};
    std::mt19937 rng(1);
    std::vector<int> sel = {0,1,2,3};
    if (argc > 4) { sel.clear(); for (char* s = strtok(argv[4], ","); s; s = strtok(nullptr, ",")) sel.push_back(atoi(s)); }
    std::vector<int> bandsel = {0,4,8,16,-4,-8};
    if (argc > 5) { bandsel.clear(); for (char* s = strtok(argv[5], ","); s; s = strtok(nullptr, ",")) bandsel.push_back(atoi(s)); }
    for (int M : Ms) for (int si : sel) { auto& s = shapes[si];
      int K = s[0], N = s[1];
      id<MTLBuffer> A = [d newBufferWithLength:(size_t)M*K options:MTLResourceStorageModeShared];
      id<MTLBuffer> B = [d newBufferWithLength:(size_t)N*K options:MTLResourceStorageModeShared];
      id<MTLBuffer> C = [d newBufferWithLength:(size_t)M*N*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> W = [d newBufferWithLength:(size_t)N*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> T = [d newBufferWithLength:(size_t)M*4 options:MTLResourceStorageModeShared];
      int8_t* a8 = (int8_t*)A.contents; int8_t* b8 = (int8_t*)B.contents;
      for (size_t i = 0; i < (size_t)M*K; i++) a8[i] = (int8_t)((int)(rng() % 255) - 127);
      for (size_t i = 0; i < (size_t)N*K; i++) b8[i] = (int8_t)((int)(rng() % 255) - 127);
      float* wp = (float*)W.contents; float* tp = (float*)T.contents;
      for (int i = 0; i < N; i++) wp[i] = 0.01f + (rng() % 1000) * 1e-4f;
      for (int i = 0; i < M; i++) tp[i] = 0.5f + (rng() % 1000) * 1e-2f;
      for (auto& nm : names) {
        id<MTLFunction> f = [lib newFunctionWithName:@(nm.c_str())];
        if (!f) { printf("no %s\n", nm.c_str()); continue; }
        id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:f error:&err];
        if (!p) { printf("pipe %s: %s\n", nm.c_str(), err.localizedDescription.UTF8String); continue; }
        int t1, t2, t3, t4, t5 = 0; 
        bool isC = nm[1] == 'c';
        if (isC) sscanf(nm.c_str() + 3, "%d_%d_%d_%dx%d", &t1, &t2, &t3, &t4, &t5); else sscanf(nm.c_str() + 3, "%d_%d_%d_%d", &t1, &t2, &t3, &t4);
        bool isA = nm[1] == 'a';
        for (int band : bandsel) {
          if (isA && band != 0) continue;
          for (int mode = (isA ? 0 : 1); mode < (isA ? 1 : 2); mode++) {
            GArgs ga{M, N, K, N, band, mode};
            MTLSize grid, tg;
            if (isA) { grid = MTLSizeMake((N + t2*t4 - 1)/(t2*t4), (M + t1 - 1)/t1, 1); tg = MTLSizeMake(32*t4, 1, 1); }
            else if (isC) { int BM = t1*t4, BN = t2*t5; grid = MTLSizeMake((N / BN) * ((M + BM - 1)/BM), 1, 1); tg = MTLSizeMake(32*t4*t5, 1, 1); }
            else { grid = MTLSizeMake((N / t2) * ((M + t1 - 1)/t1), 1, 1); tg = MTLSizeMake(32*t4, 1, 1); }
            memset(C.contents, 0, (size_t)M*N*4);
            double best = run(q, p, @[A, B, C, W, T], ga, grid, tg, 5);
            // check a sample (exact)
            float* c = (float*)C.contents; int bad = 0;
            for (int smp = 0; smp < 400; smp++) {
              int m = (smp == 0) ? M-1 : rng() % M, n = (smp == 1) ? N-1 : rng() % N;
              int acc = 0; for (int k = 0; k < K; k++) acc += (int)a8[(size_t)m*K+k] * (int)b8[(size_t)n*K+k];
              volatile float sx = tp[m] * (1.0f / (127.0f * 127.0f));
              volatile float sc = wp[n] * sx;
              volatile float want = (float)acc * sc;
              if (c[(size_t)m*N+n] != want) { if (bad < 3) printf("  mismatch m=%d n=%d got %.9g want %.9g\n", m, n, c[(size_t)m*N+n], (float)want); bad++; }
            }
            printf("M=%5d K=%5d N=%5d %-18s band=%3d mode=%d %8.3f ms %6.1f TOPS %s\n", M, K, N, nm.c_str(), band, mode, best*1e3, 2.0*M*N*K/best/1e12, bad ? "BAD" : "ok");
            fflush(stdout);
          }
        }
      }
    }
  }
  return 0;
}
