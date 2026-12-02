// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// peak peak.metal: the tensor API's int8 and F16 rates on cache-resident tiles (see peak.metal).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <initializer_list>
struct GArgs { int M, N, K, ld, band, mode; };
int main(int argc, char** argv) { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* err = nil;
  NSString* src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
  MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = (MTLLanguageVersion)(4 << 16); o.mathMode = MTLMathModeSafe;
  id<MTLLibrary> lib = [d newLibraryWithSource:src options:o error:&err];
  if (!lib) { printf("%s\n", err.localizedDescription.UTF8String); return 1; }
  id<MTLCommandQueue> q = [d newCommandQueue];
  id<MTLBuffer> A = [d newBufferWithLength:1<<22 options:0], B = [d newBufferWithLength:1<<22 options:0], C = [d newBufferWithLength:1<<24 options:0];
  const char* names[] = {"p_i8_32_64_64", "p_i8_64_32_128", "p_i8_16_32_64", "p_h_32_64_64"};
  int dims[][3] = {{32,64,64},{64,32,128},{16,32,64},{32,64,64}};
  printf("%s, %d cores?\n", d.name.UTF8String, 0);
  for (int v = 0; v < 4; v++) for (int sgs : {4, 8, 16}) {
    id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@(names[v])] error:&err];
    GArgs a{0,0,1<<16,0,0,0}; int tgs = 2048; double best = 1e9;
    for (int it = 0; it < 4; it++) {
      id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:p]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:B offset:0 atIndex:1]; [e setBuffer:C offset:0 atIndex:2];
      [e setBuffer:C offset:0 atIndex:3]; [e setBuffer:C offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(tgs,1,1) threadsPerThreadgroup:MTLSizeMake(32*sgs,1,1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      double t = cb.GPUEndTime - cb.GPUStartTime; if (it && t < best) best = t; }
    double ops = 2.0 * dims[v][0] * dims[v][1] * (double)a.K * tgs * sgs;
    printf("%-16s sg=%2d %8.3f ms %7.1f T(FL)OPS\n", names[v], sgs, best*1e3, ops/best/1e12);
  }
} return 0; }
