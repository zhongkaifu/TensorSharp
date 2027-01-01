// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// TensorSharp's routed-expert kernel on ggml_metal (TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal) against ggml-metal's own
// kernel_mul_mv_id_q6_K_* (its unmodified source, compiled here), without a model: values that differ, which must be none, and the
// GPU time of a product, by rows of the step and pairs a distinct expert (the sharing measured on Qwen4-35B-A3B's verify
// windows, and two for 16 rows). Synthetic blocks, three stacks of 256 experts so that no product rereads the last one's
// from a cache. `Shape` names the kernel and the rows a simdgroup that ggml-metal picks for each width
// (ggml_metal_library_get_pipeline_mul_mv_id): follow a new ggml there. A change to the kernel, to ggml or to the Metal compiler
// should repeat "same bits" in every line.
//
//   G=<repo>/ExternalProjects/ggml/src
//   xcrun -sdk macosx metal -std=metal4.0 -I $G/ggml-metal/kernels -I $G/ggml-metal -I $G -c $G/ggml-metal/kernels/mul_mv.metal \
//       -o /tmp/ref.air && xcrun -sdk macosx metallib /tmp/ref.air -o /tmp/ref.metallib
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation expert-kernels.mm -o /tmp/expert-kernels
//   /tmp/expert-kernels <repo> /tmp/ref.metallib [rounds, default 7]      (a timing: run it alone on the machine)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
struct RefArgs { int32_t nei0, nei1; uint64_t nbi1; int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02; int32_t ne10, ne11, ne12, ne13; uint64_t nb10, nb11, nb12; int32_t ne0, ne1; uint64_t nb1; int32_t nr0; };
struct IdArgs { int32_t M, N, K, routes, ld_ids, x_routes, ld_xr, ld_xm, ld_yr, ld_ym, row_bytes, experts; uint64_t expert_bytes; };
struct Shape { const char* ref; int nr0, K, N; bool own; };   // ggml-metal's kernel and its rows a simdgroup; an input a route
int main(int argc, char** argv)
{
    @autoreleasepool {
    if (argc < 3) { fprintf(stderr, "usage: expert-kernels <repo> <ref.metallib> [rounds]\n"); return 2; }
    const int rounds = argc > 3 ? atoi(argv[3]) : 7;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> queue = [dev newCommandQueue]; NSError* err = nil;
    id<MTLLibrary> ref = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&err];
    if (!ref) { fprintf(stderr, "ref.metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    NSString* path = [[NSString stringWithUTF8String:argv[1]] stringByAppendingPathComponent:@"TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal"];
    NSString* body = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    if (!body) { fprintf(stderr, "%s: %s\n", path.UTF8String, err.localizedDescription.UTF8String); return 2; }
    // ggml-metal's options: the default (fast) math mode, language 4.0.
    MTLCompileOptions* opt = [MTLCompileOptions new]; opt.languageVersion = (MTLLanguageVersion) (4 << 16);
    id<MTLLibrary> lib = [dev newLibraryWithSource:[@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:body] options:opt error:&err];
    if (!lib) { fprintf(stderr, "tsg_kq.metal: %s\n", err.localizedDescription.UTF8String); return 2; }
    printf("%s, %d rounds, median GPU time of a product\n", dev.name.UTF8String, rounds);
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    auto mine = [&](const std::string& name) {
        auto& p = pipes[name];
        if (!p) { NSError* e = nil; p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]] error:&e]; if (!p) { printf("%s: %s\n", name.c_str(), e.localizedDescription.UTF8String); exit(2); } }
        return p; };
    auto refpipe = [&](const char* name) {
        auto& p = pipes[name];
        if (!p) { MTLFunctionConstantValues* v = [MTLFunctionConstantValues new]; int16_t nsg = 2, one = 1; bool split = false; [v setConstantValue:&nsg type:MTLDataTypeShort atIndex:600];
            for (int i = 602; i <= 604; i++) [v setConstantValue:&one type:MTLDataTypeShort atIndex:i]; [v setConstantValue:&split type:MTLDataTypeBool atIndex:605]; NSError* e = nil;
            p = [dev newComputePipelineStateWithFunction:[ref newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:v error:&e] error:&e]; }
        return p; };
    std::mt19937_64 rng(11); std::normal_distribution<float> nd(0.f, 1.f);
    const int E = 256, routes = 8, L = 6, stacks = 3, maxM = 16;
    id<MTLBuffer> Plan = [dev newBufferWithLength:L * 128 * 16 options:MTLResourceStorageModePrivate];
    constexpr int kBlockBytes = 210, kTileRows = 4;   // a Q6_K block; the weight rows of a simdgroup of tsg_kq_q6_k
    for (const Shape& s : { Shape{ "kernel_mul_mv_id_q6_K_f32_r4", 4, 512, 2048, true }, Shape{ "kernel_mul_mv_id_q6_K_f32_r4", 4, 1024, 2048, true },
                            Shape{ "kernel_mul_mv_id_q6_K_f32", 2, 2048, 512, false } })
    {
        const size_t row = (size_t) s.K / 256 * kBlockBytes, eb = row * s.N; std::vector<id<MTLBuffer>> W;
        for (int i = 0; i < stacks; i++)
        {
            W.push_back([dev newBufferWithLength:eb * E options:MTLResourceStorageModeShared]); uint8_t* w = (uint8_t*) W[i].contents;
            for (size_t b = 0; b + 8 <= eb * E; b += 8) { uint64_t v = rng(); memcpy(w + b, &v, 8); }
            for (size_t b = 0; b + kBlockBytes <= eb * E; b += kBlockBytes) { const uint16_t d = 0x1000 | ((uint16_t) rng() & 0x3ff); memcpy(w + b + 208, &d, 2); }
        }
        const int xr = s.own ? routes : 1;
        id<MTLBuffer> X = [dev newBufferWithLength:(size_t) maxM * xr * s.K * 4 options:MTLResourceStorageModeShared]; float* x = (float*) X.contents;
        for (size_t i = 0; i < X.length / 4; i++) x[i] = nd(rng) * std::exp(1.5f * nd(rng));
        id<MTLBuffer> Yr = [dev newBufferWithLength:(size_t) L * maxM * routes * s.N * 4 options:MTLResourceStorageModeShared], Ym = [dev newBufferWithLength:Yr.length options:MTLResourceStorageModeShared];
        const std::pair<int, double> cases[] = { { 1, 1.0 }, { 2, 1.33 }, { 3, 1.52 }, { 4, 1.6 }, { 5, 1.77 }, { 8, 2.03 }, { 16, 1.6 }, { 16, 2.8 } };
        for (const auto& c : cases)
        {
            const int M = c.first, pairs = M * routes; id<MTLBuffer> I = [dev newBufferWithLength:(size_t) L * pairs * 4 options:MTLResourceStorageModeShared]; int32_t* ids = (int32_t*) I.contents;
            double lo = 0, hi = 4, got = 0;
            for (int it = 0; it < 24; it++)
            {
                const double a = (lo + hi) / 2; size_t distinct = 0; std::mt19937_64 g(99 + M);
                for (int l = 0; l < L; l++)
                {
                    std::vector<int> perm(E); for (int i = 0; i < E; i++) perm[i] = i; std::shuffle(perm.begin(), perm.end(), g);
                    std::vector<double> w(E); for (int i = 0; i < E; i++) w[i] = std::pow(i + 1.0, -a); std::vector<char> used(E, 0);
                    for (int m = 0; m < M; m++) { std::vector<double> ww = w; for (int j = 0; j < routes; j++) { std::discrete_distribution<int> d(ww.begin(), ww.end()); int e = d(g); ww[e] = 0; ids[(l * M + m) * routes + j] = perm[e]; distinct += !used[e]; used[e] = 1; } }
                }
                got = (double) L * pairs / distinct; if (got < c.second) lo = a; else hi = a;
            }
            auto run = [&](bool ggml, id<MTLBuffer> Y) {
                id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                IdArgs ia{ M, s.N, s.K, routes, routes, xr, s.K, xr * s.K, s.N, routes * s.N, (int32_t) row, E, eb };
                if (!ggml && M > 1) for (int l = 0; l < L; l++)
                {
                    [enc setComputePipelineState:mine("tsg_kq_plan")]; [enc setBytes:&ia length:sizeof(ia) atIndex:0]; [enc setBuffer:I offset:(NSUInteger) l * pairs * 4 atIndex:1]; [enc setBuffer:Plan offset:(NSUInteger) l * 2048 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                for (int l = 0; l < L; l++)
                {
                    const NSUInteger yo = (NSUInteger) l * pairs * s.N * 4, io = (NSUInteger) l * pairs * 4;
                    if (ggml)
                    {
                        RefArgs ra{}; ra.nei0 = routes; ra.nei1 = M; ra.nbi1 = routes * 4; ra.ne00 = s.K; ra.ne01 = s.N; ra.ne02 = E; ra.nb00 = kBlockBytes; ra.nb01 = row; ra.nb02 = eb;
                        ra.ne10 = s.K; ra.ne11 = xr; ra.ne12 = M; ra.ne13 = 1; ra.nb10 = 4; ra.nb11 = s.K * 4; ra.nb12 = (uint64_t) xr * s.K * 4; ra.ne0 = s.N; ra.ne1 = routes; ra.nb1 = s.N * 4; ra.nr0 = s.nr0;
                        [enc setComputePipelineState:refpipe(s.ref)]; [enc setBytes:&ra length:sizeof(ra) atIndex:0]; [enc setBuffer:W[l % stacks] offset:0 atIndex:1]; [enc setBuffer:X offset:0 atIndex:2];
                        [enc setBuffer:Y offset:yo atIndex:3]; [enc setBuffer:I offset:io atIndex:4]; [enc setThreadgroupMemoryLength:16 atIndex:0];
                        const int t = s.nr0 * 2; [enc dispatchThreadgroups:MTLSizeMake((s.N + t - 1) / t, 1, pairs) threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                    }
                    else
                    {
                        [enc setComputePipelineState:mine("tsg_kq_q6_k")]; [enc setBuffer:X offset:0 atIndex:0]; [enc setBuffer:W[l % stacks] offset:0 atIndex:1]; [enc setBuffer:Y offset:yo atIndex:2];
                        [enc setBytes:&ia length:sizeof(ia) atIndex:3]; [enc setBuffer:Plan offset:(NSUInteger) l * 2048 atIndex:4]; [enc setBuffer:I offset:io atIndex:5];
                        const int t = kTileRows * 2; [enc dispatchThreadgroups:MTLSizeMake((s.N + t - 1) / t, pairs, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.status == MTLCommandBufferStatusError) { printf("failed: %s\n", cb.error.localizedDescription.UTF8String); exit(3); }
                return (cb.GPUEndTime - cb.GPUStartTime) / L * 1e6; };
            run(true, Yr); memset(Ym.contents, 0xff, Ym.length); run(false, Ym);
            size_t differ = 0; for (size_t k = 0; k < (size_t) L * pairs * s.N; k++) differ += ((uint32_t*) Yr.contents)[k] != ((uint32_t*) Ym.contents)[k];
            for (int k = 0; k < 40; k++) run(k % 2 == 0, k % 2 == 0 ? Yr : Ym);   // the GPU's clock rises first
            std::vector<double> t[2]; for (int k = 0; k < rounds; k++) for (int a : { k % 2, 1 - k % 2 }) t[a].push_back(run(a == 0, a == 0 ? Yr : Ym));
            for (auto& v : t) std::sort(v.begin(), v.end());
            const double base = t[0][rounds / 2], own = t[1][rounds / 2];
            printf("Q6_K [%4d, %4d] %2d rows, %.2f pairs an expert: ggml-metal %6.1f us, TensorSharp %6.1f us (%.2fx), %s", s.K, s.N, M, got, base, own, base / own,
                   differ == 0 ? "same bits" : (std::to_string(differ) + " VALUES DIFFER").c_str());
            printf("\n"); fflush(stdout);
        }
    }
    }
    return 0;
}
