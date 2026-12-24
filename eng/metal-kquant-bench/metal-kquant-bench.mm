// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// ggml_metal's block-quant kernels by themselves, without a model or ggml: TensorSharp's routed-expert kernels
// (TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal) and this tool's dense few-row probe kernels (dense-rows.metal, beside
// this file): their error against exact F64 products, whether a row's or a pair's bits depend on the ones beside it, and
// the weight bytes they read a second. Synthetic GGUF blocks (every bit pattern of a block is a valid block). Any Metal
// GPU. README.md says what the tool showed on an M5 Pro; ggml-metal-rows.cpp times ggml-metal's own kernels on the same
// shapes.
//
//   clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation metal-kquant-bench.mm -o /tmp/kqbench
//   kqbench <repo root> check [K, default 512]          exactness (a small job; K = the experts' columns)
//   kqbench <repo root> time [weight MB, default 400]   timing: run it alone on the machine
//
// check prints, per format, kernel and row count: the worst and the root-mean-square of |dst - exact| / sum |terms| over all
// outputs (F32 arithmetic sits near 3e-7 and 5e-8); for the dense probe "rows-agree" = every row's bits equal the bits the
// same row has as row 0 of a one-row product; for the experts "pairs-agree" = every (row, route) pair's bits are the same in
// every step that holds the pair, whatever the other pairs. time prints the best of several runs (GPU time). Outputs belong
// in the ignored artifacts/ directory.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct Args { int32_t M, N, K, ld_x, ld_y, row_bytes; };
struct IdArgs { int32_t M, N, K, routes, ld_ids, x_routes, ld_xr, ld_xm, ld_yr, ld_ym, row_bytes, experts; uint64_t expert_bytes; };
static id<MTLDevice> dev; static id<MTLLibrary> lib; static id<MTLCommandQueue> queue;

static id<MTLComputePipelineState> pipe(const std::string& name)
{
    static NSMutableDictionary* cache = [NSMutableDictionary new];
    NSString* key = [NSString stringWithUTF8String:name.c_str()];
    if (cache[key]) return cache[key];
    NSError* e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:key];
    if (!f) { fprintf(stderr, "no kernel %s\n", name.c_str()); exit(2); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.c_str(), e.localizedDescription.UTF8String); exit(2); }
    cache[key] = p;
    return p;
}
static uint16_t f32_to_f16(float f) { _Float16 h = (_Float16) f; uint16_t u; memcpy(&u, &h, 2); return u; }
static double f16(const uint8_t* p) { uint16_t u; memcpy(&u, p, 2); _Float16 h; memcpy(&h, &u, 2); return (double) h; }

struct Format { const char* name; int block_bytes, block; };
static const Format kFormats[] = { { "q8_0", 34, 32 }, { "q4_k", 144, 256 }, { "q5_k", 176, 256 }, { "q6_k", 210, 256 } };

// ggml's get_scale_min_k4
static void k4(int j, const uint8_t* q, int& d, int& m)
{
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// One block's weights as exact reals (F64 holds them exactly), in ggml's dequantization order.
static void dequant(const Format& f, const uint8_t* b, double* y)
{
    const std::string n = f.name;
    if (n == "q8_0") { const double d = f16(b); for (int i = 0; i < 32; i++) y[i] = d * (int8_t) b[2 + i]; }
    else if (n == "q4_k")
    {
        const double d = f16(b), mn = f16(b + 2); const uint8_t* q = b + 16;
        for (int j = 0; j < 4; j++, q += 32)
        {
            int s1, m1, s2, m2; k4(2 * j, b + 4, s1, m1); k4(2 * j + 1, b + 4, s2, m2);
            for (int l = 0; l < 32; l++) { y[64 * j + l] = d * s1 * (q[l] & 0xF) - mn * m1; y[64 * j + 32 + l] = d * s2 * (q[l] >> 4) - mn * m2; }
        }
    }
    else if (n == "q5_k")
    {
        const double d = f16(b), mn = f16(b + 2); const uint8_t* qh = b + 16; const uint8_t* ql = b + 48;
        for (int j = 0; j < 4; j++, ql += 32)
        {
            int s1, m1, s2, m2; k4(2 * j, b + 4, s1, m1); k4(2 * j + 1, b + 4, s2, m2);
            for (int l = 0; l < 32; l++)
            {
                y[64 * j + l] = d * s1 * ((ql[l] & 0xF) + ((qh[l] >> (2 * j)) & 1) * 16) - mn * m1;
                y[64 * j + 32 + l] = d * s2 * ((ql[l] >> 4) + ((qh[l] >> (2 * j + 1)) & 1) * 16) - mn * m2;
            }
        }
    }
    else
    {
        const double d = f16(b + 208); const uint8_t* ql = b; const uint8_t* qh = b + 128; const int8_t* sc = (const int8_t*) b + 192;
        for (int ip = 0; ip < 2; ip++, ql += 64, qh += 32, sc += 8, y += 128)
            for (int l = 0; l < 32; l++)
            {
                const int is = l / 16;
                const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32, q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32, q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
    }
}
// Random blocks: every code bit random, the scales finite and of a weight's size.
static void fill(const Format& f, uint8_t* w, size_t blocks, std::mt19937& rng)
{
    for (size_t i = 0; i < blocks * f.block_bytes / 4; i++) { uint32_t v = rng(); memcpy(w + 4 * i, &v, 4); }
    for (size_t i = (blocks * f.block_bytes / 4) * 4; i < blocks * f.block_bytes; i++) w[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> dd(0.0005f, 0.004f);
    const std::string n = f.name;
    for (size_t i = 0; i < blocks; i++)
    {
        uint8_t* b = w + i * f.block_bytes;
        uint16_t d = f32_to_f16(dd(rng)), m = f32_to_f16(-dd(rng) * 0.25f);
        if (n == "q8_0") { memcpy(b, &d, 2); for (int k = 0; k < 32; k++) if (b[2 + k] == 0x80) b[2 + k] = 0x81; }
        else if (n == "q6_k") memcpy(b + 208, &d, 2);
        else { memcpy(b, &d, 2); memcpy(b + 2, &m, 2); }
    }
}

// Routed experts: `experts` matrices [K, N] of one format in a stack; a row picks `routes` of them (ids), each with its own
// input when `own` (x [K, routes, M]) or the row's one. check: every pair against F64 and, bit for bit, against the same row
// and expert through the dense one-row kernel. time: a step of M rows over a stack of 256 experts [2048, 512].
template <typename A>
static double dispatch_raw(id<MTLComputePipelineState> p, NSArray<id<MTLBuffer>>* bufs, NSArray<NSNumber*>* offsets, int args_at, const A& a, MTLSize grid, int threads, int tgmem, int reps)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0, at = 0; i < bufs.count; i++, at++) { if ((int) at == args_at) at++; [enc setBuffer:bufs[i] offset:offsets ? offsets[i].unsignedLongValue : 0 atIndex:at]; }
    [enc setBytes:&a length:sizeof(a) atIndex:(NSUInteger) args_at];
    if (tgmem > 0) [enc setThreadgroupMemoryLength:(NSUInteger) ((tgmem + 15) & ~15) atIndex:0];
    for (int r = 0; r < reps; r++) [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake((NSUInteger) threads, 1, 1)];
    [enc endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "a dispatch failed: %s\n", cb.error.localizedDescription.UTF8String); exit(3); }
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;
}

static double dispatch(id<MTLComputePipelineState> p, NSArray<id<MTLBuffer>>* bufs, int args_at, Args a, int groups, int threads, int tgmem, int reps)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (NSUInteger i = 0, at = 0; i < bufs.count; i++, at++) { if ((int) at == args_at) at++; [enc setBuffer:bufs[i] offset:0 atIndex:at]; }
    [enc setBytes:&a length:sizeof(a) atIndex:(NSUInteger) args_at];
    if (tgmem > 0) [enc setThreadgroupMemoryLength:(NSUInteger) ((tgmem + 15) & ~15) atIndex:0];
    for (int r = 0; r < reps; r++)
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger) groups, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger) threads, 1, 1)];
    [enc endEncoding];
    [cb commit]; [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "a dispatch failed: %s\n", cb.error.localizedDescription.UTF8String); exit(3); }
    return (cb.GPUEndTime - cb.GPUStartTime) / reps;
}

int main(int argc, char** argv)
{
    @autoreleasepool {
    if (argc < 3) { fprintf(stderr, "usage: kqbench <repo root> check|time [weight MB]\n"); return 2; }
    dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue];
    NSString* root = [NSString stringWithUTF8String:argv[1]];
    NSString* body = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:@"TensorSharp.GGML.Native/tsm/kernels/tsg_kq.metal"]
                                               encoding:NSUTF8StringEncoding error:nil];
    NSString* probe = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:@"eng/metal-kquant-bench/dense-rows.metal"]
                                                encoding:NSUTF8StringEncoding error:nil];
    if (!body || !probe) { fprintf(stderr, "cannot read the kernels under %s\n", argv[1]); return 2; }
    body = [body stringByAppendingString:probe];
    NSString* src = [@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:body];
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    NSError* err = nil;
    lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 2; }
    printf("device %s\n", dev.name.UTF8String);
    {
        id<MTLBuffer> out = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        memset(out.contents, 0, out.length);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipe("tsg_kq_lanes")];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        int ok = 0;
        for (int i = 0; i < 32; i++) ok += ((const int32_t*) out.contents)[i] == 1;
        printf("simdgroup-matrix lanes as the matrix kernel reads them: %d of 32\n", ok);
        if (ok != 32) return 4;
    }
    const bool timing = std::string(argv[2]) == "time";
    const int ROWS = 16;
    std::mt19937 rng(20261223);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const Format& f : kFormats)
    {
        const int K = timing ? 2048 : 512;
        const long mb = argc > 3 ? atol(argv[3]) : 400;
        const size_t row_bytes = (size_t) K / f.block * f.block_bytes;
        const int N = timing ? (int) ((mb << 20) / row_bytes / 32 * 32) : 100;   // check: a last tile of four rows
        const int tiles = (N + 31) / 32;
        id<MTLBuffer> W = [dev newBufferWithLength:(size_t) N * row_bytes + 64 options:MTLResourceStorageModeShared];
        fill(f, (uint8_t*) W.contents, (size_t) N * K / f.block, rng);
        const int ld_x = K + 96;   // strided rows, 16-byte aligned like ggml's
        std::vector<float> x((size_t) ROWS * ld_x);
        for (float& v : x) v = nd(rng) * (timing ? 1.0f : std::exp(2.0f * nd(rng)));
        if (!timing)
        {
            // Ranges a step must survive: a huge value among ordinary ones, a tiny one, a step 1e-12 of its neighbours,
            // a step of zeros, a row far from 1.
            x[5] = 3.0e7f; x[ld_x + 40] = 1.0e-30f;
            for (int k = 64; k < 96; k++) x[2 * ld_x + k] *= 1.0e-12f;
            for (int k = 128; k < 160; k++) x[3 * ld_x + k] = 0.0f;
            for (int k = 0; k < K; k++) x[4 * ld_x + k] *= 3.0e-9f;
            for (int k = 0; k < K; k++) x[5 * ld_x + k] *= 2.0e6f;
        }
        id<MTLBuffer> X = [dev newBufferWithBytes:x.data() length:x.size() * 4 options:MTLResourceStorageModeShared];
        const int ld_y = N + 13;
        id<MTLBuffer> C = [dev newBufferWithLength:(size_t) ROWS * ld_y * 4 options:MTLResourceStorageModeShared];
        // x0: the rows of X from `first` on (a row's result must not depend on where it sits)
        auto product = [&](int rows, int m, int sg, int first, int reps) {
            Args a{ m, N, K, ld_x, ld_y, (int32_t) row_bytes };
            id<MTLBuffer> Xv = X;
            if (first != 0) { Xv = [dev newBufferWithBytes:x.data() + (size_t) first * ld_x length:(size_t) m * ld_x * 4 options:MTLResourceStorageModeShared]; }
            return dispatch(pipe(std::string("tsg_kq_") + f.name + "_gemv" + std::to_string(rows)), @[ Xv, W, C ], 3, a, tiles, sg * 32, sg * rows * 32 * 4, reps);
        };
        if (timing)
        {
            printf("%s: %.0f MB of weights, K %d, N %d\n", f.name, (double) N * row_bytes / 1e6, K, N);
            for (int pass = 0; pass < 2; pass++)
                for (int rows : { 1, 2, 4, 8, 16 })
                    for (int sg : { 1, 2, 4, 8 })
                    {
                        double best = 1e9;
                        for (int i = 0; i < 3; i++) best = std::min(best, product(rows, rows, sg, 0, 2));
                        if (pass == 1) printf("time %s rows %2d simdgroups %d: %7.3f ms  %4.0f GB/s\n", f.name, rows, sg, best * 1e3, (double) N * row_bytes / best / 1e9);
                    }
            continue;
        }
        // exact products in F64
        std::vector<double> wrow((size_t) K), ref((size_t) ROWS * N), mag((size_t) ROWS * N);
        for (int n = 0; n < N; n++)
        {
            for (int b = 0; b < K / f.block; b++) dequant(f, (const uint8_t*) W.contents + (size_t) n * row_bytes + (size_t) b * f.block_bytes, wrow.data() + (size_t) b * f.block);
            for (int m = 0; m < ROWS; m++)
            {
                double s = 0, ab = 0;
                for (int k = 0; k < K; k++) { const double p = wrow[k] * (double) x[(size_t) m * ld_x + k]; s += p; ab += std::fabs(p); }
                ref[(size_t) m * N + n] = s; mag[(size_t) m * N + n] = ab;
            }
        }
        // every row alone as row 0 of the one-row kernel: the bits the other kernels must repeat
        std::vector<float> alone((size_t) ROWS * N);
        for (int m = 0; m < ROWS; m++)
        {
            product(1, 1, 4, m, 1);
            memcpy(alone.data() + (size_t) m * N, C.contents, (size_t) N * 4);
        }
        struct Case { int tm, m, sg; };
        for (const Case& c : { Case{ 1, 1, 4 }, Case{ 2, 2, 4 }, Case{ 4, 3, 4 }, Case{ 4, 4, 4 }, Case{ 8, 5, 4 }, Case{ 8, 8, 4 }, Case{ 16, 9, 4 }, Case{ 16, 16, 4 },
                               Case{ 16, 16, 1 }, Case{ 16, 16, 2 }, Case{ 16, 16, 8 } })
        {
            memset(C.contents, 0xff, C.length);   // NaN where nothing is written
            product(c.tm, c.m, c.sg, 0, 1);
            const float* out = (const float*) C.contents;
            double worst = 0, rms = 0; size_t cnt = 0, bad = 0, differ = 0, stray = 0;
            for (int m = 0; m < ROWS; m++)
                for (int n = 0; n < ld_y; n++)
                {
                    const float o = out[(size_t) m * ld_y + n];
                    if (m >= c.m || n >= N) { uint32_t u; memcpy(&u, &o, 4); stray += u != 0xffffffffu; continue; }
                    if (!std::isfinite(o)) { bad++; continue; }
                    const double e = std::fabs((double) o - ref[(size_t) m * N + n]) / mag[(size_t) m * N + n];
                    worst = std::max(worst, e); rms += e * e; cnt++;
                    differ += memcmp(&o, &alone[(size_t) m * N + n], 4) != 0;
                }
            printf("check %s kernel %2d rows %2d simdgroups %d: worst %.3e rms %.3e nonfinite %zu written-outside %zu rows-agree %s\n", f.name, c.tm, c.m, c.sg,
                   worst, std::sqrt(rms / std::max<size_t>(cnt, 1)), bad, stray, c.sg != 4 ? "(another order)" : differ == 0 ? "yes" : "NO");
        }
    }
    // ---- routed experts
    for (const Format& f : kFormats)
    {
        const int K = timing ? 2048 : (argc > 3 ? atoi(argv[3]) : 512), N = timing ? 512 : 100, E = timing ? 256 : 12, routes = timing ? 8 : 3, sg = 4;
        const size_t row_bytes = (size_t) K / f.block * f.block_bytes, expert_bytes = row_bytes * N;
        id<MTLBuffer> W = [dev newBufferWithLength:(size_t) E * expert_bytes + 64 options:MTLResourceStorageModeShared];
        fill(f, (uint8_t*) W.contents, (size_t) E * N * K / f.block, rng);
        const int ld_xr = K + 32, ld_xm = ld_xr * routes + 64, ld_yr = N + 5, ld_ym = ld_yr * routes + 7;
        std::vector<float> x((size_t) ROWS * ld_xm);
        for (float& v : x) v = nd(rng) * (timing ? 1.0f : std::exp(2.0f * nd(rng)));
        id<MTLBuffer> X = [dev newBufferWithBytes:x.data() length:x.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> C = [dev newBufferWithLength:(size_t) ROWS * ld_ym * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> C1 = [dev newBufferWithLength:(size_t) N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> I = [dev newBufferWithLength:(size_t) ROWS * routes * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> I1 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        int32_t* ids = (int32_t*) I.contents;
        for (int own : { 0, 1 })
            for (int m : { 1, 2, 4, 5, 8, 16 })
            {
                const int rows = m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : m <= 8 ? 8 : 16;
                // a row's experts differ from each other; rows share experts as they fall (check: 12 experts, so often)
                size_t distinct = 0;
                {
                    std::vector<char> used((size_t) E, 0);
                    for (int r = 0; r < m; r++)
                    {
                        std::vector<int> pick;
                        while ((int) pick.size() < routes) { int e = (int) (rng() % (unsigned) E); if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e); }
                        for (int j = 0; j < routes; j++) { ids[r * routes + j] = pick[j]; distinct += !used[pick[j]]; used[pick[j]] = 1; }
                    }
                    if (!timing && m == 5) ids[2 * routes + 1] = E + 3;   // an id outside the stack: zeros
                }
                IdArgs a{ m, N, K, routes, routes, own ? routes : 1, ld_xr, ld_xm, ld_yr, ld_ym, (int32_t) row_bytes, E, (uint64_t) expert_bytes };
                const MTLSize grid = MTLSizeMake((NSUInteger) ((N + 31) / 32), (NSUInteger) (m * routes), 1);
              for (int matrix : { 1, 0 })
              {
                id<MTLComputePipelineState> p = pipe(std::string("tsg_kq_") + f.name + (matrix ? "_experts_mma" : "_experts" + std::to_string(rows)));
                const int tgmem = matrix ? sg * 4 * 64 * 4 : sg * rows * 32 * 4;
                if (timing)
                {
                    if (own) continue;
                    // a window's rows often pick the same experts: `share` rows draw their picks from the first row's
                    for (int share : { 0, 1 })
                    {
                        if (share) for (int r = 1; r < m; r++) for (int j = 0; j < routes; j++) if ((r + j) % 2 == 0) ids[r * routes + j] = ids[j];
                        std::vector<int> all(ids, ids + m * routes); std::sort(all.begin(), all.end());
                        const size_t d = std::unique(all.begin(), all.end()) - all.begin();
                        double best = 1e9;
                        for (int i = 0; i < 5; i++) best = std::min(best, dispatch_raw(p, @[ X, W, C, I ], nil, 3, a, grid, sg * 32, tgmem, 8));
                        printf("time %s experts %s [%d, %d] x %d routes, %2d rows: %3zu distinct of %3d pairs: %7.3f ms  %4.0f GB/s of distinct experts (%4.0f of pairs)\n",
                               f.name, matrix ? "matrix" : "rows  ", K, N, routes, m, d, m * routes, best * 1e3, d * expert_bytes / best / 1e9, (double) m * routes * expert_bytes / best / 1e9);
                    }
                    continue;
                }
                memset(C.contents, 0xff, C.length);
                dispatch_raw(p, @[ X, W, C, I ], nil, 3, a, grid, sg * 32, tgmem, 1);
                const float* out = (const float*) C.contents;
                double worst = 0, rms = 0; size_t cnt = 0, differ = 0, zeros = 0;
                std::vector<double> wrow((size_t) K);
                for (int r = 0; r < m; r++)
                    for (int j = 0; j < routes; j++)
                    {
                        const int e = ids[r * routes + j];
                        const float* got = out + (size_t) r * ld_ym + (size_t) j * ld_yr;
                        const size_t xat = (size_t) r * ld_xm + (size_t) (own ? j : 0) * ld_xr;
                        if (e >= E) { for (int n = 0; n < N; n++) zeros += got[n] != 0.0f; continue; }
                        if (matrix)
                        {
                            // the same pair alone in a one-row step of the matrix kernel
                            IdArgs one{ 1, N, K, 1, 1, 1, K, K, N, N, (int32_t) row_bytes, E, (uint64_t) expert_bytes };
                            *(int32_t*) I1.contents = e;
                            dispatch_raw(p, @[ X, W, C1, I1 ], @[ @(xat * 4), @0, @0, @0 ], 3, one, MTLSizeMake((NSUInteger) ((N + 31) / 32), 1, 1), sg * 32, tgmem, 1);
                        }
                        else
                        {
                            // the same row and expert through the dense one-row probe kernel
                            Args d{ 1, N, K, K, N, (int32_t) row_bytes };
                            dispatch_raw(pipe(std::string("tsg_kq_") + f.name + "_gemv1"), @[ X, W, C1 ], @[ @(xat * 4), @((size_t) e * expert_bytes), @0 ], 3, d,
                                         MTLSizeMake((NSUInteger) ((N + 31) / 32), 1, 1), sg * 32, sg * 32 * 4, 1);
                        }
                        differ += memcmp(got, C1.contents, (size_t) N * 4) != 0;
                        for (int n = 0; n < N; n++)
                        {
                            for (int b = 0; b < K / f.block; b++) dequant(f, (const uint8_t*) W.contents + (size_t) e * expert_bytes + (size_t) n * row_bytes + (size_t) b * f.block_bytes, wrow.data() + (size_t) b * f.block);
                            double sum = 0, ab = 0;
                            for (int k = 0; k < K; k++) { const double t = wrow[k] * (double) x[xat + k]; sum += t; ab += std::fabs(t); }
                            const double err = std::fabs((double) got[n] - sum) / ab;
                            worst = std::max(worst, err); rms += err * err; cnt++;
                        }
                    }
                printf("check %s experts %s rows %2d (%zu distinct of %d pairs) input-per-route %d: worst %.3e rms %.3e zero-pair-nonzeros %zu pairs-agree %s\n",
                       f.name, matrix ? "matrix" : "rows  ", m, distinct, m * routes, own, worst, std::sqrt(rms / std::max<size_t>(cnt, 1)), zeros, differ == 0 ? "yes" : "NO");
              }
            }
    }
    }
    return 0;
}
