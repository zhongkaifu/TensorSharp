// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// gemm_bench: MiniMax-H3-Image's DiT products (K x N: qkv 5376 x 21504, out 7168 x 5376, fc1 5376 x 28672,
// fc2 14336 x 5376) at a few token counts on this GPU:
//   bf16      cuBLAS BF16 GEMM, F32 accumulation and result (the default route's multiply)
//   lt        cuBLASLt int8 -> int32 (the earlier int8 route's multiply, its heuristic's first pick)
//   lt+scale  the same and the scale pass to F32 (the earlier route's product)
//   lt-best   the fastest of cuBLASLt's first 8 int8 algorithms
//   <tile>    tsg_cuda_int8_mma.cuh's kernel at that tile (F32 written by the kernel)
//   <tile>+r  the same with a rank-R LoRA extension (R = 128 a part; qkv has 3 parts)
// Each kernel's F32 product is checked bit for bit against cuBLASLt's sums and the scale pass; the extension against
// a BF16 cuBLAS product of the update added in F32 (to F32 rounding).
//
// Build: nvcc -O3 -std=c++17 -arch=sm_86 -I<repo>/TensorSharp.GGML.Native gemm_bench.cu -lcublas -lcublasLt -o gemm_bench
// Run:   gemm_bench [T,T,...] [reps]
#include "tsg_cuda_int8_mma.cuh"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "%s:%d cublas %d\n", __FILE__, __LINE__, (int) e_); std::exit(1); } } while (0)

using namespace tsg_i8mma;

// The production scale pass (tsg_cuda_q4k_gemm.cu scale_i32_f32 through tsg_int8_product).
__global__ void scale_i32_f32(float* dst, long long ld, const uint32_t* rowpeak, const uint32_t* tokpeak, long long N, long long T)
{
    const long long t = blockIdx.x;
    if (t >= T) return;
    float* col = dst + t * ld;
    const float sx = __uint_as_float(tokpeak[t]) * (1.0f / (127.0f * 127.0f));
    for (long long n = threadIdx.x; n < N; n += blockDim.x)
    {
        const float acc = (float) reinterpret_cast<const int32_t*>(col)[n];
        col[n] = __fmul_rn(acc, __fmul_rn(__uint_as_float(rowpeak[n]), sx));
    }
}

__global__ void fill_i8(int8_t* p, long long n, uint32_t seed)
{
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        uint32_t h = (uint32_t) i * 2654435761u ^ seed;
        h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        p[i] = (int8_t) ((int) (h % 255u) - 127);
    }
}

__global__ void fill_bf16(__nv_bfloat16* p, long long n, uint32_t seed, float scale)
{
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        uint32_t h = (uint32_t) i * 2246822519u ^ seed;
        h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        p[i] = __float2bfloat16_rn(((float) (h & 0xFFFF) / 65535.0f - 0.5f) * scale);
    }
}

__global__ void fill_peak(uint32_t* p, long long n, uint32_t seed)
{
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        uint32_t h = (uint32_t) i * 3266489917u ^ seed;
        h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
        p[i] = __float_as_uint(0.01f + (float) (h & 0xFFFF) / 65535.0f * 50.0f);
    }
}

__global__ void i8_to_bf16(const int8_t* s, __nv_bfloat16* d, long long n)
{
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
        d[i] = __float2bfloat16_rn((float) s[i]);
}

struct Timer
{
    cudaEvent_t a, b;
    Timer() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    // Median milliseconds of `reps` runs after two warm-ups.
    float run(const std::function<void()>& f, int reps)
    {
        f(); f();
        CK(cudaDeviceSynchronize());
        std::vector<float> ms;
        for (int i = 0; i < reps; i++)
        {
            CK(cudaEventRecord(a));
            f();
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float m = 0;
            CK(cudaEventElapsedTime(&m, a, b));
            ms.push_back(m);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    }
};

struct LtPlan
{
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> algos;
};

// The production plan (tsg_cuda_q4k_gemm.cu fp8_plan, int8): dst (N x T, ld) = W (K x N)^T x (K x T).
LtPlan lt_plan(cublasLtHandle_t lt, int64_t K, int64_t N, int64_t T, int64_t ld, int want)
{
    LtPlan p;
    const cublasOperation_t tr = CUBLAS_OP_T;
    CB(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)));
    CB(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_8I, K, N, K));
    CB(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_8I, K, T, K));
    CB(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32I, N, T, ld));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    const uint64_t work = 64ull << 20;
    CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &work, sizeof(work)));
    p.algos.resize(want);
    int found = 0;
    CB(cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, want, p.algos.data(), &found));
    p.algos.resize(found);
    cublasLtMatmulPreferenceDestroy(pref);
    return p;
}

template <class C>
struct Variant
{
    static bool run(const Args& a) { return launch<C>(a, nullptr); }
};

struct Named
{
    const char* name;
    bool (*run)(const Args&);
};

int main(int argc, char** argv)
{
    std::vector<int> Ts = { 4123, 7354, 10458, 16540 };
    if (argc > 1)
    {
        Ts.clear();
        for (char* s = std::strtok(argv[1], ","); s != nullptr; s = std::strtok(nullptr, ",")) Ts.push_back(std::atoi(s));
    }
    const int reps = argc > 2 ? std::atoi(argv[2]) : 15;
    const bool onlyMine = std::getenv("ONLY_MINE") != nullptr;
    struct Shape { const char* name; int K, N, parts; };
    const Shape shapes[] = { { "qkv", 5376, 21504, 3 }, { "out", 7168, 5376, 1 }, { "fc1", 5376, 28672, 1 }, { "fc2", 14336, 5376, 1 } };
    const int R = 128;
    const Named variants[] = {
        { "128x256x3", Variant<Cfg<128, 256, 2, 4, 3>>::run },
        { "128x256x4", Variant<Cfg<128, 256, 2, 4, 4>>::run },
        { "256x128x3", Variant<Cfg<256, 128, 4, 2, 3>>::run },
        { "256x128x4", Variant<Cfg<256, 128, 4, 2, 4>>::run },
        { "128x128x4", Variant<Cfg<128, 128, 2, 2, 4>>::run },
        { "128x256x3g16", Variant<Cfg<128, 256, 2, 4, 3, 16>>::run },
        { "128x256x3g4", Variant<Cfg<128, 256, 2, 4, 3, 4>>::run },
    };

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s sm_%d%d, %d SMs, reps %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, reps);
    cublasHandle_t h;
    CB(cublasCreate(&h));
    cublasLtHandle_t lt;
    CB(cublasLtCreate(&lt));
    Timer timer;

    int maxT = *std::max_element(Ts.begin(), Ts.end());
    size_t maxNK = 0, maxTK = 0, maxTN = 0;
    for (const Shape& s : shapes)
    {
        maxNK = std::max(maxNK, (size_t) s.N * s.K);
        maxTK = std::max(maxTK, (size_t) maxT * s.K);
        maxTN = std::max(maxTN, (size_t) maxT * s.N);
    }
    int8_t *w, *x;
    __nv_bfloat16 *wb, *xb, *sb, *ub;
    float *y0, *y1;
    uint32_t *rp, *tp;
    void* work;
    CK(cudaMalloc(&w, maxNK)); CK(cudaMalloc(&x, maxTK));
    CK(cudaMalloc(&wb, maxNK * 2)); CK(cudaMalloc(&xb, maxTK * 2));
    CK(cudaMalloc(&sb, (size_t) maxT * 3 * R * 2)); CK(cudaMalloc(&ub, (size_t) 28672 * R * 2));
    CK(cudaMalloc(&y0, maxTN * 4)); CK(cudaMalloc(&y1, maxTN * 4));
    CK(cudaMalloc(&rp, 28672 * 4)); CK(cudaMalloc(&tp, (size_t) maxT * 4));
    CK(cudaMalloc(&work, 64ull << 20));
    fill_i8<<<1024, 256>>>(w, maxNK, 1);
    fill_i8<<<1024, 256>>>(x, maxTK, 2);
    i8_to_bf16<<<1024, 256>>>(w, wb, maxNK);
    i8_to_bf16<<<1024, 256>>>(x, xb, maxTK);
    fill_bf16<<<1024, 256>>>(sb, (size_t) maxT * 3 * R, 3, 4.0f);
    fill_bf16<<<1024, 256>>>(ub, (size_t) 28672 * R, 4, 0.05f);
    fill_peak<<<64, 256>>>(rp, 28672, 5);
    fill_peak<<<64, 256>>>(tp, maxT, 6);
    CK(cudaDeviceSynchronize());

    std::printf("%-5s %6s %-14s %9s %8s %s\n", "shape", "T", "kernel", "ms", "T(FL)OPS", "check");
    for (const Shape& s : shapes)
        for (int T : Ts)
        {
            const double ops = 2.0 * s.K * (double) s.N * T;
            auto line = [&](const char* k, float ms, const char* chk) {
                std::printf("%-5s %6d %-14s %9.3f %8.1f %s\n", s.name, T, k, ms, ops / (ms * 1e-3) / 1e12, chk);
                std::fflush(stdout);
            };
            if (!onlyMine)
            {
                const float one = 1.0f, zero = 0.0f;
                float ms = timer.run([&] {
                    CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.N, T, s.K, &one, wb, CUDA_R_16BF, s.K, xb, CUDA_R_16BF, s.K,
                                    &zero, y0, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }, reps);
                line("bf16", ms, "");
            }
            LtPlan plan = lt_plan(lt, s.K, s.N, T, s.N, 8);
            const int32_t ia = 1, ib = 0;
            auto ltRun = [&](int i) {
                CB(cublasLtMatmul(lt, plan.op, &ia, w, plan.a, x, plan.b, &ib, y0, plan.c, y0, plan.c, &plan.algos[i].algo,
                                  work, plan.algos[i].workspaceSize, nullptr));
            };
            if (!onlyMine)
            {
                line("lt", timer.run([&] { ltRun(0); }, reps), "");
                float bestMs = 1e30f;
                int best = 0;
                for (int i = 0; i < (int) plan.algos.size(); i++)
                {
                    const float m = timer.run([&] { ltRun(i); }, std::max(3, reps / 3));
                    if (m < bestMs) { bestMs = m; best = i; }
                }
                char b[32];
                std::snprintf(b, sizeof(b), "lt-best(%d/%zu)", best, plan.algos.size());
                line(b, timer.run([&] { ltRun(best); }, reps), "");
            }
            // The reference product: cuBLASLt's sums, scaled.
            auto ref = [&] { ltRun(0); scale_i32_f32<<<T, 256>>>(y0, s.N, rp, tp, s.N, T); };
            line("lt+scale", timer.run(ref, reps), "");
            ref();
            CK(cudaDeviceSynchronize());
            std::vector<float> want((size_t) T * s.N), got((size_t) T * s.N);
            CK(cudaMemcpy(want.data(), y0, want.size() * 4, cudaMemcpyDeviceToHost));

            Args a;
            a.x = x; a.w = w; a.dst = y1; a.rowpeak = rp; a.tokpeak = tp;
            a.ldx = s.K; a.ldw = s.K; a.ldd = s.N; a.T = T; a.N = s.N; a.K = s.K;
            for (const Named& v : variants)
            {
                CK(cudaMemset(y1, 0xFF, (size_t) T * s.N * 4));
                if (!v.run(a)) { line(v.name, 0, "NOT TAKEN"); continue; }
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(got.data(), y1, got.size() * 4, cudaMemcpyDeviceToHost));
                const bool exact = std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
                line(v.name, timer.run([&] { v.run(a); }, reps), exact ? "exact" : "MISMATCH");
            }

            // The extension on the first variant: s.parts parts of rank R, a slot each.
            Args e = a;
            e.s = sb; e.lds = (long long) s.parts * R; e.nparts = s.parts;
            const int slot = s.N / s.parts;
            for (int i = 0; i < s.parts; i++) { e.part[i].up = ub; e.part[i].row0 = i * slot; e.part[i].rows = slot; e.part[i].col = i * R; e.part[i].rank = R; }
            if (!variants[0].run(e)) { line("ext", 0, "NOT TAKEN"); continue; }
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(got.data(), y1, got.size() * 4, cudaMemcpyDeviceToHost));
            // y0 = the update (BF16 cuBLAS, F32): per part, rows of its slot.
            const float one = 1.0f, zero = 0.0f;
            for (int i = 0; i < s.parts; i++)
                CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, slot, T, R, &one, ub, CUDA_R_16BF, R, sb + i * R, CUDA_R_16BF,
                                (int) e.lds, &zero, y0 + (size_t) i * slot, CUDA_R_32F, s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            CK(cudaDeviceSynchronize());
            std::vector<float> upd((size_t) T * s.N);
            CK(cudaMemcpy(upd.data(), y0, upd.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0;
            for (size_t i = 0; i < got.size(); i++)
            {
                const double r = (double) want[i] + upd[i];
                const double d = std::fabs(got[i] - r) / (std::fabs(r) + std::fabs(upd[i]) + 1e-3);
                worst = std::max(worst, d);
            }
            char chk[64];
            std::snprintf(chk, sizeof(chk), "rel %.2e", worst);
            char nm[32];
            std::snprintf(nm, sizeof(nm), "%s+r%d", variants[0].name, R);
            line(nm, timer.run([&] { variants[0].run(e); }, reps), chk);
        }
    return 0;
}
