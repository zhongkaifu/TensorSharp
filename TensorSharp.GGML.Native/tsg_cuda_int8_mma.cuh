// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The int8 product of --diffusion-products int8 on sm_80 and newer (tsg_cuda_q4k_gemm.cu int8_gemm), as one kernel:
//
//   dst[t, n] = float(sum_k x[t, k] w[n, k]) * (rowpeak[n] * (tokpeak[t] * (1 / 127^2)))
//
// with x the token codes [T, K] and w the weight codes [N, K] (int8, K contiguous), each multiplication rounded once
// (__fmul_rn), as scale_i32_f32 computes it from cuBLASLt's int32 sums. Here the sums never leave the registers: the
// kernel accumulates them on the int8 tensor cores (mma.sync m16n8k32) and writes the F32 result, so the product's
// int32 [T, N] is neither written, read again nor written back (at the DiT's widest products that pass cost a quarter
// of the multiply).
//
// An optional extension adds a low-rank (LoRA) update in the same kernel, unmerged:
//
//   dst[t, n] += sum_r s[t, r] u[n, r]     (BF16 operands, F32 accumulation: mma.sync m16n8k16)
//
// where s is the shrink (down x) of the update's parts and u their up factors. A part covers a slot of weight rows
// [row0, row0 + rows) with its own up [rows, rank] and its own columns [col, col + rank) of s; a CTA's rows lie in one
// slot (the launcher checks), so it multiplies only that part's rank. The update is added to the scaled int8 product
// in F32 by the tensor cores' accumulation; its order is the hardware's (as in any F32 GEMM).
//
// Tiles: BM tokens x BN weight rows a CTA, K in steps of 64 bytes (64 int8 or 32 BF16), STAGES of cp.async
// prefetch; shared tiles of 64-byte rows with the 16-byte chunks XOR-swizzled so that ldmatrix reads conflict-free.
// CTAs are launched in groups of GROUP_M token tiles so that the ones running together share weight tiles in L2.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace tsg_i8mma {

// One part of a LoRA update (see the header).
struct ExtPart
{
    const __nv_bfloat16* up = nullptr;  // [rows, rank], rank contiguous
    int row0 = 0, rows = 0;             // the weight rows it updates
    int col = 0, rank = 0;              // its columns of s
};

struct Args
{
    const int8_t* x = nullptr;          // tokens [T, ldx bytes]
    const int8_t* w = nullptr;          // weight rows [N, ldw bytes]
    float* dst = nullptr;               // [T, ldd floats]
    const uint32_t* rowpeak = nullptr;  // [N] F32 bits
    const uint32_t* tokpeak = nullptr;  // [T] F32 bits
    long long ldx = 0, ldw = 0, ldd = 0;
    int T = 0, N = 0, K = 0;
    int raw = 0;                        // 1: store the int32 sums (tests)
    // The extension (nparts 0: none).
    const __nv_bfloat16* s = nullptr;   // [T, lds elements]
    long long lds = 0;
    int nparts = 0;
    ExtPart part[3];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Byte offset of 16-byte chunk c (0..3) of row r in a tile of 64-byte rows.
__device__ __forceinline__ int swz(int r, int c)
{
    return r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid)
{
    const int n = valid ? 16 : 0;   // 0: zero-fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int BM_, int BN_, int WARPS_M_, int WARPS_N_, int STAGES_, int GROUP_M_ = 8>
struct Cfg
{
    static constexpr int BM = BM_, BN = BN_, WARPS_M = WARPS_M_, WARPS_N = WARPS_N_, STAGES = STAGES_, GROUP_M = GROUP_M_;
    static constexpr int BK = 64;                                   // bytes a k tile
    static constexpr int THREADS = WARPS_M * WARPS_N * 32;
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;      // a warp's tile
    static constexpr int MI = WM / 16, NI = WN / 8;
    static constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STAGE_BYTES = A_BYTES + B_BYTES;
    static constexpr int SMEM = STAGES * STAGE_BYTES;
    static_assert(WM % 16 == 0 && WN % 16 == 0, "warp tile");
    static_assert((BM * 4) % THREADS == 0 && (BN * 4) % THREADS == 0, "loader");
};

// A thread's share of loading one operand's k tile (64 bytes of each of ROWS rows) into a shared tile: its chunks'
// global sources (advanced by 64 bytes a tile) and shared offsets, and which rows exist.
template <class C, int ROWS>
struct TileLoader
{
    static constexpr int PER = ROWS * 4 / C::THREADS;
    const char* src[PER];
    uint32_t dst[PER];
    bool ok[PER];

    __device__ __forceinline__ TileLoader(const char* base, long long stride, int valid)
    {
#pragma unroll
        for (int i = 0; i < PER; i++)
        {
            const int idx = i * C::THREADS + static_cast<int>(threadIdx.x);
            const int r = idx >> 2, c = idx & 3;
            ok[i] = r < valid;
            src[i] = ok[i] ? base + static_cast<long long>(r) * stride + c * 16 : base;
            dst[i] = static_cast<uint32_t>(swz(r, c));
        }
    }

    __device__ __forceinline__ void load(uint32_t stage, int kt) const
    {
#pragma unroll
        for (int i = 0; i < PER; i++) cp_async16(stage + dst[i], ok[i] ? src[i] + kt * 64 : src[i], ok[i]);
    }
};

// A run of k tiles over two operands: A (BM token rows) and B (BN weight rows), accumulated into acc with the int8
// (BF16 = false) or BF16 (true) MMA. The fragments of the next k step are read from shared memory while the tensor
// cores multiply the current ones; the next tile's global loads are issued one k step in. Leaves no cp.async in
// flight and the shared tiles free.
template <class C, bool BF16, typename Acc>
__device__ __forceinline__ void mainloop(char* smem, const char* a, long long lda, int aValid, const char* b, long long ldb,
                                         int bValid, int ktiles, Acc (&acc)[C::MI][C::NI][4])
{
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int wm = warp / C::WARPS_N, wn = warp % C::WARPS_N;
    const uint32_t base = smem_u32(smem);
    const TileLoader<C, C::BM> la(a, lda, aValid);
    const TileLoader<C, C::BN> lb(b, ldb, bValid);

#pragma unroll
    for (int s = 0; s < C::STAGES - 1; s++)
    {
        if (s < ktiles)
        {
            la.load(base + s * C::STAGE_BYTES, s);
            lb.load(base + s * C::STAGE_BYTES + C::A_BYTES, s);
        }
        cp_async_commit();
    }

    // This lane's ldmatrix addresses within a stage, for k step 0 and 1: A (x4 = 16 rows, both 16-byte halves of the
    // step) and B (x4 = two n tiles of 8 rows). A row's swizzle depends on (row >> 1) & 3, which the 16-row strides
    // between a warp's fragments leave alone.
    const int aRow = wm * C::WM + (lane & 7) + ((lane >> 3) & 1) * 8, aChunk = lane >> 4;
    const int bRow = wn * C::WN + (lane & 7) + (lane >> 4) * 8, bChunk = (lane >> 3) & 1;
    const uint32_t aOff[2] = { static_cast<uint32_t>(swz(aRow, aChunk)), static_cast<uint32_t>(swz(aRow, 2 + aChunk)) };
    const uint32_t bOff[2] = { static_cast<uint32_t>(C::A_BYTES + swz(bRow, bChunk)),
                               static_cast<uint32_t>(C::A_BYTES + swz(bRow, 2 + bChunk)) };

    uint32_t af[2][C::MI][4];
    uint32_t bf[2][C::NI][2];
    auto frags = [&](int buf, uint32_t stage, int ks) {
#pragma unroll
        for (int mi = 0; mi < C::MI; mi++)
            ldsm_x4(stage + aOff[ks] + mi * 16 * 64, af[buf][mi][0], af[buf][mi][1], af[buf][mi][2], af[buf][mi][3]);
#pragma unroll
        for (int nj = 0; nj < C::NI / 2; nj++)
            ldsm_x4(stage + bOff[ks] + nj * 16 * 64, bf[buf][2 * nj][0], bf[buf][2 * nj][1], bf[buf][2 * nj + 1][0],
                    bf[buf][2 * nj + 1][1]);
    };
    auto multiply = [&](int buf) {
#pragma unroll
        for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
            for (int ni = 0; ni < C::NI; ni++)
            {
                if constexpr (BF16) mma_bf16(acc[mi][ni], af[buf][mi], bf[buf][ni][0], bf[buf][ni][1]);
                else mma_s8(acc[mi][ni], af[buf][mi], bf[buf][ni][0], bf[buf][ni][1]);
            }
    };

    cp_async_wait<C::STAGES - 2>();
    __syncthreads();
    int readStage = 0, writeStage = C::STAGES - 1;
    if (ktiles > 0) frags(0, base, 0);
    for (int kt = 0; kt < ktiles; kt++)
    {
        const uint32_t cur = base + readStage * C::STAGE_BYTES;
        // k step 0: read step 1's fragments, issue tile kt + STAGES - 1's loads (into the stage tile kt - 1 used, which
        // every warp finished reading before the barrier that ended the previous tile), multiply step 0.
        frags(1, cur, 1);
        if (kt + C::STAGES - 1 < ktiles)
        {
            la.load(base + writeStage * C::STAGE_BYTES, kt + C::STAGES - 1);
            lb.load(base + writeStage * C::STAGE_BYTES + C::A_BYTES, kt + C::STAGES - 1);
        }
        cp_async_commit();
        writeStage = writeStage + 1 == C::STAGES ? 0 : writeStage + 1;
        multiply(0);
        // k step 1: wait for tile kt + 1, read its step 0's fragments, multiply step 1.
        cp_async_wait<C::STAGES - 2>();
        __syncthreads();
        readStage = readStage + 1 == C::STAGES ? 0 : readStage + 1;
        if (kt + 1 < ktiles) frags(0, base + readStage * C::STAGE_BYTES, 0);
        multiply(1);
    }
    cp_async_wait<0>();
    __syncthreads();
}

template <class C>
__global__ void __launch_bounds__(C::THREADS, 1) int8_gemm_kernel(const Args p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();   // cp.async and the m16n8k32 int8 MMA are sm_80's; launch() never launches it below
#else
    extern __shared__ __align__(128) char smem[];
    // The CTA's tile: groups of GROUP_M token tiles, weight tiles across a group.
    const int tilesM = (p.T + C::BM - 1) / C::BM, tilesN = (p.N + C::BN - 1) / C::BN;
    const int pid = static_cast<int>(blockIdx.x);
    const int inGroup = C::GROUP_M * tilesN;
    const int group = pid / inGroup, firstM = group * C::GROUP_M;
    const int groupM = min(tilesM - firstM, C::GROUP_M);
    const int tm = firstM + (pid % inGroup) % groupM, tn = (pid % inGroup) / groupM;
    const int m0 = tm * C::BM, n0 = tn * C::BN;

    int acc[C::MI][C::NI][4];
#pragma unroll
    for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
        for (int ni = 0; ni < C::NI; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0;

    mainloop<C, false>(smem, reinterpret_cast<const char*>(p.x) + static_cast<long long>(m0) * p.ldx, p.ldx, p.T - m0,
                       reinterpret_cast<const char*>(p.w) + static_cast<long long>(n0) * p.ldw, p.ldw, p.N - n0,
                       p.K / 64, acc);

    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int wm = warp / C::WARPS_N, wn = warp % C::WARPS_N;
    const int g = lane >> 2, tig = lane & 3;
    const int tBase = m0 + wm * C::WM + g, nBase = n0 + wn * C::WN + tig * 2;

    if (p.raw)
    {
#pragma unroll
        for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
            for (int h = 0; h < 2; h++)
            {
                const int t = tBase + mi * 16 + h * 8;
                if (t >= p.T) continue;
                int* row = reinterpret_cast<int*>(p.dst + static_cast<long long>(t) * p.ldd);
#pragma unroll
                for (int ni = 0; ni < C::NI; ni++)
                {
                    const int n = nBase + ni * 8;
                    if (n < p.N) row[n] = acc[mi][ni][2 * h];
                    if (n + 1 < p.N) row[n + 1] = acc[mi][ni][2 * h + 1];
                }
            }
        return;
    }

    // The scales: (rowpeak * (tokpeak * (1 / 127^2))), each product rounded once.
    float sx[C::MI][2], sw[C::NI][2];
#pragma unroll
    for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int t = tBase + mi * 16 + h * 8;
            sx[mi][h] = t < p.T ? __fmul_rn(__uint_as_float(p.tokpeak[t]), 1.0f / (127.0f * 127.0f)) : 0.0f;
        }
#pragma unroll
    for (int ni = 0; ni < C::NI; ni++)
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int n = nBase + ni * 8 + h;
            sw[ni][h] = n < p.N ? __uint_as_float(p.rowpeak[n]) : 0.0f;
        }
    float y[C::MI][C::NI][4];
#pragma unroll
    for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
        for (int ni = 0; ni < C::NI; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                y[mi][ni][e] = __fmul_rn(__int2float_rn(acc[mi][ni][e]), __fmul_rn(sw[ni][e & 1], sx[mi][e >> 1]));

    // The LoRA update of the slot this CTA's rows lie in.
    if (p.nparts > 0)
    {
        int at = -1;
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (i < p.nparts && n0 >= p.part[i].row0 && n0 < p.part[i].row0 + p.part[i].rows) at = i;
        if (at >= 0)
        {
            const ExtPart& e = p.part[at];
            mainloop<C, true>(smem,
                              reinterpret_cast<const char*>(p.s + static_cast<long long>(m0) * p.lds + e.col), p.lds * 2,
                              p.T - m0,
                              reinterpret_cast<const char*>(e.up + static_cast<long long>(n0 - e.row0) * e.rank),
                              static_cast<long long>(e.rank) * 2, e.row0 + e.rows - n0, e.rank / 32, y);
        }
    }

    const bool pairs = (p.ldd & 1) == 0 && (reinterpret_cast<uintptr_t>(p.dst) & 7) == 0;
#pragma unroll
    for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int t = tBase + mi * 16 + h * 8;
            if (t >= p.T) continue;
            float* row = p.dst + static_cast<long long>(t) * p.ldd;
#pragma unroll
            for (int ni = 0; ni < C::NI; ni++)
            {
                const int n = nBase + ni * 8;
                if (pairs && n + 1 < p.N)
                    *reinterpret_cast<float2*>(row + n) = make_float2(y[mi][ni][2 * h], y[mi][ni][2 * h + 1]);
                else
                {
                    if (n < p.N) row[n] = y[mi][ni][2 * h];
                    if (n + 1 < p.N) row[n + 1] = y[mi][ni][2 * h + 1];
                }
            }
        }
#endif
}

// Whether the kernel takes this product: K whole 64-byte tiles, rows 16-byte aligned, each update part's rank whole
// 32-element tiles and its slot whole BN-row tiles.
template <class C>
inline bool takes(const Args& p)
{
    if (p.T <= 0 || p.N <= 0 || p.K <= 0 || p.K % 64 != 0) return false;
    if (p.ldx % 16 != 0 || p.ldw % 16 != 0 || p.ldx < p.K || p.ldw < p.K || p.ldd < p.N) return false;
    if ((reinterpret_cast<uintptr_t>(p.x) & 15) != 0 || (reinterpret_cast<uintptr_t>(p.w) & 15) != 0) return false;
    if (p.nparts < 0 || p.nparts > 3) return false;
    if (p.nparts > 0 && (p.s == nullptr || p.lds % 8 != 0 || (reinterpret_cast<uintptr_t>(p.s) & 15) != 0)) return false;
    for (int i = 0; i < p.nparts; i++)
    {
        const ExtPart& e = p.part[i];
        if (e.up == nullptr || e.rank <= 0 || e.rank % 32 != 0 || e.col % 8 != 0 || e.col + e.rank > p.lds) return false;
        if (e.row0 < 0 || e.rows <= 0 || e.row0 % C::BN != 0 || (e.rows % C::BN != 0 && e.row0 + e.rows != p.N)) return false;
        if (e.row0 + e.rows > p.N || (reinterpret_cast<uintptr_t>(e.up) & 15) != 0) return false;
    }
    return true;
}

// Launches the product on `stream`. False (nothing launched) when the kernel does not take it or the launch failed.
// `static`, not `inline`: every translation unit that includes this header has its own instance of the kernel, and the
// shared memory is granted an instance. With one `ready` for the program (an inline function's static is shared), the
// second unit to launch found it set, never asked for its own kernel's shared memory, and its launch was refused
// (tsg_cuda_q4k_gemm.cu and tsg_cuda_int8_rot.cu in one process: whichever ran second failed).
template <class C>
static bool launch(const Args& p, cudaStream_t stream)
{
    if (!takes<C>(p)) return false;
    // Per device (a layer split runs the DiT's blocks on several GPUs of one process): sm_80 or newer, and the kernel's
    // shared memory granted. 0 unknown, 1 ready, -1 not.
    static signed char ready[16] = {};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 16) return false;
    if (ready[device] == 0)
    {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                        major >= 8 &&
                        cudaFuncSetAttribute(int8_gemm_kernel<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) ==
                            cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        ready[device] = ok ? 1 : -1;
    }
    if (ready[device] < 0) return false;
    const long long tiles = static_cast<long long>((p.T + C::BM - 1) / C::BM) * ((p.N + C::BN - 1) / C::BN);
    if (tiles > 0x7fffffffLL) return false;
    int8_gemm_kernel<C><<<static_cast<unsigned int>(tiles), C::THREADS, C::SMEM, stream>>>(p);
    return cudaGetLastError() == cudaSuccess;
}

} // namespace tsg_i8mma
