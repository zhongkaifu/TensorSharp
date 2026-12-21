// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Kernels for products of INT4 weights quantized in groups of 256 (one scale and one offset a group) and a step's tokens, each
// group of 256 of a token's values rounded to int8 against its own peak, on the int8 tensor cores (sm_80 and newer):
//
//   dst[t, n] = sum_g p[t, g] ( s[n, g] * sum_k q[n, g, k] a[t, g, k]  -  z[n, g] * sum_k a[t, g, k] )
//
// with a = rint(x * (127 / peak)) the token's codes and p = peak / 127 their scale, q the weight's 4-bit codes, s = d * c0 and
// z = dmin * c1 its group's scale and offset (why a scale a group: GraphProgram.TokenInt8Activations). The inner sums run as
// s8 x s8 -> int32 (mma.sync m16n8k32; a code of 0 to 15 is a valid s8), exact, and the outer ones in F32, a group after a group with
// two fused multiply-adds each, whatever the tile: a token's products are the same bits whatever tokens stand beside it.
//
// The weights are packed for these kernels (pack_q4k): a unit is one group of 32 rows, 4,288 bytes (134 a group),
//
//   half2 (d, dmin)[32]                    128 bytes
//   uchar2 (c0, c1)[32]                    64 bytes
//   2 halves of 128 values: 32 rows x 64   2 x 2,048 bytes
//
// and a matrix [N, K] is N / 32 rows of K / 256 units. A half lies as the shared tile the tensor cores read it from (its rows' 16-byte
// chunks swizzled, swz64), so loading one is a copy of whole cache lines. Byte 32 j + l of a row's half holds value 64 j + l in its low and
// value 64 j + 32 + l in its high nibble (Q4_K's order): the 32 bytes one k step of the tensor core reads hold two k steps of the
// weight, which the two nibble masks of the loaded registers part.
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace tsg_int4_groups {

constexpr int GROUP = 256, UNIT = 32;              // values a group, rows a unit
constexpr int CODES = UNIT * 4, HEAD = CODES + UNIT * 2, HALF = UNIT * 64;   // where a unit's 6-bit codes and its 4-bit ones start; bytes of half of those
constexpr int UNIT_BYTES = HEAD + 2 * HALF;
constexpr int MAX_PARTS = 4;

// One weight matrix [N, K] and where its product goes; or, in a gated product (gemm's GATED), gate and up matrices of one shape
// whose dst receives silu(w x) * (up x).
struct Part
{
    const char* w = nullptr;
    const char* up = nullptr;
    float* dst = nullptr;            // [T, ldd floats]
    long long ldd = 0;
    int N = 0;
};

struct Args
{
    const char* a = nullptr;         // the tokens' codes, [T, K] bytes, with room for a multiple of 16 tokens
    const float2* heads = nullptr;   // [G, P] a group's scale p, and p times its codes' sum; P >= T a multiple of 16
    int T = 0, P = 0, G = 0;
    int nparts = 0;
    int tiles[MAX_PARTS + 1] = {};   // first weight tile of each part, then their number
    Part part[MAX_PARTS];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// Shared tiles of 128-byte (the tokens') and 64-byte rows (the weights'): the 16-byte chunks of a row are XOR-swizzled by the
// row, so that the eight rows an ldmatrix reads lie in different banks.
__host__ __device__ __forceinline__ int swz128(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }
__host__ __device__ __forceinline__ int swz64(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void cp_async16(uint32_t dst, const char* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// c = a b, or c += a b.
__device__ __forceinline__ void mma_s8_first(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%10,%10,%10};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// BM tokens x BN weight rows a CTA over WARPS_M x WARPS_N warps, half a group (128 values) a k tile, STAGES of cp.async; the
// CTAs in groups of GROUP_M token tiles, so that the ones running together share weight tiles in L2.
template <int BM_, int BN_, int WARPS_M_, int WARPS_N_, int STAGES_, int GROUP_M_ = 8>
struct Cfg
{
    static constexpr int BM = BM_, BN = BN_, WARPS_M = WARPS_M_, WARPS_N = WARPS_N_, STAGES = STAGES_, GROUP_M = GROUP_M_;
    static constexpr int THREADS = WARPS_M * WARPS_N * 32;
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N, MI = WM / 16, NI = WN / 8;
    // A stage: the tokens' codes, the weights', the weights' (d, dmin) and (c0, c1), the tokens' heads.
    static constexpr int B_AT = BM * 128, S_AT = B_AT + BN * 64, C_AT = S_AT + BN * 4, H_AT = C_AT + BN * 2, STAGE = H_AT + BM * 8;
    static constexpr int SMEM = STAGES * STAGE;
    static_assert(WM % 16 == 0 && WN % 16 == 0 && BN % 64 == 0 && STAGES >= 3, "tile");
    static constexpr bool GATES = WN % 32 == 0;   // a warp's rows hold both factors of a gated product
};

// In a gated product's weight tile, rows 32 i + j and 32 i + 16 + j are rows 16 i + j of gate and of up, which leaves both
// factors of an element in one warp.
template <bool GATED> __device__ __forceinline__ int row_of(int r) { return GATED ? (r >> 5) * 16 + (r & 15) : r; }

// A thread's share of loading the k tiles: the tokens' codes and heads, the weights' codes and scales.
template <class C, bool GATED>
struct Loader
{
    static constexpr int NA = C::BM * 8, NB = C::BN * 4, NS = C::BN / 4, NC = C::BN / 8, NH = C::BM / 2;   // 16-byte chunks a tile
    static constexpr __host__ __device__ int per(int n) { return (n + C::THREADS - 1) / C::THREADS; }
    const char* a[per(NA)];
    const char* b[per(NB)];
    const char* s[per(NS)];
    const char* c[per(NC)];
    const char* h[per(NH)];       // null: a chunk of rows that do not exist (what is computed from it is not written)
    long long headStep;

    __device__ __forceinline__ Loader(const Args& p, int m0, const Part& part, int n0)
    {
        const int tid = static_cast<int>(threadIdx.x), K = p.G * GROUP, rows = (p.T + 15) & ~15;   // a chunk holds two tokens' heads
        const long long row = static_cast<long long>(p.G) * UNIT_BYTES;
        // Virtual row r of the tile in its unit; `at` its bytes there.
        auto weight = [&](int r, int at) -> const char* {
            const int n = n0 + row_of<GATED>(r);
            return n < part.N ? (GATED && (r & 16) != 0 ? part.up : part.w) + (n / UNIT) * row + at : nullptr;
        };
#pragma unroll
        for (int i = 0; i < per(NA); i++)
        {
            const int at = tid + i * C::THREADS, t = m0 + at / 8;
            a[i] = at < NA && t < rows ? p.a + static_cast<long long>(t) * K + (at % 8) * 16 : nullptr;
        }
#pragma unroll
        for (int i = 0; i < per(NB); i++)
        {
            const int at = tid + i * C::THREADS, r = at / 4;
            b[i] = at < NB ? weight(r, HEAD + (row_of<GATED>(r) % UNIT) * 64 + (at % 4) * 16) : nullptr;
        }
#pragma unroll
        for (int i = 0; i < per(NS); i++)
        {
            const int at = tid + i * C::THREADS, r = at * 4;
            s[i] = at < NS ? weight(r, (row_of<GATED>(r) % UNIT) * 4) : nullptr;
        }
#pragma unroll
        for (int i = 0; i < per(NC); i++)
        {
            const int at = tid + i * C::THREADS, r = at * 8;
            c[i] = at < NC ? weight(r, CODES + (row_of<GATED>(r) % UNIT) * 2) : nullptr;
        }
#pragma unroll
        for (int i = 0; i < per(NH); i++)
        {
            const int at = tid + i * C::THREADS, t = m0 + at * 2;
            h[i] = at < NH && t < rows ? reinterpret_cast<const char*>(p.heads + t) : nullptr;
        }
        headStep = static_cast<long long>(p.P) * 8;
    }

    // Half `half` of group g into the stage at `stage`; the group's scales and heads come with its second half.
    __device__ __forceinline__ void load(uint32_t stage, int g, int half) const
    {
        const int tid = static_cast<int>(threadIdx.x);
        const long long ka = static_cast<long long>(g) * GROUP + half * 128, kb = static_cast<long long>(g) * UNIT_BYTES;
#pragma unroll
        for (int i = 0; i < per(NA); i++)
            if (a[i] != nullptr)
            {
                const int at = tid + i * C::THREADS;
                cp_async16(stage + static_cast<uint32_t>(swz128(at / 8, at % 8)), a[i] + ka);
            }
#pragma unroll
        for (int i = 0; i < per(NB); i++)
            if (b[i] != nullptr) cp_async16(stage + C::B_AT + (tid + i * C::THREADS) * 16, b[i] + kb + half * HALF);
        if (half == 0) return;
#pragma unroll
        for (int i = 0; i < per(NS); i++)
            if (s[i] != nullptr) cp_async16(stage + C::S_AT + (tid + i * C::THREADS) * 16, s[i] + kb);
#pragma unroll
        for (int i = 0; i < per(NC); i++)
            if (c[i] != nullptr) cp_async16(stage + C::C_AT + (tid + i * C::THREADS) * 16, c[i] + kb);
#pragma unroll
        for (int i = 0; i < per(NH); i++)
            if (h[i] != nullptr) cp_async16(stage + C::H_AT + (tid + i * C::THREADS) * 16, h[i] + g * headStep);
    }
};

// The products of the CTA's token tile and its tile of weight rows: out[mi][ni][e] of the calling thread's elements. Leaves no cp.async in flight.
template <class C, bool GATED>
__device__ __forceinline__ void multiply(char* tiles, const Args& p, int m0, const Part& part, int n0, float (&out)[C::MI][C::NI][4])
{
    const uint32_t smem = smem_u32(tiles);
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int wm = warp / C::WARPS_N, wn = warp % C::WARPS_N;
    const Loader<C, GATED> loader(p, m0, part, n0);
    const int halves = 2 * p.G;
#pragma unroll
    for (int s = 0; s < C::STAGES - 1; s++)
    {
        if (s < halves) loader.load(smem + s * C::STAGE, s >> 1, s & 1);
        cp_async_commit();
    }

    // This lane's ldmatrix addresses within a stage, by k step of 32 values for the tokens (x4: 16 rows, the step's two chunks) and
    // of 64 for the weights (x4: two n tiles of 8 rows, its two chunks). A row's swizzle repeats every 8 rows.
    const int aRow = wm * C::WM + (lane & 15), aChunk = lane >> 4;
    const int bRow = wn * C::WN + (lane & 7) + (lane >> 4) * 8, bChunk = (lane >> 3) & 1;
    uint32_t aOff[4], bOff[2];
#pragma unroll
    for (int k = 0; k < 4; k++) aOff[k] = static_cast<uint32_t>(swz128(aRow, 2 * k + aChunk));
#pragma unroll
    for (int k = 0; k < 2; k++) bOff[k] = static_cast<uint32_t>(C::B_AT + swz64(bRow, 2 * k + bChunk));
    // The elements of this lane: tokens tRow + 16 mi + 8 h, weight rows nRow + 8 ni + e.
    const int tRow = wm * C::WM + (lane >> 2), nRow = wn * C::WN + (lane & 3) * 2;

    int acc[C::MI][C::NI][4];
    uint32_t af[2][C::MI][4], bf[2][C::NI][2];
    float s[C::NI][2], z[C::NI][2];
    float2 heads[C::MI][2];
    auto tokens = [&](int buf, uint32_t stage, int k) {
#pragma unroll
        for (int mi = 0; mi < C::MI; mi++)
            ldsm_x4(stage + aOff[k] + mi * 16 * 128, af[buf][mi][0], af[buf][mi][1], af[buf][mi][2], af[buf][mi][3]);
    };
    auto weights = [&](int buf, uint32_t stage, int k) {
#pragma unroll
        for (int nj = 0; nj < C::NI / 2; nj++)
            ldsm_x4(stage + bOff[k] + nj * 16 * 64, bf[buf][2 * nj][0], bf[buf][2 * nj][1], bf[buf][2 * nj + 1][0], bf[buf][2 * nj + 1][1]);
    };
    // One k step of 32 values. The group's first starts its sums; behind its last, each tile's sums are scaled LAG tiles after
    // its product, while the tensor cores work on.
    constexpr int TILES = C::MI * C::NI, LAG = TILES < 6 ? TILES / 2 : 3;
    auto scaled = [&](int tile) {
        const int mi = tile % C::MI, ni = tile / C::MI;
#pragma unroll
        for (int e = 0; e < 4; e++)
            out[mi][ni][e] = __fmaf_rn(-z[ni][e & 1], heads[mi][e >> 1].y,
                                       __fmaf_rn(__fmul_rn(s[ni][e & 1], heads[mi][e >> 1].x), static_cast<float>(acc[mi][ni][e]), out[mi][ni][e]));
    };
    auto products = [&](int abuf, int bbuf, int shift, bool first, bool last) {
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int tile = 0; tile < TILES; tile++)
        {
            const int mi = tile % C::MI, ni = tile / C::MI;
            if (mi == 0) b0 = (bf[bbuf][ni][0] >> shift) & 0x0F0F0F0Fu, b1 = (bf[bbuf][ni][1] >> shift) & 0x0F0F0F0Fu;
            if (first) mma_s8_first(acc[mi][ni], af[abuf][mi], b0, b1);
            else mma_s8(acc[mi][ni], af[abuf][mi], b0, b1);
            if (last && tile >= LAG) scaled(tile - LAG);
        }
        if (last)
#pragma unroll
            for (int tile = TILES - LAG; tile < TILES; tile++) scaled(tile);
    };
#pragma unroll
    for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
        for (int ni = 0; ni < C::NI; ni++)
#pragma unroll
            for (int e = 0; e < 4; e++) out[mi][ni][e] = 0.0f;

    cp_async_wait<C::STAGES - 2>();
    __syncthreads();
    int readStage = 0, writeStage = C::STAGES - 1;
    tokens(0, smem, 0);
    weights(0, smem, 0);
    for (int g = 0; g < p.G; g++)
#pragma unroll
        for (int half = 0; half < 2; half++)
        {
            const uint32_t cur = smem + readStage * C::STAGE;
            // The next fragments are read while the tensor cores multiply the current ones; the tile STAGES - 1 ahead goes into
            // the stage the previous tile used, which every warp finished reading before the barrier that ended it.
            tokens(1, cur, 1);
            weights(1, cur, 1);
            const int ahead = 2 * g + half + C::STAGES - 1;
            if (ahead < halves) loader.load(smem + writeStage * C::STAGE, ahead >> 1, ahead & 1);
            cp_async_commit();
            writeStage = writeStage + 1 == C::STAGES ? 0 : writeStage + 1;
            products(0, 0, 0, half == 0, false);
            tokens(0, cur, 2);
            products(1, 0, 4, false, false);
            if (half == 1)
            {
                const char* at = tiles + readStage * C::STAGE;
#pragma unroll
                for (int ni = 0; ni < C::NI; ni++)
#pragma unroll
                    for (int e = 0; e < 2; e++)
                    {
                        const int r = nRow + ni * 8 + e;
                        const float2 d = __half22float2(reinterpret_cast<const __half2*>(at + C::S_AT)[r]);
                        const uchar2 c = reinterpret_cast<const uchar2*>(at + C::C_AT)[r];
                        s[ni][e] = d.x * static_cast<float>(c.x);
                        z[ni][e] = d.y * static_cast<float>(c.y);
                    }
#pragma unroll
                for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
                    for (int h = 0; h < 2; h++) heads[mi][h] = reinterpret_cast<const float2*>(at + C::H_AT)[tRow + mi * 16 + h * 8];
            }
            tokens(1, cur, 3);
            products(0, 1, 0, false, false);
            cp_async_wait<C::STAGES - 2>();
            __syncthreads();
            readStage = readStage + 1 == C::STAGES ? 0 : readStage + 1;
            const uint32_t next = smem + readStage * C::STAGE;   // past the last tile: read, and not used
            tokens(0, next, 0);
            weights(0, next, 0);
            products(1, 1, 4, false, half == 1);
        }
    cp_async_wait<0>();
    __syncthreads();
}

template <class C, bool GATED>
__global__ void __launch_bounds__(C::THREADS, 1) gemm(const Args p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __trap();   // cp.async and the m16n8k32 s8 MMA are sm_80's; launch() never launches it below
#else
    extern __shared__ __align__(128) char smem[];
    // The CTA's tile: groups of GROUP_M token tiles, the weight tiles of every part across a group.
    const int tilesM = (p.T + C::BM - 1) / C::BM, tilesN = p.tiles[p.nparts];
    const int pid = static_cast<int>(blockIdx.x), inGroup = C::GROUP_M * tilesN;
    const int group = pid / inGroup, firstM = group * C::GROUP_M, groupM = min(tilesM - firstM, C::GROUP_M);
    const int tm = firstM + (pid % inGroup) % groupM;
    int tn = (pid % inGroup) / groupM, at = 0;
    while (at + 1 < p.nparts && tn >= p.tiles[at + 1]) at++;
    tn -= p.tiles[at];
    const Part& part = p.part[at];
    const int m0 = tm * C::BM, n0 = tn * (GATED ? C::BN / 2 : C::BN);
    float out[C::MI][C::NI][4];
    multiply<C, GATED>(smem, p, m0, part, n0, out);

    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int tRow = m0 + (warp / C::WARPS_N) * C::WM + (lane >> 2), wn = warp % C::WARPS_N;
    const int nRow = n0 + wn * (GATED ? C::WN / 2 : C::WN) + (lane & 3) * 2;
#pragma unroll
    for (int mi = 0; mi < C::MI; mi++)
#pragma unroll
        for (int h = 0; h < 2; h++)
        {
            const int t = tRow + mi * 16 + h * 8;
            if (t >= p.T) continue;
            float2* row = reinterpret_cast<float2*>(part.dst + static_cast<long long>(t) * part.ldd + nRow);
#pragma unroll
            for (int ni = 0; ni < C::NI; ni++)
            {
                if (GATED && (ni & 2) != 0) continue;
                const int col = GATED ? (ni >> 2) * 16 + (ni & 1) * 8 : ni * 8;
                if (nRow + col >= part.N) continue;   // N is a multiple of 32
                float2 v = make_float2(out[mi][ni][2 * h], out[mi][ni][2 * h + 1]);
                if (GATED)
                {
                    const int u = min(ni + 2, C::NI - 1);
                    v.x = v.x / (1.0f + expf(-v.x)) * out[mi][u][2 * h];
                    v.y = v.y / (1.0f + expf(-v.y)) * out[mi][u][2 * h + 1];
                }
                row[col / 2] = v;
            }
        }
#endif
}

// The tokens' codes and heads, a warp a group of 256 values, the groups of token 0 first. A group of zeros gives zero codes and
// scale 0; one holding an infinity or a NaN gives zero codes and that as its scale, so its products are NaN.
static __global__ void quantize_tokens(const float* __restrict__ x, long long ldx, char* __restrict__ a, float2* __restrict__ heads, int T,
                                       int G, int P)
{
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int at = static_cast<int>(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)), t = at / G, g = at % G;
    if (t >= T) return;
    const float4* src = reinterpret_cast<const float4*>(x + t * ldx + g * GROUP) + lane * 2;   // eight values a lane
    const float4 lo = src[0], hi = src[1];
    const float v[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
    uint32_t peak = 0;   // magnitudes order like their bits, an infinity and then NaN above every finite value
#pragma unroll
    for (int i = 0; i < 8; i++) peak = max(peak, __float_as_uint(v[i]) & 0x7FFFFFFFu);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) peak = max(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, o));
    const float m = __uint_as_float(peak);
    const float inv = peak != 0 && peak < 0x7F800000u ? __fdiv_rn(127.0f, m) : 0.0f;
    uint32_t packed[2] = { 0, 0 };
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int c = static_cast<int>(fminf(fmaxf(rintf(inv == 0.0f ? 0.0f : __fmul_rn(v[i], inv)), -127.0f), 127.0f));
        sum += c;
        packed[i >> 2] |= static_cast<uint32_t>(c & 255) << (8 * (i & 3));
    }
    reinterpret_cast<uint2*>(a + (static_cast<long long>(t) * G + g) * GROUP)[lane] = make_uint2(packed[0], packed[1]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (lane != 0) return;
    const float scale = __fdiv_rn(m, 127.0f);
    heads[static_cast<long long>(g) * P + t] = make_float2(scale, __fmul_rn(scale, static_cast<float>(sum)));
}

// ggml's block_q4_K: {half d, dmin; u8 scales[12]; u8 qs[128]}, eight sub-blocks of 32 values, each its own 6-bit scale and min code.
constexpr int Q4K_BYTES = 144;

// A Q4_K matrix (its blocks at `w`, G a row) packed at `out`; a block a unit. A Q4_K block whose eight (scale, min) pairs are not one
// is counted in *mixed: the matrix is then not in groups of 256.
static __global__ void pack_q4k(const char* __restrict__ w, char* __restrict__ out, int G, unsigned int* __restrict__ mixed)
{
    const int u = static_cast<int>(blockIdx.x) / G, g = static_cast<int>(blockIdx.x) % G, r = static_cast<int>(threadIdx.x);
    const char* block = w + (static_cast<long long>(u * UNIT + r) * G + g) * Q4K_BYTES;
    char* unit = out + static_cast<long long>(blockIdx.x) * UNIT_BYTES;
    const uint32_t* h = reinterpret_cast<const uint32_t*>(block);
    const uint32_t c0 = h[1], c1 = h[2], c2 = h[3], scale = c0 & 63u, low = c1 & 63u;
    // The 6-bit codes: scales 0-3 and mins 0-3 in the low bits of bytes 0-7, their high two bits and bytes 8-11 the rest.
    const uint32_t want0 = (scale | (scale >> 4) << 6) * 0x01010101u, want1 = (low | (low >> 4) << 6) * 0x01010101u,
                   want2 = ((scale & 15u) | (low & 15u) << 4) * 0x01010101u;
    if (c0 != want0 || c1 != want1 || c2 != want2) atomicAdd(mixed, 1u);
    reinterpret_cast<uint32_t*>(unit)[r] = h[0];
    reinterpret_cast<uchar2*>(unit + CODES)[r] = make_uchar2(static_cast<unsigned char>(scale), static_cast<unsigned char>(low));
#pragma unroll
    for (int c = 0; c < 8; c++)
        *reinterpret_cast<uint4*>(unit + HEAD + (c >> 2) * HALF + swz64(r, c & 3)) = *reinterpret_cast<const uint4*>(block + 16 + c * 16);
}

} // namespace tsg_int4_groups
