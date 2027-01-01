// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_routed_ffn.h. A batch of routes, ordered by expert and padded to groups of 8 an expert, runs in four launches:
//
//   round_tokens      each route's token, rounded to int8 in blocks of 32 values against the block's peak
//   expert_products   gate and up side by side, and act = silu(gate) * up
//   round_tokens      act, likewise
//   expert_products   down, times the route's weight, into the route's output row
//
// (fold_rows then adds a token's rows.) A tile of expert_products is one expert and up to 8 groups of its routes, 64 tokens;
// a warp of it multiplies 16 of the matrix's rows by them, m16n8k32 int8 steps whose weight operand it decodes into registers.
//
// The 32 values of a step are laid over the operands so that one lookup of the weight formats, 8 values, is one lane's: lane
// (g, t) of a warp (g = lane / 4, t = lane % 4) holds values 8t .. 8t + 7 of rows g and g + 8, and of token g. The product does
// not care which of the step's 32 positions a value has as long as both operands agree.
//
// A block of 256 values at a time, the tile's token codes and its rows' weights are copied to shared memory while the block
// before is multiplied (cp.async, two stages), and the formats' tables stay there: read from device memory step by step, the
// eight warps that a device's registers have room for waited out its latency 160 times a row (IQ1_M's products of 12,288 routes
// 33 ms on a quarter of an RTX PRO 6000, IQ2_XXS's 37).
//
// The step's sums start from the bits of 1.5 * 2^23, so that the integer result read as a float is that number plus the sum,
// and one exact subtraction converts it.
//
// IQ1_M scales 16 values together, half a step. Its weights are d / 8 * s * (8 q + r) with q in {-1, 0, 1}, r = +-1 and an odd s of 1
// to 15: s (8 q + r) is odd, so u = (s (8 q + r) - 1) / 2 is a whole number, from -68 to 67. The step multiplies u, and
// d / 8 * (2 sum(u a) + sum(a)) is the weights' product, in one step of the tensor cores a 32 values; d is the block's, so
// the scaled sums of a are taken a block at a time, when the tokens are rounded.
//
// Products with an IQ1_M matrix (gate's and up's together) take each token in two int8 parts: the value rounded as above, and
// what that leaves, 254 times finer. ggml-cuda rounds the tokens of IQ2_XXS's and IQ2_XS's products once, but multiplies an
// expert's tokens by IQ1_M's weights as halves; one int8 part was 3 to 10 times further from the exact products than that. The
// parts are neighbouring cells of a tile, whose sums are added at its end: a tile then holds 4 groups of tokens.

#include "tsg_routed_ffn.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include "tsg_cuda_device.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>

namespace
{
    constexpr int LANES = 32;
    constexpr int BLOCK = 256;                  // values a weight block (QK_K)
    constexpr int STEP = 32, STEPS = BLOCK / STEP;
    constexpr int GROUP = 8;                    // tokens of one tensor-core step
    constexpr int TILE_GROUPS = 8;
    constexpr int WARP_ROWS = 16, WARPS = 8, TILE_ROWS = WARP_ROWS * WARPS;
    constexpr int ROUND_WARPS = 8;
    constexpr int FOLD_THREADS = 256;
    constexpr int BATCH = 2048;                 // routes, padding included
    constexpr float REST = 254.0f;              // the second part's codes in one of the first's

    // A group of 8 tokens' block: the int8 codes [steps, tokens, 32], each step's scales [steps, tokens], and each token's scaled
    // sum of codes over the block [tokens].
    constexpr int CELL_SCALES = STEPS * GROUP * STEP, CELL_SUMS = CELL_SCALES + STEPS * GROUP * 4, CELL = CELL_SUMS + GROUP * 4;
    static_assert(CELL % 16 == 0, "copied 16 bytes at a time");

    struct Tile { std::int32_t expert, group, groups, pad; };

    // ---- the weights of 8 values of a row, as int8 in two words, from a block in shared memory ----------------------------------
    // table: the format's lookup, TABLE words. ROW: a row's block there, with the 16-byte pieces of device memory it lies in. d: the block's factor; rate(half): the
    // step's own factor of it, a small whole number (1 where the weights hold it already).

    // The signs of 4 values (bit i: value i is negative) on a word of nonzero magnitudes below 128: -v = ~v + 1 borrows nothing.
    __device__ __forceinline__ std::uint32_t signed4(std::uint32_t magnitudes, std::uint32_t signs)
    {
        const std::uint32_t ones = ((signs & 0xFu) * 0x00204081u) & 0x01010101u;
        return (magnitudes ^ (ones * 0xFFu)) + ones;
    }

    __device__ __forceinline__ std::uint32_t signs8(std::uint32_t seven) { return seven | ((__popc(seven) & 1u) << 7); }

    struct WeightsIq1M
    {
        static constexpr int BYTES = 56, ROW = 64, TABLE = 2048;
        static constexpr bool HALVES = false, RATES = false, SUMS = true;
        static constexpr int PARTS = 2;
        const unsigned char* at;
        uint2 scales;
        float d;

        __device__ __forceinline__ static std::uint32_t table(int i) { return iq1s_grid_gpu[i]; }

        __device__ __forceinline__ void open(const char* block)
        {
            at = reinterpret_cast<const unsigned char*>(block);
            scales = *reinterpret_cast<const uint2*>(block + 48);
            const std::uint32_t half = ((scales.x >> 12) & 0xFu) | ((scales.x >> 24) & 0xF0u) | ((scales.y >> 4) & 0xF00u)
                | ((scales.y >> 16) & 0xF000u);
            d = __half2float(__ushort_as_half(static_cast<unsigned short>(half))) * 0.125f;
        }

        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t bits = static_cast<std::uint32_t>(at[32 + 2 * s + (t >> 1)]) >> (4 * (t & 1));
            const std::uint32_t sc = ((s >> 2 ? scales.y : scales.x) >> (16 * ((s >> 1) & 1) + 6 * (s & 1) + 3 * (t >> 1))) & 7u;
            const std::uint32_t grid = grids[at[4 * s + t] | ((bits & 7u) << 8)];
            // u + 128 = 4 (2 sc + 1) q' + (128 + the value of q' = 0), q' = q + 1 of 0 to 2: 60 to 195, no byte carries.
            const std::uint32_t times = 8 * sc + 4;
            const std::uint32_t base = (124 - 8 * sc + ((bits & 8u) ? ~sc : sc)) * 0x01010101u;
            a = ((grid & 0x0F0F0F0Fu) * times + base) ^ 0x80808080u;
            b = (((grid >> 4) & 0x0F0F0F0Fu) * times + base) ^ 0x80808080u;
        }

        __device__ __forceinline__ float rate(int) const { return 1.0f; }
    };

    struct WeightsIq2Xxs
    {
        static constexpr int BYTES = 66, ROW = 96, TABLE = 512;
        static constexpr bool HALVES = false, RATES = true, SUMS = false;
        static constexpr int PARTS = 1;
        const unsigned char* at;
        float d, of_step;

        __device__ __forceinline__ static std::uint32_t table(int i) { return reinterpret_cast<const std::uint32_t*>(iq2xxs_grid)[i]; }

        __device__ __forceinline__ void open(const char* block)
        {
            at = reinterpret_cast<const unsigned char*>(block) + 2;
            d = __half2float(*reinterpret_cast<const half*>(block)) * 0.125f;
        }

        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const auto* half = reinterpret_cast<const unsigned short*>(at + 8 * s + 4);
            const std::uint32_t rest = half[0] | (static_cast<std::uint32_t>(half[1]) << 16);
            const std::uint32_t signs = signs8((rest >> (7 * t)) & 0x7Fu);
            const uint2 grid = reinterpret_cast<const uint2*>(grids)[at[8 * s + t]];
            a = signed4(grid.x, signs);
            b = signed4(grid.y, signs >> 4);
            of_step = static_cast<float>((rest >> 27) | 1u);
        }

        __device__ __forceinline__ float rate(int) const { return of_step; }
    };

    // A scale for each half of a step: the two halves are multiplied apart, the other's lanes zero.
    struct WeightsIq2Xs
    {
        static constexpr int BYTES = 74, ROW = 96, TABLE = 1024;
        static constexpr bool HALVES = true, RATES = true, SUMS = false;
        static constexpr int PARTS = 1;
        const unsigned char* at;
        float d;
        std::uint32_t of_step;

        __device__ __forceinline__ static std::uint32_t table(int i) { return reinterpret_cast<const std::uint32_t*>(iq2xs_grid)[i]; }

        __device__ __forceinline__ void open(const char* block)
        {
            at = reinterpret_cast<const unsigned char*>(block) + 2;
            d = __half2float(*reinterpret_cast<const half*>(block)) * 0.125f;
        }

        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t word = reinterpret_cast<const unsigned short*>(at)[4 * s + t];
            const std::uint32_t signs = signs8(word >> 9);
            const uint2 grid = reinterpret_cast<const uint2*>(grids)[word & 0x1FFu];
            a = signed4(grid.x, signs);
            b = signed4(grid.y, signs >> 4);
            of_step = at[BLOCK / 4 + s];
        }

        __device__ __forceinline__ float rate(int half) const { return static_cast<float>(2 * ((of_step >> (4 * half)) & 0xFu) + 1); }
    };

    // down has no second matrix.
    struct NoWeights { static constexpr int BYTES = 0, ROW = 0, TABLE = 0, PARTS = 1; };

    // The int8 parts of a token in the products of A and B.
    template <class A, class B>
    constexpr int parts_of = A::PARTS > B::PARTS ? A::PARTS : B::PARTS;

    // ---- the products ----------------------------------------------------------------------------------------------------

    constexpr int kFloatBias = 0x4B400000;      // the bits of 12,582,912: an integer below 2^22 in magnitude added to them reads as the float sum
    constexpr float kFloatBiasValue = 12582912.0f;

    __device__ __forceinline__ void mma_s8(int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, uint2 b, int from)
    {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                     : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(from));
    }

    __device__ __forceinline__ std::uint32_t shared_address(const void* p) { return static_cast<std::uint32_t>(__cvta_generic_to_shared(p)); }

    __device__ __forceinline__ void copy16(void* to, const void* from)
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(shared_address(to)), "l"(from));
    }

    // One matrix's part of a tile: its rows' blocks in a stage, each as far into its ROW bytes as it is into 16 of device memory.
    template <class W>
    struct Matrix
    {
        const char* expert;
        int blocks;

        __device__ __forceinline__ std::size_t offset(int row, int block) const
        {
            return (static_cast<std::size_t>(row) * blocks + block) * W::BYTES;
        }

        // Row `row`'s block to `to`, by one lane: the 16-byte pieces it lies in (4 bytes at a time, IQ2_XXS's blocks took a
        // fifth of its products' time). An expert's bytes are whole pieces: nothing past them is read.
        __device__ __forceinline__ void copy(char* to, int row, int block) const
        {
            const std::size_t at = offset(row, block);
            const char* from = expert + (at & ~static_cast<std::size_t>(15));
            const int pieces = static_cast<int>((at & 15) + W::BYTES + 15) / 16;
#pragma unroll
            for (int i = 0; i < W::ROW / 16; ++i)
                if (i < pieces) copy16(to + i * 16, from + i * 16);
        }

        __device__ __forceinline__ const char* in(const char* rows, int in_tile, int row, int block) const
        {
            return rows + in_tile * W::ROW + (offset(row, block) & 15);
        }
    };

    struct Products
    {
        const char* w[2];           // gate and up, or down
        std::size_t stride[2];
        const Tile* tiles;
        const char* cells;          // [groups, parts, K / 256, CELL]
        const std::int32_t* to;     // down: a route's output row, negative for padding
        const float* weights;       // down: its weight
        float* out;                 // gate and up: act [routes, M]; down: the output rows [.., M]
        int K, M;
        float gate_most, up_most;
    };

    // Shared memory: two stages of a tile's cells and its rows' blocks, then the tables.
    template <class A, class B>
    struct Shared
    {
        static constexpr int STAGE = TILE_GROUPS * CELL + (TILE_ROWS * (A::ROW + B::ROW) + 15) / 16 * 16;
        static constexpr int ALL = 2 * STAGE + 4 * (A::TABLE + B::TABLE);
    };

    // Rows g and g + 8 of a warp's 16, one matrix: a block's sums of them and the tokens of N cells (groups times their parts).
    template <class W, int N>
    struct Pair
    {
        W first, second;
        const std::uint32_t* grids;
        float sums[N][4];

        __device__ __forceinline__ void open(const char* a, const char* b, const std::uint32_t* table)
        {
            first.open(a);
            second.open(b);
            grids = table;
#pragma unroll
            for (int n = 0; n < N; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) sums[n][e] = 0.0f;
        }

        __device__ __forceinline__ void step(int s, int t, const uint2 (&codes)[N], const float2 (&scales)[N])
        {
            std::uint32_t a0, a1, a2, a3;
            first.step(grids, s, t, a0, a2);
            second.step(grids, s, t, a1, a3);
            const float f = first.rate(0), l = second.rate(0);
            if constexpr (W::HALVES)
            {
                const float f1 = first.rate(1), l1 = second.rate(1);
                const std::uint32_t low = t < 2 ? 0xFFFFFFFFu : 0u, high = ~low;
#pragma unroll
                for (int n = 0; n < N; ++n)
                {
                    int c[4], h[4];
                    mma_s8(c, a0 & low, a1 & low, a2 & low, a3 & low, codes[n], kFloatBias);
                    mma_s8(h, a0 & high, a1 & high, a2 & high, a3 & high, codes[n], kFloatBias);
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        // Whole numbers below 2^24: exact.
                        const float v = __fmaf_rn(__int_as_float(c[e]) - kFloatBiasValue, e < 2 ? f : l,
                            __fmul_rn(__int_as_float(h[e]) - kFloatBiasValue, e < 2 ? f1 : l1));
                        sums[n][e] = __fmaf_rn(v, e & 1 ? scales[n].y : scales[n].x, sums[n][e]);
                    }
                }
            }
            else
            {
#pragma unroll
                for (int n = 0; n < N; ++n)
                {
                    int c[4];
                    mma_s8(c, a0, a1, a2, a3, codes[n], kFloatBias);
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        float v = __int_as_float(c[e]) - kFloatBiasValue;
                        if constexpr (W::RATES) v = __fmul_rn(v, e < 2 ? f : l);
                        sums[n][e] = __fmaf_rn(v, e & 1 ? scales[n].y : scales[n].x, sums[n][e]);
                    }
                }
            }
        }

        // Adds the block to y. of_codes: the tokens' scaled sums of codes.
        __device__ __forceinline__ void close(const float2 (&of_codes)[N], float (&y)[N][4]) const
        {
#pragma unroll
            for (int n = 0; n < N; ++n)
            {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    float v = sums[n][e];
                    if constexpr (W::SUMS) v = __fmaf_rn(2.0f, v, e & 1 ? of_codes[n].y : of_codes[n].x);
                    y[n][e] = __fmaf_rn(v, e < 2 ? first.d : second.d, y[n][e]);
                }
            }
        }
    };

    // A tile, computed as N cells (at least the ones it has: a branch around each one's work kept their loads and products from
    // overlapping).
    template <class A, class B, int N>
    __device__ __forceinline__ void tile_products(const Products& p, const Tile tile, char* shared)
    {
        constexpr bool GATED = !std::is_same<B, NoWeights>::value;
        constexpr int PARTS = parts_of<A, B>;
        const int thread = static_cast<int>(threadIdx.x), lane = thread & 31, g = lane >> 2, t = lane & 3;
        const int row0 = static_cast<int>(blockIdx.x) * TILE_ROWS, mine = (thread >> 5) * WARP_ROWS + g;
        const int blocks = p.K / BLOCK, held = tile.groups * PARTS;
        const Matrix<A> first{ p.w[0] + tile.expert * p.stride[0], blocks };
        const Matrix<B> second{ GATED ? p.w[1] + tile.expert * p.stride[1] : nullptr, blocks };

        auto* tables = reinterpret_cast<std::uint32_t*>(shared + 2 * Shared<A, B>::STAGE);
        for (int i = thread; i < A::TABLE; i += WARPS * LANES) tables[i] = A::table(i);
        if constexpr (GATED)
            for (int i = thread; i < B::TABLE; i += WARPS * LANES) tables[A::TABLE + i] = B::table(i);

        const char* cells = p.cells + static_cast<std::size_t>(tile.group) * PARTS * blocks * CELL;
        auto copy_block = [&](int b) {
            char* stage = shared + (b & 1) * Shared<A, B>::STAGE;
            for (int i = thread; i < held * (CELL / 16); i += WARPS * LANES)
            {
                const int n = i / (CELL / 16), at = i % (CELL / 16) * 16;
                copy16(stage + n * CELL + at, cells + (static_cast<std::size_t>(n) * blocks + b) * CELL + at);
            }
            char* rows = stage + TILE_GROUPS * CELL;
            if (thread < TILE_ROWS) first.copy(rows + thread * A::ROW, row0 + thread, b);
            else if constexpr (GATED) second.copy(rows + TILE_ROWS * A::ROW + (thread - TILE_ROWS) * B::ROW, row0 + thread - TILE_ROWS, b);
            asm volatile("cp.async.commit_group;\n" ::);
        };

        float y[N][4], z[N][4];
#pragma unroll
        for (int n = 0; n < N; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) y[n][e] = z[n][e] = 0.0f;

        copy_block(0);
        for (int b = 0; b < blocks; ++b)
        {
            if (b + 1 < blocks)
            {
                copy_block(b + 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            }
            else asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();

            const char* stage = shared + (b & 1) * Shared<A, B>::STAGE;
            const char* rows = stage + TILE_GROUPS * CELL;
            Pair<A, N> of_first;
            of_first.open(first.in(rows, mine, row0 + mine, b), first.in(rows, mine + 8, row0 + mine + 8, b), tables);
            typename std::conditional<GATED, Pair<B, N>, char>::type of_second;
            if constexpr (GATED)
            {
                const char* more = rows + TILE_ROWS * A::ROW;
                of_second.open(second.in(more, mine, row0 + mine, b), second.in(more, mine + 8, row0 + mine + 8, b), tables + A::TABLE);
            }
#pragma unroll
            for (int s = 0; s < STEPS; ++s)
            {
                uint2 codes[N];
                float2 scales[N];
#pragma unroll
                for (int n = 0; n < N; ++n)
                {
                    const char* cell = stage + n * CELL;
                    codes[n] = *reinterpret_cast<const uint2*>(cell + (s * GROUP + g) * STEP + t * 8);
                    scales[n] = *reinterpret_cast<const float2*>(cell + CELL_SCALES + (s * GROUP + 2 * t) * 4);
                }
                of_first.step(s, t, codes, scales);
                if constexpr (GATED) of_second.step(s, t, codes, scales);
            }
            float2 of_codes[N];
#pragma unroll
            for (int n = 0; n < N; ++n)
            {
                of_codes[n] = *reinterpret_cast<const float2*>(stage + n * CELL + CELL_SUMS + 8 * t);
            }
            of_first.close(of_codes, y);
            if constexpr (GATED) of_second.close(of_codes, z);
            __syncthreads();   // the stage takes the block after next
        }

        // (The braces are needed: where nvcc reads a template only at its instantiation, as on Windows, a branch that is not taken, has no braces
        // and ends in one takes the next statement with it.)
        if constexpr (PARTS == 2)
        {
#pragma unroll
            for (int n = 0; n < N / 2; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    y[n][e] = y[2 * n][e] + y[2 * n + 1][e];
                    if constexpr (GATED) z[n][e] = z[2 * n][e] + z[2 * n + 1][e];
                }
        }
        const int row = row0 + mine;
#pragma unroll
        for (int n = 0; n < N / PARTS; ++n)
        {
            if (n >= tile.groups) break;
#pragma unroll
            for (int e = 0; e < 2; ++e)
            {
                const int route = (tile.group + n) * GROUP + 2 * t + e;
                if constexpr (GATED)
                {
                    float* out = p.out + static_cast<std::size_t>(route) * p.M + row;
                    auto act = [&](float gate, float up) {
                        return ggml_cuda_op_silu_single(fminf(gate, p.gate_most)) * fmaxf(fminf(up, p.up_most), -p.up_most);
                    };
                    out[0] = act(y[n][e], z[n][e]);
                    out[8] = act(y[n][2 + e], z[n][2 + e]);
                }
                else
                {
                    const int to = p.to[route];
                    if (to < 0) continue;
                    const float weight = p.weights[route];
                    float* out = p.out + static_cast<std::size_t>(to) * p.M + row;
                    out[0] = y[n][e] * weight;
                    out[8] = y[n][2 + e] * weight;
                }
            }
        }
    }

    template <class A, class B>
    __global__ void __launch_bounds__(WARPS * LANES, 1) expert_products(const Products p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        __trap();   // the asynchronous copies are sm_80's; cuda_routed_ffn_takes refuses the older devices
#else
        extern __shared__ __align__(16) char shared[];
        const Tile tile = p.tiles[blockIdx.y];
        const int held = tile.groups * parts_of<A, B>;
        if (held > 6) tile_products<A, B, 8>(p, tile, shared);
        else if (held > 4) tile_products<A, B, 6>(p, tile, shared);
        else if (held > 2) tile_products<A, B, 4>(p, tile, shared);
        else if (held > 1) tile_products<A, B, 2>(p, tile, shared);
        else if constexpr (parts_of<A, B> == 1) tile_products<A, B, 1>(p, tile, shared);
#endif
    }

    // ---- the tokens' int8 blocks, and the sums of a token's routes ---------------------------------------------------------------

    // Row from[route] of x (the route's own row without `from`; padding is zeros) in blocks of 32 values: a warp a cell. The second
    // of two parts holds what the first one's rounding left.
    __global__ void round_tokens(const float* x, const std::int32_t* from, char* cells, int K, int groups, int parts)
    {
        const int blocks = K / BLOCK;
        const int unit = static_cast<int>(blockIdx.x) * ROUND_WARPS + static_cast<int>(threadIdx.x >> 5);
        if (unit >= groups * parts * blocks) return;
        const int lane = static_cast<int>(threadIdx.x) & 31, g = lane >> 2, t = lane & 3;
        const int route = unit / blocks / parts * GROUP + g;
        const bool rest = unit / blocks % parts != 0;
        const int row = from != nullptr ? from[route] : route;
        const float4* at = reinterpret_cast<const float4*>(x + static_cast<std::size_t>(row < 0 ? 0 : row) * K + unit % blocks * BLOCK + t * 8);
        char* cell = cells + static_cast<std::size_t>(unit) * CELL;
        float scaled = 0.0f;
#pragma unroll
        for (int s = 0; s < STEPS; ++s)
        {
            float4 v[2] = { make_float4(0, 0, 0, 0), make_float4(0, 0, 0, 0) };
            if (row >= 0)
            {
                v[0] = at[s * (STEP / 4)];
                v[1] = at[s * (STEP / 4) + 1];
            }
            float peak = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
            peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
            peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
            const float per = peak > 1e-30f ? 127.0f / peak : 0.0f;   // (127 / a subnormal peak is infinite)
            std::uint32_t words[2];
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                // The remainder is exact (one rounding of a small difference), at most a half: 127 of its 254ths.
                auto code = [&](float value) {
                    const float first = rintf(value * per);
                    return static_cast<int>(rest ? rintf(__fmaf_rn(value, per, -first) * REST) : first);
                };
                const int q[4] = { code(v[i].x), code(v[i].y), code(v[i].z), code(v[i].w) };
                words[i] = (q[0] & 0xFF) | ((q[1] & 0xFF) << 8) | ((q[2] & 0xFF) << 16) | (static_cast<std::uint32_t>(q[3]) << 24);
                sum += q[0] + q[1] + q[2] + q[3];
            }
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            const float scale = peak / (rest ? 127.0f * REST : 127.0f);
            scaled = __fmaf_rn(static_cast<float>(sum), scale, scaled);
            *reinterpret_cast<uint2*>(cell + (s * GROUP + g) * STEP + t * 8) = make_uint2(words[0], words[1]);
            if (t == 0) reinterpret_cast<float*>(cell + CELL_SCALES)[s * GROUP + g] = scale;
        }
        if (t == 0) reinterpret_cast<float*>(cell + CELL_SUMS)[g] = scaled;
    }

    // out[token] += the rows at[begin .. end) of `rows`, in order (from zero without `add`). spans: (token, begin, end).
    __global__ void fold_rows(const float4* rows, const std::int32_t* at, const int3* spans, float4* out, int width, bool add)
    {
        const int c = static_cast<int>(blockIdx.y) * FOLD_THREADS + static_cast<int>(threadIdx.x);
        if (c >= width) return;
        const int3 span = spans[blockIdx.x];
        float4& to = out[static_cast<std::size_t>(span.x) * width + c];
        float4 sum = add ? to : make_float4(0, 0, 0, 0);
        for (int i = span.y; i < span.z; ++i)
        {
            const float4 v = rows[static_cast<std::size_t>(at[i]) * width + c];
            sum = make_float4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w);
        }
        to = sum;
    }

    // ---- the host's side -------------------------------------------------------------------------------------------------

    cudaStream_t stream_of(ggml_backend* backend)
    {
        auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
        CUDA_CHECK(tsg_cuda_set_device(context->device));
        return context->stream(context->device, 0);
    }

    // Page-locked memory for the plans of queued batches: cudaMemcpyAsync from pageable memory may wait for the stream
    // (CUDA Runtime API, "API synchronization behavior"), and a queued copy's source must not be written again. A slot is taken
    // again once the device has passed the copy that read it.
    struct PlanRing
    {
        static constexpr int SLOTS = 8;
        std::mutex mutex;
        char* host[SLOTS] = {};
        std::size_t bytes[SLOTS] = {};
        cudaEvent_t copied[SLOTS] = {};
        int next = 0;

        // Queues a copy of `n` bytes to `to`, which `fill` writes to page-locked memory.
        template <class Fill>
        void copy(void* to, std::size_t n, cudaStream_t stream, Fill fill)
        {
            if (n == 0) return;
            std::lock_guard<std::mutex> lock(mutex);
            const int slot = next;
            next = (next + 1) % SLOTS;
            if (copied[slot] == nullptr) CUDA_CHECK(cudaEventCreateWithFlags(&copied[slot], cudaEventDisableTiming));
            else CUDA_CHECK(cudaEventSynchronize(copied[slot]));
            if (bytes[slot] < n)
            {
                if (host[slot] != nullptr) CUDA_CHECK(cudaFreeHost(host[slot]));
                bytes[slot] = (n + 0xFFFF) / 0x10000 * 0x10000;
                CUDA_CHECK(cudaMallocHost(&host[slot], bytes[slot]));
            }
            fill(host[slot]);
            CUDA_CHECK(cudaMemcpyAsync(to, host[slot], n, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(copied[slot], stream));
        }
    };

    PlanRing& ring_of(ggml_backend* backend)
    {
        static PlanRing rings[GGML_CUDA_MAX_DEVICES];
        return rings[static_cast<ggml_backend_cuda_context*>(backend->context)->device];
    }

    constexpr std::size_t aligned(std::size_t n) { return (n + 255) / 256 * 256; }

    // Where a batch's parts lie in the work memory.
    struct Work
    {
        std::size_t cells_x, act, cells_act, plan, rows, end;

        Work(int hidden, int n_ff, bool sums)
        {
            constexpr std::size_t N = BATCH;
            std::size_t at = 0;
            auto take = [&](std::size_t n) { const std::size_t here = at; at += aligned(n); return here; };
            cells_x = take(N / GROUP * 2 * (hidden / BLOCK) * CELL);   // two parts at most
            act = take(N * n_ff * sizeof(float));
            cells_act = take(N / GROUP * 2 * (n_ff / BLOCK) * CELL);
            // from, to, weights; a tile a group at most, of 8 groups and of 4; a span and a place a route.
            plan = take(N * 3 * sizeof(std::int32_t) + N / GROUP * 2 * sizeof(Tile) + N * (sizeof(int3) + sizeof(std::int32_t)) + 1024);
            rows = take(sums ? N * hidden * sizeof(float) : 0);
            end = at;
        }
    };

    bool type_taken(int type) { return type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS; }
    int parts_of_type(int type) { return type == GGML_TYPE_IQ1_M ? WeightsIq1M::PARTS : 1; }

    template <class A, class B>
    void launch_products(const Products& p, int tiles, cudaStream_t stream)
    {
        constexpr int shared = Shared<A, B>::ALL;
        static_assert(shared <= 99 * 1024, "sm_86's and sm_89's shared memory");
        CUDA_CHECK(cudaFuncSetAttribute(expert_products<A, B>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
        expert_products<A, B><<<dim3(static_cast<unsigned>(p.M / TILE_ROWS), static_cast<unsigned>(tiles)), WARPS * LANES, shared, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    }

    template <class A>
    void launch_gated(const Products& p, int up, int tiles, cudaStream_t stream)
    {
        switch (up)
        {
            case GGML_TYPE_IQ1_M:   launch_products<A, WeightsIq1M>(p, tiles, stream); break;
            case GGML_TYPE_IQ2_XXS: launch_products<A, WeightsIq2Xxs>(p, tiles, stream); break;
            case GGML_TYPE_IQ2_XS:  launch_products<A, WeightsIq2Xs>(p, tiles, stream); break;
            default: GGML_ABORT("routed experts: no kernel for this type");
        }
    }

    void round_batch(const float* x, const std::int32_t* from, char* cells, int K, int groups, int parts, cudaStream_t stream)
    {
        const int units = groups * parts * (K / BLOCK);
        round_tokens<<<static_cast<unsigned>((units + ROUND_WARPS - 1) / ROUND_WARPS), ROUND_WARPS * LANES, 0, stream>>>(x, from, cells, K, groups, parts);
        CUDA_CHECK(cudaGetLastError());
    }

    void fold(const float* rows, int hidden, const std::int32_t* at, const int3* spans, int count, float* out, bool add, cudaStream_t stream)
    {
        const int width = hidden / 4;
        // (A grid's y is at most 65,535, its x 2^31 - 1.)
        fold_rows<<<dim3(static_cast<unsigned>(count), static_cast<unsigned>((width + FOLD_THREADS - 1) / FOLD_THREADS)), FOLD_THREADS, 0, stream>>>(
            reinterpret_cast<const float4*>(rows), at, spans, reinterpret_cast<float4*>(out), width, add);
        CUDA_CHECK(cudaGetLastError());
    }

    // The routes in batches. `sums`: their sums into `out`; else each one's output into row `to` of `out`.
    void run(ggml_backend* backend, const tsg::RoutedFfnStacks& s, const float* x, const std::vector<tsg::RoutedFfnRoute>& routes, float* out, bool sums,
        void* work)
    {
        const cudaStream_t stream = stream_of(backend);
        PlanRing& ring = ring_of(backend);
        const Work at(s.hidden, s.n_ff, sums);
        auto* base = static_cast<char*>(work);

        // Ordered by expert, as they came within one.
        static thread_local std::vector<int> order;
        order.resize(routes.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return routes[static_cast<std::size_t>(a)].expert < routes[static_cast<std::size_t>(b)].expert;
        });

        static thread_local std::vector<std::int32_t> from, to, places;
        static thread_local std::vector<float> weights;
        static thread_local std::vector<Tile> tiles, halves;   // of up to 8 groups; those in up to 4
        const int parts_x = std::max(parts_of_type(s.type[0]), parts_of_type(s.type[1])), parts_act = parts_of_type(s.type[2]);
        static thread_local std::vector<int3> spans;
        static thread_local std::vector<std::pair<std::int32_t, std::int32_t>> by_token;   // (token, its route here)
        std::size_t next = 0;
        while (next < order.size())
        {
            from.clear();
            to.clear();
            weights.clear();
            tiles.clear();
            by_token.clear();
            while (next < order.size() && from.size() < BATCH)
            {
                const std::int32_t expert = routes[static_cast<std::size_t>(order[next])].expert;
                const int group = static_cast<int>(from.size()) / GROUP;
                int held = 0;
                const int most = std::min(TILE_GROUPS * GROUP, BATCH - static_cast<int>(from.size()));
                for (; held < most && next < order.size(); ++held, ++next)
                {
                    const tsg::RoutedFfnRoute& r = routes[static_cast<std::size_t>(order[next])];
                    if (r.expert != expert) break;
                    const auto place = static_cast<std::int32_t>(from.size());
                    from.push_back(r.row);
                    to.push_back(sums ? place : r.to);
                    weights.push_back(r.weight);
                    if (sums) by_token.emplace_back(r.row, place);
                }
                while (from.size() % GROUP != 0)
                {
                    from.push_back(-1);
                    to.push_back(-1);
                    weights.push_back(0.0f);
                }
                tiles.push_back({ expert, group, static_cast<int>(from.size()) / GROUP - group, 0 });
            }
            halves.clear();
            for (const Tile& tile : tiles)
                for (int g = 0; g < tile.groups; g += TILE_GROUPS / 2)
                    halves.push_back({ tile.expert, tile.group + g, std::min(TILE_GROUPS / 2, tile.groups - g), 0 });
            spans.clear();
            places.clear();
            if (sums)
            {
                // A token's routes in the experts' order (a stable sort: the places ascend with the expert).
                std::sort(by_token.begin(), by_token.end());
                for (const auto& [token, place] : by_token)
                {
                    const int here = static_cast<int>(places.size());
                    if (spans.empty() || spans.back().x != token) spans.push_back(make_int3(token, here, here));
                    places.push_back(place);
                    spans.back().z = here + 1;
                }
            }

            const std::size_t n = from.size(), four = sizeof(std::int32_t);
            const std::size_t at_to = n * four, at_weights = 2 * n * four, at_tiles = (3 * n * four + 15) / 16 * 16;
            const std::size_t at_halves = at_tiles + tiles.size() * sizeof(Tile), at_spans = at_halves + halves.size() * sizeof(Tile);
            const std::size_t at_places = at_spans + spans.size() * sizeof(int3);
            char* plan = base + at.plan;
            ring.copy(plan, at_places + places.size() * four, stream, [&](char* host) {
                std::memcpy(host, from.data(), n * four);
                std::memcpy(host + at_to, to.data(), n * four);
                std::memcpy(host + at_weights, weights.data(), n * four);
                std::memcpy(host + at_tiles, tiles.data(), tiles.size() * sizeof(Tile));
                std::memcpy(host + at_halves, halves.data(), halves.size() * sizeof(Tile));
                if (!spans.empty()) std::memcpy(host + at_spans, spans.data(), spans.size() * sizeof(int3));
                if (!places.empty()) std::memcpy(host + at_places, places.data(), places.size() * four);
            });

            const int groups = static_cast<int>(n) / GROUP;
            Products p{};
            int count = 0;
            auto tiles_for = [&](int parts) {
                p.tiles = reinterpret_cast<const Tile*>(plan + (parts == 1 ? at_tiles : at_halves));
                count = static_cast<int>(parts == 1 ? tiles.size() : halves.size());
            };
            round_batch(x, reinterpret_cast<const std::int32_t*>(plan), base + at.cells_x, s.hidden, groups, parts_x, stream);
            tiles_for(parts_x);
            p.w[0] = static_cast<const char*>(s.w[0]);
            p.w[1] = static_cast<const char*>(s.w[1]);
            p.stride[0] = s.stride[0];
            p.stride[1] = s.stride[1];
            p.cells = base + at.cells_x;
            p.out = reinterpret_cast<float*>(base + at.act);
            p.K = s.hidden;
            p.M = s.n_ff;
            p.gate_most = p.up_most = s.limit > 0.0f ? s.limit : INFINITY;
            switch (s.type[0])
            {
                case GGML_TYPE_IQ1_M:   launch_gated<WeightsIq1M>(p, s.type[1], count, stream); break;
                case GGML_TYPE_IQ2_XXS: launch_gated<WeightsIq2Xxs>(p, s.type[1], count, stream); break;
                case GGML_TYPE_IQ2_XS:  launch_gated<WeightsIq2Xs>(p, s.type[1], count, stream); break;
                default: GGML_ABORT("routed experts: no kernel for this type");
            }
            round_batch(p.out, nullptr, base + at.cells_act, s.n_ff, groups, parts_act, stream);
            tiles_for(parts_act);
            p.w[0] = static_cast<const char*>(s.w[2]);
            p.stride[0] = s.stride[2];
            p.cells = base + at.cells_act;
            p.to = reinterpret_cast<const std::int32_t*>(plan + at_to);
            p.weights = reinterpret_cast<const float*>(plan + at_weights);
            p.out = sums ? reinterpret_cast<float*>(base + at.rows) : out;
            p.K = s.n_ff;
            p.M = s.hidden;
            switch (s.type[2])
            {
                case GGML_TYPE_IQ1_M:   launch_products<WeightsIq1M, NoWeights>(p, count, stream); break;
                case GGML_TYPE_IQ2_XXS: launch_products<WeightsIq2Xxs, NoWeights>(p, count, stream); break;
                case GGML_TYPE_IQ2_XS:  launch_products<WeightsIq2Xs, NoWeights>(p, count, stream); break;
                default: GGML_ABORT("routed experts: no kernel for this type");
            }
            if (sums)
                fold(p.out, s.hidden, reinterpret_cast<const std::int32_t*>(plan + at_places), reinterpret_cast<const int3*>(plan + at_spans),
                    static_cast<int>(spans.size()), out, /*add=*/true, stream);
        }
    }
}

namespace tsg
{
    bool cuda_routed_ffn_takes(ggml_backend* backend, const int type[3], int hidden, int n_ff)
    {
        if (backend == nullptr || !ggml_backend_is_cuda(backend)) return false;
        for (int part = 0; part < 3; ++part)
            if (!type_taken(type[part])) return false;
        // (Whole tiles of rows, too, and experts of whole 16-byte pieces: 256 rows of any of the formats' blocks.)
        if (hidden <= 0 || n_ff <= 0 || hidden % BLOCK != 0 || n_ff % BLOCK != 0) return false;
        const int cc = ggml_cuda_info().devices[static_cast<ggml_backend_cuda_context*>(backend->context)->device].cc;
        return cc >= GGML_CUDA_CC_AMPERE;
    }

    std::size_t cuda_routed_ffn_work_bytes(int hidden, int n_ff, bool sums) { return Work(hidden, n_ff, sums).end; }

    void cuda_routed_ffn_rows(ggml_backend* backend, const RoutedFfnStacks& stacks, const float* x, const std::vector<RoutedFfnRoute>& routes,
        float* rows, void* work)
    {
        run(backend, stacks, x, routes, rows, /*sums=*/false, work);
    }

    void cuda_routed_ffn_sums(ggml_backend* backend, const RoutedFfnStacks& stacks, const float* x, const std::vector<RoutedFfnRoute>& routes,
        float* out, int tokens, void* work)
    {
        CUDA_CHECK(cudaMemsetAsync(out, 0, static_cast<std::size_t>(tokens) * stacks.hidden * sizeof(float), stream_of(backend)));
        run(backend, stacks, x, routes, out, /*sums=*/true, work);
    }

    std::size_t cuda_routed_ffn_fold_bytes(int depth, int tokens)
    {
        return aligned(static_cast<std::size_t>(tokens) * (sizeof(int3) + static_cast<std::size_t>(depth) * sizeof(std::int32_t)));
    }

    void cuda_routed_ffn_fold(ggml_backend* backend, const float* rows, int hidden, const std::int32_t* rows_of, int depth, int tokens,
        float* out, bool add, void* work)
    {
        const cudaStream_t stream = stream_of(backend);
        static thread_local std::vector<int3> spans;
        static thread_local std::vector<std::int32_t> places;
        spans.clear();
        places.clear();
        for (int token = 0; token < tokens; ++token)
        {
            const int begin = static_cast<int>(places.size());
            for (int k = 0; k < depth; ++k)
            {
                const std::int32_t row = rows_of[static_cast<std::size_t>(k) * tokens + token];
                if (row < 0) break;
                places.push_back(row);
            }
            const int end = static_cast<int>(places.size());
            if (end > begin || !add) spans.push_back(make_int3(token, begin, end));
        }
        if (spans.empty()) return;
        const std::size_t head = spans.size() * sizeof(int3), bytes = head + places.size() * sizeof(std::int32_t);
        auto* plan = static_cast<char*>(work);
        ring_of(backend).copy(plan, bytes, stream, [&](char* host) {
            std::memcpy(host, spans.data(), head);
            if (!places.empty()) std::memcpy(host + head, places.data(), places.size() * sizeof(std::int32_t));
        });
        fold(rows, hidden, reinterpret_cast<const std::int32_t*>(plan + head), reinterpret_cast<const int3*>(plan),
            static_cast<int>(spans.size()), out, add, stream);
    }
}
