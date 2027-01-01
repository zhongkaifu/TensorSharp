// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_routed_experts.h. Tokens are rounded to int8 in blocks of 32 values, 127 steps of the block's peak: the rule of ggml-cuda's quantized products.
// Sums are whole numbers over 32 values and floats, in order, from there on. The up products end in the activation and its rounding, so that no
// activation is written to memory as a float. A token's numbers depend neither on the tokens beside it nor on how many there are, but for the last
// bits of a prompt's sums, which are of whole rows where a step's are of parts.
//
// A step (route_step; up to 8 rows): each route by itself. What it costs is reading its matrices, 14 MB a row of Mistral 5's at two bits: a block, one
// for each processor of the device, streams its rows' weights through a small ring in shared memory, 16 bytes a copy, and a lane multiplies a row at a time.
// It computes 512 or 1,024 of the inner activations and multiplies the same ones by the down matrix's rows, all in one launch.
//
// A prompt (prompt_products): the routes are grouped by expert on the device (plan_routes), 8 tokens a group; a block takes up to 8 groups of an expert
// and 256 or 128 of its rows, a block of 256 values at a time, the next one's weights and tokens on their way while it multiplies. The products are m16n8k32
// steps of the int8 tensor cores: 16 rows by 8 tokens over 32 values, which are laid over the operands so that one lookup of the weight
// formats, 8 values, is one lane's: lane (g, t) of a warp (g = lane / 4, t = lane % 4) holds values 8t .. 8t + 7 of rows g and g + 8, and of token g. The
// product does not care which of the step's 32 positions a value has as long as both operands agree. A step starts from the bits of 1.5 * 2^23, so that its
// whole-number result read as a float is that number plus the sum.
#include "tsg_routed_experts.h"

#include <cuda_runtime.h>

#ifdef TSG_GGML_USE_CUDA
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda/vecdotq.cuh"   // the formats' tables
#include "tsg_cuda_device.cuh"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <vector>

namespace
{
    constexpr int LANES = 32;
    constexpr int BLOCK = 256;                  // values a weight block (QK_K)
    constexpr int STEP = 32, STEPS = BLOCK / STEP;
    constexpr int GROUP = 8;                    // tokens of one tensor-core step
    constexpr int WARP_ROWS = 16;

    // A block of 256 values of kTokens tokens (1, or a group of 8): the codes [steps, tokens, 32], then each step's scales [steps, tokens].
    template <int kTokens> constexpr int cell_scales = STEPS * kTokens * STEP;
    template <int kTokens> constexpr int cell_bytes = cell_scales<kTokens> + STEPS * kTokens * 4;
    constexpr int CELL = cell_bytes<GROUP>;

    // Routes of one expert: `groups` groups of 8 slots from `group` on, the first `tokens` of the slots taken.
    struct Tile { std::int32_t expert, group, groups, tokens; };

    // ---- the weights of 8 values of a row, as int8 in two words, from a block in shared memory ----------------------------------
    // BYTES: a block's. TABLE: the words of the format's lookup, in shared memory too. rate(half): what a step's whole numbers are multiples of,
    // for its first and second 16 values where HALVES says that they differ. least(half), of formats with LEAST: what every one of the 16 weights has less.

    // The signs of 4 values (bit i: value i is negative) on a word of nonzero magnitudes below 128: -v = ~v + 1 borrows nothing.
    __device__ __forceinline__ std::uint32_t signed4(std::uint32_t magnitudes, std::uint32_t signs)
    {
        const std::uint32_t ones = ((signs & 0xFu) * 0x00204081u) & 0x01010101u;
        return (magnitudes ^ (ones * 0xFFu)) + ones;
    }

    // Seven signs and the eighth, which makes their number even.
    __device__ __forceinline__ std::uint32_t signs8(std::uint32_t seven) { return seven | ((__popc(seven) & 1u) << 7); }

    __device__ __forceinline__ float half_at(const char* p) { return __half2float(*reinterpret_cast<const half*>(p)); }
    __device__ __forceinline__ std::uint32_t byte_at(const char* p) { return *reinterpret_cast<const unsigned char*>(p); }
    __device__ __forceinline__ std::uint32_t short_at(const char* p) { return *reinterpret_cast<const unsigned short*>(p); }

    struct Iq1S
    {
        static constexpr int TYPE = GGML_TYPE_IQ1_S, BYTES = 50, TABLE = 2048, ROWS = 256;
        static constexpr bool HALVES = false, LEAST = false;
        const char* at;
        float d, of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return iq1s_grid_gpu; }
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            at = shared + offset;
            d = half_at(at) * 0.125f;
        }
        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t high = short_at(at + 34 + 2 * s);
            const std::uint32_t grid = grids[byte_at(at + 2 + 4 * s + t) | (((high >> (3 * t)) & 7u) << 8)];
            // 8 q + r, with q + 1 the table's 0 to 2 and r 1 or -1: 119 to 137 with 128 added, no byte carries.
            const std::uint32_t base = (high & 0x8000u ? 119u : 121u) * 0x01010101u;
            a = (((grid & 0x0F0F0F0Fu) << 3) + base) ^ 0x80808080u;
            b = (((grid >> 1) & 0x78787878u) + base) ^ 0x80808080u;
            of_step = static_cast<float>(((high >> 11) & 0xEu) | 1u);
        }
        __device__ __forceinline__ float rate(int) const { return of_step * d; }
    };

    struct Iq2Xxs
    {
        static constexpr int TYPE = GGML_TYPE_IQ2_XXS, BYTES = 66, TABLE = 512, ROWS = 256;
        static constexpr bool HALVES = false, LEAST = false;
        const std::uint32_t* at;
        unsigned shift;
        std::uint32_t carry;
        float d, of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return reinterpret_cast<const std::uint32_t*>(iq2xxs_grid); }
        // The steps' 8 bytes start 2 past the block's, at any even address: whole words, shifted.
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            d = half_at(shared + offset) * 0.125f;
            offset += 2;
            at = reinterpret_cast<const std::uint32_t*>(shared + (offset & ~3));
            shift = 8 * (offset & 2);
            carry = at[0];
        }
        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t next = at[2 * s + 1], last = at[2 * s + 2];
            const std::uint32_t index = __funnelshift_r(carry, next, shift), rest = __funnelshift_r(next, last, shift);
            carry = last;
            const std::uint32_t signs = signs8((rest >> (7 * t)) & 0x7Fu);
            const uint2 grid = reinterpret_cast<const uint2*>(grids)[(index >> (8 * t)) & 0xFFu];
            a = signed4(grid.x, signs);
            b = signed4(grid.y, signs >> 4);
            of_step = static_cast<float>((rest >> 27) | 1u);
        }
        __device__ __forceinline__ float rate(int) const { return of_step * d; }
    };

    struct Iq2Xs
    {
        static constexpr int TYPE = GGML_TYPE_IQ2_XS, BYTES = 74, TABLE = 1024, ROWS = 256;
        static constexpr bool HALVES = true, LEAST = false;
        const char* at;
        float d;
        std::uint32_t of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return reinterpret_cast<const std::uint32_t*>(iq2xs_grid); }
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            at = shared + offset;
            d = half_at(at) * 0.125f;
        }
        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t word = short_at(at + 2 + 2 * (4 * s + t)), signs = signs8(word >> 9);
            const uint2 grid = reinterpret_cast<const uint2*>(grids)[word & 0x1FFu];
            a = signed4(grid.x, signs);
            b = signed4(grid.y, signs >> 4);
            of_step = byte_at(at + 66 + s);
        }
        __device__ __forceinline__ float rate(int half) const { return static_cast<float>(2 * ((of_step >> (4 * half)) & 0xFu) + 1) * d; }
    };

    struct Iq2S
    {
        static constexpr int TYPE = GGML_TYPE_IQ2_S, BYTES = 82, TABLE = 2048, ROWS = 256;
        static constexpr bool HALVES = true, LEAST = false;
        const char* at;
        float d;
        std::uint32_t of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return reinterpret_cast<const std::uint32_t*>(iq2s_grid); }
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            at = shared + offset;
            d = half_at(at) * 0.125f;
        }
        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t signs = byte_at(at + 34 + 4 * s + t);
            const uint2 grid = reinterpret_cast<const uint2*>(grids)[byte_at(at + 2 + 4 * s + t) | (((byte_at(at + 66 + s) >> (2 * t)) & 3u) << 8)];
            a = signed4(grid.x, signs);
            b = signed4(grid.y, signs >> 4);
            of_step = byte_at(at + 74 + s);
        }
        __device__ __forceinline__ float rate(int half) const { return static_cast<float>(2 * ((of_step >> (4 * half)) & 0xFu) + 1) * d; }
    };

    struct Iq3Xxs
    {
        static constexpr int TYPE = GGML_TYPE_IQ3_XXS, BYTES = 98, TABLE = 256, ROWS = 256;
        static constexpr bool HALVES = false, LEAST = false;
        const char* at;
        float d, of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return iq3xxs_grid; }
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            at = shared + offset;
            d = half_at(at) * 0.25f;
        }
        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t pair = short_at(at + 2 + 8 * s + 2 * t), rest = short_at(at + 66 + 4 * s) | (short_at(at + 68 + 4 * s) << 16);
            const std::uint32_t signs = signs8((rest >> (7 * t)) & 0x7Fu);
            a = signed4(grids[pair & 0xFFu], signs);
            b = signed4(grids[pair >> 8], signs >> 4);
            of_step = static_cast<float>((rest >> 27) | 1u);
        }
        __device__ __forceinline__ float rate(int) const { return of_step * d; }
    };

    struct Iq3S
    {
        static constexpr int TYPE = GGML_TYPE_IQ3_S, BYTES = 110, TABLE = 512, ROWS = 128;
        static constexpr bool HALVES = false, LEAST = false;
        const char* at;
        float d, of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return iq3s_grid; }
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            at = shared + offset;
            d = half_at(at);
        }
        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            const std::uint32_t pair = short_at(at + 2 + 8 * s + 2 * t), high = byte_at(at + 66 + s) >> (2 * t), signs = byte_at(at + 74 + 4 * s + t);
            a = signed4(grids[(pair & 0xFFu) | ((high & 1u) << 8)], signs);
            b = signed4(grids[(pair >> 8) | ((high & 2u) << 7)], signs >> 4);
            of_step = static_cast<float>(((byte_at(at + 106 + (s >> 1)) >> (4 * (s & 1))) & 0xFu) * 2 + 1);
        }
        __device__ __forceinline__ float rate(int) const { return of_step * d; }
    };

    struct Mxfp4
    {
        static constexpr int TYPE = GGML_TYPE_MXFP4, BYTES = 136, TABLE = 0, ROWS = 128;
        static constexpr bool HALVES = false, LEAST = false;
        const char* shared;
        int offset;
        float of_step;

        __device__ __forceinline__ static const std::uint32_t* table() { return nullptr; }
        __device__ __forceinline__ void open(const char* memory, int at)
        {
            shared = memory;
            offset = at;
        }
        // Codes of a sign and one of 0, 1, 2, 3, 4, 6, 8, 12 (halves of the value), as int8.
        __device__ __forceinline__ static std::uint32_t values(std::uint32_t codes)
        {
            const std::uint32_t three = codes & 0x07070707u, pairs = three | (three >> 4);
            const std::uint32_t sizes = __byte_perm(0x03020100u, 0x0C080604u, (pairs & 0xFFu) | ((pairs >> 8) & 0xFF00u));
            const std::uint32_t negative = ((codes >> 3) & 0x01010101u) * 0xFFu;
            return ((0x80808080u + sizes) - ((sizes & negative) << 1)) ^ 0x80808080u;
        }
        __device__ __forceinline__ void step(const std::uint32_t*, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            // 17 bytes a step: the exponent, then values i and i + 16 in byte i.
            const int block = offset + 17 * s, codes = block + 1 + 8 * (t & 1);
            const auto* words = reinterpret_cast<const std::uint32_t*>(shared + (codes & ~3));
            const unsigned shift = 8 * (codes & 3), high = 4 * (t >> 1);
            const std::uint32_t w0 = words[0], w1 = words[1], w2 = words[2];
            a = values(__funnelshift_r(w0, w1, shift) >> high);
            b = values(__funnelshift_r(w1, w2, shift) >> high);
            const std::uint32_t e = byte_at(shared + block);
            of_step = e < 2 ? 0.0f : __uint_as_float((e - 1) << 23);   // (2^-127 and 2^-128 are zero to the device's floats)
        }
        __device__ __forceinline__ float rate(int) const { return of_step; }
    };

    // Count whole words of shared memory from an even offset on.
    template <int Count>
    __device__ __forceinline__ void words_at(std::uint32_t (&to)[Count], const char* shared, int offset)
    {
        const auto* from = reinterpret_cast<const std::uint32_t*>(shared + (offset & ~3));
        std::uint32_t w = from[0];
#pragma unroll
        for (int i = 0; i < Count; ++i)
        {
            const std::uint32_t next = from[i + 1];
            to[i] = __funnelshift_r(w, next, 8 * (offset & 3));
            w = next;
        }
    }

    // A Q3_K block: a byte [32] of the third bits of values l, l + 32, ..., [2][32] of the lower two of l, l + 32, l + 64, l + 96, then 16 scales of six bits,
    // their lower four first, and the block's.
    __device__ __forceinline__ float scale_q3k(std::uint32_t low, std::uint32_t high, int i)
    {
        return static_cast<float>(static_cast<int>(((low >> (8 * (i & 3) + 4 * (i >> 3))) & 0xFu) | (((high >> (8 * (i & 3) + 2 * (i >> 2))) & 3u) << 4)) - 32);
    }

    struct Q3K
    {
        static constexpr int TYPE = GGML_TYPE_Q3_K, BYTES = 110, TABLE = 0, ROWS = 128;
        static constexpr bool HALVES = true, LEAST = false;
        const char* shared;
        int offset, at_step;
        std::uint32_t low[2], high[2], scales[3];
        float d;

        __device__ __forceinline__ static const std::uint32_t* table() { return nullptr; }
        __device__ __forceinline__ void open(const char* memory, int at)
        {
            shared = memory;
            offset = at;
            d = half_at(memory + at + 108);
            words_at(scales, memory, at + 96);
        }
        // Three bits less 4, as int8.
        __device__ __forceinline__ static std::uint32_t values(std::uint32_t low, std::uint32_t high) { return (((low & 0x03030303u) | ((high & 0x01010101u) << 2)) + 0x7C7C7C7Cu) ^ 0x80808080u; }
        __device__ __forceinline__ void step(const std::uint32_t*, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            if (s == 0) words_at(high, shared, offset + 8 * t);
            if (s % 4 == 0) words_at(low, shared, offset + 32 + 8 * s + 8 * t);
            a = values(low[0] >> (2 * (s % 4)), high[0] >> s);
            b = values(low[1] >> (2 * (s % 4)), high[1] >> s);
            at_step = s;
        }
        __device__ __forceinline__ float rate(int half) const
        {
            const int i = 2 * at_step + half;
            return scale_q3k(scales[(i & 7) >> 2], scales[2], i) * d;
        }
    };

    // A Q2_K block: 16 bytes of a scale and what to take off, four bits each, [2][32] bytes of values l, l + 32, l + 64, l + 96, the block's scale of either.
    struct Q2K
    {
        static constexpr int TYPE = GGML_TYPE_Q2_K, BYTES = 84, TABLE = 0, ROWS = 256;
        static constexpr bool HALVES = true, LEAST = true;
        const std::uint32_t* at;            // (84 bytes a block: whole words)
        std::uint32_t low[2], of_step;
        float d, m;

        __device__ __forceinline__ static const std::uint32_t* table() { return nullptr; }
        __device__ __forceinline__ void open(const char* shared, int offset)
        {
            at = reinterpret_cast<const std::uint32_t*>(shared + offset);
            d = half_at(shared + offset + 80);
            m = half_at(shared + offset + 82);
        }
        __device__ __forceinline__ void step(const std::uint32_t*, int s, int t, std::uint32_t& a, std::uint32_t& b)
        {
            if (s % 4 == 0)
            {
                low[0] = at[4 + 2 * s + 2 * t];
                low[1] = at[4 + 2 * s + 2 * t + 1];
            }
            a = (low[0] >> (2 * (s % 4))) & 0x03030303u;
            b = (low[1] >> (2 * (s % 4))) & 0x03030303u;
            of_step = at[s >> 1] >> (16 * (s & 1));
        }
        __device__ __forceinline__ float rate(int half) const { return static_cast<float>((of_step >> (8 * half)) & 0xFu) * d; }
        __device__ __forceinline__ float least(int half) const { return static_cast<float>((of_step >> (8 * half + 4)) & 0xFu) * m; }
    };

    // ---- the products ----------------------------------------------------------------------------------------------------

    constexpr int kFloatBias = 0x4B400000;      // the bits of 12,582,912: a whole number below 2^22 in magnitude added to them reads as the float sum
    constexpr float kFloatBiasValue = 12582912.0f;

    template <bool kUnsigned>
    __device__ __forceinline__ void mma(int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, uint2 b)
    {
        const int from = kFloatBias;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        c[0] = c[1] = c[2] = c[3] = from;       // (never run there: cuda_routed_experts_take)
#else
        if constexpr (kUnsigned)
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(from));
        else
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(from));
#endif
    }

    __device__ __forceinline__ std::uint32_t shared_address(const void* p) { return static_cast<std::uint32_t>(__cvta_generic_to_shared(p)); }
    // Asynchronous copies: 16 bytes to shared memory; the copies so far as one group; until at most kLeft groups are on their way.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __device__ __forceinline__ void copy16(void*, const void*) {}
    __device__ __forceinline__ void commit() {}
    template <int kLeft> __device__ __forceinline__ void wait_copies() {}
#else
    __device__ __forceinline__ void copy16(void* to, const void* from)
    {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(shared_address(to)), "l"(from));
    }
    __device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
    template <int kLeft> __device__ __forceinline__ void wait_copies() { asm volatile("cp.async.wait_group %0;\n" :: "n"(kLeft)); }
#endif

    // Rows g and g + 8 of a warp's 16 by the 8 N tokens of N groups, one step at a time, added to y [groups][(row g, row g + 8) x (token 2t, token 2t + 1)].
    template <class W, bool kUnsigned, int N>
    struct Pair
    {
        W first, second;

        __device__ __forceinline__ void open(const char* shared, int a, int b)
        {
            first.open(shared, a);
            second.open(shared, b);
        }

        __device__ __forceinline__ void step(const std::uint32_t* grids, int s, int t, const uint2 (&codes)[N], const float2 (&scales)[N], float (&y)[N][4])
        {
            std::uint32_t a0, a1, a2, a3;
            first.step(grids, s, t, a0, a2);
            second.step(grids, s, t, a1, a3);
            const float f = first.rate(0), l = second.rate(0);
            if constexpr (W::HALVES)
            {
                const float f1 = first.rate(1), l1 = second.rate(1);
                float f2 = 0.0f, f3 = 0.0f, l2 = 0.0f, l3 = 0.0f;
                if constexpr (W::LEAST)
                {
                    f2 = first.least(0);
                    f3 = first.least(1);
                    l2 = second.least(0);
                    l3 = second.least(1);
                }
                const std::uint32_t low = t < 2 ? 0xFFFFFFFFu : 0u, high = ~low;
#pragma unroll
                for (int n = 0; n < N; ++n)
                {
                    int c[4], h[4];
                    mma<kUnsigned>(c, a0 & low, a1 & low, a2 & low, a3 & low, codes[n]);
                    mma<kUnsigned>(h, a0 & high, a1 & high, a2 & high, a3 & high, codes[n]);
                    int sums[4];    // LEAST: the tokens' over the first 16 values (as rows g's product with ones) and over the others (rows g + 8's)
                    if constexpr (W::LEAST) mma<kUnsigned>(sums, 0x01010101u & low, 0x01010101u & high, 0x01010101u & low, 0x01010101u & high, codes[n]);
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                    {
                        float v = __fmaf_rn(__int_as_float(c[e]) - kFloatBiasValue, e < 2 ? f : l, __fmul_rn(__int_as_float(h[e]) - kFloatBiasValue, e < 2 ? f1 : l1));
                        if constexpr (W::LEAST)
                        {
                            v = __fmaf_rn(kFloatBiasValue - __int_as_float(sums[e & 1]), e < 2 ? f2 : l2, v);
                            v = __fmaf_rn(kFloatBiasValue - __int_as_float(sums[2 + (e & 1)]), e < 2 ? f3 : l3, v);
                        }
                        y[n][e] = __fmaf_rn(v, e & 1 ? scales[n].y : scales[n].x, y[n][e]);
                    }
                }
            }
            else
            {
#pragma unroll
                for (int n = 0; n < N; ++n)
                {
                    int c[4];
                    mma<kUnsigned>(c, a0, a1, a2, a3, codes[n]);
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        y[n][e] = __fmaf_rn(__fmul_rn(__int_as_float(c[e]) - kFloatBiasValue, e < 2 ? f : l), e & 1 ? scales[n].y : scales[n].x, y[n][e]);
                }
            }
        }
    };

    // relu(limit tanh(v / limit))^2; limit 0: relu(v)^2.
    __device__ __forceinline__ float activation(float v, float limit)
    {
        v = fmaxf(v, 0.0f);
        if (limit > 0.0f) v = limit * tanhf(v / limit);
        return v * v;
    }

    __device__ __forceinline__ float most_of(float4 v) { return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)); }

    // Four values times `per` as codes: the low bytes of the float 1.5 * 2^23 plus the value.
    __device__ __forceinline__ std::uint32_t codes4(float4 v, float per)
    {
        const std::uint32_t a = __float_as_uint(__fmaf_rn(v.x, per, kFloatBiasValue)), b = __float_as_uint(__fmaf_rn(v.y, per, kFloatBiasValue));
        const std::uint32_t c = __float_as_uint(__fmaf_rn(v.z, per, kFloatBiasValue)), d = __float_as_uint(__fmaf_rn(v.w, per, kFloatBiasValue));
        return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
    }

    // The peak of a block of 32 values over the kShare lanes that hold it.
    template <int kShare>
    __device__ __forceinline__ float over_lanes(float peak)
    {
        if constexpr (kShare > 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 1));
        if constexpr (kShare > 2) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 2));
        if constexpr (kShare > 4) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 4));
        return peak;
    }

    // The activations of a tile's rows in shared memory: row r of a token at (r / 32) * 36 + r % 32 floats, a token ROWS / 32 * 36 + 4: neighbouring
    // lanes' stores and loads fall into different banks.
    constexpr int ACT_BLOCK = 36;
    template <int kRows> constexpr int act_token = kRows / STEP * ACT_BLOCK + 4;

    // Rounds them into the groups' cells of block row0 / 256: kShare lanes a block of 32 values. `tokens`: the tile's.
    template <int kTokens, int kRows, int kShare>
    __device__ __forceinline__ void round_activations(const float* act, char* cells, std::size_t group_bytes, int row0, int tokens)
    {
        constexpr int QUADS = STEP / 4 / kShare, UNITS = kRows / STEP;
        const int thread = static_cast<int>(threadIdx.x), unit = thread / kShare, part = thread % kShare, token = unit / UNITS, q = unit % UNITS;
        const auto* from = reinterpret_cast<const float4*>(act + token * act_token<kRows> + q * ACT_BLOCK) + part * QUADS;
        const bool taken = token < tokens;
        float4 v[QUADS];
        float peak = 0.0f;
#pragma unroll
        for (int i = 0; i < QUADS; ++i)
        {
            v[i] = taken ? from[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            peak = fmaxf(peak, most_of(v[i]));
        }
        peak = over_lanes<kShare>(peak);
        if (!taken) return;
        const float per = peak > 1e-30f ? 127.0f / peak : 0.0f;   // (127 / a subnormal peak is infinite)
        std::uint32_t words[QUADS];
#pragma unroll
        for (int i = 0; i < QUADS; ++i) words[i] = codes4(v[i], per);
        char* cell = cells + (token / kTokens) * group_bytes + static_cast<std::size_t>(row0 / BLOCK) * cell_bytes<kTokens>;
        const int at = ((row0 % BLOCK) / STEP + q) * kTokens + token % kTokens;
        char* to = cell + at * STEP + part * QUADS * 4;
        if constexpr (QUADS == 1) *reinterpret_cast<std::uint32_t*>(to) = words[0];
        else if constexpr (QUADS == 2) *reinterpret_cast<uint2*>(to) = make_uint2(words[0], words[1]);
        else
        {
#pragma unroll
            for (int i = 0; i < QUADS / 4; ++i) reinterpret_cast<uint4*>(to)[i] = make_uint4(words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]);
        }
        if (part == 0) *reinterpret_cast<float*>(cell + cell_scales<kTokens> + at * 4) = peak / 127.0f;
    }

    // Copies the format's table to the front of shared memory.
    template <class W>
    __device__ __forceinline__ void load_table(char* shared)
    {
        for (int i = static_cast<int>(threadIdx.x); i < W::TABLE; i += static_cast<int>(blockDim.x)) reinterpret_cast<std::uint32_t*>(shared)[i] = W::table()[i];
    }

    // ---- one token by an expert's matrix: a lane a row ------------------------------------------------------------------------
    // Weights are magnitudes from a table and signs (but Q2_K's and Q3_K's, plain numbers); the signs go to the token's side. Shared memory holds every 4 of its codes with each choice of
    // 4 signs: words [16, groups of 4]. A warp's lanes work on the same 4 values: they read 16 neighbouring words at most, no two in a bank.
    // Row<W>: a block of 256 weights of a row in registers. load(): from device memory, at any even address (MXFP4: any). step(): the products of step s,
    // times what they are multiples of; `x`: its 8 groups of codes.

    // Count whole words from any address on. (Reads up to 4 bytes past them: device tensors have room.)
    template <int Count>
    struct Words
    {
        std::uint32_t w[Count + 1];
        unsigned shift;

        __device__ __forceinline__ void load(const char* p)
        {
            const unsigned past = static_cast<unsigned>(reinterpret_cast<std::size_t>(p)) & 3u;
            const auto* from = reinterpret_cast<const std::uint32_t*>(p - past);
            shift = 8 * past;
#pragma unroll
            for (int i = 0; i <= Count; ++i) w[i] = from[i];
        }
        __device__ __forceinline__ std::uint32_t operator[](int i) const { return __funnelshift_r(w[i], w[i + 1], shift); }
    };

    // Four times seven signs, each seven's eighth making their number even, as four bytes. `sevens`: bytes below 128.
    __device__ __forceinline__ std::uint32_t with_eighth(std::uint32_t sevens)
    {
        std::uint32_t odd = sevens ^ (sevens >> 4);
        odd ^= odd >> 2;
        return sevens | (((odd << 7) ^ (odd << 6)) & 0x80808080u);
    }
    // The low 28 bits as four bytes of seven.
    __device__ __forceinline__ std::uint32_t sevens_of(std::uint32_t v)
    {
        return (v & 0x7Fu) | ((v << 1) & 0x7F00u) | ((v << 2) & 0x7F0000u) | ((v << 3) & 0x7F000000u);
    }
    // Group i's codes under its 4 of the step's 32 signs.
    __device__ __forceinline__ int signed_codes(const std::uint32_t* x, int i, std::uint32_t signs) { return static_cast<int>(x[16 * i + ((signs >> (4 * i)) & 15u)]); }

    template <class W> struct Row;

    template <> struct Row<Iq2Xxs>
    {
        static constexpr bool SIGNS = true;
        Words<16> of;
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p + 2); d = half_at(p) * 0.125f; }
        __device__ __forceinline__ float step(const std::uint32_t* grids, const std::uint32_t* x, int s) const
        {
            const std::uint32_t index = of[2 * s], rest = of[2 * s + 1], signs = with_eighth(sevens_of(rest));
            int c = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const uint2 grid = reinterpret_cast<const uint2*>(grids)[(index >> (8 * k)) & 0xFFu];
                c = ggml_cuda_dp4a(static_cast<int>(grid.x), signed_codes(x, 2 * k, signs), c);
                c = ggml_cuda_dp4a(static_cast<int>(grid.y), signed_codes(x, 2 * k + 1, signs), c);
            }
            return static_cast<float>(c) * (static_cast<float>((rest >> 27) | 1u) * d);
        }
    };

    template <> struct Row<Iq2Xs>
    {
        static constexpr bool SIGNS = true;
        Words<18> of;       // [32] a table index of 9 bits and 7 signs, [8] the scales of the steps' halves
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p + 2); d = half_at(p) * 0.125f; }
        __device__ __forceinline__ float step(const std::uint32_t* grids, const std::uint32_t* x, int s) const
        {
            const std::uint32_t pair[2] = { of[2 * s], of[2 * s + 1] }, scales = of[16 + (s >> 2)] >> (8 * (s & 3));
            // (Bytes 0 and 2 the first pair's, 1 and 3 the second's.)
            const std::uint32_t signs = with_eighth(((pair[0] >> 9) & 0x007F007Fu) | ((pair[1] >> 1) & 0x7F007F00u));
            float v[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                int c = 0;
#pragma unroll
                for (int k = 0; k < 2; ++k)
                {
                    const uint2 grid = reinterpret_cast<const uint2*>(grids)[(pair[h] >> (16 * k)) & 0x1FFu];
                    const std::uint32_t mine = signs >> (8 * h + 16 * k);
                    c = ggml_cuda_dp4a(static_cast<int>(grid.x), static_cast<int>(x[16 * (4 * h + 2 * k) + (mine & 15u)]), c);
                    c = ggml_cuda_dp4a(static_cast<int>(grid.y), static_cast<int>(x[16 * (4 * h + 2 * k + 1) + ((mine >> 4) & 15u)]), c);
                }
                v[h] = static_cast<float>(c);
            }
            return __fmaf_rn(v[0], static_cast<float>(2 * (scales & 0xFu) + 1) * d, __fmul_rn(v[1], static_cast<float>(2 * ((scales >> 4) & 0xFu) + 1) * d));
        }
    };

    template <> struct Row<Iq2S>
    {
        static constexpr bool SIGNS = true;
        Words<20> of;       // [32] index bytes, [32] signs of 8, [8] four times 2 more index bits, [8] the scales of the steps' halves
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p + 2); d = half_at(p) * 0.125f; }
        __device__ __forceinline__ float step(const std::uint32_t* grids, const std::uint32_t* x, int s) const
        {
            const std::uint32_t index = of[s], signs = of[8 + s], high = of[16 + (s >> 2)] >> (8 * (s & 3)), scales = of[18 + (s >> 2)] >> (8 * (s & 3));
            float v[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                int c = 0;
#pragma unroll
                for (int k = 2 * h; k < 2 * h + 2; ++k)
                {
                    const uint2 grid = reinterpret_cast<const uint2*>(grids)[((index >> (8 * k)) & 0xFFu) | ((high << (8 - 2 * k)) & 0x300u)];
                    c = ggml_cuda_dp4a(static_cast<int>(grid.x), signed_codes(x, 2 * k, signs), c);
                    c = ggml_cuda_dp4a(static_cast<int>(grid.y), signed_codes(x, 2 * k + 1, signs), c);
                }
                v[h] = static_cast<float>(c);
            }
            return __fmaf_rn(v[0], static_cast<float>(2 * (scales & 0xFu) + 1) * d, __fmul_rn(v[1], static_cast<float>(2 * ((scales >> 4) & 0xFu) + 1) * d));
        }
    };

    template <> struct Row<Iq1S>
    {
        static constexpr bool SIGNS = false;    // `x`: the step's 8 words of codes, their sum and those of its halves
        Words<12> of;       // [32] index bytes, [8] four times 3 more bits, 3 bits of scale, the shift's sign
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p + 2); d = half_at(p) * 0.125f; }
        __device__ __forceinline__ float step(const std::uint32_t* grids, const std::uint32_t* x, int s) const
        {
            const std::uint32_t index = of[s], high = of[8 + (s >> 1)] >> (16 * (s & 1));
            int c = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                // The table's 0 to 2 for q = -1 to 1; the weight is 8 q + 1 or 8 q - 1.
                const std::uint32_t grid = grids[((index >> (8 * k)) & 0xFFu) | (((high >> (3 * k)) & 7u) << 8)];
                c = ggml_cuda_dp4a(static_cast<int>(grid & 0x0F0F0F0Fu), static_cast<int>(x[2 * k]), c);
                c = ggml_cuda_dp4a(static_cast<int>((grid >> 4) & 0x0F0F0F0Fu), static_cast<int>(x[2 * k + 1]), c);
            }
            c = 8 * c + (high & 0x8000u ? -9 : -7) * static_cast<int>(x[8]);
            return static_cast<float>(c) * (static_cast<float>(((high >> 11) & 0xEu) | 1u) * d);
        }
    };

    template <> struct Row<Q3K>
    {
        static constexpr bool SIGNS = false;
        Words<27> of;
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p); d = half_at(p + 108); }
        __device__ __forceinline__ float step(const std::uint32_t*, const std::uint32_t* x, int s) const
        {
            float v[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                int c = -4 * static_cast<int>(x[9 + h]);
#pragma unroll
                for (int k = 4 * h; k < 4 * h + 4; ++k)
                {
                    const std::uint32_t code = ((of[8 + 8 * (s >> 2) + k] >> (2 * (s & 3))) & 0x03030303u) | (((of[k] >> s) & 0x01010101u) << 2);
                    c = ggml_cuda_dp4a(static_cast<int>(code), static_cast<int>(x[k]), c);
                }
                const int i = 2 * s + h;
                v[h] = static_cast<float>(c) * scale_q3k(of[24 + ((i & 7) >> 2)], of[26], i);
            }
            return (v[0] + v[1]) * d;       // (whole numbers up to here)
        }
    };

    template <> struct Row<Q2K>
    {
        static constexpr bool SIGNS = false;
        Words<20> of;
        float d, m;
        __device__ __forceinline__ void load(const char* p) { of.load(p); d = half_at(p + 80); m = half_at(p + 82); }
        __device__ __forceinline__ float step(const std::uint32_t*, const std::uint32_t* x, int s) const
        {
            const std::uint32_t scales = of[s >> 1] >> (16 * (s & 1));
            int v = 0, less = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                int c = 0;
#pragma unroll
                for (int k = 4 * h; k < 4 * h + 4; ++k)
                    c = ggml_cuda_dp4a(static_cast<int>((of[4 + 8 * (s >> 2) + k] >> (2 * (s & 3))) & 0x03030303u), static_cast<int>(x[k]), c);
                v += c * static_cast<int>((scales >> (8 * h)) & 0xFu);
                less += static_cast<int>(x[9 + h]) * static_cast<int>((scales >> (8 * h + 4)) & 0xFu);
            }
            return __fmaf_rn(static_cast<float>(v), d, -__fmul_rn(static_cast<float>(less), m));
        }
    };

    template <> struct Row<Iq3Xxs>
    {
        static constexpr bool SIGNS = true;
        Words<24> of;       // [64] index bytes, [8] 28 signs and 4 bits of scale
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p + 2); d = half_at(p) * 0.25f; }
        __device__ __forceinline__ float step(const std::uint32_t* grids, const std::uint32_t* x, int s) const
        {
            const std::uint32_t index[2] = { of[2 * s], of[2 * s + 1] }, rest = of[16 + s], signs = with_eighth(sevens_of(rest));
            int c = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) c = ggml_cuda_dp4a(static_cast<int>(grids[(index[k >> 2] >> (8 * (k & 3))) & 0xFFu]), signed_codes(x, k, signs), c);
            return static_cast<float>(c) * (static_cast<float>((rest >> 27) | 1u) * d);
        }
    };

    template <> struct Row<Iq3S>
    {
        static constexpr bool SIGNS = true;
        Words<27> of;       // [64] index bytes, [8] a ninth bit each, [32] signs of 8, [4] 4 bits of scale a step
        float d;
        __device__ __forceinline__ void load(const char* p) { of.load(p + 2); d = half_at(p); }
        __device__ __forceinline__ float step(const std::uint32_t* grids, const std::uint32_t* x, int s) const
        {
            const std::uint32_t index[2] = { of[2 * s], of[2 * s + 1] }, high = of[16 + (s >> 2)] >> (8 * (s & 3)), signs = of[18 + s];
            int c = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                c = ggml_cuda_dp4a(static_cast<int>(grids[((index[k >> 2] >> (8 * (k & 3))) & 0xFFu) | ((high << (8 - k)) & 0x100u)]), signed_codes(x, k, signs), c);
            return static_cast<float>(c) * (static_cast<float>(((of[26] >> (4 * s)) & 0xFu) * 2 + 1) * d);
        }
    };

    template <> struct Row<Mxfp4>
    {
        static constexpr bool SIGNS = true;
        Words<34> of;       // eight times an exponent and 16 bytes: values i and i + 16 in byte i
        __device__ __forceinline__ void load(const char* p) { of.load(p); }
        __device__ __forceinline__ std::uint32_t byte(int i) const { return (of[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
        __device__ __forceinline__ float step(const std::uint32_t*, const std::uint32_t* x, int s) const
        {
            const int at = 17 * s + 1;
            const std::uint32_t e = byte(17 * s);
            int c = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const int from = at + 4 * k;
                const std::uint32_t codes = from % 4 == 0 ? of[from / 4] : __funnelshift_r(of[from / 4], of[from / 4 + 1], 8 * (from % 4));
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const std::uint32_t mine = codes >> (4 * h), three = mine & 0x07070707u, pairs = three | (three >> 4);
                    const std::uint32_t sizes = __byte_perm(0x03020100u, 0x0C080604u, (pairs & 0xFFu) | ((pairs >> 8) & 0xFF00u));
                    const std::uint32_t signs = (((mine >> 3) & 0x01010101u) * 0x10204080u) >> 28;   // (bit 8 i to bit 28 + i)
                    c = ggml_cuda_dp4a(static_cast<int>(sizes), static_cast<int>(x[16 * (k + 4 * h) + signs]), c);
                }
            }
            return static_cast<float>(c) * (e < 2 ? 0.0f : __uint_as_float((e - 1) << 23));
        }
    };

    constexpr int STEP_THREADS = 256;           // of a block: a thread a row of `sets` times 256

    // The token's codes as Row<W> reads them, a step's words from step_words on.
    template <class W> constexpr int step_words = Row<W>::SIGNS ? 128 : 12;
    __host__ __device__ constexpr int codes_bytes(int blocks) { return blocks * STEPS * 128 * 4; }

    // From the plain codes, 4 a word. After a barrier, and before one.
    template <class W>
    __device__ __forceinline__ void spread_codes(std::uint32_t* codes, const std::uint32_t* plain, int blocks)
    {
        const int thread = static_cast<int>(threadIdx.x);
        if constexpr (Row<W>::SIGNS)
        {
            const std::uint32_t ones = ((thread & 15) * 0x00204081u) & 0x01010101u, all = ones * 0xFFu;
#pragma unroll 1
            for (int b = 0; b < blocks; ++b)
            {
                constexpr int SHARE = BLOCK / 4 * 16 / STEP_THREADS;
                std::uint32_t v[SHARE];
#pragma unroll
                for (int k = 0; k < SHARE; ++k) v[k] = plain[b * (BLOCK / 4) + (thread + k * STEP_THREADS) / 16] ^ all;     // -v = ~v + 1, a byte at a time
#pragma unroll
                for (int k = 0; k < SHARE; ++k) codes[b * (BLOCK / 4 * 16) + thread + k * STEP_THREADS] = ((v[k] & 0x7F7F7F7Fu) + ones) ^ (v[k] & 0x80808080u);
            }
        }
        else
        {
            if (thread >= blocks * STEPS) return;
            int sums[2] = { 0, 0 };
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const std::uint32_t v = plain[thread * 8 + i];
                codes[thread * 12 + i] = v;
                sums[i >> 2] = ggml_cuda_dp4a(static_cast<int>(v), 0x01010101, sums[i >> 2]);
            }
            codes[thread * 12 + 8] = static_cast<std::uint32_t>(sums[0] + sums[1]);
            codes[thread * 12 + 9] = static_cast<std::uint32_t>(sums[0]);
            codes[thread * 12 + 10] = static_cast<std::uint32_t>(sums[1]);
        }
    }

    // Loads from device memory that the compiler leaves where they are written.
    __device__ __forceinline__ void load_now(std::uint32_t& to, const std::uint32_t* from) { asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(to) : "l"(from)); }
    __device__ __forceinline__ void load_now(std::int32_t& to, const std::int32_t* from) { asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(to) : "l"(from)); }
    __device__ __forceinline__ void load_now(float4& to, const float4* from)
    {
        asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(to.x), "=f"(to.y), "=f"(to.z), "=f"(to.w) : "l"(from));
    }

    // A thread's share of `count` values, one of every 256: Most at most. Asked for before the weights, behind which they would wait in the memory's queues.
    template <class T, int Most>
    struct Fetched
    {
        T value[Most];
        __device__ __forceinline__ static int at(int i) { return static_cast<int>(threadIdx.x) + i * STEP_THREADS; }
        __device__ __forceinline__ void fetch(int count, const T* from)
        {
#pragma unroll
            for (int i = 0; i < Most; ++i)
                if (at(i) < count) load_now(value[i], from + at(i));
        }
        template <class Take>
        __device__ __forceinline__ void each(int count, Take take) const
        {
#pragma unroll
            for (int i = 0; i < Most; ++i)
                if (at(i) < count) take(at(i), value[i]);
        }
    };

    // The rows' weights pass through a ring in shared memory, two blocks of 256 values a lane, in whole 16-byte pieces. A warp copies its 32 rows'
    // together, neighbouring lanes neighbouring bytes: requests of a few bytes each, scattered over as many cache lines, hold up all that the processor's
    // threads load and store. Every 8 lanes the slots move on by 16 bytes, or too many lanes' words share a bank.
    __host__ __device__ constexpr int slot_pieces(int bytes) { return (bytes + (bytes % 2 == 0 ? 14 : 15) + 15) / 16; }
    __host__ __device__ constexpr int ring_bytes(int bytes) { return STEP_THREADS * (slot_pieces(bytes) * 16 + 2); }

    // One matrix's part of the ring.
    struct Slots
    {
        char* ring;                 // the warp's half
        int half;                   // from there to the other
        int bytes, pieces;          // a row's block; its slot
        int over, on;               // 32 lanes further on in the pieces: whole slots, and pieces
        std::size_t row;            // from a lane's row to the next lane's

        // (Both matrices' slots lie in the same part of a warp, `half_bytes` / 8 warps long: a warp goes on to the second while others are at the first.)
        __device__ __forceinline__ void open(char* shared, int half_bytes, int block_bytes, std::size_t row_bytes)
        {
            bytes = block_bytes;
            pieces = slot_pieces(block_bytes);
            over = LANES / pieces;
            on = LANES % pieces;
            half = half_bytes;
            row = row_bytes;
            ring = shared + static_cast<int>(threadIdx.x >> 5) * (half_bytes / (STEP_THREADS / LANES));
        }
        __device__ __forceinline__ int slot(int lane) const { return lane * pieces * 16 + lane / 8 * 16; }
        // Block n of the warp's rows, lane 0's at `from`, on its way to where block n - 2 was.
        __device__ void copy(int n, const char* from) const
        {
            char* to = ring + (n & 1) * half;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            int of = lane / pieces, piece = lane % pieces;
#pragma unroll 1
            for (int k = 0; k < pieces; ++k)
            {
                const char* at = from + of * row;
                const int first = static_cast<int>(reinterpret_cast<std::size_t>(at) & 15);
                if (piece * 16 < first + bytes) copy16(to + slot(of) + piece * 16, at - first + piece * 16);
                of += over;
                piece += on;
                if (piece >= pieces)
                {
                    piece -= pieces;
                    ++of;
                }
            }
            commit();
        }
        // The lane's row of block n, there: `last` when none is on its way after it.
        __device__ __forceinline__ const char* wait(int n, const char* from, bool last) const
        {
            if (last) wait_copies<0>();
            else wait_copies<1>();
            __syncwarp();
            const int lane = static_cast<int>(threadIdx.x) & 31;
            return ring + (n & 1) * half + slot(lane) + static_cast<int>(reinterpret_cast<std::size_t>(from + lane * row) & 15);
        }
    };

    struct Step
    {
        const float4* x;                        // the rows [hidden, rows]
        const std::int32_t* ids;                // the routes' experts [used, rows], ids_row apart; block y is route y
        int ids_row, used;
        const char *up, *down;
        std::size_t up_stride, down_stride;     // an expert's bytes
        float* parts;                           // [routes, inner / 256 / unit, hidden]
        int up_type, down_type;
        int hidden, inner, values, unit;        // `values` of the inner activations are a block's, `unit` times 256 a partial sum's
        // Shared memory: the formats' tables, a token's codes and its steps' scales as they are made and as they are read, the ring's halves.
        int up_table, down_table, plain, scales, codes, ring, half;
        float limit;
    };

    template <class Run>
    __device__ __forceinline__ void with_device_format(int type, Run run)
    {
        switch (type)
        {
            case GGML_TYPE_IQ1_S:   run(Iq1S{}); break;
            case GGML_TYPE_IQ2_XXS: run(Iq2Xxs{}); break;
            case GGML_TYPE_IQ2_XS:  run(Iq2Xs{}); break;
            case GGML_TYPE_IQ2_S:   run(Iq2S{}); break;
            case GGML_TYPE_IQ3_XXS: run(Iq3Xxs{}); break;
            case GGML_TYPE_IQ3_S:   run(Iq3S{}); break;
            case GGML_TYPE_MXFP4:   run(Mxfp4{}); break;
            case GGML_TYPE_Q3_K:    run(Q3K{}); break;
            case GGML_TYPE_Q2_K:    run(Q2K{}); break;
        }
    }

    // The products of a lane's rows: blocks [first, first + sets * blocks) of the ring's, `blocks` a row; from(n): the bytes of block n for lane 0.
    // done(i, part, y): the sum of set i over its blocks [part * unit, (part + 1) * unit). next(n): asks for block n, of these or of what comes after
    // them. `last`: the ring's last block.
    template <class W, class From, class Done, class Next>
    __device__ __forceinline__ void lane_products(const Slots& slots, int first, int sets, int blocks, int unit, int last, const std::uint32_t* grids, const std::uint32_t* codes,
        const float* scales, From from, Done done, Next next)
    {
        int n = first;
#pragma unroll 1
        for (int i = 0; i < sets; ++i)
        {
            float y = 0.0f;
#pragma unroll 1
            for (int b = 0; b < blocks; ++b, ++n)
            {
                Row<W> mine;
                mine.load(slots.wait(n, from(n), n == last));
#pragma unroll
                for (int s = 0; s < STEPS; ++s)
                    y = __fmaf_rn(mine.step(grids, codes + (b * STEPS + s) * step_words<W>, s), scales[b * STEPS + s], y);
                __syncwarp();
                next(n + 2);
                if ((b + 1) % unit == 0)
                {
                    done(i, b / unit, y);
                    y = 0.0f;
                }
            }
        }
    }

    // Block (x, y): route y through its expert by way of `values` of the inner activations, the x-th so many. They are the rows of the up product that
    // the block computes, and the values of the down product's rows that it then multiplies by them; the segments' outputs are added up in fold_segments.
    __global__ void __launch_bounds__(STEP_THREADS, 1) route_step(const Step p)
    {
        extern __shared__ __align__(16) char shared[];
        const int thread = static_cast<int>(threadIdx.x), lane = thread & 31, warp_row = thread - lane;
        const int route = static_cast<int>(blockIdx.y), row = route / p.used, value0 = static_cast<int>(blockIdx.x) * p.values;
        const int blocks = p.hidden / BLOCK, segment = p.values / BLOCK, wide = p.inner / BLOCK, up_all = segment * blocks, all = 2 * up_all;
        auto* plain = reinterpret_cast<std::uint32_t*>(shared + p.plain);
        auto* scales = reinterpret_cast<float*>(shared + p.scales);
        auto* codes = reinterpret_cast<std::uint32_t*>(shared + p.codes);

        const std::uint32_t *up_table = nullptr, *down_table = nullptr;
        int up_words = 0, down_words = 0, up_bytes = 0, down_bytes = 0;
        with_device_format(p.up_type, [&](auto f) { using W = decltype(f); up_table = W::table(); up_words = W::TABLE; up_bytes = W::BYTES; });
        with_device_format(p.down_type, [&](auto f) { using W = decltype(f); down_table = W::table(); down_words = W::TABLE; down_bytes = W::BYTES; });
        Fetched<std::uint32_t, 8> up_share, down_share;
        Fetched<float4, 1> token;
        up_share.fetch(up_words, up_table);
        down_share.fetch(down_words, down_table);
        token.fetch(p.hidden / 4, p.x + static_cast<std::size_t>(row) * (p.hidden / 4));
        std::int32_t id;
        load_now(id, p.ids + static_cast<std::size_t>(row) * p.ids_row + route % p.used);
        if (id < 0) return;     // (Also what keeps the compiler from moving the loads above behind the copies below.)

        Slots up, down;
        up.open(shared + p.ring, p.half, up_bytes, static_cast<std::size_t>(blocks) * up_bytes);
        down.open(shared + p.ring, p.half, down_bytes, static_cast<std::size_t>(wide) * down_bytes);
        const char* up_rows = p.up + id * p.up_stride + static_cast<std::size_t>(value0 + warp_row) * up.row;
        const char* down_rows = p.down + id * p.down_stride + static_cast<std::size_t>(warp_row) * down.row + static_cast<std::size_t>(value0 / BLOCK) * down_bytes;
        const auto up_at = [&](int n) { return up_rows + static_cast<std::size_t>(n / blocks * STEP_THREADS) * up.row + n % blocks * up_bytes; };
        const auto down_at = [&](int n) { return down_rows + static_cast<std::size_t>((n - up_all) / segment * STEP_THREADS) * down.row + (n - up_all) % segment * down_bytes; };
        const auto next = [&](int n) {
            if (n >= all) return;
            const bool of_up = n < up_all;
            (of_up ? up : down).copy(n, of_up ? up_at(n) : down_at(n));
        };
        next(0);
        next(1);

        up_share.each(up_words, [&](int i, std::uint32_t v) { reinterpret_cast<std::uint32_t*>(shared + p.up_table)[i] = v; });
        down_share.each(down_words, [&](int i, std::uint32_t v) { reinterpret_cast<std::uint32_t*>(shared + p.down_table)[i] = v; });
        token.each(p.hidden / 4, [&](int i, float4 v) {
            const float peak = over_lanes<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            plain[i] = codes4(v, peak > 1e-30f ? 127.0f / peak : 0.0f);
            if (i % 8 == 0) scales[i / 8] = peak / 127.0f;
        });
        __syncthreads();
        const int made = blocks * STEPS;        // where the activations' scales go; the codes' words 8 times as far
        with_device_format(p.up_type, [&](auto f) {
            using W = decltype(f);
            spread_codes<W>(codes, plain, blocks);
            __syncthreads();
            lane_products<W>(up, 0, segment, blocks, blocks, all - 1, reinterpret_cast<const std::uint32_t*>(shared + p.up_table), codes, scales, up_at, [&](int i, int, float y) {
                const float v = activation(y, p.limit);
                float peak = over_lanes<8>(v);
                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 8));
                peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, 16));
                const int at = i * STEP_THREADS + thread;
                reinterpret_cast<char*>(plain + made * 8)[at] = static_cast<char>(__float_as_uint(__fmaf_rn(v, peak > 1e-30f ? 127.0f / peak : 0.0f, kFloatBiasValue)));
                if (lane == 0) scales[made + at / STEP] = peak / 127.0f;
            }, next);
        });
        __syncthreads();
        with_device_format(p.down_type, [&](auto f) {
            using W = decltype(f);
            spread_codes<W>(codes, plain + made * 8, segment);
            __syncthreads();
            float* parts = p.parts + (static_cast<std::size_t>(route) * (wide / p.unit) + blockIdx.x * (segment / p.unit)) * p.hidden + thread;
            lane_products<W>(down, up_all, blocks, segment, p.unit, all - 1, reinterpret_cast<const std::uint32_t*>(shared + p.down_table), codes, scales + made, down_at,
                [&](int i, int part, float y) { parts[part * p.hidden + i * STEP_THREADS] = y; }, next);
        });
    }

    // out[row] = the sum of its routes' weight * the route's output, itself the sum of its segments', all in order: a warp a route, 32 times 4 values.
    // A route to no expert (id -1, as in ggml's MUL_MAT_ID) adds nothing: its parts were not written.
    __global__ void fold_segments(const float4* parts, const float* weights, const std::int32_t* ids, int ids_row, float4* out, int columns, int segments)
    {
        extern __shared__ __align__(16) char shared[];
        auto* sums = reinterpret_cast<float4*>(shared);
        const int used = static_cast<int>(blockDim.x) / LANES, lane = static_cast<int>(threadIdx.x) & 31, warp = static_cast<int>(threadIdx.x >> 5);
        const int column = static_cast<int>(blockIdx.y) * LANES + lane;
        const std::size_t route = static_cast<std::size_t>(blockIdx.x) * used;
        const float4* from = parts + (route + warp) * segments * columns + column;
        const float* mine = weights + route + lane;
        const float weight = lane < used ? *mine : 0.0f;
        const std::int32_t id = ids[static_cast<std::size_t>(blockIdx.x) * ids_row + warp];
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < segments; s += 8)
        {
            float4 a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (s + i < segments) a[i] = from[static_cast<std::size_t>(s + i) * columns];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (s + i < segments) v = s + i == 0 ? a[0] : make_float4(v.x + a[i].x, v.y + a[i].y, v.z + a[i].z, v.w + a[i].w);
        }
        sums[warp * LANES + lane] = id < 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : v;
        __syncthreads();
        if (warp != 0) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int r = 0; r < used; ++r)
        {
            const float w = __shfl_sync(0xFFFFFFFFu, weight, r);
            const float4 a = sums[r * LANES + lane];
            sum = make_float4(__fmaf_rn(a.x, w, sum.x), __fmaf_rn(a.y, w, sum.y), __fmaf_rn(a.z, w, sum.z), __fmaf_rn(a.w, w, sum.w));
        }
        if (column < columns) out[static_cast<std::size_t>(blockIdx.x) * columns + column] = sum;
    }

    // The same of whole outputs.
    __global__ void fold_routes(const float4* parts, const float* weights, const std::int32_t* ids, int ids_row, float4* out, int columns, int used)
    {
        const int column = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
        if (column >= columns) return;
        const std::size_t route = static_cast<std::size_t>(blockIdx.x) * used;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 10
        for (int r = 0; r < used; ++r)
        {
            const float w = weights[route + r];
            const bool there = ids[static_cast<std::size_t>(blockIdx.x) * ids_row + r] >= 0;
            float4 v = parts[(route + r) * columns + column];
            if (!there) v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sum = make_float4(__fmaf_rn(v.x, w, sum.x), __fmaf_rn(v.y, w, sum.y), __fmaf_rn(v.z, w, sum.z), __fmaf_rn(v.w, w, sum.w));
        }
        out[static_cast<std::size_t>(blockIdx.x) * columns + column] = sum;
    }

    // ---- the routes grouped by expert --------------------------------------------------------------------------------------------

    constexpr int MOST_EXPERTS = 1024;

    struct Plan
    {
        const std::int32_t* ids;        // [used, rows], `ids_row` apart; -1: no expert
        int ids_row, rows, used, experts;
        int tile_groups, most_tiles;    // a tile's groups; the list's length (the rest of it empty tiles)
        int most_groups;                // the groups there are slots for (the rest of them empty)
        Tile* tiles;
        std::int32_t *from, *route;     // a slot's row and route, -1 for none
    };

    // One block. (Which of an expert's routes gets which of its slots depends on the threads' order; no number does.)
    __global__ void plan_routes(const Plan p)
    {
        __shared__ int counts[MOST_EXPERTS];
        __shared__ int2 warps[LANES];
        const int thread = static_cast<int>(threadIdx.x), lane = thread & 31, threads = static_cast<int>(blockDim.x), routes = p.rows * p.used;
        for (int e = thread; e < p.experts; e += threads) counts[e] = 0;
        __syncthreads();
        const auto expert = [&](int i) { return p.ids[static_cast<std::size_t>(i / p.used) * p.ids_row + i % p.used]; };
        for (int i = thread; i < routes; i += threads)
            if (const int e = expert(i); e >= 0) atomicAdd(&counts[e], 1);
        __syncthreads();
        // (`threads` is at least `experts`: a thread an expert.) The groups and tiles of the experts before each one.
        const int count = thread < p.experts ? counts[thread] : 0, groups = (count + GROUP - 1) / GROUP, tiles = (groups + p.tile_groups - 1) / p.tile_groups;
        int2 before = make_int2(groups, tiles);
#pragma unroll
        for (int d = 1; d < LANES; d *= 2)
        {
            const int x = __shfl_up_sync(0xFFFFFFFFu, before.x, d), y = __shfl_up_sync(0xFFFFFFFFu, before.y, d);
            if (lane >= d) before = make_int2(before.x + x, before.y + y);
        }
        if (lane == 31) warps[thread >> 5] = before;
        __syncthreads();
        int2 all = make_int2(0, 0);
        for (int w = 0; w < threads / LANES; ++w)
        {
            const int2 of = warps[w];
            if (w < thread >> 5) before = make_int2(before.x + of.x, before.y + of.y);
            all = make_int2(all.x + of.x, all.y + of.y);
        }
        before = make_int2(before.x - groups, before.y - tiles);
        for (int i = 0; i < tiles; ++i)
        {
            const int first = i * p.tile_groups;
            p.tiles[before.y + i] = { thread, before.x + first, min(p.tile_groups, groups - first), min(p.tile_groups * GROUP, count - first * GROUP) };
        }
        for (int i = all.y + thread; i < p.most_tiles; i += threads) p.tiles[i] = { 0, 0, 0, 0 };
        for (int i = all.x * GROUP + thread; i < p.most_groups * GROUP; i += threads) p.from[i] = p.route[i] = -1;
        for (int i = count; i < groups * GROUP; ++i) p.from[before.x * GROUP + i] = p.route[before.x * GROUP + i] = -1;
        if (thread < p.experts) counts[thread] = before.x * GROUP;
        __syncthreads();
        for (int i = thread; i < routes; i += threads)
        {
            const int e = expert(i);
            if (e < 0) continue;
            const int slot = atomicAdd(&counts[e], 1);
            p.from[slot] = i / p.used;
            p.route[slot] = i;
        }
    }

    // ---- a prompt --------------------------------------------------------------------------------------------------------------

    constexpr int ROUND_THREADS = 256;

    // Row from[slot] of x in blocks of 32 values: a warp a cell.
    __global__ void round_rows(const float4* x, const std::int32_t* from, char* cells, int K, int groups)
    {
        const int blocks = K / BLOCK, unit = static_cast<int>(blockIdx.x * (blockDim.x / LANES) + (threadIdx.x >> 5));
        if (unit >= groups * blocks) return;
        const int lane = static_cast<int>(threadIdx.x) & 31, g = lane >> 2, t = lane & 3, row = from[unit / blocks * GROUP + g];
        const float4* at = x + static_cast<std::size_t>(row < 0 ? 0 : row) * (K / 4) + unit % blocks * (BLOCK / 4) + t * 2;
        char* cell = cells + static_cast<std::size_t>(unit) * CELL;
        float4 v[STEPS][2];
#pragma unroll
        for (int s = 0; s < STEPS; ++s)
#pragma unroll
            for (int i = 0; i < 2; ++i) v[s][i] = at[s * (STEP / 4) + i];
#pragma unroll
        for (int s = 0; s < STEPS; ++s)
        {
            float peak = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v[s][i].x), fabsf(v[s][i].y)), fmaxf(fabsf(v[s][i].z), fabsf(v[s][i].w))));
            peak = over_lanes<4>(peak);
            const float per = peak > 1e-30f ? 127.0f / peak : 0.0f;
            *reinterpret_cast<uint2*>(cell + (s * GROUP + g) * STEP + t * 8) = make_uint2(codes4(v[s][0], per), codes4(v[s][1], per));
            if (t == 0) reinterpret_cast<float*>(cell + cell_scales<GROUP>)[s * GROUP + g] = peak / 127.0f;
        }
    }

    struct Products
    {
        const Tile* tiles;
        const std::int32_t* route;
        const char* w;
        std::size_t stride;
        const char* cells;              // the tokens' [groups, K / 256, CELL]
        char* made;                     // up: the activations' [groups, M / 256, CELL]
        float* parts;                   // down: [routes, M]
        int K, M;
        float limit;
    };

    // A row's block in a stage, with the 16-byte pieces of device memory that it lies in; not a multiple of 64 bytes, or a warp's 8 rows meet in the same banks.
    template <class W> constexpr int row_bytes = (W::BYTES + 14 + 15) / 16 * 16 % 64 == 0 ? (W::BYTES + 14 + 15) / 16 * 16 + 16 : (W::BYTES + 14 + 15) / 16 * 16;
    template <class W, int kGroups> constexpr int stage_bytes = W::ROWS * row_bytes<W> + kGroups * CELL;
    template <class W, int kGroups> constexpr int prompt_shared = W::TABLE * 4 + 2 * stage_bytes<W, kGroups>;

    // A tile, computed as N groups (at least the ones it has).
    template <class W, bool kUp, int kGroups, int N>
    __device__ __forceinline__ void tile_products(const Products& p, const Tile tile, char* shared)
    {
        constexpr int ROWS = W::ROWS, THREADS = ROWS / WARP_ROWS * LANES;
        const int thread = static_cast<int>(threadIdx.x), lane = thread & 31, g = lane >> 2, t = lane & 3;
        const int row0 = static_cast<int>(blockIdx.x) * ROWS, mine = (thread >> 5) * WARP_ROWS + g, blocks = p.K / BLOCK;
        const char* expert = p.w + tile.expert * p.stride;
        const char* cells = p.cells + static_cast<std::size_t>(tile.group) * blocks * CELL;
        const auto offset = [&](int row, int block) { return (static_cast<std::size_t>(row0 + row) * blocks + block) * W::BYTES; };
        load_table<W>(shared);
        char* stages = shared + W::TABLE * 4;
        const auto copy_block = [&](int b) {
            char* stage = stages + (b & 1) * stage_bytes<W, kGroups>;
            constexpr int PIECES = row_bytes<W> / 16;
            for (int i = thread; i < ROWS * PIECES; i += THREADS)
            {
                const std::size_t at = offset(i / PIECES, b);
                const int slack = static_cast<int>(at & 15), piece = i % PIECES;
                if (piece * 16 < slack + W::BYTES) copy16(stage + i * 16, expert + (at - slack) + piece * 16);
            }
            char* tokens = stage + ROWS * row_bytes<W>;
            for (int i = thread; i < tile.groups * (CELL / 16); i += THREADS)
            {
                const int n = i / (CELL / 16), at = i % (CELL / 16) * 16;
                copy16(tokens + n * CELL + at, cells + (static_cast<std::size_t>(n) * blocks + b) * CELL + at);
            }
            commit();
        };

        float y[N][4];
#pragma unroll
        for (int n = 0; n < N; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) y[n][e] = 0.0f;
        copy_block(0);
        for (int b = 0; b < blocks; ++b)
        {
            if (b + 1 < blocks)
            {
                copy_block(b + 1);
                wait_copies<1>();
            }
            else wait_copies<0>();
            __syncthreads();
            const char* stage = stages + (b & 1) * stage_bytes<W, kGroups>;
            const char* tokens = stage + ROWS * row_bytes<W>;
            Pair<W, !kUp, N> pair;
            pair.open(stage, mine * row_bytes<W> + static_cast<int>(offset(mine, b) & 15), (mine + 8) * row_bytes<W> + static_cast<int>(offset(mine + 8, b) & 15));
#pragma unroll
            for (int s = 0; s < STEPS; ++s)
            {
                uint2 codes[N];
                float2 scales[N];
#pragma unroll
                for (int n = 0; n < N; ++n)
                {
                    const char* cell = tokens + n * CELL;
                    codes[n] = *reinterpret_cast<const uint2*>(cell + (s * GROUP + g) * STEP + t * 8);
                    scales[n] = *reinterpret_cast<const float2*>(cell + cell_scales<GROUP> + (s * GROUP + 2 * t) * 4);
                }
                pair.step(reinterpret_cast<const std::uint32_t*>(shared), s, t, codes, scales, y);
            }
            __syncthreads();   // the stage takes the block after next
        }

        if constexpr (kUp)
        {
            constexpr int SHARE = N > 4 ? 1 : N > 2 ? 2 : N > 1 ? 4 : 8;
            static_assert(kGroups * GROUP * act_token<ROWS> * 4 <= 2 * stage_bytes<W, kGroups>, "the activations take the stages' place");
            auto* act = reinterpret_cast<float*>(stages);
#pragma unroll
            for (int n = 0; n < N; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    const int token = n * GROUP + 2 * t + (e & 1), row = mine + 8 * (e >> 1);
                    act[token * act_token<ROWS> + row / STEP * ACT_BLOCK + row % STEP] = activation(y[n][e], p.limit);
                }
            __syncthreads();
            const std::size_t group_bytes = static_cast<std::size_t>(p.M / BLOCK) * CELL;
            round_activations<GROUP, ROWS, SHARE>(act, p.made + tile.group * group_bytes, group_bytes, row0, tile.tokens);
        }
        else
        {
#pragma unroll
            for (int n = 0; n < N; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    const int slot = n * GROUP + 2 * t + e;
                    if (slot >= tile.tokens) continue;
                    float* to = p.parts + static_cast<std::size_t>(p.route[tile.group * GROUP + slot]) * p.M + row0 + mine;
                    to[0] = y[n][e];
                    to[8] = y[n][2 + e];
                }
        }
    }

    template <class W, bool kUp, int kGroups>
    __global__ void __launch_bounds__(W::ROWS / WARP_ROWS * LANES, 1) prompt_products(const Products p)
    {
        extern __shared__ __align__(16) char shared[];
        const Tile tile = p.tiles[blockIdx.y];
        if (tile.groups == 0) return;
        if (kGroups > 6 && tile.groups > 6) tile_products<W, kUp, kGroups, 8>(p, tile, shared);
        else if (kGroups > 4 && tile.groups > 4) tile_products<W, kUp, kGroups, 6>(p, tile, shared);
        else if (tile.groups > 3) tile_products<W, kUp, kGroups, 4>(p, tile, shared);
        else if (tile.groups > 2) tile_products<W, kUp, kGroups, 3>(p, tile, shared);
        else if (tile.groups > 1) tile_products<W, kUp, kGroups, 2>(p, tile, shared);
        else tile_products<W, kUp, kGroups, 1>(p, tile, shared);
    }

    // ---- the host's side -------------------------------------------------------------------------------------------------

    constexpr int GROUPS = 8;                   // of a prompt's tile
    constexpr int STEP_ROWS = 8;                // a step's rows at most, more are a prompt
    constexpr int MOST_SHARED = 99 * 1024;      // a block's shared memory at most

    constexpr std::size_t aligned(std::size_t n) { return (n + 255) / 256 * 256; }

    // run(the type's format); false for a type without one.
    template <class Run>
    bool with_format(int type, Run run)
    {
        switch (type)
        {
            case GGML_TYPE_IQ1_S:   run(Iq1S{}); return true;
            case GGML_TYPE_IQ2_XXS: run(Iq2Xxs{}); return true;
            case GGML_TYPE_IQ2_XS:  run(Iq2Xs{}); return true;
            case GGML_TYPE_IQ2_S:   run(Iq2S{}); return true;
            case GGML_TYPE_IQ3_XXS: run(Iq3Xxs{}); return true;
            case GGML_TYPE_IQ3_S:   run(Iq3S{}); return true;
            case GGML_TYPE_MXFP4:   run(Mxfp4{}); return true;
            case GGML_TYPE_Q3_K:    run(Q3K{}); return true;
            case GGML_TYPE_Q2_K:    run(Q2K{}); return true;
            default: return false;
        }
    }

    Step step_of(const tsg::RoutedExperts& of, int values)
    {
        Step p{};
        p.up_type = of.up;
        p.down_type = of.down;
        p.hidden = static_cast<int>(of.hidden);
        p.inner = static_cast<int>(of.inner);
        p.used = static_cast<int>(of.used);
        p.values = values;
        return p;
    }

    // Lays the shared memory of a step's block out; its bytes.
    int lay_out(Step& p)
    {
        const int blocks = p.hidden / BLOCK, segment = p.values / BLOCK;
        int bytes = 0;
        const auto take = [&](int n) { const int here = bytes; bytes += (n + 15) / 16 * 16; return here; };
        with_format(p.up_type, [&](auto format) { using W = decltype(format); p.up_table = take(W::TABLE * 4); p.half = ring_bytes(W::BYTES); });
        with_format(p.down_type, [&](auto format) { using W = decltype(format); p.down_table = take(W::TABLE * 4); p.half = std::max(p.half, ring_bytes(W::BYTES)); });
        p.plain = take((blocks + segment) * BLOCK);
        p.scales = take((blocks + segment) * STEPS * 4);
        p.codes = take(codes_bytes(std::max(blocks, segment)));
        p.ring = take(2 * p.half);
        return bytes;
    }

    // How many of the inner activations a block takes: the most that still give nearly every processor of the device a block.
    int step_values(const tsg::RoutedExperts& of, std::int64_t routes, int processors)
    {
        int values = BLOCK;
        for (int more = 2 * BLOCK; more <= 4 * BLOCK && of.inner % more == 0 && of.inner / more * routes >= processors * 9 / 10; more *= 2)
        {
            Step p = step_of(of, more);
            if (lay_out(p) > MOST_SHARED) break;
            values = more;
        }
        return values;
    }

    // Where a node's parts lie in its work memory, and how much of each there is.
    struct Work
    {
        std::size_t tiles, from, route, cells, made, parts, end;
        int groups, most_tiles;
        bool step;                              // each route by itself (route_step)
        int values, unit;                       // its blocks' inner activations, and a partial sum's: a step of one row's, so that no sum depends on the rows

        Work(const tsg::RoutedExperts& of, int processors)
        {
            const std::size_t routes = static_cast<std::size_t>(of.rows * of.used), experts = std::min<std::size_t>(routes, static_cast<std::size_t>(of.experts));
            step = of.rows <= STEP_ROWS || of.alone;
            values = step_values(of, of.rows * of.used, processors);
            unit = step_values(of, of.used, processors);
            groups = static_cast<int>(step ? 0 : (routes + (GROUP - 1) * experts) / GROUP);
            most_tiles = static_cast<int>(step ? 0 : experts + routes / (GROUPS * GROUP));
            const std::size_t slots = static_cast<std::size_t>(groups) * GROUP;
            std::size_t at = 0;
            const auto take = [&](std::size_t n) { const std::size_t here = at; at += aligned(n); return here; };
            tiles = take(most_tiles * sizeof(Tile));
            from = take(slots * sizeof(std::int32_t));
            route = take(slots * sizeof(std::int32_t));
            cells = take(static_cast<std::size_t>(groups) * (of.hidden / BLOCK) * CELL);
            made = take(static_cast<std::size_t>(groups) * (of.inner / BLOCK) * CELL);
            parts = take(routes * (step ? of.inner / unit : 1) * of.hidden * sizeof(float));
            end = at;
        }
    };

    struct Launch
    {
        tsg::RoutedExperts of;
        const float* x;                 // [hidden, rows]
        const std::int32_t* ids;        // [used, rows], ids_row apart
        int ids_row;
        const float* weights;           // [used rows]
        const char *up, *down;
        std::size_t up_stride, down_stride;     // an expert's bytes
        float limit;
        float* out;                     // [hidden, rows]
        char* work;
    };

    template <class Kernel, class Args>
    void launch_shared(Kernel kernel, dim3 grid, int threads, int shared, cudaStream_t stream, const Args& args)
    {
        GGML_ASSERT(shared <= MOST_SHARED);
        // (The limit for good, not this launch's bytes: a captured launch is checked against it later.)
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, MOST_SHARED));
        kernel<<<grid, threads, shared, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }

    void launch_step(const Launch& l, const Work& at, cudaStream_t stream)
    {
        Step p = step_of(l.of, at.values);
        const int shared = lay_out(p);
        p.unit = at.unit / BLOCK;
        p.x = reinterpret_cast<const float4*>(l.x);
        p.ids = l.ids;
        p.ids_row = l.ids_row;
        p.up = l.up;
        p.down = l.down;
        p.up_stride = l.up_stride;
        p.down_stride = l.down_stride;
        p.parts = reinterpret_cast<float*>(l.work + at.parts);
        p.limit = l.limit;
        launch_shared(route_step, dim3(p.inner / p.values, static_cast<int>(l.of.used * l.of.rows)), STEP_THREADS, shared, stream, p);
    }

    void launch_fold(const Launch& l, const Work& at, cudaStream_t stream)
    {
        const int rows = static_cast<int>(l.of.rows), used = static_cast<int>(l.of.used), columns = static_cast<int>(l.of.hidden / 4), ids_row = l.ids_row;
        const auto* parts = reinterpret_cast<const float4*>(l.work + at.parts);
        auto* out = reinterpret_cast<float4*>(l.out);
        if (at.step)
            fold_segments<<<dim3(rows, (columns + LANES - 1) / LANES), used * LANES, used * LANES * sizeof(float4), stream>>>(
                parts, l.weights, l.ids, ids_row, out, columns, static_cast<int>(l.of.inner / at.unit));
        else
        {
            const int threads = std::min(256, (columns + LANES - 1) / LANES * LANES);
            fold_routes<<<dim3(rows, (columns + threads - 1) / threads), threads, 0, stream>>>(parts, l.weights, l.ids, ids_row, out, columns, used);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void launch_prompt(const Launch& l, const Work& at, cudaStream_t stream)
    {
        const int hidden = static_cast<int>(l.of.hidden), inner = static_cast<int>(l.of.inner), units = at.groups * (hidden / BLOCK);
        round_rows<<<(units + ROUND_THREADS / LANES - 1) / (ROUND_THREADS / LANES), ROUND_THREADS, 0, stream>>>(reinterpret_cast<const float4*>(l.x),
            reinterpret_cast<const std::int32_t*>(l.work + at.from), l.work + at.cells, hidden, at.groups);
        CUDA_CHECK(cudaGetLastError());
        Products p{};
        p.tiles = reinterpret_cast<const Tile*>(l.work + at.tiles);
        p.route = reinterpret_cast<const std::int32_t*>(l.work + at.route);
        p.w = l.up;
        p.stride = l.up_stride;
        p.cells = l.work + at.cells;
        p.made = l.work + at.made;
        p.K = hidden;
        p.M = inner;
        p.limit = l.limit;
        with_format(l.of.up, [&](auto format) {
            using W = decltype(format);
            launch_shared(prompt_products<W, true, GROUPS>, dim3(inner / W::ROWS, at.most_tiles), W::ROWS / WARP_ROWS * LANES, prompt_shared<W, GROUPS>, stream, p);
        });
        p.w = l.down;
        p.stride = l.down_stride;
        p.cells = l.work + at.made;
        p.parts = reinterpret_cast<float*>(l.work + at.parts);
        p.K = inner;
        p.M = hidden;
        with_format(l.of.down, [&](auto format) {
            using W = decltype(format);
            launch_shared(prompt_products<W, false, GROUPS>, dim3(hidden / W::ROWS, at.most_tiles), W::ROWS / WARP_ROWS * LANES, prompt_shared<W, GROUPS>, stream, p);
        });
    }

    void launch(const Launch& l, const Work& at, cudaStream_t stream)
    {
        if (at.step) launch_step(l, at, stream);
        else
        {
            Plan plan{};
            plan.ids = l.ids;
            plan.ids_row = l.ids_row;
            plan.rows = static_cast<int>(l.of.rows);
            plan.used = static_cast<int>(l.of.used);
            plan.experts = static_cast<int>(l.of.experts);
            plan.tile_groups = GROUPS;
            plan.most_tiles = at.most_tiles;
            plan.most_groups = at.groups;
            plan.tiles = reinterpret_cast<Tile*>(l.work + at.tiles);
            plan.from = reinterpret_cast<std::int32_t*>(l.work + at.from);
            plan.route = reinterpret_cast<std::int32_t*>(l.work + at.route);
            plan_routes<<<1, std::max(64, (plan.experts + LANES - 1) / LANES * LANES), 0, stream>>>(plan);
            CUDA_CHECK(cudaGetLastError());
            launch_prompt(l, at, stream);
        }
        launch_fold(l, at, stream);
    }

    int device_of(const ggml_backend* backend) { return static_cast<const ggml_backend_cuda_context*>(backend->context)->device; }

    int processors_of(int device)
    {
        int processors = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, tsg_cuda_ordinal(device)));
        return processors;
    }
}

namespace tsg
{
bool cuda_routed_experts_take(ggml_backend* backend, const RoutedExperts& of)
{
    const auto whole = [](std::int64_t n, std::int64_t most) { return n > 0 && n <= most && n % BLOCK == 0; };
    if (!whole(of.hidden, 4 * BLOCK) || !whole(of.inner, 128 * BLOCK) || of.used < 1 || of.used > LANES || of.experts < 1 || of.experts > MOST_EXPERTS || of.rows < 1
        || of.rows * of.used > (1 << 21))       // (a grid has at most 65,535 tiles)
        return false;
    // Tensor cores and asynchronous copies, for which the code compiled for older architectures has stubs.
    if (!ampere_mma_available(ggml_cuda_info().devices[device_of(backend)].cc)) return false;
    const auto known = [](auto) {};
    if (!with_format(of.up, known) || !with_format(of.down, known)) return false;
    Step p = step_of(of, BLOCK);
    return lay_out(p) <= MOST_SHARED;
}

std::int64_t cuda_routed_experts_work_rows(ggml_backend* backend, const RoutedExperts& of)
{
    const std::size_t row = static_cast<std::size_t>(of.hidden) * sizeof(float);
    return static_cast<std::int64_t>((Work(of, processors_of(device_of(backend))).end + 255 + row - 1) / row);     // (255: the parts start at a multiple of 256)
}

void cuda_routed_experts_run(ggml_tensor* node, ggml_backend* backend)
{
    const int device = device_of(backend);
    CUDA_CHECK(tsg_cuda_set_device(device));
    const cudaStream_t stream = static_cast<ggml_backend_cuda_context*>(backend->context)->stream(device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, node->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    GGML_ASSERT(desc != nullptr && desc->kind == TSG_ROUTED_EXPERTS);
    const ggml_tensor *x = node->src[0], *ids = node->src[1], *weights = node->src[2], *up = node->src[3], *down = node->src[4];
    Launch l{};
    l.of.hidden = up->ne[0];
    l.of.inner = up->ne[1];
    l.of.experts = up->ne[2];
    l.of.rows = ids->ne[1];
    l.of.used = ids->ne[0];
    l.of.up = up->type;
    l.of.down = down->type;
    l.of.alone = desc->i0 != 0;
    GGML_ASSERT(node->type == GGML_TYPE_F32 && node->ne[0] == l.of.hidden && reinterpret_cast<std::uintptr_t>(x->data) % sizeof(float4) == 0
                && reinterpret_cast<std::uintptr_t>(node->data) % sizeof(float4) == 0);
    l.x = static_cast<const float*>(x->data);
    l.ids = static_cast<const std::int32_t*>(ids->data);
    l.ids_row = static_cast<int>(ids->nb[1] / sizeof(std::int32_t));
    l.weights = static_cast<const float*>(weights->data);
    l.up = static_cast<const char*>(up->data);
    l.down = static_cast<const char*>(down->data);
    l.up_stride = up->nb[2];
    l.down_stride = down->nb[2];
    l.limit = desc->f0;
    l.out = static_cast<float*>(node->data);
    char* behind = reinterpret_cast<char*>(l.out + l.of.hidden * l.of.rows);
    l.work = behind + (256 - reinterpret_cast<std::uintptr_t>(behind) % 256) % 256;
    const Work at(l.of, processors_of(device));
    GGML_ASSERT(l.work + at.end <= static_cast<char*>(node->data) + ggml_nbytes(node));
    launch(l, at, stream);
}
} // namespace tsg
#endif
