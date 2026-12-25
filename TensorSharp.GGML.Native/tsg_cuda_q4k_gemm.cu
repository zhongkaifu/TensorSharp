// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Large Q4_K projections on cuBLAS BF16 tensor cores.
//
// MiniMax-H3's DiT multiplies 20,511 tokens (480x864x158) by 19.3 B Q4_K weights
// every denoising step. ggml-cuda runs those on MMQ (int8 tensor cores over q8_1
// activations) at about 52 TOPS where cuBLAS ran a BF16 GEMM of the same shape at
// about 89 TFLOP/s on the same GPU. For a matmul this wide, re-expanding the weights
// on every call costs little: the fused qkv projection (21,504 x 5,376) dequantizes
// in about 1 ms against a ~55 ms GEMM. So the weights stay Q4_K in memory, and each
// call
//   1. dequantizes the Q4_K rows to BF16 into scratch (exactly ggml's
//      dequantize_row_q4_K arithmetic in F32, rounded to BF16),
//   2. narrows the F32 activations to BF16 (BF16 keeps F32's exponent range, so
//      H3's unbounded activations cannot overflow as they could in F16), and
//   3. runs one cublasGemmEx with F32 accumulation and an F32 result.
//
// Numerics differ from MMQ, which rounds activations to 8-bit q8_1 blocks: BF16
// keeps 8 significant bits per element instead of per 32-element block. The
// caller (graph_compute_offload) decides which nodes take this route;
// TS_H3_CUBLAS_MATMUL=0 keeps them on ggml.
//
// TS_H3_FP8_MATMUL=1 multiplies FP8 (E4M3) operands through cuBLASLt instead, on GPUs
// that have such a kernel: one byte per element in place of two, at about twice the
// BF16 GEMM's rate. It is opt-in because it changes the result: E4M3 keeps 4
// significant bits, and on this model's projections the product came out 27 to 37 dB
// (31 on average) above its own rounding error. See fp8_gemm.
//
// --diffusion-products int8 multiplies 8-bit integers instead, which a GPU without FP8
// kernels (sm_80: A100, RTX 30, A40) has tensor cores for as well: each weight row and
// each token's activations are rounded to int8 against their own peak, the product
// accumulates exactly in int32 and is scaled back to F32 in the same kernel
// (tsg_cuda_int8_mma.cuh). Q4_K, Q6_K and BF16 weights take it; a LoRA'd projection's
// update stays unmerged, in BF16, inside that kernel (int8_lora_gemm). It is opt-in for
// the same reason: the result changes. See int8_gemm.
#if defined(TSG_GGML_USE_CUDA)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

// cuBLASLt has taken FP8 operands (CUDA_R_8F_E4M3) since CUDA 11.8.
#if CUBLAS_VER_MAJOR >= 12
#include <cublasLt.h>
#define TSG_CUDA_FP8_GEMM 1
#endif

#include "tsg_cuda_stage_profile.h"
#include "tsg_cuda_int8_scale.h"
#include "tsg_cuda_int8_mma.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

// ggml's block_q4_K (ggml-common.h): 256 weights in 144 bytes.
struct BlockQ4K
{
    __half d;               // super-block scale for the 6-bit scales
    __half dmin;            // super-block scale for the 6-bit mins
    uint8_t scales[12];     // 8 (scale, min) pairs, 6 bits each
    uint8_t qs[128];        // 256 4-bit quants
};
static_assert(sizeof(BlockQ4K) == 144, "block_q4_K layout");

// The two weights of quant byte b (0..127) of block blk, in F32: byte b holds weight l
// of 64-chunk j in its low nibble and weight 32 + l in its high nibble (b = 32 j + l).
// `lo` belongs at element `at` of the row-major weight and `hi` at `at + 32`. With
// `delta` (an F32 [N, K] LoRA update, up * down), both are the merged weight.
__device__ __forceinline__ void q4k_pair(const BlockQ4K* __restrict__ w, const float* __restrict__ delta,
                                         long long blk, int b, long long& at, float& lo, float& hi)
{
    const int j = b >> 5;               // 64-weight chunk
    const int l = b & 31;
    const BlockQ4K& x = w[blk];
    const float d = __half2float(x.d);
    const float dmin = __half2float(x.dmin);
    const uint8_t* q = x.scales;
    // get_scale_min_k4 for sub-blocks 2j (low nibbles) and 2j + 1 (high nibbles).
    auto scale_min = [&](int s, uint8_t& sc, uint8_t& m) {
        if (s < 4) { sc = q[s] & 63; m = q[s + 4] & 63; }
        else { sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
    };
    uint8_t sc0, m0, sc1, m1;
    scale_min(2 * j, sc0, m0);
    scale_min(2 * j + 1, sc1, m1);
    const uint8_t v = x.qs[b];
    const float d1 = d * sc0, mm1 = dmin * m0;
    const float d2 = d * sc1, mm2 = dmin * m1;
    const long long base = blk * 256 + j * 64;
    lo = d1 * (v & 0xF) - mm1;
    hi = d2 * (v >> 4) - mm2;
    if (delta != nullptr) { lo += delta[base + l]; hi += delta[base + 32 + l]; }
    at = base + l;
}

// One thread per quant byte; the merged weight is rounded to BF16 once.
__global__ void dequant_q4k_bf16(const BlockQ4K* __restrict__ w, const float* __restrict__ delta,
                                 __nv_bfloat16* __restrict__ out, long long blocks)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    long long at;
    float lo, hi;
    q4k_pair(w, delta, blk, threadIdx.x, at, lo, hi);
    out[at] = __float2bfloat16_rn(lo);
    out[at + 32] = __float2bfloat16_rn(hi);
}

// ggml's block_q6_K (ggml-common.h): 256 weights in 210 bytes, unaligned: the low
// four bits of each quant (128 bytes), the high two (64), sixteen int8 scales and the
// F16 super-block scale. Read as bytes.
enum : int { kQ6KBytes = 210, kQ6KHigh = 128, kQ6KScales = 192, kQ6KD = 208 };

// ggml's dequantize_row_q6_K in F32, rounded to BF16 once. One thread per (half, l)
// of a block writes that position's four weights.
__global__ void dequant_q6k_bf16(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out, long long blocks)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    const uint8_t* __restrict__ b = w + blk * kQ6KBytes;
    const int half = threadIdx.x >> 5;      // 128 weights each
    const int l = threadIdx.x & 31;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + kQ6KHigh + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + kQ6KScales) + 8 * half;
    const float d = __half2float(__ushort_as_half((unsigned short) (b[kQ6KD] | (b[kQ6KD + 1] << 8))));
    const int is = l >> 4;
    const int h = qh[l];
    const int q1 = (int) ((ql[l] & 0xF) | ((h & 3) << 4)) - 32;
    const int q2 = (int) ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
    const int q3 = (int) ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
    const int q4 = (int) ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
    __nv_bfloat16* __restrict__ y = out + blk * 256 + 128 * half + l;
    y[0] = __float2bfloat16_rn(d * sc[is] * q1);
    y[32] = __float2bfloat16_rn(d * sc[is + 2] * q2);
    y[64] = __float2bfloat16_rn(d * sc[is + 4] * q3);
    y[96] = __float2bfloat16_rn(d * sc[is + 6] * q4);
}

// dequant_q6k_bf16 into rows of ld (>= K): block blk of row blk / blocksPerRow.
__global__ void dequant_q6k_bf16_ld(const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out, long long blocks,
                                    long long blocksPerRow, long long ld)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    const uint8_t* __restrict__ b = w + blk * kQ6KBytes;
    const int half = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + kQ6KHigh + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + kQ6KScales) + 8 * half;
    const float d = __half2float(__ushort_as_half((unsigned short) (b[kQ6KD] | (b[kQ6KD + 1] << 8))));
    const int is = l >> 4;
    const int h = qh[l];
    const int q1 = (int) ((ql[l] & 0xF) | ((h & 3) << 4)) - 32;
    const int q2 = (int) ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
    const int q3 = (int) ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
    const int q4 = (int) ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
    const long long row = blk / blocksPerRow, k = (blk - row * blocksPerRow) * 256;
    __nv_bfloat16* __restrict__ y = out + row * ld + k + 128 * half + l;
    y[0] = __float2bfloat16_rn(d * sc[is] * q1);
    y[32] = __float2bfloat16_rn(d * sc[is + 2] * q2);
    y[64] = __float2bfloat16_rn(d * sc[is + 4] * q3);
    y[96] = __float2bfloat16_rn(d * sc[is + 6] * q4);
}

// ggml's block_q5_K (ggml-common.h): 256 weights in 176 bytes: Q4_K's two F16 super-block scales and twelve bytes of
// 6-bit (scale, min) pairs, then the quants' fifth bits (32 bytes) and their low nibbles (128).
struct BlockQ5K
{
    __half d;
    __half dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5K) == 176, "block_q5_K layout");

// The two weights of quant byte b (0..127) of block blk, in F32 (ggml's dequantize_row_q5_K): byte b = 32 j + l holds
// weight l of 64-chunk j in its low nibble and weight 32 + l in its high nibble, and bits 2 j and 2 j + 1 of qh[l] are
// their fifth bits. `lo` belongs at element `at` of the row-major weight and `hi` at `at + 32`.
__device__ __forceinline__ void q5k_pair(const BlockQ5K* __restrict__ w, long long blk, int b, long long& at, float& lo,
                                         float& hi)
{
    const int j = b >> 5;
    const int l = b & 31;
    const BlockQ5K& x = w[blk];
    const float d = __half2float(x.d);
    const float dmin = __half2float(x.dmin);
    const uint8_t* q = x.scales;
    auto scale_min = [&](int s, uint8_t& sc, uint8_t& m) {
        if (s < 4) { sc = q[s] & 63; m = q[s + 4] & 63; }
        else { sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
    };
    uint8_t sc0, m0, sc1, m1;
    scale_min(2 * j, sc0, m0);
    scale_min(2 * j + 1, sc1, m1);
    const uint8_t v = x.qs[b];
    const int h = x.qh[l] >> (2 * j);
    const float d1 = d * sc0, mm1 = dmin * m0;
    const float d2 = d * sc1, mm2 = dmin * m1;
    lo = d1 * ((v & 0xF) + ((h & 1) << 4)) - mm1;
    hi = d2 * ((v >> 4) + ((h & 2) << 3)) - mm2;
    at = blk * 256 + j * 64 + l;
}

// One thread per quant byte; each weight is rounded to BF16 once.
__global__ void dequant_q5k_bf16(const BlockQ5K* __restrict__ w, __nv_bfloat16* __restrict__ out, long long blocks)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    long long at;
    float lo, hi;
    q5k_pair(w, blk, threadIdx.x, at, lo, hi);
    out[at] = __float2bfloat16_rn(lo);
    out[at + 32] = __float2bfloat16_rn(hi);
}

// ---- the F32 reference products (TS_H3_CUDA_F32_PRODUCTS, tsg_cuda_quant_gemm_f32): the same weights, not rounded ----

__global__ void dequant_q4k_f32(const BlockQ4K* __restrict__ w, float* __restrict__ out, long long blocks)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    long long at;
    float lo, hi;
    q4k_pair(w, nullptr, blk, threadIdx.x, at, lo, hi);
    out[at] = lo;
    out[at + 32] = hi;
}

__global__ void dequant_q5k_f32(const BlockQ5K* __restrict__ w, float* __restrict__ out, long long blocks)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    long long at;
    float lo, hi;
    q5k_pair(w, blk, threadIdx.x, at, lo, hi);
    out[at] = lo;
    out[at + 32] = hi;
}

// dequant_q6k_bf16's values, not rounded.
__global__ void dequant_q6k_f32(const uint8_t* __restrict__ w, float* __restrict__ out, long long blocks)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    const uint8_t* __restrict__ b = w + blk * kQ6KBytes;
    const int half = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + kQ6KHigh + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + kQ6KScales) + 8 * half;
    const float d = __half2float(__ushort_as_half((unsigned short) (b[kQ6KD] | (b[kQ6KD + 1] << 8))));
    const int is = l >> 4;
    const int h = qh[l];
    const int q1 = (int) ((ql[l] & 0xF) | ((h & 3) << 4)) - 32;
    const int q2 = (int) ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
    const int q3 = (int) ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
    const int q4 = (int) ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
    float* __restrict__ y = out + blk * 256 + 128 * half + l;
    y[0] = d * sc[is] * q1;
    y[32] = d * sc[is + 2] * q2;
    y[64] = d * sc[is + 4] * q3;
    y[96] = d * sc[is + 6] * q4;
}

// ggml's block_q8_0 (ggml-common.h): 32 weights in 34 bytes, an F16 scale and 32 int8 quants. One thread per weight.
__global__ void dequant_q8_0_f32(const uint8_t* __restrict__ w, float* __restrict__ out, long long blocks)
{
    const long long blk = (long long) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= blocks) return;
    const uint8_t* __restrict__ b = w + blk * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (b[0] | (b[1] << 8))));
    const int l = threadIdx.x & 31;
    out[blk * 32 + l] = d * (float) static_cast<int8_t>(b[2 + l]);
}

__global__ void narrow_rows_bf16(const float* __restrict__ x, long long row_stride, __nv_bfloat16* __restrict__ out,
                                 long long cols, long long rows)
{
    const long long n = cols * rows;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        out[i] = __float2bfloat16_rn(x[r * row_stride + c]);
    }
}

// fc2's input straight from fc1's output: each row holds [gate | value], `cols`
// each, and the activation is ggml-cuda's SwiGLU, silu(gate) * value with
// silu(x) = x / (1 + expf(-x)), computed in F32 and rounded to BF16 once. This
// replaces the graph's GGML_OP_GLU node and its F32 [cols, rows] result.
__global__ void narrow_swiglu_bf16(const float* __restrict__ gv, long long row_stride, __nv_bfloat16* __restrict__ out,
                                   long long cols, long long rows)
{
    const long long n = cols * rows;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        const float g = gv[r * row_stride + c];
        const float v = gv[r * row_stride + cols + c];
        out[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * v);
    }
}

// ---- the unmerged LoRA route (tsg_cuda_lora_gemm_bf16): rows of `ld` elements, the first `cols` the base operand's ----

// Q4_K rows dequantized to BF16 at a row stride of ld (>= K): the K-concatenated weight [W | up] keeps W's row first.
__global__ void dequant_q4k_bf16_ld(const BlockQ4K* __restrict__ w, __nv_bfloat16* __restrict__ out, long long blocks,
                                    long long blocksPerRow, long long ld)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    long long at;
    float lo, hi;
    q4k_pair(w, nullptr, blk, threadIdx.x, at, lo, hi);
    const long long row = blk / blocksPerRow, k = at - row * blocksPerRow * 256;
    out[row * ld + k] = __float2bfloat16_rn(lo);
    out[row * ld + k + 32] = __float2bfloat16_rn(hi);
}

// One element a thread: x (or SwiGLU of its [gate | value] rows) narrowed to BF16 into rows of ld.
__global__ void narrow_rows_bf16_ld(const float* __restrict__ x, long long row_stride, int swiglu,
                                    __nv_bfloat16* __restrict__ out, long long ld, long long cols, long long rows)
{
    const long long n = cols * rows;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        float v;
        if (swiglu)
        {
            const float g = x[r * row_stride + c];
            v = (g / (1.0f + expf(-g))) * x[r * row_stride + cols + c];
        }
        else
            v = x[r * row_stride + c];
        out[r * ld + c] = __float2bfloat16_rn(v);
    }
}

// An F16 or F32 matrix of rows x cols (row-major, `src_ld` apart) to BF16 at `dst` (rows `dst_ld` apart).
__global__ void factor_bf16(const void* __restrict__ src, int f32, long long src_ld, __nv_bfloat16* __restrict__ dst,
                            long long dst_ld, long long cols, long long rows)
{
    const long long n = cols * rows;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        const float v = f32 ? static_cast<const float*>(src)[r * src_ld + c]
                            : __half2float(static_cast<const __half*>(src)[r * src_ld + c]);
        dst[r * dst_ld + c] = __float2bfloat16_rn(v);
    }
}

// The extension columns [K, K + R) of every weight row: part p's up row where the row is in p's slot, else 0.
__global__ void lora_ext_bf16(__nv_bfloat16* __restrict__ wb, long long ld, long long K, long long R, long long N,
                              const __nv_bfloat16* __restrict__ ups, const long long* __restrict__ meta, int nparts)
{
    // meta per part: row offset, rows, column offset (in [0, R)), rank, the part's first up element in `ups`.
    const long long n = R * N;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long row = i / R, c = i - row * R;
        float v = 0.0f;
        for (int p = 0; p < nparts; p++)
        {
            const long long* m = meta + 5 * p;
            if (c >= m[2] && c < m[2] + m[3] && row >= m[0] && row < m[0] + m[1])
                v = __bfloat162float(ups[m[4] + (row - m[0]) * m[3] + (c - m[2])]);
        }
        wb[row * ld + K + c] = __float2bfloat16_rn(v);
    }
}

// F16 narrowing for the video VAE's F16 projections, optionally adding a bias, or
// (swiglu) SwiGLU of [gate | value] rows with their bias: the F16 input ggml-cuda's
// own cuBLAS path for an F16 weight converts its F32 activations to.
__global__ void narrow_rows_f16(const float* __restrict__ x, long long row_stride, const float* __restrict__ bias,
                                int swiglu, __half* __restrict__ out, long long cols, long long rows)
{
    const long long n = cols * rows;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        float v;
        if (swiglu)
        {
            float g = x[r * row_stride + c];
            float u = x[r * row_stride + cols + c];
            if (bias != nullptr) { g = __fadd_rn(g, bias[c]); u = __fadd_rn(u, bias[cols + c]); }
            v = (g / (1.0f + expf(-g))) * u;
        }
        else
        {
            v = x[r * row_stride + c];
            if (bias != nullptr) v = __fadd_rn(v, bias[c]);
        }
        out[i] = __float2half_rn(v);
    }
}

#if defined(TSG_CUDA_FP8_GEMM)

// F32 to FP8 E4M3 (sign, 4 exponent bits biased by 7, 3 mantissa bits; no infinities,
// largest value 448), round to nearest even, saturating. An F32's top 12 bits below
// the sign are its exponent and 3 mantissa bits, so a normal code is those bits less
// 8 * (127 - 7) after rounding at bit 20; what rounds below the smallest normal
// (2^-6) is a subnormal, a multiple of 2^-9.
__device__ __forceinline__ uint8_t e4m3_rn(float v)
{
    const uint32_t bits = __float_as_uint(v), u = bits & 0x7FFFFFFFu;
    uint32_t code;
    if (u >= 0x43E00000u) code = 0x7E;      // 448 and above
    else
    {
        const uint32_t r = (u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20;
        code = r >= 968u ? r - 960u : (uint32_t) __float2int_rn(__uint_as_float(u) * 512.0f);
    }
    return (uint8_t) (code | ((bits >> 31) << 7));
}

// Magnitudes order like their bit patterns, and Inf or NaN sorts above every finite
// value, so the largest pattern seen says both how to scale an operand and whether it
// can be scaled at all.
__device__ __forceinline__ uint32_t magnitude_bits(float v) { return __float_as_uint(v) & 0x7FFFFFFFu; }

__device__ __forceinline__ void raise_peak(uint32_t* peak, uint32_t u)
{
    if (peak != nullptr && u > *peak) atomicMax(peak, u);
}

// dequant_q4k_bf16 with the merged weight times `scale` rounded to E4M3. `peak`
// (optional) collects the largest unscaled magnitude.
__global__ void dequant_q4k_e4m3(const BlockQ4K* __restrict__ w, const float* __restrict__ delta,
                                 uint8_t* __restrict__ out, long long blocks, float scale, uint32_t* peak)
{
    const long long blk = blockIdx.x;
    if (blk >= blocks) return;
    long long at;
    float lo, hi;
    q4k_pair(w, delta, blk, threadIdx.x, at, lo, hi);
    out[at] = e4m3_rn(lo * scale);
    out[at + 32] = e4m3_rn(hi * scale);
    const uint32_t a = magnitude_bits(lo), b = magnitude_bits(hi);
    raise_peak(peak, a > b ? a : b);
}

// narrow_rows_bf16 or (swiglu) narrow_swiglu_bf16 with the activation times `scale`
// rounded to E4M3, `bias` (optional) added first as narrow_rows_f16 adds it. `peak`
// (optional) collects the largest unscaled magnitude.
__global__ void narrow_rows_e4m3(const float* __restrict__ x, long long row_stride, const float* __restrict__ bias,
                                 int swiglu, uint8_t* __restrict__ out, long long cols, long long rows, float scale,
                                 uint32_t* peak)
{
    const long long n = cols * rows;
    uint32_t top = 0;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        float v = x[r * row_stride + c];
        if (swiglu)
        {
            float u = x[r * row_stride + cols + c];
            if (bias != nullptr) { v = __fadd_rn(v, bias[c]); u = __fadd_rn(u, bias[cols + c]); }
            v = (v / (1.0f + expf(-v))) * u;
        }
        else if (bias != nullptr) v = __fadd_rn(v, bias[c]);
        out[i] = e4m3_rn(v * scale);
        const uint32_t a = magnitude_bits(v);
        if (a > top) top = a;
    }
    raise_peak(peak, top);
}

// An F16 weight times `scale` rounded to E4M3. `peak` (optional) collects the largest
// unscaled magnitude.
__global__ void encode_f16_e4m3(const __half* __restrict__ w, uint8_t* __restrict__ out, long long n, float scale,
                                uint32_t* peak)
{
    uint32_t top = 0;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const float v = __half2float(w[i]);
        out[i] = e4m3_rn(v * scale);
        const uint32_t a = magnitude_bits(v);
        if (a > top) top = a;
    }
    raise_peak(peak, top);
}

// ---- INT8 (--diffusion-products int8, TS_DIFFUSION_PRODUCTS) ----

// v, already scaled so that the operand's peak is 127, rounded to int8.
__device__ __forceinline__ int8_t i8_rn(float v)
{
    return (int8_t) (int) fminf(fmaxf(rintf(v), -127.0f), 127.0f);
}

// 127 / peak rounded as IEEE division rounds it (this file builds with --use_fast_math, whose `/` is approximate), or 0
// for a row of zeros or one whose peak is not finite: the definition's inverse (MetalWideInt8Tests' reference).
__device__ __forceinline__ float i8_inv(float peak)
{
    return peak > 0.0f && peak <= 3.0e38f ? __fdiv_rn(127.0f, peak) : 0.0f;
}

// Row n of the merged weight rounded to int8 against its largest magnitude, which
// rowpeak[n] receives as F32 bits. One block per row: its threads find the peak over
// the row's quant bytes (q4k_pair, as dequant_q4k_bf16 reads them), then round.
__global__ void dequant_q4k_rows_i8(const BlockQ4K* __restrict__ w, const float* __restrict__ delta,
                                    int8_t* __restrict__ out, uint32_t* __restrict__ rowpeak, long long rows,
                                    int blocksPerRow)
{
    __shared__ float top[256];
    const long long n = blockIdx.x;
    if (n >= rows) return;
    const long long first = n * blocksPerRow;
    const int pairs = blocksPerRow * 128;
    long long at;
    float lo, hi;
    float m = 0.0f;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        q4k_pair(w, delta, first + (i >> 7), i & 127, at, lo, hi);
        m = fmaxf(m, fmaxf(fabsf(lo), fabsf(hi)));
    }
    top[threadIdx.x] = m;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1)
    {
        if (threadIdx.x < half) top[threadIdx.x] = fmaxf(top[threadIdx.x], top[threadIdx.x + half]);
        __syncthreads();
    }
    const float peak = top[0];
    if (threadIdx.x == 0) rowpeak[n] = __float_as_uint(peak);
    const float inv = i8_inv(peak);
    for (int i = threadIdx.x; i < pairs; i += blockDim.x)
    {
        q4k_pair(w, delta, first + (i >> 7), i & 127, at, lo, hi);
        out[at] = i8_rn(lo * inv);
        out[at + 32] = i8_rn(hi * inv);
    }
}

// dequant_q4k_rows_i8 for a BF16 weight (MiniMax-H3-Image's DiT, read as released):
// row n rounded to int8 against its largest magnitude, which rowpeak[n] receives as
// F32 bits. One block per row.
__global__ void bf16_rows_i8(const __nv_bfloat16* __restrict__ w, int8_t* __restrict__ out,
                             uint32_t* __restrict__ rowpeak, long long rows, long long cols)
{
    __shared__ float top[256];
    const long long n = blockIdx.x;
    if (n >= rows) return;
    const __nv_bfloat16* __restrict__ row = w + n * cols;
    float m = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(row[c])));
    top[threadIdx.x] = m;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1)
    {
        if (threadIdx.x < half) top[threadIdx.x] = fmaxf(top[threadIdx.x], top[threadIdx.x + half]);
        __syncthreads();
    }
    const float peak = top[0];
    if (threadIdx.x == 0) rowpeak[n] = __float_as_uint(peak);
    const float inv = i8_inv(peak);
    int8_t* __restrict__ o = out + n * cols;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) o[c] = i8_rn(__bfloat162float(row[c]) * inv);
}

// dequant_q4k_rows_i8 for a Q6_K weight (the tensors a Q4_K_M file keeps at six bits): row n as ggml's
// dequantize_row_q6_K computes it in F32 ((d * scale) * q, as dequant_q6k_bf16), rounded to int8 against its largest
// magnitude, which rowpeak[n] receives as F32 bits. One block per row; each (block, half, l) position holds four weights.
__device__ __forceinline__ void q6k_quad(const uint8_t* __restrict__ w, long long blk, int pos, long long& at, float (&v)[4])
{
    const uint8_t* __restrict__ b = w + blk * kQ6KBytes;
    const int half = pos >> 5, l = pos & 31;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + kQ6KHigh + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + kQ6KScales) + 8 * half;
    const float d = __half2float(__ushort_as_half((unsigned short) (b[kQ6KD] | (b[kQ6KD + 1] << 8))));
    const int is = l >> 4;
    const int h = qh[l];
    const int q1 = (int) ((ql[l] & 0xF) | ((h & 3) << 4)) - 32;
    const int q2 = (int) ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
    const int q3 = (int) ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
    const int q4 = (int) ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
    v[0] = d * sc[is] * q1;
    v[1] = d * sc[is + 2] * q2;
    v[2] = d * sc[is + 4] * q3;
    v[3] = d * sc[is + 6] * q4;
    at = blk * 256 + 128 * half + l;     // v[i] belongs at at + 32 i
}

__global__ void dequant_q6k_rows_i8(const uint8_t* __restrict__ w, int8_t* __restrict__ out, uint32_t* __restrict__ rowpeak,
                                    long long rows, int blocksPerRow)
{
    __shared__ float top[256];
    const long long n = blockIdx.x;
    if (n >= rows) return;
    const long long first = n * blocksPerRow;
    const int quads = blocksPerRow * 64;
    long long at;
    float v[4];
    float m = 0.0f;
    for (int i = threadIdx.x; i < quads; i += blockDim.x)
    {
        q6k_quad(w, first + (i >> 6), i & 63, at, v);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    top[threadIdx.x] = m;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1)
    {
        if (threadIdx.x < half) top[threadIdx.x] = fmaxf(top[threadIdx.x], top[threadIdx.x + half]);
        __syncthreads();
    }
    const float peak = top[0];
    if (threadIdx.x == 0) rowpeak[n] = __float_as_uint(peak);
    const float inv = i8_inv(peak);
    for (int i = threadIdx.x; i < quads; i += blockDim.x)
    {
        q6k_quad(w, first + (i >> 6), i & 63, at, v);
#pragma unroll
        for (int j = 0; j < 4; j++) out[at + 32 * j] = i8_rn(v[j] * inv);
    }
}

// narrow_rows_bf16 or (swiglu) narrow_swiglu_bf16 with each token's activations rounded
// to int8 against the token's own peak, which tokpeak[r] receives as F32 bits. One
// block per token: its threads find the peak, then round.
//
// x is F32 or, with srcRow and srcTok, the int32 sums an int8 GEMM left there
// (tsg_cuda_int8_scale.h). With `keep` the token's values wait in shared memory between
// the two loops (the launch gives the block room for them), so the row is read and its
// SwiGLU evaluated once; without it they are computed again. The values are the same
// either way.
//
// `copy` (optional) receives the values themselves narrowed to BF16 (rows of cols): the LoRA shrink's operand on the
// int8 route with an unmerged update (int8_lora_gemm), as narrow_rows_bf16_ld would have written it.
__global__ void quant_rows_i8(const float* __restrict__ x, long long row_stride, const float* __restrict__ bias,
                              int swiglu, const uint32_t* __restrict__ srcRow, const uint32_t* __restrict__ srcTok,
                              int keep, int8_t* __restrict__ out, uint32_t* __restrict__ tokpeak, long long cols,
                              long long rows, __nv_bfloat16* __restrict__ copy)
{
    extern __shared__ float smem[];
    float* top = smem;                      // blockDim.x slots
    float* kept = smem + blockDim.x;        // cols slots when keep
    const long long r = blockIdx.x;
    if (r >= rows) return;
    const float* __restrict__ row = x + r * row_stride;
    const float sx = srcTok != nullptr ? tsg_int8_token_scale(srcTok[r]) : 0.0f;
    // As narrow_rows_f16 reads them: the bias, when given, is added before the SwiGLU.
    auto value = [&](long long c) {
        float g = tsg_int8_product(row, c, srcRow, 0, sx);
        if (bias != nullptr) g = __fadd_rn(g, bias[c]);
        if (!swiglu) return g;
        float u = tsg_int8_product(row, cols + c, srcRow, 0, sx);
        if (bias != nullptr) u = __fadd_rn(u, bias[cols + c]);
        return (g / (1.0f + expf(-g))) * u;
    };
    float m = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x)
    {
        const float v = value(c);
        if (keep) kept[c] = v;
        m = fmaxf(m, fabsf(v));
    }
    top[threadIdx.x] = m;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1)
    {
        if (threadIdx.x < half) top[threadIdx.x] = fmaxf(top[threadIdx.x], top[threadIdx.x + half]);
        __syncthreads();
    }
    const float peak = top[0];
    if (threadIdx.x == 0) tokpeak[r] = __float_as_uint(peak);
    const float inv = i8_inv(peak);
    int8_t* __restrict__ o = out + r * cols;
    __nv_bfloat16* __restrict__ b = copy != nullptr ? copy + r * cols : nullptr;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x)
    {
        const float v = keep ? kept[c] : value(c);
        o[c] = i8_rn(v * inv);
        if (b != nullptr) b[c] = __float2bfloat16_rn(v);
    }
}

// Row n of an F16 weight (K halves at n * K) rounded to int8 against its largest
// magnitude, which rowpeak[n] receives as F32 bits. One block per row.
__global__ void encode_f16_rows_i8(const __half* __restrict__ w, int8_t* __restrict__ out,
                                   uint32_t* __restrict__ rowpeak, long long cols, long long rows)
{
    __shared__ float top[256];
    const long long n = blockIdx.x;
    if (n >= rows) return;
    const __half* __restrict__ row = w + n * cols;
    float m = 0.0f;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, fabsf(__half2float(row[c])));
    top[threadIdx.x] = m;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1)
    {
        if (threadIdx.x < half) top[threadIdx.x] = fmaxf(top[threadIdx.x], top[threadIdx.x + half]);
        __syncthreads();
    }
    const float peak = top[0];
    if (threadIdx.x == 0) rowpeak[n] = __float_as_uint(peak);
    const float inv = i8_inv(peak);
    int8_t* __restrict__ o = out + n * cols;
    for (long long c = threadIdx.x; c < cols; c += blockDim.x) o[c] = i8_rn(__half2float(row[c]) * inv);
}

// The int32 products in dst, in place, to F32: element (n, t) times the two scales its
// operands were divided by. One block per token.
__global__ void scale_i32_f32(float* __restrict__ dst, long long ld, const uint32_t* __restrict__ rowpeak,
                              const uint32_t* __restrict__ tokpeak, long long N, long long T)
{
    const long long t = blockIdx.x;
    if (t >= T) return;
    float* col = dst + t * ld;
    const float sx = tsg_int8_token_scale(tokpeak[t]);
    for (long long n = threadIdx.x; n < N; n += blockDim.x) col[n] = tsg_int8_product(col, n, rowpeak, 0, sx);
}

// One multiply as cuBLASLt takes it: dst (N x T, ld) = W (K x N) transposed times
// x (K x T), both operands E4M3 with F32 accumulation and result, or (int8) both int8
// with an int32 one.
struct Fp8Plan
{
    bool int8 = false;
    int64_t K = 0, N = 0, T = 0, ld = 0;
    bool usable = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulHeuristicResult_t pick = {};
};

// The power-of-two exponents an operand pair was last encoded with.
struct Fp8Exponents
{
    int w = 0, x = 0;
};

// An F16 weight's E4M3 codes on the device and the exponent they carry. `data` is null
// for a weight that does not encode.
struct Fp8Codes
{
    void* data = nullptr;
    int64_t K = 0, N = 0;
    int e = 0;
};

// An F16 weight's rows as int8 on the device, and the peak each row was divided by
// (F32 bits, N of them). `data` is null for a weight there was no memory for.
struct Int8Codes
{
    void* data = nullptr;
    void* rowpeak = nullptr;
    int64_t K = 0, N = 0;
};

// A DiT weight's merged rows as int8, kept from one denoising step to the next
// (int8_kept), and what they were merged from: the LoRA factors by address.
struct Int8Kept
{
    Int8Codes codes;
    bool ready = false;                 // the rows have been written
    int nparts = 0, f32 = 0;
    const void* downs[3] = {};
    const void* ups[3] = {};
    int64_t ranks[3] = {}, outs[3] = {}, offsets[3] = {};
};

// A product left as int32 sums for its reader (tsg_cuda_int8_scale.h): the peaks its
// operands were divided by. `peaks` is the pooled scratch holding tokpeak and, unless
// the weight keeps its own, rowpeak.
struct Int8Pending
{
    void* peaks = nullptr;
    std::size_t peakBytes = 0;
    const uint32_t* rowpeak = nullptr;
    const uint32_t* tokpeak = nullptr;
    int64_t N = 0, T = 0, ld = 0;
};

#endif // TSG_CUDA_FP8_GEMM

struct GemmState
{
    std::mutex mu;
    bool touched = false;   // a call on this state's device used it (the releases visit only those)
    cublasHandle_t handle = nullptr;
    bool probed = false, usable = false;
    void* w = nullptr; std::size_t wBytes = 0;
    void* x = nullptr; std::size_t xBytes = 0;
    void* d = nullptr; std::size_t dBytes = 0;     // F32 LoRA delta; the F32 reference products' weight
    cublasHandle_t pedantic = nullptr;             // TS_H3_CUDA_F32_PRODUCTS: F32 operands as they are (no TF32)
    bool pedanticProbed = false;
#if defined(TSG_CUDA_FP8_GEMM)
    cublasLtHandle_t lt = nullptr;
    bool ltProbed = false;
    std::vector<Fp8Plan> plans;
    void* work = nullptr; std::size_t workBytes = 0;    // cuBLASLt workspace
    void* peak = nullptr; std::size_t peakBytes = 0;    // the two operands' peak magnitudes
    std::unordered_map<const void*, Fp8Exponents> guesses;     // by weight
    std::unordered_map<const void*, Fp8Codes> codes;           // by F16 weight
    std::unordered_map<const void*, Int8Codes> int8Codes;      // by F16 weight
    std::unordered_map<const void*, Int8Kept> int8Kept;        // by Q4_K weight
    std::unordered_map<const void*, Int8Pending> pending;      // by product
    std::vector<std::pair<void*, std::size_t>> peakPool;       // peak scratch not in use
#endif
};

// One state a device: the cuBLAS handle, the staging buffers and the int8/FP8 codes kept by device address are a device's
// own. A layer split runs MiniMax-H3's blocks on several GPUs of one process, where one process-wide state had served the
// second GPU's products with the first GPU's handle and buffers ("backend graph execution failed" on its stage).
constexpr int kGemmDevices = 16;

GemmState& state_of(int device)
{
    static GemmState s[kGemmDevices];
    return s[device];
}

GemmState& state()
{
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kGemmDevices) device = 0;
    GemmState& s = state_of(device);
    s.touched = true;
    return s;
}

// Run `body` on every device whose state a call used, that device current; the caller's device is current again after.
template <typename F>
void for_each_state(F body)
{
    int previous = 0;
    const bool restore = cudaGetDevice(&previous) == cudaSuccess;
    for (int d = 0; d < kGemmDevices; d++)
    {
        GemmState& s = state_of(d);
        if (!s.touched) continue;
        if (cudaSetDevice(d) != cudaSuccess) continue;
        body(s);
    }
    if (restore) cudaSetDevice(previous);
}

void* ensure(void*& p, std::size_t& have, std::size_t need)
{
    if (p != nullptr && have >= need) return p;
    if (p != nullptr) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc(&p, need) != cudaSuccess) { p = nullptr; return nullptr; }
    have = need;
    return p;
}

bool ensure_handle(GemmState& s)
{
    if (s.probed) return s.usable;
    s.probed = true;
    if (cublasCreate(&s.handle) != CUBLAS_STATUS_SUCCESS) { s.handle = nullptr; return s.usable = false; }
    // The legacy default stream; the caller orders it against ggml's stream.
    if (cublasSetStream(s.handle, nullptr) != CUBLAS_STATUS_SUCCESS) return s.usable = false;
    return s.usable = true;
}

// The handle the F32 reference products multiply on: cuBLAS's pedantic mode, which neither rounds F32 operands to TF32 nor
// reorders the sums for speed.
bool ensure_pedantic(GemmState& s)
{
    if (s.pedanticProbed) return s.pedantic != nullptr;
    s.pedanticProbed = true;
    if (cublasCreate(&s.pedantic) != CUBLAS_STATUS_SUCCESS) { s.pedantic = nullptr; return false; }
    if (cublasSetStream(s.pedantic, nullptr) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(s.pedantic, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
    {
        cublasDestroy(s.pedantic);
        s.pedantic = nullptr;
        return false;
    }
    return true;
}

int grid_for(long long n)
{
    const long long blocks = (n + 255) / 256;
    return (int) (blocks < 1048576 ? blocks : 1048576);
}

#if defined(TSG_CUDA_FP8_GEMM)

// TS_H3_FP8_MATMUL: 1 for the DiT's projections, vae for the video VAE's, all for both.
enum Fp8Use { FP8_DIT = 1, FP8_VAE = 2 };

int fp8_use()
{
    static const int use = [] {
        const char* v = std::getenv("TS_H3_FP8_MATMUL");
        if (v == nullptr) return 0;
        if (std::strcmp(v, "1") == 0) return (int) FP8_DIT;
        if (std::strcmp(v, "vae") == 0) return (int) FP8_VAE;
        if (std::strcmp(v, "all") == 0) return FP8_DIT | FP8_VAE;
        return 0;
    }();
    return use;
}

// Peak scratch for a product that outlives the call: a pending product's peaks must
// last until its reader has run, by when the next GEMM has reused s.peak.
void* pool_take(GemmState& s, std::size_t need, std::size_t& got)
{
    for (std::size_t i = 0; i < s.peakPool.size(); i++)
        if (s.peakPool[i].second >= need)
        {
            void* p = s.peakPool[i].first;
            got = s.peakPool[i].second;
            s.peakPool[i] = s.peakPool.back();
            s.peakPool.pop_back();
            return p;
        }
    void* p = nullptr;
    if (cudaMalloc(&p, need) != cudaSuccess)
    {
        (void) cudaGetLastError();
        return nullptr;
    }
    got = need;
    return p;
}

void pool_give(GemmState& s, void* p, std::size_t bytes)
{
    if (p != nullptr) s.peakPool.emplace_back(p, bytes);
}

// Drops the pending products without scaling them; returns how many there were.
int int8_forget_pending(GemmState& s)
{
    const int n = (int) s.pending.size();
    for (auto& kv : s.pending) pool_give(s, kv.second.peaks, kv.second.peakBytes);
    s.pending.clear();
    return n;
}

void int8_free_codes(Int8Codes& c)
{
    if (c.data != nullptr) cudaFree(c.data);
    if (c.rowpeak != nullptr) cudaFree(c.rowpeak);
    c.data = c.rowpeak = nullptr;
}

void fp8_forget_codes(GemmState& s)
{
    for (auto& kv : s.codes)
        if (kv.second.data != nullptr) cudaFree(kv.second.data);
    s.codes.clear();
    // A pending product's rowpeak may be one of these.
    int8_forget_pending(s);
    for (auto& kv : s.int8Codes) int8_free_codes(kv.second);
    s.int8Codes.clear();
}

void fp8_destroy(Fp8Plan& p)
{
    if (p.a != nullptr) cublasLtMatrixLayoutDestroy(p.a);
    if (p.b != nullptr) cublasLtMatrixLayoutDestroy(p.b);
    if (p.c != nullptr) cublasLtMatrixLayoutDestroy(p.c);
    if (p.op != nullptr) cublasLtMatmulDescDestroy(p.op);
    p.a = p.b = p.c = nullptr;
    p.op = nullptr;
    p.usable = false;
}

void fp8_release(GemmState& s)
{
    fp8_forget_codes(s);
    for (auto& kv : s.int8Kept) int8_free_codes(kv.second.codes);
    s.int8Kept.clear();
    for (auto& p : s.peakPool) cudaFree(p.first);
    s.peakPool.clear();
    for (Fp8Plan& p : s.plans) fp8_destroy(p);
    s.plans.clear();
    if (s.lt != nullptr) cublasLtDestroy(s.lt);
    s.lt = nullptr;
    s.ltProbed = false;
    if (s.work != nullptr) { cudaFree(s.work); s.work = nullptr; s.workBytes = 0; }
    if (s.peak != nullptr) { cudaFree(s.peak); s.peak = nullptr; s.peakBytes = 0; }
}

// The plan for a shape, or nullptr where cuBLASLt has no FP8 kernel for it: a GPU
// without one, or a shape it declines. That verdict is kept with the plan, so a
// declined shape costs one lookup per call.
Fp8Plan* fp8_plan(GemmState& s, int64_t K, int64_t N, int64_t T, int64_t ld, bool int8 = false)
{
    for (Fp8Plan& p : s.plans)
        if (p.int8 == int8 && p.K == K && p.N == N && p.T == T && p.ld == ld) return p.usable ? &p : nullptr;
    if (!s.ltProbed)
    {
        s.ltProbed = true;
        if (cublasLtCreate(&s.lt) != CUBLAS_STATUS_SUCCESS) s.lt = nullptr;
    }
    if (s.plans.size() >= 64)
    {
        for (Fp8Plan& p : s.plans) fp8_destroy(p);
        s.plans.clear();
    }
    Fp8Plan p;
    p.int8 = int8;
    p.K = K; p.N = N; p.T = T; p.ld = ld;
    const cudaDataType_t operand = int8 ? CUDA_R_8I : CUDA_R_8F_E4M3;
    const cudaDataType_t result = int8 ? CUDA_R_32I : CUDA_R_32F;
    if (s.lt != nullptr)
    {
        // FP8 kernels take the first operand transposed and the second as it is.
        const cublasOperation_t transposed = CUBLAS_OP_T;
        const uint64_t workLimit = 64ull << 20;
        cublasLtMatmulPreference_t pref = nullptr;
        int found = 0;
        const cublasStatus_t ok = CUBLAS_STATUS_SUCCESS;
        p.usable = cublasLtMatmulDescCreate(&p.op, int8 ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F, result) == ok
            && cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &transposed, sizeof(transposed)) == ok
            && cublasLtMatrixLayoutCreate(&p.a, operand, (uint64_t) K, (uint64_t) N, K) == ok
            && cublasLtMatrixLayoutCreate(&p.b, operand, (uint64_t) K, (uint64_t) T, K) == ok
            && cublasLtMatrixLayoutCreate(&p.c, result, (uint64_t) N, (uint64_t) T, ld) == ok
            && cublasLtMatmulPreferenceCreate(&pref) == ok
            && cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workLimit,
                                                    sizeof(workLimit)) == ok
            && cublasLtMatmulAlgoGetHeuristic(s.lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &p.pick, &found) == ok
            && found > 0 && p.pick.state == ok;
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
        if (!p.usable) fp8_destroy(p);
    }
    s.plans.push_back(p);
    return s.plans.back().usable ? &s.plans.back() : nullptr;
}

// The exponent e that puts an operand's peak magnitude (F32 bits) at peak * 2^e in
// (224, 448], the top of E4M3's range, so that nothing saturates and as little as
// possible falls into the subnormals. False for an operand that cannot be encoded:
// one holding Inf or NaN, or one so large or small that the product's scale would
// leave F32. An all-zero operand encodes the same under any exponent and keeps `e`.
bool fp8_exponent(uint32_t peakBits, int& e)
{
    if (peakBits >= 0x7F800000u) return false;
    if (peakBits == 0) return true;
    float peak;
    std::memcpy(&peak, &peakBits, sizeof(peak));
    int ex = 0;
    const float m = std::frexp(peak, &ex);      // peak = m 2^ex, m in [0.5, 1); 448 = 0.875 * 2^9
    e = 9 - ex - (m > 0.875f ? 1 : 0);
    return e >= -60 && e <= 60;
}

// The product on FP8 tensor cores: dst = 2^-(we + xe) * E4M3(2^we W)^T E4M3(2^xe x),
// with the weight merged with `delta` and the activation taken through SwiGLU as on
// the BF16 route. Returns true when dst holds it. False leaves the BF16 route to
// compute it: no FP8 kernel for this shape on the device, or an operand that does not
// encode.
//
// One power-of-two scale per operand is all E4M3 needs. It is a floating-point
// format, so its relative precision is the same in every binade and a finer scale
// (per token, per row, or equalized across channels) measured no better; and a power
// of two moves no mantissa bit, so the scale itself adds no error.
//
// The exponents are a function of the operands alone (fp8_exponent of each peak), so
// a request computes the same result whatever ran before it. Finding a peak takes a
// pass over the operand, which is what encoding it costs too, so the two are one
// kernel: it encodes with the exponent this weight's operands had last time while it
// collects the peak, and only an operand whose peak asks for another exponent is
// encoded again. The merged weight's never changes and the activations' seldom does.
template <typename Lap>
bool fp8_gemm(GemmState& s, const void* w_q4k, const float* delta, int64_t K, int64_t N, const float* x,
              int64_t x_row_stride, int x_swiglu, int64_t T, float* dst, int64_t dst_ld, Lap&& lap)
{
    Fp8Plan* plan = fp8_plan(s, K, N, T, dst_ld);
    if (plan == nullptr) return false;
    if (ensure(s.peak, s.peakBytes, 2 * sizeof(uint32_t)) == nullptr) return false;
    if (plan->pick.workspaceSize > 0 && ensure(s.work, s.workBytes, plan->pick.workspaceSize) == nullptr)
        return false;
    const auto* wq = static_cast<const BlockQ4K*>(w_q4k);
    auto* wc = static_cast<uint8_t*>(s.w);       // sized for BF16: twice what the codes need
    auto* xc = static_cast<uint8_t*>(s.x);
    auto* peak = static_cast<uint32_t*>(s.peak);
    const long long blocks = (long long) N * (K / 256);
    const int xgrid = grid_for((long long) T * K);

    if (s.guesses.size() > 8192) s.guesses.clear();
    Fp8Exponents& guess = s.guesses[w_q4k];
    if (cudaMemsetAsync(peak, 0, 2 * sizeof(uint32_t), nullptr) != cudaSuccess) return false;
    dequant_q4k_e4m3<<<(unsigned int) blocks, 128>>>(wq, delta, wc, blocks, std::ldexp(1.0f, guess.w), peak);
    lap("dequant");
    narrow_rows_e4m3<<<xgrid, 256>>>(x, x_row_stride, nullptr, x_swiglu, xc, K, T, std::ldexp(1.0f, guess.x),
                                     peak + 1);
    lap("narrow");
    uint32_t seen[2] = { 0, 0 };
    if (cudaGetLastError() != cudaSuccess
        || cudaMemcpy(seen, peak, sizeof(seen), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    int we = guess.w, xe = guess.x;
    if (!fp8_exponent(seen[0], we) || !fp8_exponent(seen[1], xe)) return false;
    if (we != guess.w)
    {
        dequant_q4k_e4m3<<<(unsigned int) blocks, 128>>>(wq, delta, wc, blocks, std::ldexp(1.0f, we), nullptr);
        lap("dequant again");
    }
    if (xe != guess.x)
    {
        narrow_rows_e4m3<<<xgrid, 256>>>(x, x_row_stride, nullptr, x_swiglu, xc, K, T, std::ldexp(1.0f, xe), nullptr);
        lap("narrow again");
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    guess.w = we;
    guess.x = xe;

    const float alpha = std::ldexp(1.0f, -(we + xe)), beta = 0.0f;
    if (cublasLtMatmul(s.lt, plan->op, &alpha, wc, plan->a, xc, plan->b, &beta, dst, plan->c, dst, plan->c,
                       &plan->pick.algo, s.work, plan->pick.workspaceSize, nullptr) != CUBLAS_STATUS_SUCCESS)
    {
        plan->usable = false;       // BF16 for this shape from here on
        return false;
    }
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("multiply");
    return ok;
}

// Case-insensitive ASCII equality (the hosts publish the lower-case spelling; a variable set by hand may not be).
bool strcasecmp_ascii(const char* a, const char* b)
{
    for (; *a != '\0' && *b != '\0'; ++a, ++b)
    {
        char x = *a, y = *b;
        if (x >= 'A' && x <= 'Z') x = (char) (x - 'A' + 'a');
        if (y >= 'A' && y <= 'Z') y = (char) (y - 'A' + 'a');
        if (x != y) return false;
    }
    return *a == *b;
}

// The device memory int8_kept leaves free.
constexpr std::size_t kKeepReserve = (std::size_t) 8 << 30;

// TS_DIFFUSION_PRODUCTS (the hosts' --diffusion-products, DiffusionProductsConfig): int8 for the DiT's
// projections on int8 tensor cores, int8-all for those and the VAE decoders' F16 ones; bf16 (or
// unset) for neither. The hosts refuse any other value before a model loads.
// Tests: -1 reads TS_DIFFUSION_PRODUCTS (the default), 0 turns the DiT's int8 route off, 1 on (TSGgml_CudaInt8Override).
std::atomic<int> g_int8_override{-1};

int int8_use()
{
    if (const int o = g_int8_override.load(std::memory_order_acquire); o >= 0) return o > 0 ? (int) FP8_DIT : 0;
    static const int use = [] {
        const char* v = std::getenv("TS_DIFFUSION_PRODUCTS");
        if (v == nullptr) return 0;
        if (strcasecmp_ascii(v, "int8")) return (int) FP8_DIT;
        if (strcasecmp_ascii(v, "int8-all")) return FP8_DIT | FP8_VAE;
        return 0;
    }();
    return use;
}

// quant_rows_i8 over T tokens of K values. A token's values stay in shared memory
// between the peak and the rounding where a block may have that much (K = 14,336 for
// fc2 takes 57 KB, which sm_80 and newer allow on request); otherwise they are computed
// twice, as before.
bool quant_rows(const float* x, int64_t x_row_stride, const float* bias, int swiglu, const Int8Pending* xin,
                int8_t* out, uint32_t* tokpeak, int64_t K, int64_t T, __nv_bfloat16* copy = nullptr)
{
    static const int roomy = [] {
        if (const char* e = std::getenv("TS_H3_INT8_ONE_PASS"); e != nullptr && e[0] == '0') return 0;
        int device = 0, most = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) return 0;
        if (cudaFuncSetAttribute(quant_rows_i8, cudaFuncAttributeMaxDynamicSharedMemorySize, most) != cudaSuccess)
        {
            (void) cudaGetLastError();
            return 0;
        }
        return most;
    }();
    // Measured on an A100 at 39,875 tokens: K = 14,336 with SwiGLU took 6.7 ms in two
    // passes of 256 threads and 3.8 ms in one of 1024; K = 5,376 took 1.4 and 1.0 ms
    // (512 threads), K = 7,168 1.9 and 1.25 ms.
    const int wide = K >= 8192 ? 1024 : 512;
    const int keep = roomy > 0 && ((std::size_t) K + wide) * sizeof(float) <= (std::size_t) roomy ? 1 : 0;
    const int threads = keep ? wide : 256;
    const std::size_t smem = ((std::size_t) threads + (keep ? (std::size_t) K : 0)) * sizeof(float);
    quant_rows_i8<<<(unsigned int) T, threads, smem>>>(x, x_row_stride, bias, swiglu,
                                                       xin != nullptr ? xin->rowpeak : nullptr,
                                                       xin != nullptr ? xin->tokpeak : nullptr, keep, out, tokpeak, K, T,
                                                       copy);
    return cudaGetLastError() == cudaSuccess;
}

// Whether a GEMM over K inputs per token (2K with SwiGLU) can read x's pending int32
// sums where they are: x must be the whole product, token for token.
bool reads_pending(const Int8Pending& p, int64_t x_row_stride, int64_t K, int swiglu, int64_t T)
{
    return p.ld == x_row_stride && p.T == T && (swiglu ? 2 * K : K) <= p.N;
}

// The pending product at `data`, scaled to F32 in place and no longer pending. True
// when there was none or the pass ran.
bool int8_settle(GemmState& s, const void* data)
{
    auto it = s.pending.find(data);
    if (it == s.pending.end()) return true;
    const Int8Pending p = it->second;
    s.pending.erase(it);
    scale_i32_f32<<<(unsigned int) p.T, 256>>>(static_cast<float*>(const_cast<void*>(data)), p.ld, p.rowpeak, p.tokpeak,
                                               p.N, p.T);
    const bool ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
    pool_give(s, p.peaks, p.peakBytes);
    return ok;
}

// The pending product at `data` has been read.
void int8_consumed(GemmState& s, const void* data)
{
    auto it = s.pending.find(data);
    if (it == s.pending.end()) return;
    pool_give(s, it->second.peaks, it->second.peakBytes);
    s.pending.erase(it);
}

// The int8 rows of a DiT weight with its LoRA update merged, kept by the weight's
// address until the scratch is released (the pipeline releases it after the last
// denoising step). A step multiplies by each weight once, so from the second step on
// neither the update (a rank-r GEMM into N x K floats) nor the rounding (each row read
// twice from its Q4_K blocks) is repeated. `hit` says the rows are there; otherwise the
// entry is new and int8_gemm fills it. Null when the device has no room to spare: the
// rows of H3's DiT are 19 GB, and they are only kept while kKeepReserve stays free.
// TS_H3_INT8_KEEP_WEIGHTS=0 keeps none.
Int8Kept* int8_kept(GemmState& s, const void* w_q4k, int64_t K, int64_t N, int nparts, const void* const* downs,
                    const void* const* ups, const int64_t* ranks, const int64_t* outs, const int64_t* offsets,
                    int factor_f32, bool& hit)
{
    static const bool on = [] {
        const char* e = std::getenv("TS_H3_INT8_KEEP_WEIGHTS");
        return !(e != nullptr && e[0] == '0');
    }();
    hit = false;
    if (!on || nparts > 3) return nullptr;
    auto it = s.int8Kept.find(w_q4k);
    if (it != s.int8Kept.end())
    {
        Int8Kept& k = it->second;
        bool same = k.ready && k.codes.K == K && k.codes.N == N && k.nparts == nparts && k.f32 == factor_f32;
        for (int i = 0; same && i < nparts; i++)
            same = k.downs[i] == downs[i] && k.ups[i] == ups[i] && k.ranks[i] == ranks[i] && k.outs[i] == outs[i]
                && k.offsets[i] == offsets[i];
        if (same)
        {
            hit = true;
            return &k;
        }
        int8_free_codes(k.codes);
        s.int8Kept.erase(it);
    }
    const std::size_t bytes = (std::size_t) K * N + (std::size_t) N * sizeof(uint32_t);
    std::size_t spare = 0, total = 0;
    if (cudaMemGetInfo(&spare, &total) != cudaSuccess || spare < bytes + kKeepReserve) return nullptr;
    Int8Kept made;
    made.codes.K = K;
    made.codes.N = N;
    made.nparts = nparts;
    made.f32 = factor_f32;
    for (int i = 0; i < nparts; i++)
    {
        made.downs[i] = downs[i]; made.ups[i] = ups[i];
        made.ranks[i] = ranks[i]; made.outs[i] = outs[i]; made.offsets[i] = offsets[i];
    }
    if (cudaMalloc(&made.codes.data, (std::size_t) K * N) != cudaSuccess
        || cudaMalloc(&made.codes.rowpeak, (std::size_t) N * sizeof(uint32_t)) != cudaSuccess)
    {
        (void) cudaGetLastError();
        int8_free_codes(made.codes);
        return nullptr;
    }
    return &(s.int8Kept[w_q4k] = made);
}

// TS_H3_INT8_GEMM=lt multiplies on cuBLASLt's int8 GEMM and scales its int32 sums in a pass of their own (or leaves
// them to a reader, tsg_cuda_int8_scale.h), as before the fused kernel; by default tsg_cuda_int8_mma.cuh's kernel
// multiplies and writes the F32 product itself (the same values, bit for bit).
bool int8_mma_enabled()
{
    static const bool on = [] {
        const char* e = std::getenv("TS_H3_INT8_GEMM");
        return !(e != nullptr && std::strcmp(e, "lt") == 0);
    }();
    return on;
}

// The fused kernel's tile, measured on an A40 at the DiT's shapes (eng/validation/CudaW8a8): 128 tokens x 256 weight
// rows a CTA, 8 warps of 64 x 64, three stages of 64-byte k tiles (72 KB of shared memory). 213-236 TOPS with the
// scales applied, where cuBLASLt's int8 GEMM ran its int32 sums at 207-227 and its scale pass took another 6-28%.
using I8Tile = tsg_i8mma::Cfg<128, 256, 2, 4, 3>;

tsg_i8mma::Args int8_args(const int8_t* xc, const int8_t* wc, const uint32_t* rowpeak, const uint32_t* tokpeak, int64_t K,
                          int64_t N, int64_t T, float* dst, int64_t dst_ld)
{
    tsg_i8mma::Args a;
    a.x = xc; a.w = wc; a.dst = dst; a.rowpeak = rowpeak; a.tokpeak = tokpeak;
    a.ldx = K; a.ldw = K; a.ldd = dst_ld;
    a.T = (int) T; a.N = (int) N; a.K = (int) K;
    return a;
}

// A weight's rows rounded to int8 against their own peaks: 12 Q4_K (with `delta`, an F32 [N, K] LoRA update merged
// first, optional), 14 Q6_K, 30 BF16. K a multiple of 256 for the K-quants.
bool round_weight_rows(int wtype, const void* w, const float* delta, int64_t K, int64_t N, int8_t* out, uint32_t* rowpeak)
{
    if (wtype == 12 && K % 256 == 0)
        dequant_q4k_rows_i8<<<(unsigned int) N, 256>>>(static_cast<const BlockQ4K*>(w), delta, out, rowpeak, N, (int) (K / 256));
    else if (wtype == 14 && K % 256 == 0 && delta == nullptr)
        dequant_q6k_rows_i8<<<(unsigned int) N, 256>>>(static_cast<const uint8_t*>(w), out, rowpeak, N, (int) (K / 256));
    else if (wtype == 30 && delta == nullptr)
        bf16_rows_i8<<<(unsigned int) N, 256>>>(static_cast<const __nv_bfloat16*>(w), out, rowpeak, N, K);
    else
        return false;
    return cudaGetLastError() == cudaSuccess;
}

// The product on int8 tensor cores: dst[n, t] = sw[n] sx[t] * sum_k Wq[n, k] xq[t, k],
// where Wq is row n of the merged weight divided by sw[n] = peak / 127 and rounded to
// int8, and xq token t's activations divided by sx[t] likewise. The sum is exact in
// int32 (K * 127^2 stays below 2^31 up to K = 133,000), so the only error is the two
// roundings: each operand keeps 7 bits against its own row's peak, where BF16 keeps
// 8 significant bits per element. Returns true when dst holds the product; false
// leaves the BF16 route to compute it: no int8 kernel for this shape on the device, or
// scratch that could not be had.
//
// A scale per weight row and per token is what a GEMM lets through, and it is what
// this model needs: its tokens' magnitudes differ by orders, and a weight's rows by
// less but enough. Without `keep` the weight is rounded per call (each row read twice
// from its blocks, a Q4_K weight's LoRA update merged in) and nothing stays resident,
// as the BF16 route keeps nothing. `wtype` is the weight's (round_weight_rows); s.w
// holds at least N x K bytes.
//
// `xin` says x holds the int32 sums of an earlier product (they are read through its
// peaks); `defer` leaves this product's sums in dst the same way, for a reader that
// asks for them (tsg_cuda_int8_scale.h; only on cuBLASLt's GEMM, TS_H3_INT8_GEMM=lt:
// the fused kernel writes F32, which costs what the sums would); `keep` holds or
// receives the weight's int8 rows (int8_kept), in which case `delta` is not read once
// they are ready.
template <typename Lap>
bool int8_gemm(GemmState& s, int wtype, const void* w, const float* delta, int64_t K, int64_t N, const float* x,
               int64_t x_row_stride, int x_swiglu, int64_t T, float* dst, int64_t dst_ld, const Int8Pending* xin,
               bool defer, Int8Kept* keep, Lap&& lap)
{
    if (K > 131072 || T > 0x7fffffffLL || N > 0x7fffffffLL) return false;
    bool mma = int8_mma_enabled() && K % 64 == 0;
    Fp8Plan* plan = nullptr;
    auto ltPlan = [&]() -> bool {
        plan = fp8_plan(s, K, N, T, dst_ld, true);
        if (plan == nullptr)
        {
            static bool said = false;
            if (!said)
            {
                said = true;
                std::fprintf(stderr, "[h3-int8] cuBLASLt has no int8 kernel for %lld x %lld x %lld here; such products "
                                     "run on BF16.\n", (long long) K, (long long) N, (long long) T);
            }
            return false;
        }
        return plan->pick.workspaceSize == 0 || ensure(s.work, s.workBytes, plan->pick.workspaceSize) != nullptr;
    };
    if (mma) defer = false;
    else if (!ltPlan()) return false;
    const std::size_t peakNeed = (std::size_t) (N + T) * sizeof(uint32_t);
    void* peaks = nullptr;
    std::size_t peakBytes = 0;
    if (defer && (peaks = pool_take(s, peakNeed, peakBytes)) == nullptr) defer = false;
    if (!defer && (peaks = ensure(s.peak, s.peakBytes, peakNeed)) == nullptr) return false;
    auto fail = [&] {
        if (defer) pool_give(s, peaks, peakBytes);
        return false;
    };
    auto* xc = static_cast<int8_t*>(s.x);
    auto* ownRowpeak = static_cast<uint32_t*>(peaks);
    uint32_t* tokpeak = ownRowpeak + N;

    const int8_t* wc;
    const uint32_t* rowpeak;
    if (keep != nullptr && keep->ready)
    {
        wc = static_cast<const int8_t*>(keep->codes.data);
        rowpeak = static_cast<const uint32_t*>(keep->codes.rowpeak);
    }
    else
    {
        auto* wout = static_cast<int8_t*>(keep != nullptr ? keep->codes.data : s.w);
        auto* peakOut = keep != nullptr ? static_cast<uint32_t*>(keep->codes.rowpeak) : ownRowpeak;
        if (!round_weight_rows(wtype, w, delta, K, N, wout, peakOut)) return fail();
        if (keep != nullptr) keep->ready = true;
        lap("dequant");
        wc = wout;
        rowpeak = peakOut;
    }
    if (!quant_rows(x, x_row_stride, nullptr, x_swiglu, xin, xc, tokpeak, K, T)) return fail();
    lap("narrow");

    if (mma)
    {
        if (tsg_i8mma::launch<I8Tile>(int8_args(xc, wc, rowpeak, tokpeak, K, N, T, dst, dst_ld), nullptr))
        {
            const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
            lap("multiply");
            return ok;
        }
        (void) cudaGetLastError();
        if (!ltPlan()) return false;    // the kernel declined: cuBLASLt's GEMM and the scale pass
    }
    const int32_t alpha = 1, beta = 0;
    if (cublasLtMatmul(s.lt, plan->op, &alpha, wc, plan->a, xc, plan->b, &beta, dst, plan->c, dst, plan->c,
                       &plan->pick.algo, s.work, plan->pick.workspaceSize, nullptr) != CUBLAS_STATUS_SUCCESS)
    {
        plan->usable = false;       // BF16 for this shape from here on
        return fail();
    }
    lap("multiply");
    if (defer)
    {
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) return fail();
        Int8Pending p;
        p.peaks = peaks;
        p.peakBytes = peakBytes;
        p.rowpeak = rowpeak;
        p.tokpeak = tokpeak;
        p.N = N; p.T = T; p.ld = dst_ld;
        s.pending[dst] = p;
        return true;
    }
    scale_i32_f32<<<(unsigned int) T, 256>>>(dst, dst_ld, rowpeak, tokpeak, N, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("scale");
    return ok;
}

// The E4M3 codes of an F16 weight and their exponent, made on the weight's first use
// and kept by its address until the weights are forgotten or the scratch is released.
// A tiled decoder multiplies by each weight once per tile, and encoding it every time
// would give back a third of what the FP8 kernel saves. Null for a weight that does
// not encode, or with no memory for its codes.
const uint8_t* fp8_codes(GemmState& s, const void* w_f16, int64_t K, int64_t N, int& e)
{
    auto it = s.codes.find(w_f16);
    if (it != s.codes.end())
    {
        if (it->second.K == K && it->second.N == N)
        {
            e = it->second.e;
            return static_cast<const uint8_t*>(it->second.data);
        }
        if (it->second.data != nullptr) cudaFree(it->second.data);
        s.codes.erase(it);
    }
    Fp8Codes made;
    made.K = K;
    made.N = N;
    const long long n = (long long) K * N;
    const auto* w = static_cast<const __half*>(w_f16);
    auto* peak = static_cast<uint32_t*>(s.peak);
    int& guess = s.guesses[w_f16].w;
    int we = guess;
    if (cudaMalloc(&made.data, (std::size_t) n) != cudaSuccess)
    {
        (void) cudaGetLastError();
        made.data = nullptr;
    }
    else
    {
        auto* out = static_cast<uint8_t*>(made.data);
        uint32_t seen = 0;
        bool ok = cudaMemsetAsync(peak, 0, sizeof(uint32_t), nullptr) == cudaSuccess;
        if (ok)
        {
            encode_f16_e4m3<<<grid_for(n), 256>>>(w, out, n, std::ldexp(1.0f, guess), peak);
            ok = cudaGetLastError() == cudaSuccess
                && cudaMemcpy(&seen, peak, sizeof(seen), cudaMemcpyDeviceToHost) == cudaSuccess
                && fp8_exponent(seen, we);
        }
        if (ok && we != guess)
        {
            encode_f16_e4m3<<<grid_for(n), 256>>>(w, out, n, std::ldexp(1.0f, we), nullptr);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) guess = we;
        else
        {
            cudaFree(made.data);
            made.data = nullptr;
        }
    }
    made.e = we;
    s.codes[w_f16] = made;
    e = we;
    return static_cast<const uint8_t*>(made.data);
}

// tsg_cuda_f16_gemm's product on FP8 tensor cores: dst = 2^-(we + xe) *
// E4M3(2^we W)^T E4M3(2^xe act(x)), with the weight's codes kept between calls
// (fp8_codes). Returns true when dst holds it; false leaves the F16 route to compute it.
//
// As in fp8_gemm, the activation's exponent follows from its peak alone, which the
// pass that encodes it finds. These products are small enough that waiting for the
// peak before the multiply costs a round trip worth having back, so the multiply is
// issued on the exponent this weight's activations had last time, and both are redone
// only when the peak then asks for another.
bool fp8_f16_gemm(GemmState& s, const void* w_f16, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                  const float* x_bias, int swiglu, int64_t T, float* dst, int64_t dst_ld)
{
    // Too small to gain from it, and the caller keeps only larger weights at an address
    // of their own.
    if ((long long) K * N < 65536) return false;
    Fp8Plan* plan = fp8_plan(s, K, N, T, dst_ld);
    if (plan == nullptr) return false;
    if (ensure(s.peak, s.peakBytes, 2 * sizeof(uint32_t)) == nullptr) return false;
    if (plan->pick.workspaceSize > 0 && ensure(s.work, s.workBytes, plan->pick.workspaceSize) == nullptr)
        return false;
    if (s.guesses.size() > 8192) s.guesses.clear();
    int we = 0;
    const uint8_t* wc = fp8_codes(s, w_f16, K, N, we);
    if (wc == nullptr) return false;
    auto* xc = static_cast<uint8_t*>(s.x);       // sized for F16: twice what the codes need
    auto* peak = static_cast<uint32_t*>(s.peak) + 1;
    const int xgrid = grid_for((long long) T * K);
    int& guess = s.guesses[w_f16].x;
    const float beta = 0.0f;

    for (int pass = 0; pass < 2; pass++)
    {
        if (pass == 0 && cudaMemsetAsync(peak, 0, sizeof(uint32_t), nullptr) != cudaSuccess) return false;
        narrow_rows_e4m3<<<xgrid, 256>>>(x, x_row_stride, x_bias, swiglu, xc, K, T, std::ldexp(1.0f, guess),
                                         pass == 0 ? peak : nullptr);
        if (cudaGetLastError() != cudaSuccess) return false;
        const float alpha = std::ldexp(1.0f, -(we + guess));
        if (cublasLtMatmul(s.lt, plan->op, &alpha, wc, plan->a, xc, plan->b, &beta, dst, plan->c, dst, plan->c,
                           &plan->pick.algo, s.work, plan->pick.workspaceSize, nullptr) != CUBLAS_STATUS_SUCCESS)
        {
            plan->usable = false;       // F16 for this shape from here on
            return false;
        }
        if (pass == 1) return cudaStreamSynchronize(nullptr) == cudaSuccess;
        uint32_t seen = 0;
        int xe = guess;
        // The copy waits for the stream, so for the multiply too.
        if (cudaMemcpy(&seen, peak, sizeof(seen), cudaMemcpyDeviceToHost) != cudaSuccess || !fp8_exponent(seen, xe))
            return false;
        if (xe == guess) return true;
        guess = xe;
    }
    return false;
}

// The int8 rows of an F16 weight and their peaks, made on the weight's first use and
// kept by its address until the weights are forgotten or the scratch is released: a
// tiled decoder multiplies by each weight once per tile. Null where there was no
// memory for them.
const Int8Codes* int8_codes(GemmState& s, const void* w_f16, int64_t K, int64_t N)
{
    auto it = s.int8Codes.find(w_f16);
    if (it != s.int8Codes.end())
    {
        if (it->second.K == K && it->second.N == N) return it->second.data != nullptr ? &it->second : nullptr;
        if (it->second.data != nullptr) cudaFree(it->second.data);
        if (it->second.rowpeak != nullptr) cudaFree(it->second.rowpeak);
        s.int8Codes.erase(it);
    }
    Int8Codes made;
    made.K = K;
    made.N = N;
    bool ok = cudaMalloc(&made.data, (std::size_t) K * N) == cudaSuccess
        && cudaMalloc(&made.rowpeak, (std::size_t) N * sizeof(uint32_t)) == cudaSuccess;
    if (ok)
    {
        encode_f16_rows_i8<<<(unsigned int) N, 256>>>(static_cast<const __half*>(w_f16),
                                                      static_cast<int8_t*>(made.data),
                                                      static_cast<uint32_t*>(made.rowpeak), K, N);
        ok = cudaGetLastError() == cudaSuccess;
    }
    if (!ok)
    {
        (void) cudaGetLastError();
        if (made.data != nullptr) cudaFree(made.data);
        if (made.rowpeak != nullptr) cudaFree(made.rowpeak);
        made.data = made.rowpeak = nullptr;
    }
    Int8Codes& kept = s.int8Codes[w_f16] = made;
    return kept.data != nullptr ? &kept : nullptr;
}

// tsg_cuda_f16_gemm's product on int8 tensor cores, as int8_gemm computes the DiT's:
// each weight row and each token's activations rounded to int8 against their own peak,
// an exact int32 product, one pass back to F32. The weight's rows are kept between
// calls (int8_codes). Returns true when dst holds the product; false leaves the F16
// route to compute it.
bool int8_f16_gemm(GemmState& s, const void* w_f16, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                   const float* x_bias, int swiglu, int64_t T, float* dst, int64_t dst_ld, const Int8Pending* xin,
                   bool defer)
{
    // Too small to gain from it, and the caller keeps only larger weights at an address
    // of their own.
    if ((long long) K * N < 65536) return false;
    if (K > 131072 || T > 0x7fffffffLL || N > 0x7fffffffLL) return false;
    const bool mma = int8_mma_enabled() && K % 64 == 0;
    Fp8Plan* plan = nullptr;
    auto ltPlan = [&]() -> bool {
        plan = fp8_plan(s, K, N, T, dst_ld, true);
        return plan != nullptr &&
               (plan->pick.workspaceSize == 0 || ensure(s.work, s.workBytes, plan->pick.workspaceSize) != nullptr);
    };
    if (mma) defer = false;
    else if (!ltPlan()) return false;
    const Int8Codes* w = int8_codes(s, w_f16, K, N);
    if (w == nullptr) return false;
    const std::size_t peakNeed = (std::size_t) T * sizeof(uint32_t);
    void* peaks = nullptr;
    std::size_t peakBytes = 0;
    if (defer && (peaks = pool_take(s, peakNeed, peakBytes)) == nullptr) defer = false;
    if (!defer && (peaks = ensure(s.peak, s.peakBytes, peakNeed)) == nullptr) return false;
    auto fail = [&] {
        if (defer) pool_give(s, peaks, peakBytes);
        return false;
    };
    auto* xc = static_cast<int8_t*>(s.x);        // sized for F16: twice what int8 needs
    auto* tokpeak = static_cast<uint32_t*>(peaks);
    const auto* rowpeak = static_cast<const uint32_t*>(w->rowpeak);

    if (!quant_rows(x, x_row_stride, x_bias, swiglu, xin, xc, tokpeak, K, T)) return fail();
    if (mma)
    {
        if (tsg_i8mma::launch<I8Tile>(int8_args(xc, static_cast<const int8_t*>(w->data), rowpeak, tokpeak, K, N, T, dst,
                                                dst_ld), nullptr))
            return cudaStreamSynchronize(nullptr) == cudaSuccess;
        (void) cudaGetLastError();
        if (!ltPlan()) return false;    // the kernel declined: cuBLASLt's GEMM and the scale pass
    }
    const int32_t alpha = 1, beta = 0;
    if (cublasLtMatmul(s.lt, plan->op, &alpha, w->data, plan->a, xc, plan->b, &beta, dst, plan->c, dst, plan->c,
                       &plan->pick.algo, s.work, plan->pick.workspaceSize, nullptr) != CUBLAS_STATUS_SUCCESS)
    {
        plan->usable = false;       // F16 for this shape from here on
        return fail();
    }
    if (defer)
    {
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) return fail();
        Int8Pending p;
        p.peaks = peaks;
        p.peakBytes = peakBytes;
        p.rowpeak = rowpeak;        // the weight's own, kept until its codes are forgotten
        p.tokpeak = tokpeak;
        p.N = N; p.T = T; p.ld = dst_ld;
        s.pending[dst] = p;
        return true;
    }
    scale_i32_f32<<<(unsigned int) T, 256>>>(dst, dst_ld, rowpeak, tokpeak, N, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

// The unmerged LoRA update on the int8 route (tsg_cuda_lora_gemm_bf16 with --diffusion-products int8): the base
// product as int8_gemm computes it (weight rows and tokens rounded to int8 against their own peaks, exact int32 sums,
// the two scales), and in the same kernel the update, unmerged and in BF16 as the BF16 route computes it there: the
// activations narrowed to BF16 by the pass that rounds them to int8, the shrink s = down act on cuBLAS BF16 (F32
// accumulation, a BF16 result), and sum_r s[t, r] up[n, r] accumulated in F32 onto the scaled product by the kernel's
// BF16 MMA (tsg_cuda_int8_mma.cuh). The update never meets the weight's int8 rounding (merged into a row it would: a
// distillation delta is far below the row's peak), and its [N, T] product is never written, read or added. `keep`
// (flags 2 of the callers) holds the weight's own int8 rows between calls (int8_kept). False with nothing written
// where the kernel does not take the shapes (a rank that is not whole 32-column tiles, a slot that is not whole
// 256-row tiles): the caller's BF16 route computes the product.
template <typename Lap>
bool int8_lora_gemm(GemmState& s, int wtype, const void* w, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                    int64_t T, float* dst, int64_t dst_ld, int nparts, const void* const* downs, const void* const* ups,
                    const int64_t* ranks, const int64_t* outs, const int64_t* offsets, int factor_f32, int x_swiglu,
                    bool keepRows, Lap&& lap)
{
    if (!int8_mma_enabled() || K % 64 != 0 || K > 131072 || T > 0x7fffffffLL || N > 0x7fffffffLL) return false;
    if ((wtype == 12 || wtype == 14) ? K % 256 != 0 : wtype != 30) return false;
    if (nparts <= 0 || nparts > 3) return false;
    int64_t R = 0, upElems = 0;
    for (int p = 0; p < nparts; p++)
    {
        if (ranks[p] % 32 != 0) return false;
        R += ranks[p];
        upElems += outs[p] * ranks[p];
    }
    // Scratch: the activations [T, K] as BF16 then int8; the downs [R, K], the ups and the shrink [T, R], BF16; the
    // weight's rows [N, K] unless kept; the peaks [N + T].
    const std::size_t xNeed = (std::size_t) T * K * 3;
    const std::size_t dNeed = ((std::size_t) R * K + (std::size_t) upElems + (std::size_t) R * T) * sizeof(__nv_bfloat16);
    if (ensure(s.x, s.xBytes, xNeed) == nullptr || ensure(s.d, s.dBytes, dNeed) == nullptr ||
        ensure(s.peak, s.peakBytes, (std::size_t) (N + T) * sizeof(uint32_t)) == nullptr)
        return false;
    auto* xb = static_cast<__nv_bfloat16*>(s.x);
    auto* xc = reinterpret_cast<int8_t*>(xb + (std::size_t) T * K);
    auto* db = static_cast<__nv_bfloat16*>(s.d);
    __nv_bfloat16* ub = db + (std::size_t) R * K;
    __nv_bfloat16* sb = ub + upElems;
    auto* ownRowpeak = static_cast<uint32_t*>(s.peak);
    uint32_t* tokpeak = ownRowpeak + N;

    bool hit = false;
    Int8Kept* keep = keepRows ? int8_kept(s, w, K, N, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, hit) : nullptr;
    if (keep == nullptr && ensure(s.w, s.wBytes, (std::size_t) N * K) == nullptr) return false;
    const int8_t* wc = static_cast<const int8_t*>(keep != nullptr ? keep->codes.data : s.w);
    const uint32_t* rowpeak = static_cast<const uint32_t*>(keep != nullptr ? keep->codes.rowpeak : ownRowpeak);

    tsg_i8mma::Args a = int8_args(xc, wc, rowpeak, tokpeak, K, N, T, dst, dst_ld);
    a.s = sb;
    a.lds = R;
    a.nparts = nparts;
    int64_t col = 0, upAt = 0;
    for (int p = 0; p < nparts; p++)
    {
        a.part[p].up = ub + upAt;
        a.part[p].row0 = (int) offsets[p];
        a.part[p].rows = (int) outs[p];
        a.part[p].col = (int) col;
        a.part[p].rank = (int) ranks[p];
        col += ranks[p];
        upAt += outs[p] * ranks[p];
    }
    auto drop = [&] {
        if (keep != nullptr && !keep->ready)
        {
            int8_free_codes(keep->codes);
            s.int8Kept.erase(w);
        }
        return false;
    };
    if (!tsg_i8mma::takes<I8Tile>(a)) return drop();

    // The factors as BF16: the downs stacked [R, K], each up [out_p, rank_p].
    col = 0; upAt = 0;
    for (int p = 0; p < nparts; p++)
    {
        factor_bf16<<<grid_for(ranks[p] * K), 256>>>(downs[p], factor_f32, K, db + col * K, K, K, ranks[p]);
        factor_bf16<<<grid_for(outs[p] * ranks[p]), 256>>>(ups[p], factor_f32, ranks[p], ub + upAt, ranks[p], ranks[p], outs[p]);
        col += ranks[p];
        upAt += outs[p] * ranks[p];
    }
    // The tokens to int8 and, beside, to BF16; then the shrink.
    if (!quant_rows(x, x_row_stride, nullptr, x_swiglu, nullptr, xc, tokpeak, K, T, xb)) return drop();
    lap("narrow");
    const float one = 1.0f, zero = 0.0f;
    // Column-major: s' (R x T, ld R) = down'^T (R x K) * act' (K x T, ld K).
    if (cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) R, (int) T, (int) K, &one, db, CUDA_R_16BF, (int) K, xb,
                     CUDA_R_16BF, (int) K, &zero, sb, CUDA_R_16BF, (int) R, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        return drop();
    lap("shrink");
    if (keep == nullptr || !keep->ready)
    {
        if (!round_weight_rows(wtype, w, nullptr, K, N, const_cast<int8_t*>(wc), const_cast<uint32_t*>(rowpeak)))
            return drop();
        if (keep != nullptr) keep->ready = true;
        lap("dequant");
    }
    if (!tsg_i8mma::launch<I8Tile>(a, nullptr))
    {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("multiply");
    return ok;
}

#endif // TSG_CUDA_FP8_GEMM

} // namespace

extern "C" {

// BF16 tensor-core GEMMs need sm_80 or newer. The graph decides at build time to
// drop the q8_1 guard for matmuls this route takes (and to merge their LoRA into a
// node only this route runs), so it must not be offered where cuBLAS would decline.
bool tsg_cuda_q4k_gemm_supported(void)
{
    static const bool ok = [] {
        int device = 0, major = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) return false;
        return major >= 8;
    }();
    return ok;
}

// dst[n, t] = sum_k W[n, k] * x[t, k] for a contiguous Q4_K W of N rows by K
// (K a multiple of 256), F32 x with `x_row_stride` elements between tokens, and a
// contiguous F32 dst of `dst_ld` elements per token. Returns false (writing
// nothing) when scratch or cuBLAS is unavailable. Synchronizes the default stream.
bool tsg_cuda_q4k_lora_gemm_bf16(const void* w_q4k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                                 int64_t T, float* dst, int64_t dst_ld, int nparts, const void* const* downs,
                                 const void* const* ups, const int64_t* ranks, const int64_t* outs,
                                 const int64_t* offsets, int factor_f32, int x_swiglu, int flags);

// `flags` as tsg_cuda_q4k_lora_gemm_bf16's (2: the int8 route may keep the weight's rows).
bool tsg_cuda_q4k_gemm_bf16(const void* w_q4k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                            int64_t T, float* dst, int64_t dst_ld, int flags)
{
    return tsg_cuda_q4k_lora_gemm_bf16(w_q4k, K, N, x, x_row_stride, T, dst, dst_ld, 0, nullptr, nullptr,
                                       nullptr, nullptr, nullptr, 0, 0, flags & 2);
}

// As tsg_cuda_q4k_gemm_bf16, with LoRA updates merged into the weight first:
// rows [offsets[i], offsets[i] + outs[i]) of W gain up_i * down_i, where down_i is
// [ranks[i], K] and up_i [outs[i], ranks[i]] row-major (ggml [K, rank] and
// [rank, out]), F16 (or F32 with factor_f32). This is the y = W x + up (down x) of
// the unmerged graph with the sum moved onto the weight: the update is formed in
// F32 and added to the dequantized row before its single BF16 rounding. With
// x_swiglu, each x row holds fc1's [gate | value] (2K floats) and the GEMM reads
// SwiGLU of it (narrow_swiglu_bf16).
//
// `flags` concern the int8 route only (tsg_cuda_int8_scale.h): 1 lets it leave dst as
// int32 sums for a reader that asks for them, 2 lets it keep the weight's int8 rows
// between calls (int8_kept; the weight and its factors must stay where they are until
// tsg_cuda_q4k_gemm_release). An x that holds pending sums is read as such by the int8
// route and scaled to F32 in place before any other.
bool tsg_cuda_q4k_lora_gemm_bf16(const void* w_q4k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                                 int64_t T, float* dst, int64_t dst_ld, int nparts, const void* const* downs,
                                 const void* const* ups, const int64_t* ranks, const int64_t* outs,
                                 const int64_t* offsets, int factor_f32, int x_swiglu, int flags)
{
    if (K % 256 != 0 || K <= 0 || N <= 0 || T <= 0) return false;
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_handle(s)) return false;
    const std::size_t wNeed = (std::size_t) N * K * sizeof(__nv_bfloat16);
    const std::size_t xNeed = (std::size_t) T * K * sizeof(__nv_bfloat16);
    if (ensure(s.w, s.wBytes, wNeed) == nullptr || ensure(s.x, s.xBytes, xNeed) == nullptr) return false;
    auto* wb = static_cast<__nv_bfloat16*>(s.w);
    auto* xb = static_cast<__nv_bfloat16*>(s.x);

    tsg_stage::Clock clock;
    auto lap = [&](const char* what) {
        if (!tsg_stage::enabled()) return;
        char stage[64];
        std::snprintf(stage, sizeof(stage), "gemm %lldx%lld%s %s", (long long) K, (long long) N,
                      x_swiglu ? " swiglu" : "", what);
        clock.lap(stage);
    };

    // The F32 LoRA update, formed when a route needs it (the int8 route does not once
    // it holds the merged rows).
    float* delta = nullptr;
    auto merge = [&]() -> bool {
        if (nparts <= 0 || delta != nullptr) return true;
        if (ensure(s.d, s.dBytes, (std::size_t) N * K * sizeof(float)) == nullptr) return false;
        float* d = static_cast<float*>(s.d);
        int64_t covered = 0;
        for (int i = 0; i < nparts; i++) covered += outs[i];
        if (covered != N && cudaMemsetAsync(d, 0, (std::size_t) N * K * sizeof(float), nullptr) != cudaSuccess)
            return false;
        const float one = 1.0f, zero = 0.0f;
        const cudaDataType_t ft = factor_f32 ? CUDA_R_32F : CUDA_R_16F;
        for (int i = 0; i < nparts; i++)
        {
            // Column-major: delta' (K x out, ld K) = down' (K x rank, ld K) * up' (rank x out, ld rank).
            if (cublasGemmEx(s.handle, CUBLAS_OP_N, CUBLAS_OP_N, (int) K, (int) outs[i], (int) ranks[i], &one,
                             downs[i], ft, (int) K, ups[i], ft, (int) ranks[i], &zero,
                             d + offsets[i] * K, CUDA_R_32F, (int) K,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        delta = d;
        lap("lora");
        return true;
    };

#if defined(TSG_CUDA_FP8_GEMM)
    const bool int8 = (int8_use() & FP8_DIT) != 0;
    const Int8Pending* xin = nullptr;
    if (auto it = s.pending.find(x); it != s.pending.end())
    {
        if (int8 && reads_pending(it->second, x_row_stride, K, x_swiglu, T)) xin = &it->second;
        else if (!int8_settle(s, x)) return false;
    }
    if (int8)
    {
        bool hit = false;
        Int8Kept* keep = (flags & 2) != 0
            ? int8_kept(s, w_q4k, K, N, nparts, downs, ups, ranks, outs, offsets, factor_f32, hit) : nullptr;
        if (!hit && !merge()) return false;
        if (int8_gemm(s, 12, w_q4k, delta, K, N, x, x_row_stride, x_swiglu, T, dst, dst_ld, xin, (flags & 1) != 0, keep, lap))
        {
            if (xin != nullptr) int8_consumed(s, x);
            return true;
        }
        if (keep != nullptr && !keep->ready)
        {
            int8_free_codes(keep->codes);
            s.int8Kept.erase(w_q4k);
        }
        if (!int8_settle(s, x)) return false;
    }
    if (!merge()) return false;
    if ((fp8_use() & FP8_DIT) != 0
        && fp8_gemm(s, w_q4k, delta, K, N, x, x_row_stride, x_swiglu, T, dst, dst_ld, lap))
        return true;
#else
    (void) flags;
    if (!merge()) return false;
#endif

    const long long blocks = (long long) N * (K / 256);
    dequant_q4k_bf16<<<(unsigned int) blocks, 128>>>(static_cast<const BlockQ4K*>(w_q4k), delta, wb, blocks);
    lap("dequant");
    if (x_swiglu)
        narrow_swiglu_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    else
        narrow_rows_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    lap("narrow");

    const float alpha = 1.0f, beta = 0.0f;
    // Column-major: dst (N x T, ld dst_ld) = W^T' (K x N, ld K)^T * x' (K x T, ld K).
    const cublasStatus_t st = cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                           (int) N, (int) T, (int) K, &alpha,
                                           wb, CUDA_R_16BF, (int) K,
                                           xb, CUDA_R_16BF, (int) K, &beta,
                                           dst, CUDA_R_32F, (int) dst_ld,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("multiply");
    return ok;
}

// dst[n, t] = sum_k W[n, k] * act(x)[t, k] for a contiguous BF16 W of N rows by K (a
// DiT read from a BF16 release, MiniMax-H3-Image's): act is x or, with x_swiglu,
// SwiGLU of x's [gate | value] rows. The weight goes to cuBLAS as it is, the
// activations narrowed to BF16, F32 accumulation and result; --diffusion-products int8 takes
// the int8 route instead (int8_gemm). Synchronizes the default stream.
bool tsg_cuda_bf16_gemm(const void* w_bf16, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                        int x_swiglu, int64_t T, float* dst, int64_t dst_ld)
{
    if (K <= 0 || N <= 0 || T <= 0) return false;
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_handle(s)) return false;
    if (ensure(s.x, s.xBytes, (std::size_t) T * K * sizeof(__nv_bfloat16)) == nullptr) return false;
    auto* xb = static_cast<__nv_bfloat16*>(s.x);
#if defined(TSG_CUDA_FP8_GEMM)
    // Neither route here reads int32 sums or leaves them: an x still pending becomes F32
    // first (h3_deferrable does not offer one).
    if (!int8_settle(s, x)) return false;
#endif

    tsg_stage::Clock clock;
    auto lap = [&](const char* what) {
        if (!tsg_stage::enabled()) return;
        char stage[64];
        std::snprintf(stage, sizeof(stage), "gemm bf16 %lldx%lld%s %s", (long long) K, (long long) N,
                      x_swiglu ? " swiglu" : "", what);
        clock.lap(stage);
    };
#if defined(TSG_CUDA_FP8_GEMM)
    // The int8 route rounds each weight row from its BF16 values on every call (a memory-bound pass of three bytes an
    // element, small beside the multiply), so nothing extra stays resident.
    if ((int8_use() & FP8_DIT) != 0 && ensure(s.w, s.wBytes, (std::size_t) N * K) != nullptr &&
        int8_gemm(s, 30, w_bf16, nullptr, K, N, x, x_row_stride, x_swiglu, T, dst, dst_ld, nullptr, false, nullptr, lap))
        return true;
#endif
    if (x_swiglu)
        narrow_swiglu_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    else
        narrow_rows_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    lap("narrow");
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                           (int) N, (int) T, (int) K, &alpha,
                                           w_bf16, CUDA_R_16BF, (int) K,
                                           xb, CUDA_R_16BF, (int) K, &beta,
                                           dst, CUDA_R_32F, (int) dst_ld,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("multiply");
    return ok;
}

// Whether tsg_cuda_lora_gemm_bf16 serves LoRA updates: the BF16 cuBLAS route, or with --diffusion-products int8 the
// int8 route with the update unmerged in its kernel (int8_lora_gemm), on sm_80 or newer; not the FP8 DiT route
// (TS_H3_FP8_MATMUL), which merges the update into its own weight rows (tsg_cuda_q4k_lora_gemm_bf16). TS_H3_INT8_GEMM=lt
// (cuBLASLt's int8 GEMM, which has no room for the update) leaves int8's updates to the graph's own ops, as before.
bool tsg_cuda_lora_gemm_supported(void)
{
    if (!tsg_cuda_q4k_gemm_supported()) return false;
#if defined(TSG_CUDA_FP8_GEMM)
    if ((int8_use() & FP8_DIT) != 0 && !int8_mma_enabled()) return false;
    if ((int8_use() & FP8_DIT) == 0 && (fp8_use() & FP8_DIT) != 0) return false;
#endif
    return true;
}

// Whether --diffusion-products int8 runs the DiT's wide products on int8 tensor cores here (sm_80 or newer): then Q6_K
// weights take the route as well as Q4_K and BF16 ones (their products leave ggml's q8_1-guarded MMQ, as Metal's route
// takes them).
bool tsg_cuda_int8_dit_products(void)
{
#if defined(TSG_CUDA_FP8_GEMM)
    return tsg_cuda_q4k_gemm_supported() && (int8_use() & FP8_DIT) != 0;
#else
    return false;
#endif
}

// The unmerged LoRA update on the BF16 cuBLAS route, in the base product's GEMM:
//   dst[n, t] = sum_k W[n, k] act(x)[t, k] + sum_p up_p[n - off_p] . (down_p act(x)[t])
// for a contiguous W of N rows by K: Q4_K (12) or Q6_K (14), dequantized per call as tsg_cuda_q4k_gemm_bf16 does, or BF16
// (30), read as it is. act is x or, with x_swiglu, SwiGLU of x's [gate | value] rows. Part p: down_p [ranks[p], K] and up_p
// [outs[p], ranks[p]] row-major (ggml [K, rank] and [rank, out]), F16 (F32 with factor_f32), updating rows
// [offsets[p], offsets[p] + outs[p]).
//
// The activations are narrowed once into rows of K + R (R the parts' ranks) and the shrink s = down act(x) lands, BF16, in
// the R columns after them. A dequantized W is laid out the same way, [W | up] with each part's up in its columns on its
// slot's rows and zeros elsewhere, so one GEMM of depth K + R computes the product and the update together: the [N, T]
// update is never written, read or added, and no [N, K] merged weight is formed (tsg_cuda_q4k_lora_gemm_bf16's route). A
// BF16 W is copied into those rows when that moves fewer bytes than the alternative, its product as it is with each
// part's expand accumulated into its rows of dst (beta 1): the copy reads W and writes it once (about 4 N K bytes), the
// accumulation reads and writes dst (8 N T), so the copy wins below K = 2 T (qkv, out and fc1 at 4 MP; fc2 and smaller
// pictures accumulate). The factors and the shrink are BF16 here (the base operands' type); their rounding is far below
// the base product's own BF16 rounding of the activations. Synchronizes the default stream.
bool tsg_cuda_lora_gemm_bf16(int wtype, const void* w, int64_t K, int64_t N, const float* x, int64_t x_row_stride, int64_t T,
                             float* dst, int64_t dst_ld, int nparts, const void* const* downs, const void* const* ups,
                             const int64_t* ranks, const int64_t* outs, const int64_t* offsets, int factor_f32, int x_swiglu,
                             int flags)
{
    if (K <= 0 || N <= 0 || T <= 0 || nparts <= 0 || nparts > 3) return false;
    if ((wtype == 12 || wtype == 14) && K % 256 != 0) return false;
    if (wtype != 12 && wtype != 14 && wtype != 30) return false;
    int64_t R = 0;
    for (int p = 0; p < nparts; p++)
    {
        if (ranks[p] <= 0 || outs[p] <= 0 || offsets[p] < 0 || offsets[p] + outs[p] > N) return false;
        R += ranks[p];
    }
    if (R % 8 != 0) return false;   // BF16 tensor-core rows: the set pads ranks to 16
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_handle(s)) return false;
#if defined(TSG_CUDA_FP8_GEMM)
    if (auto it = s.pending.find(x); it != s.pending.end() && !int8_settle(s, x)) return false;
    // --diffusion-products int8: the base product on int8 tensor cores with the update unmerged in the same kernel.
    if ((int8_use() & FP8_DIT) != 0)
    {
        tsg_stage::Clock clock8;
        auto lap8 = [&](const char* what) {
            if (!tsg_stage::enabled()) return;
            char stage[64];
            std::snprintf(stage, sizeof(stage), "lora-int8 %s %lldx%lld%s %s",
                          wtype == 30 ? "bf16" : wtype == 14 ? "q6k" : "q4k", (long long) K, (long long) N,
                          x_swiglu ? " swiglu" : "", what);
            clock8.lap(stage);
        };
        if (int8_lora_gemm(s, wtype, w, K, N, x, x_row_stride, T, dst, dst_ld, nparts, downs, ups, ranks, outs, offsets,
                           factor_f32, x_swiglu, (flags & 2) != 0, lap8))
            return true;
        static bool said = false;
        if (!said)
        {
            said = true;
            std::fprintf(stderr, "[h3-int8] a LoRA product (%lld x %lld, %d part(s)) is not whole int8 tiles; such "
                                 "products run on BF16.\n", (long long) K, (long long) N, nparts);
        }
    }
#else
    (void) flags;
#endif
    const int64_t ld = K + R;
    int64_t upElems = 0;
    for (int p = 0; p < nparts; p++) upElems += outs[p] * ranks[p];
    const bool quantized = wtype != 30;
    // A BF16 weight goes through the K + R rows too when copying it there is cheaper than accumulating into dst.
    const bool concat = quantized || K < 2 * T;
    // Scratch: the weight rows [N, ld] (quantized), the activations [T, ld], the downs [R, K] and the ups, BF16; the shrink
    // [R, T]; the parts' table.
    const std::size_t wNeed = concat ? (std::size_t) N * ld * sizeof(__nv_bfloat16) : 0;
    const std::size_t xNeed = (std::size_t) T * ld * sizeof(__nv_bfloat16);
    const std::size_t dNeed = ((std::size_t) R * K + (std::size_t) upElems + (std::size_t) R * T) * sizeof(__nv_bfloat16) +
                              (std::size_t) 5 * 3 * sizeof(long long) + 256;
    if ((concat && ensure(s.w, s.wBytes, wNeed) == nullptr) || ensure(s.x, s.xBytes, xNeed) == nullptr ||
        ensure(s.d, s.dBytes, dNeed) == nullptr)
        return false;
    auto* wb = static_cast<__nv_bfloat16*>(s.w);
    auto* xb = static_cast<__nv_bfloat16*>(s.x);
    auto* db = static_cast<__nv_bfloat16*>(s.d);
    __nv_bfloat16* ub = db + (std::size_t) R * K;
    __nv_bfloat16* sb = ub + upElems;
    auto* meta = reinterpret_cast<long long*>(
        (reinterpret_cast<std::uintptr_t>(sb + (std::size_t) R * T) + 255) / 256 * 256);

    tsg_stage::Clock clock;
    auto lap = [&](const char* what) {
        if (!tsg_stage::enabled()) return;
        char stage[64];
        std::snprintf(stage, sizeof(stage), "lora-gemm %s %lldx%lld%s %s", wtype == 30 ? "bf16" : wtype == 14 ? "q6k" : "q4k",
                      (long long) K, (long long) N, x_swiglu ? " swiglu" : "", what);
        clock.lap(stage);
    };

    // The factors as BF16: the downs stacked [R, K], each up [out_p, rank_p].
    long long hostMeta[15];
    int64_t col = 0, upAt = 0;
    for (int p = 0; p < nparts; p++)
    {
        factor_bf16<<<grid_for(ranks[p] * K), 256>>>(downs[p], factor_f32, K, db + col * K, K, K, ranks[p]);
        factor_bf16<<<grid_for(outs[p] * ranks[p]), 256>>>(ups[p], factor_f32, ranks[p], ub + upAt, ranks[p], ranks[p], outs[p]);
        hostMeta[5 * p + 0] = offsets[p];
        hostMeta[5 * p + 1] = outs[p];
        hostMeta[5 * p + 2] = col;
        hostMeta[5 * p + 3] = ranks[p];
        hostMeta[5 * p + 4] = upAt;
        col += ranks[p];
        upAt += outs[p] * ranks[p];
    }
    // The activations into rows of ld, then the shrink into the extension columns.
    narrow_rows_bf16_ld<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, x_swiglu, xb, ld, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    const float one = 1.0f, zero = 0.0f;
    // Column-major: s' (R x T, ld R) = down'^T (R x K) * act' (K x T, ld ld).
    if (cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) R, (int) T, (int) K, &one,
                     db, CUDA_R_16BF, (int) K, xb, CUDA_R_16BF, (int) ld, &zero,
                     sb, CUDA_R_16BF, (int) R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        return false;
    // s into the activation rows' extension columns.
    if (cudaMemcpy2DAsync(xb + K, (std::size_t) ld * sizeof(__nv_bfloat16), sb, (std::size_t) R * sizeof(__nv_bfloat16),
                          (std::size_t) R * sizeof(__nv_bfloat16), (std::size_t) T, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess)
        return false;
    lap("shrink");

    if (concat)
    {
        const long long blocksPerRow = K / 256, blocks = (long long) N * blocksPerRow;
        if (wtype == 12)
            dequant_q4k_bf16_ld<<<(unsigned int) blocks, 128>>>(static_cast<const BlockQ4K*>(w), wb, blocks, blocksPerRow, ld);
        else if (wtype == 14)
            dequant_q6k_bf16_ld<<<(unsigned int) blocks, 64>>>(static_cast<const uint8_t*>(w), wb, blocks, blocksPerRow, ld);
        else if (cudaMemcpy2DAsync(wb, (std::size_t) ld * sizeof(__nv_bfloat16), w, (std::size_t) K * sizeof(__nv_bfloat16),
                                   (std::size_t) K * sizeof(__nv_bfloat16), (std::size_t) N, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess)
            return false;
        if (cudaMemcpyAsync(meta, hostMeta, sizeof(long long) * 5 * nparts, cudaMemcpyHostToDevice, nullptr) != cudaSuccess)
            return false;
        lora_ext_bf16<<<grid_for(R * N), 256>>>(wb, ld, K, R, N, ub, meta, nparts);
        if (cudaGetLastError() != cudaSuccess) return false;
        lap("dequant");
        // Column-major: dst (N x T, ld dst_ld) = [W | up]^T' (ld x N)^T * [act | s]' (ld x T).
        if (cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) ld, &one,
                         wb, CUDA_R_16BF, (int) ld, xb, CUDA_R_16BF, (int) ld, &zero,
                         dst, CUDA_R_32F, (int) dst_ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
    }
    else
    {
        // The BF16 weight as it is, then each part's expand into its rows (beta 1).
        if (cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one,
                         w, CUDA_R_16BF, (int) K, xb, CUDA_R_16BF, (int) ld, &zero,
                         dst, CUDA_R_32F, (int) dst_ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        for (int p = 0; p < nparts; p++)
            if (cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) outs[p], (int) T, (int) ranks[p], &one,
                             ub + hostMeta[5 * p + 4], CUDA_R_16BF, (int) ranks[p],
                             xb + K + hostMeta[5 * p + 2], CUDA_R_16BF, (int) ld, &one,
                             dst + offsets[p], CUDA_R_32F, (int) dst_ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
    }
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("multiply");
    return ok;
}

bool tsg_cuda_q6k_swiglu_gemm(const void* w_q6k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                              int x_swiglu, int64_t T, float* dst, int64_t dst_ld, int flags);

// tsg_cuda_q4k_gemm_bf16 for a contiguous Q6_K W (the tensors a Q4_K_M file keeps at
// six bits): dequantized to BF16 per call, one cuBLAS GEMM with F32 accumulation; with
// --diffusion-products int8 the int8 route (int8_gemm), whose rows `flags` 2 lets it keep.
bool tsg_cuda_q6k_gemm_bf16(const void* w_q6k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                            int64_t T, float* dst, int64_t dst_ld, int flags)
{
    return tsg_cuda_q6k_swiglu_gemm(w_q6k, K, N, x, x_row_stride, 0, T, dst, dst_ld, flags);
}

// tsg_cuda_q4k_gemm_bf16 for a contiguous Q5_K W (the tensors a Q4_K_M or Q5_K file keeps at five bits): dequantized
// to BF16 per call (ggml's dequantize_row_q5_K arithmetic in F32, rounded once), the activations or, with x_swiglu, the
// SwiGLU of fc1's [gate | value] rows narrowed to BF16, one cuBLAS GEMM with F32 accumulation. It has no int8 form: the
// offload offers a Q5_K product only for this route. Synchronizes the default stream.
bool tsg_cuda_q5k_gemm_bf16(const void* w_q5k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                            int x_swiglu, int64_t T, float* dst, int64_t dst_ld)
{
    if (K % 256 != 0 || K <= 0 || N <= 0 || T <= 0) return false;
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_handle(s)) return false;
    const std::size_t wNeed = (std::size_t) N * K * sizeof(__nv_bfloat16);
    const std::size_t xNeed = (std::size_t) T * K * sizeof(__nv_bfloat16);
    if (ensure(s.w, s.wBytes, wNeed) == nullptr || ensure(s.x, s.xBytes, xNeed) == nullptr) return false;
#if defined(TSG_CUDA_FP8_GEMM)
    if (!int8_settle(s, x)) return false;
#endif
    tsg_stage::Clock clock;
    auto lap = [&](const char* what) {
        if (!tsg_stage::enabled()) return;
        char stage[64];
        std::snprintf(stage, sizeof(stage), "gemm q5k %lldx%lld%s %s", (long long) K, (long long) N,
                      x_swiglu ? " swiglu" : "", what);
        clock.lap(stage);
    };
    auto* wb = static_cast<__nv_bfloat16*>(s.w);
    auto* xb = static_cast<__nv_bfloat16*>(s.x);
    const long long blocks = (long long) N * (K / 256);
    dequant_q5k_bf16<<<(unsigned int) blocks, 128>>>(static_cast<const BlockQ5K*>(w_q5k), wb, blocks);
    lap("dequant");
    if (x_swiglu)
        narrow_swiglu_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    else
        narrow_rows_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    lap("narrow");
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                           (int) N, (int) T, (int) K, &alpha,
                                           wb, CUDA_R_16BF, (int) K,
                                           xb, CUDA_R_16BF, (int) K, &beta,
                                           dst, CUDA_R_32F, (int) dst_ld,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    const bool ok = cudaStreamSynchronize(nullptr) == cudaSuccess;
    lap("multiply");
    return ok;
}

// dst[n, t] = sum_k W[n, k] * act(x)[t, k] for a contiguous Q4_K (12), Q5_K (13) or Q6_K (14) W: act is x or, with
// x_swiglu, SwiGLU of x's [gate | value] rows (2K floats each). Q4_K and Q6_K take the int8 route with
// --diffusion-products int8 (flags 2: the weight's rows may be kept), else cuBLAS BF16 as tsg_cuda_q4k_gemm_bf16; Q5_K
// has the BF16 route alone. Synchronizes the default stream.
bool tsg_cuda_quant_gemm(int wtype, const void* w, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                         int x_swiglu, int64_t T, float* dst, int64_t dst_ld, int flags)
{
    if (wtype == 12)
        return tsg_cuda_q4k_lora_gemm_bf16(w, K, N, x, x_row_stride, T, dst, dst_ld, 0, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, 0, x_swiglu, flags & 2);
    if (wtype == 13) return tsg_cuda_q5k_gemm_bf16(w, K, N, x, x_row_stride, x_swiglu, T, dst, dst_ld);
    if (wtype == 14) return tsg_cuda_q6k_swiglu_gemm(w, K, N, x, x_row_stride, x_swiglu, T, dst, dst_ld, flags);
    return false;
}

// TS_H3_CUDA_F32_PRODUCTS for a block-quantized weight: dst[n, t] = sum_k W[n, k] * x[t, k] with W's values as ggml
// dequantizes them (F32, not rounded to BF16 or int8), the activations as they are, and one cublasSgemm on a pedantic
// handle (F32 operands, no TF32). It is the reference the BF16, int8 and MMQ products of a real checkpoint are measured
// against, not a route anything takes by default: twice the BF16 route's weight scratch and a fraction of its speed.
// Q4_K (12), Q5_K (13), Q6_K (14) with K a multiple of 256, Q8_0 (8) with K a multiple of 32. Synchronizes the default
// stream.
bool tsg_cuda_quant_gemm_f32(int wtype, const void* w, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                             int64_t T, float* dst, int64_t dst_ld)
{
    if (K <= 0 || N <= 0 || T <= 0) return false;
    const bool k256 = wtype == 12 || wtype == 13 || wtype == 14;
    if (!(k256 && K % 256 == 0) && !(wtype == 8 && K % 32 == 0)) return false;
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_pedantic(s)) return false;
    if (ensure(s.d, s.dBytes, (std::size_t) N * K * sizeof(float)) == nullptr) return false;
#if defined(TSG_CUDA_FP8_GEMM)
    if (!int8_settle(s, x)) return false;
#endif
    auto* wf = static_cast<float*>(s.d);
    const long long blocks = (long long) N * (K / (k256 ? 256 : 32));
    if (wtype == 12) dequant_q4k_f32<<<(unsigned int) blocks, 128>>>(static_cast<const BlockQ4K*>(w), wf, blocks);
    else if (wtype == 13) dequant_q5k_f32<<<(unsigned int) blocks, 128>>>(static_cast<const BlockQ5K*>(w), wf, blocks);
    else if (wtype == 14) dequant_q6k_f32<<<(unsigned int) blocks, 64>>>(static_cast<const uint8_t*>(w), wf, blocks);
    else dequant_q8_0_f32<<<(unsigned int) ((blocks + 7) / 8), 256>>>(static_cast<const uint8_t*>(w), wf, blocks);
    if (cudaGetLastError() != cudaSuccess) return false;
    const float alpha = 1.0f, beta = 0.0f;
    // Column-major: dst (N x T, ld dst_ld) = W' (K x N, ld K)^T * x' (K x T, ld x_row_stride).
    if (cublasSgemm(s.pedantic, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, wf, (int) K, x,
                    (int) x_row_stride, &beta, dst, (int) dst_ld) != CUBLAS_STATUS_SUCCESS)
        return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

bool tsg_cuda_q6k_swiglu_gemm(const void* w_q6k, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                              int x_swiglu, int64_t T, float* dst, int64_t dst_ld, int flags)
{
    if (K % 256 != 0 || K <= 0 || N <= 0 || T <= 0) return false;
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_handle(s)) return false;
    const std::size_t wNeed = (std::size_t) N * K * sizeof(__nv_bfloat16);
    const std::size_t xNeed = (std::size_t) T * K * sizeof(__nv_bfloat16);
    if (ensure(s.w, s.wBytes, wNeed) == nullptr || ensure(s.x, s.xBytes, xNeed) == nullptr) return false;
#if defined(TSG_CUDA_FP8_GEMM)
    if (!int8_settle(s, x)) return false;
    if ((int8_use() & FP8_DIT) != 0)
    {
        tsg_stage::Clock clock;
        auto lap = [&](const char* what) {
            if (!tsg_stage::enabled()) return;
            char stage[64];
            std::snprintf(stage, sizeof(stage), "gemm q6k %lldx%lld %s", (long long) K, (long long) N, what);
            clock.lap(stage);
        };
        bool hit = false;
        Int8Kept* keep = (flags & 2) != 0
            ? int8_kept(s, w_q6k, K, N, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, hit) : nullptr;
        if (int8_gemm(s, 14, w_q6k, nullptr, K, N, x, x_row_stride, x_swiglu, T, dst, dst_ld, nullptr, false, keep, lap))
            return true;
        if (keep != nullptr && !keep->ready)
        {
            int8_free_codes(keep->codes);
            s.int8Kept.erase(w_q6k);
        }
    }
#else
    (void) flags;
#endif
    auto* wb = static_cast<__nv_bfloat16*>(s.w);
    auto* xb = static_cast<__nv_bfloat16*>(s.x);
    const long long blocks = (long long) N * (K / 256);
    dequant_q6k_bf16<<<(unsigned int) blocks, 64>>>(static_cast<const uint8_t*>(w_q6k), wb, blocks);
    if (x_swiglu)
        narrow_swiglu_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    else
        narrow_rows_bf16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, xb, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                           (int) N, (int) T, (int) K, &alpha,
                                           wb, CUDA_R_16BF, (int) K,
                                           xb, CUDA_R_16BF, (int) K, &beta,
                                           dst, CUDA_R_32F, (int) dst_ld,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

// dst[n, t] = sum_k W[n, k] * act(x)[t, k] for a contiguous F16 W of N rows by K: the
// video VAE's projections. act is x (plus x_bias when given) or, with swiglu, SwiGLU
// of x's [gate | value] rows (2K floats each, x_bias then 2K long), narrowed to F16;
// the GEMM accumulates in F32 into an F32 dst. Synchronizes the default stream.
bool tsg_cuda_f16_gemm(const void* w_f16, int64_t K, int64_t N, const float* x, int64_t x_row_stride,
                       const float* x_bias, int swiglu, int64_t T, float* dst, int64_t dst_ld, int flags)
{
    if (K <= 0 || N <= 0 || T <= 0) return false;
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!ensure_handle(s)) return false;
    if (ensure(s.x, s.xBytes, (std::size_t) T * K * sizeof(__half)) == nullptr) return false;
#if defined(TSG_CUDA_FP8_GEMM)
    // `flags` and a pending x: as tsg_cuda_q4k_lora_gemm_bf16 (1 = dst may stay int32).
    const bool int8 = (int8_use() & FP8_VAE) != 0;
    const Int8Pending* xin = nullptr;
    if (auto it = s.pending.find(x); it != s.pending.end())
    {
        if (int8 && reads_pending(it->second, x_row_stride, K, swiglu, T)) xin = &it->second;
        else if (!int8_settle(s, x)) return false;
    }
    if (int8)
    {
        if (int8_f16_gemm(s, w_f16, K, N, x, x_row_stride, x_bias, swiglu, T, dst, dst_ld, xin, (flags & 1) != 0))
        {
            if (xin != nullptr) int8_consumed(s, x);
            return true;
        }
        if (!int8_settle(s, x)) return false;
    }
    if ((fp8_use() & FP8_VAE) != 0
        && fp8_f16_gemm(s, w_f16, K, N, x, x_row_stride, x_bias, swiglu, T, dst, dst_ld))
        return true;
#else
    (void) flags;
#endif
    auto* xh = static_cast<__half*>(s.x);
    narrow_rows_f16<<<grid_for((long long) T * K), 256>>>(x, x_row_stride, x_bias, swiglu, xh, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                           (int) N, (int) T, (int) K, &alpha,
                                           w_f16, CUDA_R_16F, (int) K,
                                           xh, CUDA_R_16F, (int) K, &beta,
                                           dst, CUDA_R_32F, (int) dst_ld,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

// The readers' side of a product left as int32 sums (tsg_cuda_int8_scale.h).
bool tsg_cuda_int8_pending(const void* data, const uint32_t** rowpeak, const uint32_t** tokpeak, int64_t* rows,
                           int64_t* ld)
{
#if defined(TSG_CUDA_FP8_GEMM)
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.pending.find(data);
    if (it == s.pending.end()) return false;
    *rowpeak = it->second.rowpeak;
    *tokpeak = it->second.tokpeak;
    *rows = it->second.N;
    *ld = it->second.ld;
    return true;
#else
    (void) data; (void) rowpeak; (void) tokpeak; (void) rows; (void) ld;
    return false;
#endif
}

void tsg_cuda_int8_consumed(const void* data)
{
#if defined(TSG_CUDA_FP8_GEMM)
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    int8_consumed(s, data);
#else
    (void) data;
#endif
}

bool tsg_cuda_int8_materialize(const void* data)
{
#if defined(TSG_CUDA_FP8_GEMM)
    GemmState& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return int8_settle(s, data);
#else
    (void) data;
    return true;
#endif
}

int tsg_cuda_int8_forget_pending(void)
{
#if defined(TSG_CUDA_FP8_GEMM)
    int forgotten = 0;
    for_each_state([&](GemmState& s)
    {
        std::lock_guard<std::mutex> lock(s.mu);
        forgotten += int8_forget_pending(s);
    });
    return forgotten;
#else
    return 0;
#endif
}

// A weight tsg_cuda_f16_gemm is given has a new device copy, so another weight may now
// sit where one used to: drop what is kept by their addresses.
void tsg_cuda_f16_gemm_forget_weights(void)
{
#if defined(TSG_CUDA_FP8_GEMM)
    for_each_state([](GemmState& s)
    {
        std::lock_guard<std::mutex> lock(s.mu);
        fp8_forget_codes(s);
    });
#endif
}

// A Q4_K weight or LoRA factor tsg_cuda_q4k_lora_gemm_bf16 is given has a new device
// copy, so the int8 rows kept by those addresses may describe something else.
void tsg_cuda_q4k_gemm_forget_weights(void)
{
#if defined(TSG_CUDA_FP8_GEMM)
    for_each_state([](GemmState& s)
    {
        std::lock_guard<std::mutex> lock(s.mu);
        for (auto& kv : s.int8Kept) int8_free_codes(kv.second.codes);
        s.int8Kept.clear();
    });
#endif
}

void tsg_cuda_q4k_gemm_release(void)
{
    tsg_stage::dump("release");
    for_each_state([](GemmState& s)
    {
        std::lock_guard<std::mutex> lock(s.mu);
        if (s.w != nullptr) { cudaFree(s.w); s.w = nullptr; s.wBytes = 0; }
        if (s.x != nullptr) { cudaFree(s.x); s.x = nullptr; s.xBytes = 0; }
        if (s.d != nullptr) { cudaFree(s.d); s.d = nullptr; s.dBytes = 0; }
#if defined(TSG_CUDA_FP8_GEMM)
        fp8_release(s);     // the exponent guesses are host memory and stay
#endif
        if (s.handle != nullptr) cublasDestroy(s.handle);
        s.handle = nullptr;
        s.probed = false;
        s.usable = false;
        if (s.pedantic != nullptr) cublasDestroy(s.pedantic);
        s.pedantic = nullptr;
        s.pedanticProbed = false;
    });
}

// ---- test seams (InferenceWeb.Tests CudaWideInt8Tests, through GgmlCudaInt8)

#if defined(_WIN32)
#define TSG_CUDA_EXPORT __declspec(dllexport)
#else
#define TSG_CUDA_EXPORT __attribute__((visibility("default")))
#endif

// Tests (InferenceWeb.Tests GraphWideQuantRouteTests, through GgmlCudaWideProducts): a block-quantized weight's wide
// product on host data on the current CUDA device: weight `w` (`type` 12 Q4_K, 13 Q5_K, 14 Q6_K, or 8 Q8_0 for the F32
// form; K x N, its ggml bytes) times x (F32 [T, K]); out receives the F32 [T, N] product. `f32` 1 is the F32 reference
// product (tsg_cuda_quant_gemm_f32: TS_H3_CUDA_F32_PRODUCTS' form), 0 the route the process's products take
// (tsg_cuda_quant_gemm: cuBLAS BF16, or int8 under TSGgml_CudaInt8Override). 1 on success, 0 when it declined or failed.
TSG_CUDA_EXPORT int TSGgml_CudaQuantGemmProbe(int type, int64_t K, int64_t N, int64_t T, const void* w, int64_t wbytes,
                                              const float* x, int f32, float* out)
{
    if (K <= 0 || N <= 0 || T <= 0 || wbytes <= 0 || w == nullptr || x == nullptr || out == nullptr) return 0;
    void* dw = nullptr;
    void* dx = nullptr;
    void* dy = nullptr;
    const std::size_t xBytes = (std::size_t) (T * K) * sizeof(float), yBytes = (std::size_t) (T * N) * sizeof(float);
    bool ok = cudaMalloc(&dw, (std::size_t) wbytes) == cudaSuccess && cudaMalloc(&dx, xBytes) == cudaSuccess &&
              cudaMalloc(&dy, yBytes) == cudaSuccess &&
              cudaMemcpy(dw, w, (std::size_t) wbytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dx, x, xBytes, cudaMemcpyHostToDevice) == cudaSuccess;
    ok = ok && (f32 != 0
        ? tsg_cuda_quant_gemm_f32(type, dw, K, N, static_cast<const float*>(dx), K, T, static_cast<float*>(dy), N)
        : tsg_cuda_quant_gemm(type, dw, K, N, static_cast<const float*>(dx), K, 0, T, static_cast<float*>(dy), N, 0));
    ok = ok && cudaMemcpy(out, dy, yBytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    for (void* p : { dw, dx, dy })
        if (p != nullptr) cudaFree(p);
    tsg_cuda_q4k_gemm_release();
    return ok ? 1 : 0;
}

// Tests: -1 reads TS_DIFFUSION_PRODUCTS (the default), 0 turns the DiT's int8 route off, 1 on (as int8). Returns the
// previous value. The graph builder decides a LoRA product's node when it builds, so a test sets this first.
TSG_CUDA_EXPORT int TSGgml_CudaInt8Override(int mode)
{
#if defined(TSG_CUDA_FP8_GEMM)
    return g_int8_override.exchange(mode < 0 ? -1 : mode > 0 ? 1 : 0, std::memory_order_acq_rel);
#else
    (void) mode;
    return -1;
#endif
}

// Tests: the int8 route's steps on host data on the current CUDA device, with the production kernels: weight `w`
// (`type` 12 Q4_K, 14 Q6_K or 30 BF16; K x N, its ggml bytes) to int8 rows (wcodes [N, K], wpeak [N]), tokens x (F32
// [T, K]) to int8 rows (xcodes [T, K], xpeak [T]), and their product through tsg_cuda_int8_mma.cuh as int32 sums (sums
// [T, N]) and as the route's F32 result (out [T, N]). Any output may be null. 1 on success; 0 when the probe cannot run
// (no CUDA device of sm_80 or newer, a shape the kernel does not take: K % 256 for the K-quants, K % 64) or failed.
TSG_CUDA_EXPORT int TSGgml_CudaInt8Probe(int type, int64_t K, int64_t N, int64_t T, const void* w, int64_t wbytes,
                                         const float* x, int8_t* wcodes, float* wpeak, int8_t* xcodes, float* xpeak,
                                         int32_t* sums, float* out)
{
#if defined(TSG_CUDA_FP8_GEMM)
    if (!tsg_cuda_q4k_gemm_supported() || K <= 0 || N <= 0 || T <= 0 || K % 64 != 0 || w == nullptr || x == nullptr) return 0;
    void *dw = nullptr, *dx = nullptr, *dwc = nullptr, *dxc = nullptr, *dp = nullptr, *ds = nullptr, *dy = nullptr;
    auto release = [&] { for (void* p : { dw, dx, dwc, dxc, dp, ds, dy }) if (p != nullptr) cudaFree(p); };
    bool ok = cudaMalloc(&dw, (std::size_t) wbytes) == cudaSuccess &&
              cudaMalloc(&dx, (std::size_t) (T * K) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dwc, (std::size_t) (N * K)) == cudaSuccess &&
              cudaMalloc(&dxc, (std::size_t) (T * K)) == cudaSuccess &&
              cudaMalloc(&dp, (std::size_t) (N + T) * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&ds, (std::size_t) (T * N) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&dy, (std::size_t) (T * N) * sizeof(float)) == cudaSuccess &&
              cudaMemcpy(dw, w, (std::size_t) wbytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dx, x, (std::size_t) (T * K) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    auto* rowpeak = static_cast<uint32_t*>(dp);
    uint32_t* tokpeak = rowpeak + N;
    ok = ok && round_weight_rows(type, dw, nullptr, K, N, static_cast<int8_t*>(dwc), rowpeak) &&
         quant_rows(static_cast<const float*>(dx), K, nullptr, 0, nullptr, static_cast<int8_t*>(dxc), tokpeak, K, T);
    tsg_i8mma::Args a = int8_args(static_cast<const int8_t*>(dxc), static_cast<const int8_t*>(dwc), rowpeak, tokpeak, K, N,
                                  T, static_cast<float*>(ds), N);
    a.raw = 1;
    ok = ok && tsg_i8mma::launch<I8Tile>(a, nullptr);
    a.raw = 0;
    a.dst = static_cast<float*>(dy);
    ok = ok && tsg_i8mma::launch<I8Tile>(a, nullptr) && cudaDeviceSynchronize() == cudaSuccess;
    if (ok && wcodes != nullptr) ok = cudaMemcpy(wcodes, dwc, (std::size_t) (N * K), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && wpeak != nullptr) ok = cudaMemcpy(wpeak, rowpeak, (std::size_t) N * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && xcodes != nullptr) ok = cudaMemcpy(xcodes, dxc, (std::size_t) (T * K), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && xpeak != nullptr) ok = cudaMemcpy(xpeak, tokpeak, (std::size_t) T * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && sums != nullptr) ok = cudaMemcpy(sums, ds, (std::size_t) (T * N) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && out != nullptr) ok = cudaMemcpy(out, dy, (std::size_t) (T * N) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    release();
    return ok ? 1 : 0;
#else
    (void) type; (void) K; (void) N; (void) T; (void) w; (void) wbytes; (void) x; (void) wcodes; (void) wpeak;
    (void) xcodes; (void) xpeak; (void) sums; (void) out;
    return 0;
#endif
}

// Tests: tsg_cuda_lora_gemm_bf16 (the product of a LoRA'd projection, the graph's H3_FUSED_LORA_KCAT node) on host data
// on the current CUDA device, whichever route the process's products take (TSGgml_CudaInt8Override): weight `w` (`type`,
// K x N) and nparts parts, part p's down [ranks[p], K] and up [outs[p], ranks[p]] (F16, or F32 with factor_f32) at
// downs[p] and ups[p], updating rows [offsets[p], offsets[p] + outs[p]); x F32 [T, K] (with swiglu [T, 2K]). out
// receives the F32 [T, N] product. 1 on success, 0 when the route declined or failed.
TSG_CUDA_EXPORT int TSGgml_CudaLoraGemmProbe(int type, int64_t K, int64_t N, int64_t T, const void* w, int64_t wbytes,
                                             const float* x, int swiglu, int nparts, const void* const* downs,
                                             const void* const* ups, const int64_t* ranks, const int64_t* outs,
                                             const int64_t* offsets, int factor_f32, float* out)
{
    if (nparts <= 0 || nparts > 3 || K <= 0 || N <= 0 || T <= 0 || w == nullptr || x == nullptr || out == nullptr) return 0;
    const std::size_t fb = factor_f32 ? 4 : 2;
    const int64_t xk = swiglu ? 2 * K : K;
    std::vector<void*> blocks;
    auto upload = [&](const void* host, std::size_t bytes) -> void* {
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
        blocks.push_back(d);
        return cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? d : nullptr;
    };
    bool ok = true;
    void* dw = upload(w, (std::size_t) wbytes);
    void* dx = upload(x, (std::size_t) (T * xk) * sizeof(float));
    const void* dd[3] = {};
    const void* du[3] = {};
    for (int p = 0; p < nparts; p++)
    {
        dd[p] = upload(downs[p], (std::size_t) (ranks[p] * K) * fb);
        du[p] = upload(ups[p], (std::size_t) (outs[p] * ranks[p]) * fb);
        ok = ok && dd[p] != nullptr && du[p] != nullptr;
    }
    void* dy = nullptr;
    ok = ok && dw != nullptr && dx != nullptr && cudaMalloc(&dy, (std::size_t) (T * N) * sizeof(float)) == cudaSuccess;
    if (dy != nullptr) blocks.push_back(dy);
    ok = ok && tsg_cuda_lora_gemm_bf16(type, dw, K, N, static_cast<const float*>(dx), xk, T, static_cast<float*>(dy), N, nparts,
                                       dd, du, ranks, outs, offsets, factor_f32, swiglu, 0) &&
         cudaMemcpy(out, dy, (std::size_t) (T * N) * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    for (void* p : blocks) cudaFree(p);
    tsg_cuda_q4k_gemm_release();
    return ok ? 1 : 0;
}

} // extern "C"

#endif // TSG_GGML_USE_CUDA
