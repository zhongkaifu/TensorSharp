// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_cuda_int8_rot.h and tsg_int8_rot.h.
#if defined(TSG_GGML_USE_CUDA)

#include "tsg_cuda_int8_rot.h"
#include "tsg_int8_rot.h"
#include "tsg_cuda_int8_mma.cuh"
#include "ggml-backend-impl.h"
#include "tsg_cuda_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace
{
// What a row is read from.
enum Src : int { SRC_F32 = 0, SRC_SWIGLU = 1, SRC_F16 = 2, SRC_BF16 = 3, SRC_Q8_0 = 4, SRC_Q4_K = 5, SRC_Q5_K = 6, SRC_Q6_K = 7 };

struct RotqArgs
{
    const void* src = nullptr;      // float rows `stride` elements apart, or a quantized weight's blocks (rows whole)
    long long stride = 0;
    std::int8_t* codes = nullptr;   // [rows, ldc]
    long long ldc = 0;
    std::uint32_t* peak = nullptr;  // [rows] F32 bits
    int K = 0, rows = 0, group = 0;
};

// v, already scaled so that the row's peak is 127, rounded to int8.
__device__ __forceinline__ int i8_rn(float v)
{
    return (int) fminf(fmaxf(rintf(v), -127.0f), 127.0f);
}

// 127 / peak rounded as IEEE division rounds it, or 0 for a row of zeros or one whose peak is not finite.
__device__ __forceinline__ float i8_inv(float peak)
{
    return peak > 0.0f && peak <= 3.0e38f ? __fdiv_rn(127.0f, peak) : 0.0f;
}

__device__ __forceinline__ float half_at(const std::uint8_t* p)
{
    return __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
}

// ggml's get_scale_min_k4: sub-block j's 6-bit scale and min of a Q4_K / Q5_K block's 12 scale bytes.
__device__ __forceinline__ void scale_min_k4(const std::uint8_t* q, int j, int& sc, int& m)
{
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Row r's K values into v, as ggml dequantizes them (every operation rounded once, in ggml's order).
template <int SRC>
__device__ __forceinline__ void load_row(const RotqArgs& p, long long r, float* v)
{
    const int tid = threadIdx.x, bd = blockDim.x, K = p.K;
    if constexpr (SRC == SRC_F32)
    {
        const float* x = static_cast<const float*>(p.src) + r * p.stride;
        for (int c = tid; c < K; c += bd) v[c] = x[c];
    }
    else if constexpr (SRC == SRC_SWIGLU)
    {
        // Rows of [gate | value]: ggml-cuda's SwiGLU, silu(gate) * value with silu(g) = g / (1 + expf(-g)).
        const float* x = static_cast<const float*>(p.src) + r * p.stride;
        for (int c = tid; c < K; c += bd)
        {
            const float g = x[c];
            v[c] = (g / (1.0f + expf(-g))) * x[K + c];
        }
    }
    else if constexpr (SRC == SRC_F16)
    {
        const __half* x = static_cast<const __half*>(p.src) + r * p.stride;
        for (int c = tid; c < K; c += bd) v[c] = __half2float(x[c]);
    }
    else if constexpr (SRC == SRC_BF16)
    {
        const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(p.src) + r * p.stride;
        for (int c = tid; c < K; c += bd) v[c] = __bfloat162float(x[c]);
    }
    else if constexpr (SRC == SRC_Q8_0)
    {
        // block_q8_0: an F16 scale and 32 int8 quants (34 bytes).
        const std::uint8_t* row = static_cast<const std::uint8_t*>(p.src) + r * (long long) (K / 32) * 34;
        for (int c = tid; c < K; c += bd)
        {
            const std::uint8_t* b = row + (c >> 5) * 34;
            v[c] = __fmul_rn(half_at(b), (float) (std::int8_t) b[2 + (c & 31)]);
        }
    }
    else if constexpr (SRC == SRC_Q4_K || SRC == SRC_Q5_K)
    {
        // block_q4_K: d, dmin (F16), 12 scale bytes, 128 bytes of 4-bit quants (144 bytes). block_q5_K: the same head, 32
        // bytes of high bits, 128 of low nibbles (176 bytes). Quant byte b = 32 j + l holds weight l of 64-chunk j in its
        // low nibble and weight 32 + l in its high one; Q5_K's fifth bits are bits 2j and 2j + 1 of high byte l.
        constexpr int BLOCK = SRC == SRC_Q4_K ? 144 : 176, QS = SRC == SRC_Q4_K ? 16 : 48;
        const std::uint8_t* row = static_cast<const std::uint8_t*>(p.src) + r * (long long) (K / 256) * BLOCK;
        for (int i = tid; i < K / 2; i += bd)
        {
            const std::uint8_t* blk = row + (i >> 7) * BLOCK;
            const int b = i & 127, j = b >> 5, l = b & 31;
            const float d = half_at(blk), dmin = half_at(blk + 2);
            int sc0, m0, sc1, m1;
            scale_min_k4(blk + 4, 2 * j, sc0, m0);
            scale_min_k4(blk + 4, 2 * j + 1, sc1, m1);
            const int q = blk[QS + b];
            int lo = q & 0xF, hi = q >> 4;
            if constexpr (SRC == SRC_Q5_K)
            {
                const int h = blk[16 + l];
                lo += ((h >> (2 * j)) & 1) << 4;
                hi += ((h >> (2 * j + 1)) & 1) << 4;
            }
            const int at = (i >> 7) * 256 + j * 64 + l;
            // d * q - m as one fused multiply-add: what the C compilers make of ggml's dequantize_row_q4_K / q5_K where the
            // CPU has one, and what the option's kernels have always computed (tsg_cuda_q4k_gemm.cu q4k_pair, tsg_w8a8.metal).
            v[at] = __fmaf_rn(__fmul_rn(d, (float) sc0), (float) lo, -__fmul_rn(dmin, (float) m0));
            v[at + 32] = __fmaf_rn(__fmul_rn(d, (float) sc1), (float) hi, -__fmul_rn(dmin, (float) m1));
        }
    }
    else
    {
        // block_q6_K: the low four bits of each quant (128 bytes), the high two (64), sixteen int8 scales, the F16
        // super-block scale (210 bytes). Position (half, l) of a block holds four weights, 32 apart.
        const std::uint8_t* row = static_cast<const std::uint8_t*>(p.src) + r * (long long) (K / 256) * 210;
        for (int i = tid; i < K / 4; i += bd)
        {
            const std::uint8_t* blk = row + (i >> 6) * 210;
            const int pos = i & 63, half = pos >> 5, l = pos & 31;
            const std::uint8_t* ql = blk + 64 * half;
            const std::uint8_t* qh = blk + 128 + 32 * half;
            const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(blk + 192) + 8 * half;
            const float d = half_at(blk + 208);
            const int is = l >> 4, h = qh[l];
            const int q1 = (int) ((ql[l] & 0xF) | ((h & 3) << 4)) - 32;
            const int q2 = (int) ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
            const int q3 = (int) ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
            const int q4 = (int) ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
            float* y = v + (i >> 6) * 256 + 128 * half + l;
            y[0] = __fmul_rn(__fmul_rn(d, (float) sc[is]), (float) q1);
            y[32] = __fmul_rn(__fmul_rn(d, (float) sc[is + 2]), (float) q2);
            y[64] = __fmul_rn(__fmul_rn(d, (float) sc[is + 4]), (float) q3);
            y[96] = __fmul_rn(__fmul_rn(d, (float) sc[is + 6]), (float) q4);
        }
    }
}

// One block a row: load it into shared memory, rotate it there in blocks of `group` (a radix-4 butterfly pass a
// Kronecker factor of H4: (a, b, c, d) -> (h - d, h - c, h - b, h - a) with h = (a + b + c + d) / 2; every quad of a pass
// belongs to one thread), reduce the peak, write the codes four a word.
template <int SRC>
__global__ void rotq_rows(const RotqArgs p)
{
    extern __shared__ float smem[];
    float* v = smem;                // K values
    float* top = smem + p.K;        // blockDim.x slots
    const long long r = blockIdx.x;
    if (r >= p.rows) return;
    const int tid = threadIdx.x, bd = blockDim.x, K = p.K;

    load_row<SRC>(p, r, v);
    __syncthreads();

    for (int s = 1; s < p.group; s <<= 2)
    {
        for (int q = tid; q < K / 4; q += bd)
        {
            const int i = (q / s) * 4 * s + q % s;
            const float a = v[i], b = v[i + s], c = v[i + 2 * s], d = v[i + 3 * s];
            const float h = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(a, b), __fadd_rn(c, d)));
            v[i] = __fsub_rn(h, d);
            v[i + s] = __fsub_rn(h, c);
            v[i + 2 * s] = __fsub_rn(h, b);
            v[i + 3 * s] = __fsub_rn(h, a);
        }
        __syncthreads();
    }

    float m = 0.0f;
    for (int c = tid; c < K; c += bd) m = fmaxf(m, fabsf(v[c]));
    top[tid] = m;
    __syncthreads();
    for (int half = bd / 2; half > 0; half >>= 1)
    {
        if (tid < half) top[tid] = fmaxf(top[tid], top[tid + half]);
        __syncthreads();
    }
    const float peak = top[0];
    if (tid == 0) p.peak[r] = __float_as_uint(peak);
    const float inv = i8_inv(peak);
    std::uint32_t* o = reinterpret_cast<std::uint32_t*>(p.codes + r * p.ldc);
    for (int w = tid; w < K / 4; w += bd)
    {
        const float* f = v + 4 * w;
        const std::uint32_t c0 = (std::uint32_t) (i8_rn(__fmul_rn(f[0], inv)) & 0xFF);
        const std::uint32_t c1 = (std::uint32_t) (i8_rn(__fmul_rn(f[1], inv)) & 0xFF);
        const std::uint32_t c2 = (std::uint32_t) (i8_rn(__fmul_rn(f[2], inv)) & 0xFF);
        const std::uint32_t c3 = (std::uint32_t) (i8_rn(__fmul_rn(f[3], inv)) & 0xFF);
        o[w] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
}

// ---- the unmerged LoRA update beside a product ----

// x rows (or the SwiGLU of [gate | value] rows) narrowed to BF16 [rows, cols]: the shrink's operand.
__global__ void narrow_rows_bf16(const float* __restrict__ x, long long stride, int swiglu, __nv_bfloat16* __restrict__ out,
                                 long long cols, long long rows)
{
    const long long n = cols * rows;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
    {
        const long long r = i / cols, c = i - r * cols;
        float v = x[r * stride + c];
        if (swiglu) v = (v / (1.0f + expf(-v))) * x[r * stride + cols + c];
        out[i] = __float2bfloat16_rn(v);
    }
}

// An F16 or F32 matrix of rows x cols (row-major) to BF16.
__global__ void factor_bf16(const void* __restrict__ src, int f32, __nv_bfloat16* __restrict__ dst, long long n)
{
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long) gridDim.x * blockDim.x)
        dst[i] = __float2bfloat16_rn(f32 ? static_cast<const float*>(src)[i] : __half2float(static_cast<const __half*>(src)[i]));
}

int grid_for(long long n)
{
    const long long blocks = (n + 255) / 256;
    return (int) (blocks < 1048576 ? blocks : 1048576);
}

// A ggml device's LoRA scratch: the activations as BF16, the factors as BF16, the shrink; its cuBLAS handle. By ggml's device
// index and not by GPU: emulated devices of one GPU (GGML_CUDA_DEVICES) launch on streams of their own, and a product of one
// may still be reading what another would write here.
struct LoraState
{
    std::mutex mu;
    cublasHandle_t handle = nullptr;
    void* x = nullptr; std::size_t xBytes = 0;
    void* f = nullptr; std::size_t fBytes = 0;
};
constexpr int kLoraDevices = 16;
LoraState& lora_state(int device)
{
    static LoraState s[kLoraDevices];
    return s[device >= 0 && device < kLoraDevices ? device : 0];
}

void* ensure(void*& p, std::size_t& have, std::size_t need)
{
    if (p != nullptr && have >= need) return p;
    if (p != nullptr) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc(&p, need) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return nullptr; }
    have = need;
    return p;
}

// A step of the form that did not run, said on stderr the first few times (the caller then fails the graph or the probe).
bool failed(const char* what, cudaError_t error, long long a = 0, long long b = 0)
{
    static std::atomic<int> said{ 0 };
    if (said.fetch_add(1, std::memory_order_relaxed) < 12)
        std::fprintf(stderr, "[diffusion-products] int8 on ggml_cuda: %s (%lld, %lld): %s\n", what, a, b,
                     error == cudaSuccess ? "refused" : cudaGetErrorString(error));
    return false;
}

// The backend's CUDA ordinal, current on this thread.
int select(ggml_backend_t backend)
{
    const int device = static_cast<ggml_backend_cuda_context*>(backend->context)->device;
    if (tsg_cuda_set_device(device) != cudaSuccess) (void) cudaGetLastError();
    return tsg_cuda_ordinal(device);
}

cudaStream_t stream_of(ggml_backend_t backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    return context->stream(context->device, 0);
}

// The shared memory a block may ask for on `device` (bytes; 0 unknown).
int smem_limit(int device)
{
    static std::mutex mutex;
    static std::vector<int> known;
    std::lock_guard<std::mutex> lock(mutex);
    if (known.size() <= static_cast<std::size_t>(device)) known.resize(device + 1);
    if (known[device] == 0)
    {
        // What a kernel may opt into, less what the driver keeps of it for itself (1 KB a block from sm_80).
        int most = 0, reserved = 0;
        if (cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) { (void) cudaGetLastError(); most = -1; }
        if (cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device) != cudaSuccess) { (void) cudaGetLastError(); reserved = 1024; }
        most -= reserved > 0 ? reserved : 0;
        known[device] = most > 0 ? most : -1;
    }
    return known[device] > 0 ? known[device] : 0;
}

// The threads a row of K takes: the A40's measurements for the unrotated pass (512; 1024 from K = 8192), a power of two
// for the peak's reduction.
int threads_for(int K) { return K >= 8192 ? 1024 : K >= 2048 ? 512 : 256; }

template <int SRC>
bool launch_rotq(const RotqArgs& p, int device, cudaStream_t stream)
{
    const int threads = threads_for(p.K);
    const std::size_t smem = (static_cast<std::size_t>(p.K) + threads) * sizeof(float);
    const int limit = smem_limit(device);
    if (device < 0 || limit <= 0 || smem > static_cast<std::size_t>(limit) || p.rows <= 0 || p.K % 4 != 0)
        return failed("a row wider than a block's shared memory", cudaSuccess, p.K, limit);
    {
        // Shared memory past the default cap is granted a kernel on a device as far as a row has needed it.
        static std::mutex mutex;
        static std::vector<std::size_t> granted;
        std::lock_guard<std::mutex> lock(mutex);
        if (granted.size() <= static_cast<std::size_t>(device)) granted.resize(device + 1);
        if (granted[device] < smem)
        {
            const cudaError_t e = cudaFuncSetAttribute(rotq_rows<SRC>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
            if (e != cudaSuccess)
            {
                (void) cudaGetLastError();
                return failed("shared memory not granted", e, static_cast<long long>(smem), limit);
            }
            granted[device] = smem;
        }
    }
    // The thread's last error is sticky: one an earlier call left unread (a caller that went by return codes) is not this
    // launch's.
    (void) cudaGetLastError();
    rotq_rows<SRC><<<static_cast<unsigned>(p.rows), threads, smem, stream>>>(p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return failed("the rotation kernel did not launch", e, p.K, p.rows);
    return true;
}

bool launch_rotq_type(int type, const RotqArgs& p, int device, cudaStream_t stream)
{
    switch (type)
    {
    case GGML_TYPE_F32: return launch_rotq<SRC_F32>(p, device, stream);
    case GGML_TYPE_F16: return launch_rotq<SRC_F16>(p, device, stream);
    case GGML_TYPE_BF16: return launch_rotq<SRC_BF16>(p, device, stream);
    case GGML_TYPE_Q8_0: return launch_rotq<SRC_Q8_0>(p, device, stream);
    case GGML_TYPE_Q4_K: return launch_rotq<SRC_Q4_K>(p, device, stream);
    case GGML_TYPE_Q5_K: return launch_rotq<SRC_Q5_K>(p, device, stream);
    case GGML_TYPE_Q6_K: return launch_rotq<SRC_Q6_K>(p, device, stream);
    default: return false;
    }
}

// The product's tile, measured on an A40 at the DiT's shapes (eng/validation/CudaW8a8; tsg_cuda_q4k_gemm.cu's): 128 tokens
// x 256 weight rows a CTA, 8 warps of 64 x 64, three stages of 64-byte k tiles.
using I8Tile = tsg_i8mma::Cfg<128, 256, 2, 4, 3>;

tsg_i8mma::Args gemm_args(const std::int8_t* xq, const std::uint32_t* xpeak, const std::int8_t* wq, const std::uint32_t* wpeak,
                          std::int64_t K, std::int64_t N, std::int64_t T, float* dst, std::int64_t ld)
{
    tsg_i8mma::Args a;
    a.x = xq; a.w = wq; a.dst = dst; a.rowpeak = wpeak; a.tokpeak = xpeak;
    a.ldx = K; a.ldw = K; a.ldd = ld;
    a.T = (int) T; a.N = (int) N; a.K = (int) K;
    return a;
}
} // namespace

namespace tsg
{
bool cuda_int8_rot_available(ggml_backend* backend)
{
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) return false;
    static std::mutex mutex;
    static std::vector<signed char> known;   // by CUDA ordinal: 1 the kernels run, -1 not
    const int device = tsg_cuda_ordinal(static_cast<ggml_backend_cuda_context*>(backend->context)->device);
    std::lock_guard<std::mutex> lock(mutex);
    if (known.size() <= static_cast<std::size_t>(device)) known.resize(device + 1);
    if (known[device] == 0)
    {
        int major = 0;
        known[device] = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 8 ? 1 : -1;
    }
    return known[device] > 0;
}

bool cuda_int8_rot_converts(int type)
{
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K
        || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

std::int64_t cuda_int8_rot_max_k(ggml_backend* backend)
{
    if (!cuda_int8_rot_available(backend)) return 0;
    const int limit = smem_limit(tsg_cuda_ordinal(static_cast<ggml_backend_cuda_context*>(backend->context)->device));
    return limit <= 0 ? 0 : (static_cast<std::int64_t>(limit) / static_cast<std::int64_t>(sizeof(float)) - 1024) / 64 * 64;
}

bool cuda_int8_rot_convert(ggml_backend* backend, int type, const void* stored, std::int64_t K, std::int64_t N, int group,
                           void* codes, void* peaks)
{
    if (!cuda_int8_rot_available(backend) || K > cuda_int8_rot_max_k(backend)) return false;
    const int device = select(backend);
    const cudaStream_t stream = cudaStreamPerThread;
    RotqArgs p;
    p.src = stored;
    p.stride = K;
    p.codes = static_cast<std::int8_t*>(codes);
    p.ldc = K;
    p.peak = static_cast<std::uint32_t*>(peaks);
    p.K = static_cast<int>(K);
    p.rows = static_cast<int>(N);
    p.group = group;
    if (!launch_rotq_type(type, p, device, stream)) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
}

bool cuda_int8_rot_tokens(ggml_backend* backend, ggml_tensor* node, int group, bool swiglu)
{
    const ggml_tensor* x = node->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] % sizeof(float) != 0) return false;
    const std::int64_t K = swiglu ? x->ne[0] / 2 : x->ne[0], T = x->ne[1];
    if (K > cuda_int8_rot_max_k(backend) || T > 0x7fffffffLL || ggml_nelements(node) < int8_rot_tokens_bytes(K, T))
        return failed("tokens the kernel does not take", cudaSuccess, K, T);
    const int device = select(backend);
    auto* at = static_cast<std::int8_t*>(node->data);
    RotqArgs p;
    p.src = x->data;
    p.stride = static_cast<long long>(x->nb[1] / sizeof(float));
    p.codes = at;
    p.ldc = K;
    p.peak = reinterpret_cast<std::uint32_t*>(at + int8_rot_tokens_peaks_at(K, T));
    p.K = static_cast<int>(K);
    p.rows = static_cast<int>(T);
    p.group = group;
    return swiglu ? launch_rotq<SRC_SWIGLU>(p, device, stream_of(backend)) : launch_rotq<SRC_F32>(p, device, stream_of(backend));
}

bool cuda_int8_rot_gemm(ggml_backend* backend, ggml_tensor* node, const Int8Rot* weight)
{
    const ggml_tensor* tokens = node->src[0];
    if (weight == nullptr || tokens == nullptr || node->type != GGML_TYPE_F32) return false;
    const std::int64_t K = weight->K, N = weight->N, T = node->ne[1];
    if (node->ne[0] != N || ggml_nelements(tokens) < int8_rot_tokens_bytes(K, T)) return failed("a product whose operands disagree", cudaSuccess, K, T);
    (void) select(backend);
    const auto* xq = static_cast<const std::int8_t*>(tokens->data);
    const tsg_i8mma::Args a = gemm_args(xq, reinterpret_cast<const std::uint32_t*>(xq + int8_rot_tokens_peaks_at(K, T)),
                                        static_cast<const std::int8_t*>(weight->codes), static_cast<const std::uint32_t*>(weight->peaks),
                                        K, N, T, static_cast<float*>(node->data), static_cast<std::int64_t>(node->nb[1] / sizeof(float)));
    if (!tsg_i8mma::launch<I8Tile>(a, stream_of(backend)))
        return failed("the product did not launch", cudaGetLastError(), weight->K, weight->N);
    return true;
}
bool cuda_int8_rot_lora_takes(std::int64_t N, std::int64_t slot_rows, int mask, const std::int64_t* ranks, int nparts)
{
    // The product kernel's update tiles: ranks of whole 32-column tiles, slots of whole 256-row tiles (the last may end the weight).
    if (nparts <= 0 || nparts > 3 || mask <= 0 || mask >= 8 || slot_rows <= 0) return false;
    int n = 0;
    for (int slot = 0; slot < 3; slot++)
    {
        if ((mask & (1 << slot)) == 0) continue;
        const std::int64_t row0 = slot * slot_rows, end = row0 + slot_rows;
        if (n >= nparts || ranks[n] <= 0 || ranks[n] % 32 != 0 || row0 % I8Tile::BN != 0 || end > N
            || (slot_rows % I8Tile::BN != 0 && end != N))
            return false;
        n++;
    }
    return n == nparts;
}

bool cuda_int8_rot_gemm_lora(ggml_backend* backend, ggml_tensor* node, const Int8Rot* weight, int mask, std::int64_t slot_rows,
                             bool swiglu)
{
    const ggml_tensor* tokens = node->src[0];
    const ggml_tensor* x = node->src[1];
    if (weight == nullptr || tokens == nullptr || x == nullptr || node->type != GGML_TYPE_F32) return false;
    const std::int64_t K = weight->K, N = weight->N, T = node->ne[1];
    if (node->ne[0] != N || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[1] != T
        || ggml_nelements(tokens) < int8_rot_tokens_bytes(K, T))
        return false;
    const void* downs[3]; const void* ups[3];
    std::int64_t ranks[3], outs[3], offsets[3];
    int n = 0;
    for (int slot = 0; slot < 3; slot++)
    {
        if ((mask & (1 << slot)) == 0) continue;
        const ggml_tensor* down = node->src[2 + 2 * n];
        const ggml_tensor* up = node->src[3 + 2 * n];
        if (down == nullptr || up == nullptr || down->ne[0] != K || up->ne[0] != down->ne[1] || up->ne[1] != slot_rows) return false;
        downs[n] = down->data; ups[n] = up->data;
        ranks[n] = down->ne[1]; outs[n] = up->ne[1];
        offsets[n] = static_cast<std::int64_t>(slot) * slot_rows;
        n++;
    }
    if (!cuda_int8_rot_lora_takes(N, slot_rows, mask, ranks, n)) return false;
    const int f32 = node->src[2]->type == GGML_TYPE_F32 ? 1 : 0;
    std::int64_t R = 0, upElems = 0;
    for (int p = 0; p < n; p++) { R += ranks[p]; upElems += outs[p] * ranks[p]; }

    (void) select(backend);
    const cudaStream_t stream = stream_of(backend);
    LoraState& s = lora_state(static_cast<ggml_backend_cuda_context*>(backend->context)->device);
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.handle == nullptr && cublasCreate(&s.handle) != CUBLAS_STATUS_SUCCESS) { s.handle = nullptr; return false; }
    if (cublasSetStream(s.handle, stream) != CUBLAS_STATUS_SUCCESS) return false;
    const std::size_t fNeed = (static_cast<std::size_t>(R * K) + static_cast<std::size_t>(upElems) + static_cast<std::size_t>(R * T))
                              * sizeof(__nv_bfloat16);
    if (ensure(s.x, s.xBytes, static_cast<std::size_t>(T * K) * sizeof(__nv_bfloat16)) == nullptr || ensure(s.f, s.fBytes, fNeed) == nullptr)
        return false;
    auto* xb = static_cast<__nv_bfloat16*>(s.x);
    auto* db = static_cast<__nv_bfloat16*>(s.f);
    __nv_bfloat16* ub = db + R * K;
    __nv_bfloat16* sb = ub + upElems;

    const auto* xq = static_cast<const std::int8_t*>(tokens->data);
    tsg_i8mma::Args a = gemm_args(xq, reinterpret_cast<const std::uint32_t*>(xq + int8_rot_tokens_peaks_at(K, T)),
                                  static_cast<const std::int8_t*>(weight->codes), static_cast<const std::uint32_t*>(weight->peaks),
                                  K, N, T, static_cast<float*>(node->data), static_cast<std::int64_t>(node->nb[1] / sizeof(float)));
    a.s = sb;
    a.lds = R;
    a.nparts = n;
    std::int64_t col = 0, upAt = 0;
    for (int p = 0; p < n; p++)
    {
        // The factors as BF16: the downs stacked [R, K], each up [out, rank].
        factor_bf16<<<grid_for(ranks[p] * K), 256, 0, stream>>>(downs[p], f32, db + col * K, ranks[p] * K);
        factor_bf16<<<grid_for(outs[p] * ranks[p]), 256, 0, stream>>>(ups[p], f32, ub + upAt, outs[p] * ranks[p]);
        a.part[p].up = ub + upAt;
        a.part[p].row0 = static_cast<int>(offsets[p]);
        a.part[p].rows = static_cast<int>(outs[p]);
        a.part[p].col = static_cast<int>(col);
        a.part[p].rank = static_cast<int>(ranks[p]);
        col += ranks[p];
        upAt += outs[p] * ranks[p];
    }
    narrow_rows_bf16<<<grid_for(T * K), 256, 0, stream>>>(static_cast<const float*>(x->data), static_cast<long long>(x->nb[1] / sizeof(float)),
                                                         swiglu ? 1 : 0, xb, K, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    const float one = 1.0f, zero = 0.0f;
    // Column-major: s' (R x T, ld R) = down'^T (R x K) * act' (K x T, ld K).
    if (cublasGemmEx(s.handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(R), static_cast<int>(T), static_cast<int>(K), &one, db,
                     CUDA_R_16BF, static_cast<int>(K), xb, CUDA_R_16BF, static_cast<int>(K), &zero, sb, CUDA_R_16BF,
                     static_cast<int>(R), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        return false;
    if (!tsg_i8mma::launch<I8Tile>(a, stream))
        return failed("the product did not launch", cudaGetLastError(), weight->K, weight->N);
    return true;
}

void cuda_int8_rot_release()
{
    int previous = 0;
    const bool restore = cudaGetDevice(&previous) == cudaSuccess;
    for (int d = 0; d < kLoraDevices; d++)
    {
        LoraState& s = lora_state(d);
        std::lock_guard<std::mutex> lock(s.mu);
        if (s.handle == nullptr && s.x == nullptr && s.f == nullptr) continue;
        if (tsg_cuda_set_device(d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        if (s.x != nullptr) { cudaFree(s.x); s.x = nullptr; s.xBytes = 0; }
        if (s.f != nullptr) { cudaFree(s.f); s.f = nullptr; s.fBytes = 0; }
        if (s.handle != nullptr) { cublasDestroy(s.handle); s.handle = nullptr; }
    }
    if (restore) cudaSetDevice(previous);
}
} // namespace tsg

// ---- test seam (InferenceWeb.Tests CudaInt8RotTests, through GgmlInt8Rot)

#if defined(_WIN32)
#define TSG_CUDA_EXPORT __declspec(dllexport)
#else
#define TSG_CUDA_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

// Tests: the form's steps on host data on the current CUDA device, with the production kernels: weight `w` (ggml `type`,
// [K, N], its bytes) to rotated int8 rows (wcodes [N, K], wpeak [N]), tokens x (F32 [T, K], or [T, 2K] with swiglu) to
// rotated int8 rows (xcodes [T, K], xpeak [T]), and their product through tsg_cuda_int8_mma.cuh as int32 sums (sums [T, N])
// and as the form's F32 result (out [T, N]). Any output may be null. 1 on success; 0 when the probe cannot run (no CUDA
// device of sm_80 or newer, a type the device does not dequantize, a K that is not whole tiles or wider than the shared
// memory) or failed.
TSG_CUDA_EXPORT int TSGgml_CudaInt8RotProbe(int type, int64_t K, int64_t N, int64_t T, int group, const void* w, int64_t wbytes,
                                            const float* x, int swiglu, int8_t* wcodes, float* wpeak, int8_t* xcodes, float* xpeak,
                                            int32_t* sums, float* out)
{
    int device = 0, major = 0;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        major < 8)
    {
        failed("probe: no sm_80 device", cudaGetLastError(), device, major);
        return 0;
    }
    if (K <= 0 || N <= 0 || T <= 0 || K % 64 != 0 || w == nullptr || x == nullptr || !tsg::cuda_int8_rot_converts(type))
    {
        failed("probe: a shape or type the device kernels do not take", cudaSuccess, K, type);
        return 0;
    }
    const int64_t xk = swiglu ? 2 * K : K;
    void *dw = nullptr, *dx = nullptr, *dwc = nullptr, *dxc = nullptr, *dp = nullptr, *ds = nullptr, *dy = nullptr;
    auto release = [&] { for (void* p : { dw, dx, dwc, dxc, dp, ds, dy }) if (p != nullptr) cudaFree(p); };
    bool ok = cudaMalloc(&dw, (std::size_t) wbytes) == cudaSuccess &&
              cudaMalloc(&dx, (std::size_t) (T * xk) * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&dwc, (std::size_t) (N * K)) == cudaSuccess &&
              cudaMalloc(&dxc, (std::size_t) (T * K)) == cudaSuccess &&
              cudaMalloc(&dp, (std::size_t) (N + T) * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&ds, (std::size_t) (T * N) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(&dy, (std::size_t) (T * N) * sizeof(float)) == cudaSuccess &&
              cudaMemcpy(dw, w, (std::size_t) wbytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dx, x, (std::size_t) (T * xk) * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    auto* rowpeak = static_cast<uint32_t*>(dp);
    uint32_t* tokpeak = rowpeak + N;
    if (ok)
    {
        RotqArgs pw;
        pw.src = dw; pw.stride = K; pw.codes = static_cast<int8_t*>(dwc); pw.ldc = K; pw.peak = rowpeak;
        pw.K = (int) K; pw.rows = (int) N; pw.group = group;
        RotqArgs px;
        px.src = dx; px.stride = xk; px.codes = static_cast<int8_t*>(dxc); px.ldc = K; px.peak = tokpeak;
        px.K = (int) K; px.rows = (int) T; px.group = group;
        ok = launch_rotq_type(type, pw, device, nullptr) &&
             (swiglu ? launch_rotq<SRC_SWIGLU>(px, device, nullptr) : launch_rotq<SRC_F32>(px, device, nullptr));
        if (ok)
        {
            const cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) ok = failed("probe: the rotation kernels failed", e, K, N);
        }
    }
    else
        failed("probe: device memory", cudaGetLastError(), wbytes, T * xk);
    tsg_i8mma::Args a = gemm_args(static_cast<const int8_t*>(dxc), tokpeak, static_cast<const int8_t*>(dwc), rowpeak, K, N, T,
                                  static_cast<float*>(ds), N);
    a.raw = 1;
    if (ok && !tsg_i8mma::launch<I8Tile>(a, nullptr)) ok = failed("probe: the product did not launch", cudaGetLastError(), K, N);
    a.raw = 0;
    a.dst = static_cast<float*>(dy);
    if (ok && !tsg_i8mma::launch<I8Tile>(a, nullptr)) ok = failed("probe: the scaled product did not launch", cudaGetLastError(), K, N);
    if (ok)
    {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) ok = failed("probe: the product failed", e, K, N);
    }
    if (ok && wcodes != nullptr) ok = cudaMemcpy(wcodes, dwc, (std::size_t) (N * K), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && wpeak != nullptr) ok = cudaMemcpy(wpeak, rowpeak, (std::size_t) N * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && xcodes != nullptr) ok = cudaMemcpy(xcodes, dxc, (std::size_t) (T * K), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && xpeak != nullptr) ok = cudaMemcpy(xpeak, tokpeak, (std::size_t) T * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && sums != nullptr) ok = cudaMemcpy(sums, ds, (std::size_t) (T * N) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok && out != nullptr) ok = cudaMemcpy(out, dy, (std::size_t) (T * N) * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    release();
    return ok ? 1 : 0;
}

} // extern "C"

#endif // TSG_GGML_USE_CUDA
