// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ---------------------------------------------------------------------------
// Fused DeepSeek V4 (Flash) CUDA kernels + the TensorSharp fused-op backend.
//
// The DSV4 decode graph is launch-bound: ~7.8K ggml nodes per token, most of
// them tiny elementwise/view chains. These kernels collapse the hot chains
// (compressors, attention prologue/epilogue, MoE routing/reduction, clamped
// SwiGLU, hyper-connection gates, top-k visibility masks) into single
// launches.
//
// Injection works without touching the vendored ggml: the graph builder emits
// GGML_OP_CUSTOM nodes (public ggml_custom_4d API) whose userdata points at a
// tsg_dsv4_fused_desc, and the ggml-backend implemented here runs them.
//
// That backend is registered with ggml_backend_sched INSTEAD OF the CUDA
// backend it wraps, not alongside it, and claims the CUDA device's ops and
// buffer types as well as its own fused nodes. Ordinary nodes are forwarded to
// the CUDA backend as graph views; fused nodes launch here. Everything goes to
// the CUDA backend's own stream, asynchronously, so one device's whole subgraph
// is a single ordered submission.
//
// Registering both backends is what the earlier design did, and it is why this
// matters: the scheduler splits the graph wherever the backend changes, which a
// DeepSeek V4.1 layer does about 14 times. That cost 565 splits per decode
// token, each ~5.6 nodes of work, and a blocking host synchronization at every
// one of the 564 boundaries.
// ---------------------------------------------------------------------------

#include "ggml_ops_dsv4_fused.h"
#include "ggml_ops_matmul_precision.h"
#include "ggml_ops_attention_precision.h"
#include "ggml_ops_q8_precision.h"
#include "dsv41_quant.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda/common.cuh"   // ggml_backend_cuda_context (stream access)

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

bool tsg_dsv4_cuda_supports_native_bf16(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) return false;
    const auto * context = static_cast<const ggml_backend_cuda_context *>(backend->context);
    const int cc = ggml_cuda_info().devices[context->device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float tsg_dsv4_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static __device__ __forceinline__ float tsg_dsv4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// per-element softmax-weighted window compression from [state ring | scratch]
// sources, RMS norm, table-driven RoPE, F16 cache commit — one thread block
// per compressed row — followed by the state-ring persist update.
static __global__ void tsg_dsv4_compress_f32(
        const float * __restrict__ kv_scr,
        const float * __restrict__ sc_scr,
        const float * __restrict__ ring_kv,
        const float * __restrict__ ring_sc,
        const float * __restrict__ norm_w,
        const float * __restrict__ rope_tab,
        const int32_t * __restrict__ read_idxs,
        const int32_t * __restrict__ write_meta,
        half * __restrict__ cache,
        const int n_blocks,
        const int ratio,
        const int coff,
        const int head,
        const int n_rope,
        const float eps,
        const int ss) {
    const int b = blockIdx.x;
    if (b >= n_blocks) {
        return;
    }

    const int64_t cw = (int64_t) coff * head;
    const int W = coff * ratio;

    const int64_t cache_row = write_meta[2*b + 0];
    const int64_t pos       = write_meta[2*b + 1];

    __shared__ float sh_out[512];
    __shared__ float sh_red[256];

    float acc2 = 0.0f;

    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        float m  = -INFINITY;
        float se = 0.0f;
        float sv = 0.0f;

        for (int w = 0; w < W; ++w) {
            const bool prev = coff == 2 && w < ratio;
            const int32_t idx = prev ? read_idxs[(int64_t) b*ratio + w]
                : coff == 2 ? read_idxs[(int64_t) ratio*n_blocks + (int64_t) b*ratio + (w - ratio)]
                            : read_idxs[(int64_t) b*ratio + w];
            const int64_t off = (coff == 2 && !prev) ? head : 0;

            const bool from_ring = idx <= ss;
            const int64_t src_off = from_ring ? (int64_t) idx * cw + off + d
                                              : (int64_t) (idx - ss - 1) * cw + off + d;
            const float sc = from_ring ? ring_sc[src_off] : sc_scr[src_off];
            const float kv = from_ring ? ring_kv[src_off] : kv_scr[src_off];

            if (sc > m) {
                const float r = expf(m - sc); // 0 when m == -inf
                se *= r;
                sv *= r;
                m = sc;
            }
            // guard the -inf boundary rows: expf(-inf - -inf) would be NaN
            const float e = sc == -INFINITY ? 0.0f : expf(sc - m);
            se += e;
            sv += e * kv;
        }

        const float out = se > 0.0f ? sv/se : 0.0f;
        sh_out[d] = out;
        acc2 += out*out;
    }

    // block-wide sum of squares for the RMS norm
    sh_red[threadIdx.x] = acc2;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_red[threadIdx.x] += sh_red[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float scale = rsqrtf(sh_red[0]/head + eps);

    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        sh_out[d] *= scale * norm_w[d];
    }
    __syncthreads();

    // RoPE (normal/interleaved pairs) on the last n_rope dims + F16 store
    const int base = head - n_rope;
    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        float v = sh_out[d];
        if (d >= base) {
            const int i = (d - base) >> 1;
            const float c = rope_tab[pos*n_rope + 2*i + 0];
            const float s = rope_tab[pos*n_rope + 2*i + 1];
            const float x0 = sh_out[base + 2*i + 0];
            const float x1 = sh_out[base + 2*i + 1];
            v = ((d - base) & 1) == 0 ? x0*c - x1*s : x0*s + x1*c;
        }
        cache[cache_row*head + d] = __float2half(v);
    }
}

static __global__ void tsg_dsv4_persist_f32(
        const float * __restrict__ kv_scr,
        const float * __restrict__ sc_scr,
        float * __restrict__ ring_kv,
        float * __restrict__ ring_sc,
        const int32_t * __restrict__ persist_meta,
        const int np,
        const int64_t cw) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (int64_t) np * cw) {
        return;
    }

    const int p = (int) (t / cw);
    const int64_t d = t % cw;

    const int64_t src  = persist_meta[2*p + 0];
    const int64_t drow = persist_meta[2*p + 1];

    ring_kv[drow*cw + d] = kv_scr[src*cw + d];
    ring_sc[drow*cw + d] = sc_scr[src*cw + d];
}

// blockIdx.x in [0, n_head]: heads 0..n_head-1 normalize+rope q into dst,
// block n_head normalizes+ropes kv and commits it (F16) into the SWA ring.
static __global__ void tsg_dsv4_attn_prep_f32(
        const float * __restrict__ q_raw,     // [head*n_head, nt]
        const float * __restrict__ kv_raw,    // [head, nt]
        const float * __restrict__ kv_norm_w, // [head]
        const float * __restrict__ rope_tab,  // [n_rope, n_ctx]
        const int32_t * __restrict__ pos,     // [nt]
        half * __restrict__ ring,             // [head, ring_rows]
        const int64_t * __restrict__ raw_idxs,// [nt]
        float * __restrict__ dst,             // [head, n_head, nt]
        const int n_head,
        const int head,
        const int n_rope,
        const float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;

    __shared__ float sh[512];
    __shared__ float sh_red[256];

    const bool is_kv = h == n_head;
    const float * src = is_kv ? kv_raw + (int64_t) t * head
                              : q_raw + (int64_t) t * head * n_head + (int64_t) h * head;

    float acc2 = 0.0f;
    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        const float v = src[d];
        sh[d] = v;
        acc2 += v*v;
    }
    sh_red[threadIdx.x] = acc2;
    __syncthreads();
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh_red[threadIdx.x] += sh_red[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float scale = rsqrtf(sh_red[0]/head + eps);

    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        sh[d] *= is_kv ? scale * kv_norm_w[d] : scale;
    }
    __syncthreads();

    const int rbase = head - n_rope;
    const int64_t p = pos[t];

    if (is_kv) {
        half * out = ring + raw_idxs[t] * head;
        for (int d = threadIdx.x; d < head; d += blockDim.x) {
            float v = sh[d];
            if (d >= rbase) {
                const int i = (d - rbase) >> 1;
                const float c = rope_tab[p*n_rope + 2*i + 0];
                const float s = rope_tab[p*n_rope + 2*i + 1];
                const float x0 = sh[rbase + 2*i + 0];
                const float x1 = sh[rbase + 2*i + 1];
                v = ((d - rbase) & 1) == 0 ? x0*c - x1*s : x0*s + x1*c;
            }
            out[d] = __float2half(v);
        }
    } else {
        float * out = dst + (int64_t) t * head * n_head + (int64_t) h * head;
        for (int d = threadIdx.x; d < head; d += blockDim.x) {
            float v = sh[d];
            if (d >= rbase) {
                const int i = (d - rbase) >> 1;
                const float c = rope_tab[p*n_rope + 2*i + 0];
                const float s = rope_tab[p*n_rope + 2*i + 1];
                const float x0 = sh[rbase + 2*i + 0];
                const float x1 = sh[rbase + 2*i + 1];
                v = ((d - rbase) & 1) == 0 ? x0*c - x1*s : x0*s + x1*c;
            }
            out[d] = v;
        }
    }
}

// inverse RoPE on the tail dims of each attention output head + store in the
// grouped output layout [group_dim, nt, n_groups].
static __global__ void tsg_dsv4_attn_finish_f32(
        const float * __restrict__ attn,     // [head*n_head, nt]
        const float * __restrict__ rope_tab, // [n_rope, n_ctx]
        const int32_t * __restrict__ pos,    // [nt]
        float * __restrict__ dst,            // [group_dim, nt, n_groups]
        const int n_head,
        const int head,
        const int n_rope,
        const int heads_per_group,
        const int nt) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;

    __shared__ float sh[512];

    const float * src = attn + (int64_t) t * head * n_head + (int64_t) h * head;
    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        sh[d] = src[d];
    }
    __syncthreads();

    const int rbase = head - n_rope;
    const int64_t p = pos[t];
    const int g  = h / heads_per_group;
    const int hg = h % heads_per_group;
    const int64_t group_dim = (int64_t) heads_per_group * head;

    float * out = dst + (int64_t) g * group_dim * nt + (int64_t) t * group_dim + (int64_t) hg * head;

    for (int d = threadIdx.x; d < head; d += blockDim.x) {
        float v = sh[d];
        if (d >= rbase) {
            // inverse (transpose) rotation of the forward RoPE
            const int i = (d - rbase) >> 1;
            const float c = rope_tab[p*n_rope + 2*i + 0];
            const float s = rope_tab[p*n_rope + 2*i + 1];
            const float x0 = sh[rbase + 2*i + 0];
            const float x1 = sh[rbase + 2*i + 1];
            v = ((d - rbase) & 1) == 0 ? x0*c + x1*s : -x0*s + x1*c;
        }
        out[d] = v;
    }
}

// sel = sqrt(softplus(logits)) + bias; ids = top-k (descending, ties to the
// lower index). One block of 256 threads per token, n_expert <= 1024.
static __global__ void tsg_dsv4_moe_topk_f32(
        const float * __restrict__ logits, // [n_expert, nt]
        const float * __restrict__ bias,   // [n_expert]
        int32_t * __restrict__ dst,        // [n_used, nt]
        const int n_expert,
        const int n_used) {
    const int t = blockIdx.x;

    extern __shared__ float sh_sel[]; // [n_expert]
    __shared__ float sh_val[256];
    __shared__ int   sh_idx[256];

    const float * lg = logits + (int64_t) t * n_expert;
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        sh_sel[e] = sqrtf(tsg_dsv4_softplus(lg[e])) + bias[e];
    }
    __syncthreads();

    for (int k = 0; k < n_used; ++k) {
        float best = -INFINITY;
        int bidx = -1;
        for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
            const float v = sh_sel[e];
            if (v > best || (v == best && e < bidx)) {
                best = v;
                bidx = e;
            }
        }
        sh_val[threadIdx.x] = best;
        sh_idx[threadIdx.x] = bidx;
        __syncthreads();
        for (int s = blockDim.x/2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                const float ov = sh_val[threadIdx.x + s];
                const int   oi = sh_idx[threadIdx.x + s];
                if (ov > sh_val[threadIdx.x] || (ov == sh_val[threadIdx.x] && oi >= 0 &&
                        (sh_idx[threadIdx.x] < 0 || oi < sh_idx[threadIdx.x]))) {
                    sh_val[threadIdx.x] = ov;
                    sh_idx[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const int sel = sh_idx[0] < 0 ? 0 : sh_idx[0];
            dst[(int64_t) t * n_used + k] = sel;
            sh_sel[sel] = -INFINITY;
        }
        __syncthreads();
    }
}

// w_e = sqrt(softplus(logits[ids_e])); optional sum-normalization; scale.
static __global__ void tsg_dsv4_moe_weights_f32(
        const float * __restrict__ logits, // [n_expert, nt]
        const int32_t * __restrict__ ids,  // [n_used, nt]
        float * __restrict__ dst,          // [1, n_used, nt]
        const int n_expert,
        const int n_used,
        const int norm,
        const float scale) {
    const int t = blockIdx.x;
    const int e = threadIdx.x;

    float w = 0.0f;
    if (e < n_used) {
        const int32_t id = ids[(int64_t) t * n_used + e];
        w = sqrtf(tsg_dsv4_softplus(logits[(int64_t) t * n_expert + id]));
    }

    if (norm) {
        float sum = w;
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffff, sum, off, 32);
        }
        sum = fmaxf(sum, 6.103515625e-5f);
        w /= sum;
    }

    if (e < n_used) {
        dst[(int64_t) t * n_used + e] = w * scale;
    }
}

// dst = sum_e experts[:,e,t]*w[e,t] + shexp[:,t]
static __global__ void tsg_dsv4_expert_reduce_f32(
        const float * __restrict__ experts, // [n_embd, n_used, nt]
        const float * __restrict__ weights, // [1, n_used, nt]
        const float * __restrict__ shexp,   // [n_embd, nt]
        float * __restrict__ dst,           // [n_embd, nt]
        const int n_embd,
        const int n_used) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) {
        return;
    }

    const float * ex = experts + (int64_t) t * n_embd * n_used + d;
    const float * w  = weights + (int64_t) t * n_used;

    float acc = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        acc += ex[(int64_t) e * n_embd] * w[e];
    }
    acc += shexp[(int64_t) t * n_embd + d];
    dst[(int64_t) t * n_embd + d] = acc;
}

static __global__ void tsg_dsv4_swiglu_clamp_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__ dst,
        const int64_t n,
        const float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    dst[i] = u * (g / (1.0f + expf(-g)));
}

// dst rows [0,hc): sigmoid(mixes_pre*scale0 + base_pre) + eps
// dst rows [hc,2hc): 2*sigmoid(mixes_post*scale1 + base_post)
static __global__ void tsg_dsv4_hc_gates_f32(
        const float * __restrict__ mixes, // [(2+hc)*hc, nt]
        const float * __restrict__ scale, // [3]
        const float * __restrict__ base,  // [(2+hc)*hc]
        float * __restrict__ dst,         // [2*hc, nt]
        const int64_t n,
        const int hc,
        const int64_t sm1,
        const int64_t ss0,
        const int64_t sb0,
        const float eps) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t t = i / (2*hc);
    const int     r = (int) (i % (2*hc));
    const bool  pre = r < hc;

    const float sc = scale[(pre ? 0 : 1) * ss0];
    const float b  = base[(int64_t) r * sb0];
    const float v  = tsg_dsv4_sigmoid(mixes[t*sm1 + r] * sc + b);

    dst[t*2*hc + r] = pre ? v + eps : 2.0f*v;
}

// dst[r,t] = base[r,t] for r < offset (raw window region);
//            base[r,t] where (r-offset) in top_k[:,t], else -inf.
static __global__ void tsg_dsv4_topk_mask_f16(
        const half * __restrict__ base,   // [W, nt]
        const int32_t * __restrict__ topk,// [k, nt]
        half * __restrict__ dst,          // [W, nt]
        const int W,
        const int k,
        const int offset) {
    const int t = blockIdx.x;

    const half * bs = base + (int64_t) t * W;
    half * out      = dst + (int64_t) t * W;

    const half neg_inf = __float2half(-INFINITY);
    for (int r = threadIdx.x; r < W; r += blockDim.x) {
        out[r] = r < offset ? bs[r] : neg_inf;
    }
    __syncthreads();

    const int32_t * tk = topk + (int64_t) t * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const int r = offset + tk[i];
        if (r >= offset && r < W) {
            out[r] = bs[r];
        }
    }
}

// Compact sparse-attention K for decode: dst row r < ring_rows copies the raw
// SWA ring row r, row ring_rows+j gathers compressed cache row topk[j]. K
// doubles as V, so one gather serves the whole attention read. Rows are
// contiguous F16; copy as int (half2 pairs).
static __global__ void tsg_dsv4_kgather_f16(
        const half * __restrict__ ring,    // [head, ring_rows]
        const half * __restrict__ comp,    // [head, n_comp_rows]
        const int32_t * __restrict__ topk, // [n_rows - ring_rows]
        half * __restrict__ dst,           // [head, n_rows]
        const int head,
        const int ring_rows) {
    const int r = blockIdx.x;
    const half * src = r < ring_rows ? ring + (int64_t) r * head
                                     : comp + (int64_t) topk[r - ring_rows] * head;
    const int * s = (const int *) src;
    int * o = (int *) (dst + (int64_t) r * head);
    for (int i = threadIdx.x; i < head/2; i += blockDim.x) {
        o[i] = s[i];
    }
}

// ---------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------

// One warp owns a block of 32 (MX) or 16 (NV) activations. Four groups per
// CTA amortize launch overhead while keeping maxima entirely in registers.
static __global__ void tsg_dsv41_quant_f32(const float * input, float * output,
                                         int64_t groups, int mode)
{
    const int lane = threadIdx.x & 31;
    const int block = mode == 2 ? 16 : 32;
    const int64_t group = (int64_t) blockIdx.x * 4 + threadIdx.x / 32;
    if (group >= groups) return;
    const float value = lane < block ? tsg_dsv41_bf16(input[group * block + lane]) : 0.0f;
    float amax = fabsf(value);
    for (int delta = 16; delta > 0; delta /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, delta));
    const float scale = tsg_dsv41_quant_scale(amax, mode);
    if (lane < block)
        output[group * block + lane] = tsg_dsv41_quant_value(value, scale, mode);
}

static __global__ void tsg_dsv41_candidate_scores_f32(const float * scores, const int32_t * pos,
        float * output, int64_t count, int width, int blocks, int block_size)
{
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int64_t query = index / blocks;
    const int block = int(index % blocks);
    float best = -INFINITY;
    for (int key = block * block_size; key < min(width, (block + 1) * block_size); ++key)
        best = fmaxf(best, scores[query * width + key]);
    output[index] = pos[query] >= 0 && block == pos[query] / block_size ? INFINITY : best;
}

static __global__ void tsg_dsv41_candidate_mask_f16(const float * pooled, const int32_t * topk,
        half * output, int width, int blocks, int k, int block_size)
{
    const int query = blockIdx.x;
    half * out = output + (int64_t) query * width;
    for (int key = threadIdx.x; key < width; key += blockDim.x)
        out[key] = __float2half(-INFINITY);
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += blockDim.x)
    {
        const int block = topk[(int64_t) query * k + i];
        if (block < 0 || block >= blocks || !(pooled[(int64_t) query * blocks + block] > -INFINITY)) continue;
        for (int key = block * block_size; key < min(width, (block + 1) * block_size); ++key)
            out[key] = __float2half(0.0f);
    }
}

// GraphOp.PoolMax1d (TSG_GRAPH_POOL_MAX_1D): one thread a (row, block); pins may be null.
static __global__ void tsg_graph_pool_max_f32(const float * x, const int32_t * pins, float * output, int64_t count,
        int64_t width, int64_t blocks, int block_size)
{
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int64_t row = index / blocks, block = index % blocks;
    float best = -INFINITY;
    const int64_t end = min(width, (block + 1) * (int64_t) block_size);
    for (int64_t key = block * block_size; key < end; ++key)
        best = fmaxf(best, x[row * width + key]);
    output[index] = pins != nullptr && pins[row] >= 0 && block == pins[row] / block_size ? INFINITY : best;
}

// GraphOp.MulMat at GraphProductPrecision.ExactRows (TSG_GRAPH_ROWS_PRODUCT): y[o, c] = sum_k w[o, k] x[k, c] in one fixed
// order whatever the columns (ggml_ops_dsv4_fused.h): K in parts (blockIdx.z); in a part lane l sums its pairs k = 2l, 2l + 1,
// 2l + 64, ... with fmaf, the lanes then by shuffle-down halving; the parts' sums in order (tsg_rows_product_finish). A block
// is 8 warps, each warp ROWS weight rows, over a tile of COLS columns staged in shared memory 64 inputs at a time: each
// weight is read once a tile. ROWS and COLS only pick the launch, never the order (the tests compare widths bit for bit).
static __device__ __forceinline__ float tsg_rows_load(const char * w, int type, int64_t k) {
    if (type == GGML_TYPE_F32) return reinterpret_cast<const float *>(w)[k];
    if (type == GGML_TYPE_F16) return __half2float(reinterpret_cast<const half *>(w)[k]);
    return __uint_as_float(uint32_t(reinterpret_cast<const uint16_t *>(w)[k]) << 16);
}

template <int ROWS, int COLS>
static __global__ __launch_bounds__(256) void tsg_rows_product_part(const char * w, size_t w_row, int type, const float * x,
        float * out, int64_t k, int64_t n, int64_t c, int64_t part, int64_t part_stride) {
    __shared__ float xs[COLS][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * ROWS, col0 = int64_t(blockIdx.y) * COLS;
    const int64_t begin = int64_t(blockIdx.z) * part, end = begin + part < k ? begin + part : k;
    const int cols = c - col0 < COLS ? int(c - col0) : COLS;
    float acc[ROWS][COLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < COLS; ++j) acc[r][j] = 0.0f;
    for (int64_t k0 = begin; k0 < end; k0 += 64) {
        for (int i = threadIdx.x; i < COLS * 64; i += 256) {
            const int j = i / 64, kk = i % 64;
            xs[j][kk] = j < cols && k0 + kk < end ? x[(col0 + j) * k + k0 + kk] : 0.0f;
        }
        __syncthreads();
        const int64_t at = k0 + 2 * lane;
        const bool first = at < end, second = at + 1 < end;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int64_t row = row0 + r;
            if (row >= n || !first) continue;
            const char * wr = w + row * w_row;
            const float w0 = tsg_rows_load(wr, type, at);
            const float w1 = second ? tsg_rows_load(wr, type, at + 1) : 0.0f;
#pragma unroll
            for (int j = 0; j < COLS; ++j) {
                if (j >= cols) break;
                acc[r][j] = fmaf(w0, xs[j][2 * lane], acc[r][j]);
                if (second) acc[r][j] = fmaf(w1, xs[j][2 * lane + 1], acc[r][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            float v = acc[r][j];
            for (int shift = 16; shift > 0; shift /= 2) v += __shfl_down_sync(0xffffffff, v, shift);
            const int64_t row = row0 + r;
            if (lane == 0 && row < n && j < cols) out[int64_t(blockIdx.z) * part_stride + (col0 + j) * n + row] = v;
        }
}

// The same order for a few columns (decode rows): a warp a weight row and part, no shared tile (no barrier between the
// lanes' steps), the columns read through the read-only cache, the lanes' loads unrolled ahead of their FMA chains. A lane's
// pair is one load where K is even (a float2 of F32 weights, 32 bits of F16/BF16; the columns' pairs as float2); four rows a
// block, so a product of few rows still spreads over the SMs.
#define TSG_ROWS_NARROW_ROWS 4

static __device__ __forceinline__ float2 tsg_rows_load_pair(const char * w, int type, int64_t k) {
    if (type == GGML_TYPE_F32) return *reinterpret_cast<const float2 *>(w + k * 4);
    const uint32_t bits = *reinterpret_cast<const uint32_t *>(w + k * 2);
    if (type == GGML_TYPE_F16) {
        const half2 h = *reinterpret_cast<const half2 *>(&bits);
        return __half22float2(h);
    }
    return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xFFFF0000u));
}

// A warp's sums over one part [begin, end) of weight row wr (a lane's fmaf chain over its pairs, then the shuffle tree): lane 0
// holds each column's sum.
template <int COLS, bool PAIRS>
static __device__ __forceinline__ void tsg_rows_narrow_part(const char * wr, int type, const float * x, int64_t k, int64_t c,
        int64_t begin, int64_t end, int lane, float (&acc)[COLS]) {
#pragma unroll
    for (int j = 0; j < COLS; ++j) acc[j] = 0.0f;
    if constexpr (PAIRS) {
        // K even: every pair is whole (begin and the stride are even).
        if (end - begin == 2048) {
            // A whole part: the lane's 32 weight pairs loaded before its chain (all in flight at once; a lane's FMAs keep their
            // order, so the same values). A decode step's 24 hyper-connection mixes over 20,480 inputs had taken 13 us a launch
            // against the legacy's 7 at the loop's eight loads in flight.
            float2 wv[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) wv[i] = tsg_rows_load_pair(wr, type, begin + 2 * lane + 64 * i);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int64_t at = begin + 2 * lane + 64 * i;
#pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    if (j >= c) break;
                    const float2 xp = __ldg(reinterpret_cast<const float2 *>(x + j * k + at));
                    acc[j] = fmaf(wv[i].x, xp.x, acc[j]);
                    acc[j] = fmaf(wv[i].y, xp.y, acc[j]);
                }
            }
        } else {
#pragma unroll 8
            for (int64_t at = begin + 2 * lane; at < end; at += 64) {
                const float2 wp = tsg_rows_load_pair(wr, type, at);
#pragma unroll
                for (int j = 0; j < COLS; ++j) {
                    if (j >= c) break;
                    const float2 xp = __ldg(reinterpret_cast<const float2 *>(x + j * k + at));
                    acc[j] = fmaf(wp.x, xp.x, acc[j]);
                    acc[j] = fmaf(wp.y, xp.y, acc[j]);
                }
            }
        }
    } else {
#pragma unroll 4
        for (int64_t at = begin + 2 * lane; at < end; at += 64) {
            const bool second = at + 1 < end;
            const float w0 = tsg_rows_load(wr, type, at);
            const float w1 = second ? tsg_rows_load(wr, type, at + 1) : 0.0f;
#pragma unroll
            for (int j = 0; j < COLS; ++j) {
                if (j >= c) break;
                acc[j] = fmaf(w0, __ldg(x + j * k + at), acc[j]);
                if (second) acc[j] = fmaf(w1, __ldg(x + j * k + at + 1), acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < COLS; ++j)
        for (int shift = 16; shift > 0; shift /= 2) acc[j] += __shfl_down_sync(0xffffffff, acc[j], shift);
}

template <int COLS, bool PAIRS>
static __global__ __launch_bounds__(32 * TSG_ROWS_NARROW_ROWS) void tsg_rows_product_narrow(const char * w, size_t w_row, int type,
        const float * x, float * out, int64_t k, int64_t n, int64_t c, int64_t part, int64_t part_stride) {
    const int lane = threadIdx.x & 31;
    const int64_t row = int64_t(blockIdx.x) * TSG_ROWS_NARROW_ROWS + (threadIdx.x >> 5);
    if (row >= n) return;   // the whole warp
    const int64_t begin = int64_t(blockIdx.z) * part, end = begin + part < k ? begin + part : k;
    float acc[COLS];
    tsg_rows_narrow_part<COLS, PAIRS>(w + row * w_row, type, x, k, c, begin, end, lane, acc);
#pragma unroll
    for (int j = 0; j < COLS; ++j)
        if (lane == 0 && j < c) out[int64_t(blockIdx.z) * part_stride + j * n + row] = acc[j];
}

// The same for a row of 2 to 16 parts in one launch: a block a weight row, warp p its part p, then the parts' sums in order
// (tsg_rows_product_finish's: total = part 0, total = total + part p) by one thread a column. No second launch and no
// partial sums through global memory (a decode step's 24 hyper-connection mixes over 20,480 inputs are 10 parts).
template <int COLS, bool PAIRS>
static __global__ __launch_bounds__(512) void tsg_rows_product_narrow_whole(const char * w, size_t w_row, int type,
        const float * x, float * out, int64_t k, int64_t n, int64_t c, int64_t part) {
    __shared__ float sums[16][COLS];
    const int lane = threadIdx.x & 31, p = threadIdx.x >> 5, parts = blockDim.x >> 5;
    const int64_t row = blockIdx.x;
    const int64_t begin = int64_t(p) * part, end = begin + part < k ? begin + part : k;
    float acc[COLS];
    tsg_rows_narrow_part<COLS, PAIRS>(w + row * w_row, type, x, k, c, begin, end, lane, acc);
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < COLS; ++j) sums[p][j] = acc[j];
    __syncthreads();
    if (threadIdx.x < c) {
        const int j = threadIdx.x;
        float total = sums[0][j];
        for (int q = 1; q < parts; ++q) total = total + sums[q][j];
        out[int64_t(j) * n + row] = total;
    }
}

// The tiled kernel where K is even (prompt columns): the tile's inputs as pairs (float2: a lane's pair one conflict-free
// shared read), a lane's weight pairs one load a row, four rows a warp, so each shared pair feeds eight FMAs. The order is
// tsg_rows_product_part's (a lane's fmaf chain over its pairs, the shuffle tree, the parts in order): the same values.
template <int ROWS, int COLS>
static __global__ __launch_bounds__(256) void tsg_rows_product_pairs(const char * w, size_t w_row, int type, const float * x,
        float * out, int64_t k, int64_t n, int64_t c, int64_t part, int64_t part_stride) {
    __shared__ float2 xs[COLS][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * ROWS, col0 = int64_t(blockIdx.y) * COLS;
    const int64_t begin = int64_t(blockIdx.z) * part, end = begin + part < k ? begin + part : k;
    const int cols = c - col0 < COLS ? int(c - col0) : COLS;
    float acc[ROWS][COLS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < COLS; ++j) acc[r][j] = 0.0f;
    for (int64_t k0 = begin; k0 < end; k0 += 64) {
        for (int i = threadIdx.x; i < COLS * 32; i += 256) {
            const int j = i / 32, l = i % 32;
            const int64_t at = k0 + 2 * l;
            xs[j][l] = j < cols && at < end ? *reinterpret_cast<const float2 *>(x + (col0 + j) * k + at) : make_float2(0.0f, 0.0f);
        }
        __syncthreads();
        const int64_t at = k0 + 2 * lane;
        if (at < end) {   // K even: the pair is whole
            float2 wp[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
                wp[r] = row0 + r < n ? tsg_rows_load_pair(w + (row0 + r) * w_row, type, at) : make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < COLS; ++j) {
                if (j >= cols) break;
                const float2 xp = xs[j][lane];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    acc[r][j] = fmaf(wp[r].x, xp.x, acc[r][j]);
                    acc[r][j] = fmaf(wp[r].y, xp.y, acc[r][j]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < COLS; ++j) {
            float v = acc[r][j];
            for (int shift = 16; shift > 0; shift /= 2) v += __shfl_down_sync(0xffffffff, v, shift);
            const int64_t row = row0 + r;
            if (lane == 0 && row < n && j < cols) out[int64_t(blockIdx.z) * part_stride + (col0 + j) * n + row] = v;
        }
}

// The parts' sums in order (more than one part): out[i] = part 0 + part 1 + ... (the parts follow the product).
static __global__ void tsg_rows_product_finish(float * out, int64_t count, int64_t parts) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float total = out[count + i];
    for (int64_t p = 1; p < parts; ++p) total = total + out[count * (p + 1) + i];
    out[i] = total;
}

// TSG_GRAPH_TOP_K: one block a row. The i0-th largest value's key by a radix select (four 8-bit passes over the row, the keys
// ordered as the floats: sign-flipped bits), then every larger key and the first equal ones in column order, then a bitonic
// sort of those picks by key (descending) and column (ascending). The picks' order is fixed by the row alone.
static __device__ __forceinline__ uint32_t tsg_top_k_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __global__ __launch_bounds__(1024) void tsg_graph_top_k(const float * x, int32_t * dst, int64_t ncols, int k) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int warp_eq[32];
    __shared__ uint32_t s_prefix, s_remaining;
    __shared__ unsigned int s_count;
    __shared__ uint32_t keys[TSG_TOP_K_MAX];
    __shared__ int32_t ids[TSG_TOP_K_MAX];
    const float * row = x + int64_t(blockIdx.x) * ncols;
    const int tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, warp = tid >> 5, warps = nt >> 5;
    uint32_t prefix = 0, mask = 0, remaining = uint32_t(k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        for (int64_t c = tid; c < ncols; c += nt) {
            const uint32_t key = tsg_top_k_key(row[c]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t above = 0;
            int b = 255;
            for (; b > 0; --b) {
                if (above + hist[b] >= remaining) break;
                above += hist[b];
            }
            s_prefix = prefix | (uint32_t(b) << shift);
            s_remaining = remaining - above;
        }
        __syncthreads();
        prefix = s_prefix;
        remaining = s_remaining;
        mask |= 0xFFu << shift;
    }
    // prefix is the i0-th largest key; take every larger key and the first `remaining` keys equal to it.
    if (tid == 0) s_count = 0;
    __syncthreads();
    unsigned int equal_before = 0;
    for (int64_t c0 = 0; c0 < ncols; c0 += nt) {
        const int64_t c = c0 + tid;
        const uint32_t key = c < ncols ? tsg_top_k_key(row[c]) : 0u;
        const bool above = c < ncols && key > prefix, equal = c < ncols && key == prefix;
        const unsigned int ballot = __ballot_sync(0xffffffffu, equal);
        if (lane == 0) warp_eq[warp] = __popc(ballot);
        __syncthreads();
        unsigned int rank = equal_before + __popc(ballot & ((1u << lane) - 1u)), chunk = 0;
        for (int w = 0; w < warps; ++w) {
            if (w < warp) rank += warp_eq[w];
            chunk += warp_eq[w];
        }
        if (above || (equal && rank < remaining)) {
            const unsigned int at = atomicAdd(&s_count, 1u);
            keys[at] = key;
            ids[at] = int32_t(c);
        }
        equal_before += chunk;
        __syncthreads();
    }
    int n = 1;
    while (n < k) n <<= 1;
    for (int i = k + tid; i < n; i += nt) { keys[i] = 0u; ids[i] = INT_MAX; }
    __syncthreads();
    // Bitonic: ascending in "comes first" (the larger key, then the lower column).
    for (int size = 2; size <= n; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n; i += nt) {
                const int j = i ^ stride;
                if (j <= i) continue;
                const bool first_j = keys[j] > keys[i] || (keys[j] == keys[i] && ids[j] < ids[i]);
                const bool up = (i & size) == 0;
                if (up ? first_j : !first_j) {
                    const uint32_t tk = keys[i]; keys[i] = keys[j]; keys[j] = tk;
                    const int32_t ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
                }
            }
            __syncthreads();
        }
    for (int i = tid; i < k; i += nt) dst[int64_t(blockIdx.x) * k + i] = ids[i];
}

// ROWS 0: the narrow kernel (COLS columns at most, one tile); else the tiled one.
template <int ROWS, int COLS>
static void tsg_rows_product_launch(const char * w, size_t w_row, int type, const float * x, float * out, int64_t k, int64_t n,
        int64_t c, int64_t part, cudaStream_t stream) {
    const int64_t parts = tsg_rows_product_parts(k, part);
    // One part writes the product itself; more write theirs after it (out + n c (p + 1)) for the finish.
    float * target = parts > 1 ? out + n * c : out;
    if constexpr (ROWS == 0) {
        // Pairs as one load where K is even (and the rows and columns are 8-byte aligned, as ggml's tensors are).
        const bool pairs = k % 2 == 0 && w_row % 8 == 0 && (reinterpret_cast<uintptr_t>(w) & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 7) == 0;
        if (parts > 1 && parts <= 16) {
            if (pairs)
                tsg_rows_product_narrow_whole<COLS, true><<<unsigned(n), unsigned(32 * parts), 0, stream>>>(w, w_row, type, x, out, k, n, c, part);
            else
                tsg_rows_product_narrow_whole<COLS, false><<<unsigned(n), unsigned(32 * parts), 0, stream>>>(w, w_row, type, x, out, k, n, c, part);
            return;
        }
        const dim3 grid(unsigned((n + TSG_ROWS_NARROW_ROWS - 1) / TSG_ROWS_NARROW_ROWS), 1u, unsigned(parts));
        if (pairs)
            tsg_rows_product_narrow<COLS, true><<<grid, 32 * TSG_ROWS_NARROW_ROWS, 0, stream>>>(w, w_row, type, x, target, k, n, c, part, n * c);
        else
            tsg_rows_product_narrow<COLS, false><<<grid, 32 * TSG_ROWS_NARROW_ROWS, 0, stream>>>(w, w_row, type, x, target, k, n, c, part, n * c);
    } else {
        const bool pairs = k % 2 == 0 && w_row % 8 == 0 && (reinterpret_cast<uintptr_t>(w) & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 7) == 0;
        if (pairs) {
            constexpr int PR = 4, PC = 16;
            const dim3 grid(unsigned((n + 8 * PR - 1) / (8 * PR)), unsigned((c + PC - 1) / PC), unsigned(parts));
            tsg_rows_product_pairs<PR, PC><<<grid, 256, 0, stream>>>(w, w_row, type, x, target, k, n, c, part, n * c);
        } else {
            const dim3 grid(unsigned((n + 8 * ROWS - 1) / (8 * ROWS)), unsigned((c + COLS - 1) / COLS), unsigned(parts));
            tsg_rows_product_part<ROWS, COLS><<<grid, 256, 0, stream>>>(w, w_row, type, x, target, k, n, c, part, n * c);
        }
    }
    if (parts > 1)
        tsg_rows_product_finish<<<unsigned((n * c + 255) / 256), 256, 0, stream>>>(out, n * c, parts);
}

static void tsg_dsv4_fused_launch(const tsg_dsv4_fused_desc * d, ggml_tensor * dst, cudaStream_t stream)
{
    switch (d->kind)
    {
        case TSG_GRAPH_ROWS_PRODUCT:
        {
            const ggml_tensor * w = dst->src[0], * x = dst->src[1];
            const int64_t k = w->ne[0], n = w->ne[1], c = x->ne[1], part = d->i0;
            GGML_ASSERT(part > 0 && part % 64 == 0 && x->ne[0] == k && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
            GGML_ASSERT(w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16);
            GGML_ASSERT(w->nb[0] == ggml_type_size(w->type) && ggml_is_contiguous(x) && ggml_is_contiguous(dst));
            const int64_t parts = tsg_rows_product_parts(k, part);
            GGML_ASSERT(ggml_nelements(dst) >= n * c * (parts > 1 ? parts + 1 : 1));
            if (n == 0 || c == 0) break;
            const char * wd = (const char *) w->data;
            const float * xd = (const float *) x->data;
            float * out = (float *) dst->data;
            // Decode-class columns: a warp a row and part, no tile; wider: two rows a warp over tiles of 16 or 32 columns.
            if (c == 1)       tsg_rows_product_launch<0, 1>(wd, w->nb[1], w->type, xd, out, k, n, c, part, stream);
            else if (c <= 4)  tsg_rows_product_launch<0, 4>(wd, w->nb[1], w->type, xd, out, k, n, c, part, stream);
            else if (c <= 16) tsg_rows_product_launch<2, 16>(wd, w->nb[1], w->type, xd, out, k, n, c, part, stream);
            else              tsg_rows_product_launch<2, 32>(wd, w->nb[1], w->type, xd, out, k, n, c, part, stream);
        } break;
        case TSG_GRAPH_TOP_K:
        {
            const ggml_tensor * src = dst->src[0];
            const int64_t ncols = src->ne[0], rows = ggml_nrows(src);
            const int k = d->i0;
            GGML_ASSERT(k >= 1 && k <= TSG_TOP_K_MAX && k <= ncols && src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst) && dst->ne[0] == k && ggml_nrows(dst) == rows);
            if (rows > 0)
                tsg_graph_top_k<<<(unsigned) rows, 1024, 0, stream>>>((const float *) src->data, (int32_t *) dst->data, ncols, k);
        } break;
        case TSG_GRAPH_POOL_MAX_1D:
        {
            const ggml_tensor * src = dst->src[0], * pins = dst->src[1];
            const int64_t rows = ggml_nrows(src), count = ggml_nelements(dst);
            GGML_ASSERT(d->i0 > 0 && dst->ne[0] == (src->ne[0] + d->i0 - 1) / d->i0 && ggml_nrows(dst) == rows);
            GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
            GGML_ASSERT(pins == nullptr || (pins->type == GGML_TYPE_I32 && ggml_is_contiguous(pins) && ggml_nelements(pins) >= rows));
            if (count > 0)
                tsg_graph_pool_max_f32<<<(unsigned) ((count + 255) / 256), 256, 0, stream>>>(
                    (const float *) src->data, pins != nullptr ? (const int32_t *) pins->data : nullptr, (float *) dst->data,
                    count, src->ne[0], dst->ne[0], d->i0);
        } break;
        case TSG_GRAPH_QUANT_ROUND:
        case TSG_DSV41_FUSED_QUANT:
        {
            const ggml_tensor * src = dst->src[0];
            const int block = d->i0 == 2 ? 16 : 32;
            GGML_ASSERT(d->i0 >= 0 && d->i0 <= 2);
            GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
            GGML_ASSERT(src->ne[0] % block == 0 && ggml_nelements(src) == ggml_nelements(dst));
            const int64_t groups = ggml_nelements(src) / block;
            tsg_dsv41_quant_f32<<<(unsigned) ((groups + 3) / 4), 128, 0, stream>>>(
                (const float *) src->data, (float *) dst->data, groups, d->i0);
        } break;
        case TSG_DSV41_CANDIDATE_SCORES:
        {
            const ggml_tensor * src = dst->src[0];
            const int64_t count = ggml_nelements(dst);
            GGML_ASSERT(d->i0 > 0 && dst->ne[0] == (src->ne[0] + d->i0 - 1) / d->i0);
            GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
            tsg_dsv41_candidate_scores_f32<<<(unsigned) ((count + 255) / 256), 256, 0, stream>>>(
                (const float *) src->data, (const int32_t *) dst->src[1]->data,
                (float *) dst->data, count, (int) src->ne[0], (int) dst->ne[0], d->i0);
        } break;
        case TSG_DSV41_CANDIDATE_MASK:
        {
            const ggml_tensor * scores = dst->src[0], * topk = dst->src[1];
            GGML_ASSERT(d->i0 > 0 && dst->type == GGML_TYPE_F16);
            GGML_ASSERT(scores->type == GGML_TYPE_F32 && topk->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_is_contiguous(scores) && ggml_is_contiguous(topk) && ggml_is_contiguous(dst));
            tsg_dsv41_candidate_mask_f16<<<(unsigned) dst->ne[1], 256, 0, stream>>>(
                (const float *) scores->data, (const int32_t *) topk->data, (half *) dst->data,
                (int) dst->ne[0], (int) scores->ne[0], (int) topk->ne[0], d->i0);
        } break;
        case TSG_DSV4_FUSED_COMPRESS:
        {
            const ggml_tensor * st_kv        = dst->src[0];
            const ggml_tensor * st_score     = dst->src[1];
            const ggml_tensor * state_kv     = dst->src[2];
            const ggml_tensor * state_score  = dst->src[3];
            const ggml_tensor * norm_w       = dst->src[4];
            const ggml_tensor * rope_tab     = dst->src[5];
            const ggml_tensor * comp_meta    = dst->src[6];  // I32 [read | write_meta | persist_meta]
            const ggml_tensor * cache        = dst->src[7];

            const int n_blocks = d->i0;
            const int ratio    = d->i1;
            const int coff     = d->i2;
            const int n_rope   = d->i3;
            const float eps    = d->f0;
            const int np       = (int) (d->f1);   // persist count

            const int64_t head = cache->ne[0];
            const int64_t cw   = (int64_t) coff * head;
            const int     ss   = (int) (state_kv->ne[1] - 1);

            const int32_t * meta = (const int32_t *) comp_meta->data;
            const int32_t * read_idxs    = meta;
            const int32_t * write_meta   = meta + (int64_t) coff * ratio * n_blocks;
            const int32_t * persist_meta = write_meta + 2 * n_blocks;

            if (n_blocks > 0) {
                // the compression must read the ring before the persist below updates it
                tsg_dsv4_compress_f32<<<n_blocks, 256, 0, stream>>>(
                    (const float *) st_kv->data, (const float *) st_score->data,
                    (const float *) state_kv->data, (const float *) state_score->data,
                    (const float *) norm_w->data, (const float *) rope_tab->data,
                    read_idxs, write_meta,
                    (half *) cache->data,
                    n_blocks, ratio, coff, (int) head, n_rope, eps, ss);
            }
            if (np > 0) {
                const int64_t total = (int64_t) np * cw;
                const int nblk = (int) ((total + 255) / 256);
                tsg_dsv4_persist_f32<<<nblk, 256, 0, stream>>>(
                    (const float *) st_kv->data, (const float *) st_score->data,
                    (float *) state_kv->data, (float *) state_score->data,
                    persist_meta, np, cw);
            }
        } break;

        case TSG_DSV4_FUSED_ATTN_PREP:
        {
            const ggml_tensor * q_raw     = dst->src[0];
            const ggml_tensor * kv_raw    = dst->src[1];
            const ggml_tensor * kv_norm_w = dst->src[2];
            const ggml_tensor * rope_tab  = dst->src[3];
            const ggml_tensor * pos       = dst->src[4];
            const ggml_tensor * ring      = dst->src[5];
            const ggml_tensor * raw_idxs  = dst->src[6];

            const int head   = (int) dst->ne[0];
            const int n_head = (int) dst->ne[1];
            const int nt     = (int) dst->ne[2];

            const dim3 grid(n_head + 1, nt, 1);
            tsg_dsv4_attn_prep_f32<<<grid, 256, 0, stream>>>(
                (const float *) q_raw->data, (const float *) kv_raw->data,
                (const float *) kv_norm_w->data, (const float *) rope_tab->data,
                (const int32_t *) pos->data,
                (half *) ring->data, (const int64_t *) raw_idxs->data,
                (float *) dst->data,
                n_head, head, d->i0 /*n_rope*/, d->f0 /*eps*/);
        } break;

        case TSG_DSV4_FUSED_ATTN_FINISH:
        {
            const ggml_tensor * attn     = dst->src[0];
            const ggml_tensor * rope_tab = dst->src[1];
            const ggml_tensor * pos      = dst->src[2];

            const int n_rope   = d->i0;
            const int n_groups = d->i1;
            const int head     = d->i2;

            const int nt    = (int) dst->ne[1];
            const int heads = (int) (attn->ne[0] / head);
            const int heads_per_group = heads / n_groups;

            const dim3 grid(heads, nt, 1);
            tsg_dsv4_attn_finish_f32<<<grid, 256, 0, stream>>>(
                (const float *) attn->data, (const float *) rope_tab->data, (const int32_t *) pos->data,
                (float *) dst->data,
                heads, head, n_rope, heads_per_group, nt);
        } break;

        case TSG_DSV4_FUSED_MOE_TOPK:
        {
            const ggml_tensor * logits = dst->src[0];
            const ggml_tensor * bias   = dst->src[1];

            const int n_expert = (int) logits->ne[0];
            const int n_used   = (int) dst->ne[0];
            const int nt       = (int) dst->ne[1];

            tsg_dsv4_moe_topk_f32<<<nt, 256, n_expert*sizeof(float), stream>>>(
                (const float *) logits->data, (const float *) bias->data,
                (int32_t *) dst->data, n_expert, n_used);
        } break;

        case TSG_DSV4_FUSED_MOE_WEIGHTS:
        {
            const ggml_tensor * logits = dst->src[0];
            const ggml_tensor * ids    = dst->src[1];

            const int n_expert = (int) logits->ne[0];
            const int n_used   = (int) dst->ne[1];
            const int nt       = (int) dst->ne[2];

            tsg_dsv4_moe_weights_f32<<<nt, 32, 0, stream>>>(
                (const float *) logits->data, (const int32_t *) ids->data,
                (float *) dst->data, n_expert, n_used, d->i0 /*norm*/, d->f0 /*scale*/);
        } break;

        case TSG_DSV4_FUSED_EXPERT_REDUCE:
        {
            const ggml_tensor * experts = dst->src[0];
            const ggml_tensor * weights = dst->src[1];
            const ggml_tensor * shexp   = dst->src[2];

            const int n_embd = (int) dst->ne[0];
            const int n_used = (int) experts->ne[1];
            const int nt     = (int) dst->ne[1];

            const dim3 grid((n_embd + 255) / 256, nt, 1);
            tsg_dsv4_expert_reduce_f32<<<grid, 256, 0, stream>>>(
                (const float *) experts->data, (const float *) weights->data,
                (const float *) shexp->data, (float *) dst->data, n_embd, n_used);
        } break;

        case TSG_DSV4_FUSED_SWIGLU_CLAMP:
        {
            const ggml_tensor * gate = dst->src[0];
            const ggml_tensor * up   = dst->src[1];

            const int64_t n = ggml_nelements(dst);
            const int nblk = (int) ((n + 255) / 256);
            tsg_dsv4_swiglu_clamp_f32<<<nblk, 256, 0, stream>>>(
                (const float *) gate->data, (const float *) up->data, (float *) dst->data, n, d->f0 /*limit*/);
        } break;

        case TSG_DSV4_FUSED_HC_GATES:
        {
            const ggml_tensor * mixes = dst->src[0];
            const ggml_tensor * scale = dst->src[1];
            const ggml_tensor * base  = dst->src[2];

            const int hc = (int) (dst->ne[0] / 2);
            const int64_t nt = dst->ne[1];
            const int64_t n = 2*hc*nt;

            tsg_dsv4_hc_gates_f32<<<(int) ((n + 255)/256), 256, 0, stream>>>(
                (const float *) mixes->data, (const float *) scale->data, (const float *) base->data,
                (float *) dst->data, n, hc,
                (int64_t) (mixes->nb[1]/sizeof(float)),
                (int64_t) (scale->nb[0]/sizeof(float)),
                (int64_t) (base->nb[0]/sizeof(float)),
                d->f0 /*eps*/);
        } break;

        case TSG_DSV4_FUSED_TOPK_MASK:
        {
            const ggml_tensor * base = dst->src[0];
            const ggml_tensor * topk = dst->src[1];

            const int W  = (int) dst->ne[0];
            const int nt = (int) dst->ne[1];
            const int k  = (int) topk->ne[0];

            tsg_dsv4_topk_mask_f16<<<nt, 256, 0, stream>>>(
                (const half *) base->data, (const int32_t *) topk->data,
                (half *) dst->data, W, k, d->i0 /*offset*/);
        } break;

        case TSG_DSV4_FUSED_KGATHER:
        {
            const ggml_tensor * ring = dst->src[0];
            const ggml_tensor * comp = dst->src[1];
            const ggml_tensor * topk = dst->src[2];

            const int head      = (int) dst->ne[0];
            const int n_rows    = (int) dst->ne[2];
            const int ring_rows = d->i0;

            tsg_dsv4_kgather_f16<<<n_rows, 256, 0, stream>>>(
                (const half *) ring->data, (const half *) comp->data,
                (const int32_t *) topk->data, (half *) dst->data, head, ring_rows);
        } break;

        default:
            GGML_ABORT("tsg_dsv4_fused: unknown kind %d", d->kind);
    }
}

// ---------------------------------------------------------------------------
// Fused-op backend
// ---------------------------------------------------------------------------

struct tsg_dsv4_backend_ctx
{
    int device = 0;
    ggml_backend_t cuda_backend = nullptr;           // paired instance (not owned)
    ggml_backend_buffer_type_t cuda_buft = nullptr;
    char name[32] = {};
    char desc[64] = {};
    ggml_backend_dev_t cuda_dev = nullptr;
    tsg_matmul_cuda_state * matmul = nullptr;
};

static const tsg_dsv4_fused_desc * tsg_dsv4_node_desc(const ggml_tensor * node)
{
    if (node->op != GGML_OP_CUSTOM) return nullptr;
    ggml_custom_op_params p;
    memcpy(&p, node->op_params, sizeof(p));
    // The scheduler asks about every custom op of the graph, and other custom
    // ops may carry a plain value as userdata (the MiniMax-M3 / Muse Spark
    // host-expert quantize op passes a ggml type): only an aligned address
    // past the first page can be one of our descriptors.
    const uintptr_t addr = (uintptr_t) p.userdata;
    if (addr < 4096 || addr % alignof(tsg_dsv4_fused_desc) != 0) return nullptr;
    const tsg_dsv4_fused_desc * d = (const tsg_dsv4_fused_desc *) p.userdata;
    if (d->magic != TSG_DSV4_FUSED_MAGIC) return nullptr;
    return d;
}

static cudaStream_t tsg_dsv4_backend_stream(tsg_dsv4_backend_ctx * c)
{
    auto * cc = (ggml_backend_cuda_context *) c->cuda_backend->context;
    return cc->stream(c->device, 0);
}

// ---- backend iface ----

static const char * tsg_dsv4_backend_get_name(ggml_backend_t backend)
{
    return ((tsg_dsv4_backend_ctx *) backend->context)->name;
}

static void tsg_dsv4_backend_free(ggml_backend_t backend)
{
    // The device record is this backend's own (see tsg_dsv4_fused_backend_init)
    // and shares the context, so free it here and only here.
    tsg_matmul_cuda_free(((tsg_dsv4_backend_ctx *) backend->context)->matmul);
    delete backend->device;
    delete (tsg_dsv4_backend_ctx *) backend->context;
    delete backend;
}

static ggml_guid_t tsg_dsv4_backend_guid();

// The CUDA backend behind `backend`, or `backend` itself when it is not one of
// ours. Delegated calls must name the CUDA backend, because ggml-cuda checks
// ggml_backend_is_cuda on the arguments it is handed.
static ggml_backend_t tsg_dsv4_unwrap(ggml_backend_t backend)
{
    if (!backend || !backend->guid || !ggml_guid_matches(backend->guid, tsg_dsv4_backend_guid()))
        return backend;
    return ((tsg_dsv4_backend_ctx *) backend->context)->cuda_backend;
}

static void tsg_dsv4_backend_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor,
        const void * data, size_t offset, size_t size)
{
    ggml_backend_t cuda = tsg_dsv4_unwrap(backend);
    cuda->iface.set_tensor_async(cuda, tensor, data, offset, size);
}

static void tsg_dsv4_backend_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor,
        void * data, size_t offset, size_t size)
{
    ggml_backend_t cuda = tsg_dsv4_unwrap(backend);
    cuda->iface.get_tensor_async(cuda, tensor, data, offset, size);
}

// Peer-to-peer device copies at the layer-split boundaries. Without this the
// scheduler falls back to a host round trip for every cross-device tensor.
static bool tsg_dsv4_backend_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst)
{
    ggml_backend_t cuda_src = tsg_dsv4_unwrap(backend_src);
    ggml_backend_t cuda_dst = tsg_dsv4_unwrap(backend_dst);
    if (!cuda_dst || !cuda_dst->iface.cpy_tensor_async) return false;
    return cuda_dst->iface.cpy_tensor_async(cuda_src, cuda_dst, src, dst);
}

// Dropping these would silently disable ggml-cuda's graph optimization and
// ggml_backend_sched's host-weight offload for every GPU this backend replaces.
static void tsg_dsv4_backend_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params)
{
    ggml_backend_t cuda = tsg_dsv4_unwrap(backend);
    if (cuda->iface.graph_optimize) cuda->iface.graph_optimize(cuda, cgraph, params);
}

static void tsg_dsv4_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event)
{
    ggml_backend_t cuda = tsg_dsv4_unwrap(backend);
    cuda->iface.event_record(cuda, event);
}

static void tsg_dsv4_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event)
{
    ggml_backend_t cuda = tsg_dsv4_unwrap(backend);
    cuda->iface.event_wait(cuda, event);
}

static void tsg_dsv4_backend_synchronize(ggml_backend_t backend)
{
    auto * c = (tsg_dsv4_backend_ctx *) backend->context;
    CUDA_CHECK(cudaSetDevice(c->device));
    // A successful submission does not guarantee successful execution. Surface
    // asynchronous kernel errors here instead of losing them until a later
    // peer copy or request touches this CUDA context.
    CUDA_CHECK(cudaStreamSynchronize(tsg_dsv4_backend_stream(c)));
}

// Submission diagnostics (TS_DSV4_PERF>=3). Plain relaxed atomics: they are
// incremented on whichever thread submits a device subgraph and read once the
// forward has finished.
static std::atomic<unsigned long long> tsg_dsv4_stat_calls{0}, tsg_dsv4_stat_views{0},
    tsg_dsv4_stat_fused{0}, tsg_dsv4_stat_nodes{0}, tsg_dsv4_stat_submit_ns{0};

void tsg_dsv4_fused_counters_reset()
{
    tsg_dsv4_stat_calls.store(0, std::memory_order_relaxed);
    tsg_dsv4_stat_views.store(0, std::memory_order_relaxed);
    tsg_dsv4_stat_fused.store(0, std::memory_order_relaxed);
    tsg_dsv4_stat_nodes.store(0, std::memory_order_relaxed);
    tsg_dsv4_stat_submit_ns.store(0, std::memory_order_relaxed);
}

tsg_dsv4_fused_counters tsg_dsv4_fused_counters_read()
{
    tsg_dsv4_fused_counters out;
    out.calls = tsg_dsv4_stat_calls.load(std::memory_order_relaxed);
    out.views = tsg_dsv4_stat_views.load(std::memory_order_relaxed);
    out.fused = tsg_dsv4_stat_fused.load(std::memory_order_relaxed);
    out.nodes = tsg_dsv4_stat_nodes.load(std::memory_order_relaxed);
    out.submit_ms = tsg_dsv4_stat_submit_ns.load(std::memory_order_relaxed) / 1.0e6;
    return out;
}

// This backend owns every node the scheduler gives it: fused nodes launch here,
// and each maximal run of ordinary nodes is handed to the CUDA backend as a
// graph view. Submission is asynchronous throughout, so the whole device
// subgraph is one ordered stream with no host round trip inside it.
static enum ggml_status tsg_dsv4_backend_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph)
{
    auto * c = (tsg_dsv4_backend_ctx *) backend->context;
    CUDA_CHECK(cudaSetDevice(c->device));
    cudaStream_t stream = tsg_dsv4_backend_stream(c);
    static const bool stats = []() { const char * e = getenv("TS_DSV4_PERF"); return e && atoi(e) >= 3; }();
    const auto submit_t0 = std::chrono::steady_clock::now();

    int run_start = -1;     // first node of the pending run of ordinary nodes
    bool run_has_work = false;  // ... and whether any of them computes anything
    auto flush = [&](int end) -> enum ggml_status
    {
        const int start = run_start;
        const bool work = run_has_work;
        run_start = -1;
        run_has_work = false;
        // A run of nothing but views and reshapes has no kernels to launch, and
        // handing it to ggml-cuda would still cost a CUDA-graph capture cycle.
        if (start < 0 || !work) return GGML_STATUS_SUCCESS;
        if (stats) tsg_dsv4_stat_views.fetch_add(1, std::memory_order_relaxed);
        ggml_cgraph view = ggml_graph_view(cgraph, start, end);
        // ggml_graph_view leaves the uid 0, and ggml-cuda then compares every
        // node of a captured CUDA graph against the view on every call (host
        // time per launch). The scheduler gives each split a fresh uid when it
        // splits a graph, so a view of an unchanged split is unchanged too: it
        // gets a uid of its own, derived from the split's and its first node
        // (tagged in the top bit, so it never equals a counter value).
        if (cgraph->uid != 0)
            view.uid = (1ull << 63) | (cgraph->uid << 20) | ((uint64_t) start & 0xFFFFFu);
        return ggml_backend_graph_compute_async(c->cuda_backend, &view);
    };

    for (int i = 0; i < cgraph->n_nodes; i++)
    {
        ggml_tensor * node = cgraph->nodes[i];
        const tsg_dsv4_fused_desc * d = tsg_dsv4_node_desc(node);
        if (!d)
        {
            if (run_start < 0) run_start = i;
            switch (node->op)
            {
                case GGML_OP_NONE:
                case GGML_OP_VIEW:
                case GGML_OP_RESHAPE:
                case GGML_OP_PERMUTE:
                case GGML_OP_TRANSPOSE:
                    break;
                default:
                    run_has_work = true;
                    break;
            }
            continue;
        }
        // A fused node depends on the run before it, so that run has to be
        // submitted first; both go to the same stream, which orders them.
        const enum ggml_status status = flush(i);
        if (status != GGML_STATUS_SUCCESS)
        {
            // Whatever we already launched is still in flight on this stream.
            // Drain it before returning, so the caller's error handling does
            // not race kernels that are still reading the graph's tensors.
            CUDA_CHECK(cudaStreamSynchronize(stream));
            return status;
        }
        if (stats) tsg_dsv4_stat_fused.fetch_add(1, std::memory_order_relaxed);
        if (d->kind == TSG_MATMUL_F32 || d->kind == TSG_MATMUL_ID_F32 ||
            d->kind == TSG_MATMUL_ID_QUANT_STRIP || d->kind == TSG_MATMUL_ID_QUANT_PAIR)
            tsg_matmul_cuda_compute(c->matmul, node);
        else if (d->kind == TSG_MATMUL_Q8_F32)
            tsg_matmul_q8_cuda_compute(node, c->cuda_backend);
        else if (d->kind == TSG_ATTN_F32_PARTIAL || d->kind == TSG_ATTN_F32_FINISH ||
                 d->kind == TSG_ATTN_F32_SOFTMAX || d->kind == TSG_ATTN_MASK_COMPACT ||
                 d->kind == TSG_ATTN_VISION_F32 || d->kind == TSG_ATTN_VISION_MMA)
            tsg_attention_cuda_compute(node, c->cuda_backend);
        else if (d->kind == TSG_DSV41_TP_MOE)
        {
            // Enqueues every rank's work behind this stream and makes this
            // stream wait for the gathered output; nothing waits on the host.
            GGML_ASSERT(d->device_launch != nullptr);
            d->device_launch(d->object, node, (void *) stream, c->device);
            CUDA_CHECK(cudaSetDevice(c->device));
        }
        else if (d->kind == TSG_MSA_ATTENTION || d->cuda_compute != nullptr)   // MiniMax-M3 MSA; Inkling 2 (tsg_inkling_fused.h)
        {
            GGML_ASSERT(d->cuda_compute != nullptr);
            d->cuda_compute(node, c->cuda_backend);
        }
        else
        {
            tsg_dsv4_fused_launch(d, node, stream);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    const enum ggml_status status = flush(cgraph->n_nodes);
    if (status != GGML_STATUS_SUCCESS) CUDA_CHECK(cudaStreamSynchronize(stream));
    if (stats)
    {
        tsg_dsv4_stat_calls.fetch_add(1, std::memory_order_relaxed);
        tsg_dsv4_stat_nodes.fetch_add((unsigned long long) cgraph->n_nodes, std::memory_order_relaxed);
        tsg_dsv4_stat_submit_ns.fetch_add((unsigned long long)
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - submit_t0).count(), std::memory_order_relaxed);
    }
    return status;
}

static const ggml_backend_i tsg_dsv4_backend_iface = {
    /* .get_name            = */ tsg_dsv4_backend_get_name,
    /* .free                = */ tsg_dsv4_backend_free,
    /* .set_tensor_async    = */ tsg_dsv4_backend_set_tensor_async,
    /* .get_tensor_async    = */ tsg_dsv4_backend_get_tensor_async,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ tsg_dsv4_backend_cpy_tensor_async,
    /* .synchronize         = */ tsg_dsv4_backend_synchronize,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ tsg_dsv4_backend_graph_compute,
    /* .event_record        = */ tsg_dsv4_backend_event_record,
    /* .event_wait          = */ tsg_dsv4_backend_event_wait,
    /* .graph_optimize      = */ tsg_dsv4_backend_graph_optimize,
};

// ---- device iface ----

static const char * tsg_dsv4_dev_get_name(ggml_backend_dev_t dev)
{
    return ((tsg_dsv4_backend_ctx *) dev->context)->name;
}

static const char * tsg_dsv4_dev_get_description(ggml_backend_dev_t dev)
{
    return ((tsg_dsv4_backend_ctx *) dev->context)->desc;
}

static void tsg_dsv4_dev_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    ggml_backend_dev_memory(c->cuda_dev, free, total);
}

static enum ggml_backend_dev_type tsg_dsv4_dev_get_type(ggml_backend_dev_t dev)
{
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void tsg_dsv4_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props)
{
    memset(props, 0, sizeof(*props));
    props->name = tsg_dsv4_dev_get_name(dev);
    props->description = tsg_dsv4_dev_get_description(dev);
    props->type = tsg_dsv4_dev_get_type(dev);
    tsg_dsv4_dev_get_memory(dev, &props->memory_free, &props->memory_total);
}

static ggml_backend_t tsg_dsv4_dev_init_backend(ggml_backend_dev_t dev, const char * params)
{
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return nullptr; // instances are created via tsg_dsv4_fused_backend_init
}

static ggml_backend_buffer_type_t tsg_dsv4_dev_get_buffer_type(ggml_backend_dev_t dev)
{
    return ((tsg_dsv4_backend_ctx *) dev->context)->cuda_buft;
}

static bool tsg_dsv4_dev_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    if (tsg_dsv4_node_desc(op) != nullptr) return true;
    // Claiming the CUDA device's ops too is what keeps this device's subgraph in
    // ONE scheduler split. Registering both backends instead splits the graph at
    // every alternation between them -- roughly 14 times per DeepSeek V4.1 layer.
    return ggml_backend_dev_supports_op(c->cuda_dev, op);
}

static bool tsg_dsv4_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    return buft == c->cuda_buft || ggml_backend_dev_supports_buft(c->cuda_dev, buft);
}

// Events belong to the paired CUDA device, which is also where they are
// recorded and waited on, so they behave exactly as an unwrapped CUDA event.
static ggml_backend_event_t tsg_dsv4_dev_event_new(ggml_backend_dev_t dev)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    return c->cuda_dev->iface.event_new ? c->cuda_dev->iface.event_new(c->cuda_dev) : nullptr;
}

static void tsg_dsv4_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    if (c->cuda_dev->iface.event_free) c->cuda_dev->iface.event_free(c->cuda_dev, event);
}

static void tsg_dsv4_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    if (c->cuda_dev->iface.event_synchronize) c->cuda_dev->iface.event_synchronize(c->cuda_dev, event);
}

static bool tsg_dsv4_dev_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op)
{
    auto * c = (tsg_dsv4_backend_ctx *) dev->context;
    return c->cuda_dev->iface.offload_op && c->cuda_dev->iface.offload_op(c->cuda_dev, op);
}

static const ggml_backend_device_i tsg_dsv4_device_iface = {
    /* .get_name             = */ tsg_dsv4_dev_get_name,
    /* .get_description      = */ tsg_dsv4_dev_get_description,
    /* .get_memory           = */ tsg_dsv4_dev_get_memory,
    /* .get_type             = */ tsg_dsv4_dev_get_type,
    /* .get_props            = */ tsg_dsv4_dev_get_props,
    /* .init_backend         = */ tsg_dsv4_dev_init_backend,
    /* .get_buffer_type      = */ tsg_dsv4_dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ tsg_dsv4_dev_supports_op,
    /* .supports_buft        = */ tsg_dsv4_dev_supports_buft,
    /* .offload_op           = */ tsg_dsv4_dev_offload_op,
    /* .event_new            = */ tsg_dsv4_dev_event_new,
    /* .event_free           = */ tsg_dsv4_dev_event_free,
    /* .event_synchronize    = */ tsg_dsv4_dev_event_synchronize,
};

static ggml_guid_t tsg_dsv4_backend_guid()
{
    static ggml_guid guid = { 0x7d, 0x54, 0x53, 0x44, 0x53, 0x56, 0x34, 0x46, 0x55, 0x53, 0x45, 0x44, 0x42, 0x4b, 0x4e, 0x44 };
    return &guid;
}

static ggml_backend_t tsg_dsv4_fused_backend_create(ggml_backend_t cuda_backend, bool may_fail)
{
    if (!cuda_backend || !ggml_backend_is_cuda(cuda_backend))
    {
        return nullptr;
    }

    auto * cc = (ggml_backend_cuda_context *) cuda_backend->context;

    auto * ctx = new tsg_dsv4_backend_ctx();
    ctx->device = cc->device;
    ctx->cuda_backend = cuda_backend;
    ctx->cuda_dev = ggml_backend_get_device(cuda_backend);
    ctx->cuda_buft = ggml_backend_get_default_buffer_type(cuda_backend);
    ctx->matmul = may_fail ? tsg_matmul_cuda_try_init(cuda_backend) : tsg_matmul_cuda_init(cuda_backend);
    if (!ctx->matmul)
    {
        delete ctx;
        return nullptr;
    }
    snprintf(ctx->name, sizeof(ctx->name), "TSDSV4-%d", ctx->device);
    snprintf(ctx->desc, sizeof(ctx->desc), "TensorSharp DSV4 fused ops (CUDA%d)", ctx->device);

    // One device record per backend instance, not one per CUDA device index: a
    // shared static would be re-pointed at each new model's context, and freeing
    // any one model would leave the others' device record dangling. The record
    // is reached on every supports_op call, so this has to be per instance.
    auto * dev = new ggml_backend_device();
    dev->iface = tsg_dsv4_device_iface;
    dev->reg = nullptr;
    dev->context = ctx;

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ tsg_dsv4_backend_guid(),
        /* .iface   = */ tsg_dsv4_backend_iface,
        /* .device  = */ dev,
        /* .context = */ ctx,
    };
    return backend;
}

ggml_backend_t tsg_dsv4_fused_backend_init(ggml_backend_t cuda_backend)
{
    return tsg_dsv4_fused_backend_create(cuda_backend, false);
}

ggml_backend_t tsg_dsv4_fused_backend_try_init(ggml_backend_t cuda_backend)
{
    return tsg_dsv4_fused_backend_create(cuda_backend, true);
}

// ---------------------------------------------------------------------------------------------------------------------
// A layer split's stage rows handed to the next stage's device without the host (the GGML executor's IGraphStageHandoff):
// a buffer of the target device holding a copy of a graph's kept output, copied behind the source stream's work (a peer copy
// between devices); the next graph's input leaf is then copied from it on its own stream. Nothing waits on the host, and the
// source stream's later work waits for the copy (its compute buffer is reused by its next run).
struct tsg_cuda_rows
{
    ggml_backend_buffer_t buffer = nullptr;
    void * data = nullptr;
    size_t bytes = 0;
    int device = -1;
    cudaEvent_t written = nullptr;   // the copy into `data` (recorded on the target stream)
    cudaEvent_t read = nullptr;      // the last copy out of `data` into a graph's input (recorded on the target stream)
};

static cudaStream_t tsg_cuda_backend_stream(ggml_backend_t cuda_backend, int * device)
{
    auto * cc = (ggml_backend_cuda_context *) cuda_backend->context;
    *device = cc->device;
    return cc->stream(cc->device, 0);
}

static void tsg_cuda_rows_sweep();

// A pair of devices a stage's rows cross, as the direct-CUDA executor's CudaStageLink: peer to peer where both devices report
// peer access and a round trip through it reads back what was written (the peer self-test), else through one reused
// page-locked host buffer; either way ordered on the two devices' streams by events, the host waiting for nothing.
// Released rows' buffers, kept for the next hand-off of their device (cudaFree synchronizes the device, and the next stage's
// launch would wait behind it): by device, a few each.
static std::mutex tsg_cuda_rows_pool_mu;
static std::vector<std::pair<int, ggml_backend_buffer_t>> tsg_cuda_rows_pool;

static ggml_backend_buffer_t tsg_cuda_rows_buffer(ggml_backend_t backend, int device, size_t bytes)
{
    {
        std::lock_guard<std::mutex> lk(tsg_cuda_rows_pool_mu);
        size_t best = SIZE_MAX;
        int at = -1;
        for (size_t i = 0; i < tsg_cuda_rows_pool.size(); i++)
        {
            const size_t size = ggml_backend_buffer_get_size(tsg_cuda_rows_pool[i].second);
            if (tsg_cuda_rows_pool[i].first == device && size >= bytes && size < best) { best = size; at = int(i); }
        }
        if (at >= 0)
        {
            ggml_backend_buffer_t b = tsg_cuda_rows_pool[size_t(at)].second;
            tsg_cuda_rows_pool.erase(tsg_cuda_rows_pool.begin() + at);
            return b;
        }
    }
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), bytes);
}

static void tsg_cuda_rows_buffer_release(int device, ggml_backend_buffer_t buffer)
{
    std::lock_guard<std::mutex> lk(tsg_cuda_rows_pool_mu);
    int mine = 0, smallest = -1;
    for (size_t i = 0; i < tsg_cuda_rows_pool.size(); i++)
    {
        if (tsg_cuda_rows_pool[i].first != device) continue;
        mine++;
        if (smallest < 0 || ggml_backend_buffer_get_size(tsg_cuda_rows_pool[i].second)
                                < ggml_backend_buffer_get_size(tsg_cuda_rows_pool[size_t(smallest)].second))
            smallest = int(i);
    }
    if (mine < 16) { tsg_cuda_rows_pool.emplace_back(device, buffer); return; }
    // Full: the smallest goes (a prompt's rows grow, and kept small buffers would make every larger one a new allocation).
    if (ggml_backend_buffer_get_size(tsg_cuda_rows_pool[size_t(smallest)].second) < ggml_backend_buffer_get_size(buffer))
        std::swap(tsg_cuda_rows_pool[size_t(smallest)].second, buffer);
    ggml_backend_buffer_free(buffer);
}

// The end of a graph's staged-input upload (its pinned block): the graph's next run waits for it before it rewrites the
// block, instead of synchronizing its device (whose stream may wait on the stage before it).
void * tsg_cuda_upload_fence(ggml_backend_t backend, void * fence)
{
    int device = -1;
    auto * cc = (ggml_backend_cuda_context *) backend->context;
    device = cc->device;
    CUDA_CHECK(cudaSetDevice(device));
    cudaEvent_t e = (cudaEvent_t) fence;
    if (e == nullptr) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(e, cc->stream(device, 0)));
    return e;
}

void tsg_cuda_fence_wait(void * fence)
{
    if (fence != nullptr) CUDA_CHECK(cudaEventSynchronize((cudaEvent_t) fence));
}

// One-shot graphs on a device share the backend's reused compute memory (alloc_graph_reuse_gallocr). A one-shot graph that
// returned with its work queued (a kept-output stage), or whose kept output a hand-off copy still reads, marks its device:
// the next one-shot graph's run there waits for that work before its inputs are uploaded into the same memory (an upload
// goes through a stream the queued work is not ordered with).
static std::mutex tsg_cuda_oneshot_mu;
static cudaEvent_t tsg_cuda_oneshot_events[64] = {};
static bool tsg_cuda_oneshot_marked[64] = {};

void tsg_cuda_oneshot_mark(ggml_backend_t backend)
{
    int device = -1;
    cudaStream_t stream = tsg_cuda_backend_stream(backend, &device);
    if (device < 0 || device >= 64) return;
    std::lock_guard<std::mutex> lk(tsg_cuda_oneshot_mu);
    CUDA_CHECK(cudaSetDevice(device));
    if (tsg_cuda_oneshot_events[device] == nullptr)
        CUDA_CHECK(cudaEventCreateWithFlags(&tsg_cuda_oneshot_events[device], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(tsg_cuda_oneshot_events[device], stream));
    tsg_cuda_oneshot_marked[device] = true;
}

void tsg_cuda_oneshot_wait(ggml_backend_t backend)
{
    int device = -1;
    tsg_cuda_backend_stream(backend, &device);
    if (device < 0 || device >= 64) return;
    cudaEvent_t e = nullptr;
    {
        std::lock_guard<std::mutex> lk(tsg_cuda_oneshot_mu);
        if (!tsg_cuda_oneshot_marked[device]) return;
        e = tsg_cuda_oneshot_events[device];
        tsg_cuda_oneshot_marked[device] = false;
    }
    CUDA_CHECK(cudaEventSynchronize(e));
}

void tsg_cuda_fence_free(void * fence)
{
    if (fence != nullptr) cudaEventDestroy((cudaEvent_t) fence);
}

struct tsg_cuda_link
{
    int from = -1, to = -1;
    bool peer = false;
    cudaEvent_t produced = nullptr;   // on `from`: the rows (or their staged copy) are ready
    cudaEvent_t consumed = nullptr;   // on `to`: the copy out of them is done (the source and the buffer may be reused)
    void * staging = nullptr;
    size_t staging_bytes = 0;
    bool consumed_recorded = false;
};

static std::mutex tsg_cuda_links_mu;
static std::vector<tsg_cuda_link *> tsg_cuda_links;

static bool tsg_cuda_peer_round_trip(int a, int b)
{
    const size_t n = 1 << 16;
    std::vector<uint32_t> pattern(n), back(n, 0);
    for (size_t i = 0; i < n; i++) pattern[i] = uint32_t(i * 2654435761u + uint32_t(a) * 97u + uint32_t(b));
    void * da = nullptr, * db = nullptr;
    bool ok = false;
    if (cudaSetDevice(a) == cudaSuccess && cudaMalloc(&da, n * 4) == cudaSuccess && cudaSetDevice(b) == cudaSuccess
        && cudaMalloc(&db, n * 4) == cudaSuccess)
    {
        ok = cudaSetDevice(a) == cudaSuccess && cudaMemcpy(da, pattern.data(), n * 4, cudaMemcpyHostToDevice) == cudaSuccess
             && cudaMemcpyPeer(db, b, da, a, n * 4) == cudaSuccess && cudaSetDevice(b) == cudaSuccess
             && cudaMemcpy(back.data(), db, n * 4, cudaMemcpyDeviceToHost) == cudaSuccess && back == pattern;
    }
    if (da != nullptr) { cudaSetDevice(a); cudaFree(da); }
    if (db != nullptr) { cudaSetDevice(b); cudaFree(db); }
    cudaGetLastError();
    return ok;
}

static tsg_cuda_link * tsg_cuda_link_for(int from, int to)
{
    std::lock_guard<std::mutex> lk(tsg_cuda_links_mu);
    for (tsg_cuda_link * l : tsg_cuda_links)
        if (l->from == from && l->to == to) return l;
    auto * l = new tsg_cuda_link();
    l->from = from;
    l->to = to;
    const char * why = "one device";
    if (from != to)
    {
        const char * off = std::getenv("TENSORSHARP_TP_DISABLE_P2P");
        int forward = 0, backward = 0;
        if (off != nullptr && off[0] == '1') why = "TENSORSHARP_TP_DISABLE_P2P=1";
        else if (cudaDeviceCanAccessPeer(&forward, from, to) != cudaSuccess || cudaDeviceCanAccessPeer(&backward, to, from) != cudaSuccess
                 || forward != 1 || backward != 1)
            why = "the devices report no peer access";
        else
        {
            // Enable both ways (ggml-cuda may have already); only access this probe enabled is turned off again.
            bool enabled[2] = { false, false };
            bool failed = false;
            const int pair[2] = { from, to };
            for (int i = 0; i < 2 && !failed; i++)
            {
                cudaSetDevice(pair[i]);
                const cudaError_t e = cudaDeviceEnablePeerAccess(pair[1 - i], 0);
                if (e == cudaSuccess) enabled[i] = true;
                else if (e != cudaErrorPeerAccessAlreadyEnabled) failed = true;
                cudaGetLastError();
            }
            if (failed) why = "enabling peer access failed";
            else if (tsg_cuda_peer_round_trip(from, to) && tsg_cuda_peer_round_trip(to, from))
            {
                l->peer = true;
                why = "peer self-test passed";
            }
            else
            {
                why = "peer self-test failed";
                for (int i = 0; i < 2; i++)
                    if (enabled[i]) { cudaSetDevice(pair[i]); cudaDeviceDisablePeerAccess(pair[1 - i]); cudaGetLastError(); }
            }
        }
    }
    else l->peer = true;
    CUDA_CHECK(cudaSetDevice(from));
    CUDA_CHECK(cudaEventCreateWithFlags(&l->produced, cudaEventDisableTiming));
    CUDA_CHECK(cudaSetDevice(to));
    CUDA_CHECK(cudaEventCreateWithFlags(&l->consumed, cudaEventDisableTiming));
    std::fprintf(stderr, "  Layer split (ggml_cuda): stage rows GPU %d -> GPU %d %s (%s), ordered on the devices (no host wait).\n",
                 from, to, from == to ? "within the device" : l->peer ? "peer to peer" : "through a page-locked host buffer", why);
    tsg_cuda_links.push_back(l);
    return l;
}

static void tsg_cuda_rows_sweep();

// Returns the rows' copy on the target device; *path: 1 within one device, 2 peer to peer, 3 through the page-locked buffer
// (GraphHandOffPath's values).
void * tsg_cuda_rows_hand_off(ggml_backend_t src_backend, const ggml_tensor * src, ggml_backend_t dst_backend, int * path)
{
    tsg_cuda_rows_sweep();
    int src_device = -1, dst_device = -1;
    cudaStream_t src_stream = tsg_cuda_backend_stream(src_backend, &src_device);
    cudaStream_t dst_stream = tsg_cuda_backend_stream(dst_backend, &dst_device);
    tsg_cuda_link * l = tsg_cuda_link_for(src_device, dst_device);
    const size_t bytes = ggml_nbytes(src);
    auto * r = new tsg_cuda_rows();
    r->bytes = bytes;
    r->device = dst_device;
    r->buffer = tsg_cuda_rows_buffer(dst_backend, dst_device, bytes);
    if (r->buffer == nullptr)
    {
        delete r;
        return nullptr;
    }
    r->data = ggml_backend_buffer_get_base(r->buffer);
    const bool staged = !l->peer;
    if (staged && l->staging_bytes < bytes)
    {
        const size_t had = l->staging_bytes;
        if (l->staging != nullptr)
        {
            if (l->consumed_recorded) { CUDA_CHECK(cudaSetDevice(dst_device)); CUDA_CHECK(cudaEventSynchronize(l->consumed)); }
            CUDA_CHECK(cudaFreeHost(l->staging));
            l->staging = nullptr;
            l->staging_bytes = 0;
        }
        // Doubled (at least): a page-locked free waits for every device, and a prompt's growing rows otherwise paid it often.
        const size_t want = std::max(bytes, 2 * had);
        const size_t size = (want + (size_t(1) << 20) - 1) & ~((size_t(1) << 20) - 1);
        CUDA_CHECK(cudaSetDevice(src_device));
        CUDA_CHECK(cudaHostAlloc(&l->staging, size, cudaHostAllocPortable));
        l->staging_bytes = size;
    }
    CUDA_CHECK(cudaSetDevice(src_device));
    if (staged) CUDA_CHECK(cudaMemcpyAsync(l->staging, src->data, bytes, cudaMemcpyDeviceToHost, src_stream));
    CUDA_CHECK(cudaEventRecord(l->produced, src_stream));
    CUDA_CHECK(cudaSetDevice(dst_device));
    CUDA_CHECK(cudaStreamWaitEvent(dst_stream, l->produced, 0));
    if (staged) CUDA_CHECK(cudaMemcpyAsync(r->data, l->staging, bytes, cudaMemcpyHostToDevice, dst_stream));
    else if (src_device == dst_device) CUDA_CHECK(cudaMemcpyAsync(r->data, src->data, bytes, cudaMemcpyDeviceToDevice, dst_stream));
    else CUDA_CHECK(cudaMemcpyPeerAsync(r->data, dst_device, src->data, src_device, bytes, dst_stream));
    CUDA_CHECK(cudaEventRecord(l->consumed, dst_stream));
    l->consumed_recorded = true;
    CUDA_CHECK(cudaEventCreateWithFlags(&r->written, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(r->written, dst_stream));
    // The source's later work (its graph's next run rewrites the rows; the next copy rewrites the staging buffer) waits.
    CUDA_CHECK(cudaSetDevice(src_device));
    CUDA_CHECK(cudaStreamWaitEvent(src_stream, l->consumed, 0));
    if (path != nullptr) *path = src_device == dst_device ? 1 : staged ? 3 : 2;
    return r;
}

bool tsg_cuda_rows_bind(void * rows, ggml_backend_t dst_backend, ggml_tensor * leaf)
{
    auto * r = static_cast<tsg_cuda_rows *>(rows);
    int device = -1;
    cudaStream_t stream = tsg_cuda_backend_stream(dst_backend, &device);
    if (r == nullptr || leaf == nullptr || leaf->data == nullptr || device != r->device) return false;
    const size_t bytes = std::min(r->bytes, ggml_nbytes(leaf));
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamWaitEvent(stream, r->written, 0));
    CUDA_CHECK(cudaMemcpyAsync(leaf->data, r->data, bytes, cudaMemcpyDeviceToDevice, stream));
    if (r->read == nullptr) CUDA_CHECK(cudaEventCreateWithFlags(&r->read, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(r->read, stream));
    return true;
}

void tsg_cuda_rows_download(void * rows, void * host, size_t bytes)
{
    auto * r = static_cast<tsg_cuda_rows *>(rows);
    CUDA_CHECK(cudaSetDevice(r->device));
    CUDA_CHECK(cudaEventSynchronize(r->written));
    CUDA_CHECK(cudaMemcpy(host, r->data, std::min(bytes, r->bytes), cudaMemcpyDeviceToHost));
}

// Rows released while their copies may still run: freed once their events complete (checked without waiting at the next
// hand-off or release), so releasing the input of a stage just launched does not wait for the stage before it.
static std::mutex tsg_cuda_rows_mu;
static std::vector<tsg_cuda_rows *> tsg_cuda_rows_pending;

static bool tsg_cuda_rows_done(const tsg_cuda_rows * r)
{
    CUDA_CHECK(cudaSetDevice(r->device));
    for (cudaEvent_t e : { r->read, r->written })
        if (e != nullptr)
        {
            const cudaError_t q = cudaEventQuery(e);
            if (q == cudaErrorNotReady) return false;
            CUDA_CHECK(q);
        }
    return true;
}

static void tsg_cuda_rows_destroy(tsg_cuda_rows * r)
{
    CUDA_CHECK(cudaSetDevice(r->device));
    if (r->read != nullptr) CUDA_CHECK(cudaEventDestroy(r->read));
    if (r->written != nullptr) CUDA_CHECK(cudaEventDestroy(r->written));
    if (r->buffer != nullptr) tsg_cuda_rows_buffer_release(r->device, r->buffer);
    delete r;
}

static void tsg_cuda_rows_sweep()
{
    std::lock_guard<std::mutex> lk(tsg_cuda_rows_mu);
    for (size_t i = 0; i < tsg_cuda_rows_pending.size();)
        if (tsg_cuda_rows_done(tsg_cuda_rows_pending[i]))
        {
            tsg_cuda_rows_destroy(tsg_cuda_rows_pending[i]);
            tsg_cuda_rows_pending[i] = tsg_cuda_rows_pending.back();
            tsg_cuda_rows_pending.pop_back();
        }
        else ++i;
}

void tsg_cuda_rows_free(void * rows)
{
    auto * r = static_cast<tsg_cuda_rows *>(rows);
    if (r == nullptr) return;
    if (tsg_cuda_rows_done(r)) tsg_cuda_rows_destroy(r);
    else
    {
        std::lock_guard<std::mutex> lk(tsg_cuda_rows_mu);
        tsg_cuda_rows_pending.push_back(r);
    }
    tsg_cuda_rows_sweep();
}
