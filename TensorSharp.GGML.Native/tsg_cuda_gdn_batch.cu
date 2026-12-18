// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A gated delta-net layer's decode step over several sequences at once (tsg_gdn_batch.h). The scan follows ggml-cuda's
// gated_delta_net_cuda (MIT, ggml-org/ggml, gated_delta_net.cu) for one token and no KDA gate, with each sequence's state
// read from and written back to its own tensor.

#include "tsg_gdn_batch.h"

#include <cuda_runtime.h>

#include <cstring>
#include <type_traits>

#ifdef TSG_GGML_USE_CUDA
#include "ggml_ops_dsv4_fused.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "tsg_cuda_ggml_common.cuh"   // ggml_backend_cuda_context (device, stream), warp_reduce_sum
#include "tsg_cuda_device.cuh"
#include "ggml-cuda/unary.cuh"

namespace
{
    constexpr int kMaxTaps = 8;

    struct PrefillJoinArgs
    {
        const void* sources[TSG_PREFILL_ROW_JOIN_MAX];
        void* output;
        int sequences;
        int first_block[TSG_PREFILL_ROW_JOIN_MAX];
        int offsets[TSG_PREFILL_ROW_JOIN_MAX];
        int lengths[TSG_PREFILL_ROW_JOIN_MAX];
    };

    template <typename T>
    __global__ void prefill_row_join(PrefillJoinArgs a)
    {
        constexpr int elements = sizeof(T) / sizeof(float);
        // Every block belongs to one source. A short source does not inherit the longest one's grid width.
        const int block = blockIdx.x;
        int sequence = 0, end = a.sequences;
        while (sequence + 1 < end)
        {
            const int middle = (sequence + end) / 2;
            if (block < a.first_block[middle]) end = middle;
            else sequence = middle;
        }
        const int index = (block - a.first_block[sequence]) * blockDim.x + threadIdx.x;
        if (index >= a.lengths[sequence] / elements) return;
        auto* output = static_cast<T*>(a.output) + a.offsets[sequence] / elements;
        output[index] = static_cast<const T*>(a.sources[sequence])[index];
    }

    struct ConvArgs
    {
        const float * x; long long x_row;     // [channels, n], x_row floats a row
        const float * kw;                     // [taps, channels]
        float * y;                            // [channels, n]
        int channels, taps, n;
        float * window[TSG_GDN_BATCH_MAX];    // [taps - 1, channels] each
    };

    struct PleConvArgs
    {
        const float *normed, *gated, *stream, *weight;
        float* out;
        int width, history, taps, dilation;
        float* window[TSG_GDN_BATCH_MAX];
    };

    // PLE stores its history in rows (one column per thread). Each thread reads its old taps
    // before sliding its own column forward and writing the normalized row into the history.
    __global__ void ple_decode_conv(PleConvArgs a)
    {
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= a.width) return;
        int row_index = blockIdx.y * a.width + col;
        float* past = a.window[blockIdx.y] + col;
        float x = a.normed[row_index];
        float sum = past[0] * a.weight[col];
        for (int t = 1; t < a.taps - 1; t++)
            sum = __fadd_rn(sum, __fmul_rn(past[t * a.dilation * a.width], a.weight[t * a.width + col]));
        sum = __fadd_rn(sum, __fmul_rn(x, a.weight[(a.taps - 1) * a.width + col]));
        for (int i = 1; i < a.history; i++) past[(i - 1) * a.width] = past[i * a.width];
        past[(a.history - 1) * a.width] = x;
        a.out[row_index] = a.stream[row_index] + (a.gated[row_index] + sum / (1.0f + expf(-sum)));
    }

    // A thread a channel of a sequence's row: the convolution over [window | row], then the window advanced past the row.
    // Each window element belongs to one thread, which reads it before it writes it.
    template <bool Activate, bool Exact = false>
    __global__ void gdn_decode_conv(ConvArgs a)
    {
        const int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
        if (c >= a.channels) return;
        const int hist = a.taps - 1;
        float * w = a.window[s] + (long long)c * hist;
        const float * k = a.kw + (long long)c * a.taps;
        const float xv = a.x[(long long)s * a.x_row + c];
        float in[kMaxTaps];
        for (int j = 0; j < hist; j++) in[j] = w[j];
        in[hist] = xv;
        float conv = 0.0f;
        for (int j = 0; j < a.taps; j++) conv += in[j] * k[j];
        if constexpr (Exact) conv = __fadd_rn(conv, 0.0f);
        if constexpr (Activate) conv = ggml_cuda_op_silu_single(conv);
        a.y[(long long)s * a.channels + c] = conv;
        for (int j = 0; j < hist; j++) w[j] = in[j + 1];
    }

    struct ScanArgs
    {
        const float * q; long long q_head, q_seq;
        const float * k; long long k_head, k_seq;
        const float * v; long long v_head, v_seq;
        const float * g; long long g_head, g_seq;
        const float * beta; long long b_head, b_seq;
        const float * dt, * decay;            // when packed, g and beta point to the raw projections
        float norm_eps;
        float * y;                            // [dv, vHeads, n]
        int k_heads, v_heads;
        float scale;
        float * state[TSG_GDN_BATCH_MAX];     // [dk, dv, vHeads] each, columns contiguous (M[col][i] = S[i][col])
    };

    constexpr int kColsPerWarp = 4;

    // Each warp normalizes one recurrent value head and gates it directly from the projection view.
    template <bool PackedPrefill>
    __global__ void gdn_output_norm(const float4* scores, const float4* gate, const float4* weight, float4* out,
        int heads, int vectors, int64_t gate_head, int64_t gate_row, float eps, bool sigmoid)
    {
        constexpr int lanes = 32;
        const int i = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
        if (i >= vectors) return;
        const int lane = threadIdx.x % lanes;
        const float4 x = scores[i * lanes + lane];
        const float4 z = gate[(i / heads) * gate_row + (i % heads) * gate_head + lane];
        const float4 w = weight[lane];
        float square = x.x * x.x;
        square += x.y * x.y;
        square += x.z * x.z;
        square += x.w * x.w;
        const float inv = rsqrtf(warp_reduce_sum<lanes>(square) / 128.0f + eps);
        const auto apply = [=](float y, float g, float gamma) {
            if constexpr (PackedPrefill)
            {
                float activation = sigmoid ? 1.0f / (1.0f + expf(-g)) : ggml_cuda_op_silu_single(g);
                return (inv * y * gamma) * activation;
            }
            float s = 1.0f / (1.0f + expf(-g));
            return (y * inv * gamma) * (sigmoid ? s : g * s);
        };
        out[i * lanes + lane] = make_float4(apply(x.x, z.x, w.x), apply(x.y, z.y, w.y),
                                            apply(x.z, z.z, w.z), apply(x.w, z.w, w.w));
    }

    // Grid (vHeads, n, columns / (kColsPerWarp * warps)), block (32, warps): as ggml's kernel, a warp split into kColsPerWarp
    // segments, each owning one state column and reducing within itself.
    template <int S_v, bool Packed, bool Exact = false>
    __global__ void __launch_bounds__(32 * 4, 2) gdn_decode_scan(ScanArgs a)
    {
        constexpr int warp_size = 32;
        constexpr int lanes_per_col = warp_size / kColsPerWarp;
        constexpr int rows_per_lane = S_v / lanes_per_col;
        const int h = blockIdx.x, s = blockIdx.y;
        const int lane = threadIdx.x;
        const int col_in_warp = lane / lanes_per_col;
        const int lane_in_col = lane - col_in_warp * lanes_per_col;
        const int col = (blockIdx.z * blockDim.y + threadIdx.y) * kColsPerWarp + col_in_warp;

        const int hk = h % a.k_heads;
        const float * q_t = a.q + (long long)s * a.q_seq + (long long)hk * a.q_head;
        const float * k_t = a.k + (long long)s * a.k_seq + (long long)hk * a.k_head;
        const float * v_t = a.v + (long long)s * a.v_seq + (long long)h * a.v_head;
        float g_val, beta_val;
        if constexpr (Packed)
        {
            // Reuse the head's normalized rows across all state columns handled by this CTA.
            __shared__ float q_norm[S_v], k_norm[S_v], gate[2];
            if (threadIdx.y == 0)
            {
                constexpr int values_per_lane = S_v / warp_size;
                float q_vals[values_per_lane], k_vals[values_per_lane];
                float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
                for (int r = 0; r < values_per_lane; r++)
                {
                    const int i = lane * values_per_lane + r;
                    q_vals[r] = q_t[i];
                    k_vals[r] = k_t[i];
                    if constexpr (!Exact)
                    {
                        q_sq += q_vals[r] * q_vals[r];
                        k_sq += k_vals[r] * k_vals[r];
                    }
                }
                if constexpr (Exact)
                {
                    static_assert(values_per_lane == 4);
                    // Preserve the grouping of the vectorized ggml RMSNorm feeding this single-row scan.
                    q_sq += q_vals[0] * q_vals[0] + q_vals[1] * q_vals[1] + q_vals[2] * q_vals[2] + q_vals[3] * q_vals[3];
                    k_sq += k_vals[0] * k_vals[0] + k_vals[1] * k_vals[1] + k_vals[2] * k_vals[2] + k_vals[3] * k_vals[3];
                }
                // GraphEmitter.L2Norm uses RMSNorm(eps / d) followed by a scale of 1 / sqrt(d).
                const float eps = a.norm_eps / S_v;
                const float q_mean = warp_reduce_sum<warp_size>(q_sq) / S_v;
                const float k_mean = warp_reduce_sum<warp_size>(k_sq) / S_v;
                const float q_scale = rsqrtf(Exact ? __fadd_rn(q_mean, eps) : q_mean + eps);
                const float k_scale = rsqrtf(Exact ? __fadd_rn(k_mean, eps) : k_mean + eps);
#pragma unroll
                for (int r = 0; r < values_per_lane; r++)
                {
                    const int i = lane * values_per_lane + r;
                    q_norm[i] = (q_vals[r] * q_scale) * a.scale;
                    k_norm[i] = (k_vals[r] * k_scale) * a.scale;
                }
                if (lane == 0)
                {
                    const float alpha = a.g[(long long)s * a.g_seq + h] + a.dt[h];
                    const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
                    const float log_decay = Exact ? __fmul_rn(a.decay[h], softplus) : a.decay[h] * softplus;
                    gate[0] = expf(log_decay);
                    gate[1] = 1.0f / (1.0f + expf(-a.beta[(long long)s * a.b_seq + h]));
                }
            }
            __syncthreads();
            q_t = q_norm;
            k_t = k_norm;
            g_val = gate[0];
            beta_val = gate[1];
        }
        else
        {
            g_val = expf(a.g[(long long)s * a.g_seq + (long long)h * a.g_head]);
            beta_val = a.beta[(long long)s * a.b_seq + (long long)h * a.b_head];
        }
        float * state = a.state[s] + (long long)h * S_v * S_v + (long long)col * S_v;

        float s_shard[rows_per_lane], k_reg[rows_per_lane], q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++)
        {
            const int i = r * lanes_per_col + lane_in_col;
            s_shard[r] = state[i];
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        // kv[col] = (S^T k)[col]
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) kv_shard += s_shard[r] * k_reg[r];
        const float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

        // delta[col] = (v[col] - g kv[col]) beta; S[i][col] = g S[i][col] + k[i] delta[col]; y[col] = (S^T q)[col]
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++)
        {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);
        if (lane_in_col == 0) a.y[((long long)s * a.v_heads + h) * S_v + col] = attn_col * a.scale;

#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) state[r * lanes_per_col + lane_in_col] = s_shard[r];
    }

    long long floats(size_t bytes) { return (long long)(bytes / sizeof(float)); }
    unsigned int blocks(long long n, int per) { return (unsigned int)((n + per - 1) / per); }

    template <typename T>
    void launch_prefill_row_join(PrefillJoinArgs& args, cudaStream_t stream)
    {
        constexpr int threads = 256;
        constexpr int elements = sizeof(T) / sizeof(float);
        int grid = 0;
        for (int s = 0; s < args.sequences; ++s)
        {
            args.first_block[s] = grid;
            grid += blocks(args.lengths[s] / elements, threads);
        }
        prefill_row_join<T><<<grid, threads, 0, stream>>>(args);
    }
}

void tsg_gdn_cuda_compute(ggml_tensor * dst, ggml_backend_t backend)
{
    auto * context = static_cast<ggml_backend_cuda_context *>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    memcpy(&params, dst->op_params, sizeof(params));
    const auto * d = static_cast<const tsg_dsv4_fused_desc *>(params.userdata);
    const auto * b = static_cast<const tsg_gdn_batch *>(d->object);
    if (b != nullptr)
        for (int s = 0; s < b->n; s++) GGML_ASSERT(b->leaf[s]->data != nullptr && "a batched delta-net leaf without device memory");
    switch (d->kind)
    {
        case TSG_PREFILL_ROW_JOIN:
        {
            PrefillJoinArgs a{};
            a.output = dst->data;
            a.sequences = b->n;
            const int width = static_cast<int>(dst->ne[0]);
            std::uintptr_t alignment = reinterpret_cast<std::uintptr_t>(a.output);
            int total = 0;
            for (int s = 0; s < b->n; ++s)
            {
                a.sources[s] = b->leaf[s]->data;
                a.offsets[s] = total;
                a.lengths[s] = width * static_cast<int>(b->leaf[s]->ne[1]);
                total += a.lengths[s];
                alignment |= reinterpret_cast<std::uintptr_t>(a.sources[s]);
            }
            if (width % 4 == 0 && alignment % alignof(uint4) == 0)
                launch_prefill_row_join<uint4>(a, stream);
            else
                launch_prefill_row_join<std::uint32_t>(a, stream);
        } break;
        case TSG_PLE_DECODE_CONVS:
        {
            PleConvArgs a{};
            a.normed = static_cast<const float*>(dst->src[0]->data);
            a.gated = static_cast<const float*>(dst->src[1]->data);
            a.stream = static_cast<const float*>(dst->src[2]->data);
            a.weight = static_cast<const float*>(dst->src[3]->data);
            a.out = static_cast<float*>(dst->data);
            a.width = static_cast<int>(dst->ne[0]);
            a.taps = static_cast<int>(dst->src[3]->ne[1]);
            a.dilation = d->i0;
            a.history = (a.taps - 1) * a.dilation;
            for (int s = 0; s < b->n; s++) a.window[s] = static_cast<float*>(b->leaf[s]->data);
            ple_decode_conv<<<dim3(blocks(a.width, 128), b->n), 128, 0, stream>>>(a);
        } break;
        case TSG_GDN_DECODE_OUTPUT_NORM:
        {
            const ggml_tensor* scores = dst->src[0];
            const ggml_tensor* gate = dst->src[1];
            int vectors = static_cast<int>(scores->ne[1] * scores->ne[2]);
            const dim3 grid(blocks(vectors, 4));
            auto launch = [&](auto packed_prefill)
            {
                gdn_output_norm<decltype(packed_prefill)::value><<<grid, 128, 0, stream>>>(static_cast<const float4*>(scores->data),
                    static_cast<const float4*>(gate->data), static_cast<const float4*>(dst->src[2]->data),
                    static_cast<float4*>(dst->data), static_cast<int>(scores->ne[1]), vectors,
                    gate->nb[1] / sizeof(float4), gate->nb[2] / sizeof(float4), d->f0, d->i0 != 0);
            };
            if (d->i1 != 0) launch(std::true_type{});
            else launch(std::false_type{});
        } break;
        case TSG_GDN_DECODE_CONVS:
        case TSG_GDN_DECODE_ACTIVATED_CONVS:
        {
            const ggml_tensor * x = dst->src[0], * kernel = dst->src[1];
            ConvArgs a{};
            a.x = (const float *)x->data; a.x_row = floats(x->nb[1]);
            a.kw = (const float *)kernel->data;
            a.y = (float *)dst->data;
            a.channels = (int)x->ne[0]; a.taps = (int)kernel->ne[0]; a.n = b->n;
            for (int s = 0; s < b->n; s++) a.window[s] = (float *)b->leaf[s]->data;
            const dim3 grid(blocks(a.channels, 128), b->n);
            const bool exact = b->n == 1;
            if (d->kind == TSG_GDN_DECODE_ACTIVATED_CONVS)
            {
                if (exact) gdn_decode_conv<true, true><<<grid, 128, 0, stream>>>(a);
                else gdn_decode_conv<true><<<grid, 128, 0, stream>>>(a);
            }
            else if (exact)
                gdn_decode_conv<false, true><<<grid, 128, 0, stream>>>(a);
            else
                gdn_decode_conv<false><<<grid, 128, 0, stream>>>(a);
        } break;
        case TSG_GDN_DECODE_SCANS:
        case TSG_GDN_DECODE_PACKED_SCANS:
        {
            ScanArgs a{};
            const bool packed = d->kind == TSG_GDN_DECODE_PACKED_SCANS;
            const int S_v = (int)dst->ne[0];
            if (packed)
            {
                const ggml_tensor * qkv = dst->src[0], * alpha = dst->src[1], * beta = dst->src[2];
                a.k_heads = d->i0;
                const long long qk_width = (long long)S_v * a.k_heads;
                a.q = (const float *)qkv->data;
                a.k = a.q + qk_width;
                a.v = a.k + qk_width;
                a.q_head = a.k_head = a.v_head = S_v;
                a.q_seq = a.k_seq = a.v_seq = floats(qkv->nb[1]);
                a.g = (const float *)alpha->data; a.g_seq = floats(alpha->nb[1]);
                a.beta = (const float *)beta->data; a.b_seq = floats(beta->nb[1]);
                a.dt = (const float *)dst->src[3]->data;
                a.decay = (const float *)dst->src[4]->data;
                a.norm_eps = d->f0;
            }
            else
            {
                const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * g = dst->src[3], * beta = dst->src[4];
                a.q = (const float *)q->data; a.q_head = floats(q->nb[1]); a.q_seq = floats(q->nb[3]);
                a.k = (const float *)k->data; a.k_head = floats(k->nb[1]); a.k_seq = floats(k->nb[3]);
                a.v = (const float *)v->data; a.v_head = floats(v->nb[1]); a.v_seq = floats(v->nb[3]);
                a.g = (const float *)g->data; a.g_head = floats(g->nb[1]); a.g_seq = floats(g->nb[3]);
                a.beta = (const float *)beta->data; a.b_head = floats(beta->nb[1]); a.b_seq = floats(beta->nb[3]);
                a.k_heads = (int)q->ne[1];
            }
            a.y = (float *)dst->data;
            a.v_heads = (int)dst->ne[1];
            a.scale = 1.0f / sqrtf((float)S_v);
            for (int s = 0; s < b->n; s++) a.state[s] = (float *)b->leaf[s]->data;
            // As ggml's launcher: four warps a CTA unless that leaves SMs without one.
            const int nsm = ggml_cuda_info().devices[context->device].nsm;
            int warps = 4;
            while (warps > 1 && a.v_heads * b->n * (S_v / (kColsPerWarp * warps)) < nsm) warps /= 2;
            const dim3 grid(a.v_heads, b->n, (S_v + kColsPerWarp * warps - 1) / (kColsPerWarp * warps));
            if (packed)
            {
                if (b->n == 1) gdn_decode_scan<128, true, true><<<grid, dim3(32, warps), 0, stream>>>(a);
                else gdn_decode_scan<128, true><<<grid, dim3(32, warps), 0, stream>>>(a);
            }
            else
                gdn_decode_scan<128, false><<<grid, dim3(32, warps), 0, stream>>>(a);
        } break;
        default:
            GGML_ABORT("tsg_gdn_cuda_compute: unknown kind %d", d->kind);
    }
    CUDA_CHECK(cudaGetLastError());
}
#endif
