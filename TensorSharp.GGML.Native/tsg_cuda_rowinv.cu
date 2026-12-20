// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Row-invariant products of quantized matrices (tsg_rowinv.h): every column of a product of several is computed with
// the arithmetic of ggml-cuda's one-column mat-vec (mul_mat_vec_q<type, 1> in ggml-cuda/mmvq.cu, ggml v1.3.0) on the
// devices whose one-column layout is MMVQ_PARAMETERS_GENERIC (NVIDIA from Ampere on, except DGX Spark and Jetson Orin):
// four warps a row block; a thread sums its blocks kbx = tid / (qi / vdr), then every vdr * 128 / qi blocks, with ggml's
// dot of the type; warps 1 to 3 hand their partial sums over shared memory and warp 0 adds them in that order, then
// reduces its lanes with the XOR shuffle. A block computes one row for all its columns, so the matrix is read once for the
// columns where one-column products would read it once a column. GgmlCudaRowInvariantOpsTests holds every column to the
// one-column product's bits.

#include "tsg_rowinv.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include "tsg_cuda_device.cuh"
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"

#include <cstdint>
#include <algorithm>
#include <cstring>

namespace tsg_rowinv_mmvq
{
    namespace
    {
        constexpr int warp = 32;
        constexpr int nwarps = 4;   // calc_nwarps(type, 1, MMVQ_PARAMETERS_GENERIC)

        // ggml-cuda's mat-vec dot of a type and its values a thread takes a call (get_vec_dot_q_cuda, get_vdr_mmvq).
        template <ggml_type type> struct dot;
#define TSG_ROWINV_DOT(T, F, V)                                                                                    \
        template <> struct dot<T>                                                                                  \
        {                                                                                                          \
            static constexpr int vdr = V;                                                                          \
            static __device__ __forceinline__ float f(const void* __restrict__ vx, const block_q8_1* __restrict__ y, \
                                                      const int& kbx, const int& kqs)                              \
            {                                                                                                      \
                return F(vx, y, kbx, kqs);                                                                         \
            }                                                                                                      \
        };
        TSG_ROWINV_DOT(GGML_TYPE_Q4_0, vec_dot_q4_0_q8_1, VDR_Q4_0_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q4_1, vec_dot_q4_1_q8_1, VDR_Q4_1_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q5_0, vec_dot_q5_0_q8_1, VDR_Q5_0_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q5_1, vec_dot_q5_1_q8_1, VDR_Q5_1_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q8_0, vec_dot_q8_0_q8_1, VDR_Q8_0_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q2_K, vec_dot_q2_K_q8_1, VDR_Q2_K_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q3_K, vec_dot_q3_K_q8_1, VDR_Q3_K_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q4_K, vec_dot_q4_K_q8_1, VDR_Q4_K_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q5_K, vec_dot_q5_K_q8_1, VDR_Q5_K_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_Q6_K, vec_dot_q6_K_q8_1, VDR_Q6_K_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ2_XXS, vec_dot_iq2_xxs_q8_1, VDR_IQ2_XXS_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ2_XS, vec_dot_iq2_xs_q8_1, VDR_IQ2_XS_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ2_S, vec_dot_iq2_s_q8_1, VDR_IQ2_S_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ3_XXS, vec_dot_iq3_xxs_q8_1, VDR_IQ3_XXS_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ3_S, vec_dot_iq3_s_q8_1, VDR_IQ3_S_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ1_S, vec_dot_iq1_s_q8_1, VDR_IQ1_S_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ1_M, vec_dot_iq1_m_q8_1, VDR_IQ1_M_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ4_NL, vec_dot_iq4_nl_q8_1, VDR_IQ4_NL_Q8_1_MMVQ)
        TSG_ROWINV_DOT(GGML_TYPE_IQ4_XS, vec_dot_iq4_xs_q8_1, VDR_IQ4_XS_Q8_1_MMVQ)
#undef TSG_ROWINV_DOT

        // Row blockIdx.x of src0 times columns [0, n) of the q8_1 rows (n <= ncols): a block of four warps. Each column sums
        // and reduces as the one-column mat-vec does, whatever the columns beside it. (More rows a block, taken together or in
        // turn, measured slower on an A40: the kernel is bound by its loads' issue, not by reading the activations again.)
        template <ggml_type type, int ncols>
        __launch_bounds__(nwarps * warp, 1)
        __global__ void rowinv_mat_vec(const void* __restrict__ vx, const block_q8_1* __restrict__ vy, float* __restrict__ dst,
                                       const int ncols_x, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
                                       const int n)
        {
            constexpr int qk = ggml_cuda_type_traits<type>::qk;
            constexpr int qi = ggml_cuda_type_traits<type>::qi;
            constexpr int vdr = dot<type>::vdr;

            const int tid = warp * threadIdx.y + threadIdx.x;
            const int row = blockIdx.x;
            const int blocks_per_row_x = ncols_x / qk;
            constexpr int blocks_per_iter = vdr * nwarps * warp / qi;

            float tmp[ncols] = {0.0f};
            const int kbx_offset = row * stride_row_x;
            for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter)
            {
                const int kby = kbx * (qk / QK8_1);
                const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
                for (int j = 0; j < ncols; ++j)
                    if (j < n) tmp[j] += dot<type>::f(vx, &vy[j * stride_col_y + kby], kbx_offset + kbx, kqs);
            }

            __shared__ float tmp_shared[nwarps - 1][ncols][warp];
            if (threadIdx.y > 0)
            {
#pragma unroll
                for (int j = 0; j < ncols; ++j) tmp_shared[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
            }
            __syncthreads();
            if (threadIdx.y > 0) return;

#pragma unroll
            for (int j = 0; j < ncols; ++j)
            {
#pragma unroll
                for (int l = 0; l < nwarps - 1; ++l) tmp[j] += tmp_shared[l][j][threadIdx.x];
                tmp[j] = warp_reduce_sum<warp, true>(tmp[j]);
                if (threadIdx.x == 0 && j < n) dst[j * stride_col_dst + row] = tmp[j];
            }
        }

        cudaStream_t stream_for(ggml_backend_t backend)
        {
            auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
            CUDA_CHECK(tsg_cuda_set_device(context->device));
            return context->stream(context->device, 0);
        }

        template <ggml_type type>
        void launch(const ggml_tensor* w, const block_q8_1* y, float* out, std::int64_t columns, std::int64_t stride_col_y,
                    std::int64_t stride_col_dst, cudaStream_t stream)
        {
            const int stride_row_x = static_cast<int>(w->nb[1] / ggml_type_size(type));
            const int ne = static_cast<int>(w->ne[0]), sy = static_cast<int>(stride_col_y), sd = static_cast<int>(stride_col_dst);
            const dim3 grid(static_cast<unsigned>(w->ne[1]), 1, 1), block(warp, nwarps, 1);
            for (std::int64_t c = 0; c < columns; c += 32)
            {
                const int n = static_cast<int>(std::min<std::int64_t>(32, columns - c));
                const block_q8_1* yc = y + c * stride_col_y;
                float* oc = out + c * stride_col_dst;
                if (n <= 4) rowinv_mat_vec<type, 4><<<grid, block, 0, stream>>>(w->data, yc, oc, ne, stride_row_x, sy, sd, n);
                else if (n <= 8) rowinv_mat_vec<type, 8><<<grid, block, 0, stream>>>(w->data, yc, oc, ne, stride_row_x, sy, sd, n);
                else if (n <= 16) rowinv_mat_vec<type, 16><<<grid, block, 0, stream>>>(w->data, yc, oc, ne, stride_row_x, sy, sd, n);
                else rowinv_mat_vec<type, 32><<<grid, block, 0, stream>>>(w->data, yc, oc, ne, stride_row_x, sy, sd, n);
            }
        }

        bool has_dot(ggml_type type)
        {
            switch (type)
            {
            case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
                return true;
            default:
                return false;
            }
        }
    }

    bool supported(ggml_backend_t backend, ggml_type type)
    {
        if (backend == nullptr || !has_dot(type)) return false;
        const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
        const int cc = ggml_cuda_info().devices[context->device].cc;
        // get_device_table_id(cc) == MMVQ_PARAMETERS_GENERIC on NVIDIA: Ampere and newer kernels, not GB10 or Orin.
        const int arch = ggml_cuda_highest_compiled_arch(cc);
        return GGML_CUDA_CC_IS_NVIDIA(cc) && arch >= GGML_CUDA_CC_AMPERE && arch != GGML_CUDA_CC_GB10 && arch != GGML_CUDA_CC_ORIN;
    }

    std::size_t quantized_bytes(std::int64_t values, std::int64_t columns)
    {
        return static_cast<std::size_t>(GGML_PAD(values, MATRIX_ROW_PADDING) / QK8_1 * columns) * sizeof(block_q8_1);
    }

    void quantize(ggml_tensor* dst, ggml_backend_t backend)
    {
        const ggml_tensor* x = dst->src[0];
        const std::size_t ts = ggml_type_size(x->type);
        const std::int64_t padded = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
        quantize_row_q8_1_cuda(x->data, x->type, dst->data, x->ne[0], x->nb[1] / ts, x->nb[2] / ts, x->nb[3] / ts,
                               padded, x->ne[1], 1, 1, stream_for(backend));
        CUDA_CHECK(cudaGetLastError());
    }

    void product(ggml_tensor* dst, ggml_backend_t backend)
    {
        const ggml_tensor* w = dst->src[0];
        const auto* y = static_cast<const block_q8_1*>(dst->src[1]->data);
        auto* out = static_cast<float*>(dst->data);
        const std::int64_t columns = dst->ne[1];
        const std::int64_t stride_col_y = GGML_PAD(w->ne[0], MATRIX_ROW_PADDING) / QK8_1;
        const std::int64_t stride_col_dst = dst->nb[1] / sizeof(float);
        const cudaStream_t stream = stream_for(backend);
        switch (w->type)
        {
#define TSG_ROWINV_CASE(T) case T: launch<T>(w, y, out, columns, stride_col_y, stride_col_dst, stream); break;
        TSG_ROWINV_CASE(GGML_TYPE_Q4_0) TSG_ROWINV_CASE(GGML_TYPE_Q4_1) TSG_ROWINV_CASE(GGML_TYPE_Q5_0)
        TSG_ROWINV_CASE(GGML_TYPE_Q5_1) TSG_ROWINV_CASE(GGML_TYPE_Q8_0) TSG_ROWINV_CASE(GGML_TYPE_Q2_K)
        TSG_ROWINV_CASE(GGML_TYPE_Q3_K) TSG_ROWINV_CASE(GGML_TYPE_Q4_K) TSG_ROWINV_CASE(GGML_TYPE_Q5_K)
        TSG_ROWINV_CASE(GGML_TYPE_Q6_K) TSG_ROWINV_CASE(GGML_TYPE_IQ2_XXS) TSG_ROWINV_CASE(GGML_TYPE_IQ2_XS)
        TSG_ROWINV_CASE(GGML_TYPE_IQ2_S) TSG_ROWINV_CASE(GGML_TYPE_IQ3_XXS) TSG_ROWINV_CASE(GGML_TYPE_IQ3_S)
        TSG_ROWINV_CASE(GGML_TYPE_IQ1_S) TSG_ROWINV_CASE(GGML_TYPE_IQ1_M) TSG_ROWINV_CASE(GGML_TYPE_IQ4_NL)
        TSG_ROWINV_CASE(GGML_TYPE_IQ4_XS)
#undef TSG_ROWINV_CASE
        default: GGML_ABORT("tsg_rowinv_mmvq: unsupported type");
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace tsg_rowinv_attention
{
    namespace
    {
        // The window's rows that may read view v: the views ending below the window's last bucket are read by every row but
        // the last (whose one-row step's window ends where the window does), the views starting past the window's first
        // band bucket by every row but the first (whose one-row step's window starts where the window does).
        __host__ __device__ inline bool may_read(const view& v, std::int64_t keys, std::int64_t row, std::int64_t count)
        {
            return (v.end == keys || row < count - 1) && (v.start == 0 || row > 0);
        }

        // Row r's view (its index in views[]): its last finite key (its position, relative to the window's first cell) c picks
        // the end, its one-row step's bucket, and with a band the start, the bucket at or below c - band. A row whose view
        // is not one it was computed over (none finite, a mask of another rule) keeps the window's view.
        __global__ void pick_views(const half* __restrict__ mask, const std::int64_t mask_row, float* __restrict__ dst,
                                   const std::int64_t row_floats, const std::int64_t count, const std::int64_t keys,
                                   const std::int64_t bucket, const std::int64_t band, const view v1, const view v2,
                                   const view v3, const int nviews)
        {
            const std::int64_t r = blockIdx.x;
            const auto* m = reinterpret_cast<const unsigned short*>(mask + r * mask_row);
            int last = -1;
            for (std::int64_t c = threadIdx.x; c < keys; c += blockDim.x)
                if (m[c] != 0xFC00u) last = static_cast<int>(c);   // finite (F16 -inf is 0xFC00)
            __shared__ int best;
            if (threadIdx.x == 0) best = -1;
            __syncthreads();
            atomicMax(&best, last);
            __syncthreads();
            const std::int64_t c = best;
            if (c < 0) return;
            const view all[kMaxViews] = { { 0, keys }, v1, v2, v3 };
            std::int64_t low_end = keys, high_start = 0;
            for (int v = 1; v < nviews; ++v)
            {
                if (all[v].end < keys) low_end = all[v].end;
                if (all[v].start > 0) high_start = all[v].start;
            }
            const view own = { high_start > 0 && c - band >= bucket ? high_start : 0, low_end < keys && c + 1 <= low_end ? low_end : keys };
            int pick = 0;
            for (int v = 1; v < nviews; ++v)
                if (all[v].start == own.start && all[v].end == own.end && may_read(all[v], keys, r, count)) pick = v;
            if (pick == 0) return;
            const float* from = dst + (pick * count + r) * row_floats;
            float* to = dst + r * row_floats;
            for (std::int64_t i = threadIdx.x; i < row_floats; i += blockDim.x) to[i] = from[i];
        }
    }

    int views(const rows& r, std::int64_t keys, view (&out)[kMaxViews])
    {
        int n = 0;
        out[n++] = { 0, keys };
        const std::int64_t s = r.bucket;
        // The window's first cell is a multiple of the bucket, so its rows' one-row windows end at a multiple of it (or the
        // window's end) and start at one; a window of more rows than a bucket would reach past the next one.
        if (s <= 0 || r.count < 2 || r.count > s || keys <= 0) return n;
        const std::int64_t low_end = (keys - 1) / s * s;
        const std::int64_t high_start = r.band > 0 && s < keys ? s : 0;
        if (low_end > 0) out[n++] = { 0, low_end };
        if (high_start > 0) out[n++] = { high_start, keys };
        if (high_start > 0 && low_end > high_start) out[n++] = { high_start, low_end };
        return n;
    }

    std::int64_t result_rows(const rows& r, std::int64_t keys)
    {
        view v[kMaxViews];
        return r.count * views(r, keys, v);
    }

    std::size_t extra_bytes(ggml_backend_t backend, const ggml_tensor* proto)
    {
        const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
        // ggml_cuda_flash_attn_ext_get_alloc_size measures from the node's data pointer (null here); the slack covers its
        // alignment at any real address.
        return ggml_cuda_flash_attn_ext_get_alloc_size(context->device, proto) - ggml_nbytes(proto) + 4096;
    }

    bool supported(ggml_backend_t backend, const ggml_tensor* proto)
    {
        if (backend == nullptr || proto == nullptr || proto->op != GGML_OP_FLASH_ATTN_EXT) return false;
        const auto* context = static_cast<const ggml_backend_cuda_context*>(backend->context);
        return ggml_cuda_flash_attn_ext_supported(context->device, proto);
    }

    void compute(ggml_tensor* dst, ggml_backend_t backend)
    {
        auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
        CUDA_CHECK(tsg_cuda_set_device(context->device));
        ggml_custom_op_params params;
        memcpy(&params, dst->op_params, sizeof(params));
        const auto* d = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
        const auto* a = static_cast<const rows*>(d->object);
        ggml_tensor* q = dst->src[0];
        ggml_tensor* k = dst->src[1];
        ggml_tensor* v = dst->src[2];
        ggml_tensor* mask = dst->src[3];
        const std::int64_t keys = k->ne[1];
        view all[kMaxViews];
        const int nviews = views(*a, keys, all);
        const std::size_t row_bytes = ggml_nbytes(a->proto);
        // Every view a row may read, in order (view 0 for every row first): an attention's F16 copies of K and V go past its
        // own result, over results computed after it.
        for (int w = 0; w < nviews; ++w)
            for (std::int64_t r = 0; r < a->count; ++r)
            {
                if (!may_read(all[w], keys, r, a->count)) continue;
                const view& kv = all[w];
                ggml_tensor qr = *q;
                qr.ne[1] = 1;
                qr.data = static_cast<char*>(q->data) + r * q->nb[1];
                ggml_tensor mr = *mask;
                if (kv.start != 0 || kv.end != keys) mr.ne[0] = kv.end - kv.start;   // the one-row step's mask is its keys wide
                mr.ne[1] = 1;
                mr.data = static_cast<char*>(mask->data) + r * mask->nb[1] + kv.start * mask->nb[0];
                ggml_tensor kr = *k;
                kr.ne[1] = kv.end - kv.start;
                kr.data = static_cast<char*>(k->data) + kv.start * k->nb[1];
                ggml_tensor vr = *v;
                vr.ne[1] = kv.end - kv.start;
                vr.data = static_cast<char*>(v->data) + kv.start * v->nb[1];
                ggml_tensor fa = *a->proto;
                fa.src[0] = &qr;
                fa.src[1] = kv.start == 0 && kv.end == keys ? k : &kr;
                fa.src[2] = kv.start == 0 && kv.end == keys ? v : &vr;
                fa.src[3] = &mr;
                fa.src[4] = dst->src[4];
                fa.data = static_cast<char*>(dst->data) + (w * a->count + r) * row_bytes;
                fa.buffer = dst->buffer;
                fa.view_src = nullptr;
                fa.view_offs = 0;
                ggml_cuda_flash_attn_ext(*context, &fa);
            }
        if (nviews > 1)
        {
            const std::int64_t row_floats = static_cast<std::int64_t>(row_bytes / sizeof(float));
            const view none{};
            pick_views<<<static_cast<unsigned>(a->count), 256, 0, context->stream()>>>(
                static_cast<const half*>(mask->data), static_cast<std::int64_t>(mask->nb[1] / sizeof(half)),
                static_cast<float*>(dst->data), row_floats, a->count, keys, a->bucket, a->band,
                nviews > 1 ? all[1] : none, nviews > 2 ? all[2] : none, nviews > 3 ? all[3] : none, nviews);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}
