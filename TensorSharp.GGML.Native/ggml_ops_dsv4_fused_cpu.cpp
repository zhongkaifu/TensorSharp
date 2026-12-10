// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ---------------------------------------------------------------------------
// Scalar CPU implementations of TensorSharp's own graph ops (GraphOp.QuantRound,
// PoolMax1d and the ExactRows product: TSG_GRAPH_QUANT_ROUND, _POOL_MAX_1D,
// _ROWS_PRODUCT). These run when such a GGML_OP_CUSTOM node is scheduled onto
// the CPU backend (ggml_custom_op_t entry point), and serve as the semantics
// reference for the CUDA kernels in ggml_ops_dsv4_fused.cu.
// ---------------------------------------------------------------------------

#include "ggml_ops_dsv4_fused.h"
#include "dsv41_quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static void tsg_dsv41_cpu_quant(ggml_tensor * dst, const tsg_dsv4_fused_desc * d, int ith, int nth)
{
    const ggml_tensor * src = dst->src[0];
    const int block = d->i0 == 2 ? 16 : 32;
    GGML_ASSERT(d->i0 >= 0 && d->i0 <= 2);
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
    GGML_ASSERT(src->ne[0] % block == 0 && ggml_nelements(src) == ggml_nelements(dst));
    const float * input = (const float *) src->data;
    float * output = (float *) dst->data;
    const int64_t groups = ggml_nelements(src) / block;
    for (int64_t group = ith; group < groups; group += nth)
    {
        float values[32], amax = 0.0f;
        for (int lane = 0; lane < block; ++lane)
        {
            values[lane] = tsg_dsv41_bf16(input[group * block + lane]);
            amax = fmaxf(amax, fabsf(values[lane]));
        }
        const float scale = tsg_dsv41_quant_scale(amax, d->i0);
        for (int lane = 0; lane < block; ++lane)
            output[group * block + lane] = tsg_dsv41_quant_value(values[lane], scale, d->i0);
    }
}

static void tsg_graph_cpu_pool_max(ggml_tensor * dst, const tsg_dsv4_fused_desc * d, int ith, int nth)
{
    const ggml_tensor * src = dst->src[0], * pins = dst->src[1];
    const int64_t width = src->ne[0], blocks = dst->ne[0], rows = ggml_nrows(src);
    GGML_ASSERT(d->i0 > 0 && blocks == (width + d->i0 - 1) / d->i0 && ggml_nrows(dst) == rows);
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
    GGML_ASSERT(pins == nullptr || (pins->type == GGML_TYPE_I32 && ggml_is_contiguous(pins) && ggml_nelements(pins) >= rows));
    const float * x = (const float *) src->data;
    const int32_t * pin = pins != nullptr ? (const int32_t *) pins->data : nullptr;
    float * out = (float *) dst->data;
    for (int64_t index = ith; index < rows * blocks; index += nth)
    {
        const int64_t row = index / blocks, block = index % blocks;
        float best = -INFINITY;
        for (int64_t key = block * d->i0; key < std::min(width, (block + 1) * d->i0); ++key)
            best = fmaxf(best, x[row * width + key]);
        out[index] = pin != nullptr && pin[row] >= 0 && block == pin[row] / d->i0 ? INFINITY : best;
    }
}

// TSG_GRAPH_ROWS_PRODUCT's order on the host (the CUDA kernel's, bit for bit: fmaf in each lane, plain adds after).
static inline float tsg_rows_weight(const char * w, int type, int64_t k)
{
    if (type == GGML_TYPE_F32) return ((const float *) w)[k];
    if (type == GGML_TYPE_F16) return ggml_fp16_to_fp32(((const ggml_fp16_t *) w)[k]);
    uint32_t bits = uint32_t(((const uint16_t *) w)[k]) << 16;
    float v;
    std::memcpy(&v, &bits, sizeof v);
    return v;
}

static void tsg_graph_cpu_rows_product(ggml_tensor * dst, const tsg_dsv4_fused_desc * d, int ith, int nth)
{
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int64_t k = w->ne[0], n = w->ne[1], c = x->ne[1], part = d->i0;
    GGML_ASSERT(part > 0 && x->ne[0] == k && x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16);
    GGML_ASSERT(w->nb[0] == ggml_type_size(w->type) && ggml_is_contiguous(x) && ggml_is_contiguous(dst));
    const int64_t parts = tsg_rows_product_parts(k, part);
    GGML_ASSERT(ggml_nelements(dst) >= n * c * (parts > 1 ? parts + 1 : 1));
    const float * xs = (const float *) x->data;
    float * out = (float *) dst->data;
    for (int64_t index = ith; index < n * c; index += nth)
    {
        const int64_t o = index % n, col = index / n;
        const char * wr = (const char *) w->data + o * w->nb[1];
        const float * xc = xs + col * k;
        float total = 0.0f;
        for (int64_t p = 0; p < parts; ++p)
        {
            const int64_t begin = p * part, end = std::min(k, begin + part);
            float lane[32];
            for (int l = 0; l < 32; ++l)
            {
                float acc = 0.0f;
                for (int64_t i = begin + 2 * l; i < end; i += 64)
                {
                    acc = fmaf(tsg_rows_weight(wr, w->type, i), xc[i], acc);
                    if (i + 1 < end) acc = fmaf(tsg_rows_weight(wr, w->type, i + 1), xc[i + 1], acc);
                }
                lane[l] = acc;
            }
            for (int shift = 16; shift > 0; shift /= 2)
                for (int l = 0; l < shift; ++l) lane[l] = lane[l] + lane[l + shift];
            if (parts > 1) out[n * c * (p + 1) + index] = lane[0];
            total = p == 0 ? lane[0] : total + lane[0];
        }
        out[index] = total;
    }
}

void tsg_dsv4_fused_cpu(ggml_tensor * dst, int ith, int nth, void * userdata)
{
    const auto * d = (const tsg_dsv4_fused_desc *) userdata;
    GGML_ASSERT(d && d->magic == TSG_DSV4_FUSED_MAGIC);
    // Independent rows/groups: every ggml CPU worker takes a share.
    switch (d->kind)
    {
        case TSG_GRAPH_QUANT_ROUND:  tsg_dsv41_cpu_quant(dst, d, ith, nth); break;
        case TSG_GRAPH_POOL_MAX_1D:  tsg_graph_cpu_pool_max(dst, d, ith, nth); break;
        case TSG_GRAPH_ROWS_PRODUCT: tsg_graph_cpu_rows_product(dst, d, ith, nth); break;
        default: GGML_ABORT("tsg_dsv4_fused_cpu: unknown kind %d", d->kind);
    }
}
