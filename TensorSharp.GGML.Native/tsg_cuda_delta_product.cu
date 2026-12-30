// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// See tsg_delta_product.h. A block works on the 64 value rows of one head's state, or on some of them, which stay in its registers while the
// tokens go by; it makes their operands itself, a few tokens at a time, from the projections in the layer's memory: the causal convolution,
// the SiLU and the norms of the query and keys. So a prompt's 16,896 channels a token are read once and stored nowhere, where ggml's ops
// write and read them again for the convolution, the SiLU, a concatenation of rounds and a padding of the values each.
//
// Everything is F32. A step's rows, verify windows and their commit take a head a block, which also norms the output (delta_product); a
// prompt's rows split a head over blocks, so that more of the device's processors take part, and are normed behind (prompt_rows).
// (DwarfStar's gdp_scan_warp_kernel, MIT, keeps the state in registers in the same way, a value row a warp.)
#include "tsg_delta_product.h"

#include <cuda_runtime.h>

#ifdef TSG_GGML_USE_CUDA
#include "ggml_ops_dsv4_fused.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "tsg_cuda_ggml_common.cuh"
#include "tsg_cuda_device.cuh"

#include <algorithm>
#include <cstring>

namespace
{
    constexpr int K = static_cast<int>(tsg::kDeltaProductKeys), V = static_cast<int>(tsg::kDeltaProductValues), U = static_cast<int>(tsg::kDeltaProductUpdates);
    constexpr int kPast = static_cast<int>(tsg::kDeltaProductTaps) - 1;
    static_assert(kPast == 3);
    constexpr int kSequences = 64;       // of one launch
    constexpr float kReadScale = 0.08838834764831845f;   // 1 / sqrt(K)

    struct Sequence
    {
        float *window, *state, *saved, *history;   // tsg_delta_product_sequence's cells
        int first, rows, room, kept;               // its first row of the step, its rows, the rows of a saved plane, the rows a commit keeps
    };
    struct Layer
    {
        const float *q, *k, *v, *gate, *alpha, *beta;                 // the projections
        const float *taps, *dt, *a, *norm;
        float* out;
        int q_row, k_row, v_row, gate_row, alpha_row, beta_row;       // floats between two rows of them
        int heads;
        float out_eps, key_eps, decay_min;
    };
    struct Args
    {
        Layer layer;
        Sequence sequences[kSequences];
    };
    static_assert(sizeof(Args) <= 4096, "a kernel's parameters");

    __device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
    __device__ __forceinline__ void store4(float* p, float4 x) { *reinterpret_cast<float4*>(p) = x; }
    __device__ __forceinline__ float2 load2(const float* p) { return *reinterpret_cast<const float2*>(p); }
    __device__ __forceinline__ void store2(float* p, float2 x) { *reinterpret_cast<float2*>(p) = x; }
    __device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
    __device__ __forceinline__ float4 silu(float4 x) { return make_float4(silu(x.x), silu(x.y), silu(x.z), silu(x.w)); }
    __device__ __forceinline__ float squares(float4 x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; }
    __device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

    // The three elements of four channels' windows [3, channels], oldest first, and back.
    __device__ __forceinline__ void load_window(const float* p, float4 (&x)[kPast])
    {
        const float4 a = load4(p), b = load4(p + 4), c = load4(p + 8);
        x[0] = make_float4(a.x, a.w, b.z, c.y);
        x[1] = make_float4(a.y, b.x, b.w, c.z);
        x[2] = make_float4(a.z, b.y, c.x, c.w);
    }
    __device__ __forceinline__ void store_window(float* p, float4 x0, float4 x1, float4 x2)
    {
        store4(p, make_float4(x0.x, x1.x, x2.x, x0.y));
        store4(p + 4, make_float4(x1.y, x2.y, x0.z, x1.z));
        store4(p + 8, make_float4(x2.z, x0.w, x1.w, x2.w));
    }

    enum Mode
    {
        kStep,      // a row of each of several sequences: the window and state move on
        kWindow,    // a verify window's rows: the window and state stay, the operands go to the saved planes
        kCommit,    // a verify window's kept rows: the window and state move on, over the saved operands
    };

    // Of a head's state a lane holds pieces of `kHeld` value rows, `kLanes` lanes a row, every kLanes-th four of its columns each.
    constexpr int kHeld = 2, kLanes = 8, kPieces = K / 4 / kLanes, kWarpRows = 32 / kLanes * kHeld, kWarps = V / kWarpRows, kThreads = 32 * kWarps;
    constexpr int kColumns = K / 4 * (1 + U);   // fours of a token's query and keys
    static_assert(kThreads >= kColumns && kThreads >= U * V && 2 * 32 == V);

    template <int mode>
    __global__ void __launch_bounds__(kThreads) delta_product(const Args args)
    {
        // Tokens at a time: of more than one, a warp norms the outputs of one each.
        constexpr int kBatch = mode == kStep ? 1 : kWarps;
        // The operands of a batch: the query and the keys, normed; the values; the decay and the betas; then the state's products with the query.
        __shared__ float4 s_key[kBatch][1 + U][K / 4];
        __shared__ float s_value[kBatch][U][V], s_gate[kBatch][1 + U], s_read[kBatch][V];

        const Layer a = args.layer;
        const Sequence q = args.sequences[blockIdx.y];
        const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5, heads = a.heads;
        const int head = blockIdx.x, count = mode == kStep ? 1 : mode == kCommit ? q.kept : q.rows;
        const std::size_t channels = static_cast<std::size_t>(heads) * (K * (1 + U) + V * U);

        // This lane's piece of the state.
        const int row = warp * kWarpRows + lane / kLanes * kHeld;
        float* cells = q.state + static_cast<std::size_t>(head * V + row) * K + 4 * (lane % kLanes);
        float4 s[kHeld][kPieces];
#pragma unroll
        for (int r = 0; r < kHeld; r++)
#pragma unroll
            for (int i = 0; i < kPieces; i++) s[r][i] = load4(cells + r * K + 4 * kLanes * i);

        // The operands it makes: four channels of the query (part 0) or of an update's keys; a value of an update, from the last thread down.
        const bool keyed = thread < kColumns, valued = kThreads - 1 - thread < U * V;
        const int part = thread >> 5, value = kThreads - 1 - thread, update = value / V, value_row = value % V;
        const int key_of = head * K + 4 * lane, value_of = (update * heads + head) * V + value_row;
        const std::size_t key_channel = static_cast<std::size_t>(part * heads * K + key_of), value_channel = static_cast<std::size_t>((1 + U) * heads * K + value_of);
        const float *key_from = nullptr, *value_from = nullptr;
        int key_row = 0, value_step = 0;
        if constexpr (mode == kCommit)
        {
            key_from = q.saved + key_channel;
            value_from = q.saved + value_channel;
            key_row = value_step = static_cast<int>(channels);
        }
        else
        {
            key_row = part == 0 ? a.q_row : a.k_row;
            value_step = a.v_row;
            key_from = (part == 0 ? a.q : a.k + (part - 1) * heads * K) + key_of + static_cast<std::size_t>(q.first) * key_row;
            value_from = a.v + value_of + static_cast<std::size_t>(q.first) * value_step;
        }
        float4 x[kPast] = {}, taps[4] = {};       // the last inputs, oldest first
        float y[kPast] = {}, value_taps[4] = {};
        if constexpr (mode != kCommit)
        {
            if (keyed)
            {
                load_window(q.window + kPast * key_channel, x);
#pragma unroll
                for (int c = 0; c < 4; c++) taps[c] = load4(a.taps + 4 * (key_channel + c));
            }
            if (valued)
            {
#pragma unroll
                for (int e = 0; e < kPast; e++) y[e] = q.window[kPast * value_channel + e];
                const float4 w = load4(a.taps + 4 * value_channel);
                value_taps[0] = w.x;
                value_taps[1] = w.y;
                value_taps[2] = w.z;
                value_taps[3] = w.w;
            }
        }
        float *key_past = nullptr, *value_past = nullptr;   // a verify window's history [3 + rows, channels]
        if constexpr (mode == kWindow)
        {
            key_past = q.history + static_cast<std::size_t>(kPast + q.rows) * key_channel;
            value_past = q.history + static_cast<std::size_t>(kPast + q.rows) * value_channel;
#pragma unroll
            for (int e = 0; e < kPast; e++)
            {
                if (keyed)
                {
                    const int pitch = kPast + q.rows;
                    key_past[e] = x[e].x;
                    key_past[pitch + e] = x[e].y;
                    key_past[2 * pitch + e] = x[e].z;
                    key_past[3 * pitch + e] = x[e].w;
                }
                if (valued) value_past[e] = y[e];
            }
        }

        // What it reads of a batch of tokens, before the tokens ahead of them are through: their operands, and the gates of its outputs.
        float4 key_in[kBatch];
        float value_in[kBatch];
        const auto fetch = [&](int from) {
#pragma unroll
            for (int t = 0; t < kBatch; t++)
            {
                if (from + t >= count) break;
                if (keyed) key_in[t] = load4(key_from + static_cast<std::size_t>(from + t) * key_row);
                if (valued) value_in[t] = value_from[static_cast<std::size_t>(from + t) * value_step];
            }
        };
        // The outputs of a token are a warp's, two a lane.
        const int out_token = kBatch == 1 ? 0 : warp, out_value = 2 * lane;
        const bool outs = mode != kCommit && (kBatch > 1 || warp == 0);
        float2 z = make_float2(0.0f, 0.0f);
        const auto fetch_gate = [&](int from) {
            if (outs && from + out_token < count) z = load2(a.gate + static_cast<std::size_t>(q.first + from + out_token) * a.gate_row + head * V + out_value);
        };
        // The decay (0) or a beta (1 to 3) of a token, by the last warp.
        const bool gated = warp == kWarps - 1 && (lane >> 2) < kBatch;
        const auto gate = [&](int from) {
            const int t = lane >> 2, which = lane & 3;
            if (!gated || from + t >= count) return;
            const std::size_t at = static_cast<std::size_t>(from + t);
            float* logs = mode == kWindow || mode == kCommit ? q.saved + q.room * channels + at * heads + head : nullptr;
            float* betas = mode == kWindow || mode == kCommit ? q.saved + q.room * (channels + heads) + at * (U * heads) + (which - 1) * heads + head : nullptr;
            if (which == 0)
            {
                float g;
                if constexpr (mode == kCommit) g = *logs;
                else
                {
                    g = softplus(a.alpha[(q.first + at) * a.alpha_row + head] + a.dt[head]) * a.a[head];
                    if (a.decay_min < 0.0f) g = fminf(fmaxf(g, a.decay_min), 0.0f);
                }
                if constexpr (mode == kWindow) *logs = g;
                s_gate[t][0] = expf(g);
                return;
            }
            float b;
            if constexpr (mode == kCommit) b = *betas;
            else b = 1.0f / (1.0f + expf(-a.beta[(q.first + at) * a.beta_row + (which - 1) * heads + head]));
            if constexpr (mode == kWindow) *betas = b;
            s_gate[t][which] = b;
        };
        // Operands of the batch from what fetch read.
        const auto prepare = [&](int from) {
            gate(from);
#pragma unroll
            for (int t = 0; t < kBatch; t++)
            {
                if (from + t >= count) break;
                if (keyed)
                {
                    const float4 in = key_in[t];
                    float4 c = in;
                    if constexpr (mode != kCommit)
                    {
                        c.x = silu(taps[0].x * x[0].x + taps[0].y * x[1].x + taps[0].z * x[2].x + taps[0].w * in.x);
                        c.y = silu(taps[1].x * x[0].y + taps[1].y * x[1].y + taps[1].z * x[2].y + taps[1].w * in.y);
                        c.z = silu(taps[2].x * x[0].z + taps[2].y * x[1].z + taps[2].z * x[2].z + taps[2].w * in.z);
                        c.w = silu(taps[3].x * x[0].w + taps[3].y * x[1].w + taps[3].z * x[2].w + taps[3].w * in.w);
                        x[0] = x[1];
                        x[1] = x[2];
                        x[2] = in;
                    }
                    if constexpr (mode == kWindow)
                    {
                        store4(q.saved + (from + t) * channels + key_channel, c);
                        const int pitch = kPast + q.rows, e = kPast + from + t;
                        key_past[e] = in.x;
                        key_past[pitch + e] = in.y;
                        key_past[2 * pitch + e] = in.z;
                        key_past[3 * pitch + e] = in.w;
                    }
                    const float unit = rsqrtf(warp_reduce_sum<32>(squares(c)) + a.key_eps) * (part == 0 ? kReadScale : 1.0f);
                    s_key[t][part][lane] = make_float4(c.x * unit, c.y * unit, c.z * unit, c.w * unit);
                }
                if (valued)
                {
                    const float in = value_in[t];
                    float c = in;
                    if constexpr (mode != kCommit)
                    {
                        c = silu(value_taps[0] * y[0] + value_taps[1] * y[1] + value_taps[2] * y[2] + value_taps[3] * in);
                        y[0] = y[1];
                        y[1] = y[2];
                        y[2] = in;
                    }
                    if constexpr (mode == kWindow)
                    {
                        q.saved[(from + t) * channels + value_channel] = c;
                        value_past[kPast + from + t] = in;
                    }
                    s_value[t][update][value_row] = c;
                }
            }
        };
        // s k for this lane's rows, summed over the lanes of each: every lane of a row gets the same sum.
        const auto product = [&](const float4 (&k)[kPieces], float (&p)[kHeld]) {
#pragma unroll
            for (int r = 0; r < kHeld; r++)
            {
                float even = 0.0f, odd = 0.0f;
#pragma unroll
                for (int i = 0; i < kPieces; i++)
                {
                    even = fmaf(s[r][i].x, k[i].x, even);
                    odd = fmaf(s[r][i].y, k[i].y, odd);
                    even = fmaf(s[r][i].z, k[i].z, even);
                    odd = fmaf(s[r][i].w, k[i].w, odd);
                }
                p[r] = warp_reduce_sum<kLanes>(even + odd);
            }
        };
        const auto scan = [&](int from) {
            for (int t = 0; t < kBatch && from + t < count; t++)
            {
                const float g = s_gate[t][0];
#pragma unroll
                for (int r = 0; r < kHeld; r++)
#pragma unroll
                    for (int i = 0; i < kPieces; i++) s[r][i] = make_float4(s[r][i].x * g, s[r][i].y * g, s[r][i].z * g, s[r][i].w * g);
                float4 k[kPieces];
                float p[kHeld];
#pragma unroll
                for (int u = 0; u < U; u++)
                {
#pragma unroll
                    for (int i = 0; i < kPieces; i++) k[i] = s_key[t][1 + u][lane % kLanes + kLanes * i];
                    product(k, p);
#pragma unroll
                    for (int r = 0; r < kHeld; r++)
                    {
                        const float d = (s_value[t][u][row + r] - p[r]) * s_gate[t][1 + u];
#pragma unroll
                        for (int i = 0; i < kPieces; i++)
                            s[r][i] = make_float4(fmaf(k[i].x, d, s[r][i].x), fmaf(k[i].y, d, s[r][i].y), fmaf(k[i].z, d, s[r][i].z), fmaf(k[i].w, d, s[r][i].w));
                    }
                }
                if constexpr (mode != kCommit)
                {
#pragma unroll
                    for (int i = 0; i < kPieces; i++) k[i] = s_key[t][0][lane % kLanes + kLanes * i];
                    product(k, p);
                    if (lane % kLanes == 0)
#pragma unroll
                        for (int r = 0; r < kHeld; r++) s_read[t][row + r] = p[r];
                }
            }
        };
        const auto finish = [&](int from) {
            if (!outs || from + out_token >= count) return;
            float2 o = make_float2(s_read[out_token][out_value] * silu(z.x), s_read[out_token][out_value + 1] * silu(z.y));
            const float unit = rsqrtf(warp_reduce_sum<32>(o.x * o.x + o.y * o.y) * (1.0f / V) + a.out_eps);
            const float2 w = load2(a.norm + head * V + out_value);
            store2(a.out + static_cast<std::size_t>(q.first + from + out_token) * (heads * V) + head * V + out_value, make_float2(o.x * unit * w.x, o.y * unit * w.y));
        };

        fetch(0);
        fetch_gate(0);
        for (int from = 0; from < count; from += kBatch)
        {
            prepare(from);
            __syncthreads();
            if (from + kBatch < count) fetch(from + kBatch);
            scan(from);
            __syncthreads();
            finish(from);
            if (from + kBatch < count) fetch_gate(from + kBatch);
        }

        if constexpr (mode != kWindow)
#pragma unroll
            for (int r = 0; r < kHeld; r++)
#pragma unroll
                for (int i = 0; i < kPieces; i++) store4(cells + r * K + 4 * kLanes * i, s[r][i]);
        if constexpr (mode == kStep)
        {
            if (keyed) store_window(q.window + kPast * key_channel, x[0], x[1], x[2]);
            if (valued)
#pragma unroll
                for (int e = 0; e < kPast; e++) q.window[kPast * value_channel + e] = y[e];
        }
        if constexpr (mode == kCommit)
        {
            // The last three inputs up to the last kept row.
            const int pitch = kPast + q.rows;
            if (keyed)
            {
                const float* p = q.history + static_cast<std::size_t>(pitch) * key_channel + q.kept;
#pragma unroll
                for (int e = 0; e < kPast; e++) x[e] = make_float4(p[e], p[pitch + e], p[2 * pitch + e], p[3 * pitch + e]);
                store_window(q.window + kPast * key_channel, x[0], x[1], x[2]);
            }
            if (valued)
#pragma unroll
                for (int e = 0; e < kPast; e++) q.window[kPast * value_channel + e] = q.history[static_cast<std::size_t>(pitch) * value_channel + q.kept + e];
        }
    }

    // Sums of `n` values over groups of `width` lanes, each round of all of them together.
    template <int width, int n>
    __device__ __forceinline__ void sum_lanes(float (&x)[n])
    {
#pragma unroll
        for (int offset = width / 2; offset > 0; offset >>= 1)
        {
            float y[n];
#pragma unroll
            for (int i = 0; i < n; i++) y[i] = __shfl_xor_sync(0xffffffffu, x[i], offset);
#pragma unroll
            for (int i = 0; i < n; i++) x[i] += y[i];
        }
    }
    __device__ __forceinline__ float dot(float4 a, float4 b) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x))); }

    // A prompt's rows over `kRows` value rows of a head. The first warps hold the state, two rows a lane with 16 columns each, and walk the tokens;
    // four more make what they read, four tokens (a batch) at a time and ahead of them, so that no lane that holds the state waits for memory or for a
    // function: in phase p the walk takes batch p, and the makers write batch p - 1's outputs, take the inner products of batch p + 1's keys and make
    // batch p + 2's operands.
    //
    // A token's updates and its read are one pass over the state S, which its decay has multiplied, not four with a sum over the lanes in each:
    //   d1 = b1 (v1 - S k1)      d2 = b2 (v2 - S k2 - d1 k1.k2)      d3 = b3 (v3 - S k3 - d1 k1.k3 - d2 k2.k3)
    //   o = S q + d1 k1.q + d2 k2.q + d3 k3.q      S += d1 k1' + d2 k2' + d3 k3'
    // The decays multiply one factor of the state, which goes into the cells when it has become small.
    template <int kRows>
    __global__ void __launch_bounds__(32 * (kRows / 8 + 1 + U)) prompt_rows(const Args args)
    {
        constexpr int kWalk = kRows / 8, kBatch = 1 + U, kDots = U + U * (U - 1) / 2;
        static_assert(kWalk * 8 == kRows && kRows <= 32 && U == 3);
        __shared__ float4 s_key[3][kBatch][1 + U][K / 4];
        __shared__ float4 s_gate[3][kBatch], s_dot[2][kBatch][2], s_value[3][kBatch][kRows];   // decay and betas; k1.k2 k1.k3 k2.k3 - and k1.q k2.q k3.q -; v1 v2 v3 -
        __shared__ float s_read[2][kBatch][kRows];

        const Layer a = args.layer;
        const Sequence q = args.sequences[blockIdx.y];
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, heads = a.heads, count = q.rows, batches = (count + kBatch - 1) / kBatch;
        const int head = blockIdx.x / (V / kRows), first_value = blockIdx.x % (V / kRows) * kRows;
        if (warp < kWalk)
        {
            // A lane has every eighth four of a row's columns: eight lanes then read 32 neighbouring floats of a key at a time, each of a bank of
            // the shared memory of its own.
            const int row = warp * 8 + (lane >> 3) * 2, piece = lane & 7;
            float* cells = q.state + static_cast<std::size_t>(head * V + first_value + row) * K + 4 * piece;
            float4 s[2][4];
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int i = 0; i < 4; i++) s[r][i] = load4(cells + r * K + 32 * i);
            float scale = 1.0f;
            __syncthreads();
            __syncthreads();
            for (int p = 0; p < batches; p++)
            {
                const int b = p % 3;
                float4 k[1 + U][4], next[1 + U][4];
#pragma unroll
                for (int u = 0; u <= U; u++)
#pragma unroll
                    for (int i = 0; i < 4; i++) k[u][i] = s_key[b][0][u][piece + 8 * i];
#pragma unroll
                for (int t = 0; t < kBatch; t++)
                {
                    const float4 gate = s_gate[b][t], v0 = s_value[b][t][row], v1 = s_value[b][t][row + 1], of_k = s_dot[p & 1][t][0], of_q = s_dot[p & 1][t][1];
                    scale *= gate.x;
                    if (scale < 0x1p-8f)
                    {
#pragma unroll
                        for (int r = 0; r < 2; r++)
#pragma unroll
                            for (int i = 0; i < 4; i++) s[r][i] = make_float4(s[r][i].x * scale, s[r][i].y * scale, s[r][i].z * scale, s[r][i].w * scale);
                        scale = 1.0f;
                    }
                    float product[2 * (1 + U)];
#pragma unroll
                    for (int u = 0; u <= U; u++)
#pragma unroll
                        for (int r = 0; r < 2; r++)
                        {
                            float even = 0.0f, odd = 0.0f;
#pragma unroll
                            for (int i = 0; i < 4; i++)
                            {
                                even = fmaf(s[r][i].x, k[u][i].x, even);
                                odd = fmaf(s[r][i].y, k[u][i].y, odd);
                                even = fmaf(s[r][i].z, k[u][i].z, even);
                                odd = fmaf(s[r][i].w, k[u][i].w, odd);
                            }
                            product[2 * u + r] = even + odd;
                        }
                    if (t + 1 < kBatch)
#pragma unroll
                        for (int u = 0; u <= U; u++)
#pragma unroll
                            for (int i = 0; i < 4; i++) next[u][i] = s_key[b][t + 1 < kBatch ? t + 1 : t][u][piece + 8 * i];
                    sum_lanes<8>(product);
                    const float back = 1.0f / scale;
#pragma unroll
                    for (int r = 0; r < 2; r++)
                    {
                        const float4 v = r == 0 ? v0 : v1;
                        const float d1 = (v.x - scale * product[2 + r]) * gate.y;
                        const float d2 = (v.y - scale * product[4 + r] - d1 * of_k.x) * gate.z;
                        const float d3 = (v.z - scale * product[6 + r] - d1 * of_k.y - d2 * of_k.z) * gate.w;
                        if ((lane & 7) == 0) s_read[p & 1][t][row + r] = scale * product[r] + d1 * of_q.x + d2 * of_q.y + d3 * of_q.z;
                        const float e1 = d1 * back, e2 = d2 * back, e3 = d3 * back;
#pragma unroll
                        for (int i = 0; i < 4; i++)
                        {
                            s[r][i].x = fmaf(k[3][i].x, e3, fmaf(k[2][i].x, e2, fmaf(k[1][i].x, e1, s[r][i].x)));
                            s[r][i].y = fmaf(k[3][i].y, e3, fmaf(k[2][i].y, e2, fmaf(k[1][i].y, e1, s[r][i].y)));
                            s[r][i].z = fmaf(k[3][i].z, e3, fmaf(k[2][i].z, e2, fmaf(k[1][i].z, e1, s[r][i].z)));
                            s[r][i].w = fmaf(k[3][i].w, e3, fmaf(k[2][i].w, e2, fmaf(k[1][i].w, e1, s[r][i].w)));
                        }
                    }
#pragma unroll
                    for (int u = 0; u <= U; u++)
#pragma unroll
                        for (int i = 0; i < 4; i++) k[u][i] = next[u][i];
                }
                __syncthreads();
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; r++)
#pragma unroll
                for (int i = 0; i < 4; i++) store4(cells + r * K + 32 * i, make_float4(s[r][i].x * scale, s[r][i].y * scale, s[r][i].z * scale, s[r][i].w * scale));
            return;
        }

        // Maker 0 has the query, the gates of the outputs, the decays and the betas; maker u the keys and values of update u.
        const int part = warp - kWalk, update = part > 0 ? part - 1 : 0;
        const bool valued = part > 0 && lane < kRows, outs = part == 0 && lane < kRows;
        const std::size_t key_channel = static_cast<std::size_t>((part * heads + head) * K + 4 * lane);
        const std::size_t value_channel = static_cast<std::size_t>((1 + U) * heads * K + (update * heads + head) * V + first_value + (lane < kRows ? lane : 0));
        const int key_row = part == 0 ? a.q_row : a.k_row, value_row = part == 0 ? a.gate_row : a.v_row;
        const float* const key_from = (part == 0 ? a.q + key_channel : a.k + (key_channel - static_cast<std::size_t>(heads) * K)) + static_cast<std::size_t>(q.first) * key_row;
        const float* const value_from = (part == 0 ? a.gate + head * V + first_value + (lane < kRows ? lane : 0) : a.v + (value_channel - static_cast<std::size_t>(1 + U) * heads * K))
            + static_cast<std::size_t>(q.first) * value_row;
        float4 x[kPast], taps[4];
        load_window(q.window + kPast * key_channel, x);
#pragma unroll
        for (int c = 0; c < 4; c++) taps[c] = load4(a.taps + 4 * (key_channel + c));
        const float3 y_from = *reinterpret_cast<const float3*>(q.window + kPast * value_channel);
        float y[kPast] = { y_from.x, y_from.y, y_from.z };
        const float4 value_taps = load4(a.taps + 4 * value_channel);

        // What it read of the batch it makes, and what it reads of the next one meanwhile.
        float4 key_in[kBatch], key_next[kBatch];
        float value_in[kBatch], value_next[kBatch], z[kBatch], gate_in = 0.0f, gate_next = 0.0f;
        const int gate_token = lane >> 2, gate_of = lane & 3;
        const bool gated = part == 0 && gate_token < kBatch;
        // Rows behind the prompt's last are the last again: their decay is one and their betas are nothing, so they leave the state alone.
        const auto fetch = [&](int batch) {
#pragma unroll
            for (int t = 0; t < kBatch; t++)
            {
                const std::size_t r = static_cast<std::size_t>(min(batch * kBatch + t, count - 1));
                key_next[t] = load4(key_from + r * key_row);
                if (part > 0) value_next[t] = value_from[r * value_row];
            }
            if (gated)
            {
                const std::size_t r = static_cast<std::size_t>(q.first + min(batch * kBatch + gate_token, count - 1));
                gate_next = gate_of == 0 ? a.alpha[r * a.alpha_row + head] : a.beta[r * a.beta_row + (gate_of - 1) * heads + head];
            }
        };
        const float decay_from = a.dt[head], decay_by = a.a[head];
        fetch(0);
#pragma unroll
        for (int t = 0; t < kBatch; t++)
        {
            key_in[t] = key_next[t];
            value_in[t] = value_next[t];
        }
        gate_in = gate_next;
        for (int p = -2; p <= batches; p++)
        {
            if (p + 3 < batches) fetch(p + 3);
            if (part == 0 && p >= 1)
#pragma unroll
                for (int t = 0; t < kBatch; t++)
                {
                    const int r = (p - 1) * kBatch + t;
                    if (outs && r < count) a.out[static_cast<std::size_t>(q.first + r) * (heads * V) + head * V + first_value + lane] = s_read[(p - 1) & 1][t][lane] * silu(z[t]);
                }
            if (part == 0 && p >= 0 && p < batches)
#pragma unroll
                for (int t = 0; t < kBatch; t++) z[t] = value_from[static_cast<std::size_t>(min(p * kBatch + t, count - 1)) * value_row];
            if (p + 1 >= 0 && p + 1 < batches)
            {
                // Maker t of the batch's token t.
                const float4(*const c)[K / 4] = s_key[(p + 1) % 3][part];
                const float4 of_q = c[0][lane], of_1 = c[1][lane], of_2 = c[2][lane], of_3 = c[3][lane];
                float sums[kDots] = { dot(of_1, of_2), dot(of_1, of_3), dot(of_2, of_3), dot(of_1, of_q), dot(of_2, of_q), dot(of_3, of_q) };
                sum_lanes<32>(sums);
                if (lane == 0)
                {
                    s_dot[(p + 1) & 1][part][0] = make_float4(sums[0], sums[1], sums[2], 0.0f);
                    s_dot[(p + 1) & 1][part][1] = make_float4(sums[3], sums[4], sums[5], 0.0f);
                }
            }
            if (p + 2 < batches)
            {
                const int b = (p + 2) % 3;
                float4 c[kBatch];
                float square[kBatch];
#pragma unroll
                for (int t = 0; t < kBatch; t++)
                {
                    const float4 in = key_in[t];
                    c[t].x = silu(taps[0].x * x[0].x + taps[0].y * x[1].x + taps[0].z * x[2].x + taps[0].w * in.x);
                    c[t].y = silu(taps[1].x * x[0].y + taps[1].y * x[1].y + taps[1].z * x[2].y + taps[1].w * in.y);
                    c[t].z = silu(taps[2].x * x[0].z + taps[2].y * x[1].z + taps[2].z * x[2].z + taps[2].w * in.z);
                    c[t].w = silu(taps[3].x * x[0].w + taps[3].y * x[1].w + taps[3].z * x[2].w + taps[3].w * in.w);
                    square[t] = squares(c[t]);
                    x[0] = x[1];
                    x[1] = x[2];
                    x[2] = in;
                }
                sum_lanes<32>(square);
#pragma unroll
                for (int t = 0; t < kBatch; t++)
                {
                    const float unit = rsqrtf(square[t] + a.key_eps) * (part == 0 ? kReadScale : 1.0f);
                    s_key[b][t][part][lane] = make_float4(c[t].x * unit, c[t].y * unit, c[t].z * unit, c[t].w * unit);
                }
                if (part > 0)
#pragma unroll
                    for (int t = 0; t < kBatch; t++)
                    {
                        const float in = value_in[t], v = silu(value_taps.x * y[0] + value_taps.y * y[1] + value_taps.z * y[2] + value_taps.w * in);
                        y[0] = y[1];
                        y[1] = y[2];
                        y[2] = in;
                        if (valued) reinterpret_cast<float*>(&s_value[b][t][lane])[update] = v;
                    }
                if (gated)
                {
                    const bool live = (p + 2) * kBatch + gate_token < count;
                    float g;
                    if (gate_of == 0)
                    {
                        g = softplus(gate_in + decay_from) * decay_by;
                        if (a.decay_min < 0.0f) g = fminf(fmaxf(g, a.decay_min), 0.0f);
                        g = live ? expf(g) : 1.0f;
                    }
                    else g = live ? 1.0f / (1.0f + expf(-gate_in)) : 0.0f;
                    reinterpret_cast<float*>(&s_gate[b][gate_token])[gate_of] = g;
                }
            }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < kBatch; t++)
            {
                key_in[t] = key_next[t];
                value_in[t] = value_next[t];
            }
            gate_in = gate_next;
        }
    }

    // The outputs of a prompt's rows, normed in place: 64 values of a head by half a warp.
    __global__ void __launch_bounds__(128) prompt_norm(float* out, const float* weight, int heads, int rows, float eps)
    {
        constexpr int lanes = V / 4;
        const std::size_t at = static_cast<std::size_t>(blockIdx.x) * (blockDim.x / lanes) + threadIdx.x / lanes;   // of the heads of all rows
        const bool live = at < static_cast<std::size_t>(heads) * rows;
        float* p = out + (live ? at : 0) * V + 4 * (threadIdx.x % lanes);
        const float4 x = load4(p), w = load4(weight + (live ? at % heads : 0) * V + 4 * (threadIdx.x % lanes));
        const float unit = rsqrtf(warp_reduce_sum<lanes>(squares(x)) * (1.0f / V) + eps);
        if (live) store4(p, make_float4(x.x * unit * w.x, x.y * unit * w.y, x.z * unit * w.z, x.w * unit * w.w));
    }

    // The convolution's window behind a prompt's rows: their last three inputs, or the old window's where there are fewer.
    __global__ void __launch_bounds__(256) prompt_window(const Args args)
    {
        const Layer a = args.layer;
        const Sequence q = args.sequences[blockIdx.y];
        const int heads = a.heads, keys = heads * K, values = heads * V, column = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
        if (column >= (1 + U) * keys + U * values) return;
        const float* from;
        int step;
        if (column < keys)
        {
            from = a.q + column;
            step = a.q_row;
        }
        else if (column < (1 + U) * keys)
        {
            from = a.k + (column - keys);
            step = a.k_row;
        }
        else
        {
            from = a.v + (column - (1 + U) * keys);
            step = a.v_row;
        }
        float* window = q.window + static_cast<std::size_t>(kPast) * column;
        float4 x[kPast], old[kPast];
        load_window(window, old);
#pragma unroll
        for (int e = 0; e < kPast; e++)
        {
            const int at = q.rows - kPast + e;
            x[e] = at >= 0 ? load4(from + static_cast<std::size_t>(q.first + at) * step) : old[e + q.rows < kPast ? e + q.rows : kPast - 1];
        }
        store_window(window, x[0], x[1], x[2]);
    }

    template <int mode>
    void launch(const Args& args, int sequences, cudaStream_t stream)
    {
        delta_product<mode><<<dim3(args.layer.heads, sequences), kThreads, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace tsg
{
void cuda_delta_product_run(ggml_tensor* node, ggml_backend* backend)
{
    auto* context = static_cast<ggml_backend_cuda_context*>(backend->context);
    CUDA_CHECK(tsg_cuda_set_device(context->device));
    const cudaStream_t stream = context->stream(context->device, 0);
    ggml_custom_op_params params;
    std::memcpy(&params, node->op_params, sizeof(params));
    const auto* desc = static_cast<const tsg_dsv4_fused_desc*>(params.userdata);
    GGML_ASSERT(desc != nullptr && desc->object != nullptr && (desc->kind == TSG_DELTA_PRODUCT || desc->kind == TSG_DELTA_PRODUCT_COMMIT));
    const tsg_delta_product& step = *static_cast<const tsg_delta_product*>(desc->object);
    const bool commit = desc->kind == TSG_DELTA_PRODUCT_COMMIT;

    Args args{};
    Layer& a = args.layer;
    a.heads = step.heads;
    a.out_eps = desc->f0;
    a.key_eps = desc->f1;
    a.decay_min = step.decay_min;
    if (!commit)
    {
        const auto rows = [&](int i, const float*& p, int& floats) {
            p = static_cast<const float*>(node->src[i]->data);
            floats = static_cast<int>(node->src[i]->nb[1] / sizeof(float));
        };
        rows(0, a.q, a.q_row);
        rows(1, a.k, a.k_row);
        rows(2, a.v, a.v_row);
        rows(3, a.gate, a.gate_row);
        rows(4, a.alpha, a.alpha_row);
        rows(5, a.beta, a.beta_row);
        a.taps = static_cast<const float*>(node->src[6]->data);
        a.dt = static_cast<const float*>(node->src[7]->data);
        a.a = static_cast<const float*>(node->src[8]->data);
        a.norm = static_cast<const float*>(node->src[9]->data);
        a.out = static_cast<float*>(node->data);
    }
    const auto cells = [](const tsg_delta_product_cells& c) {
        return c.leaf != nullptr ? reinterpret_cast<float*>(static_cast<char*>(c.leaf->data) + c.offset) : nullptr;
    };
    std::vector<Sequence> singles, windows, prompts;
    int first = 0;
    for (const tsg_delta_product_sequence& q : step.sequences)
    {
        (commit || q.is_window() ? windows : q.rows == 1 ? singles : prompts)
            .push_back({ cells(q.window), cells(q.state), cells(q.saved), cells(q.history), first, q.rows, q.saved_rows, q.kept });
        first += q.rows;
    }
    // The sequences of each kind, `kSequences` a launch.
    const auto launches = [&](const std::vector<Sequence>& all, const auto& run) {
        for (std::size_t at = 0; at < all.size(); at += kSequences)
        {
            const std::size_t n = std::min<std::size_t>(kSequences, all.size() - at);
            std::copy_n(all.begin() + static_cast<std::ptrdiff_t>(at), n, args.sequences);
            run(static_cast<int>(n));
        }
    };
    launches(singles, [&](int n) { launch<kStep>(args, n, stream); });
    launches(windows, [&](int n) {
        if (commit) launch<kCommit>(args, n, stream);
        else launch<kWindow>(args, n, stream);
    });
    launches(prompts, [&](int n) {
        int processors = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, tsg_cuda_ordinal(context->device)));
        // A head's state in halves, or in quarters where the device has a processor for each.
        const auto rows_of = [&](auto part) {
            constexpr int kRows = decltype(part)::value;
            prompt_rows<kRows><<<dim3(a.heads * (V / kRows), n), 32 * (kRows / 8 + 1 + U), 0, stream>>>(args);
        };
        if (processors >= 4 * a.heads * n) rows_of(std::integral_constant<int, V / 4>{});
        else rows_of(std::integral_constant<int, V / 2>{});
        CUDA_CHECK(cudaGetLastError());
        prompt_window<<<dim3((a.heads * (K * (1 + U) + V * U) / 4 + 255) / 256, n), 256, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    });
    for (const Sequence& q : prompts)
    {
        const std::int64_t groups = static_cast<std::int64_t>(a.heads) * q.rows, each = 128 / (V / 4);
        prompt_norm<<<static_cast<unsigned>((groups + each - 1) / each), 128, 0, stream>>>(a.out + static_cast<std::size_t>(q.first) * a.heads * V, a.norm, a.heads, q.rows,
                                                                                           a.out_eps);
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace tsg
#endif
