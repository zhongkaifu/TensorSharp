// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.MLX
{
    /// <summary>
    /// ggml_gated_delta_net with a per-channel decay (KDA: g [B, T, Hv, Dk] holds a log decay for every key channel of a head,
    /// as GLM-5.3 Flash's and Raon-1 nano's recurrent layers emit it) on TensorSharp's Metal kernels, taking ggml's operands as
    /// they are: q unscaled, g as log decays, the outputs scaled by ggml's 1/sqrt(S). Per value head hv the state row j of a
    /// head (value channel j, [Dv, Dk]) decays by exp(g[i]) along its key channels i, then delta = (v - S k) beta, S += k delta,
    /// y = S q / sqrt(S): ggml-cpu's order of the four steps (ops.cpp ggml_compute_forward_gated_delta_net_one_chunk), with
    /// exp(g) by <c>metal::precise::exp</c> (an MLX kernel's bare exp is the fast one) as ggml-cpu's expf.
    /// </summary>
    internal static partial class MlxNative
    {
        // Inputs are addressed through auto pointers: MLX passes a small input (a decode row's betas) in the constant address
        // space. One simdgroup per (sequence * value head, value row), as the scalar-decay kernels: lane l keeps the key channels
        // [l * Dk / 32, (l + 1) * Dk / 32) of its state row in registers through every row of the call; T (the rows) is a
        // runtime scalar, so every decode row, verify window and short prompt reuses one compiled kernel. /*ROWS*/ is the
        // verify form's store of the state after each row into state_rows [T][NB][Dv][Dk] (NB = B * Hv).
        private const string KdaStepSource = @"
const uint n = thread_position_in_grid.z;
const uint b_idx = n / Hv;
const uint hv_idx = n % Hv;
const uint hk_idx = hv_idx % Hk;
constexpr int n_per_t = Dk / 32;
const uint dk0 = thread_position_in_threadgroup.x * n_per_t;
const uint dv_idx = thread_position_in_grid.y;
const int rows = T;
auto q_ = q + ((size_t)b_idx * rows * Hk + hk_idx) * Dk + dk0;
auto k_ = k + ((size_t)b_idx * rows * Hk + hk_idx) * Dk + dk0;
auto g_ = g + ((size_t)b_idx * rows * Hv + hv_idx) * Dk + dk0;
auto v_ = v + ((size_t)b_idx * rows * Hv + hv_idx) * Dv + dv_idx;
auto beta_ = beta + (size_t)b_idx * rows * Hv + hv_idx;
device float* y_ = y + ((size_t)b_idx * rows * Hv + hv_idx) * Dv + dv_idx;
const size_t at = ((size_t)n * Dv + dv_idx) * Dk + dk0;
const float scale = as_type<float>(ScaleBits);
float st[n_per_t];
_Pragma(""clang loop unroll(full)"")
for (int i = 0; i < n_per_t; ++i) st[i] = state_in[at + i];
for (int t = 0; t < rows; ++t) {
  float kv = 0.0f;
  _Pragma(""clang loop unroll(full)"")
  for (int i = 0; i < n_per_t; ++i) {
    st[i] *= metal::precise::exp(g_[i]);
    kv = fma(st[i], k_[i], kv);
  }
  kv = simd_sum(kv);
  const float delta = (v_[0] - kv) * beta_[0];
  float o = 0.0f;
  _Pragma(""clang loop unroll(full)"")
  for (int i = 0; i < n_per_t; ++i) {
    st[i] = fma(k_[i], delta, st[i]);
    o = fma(st[i], q_[i], o);
  }
  o = simd_sum(o);
  if (thread_index_in_simdgroup == 0) y_[0] = o * scale;
/*ROWS*/
  q_ += Hk * Dk;
  k_ += Hk * Dk;
  g_ += Hv * Dk;
  v_ += Hv * Dv;
  y_ += Hv * Dv;
  beta_ += Hv;
}
_Pragma(""clang loop unroll(full)"")
for (int i = 0; i < n_per_t; ++i) state_out[at + i] = st[i];
";

        private const string KdaRowStore = @"
  {
    device float* r = state_rows + (size_t)t * NB * Dv * Dk + at;
    _Pragma(""clang loop unroll(full)"")
    for (int i = 0; i < n_per_t; ++i) r[i] = st[i];
  }
";

        // A prompt chunk (no per-row states): MlxNative's blocked prefill layout (GatedDeltaBlockedSource, after omlx's
        // gated_delta_blocked_seq) with the per-channel decay: one threadgroup of 256 threads per (32 value rows, value head,
        // sequence), each thread a 16-wide slice of its row's state in registers, the rows' q, k, exp(g), v and beta staged in
        // threadgroup memory 16 rows at a time (exp(g) once per row and channel: 28.7 KiB of the 32 KiB limit), the dot products
        // reduced over a row's 8 threads by simd shuffles. Requires Dk == 128 and Dv % 32 == 0.
        private const string KdaBlockedSource = @"
constexpr int TB = 16;
constexpr int DB = 32;
const int tid = thread_position_in_threadgroup.x;
const int blk = threadgroup_position_in_grid.x;
const int hv  = threadgroup_position_in_grid.y;
const int b   = threadgroup_position_in_grid.z;
const int hk  = hv % Hk;
const int dv0 = blk * DB;
const int dv  = tid / 8;
const int seg = tid % 8;
const int d0  = seg * 16;
const int rows = T;
const float scale = as_type<float>(ScaleBits);

threadgroup float k_s[TB][Dk + 8];
threadgroup float q_s[TB][Dk + 8];
threadgroup float e_s[TB][Dk + 8];
threadgroup float v_s[TB][DB + 8];
threadgroup float b_s[TB];

auto k_base = k + ((size_t)b * rows * Hk + hk) * Dk;
auto q_base = q + ((size_t)b * rows * Hk + hk) * Dk;
auto g_base = g + ((size_t)b * rows * Hv + hv) * Dk;
auto v_base = v + ((size_t)b * rows * Hv + hv) * Dv + dv0;
const size_t krow = (size_t)Hk * Dk;
const size_t grow = (size_t)Hv * Dk;

float4 st[4];
{
    const device float4* S_in = (const device float4*)(state_in + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0);
    _Pragma(""clang loop unroll(full)"")
    for (int i = 0; i < 4; ++i) st[i] = S_in[i];
}
device float* y_base = y + ((size_t)b * rows * Hv + hv) * Dv + dv0;

for (int t0 = 0; t0 < rows; t0 += TB) {
    const int tt = min(TB, rows - t0);
    for (int p = tid; p < tt * Dk; p += 256) {
        const int r = p / Dk, d = p % Dk;
        k_s[r][d] = k_base[(size_t)(t0 + r) * krow + d];
        q_s[r][d] = q_base[(size_t)(t0 + r) * krow + d];
        e_s[r][d] = metal::precise::exp(g_base[(size_t)(t0 + r) * grow + d]);
    }
    for (int p = tid; p < tt * DB; p += 256) {
        const int r = p / DB, d = p % DB;
        v_s[r][d] = v_base[(size_t)(t0 + r) * Hv * Dv + d];
    }
    for (int p = tid; p < tt; p += 256) b_s[p] = beta[((size_t)b * rows + t0 + p) * Hv + hv];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < tt; ++t) {
        const float bt = b_s[t];
        const threadgroup float4* k4 = (const threadgroup float4*)&k_s[t][d0];
        const threadgroup float4* q4 = (const threadgroup float4*)&q_s[t][d0];
        const threadgroup float4* e4 = (const threadgroup float4*)&e_s[t][d0];
        float4 kf[4];
        float4 p4 = 0.0f;
        _Pragma(""clang loop unroll(full)"")
        for (int i = 0; i < 4; ++i) {
            kf[i] = k4[i];
            st[i] *= e4[i];
            p4 = fma(st[i], kf[i], p4);
        }
        float part = p4.x + p4.y + p4.z + p4.w;
        part += simd_shuffle_down(part, 4);
        part += simd_shuffle_down(part, 2);
        part += simd_shuffle_down(part, 1);
        const float kv = simd_shuffle(part, (tid % 32) / 8 * 8);
        const float delta = (v_s[t][dv] - kv) * bt;

        float4 o4 = 0.0f;
        _Pragma(""clang loop unroll(full)"")
        for (int i = 0; i < 4; ++i) {
            st[i] = fma(kf[i], delta, st[i]);
            o4 = fma(st[i], q4[i], o4);
        }
        float out = o4.x + o4.y + o4.z + o4.w;
        out += simd_shuffle_down(out, 4);
        out += simd_shuffle_down(out, 2);
        out += simd_shuffle_down(out, 1);
        if (seg == 0) y_base[(size_t)(t0 + t) * Hv * Dv + dv] = out * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

{
    device float4* S_out = (device float4*)(state_out + (((size_t)b * Hv + hv) * Dv + dv0 + dv) * Dk + d0);
    _Pragma(""clang loop unroll(full)"")
    for (int i = 0; i < 4; ++i) S_out[i] = st[i];
}
";

        private static MlxFastMetalKernel kdaStepKernel, kdaRowsKernel, kdaBlockedKernel;

        /// <summary>Whether <see cref="GatedDeltaKda"/> runs a prompt chunk of <paramref name="rows"/> rows on the blocked kernel.</summary>
        internal static bool KdaTakesBlockedKernel(int rows, int dk, int dv, bool keepRows) => !keepRows && rows > 1 && dk == 128 && dv % 32 == 0;

        /// <summary>
        /// ggml_gated_delta_net with a per-channel decay over <paramref name="rows"/> rows of <paramref name="batch"/> sequences:
        /// q, k [batch, rows, Hk, Dk] (unscaled), v [batch, rows, Hv, Dv], g [batch, rows, Hv, Dk] (log decays), beta
        /// [batch, rows, Hv], state [batch, Hv, Dv, Dk] (contiguous; value head hv reads key head hv % Hk). Returns y
        /// [batch, rows, Hv, Dv] (scaled by 1/sqrt(Dv), ggml's), the state after the last row, and with
        /// <paramref name="keepRows"/> the state after every row [rows, batch, Hv, Dv, Dk] (else default). Requires Dk == Dv,
        /// Dk % 32 == 0 and Hv % Hk == 0.
        /// </summary>
        internal static (MlxArray Y, MlxArray State, MlxArray Rows) GatedDeltaKda(MlxArray q, MlxArray k, MlxArray v, MlxArray g,
            MlxArray beta, MlxArray state, int batch, int rows, int hk, int hv, int dk, int dv, bool keepRows)
        {
            if (!q.IsValid || !k.IsValid || !v.IsValid || !g.IsValid || !beta.IsValid || !state.IsValid)
                throw new ArgumentException("GatedDeltaKda requires valid input arrays.");
            if (batch <= 0 || rows <= 0 || hk <= 0 || hv % hk != 0 || dk != dv || dk % 32 != 0)
                throw new ArgumentOutOfRangeException(nameof(rows), "GatedDeltaKda requires Dk == Dv, Dk % 32 == 0 and Hv % Hk == 0.");
            bool blocked = KdaTakesBlockedKernel(rows, dk, dv, keepRows);
            MlxFastMetalKernel kernel = blocked
                ? GraphKernel(ref kdaBlockedKernel, "tensorsharp_graph_kda_blocked", new[] { "q", "k", "v", "g", "beta", "state_in", "T" },
                    new[] { "y", "state_out" }, KdaBlockedSource)
                : keepRows
                    ? GraphKernel(ref kdaRowsKernel, "tensorsharp_graph_kda_rows", new[] { "q", "k", "v", "g", "beta", "state_in", "T" },
                        new[] { "y", "state_out", "state_rows" }, KdaStepSource.Replace("/*ROWS*/", KdaRowStore, StringComparison.Ordinal))
                    : GraphKernel(ref kdaStepKernel, "tensorsharp_graph_kda_step", new[] { "q", "k", "v", "g", "beta", "state_in", "T" },
                        new[] { "y", "state_out" }, KdaStepSource.Replace("/*ROWS*/", string.Empty, StringComparison.Ordinal));
            return MlxWorker.Shared.Invoke(() =>
            {
                MlxFastMetalKernelConfig config = mlx_fast_metal_kernel_config_new();
                MlxVectorArray ins = default, outs = default;
                MlxArray length = default;
                try
                {
                    AddTemplateInt(config, "Dk", dk);
                    AddTemplateInt(config, "Dv", dv);
                    AddTemplateInt(config, "Hk", hk);
                    AddTemplateInt(config, "Hv", hv);
                    AddTemplateInt(config, "ScaleBits", BitConverter.SingleToInt32Bits(1f / MathF.Sqrt(dv)));
                    if (keepRows) AddTemplateInt(config, "NB", batch * hv);
                    int[] yShape = { batch, rows, hv, dv }, sShape = { batch, hv, dv, dk }, rShape = { rows, batch, hv, dv, dk };
                    Check(mlx_fast_metal_kernel_config_add_output_arg(config, yShape, (nuint)yShape.Length, ToMlxDtype(DType.Float32)), "configuring the KDA output");
                    Check(mlx_fast_metal_kernel_config_add_output_arg(config, sShape, (nuint)sShape.Length, ToMlxDtype(DType.Float32)), "configuring the KDA state");
                    if (keepRows)
                        Check(mlx_fast_metal_kernel_config_add_output_arg(config, rShape, (nuint)rShape.Length, ToMlxDtype(DType.Float32)), "configuring the KDA row states");
                    if (blocked)
                    {
                        Check(mlx_fast_metal_kernel_config_set_grid(config, 256 * (dv / 32), hv, batch), "configuring the blocked KDA grid");
                        Check(mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1), "configuring the blocked KDA threadgroup");
                    }
                    else
                    {
                        Check(mlx_fast_metal_kernel_config_set_grid(config, 32, dv, batch * hv), "configuring the KDA grid");
                        Check(mlx_fast_metal_kernel_config_set_thread_group(config, 32, Math.Min(dv, 4), 1), "configuring the KDA threadgroup");
                    }
                    length = mlx_array_new_int(rows);
                    ins = CreateVectorArray(q, k, v, g, beta, state, length);
                    outs = mlx_vector_array_new();
                    Check(mlx_fast_metal_kernel_apply(ref outs, kernel, ins, config, DefaultStream()), "running the KDA kernel");
                    Check(mlx_vector_array_get(out MlxArray yOut, outs, 0), "reading the KDA output");
                    Check(mlx_vector_array_get(out MlxArray sOut, outs, 1), "reading the KDA state");
                    MlxArray rOut = default;
                    if (keepRows) Check(mlx_vector_array_get(out rOut, outs, 2), "reading the KDA row states");
                    return (yOut, sOut, rOut);
                }
                finally
                {
                    FreeArray(length);
                    if (ins.IsValid) _ = mlx_vector_array_free(ins);
                    if (outs.IsValid) _ = mlx_vector_array_free(outs);
                    if (config.IsValid) _ = mlx_fast_metal_kernel_config_free(config);
                }
            });
        }
    }
}
