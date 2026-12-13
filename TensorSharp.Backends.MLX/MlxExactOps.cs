// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.MLX;

/// <summary>F32 arithmetic for small projections where TF32 rounding affects normalization.</summary>
public static class MlxExactOps
{
    public static bool TryMatmul(Tensor result, Tensor input, Tensor weight)
    {
        if (result?.Storage is not MlxStorage rs || input?.Storage is not MlxStorage xs || weight?.Storage is not MlxStorage ws ||
            result.ElementType != DType.Float32 || input.ElementType != DType.Float32 || weight.ElementType != DType.Float32 ||
            result.DimensionCount != 2 || input.DimensionCount != 2 || weight.DimensionCount != 2 ||
            !result.IsContiguous() || !input.IsContiguous() || !weight.IsContiguous() ||
            result.StorageOffset != 0 || result.Storage.ElementCount != result.ElementCount() ||
            result.Sizes[0] != input.Sizes[0] || result.Sizes[1] != weight.Sizes[1] || input.Sizes[1] != weight.Sizes[0] ||
            !ReferenceEquals(rs.AllocatorImpl, xs.AllocatorImpl) || !ReferenceEquals(rs.AllocatorImpl, ws.AllocatorImpl)) return false;
        return MlxWorker.Shared.Invoke(() =>
        {
            MlxNative.MlxArray x = default, w = default, y = default;
            try
            {
                x = xs.CreateArrayView(input); w = ws.CreateArrayView(weight);
                y = MlxNative.ExactFloatMatmul(x, w, checked((int)input.Sizes[0]), checked((int)input.Sizes[1]), checked((int)weight.Sizes[1]));
                rs.ReplaceDeviceArray(y); y = default; return true;
            }
            finally { MlxNative.FreeArray(x); MlxNative.FreeArray(w); MlxNative.FreeArray(y); }
        });
    }

    /// <summary>
    /// rows [n, k] times weight [m, k] transposed into result [n, m] (F32 MLX tensors, any strides), every operand kept F32 where
    /// MLX's F32 GEMM rounds them to TF32 (M5's NAX path, <see cref="MlxQuantizedOps.F32GemmRoundsOperands"/>): the three-GEMM
    /// split of MlxNative.ExactTf32Matmul. False where the GEMM does not round (its own product is then exact) or the operands
    /// do not fit.
    /// </summary>
    /// <summary>
    /// rows [n, k] times weight [m, k] transposed into result [n, m] (F32 MLX tensors) with the rows rounded to their nearest TF32
    /// values first where MLX's F32 GEMM truncates its operands (<see cref="MlxQuantizedOps.F32GemmRoundsOperands"/>): the
    /// truncation's bias toward zero gone from that operand, at one pass over it. False where the GEMM does not truncate.
    /// </summary>
    public static bool TryMatmulTransposedNearestTf32(Tensor result, Tensor rows, Tensor weight)
    {
        if (result?.Storage is not MlxStorage rs || rows?.Storage is not MlxStorage xs || weight?.Storage is not MlxStorage ws ||
            result.ElementType != DType.Float32 || rows.ElementType != DType.Float32 || weight.ElementType != DType.Float32 ||
            result.DimensionCount != 2 || rows.DimensionCount != 2 || weight.DimensionCount != 2 ||
            !result.IsContiguous() || result.StorageOffset != 0 || result.Storage.ElementCount != result.ElementCount() ||
            result.Sizes[0] != rows.Sizes[0] || result.Sizes[1] != weight.Sizes[0] || rows.Sizes[1] != weight.Sizes[1] ||
            rows.Sizes[0] == 0 || !MlxNative.F32GemmRoundsOperands ||
            !ReferenceEquals(rs.AllocatorImpl, xs.AllocatorImpl) || !ReferenceEquals(rs.AllocatorImpl, ws.AllocatorImpl)) return false;
        return MlxWorker.Shared.Invoke(() =>
        {
            MlxNative.MlxArray x = default, w = default, y = default;
            try
            {
                x = xs.CreateArrayView(rows); w = ws.CreateArrayView(weight);
                y = MlxNative.NearestTf32MatmulTransposed(x, w, checked((int)rows.Sizes[0]), checked((int)rows.Sizes[1]));
                rs.ReplaceDeviceArray(y); y = default; return true;
            }
            finally { MlxNative.FreeArray(x); MlxNative.FreeArray(w); MlxNative.FreeArray(y); }
        });
    }

    public static bool TryMatmulTransposedKeepingF32(Tensor result, Tensor rows, Tensor weight)
    {
        if (result?.Storage is not MlxStorage rs || rows?.Storage is not MlxStorage xs || weight?.Storage is not MlxStorage ws ||
            result.ElementType != DType.Float32 || rows.ElementType != DType.Float32 || weight.ElementType != DType.Float32 ||
            result.DimensionCount != 2 || rows.DimensionCount != 2 || weight.DimensionCount != 2 ||
            !result.IsContiguous() || result.StorageOffset != 0 || result.Storage.ElementCount != result.ElementCount() ||
            result.Sizes[0] != rows.Sizes[0] || result.Sizes[1] != weight.Sizes[0] || rows.Sizes[1] != weight.Sizes[1] ||
            rows.Sizes[0] == 0 || !MlxNative.F32GemmRoundsOperands ||
            !ReferenceEquals(rs.AllocatorImpl, xs.AllocatorImpl) || !ReferenceEquals(rs.AllocatorImpl, ws.AllocatorImpl)) return false;
        return MlxWorker.Shared.Invoke(() =>
        {
            MlxNative.MlxArray x = default, w = default, y = default;
            try
            {
                x = xs.CreateArrayView(rows); w = ws.CreateArrayView(weight);
                y = MlxNative.ExactTf32MatmulTransposed(x, w, checked((int)rows.Sizes[0]), checked((int)rows.Sizes[1]),
                    checked((int)weight.Sizes[0]));
                rs.ReplaceDeviceArray(y); y = default; return true;
            }
            finally { MlxNative.FreeArray(x); MlxNative.FreeArray(w); MlxNative.FreeArray(y); }
        });
    }
}

internal static partial class MlxNative
{
    private static MlxFastMetalKernel exactFloatMatmulKernel;
    private static MlxFastMetalKernel tiledExactFloatMatmulKernel;
    internal static long TiledExactFloatMatmulCalls { get; private set; }
    internal static MlxArray ExactFloatMatmul(MlxArray input, MlxArray weight, int rows, int inner, int columns)
    {
        if (rows <= 0 || inner <= 0 || columns <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        bool tiled = rows >= 8 && inner >= 16 && columns >= 128
            && Environment.GetEnvironmentVariable("TS_MLX_TILED_EXACT_MATMUL") == "1";
        lock (fastKernelSync)
        {
            if (!exactFloatMatmulKernel.IsValid)
                exactFloatMatmulKernel = CreateFastMetalKernel("tensorsharp_exact_float_matmul", ["x", "w"], ["y"], """
                    const uint column = thread_position_in_grid.x;
                    const uint row = thread_position_in_grid.y;
                    const uint rows = x_shape[0], inner = x_shape[1], columns = w_shape[1];
                    if (row < rows && column < columns) {
                        float sum = 0.0f;
                        #pragma clang loop unroll(disable)
                        for (uint k = 0; k < inner; ++k) {
                            sum = fma(x[row * inner + k], w[k * columns + column], sum);
                        }
                        y[row * columns + column] = sum;
                    }
                    """, string.Empty);
            if (tiled && !tiledExactFloatMatmulKernel.IsValid)
                tiledExactFloatMatmulKernel = CreateFastMetalKernel("tensorsharp_tiled_exact_float_matmul", ["x", "w"], ["y"], """
                    // Reuse each key tile over 16 queries. Each output still performs the same increasing-k FMA chain.
                    threadgroup float a[16 * 16];
                    threadgroup float b[16 * 32];
                    const uint tid = thread_index_in_threadgroup;
                    const uint rows = x_shape[0], inner = x_shape[1], columns = w_shape[1];
                    const uint first_row = threadgroup_position_in_grid.y * 16;
                    const uint first_column = threadgroup_position_in_grid.x * 32;
                    const uint local_row = tid / 32, local_column = tid % 32;
                    const uint row = first_row + local_row, column = first_column + local_column;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    #pragma clang loop unroll(disable)
                    for (uint first_k = 0; first_k < inner; first_k += 16) {
                        const uint a_row = first_row + tid / 16, a_k = first_k + tid % 16;
                        a[tid] = a_row < rows && a_k < inner ? x[a_row * inner + a_k] : 0.0f;
                        const uint b_k = first_k + local_row;
                        b[tid] = b_k < inner && column < columns ? w[b_k * columns + column] : 0.0f;
                        b[tid + 256] = b_k + 8 < inner && column < columns ? w[(b_k + 8) * columns + column] : 0.0f;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const uint count = min(16u, inner - first_k);
                        #pragma clang loop unroll(disable)
                        for (uint k = 0; k < count; ++k) {
                            const float key = b[k * 32 + local_column];
                            sum0 = fma(a[local_row * 16 + k], key, sum0);
                            sum1 = fma(a[(local_row + 8) * 16 + k], key, sum1);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (column < columns) {
                        if (row < rows) y[row * columns + column] = sum0;
                        if (row + 8 < rows) y[(row + 8) * columns + column] = sum1;
                    }
                    """, string.Empty);
        }
        var config = mlx_fast_metal_kernel_config_new();
        MlxVectorArray inputs = default, outputs = default;
        try
        {
            // Score matrices grow with context. Use array dimensions to reuse the same Metal library at each width.
            int[] shape = [rows, columns];
            Check(mlx_fast_metal_kernel_config_add_output_arg(config, shape, (nuint)shape.Length, ToMlxDtype(DType.Float32)), "configuring exact F32 matmul output");
            Check(mlx_fast_metal_kernel_config_set_grid(config, tiled ? (columns + 31) / 32 * 256 : columns,
                tiled ? (rows + 15) / 16 : rows, 1), "configuring exact F32 matmul grid");
            Check(mlx_fast_metal_kernel_config_set_thread_group(config, tiled ? 256 : 32, tiled ? 1 : 4, 1), "configuring exact F32 matmul threadgroup");
            inputs = CreateVectorArray(input, weight); outputs = mlx_vector_array_new();
            Check(mlx_fast_metal_kernel_apply(ref outputs, tiled ? tiledExactFloatMatmulKernel : exactFloatMatmulKernel,
                inputs, config, DefaultStream()), "running exact F32 matmul");
            if (tiled) TiledExactFloatMatmulCalls++;
            Check(mlx_vector_array_get(out MlxArray result, outputs, 0), "reading exact F32 matmul output");
            return result;
        }
        finally
        {
            if (inputs.IsValid) _ = mlx_vector_array_free(inputs);
            if (outputs.IsValid) _ = mlx_vector_array_free(outputs);
            if (config.IsValid) _ = mlx_fast_metal_kernel_config_free(config);
        }
    }
}
