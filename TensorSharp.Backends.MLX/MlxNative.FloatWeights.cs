// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TensorSharp.Runtime;

namespace TensorSharp.MLX
{
    /// <summary>
    /// Products with unquantized F32, F16 and BF16 weights kept as their GGUF bytes on the device: a matrix-vector kernel for
    /// decode-sized row counts (each weight element read once, products and sums in F32, F32 out, as ggml-metal's
    /// kernel_mul_mv_f16_f32 computes them), and MLX's GEMM above that (F32 weights as they are; F16 in half with F32 sums and
    /// the result widened, as the Q6_K and IQ4_XS prompt products run; BF16 widened to exact F32 in bounded slices).
    /// </summary>
    internal static partial class MlxNative
    {
        /// <summary>Input rows up to which an F32/F16/BF16 weight runs as the matrix-vector kernel (one read of the weight for
        /// every row). Settable for tests.</summary>
        internal static int FloatMatvecMaxRows = 8;

        private static readonly Dictionary<(int Type, int Rows), MlxFastMetalKernel> floatMatvecKernels = new();

        // One threadgroup of two simdgroups covers 8 output rows (4 a simdgroup) for all R input rows: lanes stride the
        // input dimension by 4 elements (one 4-wide load of each of the simdgroup's weight rows and of every input row),
        // sums stay in F32 registers, and one simd_sum per (output row, input row) finishes them. A 4-wide tail-free loop
        // needs in_dim % 4 == 0 (the caller checks).
        private static string FloatMatvecSource(int ggmlType, int rows) => $$"""
            constexpr int R = {{rows}};
            constexpr int NR = 4;
            const int in_dim4 = in_dim / 4;
            const int first = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * NR;
            const ushort lane = thread_index_in_simdgroup;
            if (first >= out_dim) {
                return;
            }
            const int nrows = min(NR, out_dim - first);
            float sums[NR][R];
            for (int o = 0; o < NR; ++o) for (int r = 0; r < R; ++r) sums[o][r] = 0.f;
            device const float4 * x4 = reinterpret_cast<device const float4 *>(x);
            for (int i = lane; i < in_dim4; i += 32) {
                float4 xv[R];
                for (int r = 0; r < R; ++r) xv[r] = x4[uint64_t(r) * uint64_t(in_dim4) + uint64_t(i)];
                for (int o = 0; o < NR; ++o) {
                    if (o < nrows) {
                        float4 wv = {{FloatMatvecLoad(ggmlType)}};
                        for (int r = 0; r < R; ++r) sums[o][r] += dot(wv, xv[r]);
                    }
                }
            }
            for (int o = 0; o < nrows; ++o) {
                for (int r = 0; r < R; ++r) {
                    float total = simd_sum(sums[o][r]);
                    if (lane == 0) {
                        y[uint64_t(r) * uint64_t(out_dim) + uint64_t(first + o)] = total;
                    }
                }
            }
            """;

        private static string FloatMatvecLoad(int ggmlType) => ggmlType switch
        {
            (int)GgmlTensorType.F32 =>
                "reinterpret_cast<device const float4 *>(w)[uint64_t(first + o) * uint64_t(in_dim4) + uint64_t(i)]",
            (int)GgmlTensorType.F16 =>
                "float4(reinterpret_cast<device const half4 *>(w)[uint64_t(first + o) * uint64_t(in_dim4) + uint64_t(i)])",
            (int)GgmlTensorType.BF16 =>
                "tensorsharp_bf16x4(reinterpret_cast<device const ushort4 *>(w)[uint64_t(first + o) * uint64_t(in_dim4) + uint64_t(i)])",
            _ => throw new NotSupportedException($"No float matrix-vector load for GGML type {(GgmlTensorType)ggmlType}."),
        };

        private const string FloatMatvecHeader = """
            inline float4 tensorsharp_bf16x4(ushort4 b) {
                return float4(as_type<float>(uint(b.x) << 16), as_type<float>(uint(b.y) << 16),
                              as_type<float>(uint(b.z) << 16), as_type<float>(uint(b.w) << 16));
            }
            """;

        /// <summary>Whether <see cref="FloatWeightMatmul"/> takes this GGML type.</summary>
        internal static bool IsFloatWeightType(int ggmlType)
            => ggmlType is (int)GgmlTensorType.F32 or (int)GgmlTensorType.F16 or (int)GgmlTensorType.BF16;

        private static MlxFastMetalKernel EnsureFloatMatvecKernel(int ggmlType, int rows)
        {
            lock (fastKernelSync)
            {
                if (floatMatvecKernels.TryGetValue((ggmlType, rows), out MlxFastMetalKernel kernel) && kernel.IsValid)
                    return kernel;
                string label = ((GgmlTensorType)ggmlType).ToString().ToLowerInvariant();
                kernel = CreateFastMetalKernel($"tensorsharp_{label}_matvec_r{rows}", new[] { "x", "w", "in_dim", "out_dim" }, new[] { "y" },
                    FloatMatvecSource(ggmlType, rows), FloatMatvecHeader);
                if (!kernel.IsValid)
                    throw new NotSupportedException($"Unable to initialize the MLX {(GgmlTensorType)ggmlType} matrix-vector kernel.");
                floatMatvecKernels[(ggmlType, rows)] = kernel;
                return kernel;
            }
        }

        /// <summary>
        /// x [rows, inDim] (F32) times a raw F32/F16/BF16 weight [outDim, inDim] (its GGUF bytes, any MLX array of them),
        /// transposed: [rows, outDim] F32. Runs on the MLX worker. An F16 weight's GEMM runs in F16 (the activations rounded to
        /// half) unless <paramref name="floatActivations"/>, which widens its values to F32 as the other two types' are.
        /// </summary>
        /// <para><paramref name="exactFloat32"/>: the product's operands stay F32 (the program asked for it,
        /// GraphProductPrecision.F32Operands), where MLX's GEMM rounds them to TF32 (<see cref="F32GemmRoundsOperands"/>): the
        /// GEMM of <see cref="ExactTf32Matmul"/>.</para>
        internal static MlxArray FloatWeightMatmul(MlxArray input, MlxArray rawWeight, int ggmlType, int rows, int inDim, int outDim,
            bool floatActivations = false, bool exactFloat32 = false, bool nearestTf32 = false)
        {
            if (!input.IsValid || !rawWeight.IsValid)
                throw new ArgumentException("A float-weight product needs valid input and weight arrays.");
            if (rows <= 0 || inDim <= 0 || outDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(rows), "A float-weight product needs positive dimensions.");
            return MlxWorker.Shared.Invoke(() =>
            {
                if (rows <= FloatMatvecMaxRows && inDim % 4 == 0) return FloatMatvec(input, rawWeight, ggmlType, rows, inDim, outDim);
                if (!nearestTf32 || exactFloat32 || !F32GemmRoundsOperands)
                    return FloatGemm(input, rawWeight, ggmlType, rows, inDim, outDim, floatActivations || exactFloat32,
                        exactFloat32 && F32GemmRoundsOperands);
                MlxArray f32 = default, rounded = default;
                try
                {
                    Check(mlx_astype(out f32, input, 10, DefaultStream()), "casting a rounded product's input");
                    rounded = NearestTf32(f32, rows, inDim);
                    return FloatGemm(rounded, rawWeight, ggmlType, rows, inDim, outDim, floatActivations: true);
                }
                finally { FreeArray(f32); FreeArray(rounded); }
            });
        }

        private static int f32GemmRoundsOperands = -1;

        /// <summary>
        /// Whether MLX's F32 GEMM rounds its operands on this device: unchanged upstream MLX runs F32 products on M5's NAX path at
        /// TF32 (MLX_ENABLE_TF32, on by default, read once per process), which keeps 10 of an operand's 23 mantissa bits. Probed
        /// once: a 32 x 32 product of 1 + 2^-11 + 2^-13 by 2^-5 sums to that value exactly in F32 and to 1 at TF32.
        /// </summary>
        internal static bool F32GemmRoundsOperands
        {
            get
            {
                if (f32GemmRoundsOperands >= 0) return f32GemmRoundsOperands == 1;
                lock (fastKernelSync)
                {
                    if (f32GemmRoundsOperands >= 0) return f32GemmRoundsOperands == 1;
                    const float value = 1f + 1f / 2048 + 1f / 8192;
                    bool rounds = MlxWorker.Shared.Invoke(() =>
                    {
                        MlxArray a = default, b = default, product = default;
                        try
                        {
                            a = Full(new[] { 32, 32 }, value, DType.Float32);
                            b = Full(new[] { 32, 32 }, 1f / 32, DType.Float32);
                            Check(mlx_matmul(out product, a, b, DefaultStream()), "probing MLX's F32 GEMM");
                            Eval(product);
                            unsafe { return *(float*)mlx_array_data_float32(product) != value; }
                        }
                        finally { FreeArray(a); FreeArray(b); FreeArray(product); }
                    });
                    f32GemmRoundsOperands = rounds ? 1 : 0;
                    return rounds;
                }
            }
        }

        /// <summary>
        /// An affine-quantized weight (its packed values [rows, K bits / 32], F32 scales and biases [rows, K / groupSize]) with one
        /// more group of zeros a row: K + groupSize columns whose last group adds nothing to a product with any input whose last
        /// <paramref name="groupSize"/> columns are zero. Unchanged upstream MLX runs an F32 quantized product of K a multiple of
        /// 64 on M5's TF32 path and any other K on its F32 SIMD kernel, which keeps the operands F32.
        /// </summary>
        internal static (MlxArray Weight, MlxArray Scales, MlxArray Biases) PadAffineGroup(MlxArray weight, MlxArray scales,
            MlxArray biases, int rows, int groupSize, int bits)
            => MlxWorker.Shared.Invoke(() =>
            {
                MlxArray zero = mlx_array_new_float32(0f), packedZeros = default, groupZeros = default;
                MlxArray paddedWeight = default, paddedScales = default, paddedBiases = default;
                try
                {
                    int packedType = mlx_array_dtype(weight);
                    Check(mlx_full(out packedZeros, new[] { rows, groupSize * bits / 32 }, 2, zero, packedType, DefaultStream()),
                        "creating a zero group of packed values");
                    Check(mlx_full(out groupZeros, new[] { rows, 1 }, 2, zero, ToMlxDtype(DType.Float32), DefaultStream()),
                        "creating a zero group's scales");
                    paddedWeight = ConcatenateAxis(weight, packedZeros, 1);
                    paddedScales = ConcatenateAxis(scales, groupZeros, 1);
                    paddedBiases = ConcatenateAxis(biases, groupZeros, 1);
                    Eval(paddedWeight); Eval(paddedScales); Eval(paddedBiases);
                    var result = (paddedWeight, paddedScales, paddedBiases);
                    paddedWeight = paddedScales = paddedBiases = default;
                    return result;
                }
                finally
                {
                    FreeArray(zero); FreeArray(packedZeros); FreeArray(groupZeros);
                    FreeArray(paddedWeight); FreeArray(paddedScales); FreeArray(paddedBiases);
                }
            });

        /// <summary>x [rows, columns] F32 with <paramref name="extra"/> zero columns appended.</summary>
        internal static MlxArray PadColumns(MlxArray x, int rows, int extra)
            => MlxWorker.Shared.Invoke(() =>
            {
                MlxArray zeros = Full(new[] { rows, extra }, 0f, DType.Float32);
                try { return ConcatenateAxis(x, zeros, 1); }
                finally { FreeArray(zeros); }
            });

        private static MlxFastMetalKernel tf32NearestKernel;

        /// <summary>An F32 matrix (2-D, any layout) at its nearest TF32 values (half away from zero; Inf and NaN kept).</summary>
        internal static MlxArray NearestTf32(MlxArray values, int rows, int columns)
        {
            MlxFastMetalKernel kernel = GraphKernel(ref tf32NearestKernel, "tensorsharp_tf32_nearest", new[] { "v" }, new[] { "rounded" },
                """
                const uint i = thread_position_in_grid.x;
                if (i < v_shape[0] * v_shape[1]) {
                    const uint bits = as_type<uint>(v[i]);
                    rounded[i] = (bits & 0x7F800000u) == 0x7F800000u ? v[i] : as_type<float>((bits + 0x1000u) & 0xFFFFE000u);
                }
                """);
            int count = checked(rows * columns);
            return RunGraphKernel(kernel, new[] { values }, new[] { (new[] { rows, columns }, "rounded") },
                Array.Empty<(string, int)>(), count, 1, 256, "rounding F32 operands to TF32")[0];
        }

        /// <summary>x [rows, inner] rounded to its nearest TF32 values times weight rows [columns, inner] transposed (F32 MLX
        /// arrays, any layout). Runs on the MLX worker.</summary>
        internal static MlxArray NearestTf32MatmulTransposed(MlxArray input, MlxArray weightRows, int rows, int inner)
            => MlxWorker.Shared.Invoke(() =>
            {
                MlxArray rounded = default, weightT = default;
                try
                {
                    rounded = NearestTf32(input, rows, inner);
                    Check(mlx_transpose_axes(out weightT, weightRows, new[] { 1, 0 }, 2, DefaultStream()), "transposing a rounded product's weight");
                    Check(mlx_matmul(out MlxArray result, rounded, weightT, DefaultStream()), "running a rounded product's GEMM");
                    return result;
                }
                finally { FreeArray(rounded); FreeArray(weightT); }
            });

        private static MlxFastMetalKernel tf32SplitKernel;

        /// <summary>An F32 matrix (2-D, any layout: the kernel reads it row-contiguous) as two that are each exact at TF32: <c>high</c> (the value rounded to TF32,
        /// nearest) and <c>low</c> (the rest, exact in F32: |low| &lt;= 2^-11 |value|).</summary>
        private static (MlxArray High, MlxArray Low) SplitTf32(MlxArray values, int[] shape)
        {
            MlxFastMetalKernel kernel = GraphKernel(ref tf32SplitKernel, "tensorsharp_tf32_split", new[] { "v" }, new[] { "high", "low" },
                """
                const uint i = thread_position_in_grid.x;
                if (i < v_shape[0] * v_shape[1]) {
                    const float value = v[i];
                    const float rounded = as_type<float>((as_type<uint>(value) + 0x1000u) & 0xFFFFE000u);
                    high[i] = rounded;
                    low[i] = value - rounded;
                }
                """);
            long count = 1;
            foreach (int d in shape) count *= d;
            MlxArray[] parts = RunGraphKernel(kernel, new[] { values }, new[] { (shape, "high"), (shape, "low") },
                Array.Empty<(string, int)>(), checked((int)count), 1, 256, "splitting F32 operands at TF32");
            return (parts[0], parts[1]);
        }

        /// <summary>
        /// x [rows, inner] times weight rows [columns, inner] transposed, both F32, on a GEMM that rounds its operands to TF32
        /// (<see cref="F32GemmRoundsOperands"/>): each operand split into a high and a low part exact at TF32, then
        /// xh wh + (xh wl + xl wh), three GEMMs whose operands lose nothing. The dropped xl wl term is below 2^-22 of each
        /// product: the result is F32's (within a factor of two of MLX's own F32 SIMD kernels' error). The low terms are summed
        /// first, so they are not lost against the large one.
        /// </summary>
        internal static MlxArray ExactTf32Matmul((MlxArray High, MlxArray Low) x, MlxArray weightRows, int inner, int columns)
        {
            MlxArray wh = default, wl = default, whT = default, wlT = default, high = default, crossA = default, crossB = default,
                cross = default;
            try
            {
                (wh, wl) = SplitTf32(weightRows, new[] { columns, inner });
                Check(mlx_transpose_axes(out whT, wh, new[] { 1, 0 }, 2, DefaultStream()), "transposing an exact product's weight");
                Check(mlx_transpose_axes(out wlT, wl, new[] { 1, 0 }, 2, DefaultStream()), "transposing an exact product's weight");
                Check(mlx_matmul(out crossA, x.High, wlT, DefaultStream()), "running an exact product's x-high w-low GEMM");
                Check(mlx_matmul(out crossB, x.Low, whT, DefaultStream()), "running an exact product's x-low w-high GEMM");
                Check(mlx_add(out cross, crossA, crossB, DefaultStream()), "summing an exact product's cross terms");
                Check(mlx_matmul(out high, x.High, whT, DefaultStream()), "running an exact product's high GEMM");
                Check(mlx_add(out MlxArray result, high, cross, DefaultStream()), "summing an exact product");
                return result;
            }
            finally
            {
                FreeArray(wh); FreeArray(wl); FreeArray(whT); FreeArray(wlT); FreeArray(high);
                FreeArray(crossA); FreeArray(crossB); FreeArray(cross);
            }
        }

        /// <summary>x [rows, inner] times weight rows [columns, inner] transposed (F32 MLX arrays, any layout) with every
        /// operand kept F32 (<see cref="ExactTf32Matmul"/>). Runs on the MLX worker.</summary>
        internal static MlxArray ExactTf32MatmulTransposed(MlxArray input, MlxArray weightRows, int rows, int inner, int columns)
            => MlxWorker.Shared.Invoke(() =>
            {
                (MlxArray High, MlxArray Low) split = default;
                try
                {
                    split = SplitTf32(input, new[] { rows, inner });
                    return ExactTf32Matmul(split, weightRows, inner, columns);
                }
                finally { FreeArray(split.High); FreeArray(split.Low); }
            });

        private static MlxArray FloatMatvec(MlxArray input, MlxArray rawWeight, int ggmlType, int rows, int inDim, int outDim)
        {
            MlxFastMetalKernel kernel = EnsureFloatMatvecKernel(ggmlType, rows);
            string label = ((GgmlTensorType)ggmlType).ToString();
            MlxFastMetalKernelConfig config = mlx_fast_metal_kernel_config_new();
            MlxVectorArray inputs = default, outputs = default;
            MlxArray inputF32 = default, contiguous = default, inDimArray = default, outDimArray = default;
            try
            {
                int[] shape = { rows, outDim };
                Check(mlx_fast_metal_kernel_config_add_output_arg(config, shape, (nuint)shape.Length, ToMlxDtype(DType.Float32)), $"configuring {label} matrix-vector output");
                Check(mlx_fast_metal_kernel_config_set_grid(config, 64 * ((outDim + 7) / 8), 1, 1), $"configuring {label} matrix-vector grid");
                Check(mlx_fast_metal_kernel_config_set_thread_group(config, 64, 1, 1), $"configuring {label} matrix-vector threadgroup");
                Check(mlx_astype(out inputF32, input, ToMlxDtype(DType.Float32), DefaultStream()), $"casting {label} matrix-vector input");
                Check(mlx_contiguous(out contiguous, inputF32, false, DefaultStream()), $"laying out {label} matrix-vector input");
                inDimArray = mlx_array_new_int(inDim);
                outDimArray = mlx_array_new_int(outDim);
                inputs = CreateVectorArray(contiguous, rawWeight, inDimArray, outDimArray);
                outputs = mlx_vector_array_new();
                Check(mlx_fast_metal_kernel_apply(ref outputs, kernel, inputs, config, DefaultStream()), $"running {label} matrix-vector product");
                Check(mlx_vector_array_get(out MlxArray result, outputs, 0), $"reading {label} matrix-vector output");
                return result;
            }
            finally
            {
                FreeArray(inputF32); FreeArray(contiguous); FreeArray(inDimArray); FreeArray(outDimArray);
                if (inputs.IsValid) _ = mlx_vector_array_free(inputs);
                if (outputs.IsValid) _ = mlx_vector_array_free(outputs);
                if (config.IsValid) _ = mlx_fast_metal_kernel_config_free(config);
            }
        }

        /// <summary>
        /// MLX's GEMM over the weight's own bytes: F32 as it is; F16 in half (the input rounded to half, F32 sums, the product
        /// widened back: the precision of ggml-metal's mul_mm and of the Q6_K prompt products); BF16 widened to exact F32 a
        /// bounded slice of output rows at a time (bf16 products would round the result to 8 bits).
        /// </summary>
        private static MlxArray FloatGemm(MlxArray input, MlxArray rawWeight, int ggmlType, int rows, int inDim, int outDim,
            bool floatActivations, bool exactTf32 = false)
        {
            string label = ((GgmlTensorType)ggmlType).ToString();
            // mlx_dtype: float16 9, float32 10, bfloat16 12.
            int typed = ggmlType switch
            {
                (int)GgmlTensorType.F32 => 10,
                (int)GgmlTensorType.F16 => 9,
                _ => 12,
            };
            int compute = ggmlType == (int)GgmlTensorType.F16 && !floatActivations ? 9 : 10;
            // Slices of output rows bounded at 256 MiB of widened weight (a 128K-vocabulary head is 1 GB in F32).
            int sliceRows = (int)Math.Clamp(DequantSliceBytes / (4L * inDim), 1, outDim);
            var parts = new List<MlxArray>();
            MlxArray x = default, all = default, product = default, joined = default;
            (MlxArray High, MlxArray Low) xSplit = default;
            MlxVectorArray partVector = default;
            try
            {
                Check(mlx_astype(out x, input, compute, DefaultStream()), $"casting {label} matmul input");
                if (exactTf32) xSplit = SplitTf32(x, new[] { rows, inDim });
                all = ViewRawAs(rawWeight, typed, outDim, inDim, label);
                for (int row0 = 0; row0 < outDim; row0 += sliceRows)
                {
                    int count = Math.Min(sliceRows, outDim - row0);
                    MlxArray slice = default, widened = default, weightT = default, part = default;
                    bool sliced = count != outDim;
                    try
                    {
                        slice = sliced ? SliceRows(all, row0, count, inDim) : all;
                        MlxArray source = slice;
                        if (typed != compute)
                        {
                            Check(mlx_astype(out widened, slice, compute, DefaultStream()), $"widening {label} weight");
                            source = widened;
                        }
                        Check(mlx_transpose_axes(out weightT, source, new[] { 1, 0 }, 2, DefaultStream()), $"transposing {label} weight");
                        if (exactTf32) part = ExactTf32Matmul(xSplit, source, inDim, count);
                        else Check(mlx_matmul(out part, x, weightT, DefaultStream()), $"running {label} matmul");
                        // Several slices: each finished before the next widened copy exists.
                        if (sliceRows < outDim) Eval(part);
                        parts.Add(part);
                        part = default;
                    }
                    finally
                    {
                        FreeArray(part); FreeArray(weightT); FreeArray(widened);
                        if (sliced) FreeArray(slice);
                    }
                }
                if (parts.Count == 1)
                {
                    product = parts[0];
                    parts.Clear();
                }
                else
                {
                    partVector = CreateVectorArray(parts.ToArray());
                    Check(mlx_concatenate_axis(out product, partVector, 1, DefaultStream()), $"joining {label} matmul slices");
                }
                if (compute == 10)
                {
                    MlxArray result = product;
                    product = default;
                    return result;
                }
                Check(mlx_astype(out joined, product, 10, DefaultStream()), $"casting {label} matmul output");
                MlxArray output = joined;
                joined = default;
                return output;
            }
            finally
            {
                foreach (MlxArray part in parts) FreeArray(part);
                if (partVector.IsValid) _ = mlx_vector_array_free(partVector);
                FreeArray(x); FreeArray(all); FreeArray(product); FreeArray(joined);
                FreeArray(xSplit.High); FreeArray(xSplit.Low);
            }
        }

        [LibraryImport(LibraryName, EntryPoint = "mlx_view")]
        [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
        private static partial int mlx_view(out MlxArray result, MlxArray array, int dtype, MlxStream stream);

        /// <summary>The raw bytes of a [rows, cols] weight as an MLX array of mlx dtype <paramref name="type"/> (a view: no
        /// copy).</summary>
        private static MlxArray ViewRawAs(MlxArray raw, int type, int rows, int cols, string label)
        {
            MlxArray typed = default, shaped = default;
            try
            {
                Check(mlx_view(out typed, raw, type, DefaultStream()), $"viewing {label} weight bytes");
                Check(mlx_reshape(out shaped, typed, new[] { rows, cols }, 2, DefaultStream()), $"shaping {label} weight");
                MlxArray result = shaped;
                shaped = default;
                return result;
            }
            finally
            {
                FreeArray(typed);
                FreeArray(shaped);
            }
        }

        private static MlxArray SliceRows(MlxArray array, int row0, int rows, int cols)
        {
            Check(mlx_slice(out MlxArray slice, array, new[] { row0, 0 }, 2, new[] { row0 + rows, cols }, 2, new[] { 1, 1 }, 2, DefaultStream()),
                "slicing weight rows");
            return slice;
        }
    }
}
