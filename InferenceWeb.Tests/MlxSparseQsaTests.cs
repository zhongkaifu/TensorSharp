// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.MLX;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class MlxSparseQsaTests
{
    [MlxFact]
    public void ExactFloatMatmulKeepsItsFusedSumAcrossMatrixShapes()
    {
        using var allocator = new MlxAllocator();
        using var environment = new EnvScope();
        var shapes = new (int Rows, int Inner, int Columns)[]
            { (1, 17, 65), (5, 128, 513), (8, 7, 39), (8, 16, 129), (17, 31, 257), (33, 128, 513), (1, 17, 65) };
        var random = new Random(181);
        MlxWorker.Shared.Invoke(() =>
        {
            foreach (var (rows, inner, columns) in shapes)
            {
                float[] input = Enumerable.Range(0, rows * inner).Select(_ => random.NextSingle() * 2f - 1f).ToArray();
                float[] weight = Enumerable.Range(0, inner * columns).Select(_ => random.NextSingle() * 2f - 1f).ToArray();
                var expected = new int[rows * columns];
                for (int row = 0; row < rows; row++)
                for (int column = 0; column < columns; column++)
                {
                    float sum = 0f;
                    for (int k = 0; k < inner; k++)
                        sum = MathF.FusedMultiplyAdd(input[row * inner + k], weight[k * columns + column], sum);
                    expected[row * columns + column] = BitConverter.SingleToInt32Bits(sum);
                }

                MlxNative.MlxArray x = default, w = default, y = default;
                try
                {
                    x = FromHost(input, [rows, inner], DType.Float32);
                    w = FromHost(weight, [inner, columns], DType.Float32);
                    foreach (string mode in new[] { "0", "1" })
                    {
                        environment.Set("TS_MLX_TILED_EXACT_MATMUL", mode);
                        long calls = MlxNative.TiledExactFloatMatmulCalls;
                        y = MlxNative.ExactFloatMatmul(x, w, rows, inner, columns);
                        Assert.Equal(expected, Read<float>(y, rows * columns, DType.Float32).Select(BitConverter.SingleToInt32Bits));
                        Assert.Equal(calls + (mode == "1" && rows >= 8 && inner >= 16 && columns >= 128 ? 1 : 0),
                            MlxNative.TiledExactFloatMatmulCalls);
                        MlxNative.FreeArray(y); y = default;
                    }
                }
                finally
                {
                    MlxNative.FreeArray(x);
                    MlxNative.FreeArray(w);
                    MlxNative.FreeArray(y);
                }
            }
        });
    }

    [MlxTheory]
    [InlineData(1, 238, 260)]
    [InlineData(1, -1, 260)]
    [InlineData(4, 13, 243)]
    public void IndexedAttentionUsesOnlyVisibleWholeBlocksAndTheTail(int rows, int start, int window)
    {
        const int capacity = 260, ratio = 4, picks = 9;
        int pools = (window + ratio - 1) / ratio;
        const int indexDim = 16, indexHeads = 2, heads = 16, kvHeads = 2, dim = 256;
        float scale = 1f / MathF.Sqrt(dim);
        int[] positions = rows == 1 ? [start] : [-1, start, 128, 253];
        var queryIndex = new float[rows * indexHeads * indexDim];
        for (int q = 0; q < rows * indexHeads; q++) queryIndex[q * indexDim] = q % indexHeads == 0 ? 1f : float.NaN;
        var indexKeys = new float[pools * indexDim];
        for (int b = 0; b < pools; b++) indexKeys[b * indexDim] = (b % 7 + 1) / 8f;
        indexKeys[indexDim] = float.PositiveInfinity;
        indexKeys[(pools - 1) * indexDim] = float.PositiveInfinity;
        var random = new Random(78541);
        float[] Samples(int count) => Enumerable.Range(0, count).Select(_ => (random.NextSingle() - 0.5f) * 2).ToArray();
        float[] qValues = Samples(rows * heads * dim), kValues = Samples(kvHeads * capacity * dim), vValues = Samples(kvHeads * capacity * dim);
        var maskValues = new float[rows * capacity];
        Array.Fill(maskValues, float.NegativeInfinity);
        var expected = new int[rows * picks];
        for (int r = 0; r < rows; ++r)
        {
            int end = Math.Min(positions[r] + 1, window), visible = end / ratio;
            int[] chosen = Enumerable.Range(0, visible)
                .OrderByDescending(b => indexKeys[b * indexDim])
                .ThenBy(b => b).Take(picks).Order().ToArray();
            chosen.CopyTo(expected, r * picks);
            expected.AsSpan(r * picks + chosen.Length, picks - chosen.Length).Fill(pools);
            foreach (int b in chosen)
                maskValues.AsSpan(r * capacity + b * ratio, ratio).Clear();
            maskValues.AsSpan(r * capacity + visible * ratio, end % ratio).Clear();
        }

        using var allocator = new MlxAllocator();
        MlxWorker.Shared.Invoke(() =>
        {
            MlxNative.MlxArray iq = default, ik = default, pos = default, q = default, k = default, v = default,
                qh = default, kh = default, vh = default, mask = default, maskHalf = default, qHeadFirst = default,
                selected = default, sparse = default, dense = default, denseFloat = default, denseRowFirst = default;
            try
            {
                iq = FromHost(queryIndex, [rows, indexHeads, indexDim], DType.Float32);
                ik = FromHost(indexKeys, [pools, indexDim], DType.Float32);
                pos = FromHost(positions, [rows], DType.Int32);
                q = FromHost(qValues, [1, rows, heads, dim], DType.Float32);
                k = FromHost(kValues, [kvHeads, capacity, dim], DType.Float32);
                v = FromHost(vValues, [kvHeads, capacity, dim], DType.Float32);
                mask = FromHost(maskValues, [1, 1, rows, capacity], DType.Float32);
                qh = MlxNative.Astype(q, DType.Float16);
                kh = MlxNative.Astype(k, DType.Float16);
                vh = MlxNative.Astype(v, DType.Float16);
                maskHalf = MlxNative.Astype(mask, DType.Float16);
                selected = MlxNative.QsaSelectBlocks(iq, ik, pos, rows, pools, picks, ratio, window, indexDim, indexHeads, 2, 1f);
                Assert.Equal(expected, Read<int>(selected, rows * picks, DType.Int32));

                MlxNative.MlxArray queryRows = MlxNative.Reshape(qh, [rows, heads, dim]);
                MlxNative.MlxArray keyBatch = default, valueBatch = default;
                try
                {
                    sparse = rows == 1
                        ? MlxNative.QsaAttendDecode(queryRows, kh, vh, selected, pos, heads, kvHeads, dim, ratio, picks, window, scale)
                        : MlxNative.QsaAttendPrefill(queryRows, kh, vh, selected, pos, rows, heads, kvHeads, dim, ratio, picks, window, scale);
                    qHeadFirst = MlxNative.Transpose(qh, [0, 2, 1, 3]);
                    keyBatch = MlxNative.Reshape(kh, [1, kvHeads, capacity, dim]);
                    valueBatch = MlxNative.Reshape(vh, [1, kvHeads, capacity, dim]);
                    dense = MlxNative.FastScaledDotProductAttention(qHeadFirst, keyBatch, valueBatch, scale, "array", maskHalf);
                    denseFloat = MlxNative.Astype(dense, DType.Float32);
                    denseRowFirst = MlxNative.Transpose(denseFloat, [0, 2, 1, 3]);
                }
                finally
                {
                    MlxNative.FreeArray(queryRows);
                    MlxNative.FreeArray(keyBatch);
                    MlxNative.FreeArray(valueBatch);
                }

                int elements = rows * heads * dim;
                float[] actual = Read<float>(sparse, elements, DType.Float32);
                float[] reference = Read<float>(denseRowFirst, elements, DType.Float32);
                for (int i = 0; i < elements; i++)
                {
                    if (positions[i / (heads * dim)] < 0) Assert.Equal(0f, actual[i]);
                    else Assert.True(Math.Abs(actual[i] - reference[i]) <= 1.5e-3f,
                        $"row {i / (heads * dim)}, head {i / dim % heads}, column {i % dim}: {actual[i]:R} vs {reference[i]:R}");
                }
            }
            finally
            {
                foreach (var array in new[] { iq, ik, pos, q, k, v, qh, kh, vh, mask, maskHalf, qHeadFirst, selected, sparse, dense,
                             denseFloat, denseRowFirst }) MlxNative.FreeArray(array);
            }
        });
    }

    [MlxFact]
    public void RuntimeRunsSparsePrefillAndDecodeAndMatchesItsOps()
    {
        string directory = Directory.CreateTempSubdirectory("mlx-qsa").FullName;
        try
        {
            string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(directory, "qwen4.gguf"), indexerTopK: 64);
            int[] tokens = Enumerable.Range(0, 246).Select(i => 3 + (i * 37) % 240).ToArray();
            using IDisposable f16 = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F16);
            using var env = new NativeEnvScope();

            (float[][] Logits, long Prefill, long Decode) Run(string enabled, string decode)
            {
                env.Set("TS_MLX_SPARSE_QSA", enabled);
                env.Set("TS_MLX_SPARSE_QSA_DECODE", decode);
                using var model = new Qwen4ExpRuntimeModel(path, BackendType.Mlx);
                model.ResetKVCache();
                var logits = new List<float[]> { (float[])model.ForwardRefill(tokens[..113]).Clone(),
                    (float[])model.Forward(tokens[113..237]).Clone() };
                for (int n = 237; n < tokens.Length; n++)
                    logits.Add((float[])model.Forward(new[] { tokens[n] }).Clone());
                var executor = Assert.IsType<MlxGraphExecutor>(model.GraphExecutorForTests);
                return (logits.ToArray(), executor.SparseQsaPrefillRegions, executor.SparseQsaDecodeRegions);
            }

            var ops = Run("0", "0");
            var sparse = Run("1", "1");
            var prefill = Run("1", "0");
            Assert.Equal(0L, ops.Prefill + ops.Decode);
            Assert.True(sparse.Prefill >= 2 && sparse.Decode >= 9, $"regions: prefill={sparse.Prefill}, decode={sparse.Decode}");
            Assert.Equal(sparse.Prefill, prefill.Prefill);
            Assert.Equal(0L, prefill.Decode);
            Assert.All(sparse.Logits.Concat(prefill.Logits).Zip(ops.Logits.Concat(ops.Logits)), pair =>
            {
                double error = 0, norm = 0;
                for (int i = 0; i < pair.First.Length; i++)
                {
                    double delta = pair.First[i] - pair.Second[i];
                    error += delta * delta;
                    norm += pair.Second[i] * pair.Second[i];
                }
                Assert.InRange(Math.Sqrt(error / norm), 0, 1.5e-2);
                Assert.Equal(Array.IndexOf(pair.Second, pair.Second.Max()), Array.IndexOf(pair.First, pair.First.Max()));
            });
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static MlxNative.MlxArray FromHost<T>(T[] values, int[] shape, DType dtype) where T : unmanaged
    {
        GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
        try { return MlxNative.NewArrayFromHost(handle.AddrOfPinnedObject(), shape, dtype); }
        finally { handle.Free(); }
    }

    private static T[] Read<T>(MlxNative.MlxArray array, int count, DType dtype) where T : unmanaged
    {
        MlxNative.MlxArray contiguous = MlxNative.Contiguous(array);
        var values = new T[count];
        GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
        try
        {
            MlxNative.CopyArrayToHost(contiguous, dtype, handle.AddrOfPinnedObject(), (long)count * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
        }
        finally
        {
            handle.Free();
            MlxNative.FreeArray(contiguous);
        }
        return values;
    }
}
