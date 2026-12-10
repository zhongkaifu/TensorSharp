// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.MLX;

public sealed partial class MlxGraphExecutor
{
    /// <summary>Score query rows and heads against the pooled keys with one F32 Metal GEMM per bounded row tile.</summary>
    protected override Tensor LightningIndexer(Tensor q, Tensor keys, Tensor weights, Tensor mask, RunState run)
    {
        if (Environment.GetEnvironmentVariable("TS_MLX_LIGHTNING_INDEXER") == "0"
            || !IsIndexerInput(q) || !IsIndexerInput(keys) || !IsIndexerInput(weights) || !IsIndexerInput(mask))
            return base.LightningIndexer(q, keys, weights, mask, run);

        long[] nq = Ne(q), nk = Ne(keys), nw = Ne(weights), nm = Ne(mask);
        long dim = nq[0], heads = nq[1], rows = nq[2], pools = nk[2];
        const int tileElements = (64 << 20) / sizeof(float);
        // A lone query with a short cache does less work than launching the device score pipeline.
        if (rows == 1 && pools <= 1024)
            return base.LightningIndexer(q, keys, weights, mask, run);
        if (dim < 1 || dim > int.MaxValue || heads < 1 || heads > int.MaxValue || rows < 1 || rows > int.MaxValue
            || pools < 1 || pools > int.MaxValue || rows * heads > int.MaxValue || rows * pools > int.MaxValue
            || q.ElementCount() > int.MaxValue || keys.ElementCount() > int.MaxValue
            || nq[3] != 1 || nk[0] != dim || nk[1] != 1 || nk[3] != 1
            || nw[0] != heads || nw[1] != rows || nw[2] != 1 || nw[3] != 1
            || nm[0] != pools || nm[1] != rows || nm[2] != 1 || nm[3] != 1 || heads * pools > tileElements)
            return base.LightningIndexer(q, keys, weights, mask, run);

        MlxNative.MlxArray qv = default, kv = default, wv = default, mv = default, scores = default;
        try
        {
            qv = View(q);
            kv = View(keys);
            wv = View(weights);
            mv = View(mask);
            int rowsPerTile = tileElements / checked((int)(heads * pools));
            scores = MlxNative.LightningIndexerScores(qv, kv, wv, mv, (int)dim, (int)heads,
                (int)rows, (int)pools, rowsPerTile);
            return Wrap(scores, [rows, pools]);
        }
        finally
        {
            MlxNative.FreeArray(qv);
            MlxNative.FreeArray(kv);
            MlxNative.FreeArray(wv);
            MlxNative.FreeArray(mv);
            MlxNative.FreeArray(scores);
        }
    }

    private static bool IsIndexerInput(Tensor tensor)
        => tensor.Storage is MlxStorage && tensor.DimensionCount <= 4
            && tensor.ElementType is DType.Float16 or DType.Float32;
}

internal static partial class MlxNative
{
    // Flatten the query and head axes as in oMLX's portable QSA scorer. TensorSharp's
    // operation also takes independent head weights and the original additive mask. The caller is the MLX worker.
    internal static MlxArray LightningIndexerScores(MlxArray query, MlxArray key, MlxArray weights, MlxArray mask,
        int dim, int heads, int rows, int pools, int rowsPerTile)
    {
        var tiles = new MlxArray[(rows - 1) / rowsPerTile + 1];
        MlxArray q = default, k = default, w = default, m = default, kt = default, zero = default;
        try
        {
            q = IndexerMatrix(query, rows * heads, dim);
            k = IndexerMatrix(key, pools, dim);
            w = IndexerMatrix(weights, rows, heads);
            m = IndexerMatrix(mask, rows, pools);
            kt = Transpose(k, [1, 0]);
            zero = NewScalar(0f);
            for (int i = 0; i < tiles.Length; i++)
            {
                int first = i * rowsPerTile;
                int count = Math.Min(rowsPerTile, rows - first);
                tiles[i] = LightningIndexerTile(q, kt, w, m, zero, dim, heads, rows, pools, first, count);
                // A tile holds the per-head dot matrix only until its reduction has completed.
                if (tiles.Length > 1) Eval(tiles[i]);
            }

            if (tiles.Length == 1) return Retain(tiles[0]);
            MlxVectorArray inputs = CreateVectorArray(tiles);
            try
            {
                Check(mlx_concatenate_axis(out MlxArray output, inputs, 0, DefaultStream()), "joining MLX index score rows");
                return output;
            }
            finally { _ = mlx_vector_array_free(inputs); }
        }
        finally
        {
            FreeArray(q); FreeArray(k); FreeArray(w); FreeArray(m); FreeArray(kt); FreeArray(zero);
            foreach (MlxArray tile in tiles) FreeArray(tile);
        }
    }

    private static MlxArray IndexerMatrix(MlxArray array, int rows, int columns)
    {
        MlxArray f32 = Astype(array, DType.Float32);
        try { return Reshape(f32, [rows, columns]); }
        finally { FreeArray(f32); }
    }

    private static MlxArray LightningIndexerTile(MlxArray q, MlxArray kt, MlxArray w, MlxArray m, MlxArray zero,
        int dim, int heads, int rows, int pools, int first, int count)
    {
        MlxArray queries = default, weights = default, mask = default, dots = default, heads3 = default,
            weight3 = default, positive = default, weighted = default, selected = default, reduced = default;
        try
        {
            int end = first + count;
            queries = count == rows ? Retain(q) : Slice(q, [first * heads, 0], [end * heads, dim], [1, 1]);
            weights = count == rows ? Retain(w) : Slice(w, [first, 0], [end, heads], [1, 1]);
            mask = count == rows ? Retain(m) : Slice(m, [first, 0], [end, pools], [1, 1]);
            // On NAX hardware the ordinary MLX float GEMM may round operands to TF32.
            // A small score error at the cutoff can change which blocks attention reads.
            dots = ExactFloatMatmul(queries, kt, count * heads, dim, pools);
            heads3 = Reshape(dots, [count, heads, pools]);
            weight3 = Reshape(weights, [count, heads, 1]);
            // The reference skips non-positive and NaN dots without multiplying their weights.
            positive = Greater(heads3, zero);
            weighted = Binary(MlxBinaryOp.Mul, heads3, weight3);
            selected = Where(positive, weighted, zero);
            reduced = SumAxis(selected, 1, keepDims: false);
            return Binary(MlxBinaryOp.Add, reduced, mask);
        }
        finally
        {
            FreeArray(queries); FreeArray(weights); FreeArray(mask); FreeArray(dots); FreeArray(heads3);
            FreeArray(weight3); FreeArray(positive); FreeArray(weighted); FreeArray(selected); FreeArray(reduced);
        }
    }
}
