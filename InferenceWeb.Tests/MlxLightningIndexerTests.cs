// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.MLX;
using Xunit;
using Xunit.Abstractions;
using Half = System.Half;

namespace InferenceWeb.Tests;

public sealed class MlxLightningIndexerTests(ITestOutputHelper output)
{
    [MlxFact]
    public void TiledScoresRetainTheLastRowAndNonfiniteMask()
    {
        const int dim = 4, heads = 2, rows = 5, pools = 4;
        float[] q = Enumerable.Range(0, rows).SelectMany(_ => new[] { 1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f }).ToArray();
        float[] key = [1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, float.NaN, 0f, 0f, 0f, 0f, 0f, 0f, 0f];
        float[] weights = Enumerable.Range(1, rows).SelectMany(r => new[] { (float)r, float.NaN }).ToArray();
        float[] mask = Enumerable.Range(0, rows).SelectMany(_ => new[] { -0.125f, 0f, float.NegativeInfinity, float.PositiveInfinity }).ToArray();

        // The middle key's positive dot must propagate its NaN weight, while a rejected dot must skip the same weight.
        MlxWorker.Shared.Invoke(() =>
        {
            MlxNative.MlxArray qa = default, ka = default, wa = default, ma = default, scores = default;
            try
            {
                qa = Array(q, rows, heads, dim);
                ka = Array(key, pools, 1, dim);
                wa = Array(weights, rows, heads);
                ma = Array(mask, rows, pools);
                scores = MlxNative.LightningIndexerScores(qa, ka, wa, ma, dim, heads, rows, pools, rowsPerTile: 2);
                var values = new float[rows * pools];
                GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
                try { MlxNative.CopyArrayToHost(scores, DType.Float32, handle.AddrOfPinnedObject(), values.LongLength * 4); }
                finally { handle.Free(); }
                for (int r = 0; r < rows; r++)
                {
                    Assert.Equal(r + 0.875f, values[r * pools]);
                    Assert.True(float.IsNaN(values[r * pools + 1]));
                    Assert.Equal(float.NegativeInfinity, values[r * pools + 2]);
                    Assert.Equal(float.PositiveInfinity, values[r * pools + 3]);
                }
            }
            finally
            {
                MlxNative.FreeArray(qa); MlxNative.FreeArray(ka); MlxNative.FreeArray(wa); MlxNative.FreeArray(ma); MlxNative.FreeArray(scores);
            }
        });

        static MlxNative.MlxArray Array(float[] values, params int[] shape)
        {
            GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
            try { return MlxNative.NewArrayFromHost(handle.AddrOfPinnedObject(), shape, DType.Float32); }
            finally { handle.Free(); }
        }
    }

    [MlxTheory]
    [InlineData(1, 513, true)]
    [InlineData(1, 4097, true)]
    [InlineData(65, 2049, false)]
    [InlineData(65, 8193, false)]
    public void Fp32ScoresAndTopKMatchHost(int rows, int pools, bool exactInputs)
    {
        const int dim = 128, heads = 4, picks = 64;
        var random = new Random(355023);
        float Value() => exactInputs ? random.Next(-16, 17) / 16f : random.NextSingle() * 2 - 1;
        var query = Enumerable.Range(0, rows * heads * dim).Select(_ => Value()).ToArray();
        var rawKeys = new Half[pools * 2 * dim];
        for (int pool = 0; pool < pools; pool++)
            for (int d = 0; d < dim; d++)
                rawKeys[(2 * pool + 1) * dim + d] = (Half)Value();
        var weights = Enumerable.Range(0, rows * heads).Select(_ => Value()).ToArray();
        var mask = new Half[rows * pools];
        for (int row = 0; row < rows; row++)
        {
            mask[row * pools + 17] = (Half)(-0.125f);
            for (int pool = pools - 13; pool < pools; pool++) mask[row * pools + pool] = Half.NegativeInfinity;
        }

        var graph = new GraphProgramBuilder(record: true);
        int q = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [dim, heads, rows], IntPtr.Zero, query.LongLength * 4);
        int k = graph.Leaf(GraphLeafRole.Input, GraphFormat.F16, [2 * dim, pools], IntPtr.Zero, rawKeys.LongLength * 2);
        int w = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [heads, rows], IntPtr.Zero, weights.LongLength * 4);
        int m = graph.Leaf(GraphLeafRole.Input, GraphFormat.F16, [pools, rows], IntPtr.Zero, mask.LongLength * 2);
        const int keyStride = 2 * dim * sizeof(ushort);
        int keys = graph.Op(GraphOp.View, [k], [3, dim, 1, pools, 1, keyStride, keyStride, 0, dim * sizeof(ushort)]);
        int scores = graph.Op(GraphOp.LightningIndexer, [q, keys, w, m]);
        graph.Output(scores, rows * pools);
        graph.Output(graph.Op(GraphOp.TopK, [scores], [picks]), rows * picks);
        GraphProgram program = graph.ToProgram(replayable: false, reorder: false);

        var handles = new Array[] { query, rawKeys, weights, mask }.Select(a => GCHandle.Alloc(a, GCHandleType.Pinned)).ToArray();
        try
        {
            using var allocator = new MlxAllocator();
            using var env = new NativeEnvScope();
            var executor = new MlxGraphExecutor(allocator);
            int[] inputs = [q, k, w, m];
            IntPtr[] data = handles.Select(h => h.AddrOfPinnedObject()).ToArray();
            long[] sizes = [query.LongLength * 4, rawKeys.LongLength * 2, weights.LongLength * 4, mask.LongLength * 2];

            (float[] Scores, float[] Picks, double Milliseconds) Run(string enable)
            {
                env.Set("TS_MLX_LIGHTNING_INDEXER", enable);
                using IGraphPlan plan = executor.Compile(program);
                Assert.True(plan.Run(inputs, data, sizes), plan.LastError);
                var clock = Stopwatch.StartNew();
                for (int iteration = 0; iteration < 3; iteration++)
                    Assert.True(plan.Run(inputs, data, sizes), plan.LastError);
                return (plan.Outputs[0].ToArray(), plan.Outputs[1].ToArray(), clock.Elapsed.TotalMilliseconds / 3);
            }

            var reference = Run("0");
            var device = Run("1");
            float maxAbsoluteError = 0f;
            for (int i = 0; i < reference.Scores.Length; i++)
            {
                if (float.IsNegativeInfinity(reference.Scores[i]))
                    Assert.True(float.IsNegativeInfinity(device.Scores[i]));
                else
                    maxAbsoluteError = Math.Max(maxAbsoluteError, Math.Abs(reference.Scores[i] - device.Scores[i]));
            }
            output.WriteLine($"{rows} query rows, {pools} pooled keys, host {reference.Milliseconds:F3} ms, MLX {device.Milliseconds:F3} ms, max abs score error {maxAbsoluteError:G5}");
            Assert.InRange(maxAbsoluteError, 0f, exactInputs ? 0f : 2e-5f);
            for (int row = 0; row < rows; row++)
                Assert.Equal(reference.Picks.Skip(row * picks).Take(picks).Order(),
                    device.Picks.Skip(row * picks).Take(picks).Order());
        }
        finally
        {
            foreach (GCHandle handle in handles) handle.Free();
        }
    }
}
