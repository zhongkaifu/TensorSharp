// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed partial class CudaNvfp4GroupedExpertsTests
{
    private const int Nvfp4 = 40;

    private sealed record ExpertWeight(IntPtr Data, long Ne0, long Ne1, long Bytes) : IGraphWeight
    {
        public int Format => Nvfp4;
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    private sealed record ExpertStack(ExpertWeight[] Weights) : IGraphExpertWeights
    {
        public int Format => Nvfp4;
        public long Ne0 => Weights[0].Ne0;
        public long Ne1 => Weights[0].Ne1;
        public long Ne2 => Weights.Length;
        public IntPtr Data => IntPtr.Zero;
        public IntPtr CacheKey => Weights[0].CacheKey;
        public long Bytes => Weights[0].Bytes * Ne2;
        public IGraphWeight Expert(int index) => Weights[index];
    }

    [CudaTheory(Fp4TensorCores = true)]
    [InlineData(2048, 1)]
    [InlineData(2048, 2)]
    [InlineData(512, 2)]
    public void MixedExpertSizesMatchIndividualProductsBitForBit(int width, int inputRowsPerToken)
    {
        const int output = 144, used = 2;
        int[] sizes = [0, 3, 19, 23, 29, 31, 35, 41, 53, 64, 65, 91, 130, 774];
        int total = sizes.Sum(), tokens = total / used;
        var rng = new Random(773);
        int[] routes = sizes.SelectMany((count, expert) => Enumerable.Repeat(expert, count)).ToArray();
        rng.Shuffle(routes);
        var activations = new float[tokens, inputRowsPerToken, width];
        for (int t = 0; t < tokens; t++)
            for (int j = 0; j < inputRowsPerToken; j++)
                for (int i = 0; i < width; i++)
                    activations[t, j, i] = 2 * rng.NextSingle() - 1;

        using var allocator = new CudaAllocator { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
        Assert.True(allocator.Fp4Kernels?.HasGroupedTma, "the FP4 graph image has no grouped GEMM kernels");
        var weights = new ExpertWeight[sizes.Length];
        try
        {
            for (int e = 0; e < sizes.Length; e++)
            {
                byte[] data = CudaNvfp4MatmulTests.Nvfp4Rows(output, width, e + 9);
                IntPtr ptr = Marshal.AllocHGlobal(data.Length);
                weights[e] = new ExpertWeight(ptr, width, output, data.Length);
                Marshal.Copy(data, 0, ptr, data.Length);
                CudaQuantizedOps.PreloadQuantizedWeight(allocator, ptr, ptr, Nvfp4, width, output, data.Length);
            }
            using var input = Tensor.FromArray(allocator, activations);
            using var ids = new Tensor(allocator, DType.Int32, tokens, used);
            ids.SetElementsAsInt(routes);
            var stack = new ExpertStack(weights);
            var upStack = new ExpertStack(weights.Reverse().ToArray());
            var graph = new GraphProgramBuilder(record: true);
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, stack.Ne2], IntPtr.Zero, stack.Bytes, stack);
            int u = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, upStack.Ne2], IntPtr.Zero, upStack.Bytes, upStack);
            int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, inputRowsPerToken, tokens], IntPtr.Zero,
                activations.LongLength * sizeof(float));
            int r = graph.Leaf(GraphLeafRole.Input, GraphFormat.I32, [used, tokens], IntPtr.Zero, routes.LongLength * sizeof(int));
            graph.Output(graph.Op(GraphOp.MulMatId, [w, x, r]), (long)total * output);
            graph.Output(graph.Op(GraphOp.MulMatId, [u, x, r]), (long)total * output);
            GraphProgram program = graph.ToProgram(replayable: false, reorder: false);

            float[][] Run(bool grouped, bool reuse)
            {
                using var executor = new CudaGraphExecutor(allocator)
                {
                    GroupedNvfp4Experts = grouped, ReuseGroupedNvfp4Input = reuse, GroupedNvfp4ShortGemm = grouped,
                };
                using IGraphPlan plan = executor.Compile(program);
                float[][] saved = new float[4][];
                for (int step = 0; step < 2; step++)
                {
                    input.SetElementsAsFloat(activations.Cast<float>().Select(value => step == 0 ? value : -value).ToArray());
                    Assert.True(plan.Run([x, r], [IntPtr.Zero, IntPtr.Zero], [activations.LongLength * sizeof(float), routes.LongLength * sizeof(int)],
                        [input, ids]), plan.LastError);
                    saved[step * 2] = (float[])plan.Outputs[0].Clone();
                    saved[step * 2 + 1] = (float[])plan.Outputs[1].Clone();
                }
                Assert.Equal(grouped ? 4L : 0L, executor.GroupedNvfp4ExpertProducts);
                Assert.Equal(grouped && reuse ? 2L : 0L, executor.GroupedNvfp4InputReuses);
                Assert.Equal(grouped && allocator.Fp4Kernels!.HasGroupedShortGemm ? 8L : 0L, executor.GroupedNvfp4ShortBatches);
                return saved;
            }

            float[][] expected = Run(grouped: false, reuse: false);
            float[][] actual = Run(grouped: true, reuse: true);
            Assert.Contains(expected[0], value => float.IsFinite(value) && value != 0f);
            for (int sample = 0; sample < expected.Length; sample++)
                for (int i = 0; i < expected[sample].Length; i++)
                    if (BitConverter.SingleToInt32Bits(expected[sample][i]) != BitConverter.SingleToInt32Bits(actual[sample][i]))
                        Assert.Fail($"sample {sample}, route {i / output}, expert {routes[i / output]}, column {i % output}: " +
                            $"{expected[sample][i]:R} vs {actual[sample][i]:R}");
        }
        finally
        {
            foreach (ExpertWeight weight in weights)
            {
                if (weight == null) continue;
                CudaQuantizedOps.ReleaseQuantizedWeight(allocator, weight.CacheKey);
                Marshal.FreeHGlobal(weight.Data);
            }
        }
    }

    [CudaTheory(Fp4TensorCores = true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void SortedMoEReduceMatchesRestoredProducts(bool readProjection, bool broadcastWeights)
    {
        const int inputWidth = 512, outputWidth = 128, experts = 8, tokens = 137, used = 4;
        const long inputBytes = (long)tokens * inputWidth * sizeof(float), routeBytes = (long)tokens * used * sizeof(int);
        var rng = new Random(1909);
        using var allocator = new CudaAllocator { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
        using var input = new Tensor(allocator, DType.Float32, tokens, 1, inputWidth);
        using var ids = new Tensor(allocator, DType.Int32, tokens, used);
        int weightRows = broadcastWeights ? 1 : tokens;
        long weightBytes = (long)weightRows * used * sizeof(float);
        using var router = new Tensor(allocator, DType.Float32, weightRows, used, 1);
        using var scales = new Tensor(allocator, DType.Float32, tokens, used, 1);
        input.SetElementsAsFloat(Enumerable.Range(0, tokens * inputWidth).Select(_ => rng.NextSingle() * 2f - 1f).ToArray());
        router.SetElementsAsFloat(Enumerable.Range(0, weightRows * used).Select(_ => rng.NextSingle()).ToArray());
        scales.SetElementsAsFloat(Enumerable.Range(0, tokens * used).Select(_ => rng.NextSingle() * 4f).ToArray());
        int[][] routeValues = new int[2][];
        for (int step = 0; step < routeValues.Length; step++)
            routeValues[step] = Enumerable.Range(0, tokens * used).Select(_ => rng.Next(experts)).ToArray();

        var weights = new ExpertWeight[experts];
        try
        {
            for (int expert = 0; expert < experts; expert++)
            {
                byte[] data = CudaNvfp4MatmulTests.Nvfp4Rows(outputWidth, inputWidth, expert + 87);
                IntPtr ptr = Marshal.AllocHGlobal(data.Length);
                weights[expert] = new ExpertWeight(ptr, inputWidth, outputWidth, data.Length);
                Marshal.Copy(data, 0, ptr, data.Length);
                CudaQuantizedOps.PreloadQuantizedWeight(allocator, ptr, ptr, Nvfp4, inputWidth, outputWidth, data.Length);
            }
            var stack = new ExpertStack(weights);
            var graph = new GraphProgramBuilder(record: true);
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [inputWidth, outputWidth, experts], IntPtr.Zero, stack.Bytes, stack);
            int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [inputWidth, 1, tokens], IntPtr.Zero, inputBytes);
            int r = graph.Leaf(GraphLeafRole.Input, GraphFormat.I32, [used, tokens], IntPtr.Zero, routeBytes);
            int s = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1, used, tokens], IntPtr.Zero, routeBytes);
            int p = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1, used, weightRows], IntPtr.Zero, weightBytes);
            int product = graph.Op(GraphOp.MulMatId, [w, x, r]);
            if (readProjection) graph.Output(product, (long)tokens * used * outputWidth);
            graph.BeginFused(GraphFusion.MoeWeightedReduce, [product, p, s]);
            int weighted = graph.Op(GraphOp.Mul, graph.Op(GraphOp.Mul, product, s), p);
            const long rowBytes = outputWidth * sizeof(float);
            int reduction = -1;
            for (int j = 0; j < used; j++)
            {
                int lane = graph.Op(GraphOp.View, [weighted], [2, outputWidth, tokens, 1, 1, rowBytes * used, 0, 0, rowBytes * j]);
                reduction = j == 0 ? lane : graph.Op(GraphOp.Add, reduction, lane);
            }
            reduction = graph.Op(GraphOp.Cont, reduction);
            graph.EndFused([reduction]);
            graph.Output(reduction, (long)tokens * outputWidth);
            GraphProgram program = graph.ToProgram(replayable: true, reorder: false);

            float[][] Run(bool sorted)
            {
                using var executor = new CudaGraphExecutor(allocator) { ReduceSortedExpertProducts = sorted };
                using IGraphPlan plan = executor.Compile(program);
                var output = new List<float[]>();
                foreach (int[] route in routeValues)
                {
                    ids.SetElementsAsInt(route);
                    Assert.True(plan.Run([x, r, s, p], [IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero],
                        [inputBytes, routeBytes, routeBytes, weightBytes], [input, ids, scales, router]), plan.LastError);
                    output.AddRange(plan.Outputs.Select(result => (float[])result.Clone()));
                }
                Assert.Equal(broadcastWeights ? 0L : 2L, executor.MoeWeightedReduceRegions);
                Assert.Equal(sorted && !readProjection && !broadcastWeights ? 2L : 0L, executor.IndexedMoeWeightedReduceRegions);
                return output.ToArray();
            }

            float[][] expected = Run(sorted: false), actual = Run(sorted: true);
            for (int sample = 0; sample < expected.Length; sample++)
                for (int i = 0; i < expected[sample].Length; i++)
                    if (BitConverter.SingleToInt32Bits(expected[sample][i]) != BitConverter.SingleToInt32Bits(actual[sample][i]))
                        Assert.Fail($"Run output {sample}, index {i}: route restoration returned {expected[sample][i]:R}, indexed reduction returned {actual[sample][i]:R}.");
        }
        finally
        {
            foreach (ExpertWeight weight in weights)
            {
                if (weight == null) continue;
                CudaQuantizedOps.ReleaseQuantizedWeight(allocator, weight.CacheKey);
                Marshal.FreeHGlobal(weight.Data);
            }
        }
    }

    [CudaTheory(Fp4TensorCores = true)]
    [InlineData(1, 8, 1, true)]
    [InlineData(1, 8, 8, true)]
    [InlineData(4, 8, 1, false)]
    [InlineData(8, 8, 1, false)]
    [InlineData(16, 8, 1, false)]
    [InlineData(16, 1, 1, true)]
    public void DeviceDecodeExpertsPreserveMatvecBitsAndOnlyRecordBoundedRoutes(int rows, int routes, int xRows, bool device)
    {
        const int width = 512, output = 128, experts = 8;
        var rng = new Random(rows * routes + xRows);
        using var allocator = new CudaAllocator { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
        using var x = new Tensor(allocator, DType.Float32, rows, xRows, width);
        using var logits = new Tensor(allocator, DType.Float32, rows, experts);
        x.SetElementsAsFloat(Enumerable.Range(0, rows * xRows * width).Select(_ => rng.NextSingle() * 2f - 1f).ToArray());
        ((CudaStorage)x.Storage).EnsureDeviceCurrent();
        long xBytes = x.ElementCount() * sizeof(float), logitsBytes = logits.ElementCount() * sizeof(float);
        var weights = new ExpertWeight[experts];
        try
        {
            for (int e = 0; e < experts; e++)
            {
                byte[] data = CudaNvfp4MatmulTests.Nvfp4Rows(output, width, e + 159);
                IntPtr ptr = Marshal.AllocHGlobal(data.Length);
                weights[e] = new ExpertWeight(ptr, width, output, data.Length);
                Marshal.Copy(data, 0, ptr, data.Length);
                CudaQuantizedOps.PreloadQuantizedWeight(allocator, ptr, ptr, Nvfp4, width, output, data.Length);
            }
            var graph = new GraphProgramBuilder(record: true);
            var stack = new ExpertStack(weights);
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, experts], IntPtr.Zero, stack.Bytes, stack);
            int a = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, xRows, rows], IntPtr.Zero, xBytes);
            int scores = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, logitsBytes);
            graph.BeginFused(GraphFusion.MoeSelect, [scores], [routes, 0]);
            int probs = graph.Op(GraphOp.SoftMaxExt, scores);
            int ids = graph.Op(GraphOp.TopK, [probs], [routes]);
            int table = graph.Op(GraphOp.Reshape, [probs], [1, experts, rows]);
            int routerWeights = graph.Op(GraphOp.GetRows, table, ids);
            graph.EndFused([ids, routerWeights]);
            graph.Output(graph.Op(GraphOp.MulMatId, [w, a, ids]), (long)rows * routes * output);
            GraphProgram program = graph.ToProgram(replayable: true, reorder: false);

            // The middle replay changes the selected experts. The last scores produce repeated expert zero on the
            // existing selector's non-finite fallback. Its route count must still stay on the same matvec.
            float[][] scoresByRun =
            [
                Enumerable.Range(0, rows * experts).Select(i => (float)(i % experts)).ToArray(),
                Enumerable.Range(0, rows * experts).Select(i => (float)((i + 3) % experts)).ToArray(),
                Enumerable.Repeat(float.NaN, rows * experts).ToArray(),
            ];
            void LoadScores(float[] values)
            {
                logits.SetElementsAsFloat(values);
                ((CudaStorage)logits.Storage).EnsureDeviceCurrent();
            }
            bool Run(IGraphPlan plan) => plan.Run([a, scores], [IntPtr.Zero, IntPtr.Zero], [xBytes, logitsBytes], [x, logits]);
            float[][] expected = new float[scoresByRun.Length][];
            // The legal 16-row verify has one sequence; the C4/C8/C16 fixtures use batched decode's 8-row limit.
            int sequences = rows == 16 && routes == 1 ? 1 : rows;
            using (var reference = new CudaGraphExecutor(allocator) { DeviceNvfp4Experts = false, StepSequences = sequences })
            using (IGraphPlan plan = reference.Compile(program))
                for (int i = 0; i < scoresByRun.Length; i++)
                {
                    LoadScores(scoresByRun[i]);
                    Assert.True(Run(plan), plan.LastError);
                    expected[i] = (float[])plan.Outputs[0].Clone();
                }
            Assert.NotEqual(expected[0][0], expected[1][0]);

            using var indexed = new CudaGraphExecutor(allocator) { StepSequences = sequences };
            using IGraphPlan indexedPlan = indexed.Compile(program);
            LoadScores(scoresByRun[0]);
            Assert.True(Run(indexedPlan), indexedPlan.LastError);
            Assert.Equal(device ? 1L : 0L, indexed.DeviceNvfp4ExpertProducts);
            AssertBits(expected[0], indexedPlan.Outputs[0]);
            if (!device) return;

            using var cache = new CudaPrefillGraphCache(allocator);
            const string key = "nvfp4 expert product";
            var keep = (IGraphTensorOutputs)indexedPlan;
            keep.KeepTensors = true;
            Assert.True(cache.BeginCapture(key));
            try
            {
                Assert.True(Run(indexedPlan), indexedPlan.LastError);
                using Tensor result = keep.TakeOutput(0);
                Assert.True(cache.EndCaptureAndLaunch(key, logits, [x, result]));
                AssertBits(expected[0], result.GetElementsAsFloat(expected[0].Length));
                for (int i = 1; i < scoresByRun.Length; i++)
                {
                    LoadScores(scoresByRun[i]);
                    cache.Replay(key);
                    ((CudaStorage)result.Storage).MarkDeviceModified();
                    AssertBits(expected[i], result.GetElementsAsFloat(expected[i].Length));
                }
            }
            finally { cache.AbortCapture(key); }
            Assert.Equal(1L, cache.CaptureCount);
            Assert.Equal(2L, cache.ReplayCount);
            Assert.Equal(2L, indexed.DeviceNvfp4ExpertProducts);

            if (rows != 1 || xRows != 1) return;
            // Forced IDs have no selector provenance, even if the count would fit the indexed kernel.
            var forced = new GraphProgramBuilder(record: true);
            int fw = forced.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, experts], IntPtr.Zero, stack.Bytes, stack);
            int fa = forced.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, 1, rows], IntPtr.Zero, xBytes);
            int fi = forced.Leaf(GraphLeafRole.Input, GraphFormat.I32, [routes, rows], IntPtr.Zero, routes * sizeof(int));
            forced.Output(forced.Op(GraphOp.MulMatId, [fw, fa, fi]), (long)routes * output);
            using IGraphPlan forcedPlan = indexed.Compile(forced.ToProgram(replayable: true, reorder: false));
            using Tensor forcedIds = new Tensor(allocator, DType.Int32, rows, routes);
            int[] forcedValues = new int[routes];
            bool RunForced() => forcedPlan.Run([fa, fi], [IntPtr.Zero, IntPtr.Zero], [xBytes, routes * sizeof(int)], [x, forcedIds]);
            forcedIds.SetElementsAsInt(forcedValues);
            Assert.True(RunForced(), forcedPlan.LastError);
            AssertBits(expected[^1], forcedPlan.Outputs[0]);
            Assert.Equal(2L, indexed.DeviceNvfp4ExpertProducts);
            forcedValues[0] = experts;
            forcedIds.SetElementsAsInt(forcedValues);
            Assert.Throws<IndexOutOfRangeException>(() => { RunForced(); });

            // A copy into a view of the selector's IDs also removes its guarantee about the stored expert range.
            var overwritten = new GraphProgramBuilder(record: true);
            int ow = overwritten.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, experts], IntPtr.Zero, stack.Bytes, stack);
            int oa = overwritten.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, 1, rows], IntPtr.Zero, xBytes);
            int os = overwritten.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, logitsBytes);
            int of = overwritten.Leaf(GraphLeafRole.Input, GraphFormat.I32, [routes, rows], IntPtr.Zero, routes * sizeof(int));
            overwritten.BeginFused(GraphFusion.MoeSelect, [os], [routes, 0]);
            int op = overwritten.Op(GraphOp.SoftMaxExt, os);
            int oi = overwritten.Op(GraphOp.TopK, [op], [routes]);
            int ot = overwritten.Op(GraphOp.Reshape, [op], [1, experts, rows]);
            int orw = overwritten.Op(GraphOp.GetRows, ot, oi);
            overwritten.EndFused([oi, orw]);
            overwritten.Output(overwritten.Op(GraphOp.MulMatId, [ow, oa, oi]), (long)routes * output);
            int alias = overwritten.Op(GraphOp.Reshape, [oi], [routes, rows]);
            overwritten.Effect(overwritten.Op(GraphOp.Cpy, of, alias));
            overwritten.Output(overwritten.Op(GraphOp.MulMatId, [ow, oa, oi]), (long)routes * output);
            using IGraphPlan overwrittenPlan = indexed.Compile(overwritten.ToProgram(replayable: true, reorder: false));
            bool RunOverwritten() => overwrittenPlan.Run([oa, os, of], [IntPtr.Zero, IntPtr.Zero, IntPtr.Zero],
                [xBytes, logitsBytes, routes * sizeof(int)], [x, logits, forcedIds]);
            LoadScores(scoresByRun[0]);
            forcedValues[0] = 0;
            forcedIds.SetElementsAsInt(forcedValues);
            Assert.True(RunOverwritten(), overwrittenPlan.LastError);
            AssertBits(expected[0], overwrittenPlan.Outputs[0]);
            AssertBits(expected[^1], overwrittenPlan.Outputs[1]);
            Assert.Equal(3L, indexed.DeviceNvfp4ExpertProducts);
            forcedValues[0] = experts;
            forcedIds.SetElementsAsInt(forcedValues);
            Assert.Throws<IndexOutOfRangeException>(() => { RunOverwritten(); });
            Assert.Equal(4L, indexed.DeviceNvfp4ExpertProducts);
        }
        finally
        {
            foreach (ExpertWeight weight in weights)
            {
                if (weight == null) continue;
                CudaQuantizedOps.ReleaseQuantizedWeight(allocator, weight.CacheKey);
                Marshal.FreeHGlobal(weight.Data);
            }
        }
    }

    private static void AssertBits(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                Assert.Fail($"Index {i}: expected {expected[i]:R}, found {actual[i]:R}.");
    }
}
