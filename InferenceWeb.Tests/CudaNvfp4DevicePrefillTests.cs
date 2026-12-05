// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed partial class CudaNvfp4GroupedExpertsTests
{
    [CudaTheory(Fp4TensorCores = true)]
    [InlineData(false, 257)]
    [InlineData(true, 257)]
    [InlineData(false, 23)]
    [InlineData(true, 23)]
    public void DevicePrefillPreservesRouteInputsOuterScalesAndDonatedReduction(bool readProjection, int rows)
    {
        const int width = 512, output = 128, used = 4, experts = 16;
        var rng = new Random(173);
        using var allocator = new CudaAllocator { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
        using var input = new Tensor(allocator, DType.Float32, rows, used, width);
        using var logits = new Tensor(allocator, DType.Float32, rows, experts);
        using var scales = new Tensor(allocator, DType.Float32, rows, used, 1);
        input.SetElementsAsFloat(Enumerable.Range(0, rows * used * width).Select(_ => rng.NextSingle() * 2f - 1f).ToArray());
        logits.SetElementsAsFloat(Enumerable.Range(0, rows * experts).Select(_ => rng.NextSingle() * 4f - 2f).ToArray());
        scales.SetElementsAsFloat(Enumerable.Range(0, rows * used).Select(_ => .1f + rng.NextSingle() * 3f).ToArray());
        var weights = new ExpertWeight[experts];
        try
        {
            for (int expert = 0; expert < experts; expert++)
            {
                byte[] data = CudaNvfp4MatmulTests.Nvfp4Rows(output, width, 901 + expert);
                IntPtr address = Marshal.AllocHGlobal(data.Length);
                weights[expert] = new ExpertWeight(address, width, output, data.Length);
                Marshal.Copy(data, 0, address, data.Length);
                CudaQuantizedOps.PreloadQuantizedWeight(allocator, address, address, Nvfp4, width, output, data.Length);
            }
            var stack = new ExpertStack(weights);
            var graph = new GraphProgramBuilder(record: true);
            long inputBytes = input.ElementCount() * 4, logitsBytes = logits.ElementCount() * 4, scalesBytes = scales.ElementCount() * 4;
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, experts], IntPtr.Zero, stack.Bytes, stack);
            int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, used, rows], IntPtr.Zero, inputBytes);
            int scores = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, logitsBytes);
            int outer = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1, used, rows], IntPtr.Zero, scalesBytes);
            graph.BeginFused(GraphFusion.MoeSelect, [scores], [used, 0]);
            int probabilities = graph.Op(GraphOp.SoftMaxExt, scores);
            int ids = graph.Op(GraphOp.TopK, [probabilities], [used]);
            int table = graph.Op(GraphOp.Reshape, [probabilities], [1, experts, rows]);
            int routeWeights = graph.Op(GraphOp.GetRows, table, ids);
            graph.EndFused([ids, routeWeights]);
            int product = graph.Op(GraphOp.MulMatId, [w, x, ids]);
            if (readProjection) graph.Output(product, (long)rows * used * output);
            graph.BeginFused(GraphFusion.MoeWeightedReduce, [product, routeWeights, outer]);
            int weighted = graph.Op(GraphOp.Mul, graph.Op(GraphOp.Mul, product, outer), routeWeights);
            int sum = -1;
            for (int route = 0; route < used; route++)
            {
                int lane = graph.Op(GraphOp.View, [weighted], [2, output, rows, 1, 1, output * used * 4L, 0, 0, output * route * 4L]);
                sum = route == 0 ? lane : graph.Op(GraphOp.Add, sum, lane);
            }
            sum = graph.Op(GraphOp.Cont, sum);
            graph.EndFused([sum]);
            graph.Output(sum, (long)rows * output);
            GraphProgram program = graph.ToProgram(replayable: false, reorder: false);
            float[][] Run(bool device)
            {
                using var executor = new CudaGraphExecutor(allocator)
                {
                    DeviceNvfp4Prefill = device, DeviceNvfp4ShortPrefill = true, StepSequences = 1,
                    ReduceSortedExpertProducts = device,
                };
                using IGraphPlan plan = executor.Compile(program);
                Assert.True(plan.Run([x, scores, outer], [IntPtr.Zero, IntPtr.Zero, IntPtr.Zero],
                    [inputBytes, logitsBytes, scalesBytes], [input, logits, scales]), plan.LastError);
                Assert.Equal(device ? 1L : 0L, executor.DeviceNvfp4PrefillProducts);
                // Row donation retains its existing 256-route cutoff, including short device plans.
                Assert.Equal(device && !readProjection && rows * used >= 256 ? 1L : 0L, executor.IndexedMoeWeightedReduceRegions);
                return plan.Outputs.Select(value => (float[])value.Clone()).ToArray();
            }
            float[][] expected = Run(false), actual = Run(true);
            for (int i = 0; i < expected.Length; i++) AssertBits(expected[i], actual[i]);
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
    [InlineData(1, 1, false)]
    [InlineData(2, 2, false)]
    [InlineData(8, 8, false)]
    [InlineData(16, 16, false)]
    [InlineData(31, 31, false)]
    [InlineData(2, 1, false)] // The existing activation policy keeps all 16 routes on the old matvec.
    [InlineData(3, 1, true)]
    [InlineData(9, 2, true)]
    [InlineData(17, 1, true)]
    [InlineData(23, 1, true)]
    [InlineData(23, 2, true)]
    [InlineData(31, 2, true)]
    [InlineData(23, 0, false)] // No runtime sequence context: retain the old path.
    public void ShortDevicePrefillKeepsRuntimePolicyAndPureDecodeUnchanged(int rows, int sequences, bool takesShort)
    {
        const int width = 512, output = 144, used = 8, experts = 16;
        var rng = new Random(503);
        using var allocator = new CudaAllocator { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
        Assert.True(allocator.Fp4Kernels?.HasDevicePrefill, "device prefill kernels were not built");
        using var input = new Tensor(allocator, DType.Float32, rows, 1, width);
        using var logits = new Tensor(allocator, DType.Float32, rows, experts);
        input.SetElementsAsFloat(Enumerable.Range(0, rows * width).Select(_ => rng.NextSingle() * 2f - 1f).ToArray());
        // Every chosen expert receives exactly rows inputs: 9 and 17 exercise both matvec cutoffs.
        logits.SetElementsAsFloat(Enumerable.Range(0, rows * experts)
            .Select(i => i % experts < used ? (float)(used - i % experts) : -8f).ToArray());
        long inputBytes = input.ElementCount() * 4, logitsBytes = logits.ElementCount() * 4;
        var weights = new ExpertWeight[experts];
        try
        {
            for (int expert = 0; expert < experts; expert++)
            {
                byte[] data = CudaNvfp4MatmulTests.Nvfp4Rows(output, width, 812 + expert);
                IntPtr address = Marshal.AllocHGlobal(data.Length);
                weights[expert] = new ExpertWeight(address, width, output, data.Length);
                Marshal.Copy(data, 0, address, data.Length);
                CudaQuantizedOps.PreloadQuantizedWeight(allocator, address, address, Nvfp4, width, output, data.Length);
            }
            var stack = new ExpertStack(weights);
            var graph = new GraphProgramBuilder(record: true);
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, experts], IntPtr.Zero, stack.Bytes, stack);
            int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, 1, rows], IntPtr.Zero, inputBytes);
            int scores = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, logitsBytes);
            graph.BeginFused(GraphFusion.MoeSelect, [scores], [used, 0]);
            int probabilities = graph.Op(GraphOp.SoftMaxExt, scores);
            int ids = graph.Op(GraphOp.TopK, [probabilities], [used]);
            int table = graph.Op(GraphOp.Reshape, [probabilities], [1, experts, rows]);
            int routeWeights = graph.Op(GraphOp.GetRows, table, ids);
            graph.EndFused([ids, routeWeights]);
            graph.Output(graph.Op(GraphOp.MulMatId, [w, x, ids]), (long)rows * used * output);
            GraphProgram program = graph.ToProgram(replayable: false, reorder: false);
            float[] Run(bool shortPrefill)
            {
                using var executor = new CudaGraphExecutor(allocator)
                {
                    DeviceNvfp4Prefill = true, DeviceNvfp4ShortPrefill = shortPrefill, StepSequences = sequences,
                };
                using IGraphPlan plan = executor.Compile(program);
                Assert.True(plan.Run([x, scores], [IntPtr.Zero, IntPtr.Zero], [inputBytes, logitsBytes], [input, logits]), plan.LastError);
                Assert.Equal(shortPrefill && takesShort ? 1L : 0L, executor.DeviceNvfp4PrefillProducts);
                return (float[])plan.Outputs[0].Clone();
            }
            float[] expected = Run(false), actual = Run(true);
            Assert.Contains(expected, value => float.IsFinite(value) && value != 0f);
            AssertBits(expected, actual);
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
    [InlineData(512, false, 1, false)]
    [InlineData(512, false, 2, false)]
    [InlineData(2048, true, 1, false)]
    [InlineData(2048, true, 2, false)]
    [InlineData(512, true, 1, true)]
    [InlineData(512, true, 2, true)]
    public void DevicePrefillKeepsEveryExpertDispatchBoundaryAndReplaysChangingRoutes(int width, bool capture, int sequences, bool shortRows)
    {
        const int output = 144, used = 1;
        // Both runtime policies (one sequence: 16 GEMV rows; several: 8), an empty expert,
        // partial tile, and all short/TMA boundaries. In particular 9..16 must remain Q8
        // in the first policy and use FP4 in the second, matching the individual products.
        int[] sizes = shortRows ? [0, 1, 7, 15] : [0, 1, 3, 7, 8, 9, 16, 17, 32, 33, 64, 65, 767, 768, 769];
        int rows = sizes.Sum(), experts = sizes.Length;
        var rng = new Random(8137);
        int[] routes = sizes.SelectMany((count, expert) => Enumerable.Repeat(expert, count)).ToArray();
        rng.Shuffle(routes);
        using var allocator = new CudaAllocator { Nvfp4PromptActivations = Nvfp4PromptActivations.Fp4 };
        Assert.True(allocator.Fp4Kernels?.HasDevicePrefill, "device prefill kernels were not built");
        using var input = new Tensor(allocator, DType.Float32, rows, 1, width);
        using var logits = new Tensor(allocator, DType.Float32, rows, experts);
        float[] inputValues = Enumerable.Range(0, rows * width).Select(_ => rng.NextSingle() * 2f - 1f).ToArray();
        input.SetElementsAsFloat(inputValues);
        ((CudaStorage)input.Storage).EnsureDeviceCurrent();
        long inputBytes = input.ElementCount() * 4, logitsBytes = logits.ElementCount() * 4;
        var weights = new ExpertWeight[experts];
        try
        {
            for (int expert = 0; expert < experts; expert++)
            {
                byte[] data = CudaNvfp4MatmulTests.Nvfp4Rows(output, width, 310 + expert);
                IntPtr address = Marshal.AllocHGlobal(data.Length);
                weights[expert] = new ExpertWeight(address, width, output, data.Length);
                Marshal.Copy(data, 0, address, data.Length);
                CudaQuantizedOps.PreloadQuantizedWeight(allocator, address, address, Nvfp4, width, output, data.Length);
            }
            var stack = new ExpertStack(weights);
            var graph = new GraphProgramBuilder(record: true);
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, experts], IntPtr.Zero, stack.Bytes, stack);
            int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, 1, rows], IntPtr.Zero, inputBytes);
            int scores = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [experts, rows], IntPtr.Zero, logitsBytes);
            graph.BeginFused(GraphFusion.MoeSelect, [scores], [used, 0]);
            int probabilities = graph.Op(GraphOp.SoftMaxExt, scores);
            int ids = graph.Op(GraphOp.TopK, [probabilities], [used]);
            int table = graph.Op(GraphOp.Reshape, [probabilities], [1, experts, rows]);
            int routeWeights = graph.Op(GraphOp.GetRows, table, ids);
            graph.EndFused([ids, routeWeights]);
            graph.Output(graph.Op(GraphOp.MulMatId, [w, x, ids]), (long)rows * output);
            graph.Output(graph.Op(GraphOp.MulMatId, [w, x, ids]), (long)rows * output);
            GraphProgram program = graph.ToProgram(replayable: true, reorder: false);
            void Load(int step)
            {
                float[] values = new float[rows * experts];
                Array.Fill(values, -8f);
                for (int row = 0; row < rows; row++)
                    values[row * experts + (step == 2 ? 0 : (routes[row] + step) % experts)] = 8f;
                logits.SetElementsAsFloat(values);
                ((CudaStorage)logits.Storage).EnsureDeviceCurrent();
            }
            bool Run(IGraphPlan plan) => plan.Run([x, scores], [IntPtr.Zero, IntPtr.Zero], [inputBytes, logitsBytes], [input, logits]);
            var expected = new List<float[]>();
            using (var reference = new CudaGraphExecutor(allocator)
                { DeviceNvfp4Prefill = false, GroupedNvfp4Experts = false, StepSequences = sequences })
            using (IGraphPlan plan = reference.Compile(program))
            {
                Assert.Equal(sequences == 1 ? 16 : 8, allocator.Nvfp4MatvecRows);
                for (int step = 0; step < 3; step++)
                {
                    Load(step);
                    Assert.True(Run(plan), plan.LastError);
                    expected.Add((float[])plan.Outputs[0].Clone());
                }
            }
            using var executor = new CudaGraphExecutor(allocator)
                { DeviceNvfp4Prefill = true, DeviceNvfp4ShortPrefill = shortRows, StepSequences = sequences };
            Assert.Equal(sequences == 1 ? 16 : 8, allocator.Nvfp4MatvecRows);
            using IGraphPlan candidate = executor.Compile(program);
            for (int step = 0; step < 3; step++)
            {
                Load(step);
                Assert.True(Run(candidate), candidate.LastError);
                AssertBits(expected[step], candidate.Outputs[0]);
                AssertBits(expected[step], candidate.Outputs[1]);
            }
            Assert.Equal(6L, executor.DeviceNvfp4PrefillProducts);
            Assert.Equal(3L, executor.DeviceNvfp4PrefillPlans);
            Assert.Equal(3L, executor.DeviceNvfp4PrefillInputReuses);
            if (!capture) return;
            Load(0);
            using var cache = new CudaPrefillGraphCache(allocator);
            var tensors = (IGraphTensorOutputs)candidate;
            tensors.KeepTensors = true;
            const string key = "device expert prefill";
            Assert.True(cache.BeginCapture(key));
            try
            {
                Assert.True(Run(candidate), candidate.LastError);
                using Tensor first = tensors.TakeOutput(0);
                using Tensor second = tensors.TakeOutput(1);
                Assert.True(cache.EndCaptureAndLaunch(key, logits, [input, first, second]));
                AssertBits(expected[0], first.GetElementsAsFloat(expected[0].Length));
                for (int step = 1; step < 3; step++)
                {
                    Load(step);
                    cache.Replay(key);
                    ((CudaStorage)first.Storage).MarkDeviceModified();
                    ((CudaStorage)second.Storage).MarkDeviceModified();
                    AssertBits(expected[step], first.GetElementsAsFloat(expected[step].Length));
                    AssertBits(expected[step], second.GetElementsAsFloat(expected[step].Length));
                }
            }
            finally { cache.AbortCapture(key); }
            Assert.Equal(1L, cache.CaptureCount);
            Assert.Equal(2L, cache.ReplayCount);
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
}
