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

public sealed class CudaNvfp4GroupedExpertsTests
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
    [InlineData(1)]
    [InlineData(2)]
    public void MixedExpertSizesMatchIndividualProductsBitForBit(int inputRowsPerToken)
    {
        const int width = 2048, output = 144, used = 2;
        int[] sizes = [0, 3, 23, 41, 65, 91, 130, 773];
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
            var graph = new GraphProgramBuilder(record: true);
            int w = graph.Leaf(GraphLeafRole.Weight, Nvfp4, [width, output, stack.Ne2], IntPtr.Zero, stack.Bytes, stack);
            int x = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, inputRowsPerToken, tokens], IntPtr.Zero,
                activations.LongLength * sizeof(float));
            int r = graph.Leaf(GraphLeafRole.Input, GraphFormat.I32, [used, tokens], IntPtr.Zero, routes.LongLength * sizeof(int));
            graph.Output(graph.Op(GraphOp.MulMatId, [w, x, r]), (long)total * output);
            GraphProgram program = graph.ToProgram(replayable: false, reorder: false);

            float[] Run(bool grouped)
            {
                using var executor = new CudaGraphExecutor(allocator) { GroupedNvfp4Experts = grouped };
                using IGraphPlan plan = executor.Compile(program);
                Assert.True(plan.Run([x, r], [IntPtr.Zero, IntPtr.Zero], [activations.LongLength * sizeof(float), routes.LongLength * sizeof(int)],
                    [input, ids]), plan.LastError);
                Assert.Equal(grouped ? 1L : 0L, executor.GroupedNvfp4ExpertProducts);
                return (float[])plan.Outputs[0].Clone();
            }

            float[] expected = Run(false), actual = Run(true);
            Assert.Contains(expected, value => float.IsFinite(value) && value != 0f);
            for (int i = 0; i < expected.Length; i++)
                if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                    Assert.Fail($"route {i / output}, expert {routes[i / output]}, column {i % output}: {expected[i]:R} vs {actual[i]:R}");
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
