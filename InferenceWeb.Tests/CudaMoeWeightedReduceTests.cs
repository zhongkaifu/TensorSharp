// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Runtime.InteropServices;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class CudaMoeWeightedReduceTests
{
    [CudaTheory]
    [InlineData(97, 1, 1, true)]
    [InlineData(97, 1, 7, true)]
    [InlineData(129, 3, 5, true)]
    [InlineData(2048, 8, 37, true)]
    [InlineData(127, 8, 64, false)]
    public void WeightedReduceMatchesSeparateOperations(int width, int routes, int rows, bool hasScales)
    {
        var random = new Random(901 + routes);
        var down = new float[width * routes * rows];
        var weights = new float[routes * rows];
        var scales = new float[routes * rows];
        for (int i = 0; i < down.Length; i++) down[i] = random.NextSingle() * 8f - 4f;
        for (int i = 0; i < weights.Length; i++)
        {
            weights[i] = random.NextSingle() + 0.1f;
            scales[i] = random.NextSingle() * 4f + 0.1f;
        }
        for (int route = 0; route < routes; route++)
        {
            // Preserve the first product's negative zero, and keep cancellation in route order.
            down[route * width] = -0.0f;
            down[route * width + 1] = route == 0 ? 1e20f : route == 1 ? -1e20f : float.Epsilon;
            weights[route] = scales[route] = 1f;
        }

        using var allocator = new CudaAllocator();
        float[] expected = Run(allocator, down, weights, scales, width, routes, rows, hasScales, fused: false);
        float[] actual = Run(allocator, down, weights, scales, width, routes, rows, hasScales, fused: true);
        Assert.Equal(int.MinValue, BitConverter.SingleToInt32Bits(actual[0]));
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                Assert.Fail($"Index {i}: separate operations returned {expected[i]:R}, fused returned {actual[i]:R}.");
    }

    private static float[] Run(CudaAllocator allocator, float[] down, float[] weights, float[] scales, int width, int routes,
        int rows, bool hasScales, bool fused)
    {
        const long floatBytes = sizeof(float);
        long downBytes = down.LongLength * floatBytes, weightBytes = weights.LongLength * floatBytes;
        var graph = new GraphProgramBuilder(record: true);
        int input = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width, routes, rows], IntPtr.Zero, downBytes);
        int routing = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1, routes, rows], IntPtr.Zero, weightBytes);
        int outer = hasScales ? graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1, routes, rows], IntPtr.Zero, weightBytes) : -1;
        if (fused) graph.BeginFused(GraphFusion.MoeWeightedReduce, hasScales ? [input, routing, outer] : [input, routing]);
        int projection = hasScales ? graph.Op(GraphOp.Mul, input, outer) : input;
        int weighted = graph.Op(GraphOp.Mul, projection, routing);
        long rowBytes = width * floatBytes;
        int result = -1;
        for (int route = 0; route < routes; route++)
        {
            int view = graph.Op(GraphOp.View, [weighted], [2, width, rows, 1, 1, rowBytes * routes, 0, 0, rowBytes * route]);
            result = route == 0 ? view : graph.Op(GraphOp.Add, result, view);
        }
        result = graph.Op(GraphOp.Cont, result);
        if (fused) graph.EndFused([result]);
        graph.Output(result, (long)width * rows);

        using var executor = new CudaGraphExecutor(allocator);
        using IGraphPlan plan = executor.Compile(graph.ToProgram(replayable: true, reorder: false));
        GCHandle hd = GCHandle.Alloc(down, GCHandleType.Pinned), hw = GCHandle.Alloc(weights, GCHandleType.Pinned),
            hs = GCHandle.Alloc(scales, GCHandleType.Pinned);
        try
        {
            int[] nodes = hasScales ? [input, routing, outer] : [input, routing];
            IntPtr[] pointers = hasScales ? [hd.AddrOfPinnedObject(), hw.AddrOfPinnedObject(), hs.AddrOfPinnedObject()]
                : [hd.AddrOfPinnedObject(), hw.AddrOfPinnedObject()];
            long[] bytes = hasScales ? [downBytes, weightBytes, weightBytes] : [downBytes, weightBytes];
            Assert.True(plan.Run(nodes, pointers, bytes), plan.LastError);
            // A single input row drops the trailing singleton in its [1, routes, rows] graph shape.
            Assert.Equal(fused && rows > 1 ? 1 : 0, executor.MoeWeightedReduceRegions);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            hd.Free();
            hw.Free();
            hs.Free();
        }
    }
}
