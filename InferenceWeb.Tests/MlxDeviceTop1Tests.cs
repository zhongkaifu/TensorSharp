// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Diagnostics;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.MLX;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class MlxDeviceTop1Tests(ITestOutputHelper output)
{
    [MlxTheory]
    [InlineData(211)]
    [InlineData(4097)]
    [InlineData(151936)]
    [InlineData(248320)]
    public void DeviceIdsPreserveTopKAndGreedySamplerOrdering(int columns)
    {
        const int rows = 6;
        var logits = new float[rows * columns];
        Array.Fill(logits, -3f);
        void Set(int row, int col, float value) => logits[row * columns + col] = value;
        Set(0, 7, 9f);
        Set(0, columns - 1, 9f);
        Set(1, 8, -0f);
        Set(1, columns - 1, 0f);
        Set(2, 0, float.NaN);
        Set(2, columns - 1, 5f);
        Array.Fill(logits, float.NaN, 3 * columns, columns);
        Set(3, columns - 1, float.NegativeInfinity);
        Array.Fill(logits, float.NaN, 4 * columns, columns);
        Set(5, 11, float.PositiveInfinity);
        Set(5, columns - 1, float.PositiveInfinity);

        using var allocator = new MlxAllocator();
        using var input = new Tensor(allocator, DType.Float32, rows, columns);
        input.SetElementsAsFloat(logits);
        using var env = new NativeEnvScope();
        env.Set("TS_MLX_DEVICE_GREEDY", "1");
        var executor = new MlxGraphExecutor(allocator);
        Assert.True(executor.Capabilities.GreedyIdOutputs);
        Assert.True(executor.Capabilities.GreedyPromptIds);
        Assert.False(executor.Capabilities.GreedyIdSuppression);
        Assert.False(executor.Capabilities.DeviceDraftTopK);

        var graph = new GraphProgramBuilder(record: true);
        int source = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [columns, rows], IntPtr.Zero, logits.LongLength * sizeof(float));
        graph.Output(graph.Op(GraphOp.Cont, [graph.Op(GraphOp.TopK, [source], [1, 1])]), rows);
        graph.Output(graph.Op(GraphOp.TopK, [source], [1]), rows);
        using IGraphPlan plan = executor.Compile(graph.ToProgram(replayable: false, reorder: false));
        Run(plan, source, input);
        Assert.Equal(new float[] { 7, 8, 0, 0, 0, 11 }, plan.Outputs[0].ToArray());
        Assert.Equal(new float[] { 7, 8, columns - 1, columns - 1, 0, 11 }, plan.Outputs[1].ToArray());
    }

    [MlxTheory]
    [InlineData(1, 151936)]
    [InlineData(16, 248320)]
    public void DeviceAndHostPickTheSameIdFromProducedLogits(int rows, int columns)
    {
        int count = rows * columns;
        var random = new Random(3230);
        var logits = new float[count];
        for (int i = 0; i < count; i++) logits[i] = random.NextSingle() - 0.5f;

        using var allocator = new MlxAllocator();
        using var input = new Tensor(allocator, DType.Float32, rows, columns);
        input.SetElementsAsFloat(logits);
        var graph = new GraphProgramBuilder(record: true);
        int source = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [columns, rows], IntPtr.Zero, logits.LongLength * sizeof(float));
        int product = graph.Op(GraphOp.Scale, [source], fp: [2f]);
        graph.Output(graph.Op(GraphOp.TopK, [product], [1, 1]), rows);
        GraphProgram program = graph.ToProgram(replayable: false, reorder: false);
        using var env = new NativeEnvScope();
        (float[] Ids, double Milliseconds) Measure(string enabled)
        {
            env.Set("TS_MLX_DEVICE_GREEDY", enabled);
            var executor = new MlxGraphExecutor(allocator);
            Assert.Equal(enabled == "1", executor.Capabilities.GreedyIdOutputs);
            using IGraphPlan plan = executor.Compile(program);
            for (int i = 0; i < 3; i++) Run(plan, source, input);
            var stopwatch = Stopwatch.StartNew();
            const int iterations = 25;
            for (int i = 0; i < iterations; i++) Run(plan, source, input);
            return (plan.Outputs[0].ToArray(), stopwatch.Elapsed.TotalMilliseconds / iterations);
        }

        var host = Measure("0");
        var device = Measure("1");
        Assert.Equal(host.Ids, device.Ids);
        output.WriteLine($"{rows}x{columns} produced logits, host {host.Milliseconds:F3} ms, device {device.Milliseconds:F3} ms");
    }

    private static void Run(IGraphPlan plan, int source, Tensor input)
        => Assert.True(plan.Run([source], [IntPtr.Zero], [input.ElementCount() * sizeof(float)], [input]), plan.LastError);
}
