// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp;
using TensorSharp.Graph;
using TensorSharp.MLX;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class MlxGraphTopKTests
{
    [MlxTheory]
    [InlineData(1, 2051, 2051, false)]
    [InlineData(3, 8193, 8193, true)]
    [InlineData(65, 4097, 512, false)]
    [InlineData(17, 524289, 4, false)]
    public void TopKMatchesHostOrderingAndPreservesShape(int rows, int columns, int k, bool strided)
    {
        float nan = BitConverter.Int32BitsToSingle(0x7fc00001);
        float negativeNan = BitConverter.Int32BitsToSingle(unchecked((int)0xff800003));
        float[] special =
        [
            nan, float.NegativeInfinity, -0f, float.Epsilon, -1f, 0f, float.PositiveInfinity,
            -float.Epsilon, negativeNan, 1f, float.PositiveInfinity, 0f, -0f,
        ];
        var values = new float[rows * columns];
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                values[row * columns + column] = (row % 4) switch
                {
                    1 => (column & 1) == 0 ? nan : negativeNan,
                    2 => float.NegativeInfinity,
                    _ => special[(column + row) % special.Length],
                };
        var expected = new int[rows * k];
        TensorGraphExecutor.TopKRows(values, rows, columns, k, expected);

        int stride = columns + (strided ? 7 : 0);
        const int left = 3;
        using var allocator = new MlxAllocator();
        using var input = new Tensor(allocator, DType.Float32, rows, stride);
        if (strided)
        {
            var backing = new float[rows * stride];
            for (int row = 0; row < rows; row++)
                Array.Copy(values, row * columns, backing, row * stride + left, columns);
            input.SetElementsAsFloat(backing);
        }
        else input.SetElementsAsFloat(values);

        var graph = new GraphProgramBuilder(record: true);
        long bytes = input.ElementCount() * sizeof(float);
        int source = graph.Leaf(GraphLeafRole.Input, GraphFormat.F32, [stride, rows], IntPtr.Zero, bytes);
        int scores = !strided ? source : graph.Op(GraphOp.View, [source],
            [2, columns, rows, 1, 1, stride * sizeof(float), 0, 0, left * sizeof(float)]);
        int ids = graph.Op(GraphOp.TopK, [scores], [k]);
        graph.Output(ids, rows * k);
        if (rows == 1)
            graph.Output(graph.Op(GraphOp.TopKMask, [scores, ids, scores], [1, 0, 0]), columns);
        var executor = new MlxGraphExecutor(allocator) { DeviceTopKAndMask = true };
        using IGraphPlan plan = executor.Compile(graph.ToProgram(replayable: true, reorder: false));
        var outputs = (IGraphTensorOutputs)plan;
        outputs.KeepTensors = true;
        Assert.True(plan.Run([source], [IntPtr.Zero], [bytes], [input]), plan.LastError);
        using Tensor selected = outputs.TakeOutput(0);
        long[] expectedShape = rows == 1 ? [k] : [rows, k];
        Assert.Equal(expectedShape, selected.Sizes.ToArray());
        Assert.Equal(expected, selected.GetElementsAsInt(expected.Length));
        Assert.Equal(1L, executor.DeviceTopKOps);
        if (rows == 1)
        {
            using Tensor mask = outputs.TakeOutput(1);
            AssertBitwise(values, mask.GetElementsAsFloat(columns));
            Assert.Equal(1L, executor.DeviceTopKMaskOps);
        }
    }

    [MlxTheory]
    [InlineData(false, false, false, false)]
    [InlineData(true, true, true, false)]
    [InlineData(true, false, true, true)]
    [InlineData(false, true, false, true)]
    public void TopKMaskMatchesHostWithOptionalInputsAndDuplicateCells(bool scores, bool blocks, bool extra, bool half)
    {
        const int width = 16387, rows = 3, maskRows = 2, top = 8, scoreColumns = 6, blockCount = 5, cells = 4, extras = 4;
        float maskedNaN = BitConverter.Int32BitsToSingle(0x7fc12345);
        float[] maskPattern = [0f, -0f, -1.5f, 12.25f, float.NegativeInfinity, float.PositiveInfinity, maskedNaN, float.Epsilon];
        float[] maskValues = Enumerable.Range(0, maskRows * width).Select(index => maskPattern[index % maskPattern.Length]).ToArray();
        int[] picks = [0, 1, 2, 3, 3, -1, width - 1, int.MaxValue];
        float[] scoreValues = [float.NegativeInfinity, float.NaN, float.PositiveInfinity, 0f, -1f, -0f];
        int[] blockValues =
        [
            0, 1, 16384, 16384,
            6, 16382, 16386, -1,
            2, 16384, width, -4,
            7, 16384, 16385, 16385,
            0, 0, 0, 0,
        ];
        int[] extraValues = [0, 16384, 16386, -1, 4, 16382, 16385, width, -7, 5, 7, 16385];
        using var allocator = new MlxAllocator();
        using var mask = new Tensor(allocator, half ? DType.Float16 : DType.Float32, maskRows, width);
        using var selected = new Tensor(allocator, DType.Int32, rows, top);
        using var score = new Tensor(allocator, DType.Float32, rows, scoreColumns);
        using var block = new Tensor(allocator, DType.Int32, blockCount, cells);
        using var tail = new Tensor(allocator, DType.Int32, rows, extras);
        mask.SetElementsAsFloat(maskValues);
        selected.SetElementsAsInt(Enumerable.Range(0, rows).SelectMany(row => picks.Skip(row).Concat(picks.Take(row))).ToArray());
        score.SetElementsAsFloat(Enumerable.Range(0, rows).SelectMany(row => scoreValues.Skip(row).Concat(scoreValues.Take(row))).ToArray());
        block.SetElementsAsInt(blockValues);
        tail.SetElementsAsInt(extraValues);

        var graph = new GraphProgramBuilder(record: true);
        var inputs = new List<int>();
        var tensors = new List<Tensor>();
        var bytes = new List<long>();
        void Input(Tensor tensor, int format, int cols, int count)
        {
            long nbytes = tensor.ElementCount() * (format == GraphFormat.F16 ? sizeof(ushort) : sizeof(int));
            inputs.Add(graph.Leaf(GraphLeafRole.Input, format, [cols, count], IntPtr.Zero, nbytes));
            tensors.Add(tensor);
            bytes.Add(nbytes);
        }

        Input(mask, half ? GraphFormat.F16 : GraphFormat.F32, width, maskRows);
        Input(selected, GraphFormat.I32, top, rows);
        if (scores) Input(score, GraphFormat.F32, scoreColumns, rows);
        if (blocks) Input(block, GraphFormat.I32, cells, blockCount);
        if (extra) Input(tail, GraphFormat.I32, extras, rows);
        graph.Output(graph.Op(GraphOp.TopKMask, inputs.ToArray(), [scores ? 1 : 0, blocks ? 1 : 0, extra ? 1 : 0]), rows * width);
        GraphProgram program = graph.ToProgram(replayable: true, reorder: false);

        float[] Evaluate(bool device)
        {
            var executor = new MlxGraphExecutor(allocator) { DeviceTopKAndMask = device };
            using IGraphPlan plan = executor.Compile(program);
            Assert.True(plan.Run(inputs.ToArray(), new IntPtr[inputs.Count], bytes.ToArray(), tensors.ToArray()), plan.LastError);
            Assert.Equal(device ? 1L : 0L, executor.DeviceTopKMaskOps);
            return plan.Outputs[0].ToArray();
        }

        AssertBitwise(Evaluate(false), Evaluate(true));
    }

    private static void AssertBitwise(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                Assert.Fail($"Mask index {i} differs: {expected[i]:R} versus {actual[i]:R}.");
    }
}
