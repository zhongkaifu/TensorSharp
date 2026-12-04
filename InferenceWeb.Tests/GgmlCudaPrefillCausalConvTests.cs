// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaPrefillCausalConvTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(3, 0)]
    [InlineData(4, 7)]
    public void PromptConvolutionMatchesF32FallbackAndAdvancesRetainedHistory(int taps, int padding)
    {
        const int channels = 512, firstChunk = 35, secondChunk = 65;
        int pitch = channels + padding, historyRows = taps - 1;
        var random = new Random(42);
        float[] RandomValues(int count)
        {
            var values = new float[count];
            for (int i = 0; i < count; i++)
                values[i] = random.NextSingle() - 0.5f;
            return values;
        }

        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        float[] initial = RandomValues(historyRows * channels);
        float[] weight = RandomValues(taps * channels);
        var baselineState = GCHandle.Alloc((float[])initial.Clone(), GCHandleType.Pinned);
        var directState = GCHandle.Alloc((float[])initial.Clone(), GCHandleType.Pinned);
        var weightHandle = GCHandle.Alloc(weight, GCHandleType.Pinned);
        nint baseline = baselineState.AddrOfPinnedObject(), direct = directState.AddrOfPinnedObject();
        try
        {
            foreach (int rows in new[] { firstChunk, secondChunk })
            {
                float[] input = RandomValues(rows * pitch);
                var expected = Run(input, channels, pitch, rows, taps, baseline, weightHandle.AddrOfPinnedObject());
                var actual = Run(input, channels, pitch, rows, taps, direct, weightHandle.AddrOfPinnedObject(),
                    requestRegion: true, served: true);
                Assert.Equal(expected.Output, actual.Output);
                Assert.Equal(expected.History, actual.History);
                for (int c = 0; c < channels; c++)
                    for (int h = 0; h < historyRows; h++)
                        Assert.Equal(input[(rows - historyRows + h) * pitch + c], actual.History[c * historyRows + h]);
            }
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(baseline);
            GgmlBasicOps.InvalidateHostBuffer(direct);
            GgmlBasicOps.InvalidateHostBuffer(weightHandle.AddrOfPinnedObject());
            baselineState.Free();
            directState.Free();
            weightHandle.Free();
        }
    }

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(35, true)]
    [InlineData(16, false)]
    public void UnsupportedGraphRunsOrdinaryConvolution(int rows, bool replayable)
    {
        const int channels = 128, taps = 4;
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var initial = new float[channels * (taps - 1)];
        var weights = new float[channels * taps];
        var input = new float[channels * rows];
        Array.Fill(initial, 0.25f);
        Array.Fill(weights, -0.5f);
        Array.Fill(input, -0.125f);
        var state = GCHandle.Alloc(initial, GCHandleType.Pinned);
        var weight = GCHandle.Alloc(weights, GCHandleType.Pinned);
        try
        {
            var actual = Run(input, channels, channels, rows, taps, state.AddrOfPinnedObject(), weight.AddrOfPinnedObject(),
                requestRegion: true, replayable: replayable);
            Assert.All(actual.History, value => Assert.Equal(-0.125f, value));
            Assert.InRange(actual.Output[0], -0.133f, -0.131f);
        }
        finally
        {
            GgmlBasicOps.InvalidateHostBuffer(weight.AddrOfPinnedObject());
            state.Free();
            weight.Free();
        }
    }

    private static unsafe (float[] Output, float[] History) Run(float[] input, int channels, int pitch, int rows, int taps,
        nint state, nint weights, bool requestRegion = false, bool served = false, bool replayable = false)
    {
        const long f = sizeof(float);
        int historyRows = taps - 1;
        var output = new float[channels * rows];
        var next = new float[channels * historyRows];
        using var graph = new GgmlGraph(128, replayable: replayable);
        graph.MarkBackendFusions();
        int x = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [pitch, rows], 0, input.LongLength * f);
        int projected = pitch == channels ? x : graph.Op(GgmlGraphOp.View, [x], [2, channels, rows, 1, 1, pitch * f, 0, 0, 0]);
        int history = graph.Leaf(GgmlLeafRole.State, GgmlType.F32, [historyRows, channels], state, next.LongLength * f);
        int weight = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [taps, channels], weights, (long)channels * taps * f);
        if (requestRegion)
            Assert.Equal(served, graph.FusedBegin((int)GraphFusion.PrefillCausalConvSilu, [projected, history, weight], [], []));
        int convInput = graph.Op(GgmlGraphOp.Concat, [history, graph.Op(GgmlGraphOp.Transpose, projected)], [0]);
        int result = graph.Op(GgmlGraphOp.Silu, graph.Op(GgmlGraphOp.SsmConv, convInput, weight));
        int tail = graph.Op(GgmlGraphOp.View, [convInput], [2, historyRows, channels, 1, 1, (historyRows + rows) * f, 0, 0, rows * f]);
        if (requestRegion)
            graph.FusedEnd([result, tail]);

        int copy = graph.Op(GgmlGraphOp.Cpy, tail, history);
        graph.Effect(copy);
        fixed (float* source = input, outputData = output, nextData = next)
        {
            graph.Output(result, (nint)outputData, output.LongLength * f);
            graph.Output(copy, (nint)nextData, next.LongLength * f);
            Assert.True(graph.Run([x], [(nint)source], [input.LongLength * f]), GgmlBasicOps.LastNativeError());
        }
        return (output, next);
    }
}
