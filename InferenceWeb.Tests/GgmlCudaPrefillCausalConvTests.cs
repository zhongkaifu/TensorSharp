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
    [InlineData(3, 0, 0)]
    [InlineData(4, 7, 0)]
    [InlineData(3, 7, 2)]
    [InlineData(4, 0, 2)]
    public void PromptConvolutionMatchesF32FallbackAndAdvancesRetainedHistory(int taps, int padding, int normalizedHeads)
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
                var expected = Run(input, channels, pitch, rows, taps, baseline, weightHandle.AddrOfPinnedObject(), normalizedHeads);
                var actual = Run(input, channels, pitch, rows, taps, direct, weightHandle.AddrOfPinnedObject(), normalizedHeads,
                    requestRegion: true, served: true);
                Assert.Equal(expected.Output, actual.Output);
                Assert.Equal(expected.Normalized, actual.Normalized);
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

    private static unsafe (float[] Output, float[] History, float[] Normalized) Run(float[] input, int channels, int pitch,
        int rows, int taps, nint state, nint weights, int normalizedHeads = 0, bool requestRegion = false,
        bool served = false, bool replayable = false)
    {
        const long f = sizeof(float);
        const int width = 128;
        const float eps = 1e-6f;
        int historyRows = taps - 1;
        int prefix = normalizedHeads * width;
        var output = new float[(channels - prefix) * rows];
        var normalized = new float[prefix * rows];
        var next = new float[channels * historyRows];
        using var graph = new GgmlGraph(128, replayable: replayable);
        graph.MarkBackendFusions();
        int x = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [pitch, rows], 0, input.LongLength * f);
        int projected = pitch == channels ? x : graph.Op(GgmlGraphOp.View, [x], [2, channels, rows, 1, 1, pitch * f, 0, 0, 0]);
        int history = graph.Leaf(GgmlLeafRole.State, GgmlType.F32, [historyRows, channels], state, next.LongLength * f);
        int weight = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [taps, channels], weights, (long)channels * taps * f);
        if (requestRegion)
            Assert.Equal(served, graph.FusedBegin((int)GraphFusion.PrefillCausalConvSilu, [projected, history, weight],
                prefix > 0 ? [normalizedHeads] : [], prefix > 0 ? [eps] : []));
        int convInput = graph.Op(GgmlGraphOp.Concat, [history, graph.Op(GgmlGraphOp.Transpose, projected)], [0]);
        int result = graph.Op(GgmlGraphOp.Silu, graph.Op(GgmlGraphOp.SsmConv, convInput, weight));
        int tail = graph.Op(GgmlGraphOp.View, [convInput], [2, historyRows, channels, 1, 1, (historyRows + rows) * f, 0, 0, rows * f]);
        int norm = -1;
        if (prefix > 0)
        {
            int headView = graph.Op(GgmlGraphOp.View, [result], [3, width, normalizedHeads, rows, 1, width * f, channels * f, 0, 0]);
            norm = graph.Op(GgmlGraphOp.Scale, [graph.Op(GgmlGraphOp.RmsNorm, [headView], [], [eps / width])], [], [1.0f / MathF.Sqrt(width)]);
            result = graph.Op(GgmlGraphOp.Cont,
                graph.Op(GgmlGraphOp.View, [result], [2, channels - prefix, rows, 1, 1, channels * f, 0, 0, prefix * f]));
        }
        if (requestRegion)
            graph.FusedEnd(prefix > 0 ? [result, tail, norm] : [result, tail]);

        int copy = graph.Op(GgmlGraphOp.Cpy, tail, history);
        graph.Effect(copy);
        fixed (float* source = input, outputData = output, nextData = next, normData = normalized)
        {
            graph.Output(result, (nint)outputData, output.LongLength * f);
            graph.Output(copy, (nint)nextData, next.LongLength * f);
            if (norm >= 0) graph.Output(norm, (nint)normData, normalized.LongLength * f);
            Assert.True(graph.Run([x], [(nint)source], [input.LongLength * f]), GgmlBasicOps.LastNativeError());
        }
        return (output, next, normalized);
    }
}
