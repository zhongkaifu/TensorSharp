// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaBatchedPleConvTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2, 128)]
    [InlineData(16, 256)]
    public void BatchedDilatedConvAdvancesEachSequenceHistory(int rows, int width)
    {
        const int taps = 4;
        int dilation = width == 128 ? 2 : 3;
        int history = (taps - 1) * dilation;
        const long f = sizeof(float);
        // The small-history case has no ordinary graph consumer of its state. Each replay's output
        // still proves the custom convolution used the right history and retained it for the next step.
        bool readState = width * history * f >= 4096;
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        var graph = new GgmlGraph(128, replayable: true);
        var pins = new List<GCHandle>();
        var states = new nint[rows];
        nint Pin(Array values)
        {
            GCHandle handle = GCHandle.Alloc(values, GCHandleType.Pinned);
            pins.Add(handle);
            return handle.AddrOfPinnedObject();
        }

        try
        {
            var normalized = new float[width * rows];
            var gated = new float[normalized.Length];
            var stream = new float[normalized.Length];
            var output = new float[normalized.Length];
            var weight = new float[taps * width];
            var expectedHistory = new float[rows][];
            var readHistory = new float[rows][];
            var inputs = new int[4 + rows];
            var random = new Random(105);
            void Refill(float[] values)
            {
                for (int i = 0; i < values.Length; i++) values[i] = random.NextSingle() - 0.5f;
            }
            Refill(weight);
            for (int i = 0; i < 3; i++)
                inputs[i] = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [width, rows], 0, output.LongLength * f);
            inputs[3] = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [width, taps], Pin(weight), weight.LongLength * f);
            for (int s = 0; s < rows; s++)
            {
                var initial = new float[history * width];
                Refill(initial);
                expectedHistory[s] = (float[])initial.Clone();
                readHistory[s] = new float[initial.Length];
                states[s] = Pin(initial);
                inputs[s + 4] = graph.Leaf(GgmlLeafRole.State, GgmlType.F32, [width, history], states[s], initial.LongLength * f);
            }
            Assert.True(graph.FusedBegin((int)GraphFusion.BatchedPleConv, inputs, [dilation], []));
            int result = graph.Op(GgmlGraphOp.Add, inputs[1], inputs[2]);
            graph.FusedEnd([result]);
            graph.Output(result, Pin(output), output.LongLength * f);
            if (readState)
                for (int s = 0; s < rows; s++)
                    graph.Output(inputs[s + 4], Pin(readHistory[s]), readHistory[s].LongLength * f);

            int[] runInputs = [inputs[0], inputs[1], inputs[2]];
            nint[] buffers = [Pin(normalized), Pin(gated), Pin(stream)];
            long[] sizes = [output.LongLength * f, output.LongLength * f, output.LongLength * f];
            for (int replay = 0; replay <= history + 2; replay++)
            {
                Refill(normalized);
                Refill(gated);
                Refill(stream);
                Assert.True(graph.Run(runInputs, buffers, sizes), GgmlBasicOps.LastNativeError());
                for (int s = 0; s < rows; s++)
                {
                    var past = expectedHistory[s];
                    for (int col = 0; col < width; col++)
                    {
                        int cell = s * width + col;
                        float sum = past[col] * weight[col];
                        for (int tap = 1; tap < taps - 1; tap++)
                            sum += past[tap * dilation * width + col] * weight[tap * width + col];
                        sum += normalized[cell] * weight[(taps - 1) * width + col];
                        float expected = stream[cell] + (gated[cell] + sum / (1f + MathF.Exp(-sum)));
                        Assert.InRange(MathF.Abs(expected - output[cell]), 0f, 1e-6f);
                    }
                    Array.Copy(past, width, past, 0, past.Length - width);
                    Array.Copy(normalized, s * width, past, past.Length - width, width);
                    if (readState) Assert.True(past.AsSpan().SequenceEqual(readHistory[s]), $"slot {s}, replay {replay}");
                }
            }
        }
        finally
        {
            graph.Dispose();
            foreach (nint s in states)
                if (s != 0) GgmlBasicOps.InvalidateHostBuffer(s);
            foreach (var pin in pins) pin.Free();
        }
    }
}
