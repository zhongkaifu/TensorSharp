// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Buffers.Binary;
using TensorSharp;
using TensorSharp.GGML;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaPackedGdnProjectionTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(256)]
    [InlineData(690)]
    [InlineData(1024)]
    public unsafe void PackedQ8ProductMatchesTheFourSlicesAtPrefillWidths(int rows)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int inner = 2048;
        const int blockBytes = 34;
        const int rowBytes = inner / 32 * blockBytes;
        int[] widths = [8192, 4096, 32, 32];
        const int channels = 8192 + 4096 + 32 + 32;
        var rng = new Random(404);
        var weights = new byte[channels * rowBytes];
        rng.NextBytes(weights);
        for (int block = 0; block < weights.Length / blockBytes; block++)
        {
            var scale = (System.Half)(0.001f + (block % 7) * 0.0001f);
            BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(block * blockBytes, sizeof(ushort)),
                BitConverter.HalfToUInt16Bits(scale));
        }

        var x = new float[inner * rows];
        for (int i = 0; i < x.Length; i++)
            x[i] = rng.NextSingle() - 0.5f;

        // Product tiling may change FP32 addition order. Weight and activation formats
        // must stay the same, with each contiguous result matching its original projection.
        using var graph = new GgmlGraph(128, replayable: false);
        graph.MarkBackendFusions();
        var expected = new float[channels * rows];
        var packed = new float[expected.Length];
        fixed (float* input = x, slices = expected, joined = packed)
        fixed (byte* weightData = weights)
        {
            nint weightKey = (nint)weightData;
            try
            {
                int weight = graph.Leaf(GgmlLeafRole.Weight, GgmlType.Q8_0, [inner, channels], weightKey, weights.LongLength);
                int inputLeaf = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [inner, rows], 0, x.LongLength * sizeof(float));
                int first = 0;
                foreach (int width in widths)
                {
                    int block = graph.Op(GgmlGraphOp.View, [weight],
                        [2, inner, width, 1, 1, rowBytes, 0, 0, (long)first * rowBytes]);
                    int part = graph.Op(GgmlGraphOp.MulMat, block, inputLeaf);
                    graph.Output(part, (nint)(slices + (long)first * rows), (long)rows * width * sizeof(float));
                    first += width;
                }
                int oneProduct = graph.Op(GgmlGraphOp.MulMat, weight, inputLeaf);
                graph.Output(oneProduct, (nint)joined, packed.LongLength * sizeof(float));
                Assert.True(graph.Run([inputLeaf], [(nint)input], [x.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(weightKey);
            }
        }

        int offset = 0;
        float maximumError = 0;
        foreach (int width in widths)
        {
            for (int row = 0; row < rows; row++)
                for (int column = 0; column < width; column++)
                {
                    float reference = expected[offset * rows + row * width + column];
                    float actual = packed[row * channels + offset + column];
                    maximumError = Math.Max(maximumError, MathF.Abs(actual - reference));
                }
            offset += width;
        }
        Assert.InRange(maximumError, 0, 1e-5f);
    }
}
