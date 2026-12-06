// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Buffers.Binary;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaPackedGdnProjectionTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(256)]
    [InlineData(690)]
    [InlineData(1024)]
    public void PackedQ8ProductMatchesTheFourSlicesAtPrefillWidths(int rows)
        => CompareWithSlices(2048, [8192, 4096, 32, 32], rows, replayable: false);

    [GgmlFact(BackendType.GgmlCuda)]
    public void PackedQ8HyperConnectionProductMatchesDownAndInjectInDecode()
        => CompareWithSlices(8192, [256, 4], 1, replayable: true);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    public void PackedQ8HyperConnectionVerifySlicesMatchSeparateProductsOnReplay(int rows)
        => CompareWithSlices(8192, [256, 4], rows, replayable: true, packedOutputViews: true);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    public void PackedQ8HyperConnectionVerifyRawProductsMatchSeparateProducts(int rows)
        => CompareWithSlices(8192, [256, 4], rows, replayable: true, rawBits: true);

    [GgmlFact(BackendType.GgmlCuda)]
    public void PackedQ5KQkvAndGateMatchSeparateDecodeProducts()
        => CompareWithSlices(2048, [8192, 4096], 1, replayable: true, (int)GgmlTensorType.Q5_K);

    [GgmlFact(BackendType.GgmlCuda)]
    public void PackedQ8BetaAndAlphaMatchSeparateDecodeProducts()
        => CompareWithSlices(2048, [32, 32], 1, replayable: true);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(3)]
    [InlineData(5)]
    public void PackedQ5KQkvAndGateVerifyRawProductsMatchSeparateProducts(int rows)
        => CompareWithSlices(2048, [8192, 4096], rows, replayable: true, (int)GgmlTensorType.Q5_K, rawBits: true);

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(3)]
    [InlineData(5)]
    public void PackedQ8BetaAndAlphaVerifyRawProductsMatchSeparateProducts(int rows)
        => CompareWithSlices(2048, [32, 32], rows, replayable: true, rawBits: true);

    private static unsafe void CompareWithSlices(int inner, int[] widths, int rows, bool replayable, int format = GgmlType.Q8_0,
        bool packedOutputViews = false, bool rawBits = false)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        bool q5k = format == (int)GgmlTensorType.Q5_K;
        int blockBytes = q5k ? 176 : 34;
        int rowBytes = inner / (q5k ? 256 : 32) * blockBytes;
        int channels = 0;
        foreach (int width in widths) channels += width;
        var rng = new Random(404);
        var weights = new byte[channels * rowBytes];
        rng.NextBytes(weights);
        for (int block = 0; block < weights.Length / blockBytes; block++)
        {
            var scale = (System.Half)(0.001f + (block % 7) * 0.0001f);
            BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(block * blockBytes, sizeof(ushort)),
                BitConverter.HalfToUInt16Bits(scale));
            if (q5k)
                BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(block * blockBytes + sizeof(ushort), sizeof(ushort)),
                    BitConverter.HalfToUInt16Bits((System.Half)0.0002f));
        }

        var x = new float[inner * rows];
        for (int i = 0; i < x.Length; i++)
            x[i] = rng.NextSingle() - 0.5f;

        // Product tiling may change FP32 addition order. Weight and activation formats
        // must stay the same, with each contiguous result matching its original projection.
        using var graph = new GgmlGraph(128, replayable);
        graph.MarkBackendFusions();
        var expected = new float[channels * rows];
        var packed = new float[expected.Length];
        fixed (float* input = x, slices = expected, joined = packed)
        fixed (byte* weightData = weights)
        {
            nint weightKey = (nint)weightData;
            try
            {
                int weight = graph.Leaf(GgmlLeafRole.Weight, format, [inner, channels], weightKey, weights.LongLength);
                int inputLeaf = graph.Leaf(GgmlLeafRole.Input, GgmlType.F32, [inner, rows], 0, x.LongLength * sizeof(float));
                int first = 0;
                foreach (int width in widths)
                {
                    int block = graph.Op(GgmlGraphOp.View, [weight],
                        [2, inner, width, 1, 1, rowBytes, 0, 0, (long)first * rowBytes]);
                    int part = graph.Op(GgmlGraphOp.MulMat, block, inputLeaf);
                    if (packedOutputViews) part = HcActivation(part, first == 0);
                    graph.Output(part, (nint)(slices + (long)first * rows), (long)rows * width * sizeof(float));
                    first += width;
                }
                int oneProduct = graph.Op(GgmlGraphOp.MulMat, weight, inputLeaf);
                if (packedOutputViews)
                {
                    first = 0;
                    foreach (int width in widths)
                    {
                        int block = graph.Op(GgmlGraphOp.View, [oneProduct],
                            [2, width, rows, 1, 1, channels * sizeof(float), 0, 0, first * sizeof(float)]);
                        graph.Output(HcActivation(block, first == 0), (nint)(joined + (long)first * rows),
                            (long)rows * width * sizeof(float));
                        first += width;
                    }
                    for (int replay = 0; replay < 3; replay++)
                    {
                        for (int i = 0; i < x.Length; i++)
                            x[i] = rng.NextSingle() - 0.5f;
                        Assert.True(graph.Run([inputLeaf], [(nint)input], [x.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
                        for (int i = 0; i < expected.Length; i++)
                            Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(packed[i]));
                    }
                }
                else
                {
                    graph.Output(oneProduct, (nint)joined, packed.LongLength * sizeof(float));
                    Assert.True(graph.Run([inputLeaf], [(nint)input], [x.LongLength * sizeof(float)]), GgmlBasicOps.LastNativeError());
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(weightKey);
            }
        }

        int HcActivation(int product, bool down)
        {
            int scaled = graph.Op(GgmlGraphOp.Scale, [product], default, [0.25f]);
            return down ? graph.Op(GgmlGraphOp.Silu, scaled) : graph.Op(GgmlGraphOp.Sigmoid, scaled);
        }

        if (packedOutputViews) return;
        int offset = 0;
        float maximumError = 0;
        foreach (int width in widths)
        {
            for (int row = 0; row < rows; row++)
                for (int column = 0; column < width; column++)
                {
                    float reference = expected[offset * rows + row * width + column];
                    float actual = packed[row * channels + offset + column];
                    if (rawBits)
                        Assert.Equal(BitConverter.SingleToInt32Bits(reference), BitConverter.SingleToInt32Bits(actual));
                    maximumError = Math.Max(maximumError, MathF.Abs(actual - reference));
                }
            offset += width;
        }
        Assert.InRange(maximumError, 0, replayable ? 0f : 1e-5f);
    }
}
