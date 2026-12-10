// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Runtime.InteropServices;
using TensorSharp.GGML;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaDraftChainStateTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData(GgmlTensorType.IQ4_NL)]
    [InlineData(GgmlTensorType.Q8_0)]
    [InlineData(GgmlTensorType.Q5_K)]
    [InlineData(GgmlTensorType.Q6_K)]
    public unsafe void RetainedTokenAndResidualFeedTheNextDraftReplay(GgmlTensorType type)
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
        const int width = 2048, vocabulary = 16, residualWidth = 4 * width, tokenSlots = 4096 / sizeof(int);
        const int residualBytes = residualWidth * sizeof(float), tokenBytes = tokenSlots * sizeof(int);
        int blockSize = (int)GgufFile.GetBlockSize(type), blockBytes = (int)GgufFile.GetTypeSize(type);
        int rowBytes = width / blockSize * blockBytes;
        var table = new byte[vocabulary * rowBytes];
        var random = new Random(125);
        random.NextBytes(table);
        for (int i = 0; i < table.Length / blockBytes; ++i)
        {
            // Finite half scales, including positive subnormals, negative values, and signed zero.
            int scale = i * blockBytes + (type == GgmlTensorType.Q6_K ? blockBytes - sizeof(ushort) : 0);
            ushort bits = (ushort)(i % 7 == 0 ? 0x8000 : i % 11 == 0 ? 0x0003 : 0x2a00 + i % 89);
            if (i % 3 == 0) bits |= 0x8000;
            BitConverter.TryWriteBytes(table.AsSpan(scale), bits);
            if (type == GgmlTensorType.Q5_K)
                BitConverter.TryWriteBytes(table.AsSpan(scale + sizeof(ushort)), (ushort)(0x2700 + i % 139));
        }

        var logits = new float[vocabulary];
        var tokenState = new int[tokenSlots];
        var residualState = new float[residualWidth];
        var input = new float[residualWidth];
        var expected = new float[width];
        var embedding = new float[width];
        var carried = new float[residualWidth];
        var topIds = new float[10];
        fixed (byte* packed = table)
        fixed (int* token = tokenState)
        fixed (float* residual = residualState, source = input, scores = logits, ids = topIds,
            host = expected, device = embedding, carry = carried)
        {
            nint tokenKey = (nint)token, residualKey = (nint)residual, tableKey = (nint)packed;
            try
            {
                using var producer = new GgmlGraph(64, replayable: true);
                int scoreInput = producer.Leaf(GgmlLeafRole.Input, GgmlType.F32, [vocabulary], 0, 0);
                int residualInput = producer.Leaf(GgmlLeafRole.Input, GgmlType.F32, [residualWidth, 1], 0, 0);
                int picked = producer.Op(GgmlGraphOp.Cont, producer.Op(GgmlGraphOp.TopK, [scoreInput], [10]));
                int tokenOutput = producer.Leaf(GgmlLeafRole.State, GgmlType.I32, [tokenSlots], tokenKey, tokenBytes);
                int residualOutput = producer.Leaf(GgmlLeafRole.OverwrittenState, GgmlType.F32, [residualWidth, 1], residualKey, residualBytes);
                producer.Effect(producer.Op(GgmlGraphOp.Cpy, FirstToken(producer, picked), FirstToken(producer, tokenOutput)));
                producer.Effect(producer.Op(GgmlGraphOp.Cpy, residualInput, residualOutput));
                producer.Output(picked, (nint)ids, topIds.Length * sizeof(float));

                using var next = new GgmlGraph(64, replayable: true);
                int weights = next.Leaf(GgmlLeafRole.Weight, (int)type, [width, vocabulary], tableKey, table.LongLength);
                int chosen = next.Leaf(GgmlLeafRole.State, GgmlType.I32, [tokenSlots], tokenKey, tokenBytes);
                int carriedInput = next.Leaf(GgmlLeafRole.State, GgmlType.F32, [residualWidth, 1], residualKey, residualBytes);
                next.Output(next.Op(GgmlGraphOp.GetRows, weights, FirstToken(next, chosen)), (nint)device, width * sizeof(float));
                next.Output(carriedInput, (nint)carry, residualBytes);

                // Build the continuation only after the producer initializes both retained leaves. Reuse both plans thereafter.
                foreach (int expectedToken in new[] { 11, 2, 15, 0 })
                {
                    for (int i = 0; i < input.Length; ++i) input[i] = i % 3 == 0 ? -0.0f : random.NextSingle() - 0.5f;
                    Array.Fill(logits, -1f);
                    logits[expectedToken] = 2f;
                    if (expectedToken + 1 < vocabulary) logits[expectedToken + 1] = 2f;
                    Assert.True(producer.Run([scoreInput, residualInput], [(nint)scores, (nint)source], [vocabulary * sizeof(float), residualBytes]),
                        GgmlBasicOps.LastNativeError());
                    Assert.True(producer.IsResident(tokenOutput));
                    Assert.True(producer.IsResident(residualOutput));
                    Assert.Equal(expectedToken, (int)topIds[0]);

                    NativeDequant.DequantizeToFloat32Native((int)type, tableKey + expectedToken * rowBytes, (nint)host, width);
                    Assert.True(next.Run([], [], []), GgmlBasicOps.LastNativeError());
                    Assert.True(next.IsResident(chosen));
                    Assert.True(next.IsResident(carriedInput));
                    Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(embedding.AsSpan())),
                        $"{type}: CUDA disagrees with host dequantization for retained token {expectedToken}.");
                    Assert.True(MemoryMarshal.AsBytes(input.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(carried.AsSpan())));
                }
            }
            finally
            {
                GgmlBasicOps.InvalidateHostBuffer(tableKey);
                GgmlBasicOps.InvalidateHostBuffer(tokenKey);
                GgmlBasicOps.InvalidateHostBuffer(residualKey);
            }
        }
    }

    private static int FirstToken(GgmlGraph graph, int input) => graph.Op(GgmlGraphOp.View, [input], [2, 1, 1, 1, 1, sizeof(int), 0, 0, 0]);
}
