// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>The direct CUDA backend: rows of a request's caches moved within them by a program (a kept branch's rows go to the positions its chain
/// would have), checked byte for byte: read and written at cells that lie apart, in every head, the last move named again as often as fewer rows move
/// than the program takes.</summary>
public sealed class CudaCacheRowMoveTests
{
    [CudaTheory]
    [InlineData(DType.Float16, 4)]
    [InlineData(DType.Float16, 1)]
    [InlineData(DType.Float32, 4)]
    [InlineData(DType.Float32, 1)]
    public void RowsThatLieApartMoveInEveryHead(DType type, int heads)
    {
        const int width = 48, cells = 40;
        int[] from = [9, 12, 14, 30, 31, 39, 39], to = [8, 9, 10, 11, 30, 32, 32];
        var random = new Random(heads);
        float[] values = [.. Enumerable.Range(0, heads * cells * width).Select(_ => random.NextSingle() * 8 - 4)];
        byte[] start = type == DType.Float16 ? MemoryMarshal.AsBytes<System.Half>([.. values.Select(v => (System.Half)v)]).ToArray() : MemoryMarshal.AsBytes<float>(values).ToArray();
        byte[] expected = (byte[])start.Clone();
        int row = start.Length / heads / cells;
        for (int h = 0; h < heads; h++)
            for (int r = 0; r < from.Length; r++)
                start.AsSpan((h * cells + from[r]) * row, row).CopyTo(expected.AsSpan((h * cells + to[r]) * row));
        using var allocator = new CudaAllocator();
        using var cache = new Tensor(allocator, type, heads, cells, width);
        Assert.Equal(start.Length, cache.Storage.ByteLength);
        Marshal.Copy(start, 0, cache.Storage.PtrAtElementForOverwrite(0), start.Length);
        using var executor = new CudaGraphExecutor(allocator);
        var g = new GraphProgramBuilder(record: true);
        int state = g.Leaf(GraphLeafRole.State, type == DType.Float16 ? GraphFormat.F16 : GraphFormat.F32, [width, cells, heads], GraphIdentity.Of(cache.Storage),
            cache.Storage.ByteLength, handle: cache);
        int read = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [from.Length, heads], IntPtr.Zero, 0), write = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [to.Length], IntPtr.Zero, 0);
        g.Effect(g.EmitSetRows(state, g.EmitGetRows(state, read), write));
        using IGraphPlan plan = executor.Compile(g.ToProgram(replayable: true, reorder: false));
        int[] reads = [.. Enumerable.Range(0, heads).SelectMany(_ => from)];
        GCHandle readPin = GCHandle.Alloc(reads, GCHandleType.Pinned), writePin = GCHandle.Alloc(to, GCHandleType.Pinned);
        try
        {
            Assert.True(plan.Run([read, write], [readPin.AddrOfPinnedObject(), writePin.AddrOfPinnedObject()], [reads.Length * 4L, to.Length * 4L]), plan.LastError);
        }
        finally
        {
            readPin.Free();
            writePin.Free();
        }
        allocator.Stream.Synchronize();
        Assert.Equal(expected, Q8Reference.Download(cache));
    }
}
