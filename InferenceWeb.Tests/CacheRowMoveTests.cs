// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.GGML;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal and ggml_cpu: rows of request caches moved within them (<see cref="GgmlBasicOps.MoveCacheRows"/>), checked byte for byte:
/// linear caches and rings, of one head and of many, in the tensors' own memory and in their device copies, which are host memory too.
/// The backends whose device copies are not refuse the call and leave every byte alone (their rows are moved by a program of the device).
/// </summary>
public sealed unsafe class CacheRowMoveTests : IDisposable
{
    private const int Page = 16 * 1024;
    private readonly List<(IntPtr Base, IntPtr Data)> _blocks = new();
    private readonly Random _random = new(20261229);

    public CacheRowMoveTests() => _ = new GgmlContext(new[] { 0 }, TestGates.PinnedGgmlBackendType);

    private static bool Moves => TestGates.PinnedGgmlBackend is BackendType.GgmlMetal or BackendType.GgmlCpu;
    private static int SomeDeviceCopies => TestGates.PinnedGgmlBackend == BackendType.GgmlCpu ? 0 : 1;

    public void Dispose()
    {
        foreach (var (start, data) in _blocks)
        {
            GgmlBasicOps.InvalidateHostBuffer(data);
            GgmlBasicOps.AlignedFree(start);
        }
    }

    /// <summary>A cache: its heads, a head's cells, a row's bytes and whether it is a ring.</summary>
    private readonly record struct Shape(int Heads, int Cells, int RowBytes, bool Ring)
    {
        public int Bytes => Heads * Cells * RowBytes;
    }

    private static readonly Shape[] Shapes =
        [new(2, 512, 256, false), new(1, 96, 1536, true), new(8, 200, 64, false), new(3, 48, 512, true), new(1, 700, 4, false), new(4, 512, 128, false)];

    private Span<byte> Around(int i, int bytes) => new((void*)_blocks[i].Base, bytes + 3 * Page);
    private Span<byte> Data(int i, int bytes) => new((void*)_blocks[i].Data, bytes);

    /// <summary>The caches with random bytes; every other one, or all, with a device copy of other bytes.</summary>
    private (MovedCache[] Caches, byte[][] Host, byte[][] Device) Caches(int resident)
    {
        var caches = new MovedCache[Shapes.Length];
        byte[][] host = new byte[Shapes.Length][], device = new byte[Shapes.Length][];
        for (int i = 0; i < Shapes.Length; i++)
        {
            Shape s = Shapes[i];
            IntPtr start = GgmlBasicOps.AlignedAlloc(s.Bytes + 3L * Page);
            _blocks.Add((start, start + Page));
            Around(i, s.Bytes).Fill(0xA5);
            _random.NextBytes(host[i] = new byte[s.Bytes]);
            if (resident == 2 || (resident == 1 && i % 2 == 0))
            {
                _random.NextBytes(device[i] = new byte[s.Bytes]);
                device[i].CopyTo(Data(i, s.Bytes));
                Assert.True(GgmlBasicOps.EnsureDeviceCopyFromHost(_blocks[i].Data, s.Bytes));
            }
            host[i].CopyTo(Data(i, s.Bytes));
            caches[i] = new MovedCache(_blocks[i].Data, s.Bytes, s.Heads, s.RowBytes, s.Ring ? s.Cells : 0);
        }
        return (caches, host, device);
    }

    private void Check(byte[][] host, byte[][] device, string label)
    {
        for (int i = 0; i < Shapes.Length; i++)
        {
            int bytes = Shapes[i].Bytes;
            Span<byte> around = Around(i, bytes), own = Data(i, bytes);
            Assert.True(own.SequenceEqual(host[i]), $"{label}, cache {i}: the host's bytes");
            Assert.False(around[..Page].ContainsAnyExcept((byte)0xA5) || around[(Page + bytes)..].ContainsAnyExcept((byte)0xA5), $"{label}, cache {i}: written beside it");
            if (device[i] == null) continue;
            GgmlBasicOps.SyncHostBuffer(_blocks[i].Data, bytes);
            Assert.True(own.SequenceEqual(device[i]), $"{label}, cache {i}: the device copy");
            host[i].CopyTo(own);
        }
    }

    [Fact]
    public void ThePathsRowsGoToTheirPositions() => RowsGoWhereTheNewestBytesAre(resident: Moves ? 0 : SomeDeviceCopies);

    /// <summary>Every other cache, or all, with a device copy: its rows move there, the host's stale bytes stay.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(1)]
    [InlineData(2)]
    public void ThePathsRowsMoveInTheDeviceCopies(int resident) => RowsGoWhereTheNewestBytesAre(resident);

    private void RowsGoWhereTheNewestBytesAre(int resident)
    {
        var (caches, host, device) = Caches(resident);
        if (!Moves)
        {
            Assert.False(GgmlBasicOps.MoveCacheRows(caches, [43], [41]));
            Check(host, device, "another backend");
            return;
        }
        // Paths of windows from position 40, and one whose window lies across the rings' ends (48 and 96 cells).
        foreach (var (from, to) in new (long[] From, long[] To)[] { ([43], [41]), ([42, 45, 47], [41, 42, 43]), ([97, 99, 100, 104], [94, 95, 96, 97]), ([45, 46, 47], [44, 45, 46]) })
        {
            for (int i = 0; i < Shapes.Length; i++)
            {
                Shape s = Shapes[i];
                byte[] newest = device[i] ?? host[i];
                for (int h = 0; h < s.Heads; h++)
                    for (int r = 0; r < from.Length; r++)
                    {
                        long a = s.Ring ? from[r] % s.Cells : from[r], b = s.Ring ? to[r] % s.Cells : to[r];
                        newest.AsSpan((int)((h * s.Cells + a) * s.RowBytes), s.RowBytes).ToArray().CopyTo(newest, (h * s.Cells + b) * s.RowBytes);
                    }
            }
            Assert.True(GgmlBasicOps.MoveCacheRows(caches, from, to));
            Check(host, device, $"{resident}, to {string.Join(' ', to)}");
        }
    }

    /// <summary>What does not fit is refused whole: no cache of the call is written.</summary>
    [Fact]
    public void WhatDoesNotFitIsRefusedWhole()
    {
        var (caches, host, device) = Caches(SomeDeviceCopies);
        MovedCache last = caches[^1];
        void Refused(MovedCache cache, long from, long to)
        {
            Assert.False(GgmlBasicOps.MoveCacheRows([.. caches[..^1], cache], [44, from], [43, to]));
            Check(host, device, $"{cache}, {from} to {to}");
        }
        Refused(last, 512, 44);                                       // past the cells of a linear cache (a ring's go round)
        Refused(last, 44, -1);
        Refused(last with { Data = IntPtr.Zero }, 45, 44);
        Refused(last with { Heads = 0 }, 45, 44);
        Refused(last with { RowBytes = 96 }, 45, 44);                 // no whole rows
        Refused(last with { Ring = 513 }, 45, 44);                    // a ring of more cells than there are
        Refused(last with { Ring = -1 }, 45, 44);
        Assert.False(GgmlBasicOps.MoveCacheRows([], [45], [44]));
        Assert.False(GgmlBasicOps.MoveCacheRows(caches, [], []));
        Assert.Throws<ArgumentException>(() => GgmlBasicOps.MoveCacheRows(caches, [45, 46], [44]));
        if (TestGates.PinnedGgmlBackend == BackendType.GgmlMetal)     // a device copy of another size: whose bytes are newest is not known
            Refused(caches[0] with { Bytes = caches[0].Bytes / 2 }, 45, 44);
        Check(host, device, "refused");
    }
}
