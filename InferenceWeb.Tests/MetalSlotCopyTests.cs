// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp.GGML;

namespace InferenceWeb.Tests;

/// <summary>
/// ggml_metal: a request slot's caches and states copied by the device in one go (<see cref="GgmlBasicOps.CopySlotTensors"/>),
/// checked byte for byte: rows of tensors with more or fewer cells than their source, read from the source's device copy or, where it
/// has none, from its host memory, and written into new device copies, into those a pooled slot has, or into the target's own memory.
/// </summary>
public sealed unsafe class MetalSlotCopyTests : IDisposable
{
    private const int Page = 16 * 1024;
    private readonly List<Block> _blocks = new();
    private readonly Random _random = new(20261226);

    public MetalSlotCopyTests()
        => _ = new GgmlContext(new[] { 0 }, TestGates.PinnedGgmlBackend == BackendType.GgmlMetal ? GgmlBackendType.Metal : GgmlBackendType.Cpu);

    public void Dispose()
    {
        foreach (Block b in _blocks) b.Dispose();
    }

    /// <summary>A tensor's memory, a page of its own before and after it to see writes past either end.</summary>
    private sealed class Block : IDisposable
    {
        private readonly IntPtr _base;
        private readonly int _offset;
        public readonly int Bytes;
        public readonly byte[] Host;      // what the tensor's own memory holds
        public byte[] Device;             // what its device copy holds (null: it has none)

        public Block(Random random, int bytes, int offset)
        {
            _offset = Page + offset;
            Bytes = bytes;
            _base = GgmlBasicOps.AlignedAlloc(bytes + 3L * Page);
            Everything.Fill(0xA5);
            Host = new byte[bytes];
            random.NextBytes(Host);
            Host.CopyTo(Span);
        }

        public IntPtr Data => _base + _offset;
        public Span<byte> Span => new((byte*)_base + _offset, Bytes);
        private Span<byte> Everything => new((void*)_base, Bytes + 3 * Page);

        /// <summary>A device copy with bytes the host does not have, as a graph leaves them.</summary>
        public void MakeDeviceCopy(Random random)
        {
            Device = new byte[Bytes];
            random.NextBytes(Device);
            Device.CopyTo(Span);
            Assert.True(GgmlBasicOps.EnsureDeviceCopyFromHost(Data, Bytes));
            Host.CopyTo(Span);
        }

        /// <summary>The tensor's own memory and its device copy hold what they should, and nothing beside it was written.</summary>
        public void Check(byte[] host, byte[] device, string label)
        {
            Assert.True(Span.SequenceEqual(host), $"{label}: the host's bytes");
            Assert.False(Everything[.._offset].ContainsAnyExcept((byte)0xA5), $"{label}: written before the tensor");
            Assert.False(Everything[(_offset + Bytes)..].ContainsAnyExcept((byte)0xA5), $"{label}: written past the tensor");
            Assert.Equal(device == null ? 0 : Bytes, GgmlBasicOps.CachedBufferBytes(Data));
            if (device == null) return;
            GgmlBasicOps.SyncHostBuffer(Data, Bytes);
            int at = Span.CommonPrefixLength(device);
            Assert.True(at == Bytes, $"{label}: the device copy differs from byte {at} of {Bytes}");
            host.CopyTo(Span);
        }

        public void Dispose()
        {
            GgmlBasicOps.InvalidateHostBuffer(Data);
            GgmlBasicOps.AlignedFree(_base);
        }
    }

    private Block Tensor(long bytes, int offset = 0)
    {
        var block = new Block(_random, checked((int)bytes), offset);
        _blocks.Add(block);
        return block;
    }

    /// <summary>One tensor's copy: its heads, a head's cells on either side, the rows to move and a row's bytes.</summary>
    private readonly record struct Shape(int Heads, int FromCells, int ToCells, int Rows, int RowBytes)
    {
        public long FromBytes => (long)Heads * FromCells * RowBytes;
        public long ToBytes => (long)Heads * ToCells * RowBytes;
    }

    // Caches grown, shrunk to a clone's cells, of one head and of many, with rows of a quantized format; a state (whole); small ones.
    private static readonly Shape[] Shapes =
    {
        new(8, 1536, 2048, 1300, 128), new(4, 3000, 1024, 1024, 256), new(1, 700, 4096, 700, 1536), new(6, 1024, 1280, 1001, 68),
        new(1, 1, 1, 1, 2_000_000), new(4, 16, 32, 7, 64), new(1, 1, 1, 1, 12_288), new(2, 512, 512, 512, 1024), new(3, 2048, 2304, 1, 4),
    };

    private static byte[] Copied(Shape s, byte[] from, byte[] target)
    {
        var expected = (byte[])target.Clone();
        for (int h = 0; h < s.Heads; h++)
            from.AsSpan(h * s.FromCells * s.RowBytes, s.Rows * s.RowBytes).CopyTo(expected.AsSpan(h * s.ToCells * s.RowBytes));
        return expected;
    }

    private static SlotTensorCopy Copy(Shape s, Block from, Block to, int group = 0)
        => new(from.Data, to.Data, s.FromBytes, s.ToBytes, s.Heads, (long)s.Rows * s.RowBytes, group);

    /// <summary>Every tensor of a slot in one call, sources on the device and on the host mixed. <paramref name="target"/>: 0 new
    /// tensors, whose device copies are made (their own bytes are left alone); 1 a pooled slot's, whose device copies are written in
    /// place, keeping what is past the rows; 2 the tensors' own memory, for a checkpoint; 3 that, beginning inside a page.
    /// <paramref name="hostBytes"/>: how much the host copies itself (0: all by the device).</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(0, 0L)]
    [InlineData(0, 256L << 10)]
    [InlineData(0, 1L << 40)]
    [InlineData(1, 0L)]
    [InlineData(1, 256L << 10)]
    [InlineData(1, 1L << 40)]
    [InlineData(2, 0L)]
    [InlineData(2, 256L << 10)]
    [InlineData(3, 0L)]
    [InlineData(3, 256L << 10)]
    public void ASlotsTensorsAreCopiedFromWhereTheirNewestBytesAre(int target, long hostBytes)
    {
        for (int resident = 0; resident < 3; resident++)   // no source has a device copy, every other one, all
        {
            var from = new Block[Shapes.Length];
            var to = new Block[Shapes.Length];
            var copies = new SlotTensorCopy[Shapes.Length];
            for (int i = 0; i < Shapes.Length; i++)
            {
                from[i] = Tensor(Shapes[i].FromBytes, offset: i % 3 == 2 ? 64 : 0);
                if (resident == 2 || (resident == 1 && i % 2 == 0)) from[i].MakeDeviceCopy(_random);
                to[i] = Tensor(Shapes[i].ToBytes, offset: target == 3 ? 4 * (i + 1) : 0);
                if (target == 1) to[i].MakeDeviceCopy(_random);
                copies[i] = Copy(Shapes[i], from[i], to[i], group: i % 2);
            }

            Assert.True(GgmlBasicOps.CopySlotTensors(copies, toHost: target >= 2, hostBytes));

            for (int i = 0; i < Shapes.Length; i++)
            {
                string label = $"target {target}, host bytes {hostBytes}, resident {resident}, tensor {i}";
                from[i].Check(from[i].Host, from[i].Device, label + " source");
                byte[] rows = from[i].Device ?? from[i].Host;
                if (target >= 2) to[i].Check(Copied(Shapes[i], rows, to[i].Host), null, label);
                else to[i].Check(to[i].Host, Copied(Shapes[i], rows, to[i].Device ?? new byte[to[i].Bytes]), label);
            }
        }
    }

    /// <summary>
    /// Graphs keep a cache or a state of fewer than 4,096 bytes in the host's memory (a convolution's last columns, a slot of a few
    /// cells): they read it there and write it back there, whatever device copy it has. So a slot copy reads and writes one there too,
    /// beside others of the same slot whose newest bytes are on the device, and makes no device copy of it: with one the copied state was
    /// never read, and the clone went on from zeros. Past the rows it holds zeros in a slot that runs, as a new device copy does, for
    /// a graph's padded window reads cells no row has written: a slot kept for later has them already. What has a device copy all the
    /// same is refused.
    /// </summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(false, 0L)]
    [InlineData(false, 256L << 10)]
    [InlineData(true, 0L)]
    [InlineData(true, 256L << 10)]
    public void WhatGraphsKeepInTheHostsMemoryIsCopiedThere(bool toHost, long hostBytes)
    {
        // Whole states, a cache that grows past the size and one that shrinks below it, and large ones on either side.
        Shape[] shapes =
        {
            new(1, 1536, 2048, 1300, 128), new(1, 1, 1, 1, 2304), new(4, 16, 64, 7, 32), new(4, 64, 16, 9, 32), new(1, 1, 1, 1, 4092), new(1, 1, 1, 1, 4096),
            new(1, 1, 1, 1, 4), new(2, 512, 512, 512, 1024),
        };
        const int least = 4096;
        Block[] from = shapes.Select(s => Tensor(s.FromBytes)).ToArray(), to = shapes.Select(s => Tensor(s.ToBytes)).ToArray();
        foreach (Block source in from.Where(source => source.Bytes >= least)) source.MakeDeviceCopy(_random);
        SlotTensorCopy[] copies = shapes.Select((s, i) => Copy(s, from[i], to[i], group: i % 2)).ToArray();

        Assert.True(GgmlBasicOps.CopySlotTensors(copies, toHost, hostBytes));

        for (int i = 0; i < shapes.Length; i++)
        {
            string label = $"tensor {i}";
            from[i].Check(from[i].Host, from[i].Device, label + " source");
            byte[] rows = from[i].Device ?? from[i].Host;
            if (toHost) to[i].Check(Copied(shapes[i], rows, to[i].Host), null, label);
            else if (to[i].Bytes < least) to[i].Check(Copied(shapes[i], rows, new byte[to[i].Bytes]), null, label);
            else to[i].Check(to[i].Host, Copied(shapes[i], rows, new byte[to[i].Bytes]), label);
        }

        Block small = Tensor(2304), other = Tensor(2304), large = Tensor(1 << 20), copy = Tensor(1 << 20);
        SlotTensorCopy beside = Copy(new Shape(1, 1, 1, 1, 1 << 20), large, copy), state = Copy(new Shape(1, 1, 1, 1, 2304), small, other);
        long resident = GgmlBasicOps.DeviceCopyCacheResidentBytes();
        foreach (Block with in new[] { small, other })
        {
            with.MakeDeviceCopy(_random);
            Assert.False(GgmlBasicOps.CopySlotTensors(new[] { beside, state }, toHost, hostBytes));
            GgmlBasicOps.InvalidateHostBuffer(with.Data);
            with.Device = null;
        }
        Assert.Equal(resident, GgmlBasicOps.DeviceCopyCacheResidentBytes());
        foreach (Block untouched in new[] { small, other, large, copy }) untouched.Check(untouched.Host, null, "refused");
    }

    /// <summary>New device copies share buffers, a group's apart from another's: the caches of a slot that grows go, its states stay
    /// where they are, and so do the rows of a cache whose neighbour went.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void ACopysBuffersAreFreedTensorByTensor()
    {
        var shape = new Shape(4, 1024, 1024, 1000, 512);   // 2 MB
        Block[] from = Enumerable.Range(0, 6).Select(_ => Tensor(shape.FromBytes)).ToArray(), to = from.Select(_ => Tensor(shape.ToBytes)).ToArray();
        long before = GgmlBasicOps.DeviceCopyCacheResidentBytes();
        Assert.True(GgmlBasicOps.CopySlotTensors(from.Select((f, i) => Copy(shape, f, to[i], group: i / 3)).ToArray(), toHost: false));
        long each = (GgmlBasicOps.DeviceCopyCacheResidentBytes() - before) / 6;
        Assert.InRange(each, shape.ToBytes + 1, shape.ToBytes + 64 * 1024);
        Assert.True(GgmlBasicOps.TryGetDeviceMemoryInfo(out long free, out _));

        foreach (int gone in new[] { 1, 0, 2, 4 })
        {
            GgmlBasicOps.InvalidateHostBuffer(to[gone].Data);
            Assert.Equal(0, GgmlBasicOps.CachedBufferBytes(to[gone].Data));
        }
        Assert.Equal(before + 2 * each, GgmlBasicOps.DeviceCopyCacheResidentBytes());
        // The first three's buffer went with the last of them; the others' stands, for the two that are left.
        Assert.True(GgmlBasicOps.TryGetDeviceMemoryInfo(out long then, out _));
        Assert.InRange(then - free, 3 * each, 4 * each);
        foreach (int kept in new[] { 3, 5 })
            to[kept].Check(to[kept].Host, Copied(shape, from[kept].Host, new byte[to[kept].Bytes]), $"tensor {kept}");
    }

    /// <summary>What the device cannot copy, or whose newest bytes are not known, is refused whole: the tensors before it in the call
    /// are as they were too, and none has a device copy it did not have.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData("nothing")]
    [InlineData("no source")]
    [InlineData("no target")]
    [InlineData("no heads")]
    [InlineData("no rows")]
    [InlineData("a part of a head")]
    [InlineData("more than the source's head")]
    [InlineData("more than the target's head")]
    [InlineData("half a word")]
    [InlineData("an odd address")]
    [InlineData("a source bound at another size")]
    [InlineData("a target bound at another size")]
    [InlineData("a target no buffer holds")]
    [InlineData("a kept slot's tensor with a device copy")]
    public void WhatCannotBeCopiedIsRefusedWhole(string what)
    {
        var shape = new Shape(4, 1024, 1024, 1000, 512);
        Block goodFrom = Tensor(shape.FromBytes), goodTo = Tensor(shape.ToBytes), from = Tensor(shape.FromBytes), to = Tensor(shape.ToBytes);
        SlotTensorCopy good = Copy(shape, goodFrom, goodTo), bad = Copy(shape, from, to);
        bool toHost = false;
        switch (what)
        {
            case "nothing": Assert.False(GgmlBasicOps.CopySlotTensors(ReadOnlySpan<SlotTensorCopy>.Empty, toHost: false)); return;
            case "no source": bad = bad with { From = IntPtr.Zero }; break;
            case "no target": bad = bad with { To = IntPtr.Zero }; break;
            case "no heads": bad = bad with { Heads = 0 }; break;
            case "no rows": bad = bad with { HeadBytes = 0 }; break;
            case "a part of a head": bad = bad with { Heads = 3 }; break;
            case "more than the source's head": bad = bad with { FromBytes = bad.FromBytes / 2 }; break;
            case "more than the target's head": bad = bad with { ToBytes = bad.ToBytes / 2 }; break;
            case "half a word": bad = bad with { HeadBytes = bad.HeadBytes - 2 }; break;
            case "an odd address": bad = bad with { From = bad.From + 2 }; break;
            case "a source bound at another size":
                from.MakeDeviceCopy(_random);
                bad = bad with { FromBytes = bad.FromBytes - 4 * 512 };
                break;
            case "a target bound at another size":
                to.MakeDeviceCopy(_random);
                bad = bad with { ToBytes = bad.ToBytes - 4 * 512 };
                break;
            case "a target no buffer holds": bad = bad with { ToBytes = 1L << 45 }; break;
            case "a kept slot's tensor with a device copy":
                to.MakeDeviceCopy(_random);
                toHost = true;
                break;
        }
        long resident = GgmlBasicOps.DeviceCopyCacheResidentBytes();
        Assert.False(GgmlBasicOps.CopySlotTensors(new[] { good, bad }, toHost));
        Assert.Equal(resident, GgmlBasicOps.DeviceCopyCacheResidentBytes());
        goodTo.Check(goodTo.Host, null, what);
        from.Check(from.Host, from.Device, what);
        to.Check(to.Host, to.Device, what);
        Assert.True(GgmlBasicOps.CopySlotTensors(new[] { good }, toHost: false));   // (without it, the rest goes)
    }

    /// <summary>Host memory Metal does not wrap (here: pages that may not be read) is refused as well: ggml answers it with a buffer
    /// that has nothing behind it.</summary>
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(true)]
    [InlineData(false)]
    public void MemoryTheDeviceCannotWrapIsRefused(bool source)
    {
        var shape = new Shape(4, 1024, 1024, 1000, 512);   // 2 MB, whole pages
        Block goodFrom = Tensor(shape.FromBytes), goodTo = Tensor(shape.ToBytes), from = Tensor(shape.FromBytes), to = Tensor(shape.ToBytes);
        Block closed = source ? from : to;
        long resident = GgmlBasicOps.DeviceCopyCacheResidentBytes();
        Assert.Equal(0, mprotect(closed.Data, (nuint)closed.Bytes, 0));
        try
        {
            Assert.False(GgmlBasicOps.CopySlotTensors(new[] { Copy(shape, goodFrom, goodTo), Copy(shape, from, to) }, toHost: !source, hostBytes: 0));
        }
        finally
        {
            Assert.Equal(0, mprotect(closed.Data, (nuint)closed.Bytes, 3));   // (read and write)
        }
        Assert.Equal(resident, GgmlBasicOps.DeviceCopyCacheResidentBytes());
        foreach (Block b in new[] { goodFrom, goodTo, from, to }) b.Check(b.Host, null, source ? "a closed source" : "a closed target");
    }

    [DllImport("libc", SetLastError = true)]
    private static extern int mprotect(IntPtr address, nuint length, int protection);

    /// <summary>Other backends copy through the host, or with a graph.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public void TheCpuCopiesNothingHere()
    {
        var shape = new Shape(4, 1024, 1024, 1000, 512);
        Block from = Tensor(shape.FromBytes), to = Tensor(shape.ToBytes);
        Assert.False(GgmlBasicOps.CopySlotTensors(new[] { Copy(shape, from, to) }, toHost: true));
        to.Check(to.Host, null, "target");
    }
}
