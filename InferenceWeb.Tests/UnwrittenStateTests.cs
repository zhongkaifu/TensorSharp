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
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models;
using TensorSharp.Models.Graph;
using TensorSharp.Runtime;
using Xunit;
using Lane = InferenceWeb.Tests.NetworkGraphTests.Lane;
using LaneContext = InferenceWeb.Tests.NetworkGraphTests.LaneContext;

namespace InferenceWeb.Tests;

/// <summary>A new state (a slot's cache) that nothing has written is zeroed on the device instead of copied there
/// (ggml_ops_unwritten_pages.cpp): the page table says so of exactly the memory that was never touched, and a program reads the
/// same bytes either way.</summary>
public class UnwrittenStateTests
{
    private const int Cells = 512 * 1024;   // 2 MiB of floats

    /// <summary>Where the page table is asked (elsewhere nothing is claimed).</summary>
    private static bool Known => OperatingSystem.IsLinux() || OperatingSystem.IsMacOS();

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void OnlyMemoryNothingTouchedIsNeverWrittenGgmlCuda() => OnlyMemoryNothingTouchedIsNeverWritten(Lane.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void OnlyMemoryNothingTouchedIsNeverWrittenGgmlVulkan() => OnlyMemoryNothingTouchedIsNeverWritten(Lane.GgmlVulkan);

    [GgmlFact(BackendType.GgmlMetal)]
    public void OnlyMemoryNothingTouchedIsNeverWrittenGgmlMetal() => OnlyMemoryNothingTouchedIsNeverWritten(Lane.GgmlMetal);

    private static void OnlyMemoryNothingTouchedIsNeverWritten(Lane laneKind)
    {
        using var lane = new LaneContext(laneKind);
        using var t = new Tensor(lane.Allocator, DType.Float32, Cells);
        IntPtr p = TensorComputePrimitives.GetStoragePointer(t);
        long bytes = t.Storage.ByteLength;
        bool known = Known;
        Assert.Equal(known, GgmlBasicOps.NeverWritten(p, bytes));
        // One value: its page is written, the rest are not.
        Marshal.WriteInt32(p, (int)(bytes / 2), 1);
        Assert.False(GgmlBasicOps.NeverWritten(p, bytes));
        long page = Environment.SystemPageSize, at = bytes / 2 / page * page;
        Assert.Equal(known, GgmlBasicOps.NeverWritten(p, at));
        Assert.False(GgmlBasicOps.NeverWritten(p + (nint)at, 1));
        Assert.Equal(known, GgmlBasicOps.NeverWritten(p + (nint)(at + page), bytes - at - page));
        // Memory the pool did not map, past what it mapped, and nothing at all.
        IntPtr heap = Marshal.AllocHGlobal(1 << 20);
        try { Assert.False(GgmlBasicOps.NeverWritten(heap, 1 << 20)); }
        finally { Marshal.FreeHGlobal(heap); }
        Assert.False(GgmlBasicOps.NeverWritten(p + (nint)(at + page), 1L << 40));
        Assert.False(GgmlBasicOps.NeverWritten(p, 0));
        Assert.False(GgmlBasicOps.NeverWritten(IntPtr.Zero, 4096));
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void AnUnwrittenStateReadsAsTheZerosItHoldsGgmlCuda() => AnUnwrittenStateReadsAsTheZerosItHolds(Lane.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void AnUnwrittenStateReadsAsTheZerosItHoldsGgmlVulkan() => AnUnwrittenStateReadsAsTheZerosItHolds(Lane.GgmlVulkan);

    [GgmlFact(BackendType.GgmlMetal)]
    public void AnUnwrittenStateReadsAsTheZerosItHoldsGgmlMetal() => AnUnwrittenStateReadsAsTheZerosItHolds(Lane.GgmlMetal);

    /// <summary>ggml_metal zeroes a new copy in work of its own, queued ahead of the graph that needed it. The device waits
    /// before that work here: a graph that did not wait for it would lose the rows it writes to it, and a host read of the
    /// state that did not would see them gone.</summary>
    [GgmlFact(BackendType.GgmlMetal)]
    public void TheFirstGraphOfANewStateRunsBehindItsZeros()
    {
        using var lane = new LaneContext(Lane.GgmlMetal);
        var row = Enumerable.Range(0, 4096).Select(i => i * 0.25f - 100f).ToArray();
        GgmlBasicOps.DelayQueuedRunsForTests(20);
        try
        {
            for (int at = 0; at < 3; at++)
            {
                using var state = new Tensor(lane.Allocator, DType.Float32, Cells);
                IntPtr p = TensorComputePrimitives.GetStoragePointer(state);
                Assert.True(GgmlBasicOps.NeverWritten(p, state.Storage.ByteLength));
                lane.Graph.Run(b =>
                {
                    NetValue s = b.State(state);
                    b.Write(b.Input(row, row.Length), b.Slice(s, 0, 8192, row.Length));
                    b.Output(b.Input(new float[] { 1f }, 1));
                });
                float[] after = Read(lane, state);
                Assert.Equal(row, after.AsSpan(8192, row.Length).ToArray());
                Assert.Equal(row.Sum(), after.Sum(), 1f);
                lane.Graph.ClearCache();
                DeviceResidency.InvalidateHostCopy(lane.Allocator, p);
            }
        }
        finally { GgmlBasicOps.DelayQueuedRunsForTests(0); }
    }

    /// <summary>Three states of the same bytes: untouched, zeros written by the host, and one whose host wrote a value among
    /// them. The first two read alike and stay alike as programs write them; the third's value arrives.</summary>
    private static void AnUnwrittenStateReadsAsTheZerosItHolds(Lane laneKind)
    {
        using var lane = new LaneContext(laneKind);
        // Another state's bytes on the device first, its copy freed: memory a new copy may be given again. (Its host block stays
        // its own: handed out again by the pool, it would hold its values, and a cache made in it is filled with zeros.)
        using var old = new Tensor(lane.Allocator, DType.Float32, Cells);
        old.SetElementsAsFloat(Enumerable.Repeat(3f, Cells).ToArray());
        Assert.Equal(3f * Cells, Sum(lane, old), 1f);
        DeviceResidency.InvalidateHostCopy(lane.Allocator, TensorComputePrimitives.GetStoragePointer(old));
        using var untouched = new Tensor(lane.Allocator, DType.Float32, Cells);
        using var zeros = new Tensor(lane.Allocator, DType.Float32, Cells);
        using var marked = new Tensor(lane.Allocator, DType.Float32, Cells);
        zeros.SetElementsAsFloat(new float[Cells]);
        IntPtr p = TensorComputePrimitives.GetStoragePointer(untouched);
        Assert.Equal(Known, GgmlBasicOps.NeverWritten(p, untouched.Storage.ByteLength));
        Marshal.WriteInt32(TensorComputePrimitives.GetStoragePointer(marked), 4 * (Cells - 7), BitConverter.SingleToInt32Bits(5f));

        float[] first = Read(lane, untouched);
        Assert.Equal(new float[Cells], first);
        Assert.Equal(Read(lane, zeros), first);
        Assert.Equal(Known, GgmlBasicOps.NeverWritten(p, untouched.Storage.ByteLength));   // (nor read: made there)
        float[] value = Read(lane, marked);
        Assert.Equal(5f, value[Cells - 7]);
        Assert.Equal(5f, value.Sum());

        // Written in place, both hold the same rows after.
        var row = Enumerable.Range(0, 4096).Select(i => i * 0.25f - 100f).ToArray();
        foreach (Tensor state in new[] { untouched, zeros })
            lane.Graph.Run(b =>
            {
                NetValue s = b.State(state);
                b.Write(b.Input(row, row.Length), b.Slice(s, 0, 8192, row.Length));
                b.Output(b.Input(new float[] { 1f }, 1));
            });
        float[] after = Read(lane, untouched);
        Assert.Equal(Read(lane, zeros), after);
        Assert.Equal(row, after.AsSpan(8192, row.Length).ToArray());
        Assert.Equal(0f, after[8191]);
    }

    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void ARecycledBlockNothingWroteNeedsNoFillGgmlCuda() => ARecycledBlockNothingWroteNeedsNoFill(Lane.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void ARecycledBlockNothingWroteNeedsNoFillGgmlVulkan() => ARecycledBlockNothingWroteNeedsNoFill(Lane.GgmlVulkan);

    [GgmlFact(BackendType.GgmlMetal)]
    public void ARecycledBlockNothingWroteNeedsNoFillGgmlMetal() => ARecycledBlockNothingWroteNeedsNoFill(Lane.GgmlMetal);

    /// <summary>A cache whose rows only lived on the device gives back a host block nothing wrote. The next cache made in it
    /// is zero without a fill, reads as zeros on the device, and keeps its pages away; a block the host wrote one value into
    /// is filled. After the runtime timed its speculative steps at load, the blocks of those slots were filled page by page in
    /// the first step of the next requests (Gemma 4 E4B on an A40: 13-18 ms each).</summary>
    private static void ARecycledBlockNothingWroteNeedsNoFill(Lane laneKind)
    {
        using var lane = new LaneContext(laneKind);
        bool known = Known;   // (elsewhere a recycled block is always filled)
        // (The pool of a device that shares the host's memory starts with free blocks of 32 MiB: only a larger one is handed out again at once.)
        int cells = laneKind == Lane.GgmlMetal ? 10 * 1024 * 1024 : Cells;
        var row = Enumerable.Range(1, 4096).Select(i => (float)i).ToArray();
        IntPtr block;
        using (var cache = new Tensor(lane.Allocator, DType.Float32, cells))
        {
            block = TensorComputePrimitives.GetStoragePointer(cache);
            Assert.Equal(known, cache.Storage.TakeAllocationZeroGuarantee() && GgmlBasicOps.NeverWritten(block, cache.Storage.ByteLength));
            lane.Graph.Run(b =>
            {
                NetValue s = b.State(cache);
                b.Write(b.Input(row, row.Length), b.Slice(s, 0, 8192, row.Length));
                b.Output(b.Input(new float[] { 1f }, 1));
            });
            Assert.Equal(row.Sum(), Sum(lane, cache), 1f);
            // As a slot is released: the programs bound to its device copy first (the lane keeps them for replay), then the copy.
            lane.Graph.ClearCache();
            DeviceResidency.InvalidateHostCopy(lane.Allocator, block);
        }
        using (var next = new Tensor(lane.Allocator, DType.Float32, cells))
        {
            Assert.Equal(block, TensorComputePrimitives.GetStoragePointer(next));
            Assert.Equal(known, next.Storage.TakeAllocationZeroGuarantee());
            Assert.False(next.Storage.TakeAllocationZeroGuarantee());   // consumed: later writes do not renew it
            if (known) Assert.Equal(new float[cells], Read(lane, next));
            Assert.Equal(known, GgmlBasicOps.NeverWritten(block, next.Storage.ByteLength));
            Marshal.WriteInt32(block, 4 * (cells - 7), BitConverter.SingleToInt32Bits(5f));
            lane.Graph.ClearCache();
            DeviceResidency.InvalidateHostCopy(lane.Allocator, block);
        }
        using var written = new Tensor(lane.Allocator, DType.Float32, cells);
        Assert.Equal(block, TensorComputePrimitives.GetStoragePointer(written));
        Assert.False(written.Storage.TakeAllocationZeroGuarantee());
    }

    private static float[] Read(LaneContext lane, Tensor state) => lane.Run(b => b.Scale(b.State(state), 1f));

    private static float Sum(LaneContext lane, Tensor state) => Read(lane, state).Sum();
}
