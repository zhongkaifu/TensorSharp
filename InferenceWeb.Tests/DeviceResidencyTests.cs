// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace InferenceWeb.Tests;

/// <summary>
/// D02: the owner of host bytes a backend keeps device copies of releases them through DeviceResidency, which knows which
/// backend keeps which copy (a resident weight cache by cache key, an executor's pointer cache by address): the copies go
/// before the bytes, and an address the bytes are reused at binds the new values.
/// </summary>
public sealed class DeviceResidencyTests
{
    /// <summary>A backend with a resident weight cache (as CUDA and MLX register theirs).</summary>
    private sealed class CachingAllocator : IAllocator
    {
        public BlasEnum BlasEnum => BlasEnum.DotNet;
        public int DeviceId => 0;
        public Storage Allocate(DType elementType, long elementCount) => throw new NotSupportedException();
        public float GetAllocatedMemoryRatio() => 0;
    }

    /// <summary>A backend whose executor binds host pointers (as the GGML executors do).</summary>
    private sealed class BindingAllocator : IAllocator
    {
        public BlasEnum BlasEnum => BlasEnum.DotNet;
        public int DeviceId => 0;
        public Storage Allocate(DType elementType, long elementCount) => throw new NotSupportedException();
        public float GetAllocatedMemoryRatio() => 0;
    }

    private sealed class RecordingExecutor : IGraphExecutor
    {
        public RecordingExecutor(bool binds, List<string> log) { Capabilities = new GraphCapabilities { BindsHostPointers = binds }; Log = log; }
        public List<string> Log { get; }
        public GraphCapabilities Capabilities { get; }
        public IGraphPlan Compile(GraphProgram program) => throw new NotSupportedException();
        public void SyncToHost(IntPtr data, long bytes) { }
        public void Invalidate(IntPtr data) => Log.Add($"invalidate {data}");
    }

    /// <summary>A backend that registers every allocator-keyed hand-over operation (as direct CUDA, MLX, GGML and the managed
    /// CPU backend each register their own).</summary>
    private sealed class PoolingAllocator : IAllocator
    {
        public BlasEnum BlasEnum => BlasEnum.DotNet;
        public int DeviceId => 0;
        public Storage Allocate(DType elementType, long elementCount) => throw new NotSupportedException();
        public float GetAllocatedMemoryRatio() => 0;
    }

    /// <summary>An executor whose backend registers its workspace release and its per-rank drop (as direct CUDA's and GGML's
    /// executors do).</summary>
    private sealed class RankedRecordingExecutor : IGraphExecutor
    {
        public RankedRecordingExecutor(List<string> log) => Log = log;
        public List<string> Log { get; }
        public GraphCapabilities Capabilities { get; } = new() { BindsHostPointers = true };
        public IGraphPlan Compile(GraphProgram program) => throw new NotSupportedException();
        public void SyncToHost(IntPtr data, long bytes) { }
        public void Invalidate(IntPtr data) => Log.Add($"invalidate {data}");
    }

    private static readonly List<string> s_log = new();

    static DeviceResidencyTests()
    {
        DeviceResidency.RegisterWeightReleaser(typeof(CachingAllocator), (allocator, key) => s_log.Add($"release {key}"));
        GraphExecutors.Register(typeof(BindingAllocator), _ => new RecordingExecutor(binds: true, s_log));
        GraphExecutors.Register(typeof(CachingAllocator), _ => throw new InvalidOperationException("no executor is made just to ask"));

        Type pooling = typeof(PoolingAllocator);
        GraphExecutors.Register(pooling, _ => throw new InvalidOperationException("no executor is made just to hand back"));
        DeviceResidency.RegisterWeightReleaser(pooling, (_, key) => s_log.Add($"release {key}"));
        DeviceResidency.RegisterWeightCacheClearer(pooling, _ => s_log.Add("clear weights"));
        DeviceResidency.RegisterHostCopyInvalidator(pooling, (_, data) => s_log.Add($"host copy {data}"));
        DeviceResidency.RegisterHostRangeReleaser(pooling, (_, ranges, keys) =>
        {
            s_log.Add($"ranges {ranges.Count} keys {keys.Count}");
            return ranges.Count + keys.Count;
        });
        DeviceResidency.RegisterScratchReleaser(pooling, _ => s_log.Add("scratch"));
        DeviceResidency.RegisterPoolTrimmer(pooling, _ => s_log.Add("trim pool"));
        DeviceResidency.RegisterSharedCacheClearer(pooling, _ => s_log.Add("clear shared cache"));
        DeviceResidency.RegisterRecycledHostTrimmer(pooling, _ => s_log.Add("trim recycled"));
        DeviceResidency.RegisterSynchronizer(pooling, _ => s_log.Add("sync"));
        DeviceResidency.RegisterWorkspaceReleaser(typeof(RankedRecordingExecutor), x => ((RankedRecordingExecutor)x).Log.Add("workspaces"));
        DeviceResidency.RegisterRankInvalidator(typeof(RankedRecordingExecutor), (x, rank, data) =>
        {
            var log = ((RankedRecordingExecutor)x).Log;
            log.Add($"rank {rank}");
            x.Invalidate(data);
            log.Add("rank restored");
        });
    }

    /// <summary>Every hand-over operation goes to what the allocator's backend registered, and nowhere else: an allocator of a
    /// backend that registered none of them (or none at all) is left alone, no executor is made to ask, and nothing waits
    /// unless the backend registered a wait.</summary>
    [Fact]
    public void HandOverOperationsRouteByTheAllocatorsTypeAndLeaveOtherBackendsAlone()
    {
        lock (s_log)
        {
            var ranges = new List<(IntPtr Base, long Length)> { ((IntPtr)0x1000, 64) };
            var keys = new List<IntPtr> { (IntPtr)0x3000 };
            foreach (IAllocator? other in new IAllocator?[] { null, new CachingAllocator(), new BindingAllocator() })
            {
                s_log.Clear();
                DeviceResidency.ClearResidentWeights(other);
                DeviceResidency.InvalidateHostCopy(other, (IntPtr)0x2000);
                Assert.Equal(0, DeviceResidency.ReleaseHostRanges(other, ranges, keys));
                DeviceResidency.ReleaseComputeScratch(other);
                DeviceResidency.TrimPool(other);
                DeviceResidency.ClearSharedCache(other);
                DeviceResidency.TrimRecycledHostMemory(other);
                DeviceResidency.Synchronize(other);
                Assert.False(DeviceResidency.PoolsDeviceBlocks(other));
                Assert.False(DeviceResidency.ReleasesHostRanges(other));
                Assert.Empty(s_log);
            }

            s_log.Clear();
            var pooling = new PoolingAllocator();
            Assert.True(DeviceResidency.PoolsDeviceBlocks(pooling));
            Assert.True(DeviceResidency.ReleasesHostRanges(pooling));
            Assert.True(DeviceResidency.ReleaseResidentWeight(pooling, (IntPtr)0x1000));
            DeviceResidency.ClearResidentWeights(pooling);
            DeviceResidency.InvalidateHostCopy(pooling, (IntPtr)0x2000);
            DeviceResidency.InvalidateHostCopy(pooling, IntPtr.Zero);   // no bytes, nothing to drop
            Assert.Equal(2, DeviceResidency.ReleaseHostRanges(pooling, ranges, keys));
            DeviceResidency.ReleaseComputeScratch(pooling);
            DeviceResidency.Synchronize(pooling);
            DeviceResidency.TrimPool(pooling);
            DeviceResidency.ClearSharedCache(pooling);
            DeviceResidency.TrimRecycledHostMemory(pooling);
            Assert.Equal(new[]
            {
                "release 4096", "clear weights", "host copy 8192", "ranges 1 keys 1", "scratch", "sync", "trim pool",
                "clear shared cache", "trim recycled",
            }, s_log);

            // The resident-weight release asks nothing of a backend that keeps no weights by cache key (no executor either).
            s_log.Clear();
            Assert.False(DeviceResidency.ReleaseResidentWeight(new BindingAllocator(), (IntPtr)0x1000));
            Assert.False(DeviceResidency.ReleaseResidentWeight(null, (IntPtr)0x1000));
            Assert.True(DeviceResidency.ReleaseResidentWeight(new CachingAllocator(), IntPtr.Zero));
            Assert.Empty(s_log);
        }
    }

    /// <summary>The executor-keyed operations: a registered executor's workspaces and per-rank drop (the device made active
    /// around it, restored after); an executor whose backend registered no per-rank drop is told directly, and one that keeps
    /// no workspaces is left alone.</summary>
    [Fact]
    public void ExecutorOperationsRouteByTheExecutorsType()
    {
        lock (s_log)
        {
            var ranked = new RankedRecordingExecutor(new List<string>());
            DeviceResidency.ReleaseWorkspaces(ranked);
            DeviceResidency.InvalidateOnRank(ranked, 1, (IntPtr)0x2000);
            Assert.Equal(new[] { "workspaces", "rank 1", "invalidate 8192", "rank restored" }, ranked.Log);

            s_log.Clear();
            var plain = new RecordingExecutor(binds: true, s_log);
            DeviceResidency.ReleaseWorkspaces(plain);
            DeviceResidency.ReleaseWorkspaces(null);
            Assert.Empty(s_log);
            DeviceResidency.InvalidateOnRank(plain, 1, (IntPtr)0x2000);
            Assert.Equal(new[] { "invalidate 8192" }, s_log);
        }
    }

    /// <summary>The managed CPU backend's registration: its recycling allocator's kept buffers go back to the C allocator, and
    /// a second trim (or a trim of an allocator that keeps nothing) does nothing. Its pool is no device pool.</summary>
    [Fact]
    public void TheManagedCpuBackendTrimsItsRecycledBuffers()
    {
        using var cpu = new RecyclingCpuAllocator(BlasEnum.DotNet, 1L << 30);
        new Tensor(cpu, DType.Float32, RecyclingCpuAllocator.MinRecycledBytes).Dispose();
        Assert.True(cpu.RetainedBytes > 0);
        Assert.False(DeviceResidency.PoolsDeviceBlocks(cpu));
        DeviceResidency.TrimPool(cpu);   // not a device pool: kept
        DeviceResidency.ClearSharedCache(cpu);
        Assert.True(cpu.RetainedBytes > 0);
        DeviceResidency.TrimRecycledHostMemory(cpu);
        Assert.Equal(0, cpu.RetainedBytes);
        DeviceResidency.TrimRecycledHostMemory(cpu);
        Assert.Equal(0, cpu.RetainedBytes);
        DeviceResidency.TrimRecycledHostMemory(new CpuAllocator(BlasEnum.DotNet));
    }

    /// <summary>The GGML backends' registrations: they keep copies by host address and by host range and share a graph scratch,
    /// and pool no device blocks of their own. The per-rank drop restores the active rank; dropping bytes never bound is a
    /// no-op.</summary>
    [Fact]
    public void TheGgmlBackendsRegisterTheirHostCopiesScratchAndRankedDrop()
    {
        GgmlBackendType type = TestGates.PinnedGgmlBackendType;
        var ggml = new GgmlAllocator(new GgmlContext([0], type), 0);
        Assert.True(DeviceResidency.ReleasesHostRanges(ggml));
        Assert.False(DeviceResidency.PoolsDeviceBlocks(ggml));
        Assert.False(DeviceResidency.KeepsWeightCopies(ggml));
        IntPtr host = Marshal.AllocHGlobal(256);
        try
        {
            DeviceResidency.InvalidateHostCopy(ggml, host);
            int active = GgmlBasicOps.GetActiveRank();
            DeviceResidency.InvalidateOnRank(GgmlGraphExecutor.For(type), 0, host);
            Assert.Equal(active, GgmlBasicOps.GetActiveRank());
        }
        finally { Marshal.FreeHGlobal(host); }
    }

    [Fact]
    public void AResidentWeightCacheDropsItsCopyByCacheKey()
    {
        lock (s_log)
        {
            s_log.Clear();
            Assert.True(DeviceResidency.KeepsWeightCopies(new CachingAllocator()));
            DeviceResidency.ReleaseWeightCopies(new CachingAllocator(), (IntPtr)0x1000, (IntPtr)0x2000);
            Assert.Equal(new[] { "release 4096" }, s_log);

            // An executor the caller names (one that also bound the host blocks) is told as well.
            s_log.Clear();
            var named = new RecordingExecutor(binds: false, s_log);
            DeviceResidency.ReleaseWeightCopies(new CachingAllocator(), (IntPtr)0x1000, (IntPtr)0x2000, named);
            Assert.Equal(new[] { "release 4096", "invalidate 8192" }, s_log);
        }
    }

    [Fact]
    public void AnExecutorThatBindsHostPointersDropsItsCopyByAddress()
    {
        lock (s_log)
        {
            s_log.Clear();
            Assert.False(DeviceResidency.KeepsWeightCopies(new BindingAllocator()));
            DeviceResidency.ReleaseWeightCopies(new BindingAllocator(), (IntPtr)0x1000, (IntPtr)0x2000);
            Assert.Equal(new[] { "invalidate 8192" }, s_log);

            // Nothing to drop for an executor that binds nothing, unless the caller names it.
            s_log.Clear();
            DeviceResidency.InvalidateBound((IntPtr)0x2000, new RecordingExecutor(binds: false, s_log));
            Assert.Empty(s_log);
            DeviceResidency.Invalidate((IntPtr)0x2000, new RecordingExecutor(binds: false, s_log));
            Assert.Single(s_log);
        }
    }

    [Fact]
    public void ALeaseDropsTheCopiesBeforeTheBytesAndOnlyOnce()
    {
        lock (s_log)
        {
            s_log.Clear();
            var allocator = new CpuAllocator(BlasEnum.DotNet);
            var tensor = new Tensor(allocator, DType.Float32, 16);
            IntPtr data = TensorComputePrimitives.GetStoragePointer(tensor);
            var executor = new RecordingExecutor(binds: true, s_log);
            var lease = new ResidentTensorLease(tensor, executor);
            Assert.Same(tensor, lease.Tensor);
            lease.Dispose();
            Assert.Equal(new[] { $"invalidate {data}" }, s_log);
            Assert.Null(lease.Tensor);
            lease.Dispose();   // a second release does nothing
            Assert.Single(s_log);
        }
    }

    /// <summary>The address-reuse hazard the release protocol closes, on a device that keeps copies by address: a weight is
    /// made resident, released through DeviceResidency, and new bytes are written at the same address; the next upload
    /// carries the new bytes, never the stale copy.</summary>
    [CudaFact(GgmlBackend = BackendType.GgmlCuda)]
    public void AReleasedAddressBindsTheNewBytesOnTheDevice()
    {
        GgmlGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);
        const int floats = 64 * 1024;
        long bytes = (long)floats * sizeof(float);
        IntPtr host = Marshal.AllocHGlobal((IntPtr)bytes);
        try
        {
            float[] first = Values(floats, 1), second = Values(floats, 2);
            Marshal.Copy(first, 0, host, floats);
            var weight = new Weight(host, floats, 1, bytes);
            Assert.Equal(1, executor.Preload(new List<IGraphWeight> { weight }, "device-residency-test"));
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(host, bytes));

            DeviceResidency.ReleaseWeightCopies(null, IntPtr.Zero, host, executor);
            Assert.False(GgmlBasicOps.HasResidentDeviceCopy(host, bytes), "the release left the old device copy");

            Marshal.Copy(second, 0, host, floats);
            Assert.Equal(1, executor.Preload(new List<IGraphWeight> { weight }, "device-residency-test"));
            Assert.True(GgmlBasicOps.HasResidentDeviceCopy(host, bytes));
            Assert.Equal(second, Download(host, floats));
        }
        finally
        {
            executor.Invalidate(host);
            Marshal.FreeHGlobal(host);
        }
    }

    private sealed record Weight(IntPtr Data, long Ne0, long Ne1, long Bytes) : IGraphWeight
    {
        public int Format => 0;   // F32
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    private static float[] Values(int count, int seed)
    {
        var rng = new Random(seed);
        var v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
        return v;
    }

    private static float[] Download(IntPtr key, int count)
    {
        var values = new float[count];
        var pin = GCHandle.Alloc(values, GCHandleType.Pinned);
        try
        {
            long length = (long)count * sizeof(float);
            int copied = GgmlBasicOps.DownloadDeviceCopyRanges(key, pin.AddrOfPinnedObject(),
                new long[] { 0 }, new long[] { 0 }, new long[] { length });
            // -1: the download of a cached copy is single-device, and a multi-device context earlier in the process (a
            // tensor-parallel or layer-split ggml_cuda model; nothing returns the backend to one device) left it several.
            // A graph's weight leaf binds the same copy by its host address on the active device.
            if (copied == -1) return ReadThroughGraph(key, values, pin.AddrOfPinnedObject(), length);
            Assert.Equal(1, copied);
            return values;
        }
        finally { pin.Free(); }
    }

    private static float[] ReadThroughGraph(IntPtr key, float[] values, IntPtr dst, long length)
    {
        using var graph = new GgmlGraph(8);
        int weight = graph.Leaf(GgmlLeafRole.Weight, GgmlType.F32, [values.Length], key, length);
        graph.Output(graph.Op(GgmlGraphOp.Cont, weight), dst, length);
        Assert.True(graph.Run([], [], []), GgmlBasicOps.LastNativeError());
        Assert.True(graph.IsResident(weight), "the weight leaf was uploaded, not bound to the device copy");
        return values;
    }
}
