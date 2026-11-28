// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Models.Placement;

namespace InferenceWeb.Tests;

/// <summary>
/// The direct-CUDA group's subgroups (<see cref="ISubgroupCapableGroup"/>): a pipeline stage's all-reduce runs on the
/// stage's GPUs only, through a peer communicator over those devices, and leaves the host fallback's bits. A sum of two
/// partials is exact on every path; longer sums run in rank order on every path, so those match too. These tests need
/// several GPUs and skip elsewhere; the logic they share with the simulated devices runs on any machine in
/// <see cref="StageCollectiveSubgroupTests"/>.
/// </summary>
public sealed class CudaStageSubgroupTests
{
    private static Tensor[] Partials(Func<int, IAllocator> allocator, int ranks, int n, int seed, out float[][] values)
    {
        var random = new Random(seed);
        values = new float[ranks][];
        var tensors = new Tensor[ranks];
        for (int r = 0; r < ranks; r++)
        {
            values[r] = new float[n];
            for (int i = 0; i < n; i++) values[r][i] = (float)(random.NextDouble() - 0.5);
            tensors[r] = new Tensor(allocator(r), DType.Float32, n);
            tensors[r].SetElementsAsFloat(values[r]);
        }
        return tensors;
    }

    private static float[] RankOrderSum(float[][] parts)
    {
        var sum = (float[])parts[0].Clone();
        for (int r = 1; r < parts.Length; r++)
            for (int i = 0; i < sum.Length; i++)
                sum[i] += parts[r][i];
        return sum;
    }

    private static void AssertSums(Tensor[] tensors, float[] want, string what)
    {
        for (int r = 0; r < tensors.Length; r++)
        {
            float[] got = tensors[r].GetElementsAsFloat(want.Length);
            Assert.True(got.AsSpan().SequenceEqual(want), $"{what}: rank {r}'s sum differs");
        }
    }

    [MultiCudaFact(2)]
    public void ASubgroupSharesTheParentsDevicesAndRefusesOtherDevicesPartials()
    {
        using var group = new TensorParallelGroup(2);
        Assert.True(group.TryCreateSubgroup(0, 2, out ITensorParallelGroup split));
        var subgroup = Assert.IsType<TensorParallelGroup>(split);
        Assert.True(subgroup.IsSubgroup);
        Assert.Same(group.GetAllocator(0), subgroup.GetAllocator(0));
        Assert.Same(group.GetAllocator(1), subgroup.GetAllocator(1));
        Assert.Equal(group.Communicator.DeviceOrdered, subgroup.Communicator.DeviceOrdered);

        const int n = 4096;
        Tensor[] tensors = Partials(subgroup.GetAllocator, 2, n, seed: 3, out float[][] values);
        Tensor misplaced = new(group.GetAllocator(0), DType.Float32, n);
        try
        {
            subgroup.AllReduce(tensors);
            AssertSums(tensors, RankOrderSum(values), "the subgroup");
            CollectiveCounts counts = subgroup.Collectives.Snapshot();
            Assert.Equal(1, counts.AllReduces);
            Assert.Equal((long)n * sizeof(float), counts.PayloadBytes);
            if (subgroup.Communicator.DeviceOrdered)
                Assert.Equal(new CollectiveCounts(1, 1, 0, n * sizeof(float), 0, 0), counts);
            Assert.Equal(default(CollectiveCounts), group.Collectives.Snapshot());

            // Both partials on device 0: the subgroup's rank 1 is device 1.
            Assert.Throws<ArgumentException>(() => subgroup.AllReduce(new[] { tensors[0], misplaced }));
            Assert.Throws<ArgumentException>(() => subgroup.AllReduce(new[] { tensors[0] }));

            // Disposing the subgroup leaves the parent reducing on the same devices.
            subgroup.Dispose();
            Assert.Throws<ObjectDisposedException>(() => subgroup.AllReduce(tensors));
            for (int r = 0; r < 2; r++) tensors[r].SetElementsAsFloat(values[r]);
            group.AllReduce(tensors);
            AssertSums(tensors, RankOrderSum(values), "the parent after its subgroup was disposed");
            Assert.Equal(1, group.Collectives.Snapshot().AllReduces);
        }
        finally
        {
            misplaced.Dispose();
            foreach (Tensor t in tensors) t.Dispose();
        }

        // A one-rank subgroup has nothing to reduce.
        Assert.True(group.TryCreateSubgroup(1, 1, out ITensorParallelGroup one));
        Assert.False(one.IsActive);
        Assert.Throws<ArgumentOutOfRangeException>(() => group.TryCreateSubgroup(1, 2, out _));
        one.Dispose();
    }

    /// <summary>A subgroup that does not start at device 0 (ranks [1, 3) of three GPUs) reduces on its devices through both
    /// of its communicator's paths: the device-ordered one and the host-synchronized reduce-to-zero, whose contexts are
    /// looked up by rank rather than by device ordinal.</summary>
    [MultiCudaFact(3)]
    public void ASubgroupAwayFromDeviceZeroReducesOnItsDevices()
    {
        using var group = new TensorParallelGroup(3);
        SubgroupAwayFromRankZeroReducesOnItsDevices(group);
    }

    /// <summary>A direct-CUDA group follows the placement's <c>--tp</c> device list: rank 0 on GPU 1 and rank 1 on GPU 0,
    /// and its reduction sums in rank order there. A list naming one GPU twice is refused outside tests.</summary>
    [MultiCudaFact(2)]
    public void AGroupRunsOnThePlacementsDeviceList()
    {
        Assert.Throws<ArgumentException>(() => new TensorParallelGroup(new[] { 0, 0 }));
        var placement = ModelPlacementOptions.Default with { TpDegree = 2, TpDevices = "1,0" };
        TensorSharp.Models.Backends.BackendSession session = TensorSharp.Models.Backends.BackendSessions.Create(
            new TensorSharp.Models.Backends.BackendSessionRequest(BackendType.Cuda, 2, 1, null, null, placement));
        try
        {
            var group = Assert.IsType<TensorParallelGroup>(session.TensorParallelGroup);
            Assert.Equal(1, ((CudaAllocator)group.GetAllocator(0)).DeviceId);
            Assert.Equal(0, ((CudaAllocator)group.GetAllocator(1)).DeviceId);
            const int n = 4096 * 5;
            Tensor[] tensors = Partials(group.GetAllocator, 2, n, seed: 41, out float[][] values);
            try
            {
                group.AllReduce(tensors);
                AssertSums(tensors, RankOrderSum(values), "ranks on GPUs [1, 0]");
            }
            finally
            {
                foreach (Tensor t in tensors) t.Dispose();
            }
        }
        finally
        {
            session.TensorParallelGroup?.Dispose();   // the communicator first, then (idempotently) the session's rank-0 allocator
            session.Release();
        }
    }

    /// <summary>The same on two GPUs, three ranks on devices [0, 1, 0] (rank 2 shares GPU 0 with rank 0, each its own
    /// allocator and stream): the subgroup's ranks [1, 3) sit on devices 1 and 0, so rank and device ordinal differ and a
    /// lookup by ordinal would take rank 0's context. Rank 0's tensor, on the same GPU as the subgroup's rank 1, must stay
    /// untouched. Coverage of the rank mapping, not of a three-GPU link.</summary>
    [MultiCudaFact(2)]
    public void ASubgroupAwayFromRankZeroReducesOnItsDevicesWithRanksSharingGpus()
    {
        using var group = new TensorParallelGroup(new[] { 0, 1, 0 }, allowSharedDevices: true);
        SubgroupAwayFromRankZeroReducesOnItsDevices(group);
    }

    private static void SubgroupAwayFromRankZeroReducesOnItsDevices(TensorParallelGroup group)
    {
        Assert.True(group.TryCreateSubgroup(1, 2, out ITensorParallelGroup split));
        using var subgroup = (TensorParallelGroup)split;
        Assert.Equal(1, subgroup.FirstRank);
        Assert.Equal(((CudaAllocator)group.GetAllocator(1)).DeviceId, ((CudaAllocator)subgroup.GetAllocator(0)).DeviceId);
        const int n = 1024 * 37;
        Tensor outside = new(group.GetAllocator(0), DType.Float32, n);
        outside.SetElementsAsFloat(Enumerable.Repeat(7f, n).ToArray());
        try
        {
            foreach (bool hostSynchronized in new[] { false, true })
            {
                subgroup.Communicator.HostSynchronizedForTests = hostSynchronized;
                Tensor[] tensors = Partials(subgroup.GetAllocator, 2, n, seed: hostSynchronized ? 5 : 6, out float[][] values);
                try
                {
                    subgroup.AllReduce(tensors);
                    AssertSums(tensors, RankOrderSum(values), hostSynchronized ? "reduce-to-zero" : "device-ordered");
                }
                finally
                {
                    foreach (Tensor t in tensors) t.Dispose();
                }
            }
            Assert.True(outside.GetElementsAsFloat(n).All(v => v == 7f), "device 0, outside the subgroup, was written");
            Assert.Equal(2, subgroup.Collectives.Snapshot().AllReduces);
        }
        finally
        {
            subgroup.Communicator.HostSynchronizedForTests = false;
            outside.Dispose();
        }
    }

    /// <summary>A 2 x 2 mesh over four GPUs: each stage's group is a subgroup over its two devices, reducing one stage
    /// leaves the other's partials alone, both match the host-staged sum exactly, and after the mesh is disposed the
    /// whole group still reduces over all four.</summary>
    [MultiCudaFact(4)]
    public void HybridStagesReduceOverTheirOwnGpus()
    {
        using var group = new TensorParallelGroup(4);
        HybridStagesReduceOverTheirOwnRanks(group);
    }

    /// <summary>The same 2 x 2 mesh on two GPUs, ranks on devices [0, 1, 0, 1]: stage 1's ranks 2 and 3 are devices 0 and 1,
    /// so its subgroup's contexts must be found by rank. Coverage of the stage mapping and isolation, not of four GPUs.</summary>
    [MultiCudaFact(2)]
    public void HybridStagesReduceOverTheirOwnRanksWithRanksSharingGpus()
    {
        using var group = new TensorParallelGroup(new[] { 0, 1, 0, 1 }, allowSharedDevices: true);
        HybridStagesReduceOverTheirOwnRanks(group);
    }

    private static void HybridStagesReduceOverTheirOwnRanks(TensorParallelGroup group)
    {
        var mesh = new DeviceMesh(2, 2, d => group.GetAllocator(d), group, new LayerSplitPlan(4, 2));
        const int n = 2048 * 3;
        var tensors = new Tensor[2][];
        var values = new float[2][][];
        try
        {
            for (int s = 0; s < 2; s++)
            {
                Assert.Equal(StageCollectivePath.DeviceSubgroup, mesh.CollectivePath(s));
                var stage = Assert.IsType<TensorParallelGroup>(mesh.Group(s));
                for (int r = 0; r < 2; r++) Assert.Same(group.GetAllocator(2 * s + r), stage.GetAllocator(r));
                tensors[s] = Partials(r => mesh.Allocator(s, r), 2, n, seed: 10 + s, out values[s]);
            }

            mesh.AllReduce(1, tensors[1]);
            AssertSums(tensors[1], RankOrderSum(values[1]), "stage 1");
            for (int r = 0; r < 2; r++)
                Assert.True(tensors[0][r].GetElementsAsFloat(n).AsSpan().SequenceEqual(values[0][r]), $"stage 0 rank {r} was written");
            Assert.Equal(0, mesh.StageCollectives(0).Snapshot().AllReduces);
            Assert.Equal(1, mesh.StageCollectives(1).Snapshot().AllReduces);

            // The host fallback's sum of the same partials, bit for bit.
            mesh.AllReduce(0, tensors[0]);
            Tensor[] copies = Partials(r => mesh.Allocator(0, r), 2, n, seed: 10, out _);
            try
            {
                SimulatedDeviceGroup.HostAllReduce(copies);
                for (int r = 0; r < 2; r++)
                    Assert.True(tensors[0][r].GetElementsAsFloat(n).AsSpan().SequenceEqual(copies[r].GetElementsAsFloat(n)),
                        $"stage 0 rank {r}: the subgroup's sum differs from the host fallback's");
            }
            finally
            {
                foreach (Tensor t in copies) t.Dispose();
            }

            mesh.Dispose();
            Tensor[] all = Partials(group.GetAllocator, 4, n, seed: 30, out float[][] allValues);
            try
            {
                group.AllReduce(all);
                AssertSums(all, RankOrderSum(allValues), "the whole group after the mesh was disposed");
            }
            finally
            {
                foreach (Tensor t in all) t.Dispose();
            }
        }
        finally
        {
            mesh.Dispose();
            foreach (Tensor[] stage in tensors)
                if (stage != null) foreach (Tensor t in stage) t.Dispose();
        }
    }
}
