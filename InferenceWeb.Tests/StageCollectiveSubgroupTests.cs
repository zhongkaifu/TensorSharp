// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A hybrid placement's per-stage collectives (DeviceMesh over P stages x T ranks) as a capability of the device group
// (ISubgroupCapableGroup), with the host-staged sum as the explicit fallback. Devices are simulated (SimulatedDeviceGroup's
// host allocators), so this is evidence of membership, rank mapping, numerics, counting and lifetime, not of GPU speed;
// the direct-CUDA subgroup's checks are in CudaStageSubgroupTests and need several GPUs.
using System.Threading;
using System.Threading.Tasks;

using TensorSharp;
using TensorSharp.Models.Placement;

namespace InferenceWeb.Tests;

public sealed class StageCollectiveSubgroupTests
{
    private const int Elements = 97;

    private static DeviceMesh Mesh(ITensorParallelGroup group, int stages, int tp)
        => new(stages, tp, d => group.GetAllocator(d), group, stages > 1 ? new LayerSplitPlan(2 * stages, stages) : null);

    /// <summary>One partial on every device of the mesh: device d's element i is a value no other device holds, so a sum
    /// that reached across stages, or a write to a tensor it did not own, shows.</summary>
    private static (Tensor[][] Tensors, float[][][] Values) Partials(DeviceMesh mesh, int seed)
    {
        var random = new Random(seed);
        var tensors = new Tensor[mesh.Stages][];
        var values = new float[mesh.Stages][][];
        for (int s = 0; s < mesh.Stages; s++)
        {
            tensors[s] = new Tensor[mesh.TensorParallel];
            values[s] = new float[mesh.TensorParallel][];
            for (int r = 0; r < mesh.TensorParallel; r++)
            {
                values[s][r] = Enumerable.Range(0, Elements).Select(_ => (float)(random.NextDouble() - 0.5) * 3).ToArray();
                tensors[s][r] = new Tensor(mesh.Allocator(s, r), DType.Float32, Elements);
                tensors[s][r].SetElementsAsFloat(values[s][r]);
            }
        }
        return (tensors, values);
    }

    /// <summary>The rank-order sum the host loop makes: ((p0 + p1) + p2) ..., in F32.</summary>
    private static float[] RankOrderSum(float[][] parts)
    {
        var sum = (float[])parts[0].Clone();
        for (int r = 1; r < parts.Length; r++)
            for (int i = 0; i < sum.Length; i++)
                sum[i] += parts[r][i];
        return sum;
    }

    private static void DisposeAll(Tensor[][] tensors)
    {
        foreach (Tensor[] stage in tensors)
            foreach (Tensor t in stage)
                t.Dispose();
    }

    // ---------------------------------------------------------------- membership and rank mapping

    [Fact]
    public void ASubgroupIsTheParentsRunOfRanksOnTheSameAllocators()
    {
        using var parent = new SimulatedDeviceGroup(6);
        Assert.True(parent.TryCreateSubgroup(2, 3, out ITensorParallelGroup subgroup));
        using (subgroup)
        {
            var split = Assert.IsType<SimulatedDeviceGroup>(subgroup);
            Assert.Equal(3, split.Degree);
            Assert.True(split.IsActive);
            Assert.Equal(3, split.GlobalDegree);
            Assert.Equal(0, split.GlobalRankOffset);
            Assert.Equal(1, split.NodeCount);
            Assert.Equal(2, split.FirstRank);
            for (int r = 0; r < 3; r++)
                Assert.Same(parent.GetAllocator(2 + r), split.GetAllocator(r));
            Assert.Throws<NotSupportedException>(() => split.BroadcastControl(0, []));
        }
        // A one-rank subgroup reduces nothing; the last run of ranks is allowed.
        Assert.True(parent.TryCreateSubgroup(5, 1, out ITensorParallelGroup last));
        using (last)
        {
            Assert.False(last.IsActive);
            Assert.Same(parent.GetAllocator(5), last.GetAllocator(0));
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StageRanksMapToGlobalDevices(bool splittable)
    {
        const int stages = 3, tp = 2;
        ITensorParallelGroup group = splittable ? new SimulatedDeviceGroup(stages * tp) : new HostOnlyDeviceGroup(stages * tp);
        using (group)
        using (DeviceMesh mesh = Mesh(group, stages, tp))
        {
            for (int s = 0; s < stages; s++)
            {
                Assert.Equal(splittable ? StageCollectivePath.DeviceSubgroup : StageCollectivePath.HostFallback, mesh.CollectivePath(s));
                ITensorParallelGroup stage = mesh.Group(s);
                Assert.NotSame(group, stage);
                Assert.Equal(tp, stage.Degree);
                Assert.Equal(tp, stage.GlobalDegree);
                Assert.Equal(0, stage.GlobalRankOffset);
                for (int r = 0; r < tp; r++)
                {
                    Assert.Equal(s * tp + r, mesh.GlobalDevice(s, r));
                    Assert.Same(group.GetAllocator(s * tp + r), stage.GetAllocator(r));
                    Assert.Same(group.GetAllocator(s * tp + r), mesh.Allocator(s, r));
                }
                var visited = new List<int>();
                mesh.RunPerRank(s, r => visited.Add(r));
                Assert.Equal(Enumerable.Range(0, tp), visited);
            }
        }
    }

    [Fact]
    public void OneStageKeepsTheWholeGroupAndSingleDeviceStagesHaveNone()
    {
        using var group = new SimulatedDeviceGroup(2);
        using (DeviceMesh tp = Mesh(group, 1, 2))
        {
            Assert.Same(group, tp.Group(0));
            Assert.Equal(StageCollectivePath.WholeGroup, tp.CollectivePath(0));
            Assert.Same(group.Collectives, tp.StageCollectives(0));
        }
        // The mesh does not own the whole group: disposing it leaves the group alive.
        Assert.False(group.IsDisposed);

        using DeviceMesh split = new(3, 1, d => group.GetAllocator(0), null, new LayerSplitPlan(3, 3));
        for (int s = 0; s < 3; s++)
        {
            Assert.Null(split.Group(s));
            Assert.Equal(StageCollectivePath.None, split.CollectivePath(s));
            Assert.Null(split.StageCollectives(s));
        }
        split.AllReduce(1, null);   // nothing to reduce on a single-device stage
        Assert.Equal(default(CollectiveCounts), split.TotalCollectives());
        Assert.Throws<ArgumentOutOfRangeException>(() => split.CollectivePath(3));
    }

    // ---------------------------------------------------------------- the collective covers only its stage

    [Theory]
    [InlineData(true, 2)]
    [InlineData(true, 3)]
    [InlineData(false, 2)]
    [InlineData(false, 3)]
    public void AStageReducesOnlyItsOwnRanks(bool splittable, int tp)
    {
        const int stages = 3;
        ITensorParallelGroup group = splittable ? new SimulatedDeviceGroup(stages * tp) : new HostOnlyDeviceGroup(stages * tp);
        using (group)
        using (DeviceMesh mesh = Mesh(group, stages, tp))
        {
            var (tensors, values) = Partials(mesh, seed: 3 + tp);
            try
            {
                mesh.AllReduce(1, tensors[1]);
                float[] want = RankOrderSum(values[1]);
                for (int r = 0; r < tp; r++)
                    Assert.Equal(want, tensors[1][r].GetElementsAsFloat(Elements));
                foreach (int other in new[] { 0, 2 })
                    for (int r = 0; r < tp; r++)
                        Assert.Equal(values[other][r], tensors[other][r].GetElementsAsFloat(Elements));
                // Only stage 1 counted a reduction.
                Assert.Equal(0, mesh.StageCollectives(0).Snapshot().AllReduces);
                Assert.Equal(1, mesh.StageCollectives(1).Snapshot().AllReduces);
                Assert.Equal(0, mesh.StageCollectives(2).Snapshot().AllReduces);
            }
            finally
            {
                DisposeAll(tensors);
            }
        }
    }

    /// <summary>The subgroup path and the host fallback leave every rank the same bits, the rank-order F32 sum, stage by
    /// stage and step after step (each round feeds the previous round's sums back in, as a decode step's residual does).</summary>
    [Theory]
    [InlineData(2, 2)]
    [InlineData(2, 3)]
    [InlineData(3, 4)]
    public void TheSubgroupPathMatchesTheHostFallbackExactly(int stages, int tp)
    {
        float[][][] viaSubgroup = Rounds(new SimulatedDeviceGroup(stages * tp), stages, tp, StageCollectivePath.DeviceSubgroup);
        float[][][] viaHost = Rounds(new HostOnlyDeviceGroup(stages * tp), stages, tp, StageCollectivePath.HostFallback);
        for (int s = 0; s < stages; s++)
            for (int r = 0; r < tp; r++)
                Assert.True(viaSubgroup[s][r].AsSpan().SequenceEqual(viaHost[s][r]), $"stage {s} rank {r}: the paths' sums differ");
    }

    private static float[][][] Rounds(ITensorParallelGroup group, int stages, int tp, StageCollectivePath expected)
    {
        using (group)
        using (DeviceMesh mesh = Mesh(group, stages, tp))
        {
            for (int s = 0; s < stages; s++) Assert.Equal(expected, mesh.CollectivePath(s));
            var (tensors, values) = Partials(mesh, seed: 17);
            try
            {
                float[][] expect = Enumerable.Range(0, stages).Select(s => RankOrderSum(values[s])).ToArray();
                for (int round = 0; round < 4; round++)
                {
                    for (int s = 0; s < stages; s++)
                    {
                        mesh.AllReduce(s, tensors[s]);
                        for (int r = 0; r < tp; r++)
                            Assert.Equal(expect[s], tensors[s][r].GetElementsAsFloat(Elements));
                        // Every rank's next partial: its share of the sum plus its own term.
                        var next = new float[tp][];
                        for (int r = 0; r < tp; r++)
                        {
                            next[r] = expect[s].Select((v, i) => v * 0.5f + values[s][r][i] * (round + 1)).ToArray();
                            tensors[s][r].SetElementsAsFloat(next[r]);
                        }
                        expect[s] = RankOrderSum(next);
                    }
                }
                for (int s = 0; s < stages; s++) mesh.AllReduce(s, tensors[s]);
                return tensors.Select(stage => stage.Select(t => t.GetElementsAsFloat(Elements)).ToArray()).ToArray();
            }
            finally
            {
                DisposeAll(tensors);
            }
        }
    }

    /// <summary>Pipelined stages reduce from their own threads at the same time; the subgroups share nothing but the
    /// parent's allocators, and the counters are atomic.</summary>
    [Fact]
    public void StagesReduceConcurrently()
    {
        const int stages = 4, tp = 2, rounds = 50;
        using var group = new SimulatedDeviceGroup(stages * tp);
        using DeviceMesh mesh = Mesh(group, stages, tp);
        var (tensors, values) = Partials(mesh, seed: 5);
        try
        {
            Parallel.For(0, stages, new ParallelOptions { MaxDegreeOfParallelism = stages }, s =>
            {
                float[] sum = RankOrderSum(values[s]);
                for (int k = 0; k < rounds; k++)
                {
                    for (int r = 0; r < tp; r++) tensors[s][r].SetElementsAsFloat(values[s][r]);
                    mesh.AllReduce(s, tensors[s]);
                    for (int r = 0; r < tp; r++)
                        Assert.Equal(sum, tensors[s][r].GetElementsAsFloat(Elements));
                }
            });
            for (int s = 0; s < stages; s++)
                Assert.Equal(rounds, mesh.StageCollectives(s).Snapshot().AllReduces);
            Assert.Equal(stages * rounds, mesh.TotalCollectives().AllReduces);
            Assert.Equal(0, group.AllReduceCount);
        }
        finally
        {
            DisposeAll(tensors);
        }
    }

    // ---------------------------------------------------------------- fallback

    [Fact]
    public void AGroupWithoutTheCapabilityFallsBackToTheHostSum()
    {
        using var group = new HostOnlyDeviceGroup(4);
        using DeviceMesh mesh = Mesh(group, 2, 2);
        for (int s = 0; s < 2; s++)
        {
            Assert.Equal(StageCollectivePath.HostFallback, mesh.CollectivePath(s));
            Assert.Contains("has no subgroup collective", mesh.CollectiveRoute(s));
        }
        Assert.Contains("2 stages, each through the host", mesh.DescribeCollectives());
        var (tensors, values) = Partials(mesh, seed: 9);
        try
        {
            mesh.AllReduce(0, tensors[0]);
            // The fallback waits for the whole device group, then sums through host memory; the group's own
            // collective is never asked to reduce part of its devices.
            Assert.Equal(1, group.Synchronizations);
            Assert.Equal(0, group.Inner.AllReduceCount);
            Assert.Equal(RankOrderSum(values[0]), tensors[0][1].GetElementsAsFloat(Elements));
        }
        finally
        {
            DisposeAll(tensors);
        }
    }

    [Fact]
    public void AGroupThatDeclinesFallsBackToTheHostSum()
    {
        using var group = new SplittingGroup(4, (inner, first, degree) => null);
        using DeviceMesh mesh = Mesh(group, 2, 2);
        Assert.Equal(StageCollectivePath.HostFallback, mesh.CollectivePath(0));
        Assert.Equal(StageCollectivePath.HostFallback, mesh.CollectivePath(1));
        Assert.Contains("declined a subgroup of ranks [0, 2)", mesh.CollectiveRoute(0));
        Assert.Contains("declined a subgroup of ranks [2, 4)", mesh.CollectiveRoute(1));
        Assert.Equal(new[] { (0, 2), (2, 2) }, group.Requests);
        // The routes differ by stage, so the log line names each.
        Assert.Contains("stage 1 through the host", mesh.DescribeCollectives());
    }

    [Fact]
    public void ASubgroupOfTheWrongDegreeIsRefusedAndTheStagesMadeSoFarAreReleased()
    {
        var made = new List<CountedGroup>();
        using var group = new SplittingGroup(6, (inner, first, degree) =>
        {
            // Stage 0 gets the run it asked for; stage 1 a group one rank too wide.
            inner.TryCreateSubgroup(first, first == 0 ? degree : degree + 1, out ITensorParallelGroup split);
            var counted = new CountedGroup(split);
            made.Add(counted);
            return counted;
        });
        var error = Assert.Throws<InvalidOperationException>(() => Mesh(group, 3, 2));
        Assert.Contains("into a group of 3 ranks", error.Message);
        Assert.Equal(2, made.Count);
        Assert.All(made, g => Assert.Equal(1, g.Disposals));
        Assert.Equal(0, group.Disposals);
    }

    // ---------------------------------------------------------------- counters

    [Fact]
    public void TheCountersRecordEachStagesPathAndTraffic()
    {
        const int tp = 3;
        long payload = Elements * sizeof(float);
        using (var group = new SimulatedDeviceGroup(2 * tp))
        using (DeviceMesh mesh = Mesh(group, 2, tp))
        {
            var (tensors, _) = Partials(mesh, seed: 21);
            try
            {
                CollectiveCounts before = mesh.TotalCollectives();
                for (int k = 0; k < 3; k++) mesh.AllReduce(0, tensors[0]);
                mesh.AllReduce(1, tensors[1]);
                CollectiveCounts stage0 = mesh.StageCollectives(0).Snapshot();
                // Simulated devices are host memory: every reduction is host traffic, each rank read and written once,
                // and nothing to wait for.
                Assert.Equal(new CollectiveCounts(3, 0, 3, 3 * payload, 3 * 2 * tp * payload, 0), stage0);
                Assert.Equal(new CollectiveCounts(1, 0, 1, payload, 2 * tp * payload, 0), mesh.StageCollectives(1).Snapshot());
                Assert.Equal(stage0 + mesh.StageCollectives(1).Snapshot(), mesh.TotalCollectives() - before);
                // The subgroups count their own reductions; the device group served none.
                Assert.Equal(3, ((SimulatedDeviceGroup)mesh.Group(0)).AllReduceCount);
                Assert.Equal(0, group.AllReduceCount);
                Assert.Equal(default(CollectiveCounts), group.Collectives.Snapshot());
                Assert.Contains("4 all-reduce(s)", mesh.TotalCollectives().ToString());
            }
            finally
            {
                DisposeAll(tensors);
            }
        }
        using (var hostOnly = new HostOnlyDeviceGroup(2 * tp))
        using (DeviceMesh mesh = Mesh(hostOnly, 2, tp))
        {
            var (tensors, _) = Partials(mesh, seed: 22);
            try
            {
                mesh.AllReduce(1, tensors[1]);
                mesh.AllReduce(1, tensors[1]);
                // The fallback waits for every device of the whole group (both stages'), once a reduction.
                Assert.Equal(new CollectiveCounts(2, 0, 2, 2 * payload, 2 * 2 * tp * payload, 2 * 2 * tp),
                    mesh.StageCollectives(1).Snapshot());
                Assert.Equal(0, mesh.StageCollectives(0).Snapshot().AllReduces);
            }
            finally
            {
                DisposeAll(tensors);
            }
        }
    }

    [Fact]
    public void CountsAddAndSubtractFieldByField()
    {
        var a = new CollectiveCounts(5, 2, 3, 50, 60, 7);
        var b = new CollectiveCounts(1, 1, 0, 10, 0, 2);
        Assert.Equal(new CollectiveCounts(6, 3, 3, 60, 60, 9), a + b);
        Assert.Equal(new CollectiveCounts(4, 1, 3, 40, 60, 5), a - b);
        var counters = new CollectiveCounters();
        counters.RecordOnDevices(100, 0);
        counters.RecordOnDevices(100, 5);
        counters.RecordThroughHost(40, 160, 4);
        Assert.Equal(new CollectiveCounts(3, 2, 1, 240, 160, 9), counters.Snapshot());
    }

    // ---------------------------------------------------------------- arguments

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStageRefusesTheWrongNumberOfPartials(bool splittable)
    {
        ITensorParallelGroup group = splittable ? new SimulatedDeviceGroup(4) : new HostOnlyDeviceGroup(4);
        using (group)
        using (DeviceMesh mesh = Mesh(group, 2, 2))
        {
            var (tensors, values) = Partials(mesh, seed: 13);
            try
            {
                Assert.Throws<ArgumentException>(() => mesh.AllReduce(0, new[] { tensors[0][0] }));
                Assert.Throws<ArgumentException>(() => mesh.AllReduce(0, new[] { tensors[0][0], tensors[0][1], tensors[1][0] }));
                Assert.Throws<ArgumentException>(() => mesh.AllReduce(1, null));
                // Partials of different sizes are refused before anything is written.
                using var shorter = new Tensor(mesh.Allocator(1, 1), DType.Float32, Elements - 1);
                Assert.Throws<ArgumentException>(() => mesh.AllReduce(1, new[] { tensors[1][0], shorter }));
                Assert.Equal(values[1][0], tensors[1][0].GetElementsAsFloat(Elements));
                Assert.Equal(0, mesh.TotalCollectives().AllReduces);
            }
            finally
            {
                DisposeAll(tensors);
            }
        }
    }

    [Fact]
    public void ARunOutsideTheGroupIsRefused()
    {
        using var group = new SimulatedDeviceGroup(4);
        Assert.Throws<ArgumentOutOfRangeException>(() => group.TryCreateSubgroup(-1, 2, out _));
        Assert.Throws<ArgumentOutOfRangeException>(() => group.TryCreateSubgroup(0, 0, out _));
        Assert.Throws<ArgumentOutOfRangeException>(() => group.TryCreateSubgroup(3, 2, out _));
        Assert.Throws<ArgumentOutOfRangeException>(() => group.TryCreateSubgroup(0, 5, out _));
        // A mesh wider than its group cannot place its stages.
        Assert.Throws<ArgumentException>(() => Mesh(group, 3, 2));
    }

    // ---------------------------------------------------------------- lifetime

    [Fact]
    public void DisposingASubgroupLeavesTheParentUsable()
    {
        using var parent = new SimulatedDeviceGroup(4);
        Assert.True(parent.TryCreateSubgroup(0, 2, out ITensorParallelGroup first));
        Assert.True(parent.TryCreateSubgroup(2, 2, out ITensorParallelGroup second));
        first.Dispose();
        first.Dispose();   // once is enough; again does nothing
        Assert.True(((SimulatedDeviceGroup)first).IsDisposed);
        Assert.False(parent.IsDisposed);
        Assert.False(((SimulatedDeviceGroup)second).IsDisposed);

        var tensors = Enumerable.Range(0, 4).Select(r =>
        {
            var t = new Tensor(parent.GetAllocator(r), DType.Float32, 4);
            t.SetElementsAsFloat(new float[] { r, r, r, r });
            return t;
        }).ToArray();
        try
        {
            Assert.Throws<ObjectDisposedException>(() => first.AllReduce(tensors[..2]));
            parent.AllReduce(tensors);
            Assert.Equal(new float[] { 6, 6, 6, 6 }, tensors[3].GetElementsAsFloat(4));
            second.AllReduce(tensors[2..]);
            Assert.Equal(new float[] { 12, 12, 12, 12 }, tensors[2].GetElementsAsFloat(4));
            Assert.Equal(new float[] { 6, 6, 6, 6 }, tensors[0].GetElementsAsFloat(4));
            Assert.True(parent.TryCreateSubgroup(0, 2, out ITensorParallelGroup again));
            again.Dispose();
        }
        finally
        {
            foreach (Tensor t in tensors) t.Dispose();
        }
        second.Dispose();
    }

    [Fact]
    public void DisposingTheParentRetiresItsSubgroups()
    {
        var parent = new SimulatedDeviceGroup(4);
        Assert.True(parent.TryCreateSubgroup(0, 2, out ITensorParallelGroup split));
        Assert.True(((ISubgroupCapableGroup)split).TryCreateSubgroup(1, 1, out ITensorParallelGroup nested));
        parent.Dispose();
        Assert.True(((SimulatedDeviceGroup)split).IsDisposed);
        Assert.True(((SimulatedDeviceGroup)nested).IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => parent.TryCreateSubgroup(0, 2, out _));
        split.Dispose();   // already retired by its parent
    }

    [Fact]
    public void TheMeshDisposesItsStageGroupsOnceAndNeverTheDeviceGroup()
    {
        var made = new List<CountedGroup>();
        var group = new SplittingGroup(6, (inner, first, degree) =>
        {
            inner.TryCreateSubgroup(first, degree, out ITensorParallelGroup split);
            var counted = new CountedGroup(split);
            made.Add(counted);
            return counted;
        });
        DeviceMesh mesh = Mesh(group, 3, 2);
        Assert.Equal(3, made.Count);
        Assert.All(Enumerable.Range(0, 3), s => Assert.Equal(StageCollectivePath.DeviceSubgroup, mesh.CollectivePath(s)));
        mesh.Dispose();
        mesh.Dispose();
        Assert.All(made, g => Assert.Equal(1, g.Disposals));
        Assert.Equal(0, group.Disposals);
        Assert.False(group.Inner.IsDisposed);
        // The model then disposes the device group, which the mesh's disposal did not touch.
        group.Dispose();
        Assert.Equal(1, group.Disposals);
        Assert.All(made, g => Assert.Equal(1, g.Disposals));

        // A real subgroup: the mesh retires it, the group stays usable, and disposing the group afterwards does not
        // dispose the subgroup again.
        var simulated = new SimulatedDeviceGroup(4);
        var hybrid = Mesh(simulated, 2, 2);
        var stage = (SimulatedDeviceGroup)hybrid.Group(1);
        hybrid.Dispose();
        Assert.True(stage.IsDisposed);
        Assert.False(simulated.IsDisposed);
        var (tensors, _) = Partials(hybrid, seed: 1);
        try
        {
            Assert.Throws<ObjectDisposedException>(() => hybrid.AllReduce(1, tensors[1]));
            simulated.AllReduce(tensors.SelectMany(t => t).ToArray());
        }
        finally
        {
            DisposeAll(tensors);
        }
        simulated.Dispose();
        Assert.True(simulated.IsDisposed);
    }

    // ---------------------------------------------------------------- test groups

    /// <summary>Simulated devices whose subgroups <paramref name="split"/> makes (null declines), recording each request
    /// and its own disposals.</summary>
    private sealed class SplittingGroup(int degree, Func<SimulatedDeviceGroup, int, int, ITensorParallelGroup> split)
        : ITensorParallelGroup, ISubgroupCapableGroup
    {
        public SimulatedDeviceGroup Inner { get; } = new(degree);
        public List<(int First, int Degree)> Requests { get; } = new();
        public int Disposals { get; private set; }
        public int Degree => Inner.Degree;
        public bool IsActive => Inner.IsActive;
        public int GlobalDegree => Inner.GlobalDegree;
        public int GlobalRankOffset => 0;
        public int NodeCount => 1;
        public IAllocator GetAllocator(int rank) => Inner.GetAllocator(rank);
        public void AllReduce(Tensor[] tensors) => Inner.AllReduce(tensors);
        public void Synchronize() { }
        public void Barrier() { }
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();

        public bool TryCreateSubgroup(int firstRank, int degree, out ITensorParallelGroup subgroup)
        {
            Requests.Add((firstRank, degree));
            subgroup = split(Inner, firstRank, degree);
            return subgroup != null;
        }

        public void Dispose()
        {
            Disposals++;
            Inner.Dispose();
        }
    }

    /// <summary>A group that counts its disposals and otherwise is <paramref name="inner"/>.</summary>
    private sealed class CountedGroup(ITensorParallelGroup inner) : ITensorParallelGroup
    {
        public int Disposals { get; private set; }
        public int Degree => inner.Degree;
        public bool IsActive => inner.IsActive;
        public int GlobalDegree => inner.GlobalDegree;
        public int GlobalRankOffset => inner.GlobalRankOffset;
        public int NodeCount => inner.NodeCount;
        public IAllocator GetAllocator(int rank) => inner.GetAllocator(rank);
        public void AllReduce(Tensor[] tensors) => inner.AllReduce(tensors);
        public void Synchronize() => inner.Synchronize();
        public void Barrier() { }
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();

        public void Dispose()
        {
            Disposals++;
            inner.Dispose();
        }
    }
}

/// <summary>
/// A hybrid model's stages reduce through the mesh's collectives. On simulated devices that offer subgroups, every stage
/// takes the subgroup path, the device group serves no reduction itself, and the replies are bit for bit those of the same
/// model over devices that offer none (the host fallback), with as many reductions of the same payload. Only the waits
/// differ: the fallback waits for every device of the group at each reduction. Both stay within the hybrid's usual bound
/// of one device.
/// </summary>
[Collection("MoeCpuOffloadConfig")]
public sealed class HybridStageCollectiveTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-stage-collectives-" + Guid.NewGuid().ToString("N"));
    private readonly KvCacheDtype _dtype = KvCacheDtypeConfig.Current;
    private readonly bool _dtypeExplicit = KvCacheDtypeConfig.IsExplicitlySet;

    public HybridStageCollectiveTests()
    {
        Directory.CreateDirectory(_dir);
        MoeCpuOffloadConfig.Reset();
    }

    public void Dispose()
    {
        MoeCpuOffloadConfig.Reset();
        KvCacheDtypeConfig.RestoreForTests(_dtype, _dtypeExplicit);
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>Prefill, decode, reset, prefill, decode (Qwen35RuntimeTests' script).</summary>
    private static List<float[]> Script(ModelBase model)
    {
        var rows = new List<float[]>();
        int[] prompt = Enumerable.Range(0, 17).Select(i => 40 + (i * 11) % 150).ToArray();
        rows.Add((float[])model.ForwardRefill(prompt).Clone());
        foreach (int token in new[] { 71, 72, 73, 74 })
            rows.Add((float[])model.Forward(new[] { token }).Clone());
        model.ResetKVCache();
        rows.Add((float[])model.ForwardRefill(new[] { 33, 34, 35, 36, 37, 38, 39 }).Clone());
        rows.Add((float[])model.Forward(new[] { 40 }).Clone());
        return rows;
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    [Fact]
    public void AHybridModelsStagesReduceThroughSubgroupsWithTheFallbacksBits()
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        string path = new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(Path.Combine(_dir, "q35-dense.gguf"));
        List<float[]> reference;
        using (var single = new Qwen35RuntimeModel(path, BackendType.Cpu, 1, null, 1))
            reference = Script(single);

        var simulated = new SimulatedDeviceGroup(4);
        List<float[]> viaSubgroups;
        CollectiveCounts subgroupCounts;
        var stageGroups = new SimulatedDeviceGroup[2];
        using (var model = new Qwen35RuntimeModel(path, BackendType.Cpu, 2, simulated, 2))
        {
            for (int s = 0; s < 2; s++)
            {
                Assert.Equal(StageCollectivePath.DeviceSubgroup, model.Mesh.CollectivePath(s));
                stageGroups[s] = Assert.IsType<SimulatedDeviceGroup>(model.Mesh.Group(s));
                Assert.Equal(2 * s, stageGroups[s].FirstRank);
            }
            viaSubgroups = Script(model);
            Assert.True(model.RunsRankGraphs && model.GraphRuns > 0, "the hybrid ran no per-rank graph");
            subgroupCounts = model.Mesh.TotalCollectives();
            for (int s = 0; s < 2; s++)
                Assert.True(model.Mesh.StageCollectives(s).Snapshot().AllReduces > 0, $"stage {s} never reduced");
        }
        Assert.Equal(0, simulated.AllReduceCount);
        // The model released its mesh's subgroups and then the device group it owns.
        Assert.True(simulated.IsDisposed);
        Assert.All(stageGroups, g => Assert.True(g.IsDisposed));

        var hostOnly = new HostOnlyDeviceGroup(4);
        List<float[]> viaHost;
        CollectiveCounts hostCounts;
        using (var model = new Qwen35RuntimeModel(path, BackendType.Cpu, 2, hostOnly, 2))
        {
            for (int s = 0; s < 2; s++)
                Assert.Equal(StageCollectivePath.HostFallback, model.Mesh.CollectivePath(s));
            viaHost = Script(model);
            hostCounts = model.Mesh.TotalCollectives();
        }
        Assert.Equal(0, hostOnly.Inner.AllReduceCount);

        Assert.True(subgroupCounts.AllReduces > 0);
        Assert.Equal(subgroupCounts.AllReduces, hostCounts.AllReduces);
        Assert.Equal(subgroupCounts.PayloadBytes, hostCounts.PayloadBytes);
        Assert.Equal(subgroupCounts.HostBytes, hostCounts.HostBytes);
        Assert.Equal(0, subgroupCounts.Synchronizations);
        Assert.Equal(4 * hostCounts.AllReduces, hostCounts.Synchronizations);
        // Every fallback reduction waited for the whole group (the model may wait at other points too).
        Assert.True(hostOnly.Synchronizations >= hostCounts.AllReduces, $"{hostOnly.Synchronizations} waits for {hostCounts.AllReduces} reductions");

        Assert.Equal(reference.Count, viaSubgroups.Count);
        for (int i = 0; i < reference.Count; i++)
        {
            Assert.True(viaSubgroups[i].AsSpan().SequenceEqual(viaHost[i]), $"row {i}: the subgroup and host-fallback replies differ");
            double rel = RelL2(viaSubgroups[i], reference[i]);
            Assert.True(rel <= 1e-4, $"row {i}: relL2 {rel:E2} against one device");
        }
    }
}

/// <summary>The simulated devices behind a group that offers no subgroup collective (as the GGML group does not),
/// counting the waits the mesh's host fallback asks of it.</summary>
internal sealed class HostOnlyDeviceGroup(int degree) : ITensorParallelGroup
{
    public SimulatedDeviceGroup Inner { get; } = new(degree);
    private int _synchronizations;
    public int Synchronizations => Volatile.Read(ref _synchronizations);
    public int Degree => Inner.Degree;
    public bool IsActive => Inner.IsActive;
    public int GlobalDegree => Inner.GlobalDegree;
    public int GlobalRankOffset => 0;
    public int NodeCount => 1;
    public IAllocator GetAllocator(int rank) => Inner.GetAllocator(rank);
    public void AllReduce(Tensor[] tensors) => Inner.AllReduce(tensors);
    public void Synchronize() => Interlocked.Increment(ref _synchronizations);
    public void Barrier() { }
    public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
    public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();
    public void Dispose() => Inner.Dispose();
}
