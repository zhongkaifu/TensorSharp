// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;

namespace TensorSharp.Models.Placement
{
    /// <summary>How a mesh stage's tensor-parallel group sums its ranks' partials (<see cref="DeviceMesh.CollectivePath"/>).</summary>
    internal enum StageCollectivePath
    {
        /// <summary>T == 1: the stage is one device and nothing is reduced.</summary>
        None,

        /// <summary>One stage: the stage's group is the full device group itself, with its own native collective and, for
        /// distributed tensor parallelism, its cross-node reduction.</summary>
        WholeGroup,

        /// <summary>A subgroup split off the device group over the stage's devices (<see cref="ISubgroupCapableGroup"/>),
        /// which reduces with that group's collective over only those devices.</summary>
        DeviceSubgroup,

        /// <summary>The portable path: the stage waits for the whole device group and sums its partials exactly through
        /// host memory (<see cref="SimulatedDeviceGroup.HostAllReduce"/>), because the group cannot reduce part of its
        /// devices.</summary>
        HostFallback,
    }

    /// <summary>
    /// The devices one model instance runs on: <see cref="Stages"/> whole-layer pipeline
    /// stages, each a tensor-parallel group of <see cref="TensorParallel"/> devices. Device
    /// (stage s, rank r) is global device s*T + r. Single-device is 1 x 1, <c>--tp T</c> is
    /// 1 x T, <c>--layer-split P</c> is P x 1 and the hybrid is P x T.
    /// <para>
    /// Each stage of a hybrid has its own collective group over its T devices. When the device group can split off a group
    /// over a run of its ranks (<see cref="ISubgroupCapableGroup"/>: direct CUDA, and the simulated devices of the CPU
    /// tests), the stage reduces through that subgroup, on its own devices only. Otherwise the stage keeps the portable
    /// host-staged sum, which is also the numerical reference (<see cref="StageCollectivePath.HostFallback"/>): ggml's
    /// group, whose native tensor-parallel state spans every device of the process, and any group that does not offer the
    /// capability. <see cref="CollectivePath"/> says which path each stage took and why, and <see cref="StageCollectives"/>
    /// counts what its reductions cost. A mesh of one stage, or of single-device stages, is unchanged: its group is the
    /// device group itself, or there is none.
    /// </para>
    /// <para>
    /// The mesh owns the stage groups it created (subgroups and host-fallback groups) and disposes them in
    /// <see cref="Dispose"/>, once. It never disposes the device group, which belongs to the model (or to the pipeline
    /// node's group). A device group disposed first releases its live subgroups itself, so the two orders are equally safe.
    /// </para>
    /// </summary>
    internal sealed class DeviceMesh : IDisposable
    {
        private readonly Func<int, IAllocator> _deviceAllocator;
        private readonly ITensorParallelGroup _devices;
        private readonly ITensorParallelGroup[] _stageGroups;
        private readonly StageCollectivePath[] _paths;
        private readonly string[] _routes;
        private bool _disposed;

        /// <param name="stages">P.</param>
        /// <param name="tensorParallel">T.</param>
        /// <param name="deviceAllocator">Allocator of global device s*T + r.</param>
        /// <param name="devices">The group spanning all P*T devices when T &gt; 1 (it owns them and
        /// its per-rank pinning); null when every stage is a single device.</param>
        /// <param name="plan">Layer to stage assignment; null for a single stage.</param>
        public DeviceMesh(int stages, int tensorParallel, Func<int, IAllocator> deviceAllocator,
            ITensorParallelGroup devices, LayerSplitPlan plan)
        {
            if (stages < 1) throw new ArgumentOutOfRangeException(nameof(stages));
            if (tensorParallel < 1) throw new ArgumentOutOfRangeException(nameof(tensorParallel));
            if (tensorParallel > 1 && devices == null)
                throw new ArgumentException("Tensor parallelism needs a device group.", nameof(devices));
            if (stages > 1 && plan == null)
                throw new ArgumentException("Several stages need a layer plan.", nameof(plan));
            if (stages > 1 && tensorParallel > 1 && devices.Degree < stages * tensorParallel)
                throw new ArgumentException(
                    $"{stages} stages of {tensorParallel} devices need a group of {stages * tensorParallel}, not {devices.Degree}.", nameof(devices));
            Stages = stages;
            TensorParallel = tensorParallel;
            Plan = plan;
            _deviceAllocator = deviceAllocator ?? throw new ArgumentNullException(nameof(deviceAllocator));
            _devices = devices;
            if (tensorParallel > 1)
            {
                _stageGroups = new ITensorParallelGroup[stages];
                _paths = new StageCollectivePath[stages];
                _routes = new string[stages];
                if (stages == 1)
                {
                    _stageGroups[0] = devices;
                    _paths[0] = StageCollectivePath.WholeGroup;
                    _routes[0] = $"the {devices.GetType().Name} collective over all {devices.Degree} devices";
                }
                else
                {
                    try
                    {
                        for (int s = 0; s < stages; s++)
                            _stageGroups[s] = CreateStageGroup(s, out _paths[s], out _routes[s]);
                    }
                    catch
                    {
                        DisposeStageGroups();
                        throw;
                    }
                }
            }
        }

        public int Stages { get; }
        public int TensorParallel { get; }
        public LayerSplitPlan Plan { get; }
        public bool IsSingleDevice => Stages == 1 && TensorParallel == 1;
        public int DeviceCount => Stages * TensorParallel;

        public int StageOf(int layer) => Plan == null ? 0 : Plan.LocalRank(layer);

        public int GlobalDevice(int stage, int rank) => stage * TensorParallel + rank;

        public IAllocator Allocator(int stage, int rank) => _deviceAllocator(GlobalDevice(stage, rank));

        /// <summary>The tensor-parallel group of <paramref name="stage"/>; null when T == 1.
        /// With one stage it is the full device group itself (its native collectives, and its
        /// cross-node reduction for distributed TP); with several it is a subgroup split off the
        /// device group, or the host-staged stage group (see <see cref="CollectivePath"/>).</summary>
        public ITensorParallelGroup Group(int stage) => _stageGroups?[stage];

        /// <summary>How <paramref name="stage"/> reduces its ranks' partials.</summary>
        public StageCollectivePath CollectivePath(int stage)
        {
            if ((uint)stage >= (uint)Stages) throw new ArgumentOutOfRangeException(nameof(stage));
            return _paths?[stage] ?? StageCollectivePath.None;
        }

        /// <summary>Why <paramref name="stage"/> took its <see cref="CollectivePath"/>, in words for logs.</summary>
        public string CollectiveRoute(int stage)
        {
            if ((uint)stage >= (uint)Stages) throw new ArgumentOutOfRangeException(nameof(stage));
            return _routes?[stage] ?? "a single device, no reduction";
        }

        /// <summary>The counts of <paramref name="stage"/>'s reductions: those of the group that runs them. The value is
        /// null when T == 1, or for a single stage whose device group does not count (the ggml and distributed groups).
        /// A subgroup's counts are its own, not its device group's.</summary>
        public CollectiveCounters StageCollectives(int stage)
            => (_stageGroups?[stage] as ICollectiveCounterSource)?.Collectives;

        /// <summary>Every stage's counts added together (the stages that count).</summary>
        public CollectiveCounts TotalCollectives()
        {
            var total = default(CollectiveCounts);
            for (int s = 0; s < Stages; s++)
                if (StageCollectives(s) is { } counters) total += counters.Snapshot();
            return total;
        }

        /// <summary>The stage collectives in one line for the placement log, e.g. "2 stages, each over a device subgroup
        /// (TensorParallelGroup)".</summary>
        public string DescribeCollectives()
        {
            if (_routes == null) return "none (single-device stages)";
            if (Stages == 1) return _routes[0];
            return _routes.Distinct().Count() == 1
                ? $"{Stages} stages, each {_routes[0]}"
                : string.Join("; ", Enumerable.Range(0, Stages).Select(s => $"stage {s} {_routes[s]}"));
        }

        /// <summary>Run <paramref name="body"/> for every rank of <paramref name="stage"/>, with the
        /// group's concurrency and device pinning. Inline for a single-device stage.</summary>
        public void RunPerRank(int stage, Action<int> body)
        {
            if (TensorParallel == 1) { body(0); return; }
            _stageGroups[stage].RunPerRank(body);
        }

        /// <summary>Sum the stage's per-rank partials in place (every rank gets the total).</summary>
        public void AllReduce(int stage, Tensor[] partials)
        {
            if (TensorParallel == 1) return;
            _stageGroups[stage].AllReduce(partials);
        }

        public string Describe() => IsSingleDevice
            ? "1 device"
            : Stages == 1
                ? $"tensor parallel {TensorParallel}"
                : TensorParallel == 1
                    ? $"{Stages} whole-layer stages"
                    : $"{Stages} whole-layer stages x tensor parallel {TensorParallel} = {DeviceCount} devices";

        /// <summary>Dispose the stage groups this mesh created, once. The device group (a single stage's group) is
        /// not this mesh's to dispose.</summary>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            DisposeStageGroups();
        }

        private void DisposeStageGroups()
        {
            if (_stageGroups == null) return;
            for (int s = 0; s < _stageGroups.Length; s++)
            {
                if (_paths[s] == StageCollectivePath.WholeGroup) continue;
                _stageGroups[s]?.Dispose();
            }
        }

        /// <summary>
        /// The group <paramref name="stage"/> reduces through. When the device group can split off its ranks [s*T, (s+1)*T),
        /// the result is that subgroup. Otherwise, or when the group declines, it is the host-staged stage group. A
        /// subgroup of the wrong degree is refused rather than used, because its collective would expect a different
        /// number of partials.
        /// </summary>
        private ITensorParallelGroup CreateStageGroup(int stage, out StageCollectivePath path, out string route)
        {
            int first = GlobalDevice(stage, 0);
            string name = _devices.GetType().Name;
            if (_devices is ISubgroupCapableGroup splittable)
            {
                if (splittable.TryCreateSubgroup(first, TensorParallel, out ITensorParallelGroup subgroup) && subgroup != null)
                {
                    if (subgroup.Degree != TensorParallel)
                    {
                        subgroup.Dispose();
                        throw new InvalidOperationException(
                            $"{name} split ranks [{first}, {first + TensorParallel}) into a group of {subgroup.Degree} ranks.");
                    }
                    path = StageCollectivePath.DeviceSubgroup;
                    route = $"over a device subgroup ({name})";
                    return subgroup;
                }
                path = StageCollectivePath.HostFallback;
                route = $"through the host ({name} declined a subgroup of ranks [{first}, {first + TensorParallel}))";
                return new StageGroup(_devices, first, TensorParallel);
            }
            path = StageCollectivePath.HostFallback;
            route = $"through the host ({name} has no subgroup collective)";
            return new StageGroup(_devices, first, TensorParallel);
        }

        /// <summary>
        /// One stage's ranks inside a larger local device group, for a group that cannot reduce a subset of its devices
        /// (<see cref="StageCollectivePath.HostFallback"/>). Work runs through the parent's
        /// <see cref="ITensorParallelGroup.RunPerRank"/>, so each rank keeps the parent's device
        /// pinning and concurrency; ranks of other stages return immediately. The reduction is an
        /// exact host-staged sum over the stage's tensors only. It first waits for the whole parent group, because the
        /// parent offers no wait on part of its devices. That is the portable path and the reference the subgroups are
        /// tested against. Its counts (<see cref="Collectives"/>) record every reduction as host traffic, with one wait
        /// for each of the parent's devices.
        /// </summary>
        private sealed class StageGroup(ITensorParallelGroup parent, int first, int degree) : ITensorParallelGroup, ICollectiveCounterSource
        {
            public int Degree => degree;
            public bool IsActive => degree > 1;
            public int GlobalDegree => degree;
            public int GlobalRankOffset => 0;
            public int NodeCount => 1;
            public CollectiveCounters Collectives { get; } = new();

            public IAllocator GetAllocator(int rank) => parent.GetAllocator(first + rank);

            public void RunPerRank(Action<int> body)
                => parent.RunPerRank(global =>
                {
                    int local = global - first;
                    if (local >= 0 && local < degree)
                        body(local);
                });

            public void AllReduce(Tensor[] tensors)
            {
                if (tensors == null || tensors.Length != degree)
                    throw new ArgumentException($"Expected {degree} tensors, got {tensors?.Length ?? 0}.", nameof(tensors));
                parent.Synchronize();
                SimulatedDeviceGroup.HostAllReduce(tensors);
                Collectives.RecordHostAllReduce(tensors, synchronizations: parent.Degree);
            }

            public void Synchronize() => parent.Synchronize();
            public void Barrier() { }
            public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException("A stage group has no worker nodes.");
            public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException("A stage group has no worker nodes.");
            public void Dispose() { }   // the parent owns the devices
        }
    }
}
