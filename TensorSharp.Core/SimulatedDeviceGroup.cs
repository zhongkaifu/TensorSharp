// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;

using TensorSharp.Cpu;

namespace TensorSharp
{
    /// <summary>
    /// A local device group whose "devices" are independent host-memory allocators, with an
    /// exact host-side AllReduce. It exercises every placement path of the runtime
    /// (tensor parallelism, layer split and their hybrid) on any machine, so the conformance
    /// tests can prove a mechanism without GPUs. It is a FUNCTIONAL device model only: it is
    /// never evidence of multi-device performance, and the loader never selects it.
    /// <para>
    /// It can split off a group over a run of its ranks (<see cref="ISubgroupCapableGroup"/>), as the direct-CUDA group
    /// can, so a hybrid placement's per-stage collectives take the subgroup path on a CPU-only machine. The subgroup shares
    /// this group's allocators and sums with the same exact host loop, so its results match the host fallback bit for bit.
    /// Its counters (<see cref="Collectives"/>) report every reduction as host traffic, because these devices are host
    /// memory.
    /// </para>
    /// </summary>
    public sealed class SimulatedDeviceGroup : ITensorParallelGroup, ISubgroupCapableGroup, ICollectiveCounterSource
    {
        private readonly CpuAllocator[] _allocators;
        private readonly SimulatedDeviceGroup? _parent;
        private readonly List<SimulatedDeviceGroup> _subgroups = new();

        public SimulatedDeviceGroup(int degree)
        {
            if (degree < 1) throw new ArgumentOutOfRangeException(nameof(degree));
            _allocators = Enumerable.Range(0, degree).Select(_ => new CpuAllocator(BlasEnum.DotNet)).ToArray();
        }

        /// <summary>The subgroup over <paramref name="parent"/>'s ranks [<paramref name="firstRank"/>,
        /// <paramref name="firstRank"/> + <paramref name="degree"/>): the parent's own allocators, no copies.</summary>
        private SimulatedDeviceGroup(SimulatedDeviceGroup parent, int firstRank, int degree)
        {
            _parent = parent;
            FirstRank = firstRank;
            _allocators = parent._allocators.AsSpan(firstRank, degree).ToArray();
        }

        public int Degree => _allocators.Length;
        public bool IsActive => Degree > 1;
        public int GlobalDegree => Degree;
        public int GlobalRankOffset => 0;
        public int NodeCount => 1;
        public bool IsDisposed { get; private set; }

        /// <summary>The parent group's rank that is this group's rank 0 (0 for a group that was not split off).</summary>
        public int FirstRank { get; }

        /// <summary>Number of AllReduce calls served, for tests that assert where reductions happen. A subgroup counts its
        /// own calls, and its parent's count does not include them.</summary>
        public int AllReduceCount { get; private set; }

        /// <inheritdoc/>
        public CollectiveCounters Collectives { get; } = new();

        public IAllocator GetAllocator(int rank) => _allocators[rank];

        public void AllReduce(Tensor[] tensors)
        {
            // A split-off group's allocators outlive it (the parent owns them), so a use after Dispose would still
            // compute. It throws instead, because a mesh that reduces after its stage groups were retired is a bug.
            if (_parent != null) ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (tensors == null || tensors.Length != Degree)
                throw new ArgumentException($"Expected {Degree} tensors, got {tensors?.Length ?? 0}.", nameof(tensors));
            AllReduceCount++;
            HostAllReduce(tensors);
            Collectives.RecordHostAllReduce(tensors, synchronizations: 0);
        }

        /// <summary>Exact element-wise sum through host memory, left in every tensor. Used by
        /// any group (or sub-group) that has no faster collective for its device set.</summary>
        public static void HostAllReduce(Tensor[] tensors)
        {
            if (tensors.Length <= 1) return;
            long count = tensors[0].ElementCount();
            for (int r = 1; r < tensors.Length; r++)
            {
                if (tensors[r].ElementCount() != count)
                    throw new ArgumentException("AllReduce requires identically sized tensors on every rank.", nameof(tensors));
            }
            float[] sum = tensors[0].GetElementsAsFloat((int)count);
            for (int r = 1; r < tensors.Length; r++)
            {
                float[] part = tensors[r].GetElementsAsFloat((int)count);
                for (int i = 0; i < sum.Length; i++)
                    sum[i] += part[i];
            }
            foreach (Tensor tensor in tensors)
            {
                tensor.SetElementsAsFloat(sum);
                // Device-mirrored storages (direct CUDA) re-upload the host write.
                tensor.EnsureDeviceCurrent();
            }
        }

        /// <summary>A group over ranks [<paramref name="firstRank"/>, <paramref name="firstRank"/> +
        /// <paramref name="degree"/>) of this group, summing with the same exact host loop. It always succeeds for a run
        /// inside this group.</summary>
        public bool TryCreateSubgroup(int firstRank, int degree, [NotNullWhen(true)] out ITensorParallelGroup? subgroup)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, this);
            if (degree < 1 || firstRank < 0 || firstRank > Degree - degree)
                throw new ArgumentOutOfRangeException(nameof(firstRank),
                    $"Ranks [{firstRank}, {firstRank + degree}) are not a non-empty run of this group's {Degree} ranks.");
            var split = new SimulatedDeviceGroup(this, firstRank, degree);
            lock (_subgroups) _subgroups.Add(split);
            subgroup = split;
            return true;
        }

        public void Synchronize() { }
        public void Barrier() { }
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException("A simulated device group has no worker nodes.");
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException("A simulated device group has no worker nodes.");

        /// <summary>Marks this group disposed, after the subgroups split off it that are still alive. A subgroup leaves its
        /// parent's allocators alone and drops out of the parent's list, so the parent stays usable.</summary>
        public void Dispose()
        {
            if (IsDisposed) return;
            IsDisposed = true;
            SimulatedDeviceGroup[] children;
            lock (_subgroups)
            {
                children = _subgroups.ToArray();
                _subgroups.Clear();
            }
            foreach (SimulatedDeviceGroup child in children)
                child.Dispose();
            if (_parent != null)
                lock (_parent._subgroups) _parent._subgroups.Remove(this);
        }
    }
}
