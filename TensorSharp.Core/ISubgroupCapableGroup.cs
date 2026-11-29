// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Diagnostics.CodeAnalysis;

namespace TensorSharp
{
    /// <summary>
    /// A local device group that can run its collective over a contiguous run of its own ranks, on those ranks' devices.
    /// A hybrid placement (P whole-layer stages x T tensor-parallel ranks over one group of P*T devices) needs exactly
    /// this for each stage's all-reduce: the group's own collective spans all of its devices and cannot sum a subset of
    /// them. The capability is kept apart from the device and allocator set (<see cref="ITensorParallelGroup.GetAllocator"/>),
    /// from the stage-to-stage transport (<see cref="ILayerSplitGroup"/>) and from the distributed control channel
    /// (<see cref="ITensorParallelGroup.BroadcastControl"/>), so a group offers it only where its collective really can
    /// reduce part of its devices. A group that cannot does not implement it. The caller then keeps the portable
    /// host-staged sum (<see cref="SimulatedDeviceGroup.HostAllReduce"/>), which stays the fallback and the numerical
    /// reference.
    /// <para>
    /// The subgroup's rank r is this group's rank <c>firstRank + r</c>. Its <see cref="ITensorParallelGroup.GetAllocator"/>
    /// returns this group's own allocator for that rank (the same object), so tensors placed through either group agree on
    /// their device. Its <see cref="ITensorParallelGroup.AllReduce"/> takes exactly <c>degree</c> tensors and reads and
    /// writes only those, and its <see cref="ITensorParallelGroup.Synchronize"/> waits only for its own devices. The
    /// subgroup is single-node (one node, its global degree its degree, rank offset 0) and has no control channel.
    /// Subgroups over disjoint runs may reduce at the same time, because pipelined stages run on their own threads.
    /// </para>
    /// <para>
    /// Lifetime: the subgroup shares this group's devices and never disposes them. Its own <see cref="IDisposable.Dispose"/>
    /// releases, once, only what it created for its collective (events and scratch buffers), and this group stays usable.
    /// Disposing this group first disposes every subgroup still alive, because their device resources must be released
    /// before the devices' contexts are. After that a subgroup's own Dispose does nothing.
    /// </para>
    /// <para>
    /// Two groups implement it. The direct-CUDA <c>TensorSharp.Cuda.TensorParallelGroup</c> gives its peer-to-peer
    /// reduction the stage's allocators, and <see cref="SimulatedDeviceGroup"/> does the same for the host-memory devices
    /// of the CPU conformance tests. The GGML group does not implement it, because ggml_ops' tensor-parallel state is
    /// process-global (see <c>GgmlTensorParallelGroup</c>). The distributed groups do not either: their collective spans
    /// nodes, and a subset of one node's ranks is not one of their groups.
    /// </para>
    /// </summary>
    public interface ISubgroupCapableGroup
    {
        /// <summary>
        /// Make the group of this group's ranks [<paramref name="firstRank"/>, <paramref name="firstRank"/> +
        /// <paramref name="degree"/>). Returns false, with <paramref name="subgroup"/> null, when this group cannot sum
        /// that run on the devices. The caller then uses the host-staged sum.
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">The run is empty or does not lie within this group's ranks.</exception>
        /// <exception cref="ObjectDisposedException">This group was disposed.</exception>
        bool TryCreateSubgroup(int firstRank, int degree, [NotNullWhen(true)] out ITensorParallelGroup? subgroup);
    }

    /// <summary>A group that counts the collectives it runs (<see cref="CollectiveCounters"/>), so a placement can report
    /// which path each of its reductions took and what that path cost.</summary>
    public interface ICollectiveCounterSource
    {
        /// <summary>This group's counts. The object lives as long as the group, and its values only grow.</summary>
        CollectiveCounters Collectives { get; }
    }
}
