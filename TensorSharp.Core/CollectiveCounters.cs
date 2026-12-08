// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading;

namespace TensorSharp
{
    /// <summary>
    /// What one group's all-reduces cost, counted without locks (<see cref="Interlocked"/>). A reduction on the decode path
    /// therefore pays only a few atomic adds, and tests and logs can read the counts at any time. The counts are: how many
    /// reductions ran, how many kept their data on the devices and how many moved it through host memory, the payload
    /// reduced, the bytes copied between the ranks' tensors and host memory, and the device waits the host was put through.
    /// A <see cref="Snapshot"/> is not atomic across its fields, so read it between steps when the fields must agree.
    /// </summary>
    public sealed class CollectiveCounters
    {
        private long _allReduces, _onDevices, _throughHost, _payloadBytes, _hostBytes, _synchronizations;

        /// <summary>
        /// One all-reduce whose partials were summed on the devices (peer reads or peer copies, nothing staged in host
        /// memory). <paramref name="payloadBytes"/> is one rank's partial. <paramref name="synchronizations"/> counts the
        /// device waits the host still took, one per device whose queued work it waited for: none on a device-ordered
        /// reduction, and several on a reduce-to-zero that waits before and after.
        /// </summary>
        public void RecordOnDevices(long payloadBytes, long synchronizations)
        {
            Interlocked.Increment(ref _allReduces);
            Interlocked.Increment(ref _onDevices);
            Interlocked.Add(ref _payloadBytes, payloadBytes);
            if (synchronizations != 0) Interlocked.Add(ref _synchronizations, synchronizations);
        }

        /// <summary>
        /// One all-reduce whose partials crossed host memory. <paramref name="hostBytes"/> is everything copied between
        /// the ranks' tensors and the host (reads and write-backs together). <paramref name="synchronizations"/> is counted
        /// as for <see cref="RecordOnDevices"/>.
        /// </summary>
        public void RecordThroughHost(long payloadBytes, long hostBytes, long synchronizations)
        {
            Interlocked.Increment(ref _allReduces);
            Interlocked.Increment(ref _throughHost);
            Interlocked.Add(ref _payloadBytes, payloadBytes);
            Interlocked.Add(ref _hostBytes, hostBytes);
            if (synchronizations != 0) Interlocked.Add(ref _synchronizations, synchronizations);
        }

        /// <summary>
        /// The traffic of the portable host-staged sum (<see cref="SimulatedDeviceGroup.HostAllReduce"/>) over
        /// <paramref name="tensors"/>: every rank's partial is read into a host F32 buffer and the sum is written back to
        /// every rank, which is 2 x ranks x the partial's F32 bytes. A single rank moves nothing, but the call is still
        /// counted.
        /// </summary>
        public void RecordHostAllReduce(Tensor[] tensors, long synchronizations)
        {
            long payload = checked(tensors[0].ElementCount() * sizeof(float));
            long moved = tensors.Length > 1 ? checked(2L * tensors.Length * payload) : 0;
            RecordThroughHost(payload, moved, synchronizations);
        }

        /// <summary>The counts so far.</summary>
        public CollectiveCounts Snapshot() => new(
            Volatile.Read(ref _allReduces), Volatile.Read(ref _onDevices), Volatile.Read(ref _throughHost),
            Volatile.Read(ref _payloadBytes), Volatile.Read(ref _hostBytes), Volatile.Read(ref _synchronizations));

        public override string ToString() => Snapshot().ToString();
    }

    /// <summary>
    /// A snapshot of <see cref="CollectiveCounters"/>. Subtract two snapshots to get one step's counts, and add them to
    /// combine a placement's stages.
    /// </summary>
    /// <param name="AllReduces">All-reduces run (<paramref name="OnDevices"/> + <paramref name="ThroughHost"/>).</param>
    /// <param name="OnDevices">All-reduces summed on the devices.</param>
    /// <param name="ThroughHost">All-reduces staged through host memory.</param>
    /// <param name="PayloadBytes">One rank's partial, summed over the all-reduces.</param>
    /// <param name="HostBytes">Bytes copied between the ranks' tensors and host memory.</param>
    /// <param name="Synchronizations">Device waits the host took for the all-reduces, one per device waited for.</param>
    public readonly record struct CollectiveCounts(
        long AllReduces, long OnDevices, long ThroughHost, long PayloadBytes, long HostBytes, long Synchronizations)
    {
        public static CollectiveCounts operator +(CollectiveCounts a, CollectiveCounts b) => new(
            a.AllReduces + b.AllReduces, a.OnDevices + b.OnDevices, a.ThroughHost + b.ThroughHost,
            a.PayloadBytes + b.PayloadBytes, a.HostBytes + b.HostBytes, a.Synchronizations + b.Synchronizations);

        public static CollectiveCounts operator -(CollectiveCounts a, CollectiveCounts b) => new(
            a.AllReduces - b.AllReduces, a.OnDevices - b.OnDevices, a.ThroughHost - b.ThroughHost,
            a.PayloadBytes - b.PayloadBytes, a.HostBytes - b.HostBytes, a.Synchronizations - b.Synchronizations);

        public override string ToString()
            => $"{AllReduces} all-reduce(s): {OnDevices} on the devices, {ThroughHost} through the host; " +
               $"{PayloadBytes} B reduced, {HostBytes} B through host memory, {Synchronizations} device wait(s)";
    }
}
