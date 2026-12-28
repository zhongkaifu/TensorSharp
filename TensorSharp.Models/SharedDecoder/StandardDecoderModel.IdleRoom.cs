// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

using TensorSharp.GGML;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Models
{
    /// <summary>
    /// Room made from idle state on a device this model reads but does not account itself (<see cref="AdmitsSlotsByDeviceMemory"/>:
    /// ggml_cuda, ggml_vulkan, Metal's working set, a local mesh; one direct-CUDA device has <see cref="EnsureDeviceRoom"/>).
    /// A request's slot - made, cloned or grown - first takes back what no running request uses, the cheapest loss first and only
    /// as much as it lacks (<see cref="GiveBackIdleDeviceMemory"/>); a request whose slot still finds no memory waits beside
    /// running ones and is refused, with the bytes it needs and the bytes free, when it runs alone (<see cref="PlaceRefusedCopies"/>).
    /// Before, only a request beside running ones took anything back, and then every idle slot's copies at once: a lone one
    /// allocated beside whatever finished requests had left. Gemma 4 26B-A4B at a 131,072-token window on a 24 GB card served two
    /// 126K-token prompts, 2,775 MiB of caches each, and failed the third with a bare HTTP 500, the first two conversations'
    /// copies still on the device.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>What making room may cost the conversations the prefix cache keeps.</summary>
        private enum ConversationLoss
        {
            /// <summary>Nothing: only what belongs to no conversation goes.</summary>
            None,
            /// <summary>Their device copies, where the host has room for their rows: their next turns upload them again.</summary>
            DeviceCopies,
            /// <summary>Where the host has no room for the rows, the oldest conversations themselves: their next turns prefill
            /// again, and the prefix cache is told.</summary>
            Conversations,
        }

        /// <summary>How often each stage of <see cref="GiveBackIdleDeviceMemory"/> gave something back (tests, diagnostics): 1 the
        /// kept graph arenas, 2 a pooled slot's copies, 3 the graphs, 4 a conversation's copies (its rows on the host), 5 a
        /// conversation.</summary>
        internal int[] IdleRoomStages { get; } = new int[6];

        /// <summary>Tests, probes: the bytes of device copies a retained payload's caches and states hold now.</summary>
        internal long RetainedDeviceBytesForTests(string payloadKey) => TryGetRetained(payloadKey, out Slot slot) ? DeviceCopyBytes(slot) : 0;

        /// <summary>Tests: the bytes of a request's slot's caches at its capacity.</summary>
        internal long SlotCacheBytesForTests(string requestId) => TryGetSlot(requestId, out Slot slot) ? GrownCacheBytes(slot, slot.Capacity) : 0;

        /// <summary>Tests, probes: the bytes of device copies the primary cache holds now.</summary>
        internal long PrimaryDeviceBytesForTests => DeviceCopyBytes(_activeKey == null ? SnapshotActiveFields() : _primary);

        // ---------------------------------------------------------------- what is short

        /// <summary>What the device lacks for <paramref name="needBytes"/> beside its headroom, the bytes reserved on it and the room
        /// media wait for (<see cref="WaitingMediaBytes"/>), as it stands (0 when it fits or is not measured).</summary>
        private long DeviceShortage(long needBytes)
            => needBytes <= 0 || DeviceRoomReading() is not { } m ? 0
                : Math.Max(0, needBytes + SlotHeadroom(m.Total) + GgmlReservedBytes + WaitingMediaBytes - m.Free);

        /// <summary>
        /// What the device shortest of room lacks, as it stands, for one more slot of <paramref name="capacity"/> cells beside its
        /// headroom (0 when every device fits it or none is measured yet). One device: with <paramref name="promptBytes"/> beside
        /// it (default: the narrowest prompt step's, <see cref="NarrowestGgmlPromptStepBytes"/>; admitted where only the slot fit,
        /// a request found no room for its prompt and failed, DeepSeek V4.1 at four requests on an A40). A mesh: every device that
        /// holds part of a slot (<see cref="_slotShares"/>: a stage's layers, a rank's heads) against its own free memory. Before,
        /// a tensor-parallel or layer-split model gave every concurrent request a slot, and a GPU that filled aborted the process
        /// inside ggml.
        /// </summary>
        private long SlotShortage(int capacity, long promptBytes = -1)
        {
            if (_mesh.IsSingleDevice)
                return _slotStateBytes < 0 ? 0
                    : DeviceShortage(SlotDeviceBytes(capacity) + SpeculatingSlotExtraBytes() + (promptBytes < 0 ? NarrowestGgmlPromptStepBytes() : promptBytes));
            long worst = 0;
            _slotDeficitDetail = null;
            if (_slotShares == null) return 0;
            foreach (var (stage, rank, perToken, states) in _slotShares)
            {
                if (MeshDeviceMemory(stage, rank) is not { } m) continue;
                long need = perToken * capacity + states + SlotMarginBytes + (stage == 0 && rank == 0 ? WaitingMediaBytes : 0);   // (towers run there)
                long shortBy = need + SlotHeadroom(m.Total) - m.Free;
                if (shortBy > worst)
                {
                    worst = shortBy;
                    _slotDeficitDetail = string.Create(CultureInfo.InvariantCulture,
                        $"device {_mesh.GlobalDevice(stage, rank)} (stage {stage}): {m.Free / 1048576.0:F0} MB free of {m.Total / 1048576.0:F0}, " +
                        $"its share of the slot {need / 1048576.0:F0} MB ({perToken * capacity / 1048576.0:F0} cache, {states / 1048576.0:F0} states, " +
                        $"{SlotMarginBytes / 1048576.0:F0} margin) and the headroom {SlotHeadroom(m.Total) / 1048576.0:F0} MB");
                }
            }
            return worst;
        }

        /// <summary>The device a mesh's last <see cref="SlotShortage"/> found shortest of room, with its numbers (null: none short).</summary>
        private string _slotDeficitDetail;

        /// <summary>The room a lone prompt's step at full width - the scheduler's, within a sliding-window ring's bound and
        /// <paramref name="cells"/> - wants past the shared arenas it regrows in place (0 where nothing was learned): what
        /// <see cref="PromptRowsWithinRoom"/> would otherwise narrow the prompt's steps for.</summary>
        private long WidestGgmlPromptStepBytes(int cells)
        {
            if (_promptBytesPerRow <= 0 || !BoundsReplayGraphsByDeviceRoom || !_mesh.IsSingleDevice) return NarrowestGgmlPromptStepBytes();
            long rows = Math.Min(cells, Math.Min(_schedulerSoloStepTokens > 0 ? _schedulerSoloStepTokens : PromptChunkTokens, _maxSequenceStepRows));
            long arenas = GraphCacheDeviceMemoryForTests != null ? 0 : StepArenaBytes(0, 0);
            return Math.Max(NarrowestGgmlPromptStepBytes(), rows * _promptBytesPerRow + PromptRunFloorBytes - arenas);
        }

        // ---------------------------------------------------------------- giving back

        /// <summary>
        /// Gives back device memory no running request uses until <paramref name="shortBy"/> (read anew after every step) is
        /// covered, the cheapest loss first; returns what is still lacking:
        /// <list type="number">
        /// <item>the kept graph arenas (the next graph makes its own);</item>
        /// <item>pooled slots' device copies, the largest first (they belong to no conversation and their rows are dead);</item>
        /// <item>graphs nothing running replays: all of them while no request holds a slot, else those a block drafter's cache keeps
        /// past each stage's minimum (<see cref="ReleaseDrafterGraphs"/>);</item>
        /// <item>the conversations the prefix cache keeps, the least recently used first (<see cref="Slot.RetainedAt"/>), a checkpoint
        /// whose file is still to be written (<see cref="IPrefixPayloadSink.AwaitsFile"/>) after the others: a
        /// conversation's device copies go and its rows stay on the host, where the host has room for them within the process's
        /// memory limit (<see cref="HostHasRoomFor"/>); without that room, and with <paramref name="loss"/> allowing it, the
        /// oldest conversations are released and the prefix cache is told, until the host can take the rows or the device has the
        /// room. <paramref name="keepKey"/>, the state the incoming request continues, is never released and gives up its copies
        /// last.</item>
        /// </list>
        /// Where the executor keeps no device copies apart from the host tensors (Metal), only the first and third apply: a slot
        /// there gives memory back only by going.
        /// </summary>
        private long GiveBackIdleDeviceMemory(Func<long> shortBy, ConversationLoss loss, string what, string keepKey = null, Func<string, bool> keeps = null)
        {
            long deficit = shortBy(), before = deficit;
            if (deficit <= 0) return 0;
            if (IsGgmlBackend && GgmlBasicOps.ReleaseKeptArenas() > 0)
            {
                IdleRoomStages[1]++;
                deficit = shortBy();
            }
            while (deficit > 0 && DropsIdleSlotMirrors && LargestPooledSlotOnDevice() is { } pooled)
            {
                DropSlotDeviceCopies(pooled, keepRows: false);
                IdleRoomStages[2]++;
                deficit = shortBy();
            }
            if (deficit > 0 && ReleaseIdleGraphs() > 0)
            {
                IdleRoomStages[3]++;
                deficit = shortBy();
            }
            if (deficit <= 0 || loss == ConversationLoss.None || !DropsIdleSlotMirrors || _retainedSlots is not { Count: > 0 })
                return Math.Max(0, deficit);

            int moved = 0, released = 0;
            long movedBytes = 0, releasedBytes = 0, started = System.Diagnostics.Stopwatch.GetTimestamp();
            List<KeyValuePair<string, Slot>> byUse = _retainedSlots.OrderBy(kv => kv.Key == keepKey)
                .ThenBy(kv => _prefixCacheSink?.AwaitsFile(kv.Key) == true).ThenBy(kv => kv.Value.RetainedAt).ToList();
            int oldest = 0;
            if (keeps != null) byUse = byUse.OrderBy(kv => keeps(kv.Key)).ToList();   // (stable: the order above within each)
            foreach (var (key, slot) in byUse)
            {
                if (deficit <= 0) break;
                if (!Kept(key, slot)) continue;
                long bytes = DeviceCopyBytes(slot);
                if (bytes <= 0) continue;   // its rows are on the host already: its going would free nothing here
                bool room = HostRoomMadeFor(slot);
                // The host has no room for this conversation's rows: the least recently used ones go until it has, or until this
                // one is the least recently used itself.
                for (; !room && loss == ConversationLoss.Conversations && oldest < byUse.Count && Kept(key, slot); oldest++)
                {
                    var (oldKey, old) = byUse[oldest];
                    if (oldKey == keepKey || keeps?.Invoke(oldKey) == true || !Kept(oldKey, old)) continue;
                    releasedBytes += SlotStorageBytes(old);
                    _retainedSlots.Remove(oldKey);
                    DisposeSlot(old);
                    _prefixCacheSink?.OnPayloadInvalidated(oldKey, InvalidationReason.NativeSlotReclaimed);
                    released++;
                    IdleRoomStages[5]++;
                    room = Kept(key, slot) && HostRoomMadeFor(slot);
                }
                if (room)
                {
                    DropSlotDeviceCopies(slot, keepRows: true);
                    moved++;
                    movedBytes += bytes;
                    IdleRoomStages[4]++;
                }
                deficit = shortBy();
            }
            if (moved + released > 0)
            {
                var said = new List<string>(2);
                if (moved > 0) said.Add($"{moved} kept conversation{(moved == 1 ? "" : "s")} moved to the host ({Mib(movedBytes)} MiB; their next turns upload them)");
                if (released > 0) said.Add($"{released} kept conversation{(released == 1 ? "" : "s")} released ({Mib(releasedBytes)} MiB, the host has no room for more; their next turns prefill again)");
                Console.Error.WriteLine($"[{Config.Architecture}] device memory short{(before < long.MaxValue ? $" by {Mib(before)} MiB" : "")} for {what}: {string.Join(", ", said)}, in {(long)System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds} ms.");
            }
            return Math.Max(0, deficit);

            // A payload that went with one released above (a checkpoint over its rows) is skipped.
            bool Kept(string k, Slot s) => s.K != null && _retainedSlots.TryGetValue(k, out Slot held) && ReferenceEquals(held, s);
        }

        /// <summary>
        /// Room for <paramref name="shortBy"/> as <see cref="GiveBackIdleDeviceMemory"/> makes it, conversations released only where
        /// that is of use. Beside running requests, where the device memory they hold covers what lacks: short of it the request
        /// waits anyway. <paramref name="alone"/>, where it lets the slot itself in, the headroom, the margin and the prompt step it
        /// was asked beside aside: short of that the request is refused anyway.
        /// </summary>
        private long MakeIdleRoom(Func<long> shortBy, bool alone, string what, string keepKey = null)
        {
            long deficit = GiveBackIdleDeviceMemory(shortBy, ConversationLoss.DeviceCopies, what, keepKey);
            if (deficit <= 0 || !DropsIdleSlotMirrors) return deficit;
            long held = KeptDeviceBytes(keepKey);
            long beside = alone && DeviceRoomReading() is { } m
                ? SlotHeadroom(m.Total) + GgmlReservedBytes + SlotMarginBytes + NarrowestGgmlPromptStepBytes() : 0;
            return held > 0 && held + beside >= deficit
                ? GiveBackIdleDeviceMemory(shortBy, ConversationLoss.Conversations, what, keepKey) : deficit;
        }

        /// <summary>The device memory the kept conversations hold, <paramref name="keepKey"/>'s aside.</summary>
        private long KeptDeviceBytes(string keepKey = null, Func<string, bool> keeps = null)
            => _retainedSlots?.Sum(kv => kv.Key == keepKey || keeps?.Invoke(kv.Key) == true ? 0
                : RetainedPayloadBytesForTests?.Invoke(kv.Key) ?? DeviceCopyBytes(kv.Value)) ?? 0;

        private Slot LargestPooledSlotOnDevice()
        {
            Slot largest = null;
            if (_slotPool != null)
                foreach (Slot pooled in _slotPool)
                    if (!pooled.DeviceCopiesDropped && (largest == null || pooled.Capacity > largest.Capacity)) largest = pooled;
            return largest;
        }

        /// <summary>Drops the cached graphs nothing running replays: every one while no request holds a slot (each binds a finished
        /// request's slot, and the next request's binds its own), else the drafter's beyond its minimum. How many.</summary>
        private int ReleaseIdleGraphs()
        {
            if (!DropsIdleSlotMirrors || _activeKey != null || _slots is { Count: > 0 }) return ReleaseDrafterGraphs();
            int graphs = _graphCache.Count + _rankGraphCache.Count;
            if (graphs > 0) ClearGraphCache();
            return graphs;
        }

        /// <summary>Drops the device copies of a slot no request runs on, with <paramref name="keepRows"/> its rows and states
        /// brought to the host first: the slot's next graph uploads what it binds. The cached graphs go too: they are keyed by the
        /// host addresses whose device copies they bind.</summary>
        private void DropSlotDeviceCopies(Slot slot, bool keepRows)
        {
            // An idle slot's verify buffers are allocated again by its next verify; dropped with its copies they had stayed (two
            // pooled Flash Next MTP slots held 891 MB of them on a full A40).
            ReleaseWindowBuffers(slot);
            if (keepRows) SyncToHost(slot);
            slot.DeviceDirty = false;
            foreach (Tensor t in AllCacheTensors(slot.K)) InvalidateTensorDeviceCache(t);
            foreach (Tensor t in AllCacheTensors(slot.V)) InvalidateTensorDeviceCache(t);
            if (slot.Recurrent != null)
                foreach (RecurrentState[] layer in slot.Recurrent)
                    if (layer != null)
                        foreach (RecurrentState state in layer)
                            if (state != null)
                                foreach (Tensor t in state.HostTensors) InvalidateTensorDeviceCache(t);
            slot.DeviceCopiesDropped = true;
            ClearGraphCache();
        }

        /// <summary>
        /// The warm-up's passes on the primary cache are done, and the requests run in slots of their own
        /// (<see cref="PrimaryCacheAllocationLength"/>): its device copies go. What the warm-up is for stays - the loaded kernels and
        /// the step arenas it grew; its graphs bind the primary and serve no request (<see cref="WarmPooledSlot"/> makes the ones the
        /// first request takes). A forward on the primary makes the copies again. Kept, they were the 4,096 cells a 2,048-token
        /// warm-up grew it to: 280 MiB of Gemma 4 26B-A4B, most of it its sliding windows' rings.
        /// </summary>
        private void GiveBackPrimaryDeviceCopies()
        {
            if (!DropsIdleSlotMirrors || !SupportsUnifiedBatching || _activeKey != null || PrimaryDeviceBytesForTests <= 0) return;
            Slot primary = SnapshotActive();
            DropSlotDeviceCopies(primary, keepRows: true);
            _cacheDeviceDirty = false;
        }

        /// <summary>The bytes of the device copies <paramref name="slot"/>'s caches and states hold now, on every device of the
        /// mesh; 0 where its bytes are on the host alone.</summary>
        private long DeviceCopyBytes(Slot slot)
        {
            if (slot?.K == null || !IsGgmlBackend) return 0;
            bool switches = _mesh.Stages > 1 || RankedSlotCopies;
            int previous = switches ? GgmlBasicOps.GetActiveRank() : 0;
            long bytes = 0;
            try
            {
                for (int stage = 0; stage < _mesh.Stages; stage++)
                    for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                    {
                        if (switches) GgmlBasicOps.SetActiveRank(_mesh.GlobalDevice(stage, rank));
                        foreach (Tensor[][] caches in new[] { slot.K, slot.V })
                            for (int e = 0; caches != null && e < caches.Length; e++)
                                if (CacheStage(e) == stage && caches[e] is { } entry && rank < entry.Length) Count(entry[rank]);
                        for (int l = 0; slot.Recurrent != null && l < slot.Recurrent.Length; l++)
                            if (slot.Recurrent[l] is { } layer && StageOfLayer(l) == stage && rank < layer.Length && layer[rank] is { } state)
                                foreach (Tensor t in state.HostTensors) Count(t);
                    }
            }
            finally
            {
                if (switches) GgmlBasicOps.SetActiveRank(previous);
            }
            return bytes;

            void Count(Tensor t)
            {
                // (Negative: a zero-copy wrap of the host bytes, no device memory of its own.)
                if (t != null) bytes += Math.Max(0, GgmlBasicOps.CachedBufferBytes(TensorComputePrimitives.GetStoragePointer(t)));
            }
        }

        /// <summary>The larger of these and 1/16 of the host's memory (the process's limit: its memory cgroup's, or the machine's)
        /// stays free of conversations' rows moved off the device: what the process still allocates for its requests.</summary>
        private const long HostReserveBytes = 2L << 30;

        /// <summary>
        /// Whether the host can take the rows <paramref name="slot"/>'s device copies hold: always where its host tensors hold them
        /// already, or the host's memory is not known (as before); else where what the process may still use
        /// (<see cref="MappedTableWarm.HostMemoryAvailable"/>: within its memory cgroup, the page cache counted, but not the weights
        /// it reads through it) leaves <see cref="HostReserveBytes"/> beside them. A slot's host tensors are committed as they are
        /// written, so the rows are new memory: unchecked, sixteen 126K-token conversations of Gemma 4 26B-A4B (2.7 GB each)
        /// would have been written into a 22 GB container.
        /// </summary>
        private bool HostHasRoomFor(Slot slot)
        {
            if (!slot.DeviceDirty) return true;
            long available = HostMemoryAvailableForTests.Value ?? MappedTableWarm.HostMemoryAvailable();
            return available <= 0
                || available - HostMappedWeightBytes() - SlotStorageBytes(slot) >= Math.Max(HostReserveBytes, MappedTableWarm.HostMemoryAllowance() / 16);
        }

        /// <summary><see cref="HostHasRoomFor"/>, after the host blocks the GGML allocators keep for reuse are given back where it
        /// has none (they hold no conversation: a new slot's host tensors are then fresh mappings, committed as they are
        /// written).</summary>
        private bool HostRoomMadeFor(Slot slot)
        {
            if (HostHasRoomFor(slot)) return true;
            long given = 0;
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                    if (_mesh.Allocator(stage, rank) is GgmlAllocator ggml) given += ggml.Context.ReleasePooledMemory();
            return given > 0 && HostHasRoomFor(slot);
        }

        // ---------------------------------------------------------------- slots made with room

        /// <summary>
        /// A lone request's new slot of <paramref name="capacity"/> cells: what idle state holds on the device goes first, as much as
        /// the slot lacks. Room for its prompt's steps at full width is made from conversations' copies only; for the slot beside the
        /// narrowest step, conversations are released too where the host cannot take their rows. Nothing is refused here: the
        /// device's reading is an estimate, and the slot's own allocation decides (<see cref="PlaceRefusedCopies"/>).
        /// </summary>
        private void MakeRoomForLoneSlot(string requestId, int capacity)
        {
            if (!DropsIdleSlotMirrors || _slotStateBytes < 0) return;
            int cells = AlignedSlotCapacity(capacity);
            // A pooled slot that holds the request, its copies standing, costs the device nothing.
            if (_slotPool?.Exists(p => !p.DeviceCopiesDropped && p.Capacity >= cells) == true) return;
            // (One reading of the device where it fits: a query takes up to 3 ms on an RTX PRO 4000.)
            string what = $"{requestId}'s slot of {cells.ToString("N0", CultureInfo.InvariantCulture)} cells";
            long wide = WidestGgmlPromptStepBytes(cells);
            if (GiveBackIdleDeviceMemory(() => SlotShortage(cells, wide), ConversationLoss.DeviceCopies, what) <= 0) return;
            long deficit = MakeIdleRoom(() => SlotShortage(cells), alone: true, what);
            LogGgmlDeviceHoldings($"{what} ({SlotDeviceBytes(cells) >> 20} MiB, {deficit >> 20} MiB short)");
        }

        /// <summary>
        /// Room for a copy of a kept state sized for <paramref name="capacityTokens"/> that a request is about to run on (a clone of
        /// <paramref name="keepKey"/>). The copy is tried whatever comes of it: one that finds no memory is declined
        /// (<see cref="TryCloneRetainedCache(string, string, int, int)"/>).
        /// </summary>
        private void MakeRoomForClone(int capacityTokens, string keepKey)
        {
            if (!DropsIdleSlotMirrors || !AdmitsSlotsByDeviceMemory || _slotStateBytes < 0) return;
            int cells = AlignedSlotCapacity(Math.Max(FreshSlotTokens, capacityTokens));
            if (_slotPool?.Exists(p => !p.DeviceCopiesDropped && p.Capacity >= cells) == true) return;
            MakeIdleRoom(() => SlotShortage(cells), alone: _slots is not { Count: > 0 }, "a clone of a cached prefix", keepKey);
        }

        /// <summary>A lone request's slot growing to <paramref name="capacity"/> cells: room for the grown caches beside those its
        /// rows are copied from (an empty slot's go before the new ones get their copies).</summary>
        private void MakeRoomForLoneGrowth(string requestId, Slot slot, int capacity)
        {
            if (!DropsIdleSlotMirrors) return;
            string what = string.Create(CultureInfo.InvariantCulture, $"{requestId}'s slot growing from {slot.Capacity:N0} to {capacity:N0} cells");
            string source = null;
            _clonedFrom?.TryGetValue(requestId, out source);
            if (!_mesh.IsSingleDevice)
            {
                MakeIdleRoom(() => SlotShortage(capacity), alone: true, what, source);
                return;
            }
            long need = GrowthBytes(slot, capacity);
            MakeIdleRoom(() => DeviceShortage(need), alone: true, what, source);
        }

        /// <summary>What <paramref name="slot"/> grown to <paramref name="capacity"/> cells takes on one device beyond what it holds
        /// there, with a slot's margin and a narrowest prompt step: the grown caches beside those its rows are copied from (an
        /// empty slot's go first), and its states where its rows are on the host (it grows there, and its next graph uploads it
        /// whole). On Metal, whose slots are the host tensors, the grown caches, a sliding window's rings left out as ever.</summary>
        private long GrowthBytes(Slot slot, int capacity)
        {
            long beside = SlotMarginBytes + NarrowestGgmlPromptStepBytes();
            if (!DropsIdleSlotMirrors) return _slotBytesPerToken * capacity + beside;
            long states = RecurrentStateBytes(slot), held = DeviceCopyBytes(slot);
            long bytes = GrownCacheBytes(slot, capacity) + (held == 0 ? states : 0);
            if (slot.Length == 0) bytes = Math.Max(0, bytes - Math.Max(0, held - states));
            return bytes + beside;
        }

        /// <summary>
        /// A request's first step on a slot it adopted at admission whose rows a shortage moved to the host: its next graph uploads
        /// the slot whole, so the room is made as for a new slot, and beside running requests that leave none it waits
        /// (<see cref="SequenceSlotUnavailableException"/>). Unmade, the upload found the device full and the step failed first.
        /// </summary>
        private void EnsureRoomForUpload(string requestId, Slot slot)
        {
            if (!DropsIdleSlotMirrors || !AdmitsSlotsByDeviceMemory || slot.Length == 0 || DeviceCopyBytes(slot) > 0) return;
            string source = null;
            _clonedFrom?.TryGetValue(requestId, out source);
            bool alone = !OtherRequestsHoldSlots(requestId);
            long need = SlotStorageBytes(slot) + SlotMarginBytes + NarrowestGgmlPromptStepBytes();
            long deficit = MakeIdleRoom(() => _mesh.IsSingleDevice ? DeviceShortage(need) : SlotShortage(slot.Capacity), alone,
                $"{requestId}'s conversation back from the host", source);
            if (deficit <= 0 || alone) return;
            AdoptedGrowthWaits++;
            throw new SequenceSlotUnavailableException(string.Create(CultureInfo.InvariantCulture,
                $"{Config.Architecture}: no device memory for {requestId}'s kept conversation ({Mib(need):N0} MiB, {Mib(deficit):N0} MiB short beside " +
                $"the headroom); it waits for a running request to finish."));
        }

        /// <summary>The bytes <paramref name="slot"/>'s caches take at <paramref name="capacity"/> cells, a sliding-window ring's its
        /// cells whatever the capacity (every rank's).</summary>
        private long GrownCacheBytes(Slot slot, int capacity)
        {
            long bytes = 0;
            for (int e = 0; slot.K != null && e < slot.K.Length; e++)
                foreach (Tensor[] entry in new[] { slot.K[e], slot.V?[e] })
                    if (entry != null)
                        foreach (Tensor t in entry)
                            if (t != null) bytes += t.Storage.ByteLength / Math.Max(1, t.Sizes[1]) * CacheCells(e, capacity);
            return bytes;
        }

        /// <summary>The kept state each running request's slot was cloned from: making room for the request never releases it.</summary>
        private Dictionary<string, string> _clonedFrom;

        /// <summary>New slots whose device copies the device refused and which were then placed, or not, once everything idle was
        /// given back (tests).</summary>
        internal int RefusedSlotCopies { get; private set; }

        /// <summary>
        /// The device had no memory for the copies of <paramref name="slot"/>, a request's slot that holds no rows yet
        /// (<see cref="PrimeDeviceCopies"/>): everything idle goes and they are made again. Where the device still refuses them with
        /// less free than they take, the slot goes back, and the request waits for a running one to finish or, alone, is refused
        /// with what it needs and what is free (<see cref="SequenceRoomExhaustedException"/>): no other request will give it room,
        /// and run on, its first step failed inside a native call.
        /// </summary>
        private void PlaceRefusedCopies(string requestId, Slot slot)
        {
            if (slot.Length > 0) throw new InvalidOperationException($"{Config.Architecture}: {requestId}'s slot holds rows: its device copies are not a new slot's.");
            slot.DeviceCopiesRefused = false;
            RefusedSlotCopies++;
            bool alone = !OtherRequestsHoldSlots(requestId);
            long bytes = SlotStorageBytes(slot);
            // What did fit goes too, so the caches' and the states' copies are each made as one allocation again.
            DropSlotDeviceCopies(slot, keepRows: false);
            slot.DeviceCopiesDropped = false;
            string what = $"{requestId}'s slot, whose copies the device refused";
            GiveBackIdleDeviceMemory(() => long.MaxValue, ConversationLoss.DeviceCopies, what);
            // Those the host has no room for go only where that lets the slot in.
            long held = KeptDeviceBytes();
            if (held > 0 && DeviceRoomReading() is { } left && left.Free < bytes && left.Free + held >= bytes)
                GiveBackIdleDeviceMemory(() => long.MaxValue, ConversationLoss.Conversations, what);
            if (PrimeDeviceCopies(slot, overwritten: false)) return;
            if (DeviceRoomReading() is not { } room || room.Free >= bytes - DeviceCopyBytes(slot))
            {
                ZeroHostRowsPast(slot, 0);
                return;   // not for want of memory: the first graph binds them, and uploads the host's
            }
            int cells = slot.Capacity;
            held = KeptDeviceBytes();
            if (_slots?.Remove(requestId) == true) NoteSlotLeft();
            DisposeSlot(slot);
            long free = DeviceRoomReading() is { } now ? now.Free : room.Free;
            string needs = string.Create(CultureInfo.InvariantCulture,
                $"{requestId} needs a slot of {cells:N0} cells, {Mib(bytes):N0} MiB of device memory, and the device has {Mib(free):N0} MiB free of {Mib(room.Total):N0}");
            if (!alone)
                throw new SequenceSlotUnavailableException($"{Config.Architecture}: {needs}; it waits for a running request to finish.");
            SlotRefusals++;
            string idle = held > 0 ? $"{Mib(free + held).ToString("N0", CultureInfo.InvariantCulture)} with every finished conversation released"
                : "with every finished conversation's memory given back";
            throw new SequenceRoomExhaustedException($"{Config.Architecture}: {needs}, {idle}, and no other request runs. " +
                "A shorter prompt or a smaller max_tokens fits; the request was refused before any of it ran.", bytes, free);
        }
    }
}
