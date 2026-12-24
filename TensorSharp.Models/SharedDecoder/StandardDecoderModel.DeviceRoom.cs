// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Linq;

using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Models
{
    /// <summary>
    /// Device memory on one direct-CUDA device (<see cref="DeviceRoomManaged"/>), which the model accounts and reclaims itself.
    /// Before it allocates a slot, copies one or runs a lone prompt's step, it makes room in a fixed order, the cheapest loss
    /// first (<see cref="EnsureDeviceRoom"/>): finished requests' pooled slots, parked recordings, the window buffers retained
    /// slots keep, then finished conversations the prefix cache keeps, the oldest first, and for a prompt step the cached graphs
    /// last. A new request whose slot cannot fit waits beside running ones and is refused, with the numbers, when it runs
    /// alone; a running request's growth that cannot fit fails with what holds the device. The prefix cache sees the device's
    /// deficit below its headroom (<see cref="DeviceMemoryDeficitBytes"/>), and the allocator asks the model for memory when
    /// an allocation no site sized finds the device full (<see cref="ReclaimForAllocator"/>). Before, room checks counted every
    /// block the allocator cached as free, a prompt step's first reaction to pressure was to drop every cached graph, and a
    /// 47K-token request on a 32 GB RTX PRO 4500 failed part way with CUDA error 2 (HTTP 500) where releasing a finished
    /// conversation would have made room (issue #376).
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Device memory this model accounts and reclaims itself: one direct-CUDA device, or a test's stand-in
        /// (<see cref="DeviceRoomForTests"/>). A split or tensor-parallel mesh keeps today's checks.</summary>
        private bool DeviceRoomManaged => DeviceRoomForTests != null
            || (_backend == BackendType.Cuda && _allocator is TensorSharp.Cuda.CudaAllocator
                && _mesh != null && _mesh.Stages == 1 && _mesh.TensorParallel == 1 && LayerSplitGroup == null);

        /// <summary>Tests stand in for the device: its free bytes (with the blocks its allocator frees on demand) and total,
        /// read at every question.</summary>
        internal Func<(long Free, long Total)> DeviceRoomForTests { get; set; }

        /// <summary>How often each stage of <see cref="EnsureDeviceRoom"/> (and the allocator's reclaimer) freed something,
        /// by stage: 1 cached blocks trimmed, 2 pooled slots, 3 parked recordings, 4 retained slots' window buffers,
        /// 5 retained conversations, 6 the cached graphs.</summary>
        internal int[] DeviceRoomStages { get; } = new int[7];

        /// <summary>Tests: room for <paramref name="bytes"/> of recorded steps beside the running requests, as a step that could
        /// not record asks for it (<see cref="RecordingRoomBytes"/>), at a size the test chooses; with <paramref name="mayEvict"/>
        /// false, as a check that releases no conversation asks.</summary>
        internal bool EnsureRecordingRoomForTests(long bytes, bool mayEvict = true)
            => EnsureDeviceRoom(bytes, RunningSlots(), RoomUse.Recording, mayEvict, "recorded steps (test)");

        /// <summary>New requests refused because their slot does not fit the device alone (tests check the route).</summary>
        internal int SlotRefusals { get; private set; }

        /// <summary>New requests that wait for a running one to finish before their slot fits (tests check the route).</summary>
        internal int SlotWaits { get; private set; }

        private enum RoomUse
        {
            /// <summary>A slot's caches and states (made, copied or grown): beside the headroom and room for a prompt step or
            /// a request's recordings, whichever is larger.</summary>
            Slot,
            /// <summary>A lone prompt's step: its rows' activations and scratch, as the step was sized.</summary>
            PromptStep,
            /// <summary>Recorded steps (<see cref="RecordingRoomBytes"/>); the parked recordings are not given up for them.</summary>
            Recording,
            /// <summary>A shared-row checkpoint's recurrent states (StandardDecoderModel.RowShares.cs): beside the headroom.</summary>
            States,
            /// <summary>A slot at its floor: beside the headroom and the narrowest prompt step only (a lone request's slot, a
            /// running one's growth, an adopted copy, where their whole room could not be made).</summary>
            SlotFloor,
        }

        // ---------------------------------------------------------------- the device

        // The last reading of the device, and when it was taken (Stopwatch ticks; 0: none since this model allocated or freed).
        private (long Free, long Total) _deviceReading;
        private long _deviceReadAt;
        private bool _deviceRoomLogged;

        private static readonly long DeviceReadTicks = Stopwatch.Frequency / 10;

        /// <summary>
        /// The device's free bytes, with the large blocks the CUDA allocator caches (it frees them on demand; the shards' small
        /// blocks are not counted), and its total; (long.MaxValue, 0) where not known. Read again when <paramref name="fresh"/>,
        /// after this model allocated or freed a slot, and 100 ms after the last reading otherwise: cuMemGetInfo took about
        /// 3 ms on an RTX PRO 4000.
        /// </summary>
        private (long Free, long Total) DeviceMemory(bool fresh = false)
        {
            if (DeviceRoomForTests is { } stand)
            {
                var (standFree, standTotal) = stand();
                return (Math.Max(0, standFree - CudaReservedBytes), standTotal);
            }
            long now = Stopwatch.GetTimestamp();
            if (!fresh && _deviceReadAt != 0 && now - _deviceReadAt < DeviceReadTicks) return _deviceReading;
            if (_allocator is not TensorSharp.Cuda.CudaAllocator cuda || !cuda.TryGetDeviceMemory(out long free, out long total))
                return (long.MaxValue, 0);
            if (!_deviceRoomLogged)
            {
                _deviceRoomLogged = true;
                cuda.LogDeviceRoom($"{Config.Architecture} device room");
            }
            _deviceReading = (Math.Max(0, free - CudaReservedBytes), total);
            _deviceReadAt = now;
            return _deviceReading;
        }

        /// <summary>
        /// The bytes claimed ahead of use on this model's direct-CUDA device (<see cref="GpuMemoryBudget.Reserve"/>: a loaded
        /// vision tower's weights before their upload and the compute of the largest image it accepts), which
        /// <see cref="DeviceMemory"/> leaves out of the free bytes, so slots, their growth and prompt steps leave them free.
        /// A test standing in for the device (<see cref="DeviceRoomForTests"/>) sees only the reservations on the device it
        /// names (<see cref="ReservationDeviceForTests"/>), none by default.
        /// </summary>
        private long CudaReservedBytes
        {
            get
            {
                (BackendType Backend, int Device)? device = ReservationDeviceForTests;
                if (device == null && DeviceRoomForTests == null && _allocator is TensorSharp.Cuda.CudaAllocator cuda)
                    device = (BackendType.Cuda, cuda.DeviceId);
                return device is { } d ? GpuMemoryBudget.ReservedBytes(d.Backend, d.Device) : 0;
            }
        }

        /// <summary>Tests: the device whose reservations this model's readings leave out while a test stands in for the device
        /// (<see cref="DeviceRoomForTests"/>, <see cref="DeviceMemoryProbe"/>).</summary>
        internal (BackendType Backend, int Device)? ReservationDeviceForTests { get; set; }

        /// <summary>This model allocated or freed device memory: the next question reads the device anew.</summary>
        private void NoteDeviceMemoryChanged() => _deviceReadAt = 0;

        /// <summary>What a use's room is measured against, read anew: a lone prompt's step and recordings by what tests stand in
        /// for it (<see cref="PromptFreeBytesForTests"/>), else the device.</summary>
        private long RoomFree(RoomUse use)
        {
            long device = DeviceMemory(fresh: true).Free;
            return use is RoomUse.PromptStep or RoomUse.Recording && PromptFreeBytesForTests is { } prompt ? prompt() : device;
        }

        /// <summary>The narrowest lone-prompt step on direct CUDA (256 rows and its scratch), which a prompt narrows to when
        /// the device is short (<see cref="CudaPromptStepTokens"/>); 0 elsewhere.</summary>
        private long NarrowestPromptStepBytes => _backend == BackendType.Cuda ? 256 * CudaPromptRowBytes() + CudaPromptReserveBytes : 0;

        /// <summary>
        /// The free bytes <paramref name="bytes"/> of <paramref name="use"/> want: a slot's beside the headroom and the larger of
        /// a lone prompt's step and a request's recordings (a slot that took them made the next prompt narrower and its decode
        /// unrecorded); a prompt step's and the recordings' as 4c819ed2 sized them, without the headroom (a step that narrows
        /// against more than that would split prompts where it did not, which changes their arithmetic).
        /// </summary>
        private long RoomNeed(long bytes, long total, RoomUse use)
            => use switch
            {
                RoomUse.Slot => bytes + DeviceHeadroom(total) + Math.Max(PromptStepBytes, RecordingRoomBytes),
                RoomUse.SlotFloor => bytes + DeviceHeadroom(total) + NarrowestPromptStepBytes,
                RoomUse.States => bytes + DeviceHeadroom(total),
                _ => bytes,
            };

        // ---------------------------------------------------------------- making room

        /// <summary>
        /// Make room for <paramref name="bytes"/> of <paramref name="use"/> (<see cref="RoomNeed"/>), the cheapest loss first,
        /// each stage only while the device is still short:
        /// <list type="number">
        /// <item>(last, once there is room) the allocator gives back the cached blocks the allocation needs at the driver, so
        /// its tensors do not each fail a cuMemAlloc and climb (nothing is lost);</item>
        /// <item>pooled slots, the largest first (they belong to no conversation);</item>
        /// <item>parked recordings that bind none of <paramref name="keep"/> (a later step records again), not for recordings;</item>
        /// <item>the window buffers the conversations the prefix cache keeps hold (<see cref="Retained"/>), the oldest first, never
        /// one of <paramref name="keep"/> (the next verify on such a slot allocates them again and records its windows anew);</item>
        /// <item>with <paramref name="mayEvict"/>, the conversations the prefix cache keeps, the oldest first, each reported to
        /// it as reclaimed (their next turns prefill again), never one of <paramref name="keep"/>; then, still short, the drafter
        /// rings no request holds, with the contexts they keep for finished requests' next turns
        /// (ModelBase.ReleaseIdleDFlashRings), the least recently kept first (counted as stage 4);</item>
        /// <item>for a prompt step, the cached graphs and every recording, which had been the first reaction.</item>
        /// </list>
        /// <paramref name="keep"/> holds the slots a step or a copy is about to use. False when even these made no room. One
        /// line goes to stderr for every call that released a conversation, naming what for.
        /// <para>The answer is the room: a caller does not read the device again to second-guess it. The window buffers stage 4
        /// frees wait in the CUDA allocator's small-block cache, which no reading of the device counts (an allocation that needs
        /// them takes them back at the reclaim ladder's second rung), so a reading after a true answer can still look short, and
        /// acting on it lost a conversation or narrowed a prompt step for room that had been made.</para>
        /// </summary>
        /// <param name="blockBytes">The size of the tensors the allocation is made of, whose cached blocks stay.</param>
        private bool EnsureDeviceRoom(long bytes, ReadOnlySpan<Slot> keep, RoomUse use, bool mayEvict, string what, long blockBytes = 0)
            => EnsureDeviceRoom(bytes, keep, use, mayEvict, what, out _, blockBytes);

        /// <summary>Make room as above, and say how much there is.</summary>
        /// <param name="room">The free bytes the stages reached, with the window buffers stage 4 freed (what a caller sizes its
        /// allocation from); long.MaxValue where the model does not manage the device or <paramref name="bytes"/> are none.</param>
        private bool EnsureDeviceRoom(long bytes, ReadOnlySpan<Slot> keep, RoomUse use, bool mayEvict, string what, out long room, long blockBytes = 0)
        {
            room = long.MaxValue;
            if (!DeviceRoomManaged || bytes <= 0) return true;
            _slotMutationDepth++;
            // What the stages below free is for this allocation: it goes back to the driver, not the allocator's cache, where a
            // disposed slot's capacity-class blocks would wait for a trim (ModelBase.ReturningToDriver).
            using IDisposable toDriver = ReturningToDriver();
            try
            {
                long free = RoomFree(use), before = free;
                room = free;
                long total = _deviceReading.Total;
                if (DeviceRoomForTests is { } stand) total = stand().Total;
                if (total <= 0) return true;   // the device does not say
                long need = RoomNeed(bytes, total, use);
                if (free < need) (_allocator as TensorSharp.Cuda.CudaAllocator)?.LogDeviceRoom($"{Config.Architecture} {what}: {Mib(need - free)} MiB short");

                // 2. Pooled slots, the largest first.
                bool freed = false;
                while (free < need && _slotPool is { Count: > 0 })
                {
                    Slot largest = _slotPool[0];
                    foreach (Slot pooled in _slotPool)
                        if (pooled.Capacity > largest.Capacity) largest = pooled;
                    _slotPool.Remove(largest);
                    DisposeSlot(largest);
                    freed = true;
                    free = RoomFree(use);
                }
                // A shared checkpoint's spare states are a pooled slot's kind of convenience (StandardDecoderModel.RowShares.cs).
                if (free < need && DisposeSpareCheckpointStates() > 0)
                {
                    freed = true;
                    free = RoomFree(use);
                }
                if (freed) DeviceRoomStages[2]++;

                // 3. Parked recordings no slot of keep binds.
                if (free < need && use != RoomUse.Recording && DisposeParkedRecordingsNotBinding(keep) > 0)
                {
                    DeviceRoomStages[3]++;
                    free = RoomFree(use);
                }

                // 4. The window buffers the conversations the prefix cache keeps hold, the oldest first, where they cover the
                // shortfall (short of it, conversations go next, and the buffers of those that stay would be lost for nothing).
                // They count as freed: each is under the CUDA allocator's large-block size, so a freed one waits in its
                // small-block cache, which the reading leaves out and an allocation that needs it takes back before it asks
                // anyone for memory (the reclaim ladder's second rung). Re-read only, the reading did not move: every retained
                // slot gave its buffers up, and the conversations went anyway.
                if (free < need && WindowBufferBytes(keep) >= need - free)
                {
                    bool buffers = false;
                    long counted = free;
                    foreach (Slot slot in _retainedSlots.Values.OrderBy(s => s.RetainedAt).ToList())
                    {
                        if (free >= need) break;
                        if (slot.K == null || Holds(keep, slot)) continue;
                        long windowBytes = ReleaseWindowBuffers(slot);
                        if (windowBytes <= 0) continue;
                        buffers = true;
                        counted += windowBytes;
                        NoteDeviceMemoryChanged();
                        free = Math.Max(RoomFree(use), counted);   // a reading that sees them (frees past the pool) counts them once
                    }
                    if (buffers) DeviceRoomStages[4]++;
                }

                // 5. The conversations the prefix cache keeps, the oldest first, where releasing them all and then the drafter
                // rings 5b gives back could make the room: short of it they went for nothing (a request beside running ones waits
                // anyway, a lone one runs on its floor, which RoomUse.SlotFloor then asks for alone), and so did the rings and
                // their contexts. A prompt step still releases them: the cached graphs follow.
                int released = 0;
                long releasedBytes = 0;
                bool reachable = free >= need || !mayEvict || use == RoomUse.PromptStep
                    || ReleasesCanReach(need - free, keep, IdleDFlashRingBytes);
                if (!reachable)
                    DeviceRoomReleasesSkipped++;
                else if (free < need && mayEvict && _retainedSlots is { Count: > 0 })
                {
                    foreach (var (key, slot) in _retainedSlots.OrderBy(kv => kv.Value.RetainedAt).ToList())
                    {
                        if (free >= need) break;
                        // A slot already gone (a checkpoint a hand-over or a release above took along) is skipped.
                        if (slot.K == null || Holds(keep, slot) || !_retainedSlots.ContainsKey(key)) continue;
                        releasedBytes += ReleasedBytes(slot);
                        _retainedSlots.Remove(key);
                        DisposeSlot(slot);
                        _prefixCacheSink?.OnPayloadInvalidated(key, InvalidationReason.NativeSlotReclaimed);
                        released++;
                        free = RoomFree(use);
                    }
                    if (released > 0)
                    {
                        DeviceRoomStages[5]++;
                        Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                            $"[{Config.Architecture}] device memory short by {Mib(need - before)} MiB for {what}: released {released} retained " +
                            $"conversation{(released == 1 ? "" : "s")} ({Mib(releasedBytes)} MiB; their next turns prefill again)."));
                    }
                }

                // 5b. Still short: the drafter rings finished requests keep for their conversations' next turns (a turn whose
                // ring went drafts without its context until its rows come back), with the graphs over them, the least recently
                // kept first and only as many as needed. They go after the conversations: an 81 MB ring is little room beside a
                // conversation, and is worth a reused turn's drafts (on a 32 GB RTX PRO 4500 at 131K context, rings given back
                // ahead of the conversations - every idle one at each new long prompt, or the few that covered a small
                // shortfall - left the next reused turn of a conversation the prefix cache still kept drafting without its own:
                // 53-58% acceptance against 98%). Only where conversations may go (mayEvict): a check that releases none (a
                // slot's roomier target, SlotTarget) keeps them too, and so does one whose room no release reaches (stage 5).
                if (free < need && mayEvict && reachable)
                    free = ReleaseRingsForRoom(need - free, free, use);

                // 6. The cached graphs and every recording (a prompt step only).
                if (free < need && use == RoomUse.PromptStep)
                {
                    ClearGraphCache();
                    DeviceRoomStages[6]++;
                    free = RoomFree(use);
                }

                room = free;
                if (free < need) return false;
                // 1. The allocation's room at the driver: the free bytes counted the cached large blocks (the last reading's).
                if (DeviceRoomForTests == null && _allocator is TensorSharp.Cuda.CudaAllocator cuda
                    && cuda.TrimForAllocation(bytes, blockBytes, _deviceReading.Free - cuda.ReclaimableBytes) > 0)
                {
                    DeviceRoomStages[1]++;
                    NoteDeviceMemoryChanged();
                }
                return true;
            }
            finally
            {
                _slotMutationDepth--;
            }
        }

        private static long Mib(long bytes) => Math.Max(0, bytes) >> 20;

        /// <summary>
        /// Diagnostic (TS_CUDA_LOG_VRAM=1): what this model holds on its device, by kind - the running requests' slots, the
        /// conversations the prefix cache keeps (a shared checkpoint's states apart from whole slots), pooled and spare slots,
        /// spare checkpoint states, parked recordings, drafter rings - beside the allocator's cached blocks and the device
        /// reading (issue #383: account for what the shared runtime holds that the direct engine did not).
        /// </summary>
        private void LogDeviceHoldings(string label)
        {
            if (_allocator is not TensorSharp.Cuda.CudaAllocator cuda || !cuda.LogsVram) return;
            try
            {
                var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
                string Group(IEnumerable<Slot> slots, out long total)
                {
                    total = 0;
                    var parts = new List<string>();
                    int states = 0;
                    long stateBytes = 0;
                    foreach (Slot slot in slots)
                    {
                        if (slot == null || (slot.K == null && slot.Recurrent == null)) continue;
                        if (slot.SharesRows || slot.K == null)
                        {
                            if (slot.Recurrent != null && seen.Add(slot.Recurrent)) { states++; stateBytes += RecurrentStateBytes(slot); }
                            continue;
                        }
                        if (!seen.Add(slot.K)) continue;
                        long bytes = SlotStorageBytes(slot);
                        total += bytes;
                        parts.Add(string.Create(CultureInfo.InvariantCulture, $"{slot.Capacity}c/{slot.Length}r {Mib(bytes)}"));
                    }
                    total += stateBytes;
                    string ckpt = states > 0 ? string.Create(CultureInfo.InvariantCulture, $" +{states} ckpt states {Mib(stateBytes)}") : "";
                    return string.Create(CultureInfo.InvariantCulture, $"{parts.Count} [{string.Join(", ", parts)}]{ckpt} = {Mib(total)} MiB");
                }
                Slot primary = _activeKey == null ? SnapshotActiveFields() : _primary;
                string running = Group((_slots?.Values ?? Enumerable.Empty<Slot>()).Append(_activeKey != null ? SnapshotActiveFields() : null), out long runningBytes);
                string retained = Group(_retainedSlots?.Values ?? Enumerable.Empty<Slot>(), out long retainedBytes);
                string pooled = Group(_slotPool ?? Enumerable.Empty<Slot>(), out long pooledBytes);
                string prim = Group(new[] { primary }, out long primaryBytes);
                long spareStates = 0;
                if (_spareCheckpointStates != null)
                    foreach (RecurrentState[] layer in _spareCheckpointStates)
                        if (layer != null)
                            foreach (RecurrentState state in layer)
                                if (state != null) spareStates += state.StateBytes;
                var (rings, ringBytes) = DFlashRingHoldings;
                TensorSharp.Cuda.CudaAllocatorStats stats = cuda.GetStats();
                long held = runningBytes + retainedBytes + pooledBytes + primaryBytes + spareStates + ringBytes;
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"[vram-hold] {Config.Architecture} {label}: running {running}; retained {retained}; pooled {pooled}; primary {prim}; " +
                    $"spare ckpt states {Mib(spareStates)} MiB; parked recordings {_parkedRecordings.Count}; rings {rings} = {Mib(ringBytes)} MiB; " +
                    $"model holds {Mib(held)} MiB; recordings own {Mib(cuda.RecordingBytes)} MiB; pool live {Mib(cuda.LiveBytes)} MiB, " +
                    $"cached large {Mib(stats.LargeCachedBytes)} ({cuda.DescribeLargeCache()}) small {Mib(stats.CachedBytes - stats.LargeCachedBytes)} MiB; " +
                    $"{cuda.MemoryView.Describe()}"));
            }
            catch (Exception)
            {
                // Diagnostics must never break inference.
            }
        }

        /// <summary>TS_GGML_LOG_VRAM=1 or 2: <see cref="LogGgmlDeviceHoldings"/> reports.</summary>
        private static readonly bool GgmlVramLog = Environment.GetEnvironmentVariable("TS_GGML_LOG_VRAM") is "1" or "2";

        /// <summary>
        /// Diagnostic (TS_GGML_LOG_VRAM=1): what holds one GGML device's memory beside the weights, by kind - the running,
        /// retained and pooled slots (their verify buffers apart), the graphs kept for replay (each keeps its own compute
        /// arena), the shared arenas (a prompt step's, the per-op buffer, the MoE streaming graphs', the graph slots' kept
        /// ones) - beside the device reading.
        /// </summary>
        private void LogGgmlDeviceHoldings(string label)
        {
            if (!GgmlVramLog || !IsGgmlBackend) return;
            try
            {
                var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
                string Group(IEnumerable<Slot> slots)
                {
                    long bytes = 0, spec = 0, onDevice = 0;
                    int count = 0;
                    foreach (Slot slot in slots)
                    {
                        if (slot?.K == null || !seen.Add(slot.K)) continue;
                        count++;
                        bytes += SlotStorageBytes(slot);
                        onDevice += DeviceCopyBytes(slot);
                        if (slot.Recurrent != null)
                            foreach (RecurrentState[] layer in slot.Recurrent)
                                if (layer != null)
                                    foreach (RecurrentState state in layer)
                                        if (state != null) spec += state.SpecBufferBytes;
                    }
                    return string.Create(CultureInfo.InvariantCulture, $"{count} = {Mib(bytes)} MiB (on the device {Mib(onDevice)}, verify buffers {Mib(spec)})");
                }
                long graphBytes = 0;
                foreach (CachedGraph entry in _graphCache.Values) graphBytes += entry.ComputeBytes;
                var arenas = TensorSharp.GGML.GgmlBasicOps.SharedArenaBytes();
                string device = DeviceMemoryProbe() is { } m
                    ? string.Create(CultureInfo.InvariantCulture, $"{Mib(m.Free)} MiB free of {Mib(m.Total)}") : "unread";
                Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"[vram-hold] {Config.Architecture} {label}: running {Group(_slots?.Values ?? Enumerable.Empty<Slot>())}; " +
                    $"retained {Group(_retainedSlots?.Values ?? Enumerable.Empty<Slot>())}; pooled {Group(_slotPool ?? Enumerable.Empty<Slot>())}; " +
                    $"primary {Group(new[] { _activeKey == null ? SnapshotActiveFields() : _primary })}; " +
                    $"graphs {_graphCache.Count} = {Mib(graphBytes)} MiB (built {GraphBuilds}, cache drops {GraphCacheClears}); prompt arena {Mib(arenas.Prompt)} MiB, per-op {Mib(arenas.PerOp)}, " +
                    $"moe stream {Mib(arenas.MoeStream)}, kept {Mib(arenas.Kept)}; device {device}"));
            }
            catch (Exception)
            {
                // Diagnostics must never break inference.
            }
        }

        /// <summary>Gives back idle drafter rings for <paramref name="shortBy"/> bytes of room (ModelBase.ReleaseIdleDFlashRings,
        /// counted as stage 4) and returns the free bytes after them.</summary>
        private long ReleaseRingsForRoom(long shortBy, long free, RoomUse use)
        {
            long ringBytes = ReleaseIdleDFlashRings(shortBy);
            if (ringBytes <= 0) return free;
            DeviceRoomStages[4]++;
            NoteDeviceMemoryChanged();
            return Math.Max(RoomFree(use), free + ringBytes);
        }

        /// <summary>
        /// A drafter ring made to keep a finished request's context beside the kept ones: only on a device this model manages,
        /// which gives kept rings back when it runs short (<see cref="EnsureDeviceRoom"/>, after the conversations), and only
        /// within the room a slot would leave (its headroom and a prompt step's or recordings' room). Anywhere else nothing
        /// gives a ring back (not the prefix cache's eviction, not a slot's admission on ggml_cuda or Metal), so a request takes
        /// the context kept the longest ago instead: made beside them, every distinct conversation had kept a ring of its own,
        /// up to the pool's nine (85 MB each for Qwen3.8-27B's DFlash2), for the life of the process.
        /// </summary>
        private protected override bool RoomForDFlashRing(long bytes)
        {
            if (!DeviceRoomManaged) return false;
            var (free, total) = DeviceMemory();
            return total <= 0 || free >= RoomNeed(bytes, total, RoomUse.Slot);
        }

        /// <summary>The conversations and checkpoints the prefix cache keeps: a drafter ring is made for no more kept contexts
        /// than these (ModelBase.KeptContextsWorthARing).</summary>
        private protected override int KeptContextsWorthARing => _retainedSlots?.Count ?? 0;

        /// <summary>Calls whose room releasing every finished conversation and kept drafter ring could not have made, which
        /// then released none (tests).</summary>
        internal int DeviceRoomReleasesSkipped { get; private set; }

        /// <summary>Tests: the bytes releasing a retained payload frees, by its key, where the device is a stand-in
        /// (<see cref="DeviceRoomForTests"/>); without it a stand-in's releases are taken to reach any need.</summary>
        internal Func<string, long> RetainedPayloadBytesForTests { get; set; }

        /// <summary>Whether releasing every finished conversation outside <paramref name="keep"/>, then <paramref name="ringBytes"/>
        /// of kept drafter rings, frees <paramref name="shortBy"/> bytes: a conversation's caches and states, a shared
        /// checkpoint's states (the rows it shares go with their holder).</summary>
        private bool ReleasesCanReach(long shortBy, ReadOnlySpan<Slot> keep, long ringBytes)
        {
            if (DeviceRoomForTests != null && RetainedPayloadBytesForTests == null) return true;
            long bytes = ringBytes;
            // No conversation retained yet (no prefix cache, or none finished): only the rings.
            if (_retainedSlots != null)
                foreach (var (key, slot) in _retainedSlots)
                    if (slot.K != null && !Holds(keep, slot))
                        bytes += RetainedPayloadBytesForTests?.Invoke(key)
                            ?? (slot.SharesRows ? RecurrentStateBytes(slot) : SlotStorageBytes(slot));
            return bytes >= shortBy;
        }

        /// <summary>Whether <paramref name="keep"/> holds <paramref name="slot"/> or a slot over its caches.</summary>
        private static bool Holds(ReadOnlySpan<Slot> keep, Slot slot)
        {
            foreach (Slot k in keep)
                if (k != null && (ReferenceEquals(k, slot) || (slot.K != null && ReferenceEquals(k.K, slot.K))))
                    return true;
            return false;
        }

        /// <summary>The slots requests run on (the bound one's newest fields among them) and <paramref name="also"/>: what
        /// making room never touches.</summary>
        private Slot[] RunningSlots(Slot also = null)
        {
            var running = new List<Slot>();
            if (_slots != null)
                foreach (Slot slot in _slots.Values)
                    if (slot?.K != null) running.Add(slot);
            if (_activeKey != null) running.Add(SnapshotActiveFields());
            if (also != null) running.Add(also);
            return running.ToArray();
        }

        /// <summary>Tests: the slots requests run on.</summary>
        internal int RunningSlotCountForTests => RunningSlots().Length;

        /// <summary>A slot's caches' and states' device bytes.</summary>
        private long SlotStorageBytes(Slot slot)
        {
            long bytes = RecurrentStateBytes(slot);
            foreach (Tensor t in AllCacheTensors(slot.K)) bytes += t.Storage.ByteLength;
            foreach (Tensor t in AllCacheTensors(slot.V)) bytes += t.Storage.ByteLength;
            return bytes;
        }

        /// <summary>The verify buffers the retained slots outside <paramref name="keep"/> kept (<see cref="Retained"/>): what stage 4
        /// of <see cref="EnsureDeviceRoom"/> can free.</summary>
        private long WindowBufferBytes(ReadOnlySpan<Slot> keep)
        {
            if (_retainedSlots is not { Count: > 0 }) return 0;
            long bytes = 0;
            foreach (Slot slot in _retainedSlots.Values)
                if (slot.K != null && slot.Recurrent != null && !Holds(keep, slot))
                    foreach (RecurrentState[] layer in slot.Recurrent)
                        if (layer != null)
                            foreach (RecurrentState state in layer)
                                if (state != null) bytes += state.SpecBufferBytes;
            return bytes;
        }

        /// <summary>Parked recordings that bind none of <paramref name="keep"/>'s caches or states go (their pool blocks back to
        /// the allocator); how many.</summary>
        private int DisposeParkedRecordingsNotBinding(ReadOnlySpan<Slot> keep)
        {
            if (_parkedRecordings.Count == 0) return 0;
            var kept = new HashSet<object>(ReferenceEqualityComparer.Instance);
            foreach (Slot slot in keep)
            {
                if (slot == null) continue;
                object[] bound = BoundStorages(new[] { slot });
                for (int i = 0; i < bound.Length; i += 2) kept.Add(bound[i]);
            }
            var drop = new List<(ulong, ulong)>();
            foreach (var (signature, parked) in _parkedRecordings)
            {
                bool binds = false;
                for (int i = 0; i < parked.Bound.Length && !binds; i += 2) binds = kept.Contains(parked.Bound[i]);
                if (!binds) drop.Add(signature);
            }
            foreach (var signature in drop) DisposeParked(signature);
            return drop.Count;
        }

        /// <summary>A slot's bytes at <paramref name="capacity"/> cells with its margin (<see cref="SlotDeviceBytes"/>); before
        /// any slot was measured, the primary cache's per-cell and state bytes stand for a slot's.</summary>
        private long SlotBytesEstimate(int capacity)
        {
            if (_slotStateBytes >= 0) return SlotDeviceBytes(capacity);
            Slot primary = _activeKey == null ? SnapshotActiveFields() : _primary;
            if (primary?.K == null || primary.Capacity <= 0) return 0;
            long cache = 0;
            foreach (Tensor t in AllCacheTensors(primary.K)) cache += t.Storage.ByteLength;
            foreach (Tensor t in AllCacheTensors(primary.V)) cache += t.Storage.ByteLength;
            return cache / primary.Capacity * capacity + RecurrentStateBytes(primary) + SlotExtraBytes;
        }

        /// <summary>The caches' bytes per cell (the primary's before any slot was measured).</summary>
        private long CacheBytesPerCell()
        {
            if (_slotBytesPerToken >= 0) return _slotBytesPerToken;
            Slot primary = _activeKey == null ? SnapshotActiveFields() : _primary;
            if (primary?.K == null || primary.Capacity <= 0) return 0;
            long cache = 0;
            foreach (Tensor t in AllCacheTensors(primary.K)) cache += t.Storage.ByteLength;
            foreach (Tensor t in AllCacheTensors(primary.V)) cache += t.Storage.ByteLength;
            return cache / primary.Capacity;
        }

        /// <summary>The pool block one attention layer's K cache of <paramref name="capacity"/> cells takes (0 where unknown):
        /// a slot's caches are made of tensors of about this size, and cached blocks of it serve them.</summary>
        private long CacheBlockBytes(int capacity)
        {
            if (_allocator is not TensorSharp.Cuda.CudaAllocator cuda) return 0;
            Tensor[][] k = _activeKey == null ? _cacheK : _primary?.K;
            int cells = _activeKey == null ? _cacheCapacity : _primary?.Capacity ?? 0;
            if (k == null || cells <= 0) return 0;
            foreach (Tensor t in AllCacheTensors(k))
                return cuda.AllocationBlockBytes(t.Storage.ByteLength / cells * capacity);
            return 0;
        }

        // ---------------------------------------------------------------- slots made with room

        /// <summary>
        /// A new request's slot on a device this model manages, made only where it fits: a pooled slot that holds the request,
        /// else room for a fresh one beside the headroom and a prompt's step or its recordings, made from pooled slots, parked
        /// recordings and retained slots' window buffers; short of that, the oldest retained slot that holds the request runs it
        /// (<see cref="ReclaimRetainedSlot"/>: nothing is allocated; the recordings its request parked there went with the
        /// parked recordings making room gave up), then finished conversations are released for a fresh one. Room made is room
        /// had: no reading of the device second-guesses it. A request that still finds no room waits beside running ones
        /// (<see cref="SequenceSlotUnavailableException"/>); alone, it runs where its slot fits beside the headroom and the
        /// narrowest prompt step, and is refused with the numbers where it does not, before any of its prompt runs (it had
        /// failed part way with CUDA error 2).
        /// </summary>
        /// <param name="required">The cells the request's first step needs (its prompt, its first token and the verify window);
        /// where slots are sized to the device's room (<see cref="SizesSlotsToRoom"/>) the slot is <see cref="SlotTarget"/>'s:
        /// the class of the reservation with headroom where memory allows, else the largest that fits, and only for the required
        /// cells are finished conversations released (alone, the room the released ones leave past them is then taken, up to the
        /// class, so the conversation's next turn does not grow the slot in its prompt step; beside running requests it stays
        /// free for the next request's slot).</param>
        private Slot NewSlotWithRoom(string requestId, int reserve, int required)
        {
            int capacity = NewSlotCapacity(reserve);
            if (_slotPool?.Exists(p => p.Capacity >= capacity) == true)
                return ReclaimRetainedSlot(reserve) ?? NewSlot(reserve);
            Slot[] keep = RunningSlots();
            if (SizesSlotsToRoom)
            {
                int least = NewSlotCapacity(required);
                int roomy = RoomySlotTarget(least, reserve, keep, "a new request's slot", 0);
                if (roomy > 0) return Logged(FreshSlot(Math.Max(roomy, least)));
                if (_slotPool?.Exists(p => p.Capacity >= least) == true) return Logged(NewSlot(least));
                if (ReclaimRetainedSlot(least, roomShort: true) is { } taken) return Logged(taken);
                // The room the released conversations leave past the required cells is taken only alone. Beside running requests
                // the requests that come next are other conversations' turns, which then released the retained conversations to
                // make their own slots: three 47K conversations at once (Qwen3.8-27B on an RTX PRO 4500, 1-token first turns)
                // kept 57,344-cell slots for 47,039 reserved instead of 47,104, the second turn's new slots released the
                // conversations whose turns came next, and no second or third turn reused its prompt (one of each had), the
                // three turns 123 s against 98 s.
                int tight = TightSlotTarget(least, reserve, keep, "a new request's slot", 0, takeRoom: keep.Length == 0);
                if (tight > 0) return Logged(FreshSlot(Math.Max(tight, least)));
                capacity = least;

                Slot Logged(Slot slot)
                {
                    (_allocator as TensorSharp.Cuda.CudaAllocator)?.LogDeviceRoom(string.Create(CultureInfo.InvariantCulture,
                        $"{Config.Architecture} {requestId}'s slot: {slot.Capacity:N0} cells (reserved {reserve:N0}, required {required:N0})"));
                    LogDeviceHoldings($"{requestId}'s new slot");
                    return slot;
                }
            }
            long bytes = SlotBytesEstimate(capacity), block = CacheBlockBytes(capacity);
            // Room made is room had: a retained slot is taken over only where none could be made (ReclaimRetainedSlot's own
            // check reads the device, which leaves out the window buffers stage 4 freed, and took the oldest conversation over
            // for nothing where they had made the room).
            if (EnsureDeviceRoom(bytes, keep, RoomUse.Slot, mayEvict: false, "a new request's slot", block))
                return NewSlot(reserve);
            if (ReclaimRetainedSlot(reserve, roomShort: true) is { } reclaimed)
                return reclaimed;
            if (EnsureDeviceRoom(bytes, keep, RoomUse.Slot, mayEvict: true, "a new request's slot", block))
                return NewSlot(reserve);
            if (keep.Length > 0)
            {
                // Waits with every finished conversation kept: releasing them did not reach the room (EnsureDeviceRoom).
                SlotWaits++;
                var (free, total) = DeviceMemory(fresh: true);
                throw new SequenceSlotUnavailableException(string.Create(CultureInfo.InvariantCulture,
                    $"{Config.Architecture}: no device memory for another request's slot ({capacity:N0} cells, {Mib(bytes)} MiB, " +
                    $"{Mib(RoomNeed(bytes, total, RoomUse.Slot) - free)} MiB short beside the headroom and a prompt step's or recordings' room); " +
                    $"{requestId} waits for one of the {keep.Length} running requests to finish."));
            }
            // Alone: the slot's floor (beside the headroom and the narrowest prompt step), finished conversations released, the
            // oldest first, only as far as it needs.
            if (EnsureDeviceRoom(bytes, keep, RoomUse.SlotFloor, mayEvict: true, "a new request's slot", block))
                return SizesSlotsToRoom ? FreshSlot(capacity) : NewSlot(reserve);
            SlotRefusals++;
            throw SlotRefusal(requestId, capacity, bytes);
        }

        /// <summary>The cells of a new request's slot for a reservation of <paramref name="reserve"/> tokens.</summary>
        private int NewSlotCapacity(int reserve)
            => AlignedSlotCapacity(Math.Max(Math.Max(1, reserve), Math.Min(FreshSlotTokens, Math.Max(1, _maxContextLength))));

        /// <summary>Tests: the free bytes a new request's slot for <paramref name="reserve"/> tokens wants (<see cref="RoomNeed"/>),
        /// against the device's total as the model reads it.</summary>
        internal long NewSlotRoomNeedForTests(int reserve)
            => RoomNeed(SlotBytesEstimate(NewSlotCapacity(reserve)), DeviceMemory(fresh: true).Total, RoomUse.Slot);

        /// <summary>Tests: the bytes of a lone prompt's widest step on direct CUDA (its rows' activations and scratch).</summary>
        internal long PromptStepBytesForTests => PromptStepBytes;

        /// <summary>The refusal of a request whose slot does not fit the device alone, with the numbers.</summary>
        private SequenceRoomExhaustedException SlotRefusal(string requestId, int capacity, long bytes)
        {
            var (free, total) = DeviceMemory(fresh: true);
            long kv = CacheBytesPerCell() * capacity, states = Math.Max(0, bytes - kv - SlotExtraBytes);
            long headroom = DeviceHeadroom(total), room = Math.Max(0, free - headroom - NarrowestPromptStepBytes);
            return new SequenceRoomExhaustedException(string.Create(CultureInfo.InvariantCulture,
                $"{Config.Architecture}: {requestId} needs a slot of {capacity:N0} cells (its prompt, its generation budget and the " +
                $"verify window): {kv / 1e9:F2} GB of K/V and {states / 1e9:F2} GB of states, and the device holds {room / 1e9:F2} GB " +
                $"beside the weights, its {headroom / 1e9:F2} GB headroom and a prompt step, even with every finished conversation " +
                $"released. A shorter prompt or a smaller max_tokens fits; the request was refused before any of it ran."), bytes, room);
        }

        /// <summary>
        /// Room for <paramref name="slot"/>'s caches grown to <paramref name="capacity"/> cells (the old ones live until their rows
        /// are copied), finished conversations released for it where needed. A growth that still does not fit beside the
        /// headroom and the narrowest prompt step fails with what holds the device instead of running out of memory part way.
        /// </summary>
        private void EnsureRoomToGrow(Slot slot, int capacity)
        {
            long bytes = CacheBytesPerCell() * capacity;
            Slot[] keep = RunningSlots(slot);
            if (EnsureDeviceRoom(bytes, keep, RoomUse.Slot, mayEvict: true, "a slot's growth", CacheBlockBytes(capacity))
                || EnsureDeviceRoom(bytes, keep, RoomUse.SlotFloor, mayEvict: true, "a slot's growth", CacheBlockBytes(capacity)))
                return;
            throw GrowthExhausted(slot, capacity, keep, bytes);
        }

        /// <summary>A running request's growth that found no room even with every finished conversation released: what holds
        /// the device. <paramref name="bytes"/>: what the growth needs (default: the added cells and one tensor, as a slot
        /// grown a tensor at a time does, <see cref="GrowSlotRolling"/>).</summary>
        private SlotGrowthExhaustedException GrowthExhausted(Slot slot, int capacity, Slot[] keep, long bytes = -1)
        {
            if (bytes < 0) bytes = SlotTargetBytes(capacity, slot.Capacity);
            long held = 0;
            var seen = new HashSet<Tensor[][]>(ReferenceEqualityComparer.Instance);
            foreach (Slot running in keep)
                if (running?.K != null && seen.Add(running.K)) held += SlotStorageBytes(running);
            var (free, total) = DeviceMemory(fresh: true);
            return new SlotGrowthExhaustedException(string.Create(CultureInfo.InvariantCulture,
                $"{Config.Architecture}: device memory exhausted by running requests: {seen.Count} slots hold {held / 1e9:F2} GB, and " +
                $"growing a slot from {slot.Capacity:N0} to {capacity:N0} cells needs {bytes / 1e9:F2} GB beside the " +
                $"{DeviceHeadroom(total) / 1e9:F2} GB headroom and a prompt step, where {Math.Max(0, free) / 1e9:F2} GB are free."), bytes, free);
        }

        /// <summary>
        /// Room for a copy of <paramref name="source"/> sized for <paramref name="capacityTokens"/> (<see cref="CopySlot"/>): a
        /// pooled slot that holds it, or a fresh one's room made as for a new slot (conversations released only with
        /// <paramref name="mayEvict"/>; never the source). A <paramref name="needed"/> copy (a request adopts it) is made wherever
        /// it fits beside the headroom and the narrowest prompt step; an optional one (a checkpoint) only with
        /// the whole room.
        /// </summary>
        private bool RoomForSlotCopy(Slot source, int capacityTokens, bool mayEvict, bool needed, string what)
            => RoomForSlotCopy(source, capacityTokens, mayEvict, needed, what, out _);

        /// <summary>Room for a copy as above, and the cells to make it with (<see cref="CopySlot"/>): where slots are sized to the
        /// device's room (<see cref="SizesSlotsToRoom"/>) a <paramref name="needed"/> copy - a request runs on it - is
        /// <see cref="SlotTarget"/>'s, with headroom where memory allows; a checkpoint stays as long as its rows (nothing runs on it
        /// yet, and the request it was taken from runs beside it).</summary>
        private bool RoomForSlotCopy(Slot source, int capacityTokens, bool mayEvict, bool needed, string what, out int copyCapacity)
        {
            copyCapacity = capacityTokens;
            if (!DeviceRoomManaged) return RoomForUnmanagedSlotCopy(source, capacityTokens, mayEvict, needed);
            int capacity = AlignedSlotCapacity(Math.Max(FreshSlotTokens, capacityTokens));
            if (_slotPool?.Exists(p => p.Capacity >= capacity) == true) return true;
            long bytes = SlotBytesEstimate(capacity);
            if (SizesSlotsToRoom && needed)
            {
                int target = SlotTarget(capacity, capacity, RunningSlots(source), what, mayEvict: mayEvict);
                if (target > 0)
                {
                    copyCapacity = target;
                    return true;
                }
                return EnsureDeviceRoom(bytes, RunningSlots(source), RoomUse.SlotFloor, mayEvict, what, CacheBlockBytes(capacity));
            }
            return EnsureDeviceRoom(bytes, RunningSlots(source), RoomUse.Slot, mayEvict, what, CacheBlockBytes(capacity))
                || (needed && EnsureDeviceRoom(bytes, RunningSlots(source), RoomUse.SlotFloor, mayEvict, what, CacheBlockBytes(capacity)));
        }

        /// <summary>
        /// <see cref="RoomForSlotCopy(Slot, int, bool, bool, string, out int)"/> on one device whose memory admits slots but
        /// which this model does not manage (<see cref="AdmitsSlotsByDeviceMemory"/>: ggml_cuda, Metal). An optional copy (a
        /// prompt-end checkpoint) is made only where the device has its bytes beside the headroom; a needed one is made as before.
        /// Unchecked, the copy was made on a full device, or allocated and zero-filled on the host before its device copies were
        /// refused: a 157K-token prompt of Qwen4-35B-A3B beside two earlier conversations spent 3-7 s between its first and
        /// second token on the copy, and 4-22 s on one it then declined.
        /// <para>Where a slot gives memory back only by going (Metal), finished conversations are released for the copy, the oldest
        /// first. Where device copies are mirrors of host tensors they are moved to the host for it instead
        /// (<see cref="GiveBackIdleDeviceMemory"/>: what belongs to no conversation first, a conversation released only where the
        /// host has no room for its rows), and only where what they hold on the device covers what lacks. Released, on a full device
        /// every prompt's checkpoint took the state of the next conversation in line: after one 90K-token prompt of Gemma 4 26B-A4B
        /// on a 24 GB card, the next turns of the three 40K-token conversations before it all prefilled again, 11 s to the first
        /// token where their states answer in 0.3 s.</para>
        /// </summary>
        private bool RoomForUnmanagedSlotCopy(Slot source, int capacityTokens, bool mayEvict, bool needed)
        {
            // A needed copy's room is made from idle state (MakeRoomForClone) and it is tried whatever comes of that.
            if (needed || !AdmitsSlotsByDeviceMemory || !_mesh.IsSingleDevice) return true;
            int capacity = AlignedSlotCapacity(Math.Max(FreshSlotTokens, capacityTokens));
            if (_slotPool?.Exists(p => p.Capacity >= capacity && !p.DeviceCopiesDropped) == true) return true;
            long bytes = SlotDeviceBytes(capacity);
            if (bytes <= 0) return true;
            long Short() => DeviceMemoryProbe() is { } m ? Math.Max(0, bytes + SlotHeadroom(m.Total) + GgmlReservedBytes - m.Free) : 0;
            if (Short() <= 0) return true;
            if (DropsIdleSlotMirrors)
            {
                const string what = "a prompt's checkpoint";
                long deficit = GiveBackIdleDeviceMemory(Short, ConversationLoss.None, what);
                if (deficit > 0 && mayEvict && KeptDeviceBytes() >= deficit)
                    deficit = GiveBackIdleDeviceMemory(Short, ConversationLoss.Conversations, what);
                if (deficit <= 0) return true;
            }
            else if (mayEvict && _retainedSlots != null)
            {
                foreach (var (key, slot) in _retainedSlots.OrderBy(kv => kv.Value.RetainedAt).ToList())
                {
                    if (ReferenceEquals(slot, source) || InAnyShare(slot)) continue;
                    _retainedSlots.Remove(key);
                    DisposeSlot(slot);
                    _prefixCacheSink?.OnPayloadInvalidated(key, InvalidationReason.NativeSlotReclaimed);
                    if (Short() <= 0) return true;
                }
            }
            CheckpointsDeclinedForRoom++;
            return false;
        }

        // ---------------------------------------------------------------- the allocator's reclaimer

        /// <summary>Slots are made, copied, grown or freed: the allocator's reclaimer gives up nothing meanwhile (what it would
        /// release may be what the section reads, and the section made its own room).</summary>
        private int _slotMutationDepth;

        // The thread the model's steps run on (the latest step entry's: EnsureSequenceSlot, TryForwardSlots): the only one the
        // reclaimer acts on. Not the first one's: a host warms the kernels on its loading thread (WarmPooledSlot makes a slot
        // there), and the engine's own worker runs every later step, where a reclaimer bound to the loader never acted.
        private int _engineThread;

        /// <summary>The calling thread runs the model's steps from here on (<see cref="ReclaimForAllocator"/> acts only there).</summary>
        private void NoteEngineThread() => _engineThread = Environment.CurrentManagedThreadId;

        private bool _reclaiming;
        private DeviceRoomReclaimer _reclaimer;

        // Slots the reclaimer freed: their steps and recordings are forgotten at the model's next entry.
        private List<(Tensor[][] K, RecurrentState[][] Recurrent, object[] Bound)> _deferredForgets;

        /// <summary>Tests stand in for whether a CUDA graph is being captured on the allocator.</summary>
        internal Func<bool> GraphCaptureForTests { get; set; }

        /// <summary>Tests: the reclaimer's view while slots are being changed.</summary>
        internal IDisposable MutatingSlotsForTests()
        {
            _slotMutationDepth++;
            return new SlotChangeScope(() => _slotMutationDepth--);
        }

        private sealed class SlotChangeScope : IDisposable
        {
            private Action _end;
            internal SlotChangeScope(Action end) => _end = end;
            public void Dispose()
            {
                _end?.Invoke();
                _end = null;
            }
        }

        /// <summary>What the CUDA allocator asks before its last resort (a full GC and a drain of every cached block) when an
        /// allocation no site sized finds the device full: step activations, recordings, verify buffers, drafter rings.</summary>
        private sealed class DeviceRoomReclaimer : TensorSharp.Cuda.IDeviceMemoryReclaimer
        {
            private readonly StandardDecoderModel _model;
            internal DeviceRoomReclaimer(StandardDecoderModel model) => _model = model;
            public long Reclaim(long bytes) => _model.ReclaimForAllocator(bytes);
        }

        /// <summary>Register the model's reclaimer with its CUDA allocator (once attached to a prefix cache, which keeps the
        /// conversations it releases).</summary>
        private void RegisterDeviceRoomReclaimer()
        {
            if (DeviceRoomForTests != null || !DeviceRoomManaged || _allocator is not TensorSharp.Cuda.CudaAllocator cuda) return;
            _reclaimer ??= new DeviceRoomReclaimer(this);
            cuda.RegisterReclaimer(_reclaimer);
        }

        private void UnregisterDeviceRoomReclaimer()
        {
            if (_reclaimer != null && _allocator is TensorSharp.Cuda.CudaAllocator cuda) cuda.UnregisterReclaimer(_reclaimer);
        }

        private bool GraphCapturing() => GraphCaptureForTests?.Invoke()
            ?? (_allocator is TensorSharp.Cuda.CudaAllocator cuda && cuda.CapturesGraph);

        /// <summary>
        /// The allocator's rung 3: release towards <paramref name="bytes"/> what no running request uses - pooled slots, the
        /// largest first, the window buffers retained slots keep, then the conversations the prefix cache keeps, the oldest first
        /// (each reported to it as reclaimed) -
        /// and return the bytes released. Only on the engine's thread, never while a graph is captured, never re-entered and
        /// never while slots are being changed (0 then): the slots' caches go at once, the steps and recordings that bind them
        /// at the model's next entry (<see cref="ForgetDeferredGraphs"/>), since an allocation may run inside a step that walks
        /// them.
        /// </summary>
        internal long ReclaimForAllocator(long bytes)
        {
            if (bytes <= 0 || _engineThread == 0 || Environment.CurrentManagedThreadId != _engineThread || !ReleasesSlotsNow) return 0;
            return ReleaseIdleSlots(bytes);
        }

        private bool ReleasesSlotsNow => !_reclaiming && _slotMutationDepth == 0 && !GraphCapturing();

        /// <summary><see cref="ReclaimForAllocator"/>'s release, from the engine's thread inside a step or from any thread between two
        /// (a media preparation, which holds the compute lock). The conversations <paramref name="keeps"/> names stay.</summary>
        private long ReleaseIdleSlots(long bytes, Func<string, bool> keeps = null)
        {
            _reclaiming = true;
            try
            {
                Slot[] keep = RunningSlots();
                long released = 0;
                bool pooled = false;
                while (released < bytes && _slotPool is { Count: > 0 })
                {
                    Slot largest = _slotPool[0];
                    foreach (Slot slot in _slotPool)
                        if (slot.Capacity > largest.Capacity) largest = slot;
                    _slotPool.Remove(largest);
                    released += DisposeSlotLater(largest);
                    pooled = true;
                }
                if (released < bytes)
                {
                    long spare = DisposeSpareCheckpointStates();
                    released += spare;
                    pooled |= spare > 0;
                }
                if (pooled) DeviceRoomStages[2]++;
                // The window buffers retained slots keep, where they cover what is asked: no step binds them (a retained slot's
                // kept steps went when it was retained), and a parked recording over them is adopted only by their identity, which
                // no new buffer has, or moved with every state pointer patched (TakeRelocated).
                if (released < bytes && WindowBufferBytes(keep) >= bytes - released)
                {
                    long buffers = 0;
                    foreach (Slot slot in _retainedSlots.Values.OrderBy(s => s.RetainedAt).ToList())
                    {
                        if (released + buffers >= bytes) break;
                        if (slot.K != null && !Holds(keep, slot)) buffers += ReleaseWindowBuffers(slot);
                    }
                    if (buffers > 0)
                    {
                        released += buffers;
                        DeviceRoomStages[4]++;
                        NoteDeviceMemoryChanged();
                    }
                }
                int conversations = 0;
                long conversationBytes = 0;
                if (released < bytes && _retainedSlots is { Count: > 0 })
                {
                    foreach (var (key, slot) in _retainedSlots.OrderBy(kv => kv.Value.RetainedAt).ToList())
                    {
                        if (released >= bytes) break;
                        // A slot whose rows checkpoints share is left (its release would free its states only; its
                        // checkpoints, older, go first and leave it whole).
                        if (slot.K == null || Holds(keep, slot) || HasDependents(slot) || keeps?.Invoke(key) == true) continue;
                        _retainedSlots.Remove(key);
                        long b = DisposeSlotLater(slot);
                        released += b;
                        conversationBytes += b;
                        conversations++;
                        _prefixCacheSink?.OnPayloadInvalidated(key, InvalidationReason.NativeSlotReclaimed);
                    }
                }
                if (conversations > 0)
                {
                    DeviceRoomStages[5]++;
                    Console.Error.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"[{Config.Architecture}] device memory ran out for a {Mib(bytes)} MiB allocation: released {conversations} retained " +
                        $"conversation{(conversations == 1 ? "" : "s")} ({Mib(conversationBytes)} MiB; their next turns prefill again)."));
                }
                return released;
            }
            finally
            {
                _reclaiming = false;
            }
        }

        /// <summary><see cref="DisposeSlot"/> for the reclaimer: the caches and states go now, the steps and recordings that
        /// bind them at the model's next entry. The bytes freed.</summary>
        private long DisposeSlotLater(Slot slot)
        {
            using IDisposable toDriver = ReturningToDriver();
            if (slot.SharesRows)
            {
                // A checkpoint: its states only (its rows are its holder's).
                long states = RecurrentStateBytes(slot);
                (_deferredForgets ??= new()).Add((null, slot.Recurrent, BoundStorages(new[] { new Slot { Recurrent = slot.Recurrent } })));
                Unregister(slot);
                DisposeStates(slot.Recurrent);
                slot.Recurrent = null;
                slot.DraftCarry?.Dispose();
                slot.DraftCarry = null;
                slot.K = slot.V = null;
                NoteDeviceMemoryChanged();
                return states;
            }
            long bytes = SlotStorageBytes(slot);
            (_deferredForgets ??= new()).Add((slot.K, slot.Recurrent, BoundStorages(new[] { slot })));
            _idleSpareRefused = false;
            foreach (Tensor t in AllCacheTensors(slot.K)) { InvalidateTensorDeviceCache(t); t.Dispose(); }
            foreach (Tensor t in AllCacheTensors(slot.V)) { InvalidateTensorDeviceCache(t); t.Dispose(); }
            slot.K = slot.V = null;
            DisposeStates(slot.Recurrent);
            slot.Recurrent = null;
            slot.DraftCarry?.Dispose();
            slot.DraftCarry = null;
            NoteDeviceMemoryChanged();
            return bytes;
        }

        /// <summary>The steps and recordings over slots the reclaimer freed go (<see cref="ForgetGraphsOf"/>), at an entry where
        /// nothing walks them.</summary>
        private void ForgetDeferredGraphs()
        {
            if (_deferredForgets is not { Count: > 0 } due) return;
            _deferredForgets = null;
            if (!GraphsKeyedByIdentity)
            {
                ClearGraphCache();
                return;
            }
            foreach (var (k, recurrent, bound) in due)
            {
                DropReplaysOf(k, recurrent, park: false);
                DisposeParkedBinding(bound);
            }
            ForgetProgramsKeyedOtherwise();
        }
    }

    /// <summary>A running request's slot found no device room to grow, even with every finished conversation released
    /// (<see cref="StandardDecoderModel"/>'s GrowthExhausted): beside other requests' slots the request then waits
    /// (<see cref="TensorSharp.Runtime.Scheduling.SequenceSlotUnavailableException"/>) rather than failing.</summary>
    public sealed class SlotGrowthExhaustedException : TensorSharp.Runtime.Scheduling.SequenceRoomExhaustedException
    {
        public SlotGrowthExhaustedException(string message) : base(message) { }

        public SlotGrowthExhaustedException(string message, long neededBytes, long freeBytes, Exception inner = null)
            : base(message, neededBytes, freeBytes, inner) { }
    }
}
