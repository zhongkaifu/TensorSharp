// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;

using TensorSharp.GGML;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Models
{
    /// <summary>
    /// The radix prefix cache contract, once for every family on the runtime: host-slab pages where
    /// snapshots restore across sequences, the resident primary cache, and each finished request's
    /// slot donated to the turn that continues it (zero copy). A stack with recurrent layers is
    /// class R: its pages do not carry the running state and it cannot rewind, so only a whole
    /// donated slot (which carries the state) continues a conversation; a shared prefix is
    /// otherwise re-prefilled rather than restored wrong. Reuse across an image span stays off
    /// pending image-turn exactness coverage.
    /// </summary>
    public abstract partial class StandardDecoderModel : IHolderPrefixCacheModel, IPrefixCacheModelDiagnostics
    {
        private IPrefixPayloadSink _prefixCacheSink;

        public PrefixCacheCapabilities GetPrefixCacheCapabilities()
        {
            // A slot, a checkpoint and a checkpoint file keep the sequence's M-RoPE delta (Slot.RopeDelta), so a cache
            // that went through an image continues past it at the positions a re-prefill of the history uses; the
            // other families rotate at absolute positions. Either way the reuse is exact (Qwen35ImageFollowUpExactnessTests).
            // States addressed by position (StatesRewindByPosition) rewind where the model says (CanMaterialize: the rings, the
            // states' reach and a row replay's skipped spans), uncapped as an attention-only stack's.
            bool rewinds = !_anyRecurrent || StatesRewindByPosition;
            PrefixCacheCapabilities pages = !rewinds
                ? PageFamilyCapabilities(FamilyClass.R, TruncationKind.None, pagesNeedStateAtEnd: true, reuseAcrossMediaSpan: true)
                : PageFamilyCapabilities(FamilyClass.P, _anyRecurrent ? TruncationKind.ModelDecides : TruncationKind.Any, reuseAcrossMediaSpan: true);
            if (!SupportsRetainedFusedCache) return pages;
            bool copies = SupportsPrefixCheckpoints, thinksAloud = this is TensorSharp.Models.Audio.ISpokenThoughtModel { SpokenThought: not null };
            return pages with
            {
                NamespaceFingerprint = CheckpointNamespace,
                EndState = copies ? EndStateSupport.CopyAndDonate : EndStateSupport.DonateOnly,
                CanCaptureCopy = copies,
                AdoptPrimaryOnDisplacement = true,
                MinRetainTokens = 32,
                RewindCapTokens = rewinds ? int.MaxValue : pages.RewindCapTokens,
                Persistable = copies && SupportsRetainedCacheSerialization,
                // The requests that speak, that think and that call functions, and one of a conversation nothing is known of yet.
                LivePublicStates = thinksAloud ? 4 : 0,
                LiveStates = thinksAloud ? 3 : 0,
            };
        }

        /// <summary>The primary cache (the active fields, or the cache a bound request set aside) holding
        /// <paramref name="cachedTokens"/> rewinds to <paramref name="targetTokens"/> where its rings, its states' reach and its
        /// row replay's skipped spans keep the target's window (the tree asks past its donation slack).</summary>
        public bool CanRewindPrimary(int cachedTokens, int targetTokens)
        {
            Slot primary = _activeKey == null ? SnapshotActiveFields() : _primary;
            return primary != null && primary.Length == cachedTokens && targetTokens >= 0 && targetTokens <= cachedTokens
                && CanTruncateSlot(primary, cachedTokens, targetTokens);
        }

        /// <remarks>On one direct-CUDA device the model's reclaimer is registered with its allocator, which asks it for the
        /// conversations the prefix cache keeps before its last resort (<see cref="ReclaimForAllocator"/>).</remarks>
        public void AttachPrefixCache(IPrefixPayloadSink sink)
        {
            _prefixCacheSink = sink ?? throw new ArgumentNullException(nameof(sink));
            RegisterDeviceRoomReclaimer();
        }

        public void DetachPrefixCache()
        {
            UnregisterDeviceRoomReclaimer();
            _prefixCacheSink = null;
        }

        public long QuerySpareBytes(ResourceClass cls) => QueryPrefixCacheSpareBytes(cls);
        public void QuerySpareBytes(long[] perClass) => QueryPrefixCacheSpareBytes(perClass);

        /// <summary>Where device copies are mirrors of host tensors a checkpoint's room comes from idle state, then from moving
        /// conversations to the host where that reaches it (<see cref="RoomForUnmanagedSlotCopy"/>).</summary>
        public bool MakesRoomForCaptures => DropsIdleSlotMirrors && AdmitsSlotsByDeviceMemory;

        public bool TryReleaseIdleScratchForPrefixCache()
        {
            if (_backend != BackendType.GgmlMetal || _allocator is not GgmlAllocator ggml)
                return DropEndedGraphs() > 0;

            // Metal's compute arenas, unowned slots, plans and retained K/V all draw from unified memory,
            // even without DFlash. Prefer releasing resources that contain no conversation state.
            // The coordinator measures the real deficit again rather than treating these resources'
            // nominal sizes as released physical memory.
            bool released = false;
            RunWhileOtherGgmlModelsAreIdle(() =>
            {
                if (_slotPool is { Count: > 0 })
                {
                    foreach (Slot pooled in _slotPool)
                        DisposeSlot(pooled);
                    _slotPool.Clear();
                    released = true;
                }
                if (_spareBuild is { } spare)
                {
                    _spareBuild = null;
                    DisposeSlot(spare);
                    released = true;
                }
                released |= DisposeSpareCheckpointStates() > 0;
                released |= DropEndedGraphs() > 0;   // those of the slots just freed too
                released |= GgmlBasicOps.ReleaseKeptArenas() > 0;
                released |= ggml.Context.ReleasePooledMemory() > 0;
            });
            return released;
        }

        // ---------------------------------------------------------------- end states

        public bool TryConvertPrimary(string payloadKey, int length, out PayloadFootprint footprint)
        {
            PayloadFootprint measured = default;
            bool done = MirrorSlotOp(SlotOpConvertPrimary, w => w.Int(length).Str(payloadKey), true,
                () => TryConvertPrimaryHere(payloadKey, length, out measured));
            footprint = measured;
            return done;
        }

        private bool TryConvertPrimaryHere(string payloadKey, int length, out PayloadFootprint footprint)
        {
            footprint = default;
            return SupportsRetainedFusedCache
                && HolderPrefixCacheAdapter.TryConvertPrimary(this, payloadKey, length, out footprint);
        }

        public bool CanMaterialize(string payloadKey, int payloadTokens, int targetTokens)
        {
            if (!TryGetRetained(payloadKey, out Slot slot)) return false;
            if (slot.Length != payloadTokens || targetTokens < 0 || targetTokens > payloadTokens) return false;
            return targetTokens == payloadTokens || CanTruncateSlot(slot, payloadTokens, targetTokens);
        }


        public PayloadFootprint MeasureEndState(string payloadKey)
        {
            if (!TryGetRetained(payloadKey, out Slot slot)) return default;
            long bytes = RecurrentStateBytes(slot);
            // A shared-row checkpoint is charged its states only: its rows are its owner's (as the direct engine charged its
            // checkpoints no K/V). After a hand-over the tree under-counts it until it goes; the device's measured room bounds
            // memory (EnsureDeviceRoom, the deficit).
            if (!slot.SharesRows)
            {
                foreach (Tensor t in AllCacheTensors(slot.K)) bytes = checked(bytes + t.Storage.ByteLength);
                foreach (Tensor t in AllCacheTensors(slot.V)) bytes = checked(bytes + t.Storage.ByteLength);
            }
            bool host = SlotBytesAreHostMemory;
            var vector = new ResourceVector { HostKv = host ? bytes : 0, DeviceKv = host ? 0 : bytes };
            return new PayloadFootprint(slot.Length, slot.Capacity, vector, PositionDelta: 0);
        }

        public ResourceVector EstimateCloneBytes(string payloadKey, int targetTokens) => EstimateCloneBytes(payloadKey, targetTokens, 0);

        public ResourceVector EstimateCloneBytes(string payloadKey, int targetTokens, int requiredContextTokens)
        {
            if (!TryGetRetained(payloadKey, out Slot slot)) return default;
            // The cells of the slot it is made with (CopySlotCore), not its rows alone.
            long bytes = CloneBytes(slot, AlignedSlotCapacity(Math.Max(FreshSlotTokens, Math.Max(CopiedRows(slot, targetTokens), requiredContextTokens))));
            bool host = SlotBytesAreHostMemory;
            return new ResourceVector { HostKv = host ? bytes : 0, DeviceKv = host ? 0 : bytes };
        }

        /// <summary>
        /// The cells a clone is made with: what its request's first step asks of its slot, the reservation and a verify window
        /// past it, in the whole steps a slot grows by (<see cref="EnsureSlotCapacity"/>). Made as long as the prefix alone, the
        /// slot grew in that step: its caches were allocated again and every row was copied a second time. Eight requests behind
        /// one 13K-token system prompt (Qwen4-35B-A3B on an M5 Pro, 395 MB a slot) each spent 24 ms on the clone and 23 ms more
        /// on its growth, one after the other, before the step that read their questions.
        /// <para>Zero, a clone as long as its rows, where the copy has a target of its own (<see cref="SizesSlotsToRoom"/>) and
        /// where the device or the cache's budget has no room for the whole reservation as it stands: the first step then grows
        /// the slot or the request waits with its prefix (<see cref="EnsureRoomForGrowth"/>), where a clone that found no room
        /// would be declined and the prompt read again.</para>
        /// </summary>
        public int ResolveCloneReservationTokens(string payloadKey, int targetTokens, int requiredContextTokens)
        {
            if (requiredContextTokens <= 0 || SizesSlotsToRoom || !TryGetRetained(payloadKey, out Slot slot)) return 0;
            int cells = ReservationCapacity(Math.Max(CopiedRows(slot, targetTokens), requiredContextTokens) + (long)BatchedSpecWindow(1));
            // (A pooled slot that holds them has its memory on the device; the cache's budget counts the clone like any other.)
            bool pooled = _slotPool?.Exists(p => p.Capacity >= cells && !p.DeviceCopiesDropped) == true;
            if (!pooled && AdmitsSlotsByDeviceMemory && SlotShortage(cells) > 0) return 0;
            ResourceVector bytes = EstimateCloneBytes(payloadKey, targetTokens, cells);
            foreach (ResourceClass cls in new[] { ResourceClass.HostKv, ResourceClass.DeviceKv })
                if (bytes[cls] > 0 && QuerySpareBytes(cls) is >= 0 and var spare && bytes[cls] > spare) return 0;
            return cells;
        }

        /// <summary>
        /// Whether a kept slot's bytes are charged to host memory: on the CPU backends, and on ggml-cuda where its caches and
        /// states are host tensors whose device copies are mirrors this model drops when it needs their room (a new slot's,
        /// <see cref="SlotDeficit"/>; a step's, FreeGraphMemory). Charged to the device there, the prefix cache fixed its cap
        /// from the device's spare when the engine started: with a 30B-A3B MoE's experts filling one 24 GB GPU that was
        /// 43 MiB, below one 63-72 MiB checkpoint of its shared prompt, so every request restored the checkpoint from disk,
        /// the cap evicted it at once, and all eight requests of a burst re-prefilled their 3.6K-token prompts (13.5 tok/s
        /// against 278 over two GPUs).
        /// </summary>
        private bool SlotBytesAreHostMemory
            => _backend is BackendType.Cpu or BackendType.GgmlCpu || (_backend == BackendType.GgmlCuda && DropsIdleSlotMirrors);

        /// <summary>A slot's recurrent states, which the prefix cache's budget charges with its caches.</summary>
        private static long RecurrentStateBytes(Slot slot)
        {
            long bytes = 0;
            if (slot.Recurrent != null)
                foreach (RecurrentState[] layer in slot.Recurrent)
                    if (layer != null)
                        foreach (RecurrentState state in layer)
                            if (state != null) bytes = checked(bytes + state.StateBytes);
            return bytes;
        }

        /// <summary>A slot entering the retained set no longer speculates: its states give up their verify buffers. Where recorded
        /// steps bind a slot's buffers (<see cref="SlotBoundPolicies"/>) they keep the small ones an in-place window binds
        /// (<see cref="RecurrentState.ReleaseSpecBuffers"/>): the conversation's next turn takes this slot, and its verify windows
        /// replay what the finished request recorded; on a device short of memory they go later
        /// (<see cref="ReleaseWindowBuffers"/>).</summary>
        private Slot Retained(Slot slot)
        {
            if (slot != null) slot.RetainedAt = System.Threading.Interlocked.Increment(ref s_retainSerial);
            bool keepInPlace = SlotBoundPolicies;
            if (slot?.Recurrent != null)
                foreach (RecurrentState[] layer in slot.Recurrent)
                    if (layer != null)
                        foreach (RecurrentState state in layer) state?.ReleaseSpecBuffers(keepInPlace);
            return slot;
        }

        /// <summary>Every verify buffer <paramref name="slot"/>'s states kept (a retained slot's, <see cref="Retained"/>); the bytes
        /// freed.</summary>
        private static long ReleaseWindowBuffers(Slot slot)
        {
            if (slot?.Recurrent == null) return 0;
            long freed = 0;
            foreach (RecurrentState[] layer in slot.Recurrent)
                if (layer != null)
                    foreach (RecurrentState state in layer)
                        if (state != null)
                        {
                            freed += state.SpecBufferBytes;
                            state.ReleaseSpecBuffers(keepInPlaceBuffers: false);
                        }
            return freed;
        }

        /// <summary>A retained payload's states (tests).</summary>
        internal RecurrentState[][] RetainedStatesForTests(string payloadKey)
            => TryGetRetained(payloadKey, out Slot slot) ? slot.Recurrent : null;

        /// <summary>A running request's states (tests).</summary>
        internal RecurrentState[][] SlotStatesForTests(string requestId)
            => TryGetSlot(requestId, out Slot slot) ? slot.Recurrent : null;

        /// <summary>The caches of a request's slot, or of a retained payload (tests compare them by reference).</summary>
        internal Tensor[][] SlotCachesForTests(string requestOrPayloadKey)
            => TryGetSlot(requestOrPayloadKey, out Slot slot) || TryGetRetained(requestOrPayloadKey, out slot) ? slot.K : null;

        private bool TryGetRetained(string payloadKey, out Slot slot)
        {
            slot = null;
            return payloadKey != null && _retainedSlots != null
                && _retainedSlots.TryGetValue(payloadKey, out slot) && slot.K != null;
        }

        // ---------------------------------------------------------------- diagnostics

        public IReadOnlyCollection<string> RetainedPayloadKeys =>
            _retainedSlots == null ? Array.Empty<string>() : _retainedSlots.Keys.ToArray();

        public int PrivateHolderCount => _slots?.Count ?? 0;

        public int PrimaryCacheLength => _activeKey == null ? _cacheSeqLen : (_primary?.Length ?? 0);

        /// <summary>The last retention (<see cref="IPrefixCacheModel.TryCaptureDonate"/>) kept a copy of the request's slot rather
        /// than the slot itself.</summary>
        public bool LastRetentionCopied { get; private set; }
    }
}
