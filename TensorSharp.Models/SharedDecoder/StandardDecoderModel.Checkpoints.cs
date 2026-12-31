// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;

using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Models
{
    /// <summary>
    /// Shared-prefix checkpoints for every family on the runtime: a copy of a request's whole state
    /// (attention rows and recurrent states) at the boundary every conversation shares, cloned into
    /// each request that starts from it, and written to / read from files so a later process
    /// running the same weights starts there too. Copies are made by the device where it holds the rows
    /// (<see cref="TryCopySlotOnDevice"/>, <see cref="TryCopySlotDirectly"/>), else through the host (rows via the block
    /// transfer, which is right for every KV dtype; states via <see cref="RecurrentState.CopyFrom"/>).
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        private const uint CheckpointMagic = 0x4C535354; // "TSSL"
        private const int CheckpointVersion = 2;   // 2: the rotary delta

        /// <summary>The format a checkpoint file is written in: where the model keeps extra key caches (their rows
        /// follow the recurrent states) 5, so a file without them, with 3's one-key QSA rows or with 4's PLE state before
        /// it kept its cells' rotary positions, is not read as one; 7 where an extra cache holds a row per several cells
        /// (compressed rows, each cache's own count of them); 8 where a slot also holds what 7 had no place for
        /// (<see cref="CheckpointCarriesSlotExtras"/>), so a 7 file of such a model, whose restored slot lost them, is refused.</summary>
        private int CheckpointFormat => CheckpointCarriesSlotExtras ? 8
            : _extraCaches.Length > 0 ? (Array.Exists(_extraCaches, c => c.Spec.Ratio > 1) ? 7 : 5)
            : HasRingCaches ? 6 : CheckpointVersion;

        /// <summary>A slot holds more than its caches' rows and its states' tensors: a row replay's skipped spans (the family has
        /// a row replay policy) or values its states keep on the host (<see cref="RecurrentState.HasHostCheckpointBytes"/>:
        /// DeepSeek V4.1's Engram token history). A checkpoint file carries them after the extra caches (format 8): restored
        /// without them, the next n-gram hashed a history of zeros and a rewind into skipped positions was taken.</summary>
        private bool CheckpointCarriesSlotExtras
        {
            get
            {
                if (RowReplay.Active) return true;
                if (_recurrentPrimary == null) return false;
                foreach (RecurrentState[] layer in _recurrentPrimary)
                    if (layer != null)
                        foreach (RecurrentState state in layer)
                            if (state?.HasHostCheckpointBytes == true) return true;
                return false;
            }
        }

        /// <summary>Sliding-window layers keep rings (format 6: each cache's rows as its cells hold them, a ring past its first
        /// lap whole, in place of the position-addressed block).</summary>
        private bool HasRingCaches => _maxSequenceStepRows != int.MaxValue;

        public bool SupportsPrefixCheckpoints => SupportsPerSequenceFusedForward && RecurrentStatesCopy;

        /// <summary>(Not on nodes of a multi-node placement: a checkpoint file is one node's layers.)</summary>
        public bool SupportsRetainedCacheSerialization => SupportsPrefixCheckpoints && !SlotApiAcrossNodes;

        /// <summary>The namespace a checkpoint belongs to: the cache identity, the backend kind
        /// (GGML backends keep recurrent state in device tensors, the others in managed arrays) and, on ggml_metal, how the prompt's
        /// rows were rounded where that is not what every family does: a run told <c>--prompt-products f16</c> restores no rounded prompt.</summary>
        internal string CheckpointNamespace => KVStateFingerprint + "|" + (IsGgmlBackend ? "ggml" : _backend.ToString().ToLowerInvariant())
            + (_backend != BackendType.GgmlMetal ? "" : PromptRowsRound ? "|prompt=int8" : RoundsPromptRows ? "|prompt=f16" : "");

        private bool RecurrentStatesCopy
        {
            get
            {
                if (!_anyRecurrent) return true;
                if (_recurrentPrimary == null) return false;
                foreach (RecurrentState[] layer in _recurrentPrimary)
                    if (layer != null)
                        foreach (RecurrentState state in layer)
                            if (state != null && !state.CanCopy) return false;
                return true;
            }
        }

        public bool TryCheckpointActiveCache(string key)
        {
            if (!SupportsPrefixCheckpoints || string.IsNullOrEmpty(key)) return false;
            _retainedSlots ??= new Dictionary<string, Slot>(StringComparer.Ordinal);
            if (_retainedSlots.ContainsKey(key)) return false;
            Slot active = SnapshotActive();
            if (active.K == null || active.Length <= 0) return false;
            if (!RoomForSlotCopy(active, active.Length, mayEvict: true, needed: false, "a shared-prefix checkpoint")) return false;
            if (TryCopySlotIfRoom(active, active.Length) is not { } copy) return false;
            _retainedSlots.Add(key, Retained(copy));
            return true;
        }

        public bool TryCloneRetainedCache(string retainedKey, string newRequestId)
            => TryCloneRetainedCache(retainedKey, newRequestId, int.MaxValue, 0);

        public bool TryCloneRetainedCache(string retainedKey, string newRequestId, int targetTokens, int requiredContextTokens)
            => MirrorSlotOp(SlotOpClone, w => w.Int(targetTokens).Int(requiredContextTokens).Str(retainedKey).Str(newRequestId), true,
                () => TryCloneRetainedCacheHere(retainedKey, newRequestId, targetTokens, requiredContextTokens));

        /// <summary>
        /// The rows of <paramref name="slot"/> that a request's copy of it holds where the request goes on from the first
        /// <paramref name="targetTokens"/>: those alone, or all of them where the slot cannot go back there (a recurrence's states hold what
        /// the later rows left; the cut then refuses). A ring, a sliding window's or a compressor's, has the rows before the target in cells
        /// of their own, later ones perhaps in those of older rows: the copy knows how far it had come (<see cref="Slot.Reached"/>).
        /// Where conversations share what they hold, a new chat's first tokens are those of some long one's. Copied whole, the 60K
        /// tokens of one would take 8.8 GB (Qwen3-VL-8B) for a chat that has 40 of them in common.
        /// </summary>
        private int CopiedRows(Slot slot, int targetTokens)
            => targetTokens > 0 && targetTokens < slot.Length && CanTruncateSlot(slot, slot.Length, targetTokens) ? targetTokens : slot.Length;

        private bool TryCloneRetainedCacheHere(string retainedKey, string newRequestId, int targetTokens, int requiredContextTokens)
        {
            if (_retainedSlots == null || string.IsNullOrEmpty(retainedKey) || string.IsNullOrEmpty(newRequestId)) return false;
            if (!_retainedSlots.TryGetValue(retainedKey, out Slot source) || source.K == null) return false;
            // A checkpoint over another slot's rows: copied, as here, through the shared-row path (which also takes the
            // rows' holder over where the prefix cache lets the request consume it).
            if (source.SharesRows)
                return MaterializeShared(retainedKey, source, newRequestId, donate: false, consumable: null, targetTokens, requiredContextTokens);
            _slots ??= new Dictionary<string, Slot>(StringComparer.Ordinal);
            if (_slots.ContainsKey(newRequestId) || string.Equals(_activeKey, newRequestId, StringComparison.Ordinal)) return false;
            // On a device this model manages the copy's room is made first (never from the source); declined, the request
            // prefills its prompt instead of running out of memory part way through the copy.
            int rows = CopiedRows(source, targetTokens), capacity = Math.Max(rows, requiredContextTokens);
            if (!RoomForSlotCopy(source, capacity, mayEvict: true, needed: true, "a clone of a cached prefix", out int copyCapacity)) return false;
            if (!DeviceRoomManaged) MakeRoomForClone(copyCapacity, retainedKey);
            // A copy that finds no device memory for its program is tried again once the cached graphs, the kept arenas and
            // the idle slots' device copies are freed (the source's among them: the copy then goes through the host), and
            // declined where that made no room: the request prefills its prompt. The failure had failed the request: a
            // conversation's next turn after long prompts had filled a ggml_cuda device.
            Slot copy;
            try { copy = CopySlot(source, copyCapacity, toRun: true, rows: rows); }
            catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex))
            {
                FreeGraphMemory(keepKey: retainedKey);
                try { copy = CopySlot(source, copyCapacity, toRun: true, rows: rows); }
                catch (InvalidOperationException again) when (IsGraphAllocationFailure(again))
                {
                    FreeGraphMemory(keepKey: retainedKey);
                    ClonesDeclinedForRoom++;
                    return false;
                }
            }
            _slots.Add(newRequestId, copy);
            if (!DeviceRoomManaged)
            {
                // Used, for the better part of it at least: the state is the last to go for room. One that a request goes on from whole
                // never goes for that request. 40 tokens in common with a conversation of 60K do neither: that state would stay on
                // the device, and the request wait for its room.
                if (rows >= source.Length / 2) source.RetainedAt = System.Threading.Interlocked.Increment(ref s_retainSerial);
                if (rows == source.Length) (_clonedFrom ??= new Dictionary<string, string>(StringComparer.Ordinal))[newRequestId] = retainedKey;
            }
            return true;
        }

        /// <summary>Clones of a cached prefix declined because their copy found no device memory (tests).</summary>
        internal int ClonesDeclinedForRoom { get; private set; }

        /// <summary>Slot copies that fail as a copy program's compute allocation would, before copying (tests).</summary>
        internal int InjectedSlotCopyAllocationFailures { get; set; }

        /// <summary>Slot growths on the device that fail as their copy program's compute allocation would, before copying (tests).</summary>
        internal int InjectedSlotGrowthAllocationFailures { get; set; }

        /// <summary>The retained slot can be copied (<see cref="CopySlot"/> reads its bytes wherever they are current).</summary>
        public bool SettleForCopy(string payloadKey)
            => _retainedSlots != null && payloadKey != null && _retainedSlots.ContainsKey(payloadKey);

        /// <summary>Slot copies (<see cref="CopySlot"/>: checkpoints, clones, retained copies, moves; tests count them).</summary>
        internal int SlotCopies { get; private set; }

        /// <summary>Slots grown on the device (<see cref="TryGrowSlotOnDevice"/>); tests check the path was taken.</summary>
        internal int DeviceSlotGrowths { get; private set; }

        /// <summary>Slot copies made on the device (<see cref="TryCopySlotOnDevice"/>); tests check the path was taken.</summary>
        internal int DeviceSlotCopies { get; private set; }

        /// <summary>Copy on the device where the host copy is the cheaper one too (tests run the copy program on any
        /// GGML backend).</summary>
        internal bool ForceDeviceSlotCopies { get; set; }

        /// <summary>Per-rank tensor-parallel graphs on one stage: each rank's share of a slot is primed and copied on its own
        /// device (GGML ranks keep their device copies in per-rank caches).</summary>
        private bool RankedSlotCopies => _rankGraphs && _mesh.TensorParallel > 1 && _mesh.Stages == 1 && IsGgmlBackend;

        /// <summary>Every tensor of <paramref name="slot"/> a graph binds has a device copy of the size the graphs bind
        /// (one device; each rank's share on its own device under per-rank graphs; each whole-layer stage's layers on its
        /// device), so a copy can read the device instead of the host. Stages had answered no: two stages on two ggml-cuda
        /// devices cloned an exported checkpoint (synced to the host for its file) through the host, where one device
        /// copied it on the device. (One too small for a device copy, <see cref="GgmlBasicOps.LeastStateDeviceCopyBytes"/>, is read
        /// from the host by the copy's graph as by any other.)</summary>
        private bool DeviceCopiesResident(Slot slot)
        {
            bool ranked = RankedSlotCopies, staged = _mesh.Stages > 1;
            if (!KeepsDeviceCopies || (_mesh.TensorParallel != 1 && !ranked)) return false;
            int previous = ranked || staged ? GgmlBasicOps.GetActiveRank() : 0;
            try
            {
                for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                {
                    if (ranked || staged) GgmlBasicOps.SetActiveRank(_mesh.GlobalDevice(stage, rank));
                    foreach (Tensor[][] caches in new[] { slot.K, slot.V })
                    {
                        if (caches == null) continue;
                        for (int e = 0; e < caches.Length; e++)
                            if (CacheStage(e) == stage && caches[e] is { } entry && rank < entry.Length && entry[rank] is { } t
                                && !Resident(t, t.Storage.ByteLength))
                                return false;
                    }
                    if (slot.Recurrent == null) continue;
                    for (int l = 0; l < slot.Recurrent.Length; l++)
                        if (slot.Recurrent[l] is { } layer && StageOfLayer(l) == stage && rank < layer.Length && layer[rank]?.GraphTensors is { } tensors)
                            foreach (Tensor t in tensors)
                                if (!Resident(t, t.ElementCount() * sizeof(float)))
                                    return false;
                }
                return true;
            }
            finally
            {
                if (ranked || staged) GgmlBasicOps.SetActiveRank(previous);
            }

            static bool Resident(Tensor t, long bytes) => bytes < GgmlBasicOps.LeastStateDeviceCopyBytes
                || GgmlBasicOps.CachedBufferBytes(TensorComputePrimitives.GetStoragePointer(t)) == bytes;
        }

        /// <summary>The GGML backend keeps device copies of what graphs bind (Metal, CUDA, Vulkan; not the CPU, whose
        /// graphs read the host bytes): a host-current slot can still be copied on the device.</summary>
        internal bool KeepsDeviceCopies => IsGgmlBackend && _backend != BackendType.GgmlCpu;

        /// <summary>The executor keeps separate device copies, so a slot copy a graph left there stays there.</summary>
        internal bool SlotCopiesStayOnDevice => ForceDeviceSlotCopies
            || GraphExecutor is { Capabilities: { BindsHostPointers: true, SeparateDeviceCopies: true } };

        /// <summary>One ggml_metal device: a tensor's device copy is host memory too, if not the tensor's own, and the device copies
        /// between the two in one go (<see cref="TryCopySlotDirectly"/>).</summary>
        internal bool CopiesSlotsDirectly => _backend == BackendType.GgmlMetal && _mesh.IsSingleDevice && LayerSplitGroup == null
            && !ForceDeviceSlotCopies && !DirectSlotCopiesDisabledForTests && GraphExecutor is { Capabilities.BindsHostPointers: true };

        /// <summary>Tests: slot copies on ggml_metal go through the host (the reference a direct copy is compared with).</summary>
        internal bool DirectSlotCopiesDisabledForTests { get; set; }

        /// <summary>Slots copied or grown by <see cref="TryCopySlotDirectly"/> (tests check the route engaged).</summary>
        internal int DirectSlotCopies { get; private set; }

        /// <summary>Tensors of which at most this many bytes move are the host's to copy in <see cref="TryCopySlotDirectly"/> (tests:
        /// 0, the device copies all of them).</summary>
        internal long HostCopiedTensorBytes { get; set; } = 256 << 10;

        /// <summary>Direct slot copies that find no room, as when the device has none for the target's buffers (tests).</summary>
        internal int InjectedDirectSlotCopyRefusals { get; set; }

        /// <summary>A deep copy of <paramref name="source"/> sized for <paramref name="capacityTokens"/>.</summary>
        /// <param name="runSlotFirst">A request will run on the copy: a pooled slot a request ran on (its recordings adopted
        /// where they are) before a spare.</param>
        /// <param name="toRun">A request will run on the copy (<paramref name="runSlotFirst"/> says so too); otherwise it is kept
        /// for later, in pageable host memory where the copy has the choice.</param>
        /// <param name="rows">The copy holds the source's first rows alone (<see cref="CopiedRows"/>); by default all of them.</param>
        private Slot CopySlot(Slot source, int capacityTokens, bool runSlotFirst = false, bool toRun = false, int rows = int.MaxValue)
        {
            if (InjectedSlotCopyAllocationFailures > 0)
            {
                InjectedSlotCopyAllocationFailures--;
                throw new InvalidOperationException($"{Config.Architecture} slot copy failed: graph builder: failed to allocate the graph's compute memory. (injected)");
            }
            SlotCopies++;
            _slotMutationDepth++;
            try { return CopySlotCore(source, Math.Min(rows, source.Length), capacityTokens, runSlotFirst, toRun || runSlotFirst); }
            finally { _slotMutationDepth--; }
        }

        /// <summary>
        /// A copy of <paramref name="source"/> the caller may do without (a prefix checkpoint, a retained end state), or null
        /// when the device has no memory for it: the partial copy is freed and the checkpoint declined, where the copy's
        /// failed allocation used to fail the request that was being checkpointed. A 128K-token prompt of Qwen4-35B-A3B on a
        /// 24 GB A5000: its prompt-end checkpoint (a second 3.6 GB slot) did not fit after the prompt had run.
        /// </summary>
        private Slot TryCopySlotIfRoom(Slot source, int capacityTokens)
        {
            try { return CopySlot(source, capacityTokens); }
            catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex))
            {
                CheckpointsDeclinedForRoom++;
                FreeGraphMemory();
                return null;
            }
        }

        private Slot CopySlotCore(Slot source, int rows, int capacityTokens, bool runSlotFirst, bool toRun)
        {
            int capacity = AlignedSlotCapacity(Math.Max(FreshSlotTokens, capacityTokens));
            // A pooled slot's caches and states are overwritten whole and keep their device copies (cached graphs
            // bind them), so the host route writes them in place.
            Slot slot = TakePooledSlot(capacity, mustFit: true, spare: !runSlotFirst);
            bool pooled = slot != null, inPlace = pooled, direct = CopiesSlotsDirectly && rows > 0, toHost = !pooled && !toRun;
            if (slot?.DeviceCopiesRefused == true)
            {
                slot.DeviceCopiesRefused = false;   // (the copy's own binding finds the room, and uploads the host's memory, or fails)
                ZeroHostRowsPast(slot, rows);
            }
            if (slot == null)
            {
                slot = new Slot { Capacity = capacity, Recurrent = _anyRecurrent ? NewRecurrentStates() : null };
                // The copy writes rows [0, rows): only the rows past them are zeroed. (One the device makes into the new
                // tensors' device copies leaves the host's bytes of those rows as they were allocated, or of all: the slot's
                // newest bytes are then the device's, and stay so until all of them are brought to the host.)
                (slot.K, slot.V) = AllocateCaches(capacity, direct && !toHost ? capacity : rows);
            }
            slot.Length = rows;
            slot.Reached = source.Reached;   // (a ring's cells are copied in place)
            slot.DraftStart = source.DraftStart;
            slot.DraftFollowed = -1;   // the copy has no carry
            slot.RopeOffsets = OffsetsUpTo(source.RopeOffsets, rows);
            slot.ReplaySkipped = source.ReplaySkipped is { Count: > 0 } skipped ? new(skipped) : null;
            TrimReplaySkipped(slot.ReplaySkipped, rows);
            if (direct)
            {
                if (TryCopySlotDirectly(source, slot, rows, states: true, toHost))
                {
                    AfterDeviceCopies(source, slot);
                    slot.DeviceDirty = !toHost;
                    if (!toHost) DeviceSlotCopies++;
                    return slot;
                }
                if (!pooled && !toHost) ZeroHostRowsPast(slot, rows);
            }
            try
            {
                if (TryCopySlotOnDevice(source, slot, rows, targetBound: inPlace))
                    return slot;
            }
            catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex))
            {
                // The target's device copies did not fit: it is no one's slot, and half written.
                DisposeSlot(slot);
                throw;
            }
            SyncToHost(source);
            // A fresh target where the executor keeps separate device copies: they are zero-filled on the device and the
            // copy writes the rows into them, as into a pooled slot. Dropped, the target's next graph uploaded every
            // cell of its capacity (Qwen3.8-27B, a 16K-token prefix grown to 32K cells: 2 GB at its first token), and a
            // later growth of it went through the host too. Each stage of a local layer split and each rank of per-rank
            // tensor-parallel graphs primes its share on its own device, and the row uploads find each copy where it is:
            // on two ggml_cuda GPUs a clone of Qwen3.5-9B's 3.4K-token prefix had uploaded its whole capacity in the
            // request's first step (48 against 26 ms on one GPU).
            if (!inPlace && LayerSplitGroup == null && (_mesh.TensorParallel == 1 || RankedSlotCopies)
                && GraphExecutor is { Capabilities: { BindsHostPointers: true, SeparateDeviceCopies: true } })
            {
                PrimeDeviceCopies(slot, overwritten: true);
                inPlace = true;
            }
            // Past the rows, a pooled slot's device copies hold cells its graphs may read, and its host memory what was there when a
            // copy made on the device left it unwritten: called the newest, a rewind uploaded that.
            bool onDevice = pooled && DeviceCopiesResident(slot);
            if (pooled && !onDevice && KeepsDeviceCopies && (_mesh.TensorParallel == 1 || RankedSlotCopies)) ZeroHostRowsPast(slot, rows);
            CopyRowsOnHost(source.K, slot.K, rows, inPlace);
            CopyRowsOnHost(source.V, slot.V, rows, inPlace);
            bool kept = true;
            if (_anyRecurrent)
                for (int l = 0; l < source.Recurrent.Length; l++)
                    if (source.Recurrent[l] != null)
                        for (int r = 0; r < source.Recurrent[l].Length; r++)
                        {
                            if (inPlace) kept &= slot.Recurrent[l][r].CopyFromInPlace(source.Recurrent[l][r]);
                            else slot.Recurrent[l][r].CopyFrom(source.Recurrent[l][r]);
                        }
            if (!kept) ClearGraphCache();
            slot.DeviceDirty = onDevice;
            return slot;
        }

        /// <summary>The host's memory of <paramref name="slot"/>'s caches is zeroed past their first <paramref name="rows"/> cells: a
        /// graph is about to have it uploaded, and a padded window reads cells no row has written, which must be finite.</summary>
        private void ZeroHostRowsPast(Slot slot, int rows)
        {
            foreach (Tensor[][] caches in new[] { slot.K, slot.V })
                for (int e = 0; e < caches.Length; e++)
                    if (caches[e] is { } entry)
                        foreach (Tensor t in entry) ZeroCacheRows(t, e >= TotalLayers ? ExtraCacheDataRows(e, rows) : rows);
        }

        /// <summary>
        /// Copy a slot whose newest bytes a graph left in device memory without bringing them to the host: one small
        /// program per stage copies each attention layer's rows [0, rows) and each state's graph-bound tensors
        /// between the two slots' device copies, and the target is left device-current. Syncing the source to the
        /// host instead read back every cache at its whole capacity (134 ms for a 55-token prompt's checkpoint on
        /// CUDA). False (nothing copied) where the copy goes through the host: a host-current source, an executor
        /// that binds no host memory, one that computes on the host bytes themselves (the CPU), tensor-parallel caches outside
        /// per-rank graphs, quantized rows or a state graphs do not bind. (On ggml_metal <see cref="TryCopySlotDirectly"/> comes
        /// first, which needs no graph over the new slot's buffers.) Per-rank tensor-parallel graphs copy each rank's share on its own device: through the host,
        /// Qwen3.5-9B's 3.6K-token checkpoint on 2x A40 took 172 ms of the prompt's 1.2 s.
        /// </summary>
        /// <param name="targetBound">The target is a pooled slot whose buffers the device already holds: the copy
        /// program binds nothing new, and costs less than a host copy without separate device copies too.</param>
        private bool TryCopySlotOnDevice(Slot source, Slot target, int rows, bool targetBound)
        {
            if (rows <= 0 || (_mesh.TensorParallel != 1 && !RankedSlotCopies)
                || GraphExecutor is not { Capabilities.BindsHostPointers: true } executor
                || !(executor.Capabilities.SeparateDeviceCopies || ForceDeviceSlotCopies || targetBound))
                return false;
            int kvType = KvGgmlType(_kvCacheDtype.ToDType());
            if (kvType != GraphFormat.F32 && kvType != GraphFormat.F16) return false;
            if (_anyRecurrent)
                foreach (RecurrentState[] layer in source.Recurrent)
                    if (layer != null && Array.Exists(layer, state => state?.GraphTensors == null))
                        return false;
            // The source's device copies hold its bytes: a graph left them there, or a sync to the host (a checkpoint
            // written to its file) copied them out and left them as they were. The server exports every shared-prefix
            // checkpoint, so its clones went through the host and their next graph uploaded every row again
            // (Qwen3.5-9B, ggml_cuda: 0.39-0.43 s of a 16K-token reuse's 0.8 s first token).
            if (!source.DeviceDirty && !DeviceCopiesResident(source)) return false;
            // A fresh target's buffers are written by the copy before anything reads them: no upload of its host bytes.
            if (!targetBound) PrimeDeviceCopies(target, overwritten: true);

            RunSlotCopies(source, target, rows, kvType, executor, states: true);
            AfterDeviceCopies(source, target);
            target.DeviceDirty = true;
            DeviceSlotCopies++;
            return true;
        }

        /// <summary>What <paramref name="source"/>'s states keep on the host, after the device copied what graphs bind of them.</summary>
        private void AfterDeviceCopies(Slot source, Slot target)
        {
            if (!_anyRecurrent) return;
            for (int l = 0; l < source.Recurrent.Length; l++)
                if (source.Recurrent[l] != null)
                    for (int rank = 0; rank < source.Recurrent[l].Length; rank++)
                        target.Recurrent[l][rank].AfterDeviceCopy(source.Recurrent[l][rank]);
        }

        /// <summary>
        /// ggml_metal: rows [0, <paramref name="rows"/>) of every cache of <paramref name="source"/>, and with <paramref name="states"/> what graphs
        /// bind of its recurrent states, copied by the device in one go into <paramref name="target"/>. Each tensor is read where its
        /// newest bytes are, a device copy or the host memory of a checkpoint no request ran on, and written where it will be read:
        /// into the target's device copies, made here for a new slot's, or with <paramref name="toHost"/> into its host memory, for a
        /// slot kept for later. The source stays as it is, neither brought to the host nor uploaded.
        /// <para>Through the host a request's clone of a shared prefix was written twice, into the new caches and again into their
        /// device copies when its first graph bound them, and held twice for as long as it ran: Qwen4-35B-A3B on an M5 Pro, a prefix
        /// of 13K tokens (480 MB), 24-40 and 37-53 ms, where the copy takes about 9. A growth brought the whole slot down first.</para>
        /// False where nothing was copied: the caller goes through the host.
        /// </summary>
        private bool TryCopySlotDirectly(Slot source, Slot target, int rows, bool states, bool toHost)
        {
            if (rows <= 0) return false;
            if (InjectedDirectSlotCopyRefusals > 0)
            {
                InjectedDirectSlotCopyRefusals--;
                return false;
            }
            var copies = new List<SlotTensorCopy>();
            AddCaches(source.K, target.K);
            AddCaches(source.V, target.V);
            if (states && source.Recurrent != null)
                for (int l = 0; l < source.Recurrent.Length; l++)
                    for (int r = 0; r < (source.Recurrent[l]?.Length ?? 0); r++)
                    {
                        if (source.Recurrent[l][r] is not { } state) continue;
                        Tensor[] from = state.GraphTensors, to = target.Recurrent[l][r].GraphTensors;
                        if (from == null || to == null || from.Length != to.Length) return false;   // (a state graphs do not bind)
                        for (int i = 0; i < from.Length; i++)
                        {
                            long bytes = from[i].ElementCount() * sizeof(float);
                            if (to[i].ElementCount() * sizeof(float) != bytes) return false;   // (made for another verify window)
                            copies.Add(new SlotTensorCopy(TensorComputePrimitives.GetStoragePointer(from[i]),
                                TensorComputePrimitives.GetStoragePointer(to[i]), bytes, bytes, 1, bytes, Group: 1));
                        }
                    }
            if (!GgmlBasicOps.CopySlotTensors(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(copies), toHost, HostCopiedTensorBytes))
                return false;
            NoteDeviceMemoryChanged();
            DirectSlotCopies++;
            return true;

            // (Each by its own cells: a sliding-window ring past its first lap moves whole, its cells in place, and a compressed cache
            // the rows both sides hold.)
            void AddCaches(Tensor[][] from, Tensor[][] to)
            {
                for (int e = 0; e < from.Length; e++)
                {
                    if (from[e]?[0] is not { } f) continue;
                    Tensor t = to[e][0];
                    long heads = f.Sizes[0], cells = f.Sizes[1], both = Math.Min(rows, Math.Min(cells, t.Sizes[1]));
                    copies.Add(new SlotTensorCopy(TensorComputePrimitives.GetStoragePointer(f), TensorComputePrimitives.GetStoragePointer(t),
                        f.Storage.ByteLength, t.Storage.ByteLength, heads, f.Storage.ByteLength / heads / cells * both, Group: 0));
                }
            }
        }

        /// <summary>One copy program per (stage, rank): rows [0, <paramref name="rows"/>) of every cache entry from
        /// <paramref name="source"/> into <paramref name="target"/> (each by its own capacity), and with
        /// <paramref name="states"/> every state's graph-bound tensors, between the slots' device copies.</summary>
        private void RunSlotCopies(Slot source, Slot target, int rows, int kvType, IGraphExecutor executor, bool states)
        {
            for (int stage = 0; stage < _mesh.Stages; stage++)
            for (int rank = 0; rank < _mesh.TensorParallel; rank++)
            {
                var g = new GraphProgramBuilder(record: true);
                int copies = 0;
                // Every cache entry (the layers' K and V, the extra key caches) by its own heads and width. A rank holds
                // no tensor of an entry it does not run (a draft layer runs whole on rank 0 under tensor parallelism).
                for (int e = 0; e < source.K.Length; e++)
                {
                    if (CacheStage(e) != stage) continue;
                    if (source.K[e]?[rank] != null) CopyRows(source.K[e][rank], target.K[e][rank]);
                    if (source.V[e]?[rank] != null) CopyRows(source.V[e][rank], target.V[e][rank]);
                }
                for (int l = 0; l < TotalLayers; l++)
                {
                    if (!OwnsLayer(l) || StageOfLayer(l) != stage) continue;
                    if (states && _anyRecurrent && l < source.Recurrent.Length && source.Recurrent[l] != null)
                    {
                        Tensor[] from = source.Recurrent[l][rank].GraphTensors, to = target.Recurrent[l][rank].GraphTensors;
                        for (int i = 0; i < from.Length; i++)
                        {
                            long n = from[i].ElementCount();
                            g.Effect(g.Op(GraphOp.Cpy, Leaf(from[i], GraphFormat.F32, n), Leaf(to[i], GraphFormat.F32, n)));
                            copies++;
                        }
                    }
                }
                if (copies == 0) continue;
                EnterStage(stage);
                try
                {
                    GraphProgram program = g.ToProgram(replayable: false, reorder: false);
                    using IGraphPlan plan = _mesh.TensorParallel == 1 ? executor.Compile(program) : CompileForDevice(program, stage, rank);
                    if (!plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty))
                        throw new InvalidOperationException($"{Config.Architecture} slot copy failed: {plan.LastError}");
                    Census.SideRuns++;
                }
                finally
                {
                    EnterStage(0);
                }

                void CopyRows(Tensor from, Tensor to)
                {
                    // Each cache by its own cells: a sliding-window ring past its first lap moves whole, cells in place.
                    int heads = (int)from.Sizes[0], dim = (int)from.Sizes[2];
                    long fromCells = from.Sizes[1], toCells = to.Sizes[1], n = Math.Min(rows, Math.Min(fromCells, toCells));
                    long rowBytes = RowBytes(kvType, dim);
                    int src = g.Op(GraphOp.View, stackalloc[] { Leaf(from, kvType, dim, fromCells, heads) },
                        stackalloc long[] { 3, dim, n, heads, 1, rowBytes, rowBytes * fromCells, 0, 0 });
                    int dst = g.Op(GraphOp.View, stackalloc[] { Leaf(to, kvType, dim, toCells, heads) },
                        stackalloc long[] { 3, dim, n, heads, 1, rowBytes, rowBytes * toCells, 0, 0 });
                    g.Effect(g.Op(GraphOp.Cpy, src, dst));
                    copies++;
                }

                int Leaf(Tensor t, int type, params long[] ne)
                    => g.Leaf(GraphLeafRole.State, type, ne, TensorComputePrimitives.GetStoragePointer(t), t.Storage.ByteLength, handle: t);
            }
        }

        /// <summary>
        /// Grow a slot's caches to <paramref name="capacity"/> cells on the device: new caches whose device copies are
        /// zero-filled there, the rows copied device to device, the states left as they are. Through the host, a clone
        /// that a request's reservation grew downloaded every row and uploaded them again at its next graph (Qwen3.5-9B,
        /// ggml_cuda, a 16K-token reuse: about 0.3 s more than the host clone it replaced). On ggml_metal the device copies
        /// them wherever they are (<see cref="TryCopySlotDirectly"/>). False (nothing changed) where the executor keeps no
        /// separate device copies or the rows are not on the device.
        /// </summary>
        private bool TryGrowSlotOnDevice(Slot slot, int capacity)
        {
            if (slot.Length <= 0) return false;
            IGraphExecutor executor = GraphExecutor;
            bool direct = CopiesSlotsDirectly;
            int kvType = KvGgmlType(_kvCacheDtype.ToDType());
            if (!direct && ((_mesh.TensorParallel != 1 && !RankedSlotCopies)
                || executor is not { Capabilities: { BindsHostPointers: true, SeparateDeviceCopies: true } }
                || (kvType != GraphFormat.F32 && kvType != GraphFormat.F16)
                || (!slot.DeviceDirty && !DeviceCopiesResident(slot))))
                return false;
            if (InjectedSlotGrowthAllocationFailures > 0)
            {
                InjectedSlotGrowthAllocationFailures--;
                throw new InvalidOperationException($"{Config.Architecture} slot copy failed: graph builder: failed to allocate the graph's compute memory. (injected)");
            }
            (Tensor[][] k, Tensor[][] v) = AllocateCaches(capacity, direct ? capacity : 0);
            var grown = new Slot { Capacity = capacity, K = k, V = v };
            bool copied = false;
            try
            {
                if (direct)
                {
                    copied = TryCopySlotDirectly(slot, grown, slot.Length, states: false, toHost: false);
                }
                else
                {
                    PrimeDeviceCopies(grown, overwritten: true);
                    RunSlotCopies(slot, grown, slot.Length, kvType, executor, states: false);
                    copied = true;
                }
            }
            finally
            {
                if (!copied) foreach (Tensor t in AllCacheTensors(k).Concat(AllCacheTensors(v))) { InvalidateTensorDeviceCache(t); t.Dispose(); }
            }
            if (!copied) return false;
            ForgetGraphsOfGrowing(slot);
            foreach (Tensor t in AllCacheTensors(slot.K)) { InvalidateTensorDeviceCache(t); t.Dispose(); }
            foreach (Tensor t in AllCacheTensors(slot.V)) { InvalidateTensorDeviceCache(t); t.Dispose(); }
            Tensor[][] oldK = slot.K;
            slot.K = k;
            slot.V = v;
            slot.Capacity = capacity;
            RepointDependents(oldK, slot);
            // The rows are on the device only: the host bytes of the new caches are not written.
            slot.DeviceDirty = true;
            DeviceSlotGrowths++;
            return true;
        }

        /// <param name="inPlace">Write the rows into the targets' device copies rather than dropping them.</param>
        private void CopyRowsOnHost(Tensor[][] from, Tensor[][] to, int rows, bool inPlace)
        {
            if (from == null || rows <= 0) return;
            for (int l = 0; l < from.Length; l++)
            {
                if (from[l] == null) continue;
                for (int r = 0; r < from[l].Length; r++)
                {
                    if (from[l][r] == null) continue;   // a rank that does not run this entry (a draft layer off rank 0)
                    // A ring past its first lap moves whole, its cells in place; a compressed cache (an extra cache of fewer
                    // rows than cells) moves the rows both sides hold.
                    int n = (int)Math.Min(rows, Math.Min(from[l][r].Sizes[1], to[l][r].Sizes[1]));
                    CopyCacheRows(from[l][r], to[l][r], n);
                    if (inPlace) UploadCacheRows(to[l][r], n);
                    else InvalidateTensorDeviceCache(to[l][r]);
                }
            }
        }

        /// <summary>Rows [0, <paramref name="rows"/>) of every head of a cache written on the host, into its device copy.</summary>
        private void UploadCacheRows(Tensor cache, int rows)
        {
            if (!IsGgmlBackend || rows <= 0) return;
            int heads = (int)cache.Sizes[0];
            long capacity = cache.Sizes[1];
            long rowBytes = RowBytes(KvGgmlType(_kvCacheDtype.ToDType()), cache.Sizes[2]);
            var offsets = new long[heads];
            var lengths = new long[heads];
            for (int h = 0; h < heads; h++)
            {
                offsets[h] = h * capacity * rowBytes;
                lengths[h] = rows * rowBytes;
            }
            GgmlBasicOps.UploadHostBufferRanges(TensorComputePrimitives.GetStoragePointer(cache), offsets, lengths);
        }

        /// <summary>Bytes a clone of a retained slot takes: KV rows for <paramref name="tokens"/>
        /// plus its recurrent states.</summary>
        private long CloneBytes(Slot slot, int tokens)
        {
            long bytes = 0;
            // Each entry's cells for the clone: a sliding-window ring holds at most its own.
            foreach (Tensor[][] caches in new[] { slot.K, slot.V })
                for (int e = 0; caches != null && e < caches.Length; e++)
                    if (caches[e] != null)
                        foreach (Tensor t in caches[e])
                            if (t != null) bytes += t.Storage.ByteLength / Math.Max(1, t.Sizes[1]) * CacheCells(e, tokens);
            foreach (Tensor t in CheckpointStateTensors(slot)) bytes += t.ElementCount() * t.ElementType.Size();
            return bytes;
        }

        // ---------------------------------------------------------------- files

        public bool TryExportRetainedCache(string key, Stream destination)
        {
            using IEnumerator<bool> pieces = ((IPrefixCacheModel)this).ExportInPieces(key, destination);
            while (pieces.MoveNext())
                if (!pieces.Current) return false;
            return true;
        }

        IEnumerator<bool> IPrefixCacheModel.ExportInPieces(string key, Stream destination)
        {
            if (!SupportsRetainedCacheSerialization || key == null || destination == null
                || _retainedSlots?.GetValueOrDefault(key) is not { K: not null, Length: > 0 } slot)
            {
                yield return false;
                yield break;
            }
            using var writer = new BinaryWriter(destination, Encoding.UTF8, leaveOpen: true);
            foreach (bool written in WriteCheckpoint(slot, writer))
            {
                yield return written;
                if (!written) yield break;
                if (ReferenceEquals(_retainedSlots?.GetValueOrDefault(key), slot)) continue;
                yield return false;
                yield break;
            }
        }

        /// <summary>A slot's checkpoint file, a cache or a state a step, each brought to the host in its own; false for a slot
        /// the format does not hold.</summary>
        private IEnumerable<bool> WriteCheckpoint(Slot slot, BinaryWriter writer)
        {
            writer.Write(CheckpointMagic);
            writer.Write(CheckpointFormat);
            writer.Write(CheckpointNamespace);
            // Rows were written past the length (Slot.Reached): the length's complement, then their end. A reader that does not know
            // it takes that for no length and refuses the file.
            if (slot.Reached > slot.Length)
            {
                writer.Write(~slot.Length);
                writer.Write(slot.Reached);
            }
            else writer.Write(slot.Length);
            writer.Write(slot.RopeDelta);   // (of the last picture: a file holds none, only a public prefix goes to disk)
            if (HasRingCaches)
            {
                foreach (Tensor t in FlatCaches(slot.K).Concat(FlatCaches(slot.V)))
                {
                    int rows = (int)Math.Min(slot.Length, t.Sizes[1]);
                    writer.Write(checked((int)CacheHeadRowBytes(t, rows)));
                    WriteCacheRows(slot, t, rows, writer);
                    yield return true;
                }
            }
            else
            {
                List<Tensor> caches = KvBlockTransfer.BlockTensors(FlatCaches(slot.K), FlatValueCaches(slot.K, slot.V), slot.Length);
                long block = ComputeBlockBytes(slot, slot.Length);
                if (caches == null || block > int.MaxValue)
                {
                    yield return false;
                    yield break;
                }
                writer.Write((int)block);
                foreach (Tensor t in caches)
                {
                    WriteCacheRows(slot, t, slot.Length, writer);
                    yield return true;
                }
            }
            foreach (RecurrentState state in CheckpointStates(slot))
            {
                if (slot.DeviceDirty)
                    foreach (Tensor t in state.HostTensors) SyncStateTensor(t);
                foreach (Tensor t in state.CheckpointTensors)
                {
                    byte[] bytes = StateBytes(t);
                    writer.Write(bytes.Length);
                    writer.Write(bytes);
                }
                yield return true;
            }
            foreach ((Tensor t, int entry) in ExtraCacheEntries(slot))
            {
                if (slot.DeviceDirty) SyncTensorHostCache(t);
                byte[] bytes = CacheRowBytes(t, ExtraCacheRowsAt(entry, slot.Length, t));
                writer.Write(bytes.Length);
                writer.Write(bytes);
                yield return true;
            }
            if (CheckpointCarriesSlotExtras)
            {
                List<(int Begin, int End)> skipped = slot.ReplaySkipped;
                writer.Write(skipped?.Count ?? 0);
                if (skipped != null)
                    foreach (var (begin, end) in skipped)
                    {
                        writer.Write(begin);
                        writer.Write(end);
                    }
                foreach (RecurrentState state in CheckpointStates(slot))
                {
                    byte[] bytes = state.HostCheckpointBytes();
                    writer.Write(bytes.Length);
                    writer.Write(bytes);
                }
                yield return true;
            }
        }

        private IEnumerable<(Tensor Tensor, int Entry)> ExtraCacheEntries(Slot slot)
        {
            for (int e = TotalLayers; e < slot.K.Length; e++)
                if (slot.K[e] != null)
                    foreach (Tensor t in slot.K[e]) yield return (t, e);
        }

        /// <summary>The rows of extra cache <paramref name="entry"/> that <paramref name="length"/> positions reach (a compressed
        /// cache's blocks, the last one partial), at most the rows <paramref name="cache"/> holds.</summary>
        private int ExtraCacheRowsAt(int entry, int length, Tensor cache)
            => (int)Math.Min(ExtraCacheDataRows(entry, length), cache.Sizes[1]);

        /// <summary>Rows [0, <paramref name="rows"/>) of a one-head cache tensor, as stored.</summary>
        private unsafe byte[] CacheRowBytes(Tensor cache, int rows)
        {
            var bytes = new byte[rows * RowBytes(KvGgmlType(_kvCacheDtype.ToDType()), cache.Sizes[2]) * cache.Sizes[0]];
            fixed (byte* dst = bytes)
                Buffer.MemoryCopy((void*)TensorComputePrimitives.GetStoragePointer(cache), dst, bytes.Length, bytes.Length);
            return bytes;
        }

        /// <summary>Bytes of rows [0, <paramref name="rows"/>) of every head of a [heads, cells, dim] cache.</summary>
        private long CacheHeadRowBytes(Tensor cache, int rows) => cache.Storage.ByteLength / cache.Sizes[1] * rows;

        /// <summary>Rows [0, <paramref name="rows"/>) of every head of a slot's cache, head after head, as stored.</summary>
        private unsafe void WriteCacheRows(Slot slot, Tensor cache, int rows, BinaryWriter writer)
        {
            if (slot.DeviceDirty) SyncTensorHostCache(cache);
            cache.Storage.EnsureHostReadable();
            long heads = cache.Sizes[0], headBytes = cache.Storage.ByteLength / heads, bytes = headBytes / cache.Sizes[1] * rows;
            byte* src = (byte*)cache.Storage.PtrAtElementForRead(0);
            for (long h = 0; h < heads; h++) writer.Write(new ReadOnlySpan<byte>(src + h * headBytes, checked((int)bytes)));
        }

        /// <summary>The inverse of <see cref="WriteCacheRows"/>.</summary>
        private unsafe void WriteCacheHeadRows(Tensor cache, byte[] bytes, int rows)
        {
            long heads = cache.Sizes[0], headBytes = cache.Storage.ByteLength / heads, rowBytes = headBytes / cache.Sizes[1];
            byte* dst = (byte*)TensorComputePrimitives.GetStoragePointer(cache);
            fixed (byte* src = bytes)
                for (long h = 0; h < heads; h++)
                    Buffer.MemoryCopy(src + h * rows * rowBytes, dst + h * headBytes, rows * rowBytes, rows * rowBytes);
            InvalidateTensorDeviceCache(cache);
        }

        private unsafe void WriteCacheRowBytes(Tensor cache, byte[] bytes)
        {
            fixed (byte* src = bytes)
                Buffer.MemoryCopy(src, (void*)TensorComputePrimitives.GetStoragePointer(cache), cache.Storage.ByteLength, bytes.Length);
            InvalidateTensorDeviceCache(cache);
        }

        public bool TryImportRetainedCache(string key, Stream source)
        {
            if (!SupportsRetainedCacheSerialization || string.IsNullOrEmpty(key) || source == null) return false;
            _retainedSlots ??= new Dictionary<string, Slot>(StringComparer.Ordinal);
            if (_retainedSlots.ContainsKey(key)) return false;
            Slot slot = null;
            try
            {
                using var reader = new BinaryReader(source, Encoding.UTF8, leaveOpen: true);
                if (reader.ReadUInt32() != CheckpointMagic || reader.ReadInt32() != CheckpointFormat) return false;
                if (reader.ReadString() != CheckpointNamespace) return false;
                int length = reader.ReadInt32(), reached = length;
                if (length < 0) (length, reached) = (~length, reader.ReadInt32());
                int ropeDelta = reader.ReadInt32();
                if (length <= 0 || length > _maxContextLength) return false;
                int capacity = AlignedSlotCapacity(Math.Max(FreshSlotTokens, length));
                slot = new Slot { Capacity = capacity, Length = 0, Recurrent = _anyRecurrent ? NewRecurrentStates() : null };
                (slot.K, slot.V) = AllocateCaches(capacity);
                if (HasRingCaches)
                {
                    foreach (Tensor t in FlatCaches(slot.K).Concat(FlatCaches(slot.V)))
                    {
                        int rows = (int)Math.Min(length, t.Sizes[1]);
                        int bytes = reader.ReadInt32();
                        if (bytes != CacheHeadRowBytes(t, rows)) { DisposeSlot(slot); return false; }
                        byte[] data = reader.ReadBytes(bytes);
                        if (data.Length != bytes) { DisposeSlot(slot); return false; }
                        WriteCacheHeadRows(t, data, rows);
                    }
                }
                else
                {
                    int blockBytes = reader.ReadInt32();
                    if (blockBytes != ComputeBlockBytes(slot, length)) { DisposeSlot(slot); return false; }
                    byte[] block = reader.ReadBytes(blockBytes);
                    if (block.Length != blockBytes
                        || !KvBlockTransfer.Inject(_allocator, FlatCaches(slot.K), FlatValueCaches(slot.K, slot.V), 0, 0, length, block))
                    {
                        DisposeSlot(slot);
                        return false;
                    }
                }
                foreach (Tensor t in AllCacheTensors(slot.K).Concat(AllCacheTensors(slot.V))) InvalidateTensorDeviceCache(t);
                foreach (Tensor t in CheckpointStateTensors(slot))
                {
                    int bytes = reader.ReadInt32();
                    if (bytes != t.ElementCount() * t.ElementType.Size()) { DisposeSlot(slot); return false; }
                    WriteStateBytes(t, reader.ReadBytes(bytes));
                }
                foreach ((Tensor t, int entry) in ExtraCacheEntries(slot))
                {
                    int bytes = reader.ReadInt32();
                    if (bytes != ExtraCacheRowsAt(entry, length, t) * RowBytes(KvGgmlType(_kvCacheDtype.ToDType()), t.Sizes[2]) * t.Sizes[0])
                    { DisposeSlot(slot); return false; }
                    WriteCacheRowBytes(t, reader.ReadBytes(bytes));
                }
                List<(int Begin, int End)> skipped = null;
                if (CheckpointCarriesSlotExtras && !ReadSlotExtras(reader, slot, length, out skipped)) { DisposeSlot(slot); return false; }
                if (slot.Recurrent != null)
                    foreach (RecurrentState[] layer in slot.Recurrent)
                        if (layer != null)
                            foreach (RecurrentState state in layer) state?.OnHostWritten();
                slot.Length = length;
                slot.Reached = Math.Max(length, reached);
                slot.RopeOffsets = ropeDelta == 0 ? [] : [new(0, ropeDelta)];
                slot.ReplaySkipped = skipped;
                slot.DraftStart = length;   // the file holds no draft-layer rows
                slot.DraftFollowed = -1;
                slot.RetainedAt = System.Threading.Interlocked.Increment(ref s_retainSerial);
                _retainedSlots.Add(key, slot);
                return true;
            }
            catch (EndOfStreamException)
            {
                if (slot != null) DisposeSlot(slot);
                return false;
            }
        }

        /// <summary>Format 8's tail (<see cref="CheckpointCarriesSlotExtras"/>): the skipped spans of a row replay, within the
        /// <paramref name="length"/> positions, then each state's host bytes; false when they do not fit the slot.</summary>
        private static bool ReadSlotExtras(BinaryReader reader, Slot slot, int length, out List<(int Begin, int End)> skipped)
        {
            skipped = null;
            int spans = reader.ReadInt32();
            if (spans < 0 || spans > length) return false;
            for (int i = 0; i < spans; i++)
            {
                int begin = reader.ReadInt32(), end = reader.ReadInt32();
                if (begin < 0 || end <= begin || end > length) return false;
                (skipped ??= new()).Add((begin, end));
            }
            foreach (RecurrentState state in CheckpointStates(slot))
            {
                int bytes = reader.ReadInt32();
                if (bytes < 0 || bytes > 1 << 26) return false;
                byte[] data = reader.ReadBytes(bytes);
                if (data.Length != bytes || !state.RestoreHostCheckpointBytes(data)) return false;
            }
            return true;
        }

        /// <summary>A slot's states in a checkpoint file's order (layer, then rank).</summary>
        private static IEnumerable<RecurrentState> CheckpointStates(Slot slot)
        {
            if (slot.Recurrent == null) yield break;
            foreach (RecurrentState[] layer in slot.Recurrent)
                if (layer != null)
                    foreach (RecurrentState state in layer)
                        if (state != null) yield return state;
        }

        private long ComputeBlockBytes(Slot slot, int tokens)
            => KvBlockTransfer.ComputeBlockByteSize(FlatCaches(slot.K), FlatValueCaches(slot.K, slot.V), tokens);

        private static IEnumerable<Tensor> CheckpointStateTensors(Slot slot)
        {
            if (slot.Recurrent == null) yield break;
            foreach (RecurrentState[] layer in slot.Recurrent)
                if (layer != null)
                    foreach (RecurrentState state in layer)
                        if (state != null)
                            foreach (Tensor t in state.CheckpointTensors) yield return t;
        }

        private static unsafe byte[] StateBytes(Tensor t)
        {
            var bytes = new byte[t.ElementCount() * t.ElementType.Size()];
            fixed (byte* dst = bytes)
                Buffer.MemoryCopy((void*)TensorComputePrimitives.GetStoragePointer(t), dst, bytes.Length, bytes.Length);
            return bytes;
        }

        private unsafe void WriteStateBytes(Tensor t, byte[] bytes)
        {
            IntPtr p = TensorComputePrimitives.GetStoragePointer(t);
            fixed (byte* src = bytes)
                Buffer.MemoryCopy(src, (void*)p, bytes.Length, bytes.Length);
            InvalidateTensorDeviceCache(t);
            HostWritten(t);
        }
    }
}
