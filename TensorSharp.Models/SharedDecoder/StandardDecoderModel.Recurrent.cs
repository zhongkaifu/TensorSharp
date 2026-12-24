// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// Hybrid stacks: layers whose token mixer is a recurrent block (linear attention, an SSM)
    /// instead of attention. The family supplies the block and the shape of its state; the
    /// runtime owns where that state lives - one per (layer, rank) for the single sequence of
    /// <c>Forward</c>, one per (sequence, layer, rank) for continuous batching - and therefore
    /// every placement (tensor parallelism, layer split, hybrid) and batching work for recurrent
    /// layers exactly as for attention ones.
    ///
    /// A recurrent state summarizes every token so far and cannot be rewound, so a stack with
    /// recurrent layers truncates only to its current length or to zero, and offers no K/V
    /// snapshots (the engine re-prefills a shared prefix instead of restoring it).
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>One recurrent layer's state on one rank for one sequence (family defined).</summary>
        protected internal abstract class RecurrentState : IDisposable
        {
            /// <summary>Back to the state before any token.</summary>
            public abstract void Reset();

            /// <summary><see cref="Reset"/> that rewrites every device copy in place instead of dropping it, so the
            /// graphs cached over this state stay valid (a pooled slot's next request replays them). False: the
            /// state reset through <see cref="Reset"/>, and its device copies are gone.</summary>
            public virtual bool ResetInPlace()
            {
                Reset();
                return false;
            }

            /// <summary>Contiguous host F32 tensors and alias keys the executor must zero in place. Zero opts out.</summary>
            protected internal virtual int CachedResetTargetCount => 0;

            /// <summary>Only the owner of the host bytes clears them. A view may have a separate device copy under its key.</summary>
            protected internal virtual (Tensor Tensor, bool ClearHost) CachedResetTarget(int index)
                => throw new ArgumentOutOfRangeException(nameof(index));

            /// <summary>Reinitialize model metadata after the device copies and their host buffers have been cleared.</summary>
            protected internal virtual void ResetHostMetadata() { }

            /// <summary>Zero reset target <paramref name="index"/>'s host bytes (one it clears, <see cref="CachedResetTarget"/>) by giving
            /// their pages back to the system rather than writing zeros: true where it did (its device copies were zeroed where they
            /// live, so the host bytes are never read before they are written again). Default: false (the caller writes zeros).</summary>
            protected internal virtual bool TryGiveBackHostBytes(int index) => false;

            /// <summary>Host tensors holding the state, which a whole-forward graph may update on
            /// the device; synced back before any host code reads them.</summary>
            protected internal virtual System.Collections.Generic.IEnumerable<Tensor> HostTensors => Array.Empty<Tensor>();

            /// <summary>The state can be copied (shared-prefix checkpoints, clones).</summary>
            protected internal virtual bool CanCopy => false;

            /// <summary>Copy <paramref name="source"/>'s host-current state into this one.</summary>
            protected internal virtual void CopyFrom(RecurrentState source)
                => throw new NotSupportedException($"{GetType().Name} cannot be copied.");
            /// <summary><see cref="CopyFrom"/> that writes each existing device copy in place (see
            /// <see cref="ResetInPlace"/>); false when it dropped them instead.</summary>
            protected internal virtual bool CopyFromInPlace(RecurrentState source)
            {
                CopyFrom(source);
                return false;
            }

            /// <summary>The tensors a checkpoint file holds, without aliases.</summary>
            protected internal virtual System.Collections.Generic.IEnumerable<Tensor> CheckpointTensors => HostTensors;

            /// <summary>The state keeps values on the host beside its tensors (DeepSeek V4.1's Engram token history), which a
            /// checkpoint file carries (<see cref="HostCheckpointBytes"/>).</summary>
            protected internal virtual bool HasHostCheckpointBytes => false;

            /// <summary>What the state keeps on the host beside its tensors, as a checkpoint file holds it (empty: nothing).</summary>
            protected internal virtual byte[] HostCheckpointBytes() => Array.Empty<byte>();

            /// <summary>Restores <see cref="HostCheckpointBytes"/> a checkpoint file held; false when they do not fit this state.</summary>
            protected internal virtual bool RestoreHostCheckpointBytes(ReadOnlySpan<byte> bytes) => bytes.Length == 0;
            /// <summary>The F32 tensors whole-forward graphs bind for this state, each through its own key, whose device
            /// copies hold the state between steps: a copy on the device copies these. Null: the state copies on the
            /// host only.</summary>
            protected internal virtual Tensor[] GraphTensors => null;
            /// <summary>A reset state's <see cref="GraphTensors"/> hold zeros only, so a fresh state's device copies may be
            /// created zero-filled on the device instead of uploaded (<see cref="StandardDecoderModel.PrimeDeviceCopies"/>).</summary>
            protected internal virtual bool GraphTensorsResetToZero => false;
            /// <summary>After <see cref="GraphTensors"/> were copied from <paramref name="source"/> on the device: copy
            /// what the state keeps on the host.</summary>
            protected internal virtual void AfterDeviceCopy(RecurrentState source) { }

            /// <summary>The state's host bytes were rewritten: drop every device copy of them.</summary>
            protected internal virtual void OnHostWritten() { }

            /// <summary>The slot holding this state no longer speculates (it was retained for prefix reuse): free what
            /// only a verify window needs; a later verify allocates it again.</summary>
            /// <param name="keepInPlaceBuffers">Keep the small buffers a window that updates the state in place binds
            /// (its saved inputs and conv history, under a megabyte a layer), so the steps recorded over them replay when the
            /// slot runs again (a conversation's next turn takes its retained slot); free only what a window that keeps a
            /// state after each row needs, which can be gigabytes a slot. False frees every verify buffer.</param>
            protected internal virtual void ReleaseSpecBuffers(bool keepInPlaceBuffers) { }

            /// <summary>Bytes of the buffers only a verify window needs, which <see cref="ReleaseSpecBuffers"/> frees.</summary>
            protected internal virtual long SpecBufferBytes => 0;

            /// <summary>Counts every change of any state's graph-bound buffers (a verify buffer grown, or freed when its slot
            /// was retained or pooled). A decode step kept to advance binds the buffers it was traced with, so it is never
            /// advanced or replayed across a change: a recorded verify window had written a freed verify buffer of the
            /// pooled slot the next request took (CUDA error 700). Where recorded steps bind a slot's buffers a kept step
            /// compares the versions of its own states instead (<see cref="BindingVersion"/>).</summary>
            internal static long BindingChanges;

            /// <summary>Changes of this state's graph-bound buffers. Where recorded steps bind a slot's buffers (the CUDA
            /// executor) a kept step is checked against the versions of the states it binds alone: compared with
            /// <see cref="BindingChanges"/>, a new conversation's first verify window (its states' buffers allocated) dropped
            /// every other running request's kept steps and their recordings, which then recorded again (issue #376).</summary>
            internal long BindingVersion { get; private set; }

            /// <summary>This state's graph-bound buffers changed (<see cref="BindingVersion"/>, <see cref="BindingChanges"/>).</summary>
            protected void NoteBindingsChanged()
            {
                BindingVersion++;
                System.Threading.Interlocked.Increment(ref BindingChanges);
            }

            /// <summary>Bytes of the state's tensors (a retained slot's footprint counts them with its caches).</summary>
            protected internal virtual long StateBytes => 0;

            /// <summary>The per-op path can verify a draft window on this state: it keeps the state
            /// before the window and after each of its rows (<see cref="BeginVerify"/>).</summary>
            protected internal virtual bool SupportsVerify => false;

            /// <summary>The next multi-row step is a verify window: keep the state before it and
            /// after each of its rows until <see cref="CommitVerify"/>.</summary>
            protected internal virtual void BeginVerify()
                => throw new NotSupportedException($"{GetType().Name} cannot verify a draft window.");

            /// <summary>Keep the state after <paramref name="kept"/> rows of the window (0: before it).</summary>
            protected internal virtual void CommitVerify(int kept)
                => throw new NotSupportedException($"{GetType().Name} cannot verify a draft window.");

            public virtual void Dispose() { }
        }

        private bool[] _recurrentLayer;
        /// <summary>Layers that keep a <see cref="RecurrentState"/> per sequence: the recurrent layers, and attention layers
        /// whose blocks carry state beside their KV cache (<see cref="AttentionLayerHasState"/>).</summary>
        private bool[] _layerState;
        private bool _anyRecurrent;
        private RecurrentState[][] _recurrentPrimary;   // [layer][rank]

        /// <summary>The active cache's states give up their verify buffers, as a retained slot's do (tests).</summary>
        internal void ReleaseActiveSpecBuffersForTests()
        {
            if (_recurrentPrimary == null) return;
            foreach (RecurrentState[] layer in _recurrentPrimary)
                if (layer != null)
                    foreach (RecurrentState state in layer) state?.ReleaseSpecBuffers(keepInPlaceBuffers: false);
        }

        // ---------------------------------------------------------------- family hooks

        /// <summary>True for a layer whose token mixer is a recurrent block. Default: none.</summary>
        protected virtual bool IsRecurrentLayer(int layer) => false;

        /// <summary>True for an attention layer that also keeps a per-sequence <see cref="RecurrentState"/>
        /// (<see cref="CreateRecurrentState"/>), read and advanced by the family's own graph ops: Inkling 2's short convolutions
        /// over its K, V and block outputs. The stack then counts as recurrent (its prefix rewinds only to its length or zero,
        /// checkpoints carry the states). Default: none.</summary>
        protected virtual bool AttentionLayerHasState(int layer) => false;

        /// <summary>Whether <paramref name="layer"/> keeps a per-sequence state (a recurrent layer, or an attention layer with
        /// <see cref="AttentionLayerHasState"/>).</summary>
        protected bool LayerHasState(int layer) => _layerState != null && layer < _layerState.Length && _layerState[layer];

        /// <summary>A fresh (reset) state for <paramref name="layer"/> on <paramref name="scope"/>'s rank.</summary>
        protected virtual RecurrentState CreateRecurrentState(RankScope scope, int layer)
            => throw new NotSupportedException($"{Config.Architecture} declares recurrent layers but no recurrent state.");

        /// <summary>
        /// The recurrent mixer for one rank and one sequence: <paramref name="normed"/> is the
        /// replicated, normalized input [tokens, hidden]; the result is this rank's partial
        /// output [tokens, hidden] (the output projection is row-parallel, like attention's).
        /// Advances <paramref name="state"/> by the tokens.
        /// </summary>
        protected virtual Tensor RecurrentMixer(RankScope scope, Tensor normed, int layer, RecurrentState state)
            => throw new NotSupportedException($"{Config.Architecture} declares recurrent layers but no recurrent mixer.");

        /// <summary>True when the recurrent mixer applies the layer's input norm itself (a fused
        /// native block): it then receives the raw residual instead of the normalized input.</summary>
        protected virtual bool RecurrentMixerTakesRawInput => false;

        /// <summary>Shard a recurrent layer's weights for the stage group bound by the runtime
        /// (ModelBase sharding helpers: ShardOutputRows, ShardInputColumnGroups, ...).</summary>
        protected virtual void ShardRecurrentLayer(int layer)
            => throw new NotSupportedException($"{Config.Architecture} declares recurrent layers but cannot shard them.");

        // ---------------------------------------------------------------- state ownership

        private void DetectRecurrentLayers()
        {
            _recurrentLayer = new bool[TotalLayers];   // draft layers are attention layers
            _layerState = new bool[TotalLayers];
            for (int l = 0; l < Config.NumLayers; l++)
            {
                _recurrentLayer[l] = HasMixer(l) && IsRecurrentLayer(l);
                _layerState[l] = _recurrentLayer[l] || AttentionLayerHasState(l);
                _anyRecurrent |= _layerState[l];
            }
        }

        private void InitRecurrentStates()
        {
            if (!_anyRecurrent) return;
            _recurrentPrimary = NewRecurrentStates();
        }

        private RecurrentState[][] NewRecurrentStates()
        {
            var states = new RecurrentState[Config.NumLayers][];
            for (int l = 0; l < Config.NumLayers; l++) NewRecurrentLayer(states, l);
            return states;
        }

        /// <summary>Layer <paramref name="l"/>'s reset states, every rank's, into <paramref name="states"/>; nothing for a layer
        /// that keeps none here.</summary>
        private void NewRecurrentLayer(RecurrentState[][] states, int l)
        {
            if (!_layerState[l] || !OwnsLayer(l)) return;
            int stage = _mesh.StageOf(l);
            states[l] = new RecurrentState[_mesh.TensorParallel];
            for (int r = 0; r < _mesh.TensorParallel; r++)
                states[l][r] = CreateRecurrentState(Scope(stage, r), l);
        }

        private static void ResetStates(RecurrentState[][] states)
        {
            if (states == null) return;
            foreach (RecurrentState[] layer in states)
                if (layer != null)
                    foreach (RecurrentState s in layer) s?.Reset();
        }

        /// <summary>An additional model opt-in to batched clears of cached recurrent state.</summary>
        protected virtual bool EnableCachedStateReset => false;

        internal static bool TryResetCachedHostStates(IHostStateGraphExecutor executor, RecurrentState[][] states)
            => TryResetCachedHostStates(states, executor.TryZeroCachedHostState);

        /// <summary>A zeroing of device copies keyed by host address (<see cref="IHostStateGraphExecutor"/>).</summary>
        internal delegate bool DeviceCopyZero(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths);

        /// <summary>Every state's reset targets zeroed by <paramref name="zero"/> on their devices, then their host values cleared
        /// (the owners', in parallel) and the states' metadata reset; false (nothing changed) where a state has no targets or the
        /// zeroing declined.</summary>
        internal static unsafe bool TryResetCachedHostStates(RecurrentState[][] states, DeviceCopyZero zero)
        {
            int count = 0;
            foreach (RecurrentState[] layer in states)
            {
                if (layer == null) continue;
                if (layer is not [RecurrentState state] || state.CachedResetTargetCount == 0) return false;
                count += state.CachedResetTargetCount;
            }
            if (count == 0) return false;

            var keys = new IntPtr[count];
            var lengths = new long[count];
            int index = 0;
            foreach (RecurrentState[] layer in states)
            {
                if (layer == null) continue;
                RecurrentState state = layer[0];
                for (int i = 0; i < state.CachedResetTargetCount; i++)
                {
                    var (tensor, _) = state.CachedResetTarget(i);
                    long elements = tensor.ElementCount();
                    if (tensor.ElementType != DType.Float32 || !tensor.IsContiguous() || elements is <= 0 or > int.MaxValue)
                        return false;
                    keys[index] = TensorComputePrimitives.GetStoragePointer(tensor);
                    lengths[index++] = elements * sizeof(float);
                }
            }
            if (!zero(keys, lengths)) return false;

            var clear = new List<(int At, RecurrentState State, int Target)>(count);
            index = 0;
            foreach (RecurrentState[] layer in states)
            {
                if (layer == null) continue;
                RecurrentState state = layer[0];
                for (int i = 0; i < state.CachedResetTargetCount; i++, index++)
                    if (state.CachedResetTarget(i).ClearHost) clear.Add((index, state, i));
            }
            // The host values in parallel (GLM-5.3 Flash's 34 KDA layers hold ~150 MB): given back to the system where the state
            // resets lazily (its pages then hold no memory of the process; decision D54), else written as zeros.
            System.Threading.Tasks.Parallel.For(0, clear.Count, c =>
            {
                (int at, RecurrentState state, int target) = clear[c];
                if (!state.TryGiveBackHostBytes(target))
                    new Span<float>((void*)keys[at], (int)(lengths[at] / sizeof(float))).Clear();
            });
            foreach (RecurrentState[] layer in states)
                if (layer != null) layer[0].ResetHostMetadata();
            return true;
        }

        /// <summary>States reset by zeroing their device copies where they live (<see cref="IHostStateGraphExecutor.TryZeroDeviceCopies"/>; tests).</summary>
        internal int DeviceStateZeroResets { get; private set; }

        /// <summary>Tests: states reset as before (cleared on the host and uploaded), not zeroed on their devices.</summary>
        internal bool DeviceStateZeroDisabledForTests { get; set; }

        /// <summary><see cref="RecurrentState.ResetInPlace"/> for every state; false when any dropped its device copies.</summary>
        private bool ResetStatesInPlace(RecurrentState[][] states)
        {
            bool kept = true;
            if (states == null) return kept;
            if (Mesh.IsSingleDevice && LayerSplitGroup == null && GraphExecutor is IHostStateGraphExecutor executor
                && executor.CanZeroCachedHostState(EnableCachedStateReset) && TryResetCachedHostStates(executor, states))
                return true;
            // Each device's copies zeroed where they live (a layer split's stages too: the backend's own memset), the host values
            // cleared beside them: nothing uploaded. A ggml layer split had cleared and uploaded every state whole for each new
            // request, ~25 ms of GLM-5.3 Flash's prompt step on ggml_cuda over four A40s and 60-88 ms on ggml_vulkan (design §7.9).
            // A node of a multi-node pipeline as graphs keeps its local stages' copies in its own process's caches as a local
            // layer split does: its states too (S10b D94: GLM-5.3 Flash over two nodes of two A40s, 24-60 ms of every request's
            // slot on each node, the driver waiting for the slower).
            if (!DeviceStateZeroDisabledForTests && (LayerSplitGroup == null || RunsNodeGraphs) && GraphExecutor is IHostStateGraphExecutor zeroing
                && TryResetCachedHostStates(states, zeroing.TryZeroDeviceCopies))
            {
                DeviceStateZeroResets++;
                return true;
            }
            foreach (RecurrentState[] layer in states)
                if (layer != null)
                    foreach (RecurrentState s in layer)
                        if (s != null) kept &= s.ResetInPlace();
            return kept;
        }

        private static void DisposeStates(RecurrentState[][] states)
        {
            if (states == null) return;
            foreach (RecurrentState[] layer in states)
                if (layer != null)
                    foreach (RecurrentState s in layer) s?.Dispose();
        }

        /// <summary>A batched sequence's states, created reset on first sight and reset again
        /// when the engine (re)starts it from token zero. Resolved once per batch, before any
        /// layer runs.</summary>
        private void ResetRecurrentPrimary() => ResetStates(_recurrentPrimary);

        private void DisposeRecurrentStates()
        {
            DisposeStates(_recurrentPrimary);
            _recurrentPrimary = null;
        }

        // ---------------------------------------------------------------- the mixer branch

        /// <summary>
        /// The token mixer of one layer on one rank: attention, or the family's recurrent block
        /// - run once per sequence of a paged batch, each with its own state.
        /// </summary>
        private Tensor Mixer(RankScope scope, Tensor normed, int layer, TokenPositions positions, SlotBatch batch)
        {
            if (!_recurrentLayer[layer])
                return Attention(scope, normed, layer, positions, batch);
            if (batch == null)
                return RecurrentMixer(scope, normed, layer, _recurrentPrimary[layer][scope.Rank]);

            int tokens = (int)normed.Sizes[0];
            var output = new Tensor(scope.Allocator, DType.Float32, tokens, Config.HiddenSize);
            for (int s = 0; s < batch.NumSequences; s++)
            {
                int start = batch.QueryStart[s];
                int count = batch.Counts[s];
                RecurrentState state = batch.Slots[s].Recurrent[layer][scope.Rank];
                using Tensor rowsView = normed.Narrow(0, start, count);
                using Tensor rows = Ops.NewContiguous(rowsView);
                using Tensor part = RecurrentMixer(scope, rows, layer, state);
                using Tensor dst = output.Narrow(0, start, count);
                Ops.Copy(dst, part);
            }
            return output;
        }

        // ---------------------------------------------------------------- truncation

        /// <summary>
        /// Whether every per-sequence state of the stack still serves a rewind from <paramref name="cached"/> positions to
        /// <paramref name="target"/> (0 &lt; target &lt; cached): a state that holds what each position wrote where it can be
        /// found again (DeepSeek's compressor windows, addressed by position) is the state at <paramref name="target"/> while no
        /// later position overwrote what the rows after it read. Default: no (a recurrence summarizes every token, so its
        /// stack rewinds only to its length or to zero, or through a checkpoint). The K/V rings are checked beside it
        /// (<see cref="RingsKeepTruncation"/>).
        /// </summary>
        protected virtual bool LayerStatesKeepTruncation(int cached, int target) => false;

        /// <summary>The family's per-sequence states are addressed by position and rewind within
        /// <see cref="LayerStatesKeepTruncation"/>'s reach (DeepSeek's compressor rings): the prefix cache may then truncate a
        /// cached conversation where the model says it can (TruncationKind.ModelDecides: the rings, the states and a row
        /// replay's skipped spans decide), as an attention-only stack's. Default: no (a recurrence rewinds only to its length,
        /// to zero, or through a checkpoint).</summary>
        protected virtual bool StatesRewindByPosition => false;

        /// <summary>A verify window keeps each per-sequence state before and after its rows (the accept count then selects the
        /// kept prefix's): a recurrence's states. States addressed by position (<see cref="StatesRewindByPosition"/>: DeepSeek's
        /// compressor rings and Engram history) keep every row's by position, so a verify's kept prefix is a position rewind,
        /// as an attention-only stack's.</summary>
        private bool VerifyKeepsStateWindows => _anyRecurrent && !StatesRewindByPosition;

        /// <summary>Whether a stack with per-sequence states rewinds from <paramref name="cached"/> to <paramref name="target"/>, its
        /// rows written up to <paramref name="reached"/> (<see cref="Slot.Reached"/>).</summary>
        private bool StatesKeepTruncation(int cached, int target, int reached)
            => target == cached || target == 0 || (target > 0 && target < cached && LayerStatesKeepTruncation(Math.Max(cached, reached), target));

        public override bool CanTruncateKVCache(int cachedTokenCount, int targetTokenCount)
            => (targetTokenCount == cachedTokenCount || !ReplaySkipBlocks(_replaySkipped, targetTokenCount))
               && CanTruncateKVCacheOf(cachedTokenCount, targetTokenCount, cachedTokenCount == _cacheSeqLen ? ActiveReached : cachedTokenCount);

        /// <summary><see cref="CanTruncateKVCache"/> of a slot the active fields do not hold (a retained conversation, the primary
        /// a bound request set aside): its own skipped spans.</summary>
        private bool CanTruncateSlot(Slot slot, int cachedTokenCount, int targetTokenCount)
            => (targetTokenCount == cachedTokenCount || !ReplaySkipBlocks(slot.ReplaySkipped, targetTokenCount))
               && CanTruncateKVCacheOf(cachedTokenCount, targetTokenCount, slot.Reached);

        private bool CanTruncateKVCacheOf(int cachedTokenCount, int targetTokenCount, int reached)
        {
            bool rings = targetTokenCount == cachedTokenCount || RingsKeepTruncation(Math.Max(cachedTokenCount, reached), targetTokenCount);
            return _anyRecurrent
                ? StatesKeepTruncation(cachedTokenCount, targetTokenCount, reached)
                  && (targetTokenCount == cachedTokenCount || targetTokenCount == 0
                      || (base.CanTruncateKVCache(cachedTokenCount, targetTokenCount) && rings))
                : base.CanTruncateKVCache(cachedTokenCount, targetTokenCount) && rings;
        }

        protected override bool TryTruncateKVCacheCore(int tokenCount)
        {
            if (_anyRecurrent && !StatesKeepTruncation(_cacheSeqLen, tokenCount, ActiveReached))
                return false;
            // A sliding-window ring that overwrote the positions the next row's window reads cannot rewind there.
            if (tokenCount != _cacheSeqLen && !RingsKeepTruncation(ActiveReached, tokenCount))
                return false;
            // A row replay's skipped positions the next row's window would read: the caller prefills again.
            if (tokenCount != _cacheSeqLen && ReplaySkipBlocks(_replaySkipped, tokenCount))
                return false;
            TruncateKVCacheCore(tokenCount);
            return true;
        }
    }
}
