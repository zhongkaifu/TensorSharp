// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.GGML;

using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// Qwen 3.5 in whole-forward graphs: per-head QK-norm before the partial NeoX rotary, and the
    /// Gated DeltaNet as graph nodes over each sequence's slot state - the packed in-projection
    /// [qkv | z | beta | alpha] for every row at once, then per sequence the causal conv window,
    /// SiLU, Q/K L2-norm, ggml's gated delta rule (value head h reads key head h mod nK) and the
    /// gated RMSNorm, with the conv window and the delta state written back in place.
    /// </summary>
    public partial class Qwen35RuntimeModel
    {
        protected override RotarySpec GraphRotary => _rotary;

        protected override bool RecurrentMixerLowers => TensorRecurrence && (ShardDegree == 1 || RankGraphs);

        /// <summary>The mixer traces one rank's heads (its sharded projections, per-rank constants and states).</summary>
        protected override bool RanksLower => true;

        /// <summary>Qwen 3.5's fused decode measured +8% decode with ggml-metal's reordering (A3B).</summary>
        protected override bool GraphConcurrencyReorder => true;

        /// <summary>ggml-metal's gated delta rule finishes reading a head's state before writing it, so a
        /// decode row may update the state in place (Qwen35Model's fused decode relies on the same);
        /// unified memory makes the backing and the state view the same bytes for every binding.
        /// Elsewhere the new state is copied.</summary>
        private bool InPlaceRecurrentState => GraphExecutor?.Capabilities.InPlaceStateAlias == true;

        /// <summary>The recurrence binds its states as leaves and adds no inputs; attention and the experts (a host
        /// seam's parameters are its layer) follow positions through the step's standard inputs only.</summary>
        protected override bool DecodeStepsAdvance => true;

        protected override void EmitQueryKey(GraphStep step, int layer, ref int q, ref int k)
        {
            q = step.Rope(step.RmsNorm(q, LayerName(layer, "attn_q_norm.weight")), _rotary);
            k = step.Rope(step.RmsNorm(k, LayerName(layer, "attn_k_norm.weight")), _rotary);
        }

        protected override StepAttentionPrep? StepAttentionPrepOf(int layer)
            => new(LayerName(layer, "attn_q_norm.weight"), LayerName(layer, "attn_k_norm.weight"), _rotary);

        /// <summary>Tests: a step's query/key prep and cache writes run as their ops, not as a
        /// <see cref="GraphFusion.AttentionPrep"/> region.</summary>
        internal bool AttentionPrepRegionDisabledForTests { get; set; }

        /// <summary>
        /// A step's query/key prep (<see cref="EmitQueryKey"/>'s norms and rotary on the copies of q and k) and its K/V cache writes
        /// as one region (<see cref="GraphFusion.AttentionPrep"/>), which an executor may run as one kernel (direct CUDA, on the
        /// direct engines' ts_q35_attn_prep / ts_q4e_attn_prep layout), decode rows, verify windows and prompt chunks alike. The ops
        /// are about seven launches a layer and step - the queries' copy out of the gated projection, the two weighted norms, the
        /// two rotaries and the two cache writes, a prompt chunk's after copies that regroup K and V head-first: for a decode token
        /// of Qwen3.8 Flash Next's 12 attention layers ~170 us on an A40 (UD-Q2_K_XL, short context) where the engine's one kernel
        /// took 36; over a 4K prompt of Qwen3.8-27B on an RTX PRO 4000 the norms, rotaries, strided copies and cache writes took
        /// ~28 ms (with the layers' other norms and copies) where the engine's kernel took 10.6. Text positions only (a media step's
        /// rotary is multi-axis), and F16 or F32 caches, the ones the kernel writes: a declined region runs its ops with each norm's
        /// weight a product of its own, a launch more than the step without the region. A q8_0 cache's too where the executor
        /// takes q8_0 in its own kernels alone (direct CUDA, whose prep kernel quantizes the rows as its row writes do); an
        /// executor that takes block caches in every view (GGML) keeps the graphs it ran.
        /// </summary>
        protected override bool TakesAttentionPrep(GraphStep step, int layer)
            => !AttentionPrepRegionDisabledForTests && step.PositionTable < 0 && step.Positions >= 0 && _rotary != null
               && (KvCacheGraphType is GraphFormat.F16 or GraphFormat.F32
                   || (KvCacheGraphType == GraphFormat.Q8_0 && GraphExecutor is { Capabilities.QuantizedKvCache: false }));

        protected override void BeginAttentionPrep(GraphStep step, int layer, in AttentionPrepOperands prep)
        {
            RotarySpec rope = _rotary;
            int[] further = prep.Further ?? Array.Empty<int>();
            var srcs = new int[9 + further.Length];
            new[]
            {
                prep.Queries, prep.Keys, prep.Values, step.Weight(LayerName(layer, "attn_q_norm.weight")),
                step.Weight(LayerName(layer, "attn_k_norm.weight")), prep.KCache, prep.VCache, step.Positions, prep.Rows,
            }.CopyTo(srcs, 0);
            further.CopyTo(srcs, 9);
            step.BeginFused(GraphFusion.AttentionPrep, srcs,
                stackalloc long[]
                {
                    prep.Heads, prep.KvHeads, prep.HeadDim, prep.ValueDim, rope.Dims, rope.NeoX ? 2 : 0, rope.OriginalContext,
                    further.Length == 0 && AttentionReadsQueriesAlone(step, layer) ? 1 : 0,
                },
                stackalloc[] { Config.Eps, rope.FreqBase, rope.FreqScale, rope.ExtFactor, rope.AttnFactor, rope.BetaFast, rope.BetaSlow });
        }

        /// <summary>Whether only the attention reads <paramref name="layer"/>'s rotated queries in this step, through its head-major
        /// view (an executor may then lay them out so; <see cref="GraphFusion.AttentionPrep"/>); a family whose region reads them as
        /// rows says no there.</summary>
        protected virtual bool AttentionReadsQueriesAlone(GraphStep step, int layer) => true;

        // Commit programs replay per (verify buffer, kept, rows): only copies, no inputs.
        private readonly System.Collections.Generic.Dictionary<(IntPtr, int, int), IGraphPlan> _commitGraphs = new();
        private List<ResidentF32StateCopy> _residentCommitCopies;
        private readonly List<DeltaNetWindowCommit> _windowCommits = [];

        internal int InjectedRecurrentCommitAllocationFailures { get; set; }

        /// <summary>Tests: a verify's commit runs its programs, not one of the executor's own calls.</summary>
        internal bool ResidentStateCommitDisabledForTests { get; set; }
        internal int ResidentStateCommitBatches { get; private set; }

        /// <summary>Whether a verify's commit copies the kept rows' states in one executor call (TryCommitRecurrentBatch) where the
        /// executor can (ggml_cuda), instead of the per-layer commit graph. The commit graph's copies are a different program at
        /// every kept count, re-captured at each commit: Qwen3.5-4B's DFlash verifies on an A40 spent 1.3-2.2 ms a commit in it,
        /// most of it host time with the device idle. Both take the same bytes (ResidentSnapshotCommitMatchesThePerSlotGraphs).</summary>
        protected virtual bool UsesResidentStateCommit => true;

        /// <summary>Whether windows that left their states to the commit (<see cref="DeviceGdnState.WindowInPlace"/>) are committed by
        /// the executor's own call, not by a program for every sequence, width and kept count.</summary>
        private protected bool CommitsWindowsDirectly => InPlaceRecurrentState && TensorRecurrence && Mesh.IsSingleDevice && !RankGraphs && LayerSplitGroup == null
            && !CommitRegionDisabledForTests && !ResidentStateCommitDisabledForTests && InjectedRecurrentCommitAllocationFailures == 0
            && GraphExecutor is IHostStateGraphExecutor { CanCommitDeltaNetWindows: true };

        /// <summary>Adds the window a sequence ran over one recurrent layer to those that <see cref="RunWindowCommits"/> commits; false
        /// where it is none of the executor's to commit.</summary>
        private bool AddWindowCommit(RecurrentState recurrent, int kept, int rows)
        {
            if (recurrent is not DeviceGdnState { Verifying: false, ConvHistory: not null, SavedInputs: not null } state || !state.WindowInPlace(rows)
                || state.VHeads != _numVHeads || state.GateFloatsPerRow != state.VHeads || state.ConvRows != _convKernel - 1)
                return false;
            _windowCommits.Add(new(StateIdentity(state.Conv), StateIdentity(state.Backing), StateIdentity(state.SavedInputs), StateIdentity(state.ConvHistory),
                state.StateOffset * sizeof(float), rows, state.SavedInputRows, kept));
            AddResidentCommitExtras(_residentCommitCopies ??= [], state, kept);
            return true;
        }

        /// <summary>Commits the windows added since the last call; false, with nothing written, where the commit programs have to.</summary>
        private bool RunWindowCommits()
            => _windowCommits.Count > 0 && ((IHostStateGraphExecutor)GraphExecutor).TryCommitDeltaNetWindows(
                new(_headKDim, _numKHeads, _headVDim, _numVHeads, _convKernel), CollectionsMarshal.AsSpan(_windowCommits),
                CollectionsMarshal.AsSpan(_residentCommitCopies), wait: QueuedCommitsDisabledForTests);

        private void ForgetWindowCommits()
        {
            _windowCommits.Clear();
            _residentCommitCopies?.Clear();
        }

        private bool TryCommitWindows(ReadOnlySpan<Slot> slots, ReadOnlySpan<int> kept)
        {
            try
            {
                for (int s = 0; s < slots.Length; s++)
                    for (int layer = 0; slots[s].VerifyRows > 1 && layer < Config.NumLayers; layer++)
                        if (_isRecurrent[layer] && OwnsLayer(layer) && !AddWindowCommit(slots[s].Recurrent?[layer]?[0], kept[s], slots[s].VerifyRows))
                            return false;
                if (!RunWindowCommits()) return false;
                CommitHostVerifyStates(slots, kept);
                return true;
            }
            finally { ForgetWindowCommits(); }
        }

        private void CommitHostVerifyStates(ReadOnlySpan<Slot> slots, ReadOnlySpan<int> kept)
        {
            for (int s = 0; s < slots.Length; s++)
                if (slots[s].VerifyRows > 1)
                    foreach (RecurrentState[] layer in slots[s].Recurrent)
                        if (layer?[0] is { } state) CommitHostVerifyState(state, kept[s]);
        }

        private protected override bool TryCommitRecurrentBatch(ReadOnlySpan<Slot> slots, ReadOnlySpan<int> kept, int[][] paths)
        {
            if (paths != null) return false;
            if (CommitsWindowsDirectly) return TryCommitWindows(slots, kept);
            if (!UsesResidentStateCommit || !TensorRecurrence || !Mesh.IsSingleDevice || RankGraphs || LayerSplitGroup != null || InPlaceRecurrentState
                || ResidentStateCommitDisabledForTests || InjectedRecurrentCommitAllocationFailures > 0
                || GraphExecutor is not IHostStateGraphExecutor { CanCopyResidentF32State: true } executor)
                return false;

            // A verify has already materialized the recurrent snapshots. The scheduler's different keep lengths
            // select byte ranges of those same buffers, rather than specializing a commit graph for each length.
            const long f = sizeof(float);
            var copies = _residentCommitCopies ??= new List<ResidentF32StateCopy>();
            try
            {
                for (int s = 0; s < slots.Length; s++)
                {
                    int rows = slots[s].VerifyRows;
                    if (rows <= 1) continue;
                    for (int layer = 0; layer < Config.NumLayers; layer++)
                    {
                        if (!_isRecurrent[layer] || !OwnsLayer(layer)) continue;
                        if (slots[s].Recurrent?[layer]?[0] is not DeviceGdnState { Verifying: false } state
                            || state.ConvHistory == null || state.Verify == null || state.WindowInPlace(rows))
                            return false;
                        long stateBytes = state.StateFloats * f;
                        copies.Add(new(state.Verify, state.Ssm, SnapshotOffset(state, kept[s], rows) * f, 0,
                            stateBytes, 1, stateBytes, stateBytes));
                        long convBytes = state.ConvRows * f;
                        copies.Add(new(state.ConvHistory, state.Conv, kept[s] * f, 0,
                            convBytes, state.Channels, (state.ConvRows + rows) * f, convBytes));
                        AddResidentCommitExtras(copies, state, kept[s]);
                    }
                }
                if (copies.Count == 0 || !executor.TryCopyResidentF32State(CollectionsMarshal.AsSpan(copies))) return false;
                CommitHostVerifyStates(slots, kept);
                ResidentStateCommitBatches++;
                return true;
            }
            finally { copies.Clear(); }
        }

        protected override void OnGraphCacheCleared() => DropCommitGraphs();

        private void DropCommitGraphs()
        {
            foreach (IGraphPlan g in _commitGraphs.Values) g.Dispose();
            _commitGraphs.Clear();
        }

        /// <summary>Tests: the commit programs kept (<see cref="RunRecurrentCommitGraph"/>).</summary>
        internal int CommitGraphsForTests => _commitGraphs.Count;

        /// <summary>Set the active request's recurrent states to those after <paramref name="kept"/> rows of
        /// the last <paramref name="rows"/>-row verify, from its verify buffers (0 rows: the live state is
        /// still the one before the window).</summary>
        protected override void CommitRecurrentPrefix(int kept, int rows)
        {
            // The per-op path's states keep their own window (a multi-node pipeline verifies per op).
            if (!TensorRecurrence || PerOpVerifyOpen())
            {
                base.CommitRecurrentPrefix(kept, rows);
                return;
            }
            CommitHostVerify(kept, rows);
            // A window left the live states (and conv windows) as they were before it: none kept, nothing to set.
            if (kept == 0) return;
            if (CommitsWindowsDirectly)
            {
                try
                {
                    bool taken = true;
                    for (int layer = 0; taken && layer < Config.NumLayers; layer++)
                        taken = !_isRecurrent[layer] || !OwnsLayer(layer) || AddWindowCommit(ActiveRecurrentState(layer), kept, rows);
                    if (taken && RunWindowCommits()) return;
                }
                finally { ForgetWindowCommits(); }
            }
            // One commit graph per pipeline stage and tensor-parallel rank: each binds its own device's states (a rank's
            // hold its share of the heads).
            for (int stage = 0; stage < Mesh.Stages; stage++)
            for (int rank = 0; rank < Mesh.TensorParallel; rank++)
            {
                IntPtr key = IntPtr.Zero;
                for (int layer = 0; layer < Config.NumLayers && key == IntPtr.Zero; layer++)
                    if (_isRecurrent[layer] && OwnsLayer(layer) && Mesh.StageOf(layer) == stage
                        && ActiveRecurrentState(layer, rank) is DeviceGdnState first && first.CommitSource(rows) is { } source)
                        key = StateIdentity(source);
                if (key == IntPtr.Zero) continue;
                EnterGraphStage(stage);
                try
                {
                    try { RunRecurrentCommitGraph(key, kept, rows, stage, rank); }
                    catch (InvalidOperationException ex) when (_backend == BackendType.GgmlCuda
                        && Mesh.IsSingleDevice && IsGraphAllocationFailure(ex))
                    {
                        // The allocation guard fails before the commit graph writes state. The live slot still
                        // owns its verify buffers. Reclaim scratch and rebuild this graph over the same rows.
                        FreeGraphMemory();
                        RunRecurrentCommitGraph(key, kept, rows, stage, rank);
                    }
                }
                finally
                {
                    EnterGraphStage(0);
                }
            }
        }

        private void RunRecurrentCommitGraph(IntPtr key, int kept, int rows, int stage, int rank)
        {
            if (!_commitGraphs.TryGetValue((key, kept, rows), out IGraphPlan g))
            {
                g = CompileForDevice(BuildCommitProgram(kept, rows, stage, rank), stage, rank);
                _commitGraphs[(key, kept, rows)] = g;
            }
            if (InjectedRecurrentCommitAllocationFailures > 0)
            {
                InjectedRecurrentCommitAllocationFailures--;
                throw new InvalidOperationException($"{Config.Architecture} recurrent-state commit failed: graph builder: failed to allocate the graph's compute memory. (injected)");
            }
            // The states are read on the host through HostPointer alone, which waits for work still queued on them.
            bool ran = QueuedCommitsDisabledForTests ? g.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty) : g.RunQueued();
            if (!ran)
                throw new InvalidOperationException($"{Config.Architecture} recurrent-state commit failed: {g.LastError}");
        }

        /// <summary>A per-op verify window is open on the active request's states (they settle it themselves).</summary>
        private bool PerOpVerifyOpen()
        {
            foreach (RecurrentState state in ActiveRecurrentStates())
                if (state is DeviceGdnState { Verifying: true }) return true;
            return false;
        }

        /// <summary>
        /// The commit of a <paramref name="rows"/>-row window that kept <paramref name="kept"/> (at least one) rows, over the stage's
        /// (the rank's) recurrent states: per layer the state after the kept rows (stepped again on the live state, or copied
        /// from the window's) and the conv window after them. Where the layers' shapes agree the ops are one region
        /// (<see cref="GraphFusion.DeltaNetCommit"/>), which an executor may run as a few launches for every layer (direct CUDA):
        /// the ops are about fifteen nodes a layer, 1.1 ms of host time a verify step of Qwen3.8-27B's 48 recurrent layers.
        /// </summary>
        private GraphProgram BuildCommitProgram(int kept, int rows, int stage, int rank)
        {
            var g = new GraphProgramBuilder(record: true);
            var layers = new System.Collections.Generic.List<(int Layer, DeviceGdnState State)>();
            for (int layer = 0; layer < Config.NumLayers; layer++)
                if (_isRecurrent[layer] && OwnsLayer(layer) && Mesh.StageOf(layer) == stage
                    && ActiveRecurrentState(layer, rank) is DeviceGdnState state && state.CommitSource(rows) != null)
                    layers.Add((layer, state));
            int n = layers.Count;
            if (n == 0) return g.ToProgram(replayable: true, reorder: false);

            // Every layer's leaves come first (the region's inputs, five a layer), then its ops.
            var plan = new CommitLayer[n];
            var inputs = new int[5 * n];
            var ip = new long[8 + 3 * n];
            DeviceGdnState first = layers[0].State;
            int dk = _headKDim, dv = _headVDim;
            int KeyHeads(DeviceGdnState s) => (int)((s.Channels - (long)s.VHeads * dv) / (2L * dk));
            bool region = dk == dv && !CommitRegionDisabledForTests;
            for (int i = 0; i < n; i++)
            {
                DeviceGdnState state = layers[i].State;
                plan[i] = CommitLayerOf(g, state, kept, rows);
                region &= state.VHeads == first.VHeads && KeyHeads(state) == KeyHeads(first) && state.BackingRows == first.BackingRows
                    && state.ConvRows == first.ConvRows && state.Channels == first.Channels && !state.ReplaysVerifyPrefix;
                CommitLayer c = plan[i];
                inputs[5 * i] = c.Source;
                inputs[5 * i + 1] = c.Target;
                inputs[5 * i + 2] = c.Inputs;
                inputs[5 * i + 3] = c.History;
                inputs[5 * i + 4] = c.Conv;
                ip[8 + 3 * i] = c.Steps;
                ip[9 + 3 * i] = c.From;
                ip[10 + 3 * i] = c.To;
            }
            ip[0] = dk;
            ip[1] = first.VHeads;
            ip[2] = KeyHeads(first);
            ip[3] = first.BackingRows;
            ip[4] = first.ConvRows;
            ip[5] = first.Channels;
            ip[6] = first.ConvRows + rows;   // the window wrote its conv inputs at its own pitch (convRows + rows a channel)
            ip[7] = kept;

            if (region) g.BeginFused(GraphFusion.DeltaNetCommit, inputs, ip);
            int last = -1;
            for (int i = 0; i < n; i++)
            {
                last = EmitCommitLayer(g, layers[i].State, plan[i], kept, rows);
                if (region) DeltaNetCommitRegionLayers++;
            }
            if (region) g.EndFused(stackalloc[] { last });
            foreach ((int layer, DeviceGdnState state) in layers) EmitCommitExtras(g, layer, state, kept, rows);
            return g.ToProgram(replayable: true, reorder: false);
        }

        /// <summary>A layer's part of a commit: its leaves (<see cref="Source"/> .. <see cref="Conv"/>, the history's leaf standing
        /// in for those the layer does not read) and the state's work - <see cref="Steps"/> rows stepped again from the source,
        /// 0 the source's state taken, -1 none - from <see cref="From"/> floats into the source to <see cref="To"/> floats into
        /// the target (see <see cref="GraphFusion.DeltaNetCommit"/>).</summary>
        private readonly record struct CommitLayer(int Source, int Target, int Inputs, int History, int Conv, long Steps, long From, long To);

        private CommitLayer CommitLayerOf(GraphProgramBuilder g, DeviceGdnState state, int kept, int rows)
        {
            long stateFloats = state.StateFloats;
            int cap = state.SnapshotCapacity, convRows = state.ConvRows, channels = state.Channels;
            int history = GraphLeaf(g, state.ConvHistory, convRows + cap, channels);
            int conv = GraphLeaf(g, state.Conv, convRows, channels);
            if (state.ReplaysVerifyPrefix)
            {
                int live = GraphLeaf(g, state.Ssm, _headKDim, _headVDim, state.VHeads);
                int saved = GraphLeaf(g, state.SavedInputs, state.SavedInputFloats);
                return new CommitLayer(live, live, saved, history, conv, -1, 0, 0);
            }
            if (state.WindowInPlace(rows))
            {
                // The window left the live state as it was and saved its inputs: the kept rows step again on that state, in
                // place in the backing ([kept rows' outputs | state] ends on the state).
                int backing = GraphLeaf(g, state.Backing, state.StateOffset + stateFloats);
                int inputs = GraphLeaf(g, state.SavedInputs, state.SavedInputFloats);
                return new CommitLayer(backing, backing, inputs, history, conv, kept, state.StateOffset,
                    (state.BackingRows - kept) * state.RowFloats);
            }
            // Result layout [rows' outputs | state after the last row | state 1 row before | ...].
            int verify = GraphLeaf(g, state.Verify, cap * (state.RowFloats + stateFloats));
            long from = SnapshotOffset(state, kept, rows);
            return InPlaceRecurrentState
                ? new CommitLayer(verify, GraphLeaf(g, state.Backing, state.StateOffset + stateFloats), verify, history, conv, 0, from, state.StateOffset)
                : new CommitLayer(verify, GraphLeaf(g, state.Ssm, _headKDim, _headVDim, state.Ssm.Sizes[0]), verify, history, conv, 0, from, 0);
        }

        private static long SnapshotOffset(DeviceGdnState state, int kept, int rows)
            => state.RowFloats * rows + (rows - kept) * state.StateFloats;

        /// <summary>A layer's commit ops over its leaves; returns the conv window's write.</summary>
        private int EmitCommitLayer(GraphProgramBuilder g, DeviceGdnState state, in CommitLayer c, int kept, int rows)
        {
            const long f = sizeof(float);
            long stateFloats = state.StateFloats, stateBytes = stateFloats * f;
            int convRows = state.ConvRows, channels = state.Channels;
            if (state.ReplaysVerifyPrefix)
            {
                var (q, k, v, gate, beta) = ReadSavedVerifyInputs(g, state, kept, c.Inputs);
                // Two output slots select the same CUDA recurrence family as the snapshotting verify.
                int gdn = g.Op(GraphOp.GatedDeltaNet, stackalloc[] { q, k, v, gate, beta, c.Target }, stackalloc long[] { 2 });
                int newest = g.Op(GraphOp.View, stackalloc[] { gdn },
                    stackalloc long[] { 1, stateFloats, 1, 1, 1, stateBytes, 0, 0, kept * state.RowFloats * f });
                g.Effect(g.Op(GraphOp.Cpy, newest, g.Op(GraphOp.Reshape, stackalloc[] { c.Target }, stackalloc long[] { stateFloats })));
            }
            else if (state.WindowInPlace(rows))
                EmitWindowRestep(g, state, kept, c.Target, c.Inputs);
            else
            {
                int source = g.Op(GraphOp.View, stackalloc[] { c.Source }, stackalloc long[] { 1, stateFloats, 1, 1, 1, stateBytes, 0, 0, c.From * f });
                int target = InPlaceRecurrentState
                    ? g.Op(GraphOp.View, stackalloc[] { c.Target }, stackalloc long[] { 1, stateFloats, 1, 1, 1, stateBytes, 0, 0, c.To * f })
                    : g.Op(GraphOp.Reshape, stackalloc[] { c.Target }, stackalloc long[] { stateFloats });
                g.Effect(g.Op(GraphOp.Cpy, source, target));
            }
            // The window wrote its conv inputs at its own pitch (convRows + rows a channel).
            long histPitch = convRows + rows;
            int window = g.Op(GraphOp.View, stackalloc[] { c.History },
                stackalloc long[] { 2, convRows, channels, 1, 1, histPitch * f, 0, 0, kept * f });
            int write = g.Op(GraphOp.Cpy, window, c.Conv);
            g.Effect(write);
            return write;
        }

        /// <summary>
        /// The state after <paramref name="kept"/> (at least one) rows of a window that left it as it was: the recurrence over
        /// the kept rows' saved inputs on the live state, on the decode rows' kernels (the window's rounding), its result in
        /// place in the backing - [kept rows' outputs | state] ends on the state it read.
        /// </summary>
        private void EmitWindowRestep(GraphProgramBuilder g, DeviceGdnState state, int kept, int backing, int inputs)
        {
            const long f = sizeof(float);
            int dk = _headKDim, dv = _headVDim, vHeads = state.VHeads, rows = state.BackingRows;
            long stateFloats = state.StateFloats;
            int before = g.Op(GraphOp.View, stackalloc[] { backing },
                stackalloc long[] { 4, dk, dv, vHeads, 1, dk * f, dk * dv * f, stateFloats * f, state.StateOffset * f });
            var (q, k, v, gate, beta) = ReadSavedVerifyInputs(g, state, kept, inputs);
            int gdn = g.Op(GraphOp.GatedDeltaNet, stackalloc[] { q, k, v, gate, beta, before }, stackalloc long[] { 1, 0, 1 });
            long total = state.RowFloats * kept + stateFloats, at = (rows - kept) * state.RowFloats * f;
            int fallback = g.Op(GraphOp.Cpy,
                g.Op(GraphOp.View, stackalloc[] { gdn }, stackalloc long[] { 1, total, 1, 1, 1, total * f, 0, 0, 0 }),
                g.Op(GraphOp.View, stackalloc[] { backing }, stackalloc long[] { 1, total, 1, 1, 1, total * f, 0, 0, at }));
            g.Alias(gdn, backing, at, fallback);
        }

        private (int Q, int K, int V, int Gate, int Beta) ReadSavedVerifyInputs(GraphProgramBuilder g, DeviceGdnState state, int kept, int inputs)
        {
            const long f = sizeof(float);
            int dk = _headKDim, dv = _headVDim, vHeads = state.VHeads, rows = state.SavedInputRows;
            int kHeads = (int)((state.Channels - (long)vHeads * dv) / (2L * dk));
            long qkBytes = (long)rows * kHeads * dk * f, vBytes = (long)rows * vHeads * dv * f, gateBytes = (long)rows * vHeads * f;
            int Region(long width, long heads, long offset) => g.Op(GraphOp.View, stackalloc[] { inputs },
                stackalloc long[] { 4, width, heads, kept, 1, width * f, width * heads * f, width * heads * kept * f, offset });
            return (Region(dk, kHeads, 0), Region(dk, kHeads, qkBytes), Region(dv, vHeads, 2 * qkBytes),
                Region(1, vHeads, 2 * qkBytes + vBytes), Region(1, vHeads, 2 * qkBytes + vBytes + gateBytes));
        }

        /// <summary>Tests: commits run as their ops, not as a <see cref="GraphFusion.DeltaNetCommit"/> region.</summary>
        internal bool CommitRegionDisabledForTests { get; set; }

        /// <summary>Tests: every commit is waited for (<see cref="IGraphPlan.RunQueued"/> otherwise).</summary>
        internal bool QueuedCommitsDisabledForTests { get; set; }

        /// <summary>Tests: layers whose commit ops a compiled commit program put in a <see cref="GraphFusion.DeltaNetCommit"/>
        /// region.</summary>
        internal int DeltaNetCommitRegionLayers { get; private set; }

        /// <summary>Tests: the rows the active request's first recurrent state keeps in front of its state (above one, its
        /// verify windows leave the state as it was and the commit steps their kept rows on it); 0 without one.</summary>
        internal int WindowStateRowsForTests
        {
            get
            {
                foreach (RecurrentState state in ActiveRecurrentStates())
                    if (state is DeviceGdnState gdn) return gdn.BackingRows;
                return 0;
            }
        }

        /// <summary>Settle a family's host-side state after the active request kept part of a verify window.</summary>
        protected virtual void CommitHostVerify(int kept, int rows)
        {
            foreach (RecurrentState state in ActiveRecurrentStates()) CommitHostVerifyState(state, kept);
        }

        /// <summary>Settle one host-side state after a verify kept <paramref name="kept"/> rows (0 keeps the prior state).</summary>
        protected virtual void CommitHostVerifyState(RecurrentState state, int kept) { }

        /// <summary>What else the commit program copies for a layer's state (a family's extra histories).</summary>
        protected virtual void EmitCommitExtras(GraphProgramBuilder g, int layer, DeviceGdnState state, int kept, int rows) { }

        protected virtual void AddResidentCommitExtras(List<ResidentF32StateCopy> copies, DeviceGdnState state, int kept) { }

        protected int GraphLeaf(GraphProgramBuilder g, Tensor t, params long[] ne)
            => g.Leaf(GraphLeafRole.State, GraphFormat.F32, ne, StateIdentity(t), t.Storage.ByteLength, handle: t);

        /// <summary>A state tensor's bytes where the executor binds host memory, else a stable identity.</summary>
        private IntPtr StateIdentity(Tensor t) => GraphExecutor.Capabilities.BindsHostPointers
            ? TensorComputePrimitives.GetStoragePointer(t)
            : GraphIdentity.Of(t.Storage, t.StorageOffset);

        /// <summary>Tests: a step's delta-net mixers are emitted as on an executor without an operation for a whole one, not as
        /// regions (<see cref="GraphFusion.DeltaNetStep"/>).</summary>
        internal bool DeltaNetStepRegionsDisabledForTests { get; set; }

        /// <summary>Tests: a batched verify's sequences' scans run each in place, not as one region
        /// (<see cref="GraphFusion.DeltaNetScans"/>).</summary>
        internal bool DeltaNetScanRegionsDisabledForTests { get; set; }

        /// <summary>Tests: a batched verify's sequences' delta-rule preps and gated norms run each in its own region, not as one
        /// region a layer (<see cref="GraphFusion.DeltaNetPreps"/>, <see cref="GraphFusion.GatedRmsNorms"/>).</summary>
        internal bool SequencePrepRegionsDisabledForTests { get; set; }

        /// <summary>Tests: a decode step of several sequences takes the per-sequence form, not the batched regions
        /// (<see cref="GraphFusion.DeltaNetDecodeConvs"/>, <see cref="GraphFusion.DeltaNetDecodeScans"/>).</summary>
        internal bool BatchedDecodeRegionsDisabledForTests { get; set; }

        /// <summary>Tests: the batched regions take their ops even where the executor serves them (their fallback).</summary>
        internal bool BatchedDecodeRegionsForcedForTests { get; set; }

        /// <summary>Tests: keep the ordinary batched convolution and scan when comparing the packed decode kernels.</summary>
        internal bool PackedDecodeRegionsDisabledForTests { get; set; }

        /// <summary>Tests: the layers emitted in the batched decode form.</summary>
        internal int BatchedDecodeLayersForTests { get; private set; }

        internal bool? CudaGdnPrefillForTests { get; set; }
        internal bool? CudaGdnPrefillNormForTests { get; set; }
        internal bool? CudaGdnPackedRaggedPrefillForTests { get; set; }
        internal int PackedRaggedPrefillLayersForTests { get; private set; }
        internal bool? CudaVerifyContiguousConvForTests { get; set; }
        internal int VerifyContiguousConvLayersForTests { get; private set; }

        // Used only by qwen4exp on ggml_cuda (`this is Qwen4ExpRuntimeModel` below); Qwen4ExpCudaDecodeOptions has their defaults.
        private readonly bool _cudaC1GdnDecode = Qwen4ExpCudaDecodeOptions.IsOn(Qwen4ExpCudaDecodeOptions.GdnC1Batch);
        private readonly bool _shareCudaGdnActivation = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_SHARE_GDN_ACTIVATION") == "1"
            || Qwen4ExpCudaDecodeOptions.IsOn(Qwen4ExpCudaDecodeOptions.GdnQ5Matvec);
        private readonly bool _cudaVerifyContiguousConv = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_VERIFY_CONTIGUOUS_CONV") == "1";
        private readonly bool _cudaPackedSoloVerify = Environment.GetEnvironmentVariable("TS_Q4E_CUDA_PACKED_GDN_SOLO_VERIFY") == "1";

        protected override int EmitRecurrentMixer(GraphStep step, int layer, int normed)
        {
            const long f = sizeof(float);
            // A tensor-parallel rank traces its own heads (its shards of the projections, constants and state).
            int kHeads = _numKHeads / step.Degree, vHeads = _numVHeads / step.Degree, dk = _headKDim, dv = _headVDim;
            long qk = (long)kHeads * dk, v = (long)vHeads * dv;
            long channels = 2 * qk + v, packed = channels + v + 2L * vHeads;
            int convRows = _convKernel - 1;
            float eps = Config.Eps;

            bool separateConvWindow = GraphExecutor?.Capabilities.PrefillCausalConvSilu == true
                && Mesh.IsSingleDevice && step.PromptChunks && step.Degree == 1
                && !step.RecurrentSnapshots && !InPlaceRecurrentState && !AnyExpertLayerOffloaded();
            bool normalizeConv = separateConvWindow && GraphExecutor?.Capabilities.PrefillCausalConvL2Norm == true
                && dk == 128 && dv == 128 && _convKernel is 3 or 4;

            // Decode and supported verify graphs consume the packed projection directly. CUDA prompt chunks can
            // share their existing Q8_0 weight where the convolution and normalization can read the packed rows.
            // The other prompt paths keep each product contiguous, including mixed projection formats and adapters.
            string inProj = InProjName(layer);
            bool isPacked = _quantWeights.ContainsKey(inProj) || _weights.ContainsKey(inProj)
                || (step.Rank >= 0 && (_tpQuantWeights.ContainsKey(inProj) || _tpWeights.ContainsKey(inProj)));
            bool windowViews = step.RecurrentSnapshots && GraphExecutor?.Capabilities.WindowRegionsReadPackedRows == true;
            bool packedSolo = step.Sequences == 1 && GraphExecutor?.Capabilities.PackedDeltaNetPrefillProjection == true;
            bool packedRagged = step.Sequences is >= 2 and <= 16 && !step.IsDecode
                && (CudaGdnPackedRaggedPrefillForTests ?? (GraphExecutor?.Capabilities.PackedRaggedDeltaNetPrefillProjection == true));
            // Each sequence must be a prompt chunk covered by the separate convolution. The sequence slices must
            // occupy consecutive projection rows so the same gate and state paths can cover the whole step.
            int packedRows = 0;
            for (int s = 0; packedRagged && s < step.Sequences; s++)
            {
                packedRagged = step.First[s] == packedRows && step.Counts[s] is > 16 and <= 128;
                packedRows += step.Counts[s];
            }
            packedRagged &= packedRows == step.Rows;
            bool packedPrefill = (packedSolo || packedRagged) && normalizeConv && step.Rows is >= 256 and <= 4096
                && StepAdapter == null && BonsaiHadamard == null && ProductTapPrefixesForTests == null
                && _quantWeights.TryGetValue(inProj, out var prefillWeight)
                && prefillWeight.GgmlType == (int)GgmlTensorType.Q8_0 && prefillWeight.Scale == 1.0f;
            if (packedPrefill && packedRagged) PackedRaggedPrefillLayersForTests++;
            // A decode row or a verify window whose whole mixer the executor runs as one operation (GraphFusion.DeltaNetStep). The
            // region reads its operands where a packed projection put them: a window then takes that as one product too.
            int stepRows = InPlaceRecurrentState && !DeltaNetStepRegionsDisabledForTests ? GraphExecutor.Capabilities.DeltaNetStepRows : 0;
            bool StepRegion(DeviceGdnState state, int count)
                => stepRows > 0 && (step.RecurrentSnapshots && count > 1 ? count <= stepRows && state.WindowInPlace(count) : count == 1);
            bool stepRegions = stepRows > 0 && step.Rows > step.Sequences && step.RecurrentSnapshots;
            for (int s = 0; stepRegions && s < step.Sequences; s++)
                stepRegions = StepRegion((DeviceGdnState)step.SequenceState(s, layer), step.Counts[s]);
            bool split = !isPacked || (step.Rows > step.Sequences && !windowViews && !packedPrefill && !stepRegions);
            bool packedSoloVerify = _cudaPackedSoloVerify && this is Qwen4ExpRuntimeModel && _backend == BackendType.GgmlCuda
                && step.IsVerification && step.Sequences == 1 && step.Rows is >= 2 and <= 5 && step.Rank < 0
                && Mesh.IsSingleDevice && LayerSplitGroup == null && LayerPlacement == null && !AnyExpertLayerOffloaded()
                && StepAdapter == null && BonsaiHadamard == null && ProductTapPrefixesForTests == null;
            int proj = -1, qkvAll = -1, zAll = -1, betaAll = -1, alphaAll = -1;
            if (!isPacked)
            {
                string qkvGate = QkvGateName(layer), betaAlpha = BetaAlphaName(layer);
                // After pair packing, the Q5_K and Q8_0 projections still quantize the same row separately.
                if (_shareCudaGdnActivation && this is Qwen4ExpRuntimeModel && _backend == BackendType.GgmlCuda
                    && step.IsDecode && step.Rows == 1 && step.Sequences == 1 && !step.RecurrentSnapshots && step.Rank < 0
                    && Mesh.IsSingleDevice && LayerSplitGroup == null && LayerPlacement == null && !AnyExpertLayerOffloaded()
                    && StepAdapter == null && BonsaiHadamard == null && ProductTapPrefixesForTests == null
                    && _quantWeights.TryGetValue(qkvGate, out var qkvScale) && qkvScale.Scale == 1.0f
                    && _quantWeights.TryGetValue(betaAlpha, out var betaScale) && betaScale.Scale == 1.0f)
                {
                    step.BeginFused(GraphFusion.SharedGdnDecodeProjections,
                        stackalloc[] { normed, step.Weight(qkvGate), step.Weight(betaAlpha) });
                    int qkvProduct = step.MatMul(qkvGate, normed), betaProduct = step.MatMul(betaAlpha, normed);
                    step.EndFused(stackalloc[] { qkvProduct, betaProduct });
                    (qkvAll, zAll) = SplitProjection(qkvProduct, channels, v);
                    (betaAll, alphaAll) = SplitProjection(betaProduct, vHeads, vHeads);
                }
                else
                {
                    (qkvAll, zAll) = ProjectionPair(qkvGate, "attn_qkv.weight", "attn_gate.weight", channels, v);
                    (betaAll, alphaAll) = ProjectionPair(betaAlpha, "ssm_beta.weight", "ssm_alpha.weight", vHeads, vHeads);
                    if (packedSoloVerify) zAll = step.Cont(zAll);
                }
            }
            else if (split)
            {
                qkvAll = step.MatMulRows(inProj, 0, channels, normed);                       // [channels, rows]
                zAll = step.MatMulRows(inProj, channels, v, normed);                         // [v, rows]
                betaAll = step.MatMulRows(inProj, channels + v, vHeads, normed);             // [vHeads, rows]
                alphaAll = step.MatMulRows(inProj, channels + v + vHeads, vHeads, normed);   // [vHeads, rows]
            }
            else
            {
                proj = step.MatMul(inProj, normed);                                          // [packed, rows]
            }
            int dt = step.TensorWeight(_deviceDtBias[layer][step.RankIndex]);
            int a = step.TensorWeight(_deviceA[layer][step.RankIndex]);
            int convW = step.TensorWeight(_deviceConvW[layer][step.RankIndex], _convKernel, channels);
            int ssmNorm = step.TensorWeight(step.Replicated(_deviceSsmNorm[layer]));
            long nb1 = packed * f;

            (int First, int Second) ProjectionPair(string name, string first, string second, long firstRows, long secondRows)
            {
                if (!_quantWeights.ContainsKey(name))
                    return (step.MatMul(LayerName(layer, first), normed), step.MatMul(LayerName(layer, second), normed));
                if (!packedSoloVerify && (!step.IsDecode || step.RecurrentSnapshots || step.Rows != 1))
                    return (step.MatMulRows(name, 0, firstRows, normed), step.MatMulRows(name, firstRows, secondRows, normed));
                return SplitProjection(step.MatMul(name, normed), firstRows, secondRows);
            }

            (int First, int Second) SplitProjection(int product, long firstRows, long secondRows)
            {
                long stride = (firstRows + secondRows) * f;
                return step.Rows == 1
                    ? (step.View2(product, firstRows, 1, firstRows * f, 0), step.View2(product, secondRows, 1, secondRows * f, firstRows * f))
                    : (step.View2(product, firstRows, step.Rows, stride, 0), step.View2(product, secondRows, step.Rows, stride, firstRows * f));
            }

            // The beta sigmoid needs dense input. Copy the narrow block once, then take each sequence's rows from it.
            if (packedPrefill) betaAll = step.Cont(step.View2(proj, vHeads, step.Rows, nb1, (channels + v) * f));

            // y * rsqrt(mean(y^2) + eps) * w * gate(z), one region a backend may run as one kernel (GraphFusion.GatedRmsNorm).
            int GatedNorm(int y, int zh, bool stridedGate = false, int prefillNorm = 0)
            {
                bool sigmoid = MixerSigmoidGate;
                // Prefill variant 1 uses contiguous gate rows, variant 2 keeps the packed projection stride.
                Span<long> normOptions = stackalloc long[] { sigmoid ? 1 : 0, prefillNorm };
                step.BeginFused(GraphFusion.GatedRmsNorm, stackalloc[] { y, zh, ssmNorm },
                    normOptions[..(prefillNorm != 0 ? 2 : 1)], stackalloc[] { eps });
                if (stridedGate) zh = step.Cont(zh);
                int gated = step.Op(GraphOp.Mul, step.RmsNorm(y, ssmNorm, eps), step.Op(sigmoid ? GraphOp.Sigmoid : GraphOp.Silu, zh));
                step.EndFused(stackalloc[] { gated });
                return gated;
            }

            // A decode step with one row per sequence, where the executor runs the sequences' convolutions and scans in
            // one dispatch each (GraphCapabilities.BatchedDeltaNetDecode): the gates, the SiLU, the norms and the gated norm
            // then run once over every row too. A graph that pauses for host experts runs its segments on the plain backend,
            // which has no such kernels.
            bool singleCudaDecode = _cudaC1GdnDecode && this is Qwen4ExpRuntimeModel && _backend == BackendType.GgmlCuda
                && step.IsDecode && step.Sequences == 1 && step.Rank < 0 && Mesh.IsSingleDevice
                && LayerSplitGroup == null && LayerPlacement == null && dk == 128 && dv == 128 && _convKernel == 4;
            bool batched = (proj >= 0 || !isPacked) && (step.Sequences > 1 || singleCudaDecode)
                && !step.RecurrentSnapshots
                && !BatchedDecodeRegionsDisabledForTests && step.Rows == step.Sequences
                && (GraphExecutor?.Capabilities.BatchedDeltaNetDecode == true || BatchedDecodeRegionsForcedForTests)
                && !AnyExpertLayerOffloaded();
            for (int s = 0; batched && s < step.Sequences; s++) batched = step.Counts[s] == 1 && step.First[s] == s;
            if (batched) return BatchedDecode();

            // Several sequences' verify windows (a batched verify): each sequence's scan waits until every sequence's inputs are
            // made, and the scans form one region (GraphFusion.DeltaNetScans) an executor may run in one dispatch, each
            // sequence's values its op's.
            bool scans = step.Sequences > 1 && step.RecurrentSnapshots && !DeltaNetScanRegionsDisabledForTests;
            bool prefillScans = (CudaGdnPrefillForTests ?? (GraphExecutor?.Capabilities.BatchedDeltaNetPrefill == true))
                && Mesh.IsSingleDevice && step.PromptChunks && step.Degree == 1
                && step.Sequences is >= 2 and <= 16 && !step.RecurrentSnapshots && !InPlaceRecurrentState
                && dk == 128 && dv == 128 && !AnyExpertLayerOffloaded();
            for (int s = 0; prefillScans && s < step.Sequences; s++) prefillScans = step.Counts[s] is >= 1 and < 64;

            // Match the gate projection's step row order in the flat scan output.
            bool flatPrefill = prefillScans && (CudaGdnPrefillNormForTests ?? (GraphExecutor?.Capabilities.FlatDeltaNetPrefill == true))
                && (zAll >= 0 || packedPrefill) && vHeads is >= 1 and <= 64;
            int flatRows = 0;
            for (int s = 0; flatPrefill && s < step.Sequences; s++)
            {
                flatPrefill = step.First[s] == flatRows;
                flatRows += step.Counts[s];
            }
            flatPrefill &= flatRows == step.Rows;
            // Every sequence a verify window read where the in-projection put it: the sequences' preps (each with its conv
            // history's copy) form one region, and so do their gated norms with the rows' concatenation
            // (GraphFusion.DeltaNetPreps, GraphFusion.GatedRmsNorms).
            bool together = scans && windowViews && !SequencePrepRegionsDisabledForTests;
            for (int s = 0; together && s < step.Sequences; s++) together = step.Counts[s] > 1;
            var parts = new int[step.Sequences];
            var waiting = new List<(int Sequence, int[] Srcs, long Rows, Func<int, int> Then)>();

            // The in-projection blocks of a sequence's rows, or of the whole step's, where they lie: products of their own, or parts of
            // the packed rows.
            (int Qkv, int Z, int Beta, int Alpha) Blocks(long col, int count)
            {
                if (split)
                    return count == step.Rows ? (qkvAll, zAll, betaAll, alphaAll)
                        : (step.View2(qkvAll, channels, count, channels * f, col * channels * f), step.View2(zAll, v, count, v * f, col * v * f),
                            step.View2(betaAll, vHeads, count, vHeads * f, col * vHeads * f),
                            step.View2(alphaAll, vHeads, count, vHeads * f, col * vHeads * f));
                long row0 = col * nb1;
                return (step.View2(proj, channels, count, nb1, row0), step.View2(proj, v, count, nb1, row0 + channels * f),
                    step.View2(proj, vHeads, count, nb1, row0 + (channels + v) * f),
                    step.View2(proj, vHeads, count, nb1, row0 + (channels + v + vHeads) * f));
            }

            // As the mixer's ops read them: qkv, z (and z as [dv, vHeads, count] where it is read in place), beta, alpha.
            (int Qkv, int Z, int Z4, int Beta, int Alpha) Operands(int s)
            {
                int count = step.Counts[s];
                long row0 = step.First[s] * nb1;
                if (split)
                {
                    var (qkv, z, beta, alpha) = Blocks(step.First[s], count);
                    return (qkv, z, -1, beta, alpha);
                }
                if ((windowViews || packedPrefill) && count > 1)
                {
                    // Convolution and the alpha's first binary op read the packed rows. Verify also reads beta there.
                    int beta = packedPrefill
                        ? (step.Sequences == 1 ? betaAll : step.View2(betaAll, vHeads, count, vHeads * f, step.First[s] * vHeads * f))
                        : step.View2(proj, vHeads, count, nb1, row0 + (channels + v) * f);
                    return (step.View2(proj, channels, count, nb1, row0),
                        flatPrefill ? -1 : step.View2(proj, v, count, nb1, row0 + channels * f),
                        flatPrefill ? -1 : step.View4(proj, dv, vHeads, count, 1, dv * f, nb1, nb1 * count, row0 + channels * f), beta,
                        step.View2(proj, vHeads, count, nb1, row0 + (channels + v + vHeads) * f));
                }
                return (step.Cont(step.View2(proj, channels, count, nb1, row0)), step.Cont(step.View2(proj, v, count, nb1, row0 + channels * f)), -1,
                    step.Cont(step.View2(proj, vHeads, count, nb1, row0 + (channels + v) * f)),
                    step.Cont(step.View2(proj, vHeads, count, nb1, row0 + (channels + v + vHeads) * f)));
            }

            // The delta rule's inputs, one region a backend may run as one kernel (GraphFusion.DeltaNetPrep):
            // the gates, the causal conv over [previous window | this chunk] and the L2-normed Q and K.
            (int ConvIn, int Q, int K, int V, int G, int Beta) Prep(int count, int window, int qkv, int alphaRaw, int betaRaw,
                bool separateWindow = false)
            {
                if (!separateWindow)
                    step.BeginFused(GraphFusion.DeltaNetPrep, stackalloc[] { window, qkv, convW, alphaRaw, betaRaw, dt, a },
                        stackalloc long[] { dk, kHeads, dv, vHeads }, stackalloc[] { eps });
                // Shaped before the sigmoid, as llama.cpp's graph: the recurrence then reads the activation itself, which ggml-cuda
                // computes with the gate and the norms inside the recurrence's kernel (its prologue fusion). Strided rows
                // (a verify window's, read in the packed projection) are shaped after it.
                int beta = windowViews && count > 1
                    ? step.Reshape(step.Op(GraphOp.Sigmoid, betaRaw), 1, vHeads, count, 1)
                    : step.Op(GraphOp.Sigmoid, step.Reshape(betaRaw, 1, vHeads, count, 1));
                int g = step.Op(GraphOp.Mul, step.Op(GraphOp.Softplus, step.Op(GraphOp.Add, alphaRaw, dt)), a);
                g = step.Reshape(g, 1, vHeads, count, 1);
                int conv, convIn = -1;
                if (separateWindow)
                {
                    var result = step.PrefillCausalConvSilu(qkv, window, convW, channels, count, convRows,
                        normalizeConv ? 2 * kHeads : 0, eps);
                    conv = result.Output;
                    step.Effect(step.Op(GraphOp.Cpy, result.NextHistory, window));
                    if (result.Normalized >= 0)
                    {
                        long row = 2 * qk * f;
                        int q = step.View4(result.Normalized, dk, kHeads, count, 1, dk * f, row, row * count, 0);
                        int k = step.View4(result.Normalized, dk, kHeads, count, 1, dk * f, row, row * count, qk * f);
                        return (convIn, q, k, step.Reshape(conv, dv, vHeads, count, 1), g, beta);
                    }
                }
                else
                {
                    int channelsByTime = step.Transpose(qkv);
                    // The tiled CUDA copy makes the narrow verify rows contiguous for ggml's contiguous concat kernel.
                    if ((CudaVerifyContiguousConvForTests ?? _cudaVerifyContiguousConv)
                        && this is Qwen4ExpRuntimeModel && _backend == BackendType.GgmlCuda
                        && Mesh.IsSingleDevice && step.Rank < 0 && LayerPlacement == null && !AnyExpertLayerOffloaded()
                        && step.Sequences == 1 && step.IsVerification && count is 3 or 5)
                    {
                        channelsByTime = step.Cont(channelsByTime);
                        if (CudaVerifyContiguousConvForTests == true) VerifyContiguousConvLayersForTests++;
                    }
                    convIn = step.Op(GraphOp.Concat, stackalloc[] { window, channelsByTime }, stackalloc long[] { 0 });
                    conv = step.Op(GraphOp.Silu, step.Op(GraphOp.SsmConv, convIn, convW));
                }
                // Q, K, V as [head, heads, tokens, 1] views of the conv output; where the backend reads
                // strided rows they feed the norms and the recurrence directly, else contiguous copies.
                long token = channels * f, all = channels * count * f;
                int q4 = step.View4(conv, dk, kHeads, count, 1, dk * f, token, all, 0);
                int k4 = step.View4(conv, dk, kHeads, count, 1, dk * f, token, all, qk * f);
                int v4 = step.View4(conv, dv, vHeads, count, 1, dv * f, token, all, 2 * qk * f);
                if (!step.StridedInputs)
                {
                    q4 = step.Cont(q4);
                    k4 = step.Cont(k4);
                    v4 = step.Cont(v4);
                }
                q4 = step.L2Norm(q4, dk, eps);
                k4 = step.L2Norm(k4, dk, eps);
                if (!separateWindow)
                    step.EndFused(stackalloc[] { convIn, q4, k4, v4, g, beta });
                return (convIn, q4, k4, v4, g, beta);
            }

            // A verify window's conv history: its conv input [previous window | its rows] at the window's own pitch, one
            // contiguous copy whatever its rows (at the capacity's pitch a window narrower than it wrote [channels] rows of a few
            // floats each: 27 us a layer for 2- and 3-row windows of Qwen3.8 Flash Next, 1 ms a window).
            int HistoryView(DeviceGdnState state, int count)
            {
                int hist = step.State(state.ConvHistory, GraphFormat.F32, convRows + state.SnapshotCapacity, channels);
                long histPitch = convRows + count;
                return step.View2(hist, convRows + count, channels, histPitch * f, 0);
            }

            // Every graph binds a state through one key per backend: on Metal the slot's backing buffer [one row's outputs | state],
            // so a decode row's recurrence can write its result onto it and update the state in place; elsewhere the state itself,
            // copied back.
            long stateFloats = (long)dk * dv * vHeads;
            bool viaBacking = InPlaceRecurrentState;
            (int Backing, int State) Cells(DeviceGdnState state)
            {
                if (!viaBacking) return (-1, step.Reshape(step.State(state.Ssm, GraphFormat.F32, dk, dv, vHeads), dk, dv, vHeads, 1));
                int backing = step.State(state.Backing, GraphFormat.F32, state.StateOffset + stateFloats);
                return (backing, step.View4(backing, dk, dv, vHeads, 1, dk * f, dk * dv * f, stateFloats * f, state.StateOffset * f));
            }

            // Every sequence a verify window whose whole mixer is one operation: the rows of all of them are one region, the
            // sequences' memory behind the rows' operands. Its ops are the per-sequence form's below, and the join of their rows.
            bool everyWindow = stepRegions && !together && step.Sequences > 1;
            for (int s = 0, at = 0; everyWindow && s < step.Sequences; at += step.Counts[s++])
                everyWindow = step.Counts[s] > 1 && step.First[s] == at;
            var windowCells = everyWindow ? new (int Window, int Backing, int State, int History)[step.Sequences] : null;
            if (everyWindow)
            {
                var (qkv, z, betaRaw, alphaRaw) = Blocks(0, step.Rows);
                var srcs = new List<int>(8 + 4 * step.Sequences) { qkv, z, alphaRaw, betaRaw, convW, dt, a, ssmNorm };
                var ip = new List<long>(7 + 2 * step.Sequences) { dk, kHeads, dv, vHeads, MixerSigmoidGate ? 1 : 0, _convKernel, step.Sequences };
                for (int s = 0; s < step.Sequences; s++)
                {
                    var state = (DeviceGdnState)step.SequenceState(s, layer);
                    EnsureVerifyBuffers(state, step.Counts[s], step, s);
                    int window = step.State(state.Conv, GraphFormat.F32, convRows, channels);
                    var (backing, live) = Cells(state);
                    int planes = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats), history = HistoryView(state, step.Counts[s]);
                    windowCells[s] = (window, backing, live, history);
                    srcs.AddRange([window, live, planes, history]);
                    ip.AddRange([step.Counts[s], state.SavedInputRows]);
                }
                step.BeginFused(GraphFusion.DeltaNetStep, srcs.ToArray(), ip.ToArray(), [eps]);
            }

            // Together: every sequence's prep (each writing its conv input into its history) in one region, before anything else.
            var prepared = together ? new (int Qkv, int Z, int Z4, int Window, (int ConvIn, int Q, int K, int V, int G, int Beta) Prep)[step.Sequences] : null;
            if (together)
            {
                var operands = new (int Qkv, int Z, int Z4, int Beta, int Alpha)[step.Sequences];
                var windows = new int[step.Sequences];
                var histories = new int[step.Sequences];
                var planes = new int[step.Sequences];
                // Every window in place with its saved-input planes (the commit re-steps the kept rows from them): the preps may
                // write their q, k, v and gates straight there, and the scans then save nothing (038fb303's verify buffers).
                bool saved = InPlaceRecurrentState;
                for (int s = 0; s < step.Sequences; s++)
                {
                    var state = (DeviceGdnState)step.SequenceState(s, layer);
                    operands[s] = Operands(s);
                    windows[s] = step.State(state.Conv, GraphFormat.F32, convRows, channels);
                    EnsureVerifyBuffers(state, step.Counts[s], step, s);
                    histories[s] = HistoryView(state, step.Counts[s]);
                    saved &= state.WindowInPlace(step.Counts[s]) && state.SavedInputs != null;
                    if (saved) planes[s] = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats);
                }
                var srcs = new List<int>(6 * step.Sequences + 3);
                for (int s = 0; s < step.Sequences; s++)
                {
                    srcs.AddRange(new[] { windows[s], operands[s].Qkv, operands[s].Alpha, operands[s].Beta, histories[s] });
                    if (saved) srcs.Add(planes[s]);
                }
                srcs.AddRange(new[] { convW, dt, a });
                step.BeginFused(GraphFusion.DeltaNetPreps, srcs.ToArray(), stackalloc long[] { dk, kHeads, dv, vHeads, step.Sequences, saved ? 1 : 0 },
                    stackalloc[] { eps });
                var results = new List<int>(5 * step.Sequences);
                for (int s = 0; s < step.Sequences; s++)
                {
                    var made = Prep(step.Counts[s], windows[s], operands[s].Qkv, operands[s].Alpha, operands[s].Beta);
                    step.Effect(step.Op(GraphOp.Cpy, made.ConvIn, histories[s]));
                    prepared[s] = (operands[s].Qkv, operands[s].Z, operands[s].Z4, windows[s], made);
                    results.AddRange(new[] { made.Q, made.K, made.V, made.G, made.Beta });
                }
                step.EndFused(results.ToArray());
            }

            var norms = together ? new (int Y, int Z)[step.Sequences] : null;
            for (int s = 0; s < step.Sequences; s++)
            {
                int count = step.Counts[s], sequence = s;   // (Rest runs after the loop for a scanned sequence)
                var state = (DeviceGdnState)step.SequenceState(s, layer);

                // The whole mixer of these rows is one region (GraphFusion.DeltaNetStep), its ops the same as without it.
                bool whole = !together && StepRegion(state, count);
                int qkv, z, betaRaw = -1, alphaRaw = -1, z4, window;
                if (together)
                {
                    (qkv, z, z4, window, _) = prepared[s];
                }
                else
                {
                    if (whole)
                    {
                        (qkv, z, betaRaw, alphaRaw) = Blocks(step.First[s], count);
                        z4 = -1;
                    }
                    else (qkv, z, z4, betaRaw, alphaRaw) = Operands(s);
                    window = everyWindow ? windowCells[s].Window : step.State(state.Conv, GraphFormat.F32, convRows, channels);
                }
                // A verify window leaves the live window alone: the commit sets it from the conv history.
                bool keep = step.RecurrentSnapshots && count > 1;

                var (backing, s4) = everyWindow ? (windowCells[s].Backing, windowCells[s].State) : Cells(state);
                int history = everyWindow ? windowCells[s].History : -1;
                if (whole)
                {
                    int planes = -1;
                    if (keep && !everyWindow)
                    {
                        EnsureVerifyBuffers(state, count, step, s);
                        planes = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats);
                        history = HistoryView(state, count);
                    }
                    if (!everyWindow)
                        step.BeginFused(GraphFusion.DeltaNetStep,
                            keep ? [qkv, z, alphaRaw, betaRaw, convW, dt, a, ssmNorm, window, s4, planes, history]
                                 : [qkv, z, alphaRaw, betaRaw, convW, dt, a, ssmNorm, window, s4],
                            keep ? [dk, kHeads, dv, vHeads, MixerSigmoidGate ? 1 : 0, _convKernel, 1, count, state.SavedInputRows]
                                 : [dk, kHeads, dv, vHeads, MixerSigmoidGate ? 1 : 0, _convKernel, 0], [eps]);
                    if (!split)
                    {
                        qkv = step.Cont(qkv);
                        z = step.Cont(z);
                        betaRaw = step.Cont(betaRaw);
                        alphaRaw = step.Cont(alphaRaw);
                    }
                }

                // A prompt chunk's whole mixer, from its projections to the gated output, is one region a backend
                // may run as one kernel (GraphFusion.DeltaNetPrompt: Metal's prompt-width delta-net kernels).
                bool mixer = !prefillScans && !keep && count > 1;
                if (mixer)
                    step.BeginFused(GraphFusion.DeltaNetPrompt, stackalloc[] { qkv, z, alphaRaw, betaRaw, convW, dt, a, ssmNorm, window, s4 },
                        [dk, kHeads, dv, vHeads, MixerSigmoidGate ? 1 : 0, _convKernel], [eps]);

                bool separateWindow = separateConvWindow && count > 16;
                var (convIn, q4, k4, v4, g, beta) = together ? prepared[s].Prep : Prep(count, window, qkv, alphaRaw, betaRaw, separateWindow);

                // convIn is a fresh contiguous [convRows + count, channels]: its last rows are the new window.
                if (!keep && !separateWindow)
                    step.Effect(step.Op(GraphOp.Cpy,
                        step.View2(convIn, convRows, channels, (convRows + count) * f, count * f), window));

                // A verify window keeps the state after each of its rows: the recurrence writes its whole
                // result into the request's verify buffer in place, the live state stays the one before the
                // window, and the commit copies the accepted prefix's state into place. Where the executor can, a
                // window writes only its rows' outputs and saves its inputs, the live state read and left as it
                // was (the direct engines' verify scan): the commit steps the kept rows on it again, in place.
                long stateBytes = stateFloats * f;
                // The verify buffer binds before the recurrence, so an executor can write the window's result there in place.
                int verify = -1, cap = 0;
                bool inPlaceWindow = keep && viaBacking && state.WindowInPlace(count);
                bool replayPrefix = keep && state.ReplaysVerifyPrefix;
                if (keep)
                {
                    EnsureVerifyBuffers(state, count, step, s);
                    cap = state.SnapshotCapacity;
                    // The recurrence writes the entire used prefix of this scratch before commit can read it.
                    if (!inPlaceWindow && !replayPrefix)
                        verify = step.OverwrittenState(state.Verify, GraphFormat.F32, cap * (state.RowFloats + stateFloats));
                }
                if (replayPrefix)
                {
                    int saved = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats);
                    long qkBytes = (long)cap * kHeads * dk * f, vBytes = (long)cap * v * f, gateBytes = (long)cap * vHeads * f;
                    void Save(int source, long dim, long heads, long offset)
                    {
                        int target = step.View4(saved, dim, heads, count, 1,
                            dim * f, dim * heads * f, dim * heads * count * f, offset);
                        step.Effect(step.Op(GraphOp.Cpy, source, target));
                    }
                    Save(q4, dk, kHeads, 0);
                    Save(k4, dk, kHeads, qkBytes);
                    Save(v4, dv, vHeads, 2 * qkBytes);
                    Save(g, 1, vHeads, 2 * qkBytes + vBytes);
                    Save(beta, 1, vHeads, 2 * qkBytes + vBytes + gateBytes);
                }
                if (scans && inPlaceWindow && !whole)
                {
                    int saved = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats);
                    waiting.Add((s, new[] { q4, k4, v4, g, beta, s4, saved }, state.BackingRows, Rest));
                    continue;
                }
                if (prefillScans)
                {
                    waiting.Add((s, new[] { q4, k4, v4, g, beta, s4 }, count, Rest));
                    continue;
                }
                parts[s] = Rest(inPlaceWindow
                    ? step.Op(GraphOp.GatedDeltaNet,
                        stackalloc[] { q4, k4, v4, g, beta, s4, step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats) },
                        [0, state.BackingRows, 1])
                    : step.Op(GraphOp.GatedDeltaNet, stackalloc[] { q4, k4, v4, g, beta, s4 },
                        [replayPrefix ? 2 : keep ? count : 1]));

                // The sequence's recurrence's result on: its window's history, its gated output (together, the norm's operands:
                // the norms are emitted as one region after every sequence's).
                int Rest(int gdn)
                {
                    int scores = prefillScans ? gdn : step.View2(gdn, v, count, v * f, 0);
                    if (keep)
                    {
                        if (!inPlaceWindow && !replayPrefix)
                        {
                            long total = v * count + stateFloats * count;
                            int fallback = step.Op(GraphOp.Cpy, step.View2(gdn, total, 1, total * f, 0), step.View2(verify, total, 1, total * f, 0));
                            step.Alias(gdn, verify, 0, fallback);
                        }
                        // (Together, the prep region wrote it.)
                        if (!together) step.Effect(step.Op(GraphOp.Cpy, convIn, history >= 0 ? history : HistoryView(state, count)));
                    }
                    else if (!prefillScans)
                    {
                        int newState = ScanState(gdn, count);
                        int copy = step.Op(GraphOp.Cpy, newState, s4);
                        if (viaBacking && count == 1)
                            // [outputs | state] of one row ends the backing: the recurrence updates the
                            // state in place, as Qwen35Model's fused decode does on Metal.
                            step.Alias(gdn, backing, (state.BackingRows - 1) * state.RowFloats * f, copy);
                        else
                            step.Effect(copy);
                    }

                    int y = step.Reshape(step.Cont(scores), dv, vHeads, count), zh = z4 >= 0 ? z4 : step.Reshape(z, dv, vHeads, count);
                    if (together)
                    {
                        norms[sequence] = (y, zh);
                        return -1;
                    }
                    int gated = GatedNorm(y, zh, stridedGate: packedPrefill, prefillNorm: packedPrefill ? 2 : 0);
                    if (mixer || (whole && !everyWindow)) step.EndFused(stackalloc[] { gated });
                    return step.Reshape(gated, v, count);
                }
            }
            int ScanState(int gdn, long count) => step.Op(GraphOp.View, stackalloc[] { gdn },
                stackalloc long[] { 4, dk, dv, vHeads, 1, dk * f, dk * dv * f, (long)dk * dv * vHeads * f, v * count * f });

            if (waiting.Count > 0)
            {
                var srcs = new List<int>(7 * waiting.Count);
                var ip = new long[1 + waiting.Count + (flatPrefill ? 1 : 0)];
                ip[0] = waiting.Count;
                for (int w = 0; w < waiting.Count; w++)
                {
                    srcs.AddRange(waiting[w].Srcs);
                    ip[1 + w] = waiting[w].Rows;
                }
                if (flatPrefill) ip[^1] = 1;
                bool region = waiting.Count > 1;
                if (region) step.BeginFused(prefillScans ? GraphFusion.DeltaNetPrefillScans : GraphFusion.DeltaNetScans, srcs.ToArray(), ip);
                var scanned = new int[waiting.Count];
                for (int w = 0; w < waiting.Count; w++)
                {
                    var pending = waiting[w];
                    if (prefillScans)
                    {
                        int scan = step.Op(GraphOp.GatedDeltaNet, pending.Srcs, [1]);
                        step.Effect(step.Op(GraphOp.Cpy, ScanState(scan, pending.Rows), pending.Srcs[5]));
                        scanned[w] = step.View2(scan, v, pending.Rows, v * f, 0);
                    }
                    else
                        scanned[w] = step.Op(GraphOp.GatedDeltaNet, pending.Srcs, [0, pending.Rows, 1]);
                }
                if (flatPrefill)
                {
                    int joined = scanned[0];
                    for (int w = 1; w < scanned.Length; w++)
                        joined = step.Op(GraphOp.Concat, [joined, scanned[w]], [1]);
                    step.EndFused(stackalloc[] { joined });
                    int gate = packedPrefill ? step.View3(proj, dv, vHeads, flatRows, dv * f, nb1, channels * f)
                        : step.Reshape(zAll, dv, vHeads, flatRows);
                    int normalized = GatedNorm(step.Reshape(joined, dv, vHeads, flatRows), gate,
                        stridedGate: packedPrefill, prefillNorm: packedPrefill ? 2 : 1);
                    return step.MatMul(LayerName(layer, "ssm_out.weight"), step.Reshape(normalized, v, flatRows));
                }
                if (region) step.EndFused(scanned);
                for (int w = 0; w < waiting.Count; w++)
                    parts[waiting[w].Sequence] = waiting[w].Then(scanned[w]);
            }
            if (together)
            {
                // Every sequence's gated norm, and the rows' concatenation, one region (GraphFusion.GatedRmsNorms).
                var srcs = new List<int>(2 * step.Sequences + 1);
                foreach (var (y, zh) in norms) srcs.AddRange(new[] { y, zh });
                srcs.Add(ssmNorm);
                step.BeginFused(GraphFusion.GatedRmsNorms, srcs.ToArray(), stackalloc long[] { MixerSigmoidGate ? 1 : 0, step.Sequences },
                    stackalloc[] { eps });
                int joined = -1;
                for (int s = 0; s < step.Sequences; s++)
                {
                    int part = step.Reshape(GatedNorm(norms[s].Y, norms[s].Z), v, step.Counts[s]);
                    joined = joined < 0 ? part : step.Op(GraphOp.Concat, [joined, part], [1]);
                }
                step.EndFused(stackalloc[] { joined });
                return step.MatMul(LayerName(layer, "ssm_out.weight"), joined);
            }
            int output = JoinSequenceRows(step, parts);
            if (everyWindow)
            {
                output = step.Reshape(output, dv, vHeads, step.Rows);
                step.EndFused(stackalloc[] { output });
                output = step.Reshape(output, v, step.Rows);
            }
            return step.MatMul(LayerName(layer, "ssm_out.weight"), output);

            // A sequence's state [dk, dv, vHeads] through the one key its backend binds it by: on an executor that updates it in
            // place, its cells of the slot's backing buffer (the per-sequence form below binds the same).
            int LiveState(DeviceGdnState state)
            {
                if (!InPlaceRecurrentState) return step.State(state.Ssm, GraphFormat.F32, dk, dv, vHeads);
                int backing = step.State(state.Backing, GraphFormat.F32, state.StateOffset + (long)dk * dv * vHeads);
                return step.View3(backing, dk, dv, vHeads, dk * f, dk * dv * f, state.StateOffset * f);
            }

            // Every sequence's one row, from the packed projection [packed, n] or the four products of a checkpoint whose
            // blocks are quantized apart (Qwen4-35B-A3B's), the sequences' convolutions and scans each one region
            // (GraphFusion.DeltaNetDecodeConvs, DeltaNetDecodeScans) whose ops are the per-sequence form's.
            int BatchedDecode()
            {
                BatchedDecodeLayersForTests++;
                int n = step.Sequences;
                long token = channels * f;
                bool packedRows = proj >= 0;
                long qkvPitch = packedRows ? nb1 : channels * f;
                int qkvRows = packedRows ? step.View2(proj, channels, n, nb1, 0) : qkvAll;                      // [channels, n]
                int betaRaw = packedRows ? step.View2(proj, vHeads, n, nb1, (channels + v) * f) : betaAll;
                int alphaRaw = packedRows ? step.View2(proj, vHeads, n, nb1, (channels + v + vHeads) * f) : alphaAll;
                int[] windows = null, states = null;
                int Window(int s) => windows != null ? windows[s]
                    : step.State(((DeviceGdnState)step.SequenceState(s, layer)).Conv, GraphFormat.F32, convRows, channels);
                int State(int s) => states != null ? states[s] : LiveState((DeviceGdnState)step.SequenceState(s, layer));

                // All of it one region where the executor runs a layer's step as one operation: each sequence's window and state behind
                // the rows' operands.
                bool whole = stepRows > 0;
                if (whole)
                {
                    int zRows = packedRows ? step.View2(proj, v, n, nb1, channels * f) : zAll;
                    var all = new int[8 + 2 * n];
                    new[] { qkvRows, zRows, alphaRaw, betaRaw, convW, dt, a, ssmNorm }.CopyTo(all, 0);
                    var (w, m) = (new int[n], new int[n]);
                    for (int s = 0; s < n; s++) (all[8 + 2 * s], all[9 + 2 * s]) = (w[s], m[s]) = (Window(s), State(s));
                    (windows, states) = (w, m);
                    step.BeginFused(GraphFusion.DeltaNetStep, all, [dk, kHeads, dv, vHeads, MixerSigmoidGate ? 1 : 0, _convKernel, 0], [eps]);
                }
                if (packedRows)
                {
                    betaRaw = step.Cont(betaRaw);
                    alphaRaw = step.Cont(alphaRaw);
                }

                // The convolutions: each sequence's [window | row], its window advanced past the row.
                var srcs = new int[2 + n];
                srcs[0] = qkvRows;                                                                               // the rows in place
                srcs[1] = convW;
                for (int s = 0; s < n; s++) srcs[2 + s] = Window(s);
                bool packedDecode = !PackedDecodeRegionsDisabledForTests;
                if (packedDecode) step.BeginFused(GraphFusion.DeltaNetDecodeActivatedConvs, srcs, stackalloc long[] { n });
                step.BeginFused(GraphFusion.DeltaNetDecodeConvs, srcs, stackalloc long[] { n });
                int convs = -1;
                for (int s = 0; s < n; s++)
                {
                    int row = step.Cont(step.View2(qkvRows, channels, 1, qkvPitch, s * qkvPitch));
                    int convIn = step.Op(GraphOp.Concat, [srcs[2 + s], step.Transpose(row)], [0]);
                    int one = step.Op(GraphOp.SsmConv, convIn, convW);                                           // [channels, 1]
                    step.Effect(step.Op(GraphOp.Cpy, step.View2(convIn, convRows, channels, (convRows + 1) * f, f), srcs[2 + s]));
                    convs = convs < 0 ? one : step.Op(GraphOp.Concat, [convs, one], [1]);
                }
                step.EndFused(stackalloc[] { convs });

                int conv = step.Op(GraphOp.Silu, convs);                                                         // [channels, n]
                if (packedDecode) step.EndFused(stackalloc[] { conv });
                srcs = new int[5 + n];
                srcs[0] = conv; srcs[1] = alphaRaw; srcs[2] = betaRaw; srcs[3] = dt; srcs[4] = a;
                for (int s = 0; s < n; s++) srcs[5 + s] = State(s);
                if (packedDecode)
                    step.BeginFused(GraphFusion.DeltaNetDecodePackedScans, srcs, stackalloc long[] { dk, kHeads, dv, vHeads },
                        stackalloc[] { eps });

                int beta = step.Reshape(step.Op(GraphOp.Sigmoid, betaRaw), 1, vHeads, 1, n);
                int g = step.Reshape(step.Op(GraphOp.Mul, step.Op(GraphOp.Softplus, step.Op(GraphOp.Add, alphaRaw, dt)), a), 1, vHeads, 1, n);
                int q4 = step.View4(conv, dk, kHeads, 1, n, dk * f, token, token, 0);
                int k4 = step.View4(conv, dk, kHeads, 1, n, dk * f, token, token, qk * f);
                int v4 = step.View4(conv, dv, vHeads, 1, n, dv * f, token, token, 2 * qk * f);
                long vSeq = token;
                if (!step.StridedInputs)
                {
                    q4 = step.Cont(q4);
                    k4 = step.Cont(k4);
                    v4 = step.Cont(v4);
                    vSeq = v * f;
                }
                q4 = step.L2Norm(q4, dk, eps);                                                                   // [dk, kHeads, 1, n]
                k4 = step.L2Norm(k4, dk, eps);

                // The scans: each sequence's delta-rule step on its own state.
                srcs[0] = q4; srcs[1] = k4; srcs[2] = v4; srcs[3] = g; srcs[4] = beta;
                step.BeginFused(GraphFusion.DeltaNetDecodeScans, srcs, stackalloc long[] { n });
                int scores = -1;
                for (int s = 0; s < n; s++)
                {
                    int qs = step.View4(q4, dk, kHeads, 1, 1, dk * f, qk * f, qk * f, s * qk * f);
                    int ks = step.View4(k4, dk, kHeads, 1, 1, dk * f, qk * f, qk * f, s * qk * f);
                    int vs = step.View4(v4, dv, vHeads, 1, 1, dv * f, vSeq, vSeq, s * vSeq);
                    int gs = step.View4(g, 1, vHeads, 1, 1, f, vHeads * f, vHeads * f, s * vHeads * f);
                    int bs = step.View4(beta, 1, vHeads, 1, 1, f, vHeads * f, vHeads * f, s * vHeads * f);
                    int s4 = step.Reshape(srcs[5 + s], dk, dv, vHeads, 1);
                    int gdn = step.Op(GraphOp.GatedDeltaNet, [qs, ks, vs, gs, bs, s4], [1]);
                    int newState = step.Op(GraphOp.View, stackalloc[] { gdn },
                        [4, dk, dv, vHeads, 1, dk * f, dk * dv * f, dk * dv * vHeads * f, v * f]);
                    step.Effect(step.Op(GraphOp.Cpy, newState, s4));
                    int one = step.Cont(step.View2(gdn, v, 1, v * f, 0));                                        // [v, 1]
                    scores = scores < 0 ? one : step.Op(GraphOp.Concat, [scores, one], [1]);
                }
                scores = step.Reshape(scores, dv, vHeads, n);
                step.EndFused(stackalloc[] { scores });
                if (packedDecode) step.EndFused(stackalloc[] { scores });

                int gate = packedRows
                    ? step.View3(proj, dv, vHeads, n, dv * f, nb1, channels * f)
                    : step.Reshape(zAll, dv, vHeads, n);
                int gated = GatedNorm(scores, gate, stridedGate: packedRows);
                if (whole) step.EndFused(stackalloc[] { gated });
                return step.MatMul(LayerName(layer, "ssm_out.weight"), step.Reshape(gated, v, n));
            }
        }
    }
}
