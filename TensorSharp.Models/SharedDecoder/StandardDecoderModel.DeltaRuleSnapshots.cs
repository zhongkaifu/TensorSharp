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
    public abstract partial class StandardDecoderModel
    {
        /// <summary>
        /// The gated delta rule of a family's recurrent layers on device states (<see cref="Qwen35RuntimeModel.DeviceGdnState"/>: a
        /// short-conv window and the delta state) whose verify windows leave the live state as it was and keep what the commit of
        /// an accept count needs (Raon-1 nano's RDA layers; GLM-5.3 Flash's KDA layers, docs/design/glm53flash-unified.md G1 and
        /// D3), in one of two forms, chosen by the state (<see cref="Qwen35RuntimeModel.DeviceGdnState.ReplaysVerifyPrefix"/>):
        /// <list type="bullet">
        /// <item><b>Snapshots</b> (Raon's): the state after every row of the window in the state's verify buffer; the commit
        /// copies the kept prefix's state back (no recurrence), at a whole state a verify row (4 MiB a KDA layer of GLM-5.3 Flash's
        /// 64 heads of 128) held by every speculating slot.</item>
        /// <item><b>Saved inputs</b> (GLM-5.3 Flash's KDA commit, D3): the rule's operands of every row (q, k, v, the gate - a
        /// value a head or a channel - and beta) in the state's saved-input buffer; the commit steps the kept rows again on the
        /// live state, as the window's recurrence did (the same op, the same snapshot count, so the same kernel and bits), at
        /// 4 x 128 + 1 values a head a row (128 KiB a GLM-5.3 Flash KDA layer a row) where a snapshot holds 128 x 128 + 128.</item>
        /// </list>
        /// Both copy the conv window after the kept rows from the window's conv history. The family emits what is its own (the
        /// projections, the conv kernel, the q/k/v transforms, the gate and beta, the output norm); <see cref="Emit"/> runs one
        /// sequence's rows over its state and <see cref="Commit"/> settles a verify window. One instance per model: it keeps the
        /// commit programs.
        /// </summary>
        protected sealed class DeltaRuleSnapshots
        {
            private readonly StandardDecoderModel _m;
            private readonly Dictionary<(IntPtr Key, int Kept, int Rows), IGraphPlan> _commits = new();
            private const long F = sizeof(float);

            public DeltaRuleSnapshots(StandardDecoderModel model) => _m = model ?? throw new ArgumentNullException(nameof(model));

            /// <summary>The rule's operands for a sequence's rows from their conv output <paramref name="conv"/> [channels, count]
            /// (after the SiLU): q and k [d, heads, count, 1], v [d, heads, count, 1], the per-channel log decay g
            /// [d, heads, count, 1] and beta [1, heads, count, 1].</summary>
            public delegate (int Q4, int K4, int V4, int G4, int B4) Operands(int conv);

            private bool InPlace => _m.GraphExecutor?.Capabilities.InPlaceStateAlias == true;

            /// <summary>
            /// Sequence <paramref name="s"/>'s rows <paramref name="qkv"/> [channels, count] (the conv's inputs) through its state of
            /// <paramref name="layer"/>: the causal conv over [window | rows] with <paramref name="convWeight"/> [kernel, channels] and a
            /// SiLU, the family's <paramref name="operands"/>, the gated delta rule over <paramref name="heads"/> heads of
            /// <paramref name="headDim"/>; returns the rows' outputs [headDim, heads, count]. A decode row or a prompt chunk leaves the
            /// state and the conv window after its last row; a verify window (<see cref="GraphStep.RecurrentSnapshots"/>, more than one
            /// row) leaves them as they were and writes [its rows' outputs | the state after the last row | a row before | ...] into
            /// the state's verify buffer (snapshots) or its rows' operands into the saved-input buffer (saved inputs), and its conv
            /// inputs into the conv history, which <see cref="Commit"/> reads.
            /// </summary>
            public int Emit(GraphStep step, int s, int layer, int qkv, int convWeight, int heads, int headDim, Operands operands)
            {
                int count = step.Counts[s], d = headDim;
                var state = (Qwen35RuntimeModel.DeviceGdnState)step.SequenceState(s, layer);
                int convRows = state.ConvRows;
                long channels = state.Channels, inner = (long)heads * d;
                int window = step.State(state.Conv, GraphFormat.F32, convRows, channels);
                // A verify window leaves the live state and conv window alone: the commit sets them from its buffers.
                bool keep = step.RecurrentSnapshots && count > 1;

                int convIn = step.Op(GraphOp.Concat, [window, step.Transpose(qkv)], [0]);   // [convRows + count, channels]
                int conv = step.Op(GraphOp.Silu, step.Op(GraphOp.SsmConv, convIn, convWeight));                          // [channels, count]
                (int q4, int k4, int v4, int g4, int b4) = operands(conv);

                long stateFloats = (long)d * d * heads;
                bool viaBacking = InPlace;
                int backing = -1, s4;
                if (viaBacking)
                {
                    backing = step.State(state.Backing, GraphFormat.F32, state.StateOffset + stateFloats);
                    s4 = step.View4(backing, d, d, heads, 1, d * F, (long)d * d * F, stateFloats * F, state.StateOffset * F);
                }
                else
                {
                    s4 = step.Reshape(step.State(state.Ssm, GraphFormat.F32, d, d, heads), d, d, heads, 1);
                }

                int verify = -1;
                bool saves = keep && state.ReplaysVerifyPrefix;
                if (keep)
                {
                    if (state.EnsureSpecBuffers(count)) _m.NoteGraphBindingsChanged();
                    if (saves)
                    {
                        // The rule's operands of the window's rows, each a region of the buffer's capacity in rows.
                        SavedRegions r = Regions(state);
                        int saved = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats);
                        void Save(int source, long width, long offset)
                            => step.Effect(step.Op(GraphOp.Cpy, source, step.View4(saved, width, heads, count, 1, width * F, width * heads * F,
                                width * heads * count * F, offset * F)));
                        Save(q4, r.KeyWidth, r.Q);
                        Save(k4, r.KeyWidth, r.K);
                        Save(v4, r.ValueWidth, r.V);
                        Save(g4, r.GateWidth, r.G);
                        Save(b4, 1, r.Beta);
                    }
                    else verify = step.State(state.Verify, GraphFormat.F32, state.SnapshotCapacity * (state.RowFloats + stateFloats));
                }
                else
                {
                    step.Effect(step.Op(GraphOp.Cpy, step.View2(convIn, convRows, channels, (convRows + count) * F, count * F), window));
                }
                // A window keeps a state after each of its rows either way (the snapshot count selects the recurrence's kernel:
                // the saved form's commit steps the kept rows again at the same count, so on the same kernel and to the same bits).
                int gdn = step.Op(GraphOp.GatedDeltaNet, [q4, k4, v4, g4, b4, s4], [keep ? count : 1]);
                if (keep)
                {
                    // Snapshots: [rows' outputs | state after the last row | state a row before | ...] into the verify buffer (the
                    // saved form leaves them to the step's own memory); the window's conv inputs into the history the commit reads.
                    if (!saves)
                    {
                        long total = inner * count + stateFloats * count;
                        int fallback = step.Op(GraphOp.Cpy, step.View2(gdn, total, 1, total * F, 0), step.View2(verify, total, 1, total * F, 0));
                        step.Alias(gdn, verify, 0, fallback);
                    }
                    int history = step.State(state.ConvHistory, GraphFormat.F32, convRows + state.SnapshotCapacity, channels);
                    step.Effect(step.Op(GraphOp.Cpy, convIn, step.View2(history, convRows + count, channels, (convRows + count) * F, 0)));
                }
                else
                {
                    int newState = step.Op(GraphOp.View, stackalloc[] { gdn },
                        [4, d, d, heads, 1, d * F, (long)d * d * F, stateFloats * F, inner * count * F]);
                    int copy = step.Op(GraphOp.Cpy, newState, s4);
                    if (viaBacking && count == 1)
                        step.Alias(gdn, backing, (state.BackingRows - 1) * state.RowFloats * F, copy);
                    else
                        step.Effect(copy);
                }
                return step.Reshape(step.Cont(step.View2(gdn, inner, count, inner * F, 0)), d, heads, count);
            }

            /// <summary>The active request's states after <paramref name="kept"/> rows of the last <paramref name="rows"/>-row verify,
            /// copied from its verify buffers or stepped again from its saved inputs (0 rows: the live states are still the ones
            /// before the window). One commit program per whole-layer stage and tensor-parallel rank, on that device: each binds
            /// its own layers' states (a rank's states hold its heads).</summary>
            public void Commit(int kept, int rows)
            {
                if (kept == 0) return;
                int stages = _m.Mesh.Stages;
                for (int stage = 0; stage < stages; stage++)
                for (int rank = 0; rank < _m.Mesh.TensorParallel; rank++)
                {
                    IntPtr key = IntPtr.Zero;
                    for (int layer = 0; layer < _m.Config.NumLayers && key == IntPtr.Zero; layer++)
                        if (OnStage(layer, stage) && _m.ActiveRecurrentState(layer, rank) is Qwen35RuntimeModel.DeviceGdnState first
                            && Kept(first) is { } source)
                            key = Identity(source);
                    if (key == IntPtr.Zero) continue;
                    if (stages > 1) _m.EnterGraphStage(stage);
                    try
                    {
                        if (!_commits.TryGetValue((key, kept, rows), out IGraphPlan plan))
                        {
                            plan = _m.CompileForDevice(CommitProgram(kept, rows, stage, rank), stage, rank);
                            _commits[(key, kept, rows)] = plan;
                        }
                        if (!plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty))
                            throw new InvalidOperationException($"{_m.Config.Architecture} recurrent-state commit failed: {plan.LastError}");
                    }
                    finally
                    {
                        if (stages > 1) _m.EnterGraphStage(0);
                    }
                }
            }

            private bool OnStage(int layer, int stage) => _m.OwnsLayer(layer) && _m.Mesh.StageOf(layer) == stage;

            /// <summary>What a commit reads of <paramref name="state"/>'s last window: its snapshots or its saved inputs (null: no
            /// window ran on it).</summary>
            private static Tensor Kept(Qwen35RuntimeModel.DeviceGdnState state)
                => state.ConvHistory == null ? null : state.ReplaysVerifyPrefix ? state.SavedInputs : state.Verify;

            /// <summary>The saved-input buffer's regions (floats from its start) and widths a head: q and k [cap, heads, key],
            /// v [cap, heads, value], the gate [cap, heads, gate] (1 or the key width) and beta [cap, heads].</summary>
            private readonly record struct SavedRegions(long KeyWidth, long ValueWidth, long GateWidth, long Q, long K, long V, long G, long Beta);

            private static SavedRegions Regions(Qwen35RuntimeModel.DeviceGdnState state)
            {
                long heads = state.VHeads, cap = state.SnapshotCapacity;
                long value = state.RowFloats / heads, key = state.StateFloats / state.RowFloats, gate = state.GateFloatsPerRow / heads;
                if (state.Channels != heads * (2 * key + value) || gate * heads != state.GateFloatsPerRow)
                    throw new NotSupportedException($"saved delta-rule inputs need q, k and v of one head count ({state.Channels} channels, " +
                        $"{heads} heads of {key}/{value}, a gate of {state.GateFloatsPerRow})");
                long q = 0, k = q + cap * heads * key, v = k + cap * heads * key, g = v + cap * heads * value, beta = g + cap * heads * gate;
                return new SavedRegions(key, value, gate, q, k, v, g, beta);
            }

            /// <summary>Drop the commit programs (the model's graphs were cleared, or it is disposed).</summary>
            public void Clear()
            {
                foreach (IGraphPlan g in _commits.Values) g.Dispose();
                _commits.Clear();
            }

            /// <summary>Per layer of <paramref name="stage"/> with a verify window on <paramref name="rank"/>: the state after the
            /// kept rows (from the verify buffer, or the kept rows' saved inputs stepped again on the live state), and the conv
            /// window after them from the window's history.</summary>
            private GraphProgram CommitProgram(int kept, int rows, int stage, int rank)
            {
                var g = new GraphProgramBuilder(record: true);
                bool inPlace = InPlace;
                for (int layer = 0; layer < _m.Config.NumLayers; layer++)
                {
                    if (!OnStage(layer, stage)
                        || _m.ActiveRecurrentState(layer, rank) is not Qwen35RuntimeModel.DeviceGdnState state || Kept(state) == null) continue;
                    long stateFloats = state.StateFloats, stateBytes = stateFloats * F;
                    int cap = state.SnapshotCapacity, convRows = state.ConvRows, channels = state.Channels;
                    int backing = inPlace ? Leaf(g, state.Backing, state.StateOffset + stateFloats) : -1;
                    int ssm = inPlace ? -1 : Leaf(g, state.Ssm, state.Ssm.Sizes[2], state.Ssm.Sizes[1], state.Ssm.Sizes[0]);
                    int target = inPlace
                        ? g.Op(GraphOp.View, stackalloc[] { backing }, [1, stateFloats, 1, 1, 1, stateBytes, 0, 0, state.StateOffset * F])
                        : g.Op(GraphOp.Reshape, [ssm], [stateFloats]);
                    int source;
                    if (state.ReplaysVerifyPrefix)
                    {
                        // The kept rows' operands through the rule again from the live state, at the window's snapshot count
                        // (kept states: the same kernel as the window's), the newest state written back over the one it read.
                        SavedRegions r = Regions(state);
                        long heads = state.VHeads;
                        int saved = Leaf(g, state.SavedInputs, state.SavedInputFloats);
                        int Region(long width, long offset) => g.Op(GraphOp.View, stackalloc[] { saved },
                            stackalloc long[] { 4, width, heads, kept, 1, width * F, width * heads * F, width * heads * kept * F, offset * F });
                        // The live state as the window's step bound it: [key, value, heads, 1].
                        int live = inPlace
                            ? g.Op(GraphOp.View, stackalloc[] { backing }, stackalloc long[] { 4, r.KeyWidth, r.ValueWidth, heads, 1, r.KeyWidth * F,
                                r.KeyWidth * r.ValueWidth * F, stateBytes, state.StateOffset * F })
                            : g.Op(GraphOp.Reshape, stackalloc[] { ssm }, stackalloc long[] { r.KeyWidth, r.ValueWidth, heads, 1 });
                        int gdn = g.Op(GraphOp.GatedDeltaNet, stackalloc[]
                        {
                            Region(r.KeyWidth, r.Q), Region(r.KeyWidth, r.K), Region(r.ValueWidth, r.V), Region(r.GateWidth, r.G), Region(1, r.Beta), live,
                        }, stackalloc long[] { kept });
                        source = g.Op(GraphOp.View, [gdn], [1, stateFloats, 1, 1, 1, stateBytes, 0, 0, kept * state.RowFloats * F]);
                    }
                    else
                    {
                        int verify = Leaf(g, state.Verify, cap * (state.RowFloats + stateFloats));
                        long from = state.RowFloats * rows + (rows - kept) * stateFloats;
                        source = g.Op(GraphOp.View, [verify], [1, stateFloats, 1, 1, 1, stateBytes, 0, 0, from * F]);
                    }
                    g.Effect(g.Op(GraphOp.Cpy, source, target));
                    int history = Leaf(g, state.ConvHistory, convRows + cap, channels);
                    long pitch = convRows + rows;   // the window wrote its conv inputs at its own pitch
                    int window = g.Op(GraphOp.View, [history], [2, convRows, channels, 1, 1, pitch * F, 0, 0, kept * F]);
                    g.Effect(g.Op(GraphOp.Cpy, window, Leaf(g, state.Conv, convRows, channels)));
                }
                return g.ToProgram(replayable: true, reorder: false);
            }

            private int Leaf(GraphProgramBuilder g, Tensor t, params long[] ne)
                => g.Leaf(GraphLeafRole.State, GraphFormat.F32, ne, Identity(t), t.Storage.ByteLength, handle: t);

            private IntPtr Identity(Tensor t) => _m.GraphExecutor.Capabilities.BindsHostPointers
                ? TensorComputePrimitives.GetStoragePointer(t)
                : GraphIdentity.Of(t.Storage, t.StorageOffset);
        }
    }
}
