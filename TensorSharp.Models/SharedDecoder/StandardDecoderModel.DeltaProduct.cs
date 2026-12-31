// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    public abstract partial class StandardDecoderModel
    {
        /// <summary>
        /// The gated delta product of a family's recurrent layers (Mistral 5's GDP layers): a delta rule that makes several
        /// Householder updates of its state a token, on device states (<see cref="Qwen35RuntimeModel.DeviceGdnState"/>: a short-conv
        /// window and a state of <c>value x key</c> a head). For one token, per head, with the state S [value, key]:
        /// <list type="number">
        /// <item>the projections [q | k_1..k_r | v_1..v_r] (the queries of every head, then each update's keys of every head, then each
        /// update's values) pass a causal depthwise convolution over the rows before them and a SiLU;</item>
        /// <item>q and every k are divided by sqrt(|x|^2 + <see cref="KeyNormEps"/>);</item>
        /// <item>S decays once, by exp(softplus(alpha + dt) * a), a being negative;</item>
        /// <item>S += beta_j (v_j - S k_j) k_j^T for j = 1..r in order, beta = sigmoid(the beta projection);</item>
        /// <item>the output is S q / sqrt(key), times the SiLU of the output gate, RMS-normed a head and scaled.</item>
        /// </list>
        /// As ops, one token is r rows of the gated delta rule (<see cref="GraphOp.GatedDeltaNet"/>) whose decay is zero on every row but
        /// the first and whose output is read on the last, on a square state: the values are padded with zeros up to the key width, which
        /// leaves the extra state rows zero.
        /// <para>
        /// A verify window (<see cref="GraphStep.RecurrentSnapshots"/>, more than one row) leaves the live state and conv window as they were and
        /// saves the rule's operands of its rows (the convolution's outputs, the decays and the betas) and its conv inputs;
        /// <see cref="Commit"/> runs the kept rows through the same rule again, on the live state. One instance per model: it keeps the
        /// commit programs. Where a window's proposals branch (<see cref="GraphStep.Branches"/>), a row's convolution reads the inputs of the
        /// rows it follows and its state is the live one behind their updates; the commit keeps the rows of one path.
        /// </para>
        /// <para>
        /// An executor that commits windows by itself (<see cref="IHostStateGraphExecutor.TryCommitDeltaProductWindows"/>) takes those of every
        /// request in one call, which may return with the device still at work: the next window is drafted meanwhile, and its verify runs behind
        /// the commit. As programs they are one for every buffer, width and kept count, each waited for.
        /// </para>
        /// <para>
        /// Both are fused regions (<see cref="GraphFusion.DeltaProduct"/>, <see cref="GraphFusion.DeltaProductCommit"/>): an executor with
        /// kernels for them runs a layer's rows, of every sequence, as one node.
        /// </para>
        /// </summary>
        protected sealed class DeltaProductStates
        {
            /// <summary>The epsilon under the square root of the keys' and queries' L2 norm.</summary>
            public const float KeyNormEps = 1e-6f;

            private const long F = sizeof(float);
            private readonly StandardDecoderModel _m;
            private readonly Geometry _layers;
            private readonly Dictionary<(IntPtr Key, int Kept, int Rows, int Stage, int Rank, bool Path), CommitPlan> _commits = new();
            private readonly List<DeltaProductWindowCommit> _windows = [];   // of one direct commit, and the rows of their paths
            private readonly List<int> _paths = [];

            /// <summary>Tests: windows are committed by the programs alone.</summary>
            public bool CommitsByProgram { get; set; }

            /// <summary>Tests: a direct commit returns once the device has made it.</summary>
            public bool WaitsForCommits { get; set; }

            /// <summary>A commit's program compiled, and its inputs where it keeps the rows of a path: those rows I32 [kept] and the columns of the
            /// window's history that its last inputs then stand in I32 [taps - 1].</summary>
            private readonly record struct CommitPlan(IGraphPlan Plan, int Rows, int Columns);

            /// <summary>The layers' shape. <paramref name="DecayMin"/>: the log decay is clamped to [DecayMin, 0] where it is negative.
            /// <paramref name="OutputNormEps"/>: the epsilon of the output's RMS norm.</summary>
            public readonly record struct Geometry(int Heads, int KeyDim, int ValueDim, int Updates, int ConvKernel, float DecayMin, float OutputNormEps)
            {
                /// <summary>The channels of [q | k_1..k_r | v_1..v_r], which the convolution runs over.</summary>
                public int Channels => Heads * (KeyDim + Updates * (KeyDim + ValueDim));
                /// <summary>The width of a row's output (and of its gate).</summary>
                public int Inner => Heads * ValueDim;
                public int Betas => Heads * Updates;
                public long StateFloats => (long)Heads * ValueDim * KeyDim;
            }

            /// <summary>What a layer gives the rule for the step's rows: the queries <paramref name="Q"/> [key * heads, rows], the keys
            /// <paramref name="K"/> [key * heads * updates, rows] and the values <paramref name="V"/> [value * heads * updates, rows] (every head's
            /// of the first update, then the next's), the output gate's logits [inner, rows], the decays' logits <paramref name="Alpha"/> [heads,
            /// rows] and the betas' <paramref name="Beta"/> [heads * updates, rows]; and the layer's weights: the conv kernel [taps, channels],
            /// dt and a [heads] and the output norm's scale [inner].</summary>
            public readonly record struct Operands(int Q, int K, int V, int Gate, int Alpha, int Beta, int ConvKernel, int DtBias, int A, int OutputNorm);

            public DeltaProductStates(StandardDecoderModel model, Geometry geometry)
            {
                _m = model ?? throw new ArgumentNullException(nameof(model));
                _layers = geometry;
            }

            /// <summary>What a step's graph has of a layer: every head, or a tensor-parallel rank's block of them (its rows of the operands, its
            /// conv channels and its states).</summary>
            private Geometry Local => _layers with { Heads = _layers.Heads / _m.ShardDegree };

            /// <summary>A layer's state for one sequence. Its verify windows save their rows' operands (<see cref="Qwen35RuntimeModel.DeviceGdnState.SavedInputs"/>).</summary>
            public RecurrentState CreateState(IAllocator allocator, IGraphExecutor executor, Func<Tensor, IntPtr> hostPointer)
                => new Qwen35RuntimeModel.DeviceGdnState(allocator, executor, hostPointer, Local.ConvKernel - 1, Local.Channels, Local.Heads, Local.ValueDim, Local.KeyDim,
                    replaysVerifyPrefix: true, gateFloatsPerRow: Local.Betas);

            private bool InPlace => _m.GraphExecutor?.Capabilities.InPlaceStateAlias == true;

            /// <summary>The rows of every sequence of <paramref name="step"/> through its state of <paramref name="layer"/>: the outputs
            /// [inner, rows], gated and normed, before the layer's output projection.</summary>
            public int Emit(GraphStep step, int layer, in Operands x)
            {
                (int heads, long channels, long inner, int betas) = (Local.Heads, Local.Channels, Local.Inner, Local.Betas);
                var memory = new Memory[step.Sequences];
                for (int s = 0; s < memory.Length; s++) memory[s] = SequenceMemory(step, s, layer);
                BeginRegion(step, x, memory);
                int qkv = step.Op(GraphOp.Concat, [step.Op(GraphOp.Concat, [x.Q, x.K], [0]), x.V], [0]);                        // [channels, rows]
                int decay = step.Op(GraphOp.Mul, step.Op(GraphOp.Softplus, step.Op(GraphOp.Add, x.Alpha, x.DtBias)), x.A);      // [heads, rows]
                if (Local.DecayMin < 0f) decay = step.Op(GraphOp.Clamp, [decay], default, [Local.DecayMin, 0f]);
                int beta = step.Op(GraphOp.Sigmoid, x.Beta);                                                                     // [heads * updates, rows]
                int gate = step.Op(GraphOp.Silu, x.Gate);                                                                        // [inner, rows]

                int output = -1;
                for (int s = 0; s < step.Sequences; s++)
                {
                    int count = step.Counts[s];
                    int y = EmitRule(step, s, memory[s], count, SequenceRows(step, s, qkv, channels), SequenceRows(step, s, decay, heads),
                        SequenceRows(step, s, beta, betas), x.ConvKernel);                                                          // [value, heads, count]
                    int gated = step.Op(GraphOp.Mul, step.Reshape(y, inner, count), SequenceRows(step, s, gate, inner));
                    int normed = step.Op(GraphOp.RmsNorm, [step.Reshape(gated, Local.ValueDim, heads, count)], default,
                        [Local.OutputNormEps]);
                    int part = step.Op(GraphOp.Mul, step.Reshape(normed, inner, count), x.OutputNorm);
                    output = output < 0 ? part : step.Op(GraphOp.Concat, [output, part], [1]);
                }
                step.EndFused([output]);
                return output;
            }

            /// <summary>One sequence's memory as nodes of the step: its conv window [taps - 1, channels] and state [key, value, heads, 1], and
            /// where its rows are a verify window, which leaves both as they are, what their operands are saved in and their conv inputs
            /// [taps - 1 + rows, channels] (else -1).</summary>
            private readonly record struct Memory(int Window, int State, int Saved, int History, Qwen35RuntimeModel.DeviceGdnState Of);

            private Memory SequenceMemory(GraphStep step, int s, int layer)
            {
                var state = (Qwen35RuntimeModel.DeviceGdnState)step.SequenceState(s, layer);
                (int count, int convRows, long channels) = (step.Counts[s], state.ConvRows, Local.Channels);
                (int saved, int history) = (-1, -1);
                if (step.RecurrentSnapshots && count > 1)
                {
                    if (state.EnsureSpecBuffers(count)) _m.NoteGraphBindingsChanged();
                    saved = step.State(state.SavedInputs, GraphFormat.F32, state.SavedInputFloats);
                    history = step.View2(step.State(state.ConvHistory, GraphFormat.F32, convRows + state.SnapshotCapacity, channels),
                        convRows + count, channels, (convRows + count) * F, 0);
                }
                int live = InPlace
                    ? step.View4(step.State(state.Backing, GraphFormat.F32, state.StateOffset + Local.StateFloats), Local.KeyDim, Local.ValueDim, Local.Heads, 1,
                        Local.KeyDim * F, (long)Local.KeyDim * Local.ValueDim * F, Local.StateFloats * F, state.StateOffset * F)
                    : step.Reshape(step.State(state.Ssm, GraphFormat.F32, Local.KeyDim, Local.ValueDim, Local.Heads), Local.KeyDim, Local.ValueDim, Local.Heads, 1);
                return new Memory(step.State(state.Conv, GraphFormat.F32, convRows, channels), live, saved, history, state);
            }

            private void BeginRegion(GraphStep step, in Operands x, ReadOnlySpan<Memory> memory)
            {
                var inputs = new List<int>(10 + 4 * memory.Length) { x.Q, x.K, x.V, x.Gate, x.Alpha, x.Beta, x.ConvKernel, x.DtBias, x.A, x.OutputNorm };
                var ip = new List<long>(5 + 2 * memory.Length) { Local.KeyDim, Local.ValueDim, Local.Heads, Local.Updates, Local.ConvKernel };
                for (int s = 0; s < memory.Length; s++)
                {
                    inputs.Add(memory[s].Window);
                    inputs.Add(memory[s].State);
                    ip.Add(step.Counts[s]);
                    ip.Add(memory[s].Saved >= 0 ? memory[s].Of.SavedInputRows : 0);
                    if (memory[s].Saved < 0) continue;
                    inputs.Add(memory[s].Saved);
                    inputs.Add(memory[s].History);
                }
                for (int s = 0; step.Branches && s < memory.Length; s++) inputs.Add(step.TreeColumns(s, Local.ConvKernel));
                step.BeginFused(GraphFusion.DeltaProduct, CollectionsMarshal.AsSpan(inputs), CollectionsMarshal.AsSpan(ip),
                    [Local.OutputNormEps, KeyNormEps, Local.DecayMin]);
            }

            /// <summary>Sequence <paramref name="s"/>'s rows of a step-wide node [width, rows]. ggml-vulkan binds an operand at the device's
            /// storage-offset alignment, so rows whose width is no multiple of 256 bytes are copied.</summary>
            private static int SequenceRows(GraphStep step, int s, int all, long width)
            {
                if (step.Sequences == 1) return all;
                int rows = step.View2(all, width, step.Counts[s], width * F, step.First[s] * width * F);
                return width * F % 256 == 0 ? step.Cont(rows) : step.Op(GraphOp.Cont, rows);
            }

            private int EmitRule(GraphStep step, int s, in Memory of, int count, int qkv, int decay, int beta, int convKernel)
            {
                (int heads, long channels, int convRows) = (Local.Heads, Local.Channels, of.Of.ConvRows);
                int convIn = step.Op(GraphOp.Concat, [of.Window, step.Transpose(qkv)], [0]);    // [convRows + count, channels]
                int conv = step.Op(GraphOp.Silu, step.Branches ? TreeConv(step, s, convIn, convKernel, count)
                    : step.Op(GraphOp.SsmConv, convIn, convKernel));                                                                 // [channels, count]

                // A verify window leaves the live state and conv window alone: the commit sets them from its buffers.
                bool keep = of.Saved >= 0;
                if (keep)
                {
                    (long decayAt, long betaAt) = SavedOffsets(of.Of);
                    int saved = of.Saved;
                    void Save(int source, long width, long offset)
                        => step.Effect(step.Op(GraphOp.Cpy, source, step.View2(saved, width, count, width * F, offset * F)));
                    Save(conv, channels, 0);
                    Save(decay, heads, decayAt);
                    Save(beta, Local.Betas, betaAt);
                    step.Effect(step.Op(GraphOp.Cpy, convIn, of.History));
                }
                else
                {
                    step.Effect(step.Op(GraphOp.Cpy, step.View2(convIn, convRows, channels, (convRows + count) * F, count * F), of.Window));
                }

                if (step.Branches) return TreeRule(step, s, conv, decay, beta, of.State, count);
                int rule = Rule(step, conv, decay, beta, of.State, count);
                if (!keep) step.Effect(step.Op(GraphOp.Cpy, NewState(step, rule, count), of.State));
                // The outputs of each token's last update, their first ValueDim values (the rest are the padding's zeros).
                long row = (long)Local.KeyDim * heads;
                return step.Cont(step.View3(rule, Local.ValueDim, heads, count, Local.KeyDim * F, Local.Updates * row * F, (Local.Updates - 1) * row * F));
            }

            /// <summary>The convolution [channels, count] of a window whose rows branch, each row's inputs gathered from the rows it follows.</summary>
            private int TreeConv(GraphStep step, int s, int convIn, int convKernel, int count)
            {
                long channels = Local.Channels;
                int taps = Local.ConvKernel, sum = -1;
                int inputs = step.Op(GraphOp.GetRows, step.Op(GraphOp.Cont, step.Transpose(convIn)), step.TreeColumns(s, taps));   // [channels, count * taps]
                int kernel = step.Op(GraphOp.Cont, step.Transpose(convKernel));                                                    // [channels, taps]
                for (int t = 0; t < taps; t++)
                {
                    int part = step.Op(GraphOp.Mul, step.View2(inputs, channels, count, channels * F, t * count * channels * F),
                        step.View2(kernel, channels, 1, channels * F, t * channels * F));
                    sum = sum < 0 ? part : step.Op(GraphOp.Add, sum, part);
                }
                return sum;
            }

            /// <summary>The rule's outputs [value, heads, count] for a window whose rows branch: each row's from a pass of its own over the rows up
            /// to it, of which those it does not follow neither decay the state nor update it.</summary>
            private int TreeRule(GraphStep step, int s, int conv, int decay, int beta, int live, int count)
            {
                long channels = Local.Channels, heads = Local.Heads, betas = Local.Betas, row = (long)Local.KeyDim * heads;
                int follows = step.TreeFollows(s), all = -1;                                                                         // [count, count]
                for (int r = 0; r < count; r++)
                {
                    int rows = r + 1, seen = step.View2(follows, 1, rows, F, (long)r * count * F);
                    int Own(int x, long width) => step.Op(GraphOp.Mul, step.View2(x, width, rows, width * F, 0), seen);
                    int rule = Rule(step, step.View2(conv, channels, rows, channels * F, 0), Own(decay, heads), Own(beta, betas), live, rows);
                    int y = step.Op(GraphOp.Cont, step.View3(rule, Local.ValueDim, heads, 1, Local.KeyDim * F, row * F, ((long)Local.Updates * rows - 1) * row * F));
                    all = all < 0 ? y : step.Op(GraphOp.Concat, [all, y], [2]);
                }
                return all;
            }

            /// <summary>The updates of <paramref name="count"/> tokens on the state <paramref name="live"/> [key, value, heads, 1], from their
            /// convolved rows [channels, count], log decays [heads, count] and betas [heads * updates, count]: the gated delta rule's result over
            /// updates * count rows, [key, heads] outputs a row and then the state [key, key, heads].</summary>
            private int Rule(IGraphOpEmitter e, int conv, int decay, int beta, int live, long count)
            {
                long heads = Local.Heads, dk = Local.KeyDim, dv = Local.ValueDim, updates = Local.Updates, rows = updates * count;
                int Block(long width, long columns, long offset) => e.Op(GraphOp.Cont,
                    [e.Op(GraphOp.View, [conv], [4, width, heads, columns, count, width * F, width * heads * F, Local.Channels * F, offset * F])]);
                int Unit(int x) => e.Op(GraphOp.Scale, [e.Op(GraphOp.RmsNorm, [x], default, [KeyNormEps / dk])], default, [1f / MathF.Sqrt(dk)]);
                int Shape(int x, long a, long b, long c, long d) => e.Op(GraphOp.Reshape, [x], [a, b, c, d]);

                int k = Unit(Block(dk, updates, heads * dk));                                                                      // [key, heads, updates, count]
                // Only the last update's output is read: the rows before it take any query.
                int q = Unit(Block(dk, 1, 0));
                if (updates > 1) q = e.Op(GraphOp.Concat, [Block(dk, updates - 1, heads * dk), q], [2]);
                int v = e.Op(GraphOp.Pad, [Block(dv, updates, heads * dk * (1 + updates))], [dk - dv, 0, 0, 0]);
                int g = e.Op(GraphOp.Pad, [Shape(decay, 1, heads, 1, count)], [0, 0, updates - 1, 0]);
                int square = e.Op(GraphOp.Pad, [live], [0, dk - dv, 0, 0]);
                return e.Op(GraphOp.GatedDeltaNet,
                [
                    Shape(q, dk, heads, rows, 1), Shape(k, dk, heads, rows, 1), Shape(v, dk, heads, rows, 1),
                    Shape(g, 1, heads, rows, 1), Shape(beta, 1, heads, rows, 1), square,
                ], [1]);
            }

            /// <summary>The state [key, value, heads, 1] in the result of <see cref="Rule"/> over <paramref name="count"/> tokens.</summary>
            private int NewState(IGraphOpEmitter e, int rule, long count)
            {
                long heads = Local.Heads, dk = Local.KeyDim;
                return e.Op(GraphOp.View, [rule],
                    [4, dk, Local.ValueDim, heads, 1, dk * F, dk * dk * F, dk * dk * heads * F, dk * heads * Local.Updates * count * F]);
            }

            /// <summary>Where a window's log decays and betas begin in the saved inputs (floats), after room for every row's convolved channels.</summary>
            private (long Decay, long Beta) SavedOffsets(Qwen35RuntimeModel.DeviceGdnState state)
            {
                long rows = state.SavedInputRows, decay = rows * Local.Channels;
                return (decay, decay + rows * Local.Heads);
            }

            private bool CommitsDirectly => InPlace && !CommitsByProgram && _m.Mesh.IsSingleDevice && !_m.RankGraphs && _m.LayerSplitGroup == null
                && _m.GraphExecutor is IHostStateGraphExecutor { CanCommitDeltaProductWindows: true };

            /// <summary>The states of <paramref name="slots"/> after the <paramref name="kept"/> rows that each keeps of its last window, their first
            /// ones or the first and those of <paramref name="paths"/>, in one call of the executor's. False, with nothing written, where the
            /// commit programs have to.</summary>
            internal bool TryCommit(ReadOnlySpan<Slot> slots, ReadOnlySpan<int> kept, int[][] paths)
            {
                if (!CommitsDirectly) return false;
                try
                {
                    for (int s = 0; s < slots.Length; s++)
                    {
                        if (slots[s].VerifyRows <= 1) continue;
                        int path = AddPath(kept[s], paths?[s]);
                        for (int layer = 0; layer < _m.Config.NumLayers; layer++)
                            if (_m.OwnsLayer(layer) && slots[s].Recurrent?[layer]?[0] is Qwen35RuntimeModel.DeviceGdnState { ConvHistory: not null, SavedInputs: not null } state)
                                AddWindow(state, kept[s], slots[s].VerifyRows, path);
                    }
                    return RunWindows();
                }
                finally { ForgetWindows(); }
            }

            /// <summary>Where the rows of a path begin among those of the call, -1 for a window's first ones.</summary>
            private int AddPath(int kept, ReadOnlySpan<int> path)
            {
                bool along = false;
                for (int i = 0; i < path.Length; i++) along |= path[i] != i + 1;
                if (!along) return -1;
                if (path.Length != kept - 1) throw new ArgumentException($"{kept} rows are no path of {path.Length}.", nameof(path));
                int at = _paths.Count;
                _paths.Add(0);
                foreach (int row in path) _paths.Add(row);
                return at;
            }

            private void AddWindow(Qwen35RuntimeModel.DeviceGdnState state, int kept, int rows, int path)
                => _windows.Add(new(Identity(state.Conv), Identity(state.Backing), Identity(state.SavedInputs), Identity(state.ConvHistory),
                    state.StateOffset * F, rows, state.SavedInputRows, kept, path));

            private bool RunWindows()
                => _windows.Count > 0 && ((IHostStateGraphExecutor)_m.GraphExecutor).TryCommitDeltaProductWindows(
                    new(Local.KeyDim, Local.ValueDim, Local.Heads, Local.Updates, Local.ConvKernel, KeyNormEps),
                    CollectionsMarshal.AsSpan(_windows), CollectionsMarshal.AsSpan(_paths), WaitsForCommits);

            private void ForgetWindows()
            {
                _windows.Clear();
                _paths.Clear();
            }

            private bool TryCommitActive(int kept, int rows, ReadOnlySpan<int> path)
            {
                if (!CommitsDirectly) return false;
                try
                {
                    int along = AddPath(kept, path);
                    for (int layer = 0; layer < _m.Config.NumLayers; layer++)
                        if (Windowed(layer, 0, 0) is { } state) AddWindow(state, kept, rows, along);
                    return RunWindows();
                }
                finally { ForgetWindows(); }
            }

            /// <summary>The active request's states after <paramref name="kept"/> rows of the last <paramref name="rows"/>-row verify window (0 rows:
            /// they still are the states before it): its first ones or, of a window that branched, its first and the rows
            /// <paramref name="path"/>, each following the one before. One commit program per whole-layer stage and tensor-parallel rank, on
            /// that device.</summary>
            public unsafe void Commit(int kept, int rows, ReadOnlySpan<int> path = default)
            {
                if (kept == 0 || TryCommitActive(kept, rows, path)) return;
                bool along = false;
                for (int i = 0; i < path.Length; i++) along |= path[i] != i + 1;
                int[] order = null, columns = null;
                if (along)
                {
                    if (path.Length != kept - 1) throw new ArgumentException($"{kept} rows are no path of {path.Length}.", nameof(path));
                    order = new int[kept];
                    path.CopyTo(order.AsSpan(1));
                    int past = Local.ConvKernel - 1;
                    columns = new int[past];
                    for (int e = 0; e < past; e++) columns[e] = kept + e < past ? kept + e : past + order[kept + e - past];
                }
                int stages = _m.Mesh.Stages;
                for (int stage = 0; stage < stages; stage++)
                for (int rank = 0; rank < _m.Mesh.TensorParallel; rank++)
                {
                    IntPtr key = IntPtr.Zero;
                    for (int layer = 0; layer < _m.Config.NumLayers && key == IntPtr.Zero; layer++)
                        if (Windowed(layer, stage, rank) is { } first) key = Identity(first.SavedInputs);
                    if (key == IntPtr.Zero) continue;
                    if (stages > 1) _m.EnterGraphStage(stage);
                    try
                    {
                        if (!_commits.TryGetValue((key, kept, rows, stage, rank, along), out CommitPlan plan))
                        {
                            GraphProgram program = CommitProgram(kept, rows, stage, rank, along, out int orderNode, out int columnsNode);
                            plan = new CommitPlan(_m.CompileForDevice(program, stage, rank), orderNode, columnsNode);
                            _commits[(key, kept, rows, stage, rank, along)] = plan;
                        }
                        bool done;
                        fixed (int* o = order, c = columns)
                            done = along
                                ? plan.Plan.Run([plan.Rows, plan.Columns], [(IntPtr)o, (IntPtr)c], [order.LongLength * sizeof(int), columns.LongLength * sizeof(int)])
                                : plan.Plan.Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty);
                        if (!done) throw new InvalidOperationException($"{_m.Config.Architecture} recurrent-state commit failed: {plan.Plan.LastError}");
                    }
                    finally
                    {
                        if (stages > 1) _m.EnterGraphStage(0);
                    }
                }
            }

            /// <summary>The active request's state of <paramref name="layer"/> on a stage's rank, where a verify window ran on it.</summary>
            private Qwen35RuntimeModel.DeviceGdnState Windowed(int layer, int stage, int rank)
                => _m.OwnsLayer(layer) && _m.Mesh.StageOf(layer) == stage
                    && _m.ActiveRecurrentState(layer, rank) is Qwen35RuntimeModel.DeviceGdnState { ConvHistory: not null, SavedInputs: not null } state ? state : null;

            /// <summary>Drop the commit programs (the model's graphs were cleared, or it is disposed).</summary>
            public void Clear()
            {
                foreach (CommitPlan plan in _commits.Values) plan.Plan.Dispose();
                _commits.Clear();
            }

            /// <summary>Per layer with a verify window: the kept rows' saved operands through the rule on the live state, and the conv window
            /// after them from the window's history. With <paramref name="along"/> the rows are those of a path, which the program takes as
            /// inputs (<see cref="CommitPlan"/>).</summary>
            private GraphProgram CommitProgram(int kept, int rows, int stage, int rank, bool along, out int order, out int columns)
            {
                var g = new GraphProgramBuilder(record: true);
                order = along ? g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [kept], IntPtr.Zero, 0) : -1;
                columns = along ? g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [Local.ConvKernel - 1], IntPtr.Zero, 0) : -1;
                bool inPlace = InPlace;
                long heads = Local.Heads, dk = Local.KeyDim, dv = Local.ValueDim, stateBytes = Local.StateFloats * F, pitch = Local.ConvKernel - 1 + rows;
                var windows = new List<Memory>();
                for (int layer = 0; layer < _m.Config.NumLayers; layer++)
                {
                    if (Windowed(layer, stage, rank) is not { } state) continue;
                    int live = inPlace
                        ? g.Op(GraphOp.View, [Leaf(g, state.Backing, state.StateOffset + Local.StateFloats)],
                            [4, dk, dv, heads, 1, dk * F, dk * dv * F, stateBytes, state.StateOffset * F])
                        : g.Op(GraphOp.Reshape, [Leaf(g, state.Ssm, dk, dv, heads)], [dk, dv, heads, 1]);
                    // The window wrote its conv inputs at its own pitch.
                    int history = g.Op(GraphOp.View, [Leaf(g, state.ConvHistory, state.ConvRows + state.SnapshotCapacity, Local.Channels)],
                        [2, pitch, Local.Channels, 1, 1, pitch * F, 0, 0, 0]);
                    windows.Add(new Memory(Leaf(g, state.Conv, state.ConvRows, Local.Channels), live, Leaf(g, state.SavedInputs, state.SavedInputFloats), history, state));
                }

                var inputs = new List<int>(4 * windows.Count);
                var ip = new List<long>(5 + 3 * windows.Count) { dk, dv, heads, Local.Updates, Local.ConvKernel };
                foreach (Memory w in windows)
                {
                    inputs.AddRange(new[] { w.Window, w.State, w.Saved, w.History });
                    ip.AddRange(new long[] { rows, w.Of.SavedInputRows, kept });
                }
                for (int w = 0; along && w < windows.Count; w++) inputs.Add(order);
                g.BeginFused(GraphFusion.DeltaProductCommit, CollectionsMarshal.AsSpan(inputs), CollectionsMarshal.AsSpan(ip), [KeyNormEps]);
                foreach (Memory w in windows)
                {
                    (long decayAt, long betaAt) = SavedOffsets(w.Of);
                    (int saved, int keptRows) = (w.Saved, order);
                    int Rows(long width, long offset, long count) => g.Op(GraphOp.View, [saved], [2, width, count, 1, 1, width * F, 0, 0, offset * F]);
                    int Saved(long width, long offset) => along ? g.Op(GraphOp.GetRows, Rows(width, offset, rows), keptRows) : Rows(width, offset, kept);
                    int rule = Rule(g, Saved(Local.Channels, 0), Saved(heads, decayAt), Saved(Local.Betas, betaAt), w.State, kept);
                    g.Effect(g.Op(GraphOp.Cpy, NewState(g, rule, kept), w.State));
                    int window = along
                        ? g.Op(GraphOp.Transpose, g.Op(GraphOp.GetRows, g.Op(GraphOp.Cont, g.Op(GraphOp.Transpose, w.History)), columns))
                        : g.Op(GraphOp.View, [w.History], [2, w.Of.ConvRows, Local.Channels, 1, 1, pitch * F, 0, 0, kept * F]);
                    g.Effect(g.Op(GraphOp.Cpy, window, w.Window));
                }
                g.EndFused(ReadOnlySpan<int>.Empty);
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
