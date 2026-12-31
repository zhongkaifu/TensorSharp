// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.InteropServices;

using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Runtime.Speculative;

namespace TensorSharp.Models
{
    /// <summary>
    /// Verify windows whose proposals branch (<see cref="DraftTree"/>). The rows of such a window lie in the caches one after
    /// another, as a chain's do, whatever they follow. What makes them a tree is in the step's inputs alone: a row stands at the
    /// position after its parent's, and its masks leave it the cache before the window, the rows of the window it follows and
    /// itself (<see cref="WindowTree"/>). So every layer computes it as it computes the row of a chain that holds the same tokens,
    /// a step of one width serves every tree of that many rows, and a kept step is refilled with the next one's.
    /// <para>The commit keeps one path. Its rows on the main chain are where they belong; those of a branch stand behind rows that
    /// were not kept, and are moved to the cells of their positions, in the trunk's caches and in the drafter's rings
    /// (<see cref="MoveKeptRows"/>); a recurrent layer steps its state over the path's rows (<see cref="CommitRecurrentPath"/>). What
    /// follows then finds the caches a chain of the same tokens leaves.</para>
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>
        /// Whether this family's layers compute a row of a window from the rows it follows alone, wherever they stand: its attention
        /// reads the runtime's masks and positions, and a layer that passes a state from row to row passes it along the tree
        /// (<see cref="GraphStep.TreeColumns"/>, <see cref="GraphStep.TreeFollows"/>, <see cref="CommitRecurrentPath"/>). A family says so
        /// once its branching windows are checked against the chains they hold.
        /// </summary>
        protected virtual bool VerifiesBranches => false;

        /// <summary>Tests: every window is a chain.</summary>
        internal bool TreeVerifyDisabledForTests { get; set; }

        /// <summary>Verifies of windows that branched, and those of them whose commit moved rows (tests check the route).</summary>
        internal int TreeVerifySteps { get; private set; }
        internal int TreeRowMoves { get; private set; }

        /// <summary>The widest window whose proposals may branch: as wide as a verify's (<see cref="TreeWindow"/>) where the drafter says
        /// what else it would propose (<see cref="DraftsLattices"/>).</summary>
        public int BatchedSpecTreeWindow(int sequences) => DraftsLattices ? TreeWindow(sequences) : 0;

        /// <summary>The widest window of branching rows this model verifies: a drafter's (<see cref="BatchedSpecWindow"/>), where its layers
        /// follow the runtime's masks and positions and the caches' rows can be moved; else 0.</summary>
        private int TreeWindow(int sequences)
            => VerifiesBranches && !TreeVerifyDisabledForTests && MovesCacheRows ? Math.Min(BatchedSpecWindow(sequences), SmallChunkRows) : 0;

        /// <summary>Whether rows of the caches can be moved within them (<see cref="MoveCacheRows"/>): caches of whole floats on one device
        /// whose newest bytes are host memory.</summary>
        private bool MovesCacheRows
            => _mesh.IsSingleDevice && !IsMultiNodePipeline && LayerSplitGroup == null && _backend is BackendType.GgmlMetal or BackendType.GgmlCpu
               && KvGgmlType(_kvCacheDtype.ToDType()) is GraphFormat.F16 or GraphFormat.F32;

        /// <summary>How the rows of a verify's windows follow one another: each row's depth (the rows between it and its window's first,
        /// which is where it stands past it) and the rows it sees.</summary>
        internal sealed class WindowTree
        {
            /// <summary>The rows of a window whose ancestors a word's bits name.</summary>
            public const int MostRows = 64;

            private readonly int[] _depths;
            private readonly ulong[] _sees;

            /// <param name="window">The rows of each window.</param>
            /// <param name="parents">[sequences * window]: the row of its window each row follows, -1 for a window's first.</param>
            public WindowTree(int window, ReadOnlySpan<int> parents)
            {
                if (window is < 1 or > MostRows || parents.Length % window != 0)
                    throw new ArgumentOutOfRangeException(nameof(window), window, $"{parents.Length} rows are no windows of so many.");
                Window = window;
                _depths = new int[parents.Length];
                _sees = new ulong[parents.Length];
                for (int r = 0; r < parents.Length; r++)
                {
                    int row = r % window, parent = parents[r];
                    if (row == 0 ? parent != -1 : (uint)parent >= (uint)row)
                        throw new ArgumentException($"Row {row} of a window cannot follow row {parent}.", nameof(parents));
                    _depths[r] = row == 0 ? 0 : _depths[r - row + parent] + 1;
                    _sees[r] = (row == 0 ? 0UL : _sees[r - row + parent]) | 1UL << row;
                }
            }

            public int Window { get; }

            /// <summary>The rows that row <paramref name="row"/> of sequence <paramref name="sequence"/>'s window follows.</summary>
            public int Depth(int sequence, int row) => _depths[sequence * Window + row];

            /// <summary>Those rows and the row itself, a bit each.</summary>
            public ulong Sees(int sequence, int row) => _sees[sequence * Window + row];

            /// <summary>The row that it follows, -1 for its window's first.</summary>
            public int Parent(int sequence, int row) => 63 - BitOperations.LeadingZeroCount(Sees(sequence, row) & ~(1UL << row));
        }

        /// <summary>The windows of the verify that is running, where they branch (<see cref="GraphRequest.Tree"/>): its step reads them as
        /// it is traced and whenever it is advanced to them. Set like <see cref="_tracingRowSteps"/>.</summary>
        private WindowTree _windowTree;

        /// <summary>The rows that the rows of the verify being set up follow (null: each the one before). Kept beside its other
        /// arguments, so that a verify tried again after making room is the same.</summary>
        private int[] _verifyParents;

        /// <summary>The rows each request keeps of the windows being committed, where they branched (null: a window's first ones).</summary>
        private int[][] _keptPaths;

        /// <summary>As <see cref="CommitRecurrentPrefix"/>, for a window whose proposals branched: the active request's recurrent states after
        /// the last verify's first row and its rows <paramref name="path"/> (<paramref name="kept"/> - 1 of them), each following the one
        /// before.</summary>
        protected virtual void CommitRecurrentPath(int kept, int rows, ReadOnlySpan<int> path)
            => throw new NotSupportedException($"{Config.Architecture} commits no recurrent state along a branch of a window.");

        public bool TryBatchedSpecVerifyTree(IReadOnlyList<string> requestIds, int[] positions, int window, int[] tokens, int[] parents,
            int[] drawn, float[] features, ref float[] scratch, long scratchLength, out float[] logits)
        {
            logits = null;
            if (window > TreeWindow(requestIds.Count)) return false;
            _verifyParents = parents;
            try
            {
                if (!TryVerifySlots(requestIds, positions, window, tokens, null, features, out logits, drawn)) return false;
            }
            finally
            {
                _verifyParents = null;
            }
            TreeVerifySteps++;
            return true;
        }

        public void CommitBatchedSpecVerifyTree(IReadOnlyList<string> requestIds, int[] positions, int[] kept, int[][] paths)
        {
            ArgumentNullException.ThrowIfNull(paths);
            RestorePrimaryCache();
            KeptVerify rings = _keptVerify;
            for (int i = 0; i < requestIds.Count; i++)
            {
                if (paths[i] is not { } path) continue;
                if (path.Length != kept[i] - 1)
                    throw new ArgumentException($"{requestIds[i]} keeps {kept[i]} rows along a path of {path.Length}.", nameof(paths));
                if (!_slots.TryGetValue(requestIds[i], out Slot slot))
                    throw new InvalidOperationException($"{requestIds[i]} has no slot to commit.");
                MoveKeptRows(requestIds[i], slot, positions[i], path, rings);
                // A verify that returned the features for the rings' rows: the path's side by side, as a chain's lie.
                if (rings is { Followed: false, Features: { } features })
                    for (int d = 0, width = DFlashSettings.FeatureSize; d < path.Length; d++)
                        if (path[d] != d + 1)
                            Array.Copy(features, (long)(i * rings.Window + path[d]) * width, features, (long)(i * rings.Window + d + 1) * width, width);
            }
            _keptPaths = paths;
            try
            {
                CommitBatchedSpecVerify(requestIds, positions, kept);
            }
            finally
            {
                _keptPaths = null;
            }
        }

        /// <summary>
        /// The rows <paramref name="path"/> of the window that <paramref name="slot"/> took from <paramref name="start"/> on, each to the
        /// cell a chain of them has there (row path[d] to start + d + 1, a cell no later row of the path stands before), in every
        /// layer's caches and, where the verify wrote them, in the request's draft ring. The rows are not computed again and not
        /// converted: what the caches hold of them is what the chain's step writes.
        /// </summary>
        private void MoveKeptRows(string requestId, Slot slot, int start, int[] path, KeptVerify rings)
        {
            int first = 0;
            while (first < path.Length && path[first] == first + 1) first++;
            if (first == path.Length) return;
            int count = path.Length - first;
            var from = new long[count];
            var to = new long[count];
            for (int i = 0; i < count; i++)
            {
                from[i] = start + path[first + i];
                to[i] = start + first + i + 1;
            }
            var caches = new List<MovedCache>(2 * slot.K.Length + 2 * (rings is { Followed: true } ? DFlashSettings.NumLayers : 0));
            // The caches of the layers the verify ran, a family's extra ones among them.
            for (int e = 0; e < slot.K.Length; e++)
            {
                if (CacheLayer(e) >= Config.NumLayers) continue;
                if (e >= TotalLayers && _extraCaches[e - TotalLayers].Spec.Ratio != 1)
                    throw new NotSupportedException($"{Config.Architecture}: the rows of a compressed cache cannot be moved one by one.");
                Add(slot.K[e]?[0], RingOf(e) > 0);
                Add(e < slot.V.Length ? slot.V[e]?[0] : null, RingOf(e) > 0);
            }
            if (rings is { Followed: true })
            {
                (Tensor[] k, Tensor[] v, _, _) = DFlashRingOf(requestId, mayTake: false);
                if (k == null) throw new InvalidOperationException($"{requestId} has no draft ring to commit.");
                for (int l = 0; l < k.Length; l++)
                {
                    Add(k[l], ring: true);
                    Add(v[l], ring: true);
                }
            }
            if (!GgmlBasicOps.MoveCacheRows(CollectionsMarshal.AsSpan(caches), from, to))
                throw new InvalidOperationException($"{Config.Architecture}: the rows of {requestId}'s kept path could not be moved.");
            TreeRowMoves++;

            // (A ring has at most its cells: a cache of a slot shorter than its ring is a linear one, whose positions are its rows.)
            void Add(Tensor cache, bool ring)
            {
                if (cache == null) return;
                long heads = cache.Sizes[0], cells = cache.Sizes[1], bytes = cache.Storage.ByteLength;
                caches.Add(new MovedCache(TensorComputePrimitives.GetStoragePointer(cache), bytes, heads, bytes / heads / cells, ring ? cells : 0));
            }
        }

        protected sealed partial class GraphStep
        {
            private const ushort Closed = 0xFC00;   // -inf (F16)

            /// <summary>The proposals of the step's windows branch (<see cref="WindowTree"/>): its rows' positions and masks follow the tree
            /// of the verify it runs for, as it is traced and at each advance.</summary>
            internal bool Branches { get; }

            /// <summary>How far past its sequence's first row row <paramref name="i"/> of sequence <paramref name="s"/> stands: its place,
            /// or its depth in the window's tree.</summary>
            internal int RowDepth(int s, int i) => Branches ? _m._windowTree.Depth(s, i) : i;

            /// <summary>What the step's trees give its convolutions (their taps) and recurrences (0), by sequence.</summary>
            private Dictionary<(int Sequence, int Taps), int> _treeInputs;

            /// <summary>
            /// Where the rows of sequence <paramref name="s"/>'s branching window find the inputs of a causal convolution of
            /// <paramref name="taps"/> taps, as columns of [the taps - 1 inputs before the window | the window's rows]: I32 [rows * taps], every
            /// row's oldest input, then every row's next one. The newest is the row's own, the one before it that of the row it follows.
            /// </summary>
            internal int TreeColumns(int s, int taps)
            {
                if (_treeInputs != null && _treeInputs.TryGetValue((s, taps), out int node)) return node;
                int count = Counts[s], past = taps - 1;
                var columns = new int[count * taps];
                Fill();
                node = InputI32(columns, columns.Length, InputKind.Refill);
                RefillOnAdvance(node, Fill);
                return (_treeInputs ??= new())[(s, taps)] = node;

                bool Fill()
                {
                    for (int row = 0; row < count; row++)
                        for (int t = past, column = past + row; t >= 0; t--)
                        {
                            columns[t * count + row] = column;
                            column = column < past ? column - 1 : past + _m._windowTree.Parent(s, column - past);
                        }
                    return true;
                }
            }

            /// <summary>Which rows of sequence <paramref name="s"/>'s branching window each of them follows: F32 [rows, rows], 1 at (j, r) where row r
            /// follows row j or is it, else 0.</summary>
            internal int TreeFollows(int s)
            {
                if (_treeInputs != null && _treeInputs.TryGetValue((s, 0), out int node)) return node;
                int count = Counts[s];
                var follows = new float[count * count];
                Fill();
                node = InputF32(follows, InputKind.Refill, [count, count]);
                RefillOnAdvance(node, Fill);
                return (_treeInputs ??= new())[(s, 0)] = node;

                bool Fill()
                {
                    for (int r = 0; r < count; r++)
                        for (int j = 0; j < count; j++) follows[r * count + j] = _m._windowTree.Sees(s, r) >> j & 1;
                    return true;
                }
            }

            /// <summary>The masks of this step's trees by what fills them: every layer of one geometry reads the same input.</summary>
            private Dictionary<(int Cells, int Offset, int Start, int Count, int Sequence, int Band, int Ring), int> _treeMasks;

            /// <summary>
            /// The F16 mask [<paramref name="cells"/>, count] of sequence <paramref name="sequence"/>'s rows whose windows branch
            /// (<see cref="Branches"/>), over cache rows [<paramref name="offset"/>, offset + cells), or a ring's cells: a row, which stands
            /// at start + its depth, sees the cache before the window, the rows of the window it follows and itself, those in the cells
            /// they were written to (start + their place); of all these only what lies within <paramref name="band"/> positions of it
            /// (0: any) and not below the sequence's attention floor. An advance refills it for the next window's tree.
            /// </summary>
            private int TreeMask(int cells, int offset, int start, int count, int sequence, int band, int ring)
            {
                var key = (cells, offset, start, count, sequence, band, ring);
                if (_treeMasks != null && _treeMasks.TryGetValue(key, out int cached)) return cached;
                var mask = GC.AllocateUninitializedArray<ushort>(checked(cells * count));   // the fill writes every cell
                int at = start, floor = FloorOf(sequence);
                Fill();
                int node = Leaf(GraphLeafRole.Input, GraphFormat.F16, stackalloc long[] { cells, count }, IntPtr.Zero, 0);
                AddInput(node, Pin(mask), mask.LongLength * sizeof(ushort), values: mask);
                RefillOnAdvance(node, () =>
                {
                    int from = at;
                    at = Starts[sequence];
                    // (A long cache's mask is not filled whole at every step: the last window's cells are closed, then those before
                    // this one opened.)
                    if (band == 0 && ring == 0 && at >= from) Move(from);
                    else Fill();
                    return true;
                });
                if (ring == 0) LimitAdvance(start, offset + cells - count, sequence);
                (_treeMasks ??= new())[key] = node;
                return KeepMaskValues(node, mask);

                void Fill()
                {
                    for (int q = 0; q < count; q++)
                    {
                        Span<ushort> row = mask.AsSpan(q * cells, cells);
                        int lo = Lowest(q);
                        row.Fill(Closed);
                        if (ring > 0)
                        {
                            int cell = lo % ring, n = Math.Max(0, at - lo), first = Math.Min(n, ring - cell);
                            row.Slice(cell, first).Clear();
                            row[..(n - first)].Clear();
                        }
                        else Open(row, lo - offset, at - offset);
                        OpenWindow(row, q, lo);
                    }
                }

                void Move(int from)
                {
                    for (int q = 0; q < count; q++)
                    {
                        Span<ushort> row = mask.AsSpan(q * cells, cells);
                        int lo = Lowest(q), window = Math.Clamp(from - offset, 0, cells);
                        row.Slice(window, Math.Min(count, cells - window)).Fill(Closed);
                        Open(row, Math.Max(lo, from) - offset, at - offset);
                        OpenWindow(row, q, lo);
                    }
                }

                // The lowest position row q sees.
                int Lowest(int q) => band > 0 ? Math.Max(floor, at + RowDepth(sequence, q) - band + 1) : floor;

                static void Open(Span<ushort> row, int from, int to)
                {
                    from = Math.Clamp(from, 0, row.Length);
                    row[from..Math.Clamp(to, from, row.Length)].Clear();
                }

                void OpenWindow(Span<ushort> row, int q, int lo)
                {
                    for (ulong sees = _m._windowTree.Sees(sequence, q); sees != 0; sees &= sees - 1)
                    {
                        int place = BitOperations.TrailingZeroCount(sees);
                        if (at + RowDepth(sequence, place) < lo) continue;
                        int cell = ring > 0 ? (at + place) % ring : at + place - offset;
                        if ((uint)cell < (uint)row.Length) row[cell] = 0;
                    }
                }
            }
        }
    }
}
