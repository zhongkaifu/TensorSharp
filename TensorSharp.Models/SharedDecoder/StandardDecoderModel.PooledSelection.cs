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
    /// A pooled sparse-attention indexer on the shared runtime (Qwen 3.8's QSA, GLM-5.3 Flash's pooled DSA,
    /// docs/design/glm53flash-unified.md G3): cells in pools of <c>ratio</c> consecutive cells. Every step writes its rows'
    /// indexer rows into the layer's extra key cache. A query row scores every pool it can see (complete at or before it) by the
    /// pool's key with the lightning indexer and attends the cells of its top <c>top_k / ratio</c> pools and of its own
    /// incomplete tail pool, under the causal mask. A pool's key reaches the selection in one of two forms, one plan and one
    /// selection for both:
    /// <list type="bullet">
    /// <item><b>Kept</b> (QSA): a cache row is [own | pool key]; the step pools the pools it completes into their last members'
    /// rows (<see cref="EmitPooledRowsWrite"/>), and the selection reads each pool's key, one row a pool
    /// (<see cref="PooledKeysOfPlan"/>). Decode pays nothing to pool; a row costs the pool key's width more.</item>
    /// <item><b>At selection</b> (GLM-5.3 Flash, decision D5, as its legacy executor does): a cache row is the family's own
    /// values only (<see cref="EmitPooledMemberRowsWrite"/>); the selection gathers every complete pool's members from the
    /// cache and pools them when it scores, in F32 (<see cref="PooledKeysAtSelection"/>). No pool key is stored (the KV a
    /// cell is the legacy's) or rounded to the cache's type; the pooling costs a pass over the window a selecting step.</item>
    /// </list>
    /// The family supplies what is its own: the indexer rows, the pooling (<see cref="Graph.GraphPooledKeys"/>), the queries,
    /// the head weights and the dense budget.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Layer <paramref name="layer"/>'s extra key cache for sequence <paramref name="s"/>, [its
        /// <see cref="ExtraKeyCacheWidth"/>, the slot's capacity] in <see cref="PooledKeyCacheFormat"/>: the step's rank's copy
        /// (every rank keeps the whole indexer cache and selects the same pools).</summary>
        protected int PooledKeyCache(GraphStep step, int layer, int s)
        {
            Slot slot = step.Slots[s];
            return step.State(ExtraKeyCache(slot.K, layer, Math.Max(step.Rank, 0)), KvCacheGraphType, ExtraKeyCacheWidth(layer), slot.Capacity, 1);
        }

        /// <summary>The graph type of the extra key caches (the K/V caches').</summary>
        protected int PooledKeyCacheFormat => KvCacheGraphType;

        /// <summary>The pools sequence <paramref name="s"/>'s step pools at a layer of <paramref name="ratio"/>: those it
        /// completes; a decode or verify step pools its last ceil(count / ratio) complete pools (again where they were complete
        /// before: the same values), so its graph is the same at every position.</summary>
        protected static (int First, int Count) PoolSpan(GraphStep step, int s, int ratio)
        {
            int count = step.Counts[s], start = step.Starts[s];
            int end = (start + count) / ratio;
            int first = Math.Max(count <= SmallChunkRows ? end - (count + ratio - 1) / ratio : (start + ratio) / ratio - 1, 0);
            return (first, Math.Max(end - first, 0));
        }

        /// <summary>The members (<paramref name="ratio"/> a pool, in slot order) and last rows of the <paramref name="pools"/>
        /// pools from <paramref name="first"/>.</summary>
        protected static void FillPoolMembers(int ratio, int first, int pools, int[] members, int[] lastRows)
        {
            for (int b = 0; b < pools; b++)
            {
                int pool = first + b;
                lastRows[b] = pool * ratio + ratio - 1;
                for (int i = 0; i < ratio; i++) members[b * ratio + i] = pool * ratio + i;
            }
        }

        /// <summary>The pools sequence <paramref name="s"/>'s step completes (<see cref="PoolSpan"/>) as graph inputs: their
        /// members (I32 [ratio · pools]) and last rows (the cache rows their keys go to), refilled where a decode step advances
        /// (another count of pools is another graph: the advance is refused). (-1, -1, 0) when the step completes none. A family
        /// whose pooling reads the pools' positions (QSA's rotary) builds its own.</summary>
        protected (int Members, int LastRows, int Pools) PoolWriteInputs(GraphStep step, int s, int ratio)
        {
            (int first, int n) = PoolSpan(step, s, ratio);
            if (n <= 0) return (-1, -1, 0);
            var members = new int[ratio * n];
            var lastRows = new int[n];
            FillPoolMembers(ratio, first, n, members, lastRows);
            int membersInput = step.InputI32(members, members.Length);
            int lastInput = step.InputRows(lastRows);
            step.RefillOnAdvance(membersInput, () =>
            {
                (int from, int now) = PoolSpan(step, s, ratio);
                if (now != n) return false;
                FillPoolMembers(ratio, from, n, members, lastRows);
                step.RewriteInput(membersInput, members);
                step.RewriteInput(lastInput, lastRows);
                return true;
            });
            step.RefillOnAdvance(lastInput, () => true);
            return (membersInput, lastInput, n);
        }

        /// <summary>
        /// One sequence's indexer rows into its extra key cache, and the pools its step completes pooled into their last members'
        /// rows. A cache row is [<paramref name="width"/> values of the row's own | <paramref name="dim"/> of its pool's key, set
        /// in the pool's last member once the pool completes]: <paramref name="rows"/> [width, count] F32 go in at
        /// <paramref name="writeRows"/> with a zero pool part; then, after that write, the members' own parts are gathered
        /// ([width, ratio · pools], read back from the cache: the cache's type rounds them as the selection's reads will) and
        /// <paramref name="pool"/> makes the pool keys [dim, pools] from them, which go into the last members' rows beside their
        /// own parts. Returns the last write (an effect of the step unless <paramref name="effect"/> is false: a caller that
        /// closes a region over the writes keeps the last one's effect).
        /// </summary>
        protected static int EmitPooledRowsWrite(GraphStep step, int cache, int kvType, long capacity, int rows, long width, long dim,
            int count, int writeRows, int members, int lastRows, int pools, int ratio, Func<int, int> pool, bool effect = true)
        {
            const long f = sizeof(float);
            // [own | 0]: a row's pool part is written once its pool is complete.
            int packed = step.Op(GraphOp.Concat, stackalloc[]
            {
                step.Cont(rows),
                step.Op(GraphOp.Scale, stackalloc[] { step.Cont(width == dim ? rows : step.View2(rows, dim, count, width * f, 0)) }, default,
                    stackalloc[] { 0f }),
            }, stackalloc long[] { 0 });
            int rowWrite = step.Op(GraphOp.SetRows, cache, step.Reshape(packed, width + dim, count, 1), writeRows);
            step.Effect(rowWrite);
            if (pools <= 0) return rowWrite;

            // The members' own parts (rows of width + dim), read after this step's write.
            int own = step.View2(cache, width, capacity, RowBytes(kvType, width + dim), 0);
            int gathered = step.Op(GraphOp.GetRows, own, members);                                            // [width, ratio · pools]
            int pooled = pool(gathered);                                                                        // [dim, pools]
            // [the last member's own part | the pool key] into the last member's row.
            int lastOwn = step.Cont(step.View2(gathered, width, pools, ratio * width * f, (ratio - 1) * width * f));
            int row = step.Op(GraphOp.Concat, stackalloc[] { lastOwn, step.Reshape(pooled, dim, pools) }, stackalloc long[] { 0 });
            int poolWrite = step.Op(GraphOp.SetRows, cache, step.Reshape(row, width + dim, pools, 1), lastRows);
            if (effect) step.Effect(poolWrite);
            return poolWrite;
        }

        /// <summary>
        /// <see cref="EmitPooledRowsWrite"/> for a decode step's one row of each of several sequences, every one of which pools one
        /// pool (<see cref="GraphCapabilities.SequenceCacheRows"/>): the rows [width, sequences] go into the sequences' caches
        /// together, their pools' members are read back together, and <paramref name="pool"/> makes every sequence's pool key at
        /// once. The same values in every cache: a pool's last member keeps its own part, which the one-sequence form writes
        /// again as it read it. Returns the last write, an effect of the step.
        /// </summary>
        protected static int EmitPooledRowsWrites(GraphStep step, int[] caches, int kvType, int rows, long width, long dim,
            int[] writeRows, int[] members, int[] lastRows, int ratio, Func<int, int> pool)
        {
            const long f = sizeof(float);
            int n = caches.Length;
            long cacheRow = RowBytes(kvType, width + dim);
            int own = width == dim ? rows : step.Cont(step.View2(rows, dim, n, width * f, 0));
            int packed = step.Op(GraphOp.Concat, stackalloc[] { rows, step.Op(GraphOp.Scale, stackalloc[] { own }, default, stackalloc[] { 0f }) }, stackalloc long[] { 0 });
            WriteRows(packed, width + dim, 0, writeRows);

            var reads = new int[2 * n];
            for (int s = 0; s < n; s++) (reads[2 * s], reads[2 * s + 1]) = (caches[s], members[s]);
            step.BeginFused(GraphFusion.SequenceRowReads, reads, stackalloc long[] { width });
            int gathered = -1;
            for (int s = 0; s < n; s++)
            {
                int one = step.Op(GraphOp.GetRows, step.View2(caches[s], width, step.Slots[s].Capacity, cacheRow, 0), members[s]);
                gathered = gathered < 0 ? one : step.Op(GraphOp.Concat, stackalloc[] { gathered, one }, stackalloc long[] { 1 });
            }
            step.EndFused(stackalloc[] { gathered });                                                           // [width, ratio * n]
            return WriteRows(step.Reshape(pool(gathered), dim, n), dim, width, lastRows);

            int WriteRows(int values, long columns, long column, int[] cells)
            {
                var writes = new int[1 + 2 * n];
                writes[0] = values;
                for (int s = 0; s < n; s++) (writes[1 + 2 * s], writes[2 + 2 * s]) = (caches[s], cells[s]);
                step.BeginFused(GraphFusion.SequenceRowWrites, writes, stackalloc long[] { column });
                int last = -1;
                for (int s = 0; s < n; s++)
                {
                    int into = step.View2(caches[s], columns, step.Slots[s].Capacity, cacheRow, RowBytes(kvType, column));
                    last = step.Op(GraphOp.SetRows, into, step.View2(values, columns, 1, columns * f, s * columns * f), cells[s]);
                    if (s + 1 < n) step.Effect(last);
                }
                step.EndFused(stackalloc[] { last });
                step.Effect(last);
                return last;
            }
        }

        /// <summary>
        /// One sequence's indexer rows into its extra key cache in the at-selection form (a cache row is the family's own values
        /// only, no pool part): <paramref name="rows"/> [<paramref name="width"/>, <paramref name="count"/>] F32 go in at
        /// <paramref name="writeRows"/>. Nothing is pooled here; the selection pools the members it reads
        /// (<see cref="PooledKeysAtSelection"/>). Returns the write, an effect of the step.
        /// </summary>
        protected static int EmitPooledMemberRowsWrite(GraphStep step, int cache, int rows, long width, int count, int writeRows)
        {
            int write = step.Op(GraphOp.SetRows, cache, step.Reshape(step.Cont(rows), width, count, 1), writeRows);
            step.Effect(write);
            return write;
        }

        /// <summary>One sequence's selection plan over a window of <paramref name="keys"/> cells as graph inputs: the rows holding
        /// each pool's key in the kept form (I32 [pools]; -1 where the family reads the keys through a strided view or pools at
        /// selection), the cells each pool keeps (I32 [ratio · pools]; a pool not complete in the window keeps none: out of
        /// range), each row's visible pools (F16 [pools, rows]: 0 where complete at or before the row, -inf elsewhere) and each
        /// row's incomplete tail cells (I32 [(ratio - 1) · rows], out of range past the row). In the at-selection form,
        /// <paramref name="Members"/> are the cache rows the pools pool from (I32 [ratio · pools], a pool's members in slot order;
        /// a pool not complete in the window reads row 0, a row every selecting step has written, and is invisible), -1 in the
        /// kept form. <paramref name="FamilyInput"/> is the node the family made with the plan (QSA's head weights), -1 for
        /// none.</summary>
        protected sealed record PooledSelectionPlan(int PooledRows, int Cells, int Visible, int Tail, int FamilyInput, int Members = -1);

        private object _pooledPlanStep;
        private readonly Dictionary<(int Sequence, int Ratio, int Keys, bool StridedKeys, bool AtSelection), PooledSelectionPlan> _pooledPlans = new();

        /// <summary>
        /// Sequence <paramref name="s"/>'s selection plan (<see cref="PooledSelectionPlan"/>): every layer of the step with the same
        /// ratio and window reads the same one (as llama.cpp shares them across layers; each layer had built and refilled its
        /// own on the host at every step: four inputs and their uploads per layer and token, ~80 copies a token at 16K). It follows
        /// the rows' positions: run again one position on, a decode step refills it in place (the same graph: the window, and so
        /// the pools, unchanged). <paramref name="familyInput"/>, where given, makes the family's own input of the plan once, after
        /// the plan's. <paramref name="poolsAtSelection"/>: the at-selection form's plan (the pools' members, no pool-key rows).
        /// </summary>
        protected PooledSelectionPlan PooledSelectionPlanFor(GraphStep step, int s, int ratio, int keys, int count, bool stridedKeys,
            Func<int> familyInput = null, bool poolsAtSelection = false)
        {
            if (!ReferenceEquals(_pooledPlanStep, step))
            {
                _pooledPlanStep = step;
                _pooledPlans.Clear();
            }
            var key = (s, ratio, keys, stridedKeys, poolsAtSelection);
            if (_pooledPlans.TryGetValue(key, out PooledSelectionPlan shared)) return shared;
            int start = step.Starts[s];
            // Pools over the window, complete ones holding cells, the rest padded and invisible.
            int pools = (keys + ratio - 1) / ratio;
            var pooledRows = stridedKeys || poolsAtSelection ? null : new int[pools];  // padded pools read row 0
            var members = poolsAtSelection ? new int[ratio * pools] : null;   // incomplete pools read row 0
            var cells = new int[ratio * pools];           // the members a picked pool keeps (padded: out of range)
            bool structuralVisibility = !step.IsDecode && !step.RecurrentSnapshots && step.UsesStructuralCausalMask(count);
            // A ranked prompt step's ranks share one visibility in a reused buffer (StandardDecoderModel.RankedStepMasks), filled
            // by the first rank: a chunk's plan is never refilled (an advance is a decode step's).
            bool sharedVisible = !structuralVisibility && step.SharedChunkMasks != null && count > SmallChunkRows && !step.IsDecode
                && !step.RecurrentSnapshots;
            bool visibleFilled = false;
            ushort[] visible = structuralVisibility ? null
                : sharedVisible ? step.SharedChunkMasks.Visible((s, ratio, keys, start, count), (long)pools * count, out visibleFilled)
                : new ushort[pools * count];
            bool fillVisible = !visibleFilled;
            var tail = new int[(ratio - 1) * count];      // row q's incomplete pool's cells (out of range past them)
            Array.Fill(cells, keys);
            int previousComplete = 0;
            void Plan(int first)
            {
                int complete = Math.Min(pools, (first + count) / ratio);
                // Most decode steps only change the tail. Update the range that became complete or was rewound.
                if (complete < previousComplete)
                {
                    if (pooledRows != null) Array.Clear(pooledRows, complete, previousComplete - complete);
                    if (members != null) Array.Clear(members, complete * ratio, (previousComplete - complete) * ratio);
                    Array.Fill(cells, keys, complete * ratio, (previousComplete - complete) * ratio);
                }
                for (int b = previousComplete; b < complete; b++)
                {
                    int firstCell = b * ratio;
                    if (pooledRows != null) pooledRows[b] = firstCell + ratio - 1;
                    for (int i = 0; i < ratio; i++)
                    {
                        cells[firstCell + i] = firstCell + i;
                        if (members != null) members[firstCell + i] = firstCell + i;
                    }
                }
                previousComplete = complete;
                for (int r = 0; r < count; r++)
                {
                    int p = first + r, tailStart = (p + 1) / ratio * ratio;
                    if (visible != null && fillVisible)
                    {
                        int visiblePools = Math.Min(pools, (p + 1) / ratio);
                        Span<ushort> maskRow = visible.AsSpan(r * pools, pools);
                        maskRow[..visiblePools].Clear();
                        maskRow[visiblePools..].Fill(0xFC00);
                    }
                    for (int t = 0; t < ratio - 1; t++)
                        tail[r * (ratio - 1) + t] = tailStart + t <= p ? tailStart + t : keys;
                }
            }
            Plan(start);
            int pooledInput = pooledRows == null ? -1 : step.InputI32(pooledRows, pools);
            int membersInput = members == null ? -1 : step.InputI32(members, members.Length);
            int visibleInput = structuralVisibility
                ? step.InputF16(new CausalMaskInput(pools, start, count, floor: 0, blockSize: ratio))
                : step.InputF16Prefix(visible, (long)pools * count, pools, count);
            int cellsInput = step.InputI32(cells, cells.Length), tailInput = step.InputI32(tail, tail.Length);
            int seq = s;
            if (stridedKeys && !step.RecurrentSnapshots) step.LimitAdvance(start, start, seq);
            // One input's refill replans the arrays every input of the plan binds; the others only follow it.
            int replanned = pooledInput >= 0 ? pooledInput : membersInput >= 0 ? membersInput : tailInput;
            step.RefillOnAdvance(replanned, () => { Plan(step.Starts[seq]); return true; });
            if (!structuralVisibility) step.RefillOnAdvance(visibleInput, () => true);
            step.RefillOnAdvance(cellsInput, () => true);
            if (replanned != tailInput) step.RefillOnAdvance(tailInput, () => true);
            var plan = new PooledSelectionPlan(pooledInput, cellsInput, visibleInput, tailInput, familyInput?.Invoke() ?? -1, membersInput);
            _pooledPlans[key] = plan;
            return plan;
        }

        /// <summary>The pool keys [dim, 1, pools] a plan's pools read from their last members' rows of a cache whose rows are
        /// <paramref name="rowWidth"/> wide with the pool key at <paramref name="poolOffset"/> (gathered: F32).</summary>
        protected static int PooledKeysOfPlan(GraphStep step, int cache, int kvType, long capacity, long rowWidth, long poolOffset, long dim,
            PooledSelectionPlan plan, int pools)
            => step.Reshape(step.Op(GraphOp.GetRows, step.View2(cache, dim, capacity, RowBytes(kvType, rowWidth), RowBytes(kvType, poolOffset)),
                plan.PooledRows), dim, 1, pools);

        /// <summary>The pool keys [dim, 1, pools] (F32) of a plan of the at-selection form: every complete pool's members gathered
        /// from the cache (rows <paramref name="rowWidth"/> wide, read whole: F32) and pooled by <paramref name="pool"/> (members
        /// [rowWidth, ratio · pools] in slot order -> [dim, pools]); a pool that is not complete pools row 0's copies, invisible to
        /// every row.</summary>
        protected static int PooledKeysAtSelection(GraphStep step, int cache, int kvType, long capacity, long rowWidth, long dim,
            PooledSelectionPlan plan, int pools, Func<int, int> pool)
        {
            if (plan.Members < 0)
                throw new InvalidOperationException("a kept-form selection plan has no pool members (PooledSelectionPlanFor poolsAtSelection)");
            int gathered = step.Op(GraphOp.GetRows, step.View2(cache, rowWidth, capacity, RowBytes(kvType, rowWidth), 0), plan.Members);
            return step.Reshape(pool(gathered), dim, 1, pools);
        }

        /// <summary>
        /// A sequence's selection over its window: its rows' indexer queries <paramref name="query"/> [d, heads, rows] scored
        /// against every pool's key <paramref name="pooledKeys"/> [d, 1, pools] with the heads' weights <paramref name="weights"/>
        /// [heads, rows] (the lightning indexer: the heads' rectified dot products, weighted and summed, the plan's visibility
        /// added); the top <c>min(pools, topK / ratio)</c> pools picked; and <paramref name="mask"/> [window, rows] kept at the
        /// picked pools' cells and the rows' tail cells, -inf elsewhere. Returns the mask; <paramref name="score"/> and
        /// <paramref name="picks"/> for a layer that shares the selection.
        /// </summary>
        protected static int EmitPooledSelection(GraphStep step, int mask, int query, int pooledKeys, int weights, PooledSelectionPlan plan,
            int ratio, int pools, int topK, int count, out int score, out int picks)
        {
            score = step.Op(GraphOp.LightningIndexer, stackalloc[] { query, pooledKeys, weights, plan.Visible });   // [pools, rows]
            picks = step.Op(GraphOp.TopK, stackalloc[] { score }, stackalloc long[] { Math.Min(pools, topK / ratio) });
            return EmitPooledSelectionMask(step, mask, picks, score, plan, ratio, pools, count);
        }

        /// <summary><paramref name="mask"/> [window, rows] kept at the cells of the pools <paramref name="picks"/> names (those
        /// whose <paramref name="score"/> is above -inf) and at the rows' tail cells, -inf elsewhere (TopKMask).</summary>
        protected static int EmitPooledSelectionMask(GraphStep step, int mask, int picks, int score, PooledSelectionPlan plan, int ratio,
            int pools, int count)
            => step.Op(GraphOp.TopKMask, stackalloc[]
            {
                mask, picks, score, step.Reshape(plan.Cells, ratio, pools), step.Reshape(plan.Tail, ratio - 1, count),
            }, stackalloc long[] { 1, 1, 1 });
    }
}
