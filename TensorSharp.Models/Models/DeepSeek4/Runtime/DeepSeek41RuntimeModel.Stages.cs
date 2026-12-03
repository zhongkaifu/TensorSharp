// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4.1 over the runtime's layer split (whole-layer stages, each its own graph on its own device): what one stage's
    /// layers make that a later stage's layers read crosses the boundary (the legacy's stage state, docs/design/deepseek-unified.md
    /// G12):
    /// <list type="bullet">
    /// <item>the <b>delayed hyper-connection gate</b> (the last block's pre gate) and, where a boundary falls inside an index
    /// group, its index source's <b>indexer queries and head weights</b> (the next stage scores the group's keys again, from its
    /// own copy of them, to the same selection): the stage carry, a row each;</item>
    /// <item>the <b>compressed and indexer rows</b> a KV source wrote this step, for the later stages whose layers read its caches:
    /// each such stage keeps a mirror of the source's two caches (extra caches of its first reading layer) and writes the rows the
    /// previous stage hands it (<see cref="StandardDecoderModel.EmitStageExtra"/>; every row the source wrote, a row replay's
    /// skipped positions' too).</item>
    /// </list>
    /// The candidate filter's mask does not cross a boundary yet (it is active past <c>candidate_top_k</c> blocks of compressed
    /// rows, 16,384 on the released checkpoints): a step that needs it there is refused, never run without it.
    /// </summary>
    internal sealed partial class DeepSeek41RuntimeModel
    {
        private bool Staged => Mesh is { Stages: > 1 };

        private int StageOf(int layer) => Mesh?.StageOf(layer) ?? 0;

        /// <summary>The layer of <paramref name="stage"/> holding the mirror of KV source <paramref name="source"/>'s caches: its
        /// first reader there (-1: the stage holds the source or none of its readers).</summary>
        private int MirrorOwner(int source, int stage)
        {
            if (!Staged || StageOf(source) == stage) return -1;
            for (int l = source + 1; l < Config.NumLayers; l++)
                if (_kvSource[l] == source && StageOf(l) == stage) return l;
            return -1;
        }

        /// <summary>The layer whose extra caches hold the compressed rows <paramref name="layer"/> reads: its KV source, or the
        /// mirror of it on the layer's stage.</summary>
        private int CacheLayerOf(int layer)
        {
            int source = _kvSource[layer];
            return source < 0 || !Staged || StageOf(source) == StageOf(layer) ? source : MirrorOwner(source, StageOf(layer));
        }

        /// <summary>Whether KV source <paramref name="source"/> has a reader on a stage after <paramref name="stage"/>.</summary>
        private bool ReadAfter(int source, int stage)
        {
            for (int l = source + 1; l < Config.NumLayers; l++)
                if (_kvSource[l] == source && StageOf(l) > stage) return true;
            return false;
        }

        // ---------------------------------------------------------------- the carry

        /// <summary>A row of the carry: the delayed gate, then the crossing index group's queries [indexer dim, heads] and head
        /// weights [heads] (zeros where no group crosses or it is dense this step).</summary>
        protected override int StageCarryWidth => _hc + (_indexerHeads > 0 ? _indexerHeads * (_indexerDim + 1) : 0);

        /// <summary>What the step's stage received (the carry's index part) and the layers it emitted.</summary>
        private int _carriedQueries = -1, _carriedWeights = -1, _lastLayer = -1;
        private float[] _receivedRows;

        protected override void TakeStageCarry(GraphStep step, int carry)
        {
            NodesOf(step, -1);
            DelayedGate(step);
            const long f = sizeof(float);
            int rows = step.Rows, width = StageCarryWidth;
            _delayedGate = step.Cont(step.View2(carry, _hc, rows, width * f, 0));
            if (_indexerHeads > 0)
            {
                long q = (long)_indexerHeads * _indexerDim;
                _carriedQueries = step.Reshape(step.Cont(step.View2(carry, q, rows, width * f, _hc * f)), _indexerDim, _indexerHeads, rows);
                _carriedWeights = step.Cont(step.View2(carry, _indexerHeads, rows, width * f, (_hc + q) * f));
            }
        }

        protected override int EmitStageCarry(GraphStep step)
        {
            int gate = DelayedGate(step);
            if (gate < 0) throw new InvalidOperationException($"{Family}: no delayed gate at the stage's end.");
            if (_indexerHeads <= 0) return gate;
            int rows = step.Rows, ix = CrossingIndexSource(_lastLayer + 1);
            long q = (long)_indexerHeads * _indexerDim;
            int queries = -1, weights = -1;
            if (ix >= 0 && StageOf(ix) == StageOf(_lastLayer))
            {
                LayerNodes nodes = NodesOf(step, ix);
                (queries, weights) = (nodes.IndexerQueries, nodes.IndexerWeights);
            }
            else if (ix >= 0)
                (queries, weights) = (_carriedQueries, _carriedWeights);
            int index = queries >= 0
                ? step.Op(GraphOp.Concat, stackalloc[] { step.Reshape(queries, q, rows), weights }, stackalloc long[] { 0 })
                : step.ConstantInputF32(new float[(q + _indexerHeads) * rows], q + _indexerHeads, rows);
            return step.Op(GraphOp.Concat, stackalloc[] { gate, index }, stackalloc long[] { 0 });
        }

        /// <summary>The index source whose selection a layer from <paramref name="cut"/> on reads from before it (-1: none).</summary>
        private int CrossingIndexSource(int cut)
        {
            for (int l = cut; l < Config.NumLayers; l++)
                if (_indexSource[l] >= 0 && _indexSource[l] < cut) return _indexSource[l];
            return -1;
        }

        // ---------------------------------------------------------------- the mirrored rows

        /// <summary>This step's KV-source writes: the source, the sequence, its cache rows (at the step's current positions: an
        /// advanced step asks again), and the rows' compressed keys [head, n] and indexer keys [indexer dim, n].</summary>
        private readonly List<(int Source, int Sequence, int[] Rows, Func<int[]> RowsNow, int Compressed, int Indexer)> _writes = new();

        /// <summary>The records of the source writes (<see cref="WriteCompressed"/>), for the stages that mirror them: the rows as
        /// written (a row replay may cut the step's rows before the stage ends), and how an advanced step finds its own.</summary>
        private void NoteSourceWrite(int source, int sequence, int[] rows, Func<int[]> rowsNow, int compressed, int indexer)
        {
            if (Staged && ReadAfter(source, StageOf(source))) _writes.Add((source, sequence, (int[])rows.Clone(), rowsNow, compressed, indexer));
        }

        /// <summary><paramref name="now"/> the first time (the step's trace), the run's values from <paramref name="later"/>
        /// after (an advanced step's refills: the previous stage's extra of that run, <see cref="StandardDecoderModel.StageExtraOfRun"/>).</summary>
        private static Func<T> TracedThenRun<T>(T now, Func<T> later)
        {
            bool traced = false;
            return () =>
            {
                if (traced) return later();
                traced = true;
                return now;
            };
        }

        /// <summary>The received values a stage passes on to the stages after <paramref name="stage"/> (rows of
        /// <see cref="MirrorRowWidth"/>), empty for none (an advanced step with no extra refuses: its length differs).</summary>
        private float[] PassedOn(float[] received, int stage)
        {
            if (received == null) return Array.Empty<float>();
            int width = MirrorRowWidth;
            var keep = new List<float>();
            for (long at = 0; at + width <= received.Length; at += width)
                if (ReadAfter((int)received[at], stage))
                    keep.AddRange(new ArraySegment<float>(received, (int)at, width));
            return keep.ToArray();
        }

        /// <summary>The received rows of KV source <paramref name="source"/> for sequence <paramref name="sequence"/> (their cache rows,
        /// compressed keys and indexer keys, in the order received), or empty arrays where <paramref name="values"/> holds none.</summary>
        private (int[] Rows, float[] Compressed, float[] Indexer) ReceivedOf(float[] values, int source, int sequence)
        {
            int width = MirrorRowWidth;
            var offsets = new List<long>();
            if (values != null)
                for (long at = 0; at + width <= values.Length; at += width)
                    if ((int)values[at] == source && (int)values[at + 1] == sequence) offsets.Add(at);
            int n = offsets.Count;
            var rows = new int[n];
            var compressed = new float[(long)_headDim * n];
            var indexer = new float[(long)_indexerDim * n];
            for (int i = 0; i < n; i++)
            {
                long at = offsets[i];
                rows[i] = (int)values[at + 2];
                Array.Copy(values, at + 3, compressed, (long)i * _headDim, _headDim);
                Array.Copy(values, at + 3 + _headDim, indexer, (long)i * _indexerDim, _indexerDim);
            }
            return (rows, compressed, indexer);
        }

        /// <summary>Per block: the source, the sequence and the cache row, then its compressed key and its indexer key.</summary>
        private int MirrorRowWidth => 3 + _headDim + _indexerDim;

        protected override int EmitStageExtra(GraphStep step, out long floats)
        {
            floats = 0;
            int stage = StageOf(_lastLayer), width = MirrorRowWidth;
            var parts = new List<int>();
            long blocks = 0;
            // What an earlier stage handed this one for a stage after it (an advanced step passes on that run's).
            float[] passed = PassedOn(_receivedRows, stage);
            if (passed.Length > 0)
            {
                parts.Add(FollowF32(step, TracedThenRun(passed, () => PassedOn(StageExtraOfRun, stage)), width, passed.Length / width));
                blocks += passed.Length / width;
            }
            foreach (var (source, sequence, written, rowsNow, compressed, indexer) in _writes)
            {
                if (!ReadAfter(source, stage)) continue;
                float[] Head(int[] rows)
                {
                    var head = new float[3L * rows.Length];
                    for (int i = 0; i < rows.Length; i++) (head[3 * i], head[3 * i + 1], head[3 * i + 2]) = (source, sequence, rows[i]);
                    return head;
                }
                int n = written.Length;
                parts.Add(step.Op(GraphOp.Concat, stackalloc[]
                {
                    step.Op(GraphOp.Concat, stackalloc[] { FollowF32(step, TracedThenRun(Head(written), () => Head(rowsNow())), 3, n), compressed },
                        stackalloc long[] { 0 }), indexer,
                }, stackalloc long[] { 0 }));
                blocks += n;
            }
            if (parts.Count == 0) return -1;
            int all = parts[0];
            for (int i = 1; i < parts.Count; i++) all = step.Op(GraphOp.Concat, stackalloc[] { all, parts[i] }, stackalloc long[] { 1 });
            floats = blocks * width;
            return all;
        }

        /// <summary>The rows the stages before wrote into a KV source whose readers this stage holds: into this stage's mirror of
        /// it, before any of its layers read it.</summary>
        protected override void TakeStageExtra(GraphStep step, int from, float[] values)
        {
            NodesOf(step, -1);
            _receivedRows = values;
            int stage = StageOf(from), width = MirrorRowWidth, kvType = KvCacheGraphType;
            var groups = new List<(int Source, int Sequence)>();
            for (long at = 0; at + width <= values.Length; at += width)
            {
                var key = ((int)values[at], (int)values[at + 1]);
                if (MirrorOwner(key.Item1, stage) >= 0 && !groups.Contains(key)) groups.Add(key);
            }
            foreach (var (source, sequence) in groups)
            {
                int owner = MirrorOwner(source, stage);
                var (rows, compressed, indexer) = ReceivedOf(values, source, sequence);
                int n = rows.Length;
                // An advanced step writes that run's received rows (the same count a source and sequence, else it is traced).
                Slot slot = step.Slots[sequence];
                Tensor comp = ExtraCacheOf(slot.K, owner, 0, step.RankIndex), lid = ExtraCacheOf(slot.K, owner, 1, step.RankIndex);
                int writeRows = FollowRows(step, TracedThenRun(rows, () => ReceivedOf(StageExtraOfRun, source, sequence).Rows));
                step.Effect(step.Op(GraphOp.SetRows, step.State(lid, kvType, _indexerDim, lid.Sizes[1], 1),
                    FollowF32(step, TracedThenRun(indexer, () => ReceivedOf(StageExtraOfRun, source, sequence).Indexer), _indexerDim, n, 1), writeRows));
                step.Effect(step.Op(GraphOp.SetRows, step.State(comp, kvType, _headDim, comp.Sizes[1], 1),
                    FollowF32(step, TracedThenRun(compressed, () => ReceivedOf(StageExtraOfRun, source, sequence).Compressed), _headDim, n, 1), writeRows));
            }
        }
    }
}
