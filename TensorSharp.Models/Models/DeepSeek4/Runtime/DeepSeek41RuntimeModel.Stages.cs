// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Threading;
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
    /// skipped positions' too);</item>
    /// <item>the candidate source's <b>pooled block scores</b> [blocks, count] (active past <c>candidate_top_k</c> blocks of
    /// compressed rows, 16,384 on the released checkpoints), for the later stages' index layers it masks: in the same extra, as
    /// records of the mirror rows' width; a later stage keeps the same best blocks of them, so its mask is the source's.</item>
    /// </list>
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

        /// <summary>Whether KV source <paramref name="source"/> has a reader on a stage after <paramref name="stage"/> (the candidate
        /// records' <see cref="CandidateRecord"/>: whether an index layer the candidate filter masks is there).</summary>
        private bool ReadAfter(int source, int stage)
        {
            if (source == CandidateRecord) return CandidateReadAfter(stage);
            for (int l = source + 1; l < Config.NumLayers; l++)
                if (_kvSource[l] == source && StageOf(l) > stage) return true;
            return false;
        }

        /// <summary>Whether a layer on a stage after <paramref name="stage"/> selects through an index source after the candidate
        /// source (its keys masked to the candidate blocks).</summary>
        private bool CandidateReadAfter(int stage)
        {
            if (_candidateSource < 0) return false;
            for (int l = _candidateSource + 1; l < Config.NumLayers; l++)
                if (_indexSource[l] > _candidateSource && StageOf(l) > stage) return true;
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

        /// <summary>Per block: the source, the sequence and the cache row, then its compressed key and its indexer key. A candidate
        /// record: <see cref="CandidateRecord"/>, the sequence and the record's index, then the next values of the sequence's pooled
        /// block scores.</summary>
        private int MirrorRowWidth => 3 + _headDim + _indexerDim;

        /// <summary>The source field of a record of the candidate source's pooled block scores (no layer is negative).</summary>
        private const int CandidateRecord = -1;

        /// <summary>The records [<see cref="MirrorRowWidth"/>, n] of sequence <paramref name="s"/>'s pooled block scores
        /// <paramref name="pooled"/> [blocks, count] (zeros after the last value).</summary>
        private int CandidateRecords(GraphStep step, int s, int pooled, long values, out long records)
        {
            int payload = MirrorRowWidth - 3;
            records = (values + payload - 1) / payload;
            int flat = step.Reshape(pooled, values);
            long pad = records * payload - values;
            if (pad > 0) flat = step.Op(GraphOp.Concat, stackalloc[] { flat, step.ConstantInputF32(new float[pad], pad) }, stackalloc long[] { 0 });
            var head = new float[3 * records];
            for (long r = 0; r < records; r++) (head[3 * r], head[3 * r + 1], head[3 * r + 2]) = (CandidateRecord, s, r);
            return step.Op(GraphOp.Concat, stackalloc[] { step.ConstantInputF32(head, 3, records), step.Reshape(flat, payload, records) },
                stackalloc long[] { 0 });
        }

        /// <summary>The first <paramref name="n"/> pooled block scores of sequence <paramref name="s"/> in <paramref name="values"/>
        /// (its candidate records in order), or null where it holds none (or too few).</summary>
        private float[] CandidatePayload(float[] values, int s, long n)
        {
            if (values == null) return null;
            int width = MirrorRowWidth, payload = width - 3;
            var result = new float[n];
            long got = 0;
            for (long at = 0; at + width <= values.Length && got < n; at += width)
            {
                if ((int)values[at] != CandidateRecord || (int)values[at + 1] != s) continue;
                long r = (long)values[at + 2], take = Math.Min(payload, n - r * payload);
                if (r * payload != got || take <= 0) return null;
                Array.Copy(values, at + 3, result, got, take);
                got += take;
            }
            return got == n ? result : null;
        }

        /// <summary>The candidate mask of sequence <paramref name="s"/> on a stage after the candidate source's (index layer
        /// <paramref name="layer"/>): of the pooled block scores the source's stage handed on.</summary>
        private int CarriedCandidateMask(GraphStep step, int layer, int s, int visibleMask, int padded)
        {
            int count = step.Counts[s], blocks = (padded + _candidateBlock - 1) / _candidateBlock;
            long n = (long)blocks * count;
            if (Staged && StageOf(_candidateSource) != StageOf(layer) && CandidateScoresOnDevice(step, s, n) is int onDevice and >= 0)
                return CandidateFromPooled(step, step.Reshape(onDevice, blocks, count), visibleMask, blocks);
            if (!Staged || StageOf(_candidateSource) == StageOf(layer) || CandidatePayload(_receivedRows, s, n) is not { } scores)
                throw new InvalidOperationException($"{Family} layer {layer}: no candidate filter of layer {_candidateSource} for this selection " +
                    $"({blocks} blocks x {count} rows, sequence {s}).");
            int pooled = FollowF32(step, TracedThenRun(scores, () => CandidatePayload(StageExtraOfRun, s, n) ?? Array.Empty<float>()), blocks, count);
            return CandidateFromPooled(step, pooled, visibleMask, blocks);
        }

        // ---------------------------------------------------------------- the extra on the devices

        /// <summary>
        /// Whether the stage extra goes to the next stage on the devices where the rows do (StandardDecoderModel's
        /// StageExtraOnDevice): its records are described by <see cref="ExtraGroup"/>s on the emitting step, so the next stage
        /// writes its mirrors and reads the candidate scores from the device copy without the host reading it.
        /// </summary>
        /// <remarks>
        /// The host's read-back stops pipelined stages overlapping: with the extra through the host V4.1 1017's pp4096 over four
        /// direct-CUDA stages ran at 625 tok/s against the legacy's 694 and the device extra's ~809. The device path had drifted
        /// on a long decode (four ggml_cuda stages, decode-heavy paired NLL against the legacy, 2,303 prefilled and 2,304 decoded:
        /// x1.083, the signed dNLL per 256 decode steps rising to +0.10..+0.14 from step ~256 on): a KV source's rows passed on
        /// through a middle stage (<see cref="EmitStageExtra"/>) kept the writer's traced rows object, which stops moving once
        /// the writer's stage is traced again at a compressed-row bucket of its own while the middle stage advances, so the last
        /// stage wrote its mirror at stale rows. With the passed-on rows following each run the same NLL is x0.998 (t -1.32), each
        /// window within +-0.016, its chunks' sums those of the extra through the host bit for bit (direct CUDA: x1.0017).
        /// Reproducers, managed and ggml_cuda: DeepSeek41RuntimeGoldensTests.KvSourceRowsPassedOnThroughAMiddleStageFollowTheRun*.
        /// </remarks>
        protected override bool StageExtraOnDevice => StageExtraOnDeviceForTests.Value ?? true;

        /// <summary>Tests: the stage extra on the devices (true, as without a value) or through the host (false) in this flow
        /// (<see cref="StageExtraOnDevice"/>).</summary>
        internal static readonly AsyncLocal<bool?> StageExtraOnDeviceForTests = new();

        /// <summary>A run of the stage extra's records: a KV source's rows for a sequence (<see cref="Rows"/>: their cache rows in
        /// the emitting step's last run, a row replay's skipped positions' too) or a sequence's candidate scores
        /// (<see cref="Source"/> <see cref="CandidateRecord"/>, <see cref="Values"/> of them).</summary>
        private sealed record ExtraGroup(int Source, int Sequence, int Records, int Offset, RunRows Rows, long Values);

        /// <summary>A group's cache rows in its emitting step's last run: set when the step is traced, and again by its records'
        /// header refill when it advances (null Follows: rows that came through the host, which follow no positions).</summary>
        private sealed class RunRows
        {
            public int[] Rows;
            public bool Follows = true;
        }

        /// <summary>The extra this step's stage received on its device: its input node and layout.</summary>
        private (int Node, List<ExtraGroup> Layout)? _receivedDevice;

        /// <summary>Group <paramref name="index"/> of the layout of the extra the stage being run received, where it has the
        /// traced group's shape (null: it does not; an advanced step's refill then refuses and the step is traced).</summary>
        private ExtraGroup GroupOfRun(int index, ExtraGroup traced)
            => StageExtraLayoutOfRun is List<ExtraGroup> run && index < run.Count && run[index] is var g && g.Source == traced.Source
               && g.Sequence == traced.Sequence && g.Records == traced.Records && g.Offset == traced.Offset ? g : null;

        protected override int EmitStageExtra(GraphStep step, out long floats)
        {
            floats = 0;
            int stage = StageOf(_lastLayer), width = MirrorRowWidth;
            const long f = sizeof(float);
            var parts = new List<int>();
            var layout = new List<ExtraGroup>();
            long blocks = 0;
            if (_receivedDevice is { } received)
            {
                // What an earlier stage handed this one on the device for a stage after it: those records as they lie. Their rows
                // are this stage's own objects, taken each run from the layout the stage received (below): the stage that wrote
                // them may be traced again (a compressed-row bucket of its own ratios) while this one advances, and the rows of
                // its earlier trace then stop moving; a later stage wrote its mirrors at those rows (V4.1 1017 over four ggml_cuda
                // stages: KV source 20's rows passed on to the last stage, a decode drift from step ~256 on).
                var passed = new List<(int Index, ExtraGroup Traced, RunRows Rows)>();
                for (int index = 0; index < received.Layout.Count; index++)
                {
                    ExtraGroup g = received.Layout[index];
                    if (!ReadAfter(g.Source, stage)) continue;
                    parts.Add(step.Cont(step.View2(received.Node, width, g.Records, width * f, (long)g.Offset * width * f)));
                    RunRows rows = g.Rows == null ? null : new RunRows { Rows = g.Rows.Rows, Follows = g.Rows.Follows };
                    if (rows != null) passed.Add((index, g, rows));
                    layout.Add(g with { Offset = (int)blocks, Rows = rows });
                    blocks += g.Records;
                }
                // An advanced step's rows of the groups it passes on: the received layout's of this run (a layout of another
                // shape refuses the advance, and the step is traced).
                if (passed.Count > 0 && MayAdvance(step))
                    FollowRows(step, TracedThenRun(new int[1], () =>
                    {
                        foreach (var (index, traced, rows) in passed)
                        {
                            if (GroupOfRun(index, traced) is not { Rows: { } now }) return Array.Empty<int>();
                            rows.Rows = now.Rows;
                            rows.Follows = now.Follows;
                        }
                        return new int[1];
                    }));
            }
            else
            {
                // What an earlier stage handed this one through the host for a stage after it (an advanced step passes on that
                // run's); as device groups their rows cannot follow positions (RowsNow null).
                float[] passed = PassedOn(_receivedRows, stage);
                if (passed.Length > 0)
                {
                    parts.Add(FollowF32(step, TracedThenRun(passed, () => PassedOn(StageExtraOfRun, stage)), width, passed.Length / width));
                    for (long at = 0; at + width <= passed.Length; at += width)
                    {
                        int source = (int)passed[at], sequence = (int)passed[at + 1];
                        int row = (int)passed[at + 2];
                        if (layout.Count > 0 && layout[^1] is var last && last.Source == source && last.Sequence == sequence)
                        {
                            last.Rows.Rows = last.Rows.Rows.Append(row).ToArray();
                            layout[^1] = last with { Records = last.Records + 1 };
                        }
                        else layout.Add(new ExtraGroup(source, sequence, 1, (int)(blocks + at / width), new RunRows { Rows = new[] { row }, Follows = false }, 0));
                    }
                    blocks += passed.Length / width;
                }
            }
            // The candidate source's pooled scores, for the later stages' index layers it masks.
            foreach (var (sequence, (pooled, poolBlocks)) in _pooled)
            {
                if (!CandidateReadAfter(stage)) break;
                long values = (long)poolBlocks * step.Counts[sequence];
                parts.Add(CandidateRecords(step, sequence, pooled, values, out long records));
                layout.Add(new ExtraGroup(CandidateRecord, sequence, (int)records, (int)blocks, null, values));
                blocks += records;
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
                var run = new RunRows { Rows = (int[])written.Clone() };
                parts.Add(step.Op(GraphOp.Concat, stackalloc[]
                {
                    step.Op(GraphOp.Concat, stackalloc[]
                    {
                        FollowF32(step, TracedThenRun(Head(written), () => Head(run.Rows = rowsNow())), 3, n), compressed,
                    }, stackalloc long[] { 0 }), indexer,
                }, stackalloc long[] { 0 }));
                layout.Add(new ExtraGroup(source, sequence, n, (int)blocks, run, 0));
                blocks += n;
            }
            step.StageExtraLayout = layout;
            if (parts.Count == 0) return -1;
            int all = parts[0];
            for (int i = 1; i < parts.Count; i++) all = step.Op(GraphOp.Concat, stackalloc[] { all, parts[i] }, stackalloc long[] { 1 });
            floats = blocks * width;
            return all;
        }

        /// <summary><see cref="TakeStageExtra"/> from the previous stage's extra on this stage's device: each group's compressed
        /// and indexer keys as views of it, written at the rows the emitting step's positions give (an advanced step asks the
        /// run's layout again).</summary>
        protected override void TakeStageExtraOnDevice(GraphStep step, int from, int extra, long floats, object layout)
        {
            NodesOf(step, -1);
            var groups = layout as List<ExtraGroup> ?? throw new InvalidOperationException($"{Family}: a stage extra on the device has no layout.");
            _receivedDevice = (extra, groups);
            int stage = StageOf(from), width = MirrorRowWidth, kvType = KvCacheGraphType;
            const long f = sizeof(float);
            for (int i = 0; i < groups.Count; i++)
            {
                ExtraGroup g = groups[i];
                if (g.Source < 0) continue;
                int owner = MirrorOwner(g.Source, stage);
                if (owner < 0) continue;
                int index = i;
                // The rows as written; an advanced step's at the run's positions (rows that came through the host follow none: such
                // a step is traced).
                int writeRows = FollowRows(step, TracedThenRun(g.Rows.Rows,
                    () => GroupOfRun(index, g) is { Rows.Follows: true } now ? now.Rows.Rows : Array.Empty<int>()));
                Slot slot = step.Slots[g.Sequence];
                Tensor comp = ExtraCacheOf(slot.K, owner, 0, step.RankIndex), lid = ExtraCacheOf(slot.K, owner, 1, step.RankIndex);
                int keys = step.Cont(step.View2(extra, _headDim, g.Records, width * f, ((long)g.Offset * width + 3) * f));
                int indexKeys = step.Cont(step.View2(extra, _indexerDim, g.Records, width * f, ((long)g.Offset * width + 3 + _headDim) * f));
                step.Effect(step.Op(GraphOp.SetRows, step.State(lid, kvType, _indexerDim, lid.Sizes[1], 1),
                    step.Reshape(indexKeys, _indexerDim, g.Records, 1), writeRows));
                step.Effect(step.Op(GraphOp.SetRows, step.State(comp, kvType, _headDim, comp.Sizes[1], 1),
                    step.Reshape(keys, _headDim, g.Records, 1), writeRows));
            }
        }

        /// <summary>The first <paramref name="n"/> pooled block scores of sequence <paramref name="s"/> in the extra the stage
        /// received on its device, as a node [n], or -1 where it holds none.</summary>
        private int CandidateScoresOnDevice(GraphStep step, int s, long n)
        {
            if (_receivedDevice is not { } received) return -1;
            int width = MirrorRowWidth, payload = width - 3;
            const long f = sizeof(float);
            foreach (ExtraGroup g in received.Layout)
            {
                if (g.Source != CandidateRecord || g.Sequence != s) continue;
                if (g.Values != n) throw new InvalidOperationException($"{Family}: sequence {s}'s candidate scores are {g.Values} values, not {n}.");
                int flat = step.Reshape(step.Cont(step.View2(received.Node, payload, g.Records, width * f, ((long)g.Offset * width + 3) * f)),
                    (long)payload * g.Records);
                return step.Cont(step.View2(flat, n, 1, n * f, 0));
            }
            return -1;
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
                if (key.Item1 >= 0 && MirrorOwner(key.Item1, stage) >= 0 && !groups.Contains(key)) groups.Add(key);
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
