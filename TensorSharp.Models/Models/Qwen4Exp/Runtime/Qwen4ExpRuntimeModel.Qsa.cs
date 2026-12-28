// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.CompilerServices;

using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// QSA, Qwen 3.8's sparse attention layers (llama.cpp src/models/qwen4exp.cpp, build_qsa_sel). A block is
    /// <c>ratio</c> consecutive cells; its pooled key is the mean of its members' raw indexer keys
    /// (<c>indexer.k_proj · x</c>), RMS-normed and rotated to its first cell. A row of the slot's extra key cache is
    /// [raw key | pooled key]: every step writes its rows' raw keys and pools the blocks it completes into their last
    /// members' rows (llama.cpp's kpool), dense or not, so the selection reads each block's pooled key instead of pooling
    /// the window again. A query row scores every block it can see with the lightning indexer (the heads' rectified dot
    /// products, summed) and attends the cells of its top <c>top_k / ratio</c> blocks and of its own incomplete tail
    /// block, under the causal mask. While a sequence holds no more cells than that selection keeps, it attends densely,
    /// which is the same. Blocks span the attention window (padded past the cells, invisible), so a decode graph
    /// replays within a window bucket. Rows at text positions only: a position table (media) is refused once the
    /// selection is sparse.
    /// </summary>
    public sealed partial class Qwen4ExpRuntimeModel
    {
        private sealed class QsaSpec
        {
            public readonly int Heads, Dim, TopK;

            public QsaSpec(GgufFile gguf, ModelConfig config)
            {
                string a = config.Architecture;
                Heads = (int)gguf.GetUint32($"{a}.attention.indexer.head_count", 0);
                Dim = (int)gguf.GetUint32($"{a}.attention.indexer.key_length", 0);
                TopK = (int)gguf.GetUint32($"{a}.attention.indexer.top_k", 0);
            }
        }

        private QsaSpec _qsa;
        private QsaSpec Qsa => _qsa ??= new QsaSpec(_gguf, Config);

        private int QsaRatio(int layer) => layer < Ple.CompressRatios.Length ? Ple.CompressRatios[layer] : 0;

        /// <summary>The rotary position (T, H, W) of <paramref name="cell"/> of sequence <paramref name="s"/>: this step's
        /// rows from the step, earlier cells from what the PLE layer's state recorded (it runs before every QSA layer).
        /// Without a record (a pipeline stage on another node than the PLE layer's, which never sees media) the text rule:
        /// the KV index plus the slot's rotary delta on every axis.</summary>
        private (int T, int H, int W) CellPosition(GraphStep step, int s, int cell)
        {
            if (cell >= step.Starts[s]) return step.RowPosition(s, cell - step.Starts[s]);
            int ple = Array.IndexOf(Ple.IsPle, true);
            if (ple >= 0 && step.SequenceState(s, ple) is PleGdnState state && state.TryPositionOf(cell, out var recorded))
                return recorded;
            int p = cell + step.Slots[s].RopeDelta;
            return (p, p, p);
        }

        private bool? _anyQsa;

        /// <summary>Each sequence's attention, dense (within the budget) or selecting: the two emit different graphs. A step whose whole
        /// attention is one operation (<see cref="BeginStepSelection"/>) selects for all its sequences or for none.</summary>
        protected override string EmissionVariant(int[] counts, int[] starts)
        {
            _anyQsa ??= Enumerable.Range(0, Config.NumLayers).Any(l => QsaRatio(l) > 0);
            if (_anyQsa != true) return null;
            var modes = new char[counts.Length];
            for (int s = 0; s < counts.Length; s++) modes[s] = starts[s] + counts[s] > Ple.QsaBudget ? 's' : 'd';
            if (Array.IndexOf(modes, 's') >= 0 && TakesStepSelection(counts)) Array.Fill(modes, 's');
            return new string(modes);
        }

        /// <summary>Whether sequence <paramref name="s"/>'s rows select their cells in <paramref name="layer"/>: past the budget, or beside
        /// rows of other sequences that are, in one operation.</summary>
        private bool Selects(GraphStep step, int layer, int s) => step.Starts[s] + step.Counts[s] > Ple.QsaBudget || StepQueriesOf(step, layer) >= 0;

        /// <summary>The index queries of every row, as projected, of the layer whose attention in the step is one operation that selects.</summary>
        private (GraphStep Step, int Layer, int Node) _stepQueries = (null, -1, -1);
        private int StepQueriesOf(GraphStep step, int layer) => ReferenceEquals(_stepQueries.Step, step) && _stepQueries.Layer == layer ? _stepQueries.Node : -1;

        private bool TakesStepSelection(int[] counts)
            => MayTakeStepAttention(counts) && !QsaRegionDisabledForTests && KvCacheGraphType == GraphFormat.F16
                && GraphExecutor.TakesStepSelection(Qsa.Dim, Qsa.Heads, QsaBlock);

        private int? _qsaBlock;
        /// <summary>The cells of a block, where every layer that has any has blocks of as many; 0 otherwise.</summary>
        private int QsaBlock
        {
            get
            {
                if (_qsaBlock is { } known) return known;
                int[] ratios = Enumerable.Range(0, Config.NumLayers).Select(QsaRatio).Where(r => r > 0).Distinct().ToArray();
                _qsaBlock = ratios.Length == 1 ? ratios[0] : 0;
                return _qsaBlock.Value;
            }
        }

        protected override StepAttentionSelection? BeginStepSelection(GraphStep step, int layer, int x)
        {
            if (QsaRatio(layer) <= 0 || !TakesStepSelection(step.Counts)) return null;
            QsaSpec q = Qsa;
            int queries = step.MatMul(LayerName(layer, "indexer.q_proj.weight"), x);   // [d * heads, rows]
            _stepQueries = (step, layer, queries);
            var index = new int[step.Sequences];
            for (int s = 0; s < index.Length; s++) index[s] = QsaCache(step, layer, s);
            return new(step.Reshape(queries, q.Dim, q.Heads, step.Rows), LayerName(layer, "indexer.q_norm.weight"), index, QsaRatio(layer), q.TopK / QsaRatio(layer));
        }

        /// <summary>Rows past the budget attend at most the budget's cells (the top blocks and the tail), so the backend
        /// may attend only those: ggml-metal's sparse flash attention for decode and verify rows, TensorSharp's kernels for a
        /// prompt chunk (tsg_prompt_attn on the tensor API, else tsm_qsa_attn over a wide window).</summary>
        protected override int AttentionKvMax(GraphStep step, int layer, int s)
            => QsaRatio(layer) > 0 && Selects(step, layer, s) ? (int)Ple.QsaBudget : 0;

        /// <summary>A QSA layer's slots keep each cell's [raw indexer key | its block's pooled key, in the block's last
        /// cell].</summary>
        protected override int ExtraKeyCacheWidth(int layer) => QsaRatio(layer) > 0 ? 2 * Qsa.Dim : 0;

        /// <summary>QSA layers read their indexer cache (in the KV dtype) through views and gathers and select their cells with
        /// masks and kernels of their own (F16 only on direct CUDA): a model with any keeps a block-quantized cache off an
        /// executor that takes one only in its plain attention.</summary>
        protected override bool AttentionRoutesTakeQuantizedKv
            => !(_anyQsa ??= Enumerable.Range(0, Config.NumLayers).Any(l => QsaRatio(l) > 0));

        /// <summary>The cache of <paramref name="layer"/> for sequence <paramref name="s"/>, [2d, capacity]: the step's
        /// rank's copy (every rank keeps the whole indexer cache and selects the same blocks).</summary>
        private int QsaCache(GraphStep step, int layer, int s) => PooledKeyCache(step, layer, s);

        private static readonly bool BatchedQsaKeysEnabled
            = Environment.GetEnvironmentVariable("TS_GGML_CUDA_BATCHED_QSA_KEYS") == "1";

        private readonly record struct QsaKeyWrite(int Rows, int Cache, int WriteRows, int Members, int Table, int LastRows,
            int Count, int Pools, int Capacity, bool MultiAxis);

        private readonly record struct QsaPoolInputs(int Members, int Table, int LastRows, int Count, bool MultiAxis);

        // Dense layers with the same ratio pool the same cells at the same positions. Keep one
        // set of replay inputs per slot and ratio, including the inputs the ordinary fallback needs.
        private readonly ConditionalWeakTable<GraphStep, Dictionary<(int Slot, int Ratio), QsaPoolInputs>> _batchedQsaPoolInputs = new();

        /// <summary>Every row's raw indexer key into its sequence's cache, and the blocks the step completes pooled into
        /// their last members' rows, dense or not: a selecting step reads every block's pooled key. At text positions the
        /// writes are one region (<see cref="GraphFusion.QsaKeys"/>), which an executor may run as one kernel (direct CUDA):
        /// the ops are about a dozen a layer and step, and a decode step's pool the last complete block again whether or not
        /// its row completed one.</summary>
        protected override void EmitAttentionInput(GraphStep step, int layer, int x)
        {
            int ratio = QsaRatio(layer);
            if (ratio <= 0) return;
            int d = Qsa.Dim, kvType = KvCacheGraphType;
            const long f = sizeof(float);
            int raw = step.MatMul(LayerName(layer, "indexer.k_proj.weight"), x);   // [d, rows]
            string norm = LayerName(layer, "indexer.k_norm.weight");
            RotarySpec rope = GraphRotary;
            if (TakesBatchedQsaKeys(step, ratio, d, kvType, rope))
            {
                var writes = new QsaKeyWrite[step.Sequences];
                int[] inputs = new int[2 + 3 * writes.Length];
                inputs[0] = raw;
                inputs[1] = step.Weight(norm);
                for (int s = 0; s < writes.Length; s++)
                {
                    var write = Prepare(s, sharePoolInputs: true);
                    writes[s] = write;
                    inputs[2 + 3 * s] = write.Cache;
                    inputs[3 + 3 * s] = write.WriteRows;
                    inputs[4 + 3 * s] = write.Table;
                }
                step.BeginFused(GraphFusion.BatchedQsaKeys, inputs, stackalloc long[] { rope.Dims },
                    stackalloc[] { Config.Eps, rope.FreqBase, rope.FreqScale, rope.AttnFactor });
                int last = -1;
                for (int s = 0; s < writes.Length; s++)
                    last = EmitWrite(writes[s], effect: s + 1 < writes.Length);
                step.EndFused(stackalloc[] { last });
                step.Effect(last);
                return;
            }
            if (WritesKeysTogether(step, d, kvType, rope))
            {
                int n = step.Sequences;
                var writes = new QsaKeyWrite[n];
                var inputs = new int[2 + 3 * n];
                var ip = new long[2 + n];
                (inputs[0], inputs[1], ip[0], ip[1]) = (raw, step.Weight(norm), rope.Dims, ratio);
                bool text = true;
                for (int s = 0; s < n; s++)
                {
                    var write = writes[s] = Prepare(s, sharePoolInputs: true);
                    (inputs[2 + 3 * s], inputs[3 + 3 * s], inputs[4 + 3 * s]) = (write.Cache, write.WriteRows, write.Pools > 0 ? write.Table : write.WriteRows);
                    ip[2 + s] = write.Pools;
                    text &= !write.MultiAxis;
                }
                if (text) step.BeginFused(GraphFusion.BatchedQsaKeys, inputs, ip, stackalloc[] { Config.Eps, rope.FreqBase, rope.FreqScale, rope.AttnFactor });
                int last = -1;
                for (int s = 0; s < n; s++) last = EmitWrite(writes[s], effect: s + 1 < n || !text);
                if (!text) return;
                step.EndFused(stackalloc[] { last });
                step.Effect(last);
                return;
            }
            if (PoolsTogether(step, ratio, kvType))
            {
                var (members, lastRows, table) = PoolInputsTogether(step, ratio);
                var caches = new int[step.Sequences];
                var cells = new int[step.Sequences];
                for (int s = 0; s < caches.Length; s++) (caches[s], cells[s]) = (QsaCache(step, layer, s), step.WriteRows(step.Starts[s], 1, s));
                EmitPooledRowsWrites(step, caches, kvType, raw, d, d, cells, members, lastRows, ratio, gathered => Pool(gathered, step.Sequences, table, false));
                return;
            }
            for (int s = 0; s < step.Sequences; s++) EmitWrite(Prepare(s), effect: true);

            // `pools` blocks' keys from their members' raw keys [d, ratio * pools]: the mean, RMS-normed and rotated to each block's
            // first cell.
            int Pool(int gathered, int pools, int positions, bool multi)
            {
                int sum = -1;
                for (int i = 0; i < ratio; i++)
                {
                    int member = step.View2(gathered, d, pools, ratio * d * f, i * d * f);
                    sum = sum < 0 ? step.Cont(member) : step.Op(GraphOp.Add, sum, member);
                }
                int pooled = step.Op(GraphOp.Scale, stackalloc[] { sum }, default, stackalloc[] { 1f / ratio });
                pooled = step.RmsNorm(pooled, norm);
                return multi
                    ? step.RopeMultiAt(step.Reshape(pooled, d, 1, pools), GraphRotary, positions)
                    : step.RopeAt(step.Reshape(pooled, d, 1, pools), GraphRotary, positions);
            }

            QsaKeyWrite Prepare(int s, bool sharePoolInputs = false)
            {
                int count = step.Counts[s], start = step.Starts[s];
                Slot slot = step.Slots[s];
                int cache = QsaCache(step, layer, s);
                int rows = step.Sequences == 1 ? raw : step.View2(raw, d, count, d * f, step.First[s] * d * f);
                int writeRows = step.WriteRows(start, count, s);
                QsaPoolInputs pool;
                if (sharePoolInputs)
                {
                    var shared = _batchedQsaPoolInputs.GetOrCreateValue(step);
                    if (!shared.TryGetValue((s, ratio), out pool)) shared.Add((s, ratio), pool = PreparePoolInputs(s));
                }
                else pool = PreparePoolInputs(s);
                return new QsaKeyWrite(rows, cache, writeRows, pool.Members, pool.Table, pool.LastRows, count, pool.Count,
                    slot.Capacity, pool.MultiAxis);
            }

            QsaPoolInputs PreparePoolInputs(int s)
            {
                // The blocks to pool: those the step completes; a decode or verify step pools its last ceil(count /
                // ratio) complete blocks (again where they were complete before: the same values), so its graph is the
                // same at every position.
                (int first, int n) = PoolSpan(step, s, ratio);
                int[] members = null, lastRows = null;
                int membersInput = -1, tableInput = -1, lastInput = -1;
                bool multi = false;
                if (n > 0)
                {
                    members = new int[ratio * n];
                    lastRows = new int[n];
                    var table = new int[4 * n];
                    multi = FillPoolBlocks(step, s, ratio, first, n, members, lastRows, table);
                    membersInput = step.InputI32(members, members.Length);
                    tableInput = multi ? step.InputI32(table, table.Length) : step.InputI32(table.AsSpan(0, n).ToArray(), n);
                    lastInput = step.InputRows(lastRows);
                    // Run again one position on, a decode step pools the blocks complete there; another count of blocks, or
                    // positions turning multi-axis, is another graph (the advance is refused and the step traced).
                    int seq = s;
                    step.RefillOnAdvance(membersInput, () =>
                    {
                        (int from, int blocksNow) = PoolSpan(step, seq, ratio);
                        if (blocksNow != n || FillPoolBlocks(step, seq, ratio, from, n, members, lastRows, table) != multi) return false;
                        step.RewriteInput(membersInput, members);
                        step.RewriteInput(tableInput, multi ? table : table.AsSpan(0, n));
                        step.RewriteInput(lastInput, lastRows);
                        return true;
                    });
                    step.RefillOnAdvance(tableInput, () => true);
                    step.RefillOnAdvance(lastInput, () => true);
                }
                return new QsaPoolInputs(membersInput, tableInput, lastInput, n, multi);
            }

            int EmitWrite(QsaKeyWrite plan, bool effect)
            {
                var (rows, cache, writeRows, membersInput, tableInput, lastInput, count, n, capacity, multi) = plan;
                // One region at text positions with blocks to pool: its kernel writes the rows' keys and pools the blocks they
                // complete (a decode row's, one row in R), reading the rotary positions the ops read.
                bool region = n > 0 && !multi && step.PositionTable < 0 && !QsaKeysRegionDisabledForTests;
                if (region)
                {
                    step.BeginFused(GraphFusion.QsaKeys, stackalloc[] { rows, cache, writeRows, step.Weight(norm), tableInput },
                        stackalloc long[] { d, ratio, count <= SmallChunkRows ? 1 : 0, rope.Dims, rope.NeoX ? 2 : 0, rope.OriginalContext },
                        stackalloc[] { Config.Eps, 1f / ratio, rope.FreqBase, rope.FreqScale, rope.ExtFactor, rope.AttnFactor, rope.BetaFast, rope.BetaSlow });
                }

                // [raw | 0] rows, then the blocks the step completes: the mean of their members' raw keys (read back from the
                // cache after the write), RMS-normed and rotated to the block's first cell, into their last members' rows.
                int write = EmitPooledRowsWrite(step, cache, kvType, capacity, rows, d, d, count, writeRows, membersInput, lastInput, n, ratio,
                    gathered => Pool(gathered, n, tableInput, multi), effect);
                if (region) step.EndFused(stackalloc[] { write });
                return write;
            }
        }

        private bool TakesBatchedQsaKeys(GraphStep step, int ratio, int dim, int kvType, RotarySpec rope)
        {
            if (!BatchedQsaKeysEnabled || QsaKeysRegionDisabledForTests || _backend != BackendType.GgmlCuda
                || step.Degree != 1 || step.Sequences is < 2 or > 16 || step.Rows != step.Sequences || step.RecurrentSnapshots
                || step.PositionTable >= 0 || AnyExpertLayerOffloaded() || ratio != 4 || dim != 128 || kvType != GraphFormat.F16
                || !rope.NeoX || rope.Dims > dim || rope.ExtFactor != 0f || rope.FreqFactorsWeight != null)
                return false;
            for (int s = 0; s < step.Sequences; s++)
                if (step.Starts[s] + 1 > Ple.QsaBudget) return false;
            return EverySequencePoolsOneTextBlock(step, ratio);
        }

        /// <summary>Whether the rows of a step, few of each sequence, write their indexer keys as one region of the executor's
        /// (<see cref="GraphCapabilities.StepAttentionRows"/>).</summary>
        private bool WritesKeysTogether(GraphStep step, int dim, int kvType, RotarySpec rope)
        {
            int most = GraphExecutor.Capabilities.StepAttentionRows;
            return most > 0 && !StepAttentionRegionDisabledForTests && !QsaKeysRegionDisabledForTests && step.Degree == 1 && step.Sequences <= 64
                && step.PositionTable < 0 && dim == 128 && kvType == GraphFormat.F16 && rope is { NeoX: true, ExtFactor: 0f, FreqFactorsWeight: null }
                && Array.TrueForAll(step.Counts, count => count <= most) && !AnyExpertLayerOffloaded();
        }

        /// <summary>Whether every sequence of the step has one row and pools one block, at text positions.</summary>
        private bool EverySequencePoolsOneTextBlock(GraphStep step, int ratio)
        {
            for (int s = 0; s < step.Sequences; s++)
            {
                if (step.Counts[s] != 1 || step.First[s] != s) return false;
                (int first, int pools) = PoolSpan(step, s, ratio);
                if (pools != 1) return false;
                (int t, int h, int w) = CellPosition(step, s, first * ratio);
                if (t != h || t != w) return false;
            }
            return true;
        }

        /// <summary>Whether a step's sequences write their indexer keys and pool their blocks together
        /// (<see cref="StandardDecoderModel.EmitPooledRowsWrites"/>).</summary>
        private bool PoolsTogether(GraphStep step, int ratio, int kvType)
            => GraphExecutor.Capabilities.SequenceCacheRows && !BatchedDecodeAttentionDisabledForTests && step.IsDecode && step.Degree == 1
                && step.Sequences is >= 2 and <= 64 && step.Rows == step.Sequences && !step.RecurrentSnapshots && step.PositionTable < 0
                && kvType == GraphFormat.F16 && !AnyExpertLayerOffloaded() && EverySequencePoolsOneTextBlock(step, ratio);

        // What the step's QSA layers of one ratio read alike: each sequence's pool members and last row, every block's position.
        private readonly ConditionalWeakTable<GraphStep, Dictionary<int, (int[] Members, int[] LastRows, int Table)>> _poolInputsTogether = new();

        private (int[] Members, int[] LastRows, int Table) PoolInputsTogether(GraphStep step, int ratio)
        {
            var made = _poolInputsTogether.GetOrCreateValue(step);
            if (made.TryGetValue(ratio, out var inputs)) return inputs;
            int n = step.Sequences;
            var members = new int[n][];
            var lastRows = new int[n][];
            var table = new int[n];
            var one = new int[4];
            inputs = (new int[n], new int[n], -1);
            for (int s = 0; s < n; s++)
            {
                (members[s], lastRows[s]) = (new int[ratio], new int[1]);
                FillPoolBlocks(step, s, ratio, PoolSpan(step, s, ratio).First, 1, members[s], lastRows[s], one);
                table[s] = one[0];
                inputs.Item1[s] = step.InputI32(members[s], ratio);
                inputs.Item2[s] = step.InputRows(lastRows[s]);
            }
            int tableInput = inputs.Item3 = step.InputI32(table, n);
            // Run again one position on, a decode step pools the blocks complete there.
            for (int i = 0; i < n; i++)
            {
                int s = i;
                step.RefillOnAdvance(inputs.Item1[s], () =>
                {
                    (int first, int pools) = PoolSpan(step, s, ratio);
                    if (pools != 1 || FillPoolBlocks(step, s, ratio, first, 1, members[s], lastRows[s], one)) return false;
                    table[s] = one[0];
                    step.RewriteInput(inputs.Item1[s], members[s]);
                    step.RewriteInput(inputs.Item2[s], lastRows[s]);
                    step.RewriteInput(tableInput, table);
                    return true;
                });
                step.RefillOnAdvance(inputs.Item2[s], () => true);
            }
            step.RefillOnAdvance(tableInput, () => true);
            made.Add(ratio, inputs);
            return inputs;
        }

        /// <summary>Bytes a QSA layer's selection may hold for one prompt step (<see cref="FamilyPromptStepTokens"/>).</summary>
        private const long QsaPromptSelectionBytes = 256L << 20;

        /// <summary>
        /// Past the dense budget a prompt step's selection ops hold, per QSA layer, the keep mask [window, rows] (F16), the
        /// block scores [window / ratio, rows] (F32) and their visibility (F16): about 3.5 bytes a window cell and row. The
        /// scheduler's 4,096-row steps at a 100K-token window needed ~1.5 GB of graph arena beside 18.6 GB of weights and the
        /// slot's caches, and a 24 GB A5000 (ggml_cuda) refused every 100K and 128K prompt. A step is capped to keep that near
        /// <see cref="QsaPromptSelectionBytes"/> (4,096 rows up to a ~19K window, 512 at 128K), as llama.cpp's 512-row
        /// micro-batches keep its top_k_mask small. Metal's prompt kernels attend only the selected cells (tsg_prompt_attn,
        /// tsm_qsa_attn), so its steps keep their size.
        /// </summary>
        protected override int FamilyPromptStepTokens(int start, int remaining)
        {
            if (!IsGgmlBackend || _backend == BackendType.GgmlMetal) return 0;
            int cap = 4096;
            if (_backend == BackendType.GgmlCuda && DFlashSettings is { MixerInputTaps: true }
                && Mesh.IsSingleDevice && GgmlBasicOps.TryGetDeviceMemoryInfo(out _, out long totalBytes)
                && totalBytes is > 0 and <= 24L * 1024 * 1024 * 1024)
            {
                // Leave room for the drafter and the target's verify graphs on a 24 GiB card.
                cap = 2048;
            }
            int ratio = 0;
            for (int l = 0; l < Config.NumLayers && ratio == 0; l++) ratio = QsaRatio(l);
            long window = (long)start + Math.Min(remaining, cap);
            if (ratio <= 0 || window <= Ple.QsaBudget) return cap == 4096 ? 0 : cap;
            long rows = QsaPromptSelectionBytes * 2 / (7 * window);
            return (int)Math.Clamp(rows / 256 * 256, 256, cap);
        }

        /// <summary>Tests: a step's indexer keys are written and pooled by their ops, not as a
        /// <see cref="GraphFusion.QsaKeys"/> region.</summary>
        internal bool QsaKeysRegionDisabledForTests { get; set; }

        /// <summary>A QSA layer's selecting step reads the rotated queries as rows (its <see cref="GraphFusion.QsaAttention"/>
        /// region); every other step only through the attention's head-major view.</summary>
        protected override bool AttentionReadsQueriesAlone(GraphStep step, int layer)
            => !(QsaRatio(layer) > 0 && step.Starts[0] + step.Counts[0] > Ple.QsaBudget);

        /// <summary>The <paramref name="n"/> blocks from <paramref name="first"/>: their members, last rows and an
        /// axis-major [T | H | W | 0] table of their first cells' rotary positions (a block's pooled key turns there:
        /// media cells and the text after them do not sit at their KV index). True when a position is not text.</summary>
        private bool FillPoolBlocks(GraphStep step, int s, int ratio, int first, int n, int[] members, int[] lastRows, int[] table)
        {
            bool multi = false;
            FillPoolMembers(ratio, first, n, members, lastRows);
            for (int b = 0; b < n; b++)
            {
                (int t, int h, int w) = CellPosition(step, s, (first + b) * ratio);
                table[b] = t; table[n + b] = h; table[2 * n + b] = w;
                multi |= h != t || w != t;
            }
            return multi;
        }

        /// <summary>Tests: a selecting step's selection and attention run as their ops, not as a
        /// <see cref="GraphFusion.QsaAttention"/> region.</summary>
        internal bool QsaRegionDisabledForTests { get; set; }

        internal bool StridedVerifyIndexKeysDisabledForTests { get; set; }

        /// <summary>Rows up to which a step is a decode row or a verify window (the CUDA executor's window rows).</summary>
        private const int CudaWindowRows = 8;
        private const int SparsePrefillSelectedCellsFlag = 1;
        private const int SparseDecodeSelectedCellsFlag = 4;

        /// <summary>The indexer queries the open QsaAttention region read, for the selection's ops inside it.</summary>
        private (GraphStep Step, int Layer, int Sequence, int Query)? _regionQuery;

        /// <summary>
        /// A selecting step's selection and attention as one region (<see cref="GraphFusion.QsaAttention"/>), which an executor
        /// may run as the direct engine's kernels (direct CUDA): the blocks scored against their pooled keys where the cache
        /// holds them, selected, and the selected cells alone attended. A prompt chunk's ops attend the whole window through a
        /// widened mask: at 16K about 8x the work of the cells it keeps, and a second 16K prompt ran out of device memory.
        /// The region reads the indexer queries, emitted before it opens. A step with an attention floor keeps the ops (the
        /// region's cells are not masked below one), as does a media step (a position table), which the region has not been
        /// checked on.
        /// </summary>
        /// <summary>QSA layers open their own region over a window's attention (<see cref="BeginWindowAttention"/>).</summary>
        protected override bool WindowAttentionHasRegion => true;

        /// <summary>The budget's cells, in whole blocks of 256 for the ops of an executor that does not take the region.</summary>
        protected override int DenseDecodeCells => (int)Math.Min((Ple.QsaBudget + 255) / 256 * 256, int.MaxValue);

        protected override bool HasPlainDenseDecodeAttention(GraphStep step, int layer)
        {
            for (int s = 0; s < step.Sequences; s++)
                if (step.Starts[s] + step.Counts[s] > Ple.QsaBudget) return false;
            return true;
        }

        protected override bool BeginWindowAttention(GraphStep step, int layer, int x, int s, in WindowAttentionOperands attention)
        {
            int ratio = QsaRatio(layer);
            if (ratio <= 0 || step.Starts[s] + step.Counts[s] <= Ple.QsaBudget || step.PositionTable >= 0 || step.FloorOf(s) > 0
                || QsaRegionDisabledForTests || StepQueriesOf(step, layer) >= 0)
                return false;
            // A decode row or verify window answers as its rows decoded alone (speculation stays lossless): one that straddles
            // the budget holds rows a lone decode step runs on the ops (dense below the budget), so it runs on them too.
            if (step.Counts[s] <= CudaWindowRows && step.Starts[s] < Ple.QsaBudget)
                return false;
            QsaSpec q = Qsa;
            int pools = (attention.Window + ratio - 1) / ratio;
            int query = EmitIndexerQuery(step, layer, x, s);
            _regionQuery = (step, layer, s, query);
            var capabilities = GraphExecutor?.Capabilities;
            int selection = 0;
            if ((capabilities?.SparsePrefillSelectedCells == true || capabilities?.SparseDecodeSelectedCells == true)
                && Mesh.IsSingleDevice && !RankGraphs && LayerSplitGroup == null && !AnyExpertLayerOffloaded()
                && !step.RecurrentSnapshots && SlidingWindow(layer) <= 0 && !step.BlockRows && step.VisionRows == null)
            {
                if (capabilities.SparsePrefillSelectedCells && !step.IsDecode && step.Counts[s] > SmallChunkRows)
                    selection = SparsePrefillSelectedCellsFlag;
                // Replayable executors retain their decode-only selection. A non-replaying executor
                // has no IsDecode marker and can use the same indexed attention for a canonical row.
                if (capabilities.SparseDecodeSelectedCells && (step.IsDecode || !capabilities.Replays) && step.Counts[s] == 1
                    && step.Sequences == 1 && !step.Slots[s].DraftRing)
                    selection = SparseDecodeSelectedCellsFlag;
            }
            ReadOnlySpan<long> options = stackalloc long[]
            {
                ratio, Math.Min(pools, q.TopK / ratio), attention.Window, q.Dim, q.Heads, attention.Heads, attention.KvHeads,
                attention.HeadDim, AttentionKvMax(step, layer, s), selection,
            };
            step.BeginFused(GraphFusion.QsaAttention,
                stackalloc[] { query, QsaCache(step, layer, s), attention.Queries, attention.KCache, attention.VCache, attention.Rows },
                selection != 0 ? options : options[..9],
                stackalloc[] { attention.Scale, 1f / MathF.Sqrt(q.Dim) });   // the plan's weights: the reference's head sum, scaled
            return true;
        }

        /// <summary>Sequence <paramref name="s"/>'s indexer queries [d, heads, count], rotated at the rows' own positions: a
        /// media step's table (one sequence), else the KV index plus the slot's delta.</summary>
        private int EmitIndexerQuery(GraphStep step, int layer, int x, int s)
        {
            QsaSpec q = Qsa;
            int count = step.Counts[s], projected = StepQueriesOf(step, layer), query;                        // [d * heads, count]
            if (projected >= 0)
            {
                long row = q.Dim * q.Heads * 4L;
                query = step.Sequences == 1 ? projected : step.Cont(step.View2(projected, q.Dim * q.Heads, count, row, step.First[s] * row));
            }
            else
            {
                int xs = step.Sequences == 1 ? x : step.View2(x, Config.HiddenSize, count, Config.HiddenSize * 4L, step.First[s] * Config.HiddenSize * 4L);
                query = step.MatMul(LayerName(layer, "indexer.q_proj.weight"), step.Cont(xs));
            }
            query = step.RmsNorm(step.Reshape(query, q.Dim, q.Heads, count), LayerName(layer, "indexer.q_norm.weight"));
            return step.PositionTable >= 0 ? step.Rope(query, GraphRotary) : step.RopeAt(query, GraphRotary, step.SequencePositions(s));
        }

        protected override int EmitAttentionMask(GraphStep step, int layer, int x, int s, int mask, int keys)
        {
            int ratio = QsaRatio(layer);
            int start = step.Starts[s], count = step.Counts[s];
            if (ratio <= 0) return mask;
            if (!Selects(step, layer, s))
            {
                step.LimitAdvance(start, (int)Math.Min(int.MaxValue, Ple.QsaBudget - count), s);   // past it, a step selects
                return mask;
            }
            QsaSpec q = Qsa;
            int d = q.Dim, heads = q.Heads, kvType = KvCacheGraphType;
            Slot slot = step.Slots[s];
            int pools = (keys + ratio - 1) / ratio;
            bool canViewKeys = kvType == GraphFormat.F16 && d == 128 && heads == 4 && ratio == 4
                && Mesh.IsSingleDevice && !RankGraphs && LayerSplitGroup == null && !AnyExpertLayerOffloaded()
                && step.FloorOf(s) == 0 && !step.BlockRows && step.PositionTable < 0 && step.VisionRows == null;
            // A verify scores the pooled rows directly in the slot's cache, as Strata does. Unfinished or rejected
            // blocks stay invisible to each query. The fixed view can replay as the window advances across pool boundaries.
            var capabilities = GraphExecutor?.Capabilities;
            bool stridedVerify = canViewKeys && !StridedVerifyIndexKeysDisabledForTests && capabilities?.StridedVerifyIndexKeys == true
                && step.RecurrentSnapshots && start >= Ple.QsaBudget && (long)pools * ratio <= slot.Capacity && StepQueriesOf(step, layer) < 0;
            // One-shot prompt selection uses a view only when all the blocks finish inside the chunk.
            bool stridedPrefill = canViewKeys && capabilities?.StridedPrefillIndexKeys == true
                && !step.IsDecode && !step.RecurrentSnapshots && count > SmallChunkRows
                && keys == start + count && keys % ratio == 0 && keys <= slot.Capacity;
            bool stridedKeys = stridedVerify || stridedPrefill;
            PooledSelectionPlan plan = QsaPlanFor(step, s, ratio, keys, count, heads, d, stridedKeys);

            // Each block's pooled key, from its last member's row (the cache's pooled half).
            int cache = QsaCache(step, layer, s);
            long halfRow = RowBytes(kvType, d), stride = RowBytes(kvType, 2 * d);
            int pooled = stridedKeys
                ? step.View3(cache, d, 1, pools, halfRow, stride * ratio, stride * (ratio - 1) + halfRow)
                : PooledKeysOfPlan(step, cache, kvType, slot.Capacity, 2 * d, d, d, plan, pools);

            // The rows' indexer queries (a QsaAttention region's, emitted before it opened), scored against every block.
            int query = _regionQuery is { } open && ReferenceEquals(open.Step, step) && open.Layer == layer && open.Sequence == s
                ? open.Query
                : EmitIndexerQuery(step, layer, x, s);
            _regionQuery = null;
            // The heads' weights are the plan's (the reference's unweighted head sum, scaled).
            return EmitPooledSelection(step, mask, query, pooled, plan.FamilyInput, plan, ratio, pools, q.TopK, count, out _, out _);
        }

        /// <summary>A step's selection plan for one sequence (the shared runtime's <see cref="PooledSelectionPlanFor"/>), its
        /// family input the heads' weights [heads, rows]: every one 1 / sqrt(d), the reference's unweighted head sum, scaled.</summary>
        private PooledSelectionPlan QsaPlanFor(GraphStep step, int s, int ratio, int keys, int count, int heads, int d, bool stridedKeys)
            => PooledSelectionPlanFor(step, s, ratio, keys, count, stridedKeys, () =>
            {
                var weights = new float[heads * count];
                Array.Fill(weights, 1f / MathF.Sqrt(d));
                return step.ConstantInputF32(weights, heads, count);
            });
    }
}
