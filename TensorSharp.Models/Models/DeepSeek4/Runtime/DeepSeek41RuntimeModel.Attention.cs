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
    /// DeepSeek V4.1's attention on the runtime (the legacy's ggml_ops_deepseek41.inc and DeepSeek4CpuExecutor.V41.cs):
    /// <list type="bullet">
    /// <item><b>Compressors</b> (<see cref="EmitAttentionInput"/>, KV-source layers only): ratio 1 keeps every row's normed key
    /// part, ratio 2 the softmax-weighted sum of each pair per dimension (its first row from the last step in the state ring
    /// when a pair straddles steps); the normed latent's indexer key (<c>indexer.attn_k</c>, its norm, the rotary at the
    /// block's first position, MXFP4 rounding) and the latent itself (the rotary, NVFP4 rounding) go to the source's two
    /// compressed caches at row p / ratio. Every later layer of the ratio reads them.</item>
    /// <item><b>Selection</b> (<see cref="EmitAttentionCore"/>): an index-source layer scores the visible compressed rows with
    /// the lightning indexer (MXFP4-rounded queries) once more of them are visible than top-k and keeps the top-k; the layers
    /// after it reuse that selection. The candidate source also pools its scores into blocks, keeps the best
    /// <c>candidate_top_k</c> blocks (the row's own block pinned) and masks every later index layer's keys to them.</item>
    /// <item><b>Attention</b>: the raw window from the ring (FP8-rounded keys; from the replay layer on, a replayed call's rows
    /// see only the positions the replay computed) plus the selected compressed rows, one head with the sinks.</item>
    /// </list>
    /// </summary>
    internal sealed partial class DeepSeek41RuntimeModel
    {
        /// <summary>QuantRound modes (dsv41_quant.h): FP8 E4M3 raw rows, MXFP4 indexer rows, NVFP4 compressed rows.</summary>
        private const int Fp8 = 0, Mxfp4 = 1, Nvfp4 = 2;

        // ---------------------------------------------------------------- caches and state

        /// <summary>A KV source keeps the ratio group's compressed keys and indexer keys (one row per ratio cells); under a layer
        /// split, the first reader of a source on each later stage keeps a mirror of them (DeepSeek41RuntimeModel.Stages.cs).</summary>
        protected override ExtraCache[] ExtraCaches(int layer)
        {
            if (layer >= Config.NumLayers) return Array.Empty<ExtraCache>();
            int source = _kvSource[layer];
            return source == layer || (source >= 0 && MirrorOwner(source, StageOf(layer)) == layer)
                ? new[] { new ExtraCache(_headDim, Ratio(source), CompressedRowAlignment), new ExtraCache(_indexerDim, Ratio(source), CompressedRowAlignment) }
                : Array.Empty<ExtraCache>();
        }

        /// <summary>A ratio-2 source keeps its compressor's ring (its last pair and a rewind's reach); an Engram layer its sequence's
        /// token history.</summary>
        protected override bool AttentionLayerHasState(int layer) => PairSource(layer) || _engramOf[layer] >= 0;

        private bool PairSource(int layer) => Ratio(layer) == 2 && _kvSource[layer] == layer;

        protected override RecurrentState CreateRecurrentState(RankScope scope, int layer)
            => new DeepSeek41State(scope.Allocator, ExecutorFor(scope.Allocator), PairSource(layer) ? StateRingRows(2) : 0, _headDim,
                _engramOf[layer] >= 0 ? EngramHistoryRows : 0);

        /// <summary>The compressors' windows (V4's rule over ratios 1 and 2) and the Engram history's reach: the n-gram before
        /// the target must still be in the history ring.</summary>
        protected override bool LayerStatesKeepTruncation(int cached, int target)
            => base.LayerStatesKeepTruncation(cached, target)
               && (_engram.Layers.Length == 0 || (long)cached - target + _engram.MaxNgramSize <= EngramHistoryRows);

        /// <summary>
        /// Per sequence, which index sources select (each ratio's own: more of its compressed rows visible than top-k) and whether
        /// the candidate filter is on: each combination emits a different graph. One flag for "any source selects" had let a step
        /// past 1,024 positions (where the ratio-2 sources start selecting) run on the graph, or the managed executor's plan, of a
        /// step of the same shape before it (only the ratio-1 sources selecting): a 1,537-token prompt's third 512-row round, and
        /// the first decode step after a 1,025-token prompt's last row, read a node that plan had freed.
        /// </summary>
        protected override string EmissionVariant(int[] counts, int[] starts)
        {
            var modes = new System.Text.StringBuilder();
            for (int s = 0; s < counts.Length; s++)
            {
                int end = starts[s] + counts[s];
                foreach (int ratio in _selectingRatios) modes.Append(end / ratio > _indexerTopK ? 's' : 'd');
                modes.Append(_candidateSource >= 0 && end / Ratio(_candidateSource) > (long)_candidateTopK * _candidateBlock ? 'c' : '-');
                modes.Append(':');
            }
            return modes.ToString();
        }

        /// <summary>The index sources' ratios, each once (a source selects by its own ratio's row count).</summary>
        private int[] _selectingRatios;

        // ---------------------------------------------------------------- per-step values

        /// <summary>This step's selections by (index source, sequence) and candidate masks by sequence.</summary>
        private readonly Dictionary<(int Layer, int Sequence), int> _selections = new();
        private readonly Dictionary<int, int> _candidates = new();

        /// <summary>This step's selections' picks [top-k, count] (I32) by (index source, sequence).</summary>
        private readonly Dictionary<(int Layer, int Sequence), int> _picks = new();

        /// <summary>Whether sequence <paramref name="s"/>'s attention past top-k reads its selection's rows gathered (one decode row
        /// on ggml_cuda and direct CUDA, as the legacy's KGATHER and its direct-CUDA engine's top-k list): the keys stop growing
        /// with the context; elsewhere the selection masks every compressed row (the frozen lanes' arithmetic).</summary>
        private bool GathersDecodeKeys(GraphStep step, int s) => _backend is BackendType.GgmlCuda or BackendType.Cuda && step.Counts[s] == 1;

        /// <summary>The candidate source's pooled block scores [blocks, count] by sequence, for the later stages of a layer split
        /// whose index layers it masks (handed on with the stage extra, DeepSeek41RuntimeModel.Stages.cs).</summary>
        private readonly Dictionary<int, (int Pooled, int Blocks)> _pooled = new();

        private protected override void OnNewStep(GraphStep step)
        {
            _selections.Clear();
            _candidates.Clear();
            _pooled.Clear();
            _picks.Clear();
            _writes.Clear();
            _receivedRows = null;
            _receivedDevice = null;
            _carriedQueries = _carriedWeights = _lastLayer = -1;
        }

        /// <summary>The replay cut reaches the replay layer before its selection is made (the replay layer and every index
        /// source after it select over the kept rows); nothing made before it is reused after it.</summary>
        private void OnReplayCut(GraphStep step)
        {
            NodesOf(step, -1);
            _selections.Clear();
            _candidates.Clear();
            _pooled.Clear();
            _picks.Clear();
        }

        // ---------------------------------------------------------------- compressors

        protected override void EmitAttentionInput(GraphStep step, int layer, int x)
        {
            NodesOf(step, layer);
            int ratio = Ratio(layer);
            if (ratio == 0 || _kvSource[layer] != layer) return;
            int head = _headDim;
            string norm = LayerName(layer, "attn_compressor_norm.weight");
            int kvAll = step.MatMul(LayerName(layer, "attn_compressor_kv.weight"), x);                       // [head, rows]
            if (ratio == 1)
            {
                // Every row is its own block: the normed key part at its own position.
                int latent = step.RmsNorm(kvAll, norm);
                WriteCompressed(step, layer, latent, step.Rows, step.Positions, s =>
                {
                    var rows = new int[step.Counts[s]];
                    for (int i = 0; i < rows.Length; i++) rows[i] = step.Starts[s] + i;   // the step's current positions
                    return (step.First[s], rows);
                });
                return;
            }
            int scoreAll = step.MatMul(LayerName(layer, "attn_compressor_gate.weight"), x);
            for (int s = 0; s < step.Sequences; s++)
            {
                var state = (DeepSeek41State)step.SequenceState(s, layer);
                int pooled = PoolCompressorBlocks(step, s, kvAll, scoreAll, state.Kv, state.Score, ratio, head, overlap: false,
                    out CompressorBlocks blocks);
                if (pooled >= 0)
                {
                    int n = blocks.Blocks;
                    int sequence = s;
                    Func<int[]> rowsNow = blocks.RowsOf;
                    WriteCompressed(step, layer, step.RmsNorm(pooled, norm), n, blocks.Positions, _ => (0, rowsNow()), only: sequence);
                }
                PersistCompressorRing(step, blocks);
            }
        }

        /// <summary>
        /// The normed latents [head, n] of a source's blocks (their rotary positions <paramref name="positions"/>, I32 [n]) into
        /// its caches: the indexer key (<c>indexer.attn_k</c>, its norm, the rotary, MXFP4) and the compressed key (the rotary,
        /// NVFP4). <paramref name="rowsOf"/> gives sequence s's first block and cache rows at the step's current positions (an
        /// advanced step asks again; <paramref name="only"/>: one sequence's blocks, the first at 0).
        /// </summary>
        private void WriteCompressed(GraphStep step, int layer, int latent, int n, int positions, Func<int, (int First, int[] Rows)> rowsOf,
            int only = -1)
        {
            const long f = sizeof(float);
            int head = _headDim, id = _indexerDim;
            RotarySpec rope = RotaryOf(layer);
            int ik = step.RmsNorm(step.MatMul(LayerName(layer, "indexer.attn_k.weight"), latent, n), LayerName(layer, "indexer.k_norm.weight"));
            ik = step.Op(GraphOp.QuantRound, stackalloc[] { RotateTail(step, step.Reshape(ik, id, 1, n), id, 1, n, rope, positions) },
                stackalloc long[] { Mxfp4 });
            int ck = step.Op(GraphOp.QuantRound, stackalloc[] { RotateTail(step, step.Reshape(latent, head, 1, n), head, 1, n, rope, positions) },
                stackalloc long[] { Nvfp4 });
            int kvType = KvCacheGraphType;
            for (int s = 0; s < step.Sequences; s++)
            {
                if (only >= 0 && s != only) continue;
                var (first, rows) = rowsOf(s);
                if (rows.Length == 0) continue;
                Slot slot = step.Slots[s];
                bool whole = rows.Length == n;
                int ikRows = whole ? step.Reshape(ik, id, n, 1) : step.Reshape(step.View2(ik, id, rows.Length, id * f, first * id * f), id, rows.Length, 1);
                int ckRows = whole ? step.Reshape(ck, head, n, 1) : step.Reshape(step.View2(ck, head, rows.Length, head * f, first * head * f), head, rows.Length, 1);
                Tensor lid = ExtraCacheOf(slot.K, layer, 1, step.RankIndex), comp = ExtraCacheOf(slot.K, layer, 0, step.RankIndex);
                int sequence = s;
                Func<int[]> rowsNow = () => rowsOf(sequence).Rows;
                if (Staged) NoteSourceWrite(layer, s, rows, rowsNow, step.Reshape(ckRows, head, rows.Length), step.Reshape(ikRows, id, rows.Length));
                int writeRows = FollowRows(step, rowsNow);
                step.Effect(step.Op(GraphOp.SetRows, step.State(lid, kvType, id, lid.Sizes[1], 1), ikRows, writeRows));
                step.Effect(step.Op(GraphOp.SetRows, step.State(comp, kvType, head, comp.Sizes[1], 1), ckRows, writeRows));
            }
        }

        // ---------------------------------------------------------------- projections and rotary

        /// <summary>q: wq_a, its norm (kept: the indexer reads it), wq_b, no per-head norm; k = v: wkv and its norm. On an index
        /// source that selects in this step: the indexer's queries (rotated, MXFP4-rounded) and head weights.</summary>
        protected override bool EmitAttentionProjections(GraphStep step, int layer, int x, out int q, out int k, out int v)
        {
            LayerNodes nodes = NodesOf(step, layer);
            int rows = step.Rows, heads = Config.NumHeads;
            int qr = step.RmsNorm(step.MatMul(LayerName(layer, "attn_q_a.weight"), x), LayerName(layer, "attn_q_a_norm.weight"));
            nodes.Qr = qr;
            q = step.Reshape(step.MatMul(LayerName(layer, "attn_q_b.weight"), qr), _headDim, heads, rows);
            k = step.RmsNorm(step.MatMul(LayerName(layer, "attn_kv.weight"), x), LayerName(layer, "attn_kv_a_norm.weight"));
            k = step.Reshape(k, _headDim, 1, rows);
            v = k;
            if (Ratio(layer) != 0 && _indexSource[layer] == layer && Enumerable.Range(0, step.Sequences).Any(s => Selects(step, layer, s)))
            {
                int iq = step.Reshape(step.MatMul(LayerName(layer, "indexer.attn_q_b.weight"), qr), _indexerDim, _indexerHeads, rows);
                iq = RotateTail(step, iq, _indexerDim, _indexerHeads, rows, RotaryOf(layer), step.Positions);
                nodes.IndexerQueries = step.Op(GraphOp.QuantRound, stackalloc[] { iq }, stackalloc long[] { Mxfp4 });
                nodes.IndexerWeights = step.Op(GraphOp.Scale, stackalloc[] { step.MatMul(LayerName(layer, "indexer.proj.weight"), x) }, default,
                    stackalloc[] { 1f / MathF.Sqrt((float)_indexerDim * _indexerHeads) });
            }
            return true;
        }

        /// <summary>The raw keys take the checkpoint's FP8 rounding before their F16 store.</summary>
        private protected override int RoundKey(GraphStep step, int k) => step.Op(GraphOp.QuantRound, stackalloc[] { k }, stackalloc long[] { Fp8 });

        /// <summary>Whether sequence <paramref name="s"/>'s rows see more compressed rows of the layer's ratio than top-k.</summary>
        private bool Selects(GraphStep step, int layer, int s) => (step.Starts[s] + step.Counts[s]) / Ratio(layer) > _indexerTopK;

        // ---------------------------------------------------------------- attention

        protected override int EmitAttentionCore(GraphStep step, int layer, int x, int s, int q, int k, int v, int mask, int keys,
            in AttentionKeys layout, float scale)
        {
            if (step.FloorOf(s) > 0)
                throw new NotSupportedException($"{Family}: an attention floor (a draft layer's) is not supported.");
            int count = step.Counts[s], start = step.Starts[s], end = start + count, ratio = Ratio(layer);
            Slot slot = step.Slots[s];
            int kvType = KvCacheGraphType;
            Tensor raw = slot.K[layer][step.RankIndex];
            int cells = (int)raw.Sizes[1], attended = AttendedRawCells(cells, end);
            int keysAll = RawKeys(step, raw, cells, attended);
            // A replayed call's replay layers wrote no rows before its replay start: those cells are not its positions'.
            int floor = _replay.Active && layer >= _replay.Layer ? step.ReplayStartOf(s) : -1;
            int maskAll = RawMask(step, s, cells, attended, floor);
            int visible = ratio == 0 ? 0 : end / ratio;
            if (visible > 0)
            {
                Tensor compressed = ExtraCacheOf(slot.K, CacheLayerOf(layer), 0, step.RankIndex);
                int compressedRows = (int)compressed.Sizes[1];
                int padded = PaddedCompressedRows(compressedRows, end, ratio);
                long rowBytes = RowBytes(kvType, _headDim);
                int cache = step.State(compressed, kvType, _headDim, compressedRows, 1);
                int rowsView = step.View3(cache, _headDim, padded, 1, rowBytes, rowBytes * padded, 0);
                int visibleMask = SharedCompressedMask(step, s, ratio, padded, compressedRows);
                int selected = Selection(step, layer, s, visibleMask, padded, visible);
                if (GathersDecodeKeys(step, s) && _picks.TryGetValue((_indexSource[layer], s), out int picks))
                {
                    // A decode row past top-k: the selection's rows gathered after the raw cells (the legacy's KGATHER), each with
                    // its visibility, instead of every compressed row under the selection's mask.
                    int topK = Math.Min(padded, _indexerTopK);
                    int ids = step.Reshape(picks, topK);
                    int rows = step.Op(GraphOp.Cast, stackalloc[] { step.Op(GraphOp.GetRows, step.View2(cache, _headDim, padded, rowBytes, 0), ids) },
                        stackalloc long[] { kvType });                                                         // [head, top-k]
                    int seen = step.Op(GraphOp.GetRows, step.Reshape(visibleMask, 1, padded), ids);                // [1, top-k]
                    keysAll = step.Op(GraphOp.Concat, stackalloc[] { keysAll, step.Reshape(rows, _headDim, topK, 1) }, stackalloc long[] { 1 });
                    maskAll = step.Op(GraphOp.Concat, stackalloc[] { maskAll,
                        step.Op(GraphOp.Cast, stackalloc[] { step.Reshape(seen, topK, 1) }, stackalloc long[] { GraphFormat.F16 }) }, stackalloc long[] { 0 });
                }
                else
                {
                    keysAll = step.Op(GraphOp.Concat, stackalloc[] { keysAll, rowsView }, stackalloc long[] { 1 });
                    maskAll = step.Op(GraphOp.Concat, stackalloc[] { maskAll, selected }, stackalloc long[] { 0 });
                }
            }
            bool promptChunk = step.PromptChunks && count > SmallChunkRows;
            // Exact F32 as the legacy's (its owned attention on CUDA, precise_matmul elsewhere): the rows it writes are quantized.
            // On ggml_cuda the bound of every row's keys (the raw window and a selection) also picks the legacy's sparse prefill.
            return step.FlashAttention(q, keysAll, keysAll, maskAll, scale, kvMax: _backend == BackendType.GgmlCuda ? _window + _indexerTopK : 0,
                promptChunk: promptChunk, sinks: step.Weight(LayerName(layer, "attn_sinks.weight")), exactF32: true);
        }

        /// <summary>
        /// The compressed rows' mask [padded, count] layer <paramref name="layer"/> attends for sequence <paramref name="s"/>: its
        /// index source's selection, made at the index source (the layers after it reuse it): every visible row while they fit
        /// top-k, else the lightning indexer's top-k of them (within the candidate filter's blocks on an index layer after the
        /// candidate source). The candidate source also builds that filter.
        /// </summary>
        private int Selection(GraphStep step, int layer, int s, int visibleMask, int padded, int visible)
        {
            int ix = _indexSource[layer];
            if (_selections.TryGetValue((ix, s), out int made)) return made;
            // The index source on an earlier stage (a layer split's boundary inside its group): its queries and head weights came
            // with the carry, and this stage scores its own copy of the keys again (the same selection).
            bool carried = layer != ix && StageOf(ix) != StageOf(layer);
            if (layer != ix && !carried)
                throw new InvalidOperationException($"{Family} layer {layer}: its index source {ix} made no selection in this step.");
            if (visible <= _indexerTopK) return _selections[(ix, s)] = visibleMask;

            int count = step.Counts[s], first = step.First[s];
            const long f = sizeof(float);
            int queries, weights;
            if (carried) (queries, weights) = (_carriedQueries, _carriedWeights);
            else
            {
                LayerNodes nodes = NodesOf(step, layer);
                (queries, weights) = (nodes.IndexerQueries, nodes.IndexerWeights);
            }
            if (queries < 0) throw new InvalidOperationException($"{Family} layer {layer}: no indexer queries for a selecting step.");
            if (step.Sequences > 1)
            {
                queries = step.Cont(step.View3(queries, _indexerDim, _indexerHeads, count, _indexerDim * f, (long)_indexerDim * _indexerHeads * f,
                    first * (long)_indexerDim * _indexerHeads * f));
                weights = step.Cont(step.View2(weights, _indexerHeads, count, _indexerHeads * f, first * _indexerHeads * f));
            }
            Tensor indexerCache = ExtraCacheOf(step.Slots[s].K, CacheLayerOf(layer), 1, step.RankIndex);
            int kvType = KvCacheGraphType;
            long rowBytes = RowBytes(kvType, _indexerDim);
            int cache = step.State(indexerCache, kvType, _indexerDim, indexerCache.Sizes[1], 1);
            int keys = step.Op(GraphOp.Cast, stackalloc[] { step.View3(cache, _indexerDim, 1, padded, rowBytes, rowBytes, 0) },
                stackalloc long[] { GraphFormat.F32 });                                                    // [d, 1, padded]
            // An index layer after the candidate source scores only the candidate blocks' rows (others -inf): the source's mask, or on
            // a later stage of a layer split the mask of the pooled block scores the source's stage handed on (the same mask).
            int indexerMask = visibleMask;
            if (_candidateSource >= 0 && ix > _candidateSource && visible > (long)_candidateTopK * _candidateBlock)
            {
                if (!_candidates.TryGetValue(s, out int candidate))
                    _candidates[s] = candidate = CarriedCandidateMask(step, layer, s, visibleMask, padded);
                indexerMask = candidate;
            }
            int score = step.Op(GraphOp.LightningIndexer, stackalloc[] { queries, keys, weights, indexerMask });   // [padded, count]
            if (layer == _candidateSource && visible > (long)_candidateTopK * _candidateBlock)
                _candidates[s] = CandidateMask(step, s, score, visibleMask, padded);
            int picks = RowPicks(step, score, Math.Min(padded, _indexerTopK));
            _picks[(ix, s)] = picks;
            // The legacy's build_top_k_mask: every pick keeps the visibility mask's value (a candidate-pruned visible row a pick
            // still reaches is attended, as the legacy's).
            return _selections[(ix, s)] = step.Op(GraphOp.TopKMask, stackalloc[] { visibleMask, picks }, stackalloc long[] { 0, 0, 0 });
        }

        /// <summary>
        /// The candidate filter of sequence <paramref name="s"/> (the legacy's CANDIDATE_SCORES / CANDIDATE_MASK): each row's
        /// indexer scores pooled into blocks of <c>candidate_block_size</c> by their maximum, the block of the row's position
        /// pinned (+inf; the legacy pins position / block whatever the ratio), the best <c>candidate_top_k</c> blocks kept (a block
        /// of -inf rows never), the mask [padded, count] of the visible rows of those blocks.
        /// </summary>
        private int CandidateMask(GraphStep step, int s, int score, int visibleMask, int padded)
        {
            int count = step.Counts[s], block = _candidateBlock;
            int blocks = (padded + block - 1) / block;
            int pins = Follow(step, () =>
            {
                var at = new int[count];
                for (int i = 0; i < count; i++) at[i] = step.Starts[s] + i;
                return at;
            });
            int pooled = step.Op(GraphOp.PoolMax1d, stackalloc[] { score, pins }, stackalloc long[] { block });   // [blocks, count]
            if (Staged && CandidateReadAfter(StageOf(_candidateSource))) _pooled[s] = (pooled, blocks);
            return CandidateFromPooled(step, pooled, visibleMask, blocks);
        }

        /// <summary>The candidate mask [padded, count] of pooled block scores <paramref name="pooled"/> [blocks, count]: the best
        /// <c>candidate_top_k</c> blocks' visible rows.</summary>
        private int CandidateFromPooled(GraphStep step, int pooled, int visibleMask, int blocks)
        {
            int block = _candidateBlock;
            int picks = RowPicks(step, pooled, Math.Min(_candidateTopK, blocks));
            var cells = new int[(long)block * blocks];
            for (int i = 0; i < cells.Length; i++) cells[i] = i;
            int cellsInput = step.InputI32(cells, block, blocks);
            Stays(step, cellsInput);   // the padded rows' blocks: another bucket is another graph (the mask's refill refuses)
            return step.Op(GraphOp.TopKMask, stackalloc[] { visibleMask, picks, pooled, cellsInput }, stackalloc long[] { 1, 1, 0 });
        }
    }
}
