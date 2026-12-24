// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4's attention on the runtime: one 512-wide K=V head per layer (<see cref="ValueIsKey"/>) in the slot's sliding
    /// ring, and on the compressed layers the compressed rows beside it in extra caches of their own row geometry
    /// (<see cref="ExtraCaches"/>):
    /// <list type="bullet">
    /// <item><b>Compressors</b> (<see cref="EmitAttentionInput"/>): every row projects a key part and a score part
    /// (<c>attn_compressor_kv</c>, <c>attn_compressor_gate</c> plus the position embedding of its place in its block); each block
    /// a step completes (position p with (p + 1) mod ratio = 0) is the softmax-weighted sum over its window (CSA, ratio 4: the
    /// previous block's first halves and its own second halves, 8 rows; HCA, ratio 128: its own 128 rows) per dimension,
    /// RMS-normed, rotated at its first position with the compressed rotary and written to the compressed cache at row p /
    /// ratio. The last window's rows a block reads from earlier steps are the layer's state (<see cref="CompressorState"/>: the
    /// last 8 or 128 rows' parts by position). A CSA layer runs a second compressor of the indexer's 128-wide keys.</item>
    /// <item><b>Attention</b> (<see cref="EmitAttentionCore"/>): a row at p attends the raw cells holding (p - window, p] and
    /// the compressed rows r &lt; (p + 1) / ratio: on an HCA layer every one, on a CSA layer the lightning indexer's top-k of
    /// them once more than top-k are visible (dense below: the selection keeps every one), with the sinks.</item>
    /// <item><b>Output</b> (<see cref="EmitAttentionOutput"/>): the inverse rotary of the rows' positions on the output's tail,
    /// then the grouped low-rank <c>attn_output_a</c>; the runtime applies <c>attn_output_b</c>.</item>
    /// </list>
    /// </summary>
    internal partial class DeepSeek4RuntimeModel
    {
        private protected int Ratio(int layer) => layer < Config.NumLayers ? _ratios[layer] : 0;

        private protected RotarySpec RotaryOf(int layer) => Ratio(layer) != 0 ? _ropeCompressed : _ropeRaw;

        /// <summary>The rows a compressor window spans (coff · ratio).</summary>
        private static int WindowRows(int ratio) => ratio == CsaRatio ? 2 * ratio : ratio;

        /// <summary>
        /// The rows of a compressor's state ring (position q in row q mod rows): its window, and the positions a rewind may
        /// reach back beside it, the raw ring's slack (its cells less the attention window: the rows a step writes; the whole
        /// context where the raw cache is linear). A rewind then reaches as far on the compressed layers as on the raw ring
        /// (<see cref="LayerStatesKeepTruncation"/>): a verify window's rejected rows, a re-rendered turn's tail. The window
        /// alone kept a CSA layer's rewinds within 4 positions.
        /// </summary>
        private protected int StateRingRows(int ratio)
        {
            int ring = RingCells(0);
            int slack = ring > 0 ? ring - _window : Math.Max(1, MaxContextLength);
            return WindowRows(ratio) + slack;
        }

        // ---------------------------------------------------------------- caches and state

        /// <summary>A CSA layer keeps its compressed keys and its indexer's (both one row per 4 cells), an HCA layer its compressed
        /// keys (one row per 128), in multiples of <see cref="CompressedRowAlignment"/> rows.</summary>
        protected override ExtraCache[] ExtraCaches(int layer) => Ratio(layer) switch
        {
            CsaRatio => new[] { new ExtraCache(_headDim, CsaRatio, CompressedRowAlignment), new ExtraCache(_indexerDim, CsaRatio, CompressedRowAlignment) },
            HcaRatio => new[] { new ExtraCache(_headDim, HcaRatio, CompressedRowAlignment) },
            _ => Array.Empty<ExtraCache>(),
        };

        /// <summary>
        /// The attention reads the compressed rows in views of this many (padded past the visible ones, masked): the caches hold
        /// whole multiples of it, so a short slot's view is a long one's (an HCA cache of a 512-cell slot held 4 rows, and read 4
        /// where a presized one read 16: other kernels' rounding). On ggml_cuda 256 (the raw cells are read in multiples of 256
        /// too), as the legacy's buckets: the keys [raw | compressed] are then a whole number of ggml-cuda's flash-attention KV
        /// strides (its kernels for 512-wide heads take only such; the explicit F32 product it fell back to was the slow path), and
        /// a decode step's graph changes every 256 compressed rows, not every 16 (each change is a trace and a graph build).
        /// Direct CUDA too: there each change is also a new recording of the stage's step (16-row buckets retraced and
        /// re-recorded a V4.1 stage every 16 or 32 positions), and its sparse attention reads only the rows a mask keeps.
        /// </summary>
        private protected int CompressedRowAlignment => CompressedRowAlignmentForTests.Value
            ?? (_backend is BackendType.GgmlCuda or BackendType.Cuda ? 256 : 16);

        /// <summary>Tests and diagnosis: the compressed caches' row alignment of the models created while set (null: the
        /// backend's).</summary>
        internal static readonly System.Threading.AsyncLocal<int?> CompressedRowAlignmentForTests = new();

        /// <summary>The attention reads the raw cache's first cells in multiples of this many (all of a ring past its first lap):
        /// the keys a row attends then depend on its position, not on its slot's capacity (a 512-cell slot's linear cache and a
        /// presized 768-cell ring had attended 512 and 768 cells under the same mask, rounding apart on the managed executor and
        /// MLX).</summary>
        private protected const int RawCellAlignment = 256;

        /// <summary>The raw cells a step ending at <paramref name="end"/> attends in a cache of <paramref name="cells"/>.</summary>
        private protected static int AttendedRawCells(int cells, int end)
            => (int)Math.Min(cells, ((long)end + RawCellAlignment - 1) / RawCellAlignment * RawCellAlignment);

        protected override bool AttentionLayerHasState(int layer) => Ratio(layer) != 0;

        /// <summary>The compressors' states are read and written by the attention layers' own graph ops.</summary>
        protected override bool RecurrentMixerLowers => true;

        protected override RecurrentState CreateRecurrentState(RankScope scope, int layer)
        {
            int ratio = Ratio(layer), cw = (ratio == CsaRatio ? 2 : 1) * _headDim;
            return new CompressorState(scope.Allocator, ExecutorFor(scope.Allocator), StateRingRows(ratio), cw,
                ratio == CsaRatio ? 2 * _indexerDim : 0);
        }

        /// <summary>
        /// A rewind to <paramref name="target"/> keeps every compressor's window: the rows before it that the next block
        /// boundary at or after it reads (its window, from the boundary back) must still hold those positions, which the state
        /// rings do for the last <see cref="StateRingRows"/> positions before <paramref name="cached"/>. (A boundary further on
        /// reads only rows the steps after the rewind write.) Any target, not a multiple of the ratios: the compressed rows of
        /// blocks the rewind reopens are masked until a step completes them again. V4 gains rewinds here (legacy aligned none).
        /// </summary>
        protected override bool LayerStatesKeepTruncation(int cached, int target)
        {
            foreach (int ratio in _ratios.Take(Config.NumLayers).Where(r => r != 0).Distinct())
            {
                int boundary = (target + ratio) / ratio * ratio - 1;   // the first p >= target with (p + 1) % ratio == 0
                int low = Math.Max(0, boundary - WindowRows(ratio) + 1);
                if (low <= target - 1 && low < cached - StateRingRows(ratio)) return false;
            }
            return true;
        }

        /// <summary>The compressor rings are addressed by position: the prefix cache truncates a cached conversation where
        /// <see cref="LayerStatesKeepTruncation"/>, the raw rings (and V4.1's row replay) allow.</summary>
        protected override bool StatesRewindByPosition => true;

        /// <summary>Each sequence's CSA attention, dense (all visible compressed rows within top-k) or selecting: the two emit
        /// different graphs.</summary>
        protected override string EmissionVariant(int[] counts, int[] starts)
        {
            if (!_ratios.Take(Config.NumLayers).Contains(CsaRatio)) return null;
            var modes = new char[counts.Length];
            for (int s = 0; s < counts.Length; s++) modes[s] = (starts[s] + counts[s]) / CsaRatio > _indexerTopK ? 's' : 'd';
            return new string(modes);
        }

        /// <summary>
        /// A compressed layer's per-sequence state: the projections of its compressor's last <see cref="StateRingRows"/> rows
        /// (and of its indexer's on a CSA layer), [rows, width] each, F32, row q mod rows holding position q's (written after
        /// each step, the step's rows). A step reads the window's rows before its first; the rest are what a rewind restores.
        /// </summary>
        private protected class CompressorState : RecurrentState
        {
            private readonly IGraphExecutor _executor;
            private readonly bool _host;

            public CompressorState(IAllocator allocator, IGraphExecutor executor, int rows, int width, int indexerWidth)
            {
                _executor = executor;
                _host = executor?.Capabilities.BindsHostPointers ?? true;
                Rows = rows;
                if (rows == 0) return;   // a state of other things (DeepSeek V4.1's Engram history) and no compressor
                Kv = New(allocator, rows, width);
                Score = New(allocator, rows, width);
                if (indexerWidth > 0)
                {
                    IndexerKv = New(allocator, rows, indexerWidth);
                    IndexerScore = New(allocator, rows, indexerWidth);
                }
            }

            private Tensor New(IAllocator allocator, int rows, int width)
            {
                var t = new Tensor(allocator, DType.Float32, rows, width);
                if (_host && t.Storage.TakeAllocationZeroGuarantee()) Invalidate(t);
                else Clear(t);
                return t;
            }

            public int Rows { get; }
            public Tensor Kv { get; }
            public Tensor Score { get; }
            public Tensor IndexerKv { get; }
            public Tensor IndexerScore { get; }

            private IEnumerable<Tensor> All
            {
                get
                {
                    if (Kv == null) yield break;
                    yield return Kv;
                    yield return Score;
                    if (IndexerKv != null)
                    {
                        yield return IndexerKv;
                        yield return IndexerScore;
                    }
                }
            }

            protected internal override long StateBytes => All.Sum(t => t.Storage.ByteLength);

            public override void Reset()
            {
                foreach (Tensor t in All) Clear(t);
            }

            public override bool ResetInPlace()
            {
                if (!_host)
                {
                    Reset();
                    return true;
                }
                unsafe
                {
                    foreach (Tensor t in All)
                    {
                        IntPtr p = HostPointer(t);
                        new Span<float>((float*)p, checked((int)t.ElementCount())).Clear();
                        GgmlBasicOps.UploadHostBufferRanges(p, stackalloc long[] { 0 }, stackalloc long[] { t.ElementCount() * sizeof(float) });
                    }
                }
                return true;
            }

            protected internal override IEnumerable<Tensor> HostTensors => All.ToArray();

            protected internal override bool CanCopy => true;

            protected internal override IEnumerable<Tensor> CheckpointTensors => All.ToArray();

            protected internal override Tensor[] GraphTensors => _host ? All.ToArray() : null;

            protected internal override bool GraphTensorsResetToZero => true;

            protected internal override unsafe void CopyFrom(RecurrentState source)
            {
                var other = (CompressorState)source;
                foreach (var (from, to) in other.All.Zip(All))
                {
                    if (!_host)
                    {
                        Ops.Copy(to, from);
                        continue;
                    }
                    long bytes = to.ElementCount() * sizeof(float);
                    Buffer.MemoryCopy((void*)HostPointer(from), (void*)HostPointer(to), bytes, bytes);
                    Invalidate(to);
                }
            }

            protected internal override unsafe bool CopyFromInPlace(RecurrentState source)
            {
                if (!_host)
                {
                    CopyFrom(source);
                    return true;
                }
                var other = (CompressorState)source;
                foreach (var (from, to) in other.All.Zip(All))
                {
                    long bytes = to.ElementCount() * sizeof(float);
                    Buffer.MemoryCopy((void*)HostPointer(from), (void*)HostPointer(to), bytes, bytes);
                    GgmlBasicOps.UploadHostBufferRanges(HostPointer(to), stackalloc long[] { 0 }, stackalloc long[] { bytes });
                }
                return true;
            }

            protected internal override void OnHostWritten()
            {
                if (!_host) return;
                foreach (Tensor t in All) Invalidate(t);
            }

            private static IntPtr HostPointer(Tensor t) => TensorComputePrimitives.GetStoragePointer(t);

            private void Invalidate(Tensor t)
            {
                _executor?.Invalidate(HostPointer(t));
                GgmlBasicOps.InvalidateTensorHostBuffer(t);
            }

            private unsafe void Clear(Tensor t)
            {
                if (!_host)
                {
                    Ops.Fill(t, 0);
                    return;
                }
                new Span<float>((float*)HostPointer(t), checked((int)t.ElementCount())).Clear();
                Invalidate(t);
            }

            public override void Dispose()
            {
                foreach (Tensor t in All)
                {
                    if (_host) Invalidate(t);
                    t.Dispose();
                }
            }
        }

        // ---------------------------------------------------------------- per-step values the layer's emitters share

        /// <summary>This step's per-layer nodes: the normed low-rank query (the indexer's input) and the indexer's queries and
        /// head weights (CSA layers).</summary>
        private protected sealed class LayerNodes
        {
            public int Qr = -1, IndexerQueries = -1, IndexerWeights = -1;
        }

        /// <summary>
        /// One step's values the family's emitters share (its nodes): per layer the query and indexer nodes, the masks made once
        /// a step, the hyper-connection gates a block's output reads (the derived family's own values too). Kept per step, not
        /// for the last step seen: a tensor-parallel step's ranks are emitted block by block, one rank's step after another's,
        /// and each rank's nodes are its own step's.
        /// </summary>
        private protected class StepFrame
        {
            public readonly Dictionary<int, LayerNodes> LayerNodes = new();
            public readonly Dictionary<(int Sequence, int Cells, int Attended, int Start, int Count, int Floor), int> RawMasks = new();
            public readonly Dictionary<(int Sequence, int Ratio, int Padded, int Start, int Count), int> CompressedMasks = new();

            /// <summary>A block's post gate and stream mix by its context (<see cref="HcGates"/>).</summary>
            public readonly Dictionary<int, (int Post, int Comb)> HcContexts = new();
        }

        private readonly System.Runtime.CompilerServices.ConditionalWeakTable<GraphStep, StepFrame> _frames = new();

        /// <summary>A new step's values (the derived family's frame).</summary>
        private protected virtual StepFrame NewFrame() => new StepFrame();

        /// <summary>The values of <paramref name="step"/> (empty on its first use).</summary>
        private protected StepFrame FrameOf(GraphStep step) => _frames.GetValue(step, _ => NewFrame());

        private protected LayerNodes NodesOf(GraphStep step, int layer)
        {
            Dictionary<int, LayerNodes> nodes = FrameOf(step).LayerNodes;
            if (!nodes.TryGetValue(layer, out LayerNodes made)) nodes[layer] = made = new LayerNodes();
            return made;
        }

        // ---------------------------------------------------------------- compressors

        /// <summary>The compressors of a compressed layer over the step's rows <paramref name="x"/> (the block's normed input),
        /// per sequence, before the attention reads their caches.</summary>
        protected override void EmitAttentionInput(GraphStep step, int layer, int x)
        {
            NodesOf(step, layer);
            int ratio = Ratio(layer);
            if (ratio == 0) return;
            EmitCompressor(step, layer, x, ratio, "attn_compressor", _headDim, cacheIndex: 0, indexer: false);
            if (ratio == CsaRatio)
                EmitCompressor(step, layer, x, ratio, "indexer_compressor", _indexerDim, cacheIndex: 1, indexer: true);
        }

        private void EmitCompressor(GraphStep step, int layer, int x, int ratio, string prefix, int head, int cacheIndex, bool indexer)
        {
            bool overlap = ratio == CsaRatio;
            int rows = step.Rows;
            int kvType = KvCacheGraphType;
            // Every row's parts: the key part, and the score part plus the position embedding of the row's place in its block.
            int kvAll = step.MatMul(LayerName(layer, prefix + "_kv.weight"), x);                            // [cw, rows]
            int places = Follow(step, () =>
            {
                var values = new int[step.Rows];
                for (int s = 0; s < step.Sequences; s++)
                    for (int i = 0; i < step.Counts[s]; i++) values[step.First[s] + i] = (step.Starts[s] + i) % ratio;
                return values;
            });
            int ape = step.Op(GraphOp.GetRows, step.Weight(LayerName(layer, prefix + "_ape.weight")), places);
            int scoreAll = step.Op(GraphOp.Add, step.MatMul(LayerName(layer, prefix + "_gate.weight"), x), ape);
            string norm = LayerName(layer, prefix + "_norm.weight");

            for (int s = 0; s < step.Sequences; s++)
            {
                Slot slot = step.Slots[s];
                var state = (CompressorState)step.SequenceState(s, layer);
                int pooled = PoolCompressorBlocks(step, s, kvAll, scoreAll, indexer ? state.IndexerKv : state.Kv,
                    indexer ? state.IndexerScore : state.Score, ratio, head, overlap, out CompressorBlocks blocks);
                if (pooled >= 0)
                {
                    int n = blocks.Blocks;
                    pooled = step.RmsNorm(pooled, norm);
                    int rotated = RotateTail(step, step.Reshape(pooled, head, 1, n), head, 1, n, _ropeCompressed, blocks.Positions);
                    int cacheTensorRows = (int)ExtraCacheOf(slot.K, layer, cacheIndex, step.RankIndex).Sizes[1];
                    int cache = step.State(ExtraCacheOf(slot.K, layer, cacheIndex, step.RankIndex), kvType, head, cacheTensorRows, 1);
                    step.Effect(step.Op(GraphOp.SetRows, cache, step.Reshape(rotated, head, n, 1), blocks.WriteRows));
                }
                PersistCompressorRing(step, blocks);
            }
        }

        /// <summary>What <see cref="PoolCompressorBlocks"/> made for one sequence: the number of blocks it pools, the inputs of their
        /// cache rows and rotary positions (and <see cref="RowsOf"/>, their cache rows at the step's current positions), and the
        /// state ring's update (its joined source and the rows to keep).</summary>
        private protected readonly record struct CompressorBlocks(int Blocks, int WriteRows, int Positions, Func<int[]> RowsOf,
            int KvSource, int ScoreSource, int KvState, int ScoreState, int Width, int KeepFrom, int KeepTo);

        /// <summary>
        /// Where a sequence's compressor blocks come from in a step (<see cref="PoolCompressorBlocks"/>), at the sequence's current
        /// position: the ring rows read before the step's (<see cref="RingRead"/>, a window's worth), the window rows of each block
        /// into [ring rows | the empty row | the step's rows] (<see cref="Read"/>), each block's cache row and rotary position, and
        /// the ring's update (the step's last rows: <see cref="KeepFrom"/> into ring rows <see cref="KeepTo"/>).
        /// <para>A step of more rows pools the blocks it completes (positions p with (p + 1) mod ratio = 0). A one-row step pools
        /// one block whatever its position: the window ending at its row, into the cache row of the block its row is in. Off a
        /// boundary that row is not yet visible to any row (a row at p sees rows r &lt; (p + 1) / ratio, and p / ratio is not one
        /// of them there), and the step that completes the block writes it again: the pool is the boundary step's at a boundary,
        /// unread elsewhere. So every decode step has one graph between boundaries (an advance runs it at the next position).</para>
        /// </summary>
        private protected readonly record struct CompressorPlan(int Before, int[] RingRead, int[] Read, int[] WriteRows, int[] Positions,
            int[] KeepFrom, int[] KeepTo)
        {
            public int Blocks => WriteRows.Length;
        }

        private protected static CompressorPlan PlanCompressor(GraphStep step, int s, int ratio, bool overlap, int ringRows)
        {
            int window = overlap ? 2 * ratio : ratio;
            int count = step.Counts[s], start = step.Starts[s], end = start + count;
            int rope = step.Slots[s].RopeDelta;
            // A whole window's ring rows at every position (one graph from the first position on): rows of positions before the
            // sequence's first read ring row 0 and are never used (their window rows are the empty row).
            int before = window;
            var ringRead = new int[before];
            for (int i = 0; i < before; i++) ringRead[i] = Math.Max(0, start - before + i) % ringRows;
            int RowOf(int position) => position < 0 ? before : position >= start ? before + 1 + position - start : position - (start - before);

            // The blocks this step pools: those it completes (boundaries p with (p + 1) % ratio == 0 in [start, end)), or a one-row
            // step's own (the window ending at its row).
            int firstBoundary = (start + ratio) / ratio * ratio - 1;
            int n = count == 1 ? 1 : firstBoundary < end ? (end - 1 - firstBoundary) / ratio + 1 : 0;
            var writeRows = new int[n];
            var positions = new int[n];
            var read = new int[window * n];
            for (int b = 0; b < n; b++)
            {
                int p = count == 1 ? start : firstBoundary + b * ratio;
                writeRows[b] = p / ratio;
                positions[b] = p + 1 - ratio + rope;
                for (int w = 0; w < window; w++)
                {
                    int at = p + 1 - window + w;
                    // Overlapping windows: the previous block's rows first (all blocks), then each block's own.
                    int slotIndex = overlap ? (w < ratio ? b * ratio + w : n * ratio + b * ratio + w - ratio) : b * window + w;
                    read[slotIndex] = RowOf(at);
                }
            }

            // The step's rows into the ring (its last ring's worth; read from the joined source, after every read of the ring).
            int kept = Math.Min(count, ringRows);
            var from = new int[kept];
            var to = new int[kept];
            for (int i = 0; i < kept; i++)
            {
                int position = end - kept + i;
                from[i] = RowOf(position);
                to[i] = position % ringRows;
            }
            return new CompressorPlan(before, ringRead, read, writeRows, positions, from, to);
        }

        /// <summary>
        /// Sequence <paramref name="s"/>'s compressor blocks over the step's key parts <paramref name="kvAll"/> and score parts
        /// <paramref name="scoreAll"/> ([width, rows]; width = 2 head on an overlapping window, else head) and its state ring
        /// (<paramref name="kvRing"/>, <paramref name="scoreRing"/>: earlier positions' parts, row q mod rows holding q's): each
        /// block the step pools (<see cref="CompressorPlan"/>: those it completes, a one-row step's own) is the softmax-weighted
        /// sum over its window per dimension (overlapping: the previous block's first halves and its own second halves, 2 ratio
        /// rows; else its own ratio rows). Returns the pooled rows [head, blocks] before any norm (-1: no block), and in
        /// <paramref name="blocks"/> their cache rows (p / ratio) and rotary positions (the block's first position), and the
        /// ring's update, which <see cref="PersistCompressorRing"/> emits once every read of the ring is. Every input follows the
        /// sequence's position on an advance.
        /// </summary>
        private protected int PoolCompressorBlocks(GraphStep step, int s, int kvAll, int scoreAll, Tensor kvRing, Tensor scoreRing, int ratio,
            int head, bool overlap, out CompressorBlocks blocks)
        {
            int window = overlap ? 2 * ratio : ratio, cw = (overlap ? 2 : 1) * head;
            const long f = sizeof(float);
            int count = step.Counts[s];
            int ringRows = (int)kvRing.Sizes[0];
            CompressorPlan plan = PlanCompressor(step, s, ratio, overlap, ringRows);
            CompressorPlan Now() => PlanCompressor(step, s, ratio, overlap, ringRows);
            // The row before every window's first block: no parts (zero values, -inf scores).
            var zeros = new float[cw];
            var minus = new float[cw];
            Array.Fill(minus, float.NegativeInfinity);
            int zeroRow = step.ConstantInputF32(zeros, cw, 1), minusRow = step.ConstantInputF32(minus, cw, 1);
            int kvState = step.State(kvRing, GraphFormat.F32, cw, ringRows);
            int scoreState = step.State(scoreRing, GraphFormat.F32, cw, ringRows);
            int kvRows = step.Sequences == 1 ? kvAll : step.View2(kvAll, cw, count, cw * f, step.First[s] * cw * f);
            int scoreRows = step.Sequences == 1 ? scoreAll : step.View2(scoreAll, cw, count, cw * f, step.First[s] * cw * f);
            // [the ring's rows of the positions just before the step (a window's worth: no block reads further back) | the empty
            // row | this step's rows]
            int before = plan.Before;
            int kvSource = step.Op(GraphOp.Concat, stackalloc[] { zeroRow, step.Cont(kvRows) }, stackalloc long[] { 1 });
            int scoreSource = step.Op(GraphOp.Concat, stackalloc[] { minusRow, step.Cont(scoreRows) }, stackalloc long[] { 1 });
            if (before > 0)
            {
                int ringInput = Follow(step, () => Now().RingRead);
                kvSource = step.Op(GraphOp.Concat, stackalloc[] { step.Op(GraphOp.GetRows, kvState, ringInput), kvSource }, stackalloc long[] { 1 });
                scoreSource = step.Op(GraphOp.Concat, stackalloc[] { step.Op(GraphOp.GetRows, scoreState, ringInput), scoreSource }, stackalloc long[] { 1 });
            }

            int n = plan.Blocks;
            int pooled = -1, writeRows = -1, positions = -1;
            if (n > 0)
            {
                // The window rows of a step at another position are the same ones once the ring read is a whole window (a refill
                // that finds them otherwise refuses the advance with the ring read's).
                int readInput = Follow(step, () => Now().Read);
                writeRows = FollowRows(step, () => Now().WriteRows);
                positions = Follow(step, () => Now().Positions);
                int kvRead = step.Op(GraphOp.GetRows, kvSource, readInput);                                 // [cw, window * blocks]
                int scoreRead = step.Op(GraphOp.GetRows, scoreSource, readInput);
                int values, scores;
                if (overlap)
                {
                    long m = (long)ratio * n;
                    // The previous blocks' first halves and the blocks' own second halves, as [head, ratio, blocks] views of
                    // the read rows (joined without copying each half out first).
                    values = step.Op(GraphOp.Concat, stackalloc[]
                    {
                        step.View3(kvRead, head, ratio, n, cw * f, ratio * cw * f, 0),
                        step.View3(kvRead, head, ratio, n, cw * f, ratio * cw * f, m * cw * f + head * f),
                    }, stackalloc long[] { 1 });
                    scores = step.Op(GraphOp.Concat, stackalloc[]
                    {
                        step.View3(scoreRead, head, ratio, n, cw * f, ratio * cw * f, 0),
                        step.View3(scoreRead, head, ratio, n, cw * f, ratio * cw * f, m * cw * f + head * f),
                    }, stackalloc long[] { 1 });
                }
                else
                {
                    values = step.Reshape(kvRead, head, window, n);
                    scores = step.Reshape(scoreRead, head, window, n);
                }
                // A softmax over each dimension's window, the weighted sum.
                values = step.Cont(step.Permute(values, 1, 0, 2, 3));                                       // [window, head, blocks]
                int weights = step.Op(GraphOp.SoftMaxExt, step.Cont(step.Permute(scores, 1, 0, 2, 3)));
                pooled = step.Op(GraphOp.SumRows, step.Op(GraphOp.Mul, values, weights));                  // [1, head, blocks]
                pooled = step.Reshape(step.Cont(step.Permute(pooled, 1, 0, 2, 3)), head, n);
            }

            // The step's rows into the ring (its last ring's worth; read from the joined source, after every read of the ring).
            int keepFrom = Follow(step, () => Now().KeepFrom), keepTo = FollowRows(step, () => Now().KeepTo);
            blocks = new CompressorBlocks(n, writeRows, positions, () => Now().WriteRows, kvSource, scoreSource, kvState, scoreState, cw,
                keepFrom, keepTo);
            return pooled;
        }

        /// <summary>The state ring's update of <see cref="PoolCompressorBlocks"/>: the step's last window rows by position.</summary>
        private protected static void PersistCompressorRing(GraphStep step, in CompressorBlocks blocks)
        {
            step.Effect(step.Op(GraphOp.SetRows, blocks.KvState, step.Op(GraphOp.GetRows, blocks.KvSource, blocks.KeepFrom), blocks.KeepTo));
            step.Effect(step.Op(GraphOp.SetRows, blocks.ScoreState, step.Op(GraphOp.GetRows, blocks.ScoreSource, blocks.KeepFrom), blocks.KeepTo));
        }

        // ---------------------------------------------------------------- projections and rotary

        /// <summary>q: wq_a, its norm (kept: the indexer reads it), wq_b, a weightless RMS norm per head; k = v: wkv and its
        /// norm. On a CSA layer also the indexer's queries (from the normed low-rank query) and head weights.</summary>
        protected override bool EmitAttentionProjections(GraphStep step, int layer, int x, out int q, out int k, out int v)
        {
            LayerNodes nodes = NodesOf(step, layer);
            // A tensor-parallel rank projects its own heads (attn_q_b's shard); the low-rank query, the K=V head and the
            // indexer run whole on every rank (DeepSeek4RuntimeModel.TensorParallel.cs).
            int rows = step.Rows, heads = StepHeads(step);
            int qr = step.RmsNorm(step.MatMul(LayerName(layer, "attn_q_a.weight"), x), LayerName(layer, "attn_q_a_norm.weight"));
            nodes.Qr = qr;
            q = step.Reshape(step.MatMul(LayerName(layer, "attn_q_b.weight"), qr), _headDim, heads, rows);
            q = step.Op(GraphOp.RmsNorm, stackalloc[] { q }, default, stackalloc[] { Config.Eps });
            k = step.RmsNorm(step.MatMul(LayerName(layer, "attn_kv.weight"), x), LayerName(layer, "attn_kv_a_norm.weight"));
            k = step.Reshape(k, _headDim, 1, rows);
            v = k;
            if (Ratio(layer) == CsaRatio)
            {
                int iq = step.Reshape(step.MatMul(LayerName(layer, "indexer.attn_q_b.weight"), qr), _indexerDim, _indexerHeads, rows);
                nodes.IndexerQueries = RotateTail(step, iq, _indexerDim, _indexerHeads, rows, _ropeCompressed, step.Positions);
                nodes.IndexerWeights = step.Op(GraphOp.Scale, stackalloc[] { step.MatMul(LayerName(layer, "indexer.proj.weight"), x) }, default,
                    stackalloc[] { 1f / MathF.Sqrt((float)_indexerDim * _indexerHeads) });
            }
            return true;
        }

        /// <summary>The layer's rotary on the queries' and the key's last dims; the key is rounded to F16 as the cache holds it
        /// (the rows a prompt chunk attends are the cached ones, as the legacy engines read them).</summary>
        protected override void EmitQueryKey(GraphStep step, int layer, ref int q, ref int k)
        {
            RotarySpec rope = RotaryOf(layer);
            int rows = step.Rows;
            q = RotateTail(step, step.Cont(q), _headDim, StepHeads(step), rows, rope, step.Positions);
            if (k < 0) return;
            k = RoundKey(step, RotateTail(step, step.Cont(k), _headDim, 1, rows, rope, step.Positions));
            k = step.Op(GraphOp.Cast, stackalloc[] { step.Op(GraphOp.Cast, stackalloc[] { k }, stackalloc long[] { GraphFormat.F16 }) },
                stackalloc long[] { GraphFormat.F32 });
        }

        /// <summary>The rotated key rows as the cache's trained rounding leaves them before its F16 store (V4: as they are).</summary>
        private protected virtual int RoundKey(GraphStep step, int k) => k;

        /// <summary>x [d, heads, n] (contiguous) with its last rotary dims rotated at <paramref name="positions"/> (I32 [n]): the
        /// rest as it is, the tail through ggml_rope_ext, joined again. Both parts are read as strided views of x (as the legacy
        /// engines read them): copying them out first cost two copy kernels a rotation (with many heads, the whole query again).</summary>
        private protected static int RotateTail(GraphStep step, int x, long d, long heads, long n, RotarySpec rope, int positions)
        {
            const long f = sizeof(float);
            long r = rope.Dims;
            int rest = step.View3(x, d - r, heads, n, d * f, d * heads * f, 0);
            int tail = step.View3(x, r, heads, n, d * f, d * heads * f, (d - r) * f);
            return step.Op(GraphOp.Concat, stackalloc[] { rest, step.RopeAt(tail, rope, positions) }, stackalloc long[] { 0 });
        }

        /// <summary>
        /// x [d, heads, n] with its last rotary dims turned back by the rows' angles (ggml_rope_ext_back: R(-theta), the YaRN
        /// magnitude kept): the odd element of each pair negated, the forward rotary, negated again. For a pair (a, b) the
        /// rotary of (a, -b) is (a c + b s, a s - b c), whose second element negated is R(-theta) (a, b); bit for bit
        /// ggml_rope_ext_back's products and sums, and no executor reads a negative position.
        /// </summary>
        private int InverseRotateTail(GraphStep step, int x, long d, long heads, long n, RotarySpec rope)
        {
            const long f = sizeof(float);
            long r = rope.Dims;
            int rest = step.View3(x, d - r, heads, n, d * f, d * heads * f, 0);
            int tail = step.View3(x, r, heads, n, d * f, d * heads * f, (d - r) * f);
            _pairSigns ??= Enumerable.Range(0, (int)r).Select(i => (i & 1) == 0 ? 1f : -1f).ToArray();
            int signs = step.ConstantInputF32(_pairSigns, r, 1, 1);
            int turned = step.RopeAt(step.Op(GraphOp.Mul, tail, signs), rope, step.Positions);
            return step.Op(GraphOp.Concat, stackalloc[] { rest, step.Op(GraphOp.Mul, turned, signs) }, stackalloc long[] { 0 });
        }

        private float[] _pairSigns;

        // ---------------------------------------------------------------- attention

        /// <summary>Every layer attends through the family's own core (<see cref="EmitAttentionCore"/>).</summary>
        protected override bool HasPlainDenseDecodeAttention(GraphStep step, int layer) => false;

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
            int maskAll = RawMask(step, s, cells, attended);
            int visible = ratio == 0 ? 0 : end / ratio;
            bool gathered = false;
            if (visible > 0)
            {
                Tensor compressed = ExtraCacheOf(slot.K, layer, 0, step.RankIndex);
                int compressedRows = (int)compressed.Sizes[1];
                int padded = PaddedCompressedRows(compressedRows, end, ratio);
                long rowBytes = RowBytes(kvType, _headDim);
                int cache = step.State(compressed, kvType, _headDim, compressedRows, 1);
                int rowsView = step.View3(cache, _headDim, padded, 1, rowBytes, rowBytes * padded, 0);
                int compressedMask = CompressedMask(step, s, ratio, padded, e => PaddedCompressedRows(compressedRows, e, ratio));
                bool selects = ratio == CsaRatio && visible > _indexerTopK;
                if (selects && GathersDecodeKeys(step, s))
                {
                    // A decode row past top-k on ggml_cuda: its selection's rows gathered after the raw cells (the legacy's KGATHER),
                    // each with its visibility, instead of every compressed row concatenated under the selection's mask: the keys a
                    // step copies and attends stop growing with the context. Every pick is live here (more rows are visible than
                    // top-k, and each visible row's score is finite), so a pick's visibility is the selection mask's value at it.
                    int topK = Math.Min(padded, _indexerTopK);
                    int ids = step.Reshape(SelectPicks(step, layer, s, compressedMask, padded, out _), topK);
                    int rows = step.Op(GraphOp.Cast, stackalloc[] { step.Op(GraphOp.GetRows, step.View2(cache, _headDim, padded, rowBytes, 0), ids) },
                        stackalloc long[] { kvType });                                                         // [head, top-k]
                    int seen = step.Op(GraphOp.GetRows, step.Reshape(compressedMask, 1, padded), ids);             // [1, top-k]
                    keysAll = step.Op(GraphOp.Concat, stackalloc[] { keysAll, step.Reshape(rows, _headDim, topK, 1) }, stackalloc long[] { 1 });
                    maskAll = step.Op(GraphOp.Concat, stackalloc[] { maskAll,
                        step.Op(GraphOp.Cast, stackalloc[] { step.Reshape(seen, topK, 1) }, stackalloc long[] { GraphFormat.F16 }) }, stackalloc long[] { 0 });
                    gathered = true;
                }
                else
                {
                    if (selects) compressedMask = SelectRows(step, layer, s, compressedMask, padded);
                    keysAll = step.Op(GraphOp.Concat, stackalloc[] { keysAll, rowsView }, stackalloc long[] { 1 });
                    maskAll = step.Op(GraphOp.Concat, stackalloc[] { maskAll, compressedMask }, stackalloc long[] { 0 });
                }
            }
            bool promptChunk = step.PromptChunks && count > SmallChunkRows;
            // A selecting CSA layer's rows see at most the window and the top-k: on ggml_cuda that bound lets a prompt chunk's rows
            // over a long window attend only those keys (ggml's sparse flash attention, from 4,096 keys on). A gathered decode row's
            // keys are only those.
            int kvMax = _backend == BackendType.GgmlCuda && !gathered && ratio == CsaRatio && visible > _indexerTopK ? _window + _indexerTopK : 0;
            return step.FlashAttention(q, keysAll, keysAll, maskAll, scale, kvMax: kvMax, promptChunk: promptChunk,
                sinks: step.Weight(LayerName(layer, "attn_sinks.weight")));
        }

        /// <summary>The first <paramref name="attended"/> of the raw cache's <paramref name="cells"/> cells as keys [d, attended, 1].</summary>
        private protected int RawKeys(GraphStep step, Tensor raw, int cells, int attended)
        {
            int kvType = KvCacheGraphType;
            int keys = step.State(raw, kvType, _headDim, cells, 1);
            if (attended == cells) return keys;
            long rowBytes = RowBytes(kvType, _headDim);
            return step.View3(keys, _headDim, attended, 1, rowBytes, rowBytes * cells, 0);
        }

        /// <summary>The raw cells' mask [attended, count] of sequence <paramref name="s"/> over the first
        /// <paramref name="attended"/> of the cache's <paramref name="cells"/>: a cell holds the latest position of its residue
        /// that the step wrote or an earlier one did (the slot's sliding ring, or its cache before the first lap); a row at p sees
        /// it while it lies in (p - window, p].</summary>
        private protected int RawMask(GraphStep step, int s, int cells, int attended, int floor = -1)
        {
            var masks = FrameOf(step).RawMasks;
            int count = step.Counts[s], start = step.Starts[s];
            if (masks.TryGetValue((s, cells, attended, start, count, floor), out int node)) return node;
            // At another position: the cells its rows attend (another extent, another graph: the refill refuses), the same floor.
            node = FollowF16(step, () => RawMaskValues(step.Starts[s], count, cells, AttendedRawCells(cells, step.Starts[s] + count), floor),
                attended, count);
            masks[(s, cells, attended, start, count, floor)] = node;
            return node;
        }

        private ushort[] RawMaskValues(int start, int count, int cells, int attended, int floor)
        {
            int last = start + count - 1;
            var values = new ushort[(long)attended * count];
            Array.Fill(values, NegativeInfinityF16);
            for (int c = 0; c < attended; c++)
            {
                int held = last - ((last - c) % cells + cells) % cells;
                if (held < 0) continue;
                for (int r = 0; r < count; r++)
                {
                    int p = start + r;
                    if (held <= p && held > p - _window && held >= floor) values[(long)r * attended + c] = 0;
                }
            }
            return values;
        }

        private protected const ushort NegativeInfinityF16 = 0xFC00;

        /// <summary>The compressed rows' mask [padded, count]: a row at p sees compressed row r &lt; (p + 1) / ratio. At another
        /// position (an advance) the same rule over that position's bucket of rows (<paramref name="rowsOf"/>: the padded rows
        /// for a step ending there; another bucket is another graph, the refill refuses).</summary>
        private protected int CompressedMask(GraphStep step, int s, int ratio, int padded, Func<int, int> rowsOf)
        {
            int count = step.Counts[s];
            return FollowF16(step, () => CompressedMaskValues(step.Starts[s], count, ratio, rowsOf(step.Starts[s] + count)), padded, count);
        }

        private static ushort[] CompressedMaskValues(int start, int count, int ratio, int padded)
        {
            var values = new ushort[(long)padded * count];
            for (int r = 0; r < count; r++)
            {
                int seen = (start + r + 1) / ratio;
                for (int c = 0; c < padded; c++) values[(long)r * padded + c] = c < seen ? (ushort)0 : NegativeInfinityF16;
            }
            return values;
        }

        /// <summary>The compressed rows a step ending at <paramref name="end"/> reads of a cache of <paramref name="cacheRows"/> rows
        /// (its visible rows padded to <see cref="CompressedRowAlignment"/>).</summary>
        private protected int PaddedCompressedRows(int cacheRows, int end, int ratio)
            => Math.Min(cacheRows, (end / ratio + CompressedRowAlignment - 1) / CompressedRowAlignment * CompressedRowAlignment);

        /// <summary><see cref="CompressedMask"/> made once a step for every layer that reads it.</summary>
        private protected int SharedCompressedMask(GraphStep step, int s, int ratio, int padded, int cacheRows)
        {
            var masks = FrameOf(step).CompressedMasks;
            var key = (s, ratio, padded, step.Starts[s], step.Counts[s]);
            if (!masks.TryGetValue(key, out int node))
                masks[key] = node = CompressedMask(step, s, ratio, padded, e => PaddedCompressedRows(cacheRows, e, ratio));
            return node;
        }

        /// <summary>A CSA layer's selection past top-k: the lightning indexer's scores of the visible rows (the heads' rectified
        /// dot products with the indexer keys, weighted), its top-k, and the mask kept to those.</summary>
        private int SelectRows(GraphStep step, int layer, int s, int mask, int padded)
        {
            int picks = SelectPicks(step, layer, s, mask, padded, out int score);
            return step.Op(GraphOp.TopKMask, stackalloc[] { mask, picks, score }, stackalloc long[] { 1, 0, 0 });
        }

        /// <summary>Whether sequence <paramref name="s"/>'s attention past top-k reads its selection's rows gathered: one decode row
        /// on ggml_cuda (the legacy's KGATHER) and on direct CUDA (the legacy direct-CUDA engine's top-k list); the keys stop
        /// growing with the context. Elsewhere the selection masks every compressed row (the frozen lanes' arithmetic).</summary>
        private protected bool GathersDecodeKeys(GraphStep step, int s)
            => !DecodeGatherDisabledForTests && _backend is BackendType.GgmlCuda or BackendType.Cuda && step.Counts[s] == 1;

        /// <summary>Tests and diagnosis: a decode row's selection masks every compressed row, as on the frozen lanes.</summary>
        internal bool DecodeGatherDisabledForTests { get; set; }

        /// <summary>The lightning indexer's scores [padded, count] of sequence <paramref name="s"/>'s rows (in <paramref name="score"/>)
        /// and each row's top-k picks of them [top-k, count] (I32).</summary>
        private int SelectPicks(GraphStep step, int layer, int s, int mask, int padded, out int score)
        {
            LayerNodes nodes = NodesOf(step, layer);
            int count = step.Counts[s], first = step.First[s];
            const long f = sizeof(float);
            int queries = nodes.IndexerQueries, weights = nodes.IndexerWeights;
            if (step.Sequences > 1)
            {
                queries = step.Cont(step.View3(queries, _indexerDim, _indexerHeads, count, _indexerDim * f, (long)_indexerDim * _indexerHeads * f,
                    first * (long)_indexerDim * _indexerHeads * f));
                weights = step.Cont(step.View2(weights, _indexerHeads, count, _indexerHeads * f, first * _indexerHeads * f));
            }
            Tensor indexerCache = ExtraCacheOf(step.Slots[s].K, layer, 1, step.RankIndex);
            int kvType = KvCacheGraphType;
            long rowBytes = RowBytes(kvType, _indexerDim);
            int cache = step.State(indexerCache, kvType, _indexerDim, indexerCache.Sizes[1], 1);
            int keys = step.Op(GraphOp.Cast, stackalloc[] { step.View3(cache, _indexerDim, 1, padded, rowBytes, rowBytes, 0) },
                stackalloc long[] { GraphFormat.F32 });                                                    // [d, 1, padded]
            score = step.Op(GraphOp.LightningIndexer, stackalloc[] { queries, keys, weights, mask });      // [padded, count]
            return RowPicks(step, score, Math.Min(padded, _indexerTopK));
        }

        /// <summary>
        /// Each row's <paramref name="k"/> best picks of <paramref name="score"/> [n, rows], as a contiguous I32 [k, rows]. TopK
        /// lowers on GGML to argsort and a view of its first k columns: a strided tensor the IR takes for contiguous, so
        /// <c>GraphStep.Cont</c> keeps it. ggml-vulkan declines a TopKMask over strided picks, which then ran on the CPU across
        /// the backend boundary, and in a prompt chunk that selects, the rows after the first kept other cells than the managed
        /// lane (V4 ggml_vulkan: its own chunking spread 0.24 against the legacy's 9.7e-3; V4.1's 6.4e-2). Copied contiguous
        /// on the device that sorts them (ggml-vulkan copies I32 itself), the picks stay there: V4's spread 6.5e-4 (F32) and
        /// 7.9e-3 (Q8_0), V4.1's 9.0e-3 and 1.4e-2. Elsewhere it is one copy of an already contiguous result.
        /// </summary>
        private protected static int RowPicks(GraphStep step, int score, int k)
            => step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, stackalloc[] { score }, stackalloc long[] { k }));

        // ---------------------------------------------------------------- output

        /// <summary>The inverse rotary on each head's tail (ggml_rope_ext_back, the legacy engines' R(-theta)), then the grouped
        /// low-rank projection: group g's heads through <c>attn_output_a</c>'s group g rows, the groups' results joined.</summary>
        protected override int EmitAttentionOutput(GraphStep step, int layer, int x, int attn)
        {
            NodesOf(step, layer);
            int rows = step.Rows, heads = StepHeads(step);
            int output = InverseRotateTail(step, step.Reshape(step.Cont(attn), _headDim, heads, rows), _headDim, heads, rows, RotaryOf(layer));
            int groupDim = Config.NumHeads / _oGroups * _headDim;
            const long f = sizeof(float);
            string name = LayerName(layer, "attn_output_a.weight");
            if (_groupedOutputWhole.Contains(layer))
            {
                // ggml_cuda and direct CUDA, a quantized LoRA, one device a stage (SplitGroupedOutput: never on tensor-parallel ranks):
                // one batched product over the groups (the legacy's: the weight as [group dim, rank, groups], the heads as [group dim,
                // rows, groups]), where a product, a copy and a join a group had cost three launches each (eight groups: 280 of a V4.1
                // decode step's 723 mat-vecs and 280 of its joins; on direct CUDA the joins were ~0.75 ms of device copies a decode step).
                int w = step.Reshape(step.Weight(name), groupDim, _oLora, _oGroups);
                int grouped = step.Permute(step.Reshape(output, groupDim, _oGroups, rows), 0, 2, 1, 3);       // [group dim, rows, groups]
                int low = step.Op(GraphOp.MulMat, w, grouped);                                                // [rank, rows, groups]
                return step.Reshape(step.Cont(step.Permute(low, 0, 2, 1, 3)), (long)_oLora * _oGroups, rows);
            }
            // A tensor-parallel rank's heads are whole groups (ShardingProblems): its groups' low-rank rows, which attn_output_b's
            // input-column shard of the rank reads.
            (int firstGroup, int groups) = RankGroups(step);
            int joined = -1;
            for (int g = 0; g < groups; g++)
            {
                int part = step.Cont(step.View2(output, groupDim, rows, (long)heads * _headDim * f, (long)g * groupDim * f));
                int low = step.MatMul(GroupWeight(name, firstGroup + g), part);                              // [rank, rows]
                joined = joined < 0 ? low : step.Op(GraphOp.Concat, stackalloc[] { joined, low }, stackalloc long[] { 0 });
            }
            return joined;
        }
    }
}
