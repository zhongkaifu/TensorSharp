// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4.1's Engram on the runtime (the legacy's build_engram / EngramLayer): before the attention block of each layer
    /// the GGUF names, every row's n-gram hashes of the sequence's compressed token ids (<see cref="Dsv41EngramData"/>; the
    /// history is sequence state, <see cref="DeepSeek41State"/>) select <c>hash_columns</c> table rows; their concatenation
    /// projects (<c>engram_wkv</c> / <c>engram_kv</c>) to one key per stream and a shared value; each stream's RMS-normed row
    /// (times <c>engram_q</c>) against its normed key (times <c>engram_k</c>; llama.cpp's layout folds both into
    /// <c>engram_gate</c>) gives the gate sigmoid(sign(s) sqrt(max(|s|, 1e-6))), s their dot over sqrt(n), and the stream
    /// becomes x + value · gate. An image row takes none (gate 0; its history entry -1). The table rows are gathered in the graph from the quantized table where it fits the device,
    /// and on the host (dequantized, an F32 input; the table read through the file mapping, warmed in the background)
    /// otherwise. Under tensor parallelism a device-gathered table is split by rows (design D6): rank r holds rows
    /// [r N / T, (r + 1) N / T), gathers the rows it holds and zeros for the others, and the ranks' shares are summed
    /// (<see cref="EmitLayerProloguePartial"/>): one value and zeros, so every rank's rows are the whole table's.
    /// </summary>
    internal sealed partial class DeepSeek41RuntimeModel
    {
        /// <summary>Positions of token history a sequence keeps for its n-grams (by position modulo this): a rewind reaches back at
        /// most this far less the n-gram (<see cref="LayerStatesKeepTruncation"/>).</summary>
        internal const int EngramHistoryRows = 4096;

        private const float EngramScoreFloor = 1e-6f;

        /// <summary>Per Engram layer (index into <see cref="Dsv41EngramData.Layers"/>): its table's name, the table row its rows
        /// start at (llama.cpp's combined table holds every layer's), the projection and the gate's weights.</summary>
        private (string Table, long FirstRow, string Kv, string Q, string K)[] _engramWeights;

        /// <summary>Whether the Engram tables are gathered on the host: they do not fit a quarter of the device (a rank's share
        /// of their rows under tensor parallelism), or the test seam says so. On a CPU backend the graph gathers them where they
        /// are. Under tensor parallelism a table whose rows do not split evenly over the ranks, and any table of a hybrid
        /// placement (its stages' ranks would each need their share of a table another stage's layers read), are gathered on the
        /// host: the same rows, said once.</summary>
        private bool DecideEngramPlacement(BackendType backend, int tpDegree, int layerSplitDegree)
        {
            bool? forced = EngramOnHostForTests.Value;
            long bytes = 0;
            string split = null;
            foreach (var layer in _engram.Layers)
            {
                string name = _engram.Slices != null ? Dsv41EngramData.CombinedTableName : Dsv41EngramData.TableName(layer.Id);
                if (!_gguf.Tensors.TryGetValue(name, out GgufTensorInfo info)) continue;
                bytes += NativeDequant.RowSize((int)info.Type, (long)info.Shape[0]) * layer.Rows;
                long rows = info.Shape.Length > 1 ? (long)info.Shape[1] : 0;
                if (tpDegree > 1 && rows % tpDegree != 0) split ??= $"{name}'s {rows} rows do not split over {tpDegree} ranks";
            }
            if (tpDegree > 1 && layerSplitDegree > 1) split ??= "a hybrid placement's stages would each need a share of every table";
            if (split != null && forced != true)
            {
                Console.WriteLine($"  Engram tables: gathered on the host under tensor parallelism ({split}).");
                return true;
            }
            if (forced is bool given) return given;
            long share = tpDegree > 1 ? bytes / tpDegree : bytes;
            if (backend is BackendType.Cpu or BackendType.GgmlCpu || share <= 1L << 30) return false;
            bool onHost = !(GgmlBasicOps.TryGetDeviceMemoryInfo(out _, out long total) && total > 0 && share <= total / 4);
            if (onHost)
                Console.WriteLine($"  Engram tables: {bytes / (double)(1L << 30):F1} GiB{(tpDegree > 1 ? $" ({share / (double)(1L << 30):F1} GiB a rank)" : "")}, " +
                    "gathered on the host (they do not fit a quarter of the device)");
            return onHost;
        }

        /// <summary>The device-gathered Engram tables split by rows over the tensor-parallel ranks (D6).</summary>
        private bool EngramRowsSharded => !_engramOnHost && Mesh is { TensorParallel: > 1, Stages: 1 } && RankGraphs;

        /// <summary>The Engram tables' rows (by table name), for the ranks' shares.</summary>
        private readonly System.Collections.Generic.Dictionary<string, long> _engramTableRows = new();

        /// <summary>The device-gathered tables split by rows over the ranks (column-parallel over a [dim, rows] table).</summary>
        protected override IEnumerable<WeightShardSpec> FamilyShardSpecs(int stage)
        {
            if (!EngramRowsSharded) yield break;
            foreach (string table in _engramTableRows.Keys)
                yield return new WeightShardSpec(table, WeightRole.GatheredTable, _engram.Layers[0].Id, WeightShardAxis.OutputRows, WeightStorage.Matrix);
        }

        /// <summary>The host-gathered tables are never bound on the accelerator (they are read through the file mapping).</summary>
        protected override bool IsHostOnlyWeight(string name)
            => _engramOnHost && (name == Dsv41EngramData.CombinedTableName || name.EndsWith(".engram_embd.weight", StringComparison.Ordinal));

        /// <summary>The combined Engram table is read by the Engram layers alone: a node of a multi-node pipeline that holds none of
        /// them loads none of it.</summary>
        protected override int[] GlobalWeightReaders(string name)
            => name == Dsv41EngramData.CombinedTableName && _engram != null ? Array.ConvertAll(_engram.Layers, l => l.Id) : null;

        /// <summary>The host-gathered tables stay a mapping, warmed into the page cache by parallel reads (the legacy's
        /// behaviour: the 1017's 125.9 GiB Q5_K table warmed in about 10 s, 100.8 GiB resident): copied, they were 125.9 GiB of
        /// memory nothing can reclaim in a 200 GB container (185.8 GiB resident, the cgroup at 186.3 GB before the first
        /// request).</summary>
        protected override bool CopiesHostOnlyTables => false;

        private void PrepareEngramWeights()
        {
            int n = Config.HiddenSize, hc = _hc;
            long lookup = _engram.HashColumns * (long)_engram.HeadDim;
            _engramWeights = new (string, long, string, string, string)[_engram.Layers.Length];
            for (int e = 0; e < _engram.Layers.Length; e++)
            {
                int l = _engram.Layers[e].Id;
                if (!OwnsLayer(l)) continue;
                bool combined = _engram.Slices != null;
                string table = combined ? Dsv41EngramData.CombinedTableName : Dsv41EngramData.TableName(l);
                long first = combined ? _engram.Slices[e].FirstRow : 0;
                // llama.cpp's layout stores q_weight * k_weight once (engram_gate) beside engram_kv (engram_wkv by another name).
                bool fused = _weights.ContainsKey(LayerName(l, "engram_gate.weight")) || _quantWeights.ContainsKey(LayerName(l, "engram_gate.weight"));
                string kv = LayerName(l, fused ? "engram_kv.weight" : "engram_wkv.weight");
                string q = LayerName(l, fused ? "engram_gate.weight" : "engram_q.weight");
                string k = fused ? null : LayerName(l, "engram_k.weight");
                foreach (string gain in new[] { q, k })
                    if (gain != null && (!_weights.TryGetValue(gain, out Tensor t) || t.ElementCount() != (long)n * hc))
                        throw new NotSupportedException($"{Family}: {gain} is missing or not [{n}, {hc}].");
                long projection = _quantWeights.TryGetValue(kv, out QuantizedWeight proj) ? proj.Ne0 * proj.Ne1
                    : _weights.TryGetValue(kv, out Tensor dense) ? dense.ElementCount() : -1;
                if (projection != lookup * (hc + 1) * n)
                    throw new NotSupportedException($"{Family}: {kv} is missing or not [{lookup}, {(hc + 1) * n}].");
                long tableRows = _quantWeights.TryGetValue(table, out QuantizedWeight tq) ? (tq.Ne0 == _engram.HeadDim ? tq.Ne1 : -1)
                    : _weights.TryGetValue(table, out Tensor denseTable) && denseTable.Sizes[^1] == _engram.HeadDim ? denseTable.Sizes[0] : -1;
                if (tableRows < first + _engram.Layers[e].Rows)
                    throw new NotSupportedException($"{Family}: the Engram table {table} is missing or does not hold layer {l}'s rows.");
                _engramTableRows[table] = tableRows;
                if (_engramOnHost && tq != null && tq.IsFileBacked) tq.AdviseRandomAccess();
                _engramWeights[e] = (table, first, kv, q, k);
            }
        }

        // ---------------------------------------------------------------- the layer

        protected override int EmitLayerPrologue(GraphStep step, int layer, int stream) => EmitEngram(step, layer, stream, -1);

        /// <summary>The Engram layer given the ranks' summed shares of its table rows (<see cref="EmitLayerProloguePartial"/>).</summary>
        protected override int EmitLayerPrologue(GraphStep step, int layer, int stream, int summed) => EmitEngram(step, layer, stream, summed);

        /// <summary>A rank's share of an Engram layer's table rows where the ranks split the table (D6): the rows its shard holds,
        /// zeros for the others ([cols · dim, rows]); -1 elsewhere (one device, the host-gathered tables, no Engram layer).</summary>
        protected override int EmitLayerProloguePartial(GraphStep step, int layer, int stream)
        {
            int e = layer < _engramOf.Length ? _engramOf[layer] : -1;
            if (e < 0 || step.Rank < 0 || !EngramRowsSharded) return -1;
            int[] ids = EngramRows(step, layer, e);
            string table = _engramWeights[e].Table;
            long share = _engramTableRows[table] / step.Degree, first = step.ShardRank * share;
            var local = new int[ids.Length];
            var mine = new float[ids.Length];
            for (int i = 0; i < ids.Length; i++)
            {
                bool held = ids[i] >= first && ids[i] < first + share;
                local[i] = held ? (int)(ids[i] - first) : 0;
                mine[i] = held ? 1f : 0f;
            }
            int got = step.Op(GraphOp.GetRows, step.Weight(table), step.InputI32(local, local.Length));         // [dim, cols·rows]
            got = step.Op(GraphOp.Mul, got, step.InputF32(mine, 1, mine.Length));
            return step.Reshape(got, _engram.HashColumns * (long)_engram.HeadDim, step.Rows);
        }

        /// <summary>The Engram layer's gated value into every stream; <paramref name="lookup"/> the step's table rows when the
        /// ranks summed them (-1: gathered here).</summary>
        private int EmitEngram(GraphStep step, int layer, int stream, int lookup)
        {
            Frame(step).LastLayer = layer;
            int e = layer < _engramOf.Length ? _engramOf[layer] : -1;
            if (e < 0) return stream;
            var (_, _, kvName, qName, kName) = _engramWeights[e];
            int rows = step.Rows, hc = _hc;
            long n = Config.HiddenSize;
            const long f = sizeof(float);
            if (lookup < 0) lookup = EngramLookup(step, layer, e);                                             // [cols·dim, rows]
            int kv = step.MatMul(kvName, lookup);                                                              // [(hc + 1) n, rows]
            int key = step.Reshape(step.Cont(step.View2(kv, n * hc, rows, (hc + 1) * n * f, 0)), n, hc, rows);
            int value = step.Cont(step.View2(kv, n, rows, (hc + 1) * n * f, hc * n * f));                     // [n, rows]
            int x = step.Reshape(step.Cont(stream), n, hc, rows);
            float eps = Config.Eps;
            int query = step.Op(GraphOp.Mul, step.Op(GraphOp.RmsNorm, stackalloc[] { x }, default, stackalloc[] { eps }), step.Weight(qName));
            key = step.Op(GraphOp.RmsNorm, stackalloc[] { key }, default, stackalloc[] { eps });
            if (kName != null) key = step.Op(GraphOp.Mul, key, step.Weight(kName));
            int dot = step.Op(GraphOp.SumRows, step.Op(GraphOp.Mul, query, key));                             // [1, hc, rows]
            int score = step.Op(GraphOp.Scale, stackalloc[] { dot }, default, stackalloc[] { 1f / MathF.Sqrt(n) });
            int magnitude = step.Op(GraphOp.Sqrt, step.Op(GraphOp.Sqr, score));
            int root = step.Op(GraphOp.Sqrt, stackalloc[] { step.Op(GraphOp.Clamp, stackalloc[] { magnitude }, default, stackalloc[] { EngramScoreFloor, float.MaxValue }) });
            int sign = step.Op(GraphOp.Div, score, step.Op(GraphOp.Clamp, stackalloc[] { magnitude }, default, stackalloc[] { float.Epsilon * 1e8f, float.MaxValue }));
            int gate = step.Op(GraphOp.Sigmoid, step.Op(GraphOp.Mul, sign, root));                           // [1, hc, rows]
            // An image row (a span's rows, delimiters included) takes no Engram: its gate is zero (Multimodal.cs).
            if (EngramTextMask(step) is int mask and >= 0) gate = step.Op(GraphOp.Mul, gate, mask);
            // value [n] times each stream's gate: [n, hc, rows] (a product over a unit axis: exact).
            int gated = step.Op(GraphOp.MulMat, step.Reshape(value, 1, n, rows), step.Reshape(gate, 1, hc, rows));
            return step.Reshape(step.Op(GraphOp.Add, x, gated), hc * n, rows);
        }

        /// <summary>The step's table rows of Engram layer <paramref name="e"/>, [cols · head dim, rows] F32: gathered in the graph
        /// from the quantized table, or on the host.</summary>
        private int EngramLookup(GraphStep step, int layer, int e)
        {
            int rows = step.Rows, columns = (int)_engram.HashColumns, dim = (int)_engram.HeadDim;
            int[] ids = EngramRows(step, layer, e);
            // An advanced decode step hashes its new tokens (writing them into the history, as a trace would) and gathers again.
            if (!_engramOnHost)
            {
                int idsInput = Follow(step, TracedThenRun(ids, () => EngramRows(step, layer, e)));
                int got = step.Op(GraphOp.GetRows, step.Weight(_engramWeights[e].Table), idsInput);   // [dim, cols·rows]
                return step.Reshape(got, (long)columns * dim, rows);
            }
            ReadOtherLayersAhead(step, layer, e);
            float[] now = ReadEngramRows(e, ids);
            if (MayAdvance(step) && step.TakesLateInputs && _quantWeights.TryGetValue(_engramWeights[e].Table, out QuantizedWeight table))
                return FollowLate(step, now, () => BeginEngramRows(e, table, EngramRows(step, layer, e)), (long)columns * dim, rows);
            return FollowF32(step, TracedThenRun(now, () => ReadEngramRows(e, EngramRows(step, layer, e))), (long)columns * dim, rows);
        }

        /// <summary>Each Engram layer's last read an advanced step began.</summary>
        private TensorSharp.GGML.HostTableRead[] _engramReads;

        /// <summary>
        /// Starts reading an advanced step's rows of Engram layer <paramref name="e"/>. The step's inputs are rewritten in order, so
        /// every Engram layer's read is under way before the step runs, and the graph takes each where it first needs it: a decode
        /// step had waited for one layer's rows after the other's with the devices idle.
        /// </summary>
        private TensorSharp.GGML.HostTableRead BeginEngramRows(int e, QuantizedWeight table, int[] ids)
        {
            _engramReads ??= new TensorSharp.GGML.HostTableRead[_engramWeights.Length];
            _engramReads[e]?.Dispose();
            return _engramReads[e] = new TensorSharp.GGML.HostTableRead(table.Data, NativeDequant.RowSize(table.GgmlType, table.Ne0),
                table.GgmlType, (int)_engram.HeadDim, ids);
        }

        /// <summary>The table rows of every row of the step for Engram layer <paramref name="e"/> (row-major, columns fastest),
        /// after writing the step's compressed token ids into each sequence's history (by position: a step emitted twice writes
        /// the same values).</summary>
        private int[] EngramRows(GraphStep step, int layer, int e)
        {
            int[] tokens = StepTokens;
            if (tokens == null || tokens.Length != step.Rows)
                throw new InvalidOperationException($"{Family} layer {layer}: Engram needs the step's {step.Rows} tokens.");
            int columns = (int)_engram.HashColumns;
            var ids = new int[(long)step.Rows * columns];
            long first = _engramWeights[e].FirstRow;
            // An image row's history entry is -1: the n-grams of the text after it stop there (the legacy's image positions).
            bool[] images = ImageRows(step);
            for (int s = 0; s < step.Sequences; s++)
            {
                var state = (DeepSeek41State)step.SequenceState(s, layer);
                int start = step.Starts[s], count = step.Counts[s], row = step.First[s];
                for (int i = 0; i < count; i++)
                    state.WriteHistory(start + i, images != null && images[row + i] ? -1 : _engram.CompressedId(tokens[row + i]));
                _engram.HashLayer(e, start, count, state.ReadHistory, ids.AsSpan(row * columns, count * columns));
            }
            if (first != 0)
                for (int i = 0; i < ids.Length; i++) ids[i] = checked((int)(ids[i] + first));
            return ids;
        }

        /// <summary>
        /// Starts reading the rows this step takes from the Engram layers after <paramref name="e"/>, beside the caller's own read:
        /// they follow from the step's tokens, which this layer's histories already hold (<see cref="ReadEngramRows"/> takes them
        /// where the rows are the ones the layer asks for). The reads wait on the disk, one layer after the other otherwise.
        /// </summary>
        private void ReadOtherLayersAhead(GraphStep step, int layer, int e)
        {
            int columns = (int)_engram.HashColumns;
            for (int other = e + 1; other < _engramWeights.Length; other++)
            {
                _engramAhead ??= new (int[], Task<float[]>)?[_engramWeights.Length];
                if (_engramWeights[other].Table == null || _engramAhead[other] != null) continue;
                var ids = new int[(long)step.Rows * columns];
                for (int s = 0; s < step.Sequences; s++)
                    _engram.HashLayer(other, step.Starts[s], step.Counts[s], ((DeepSeek41State)step.SequenceState(s, layer)).ReadHistory,
                        ids.AsSpan(step.First[s] * columns, step.Counts[s] * columns));
                if (_engramWeights[other].FirstRow is long first and not 0)
                    for (int i = 0; i < ids.Length; i++) ids[i] = checked((int)(ids[i] + first));
                int read = other;
                _engramAhead[other] = (ids, Task.Run(() => GatherEngramRows(read, ids)));
            }
        }

        /// <summary>The last host gather (ids, rows): a step of several ranks is emitted once a rank, and again where it finds no
        /// plan.</summary>
        private (int Layer, int[] Ids, float[] Rows) _engramLast;

        /// <summary>The table rows <paramref name="ids"/> of Engram layer <paramref name="e"/>, dequantized: [ids, head dim].</summary>
        private float[] ReadEngramRows(int e, int[] ids)
        {
            if (_engramLast.Ids != null && _engramLast.Layer == e && _engramLast.Ids.AsSpan().SequenceEqual(ids)) return _engramLast.Rows;
            float[] values = null;
            if (_engramAhead?[e] is { } ahead)
            {
                _engramAhead[e] = null;
                float[] read = ahead.Rows.GetAwaiter().GetResult();
                if (ahead.Ids.AsSpan().SequenceEqual(ids)) values = read;
            }
            values ??= GatherEngramRows(e, ids);
            _engramLast = (e, ids, values);
            // The piece after this one: its rows are read while the devices compute this one.
            if (_engramNext.Tokens != null && Array.FindLastIndex(_engramWeights, w => w.Table != null) == e) ReadNextPieceAhead();
            return values;
        }

        /// <summary>The prompt piece announced for after the current one, and its rows being read (by Engram layer).</summary>
        private (int[] Tokens, int At, int Count) _engramNext;
        private (int[] Ids, Task<float[]> Rows)?[] _engramAhead;

        protected override void OnNextPromptPiece(int[] tokens, int at, int count)
            => _engramNext = _engramOnHost && _engramWeights != null && at >= _engram.MaxNgramSize ? (tokens, at, count) : default;

        /// <summary>
        /// Where prompt steps stream experts from the host, a lone prompt's step is <see cref="PipelinedSoloStepTokens"/> rows (a
        /// remainder of at most a quarter step joins it), not the scheduler's 4,096: its ring pieces read each other's Engram rows
        /// ahead, and only its last runs the replay layers (<see cref="RowReplay"/>), 0.4-0.5 s each at every call's end on two A40s.
        /// </summary>
        protected override int FamilyPromptStepTokens(int start, int remaining)
        {
            if (!PromptStepsStreamHostExperts) return base.FamilyPromptStepTokens(start, remaining);
            int step = Math.Min(remaining, PipelinedSoloStepTokens);
            return remaining - step <= PipelinedSoloStepTokens / 4 ? remaining : step;
        }

        private void ReadNextPieceAhead()
        {
            (int[] tokens, int at, int count) = _engramNext;
            _engramNext = default;
            _engramAhead ??= new (int[], Task<float[]>)?[_engramWeights.Length];
            Task previous = Task.CompletedTask;
            for (int e = 0; e < _engramWeights.Length; e++)
            {
                if (_engramWeights[e].Table == null || _engramAhead[e] != null) continue;
                var ids = new int[checked(count * (int)_engram.HashColumns)];
                _engram.HashLayer(e, at, count, position => _engram.CompressedId(tokens[position]), ids);
                if (_engramWeights[e].FirstRow is long first and not 0)
                    for (int i = 0; i < ids.Length; i++) ids[i] = checked((int)(ids[i] + first));
                int layer = e;
                Task<float[]> read = previous.ContinueWith(_ => GatherEngramRows(layer, ids), TaskScheduler.Default);
                _engramAhead[e] = (ids, read);
                previous = read;
            }
        }

        /// <summary>No read of a table's rows is in flight (the tables' mapping is about to go).</summary>
        private void DropEngramAhead()
        {
            _engramNext = default;
            if (_engramReads != null)
                foreach (TensorSharp.GGML.HostTableRead read in _engramReads) read?.Dispose();
            _engramReads = null;
            if (_engramAhead == null) return;
            foreach (var ahead in _engramAhead)
                ahead?.Rows.ContinueWith(_ => { }, TaskScheduler.Default).Wait();
            _engramAhead = null;
        }

        private unsafe float[] GatherEngramRows(int e, int[] ids)
        {
            int dim = (int)_engram.HeadDim;
            var values = new float[(long)ids.Length * dim];
            if (!_quantWeights.TryGetValue(_engramWeights[e].Table, out QuantizedWeight table))
            {
                // An F32 table (the F32 fixture): its rows as they are.
                Tensor dense = _weights[_engramWeights[e].Table];
                for (int i = 0; i < ids.Length; i++)
                {
                    using Tensor row = dense.Narrow(0, ids[i], 1);
                    Array.Copy(row.GetElementsAsFloat(dim), 0, values, (long)i * dim, dim);
                }
                return values;
            }
            int type = table.GgmlType;
            long rowBytes = NativeDequant.RowSize(type, table.Ne0), data = (long)table.Data;
            if (IsGgmlBackend)
            {
                GgmlBasicOps.HostTableRows(table.Data, rowBytes, type, dim, ids, values);
                return values;
            }
            fixed (float* dst = values)
            {
                long at = (long)dst;
                void Row(int i) => NativeDequant.DequantizeToFloat32Native(type, (IntPtr)(data + ids[i] * rowBytes),
                    (IntPtr)(at + (long)i * dim * sizeof(float)), dim);
                if (ids.Length >= 64) Parallel.For(0, ids.Length, Row);
                else for (int i = 0; i < ids.Length; i++) Row(i);
            }
            return values;
        }

        // ---------------------------------------------------------------- sequence state

        /// <summary>
        /// A V4.1 layer's sequence state: a ratio-2 source's compressor pair (<see cref="DeepSeek4RuntimeModel.CompressorState"/>)
        /// and an Engram layer's token history: the compressed id of each position by position modulo
        /// <see cref="EngramHistoryRows"/> (host-only: the graphs never read it; copies, clones and checkpoints carry it).
        /// </summary>
        private sealed class DeepSeek41State : CompressorState
        {
            private readonly int[] _history;

            public DeepSeek41State(IAllocator allocator, IGraphExecutor executor, int rows, int width, int historyRows)
                : base(allocator, executor, rows, width, 0)
            {
                _history = historyRows > 0 ? new int[historyRows] : null;
            }

            public void WriteHistory(int position, int id) => _history[position % _history.Length] = id;

            public int ReadHistory(int position) => _history[position % _history.Length];

            public override void Reset()
            {
                base.Reset();
                if (_history != null) Array.Clear(_history);
            }

            public override bool ResetInPlace()
            {
                if (_history != null) Array.Clear(_history);
                return base.ResetInPlace();
            }

            protected internal override void CopyFrom(RecurrentState source)
            {
                base.CopyFrom(source);
                CopyHistory((DeepSeek41State)source);
            }

            protected internal override bool CopyFromInPlace(RecurrentState source)
            {
                bool kept = base.CopyFromInPlace(source);
                CopyHistory((DeepSeek41State)source);
                return kept;
            }

            protected internal override void AfterDeviceCopy(RecurrentState source)
            {
                base.AfterDeviceCopy(source);
                CopyHistory((DeepSeek41State)source);
            }

            private void CopyHistory(DeepSeek41State other)
            {
                if (_history != null) Array.Copy(other._history, _history, _history.Length);
            }

            /// <summary>A checkpoint file carries the token history (format 8): restored without it, the next positions' n-grams
            /// hashed zeros.</summary>
            protected internal override bool HasHostCheckpointBytes => _history != null;

            protected internal override byte[] HostCheckpointBytes()
            {
                if (_history == null) return Array.Empty<byte>();
                var bytes = new byte[_history.Length * sizeof(int)];
                Buffer.BlockCopy(_history, 0, bytes, 0, bytes.Length);
                return bytes;
            }

            protected internal override bool RestoreHostCheckpointBytes(ReadOnlySpan<byte> bytes)
            {
                if (_history == null) return bytes.Length == 0;
                if (bytes.Length != _history.Length * sizeof(int)) return false;
                System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(bytes).CopyTo(_history);
                return true;
            }
        }
    }
}
