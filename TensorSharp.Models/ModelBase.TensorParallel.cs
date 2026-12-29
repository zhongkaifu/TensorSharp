// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Models.Architecture;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.MLX;

namespace TensorSharp.Models
{

    // Tensor-parallel weight sharding and the collectives the sharded layers issue.
    // Split out of ModelBase.cs: it is one self-contained concern, it only runs when a
    // TP group is live, and it was a third of the file.
    public abstract partial class ModelBase
    {
        #region Tensor Parallelism

        /// <summary>
        /// Shard linear weights across GPUs for tensor parallelism. Call after
        /// <see cref="LoadWeights"/> and any weight fusion (e.g. FuseQKVWeights).
        ///
        /// Column-parallel weights (QKV, gate_up) are split along the output
        /// dimension (ne1 / Sizes[0]): each GPU gets outDim/tp consecutive rows.
        /// Row-parallel weights (output, down) are split along the input
        /// dimension (ne0 / Sizes[1]): each GPU gets inDim/tp columns.
        ///
        /// Replicated weights (norms, embeddings) are not sharded — every GPU
        /// keeps the full copy via the existing <see cref="_weights"/> dictionary.
        /// </summary>
        protected void ShardWeightsForTensorParallelism(
            IEnumerable<string> columnParallelPatterns,
            IEnumerable<string> rowParallelPatterns)
        {
            if (!IsTensorParallel) return;

            int tp = TpDegree;
            int globalTp = GlobalTpDegree;
            int rankOffset = TpRankOffset;
            var colPatterns = new List<string>(columnParallelPatterns);
            var rowPatterns = new List<string>(rowParallelPatterns);
            // The patterns are mostly whole tensor names (a routed-expert model lists every expert's members: Qwen3.8's
            // 74K), so a name is looked up first and only scanned for as a substring when it is not one of them; scanning
            // every name against every pattern cost a minute and a half of the load.
            var colNames = new HashSet<string>(colPatterns, StringComparer.Ordinal);
            var rowNames = new HashSet<string>(rowPatterns, StringComparer.Ordinal);
            bool IsColumn(string name) => colNames.Contains(name) || (!rowNames.Contains(name) && colPatterns.Any(p => name.Contains(p)));
            bool IsRow(string name) => rowNames.Contains(name) || (!colNames.Contains(name) && rowPatterns.Any(p => name.Contains(p)));

            // Shard quantized weights.
            var quantToRemove = new List<string>();
            var colParallelOwners = new HashSet<QuantizedWeight>(ReferenceEqualityComparer.Instance);
            foreach (var kv in _quantWeights)
            {
                string name = kv.Key;
                bool isCol = IsColumn(name);
                bool isRow = !isCol && IsRow(name);
                if (!isCol && !isRow) continue;

                var qw = kv.Value;
                var shards = new QuantizedWeight[tp];

                if (isCol)
                {
                    // Split along ne1 (output dim): consecutive rows.
                    long rowsPerShard = qw.Ne1 / globalTp;
                    long rowBytes = NativeDequant.RowSize(qw.GgmlType, qw.Ne0);
                    long bytesPerShard = rowsPerShard * rowBytes;

                    for (int lr = 0; lr < tp; lr++)
                    {
                        int globalRank = rankOffset + lr;
                        IntPtr shardPtr = new IntPtr((long)qw.Data + globalRank * bytesPerShard);
                        shards[lr] = QuantizedWeight.CreateExternalView(
                            shardPtr, bytesPerShard, qw.GgmlType, qw.Ne0, rowsPerShard, qw);
                    }

                    // Keep the original owner alive: column-parallel shards
                    // are external views into its buffer. Disposing it here
                    // would leave the shards with dangling pointers.
                    colParallelOwners.Add(qw);
                    _tpWholeOutputRows[name] = qw.Ne1;
                }
                else
                {
                    // Split along ne0 (input dim): extract block-aligned columns per row.
                    var type = (GgmlTensorType)qw.GgmlType;
                    long blockSize = GgufFile.GetBlockSize(type);
                    long typeSize = GgufFile.GetTypeSize(type);
                    long blocksPerRow = qw.Ne0 / blockSize;
                    long blocksPerShard = blocksPerRow / globalTp;
                    if (blocksPerRow % globalTp != 0)
                        throw new NotSupportedException(
                            $"Row-parallel shard of '{name}' would drop a tail: {qw.Ne0} columns is " +
                            $"{blocksPerRow} blocks of {blockSize} for {globalTp} ranks. A quantized " +
                            $"row can only be split on block boundaries, so ne0 must be a multiple of " +
                            $"{blockSize * globalTp}.");
                    long ne0PerShard = blocksPerShard * blockSize;
                    long srcRowBytes = NativeDequant.RowSize(qw.GgmlType, qw.Ne0);
                    long dstRowBytes = (ne0PerShard / blockSize) * typeSize;
                    long totalBytesPerShard = qw.Ne1 * dstRowBytes;
                    long blockBytesPerShard = blocksPerShard * typeSize;


                    // A load whose residency uploads the shards from their host bytes (per-rank graphs through the file loader,
                    // DeferRowParallelShardFill) cuts them there, a weight at a time with positional reads of the model file:
                    // the buffers are allocated now (untouched pages hold no memory) and filled just before their upload.
                    if (DeferRowParallelShardFill)
                    {
                        var buffers = new IntPtr[tp];
                        for (int lr = 0; lr < tp; lr++)
                        {
                            buffers[lr] = QuantizedWeight.AllocateBuffer(totalBytesPerShard);
                            shards[lr] = new QuantizedWeight(buffers[lr], totalBytesPerShard, qw.GgmlType, ne0PerShard, qw.Ne1) { Scale = qw.Scale };
                        }
                        lock (_deferredRowShards)
                            _deferredRowShards[name] = new DeferredRowShards(qw, qw.Ne1, srcRowBytes, dstRowBytes, blocksPerShard * typeSize,
                                rankOffset, buffers);
                        _tpQuantWeights[name] = shards;
                        RecordTpWeightScale(name, qw);
                        quantToRemove.Add(name);
                        // The source stays alive until its shards are cut or their devices hold them (disposed there).
                        colParallelOwners.Add(qw);
                        continue;
                    }

                    // Extract every rank's slice concurrently: each rank writes
                    // its own buffer, and when the source is the memory-mapped
                    // GGUF the parallel ranks fault in disjoint file regions at
                    // once — on slow or network-backed storage the page-fault
                    // reads, not the memcpy, are what this loop actually costs.
                    Parallel.For(0, tp, lr =>
                    {
                        int globalRank = rankOffset + lr;
                        IntPtr shardPtr = QuantizedWeight.AllocateBuffer(totalBytesPerShard);
                        unsafe
                        {
                            byte* src = (byte*)qw.Data.ToPointer();
                            byte* dst = (byte*)shardPtr.ToPointer();
                            long srcBlockOffset = globalRank * blocksPerShard * typeSize;
                            for (long row = 0; row < qw.Ne1; row++)
                            {
                                Buffer.MemoryCopy(
                                    src + row * srcRowBytes + srcBlockOffset,
                                    dst + row * dstRowBytes,
                                    dstRowBytes,
                                    blockBytesPerShard);
                            }
                        }
                        shards[lr] = new QuantizedWeight(shardPtr, totalBytesPerShard,
                            qw.GgmlType, ne0PerShard, qw.Ne1);
                        // A per-tensor scale is shard-invariant: it does not depend on
                        // the output row, and it distributes over the row-parallel
                        // AllReduce, so every shard carries the parent's value.
                        shards[lr].Scale = qw.Scale;
                    });
                }

                _tpQuantWeights[name] = shards;
                RecordTpWeightScale(name, qw);
                quantToRemove.Add(name);
            }

            // Remove original unsharded quantized weights that have been sharded.
            // Column-parallel owners are kept alive because their shards are
            // external views into the original buffer; only row-parallel
            // originals (whose shards own independent copies) are disposed.
            foreach (var name in quantToRemove)
            {
                var qw = _quantWeights[name];
                if (!colParallelOwners.Contains(qw))
                    qw.Dispose();
                _quantWeights.Remove(name);
            }

            // Shard F32 weights.
            var f32ToRemove = new List<string>();
            foreach (var kv in _weights)
            {
                string name = kv.Key;
                bool isCol = IsColumn(name);
                bool isRow = !isCol && IsRow(name);
                if (!isCol && !isRow) continue;

                var w = kv.Value;
                var shards = new Tensor[tp];

                // Split along dim 0 (output dim) or dim 1 (input dim).
                int axis = isCol ? 0 : 1;
                long shardSize = w.Sizes[axis] / globalTp;
                if (isCol) _tpWholeOutputRows[name] = w.Sizes[0];
                for (int lr = 0; lr < tp; lr++)
                    shards[lr] = CopyRankShard(w, lr, axis, (rankOffset + lr) * shardSize, shardSize);

                _tpWeights[name] = shards;
                f32ToRemove.Add(name);
            }

            foreach (var name in f32ToRemove)
            {
                _weights[name].Dispose();
                _weights.Remove(name);
            }

            Console.WriteLine($"  TP sharded: {quantToRemove.Count} quantized + {f32ToRemove.Count} F32 weights across {tp} GPUs.");
        }

        /// <summary>Entries [<paramref name="first"/>, <paramref name="first"/> + <paramref name="count"/>) of <paramref name="axis"/> (0: output rows, 1: input
        /// columns) of an F32 weight as a local rank's shard, on that rank's own device: a direct-CUDA rank cannot read another GPU's memory.</summary>
        private unsafe Tensor CopyRankShard(Tensor w, int rank, int axis, long first, long count)
        {
            long[] sizes = w.Sizes.ToArray();
            long width = w.ElementCount() / sizes[0];
            sizes[axis] = count;
            var shard = new Tensor(_tpGroup.GetAllocator(rank), DType.Float32, sizes);
            float* source = GetFloatPtrForRead(w) + (axis == 0 ? first * width : first), target = GetFloatPtrForOverwrite(shard);
            long rows = axis == 0 ? 1 : sizes[0], run = axis == 0 ? count * width : count;
            for (long row = 0; row < rows; row++)
                Buffer.MemoryCopy(source + row * width, target + row * run, run * sizeof(float), run * sizeof(float));
            InvalidateTensorDeviceCache(shard);
            return shard;
        }

        /// <summary>
        /// Whether <see cref="ShardWeightsForTensorParallelism"/> leaves the row-parallel quantized shards' bytes to be cut just
        /// before their upload (<see cref="FillDeferredRowShards"/>): set by a residency that uploads them from their host bytes a
        /// weight at a time (per-rank graphs through the file loader). Before, every row-parallel shard was cut out of the mapping
        /// while the weights were sharded, all of them held at once beside the mapped pages they were read from.
        /// </summary>
        private protected bool DeferRowParallelShardFill { get; set; }

        /// <summary>A row-parallel weight whose shards are cut at upload (<see cref="DeferRowParallelShardFill"/>): the whole weight,
        /// its rows, a row's bytes in it and in a shard, a rank's block of a row (the shard row), the first rank's global index
        /// and the local ranks' shard buffers.</summary>
        private protected sealed record DeferredRowShards(QuantizedWeight Source, long Rows, long SourceRowBytes, long ShardRowBytes,
            long RankBlockBytes, int FirstRank, IntPtr[] Buffers);

        /// <summary>The deferred row-parallel weights by name (<see cref="DeferRowParallelShardFill"/>).</summary>
        private readonly Dictionary<string, DeferredRowShards> _deferredRowShards = new();

        /// <summary>Whether <paramref name="name"/>'s row-parallel shards are still to be cut.</summary>
        private protected bool HasDeferredRowShards(string name)
        {
            lock (_deferredRowShards) return _deferredRowShards.ContainsKey(name);
        }

        /// <summary>The layout of <paramref name="name"/>'s deferred row-parallel shards (false: none deferred).</summary>
        private protected bool TryGetDeferredRowShards(string name, out DeferredRowShards deferred)
        {
            lock (_deferredRowShards) return _deferredRowShards.TryGetValue(name, out deferred);
        }

        /// <summary>Cut the deferred row-parallel shards of <paramref name="name"/> and dispose its whole weight (no-op when it has
        /// none, or they are cut). Safe from any thread.</summary>
        private protected void FillDeferredRowShards(string name)
        {
            DeferredRowShards deferred;
            lock (_deferredRowShards)
                if (!_deferredRowShards.Remove(name, out deferred)) return;
            try { FillRowShards(name, deferred); }
            finally { deferred.Source.Dispose(); }
        }

        /// <summary>Forget <paramref name="name"/>'s deferred row-parallel shards without cutting them (their devices hold them,
        /// written from the model files) and dispose its whole weight.</summary>
        private protected void ForgetDeferredRowShards(string name)
        {
            DeferredRowShards deferred;
            lock (_deferredRowShards)
                if (!_deferredRowShards.Remove(name, out deferred)) return;
            deferred.Source.Dispose();
        }

        /// <summary>Cut every deferred row-parallel shard (a residency that does not take them a weight at a time).</summary>
        private protected void FillAllDeferredRowShards()
        {
            string[] names;
            lock (_deferredRowShards) names = _deferredRowShards.Keys.ToArray();
            foreach (string name in names) FillDeferredRowShards(name);
        }

        /// <summary>Dispose the whole weights of deferred row-parallel shards that were never cut (a load that failed first).</summary>
        private protected void DropDeferredRowShards()
        {
            lock (_deferredRowShards)
            {
                foreach (DeferredRowShards deferred in _deferredRowShards.Values) deferred.Source.Dispose();
                _deferredRowShards.Clear();
            }
        }

        /// <summary>Every rank's input columns of every row of a row-parallel weight, into the ranks' buffers: the weight's bytes read
        /// once from the model file by positional reads where it is mapped (no page of the mapping becomes resident in the
        /// process), else copied from where they are.</summary>
        private unsafe void FillRowShards(string name, DeferredRowShards deferred)
        {
            IntPtr source = deferred.Source.Data;
            long sourceBytes = deferred.Source.RawBytes, rows = deferred.Rows, srcRowBytes = deferred.SourceRowBytes;
            long dstRowBytes = deferred.ShardRowBytes, rankBlockBytes = deferred.RankBlockBytes;
            int rankOffset = deferred.FirstRank;
            IntPtr[] buffers = deferred.Buffers;
            byte* src = (byte*)source;
            IntPtr temp = IntPtr.Zero;
            try
            {
                if (_gguf != null && TryResolveMapped(source, sourceBytes, out GgufFile file, out long offset))
                {
                    temp = (IntPtr)System.Runtime.InteropServices.NativeMemory.Alloc((nuint)sourceBytes);
                    for (long read = 0; read < sourceBytes;)
                    {
                        int n = file.ReadMappedBytes(offset + read, new Span<byte>((byte*)temp + read, (int)Math.Min(sourceBytes - read, 1 << 30)));
                        if (n <= 0) throw new System.IO.EndOfStreamException($"{name}: the model file ended inside the weight.");
                        read += n;
                    }
                    src = (byte*)temp;
                }
                byte* from = src;
                Parallel.For(0, buffers.Length, lr =>
                {
                    byte* dst = (byte*)buffers[lr];
                    long at = (rankOffset + lr) * rankBlockBytes;
                    for (long row = 0; row < rows; row++)
                        Buffer.MemoryCopy(from + row * srcRowBytes + at, dst + row * dstRowBytes, dstRowBytes, rankBlockBytes);
                });
            }
            finally
            {
                if (temp != IntPtr.Zero) System.Runtime.InteropServices.NativeMemory.Free((void*)temp);
            }
        }

        /// <summary>
        /// Output dimension (row count) of a possibly-quantized weight, or 0 if
        /// the weight is not present in either weight dictionary.
        /// </summary>
        protected int GetFusedOutputDim(string weightName)
        {
            if (_quantWeights.TryGetValue(weightName, out var qw))
                return (int)qw.Ne1;
            if (_weights.TryGetValue(weightName, out var w))
                return (int)w.Sizes[0];
            return 0;
        }

        /// <summary>
        /// Shard a column-parallel weight whose output dimension is the
        /// concatenation of several logical segments — e.g. a fused QKV
        /// projection [Q | K | V] or a fused FFN [gate | up].
        ///
        /// The generic <see cref="ShardWeightsForTensorParallelism"/> column
        /// split assigns each rank one CONTIGUOUS block of output rows. For a
        /// concatenated weight that mixes whole segments across ranks (rank 0
        /// gets all of Q/gate, rank 1 gets all of K+V/up), which is wrong: the
        /// forward pass re-splits each rank's shard expecting it to contain that
        /// rank's slice of EVERY segment, i.e. [seg0_r | seg1_r | …].
        ///
        /// This method instead gathers, for each rank, its 1/tp slice of every
        /// segment in order, producing the per-rank layout the forward pass
        /// expects. Every segment dim must be divisible by the global TP degree
        /// (enforced by the per-model ValidateTpConstraints for head counts and
        /// intermediate sizes). No-op if the weight is not present.
        /// </summary>
        protected void ShardConcatenatedColumnParallel(string weightName, params int[] segmentDims)
        {
            if (!IsTensorParallel) return;
            int globalTp = GlobalTpDegree;

            // Output-row indices for a global rank: its 1/tp slice of each segment.
            ShardOutputRows(weightName, globalRank =>
            {
                var idx = new List<int>();
                int baseOff = 0;
                foreach (int segDim in segmentDims)
                {
                    int perRank = segDim / globalTp;
                    int start = baseOff + globalRank * perRank;
                    for (int i = 0; i < perRank; i++)
                        idx.Add(start + i);
                    baseOff += segDim;
                }
                return idx.ToArray();
            });
        }

        /// <summary>
        /// Column-parallel shard by an arbitrary set of output rows per rank, gathered in the
        /// order <paramref name="rowsOfGlobalRank"/> gives them (any head layout: segmented,
        /// block-cyclic, ...). Quantized rows are independent blocks, so they move unchanged;
        /// F32 rows are copied. No-op when the weight is absent or nothing is sharded.
        /// </summary>
        protected void ShardOutputRows(string weightName, Func<int, int[]> rowsOfGlobalRank)
        {
            if (!IsTensorParallel) return;

            int tp = TpDegree;
            int rankOffset = TpRankOffset;

            if (_quantWeights.TryGetValue(weightName, out var qw))
            {
                long rowBytes = NativeDequant.RowSize(qw.GgmlType, qw.Ne0);
                var shards = new QuantizedWeight[tp];
                for (int r = 0; r < tp; r++)
                {
                    int[] rows = rowsOfGlobalRank(rankOffset + r);
                    long totalBytes = rows.Length * rowBytes;
                    IntPtr shardPtr = QuantizedWeight.AllocateBuffer(totalBytes);
                    unsafe
                    {
                        byte* src = (byte*)qw.Data.ToPointer();
                        byte* dst = (byte*)shardPtr.ToPointer();
                        for (int row = 0; row < rows.Length; row++)
                            Buffer.MemoryCopy(
                                src + (long)rows[row] * rowBytes,
                                dst + (long)row * rowBytes,
                                rowBytes, rowBytes);
                    }
                    shards[r] = new QuantizedWeight(shardPtr, totalBytes,
                        qw.GgmlType, qw.Ne0, rows.Length);
                    // A per-tensor scale is shard-invariant: it does not depend on
                    // the output row, and it distributes over the row-parallel
                    // AllReduce, so every shard carries the parent's value.
                    shards[r].Scale = qw.Scale;
                }

                _tpQuantWeights[weightName] = shards;
                _tpWholeOutputRows[weightName] = qw.Ne1;
                RecordTpWeightScale(weightName, qw);
                _quantWeights.Remove(weightName);
                qw.Dispose();
            }
            else if (_weights.TryGetValue(weightName, out var w))
            {
                int inDim = (int)w.Sizes[1];
                var shards = new Tensor[tp];
                for (int r = 0; r < tp; r++)
                {
                    int[] rows = rowsOfGlobalRank(rankOffset + r);
                    var shard = new Tensor(_tpGroup.GetAllocator(r), DType.Float32, rows.Length, inDim);
                    unsafe
                    {
                        float* srcPtr = GetFloatPtr(w);
                        float* dstPtr = GetFloatPtr(shard);
                        for (int row = 0; row < rows.Length; row++)
                            Buffer.MemoryCopy(
                                srcPtr + (long)rows[row] * inDim,
                                dstPtr + (long)row * inDim,
                                (long)inDim * 4, (long)inDim * 4);
                    }
                    shards[r] = shard;
                }

                _tpWeights[weightName] = shards;
                _tpWholeOutputRows[weightName] = w.Sizes[0];
                RecordTpWeightScale(weightName, null);
                _weights.Remove(weightName);
                w.Dispose();
            }
        }

        /// <summary>
        /// Row-parallel shard whose input columns are gathered in groups: rank r keeps the
        /// <paramref name="groupWidth"/>-wide column groups <paramref name="groupsOfGlobalRank"/>
        /// lists, in that order (e.g. a recurrent block's output projection, whose input is the
        /// rank's block-cyclic value heads). A quantized weight moves whole source blocks when
        /// the group width is a multiple of the block; otherwise each row is dequantized,
        /// gathered and re-encoded as Q8_0 (or kept F32 when 32 does not divide the group).
        /// </summary>
        protected void ShardInputColumnGroups(string weightName, Func<int, int[]> groupsOfGlobalRank, int groupWidth)
        {
            if (!IsTensorParallel) return;

            int tp = TpDegree;
            int rankOffset = TpRankOffset;

            if (_quantWeights.TryGetValue(weightName, out var qw))
            {
                var type = (GgmlTensorType)qw.GgmlType;
                long blockSize = GgufFile.GetBlockSize(type);
                long srcRowBytes = NativeDequant.RowSize(qw.GgmlType, qw.Ne0);
                var shards = new QuantizedWeight[tp];
                if (blockSize > 0 && groupWidth % blockSize == 0)
                {
                    long groupBytes = groupWidth / blockSize * GgufFile.GetTypeSize(type);
                    for (int r = 0; r < tp; r++)
                    {
                        int[] groups = groupsOfGlobalRank(rankOffset + r);
                        long ne0 = (long)groups.Length * groupWidth;
                        long dstRowBytes = groups.Length * groupBytes;
                        long total = qw.Ne1 * dstRowBytes;
                        IntPtr shardPtr = QuantizedWeight.AllocateBuffer(total);
                        unsafe
                        {
                            byte* src = (byte*)qw.Data.ToPointer();
                            byte* dst = (byte*)shardPtr.ToPointer();
                            for (long row = 0; row < qw.Ne1; row++)
                                for (int g = 0; g < groups.Length; g++)
                                    Buffer.MemoryCopy(
                                        src + row * srcRowBytes + groups[g] * groupBytes,
                                        dst + row * dstRowBytes + g * groupBytes,
                                        groupBytes, groupBytes);
                        }
                        shards[r] = new QuantizedWeight(shardPtr, total, qw.GgmlType, ne0, qw.Ne1) { Scale = qw.Scale };
                    }
                    _tpQuantWeights[weightName] = shards;
                }
                else if (groupWidth % 32 == 0)
                {
                    const int q8Type = (int)GgmlTensorType.Q8_0;
                    Console.WriteLine($"  {weightName}: {type} block ({blockSize} elements) does not divide the " +
                        $"{groupWidth}-column groups; re-encoding its tensor-parallel shards as Q8_0.");
                    for (int r = 0; r < tp; r++)
                    {
                        int[] groups = groupsOfGlobalRank(rankOffset + r);
                        long ne0 = (long)groups.Length * groupWidth;
                        long dstRowBytes = NativeDequant.RowSize(q8Type, ne0);
                        long total = qw.Ne1 * dstRowBytes;
                        IntPtr shardPtr = QuantizedWeight.AllocateBuffer(total);
                        unsafe
                        {
                            byte* src = (byte*)qw.Data.ToPointer();
                            byte* dst = (byte*)shardPtr.ToPointer();
                            var srcRow = new float[qw.Ne0];
                            var dstRow = new float[ne0];
                            fixed (float* sf = srcRow, df = dstRow)
                            {
                                for (long row = 0; row < qw.Ne1; row++)
                                {
                                    NativeDequant.DequantizeToFloat32Native(qw.GgmlType, (IntPtr)(src + row * srcRowBytes), (IntPtr)sf, qw.Ne0);
                                    for (int g = 0; g < groups.Length; g++)
                                        Buffer.MemoryCopy(sf + (long)groups[g] * groupWidth, df + (long)g * groupWidth,
                                            groupWidth * sizeof(float), groupWidth * sizeof(float));
                                    ManagedQuantizedOps.QuantizeRowFromFloat32(q8Type, df, (IntPtr)(dst + row * dstRowBytes), ne0);
                                }
                            }
                        }
                        shards[r] = new QuantizedWeight(shardPtr, total, q8Type, ne0, qw.Ne1) { Scale = qw.Scale };
                    }
                    _tpQuantWeights[weightName] = shards;
                }
                else
                {
                    var dense = new Tensor[tp];
                    for (int r = 0; r < tp; r++)
                    {
                        int[] groups = groupsOfGlobalRank(rankOffset + r);
                        long ne0 = (long)groups.Length * groupWidth;
                        var shard = new Tensor(_tpGroup.GetAllocator(r), DType.Float32, qw.Ne1, ne0);
                        unsafe
                        {
                            byte* src = (byte*)qw.Data.ToPointer();
                            float* dstBase = GetFloatPtr(shard);
                            var srcRow = new float[qw.Ne0];
                            fixed (float* sf = srcRow)
                            {
                                for (long row = 0; row < qw.Ne1; row++)
                                {
                                    NativeDequant.DequantizeToFloat32Native(qw.GgmlType, (IntPtr)(src + row * srcRowBytes), (IntPtr)sf, qw.Ne0);
                                    for (int g = 0; g < groups.Length; g++)
                                        Buffer.MemoryCopy(sf + (long)groups[g] * groupWidth, dstBase + row * ne0 + (long)g * groupWidth,
                                            groupWidth * sizeof(float), groupWidth * sizeof(float));
                                }
                            }
                        }
                        dense[r] = shard;
                    }
                    _tpWeights[weightName] = dense;
                }
                RecordTpWeightScale(weightName, qw);
                _quantWeights.Remove(weightName);
                qw.Dispose();
            }
            else if (_weights.TryGetValue(weightName, out var w))
            {
                int outDim = (int)w.Sizes[0];
                int inDim = (int)w.Sizes[1];
                var shards = new Tensor[tp];
                for (int r = 0; r < tp; r++)
                {
                    int[] groups = groupsOfGlobalRank(rankOffset + r);
                    int ne0 = groups.Length * groupWidth;
                    var shard = new Tensor(_tpGroup.GetAllocator(r), DType.Float32, outDim, ne0);
                    unsafe
                    {
                        float* srcPtr = GetFloatPtr(w);
                        float* dstPtr = GetFloatPtr(shard);
                        for (int row = 0; row < outDim; row++)
                            for (int g = 0; g < groups.Length; g++)
                                Buffer.MemoryCopy(srcPtr + (long)row * inDim + (long)groups[g] * groupWidth,
                                    dstPtr + (long)row * ne0 + (long)g * groupWidth,
                                    groupWidth * sizeof(float), groupWidth * sizeof(float));
                    }
                    shards[r] = shard;
                }
                _tpWeights[weightName] = shards;
                RecordTpWeightScale(weightName, null);
                _weights.Remove(weightName);
                w.Dispose();
            }
        }

        /// <summary>
        /// Shard a fused [gate | up] FFN projection as two equal column-parallel
        /// segments, deriving the half size from the weight itself. No-op if the
        /// weight is not present (e.g. a MoE layer with no dense gate_up).
        /// </summary>
        protected void ShardFusedGateUpColumnParallel(string weightName)
        {
            int fullDim = GetFusedOutputDim(weightName);
            if (fullDim <= 0) return;
            int half = fullDim / 2;
            ShardConcatenatedColumnParallel(weightName, half, half);
        }

        internal static readonly bool TpScaleDebug =
            Environment.GetEnvironmentVariable("TS_TP_SCALE_DEBUG") == "1";

        /// <summary>Remember a sharded weight's per-tensor scale under the name
        /// the TP linears resolve it by. Tolerates a null source (an F32 shard
        /// cut from a tensor that never had one).</summary>
        protected void RecordTpWeightScale(string weightName, QuantizedWeight source)
        {
            if (weightName == null)
                return;
            float s = source?.Scale ?? 1.0f;
            if (s != 1.0f)
            {
                _tpWeightScales[weightName] = s;
                if (TpScaleDebug)
                    Console.Error.WriteLine($"[tp-scale] recorded {weightName} = {s}");
            }
        }

        /// <summary>
        /// GGML counterpart of <see cref="PrepareCudaQuantizedWeightsForInferenceTP"/>:
        /// upload rank r's shard of every sharded weight to rank r's GPU, and the
        /// unsharded weights to rank 0.
        ///
        /// This is what actually splits the model across the GPUs. The shards are
        /// keyed in the native cache by host pointer *per rank*, so rank r's
        /// matmul finds its slice already resident on its own device and no GPU
        /// holds more than its share.
        ///
        /// Host copies are kept: unlike direct CUDA, the GGML path reads
        /// activations and any non-resident weight straight out of host memory,
        /// and the mmap'd GGUF pages cost no extra RAM.
        /// </summary>
        private void PrepareGgmlQuantizedWeightsForInferenceTP()
        {
            if (_cudaQuantWeightsPrepared || _tpGroup == null)
                return;

            EnsureQuantBackendAvailable();

            int tp = TpDegree;
            long[] bytesPerRank = new long[tp];
            int[] countPerRank = new int[tp];
            int tooLarge = 0;

            // Upload every rank concurrently: each rank's worker pushes only its
            // own shards (rank 0 also takes the replicated weights), so the
            // host reads — page faults against the memory-mapped GGUF included —
            // and the PCIe transfers to different GPUs overlap instead of
            // running one after another. RunPerRank pins each worker to its
            // rank, and the native per-rank buffer caches are mutex-protected,
            // so the concurrency here matches what inference already does.
            _tpGroup.RunPerRank(r =>
            {
                foreach (var kv in _tpQuantWeights)
                {
                    var qw = kv.Value[r];
                    // Same residency policy as the single-GPU preload: a routed
                    // expert belonging to a --n-cpu-moe layer is multiplied on the
                    // host, and uploading its shard would spend exactly the VRAM
                    // the flag exists to save.
                    if (!qw.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key))
                        continue;

                    // A zero-sized (or otherwise degenerate) shard is a producer
                    // bug in the model's TP sharding code. Say WHICH weight it is:
                    // the native preload can only report "invalid cache key, host
                    // data, and size", which is undiagnosable across the ~2400
                    // tensors of a real model.
                    if (qw.RawBytes <= 0 || qw.Ne0 <= 0 || qw.Ne1 <= 0)
                        throw new InvalidOperationException(
                            $"TP shard for weight '{kv.Key}' (rank {r}) is degenerate: " +
                            $"type={(GgmlTensorType)qw.GgmlType}, ne0={qw.Ne0}, ne1={qw.Ne1}, rawBytes={qw.RawBytes}. " +
                            "This is a bug in the model's TP weight sharding.");

                    IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                    if (!GgmlBasicOps.PreloadQuantizedWeight(cacheKey, qw.Data, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes))
                    {
                        qw.MarkDevicePreloadTooLarge();
                        Interlocked.Increment(ref tooLarge);
                        continue;
                    }
                    bytesPerRank[r] += qw.RawBytes;
                    countPerRank[r]++;
                }

                // Replicated weights (embeddings, the LM head, anything the
                // model did not shard) stay on rank 0: they are read by the
                // pre/post-transformer stages, which run there. Duplicating
                // them on every GPU would undo a chunk of the memory saving TP
                // just bought.
                if (r != 0)
                    return;
                foreach (var kv in _quantWeights)
                {
                    QuantizedWeight qw = kv.Value;
                    if (!qw.HasHostData || !ShouldPreloadCudaQuantWeightToDevice(kv.Key))
                        continue;
                    // A source weight that was folded into a TP shard has no reader
                    // left under tensor parallelism, but it is still sitting in
                    // _quantWeights. Uploading it puts a full unsharded copy of that
                    // tensor on rank 0 on top of the shards - which is exactly the
                    // "TP still loads the whole model on each GPU" complaint.
                    if (IsSupersededByTpShard(kv.Key))
                        continue;
                    if (string.Equals(kv.Key, "token_embd.weight", StringComparison.Ordinal)
                        && !CanUseGgmlQuantizedGetRows(qw.GgmlType)
                        && (_quantWeights.ContainsKey("output.weight") || _weights.ContainsKey("output.weight")))
                        continue;

                    IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                    if (!GgmlBasicOps.PreloadQuantizedWeight(cacheKey, qw.Data, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes))
                    {
                        qw.MarkDevicePreloadTooLarge();
                        Interlocked.Increment(ref tooLarge);
                        continue;
                    }
                    bytesPerRank[0] += qw.RawBytes;
                    countPerRank[0]++;
                }
            });

            // Architecture-specific per-rank weights that are not plain
            // QuantizedWeight shards (Gemma 4's stacked expert slices). A second
            // fan-out (rather than a tail call in the first) keeps the hook free
            // to assume every generic shard is already resident.
            _tpGroup.RunPerRank(r => PreloadGgmlTpAuxiliaryWeightsForRank(r, bytesPerRank, countPerRank));

            for (int r = 0; r < tp; r++)
            {
                Console.WriteLine($"  TP rank {r}: {countPerRank[r]} weight(s), {bytesPerRank[r] / 1024 / 1024} MB resident on GPU {_ggmlContext.DeviceIds[r]}");
            }
            if (tooLarge > 0)
                Console.WriteLine($"  {tooLarge} weight(s) exceeded the device single-buffer limit and stream from host memory.");

            // The banner above counts only quantized shards. Two other categories
            // decide whether tensor parallelism actually shrank per-GPU memory, and
            // neither was ever reported -- so "each GPU still loads the whole model"
            // could not be confirmed or refuted from a normal load log:
            //   * _tpWeights: shards that had to be DEQUANTIZED to F32 (mixed-quant
            //     Q/K/V, the packed GDN in-projection). These are ~8x the quantized
            //     bytes AND are served by the uncached generic matmul.
            //   * _quantWeights: whatever was never sharded at all, which stays
            //     replicated on rank 0 on top of its shards.
            long tpF32Bytes = 0;
            int tpF32Count = 0;
            foreach (var kv in _tpWeights)
            {
                var shards = kv.Value;
                if (shards == null) continue;
                tpF32Count++;
                foreach (var t in shards)
                    if (t != null) tpF32Bytes += t.ElementCount() * t.ElementType.Size();
            }
            if (tpF32Count > 0)
            {
                Console.WriteLine($"  TP F32 shards: {tpF32Count} weight(s), {tpF32Bytes / 1024 / 1024} MB across all ranks " +
                    "(dequantized because the source could not be split in its quant type; " +
                    "these also bypass the cached quantized matmul).");
            }
            long replicatedBytes = 0, supersededBytes = 0;
            int replicatedCount = 0, supersededCount = 0;
            foreach (var kv in _quantWeights)
            {
                if (kv.Value == null) continue;
                // Host-only lookup tables and stacked expert views are not replicated device weights.
                if (!ShouldPreloadCudaQuantWeightToDevice(kv.Key)) continue;
                if (IsSupersededByTpShard(kv.Key))
                {
                    supersededCount++;
                    supersededBytes += kv.Value.RawBytes;
                }
                else
                {
                    replicatedCount++;
                    replicatedBytes += kv.Value.RawBytes;
                }
            }
            if (replicatedCount > 0)
            {
                Console.WriteLine($"  TP unsharded on rank 0: {replicatedCount} quantized weight(s), " +
                    $"{replicatedBytes / 1024 / 1024} MB.");
            }

            // A large unsharded trunk can limit scaling. This is a weight-size
            // diagnostic, not a measured speed comparison. Sum the actual
            // shards because uneven partitions give ranks different sizes.
            long shardedBytes = AdditionalTpShardedBytes;
            foreach (var kv in _tpQuantWeights)
                if (kv.Value != null)
                    foreach (var shard in kv.Value)
                        if (shard != null) shardedBytes += shard.RawBytes;
            if (replicatedBytes > 0 && shardedBytes < replicatedBytes)
            {
                Console.Error.WriteLine(
                    $"WARNING: tensor parallelism sharded only {shardedBytes / 1024 / 1024} MB across " +
                    $"{TpDegree} ranks while {replicatedBytes / 1024 / 1024} MB remains unsharded on rank 0. " +
                    "Unsharded work and collective overhead may limit scaling; benchmark the selected " +
                    "configuration before assuming a speedup.");
            }
            if (supersededCount > 0)
            {
                Console.WriteLine($"  TP not resident: {supersededCount} fusion-source weight(s), " +
                    $"{supersededBytes / 1024 / 1024} MB (superseded by a shard; host mapping kept).");
            }

            GgmlBasicOps.SetActiveRank(0);
            _cudaQuantWeightsPrepared = true;
        }

        /// <summary>
        /// Hook for per-rank weights that do not live in
        /// <see cref="_tpQuantWeights"/> — Gemma 4's stacked expert slices, for
        /// instance. Called once per rank from a <c>RunPerRank</c> fan-out, so
        /// every rank uploads concurrently: the calling thread is already pinned
        /// to <paramref name="rank"/>'s GPU (do NOT call
        /// <c>GgmlBasicOps.SetActiveRank</c>), the implementation must touch only
        /// that rank's shards, and it must add what it uploaded to that rank's
        /// slot in the running totals so the load report stays accurate.
        /// </summary>
        protected virtual void PreloadGgmlTpAuxiliaryWeightsForRank(int rank, long[] bytesPerRank, int[] countPerRank) { }

        /// <summary>
        /// True when <paramref name="weightName"/> is still present in
        /// <see cref="_quantWeights"/> only because a fusion kept its sources alive,
        /// and tensor parallelism reads the fused/sharded tensor instead. Such a
        /// weight must not be uploaded to rank 0: it would duplicate, unsharded, a
        /// tensor the TP path already holds in shards. The host mapping stays, so a
        /// rare non-TP reader can still stream it.
        /// </summary>
        protected virtual bool IsSupersededByTpShard(string weightName) => false;

        /// <summary>
        /// Bytes that tensor parallelism really did split but that do NOT live in
        /// <see cref="_tpQuantWeights"/> - the expert-parallel stacked slices, for
        /// instance, which are per-rank views rather than QuantizedWeight shards.
        /// Counted alongside <see cref="_tpQuantWeights"/> when judging whether the
        /// split was worthwhile, so an architecture that shards the bulk of its
        /// weight through that route is not accused of having sharded almost nothing.
        /// </summary>
        protected virtual long AdditionalTpShardedBytes => 0;

        /// <summary>
        /// True when the MoE layers under TP fall back to the per-token,
        /// per-expert dispatch loop, which is slow enough that startup needs the
        /// lightweight warmup. Architectures with a batched per-rank MoE path
        /// override this to false.
        /// </summary>
        protected virtual bool MoEUnderTpIsSlow => IsTensorParallel && HasMoEExpertWeights;

        /// <summary>
        /// Preload TP-sharded quantized weights onto their respective GPUs.
        /// Each shard is uploaded to the GPU that will use it, then the host
        /// copy is released.
        /// </summary>
        protected void PrepareCudaQuantizedWeightsForInferenceTP()
        {
            if (_backend == BackendType.GgmlCuda || _backend == BackendType.GgmlVulkan)
            {
                PrepareGgmlQuantizedWeightsForInferenceTP();
                return;
            }

            if (_backend != BackendType.Cuda || _tpQuantWeights.Count == 0)
                return;

            // When CUDA kernels are unavailable (PTX load failed), device-side
            // quantized matmul will fail and every op falls back to the CPU
            // dequant path.  In that case we MUST keep the host data alive
            // regardless of ShouldRetainCudaHostQuantWeight.
            bool kernelsAvailable = _allocator is CudaAllocator primaryAlloc
                && CudaQuantizedOps.AreKernelsAvailable(primaryAlloc);

            long preloadedBytes = 0;
            int preloadedCount = 0;

            long tpTotalBytes = 0;
            int tpTotalCount = 0;
            int tpDebugPrinted = 0;
            foreach (var kv in _tpQuantWeights)
            {
                foreach (var s in kv.Value)
                {
                    tpTotalBytes += s.RawBytes;
                    tpTotalCount++;
                }
                if (tpDebugPrinted < 3)
                {
                    var firstShard = kv.Value[0];
                    Console.WriteLine($"    TP debug: {kv.Key} shards={kv.Value.Length} shardRawBytes={firstShard.RawBytes} ne0={firstShard.Ne0} ne1={firstShard.Ne1} type={firstShard.GgmlType}");
                    tpDebugPrinted++;
                }
            }
            Console.WriteLine($"  TP sharded weights to preload: {tpTotalCount} shards, {tpTotalBytes / 1024 / 1024} MB total");

            int skippedExpertShards = 0;
            var oomShardsPerRank = new int[TpDegree];
            var oomBytesPerRank = new long[TpDegree];
            foreach (var kv in _tpQuantWeights)
            {
                var shards = kv.Value;
                bool retain = !kernelsAvailable || ShouldRetainCudaHostQuantWeight(kv.Key);
                // MoE expert shards are numerous (experts × layers × ranks) but they
                // are also the overwhelming majority of the model's bytes — on
                // Qwen3.5-35B-A3B they are ~15.6 GB of a 17 GB checkpoint. Keeping
                // them on the host (as this path used to) meant TP loaded almost
                // nothing into VRAM and every routed expert ran the CPU dequant
                // fallback in AddmmQuantManaged, which is what made TP prefill
                // ~100x slower than single-GPU. Each rank only holds a 1/tp slice,
                // so the sharded experts fit comfortably; the OOM catch below still
                // degrades gracefully to the host path if a GPU really is too small.
                for (int r = 0; r < shards.Length; r++)
                {
                    var qw = shards[r];
                    if (!qw.HasHostData || !CudaQuantizedOps.SupportsQuantizedType(qw.GgmlType)
                        // A routed expert on a --n-cpu-moe layer stays in system
                        // RAM; uploading its shard would spend exactly the VRAM
                        // the flag exists to save.
                        || !ShouldPreloadCudaQuantWeightToDevice(kv.Key))
                    {
                        if (kv.Key.Contains("_exps."))
                            skippedExpertShards++;
                        continue;
                    }

                    var alloc = (CudaAllocator)_tpGroup.GetAllocator(r);
                    IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                    try
                    {
                        CudaQuantizedOps.PreloadQuantizedWeight(
                            alloc, cacheKey, qw.Data, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes);
                    }
                    catch (Exception ex) when (ex.Message.Contains("out of memory"))
                    {
                        // With experts now preloaded this can fire thousands of
                        // times on an undersized GPU, so report the first per rank
                        // and tally the rest.
                        if (oomShardsPerRank[r]++ == 0)
                        {
                            Console.WriteLine($"  Skipping TP device preload for {kv.Key} rank={r} ({qw.RawBytes / 1024 / 1024} MB) — GPU {r} out of memory, keeping host copy for CPU fallback.");
                        }
                        oomBytesPerRank[r] += qw.RawBytes;
                        continue;
                    }
                    preloadedBytes += qw.RawBytes;
                    preloadedCount++;
                    if (!retain)
                        qw.ReleaseHostData();
                }
            }

            // Also preload any remaining non-sharded quantized weights (e.g. embedding).
            if (_allocator is CudaAllocator cudaAllocator)
            {
                long remainingTotalBytes = 0;
                int remainingCount = 0;
                foreach (var kv in _quantWeights)
                {
                    remainingTotalBytes += kv.Value.RawBytes;
                    remainingCount++;
                }
                if (remainingCount > 0)
                    Console.WriteLine($"  TP non-sharded quantized weights remaining: {remainingCount} tensors, {remainingTotalBytes / 1024 / 1024} MB");

                foreach (var kv in _quantWeights)
                {
                    var qw = kv.Value;
                    if (!qw.HasHostData || !CudaQuantizedOps.SupportsQuantizedType(qw.GgmlType))
                        continue;

                    IntPtr cacheKey = qw.EnsureDeviceCacheKey();
                    try
                    {
                        CudaQuantizedOps.PreloadQuantizedWeight(
                            cudaAllocator, cacheKey, qw.Data, qw.GgmlType, qw.Ne0, qw.Ne1, qw.RawBytes);
                    }
                    catch (Exception ex) when (ex.Message.Contains("out of memory"))
                    {
                        // GPU is full — keep the host copy so the CPU fallback
                        // path (EmbeddingManagedQuantized / AddmmQuantManaged)
                        // can serve this weight from host memory.
                        Console.WriteLine($"  Skipping device preload for {kv.Key} ({qw.RawBytes / 1024 / 1024} MB) — GPU out of memory, keeping host copy for CPU fallback.");
                        continue;
                    }
                    preloadedBytes += qw.RawBytes;
                    preloadedCount++;
                    if (kernelsAvailable && !ShouldRetainCudaHostQuantWeight(kv.Key))
                        qw.ReleaseHostData();
                }
            }

            _cudaQuantWeightsPrepared = true;

            // Only dispose the GGUF file when no external host views remain
            // (column-parallel shards may still reference mmap'd data) and
            // no TP shards were kept on host (expert CPU fallback).
            bool anyHostViewsRemain = false;
            foreach (var kv in _tpQuantWeights)
            {
                foreach (var qw in kv.Value)
                {
                    if (qw.HasHostData)
                    {
                        anyHostViewsRemain = true;
                        break;
                    }
                }
                if (anyHostViewsRemain) break;
            }
            if (!anyHostViewsRemain)
            {
                foreach (QuantizedWeight qw in _quantWeights.Values)
                {
                    if (qw.HasHostData)
                    {
                        anyHostViewsRemain = true;
                        break;
                    }
                }
            }
            if (!anyHostViewsRemain)
                _gguf?.Dispose();

            if (preloadedCount > 0)
                Console.WriteLine($"  TP CUDA resident quantized weights: {preloadedBytes / 1024 / 1024} MB across {preloadedCount} shards (host copies released)");

            for (int r = 0; r < oomShardsPerRank.Length; r++)
            {
                if (oomShardsPerRank[r] > 0)
                {
                    Console.WriteLine($"  TP GPU {r}: {oomShardsPerRank[r]} shards ({oomBytesPerRank[r] / 1024 / 1024} MB) did not fit in VRAM and stay on the host (CPU dequant fallback — expect much slower decode).");
                }
            }
            if (skippedExpertShards > 0)
            {
                Console.WriteLine($"  TP: {skippedExpertShards} expert shards have no CUDA quantized kernel for their type and stay on the host.");
            }

            for (int r = 0; r < TpDegree; r++)
            {
                if (_tpGroup.GetAllocator(r) is CudaAllocator rankAlloc)
                    rankAlloc.LogVram($"after TP quant weight preload (rank {r})");
            }
        }

        #endregion

    }
}
