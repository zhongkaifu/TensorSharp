// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.Graph;

namespace TensorSharp.MLX
{
    public sealed partial class MlxGraphExecutor
    {
        internal bool DeviceTopKAndMask { get; set; } = Environment.GetEnvironmentVariable("TS_MLX_DEVICE_TOPK") != "0";
        internal long DeviceTopKOps { get; private set; }
        internal long DeviceTopKMaskOps { get; private set; }

        /// <summary>Select the largest scores, keeping the lower logical column first on ties.</summary>
        private Value? WideTopK(Tensor x, int k, RunState run)
        {
            long cols = x.Sizes[^1], count = x.ElementCount();
            if (!DeviceTopKAndMask || DirectProducts || !IsContiguousMlx(x, DType.Float32)
                || count < 1 || count > int.MaxValue || k < 2 || k > cols || cols > MlxNative.TopKSortElements)
                return null;

            int rows = (int)(count / cols);
            MlxNative.MlxArray values = default, ids = default;
            try
            {
                values = ContiguousMlxRows(x, rows, (int)cols);
                ids = MlxNative.GraphTopK(values, rows, (int)cols, k);
                var result = run.Keep(new Tensor(Allocator, DType.Int32, Sizes(stackalloc long[] { k, rows })));
                ((MlxStorage)result.Storage).ReplaceDeviceArray(ids);
                ids = default;
                DeviceTopKOps++;
                return new Value { Tensor = result };
            }
            finally
            {
                MlxNative.FreeArray(values);
                MlxNative.FreeArray(ids);
            }
        }

        protected override Tensor TopKMask(Tensor mask, Value picks, Tensor score, Value blocks, Value extra, RunState run)
        {
            Tensor selected = picks.Tensor, blockCells = blocks.Tensor, extraCells = extra.Tensor;
            if (!DeviceTopKAndMask || DirectProducts
                || !(IsContiguousMlx(mask, DType.Float32) || IsContiguousMlx(mask, DType.Float16))
                || !IsContiguousMlx(selected, DType.Int32) || picks.Ints != null
                || (score != null && !IsContiguousMlx(score, DType.Float32))
                || (blockCells != null && !IsContiguousMlx(blockCells, DType.Int32)) || blocks.Ints != null
                || (extraCells != null && !IsContiguousMlx(extraCells, DType.Int32)) || extra.Ints != null)
                return base.TopKMask(mask, picks, score, blocks, extra, run);

            long width = Ne(mask)[0], top = Ne(selected)[0];
            long rows = selected.ElementCount() / Math.Max(1, top), maskRows = mask.ElementCount() / Math.Max(1, width);
            long scoreCols = score == null ? 0 : Ne(score)[0];
            long cells = blockCells == null ? 0 : Ne(blockCells)[0];
            long blockCount = blockCells == null ? 0 : Ne(blockCells)[1];
            long extraCount = extraCells == null ? 0 : Ne(extraCells)[0];
            if (width < 1 || maskRows < 1 || top < 1 || rows < 1 || (width < 4096 && top <= MaxDeviceRoutePicks)
                || mask.ElementCount() > int.MaxValue || selected.ElementCount() > int.MaxValue
                || width > int.MaxValue / rows
                || (score != null && (scoreCols < 1 || score.ElementCount() > int.MaxValue || score.ElementCount() != rows * scoreCols))
                || (blockCells != null && (cells < 1 || blockCount < 1 || blockCells.ElementCount() > int.MaxValue
                    || blockCells.ElementCount() != cells * blockCount))
                || (extraCells != null && (extraCount < 1 || extraCells.ElementCount() > int.MaxValue
                    || extraCells.ElementCount() != rows * extraCount)))
                return base.TopKMask(mask, picks, score, blocks, extra, run);

            MlxNative.MlxArray maskValues = default, widened = default, pickValues = default, scoreValues = default,
                blockValues = default, extraValues = default, masked = default;
            try
            {
                maskValues = ContiguousMlxRows(mask, (int)maskRows, (int)width);
                if (mask.ElementType == DType.Float16) widened = MlxNative.Astype(maskValues, DType.Float32);
                pickValues = ContiguousMlxRows(selected, (int)rows, (int)top);
                if (score != null) scoreValues = ContiguousMlxRows(score, (int)rows, (int)scoreCols);
                if (blockCells != null) blockValues = ContiguousMlxRows(blockCells, (int)blockCount, (int)cells);
                if (extraCells != null) extraValues = ContiguousMlxRows(extraCells, (int)rows, (int)extraCount);
                masked = MlxNative.GraphTopKMask(widened.IsValid ? widened : maskValues, pickValues, scoreValues,
                    blockValues, extraValues, (int)rows, (int)width);
                Tensor result = Wrap(masked, [rows, width]);
                DeviceTopKMaskOps++;
                return result;
            }
            finally
            {
                foreach (var array in new[] { maskValues, widened, pickValues, scoreValues, blockValues, extraValues, masked })
                    MlxNative.FreeArray(array);
            }
        }

        private static bool IsContiguousMlx(Tensor tensor, DType type)
            => tensor?.Storage is MlxStorage && tensor.ElementType == type && tensor.IsContiguous();

        private static MlxNative.MlxArray ContiguousMlxRows(Tensor tensor, int rows, int cols)
            => ((MlxStorage)tensor.Storage).CreateArrayView([rows, cols], [cols, 1L], tensor.StorageOffset);
    }

    internal static partial class MlxNative
    {
        // Large sorts keep two full-size value and two index temporaries. Bound each sort across independent rows.
        internal const int TopKSortElements = 8 * 1024 * 1024;
        private const int TopKThreads = 256;
        private const int TopKMaskTile = 16384;

        // Ascending signed keys encode descending Single.CompareTo order. Canonicalize zero and NaNs without
        // floating-point instructions, preserving subnormals and keeping NaNs distinct from the sort's padding.
        private const string TopKKeysSource = @"
const uint row = thread_position_in_grid.y;
const uint col = thread_position_in_grid.x;
const uint cols = scores_shape[1];
if (col >= cols) return;
const uint at = row * cols + col;
uint bits = as_type<uint>(scores[at]);
const uint magnitude = bits & 0x7fffffffu;
if (magnitude == 0) bits = 0;
const uint ascending = (bits & 0x80000000u) == 0 ? bits ^ 0x80000000u : ~bits;
keys[at] = magnitude > 0x7f800000u ? 0x7f800001 : as_type<int>(~ascending ^ 0x80000000u);
";

        // Each group owns a tile of one output row. The bitset unions duplicate cells before copying the mask,
        // so a repeated pick or an extra cell overlapping a block never races another output write.
        private const string TopKMaskSource = @"
threadgroup atomic_uint keep[TileCols / 32];
const uint lane = thread_position_in_threadgroup.x;
const uint groupSize = Threads;
const uint row = threadgroup_position_in_grid.y;
const uint begin = threadgroup_position_in_grid.x * TileCols;
const uint width = mask_shape[1];
const uint size = min(uint(TileCols), width - begin);
const uint words = (size + 31) / 32;
for (uint word = lane; word < words; word += groupSize)
    atomic_store_explicit(keep + word, 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint top = picks_shape[1];
for (uint route = lane; route < top; route += groupSize) {
    const uint pick = uint(picks[row * top + route]);
    if (HasScore && (pick >= uint(scores_shape[1])
        || as_type<uint>(scores[row * uint(scores_shape[1]) + pick]) == 0xff800000u)) continue;
    if (HasBlocks && pick >= uint(blocks_shape[0])) continue;
    const uint cells = HasBlocks ? uint(blocks_shape[1]) : 1u;
    for (uint i = 0; i < cells; ++i) {
        const uint cell = (HasBlocks ? uint(blocks[pick * cells + i]) : pick) - begin;
        if (cell < size) atomic_fetch_or_explicit(keep + cell / 32, 1u << (cell % 32), memory_order_relaxed);
    }
}
if (HasExtra) {
    const uint extras = extra_shape[1];
    for (uint i = lane; i < extras; i += groupSize) {
        const uint cell = uint(extra[row * extras + i]) - begin;
        if (cell < size) atomic_fetch_or_explicit(keep + cell / 32, 1u << (cell % 32), memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint maskRow = row % uint(mask_shape[0]);
for (uint cell = lane; cell < size; cell += groupSize) {
    const uint bits = atomic_load_explicit(keep + cell / 32, memory_order_relaxed);
    const bool selected = (bits & (1u << (cell % 32))) != 0;
    const uint value = selected ? as_type<uint>(mask[maskRow * width + begin + cell]) : 0xff800000u;
    output[row * width + begin + cell] = as_type<float>(value);
}
";

        private static MlxFastMetalKernel topKKeysKernel, topKMaskKernel;

        internal static MlxArray GraphTopK(MlxArray values, int rows, int cols, int k)
        {
            int batch = TopKSortElements / cols;
            if (rows <= batch) return SortTopKRows(values, rows, cols, k);

            var chunks = new MlxArray[(rows - 1) / batch + 1];
            try
            {
                for (int i = 0; i < chunks.Length; i++)
                {
                    int row = i * batch;
                    int count = Math.Min(rows - row, batch);
                    MlxArray valuesBatch = Slice(values, [row, 0], [row + count, cols], [1, 1]);
                    try
                    {
                        chunks[i] = SortTopKRows(valuesBatch, count, cols, k);
                    }
                    finally { FreeArray(valuesBatch); }
                }
                return ConcatenateAxis(chunks, axis: 0);
            }
            finally
            {
                foreach (MlxArray chunk in chunks) FreeArray(chunk);
            }
        }

        private static MlxArray SortTopKRows(MlxArray values, int rows, int cols, int k)
        {
            MlxFastMetalKernel kernel = GraphKernel(ref topKKeysKernel, "tensorsharp_graph_topk_keys",
                ["scores"], ["keys"], TopKKeysSource);
            MlxArray keys = default, sorted = default, prefix = default;
            try
            {
                keys = RunGraphKernel(kernel, [values], [([rows, cols], "order keys")], [], cols, rows, TopKThreads,
                    "TopK order keys", DType.Int32)[0];
                // MLX's stable argsort keeps equal keys in ascending column order.
                sorted = ArgSortAxis(keys, axis: 1);
                if (k == cols) return Astype(sorted, DType.Int32);
                prefix = Slice(sorted, [0, 0], [rows, k], [1, 1]);
                return Astype(prefix, DType.Int32);
            }
            finally
            {
                FreeArray(keys);
                FreeArray(sorted);
                FreeArray(prefix);
            }
        }

        internal static MlxArray GraphTopKMask(MlxArray mask, MlxArray picks, MlxArray score, MlxArray blocks, MlxArray extra,
            int rows, int width)
        {
            MlxFastMetalKernel kernel = GraphKernel(ref topKMaskKernel, "tensorsharp_graph_topk_mask",
                ["mask", "picks", "scores", "blocks", "extra"], ["output"], TopKMaskSource);
            int tiles = (width - 1) / TopKMaskTile + 1;
            return RunGraphKernel(kernel,
                [mask, picks, score.IsValid ? score : picks, blocks.IsValid ? blocks : picks, extra.IsValid ? extra : picks],
                [([rows, width], "selection mask")],
                [("TileCols", TopKMaskTile), ("Threads", TopKThreads), ("HasScore", score.IsValid ? 1 : 0),
                    ("HasBlocks", blocks.IsValid ? 1 : 0), ("HasExtra", extra.IsValid ? 1 : 0)],
                tiles * TopKThreads, rows, TopKThreads, "TopK selection mask")[0];
        }
    }
}
