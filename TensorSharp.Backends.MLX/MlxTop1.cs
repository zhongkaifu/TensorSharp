// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.Graph;

namespace TensorSharp.MLX
{
    public sealed partial class MlxGraphExecutor
    {
        protected override Value TopK(Tensor x, int k, bool greedyHead, RunState run)
        {
            long cols = x.Sizes[^1], count = x.ElementCount();
            if (!Capabilities.GreedyIdOutputs || k != 1 || x.Storage is not MlxStorage
                || x.ElementType != DType.Float32 || !x.IsContiguous() || cols <= 0 || count <= 0
                || count > int.MaxValue || (!greedyHead && cols < 4096))
                return base.TopK(x, k, greedyHead, run);

            int rows = (int)(count / cols);
            MlxNative.MlxArray logits = View(x);
            try
            {
                var ids = run.Keep(new Tensor(Allocator, DType.Int32, Sizes(stackalloc long[] { 1, rows })));
                ((MlxStorage)ids.Storage).ReplaceDeviceArray(MlxNative.GraphTop1(logits, rows, (int)cols, greedyHead));
                return new Value { Tensor = ids };
            }
            finally
            {
                MlxNative.FreeArray(logits);
            }
        }
    }

    internal static partial class MlxNative
    {
        private const int Top1Threads = 256;
        private const int Top1TileColumns = 4096;

        // Order non-NaN floats by their bits, treating signed zeros as equal. A leading NaN wins in the
        // sampler's strict-greater-than argmax. Ordinary TopK instead places all NaNs below numbers.
        private const string Top1TileSource = @"
threadgroup uint keys[Threads / 32];
threadgroup uint indices[Threads / 32];
const uint tid = thread_position_in_threadgroup.x;
const uint tile = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint start = tile * TileColumns;
const uint end = min(start + TileColumns, uint(Cols));
uint best_key = 0;
uint best_index = 0xffffffffu;
for (uint col = start + tid; col < end; col += Threads) {
    uint bits = as_type<uint>(logits[row * Cols + col]);
    const uint magnitude = bits & 0x7fffffffu;
    if (magnitude == 0) bits = 0;
    uint key = (bits & 0x80000000u) == 0 ? bits ^ 0x80000000u : ~bits;
    if (magnitude > 0x7f800000u) key = GreedyHead && col == 0 ? 0xffffffffu : 0;
    if (key > best_key || (key == best_key && col < best_index)) {
        best_key = key;
        best_index = col;
    }
}
const uint simd_key = simd_max(best_key);
const uint simd_index = simd_min(best_key == simd_key ? best_index : 0xffffffffu);
if (thread_index_in_simdgroup == 0) {
    keys[simdgroup_index_in_threadgroup] = simd_key;
    indices[simdgroup_index_in_threadgroup] = simd_index;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    best_key = keys[0];
    best_index = indices[0];
    for (uint s = 1; s < Threads / 32; s++) {
        if (keys[s] > best_key || (keys[s] == best_key && indices[s] < best_index)) {
            best_key = keys[s];
            best_index = indices[s];
        }
    }
    if (Tiles == 1) {
        result[row] = int(best_index);
    } else {
        const uint offset = 2 * (row * Tiles + tile);
        result[offset] = as_type<int>(best_key);
        result[offset + 1] = int(best_index);
    }
}
";

        private const string Top1MergeSource = @"
const uint row = thread_position_in_grid.x;
if (row >= Rows) return;
const uint offset = row * Tiles * 2;
uint best_key = 0;
uint best_index = 0xffffffffu;
for (uint tile = 0; tile < Tiles; tile++) {
    const uint key = as_type<uint>(pairs[offset + 2 * tile]);
    const uint index = uint(pairs[offset + 2 * tile + 1]);
    if (key > best_key || (key == best_key && index < best_index)) {
        best_key = key;
        best_index = index;
    }
}
ids[row] = int(best_index);
";

        private static MlxFastMetalKernel top1TileKernel, top1MergeKernel;

        internal static MlxArray GraphTop1(MlxArray logits, int rows, int cols, bool greedyHead)
        {
            int tiles = (cols - 1) / Top1TileColumns + 1;
            int[] idsShape = rows == 1 ? new[] { 1 } : new[] { rows, 1 };
            MlxFastMetalKernel tileKernel = GraphKernel(ref top1TileKernel, "tensorsharp_graph_top1_tile",
                new[] { "logits" }, new[] { "result" }, Top1TileSource);
            MlxArray partial = RunGraphKernel(tileKernel, new[] { logits },
                new[] { (tiles == 1 ? idsShape : new[] { rows, tiles, 2 }, "tile winners") },
                new[] { ("Cols", cols), ("Tiles", tiles), ("Threads", Top1Threads),
                    ("TileColumns", Top1TileColumns), ("GreedyHead", greedyHead ? 1 : 0) },
                tiles * Top1Threads, rows, Top1Threads, "top-1 tile reduction", DType.Int32)[0];
            if (tiles == 1) return partial;
            try
            {
                MlxFastMetalKernel mergeKernel = GraphKernel(ref top1MergeKernel, "tensorsharp_graph_top1_merge",
                    new[] { "pairs" }, new[] { "ids" }, Top1MergeSource);
                return RunGraphKernel(mergeKernel, new[] { partial }, new[] { (idsShape, "winning IDs") },
                    new[] { ("Rows", rows), ("Tiles", tiles) }, rows, 1, 32, "top-1 tile merge", DType.Int32)[0];
            }
            finally
            {
                FreeArray(partial);
            }
        }
    }
}
