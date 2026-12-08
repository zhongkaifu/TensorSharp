// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.MLX;

public sealed partial class MlxGraphExecutor
{
    internal long SparseQsaPrefillRegions { get; private set; }
    internal long SparseQsaDecodeRegions { get; private set; }

    /// <summary>Execute the canonical sparse region without materializing its full-width attention mask.</summary>
    private bool TrySparseQsaAttention(Tensor[] inputs, long[] ip, float[] fp, Tensor[] results)
    {
        if (DirectProducts || !DeviceTopKAndMask || inputs.Length != 6 || ip is not { Length: >= 10 }
            || fp is not { Length: >= 2 } || results.Length != 1
            || !float.IsFinite(fp[0]) || !float.IsFinite(fp[1]) || fp[0] <= 0 || fp[1] <= 0)
            return false;

        Tensor indexQueries = inputs[0], indexCache = inputs[1], queries = inputs[2], positions = inputs[5];
        if (!IsContiguousMlx(indexQueries, DType.Float32) || !IsContiguousMlx(indexCache, DType.Float16)
            || !IsContiguousMlx(queries, DType.Float32) || !IsContiguousMlx(positions, DType.Int32)
            || !IsContiguousMlx(inputs[3], DType.Float16) || !IsContiguousMlx(inputs[4], DType.Float16)
            || inputs[3].DimensionCount is < 2 or > 3 || inputs[4].DimensionCount is < 2 or > 3)
            return false;

        int ratio = (int)ip[0], picks = (int)ip[1], window = (int)ip[2], indexDim = (int)ip[3], indexHeads = (int)ip[4];
        int heads = (int)ip[5], kvHeads = (int)ip[6], dim = (int)ip[7];
        long rowCount = positions.ElementCount();
        bool decode = rowCount == 1 && (ip[9] & 4) != 0;
        if ((!decode && (rowCount <= 1 || (ip[9] & 1) == 0)) || rowCount > ushort.MaxValue
            || ratio is < 2 or > 16 || picks is < 1 or > 2048 || window <= (long)ratio * picks
            || indexDim is < 1 or > 256 || indexHeads is < 1 or > 32 || heads < 1 || kvHeads < 1 || heads % kvHeads != 0
            || heads / kvHeads > 8 || dim is < 32 or > 256 || dim % 32 != 0
            || queries.ElementCount() != rowCount * heads * dim || indexQueries.ElementCount() != rowCount * indexHeads * indexDim
            || indexCache.DimensionCount != 2 || indexCache.Sizes[1] != 2L * indexDim || indexCache.Sizes[0] < window)
            return false;
        if (ip[8] > 0 && Math.Min(window, (picks + 1) * ratio - 1) > ip[8]) return false;

        using Tensor keys = inputs[3].DimensionCount == 2 ? inputs[3].View(1, inputs[3].Sizes[0], inputs[3].Sizes[1]) : inputs[3].CopyRef();
        using Tensor values = inputs[4].DimensionCount == 2 ? inputs[4].View(1, inputs[4].Sizes[0], inputs[4].Sizes[1]) : inputs[4].CopyRef();
        if (keys.Sizes[0] != kvHeads || values.Sizes[0] != kvHeads || keys.Sizes[1] != values.Sizes[1]
            || keys.Sizes[1] < window || keys.Sizes[1] > int.MaxValue || keys.Sizes[2] != dim || values.Sizes[2] != dim)
            return false;

        int rows = (int)rowCount, pools = (window - 1) / ratio + 1;
        const int indexerTileElements = (64 << 20) / sizeof(float);
        if ((long)pools * indexHeads > indexerTileElements || pools > MlxNative.TopKSortElements
            || (long)pools * rows > int.MaxValue)
            return false;
        int completePools = (int)Math.Min(pools, indexCache.Sizes[0] / ratio);
        MlxNative.MlxArray iq = default, pooled = default, padding = default, complete = default,
            q = default, qHalf = default, k = default, v = default, pos = default, selected = default, result = default;
        try
        {
            iq = View(indexQueries);
            q = ((MlxStorage)queries.Storage).CreateArrayView([rows, heads, dim], [(long)heads * dim, dim, 1L], queries.StorageOffset);
            qHalf = MlxNative.Astype(q, DType.Float16);
            k = View(keys);
            v = View(values);
            pos = ((MlxStorage)positions.Storage).CreateArrayView([rows], [1L], positions.StorageOffset);
            // A block's pooled key occupies the second half of the last member's row.
            long poolOffset = indexCache.StorageOffset + (2L * ratio - 1) * indexDim;
            complete = ((MlxStorage)indexCache.Storage).CreateArrayView([completePools, indexDim], [2L * ratio * indexDim, 1L], poolOffset);
            if (completePools < pools)
            {
                padding = MlxNative.Full([pools - completePools, indexDim], 0f, DType.Float16);
                pooled = MlxNative.ConcatenateAxis(complete, padding, 0);
            }
            else
            {
                pooled = MlxNative.Retain(complete);
            }

            selected = MlxNative.QsaSelectBlocks(iq, pooled, pos, rows, pools, picks, ratio,
                window, indexDim, indexHeads, indexerTileElements / (pools * indexHeads), fp[1]);
            result = decode
                ? MlxNative.QsaAttendDecode(qHalf, k, v, selected, pos, heads, kvHeads, dim, ratio, picks, window, fp[0])
                : MlxNative.QsaAttendPrefill(qHalf, k, v, selected, pos, rows, heads, kvHeads, dim, ratio, picks, window, fp[0]);
            results[0] = Wrap(result, [rows, heads, dim]);
            if (decode) SparseQsaDecodeRegions++;
            else SparseQsaPrefillRegions++;
            return true;
        }
        finally
        {
            foreach (var array in new[] { iq, pooled, padding, complete, q, qHalf, k, v, pos, selected, result }) MlxNative.FreeArray(array);
        }
    }
}

internal static partial class MlxNative
{
    private static MlxFastMetalKernel qsaVisibilityKernel, qsaFilterBlocksKernel, qsaAttendPrefillKernel, qsaGatherDecodeKernel;
    private const int QsaThreads = 128;

    private const string QsaVisibilitySource = @"
const uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
const uint pools = pool_count;
if (col >= pools) return;
const uint end = uint(clamp(positions[row], -1, window - 1) + 1);
mask[ulong(row) * pools + col] = col < end / Ratio ? 0.0f : -INFINITY;
";

    private const string QsaFilterBlocksSource = @"
const uint pick = thread_position_in_grid.x, row = thread_position_in_grid.y;
if (pick >= Picks) return;
const ulong out_at = ulong(row) * Picks + pick;
const uint block = uint(selected[out_at]);
const uint pools = scores_shape[1];
const uint end = uint(clamp(positions[row], -1, window - 1) + 1);
// An invisible +INFINITY index score can turn into NaN in the additive mask. The
// dense attention's causal mask still excludes it. Never permit the compact path
// to read such a block even if there were too few visible blocks for TopK.
const bool valid = block < end / Ratio && block < pools
    && as_type<uint>(scores[ulong(row) * pools + block]) != 0xff800000u;
blocks[out_at] = valid ? int(block) : int(pools);
";

    private const string QsaGatherDecodeSource = @"
const uint col = thread_position_in_grid.x, head = thread_position_in_grid.y;
if (col >= Slots * D) return;
const uint end = uint(clamp(positions[0], -1, window - 1) + 1);
const uint visible = end / Ratio, keep = min(uint(Picks), visible);
const uint rank = col / D, d = col % D, prefix = keep * Ratio;
const uint block = rank < prefix ? uint(blocks[rank / Ratio]) : visible;
const bool valid = rank < prefix + end % Ratio && (rank >= prefix || block < visible);
// One zero-valued dummy cell keeps empty rows at zero even if the SDPA kernel
// would otherwise divide zero by zero for an all-masked row.
if (head == 0 && d == 0) selected_mask[rank] = valid || (end == 0 && rank == 0) ? half(0) : half(-INFINITY);
const ulong dst = ulong(head) * Slots * D + col;
if (valid) {
    const uint cell = rank < prefix ? block * Ratio + rank % Ratio : visible * Ratio + rank - prefix;
    const ulong src = (ulong(head) * keys_shape[1] + cell) * D + d;
    selected_keys[dst] = keys[src];
    selected_values[dst] = values[src];
} else {
    selected_keys[dst] = half(0);
    selected_values[dst] = half(0);
}
";

    // A group owns one probability row per query head of a KV head. The four simdgroups score
    // disjoint cells and accumulate disjoint output columns. As in tsm_qsa_attn, K and V share
    // a tile buffer, and an online F32 softmax bounds the half inputs to the P * V multiply.
    private const string QsaAttendPrefillSource = @"
constexpr uint Cells = 32, HeadTile = 8, Threads = 128;
threadgroup half q_tile[HeadTile * D], kv_tile[Cells * D], probability[HeadTile * Cells];
threadgroup float scores[HeadTile * Cells], diagonal[64], sums[HeadTile];
threadgroup atomic_uint rescale;
threadgroup uint cell_ids[Cells];
const uint tid = thread_index_in_threadgroup, simd = simdgroup_index_in_threadgroup;
const uint row = threadgroup_position_in_grid.x, kv_head = threadgroup_position_in_grid.y;
const int window_size = window;
const uint end = uint(clamp(positions[row], -1, window_size - 1) + 1);
const uint visible = end / Ratio, prefix = min(uint(Picks), visible) * Ratio;
const uint count = prefix + end % Ratio;
const uint head = tid / 8, cell_lane = (tid % 8) * 4;
const float scale = as_type<float>(ScaleBits);
const ulong base_out = (ulong(row) * Heads + kv_head * Group) * D;
const ulong cache_base = ulong(kv_head) * keys_shape[1] * D;
for (uint i = tid; i < HeadTile * D; i += Threads)
    q_tile[i] = i / D < Group ? query[base_out + i] : half(0);
if (tid < 64) diagonal[tid] = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_float8x8 acc[D / 32];
for (uint i = 0; i < D / 32; ++i)
    acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float running_max = -INFINITY, running_sum = 0.0f;

for (uint start = 0; start < count; start += Cells) {
    if (tid < Cells) {
        const uint rank = start + tid;
        uint cell = uint(window_size);
        if (rank < prefix) {
            const uint block = uint(blocks[ulong(row) * Picks + rank / Ratio]);
            if (block < visible) cell = block * Ratio + rank % Ratio;
        } else if (rank < count) {
            cell = visible * Ratio + rank - prefix;
        }
        cell_ids[tid] = cell;
    }
    if (tid == 0) atomic_store_explicit(&rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < Cells * D; i += Threads) {
        const uint cell = cell_ids[i / D];
        kv_tile[i] = cell < uint(window_size) ? keys[cache_base + ulong(cell) * D + i % D] : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 dots = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint d = 0; d < D; d += 8) {
        simdgroup_half8x8 q_mat, k_mat;
        simdgroup_load(q_mat, q_tile + d, D);
        simdgroup_load(k_mat, kv_tile + simd * 8 * D + d, D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(dots, q_mat, k_mat, dots);
    }
    simdgroup_store(dots, scores + simd * 8, Cells);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (head < HeadTile) {
        float logits[4], tile_max = -INFINITY;
        for (uint j = 0; j < 4; j++) {
            const uint col = cell_lane + j;
            logits[j] = head < Group && cell_ids[col] < uint(window_size) ? scores[head * Cells + col] * scale : -INFINITY;
            tile_max = max(tile_max, logits[j]);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 4));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        const bool move = tile_max > running_max + 8.0f;
        const float next_max = move ? tile_max : running_max;
        const float alpha = move ? exp(running_max - next_max) : 1.0f;
        float tile_sum = 0.0f;
        for (uint j = 0; j < 4; j++) {
            const float p = next_max == -INFINITY ? 0.0f : exp(logits[j] - next_max);
            probability[head * Cells + cell_lane + j] = half(p);
            tile_sum += p;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 4);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        running_sum = running_sum * alpha + tile_sum;
        running_max = next_max;
        if (cell_lane == 0) {
            diagonal[head * 9] = alpha;
            if (move) atomic_store_explicit(&rescale, 1u, memory_order_relaxed);
        }
    }

    // The score and probability matrices no longer read K, so the same tile can hold V.
    for (uint i = tid; i < Cells * D; i += Threads) {
        const uint cell = cell_ids[i / D];
        kv_tile[i] = cell < uint(window_size) ? values[cache_base + ulong(cell) * D + i % D] : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 alpha_mat;
    simdgroup_load(alpha_mat, diagonal, 8);
    simdgroup_half8x8 p[4];
    for (uint j = 0; j < 4; ++j) simdgroup_load(p[j], probability + j * 8, Cells);
    const bool scale_acc = atomic_load_explicit(&rescale, memory_order_relaxed) != 0;
    for (uint j = 0; j < D / 32; ++j) {
        const uint out_col = simd * (D / 4) + j * 8;
        simdgroup_float8x8 accum = acc[j];
        if (scale_acc) simdgroup_multiply(accum, alpha_mat, acc[j]);
        for (uint v_row = 0; v_row < 4; ++v_row) {
            simdgroup_half8x8 v_mat;
            simdgroup_load(v_mat, kv_tile + v_row * 8 * D + out_col, D);
            simdgroup_multiply_accumulate(accum, p[v_row], v_mat, accum);
        }
        acc[j] = accum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (head < HeadTile && cell_lane == 0) sums[head] = running_sum;
threadgroup float* final_values = (threadgroup float*)kv_tile;
for (uint j = 0; j < D / 32; ++j)
    simdgroup_store(acc[j], final_values + simd * (D / 4) + j * 8, D);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < Group * D; i += Threads) {
    const float normalizer = sums[i / D];
    // Masked MLX SDPA produces the output in the same half dtype as Q/K/V.
    output[base_out + i] = normalizer > 0.0f ? float(half(final_values[i] / normalizer)) : 0.0f;
}
";

    internal static MlxArray QsaSelectBlocks(MlxArray queries, MlxArray pooled, MlxArray positions, int rows, int pools,
        int picks, int ratio, int window, int dim, int heads, int tileRows, float weight)
    {
        MlxArray poolCount = default, windowSize = default, weights = default, visibility = default, scores = default,
            selected = default, visibleBlocks = default, order = default;
        try
        {
            // Context lengths change throughout prefill. Keep the window out of the Metal specialization key.
            poolCount = NewScalar(pools);
            windowSize = NewScalar(window);
            MlxFastMetalKernel kernel = GraphKernel(ref qsaVisibilityKernel, "tensorsharp_qsa_visibility",
                ["positions", "pool_count", "window"], ["mask"], QsaVisibilitySource);
            visibility = RunGraphKernel(kernel, [positions, poolCount, windowSize], [([rows, pools], "visibility")],
                [("Ratio", ratio)], (pools + QsaThreads - 1) / QsaThreads * QsaThreads, rows, QsaThreads, "QSA visibility")[0];
            weights = Full([rows, heads], weight, DType.Float32);
            scores = LightningIndexerScores(queries, pooled, weights, visibility, dim, heads, rows, pools, tileRows);
            // The positive weight and rejected nonpositive/NaN dots make every visible
            // score nonnegative. Thus TopK keeps min(picks, visible) real blocks before
            // any causal padding. The filter still treats invalid picks as absent.
            selected = GraphTopK(scores, rows, pools, picks);
            MlxFastMetalKernel filter = GraphKernel(ref qsaFilterBlocksKernel, "tensorsharp_qsa_blocks",
                ["selected", "scores", "positions", "window"], ["blocks"], QsaFilterBlocksSource);
            visibleBlocks = RunGraphKernel(filter, [selected, scores, positions, windowSize], [([rows, picks], "visible blocks")],
                [("Picks", picks), ("Ratio", ratio)],
                (picks + QsaThreads - 1) / QsaThreads * QsaThreads, rows, QsaThreads, "QSA visible blocks", DType.Int32)[0];
            order = ArgSortAxis(visibleBlocks, axis: 1);
            return TakeAlongAxis(visibleBlocks, order, axis: 1);
        }
        finally
        {
            foreach (var array in new[] { poolCount, windowSize, weights, visibility, scores, selected, visibleBlocks, order }) FreeArray(array);
        }
    }

    internal static MlxArray QsaAttendPrefill(MlxArray q, MlxArray k, MlxArray v, MlxArray selected, MlxArray pos,
        int rows, int heads, int kvHeads, int dim, int ratio, int picks, int window, float scale)
    {
        MlxFastMetalKernel kernel;
        lock (fastKernelSync)
        {
            if (!qsaAttendPrefillKernel.IsValid)
                qsaAttendPrefillKernel = CreateFastMetalKernel("tensorsharp_qsa_sparse_prefill",
                    ["query", "keys", "values", "blocks", "positions", "window"], ["output"], QsaAttendPrefillSource, SimdgroupMatrixHeader);
            kernel = qsaAttendPrefillKernel;
        }
        if (!kernel.IsValid) throw new NotSupportedException("Unable to initialize MLX sparse QSA attention.");
        MlxArray windowSize = NewScalar(window);
        try
        {
            return RunGraphKernel(kernel, [q, k, v, selected, pos, windowSize], [([rows, heads, dim], "attention")],
                [("D", dim), ("Heads", heads), ("Group", heads / kvHeads), ("Ratio", ratio), ("Picks", picks),
                 ("ScaleBits", BitConverter.SingleToInt32Bits(scale))], rows * QsaThreads, kvHeads, QsaThreads, "QSA sparse prefill")[0];
        }
        finally { FreeArray(windowSize); }
    }

    internal static MlxArray QsaAttendDecode(MlxArray q, MlxArray k, MlxArray v, MlxArray selected, MlxArray pos,
        int heads, int kvHeads, int dim, int ratio, int picks, int window, float scale)
    {
        int slots = (picks + 1) * ratio - 1;
        MlxArray[] gathered = null;
        MlxArray windowSize = default, qView = default, attended = default;
        try
        {
            MlxFastMetalKernel kernel = GraphKernel(ref qsaGatherDecodeKernel, "tensorsharp_qsa_sparse_gather",
                ["keys", "values", "blocks", "positions", "window"], ["selected_keys", "selected_values", "selected_mask"], QsaGatherDecodeSource);
            windowSize = NewScalar(window);
            gathered = RunGraphKernel(kernel, [k, v, selected, pos, windowSize],
                [([1, kvHeads, slots, dim], "keys"), ([1, kvHeads, slots, dim], "values"), ([1, 1, 1, slots], "mask")],
                [("D", dim), ("Slots", slots), ("Ratio", ratio), ("Picks", picks)],
                (slots * dim + QsaThreads - 1) / QsaThreads * QsaThreads, kvHeads, QsaThreads, "QSA sparse gather", DType.Float16);
            qView = Reshape(q, [1, heads, 1, dim]);
            attended = FastScaledDotProductAttention(qView, gathered[0], gathered[1], scale, "array", gathered[2]);
            return Astype(attended, DType.Float32);
        }
        finally
        {
            if (gathered != null) foreach (MlxArray array in gathered) FreeArray(array);
            FreeArray(windowSize);
            FreeArray(qView);
            FreeArray(attended);
        }
    }
}
