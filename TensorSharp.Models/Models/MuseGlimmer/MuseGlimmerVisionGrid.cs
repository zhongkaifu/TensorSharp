// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading.Tasks;

namespace TensorSharp.Models
{
    /// <summary>
    /// Host-side geometry of the vision tower of the <c>muse-glimmer</c> projector type (Muse-Glimmer and Muse Spark): the
    /// window order of the patches, the gather back to raster order and into 2 x 2 blocks, the patch rows, and the learned
    /// position grid resampled to an image's patch grid.
    /// </summary>
    internal static class MuseGlimmerVisionGrid
    {
        /// <summary>
        /// The window order of a <paramref name="gridW"/> x <paramref name="gridH"/> patch grid (llama.cpp's
        /// <c>muse_glimmer_sp_perm</c>, transformers' <c>get_vision_window_index</c> at merge size 1): windows of
        /// <paramref name="side"/> x <paramref name="side"/> patches, row-major, the patches of each row-major, edge windows
        /// clipped. Row i holds raster patch result[i]; window w covers rows [windows[w], windows[w + 1]).
        /// </summary>
        internal static int[] WindowOrder(int gridW, int gridH, int side, out int[] windows)
        {
            int n = gridW * gridH;
            int nwinH = (gridH + side - 1) / side, nwinW = (gridW + side - 1) / side;
            var order = new int[n];
            var offsets = new List<int> { 0 };
            int idx = 0;
            for (int wy = 0; wy < nwinH; wy++)
            {
                for (int wx = 0; wx < nwinW; wx++)
                {
                    int count = 0;
                    for (int hh = 0; hh < side; hh++)
                    {
                        for (int ww = 0; ww < side; ww++)
                        {
                            int gy = wy * side + hh, gx = wx * side + ww;
                            if (gy >= gridH || gx >= gridW) continue;
                            order[idx++] = gy * gridW + gx;
                            count++;
                        }
                    }
                    if (count > 0) offsets.Add(idx);
                }
            }
            windows = offsets.ToArray();
            return order;
        }

        /// <summary>
        /// For each slot of the pixel shuffle (raster over the merged blocks, then the block's <paramref name="merge"/> x
        /// <paramref name="merge"/> patches row-major: llama.cpp's <c>muse_glimmer_ds_perm</c>), the window-order row that holds
        /// its patch: the un-permute and the shuffle's gather in one.
        /// </summary>
        internal static int[] MergeGather(int gridW, int gridH, int merge, int[] order)
        {
            var inverse = new int[order.Length];
            for (int i = 0; i < order.Length; i++) inverse[order[i]] = i;
            var gather = new int[order.Length];
            int m = 0;
            for (int oy = 0; oy < gridH / merge; oy++)
                for (int ox = 0; ox < gridW / merge; ox++)
                    for (int ry = 0; ry < merge; ry++)
                        for (int rx = 0; rx < merge; rx++)
                            gather[m++] = inverse[(oy * merge + ry) * gridW + (ox * merge + rx)];
            return gather;
        }

        /// <summary>
        /// As <see cref="MergeGather"/> for a patch grid first averaged over <paramref name="pool"/> x <paramref name="pool"/>
        /// blocks (Muse-Glimmer 1.5's video groups): the pool's slots, each a gather over the pooled grid's shuffle order, so
        /// the average of the slots' rows is the pooled, shuffled grid. Slot k reads patch (k / pool, k % pool) of each block.
        /// </summary>
        internal static int[][] PooledMergeGather(int gridW, int gridH, int merge, int pool, int[] order)
        {
            var inverse = new int[order.Length];
            for (int i = 0; i < order.Length; i++) inverse[order[i]] = i;
            int pooledW = gridW / pool, pooledH = gridH / pool;
            var slots = new int[pool * pool][];
            for (int k = 0; k < slots.Length; k++)
            {
                var gather = slots[k] = new int[pooledW * pooledH];
                int py = k / pool, px = k % pool, m = 0;
                for (int oy = 0; oy < pooledH / merge; oy++)
                    for (int ox = 0; ox < pooledW / merge; ox++)
                        for (int ry = 0; ry < merge; ry++)
                            for (int rx = 0; rx < merge; rx++)
                                gather[m++] = inverse[((oy * merge + ry) * pool + py) * gridW + (ox * merge + rx) * pool + px];
            }
            return slots;
        }

        /// <summary>
        /// The patch rows of channel-first [3, <paramref name="height"/>, <paramref name="width"/>] pixels, one row per entry of
        /// <paramref name="order"/> (raster patch indices), each 3 * patch * patch values in (channel, ky, kx) order with kx
        /// fastest: <c>v.patch_embd.weight</c>'s layout per output channel (the stride-patch conv2d as one product).
        /// </summary>
        internal static unsafe float[] Patchify(float[] pixels, int width, int height, int patch, int[] order)
        {
            int gridW = width / patch;
            int stride = 3 * patch * patch;
            var rows = new float[(long)order.Length * stride];
            fixed (float* pixSrc = pixels)
            fixed (float* dstSrc = rows)
            fixed (int* orderSrc = order)
            {
                long pixL = (long)pixSrc, dstL = (long)dstSrc, orderL = (long)orderSrc;
                Parallel.For(0, order.Length, t =>
                {
                    float* pix = (float*)pixL;
                    float* outRow = (float*)dstL + (long)t * stride;
                    int raster = ((int*)orderL)[t];
                    int py = raster / gridW, px = raster - py * gridW;
                    for (int c = 0; c < 3; c++)
                    {
                        long channel = (long)c * height * width;
                        for (int ky = 0; ky < patch; ky++)
                            Buffer.MemoryCopy(pix + channel + (long)(py * patch + ky) * width + px * patch,
                                outRow + (long)c * patch * patch + (long)ky * patch, patch * sizeof(float), patch * sizeof(float));
                    }
                });
            }
            return rows;
        }

        /// <summary>
        /// The learned [side * side, hidden] position table bilinearly resampled to a <paramref name="gridW"/> x
        /// <paramref name="gridH"/> patch grid: one row of <paramref name="destination"/> per entry of
        /// <paramref name="rasterOrder"/> (raster patch indices y * gridW + x).
        /// <para>
        /// Muse-Glimmer 1.0 and Muse Spark (<paramref name="transposed"/>) were trained with the table resampled to the TRANSPOSED grid: the reference passes
        /// <c>meshgrid(pos_h, pos_w, indexing="xy")</c> to <c>grid_sample</c>, whose first coordinate is the width, so the
        /// table's rows are stretched over gridW and its columns over gridH, and the patches (raster order over the
        /// gridW x gridH grid) read that result in its own raster order: patch t reads table row t / gridH, column t % gridH.
        /// On a square grid that is the patch's own (row, column); on any other grid it is a different walk. HF transformers
        /// 7394e56 (#50847: <c>get_vision_interpolation_indices_and_weights</c> on <c>grid_thw[:, [0, 2, 1]]</c>) and
        /// llama.cpp d3c3e242c (#32433: <c>ggml_interpolate(..., n_patches_y, n_patches_x, ...)</c>) read it so; the order
        /// before them (the table's rows over the grid's rows) differs from the trained one on every non-square image
        /// (MuseGlimmerVisionPositionGridTests).
        /// </para>
        /// <para>
        /// Muse-Glimmer 1.5 (<c>use_ij_pos_encoding</c>, projector type <c>muse-glimmer-1.5</c>) was trained with
        /// <c>indexing="ij"</c>: patch (y, x) reads the table resampled to the grid at (y, x), so not
        /// <paramref name="transposed"/>. The two agree on square grids only.
        /// </para>
        /// <para>
        /// The arithmetic is the reference's (transformers' <c>_interpolation_axis_taps_weights</c>, bilinear,
        /// align_corners=False, padding "zeros" as <c>grid_sample</c>'s default; vLLM's and SGLang's ports do the same):
        /// half-pixel centres, src = (i + 0.5) * side / size - 0.5, taps floor(src) and floor(src) + 1 weighted 1 - |src -
        /// tap|, and a tap off the table weighs nothing. That last rule matters only where a side of the grid has more patches
        /// than the table (more than 32, above 448 px): the edge rows there take less of the table than the clamped bilinear
        /// of ggml_interpolate gives them (llama.cpp d3c3e242c clamps, so it differs from the reference on those grids).
        /// </para>
        /// </summary>
        internal static unsafe void ResamplePositionTable(float* table, int side, int hiddenSize, int gridW, int gridH,
            int[] rasterOrder, float* destination, bool transposed = true)
        {
            ArgumentNullException.ThrowIfNull(rasterOrder);
            int numTokens = rasterOrder.Length;
            int vLen = Vector<float>.Count;

            fixed (int* orderSrc = rasterOrder)
            {
                long tableL = (long)table;
                long dstL = (long)destination;
                long orderL = (long)orderSrc;

                Parallel.For(0, numTokens, i =>
                {
                    float* src = (float*)tableL;
                    float* dstRow = (float*)dstL + (long)i * hiddenSize;
                    int raster = ((int*)orderL)[i];

                    // The table's row axis runs over the grid's height and its column axis over the width; transposed, the
                    // other way round.
                    int rowSize = transposed ? gridW : gridH, colSize = transposed ? gridH : gridW;
                    int row = raster / colSize;
                    int col = raster - row * colSize;
                    Taps(row, rowSize, side, out int r0, out float wr0, out float wr1);
                    Taps(col, colSize, side, out int c0, out float wc0, out float wc1);
                    int r1 = Math.Min(r0 + 1, side - 1), c1 = Math.Min(c0 + 1, side - 1);
                    r0 = Math.Max(r0, 0);
                    c0 = Math.Max(c0, 0);

                    // The reference's tap order: (r0, c0), (r0, c1), (r1, c0), (r1, c1).
                    float w00 = wr0 * wc0, w01 = wr0 * wc1, w10 = wr1 * wc0, w11 = wr1 * wc1;
                    float* p00 = src + (long)(r0 * side + c0) * hiddenSize;
                    float* p01 = src + (long)(r0 * side + c1) * hiddenSize;
                    float* p10 = src + (long)(r1 * side + c0) * hiddenSize;
                    float* p11 = src + (long)(r1 * side + c1) * hiddenSize;

                    var v00 = new Vector<float>(w00);
                    var v01 = new Vector<float>(w01);
                    var v10 = new Vector<float>(w10);
                    var v11 = new Vector<float>(w11);

                    int d = 0;
                    for (; d <= hiddenSize - vLen; d += vLen)
                    {
                        var a = TensorComputePrimitives.LoadVector(p00 + d);
                        var b = TensorComputePrimitives.LoadVector(p01 + d);
                        var c = TensorComputePrimitives.LoadVector(p10 + d);
                        var e = TensorComputePrimitives.LoadVector(p11 + d);
                        TensorComputePrimitives.StoreVector(dstRow + d, a * v00 + b * v01 + c * v10 + e * v11);
                    }
                    for (; d < hiddenSize; d++)
                        dstRow[d] = p00[d] * w00 + p01[d] * w01 + p10[d] * w10 + p11[d] * w11;
                });
            }
        }

        /// <summary>One axis of the reference's bilinear taps: grid index <paramref name="index"/> of <paramref name="size"/>
        /// over a table side of <paramref name="side"/>; the first tap and the two taps' weights (0 for a tap off the table).</summary>
        private static void Taps(int index, int size, int side, out int first, out float w0, out float w1)
        {
            float src = (index + 0.5f) * side / size - 0.5f;
            float floor = MathF.Floor(src);
            first = (int)floor;
            w0 = MathF.Max(1f - MathF.Abs(src - floor), 0f);
            w1 = MathF.Max(1f - MathF.Abs(src - floor - 1f), 0f);
            if (first < 0 || first > side - 1) w0 = 0f;
            if (first + 1 < 0 || first + 1 > side - 1) w1 = 0f;
        }
    }
}
