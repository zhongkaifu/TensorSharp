// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp.GGML;
using TensorSharp.Graph;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>GraphOp.TopK over vocabulary-wide rows on ggml_metal (TSG_GRAPH_TOP_K, tsg_metal_graph_ops.h): the k largest
/// values' columns in descending order, equal values by column, over the widths and counts the kernels take.</summary>
public sealed class MetalWideTopKTests
{
    [GgmlFact(BackendType.GgmlMetal)]
    public void ThePicksAreTheStableDescendingSortsHead()
    {
        GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Metal);
        foreach ((int columns, int rows, int k) in new[]
                 { (1025, 3, 16), (4096, 15, 16), (4097, 2, 2), (32000, 5, 7), (202048, 15, 16), (4096 * 128, 1, 3) })
        {
            var rng = new Random(columns + k);
            var x = new float[columns * rows];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 20 - 10);
            // Ties across the kernels' blocks, the last column, negative infinities and a row all equal.
            for (int r = 0; r < rows; r++)
            {
                x[r * columns + columns - 1] = x[r * columns + 5] = x[r * columns + columns / 2] = 11;
                x[r * columns + 1] = float.NegativeInfinity;
            }
            x.AsSpan((rows - 1) * columns, columns).Fill(3);

            float[] got = Run(x, columns, rows, k);
            for (int r = 0; r < rows; r++)
            {
                float[] row = x.AsSpan(r * columns, columns).ToArray();
                int[] want = Enumerable.Range(0, columns).OrderByDescending(c => row[c]).ThenBy(c => c).Take(k).ToArray();
                int[] picks = got.AsSpan(r * k, k).ToArray().Select(v => (int)v).ToArray();
                Assert.Equal(want, picks);
            }
        }
    }

    private static float[] Run(float[] x, int columns, int rows, int k)
    {
        GCHandle pin = GCHandle.Alloc(x, GCHandleType.Pinned);
        try
        {
            var g = new GraphProgramBuilder(record: true);
            int leaf = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [columns, rows], IntPtr.Zero, 4L * x.Length);
            // Computed scores: a node's row, as a head's logits are.
            int top = g.Op(GraphOp.TopK, [g.Op(GraphOp.Add, leaf, leaf)], [k]);
            g.Output(top, (long)k * rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal).Compile(g.ToProgram(replayable: true, reorder: false));
            Assert.True(plan.Run([leaf], [pin.AddrOfPinnedObject()], [4L * x.Length]), plan.LastError);
            return (float[])plan.Outputs[0].Clone();
        }
        finally
        {
            pin.Free();
        }
    }
}
