// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

using TensorSharp.Graph;

namespace TensorSharp.Models
{
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Whether this step can offer its per-sequence rows to the executor's ragged join.</summary>
        protected bool TakesPrefillRowJoin(GraphStep step)
            => !LegacyBatchedJoinForTests && GraphExecutor?.Capabilities.PrefillRowJoin == true
                && _mesh.IsSingleDevice && !_rankGraphs && LayerSplitGroup == null && !AnyExpertLayerOffloaded()
                && !step.IsDecode && !step.RecurrentSnapshots && step.Sequences is >= 2 and <= 16;

        /// <summary>
        /// A batched step's per-sequence results [width, count_s] (sequence order) as one [width, rows]: concatenations along the
        /// rows in a balanced tree, so each part is copied about log2 n times. The left fold of one concatenation a sequence had
        /// copied the first sequence's rows n - 1 times: 2,220 concatenations moving O(n^2) bytes, 4.6 ms of a 64-sequence
        /// LFM3-1.7B decode step on ggml-cuda (B0 census, A40). The same rows in the same order, so the same bits.
        /// </summary>
        protected int JoinSequenceRows(GraphStep step, List<int> parts)
            => JoinSequenceRows(step, CollectionsMarshal.AsSpan(parts));

        protected int JoinSequenceRows(GraphStep step, ReadOnlySpan<int> parts)
        {
            if (parts.Length == 1) return parts[0];
            if (LegacyBatchedJoinForTests)
            {
                int folded = parts[0];
                for (int i = 1; i < parts.Length; i++)
                    folded = step.Op(GraphOp.Concat, stackalloc[] { folded, parts[i] }, stackalloc long[] { 1 });
                return folded;
            }
            bool fuse = parts.Length == step.Sequences && TakesPrefillRowJoin(step);
            if (fuse) step.BeginFused(GraphFusion.PrefillRowJoin, parts);
            Span<int> level = parts.Length <= 64 ? stackalloc int[parts.Length] : new int[parts.Length];
            parts.CopyTo(level);
            Span<int> pair = stackalloc int[2];
            ReadOnlySpan<long> axis = stackalloc long[] { 1 };
            while (level.Length > 1)
            {
                int pairs = level.Length / 2;
                for (int i = 0; i < pairs; i++)
                {
                    pair[0] = level[2 * i];
                    pair[1] = level[2 * i + 1];
                    level[i] = step.Op(GraphOp.Concat, pair, axis);
                }
                if ((level.Length & 1) == 1) level[pairs] = level[^1];
                level = level[..((level.Length + 1) / 2)];
            }
            if (fuse) step.EndFused(level);
            return level[0];
        }

        /// <summary>Tests: batched steps emit what they emitted before the hoisted short-convolution products and the
        /// balanced joins (one product pair a sequence, a left fold of concatenations), the reference those are bitwise
        /// against.</summary>
        internal bool LegacyBatchedJoinForTests { get; set; }
    }
}
