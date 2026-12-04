// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Models
{
    /// <summary>
    /// DeepSeek V4 / V4.1 under tensor parallelism (<c>--tp N</c>, docs/design/deepseek-unified.md G12): every rank runs its shard
    /// of the step as its own graph (the runtime's per-rank graphs), each block's partial summed over the ranks before it joins
    /// the rank's copy of the streams.
    /// <list type="bullet">
    /// <item><b>Split</b> where the work divides by heads or width: the query heads (<c>attn_q_b</c>'s rows and the sinks), the
    /// grouped output projection by whole groups (a rank's heads are whole groups: <c>attn_output_a</c>'s groups of its heads,
    /// <c>attn_output_b</c> by those groups' input columns), the routed experts and the shared expert by their width.</item>
    /// <item><b>Whole on every rank</b> (replicated weights, the same rows on every rank): the hyper-connection mixes, the low-rank
    /// query and its norm, the one K=V head and its caches (<see cref="ReplicatesKvHeads"/>), the compressors and their state
    /// rings, the lightning indexer (its queries, head weights and keys: every rank selects the same rows, and V4.1's candidate
    /// filter with them), the router, and V4.1's Engram projection and gate. The indexer is not split by heads: its score is a sum
    /// over heads, so a split would sum partial scores over the ranks (a [compressed rows, rows] all-reduce a selecting layer) and
    /// pick its top-k from another sum order than one device's.</item>
    /// </list>
    /// Every partial is summed in F32 (<see cref="ExactTensorParallelSums"/>), prompt chunks' too: the selections and the cache
    /// rounding turn last-bit differences into whole bins.
    /// </summary>
    internal partial class DeepSeek4RuntimeModel
    {
        /// <summary>The family's emitters trace one rank's shard (<see cref="StandardDecoderModel.StepHeads"/>, its groups); the
        /// per-layer states (compressor rings, V4.1's Engram history) are every rank's own copies, written alike.</summary>
        protected override bool RanksLower => true;

        /// <summary>The one 512-wide K=V head is whole on every rank: no degree divides it.</summary>
        protected override bool ReplicatesKvHeads => true;

        /// <summary><c>attn_q_b</c>'s output rows are the query heads' blocks: a rank keeps its heads' rows.</summary>
        protected override IEnumerable<string> HeadParallelLayerWeights(int layer) => new[] { LayerName(layer, "attn_q_b.weight") };

        protected override IEnumerable<string> ShardingProblems(int degree)
        {
            // A rank's heads must be whole output groups (attn_output_a is grouped by heads); the 64 heads of 8 groups of the
            // released checkpoints split over 2, 4 and 8 ranks.
            if (_oGroups % degree != 0) yield return $"{_oGroups} output groups (a rank's heads are whole groups of the grouped output projection)";
        }

        /// <summary>Every rank's partial summed in F32, a prompt chunk's too.</summary>
        protected override bool ExactTensorParallelSums => true;

        /// <summary>The gathered layout on every layer (StandardDecoderModel.GatheredExperts.cs): each rank computes its rows of the
        /// attention output and of the experts' products over gathered inputs, so the ranks answer as one device bit for bit
        /// where the kernels' rows are the one device's (the legacy V4.1 TP was bit-identical to its layer split). The 1017's
        /// IQ3_XXS down stacks (2,304 inputs: 9 blocks) could not split along their input over 2, 4 or 8 ranks anyway.</summary>
        protected override bool TensorParallelKeepsOneDevicesRows => true;

        /// <summary>A group of the grouped output projection (<c>attn_output_a.{g}.weight</c>, a view of the checkpoint's) is read
        /// by the rank whose heads it groups only: resident on that rank's device alone (the 1017's are 36 MB a layer, 1.4 GB on
        /// every device if every rank kept every group).</summary>
        protected override int RankReadingWeight(string name)
        {
            const string part = ".attn_output_a.";
            int at = name.IndexOf(part, StringComparison.Ordinal);
            if (at < 0 || !name.EndsWith(".weight", StringComparison.Ordinal) || Mesh is not { TensorParallel: > 1 }) return -1;
            int from = at + part.Length;
            if (!int.TryParse(name.AsSpan(from, name.Length - ".weight".Length - from), out int group)) return -1;
            // The global rank holding the group, as this process's local rank (outside its ranks: another node's, none here).
            return group / (_oGroups / ShardDegree) - ShardRankOffset;
        }

        /// <summary>The output groups <paramref name="step"/> computes: every group on one device, a rank's share of them (its
        /// heads' groups, in order) under tensor parallelism.</summary>
        private protected (int First, int Count) RankGroups(GraphStep step)
        {
            if (step.Rank < 0) return (0, _oGroups);
            int each = _oGroups / step.Degree;
            return (step.ShardRank * each, each);   // a multi-node group's global rank
        }
    }
}
