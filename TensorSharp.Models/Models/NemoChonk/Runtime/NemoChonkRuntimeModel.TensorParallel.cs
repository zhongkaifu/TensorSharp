// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// Mistral 5 under tensor parallelism (<c>--tp N</c>): every rank runs its shard of a step as its own graph (the runtime's per-rank
    /// graphs), and each block's partial is summed over the ranks before it is written into the rank's copy of the residual streams.
    /// <list type="bullet">
    /// <item><b>Split by blocks of heads</b>: a delta-product layer's projections (a rank's heads of the queries and of every update's keys and
    /// values, their gates, decays and betas), its conv channels, output norm and states, and the input columns of its <c>attn_output</c>; an
    /// attention layer's queries and the input columns of its <c>attn_output</c>.</item>
    /// <item><b>Split by width</b>: the dense feed-forwards, the shared expert and every routed expert.</item>
    /// <item><b>Whole on every rank</b>: the streams' weights and norms; the one K/V head and the indexer, with their caches, so that every rank
    /// attends the same cells (<see cref="ReplicatesKvHeads"/>); the router and the experts' latent projections.</item>
    /// </list>
    /// The routed experts' sum is normed before <c>ffn_latent_up</c>, and no rank can norm its share of a sum. So where a layer has experts a
    /// rank's partial is [its share of the experts' latent sum | its share of the shared expert's output], one exchange a layer as elsewhere,
    /// and every rank finishes the block from the sum (<see cref="FinishExperts"/>). The MTP block runs whole, on the last stage's first rank.
    /// </summary>
    internal sealed partial class NemoChonkRuntimeModel
    {
        protected override bool RanksLower => true;

        protected override bool ReplicatesKvHeads => true;

        /// <summary>Every partial is summed in F32: a rounded sum would move the router's and the indexer's picks.</summary>
        protected override bool ExactTensorParallelSums => true;

        protected override bool MarksRankedHostExperts => true;

        protected override IEnumerable<string> ShardingProblems(int degree)
        {
            if (Spec.Product.Heads % degree != 0) yield return $"{Spec.Product.Heads} delta-product heads";
            foreach (int width in Spec.DenseWidth.Concat(Spec.ExpertWidth).Distinct())
                if (width != Config.IntermediateSize && width % degree != 0) yield return $"feed-forwards of width {width}";
        }

        /// <summary>A delta-product layer's rows for <paramref name="stage"/>'s ranks. The keys, the values and the betas hold every head's rows of
        /// the first update, then the next update's: a rank takes its heads of each.</summary>
        protected override IEnumerable<WeightShardSpec> FamilyShardSpecs(int stage)
        {
            DeltaProductStates.Geometry g = Spec.Product;
            int keys = g.Heads * g.KeyDim, values = g.Heads * g.ValueDim;
            int[] keyRows = Enumerable.Repeat(keys, g.Updates).ToArray(), valueRows = Enumerable.Repeat(values, g.Updates).ToArray();
            for (int l = 0; l < Spec.Layers; l++)
            {
                if (!IsRecurrentLayer(l) || !OwnsLayer(l) || Mesh.StageOf(l) != stage) continue;
                int layer = l;
                WeightShardSpec Rows(string name, params int[] segments)
                    => new(LayerName(layer, name), WeightRole.RecurrentMixer, layer, WeightShardAxis.OutputRows, WeightStorage.Matrix, segments);
                WeightShardSpec Values(string name, int count)
                    => new(LayerName(layer, name), WeightRole.RecurrentMixer, layer, WeightShardAxis.OutputRows, WeightStorage.Vector, new[] { count });
                yield return Rows("attn_q.weight", keys);
                yield return Rows("attn_k.weight", keyRows);
                yield return Rows("attn_v.weight", valueRows);
                yield return Rows("attn_gate.weight", values);
                yield return Rows("ssm_alpha.weight", g.Heads);
                yield return Rows("ssm_beta.weight", Enumerable.Repeat(g.Heads, g.Updates).ToArray());
                yield return Rows("ssm_conv1d.weight", new[] { keys }.Concat(keyRows).Concat(valueRows).ToArray());
                yield return Values("ssm_dt.bias", g.Heads);
                yield return Values("ssm_a.weight", g.Heads);
                yield return Values("ssm_norm.weight", values);
            }
        }

        /// <summary>The input columns of a delta-product layer's <c>attn_output</c>: the rank's heads' (where their width is no whole number of the
        /// format's blocks, the shards are encoded again, as Q8_0).</summary>
        protected override void ShardRecurrentLayer(int layer)
            => ShardInputColumnGroups(LayerName(layer, "attn_output.weight"), rank => new[] { rank }, Spec.Product.Inner / ShardDegree);

        /// <summary>A rank's partial of a feed-forward with experts, [latent + hidden, rows].</summary>
        private static int RankExperts(GraphStep step, int routed, int shared)
            => step.Op(GraphOp.Concat, [routed, shared], [0]);

        /// <summary>The feed-forward's output from the ranks' summed partials (<see cref="RankExperts"/>).</summary>
        private int JoinRankExperts(GraphStep step, int layer, int sum)
        {
            long latent = Spec.Latent, hidden = Config.HiddenSize, pitch = (latent + hidden) * F;
            return FinishExperts(step, layer, step.Cont(step.View2(sum, latent, step.Rows, pitch, 0)),
                step.Cont(step.View2(sum, hidden, step.Rows, pitch, latent * F)));
        }
    }
}
