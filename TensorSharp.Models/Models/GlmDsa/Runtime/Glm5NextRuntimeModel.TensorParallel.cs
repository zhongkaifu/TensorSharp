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
    /// GLM-5.3 Flash under tensor parallelism (<c>--tp N</c>, docs/design/glm53flash-unified.md G9, stage S8): every rank runs its
    /// shard of the step as its own graph (the runtime's per-rank graphs), each block's partial summed over the ranks before it
    /// joins the rank's copy of the hyper-connection streams (the legacy reduces the attention partials before the nonlinear
    /// hyper-connection too).
    /// <list type="bullet">
    /// <item><b>Split</b> by contiguous head blocks: a KDA layer's <c>attn_q</c>, <c>attn_k</c>, <c>attn_v</c> rows, its decay
    /// (<c>ssm_f_b</c>, <c>ssm_dt.bias</c>, <c>ssm_a</c>: the per-channel g follows its head), beta (<c>ssm_beta</c>), output
    /// gate (<c>ssm_g_b</c>), conv kernels (the rank's q, k and v channels of the concatenated constant), its delta state
    /// and conv window, and <c>attn_output</c>'s input columns; an MLA layer's query heads (<c>attn_q_b</c>, and the absorbed
    /// <c>attn_k_b</c> / <c>attn_v_b</c> per head) and <c>attn_output</c>'s input columns; the routed experts, the shared
    /// expert and the leading dense feed-forwards by their width (the runtime's).</item>
    /// <item><b>Whole on every rank</b> (replicated weights, the same rows on every rank): the hyper-connection mixes, the
    /// low-rank projections (<c>ssm_f_a</c>, <c>ssm_g_a</c>, <c>attn_q_a</c>), the per-head norms, the one K = V latent row and
    /// its cache (<see cref="ReplicatesKvHeads"/>), the pooled indexer (its keys, compressor gate, queries, head weights and
    /// cache: every rank selects the same pools, the legacy's rule) and the router.</item>
    /// </list>
    /// Every partial is summed in F32 (<see cref="ExactTensorParallelSums"/>), prompt chunks' too: the pooled selection and the
    /// router turn last-bit differences into other pools and experts. The NextN draft layer runs unsharded on the last stage's
    /// first rank (the runtime's draft layer under per-rank graphs).
    /// </summary>
    internal sealed partial class Glm5NextRuntimeModel
    {
        /// <summary>The family's emitters trace one rank's shard (<see cref="StandardDecoderModel.StepHeads"/> heads).</summary>
        protected override bool RanksLower => true;

        /// <summary>The one 512-wide K = V latent row is whole on every rank: no degree divides it.</summary>
        protected override bool ReplicatesKvHeads => true;

        /// <summary><c>attn_q_b</c>'s output rows are the query heads' blocks: a rank keeps its heads' rows.</summary>
        protected override IEnumerable<string> HeadParallelLayerWeights(int layer)
            => IsRecurrentLayer(layer) ? Array.Empty<string>() : new[] { LayerName(layer, "attn_q_b.weight") };

        /// <summary>Every rank's partial summed in F32, a prompt chunk's too.</summary>
        protected override bool ExactTensorParallelSums => true;

        protected override IEnumerable<string> ShardingProblems(int degree)
        {
            // The KDA and MLA heads are the model's attention heads (one count, checked by the runtime); their per-rank widths
            // must stay whole rows of the conv constant and whole quantization blocks of attn_output's input (the runtime's
            // column split names the blocks).
            if (Spec.KdaInner % degree != 0) yield return $"the KDA width {Spec.KdaInner}";
        }

        /// <summary>A KDA layer's projections, decay constants and output projection for <paramref name="stage"/>'s ranks: each
        /// rank its heads' rows (q, k, v, the decay's second factor and bias, ssm_a, beta, the output gate's second factor) and
        /// those heads' input columns of <c>attn_output</c>.</summary>
        protected override IEnumerable<WeightShardSpec> FamilyShardSpecs(int stage)
        {
            Glm5NextSpec p = Spec;
            for (int l = 0; l < p.Layers; l++)
            {
                if (!p.IsKda[l] || !OwnsLayer(l) || Mesh.StageOf(l) != stage) continue;
                foreach (string rows in new[] { "attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_b.weight", "ssm_beta.weight", "ssm_g_b.weight" })
                    yield return new WeightShardSpec(LayerName(l, rows), WeightRole.RecurrentMixer, l, WeightShardAxis.OutputRows, WeightStorage.Matrix);
                yield return new WeightShardSpec(LayerName(l, "ssm_dt.bias"), WeightRole.RecurrentMixer, l, WeightShardAxis.OutputRows,
                    WeightStorage.Vector, new[] { p.KdaInner });
                yield return new WeightShardSpec(LayerName(l, "ssm_a"), WeightRole.RecurrentMixer, l, WeightShardAxis.OutputRows,
                    WeightStorage.Vector, new[] { p.Heads });
                yield return new WeightShardSpec(LayerName(l, "attn_output.weight"), WeightRole.RecurrentMixer, l, WeightShardAxis.InputColumns,
                    WeightStorage.Matrix);
            }
        }

        /// <summary>Nothing beyond <see cref="FamilyShardSpecs"/>: the conv constants are cut per rank where they are made
        /// (<see cref="PrepareLoadedWeights"/>), the rest are the specs' weights.</summary>
        protected override void ShardRecurrentLayer(int layer) { }

        /// <summary>The global rank and degree of local rank <paramref name="rank"/> (a multi-node group's ranks start at the
        /// node's offset).</summary>
        private (int Global, int Degree) RankOf(int rank) => (ShardRankOffset + rank, ShardDegree);

        /// <summary>
        /// Under tensor parallelism, the rank's slices of what the family makes or reads per head: each KDA layer's conv constant
        /// (its q, k and v channel blocks, [3 · inner / T, kernel]) and each MLA layer's absorbed <c>attn_k_b</c> [key_mla, latent,
        /// heads / T] and <c>attn_v_b</c> [latent, value_mla, heads / T] (F32, decision D19), on the rank's device; the whole
        /// tensors are released (no rank reads them).
        /// </summary>
        private void SliceRankConstants(int layer, float[] convKernel)
        {
            Glm5NextSpec p = Spec;
            int ranks = Mesh.TensorParallel, stage = Mesh.StageOf(layer);
            if (p.IsKda[layer])
            {
                int inner = p.KdaInner, kernel = p.ConvKernel;
                var parts = new Tensor[ranks];
                for (int r = 0; r < ranks; r++)
                {
                    (int global, int degree) = RankOf(r);
                    int width = inner / degree;
                    var values = new float[(long)3 * width * kernel];
                    for (int block = 0; block < 3; block++)
                        Array.Copy(convKernel, ((long)block * inner + (long)global * width) * kernel, values, (long)block * width * kernel, (long)width * kernel);
                    parts[r] = new Tensor(Mesh.Allocator(stage, r), DType.Float32, 3L * width, kernel);
                    parts[r].SetElementsAsFloat(values);
                    HostWritten(parts[r]);
                }
                _convKernelRanks[layer] = parts;
                return;
            }
            foreach (string part in new[] { "attn_k_b.weight", "attn_v_b.weight" })
            {
                string name = LayerName(layer, part);
                if (!_weights.TryGetValue(name, out Tensor whole) || whole.DimensionCount != 3 || whole.Sizes[0] != p.Heads)
                    throw new NotSupportedException($"{Family}: {name} is not an F32 [{p.Heads}, ., .] tensor the ranks can split by head.");
                long perHead = whole.Sizes[1] * whole.Sizes[2];
                float[] all = whole.GetElementsAsFloat(checked((int)(perHead * p.Heads)));
                var shards = new Tensor[ranks];
                for (int r = 0; r < ranks; r++)
                {
                    (int global, int degree) = RankOf(r);
                    int heads = p.Heads / degree;
                    var values = new float[perHead * heads];
                    Array.Copy(all, (long)global * heads * perHead, values, 0, values.LongLength);
                    shards[r] = new Tensor(Mesh.Allocator(stage, r), DType.Float32, heads, whole.Sizes[1], whole.Sizes[2]);
                    shards[r].SetElementsAsFloat(values);
                    HostWritten(shards[r]);
                }
                _tpWeights[name] = shards;
                _weights.Remove(name);
                whole.Dispose();
            }
        }
    }
}
