// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;

namespace TensorSharp.Models
{
    internal sealed partial class Glm5NextRuntimeModel
    {
        private const long F = sizeof(float);

        /// <summary>What a step's blocks hand each other: each block's post gate and stream mix (keyed by the mix, the context
        /// the runtime passes from <see cref="EmitBlockInput"/> to <see cref="EmitBlockOutput"/>), and each MLA layer's
        /// low-rank query and indexer operands (made in <see cref="EmitAttentionInput"/>, read by the projections and the
        /// selection).</summary>
        private sealed class StepFrame
        {
            public readonly Dictionary<int, (int Post, int Comb)> Hc = new();
            public readonly Dictionary<int, MlaNodes> Mla = new();
        }

        /// <summary>An MLA layer's nodes over the step's rows: <c>RMSNorm(attn_q_a · x)</c> [q rank, rows], and where a sequence
        /// selects, the indexer's queries [d · heads, rows] and head weights [heads, rows] (-1 otherwise).</summary>
        private readonly record struct MlaNodes(int QueryLowRank, int IndexerQuery, int IndexerWeights);

        private readonly ConditionalWeakTable<GraphStep, StepFrame> _frames = new();

        private StepFrame FrameOf(GraphStep step) => _frames.GetValue(step, _ => new StepFrame());

        // ---------------------------------------------------------------- hyper-connections

        /// <summary>The embedding's hc copies, stream c at elements [c·n, (c+1)·n) of a row.</summary>
        protected override int EmitStreamInput(GraphStep step, int embedded) => _hc.Replicate(step, embedded);

        /// <summary>A block's gates from the streams entering it (<c>hc_{attn|ffn}_*</c>), the streams collapsed by its pre gate,
        /// then the block's RMS norm (the legacy's build_hc_pre and rms). The NextN block has no hyper-connection site: its
        /// sublayers take the plain pre-norm (<c>attn_norm</c>, <c>ffn_norm</c>) over one hidden row.</summary>
        protected override int EmitBlockInput(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            if (IsNextNLayer(layer)) return base.EmitBlockInput(step, layer, stream, site, out context);
            string part = site == BlockSite.Mixer ? "attn" : "ffn";
            string fn = LayerName(layer, $"hc_{part}_fn.weight"), scale = LayerName(layer, $"hc_{part}_scale.weight"),
                baseW = LayerName(layer, $"hc_{part}_base.weight"), norm = LayerName(layer, $"{part}_norm.weight");
            // The site's read as one region (GraphFusion.SinkhornHcRead): an executor with kernels for it (direct CUDA: the legacy
            // engine's two, its mixes' partial products and the gates, collapse and norm per row) runs it so; every other executor
            // runs the ops (eleven launches a site on direct CUDA, S6b's profile: 48 against the legacy engine's 29 us).
            bool region = !HcReadRegionDisabledForTests;
            if (region)
                step.BeginFused(GraphFusion.SinkhornHcRead, stackalloc[] { stream, step.Weight(fn), step.Weight(scale), step.Weight(baseW), step.Weight(norm) },
                    stackalloc long[] { Config.HiddenSize, _hc.Streams, _hc.SinkhornIterations }, stackalloc[] { Config.Eps, _hc.Epsilon });
            (int pre, int post, int comb) = _hc.Gates(step, stream, fn, scale, baseW);
            int collapsed = _hc.Collapse(step, stream, pre);
            int normed = step.RmsNorm(collapsed, norm);
            if (region) step.EndFused(stackalloc[] { normed, post, comb });
            FrameOf(step).Hc[comb] = (post, comb);
            context = comb;
            return normed;
        }

        /// <summary>Tests: every hyper-connection read runs as its ops (no <see cref="GraphFusion.SinkhornHcRead"/> region).</summary>
        internal bool HcReadRegionDisabledForTests { get; set; }

        /// <summary>out · post + comb · streams (the legacy's build_hc_post); the NextN block's plain residual add.</summary>
        protected override int EmitBlockOutput(GraphStep step, int layer, int stream, BlockSite site, int context, int output)
        {
            if (IsNextNLayer(layer)) return base.EmitBlockOutput(step, layer, stream, site, context, output);
            if (!FrameOf(step).Hc.TryGetValue(context, out var gates))
                throw new InvalidOperationException($"{Family} layer {layer}: no hyper-connection gates for the block's output.");
            return _hc.Write(step, stream, output, gates.Post, gates.Comb);
        }

        /// <summary>The streams' unweighted mean, then the output norm (the legacy's hc_mean and rms).</summary>
        protected override int EmitStreamOutput(GraphStep step, int stream) => step.RmsNorm(_hc.Mean(step, stream), "output_norm.weight");

        /// <summary>A drafter's row: the streams' mean.</summary>
        protected override int EmitCaptureRow(GraphStep step, int stream) => _hc.Mean(step, stream);

        // ---------------------------------------------------------------- KDA

        /// <summary>
        /// One KDA layer over every sequence of the step (the deleted native executor's KDA layer): <c>attn_q</c>, <c>attn_k</c>, <c>attn_v</c> as the
        /// conv's [q | k | v] channels; the per-channel log decay <c>lb · sigmoid(-(f_b · f_a · x + dt) · ssm_a)</c> (ssm_a holds
        /// -exp(A_log)); beta = sigmoid(<c>ssm_beta</c> · x); per sequence the short conv and SiLU over its window, L2-normed q
        /// and k (eps 1e-6, the reference's) and the gated delta rule on its state; then the per-head RMS norm (<c>ssm_norm</c>)
        /// times sigmoid(<c>ssm_g_b</c> · <c>ssm_g_a</c> · x) through <c>attn_output</c>.
        /// </summary>
        protected override int EmitRecurrentMixer(GraphStep step, int layer, int normed)
        {
            Glm5NextSpec p = Spec;
            // A rank's heads under tensor parallelism (its rows of every per-head projection and constant), all of them on one device.
            int heads = StepHeads(step), d = p.KdaDim, rows = step.Rows;
            long inner = (long)heads * d, channels = 3 * inner;
            int q = step.MatMul(LayerName(layer, "attn_q.weight"), normed);
            int k = step.MatMul(LayerName(layer, "attn_k.weight"), normed);
            int v = step.MatMul(LayerName(layer, "attn_v.weight"), normed);
            int qkvAll = step.Op(GraphOp.Concat, [step.Op(GraphOp.Concat, [q, k], [0]), v], [0]);                 // [channels, rows]

            int decay = step.MatMul(LayerName(layer, "ssm_f_b.weight"), step.MatMul(LayerName(layer, "ssm_f_a.weight"), normed));
            int dtBias = step.Weight(LayerName(layer, "ssm_dt.bias")), ssmA = step.Weight(LayerName(layer, "ssm_a"));
            // One region (GraphFusion.KdaDecay): an executor with its kernel (direct CUDA) runs the five element-wise ops in one pass.
            bool decayRegion = !KdaDecayRegionDisabledForTests;
            if (decayRegion)
                step.BeginFused(GraphFusion.KdaDecay, stackalloc[] { decay, dtBias, ssmA }, stackalloc long[] { d, heads },
                    stackalloc[] { p.GateLowerBound });
            decay = step.Op(GraphOp.Add, decay, dtBias);
            decay = step.Op(GraphOp.Mul, step.Reshape(decay, d, heads, rows), step.Reshape(ssmA, 1, heads, 1));
            decay = step.Op(GraphOp.Sigmoid, step.Op(GraphOp.Scale, stackalloc[] { decay }, default, stackalloc[] { -1f }));
            int logDecay = step.Op(GraphOp.Scale, stackalloc[] { decay }, default, stackalloc[] { p.GateLowerBound });   // [d, heads, rows]
            if (decayRegion) step.EndFused(stackalloc[] { logDecay });
            int betaAll = step.Op(GraphOp.Sigmoid, step.MatMul(LayerName(layer, "ssm_beta.weight"), normed));          // [heads, rows]
            int gateAll = step.MatMul(LayerName(layer, "ssm_g_b.weight"), step.MatMul(LayerName(layer, "ssm_g_a.weight"), normed));
            int convW = step.TensorWeight(step.Rank >= 0 ? _convKernelRanks[layer][step.RankIndex] : _convKernels[layer], p.ConvKernel, channels);
            int ssmNorm = step.Weight(LayerName(layer, "ssm_norm.weight"));

            int output = -1;
            for (int s = 0; s < step.Sequences; s++)
            {
                int count = step.Counts[s];
                long first = step.First[s];
                // A sequence's rows of a step-wide tensor. A contiguous slice stays a view (Cont copies only strided ones), so its
                // first byte is the earlier rows' width: ggml-vulkan binds the gated delta rule's operands at the device's storage
                // offset alignment and aborts on a view off it (GGML_ASSERT misalign_bytes == 0; the synthetic fixtures' two-head
                // beta rows are 8 bytes, on the A40). Rows whose width is not a multiple of 256 bytes are copied; GLM-5.3 Flash's
                // own widths (64 heads: 256 bytes and up) stay views, as before.
                int Rows(int all, long width)
                {
                    if (step.Sequences == 1) return all;
                    int rows = step.View2(all, width, count, width * F, first * width * F);
                    return width * F % 256 == 0 ? step.Cont(rows) : step.Op(GraphOp.Cont, rows);
                }
                int y = _deltaRule.Emit(step, s, layer, Rows(qkvAll, channels), convW, heads, d, conv =>
                {
                    long token = channels * F, all = channels * count * F;
                    int q4 = step.Cont(step.View4(conv, d, heads, count, 1, d * F, token, all, 0));
                    int k4 = step.Cont(step.View4(conv, d, heads, count, 1, d * F, token, all, inner * F));
                    int v4 = step.Cont(step.View4(conv, d, heads, count, 1, d * F, token, all, 2 * inner * F));
                    q4 = step.Op(GraphOp.L2Norm, stackalloc[] { q4 }, default, stackalloc[] { KdaL2Eps });
                    k4 = step.Op(GraphOp.L2Norm, stackalloc[] { k4 }, default, stackalloc[] { KdaL2Eps });
                    int g4 = step.Reshape(Rows(logDecay, inner), d, heads, count, 1);
                    int b4 = step.Reshape(Rows(betaAll, heads), 1, heads, count, 1);
                    return (q4, k4, v4, g4, b4);
                });
                int gated = step.Op(GraphOp.Mul, step.RmsNorm(y, ssmNorm, Config.Eps),
                    step.Op(GraphOp.Sigmoid, step.Reshape(Rows(gateAll, inner), d, heads, count)));
                int part = step.Reshape(gated, inner, count);
                output = output < 0 ? part : step.Op(GraphOp.Concat, [output, part], [1]);
            }
            return step.MatMul(LayerName(layer, "attn_output.weight"), output);
        }

        /// <summary>Tests: the KDA decay runs as its ops on every executor (no <see cref="GraphFusion.KdaDecay"/> region).</summary>
        internal bool KdaDecayRegionDisabledForTests { get; set; }

        /// <summary>The L2 norm's floor on q and k: x / max(|x|, 1e-6) (the reference's constant, not the model's eps).</summary>
        private const float KdaL2Eps = 1e-6f;

        /// <summary>A verify window's recurrent states after the accepted rows, from the snapshots its rows kept.</summary>
        protected override void CommitRecurrentPrefix(int kept, int rows) => _deltaRule.Commit(kept, rows);

        protected override void OnGraphCacheCleared() => _deltaRule?.Clear();

        // ---------------------------------------------------------------- NoPE MLA

        /// <summary>Whether a sequence of the step sees more cells than the dense budget (its MLA layers select).</summary>
        private bool Selects(GraphStep step, int s) => step.Starts[s] + step.Counts[s] > Spec.Budget;

        private bool AnySelects(GraphStep step)
        {
            for (int s = 0; s < step.Sequences; s++)
                if (Selects(step, s)) return true;
            return false;
        }

        /// <summary>Each sequence's attention, dense (within the budget) or selecting: the two emit different graphs.</summary>
        protected override string EmissionVariant(int[] counts, int[] starts)
        {
            var modes = new char[counts.Length];
            for (int s = 0; s < counts.Length; s++) modes[s] = starts[s] + counts[s] > Spec.Budget ? 's' : 'd';
            return new string(modes);
        }

        /// <summary>A selecting row attends at most its top pools' cells and its own tail (top_k + kpool - 1).</summary>
        protected override int AttentionKvMax(GraphStep step, int layer, int s)
            => !IsRecurrentLayer(layer) && Selects(step, s) ? Spec.Budget : 0;

        protected override bool HasPlainDenseDecodeAttention(GraphStep step, int layer) => !AnySelects(step);

        /// <summary>An MLA layer's cache rows of the pooled indexer: [key | compressor gate] (the legacy's 2 · d, no pool key:
        /// pools are keyed at selection time, decision D5).</summary>
        protected override int ExtraKeyCacheWidth(int layer) => IsRecurrentLayer(layer) ? 0 : 2 * Spec.IndexerDim;

        /// <summary>
        /// Where an MLA layer reads its input: the low-rank query <c>RMSNorm(attn_q_a · x)</c> (the attention's and the indexer's),
        /// every row's indexer row <c>[LayerNorm(indexer.attn_k · x) (weight and bias, eps attention.layer_norm_epsilon) |
        /// indexer_compressor_gate · x]</c> into its sequence's cache, dense or not (a later selecting step pools them), and where
        /// a sequence selects, the indexer's queries <c>indexer.attn_q_b · q_a</c> (NoPE) and head weights
        /// <c>indexer.proj · x / sqrt(d · heads)</c>.
        /// </summary>
        protected override void EmitAttentionInput(GraphStep step, int layer, int x)
        {
            if (IsRecurrentLayer(layer)) return;
            Glm5NextSpec p = Spec;
            int d = p.IndexerDim;
            int qa = step.RmsNorm(step.MatMul(LayerName(layer, "attn_q_a.weight"), x), LayerName(layer, "attn_q_a_norm.weight"));

            int key = step.MatMul(LayerName(layer, "indexer.attn_k.weight"), x);                                     // [d, rows]
            key = step.Op(GraphOp.Norm, stackalloc[] { key }, default, stackalloc[] { p.IndexerNormEps });
            key = step.Op(GraphOp.Add, step.Op(GraphOp.Mul, key, step.Weight(LayerName(layer, "indexer.k_norm.weight"))),
                step.Weight(LayerName(layer, "indexer.k_norm.bias")));
            int gate = step.MatMul(LayerName(layer, "indexer_compressor_gate.weight"), x);                          // [d, rows]
            int packed = step.Op(GraphOp.Concat, [key, gate], [0]);                                                   // [2d, rows]
            for (int s = 0; s < step.Sequences; s++)
            {
                int count = step.Counts[s];
                int rows = step.Sequences == 1 ? packed : step.View2(packed, 2L * d, count, 2L * d * F, step.First[s] * 2L * d * F);
                EmitPooledMemberRowsWrite(step, PooledKeyCache(step, layer, s), rows, 2L * d, count, step.WriteRows(step.Starts[s], count, s));
            }

            int query = -1, weights = -1;
            if (AnySelects(step))
            {
                query = step.MatMul(LayerName(layer, "indexer.attn_q_b.weight"), qa);                                // [d · heads, rows]
                weights = step.Op(GraphOp.Scale, stackalloc[] { step.MatMul(LayerName(layer, "indexer.proj.weight"), x) }, default,
                    stackalloc[] { 1f / MathF.Sqrt((float)d * p.IndexerHeads) });                                      // [heads, rows]
            }
            FrameOf(step).Mla[layer] = new MlaNodes(qa, query, weights);
        }

        private MlaNodes MlaOf(GraphStep step, int layer)
            => FrameOf(step).Mla.TryGetValue(layer, out MlaNodes nodes) ? nodes
                : throw new InvalidOperationException($"{Family} layer {layer}: the attention's input was not emitted.");

        /// <summary>
        /// Queries [latent, heads, rows]: <c>attn_q_b · q_a</c> per head taken into the latent through <c>attn_k_b</c>; the one key
        /// [latent, 1, rows] <c>RMSNorm(attn_kv_a_mqa · x)</c>, which is also the value (K = V, <see cref="ValueIsKey"/>). No
        /// rotary anywhere (the legacy's n_rot == 0 branch).
        /// </summary>
        protected override bool EmitAttentionProjections(GraphStep step, int layer, int x, out int q, out int k, out int v)
        {
            Glm5NextSpec p = Spec;
            // A rank's query heads (attn_q_b's rows, attn_k_b's heads); the latent row is every rank's whole.
            int rows = step.Rows, heads = StepHeads(step), lat = p.KvLora;
            int qb = step.MatMul(LayerName(layer, "attn_q_b.weight"), MlaOf(step, layer).QueryLowRank);              // [heads · keyMla, rows]
            int qNope = step.Cont(step.Permute(step.Reshape(qb, p.KeyMla, heads, rows), 0, 2, 1, 3));                // [keyMla, rows, heads]
            int qLat = LatentHeadProduct(step, layer, "attn_k_b.weight", qNope, p.KeyMla, lat);                       // [lat, rows, heads]
            q = step.Cont(step.Permute(qLat, 0, 2, 1, 3));                                                            // [lat, heads, rows]
            int latent = step.RmsNorm(step.MatMul(LayerName(layer, "attn_kv_a_mqa.weight"), x), LayerName(layer, "attn_kv_a_norm.weight"));
            k = step.Reshape(latent, lat, 1, rows);
            v = k;
            return true;
        }

        /// <summary>
        /// Direct CUDA: an MLA layer's attention asks for exact F32 (<see cref="GraphAttentionPrecision.ExactF32"/>): the CUDA executor
        /// runs a selection's decode rows and verify windows on the deleted direct-CUDA engine's arithmetic (its MLA's
        /// ts_dsv4_attention_f32: every product in F32, one block a head and row over the keys the row keeps, so a verify row is the
        /// decode row at its position; CudaGraphExecutor.TryLatentAttention), where the one 512-wide K = V head, wider than its flash
        /// kernels' heads, had sent them to the generic attention's host products. Causal decode rows and verify windows keep the
        /// decode kernels (each verify row as the decode row at its position) and prompt chunks the tiled products. Every other
        /// backend: the runtime's attention, unchanged. (ggml_cuda's TensorSharp F32 attention for decode-size rows was measured and
        /// not taken: its decode kernel and its tiled prompt form round apart, so a request that reached a row through another split
        /// of its rows - a checkpoint's remainder, a re-forwarded accepted prefix - parted from plain decoding on the synthetic
        /// fixture, design §7.7.)
        /// </summary>
        protected override int EmitAttentionCore(GraphStep step, int layer, int x, int s, int q, int k, int v, int mask, int keys,
            in AttentionKeys layout, float scale)
            => _backend == BackendType.Cuda && !IsRecurrentLayer(layer)
                ? step.FlashAttention(q, k, v, mask, scale, AttentionKvMax(step, layer, s),
                    promptChunk: step.PromptChunks && step.Counts[s] > SmallChunkRows, exactF32: true)
                : -1;

        /// <summary>
        /// One head-batched latent product (<c>attn_k_b</c> or <c>attn_v_b</c>, [in, out, heads]) of <paramref name="x"/> [in, rows,
        /// heads]: on direct CUDA, a step of at most <see cref="LatentHeadBlockRows"/> rows (decode steps, verify windows) as the
        /// checkpoint's Q8_0 blocks in groups of a head's rows with F32 operands (<see cref="KeepLatentHeadBlocks"/>; the CUDA
        /// executor's grouped Q8_0 kernel: the same weight values as the F32 tensor, each row summed in one order at any row
        /// count); every other step and backend, the F32 tensor's product (decision D19).
        /// </summary>
        private int LatentHeadProduct(GraphStep step, int layer, string weight, int x, long inDim, long outDim)
        {
            string blocks = LayerName(layer, weight) + LatentHeadBlocks;
            if (_backend == BackendType.Cuda && step.Rows <= LatentHeadBlockRows && step.Degree == 1 && !LatentHeadBlocksDisabledForTests
                && HasWeight(blocks))
                return step.Op(GraphOp.MulMat, stackalloc[] { step.Reshape(step.Weight(blocks), inDim, outDim, Spec.Heads), x },
                    stackalloc long[] { 0, 0, GraphProductPrecision.F32Operands });
            // Every other step and backend: the absorbed weight as this step's rank reads it (S8's per-rank slices, D19's F32).
            return step.Op(GraphOp.MulMat, AbsorbedWeight(step, layer, weight), x);
        }

        /// <summary>The most rows a step takes the latent head products from the Q8_0 blocks in (the grouped kernel's).</summary>
        private const int LatentHeadBlockRows = 16;

        /// <summary>Tests: the latent head products stay the F32 tensors' on direct CUDA.</summary>
        internal bool LatentHeadBlocksDisabledForTests { get; set; }

        /// <summary>Each head's latent context through <c>attn_v_b</c>: [heads · value_length_mla, rows] for <c>attn_output</c>.</summary>
        protected override int EmitAttentionOutput(GraphStep step, int layer, int x, int attn)
        {
            Glm5NextSpec p = Spec;
            int rows = step.Rows, heads = StepHeads(step);
            int context = step.Cont(step.Permute(step.Reshape(attn, p.KvLora, heads, rows), 0, 2, 1, 3));          // [lat, rows, heads]
            int values = LatentHeadProduct(step, layer, "attn_v_b.weight", context, p.KvLora, p.ValueMla);             // [vMla, rows, heads]
            return step.Reshape(step.Cont(step.Permute(values, 0, 2, 1, 3)), (long)heads * p.ValueMla, rows);
        }

        /// <summary>
        /// Sequence <paramref name="s"/>'s mask: the causal one while it sees at most the budget's cells (a decode step advances
        /// only within it), else the pooled selection's (the shared runtime's at-selection form): every complete pool of the
        /// window keyed by <see cref="GraphPooledKeys.SoftmaxGated"/> over its members' cached [key | gate] rows and the per-slot
        /// embedding <c>indexer_compressor_ape</c>, scored by the lightning indexer, the top <c>top_k / kpool</c> pools and the
        /// rows' tails kept.
        /// </summary>
        protected override int EmitAttentionMask(GraphStep step, int layer, int x, int s, int mask, int keys)
        {
            if (IsRecurrentLayer(layer)) return mask;
            Glm5NextSpec p = Spec;
            int start = step.Starts[s], count = step.Counts[s];
            if (!Selects(step, s))
            {
                step.LimitAdvance(start, p.Budget - count, s);   // past it, a step selects
                return mask;
            }
            int d = p.IndexerDim, heads = p.IndexerHeads, ratio = p.Kpool;
            int pools = (keys + ratio - 1) / ratio;
            PooledSelectionPlan plan = PooledSelectionPlanFor(step, s, ratio, keys, count, stridedKeys: false, poolsAtSelection: true);
            int ape = step.Weight(LayerName(layer, "indexer_compressor_ape.weight"));
            int cache = PooledKeyCache(step, layer, s);
            // The pool keys as one region (GraphFusion.SoftmaxGatedPoolKeys): an executor with a kernel for it (direct CUDA)
            // pools every visible pool in one pass over the cached rows, where the ops gather the members, move them slot-major
            // and run the softmax and sum as launches over every pool's four values (S6's depth profile: 13.6 ms of a 50 ms step
            // at 8K keys, against the legacy engine's 0.3 ms); every other executor runs the ops.
            bool region = !PoolKeysRegionDisabledForTests;
            if (region)
                step.BeginFused(GraphFusion.SoftmaxGatedPoolKeys, stackalloc[] { cache, plan.Members, ape },
                    stackalloc long[] { d, ratio, pools, 2L * d }, default);
            int pooled = PooledKeysAtSelection(step, cache, PooledKeyCacheFormat, step.Slots[s].Capacity,
                2L * d, d, plan, pools, members => GraphPooledKeys.SoftmaxGated(step, members, d, ratio, pools, ape));
            if (region) step.EndFused(stackalloc[] { pooled });
            MlaNodes nodes = MlaOf(step, layer);
            long first = step.First[s];
            int query = step.Sequences == 1 ? nodes.IndexerQuery
                : step.Cont(step.View2(nodes.IndexerQuery, (long)d * heads, count, (long)d * heads * F, first * d * heads * F));
            int weights = step.Sequences == 1 ? nodes.IndexerWeights
                : step.Cont(step.View2(nodes.IndexerWeights, heads, count, heads * F, first * heads * F));
            return EmitPooledSelection(step, mask, step.Reshape(query, d, heads, count), pooled, weights, plan, ratio, pools, p.IndexerTopK,
                count, out _, out _);
        }

        /// <summary>Tests: the pool keys run as their ops on every executor (no <see cref="GraphFusion.SoftmaxGatedPoolKeys"/>
        /// region).</summary>
        internal bool PoolKeysRegionDisabledForTests { get; set; }
    }
}
