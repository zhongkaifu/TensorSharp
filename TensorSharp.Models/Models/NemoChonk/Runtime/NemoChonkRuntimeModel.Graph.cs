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
    internal sealed partial class NemoChonkRuntimeModel
    {
        private const long F = sizeof(float);

        /// <summary>The bound of the feed-forwards' activation: <c>relu(16 tanh(x / 16))^2</c>.</summary>
        private const float ActivationBound = 16f;

        /// <summary>What a step's blocks hand each other: an attention layer's indexer queries [dim * heads, rows] and head weights [heads, rows],
        /// made where the layer reads its input (<see cref="EmitAttentionInput"/>) and read by its selection, and the row a layer's router
        /// and experts read, made before the layer's mixer writes the streams.</summary>
        private sealed class StepFrame
        {
            public readonly Dictionary<int, (int Query, int Weights)> Indexer = new();
            public readonly Dictionary<int, int> Routed = new();
            /// <summary><see cref="TieBreak"/>'s input, by the window's cells.</summary>
            public readonly Dictionary<int, int> TieBreaks = new();
            /// <summary>The streams that <see cref="EmitStreamOutput"/> last read, and its row.</summary>
            public (int Streams, int Row) Readout = (-1, -1);
        }

        private readonly ConditionalWeakTable<GraphStep, StepFrame> _frames = new();

        private StepFrame FrameOf(GraphStep step) => _frames.GetValue(step, _ => new StepFrame());

        // ---------------------------------------------------------------- the wide residual

        /// <summary>Every stream starts as the embedding: stream c at elements [c n, (c + 1) n) of a row.</summary>
        protected override int EmitStreamInput(GraphStep step, int embedded)
        {
            int streams = embedded;
            for (int c = 1; c < Spec.Streams; c++) streams = step.Op(GraphOp.Concat, [streams, embedded], [0]);
            return streams;
        }

        /// <summary>RMSNorm(sum over the streams of read weight x stream) x <paramref name="norm"/>: [hidden, <paramref name="rows"/>].</summary>
        private int ReadStreams(GraphStep step, int streams, string site, string norm, int rows)
        {
            long n = Config.HiddenSize;
            float[] read = _sites[site].Read;
            int gain = step.Weight(norm), sum = -1;
            Span<float> fp = stackalloc float[read.Length + 1];
            read.CopyTo(fp);
            fp[^1] = Config.Eps;
            step.BeginFused(GraphFusion.WideRead, [streams, gain], [n, read.Length], fp);
            for (int c = 0; c < read.Length; c++)
            {
                int part = step.Op(GraphOp.Scale, [Stream(step, streams, c, rows)], default, [read[c]]);
                sum = sum < 0 ? part : step.Op(GraphOp.Add, sum, part);
            }
            int normed = step.RmsNorm(step.Reshape(sum, n, rows), gain, Config.Eps);
            step.EndFused([normed]);
            return normed;
        }

        /// <summary>Every stream scaled by its mix weight plus <paramref name="update"/> at its write weight.</summary>
        private int WriteStreams(GraphStep step, int streams, int update, string site, int rows)
        {
            (_, float[] write, float[] mix) = _sites[site];
            int all = -1;
            Span<float> fp = stackalloc float[mix.Length + write.Length];
            mix.CopyTo(fp);
            write.CopyTo(fp[mix.Length..]);
            step.BeginFused(GraphFusion.WideWrite, [streams, update], [Config.HiddenSize, write.Length], fp);
            for (int c = 0; c < write.Length; c++)
            {
                int next = step.Op(GraphOp.Add,
                    step.Op(GraphOp.Scale, [Stream(step, streams, c, rows)], default, [mix[c]]),
                    step.Op(GraphOp.Scale, [update], default, [write[c]]));
                all = all < 0 ? next : step.Op(GraphOp.Concat, [all, next], [0]);
            }
            step.EndFused([all]);
            return all;
        }

        private int Stream(GraphStep step, int streams, int c, int rows)
        {
            long n = Config.HiddenSize;
            return Spec.Streams == 1 ? streams : step.Cont(step.View2(streams, n, rows, Spec.Streams * n * F, c * n * F));
        }

        /// <summary>The block's read of the streams. A layer with experts also reads, at its mixer's site, the row its router and experts take
        /// (<c>hc_moe_read</c>, <c>ffn_pre_exp_norm</c>), before the mixer writes. The MTP block has one stream: its sublayers take the plain
        /// pre-norm, and its experts the block's own input through <c>ffn_pre_exp_norm</c> where the head has one.</summary>
        protected override int EmitBlockInput(GraphStep step, int layer, int stream, BlockSite site, out int context)
        {
            context = -1;
            StepFrame frame = FrameOf(step);
            if (layer >= Spec.Layers)
            {
                int own = base.EmitBlockInput(step, layer, stream, site, out context);
                if (site == BlockSite.Mixer && HasWeight(LayerName(layer, "ffn_pre_exp_norm.weight")))
                    frame.Routed[layer] = step.RmsNorm(stream, LayerName(layer, "ffn_pre_exp_norm.weight"));
                return own;
            }
            if (site == BlockSite.Mixer)
            {
                int normed = ReadStreams(step, stream, LayerName(layer, "hc_attn"), LayerName(layer, "attn_norm.weight"), step.Rows);
                if (Spec.ExpertWidth[layer] > 0)
                    frame.Routed[layer] = ReadStreams(step, stream, LayerName(layer, "hc_moe"), LayerName(layer, "ffn_pre_exp_norm.weight"), step.Rows);
                return normed;
            }
            return ReadStreams(step, stream, LayerName(layer, "hc_ffn"), LayerName(layer, "ffn_norm.weight"), step.FeedForwardRows);
        }

        protected override int EmitBlockOutput(GraphStep step, int layer, int stream, BlockSite site, int context, int output)
        {
            if (layer >= Spec.Layers) return base.EmitBlockOutput(step, layer, stream, site, context, output);
            if (site == BlockSite.Mixer) return WriteStreams(step, stream, output, LayerName(layer, "hc_attn"), step.Rows);
            if (OnRank(step) && Spec.ExpertWidth[layer] > 0) output = JoinRankExperts(step, layer, output);
            return WriteStreams(step, stream, output, LayerName(layer, "hc_ffn"), step.FeedForwardRows);
        }

        /// <summary>The head's read of the streams: the row the output matrix takes, the MTP head's hidden input and the last feature of a DFlash
        /// drafter, one row for all.</summary>
        protected override int EmitStreamOutput(GraphStep step, int stream)
        {
            StepFrame frame = FrameOf(step);
            if (frame.Readout.Streams != stream) frame.Readout = (stream, ReadStreams(step, stream, "hc_head", "output_norm.weight", step.FeedForwardRows));
            return frame.Readout.Row;
        }

        // ---------------------------------------------------------------- the gated delta product

        protected override int EmitRecurrentMixer(GraphStep step, int layer, int normed)
        {
            int Project(string name) => step.MatMul(LayerName(layer, name), normed);
            int output = _deltaProduct.Emit(step, layer, new DeltaProductStates.Operands(Project("attn_q.weight"), Project("attn_k.weight"),
                Project("attn_v.weight"), Project("attn_gate.weight"), Project("ssm_alpha.weight"), Project("ssm_beta.weight"),
                step.Weight(LayerName(layer, "ssm_conv1d.weight")), step.Weight(LayerName(layer, "ssm_dt.bias")),
                step.Weight(LayerName(layer, "ssm_a.weight")), step.Weight(LayerName(layer, "ssm_norm.weight"))));
            return step.MatMul(LayerName(layer, "attn_output.weight"), output);
        }

        /// <summary>A verify window's states after its accepted rows.</summary>
        protected override void CommitRecurrentPrefix(int kept, int rows) => _deltaProduct.Commit(kept, rows);

        protected override void CommitRecurrentPath(int kept, int rows, ReadOnlySpan<int> path) => _deltaProduct.Commit(kept, rows, path);

        private protected override bool TryCommitRecurrentBatch(ReadOnlySpan<Slot> slots, ReadOnlySpan<int> kept, int[][] paths)
            => _deltaProduct.TryCommit(slots, kept, paths);

        /// <summary>Tests: a verify's commit runs its programs, not the executor's own call.</summary>
        internal bool CommitProgramsForTests { get => _deltaProduct.CommitsByProgram; set => _deltaProduct.CommitsByProgram = value; }

        /// <summary>Tests: the device has made a commit when it returns.</summary>
        internal bool QueuedCommitsDisabledForTests { get => _deltaProduct.WaitsForCommits; set => _deltaProduct.WaitsForCommits = value; }

        /// <summary>A window's rows meet in its attention, whose masks and selections the runtime's masks bound, and in its delta products, which
        /// go along the tree. As ops, these pass over a window's rows once for each of them: its proposals branch where a kernel serves them.
        /// </summary>
        protected override bool VerifiesBranches => GraphExecutor?.Capabilities.BranchingDeltaProducts == true || BranchesForTests;

        /// <summary>Tests: windows branch on executors without that kernel too.</summary>
        internal bool BranchesForTests { get; set; }

        protected override void OnGraphCacheCleared() => _deltaProduct?.Clear();

        // ---------------------------------------------------------------- multi-query attention over the indexer's cells

        /// <summary>Whether sequence <paramref name="s"/> of the step sees more cells than its attention layers attend.</summary>
        private bool Selects(GraphStep step, int s) => step.Starts[s] + step.Counts[s] > Spec.IndexerTopK;

        private bool AnySelects(GraphStep step)
        {
            for (int s = 0; s < step.Sequences; s++)
                if (Selects(step, s)) return true;
            return false;
        }

        /// <summary>Each sequence's attention, over every cell or the selected ones: the two emit different graphs.</summary>
        protected override string EmissionVariant(int[] counts, int[] starts)
        {
            var modes = new char[counts.Length];
            for (int s = 0; s < counts.Length; s++) modes[s] = starts[s] + counts[s] > Spec.IndexerTopK ? 's' : 'd';
            return new string(modes);
        }

        protected override int AttentionKvMax(GraphStep step, int layer, int s) => !IsRecurrentLayer(layer) && Selects(step, s) ? Spec.IndexerTopK : 0;

        protected override bool HasPlainDenseDecodeAttention(GraphStep step, int layer) => !AnySelects(step);

        /// <summary>An attention layer's cache of the indexer's keys, one row a cell.</summary>
        protected override int ExtraKeyCacheWidth(int layer) => IsRecurrentLayer(layer) ? 0 : Spec.IndexerDim;

        /// <summary>LayerNorm(x) x weight + bias, the indexer's norms.</summary>
        private int IndexerNorm(GraphStep step, int layer, int x, string norm)
            => step.Op(GraphOp.Add, step.Op(GraphOp.Mul, step.Op(GraphOp.Norm, [x], default, [Spec.IndexerNormEps]),
                step.Weight(LayerName(layer, norm + ".weight"))), step.Weight(LayerName(layer, norm + ".bias")));

        /// <summary>Every row's indexer key into its sequence's cache, selecting or not (a later step selects among them), and where a sequence
        /// selects, the indexer's queries and head weights.</summary>
        protected override void EmitAttentionInput(GraphStep step, int layer, int x)
        {
            if (IsRecurrentLayer(layer)) return;
            int d = Spec.IndexerDim, heads = Spec.IndexerHeads;
            int keys = IndexerNorm(step, layer, step.MatMul(LayerName(layer, "indexer.attn_k.weight"), x), "indexer.k_norm");           // [d, rows]
            for (int s = 0; s < step.Sequences; s++)
            {
                int count = step.Counts[s];
                int rows = step.Sequences == 1 ? keys : step.View2(keys, d, count, d * F, step.First[s] * d * F);
                EmitPooledMemberRowsWrite(step, PooledKeyCache(step, layer, s), rows, d, count, step.WriteRows(step.Starts[s], count, s));
            }
            if (!AnySelects(step)) return;
            int query = step.MatMul(LayerName(layer, "indexer.attn_q_b.weight"), IndexerNorm(step, layer, x, "indexer.q_norm"));       // [d * heads, rows]
            int weights = step.Op(GraphOp.Scale, [step.MatMul(LayerName(layer, "indexer.proj.weight"), x)], default,
                [1f / MathF.Sqrt((float)d * heads)]);                                                                      // [heads, rows]
            FrameOf(step).Indexer[layer] = (query, weights);
        }

        /// <summary>The causal mask while a sequence sees at most the indexer's top-k cells (a decode step advances within them), then only the
        /// cells that score highest: score = sum over the indexer's heads of weight x relu(query . key), over the cells the row sees.</summary>
        protected override int EmitAttentionMask(GraphStep step, int layer, int x, int s, int mask, int keys)
        {
            if (IsRecurrentLayer(layer)) return mask;
            int start = step.Starts[s], count = step.Counts[s], topK = Spec.IndexerTopK, d = Spec.IndexerDim, heads = Spec.IndexerHeads;
            if (!Selects(step, s))
            {
                step.LimitAdvance(start, topK - count, s);
                return mask;
            }
            if (!FrameOf(step).Indexer.TryGetValue(layer, out (int Query, int Weights) nodes))
                throw new InvalidOperationException($"{Family} layer {layer}: the attention's input was not emitted.");
            long first = step.First[s], rowBytes = RowBytes(PooledKeyCacheFormat, d);
            int query = step.Sequences == 1 ? nodes.Query
                : step.Cont(step.View2(nodes.Query, (long)d * heads, count, (long)d * heads * F, first * d * heads * F));
            int weights = step.Sequences == 1 ? nodes.Weights : step.Op(GraphOp.Cont, step.View2(nodes.Weights, heads, count, heads * F, first * heads * F));
            int cells = step.View3(PooledKeyCache(step, layer, s), d, 1, keys, rowBytes, rowBytes, 0), queries = step.Reshape(query, d, heads, count);
            int lowest = TieBreak(step, keys);
            step.BeginFused(GraphFusion.IndexPicks, [queries, cells, weights, mask], [Math.Min(keys, topK)]);
            // ggml-cuda's indexer reads F16 keys; the others take them in F32.
            if (_backend != BackendType.GgmlCuda && PooledKeyCacheFormat != GraphFormat.F32)
                cells = step.Op(GraphOp.Cast, [cells], [GraphFormat.F32]);
            int score = step.Op(GraphOp.Add, step.Op(GraphOp.LightningIndexer, [queries, cells, weights, mask]), lowest);     // [keys, count]
            int picks = step.Op(GraphOp.Cont, step.Op(GraphOp.TopK, [score], [Math.Min(keys, topK)]));     // [top k, count]
            step.EndFused([picks]);
            // A pick keeps the mask's own value: a row that sees fewer cells than the top-k attends those it sees.
            return step.Op(GraphOp.TopKMask, [mask, picks], [0, 0, 0]);
        }

        /// <summary>Added to a row's scores over a window of <paramref name="keys"/> cells: a cell that no head of the indexer reads (relu) scores
        /// exactly 0, and among those the first ones are taken, whichever kernel ranks them, so a decode step, a verify window and a prompt chunk
        /// select the same cells. Nothing next to a score that is not 0.</summary>
        private int TieBreak(GraphStep step, int keys)
        {
            StepFrame frame = FrameOf(step);
            if (!frame.TieBreaks.TryGetValue(keys, out int node))
            {
                var values = new float[keys];
                for (int i = 0; i < keys; i++) values[i] = -1e-30f * i;
                frame.TieBreaks[keys] = node = step.ConstantInputF32(values, keys);
            }
            return node;
        }

        /// <summary>A selecting prompt chunk on the CUDA lanes attends the cells its rows keep, not the window.</summary>
        protected override int EmitAttentionCore(GraphStep step, int layer, int x, int s, int q, int k, int v, int mask, int keys,
            in AttentionKeys layout, float scale)
            => !IsRecurrentLayer(layer) && _backend is BackendType.GgmlCuda or BackendType.Cuda && Selects(step, s)
                ? step.FlashAttention(q, k, v, mask, scale, AttentionKvMax(step, layer, s), promptChunk: step.PromptChunks && step.Counts[s] > SmallChunkRows)
                : -1;

        // ---------------------------------------------------------------- feed-forwards

        /// <summary>relu(16 tanh(x / 16))^2.</summary>
        private static int Activation(GraphStep step, int x)
        {
            int bounded = step.Op(GraphOp.Scale, [step.Op(GraphOp.Tanh, step.Op(GraphOp.Scale, [x], default, [1f / ActivationBound]))],
                default, [ActivationBound]);
            return step.Op(GraphOp.Sqr, step.Op(GraphOp.Relu, bounded));
        }

        /// <summary>down(activation(up x)) (the activation's square is not normalized: <see cref="StandardDecoderModel.UnnormalizedRowsProduct"/>).</summary>
        private int EmitPlainFfn(GraphStep step, int layer, int x, string up, string down)
            => UnnormalizedRowsProduct(step, LayerName(layer, down), Activation(step, step.MatMul(LayerName(layer, up), x)));

        /// <summary>The family writes its own experts (<see cref="EmitExperts"/>).</summary>
        protected override bool SharedMoeEmission => false;

        protected override ExpertRouter MoeRouter(int layer)
            => new(GraphMoeGating.Sigmoid, SelectionBias: LayerName(layer, "exp_probs_b.bias"), WeightScale: Spec.ExpertScale);

        protected override int EmitFeedForward(GraphStep step, int layer, int x)
            => layer < Spec.Layers && Spec.ExpertWidth[layer] == 0 ? EmitPlainFfn(step, layer, x, "ffn_up.weight", "ffn_down.weight")
                : EmitExperts(step, layer, x, FrameOf(step).Routed.TryGetValue(layer, out int routed) ? routed : x);

        /// <summary>
        /// The shared expert over <paramref name="x"/> plus the routed ones over <paramref name="routed"/>, the row read before the mixer: the
        /// router's sigmoids pick the top k with <c>exp_probs_b</c> added (to them, or to the logits where the file says so); the picked
        /// sigmoids, over their sum, times <c>expert_weights_scale</c>, weigh the experts, which run in the latent space between
        /// <c>ffn_latent_down</c> and <c>ffn_latent_up</c>; their sum is RMS-normed there. (A tensor-parallel rank's result is its partial of both
        /// sums, <see cref="RankExperts"/>.)
        /// </summary>
        private int EmitExperts(GraphStep step, int layer, int x, int routed)
        {
            int rows = step.Rows, k = ExpertsUsed, experts = ExpertCount, latent = Spec.Latent;
            // The shared expert reads only x and is read only at the end: a region an executor may run beside the routed ones.
            step.BeginFused(GraphFusion.ConcurrentBranch, [x]);
            int shared = EmitPlainFfn(step, layer, x, "ffn_up_shexp.weight", "ffn_down_shexp.weight");
            step.EndFused([shared]);

            bool hosted = IsExpertLayerOffloaded(layer) && GraphExecutor.Capabilities.HostExperts;
            int logits = step.MatMul(LayerName(layer, "ffn_gate_inp.weight"), routed);                                   // [experts, rows]
            // The picks are a region that an executor may run as one kernel, where nothing but the experts on the device reads them.
            bool region = !hosted && ForcedRoutesForTests == null && DeviceRoutesForTests == null;
            if (region)
                step.BeginFused(GraphFusion.MoeSelect, [logits, step.Weight(LayerName(layer, "exp_probs_b.bias"))],
                    [k, 1, (long)GraphMoeGating.Sigmoid, Spec.BiasOnLogits ? 2 : 1, 0, 1], [Spec.ExpertScale]);
            int probabilities = step.Op(GraphOp.Sigmoid, logits);
            int selection = step.Op(GraphOp.Add, Spec.BiasOnLogits ? logits : probabilities, step.Weight(LayerName(layer, "exp_probs_b.bias")));
            int forced = EmitForcedRoutes(step, layer, k, experts);
            int selected = forced >= 0 ? forced : step.Op(GraphOp.TopK, [selection], [k]);  // [k, rows]
            EmitDeviceRoutes(step, layer, selected, selection, k, experts);
            int weights = EmitRouteWeights(step, probabilities, selected, experts, k, normalize: true, scale: Spec.ExpertScale);  // [1, k, rows]
            if (region) step.EndFused([selected, weights]);
            PlaceRoutesBeforeExperts(step, weights);

            int input = step.MatMul(LayerName(layer, "ffn_latent_down.weight"), routed);                                  // [latent, rows]
            int upStack = step.Experts(LayerName(layer, "ffn_up_exps.weight")), downStack = step.Experts(LayerName(layer, "ffn_down_exps.weight"));
            int output;
            if (hosted)
            {
                // The experts stay in host memory (--n-cpu-moe / --cpu-moe): the program pauses for them. One projection, the up stack in the
                // gate slot too.
                output = step.Op(GraphOp.MoeHostExperts, [input, selected, weights, upStack, upStack, downStack],
                    [layer, HostExpertActivation, 0, 0, 0, 0, HostExpertsOnRank(step)], [0f, ActivationBound]);
            }
            else
            {
                int act = Activation(step, step.Op(GraphOp.MulMatId, upStack, step.Reshape(input, latent, 1, rows), selected));    // [width, k, rows]
                int down = UnnormalizedExpertsProduct(step, LayerName(layer, "ffn_down_exps.weight"), act, selected, out int scale); // [latent, k, rows]
                if (scale >= 0) weights = step.Op(GraphOp.Mul, weights, scale);
                output = EmitExpertSum(step, down, weights, scales: -1, latent, k);
            }
            return OnRank(step) ? RankExperts(step, output, shared) : FinishExperts(step, layer, output, shared);
        }

        /// <summary>The routed experts' latent sum, normed and out of the latent space, plus the shared expert's output.</summary>
        private int FinishExperts(GraphStep step, int layer, int routed, int shared)
            => step.Op(GraphOp.Add, step.MatMul(LayerName(layer, "ffn_latent_up.weight"),
                step.RmsNorm(routed, LayerName(layer, "ffn_routed_norm.weight"))), shared);

        /// <summary>The host experts' activation: relu(limit tanh(up / limit))^2.</summary>
        private protected override int HostExpertActivation => 5;
    }
}
