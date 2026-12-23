// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The gathered expert layout of per-rank graphs (tensor parallelism): every rank keeps its rows of each routed expert's gate
    /// and up projections (its share of the expert's width) and its rows of the down projection's OUTPUT (its share of the
    /// hidden size), not its columns of the down's input. A MoE block then runs in two exchanges, each a sum of shares where only
    /// one rank holds a value (exact: one value and zeros):
    /// <list type="number">
    /// <item>every rank's SwiGLU activations of its width share (the shared expert's beside them) are gathered over the ranks;</item>
    /// <item>every rank computes its rows of each expert's down product over the whole activation, weighs and sums them in one
    /// device's order, adds the shared expert's rows, and the ranks' rows are gathered by the block's own all-reduce.</item>
    /// </list>
    /// No product is split along its reduction, so each row is one device's (the legacy DeepSeek V4.1 routed-MoE tensor
    /// parallelism's property, bit-identical to its layer split). The runtime takes it for a layer whose down projection's input
    /// does not split on its quantization blocks over the ranks (the 1017 checkpoint's IQ3_XXS down stacks hold 2,304 inputs =
    /// 9 blocks of 256: no degree but 3 and 9 splits them), where the default layout (the down's input columns, partial sums)
    /// cannot run, and on every layer of a family that keeps one device's rows (<see cref="TensorParallelKeepsOneDevicesRows"/>);
    /// elsewhere the default (one exchange a block). The attention output projection takes the same layout under the same rules
    /// (the ranks' shares of its input gathered, each rank's output rows). The experts' layout only for layers whose feed-forward the runtime emits
    /// (<see cref="EmitMoe"/>): a family with its own <see cref="EmitFeedForward(GraphStep, int, int)"/> keeps the default.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Per layer: its experts take the gathered layout on this placement's ranks (null: none do).</summary>
        private bool[] _gatheredExperts;

        /// <summary>Per layer: its attention output projection takes the gathered layout (null: none does): the ranks' shares of
        /// what it reads (their heads' rows) are gathered, then each rank projects its rows of the output (by the weight's output
        /// rows), which the block's all-reduce gathers. Taken where the projection's input does not split on its quantization
        /// blocks, where the family keeps one device's rows (<see cref="TensorParallelKeepsOneDevicesRows"/>), or under the test
        /// seam.</summary>
        private bool[] _gatheredAttention;

        /// <summary>Whether <paramref name="layer"/>'s attention output projection takes the gathered layout.</summary>
        private protected bool GathersAttentionOutput(int layer) => _gatheredAttention != null && layer < _gatheredAttention.Length && _gatheredAttention[layer];

        /// <summary>Tests: every MoE layer of a per-rank placement takes the gathered layout, whether its down projection's input
        /// splits or not. Read when the model shards its weights.</summary>
        internal static readonly System.Threading.AsyncLocal<bool> GatheredExpertsForTests = new();

        /// <summary>
        /// A family whose ranks must answer as one device bit for bit takes the gathered layout on every layer (its attention output
        /// and its experts): no product split along its reduction, at two exchanges a block where the default takes one. DeepSeek
        /// V4 / V4.1 declare it (their outputs are step functions of the products: the cache rounding and the sparse selections
        /// turn a reordered sum's last bit into another bin; the legacy V4.1 TP was bit-identical to its layer split). Default: no.
        /// </summary>
        protected virtual bool TensorParallelKeepsOneDevicesRows => false;

        /// <summary>Tests: the layers whose experts and whose attention output take the gathered layout.</summary>
        internal (int Experts, int Attention) GatheredLayersForTests
            => (_gatheredExperts == null ? 0 : Array.FindAll(_gatheredExperts, x => x).Length,
                _gatheredAttention == null ? 0 : Array.FindAll(_gatheredAttention, x => x).Length);

        /// <summary>Whether <paramref name="layer"/>'s experts take the gathered layout (see the class summary).</summary>
        private protected bool GathersExperts(int layer) => _gatheredExperts != null && layer < _gatheredExperts.Length && _gatheredExperts[layer];

        /// <summary>Decide each MoE layer's expert layout for the stage's ranks, before the specs are stated.</summary>
        private void PlanGatheredExperts()
        {
            _gatheredExperts = null;
            _gatheredAttention = null;
            _sharedExpertsOnOneRank = null;
            if (!_rankGraphs || _shardDegree < 2) return;
            int degree = _shardDegree;   // a multi-node group's global degree
            bool forced = GatheredExpertsForTests.Value || TensorParallelKeepsOneDevicesRows;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                if (!_moeLayer[l] || !OwnsLayer(l) || !IsExpertLayerOffloaded(l)) continue;
                string down = LayerName(l, "ffn_down_shexp.weight");
                if (HasWeight(down) && (forced || !InputSplitsOnBlocks(down, degree)))
                    (_sharedExpertsOnOneRank ??= new bool[Config.NumLayers])[l] = true;
            }
            // The attention: a family without projection biases (whose output bias joins once, on rank 0) and attention layers
            // the runtime projects (AttentionOutputWeight).
            if (!AttentionProjectionsHaveBiases)
            {
                var attention = new bool[Config.NumLayers];
                bool anyAttention = false;
                for (int l = 0; l < Config.NumLayers; l++)
                {
                    if (!OwnsLayer(l) || !IsAttentionLayer(l) || _recurrentLayer[l] || !HasMixer(l)) continue;
                    attention[l] = forced || !InputSplitsOnBlocks(AttentionOutputWeight(l), degree);
                    anyAttention |= attention[l];
                }
                if (anyAttention)
                {
                    _gatheredAttention = attention;
                    Console.WriteLine($"  {Config.Architecture}: {Array.FindAll(attention, x => x).Length} attention layer(s) gather their output " +
                        $"projection's input over the {degree} ranks{(forced ? " (one device's rows)" : " (it does not split on quantization blocks)")}.");
                }
            }
            if (!RuntimeEmitsFeedForward()) return;
            var layers = new bool[Config.NumLayers];
            bool any = false;
            for (int l = 0; l < Config.NumLayers; l++)
            {
                // A host-served layer's routed experts are one host seam, not shares (RankedHostExpertsServe).
                if (!_moeLayer[l] || !OwnsLayer(l) || IsExpertLayerOffloaded(l)) continue;
                string p = LayerName(l, "");
                // The fused [gate | up] stacks keep the default (their halves split by rows either way; no checkpoint here has
                // both them and an indivisible down).
                if (_stackedExpertWeights.ContainsKey(p + "ffn_gate_up_exps.weight")) continue;
                layers[l] = forced || !InputSplitsOnBlocks(p + "ffn_down_exps.weight", degree) || !InputSplitsOnBlocks(p + "ffn_down_shexp.weight", degree);
                any |= layers[l];
            }
            if (!any) return;
            _gatheredExperts = layers;
            int count = Array.FindAll(layers, x => x).Length;
            Console.WriteLine($"  {Config.Architecture}: {count} MoE layer(s) gather their experts' activations and output rows over the {degree} ranks " +
                (forced ? "(one device's rows)." : "(their down projections' inputs do not split on quantization blocks)."));
        }

        /// <summary>Whether weight <paramref name="name"/>'s input (ne0) splits into <paramref name="degree"/> whole quantization
        /// blocks (true for an absent weight).</summary>
        private bool InputSplitsOnBlocks(string name, int degree)
        {
            long ne0;
            int type;
            if (_stackedExpertWeights.TryGetValue(name, out StackedExpertWeights stack)) (ne0, type) = (stack.PerExpertNe0, stack.GgmlType);
            else if (_quantWeights.TryGetValue(name, out QuantizedWeight q)) (ne0, type) = (q.Ne0, q.GgmlType);
            else if (_weights.TryGetValue(name, out Tensor t)) (ne0, type) = (t.Sizes[t.DimensionCount - 1], 0);
            else return true;
            long block = GgufFile.GetBlockSize((GgmlTensorType)type);
            return ne0 % block == 0 && (ne0 / block) % degree == 0;
        }

        /// <summary>
        /// Whether <paramref name="layer"/>'s shared expert stays whole and runs on the group's rank 0 alone, beside the host seam's
        /// output that rank carries: a host-served layer has no gathered layout, so a shared expert whose down projection does not
        /// split on its quantization blocks, or a family that keeps one device's rows, has no other exact split. DeepSeek V4.1 1214
        /// GSQ-RCO IQ2_XXS holds its shared down in 9 blocks of 256: <c>--tp 2</c> with experts on the host refused the load.
        /// </summary>
        private bool SharedExpertOnOneRank(int layer) => _sharedExpertsOnOneRank != null && layer < _sharedExpertsOnOneRank.Length && _sharedExpertsOnOneRank[layer];

        /// <summary>Per layer, <see cref="SharedExpertOnOneRank"/>, decided with the layouts before the weights are sharded (null:
        /// none).</summary>
        private bool[] _sharedExpertsOnOneRank;

        /// <summary>Tests: the layers whose shared expert runs whole on rank 0.</summary>
        internal int SharedExpertsOnOneRankForTests => _sharedExpertsOnOneRank == null ? 0 : Array.FindAll(_sharedExpertsOnOneRank, x => x).Length;

        /// <summary>Whether the runtime emits the family's feed-forward (no override of <see cref="EmitFeedForward(GraphStep, int, int)"/>
        /// or its context overload): only then may a layer's experts take the gathered layout.</summary>
        private bool RuntimeEmitsFeedForward()
        {
            Type self = typeof(StandardDecoderModel);
            Func<GraphStep, int, int, int> plain = EmitFeedForward;
            Func<GraphStep, int, int, int, int> withContext = EmitFeedForward;
            return plain.Method.DeclaringType == self && withContext.Method.DeclaringType == self;
        }

        /// <summary>One rank's MoE block between its two exchanges: the router's routes and weights, the activations (before the
        /// exchange this rank's shares: the routed [ff / T · K, rows] and the shared expert's [ff_sh / T, rows] or -1; after it,
        /// every rank's: [ff · K + ff_sh, rows]), and the routed and shared widths.</summary>
        private readonly record struct GatheredMoe(int Selected, int Weights, int Activations, int SharedActivations, long RoutedWidth,
            long SharedWidth, int Input);

        /// <summary>
        /// The first half of a gathered MoE block on one rank: the router (as <see cref="EmitMoe"/>'s), the rank's rows of each
        /// selected expert's gate and up products and their (clamped) SwiGLU, and the shared expert's, laid into one
        /// [routed ff · K + shared ff, rows] tensor at the rank's offsets with zeros elsewhere: the share the runtime sums over the
        /// ranks (every value held by one rank).
        /// </summary>
        private GatheredMoe EmitGatheredMoeShares(GraphStep step, int layer, int x)
        {
            string p = LayerName(layer, "");
            int rows = step.Rows, k = ExpertsUsedOf(layer), degree = step.Degree;
            ExpertRouter router = MoeRouter(layer);
            float limit = ExpertSwigluLimit(layer);
            int logits = step.MatMul(p + "ffn_gate_inp.weight", x);                                        // [E, rows]
            EmitRouter(step, layer, x, logits, router, out int selected, out int weights);
            int input = step.Reshape(x, Config.HiddenSize, 1, rows);
            int routed;
            if (ExactFloatExperts(step, p))
                routed = EmitExactFloatExpertActivations(step, p, x, selected, limit, k);
            else
            {
                int gate = step.Op(GraphOp.MulMatId, step.Experts(p + "ffn_gate_exps.weight"), input, selected);
                int up = step.Op(GraphOp.MulMatId, step.Experts(p + "ffn_up_exps.weight"), input, selected);
                routed = ClampedSwiglu(step, gate, up, limit);                                            // [ff / T, K, rows]
            }
            long share = RankExpertSet(p + "ffn_gate_exps.weight", step.Rank)?.Ne1 ?? throw new NotSupportedException(
                $"{Config.Architecture} layer {layer}: the gathered expert layout needs the ranks' stacked expert slices.");
            int mine = step.Reshape(step.Cont(routed), share * k, rows);                                    // [ff / T · K, rows]
            long sharedWidth = 0;
            int sharedMine = -1;
            if (HasWeight(p + "ffn_gate_shexp.weight"))
            {
                int sa = ClampedSwiglu(step, step.MatMul(p + "ffn_gate_shexp.weight", x), step.MatMul(p + "ffn_up_shexp.weight", x),
                    SharedExpertSwigluLimit(layer));                                                       // [ff_sh / T, rows]
                sharedWidth = SharedExpertShareRows(p, step.Rank) * degree;
                sharedMine = step.Cont(sa);
            }
            return new GatheredMoe(selected, weights, mine, sharedMine, share * degree, sharedWidth, x);
        }

        /// <summary>The second half on one rank, after the exchange: the rank's rows of each selected expert's down product over the
        /// whole activation, weighed and summed over the K in one device's order, plus the shared expert's rows (its gate where it
        /// has one), laid at the rank's rows of the hidden size with zeros elsewhere: the block's share the runtime sums.</summary>
        private int EmitGatheredMoeRows(GraphStep step, int layer, in GatheredMoe moe)
        {
            string p = LayerName(layer, "");
            int rows = step.Rows, k = ExpertsUsedOf(layer), degree = step.Degree, hidden = Config.HiddenSize;
            const long f = sizeof(float);
            int act = step.Reshape(step.Cont(step.View2(moe.Activations, moe.RoutedWidth * k, rows, (moe.RoutedWidth * k + moe.SharedWidth) * f, 0)),
                moe.RoutedWidth, k, rows);                                                                  // [ff, K, rows]
            long hiddenShare = hidden / degree;
            int down = ExactFloatExperts(step, p)
                ? EmitExactFloatExpertDown(step, p, act, moe.Selected, k)
                : step.Op(GraphOp.MulMatId, step.Experts(p + "ffn_down_exps.weight"), act, moe.Selected);   // [hidden / T, K, rows]
            down = step.Op(GraphOp.Mul, down, moe.Weights);
            long rowBytes = hiddenShare * f;
            int output = -1;
            for (int j = 0; j < k; j++)
            {
                int slice = step.View2(down, hiddenShare, rows, rowBytes * k, j * rowBytes);
                output = output < 0 ? slice : step.Op(GraphOp.Add, output, slice);
            }
            output = step.Cont(output);                                                                       // [hidden / T, rows]
            if (moe.SharedWidth > 0)
            {
                int sa = step.Cont(step.View2(moe.Activations, moe.SharedWidth, rows, (moe.RoutedWidth * k + moe.SharedWidth) * f,
                    moe.RoutedWidth * k * f));                                                              // [ff_sh, rows]
                int shared = step.MatMul(p + "ffn_down_shexp.weight", sa);                                   // [hidden / T, rows]
                if (_weights.ContainsKey(p + "ffn_gate_inp_shexp.weight"))
                {
                    int w = step.WeightAs(p + "ffn_gate_inp_shexp.weight", hidden, 1);
                    shared = step.Op(GraphOp.Mul, shared, step.Op(GraphOp.Sigmoid, step.Op(GraphOp.MulMat, w, moe.Input)));
                }
                output = step.Op(GraphOp.Add, output, shared);
            }
            return output;                                                                                // [hidden / T, rows]
        }

        /// <summary>
        /// Every rank's share of a gathered layout, in one exchange: <paramref name="mine"/> holds this rank's shares
        /// [<paramref name="width"/> · <paramref name="groups"/>, rows] (each group a rank's share of a width of
        /// <paramref name="width"/> · degree). The exchange moves each rank's shares as one contiguous block of a
        /// [width · groups · rows, degree] tensor (this rank's block in place, zeros elsewhere: <see cref="LayBlock"/>), summed
        /// over the ranks - exact, every value held by one rank - and the all-reduce names that layout, so an executor may move
        /// the blocks alone. Blocks rather than shares in place: a share in place is width-long runs, which a 512-row V4.1
        /// prompt step moved at 6 GB/s (2 KB rows) against a block's full copy speed. The result is the summed blocks; every
        /// rank's exchange is emitted before any rank reads one (<see cref="UnlayShares"/>): a session that runs the ranks'
        /// ops as they are emitted runs a rank's readers of the sum when they arrive.
        /// </summary>
        private static int ExchangeShares(GraphStep step, int mine, long width, int groups, int degree)
        {
            long block = width * groups * step.Rows;
            return step.Op(GraphOp.AllReduce, stackalloc[] { LayBlock(step, mine, block, degree) },
                stackalloc long[] { block, 1, degree, step.ShardRank });                                        // [block, degree]
        }

        /// <summary>The summed blocks of <see cref="ExchangeShares"/> as [width · degree · groups, rows]: every group's shares
        /// in rank order.</summary>
        private static int UnlayShares(GraphStep step, int summed, long width, int groups, int degree)
            => UnlayBlocks(step, summed, width, groups, step.Rows, degree);

        /// <summary><paramref name="mine"/> ([<paramref name="block"/>] values) as the step's rank's column of a
        /// [<paramref name="block"/>, <paramref name="degree"/>] tensor, zeros elsewhere.</summary>
        private static int LayBlock(GraphStep step, int mine, long block, int degree)
        {
            int flat = step.Reshape(step.Cont(mine), block);
            int rank = step.ShardRank;
            if (degree == 1) return step.Reshape(flat, block, 1);
            // [mine | zeros] padded along the one axis; a later rank's zeros before its block are a view of that padding.
            long total = block * degree;
            int laid = step.Op(GraphOp.Pad, stackalloc[] { flat }, stackalloc long[] { total - block, 0, 0, 0 });   // [block · degree]
            if (rank > 0)
            {
                const long f = sizeof(float);
                int zeros = step.View2(laid, rank * block, 1, total * f, block * f);
                int rest = step.View2(laid, (degree - rank) * block, 1, total * f, 0);
                laid = step.Op(GraphOp.Concat, stackalloc[] { zeros, rest }, stackalloc long[] { 0 });
            }
            return step.Reshape(laid, block, degree);
        }

        /// <summary>[width · groups · rows, degree] blocks (rank r's [width, groups, rows] in column r) laid as
        /// [width · degree · groups, rows]: within each group, the ranks' shares in rank order. One swap of two axes over
        /// [width, groups · rows, degree] (no unit axis: a decode row's one-group blocks are already in that order).</summary>
        private static int UnlayBlocks(GraphStep step, int blocks, long width, int groups, int rows, int degree)
        {
            long m = (long)groups * rows;
            if (degree == 1 || m == 1) return step.Reshape(blocks, width * degree * groups, rows);
            int shaped = step.Reshape(blocks, width, m, degree);
            int laid = step.Cont(step.Permute(shaped, 0, 2, 1, 3));                                             // [width, degree, groups · rows]
            return step.Reshape(laid, width * degree * groups, rows);
        }

        /// <summary>A gathered MoE block's activations (<see cref="EmitGatheredMoeShares"/>) in one exchange: the routed shares and
        /// the shared expert's, one block a rank (<see cref="UnlayMoeActivations"/> lays the sum out).</summary>
        private int ExchangeMoeActivations(GraphStep step, int layer, in GatheredMoe moe)
        {
            int degree = step.Degree, k = ExpertsUsedOf(layer), rows = step.Rows;
            long share = moe.RoutedWidth / degree;
            if (moe.SharedActivations < 0) return ExchangeShares(step, moe.Activations, share, k, degree);
            long routedBlock = share * k * rows, sharedBlock = moe.SharedWidth / degree * rows, block = routedBlock + sharedBlock;
            int mine = step.Op(GraphOp.Concat, stackalloc[] { step.Reshape(moe.Activations, routedBlock, 1), step.Reshape(moe.SharedActivations, sharedBlock, 1) },
                stackalloc long[] { 0 });                                                                       // [routed + shared block, 1]
            return step.Op(GraphOp.AllReduce, stackalloc[] { LayBlock(step, mine, block, degree) },
                stackalloc long[] { block, 1, degree, step.ShardRank });                                        // [block, degree]
        }

        /// <summary>The summed activations of <see cref="ExchangeMoeActivations"/> as [ff · K + ff_sh, rows] (the routed groups,
        /// then the shared expert's).</summary>
        private int UnlayMoeActivations(GraphStep step, int layer, in GatheredMoe moe, int summed)
        {
            int degree = step.Degree, k = ExpertsUsedOf(layer), rows = step.Rows;
            long share = moe.RoutedWidth / degree;
            if (moe.SharedActivations < 0) return UnlayShares(step, summed, share, k, degree);
            long sharedShare = moe.SharedWidth / degree, routedBlock = share * k * rows, sharedBlock = sharedShare * rows;
            long block = routedBlock + sharedBlock;
            const long f = sizeof(float);
            int routedAll = step.Cont(step.View2(summed, routedBlock, degree, block * f, 0));
            int sharedAll = step.Cont(step.View2(summed, sharedBlock, degree, block * f, routedBlock * f));
            int routedLaid = UnlayBlocks(step, routedAll, share, k, rows, degree);                              // [ff · K, rows]
            int sharedLaid = UnlayBlocks(step, sharedAll, sharedShare, 1, rows, degree);                        // [ff_sh, rows]
            return step.Op(GraphOp.Concat, stackalloc[] { routedLaid, sharedLaid }, stackalloc long[] { 0 });
        }

        /// <summary>The input width of a weight the ranks split by output rows (each rank's shard reads the whole input).</summary>
        private long ShardInputWidth(string name, int rank)
        {
            if (_tpQuantWeights.TryGetValue(name, out QuantizedWeight[] q)) return q[rank].Ne0;
            if (_tpWeights.TryGetValue(name, out Tensor[] t)) return t[rank].Sizes[t[rank].DimensionCount - 1];
            throw new NotSupportedException($"{Config.Architecture}: the gathered layout needs '{name}' split over the ranks.");
        }

        /// <summary>The rows of the shared expert's gate the rank holds (its share of the shared expert's width).</summary>
        private long SharedExpertShareRows(string p, int rank)
        {
            string name = p + "ffn_gate_shexp.weight";
            if (_tpQuantWeights.TryGetValue(name, out QuantizedWeight[] q)) return q[rank].Ne1;
            if (_tpWeights.TryGetValue(name, out Tensor[] t)) return t[rank].Sizes[0];
            throw new NotSupportedException($"{Config.Architecture}: the gathered expert layout needs '{name}' split over the ranks.");
        }
    }
}
